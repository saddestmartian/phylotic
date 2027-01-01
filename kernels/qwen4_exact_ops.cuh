#pragma once
// Option C Milestone M8 — Exact Official Qwen4-35B-A3B Operators (`qwen4_exact_ops.cuh`)
// Verified line-by-line against official `modeling_qwen4_moe.py`:
//   1. `Qwen4MoeTextGatedResidual` (Dynamic Hyper-Connections: per-stream RMSNorm -> W_down/4 + SiLU -> W_up -> gate,
//      AND W_inj/4 -> injection_weights, PLUS final `hyper_connection_mixer`!)
//   2. `shared_expert_gate` fused into MoE + SharedExpert join (`Y += sigmoid(X . w_sh_gate) * Y_sh`)
//   3. `Qwen4MoeTextQSAIndexer` (exact QK proj + RMSNorm + IMRoPE(64) + 4-tok mean compression + persistent INT8 bank
//      + `qsa_rows_int8.cuh` scoring + GPU Top-B sparse block selection -> feeds `qsa_flash_decode.cuh`!)
//   4. `Qwen4MoeTextPLELayer` (Layer-1 PLE: key/value proj + per-stream RMSNorm + signed-sqrt gate + dilated k=4 d=4 conv1d+SiLU!)
//
// All kernels are 100% CUDA-Graph capturable (zero host sync) and support BOTH Qwen4-35B-A3B (H=2048, R=256)
// and Qwen4-Flash-Next-125B (H=2560, R=320 non-pow2 multiple-of-64!).

#include "h64_int6_gemv.cuh"
#include "qsa_rows_int8.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cmath>

namespace optc {
struct HcMatrixView {
    const __nv_bfloat16* bf16 = nullptr;
    const int8_t*        q8   = nullptr;
    const float*         sc   = nullptr;
    const uint32_t*      q4   = nullptr;
    const uint8_t*       s1   = nullptr;
    const float*         s2   = nullptr;
    const uint8_t*       fp8    = nullptr;
    const float*         fp8_sc = nullptr;
    bool valid() const { return bf16 != nullptr || q8 != nullptr || q4 != nullptr || fp8 != nullptr; }
    bool is_int8() const { return q8 != nullptr; }
    bool is_nvfp4() const { return q4 != nullptr; }
    bool is_fp8() const { return fp8 != nullptr; }
    explicit operator bool() const { return valid(); }
    bool operator!=(std::nullptr_t) const { return valid(); }
    bool operator==(std::nullptr_t) const { return !valid(); }
};
} // namespace optc

namespace optc::kernels {

// ============================================================================
// 1) Exact Dynamic Hyper-Connections (`Qwen4MoeTextGatedResidual`)
//    Step A: Per-stream RMSNorm X[T, 4, H] -> X_norm[T, 4, H]
//    Step B: m_down[T, R] = SiLU((X_norm @ W_down^T) / 4.0)   [R = hc_lowrank = 256/320]
//            inj[T, 4]    = (X_norm @ W_inj^T) / 4.0          [optional, nullptr for final mixer]
//    Step C: gate[T, 4*H] = m_down @ W_up^T                   [feeds existing hc_fused_mega_bf16_h64_kernel!]
// ============================================================================
__global__ void hc_per_stream_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ X,      // [T, 4, H]
    const float* __restrict__ gamma,          // [4, H] (already folded 1.0 + weight!)
    __nv_bfloat16* __restrict__ X_norm,       // [T, 4, H]
    int T, int H, float eps = 1e-6f
) {
    const int t = blockIdx.x;
    const int s = blockIdx.y; // 0..3
    if (t >= T || s >= 4) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = X + (static_cast<size_t>(t) * 4 + s) * H;
    const float* gr = gamma + static_cast<size_t>(s) * H;
    __nv_bfloat16* yr = X_norm + (static_cast<size_t>(t) * 4 + s) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < H; i += blockDim.x) {
        yr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * gr[i]);
    }
}

// Fused (optional) HC Writeback + 4-Stream Per-Stream RMSNorm -> X_norm[T, 4, H]
// Eliminates separate hc_writeback kernel launch + redundant X HBM round-trip!
template <bool DO_WRITEBACK>
__global__ void hc_wb_per_stream_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ X,              // [T, 4, H] (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ block_out,// [T, H]    (unused if !DO_WRITEBACK)
    const float* __restrict__ inj,              // [T, 4]    (unused if !DO_WRITEBACK)
    const float* __restrict__ gamma,            // [4, H]
    __nv_bfloat16* __restrict__ X_norm,         // [T, 4, H]
    int T, int H, float eps = 1e-6f,
    const __nv_bfloat16* __restrict__ lora_block_out = nullptr, // Wave 9C Cut #3b: [B_d, H] draft-only LoRA delta!
    int lora_draft_start = 0
) {
    const int t = blockIdx.x;
    const int s = blockIdx.y; // 0..3
    if (t >= T || s >= 4) return;
    const int tid = threadIdx.x; // 256 threads
    __nv_bfloat16* xr = X + (static_cast<size_t>(t) * 4 + s) * H;
    const float* gr = gamma + static_cast<size_t>(s) * H;
    __nv_bfloat16* yr = X_norm + (static_cast<size_t>(t) * 4 + s) * H;

    float ws = 0.0f;
    const __nv_bfloat16* br  = nullptr;
    const __nv_bfloat16* lbr = nullptr;
    if constexpr (DO_WRITEBACK) {
        ws = 2.0f / (1.0f + __expf(-inj[static_cast<size_t>(t) * 4 + s]));
        br = block_out + static_cast<size_t>(t) * H;
        if (lora_block_out != nullptr && t >= lora_draft_start) {
            lbr = lora_block_out + static_cast<size_t>(t - lora_draft_start) * H;
        }
    }

    float ss = 0.0f;
    for (int i = tid * 8; i < H; i += 256 * 8) {
        uint4 xraw = *reinterpret_cast<const uint4*>(xr + i);
        auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
        if constexpr (DO_WRITEBACK) {
            const uint4 braw = *reinterpret_cast<const uint4*>(br + i);
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&braw);
            if (lbr != nullptr) {
                const uint4 lraw = *reinterpret_cast<const uint4*>(lbr + i);
                const auto* lv = reinterpret_cast<const __nv_bfloat162*>(&lraw);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 xf = __bfloat1622float2(xv[p]);
                    float2 bf = __bfloat1622float2(bv[p]);
                    float2 lf = __bfloat1622float2(lv[p]);
                    float bx = __bfloat162float(__float2bfloat16(bf.x + lf.x));
                    float by = __bfloat162float(__float2bfloat16(bf.y + lf.y));
                    float nx = __bfloat162float(__float2bfloat16(xf.x + bx * ws));
                    float ny = __bfloat162float(__float2bfloat16(xf.y + by * ws));
                    xv[p] = __floats2bfloat162_rn(nx, ny);
                    ss = fmaf(nx, nx, ss);
                    ss = fmaf(ny, ny, ss);
                }
            } else {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 xf = __bfloat1622float2(xv[p]);
                    float2 bf = __bfloat1622float2(bv[p]);
                    float nx = __bfloat162float(__float2bfloat16(xf.x + bf.x * ws));
                    float ny = __bfloat162float(__float2bfloat16(xf.y + bf.y * ws));
                    xv[p] = __floats2bfloat162_rn(nx, ny);
                    ss = fmaf(nx, nx, ss);
                    ss = fmaf(ny, ny, ss);
                }
            }
            *reinterpret_cast<uint4*>(xr + i) = xraw;
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv[p]);
                ss = fmaf(xf.x, xf.x, ss);
                ss = fmaf(xf.y, xf.y, ss);
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid * 8; i < H; i += 256 * 8) {
        const uint4 xraw = *reinterpret_cast<const uint4*>(xr + i);
        const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
        const float4 g0 = *reinterpret_cast<const float4*>(gr + i);
        const float4 g1 = *reinterpret_cast<const float4*>(gr + i + 4);
        uint4 yraw;
        auto* yv = reinterpret_cast<__nv_bfloat162*>(&yraw);
        float2 f0 = __bfloat1622float2(xv[0]);
        float2 f1 = __bfloat1622float2(xv[1]);
        float2 f2 = __bfloat1622float2(xv[2]);
        float2 f3 = __bfloat1622float2(xv[3]);
        yv[0] = __floats2bfloat162_rn(f0.x * inv * g0.x, f0.y * inv * g0.y);
        yv[1] = __floats2bfloat162_rn(f1.x * inv * g0.z, f1.y * inv * g0.w);
        yv[2] = __floats2bfloat162_rn(f2.x * inv * g1.x, f2.y * inv * g1.y);
        yv[3] = __floats2bfloat162_rn(f3.x * inv * g1.z, f3.y * inv * g1.w);
        *reinterpret_cast<uint4*>(yr + i) = yraw;
    }
}

// Tiled-NT uint4-vectorized HC W_down [R, 4H] + W_inj [4, 4H]: reads W_down ONCE for ALL NT tokens!
// Cuts T=8 HBM reads by 8x (2.72 GB -> 0.34 GB across 81 calls) and vectorizes 4x wider loads!
template <int NT>
__global__ void hc_down_inj_tiled_kernel(
    const __nv_bfloat16* __restrict__ X_norm, // [NT, 4*H]
    const __nv_bfloat16* __restrict__ W_down, // [R, 4*H]
    const __nv_bfloat16* __restrict__ W_inj,  // [4, 4*H] (nullptr if final mixer!)
    __nv_bfloat16* __restrict__ M_down,       // [NT, R]
    float* __restrict__ Inj_out,              // [NT, 4] (nullptr if final mixer!)
    int H4, int R
) {
    const int row = blockIdx.x; // 0 .. R + 3
    const int tid = threadIdx.x; // 256 threads
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool is_inj = (row >= R);
    if (is_inj && (W_inj == nullptr || Inj_out == nullptr)) return;
    const int r = is_inj ? (row - R) : row;
    const __nv_bfloat16* wr = (is_inj ? W_inj : W_down) + static_cast<size_t>(r) * H4;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int i = tid * 8; i < H4; i += 256 * 8) {
        const uint4 wraw = *reinterpret_cast<const uint4*>(wr + i);
        const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        float2 w0 = __bfloat1622float2(wv[0]);
        float2 w1 = __bfloat1622float2(wv[1]);
        float2 w2 = __bfloat1622float2(wv[2]);
        float2 w3 = __bfloat1622float2(wv[3]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(t) * H4 + i);
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            float2 x0 = __bfloat1622float2(xv[0]);
            float2 x1 = __bfloat1622float2(xv[1]);
            float2 x2 = __bfloat1622float2(xv[2]);
            float2 x3 = __bfloat1622float2(xv[3]);
            acc[t] = fmaf(x0.x, w0.x, acc[t]);
            acc[t] = fmaf(x0.y, w0.y, acc[t]);
            acc[t] = fmaf(x1.x, w1.x, acc[t]);
            acc[t] = fmaf(x1.y, w1.y, acc[t]);
            acc[t] = fmaf(x2.x, w2.x, acc[t]);
            acc[t] = fmaf(x2.y, w2.y, acc[t]);
            acc[t] = fmaf(x3.x, w3.x, acc[t]);
            acc[t] = fmaf(x3.y, w3.y, acc[t]);
        }
    }

    __shared__ float sm[NT][8];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) sm[t][warp] = v;
    }
    __syncthreads();

    if (tid < NT) {
        const int t = tid;
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) v += sm[t][w];
        float scaled = v * 0.25f;
        if (is_inj) {
            Inj_out[static_cast<size_t>(t) * 4 + r] = scaled;
        } else {
            M_down[static_cast<size_t>(t) * R + r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
        }
    }
}

// MEGA-FUSED Tiled-NT HC W_up + Sigmoid Gate + 4-Stream Readout Collapse -> Y[NT, H] directly!
// NEVER materializes [NT, 4*H] Gate in HBM, NEVER recomputes RMSNorm, reads W_up ONCE for ALL NT tokens!
// Works for BOTH layer HC readouts AND final `hyper_connection_mixer` collapse (H=2048/2560, R=64/256/320)!
template <int NT>
__global__ void hc_up_mix_tiled_kernel(
    const __nv_bfloat16* __restrict__ M_down, // [NT, R] (L2-hot: <= 5 KB!)
    const __nv_bfloat16* __restrict__ W_up,   // [4*H, R]
    const __nv_bfloat16* __restrict__ X_norm, // [NT, 4*H] (L2-hot: <= 160 KB!)
    __nv_bfloat16* __restrict__ Y_out,        // [NT, H]
    int H, int R
) {
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + warp; // channel 0..H-1 (512 CTAs for H=2048 -> 3 full waves on 170 SMs!)
    if (i >= H) return;

    const int H4 = 4 * H;
    float y_acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) y_acc[t] = 0.0f;

    // Fast path for R <= 256 (Qwen4-35B R=256 & mini R=64): stage M_down[NT][R] in __shared__ (<= 4 KB!)
    // Eliminates 64-reg spill at NT=8 while keeping 100% SM occupancy across all 170 SMs!
    if (R <= 256) {
        __shared__ __nv_bfloat16 sh_m[NT][256];
        const int tid = threadIdx.x; // 0..127
        const int total_u4 = (NT * R) >> 3;
        for (int idx = tid; idx < total_u4; idx += 128) {
            const int t_idx = idx / (R >> 3);
            const int k_idx = (idx % (R >> 3)) * 8;
            *reinterpret_cast<uint4*>(&sh_m[t_idx][k_idx]) =
                *reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(t_idx) * R + k_idx);
        }
        __syncthreads();

        const int k = lane * 8;
        const bool valid_k = (k < R);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float g_acc[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) g_acc[t] = 0.0f;
            if (valid_k) {
                const uint4 wraw = *reinterpret_cast<const uint4*>(W_up + static_cast<size_t>(s * H + i) * R + k);
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                float2 w0 = __bfloat1622float2(wv[0]);
                float2 w1 = __bfloat1622float2(wv[1]);
                float2 w2 = __bfloat1622float2(wv[2]);
                float2 w3 = __bfloat1622float2(wv[3]);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint4 mraw = *reinterpret_cast<const uint4*>(&sh_m[t][k]);
                    const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                    float2 m0 = __bfloat1622float2(mv[0]);
                    float2 m1 = __bfloat1622float2(mv[1]);
                    float2 m2 = __bfloat1622float2(mv[2]);
                    float2 m3 = __bfloat1622float2(mv[3]);
                    float a = fmaf(m0.x, w0.x, 0.0f);
                    a = fmaf(m0.y, w0.y, a);
                    a = fmaf(m1.x, w1.x, a);
                    a = fmaf(m1.y, w1.y, a);
                    a = fmaf(m2.x, w2.x, a);
                    a = fmaf(m2.y, w2.y, a);
                    a = fmaf(m3.x, w3.x, a);
                    a = fmaf(m3.y, w3.y, a);
                    g_acc[t] = a;
                }
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float v = g_acc[t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) {
                    float xn = __bfloat162float(X_norm[static_cast<size_t>(t) * H4 + s * H + i]);
                    y_acc[t] = fmaf(xn, 1.0f / (1.0f + __expf(-v)), y_acc[t]);
                }
            }
        }
    } else {
        // General path for R > 256 (e.g. Flash-Next-125B R=320!)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float g_acc[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) g_acc[t] = 0.0f;
            const __nv_bfloat16* wr = W_up + static_cast<size_t>(s * H + i) * R;
            for (int k = lane * 8; k < R; k += 256) {
                const uint4 wraw = *reinterpret_cast<const uint4*>(wr + k);
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                float2 w0 = __bfloat1622float2(wv[0]);
                float2 w1 = __bfloat1622float2(wv[1]);
                float2 w2 = __bfloat1622float2(wv[2]);
                float2 w3 = __bfloat1622float2(wv[3]);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint4 mraw = *reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(t) * R + k);
                    const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                    float2 m0 = __bfloat1622float2(mv[0]);
                    float2 m1 = __bfloat1622float2(mv[1]);
                    float2 m2 = __bfloat1622float2(mv[2]);
                    float2 m3 = __bfloat1622float2(mv[3]);
                    g_acc[t] = fmaf(m0.x, w0.x, g_acc[t]);
                    g_acc[t] = fmaf(m0.y, w0.y, g_acc[t]);
                    g_acc[t] = fmaf(m1.x, w1.x, g_acc[t]);
                    g_acc[t] = fmaf(m1.y, w1.y, g_acc[t]);
                    g_acc[t] = fmaf(m2.x, w2.x, g_acc[t]);
                    g_acc[t] = fmaf(m2.y, w2.y, g_acc[t]);
                    g_acc[t] = fmaf(m3.x, w3.x, g_acc[t]);
                    g_acc[t] = fmaf(m3.y, w3.y, g_acc[t]);
                }
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float v = g_acc[t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) {
                    float xn = __bfloat162float(X_norm[static_cast<size_t>(t) * H4 + s * H + i]);
                    y_acc[t] = fmaf(xn, 1.0f / (1.0f + __expf(-v)), y_acc[t]);
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            Y_out[static_cast<size_t>(t) * H + i] = __float2bfloat16(y_acc[t] * 0.25f);
        }
    }
}

// ============================================================================
// North Star Rocket #4: Row-Scaled INT8 Dynamic HC (`FMT_INT8_ROW`) + PDL!
// Cuts HC W_down + W_up HBM reads in HALF (680 MB -> 340 MB across 81 calls, -340 MiB VRAM!)
// ============================================================================
template <int NT>
__global__ void hc_down_inj_int8_tiled_kernel(
    const __nv_bfloat16* __restrict__ X_norm,    // [NT, 4*H]
    const int8_t* __restrict__ W_down_q8,        // [R, 4*H]
    const float* __restrict__ W_down_sc,         // [R]
    const __nv_bfloat16* __restrict__ W_inj,     // [4, 4*H] exact BF16 (nullptr if final mixer!)
    __nv_bfloat16* __restrict__ M_down,          // [NT, R]
    float* __restrict__ Inj_out,                 // [NT, 4] (nullptr if final mixer!)
    int H4, int R
) {
    const int row = blockIdx.x; // 0 .. R + 3
    const int tid = threadIdx.x; // 256 threads
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool is_inj = (row >= R);
    if (is_inj && (W_inj == nullptr || Inj_out == nullptr)) return;
    const int r = is_inj ? (row - R) : row;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if (is_inj) {
        const __nv_bfloat16* wr = W_inj + static_cast<size_t>(r) * H4;
        for (int i = tid * 8; i < H4; i += 256 * 8) {
            const uint4 wraw = *reinterpret_cast<const uint4*>(wr + i);
            const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
            float2 w0 = __bfloat1622float2(wv[0]);
            float2 w1 = __bfloat1622float2(wv[1]);
            float2 w2 = __bfloat1622float2(wv[2]);
            float2 w3 = __bfloat1622float2(wv[3]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(t) * H4 + i);
                const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                float2 x0 = __bfloat1622float2(xv[0]);
                float2 x1 = __bfloat1622float2(xv[1]);
                float2 x2 = __bfloat1622float2(xv[2]);
                float2 x3 = __bfloat1622float2(xv[3]);
                acc[t] = fmaf(x0.x, w0.x, acc[t]); acc[t] = fmaf(x0.y, w0.y, acc[t]);
                acc[t] = fmaf(x1.x, w1.x, acc[t]); acc[t] = fmaf(x1.y, w1.y, acc[t]);
                acc[t] = fmaf(x2.x, w2.x, acc[t]); acc[t] = fmaf(x2.y, w2.y, acc[t]);
                acc[t] = fmaf(x3.x, w3.x, acc[t]); acc[t] = fmaf(x3.y, w3.y, acc[t]);
            }
        }
    } else {
        const int8_t* wr = W_down_q8 + static_cast<size_t>(r) * H4;
        // 8 int8 weights/thread (int2 = 8 B, 2x less HBM than BF16 uint4) + 1 single uint4 X_norm load -> ZERO register spill!
        for (int i = tid * 8; i < H4; i += 256 * 8) {
            const int2 wraw = *reinterpret_cast<const int2*>(wr + i);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wraw);
            float w0 = static_cast<float>(wb[0]), w1 = static_cast<float>(wb[1]);
            float w2 = static_cast<float>(wb[2]), w3 = static_cast<float>(wb[3]);
            float w4 = static_cast<float>(wb[4]), w5 = static_cast<float>(wb[5]);
            float w6 = static_cast<float>(wb[6]), w7 = static_cast<float>(wb[7]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(t) * H4 + i);
                const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                float2 x0 = __bfloat1622float2(xv[0]);
                float2 x1 = __bfloat1622float2(xv[1]);
                float2 x2 = __bfloat1622float2(xv[2]);
                float2 x3 = __bfloat1622float2(xv[3]);
                acc[t] = fmaf(x0.x, w0, acc[t]); acc[t] = fmaf(x0.y, w1, acc[t]);
                acc[t] = fmaf(x1.x, w2, acc[t]); acc[t] = fmaf(x1.y, w3, acc[t]);
                acc[t] = fmaf(x2.x, w4, acc[t]); acc[t] = fmaf(x2.y, w5, acc[t]);
                acc[t] = fmaf(x3.x, w6, acc[t]); acc[t] = fmaf(x3.y, w7, acc[t]);
            }
        }
    }

    __shared__ float sm[NT][8];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) sm[t][warp] = v;
    }
    __syncthreads();

    if (tid < NT) {
        const int t = tid;
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) v += sm[t][w];
        if (is_inj) {
            Inj_out[static_cast<size_t>(t) * 4 + r] = v * 0.25f;
        } else {
            float scaled = v * W_down_sc[r] * 0.25f;
            M_down[static_cast<size_t>(t) * R + r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
        }
    }
}

template <int NT>
__global__ void hc_up_mix_int8_tiled_kernel(
    const __nv_bfloat16* __restrict__ M_down, // [NT, R]
    const int8_t* __restrict__ W_up_q8,       // [4*H, R]
    const float* __restrict__ W_up_sc,        // [4*H]
    const __nv_bfloat16* __restrict__ X_norm, // [NT, 4*H]
    __nv_bfloat16* __restrict__ Y_out,        // [NT, H]
    int H, int R
) {
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + warp;
    if (i >= H) return;

    const int H4 = 4 * H;
    float y_acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) y_acc[t] = 0.0f;

    if constexpr (NT == 1) {
        if (R <= 256) {
            // Latency-hiding T=1 fast path: L1-cached M_down (0 __syncthreads!) + 4-stream upfront preload (1 DRAM RTT instead of 4!)
            const int k = lane * 8;
            const bool valid_k = (k < R);
            float m0x = 0.0f, m0y = 0.0f, m1x = 0.0f, m1y = 0.0f;
            float m2x = 0.0f, m2y = 0.0f, m3x = 0.0f, m3y = 0.0f;
            if (valid_k) {
                const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(M_down + k));
                const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                float2 f0 = __bfloat1622float2(mv[0]); m0x = f0.x; m0y = f0.y;
                float2 f1 = __bfloat1622float2(mv[1]); m1x = f1.x; m1y = f1.y;
                float2 f2 = __bfloat1622float2(mv[2]); m2x = f2.x; m2y = f2.y;
                float2 f3 = __bfloat1622float2(mv[3]); m3x = f3.x; m3y = f3.y;
            }
            int2 wraw[4];
            float sc[4], xn[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int row = s * H + i;
                wraw[s] = valid_k ? __ldg(reinterpret_cast<const int2*>(W_up_q8 + static_cast<size_t>(row) * R + k)) : make_int2(0, 0);
                sc[s]   = __ldg(W_up_sc + row);
                xn[s]   = (lane == 0) ? __bfloat162float(__ldg(X_norm + row)) : 0.0f;
            }
            float acc = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int8_t* wb = reinterpret_cast<const int8_t*>(&wraw[s]);
                float a = fmaf(m0x, static_cast<float>(wb[0]), 0.0f);
                a = fmaf(m0y, static_cast<float>(wb[1]), a);
                a = fmaf(m1x, static_cast<float>(wb[2]), a);
                a = fmaf(m1y, static_cast<float>(wb[3]), a);
                a = fmaf(m2x, static_cast<float>(wb[4]), a);
                a = fmaf(m2y, static_cast<float>(wb[5]), a);
                a = fmaf(m3x, static_cast<float>(wb[6]), a);
                a = fmaf(m3y, static_cast<float>(wb[7]), a);
                for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
                if (lane == 0) acc = fmaf(xn[s], 1.0f / (1.0f + __expf(-(a * sc[s]))), acc);
            }
            if (lane == 0) Y_out[i] = __float2bfloat16(acc * 0.25f);
            return;
        }
    }

    if (R <= 256) {
        __shared__ __nv_bfloat16 sh_m[NT][256];
        const int tid = threadIdx.x;
        const int total_u4 = (NT * R) >> 3;
        for (int idx = tid; idx < total_u4; idx += 128) {
            const int t_idx = idx / (R >> 3);
            const int k_idx = (idx % (R >> 3)) * 8;
            *reinterpret_cast<uint4*>(&sh_m[t_idx][k_idx]) =
                *reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(t_idx) * R + k_idx);
        }
        __syncthreads();

        const int k = lane * 8;
        const bool valid_k = (k < R);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int row = s * H + i;
            float g_acc[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) g_acc[t] = 0.0f;
            if (valid_k) {
                const int2 wraw = *reinterpret_cast<const int2*>(W_up_q8 + static_cast<size_t>(row) * R + k);
                const int8_t* wb = reinterpret_cast<const int8_t*>(&wraw);
                float wf0 = static_cast<float>(wb[0]), wf1 = static_cast<float>(wb[1]);
                float wf2 = static_cast<float>(wb[2]), wf3 = static_cast<float>(wb[3]);
                float wf4 = static_cast<float>(wb[4]), wf5 = static_cast<float>(wb[5]);
                float wf6 = static_cast<float>(wb[6]), wf7 = static_cast<float>(wb[7]);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint4 mraw = *reinterpret_cast<const uint4*>(&sh_m[t][k]);
                    const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                    float2 m0 = __bfloat1622float2(mv[0]);
                    float2 m1 = __bfloat1622float2(mv[1]);
                    float2 m2 = __bfloat1622float2(mv[2]);
                    float2 m3 = __bfloat1622float2(mv[3]);
                    float a = fmaf(m0.x, wf0, 0.0f);
                    a = fmaf(m0.y, wf1, a);
                    a = fmaf(m1.x, wf2, a);
                    a = fmaf(m1.y, wf3, a);
                    a = fmaf(m2.x, wf4, a);
                    a = fmaf(m2.y, wf5, a);
                    a = fmaf(m3.x, wf6, a);
                    a = fmaf(m3.y, wf7, a);
                    g_acc[t] = a;
                }
            }
            const float row_sc = W_up_sc[row];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float v = g_acc[t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) {
                    float xn = __bfloat162float(X_norm[static_cast<size_t>(t) * H4 + row]);
                    y_acc[t] = fmaf(xn, 1.0f / (1.0f + __expf(-(v * row_sc))), y_acc[t]);
                }
            }
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int row = s * H + i;
            float g_acc[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) g_acc[t] = 0.0f;
            const int8_t* wr = W_up_q8 + static_cast<size_t>(row) * R;
            for (int k = lane * 8; k < R; k += 256) {
                const int2 wraw = *reinterpret_cast<const int2*>(wr + k);
                const int8_t* wb = reinterpret_cast<const int8_t*>(&wraw);
                float wf0 = static_cast<float>(wb[0]), wf1 = static_cast<float>(wb[1]);
                float wf2 = static_cast<float>(wb[2]), wf3 = static_cast<float>(wb[3]);
                float wf4 = static_cast<float>(wb[4]), wf5 = static_cast<float>(wb[5]);
                float wf6 = static_cast<float>(wb[6]), wf7 = static_cast<float>(wb[7]);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint4 mraw = *reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(t) * R + k);
                    const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                    float2 m0 = __bfloat1622float2(mv[0]);
                    float2 m1 = __bfloat1622float2(mv[1]);
                    float2 m2 = __bfloat1622float2(mv[2]);
                    float2 m3 = __bfloat1622float2(mv[3]);
                    g_acc[t] = fmaf(m0.x, wf0, g_acc[t]); g_acc[t] = fmaf(m0.y, wf1, g_acc[t]);
                    g_acc[t] = fmaf(m1.x, wf2, g_acc[t]); g_acc[t] = fmaf(m1.y, wf3, g_acc[t]);
                    g_acc[t] = fmaf(m2.x, wf4, g_acc[t]); g_acc[t] = fmaf(m2.y, wf5, g_acc[t]);
                    g_acc[t] = fmaf(m3.x, wf6, g_acc[t]); g_acc[t] = fmaf(m3.y, wf7, g_acc[t]);
                }
            }
            const float row_sc = W_up_sc[row];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float v = g_acc[t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) {
                    float xn = __bfloat162float(X_norm[static_cast<size_t>(t) * H4 + row]);
                    y_acc[t] = fmaf(xn, 1.0f / (1.0f + __expf(-(v * row_sc))), y_acc[t]);
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            Y_out[static_cast<size_t>(t) * H + i] = __float2bfloat16(y_acc[t] * 0.25f);
        }
    }
}

// ============================================================================
// Lane W1-B: Streaming L2-Evict-First 16B HC-Down + Fused WHT-64 HC-Up (T=1)
//   - `hc_down_inj_int8_stream_t1_kernel`: 16B `ldg_stream_i4` (`L2::evict_first`) on W_down.q8 + `ldg_stream_u4` on W_inj
//     (2x wider loads than int2, 2x upfront prefetch for H4=8192 -> 100% of W_down in flight, zero L2 thrash!)
//   - `hc_up_mix_int8_h64_t1_kernel`: H/64 CTAs x 512 threads (32 half-warps, 16 threads/row x 16B `ldg_stream_i4`),
//     8x upfront prefetch for R=256 + fused in-register WHT-64 -> writes BOTH Y_out (BF16) and Y_rot (FP16) in 1 launch!
// ============================================================================
__global__ void hc_down_inj_int8_stream_t1_kernel(
    const __nv_bfloat16* __restrict__ X_norm,    // [1, 4*H]
    const int8_t* __restrict__ W_down_q8,        // [R, 4*H]
    const float* __restrict__ W_down_sc,         // [R]
    const __nv_bfloat16* __restrict__ W_inj,     // [4, 4*H] exact BF16 (nullptr if final mixer!)
    __nv_bfloat16* __restrict__ M_down,          // [1, R]
    float* __restrict__ Inj_out,                 // [1, 4] (nullptr if final mixer!)
    int H4, int R
) {
    const int row  = blockIdx.x; // 0 .. R + 3
    const int tid  = threadIdx.x; // 256 threads
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool is_inj = (row >= R);
    if (is_inj && (W_inj == nullptr || Inj_out == nullptr)) return;
    const int r = is_inj ? (row - R) : row;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float acc = 0.0f;
    if (is_inj) {
        const __nv_bfloat16* wr = W_inj + static_cast<size_t>(r) * H4;
        for (int i = tid * 8; i < H4; i += 256 * 8) {
            const uint4 wraw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr + i), l2_pol);
            const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_norm + i));
            const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __bfloat1622float2(wv[p]);
                float2 xf = __bfloat1622float2(xv[p]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
    } else {
        const int8_t* wr = W_down_q8 + static_cast<size_t>(r) * H4;
        auto accum16 = [&](const int4& wraw, int i) {
            const uint4 xraw0 = __ldg(reinterpret_cast<const uint4*>(X_norm + i));
            const uint4 xraw1 = __ldg(reinterpret_cast<const uint4*>(X_norm + i + 8));
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wraw);
            const auto* xv0 = reinterpret_cast<const __nv_bfloat162*>(&xraw0);
            const auto* xv1 = reinterpret_cast<const __nv_bfloat162*>(&xraw1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv0[p]);
                acc = fmaf(xf.x, static_cast<float>(wb[p * 2 + 0]), acc);
                acc = fmaf(xf.y, static_cast<float>(wb[p * 2 + 1]), acc);
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv1[p]);
                acc = fmaf(xf.x, static_cast<float>(wb[8 + p * 2 + 0]), acc);
                acc = fmaf(xf.y, static_cast<float>(wb[8 + p * 2 + 1]), acc);
            }
        };
        if (H4 == 8192) {
            // Upfront 2x int4 prefetch -> 100% of W_down_q8 (2.0 MB) in flight in 1 RTT!
            const int i0 = tid * 16;
            const int i1 = i0 + 4096;
            const int4 w0 = ldg_stream_i4(reinterpret_cast<const int4*>(wr + i0), l2_pol);
            const int4 w1 = ldg_stream_i4(reinterpret_cast<const int4*>(wr + i1), l2_pol);
            accum16(w0, i0);
            accum16(w1, i1);
        } else {
            for (int i = tid * 16; i < H4; i += 256 * 16) {
                const int4 wraw = ldg_stream_i4(reinterpret_cast<const int4*>(wr + i), l2_pol);
                accum16(wraw, i);
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        float v = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        if (is_inj) {
            Inj_out[r] = v * 0.25f;
        } else {
            float scaled = v * __ldg(W_down_sc + r) * 0.25f;
            M_down[r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
        }
    }
}

template <bool FUSE_H64_ROT>
__global__ void __launch_bounds__(512, 1) hc_up_mix_int8_h64_t1_kernel(
    const __nv_bfloat16* __restrict__ M_down, // [1, R]
    const int8_t* __restrict__ W_up_q8,       // [4*H, R]
    const float* __restrict__ W_up_sc,        // [4*H]
    const __nv_bfloat16* __restrict__ X_norm, // [1, 4*H]
    __nv_bfloat16* __restrict__ Y_out,        // [1, H]
    __half* __restrict__ Y_rot,               // [1, H] (used if FUSE_H64_ROT)
    int H, int R
) {
    const int i_base = blockIdx.x * 64;
    if (i_base >= H) return;

    const int tid = threadIdx.x; // 512 threads = 32 half-warps (16 threads/row)
    const int hw  = tid >> 4;    // 0..31 -> handles channels ch0=hw and ch1=hw+32
    const int hl  = tid & 15;    // 0..15 -> 16B int4 chunk (k = hl*16)
    const int ch0 = hw;
    const int ch1 = hw + 32;

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    __shared__ float sh_y[64];

    float y0 = 0.0f;
    float y1 = 0.0f;

    if (R == 256) {
        // Load M_down[hl*16 .. hl*16+15] ONCE into registers (16 floats, reused across all 8 rows!)
        const int k = hl * 16;
        const uint4 mr0 = __ldg(reinterpret_cast<const uint4*>(M_down + k));
        const uint4 mr1 = __ldg(reinterpret_cast<const uint4*>(M_down + k + 8));
        const auto* mv0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
        const auto* mv1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
        float m[16];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f0 = __bfloat1622float2(mv0[p]);
            float2 f1 = __bfloat1622float2(mv1[p]);
            m[p * 2 + 0]     = f0.x; m[p * 2 + 1]     = f0.y;
            m[8 + p * 2 + 0] = f1.x; m[8 + p * 2 + 1] = f1.y;
        }

        // Upfront 8x int4 streaming prefetch (4 streams x 2 channels = 128B/thread -> 100% of W_up_q8 in flight!)
        int4 w0[4], w1[4];
        float sc0[4], sc1[4], xn0[4], xn1[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r0 = s * H + i_base + ch0;
            const int r1 = s * H + i_base + ch1;
            w0[s]  = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(r0) * 256 + k), l2_pol);
            w1[s]  = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(r1) * 256 + k), l2_pol);
            sc0[s] = __ldg(W_up_sc + r0);
            sc1[s] = __ldg(W_up_sc + r1);
            xn0[s] = (hl == 0) ? __bfloat162float(__ldg(X_norm + r0)) : 0.0f;
            xn1[s] = (hl == 0) ? __bfloat162float(__ldg(X_norm + r1)) : 0.0f;
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int8_t* wb0 = reinterpret_cast<const int8_t*>(&w0[s]);
            const int8_t* wb1 = reinterpret_cast<const int8_t*>(&w1[s]);
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (int q = 0; q < 16; ++q) {
                a0 = fmaf(m[q], static_cast<float>(wb0[q]), a0);
                a1 = fmaf(m[q], static_cast<float>(wb1[q]), a1);
            }
            a0 += __shfl_down_sync(0xffffffffu, a0, 8, 16);
            a0 += __shfl_down_sync(0xffffffffu, a0, 4, 16);
            a0 += __shfl_down_sync(0xffffffffu, a0, 2, 16);
            a0 += __shfl_down_sync(0xffffffffu, a0, 1, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 8, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 4, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 2, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 1, 16);
            if (hl == 0) {
                y0 = fmaf(xn0[s], 1.0f / (1.0f + __expf(-(a0 * sc0[s]))), y0);
                y1 = fmaf(xn1[s], 1.0f / (1.0f + __expf(-(a1 * sc1[s]))), y1);
            }
        }
    } else {
        // General R (multiple of 16: e.g. R=64 or Flash-Next R=320)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r0 = s * H + i_base + ch0;
            const int r1 = s * H + i_base + ch1;
            float a0 = 0.0f, a1 = 0.0f;
            for (int k = hl * 16; k < R; k += 256) {
                const uint4 mr0 = __ldg(reinterpret_cast<const uint4*>(M_down + k));
                const uint4 mr1 = __ldg(reinterpret_cast<const uint4*>(M_down + k + 8));
                const int4 wr0  = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(r0) * R + k), l2_pol);
                const int4 wr1  = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(r1) * R + k), l2_pol);
                const auto* mv0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
                const auto* mv1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
                const int8_t* wb0 = reinterpret_cast<const int8_t*>(&wr0);
                const int8_t* wb1 = reinterpret_cast<const int8_t*>(&wr1);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f0 = __bfloat1622float2(mv0[p]);
                    a0 = fmaf(f0.x, static_cast<float>(wb0[p * 2 + 0]), a0);
                    a0 = fmaf(f0.y, static_cast<float>(wb0[p * 2 + 1]), a0);
                    a1 = fmaf(f0.x, static_cast<float>(wb1[p * 2 + 0]), a1);
                    a1 = fmaf(f0.y, static_cast<float>(wb1[p * 2 + 1]), a1);
                }
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f1 = __bfloat1622float2(mv1[p]);
                    a0 = fmaf(f1.x, static_cast<float>(wb0[8 + p * 2 + 0]), a0);
                    a0 = fmaf(f1.y, static_cast<float>(wb0[8 + p * 2 + 1]), a0);
                    a1 = fmaf(f1.x, static_cast<float>(wb1[8 + p * 2 + 0]), a1);
                    a1 = fmaf(f1.y, static_cast<float>(wb1[8 + p * 2 + 1]), a1);
                }
            }
            a0 += __shfl_down_sync(0xffffffffu, a0, 8, 16);
            a0 += __shfl_down_sync(0xffffffffu, a0, 4, 16);
            a0 += __shfl_down_sync(0xffffffffu, a0, 2, 16);
            a0 += __shfl_down_sync(0xffffffffu, a0, 1, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 8, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 4, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 2, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 1, 16);
            if (hl == 0) {
                const float sc0 = __ldg(W_up_sc + r0);
                const float sc1 = __ldg(W_up_sc + r1);
                const float xn0 = __bfloat162float(__ldg(X_norm + r0));
                const float xn1 = __bfloat162float(__ldg(X_norm + r1));
                y0 = fmaf(xn0, 1.0f / (1.0f + __expf(-(a0 * sc0))), y0);
                y1 = fmaf(xn1, 1.0f / (1.0f + __expf(-(a1 * sc1))), y1);
            }
        }
    }

    if (hl == 0) {
        sh_y[ch0] = y0 * 0.25f;
        sh_y[ch1] = y1 * 0.25f;
    }
    __syncthreads();

    if (tid < 32) {
        const int c0 = tid * 2;
        float a = sh_y[c0];
        float b = sh_y[c0 + 1];
        *reinterpret_cast<__nv_bfloat162*>(Y_out + i_base + c0) = __floats2bfloat162_rn(a, b);
        if constexpr (FUSE_H64_ROT) {
            wht64_warp(a, b);
            *reinterpret_cast<__half2*>(Y_rot + i_base + c0) = __floats2half2_rn(a, b);
        }
    }
}

// ============================================================================
// Blackwell Tensor-Core `m16n8k16.f32.f16.f16.f32` Dynamic HC INT8 Kernels (T=8)
// Uses 0x6400 FP16 magic-bias unpack (exact for ALL int8_t in [-128..127], ZERO activation quant error!)
// and 100%-coalesced int4 SMEM staging: 1.55x faster HC_Down + 1.64x faster HC_Up inside CUDA Graphs!
// ============================================================================
__device__ __forceinline__ uint32_t hc_unpack_i8x2_to_fp16x2_u32(uint32_t low16, __half2 bias) {
    uint32_t u = low16 ^ 0x8080u;
    uint32_t h = 0x64006400u | (u & 0xFFu) | ((u & 0xFF00u) << 8);
    __half2 v = __hadd2(*reinterpret_cast<const __half2*>(&h), bias);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <bool FULL_TILE = true, int T_MAX = 8>
__global__ void hc_down_inj_int8_tc_v3_splitk_kernel(
    const __nv_bfloat16* __restrict__ X_norm, // [nt, H4]
    const int8_t* __restrict__ W_down_q8,     // [R, H4]
    const __nv_bfloat16* __restrict__ W_inj,  // [4, H4] (nullptr if final mixer!)
    float* __restrict__ partial,              // [SK, R_tot, T_MAX] (R_tot = R + (W_inj ? 4 : 0))
    int H4, int R, int R_tot, int SK, int nt = T_MAX,
    const float* __restrict__ W_down_sc = nullptr,
    __nv_bfloat16* __restrict__ M_down = nullptr,
    float* __restrict__ Inj_out = nullptr,
    uint32_t* __restrict__ sk_done = nullptr
) {
    constexpr int N_TILES = T_MAX / 8;
    const int bx = blockIdx.x;
    const int sk = blockIdx.y;
    const int k_per_cta = H4 / SK;
    const int k_beg = sk * k_per_cta;
    const int k_end = k_beg + k_per_cta;
    const int tid = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5, lane = tid & 31;

    // Optional final blockIdx.x == R/16 computes the 4 BF16 W_inj rows in parallel (0 extra latency!)
    if (bx * 16 >= R) {
        if (W_inj == nullptr) return;
        if (warp < 4) {
            const int r = warp; // 0..3
            const __nv_bfloat16* wr = W_inj + static_cast<size_t>(r) * H4;
            float acc[T_MAX];
            #pragma unroll
            for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;
            for (int i = k_beg + lane * 8; i < k_end; i += 256) {
                const uint4 wraw = *reinterpret_cast<const uint4*>(wr + i);
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                float2 w0 = __bfloat1622float2(wv[0]), w1 = __bfloat1622float2(wv[1]);
                float2 w2 = __bfloat1622float2(wv[2]), w3 = __bfloat1622float2(wv[3]);
                #pragma unroll
                for (int t = 0; t < T_MAX; ++t) {
                    if (FULL_TILE || t < nt) {
                        const uint4 xraw = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(t) * H4 + i);
                        const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                        float2 x0 = __bfloat1622float2(xv[0]), x1 = __bfloat1622float2(xv[1]);
                        float2 x2 = __bfloat1622float2(xv[2]), x3 = __bfloat1622float2(xv[3]);
                        acc[t] = fmaf(x0.x, w0.x, acc[t]); acc[t] = fmaf(x0.y, w0.y, acc[t]);
                        acc[t] = fmaf(x1.x, w1.x, acc[t]); acc[t] = fmaf(x1.y, w1.y, acc[t]);
                        acc[t] = fmaf(x2.x, w2.x, acc[t]); acc[t] = fmaf(x2.y, w2.y, acc[t]);
                        acc[t] = fmaf(x3.x, w3.x, acc[t]); acc[t] = fmaf(x3.y, w3.y, acc[t]);
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                float v = acc[t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) partial[(static_cast<size_t>(sk) * R_tot + (R + r)) * T_MAX + t] = v;
            }
        }
        if (sk_done != nullptr) {
            __threadfence();
            __syncthreads();
            __shared__ int sh_is_last_inj;
            if (tid == 0) {
                uint32_t prev = atomicAdd(&sk_done[bx], 1u);
                sh_is_last_inj = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
                if (sh_is_last_inj) sk_done[bx] = 0u;
            }
            __syncthreads();
            if (sh_is_last_inj && Inj_out != nullptr && tid < 4 * T_MAX) {
                constexpr int TK_MASK = T_MAX - 1;
                constexpr int RR_SH   = (T_MAX == 16) ? 4 : 3;
                const int r = tid >> RR_SH, tk = tid & TK_MASK;
                if (FULL_TILE || tk < nt) {
                    float v = 0.0f;
                    for (int s = 0; s < SK; ++s) {
                        v += __ldcg(&partial[(static_cast<size_t>(s) * R_tot + (R + r)) * T_MAX + tk]);
                    }
                    Inj_out[static_cast<size_t>(tk) * 4 + r] = v * 0.25f;
                }
            }
        }
        return;
    }

    const int r_base = bx * 16;
    const int g = lane >> 2, t = lane & 3;
    __shared__ int8_t sh_w[16][256];
    __shared__ __half sh_x[T_MAX][256];

    const int w_row = tid >> 4, w_col = (tid & 15) * 16;
    const __half2 bias = __float2half2_rn(-1152.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    if (k_per_cta == 1024) {
        // Latency-hiding 4x upfront W_down prefetch (H4=8192, SK=8): 4 serialized DRAM RTTs -> 1!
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
            #pragma unroll
            for (int pt = 0; pt < N_TILES; ++pt) {
                const int x_row = (tid >> 5) + pt * 8;
                const int x_col = (tid & 31) * 8;
                __half2* xdst = reinterpret_cast<__half2*>(&sh_x[x_row][x_col]);
                if (FULL_TILE || x_row < nt) {
                    uint4 xraw = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(x_row) * H4 + k0 + x_col);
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
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                const int kc = wk + ks;
                uint32_t p0 = *reinterpret_cast<const uint16_t*>(&sh_w[g][kc + t * 2]);
                uint32_t p1 = *reinterpret_cast<const uint16_t*>(&sh_w[g + 8][kc + t * 2]);
                uint32_t p2 = *reinterpret_cast<const uint16_t*>(&sh_w[g][kc + 8 + t * 2]);
                uint32_t p3 = *reinterpret_cast<const uint16_t*>(&sh_w[g + 8][kc + 8 + t * 2]);
                uint32_t a0 = hc_unpack_i8x2_to_fp16x2_u32(p0, bias);
                uint32_t a1 = hc_unpack_i8x2_to_fp16x2_u32(p1, bias);
                uint32_t a2 = hc_unpack_i8x2_to_fp16x2_u32(p2, bias);
                uint32_t a3 = hc_unpack_i8x2_to_fp16x2_u32(p3, bias);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[nt_i * 8 + g][kc + t * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[nt_i * 8 + g][kc + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            __syncthreads();
        }
    } else {
        for (int k0 = k_beg; k0 < k_end; k0 += 256) {
            *reinterpret_cast<int4*>(&sh_w[w_row][w_col]) =
                ldg_stream_i4(reinterpret_cast<const int4*>(W_down_q8 + static_cast<size_t>(r_base + w_row) * H4 + k0 + w_col), l2_pol);
            #pragma unroll
            for (int p = 0; p < N_TILES; ++p) {
                const int x_row = (tid >> 5) + p * 8;
                const int x_col = (tid & 31) * 8;
                __half2* xdst = reinterpret_cast<__half2*>(&sh_x[x_row][x_col]);
                if (FULL_TILE || x_row < nt) {
                    uint4 xraw = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(x_row) * H4 + k0 + x_col);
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
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                const int kc = wk + ks;
                uint32_t p0 = *reinterpret_cast<const uint16_t*>(&sh_w[g][kc + t * 2]);
                uint32_t p1 = *reinterpret_cast<const uint16_t*>(&sh_w[g + 8][kc + t * 2]);
                uint32_t p2 = *reinterpret_cast<const uint16_t*>(&sh_w[g][kc + 8 + t * 2]);
                uint32_t p3 = *reinterpret_cast<const uint16_t*>(&sh_w[g + 8][kc + 8 + t * 2]);
                uint32_t a0 = hc_unpack_i8x2_to_fp16x2_u32(p0, bias);
                uint32_t a1 = hc_unpack_i8x2_to_fp16x2_u32(p1, bias);
                uint32_t a2 = hc_unpack_i8x2_to_fp16x2_u32(p2, bias);
                uint32_t a3 = hc_unpack_i8x2_to_fp16x2_u32(p3, bias);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[nt_i * 8 + g][kc + t * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[nt_i * 8 + g][kc + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            __syncthreads();
        }
    }

    __shared__ float sm[8][16][T_MAX];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        sm[warp][g][nt_i * 8 + t * 2 + 0]     = d[nt_i][0];
        sm[warp][g][nt_i * 8 + t * 2 + 1]     = d[nt_i][1];
        sm[warp][g + 8][nt_i * 8 + t * 2 + 0] = d[nt_i][2];
        sm[warp][g + 8][nt_i * 8 + t * 2 + 1] = d[nt_i][3];
    }
    __syncthreads();

    if (tid < 16 * T_MAX) {
        constexpr int TK_MASK = T_MAX - 1;
        constexpr int RR_SH   = (T_MAX == 16) ? 4 : 3;
        const int rr = tid >> RR_SH, tk = tid & TK_MASK;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += sm[w][rr][tk];
        partial[(static_cast<size_t>(sk) * R_tot + (r_base + rr)) * T_MAX + tk] = sum;
    }
    if (sk_done != nullptr) {
        __threadfence();
        __syncthreads();
        __shared__ int sh_is_last;
        if (tid == 0) {
            uint32_t prev = atomicAdd(&sk_done[bx], 1u);
            sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
            if (sh_is_last) sk_done[bx] = 0u;
        }
        __syncthreads();
        if (sh_is_last && tid < 16 * T_MAX) {
            constexpr int TK_MASK = T_MAX - 1;
            constexpr int RR_SH   = (T_MAX == 16) ? 4 : 3;
            const int rr = tid >> RR_SH, tk = tid & TK_MASK;
            if (FULL_TILE || tk < nt) {
                const int r = r_base + rr;
                float v = 0.0f;
                for (int s = 0; s < SK; ++s) {
                    v += __ldcg(&partial[(static_cast<size_t>(s) * R_tot + r) * T_MAX + tk]);
                }
                const float scaled = v * W_down_sc[r] * 0.25f;
                M_down[static_cast<size_t>(tk) * R + r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
            }
        }
    }
}

template <int T_MAX = 8>
__global__ void hc_down_inj_int8_tc_epilogue_kernel(
    const float* __restrict__ partial,
    const float* __restrict__ W_down_sc,
    __nv_bfloat16* __restrict__ M_down,
    float* __restrict__ Inj_out,
    int R, int R_tot, int SK, int nt = T_MAX
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R_tot * T_MAX) return;
    constexpr int TK_MASK = T_MAX - 1;
    constexpr int R_SH    = (T_MAX == 16) ? 4 : 3;
    const int r = idx >> R_SH, tk = idx & TK_MASK;
    if (tk >= nt) return;
    float v = 0.0f;
    for (int sk = 0; sk < SK; ++sk) v += partial[(static_cast<size_t>(sk) * R_tot + r) * T_MAX + tk];
    if (r < R) {
        float scaled = v * W_down_sc[r] * 0.25f;
        M_down[static_cast<size_t>(tk) * R + r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
    } else if (Inj_out != nullptr) {
        Inj_out[static_cast<size_t>(tk) * 4 + (r - R)] = v * 0.25f;
    }
}

template <bool FULL_TILE = true, int T_MAX = 8>
__global__ void hc_up_mix_int8_tc_v3_kernel(
    const __nv_bfloat16* __restrict__ M_down,
    const int8_t* __restrict__ W_up_q8,
    const float* __restrict__ W_up_sc,
    const __nv_bfloat16* __restrict__ X_norm,
    __nv_bfloat16* __restrict__ Y_out,
    int H, int R, int nt = T_MAX
) {
    constexpr int N_TILES = T_MAX / 8;
    const int i_base = blockIdx.x * 16;
    if (i_base >= H) return;
    const int tid = threadIdx.x; // 128 threads = 4 warps (warp s = stream 0..3)
    const int s = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

    __shared__ __half sh_m[T_MAX][320];
    __shared__ int8_t sh_w[4][16][64];

    const int u4_per_row = R >> 3;
    const int tot_u4 = T_MAX * u4_per_row;
    for (int idx = tid; idx < tot_u4; idx += 128) {
        int tk = idx / u4_per_row, ki = (idx % u4_per_row) * 8;
        __half2* dst = reinterpret_cast<__half2*>(&sh_m[tk][ki]);
        if (FULL_TILE || tk < nt) {
            uint4 raw = *reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tk) * R + ki);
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
    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    if (R == 256) {
        // Latency-hiding 4x upfront W_up prefetch BEFORE __syncthreads() (overlaps sh_m load + 4 DRAM RTTs -> 1!)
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
            *reinterpret_cast<int4*>(&sh_w[s][ld_r0][ld_c]) = wr0[p];
            *reinterpret_cast<int4*>(&sh_w[s][ld_r1][ld_c]) = wr1[p];
            __syncwarp();
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                uint32_t p0 = *reinterpret_cast<const uint16_t*>(&sh_w[s][g][ks + t * 2]);
                uint32_t p1 = *reinterpret_cast<const uint16_t*>(&sh_w[s][g + 8][ks + t * 2]);
                uint32_t p2 = *reinterpret_cast<const uint16_t*>(&sh_w[s][g][ks + 8 + t * 2]);
                uint32_t p3 = *reinterpret_cast<const uint16_t*>(&sh_w[s][g + 8][ks + 8 + t * 2]);
                uint32_t a0 = hc_unpack_i8x2_to_fp16x2_u32(p0, bias);
                uint32_t a1 = hc_unpack_i8x2_to_fp16x2_u32(p1, bias);
                uint32_t a2 = hc_unpack_i8x2_to_fp16x2_u32(p2, bias);
                uint32_t a3 = hc_unpack_i8x2_to_fp16x2_u32(p3, bias);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + t * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + 8 + t * 2]);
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
    } else {
        __syncthreads();
        for (int k0 = 0; k0 < R; k0 += 64) {
            *reinterpret_cast<int4*>(&sh_w[s][ld_r0][ld_c]) = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r0) * R + k0 + ld_c), l2_pol);
            *reinterpret_cast<int4*>(&sh_w[s][ld_r1][ld_c]) = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r1) * R + k0 + ld_c), l2_pol);
            __syncwarp();

            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                uint32_t p0 = *reinterpret_cast<const uint16_t*>(&sh_w[s][g][ks + t * 2]);
                uint32_t p1 = *reinterpret_cast<const uint16_t*>(&sh_w[s][g + 8][ks + t * 2]);
                uint32_t p2 = *reinterpret_cast<const uint16_t*>(&sh_w[s][g][ks + 8 + t * 2]);
                uint32_t p3 = *reinterpret_cast<const uint16_t*>(&sh_w[s][g + 8][ks + 8 + t * 2]);
                uint32_t a0 = hc_unpack_i8x2_to_fp16x2_u32(p0, bias);
                uint32_t a1 = hc_unpack_i8x2_to_fp16x2_u32(p1, bias);
                uint32_t a2 = hc_unpack_i8x2_to_fp16x2_u32(p2, bias);
                uint32_t a3 = hc_unpack_i8x2_to_fp16x2_u32(p3, bias);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + t * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + 8 + t * 2]);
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
    }

    const int H4 = 4 * H;
    const int r0 = row_base + g, r1 = row_base + g + 8;
    const float sc0 = W_up_sc[r0], sc1 = W_up_sc[r1];
    __shared__ float sh_y[4][16][T_MAX];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0 = nt_i * 8 + t * 2, tk1 = tk0 + 1;
        sh_y[s][g][tk0]     = (FULL_TILE || tk0 < nt) ? (__bfloat162float(X_norm[static_cast<size_t>(tk0) * H4 + r0]) / (1.0f + __expf(-(d[nt_i][0] * sc0)))) : 0.0f;
        sh_y[s][g][tk1]     = (FULL_TILE || tk1 < nt) ? (__bfloat162float(X_norm[static_cast<size_t>(tk1) * H4 + r0]) / (1.0f + __expf(-(d[nt_i][1] * sc0)))) : 0.0f;
        sh_y[s][g + 8][tk0] = (FULL_TILE || tk0 < nt) ? (__bfloat162float(X_norm[static_cast<size_t>(tk0) * H4 + r1]) / (1.0f + __expf(-(d[nt_i][2] * sc1)))) : 0.0f;
        sh_y[s][g + 8][tk1] = (FULL_TILE || tk1 < nt) ? (__bfloat162float(X_norm[static_cast<size_t>(tk1) * H4 + r1]) / (1.0f + __expf(-(d[nt_i][3] * sc1)))) : 0.0f;
    }
    __syncthreads();

    const int ch = tid >> 3, tk0 = tid & 7;
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk = nt_i * 8 + tk0;
        if (FULL_TILE || tk < nt) {
            float sum = (sh_y[0][ch][tk] + sh_y[1][ch][tk] + sh_y[2][ch][tk] + sh_y[3][ch][tk]) * 0.25f;
            Y_out[static_cast<size_t>(tk) * H + i_base + ch] = __float2bfloat16(sum);
        }
    }
}

// Lane W1-B: Fused TC HC-Up + Inline WHT-64 for T=2..16 (H/64 CTAs x 512 threads = 4 ch-tiles x 4 streams!)
//   - Same 512 total warps across grid, 4x fewer M_down loads, `ldg_stream_i4` (`evict_first`) on W_up.q8
//   - Fuses WHT-64 directly in the warp-per-token epilogue -> writes BOTH Y_out (BF16) and Y_rot (FP16) with ZERO extra launch!
template <bool FULL_TILE = true, int T_MAX = 8, bool FUSE_H64_ROT = true>
__global__ void __launch_bounds__(512, 1) hc_up_mix_int8_tc_v3_h64_kernel(
    const __nv_bfloat16* __restrict__ M_down,
    const int8_t* __restrict__ W_up_q8,
    const float* __restrict__ W_up_sc,
    const __nv_bfloat16* __restrict__ X_norm,
    __nv_bfloat16* __restrict__ Y_out,
    __half* __restrict__ Y_rot,
    int H, int R, int nt = T_MAX
) {
    constexpr int N_TILES = T_MAX / 8;
    const int i_base = blockIdx.x * 64;
    if (i_base >= H) return;

    const int tid  = threadIdx.x; // 512 threads = 16 warps (4 channel-tiles x 4 HC streams)
    const int warp = tid >> 5;    // 0..15
    const int cn   = warp >> 2;   // 0..3 -> 16-ch tile within 64-ch WHT block
    const int s    = warp & 3;    // 0..3 -> HC stream 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ __half sh_m[T_MAX][320];
    union ShUpH64 {
        int8_t w[16][16][64];     // 16,384 B (1 per warp!)
        float  y[4][T_MAX][65];   //  8,320 B (T=8) or 16,640 B (T=16), padded +1 for zero bank conflicts!
    };
    __shared__ ShUpH64 sh;

    const int u4_per_row = R >> 3;
    const int tot_u4 = T_MAX * u4_per_row;
    for (int idx = tid; idx < tot_u4; idx += 512) {
        int tk = idx / u4_per_row, ki = (idx % u4_per_row) * 8;
        __half2* dst = reinterpret_cast<__half2*>(&sh_m[tk][ki]);
        if (FULL_TILE || tk < nt) {
            uint4 raw = *reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tk) * R + ki);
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

    const int row_base = s * H + i_base + cn * 16;
    const int ld_r0 = (lane >> 2), ld_r1 = (lane >> 2) + 8, ld_c = (lane & 3) * 16;
    const __half2 bias = __float2half2_rn(-1152.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    if (R == 256) {
        int4 wr0[4], wr1[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = p * 64;
            wr0[p] = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r0) * 256 + k0 + ld_c), l2_pol);
            wr1[p] = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r1) * 256 + k0 + ld_c), l2_pol);
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = p * 64;
            *reinterpret_cast<int4*>(&sh.w[warp][ld_r0][ld_c]) = wr0[p];
            *reinterpret_cast<int4*>(&sh.w[warp][ld_r1][ld_c]) = wr1[p];
            __syncwarp();
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                uint32_t p0 = *reinterpret_cast<const uint16_t*>(&sh.w[warp][g][ks + t * 2]);
                uint32_t p1 = *reinterpret_cast<const uint16_t*>(&sh.w[warp][g + 8][ks + t * 2]);
                uint32_t p2 = *reinterpret_cast<const uint16_t*>(&sh.w[warp][g][ks + 8 + t * 2]);
                uint32_t p3 = *reinterpret_cast<const uint16_t*>(&sh.w[warp][g + 8][ks + 8 + t * 2]);
                uint32_t a0 = hc_unpack_i8x2_to_fp16x2_u32(p0, bias);
                uint32_t a1 = hc_unpack_i8x2_to_fp16x2_u32(p1, bias);
                uint32_t a2 = hc_unpack_i8x2_to_fp16x2_u32(p2, bias);
                uint32_t a3 = hc_unpack_i8x2_to_fp16x2_u32(p3, bias);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + t * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + 8 + t * 2]);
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
    } else {
        __syncthreads();
        for (int k0 = 0; k0 < R; k0 += 64) {
            *reinterpret_cast<int4*>(&sh.w[warp][ld_r0][ld_c]) =
                ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r0) * R + k0 + ld_c), l2_pol);
            *reinterpret_cast<int4*>(&sh.w[warp][ld_r1][ld_c]) =
                ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r1) * R + k0 + ld_c), l2_pol);
            __syncwarp();
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                uint32_t p0 = *reinterpret_cast<const uint16_t*>(&sh.w[warp][g][ks + t * 2]);
                uint32_t p1 = *reinterpret_cast<const uint16_t*>(&sh.w[warp][g + 8][ks + t * 2]);
                uint32_t p2 = *reinterpret_cast<const uint16_t*>(&sh.w[warp][g][ks + 8 + t * 2]);
                uint32_t p3 = *reinterpret_cast<const uint16_t*>(&sh.w[warp][g + 8][ks + 8 + t * 2]);
                uint32_t a0 = hc_unpack_i8x2_to_fp16x2_u32(p0, bias);
                uint32_t a1 = hc_unpack_i8x2_to_fp16x2_u32(p1, bias);
                uint32_t a2 = hc_unpack_i8x2_to_fp16x2_u32(p2, bias);
                uint32_t a3 = hc_unpack_i8x2_to_fp16x2_u32(p3, bias);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + t * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + 8 + t * 2]);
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
    }

    // Ensure all warps finish reading sh.w before reusing union as sh.y!
    __syncthreads();

    const int H4 = 4 * H;
    const int r0 = row_base + g, r1 = row_base + g + 8;
    const int ch0 = cn * 16 + g, ch1 = ch0 + 8;
    const float sc0 = __ldg(W_up_sc + r0), sc1 = __ldg(W_up_sc + r1);
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0 = nt_i * 8 + t * 2, tk1 = tk0 + 1;
        sh.y[s][tk0][ch0] = (FULL_TILE || tk0 < nt) ? (__bfloat162float(__ldg(X_norm + static_cast<size_t>(tk0) * H4 + r0)) / (1.0f + __expf(-(d[nt_i][0] * sc0)))) : 0.0f;
        sh.y[s][tk1][ch0] = (FULL_TILE || tk1 < nt) ? (__bfloat162float(__ldg(X_norm + static_cast<size_t>(tk1) * H4 + r0)) / (1.0f + __expf(-(d[nt_i][1] * sc0)))) : 0.0f;
        sh.y[s][tk0][ch1] = (FULL_TILE || tk0 < nt) ? (__bfloat162float(__ldg(X_norm + static_cast<size_t>(tk0) * H4 + r1)) / (1.0f + __expf(-(d[nt_i][2] * sc1)))) : 0.0f;
        sh.y[s][tk1][ch1] = (FULL_TILE || tk1 < nt) ? (__bfloat162float(__ldg(X_norm + static_cast<size_t>(tk1) * H4 + r1)) / (1.0f + __expf(-(d[nt_i][3] * sc1)))) : 0.0f;
    }
    __syncthreads();

    // Warp-per-token epilogue: 32 lanes x 2 channels = 64 ch -> coalesced Y_out + in-register WHT-64 Y_rot!
    if (warp < T_MAX) {
        const int tk = warp;
        if (FULL_TILE || tk < nt) {
            const int c0 = lane * 2;
            float a = (sh.y[0][tk][c0]     + sh.y[1][tk][c0]     + sh.y[2][tk][c0]     + sh.y[3][tk][c0])     * 0.25f;
            float b = (sh.y[0][tk][c0 + 1] + sh.y[1][tk][c0 + 1] + sh.y[2][tk][c0 + 1] + sh.y[3][tk][c0 + 1]) * 0.25f;
            const size_t yoff = static_cast<size_t>(tk) * H + i_base + c0;
            *reinterpret_cast<__nv_bfloat162*>(Y_out + yoff) = __floats2bfloat162_rn(a, b);
            if constexpr (FUSE_H64_ROT) {
                wht64_warp(a, b);
                *reinterpret_cast<__half2*>(Y_rot + yoff) = __floats2half2_rn(a, b);
            }
        }
    }
}

// Wide-T Prefill HC Down+Inj TC GEMM (BM=64 tokens x BN=32 R-rows x BK=64) -> reads W_down ONCE per 64 tokens!
__global__ void hc_down_inj_int8_tc_prefill_kernel(
    const __nv_bfloat16* __restrict__ X_norm, // [T, H4]
    const int8_t* __restrict__ W_down_q8,     // [R, H4]
    const float* __restrict__ W_down_sc,      // [R]
    const __nv_bfloat16* __restrict__ W_inj,  // [4, H4] or nullptr
    __nv_bfloat16* __restrict__ M_down,       // [T, R]
    float* __restrict__ Inj_out,              // [T, 4] or nullptr
    int T, int H4, int R
) {
    const int bx = blockIdx.x;
    const int tok_base = blockIdx.y * 64;
    if (tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Extra final bx computes 4 BF16 W_inj rows across 64 tokens (8 warps x 8 tokens each -> 1 pass over W_inj!)
    if (bx * 32 >= R) {
        if (W_inj == nullptr || Inj_out == nullptr) return;
        const int tk = tok_base + warp * 8;
        __shared__ __nv_bfloat16 sh_wi[4][256];
        float acc[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][j] = 0.0f;
        }
        for (int k0 = 0; k0 < H4; k0 += 256) {
            // 128 threads load 4x256 BF16 = 1024 BF16 = 128 uint4!
            if (tid < 128) {
                int r = tid >> 5, c = (tid & 31) * 8;
                *reinterpret_cast<uint4*>(&sh_wi[r][c]) = *reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(r) * H4 + k0 + c);
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int tg = tk + j;
                if (tg < T) {
                    const uint4 xr = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(tg) * H4 + k0 + lane * 8);
                    const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xr);
                    float2 x0 = __bfloat1622float2(xv[0]), x1 = __bfloat1622float2(xv[1]);
                    float2 x2 = __bfloat1622float2(xv[2]), x3 = __bfloat1622float2(xv[3]);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint4 wr = *reinterpret_cast<const uint4*>(&sh_wi[r][lane * 8]);
                        const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wr);
                        float2 w0 = __bfloat1622float2(wv[0]), w1 = __bfloat1622float2(wv[1]);
                        float2 w2 = __bfloat1622float2(wv[2]), w3 = __bfloat1622float2(wv[3]);
                        acc[r][j] = fmaf(x0.x, w0.x, acc[r][j]); acc[r][j] = fmaf(x0.y, w0.y, acc[r][j]);
                        acc[r][j] = fmaf(x1.x, w1.x, acc[r][j]); acc[r][j] = fmaf(x1.y, w1.y, acc[r][j]);
                        acc[r][j] = fmaf(x2.x, w2.x, acc[r][j]); acc[r][j] = fmaf(x2.y, w2.y, acc[r][j]);
                        acc[r][j] = fmaf(x3.x, w3.x, acc[r][j]); acc[r][j] = fmaf(x3.y, w3.y, acc[r][j]);
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int tg = tk + j;
            if (tg < T) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float v = acc[r][j];
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                    if (lane == 0) Inj_out[static_cast<size_t>(tg) * 4 + r] = v * 0.25f;
                }
            }
        }
        return;
    }

    const int r_base = bx * 32;
    const int wn = warp >> 2, wt = warp & 3;
    const int g  = lane >> 2, t  = lane & 3;
    __shared__ int8_t sh_w[32][80]; // padded +16B -> zero bank conflicts
    __shared__ __half sh_x[64][72]; // padded +8 halfs -> zero 8-way bank conflicts!
    const __half2 bias = __float2half2_rn(-1152.0f);
    float d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};

    const int w_r = tid >> 2, w_c = (tid & 3) * 16;
    const int x_r = tid >> 3, x_c = (tid & 7) * 8;
    for (int k0 = 0; k0 < H4; k0 += 64) {
        if (tid < 128) {
            *reinterpret_cast<int4*>(&sh_w[w_r][w_c]) =
                *reinterpret_cast<const int4*>(W_down_q8 + static_cast<size_t>(r_base + w_r) * H4 + k0 + w_c);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tr = x_r + p * 32;
            const int tg = tok_base + tr;
            __half2* xdst = reinterpret_cast<__half2*>(&sh_x[tr][x_c]);
            if (tg < T) {
                uint4 xr = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(tg) * H4 + k0 + x_c);
                const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&xr);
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

        const int wr0 = wn * 16 + g, wr1 = wr0 + 8;
        const int xt0 = wt * 16 + g, xt1 = xt0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            uint32_t a0 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[wr0][ks + t * 2]), bias);
            uint32_t a1 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[wr1][ks + t * 2]), bias);
            uint32_t a2 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[wr0][ks + 8 + t * 2]), bias);
            uint32_t a3 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[wr1][ks + 8 + t * 2]), bias);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[xt0][ks + t * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[xt0][ks + 8 + t * 2]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sh_x[xt1][ks + t * 2]);
            uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sh_x[xt1][ks + 8 + t * 2]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }
        __syncthreads();
    }

    const int rr0 = r_base + wn * 16 + g, rr1 = rr0 + 8;
    const float sc0 = W_down_sc[rr0] * 0.25f, sc1 = W_down_sc[rr1] * 0.25f;
    auto silu_bf = [](float v) { return __float2bfloat16(v / (1.0f + __expf(-v))); };
    const int tb0 = tok_base + wt * 16 + t * 2;
    const int tb1 = tb0 + 8;
    if (tb0 + 0 < T) { M_down[static_cast<size_t>(tb0 + 0) * R + rr0] = silu_bf(d0[0] * sc0); M_down[static_cast<size_t>(tb0 + 0) * R + rr1] = silu_bf(d0[2] * sc1); }
    if (tb0 + 1 < T) { M_down[static_cast<size_t>(tb0 + 1) * R + rr0] = silu_bf(d0[1] * sc0); M_down[static_cast<size_t>(tb0 + 1) * R + rr1] = silu_bf(d0[3] * sc1); }
    if (tb1 + 0 < T) { M_down[static_cast<size_t>(tb1 + 0) * R + rr0] = silu_bf(d1[0] * sc0); M_down[static_cast<size_t>(tb1 + 0) * R + rr1] = silu_bf(d1[2] * sc1); }
    if (tb1 + 1 < T) { M_down[static_cast<size_t>(tb1 + 1) * R + rr0] = silu_bf(d1[1] * sc0); M_down[static_cast<size_t>(tb1 + 1) * R + rr1] = silu_bf(d1[3] * sc1); }
}

// Wide-T Prefill HC Up+Mix TC GEMM (BM=32 tokens x BN=16 channels x 4 HC streams) -> reads W_up ONCE per 32 tokens!
__global__ void hc_up_mix_int8_tc_prefill_kernel(
    const __nv_bfloat16* __restrict__ M_down,
    const int8_t* __restrict__ W_up_q8,
    const float* __restrict__ W_up_sc,
    const __nv_bfloat16* __restrict__ X_norm,
    __nv_bfloat16* __restrict__ Y_out,
    int T, int H, int R
) {
    const int i_base   = blockIdx.x * 16;
    const int tok_base = blockIdx.y * 32;
    if (i_base >= H || tok_base >= T) return;
    const int tid = threadIdx.x; // 128 threads = 4 warps (warp s = stream 0..3)
    const int s = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

    __shared__ __half sh_m[32][328]; // padded +8 halfs -> zero bank conflicts!
    __shared__ int8_t sh_w[4][16][80]; // padded +16B -> zero bank conflicts!

    const int u4_per_row = R >> 3;
    const int tot_u4 = 32 * u4_per_row;
    for (int idx = tid; idx < tot_u4; idx += 128) {
        int tk = idx / u4_per_row, ki = (idx % u4_per_row) * 8;
        int tg = tok_base + tk;
        __half2* dst = reinterpret_cast<__half2*>(&sh_m[tk][ki]);
        if (tg < T) {
            uint4 raw = *reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tg) * R + ki);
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
    __syncthreads();

    const int row_base = s * H + i_base;
    const int ld_r0 = (lane >> 2), ld_r1 = (lane >> 2) + 8, ld_c = (lane & 3) * 16;
    const __half2 bias = __float2half2_rn(-1152.0f);
    float d[4][4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) d[q][0] = d[q][1] = d[q][2] = d[q][3] = 0.0f;

    for (int k0 = 0; k0 < R; k0 += 64) {
        *reinterpret_cast<int4*>(&sh_w[s][ld_r0][ld_c]) = *reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r0) * R + k0 + ld_c);
        *reinterpret_cast<int4*>(&sh_w[s][ld_r1][ld_c]) = *reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r1) * R + k0 + ld_c);
        __syncwarp();
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            uint32_t a0 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[s][g][ks + t * 2]), bias);
            uint32_t a1 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[s][g + 8][ks + t * 2]), bias);
            uint32_t a2 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[s][g][ks + 8 + t * 2]), bias);
            uint32_t a3 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[s][g + 8][ks + 8 + t * 2]), bias);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[q * 8 + g][k0 + ks + t * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[q * 8 + g][k0 + ks + 8 + t * 2]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(d[q][0]), "+f"(d[q][1]), "+f"(d[q][2]), "+f"(d[q][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncwarp();
    }

    const int H4 = 4 * H;
    const int r0 = row_base + g, r1 = row_base + g + 8;
    const float sc0 = W_up_sc[r0], sc1 = W_up_sc[r1];
    __shared__ float sh_y[4][16][33]; // padded +1 -> zero 8-way bank conflicts!
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int tk0 = q * 8 + t * 2, tk1 = tk0 + 1;
        int tg0 = tok_base + tk0, tg1 = tok_base + tk1;
        sh_y[s][g][tk0]     = (tg0 < T) ? (__bfloat162float(X_norm[static_cast<size_t>(tg0) * H4 + r0]) / (1.0f + __expf(-(d[q][0] * sc0)))) : 0.0f;
        sh_y[s][g][tk1]     = (tg1 < T) ? (__bfloat162float(X_norm[static_cast<size_t>(tg1) * H4 + r0]) / (1.0f + __expf(-(d[q][1] * sc0)))) : 0.0f;
        sh_y[s][g + 8][tk0] = (tg0 < T) ? (__bfloat162float(X_norm[static_cast<size_t>(tg0) * H4 + r1]) / (1.0f + __expf(-(d[q][2] * sc1)))) : 0.0f;
        sh_y[s][g + 8][tk1] = (tg1 < T) ? (__bfloat162float(X_norm[static_cast<size_t>(tg1) * H4 + r1]) / (1.0f + __expf(-(d[q][3] * sc1)))) : 0.0f;
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int ch = idx >> 5, tk = idx & 31;
        int tg = tok_base + tk;
        if (tg < T) {
            float sum = (sh_y[0][ch][tk] + sh_y[1][ch][tk] + sh_y[2][ch][tk] + sh_y[3][ch][tk]) * 0.25f;
            Y_out[static_cast<size_t>(tg) * H + i_base + ch] = __float2bfloat16(sum);
        }
    }
}

// Prefill Strike 2A: Wide-Tile HC Down+Inj TC GEMM (BM=32 tokens x BN=64 R-rows x BK=64)
// - Cuts X_norm reads 2.25x (9x -> 4x), fills 170 SMs in 1 wave (160 CTAs), eliminates W_inj tail straggler!
__global__ void hc_down_inj_int8_tc_prefill_v2_kernel(
    const __nv_bfloat16* __restrict__ X_norm, // [T, H4]
    const int8_t* __restrict__ W_down_q8,     // [R, H4]
    const float* __restrict__ W_down_sc,      // [R]
    const __nv_bfloat16* __restrict__ W_inj,  // [4, H4] or nullptr
    __nv_bfloat16* __restrict__ M_down,       // [T, R]
    float* __restrict__ Inj_out,              // [T, 4] or nullptr
    int T, int H4, int R
) {
    const int bx = blockIdx.x;
    const int tok_base = blockIdx.y * 32;
    if (tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Extra final bx computes 4 BF16 W_inj rows across 32 tokens (8 warps x 4 tokens -> finishes ahead of W_down!)
    if (bx * 64 >= R) {
        if (W_inj == nullptr || Inj_out == nullptr) return;
        const int tk = tok_base + warp * 4;
        __shared__ __nv_bfloat16 sh_wi[4][256];
        float acc[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.0f;
        for (int k0 = 0; k0 < H4; k0 += 256) {
            if (tid < 128) {
                int r = tid >> 5, c = (tid & 31) * 8;
                *reinterpret_cast<uint4*>(&sh_wi[r][c]) = *reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(r) * H4 + k0 + c);
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tg = tk + j;
                if (tg < T) {
                    const uint4 xr = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(tg) * H4 + k0 + lane * 8);
                    const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xr);
                    float2 x0 = __bfloat1622float2(xv[0]), x1 = __bfloat1622float2(xv[1]);
                    float2 x2 = __bfloat1622float2(xv[2]), x3 = __bfloat1622float2(xv[3]);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint4 wr = *reinterpret_cast<const uint4*>(&sh_wi[r][lane * 8]);
                        const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wr);
                        float2 w0 = __bfloat1622float2(wv[0]), w1 = __bfloat1622float2(wv[1]);
                        float2 w2 = __bfloat1622float2(wv[2]), w3 = __bfloat1622float2(wv[3]);
                        acc[r][j] = fmaf(x0.x, w0.x, acc[r][j]); acc[r][j] = fmaf(x0.y, w0.y, acc[r][j]);
                        acc[r][j] = fmaf(x1.x, w1.x, acc[r][j]); acc[r][j] = fmaf(x1.y, w1.y, acc[r][j]);
                        acc[r][j] = fmaf(x2.x, w2.x, acc[r][j]); acc[r][j] = fmaf(x2.y, w2.y, acc[r][j]);
                        acc[r][j] = fmaf(x3.x, w3.x, acc[r][j]); acc[r][j] = fmaf(x3.y, w3.y, acc[r][j]);
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tg = tk + j;
            if (tg < T) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float v = acc[r][j];
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                    if (lane == 0) Inj_out[static_cast<size_t>(tg) * 4 + r] = v * 0.25f;
                }
            }
        }
        return;
    }

    const int r_base = bx * 64;
    const int wn = warp >> 1; // 0..3 -> 4 x 16 = 64 R-rows
    const int wt = warp & 1;  // 0..1 -> 2 x 16 = 32 tokens
    const int g  = lane >> 2, t = lane & 3;
    __shared__ int8_t sh_w[64][80];  //  5.1 KB (padded +16B -> zero bank conflicts)
    __shared__ __half sh_x[32][72];  //  4.6 KB (padded +8 halfs -> zero bank conflicts)
    const __half2 bias = __float2half2_rn(-1152.0f);
    float d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};

    const int w_r = tid >> 2, w_c = (tid & 3) * 16; // 256 threads = 64 rows x 4 int4s = 1 load/thread!
    const int x_r = tid >> 3, x_c = (tid & 7) * 8;  // 256 threads = 32 rows x 8 uint4s = 1 load/thread!
    for (int k0 = 0; k0 < H4; k0 += 64) {
        *reinterpret_cast<int4*>(&sh_w[w_r][w_c]) =
            *reinterpret_cast<const int4*>(W_down_q8 + static_cast<size_t>(r_base + w_r) * H4 + k0 + w_c);
        const int tg = tok_base + x_r;
        __half2* xdst = reinterpret_cast<__half2*>(&sh_x[x_r][x_c]);
        if (tg < T) {
            uint4 xr = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(tg) * H4 + k0 + x_c);
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&xr);
            xdst[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
            xdst[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
            xdst[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
            xdst[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
        } else {
            const __half2 z2 = __float2half2_rn(0.0f);
            xdst[0] = z2; xdst[1] = z2; xdst[2] = z2; xdst[3] = z2;
        }
        __syncthreads();

        const int wr0 = wn * 16 + g, wr1 = wr0 + 8;
        const int xt0 = wt * 16 + g, xt1 = xt0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            uint32_t a0 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[wr0][ks + t * 2]), bias);
            uint32_t a1 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[wr1][ks + t * 2]), bias);
            uint32_t a2 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[wr0][ks + 8 + t * 2]), bias);
            uint32_t a3 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[wr1][ks + 8 + t * 2]), bias);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[xt0][ks + t * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[xt0][ks + 8 + t * 2]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sh_x[xt1][ks + t * 2]);
            uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sh_x[xt1][ks + 8 + t * 2]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }
        __syncthreads();
    }

    const int rr0 = r_base + wn * 16 + g, rr1 = rr0 + 8;
    const float sc0 = W_down_sc[rr0] * 0.25f, sc1 = W_down_sc[rr1] * 0.25f;
    auto silu_bf = [](float v) { return __float2bfloat16(v / (1.0f + __expf(-v))); };
    const int tb0 = tok_base + wt * 16 + t * 2;
    const int tb1 = tb0 + 8;
    if (tb0 + 0 < T) { M_down[static_cast<size_t>(tb0 + 0) * R + rr0] = silu_bf(d0[0] * sc0); M_down[static_cast<size_t>(tb0 + 0) * R + rr1] = silu_bf(d0[2] * sc1); }
    if (tb0 + 1 < T) { M_down[static_cast<size_t>(tb0 + 1) * R + rr0] = silu_bf(d0[1] * sc0); M_down[static_cast<size_t>(tb0 + 1) * R + rr1] = silu_bf(d0[3] * sc1); }
    if (tb1 + 0 < T) { M_down[static_cast<size_t>(tb1 + 0) * R + rr0] = silu_bf(d1[0] * sc0); M_down[static_cast<size_t>(tb1 + 0) * R + rr1] = silu_bf(d1[2] * sc1); }
    if (tb1 + 1 < T) { M_down[static_cast<size_t>(tb1 + 1) * R + rr0] = silu_bf(d1[1] * sc0); M_down[static_cast<size_t>(tb1 + 1) * R + rr1] = silu_bf(d1[3] * sc1); }
}

// Prefill Strike 2B: Wide-Tile HC Up+Mix + Coalesced X_norm + Fused Inline WHT-64 (BM=64 tokens x BN=64 channels!)
// - Cuts M_down reads 4x, W_up reads 2x, fixes 16x uncoalesced X_norm thrash (20.5 GB -> 1.28 GB!),
// - Eliminates 80 separate h64_rotate_to_fp16_kernel launches because BN=64 = 1 exact WHT-64 block!
template <bool FUSE_H64_ROT>
__global__ void hc_up_mix_int8_tc_prefill_v2_kernel(
    const __nv_bfloat16* __restrict__ M_down,
    const int8_t* __restrict__ W_up_q8,
    const float* __restrict__ W_up_sc,
    const __nv_bfloat16* __restrict__ X_norm,
    __nv_bfloat16* __restrict__ Y_out,
    __half* __restrict__ Y_rot,
    int T, int H, int R,
    int8_t* __restrict__ Y_q8 = nullptr,
    float*  __restrict__ Y_sc = nullptr,
    uint32_t* __restrict__ tok_done = nullptr
) {
    const int i_base   = blockIdx.x * 64;
    const int tok_base = blockIdx.y * 64;
    if (i_base >= H || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp >> 2;   // 0..1 -> 32 tokens per half
    const int s    = warp & 3;    // 0..3 -> HC stream 0..3
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    union ShMem {
        struct {
            __half m[64][72];     //  9.2 KB
            int8_t w[4][64][80];  // 20.5 KB
        } k;
        float g_f[4][32][65];     // 33.3 KB (FP32 sigmoid gates for 32 tokens x 64 ch x 4 streams, padded +1!)
    };
    __shared__ ShMem sh;

    const __half2 bias = __float2half2_rn(-1152.0f);
    // 4 channel-tiles of 16 (64 ch) x 4 token-tiles of 8 (32 tok) = 16 m16n8k16 tiles!
    float d[4][4][4];
    #pragma unroll
    for (int cn = 0; cn < 4; ++cn)
        #pragma unroll
        for (int qt = 0; qt < 4; ++qt)
            d[cn][qt][0] = d[cn][qt][1] = d[cn][qt][2] = d[cn][qt][3] = 0.0f;

    const int m_r0 = tid >> 3, m_c = (tid & 7) * 8; // 256 threads = 32 rows x 8 uint4s -> 2 passes for 64 rows
    const int w_col = (tid & 3) * 16;               // 4 int4s per 64-byte row
    const int w_r_base = tid >> 2;                  // 0..63 -> 1 stream per pass (4 passes for 4 streams!)

    for (int k0 = 0; k0 < R; k0 += 64) {
        // Load M_down[64, 64] -> sh.k.m[64][72]
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int mr = m_r0 + p * 32;
            const int tg = tok_base + mr;
            __half2* dst = reinterpret_cast<__half2*>(&sh.k.m[mr][m_c]);
            if (tg < T) {
                uint4 raw = *reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tg) * R + k0 + m_c);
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
        // Load W_up[4, 64, 64] -> sh.k.w[4][64][80]
        #pragma unroll
        for (int st_i = 0; st_i < 4; ++st_i) {
            *reinterpret_cast<int4*>(&sh.k.w[st_i][w_r_base][w_col]) =
                *reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(st_i * H + i_base + w_r_base) * R + k0 + w_col);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            // Preload B (M_down) for all 4 token-tiles (reused across all 4 channel-tiles -> 4x register reuse!)
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int qt = 0; qt < 4; ++qt) {
                const int tr = wt * 32 + qt * 8 + g;
                b0[qt] = *reinterpret_cast<const uint32_t*>(&sh.k.m[tr][ks + t * 2]);
                b1[qt] = *reinterpret_cast<const uint32_t*>(&sh.k.m[tr][ks + 8 + t * 2]);
            }
            #pragma unroll
            for (int cn = 0; cn < 4; ++cn) {
                const int cr0 = cn * 16 + g, cr1 = cr0 + 8;
                uint32_t a0 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][cr0][ks + t * 2]), bias);
                uint32_t a1 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][cr1][ks + t * 2]), bias);
                uint32_t a2 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][cr0][ks + 8 + t * 2]), bias);
                uint32_t a3 = hc_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][cr1][ks + 8 + t * 2]), bias);
                #pragma unroll
                for (int qt = 0; qt < 4; ++qt) {
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(d[cn][qt][0]), "+f"(d[cn][qt][1]), "+f"(d[cn][qt][2]), "+f"(d[cn][qt][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[qt]), "r"(b1[qt]));
                }
            }
        }
        __syncthreads();
    }

    // Epilogue in 2 halves of 32 tokens -> 100% coalesced 128B X_norm loads + inline WHT-64!
    const int H4 = 4 * H;
    const int row_base = s * H + i_base;
    float sc0[4], sc1[4];
    #pragma unroll
    for (int cn = 0; cn < 4; ++cn) {
        sc0[cn] = W_up_sc[row_base + cn * 16 + g];
        sc1[cn] = W_up_sc[row_base + cn * 16 + g + 8];
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (wt == half) {
            #pragma unroll
            for (int cn = 0; cn < 4; ++cn) {
                const int ch0 = cn * 16 + g, ch1 = ch0 + 8;
                #pragma unroll
                for (int qt = 0; qt < 4; ++qt) {
                    const int tk0 = qt * 8 + t * 2, tk1 = tk0 + 1;
                    sh.g_f[s][tk0][ch0] = 1.0f / (1.0f + __expf(-(d[cn][qt][0] * sc0[cn])));
                    sh.g_f[s][tk1][ch0] = 1.0f / (1.0f + __expf(-(d[cn][qt][1] * sc0[cn])));
                    sh.g_f[s][tk0][ch1] = 1.0f / (1.0f + __expf(-(d[cn][qt][2] * sc1[cn])));
                    sh.g_f[s][tk1][ch1] = 1.0f / (1.0f + __expf(-(d[cn][qt][3] * sc1[cn])));
                }
            }
        }
        __syncthreads();

        // All 8 warps cooperate: each warp handles 4 consecutive tokens, 32 lanes x 2 consecutive channels = 64 ch!
        const int ch_l = lane * 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tk_loc = warp * 4 + j;
            const int tg = tok_base + half * 32 + tk_loc;
            if (tg < T) {
                float a = 0.0f, b = 0.0f;
                const size_t xrow = static_cast<size_t>(tg) * H4 + i_base + ch_l;
                #pragma unroll
                for (int st_i = 0; st_i < 4; ++st_i) {
                    const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(X_norm + xrow + static_cast<size_t>(st_i) * H);
                    const float2 xf = __bfloat1622float2(xv);
                    a = fmaf(xf.x, sh.g_f[st_i][tk_loc][ch_l],     a);
                    b = fmaf(xf.y, sh.g_f[st_i][tk_loc][ch_l + 1], b);
                }
                a *= 0.25f;
                b *= 0.25f;
                const size_t yoff = static_cast<size_t>(tg) * H + i_base + ch_l;
                *reinterpret_cast<__nv_bfloat162*>(Y_out + yoff) = __floats2bfloat162_rn(a, b);
                if constexpr (FUSE_H64_ROT) {
                    float t0 = a + b, t1 = a - b;
                    a = t0; b = t1;
                    #pragma unroll
                    for (int mask = 1; mask <= 16; mask <<= 1) {
                        float oa = __shfl_xor_sync(0xffffffffu, a, mask);
                        float ob = __shfl_xor_sync(0xffffffffu, b, mask);
                        bool hi = (lane & mask) != 0;
                        a = hi ? (oa - a) : (a + oa);
                        b = hi ? (ob - b) : (b + ob);
                    }
                    const __half2 hrot = __floats2half2_rn(a * 0.125f, b * 0.125f);
                    if (Y_rot != nullptr) {
                        *reinterpret_cast<__half2*>(Y_rot + yoff) = hrot;
                    }
                    if (Y_q8 != nullptr && Y_sc != nullptr && tok_done == nullptr) {
                        // Direct in-register per-64-block (g64) INT8 emission (0 LSB diffs vs h64_quant_fp16_to_i8_g64!)
                        const float2 hf = __half22float2(hrot);
                        float amax = fmaxf(fabsf(hf.x), fabsf(hf.y));
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        const float sc  = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                        if (lane == 0) Y_sc[static_cast<size_t>(tg) * (H >> 6) + (i_base >> 6)] = sc;
                        int q0 = max(-127, min(127, __float2int_rn(hf.x * inv)));
                        int q1 = max(-127, min(127, __float2int_rn(hf.y * inv)));
                        uint16_t packed = static_cast<uint16_t>((q0 & 0xFF) | ((q1 & 0xFF) << 8));
                        *reinterpret_cast<uint16_t*>(Y_q8 + yoff) = packed;
                    }
                }
            }
        }
        __syncthreads();
    }

    // Fused last-CTA per-token (pertok) INT8 emission matching h64_quant_fp16_to_i8_pertok_kernel (0 LSB diffs!)
    if constexpr (FUSE_H64_ROT) {
        if (Y_q8 != nullptr && Y_sc != nullptr && tok_done != nullptr && Y_rot != nullptr) {
            __threadfence();
            __shared__ int sh_is_last_tok;
            if (tid == 0) {
                const uint32_t n_h64 = static_cast<uint32_t>(H >> 6);
                const uint32_t prev = atomicAdd(&tok_done[blockIdx.y], 1u);
                sh_is_last_tok = (prev == n_h64 - 1u) ? 1 : 0;
                if (sh_is_last_tok) tok_done[blockIdx.y] = 0u;
            }
            __syncthreads();
            if (sh_is_last_tok) {
                __half* sh_tok_base = reinterpret_cast<__half*>(&sh.g_f[0][0][0]);
                const bool use_smem_cache = (H <= 2048);
                __half* sh_tok = sh_tok_base + warp * 2048;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tg = tok_base + warp * 8 + j;
                    if (tg >= T) break;
                    const __half* src = Y_rot + static_cast<size_t>(tg) * H;
                    int8_t* dst = Y_q8 + static_cast<size_t>(tg) * H;
                    float amax = 0.0f;
                    for (int c = lane * 8; c < H; c += 256) {
                        uint4 raw;
                        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(src + c));
                        if (use_smem_cache) *reinterpret_cast<uint4*>(sh_tok + c) = raw;
                        const __half2* hv = reinterpret_cast<const __half2*>(&raw);
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            float2 fv = __half22float2(hv[p]);
                            amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
                        }
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    if (lane == 0) Y_sc[tg] = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                    for (int c = lane * 8; c < H; c += 256) {
                        uint4 raw;
                        if (use_smem_cache) {
                            raw = *reinterpret_cast<const uint4*>(sh_tok + c);
                        } else {
                            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                         : "l"(src + c));
                        }
                        const __half2* hv = reinterpret_cast<const __half2*>(&raw);
                        uint2 p2;
                        p2.x = h64_pack_h2x2_to_i8x4(hv[0], hv[1], inv);
                        p2.y = h64_pack_h2x2_to_i8x4(hv[2], hv[3], inv);
                        *reinterpret_cast<uint2*>(dst + c) = p2;
                    }
                }
            }
        }
    }
}

// Wave A1-v3: Split-K 1-Pass X_norm (BM=64 x BN=256 ALL R rows + 4 W_inj rows in ONE CTA!)
// - Reads X_norm (33.5 MB) STRICTLY 1.00x (1.7 ms HBM floor!) AND cuts W_down_q8 L2 reads 4.2x vs BM=16!
// - Splits K across SK CTAs (grid = (T/64, SK) >= 256 CTAs -> 100% SM saturation across all 170 RTX 5090 SMs!)
// - Uses 4 R-warps x 2 T-warps (square 4x4 register tile) + ldmatrix.x4/x2 + exact BF16 TC W_inj on sh_xb!
__global__ __launch_bounds__(256, 2)
void hc_down_1pass_sk_i8_prefill_kernel(
    const __nv_bfloat16* __restrict__ X_norm, // [T, 4*H]
    const int8_t* __restrict__ W_down_q8,     // [R, 4*H]  (R == 256!)
    const __nv_bfloat16* __restrict__ W_inj,  // [4, 4*H] or nullptr
    float* __restrict__ partial_f32,          // [SK, T, R + 4]
    int T, int H4, int R, int SK
) {
    const int tok_base = blockIdx.x * 64;
    const int sk       = blockIdx.y;
    if (tok_base >= T || sk >= SK) return;

    const int k_per_sk = ((H4 / SK) + 63) & ~63;
    const int k_beg    = sk * k_per_sk;
    const int k_end    = min(H4, k_beg + k_per_sk);
    if (k_beg >= k_end) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps = 4 R-warps (wn=0..3) x 2 T-warps (wt=0..1)
    const int warp = tid >> 5;
    const int wn   = warp >> 1;   // 0..3 -> 64 R-rows (rn=0..3 x 16)
    const int wt   = warp & 1;    // 0..1 -> 32 tokens (tm=0..3 x 8)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    // 36.2 KB static SMEM (16B-aligned rows -> 2 CTAs/SM!)
    __shared__ alignas(16) int8_t        sh_w[256][80];  // 20.5 KB
    __shared__ alignas(16) int8_t        sh_xq[64][80];  //  5.1 KB
    __shared__ alignas(16) __nv_bfloat16 sh_xb[64][72];  //  9.2 KB
    __shared__ alignas(16) __nv_bfloat16 sh_wi[8][72];   //  1.2 KB
    __shared__ alignas(16) float         sh_xsc[64];     //  0.25 KB

    float tot[4][4][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool do_inj = (W_inj != nullptr);

    const int w_r0 = tid >> 2;        // 0..63 (4 passes -> 256 rows)
    const int w_c  = (tid & 3) * 16;  // 0, 16, 32, 48
    const int x_r0 = tid >> 3;        // 0..31 (2 passes -> 64 tokens, 8 threads/token!)
    const int x_c  = (tid & 7) * 8;   // 0, 8, ..., 56

    for (int k0 = k_beg; k0 < k_end; k0 += 64) {
        // 1) Load X_norm[64, 64] (2 uint4/thread) + in-SMEM per-(tok,64) INT8 quant!
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int xr = x_r0 + p * 32;
            const int tg = tok_base + xr;
            uint4 raw = (tg < T) ? *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(tg) * H4 + k0 + x_c)
                                 : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sh_xb[xr][x_c]) = raw;
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float f[8];
            float amax = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 v2 = __bfloat1622float2(bv[q]);
                f[q * 2 + 0] = v2.x; f[q * 2 + 1] = v2.y;
                amax = fmaxf(amax, fmaxf(fabsf(v2.x), fabsf(v2.y)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
            const float sc  = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            if ((tid & 7) == 0) sh_xsc[xr] = sc;
            auto pack4 = [&](float a0, float a1, float a2, float a3) -> uint32_t {
                int q0 = max(-127, min(127, __float2int_rn(a0 * inv)));
                int q1 = max(-127, min(127, __float2int_rn(a1 * inv)));
                int q2 = max(-127, min(127, __float2int_rn(a2 * inv)));
                int q3 = max(-127, min(127, __float2int_rn(a3 * inv)));
                return (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8)
                     | ((uint32_t)(q2 & 0xFF) << 16) | ((uint32_t)(q3 & 0xFF) << 24);
            };
            uint2 p2;
            p2.x = pack4(f[0], f[1], f[2], f[3]);
            p2.y = pack4(f[4], f[5], f[6], f[7]);
            *reinterpret_cast<uint2*>(&sh_xq[xr][x_c]) = p2;
        }
        if (do_inj && tid < 32) {
            const int r = tid >> 3, c = (tid & 7) * 8;
            *reinterpret_cast<uint4*>(&sh_wi[r][c]) = *reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(r) * H4 + k0 + c);
            *reinterpret_cast<uint4*>(&sh_wi[r + 4][c]) = make_uint4(0, 0, 0, 0);
        }

        // 2) Load ALL 256 rows of W_down_q8[:, k0..k0+63] (4x less L2 traffic than BM=16!)
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int wr = w_r0 + p * 64;
            *reinterpret_cast<int4*>(&sh_w[wr][w_c]) =
                *reinterpret_cast<const int4*>(W_down_q8 + static_cast<size_t>(wr) * H4 + k0 + w_c);
        }
        __syncthreads();

        // 3) Pure INT8 m16n8k32 with ldmatrix.x4 / ldmatrix.x2 (square 4x4 tile!)
        float xsc0[4], xsc1[4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt = wt * 32 + tm * 8 + t * 2;
            xsc0[tm] = sh_xsc[lt + 0];
            xsc1[tm] = sh_xsc[lt + 1];
        }
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            int32_t dg[4][4];
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) dg[tm][0] = dg[tm][1] = dg[tm][2] = dg[tm][3] = 0;
            const int wr_base = wn * 64 + rn * 16;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 32) {
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[wr_base + (lane & 15)][ks + ((lane >> 4) * 16)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    uint32_t b0, b1;
                    const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_xq[wt * 32 + tm * 8 + (lane & 7)][ks + (((lane >> 3) & 1) * 16)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(ax));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+r"(dg[tm][0]), "+r"(dg[tm][1]), "+r"(dg[tm][2]), "+r"(dg[tm][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                tot[rn][tm][0] = fmaf(static_cast<float>(dg[tm][0]), xsc0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(static_cast<float>(dg[tm][1]), xsc1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(static_cast<float>(dg[tm][2]), xsc0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(static_cast<float>(dg[tm][3]), xsc1[tm], tot[rn][tm][3]);
            }
        }

        // 4) Warps 0..3 piggyback exact BF16 TC W_inj on sh_xb (16 tokens/warp -> 4 MMAs/warp, 0 extra HBM reads!)
        if (do_inj && warp < 4) {
            const int x_base = warp * 16;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_xb[x_base + (lane & 15)][ks + ((lane >> 4) * 8)]));
                const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_wi[lane & 7][ks + (((lane >> 3) & 1) * 8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(ax));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(aw));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(inj_acc[0]), "+f"(inj_acc[1]), "+f"(inj_acc[2]), "+f"(inj_acc[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    const int stride = R + 4;
    const size_t sk_off = static_cast<size_t>(sk) * T * stride;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int tg0 = tok_base + wt * 32 + tm * 8 + t * 2, tg1 = tg0 + 1;
            if (tg0 < T) {
                partial_f32[sk_off + static_cast<size_t>(tg0) * stride + rr0] = tot[rn][tm][0];
                partial_f32[sk_off + static_cast<size_t>(tg0) * stride + rr1] = tot[rn][tm][2];
            }
            if (tg1 < T) {
                partial_f32[sk_off + static_cast<size_t>(tg1) * stride + rr0] = tot[rn][tm][1];
                partial_f32[sk_off + static_cast<size_t>(tg1) * stride + rr1] = tot[rn][tm][3];
            }
        }
    }
    if (do_inj && warp < 4 && (t * 2) < 4) {
        const int tg0 = tok_base + warp * 16 + g, tg1 = tg0 + 8;
        const int col0 = R + t * 2;
        if (tg0 < T) {
            partial_f32[sk_off + static_cast<size_t>(tg0) * stride + col0 + 0] = inj_acc[0];
            partial_f32[sk_off + static_cast<size_t>(tg0) * stride + col0 + 1] = inj_acc[1];
        }
        if (tg1 < T) {
            partial_f32[sk_off + static_cast<size_t>(tg1) * stride + col0 + 0] = inj_acc[2];
            partial_f32[sk_off + static_cast<size_t>(tg1) * stride + col0 + 1] = inj_acc[3];
        }
    }
}

// Fused Split-K Reduction + W_down_sc + SiLU + M_q8/M_sc Quantization + Inj finalize (replaces hc_quant_m_down_i8_kernel!)
__global__ void hc_down_sk_reduce_quant_kernel(
    const float* __restrict__ partial_f32, // [SK, T, R + 4]
    const float* __restrict__ W_down_sc,   // [R]
    __nv_bfloat16* __restrict__ M_down,    // [T, R]
    int8_t* __restrict__ M_q8,             // [T, R]
    float* __restrict__ M_sc,              // [T]
    float* __restrict__ Inj_out,           // [T, 4] or nullptr
    int T, int R, int SK
) {
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x; // 256 threads == R (256)
    const int stride = R + 4;

    float v = 0.0f;
    for (int sk = 0; sk < SK; ++sk) {
        v += partial_f32[(static_cast<size_t>(sk) * T + tok) * stride + tid];
    }
    const float scaled = v * W_down_sc[tid] * 0.25f;
    const float y = scaled / (1.0f + __expf(-scaled));
    M_down[static_cast<size_t>(tok) * R + tid] = __float2bfloat16(y);

    if (Inj_out != nullptr && tid < 4) {
        float iv = 0.0f;
        for (int sk = 0; sk < SK; ++sk) {
            iv += partial_f32[(static_cast<size_t>(sk) * T + tok) * stride + R + tid];
        }
        Inj_out[static_cast<size_t>(tok) * 4 + tid] = iv * 0.25f;
    }

    float amax = fabsf(y);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < 8) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
        if (tid == 0) {
            M_sc[tok] = (m > 1e-8f) ? (m * (1.0f / 127.0f)) : 0.0f;
            sm[0]     = (m > 1e-8f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();
    M_q8[static_cast<size_t>(tok) * R + tid] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(y * sm[0]))));
}

// Wave A1B: Pure INT8 m16n8k32 (838 TOPS!) Wide-Tile HC Up+Mix + Coalesced X_norm + Fused Inline WHT-64!
template <bool FUSE_H64_ROT>
__global__ void hc_up_mix_i8_imma_prefill_kernel(
    const int8_t* __restrict__ M_q8,
    const float*  __restrict__ M_sc,
    const int8_t* __restrict__ W_up_q8,
    const float*  __restrict__ W_up_sc,
    const __nv_bfloat16* __restrict__ X_norm,
    __nv_bfloat16* __restrict__ Y_out,
    __half* __restrict__ Y_rot,
    int T, int H, int R
) {
    const int i_base   = blockIdx.x * 64;
    const int tok_base = blockIdx.y * 64;
    if (i_base >= H || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp >> 2;
    const int s    = warp & 3;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union ShMem {
        struct {
            int8_t m[64][80];     //  5.1 KB
            int8_t w[4][64][80];  // 20.5 KB
            float  msc[64];
        } k;
        float g_f[4][32][65];     // 33.3 KB
    };
    __shared__ ShMem sh;

    if (tid < 64) {
        const int tg = tok_base + tid;
        sh.k.msc[tid] = (tg < T) ? __ldg(M_sc + tg) : 0.0f;
    }

    int32_t d[4][4][4];
    #pragma unroll
    for (int cn = 0; cn < 4; ++cn)
        #pragma unroll
        for (int qt = 0; qt < 4; ++qt)
            d[cn][qt][0] = d[cn][qt][1] = d[cn][qt][2] = d[cn][qt][3] = 0;

    const int w_r = tid >> 2;
    const int w_c = (tid & 3) * 16;

    for (int k0 = 0; k0 < R; k0 += 64) {
        const int tg = tok_base + w_r;
        if (tg < T) {
            *reinterpret_cast<int4*>(&sh.k.m[w_r][w_c]) =
                *reinterpret_cast<const int4*>(M_q8 + static_cast<size_t>(tg) * R + k0 + w_c);
        } else {
            *reinterpret_cast<int4*>(&sh.k.m[w_r][w_c]) = make_int4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int st_i = 0; st_i < 4; ++st_i) {
            *reinterpret_cast<int4*>(&sh.k.w[st_i][w_r][w_c]) =
                *reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(st_i * H + i_base + w_r) * R + k0 + w_c);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 32) {
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int qt = 0; qt < 4; ++qt) {
                const int tr = wt * 32 + qt * 8 + g;
                b0[qt] = *reinterpret_cast<const uint32_t*>(&sh.k.m[tr][ks + t * 4]);
                b1[qt] = *reinterpret_cast<const uint32_t*>(&sh.k.m[tr][ks + 16 + t * 4]);
            }
            #pragma unroll
            for (int cn = 0; cn < 4; ++cn) {
                const int cr0 = cn * 16 + g, cr1 = cr0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.k.w[s][cr0][ks + t * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.k.w[s][cr1][ks + t * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.k.w[s][cr0][ks + 16 + t * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.k.w[s][cr1][ks + 16 + t * 4]);
                #pragma unroll
                for (int qt = 0; qt < 4; ++qt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(d[cn][qt][0]), "+r"(d[cn][qt][1]), "+r"(d[cn][qt][2]), "+r"(d[cn][qt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[qt]), "r"(b1[qt]));
                }
            }
        }
        __syncthreads();
    }

    float msc0[4], msc1[4];
    #pragma unroll
    for (int qt = 0; qt < 4; ++qt) {
        const int tk0 = wt * 32 + qt * 8 + t * 2;
        msc0[qt] = sh.k.msc[tk0 + 0];
        msc1[qt] = sh.k.msc[tk0 + 1];
    }
    __syncthreads();

    const int H4 = 4 * H;
    const int row_base = s * H + i_base;
    float sc0[4], sc1[4];
    #pragma unroll
    for (int cn = 0; cn < 4; ++cn) {
        sc0[cn] = W_up_sc[row_base + cn * 16 + g];
        sc1[cn] = W_up_sc[row_base + cn * 16 + g + 8];
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (wt == half) {
            #pragma unroll
            for (int cn = 0; cn < 4; ++cn) {
                const int ch0 = cn * 16 + g, ch1 = ch0 + 8;
                #pragma unroll
                for (int qt = 0; qt < 4; ++qt) {
                    const int tk0 = qt * 8 + t * 2, tk1 = tk0 + 1;
                    sh.g_f[s][tk0][ch0] = 1.0f / (1.0f + __expf(-(static_cast<float>(d[cn][qt][0]) * sc0[cn] * msc0[qt])));
                    sh.g_f[s][tk1][ch0] = 1.0f / (1.0f + __expf(-(static_cast<float>(d[cn][qt][1]) * sc0[cn] * msc1[qt])));
                    sh.g_f[s][tk0][ch1] = 1.0f / (1.0f + __expf(-(static_cast<float>(d[cn][qt][2]) * sc1[cn] * msc0[qt])));
                    sh.g_f[s][tk1][ch1] = 1.0f / (1.0f + __expf(-(static_cast<float>(d[cn][qt][3]) * sc1[cn] * msc1[qt])));
                }
            }
        }
        __syncthreads();

        const int ch_l = lane * 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tk_loc = warp * 4 + j;
            const int tg = tok_base + half * 32 + tk_loc;
            if (tg < T) {
                float a = 0.0f, b = 0.0f;
                const size_t xrow = static_cast<size_t>(tg) * H4 + i_base + ch_l;
                #pragma unroll
                for (int st_i = 0; st_i < 4; ++st_i) {
                    const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(X_norm + xrow + static_cast<size_t>(st_i) * H);
                    const float2 xf = __bfloat1622float2(xv);
                    a = fmaf(xf.x, sh.g_f[st_i][tk_loc][ch_l],     a);
                    b = fmaf(xf.y, sh.g_f[st_i][tk_loc][ch_l + 1], b);
                }
                a *= 0.25f;
                b *= 0.25f;
                const size_t yoff = static_cast<size_t>(tg) * H + i_base + ch_l;
                *reinterpret_cast<__nv_bfloat162*>(Y_out + yoff) = __floats2bfloat162_rn(a, b);
                if constexpr (FUSE_H64_ROT) {
                    float t0 = a + b, t1 = a - b;
                    a = t0; b = t1;
                    #pragma unroll
                    for (int mask = 1; mask <= 16; mask <<= 1) {
                        float oa = __shfl_xor_sync(0xffffffffu, a, mask);
                        float ob = __shfl_xor_sync(0xffffffffu, b, mask);
                        bool hi = (lane & mask) != 0;
                        a = hi ? (oa - a) : (a + oa);
                        b = hi ? (ob - b) : (b + ob);
                    }
                    *reinterpret_cast<__half2*>(Y_rot + yoff) = __floats2half2_rn(a * 0.125f, b * 0.125f);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// PoC-D Wave H4: Zero-X_norm + Fused W_inj + Full 2-Stage cp.async Double-Buffered HC-Down & HC-Up (2 CTAs/SM!)
//   - HC-1 (`hc_wb_invrms_inj_prefill_kernel`): 1 CTA/tok, single-pass X (H==2048), 1x block_out, computes inv_rms + exact W_inj!
//   - HC-2 (`hc_down_1pass_sk_i8_2stage_znorm_kernel`): 2-stage cp.async XOR-swizzled sh_w[2][256][64] + sh_xq[2][64][64] (41.5 KB -> 2 CTAs/SM!), 1 barrier/k0!
//   - HC-3 (`hc_up_mix_i8_2stage_znorm_kernel`): 2-stage cp.async XOR-swizzled BK=64 (42.2 KB -> 2 CTAs/SM!), 1 barrier/k0, 1-pass FP16 gate, inline WHT-64!
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_INJ>
__global__ void __launch_bounds__(256, 2) hc_wb_invrms_inj_prefill_kernel(
    __nv_bfloat16* __restrict__ X,              // [T_cur, 4, H] (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ block_out,// [T_cur, H]    (unused if !DO_WRITEBACK)
    const float* __restrict__ prev_inj,         // [T_cur, 4]    (unused if !DO_WRITEBACK)
    const float* __restrict__ gamma,            // [4, H]        (unused if !HAS_INJ)
    const __nv_bfloat16* __restrict__ W_inj,    // [4, 4*H]      (unused if !HAS_INJ)
    float* __restrict__ inv_rms_out,            // [T_cur, 4]
    float* __restrict__ Inj_out,                // [T_cur, 4]    (unused if !HAS_INJ)
    int T_cur, int H, float eps = 1e-6f
) {
    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sm[4][8];

    if constexpr (!DO_WRITEBACK && !HAS_INJ) {
        const int t = blockIdx.x;
        const int s = blockIdx.y;
        if (t >= T_cur || s >= 4) return;
        const __nv_bfloat16* xr = X + (static_cast<size_t>(t) * 4 + s) * H;
        float ss = 0.0f;
        for (int i = tid * 8; i < H; i += 256 * 8) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(xr + i);
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv[p]);
                ss = fmaf(xf.x, xf.x, ss);
                ss = fmaf(xf.y, xf.y, ss);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sm[0][warp] = ss;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sm[0][tid] : 0.0f;
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            if (tid == 0) inv_rms_out[static_cast<size_t>(t) * 4 + s] = rsqrtf(v / static_cast<float>(H) + eps);
        }
        return;
    }

    // Grid = T_cur: 1 CTA per token across all 4 streams!
    const int t = blockIdx.x;
    if (t >= T_cur) return;

    float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 braw_reg = make_uint4(0, 0, 0, 0);
    if constexpr (DO_WRITEBACK) {
        const float4 p4 = *reinterpret_cast<const float4*>(prev_inj + static_cast<size_t>(t) * 4);
        ws[0] = 2.0f / (1.0f + __expf(-p4.x));
        ws[1] = 2.0f / (1.0f + __expf(-p4.y));
        ws[2] = 2.0f / (1.0f + __expf(-p4.z));
        ws[3] = 2.0f / (1.0f + __expf(-p4.w));
        if (H == 2048) {
            braw_reg = *reinterpret_cast<const uint4*>(block_out + static_cast<size_t>(t) * 2048 + tid * 8);
        }
    }

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (H == 2048) {
        const int i = tid * 8;
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&braw_reg);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            __nv_bfloat16* xr = X + (static_cast<size_t>(t) * 4 + s) * 2048;
            uint4 xraw = *reinterpret_cast<const uint4*>(xr + i);
            auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
            float ss = 0.0f;
            if constexpr (DO_WRITEBACK) {
                const float w_s = ws[s];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 xf = __bfloat1622float2(xv[p]);
                    float2 bf = __bfloat1622float2(bv[p]);
                    float nx = __bfloat162float(__float2bfloat16(xf.x + bf.x * w_s));
                    float ny = __bfloat162float(__float2bfloat16(xf.y + bf.y * w_s));
                    xv[p] = __floats2bfloat162_rn(nx, ny);
                    ss = fmaf(nx, nx, ss);
                    ss = fmaf(ny, ny, ss);
                }
                *reinterpret_cast<uint4*>(xr + i) = xraw;
            } else {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 xf = __bfloat1622float2(xv[p]);
                    ss = fmaf(xf.x, xf.x, ss);
                    ss = fmaf(xf.y, xf.y, ss);
                }
            }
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
                    float ir = rsqrtf(v * (1.0f / 2048.0f) + eps);
                    sm[s][0] = ir;
                    inv_rms_out[static_cast<size_t>(t) * 4 + s] = ir;
                }
            }
            __syncthreads();
            if constexpr (HAS_INJ) {
                const float inv = sm[s][0];
                const float* gr = gamma + static_cast<size_t>(s) * 2048;
                const float4 g0 = __ldg(reinterpret_cast<const float4*>(gr + i));
                const float4 g1 = __ldg(reinterpret_cast<const float4*>(gr + i + 4));
                float2 f0 = __bfloat1622float2(xv[0]);
                float2 f1 = __bfloat1622float2(xv[1]);
                float2 f2 = __bfloat1622float2(xv[2]);
                float2 f3 = __bfloat1622float2(xv[3]);
                // Exact BF16-rounded X_norm in registers (matches X_norm @ W_inj^T to ~1e-5!)
                f0 = __bfloat1622float2(__floats2bfloat162_rn(f0.x * inv * g0.x, f0.y * inv * g0.y));
                f1 = __bfloat1622float2(__floats2bfloat162_rn(f1.x * inv * g0.z, f1.y * inv * g0.w));
                f2 = __bfloat1622float2(__floats2bfloat162_rn(f2.x * inv * g1.x, f2.y * inv * g1.y));
                f3 = __bfloat1622float2(__floats2bfloat162_rn(f3.x * inv * g1.z, f3.y * inv * g1.w));
                const int k_off = s * 2048 + i;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(r) * 8192 + k_off));
                    const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                    float2 w0 = __bfloat1622float2(wv[0]);
                    float2 w1 = __bfloat1622float2(wv[1]);
                    float2 w2 = __bfloat1622float2(wv[2]);
                    float2 w3 = __bfloat1622float2(wv[3]);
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
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            __nv_bfloat16* xr = X + (static_cast<size_t>(t) * 4 + s) * H;
            const float w_s = ws[s];
            float ss = 0.0f;
            for (int i = tid * 8; i < H; i += 256 * 8) {
                uint4 xraw = *reinterpret_cast<const uint4*>(xr + i);
                auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
                if constexpr (DO_WRITEBACK) {
                    const uint4 braw = *reinterpret_cast<const uint4*>(block_out + static_cast<size_t>(t) * H + i);
                    const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&braw);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 xf = __bfloat1622float2(xv[p]);
                        float2 bf = __bfloat1622float2(bv[p]);
                        float nx = __bfloat162float(__float2bfloat16(xf.x + bf.x * w_s));
                        float ny = __bfloat162float(__float2bfloat16(xf.y + bf.y * w_s));
                        xv[p] = __floats2bfloat162_rn(nx, ny);
                        ss = fmaf(nx, nx, ss); ss = fmaf(ny, ny, ss);
                    }
                    *reinterpret_cast<uint4*>(xr + i) = xraw;
                } else {
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 xf = __bfloat1622float2(xv[p]);
                        ss = fmaf(xf.x, xf.x, ss); ss = fmaf(xf.y, xf.y, ss);
                    }
                }
            }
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
                    float ir = rsqrtf(v / static_cast<float>(H) + eps);
                    sm[s][0] = ir;
                    inv_rms_out[static_cast<size_t>(t) * 4 + s] = ir;
                }
            }
            __syncthreads();
            if constexpr (HAS_INJ) {
                const float inv = sm[s][0];
                const float* gr = gamma + static_cast<size_t>(s) * H;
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
                        const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(r) * H4 + k_off));
                        const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                        float2 w0 = __bfloat1622float2(wv[0]), w1 = __bfloat1622float2(wv[1]);
                        float2 w2 = __bfloat1622float2(wv[2]), w3 = __bfloat1622float2(wv[3]);
                        inj_acc[r] = fmaf(f0.x, w0.x, inj_acc[r]); inj_acc[r] = fmaf(f0.y, w0.y, inj_acc[r]);
                        inj_acc[r] = fmaf(f1.x, w1.x, inj_acc[r]); inj_acc[r] = fmaf(f1.y, w1.y, inj_acc[r]);
                        inj_acc[r] = fmaf(f2.x, w2.x, inj_acc[r]); inj_acc[r] = fmaf(f2.y, w2.y, inj_acc[r]);
                        inj_acc[r] = fmaf(f3.x, w3.x, inj_acc[r]); inj_acc[r] = fmaf(f3.y, w3.y, inj_acc[r]);
                    }
                }
            }
        }
    }

    if constexpr (HAS_INJ) {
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
            Inj_out[static_cast<size_t>(t) * 4 + tid] = sum * 0.25f;
        }
    }
}

// Wave H4b HC-Down: FULL 2-Stage cp.async W_down_q8 + Register-Prefetched X Overlapped Behind INT8 MMAs + BF16 Part (8 MB, 2x less DRAM!)
__global__ __launch_bounds__(256, 2)
void hc_down_1pass_sk_i8_2stage_znorm_kernel(
    const __nv_bfloat16* __restrict__ X,      // [T_cur, 4*H] (L2-hot!)
    const float* __restrict__ inv_rms,        // [T_cur, 4]
    const float* __restrict__ gamma,          // [4*H]
    const int8_t* __restrict__ W_down_q8,     // [R, 4*H] (R == 256!)
    const float* __restrict__ W_down_sc,      // [R]
    __nv_bfloat16* __restrict__ partial_bf16, // [SK, T_cur, R] (2x smaller -> keeps X in L2!)
    int T_cur, int H, int R, int SK
) {
    const int tok_base = blockIdx.x * 64;
    const int sk       = blockIdx.y;
    if (tok_base >= T_cur || sk >= SK) return;

    const int H4       = 4 * H;
    const int k_per_sk = ((H4 / SK) + 63) & ~63;
    const int k_beg    = sk * k_per_sk;
    const int k_end    = min(H4, k_beg + k_per_sk);
    if (k_beg >= k_end) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps = 4 R-warps x 2 T-warps
    const int warp = tid >> 5;
    const int wn   = warp >> 1;
    const int wt   = warp & 1;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const bool single_stream = (SK >= 4) && ((SK & 3) == 0) && ((k_beg / H) == ((k_end - 1) / H));
    const int st_const = k_beg / H;

    // 42.5 KB static SMEM (XOR-swizzled 16B chunks: c16 ^ (row & 3)) -> 2 CTAs/SM!
    __shared__ alignas(16) int8_t sh_w[2][256][64];  // 32,768 B
    __shared__ alignas(16) int8_t sh_xq[2][64][64];  //  8,192 B
    __shared__ alignas(16) float  sh_xsc[2][64];     //    512 B
    __shared__ alignas(16) float  sh_ir[64][4];      //  1,024 B

    if (tid < 64) {
        const int tg = tok_base + tid;
        if (tg < T_cur) {
            *reinterpret_cast<float4*>(&sh_ir[tid][0]) = *reinterpret_cast<const float4*>(inv_rms + static_cast<size_t>(tg) * 4);
        } else {
            *reinterpret_cast<float4*>(&sh_ir[tid][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    float tot[4][4][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int w_r0  = tid >> 2;        // 0..63
    const int w_c16 = tid & 3;         // 0..3 (16B chunk!)
    const int x_r0  = tid >> 3;        // 0..31
    const int x_c   = (tid & 7) * 8;   // 0, 8, ..., 56
    const int x_c16 = (tid & 7) >> 1;  // 0..3
    const int x_h8  = (tid & 1) << 3;  // 0 or 8

    auto issue_w = [&](int stage, int k0) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int wr = w_r0 + p * 64;
            const int sc16 = w_c16 ^ (wr & 3);
            const uint32_t sw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[stage][wr][sc16 << 4]));
            const void* gw = W_down_q8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw), "l"(gw));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto load_quant_x = [&](int stage, int k0) {
        const int st_s = single_stream ? st_const : ((H == 2048) ? (k0 >> 11) : (k0 / H));
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int xr = x_r0 + p * 32;
            const int tg = tok_base + xr;
            const uint4 raw = (tg < T_cur) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tg) * H4 + k0 + x_c)
                                           : make_uint4(0, 0, 0, 0);
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 v0 = __bfloat1622float2(bv[0]);
            float2 v1 = __bfloat1622float2(bv[1]);
            float2 v2 = __bfloat1622float2(bv[2]);
            float2 v3 = __bfloat1622float2(bv[3]);
            float f0, f1, f2, f3, f4, f5, f6, f7;
            if (single_stream) {
                f0 = v0.x * g0.x; f1 = v0.y * g0.y; f2 = v1.x * g0.z; f3 = v1.y * g0.w;
                f4 = v2.x * g1.x; f5 = v2.y * g1.y; f6 = v3.x * g1.z; f7 = v3.y * g1.w;
            } else {
                const float ir = sh_ir[xr][st_s];
                f0 = v0.x * ir * g0.x; f1 = v0.y * ir * g0.y; f2 = v1.x * ir * g0.z; f3 = v1.y * ir * g0.w;
                f4 = v2.x * ir * g1.x; f5 = v2.y * ir * g1.y; f6 = v3.x * ir * g1.z; f7 = v3.y * ir * g1.w;
            }
            float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                               fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
            const float sc  = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            if ((tid & 7) == 0) sh_xsc[stage][xr] = sc;
            auto pack4 = [&](float a0, float a1, float a2, float a3) -> uint32_t {
                int q0 = max(-127, min(127, __float2int_rn(a0 * inv)));
                int q1 = max(-127, min(127, __float2int_rn(a1 * inv)));
                int q2 = max(-127, min(127, __float2int_rn(a2 * inv)));
                int q3 = max(-127, min(127, __float2int_rn(a3 * inv)));
                return (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8)
                     | ((uint32_t)(q2 & 0xFF) << 16) | ((uint32_t)(q3 & 0xFF) << 24);
            };
            uint2 p2;
            p2.x = pack4(f0, f1, f2, f3);
            p2.y = pack4(f4, f5, f6, f7);
            const int sc16 = x_c16 ^ (xr & 3);
            *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = p2;
        }
    };

    const int n_steps = (k_end - k_beg) >> 6;
    __syncthreads(); // sh_ir ready!
    issue_w(0, k_beg);
    load_quant_x(0, k_beg);

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            issue_w(nxt, k_beg + ((step + 1) << 6));
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        // Compute cur stage while nxt W_down_q8 streams in background!
        float xsc0[4], xsc1[4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt = wt * 32 + tm * 8 + t * 2;
            xsc0[tm] = sh_xsc[cur][lt + 0];
            xsc1[tm] = sh_xsc[cur][lt + 1];
        }
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            int32_t dg[4][4];
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) dg[tm][0] = dg[tm][1] = dg[tm][2] = dg[tm][3] = 0;
            const int wr_base = wn * 64 + rn * 16;
            const int wr = wr_base + (lane & 15);
            #pragma unroll
            for (int k32 = 0; k32 < 2; ++k32) {
                const int c16_a = (k32 << 1) + (lane >> 4);
                const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[cur][wr][(c16_a ^ (wr & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    const int xr = wt * 32 + tm * 8 + (lane & 7);
                    uint32_t b0, b1;
                    const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_xq[cur][xr][(c16_b ^ (xr & 3)) << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(ax));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+r"(dg[tm][0]), "+r"(dg[tm][1]), "+r"(dg[tm][2]), "+r"(dg[tm][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                tot[rn][tm][0] = fmaf(static_cast<float>(dg[tm][0]), xsc0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(static_cast<float>(dg[tm][1]), xsc1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(static_cast<float>(dg[tm][2]), xsc0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(static_cast<float>(dg[tm][3]), xsc1[tm], tot[rn][tm][3]);
            }
        }
        // Quantize nxt X into sh_xq[nxt] (disjoint buffer!) and sync before step+1 overwrites cur!
        if (step + 1 < n_steps) {
            load_quant_x(nxt, k_beg + ((step + 1) << 6));
            __syncthreads();
        }
    }

    // Stage BF16 partials into dead sh_w (32 KB = 64 x 256 BF16 exact!) -> 100% coalesced uint4 flush!
    __syncthreads();
    auto* sh_out = reinterpret_cast<__nv_bfloat16(*)[256]>(sh_w);
    float wsc0[4], wsc1[4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        wsc0[rn] = __ldg(W_down_sc + rr0) * 0.25f;
        wsc1[rn] = __ldg(W_down_sc + rr1) * 0.25f;
    }
    #pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        const int lt0 = wt * 32 + tm * 8 + t * 2, lt1 = lt0 + 1;
        const float ir0 = single_stream ? sh_ir[lt0][st_const] : 1.0f;
        const float ir1 = single_stream ? sh_ir[lt1][st_const] : 1.0f;
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
            sh_out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0[rn]);
            sh_out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1[rn]);
            sh_out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0[rn]);
            sh_out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1[rn]);
        }
    }
    __syncthreads();
    const size_t sk_off = static_cast<size_t>(sk) * T_cur * R;
    // 64 * 256 BF16 = 2048 uint4 / 256 threads = 8 coalesced uint4 stores/thread!
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = tid + p * 256;
        const int lt = idx >> 5;          // 0..63
        const int c  = (idx & 31) * 8;    // 0..248
        const int tg = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + c) =
                *reinterpret_cast<const uint4*>(&sh_out[lt][c]);
        }
    }
}

// Zero-SMEM, Zero-Barrier Warp-Per-Token BF16 Split-K Reduce + SiLU + M_q8/M_sc (8 tokens/CTA, uint4 BF16 loads!)
__global__ void hc_down_sk_reduce_q8_only_kernel(
    const __nv_bfloat16* __restrict__ partial_bf16, // [SK, T_cur, R] (R == 256!)
    int8_t* __restrict__ M_q8,                      // [T_cur, R]
    float* __restrict__ M_sc,                       // [T_cur]
    int T_cur, int R, int SK
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok  = blockIdx.x * 8 + warp;
    if (tok >= T_cur) return;

    const int c0 = lane * 8;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t base_off  = static_cast<size_t>(tok) * R + c0;
    for (int sk = 0; sk < SK; ++sk) {
        const uint4 raw = *reinterpret_cast<const uint4*>(partial_bf16 + static_cast<size_t>(sk) * sk_stride + base_off);
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
        float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
        acc[0] += f0.x; acc[1] += f0.y; acc[2] += f1.x; acc[3] += f1.y;
        acc[4] += f2.x; acc[5] += f2.y; acc[6] += f3.x; acc[7] += f3.y;
    }
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc[k] = acc[k] / (1.0f + __expf(-acc[k]));
        amax = fmaxf(amax, fabsf(acc[k]));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) M_sc[tok] = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    auto pack4 = [&](float x0, float x1, float x2, float x3) -> uint32_t {
        int q0 = max(-127, min(127, __float2int_rn(x0 * inv)));
        int q1 = max(-127, min(127, __float2int_rn(x1 * inv)));
        int q2 = max(-127, min(127, __float2int_rn(x2 * inv)));
        int q3 = max(-127, min(127, __float2int_rn(x3 * inv)));
        return (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8)
             | ((uint32_t)(q2 & 0xFF) << 16) | ((uint32_t)(q3 & 0xFF) << 24);
    };
    uint2 p2;
    p2.x = pack4(acc[0], acc[1], acc[2], acc[3]);
    p2.y = pack4(acc[4], acc[5], acc[6], acc[7]);
    *reinterpret_cast<uint2*>(M_q8 + base_off) = p2;
}

// ============================================================================
// Lane W2-B: Prefill HC-Down Self-Resetting Turnstile (1 Launch, L2-Hot Reduce, 0 LSB diffs!)
//   - Fuses hc_down_1pass_sk_i8_2stage_znorm_kernel + hc_down_sk_reduce_q8_only_kernel!
//   - Grid: dim3((T_cur + 63) / 64, SK), Block: 256 threads (2 CTAs/SM, 42.5 KB SMEM!)
//   - All SK CTAs for token-tile t_blk write partial_bf16[sk, t_blk*64..+63, 256],
//     __threadfence() + __syncthreads(), atomicAdd(&sk_done_prefill[t_blk], 1u).
//   - The last CTA resets sk_done_prefill[t_blk] = 0 and immediately reduces sk=0..SK-1
//     in exact order (reading own sk from SMEM sh_out and peers via ld.global.cg) -> (M_q8, M_sc)!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void hc_down_1pass_sk_i8_turnstile_kernel(
    const __nv_bfloat16* __restrict__ X,      // [T_cur, 4*H] (L2-hot!)
    const float* __restrict__ inv_rms,        // [T_cur, 4]
    const float* __restrict__ gamma,          // [4*H]
    const int8_t* __restrict__ W_down_q8,     // [R, 4*H] (R == 256!)
    const float* __restrict__ W_down_sc,      // [R]
    __nv_bfloat16* __restrict__ partial_bf16, // [SK, T_cur, R] (L2-resident!)
    int8_t* __restrict__ M_q8,                // [T_cur, R]
    float* __restrict__ M_sc,                 // [T_cur]
    uint32_t* __restrict__ sk_done_prefill,   // [(T_cur + 63) / 64] zero-init, self-resetting!
    int T_cur, int H, int R, int SK
) {
    const int t_blk    = blockIdx.x;
    const int tok_base = t_blk * 64;
    const int sk       = blockIdx.y;
    if (tok_base >= T_cur || sk >= SK) return;

    const int H4       = 4 * H;
    const int k_per_sk = ((H4 / SK) + 63) & ~63;
    const int k_beg    = sk * k_per_sk;
    const int k_end    = min(H4, k_beg + k_per_sk);
    if (k_beg >= k_end) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps = 4 R-warps x 2 T-warps
    const int warp = tid >> 5;
    const int wn   = warp >> 1;
    const int wt   = warp & 1;
    const int lane = tid & 31;

    const bool single_stream = (SK >= 4) && ((SK & 3) == 0) && ((k_beg / H) == ((k_end - 1) / H));
    const int st_const = k_beg / H;

    // 42.5 KB static SMEM (XOR-swizzled 16B chunks: c16 ^ (row & 3)) -> 2 CTAs/SM!
    __shared__ alignas(16) int8_t sh_w[2][256][64];  // 32,768 B (reused as sh_out[64][256] BF16!)
    __shared__ alignas(16) int8_t sh_xq[2][64][64];  //  8,192 B
    __shared__ alignas(16) float  sh_xsc[2][64];     //    512 B
    __shared__ alignas(16) float  sh_ir[64][4];      //  1,024 B
    __shared__ int sh_is_last;

    if (tid < 64) {
        const int tg = tok_base + tid;
        if (tg < T_cur) {
            *reinterpret_cast<float4*>(&sh_ir[tid][0]) = *reinterpret_cast<const float4*>(inv_rms + static_cast<size_t>(tg) * 4);
        } else {
            *reinterpret_cast<float4*>(&sh_ir[tid][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    float tot[4][4][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    auto issue_w = [&](int stage, int k0) {
        const int w_r0  = tid >> 2;
        const int w_c16 = tid & 3;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int wr = w_r0 + p * 64;
            const int sc16 = w_c16 ^ (wr & 3);
            const uint32_t sw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[stage][wr][sc16 << 4]));
            const void* gw = W_down_q8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw), "l"(gw));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto load_quant_x = [&](int stage, int k0) {
        const int x_r0  = tid >> 3;
        const int x_c   = (tid & 7) * 8;
        const int x_c16 = (tid & 7) >> 1;
        const int x_h8  = (tid & 1) << 3;
        const int st_s = single_stream ? st_const : ((H == 2048) ? (k0 >> 11) : (k0 / H));
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int xr = x_r0 + p * 32;
            const int tg = tok_base + xr;
            const uint4 raw = (tg < T_cur) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tg) * H4 + k0 + x_c)
                                           : make_uint4(0, 0, 0, 0);
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float ir = single_stream ? 1.0f : sh_ir[xr][st_s];
            const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
            float2 v0 = __bfloat1622float2(bv[0]);
            float2 v1 = __bfloat1622float2(bv[1]);
            v0.x = v0.x * ir * g0.x; v0.y = v0.y * ir * g0.y;
            v1.x = v1.x * ir * g0.z; v1.y = v1.y * ir * g0.w;
            const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));
            float2 v2 = __bfloat1622float2(bv[2]);
            float2 v3 = __bfloat1622float2(bv[3]);
            v2.x = v2.x * ir * g1.x; v2.y = v2.y * ir * g1.y;
            v3.x = v3.x * ir * g1.z; v3.y = v3.y * ir * g1.w;
            float amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                               fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
            const float sc  = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            if ((tid & 7) == 0) sh_xsc[stage][xr] = sc;
            auto pack4 = [&](float a0, float a1, float a2, float a3) -> uint32_t {
                int q0 = max(-127, min(127, __float2int_rn(a0 * inv)));
                int q1 = max(-127, min(127, __float2int_rn(a1 * inv)));
                int q2 = max(-127, min(127, __float2int_rn(a2 * inv)));
                int q3 = max(-127, min(127, __float2int_rn(a3 * inv)));
                return (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8)
                     | ((uint32_t)(q2 & 0xFF) << 16) | ((uint32_t)(q3 & 0xFF) << 24);
            };
            uint2 p2;
            p2.x = pack4(v0.x, v0.y, v1.x, v1.y);
            p2.y = pack4(v2.x, v2.y, v3.x, v3.y);
            const int sc16 = x_c16 ^ (xr & 3);
            *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = p2;
        }
    };

    const int n_steps = (k_end - k_beg) >> 6;
    __syncthreads();
    issue_w(0, k_beg);
    load_quant_x(0, k_beg);

    #pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            issue_w(nxt, k_beg + ((step + 1) << 6));
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const int t_lane = lane & 3;
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int wr = wn * 64 + rn * 16 + (lane & 15);
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                const int xr = wt * 32 + tm * 8 + (lane & 7);
                #pragma unroll
                for (int k32 = 0; k32 < 2; ++k32) {
                    const int c16_a = (k32 << 1) + (lane >> 4);
                    const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
                    uint32_t a0, a1, a2, a3, b0, b1;
                    const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[cur][wr][(c16_a ^ (wr & 3)) << 4]));
                    const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_xq[cur][xr][(c16_b ^ (xr & 3)) << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(ax));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                const int lt = wt * 32 + tm * 8 + t_lane * 2;
                const float xsc0 = sh_xsc[cur][lt + 0];
                const float xsc1 = sh_xsc[cur][lt + 1];
                tot[rn][tm][0] = fmaf(static_cast<float>(d0), xsc0, tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(static_cast<float>(d1), xsc1, tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(static_cast<float>(d2), xsc0, tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(static_cast<float>(d3), xsc1, tot[rn][tm][3]);
            }
        }
        if (step + 1 < n_steps) {
            load_quant_x(nxt, k_beg + ((step + 1) << 6));
            __syncthreads();
        }
    }

    // Stage BF16 partials into dead sh_w (32 KB = 64 x 256 BF16 exact!) -> 100% coalesced uint4 flush!
    __syncthreads();
    auto* sh_out = reinterpret_cast<__nv_bfloat16(*)[256]>(sh_w);
    const int g = lane >> 2;
    const int t = lane & 3;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt0 = wt * 32 + tm * 8 + t * 2, lt1 = lt0 + 1;
            const float ir0 = single_stream ? sh_ir[lt0][st_const] : 1.0f;
            const float ir1 = single_stream ? sh_ir[lt1][st_const] : 1.0f;
            sh_out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh_out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh_out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh_out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off = static_cast<size_t>(sk) * sk_stride;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = tid + p * 256;
        const int lt = idx >> 5;       // 0..63
        const int c  = (idx & 31) * 8; // 0..248
        const int tg = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + c) =
                *reinterpret_cast<const uint4*>(&sh_out[lt][c]);
        }
    }

    // Flush all partial_bf16 stores to L2 before incrementing turnstile counter!
    __threadfence();
    __syncthreads();
    const int active_sk = min(SK, (H4 + k_per_sk - 1) / k_per_sk);
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done_prefill[t_blk], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(active_sk - 1)) ? 1 : 0;
        if (sh_is_last) sk_done_prefill[t_blk] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last CTA reduces all active_sk splits in exact s=0..active_sk-1 order (0 LSB diffs vs 2-kernel path!)
    const int c0 = lane * 8;
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        const int lt  = warp * 8 + j;
        const int tok = tok_base + lt;
        if (tok >= T_cur) break;

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const size_t base_off = static_cast<size_t>(tok) * R + c0;
        for (int s = 0; s < active_sk; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh_out[lt][c0]);
            } else {
                const void* ptr = partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off;
                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                             : "l"(ptr));
            }
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
            const float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
            acc[0] += f0.x; acc[1] += f0.y; acc[2] += f1.x; acc[3] += f1.y;
            acc[4] += f2.x; acc[5] += f2.y; acc[6] += f3.x; acc[7] += f3.y;
        }
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc[k] = acc[k] / (1.0f + __expf(-acc[k]));
            amax = fmaxf(amax, fabsf(acc[k]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (lane == 0) M_sc[tok] = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        auto pack4 = [&](float x0, float x1, float x2, float x3) -> uint32_t {
            int q0 = max(-127, min(127, __float2int_rn(x0 * inv)));
            int q1 = max(-127, min(127, __float2int_rn(x1 * inv)));
            int q2 = max(-127, min(127, __float2int_rn(x2 * inv)));
            int q3 = max(-127, min(127, __float2int_rn(x3 * inv)));
            return (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8)
                 | ((uint32_t)(q2 & 0xFF) << 16) | ((uint32_t)(q3 & 0xFF) << 24);
        };
        uint2 p2;
        p2.x = pack4(acc[0], acc[1], acc[2], acc[3]);
        p2.y = pack4(acc[4], acc[5], acc[6], acc[7]);
        *reinterpret_cast<uint2*>(M_q8 + base_off) = p2;
    }
}

inline void launch_hc_down_1pass_sk_i8_turnstile(
    const __nv_bfloat16* X, const float* inv_rms, const float* gamma,
    const int8_t* W_down_q8, const float* W_down_sc,
    __nv_bfloat16* partial_bf16, int8_t* M_q8, float* M_sc,
    uint32_t* sk_done_prefill,
    int T_cur, int H, int R, int SK, cudaStream_t stream = nullptr
) {
    if (T_cur <= 0) return;
    const int n_t64 = (T_cur + 63) / 64;
    hc_down_1pass_sk_i8_turnstile_kernel<<<dim3(n_t64, SK), 256, 0, stream>>>(
        X, inv_rms, gamma, W_down_q8, W_down_sc, partial_bf16, M_q8, M_sc,
        sk_done_prefill, T_cur, H, R, SK);
}

// Wave H4 HC-Up: Full 2-Stage cp.async XOR-Swizzled BK=64 (42.2 KB -> 2 CTAs/SM!), 1 barrier/k0, 1-Pass FP16 Gate, Zero-X_norm, Inline WHT-64 + Direct (Y_q8, Y_sc)!
template <bool FUSE_H64_ROT>
__global__ void __launch_bounds__(256, 2) hc_up_mix_i8_2stage_znorm_kernel(
    const int8_t* __restrict__ M_q8,
    const float*  __restrict__ M_sc,
    const int8_t* __restrict__ W_up_q8,
    const float*  __restrict__ W_up_sc,
    const __nv_bfloat16* __restrict__ X,      // [T_cur, 4*H] (L2-hot!)
    const float*  __restrict__ inv_rms,       // [T_cur, 4]
    const float*  __restrict__ gamma,         // [4*H]
    __nv_bfloat16* __restrict__ Y_out,
    __half* __restrict__ Y_rot,
    int T_cur, int H, int R,
    int8_t* __restrict__ Y_q8 = nullptr,
    float*  __restrict__ Y_sc = nullptr,
    uint32_t* __restrict__ tok_done = nullptr
) {
    const int i_base   = blockIdx.x * 64;
    const int tok_base = blockIdx.y * 64;
    if (i_base >= H || tok_base >= T_cur) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp >> 2;
    const int s    = warp & 3;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    // 42.25 KB static SMEM -> 2 CTAs/SM on sm_120a!
    union ShMem {
        struct {
            int8_t m[2][64][64];     //  8,192 B (XOR-swizzled!)
            int8_t w[2][4][64][64];  // 32,768 B (XOR-swizzled!)
            float  msc[64];          //    256 B
        } k;
        __half g_h[4][64][64];       // 32,768 B
    };
    __shared__ alignas(16) ShMem sh;
    __shared__ alignas(16) float sh_ir[64][4]; // 1,024 B

    if (tid < 64) {
        const int tg = tok_base + tid;
        sh.k.msc[tid] = (tg < T_cur) ? __ldg(M_sc + tg) : 0.0f;
        if (tg < T_cur) {
            *reinterpret_cast<float4*>(&sh_ir[tid][0]) = *reinterpret_cast<const float4*>(inv_rms + static_cast<size_t>(tg) * 4);
        } else {
            *reinterpret_cast<float4*>(&sh_ir[tid][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    int32_t d[4][4][4];
    #pragma unroll
    for (int cn = 0; cn < 4; ++cn)
        #pragma unroll
        for (int qt = 0; qt < 4; ++qt)
            d[cn][qt][0] = d[cn][qt][1] = d[cn][qt][2] = d[cn][qt][3] = 0;

    const int w_r   = tid >> 2; // 0..63
    const int w_c16 = tid & 3;  // 0..3
    const int sc16_w = w_c16 ^ (w_r & 3);
    const int tg_m   = tok_base + w_r;
    const int tg_m_safe = (tg_m < T_cur) ? tg_m : (T_cur - 1);
    const int sb_m   = (tg_m < T_cur) ? 16 : 0;

    auto issue_stage = [&](int stage, int k0) {
        const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.m[stage][w_r][sc16_w << 4]));
        const void* gm_ptr = M_q8 + static_cast<size_t>(tg_m_safe) * R + k0 + (w_c16 << 4);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sm), "l"(gm_ptr), "r"(sb_m));
        #pragma unroll
        for (int st_i = 0; st_i < 4; ++st_i) {
            const uint32_t sw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[stage][st_i][w_r][sc16_w << 4]));
            const void* gw_ptr = W_up_q8 + static_cast<size_t>(st_i * H + i_base + w_r) * R + k0 + (w_c16 << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw), "l"(gw_ptr));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int n_steps = R >> 6;
    issue_stage(0, 0);
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            issue_stage(nxt, (step + 1) << 6);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        #pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            const int c16_a = (k32 << 1) + (lane >> 4);
            const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int qt = 0; qt < 4; ++qt) {
                const int mr = wt * 32 + qt * 8 + (lane & 7);
                const uint32_t am = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.m[cur][mr][(c16_b ^ (mr & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[qt]), "=r"(b1[qt]) : "r"(am));
            }
            #pragma unroll
            for (int cn = 0; cn < 4; ++cn) {
                const int wr = cn * 16 + (lane & 15);
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[cur][s][wr][(c16_a ^ (wr & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int qt = 0; qt < 4; ++qt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(d[cn][qt][0]), "+r"(d[cn][qt][1]), "+r"(d[cn][qt][2]), "+r"(d[cn][qt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[qt]), "r"(b1[qt]));
                }
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    float msc0[4], msc1[4];
    #pragma unroll
    for (int qt = 0; qt < 4; ++qt) {
        const int tk0 = wt * 32 + qt * 8 + t * 2;
        msc0[qt] = sh.k.msc[tk0 + 0] * 0.5f;
        msc1[qt] = sh.k.msc[tk0 + 1] * 0.5f;
    }
    __syncthreads();

    const int H4 = 4 * H;
    const int row_base = s * H + i_base;
    float sc0[4], sc1[4];
    #pragma unroll
    for (int cn = 0; cn < 4; ++cn) {
        sc0[cn] = __ldg(W_up_sc + row_base + cn * 16 + g);
        sc1[cn] = __ldg(W_up_sc + row_base + cn * 16 + g + 8);
    }

    // Blackwell fast hardware tanh.approx.f16x2 sigmoid: sigma(x) = 0.5 + 0.5 * tanh(0.5 * x) (4x fewer SFU ops!)
    const __half2 h_half = __float2half2_rn(0.5f);
    auto fast_sig2 = [&](float hx0, float hx1) -> __half2 {
        __half2 in2 = __floats2half2_rn(hx0, hx1);
        uint32_t out_u;
        asm("tanh.approx.f16x2 %0, %1;" : "=r"(out_u) : "r"(*reinterpret_cast<const uint32_t*>(&in2)));
        return __hfma2(*reinterpret_cast<const __half2*>(&out_u), h_half, h_half);
    };

    #pragma unroll
    for (int cn = 0; cn < 4; ++cn) {
        const int ch0 = cn * 16 + g, ch1 = ch0 + 8;
        #pragma unroll
        for (int qt = 0; qt < 4; ++qt) {
            const int tk0 = wt * 32 + qt * 8 + t * 2, tk1 = tk0 + 1;
            const __half2 s01 = fast_sig2(static_cast<float>(d[cn][qt][0]) * sc0[cn] * msc0[qt],
                                          static_cast<float>(d[cn][qt][1]) * sc0[cn] * msc1[qt]);
            const __half2 s23 = fast_sig2(static_cast<float>(d[cn][qt][2]) * sc1[cn] * msc0[qt],
                                          static_cast<float>(d[cn][qt][3]) * sc1[cn] * msc1[qt]);
            sh.g_h[s][tk0][ch0] = __low2half(s01);
            sh.g_h[s][tk1][ch0] = __high2half(s01);
            sh.g_h[s][tk0][ch1] = __low2half(s23);
            sh.g_h[s][tk1][ch1] = __high2half(s23);
        }
    }
    __syncthreads();

    const int ch_l = lane * 2;
    float2 gm[4];
    #pragma unroll
    for (int st_i = 0; st_i < 4; ++st_i) {
        gm[st_i] = __ldg(reinterpret_cast<const float2*>(gamma + static_cast<size_t>(st_i) * H + i_base + ch_l));
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int tk_loc = warp * 8 + j;
        const int tg = tok_base + tk_loc;
        if (tg < T_cur) {
            float a = 0.0f, b = 0.0f;
            const size_t xrow = static_cast<size_t>(tg) * H4 + i_base + ch_l;
            #pragma unroll
            for (int st_i = 0; st_i < 4; ++st_i) {
                const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(X + xrow + static_cast<size_t>(st_i) * H);
                const __half2 gv = *reinterpret_cast<const __half2*>(&sh.g_h[st_i][tk_loc][ch_l]);
                const float2 xf = __bfloat1622float2(xv);
                const float2 gf = __half22float2(gv);
                const float ir  = sh_ir[tk_loc][st_i];
                a = fmaf((xf.x * ir * gm[st_i].x), gf.x, a);
                b = fmaf((xf.y * ir * gm[st_i].y), gf.y, b);
            }
            a *= 0.25f;
            b *= 0.25f;
            const size_t yoff = static_cast<size_t>(tg) * H + i_base + ch_l;
            *reinterpret_cast<__nv_bfloat162*>(Y_out + yoff) = __floats2bfloat162_rn(a, b);
            if constexpr (FUSE_H64_ROT) {
                float t0 = a + b, t1 = a - b;
                a = t0; b = t1;
                #pragma unroll
                for (int mask = 1; mask <= 16; mask <<= 1) {
                    float oa = __shfl_xor_sync(0xffffffffu, a, mask);
                    float ob = __shfl_xor_sync(0xffffffffu, b, mask);
                    bool hi = (lane & mask) != 0;
                    a = hi ? (oa - a) : (a + oa);
                    b = hi ? (ob - b) : (b + ob);
                }
                const __half2 hrot = __floats2half2_rn(a * 0.125f, b * 0.125f);
                if (Y_rot != nullptr) {
                    *reinterpret_cast<__half2*>(Y_rot + yoff) = hrot;
                }
                if (Y_q8 != nullptr && Y_sc != nullptr && tok_done == nullptr) {
                    // Direct in-register per-64-block (g64) INT8 emission (0 LSB diffs vs h64_quant_fp16_to_i8_g64!)
                    const float2 hf = __half22float2(hrot);
                    float amax = fmaxf(fabsf(hf.x), fabsf(hf.y));
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const float sc  = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                    if (lane == 0) Y_sc[static_cast<size_t>(tg) * (H >> 6) + (i_base >> 6)] = sc;
                    int q0 = max(-127, min(127, __float2int_rn(hf.x * inv)));
                    int q1 = max(-127, min(127, __float2int_rn(hf.y * inv)));
                    uint16_t packed = static_cast<uint16_t>((q0 & 0xFF) | ((q1 & 0xFF) << 8));
                    *reinterpret_cast<uint16_t*>(Y_q8 + yoff) = packed;
                }
            }
        }
    }

    // Fused last-CTA per-token (pertok) INT8 emission matching h64_quant_fp16_to_i8_pertok_kernel (0 LSB diffs!)
    if constexpr (FUSE_H64_ROT) {
        if (Y_q8 != nullptr && Y_sc != nullptr && tok_done != nullptr && Y_rot != nullptr) {
            __syncthreads();
            __threadfence();
            __shared__ int sh_is_last_tok;
            if (tid == 0) {
                const uint32_t n_h64 = static_cast<uint32_t>(H >> 6);
                const uint32_t prev = atomicAdd(&tok_done[blockIdx.y], 1u);
                sh_is_last_tok = (prev == n_h64 - 1u) ? 1 : 0;
                if (sh_is_last_tok) tok_done[blockIdx.y] = 0u;
            }
            __syncthreads();
            if (sh_is_last_tok) {
                __half* sh_tok_base = reinterpret_cast<__half*>(&sh.g_h[0][0][0]);
                const bool use_smem_cache = (H <= 2048);
                __half* sh_tok = sh_tok_base + warp * 2048;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tg = tok_base + warp * 8 + j;
                    if (tg >= T_cur) break;
                    const __half* src = Y_rot + static_cast<size_t>(tg) * H;
                    int8_t* dst = Y_q8 + static_cast<size_t>(tg) * H;
                    float amax = 0.0f;
                    for (int c = lane * 8; c < H; c += 256) {
                        uint4 raw;
                        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(src + c));
                        if (use_smem_cache) *reinterpret_cast<uint4*>(sh_tok + c) = raw;
                        const __half2* hv = reinterpret_cast<const __half2*>(&raw);
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            float2 fv = __half22float2(hv[p]);
                            amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
                        }
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    if (lane == 0) Y_sc[tg] = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
                    for (int c = lane * 8; c < H; c += 256) {
                        uint4 raw;
                        if (use_smem_cache) {
                            raw = *reinterpret_cast<const uint4*>(sh_tok + c);
                        } else {
                            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                         : "l"(src + c));
                        }
                        const __half2* hv = reinterpret_cast<const __half2*>(&raw);
                        uint2 p2;
                        p2.x = h64_pack_h2x2_to_i8x4(hv[0], hv[1], inv);
                        p2.y = h64_pack_h2x2_to_i8x4(hv[2], hv[3], inv);
                        *reinterpret_cast<uint2*>(dst + c) = p2;
                    }
                }
            }
        }
    }
}

// Compute exact dynamic HC (optional writeback + RMSNorm + W_down/W_inj + fused W_up/sigmoid readout + optional WHT-64)!
// Supports BOTH BF16 and Row-Scaled INT8 (`FMT_INT8_ROW`) + Blackwell m16n8k16 TC fast-path at T=8!
template <bool DO_WRITEBACK>
inline void launch_hc_dynamic_readout_fused(
    __nv_bfloat16* X, const __nv_bfloat16* block_out, const float* prev_inj,
    const float* gamma, const optc::HcMatrixView& W_down, const optc::HcMatrixView& W_up, const __nv_bfloat16* W_inj,
    __nv_bfloat16* X_norm_tmp, __nv_bfloat16* M_down_tmp,
    float* Inj_out, __nv_bfloat16* Y_out, __nv_bfloat16* Y_rot_fp16_as_bf16,
    int T, int H, int R, cudaStream_t st = nullptr, float* tc_partial_buf = nullptr,
    bool force_tc_t1 = false, uint32_t* sk_done_buf = nullptr,
    bool fuse_fast = false,
    int8_t* Y_q8 = nullptr, float* Y_sc = nullptr, uint32_t* tok_done_buf = nullptr,
    uint32_t* sk_done_prefill = nullptr
) {
    const int H4 = 4 * H;
    const bool has_inj = (W_inj != nullptr && Inj_out != nullptr);
    const bool use_i8_down = W_down.is_int8();
    const bool use_i8_up   = W_up.is_int8();
    const bool want_q8 = (Y_q8 != nullptr && Y_sc != nullptr);

    // PoC-D Wave H4b Fast-Path: Zero-X_norm + Fused W_inj + Full 2-Stage cp.async HC-Down (BF16 part + X prefetch) & HC-Up (2 CTAs/SM!)
    if (!force_tc_t1 && T >= 32 && use_i8_down && use_i8_up && tc_partial_buf != nullptr && (H % 64 == 0) && (R == 256)) {
        const int n_t64 = (T + 63) / 64;
        const int sk = (n_t64 <= 32) ? 8 : 4;
        float*         inv_rms_buf = reinterpret_cast<float*>(X_norm_tmp);
        __nv_bfloat16* part_bf16   = reinterpret_cast<__nv_bfloat16*>(tc_partial_buf);
        int8_t*        m_q8        = reinterpret_cast<int8_t*>(part_bf16 + static_cast<size_t>(sk) * T * R);
        float*         m_sc        = reinterpret_cast<float*>(m_q8 + static_cast<size_t>(T) * R);

        if (has_inj) {
            hc_wb_invrms_inj_prefill_kernel<DO_WRITEBACK, true><<<T, 256, 0, st>>>(
                X, block_out, prev_inj, gamma, W_inj, inv_rms_buf, Inj_out, T, H);
        } else if constexpr (DO_WRITEBACK) {
            hc_wb_invrms_inj_prefill_kernel<true, false><<<T, 256, 0, st>>>(
                X, block_out, prev_inj, nullptr, nullptr, inv_rms_buf, nullptr, T, H);
        } else {
            hc_wb_invrms_inj_prefill_kernel<false, false><<<dim3(T, 4), 256, 0, st>>>(
                X, nullptr, nullptr, nullptr, nullptr, inv_rms_buf, nullptr, T, H);
        }
        if (sk_done_prefill != nullptr) {
            hc_down_1pass_sk_i8_turnstile_kernel<<<dim3(n_t64, sk), 256, 0, st>>>(
                X, inv_rms_buf, gamma, W_down.q8, W_down.sc, part_bf16, m_q8, m_sc, sk_done_prefill, T, H, R, sk);
        } else {
            hc_down_1pass_sk_i8_2stage_znorm_kernel<<<dim3(n_t64, sk), 256, 0, st>>>(
                X, inv_rms_buf, gamma, W_down.q8, W_down.sc, part_bf16, T, H, R, sk);
            hc_down_sk_reduce_q8_only_kernel<<<(T + 7) / 8, 256, 0, st>>>(
                part_bf16, m_q8, m_sc, T, R, sk);
        }
        if (Y_rot_fp16_as_bf16 != nullptr || want_q8) {
            hc_up_mix_i8_2stage_znorm_kernel<true><<<dim3(H / 64, n_t64), 256, 0, st>>>(
                m_q8, m_sc, W_up.q8, W_up.sc, X, inv_rms_buf, gamma, Y_out,
                reinterpret_cast<__half*>(Y_rot_fp16_as_bf16), T, H, R,
                Y_q8, Y_sc, tok_done_buf);
        } else {
            hc_up_mix_i8_2stage_znorm_kernel<false><<<dim3(H / 64, n_t64), 256, 0, st>>>(
                m_q8, m_sc, W_up.q8, W_up.sc, X, inv_rms_buf, gamma, Y_out, nullptr, T, H, R);
        }
        return;
    }

    hc_wb_per_stream_rmsnorm_kernel<DO_WRITEBACK><<<dim3(T, 4), 256, 0, st>>>(
        X, block_out, prev_inj, gamma, X_norm_tmp, T, H);
    const int n_down = has_inj ? (R + 4) : R;
    const int n_up_cta = (H + 3) / 4;
    const bool tc_any = use_i8_down && use_i8_up && tc_partial_buf != nullptr
                        && (H4 % 2048 == 0) && (R % 64 == 0) && (R <= 320) && (H % 16 == 0);
    const bool can_fuse_h64 = fuse_fast && (H % 64 == 0) && (R % 16 == 0);

    bool rot_fused = false;

    auto dispatch_chunk = [&](int off, int cnt) -> bool {
        const __nv_bfloat16* xn = X_norm_tmp + static_cast<size_t>(off) * H4;
        __nv_bfloat16* md = M_down_tmp + static_cast<size_t>(off) * R;
        float* inj_o = Inj_out ? (Inj_out + static_cast<size_t>(off) * 4) : nullptr;
        __nv_bfloat16* yo = Y_out + static_cast<size_t>(off) * H;
        __half* yrot = Y_rot_fp16_as_bf16 ? (reinterpret_cast<__half*>(Y_rot_fp16_as_bf16) + static_cast<size_t>(off) * H) : nullptr;
        const int min_tc = force_tc_t1 ? 1 : 2;
        if (cnt >= min_tc && cnt <= 8 && tc_any) {
            const int sk = 8;
            const int r_tot = has_inj ? (R + 4) : R;
            if (cnt == 8) {
                hc_down_inj_int8_tc_v3_splitk_kernel<true><<<dim3(R / 16 + (has_inj ? 1 : 0), sk), 256, 0, st>>>(
                    xn, W_down.q8, has_inj ? W_inj : nullptr, tc_partial_buf, H4, R, r_tot, sk, 8,
                    W_down.sc, md, inj_o, sk_done_buf);
                if (sk_done_buf == nullptr) {
                    hc_down_inj_int8_tc_epilogue_kernel<<<(r_tot * 8 + 255) / 256, 256, 0, st>>>(
                        tc_partial_buf, W_down.sc, md, inj_o, R, r_tot, sk, 8);
                }
                if (can_fuse_h64) {
                    if (yrot != nullptr) {
                        hc_up_mix_int8_tc_v3_h64_kernel<true, 8, true><<<H / 64, 512, 0, st>>>(md, W_up.q8, W_up.sc, xn, yo, yrot, H, R, 8);
                        return true;
                    } else {
                        hc_up_mix_int8_tc_v3_h64_kernel<true, 8, false><<<H / 64, 512, 0, st>>>(md, W_up.q8, W_up.sc, xn, yo, nullptr, H, R, 8);
                        return false;
                    }
                }
                hc_up_mix_int8_tc_v3_kernel<true><<<H / 16, 128, 0, st>>>(md, W_up.q8, W_up.sc, xn, yo, H, R, 8);
                return false;
            } else {
                hc_down_inj_int8_tc_v3_splitk_kernel<false><<<dim3(R / 16 + (has_inj ? 1 : 0), sk), 256, 0, st>>>(
                    xn, W_down.q8, has_inj ? W_inj : nullptr, tc_partial_buf, H4, R, r_tot, sk, cnt,
                    W_down.sc, md, inj_o, sk_done_buf);
                if (sk_done_buf == nullptr) {
                    hc_down_inj_int8_tc_epilogue_kernel<<<(r_tot * 8 + 255) / 256, 256, 0, st>>>(
                        tc_partial_buf, W_down.sc, md, inj_o, R, r_tot, sk, cnt);
                }
                if (can_fuse_h64) {
                    if (yrot != nullptr) {
                        hc_up_mix_int8_tc_v3_h64_kernel<false, 8, true><<<H / 64, 512, 0, st>>>(md, W_up.q8, W_up.sc, xn, yo, yrot, H, R, cnt);
                        return true;
                    } else {
                        hc_up_mix_int8_tc_v3_h64_kernel<false, 8, false><<<H / 64, 512, 0, st>>>(md, W_up.q8, W_up.sc, xn, yo, nullptr, H, R, cnt);
                        return false;
                    }
                }
                hc_up_mix_int8_tc_v3_kernel<false><<<H / 16, 128, 0, st>>>(md, W_up.q8, W_up.sc, xn, yo, H, R, cnt);
                return false;
            }
        } else if (cnt == 1) {
            if (can_fuse_h64 && use_i8_down && use_i8_up && (H4 % 16 == 0)) {
                hc_down_inj_int8_stream_t1_kernel<<<n_down, 256, 0, st>>>(xn, W_down.q8, W_down.sc, has_inj ? W_inj : nullptr, md, inj_o, H4, R);
                if (yrot != nullptr) {
                    hc_up_mix_int8_h64_t1_kernel<true><<<H / 64, 512, 0, st>>>(md, W_up.q8, W_up.sc, xn, yo, yrot, H, R);
                    return true;
                } else {
                    hc_up_mix_int8_h64_t1_kernel<false><<<H / 64, 512, 0, st>>>(md, W_up.q8, W_up.sc, xn, yo, nullptr, H, R);
                    return false;
                }
            }
            if (use_i8_down) hc_down_inj_int8_tiled_kernel<1><<<n_down, 256, 0, st>>>(xn, W_down.q8, W_down.sc, W_inj, md, inj_o, H4, R);
            else             hc_down_inj_tiled_kernel<1><<<n_down, 256, 0, st>>>(xn, W_down.bf16, W_inj, md, inj_o, H4, R);
            if (use_i8_up)   hc_up_mix_int8_tiled_kernel<1><<<n_up_cta, 128, 0, st>>>(md, W_up.q8, W_up.sc, xn, yo, H, R);
            else             hc_up_mix_tiled_kernel<1><<<n_up_cta, 128, 0, st>>>(md, W_up.bf16, xn, yo, H, R);
            return false;
        } else if (cnt == 4) {
            if (use_i8_down) hc_down_inj_int8_tiled_kernel<4><<<n_down, 256, 0, st>>>(xn, W_down.q8, W_down.sc, W_inj, md, inj_o, H4, R);
            else             hc_down_inj_tiled_kernel<4><<<n_down, 256, 0, st>>>(xn, W_down.bf16, W_inj, md, inj_o, H4, R);
            if (use_i8_up)   hc_up_mix_int8_tiled_kernel<4><<<n_up_cta, 128, 0, st>>>(md, W_up.q8, W_up.sc, xn, yo, H, R);
            else             hc_up_mix_tiled_kernel<4><<<n_up_cta, 128, 0, st>>>(md, W_up.bf16, xn, yo, H, R);
            return false;
        } else if (cnt == 8) {
            if (use_i8_down) hc_down_inj_int8_tiled_kernel<8><<<n_down, 256, 0, st>>>(xn, W_down.q8, W_down.sc, W_inj, md, inj_o, H4, R);
            else             hc_down_inj_tiled_kernel<8><<<n_down, 256, 0, st>>>(xn, W_down.bf16, W_inj, md, inj_o, H4, R);
            if (use_i8_up)   hc_up_mix_int8_tiled_kernel<8><<<n_up_cta, 128, 0, st>>>(md, W_up.q8, W_up.sc, xn, yo, H, R);
            else             hc_up_mix_tiled_kernel<8><<<n_up_cta, 128, 0, st>>>(md, W_up.bf16, xn, yo, H, R);
            return false;
        }
        return false;
    };

    if (!force_tc_t1 && T >= 32 && use_i8_down && use_i8_up && (H4 % 256 == 0) && (R % 64 == 0) && (H % 64 == 0)) {
        hc_down_inj_int8_tc_prefill_v2_kernel<<<dim3(R / 64 + (has_inj ? 1 : 0), (T + 31) / 32), 256, 0, st>>>(
            X_norm_tmp, W_down.q8, W_down.sc, has_inj ? W_inj : nullptr, M_down_tmp, Inj_out, T, H4, R);
        if (Y_rot_fp16_as_bf16 != nullptr || want_q8) {
            hc_up_mix_int8_tc_prefill_v2_kernel<true><<<dim3(H / 64, (T + 63) / 64), 256, 0, st>>>(
                M_down_tmp, W_up.q8, W_up.sc, X_norm_tmp, Y_out,
                reinterpret_cast<__half*>(Y_rot_fp16_as_bf16), T, H, R,
                Y_q8, Y_sc, tok_done_buf);
            rot_fused = true;
        } else {
            hc_up_mix_int8_tc_prefill_v2_kernel<false><<<dim3(H / 64, (T + 63) / 64), 256, 0, st>>>(
                M_down_tmp, W_up.q8, W_up.sc, X_norm_tmp, Y_out, nullptr, T, H, R);
        }
    } else if (!force_tc_t1 && T >= 32 && use_i8_down && use_i8_up && (H4 % 256 == 0) && (R % 64 == 0) && (R <= 320) && (H % 16 == 0)) {
        hc_down_inj_int8_tc_prefill_kernel<<<dim3(R / 32 + (has_inj ? 1 : 0), (T + 63) / 64), 256, 0, st>>>(
            X_norm_tmp, W_down.q8, W_down.sc, has_inj ? W_inj : nullptr, M_down_tmp, Inj_out, T, H4, R);
        hc_up_mix_int8_tc_prefill_kernel<<<dim3(H / 16, (T + 31) / 32), 128, 0, st>>>(
            M_down_tmp, W_up.q8, W_up.sc, X_norm_tmp, Y_out, T, H, R);
    } else if (T == 1) { rot_fused = dispatch_chunk(0, 1); }
    else if (tc_any && T >= 9 && T <= 16
             && (static_cast<size_t>(T) * 2ULL * static_cast<size_t>(H) >= 8ULL * static_cast<size_t>(has_inj ? (R + 4) : R) * 16ULL)) {
        const int sk = 8;
        const int r_tot = has_inj ? (R + 4) : R;
        __half* yrot = reinterpret_cast<__half*>(Y_rot_fp16_as_bf16);
        if (T == 16) {
            hc_down_inj_int8_tc_v3_splitk_kernel<true, 16><<<dim3(R / 16 + (has_inj ? 1 : 0), sk), 256, 0, st>>>(
                X_norm_tmp, W_down.q8, has_inj ? W_inj : nullptr, tc_partial_buf, H4, R, r_tot, sk, 16,
                W_down.sc, M_down_tmp, Inj_out, sk_done_buf);
            if (sk_done_buf == nullptr) {
                hc_down_inj_int8_tc_epilogue_kernel<16><<<(r_tot * 16 + 255) / 256, 256, 0, st>>>(
                    tc_partial_buf, W_down.sc, M_down_tmp, Inj_out, R, r_tot, sk, 16);
            }
            if (can_fuse_h64) {
                if (yrot != nullptr) {
                    hc_up_mix_int8_tc_v3_h64_kernel<true, 16, true><<<H / 64, 512, 0, st>>>(M_down_tmp, W_up.q8, W_up.sc, X_norm_tmp, Y_out, yrot, H, R, 16);
                    rot_fused = true;
                } else {
                    hc_up_mix_int8_tc_v3_h64_kernel<true, 16, false><<<H / 64, 512, 0, st>>>(M_down_tmp, W_up.q8, W_up.sc, X_norm_tmp, Y_out, nullptr, H, R, 16);
                }
            } else {
                hc_up_mix_int8_tc_v3_kernel<true, 16><<<H / 16, 128, 0, st>>>(M_down_tmp, W_up.q8, W_up.sc, X_norm_tmp, Y_out, H, R, 16);
            }
        } else {
            hc_down_inj_int8_tc_v3_splitk_kernel<false, 16><<<dim3(R / 16 + (has_inj ? 1 : 0), sk), 256, 0, st>>>(
                X_norm_tmp, W_down.q8, has_inj ? W_inj : nullptr, tc_partial_buf, H4, R, r_tot, sk, T,
                W_down.sc, M_down_tmp, Inj_out, sk_done_buf);
            if (sk_done_buf == nullptr) {
                hc_down_inj_int8_tc_epilogue_kernel<16><<<(r_tot * 16 + 255) / 256, 256, 0, st>>>(
                    tc_partial_buf, W_down.sc, M_down_tmp, Inj_out, R, r_tot, sk, T);
            }
            if (can_fuse_h64) {
                if (yrot != nullptr) {
                    hc_up_mix_int8_tc_v3_h64_kernel<false, 16, true><<<H / 64, 512, 0, st>>>(M_down_tmp, W_up.q8, W_up.sc, X_norm_tmp, Y_out, yrot, H, R, T);
                    rot_fused = true;
                } else {
                    hc_up_mix_int8_tc_v3_h64_kernel<false, 16, false><<<H / 64, 512, 0, st>>>(M_down_tmp, W_up.q8, W_up.sc, X_norm_tmp, Y_out, nullptr, H, R, T);
                }
            } else {
                hc_up_mix_int8_tc_v3_kernel<false, 16><<<H / 16, 128, 0, st>>>(M_down_tmp, W_up.q8, W_up.sc, X_norm_tmp, Y_out, H, R, T);
            }
        }
    } else if (tc_any) {
        bool all_f = (Y_rot_fp16_as_bf16 != nullptr);
        for (int off = 0; off < T; off += 8) {
            all_f &= dispatch_chunk(off, (T - off > 8) ? 8 : (T - off));
        }
        rot_fused = all_f;
    } else if (T == 4) { rot_fused = dispatch_chunk(0, 4); }
    else if (T == 8) { rot_fused = dispatch_chunk(0, 8); }
    else {
        bool all_f = (Y_rot_fp16_as_bf16 != nullptr);
        int off = 0;
        while (off < T) {
            int rem = T - off;
            int c = (rem >= 8) ? 8 : ((rem >= 4) ? 4 : 1);
            all_f &= dispatch_chunk(off, c);
            off += c;
        }
        rot_fused = all_f;
    }

    if (Y_rot_fp16_as_bf16 != nullptr && !rot_fused) {
        int total_warps = T * (H >> 6);
        h64_rotate_to_fp16_kernel<<<(total_warps + 7) / 8, 256, 0, st>>>(
            Y_out, reinterpret_cast<__half*>(Y_rot_fp16_as_bf16), T, H);
    }
}

// ============================================================================
// 2) Exact `shared_expert_gate` Fused Join (`Qwen4MoeTextSparseMoeBlock` line 743)
//    dst[t, i] += sigmoid(dot(X_in[t], W_sh_gate)) * src_sh[t, i]
//    ZERO extra kernel launches vs plain bf16_add_inplace_kernel!
// ============================================================================
__global__ void bf16_gated_shared_add_kernel(
    __nv_bfloat16* __restrict__ dst,           // [T, H] MoE output (updated in-place!)
    const __nv_bfloat16* __restrict__ src_sh,  // [T, H] Shared expert output
    const __nv_bfloat16* __restrict__ X_in,    // [T, H] MLP input
    const __nv_bfloat16* __restrict__ W_gate,  // [H]    shared_expert_gate.weight (nullptr -> gate=1.0)
    int T, int H
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;

    __shared__ float sh_g;
    if (W_gate == nullptr) {
        if (tid == 0) sh_g = 1.0f;
    } else {
        float dot = 0.0f;
        const __nv_bfloat16* xr = X_in + static_cast<size_t>(t) * H;
        for (int i = tid; i < H; i += blockDim.x) dot = fmaf(__bfloat162float(xr[i]), __bfloat162float(W_gate[i]), dot);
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

    const float g = sh_g;
    __nv_bfloat16* dr = dst + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sr = src_sh + static_cast<size_t>(t) * H;
    for (int i = tid; i < H; i += blockDim.x) {
        dr[i] = __float2bfloat16(__bfloat162float(dr[i]) + g * __bfloat162float(sr[i]));
    }
}

// ============================================================================
// 3) Exact `Qwen4MoeTextQSAIndexer` (Lines 1295-1363)
//    - Projects Q[T, H_idx, D_idx] + K_raw[T, D_idx]
//    - Q: RMSNorm + IMRoPE(n_rot=64) -> Q_rot[T, H_idx, D_idx]
//    - K: accumulates into 4-token compression groups (mean -> RMSNorm -> IMRoPE(group_start_pos) -> INT8 + FP16 scale!)
//    - Scores ALL compressed groups via Kernel #2 (`qsa_rows_int8.cuh`) -> Top-B blocks -> `sparse_blocks[T, B]`!
// ============================================================================
// Tiled-NT uint4-vectorized QSA Indexer QK projection: reads W_qk ONCE for ALL NT tokens (8x less HBM at T=8!)
template <int NT>
__global__ void qsa_indexer_qk_proj_tiled_kernel(
    const __nv_bfloat16* __restrict__ X,     // [NT, H]
    const __nv_bfloat16* __restrict__ W_qk,  // [N_out, H]
    __nv_bfloat16* __restrict__ QK_out,      // [NT, N_out]
    int N_out, int H
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N_out) return;

    const __nv_bfloat16* wr = W_qk + static_cast<size_t>(row) * H;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int i = lane * 8; i < H; i += 256) {
        const uint4 wraw = *reinterpret_cast<const uint4*>(wr + i);
        const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        float2 w0 = __bfloat1622float2(wv[0]), w1 = __bfloat1622float2(wv[1]);
        float2 w2 = __bfloat1622float2(wv[2]), w3 = __bfloat1622float2(wv[3]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * H + i);
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            float2 x0 = __bfloat1622float2(xv[0]), x1 = __bfloat1622float2(xv[1]);
            float2 x2 = __bfloat1622float2(xv[2]), x3 = __bfloat1622float2(xv[3]);
            acc[t] = fmaf(x0.x, w0.x, acc[t]); acc[t] = fmaf(x0.y, w0.y, acc[t]);
            acc[t] = fmaf(x1.x, w1.x, acc[t]); acc[t] = fmaf(x1.y, w1.y, acc[t]);
            acc[t] = fmaf(x2.x, w2.x, acc[t]); acc[t] = fmaf(x2.y, w2.y, acc[t]);
            acc[t] = fmaf(x3.x, w3.x, acc[t]); acc[t] = fmaf(x3.y, w3.y, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) QK_out[static_cast<size_t>(t) * N_out + row] = __float2bfloat16(v);
    }
}

// Wide-T BF16 Tensor-Core QSA Indexer QK Projection (BM=64 tokens x BN=32 rows x BK=64)
// Eliminates 1,280 eager WDDM launches at T=1024 AND reads W_qk ONCE per 64 tokens!
__global__ void qsa_indexer_qk_proj_tc_prefill_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H]
    const __nv_bfloat16* __restrict__ W_qk,  // [N_out, H]
    __nv_bfloat16* __restrict__ QK_out,      // [T, N_out]
    int T, int N_out, int H
) {
    const int r_base   = blockIdx.x * 32;
    const int tok_base = blockIdx.y * 64;
    if (r_base >= N_out || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 R-warps x 4 T-warps)
    const int warp = tid >> 5;
    const int wr_w = warp >> 2;
    const int wt   = warp & 3;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ __nv_bfloat16 sh_w[32][64]; // 4 KB
    __shared__ __nv_bfloat16 sh_x[64][64]; // 8 KB

    float d0[4] = {0, 0, 0, 0};
    float d1[4] = {0, 0, 0, 0};
    const int w_r = tid >> 3;
    const int w_c = (tid & 7) * 8;

    for (int k0 = 0; k0 < H; k0 += 64) {
        *reinterpret_cast<uint4*>(&sh_w[w_r][w_c]) =
            *reinterpret_cast<const uint4*>(W_qk + static_cast<size_t>(r_base + w_r) * H + k0 + w_c);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tr = w_r + p * 32;
            const int tg = tok_base + tr;
            if (tg < T) {
                *reinterpret_cast<uint4*>(&sh_x[tr][w_c]) =
                    *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tg) * H + k0 + w_c);
            } else {
                *reinterpret_cast<uint4*>(&sh_x[tr][w_c]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const int wr0 = wr_w * 16 + g, wr1 = wr0 + 8;
        const int xt0 = wt * 16 + g,   xt1 = xt0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_w[wr0][ks + t * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_w[wr1][ks + t * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_w[wr0][ks + 8 + t * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_w[wr1][ks + 8 + t * 2]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[xt0][ks + t * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[xt0][ks + 8 + t * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
            uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sh_x[xt1][ks + t * 2]);
            uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sh_x[xt1][ks + 8 + t * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3)
            );
        }
        __syncthreads();
    }

    const int r0 = r_base + wr_w * 16 + g, r1 = r0 + 8;
    const int tb0 = tok_base + wt * 16 + t * 2;
    const int tb1 = tb0 + 8;
    if (tb0 + 0 < T) {
        QK_out[static_cast<size_t>(tb0 + 0) * N_out + r0] = __float2bfloat16(d0[0]);
        QK_out[static_cast<size_t>(tb0 + 0) * N_out + r1] = __float2bfloat16(d0[2]);
    }
    if (tb0 + 1 < T) {
        QK_out[static_cast<size_t>(tb0 + 1) * N_out + r0] = __float2bfloat16(d0[1]);
        QK_out[static_cast<size_t>(tb0 + 1) * N_out + r1] = __float2bfloat16(d0[3]);
    }
    if (tb1 + 0 < T) {
        QK_out[static_cast<size_t>(tb1 + 0) * N_out + r0] = __float2bfloat16(d1[0]);
        QK_out[static_cast<size_t>(tb1 + 0) * N_out + r1] = __float2bfloat16(d1[2]);
    }
    if (tb1 + 1 < T) {
        QK_out[static_cast<size_t>(tb1 + 1) * N_out + r0] = __float2bfloat16(d1[1]);
        QK_out[static_cast<size_t>(tb1 + 1) * N_out + r1] = __float2bfloat16(d1[3]);
    }
}

// Wide-T BF16 Tensor-Core v2 QSA Indexer QK Projection (BM=128 tokens x BN=64 rows x BK=64)
// 2-stage cp.async.cg + ldmatrix + XOR-swizzled 0-bank-conflict SMEM + coalesced bf16x2 stores (~3.5x faster!)
__global__ void __launch_bounds__(256, 2) qsa_indexer_qk_proj_tc_v2_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H]
    const __nv_bfloat16* __restrict__ W_qk,  // [N_out, H]
    __nv_bfloat16* __restrict__ QK_out,      // [T, N_out]
    int T, int N_out, int H
) {
    const int r_base   = blockIdx.x * 64;
    const int tok_base = blockIdx.y * 128;
    if (r_base >= N_out || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (4 M-warps x 2 N-warps)
    const int warp = tid >> 5;
    const int wm   = warp >> 1;   // 0..3 -> 32 tokens (2 M=16 tiles)
    const int wn   = warp & 1;    // 0..1 -> 32 rows   (4 N=8 tiles)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    // 49.15 KB -> 2 CTAs/SM (16 warps/SM) on sm_120a!
    __shared__ alignas(16) __nv_bfloat16 sh_X[2][128][64]; // 32 KB
    __shared__ alignas(16) __nv_bfloat16 sh_W[2][64][64];  // 16 KB

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int ld_r0 = tid >> 3; // 0..31
    const int ld_c8 = tid & 7;  // 0..7 (8 BF16 = 16B each)
    const int n_k   = H >> 6;

    auto issue_k = [&](int stg, int ki) {
        const int k0 = ki * 64;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = p * 32 + ld_r0;
            const int tg = tok_base + r;
            const int c8_sw = ld_c8 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_X[stg][r][c8_sw * 8]));
            const int sb = (tg < T) ? 16 : 0;
            const int tg_s = (tg < T) ? tg : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst), "l"(X + static_cast<size_t>(tg_s) * H + k0 + ld_c8 * 8), "r"(sb));
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 32 + ld_r0;
            const int rg = r_base + r;
            const int c8_sw = ld_c8 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_W[stg][r][c8_sw * 8]));
            const int sb = (rg < N_out) ? 16 : 0;
            const int rg_s = (rg < N_out) ? rg : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst), "l"(W_qk + static_cast<size_t>(rg_s) * H + k0 + ld_c8 * 8), "r"(sb));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (n_k > 0) issue_k(0, 0);

    const int lane16 = lane & 15;
    const int lane8  = lane & 7;
    const int a_koff = lane >> 4;        // 0 or 1
    const int b_koff = (lane >> 3) & 1;  // 0 or 1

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

    // Coalesced bf16x2 stores along N_out!
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int t0 = tok_base + wm * 32 + mi * 16 + g;
        const int t1 = t0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int r0 = r_base + wn * 32 + ni * 8 + tl * 2;
            if (r0 + 1 < N_out) {
                if (t0 < T) {
                    *reinterpret_cast<__nv_bfloat162*>(QK_out + static_cast<size_t>(t0) * N_out + r0) =
                        __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (t1 < T) {
                    *reinterpret_cast<__nv_bfloat162*>(QK_out + static_cast<size_t>(t1) * N_out + r0) =
                        __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

inline void launch_qsa_indexer_qk_proj_tiled(
    const __nv_bfloat16* X, const __nv_bfloat16* W_qk, __nv_bfloat16* QK_out,
    int T, int N_out, int H, cudaStream_t st = nullptr, bool canonical = false
) {
    if (!canonical && T >= 64 && (N_out % 64 == 0) && (H % 64 == 0)) {
        qsa_indexer_qk_proj_tc_v2_kernel<<<dim3(N_out / 64, (T + 127) / 128), 256, 0, st>>>(X, W_qk, QK_out, T, N_out, H);
        return;
    }
    if (!canonical && T >= 16 && (N_out % 32 == 0) && (H % 64 == 0)) {
        qsa_indexer_qk_proj_tc_prefill_kernel<<<dim3(N_out / 32, (T + 63) / 64), 256, 0, st>>>(X, W_qk, QK_out, T, N_out, H);
        return;
    }
    const int blocks = (N_out + 3) / 4;
    auto run_c = [&](int off, int c) {
        const __nv_bfloat16* xp = X + static_cast<size_t>(off) * H;
        __nv_bfloat16* qp = QK_out + static_cast<size_t>(off) * N_out;
        if (c == 1) qsa_indexer_qk_proj_tiled_kernel<1><<<blocks, 128, 0, st>>>(xp, W_qk, qp, N_out, H);
        else if (c == 4) qsa_indexer_qk_proj_tiled_kernel<4><<<blocks, 128, 0, st>>>(xp, W_qk, qp, N_out, H);
        else if (c == 8) qsa_indexer_qk_proj_tiled_kernel<8><<<blocks, 128, 0, st>>>(xp, W_qk, qp, N_out, H);
    };
    if (T == 1) run_c(0, 1);
    else if (T == 4) run_c(0, 4);
    else if (T == 8) run_c(0, 8);
    else {
        int off = 0;
        while (off < T) {
            int rem = T - off;
            int c = (rem >= 8) ? 8 : ((rem >= 4) ? 4 : 1);
            run_c(off, c);
            off += c;
        }
    }
}

__global__ void qsa_indexer_qk_proj_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H]
    const __nv_bfloat16* __restrict__ W_qk,  // [(H_idx + 1) * D_idx, H]
    __nv_bfloat16* __restrict__ QK_out,      // [T, (H_idx + 1) * D_idx]
    int T, int N_out, int H
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int t    = blockIdx.y;
    if (row >= N_out || t >= T) return;

    const __nv_bfloat16* xr = X + static_cast<size_t>(t) * H;
    const __nv_bfloat16* wr = W_qk + static_cast<size_t>(row) * H;
    float acc = 0.0f;
    for (int i = lane * 2; i < H; i += 64) {
        float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + i));
        float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wr + i));
        acc = fmaf(xf.x, wf.x, acc);
        acc = fmaf(xf.y, wf.y, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) QK_out[static_cast<size_t>(t) * N_out + row] = __float2bfloat16(acc);
}

// Apply RMSNorm + partial IMRoPE(64) to Indexer Q[T, H_idx, D_idx] -> packed int8x4 Q_i8x4 + FP32 Q_sc (ready for qsa_rows_int8!)
// AND store raw pre-norm K into K_ring_raw[pos, D_idx] for exact 4-token group compression!
template <int D_IDX = 128, int N_ROT = 64>
__global__ void qsa_indexer_norm_rope_compress_kernel(
    const __nv_bfloat16* __restrict__ QK_raw, // [T, (H_idx + 1) * D_idx]
    const float* __restrict__ q_norm_w,       // [D_idx] (folded 1.0 + w)
    const int32_t* __restrict__ pos_ids,      // [T]
    int32_t* __restrict__ Q_i8x4,             // [T, H_idx, D_idx/4] packed int8x4
    float* __restrict__ Q_sc,                 // [T, H_idx] FP32 scales
    float* __restrict__ K_ring_raw,           // [max_tokens, D_idx] raw pre-norm K
    int T, int H_idx,
    float rope_theta = 1000000.0f, float eps = 1e-6f, int raw_ring_mask = 0x7fffffff
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..H_idx-1 = Q heads, H_idx = K store
    const int d = threadIdx.x; // 0..D_IDX-1
    if (t >= T || d >= D_IDX) return;
    const int stride = (H_idx + 1) * D_IDX;
    const int pos = pos_ids[t];

    __shared__ float sh_v[D_IDX];
    __shared__ float sh_r[4];

    if (h < H_idx) {
        float x = __bfloat162float(QK_raw[static_cast<size_t>(t) * stride + h * D_IDX + d]);
        float ss = x * x;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if ((d & 31) == 0) sh_r[d >> 5] = ss;
        __syncthreads();
        if (d < 32) {
            float v = (d < 4) ? sh_r[d] : 0.0f;
            for (int o = 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (d == 0) sh_r[0] = rsqrtf(v / static_cast<float>(D_IDX) + eps);
        }
        __syncthreads();
        sh_v[d] = x * sh_r[0] * q_norm_w[d];
        __syncthreads();

        float out_v = sh_v[d];
        if (d < N_ROT) {
            const int half = N_ROT >> 1;
            const int pi = (d < half) ? d : (d - half);
            float ang = static_cast<float>(pos) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
            float s, c;
            __sincosf(ang, &s, &c);
            float x0 = sh_v[pi], x1 = sh_v[pi + half];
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
        const float sc = sh_r[0];
        const float inv_sc = 1.0f / sc;
        if (d == 0) Q_sc[static_cast<size_t>(t) * H_idx + h] = sc;
        if (d < (D_IDX >> 2)) {
            int32_t packed = 0;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_sc, -127.0f), 127.0f));
                packed |= (q & 0xFF) << (c * 8);
            }
            Q_i8x4[(static_cast<size_t>(t) * H_idx + h) * (D_IDX >> 2) + d] = packed;
        }
    } else {
        float kv = __bfloat162float(QK_raw[static_cast<size_t>(t) * stride + H_idx * D_IDX + d]);
        K_ring_raw[static_cast<size_t>(pos & raw_ring_mask) * D_IDX + d] = kv;
    }
}

// Re-compress all touched 4-token blocks from GPU `pos_ids[0..T-1]` into packed int8x4 + FP32 scale (100% CUDA-Graph safe!)
template <int D_IDX = 128, int N_ROT = 64>
__global__ void qsa_indexer_pack_blocks_kernel(
    const float* __restrict__ K_ring_raw, // [max_tokens, D_idx]
    const float* __restrict__ k_norm_w,   // [D_idx]
    const int32_t* __restrict__ pos_ids,  // [T]
    int32_t* __restrict__ K_blk_i8x4,     // [max_blocks, D_idx/4]
    float* __restrict__ K_blk_sc,         // [max_blocks]
    int T,
    float rope_theta = 1000000.0f, float eps = 1e-6f, int raw_ring_mask = 0x7fffffff
) {
    const int pos_start = pos_ids[0];
    const int pos_end   = pos_ids[T - 1];
    const int blk_beg   = pos_start >> 2;
    const int blk_end   = pos_end >> 2;
    const int blk       = blk_beg + blockIdx.x;
    const int d         = threadIdx.x;
    if (blk > blk_end || d >= D_IDX) return;

    const int p0 = blk * 4;
    const int cnt = min(4, pos_end - p0 + 1);
    if (cnt <= 0) return;

    float mean_v = 0.0f;
    for (int i = 0; i < cnt; ++i) mean_v += K_ring_raw[static_cast<size_t>((p0 + i) & raw_ring_mask) * D_IDX + d];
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
        float ang = static_cast<float>(p0) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = sh_v[pi], x1 = sh_v[pi + half];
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
    const float sc = sh_r[0];
    const float inv_sc = 1.0f / sc;
    if (d == 0) K_blk_sc[blk] = sc;
    if (d < (D_IDX >> 2)) {
        int32_t packed = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_sc, -127.0f), 127.0f));
            packed |= (q & 0xFF) << (c * 8);
        }
        K_blk_i8x4[static_cast<size_t>(blk) * (D_IDX >> 2) + d] = packed;
    }
}

// Repack a SINGLE boundary 4-token block `blk = pos_end >> 2` after partial speculative rejection!
// Guarantees 100% bit-exact K_blk_i8x4 / K_blk_sc even for PrefixSnapshot immediately after partial rejection.
template <int D_IDX = 128, int N_ROT = 64>
__global__ void qsa_indexer_repack_single_block_kernel(
    const float* __restrict__ K_ring_raw, // [max_tokens, D_idx]
    const float* __restrict__ k_norm_w,   // [D_idx]
    int32_t* __restrict__ K_blk_i8x4,     // [max_blocks, D_idx/4]
    float* __restrict__ K_blk_sc,         // [max_blocks]
    int pos_end,
    float rope_theta = 1000000.0f, float eps = 1e-6f, int raw_ring_mask = 0x7fffffff
) {
    const int d = threadIdx.x;
    if (pos_end < 0 || d >= D_IDX) return;
    const int blk = pos_end >> 2;
    const int p0  = blk * 4;
    const int cnt = min(4, pos_end - p0 + 1);
    if (cnt <= 0) return;

    float mean_v = 0.0f;
    for (int i = 0; i < cnt; ++i) mean_v += K_ring_raw[static_cast<size_t>((p0 + i) & raw_ring_mask) * D_IDX + d];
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
        float ang = static_cast<float>(p0) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = sh_v[pi], x1 = sh_v[pi + half];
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
    const float sc = sh_r[0];
    const float inv_sc = 1.0f / sc;
    if (d == 0) K_blk_sc[blk] = sc;
    if (d < (D_IDX >> 2)) {
        int32_t packed = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_sc, -127.0f), 127.0f));
            packed |= (q & 0xFF) << (c * 8);
        }
        K_blk_i8x4[static_cast<size_t>(blk) * (D_IDX >> 2) + d] = packed;
    }
}

// Wave R1: Per-QSA-slot descriptor table (populated once in arena at load_optc -> ZERO per-round H2D!)
struct QsaIdxRepackSlotDesc {
    const float* k_raw;   // [max_tokens, D_idx]
    const float* k_norm;  // [D_idx]
    int32_t*     k_i8x4;  // [max_blocks, D_idx/4]
    float*       k_sc;    // [max_blocks]
};

// Wave R1: Batched single-block QSA indexer repack across ALL active QSA layers in ONE launch (`<<<n_slots, 128>>>`).
// Replaces 10x 1-CTA launches in `commit_spec_state_prefix`/`commit_spec_state_branch` with 0-bit-diff parity!
template <int D_IDX = 128, int N_ROT = 64>
__global__ void qsa_indexer_repack_single_block_batched_kernel(
    const QsaIdxRepackSlotDesc* __restrict__ descs, // [n_slots]
    int n_slots,
    int pos_end,
    float rope_theta = 1000000.0f, float eps = 1e-6f, int raw_ring_mask = 0x7fffffff
) {
    const int qi = blockIdx.x;
    const int d  = threadIdx.x;
    if (qi >= n_slots || pos_end < 0 || d >= D_IDX) return;
    const QsaIdxRepackSlotDesc desc = descs[qi];
    if (desc.k_raw == nullptr || desc.k_norm == nullptr ||
        desc.k_i8x4 == nullptr || desc.k_sc == nullptr) return;
    const float* __restrict__ K_ring_raw = desc.k_raw;
    const float* __restrict__ k_norm_w   = desc.k_norm;
    int32_t* __restrict__ K_blk_i8x4     = desc.k_i8x4;
    float* __restrict__ K_blk_sc         = desc.k_sc;

    const int blk = pos_end >> 2;
    const int p0  = blk * 4;
    const int cnt = min(4, pos_end - p0 + 1);
    if (cnt <= 0) return;

    float mean_v = 0.0f;
    for (int i = 0; i < cnt; ++i) mean_v += K_ring_raw[static_cast<size_t>((p0 + i) & raw_ring_mask) * D_IDX + d];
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
        float ang = static_cast<float>(p0) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = sh_v[pi], x1 = sh_v[pi + half];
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
    const float sc = sh_r[0];
    const float inv_sc = 1.0f / sc;
    if (d == 0) K_blk_sc[blk] = sc;
    if (d < (D_IDX >> 2)) {
        int32_t packed = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_sc, -127.0f), 127.0f));
            packed |= (q & 0xFF) << (c * 8);
        }
        K_blk_i8x4[static_cast<size_t>(blk) * (D_IDX >> 2) + d] = packed;
    }
}

// Wave R1: Zero-aliasing Compute-Engine DMTP 5-tap compaction (`dTapBuf[tp, src_row, :] -> dTapBuf[tp, 0, :]`).
// Replaces 5x `cudaMemcpyAsync(..., D2D)` (eliminating 58-90 us/round WDDM Compute<->DMA fence!).
// Each thread owns one disjoint column `col` across ALL 5 taps, loads all 5 `uint4`s into registers FIRST,
// and ONLY THEN stores `dst[0..4]` -> mathematically 100% aliasing-free for ANY `src_stride_T >= 1`, `src_row >= 0`!
// Requires `dTapBuf` 16B-aligned and `H % 8 == 0` (for H=2048: 1 CTA x 256 threads!).
__global__ void compact_dmtp_taps_bf16_kernel(
    __nv_bfloat16* dTapBuf,
    int src_stride_T,
    int src_row,
    int H
) {
    const int H_v = H >> 3;
    const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (col >= H_v) return;
    uint4* buf = reinterpret_cast<uint4*>(dTapBuf);
    const size_t stride_v = static_cast<size_t>(src_stride_T) * static_cast<size_t>(H_v);
    const size_t row_off  = static_cast<size_t>(src_row) * static_cast<size_t>(H_v) + static_cast<size_t>(col);

    const uint4 v0 = buf[static_cast<size_t>(0) * stride_v + row_off];
    const uint4 v1 = buf[static_cast<size_t>(1) * stride_v + row_off];
    const uint4 v2 = buf[static_cast<size_t>(2) * stride_v + row_off];
    const uint4 v3 = buf[static_cast<size_t>(3) * stride_v + row_off];
    const uint4 v4 = buf[static_cast<size_t>(4) * stride_v + row_off];

    const size_t h_v = static_cast<size_t>(H_v);
    buf[static_cast<size_t>(0) * h_v + static_cast<size_t>(col)] = v0;
    buf[static_cast<size_t>(1) * h_v + static_cast<size_t>(col)] = v1;
    buf[static_cast<size_t>(2) * h_v + static_cast<size_t>(col)] = v2;
    buf[static_cast<size_t>(3) * h_v + static_cast<size_t>(col)] = v3;
    buf[static_cast<size_t>(4) * h_v + static_cast<size_t>(col)] = v4;
}

// Scalar fallback for arbitrary H (not divisible by 8) or unaligned base pointer; same zero-aliasing register-buffered invariant.
__global__ void compact_dmtp_taps_bf16_scalar_kernel(
    __nv_bfloat16* dTapBuf,
    int src_stride_T,
    int src_row,
    int H
) {
    const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (col >= H) return;
    const size_t h = static_cast<size_t>(H);
    const size_t stride = static_cast<size_t>(src_stride_T) * h;
    const size_t row_off = static_cast<size_t>(src_row) * h + static_cast<size_t>(col);

    const __nv_bfloat16 v0 = dTapBuf[static_cast<size_t>(0) * stride + row_off];
    const __nv_bfloat16 v1 = dTapBuf[static_cast<size_t>(1) * stride + row_off];
    const __nv_bfloat16 v2 = dTapBuf[static_cast<size_t>(2) * stride + row_off];
    const __nv_bfloat16 v3 = dTapBuf[static_cast<size_t>(3) * stride + row_off];
    const __nv_bfloat16 v4 = dTapBuf[static_cast<size_t>(4) * stride + row_off];

    dTapBuf[static_cast<size_t>(0) * h + static_cast<size_t>(col)] = v0;
    dTapBuf[static_cast<size_t>(1) * h + static_cast<size_t>(col)] = v1;
    dTapBuf[static_cast<size_t>(2) * h + static_cast<size_t>(col)] = v2;
    dTapBuf[static_cast<size_t>(3) * h + static_cast<size_t>(col)] = v3;
    dTapBuf[static_cast<size_t>(4) * h + static_cast<size_t>(col)] = v4;
}

inline void launch_compact_dmtp_taps_bf16(
    __nv_bfloat16* dTapBuf,
    int src_stride_T,
    int src_row,
    int H,
    cudaStream_t stream
) {
    if (dTapBuf == nullptr || H <= 0 || src_stride_T <= 1) return;
    if ((reinterpret_cast<uintptr_t>(dTapBuf) & 15u) == 0 && (H & 7) == 0) {
        const int n_vec = H >> 3;
        const int blocks = (n_vec + 255) / 256;
        compact_dmtp_taps_bf16_kernel<<<blocks, 256, 0, stream>>>(dTapBuf, src_stride_T, src_row, H);
    } else {
        const int blocks = (H + 255) / 256;
        compact_dmtp_taps_bf16_scalar_kernel<<<blocks, 256, 0, stream>>>(dTapBuf, src_stride_T, src_row, H);
    }
}

// Causal Open-Block Score Fix for multi-token batches (T > 1, e.g., speculative verify or prefill):
// Every block b < (pos >> 2) already has all 4 tokens < pos (100% causal in K_blk_i8x4).
// ONLY each query row's OWN block `blk = pos >> 2` can contain future tokens [pos+1 .. 4*blk+3] when packed by batch!
// Recomputes `S[t, blk]` from the exact causal prefix `K_ring_raw[4*blk .. pos]` with its own RMSNorm + IMRoPE + amax scale!
// Zero extra arena VRAM, <2 us on T=8, eliminates ALL suffix leakage in both internal and final touched blocks!
template <int D_IDX = 128, int N_ROT = 64>
__global__ void qsa_indexer_fix_self_block_score_kernel(
    const float* __restrict__ K_ring_raw,  // [max_tokens, D_idx]
    const float* __restrict__ k_norm_w,    // [D_idx]
    const int32_t* __restrict__ pos_ids,   // [T]
    const int32_t* __restrict__ Q_i8x4,    // [T, H_idx, D_idx/4]
    const float* __restrict__ Q_sc,        // [T, H_idx]
    float* __restrict__ scores,            // [T, n_blocks] (overwrites scores[t, pos>>2]!)
    int T, int H_idx, int n_blocks,
    float rope_theta = 1000000.0f, float eps = 1e-6f, int raw_ring_mask = 0x7fffffff
) {
    const int t = blockIdx.x;
    const int d = threadIdx.x; // 0..D_IDX-1
    if (t >= T || d >= D_IDX) return;

    const int pos = pos_ids[t];
    const int blk = pos >> 2;
    if (blk >= n_blocks) return;
    const int p0  = blk * 4;
    const int cnt = (pos & 3) + 1; // 1..4 causal prefix length inside blk!

    float mean_v = 0.0f;
    for (int i = 0; i < cnt; ++i) mean_v += K_ring_raw[static_cast<size_t>((p0 + i) & raw_ring_mask) * D_IDX + d];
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
        float ang = static_cast<float>(p0) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = sh_v[pi], x1 = sh_v[pi + half];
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

    // Warp 0 (32 lanes x 4 bytes = 128 dims) packs causal kv and scores all H_idx heads via __dp4a!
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
            int32_t qv = Q_i8x4[(static_cast<size_t>(t) * H_idx + h) * 32 + d];
            int dot = __dp4a(qv, kv, 0);
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            if (d == 0) {
                total += fmaxf(static_cast<float>(dot) * Q_sc[static_cast<size_t>(t) * H_idx + h] * ks, 0.0f);
            }
        }
        if (d == 0) scores[static_cast<size_t>(t) * n_blocks + blk] = total;
    }
}

__device__ __forceinline__ uint32_t qsa_float_to_sortable_u32(float v) {
    if (v == 0.0f) v = 0.0f; // canonicalize -0.0f -> +0.0f
    uint32_t b = __float_as_uint(v);
    uint32_t mask = (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
}

// GPU Top-B causal block selector: O(N) 3-Pass Exact 11/11/10-Bit Radix Select (optional Bitonic score sort)!
// 100% EXACT top-B set (strictly deterministic ascending block_id tie-break), ZERO dynamic SMEM (scales to 1M+ ctx).
// Default SORT_BY_SCORE=false skips the 45-barrier bitonic sort (improving KV page locality & cutting 16K topk ~4x!).
template <bool SORT_BY_SCORE = false>
__global__ void qsa_indexer_topk_blocks_kernel(
    const float* __restrict__ scores,    // [T, n_blocks]
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t* __restrict__ sparse_blocks, // [T, B_budget]
    int T, int n_blocks, int B_budget
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    const int max_blk = min(n_blocks, (pos_ids[t] >> 2) + 1);
    const float* srow = scores + static_cast<size_t>(t) * n_blocks;
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;

    // Fast path when causal blocks <= B_budget: take all [0..max_blk-1]
    if (max_blk <= B_budget) {
        for (int i = tid; i < B_budget; i += blockDim.x) out[i] = (i < max_blk) ? i : max_blk;
        return;
    }

    __shared__ uint32_t sh_hist[2048];
    __shared__ uint32_t sh_win_k[512];
    __shared__ int32_t  sh_win_id[512];
    __shared__ uint32_t sh_prefix;
    __shared__ int32_t  sh_rem_k;
    __shared__ int32_t  sh_tie_quota;
    __shared__ int32_t  sh_gt_cnt;
    __shared__ int32_t  sh_eq_cnt;
    __shared__ int32_t  sh_warp_gt[8];
    __shared__ int32_t  sh_warp_eq[8];
    __shared__ int32_t  sh_w_sum[8];
    __shared__ uint32_t sh_d;
    __shared__ int32_t  sh_above;

    auto find_bucket_desc = [&](int n_buckets, int need) {
        const int per_w = n_buckets >> 3;
        const int rw = 7 - warp;
        int beg = rw * per_w;
        int s = 0;
        for (int i = lane; i < per_w; i += 32) s += static_cast<int>(sh_hist[beg + i]);
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh_w_sum[warp] = s;
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            int target_w = 7;
            for (int w = 0; w < 8; ++w) {
                if (acc + sh_w_sum[w] >= need) { target_w = w; break; }
                acc += sh_w_sum[w];
            }
            int hi_beg = (7 - target_w) * per_w + per_w - 1;
            int hi_end = (7 - target_w) * per_w;
            uint32_t chosen = static_cast<uint32_t>(hi_end);
            for (int b = hi_beg; b >= hi_end; --b) {
                int c = static_cast<int>(sh_hist[b]);
                if (acc + c >= need) { chosen = static_cast<uint32_t>(b); break; }
                acc += c;
            }
            sh_d = chosen;
            sh_above = acc;
        }
        __syncthreads();
    };

    // Pass 1: top 11 bits [31:21]
    for (int i = tid; i < 2048; i += 256) sh_hist[i] = 0u;
    __syncthreads();
    for (int b = tid; b < max_blk; b += 256) {
        uint32_t k = qsa_float_to_sortable_u32(srow[b]);
        atomicAdd(&sh_hist[k >> 21], 1u);
    }
    __syncthreads();
    find_bucket_desc(2048, B_budget);
    if (tid == 0) { sh_prefix = sh_d << 21; sh_rem_k = B_budget - sh_above; }
    __syncthreads();
    const uint32_t d1 = sh_prefix >> 21;

    // Pass 2: mid 11 bits [20:10]
    for (int i = tid; i < 2048; i += 256) sh_hist[i] = 0u;
    __syncthreads();
    for (int b = tid; b < max_blk; b += 256) {
        uint32_t k = qsa_float_to_sortable_u32(srow[b]);
        if ((k >> 21) == d1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u);
    }
    __syncthreads();
    find_bucket_desc(2048, sh_rem_k);
    if (tid == 0) { sh_prefix |= (sh_d << 10); sh_rem_k -= sh_above; }
    __syncthreads();
    const uint32_t p2 = sh_prefix >> 10;

    // Pass 3: low 10 bits [9:0] -> resolves exact 32-bit threshold key & exact tie quota!
    for (int i = tid; i < 1024; i += 256) sh_hist[i] = 0u;
    __syncthreads();
    for (int b = tid; b < max_blk; b += 256) {
        uint32_t k = qsa_float_to_sortable_u32(srow[b]);
        if ((k >> 10) == p2) atomicAdd(&sh_hist[k & 0x3FFu], 1u);
    }
    __syncthreads();
    find_bucket_desc(1024, sh_rem_k);
    if (tid == 0) {
        sh_prefix   |= sh_d;
        sh_tie_quota = sh_rem_k - sh_above;
        sh_gt_cnt    = 0;
        sh_eq_cnt    = 0;
    }
    __syncthreads();

    const uint32_t thresh   = sh_prefix;
    const int32_t  tie_q    = sh_tie_quota;
    const int32_t  gt_total = B_budget - tie_q;

    // Pass 4: Exact deterministic compaction in strictly ascending block_id order!
    for (int base = 0; base < max_blk; base += 256) {
        const int b = base + tid;
        uint32_t k = 0u;
        bool is_gt = false, is_eq = false;
        if (b < max_blk) {
            k = qsa_float_to_sortable_u32(srow[b]);
            is_gt = (k > thresh);
            is_eq = (k == thresh);
        }
        unsigned m_gt = __ballot_sync(0xffffffffu, is_gt);
        unsigned m_eq = __ballot_sync(0xffffffffu, is_eq);
        int l_gt = __popc(m_gt & ((1u << lane) - 1u));
        int l_eq = __popc(m_eq & ((1u << lane) - 1u));
        if (lane == 31) {
            sh_warp_gt[warp] = l_gt + (is_gt ? 1 : 0);
            sh_warp_eq[warp] = l_eq + (is_eq ? 1 : 0);
        }
        __syncthreads();
        if (tid == 0) {
            int g_off = sh_gt_cnt, e_off = sh_eq_cnt;
            for (int w = 0; w < 8; ++w) {
                int cg = sh_warp_gt[w]; sh_warp_gt[w] = g_off; g_off += cg;
                int ce = sh_warp_eq[w]; sh_warp_eq[w] = e_off; e_off += ce;
            }
            sh_gt_cnt = g_off;
            sh_eq_cnt = e_off;
        }
        __syncthreads();
        if (is_gt) {
            int dst = sh_warp_gt[warp] + l_gt;
            if (dst < gt_total) { sh_win_k[dst] = k; sh_win_id[dst] = b; }
        } else if (is_eq) {
            int eq_rank = sh_warp_eq[warp] + l_eq;
            if (eq_rank < tie_q) {
                int dst = gt_total + eq_rank;
                sh_win_k[dst] = k; sh_win_id[dst] = b;
            }
        }
        __syncthreads();
    }

    // Optional Pass 5: Exact Bitonic Sort of B_budget (<= 512) winners by (key DESC, block_id ASC)
    if constexpr (SORT_BY_SCORE) {
        int B_pow2 = 1;
        while (B_pow2 < B_budget) B_pow2 <<= 1;
        for (int i = B_budget + tid; i < B_pow2; i += 256) {
            sh_win_k[i]  = 0u;
            sh_win_id[i] = 0x7FFFFFFF;
        }
        __syncthreads();

        for (int k = 2; k <= B_pow2; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < B_pow2; i += 256) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        bool asc_dir = ((i & k) == 0);
                        uint32_t ka = sh_win_k[i], kb = sh_win_k[ixj];
                        int32_t  ia = sh_win_id[i], ib = sh_win_id[ixj];
                        bool a_better = (ka > kb) || (ka == kb && ia < ib);
                        bool need_swap = asc_dir ? (!a_better) : a_better;
                        if (need_swap) {
                            sh_win_k[i]  = kb; sh_win_k[ixj]  = ka;
                            sh_win_id[i] = ib; sh_win_id[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    for (int i = tid; i < B_budget; i += 256) out[i] = sh_win_id[i];
}

// ============================================================================
// Multi-CTA Split-K Exact Ascending-ID Top-512 Selector (Zero-Sync, CUDA-Graph Safe!)
// Eliminates the 1-CTA-per-row SM starvation & SMEM atomic serialization at 64K..1M ctx!
// Guaranteed 0/512 BIT-EXACT match with `qsa_indexer_topk_blocks_kernel<false>` (exact
// threshold, exact tie quota, exact [> blocks asc | first tie_q == blocks asc] layout).
// ============================================================================
struct QsaTopkSplitKWorkspace {
    uint32_t* d_hist      = nullptr; // [max_T, 2048]
    uint32_t* d_state     = nullptr; // [max_T, 4] -> {thresh_prefix, rem_k, tie_q, gt_total}
    uint32_t* d_split_cnt = nullptr; // [max_T, max_S, 2] -> {c_gt, c_eq}
    int32_t*  d_cand_gt   = nullptr; // [max_T, max_S, 512]
    int32_t*  d_cand_eq   = nullptr; // [max_T, max_S, 512]
    int max_T      = 0;
    int max_splits = 0;
};

__global__ void qsa_topk_splitk_init_kernel(
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    uint32_t* __restrict__ d_hist,
    uint32_t* __restrict__ d_state,
    int T, int n_blocks, int B_budget
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int max_blk = min(n_blocks, (pos_ids[t] >> 2) + 1);
    if (max_blk <= B_budget) {
        int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;
        for (int i = tid; i < B_budget; i += 256) out[i] = (i < max_blk) ? i : max_blk;
        return;
    }
    uint32_t* hrow = d_hist + static_cast<size_t>(t) * 2048;
    for (int i = tid; i < 2048; i += 256) hrow[i] = 0u;
    if (tid == 0) {
        d_state[t * 4 + 0] = 0u;
        d_state[t * 4 + 1] = static_cast<uint32_t>(B_budget);
        d_state[t * 4 + 2] = 0u;
        d_state[t * 4 + 3] = 0u;
    }
}

template <int PASS>
__global__ void qsa_topk_splitk_hist_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    const uint32_t* __restrict__ d_state,
    uint32_t* __restrict__ d_hist,
    int T, int n_blocks, int B_budget, int S
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T || s >= S) return;
    const int max_blk = min(n_blocks, (pos_ids[t] >> 2) + 1);
    if (max_blk <= B_budget) return;

    const int chunk = (((max_blk + S - 1) / S) + 3) & ~3;
    const int beg = s * chunk;
    if (beg >= max_blk) return;
    const int end = min(max_blk, beg + chunk);

    constexpr int NBINS = (PASS == 3) ? 1024 : 2048;
    __shared__ uint32_t sh_hist[NBINS];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    for (int i = tid; i < NBINS; i += 256) sh_hist[i] = 0u;
    __syncthreads();

    const uint32_t prefix = (PASS == 1) ? 0u : ((PASS == 2) ? (d_state[t * 4 + 0] >> 21) : (d_state[t * 4 + 0] >> 10));
    const float* srow = scores + static_cast<size_t>(t) * n_blocks;

    auto accum_val = [&](float v) {
        uint32_t k = qsa_float_to_sortable_u32(v);
        bool hit = true;
        uint32_t bin = 0u;
        if constexpr (PASS == 1) {
            bin = k >> 21;
        } else if constexpr (PASS == 2) {
            hit = ((k >> 21) == prefix);
            bin = (k >> 10) & 0x7FFu;
        } else {
            hit = ((k >> 10) == prefix);
            bin = k & 0x3FFu;
        }
        if (hit) {
            unsigned act = __activemask();
            unsigned same = __match_any_sync(act, bin);
            if (lane == (__ffs(same) - 1)) atomicAdd(&sh_hist[bin], __popc(same));
        }
    };

    const bool aligned4 = ((reinterpret_cast<uintptr_t>(srow + beg) & 15u) == 0u);
    if (aligned4) {
        const int n4 = (end - beg) >> 2;
        const float4* p4 = reinterpret_cast<const float4*>(srow + beg);
        for (int i4 = tid; i4 < n4; i4 += 256) {
            float4 v = __ldg(p4 + i4);
            accum_val(v.x); accum_val(v.y); accum_val(v.z); accum_val(v.w);
        }
        const int tail_beg = beg + (n4 << 2);
        if (tail_beg + tid < end) accum_val(__ldg(srow + tail_beg + tid));
    } else {
        for (int b = beg + tid; b < end; b += 256) accum_val(__ldg(srow + b));
    }
    __syncthreads();

    uint32_t* hrow = d_hist + static_cast<size_t>(t) * 2048;
    for (int i = tid; i < NBINS; i += 256) {
        uint32_t c = sh_hist[i];
        if (c) atomicAdd(&hrow[i], c);
    }
}

template <int PASS>
__global__ void qsa_topk_splitk_reduce_kernel(
    const int32_t* __restrict__ pos_ids,
    uint32_t* __restrict__ d_hist,
    uint32_t* __restrict__ d_state,
    int T, int n_blocks, int B_budget
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int max_blk = min(n_blocks, (pos_ids[t] >> 2) + 1);
    if (max_blk <= B_budget) return;

    constexpr int NBINS = (PASS == 3) ? 1024 : 2048;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t* hrow = d_hist + static_cast<size_t>(t) * 2048;

    __shared__ uint32_t sh_hist[NBINS];
    __shared__ int32_t  sh_w_sum[8];
    for (int i = tid; i < NBINS; i += 256) {
        sh_hist[i] = hrow[i];
        hrow[i] = 0u; // clear for next pass!
    }
    __syncthreads();

    const int per_w = NBINS >> 3;
    const int w_lo = (7 - warp) * per_w;
    int wsum = 0;
    for (int i = lane; i < per_w; i += 32) wsum += static_cast<int>(sh_hist[w_lo + i]);
    for (int o = 16; o > 0; o >>= 1) wsum += __shfl_down_sync(0xffffffffu, wsum, o);
    if (lane == 0) sh_w_sum[warp] = wsum;
    __syncthreads();

    if (tid == 0) {
        const int need = static_cast<int>(d_state[t * 4 + 1]);
        int acc = 0, target_w = 7;
        for (int w = 0; w < 8; ++w) {
            if (acc + sh_w_sum[w] >= need) { target_w = w; break; }
            acc += sh_w_sum[w];
        }
        int hi_beg = (7 - target_w) * per_w + per_w - 1;
        int hi_end = (7 - target_w) * per_w;
        uint32_t chosen = static_cast<uint32_t>(hi_end);
        for (int b = hi_beg; b >= hi_end; --b) {
            int c = static_cast<int>(sh_hist[b]);
            if (acc + c >= need) { chosen = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        if constexpr (PASS == 1) {
            d_state[t * 4 + 0] = chosen << 21;
            d_state[t * 4 + 1] = static_cast<uint32_t>(need - acc);
        } else if constexpr (PASS == 2) {
            d_state[t * 4 + 0] |= (chosen << 10);
            d_state[t * 4 + 1] = static_cast<uint32_t>(need - acc);
        } else {
            uint32_t thresh = d_state[t * 4 + 0] | chosen;
            int32_t  tie_q  = need - acc;
            d_state[t * 4 + 0] = thresh;
            d_state[t * 4 + 2] = static_cast<uint32_t>(tie_q);
            d_state[t * 4 + 3] = static_cast<uint32_t>(B_budget - tie_q);
        }
    }
}

__global__ void qsa_topk_splitk_extract_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    const uint32_t* __restrict__ d_state,
    uint32_t* __restrict__ d_split_cnt,
    int32_t* __restrict__ d_cand_gt,
    int32_t* __restrict__ d_cand_eq,
    int T, int n_blocks, int B_budget, int S, int max_S
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T || s >= S) return;
    const int max_blk = min(n_blocks, (pos_ids[t] >> 2) + 1);
    if (max_blk <= B_budget) return;

    const int chunk = (((max_blk + S - 1) / S) + 3) & ~3;
    const int beg = s * chunk;
    const int end = min(max_blk, beg + chunk);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (beg >= max_blk) {
        if (tid == 0) {
            d_split_cnt[(static_cast<size_t>(t) * S + s) * 2 + 0] = 0u;
            d_split_cnt[(static_cast<size_t>(t) * S + s) * 2 + 1] = 0u;
        }
        return;
    }

    const uint32_t thresh   = d_state[t * 4 + 0];
    const int32_t  tie_q    = static_cast<int32_t>(d_state[t * 4 + 2]);
    const int32_t  gt_total = static_cast<int32_t>(d_state[t * 4 + 3]);
    const float* srow = scores + static_cast<size_t>(t) * n_blocks;

    __shared__ int32_t sh_gt[512];
    __shared__ int32_t sh_eq[512];
    __shared__ int32_t sh_w_gt[8];
    __shared__ int32_t sh_w_eq[8];
    __shared__ int32_t sh_gt_cnt;
    __shared__ int32_t sh_eq_cnt;
    if (tid == 0) { sh_gt_cnt = 0; sh_eq_cnt = 0; }
    __syncthreads();

    for (int base = beg; base < end; base += 256) {
        const int b = base + tid;
        bool is_gt = false, is_eq = false;
        if (b < end) {
            uint32_t k = qsa_float_to_sortable_u32(__ldg(srow + b));
            is_gt = (k > thresh);
            is_eq = (k == thresh);
        }
        unsigned m_gt = __ballot_sync(0xffffffffu, is_gt);
        unsigned m_eq = __ballot_sync(0xffffffffu, is_eq);
        int l_gt = __popc(m_gt & ((1u << lane) - 1u));
        int l_eq = __popc(m_eq & ((1u << lane) - 1u));
        if (lane == 31) {
            sh_w_gt[warp] = l_gt + (is_gt ? 1 : 0);
            sh_w_eq[warp] = l_eq + (is_eq ? 1 : 0);
        }
        __syncthreads();
        if (tid == 0) {
            int g_off = sh_gt_cnt, e_off = sh_eq_cnt;
            for (int w = 0; w < 8; ++w) {
                int cg = sh_w_gt[w]; sh_w_gt[w] = g_off; g_off += cg;
                int ce = sh_w_eq[w]; sh_w_eq[w] = e_off; e_off += ce;
            }
            sh_gt_cnt = g_off;
            sh_eq_cnt = e_off;
        }
        __syncthreads();
        if (is_gt) {
            int dst = sh_w_gt[warp] + l_gt;
            if (dst < gt_total && dst < 512) sh_gt[dst] = b;
        } else if (is_eq) {
            int dst = sh_w_eq[warp] + l_eq;
            if (dst < tie_q && dst < 512) sh_eq[dst] = b;
        }
        __syncthreads();
    }

    const int c_gt = min(sh_gt_cnt, min(gt_total, 512));
    const int c_eq = min(sh_eq_cnt, min(tie_q, 512));
    if (tid == 0) {
        d_split_cnt[(static_cast<size_t>(t) * S + s) * 2 + 0] = static_cast<uint32_t>(c_gt);
        d_split_cnt[(static_cast<size_t>(t) * S + s) * 2 + 1] = static_cast<uint32_t>(c_eq);
    }
    int32_t* dst_gt = d_cand_gt + (static_cast<size_t>(t) * max_S + s) * 512;
    int32_t* dst_eq = d_cand_eq + (static_cast<size_t>(t) * max_S + s) * 512;
    for (int i = tid; i < c_gt; i += 256) dst_gt[i] = sh_gt[i];
    for (int i = tid; i < c_eq; i += 256) dst_eq[i] = sh_eq[i];
}

__global__ void qsa_topk_splitk_merge_kernel(
    const int32_t* __restrict__ pos_ids,
    const uint32_t* __restrict__ d_state,
    const uint32_t* __restrict__ d_split_cnt,
    const int32_t* __restrict__ d_cand_gt,
    const int32_t* __restrict__ d_cand_eq,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S, int max_S
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int max_blk = min(n_blocks, (pos_ids[t] >> 2) + 1);
    if (max_blk <= B_budget) return;

    const int tid = threadIdx.x;
    const int32_t tie_q    = static_cast<int32_t>(d_state[t * 4 + 2]);
    const int32_t gt_total = static_cast<int32_t>(d_state[t * 4 + 3]);

    __shared__ int32_t sh_gt_cnt[64];
    __shared__ int32_t sh_eq_cnt[64];
    __shared__ int32_t sh_gt_off[64];
    __shared__ int32_t sh_eq_off[64];

    if (tid < S) {
        sh_gt_cnt[tid] = static_cast<int32_t>(d_split_cnt[(static_cast<size_t>(t) * S + tid) * 2 + 0]);
        sh_eq_cnt[tid] = static_cast<int32_t>(d_split_cnt[(static_cast<size_t>(t) * S + tid) * 2 + 1]);
    }
    __syncthreads();
    if (tid == 0) {
        int og = 0, oe = 0;
        for (int s = 0; s < S; ++s) {
            sh_gt_off[s] = og; og += sh_gt_cnt[s];
            sh_eq_off[s] = oe; oe += sh_eq_cnt[s];
        }
    }
    __syncthreads();

    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;
    for (int s = 0; s < S; ++s) {
        const int cg = sh_gt_cnt[s];
        const int og = sh_gt_off[s];
        if (cg > 0 && og < gt_total) {
            const int take = min(cg, gt_total - og);
            const int32_t* src = d_cand_gt + (static_cast<size_t>(t) * max_S + s) * 512;
            for (int i = tid; i < take; i += 256) out[og + i] = src[i];
        }
        const int ce = sh_eq_cnt[s];
        const int oe = sh_eq_off[s];
        if (ce > 0 && oe < tie_q) {
            const int take = min(ce, tie_q - oe);
            const int32_t* src = d_cand_eq + (static_cast<size_t>(t) * max_S + s) * 512;
            for (int i = tid; i < take; i += 256) out[gt_total + oe + i] = src[i];
        }
    }
}

// ============================================================================
// Wave Z1a: CUDA-Graph-Safe Short-Context (<= B_budget blocks) Top-K Bypass
//   & Hardware PDL + Self-Clearing 4-Stage Split-K Fusion (`SG-Y4-1`)
//   - Host-known `n_blocks <= B_budget`: single 0-SMEM vectorized int4 fill kernel.
//   - FP16 Multi-CTA Y1b (`p1->p2->p3`) & S3 (`p1->p2`): Blackwell/Hopper hardware PDL
//     (`cudaLaunchAttributeProgrammaticStreamSerialization = 1`). Secondary kernels
//     evaluate read-only `pos_ids[t]` BEFORE `cudaGridDependencySynchronize()` and
//     early-exit with zero grid-drain stall whenever `max_blk <= B_budget`, while
//     slow-path `max_blk > B_budget` synchronizes before reading any predecessor state.
//   - FP32 Split-K (`R3 T=1` critical path): collapses 9 sequential launches
//     (`init + 3x(hist+reduce) + extract + merge`) into 4 self-clearing PDL-overlapped
//     multi-CTA kernels (`p1..p4`), bit-for-bit identical to baseline Split-K across
//     all contexts (<=2K and >2K) and 100% safe across dynamic 511->512->513 crossing
//     and mixed straddling batches inside ONE captured CUDA Graph!
//   Env toggle: `OPTC_QSA_TOPK_BYPASS_Z1` (default ON = 1; 0 restores exact baseline).
// ============================================================================
inline int optc_qsa_topk_bypass_z1() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_QSA_TOPK_BYPASS_Z1");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        return std::atoi(v);
    }();
    return mode;
}

inline bool qsa_topk_z1_pdl_supported() noexcept {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    static const bool ok = []() -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return maj >= 9;
    }();
    return ok;
#else
    return false;
#endif
}

__device__ __forceinline__ void qsa_topk_z1_pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void qsa_topk_z1_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

template <int BLOCK_THREADS>
__device__ __forceinline__ void qsa_topk_z1_fill_row(
    int32_t* __restrict__ out, int max_blk, int B_budget, int tid
) {
    const bool vec4_ok = ((B_budget & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec4_ok) {
        const int B4 = B_budget >> 2;
        int4* out4 = reinterpret_cast<int4*>(out);
        for (int j = tid; j < B4; j += BLOCK_THREADS) {
            const int i0 = j << 2;
            out4[j] = make_int4(
                (i0 + 0 < max_blk) ? (i0 + 0) : max_blk,
                (i0 + 1 < max_blk) ? (i0 + 1) : max_blk,
                (i0 + 2 < max_blk) ? (i0 + 2) : max_blk,
                (i0 + 3 < max_blk) ? (i0 + 3) : max_blk
            );
        }
    } else {
        for (int i = tid; i < B_budget; i += BLOCK_THREADS) {
            out[i] = (i < max_blk) ? i : max_blk;
        }
    }
}

__global__ void __launch_bounds__(128, 8) qsa_topk_z1_fill_trivial_kernel(
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    qsa_topk_z1_fill_row<128>(sparse_blocks + static_cast<size_t>(t) * B_budget, max_blk, B_budget, threadIdx.x);
}

// Self-clearing static L2 scratch for 4-Stage Fused Split-K FP32 Top-K (T <= 64, 514 KB << 96 MB L2)
static constexpr int kSplitkZ1MaxT = 64;
static __device__ alignas(16) uint32_t g_splitk_z1_hist[kSplitkZ1MaxT][2048];
static __device__ uint32_t g_splitk_z1_state[kSplitkZ1MaxT][4];
static __device__ uint32_t g_splitk_z1_done[kSplitkZ1MaxT][4];

template <int PASS, bool USE_PDL>
__global__ void __launch_bounds__(256, 4) qsa_topk_splitk_z1_hist_red_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T || s >= S) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    if (max_blk <= B_budget) {
        if constexpr (PASS == 1) {
            if (s == 0) {
                qsa_topk_z1_fill_row<256>(
                    sparse_blocks + static_cast<size_t>(t) * B_budget, max_blk, B_budget, tid);
            }
        }
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    constexpr int NBINS = (PASS == 3) ? 1024 : 2048;
    __shared__ alignas(16) uint32_t sh_hist[NBINS];
    __shared__ int32_t sh_w_sum[8];
    __shared__ int     sh_is_last;

    const int chunk = (((max_blk + S - 1) / S) + 3) & ~3;
    const int beg   = s * chunk;

    // Overlap SMEM zeroing with predecessor tail before hardware PDL wait!
    if (beg < max_blk) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* sh4 = reinterpret_cast<uint4*>(sh_hist);
        for (int i4 = tid; i4 < (NBINS >> 2); i4 += 256) sh4[i4] = z4;
    }
    if constexpr (USE_PDL && PASS > 1) {
        qsa_topk_z1_pdl_wait();
    }

    if (beg < max_blk) {
        __syncthreads();
        const int end = min(max_blk, beg + chunk);
        const uint32_t prefix = (PASS == 1) ? 0u
                              : ((PASS == 2) ? (g_splitk_z1_state[t][0] >> 21)
                                             : (g_splitk_z1_state[t][0] >> 10));
        const float* srow = scores + static_cast<size_t>(t) * n_blocks;

        auto accum_val = [&](float v) {
            uint32_t k = qsa_float_to_sortable_u32(v);
            bool hit = true;
            uint32_t bin = 0u;
            if constexpr (PASS == 1) {
                bin = k >> 21;
            } else if constexpr (PASS == 2) {
                hit = ((k >> 21) == prefix);
                bin = (k >> 10) & 0x7FFu;
            } else {
                hit = ((k >> 10) == prefix);
                bin = k & 0x3FFu;
            }
            if (hit) {
                unsigned act  = __activemask();
                unsigned same = __match_any_sync(act, bin);
                if (lane == (__ffs(same) - 1)) atomicAdd(&sh_hist[bin], static_cast<uint32_t>(__popc(same)));
            }
        };

        const bool aligned4 = ((reinterpret_cast<uintptr_t>(srow + beg) & 15u) == 0u);
        if (aligned4) {
            const int n4 = (end - beg) >> 2;
            const float4* p4 = reinterpret_cast<const float4*>(srow + beg);
            for (int i4 = tid; i4 < n4; i4 += 256) {
                float4 v = __ldg(p4 + i4);
                accum_val(v.x); accum_val(v.y); accum_val(v.z); accum_val(v.w);
            }
            const int tail_beg = beg + (n4 << 2);
            if (tail_beg + tid < end) accum_val(__ldg(srow + tail_beg + tid));
        } else {
            for (int b = beg + tid; b < end; b += 256) accum_val(__ldg(srow + b));
        }
        __syncthreads();

        uint32_t* hrow = g_splitk_z1_hist[t];
        const uint4* sh4 = reinterpret_cast<const uint4*>(sh_hist);
        for (int i4 = tid; i4 < (NBINS >> 2); i4 += 256) {
            const uint4 v = sh4[i4];
            if ((v.x | v.y | v.z | v.w) != 0u) {
                const int b0 = i4 << 2;
                if (v.x) atomicAdd(&hrow[b0 + 0], v.x);
                if (v.y) atomicAdd(&hrow[b0 + 1], v.y);
                if (v.z) atomicAdd(&hrow[b0 + 2], v.z);
                if (v.w) atomicAdd(&hrow[b0 + 3], v.w);
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&g_splitk_z1_done[t][PASS - 1], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(S - 1)) ? 1 : 0;
        if (sh_is_last) g_splitk_z1_done[t][PASS - 1] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    // Last CTA: vectorized load + self-clear of global histogram into SMEM
    {
        uint4* g4 = reinterpret_cast<uint4*>(g_splitk_z1_hist[t]);
        uint4* s4 = reinterpret_cast<uint4*>(sh_hist);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (int i4 = tid; i4 < (NBINS >> 2); i4 += 256) {
            s4[i4] = g4[i4];
            g4[i4] = z4;
        }
    }
    __syncthreads();

    const int per_w = NBINS >> 3;
    const int w_lo  = (7 - warp) * per_w;
    int wsum = 0;
    for (int i = lane; i < per_w; i += 32) wsum += static_cast<int>(sh_hist[w_lo + i]);
    for (int o = 16; o > 0; o >>= 1) wsum += __shfl_down_sync(0xffffffffu, wsum, o);
    if (lane == 0) sh_w_sum[warp] = wsum;
    __syncthreads();

    if (tid == 0) {
        const int need = (PASS == 1) ? B_budget : static_cast<int>(g_splitk_z1_state[t][1]);
        int acc = 0, target_w = 7;
        for (int w = 0; w < 8; ++w) {
            if (acc + sh_w_sum[w] >= need) { target_w = w; break; }
            acc += sh_w_sum[w];
        }
        int hi_beg = (7 - target_w) * per_w + per_w - 1;
        int hi_end = (7 - target_w) * per_w;
        uint32_t chosen = static_cast<uint32_t>(hi_end);
        for (int b = hi_beg; b >= hi_end; --b) {
            int c = static_cast<int>(sh_hist[b]);
            if (acc + c >= need) { chosen = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        if constexpr (PASS == 1) {
            g_splitk_z1_state[t][0] = chosen << 21;
            g_splitk_z1_state[t][1] = static_cast<uint32_t>(need - acc);
            g_splitk_z1_state[t][2] = 0u;
            g_splitk_z1_state[t][3] = 0u;
        } else if constexpr (PASS == 2) {
            g_splitk_z1_state[t][0] |= (chosen << 10);
            g_splitk_z1_state[t][1]  = static_cast<uint32_t>(need - acc);
        } else {
            const uint32_t thresh = g_splitk_z1_state[t][0] | chosen;
            const int32_t  tie_q  = need - acc;
            g_splitk_z1_state[t][0] = thresh;
            g_splitk_z1_state[t][2] = static_cast<uint32_t>(tie_q);
            g_splitk_z1_state[t][3] = static_cast<uint32_t>(B_budget - tie_q);
        }
    }
    __syncthreads();
    if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
}

template <bool USE_PDL>
__global__ void __launch_bounds__(256, 4) qsa_topk_splitk_z1_ext_merge_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    uint32_t* __restrict__ d_split_cnt,
    int32_t* __restrict__ d_cand_gt,
    int32_t* __restrict__ d_cand_eq,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S, int max_S
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T || s >= S) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    if (max_blk <= B_budget) return;

    if constexpr (USE_PDL) qsa_topk_z1_pdl_wait();

    const int chunk = (((max_blk + S - 1) / S) + 3) & ~3;
    const int beg   = s * chunk;
    const int end   = min(max_blk, beg + chunk);

    const uint32_t thresh   = g_splitk_z1_state[t][0];
    const int32_t  tie_q    = static_cast<int32_t>(g_splitk_z1_state[t][2]);
    const int32_t  gt_total = static_cast<int32_t>(g_splitk_z1_state[t][3]);

    __shared__ int32_t sh_gt[512];
    __shared__ int32_t sh_eq[512];
    __shared__ int32_t sh_w_gt[8];
    __shared__ int32_t sh_w_eq[8];
    __shared__ int32_t sh_gt_cnt;
    __shared__ int32_t sh_eq_cnt;
    __shared__ int     sh_is_last;

    if (beg >= max_blk) {
        if (tid == 0) {
            d_split_cnt[(static_cast<size_t>(t) * S + s) * 2 + 0] = 0u;
            d_split_cnt[(static_cast<size_t>(t) * S + s) * 2 + 1] = 0u;
        }
    } else {
        const float* srow = scores + static_cast<size_t>(t) * n_blocks;
        if (tid == 0) { sh_gt_cnt = 0; sh_eq_cnt = 0; }
        __syncthreads();

        for (int base = beg; base < end; base += 256) {
            const int b = base + tid;
            bool is_gt = false, is_eq = false;
            if (b < end) {
                uint32_t k = qsa_float_to_sortable_u32(__ldg(srow + b));
                is_gt = (k > thresh);
                is_eq = (k == thresh);
            }
            unsigned m_gt = __ballot_sync(0xffffffffu, is_gt);
            unsigned m_eq = __ballot_sync(0xffffffffu, is_eq);
            int l_gt = __popc(m_gt & ((1u << lane) - 1u));
            int l_eq = __popc(m_eq & ((1u << lane) - 1u));
            if (lane == 31) {
                sh_w_gt[warp] = l_gt + (is_gt ? 1 : 0);
                sh_w_eq[warp] = l_eq + (is_eq ? 1 : 0);
            }
            __syncthreads();
            if (tid == 0) {
                int g_off = sh_gt_cnt, e_off = sh_eq_cnt;
                for (int w = 0; w < 8; ++w) {
                    int cg = sh_w_gt[w]; sh_w_gt[w] = g_off; g_off += cg;
                    int ce = sh_w_eq[w]; sh_w_eq[w] = e_off; e_off += ce;
                }
                sh_gt_cnt = g_off;
                sh_eq_cnt = e_off;
            }
            __syncthreads();
            if (is_gt) {
                int dst = sh_w_gt[warp] + l_gt;
                if (dst < gt_total && dst < 512) sh_gt[dst] = b;
            } else if (is_eq) {
                int dst = sh_w_eq[warp] + l_eq;
                if (dst < tie_q && dst < 512) sh_eq[dst] = b;
            }
            __syncthreads();
        }

        const int c_gt = min(sh_gt_cnt, min(gt_total, 512));
        const int c_eq = min(sh_eq_cnt, min(tie_q, 512));
        if (tid == 0) {
            d_split_cnt[(static_cast<size_t>(t) * S + s) * 2 + 0] = static_cast<uint32_t>(c_gt);
            d_split_cnt[(static_cast<size_t>(t) * S + s) * 2 + 1] = static_cast<uint32_t>(c_eq);
        }
        int32_t* dst_gt = d_cand_gt + (static_cast<size_t>(t) * max_S + s) * 512;
        int32_t* dst_eq = d_cand_eq + (static_cast<size_t>(t) * max_S + s) * 512;
        for (int i = tid; i < c_gt; i += 256) dst_gt[i] = sh_gt[i];
        for (int i = tid; i < c_eq; i += 256) dst_eq[i] = sh_eq[i];
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&g_splitk_z1_done[t][3], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(S - 1)) ? 1 : 0;
        if (sh_is_last) g_splitk_z1_done[t][3] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last CTA: exact merge into sparse_blocks (reusing sh_gt[0..255] for split counts/offsets!)
    int32_t* sh_gt_cnt_arr = sh_gt;
    int32_t* sh_eq_cnt_arr = sh_gt + 64;
    int32_t* sh_gt_off_arr = sh_gt + 128;
    int32_t* sh_eq_off_arr = sh_gt + 192;
    if (tid < S) {
        sh_gt_cnt_arr[tid] = static_cast<int32_t>(d_split_cnt[(static_cast<size_t>(t) * S + tid) * 2 + 0]);
        sh_eq_cnt_arr[tid] = static_cast<int32_t>(d_split_cnt[(static_cast<size_t>(t) * S + tid) * 2 + 1]);
    }
    __syncthreads();
    if (tid == 0) {
        int og = 0, oe = 0;
        for (int u = 0; u < S; ++u) {
            sh_gt_off_arr[u] = og; og += sh_gt_cnt_arr[u];
            sh_eq_off_arr[u] = oe; oe += sh_eq_cnt_arr[u];
        }
    }
    __syncthreads();

    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;
    for (int u = 0; u < S; ++u) {
        const int cg = sh_gt_cnt_arr[u];
        const int og = sh_gt_off_arr[u];
        if (cg > 0 && og < gt_total) {
            const int take = min(cg, gt_total - og);
            const int32_t* src = d_cand_gt + (static_cast<size_t>(t) * max_S + u) * 512;
            for (int i = tid; i < take; i += 256) out[og + i] = src[i];
        }
        const int ce = sh_eq_cnt_arr[u];
        const int oe = sh_eq_off_arr[u];
        if (ce > 0 && oe < tie_q) {
            const int take = min(ce, tie_q - oe);
            const int32_t* src = d_cand_eq + (static_cast<size_t>(t) * max_S + u) * 512;
            for (int i = tid; i < take; i += 256) out[gt_total + oe + i] = src[i];
        }
    }
}

template <typename KernelFn, typename... Args>
inline void qsa_topk_z1_launch_pdl_secondary(
    dim3 grid, dim3 block, cudaStream_t st, KernelFn fn, Args... args
) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim  = grid;
    cfg.blockDim = block;
    cfg.stream   = st;
    cfg.attrs    = attr;
    cfg.numAttrs = 1;
    (void)cudaLaunchKernelEx(&cfg, fn, args...);
#else
    fn<<<grid, block, 0, st>>>(args...);
#endif
}

// Fast 8-CTA/SM Vectorized Exact Top-B Selector (`qsa_indexer_topk_blocks_v2_kernel` v3)
// - Only 10.6 KB static SMEM -> 8 CTAs/SM (64 warps/SM = 100% occupancy on sm_120a!)
// - Pass 1 & 2: float4 vectorized loads + zero-score warp-ballot fast-path (avoids __match_any_sync overhead!)
// - Exact Pass-3 skip when `cnt_d2 == rem2` (all blocks in bucket d2 fit in B_budget -> exact 22-bit cutoff!)
// - Zero-barrier float4 Pass 4 via atomicAdd into sh_win_id[512] when no tie-break needed!
// - Parallel bitonic sort (optional / guaranteed strictly ascending block_id output for G=8 union!)
template <bool SORT_ASC = false>
__global__ void qsa_indexer_topk_blocks_v2_kernel(
    const float* __restrict__ scores,    // [T, n_blocks]
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t* __restrict__ sparse_blocks, // [T, B_budget] (strictly ascending!)
    int T, int n_blocks, int B_budget
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int max_blk = min(n_blocks, (pos_ids[t] >> 2) + 1);
    const float* srow = scores + static_cast<size_t>(t) * n_blocks;
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;

    if (max_blk <= B_budget) {
        for (int i = tid; i < B_budget; i += 256) out[i] = (i < max_blk) ? i : max_blk;
        return;
    }

    // 10.4 KB static SMEM -> 8 CTAs/SM on sm_120a!
    __shared__ uint32_t sh_hist[2048];   // 8.19 KB
    __shared__ int32_t  sh_win_id[512];  // 2.05 KB (reused for sorted ascending output!)
    __shared__ int32_t  sh_w_sum[8];
    __shared__ int32_t  sh_warp_b[8];
    __shared__ uint32_t sh_d;
    __shared__ int32_t  sh_above;
    __shared__ uint32_t sh_cnt_out;
    __shared__ int32_t  sh_cnt_eq;

    auto find_bucket_desc = [&](int n_buckets, int need) {
        const int per_w = n_buckets >> 3;
        const int rw = 7 - warp;
        int beg = rw * per_w;
        int s = 0;
        for (int i = lane; i < per_w; i += 32) s += static_cast<int>(sh_hist[beg + i]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh_w_sum[warp] = s;
        __syncthreads();
        if (tid == 0) {
            int acc = 0, target_w = 7;
            for (int w = 0; w < 8; ++w) {
                if (acc + sh_w_sum[w] >= need) { target_w = w; break; }
                acc += sh_w_sum[w];
            }
            int hi_beg = (7 - target_w) * per_w + per_w - 1;
            int hi_end = (7 - target_w) * per_w;
            uint32_t chosen = static_cast<uint32_t>(hi_end);
            for (int b = hi_beg; b >= hi_end; --b) {
                int c = static_cast<int>(sh_hist[b]);
                if (acc + c >= need) { chosen = static_cast<uint32_t>(b); break; }
                acc += c;
            }
            sh_d = chosen;
            sh_above = acc;
        }
        __syncthreads();
    };

    // Fast histogram increment: coalesces all 0.0f (bin=1024) in 1 active-lane ballot, direct atomic for others!
    auto hist_add_p1 = [&](float v) {
        const bool is_z = (v == 0.0f);
        unsigned act = __activemask();
        unsigned mz  = __ballot_sync(act, is_z);
        if (is_z) {
            if (lane == (__ffs(mz) - 1)) atomicAdd(&sh_hist[1024], __popc(mz));
        } else {
            uint32_t k = qsa_float_to_sortable_u32(v);
            atomicAdd(&sh_hist[k >> 21], 1u);
        }
    };

    // Pass 1: top 11 bits [31:21] (float4 vectorized!)
    for (int i = tid; i < 2048; i += 256) sh_hist[i] = 0u;
    __syncthreads();
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    if (aligned4) {
        const int n4 = max_blk >> 2;
        const float4* p4 = reinterpret_cast<const float4*>(srow);
        for (int i4 = tid; i4 < n4; i4 += 256) {
            float4 v = __ldg(p4 + i4);
            hist_add_p1(v.x); hist_add_p1(v.y); hist_add_p1(v.z); hist_add_p1(v.w);
        }
        const int tail = n4 << 2;
        if (tail + tid < max_blk) hist_add_p1(__ldg(srow + tail + tid));
    } else {
        for (int b = tid; b < max_blk; b += 256) hist_add_p1(__ldg(srow + b));
    }
    __syncthreads();
    find_bucket_desc(2048, B_budget);
    const uint32_t d1   = sh_d;
    const int32_t  rem1 = B_budget - sh_above;

    // Pass 2: mid 11 bits [20:10] (float4 vectorized!)
    for (int i = tid; i < 2048; i += 256) sh_hist[i] = 0u;
    __syncthreads();
    if (aligned4) {
        const int n4 = max_blk >> 2;
        const float4* p4 = reinterpret_cast<const float4*>(srow);
        for (int i4 = tid; i4 < n4; i4 += 256) {
            float4 v = __ldg(p4 + i4);
            uint32_t k0 = qsa_float_to_sortable_u32(v.x); if ((k0 >> 21) == d1) atomicAdd(&sh_hist[(k0 >> 10) & 0x7FFu], 1u);
            uint32_t k1 = qsa_float_to_sortable_u32(v.y); if ((k1 >> 21) == d1) atomicAdd(&sh_hist[(k1 >> 10) & 0x7FFu], 1u);
            uint32_t k2 = qsa_float_to_sortable_u32(v.z); if ((k2 >> 21) == d1) atomicAdd(&sh_hist[(k2 >> 10) & 0x7FFu], 1u);
            uint32_t k3 = qsa_float_to_sortable_u32(v.w); if ((k3 >> 21) == d1) atomicAdd(&sh_hist[(k3 >> 10) & 0x7FFu], 1u);
        }
        const int tail = n4 << 2;
        if (tail + tid < max_blk) {
            uint32_t k = qsa_float_to_sortable_u32(__ldg(srow + tail + tid));
            if ((k >> 21) == d1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u);
        }
    } else {
        for (int b = tid; b < max_blk; b += 256) {
            uint32_t k = qsa_float_to_sortable_u32(__ldg(srow + b));
            if ((k >> 21) == d1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    find_bucket_desc(2048, rem1);
    const uint32_t d2     = sh_d;
    const int32_t  rem2   = rem1 - sh_above;
    const uint32_t p2     = (d1 << 11) | d2;
    const uint32_t cnt_d2 = sh_hist[d2];

    auto sort_win_ascending_and_store = [&]() {
        if constexpr (SORT_ASC) {
            // Fast bitonic sort of B_budget (<= 512) int32 block IDs in SMEM!
            int B_pow2 = 1;
            while (B_pow2 < B_budget) B_pow2 <<= 1;
            for (int i = B_budget + tid; i < B_pow2; i += 256) sh_win_id[i] = 0x7FFFFFFF;
            __syncthreads();
            for (int k = 2; k <= B_pow2; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = tid; i < B_pow2; i += 256) {
                        int ixj = i ^ j;
                        if (ixj > i) {
                            bool asc_dir = ((i & k) == 0);
                            int32_t ia = sh_win_id[i], ib = sh_win_id[ixj];
                            if (asc_dir ? (ia > ib) : (ia < ib)) {
                                sh_win_id[i] = ib; sh_win_id[ixj] = ia;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
        for (int i = tid; i < B_budget; i += 256) out[i] = sh_win_id[i];
    };

    if (cnt_d2 == static_cast<uint32_t>(rem2)) {
        // FAST 3-PASS ZERO-BARRIER EXTRACTION: exact set is { b : (k >> 10) >= p2 }!
        if (tid == 0) sh_cnt_out = 0u;
        __syncthreads();
        if (aligned4) {
            const int n4 = max_blk >> 2;
            const float4* p4 = reinterpret_cast<const float4*>(srow);
            for (int i4 = tid; i4 < n4; i4 += 256) {
                float4 v = __ldg(p4 + i4);
                const int b0 = i4 << 2;
                if ((qsa_float_to_sortable_u32(v.x) >> 10) >= p2) { uint32_t idx = atomicAdd(&sh_cnt_out, 1u); if (idx < (uint32_t)B_budget) sh_win_id[idx] = b0 + 0; }
                if ((qsa_float_to_sortable_u32(v.y) >> 10) >= p2) { uint32_t idx = atomicAdd(&sh_cnt_out, 1u); if (idx < (uint32_t)B_budget) sh_win_id[idx] = b0 + 1; }
                if ((qsa_float_to_sortable_u32(v.z) >> 10) >= p2) { uint32_t idx = atomicAdd(&sh_cnt_out, 1u); if (idx < (uint32_t)B_budget) sh_win_id[idx] = b0 + 2; }
                if ((qsa_float_to_sortable_u32(v.w) >> 10) >= p2) { uint32_t idx = atomicAdd(&sh_cnt_out, 1u); if (idx < (uint32_t)B_budget) sh_win_id[idx] = b0 + 3; }
            }
            const int tail = n4 << 2;
            if (tail + tid < max_blk) {
                if ((qsa_float_to_sortable_u32(__ldg(srow + tail + tid)) >> 10) >= p2) {
                    uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < (uint32_t)B_budget) sh_win_id[idx] = tail + tid;
                }
            }
        } else {
            for (int b = tid; b < max_blk; b += 256) {
                if ((qsa_float_to_sortable_u32(__ldg(srow + b)) >> 10) >= p2) {
                    uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < (uint32_t)B_budget) sh_win_id[idx] = b;
                }
            }
        }
        __syncthreads();
        sort_win_ascending_and_store();
        return;
    }

    // Pass 3: low 10 bits [9:0] (float4 vectorized!)
    for (int i = tid; i < 1024; i += 256) sh_hist[i] = 0u;
    __syncthreads();
    if (aligned4) {
        const int n4 = max_blk >> 2;
        const float4* p4 = reinterpret_cast<const float4*>(srow);
        for (int i4 = tid; i4 < n4; i4 += 256) {
            float4 v = __ldg(p4 + i4);
            uint32_t k0 = qsa_float_to_sortable_u32(v.x); if ((k0 >> 10) == p2) atomicAdd(&sh_hist[k0 & 0x3FFu], 1u);
            uint32_t k1 = qsa_float_to_sortable_u32(v.y); if ((k1 >> 10) == p2) atomicAdd(&sh_hist[k1 & 0x3FFu], 1u);
            uint32_t k2 = qsa_float_to_sortable_u32(v.z); if ((k2 >> 10) == p2) atomicAdd(&sh_hist[k2 & 0x3FFu], 1u);
            uint32_t k3 = qsa_float_to_sortable_u32(v.w); if ((k3 >> 10) == p2) atomicAdd(&sh_hist[k3 & 0x3FFu], 1u);
        }
        const int tail = n4 << 2;
        if (tail + tid < max_blk) {
            uint32_t k = qsa_float_to_sortable_u32(__ldg(srow + tail + tid));
            if ((k >> 10) == p2) atomicAdd(&sh_hist[k & 0x3FFu], 1u);
        }
    } else {
        for (int b = tid; b < max_blk; b += 256) {
            uint32_t k = qsa_float_to_sortable_u32(__ldg(srow + b));
            if ((k >> 10) == p2) atomicAdd(&sh_hist[k & 0x3FFu], 1u);
        }
    }
    __syncthreads();
    find_bucket_desc(1024, rem2);
    const uint32_t thresh   = (p2 << 10) | sh_d;
    const int32_t  tie_q    = rem2 - sh_above;
    const uint32_t cnt_d3   = sh_hist[sh_d];

    if (cnt_d3 == static_cast<uint32_t>(tie_q)) {
        // ZERO-BARRIER float4 extraction when all (==thresh) blocks are kept!
        if (tid == 0) sh_cnt_out = 0u;
        __syncthreads();
        if (aligned4) {
            const int n4 = max_blk >> 2;
            const float4* p4 = reinterpret_cast<const float4*>(srow);
            for (int i4 = tid; i4 < n4; i4 += 256) {
                float4 v = __ldg(p4 + i4);
                const int b0 = i4 << 2;
                if (qsa_float_to_sortable_u32(v.x) >= thresh) { uint32_t idx = atomicAdd(&sh_cnt_out, 1u); if (idx < (uint32_t)B_budget) sh_win_id[idx] = b0 + 0; }
                if (qsa_float_to_sortable_u32(v.y) >= thresh) { uint32_t idx = atomicAdd(&sh_cnt_out, 1u); if (idx < (uint32_t)B_budget) sh_win_id[idx] = b0 + 1; }
                if (qsa_float_to_sortable_u32(v.z) >= thresh) { uint32_t idx = atomicAdd(&sh_cnt_out, 1u); if (idx < (uint32_t)B_budget) sh_win_id[idx] = b0 + 2; }
                if (qsa_float_to_sortable_u32(v.w) >= thresh) { uint32_t idx = atomicAdd(&sh_cnt_out, 1u); if (idx < (uint32_t)B_budget) sh_win_id[idx] = b0 + 3; }
            }
            const int tail = n4 << 2;
            if (tail + tid < max_blk) {
                if (qsa_float_to_sortable_u32(__ldg(srow + tail + tid)) >= thresh) {
                    uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < (uint32_t)B_budget) sh_win_id[idx] = tail + tid;
                }
            }
        } else {
            for (int b = tid; b < max_blk; b += 256) {
                if (qsa_float_to_sortable_u32(__ldg(srow + b)) >= thresh) {
                    uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < (uint32_t)B_budget) sh_win_id[idx] = b;
                }
            }
        }
        __syncthreads();
        sort_win_ascending_and_store();
        return;
    }

    // Exact ascending tie-break compaction (only when exact 32-bit tie exceeds tie_q, e.g. tie at 0.0f!)
    const int32_t gt_total = B_budget - tie_q;
    if (tid == 0) { sh_cnt_out = 0u; sh_cnt_eq = 0; }
    __syncthreads();
    for (int base = 0; base < max_blk; base += 256) {
        const int b = base + tid;
        bool is_gt = false, is_eq = false;
        if (b < max_blk) {
            uint32_t k = qsa_float_to_sortable_u32(__ldg(srow + b));
            is_gt = (k > thresh);
            is_eq = (k == thresh);
        }
        if (is_gt) {
            uint32_t dst = atomicAdd(&sh_cnt_out, 1u);
            if (dst < static_cast<uint32_t>(gt_total)) sh_win_id[dst] = b;
        }
        if (sh_cnt_eq < tie_q) {
            unsigned m_eq = __ballot_sync(0xffffffffu, is_eq);
            int l_eq = __popc(m_eq & ((1u << lane) - 1u));
            if (lane == 31) sh_warp_b[warp] = l_eq + (is_eq ? 1 : 0);
            __syncthreads();
            if (tid == 0) {
                int oe = sh_cnt_eq;
                #pragma unroll
                for (int w = 0; w < 8; ++w) { int ce = sh_warp_b[w]; sh_warp_b[w] = oe; oe += ce; }
                sh_cnt_eq = oe;
            }
            __syncthreads();
            if (is_eq) {
                int eq_rank = sh_warp_b[warp] + l_eq;
                if (eq_rank < tie_q) sh_win_id[gt_total + eq_rank] = b;
            }
            __syncthreads();
        }
    }
    __syncthreads();
    sort_win_ascending_and_store();
}

// ============================================================================
// Wave Z5 (VSM #2): LDG.256 / float4 11-Bit Radix + In-SMEM Candidate Top-K
//   - Replaces 4-launch 33-CTA `qsa_topk_splitk_z1` (`273.7 us/tok @ 64K`!)
//     with a 1-launch 512T/256T `LDG.256` 11-bit SMEM Radix-Histogram selector
//     (`<= 20 KB` SMEM, `0 B` spills, PDL-capable, 100% exact Top-K set +
//     deterministic lowest-block-id tie-breaking!) and a 2-launch PDL Split-K
//     11-bit Radix path for very long contexts (`256K` / `1M` at small `T`).
//   - Env toggle: `OPTC_QSA_TOPK_Z5` (default ON = 1; 0 = legacy, 2 = force 1cta 512T,
//     3 = force 1cta 256T, 4 = force 2-launch splitk).
// ============================================================================
inline int optc_qsa_topk_z5_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_QSA_TOPK_Z5");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        return std::atoi(v);
    }();
    return mode;
}

struct alignas(32) z5_f32x8_t {
    float4 a;
    float4 b;
};

__device__ __forceinline__ z5_f32x8_t z5_ldg256_f32x8(const void* __restrict__ ptr) {
    z5_f32x8_t out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.v4.u64 {%0, %1, %2, %3}, [%4];"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3)
                 : "l"(ptr));
    out.a.x = __uint_as_float(static_cast<uint32_t>(r0));
    out.a.y = __uint_as_float(static_cast<uint32_t>(r0 >> 32));
    out.a.z = __uint_as_float(static_cast<uint32_t>(r1));
    out.a.w = __uint_as_float(static_cast<uint32_t>(r1 >> 32));
    out.b.x = __uint_as_float(static_cast<uint32_t>(r2));
    out.b.y = __uint_as_float(static_cast<uint32_t>(r2 >> 32));
    out.b.z = __uint_as_float(static_cast<uint32_t>(r3));
    out.b.w = __uint_as_float(static_cast<uint32_t>(r3 >> 32));
#else
    const float4* p4 = reinterpret_cast<const float4*>(ptr);
    out.a = __ldg(p4 + 0);
    out.b = __ldg(p4 + 1);
#endif
    return out;
}

template <int THREADS>
__device__ __forceinline__ void z5_bitonic_sort_i32_smem(int32_t* __restrict__ sh_buf, int n, int tid) {
    constexpr int N_WARPS = THREADS >> 5;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int n_pow2 = 32;
    while (n_pow2 < n) n_pow2 <<= 1;
    for (int i = n + tid; i < n_pow2; i += THREADS) sh_buf[i] = 0x7FFFFFFF;
    __syncthreads();

    const int n_chunks = n_pow2 >> 5;
    for (int c = warp; c < n_chunks; c += N_WARPS) {
        const int idx = (c << 5) | lane;
        int32_t v = sh_buf[idx];
        #pragma unroll 1
        for (int k = 2; k <= 16; k <<= 1) {
            const bool asc = ((lane & k) == 0);
            #pragma unroll 1
            for (int j = k >> 1; j >= 1; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                const bool keep_min = ((lane & j) == 0) ? asc : !asc;
                v = keep_min ? min(v, other) : max(v, other);
            }
        }
        {
            const bool asc32 = ((c & 1) == 0);
            #pragma unroll 1
            for (int j = 16; j >= 1; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                const bool keep_min = ((lane & j) == 0) ? asc32 : !asc32;
                v = keep_min ? min(v, other) : max(v, other);
            }
        }
        sh_buf[idx] = v;
    }
    __syncthreads();

    const int half_n = n_pow2 >> 1;
    #pragma unroll 1
    for (int k = 64; k <= n_pow2; k <<= 1) {
        #pragma unroll 1
        for (int j = k >> 1; j >= 32; j >>= 1) {
            for (int p = tid; p < half_n; p += THREADS) {
                const int low  = p & (j - 1);
                const int i0   = ((p - low) << 1) | low;
                const int i1   = i0 | j;
                const bool asc = ((i0 & k) == 0);
                const int32_t a = sh_buf[i0];
                const int32_t b = sh_buf[i1];
                const int32_t lo = min(a, b);
                const int32_t hi = max(a, b);
                sh_buf[i0] = asc ? lo : hi;
                sh_buf[i1] = asc ? hi : lo;
            }
            __syncthreads();
        }
        for (int c = warp; c < n_chunks; c += N_WARPS) {
            const int idx = (c << 5) | lane;
            int32_t v = sh_buf[idx];
            const bool asc = (((c << 5) & k) == 0);
            #pragma unroll 1
            for (int j = 16; j >= 1; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                const bool keep_min = ((lane & j) == 0) ? asc : !asc;
                v = keep_min ? min(v, other) : max(v, other);
            }
            sh_buf[idx] = v;
        }
        __syncthreads();
    }
}

template <int THREADS>
__device__ __forceinline__ void z5_block_prefix_u32(
    uint32_t my_cnt, uint32_t* sh_w_sum, uint32_t* sh_w_exc, int warp, int lane,
    uint32_t& my_exc
) {
    constexpr int N_WARPS = THREADS >> 5;
    uint32_t w_inc = my_cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += up;
    }
    if (lane == 31) sh_w_sum[warp] = w_inc;
    __syncthreads();
    if (warp == 0) {
        const uint32_t ws = (lane < N_WARPS) ? sh_w_sum[lane] : 0u;
        uint32_t ws_inc = ws;
        #pragma unroll
        for (int off = 1; off < N_WARPS; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, ws_inc, off);
            if (lane >= off) ws_inc += up;
        }
        if (lane < N_WARPS) sh_w_exc[lane] = ws_inc - ws;
    }
    __syncthreads();
    my_exc = sh_w_exc[warp] + (w_inc - my_cnt);
}

// In-SMEM 3 x 7-bit refinement of `cand_count <= 2048` FP32 keys sharing `target_bin` (ZERO HBM reads!)
template <int THREADS>
__device__ __forceinline__ void z5_f32_refine_smem_candidates(
    uint32_t* __restrict__ sh_cand_key,
    int32_t*  __restrict__ sh_cand_idx,
    int32_t*  __restrict__ sh_win_id,
    uint32_t* __restrict__ sh_hist7,
    uint32_t* __restrict__ sh_cnt_win,
    uint32_t* __restrict__ sh_cnt_tie,
    uint32_t& sh_pref,
    uint32_t& sh_krem,
    uint32_t& sh_eq_cnt,
    uint32_t target_bin,
    uint32_t need_rem,
    uint32_t n_cand,
    uint32_t B_u32,
    int tid, int warp, int lane
) {
    if (tid == 0) {
        sh_pref = target_bin << 21;
        sh_krem = need_rem;
        sh_eq_cnt = 0u;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift     = 14 - pass * 7;
        const uint32_t mask = 0xFFFFFFFFu << (shift + 7);
        const uint32_t pref = sh_pref;

        if (tid < 128) sh_hist7[tid] = 0u;
        __syncthreads();

        for (uint32_t i = static_cast<uint32_t>(tid); i < n_cand; i += static_cast<uint32_t>(THREADS)) {
            const uint32_t key = sh_cand_key[i];
            if ((key & mask) == pref) {
                atomicAdd(&sh_hist7[(key >> shift) & 0x7Fu], 1u);
            }
        }
        __syncthreads();

        if (warp == 0) {
            const int dbase = lane * 4;
            const uint32_t c0 = sh_hist7[127 - (dbase + 0)];
            const uint32_t c1 = sh_hist7[127 - (dbase + 1)];
            const uint32_t c2 = sh_hist7[127 - (dbase + 2)];
            const uint32_t c3 = sh_hist7[127 - (dbase + 3)];
            const uint32_t s4 = c0 + c1 + c2 + c3;
            uint32_t inc4 = s4;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t u = __shfl_up_sync(0xffffffffu, inc4, o);
                if (lane >= o) inc4 += u;
            }
            const uint32_t exc4 = inc4 - s4;
            const uint32_t krem = sh_krem;
            if (exc4 < krem && inc4 >= krem) {
                uint32_t b7, acc_b, cnt_b;
                if (exc4 + c0 >= krem) {
                    b7 = static_cast<uint32_t>(127 - (dbase + 0)); acc_b = exc4; cnt_b = c0;
                } else if (exc4 + c0 + c1 >= krem) {
                    b7 = static_cast<uint32_t>(127 - (dbase + 1)); acc_b = exc4 + c0; cnt_b = c1;
                } else if (exc4 + c0 + c1 + c2 >= krem) {
                    b7 = static_cast<uint32_t>(127 - (dbase + 2)); acc_b = exc4 + c0 + c1; cnt_b = c2;
                } else {
                    b7 = static_cast<uint32_t>(127 - (dbase + 3)); acc_b = exc4 + c0 + c1 + c2; cnt_b = c3;
                }
                sh_pref = pref | (b7 << shift);
                sh_krem = krem - acc_b;
                if (pass == 2) sh_eq_cnt = cnt_b;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh   = sh_pref;
    const uint32_t eq_need  = sh_krem;
    const uint32_t eq_total = sh_eq_cnt;
    const bool exact_eq     = (eq_total == eq_need);

    if (tid == 0) *sh_cnt_tie = 0u;
    __syncthreads();

    const uint32_t n_loop = (n_cand + static_cast<uint32_t>(THREADS) - 1u) & ~(static_cast<uint32_t>(THREADS) - 1u);
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_loop; i += static_cast<uint32_t>(THREADS)) {
        bool is_win = false;
        bool is_tie = false;
        int32_t b   = 0;
        if (i < n_cand) {
            const uint32_t key = sh_cand_key[i];
            b = sh_cand_idx[i];
            if (key > thresh || (exact_eq && key == thresh)) is_win = true;
            else if (key == thresh) is_tie = true;
        }
        const unsigned mw = __ballot_sync(0xffffffffu, is_win);
        if (mw) {
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(sh_cnt_win, static_cast<uint32_t>(__popc(mw)));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (is_win) {
                const uint32_t wp = base + static_cast<uint32_t>(__popc(mw & ((1u << lane) - 1u)));
                if (wp < B_u32) sh_win_id[wp] = b;
            }
        }
        if (!exact_eq) {
            const unsigned mt = __ballot_sync(0xffffffffu, is_tie);
            if (mt) {
                uint32_t base = 0u;
                if (lane == 0) base = atomicAdd(sh_cnt_tie, static_cast<uint32_t>(__popc(mt)));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_tie) {
                    const uint32_t tp = base + static_cast<uint32_t>(__popc(mt & ((1u << lane) - 1u)));
                    if (tp < 2048u) sh_cand_key[tp] = static_cast<uint32_t>(b);
                }
            }
        }
    }
    __syncthreads();

    if (!exact_eq && eq_need > 0u) {
        const uint32_t n_tie = min(*sh_cnt_tie, 2048u);
        int32_t* tie_buf = reinterpret_cast<int32_t*>(sh_cand_key);
        z5_bitonic_sort_i32_smem<THREADS>(tie_buf, static_cast<int>(n_tie), tid);
        const uint32_t base_out = *sh_cnt_win;
        for (uint32_t i = static_cast<uint32_t>(tid); i < eq_need && i < n_tie; i += static_cast<uint32_t>(THREADS)) {
            if (base_out + i < B_u32) sh_win_id[base_out + i] = tie_buf[i];
        }
        __syncthreads();
    }
}

// Exact overflow fallback when >2048 elements share the same 11-bit target_bin (e.g., all-equal scores).
template <int THREADS>
__device__ __forceinline__ void z5_f32_overflow_fallback(
    const float* __restrict__ srow,
    int max_blk,
    uint32_t target_bin,
    uint32_t need_rem,
    uint32_t B_u32,
    int32_t*  __restrict__ sh_win_id,
    uint32_t* __restrict__ sh_hist7,
    uint32_t* __restrict__ sh_w_sum,
    uint32_t* __restrict__ sh_w_exc,
    uint32_t* __restrict__ sh_cnt_win,
    uint32_t& sh_pref,
    uint32_t& sh_krem,
    int tid, int warp, int lane
) {
    if (tid == 0) {
        sh_pref = target_bin << 21;
        sh_krem = need_rem;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift     = 14 - pass * 7;
        const uint32_t mask = 0xFFFFFFFFu << (shift + 7);
        const uint32_t pref = sh_pref;

        if (tid < 128) sh_hist7[tid] = 0u;
        __syncthreads();

        for (int b = tid; b < max_blk; b += THREADS) {
            const uint32_t key = qsa_float_to_sortable_u32(__ldg(srow + b));
            if ((key & mask) == pref) atomicAdd(&sh_hist7[(key >> shift) & 0x7Fu], 1u);
        }
        __syncthreads();

        if (warp == 0) {
            const int dbase = lane * 4;
            const uint32_t c0 = sh_hist7[127 - (dbase + 0)];
            const uint32_t c1 = sh_hist7[127 - (dbase + 1)];
            const uint32_t c2 = sh_hist7[127 - (dbase + 2)];
            const uint32_t c3 = sh_hist7[127 - (dbase + 3)];
            const uint32_t s4 = c0 + c1 + c2 + c3;
            uint32_t inc4 = s4;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t u = __shfl_up_sync(0xffffffffu, inc4, o);
                if (lane >= o) inc4 += u;
            }
            const uint32_t exc4 = inc4 - s4;
            const uint32_t krem = sh_krem;
            if (exc4 < krem && inc4 >= krem) {
                uint32_t b7, acc_b;
                if (exc4 + c0 >= krem) {
                    b7 = static_cast<uint32_t>(127 - (dbase + 0)); acc_b = exc4;
                } else if (exc4 + c0 + c1 >= krem) {
                    b7 = static_cast<uint32_t>(127 - (dbase + 1)); acc_b = exc4 + c0;
                } else if (exc4 + c0 + c1 + c2 >= krem) {
                    b7 = static_cast<uint32_t>(127 - (dbase + 2)); acc_b = exc4 + c0 + c1;
                } else {
                    b7 = static_cast<uint32_t>(127 - (dbase + 3)); acc_b = exc4 + c0 + c1 + c2;
                }
                sh_pref = pref | (b7 << shift);
                sh_krem = krem - acc_b;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh  = sh_pref;
    const uint32_t eq_need = sh_krem;
    const uint32_t gt_tot  = B_u32 - eq_need;
    if (tid == 0) *sh_cnt_win = 0u;
    __syncthreads();

    uint32_t eq_seen = 0u;
    for (int base = 0; base < max_blk; base += THREADS) {
        const int b = base + tid;
        bool is_gt = false, is_eq = false;
        if (b < max_blk) {
            const uint32_t k = qsa_float_to_sortable_u32(__ldg(srow + b));
            is_gt = (k > thresh);
            is_eq = (k == thresh);
        }
        const unsigned mg = __ballot_sync(0xffffffffu, is_gt);
        if (mg) {
            uint32_t wbase = 0u;
            if (lane == 0) wbase = atomicAdd(sh_cnt_win, static_cast<uint32_t>(__popc(mg)));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (is_gt) {
                const uint32_t wp = wbase + static_cast<uint32_t>(__popc(mg & ((1u << lane) - 1u)));
                if (wp < gt_tot) sh_win_id[wp] = b;
            }
        }
        if (eq_seen < eq_need) {
            uint32_t eq_exc = 0u;
            z5_block_prefix_u32<THREADS>(is_eq ? 1u : 0u, sh_w_sum, sh_w_exc, warp, lane, eq_exc);
            const uint32_t blk_eq = sh_w_exc[(THREADS >> 5) - 1] + sh_w_sum[(THREADS >> 5) - 1];
            if (is_eq) {
                const uint32_t ep = eq_seen + eq_exc;
                if (ep < eq_need) sh_win_id[gt_tot + ep] = b;
            }
            eq_seen += blk_eq;
            __syncthreads();
        }
    }
    __syncthreads();
}

// 1-Launch Single-CTA LDG.256 11-Bit Radix Top-K for FP32 scores (`<= 20 KB` SMEM, 0 B spills, PDL-enabled!)
template <int THREADS, bool USE_PDL>
static __global__ void __launch_bounds__(THREADS, (THREADS == 512) ? 2 : 4)
qsa_topk_f32_z5_radix11_1cta_kernel(
    const float*   __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t*       __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget
) {
    static_assert(THREADS == 256 || THREADS == 512, "THREADS must be 256 or 512");
    constexpr int N_WARPS    = THREADS >> 5;
    constexpr int kBins11    = 2048;
    constexpr int kBinsPerTh = kBins11 / THREADS; // 8 (256T) or 4 (512T)

    union alignas(16) Z5Union {
        uint32_t hist11[2][kBins11]; // 16,384 B (2 banks x 2048 x u32 -> 2x less atomic contention!)
        struct {
            uint32_t key[2048];      //  8,192 B
            int32_t  idx[2048];      //  8,192 B -> 16,384 B total
        } cand;
    };
    __shared__ alignas(16) Z5Union  sh_u;
    __shared__ alignas(16) int32_t  sh_win_id[512]; // 2,048 B
    __shared__ alignas(16) uint32_t sh_hist7[128];  //   512 B
    __shared__ uint32_t sh_w_sum[N_WARPS];
    __shared__ uint32_t sh_w_exc[N_WARPS];
    __shared__ uint32_t sh_target_bin;
    __shared__ uint32_t sh_cand_cnt;
    __shared__ uint32_t sh_need_rem;
    __shared__ uint32_t sh_cnt_win;
    __shared__ uint32_t sh_cnt_cand;
    __shared__ uint32_t sh_pref;
    __shared__ uint32_t sh_krem;
    __shared__ uint32_t sh_eq_cnt;

    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (t >= T) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    // Overlap SMEM histogram zeroing with predecessor tail before PDL wait!
    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* h4 = reinterpret_cast<uint4*>(sh_u.hist11);
        for (int i = tid; i < 1024; i += THREADS) h4[i] = z4;
        if (tid == 0) { sh_cnt_win = 0u; sh_cnt_cand = 0u; }
    }
    if constexpr (USE_PDL) qsa_topk_z1_pdl_wait();

    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;
    if (max_blk <= B_budget) {
        qsa_topk_z1_fill_row<THREADS>(out, max_blk, B_budget, tid);
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }
    __syncthreads();

    const float* srow = scores + static_cast<size_t>(t) * n_blocks;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(srow);
    const int lead     = min(max_blk, static_cast<int>((8u - ((addr >> 2) & 7u)) & 7u));
    const int rem_blk  = max_blk - lead;
    const int n8_tot   = rem_blk >> 3;
    const int tail_beg = lead + (n8_tot << 3);
    const z5_f32x8_t* p8 = reinterpret_cast<const z5_f32x8_t*>(srow + lead);
    uint32_t* const sh_bank = sh_u.hist11[warp & 1];

    // Pass 1: 32B-peeled LDG.256 -> 2-banked 11-bit SMEM histogram with zero-score fast-path!
    uint32_t my_zeros = 0u;
    auto hist_f32 = [&](float v) {
        if (v == 0.0f) {
            ++my_zeros;
        } else {
            atomicAdd(&sh_bank[qsa_float_to_sortable_u32(v) >> 21], 1u);
        }
    };
    if (tid < lead) hist_f32(__ldg(srow + tid));
    for (int i8 = tid; i8 < n8_tot; i8 += THREADS) {
        const z5_f32x8_t v = z5_ldg256_f32x8(p8 + i8);
        hist_f32(v.a.x); hist_f32(v.a.y); hist_f32(v.a.z); hist_f32(v.a.w);
        hist_f32(v.b.x); hist_f32(v.b.y); hist_f32(v.b.z); hist_f32(v.b.w);
    }
    if (tail_beg + tid < max_blk) hist_f32(__ldg(srow + tail_beg + tid));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) my_zeros += __shfl_down_sync(0xffffffffu, my_zeros, o);
    if (lane == 0 && my_zeros != 0u) atomicAdd(&sh_bank[1024], my_zeros);
    __syncthreads();

    // Parallel descending 2048-bin suffix scan (~25 cycles!)
    const int desc_base = tid * kBinsPerTh;
    uint32_t th_sum = 0u;
    uint32_t c_loc[kBinsPerTh];
    #pragma unroll
    for (int j = 0; j < kBinsPerTh; ++j) {
        const int bin = 2047 - (desc_base + j);
        const uint32_t c = sh_u.hist11[0][bin] + sh_u.hist11[1][bin];
        c_loc[j] = c;
        th_sum += c;
    }
    uint32_t excl_before = 0u;
    z5_block_prefix_u32<THREADS>(th_sum, sh_w_sum, sh_w_exc, warp, lane, excl_before);
    const uint32_t B_u32 = static_cast<uint32_t>(B_budget);
    if (excl_before < B_u32 && excl_before + th_sum >= B_u32) {
        uint32_t acc = excl_before;
        #pragma unroll
        for (int j = 0; j < kBinsPerTh; ++j) {
            const uint32_t c = c_loc[j];
            if (acc + c >= B_u32) {
                sh_target_bin = static_cast<uint32_t>(2047 - (desc_base + j));
                sh_cand_cnt   = c;
                sh_need_rem   = B_u32 - acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();

    const uint32_t target_bin = sh_target_bin;
    const uint32_t cand_cnt   = sh_cand_cnt;
    const uint32_t need_rem   = sh_need_rem;
    const bool exact_11       = (cand_cnt == need_rem);
    const bool compact_ok     = (!exact_11) && (cand_cnt <= 2048u);

    if (exact_11 || compact_ok) {
        auto emit_one = [&](uint32_t k, int blk_id) {
            const uint32_t b11 = k >> 21;
            if (b11 < target_bin) return;
            if (exact_11 || b11 > target_bin) {
                const uint32_t idx = atomicAdd(&sh_cnt_win, 1u);
                if (idx < B_u32) sh_win_id[idx] = blk_id;
            } else {
                const uint32_t cidx = atomicAdd(&sh_cnt_cand, 1u);
                if (cidx < 2048u) {
                    sh_u.cand.key[cidx] = k;
                    sh_u.cand.idx[cidx] = blk_id;
                }
            }
        };

        if (tid < lead) {
            emit_one(qsa_float_to_sortable_u32(__ldg(srow + tid)), tid);
        }
        for (int i8 = tid; i8 < n8_tot; i8 += THREADS) {
            const z5_f32x8_t v = z5_ldg256_f32x8(p8 + i8);
            const uint32_t k0 = qsa_float_to_sortable_u32(v.a.x);
            const uint32_t k1 = qsa_float_to_sortable_u32(v.a.y);
            const uint32_t k2 = qsa_float_to_sortable_u32(v.a.z);
            const uint32_t k3 = qsa_float_to_sortable_u32(v.a.w);
            const uint32_t k4 = qsa_float_to_sortable_u32(v.b.x);
            const uint32_t k5 = qsa_float_to_sortable_u32(v.b.y);
            const uint32_t k6 = qsa_float_to_sortable_u32(v.b.z);
            const uint32_t k7 = qsa_float_to_sortable_u32(v.b.w);
            const uint32_t m0 = max(max(k0, k1), max(k2, k3));
            const uint32_t m1 = max(max(k4, k5), max(k6, k7));
            if ((max(m0, m1) >> 21) >= target_bin) {
                const int b0 = lead + (i8 << 3);
                if ((m0 >> 21) >= target_bin) {
                    emit_one(k0, b0 + 0); emit_one(k1, b0 + 1);
                    emit_one(k2, b0 + 2); emit_one(k3, b0 + 3);
                }
                if ((m1 >> 21) >= target_bin) {
                    emit_one(k4, b0 + 4); emit_one(k5, b0 + 5);
                    emit_one(k6, b0 + 6); emit_one(k7, b0 + 7);
                }
            }
        }
        if (tail_beg + tid < max_blk) {
            emit_one(qsa_float_to_sortable_u32(__ldg(srow + tail_beg + tid)), tail_beg + tid);
        }
        __syncthreads();

        if (!exact_11) {
            const uint32_t n_cand = min(sh_cnt_cand, 2048u);
            z5_f32_refine_smem_candidates<THREADS>(
                sh_u.cand.key, sh_u.cand.idx, sh_win_id, sh_hist7,
                &sh_cnt_win, &sh_cnt_cand, sh_pref, sh_krem, sh_eq_cnt,
                target_bin, need_rem, n_cand, B_u32, tid, warp, lane);
        }
    } else {
        z5_f32_overflow_fallback<THREADS>(
            srow, max_blk, target_bin, need_rem, B_u32,
            sh_win_id, sh_hist7, sh_w_sum, sh_w_exc, &sh_cnt_win,
            sh_pref, sh_krem, tid, warp, lane);
    }

    z5_bitonic_sort_i32_smem<THREADS>(sh_win_id, B_budget, tid);
    const bool vec4_ok = ((B_budget & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec4_ok) {
        const int B4 = B_budget >> 2;
        const int4* src4 = reinterpret_cast<const int4*>(sh_win_id);
        int4* dst4       = reinterpret_cast<int4*>(out);
        for (int i = tid; i < B4; i += THREADS) dst4[i] = src4[i];
    } else {
        for (int i = tid; i < B_budget; i += THREADS) out[i] = sh_win_id[i];
    }
    if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
}

// ============================================================================
// PR #64 Levers Q-5a (`OPTC_QWEN4_TOPK_SHORT_BYPASS=1`) & Q-5b (`OPTC_QWEN4_TOPK_1PASS=1`):
//   - `OPTC_QWEN4_TOPK_SHORT_BYPASS`: Bypass radix Top-K whenever `n_blocks <= B_budget`
//     (and skip QSA scoring+Top-K for eager short-context `<2K` prompts in `engine.hpp`).
//   - `OPTC_QWEN4_TOPK_1PASS`: Single-launch 1-pass sample-threshold + warp-ballot compaction
//     replacing 2-pass/3-pass/4-pass global rescans at long context (`64K..2M`), with exact
//     in-SMEM radix + ascending block-ID tie-breaking and guaranteed TVD=0 global fallback.
// ============================================================================
inline bool optc_qwen4_topk_short_bypass() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_QWEN4_TOPK_SHORT_BYPASS");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

inline bool optc_qwen4_topk_1pass() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_QWEN4_TOPK_1PASS");
        if (!v || !*v) return true; // Default ON: exact 32/16-bit sample threshold + multi-CTA radix11/hi8 fallback (TVD=0)
        while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
        char tok[16];
        int len = 0;
        while (*v && *v != ' ' && *v != '\t' && *v != '\r' && *v != '\n') {
            char c = *v++;
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (len < 15) tok[len++] = c;
            else return true;
        }
        while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
        if (*v != '\0') return true;
        tok[len] = '\0';
        auto eq_lit = [&](const char* lit) noexcept -> bool {
            int i = 0;
            while (lit[i] && i < len) {
                if (tok[i] != lit[i]) return false;
                ++i;
            }
            return lit[i] == '\0' && i == len;
        };
        if (eq_lit("0") || eq_lit("false") || eq_lit("no") || eq_lit("off")) return false;
        return true;
    }();
    return enabled;
}

inline bool optc_qwen4_topk_1pass_fp16() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_QWEN4_TOPK_1PASS_FP16");
        if (!v || !*v) return false; // Default OFF: T>=2 FP16 keeps z2_p1+z2_p2; opt-in via OPTC_QWEN4_TOPK_1PASS_FP16=1
        while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
        char tok[16];
        int len = 0;
        while (*v && *v != ' ' && *v != '\t' && *v != '\r' && *v != '\n') {
            char c = *v++;
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (len < 15) tok[len++] = c;
            else return false;
        }
        while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
        if (*v != '\0') return false;
        tok[len] = '\0';
        auto eq_lit = [&](const char* lit) noexcept -> bool {
            int i = 0;
            while (lit[i] && i < len) {
                if (tok[i] != lit[i]) return false;
                ++i;
            }
            return lit[i] == '\0' && i == len;
        };
        return eq_lit("1") || eq_lit("true") || eq_lit("yes") || eq_lit("on");
    }();
    return enabled;
}

static constexpr int kQ4Topk1PMaxT    = 32;
static constexpr int kQ4Topk1PMaxCand = 16384;
static __device__ uint32_t g_q4_1p_cand_k[kQ4Topk1PMaxT][kQ4Topk1PMaxCand]; // 2.0 MiB L2-hot
static __device__ int32_t  g_q4_1p_cand_b[kQ4Topk1PMaxT][kQ4Topk1PMaxCand]; // 2.0 MiB L2-hot
static __device__ uint32_t g_q4_1p_cnt[kQ4Topk1PMaxT];                      // 128 B self-resetting
static __device__ uint32_t g_q4_1p_eq_cnt[kQ4Topk1PMaxT];                   // 128 B self-resetting
static __device__ uint32_t g_q4_1p_ovf[kQ4Topk1PMaxT];                      // 128 B self-resetting
static __device__ uint32_t g_q4_1p_done[kQ4Topk1PMaxT];                     // 128 B self-resetting
static __device__ uint32_t g_q4_1p_fb_need[kQ4Topk1PMaxT];                  // 128 B multi-CTA fallback trigger
static __device__ uint32_t g_q4_1p_fb_hist[kQ4Topk1PMaxT][2048];            // 256 KiB multi-CTA fallback hist
static __device__ uint32_t g_q4_1p_fb_done[kQ4Topk1PMaxT];                  // 128 B fallback turnstile
static __device__ uint32_t g_q4_1p_fb_meta[kQ4Topk1PMaxT][4];               // 512 B {t_top, rem1, gt_cnt, eq_cnt}
static __device__ int32_t  g_q4_1p_fb_win_b[kQ4Topk1PMaxT][512];            // 64 KiB strict top-bin winners
static __device__ uint32_t g_q4_1p_fb_win_cnt[kQ4Topk1PMaxT];               // 128 B strict top-bin winner count

__device__ __forceinline__ uint32_t q4_1p_atom_acqrel_add_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(ptr, val);
#endif
}

__device__ __forceinline__ uint32_t q4_1p_ld_cg_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t q4_1p_ld_cg_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

// 1-Pass Exact-Sample-Threshold + Warp-Ballot Exact Top-B Selector for FP32 scores (`n_blocks > 32768`, TVD=0)
//   - Phase 0 computes the exact 32-bit FP32 sample order statistic (11+11+10-bit radix over 2048 register-cached
//     strided samples) instead of a 2-mantissa-bit coarse bin, eliminating >=256K candidate buffer overflow.
//   - Separates `k > tau_exact` from `k == tau_exact` so tie plateaus never overflow `g_q4_1p_cand_k/b`.
//   - On any rare overflow/underflow, triggers PDL-chained multi-CTA `radix11` fallback (no 1-CTA serial scan).
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 3) qsa_topk_f32_qwen4_1pass_kernel(
    const float*   __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t*       __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S
) {
    const int s = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || s >= S) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;
    if (max_blk <= B_budget) {
        if (s == 0) {
            for (int i = tid; i < B_budget; i += 256) out[i] = (i < max_blk) ? i : max_blk;
            if (tid == 0) g_q4_1p_fb_need[t] = 0u;
        }
        if constexpr (USE_PDL) {
            __threadfence();
            __syncthreads();
            qsa_topk_z1_pdl_trigger();
        }
        return;
    }

    const float* srow = scores + static_cast<size_t>(t) * n_blocks;
    constexpr int kBins11 = 2048;

    union alignas(16) Q4F32Sh {
        uint32_t hist11[kBins11]; // 8,192 B
        struct {
            uint32_t loc_k[512];  // 2,048 B
            int32_t  loc_b[512];  // 2,048 B
            int32_t  tie[1024];   // 4,096 B
        } buf;
    };
    __shared__ alignas(16) Q4F32Sh  sh_u;
    __shared__ alignas(16) int32_t  sh_win_id[512]; // 2,048 B
    __shared__ alignas(16) uint32_t sh_hist7[128];  //   512 B
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_loc_cnt;
    __shared__ uint32_t sh_tau_pref;
    __shared__ uint32_t sh_tau_rem;
    __shared__ uint32_t sh_flush_base;
    __shared__ uint32_t sh_cnt_win;
    __shared__ uint32_t sh_cnt_tie;
    __shared__ uint32_t sh_pref;
    __shared__ uint32_t sh_krem;
    __shared__ uint32_t sh_eq_cnt;
    __shared__ int      sh_is_last;

    // Phase 0: Deterministic 2048-point strided sample -> EXACT 32-bit FP32 order statistic `tau_exact`
    // (11+11+10-bit radix over 8 register-cached samples/thread; identical across all S CTAs -> 0 global sync!)
    uint32_t samp[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int si = tid + r * 256;
        const int bi = static_cast<int>((static_cast<uint64_t>(si) * static_cast<uint64_t>(max_blk)) >> 11);
        samp[r] = qsa_float_to_sortable_u32(__ldg(srow + bi));
    }

    const float mu_samp = (2048.0f * static_cast<float>(B_budget)) / static_cast<float>(max_blk);
    const uint32_t r_samp = static_cast<uint32_t>(
        min(2047, max(16, static_cast<int>(mu_samp + 6.5f * sqrtf(mu_samp + 1.0f) + 6.0f))));

    for (int i = tid; i < kBins11; i += 256) sh_u.hist11[i] = 0u;
    if (tid == 0) { sh_tau_pref = 0u; sh_tau_rem = r_samp; }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 8; ++r) atomicAdd(&sh_u.hist11[samp[r] >> 21], 1u);
    __syncthreads();
    {
        const int dbase = tid * 8;
        uint32_t c[8];
        uint32_t s8 = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            c[j] = sh_u.hist11[(kBins11 - 1) - (dbase + j)];
            s8 += c[j];
        }
        uint32_t exc = 0u;
        z5_block_prefix_u32<256>(s8, sh_w_sum, sh_w_exc, warp, lane, exc);
        if (exc < r_samp && exc + s8 >= r_samp) {
            uint32_t run = exc;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (run + c[j] >= r_samp) {
                    sh_tau_pref = static_cast<uint32_t>((kBins11 - 1) - (dbase + j)) << 21;
                    sh_tau_rem  = r_samp - run;
                    break;
                }
                run += c[j];
            }
        }
    }
    __syncthreads();

    // Pass 0b: middle 11 bits [20..10] -> 22-bit precision (13 mantissa bits)
    {
        const uint32_t pref0 = sh_tau_pref;
        const uint32_t rem0  = sh_tau_rem;
        for (int i = tid; i < kBins11; i += 256) sh_u.hist11[i] = 0u;
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if ((samp[r] & 0xFFE00000u) == pref0) {
                atomicAdd(&sh_u.hist11[(samp[r] >> 10) & 0x7FFu], 1u);
            }
        }
        __syncthreads();
        const int dbase = tid * 8;
        uint32_t c[8];
        uint32_t s8 = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            c[j] = sh_u.hist11[(kBins11 - 1) - (dbase + j)];
            s8 += c[j];
        }
        uint32_t exc = 0u;
        z5_block_prefix_u32<256>(s8, sh_w_sum, sh_w_exc, warp, lane, exc);
        if (exc < rem0 && exc + s8 >= rem0) {
            uint32_t run = exc;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (run + c[j] >= rem0) {
                    sh_tau_pref = pref0 | (static_cast<uint32_t>((kBins11 - 1) - (dbase + j)) << 10);
                    sh_tau_rem  = rem0 - run;
                    break;
                }
                run += c[j];
            }
        }
    }
    __syncthreads();

    // Pass 0c: low 10 bits [9..0] -> EXACT 32-bit FP32 sample order statistic!
    {
        const uint32_t pref1 = sh_tau_pref;
        const uint32_t rem1  = sh_tau_rem;
        for (int i = tid; i < 1024; i += 256) sh_u.hist11[i] = 0u;
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if ((samp[r] & 0xFFFFFC00u) == pref1) {
                atomicAdd(&sh_u.hist11[samp[r] & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        const int dbase = tid * 4;
        uint32_t c[4];
        uint32_t s4 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            c[j] = sh_u.hist11[1023 - (dbase + j)];
            s4 += c[j];
        }
        uint32_t exc = 0u;
        z5_block_prefix_u32<256>(s4, sh_w_sum, sh_w_exc, warp, lane, exc);
        if (exc < rem1 && exc + s4 >= rem1) {
            uint32_t run = exc;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (run + c[j] >= rem1) {
                    sh_tau_pref = pref1 | static_cast<uint32_t>(1023 - (dbase + j));
                    break;
                }
                run += c[j];
            }
        }
    }
    __syncthreads();
    const uint32_t tau_exact = sh_tau_pref;

    // Phase 1: 1-Pass LDG.256 Scan over slice [beg_s, end_s) + Warp-Ballot CTA-local staging
    // Stores ONLY strictly greater (`k > tau_exact`); counts ties (`k == tau_exact`) separately!
    if (tid == 0) sh_loc_cnt = 0u;
    __syncthreads();
    uint32_t my_eq = 0u;

    auto flush_local = [&]() {
        const uint32_t raw_n = sh_loc_cnt;
        if (raw_n == 0u) return;
        const uint32_t n = min(raw_n, 512u);
        if (tid == 0) {
            if (raw_n > 512u) atomicExch(&g_q4_1p_ovf[t], 1u);
            const uint32_t base = atomicAdd(&g_q4_1p_cnt[t], n);
            sh_flush_base = base;
            if (base + n > static_cast<uint32_t>(kQ4Topk1PMaxCand)) {
                atomicExch(&g_q4_1p_ovf[t], 1u);
            }
        }
        __syncthreads();
        const uint32_t base = sh_flush_base;
        if (base + n <= static_cast<uint32_t>(kQ4Topk1PMaxCand)) {
            for (uint32_t i = static_cast<uint32_t>(tid); i < n; i += 256u) {
                g_q4_1p_cand_k[t][base + i] = sh_u.buf.loc_k[i];
                g_q4_1p_cand_b[t][base + i] = sh_u.buf.loc_b[i];
            }
        }
        __syncthreads();
        if (tid == 0) sh_loc_cnt = 0u;
        __syncthreads();
    };

    auto push_cand = [&](bool hit, uint32_t k, int32_t b) {
        const unsigned m = __ballot_sync(0xffffffffu, hit);
        if (m) {
            uint32_t wbase = 0u;
            if (lane == 0) wbase = atomicAdd(&sh_loc_cnt, static_cast<uint32_t>(__popc(m)));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (hit) {
                const uint32_t pos = wbase + static_cast<uint32_t>(__popc(m & ((1u << lane) - 1u)));
                if (pos < 512u) {
                    sh_u.buf.loc_k[pos] = k;
                    sh_u.buf.loc_b[pos] = b;
                } else {
                    atomicExch(&g_q4_1p_ovf[t], 1u);
                }
            }
        }
    };

    const int chunk = (max_blk + S - 1) / S;
    const int beg_s = min(max_blk, s * chunk);
    const int end_s = min(max_blk, beg_s + chunk);
    const uintptr_t srow_addr = reinterpret_cast<uintptr_t>(srow);
    const bool aligned4 = ((srow_addr & 3u) == 0u);
    const int lead_f32 = aligned4 ? static_cast<int>(((32u - (srow_addr & 31u)) & 31u) >> 2) : 0;
    const int aligned_beg = aligned4
        ? (lead_f32 + (((max(beg_s, lead_f32) - lead_f32) + 7) & ~7))
        : end_s;
    const int aligned_end = aligned4
        ? ((end_s >= lead_f32) ? (lead_f32 + ((end_s - lead_f32) & ~7)) : lead_f32)
        : end_s;

    const int head_end = min(end_s, aligned_beg);
    for (int b0 = beg_s; b0 < head_end; b0 += 256) {
        const int b = b0 + tid;
        uint32_t k = 0u;
        bool hit = false;
        if (b < head_end) {
            k = qsa_float_to_sortable_u32(__ldg(srow + b));
            if (k > tau_exact) hit = true;
            else if (k == tau_exact) ++my_eq;
        }
        push_cand(hit, k, b);
        __syncthreads();
        if (sh_loc_cnt >= 256u) flush_local();
    }

    const int n8_beg = aligned4 ? ((aligned_beg - lead_f32) >> 3) : 0;
    const int n8_end = aligned4 ? ((aligned_end - lead_f32) >> 3) : 0;
    const z5_f32x8_t* p8 = reinterpret_cast<const z5_f32x8_t*>(srow + lead_f32);
    for (int i8_base = n8_beg; i8_base < n8_end; i8_base += 256) {
        const int i8 = i8_base + tid;
        uint32_t ks[8];
        uint32_t mx = 0u;
        const bool valid = (i8 < n8_end);
        if (valid) {
            const z5_f32x8_t v = z5_ldg256_f32x8(p8 + i8);
            ks[0] = qsa_float_to_sortable_u32(v.a.x); mx = max(mx, ks[0]);
            ks[1] = qsa_float_to_sortable_u32(v.a.y); mx = max(mx, ks[1]);
            ks[2] = qsa_float_to_sortable_u32(v.a.z); mx = max(mx, ks[2]);
            ks[3] = qsa_float_to_sortable_u32(v.a.w); mx = max(mx, ks[3]);
            ks[4] = qsa_float_to_sortable_u32(v.b.x); mx = max(mx, ks[4]);
            ks[5] = qsa_float_to_sortable_u32(v.b.y); mx = max(mx, ks[5]);
            ks[6] = qsa_float_to_sortable_u32(v.b.z); mx = max(mx, ks[6]);
            ks[7] = qsa_float_to_sortable_u32(v.b.w); mx = max(mx, ks[7]);
        }
        if (__any_sync(0xffffffffu, valid && (mx >= tau_exact))) {
            const int b0 = lead_f32 + (i8 << 3);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bool is_gt = valid && (ks[j] > tau_exact);
                if (valid && (ks[j] == tau_exact)) ++my_eq;
                push_cand(is_gt, ks[j], b0 + j);
            }
        }
        __syncthreads();
        if (sh_loc_cnt >= 256u) flush_local();
    }

    for (int b0 = max(beg_s, max(aligned_beg, aligned_end)); b0 < end_s; b0 += 256) {
        const int b = b0 + tid;
        uint32_t k = 0u;
        bool hit = false;
        if (b < end_s) {
            k = qsa_float_to_sortable_u32(__ldg(srow + b));
            if (k > tau_exact) hit = true;
            else if (k == tau_exact) ++my_eq;
        }
        push_cand(hit, k, b);
        __syncthreads();
        if (sh_loc_cnt >= 256u) flush_local();
    }
    __syncthreads();
    flush_local();

    // Reduce CTA tie count into `g_q4_1p_eq_cnt[t]` (1 global atomic per CTA only if >0!)
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) my_eq += __shfl_down_sync(0xffffffffu, my_eq, o);
    if (lane == 0) sh_w_sum[warp] = my_eq;
    __syncthreads();
    if (tid == 0) {
        uint32_t cta_eq = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) cta_eq += sh_w_sum[w];
        if (cta_eq > 0u) atomicAdd(&g_q4_1p_eq_cnt[t], cta_eq);
    }
    __syncthreads();

    // Phase 2: Self-resetting `atom.acq_rel.gpu` turnstile
    if (tid == 0) {
        const uint32_t prev = q4_1p_atom_acqrel_add_u32(&g_q4_1p_done[t], 1u);
        sh_is_last = (prev + 1u == static_cast<uint32_t>(S)) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    const uint32_t total_cand = q4_1p_ld_cg_u32(&g_q4_1p_cnt[t]);
    const uint32_t eq_tot     = q4_1p_ld_cg_u32(&g_q4_1p_eq_cnt[t]);
    const uint32_t ovf        = q4_1p_ld_cg_u32(&g_q4_1p_ovf[t]);
    __syncthreads();
    if (tid == 0) {
        g_q4_1p_cnt[t]    = 0u;
        g_q4_1p_eq_cnt[t] = 0u;
        g_q4_1p_ovf[t]    = 0u;
        g_q4_1p_done[t]   = 0u;
    }

    const uint32_t B_u32 = static_cast<uint32_t>(B_budget);

    if (ovf == 0u && total_cand >= B_u32 && total_cand <= static_cast<uint32_t>(kQ4Topk1PMaxCand)) {
        // Fast Exact Path A: 4-pass radix (11+7+7+7 bits) on L2-hot candidates [0..total_cand-1] -> 100% TVD=0!
        for (int i = tid; i < kBins11; i += 256) sh_u.hist11[i] = 0u;
        if (tid == 0) { sh_cnt_win = 0u; sh_cnt_tie = 0u; sh_pref = 0u; sh_krem = B_u32; sh_eq_cnt = 0u; }
        __syncthreads();

        for (uint32_t i = static_cast<uint32_t>(tid); i < total_cand; i += 256u) {
            const uint32_t k = q4_1p_ld_cg_u32(&g_q4_1p_cand_k[t][i]);
            atomicAdd(&sh_u.hist11[k >> 21], 1u);
        }
        __syncthreads();

        {
            const int dbase = tid * 8;
            uint32_t c[8];
            uint32_t s8 = 0u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                c[j] = sh_u.hist11[(kBins11 - 1) - (dbase + j)];
                s8 += c[j];
            }
            uint32_t exc = 0u;
            z5_block_prefix_u32<256>(s8, sh_w_sum, sh_w_exc, warp, lane, exc);
            if (exc < B_u32 && exc + s8 >= B_u32) {
                uint32_t run = exc;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (run + c[j] >= B_u32) {
                        sh_pref = static_cast<uint32_t>((kBins11 - 1) - (dbase + j)) << 21;
                        sh_krem = B_u32 - run;
                        break;
                    }
                    run += c[j];
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int shift     = 14 - pass * 7;
            const uint32_t mask = 0xFFFFFFFFu << (shift + 7);
            const uint32_t pref = sh_pref;
            if (tid < 128) sh_hist7[tid] = 0u;
            __syncthreads();
            for (uint32_t i = static_cast<uint32_t>(tid); i < total_cand; i += 256u) {
                const uint32_t k = q4_1p_ld_cg_u32(&g_q4_1p_cand_k[t][i]);
                if ((k & mask) == pref) atomicAdd(&sh_hist7[(k >> shift) & 0x7Fu], 1u);
            }
            __syncthreads();
            if (warp == 0) {
                const int dbase = lane * 4;
                const uint32_t c0 = sh_hist7[127 - (dbase + 0)];
                const uint32_t c1 = sh_hist7[127 - (dbase + 1)];
                const uint32_t c2 = sh_hist7[127 - (dbase + 2)];
                const uint32_t c3 = sh_hist7[127 - (dbase + 3)];
                const uint32_t s4 = c0 + c1 + c2 + c3;
                uint32_t inc4 = s4;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const uint32_t u = __shfl_up_sync(0xffffffffu, inc4, o);
                    if (lane >= o) inc4 += u;
                }
                const uint32_t exc4 = inc4 - s4;
                const uint32_t krem = sh_krem;
                if (exc4 < krem && inc4 >= krem) {
                    uint32_t b7, acc_b, cnt_b;
                    if (exc4 + c0 >= krem) { b7 = static_cast<uint32_t>(127 - (dbase + 0)); acc_b = exc4; cnt_b = c0; }
                    else if (exc4 + c0 + c1 >= krem) { b7 = static_cast<uint32_t>(127 - (dbase + 1)); acc_b = exc4 + c0; cnt_b = c1; }
                    else if (exc4 + c0 + c1 + c2 >= krem) { b7 = static_cast<uint32_t>(127 - (dbase + 2)); acc_b = exc4 + c0 + c1; cnt_b = c2; }
                    else { b7 = static_cast<uint32_t>(127 - (dbase + 3)); acc_b = exc4 + c0 + c1 + c2; cnt_b = c3; }
                    sh_pref = pref | (b7 << shift);
                    sh_krem = krem - acc_b;
                    if (pass == 2) sh_eq_cnt = cnt_b;
                }
            }
            __syncthreads();
        }

        const uint32_t thresh  = sh_pref;
        const uint32_t eq_need = sh_krem;
        const uint32_t eq_cnt  = sh_eq_cnt;
        const uint32_t gt_tot  = B_u32 - eq_need;
        const bool tie_fits_smem = (eq_cnt <= 1024u);

        for (uint32_t i = static_cast<uint32_t>(tid); i < total_cand; i += 256u) {
            const uint32_t k = q4_1p_ld_cg_u32(&g_q4_1p_cand_k[t][i]);
            if (k > thresh) {
                const int32_t b = q4_1p_ld_cg_i32(&g_q4_1p_cand_b[t][i]);
                const uint32_t pos = atomicAdd(&sh_cnt_win, 1u);
                if (pos < gt_tot) sh_win_id[pos] = b;
            } else if (k == thresh && tie_fits_smem) {
                const int32_t b = q4_1p_ld_cg_i32(&g_q4_1p_cand_b[t][i]);
                const uint32_t tpos = atomicAdd(&sh_cnt_tie, 1u);
                if (tpos < 1024u) sh_u.buf.tie[tpos] = b;
            }
        }
        __syncthreads();

        if (eq_need > 0u) {
            if (tie_fits_smem) {
                const int n_tie = static_cast<int>(min(sh_cnt_tie, 1024u));
                z5_bitonic_sort_i32_smem<256>(sh_u.buf.tie, n_tie, tid);
                for (uint32_t i = static_cast<uint32_t>(tid); i < eq_need && i < static_cast<uint32_t>(n_tie); i += 256u) {
                    sh_win_id[gt_tot + i] = sh_u.buf.tie[i];
                }
                __syncthreads();
            } else {
                uint32_t eq_seen = 0u;
                for (int base = 0; base < max_blk && eq_seen < eq_need; base += 256) {
                    const int b = base + tid;
                    const bool is_eq = (b < max_blk) && (qsa_float_to_sortable_u32(__ldg(srow + b)) == thresh);
                    uint32_t eq_exc = 0u;
                    z5_block_prefix_u32<256>(is_eq ? 1u : 0u, sh_w_sum, sh_w_exc, warp, lane, eq_exc);
                    const uint32_t blk_eq = sh_w_exc[7] + sh_w_sum[7];
                    if (is_eq) {
                        const uint32_t ep = eq_seen + eq_exc;
                        if (ep < eq_need) sh_win_id[gt_tot + ep] = b;
                    }
                    eq_seen += blk_eq;
                    __syncthreads();
                }
                __syncthreads();
            }
        }
    } else if (ovf == 0u && total_cand < B_u32 && (total_cand + eq_tot) >= B_u32) {
        // Fast Exact Path B: Exact tie-plateau boundary at `tau_exact`!
        // All `total_cand` strict winners (`k > tau_exact`) win, plus first `B_u32 - total_cand`
        // lowest-ID blocks with `k == tau_exact` (stops immediately once found!).
        for (uint32_t i = static_cast<uint32_t>(tid); i < total_cand; i += 256u) {
            sh_win_id[i] = q4_1p_ld_cg_i32(&g_q4_1p_cand_b[t][i]);
        }
        __syncthreads();
        const uint32_t eq_need = B_u32 - total_cand;
        uint32_t eq_seen = 0u;
        for (int base = 0; base < max_blk && eq_seen < eq_need; base += 256) {
            const int b = base + tid;
            const bool is_eq = (b < max_blk) && (qsa_float_to_sortable_u32(__ldg(srow + b)) == tau_exact);
            uint32_t eq_exc = 0u;
            z5_block_prefix_u32<256>(is_eq ? 1u : 0u, sh_w_sum, sh_w_exc, warp, lane, eq_exc);
            const uint32_t blk_eq = sh_w_exc[7] + sh_w_sum[7];
            if (is_eq) {
                const uint32_t ep = eq_seen + eq_exc;
                if (ep < eq_need) sh_win_id[total_cand + ep] = b;
            }
            eq_seen += blk_eq;
            __syncthreads();
        }
        __syncthreads();
    } else {
        // Rare overflow/underflow -> hand off to PDL-chained multi-CTA `radix11` fallback (ZERO 1-CTA serial scan!)
        if (tid == 0) g_q4_1p_fb_need[t] = 1u;
        __threadfence();
        __syncthreads();
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    if (tid == 0) g_q4_1p_fb_need[t] = 0u;
    z5_bitonic_sort_i32_smem<256>(sh_win_id, B_budget, tid);
    const bool vec4_ok = ((B_budget & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec4_ok) {
        const int B4 = B_budget >> 2;
        const int4* src4 = reinterpret_cast<const int4*>(sh_win_id);
        int4* dst4       = reinterpret_cast<int4*>(out);
        for (int i = tid; i < B4; i += 256) dst4[i] = src4[i];
    } else {
        for (int i = tid; i < B_budget; i += 256) out[i] = sh_win_id[i];
    }
    if constexpr (USE_PDL) {
        __threadfence();
        __syncthreads();
        qsa_topk_z1_pdl_trigger();
    }
}

// Multi-CTA `radix11` Fallback Pass 1 for FP32 (0-work instant exit when `g_q4_1p_fb_need[t] == 0u`)
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 3) qsa_topk_f32_1pass_fb_p1_kernel(
    const float*   __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int T, int n_blocks, int B_budget, int S
) {
    if constexpr (USE_PDL) qsa_topk_z1_pdl_wait();
    const int s = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || s >= S) return;
    if (q4_1p_ld_cg_u32(&g_q4_1p_fb_need[t]) == 0u) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    const float* srow = scores + static_cast<size_t>(t) * n_blocks;
    constexpr int kBins11 = 2048;

    __shared__ alignas(16) uint32_t sh_hist11[kBins11];
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ int      sh_is_last;

    for (int i = tid; i < kBins11; i += 256) sh_hist11[i] = 0u;
    __syncthreads();

    const int chunk = (max_blk + S - 1) / S;
    const int beg_s = min(max_blk, s * chunk);
    const int end_s = min(max_blk, beg_s + chunk);
    for (int b = beg_s + tid; b < end_s; b += 256) {
        atomicAdd(&sh_hist11[qsa_float_to_sortable_u32(__ldg(srow + b)) >> 21], 1u);
    }
    __syncthreads();

    for (int i = tid; i < kBins11; i += 256) {
        const uint32_t v = sh_hist11[i];
        if (v > 0u) atomicAdd(&g_q4_1p_fb_hist[t][i], v);
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = q4_1p_atom_acqrel_add_u32(&g_q4_1p_fb_done[t], 1u);
        sh_is_last = (prev + 1u == static_cast<uint32_t>(S)) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    const uint32_t B_u32 = static_cast<uint32_t>(B_budget);
    const int dbase = tid * 8;
    uint32_t c[8];
    uint32_t s8 = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = (kBins11 - 1) - (dbase + j);
        c[j] = q4_1p_ld_cg_u32(&g_q4_1p_fb_hist[t][idx]);
        g_q4_1p_fb_hist[t][idx] = 0u;
        s8 += c[j];
    }
    uint32_t exc = 0u;
    z5_block_prefix_u32<256>(s8, sh_w_sum, sh_w_exc, warp, lane, exc);
    if (exc < B_u32 && exc + s8 >= B_u32) {
        uint32_t run = exc;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (run + c[j] >= B_u32) {
                g_q4_1p_fb_meta[t][0] = static_cast<uint32_t>((kBins11 - 1) - (dbase + j));
                g_q4_1p_fb_meta[t][1] = B_u32 - run;
                break;
            }
            run += c[j];
        }
    }
    if (tid == 0) g_q4_1p_fb_done[t] = 0u;
    __threadfence();
    __syncthreads();
    if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
}

// Multi-CTA `radix11` Fallback Pass 2 for FP32 (0-work instant exit when `g_q4_1p_fb_need[t] == 0u`)
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 3) qsa_topk_f32_1pass_fb_p2_kernel(
    const float*   __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t*       __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S
) {
    if constexpr (USE_PDL) qsa_topk_z1_pdl_wait();
    const int s = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || s >= S) return;
    if (q4_1p_ld_cg_u32(&g_q4_1p_fb_need[t]) == 0u) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    const float* srow = scores + static_cast<size_t>(t) * n_blocks;
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;

    const uint32_t t_top   = q4_1p_ld_cg_u32(&g_q4_1p_fb_meta[t][0]);
    const uint32_t rem_top = q4_1p_ld_cg_u32(&g_q4_1p_fb_meta[t][1]);
    const uint32_t B_u32   = static_cast<uint32_t>(B_budget);
    const uint32_t gt_top  = B_u32 - rem_top;

    __shared__ alignas(16) int32_t  sh_win_id[512];
    __shared__ alignas(16) int32_t  sh_tie[1024];
    __shared__ alignas(16) uint32_t sh_hist7[128];
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_cnt_win;
    __shared__ uint32_t sh_cnt_tie;
    __shared__ uint32_t sh_pref;
    __shared__ uint32_t sh_krem;
    __shared__ uint32_t sh_eq_cnt;
    __shared__ int      sh_is_last;

    const int chunk = (max_blk + S - 1) / S;
    const int beg_s = min(max_blk, s * chunk);
    const int end_s = min(max_blk, beg_s + chunk);
    for (int b = beg_s + tid; b < end_s; b += 256) {
        const uint32_t k = qsa_float_to_sortable_u32(__ldg(srow + b));
        const uint32_t bin = k >> 21;
        if (bin > t_top) {
            const uint32_t wp = atomicAdd(&g_q4_1p_fb_win_cnt[t], 1u);
            if (wp < 512u) g_q4_1p_fb_win_b[t][wp] = b;
        } else if (bin == t_top) {
            const uint32_t cp = atomicAdd(&g_q4_1p_cnt[t], 1u);
            if (cp < static_cast<uint32_t>(kQ4Topk1PMaxCand)) {
                g_q4_1p_cand_k[t][cp] = k;
                g_q4_1p_cand_b[t][cp] = b;
            } else {
                atomicExch(&g_q4_1p_ovf[t], 1u);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = q4_1p_atom_acqrel_add_u32(&g_q4_1p_fb_done[t], 1u);
        sh_is_last = (prev + 1u == static_cast<uint32_t>(S)) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;

    const uint32_t cand_n = q4_1p_ld_cg_u32(&g_q4_1p_cnt[t]);
    const uint32_t ovf    = q4_1p_ld_cg_u32(&g_q4_1p_ovf[t]);
    const uint32_t win_n  = min(q4_1p_ld_cg_u32(&g_q4_1p_fb_win_cnt[t]), gt_top);
    __syncthreads();
    if (tid == 0) {
        g_q4_1p_cnt[t]        = 0u;
        g_q4_1p_ovf[t]        = 0u;
        g_q4_1p_fb_win_cnt[t] = 0u;
        g_q4_1p_fb_done[t]    = 0u;
        g_q4_1p_fb_need[t]    = 0u;
    }

    if (ovf == 0u && cand_n <= static_cast<uint32_t>(kQ4Topk1PMaxCand)) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < win_n; i += 256u) {
            sh_win_id[i] = q4_1p_ld_cg_i32(&g_q4_1p_fb_win_b[t][i]);
        }
        if (tid == 0) {
            sh_cnt_win = win_n;
            sh_cnt_tie = 0u;
            sh_pref    = t_top << 21;
            sh_krem    = rem_top;
            sh_eq_cnt  = 0u;
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int shift     = 14 - pass * 7;
            const uint32_t mask = 0xFFFFFFFFu << (shift + 7);
            const uint32_t pref = sh_pref;
            if (tid < 128) sh_hist7[tid] = 0u;
            __syncthreads();
            for (uint32_t i = static_cast<uint32_t>(tid); i < cand_n; i += 256u) {
                const uint32_t k = q4_1p_ld_cg_u32(&g_q4_1p_cand_k[t][i]);
                if ((k & mask) == pref) atomicAdd(&sh_hist7[(k >> shift) & 0x7Fu], 1u);
            }
            __syncthreads();
            if (warp == 0) {
                const int dbase = lane * 4;
                const uint32_t c0 = sh_hist7[127 - (dbase + 0)];
                const uint32_t c1 = sh_hist7[127 - (dbase + 1)];
                const uint32_t c2 = sh_hist7[127 - (dbase + 2)];
                const uint32_t c3 = sh_hist7[127 - (dbase + 3)];
                const uint32_t s4 = c0 + c1 + c2 + c3;
                uint32_t inc4 = s4;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const uint32_t u = __shfl_up_sync(0xffffffffu, inc4, o);
                    if (lane >= o) inc4 += u;
                }
                const uint32_t exc4 = inc4 - s4;
                const uint32_t krem = sh_krem;
                if (exc4 < krem && inc4 >= krem) {
                    uint32_t b7, acc_b, cnt_b;
                    if (exc4 + c0 >= krem) { b7 = static_cast<uint32_t>(127 - (dbase + 0)); acc_b = exc4; cnt_b = c0; }
                    else if (exc4 + c0 + c1 >= krem) { b7 = static_cast<uint32_t>(127 - (dbase + 1)); acc_b = exc4 + c0; cnt_b = c1; }
                    else if (exc4 + c0 + c1 + c2 >= krem) { b7 = static_cast<uint32_t>(127 - (dbase + 2)); acc_b = exc4 + c0 + c1; cnt_b = c2; }
                    else { b7 = static_cast<uint32_t>(127 - (dbase + 3)); acc_b = exc4 + c0 + c1 + c2; cnt_b = c3; }
                    sh_pref = pref | (b7 << shift);
                    sh_krem = krem - acc_b;
                    if (pass == 2) sh_eq_cnt = cnt_b;
                }
            }
            __syncthreads();
        }

        const uint32_t thresh  = sh_pref;
        const uint32_t eq_need = sh_krem;
        const uint32_t eq_cnt  = sh_eq_cnt;
        const uint32_t gt_tot  = B_u32 - eq_need;
        const bool tie_fits    = (eq_cnt <= 1024u);

        for (uint32_t i = static_cast<uint32_t>(tid); i < cand_n; i += 256u) {
            const uint32_t k = q4_1p_ld_cg_u32(&g_q4_1p_cand_k[t][i]);
            if (k > thresh) {
                const int32_t b = q4_1p_ld_cg_i32(&g_q4_1p_cand_b[t][i]);
                const uint32_t pos = atomicAdd(&sh_cnt_win, 1u);
                if (pos < gt_tot) sh_win_id[pos] = b;
            } else if (k == thresh && tie_fits) {
                const int32_t b = q4_1p_ld_cg_i32(&g_q4_1p_cand_b[t][i]);
                const uint32_t tpos = atomicAdd(&sh_cnt_tie, 1u);
                if (tpos < 1024u) sh_tie[tpos] = b;
            }
        }
        __syncthreads();

        if (eq_need > 0u) {
            if (tie_fits) {
                const int n_tie = static_cast<int>(min(sh_cnt_tie, 1024u));
                z5_bitonic_sort_i32_smem<256>(sh_tie, n_tie, tid);
                for (uint32_t i = static_cast<uint32_t>(tid); i < eq_need && i < static_cast<uint32_t>(n_tie); i += 256u) {
                    sh_win_id[gt_tot + i] = sh_tie[i];
                }
                __syncthreads();
            } else {
                uint32_t eq_seen = 0u;
                for (int base = 0; base < max_blk && eq_seen < eq_need; base += 256) {
                    const int b = base + tid;
                    const bool is_eq = (b < max_blk) && (qsa_float_to_sortable_u32(__ldg(srow + b)) == thresh);
                    uint32_t eq_exc = 0u;
                    z5_block_prefix_u32<256>(is_eq ? 1u : 0u, sh_w_sum, sh_w_exc, warp, lane, eq_exc);
                    const uint32_t blk_eq = sh_w_exc[7] + sh_w_sum[7];
                    if (is_eq) {
                        const uint32_t ep = eq_seen + eq_exc;
                        if (ep < eq_need) sh_win_id[gt_tot + ep] = b;
                    }
                    eq_seen += blk_eq;
                    __syncthreads();
                }
                __syncthreads();
            }
        }
    } else {
        // Pathological single 11-bit bin > 16384 elements: guaranteed exact TVD=0 refinement
        if (tid == 0) sh_cnt_win = 0u;
        __syncthreads();
        z5_f32_overflow_fallback<256>(
            srow, max_blk, t_top, rem_top, B_u32,
            sh_win_id, sh_hist7, sh_w_sum, sh_w_exc, &sh_cnt_win,
            sh_pref, sh_krem, tid, warp, lane);
    }

    z5_bitonic_sort_i32_smem<256>(sh_win_id, B_budget, tid);
    const bool vec4_ok = ((B_budget & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec4_ok) {
        const int B4 = B_budget >> 2;
        const int4* src4 = reinterpret_cast<const int4*>(sh_win_id);
        int4* dst4       = reinterpret_cast<int4*>(out);
        for (int i = tid; i < B4; i += 256) dst4[i] = src4[i];
    } else {
        for (int i = tid; i < B_budget; i += 256) out[i] = sh_win_id[i];
    }
}

inline void launch_qsa_indexer_topk_blocks_impl(
    const float* scores,
    const int32_t* pos_ids,
    int32_t* sparse_blocks,
    int T, int n_blocks, int B_budget,
    cudaStream_t st,
    const QsaTopkSplitKWorkspace* ws,
    bool sort_asc,
    bool canonical,
    int bypass_z1_override = -1,
    int z5_mode_override = -1
) {
    if (T <= 0 || B_budget <= 0) return;
    const int z1_bypass = (bypass_z1_override >= 0) ? bypass_z1_override : optc_qsa_topk_bypass_z1();
    if ((optc_qwen4_topk_short_bypass() || z1_bypass != 0) && n_blocks <= B_budget) {
        qsa_topk_z1_fill_trivial_kernel<<<T, 128, 0, st>>>(pos_ids, sparse_blocks, T, n_blocks, B_budget);
        return;
    }
    if (optc_qwen4_topk_1pass() && !canonical && T <= kQ4Topk1PMaxT && B_budget <= 512 && n_blocks > 32768) {
        const int max_s = max(1, n_blocks / 1024);
        const int S     = min(170, min(max_s, max(1, 340 / T)));
        const dim3 grid(static_cast<unsigned int>(S), static_cast<unsigned int>(T), 1u);
        const dim3 blk(256u, 1u, 1u);
        if (z1_bypass != 0 && qsa_topk_z1_pdl_supported()) {
            qsa_topk_f32_qwen4_1pass_kernel<true><<<grid, blk, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
            qsa_topk_z1_launch_pdl_secondary(grid, blk, st, qsa_topk_f32_1pass_fb_p1_kernel<true>,
                scores, pos_ids, T, n_blocks, B_budget, S);
            qsa_topk_z1_launch_pdl_secondary(grid, blk, st, qsa_topk_f32_1pass_fb_p2_kernel<true>,
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
        } else {
            qsa_topk_f32_qwen4_1pass_kernel<false><<<grid, blk, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
            qsa_topk_f32_1pass_fb_p1_kernel<false><<<grid, blk, 0, st>>>(
                scores, pos_ids, T, n_blocks, B_budget, S);
            qsa_topk_f32_1pass_fb_p2_kernel<false><<<grid, blk, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
        }
        return;
    }
    const int z5_mode = (z5_mode_override >= 0) ? z5_mode_override : optc_qsa_topk_z5_mode();
    // Wave Z5 FP32 11-bit Radix-Histogram selector:
    //   - For n_blocks <= 32768 (1K..128K ctx, incl. 64K = 17,408 blocks!): 1-launch 512T LDG.256 + __match_any_sync
    //     beats 4-launch qsa_topk_splitk_z1 by +55%..+68% (-255+ us/tok at 64K!).
    //   - For n_blocks > 32768 (256K..1M ctx): falls through cleanly to multi-CTA qsa_topk_splitk_z1 (0% regression!).
    if (z5_mode != 0 && !canonical && B_budget <= 512) {
        if (z5_mode == 2) {
            qsa_topk_f32_z5_radix11_1cta_kernel<512, false><<<T, 512, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
            return;
        }
        if (z5_mode == 3) {
            qsa_topk_f32_z5_radix11_1cta_kernel<256, false><<<T, 256, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
            return;
        }
        if (n_blocks <= 32768) {
            if (T <= 32) {
                qsa_topk_f32_z5_radix11_1cta_kernel<512, false><<<T, 512, 0, st>>>(
                    scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
            } else {
                qsa_topk_f32_z5_radix11_1cta_kernel<256, false><<<T, 256, 0, st>>>(
                    scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
            }
            return;
        }
    }
    // P1 Fix: When strictly ascending block IDs are required (e.g. G=8 tile-union prefill),
    // ALWAYS route through v2<true> for ALL T>=1 (including trailing chunk remainders 1<=tc<32
    // and n_blocks>8192) so split-K merge or unsorted fallback can NEVER break ascending order!
    if (sort_asc && B_budget <= 512) {
        qsa_indexer_topk_blocks_v2_kernel<true><<<T, 256, 0, st>>>(scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
        return;
    }
    if (ws == nullptr || ws->d_hist == nullptr || T > ws->max_T || B_budget > 512 || n_blocks <= 8192) {
        if (!canonical && T >= 32 && B_budget <= 512) {
            qsa_indexer_topk_blocks_v2_kernel<false><<<T, 256, 0, st>>>(scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
        } else {
            qsa_indexer_topk_blocks_kernel<false><<<T, 256, 0, st>>>(scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
        }
        return;
    }
    int S = (T <= 2) ? 64 : ((T <= 8) ? 32 : 16);
    if (S > ws->max_splits) S = ws->max_splits;
    int max_useful_S = max(1, n_blocks / 512);
    if (S > max_useful_S) S = max_useful_S;
    if (S <= 1) {
        qsa_indexer_topk_blocks_kernel<false><<<T, 256, 0, st>>>(scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
        return;
    }
    if (z1_bypass != 0 && T <= kSplitkZ1MaxT && S <= 64) {
        const dim3 gST(static_cast<unsigned int>(S), static_cast<unsigned int>(T), 1u);
        const dim3 blk(256u, 1u, 1u);
        if (qsa_topk_z1_pdl_supported()) {
            qsa_topk_splitk_z1_hist_red_kernel<1, true><<<gST, blk, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
            qsa_topk_z1_launch_pdl_secondary(gST, blk, st, qsa_topk_splitk_z1_hist_red_kernel<2, true>,
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
            qsa_topk_z1_launch_pdl_secondary(gST, blk, st, qsa_topk_splitk_z1_hist_red_kernel<3, true>,
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
            qsa_topk_z1_launch_pdl_secondary(gST, blk, st, qsa_topk_splitk_z1_ext_merge_kernel<true>,
                scores, pos_ids, ws->d_split_cnt, ws->d_cand_gt, ws->d_cand_eq, sparse_blocks,
                T, n_blocks, B_budget, S, ws->max_splits);
        } else {
            qsa_topk_splitk_z1_hist_red_kernel<1, false><<<gST, blk, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
            qsa_topk_splitk_z1_hist_red_kernel<2, false><<<gST, blk, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
            qsa_topk_splitk_z1_hist_red_kernel<3, false><<<gST, blk, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
            qsa_topk_splitk_z1_ext_merge_kernel<false><<<gST, blk, 0, st>>>(
                scores, pos_ids, ws->d_split_cnt, ws->d_cand_gt, ws->d_cand_eq, sparse_blocks,
                T, n_blocks, B_budget, S, ws->max_splits);
        }
        return;
    }
    qsa_topk_splitk_init_kernel<<<T, 256, 0, st>>>(pos_ids, sparse_blocks, ws->d_hist, ws->d_state, T, n_blocks, B_budget);
    qsa_topk_splitk_hist_kernel<1><<<dim3(S, T), 256, 0, st>>>(scores, pos_ids, ws->d_state, ws->d_hist, T, n_blocks, B_budget, S);
    qsa_topk_splitk_reduce_kernel<1><<<T, 256, 0, st>>>(pos_ids, ws->d_hist, ws->d_state, T, n_blocks, B_budget);
    qsa_topk_splitk_hist_kernel<2><<<dim3(S, T), 256, 0, st>>>(scores, pos_ids, ws->d_state, ws->d_hist, T, n_blocks, B_budget, S);
    qsa_topk_splitk_reduce_kernel<2><<<T, 256, 0, st>>>(pos_ids, ws->d_hist, ws->d_state, T, n_blocks, B_budget);
    qsa_topk_splitk_hist_kernel<3><<<dim3(S, T), 256, 0, st>>>(scores, pos_ids, ws->d_state, ws->d_hist, T, n_blocks, B_budget, S);
    qsa_topk_splitk_reduce_kernel<3><<<T, 256, 0, st>>>(pos_ids, ws->d_hist, ws->d_state, T, n_blocks, B_budget);
    qsa_topk_splitk_extract_kernel<<<dim3(S, T), 256, 0, st>>>(
        scores, pos_ids, ws->d_state, ws->d_split_cnt, ws->d_cand_gt, ws->d_cand_eq, T, n_blocks, B_budget, S, ws->max_splits);
    qsa_topk_splitk_merge_kernel<<<T, 256, 0, st>>>(
        pos_ids, ws->d_state, ws->d_split_cnt, ws->d_cand_gt, ws->d_cand_eq, sparse_blocks, T, n_blocks, B_budget, S, ws->max_splits);
}

inline void launch_qsa_indexer_topk_blocks(
    const float* scores,
    const int32_t* pos_ids,
    int32_t* sparse_blocks,
    int T, int n_blocks, int B_budget,
    cudaStream_t st = nullptr,
    const QsaTopkSplitKWorkspace* ws = nullptr,
    bool sort_asc = false,
    bool canonical = false
) {
    launch_qsa_indexer_topk_blocks_impl(
        scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, st, ws, sort_asc, canonical, -1);
}

// ============================================================================
// WT-3C3: FP16/u16 2-Pass SMEM-Compacting Exact Top-B Selector
// - Pass 1: vectorized uint4 (8 x half/load) scan into 2-banked 256-bin upper-8-bit SMEM hist
//           + O(log 32 + log 8) warp-parallel descending prefix sum (ZERO serial tid==0 scan!)
// - Pass 2: single uint4 scan collecting (hi > t_hi) directly into sh_win_id and compacting
//           (hi == t_hi) candidates (<= 2048 entries as packed (lo8 << 24 | blk_id)) into SMEM
//           while building sh_lo_hist -> resolves exact lo8 threshold & tie-break in SMEM with
//           ZERO Pass 3/4 global reads! (Exact Pass-3 overflow fallback when cnt_eq > 2048.)
// - Supports arbitrary B_budget <= 512 (256, 512, etc.) and optional strictly ascending block sort.
// ============================================================================
__device__ __forceinline__ uint16_t qsa_half_bits_to_sortable_u16(uint16_t bits) {
    if (bits == 0x8000u) bits = 0x0000u; // canonicalize -0.0 == +0.0
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000u);
}

template <bool SORT_ASC = false>
__global__ void __launch_bounds__(256, 6) qsa_indexer_topk_blocks_fp16_2pass_kernel(
    const __half* __restrict__ scores,    // [T, n_blocks] FP16
    const int32_t* __restrict__ pos_ids,  // [T]
    int32_t* __restrict__ sparse_blocks,  // [T, B_budget]
    int T, int n_blocks, int B_budget
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    const int max_blk = max(0, min(n_blocks, (pos_ids[t] >> 2) + 1));
    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;

    if (max_blk <= B_budget) {
        for (int i = tid; i < B_budget; i += 256) out[i] = (i < max_blk) ? i : max_blk;
        return;
    }

    // ~13.3 KB static SMEM -> 6 CTAs/SM (48 warps/SM = 100% occupancy on sm_120a!)
    __shared__ uint32_t sh_hist[2][256]; // 2.05 KB (2-banked hi8 hist -> 2x less atomic contention)
    __shared__ uint32_t sh_lo_hist[256]; // 1.02 KB (lo8 hist built in Pass 2)
    __shared__ int32_t  sh_win_id[512];  // 2.05 KB (selected block IDs / bitonic sort buffer)
    __shared__ uint32_t sh_cand[2048];   // 8.19 KB (packed (lo8 << 24) | (blk_id & 0xFFFFFF))
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_t_bin;
    __shared__ uint32_t sh_t_cnt;
    __shared__ int32_t  sh_above;
    __shared__ uint32_t sh_cnt_out;
    __shared__ uint32_t sh_cnt_cand;
    __shared__ uint32_t sh_cnt_eq;

    sh_hist[0][tid] = 0u;
    sh_hist[1][tid] = 0u;
    sh_lo_hist[tid] = 0u;
    if (tid == 0) {
        sh_cnt_out  = 0u;
        sh_cnt_cand = 0u;
        sh_cnt_eq   = 0u;
    }
    __syncthreads();

    const int h_bank = warp & 1;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    const int n8 = max_blk >> 3;
    const int tail = n8 << 3;
    const uint4* p8 = reinterpret_cast<const uint4*>(srow);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    // Warp-parallel O(log 32 + log 8) descending prefix sum across 256 bins (ZERO serial loop!)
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
                    if (j >= 32 || (j == 1 && k >= 32)) {
                        __syncthreads();
                    } else {
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
        }
        for (int i = tid; i < B_budget; i += 256) out[i] = sh_win_id[i];
    };

    // Pass 1: vectorized uint4 (8 x half per load) upper-8-bit histogram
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
            hist_add_hi(static_cast<uint16_t>(v.x & 0xFFFFu));
            hist_add_hi(static_cast<uint16_t>(v.x >> 16));
            hist_add_hi(static_cast<uint16_t>(v.y & 0xFFFFu));
            hist_add_hi(static_cast<uint16_t>(v.y >> 16));
            hist_add_hi(static_cast<uint16_t>(v.z & 0xFFFFu));
            hist_add_hi(static_cast<uint16_t>(v.z >> 16));
            hist_add_hi(static_cast<uint16_t>(v.w & 0xFFFFu));
            hist_add_hi(static_cast<uint16_t>(v.w >> 16));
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

    // Pass 2 Case A: exact cutoff at hi8 boundary (all hi >= t_hi fit in B_budget!)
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
                emit_ge_hi(static_cast<uint16_t>(v.x & 0xFFFFu), b0 + 0);
                emit_ge_hi(static_cast<uint16_t>(v.x >> 16),      b0 + 1);
                emit_ge_hi(static_cast<uint16_t>(v.y & 0xFFFFu), b0 + 2);
                emit_ge_hi(static_cast<uint16_t>(v.y >> 16),      b0 + 3);
                emit_ge_hi(static_cast<uint16_t>(v.z & 0xFFFFu), b0 + 4);
                emit_ge_hi(static_cast<uint16_t>(v.z >> 16),      b0 + 5);
                emit_ge_hi(static_cast<uint16_t>(v.w & 0xFFFFu), b0 + 6);
                emit_ge_hi(static_cast<uint16_t>(v.w >> 16),      b0 + 7);
            }
            if (tail + tid < max_blk) emit_ge_hi(__ldg(srow_u16 + tail + tid), tail + tid);
        } else {
            for (int b = tid; b < max_blk; b += 256) emit_ge_hi(__ldg(srow_u16 + b), b);
        }
        __syncthreads();
        sort_and_store();
        return;
    }

    // Pass 2 Case B (Primary Fast Path): cnt_eq_hi <= 2048 -> compact == t_hi into SMEM + lo8 hist!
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
                scan_p2_compact(static_cast<uint16_t>(v.x & 0xFFFFu), b0 + 0);
                scan_p2_compact(static_cast<uint16_t>(v.x >> 16),      b0 + 1);
                scan_p2_compact(static_cast<uint16_t>(v.y & 0xFFFFu), b0 + 2);
                scan_p2_compact(static_cast<uint16_t>(v.y >> 16),      b0 + 3);
                scan_p2_compact(static_cast<uint16_t>(v.z & 0xFFFFu), b0 + 4);
                scan_p2_compact(static_cast<uint16_t>(v.z >> 16),      b0 + 5);
                scan_p2_compact(static_cast<uint16_t>(v.w & 0xFFFFu), b0 + 6);
                scan_p2_compact(static_cast<uint16_t>(v.w >> 16),      b0 + 7);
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
        const uint32_t tie_q     = static_cast<uint32_t>(rem1 - gt_lo_cnt);
        const uint32_t n_cand    = min(sh_cnt_cand, 2048u);

        // Resolve exact tie-break purely in SMEM (ZERO Pass 3/4 global reads!)
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_cand; i += 256u) {
            const uint32_t entry = sh_cand[i];
            const uint32_t lo    = entry >> 24;
            const int32_t  b     = static_cast<int32_t>(entry & 0x00FFFFFFu);
            if (lo > t_lo) {
                const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
            } else if (lo == t_lo) {
                if (cnt_eq_lo == tie_q || atomicAdd(&sh_cnt_eq, 1u) < tie_q) {
                    const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
                }
            }
        }
        __syncthreads();
        sort_and_store();
        return;
    }

    // Pass 2 Case C (Rare overflow fallback when > 2048 blocks share exact same hi8 bucket, e.g. massive 0.0 tie):
    auto scan_p2_overflow = [&](uint16_t raw_bits, int blk_id) {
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
            scan_p2_overflow(static_cast<uint16_t>(v.x & 0xFFFFu), b0 + 0);
            scan_p2_overflow(static_cast<uint16_t>(v.x >> 16),      b0 + 1);
            scan_p2_overflow(static_cast<uint16_t>(v.y & 0xFFFFu), b0 + 2);
            scan_p2_overflow(static_cast<uint16_t>(v.y >> 16),      b0 + 3);
            scan_p2_overflow(static_cast<uint16_t>(v.z & 0xFFFFu), b0 + 4);
            scan_p2_overflow(static_cast<uint16_t>(v.z >> 16),      b0 + 5);
            scan_p2_overflow(static_cast<uint16_t>(v.w & 0xFFFFu), b0 + 6);
            scan_p2_overflow(static_cast<uint16_t>(v.w >> 16),      b0 + 7);
        }
        if (tail + tid < max_blk) scan_p2_overflow(__ldg(srow_u16 + tail + tid), tail + tid);
    } else {
        for (int b = tid; b < max_blk; b += 256) scan_p2_overflow(__ldg(srow_u16 + b), b);
    }
    __syncthreads();

    find_bucket_256_desc(sh_lo_hist[desc_bin], rem1);
    const uint32_t t_lo      = sh_t_bin;
    const int32_t  gt_lo_cnt = sh_above;
    const uint32_t cnt_eq_lo = sh_t_cnt;
    const uint32_t tie_q     = static_cast<uint32_t>(rem1 - gt_lo_cnt);

    auto emit_p3_overflow = [&](uint16_t raw_bits, int blk_id) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(raw_bits));
        if ((k >> 8) == t_hi) {
            const uint32_t lo = k & 0xFFu;
            if (lo > t_lo) {
                const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = blk_id;
            } else if (lo == t_lo) {
                if (cnt_eq_lo == tie_q || atomicAdd(&sh_cnt_eq, 1u) < tie_q) {
                    const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = blk_id;
                }
            }
        }
    };
    if (aligned8) {
        for (int i8 = tid; i8 < n8; i8 += 256) {
            const uint4 v = __ldg(p8 + i8);
            const int b0 = i8 << 3;
            emit_p3_overflow(static_cast<uint16_t>(v.x & 0xFFFFu), b0 + 0);
            emit_p3_overflow(static_cast<uint16_t>(v.x >> 16),      b0 + 1);
            emit_p3_overflow(static_cast<uint16_t>(v.y & 0xFFFFu), b0 + 2);
            emit_p3_overflow(static_cast<uint16_t>(v.y >> 16),      b0 + 3);
            emit_p3_overflow(static_cast<uint16_t>(v.z & 0xFFFFu), b0 + 4);
            emit_p3_overflow(static_cast<uint16_t>(v.z >> 16),      b0 + 5);
            emit_p3_overflow(static_cast<uint16_t>(v.w & 0xFFFFu), b0 + 6);
            emit_p3_overflow(static_cast<uint16_t>(v.w >> 16),      b0 + 7);
        }
        if (tail + tid < max_blk) emit_p3_overflow(__ldg(srow_u16 + tail + tid), tail + tid);
    } else {
        for (int b = tid; b < max_blk; b += 256) emit_p3_overflow(__ldg(srow_u16 + b), b);
    }
    __syncthreads();
    sort_and_store();
}

// ============================================================================
// Wave S3: Zero-Atomic Warp-Private + Multi-CTA Split-Block FP16 2-Pass Top-K
//   Eliminates BOTH bottlenecks of `qsa_indexer_topk_blocks_fp16_2pass_kernel`:
//     1. Replaces 2-bank contested `atomicAdd(&sh_hist[h_bank][hi], 1)` with
//        8-warp private `sh_hist[warp][256]` + hardware `__match_any_sync` coalescing
//        -> ZERO SMEM atomics in Pass 1!
//     2. Splits `max_blk` across `S` CTAs/token (`grid(S, T)`) for `T <= 32` long-ctx
//        decode (64K..1M+), utilizing all 170 SMs instead of 1..16 SMs!
//     3. Zero `cudaMalloc`/`cudaMemset`, 100% self-clearing static `__device__` L2 scratch
//        (641 KB << 96 MB L2), deterministic tie-break + bitonic sort -> 10x CUDA Graph diff_bits == 0!
// ============================================================================
inline int optc_qsa_topk_s3_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_QSA_TOPK_S3");
        if (!v || !*v) return 1; // 1 = auto (multi-CTA for long-ctx decode, zero-atomic single-CTA otherwise)
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        return std::atoi(v);
    }();
    return mode;
}

static constexpr int kS3TopkMaxT    = 32;
static constexpr int kS3TopkMaxCand = 4096;

static __device__ uint32_t g_s3_topk_hi_hist[kS3TopkMaxT][256];
static __device__ uint32_t g_s3_topk_lo_hist[kS3TopkMaxT][256];
static __device__ uint32_t g_s3_topk_meta[kS3TopkMaxT][8]; // [0]=t_hi [1]=gt_hi [2]=cnt_eq_hi [3]=rem1 [4]=cnt_win [5]=cnt_cand [6]=unused [7]=early_done
static __device__ int32_t  g_s3_topk_win[kS3TopkMaxT][512];
static __device__ uint32_t g_s3_topk_cand[kS3TopkMaxT][kS3TopkMaxCand];
static __device__ int32_t  g_s3_topk_tie[kS3TopkMaxT][kS3TopkMaxCand];
static __device__ uint32_t g_s3_topk_done[kS3TopkMaxT][2];

__device__ __forceinline__ void qsa_s3_bitonic_sort_i32(int32_t* buf, int n, int tid) {
    int n_pow2 = 1;
    while (n_pow2 < n) n_pow2 <<= 1;
    for (int i = n + tid; i < n_pow2; i += 256) buf[i] = 0x7FFFFFFF;
    __syncthreads();
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const int32_t ia = buf[i], ib = buf[ixj];
                    if (asc ? (ia > ib) : (ia < ib)) {
                        buf[i]   = ib;
                        buf[ixj] = ia;
                    }
                }
            }
            if (j >= 32 || (j == 1 && k >= 32)) __syncthreads();
            else __syncwarp();
        }
    }
    __syncthreads();
}

// Fast Path A: Single-CTA 4-Banked Zero-Coalesced SMEM Histogram + 8-Elem Fast-Reject Pass 2 (23.4 KB SMEM -> 4 CTAs/SM!)
template <bool SORT_ASC = false>
__global__ void __launch_bounds__(256, 4) qsa_indexer_topk_blocks_fp16_s3_single_kernel(
    const __half* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int h_bank = warp & 3;

    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;

    if (max_blk <= B_budget) {
        for (int i = tid; i < B_budget; i += 256) out[i] = (i < max_blk) ? i : max_blk;
        return;
    }

    constexpr uint32_t kSingleMaxCand = 4096u;
    // ~23.4 KB SMEM -> 4 CTAs/SM (32 warps/SM on sm_120a!)
    __shared__ uint32_t sh_hist[4][256]; // 4 KB (reused as int32_t sh_tie[1024] when tie count <= 1024!)
    __shared__ uint32_t sh_lo_hist[256]; // 1 KB
    __shared__ int32_t  sh_win_id[512];  // 2 KB
    __shared__ uint32_t sh_cand[4096];   // 16 KB (covers high-density 64K buckets without Pass 3!)
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_t_bin;
    __shared__ uint32_t sh_t_cnt;
    __shared__ int32_t  sh_above;
    __shared__ uint32_t sh_cnt_out;
    __shared__ uint32_t sh_cnt_cand;
    __shared__ uint32_t sh_cnt_tie;

    sh_hist[0][tid] = 0u;
    sh_hist[1][tid] = 0u;
    sh_hist[2][tid] = 0u;
    sh_hist[3][tid] = 0u;
    sh_lo_hist[tid] = 0u;
    if (tid == 0) { sh_cnt_out = 0u; sh_cnt_cand = 0u; sh_cnt_tie = 0u; }
    __syncthreads();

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

    // Pass 1: 4-Banked Zero-Coalesced SMEM Histogram (1-cycle __ballot_sync for +0.0f bin 128!)
    auto hist_add_hi = [&](uint16_t raw_bits, unsigned act) {
        const uint32_t hi = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(raw_bits)) >> 8;
        const bool is_z   = (hi == 128u);
        const unsigned mz = __ballot_sync(act, is_z);
        if (is_z) {
            if (lane == (__ffs(mz) - 1)) atomicAdd(&sh_hist[h_bank][128], static_cast<uint32_t>(__popc(mz)));
        } else {
            atomicAdd(&sh_hist[h_bank][hi], 1u);
        }
    };

    if (aligned8) {
        const int n8_full = n8 & ~31;
        for (int i8 = tid; i8 < n8_full; i8 += 256) {
            const uint4 v = __ldg(p8 + i8);
            hist_add_hi(static_cast<uint16_t>(v.x & 0xFFFFu), 0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.x >> 16),      0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.y & 0xFFFFu), 0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.y >> 16),      0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.z & 0xFFFFu), 0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.z >> 16),      0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.w & 0xFFFFu), 0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.w >> 16),      0xffffffffu);
        }
        for (int i8 = n8_full + tid; i8 < n8; i8 += 256) {
            const unsigned act = __activemask();
            const uint4 v = __ldg(p8 + i8);
            hist_add_hi(static_cast<uint16_t>(v.x & 0xFFFFu), act);
            hist_add_hi(static_cast<uint16_t>(v.x >> 16),      act);
            hist_add_hi(static_cast<uint16_t>(v.y & 0xFFFFu), act);
            hist_add_hi(static_cast<uint16_t>(v.y >> 16),      act);
            hist_add_hi(static_cast<uint16_t>(v.z & 0xFFFFu), act);
            hist_add_hi(static_cast<uint16_t>(v.z >> 16),      act);
            hist_add_hi(static_cast<uint16_t>(v.w & 0xFFFFu), act);
            hist_add_hi(static_cast<uint16_t>(v.w >> 16),      act);
        }
        if (tail + tid < max_blk) {
            hist_add_hi(__ldg(srow_u16 + tail + tid), __activemask());
        }
    } else {
        for (int b = tid; b < max_blk; b += 256) {
            hist_add_hi(__ldg(srow_u16 + b), __activemask());
        }
    }
    __syncthreads();

    const int desc_bin = 255 - tid;
    const uint32_t bin_tot = sh_hist[0][desc_bin] + sh_hist[1][desc_bin]
                           + sh_hist[2][desc_bin] + sh_hist[3][desc_bin];
    find_bucket_256_desc(bin_tot, B_budget);

    const uint32_t t_hi      = sh_t_bin;
    const uint32_t t_hi_lo   = t_hi << 8;
    const int32_t  gt_hi_cnt = sh_above;
    const uint32_t cnt_eq_hi = sh_t_cnt;
    const int32_t  rem1      = B_budget - gt_hi_cnt;
    const bool     exact_hi   = (cnt_eq_hi == static_cast<uint32_t>(rem1));
    const bool     compact_ok = (!exact_hi) && (cnt_eq_hi <= kSingleMaxCand);

    // Unified Fast Pass 2: 8-Element Vector Fast-Reject (`m8 < t_hi_lo` skips ALL atomics & branches!)
    auto emit_one_k = [&](uint32_t k, int blk_id) {
        const uint32_t hi = k >> 8;
        if (exact_hi) {
            if (hi >= t_hi) {
                const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = blk_id;
            }
        } else if (hi > t_hi) {
            const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
            if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = blk_id;
        } else if (hi == t_hi) {
            const uint32_t lo = k & 0xFFu;
            if (compact_ok) {
                const uint32_t cidx = atomicAdd(&sh_cnt_cand, 1u);
                if (cidx < kSingleMaxCand) sh_cand[cidx] = (lo << 24) | static_cast<uint32_t>(blk_id);
            }
            atomicAdd(&sh_lo_hist[lo], 1u);
        }
    };

    auto scan_vec8 = [&](const uint4& v, int b0) {
        const uint32_t k0 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.x & 0xFFFFu)));
        const uint32_t k1 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.x >> 16)));
        const uint32_t k2 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.y & 0xFFFFu)));
        const uint32_t k3 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.y >> 16)));
        const uint32_t k4 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.z & 0xFFFFu)));
        const uint32_t k5 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.z >> 16)));
        const uint32_t k6 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.w & 0xFFFFu)));
        const uint32_t k7 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.w >> 16)));
        const uint32_t m8 = max(max(max(k0, k1), max(k2, k3)), max(max(k4, k5), max(k6, k7)));
        if (m8 >= t_hi_lo) {
            if (k0 >= t_hi_lo) emit_one_k(k0, b0 + 0);
            if (k1 >= t_hi_lo) emit_one_k(k1, b0 + 1);
            if (k2 >= t_hi_lo) emit_one_k(k2, b0 + 2);
            if (k3 >= t_hi_lo) emit_one_k(k3, b0 + 3);
            if (k4 >= t_hi_lo) emit_one_k(k4, b0 + 4);
            if (k5 >= t_hi_lo) emit_one_k(k5, b0 + 5);
            if (k6 >= t_hi_lo) emit_one_k(k6, b0 + 6);
            if (k7 >= t_hi_lo) emit_one_k(k7, b0 + 7);
        }
    };

    if (aligned8) {
        for (int i8 = tid; i8 < n8; i8 += 256) {
            scan_vec8(__ldg(p8 + i8), i8 << 3);
        }
        if (tail + tid < max_blk) {
            const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail + tid)));
            if (k >= t_hi_lo) emit_one_k(k, tail + tid);
        }
    } else {
        for (int b = tid; b < max_blk; b += 256) {
            const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
            if (k >= t_hi_lo) emit_one_k(k, b);
        }
    }
    __syncthreads();

    if (!exact_hi) {
        find_bucket_256_desc(sh_lo_hist[desc_bin], rem1);
        const uint32_t t_lo      = sh_t_bin;
        const int32_t  gt_lo_cnt = sh_above;
        const uint32_t cnt_eq_lo = sh_t_cnt;
        const uint32_t tie_q     = static_cast<uint32_t>(rem1 - gt_lo_cnt);

        if (compact_ok && (cnt_eq_lo == tie_q || cnt_eq_lo <= 1024u)) {
            const uint32_t n_cand = min(sh_cnt_cand, kSingleMaxCand);
            int32_t* sh_tie = reinterpret_cast<int32_t*>(&sh_hist[0][0]); // 4 KB = 1024 int32_t!
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_cand; i += 256u) {
                const uint32_t entry = sh_cand[i];
                const uint32_t lo    = entry >> 24;
                const int32_t  b     = static_cast<int32_t>(entry & 0x00FFFFFFu);
                if (lo > t_lo) {
                    const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
                } else if (lo == t_lo) {
                    if (cnt_eq_lo == tie_q) {
                        const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                        if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
                    } else {
                        const uint32_t tidx = atomicAdd(&sh_cnt_tie, 1u);
                        if (tidx < 1024u) sh_tie[tidx] = b;
                    }
                }
            }
            __syncthreads();
            if (cnt_eq_lo > tie_q) {
                const int n_tie = static_cast<int>(min(sh_cnt_tie, 1024u));
                qsa_s3_bitonic_sort_i32(sh_tie, n_tie, tid);
                const uint32_t base_out = sh_cnt_out;
                for (uint32_t i = static_cast<uint32_t>(tid); i < tie_q && i < static_cast<uint32_t>(n_tie); i += 256u) {
                    if (base_out + i < static_cast<uint32_t>(B_budget)) sh_win_id[base_out + i] = sh_tie[i];
                }
                __syncthreads();
            }
        } else {
            // Pass 3 deterministic scan in chunked ascending block order (massive tie overflow > 1024)
            for (int blk0 = 0; blk0 < max_blk; blk0 += 256) {
                const int b = blk0 + tid;
                bool is_gt = false, is_eq = false;
                if (b < max_blk) {
                    const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
                    if ((k >> 8) == t_hi) {
                        const uint32_t lo = k & 0xFFu;
                        is_gt = (lo > t_lo);
                        is_eq = (lo == t_lo);
                    }
                }
                if (is_gt) {
                    const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
                }
                uint32_t e_inc = is_eq ? 1u : 0u;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    uint32_t up = __shfl_up_sync(0xffffffffu, e_inc, off);
                    if (lane >= off) e_inc += up;
                }
                if (lane == 31) sh_w_sum[warp] = e_inc;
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
                const uint32_t prev_tie = sh_cnt_tie;
                if (is_eq) {
                    const uint32_t rank = prev_tie + sh_w_exc[warp] + (e_inc - 1u);
                    if (rank < tie_q) {
                        const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                        if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
                    }
                }
                __syncthreads();
                if (tid == 255) sh_cnt_tie = prev_tie + sh_w_exc[7] + e_inc;
                __syncthreads();
            }
        }
    }

    qsa_s3_bitonic_sort_i32(sh_win_id, B_budget, tid);
    for (int i = tid; i < B_budget; i += 256) out[i] = sh_win_id[i];
}

// Fast Path B Kernel 1: Multi-CTA Split-Block Pass-1 4-Banked Zero-Coalesced Histogram (`grid(S, T)`, 256T, 6 CTAs/SM!)
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 6) qsa_topk_s3_p1_kernel(
    const __half* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S
) {
    const int s    = blockIdx.x;
    const int t    = blockIdx.y;
    if (t >= T || s >= S) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    if (max_blk <= B_budget) {
        if (s == 0) {
            qsa_topk_z1_fill_row<256>(sparse_blocks + static_cast<size_t>(t) * B_budget, max_blk, B_budget, tid);
            if (tid == 0) g_s3_topk_meta[t][7] = 1u;
        }
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    // 4.2 KB SMEM -> 6 CTAs/SM (48 warps/SM = 100% occupancy on sm_120a!)
    __shared__ uint32_t sh_hist[4][256]; // 4 KB (4-banked -> 2 warps/bank, 2x less init & sum vs 8-banked!)
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ int      sh_is_last;

    sh_hist[0][tid] = 0u;
    sh_hist[1][tid] = 0u;
    sh_hist[2][tid] = 0u;
    sh_hist[3][tid] = 0u;
    __syncthreads();

    const int h_bank = warp & 3;
    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    const int n8_tot = max_blk >> 3;
    const int tail   = n8_tot << 3;
    const uint4* p8  = reinterpret_cast<const uint4*>(srow);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    auto hist_add_hi = [&](uint16_t raw_bits, unsigned act) {
        const uint32_t hi = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(raw_bits)) >> 8;
        const bool is_z   = (hi == 128u);
        const unsigned mz = __ballot_sync(act, is_z);
        if (is_z) {
            if (lane == (__ffs(mz) - 1)) atomicAdd(&sh_hist[h_bank][128], static_cast<uint32_t>(__popc(mz)));
        } else {
            atomicAdd(&sh_hist[h_bank][hi], 1u);
        }
    };

    if (aligned8) {
        const int i8_beg  = (n8_tot * s) / S;
        const int i8_end  = (n8_tot * (s + 1)) / S;
        const int i8_cnt  = i8_end - i8_beg;
        const int i8_full = i8_beg + (i8_cnt & ~31);
        for (int i8 = i8_beg + tid; i8 < i8_full; i8 += 256) {
            const uint4 v = __ldg(p8 + i8);
            hist_add_hi(static_cast<uint16_t>(v.x & 0xFFFFu), 0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.x >> 16),      0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.y & 0xFFFFu), 0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.y >> 16),      0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.z & 0xFFFFu), 0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.z >> 16),      0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.w & 0xFFFFu), 0xffffffffu);
            hist_add_hi(static_cast<uint16_t>(v.w >> 16),      0xffffffffu);
        }
        for (int i8 = i8_full + tid; i8 < i8_end; i8 += 256) {
            const unsigned act = __activemask();
            const uint4 v = __ldg(p8 + i8);
            hist_add_hi(static_cast<uint16_t>(v.x & 0xFFFFu), act);
            hist_add_hi(static_cast<uint16_t>(v.x >> 16),      act);
            hist_add_hi(static_cast<uint16_t>(v.y & 0xFFFFu), act);
            hist_add_hi(static_cast<uint16_t>(v.y >> 16),      act);
            hist_add_hi(static_cast<uint16_t>(v.z & 0xFFFFu), act);
            hist_add_hi(static_cast<uint16_t>(v.z >> 16),      act);
            hist_add_hi(static_cast<uint16_t>(v.w & 0xFFFFu), act);
            hist_add_hi(static_cast<uint16_t>(v.w >> 16),      act);
        }
        if (s == S - 1 && (tail + tid) < max_blk) {
            hist_add_hi(__ldg(srow_u16 + tail + tid), __activemask());
        }
    } else {
        const int b_beg = (max_blk * s) / S;
        const int b_end = (max_blk * (s + 1)) / S;
        for (int b = b_beg + tid; b < b_end; b += 256) {
            hist_add_hi(__ldg(srow_u16 + b), __activemask());
        }
    }
    __syncthreads();

    const uint32_t cta_cnt = sh_hist[0][tid] + sh_hist[1][tid] + sh_hist[2][tid] + sh_hist[3][tid];
    if (cta_cnt > 0u) atomicAdd(&g_s3_topk_hi_hist[t][tid], cta_cnt);

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&g_s3_topk_done[t][0], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(S - 1)) ? 1 : 0;
        if (sh_is_last) g_s3_topk_done[t][0] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    // Last CTA: descending prefix sum across 256 bins + self-clear g_s3_topk_hi_hist!
    const int desc_bin = 255 - tid;
    const uint32_t bin_cnt = g_s3_topk_hi_hist[t][desc_bin];
    g_s3_topk_hi_hist[t][desc_bin] = 0u;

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
    if (exc < static_cast<uint32_t>(B_budget) && inc >= static_cast<uint32_t>(B_budget)) {
        g_s3_topk_meta[t][0] = static_cast<uint32_t>(desc_bin);
        g_s3_topk_meta[t][1] = exc;
        g_s3_topk_meta[t][2] = bin_cnt;
        g_s3_topk_meta[t][3] = static_cast<uint32_t>(B_budget) - exc;
        g_s3_topk_meta[t][7] = 0u;
    }
    if constexpr (USE_PDL) {
        __syncthreads();
        qsa_topk_z1_pdl_trigger();
    }
}

// Fast Path B Kernel 2: Multi-CTA Split-Block Pass-2 with 8-Elem Warp Fast-Reject (3.2 KB SMEM -> 6 CTAs/SM!)
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 6) qsa_topk_s3_p2_kernel(
    const __half* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S
) {
    const int s    = blockIdx.x;
    const int t    = blockIdx.y;
    if (t >= T || s >= S) return;
    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    if constexpr (USE_PDL) {
        if (max_blk <= B_budget) return;
        qsa_topk_z1_pdl_wait();
    }
    if (g_s3_topk_meta[t][7] != 0u) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint32_t t_hi      = g_s3_topk_meta[t][0];
    const uint32_t t_hi_lo   = t_hi << 8; // threshold in sortable u16 space (k >= t_hi_lo iff (k >> 8) >= t_hi!)
    const uint32_t cnt_eq_hi = g_s3_topk_meta[t][2];
    const uint32_t rem1      = g_s3_topk_meta[t][3];

    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    const int n8_tot = max_blk >> 3;
    const int tail   = n8_tot << 3;
    const uint4* p8  = reinterpret_cast<const uint4*>(srow);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    // ONLY 5.2 KB SMEM -> 6 CTAs/SM (48 warps/SM = 100% occupancy on sm_120a!)
    // CTA-local staging of winners & candidates reduces global atomics from ~2000 -> S (8..32)!
    __shared__ uint32_t sh_lo_loc[256];   // 1 KB
    __shared__ int32_t  sh_win_id[512];   // 2 KB (CTA-local winner staging during scan, then final sort buf!)
    __shared__ uint32_t sh_cand_loc[512]; // 2 KB (CTA-local candidate staging!)
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_t_bin;
    __shared__ uint32_t sh_t_cnt;
    __shared__ int32_t  sh_above;
    __shared__ uint32_t sh_n_win;
    __shared__ uint32_t sh_n_cand;
    __shared__ uint32_t sh_cnt_out;
    __shared__ uint32_t sh_cnt_tie;
    __shared__ uint32_t sh_loc_win;
    __shared__ uint32_t sh_loc_cand;
    __shared__ uint32_t sh_g_win_base;
    __shared__ uint32_t sh_g_cand_base;
    __shared__ int      sh_is_last;

    sh_lo_loc[tid] = 0u;
    if (tid == 0) { sh_loc_win = 0u; sh_loc_cand = 0u; }
    __syncthreads();

    const bool exact_hi   = (cnt_eq_hi == rem1);
    const bool compact_ok = (!exact_hi) && (cnt_eq_hi <= static_cast<uint32_t>(kS3TopkMaxCand));

    auto emit_one_k = [&](uint32_t k, int blk_id) {
        const uint32_t hi = k >> 8;
        if (exact_hi ? (hi >= t_hi) : (hi > t_hi)) {
            const uint32_t lidx = atomicAdd(&sh_loc_win, 1u);
            if (lidx < 512u) {
                sh_win_id[lidx] = blk_id;
            } else {
                const uint32_t idx = atomicAdd(&g_s3_topk_meta[t][4], 1u);
                if (idx < static_cast<uint32_t>(B_budget)) g_s3_topk_win[t][idx] = blk_id;
            }
        } else if (!exact_hi && hi == t_hi) {
            const uint32_t lo = k & 0xFFu;
            if (compact_ok) {
                const uint32_t packed = (lo << 24) | static_cast<uint32_t>(blk_id);
                const uint32_t lidx = atomicAdd(&sh_loc_cand, 1u);
                if (lidx < 512u) {
                    sh_cand_loc[lidx] = packed;
                } else {
                    const uint32_t cidx = atomicAdd(&g_s3_topk_meta[t][5], 1u);
                    if (cidx < static_cast<uint32_t>(kS3TopkMaxCand)) g_s3_topk_cand[t][cidx] = packed;
                }
            }
            atomicAdd(&sh_lo_loc[lo], 1u);
        }
    };

    // Fast 8-element vector scan: 99%+ of uint4 loads have max(k0..k7) < t_hi_lo -> ZERO atomics, ZERO branches!
    auto scan_vec8 = [&](const uint4& v, int b0) {
        const uint32_t k0 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.x & 0xFFFFu)));
        const uint32_t k1 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.x >> 16)));
        const uint32_t k2 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.y & 0xFFFFu)));
        const uint32_t k3 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.y >> 16)));
        const uint32_t k4 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.z & 0xFFFFu)));
        const uint32_t k5 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.z >> 16)));
        const uint32_t k6 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.w & 0xFFFFu)));
        const uint32_t k7 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.w >> 16)));
        const uint32_t m01 = max(k0, k1);
        const uint32_t m23 = max(k2, k3);
        const uint32_t m45 = max(k4, k5);
        const uint32_t m67 = max(k6, k7);
        const uint32_t m8  = max(max(m01, m23), max(m45, m67));
        if (m8 >= t_hi_lo) {
            if (k0 >= t_hi_lo) emit_one_k(k0, b0 + 0);
            if (k1 >= t_hi_lo) emit_one_k(k1, b0 + 1);
            if (k2 >= t_hi_lo) emit_one_k(k2, b0 + 2);
            if (k3 >= t_hi_lo) emit_one_k(k3, b0 + 3);
            if (k4 >= t_hi_lo) emit_one_k(k4, b0 + 4);
            if (k5 >= t_hi_lo) emit_one_k(k5, b0 + 5);
            if (k6 >= t_hi_lo) emit_one_k(k6, b0 + 6);
            if (k7 >= t_hi_lo) emit_one_k(k7, b0 + 7);
        }
    };

    if (aligned8) {
        const int i8_beg = (n8_tot * s) / S;
        const int i8_end = (n8_tot * (s + 1)) / S;
        for (int i8 = i8_beg + tid; i8 < i8_end; i8 += 256) {
            scan_vec8(__ldg(p8 + i8), i8 << 3);
        }
        if (s == S - 1 && (tail + tid) < max_blk) {
            const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail + tid)));
            if (k >= t_hi_lo) emit_one_k(k, tail + tid);
        }
    } else {
        const int b_beg = (max_blk * s) / S;
        const int b_end = (max_blk * (s + 1)) / S;
        for (int b = b_beg + tid; b < b_end; b += 256) {
            const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
            if (k >= t_hi_lo) emit_one_k(k, b);
        }
    }
    __syncthreads();

    // Flush CTA-local staged winners & candidates in ONE global atomicAdd per CTA!
    const uint32_t n_lw = min(sh_loc_win, 512u);
    const uint32_t n_lc = min(sh_loc_cand, 512u);
    if (tid == 0) {
        sh_g_win_base  = (n_lw > 0u) ? atomicAdd(&g_s3_topk_meta[t][4], n_lw) : 0u;
        sh_g_cand_base = (n_lc > 0u) ? atomicAdd(&g_s3_topk_meta[t][5], n_lc) : 0u;
    }
    __syncthreads();
    const uint32_t wb = sh_g_win_base;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_lw; i += 256u) {
        if (wb + i < static_cast<uint32_t>(B_budget)) g_s3_topk_win[t][wb + i] = sh_win_id[i];
    }
    const uint32_t cb = sh_g_cand_base;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_lc; i += 256u) {
        if (cb + i < static_cast<uint32_t>(kS3TopkMaxCand)) g_s3_topk_cand[t][cb + i] = sh_cand_loc[i];
    }
    if (!exact_hi && sh_lo_loc[tid] > 0u) {
        atomicAdd(&g_s3_topk_lo_hist[t][tid], sh_lo_loc[tid]);
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&g_s3_topk_done[t][1], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(S - 1)) ? 1 : 0;
        if (sh_is_last) g_s3_topk_done[t][1] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (tid == 0) {
        const uint32_t nw = min(g_s3_topk_meta[t][4], static_cast<uint32_t>(B_budget));
        const uint32_t nc = min(g_s3_topk_meta[t][5], static_cast<uint32_t>(kS3TopkMaxCand));
        sh_n_win   = nw;
        sh_n_cand  = nc;
        sh_cnt_out = nw;
        sh_cnt_tie = 0u;
        g_s3_topk_meta[t][4] = 0u;
        g_s3_topk_meta[t][5] = 0u;
    }
    __syncthreads();
    const uint32_t n_win  = sh_n_win;
    const uint32_t n_cand = sh_n_cand;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_win; i += 256u) {
        sh_win_id[i] = g_s3_topk_win[t][i];
    }

    const int desc_bin = 255 - tid;
    const uint32_t lo_bin_cnt = exact_hi ? 0u : g_s3_topk_lo_hist[t][desc_bin];
    if (!exact_hi) g_s3_topk_lo_hist[t][desc_bin] = 0u;
    __syncthreads();

    if (!exact_hi) {
        uint32_t w_inc = lo_bin_cnt;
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
        const uint32_t exc = sh_w_exc[warp] + (w_inc - lo_bin_cnt);
        const uint32_t inc = exc + lo_bin_cnt;
        if (exc < rem1 && inc >= rem1) {
            sh_t_bin = static_cast<uint32_t>(desc_bin);
            sh_above = static_cast<int32_t>(exc);
            sh_t_cnt = lo_bin_cnt;
        }
        __syncthreads();

        const uint32_t t_lo      = sh_t_bin;
        const int32_t  gt_lo_cnt = sh_above;
        const uint32_t cnt_eq_lo = sh_t_cnt;
        const uint32_t tie_q     = rem1 - static_cast<uint32_t>(gt_lo_cnt);

        if (compact_ok) {
            int32_t* tie_buf = g_s3_topk_tie[t];
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_cand; i += 256u) {
                const uint32_t entry = g_s3_topk_cand[t][i];
                const uint32_t lo    = entry >> 24;
                const int32_t  b     = static_cast<int32_t>(entry & 0x00FFFFFFu);
                if (lo > t_lo) {
                    const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
                } else if (lo == t_lo) {
                    if (cnt_eq_lo == tie_q) {
                        const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                        if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
                    } else {
                        const uint32_t tidx = atomicAdd(&sh_cnt_tie, 1u);
                        if (tidx < static_cast<uint32_t>(kS3TopkMaxCand)) tie_buf[tidx] = b;
                    }
                }
            }
            __syncthreads();
            if (cnt_eq_lo > tie_q) {
                const int n_tie = static_cast<int>(min(sh_cnt_tie, static_cast<uint32_t>(kS3TopkMaxCand)));
                qsa_s3_bitonic_sort_i32(tie_buf, n_tie, tid);
                const uint32_t base_out = sh_cnt_out;
                for (uint32_t i = static_cast<uint32_t>(tid); i < tie_q && i < static_cast<uint32_t>(n_tie); i += 256u) {
                    if (base_out + i < static_cast<uint32_t>(B_budget)) sh_win_id[base_out + i] = tie_buf[i];
                }
                __syncthreads();
            }
        } else {
            for (int blk0 = 0; blk0 < max_blk; blk0 += 256) {
                const int b = blk0 + tid;
                bool is_gt = false, is_eq = false;
                if (b < max_blk) {
                    const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
                    if ((k >> 8) == t_hi) {
                        const uint32_t lo = k & 0xFFu;
                        is_gt = (lo > t_lo);
                        is_eq = (lo == t_lo);
                    }
                }
                if (is_gt) {
                    const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
                }
                uint32_t e_inc = is_eq ? 1u : 0u;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    uint32_t up = __shfl_up_sync(0xffffffffu, e_inc, off);
                    if (lane >= off) e_inc += up;
                }
                if (lane == 31) sh_w_sum[warp] = e_inc;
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
                const uint32_t prev_tie = sh_cnt_tie;
                if (is_eq) {
                    const uint32_t rank = prev_tie + sh_w_exc[warp] + (e_inc - 1u);
                    if (rank < tie_q) {
                        const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                        if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
                    }
                }
                __syncthreads();
                if (tid == 255) sh_cnt_tie = prev_tie + sh_w_exc[7] + e_inc;
                __syncthreads();
            }
        }
    }

    qsa_s3_bitonic_sort_i32(sh_win_id, B_budget, tid);
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;
    for (int i = tid; i < B_budget; i += 256) out[i] = sh_win_id[i];
}

// ============================================================================
// Wave Y1b: 10-bit + 6-bit Multi-CTA 3-Stage Exact FP16 Top-K (1M-Safe, Zero 1-CTA Stall!)
//   Fixes SG-1 (88K-1M `qsa_topk_s3_p2_kernel` 1-CTA scalar Pass-3 explosion):
//     1. Upgrades coarse radix from 8-bit (256 bins, 4 bins/exp) to 10-bit (1024 bins, 16 bins/exp),
//        cutting bucket collisions 4x (matching 16K 8-bit candidate capacity in 4K slots!) and
//        shrinking fine radix to 6-bit (64 bins = 1 warp x 2 bins/lane, 0 syncs!).
//     2. Uses 2-cycle leader-coalescing (`__shfl_sync` + `__ballot_sync`) in BOTH `p1` (4 KB SMEM
//        1024-bin hist -> 6 CTAs/SM, 1 uint4/thread zero & flush!) and `p2` (4-banked 64-bin SMEM
//        lo-hist, 1 KB SMEM -> minimal atomic contention!).
//     3. Replaces the 1-CTA scalar Pass-3 scan on `!compact_ok` (`cnt_eq_hi > 4096`) with a
//        100% CUDA-Graph-safe Multi-CTA vectorized Pass-3 (`qsa_topk_y1_p3_kernel`):
//        - When `compact_ok == true` (or `exact_hi` / `max_blk <= B_budget`), `p3` exits on line 1.
//        - When `compact_ok == false`, all `S` CTAs scan in parallel with `uint4`, emit strict
//          `lo > t_lo` winners, stage ascending per-slice ties into reused `g_s3_topk_cand/tie`
//          (>= 128 slots/slice with S <= 64 -> at most 3 slices ever rescan!), and resolve exact
//          ascending-ID tie-breaking with zero full-array single-CTA scans!
//   Env toggle: `OPTC_QSA_TOPK_Y1` (default ON = 1; 0 restores exact Wave S3 path).
// ============================================================================
inline int optc_qsa_topk_y1_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_QSA_TOPK_Y1");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        return std::atoi(v);
    }();
    return mode;
}

static constexpr int kY1TopkHiBits  = 10;
static constexpr int kY1TopkLoBits  = 6;
static constexpr int kY1TopkHiBins  = 1 << kY1TopkHiBits; // 1024
static constexpr int kY1TopkLoBins  = 1 << kY1TopkLoBits; // 64
static constexpr int kY1TopkMaxS    = 128;
static constexpr int kY1TopkMaxCand = kS3TopkMaxCand;     // 4096 (power-of-2 for bitonic sort!)

static __device__ alignas(16) uint32_t g_y1_topk_hi_hist[kS3TopkMaxT][kY1TopkHiBins];
static __device__ uint32_t g_y1_topk_lo_hist[kS3TopkMaxT][kY1TopkLoBins];
// meta: [0]=t_hi [1]=gt_hi [2]=cnt_eq_hi [3]=rem1 [4]=cnt_win [5]=cnt_cand
//       [6]=t_lo [7]=stage_done (0=run p2, 1=run p3, 2=done)
//       [8]=gt_lo [9]=cnt_eq_lo [10]=tie_q
static __device__ uint32_t g_y1_topk_meta[kS3TopkMaxT][16];
static __device__ uint32_t g_y1_topk_slice_tie[kS3TopkMaxT][kY1TopkMaxS];
static __device__ uint32_t g_y1_topk_done[kS3TopkMaxT][4];

__device__ __forceinline__ void y1_p3_stage_write(int t, uint32_t idx, int32_t val) {
    if (idx < static_cast<uint32_t>(kS3TopkMaxCand)) {
        g_s3_topk_cand[t][idx] = static_cast<uint32_t>(val);
    } else {
        g_s3_topk_tie[t][idx - static_cast<uint32_t>(kS3TopkMaxCand)] = val;
    }
}

__device__ __forceinline__ int32_t y1_p3_stage_read(int t, uint32_t idx) {
    if (idx < static_cast<uint32_t>(kS3TopkMaxCand)) {
        return static_cast<int32_t>(g_s3_topk_cand[t][idx]);
    }
    return g_s3_topk_tie[t][idx - static_cast<uint32_t>(kS3TopkMaxCand)];
}

__device__ __forceinline__ void y1_hist_add_hi10(
    uint32_t* __restrict__ sh_bank, uint16_t raw_bits, unsigned act, int lane
) {
    const uint32_t hi = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(raw_bits)) >> kY1TopkLoBits;
    const bool is_z   = (hi == 512u); // +0.0f / -0.0f bin
    const unsigned mz = __ballot_sync(act, is_z);
    if (is_z) {
        if (lane == (__ffs(mz) - 1)) atomicAdd(&sh_bank[512], static_cast<uint32_t>(__popc(mz)));
    } else {
        atomicAdd(&sh_bank[hi], 1u);
    }
}

// Wave Y1b Stage 1: Multi-CTA 10-bit 2-Banked Zero-Coalesced Histogram (8.2 KB SMEM -> 6 CTAs/SM!)
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 6) qsa_topk_y1_p1_kernel(
    const __half* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S
) {
    const int s    = blockIdx.x;
    const int t    = blockIdx.y;
    if (t >= T || s >= S) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    if (max_blk <= B_budget) {
        if (s == 0) {
            qsa_topk_z1_fill_row<256>(sparse_blocks + static_cast<size_t>(t) * B_budget, max_blk, B_budget, tid);
            if (tid == 0) g_y1_topk_meta[t][7] = 2u;
        }
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    __shared__ alignas(16) uint32_t sh_hist[2][kY1TopkHiBins]; // 8 KB (2 banks -> 4 warps/bank, 6 CTAs/SM!)
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ int      sh_is_last;

    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(sh_hist[0])[tid] = z4;
        reinterpret_cast<uint4*>(sh_hist[1])[tid] = z4;
    }
    __syncthreads();

    uint32_t* const sh_bank = sh_hist[warp & 1];
    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    const int n8_tot = max_blk >> 3;
    const int tail   = n8_tot << 3;
    const uint4* p8  = reinterpret_cast<const uint4*>(srow);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    if (aligned8) {
        const int i8_beg  = (n8_tot * s) / S;
        const int i8_end  = (n8_tot * (s + 1)) / S;
        const int i8_cnt  = i8_end - i8_beg;
        const int i8_full = i8_beg + (i8_cnt & ~31);
        for (int i8 = i8_beg + tid; i8 < i8_full; i8 += 256) {
            const uint4 v = __ldg(p8 + i8);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.x & 0xFFFFu), 0xffffffffu, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.x >> 16),      0xffffffffu, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.y & 0xFFFFu), 0xffffffffu, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.y >> 16),      0xffffffffu, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.z & 0xFFFFu), 0xffffffffu, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.z >> 16),      0xffffffffu, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.w & 0xFFFFu), 0xffffffffu, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.w >> 16),      0xffffffffu, lane);
        }
        for (int i8 = i8_full + tid; i8 < i8_end; i8 += 256) {
            const unsigned act = __activemask();
            const uint4 v = __ldg(p8 + i8);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.x & 0xFFFFu), act, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.x >> 16),      act, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.y & 0xFFFFu), act, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.y >> 16),      act, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.z & 0xFFFFu), act, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.z >> 16),      act, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.w & 0xFFFFu), act, lane);
            y1_hist_add_hi10(sh_bank, static_cast<uint16_t>(v.w >> 16),      act, lane);
        }
        if (s == S - 1 && (tail + tid) < max_blk) {
            y1_hist_add_hi10(sh_bank, __ldg(srow_u16 + tail + tid), __activemask(), lane);
        }
    } else {
        const int b_beg = static_cast<int>((static_cast<int64_t>(max_blk) * s) / S);
        const int b_end = static_cast<int>((static_cast<int64_t>(max_blk) * (s + 1)) / S);
        for (int b = b_beg + tid; b < b_end; b += 256) {
            y1_hist_add_hi10(sh_bank, __ldg(srow_u16 + b), __activemask(), lane);
        }
    }
    __syncthreads();

    // Flush non-zero bins to global L2 histogram via vectorized uint4 zero-skip
    {
        const uint4 v0 = reinterpret_cast<const uint4*>(sh_hist[0])[tid];
        const uint4 v1 = reinterpret_cast<const uint4*>(sh_hist[1])[tid];
        const uint32_t sx = v0.x + v1.x;
        const uint32_t sy = v0.y + v1.y;
        const uint32_t sz = v0.z + v1.z;
        const uint32_t sw = v0.w + v1.w;
        if ((sx | sy | sz | sw) != 0u) {
            const int b0 = tid << 2;
            if (sx) atomicAdd(&g_y1_topk_hi_hist[t][b0 + 0], sx);
            if (sy) atomicAdd(&g_y1_topk_hi_hist[t][b0 + 1], sy);
            if (sz) atomicAdd(&g_y1_topk_hi_hist[t][b0 + 2], sz);
            if (sw) atomicAdd(&g_y1_topk_hi_hist[t][b0 + 3], sw);
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&g_y1_topk_done[t][0], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(S - 1)) ? 1 : 0;
        if (sh_is_last) g_y1_topk_done[t][0] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    // Last CTA: coalesced 1-uint4/thread load + self-clear of 1024-bin global histogram into SMEM
    {
        uint4* g4 = reinterpret_cast<uint4*>(g_y1_topk_hi_hist[t]);
        uint4* s4 = reinterpret_cast<uint4*>(sh_hist[0]);
        s4[tid] = g4[tid];
        g4[tid] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // 1024-bin descending prefix sum (4 bins/thread -> 256-thread scan -> exact bin)
    const int bin_hi = (kY1TopkHiBins - 1) - (tid << 2);
    uint32_t c[4];
    uint32_t sum4 = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        c[j] = sh_hist[0][bin_hi - j];
        sum4 += c[j];
    }

    uint32_t w_inc = sum4;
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

    const uint32_t blk_exc = sh_w_exc[warp] + (w_inc - sum4);
    const uint32_t blk_inc = blk_exc + sum4;
    const uint32_t B_u32   = static_cast<uint32_t>(B_budget);
    if (blk_exc < B_u32 && blk_inc >= B_u32) {
        uint32_t acc = blk_exc;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t next = acc + c[j];
            if (next >= B_u32) {
                g_y1_topk_meta[t][0] = static_cast<uint32_t>(bin_hi - j);
                g_y1_topk_meta[t][1] = acc;
                g_y1_topk_meta[t][2] = c[j];
                g_y1_topk_meta[t][3] = B_u32 - acc;
                g_y1_topk_meta[t][7] = 0u;
                break;
            }
            acc = next;
        }
    }
    if constexpr (USE_PDL) {
        __syncthreads();
        qsa_topk_z1_pdl_trigger();
    }
}

// Wave Y1b Stage 2: Multi-CTA 8-Elem Fast-Reject + 4-Banked 64-Bin Lo-Hist (9.2 KB SMEM!)
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 4) qsa_topk_y1_p2_kernel(
    const __half* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S
) {
    const int s    = blockIdx.x;
    const int t    = blockIdx.y;
    if (t >= T || s >= S) return;
    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    if constexpr (USE_PDL) {
        if (max_blk <= B_budget) {
            qsa_topk_z1_pdl_trigger();
            return;
        }
    }

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int l_bank = warp & 3;

    __shared__ uint32_t sh_lo_loc[4][kY1TopkLoBins]; // 1 KB (4-banked x 64 bins = 256 u32s -> 1 init/thread!)
    __shared__ int32_t  sh_win_id[512];              // 2 KB
    __shared__ uint32_t sh_cand_loc[512];            // 2 KB
    __shared__ int32_t  sh_tie_smem[1024];           // 4 KB (fast SMEM bitonic sort when cnt_eq_lo <= 1024!)
    __shared__ uint32_t sh_t_lo;
    __shared__ uint32_t sh_gt_lo;
    __shared__ uint32_t sh_cnt_lo;
    __shared__ uint32_t sh_n_win;
    __shared__ uint32_t sh_n_cand;
    __shared__ uint32_t sh_cnt_out;
    __shared__ uint32_t sh_cnt_tie;
    __shared__ uint32_t sh_loc_win;
    __shared__ uint32_t sh_loc_cand;
    __shared__ uint32_t sh_g_win_base;
    __shared__ uint32_t sh_g_cand_base;
    __shared__ int      sh_is_last;

    // Overlap private SMEM zeroing before hardware PDL wait on p1!
    sh_lo_loc[tid >> 6][tid & 63] = 0u;
    if (tid == 0) { sh_loc_win = 0u; sh_loc_cand = 0u; }
    if constexpr (USE_PDL) qsa_topk_z1_pdl_wait();
    if (g_y1_topk_meta[t][7] != 0u) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    const uint32_t t_hi      = g_y1_topk_meta[t][0];
    const uint32_t t_hi_lo   = t_hi << kY1TopkLoBits;
    const uint32_t t_hi_end  = (t_hi + 1u) << kY1TopkLoBits;
    const uint32_t cnt_eq_hi = g_y1_topk_meta[t][2];
    const uint32_t rem1      = g_y1_topk_meta[t][3];

    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    const int n8_tot = max_blk >> 3;
    const int tail   = n8_tot << 3;
    const uint4* p8  = reinterpret_cast<const uint4*>(srow);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    __syncthreads();

    const bool exact_hi   = (cnt_eq_hi == rem1);
    const bool compact_ok = (!exact_hi) && (cnt_eq_hi <= static_cast<uint32_t>(kY1TopkMaxCand));

    auto emit_one_k = [&](uint32_t k, int blk_id) {
        if (exact_hi || k >= t_hi_end) {
            const uint32_t lidx = atomicAdd(&sh_loc_win, 1u);
            if (lidx < 512u) {
                sh_win_id[lidx] = blk_id;
            } else {
                const uint32_t idx = atomicAdd(&g_y1_topk_meta[t][4], 1u);
                if (idx < static_cast<uint32_t>(B_budget)) g_s3_topk_win[t][idx] = blk_id;
            }
        } else {
            const uint32_t lo = k & 63u;
            if (compact_ok) {
                const uint32_t packed = (lo << 26) | static_cast<uint32_t>(blk_id);
                const uint32_t lidx = atomicAdd(&sh_loc_cand, 1u);
                if (lidx < 512u) {
                    sh_cand_loc[lidx] = packed;
                } else {
                    const uint32_t cidx = atomicAdd(&g_y1_topk_meta[t][5], 1u);
                    if (cidx < static_cast<uint32_t>(kY1TopkMaxCand)) g_s3_topk_cand[t][cidx] = packed;
                }
            }
            const unsigned act   = __activemask();
            const int first_lane = __ffs(act) - 1;
            const uint32_t lo0   = __shfl_sync(act, lo, first_lane);
            const unsigned m0    = __ballot_sync(act, lo == lo0);
            if (lo == lo0) {
                if (lane == first_lane) {
                    atomicAdd(&sh_lo_loc[l_bank][lo0], static_cast<uint32_t>(__popc(m0)));
                }
            } else {
                atomicAdd(&sh_lo_loc[l_bank][lo], 1u);
            }
        }
    };

    auto scan_vec8 = [&](const uint4& v, int b0) {
        const uint32_t k0 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.x & 0xFFFFu)));
        const uint32_t k1 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.x >> 16)));
        const uint32_t k2 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.y & 0xFFFFu)));
        const uint32_t k3 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.y >> 16)));
        const uint32_t k4 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.z & 0xFFFFu)));
        const uint32_t k5 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.z >> 16)));
        const uint32_t k6 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.w & 0xFFFFu)));
        const uint32_t k7 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.w >> 16)));
        const uint32_t m8 = max(max(max(k0, k1), max(k2, k3)), max(max(k4, k5), max(k6, k7)));
        if (m8 >= t_hi_lo) {
            if (k0 >= t_hi_lo) emit_one_k(k0, b0 + 0);
            if (k1 >= t_hi_lo) emit_one_k(k1, b0 + 1);
            if (k2 >= t_hi_lo) emit_one_k(k2, b0 + 2);
            if (k3 >= t_hi_lo) emit_one_k(k3, b0 + 3);
            if (k4 >= t_hi_lo) emit_one_k(k4, b0 + 4);
            if (k5 >= t_hi_lo) emit_one_k(k5, b0 + 5);
            if (k6 >= t_hi_lo) emit_one_k(k6, b0 + 6);
            if (k7 >= t_hi_lo) emit_one_k(k7, b0 + 7);
        }
    };

    if (aligned8) {
        const int i8_beg = (n8_tot * s) / S;
        const int i8_end = (n8_tot * (s + 1)) / S;
        for (int i8 = i8_beg + tid; i8 < i8_end; i8 += 256) {
            scan_vec8(__ldg(p8 + i8), i8 << 3);
        }
        if (s == S - 1 && (tail + tid) < max_blk) {
            const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail + tid)));
            if (k >= t_hi_lo) emit_one_k(k, tail + tid);
        }
    } else {
        const int b_beg = static_cast<int>((static_cast<int64_t>(max_blk) * s) / S);
        const int b_end = static_cast<int>((static_cast<int64_t>(max_blk) * (s + 1)) / S);
        for (int b = b_beg + tid; b < b_end; b += 256) {
            const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
            if (k >= t_hi_lo) emit_one_k(k, b);
        }
    }
    __syncthreads();

    // Flush CTA-local staged winners & candidates in ONE global atomicAdd per CTA!
    const uint32_t n_lw = min(sh_loc_win, 512u);
    const uint32_t n_lc = min(sh_loc_cand, 512u);
    if (tid == 0) {
        sh_g_win_base  = (n_lw > 0u) ? atomicAdd(&g_y1_topk_meta[t][4], n_lw) : 0u;
        sh_g_cand_base = (n_lc > 0u) ? atomicAdd(&g_y1_topk_meta[t][5], n_lc) : 0u;
    }
    __syncthreads();
    const uint32_t wb = sh_g_win_base;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_lw; i += 256u) {
        if (wb + i < static_cast<uint32_t>(B_budget)) g_s3_topk_win[t][wb + i] = sh_win_id[i];
    }
    const uint32_t cb = sh_g_cand_base;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_lc; i += 256u) {
        if (cb + i < static_cast<uint32_t>(kY1TopkMaxCand)) g_s3_topk_cand[t][cb + i] = sh_cand_loc[i];
    }
    if (!exact_hi && tid < kY1TopkLoBins) {
        const uint32_t c = sh_lo_loc[0][tid] + sh_lo_loc[1][tid] + sh_lo_loc[2][tid] + sh_lo_loc[3][tid];
        if (c > 0u) atomicAdd(&g_y1_topk_lo_hist[t][tid], c);
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&g_y1_topk_done[t][1], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(S - 1)) ? 1 : 0;
        if (sh_is_last) g_y1_topk_done[t][1] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    // 1-warp 64-bin descending prefix sum (2 bins/lane, 0 syncs!) + self-clear of g_y1_topk_lo_hist!
    if (!exact_hi && warp == 0) {
        const int b0 = (kY1TopkLoBins - 1) - (lane << 1);
        const int b1 = b0 - 1;
        const uint32_t c0 = g_y1_topk_lo_hist[t][b0];
        const uint32_t c1 = g_y1_topk_lo_hist[t][b1];
        g_y1_topk_lo_hist[t][b0] = 0u;
        g_y1_topk_lo_hist[t][b1] = 0u;
        const uint32_t s2 = c0 + c1;
        uint32_t inc2 = s2;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xffffffffu, inc2, off);
            if (lane >= off) inc2 += up;
        }
        const uint32_t exc2 = inc2 - s2;
        if (exc2 < rem1 && inc2 >= rem1) {
            if (exc2 + c0 >= rem1) {
                sh_t_lo   = static_cast<uint32_t>(b0);
                sh_gt_lo  = exc2;
                sh_cnt_lo = c0;
            } else {
                sh_t_lo   = static_cast<uint32_t>(b1);
                sh_gt_lo  = exc2 + c0;
                sh_cnt_lo = c1;
            }
        }
    }
    __syncthreads();

    // Overflow handoff (`!exact_hi && !compact_ok`): delegate to Multi-CTA Stage 3 (ZERO 1-CTA scan!)
    if (!exact_hi && !compact_ok) {
        if (tid == 0) {
            g_y1_topk_meta[t][6]  = sh_t_lo;
            g_y1_topk_meta[t][8]  = sh_gt_lo;
            g_y1_topk_meta[t][9]  = sh_cnt_lo;
            g_y1_topk_meta[t][10] = rem1 - sh_gt_lo; // tie_q
            g_y1_topk_meta[t][5]  = 0u;
            g_y1_topk_meta[t][7]  = 1u;              // stage_done = 1 -> run Multi-CTA p3!
        }
        if constexpr (USE_PDL) {
            __syncthreads();
            qsa_topk_z1_pdl_trigger();
        }
        return;
    }

    if (tid == 0) {
        const uint32_t nw = min(g_y1_topk_meta[t][4], static_cast<uint32_t>(B_budget));
        const uint32_t nc = min(g_y1_topk_meta[t][5], static_cast<uint32_t>(kY1TopkMaxCand));
        sh_n_win   = nw;
        sh_n_cand  = nc;
        sh_cnt_out = nw;
        sh_cnt_tie = 0u;
        g_y1_topk_meta[t][4] = 0u;
        g_y1_topk_meta[t][5] = 0u;
    }
    __syncthreads();

    const uint32_t n_win  = sh_n_win;
    const uint32_t n_cand = sh_n_cand;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_win; i += 256u) {
        sh_win_id[i] = g_s3_topk_win[t][i];
    }
    __syncthreads();

    if (!exact_hi) {
        const uint32_t t_lo      = sh_t_lo;
        const uint32_t gt_lo_cnt = sh_gt_lo;
        const uint32_t cnt_eq_lo = sh_cnt_lo;
        const uint32_t tie_q     = rem1 - gt_lo_cnt;
        const bool     tie_smem  = (cnt_eq_lo <= 1024u);
        int32_t*       tie_buf   = tie_smem ? sh_tie_smem : g_s3_topk_tie[t];
        const uint32_t tie_cap   = tie_smem ? 1024u : static_cast<uint32_t>(kY1TopkMaxCand);

        for (uint32_t i = static_cast<uint32_t>(tid); i < n_cand; i += 256u) {
            const uint32_t entry = g_s3_topk_cand[t][i];
            const uint32_t lo    = entry >> 26;
            const int32_t  b     = static_cast<int32_t>(entry & 0x03FFFFFFu);
            if (lo > t_lo) {
                const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
            } else if (lo == t_lo) {
                if (cnt_eq_lo == tie_q) {
                    const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
                } else {
                    const uint32_t tidx = atomicAdd(&sh_cnt_tie, 1u);
                    if (tidx < tie_cap) tie_buf[tidx] = b;
                }
            }
        }
        __syncthreads();
        if (cnt_eq_lo > tie_q) {
            const int n_tie = static_cast<int>(min(sh_cnt_tie, tie_cap));
            qsa_s3_bitonic_sort_i32(tie_buf, n_tie, tid);
            const uint32_t base_out = sh_cnt_out;
            for (uint32_t i = static_cast<uint32_t>(tid); i < tie_q && i < static_cast<uint32_t>(n_tie); i += 256u) {
                if (base_out + i < static_cast<uint32_t>(B_budget)) sh_win_id[base_out + i] = tie_buf[i];
            }
            __syncthreads();
        }
    }

    qsa_s3_bitonic_sort_i32(sh_win_id, B_budget, tid);
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;
    for (int i = tid; i < B_budget; i += 256) out[i] = sh_win_id[i];
    if (tid == 0) g_y1_topk_meta[t][7] = 2u; // done -> p3 early-exits!
    if constexpr (USE_PDL) {
        __syncthreads();
        qsa_topk_z1_pdl_trigger();
    }
}

// Wave Y1b Stage 3: Multi-CTA Overflow Resolver (runs ONLY when `!compact_ok`, 5.1 KB SMEM -> 6 CTAs/SM!)
//   100% CUDA-Graph safe, full HBM vectorized scan, exact ascending block-ID tie-breaking!
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 4) qsa_topk_y1_p3_kernel(
    const __half* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S
) {
    const int s    = blockIdx.x;
    const int t    = blockIdx.y;
    if (t >= T || s >= S) return;
    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    if constexpr (USE_PDL) {
        if (max_blk <= B_budget) return;
        qsa_topk_z1_pdl_wait();
    }
    if (g_y1_topk_meta[t][7] != 1u) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint32_t t_hi     = g_y1_topk_meta[t][0];
    const uint32_t t_lo     = g_y1_topk_meta[t][6];
    const uint32_t gt_lo    = g_y1_topk_meta[t][8];
    const uint32_t tie_q    = g_y1_topk_meta[t][10];
    const uint32_t t_key    = (t_hi << kY1TopkLoBits) | t_lo;
    const uint32_t t_hi_end = (t_hi + 1u) << kY1TopkLoBits;

    const uint32_t cap_per_slice = min(512u, static_cast<uint32_t>((2 * kS3TopkMaxCand) / S));
    const uint32_t store_cap     = min(tie_q, cap_per_slice);

    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    const int n8_tot = max_blk >> 3;
    const int tail   = n8_tot << 3;
    const uint4* p8  = reinterpret_cast<const uint4*>(srow);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    __shared__ int32_t  sh_win_id[512];              // 2 KB
    __shared__ int32_t  sh_tie_loc[512];             // 2 KB
    __shared__ uint32_t sh_slice_cnt[kY1TopkMaxS];   // 0.5 KB
    __shared__ uint32_t sh_slice_exc[kY1TopkMaxS];   // 0.5 KB
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_loc_win;
    __shared__ uint32_t sh_g_win_base;
    __shared__ uint32_t sh_n_win;
    __shared__ int      sh_is_last;

    if (tid == 0) sh_loc_win = 0u;
    __syncthreads();

    auto block_prefix_256 = [&](uint32_t my_cnt, uint32_t& my_exc, uint32_t& tot) {
        uint32_t w_inc = my_cnt;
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
        my_exc = sh_w_exc[warp] + (w_inc - my_cnt);
        tot    = sh_w_exc[7] + sh_w_sum[7];
    };

    uint32_t cur_tie = 0u;
    if (aligned8) {
        const int i8_beg = (n8_tot * s) / S;
        const int i8_end = (n8_tot * (s + 1)) / S;
        for (int i8_base = i8_beg; i8_base < i8_end; i8_base += 256) {
            if (gt_lo == 0u && cur_tie >= tie_q) break;
            const int i8 = i8_base + tid;
            uint32_t eq_mask = 0u;
            if (i8 < i8_end) {
                const uint4 v = __ldg(p8 + i8);
                const int b0 = i8 << 3;
                const uint32_t k0 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.x & 0xFFFFu)));
                const uint32_t k1 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.x >> 16)));
                const uint32_t k2 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.y & 0xFFFFu)));
                const uint32_t k3 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.y >> 16)));
                const uint32_t k4 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.z & 0xFFFFu)));
                const uint32_t k5 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.z >> 16)));
                const uint32_t k6 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.w & 0xFFFFu)));
                const uint32_t k7 = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.w >> 16)));
                const uint32_t m8 = max(max(max(k0, k1), max(k2, k3)), max(max(k4, k5), max(k6, k7)));
                if (m8 >= t_key) {
                    auto chk = [&](uint32_t k, int j) {
                        if (k == t_key) {
                            eq_mask |= (1u << j);
                        } else if (gt_lo != 0u && k > t_key && k < t_hi_end) {
                            const uint32_t lidx = atomicAdd(&sh_loc_win, 1u);
                            if (lidx < 512u) sh_win_id[lidx] = b0 + j;
                        }
                    };
                    chk(k0, 0); chk(k1, 1); chk(k2, 2); chk(k3, 3);
                    chk(k4, 4); chk(k5, 5); chk(k6, 6); chk(k7, 7);
                }
            }
            if (cur_tie < tie_q) {
                uint32_t my_exc = 0u, iter_tot = 0u;
                block_prefix_256(static_cast<uint32_t>(__popc(eq_mask)), my_exc, iter_tot);
                if (eq_mask != 0u && (cur_tie + my_exc) < store_cap) {
                    uint32_t r = cur_tie + my_exc;
                    const int b0 = i8 << 3;
                    while (eq_mask != 0u && r < store_cap) {
                        const int j = __ffs(eq_mask) - 1;
                        sh_tie_loc[r++] = b0 + j;
                        eq_mask &= (eq_mask - 1u);
                    }
                }
                cur_tie = min(tie_q, cur_tie + iter_tot);
                __syncthreads();
            }
        }
        if (s == S - 1 && tail < max_blk) {
            const int b = tail + tid;
            uint32_t is_eq = 0u;
            if (b < max_blk) {
                const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
                if (k == t_key) {
                    is_eq = 1u;
                } else if (gt_lo != 0u && k > t_key && k < t_hi_end) {
                    const uint32_t lidx = atomicAdd(&sh_loc_win, 1u);
                    if (lidx < 512u) sh_win_id[lidx] = b;
                }
            }
            if (cur_tie < tie_q) {
                if (warp == 0) {
                    uint32_t w_inc = is_eq;
                    #pragma unroll
                    for (int off = 1; off < 8; off <<= 1) {
                        uint32_t up = __shfl_up_sync(0xffffffffu, w_inc, off);
                        if (lane >= off) w_inc += up;
                    }
                    const uint32_t my_exc = w_inc - is_eq;
                    if (is_eq && (cur_tie + my_exc) < store_cap) {
                        sh_tie_loc[cur_tie + my_exc] = b;
                    }
                    if (lane == 7) sh_w_sum[0] = w_inc;
                }
                __syncthreads();
                cur_tie = min(tie_q, cur_tie + sh_w_sum[0]);
            }
        }
    } else {
        const int b_beg = static_cast<int>((static_cast<int64_t>(max_blk) * s) / S);
        const int b_end = static_cast<int>((static_cast<int64_t>(max_blk) * (s + 1)) / S);
        for (int b_base = b_beg; b_base < b_end; b_base += 256) {
            if (gt_lo == 0u && cur_tie >= tie_q) break;
            const int b = b_base + tid;
            uint32_t is_eq = 0u;
            if (b < b_end) {
                const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
                if (k == t_key) {
                    is_eq = 1u;
                } else if (gt_lo != 0u && k > t_key && k < t_hi_end) {
                    const uint32_t lidx = atomicAdd(&sh_loc_win, 1u);
                    if (lidx < 512u) sh_win_id[lidx] = b;
                }
            }
            if (cur_tie < tie_q) {
                uint32_t my_exc = 0u, iter_tot = 0u;
                block_prefix_256(is_eq, my_exc, iter_tot);
                if (is_eq && (cur_tie + my_exc) < store_cap) {
                    sh_tie_loc[cur_tie + my_exc] = b;
                }
                cur_tie = min(tie_q, cur_tie + iter_tot);
                __syncthreads();
            }
        }
    }
    __syncthreads();

    // Flush strict lo > t_lo winners & staged ascending slice ties
    const uint32_t n_lw = min(sh_loc_win, 512u);
    if (tid == 0) {
        sh_g_win_base = (n_lw > 0u) ? atomicAdd(&g_y1_topk_meta[t][4], n_lw) : 0u;
        g_y1_topk_slice_tie[t][s] = cur_tie;
    }
    __syncthreads();
    const uint32_t wb = sh_g_win_base;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_lw; i += 256u) {
        if (wb + i < static_cast<uint32_t>(B_budget)) g_s3_topk_win[t][wb + i] = sh_win_id[i];
    }
    const uint32_t n_save = min(cur_tie, store_cap);
    const uint32_t st_base = static_cast<uint32_t>(s) * cap_per_slice;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_save; i += 256u) {
        y1_p3_stage_write(t, st_base + i, sh_tie_loc[i]);
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&g_y1_topk_done[t][2], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(S - 1)) ? 1 : 0;
        if (sh_is_last) g_y1_topk_done[t][2] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last CTA: gather all strict winners (hi > t_hi + lo > t_lo) and self-clear meta[t][4]
    if (tid == 0) {
        sh_n_win = min(g_y1_topk_meta[t][4], static_cast<uint32_t>(B_budget));
        g_y1_topk_meta[t][4] = 0u;
    }
    __syncthreads();
    const uint32_t n_win = sh_n_win;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_win; i += 256u) {
        sh_win_id[i] = g_s3_topk_win[t][i];
    }

    // Prefix sum of slice tie counts across S <= 128 slices
    const uint32_t sc = (tid < S) ? g_y1_topk_slice_tie[t][tid] : 0u;
    if (tid < S) g_y1_topk_slice_tie[t][tid] = 0u;
    uint32_t s_exc = 0u, s_tot = 0u;
    block_prefix_256(sc, s_exc, s_tot);
    if (tid < S) {
        sh_slice_cnt[tid] = sc;
        sh_slice_exc[tid] = s_exc;
    }
    __syncthreads();

    // Collect exact tie_q smallest tie block IDs across only contributing slices (<= 7 slices ever rescan!)
    for (int u = 0; u < S; ++u) {
        const uint32_t exc_u = sh_slice_exc[u];
        if (exc_u >= tie_q) break;
        const uint32_t cnt_u = sh_slice_cnt[u];
        if (cnt_u == 0u) continue;
        const uint32_t need_u = min(cnt_u, tie_q - exc_u);
        const uint32_t out_base = n_win + exc_u;

        if (need_u <= cap_per_slice) {
            const uint32_t ub = static_cast<uint32_t>(u) * cap_per_slice;
            for (uint32_t i = static_cast<uint32_t>(tid); i < need_u; i += 256u) {
                if (out_base + i < static_cast<uint32_t>(B_budget)) {
                    sh_win_id[out_base + i] = y1_p3_stage_read(t, ub + i);
                }
            }
        } else {
            // Re-scan ONLY this single dense slice `u` with early-exit at `found_u >= need_u`
            uint32_t found_u = 0u;
            if (aligned8) {
                const int i8_beg_u = (n8_tot * u) / S;
                const int i8_end_u = (n8_tot * (u + 1)) / S;
                for (int i8_base = i8_beg_u; i8_base < i8_end_u && found_u < need_u; i8_base += 256) {
                    const int i8 = i8_base + tid;
                    uint32_t eq_mask = 0u;
                    if (i8 < i8_end_u) {
                        const uint4 v = __ldg(p8 + i8);
                        if (static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.x & 0xFFFFu))) == t_key) eq_mask |= 1u;
                        if (static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.x >> 16)))      == t_key) eq_mask |= 2u;
                        if (static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.y & 0xFFFFu))) == t_key) eq_mask |= 4u;
                        if (static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.y >> 16)))      == t_key) eq_mask |= 8u;
                        if (static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.z & 0xFFFFu))) == t_key) eq_mask |= 16u;
                        if (static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.z >> 16)))      == t_key) eq_mask |= 32u;
                        if (static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.w & 0xFFFFu))) == t_key) eq_mask |= 64u;
                        if (static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(static_cast<uint16_t>(v.w >> 16)))      == t_key) eq_mask |= 128u;
                    }
                    uint32_t my_exc = 0u, iter_tot = 0u;
                    block_prefix_256(static_cast<uint32_t>(__popc(eq_mask)), my_exc, iter_tot);
                    if (eq_mask != 0u && (found_u + my_exc) < need_u) {
                        uint32_t r = found_u + my_exc;
                        const int b0 = i8 << 3;
                        while (eq_mask != 0u && r < need_u) {
                            const int j = __ffs(eq_mask) - 1;
                            if (out_base + r < static_cast<uint32_t>(B_budget)) {
                                sh_win_id[out_base + r] = b0 + j;
                            }
                            ++r;
                            eq_mask &= (eq_mask - 1u);
                        }
                    }
                    found_u += iter_tot;
                    __syncthreads();
                }
                if (u == S - 1 && tail < max_blk && found_u < need_u) {
                    const int b = tail + tid;
                    uint32_t is_eq = 0u;
                    if (b < max_blk && static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b))) == t_key) {
                        is_eq = 1u;
                    }
                    if (warp == 0) {
                        uint32_t w_inc = is_eq;
                        #pragma unroll
                        for (int off = 1; off < 8; off <<= 1) {
                            uint32_t up = __shfl_up_sync(0xffffffffu, w_inc, off);
                            if (lane >= off) w_inc += up;
                        }
                        const uint32_t my_exc = w_inc - is_eq;
                        if (is_eq && (found_u + my_exc) < need_u) {
                            const uint32_t pos = out_base + found_u + my_exc;
                            if (pos < static_cast<uint32_t>(B_budget)) sh_win_id[pos] = b;
                        }
                    }
                    __syncthreads();
                }
            } else {
                const int b_beg_u = static_cast<int>((static_cast<int64_t>(max_blk) * u) / S);
                const int b_end_u = static_cast<int>((static_cast<int64_t>(max_blk) * (u + 1)) / S);
                for (int b_base = b_beg_u; b_base < b_end_u && found_u < need_u; b_base += 256) {
                    const int b = b_base + tid;
                    uint32_t is_eq = 0u;
                    if (b < b_end_u && static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b))) == t_key) {
                        is_eq = 1u;
                    }
                    uint32_t my_exc = 0u, iter_tot = 0u;
                    block_prefix_256(is_eq, my_exc, iter_tot);
                    if (is_eq && (found_u + my_exc) < need_u) {
                        const uint32_t pos = out_base + found_u + my_exc;
                        if (pos < static_cast<uint32_t>(B_budget)) sh_win_id[pos] = b;
                    }
                    found_u += iter_tot;
                    __syncthreads();
                }
            }
        }
    }
    __syncthreads();

    qsa_s3_bitonic_sort_i32(sh_win_id, B_budget, tid);
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;
    for (int i = tid; i < B_budget; i += 256) out[i] = sh_win_id[i];
    if (tid == 0) g_y1_topk_meta[t][7] = 2u;
}

// ============================================================================
// Wave Z2a: High-Occupancy LDG.256 + Warp-Shuffle-Sort Exact FP16 Top-K
//   1. Decode (`OPTC_QSA_TOPK_Z2`, default ON = 1; 0 restores Wave Z1 baseline):
//      - `n_blocks <= 16384` (e.g. DMTP NB=8192): 1-CTA register-cached 1-pass kernel
//        (`qsa_topk_z2_single_reg_kernel`) -> zero multi-CTA overhead, 1 global read for <=8192!
//      - `n_blocks > 16384` (88K/502K/1M): 2-kernel PDL-chained (`qsa_topk_z2_p1_kernel` ->
//        `qsa_topk_z2_p2_kernel`), ZERO `p3` kernel launch!
//        * 4-bank 10-bit SMEM histogram (16 KB, 2 warps/bank) + full `__match_any_sync` coalescing
//        * True `sm_120a` `LDG.256` + branchless 2-half SIMD `qsa_half2_bits_to_sortable_u16x2`
//        * Compact 16-elem fast-reject + single `while (ge_mask)` emit loop (tiny I-cache footprint!)
//        * Warp-ballot SMEM compaction + union SMEM `sh_tie[4096]` (ZERO global bitonic sort!)
//        * In-register warp-shuffle bitonic sort (`z2_bitonic_sort_smem_i32`) + `int4` stores
//        * Clean 170-SM wave sizing (`S` targeting full SM waves) + exact `!compact_ok` fallback
//   2. Prefill Grouped (`OPTC_QSA_TOPK_PREFILL_Z2`, default ON = 1; 0 restores baseline):
//      - Multi-CTA Split-K (`qsa_topk_pf_z2_p1/p2`) for `T_grp <= 352` (fills all 170 SMs!)
//      - 512-thread 8-bank 10-bit/6-bit 1-CTA (`qsa_topk_pf_z2_1cta_kernel`) for `T_grp > 352`
//      - Exact canonical ascending block-ID tie-breaking (fixes baseline non-deterministic ties!)
// ============================================================================
inline int optc_qsa_topk_z2_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_QSA_TOPK_Z2");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        return std::atoi(v);
    }();
    return mode;
}

inline int optc_qsa_topk_prefill_z2_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_QSA_TOPK_PREFILL_Z2");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        return std::atoi(v);
    }();
    return mode;
}

struct alignas(32) z2_u256_t {
    uint4 a;
    uint4 b;
};

__device__ __forceinline__ z2_u256_t z2_ldg256(const z2_u256_t* __restrict__ ptr) {
    z2_u256_t out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.v4.u64 {%0, %1, %2, %3}, [%4];"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3)
                 : "l"(ptr));
    out.a.x = static_cast<uint32_t>(r0);
    out.a.y = static_cast<uint32_t>(r0 >> 32);
    out.a.z = static_cast<uint32_t>(r1);
    out.a.w = static_cast<uint32_t>(r1 >> 32);
    out.b.x = static_cast<uint32_t>(r2);
    out.b.y = static_cast<uint32_t>(r2 >> 32);
    out.b.z = static_cast<uint32_t>(r3);
    out.b.w = static_cast<uint32_t>(r3 >> 32);
#else
    out.a = __ldg(&ptr->a);
    out.b = __ldg(&ptr->b);
#endif
    return out;
}

// Branchless 2-lane SIMD conversion of two packed FP16 raw bit patterns to two packed sortable u16 keys.
// Bit-identical to qsa_half_bits_to_sortable_u16 on all 65536 x 65536 pairs (incl. -0.0, +0.0, ±NaN, ±inf).
__device__ __forceinline__ uint32_t qsa_half2_bits_to_sortable_u16x2(uint32_t w) {
    const uint32_t s = w & 0x80008000u;
    const uint32_t m = (s - (s >> 15)) | 0x80008000u;
    uint32_t k = w ^ m;
    const uint32_t is_neg0 = (~k) & ((k & 0x7FFF7FFFu) + 0x00010001u) & 0x80008000u;
    return k + (is_neg0 >> 15);
}

__device__ __forceinline__ uint32_t z2_vmaxu2(uint32_t a, uint32_t b) {
    return __vmaxu2(a, b);
}

__device__ __forceinline__ uint32_t z2_hmax_u16x2(uint32_t ab) {
    return max(ab & 0xFFFFu, ab >> 16);
}

__device__ __forceinline__ uint32_t z2_extract_u16_from_u4(
    uint32_t k01, uint32_t k23, uint32_t k45, uint32_t k67, int j
) {
    const uint32_t w = (j < 4) ? ((j < 2) ? k01 : k23) : ((j < 6) ? k45 : k67);
    return (j & 1) ? (w >> 16) : (w & 0xFFFFu);
}

__device__ __forceinline__ uint32_t z2_ge_mask_u4(
    uint32_t k01, uint32_t k23, uint32_t k45, uint32_t k67, uint32_t thresh
) {
    uint32_t m = 0u;
    if ((k01 & 0xFFFFu) >= thresh) m |= 1u;
    if ((k01 >> 16)     >= thresh) m |= 2u;
    if ((k23 & 0xFFFFu) >= thresh) m |= 4u;
    if ((k23 >> 16)     >= thresh) m |= 8u;
    if ((k45 & 0xFFFFu) >= thresh) m |= 16u;
    if ((k45 >> 16)     >= thresh) m |= 32u;
    if ((k67 & 0xFFFFu) >= thresh) m |= 64u;
    if ((k67 >> 16)     >= thresh) m |= 128u;
    return m;
}

static constexpr int kZ2TopkHiBits  = 9;
static constexpr int kZ2TopkLoBits  = 7;
static constexpr int kZ2TopkHiBins  = 1 << kZ2TopkHiBits; // 512 (8 bins/exp -> 4 banks x 512 x u32 = 8 KB SMEM, 6 CTAs/SM!)
static constexpr int kZ2TopkLoBins  = 1 << kZ2TopkLoBits; // 128 (1 warp x 4 bins/lane, 0 syncs!)
static constexpr uint32_t kZ2TopkZeroHi = 256u;           // +0.0 / -0.0 (0x8000 >> 7)

__device__ __forceinline__ uint32_t z2_atom_add_acq_rel_gpu_u32(uint32_t* ptr, uint32_t val) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.add.u32 %0, [%1], %2;" : "=r"(prev) : "l"(ptr), "r"(val) : "memory");
    return prev;
}

// Direct hardware ATOMS.POPC.INC.32 on sm_120a (coalesces zeros & collisions in silicon in 1 instruction!)
__device__ __forceinline__ void z2_hist_add_u16x2_hi9(
    uint32_t* __restrict__ sh_bank, uint32_t k01
) {
    atomicAdd(&sh_bank[(k01 & 0xFFFFu) >> kZ2TopkLoBits], 1u);
    atomicAdd(&sh_bank[k01 >> (16 + kZ2TopkLoBits)],      1u);
}

__device__ __forceinline__ void z2_hist_add_vec8_hi9(
    uint32_t* __restrict__ sh_bank, const uint4& v
) {
    z2_hist_add_u16x2_hi9(sh_bank, qsa_half2_bits_to_sortable_u16x2(v.x));
    z2_hist_add_u16x2_hi9(sh_bank, qsa_half2_bits_to_sortable_u16x2(v.y));
    z2_hist_add_u16x2_hi9(sh_bank, qsa_half2_bits_to_sortable_u16x2(v.z));
    z2_hist_add_u16x2_hi9(sh_bank, qsa_half2_bits_to_sortable_u16x2(v.w));
}

// Warp-ballot aggregated SMEM append (32x fewer SMEM atomics in converged loops!)
__device__ __forceinline__ void z2_warp_append_i32(
    bool pred, int32_t val, uint32_t* sh_cnt, int32_t* sh_dst, uint32_t cap, int lane
) {
    const unsigned m = __ballot_sync(0xffffffffu, pred);
    if (m) {
        uint32_t base = 0u;
        if (lane == 0) base = atomicAdd(sh_cnt, static_cast<uint32_t>(__popc(m)));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (pred) {
            const uint32_t idx = base + static_cast<uint32_t>(__popc(m & ((1u << lane) - 1u)));
            if (idx < cap) sh_dst[idx] = val;
        }
    }
}

// In-register warp-shuffle assisted bitonic sort strictly in SMEM (0 generic LD/ST, 100% lane util!)
template <int BLOCK_THREADS>
__device__ __forceinline__ void z2_bitonic_sort_smem_i32(int32_t* __restrict__ sh_buf, int n, int tid) {
    constexpr int N_WARPS = BLOCK_THREADS >> 5;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int n_pow2 = 32;
    while (n_pow2 < n) n_pow2 <<= 1;
    for (int i = n + tid; i < n_pow2; i += BLOCK_THREADS) {
        sh_buf[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int n_chunks = n_pow2 >> 5;
    // Stages k = 2, 4, 8, 16, 32 entirely in warp registers via __shfl_xor_sync (compact I-cache!)
    for (int c = warp; c < n_chunks; c += N_WARPS) {
        const int idx = (c << 5) | lane;
        int32_t v = sh_buf[idx];
        #pragma unroll 1
        for (int k = 2; k <= 16; k <<= 1) {
            const bool asc = ((lane & k) == 0);
            #pragma unroll 1
            for (int j = k >> 1; j >= 1; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                const bool keep_min = ((lane & j) == 0) ? asc : !asc;
                v = keep_min ? min(v, other) : max(v, other);
            }
        }
        {
            const bool asc32 = ((c & 1) == 0);
            #pragma unroll 1
            for (int j = 16; j >= 1; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                const bool keep_min = ((lane & j) == 0) ? asc32 : !asc32;
                v = keep_min ? min(v, other) : max(v, other);
            }
        }
        sh_buf[idx] = v;
    }
    __syncthreads();

    const int half_n = n_pow2 >> 1;
    #pragma unroll 1
    for (int k = 64; k <= n_pow2; k <<= 1) {
        #pragma unroll 1
        for (int j = k >> 1; j >= 32; j >>= 1) {
            for (int p = tid; p < half_n; p += BLOCK_THREADS) {
                const int low  = p & (j - 1);
                const int i0   = ((p - low) << 1) | low;
                const int i1   = i0 | j;
                const bool asc = ((i0 & k) == 0);
                const int32_t a = sh_buf[i0];
                const int32_t b = sh_buf[i1];
                const int32_t lo = min(a, b);
                const int32_t hi = max(a, b);
                sh_buf[i0] = asc ? lo : hi;
                sh_buf[i1] = asc ? hi : lo;
            }
            __syncthreads();
        }
        // Final 5 sub-warp stages j = 16, 8, 4, 2, 1 entirely in registers!
        for (int c = warp; c < n_chunks; c += N_WARPS) {
            const int idx = (c << 5) | lane;
            int32_t v = sh_buf[idx];
            const bool asc = (((c << 5) & k) == 0);
            #pragma unroll 1
            for (int j = 16; j >= 1; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                const bool keep_min = ((lane & j) == 0) ? asc : !asc;
                v = keep_min ? min(v, other) : max(v, other);
            }
            sh_buf[idx] = v;
        }
        __syncthreads();
    }
}

template <int BLOCK_THREADS>
__device__ __forceinline__ void z2_store_i32_row(
    int32_t* __restrict__ out, const int32_t* __restrict__ sh_win_id, int B_budget, int tid
) {
    const bool vec4_ok = ((B_budget & 3) == 0)
                      && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec4_ok) {
        const int B4 = B_budget >> 2;
        const int4* src4 = reinterpret_cast<const int4*>(sh_win_id);
        int4* dst4       = reinterpret_cast<int4*>(out);
        for (int i = tid; i < B4; i += BLOCK_THREADS) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = tid; i < B_budget; i += BLOCK_THREADS) {
            out[i] = sh_win_id[i];
        }
    }
}

// Fast block prefix sum for 256 threads
__device__ __forceinline__ void z2_block_prefix_256(
    uint32_t my_cnt, uint32_t* sh_w_sum, uint32_t* sh_w_exc, int warp, int lane,
    uint32_t& my_exc, uint32_t& tot
) {
    uint32_t w_inc = my_cnt;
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
    my_exc = sh_w_exc[warp] + (w_inc - my_cnt);
    tot    = sh_w_exc[7] + sh_w_sum[7];
}

// Fast block prefix sum for 512 threads (16 warps)
__device__ __forceinline__ void z2_block_prefix_512(
    uint32_t my_cnt, uint32_t* sh_w_sum, uint32_t* sh_w_exc, int warp, int lane,
    uint32_t& my_exc, uint32_t& tot
) {
    uint32_t w_inc = my_cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t up = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += up;
    }
    if (lane == 31) sh_w_sum[warp] = w_inc;
    __syncthreads();
    if (warp == 0) {
        uint32_t ws = (lane < 16) ? sh_w_sum[lane] : 0u;
        uint32_t ws_inc = ws;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xffffffffu, ws_inc, off);
            if (lane >= off) ws_inc += up;
        }
        if (lane < 16) sh_w_exc[lane] = ws_inc - ws;
    }
    __syncthreads();
    my_exc = sh_w_exc[warp] + (w_inc - my_cnt);
    tot    = sh_w_exc[15] + sh_w_sum[15];
}

static constexpr int kZ2MaxCand = 2048;

// 1-warp 128-bin descending scan (4 bins/lane, 0 __syncthreads())
__device__ __forceinline__ void z2_scan_lo128_warp0(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    int b0, uint32_t rem1, int lane,
    uint32_t& sh_t_lo, uint32_t& sh_gt_lo, uint32_t& sh_cnt_lo
) {
    const uint32_t s4 = c0 + c1 + c2 + c3;
    uint32_t inc4 = s4;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, inc4, off);
        if (lane >= off) inc4 += up;
    }
    const uint32_t exc4 = inc4 - s4;
    if (exc4 < rem1 && inc4 >= rem1) {
        if (exc4 + c0 >= rem1) {
            sh_t_lo = static_cast<uint32_t>(b0);     sh_gt_lo = exc4;           sh_cnt_lo = c0;
        } else if (exc4 + c0 + c1 >= rem1) {
            sh_t_lo = static_cast<uint32_t>(b0 - 1); sh_gt_lo = exc4 + c0;      sh_cnt_lo = c1;
        } else if (exc4 + c0 + c1 + c2 >= rem1) {
            sh_t_lo = static_cast<uint32_t>(b0 - 2); sh_gt_lo = exc4 + c0 + c1; sh_cnt_lo = c2;
        } else {
            sh_t_lo = static_cast<uint32_t>(b0 - 3); sh_gt_lo = exc4 + c0 + c1 + c2; sh_cnt_lo = c3;
        }
    }
}

// Single peeled LDG.256 deterministic ascending overflow resolver (!compact_ok) shared by Decode & Prefill!
__device__ __forceinline__ void z2_overflow_scan_peeled_256(
    const __half* __restrict__ srow,
    int max_blk, int lead, int n16_tot, int tail_beg,
    uint32_t t_key, uint32_t t_hi_end, uint32_t gt_lo_cnt, uint32_t tie_q, uint32_t B_u32,
    int32_t* __restrict__ sh_win_id, int32_t* __restrict__ sh_tie_out,
    uint32_t* __restrict__ sh_cnt_out, uint32_t* __restrict__ sh_w_sum, uint32_t* __restrict__ sh_w_exc,
    int tid, int warp, int lane
) {
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);
    const z2_u256_t* p16     = reinterpret_cast<const z2_u256_t*>(srow + lead);
    uint32_t cur_tie = 0u;

    // 1) Leading peel [0 .. lead) (<16 elems)
    if (lead > 0) {
        uint32_t is_eq = 0u;
        if (tid < lead) {
            const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tid)));
            if (k == t_key) is_eq = 1u;
            else if (gt_lo_cnt != 0u && k > t_key && k < t_hi_end) {
                const uint32_t idx = atomicAdd(sh_cnt_out, 1u);
                if (idx < B_u32) sh_win_id[idx] = tid;
            }
        }
        if (cur_tie < tie_q) {
            uint32_t my_exc = 0u, iter_tot = 0u;
            z2_block_prefix_256(is_eq, sh_w_sum, sh_w_exc, warp, lane, my_exc, iter_tot);
            if (is_eq && (cur_tie + my_exc) < tie_q) sh_tie_out[cur_tie + my_exc] = tid;
            cur_tie = min(tie_q, cur_tie + iter_tot);
            __syncthreads();
        }
    }

    // 2) Main 32B-aligned LDG.256 ascending loop (4,096 blocks/iter!)
    for (int i16_base = 0; i16_base < n16_tot; i16_base += 256) {
        if (gt_lo_cnt == 0u && cur_tie >= tie_q) break;
        const int i16 = i16_base + tid;
        uint32_t eq_mask = 0u;
        if (i16 < n16_tot) {
            const z2_u256_t v = z2_ldg256(p16 + i16);
            const uint32_t a0 = qsa_half2_bits_to_sortable_u16x2(v.a.x);
            const uint32_t a1 = qsa_half2_bits_to_sortable_u16x2(v.a.y);
            const uint32_t a2 = qsa_half2_bits_to_sortable_u16x2(v.a.z);
            const uint32_t a3 = qsa_half2_bits_to_sortable_u16x2(v.a.w);
            const uint32_t b0 = qsa_half2_bits_to_sortable_u16x2(v.b.x);
            const uint32_t b1 = qsa_half2_bits_to_sortable_u16x2(v.b.y);
            const uint32_t b2 = qsa_half2_bits_to_sortable_u16x2(v.b.z);
            const uint32_t b3 = qsa_half2_bits_to_sortable_u16x2(v.b.w);
            const uint32_t ma = z2_vmaxu2(z2_vmaxu2(a0, a1), z2_vmaxu2(a2, a3));
            const uint32_t mb = z2_vmaxu2(z2_vmaxu2(b0, b1), z2_vmaxu2(b2, b3));
            if (z2_hmax_u16x2(z2_vmaxu2(ma, mb)) >= t_key) {
                const int blk0 = lead + (i16 << 4);
                #pragma unroll 1
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t w0 = (sub == 0) ? a0 : b0;
                    const uint32_t w1 = (sub == 0) ? a1 : b1;
                    const uint32_t w2 = (sub == 0) ? a2 : b2;
                    const uint32_t w3 = (sub == 0) ? a3 : b3;
                    const int sb = sub << 3;
                    #pragma unroll 1
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t kj = z2_extract_u16_from_u4(w0, w1, w2, w3, j);
                        if (kj == t_key) {
                            eq_mask |= (1u << (sb + j));
                        } else if (gt_lo_cnt != 0u && kj > t_key && kj < t_hi_end) {
                            const uint32_t idx = atomicAdd(sh_cnt_out, 1u);
                            if (idx < B_u32) sh_win_id[idx] = blk0 + sb + j;
                        }
                    }
                }
            }
        }
        if (cur_tie < tie_q) {
            uint32_t my_exc = 0u, iter_tot = 0u;
            z2_block_prefix_256(static_cast<uint32_t>(__popc(eq_mask)), sh_w_sum, sh_w_exc, warp, lane, my_exc, iter_tot);
            if (eq_mask != 0u && (cur_tie + my_exc) < tie_q) {
                uint32_t r = cur_tie + my_exc;
                const int blk0 = lead + (i16 << 4);
                while (eq_mask != 0u && r < tie_q) {
                    const int j = __ffs(eq_mask) - 1;
                    sh_tie_out[r++] = blk0 + j;
                    eq_mask &= (eq_mask - 1u);
                }
            }
            cur_tie = min(tie_q, cur_tie + iter_tot);
            __syncthreads();
        }
    }

    // 3) Trailing peel [tail_beg .. max_blk) (<16 elems)
    if (tail_beg < max_blk && (gt_lo_cnt != 0u || cur_tie < tie_q)) {
        const int b = tail_beg + tid;
        uint32_t is_eq = 0u;
        if (b < max_blk) {
            const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
            if (k == t_key) is_eq = 1u;
            else if (gt_lo_cnt != 0u && k > t_key && k < t_hi_end) {
                const uint32_t idx = atomicAdd(sh_cnt_out, 1u);
                if (idx < B_u32) sh_win_id[idx] = b;
            }
        }
        if (cur_tie < tie_q) {
            uint32_t my_exc = 0u, iter_tot = 0u;
            z2_block_prefix_256(is_eq, sh_w_sum, sh_w_exc, warp, lane, my_exc, iter_tot);
            if (is_eq && (cur_tie + my_exc) < tie_q) sh_tie_out[cur_tie + my_exc] = b;
            cur_tie = min(tie_q, cur_tie + iter_tot);
            __syncthreads();
        }
    }
    __syncthreads();
    const uint32_t base_out = *sh_cnt_out;
    for (uint32_t i = static_cast<uint32_t>(tid); i < tie_q; i += 256u) {
        if (base_out + i < B_u32) sh_win_id[base_out + i] = sh_tie_out[i];
    }
    __syncthreads();
}

// Wave Z2a Single-CTA 1-Pass Register-Cached Decode Kernel (`n_blocks <= 16384`, incl. DMTP NB=8192!)
//   - 11.2 KB SMEM -> 6 CTAs/SM (48 warps/SM!), 32B-peeled LDG.256, hardware ATOMS.POPC.INC.32!
//   - For `n16_tot <= 512` (max_blk <= ~8192, covers DMTP NB=8192!): 1-PASS 100% register-cached (2x LDG.256)!
__global__ void __launch_bounds__(256, 4) qsa_topk_z2_single_reg_kernel(
    const __half* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;
    if (max_blk <= B_budget) {
        qsa_topk_z1_fill_row<256>(out, max_blk, B_budget, tid);
        return;
    }

    union SingleUnion {
        alignas(16) uint32_t hist[4][kZ2TopkHiBins]; // 8 KB (4 banks x 512 x u32 -> 2 warps/bank!)
        alignas(16) uint32_t cand[kZ2MaxCand];       // 8 KB (reused in-place for tie sort!)
    };
    __shared__ SingleUnion sh_u;
    __shared__ uint32_t sh_lo_hist[2][kZ2TopkLoBins]; // 1 KB
    __shared__ alignas(16) int32_t sh_win_id[512];    // 2 KB
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_t_hi;
    __shared__ uint32_t sh_cnt_eq_hi;
    __shared__ uint32_t sh_rem1;
    __shared__ uint32_t sh_t_lo;
    __shared__ uint32_t sh_gt_lo;
    __shared__ uint32_t sh_cnt_lo;
    __shared__ uint32_t sh_cnt_out;
    __shared__ uint32_t sh_cnt_cand;

    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* h4 = reinterpret_cast<uint4*>(sh_u.hist);
        h4[tid]       = z4;
        h4[tid + 256] = z4;
        sh_lo_hist[tid >> 7][tid & 127] = 0u;
        if (tid == 0) { sh_cnt_out = 0u; sh_cnt_cand = 0u; }
    }
    __syncthreads();

    uint32_t* const sh_bank = sh_u.hist[warp & 3];
    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(srow);
    const int lead     = min(max_blk, static_cast<int>((16u - ((addr >> 1) & 15u)) & 15u));
    const int rem_blk  = max_blk - lead;
    const int n16_tot  = rem_blk >> 4;
    const int tail_beg = lead + (n16_tot << 4);
    const z2_u256_t* p16     = reinterpret_cast<const z2_u256_t*>(srow + lead);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    const bool reg_cached = (n16_tot <= 512);
    uint4 rk0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rk1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rk2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rk3 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t th_max = 0u;

    auto cvt_u4_hist = [&](const uint4& raw, uint4& rk_out) {
        rk_out.x = qsa_half2_bits_to_sortable_u16x2(raw.x);
        rk_out.y = qsa_half2_bits_to_sortable_u16x2(raw.y);
        rk_out.z = qsa_half2_bits_to_sortable_u16x2(raw.z);
        rk_out.w = qsa_half2_bits_to_sortable_u16x2(raw.w);
        z2_hist_add_u16x2_hi9(sh_bank, rk_out.x);
        z2_hist_add_u16x2_hi9(sh_bank, rk_out.y);
        z2_hist_add_u16x2_hi9(sh_bank, rk_out.z);
        z2_hist_add_u16x2_hi9(sh_bank, rk_out.w);
        const uint32_t m2 = z2_vmaxu2(z2_vmaxu2(rk_out.x, rk_out.y), z2_vmaxu2(rk_out.z, rk_out.w));
        th_max = max(th_max, z2_hmax_u16x2(m2));
    };

    if (tid < lead) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tid)));
        atomicAdd(&sh_bank[k >> kZ2TopkLoBits], 1u);
    }
    if (reg_cached) {
        if (tid < n16_tot) {
            const z2_u256_t v = z2_ldg256(p16 + tid);
            cvt_u4_hist(v.a, rk0);
            cvt_u4_hist(v.b, rk1);
        }
        if (tid + 256 < n16_tot) {
            const z2_u256_t v = z2_ldg256(p16 + tid + 256);
            cvt_u4_hist(v.a, rk2);
            cvt_u4_hist(v.b, rk3);
        }
    } else {
        for (int i16 = tid; i16 < n16_tot; i16 += 256) {
            const z2_u256_t v = z2_ldg256(p16 + i16);
            z2_hist_add_vec8_hi9(sh_bank, v.a);
            z2_hist_add_vec8_hi9(sh_bank, v.b);
        }
    }
    if (tail_beg + tid < max_blk) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail_beg + tid)));
        atomicAdd(&sh_bank[k >> kZ2TopkLoBits], 1u);
    }
    __syncthreads();

    // 512-bin descending scan across 4 banks (2 bins/thread across 256 threads!)
    const int b0 = (kZ2TopkHiBins - 1) - (tid << 1);
    const int b1 = b0 - 1;
    const uint32_t c0 = sh_u.hist[0][b0] + sh_u.hist[1][b0] + sh_u.hist[2][b0] + sh_u.hist[3][b0];
    const uint32_t c1 = sh_u.hist[0][b1] + sh_u.hist[1][b1] + sh_u.hist[2][b1] + sh_u.hist[3][b1];
    const uint32_t sum2 = c0 + c1;
    uint32_t blk_exc = 0u, tot_h = 0u;
    z2_block_prefix_256(sum2, sh_w_sum, sh_w_exc, warp, lane, blk_exc, tot_h);
    const uint32_t blk_inc = blk_exc + sum2;
    const uint32_t B_u32   = static_cast<uint32_t>(B_budget);
    if (blk_exc < B_u32 && blk_inc >= B_u32) {
        if (blk_exc + c0 >= B_u32) {
            sh_t_hi = static_cast<uint32_t>(b0); sh_cnt_eq_hi = c0; sh_rem1 = B_u32 - blk_exc;
        } else {
            sh_t_hi = static_cast<uint32_t>(b1); sh_cnt_eq_hi = c1; sh_rem1 = B_u32 - (blk_exc + c0);
        }
    }
    __syncthreads();

    const uint32_t t_hi      = sh_t_hi;
    const uint32_t t_hi_lo   = t_hi << kZ2TopkLoBits;
    const uint32_t t_hi_end  = (t_hi + 1u) << kZ2TopkLoBits;
    const uint32_t cnt_eq_hi = sh_cnt_eq_hi;
    const uint32_t rem1      = sh_rem1;
    const bool exact_hi      = (cnt_eq_hi == rem1);
    const bool compact_ok    = (!exact_hi) && (cnt_eq_hi <= static_cast<uint32_t>(kZ2MaxCand));
    const int  l_bank        = warp & 1;

    auto emit_u4_keys = [&](uint32_t k01, uint32_t k23, uint32_t k45, uint32_t k67, int blk0) {
        uint32_t ge_mask = z2_ge_mask_u4(k01, k23, k45, k67, t_hi_lo);
        while (ge_mask != 0u) {
            const int j = __ffs(ge_mask) - 1;
            ge_mask &= (ge_mask - 1u);
            const uint32_t k = z2_extract_u16_from_u4(k01, k23, k45, k67, j);
            const int blk_id = blk0 + j;
            if (exact_hi || k >= t_hi_end) {
                const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                if (idx < B_u32) sh_win_id[idx] = blk_id;
            } else {
                const uint32_t lo = k & 127u;
                if (compact_ok) {
                    const uint32_t cidx = atomicAdd(&sh_cnt_cand, 1u);
                    if (cidx < static_cast<uint32_t>(kZ2MaxCand)) sh_u.cand[cidx] = (lo << 25) | static_cast<uint32_t>(blk_id);
                }
                atomicAdd(&sh_lo_hist[l_bank][lo], 1u);
            }
        }
    };

    auto emit_scalar = [&](uint32_t k, int blk_id) {
        if (k < t_hi_lo) return;
        if (exact_hi || k >= t_hi_end) {
            const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
            if (idx < B_u32) sh_win_id[idx] = blk_id;
        } else {
            const uint32_t lo = k & 127u;
            if (compact_ok) {
                const uint32_t cidx = atomicAdd(&sh_cnt_cand, 1u);
                if (cidx < static_cast<uint32_t>(kZ2MaxCand)) sh_u.cand[cidx] = (lo << 25) | static_cast<uint32_t>(blk_id);
            }
            atomicAdd(&sh_lo_hist[l_bank][lo], 1u);
        }
    };

    if (tid < lead) {
        emit_scalar(static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tid))), tid);
    }
    if (reg_cached) {
        if (th_max >= t_hi_lo) {
            #pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const int i16 = tid + ((q >= 2) ? 256 : 0);
                if (i16 < n16_tot) {
                    const uint4 r = (q == 0) ? rk0 : ((q == 1) ? rk1 : ((q == 2) ? rk2 : rk3));
                    const uint32_t m2 = z2_vmaxu2(z2_vmaxu2(r.x, r.y), z2_vmaxu2(r.z, r.w));
                    if (z2_hmax_u16x2(m2) >= t_hi_lo) {
                        emit_u4_keys(r.x, r.y, r.z, r.w, lead + (i16 << 4) + ((q & 1) << 3));
                    }
                }
            }
        }
    } else {
        for (int i16 = tid; i16 < n16_tot; i16 += 256) {
            const z2_u256_t v = z2_ldg256(p16 + i16);
            const uint32_t a0 = qsa_half2_bits_to_sortable_u16x2(v.a.x);
            const uint32_t a1 = qsa_half2_bits_to_sortable_u16x2(v.a.y);
            const uint32_t a2 = qsa_half2_bits_to_sortable_u16x2(v.a.z);
            const uint32_t a3 = qsa_half2_bits_to_sortable_u16x2(v.a.w);
            const uint32_t bb0 = qsa_half2_bits_to_sortable_u16x2(v.b.x);
            const uint32_t bb1 = qsa_half2_bits_to_sortable_u16x2(v.b.y);
            const uint32_t bb2 = qsa_half2_bits_to_sortable_u16x2(v.b.z);
            const uint32_t bb3 = qsa_half2_bits_to_sortable_u16x2(v.b.w);
            const uint32_t ma = z2_vmaxu2(z2_vmaxu2(a0, a1), z2_vmaxu2(a2, a3));
            const uint32_t mb = z2_vmaxu2(z2_vmaxu2(bb0, bb1), z2_vmaxu2(bb2, bb3));
            if (z2_hmax_u16x2(z2_vmaxu2(ma, mb)) >= t_hi_lo) {
                const int blk0 = lead + (i16 << 4);
                #pragma unroll 1
                for (int sub = 0; sub < 2; ++sub) {
                    if (z2_hmax_u16x2(sub == 0 ? ma : mb) >= t_hi_lo) {
                        emit_u4_keys(sub == 0 ? a0 : bb0, sub == 0 ? a1 : bb1,
                                     sub == 0 ? a2 : bb2, sub == 0 ? a3 : bb3,
                                     blk0 + (sub << 3));
                    }
                }
            }
        }
    }
    if (tail_beg + tid < max_blk) {
        emit_scalar(static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail_beg + tid))), tail_beg + tid);
    }
    __syncthreads();

    if (!exact_hi) {
        if (warp == 0) {
            const int lb0 = (kZ2TopkLoBins - 1) - (lane << 2);
            z2_scan_lo128_warp0(
                sh_lo_hist[0][lb0 - 0] + sh_lo_hist[1][lb0 - 0],
                sh_lo_hist[0][lb0 - 1] + sh_lo_hist[1][lb0 - 1],
                sh_lo_hist[0][lb0 - 2] + sh_lo_hist[1][lb0 - 2],
                sh_lo_hist[0][lb0 - 3] + sh_lo_hist[1][lb0 - 3],
                lb0, rem1, lane, sh_t_lo, sh_gt_lo, sh_cnt_lo);
        }
        __syncthreads();

        const uint32_t t_lo      = sh_t_lo;
        const uint32_t gt_lo_cnt = sh_gt_lo;
        const uint32_t cnt_eq_lo = sh_cnt_lo;
        const uint32_t tie_q     = rem1 - gt_lo_cnt;

        if (compact_ok) {
            const uint32_t n_cand = min(sh_cnt_cand, static_cast<uint32_t>(kZ2MaxCand));
            const uint32_t n_loop = (n_cand + 255u) & ~255u;
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_loop; i += 256u) {
                bool is_w = false;
                int32_t b = 0;
                if (i < n_cand) {
                    const uint32_t entry = sh_u.cand[i];
                    const uint32_t lo    = entry >> 25;
                    b = static_cast<int32_t>(entry & 0x01FFFFFFu);
                    if (lo > t_lo || (lo == t_lo && cnt_eq_lo == tie_q)) is_w = true;
                    sh_u.cand[i] = (lo == t_lo) ? static_cast<uint32_t>(b) : 0x7FFFFFFFu;
                }
                z2_warp_append_i32(is_w, b, &sh_cnt_out, sh_win_id, B_u32, lane);
            }
            __syncthreads();
            if (cnt_eq_lo > tie_q) {
                int32_t* tie_in_place = reinterpret_cast<int32_t*>(sh_u.cand);
                z2_bitonic_sort_smem_i32<256>(tie_in_place, static_cast<int>(n_cand), tid);
                const uint32_t base_out = sh_cnt_out;
                for (uint32_t i = static_cast<uint32_t>(tid); i < tie_q; i += 256u) {
                    if (base_out + i < B_u32) sh_win_id[base_out + i] = tie_in_place[i];
                }
                __syncthreads();
            }
        } else {
            z2_overflow_scan_peeled_256(
                srow, max_blk, lead, n16_tot, tail_beg,
                t_hi_lo | t_lo, t_hi_end, gt_lo_cnt, tie_q, B_u32,
                sh_win_id, reinterpret_cast<int32_t*>(sh_u.cand),
                &sh_cnt_out, sh_w_sum, sh_w_exc, tid, warp, lane);
        }
    }

    z2_bitonic_sort_smem_i32<256>(sh_win_id, B_budget, tid);
    z2_store_i32_row<256>(out, sh_win_id, B_budget, tid);
}

// Wave Z2a Stage 1: Multi-CTA 4-Banked 9-bit Hardware ATOMS.POPC.INC.32 + 32B-Peeled LDG.256 (8.3 KB SMEM -> 6 CTAs/SM!)
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 6) qsa_topk_z2_p1_kernel(
    const __half* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T || s >= S) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    if (max_blk <= B_budget) {
        if (s == 0) {
            qsa_topk_z1_fill_row<256>(sparse_blocks + static_cast<size_t>(t) * B_budget, max_blk, B_budget, tid);
            if (tid == 0) g_y1_topk_meta[t][7] = 2u;
        }
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    __shared__ alignas(16) uint32_t sh_hist[4][kZ2TopkHiBins]; // 8 KB (4 banks x 512 x u32 -> 2 warps/bank, 6 CTAs/SM!)
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ int      sh_is_last;

    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* h4 = reinterpret_cast<uint4*>(sh_hist);
        h4[tid]       = z4;
        h4[tid + 256] = z4;
    }
    __syncthreads();

    uint32_t* const sh_bank = sh_hist[warp & 3];
    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(srow);
    const int lead     = min(max_blk, static_cast<int>((16u - ((addr >> 1) & 15u)) & 15u));
    const int rem_blk  = max_blk - lead;
    const int n16_tot  = rem_blk >> 4;
    const int tail_beg = lead + (n16_tot << 4);
    const z2_u256_t* p16     = reinterpret_cast<const z2_u256_t*>(srow + lead);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    uint32_t my_zeros = 0u;
    auto hist_u16x2_z = [&](uint32_t k01) {
        const uint32_t lo = k01 & 0xFFFFu;
        const uint32_t hi = k01 >> 16;
        if (lo == 0x8000u) ++my_zeros; else atomicAdd(&sh_bank[lo >> kZ2TopkLoBits], 1u);
        if (hi == 0x8000u) ++my_zeros; else atomicAdd(&sh_bank[hi >> kZ2TopkLoBits], 1u);
    };
    if (s == 0 && tid < lead) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tid)));
        if (k == 0x8000u) ++my_zeros; else atomicAdd(&sh_bank[k >> kZ2TopkLoBits], 1u);
    }
    const int i16_beg = (n16_tot * s) / S;
    const int i16_end = (n16_tot * (s + 1)) / S;
    for (int i16 = i16_beg + tid; i16 < i16_end; i16 += 256) {
        const z2_u256_t v = z2_ldg256(p16 + i16);
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.a.x));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.a.y));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.a.z));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.a.w));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.b.x));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.b.y));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.b.z));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.b.w));
    }
    if (s == S - 1 && (tail_beg + tid) < max_blk) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail_beg + tid)));
        if (k == 0x8000u) ++my_zeros; else atomicAdd(&sh_bank[k >> kZ2TopkLoBits], 1u);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) my_zeros += __shfl_down_sync(0xffffffffu, my_zeros, o);
    if (lane == 0 && my_zeros != 0u) atomicAdd(&sh_bank[kZ2TopkZeroHi], my_zeros);
    __syncthreads();

    // Flush ONLY 512 bins (2 bins/thread -> 2x fewer global L2 atomics than 10-bit!)
    {
        const int b0 = tid << 1;
        const uint32_t s0 = sh_hist[0][b0]     + sh_hist[1][b0]     + sh_hist[2][b0]     + sh_hist[3][b0];
        const uint32_t s1 = sh_hist[0][b0 + 1] + sh_hist[1][b0 + 1] + sh_hist[2][b0 + 1] + sh_hist[3][b0 + 1];
        if (s0) atomicAdd(&g_y1_topk_hi_hist[t][b0],     s0);
        if (s1) atomicAdd(&g_y1_topk_hi_hist[t][b0 + 1], s1);
    }

    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = z2_atom_add_acq_rel_gpu_u32(&g_y1_topk_done[t][0], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(S - 1)) ? 1 : 0;
        if (sh_is_last) g_y1_topk_done[t][0] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    // Last CTA: coalesced 128-thread uint4 load + self-clear of 512-bin global histogram (2 KB!)
    if (tid < 128) {
        uint4* g4 = reinterpret_cast<uint4*>(g_y1_topk_hi_hist[t]);
        uint4* s4 = reinterpret_cast<uint4*>(sh_hist[0]);
        s4[tid] = g4[tid];
        g4[tid] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int b0 = (kZ2TopkHiBins - 1) - (tid << 1);
    const int b1 = b0 - 1;
    const uint32_t c0 = sh_hist[0][b0];
    const uint32_t c1 = sh_hist[0][b1];
    const uint32_t sum2 = c0 + c1;
    uint32_t blk_exc = 0u, tot_h = 0u;
    z2_block_prefix_256(sum2, sh_w_sum, sh_w_exc, warp, lane, blk_exc, tot_h);
    const uint32_t blk_inc = blk_exc + sum2;
    const uint32_t B_u32   = static_cast<uint32_t>(B_budget);
    if (blk_exc < B_u32 && blk_inc >= B_u32) {
        if (blk_exc + c0 >= B_u32) {
            g_y1_topk_meta[t][0] = static_cast<uint32_t>(b0);
            g_y1_topk_meta[t][1] = blk_exc;
            g_y1_topk_meta[t][2] = c0;
            g_y1_topk_meta[t][3] = B_u32 - blk_exc;
            g_y1_topk_meta[t][7] = 0u;
        } else {
            g_y1_topk_meta[t][0] = static_cast<uint32_t>(b1);
            g_y1_topk_meta[t][1] = blk_exc + c0;
            g_y1_topk_meta[t][2] = c1;
            g_y1_topk_meta[t][3] = B_u32 - (blk_exc + c0);
            g_y1_topk_meta[t][7] = 0u;
        }
    }
    if constexpr (USE_PDL) {
        __syncthreads();
        qsa_topk_z1_pdl_trigger();
    }
}

// Wave Z2a Stage 2: 32B-Peeled LDG.256 + 10.3 KB SMEM (6 CTAs/SM!) + Compact SASS + ZERO p3 launch!
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 5) qsa_topk_z2_p2_kernel(
    const __half* __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T || s >= S) return;
    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    if constexpr (USE_PDL) {
        if (max_blk <= B_budget) return;
    }

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int l_bank = warp & 1;

    union P2Union {
        struct {
            uint32_t lo_loc[2][kZ2TopkLoBins]; // 1 KB
            uint32_t cand_loc[512];            // 2 KB
        } scan;
        alignas(16) int32_t tie_smem[kZ2MaxCand]; // 8 KB (ALL <=2048 ties stay in SMEM!)
    };
    __shared__ P2Union sh_u;
    __shared__ alignas(16) int32_t sh_win_id[512]; // 2 KB
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_t_lo;
    __shared__ uint32_t sh_gt_lo;
    __shared__ uint32_t sh_cnt_lo;
    __shared__ uint32_t sh_n_win;
    __shared__ uint32_t sh_n_cand;
    __shared__ uint32_t sh_cnt_out;
    __shared__ uint32_t sh_cnt_tie;
    __shared__ uint32_t sh_loc_win;
    __shared__ uint32_t sh_loc_cand;
    __shared__ uint32_t sh_g_win_base;
    __shared__ uint32_t sh_g_cand_base;
    __shared__ int      sh_is_last;

    sh_u.scan.lo_loc[tid >> 7][tid & 127] = 0u;
    if (tid == 0) { sh_loc_win = 0u; sh_loc_cand = 0u; }
    if constexpr (USE_PDL) qsa_topk_z1_pdl_wait();
    if (g_y1_topk_meta[t][7] != 0u) return;

    const uint32_t t_hi      = g_y1_topk_meta[t][0];
    const uint32_t t_hi_lo   = t_hi << kZ2TopkLoBits;
    const uint32_t t_hi_end  = (t_hi + 1u) << kZ2TopkLoBits;
    const uint32_t cnt_eq_hi = g_y1_topk_meta[t][2];
    const uint32_t rem1      = g_y1_topk_meta[t][3];
    const uint32_t B_u32     = static_cast<uint32_t>(B_budget);

    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(srow);
    const int lead     = min(max_blk, static_cast<int>((16u - ((addr >> 1) & 15u)) & 15u));
    const int rem_blk  = max_blk - lead;
    const int n16_tot  = rem_blk >> 4;
    const int tail_beg = lead + (n16_tot << 4);
    const z2_u256_t* p16     = reinterpret_cast<const z2_u256_t*>(srow + lead);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    __syncthreads();

    const bool exact_hi   = (cnt_eq_hi == rem1);
    const bool compact_ok = (!exact_hi) && (cnt_eq_hi <= static_cast<uint32_t>(kZ2MaxCand));

    auto emit_one = [&](uint32_t k, int blk_id) {
        if (exact_hi || k >= t_hi_end) {
            const uint32_t lidx = atomicAdd(&sh_loc_win, 1u);
            if (lidx < 512u) {
                sh_win_id[lidx] = blk_id;
            } else {
                const uint32_t idx = atomicAdd(&g_y1_topk_meta[t][4], 1u);
                if (idx < B_u32) g_s3_topk_win[t][idx] = blk_id;
            }
        } else {
            const uint32_t lo = k & 127u;
            if (compact_ok) {
                const uint32_t packed = (lo << 25) | static_cast<uint32_t>(blk_id);
                const uint32_t lidx = atomicAdd(&sh_loc_cand, 1u);
                if (lidx < 512u) {
                    sh_u.scan.cand_loc[lidx] = packed;
                } else {
                    const uint32_t cidx = atomicAdd(&g_y1_topk_meta[t][5], 1u);
                    if (cidx < static_cast<uint32_t>(kZ2MaxCand)) g_s3_topk_cand[t][cidx] = packed;
                }
            }
            atomicAdd(&sh_u.scan.lo_loc[l_bank][lo], 1u);
        }
    };

    if (s == 0 && tid < lead) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tid)));
        if (k >= t_hi_lo) emit_one(k, tid);
    }
    const int i16_beg = (n16_tot * s) / S;
    const int i16_end = (n16_tot * (s + 1)) / S;
    for (int i16 = i16_beg + tid; i16 < i16_end; i16 += 256) {
        const z2_u256_t v = z2_ldg256(p16 + i16);
        const uint32_t a0 = qsa_half2_bits_to_sortable_u16x2(v.a.x);
        const uint32_t a1 = qsa_half2_bits_to_sortable_u16x2(v.a.y);
        const uint32_t a2 = qsa_half2_bits_to_sortable_u16x2(v.a.z);
        const uint32_t a3 = qsa_half2_bits_to_sortable_u16x2(v.a.w);
        const uint32_t b0 = qsa_half2_bits_to_sortable_u16x2(v.b.x);
        const uint32_t b1 = qsa_half2_bits_to_sortable_u16x2(v.b.y);
        const uint32_t b2 = qsa_half2_bits_to_sortable_u16x2(v.b.z);
        const uint32_t b3 = qsa_half2_bits_to_sortable_u16x2(v.b.w);
        const uint32_t ma = z2_vmaxu2(z2_vmaxu2(a0, a1), z2_vmaxu2(a2, a3));
        const uint32_t mb = z2_vmaxu2(z2_vmaxu2(b0, b1), z2_vmaxu2(b2, b3));
        if (z2_hmax_u16x2(z2_vmaxu2(ma, mb)) >= t_hi_lo) {
            const int blk0 = lead + (i16 << 4);
            #pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                if (z2_hmax_u16x2(sub == 0 ? ma : mb) >= t_hi_lo) {
                    const uint32_t w0 = (sub == 0) ? a0 : b0;
                    const uint32_t w1 = (sub == 0) ? a1 : b1;
                    const uint32_t w2 = (sub == 0) ? a2 : b2;
                    const uint32_t w3 = (sub == 0) ? a3 : b3;
                    uint32_t ge_mask = z2_ge_mask_u4(w0, w1, w2, w3, t_hi_lo);
                    while (ge_mask != 0u) {
                        const int j = __ffs(ge_mask) - 1;
                        ge_mask &= (ge_mask - 1u);
                        emit_one(z2_extract_u16_from_u4(w0, w1, w2, w3, j), blk0 + (sub << 3) + j);
                    }
                }
            }
        }
    }
    if (s == S - 1 && (tail_beg + tid) < max_blk) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail_beg + tid)));
        if (k >= t_hi_lo) emit_one(k, tail_beg + tid);
    }
    __syncthreads();

    // Flush CTA-local staged winners & candidates in ONE global atomicAdd per CTA!
    const uint32_t n_lw = min(sh_loc_win, 512u);
    const uint32_t n_lc = min(sh_loc_cand, 512u);
    if (tid == 0) {
        sh_g_win_base  = (n_lw > 0u) ? atomicAdd(&g_y1_topk_meta[t][4], n_lw) : 0u;
        sh_g_cand_base = (n_lc > 0u) ? atomicAdd(&g_y1_topk_meta[t][5], n_lc) : 0u;
    }
    __syncthreads();
    const uint32_t wb = sh_g_win_base;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_lw; i += 256u) {
        if (wb + i < B_u32) g_s3_topk_win[t][wb + i] = sh_win_id[i];
    }
    const uint32_t cb = sh_g_cand_base;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_lc; i += 256u) {
        if (cb + i < static_cast<uint32_t>(kZ2MaxCand)) g_s3_topk_cand[t][cb + i] = sh_u.scan.cand_loc[i];
    }
    if (!exact_hi && tid < kZ2TopkLoBins) {
        const uint32_t c = sh_u.scan.lo_loc[0][tid] + sh_u.scan.lo_loc[1][tid];
        if (c > 0u) atomicAdd(&g_s3_topk_lo_hist[t][tid], c);
    }

    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = z2_atom_add_acq_rel_gpu_u32(&g_y1_topk_done[t][1], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(S - 1)) ? 1 : 0;
        if (sh_is_last) g_y1_topk_done[t][1] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last CTA: 1-warp 128-bin descending scan + self-clear of g_s3_topk_lo_hist[t][0..127]!
    if (!exact_hi && warp == 0) {
        const int lb0 = (kZ2TopkLoBins - 1) - (lane << 2);
        const uint32_t c0 = g_s3_topk_lo_hist[t][lb0 - 0];
        const uint32_t c1 = g_s3_topk_lo_hist[t][lb0 - 1];
        const uint32_t c2 = g_s3_topk_lo_hist[t][lb0 - 2];
        const uint32_t c3 = g_s3_topk_lo_hist[t][lb0 - 3];
        g_s3_topk_lo_hist[t][lb0 - 0] = 0u;
        g_s3_topk_lo_hist[t][lb0 - 1] = 0u;
        g_s3_topk_lo_hist[t][lb0 - 2] = 0u;
        g_s3_topk_lo_hist[t][lb0 - 3] = 0u;
        z2_scan_lo128_warp0(c0, c1, c2, c3, lb0, rem1, lane, sh_t_lo, sh_gt_lo, sh_cnt_lo);
    }
    if (tid == 0) {
        const uint32_t nw = min(g_y1_topk_meta[t][4], B_u32);
        const uint32_t nc = min(g_y1_topk_meta[t][5], static_cast<uint32_t>(kZ2MaxCand));
        sh_n_win   = nw;
        sh_n_cand  = nc;
        sh_cnt_out = nw;
        sh_cnt_tie = 0u;
        g_y1_topk_meta[t][4] = 0u;
        g_y1_topk_meta[t][5] = 0u;
        g_y1_topk_meta[t][7] = 2u;
    }
    __syncthreads();

    const uint32_t n_win  = sh_n_win;
    const uint32_t n_cand = sh_n_cand;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_win; i += 256u) {
        sh_win_id[i] = g_s3_topk_win[t][i];
    }
    __syncthreads();

    if (!exact_hi) {
        const uint32_t t_lo      = sh_t_lo;
        const uint32_t gt_lo_cnt = sh_gt_lo;
        const uint32_t cnt_eq_lo = sh_cnt_lo;
        const uint32_t tie_q     = rem1 - gt_lo_cnt;

        if (compact_ok) {
            const uint32_t n_loop = (n_cand + 255u) & ~255u;
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_loop; i += 256u) {
                bool is_w = false, is_t = false;
                int32_t b = 0;
                if (i < n_cand) {
                    const uint32_t entry = g_s3_topk_cand[t][i];
                    const uint32_t lo    = entry >> 25;
                    b = static_cast<int32_t>(entry & 0x01FFFFFFu);
                    if (lo > t_lo || (lo == t_lo && cnt_eq_lo == tie_q)) is_w = true;
                    else if (lo == t_lo) is_t = true;
                }
                z2_warp_append_i32(is_w, b, &sh_cnt_out, sh_win_id, B_u32, lane);
                z2_warp_append_i32(is_t, b, &sh_cnt_tie, sh_u.tie_smem, static_cast<uint32_t>(kZ2MaxCand), lane);
            }
            __syncthreads();
            if (cnt_eq_lo > tie_q) {
                const int n_tie = static_cast<int>(min(sh_cnt_tie, static_cast<uint32_t>(kZ2MaxCand)));
                z2_bitonic_sort_smem_i32<256>(sh_u.tie_smem, n_tie, tid);
                const uint32_t base_out = sh_cnt_out;
                for (uint32_t i = static_cast<uint32_t>(tid); i < tie_q && i < static_cast<uint32_t>(n_tie); i += 256u) {
                    if (base_out + i < B_u32) sh_win_id[base_out + i] = sh_u.tie_smem[i];
                }
                __syncthreads();
            }
        } else {
            z2_overflow_scan_peeled_256(
                srow, max_blk, lead, n16_tot, tail_beg,
                t_hi_lo | t_lo, t_hi_end, gt_lo_cnt, tie_q, B_u32,
                sh_win_id, sh_u.tie_smem,
                &sh_cnt_out, sh_w_sum, sh_w_exc, tid, warp, lane);
        }
    }

    z2_bitonic_sort_smem_i32<256>(sh_win_id, B_budget, tid);
    z2_store_i32_row<256>(sparse_blocks + static_cast<size_t>(t) * B_budget, sh_win_id, B_budget, tid);
}

// Wave Z5 Single-CTA 1-Pass Register-Cached 512-Thread FP16 Top-K (covers up to n_blocks <= 24,576 = 98K ctx in 1 pass!)
//   - 12.1 KB static SMEM (`<= 48 KB`, 3 CTAs/SM), 0 B spills, 32B-peeled LDG.256, 0 global atomics!
//   - Eliminates the `n_blocks=17,408 > 16,384` cliff where DMTP `64K` fell into 2-launch `z2_p1 + z2_p2` (`148.5 us/r`!)
static __global__ void __launch_bounds__(512, 2) qsa_topk_fp16_z5_1pass_512_kernel(
    const __half*  __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t*       __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;
    if (max_blk <= B_budget) {
        qsa_topk_z1_fill_row<512>(out, max_blk, B_budget, tid);
        return;
    }

    union SingleUnion512 {
        alignas(16) uint32_t hist[4][kZ2TopkHiBins]; // 8 KB (4 banks x 512 x u32)
        alignas(16) uint32_t cand[kZ2MaxCand];       // 8 KB (reused in-place for tie sort)
    };
    __shared__ SingleUnion512 sh_u;
    __shared__ uint32_t sh_lo_hist[2][kZ2TopkLoBins]; // 1 KB
    __shared__ alignas(16) int32_t sh_win_id[512];    // 2 KB
    __shared__ uint32_t sh_w_sum[16];
    __shared__ uint32_t sh_w_exc[16];
    __shared__ uint32_t sh_t_hi;
    __shared__ uint32_t sh_cnt_eq_hi;
    __shared__ uint32_t sh_rem1;
    __shared__ uint32_t sh_t_lo;
    __shared__ uint32_t sh_gt_lo;
    __shared__ uint32_t sh_cnt_lo;
    __shared__ uint32_t sh_cnt_out;
    __shared__ uint32_t sh_cnt_cand;

    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* h4 = reinterpret_cast<uint4*>(sh_u.hist);
        h4[tid] = z4;
        if (tid < 256) sh_lo_hist[tid >> 7][tid & 127] = 0u;
        if (tid == 0) { sh_cnt_out = 0u; sh_cnt_cand = 0u; }
    }
    __syncthreads();

    uint32_t* const sh_bank = sh_u.hist[warp & 3];
    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(srow);
    const int lead     = min(max_blk, static_cast<int>((16u - ((addr >> 1) & 15u)) & 15u));
    const int rem_blk  = max_blk - lead;
    const int n16_tot  = rem_blk >> 4;
    const int tail_beg = lead + (n16_tot << 4);
    const z2_u256_t* p16     = reinterpret_cast<const z2_u256_t*>(srow + lead);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    // 512T x 3 LDG.256 (48 FP16s/thread = 24 u32 regs) = 24,576 blocks (98K ctx!) in ONE SINGLE PASS!
    const bool reg_cached = (n16_tot <= 1536);
    uint4 rk0 = make_uint4(0u, 0u, 0u, 0u), rk1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rk2 = make_uint4(0u, 0u, 0u, 0u), rk3 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rk4 = make_uint4(0u, 0u, 0u, 0u), rk5 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t th_max = 0u;
    uint32_t my_zeros = 0u;

    auto hist_u16x2_z = [&](uint32_t k01) {
        const uint32_t lo = k01 & 0xFFFFu;
        const uint32_t hi = k01 >> 16;
        if (lo == 0x8000u) ++my_zeros; else atomicAdd(&sh_bank[lo >> kZ2TopkLoBits], 1u);
        if (hi == 0x8000u) ++my_zeros; else atomicAdd(&sh_bank[hi >> kZ2TopkLoBits], 1u);
    };

    auto cvt_u4_hist = [&](const uint4& raw, uint4& rk_out) {
        rk_out.x = qsa_half2_bits_to_sortable_u16x2(raw.x);
        rk_out.y = qsa_half2_bits_to_sortable_u16x2(raw.y);
        rk_out.z = qsa_half2_bits_to_sortable_u16x2(raw.z);
        rk_out.w = qsa_half2_bits_to_sortable_u16x2(raw.w);
        hist_u16x2_z(rk_out.x);
        hist_u16x2_z(rk_out.y);
        hist_u16x2_z(rk_out.z);
        hist_u16x2_z(rk_out.w);
        const uint32_t m2 = z2_vmaxu2(z2_vmaxu2(rk_out.x, rk_out.y), z2_vmaxu2(rk_out.z, rk_out.w));
        th_max = max(th_max, z2_hmax_u16x2(m2));
    };

    if (tid < lead) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tid)));
        if (k == 0x8000u) ++my_zeros; else atomicAdd(&sh_bank[k >> kZ2TopkLoBits], 1u);
    }
    if (reg_cached) {
        if (tid < n16_tot) {
            const z2_u256_t v = z2_ldg256(p16 + tid);
            cvt_u4_hist(v.a, rk0); cvt_u4_hist(v.b, rk1);
        }
        if (tid + 512 < n16_tot) {
            const z2_u256_t v = z2_ldg256(p16 + tid + 512);
            cvt_u4_hist(v.a, rk2); cvt_u4_hist(v.b, rk3);
        }
        if (tid + 1024 < n16_tot) {
            const z2_u256_t v = z2_ldg256(p16 + tid + 1024);
            cvt_u4_hist(v.a, rk4); cvt_u4_hist(v.b, rk5);
        }
    } else {
        for (int i16 = tid; i16 < n16_tot; i16 += 512) {
            const z2_u256_t v = z2_ldg256(p16 + i16);
            hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.a.x));
            hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.a.y));
            hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.a.z));
            hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.a.w));
            hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.b.x));
            hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.b.y));
            hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.b.z));
            hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.b.w));
        }
    }
    if (tail_beg + tid < max_blk) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail_beg + tid)));
        if (k == 0x8000u) ++my_zeros; else atomicAdd(&sh_bank[k >> kZ2TopkLoBits], 1u);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) my_zeros += __shfl_down_sync(0xffffffffu, my_zeros, o);
    if (lane == 0 && my_zeros != 0u) atomicAdd(&sh_bank[kZ2TopkZeroHi], my_zeros);
    __syncthreads();

    // 512-bin descending scan across 4 banks (1 bin/thread across 512 threads!)
    const int b0 = (kZ2TopkHiBins - 1) - tid;
    const uint32_t c0 = sh_u.hist[0][b0] + sh_u.hist[1][b0] + sh_u.hist[2][b0] + sh_u.hist[3][b0];
    uint32_t blk_exc = 0u, tot_h = 0u;
    z2_block_prefix_512(c0, sh_w_sum, sh_w_exc, warp, lane, blk_exc, tot_h);
    const uint32_t B_u32 = static_cast<uint32_t>(B_budget);
    if (blk_exc < B_u32 && blk_exc + c0 >= B_u32) {
        sh_t_hi      = static_cast<uint32_t>(b0);
        sh_cnt_eq_hi = c0;
        sh_rem1      = B_u32 - blk_exc;
    }
    __syncthreads();

    const uint32_t t_hi      = sh_t_hi;
    const uint32_t t_hi_lo   = t_hi << kZ2TopkLoBits;
    const uint32_t t_hi_end  = (t_hi + 1u) << kZ2TopkLoBits;
    const uint32_t cnt_eq_hi = sh_cnt_eq_hi;
    const uint32_t rem1      = sh_rem1;
    const bool exact_hi      = (cnt_eq_hi == rem1);
    const bool compact_ok    = (!exact_hi) && (cnt_eq_hi <= static_cast<uint32_t>(kZ2MaxCand));
    const int  l_bank        = warp & 1;

    auto emit_u4_keys = [&](uint32_t k01, uint32_t k23, uint32_t k45, uint32_t k67, int blk0) {
        uint32_t ge_mask = z2_ge_mask_u4(k01, k23, k45, k67, t_hi_lo);
        while (ge_mask != 0u) {
            const int j = __ffs(ge_mask) - 1;
            ge_mask &= (ge_mask - 1u);
            const uint32_t k = z2_extract_u16_from_u4(k01, k23, k45, k67, j);
            const int blk_id = blk0 + j;
            if (exact_hi || k >= t_hi_end) {
                const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                if (idx < B_u32) sh_win_id[idx] = blk_id;
            } else {
                const uint32_t lo = k & 127u;
                if (compact_ok) {
                    const uint32_t cidx = atomicAdd(&sh_cnt_cand, 1u);
                    if (cidx < static_cast<uint32_t>(kZ2MaxCand)) sh_u.cand[cidx] = (lo << 25) | static_cast<uint32_t>(blk_id);
                }
                atomicAdd(&sh_lo_hist[l_bank][lo], 1u);
            }
        }
    };

    auto emit_scalar = [&](uint32_t k, int blk_id) {
        if (k < t_hi_lo) return;
        if (exact_hi || k >= t_hi_end) {
            const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
            if (idx < B_u32) sh_win_id[idx] = blk_id;
        } else {
            const uint32_t lo = k & 127u;
            if (compact_ok) {
                const uint32_t cidx = atomicAdd(&sh_cnt_cand, 1u);
                if (cidx < static_cast<uint32_t>(kZ2MaxCand)) sh_u.cand[cidx] = (lo << 25) | static_cast<uint32_t>(blk_id);
            }
            atomicAdd(&sh_lo_hist[l_bank][lo], 1u);
        }
    };

    if (tid < lead) {
        emit_scalar(static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tid))), tid);
    }
    if (reg_cached) {
        if (th_max >= t_hi_lo) {
            #pragma unroll 1
            for (int q = 0; q < 6; ++q) {
                const int i16 = tid + ((q >> 1) * 512);
                if (i16 < n16_tot) {
                    const uint4 r = (q == 0) ? rk0 : ((q == 1) ? rk1
                                  : ((q == 2) ? rk2 : ((q == 3) ? rk3 : ((q == 4) ? rk4 : rk5))));
                    const uint32_t m2 = z2_vmaxu2(z2_vmaxu2(r.x, r.y), z2_vmaxu2(r.z, r.w));
                    if (z2_hmax_u16x2(m2) >= t_hi_lo) {
                        emit_u4_keys(r.x, r.y, r.z, r.w, lead + (i16 << 4) + ((q & 1) << 3));
                    }
                }
            }
        }
    } else {
        for (int i16 = tid; i16 < n16_tot; i16 += 512) {
            const z2_u256_t v = z2_ldg256(p16 + i16);
            const uint32_t a0 = qsa_half2_bits_to_sortable_u16x2(v.a.x);
            const uint32_t a1 = qsa_half2_bits_to_sortable_u16x2(v.a.y);
            const uint32_t a2 = qsa_half2_bits_to_sortable_u16x2(v.a.z);
            const uint32_t a3 = qsa_half2_bits_to_sortable_u16x2(v.a.w);
            const uint32_t bb0 = qsa_half2_bits_to_sortable_u16x2(v.b.x);
            const uint32_t bb1 = qsa_half2_bits_to_sortable_u16x2(v.b.y);
            const uint32_t bb2 = qsa_half2_bits_to_sortable_u16x2(v.b.z);
            const uint32_t bb3 = qsa_half2_bits_to_sortable_u16x2(v.b.w);
            const uint32_t ma = z2_vmaxu2(z2_vmaxu2(a0, a1), z2_vmaxu2(a2, a3));
            const uint32_t mb = z2_vmaxu2(z2_vmaxu2(bb0, bb1), z2_vmaxu2(bb2, bb3));
            if (z2_hmax_u16x2(z2_vmaxu2(ma, mb)) >= t_hi_lo) {
                const int blk0 = lead + (i16 << 4);
                #pragma unroll 1
                for (int sub = 0; sub < 2; ++sub) {
                    if (z2_hmax_u16x2(sub == 0 ? ma : mb) >= t_hi_lo) {
                        emit_u4_keys(sub == 0 ? a0 : bb0, sub == 0 ? a1 : bb1,
                                     sub == 0 ? a2 : bb2, sub == 0 ? a3 : bb3,
                                     blk0 + (sub << 3));
                    }
                }
            }
        }
    }
    if (tail_beg + tid < max_blk) {
        emit_scalar(static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail_beg + tid))), tail_beg + tid);
    }
    __syncthreads();

    if (!exact_hi) {
        if (warp == 0) {
            const int lb0 = (kZ2TopkLoBins - 1) - (lane << 2);
            z2_scan_lo128_warp0(
                sh_lo_hist[0][lb0 - 0] + sh_lo_hist[1][lb0 - 0],
                sh_lo_hist[0][lb0 - 1] + sh_lo_hist[1][lb0 - 1],
                sh_lo_hist[0][lb0 - 2] + sh_lo_hist[1][lb0 - 2],
                sh_lo_hist[0][lb0 - 3] + sh_lo_hist[1][lb0 - 3],
                lb0, rem1, lane, sh_t_lo, sh_gt_lo, sh_cnt_lo);
        }
        __syncthreads();

        const uint32_t t_lo      = sh_t_lo;
        const uint32_t gt_lo_cnt = sh_gt_lo;
        const uint32_t cnt_eq_lo = sh_cnt_lo;
        const uint32_t tie_q     = rem1 - gt_lo_cnt;

        if (compact_ok) {
            const uint32_t n_cand = min(sh_cnt_cand, static_cast<uint32_t>(kZ2MaxCand));
            const uint32_t n_loop = (n_cand + 511u) & ~511u;
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_loop; i += 512u) {
                bool is_w = false;
                int32_t b = 0;
                if (i < n_cand) {
                    const uint32_t entry = sh_u.cand[i];
                    const uint32_t lo    = entry >> 25;
                    b = static_cast<int32_t>(entry & 0x01FFFFFFu);
                    if (lo > t_lo || (lo == t_lo && cnt_eq_lo == tie_q)) is_w = true;
                    sh_u.cand[i] = (lo == t_lo) ? static_cast<uint32_t>(b) : 0x7FFFFFFFu;
                }
                z2_warp_append_i32(is_w, b, &sh_cnt_out, sh_win_id, B_u32, lane);
            }
            __syncthreads();
            if (cnt_eq_lo > tie_q) {
                int32_t* tie_in_place = reinterpret_cast<int32_t*>(sh_u.cand);
                z2_bitonic_sort_smem_i32<512>(tie_in_place, static_cast<int>(n_cand), tid);
                const uint32_t base_out = sh_cnt_out;
                for (uint32_t i = static_cast<uint32_t>(tid); i < tie_q; i += 512u) {
                    if (base_out + i < B_u32) sh_win_id[base_out + i] = tie_in_place[i];
                }
                __syncthreads();
            }
        } else {
            // Exact ascending overflow scan (512T) when >2048 blocks share t_hi
            const uint32_t t_key  = t_hi_lo | t_lo;
            const uint32_t gt_tot = B_u32 - tie_q;
            if (tid == 0) sh_cnt_out = 0u;
            __syncthreads();
            uint32_t eq_seen = 0u;
            for (int base = 0; base < max_blk; base += 512) {
                const int b = base + tid;
                bool is_gt = false, is_eq = false;
                if (b < max_blk) {
                    const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
                    is_gt = (k > t_key);
                    is_eq = (k == t_key);
                }
                z2_warp_append_i32(is_gt, b, &sh_cnt_out, sh_win_id, gt_tot, lane);
                if (eq_seen < tie_q) {
                    uint32_t eq_exc = 0u, blk_eq = 0u;
                    z2_block_prefix_512(is_eq ? 1u : 0u, sh_w_sum, sh_w_exc, warp, lane, eq_exc, blk_eq);
                    if (is_eq) {
                        const uint32_t ep = eq_seen + eq_exc;
                        if (ep < tie_q) sh_win_id[gt_tot + ep] = b;
                    }
                    eq_seen += blk_eq;
                }
            }
            __syncthreads();
        }
    }

    z2_bitonic_sort_smem_i32<512>(sh_win_id, B_budget, tid);
    z2_store_i32_row<512>(out, sh_win_id, B_budget, tid);
}

// 1-Pass Exact-Sample-Threshold + Warp-Ballot Exact Top-B Selector for FP16 scores (`n_blocks > 16384`, TVD=0)
//   - Phase 0 computes the exact 16-bit FP16 sample order statistic (8+8-bit radix over 2048 register-cached
//     strided samples) instead of a 2-mantissa-bit coarse bin, eliminating >=256K candidate buffer overflow.
//   - Separates `k > tau_exact` from `k == tau_exact` so tie plateaus never overflow `g_q4_1p_cand_k/b`.
//   - On any rare overflow/underflow, triggers PDL-chained multi-CTA `hi8` fallback (no 1-CTA serial scan).
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 4) qsa_topk_fp16_qwen4_1pass_kernel(
    const __half*  __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t*       __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S
) {
    const int s = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || s >= S) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;
    if (max_blk <= B_budget) {
        if (s == 0) {
            for (int i = tid; i < B_budget; i += 256) out[i] = (i < max_blk) ? i : max_blk;
            if (tid == 0) g_q4_1p_fb_need[t] = 0u;
        }
        if constexpr (USE_PDL) {
            __threadfence();
            __syncthreads();
            qsa_topk_z1_pdl_trigger();
        }
        return;
    }

    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    __shared__ uint32_t sh_hist[256];               // 1,024 B
    __shared__ uint32_t sh_loc_k[512];              // 2,048 B
    __shared__ int32_t  sh_loc_b[512];              // 2,048 B
    __shared__ alignas(16) int32_t sh_win_id[512];  // 2,048 B
    __shared__ alignas(16) int32_t sh_tie[1024];    // 4,096 B
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_loc_cnt;
    __shared__ uint32_t sh_flush_base;
    __shared__ uint32_t sh_t_bin;
    __shared__ uint32_t sh_t_cnt;
    __shared__ uint32_t sh_above;
    __shared__ uint32_t sh_cnt_win;
    __shared__ uint32_t sh_cnt_tie;
    __shared__ int      sh_is_last;

    auto find_bucket_256_desc = [&](uint32_t bin_cnt, uint32_t need) {
        uint32_t exc = 0u;
        z5_block_prefix_u32<256>(bin_cnt, sh_w_sum, sh_w_exc, warp, lane, exc);
        if (exc < need && exc + bin_cnt >= need) {
            sh_t_bin = static_cast<uint32_t>(255 - tid);
            sh_above = exc;
            sh_t_cnt = bin_cnt;
        }
        __syncthreads();
    };

    // Phase 0: Deterministic 2048-point strided sample -> EXACT 16-bit FP16 order statistic `tau_exact`
    uint16_t samp[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int si = tid + r * 256;
        const int bi = static_cast<int>((static_cast<uint64_t>(si) * static_cast<uint64_t>(max_blk)) >> 11);
        samp[r] = qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + bi));
    }

    const float mu_samp = (2048.0f * static_cast<float>(B_budget)) / static_cast<float>(max_blk);
    const uint32_t r_samp = static_cast<uint32_t>(
        min(2047, max(16, static_cast<int>(mu_samp + 6.5f * sqrtf(mu_samp + 1.0f) + 6.0f))));

    sh_hist[tid] = 0u;
    if (tid == 0) { sh_t_bin = 0u; sh_above = 0u; }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 8; ++r) atomicAdd(&sh_hist[samp[r] >> 8], 1u);
    __syncthreads();
    find_bucket_256_desc(sh_hist[255 - tid], r_samp);
    const uint32_t s_hi   = sh_t_bin;
    const uint32_t s_rem1 = r_samp - sh_above;

    sh_hist[tid] = 0u;
    if (tid == 0) { sh_t_bin = 0u; sh_above = 0u; }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((static_cast<uint32_t>(samp[r]) >> 8) == s_hi) {
            atomicAdd(&sh_hist[samp[r] & 0xFFu], 1u);
        }
    }
    __syncthreads();
    find_bucket_256_desc(sh_hist[255 - tid], s_rem1);
    const uint32_t tau_exact = (s_hi << 8) | sh_t_bin;

    // Phase 1: 1-Pass LDG.256 Scan (16 FP16/thread) + Warp-Ballot CTA-local staging
    // Stores ONLY strictly greater (`k > tau_exact`); counts ties (`k == tau_exact`) separately!
    if (tid == 0) sh_loc_cnt = 0u;
    __syncthreads();
    uint32_t my_eq = 0u;

    auto flush_local = [&]() {
        const uint32_t raw_n = sh_loc_cnt;
        if (raw_n == 0u) return;
        const uint32_t n = min(raw_n, 512u);
        if (tid == 0) {
            if (raw_n > 512u) atomicExch(&g_q4_1p_ovf[t], 1u);
            const uint32_t base = atomicAdd(&g_q4_1p_cnt[t], n);
            sh_flush_base = base;
            if (base + n > static_cast<uint32_t>(kQ4Topk1PMaxCand)) {
                atomicExch(&g_q4_1p_ovf[t], 1u);
            }
        }
        __syncthreads();
        const uint32_t base = sh_flush_base;
        if (base + n <= static_cast<uint32_t>(kQ4Topk1PMaxCand)) {
            for (uint32_t i = static_cast<uint32_t>(tid); i < n; i += 256u) {
                g_q4_1p_cand_k[t][base + i] = sh_loc_k[i];
                g_q4_1p_cand_b[t][base + i] = sh_loc_b[i];
            }
        }
        __syncthreads();
        if (tid == 0) sh_loc_cnt = 0u;
        __syncthreads();
    };

    auto push_cand = [&](bool hit, uint32_t k, int32_t b) {
        const unsigned m = __ballot_sync(0xffffffffu, hit);
        if (m) {
            uint32_t wbase = 0u;
            if (lane == 0) wbase = atomicAdd(&sh_loc_cnt, static_cast<uint32_t>(__popc(m)));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (hit) {
                const uint32_t pos = wbase + static_cast<uint32_t>(__popc(m & ((1u << lane) - 1u)));
                if (pos < 512u) {
                    sh_loc_k[pos] = k;
                    sh_loc_b[pos] = b;
                } else {
                    atomicExch(&g_q4_1p_ovf[t], 1u);
                }
            }
        }
    };

    const int chunk = (max_blk + S - 1) / S;
    const int beg_s = min(max_blk, s * chunk);
    const int end_s = min(max_blk, beg_s + chunk);
    const uintptr_t srow_addr = reinterpret_cast<uintptr_t>(srow_u16);
    const bool aligned2 = ((srow_addr & 1u) == 0u);
    const int lead_f16 = aligned2 ? static_cast<int>(((32u - (srow_addr & 31u)) & 31u) >> 1) : 0;
    const int aligned_beg = aligned2
        ? (lead_f16 + (((max(beg_s, lead_f16) - lead_f16) + 15) & ~15))
        : end_s;
    const int aligned_end = aligned2
        ? ((end_s >= lead_f16) ? (lead_f16 + ((end_s - lead_f16) & ~15)) : lead_f16)
        : end_s;

    const int head_end = min(end_s, aligned_beg);
    for (int b0 = beg_s; b0 < head_end; b0 += 256) {
        const int b = b0 + tid;
        uint32_t k = 0u;
        bool hit = false;
        if (b < head_end) {
            k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
            if (k > tau_exact) hit = true;
            else if (k == tau_exact) ++my_eq;
        }
        push_cand(hit, k, b);
        __syncthreads();
        if (sh_loc_cnt >= 256u) flush_local();
    }

    const int n16_beg = aligned2 ? ((aligned_beg - lead_f16) >> 4) : 0;
    const int n16_end = aligned2 ? ((aligned_end - lead_f16) >> 4) : 0;
    const z2_u256_t* p16 = reinterpret_cast<const z2_u256_t*>(srow_u16 + lead_f16);
    for (int i16_base = n16_beg; i16_base < n16_end; i16_base += 256) {
        const int i16 = i16_base + tid;
        const bool valid = (i16 < n16_end);
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        bool has_hit = false;
        if (valid) {
            const z2_u256_t v = z2_ldg256(p16 + i16);
            a0 = qsa_half2_bits_to_sortable_u16x2(v.a.x);
            a1 = qsa_half2_bits_to_sortable_u16x2(v.a.y);
            a2 = qsa_half2_bits_to_sortable_u16x2(v.a.z);
            a3 = qsa_half2_bits_to_sortable_u16x2(v.a.w);
            b0 = qsa_half2_bits_to_sortable_u16x2(v.b.x);
            b1 = qsa_half2_bits_to_sortable_u16x2(v.b.y);
            b2 = qsa_half2_bits_to_sortable_u16x2(v.b.z);
            b3 = qsa_half2_bits_to_sortable_u16x2(v.b.w);
            const uint32_t ma = z2_vmaxu2(z2_vmaxu2(a0, a1), z2_vmaxu2(a2, a3));
            const uint32_t mb = z2_vmaxu2(z2_vmaxu2(b0, b1), z2_vmaxu2(b2, b3));
            has_hit = (z2_hmax_u16x2(z2_vmaxu2(ma, mb)) >= tau_exact);
        }
        if (__any_sync(0xffffffffu, has_hit)) {
            const int blk0 = lead_f16 + (i16 << 4);
            const uint32_t ws[8] = {a0, a1, a2, a3, b0, b1, b2, b3};
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t klo = ws[w] & 0xFFFFu;
                const uint32_t khi = ws[w] >> 16;
                if (has_hit && (klo == tau_exact)) ++my_eq;
                push_cand(has_hit && (klo > tau_exact), klo, blk0 + w * 2 + 0);
                if (has_hit && (khi == tau_exact)) ++my_eq;
                push_cand(has_hit && (khi > tau_exact), khi, blk0 + w * 2 + 1);
            }
        }
        __syncthreads();
        if (sh_loc_cnt >= 256u) flush_local();
    }

    for (int b0 = max(beg_s, max(aligned_beg, aligned_end)); b0 < end_s; b0 += 256) {
        const int b = b0 + tid;
        uint32_t k = 0u;
        bool hit = false;
        if (b < end_s) {
            k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
            if (k > tau_exact) hit = true;
            else if (k == tau_exact) ++my_eq;
        }
        push_cand(hit, k, b);
        __syncthreads();
        if (sh_loc_cnt >= 256u) flush_local();
    }
    __syncthreads();
    flush_local();

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) my_eq += __shfl_down_sync(0xffffffffu, my_eq, o);
    if (lane == 0) sh_w_sum[warp] = my_eq;
    __syncthreads();
    if (tid == 0) {
        uint32_t cta_eq = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) cta_eq += sh_w_sum[w];
        if (cta_eq > 0u) atomicAdd(&g_q4_1p_eq_cnt[t], cta_eq);
    }
    __syncthreads();

    // Phase 2: Self-resetting `atom.acq_rel.gpu` turnstile
    if (tid == 0) {
        const uint32_t prev = q4_1p_atom_acqrel_add_u32(&g_q4_1p_done[t], 1u);
        sh_is_last = (prev + 1u == static_cast<uint32_t>(S)) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    const uint32_t total_cand = q4_1p_ld_cg_u32(&g_q4_1p_cnt[t]);
    const uint32_t eq_tot     = q4_1p_ld_cg_u32(&g_q4_1p_eq_cnt[t]);
    const uint32_t ovf        = q4_1p_ld_cg_u32(&g_q4_1p_ovf[t]);
    __syncthreads();
    if (tid == 0) {
        g_q4_1p_cnt[t]    = 0u;
        g_q4_1p_eq_cnt[t] = 0u;
        g_q4_1p_ovf[t]    = 0u;
        g_q4_1p_done[t]   = 0u;
    }

    const uint32_t B_u32 = static_cast<uint32_t>(B_budget);

    if (ovf == 0u && total_cand >= B_u32 && total_cand <= static_cast<uint32_t>(kQ4Topk1PMaxCand)) {
        // Fast Exact Path A: 2-pass hi8 -> lo8 SMEM radix on L2-hot candidates -> 100% TVD=0!
        sh_hist[tid] = 0u;
        if (tid == 0) { sh_cnt_win = 0u; sh_cnt_tie = 0u; }
        __syncthreads();

        for (uint32_t i = static_cast<uint32_t>(tid); i < total_cand; i += 256u) {
            const uint32_t k = q4_1p_ld_cg_u32(&g_q4_1p_cand_k[t][i]);
            atomicAdd(&sh_hist[k >> 8], 1u);
        }
        __syncthreads();
        find_bucket_256_desc(sh_hist[255 - tid], B_u32);
        const uint32_t t_hi = sh_t_bin;
        const uint32_t rem1 = B_u32 - sh_above;

        sh_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t i = static_cast<uint32_t>(tid); i < total_cand; i += 256u) {
            const uint32_t k = q4_1p_ld_cg_u32(&g_q4_1p_cand_k[t][i]);
            if ((k >> 8) == t_hi) atomicAdd(&sh_hist[k & 0xFFu], 1u);
        }
        __syncthreads();
        find_bucket_256_desc(sh_hist[255 - tid], rem1);
        const uint32_t t_lo    = sh_t_bin;
        const uint32_t eq_need = rem1 - sh_above;
        const uint32_t eq_cnt  = sh_t_cnt;
        const uint32_t thresh  = (t_hi << 8) | t_lo;
        const uint32_t gt_tot  = B_u32 - eq_need;
        const bool tie_fits    = (eq_cnt <= 1024u);

        for (uint32_t i = static_cast<uint32_t>(tid); i < total_cand; i += 256u) {
            const uint32_t k = q4_1p_ld_cg_u32(&g_q4_1p_cand_k[t][i]);
            if (k > thresh) {
                const int32_t b = q4_1p_ld_cg_i32(&g_q4_1p_cand_b[t][i]);
                const uint32_t pos = atomicAdd(&sh_cnt_win, 1u);
                if (pos < gt_tot) sh_win_id[pos] = b;
            } else if (k == thresh && tie_fits) {
                const int32_t b = q4_1p_ld_cg_i32(&g_q4_1p_cand_b[t][i]);
                const uint32_t tpos = atomicAdd(&sh_cnt_tie, 1u);
                if (tpos < 1024u) sh_tie[tpos] = b;
            }
        }
        __syncthreads();

        if (eq_need > 0u) {
            if (tie_fits) {
                const int n_tie = static_cast<int>(min(sh_cnt_tie, 1024u));
                z2_bitonic_sort_smem_i32<256>(sh_tie, n_tie, tid);
                for (uint32_t i = static_cast<uint32_t>(tid); i < eq_need && i < static_cast<uint32_t>(n_tie); i += 256u) {
                    sh_win_id[gt_tot + i] = sh_tie[i];
                }
                __syncthreads();
            } else {
                uint32_t eq_seen = 0u;
                for (int base = 0; base < max_blk && eq_seen < eq_need; base += 256) {
                    const int b = base + tid;
                    const bool is_eq = (b < max_blk) &&
                        (static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b))) == thresh);
                    uint32_t eq_exc = 0u;
                    z5_block_prefix_u32<256>(is_eq ? 1u : 0u, sh_w_sum, sh_w_exc, warp, lane, eq_exc);
                    const uint32_t blk_eq = sh_w_exc[7] + sh_w_sum[7];
                    if (is_eq) {
                        const uint32_t ep = eq_seen + eq_exc;
                        if (ep < eq_need) sh_win_id[gt_tot + ep] = b;
                    }
                    eq_seen += blk_eq;
                    __syncthreads();
                }
                __syncthreads();
            }
        }
    } else if (ovf == 0u && total_cand < B_u32 && (total_cand + eq_tot) >= B_u32) {
        // Fast Exact Path B: Exact tie-plateau boundary at `tau_exact`!
        for (uint32_t i = static_cast<uint32_t>(tid); i < total_cand; i += 256u) {
            sh_win_id[i] = q4_1p_ld_cg_i32(&g_q4_1p_cand_b[t][i]);
        }
        __syncthreads();
        const uint32_t eq_need = B_u32 - total_cand;
        uint32_t eq_seen = 0u;
        for (int base = 0; base < max_blk && eq_seen < eq_need; base += 256) {
            const int b = base + tid;
            const bool is_eq = (b < max_blk) &&
                (static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b))) == tau_exact);
            uint32_t eq_exc = 0u;
            z5_block_prefix_u32<256>(is_eq ? 1u : 0u, sh_w_sum, sh_w_exc, warp, lane, eq_exc);
            const uint32_t blk_eq = sh_w_exc[7] + sh_w_sum[7];
            if (is_eq) {
                const uint32_t ep = eq_seen + eq_exc;
                if (ep < eq_need) sh_win_id[total_cand + ep] = b;
            }
            eq_seen += blk_eq;
            __syncthreads();
        }
        __syncthreads();
    } else {
        // Rare overflow/underflow -> hand off to PDL-chained multi-CTA `hi8` fallback (ZERO 1-CTA serial scan!)
        if (tid == 0) g_q4_1p_fb_need[t] = 1u;
        __threadfence();
        __syncthreads();
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    if (tid == 0) g_q4_1p_fb_need[t] = 0u;
    z2_bitonic_sort_smem_i32<256>(sh_win_id, B_budget, tid);
    const bool vec4_ok = ((B_budget & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec4_ok) {
        const int B4 = B_budget >> 2;
        const int4* src4 = reinterpret_cast<const int4*>(sh_win_id);
        int4* dst4       = reinterpret_cast<int4*>(out);
        for (int i = tid; i < B4; i += 256) dst4[i] = src4[i];
    } else {
        for (int i = tid; i < B_budget; i += 256) out[i] = sh_win_id[i];
    }
    if constexpr (USE_PDL) {
        __threadfence();
        __syncthreads();
        qsa_topk_z1_pdl_trigger();
    }
}

// Multi-CTA `hi8` Fallback Pass 1 for FP16 (0-work instant exit when `g_q4_1p_fb_need[t] == 0u`)
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 3) qsa_topk_fp16_1pass_fb_p1_kernel(
    const __half*  __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int T, int n_blocks, int B_budget, int S
) {
    if constexpr (USE_PDL) qsa_topk_z1_pdl_wait();
    const int s = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || s >= S) return;
    if (q4_1p_ld_cg_u32(&g_q4_1p_fb_need[t]) == 0u) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(scores + static_cast<size_t>(t) * n_blocks);

    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ int      sh_is_last;

    sh_hist[tid] = 0u;
    __syncthreads();

    const int chunk = (max_blk + S - 1) / S;
    const int beg_s = min(max_blk, s * chunk);
    const int end_s = min(max_blk, beg_s + chunk);
    for (int b = beg_s + tid; b < end_s; b += 256) {
        atomicAdd(&sh_hist[static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b))) >> 8], 1u);
    }
    __syncthreads();

    const uint32_t v = sh_hist[tid];
    if (v > 0u) atomicAdd(&g_q4_1p_fb_hist[t][tid], v);
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = q4_1p_atom_acqrel_add_u32(&g_q4_1p_fb_done[t], 1u);
        sh_is_last = (prev + 1u == static_cast<uint32_t>(S)) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    const uint32_t B_u32 = static_cast<uint32_t>(B_budget);
    const int idx = 255 - tid;
    const uint32_t c = q4_1p_ld_cg_u32(&g_q4_1p_fb_hist[t][idx]);
    g_q4_1p_fb_hist[t][idx] = 0u;
    uint32_t exc = 0u;
    z5_block_prefix_u32<256>(c, sh_w_sum, sh_w_exc, warp, lane, exc);
    if (exc < B_u32 && exc + c >= B_u32) {
        g_q4_1p_fb_meta[t][0] = static_cast<uint32_t>(idx);
        g_q4_1p_fb_meta[t][1] = B_u32 - exc;
    }
    if (tid == 0) g_q4_1p_fb_done[t] = 0u;
    __threadfence();
    __syncthreads();
    if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
}

// Multi-CTA `hi8` Fallback Pass 2 for FP16 (0-work instant exit when `g_q4_1p_fb_need[t] == 0u`)
template <bool USE_PDL = false>
__global__ void __launch_bounds__(256, 3) qsa_topk_fp16_1pass_fb_p2_kernel(
    const __half*  __restrict__ scores,
    const int32_t* __restrict__ pos_ids,
    int32_t*       __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget, int S
) {
    if constexpr (USE_PDL) qsa_topk_z1_pdl_wait();
    const int s = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || s >= S) return;
    if (q4_1p_ld_cg_u32(&g_q4_1p_fb_need[t]) == 0u) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int max_blk = max(0, min(n_blocks, (__ldg(pos_ids + t) >> 2) + 1));
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(scores + static_cast<size_t>(t) * n_blocks);
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;

    const uint32_t t_hi    = q4_1p_ld_cg_u32(&g_q4_1p_fb_meta[t][0]);
    const uint32_t rem_hi  = q4_1p_ld_cg_u32(&g_q4_1p_fb_meta[t][1]);
    const uint32_t B_u32   = static_cast<uint32_t>(B_budget);
    const uint32_t gt_hi   = B_u32 - rem_hi;

    __shared__ uint32_t sh_hist[256];
    __shared__ alignas(16) int32_t sh_win_id[512];
    __shared__ alignas(16) int32_t sh_tie[1024];
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_t_bin;
    __shared__ uint32_t sh_t_cnt;
    __shared__ uint32_t sh_above;
    __shared__ uint32_t sh_cnt_win;
    __shared__ uint32_t sh_cnt_tie;
    __shared__ int      sh_is_last;

    const int chunk = (max_blk + S - 1) / S;
    const int beg_s = min(max_blk, s * chunk);
    const int end_s = min(max_blk, beg_s + chunk);
    for (int b = beg_s + tid; b < end_s; b += 256) {
        const uint32_t k   = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
        const uint32_t bin = k >> 8;
        if (bin > t_hi) {
            const uint32_t wp = atomicAdd(&g_q4_1p_fb_win_cnt[t], 1u);
            if (wp < 512u) g_q4_1p_fb_win_b[t][wp] = b;
        } else if (bin == t_hi) {
            const uint32_t cp = atomicAdd(&g_q4_1p_cnt[t], 1u);
            if (cp < static_cast<uint32_t>(kQ4Topk1PMaxCand)) {
                g_q4_1p_cand_k[t][cp] = k;
                g_q4_1p_cand_b[t][cp] = b;
            } else {
                atomicExch(&g_q4_1p_ovf[t], 1u);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = q4_1p_atom_acqrel_add_u32(&g_q4_1p_fb_done[t], 1u);
        sh_is_last = (prev + 1u == static_cast<uint32_t>(S)) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;

    const uint32_t cand_n = q4_1p_ld_cg_u32(&g_q4_1p_cnt[t]);
    const uint32_t ovf    = q4_1p_ld_cg_u32(&g_q4_1p_ovf[t]);
    const uint32_t win_n  = min(q4_1p_ld_cg_u32(&g_q4_1p_fb_win_cnt[t]), gt_hi);
    __syncthreads();
    if (tid == 0) {
        g_q4_1p_cnt[t]        = 0u;
        g_q4_1p_ovf[t]        = 0u;
        g_q4_1p_fb_win_cnt[t] = 0u;
        g_q4_1p_fb_done[t]    = 0u;
        g_q4_1p_fb_need[t]    = 0u;
    }

    for (uint32_t i = static_cast<uint32_t>(tid); i < win_n; i += 256u) {
        sh_win_id[i] = q4_1p_ld_cg_i32(&g_q4_1p_fb_win_b[t][i]);
    }
    sh_hist[tid] = 0u;
    if (tid == 0) { sh_cnt_win = win_n; sh_cnt_tie = 0u; sh_t_bin = 0u; sh_above = 0u; sh_t_cnt = 0u; }
    __syncthreads();

    auto find_bucket_256_desc = [&](uint32_t bin_cnt, uint32_t need) {
        uint32_t exc = 0u;
        z5_block_prefix_u32<256>(bin_cnt, sh_w_sum, sh_w_exc, warp, lane, exc);
        if (exc < need && exc + bin_cnt >= need) {
            sh_t_bin = static_cast<uint32_t>(255 - tid);
            sh_above = exc;
            sh_t_cnt = bin_cnt;
        }
        __syncthreads();
    };

    if (ovf == 0u && cand_n <= static_cast<uint32_t>(kQ4Topk1PMaxCand)) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < cand_n; i += 256u) {
            const uint32_t k = q4_1p_ld_cg_u32(&g_q4_1p_cand_k[t][i]);
            atomicAdd(&sh_hist[k & 0xFFu], 1u);
        }
        __syncthreads();
        find_bucket_256_desc(sh_hist[255 - tid], rem_hi);
        const uint32_t t_lo    = sh_t_bin;
        const uint32_t eq_need = rem_hi - sh_above;
        const uint32_t eq_cnt  = sh_t_cnt;
        const uint32_t thresh  = (t_hi << 8) | t_lo;
        const uint32_t gt_tot  = B_u32 - eq_need;
        const bool tie_fits    = (eq_cnt <= 1024u);

        for (uint32_t i = static_cast<uint32_t>(tid); i < cand_n; i += 256u) {
            const uint32_t k = q4_1p_ld_cg_u32(&g_q4_1p_cand_k[t][i]);
            if (k > thresh) {
                const int32_t b = q4_1p_ld_cg_i32(&g_q4_1p_cand_b[t][i]);
                const uint32_t pos = atomicAdd(&sh_cnt_win, 1u);
                if (pos < gt_tot) sh_win_id[pos] = b;
            } else if (k == thresh && tie_fits) {
                const int32_t b = q4_1p_ld_cg_i32(&g_q4_1p_cand_b[t][i]);
                const uint32_t tpos = atomicAdd(&sh_cnt_tie, 1u);
                if (tpos < 1024u) sh_tie[tpos] = b;
            }
        }
        __syncthreads();

        if (eq_need > 0u) {
            if (tie_fits) {
                const int n_tie = static_cast<int>(min(sh_cnt_tie, 1024u));
                z2_bitonic_sort_smem_i32<256>(sh_tie, n_tie, tid);
                for (uint32_t i = static_cast<uint32_t>(tid); i < eq_need && i < static_cast<uint32_t>(n_tie); i += 256u) {
                    sh_win_id[gt_tot + i] = sh_tie[i];
                }
                __syncthreads();
            } else {
                uint32_t eq_seen = 0u;
                for (int base = 0; base < max_blk && eq_seen < eq_need; base += 256) {
                    const int b = base + tid;
                    const bool is_eq = (b < max_blk) &&
                        (static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b))) == thresh);
                    uint32_t eq_exc = 0u;
                    z5_block_prefix_u32<256>(is_eq ? 1u : 0u, sh_w_sum, sh_w_exc, warp, lane, eq_exc);
                    const uint32_t blk_eq = sh_w_exc[7] + sh_w_sum[7];
                    if (is_eq) {
                        const uint32_t ep = eq_seen + eq_exc;
                        if (ep < eq_need) sh_win_id[gt_tot + ep] = b;
                    }
                    eq_seen += blk_eq;
                    __syncthreads();
                }
                __syncthreads();
            }
        }
    } else {
        // Pathological single hi8 bin > 16384 elements: guaranteed exact TVD=0 lo8 refinement
        for (int b = tid; b < max_blk; b += 256) {
            const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
            if ((k >> 8) == t_hi) atomicAdd(&sh_hist[k & 0xFFu], 1u);
        }
        __syncthreads();
        find_bucket_256_desc(sh_hist[255 - tid], rem_hi);
        const uint32_t t_lo    = sh_t_bin;
        const uint32_t eq_need = rem_hi - sh_above;
        const uint32_t thresh  = (t_hi << 8) | t_lo;
        const uint32_t gt_tot  = B_u32 - eq_need;

        uint32_t eq_seen = 0u;
        for (int base = 0; base < max_blk; base += 256) {
            const int b = base + tid;
            bool is_gt_in_bin = false, is_eq = false;
            if (b < max_blk) {
                const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
                is_gt_in_bin = ((k >> 8) == t_hi) && (k > thresh);
                is_eq        = (k == thresh);
            }
            if (is_gt_in_bin) {
                const uint32_t pos = atomicAdd(&sh_cnt_win, 1u);
                if (pos < gt_tot) sh_win_id[pos] = b;
            }
            if (eq_seen < eq_need) {
                uint32_t eq_exc = 0u;
                z5_block_prefix_u32<256>(is_eq ? 1u : 0u, sh_w_sum, sh_w_exc, warp, lane, eq_exc);
                const uint32_t blk_eq = sh_w_exc[7] + sh_w_sum[7];
                if (is_eq) {
                    const uint32_t ep = eq_seen + eq_exc;
                    if (ep < eq_need) sh_win_id[gt_tot + ep] = b;
                }
                eq_seen += blk_eq;
                __syncthreads();
            }
        }
        __syncthreads();
    }

    z2_bitonic_sort_smem_i32<256>(sh_win_id, B_budget, tid);
    const bool vec4_ok = ((B_budget & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec4_ok) {
        const int B4 = B_budget >> 2;
        const int4* src4 = reinterpret_cast<const int4*>(sh_win_id);
        int4* dst4       = reinterpret_cast<int4*>(out);
        for (int i = tid; i < B4; i += 256) dst4[i] = src4[i];
    } else {
        for (int i = tid; i < B_budget; i += 256) out[i] = sh_win_id[i];
    }
}

inline void launch_qsa_indexer_topk_blocks_fp16_2pass_impl(
    const __half* scores,
    const int32_t* pos_ids,
    int32_t* sparse_blocks,
    int T, int n_blocks, int B_budget,
    cudaStream_t st,
    bool sort_asc,
    int y1_mode_override,
    int bypass_z1_override = -1,
    int z2_mode_override = -1,
    int z5_mode_override = -1
) {
    if (T <= 0 || B_budget <= 0) return;
    const int z1_bypass = (bypass_z1_override >= 0) ? bypass_z1_override : optc_qsa_topk_bypass_z1();
    if ((optc_qwen4_topk_short_bypass() || z1_bypass != 0) && n_blocks <= B_budget) {
        qsa_topk_z1_fill_trivial_kernel<<<T, 128, 0, st>>>(pos_ids, sparse_blocks, T, n_blocks, B_budget);
        return;
    }
    if (optc_qwen4_topk_1pass_fp16() && T <= kQ4Topk1PMaxT && B_budget <= 512 && n_blocks > 16384 && n_blocks <= 0x00FFFFFF) {
        const int max_s = max(1, n_blocks / 1024);
        const int S     = min(170, min(max_s, max(1, 340 / T)));
        const dim3 grid(static_cast<unsigned int>(S), static_cast<unsigned int>(T), 1u);
        const dim3 blk(256u, 1u, 1u);
        if (z1_bypass != 0 && qsa_topk_z1_pdl_supported()) {
            qsa_topk_fp16_qwen4_1pass_kernel<true><<<grid, blk, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
            qsa_topk_z1_launch_pdl_secondary(grid, blk, st, qsa_topk_fp16_1pass_fb_p1_kernel<true>,
                scores, pos_ids, T, n_blocks, B_budget, S);
            qsa_topk_z1_launch_pdl_secondary(grid, blk, st, qsa_topk_fp16_1pass_fb_p2_kernel<true>,
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
        } else {
            qsa_topk_fp16_qwen4_1pass_kernel<false><<<grid, blk, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
            qsa_topk_fp16_1pass_fb_p1_kernel<false><<<grid, blk, 0, st>>>(
                scores, pos_ids, T, n_blocks, B_budget, S);
            qsa_topk_fp16_1pass_fb_p2_kernel<false><<<grid, blk, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
        }
        return;
    }
    const int s3_mode = optc_qsa_topk_s3_mode();
    const int y1_mode = (y1_mode_override >= 0) ? y1_mode_override : optc_qsa_topk_y1_mode();
    const int z2_mode = (z2_mode_override >= 0) ? z2_mode_override
                      : ((y1_mode_override == 0) ? 0 : optc_qsa_topk_z2_mode());
    const int z5_mode = (z5_mode_override >= 0) ? z5_mode_override : optc_qsa_topk_z5_mode();
    if (s3_mode != 0 && B_budget <= 512 && n_blocks <= 0x00FFFFFF) {
        if (z2_mode != 0 && y1_mode != 0) {
            // Wave Z5: 1-Pass 512T Register-Cached FP16 Top-K for large-T (>32) or single-tok (T<=4) medium context
            // (8192 < n_blocks <= 24576). For T=5..32 (DMTP B=16), multi-CTA zero-skip `z2_p1 + z2_p2` saturates SMs
            // inside CUDA Graphs (122 us vs 154 us!).
            if (z5_mode != 0 && (s3_mode != 3)) {
                if (z5_mode == 2 || ((T <= 4 || T > 32) && n_blocks > 8192 && n_blocks <= 24576)) {
                    qsa_topk_fp16_z5_1pass_512_kernel<<<T, 512, 0, st>>>(
                        scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
                    return;
                }
            }
            // Fast 1-CTA register-cached path for small/medium n_blocks <= 16384 (incl. DMTP NB=8192!)
            if (n_blocks <= 16384 && (s3_mode != 3)) {
                qsa_topk_z2_single_reg_kernel<<<T, 256, 0, st>>>(
                    scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
                return;
            }
            if (T <= kS3TopkMaxT) {
                // Clean 170-SM wave sizing: z2_mode==1 targets 340 (T<=4) / 510 (T>=5), mode==2 targets 170, mode==3 targets 510
                const int target_ctas = (z2_mode == 2) ? 170 : ((z2_mode == 3) ? 510 : ((T <= 4) ? 340 : 510));
                const int max_s = max(1, n_blocks / 2048);
                const int S = min(kY1TopkMaxS, min(max_s, max(1, target_ctas / T)));
                if (S > 1) {
                    dim3 grid(S, T);
                    if (z1_bypass != 0 && qsa_topk_z1_pdl_supported()) {
                        qsa_topk_z2_p1_kernel<true><<<grid, 256, 0, st>>>(
                            scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                        qsa_topk_z1_launch_pdl_secondary(grid, dim3(256u), st, qsa_topk_z2_p2_kernel<true>,
                            scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                    } else {
                        qsa_topk_z2_p1_kernel<false><<<grid, 256, 0, st>>>(
                            scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                        qsa_topk_z2_p2_kernel<false><<<grid, 256, 0, st>>>(
                            scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                    }
                    return;
                }
                qsa_topk_z2_single_reg_kernel<<<T, 256, 0, st>>>(
                    scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
                return;
            }
            // T > 32 fallback: fast single-CTA Z2 kernel!
            qsa_topk_z2_single_reg_kernel<<<T, 256, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
            return;
        }
        const bool want_multi = (T <= kS3TopkMaxT) && ((s3_mode == 3) || (s3_mode == 1 && n_blocks >= 8192));
        if (want_multi) {
            int max_s = max(1, n_blocks / 2048);
            int S = min(max_s, max(1, 512 / T));
            if (y1_mode != 0) {
                S = min(S, kY1TopkMaxS);
                if (S > 1) {
                    dim3 grid(S, T);
                    if (z1_bypass != 0 && qsa_topk_z1_pdl_supported()) {
                        qsa_topk_y1_p1_kernel<true><<<grid, 256, 0, st>>>(
                            scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                        qsa_topk_z1_launch_pdl_secondary(grid, dim3(256u), st, qsa_topk_y1_p2_kernel<true>,
                            scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                        qsa_topk_z1_launch_pdl_secondary(grid, dim3(256u), st, qsa_topk_y1_p3_kernel<true>,
                            scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                    } else {
                        qsa_topk_y1_p1_kernel<false><<<grid, 256, 0, st>>>(
                            scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                        qsa_topk_y1_p2_kernel<false><<<grid, 256, 0, st>>>(
                            scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                        qsa_topk_y1_p3_kernel<false><<<grid, 256, 0, st>>>(
                            scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                    }
                    return;
                }
            }
            if (S > 1) {
                dim3 grid(S, T);
                if (z1_bypass != 0 && qsa_topk_z1_pdl_supported()) {
                    qsa_topk_s3_p1_kernel<true><<<grid, 256, 0, st>>>(
                        scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                    qsa_topk_z1_launch_pdl_secondary(grid, dim3(256u), st, qsa_topk_s3_p2_kernel<true>,
                        scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                } else {
                    qsa_topk_s3_p1_kernel<false><<<grid, 256, 0, st>>>(
                        scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                    qsa_topk_s3_p2_kernel<false><<<grid, 256, 0, st>>>(
                        scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, S);
                }
                return;
            }
        }
        if (sort_asc) {
            qsa_indexer_topk_blocks_fp16_s3_single_kernel<true><<<T, 256, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
        } else {
            qsa_indexer_topk_blocks_fp16_s3_single_kernel<false><<<T, 256, 0, st>>>(
                scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
        }
        return;
    }
    if (sort_asc) {
        qsa_indexer_topk_blocks_fp16_2pass_kernel<true><<<T, 256, 0, st>>>(
            scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
    } else {
        qsa_indexer_topk_blocks_fp16_2pass_kernel<false><<<T, 256, 0, st>>>(
            scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
    }
}

inline void launch_qsa_indexer_topk_blocks_fp16_2pass(
    const __half* scores,
    const int32_t* pos_ids,
    int32_t* sparse_blocks,
    int T, int n_blocks, int B_budget,
    cudaStream_t st = nullptr,
    bool sort_asc = false
) {
    launch_qsa_indexer_topk_blocks_fp16_2pass_impl(
        scores, pos_ids, sparse_blocks, T, n_blocks, B_budget, st, sort_asc, -1);
}

// ============================================================================
// WT-5A3: Shared-Group Sparse Block Expand + Fused Grouped FP16 2-Pass TopK
// - `qsa_expand_sparse_blocks_kernel<G>`: standalone vectorized int4 broadcast
//   of sparse_blocks_grp[T_grp, B_budget] -> sparse_blocks[T, B_budget].
// - `qsa_indexer_topk_blocks_grouped_fp16_2pass_kernel<SORT_ASC, G>`:
//   Runs 2-pass SMEM-compacting FP16/u16 Top-B on T_grp = (T + G - 1) / G rows
//   using causal min-pos `pos_min = min_{u in 0..cnt-1} pos_ids[g*G + u]`
//   (guaranteeing `blk_idx * 4 <= pos_ids[t]` for every token `t`, zero future
//   block leakage!) and directly expands sh_win_id[0..B_budget-1] from SMEM to
//   all `cnt` tokens in group `g` (zero intermediate sparse_blocks_grp buffer!).
// ============================================================================
template <int G>
__global__ void qsa_expand_sparse_blocks_kernel(
    const int32_t* __restrict__ sparse_blocks_grp, // [T_grp, B_budget]
    int32_t* __restrict__ sparse_blocks,           // [T, B_budget]
    int T, int B_budget
) {
    static_assert(G >= 1 && G <= 8, "G must be in 1..8");
    const int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int lane        = threadIdx.x & 31;
    const int g           = warp_global;
    const int t0          = g * G;
    if (t0 >= T) return;
    const int cnt = min(G, T - t0);

    const int32_t* src = sparse_blocks_grp + static_cast<size_t>(g) * B_budget;
    const bool vec4_ok = ((B_budget & 3) == 0)
                      && ((reinterpret_cast<uintptr_t>(sparse_blocks_grp) & 15u) == 0u)
                      && ((reinterpret_cast<uintptr_t>(sparse_blocks) & 15u) == 0u);
    if (vec4_ok) {
        const int B4 = B_budget >> 2;
        const int4* src4 = reinterpret_cast<const int4*>(src);
        for (int j = lane; j < B4; j += 32) {
            const int4 v = src4[j];
            #pragma unroll
            for (int u = 0; u < G; ++u) {
                if (u < cnt) {
                    int4* dst4 = reinterpret_cast<int4*>(sparse_blocks + static_cast<size_t>(t0 + u) * B_budget);
                    dst4[j] = v;
                }
            }
        }
    } else {
        for (int j = lane; j < B_budget; j += 32) {
            const int32_t v = src[j];
            #pragma unroll
            for (int u = 0; u < G; ++u) {
                if (u < cnt) {
                    sparse_blocks[static_cast<size_t>(t0 + u) * B_budget + j] = v;
                }
            }
        }
    }
}

template <int G>
inline void launch_qsa_expand_sparse_blocks(
    const int32_t* sparse_blocks_grp,
    int32_t* sparse_blocks,
    int T, int B_budget,
    cudaStream_t st = nullptr
) {
    if (T <= 0 || B_budget <= 0) return;
    const int T_grp = (T + G - 1) / G;
    const int grid  = (T_grp + 1) / 2; // 2 warps (64 threads) = 2 groups per CTA -> high SM wave count!
    qsa_expand_sparse_blocks_kernel<G><<<grid, 64, 0, st>>>(sparse_blocks_grp, sparse_blocks, T, B_budget);
}

template <bool SORT_ASC = false, int GROUP_G = 4>
__global__ void __launch_bounds__(256, 6) qsa_indexer_topk_blocks_grouped_fp16_2pass_kernel(
    const __half* __restrict__ scores_grp, // [T_grp, n_blocks] FP16
    const int32_t* __restrict__ pos_ids,   // [T] per-token positions
    int32_t* __restrict__ sparse_blocks,   // [T, B_budget] expanded output
    int T, int n_blocks, int B_budget
) {
    static_assert(GROUP_G >= 1 && GROUP_G <= 8, "GROUP_G must be in 1..8");
    const int g  = blockIdx.x;
    const int t0 = g * GROUP_G;
    if (t0 >= T) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int cnt  = min(GROUP_G, T - t0);

    // Causal minimum position across the group: guarantees blk_idx * 4 <= pos_ids[t] for ALL tokens in group g!
    // (When pos_ids[t0] is 4-aligned, pos_min >> 2 == pos_max >> 2, so the group's own KV block is included.)
    int32_t pos_min = pos_ids[t0];
    #pragma unroll
    for (int u = 1; u < GROUP_G; ++u) {
        if (u < cnt) pos_min = min(pos_min, pos_ids[t0 + u]);
    }
    const int max_blk = max(0, min(n_blocks, (pos_min >> 2) + 1));
    const __half* srow = scores_grp + static_cast<size_t>(g) * n_blocks;

    if (max_blk <= B_budget) {
        #pragma unroll
        for (int u = 0; u < GROUP_G; ++u) {
            if (u < cnt) {
                const int mb_u = max(0, min(n_blocks, (pos_ids[t0 + u] >> 2) + 1));
                int32_t* out_u = sparse_blocks + static_cast<size_t>(t0 + u) * B_budget;
                for (int i = tid; i < B_budget; i += 256) out_u[i] = (i < mb_u) ? i : mb_u;
            }
        }
        return;
    }

    __shared__ uint32_t sh_hist[2][256];
    __shared__ uint32_t sh_lo_hist[256];
    __shared__ alignas(16) int32_t sh_win_id[512];
    __shared__ uint32_t sh_cand[2048];
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_t_bin;
    __shared__ uint32_t sh_t_cnt;
    __shared__ int32_t  sh_above;
    __shared__ uint32_t sh_cnt_out;
    __shared__ uint32_t sh_cnt_cand;
    __shared__ uint32_t sh_cnt_eq;

    sh_hist[0][tid] = 0u;
    sh_hist[1][tid] = 0u;
    sh_lo_hist[tid] = 0u;
    if (tid == 0) {
        sh_cnt_out  = 0u;
        sh_cnt_cand = 0u;
        sh_cnt_eq   = 0u;
    }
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

    auto sort_and_broadcast_store = [&]() {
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
                    if (j >= 32 || (j == 1 && k >= 32)) {
                        __syncthreads();
                    } else {
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
        }
        const bool vec4_ok = ((B_budget & 3) == 0)
                          && ((reinterpret_cast<uintptr_t>(sparse_blocks) & 15u) == 0u);
        if (vec4_ok) {
            const int B4 = B_budget >> 2;
            const int4* src4 = reinterpret_cast<const int4*>(sh_win_id);
            for (int j = tid; j < B4; j += 256) {
                const int4 v = src4[j];
                #pragma unroll
                for (int u = 0; u < GROUP_G; ++u) {
                    if (u < cnt) {
                        int4* out4 = reinterpret_cast<int4*>(sparse_blocks + static_cast<size_t>(t0 + u) * B_budget);
                        out4[j] = v;
                    }
                }
            }
        } else {
            for (int i = tid; i < B_budget; i += 256) {
                const int32_t v = sh_win_id[i];
                #pragma unroll
                for (int u = 0; u < GROUP_G; ++u) {
                    if (u < cnt) {
                        sparse_blocks[static_cast<size_t>(t0 + u) * B_budget + i] = v;
                    }
                }
            }
        }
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
            hist_add_hi(static_cast<uint16_t>(v.x & 0xFFFFu));
            hist_add_hi(static_cast<uint16_t>(v.x >> 16));
            hist_add_hi(static_cast<uint16_t>(v.y & 0xFFFFu));
            hist_add_hi(static_cast<uint16_t>(v.y >> 16));
            hist_add_hi(static_cast<uint16_t>(v.z & 0xFFFFu));
            hist_add_hi(static_cast<uint16_t>(v.z >> 16));
            hist_add_hi(static_cast<uint16_t>(v.w & 0xFFFFu));
            hist_add_hi(static_cast<uint16_t>(v.w >> 16));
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
                emit_ge_hi(static_cast<uint16_t>(v.x & 0xFFFFu), b0 + 0);
                emit_ge_hi(static_cast<uint16_t>(v.x >> 16),      b0 + 1);
                emit_ge_hi(static_cast<uint16_t>(v.y & 0xFFFFu), b0 + 2);
                emit_ge_hi(static_cast<uint16_t>(v.y >> 16),      b0 + 3);
                emit_ge_hi(static_cast<uint16_t>(v.z & 0xFFFFu), b0 + 4);
                emit_ge_hi(static_cast<uint16_t>(v.z >> 16),      b0 + 5);
                emit_ge_hi(static_cast<uint16_t>(v.w & 0xFFFFu), b0 + 6);
                emit_ge_hi(static_cast<uint16_t>(v.w >> 16),      b0 + 7);
            }
            if (tail + tid < max_blk) emit_ge_hi(__ldg(srow_u16 + tail + tid), tail + tid);
        } else {
            for (int b = tid; b < max_blk; b += 256) emit_ge_hi(__ldg(srow_u16 + b), b);
        }
        __syncthreads();
        sort_and_broadcast_store();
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
                scan_p2_compact(static_cast<uint16_t>(v.x & 0xFFFFu), b0 + 0);
                scan_p2_compact(static_cast<uint16_t>(v.x >> 16),      b0 + 1);
                scan_p2_compact(static_cast<uint16_t>(v.y & 0xFFFFu), b0 + 2);
                scan_p2_compact(static_cast<uint16_t>(v.y >> 16),      b0 + 3);
                scan_p2_compact(static_cast<uint16_t>(v.z & 0xFFFFu), b0 + 4);
                scan_p2_compact(static_cast<uint16_t>(v.z >> 16),      b0 + 5);
                scan_p2_compact(static_cast<uint16_t>(v.w & 0xFFFFu), b0 + 6);
                scan_p2_compact(static_cast<uint16_t>(v.w >> 16),      b0 + 7);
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
        const uint32_t tie_q     = static_cast<uint32_t>(rem1 - gt_lo_cnt);
        const uint32_t n_cand    = min(sh_cnt_cand, 2048u);

        for (uint32_t i = static_cast<uint32_t>(tid); i < n_cand; i += 256u) {
            const uint32_t entry = sh_cand[i];
            const uint32_t lo    = entry >> 24;
            const int32_t  b     = static_cast<int32_t>(entry & 0x00FFFFFFu);
            if (lo > t_lo) {
                const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
            } else if (lo == t_lo) {
                if (cnt_eq_lo == tie_q || atomicAdd(&sh_cnt_eq, 1u) < tie_q) {
                    const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = b;
                }
            }
        }
        __syncthreads();
        sort_and_broadcast_store();
        return;
    }

    auto scan_p2_overflow = [&](uint16_t raw_bits, int blk_id) {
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
            scan_p2_overflow(static_cast<uint16_t>(v.x & 0xFFFFu), b0 + 0);
            scan_p2_overflow(static_cast<uint16_t>(v.x >> 16),      b0 + 1);
            scan_p2_overflow(static_cast<uint16_t>(v.y & 0xFFFFu), b0 + 2);
            scan_p2_overflow(static_cast<uint16_t>(v.y >> 16),      b0 + 3);
            scan_p2_overflow(static_cast<uint16_t>(v.z & 0xFFFFu), b0 + 4);
            scan_p2_overflow(static_cast<uint16_t>(v.z >> 16),      b0 + 5);
            scan_p2_overflow(static_cast<uint16_t>(v.w & 0xFFFFu), b0 + 6);
            scan_p2_overflow(static_cast<uint16_t>(v.w >> 16),      b0 + 7);
        }
        if (tail + tid < max_blk) scan_p2_overflow(__ldg(srow_u16 + tail + tid), tail + tid);
    } else {
        for (int b = tid; b < max_blk; b += 256) scan_p2_overflow(__ldg(srow_u16 + b), b);
    }
    __syncthreads();

    find_bucket_256_desc(sh_lo_hist[desc_bin], rem1);
    const uint32_t t_lo      = sh_t_bin;
    const int32_t  gt_lo_cnt = sh_above;
    const uint32_t cnt_eq_lo = sh_t_cnt;
    const uint32_t tie_q     = static_cast<uint32_t>(rem1 - gt_lo_cnt);

    auto emit_p3_overflow = [&](uint16_t raw_bits, int blk_id) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(raw_bits));
        if ((k >> 8) == t_hi) {
            const uint32_t lo = k & 0xFFu;
            if (lo > t_lo) {
                const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = blk_id;
            } else if (lo == t_lo) {
                if (cnt_eq_lo == tie_q || atomicAdd(&sh_cnt_eq, 1u) < tie_q) {
                    const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = blk_id;
                }
            }
        }
    };
    if (aligned8) {
        for (int i8 = tid; i8 < n8; i8 += 256) {
            const uint4 v = __ldg(p8 + i8);
            const int b0 = i8 << 3;
            emit_p3_overflow(static_cast<uint16_t>(v.x & 0xFFFFu), b0 + 0);
            emit_p3_overflow(static_cast<uint16_t>(v.x >> 16),      b0 + 1);
            emit_p3_overflow(static_cast<uint16_t>(v.y & 0xFFFFu), b0 + 2);
            emit_p3_overflow(static_cast<uint16_t>(v.y >> 16),      b0 + 3);
            emit_p3_overflow(static_cast<uint16_t>(v.z & 0xFFFFu), b0 + 4);
            emit_p3_overflow(static_cast<uint16_t>(v.z >> 16),      b0 + 5);
            emit_p3_overflow(static_cast<uint16_t>(v.w & 0xFFFFu), b0 + 6);
            emit_p3_overflow(static_cast<uint16_t>(v.w >> 16),      b0 + 7);
        }
        if (tail + tid < max_blk) emit_p3_overflow(__ldg(srow_u16 + tail + tid), tail + tid);
    } else {
        for (int b = tid; b < max_blk; b += 256) emit_p3_overflow(__ldg(srow_u16 + b), b);
    }
    __syncthreads();
    sort_and_broadcast_store();
}

// ============================================================================
// Wave Z2a Prefill Grouped Top-K (`OPTC_QSA_TOPK_PREFILL_Z2`, default ON = 1)
//   - Multi-CTA Split-K (`qsa_topk_pf_z2_p1/p2`, 4.94 MiB self-clearing static L2 scratch)
//     for `T_grp <= 352` -> fills all 170 SMs (3-4 CTAs/SM vs <1 CTA/SM baseline!).
//   - 512-thread 8-bank 10+6-bit 1-CTA (`qsa_topk_pf_z2_1cta_kernel`, 35.2 KB SMEM)
//     for `T_grp > 352` or small `n_blocks` -> 16 warps/CTA, LDG.256, 0B spills!
//   - Exact canonical ascending block-ID tie-breaking & deterministic ascending output!
// ============================================================================
static constexpr int kZ2PfMaxT    = 352;
static constexpr int kZ2PfMaxCand = kZ2MaxCand; // 2048

static __device__ alignas(16) uint32_t g_z2_pf_hi_hist[kZ2PfMaxT][kZ2TopkHiBins]; // 704 KiB (9-bit!)
static __device__ uint32_t             g_z2_pf_lo_hist[kZ2PfMaxT][kZ2TopkLoBins]; // 176 KiB (7-bit!)
static __device__ uint32_t             g_z2_pf_meta[kZ2PfMaxT][16];               // 22 KiB
static __device__ uint32_t             g_z2_pf_done[kZ2PfMaxT][2];                // 2.75 KiB
static __device__ alignas(16) int32_t  g_z2_pf_win[kZ2PfMaxT][512];               // 704 KiB
static __device__ uint32_t             g_z2_pf_cand[kZ2PfMaxT][kZ2PfMaxCand];     // 2.75 MiB
// Total static VRAM = 4.34 MiB (100% self-clearing!)

template <int BLOCK_THREADS, int GROUP_G>
__device__ __forceinline__ void z2_broadcast_store_group(
    int32_t* __restrict__ sparse_blocks,
    const int32_t* __restrict__ sh_win_id,
    int t0, int cnt, int B_budget, int tid
) {
    const bool vec4_ok = ((B_budget & 3) == 0)
                      && ((reinterpret_cast<uintptr_t>(sparse_blocks) & 15u) == 0u);
    if (vec4_ok) {
        const int B4 = B_budget >> 2;
        const int4* src4 = reinterpret_cast<const int4*>(sh_win_id);
        for (int j = tid; j < B4; j += BLOCK_THREADS) {
            const int4 v = src4[j];
            #pragma unroll
            for (int u = 0; u < GROUP_G; ++u) {
                if (u < cnt) {
                    int4* out4 = reinterpret_cast<int4*>(sparse_blocks + static_cast<size_t>(t0 + u) * B_budget);
                    out4[j] = v;
                }
            }
        }
    } else {
        for (int i = tid; i < B_budget; i += BLOCK_THREADS) {
            const int32_t v = sh_win_id[i];
            #pragma unroll
            for (int u = 0; u < GROUP_G; ++u) {
                if (u < cnt) {
                    sparse_blocks[static_cast<size_t>(t0 + u) * B_budget + i] = v;
                }
            }
        }
    }
}

template <int GROUP_G, bool USE_PDL = false>
__global__ void __launch_bounds__(256, 6) qsa_topk_pf_z2_p1_kernel(
    const __half* __restrict__ scores_grp,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int T_grp, int n_blocks, int B_budget, int S
) {
    static_assert(GROUP_G >= 1 && GROUP_G <= 8, "GROUP_G must be in 1..8");
    const int s  = blockIdx.x;
    const int g  = blockIdx.y;
    const int t0 = g * GROUP_G;
    if (g >= T_grp || t0 >= T || s >= S) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cnt  = min(GROUP_G, T - t0);

    int32_t pos_min = __ldg(pos_ids + t0);
    #pragma unroll
    for (int u = 1; u < GROUP_G; ++u) {
        if (u < cnt) pos_min = min(pos_min, __ldg(pos_ids + t0 + u));
    }
    const int max_blk = max(0, min(n_blocks, (pos_min >> 2) + 1));
    if (max_blk <= B_budget) {
        if (s == 0) {
            #pragma unroll
            for (int u = 0; u < GROUP_G; ++u) {
                if (u < cnt) {
                    const int mb_u = max(0, min(n_blocks, (__ldg(pos_ids + t0 + u) >> 2) + 1));
                    qsa_topk_z1_fill_row<256>(sparse_blocks + static_cast<size_t>(t0 + u) * B_budget, mb_u, B_budget, tid);
                }
            }
            if (tid == 0) g_z2_pf_meta[g][7] = 2u;
        }
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    __shared__ alignas(16) uint32_t sh_hist[4][kZ2TopkHiBins]; // 8 KB (4 banks x 512 x u32 -> 6 CTAs/SM!)
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ int      sh_is_last;

    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* h4 = reinterpret_cast<uint4*>(sh_hist);
        h4[tid]       = z4;
        h4[tid + 256] = z4;
    }
    __syncthreads();

    uint32_t* const sh_bank = sh_hist[warp & 3];
    const __half* srow = scores_grp + static_cast<size_t>(g) * n_blocks;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(srow);
    const int lead     = min(max_blk, static_cast<int>((16u - ((addr >> 1) & 15u)) & 15u));
    const int rem_blk  = max_blk - lead;
    const int n16_tot  = rem_blk >> 4;
    const int tail_beg = lead + (n16_tot << 4);
    const z2_u256_t* p16     = reinterpret_cast<const z2_u256_t*>(srow + lead);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    uint32_t my_zeros = 0u;
    auto hist_u16x2_z = [&](uint32_t k01) {
        const uint32_t lo = k01 & 0xFFFFu;
        const uint32_t hi = k01 >> 16;
        if (lo == 0x8000u) ++my_zeros; else atomicAdd(&sh_bank[lo >> kZ2TopkLoBits], 1u);
        if (hi == 0x8000u) ++my_zeros; else atomicAdd(&sh_bank[hi >> kZ2TopkLoBits], 1u);
    };
    if (s == 0 && tid < lead) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tid)));
        if (k == 0x8000u) ++my_zeros; else atomicAdd(&sh_bank[k >> kZ2TopkLoBits], 1u);
    }
    const int i16_beg = (n16_tot * s) / S;
    const int i16_end = (n16_tot * (s + 1)) / S;
    for (int i16 = i16_beg + tid; i16 < i16_end; i16 += 256) {
        const z2_u256_t v = z2_ldg256(p16 + i16);
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.a.x));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.a.y));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.a.z));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.a.w));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.b.x));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.b.y));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.b.z));
        hist_u16x2_z(qsa_half2_bits_to_sortable_u16x2(v.b.w));
    }
    if (s == S - 1 && (tail_beg + tid) < max_blk) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail_beg + tid)));
        if (k == 0x8000u) ++my_zeros; else atomicAdd(&sh_bank[k >> kZ2TopkLoBits], 1u);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) my_zeros += __shfl_down_sync(0xffffffffu, my_zeros, o);
    if (lane == 0 && my_zeros != 0u) atomicAdd(&sh_bank[kZ2TopkZeroHi], my_zeros);
    __syncthreads();

    {
        const int b0 = tid << 1;
        const uint32_t s0 = sh_hist[0][b0]     + sh_hist[1][b0]     + sh_hist[2][b0]     + sh_hist[3][b0];
        const uint32_t s1 = sh_hist[0][b0 + 1] + sh_hist[1][b0 + 1] + sh_hist[2][b0 + 1] + sh_hist[3][b0 + 1];
        if (s0) atomicAdd(&g_z2_pf_hi_hist[g][b0],     s0);
        if (s1) atomicAdd(&g_z2_pf_hi_hist[g][b0 + 1], s1);
    }

    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = z2_atom_add_acq_rel_gpu_u32(&g_z2_pf_done[g][0], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(S - 1)) ? 1 : 0;
        if (sh_is_last) g_z2_pf_done[g][0] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) {
        if constexpr (USE_PDL) qsa_topk_z1_pdl_trigger();
        return;
    }

    if (tid < 128) {
        uint4* g4 = reinterpret_cast<uint4*>(g_z2_pf_hi_hist[g]);
        uint4* s4 = reinterpret_cast<uint4*>(sh_hist[0]);
        s4[tid] = g4[tid];
        g4[tid] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int b0 = (kZ2TopkHiBins - 1) - (tid << 1);
    const int b1 = b0 - 1;
    const uint32_t c0 = sh_hist[0][b0];
    const uint32_t c1 = sh_hist[0][b1];
    const uint32_t sum2 = c0 + c1;
    uint32_t blk_exc = 0u, tot_h = 0u;
    z2_block_prefix_256(sum2, sh_w_sum, sh_w_exc, warp, lane, blk_exc, tot_h);
    const uint32_t blk_inc = blk_exc + sum2;
    const uint32_t B_u32   = static_cast<uint32_t>(B_budget);
    if (blk_exc < B_u32 && blk_inc >= B_u32) {
        if (blk_exc + c0 >= B_u32) {
            g_z2_pf_meta[g][0] = static_cast<uint32_t>(b0);
            g_z2_pf_meta[g][1] = blk_exc;
            g_z2_pf_meta[g][2] = c0;
            g_z2_pf_meta[g][3] = B_u32 - blk_exc;
            g_z2_pf_meta[g][7] = 0u;
        } else {
            g_z2_pf_meta[g][0] = static_cast<uint32_t>(b1);
            g_z2_pf_meta[g][1] = blk_exc + c0;
            g_z2_pf_meta[g][2] = c1;
            g_z2_pf_meta[g][3] = B_u32 - (blk_exc + c0);
            g_z2_pf_meta[g][7] = 0u;
        }
    }
    if constexpr (USE_PDL) {
        __syncthreads();
        qsa_topk_z1_pdl_trigger();
    }
}

template <bool SORT_ASC, int GROUP_G, bool USE_PDL = false>
__global__ void __launch_bounds__(256, 5) qsa_topk_pf_z2_p2_kernel(
    const __half* __restrict__ scores_grp,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int T_grp, int n_blocks, int B_budget, int S
) {
    static_assert(GROUP_G >= 1 && GROUP_G <= 8, "GROUP_G must be in 1..8");
    const int s  = blockIdx.x;
    const int g  = blockIdx.y;
    const int t0 = g * GROUP_G;
    if (g >= T_grp || t0 >= T || s >= S) return;
    const int cnt = min(GROUP_G, T - t0);

    int32_t pos_min = __ldg(pos_ids + t0);
    #pragma unroll
    for (int u = 1; u < GROUP_G; ++u) {
        if (u < cnt) pos_min = min(pos_min, __ldg(pos_ids + t0 + u));
    }
    const int max_blk = max(0, min(n_blocks, (pos_min >> 2) + 1));
    if constexpr (USE_PDL) {
        if (max_blk <= B_budget) return;
    }

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int l_bank = warp & 1;

    union PfP2Union {
        struct {
            uint32_t lo_loc[2][kZ2TopkLoBins]; // 1 KB
            uint32_t cand_loc[512];            // 2 KB
        } scan;
        alignas(16) int32_t tie_smem[kZ2PfMaxCand]; // 8 KB
    };
    __shared__ PfP2Union sh_u;
    __shared__ alignas(16) int32_t sh_win_id[512]; // 2 KB
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_t_lo;
    __shared__ uint32_t sh_gt_lo;
    __shared__ uint32_t sh_cnt_lo;
    __shared__ uint32_t sh_n_win;
    __shared__ uint32_t sh_n_cand;
    __shared__ uint32_t sh_cnt_out;
    __shared__ uint32_t sh_cnt_tie;
    __shared__ uint32_t sh_loc_win;
    __shared__ uint32_t sh_loc_cand;
    __shared__ uint32_t sh_g_win_base;
    __shared__ uint32_t sh_g_cand_base;
    __shared__ int      sh_is_last;

    sh_u.scan.lo_loc[tid >> 7][tid & 127] = 0u;
    if (tid == 0) { sh_loc_win = 0u; sh_loc_cand = 0u; }
    if constexpr (USE_PDL) qsa_topk_z1_pdl_wait();
    if (g_z2_pf_meta[g][7] != 0u) return;

    const uint32_t t_hi      = g_z2_pf_meta[g][0];
    const uint32_t t_hi_lo   = t_hi << kZ2TopkLoBits;
    const uint32_t t_hi_end  = (t_hi + 1u) << kZ2TopkLoBits;
    const uint32_t cnt_eq_hi = g_z2_pf_meta[g][2];
    const uint32_t rem1      = g_z2_pf_meta[g][3];
    const uint32_t B_u32     = static_cast<uint32_t>(B_budget);

    const __half* srow = scores_grp + static_cast<size_t>(g) * n_blocks;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(srow);
    const int lead     = min(max_blk, static_cast<int>((16u - ((addr >> 1) & 15u)) & 15u));
    const int rem_blk  = max_blk - lead;
    const int n16_tot  = rem_blk >> 4;
    const int tail_beg = lead + (n16_tot << 4);
    const z2_u256_t* p16     = reinterpret_cast<const z2_u256_t*>(srow + lead);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    __syncthreads();

    const bool exact_hi   = (cnt_eq_hi == rem1);
    const bool compact_ok = (!exact_hi) && (cnt_eq_hi <= static_cast<uint32_t>(kZ2PfMaxCand));

    auto emit_one = [&](uint32_t k, int blk_id) {
        if (exact_hi || k >= t_hi_end) {
            const uint32_t lidx = atomicAdd(&sh_loc_win, 1u);
            if (lidx < 512u) {
                sh_win_id[lidx] = blk_id;
            } else {
                const uint32_t idx = atomicAdd(&g_z2_pf_meta[g][4], 1u);
                if (idx < B_u32) g_z2_pf_win[g][idx] = blk_id;
            }
        } else {
            const uint32_t lo = k & 127u;
            if (compact_ok) {
                const uint32_t packed = (lo << 25) | static_cast<uint32_t>(blk_id);
                const uint32_t lidx = atomicAdd(&sh_loc_cand, 1u);
                if (lidx < 512u) {
                    sh_u.scan.cand_loc[lidx] = packed;
                } else {
                    const uint32_t cidx = atomicAdd(&g_z2_pf_meta[g][5], 1u);
                    if (cidx < static_cast<uint32_t>(kZ2PfMaxCand)) g_z2_pf_cand[g][cidx] = packed;
                }
            }
            atomicAdd(&sh_u.scan.lo_loc[l_bank][lo], 1u);
        }
    };

    if (s == 0 && tid < lead) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tid)));
        if (k >= t_hi_lo) emit_one(k, tid);
    }
    const int i16_beg = (n16_tot * s) / S;
    const int i16_end = (n16_tot * (s + 1)) / S;
    for (int i16 = i16_beg + tid; i16 < i16_end; i16 += 256) {
        const z2_u256_t v = z2_ldg256(p16 + i16);
        const uint32_t a0 = qsa_half2_bits_to_sortable_u16x2(v.a.x);
        const uint32_t a1 = qsa_half2_bits_to_sortable_u16x2(v.a.y);
        const uint32_t a2 = qsa_half2_bits_to_sortable_u16x2(v.a.z);
        const uint32_t a3 = qsa_half2_bits_to_sortable_u16x2(v.a.w);
        const uint32_t b0 = qsa_half2_bits_to_sortable_u16x2(v.b.x);
        const uint32_t b1 = qsa_half2_bits_to_sortable_u16x2(v.b.y);
        const uint32_t b2 = qsa_half2_bits_to_sortable_u16x2(v.b.z);
        const uint32_t b3 = qsa_half2_bits_to_sortable_u16x2(v.b.w);
        const uint32_t ma = z2_vmaxu2(z2_vmaxu2(a0, a1), z2_vmaxu2(a2, a3));
        const uint32_t mb = z2_vmaxu2(z2_vmaxu2(b0, b1), z2_vmaxu2(b2, b3));
        if (z2_hmax_u16x2(z2_vmaxu2(ma, mb)) >= t_hi_lo) {
            const int blk0 = lead + (i16 << 4);
            #pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                if (z2_hmax_u16x2(sub == 0 ? ma : mb) >= t_hi_lo) {
                    const uint32_t w0 = (sub == 0) ? a0 : b0;
                    const uint32_t w1 = (sub == 0) ? a1 : b1;
                    const uint32_t w2 = (sub == 0) ? a2 : b2;
                    const uint32_t w3 = (sub == 0) ? a3 : b3;
                    uint32_t ge_mask = z2_ge_mask_u4(w0, w1, w2, w3, t_hi_lo);
                    while (ge_mask != 0u) {
                        const int j = __ffs(ge_mask) - 1;
                        ge_mask &= (ge_mask - 1u);
                        emit_one(z2_extract_u16_from_u4(w0, w1, w2, w3, j), blk0 + (sub << 3) + j);
                    }
                }
            }
        }
    }
    if (s == S - 1 && (tail_beg + tid) < max_blk) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail_beg + tid)));
        if (k >= t_hi_lo) emit_one(k, tail_beg + tid);
    }
    __syncthreads();

    const uint32_t n_lw = min(sh_loc_win, 512u);
    const uint32_t n_lc = min(sh_loc_cand, 512u);
    if (tid == 0) {
        sh_g_win_base  = (n_lw > 0u) ? atomicAdd(&g_z2_pf_meta[g][4], n_lw) : 0u;
        sh_g_cand_base = (n_lc > 0u) ? atomicAdd(&g_z2_pf_meta[g][5], n_lc) : 0u;
    }
    __syncthreads();
    const uint32_t wb = sh_g_win_base;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_lw; i += 256u) {
        if (wb + i < B_u32) g_z2_pf_win[g][wb + i] = sh_win_id[i];
    }
    const uint32_t cb = sh_g_cand_base;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_lc; i += 256u) {
        if (cb + i < static_cast<uint32_t>(kZ2PfMaxCand)) g_z2_pf_cand[g][cb + i] = sh_u.scan.cand_loc[i];
    }
    if (!exact_hi && tid < kZ2TopkLoBins) {
        const uint32_t c = sh_u.scan.lo_loc[0][tid] + sh_u.scan.lo_loc[1][tid];
        if (c > 0u) atomicAdd(&g_z2_pf_lo_hist[g][tid], c);
    }

    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = z2_atom_add_acq_rel_gpu_u32(&g_z2_pf_done[g][1], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(S - 1)) ? 1 : 0;
        if (sh_is_last) g_z2_pf_done[g][1] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (!exact_hi && warp == 0) {
        const int lb0 = (kZ2TopkLoBins - 1) - (lane << 2);
        const uint32_t c0 = g_z2_pf_lo_hist[g][lb0 - 0];
        const uint32_t c1 = g_z2_pf_lo_hist[g][lb0 - 1];
        const uint32_t c2 = g_z2_pf_lo_hist[g][lb0 - 2];
        const uint32_t c3 = g_z2_pf_lo_hist[g][lb0 - 3];
        g_z2_pf_lo_hist[g][lb0 - 0] = 0u;
        g_z2_pf_lo_hist[g][lb0 - 1] = 0u;
        g_z2_pf_lo_hist[g][lb0 - 2] = 0u;
        g_z2_pf_lo_hist[g][lb0 - 3] = 0u;
        z2_scan_lo128_warp0(c0, c1, c2, c3, lb0, rem1, lane, sh_t_lo, sh_gt_lo, sh_cnt_lo);
    }
    if (tid == 0) {
        const uint32_t nw = min(g_z2_pf_meta[g][4], B_u32);
        const uint32_t nc = min(g_z2_pf_meta[g][5], static_cast<uint32_t>(kZ2PfMaxCand));
        sh_n_win   = nw;
        sh_n_cand  = nc;
        sh_cnt_out = nw;
        sh_cnt_tie = 0u;
        g_z2_pf_meta[g][4] = 0u;
        g_z2_pf_meta[g][5] = 0u;
        g_z2_pf_meta[g][7] = 2u;
    }
    __syncthreads();

    const uint32_t n_win  = sh_n_win;
    const uint32_t n_cand = sh_n_cand;
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_win; i += 256u) {
        sh_win_id[i] = g_z2_pf_win[g][i];
    }
    __syncthreads();

    if (!exact_hi) {
        const uint32_t t_lo      = sh_t_lo;
        const uint32_t gt_lo_cnt = sh_gt_lo;
        const uint32_t cnt_eq_lo = sh_cnt_lo;
        const uint32_t tie_q     = rem1 - gt_lo_cnt;

        if (compact_ok) {
            const uint32_t n_loop = (n_cand + 255u) & ~255u;
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_loop; i += 256u) {
                bool is_w = false, is_t = false;
                int32_t b = 0;
                if (i < n_cand) {
                    const uint32_t entry = g_z2_pf_cand[g][i];
                    const uint32_t lo    = entry >> 25;
                    b = static_cast<int32_t>(entry & 0x01FFFFFFu);
                    if (lo > t_lo || (lo == t_lo && cnt_eq_lo == tie_q)) is_w = true;
                    else if (lo == t_lo) is_t = true;
                }
                z2_warp_append_i32(is_w, b, &sh_cnt_out, sh_win_id, B_u32, lane);
                z2_warp_append_i32(is_t, b, &sh_cnt_tie, sh_u.tie_smem, static_cast<uint32_t>(kZ2PfMaxCand), lane);
            }
            __syncthreads();
            if (cnt_eq_lo > tie_q) {
                const int n_tie = static_cast<int>(min(sh_cnt_tie, static_cast<uint32_t>(kZ2PfMaxCand)));
                z2_bitonic_sort_smem_i32<256>(sh_u.tie_smem, n_tie, tid);
                const uint32_t base_out = sh_cnt_out;
                for (uint32_t i = static_cast<uint32_t>(tid); i < tie_q && i < static_cast<uint32_t>(n_tie); i += 256u) {
                    if (base_out + i < B_u32) sh_win_id[base_out + i] = sh_u.tie_smem[i];
                }
                __syncthreads();
            }
        } else {
            z2_overflow_scan_peeled_256(
                srow, max_blk, lead, n16_tot, tail_beg,
                t_hi_lo | t_lo, t_hi_end, gt_lo_cnt, tie_q, B_u32,
                sh_win_id, sh_u.tie_smem,
                &sh_cnt_out, sh_w_sum, sh_w_exc, tid, warp, lane);
        }
    }

    z2_bitonic_sort_smem_i32<256>(sh_win_id, B_budget, tid);
    z2_broadcast_store_group<256, GROUP_G>(sparse_blocks, sh_win_id, t0, cnt, B_budget, tid);
}

// Wave Z2a 256-Thread 4-Bank 9+7-bit Single-CTA Prefill Grouped Kernel (11.2 KB SMEM -> 6 CTAs/SM = 48 warps/SM!)
template <bool SORT_ASC, int GROUP_G>
__global__ void __launch_bounds__(256, 6) qsa_topk_pf_z2_1cta_kernel(
    const __half* __restrict__ scores_grp,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ sparse_blocks,
    int T, int n_blocks, int B_budget
) {
    static_assert(GROUP_G >= 1 && GROUP_G <= 8, "GROUP_G must be in 1..8");
    const int g  = blockIdx.x;
    const int t0 = g * GROUP_G;
    if (t0 >= T) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cnt  = min(GROUP_G, T - t0);

    int32_t pos_min = __ldg(pos_ids + t0);
    #pragma unroll
    for (int u = 1; u < GROUP_G; ++u) {
        if (u < cnt) pos_min = min(pos_min, __ldg(pos_ids + t0 + u));
    }
    const int max_blk = max(0, min(n_blocks, (pos_min >> 2) + 1));
    if (max_blk <= B_budget) {
        #pragma unroll
        for (int u = 0; u < GROUP_G; ++u) {
            if (u < cnt) {
                const int mb_u = max(0, min(n_blocks, (__ldg(pos_ids + t0 + u) >> 2) + 1));
                qsa_topk_z1_fill_row<256>(sparse_blocks + static_cast<size_t>(t0 + u) * B_budget, mb_u, B_budget, tid);
            }
        }
        return;
    }

    union Pf1CtaUnion {
        alignas(16) uint32_t hist[4][kZ2TopkHiBins]; // 8 KB (4 banks x 512 x u32 -> 2 warps/bank, 6 CTAs/SM!)
        alignas(16) uint32_t cand[kZ2MaxCand];       // 8 KB (reused in-place for tie sort!)
    };
    __shared__ Pf1CtaUnion sh_u;
    __shared__ uint32_t sh_lo_hist[2][kZ2TopkLoBins]; // 1 KB
    __shared__ alignas(16) int32_t sh_win_id[512];    // 2 KB
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_t_hi;
    __shared__ uint32_t sh_cnt_eq_hi;
    __shared__ uint32_t sh_rem1;
    __shared__ uint32_t sh_t_lo;
    __shared__ uint32_t sh_gt_lo;
    __shared__ uint32_t sh_cnt_lo;
    __shared__ uint32_t sh_cnt_out;
    __shared__ uint32_t sh_cnt_cand;

    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* h4 = reinterpret_cast<uint4*>(sh_u.hist);
        h4[tid]       = z4;
        h4[tid + 256] = z4;
        sh_lo_hist[tid >> 7][tid & 127] = 0u;
        if (tid == 0) { sh_cnt_out = 0u; sh_cnt_cand = 0u; }
    }
    __syncthreads();

    uint32_t* const sh_bank = sh_u.hist[warp & 3];
    const __half* srow = scores_grp + static_cast<size_t>(g) * n_blocks;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(srow);
    const int lead     = min(max_blk, static_cast<int>((16u - ((addr >> 1) & 15u)) & 15u));
    const int rem_blk  = max_blk - lead;
    const int n16_tot  = rem_blk >> 4;
    const int tail_beg = lead + (n16_tot << 4);
    const z2_u256_t* p16     = reinterpret_cast<const z2_u256_t*>(srow + lead);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    if (tid < lead) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tid)));
        atomicAdd(&sh_bank[k >> kZ2TopkLoBits], 1u);
    }
    for (int i16 = tid; i16 < n16_tot; i16 += 256) {
        const z2_u256_t v = z2_ldg256(p16 + i16);
        z2_hist_add_vec8_hi9(sh_bank, v.a);
        z2_hist_add_vec8_hi9(sh_bank, v.b);
    }
    if (tail_beg + tid < max_blk) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail_beg + tid)));
        atomicAdd(&sh_bank[k >> kZ2TopkLoBits], 1u);
    }
    __syncthreads();

    const int b0 = (kZ2TopkHiBins - 1) - (tid << 1);
    const int b1 = b0 - 1;
    const uint32_t c0 = sh_u.hist[0][b0] + sh_u.hist[1][b0] + sh_u.hist[2][b0] + sh_u.hist[3][b0];
    const uint32_t c1 = sh_u.hist[0][b1] + sh_u.hist[1][b1] + sh_u.hist[2][b1] + sh_u.hist[3][b1];
    const uint32_t sum2 = c0 + c1;
    uint32_t blk_exc = 0u, tot_h = 0u;
    z2_block_prefix_256(sum2, sh_w_sum, sh_w_exc, warp, lane, blk_exc, tot_h);
    const uint32_t blk_inc = blk_exc + sum2;
    const uint32_t B_u32   = static_cast<uint32_t>(B_budget);
    if (blk_exc < B_u32 && blk_inc >= B_u32) {
        if (blk_exc + c0 >= B_u32) {
            sh_t_hi = static_cast<uint32_t>(b0); sh_cnt_eq_hi = c0; sh_rem1 = B_u32 - blk_exc;
        } else {
            sh_t_hi = static_cast<uint32_t>(b1); sh_cnt_eq_hi = c1; sh_rem1 = B_u32 - (blk_exc + c0);
        }
    }
    __syncthreads();

    const uint32_t t_hi      = sh_t_hi;
    const uint32_t t_hi_lo   = t_hi << kZ2TopkLoBits;
    const uint32_t t_hi_end  = (t_hi + 1u) << kZ2TopkLoBits;
    const uint32_t cnt_eq_hi = sh_cnt_eq_hi;
    const uint32_t rem1      = sh_rem1;
    const bool exact_hi      = (cnt_eq_hi == rem1);
    const bool compact_ok    = (!exact_hi) && (cnt_eq_hi <= static_cast<uint32_t>(kZ2MaxCand));
    const int  l_bank        = warp & 1;

    auto emit_one = [&](uint32_t k, int blk_id) {
        if (exact_hi || k >= t_hi_end) {
            const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
            if (idx < B_u32) sh_win_id[idx] = blk_id;
        } else {
            const uint32_t lo = k & 127u;
            if (compact_ok) {
                const uint32_t cidx = atomicAdd(&sh_cnt_cand, 1u);
                if (cidx < static_cast<uint32_t>(kZ2MaxCand)) sh_u.cand[cidx] = (lo << 25) | static_cast<uint32_t>(blk_id);
            }
            atomicAdd(&sh_lo_hist[l_bank][lo], 1u);
        }
    };

    if (tid < lead) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tid)));
        if (k >= t_hi_lo) emit_one(k, tid);
    }
    for (int i16 = tid; i16 < n16_tot; i16 += 256) {
        const z2_u256_t v = z2_ldg256(p16 + i16);
        const uint32_t a0 = qsa_half2_bits_to_sortable_u16x2(v.a.x);
        const uint32_t a1 = qsa_half2_bits_to_sortable_u16x2(v.a.y);
        const uint32_t a2 = qsa_half2_bits_to_sortable_u16x2(v.a.z);
        const uint32_t a3 = qsa_half2_bits_to_sortable_u16x2(v.a.w);
        const uint32_t bb0 = qsa_half2_bits_to_sortable_u16x2(v.b.x);
        const uint32_t bb1 = qsa_half2_bits_to_sortable_u16x2(v.b.y);
        const uint32_t bb2 = qsa_half2_bits_to_sortable_u16x2(v.b.z);
        const uint32_t bb3 = qsa_half2_bits_to_sortable_u16x2(v.b.w);
        const uint32_t ma = z2_vmaxu2(z2_vmaxu2(a0, a1), z2_vmaxu2(a2, a3));
        const uint32_t mb = z2_vmaxu2(z2_vmaxu2(bb0, bb1), z2_vmaxu2(bb2, bb3));
        if (z2_hmax_u16x2(z2_vmaxu2(ma, mb)) >= t_hi_lo) {
            const int blk0 = lead + (i16 << 4);
            #pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                if (z2_hmax_u16x2(sub == 0 ? ma : mb) >= t_hi_lo) {
                    const uint32_t w0 = (sub == 0) ? a0 : bb0;
                    const uint32_t w1 = (sub == 0) ? a1 : bb1;
                    const uint32_t w2 = (sub == 0) ? a2 : bb2;
                    const uint32_t w3 = (sub == 0) ? a3 : bb3;
                    uint32_t ge_mask = z2_ge_mask_u4(w0, w1, w2, w3, t_hi_lo);
                    while (ge_mask != 0u) {
                        const int j = __ffs(ge_mask) - 1;
                        ge_mask &= (ge_mask - 1u);
                        emit_one(z2_extract_u16_from_u4(w0, w1, w2, w3, j), blk0 + (sub << 3) + j);
                    }
                }
            }
        }
    }
    if (tail_beg + tid < max_blk) {
        const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + tail_beg + tid)));
        if (k >= t_hi_lo) emit_one(k, tail_beg + tid);
    }
    __syncthreads();

    if (!exact_hi) {
        if (warp == 0) {
            const int lb0 = (kZ2TopkLoBins - 1) - (lane << 2);
            z2_scan_lo128_warp0(
                sh_lo_hist[0][lb0 - 0] + sh_lo_hist[1][lb0 - 0],
                sh_lo_hist[0][lb0 - 1] + sh_lo_hist[1][lb0 - 1],
                sh_lo_hist[0][lb0 - 2] + sh_lo_hist[1][lb0 - 2],
                sh_lo_hist[0][lb0 - 3] + sh_lo_hist[1][lb0 - 3],
                lb0, rem1, lane, sh_t_lo, sh_gt_lo, sh_cnt_lo);
        }
        __syncthreads();

        const uint32_t t_lo      = sh_t_lo;
        const uint32_t gt_lo_cnt = sh_gt_lo;
        const uint32_t cnt_eq_lo = sh_cnt_lo;
        const uint32_t tie_q     = rem1 - gt_lo_cnt;

        if (compact_ok) {
            const uint32_t n_cand = min(sh_cnt_cand, static_cast<uint32_t>(kZ2MaxCand));
            const uint32_t n_loop = (n_cand + 255u) & ~255u;
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_loop; i += 256u) {
                bool is_w = false;
                int32_t b = 0;
                if (i < n_cand) {
                    const uint32_t entry = sh_u.cand[i];
                    const uint32_t lo    = entry >> 25;
                    b = static_cast<int32_t>(entry & 0x01FFFFFFu);
                    if (lo > t_lo || (lo == t_lo && cnt_eq_lo == tie_q)) is_w = true;
                    sh_u.cand[i] = (lo == t_lo) ? static_cast<uint32_t>(b) : 0x7FFFFFFFu;
                }
                z2_warp_append_i32(is_w, b, &sh_cnt_out, sh_win_id, B_u32, lane);
            }
            __syncthreads();
            if (cnt_eq_lo > tie_q) {
                int32_t* tie_in_place = reinterpret_cast<int32_t*>(sh_u.cand);
                z2_bitonic_sort_smem_i32<256>(tie_in_place, static_cast<int>(n_cand), tid);
                const uint32_t base_out = sh_cnt_out;
                for (uint32_t i = static_cast<uint32_t>(tid); i < tie_q; i += 256u) {
                    if (base_out + i < B_u32) sh_win_id[base_out + i] = tie_in_place[i];
                }
                __syncthreads();
            }
        } else {
            z2_overflow_scan_peeled_256(
                srow, max_blk, lead, n16_tot, tail_beg,
                t_hi_lo | t_lo, t_hi_end, gt_lo_cnt, tie_q, B_u32,
                sh_win_id, reinterpret_cast<int32_t*>(sh_u.cand),
                &sh_cnt_out, sh_w_sum, sh_w_exc, tid, warp, lane);
        }
    }

    z2_bitonic_sort_smem_i32<256>(sh_win_id, B_budget, tid);
    z2_broadcast_store_group<256, GROUP_G>(sparse_blocks, sh_win_id, t0, cnt, B_budget, tid);
}

template <int G>
inline void launch_qsa_indexer_topk_blocks_grouped_fp16_2pass_impl(
    const __half* scores_grp,
    const int32_t* pos_ids,
    int32_t* sparse_blocks,
    int T, int n_blocks, int B_budget,
    cudaStream_t st,
    bool sort_asc,
    int z2_prefill_override = -1
) {
    if (T <= 0 || B_budget <= 0) return;
    if (optc_qwen4_topk_short_bypass() && n_blocks <= B_budget) {
        qsa_topk_z1_fill_trivial_kernel<<<T, 128, 0, st>>>(pos_ids, sparse_blocks, T, n_blocks, B_budget);
        return;
    }
    const int pf_z2 = (z2_prefill_override >= 0) ? z2_prefill_override : optc_qsa_topk_prefill_z2_mode();
    const int T_grp = (T + G - 1) / G;
    if (pf_z2 != 0 && B_budget <= 512 && n_blocks <= 0x00FFFFFF) {
        if (n_blocks <= B_budget) {
            qsa_topk_z1_fill_trivial_kernel<<<T, 128, 0, st>>>(pos_ids, sparse_blocks, T, n_blocks, B_budget);
            return;
        }
        // pf_z2 == 1: auto (Split-K target 680 CTAs for T_grp <= 352, else 512t 1-CTA)
        // pf_z2 == 2: force 512t 1-CTA (benchmark ablation)
        // pf_z2 == 3: Split-K target 510 CTAs (benchmark ablation)
        if (pf_z2 != 2 && T_grp <= kZ2PfMaxT) {
            const int target_ctas = (pf_z2 == 3) ? 510 : 680;
            const int max_s = max(1, n_blocks / 4096);
            const int S = min(32, min(max_s, max(1, target_ctas / T_grp)));
            if (S > 1) {
                dim3 grid(S, T_grp);
                const bool use_pdl = (optc_qsa_topk_bypass_z1() != 0) && qsa_topk_z1_pdl_supported();
                if (use_pdl) {
                    qsa_topk_pf_z2_p1_kernel<G, true><<<grid, 256, 0, st>>>(
                        scores_grp, pos_ids, sparse_blocks, T, T_grp, n_blocks, B_budget, S);
                    if (sort_asc) {
                        qsa_topk_z1_launch_pdl_secondary(grid, dim3(256u), st, qsa_topk_pf_z2_p2_kernel<true, G, true>,
                            scores_grp, pos_ids, sparse_blocks, T, T_grp, n_blocks, B_budget, S);
                    } else {
                        qsa_topk_z1_launch_pdl_secondary(grid, dim3(256u), st, qsa_topk_pf_z2_p2_kernel<false, G, true>,
                            scores_grp, pos_ids, sparse_blocks, T, T_grp, n_blocks, B_budget, S);
                    }
                } else {
                    qsa_topk_pf_z2_p1_kernel<G, false><<<grid, 256, 0, st>>>(
                        scores_grp, pos_ids, sparse_blocks, T, T_grp, n_blocks, B_budget, S);
                    if (sort_asc) {
                        qsa_topk_pf_z2_p2_kernel<true, G, false><<<grid, 256, 0, st>>>(
                            scores_grp, pos_ids, sparse_blocks, T, T_grp, n_blocks, B_budget, S);
                    } else {
                        qsa_topk_pf_z2_p2_kernel<false, G, false><<<grid, 256, 0, st>>>(
                            scores_grp, pos_ids, sparse_blocks, T, T_grp, n_blocks, B_budget, S);
                    }
                }
                return;
            }
        }
        if (sort_asc) {
            qsa_topk_pf_z2_1cta_kernel<true, G><<<T_grp, 256, 0, st>>>(
                scores_grp, pos_ids, sparse_blocks, T, n_blocks, B_budget);
        } else {
            qsa_topk_pf_z2_1cta_kernel<false, G><<<T_grp, 256, 0, st>>>(
                scores_grp, pos_ids, sparse_blocks, T, n_blocks, B_budget);
        }
        return;
    }
    if (sort_asc) {
        qsa_indexer_topk_blocks_grouped_fp16_2pass_kernel<true, G><<<T_grp, 256, 0, st>>>(
            scores_grp, pos_ids, sparse_blocks, T, n_blocks, B_budget);
    } else {
        qsa_indexer_topk_blocks_grouped_fp16_2pass_kernel<false, G><<<T_grp, 256, 0, st>>>(
            scores_grp, pos_ids, sparse_blocks, T, n_blocks, B_budget);
    }
}

template <int G>
inline void launch_qsa_indexer_topk_blocks_grouped_fp16_2pass(
    const __half* scores_grp,
    const int32_t* pos_ids,
    int32_t* sparse_blocks,
    int T, int n_blocks, int B_budget,
    cudaStream_t st = nullptr,
    bool sort_asc = false
) {
    launch_qsa_indexer_topk_blocks_grouped_fp16_2pass_impl<G>(
        scores_grp, pos_ids, sparse_blocks, T, n_blocks, B_budget, st, sort_asc, -1);
}

// End-to-end WT-5A3 Grouped Indexer + TopK pipeline (G=1, 2, or 4):
//   1) qsa_pool_idx_q_kernel<G> (mean or signed max-abs) -> Q_i8_grp[T_grp], Q_sc_grp[T_grp], optional pos_grp[T_grp]
//   2) launch_qsa_rows_int8_fp16_v3 (or v2) on T_grp rows -> scores_grp[T_grp, NB]
//   3) launch_qsa_indexer_topk_blocks_grouped_fp16_2pass<G> -> sparse_blocks[T, B_budget] directly (0 expand launch!)
template <int G>
inline void launch_qsa_grouped_indexer_topk_fp16(
    const int32_t* Q_i8,          // [T, 4, D/4]
    const float*   Q_sc,          // [T, 4]
    const int32_t* K_i8,          // [NB, D/4]
    const float*   K_sc,          // [NB]
    const int32_t* pos_ids,       // [T]
    int32_t*       Q_i8_grp_ws,   // [T_grp, 4, D/4] (unused if G == 1)
    float*         Q_sc_grp_ws,   // [T_grp, 4]      (unused if G == 1)
    int32_t*       pos_grp_ws,    // [T_grp]         (optional; may be nullptr)
    __half*        scores_grp_ws, // [T_grp, NB] FP16
    int32_t*       sparse_blocks, // [T, B_budget]
    int T, int NB, int B_budget,
    int pool_mode = 0,            // 0 = mean, 1 = max_abs_signed
    int idx_head_dim = 128,
    cudaStream_t st = nullptr,
    bool sort_asc = false,
    bool use_v3_scorer = true
) {
    if (T <= 0 || NB <= 0 || B_budget <= 0) return;
    if constexpr (G == 1) {
        const int32_t* d_pos_last = (pos_ids != nullptr) ? (pos_ids + (T - 1)) : nullptr;
        if (use_v3_scorer) {
            launch_qsa_rows_int8_fp16_v3(Q_i8, Q_sc, K_i8, K_sc, scores_grp_ws, T, NB, idx_head_dim, st, d_pos_last);
        } else {
            launch_qsa_rows_int8_fp16(Q_i8, Q_sc, K_i8, K_sc, scores_grp_ws, T, NB, idx_head_dim, st, d_pos_last);
        }
        launch_qsa_indexer_topk_blocks_fp16_2pass(scores_grp_ws, pos_ids, sparse_blocks, T, NB, B_budget, st, sort_asc);
    } else {
        const int T_grp = (T + G - 1) / G;
        launch_qsa_pool_idx_q<G>(
            Q_i8, Q_sc, pos_ids, Q_i8_grp_ws, Q_sc_grp_ws, pos_grp_ws,
            T, pool_mode, idx_head_dim, st);
        const int32_t* d_pos_last = (pos_grp_ws != nullptr)
            ? (pos_grp_ws + (T_grp - 1))
            : ((pos_ids != nullptr) ? (pos_ids + (T - 1)) : nullptr);
        if (use_v3_scorer) {
            launch_qsa_rows_int8_fp16_v3(Q_i8_grp_ws, Q_sc_grp_ws, K_i8, K_sc, scores_grp_ws, T_grp, NB, idx_head_dim, st, d_pos_last);
        } else {
            launch_qsa_rows_int8_fp16(Q_i8_grp_ws, Q_sc_grp_ws, K_i8, K_sc, scores_grp_ws, T_grp, NB, idx_head_dim, st, d_pos_last);
        }
        launch_qsa_indexer_topk_blocks_grouped_fp16_2pass<G>(
            scores_grp_ws, pos_ids, sparse_blocks, T, NB, B_budget, st, sort_asc);
    }
}

// ============================================================================
// 4) Exact `Qwen4MoeTextPLELayer` (Layer-1 Per-Layer Embedding, Lines 970-992)
//    - key_normed[T, 4, H]   = norm_key(emb @ key_proj^T)
//    - query_normed[T, 4, H] = norm_query(X)
//    - value[T, H]           = emb @ value_proj^T
//    - gate = signed_sqrt((key_normed . query_normed) / sqrt(H))
//    - gv[T, 4, H] = sigmoid(gate) * value
//    - X += gv + dilated_conv1d_silu(norm_conv(gv), k=4, dilation=4)
// ============================================================================
__global__ void ple_gate_value_kernel(
    const __nv_bfloat16* __restrict__ K_norm, // [T, 4, H]
    const __nv_bfloat16* __restrict__ Q_norm, // [T, 4, H]
    const __nv_bfloat16* __restrict__ Val,    // [T, H]
    __nv_bfloat16* __restrict__ GV_out,       // [T, 4, H]
    int T, int H
) {
    const int t = blockIdx.x;
    const int s = blockIdx.y; // 0..3
    if (t >= T || s >= 4) return;
    const int tid = threadIdx.x;
    const size_t base = (static_cast<size_t>(t) * 4 + s) * H;
    const __nv_bfloat16* kr = K_norm + base;
    const __nv_bfloat16* qr = Q_norm + base;

    float dot = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) dot = fmaf(__bfloat162float(kr[i]), __bfloat162float(qr[i]), dot);
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) {
            float g = v * rsqrtf(static_cast<float>(H));
            float sg = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g >= 0.0f ? 1.0f : -1.0f);
            sm[0] = 1.0f / (1.0f + __expf(-sg));
        }
    }
    __syncthreads();
    const float gate_sig = sm[0];
    const __nv_bfloat16* vr = Val + static_cast<size_t>(t) * H;
    __nv_bfloat16* out = GV_out + base;
    for (int i = tid; i < H; i += blockDim.x) {
        out[i] = __float2bfloat16(gate_sig * __bfloat162float(vr[i]));
    }
}

// Dilated causal depthwise Conv1d (kernel_size=4, dilation=3 for real Qwen4-35B OR dilation=4 for M8) + SiLU + residual add into X[T, 4, H]!
// When WRITE_STATE=false (Zero-Replay speculative verify), leaves conv_state untouched (`gv_norm` retains [0..T-1, C] for prefix commit!).
template <bool WRITE_STATE = true>
__global__ void ple_dilated_conv_add_kernel(
    const __nv_bfloat16* __restrict__ gv_raw,    // [T, C] (C = 4*H)
    const __nv_bfloat16* __restrict__ gv_norm,   // [T, C]
    __nv_bfloat16* __restrict__ conv_state,      // [C, 12] rolling last-12 history
    const __nv_bfloat16* __restrict__ conv_w,    // [C, 4]
    __nv_bfloat16* __restrict__ X_hc4,           // [T, C] updated in-place: X += gv_raw + silu(conv(gv_norm))!
    int T, int C, int dilation = 4
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float w0 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    float w1 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    float w2 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    float w3 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    const int i0 = 12 - 3 * dilation; // d=3 -> 3 (t-9); d=4 -> 0 (t-12)
    const int i1 = 12 - 2 * dilation; // d=3 -> 6 (t-6); d=4 -> 4 (t-8)
    const int i2 = 12 - 1 * dilation; // d=3 -> 9 (t-3); d=4 -> 8 (t-4)

    float h[12];
    __nv_bfloat16* st = conv_state + static_cast<size_t>(c) * 12;
    #pragma unroll
    for (int i = 0; i < 12; ++i) h[i] = __bfloat162float(st[i]);

    for (int t = 0; t < T; ++t) {
        size_t off = static_cast<size_t>(t) * C + c;
        float x = __bfloat162float(gv_norm[off]);
        float y = w0 * h[i0] + w1 * h[i1] + w2 * h[i2] + w3 * x;
        float sy = y / (1.0f + __expf(-y));
        float add = __bfloat162float(gv_raw[off]) + sy;
        X_hc4[off] = __float2bfloat16(__bfloat162float(X_hc4[off]) + add);
        #pragma unroll
        for (int i = 0; i < 11; ++i) h[i] = h[i + 1];
        h[11] = x;
    }

    if constexpr (WRITE_STATE) {
        #pragma unroll
        for (int i = 0; i < 12; ++i) st[i] = __float2bfloat16(h[i]);
    }
}

// Tier 1B: Multi-Branch Read-Only Layer-1 PLE Dilated Conv (grid = dim3((C+255)/256, B_br), 0-ULP bit-exact!)
__global__ void ple_dilated_conv_add_branches_kernel(
    const __nv_bfloat16* __restrict__ gv_raw,     // [B_br * L_br, C]
    const __nv_bfloat16* __restrict__ gv_norm,    // [B_br * L_br, C]
    const __nv_bfloat16* __restrict__ conv_state, // [C, 12] (READ-ONLY shared across all branches!)
    const __nv_bfloat16* __restrict__ conv_w,     // [C, 4]
    __nv_bfloat16* __restrict__ X_hc4,            // [B_br * L_br, C] updated in-place
    int L_br, int C, int dilation = 4
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) return;

    const float w0 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    const int i0 = 12 - 3 * dilation;
    const int i1 = 12 - 2 * dilation;
    const int i2 = 12 - 1 * dilation;

    float h[12];
    const __nv_bfloat16* st = conv_state + static_cast<size_t>(c) * 12;
    #pragma unroll
    for (int i = 0; i < 12; ++i) h[i] = __bfloat162float(st[i]);

    const size_t t_off = static_cast<size_t>(b) * L_br;
    for (int t = 0; t < L_br; ++t) {
        const size_t off = (t_off + t) * C + c;
        const float x = __bfloat162float(gv_norm[off]);
        const float y = w0 * h[i0] + w1 * h[i1] + w2 * h[i2] + w3 * x;
        const float sy = y / (1.0f + __expf(-y));
        const float add = __bfloat162float(gv_raw[off]) + sy;
        X_hc4[off] = __float2bfloat16(__bfloat162float(X_hc4[off]) + add);
        #pragma unroll
        for (int i = 0; i < 11; ++i) h[i] = h[i + 1];
        h[11] = x;
    }
}

// Prefill 2D-Grid Parallel Dilated Causal Depthwise Conv1d + SiLU + Residual Add into X[T, 4*H]!
// Eliminates the 33ms 1024-iteration serial loop at Layer-1 PLE -> ~0.15ms (220x faster, 100% bit-exact!).
__global__ void ple_dilated_conv_add_prefill_kernel(
    const __nv_bfloat16* __restrict__ gv_raw,     // [T, C]
    const __nv_bfloat16* __restrict__ gv_norm,    // [T, C]
    const __nv_bfloat16* __restrict__ conv_state, // [C, 12] (read-only!)
    const __nv_bfloat16* __restrict__ conv_w,     // [C, 4]
    __nv_bfloat16* __restrict__ X_hc4,            // [T, C] updated in-place
    int T, int C, int dilation = 4
) {
    const int c  = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * 32;
    if (c >= C || t0 >= T) return;
    const int t1 = (t0 + 32 < T) ? (t0 + 32) : T;

    const float w0 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    const __nv_bfloat16* st = conv_state + static_cast<size_t>(c) * 12;
    auto load_hist = [&](int idx) -> float {
        if (idx < 0) return __bfloat162float(st[12 + idx]);
        return __bfloat162float(gv_norm[static_cast<size_t>(idx) * C + c]);
    };

    const int d1 = dilation, d2 = 2 * dilation, d3 = 3 * dilation;
    for (int t = t0; t < t1; ++t) {
        const size_t off = static_cast<size_t>(t) * C + c;
        const float x  = __bfloat162float(gv_norm[off]);
        const float h0 = load_hist(t - d3);
        const float h1 = load_hist(t - d2);
        const float h2 = load_hist(t - d1);
        const float y  = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        const float sy = y / (1.0f + __expf(-y));
        const float add = __bfloat162float(gv_raw[off]) + sy;
        X_hc4[off] = __float2bfloat16(__bfloat162float(X_hc4[off]) + add);
    }
}

__global__ void ple_conv_state_update_tail_kernel(
    const __nv_bfloat16* __restrict__ gv_norm, // [T, C]
    __nv_bfloat16* __restrict__ conv_state,    // [C, 12]
    int T, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || T <= 0) return;
    __nv_bfloat16* st = conv_state + static_cast<size_t>(c) * 12;
    if (T >= 12) {
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            st[i] = gv_norm[static_cast<size_t>(T - 12 + i) * C + c];
        }
    } else {
        __nv_bfloat16 h[12];
        #pragma unroll
        for (int i = 0; i < 12; ++i) h[i] = st[i];
        for (int t = 0; t < T; ++t) {
            #pragma unroll
            for (int i = 0; i < 11; ++i) h[i] = h[i + 1];
            h[11] = gv_norm[static_cast<size_t>(t) * C + c];
        }
        #pragma unroll
        for (int i = 0; i < 12; ++i) st[i] = h[i];
    }
}

inline void launch_ple_dilated_conv_add_prefill(
    const __nv_bfloat16* gv_raw, const __nv_bfloat16* gv_norm,
    __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
    __nv_bfloat16* X_hc4, int T, int C, int dilation, cudaStream_t st = nullptr
) {
    ple_dilated_conv_add_prefill_kernel<<<dim3((C + 255) / 256, (T + 31) / 32), 256, 0, st>>>(
        gv_raw, gv_norm, conv_state, conv_w, X_hc4, T, C, dilation);
    ple_conv_state_update_tail_kernel<<<(C + 255) / 256, 256, 0, st>>>(gv_norm, conv_state, T, C);
}

// Zero-Replay Speculative PLE Conv1d State Commit: shifts `conv_state[c, 0..11]` forward by `n_commit` rows from `gv_norm`!
__global__ void ple_conv_commit_kernel(
    const __nv_bfloat16* __restrict__ gv_norm, // [T_verify, C]
    __nv_bfloat16* __restrict__ conv_state,    // [C, 12]
    int n_commit, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || n_commit <= 0) return;
    __nv_bfloat16* st = conv_state + static_cast<size_t>(c) * 12;
    __nv_bfloat16 h[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) h[i] = st[i];
    for (int t = 0; t < n_commit; ++t) {
        #pragma unroll
        for (int i = 0; i < 11; ++i) h[i] = h[i + 1];
        h[11] = gv_norm[static_cast<size_t>(t) * C + c];
    }
    #pragma unroll
    for (int i = 0; i < 12; ++i) st[i] = h[i];
}

} // namespace optc::kernels
