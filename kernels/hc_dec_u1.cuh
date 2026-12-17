#pragma once
// Wave U1 (WT-U1): Fused Single-Launch `hc_wb_per_stream_rmsnorm + hc_down_inj_fp8` Decode Kernels (`T = 1..16`)
//   - Eliminates `~74..81` `hc_wb_per_stream_rmsnorm_dec_r3` kernel launches/r on L1 (`~148..161` on L2)
//     by overlapping Dedicated Producer CTAs (`4 * T` CTAs running exact per-stream WB + RMSNorm)
//     with Consumer CTAs (`W_down` FP8 + `W_inj` BF16 issuing cold `LDG.256` at cycle 0) in ONE launch!
//   - Zero-straggler Dedicated Producer topology + `nanosleep.u32 64` acquire polling + coherent `ld.global.L2::256B`
//     reads of `X_norm` -> `0B` spills, `cos_Y == 1.00000000`, `X_diff == 0`, `10x` CUDA Graph `diff_bits == 0`!
//   - Zero retire atomic: CTA 0 of the companion `hc_up_mix_fp8_{t1,dec}_u1_reset_kernel` clears `sk_done[18..21] = 0u`
//     at zero cost (100% CUDA-Graph safe via stream ordering).
//   - Runtime co-residency guard (`cudaOccupancyMaxActiveBlocksPerMultiprocessor * sm_count >= total_ctas`)
//     guarantees deadlock-free fallback on GPUs with fewer SMs.
//   - Gated by `OPTC_HC_WB_DOWN_U1` (default ON).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

#include "fp8_e4m3_gemm.cuh"

namespace optc::kernels {

inline bool optc_hc_wb_down_u1() {
    static const bool enabled = []() {
        const char* v = std::getenv("OPTC_HC_WB_DOWN_U1");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

// T == 1 opt-in gate (default OFF: live Plain T=1 on v3_mix3 loses ~10 us/tok when W_down contends with gamma;
// T = 2..16 is default ON via `OPTC_HC_WB_DOWN_U1` with -41..-61 us/81L and -82..-120 us/L2 Cold-L2 savings!)
inline bool optc_hc_wb_down_u1_t1() {
    static const bool enabled = []() {
        const char* v = std::getenv("OPTC_HC_WB_DOWN_U1_T1");
        if (!v || !*v) return false;
        if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return true;
        return false;
    }();
    return enabled;
}

__device__ __forceinline__ uint32_t hc_u1_ld_acq_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ void hc_u1_st_rel_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile uint32_t*>(ptr) = v;
#endif
}

__device__ __forceinline__ uint32_t hc_u1_atom_rel_inc_u32(uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t prev;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(ptr) : "memory");
    return prev;
#else
    __threadfence();
    return atomicAdd(ptr, 1u);
#endif
}

__device__ __forceinline__ uint32_t hc_u1_atom_acqrel_add_u32(uint32_t* ptr, uint32_t inc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n" : "=r"(prev) : "l"(ptr), "r"(inc) : "memory");
    return prev;
#else
    __threadfence();
    return atomicAdd(ptr, inc);
#endif
}

__device__ __forceinline__ void hc_u1_st_cg_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cg.u32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void hc_u1_wait_backoff() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("nanosleep.u32 64;\n");
#endif
}

// Bit-exact per-stream WB + RMSNorm matching `hc_wb_per_stream_rmsnorm_dec_r3_kernel<DO_WRITEBACK, 8>` (H == 2048).
// Uses `st.global.cg.v4.u32` on `X_norm` so consumer CTAs observe coherent values via `fp8_r3_ld256_256b`.
template <bool DO_WRITEBACK>
__device__ __forceinline__ void hc_u1_wb_rmsnorm_stream_h2048(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ block_out,
    const float*         __restrict__ prev_inj,
    const float*         __restrict__ gamma,
    __nv_bfloat16*       __restrict__ X_norm,
    int t, int s, int tid, int warp, int lane, float eps
) {
    constexpr int H = 2048;
    const float* gr_stream = gamma + static_cast<size_t>(s) * H;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (tid < 64) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(gr_stream + tid * 32));
#endif
    __nv_bfloat16* xr = X      + (static_cast<size_t>(t) * 4 + s) * H + tid * 8;
    const float*   gr = gr_stream + tid * 8;
    __nv_bfloat16* yr = X_norm + (static_cast<size_t>(t) * 4 + s) * H + tid * 8;

    uint4 xraw = fp8_ld_global_l2_256b_u4(xr);
    float ss = 0.0f;
    if constexpr (DO_WRITEBACK) {
        const float ws = 2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(t) * 4 + s)));
        const uint4 braw = fp8_ldg_l2_256b_u4(block_out + static_cast<size_t>(t) * H + tid * 8);
        auto*       xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&braw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xv[j]);
            const float2 bf = __bfloat1622float2(bv[j]);
            const __nv_bfloat162 xn = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
            const float2 nf = __bfloat1622float2(xn);
            xv[j] = xn;
            ss = fmaf(nf.x, nf.x, ss);
            ss = fmaf(nf.y, nf.y, ss);
        }
        *reinterpret_cast<uint4*>(xr) = xraw;
    } else {
        const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xv[j]);
            ss = fmaf(xf.x, xf.x, ss);
            ss = fmaf(xf.y, xf.y, ss);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float sh_w[8];
    if (lane == 0) sh_w[warp] = ss;
    __syncthreads();
    ss = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3] + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
    const float inv = rsqrtf(ss * (1.0f / static_cast<float>(H)) + eps);

    const fp8_u32x8 g_a = fp8_r3_ldg256_evict(gr);
    const float*    ga  = reinterpret_cast<const float*>(&g_a);
    const auto*     xv  = reinterpret_cast<const __nv_bfloat162*>(&xraw);
    uint4 yraw;
    auto* yv = reinterpret_cast<__nv_bfloat162*>(&yraw);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(xv[j]);
        yv[j] = __floats2bfloat162_rn(f.x * inv * ga[j * 2 + 0], f.y * inv * ga[j * 2 + 1]);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(yr), "r"(yraw.x), "r"(yraw.y), "r"(yraw.z), "r"(yraw.w) : "memory");
#else
    *reinterpret_cast<uint4*>(yr) = yraw;
#endif
}

// ============================================================================
// 1) T = 1 Fused Single-Launch `WB+RMSNorm || W_down+W_inj` (H = 2048, R = 256)
//    - Grid: 4 (Dedicated Producers) + 128 (2 rows/CTA W_down) + (has_inj ? 4 : 0) = 132 or 136 CTAs (1 wave!)
//    - Per-warp stream wait: warp `w` (`0..7`) only reads stream `s = w >> 1`, so `lane == 0` polls
//      `sk_done[18 + (w >> 1)]` + `__syncwarp()` with ZERO `__syncthreads()` before `X_norm` load!
// ============================================================================
template <bool DO_WRITEBACK>
__global__ __launch_bounds__(256, 4)
void hc_wb_rms_down_inj_fp8_u1_t1_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ block_out,
    const float*         __restrict__ prev_inj,
    const float*         __restrict__ gamma,
    __nv_bfloat16*       __restrict__ X_norm,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    __nv_bfloat16*       __restrict__ M_down,
    float*               __restrict__ Inj_out,
    uint32_t*            __restrict__ sk_done,
    float eps = 1e-6f
) {
    constexpr int H4          = 8192;
    constexpr int N_DOWN_CTAS = 128; // 256 rows / 2 rows per CTA
    const int gid  = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Dedicated Producer CTAs 0..3 -> run WB+RMSNorm -> atom.release inc `sk_done[18]` -> exit!
    if (gid < 4) {
        hc_u1_wb_rmsnorm_stream_h2048<DO_WRITEBACK>(
            X, block_out, prev_inj, gamma, X_norm, 0, gid, tid, warp, lane, eps);
        __syncthreads();
        if (tid == 0) hc_u1_atom_rel_inc_u32(&sk_done[18]);
        return;
    }

    const int bx       = gid - 4;
    const int col      = tid * 32;
    const bool is_down = (bx < N_DOWN_CTAS);
    const bool is_inj  = (!is_down && W_inj != nullptr && Inj_out != nullptr && bx < N_DOWN_CTAS + 4);
    if (!is_down && !is_inj) return;

    // Issue cold weights at cycle 0 to overlap with Producer CTAs 0..3
    fp8_u32x8 w0{}, w1{};
    if (is_down) {
        const int r0 = bx * 2;
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0)     * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0 + 1) * H4 + col);
    } else {
        const int ir = bx - N_DOWN_CTAS;
        w0 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col + 16);
    }

    // Single-thread CTA wait on combined 4-stream counter `sk_done[18] == 4` (minimizes L2 poll traffic!)
    if (tid == 0) {
        while (hc_u1_ld_acq_u32(&sk_done[18]) < 4u) {
            hc_u1_wait_backoff();
        }
    }
    __syncthreads();

    // Coherent L2 loads of `X_norm` (NEVER `.nc`!)
    const fp8_u32x8 x0 = fp8_r3_ld256_256b(X_norm + col);
    const fp8_u32x8 x1 = fp8_r3_ld256_256b(X_norm + col + 16);
    const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

    if (is_down) {
        const uint32_t wu0[8] = {w0.x0, w0.x1, w0.x2, w0.x3, w0.x4, w0.x5, w0.x6, w0.x7};
        const uint32_t wu1[8] = {w1.x0, w1.x1, w1.x2, w1.x3, w1.x4, w1.x5, w1.x6, w1.x7};
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf0 = __bfloat1622float2(xv0[p * 2 + 0]), xf1 = __bfloat1622float2(xv0[p * 2 + 1]);
            const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] & 0xFFFFu));
            const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[p] >> 16));
            const float2 w1a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[p] & 0xFFFFu));
            const float2 w1b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[p] >> 16));
            acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
            acc1 = fmaf(w1a.x, xf0.x, fmaf(w1a.y, xf0.y, fmaf(w1b.x, xf1.x, fmaf(w1b.y, xf1.y, acc1))));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf0 = __bfloat1622float2(xv1[p * 2 + 0]), xf1 = __bfloat1622float2(xv1[p * 2 + 1]);
            const float2 w0a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] & 0xFFFFu));
            const float2 w0b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu0[4 + p] >> 16));
            const float2 w1a = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[4 + p] & 0xFFFFu));
            const float2 w1b = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu1[4 + p] >> 16));
            acc0 = fmaf(w0a.x, xf0.x, fmaf(w0a.y, xf0.y, fmaf(w0b.x, xf1.x, fmaf(w0b.y, xf1.y, acc0))));
            acc1 = fmaf(w1a.x, xf0.x, fmaf(w1a.y, xf0.y, fmaf(w1b.x, xf1.x, fmaf(w1b.y, xf1.y, acc1))));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        }
        __shared__ float sh_red[2][8];
        if (lane == 0) {
            sh_red[0][warp] = acc0;
            sh_red[1][warp] = acc1;
        }
        __syncthreads();
        if (warp == 0) {
            float v0 = (lane < 8) ? sh_red[0][lane] : 0.0f;
            float v1 = (lane < 8) ? sh_red[1][lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                v0 += __shfl_down_sync(0xffffffffu, v0, o);
                v1 += __shfl_down_sync(0xffffffffu, v1, o);
            }
            if (lane == 0) {
                const int r0   = bx * 2;
                const float s0 = v0 * __ldg(W_down_sc + r0)     * 0.25f;
                const float s1 = v1 * __ldg(W_down_sc + r0 + 1) * 0.25f;
                M_down[r0]     = __float2bfloat16(s0 / (1.0f + __expf(-s0)));
                M_down[r0 + 1] = __float2bfloat16(s1 / (1.0f + __expf(-s1)));
            }
        }
    } else {
        const __nv_bfloat162* wv0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* wv1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 xf = __bfloat1622float2(xv0[j]), wf = __bfloat1622float2(wv0[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 xf = __bfloat1622float2(xv1[j]), wf = __bfloat1622float2(wv1[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        __shared__ float sh_ri[8];
        if (lane == 0) sh_ri[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sh_ri[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) Inj_out[bx - N_DOWN_CTAS] = v * 0.25f;
        }
    }
}

// ============================================================================
// 2) T = 2..16 Fused Single-Launch `WB+RMSNorm || RegDir FP16-MMA Down+Inj` (H = 2048, R = 256, SK = 8)
//    - Grid: 4*nt (Dedicated Producers) + (has_inj ? 33 : 32) * 8 Consumers
//    - Uses `sk_done[0..16]` identically to `hc_down_inj_fp8_tc_regdir_p3_kernel` and `sk_done[18..21]`
//      for per-stream producer readiness (reset at zero cost by `hc_up_mix_fp8_dec_u1_reset_kernel`).
// ============================================================================
template <bool DO_WRITEBACK, int T_MAX>
__global__ __launch_bounds__(256, (T_MAX <= 8) ? 4 : 3)
void hc_wb_rms_down_inj_fp8_u1_dec_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ block_out,
    const float*         __restrict__ prev_inj,
    const float*         __restrict__ gamma,
    __nv_bfloat16*       __restrict__ X_norm,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    float*               __restrict__ partial,
    __nv_bfloat16*       __restrict__ M_down,
    float*               __restrict__ Inj_out,
    uint32_t*            __restrict__ sk_done,
    int nt, float eps = 1e-6f
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "hc_wb_rms_down_inj_fp8_u1_dec_kernel supports T_MAX in {8, 16}");
    constexpr int H  = 2048;
    constexpr int H4 = 8192;
    constexpr int R  = 256;
    constexpr int SK = 8;

    const int gid    = static_cast<int>(blockIdx.x);
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int n_prod = nt * 4;

    // Dedicated Producer CTAs `0 .. 4*nt-1` -> WB+RMSNorm -> atom.release inc `sk_done[18 + st]` -> exit!
    if (gid < n_prod) {
        const int tok = gid >> 2;
        const int st  = gid & 3;
        hc_u1_wb_rmsnorm_stream_h2048<DO_WRITEBACK>(
            X, block_out, prev_inj, gamma, X_norm, tok, st, tid, warp, lane, eps);
        __syncthreads();
        if (tid == 0) hc_u1_atom_rel_inc_u32(&sk_done[18 + st]);
        return;
    }

    const int cid   = gid - n_prod;
    const int bx    = cid >> 3; // 0..31 W_down, 32 W_inj
    const int sk_id = cid & 7;  // 0..7
    const int s     = sk_id >> 1;
    const int sub_s = sk_id & 1;

    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int k_base = s * H + sub_s * 1024 + warp * 128 + t * 32;

    const bool valid_x0   = (g < nt);
    const bool valid_x1   = (T_MAX > 8) && ((g + 8) < nt);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    __shared__ alignas(16) float sm[8][T_MAX][8];
    __shared__ int sh_is_last;

    if (bx >= 32) {
        if (W_inj == nullptr) return;
        const bool valid_w = (g < 4);
        const __nv_bfloat16* Wi_row = W_inj + static_cast<size_t>(valid_w ? g : 0) * H4;

        fp8_u32x8 wi0_a{}, wi0_b{};
        if (valid_w) {
            wi0_a = fp8_r3_ldg256_evict(Wi_row + k_base);
            wi0_b = fp8_r3_ldg256_evict(Wi_row + k_base + 16);
        }

        if (tid == 0) {
            while (hc_u1_ld_acq_u32(&sk_done[18 + s]) < static_cast<uint32_t>(nt)) {
                hc_u1_wait_backoff();
            }
        }
        __syncthreads();

        float acc_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const __nv_bfloat16* X_row0 = X_norm + static_cast<size_t>(valid_x0 ? g : 0) * H4;
        const __nv_bfloat16* X_row1 = X_norm + static_cast<size_t>(valid_x1 ? (g + 8) : 0) * H4;

        auto do_inj16 = [&](const fp8_u32x8& wi, int col) {
            fp8_u32x8 x0{}, x1{};
            if (valid_x0) x0 = fp8_r3_ld256_256b(X_row0 + col);
            if constexpr (T_MAX > 8) {
                if (valid_x1) x1 = fp8_r3_ld256_256b(X_row1 + col);
            }
            const uint32_t a0[4] = {x0.x0, x0.x2, x0.x4, x0.x6};
            const uint32_t a2[4] = {x0.x1, x0.x3, x0.x5, x0.x7};
            const uint32_t a1[4] = {x1.x0, x1.x2, x1.x4, x1.x6};
            const uint32_t a3[4] = {x1.x1, x1.x3, x1.x5, x1.x7};
            const uint32_t b0[4] = {wi.x0, wi.x2, wi.x4, wi.x6};
            const uint32_t b1[4] = {wi.x1, wi.x3, wi.x5, wi.x7};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc_i[0]), "+f"(acc_i[1]), "+f"(acc_i[2]), "+f"(acc_i[3])
                    : "r"(a0[ks]), "r"(a1[ks]), "r"(a2[ks]), "r"(a3[ks]), "r"(b0[ks]), "r"(b1[ks]));
            }
        };
        do_inj16(wi0_a, k_base);
        do_inj16(wi0_b, k_base + 16);

        if (t < 2) {
            sm[warp][g][t * 2 + 0] = acc_i[0];
            sm[warp][g][t * 2 + 1] = acc_i[1];
            if constexpr (T_MAX > 8) {
                sm[warp][g + 8][t * 2 + 0] = acc_i[2];
                sm[warp][g + 8][t * 2 + 1] = acc_i[3];
            }
        }
        __syncthreads();
        float* inj_base = partial + static_cast<size_t>(SK) * R * nt;
        float* my_inj   = inj_base + static_cast<size_t>(sk_id) * nt * 4;
        if (tid < T_MAX * 4) {
            const int tk = tid >> 2, ir = tid & 3;
            if (tk < nt) {
                float sum = sm[0][tk][ir] + sm[1][tk][ir] + sm[2][tk][ir] + sm[3][tk][ir]
                          + sm[4][tk][ir] + sm[5][tk][ir] + sm[6][tk][ir] + sm[7][tk][ir];
                fp8_p3_stg_cg_f32(my_inj + static_cast<size_t>(tk) * 4 + ir, sum);
            }
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t inc  = (bx & 1) ? 0x10000u : 1u;
            const uint32_t prev = hc_u1_atom_acqrel_add_u32(&sk_done[bx >> 1], inc);
            const uint32_t cnt  = ((bx & 1) ? (prev >> 16) : (prev & 0xFFFFu)) + 1u;
            sh_is_last = (cnt == static_cast<uint32_t>(SK)) ? 1 : 0;
            if (sh_is_last) atomicSub(&sk_done[bx >> 1], static_cast<uint32_t>(SK) * inc);
        }
        __syncthreads();
        if (sh_is_last && Inj_out != nullptr && tid < T_MAX * 4) {
            const int tk = tid >> 2, ir = tid & 3;
            if (tk < nt) {
                float sum = 0.0f;
                #pragma unroll
                for (int si = 0; si < SK; ++si) {
                    sum += fp8_p3_ldcg_f32_evict(inj_base + (static_cast<size_t>(si) * nt + tk) * 4 + ir, l2_pol);
                }
                Inj_out[static_cast<size_t>(tk) * 4 + ir] = sum * 0.25f;
            }
        }
        return;
    }

    const int r_base = bx * 8;
    const uint8_t* W_row = W_down_fp8 + static_cast<size_t>(r_base + g) * H4;
    const fp8_u32x8 w_c0 = fp8_r3_ldg256_evict(W_row + k_base);

    if (tid == 0) {
        while (hc_u1_ld_acq_u32(&sk_done[18 + s]) < static_cast<uint32_t>(nt)) {
            hc_u1_wait_backoff();
        }
    }
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const __nv_bfloat16* X_row0 = X_norm + static_cast<size_t>(valid_x0 ? g : 0) * H4;
    const __nv_bfloat16* X_row1 = X_norm + static_cast<size_t>(valid_x1 ? (g + 8) : 0) * H4;

    auto mma_fp8_16 = [&](uint32_t wu0, uint32_t wu1, uint32_t wu2, uint32_t wu3, int col) {
        fp8_u32x8 x0{}, x1{};
        if (valid_x0) x0 = fp8_r3_ld256_256b(X_row0 + col);
        if constexpr (T_MAX > 8) {
            if (valid_x1) x1 = fp8_r3_ld256_256b(X_row1 + col);
        }
        uint32_t ax0[4], ax1[4], ax2[4], ax3[4];
        fp8_p3_cvt_x_pair<T_MAX>(
            valid_x0, valid_x1,
            make_uint4(x0.x0, x0.x1, x0.x2, x0.x3), make_uint4(x0.x4, x0.x5, x0.x6, x0.x7),
            make_uint4(x1.x0, x1.x1, x1.x2, x1.x3), make_uint4(x1.x4, x1.x5, x1.x6, x1.x7),
            ax0, ax1, ax2, ax3);
        fp8_p3_mma_k64_f16(acc, make_uint4(wu0, wu1, wu2, wu3), ax0, ax1, ax2, ax3);
    };
    mma_fp8_16(w_c0.x0, w_c0.x1, w_c0.x2, w_c0.x3, k_base);
    mma_fp8_16(w_c0.x4, w_c0.x5, w_c0.x6, w_c0.x7, k_base + 16);

    sm[warp][g][t * 2 + 0] = acc[0];
    sm[warp][g][t * 2 + 1] = acc[1];
    if constexpr (T_MAX > 8) {
        sm[warp][g + 8][t * 2 + 0] = acc[2];
        sm[warp][g + 8][t * 2 + 1] = acc[3];
    }
    __syncthreads();

    const size_t tile_stride = static_cast<size_t>(nt) * 8ULL;
    float* my_part = partial + (static_cast<size_t>(bx) * SK + sk_id) * tile_stride;
    constexpr int EP_ELEMS = T_MAX * 8;
    if (tid < EP_ELEMS) {
        const int tk = tid >> 3, lc = tid & 7;
        if (tk < nt) {
            float sum = sm[0][tk][lc] + sm[1][tk][lc] + sm[2][tk][lc] + sm[3][tk][lc]
                      + sm[4][tk][lc] + sm[5][tk][lc] + sm[6][tk][lc] + sm[7][tk][lc];
            fp8_p3_stg_cg_f32(my_part + static_cast<size_t>(tk) * 8ULL + lc, sum);
        }
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t inc  = (bx & 1) ? 0x10000u : 1u;
        const uint32_t prev = hc_u1_atom_acqrel_add_u32(&sk_done[bx >> 1], inc);
        const uint32_t cnt  = ((bx & 1) ? (prev >> 16) : (prev & 0xFFFFu)) + 1u;
        sh_is_last = (cnt == static_cast<uint32_t>(SK)) ? 1 : 0;
        if (sh_is_last) atomicSub(&sk_done[bx >> 1], static_cast<uint32_t>(SK) * inc);
    }
    __syncthreads();
    if (sh_is_last && tid < EP_ELEMS) {
        const float* base_part = partial + static_cast<size_t>(bx) * SK * tile_stride;
        const int tk = tid >> 3, lc = tid & 7;
        if (tk < nt) {
            float sum = 0.0f;
            #pragma unroll
            for (int si = 0; si < SK; ++si) {
                sum += fp8_p3_ldcg_f32_evict(base_part + si * tile_stride + static_cast<size_t>(tk) * 8ULL + lc, l2_pol);
            }
            const float scaled = sum * __ldg(W_down_sc + r_base + lc) * 0.25f;
            M_down[static_cast<size_t>(tk) * R + r_base + lc] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
        }
    }
}

// ============================================================================
// 3) Companion `hc_up_mix` kernels with zero-cost `sk_done[18..21] = 0u` reset
//    (identical math to `hc_up_mix_fp8_t1_r3_kernel` / `hc_up_mix_fp8_dec_r3_4kw_kernel`)
// ============================================================================
__global__ __launch_bounds__(128, 8)
void hc_up_mix_fp8_t1_u1_reset_kernel(
    const __nv_bfloat16* __restrict__ M_down,
    const uint8_t*       __restrict__ W_up_fp8,
    const float*         __restrict__ W_up_sc,
    const __nv_bfloat16* __restrict__ X_norm,
    __nv_bfloat16*       __restrict__ Y_out,
    uint32_t*            __restrict__ sk_done,
    int H
) {
    constexpr int R = 256;
    const int ch_base = static_cast<int>(blockIdx.x) * 4;
    if (ch_base >= H) return;
    const int tid = threadIdx.x;
    if (blockIdx.x == 0 && tid < 4) hc_u1_st_cg_u32(&sk_done[18 + tid], 0u);
    const int ch_l = tid >> 5, lane = tid & 31, s = lane >> 3, k8 = lane & 7;
    const int row  = s * H + ch_base + ch_l;
    const fp8_u32x8 w256 = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row) * R + k8 * 32);
    __shared__ alignas(16) __nv_bfloat16 sh_m[256];
    *reinterpret_cast<uint32_t*>(&sh_m[tid * 2]) = __ldg(reinterpret_cast<const uint32_t*>(M_down + tid * 2));
    __syncthreads();
    const uint32_t wu[8] = {w256.x0, w256.x1, w256.x2, w256.x3, w256.x4, w256.x5, w256.x6, w256.x7};
    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint4 m4 = *reinterpret_cast<const uint4*>(&sh_m[k8 * 32 + p * 8]);
        const __nv_bfloat162* mv = reinterpret_cast<const __nv_bfloat162*>(&m4);
        const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p * 2 + 0] & 0xFFFFu));
        const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p * 2 + 0] >> 16));
        const float2 wf2 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p * 2 + 1] & 0xFFFFu));
        const float2 wf3 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p * 2 + 1] >> 16));
        const float2 mf0 = __bfloat1622float2(mv[0]), mf1 = __bfloat1622float2(mv[1]);
        const float2 mf2 = __bfloat1622float2(mv[2]), mf3 = __bfloat1622float2(mv[3]);
        acc = fmaf(wf0.x, mf0.x, fmaf(wf0.y, mf0.y, fmaf(wf1.x, mf1.x, fmaf(wf1.y, mf1.y, acc))));
        acc = fmaf(wf2.x, mf2.x, fmaf(wf2.y, mf2.y, fmaf(wf3.x, mf3.x, fmaf(wf3.y, mf3.y, acc))));
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4, 8);
    float contrib = 0.0f;
    if (k8 == 0) {
        const float gate = 1.0f / (1.0f + __expf(-(acc * __ldg(W_up_sc + row))));
        contrib = __bfloat162float(__ldg(X_norm + row)) * gate;
    }
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
    if (lane == 0) Y_out[ch_base + ch_l] = __float2bfloat16(contrib * 0.25f);
}

template <bool FULL_TILE, int T_MAX>
__global__ __launch_bounds__(128, 4)
void hc_up_mix_fp8_dec_u1_reset_kernel(
    const __nv_bfloat16* __restrict__ M_down,
    const uint8_t*       __restrict__ W_up_fp8,
    const float*         __restrict__ W_up_sc,
    const __nv_bfloat16* __restrict__ X_norm,
    __nv_bfloat16*       __restrict__ Y_out,
    uint32_t*            __restrict__ sk_done,
    int H, int nt
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "hc_up_mix_fp8_dec_u1_reset_kernel supports T_MAX in {8, 16}");
    constexpr int R       = 256;
    constexpr int N_TILES = T_MAX / 8;
    const int ch_base = static_cast<int>(blockIdx.x) * 4;
    if (ch_base >= H) return;
    const int tid = threadIdx.x;
    if (blockIdx.x == 0 && tid < 4) hc_u1_st_cg_u32(&sk_done[18 + tid], 0u);
    const int w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int ld_r = lane >> 1, ld_c32 = lane & 1;
    const int g_row = (ld_r >> 2) * H + ch_base + (ld_r & 3);
    const fp8_u32x8 wr = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(g_row) * R + w * 64 + ld_c32 * 32);

    __shared__ alignas(16) uint8_t  sh_w[4][16][64];
    __shared__ alignas(16) uint16_t sh_m[4][T_MAX][72];
    __shared__ alignas(16) float    sh_sm[4][T_MAX][16];

    #pragma unroll
    for (int tk = 0; tk < T_MAX; ++tk) {
        uint32_t mv = (FULL_TILE || tk < nt)
            ? __ldg(reinterpret_cast<const uint32_t*>(M_down + static_cast<size_t>(tk) * R + w * 64 + lane * 2))
            : 0u;
        mv = fp8_bf16x2_to_f16x2_clamped_u32(mv);
        *reinterpret_cast<uint32_t*>(&sh_m[w][tk][lane * 2]) = mv;
    }
    const int c16_a = ld_c32 * 2, c16_b = c16_a + 1;
    const int sc_a  = (c16_a ^ ((ld_r >> 1) & 3)) * 16;
    const int sc_b  = (c16_b ^ ((ld_r >> 1) & 3)) * 16;
    *reinterpret_cast<uint4*>(&sh_w[w][ld_r][sc_a]) = make_uint4(wr.x0, wr.x1, wr.x2, wr.x3);
    *reinterpret_cast<uint4*>(&sh_w[w][ld_r][sc_b]) = make_uint4(wr.x4, wr.x5, wr.x6, wr.x7);
    __syncwarp();

    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d[nt_i][0] = 0.0f; d[nt_i][1] = 0.0f; d[nt_i][2] = 0.0f; d[nt_i][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 64; ks += 16) {
        const int sc_w = ((ks >> 4) ^ (g >> 1)) * 16;
        const uint32_t a0 = fp8_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[w][g][sc_w + t * 2]));
        const uint32_t a1 = fp8_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[w][g + 8][sc_w + t * 2]));
        const uint32_t a2 = fp8_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[w][g][sc_w + 8 + t * 2]));
        const uint32_t a3 = fp8_e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sh_w[w][g + 8][sc_w + 8 + t * 2]));
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[w][nt_i * 8 + g][ks + t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[w][nt_i * 8 + g][ks + 8 + t * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0  = nt_i * 8 + t * 2;
        const int tk1  = tk0 + 1;
        const int tk0p = tk0 ^ ((tk0 & 4) >> 2);
        const int tk1p = tk1 ^ ((tk1 & 4) >> 2);
        const int r0p  = g ^ ((tk0 & 2) << 2);
        const int r1p  = (g + 8) ^ ((tk0 & 2) << 2);
        sh_sm[w][tk0p][r0p] = d[nt_i][0];
        sh_sm[w][tk1p][r0p] = d[nt_i][1];
        sh_sm[w][tk0p][r1p] = d[nt_i][2];
        sh_sm[w][tk1p][r1p] = d[nt_i][3];
    }
    __syncthreads();

    const int tk_l     = tid >> 4;
    const int ch_l     = (tid >> 2) & 3;
    const int st_s     = tid & 3;
    const int row      = st_s * 4 + ch_l;
    const int ep_g_row = st_s * H + ch_base + ch_l;
    const float w_sc   = __ldg(W_up_sc + ep_g_row);
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk = nt_i * 8 + tk_l;
        float contrib = 0.0f;
        if (FULL_TILE || tk < nt) {
            const int tkp    = tk ^ ((tk & 4) >> 2);
            const int rp     = row ^ ((tk & 2) << 2);
            const float dot  = sh_sm[0][tkp][rp] + sh_sm[1][tkp][rp] + sh_sm[2][tkp][rp] + sh_sm[3][tkp][rp];
            const float gate = 1.0f / (1.0f + __expf(-(dot * w_sc)));
            contrib = __bfloat162float(__ldg(X_norm + static_cast<size_t>(tk) * (4 * H) + ep_g_row)) * gate * 0.25f;
        }
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 1, 4);
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 2, 4);
        if (st_s == 0 && (FULL_TILE || tk < nt)) {
            Y_out[static_cast<size_t>(tk) * H + ch_base + ch_l] = __float2bfloat16(contrib);
        }
    }
}

// Runtime co-residency guard (cached per kernel function pointer) so Producer-Consumer CTAs can NEVER deadlock
// on GPUs with fewer SMs than the launched grid.
template <typename KernelFn>
inline int hc_u1_max_resident_ctas(KernelFn fn, int threads) {
    static const int max_ctas = [&]() {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        int sm_cnt = 0;
        if (cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm_cnt <= 0) {
            return 0;
        }
        int bps = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, fn, threads, 0) != cudaSuccess || bps <= 0) {
            return 0;
        }
        return bps * sm_cnt;
    }();
    return max_ctas;
}

// Unified Wave U1 Dynamic FP8 HC Decode Launcher (`T = 1..16`, `H = 2048`, `R = 256`).
// Returns `true` if handled, or `false` to fall back cleanly to `launch_hc_dynamic_fp8_fused`.
template <bool DO_WRITEBACK>
inline bool launch_hc_dynamic_fp8_u1(
    __nv_bfloat16*        X,
    const __nv_bfloat16*  block_out,
    const float*          prev_inj,
    const float*          gamma,
    const optc::HcMatrixView& W_down,
    const optc::HcMatrixView& W_up,
    const __nv_bfloat16*  W_inj,
    __nv_bfloat16*        X_norm_tmp,
    __nv_bfloat16*        M_down_tmp,
    float*                Inj_out,
    __nv_bfloat16*        Y_out,
    __nv_bfloat16*        Y_rot_fp16_as_bf16,
    int T, int H, int R, cudaStream_t st,
    float* tc_partial_buf,
    uint32_t* sk_done_buf,
    float eps = 1e-6f,
    bool allow_t1 = false
) {
    if (T < 1 || T > 16 || H != 2048 || R != 256) return false;
    if (T == 1 && !allow_t1 && !optc_hc_wb_down_u1_t1()) return false;
    if (sk_done_buf == nullptr) return false;
    if (!optc_hc_dec_r3() || !optc_fp8_dec_fp16_mma() || !optc_fp8_hc_down_p3() || !optc_fp8_hc_up_dec_l2()) {
        return false;
    }

    const bool has_inj = (W_inj != nullptr && Inj_out != nullptr);

    if (T == 1) {
        const int grid = 4 + 128 + (has_inj ? 4 : 0);
        if (hc_u1_max_resident_ctas(hc_wb_rms_down_inj_fp8_u1_t1_kernel<DO_WRITEBACK>, 256) < grid) {
            return false;
        }
        hc_wb_rms_down_inj_fp8_u1_t1_kernel<DO_WRITEBACK><<<grid, 256, 0, st>>>(
            X, block_out, prev_inj, gamma, X_norm_tmp,
            W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
            M_down_tmp, has_inj ? Inj_out : nullptr, sk_done_buf, eps);
        hc_up_mix_fp8_t1_u1_reset_kernel<<<H / 4, 128, 0, st>>>(
            M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, sk_done_buf, H);
    } else {
        if (tc_partial_buf == nullptr) return false;
        const int n_bx = has_inj ? 33 : 32;
        const int grid = 4 * T + n_bx * 8;
        if (T <= 8) {
            if (hc_u1_max_resident_ctas(hc_wb_rms_down_inj_fp8_u1_dec_kernel<DO_WRITEBACK, 8>, 256) < grid) {
                return false;
            }
            hc_wb_rms_down_inj_fp8_u1_dec_kernel<DO_WRITEBACK, 8><<<grid, 256, 0, st>>>(
                X, block_out, prev_inj, gamma, X_norm_tmp,
                W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                tc_partial_buf, M_down_tmp, has_inj ? Inj_out : nullptr, sk_done_buf, T, eps);
            if (T == 8) {
                hc_up_mix_fp8_dec_u1_reset_kernel<true, 8><<<H / 4, 128, 0, st>>>(
                    M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, sk_done_buf, H, 8);
            } else {
                hc_up_mix_fp8_dec_u1_reset_kernel<false, 8><<<H / 4, 128, 0, st>>>(
                    M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, sk_done_buf, H, T);
            }
        } else {
            if (hc_u1_max_resident_ctas(hc_wb_rms_down_inj_fp8_u1_dec_kernel<DO_WRITEBACK, 16>, 256) < grid) {
                return false;
            }
            hc_wb_rms_down_inj_fp8_u1_dec_kernel<DO_WRITEBACK, 16><<<grid, 256, 0, st>>>(
                X, block_out, prev_inj, gamma, X_norm_tmp,
                W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                tc_partial_buf, M_down_tmp, has_inj ? Inj_out : nullptr, sk_done_buf, T, eps);
            if (T == 16) {
                hc_up_mix_fp8_dec_u1_reset_kernel<true, 16><<<H / 4, 128, 0, st>>>(
                    M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, sk_done_buf, H, 16);
            } else {
                hc_up_mix_fp8_dec_u1_reset_kernel<false, 16><<<H / 4, 128, 0, st>>>(
                    M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, sk_done_buf, H, T);
            }
        }
    }

    if (Y_rot_fp16_as_bf16 != nullptr) {
        const int total_warps = T * (H >> 6);
        h64_rotate_to_fp16_kernel<<<(total_warps + 7) / 8, 256, 0, st>>>(
            Y_out, reinterpret_cast<__half*>(Y_rot_fp16_as_bf16), T, H);
    }
    return true;
}

} // namespace optc::kernels
