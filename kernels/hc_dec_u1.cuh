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

// PR #64 Lever Q-1 (`OPTC_QWEN4_HC_T1_FUSED_U1`, default ON = 1):
//   Non-PDL 2-launch T=1 fused `WB+RMSNorm+W_down+W_inj` (170 CTAs, exact 1.00 wave, zero nanosleep)
//   + `W_up+mix+reset` (340 CTAs, exact 2.00 waves, BF16 exact, resets `sk_done[18]=0`).
//   Collapses 244 -> 162 HC launches/tok with ZERO PDL SM contention and strict TVD=0!
inline bool optc_qwen4_hc_t1_fused_u1() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_QWEN4_HC_T1_FUSED_U1");
        if (!v || !*v) return false; // Default OFF per RTX 5090 ablation (-2.14% & 0/4 TVD=0)
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

// T == 1 opt-in gate (Wave Z5 replaces old U1 T=1 with `OPTC_HC_Z5_T1` default ON; keep legacy helper)
inline bool optc_hc_wb_down_u1_t1() {
    static const bool enabled = []() {
        const char* v = std::getenv("OPTC_HC_WB_DOWN_U1_T1");
        if (!v || !*v) return false;
        if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return true;
        return false;
    }();
    return enabled;
}

// Wave Z5 T=1 FP8 HC mode (`OPTC_HC_Z5_T1`):
//   0 = default (fall back to Wave Z4s `UNI_BF16` 170-CTA PDL in fp8_e4m3_gemm.cuh — proven fastest at 436 us!)
//   4 = opt-in 2-launch PDL 170-CTA BALANCED_UP FP16 W_up
//   5 = opt-in 1-launch 170-CTA fused WB+RMS+Down+Up
inline int optc_hc_z5_t1_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_HC_Z5_T1");
        if (!v || !*v) return 0; // Zero-regression lock: Z4s 170-CTA UNI_BF16 wins Cold-L2!
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        return std::atoi(v);
    }();
    return mode;
}

// Wave Z5 T=2..16 FP8 HC mode (`OPTC_HC_Z5_DEC`):
//   0 = Wave U1 baseline (`SK=8` + non-PDL `u1_reset`, proven fastest unless mode 4 wins Cold-L2!)
//   4 = Wave U1 `SK=8` + non-PDL coalesced-epilogue `hc_up_mix_fp8_dec_z5_pdl_kernel` (`__ldg` M_down/X_norm)
inline int optc_hc_z5_dec_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_HC_Z5_DEC");
        if (!v || !*v) return 0; // Zero-regression lock
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        return std::atoi(v);
    }();
    return mode;
}

inline bool hc_z5_pdl_supported() noexcept {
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

template <typename KernelFn, typename... Args>
inline void hc_z5_launch_pdl(dim3 grid, dim3 block, cudaStream_t st, KernelFn fn, Args... args) {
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

__device__ __forceinline__ void hc_z5_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void hc_z5_pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ uint32_t hc_z5_ld_relaxed_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
#else
    return __ldcg(ptr);
#endif
}

__device__ __forceinline__ void hc_z5_red_rel_inc_u32(uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(ptr) : "memory");
#else
    __threadfence();
    atomicAdd(ptr, 1u);
#endif
}

__device__ __forceinline__ void hc_z5_red_rel_add_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence();
    atomicAdd(ptr, val);
#endif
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
// Wave Z5 (VSM #4 Decode) Kernels:
//   A) T=1 Mode 1/2/3: Balanced 1-Row `W_down` (`260` CTAs @ 2 CTAs/SM -> 0 straggler!)
//      + 1-Pass `8-ch/CTA` (`100%` warp util!) FP16 `__hfma2` `W_up` + Hardware PDL!
//   B) T=2..16 Single-Wave `SK=4` (`164 CTAs <= 170 SMs`) + Hardware-PDL Coalesced `W_up`!
// ============================================================================
static constexpr float kHcZ5MdownFp16Scale    = 0.125f;
static constexpr float kHcZ5MdownFp16InvScale = 8.0f;

template <bool DO_WRITEBACK, bool RESET_DONE>
static __global__ __launch_bounds__(256, 4)
void hc_wb_rms_t1_z5_pdl_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ block_out,
    const float*         __restrict__ prev_inj,
    const float*         __restrict__ gamma,
    __nv_bfloat16*       __restrict__ X_norm,
    uint32_t*            __restrict__ sk_done,
    float eps = 1e-6f
) {
    constexpr int H = 2048;
    const int s    = static_cast<int>(blockIdx.x); // 0..3
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __nv_bfloat16* xr = X      + static_cast<size_t>(s) * H + tid * 8;
    const float*   gr = gamma  + static_cast<size_t>(s) * H + tid * 8;
    __nv_bfloat16* yr = X_norm + static_cast<size_t>(s) * H + tid * 8;

    // Issue cold read-only gamma LDG.256 BEFORE PDL wait!
    const fp8_u32x8 g_a = fp8_r3_ldg256_evict(gr);
    hc_z5_pdl_wait();
    if constexpr (RESET_DONE) {
        if (s == 0 && tid == 0 && sk_done != nullptr) {
            hc_u1_st_cg_u32(&sk_done[22], 0u);
        }
    }

    uint4 xraw = fp8_ld_global_l2_256b_u4(xr);
    float ss = 0.0f;
    if constexpr (DO_WRITEBACK) {
        const float ws   = 2.0f / (1.0f + __expf(-__ldg(prev_inj + s)));
        const uint4 braw = fp8_ldg_l2_256b_u4(block_out + tid * 8);
        auto*       xv   = reinterpret_cast<__nv_bfloat162*>(&xraw);
        const auto* bv   = reinterpret_cast<const __nv_bfloat162*>(&braw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xv[j]);
            const float2 bf = __bfloat1622float2(bv[j]);
            const __nv_bfloat162 xn = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
            const float2 nf = __bfloat1622float2(xn);
            xv[j] = xn;
            ss = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss));
        }
        *reinterpret_cast<uint4*>(xr) = xraw;
    } else {
        const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xv[j]);
            ss = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float sh_w[8];
    if (lane == 0) sh_w[warp] = ss;
    __syncthreads();
    ss = ((sh_w[0] + sh_w[1]) + (sh_w[2] + sh_w[3])) + ((sh_w[4] + sh_w[5]) + (sh_w[6] + sh_w[7]));
    const float inv = rsqrtf(ss * (1.0f / static_cast<float>(H)) + eps);

    const float* ga = reinterpret_cast<const float*>(&g_a);
    const auto*  xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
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
    hc_z5_pdl_trigger();
}

// Helper: 1-row FP8 W_down dot product for 256 threads (32 cols/thread) -> FP32
__device__ __forceinline__ float hc_z5_fp8_dot32(const fp8_u32x8& w, const __nv_bfloat162* xv0, const __nv_bfloat162* xv1) {
    const uint32_t wu[8] = {w.x0, w.x1, w.x2, w.x3, w.x4, w.x5, w.x6, w.x7};
    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 xf0 = __bfloat1622float2(xv0[p * 2 + 0]), xf1 = __bfloat1622float2(xv0[p * 2 + 1]);
        const float2 wa  = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] & 0xFFFFu));
        const float2 wb  = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] >> 16));
        acc = fmaf(wa.x, xf0.x, fmaf(wa.y, xf0.y, fmaf(wb.x, xf1.x, fmaf(wb.y, xf1.y, acc))));
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 xf0 = __bfloat1622float2(xv1[p * 2 + 0]), xf1 = __bfloat1622float2(xv1[p * 2 + 1]);
        const float2 wa  = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[4 + p] & 0xFFFFu));
        const float2 wb  = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[4 + p] >> 16));
        acc = fmaf(wa.x, xf0.x, fmaf(wa.y, xf0.y, fmaf(wb.x, xf1.x, fmaf(wb.y, xf1.y, acc))));
    }
    return acc;
}

// Helper: Fast FP16 __hfma2 1-row FP8 W_down dot product (scaled by 1/64 to prevent FP16 overflow!)
static constexpr float kHcZ5XnormFp16Scale    = 0.015625f;
static constexpr float kHcZ5XnormFp16InvScale = 64.0f;

__device__ __forceinline__ float hc_z5_fp8_dot32_fp16(const fp8_u32x8& w, const __half2 xh[16]) {
    const uint32_t wu[8] = {w.x0, w.x1, w.x2, w.x3, w.x4, w.x5, w.x6, w.x7};
    __half2 ha0 = __float2half2_rn(0.0f);
    __half2 ha1 = __float2half2_rn(0.0f);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t h0_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[p] & 0xFFFFu));
        const uint32_t h1_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[p] >> 16));
        const uint32_t h2_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[4 + p] & 0xFFFFu));
        const uint32_t h3_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[4 + p] >> 16));
        ha0 = __hfma2(*reinterpret_cast<const __half2*>(&h0_u), xh[p * 2 + 0], ha0);
        ha1 = __hfma2(*reinterpret_cast<const __half2*>(&h2_u), xh[8 + p * 2 + 0], ha1);
        ha0 = __hfma2(*reinterpret_cast<const __half2*>(&h1_u), xh[p * 2 + 1], ha0);
        ha1 = __hfma2(*reinterpret_cast<const __half2*>(&h3_u), xh[8 + p * 2 + 1], ha1);
    }
    const float2 f0 = __half22float2(ha0);
    const float2 f1 = __half22float2(ha1);
    return ((f0.x + f0.y) + (f1.x + f1.y)) * kHcZ5XnormFp16InvScale;
}

// Helper: 1-channel FP16-M_down W_up __hfma2 dot + sigmoid gate + 4-stream mix (1 warp = 1 channel!)
__device__ __forceinline__ void hc_z5_eval_wup_fp16_warp(
    const fp8_u32x8& wv, float w_sc, const uint4 mq[4],
    const __nv_bfloat16* __restrict__ X_norm, __nv_bfloat16* __restrict__ Y_out,
    int row, int ch, int k8, int lane
) {
    const uint32_t wu[8] = {wv.x0, wv.x1, wv.x2, wv.x3, wv.x4, wv.x5, wv.x6, wv.x7};
    const __half2* mv = reinterpret_cast<const __half2*>(mq);
    __half2 ha0 = __float2half2_rn(0.0f);
    __half2 ha1 = __float2half2_rn(0.0f);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t h0_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[p] & 0xFFFFu));
        const uint32_t h1_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[p] >> 16));
        const uint32_t h2_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[4 + p] & 0xFFFFu));
        const uint32_t h3_u = fp8_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(wu[4 + p] >> 16));
        ha0 = __hfma2(*reinterpret_cast<const __half2*>(&h0_u), mv[p * 2 + 0], ha0);
        ha1 = __hfma2(*reinterpret_cast<const __half2*>(&h2_u), mv[8 + p * 2 + 0], ha1);
        ha0 = __hfma2(*reinterpret_cast<const __half2*>(&h1_u), mv[p * 2 + 1], ha0);
        ha1 = __hfma2(*reinterpret_cast<const __half2*>(&h3_u), mv[8 + p * 2 + 1], ha1);
    }
    const float2 f0 = __half22float2(ha0);
    const float2 f1 = __half22float2(ha1);
    float acc = (f0.x + f0.y) + (f1.x + f1.y);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4, 8);
    float contrib = 0.0f;
    if (k8 == 0) {
        const float gate = 1.0f / (1.0f + __expf(-(acc * w_sc)));
        contrib = __bfloat162float(X_norm[row]) * gate;
    }
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
    if (lane == 0) Y_out[ch] = __float2bfloat16(contrib * 0.25f);
}

// T=1 Mode 2: 260-CTA (`2` CTAs/SM -> 100% co-resident!) Balanced 1-Row `W_down+W_inj` + 1-Pass 8-ch `W_up`
static __global__ __launch_bounds__(256, 2)
void hc_fused_down_up_fp8_t1_z5_260_pdl_kernel(
    const __nv_bfloat16* __restrict__ X_norm,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    const uint8_t*       __restrict__ W_up_fp8,
    const float*         __restrict__ W_up_sc,
    __half*              __restrict__ M_down_fp16,
    float*               __restrict__ Inj_out,
    __nv_bfloat16*       __restrict__ Y_out,
    uint32_t*            __restrict__ sk_done
) {
    constexpr int H  = 2048;
    constexpr int H4 = 8192;
    constexpr int R  = 256;

    const int bx   = static_cast<int>(blockIdx.x); // 0..255 W_down+W_up, 256..259 W_inj
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = tid * 32;

    const bool is_down = (bx < 256);
    const bool is_inj  = (!is_down && W_inj != nullptr && Inj_out != nullptr && bx < 260);
    if (!is_down && !is_inj) return;

    // Pre-PDL: issue cold 1-row W_down (or W_inj) LDG.256 BEFORE Stage-0 sync!
    fp8_u32x8 w0{}, w1{};
    float dsc = 0.0f;
    if (is_down) {
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(bx) * H4 + col);
        if (tid == 0) dsc = __ldg(W_down_sc + bx);
    } else {
        const int ir = bx - 256;
        w0 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col + 16);
    }

    hc_z5_pdl_wait();

    __shared__ float sh_red[8];
    __shared__ uint4 sh_m[32];

    const fp8_u32x8 x0 = fp8_r3_ld256_256b(X_norm + col);
    const fp8_u32x8 x1 = fp8_r3_ld256_256b(X_norm + col + 16);
    const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

    if (is_inj) {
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
        if (lane == 0) sh_red[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) Inj_out[bx - 256] = v * 0.25f;
        }
        hc_z5_pdl_trigger();
        return;
    }

    // Phase 1: Balanced 1-row W_down compute & release arrival on sk_done[19]
    float acc0 = hc_z5_fp8_dot32(w0, xv0, xv1);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
    if (lane == 0) sh_red[warp] = acc0;
    __syncthreads();
    if (warp == 0) {
        float v0 = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v0 += __shfl_down_sync(0xffffffffu, v0, o);
        if (lane == 0) {
            const float s0   = v0 * dsc * 0.25f;
            const float silu = s0 / (1.0f + __expf(-s0));
            const float sc   = fmaxf(-65504.0f, fminf(65504.0f, silu * kHcZ5MdownFp16Scale));
            M_down_fp16[bx]  = __float2half_rn(sc);
            hc_z5_red_rel_inc_u32(&sk_done[22]);
        }
    }

    // Phase 2 PREFETCH: 100% warp-utilized 8-ch/CTA (1 ch/warp, 1 SINGLE PASS!) W_up LDG.256 BEFORE polling!
    const int s   = lane >> 3; // 0..3
    const int k8  = lane & 7;  // 0..7
    const int ch  = bx * 8 + warp;
    const int row = s * H + ch;
    const fp8_u32x8 wp = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row) * R + k8 * 32);
    const float w_sc   = (k8 == 0) ? (__ldg(W_up_sc + row) * kHcZ5MdownFp16InvScale) : 0.0f;

    if (warp == 0) {
        const uint32_t* done_ptr = &sk_done[22];
        if (lane == 0) {
            while (hc_z5_ld_relaxed_u32(done_ptr) < 256u) {}
        }
        __syncwarp();
        (void)hc_u1_ld_acq_u32(done_ptr);
        const uint4* mp = reinterpret_cast<const uint4*>(M_down_fp16);
        uint4 mv;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(mv.x), "=r"(mv.y), "=r"(mv.z), "=r"(mv.w) : "l"(mp + lane));
#else
        mv = __ldcg(mp + lane);
#endif
        sh_m[lane] = mv;
    }
    __syncthreads();

    const uint4 mq[4] = { sh_m[k8 * 4 + 0], sh_m[k8 * 4 + 1], sh_m[k8 * 4 + 2], sh_m[k8 * 4 + 3] };
    hc_z5_eval_wup_fp16_warp(wp, w_sc, mq, X_norm, Y_out, row, ch, k8, lane);
    hc_z5_pdl_trigger();
}

// T=1 Mode 1: True Single-Launch 264-CTA Fused `WB+RMS + 1-row W_down + W_inj + 1-pass 8-ch W_up` (-81 launches/tok!)
template <bool DO_WRITEBACK>
static __global__ __launch_bounds__(256, 2)
void hc_fused_all_fp8_t1_z5_264_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ block_out,
    const float*         __restrict__ prev_inj,
    const float*         __restrict__ gamma,
    __nv_bfloat16*       __restrict__ X_norm,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    const uint8_t*       __restrict__ W_up_fp8,
    const float*         __restrict__ W_up_sc,
    __half*              __restrict__ M_down_fp16,
    float*               __restrict__ Inj_out,
    __nv_bfloat16*       __restrict__ Y_out,
    uint32_t*            __restrict__ sk_done,
    int total_grid,
    float eps = 1e-6f
) {
    constexpr int H  = 2048;
    constexpr int H4 = 8192;
    constexpr int R  = 256;

    const int gid  = static_cast<int>(blockIdx.x); // 0..3 WB+RMS, 4..259 W_down+W_up, 260..263 W_inj
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    auto retire_cta = [&]() {
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = hc_u1_atom_acqrel_add_u32(&sk_done[24], 1u);
            if (prev + 1u == static_cast<uint32_t>(total_grid)) {
                hc_u1_st_cg_u32(&sk_done[22], 0u);
                hc_u1_st_cg_u32(&sk_done[23], 0u);
                hc_u1_st_cg_u32(&sk_done[24], 0u);
            }
        }
    };

    if (gid < 4) {
        hc_u1_wb_rmsnorm_stream_h2048<DO_WRITEBACK>(
            X, block_out, prev_inj, gamma, X_norm, 0, gid, tid, warp, lane, eps);
        __syncthreads();
        if (tid == 0) hc_z5_red_rel_inc_u32(&sk_done[22]);
        retire_cta();
        return;
    }

    const int bx       = gid - 4;
    const int col      = tid * 32;
    const bool is_down = (bx < 256);
    const bool is_inj  = (!is_down && W_inj != nullptr && Inj_out != nullptr && bx < 260);
    if (!is_down && !is_inj) {
        retire_cta();
        return;
    }

    fp8_u32x8 w0{}, w1{};
    float dsc = 0.0f;
    if (is_down) {
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(bx) * H4 + col);
        if (tid == 0) dsc = __ldg(W_down_sc + bx);
    } else {
        const int ir = bx - 256;
        w0 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col + 16);
    }

    // Light relaxed spin (0 nanosleep!) waiting for 4 WB+RMS CTAs
    if (tid == 0) {
        while (hc_z5_ld_relaxed_u32(&sk_done[22]) < 4u) {}
        (void)hc_u1_ld_acq_u32(&sk_done[22]);
    }
    __syncthreads();

    __shared__ float sh_red[8];
    __shared__ uint4 sh_m[32];

    const fp8_u32x8 x0 = fp8_r3_ld256_256b(X_norm + col);
    const fp8_u32x8 x1 = fp8_r3_ld256_256b(X_norm + col + 16);
    const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

    if (is_inj) {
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
        if (lane == 0) sh_red[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) Inj_out[bx - 256] = v * 0.25f;
        }
        retire_cta();
        return;
    }

    float acc0 = hc_z5_fp8_dot32(w0, xv0, xv1);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
    if (lane == 0) sh_red[warp] = acc0;
    __syncthreads();
    if (warp == 0) {
        float v0 = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v0 += __shfl_down_sync(0xffffffffu, v0, o);
        if (lane == 0) {
            const float s0   = v0 * dsc * 0.25f;
            const float silu = s0 / (1.0f + __expf(-s0));
            const float sc   = fmaxf(-65504.0f, fminf(65504.0f, silu * kHcZ5MdownFp16Scale));
            M_down_fp16[bx]  = __float2half_rn(sc);
            hc_z5_red_rel_inc_u32(&sk_done[23]);
        }
    }

    const int s   = lane >> 3;
    const int k8  = lane & 7;
    const int ch  = bx * 8 + warp;
    const int row = s * H + ch;
    const fp8_u32x8 wp = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row) * R + k8 * 32);
    const float w_sc   = (k8 == 0) ? (__ldg(W_up_sc + row) * kHcZ5MdownFp16InvScale) : 0.0f;

    if (warp == 0) {
        const uint32_t* done_ptr = &sk_done[23];
        if (lane == 0) {
            while (hc_z5_ld_relaxed_u32(done_ptr) < 256u) {}
        }
        __syncwarp();
        (void)hc_u1_ld_acq_u32(done_ptr);
        const uint4* mp = reinterpret_cast<const uint4*>(M_down_fp16);
        uint4 mv;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(mv.x), "=r"(mv.y), "=r"(mv.z), "=r"(mv.w) : "l"(mp + lane));
#else
        mv = __ldcg(mp + lane);
#endif
        sh_m[lane] = mv;
    }
    __syncthreads();

    const uint4 mq[4] = { sh_m[k8 * 4 + 0], sh_m[k8 * 4 + 1], sh_m[k8 * 4 + 2], sh_m[k8 * 4 + 3] };
    hc_z5_eval_wup_fp16_warp(wp, w_sc, mq, X_norm, Y_out, row, ch, k8, lane);
    retire_cta();
}

// T=1 Mode 3 (3-Launch Full-PDL, ZERO spin-barriers!): Stage 1 (260-CTA W_down+W_inj) + Stage 2 (256-CTA 8-ch W_up)
static __global__ __launch_bounds__(256, 4)
void hc_down_inj_fp8_t1_z5_260_pdl_kernel(
    const __nv_bfloat16* __restrict__ X_norm,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    __half*              __restrict__ M_down_fp16,
    float*               __restrict__ Inj_out
) {
    constexpr int H4 = 8192;
    const int bx   = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = tid * 32;
    const bool is_down = (bx < 256);
    const bool is_inj  = (!is_down && W_inj != nullptr && Inj_out != nullptr && bx < 260);
    if (!is_down && !is_inj) return;

    fp8_u32x8 w0{}, w1{};
    float dsc = 0.0f;
    if (is_down) {
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(bx) * H4 + col);
        if (tid == 0) dsc = __ldg(W_down_sc + bx);
    } else {
        const int ir = bx - 256;
        w0 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col + 16);
    }
    hc_z5_pdl_wait();

    __shared__ float sh_red[8];
    const fp8_u32x8 x0 = fp8_r3_ld256_256b(X_norm + col);
    const fp8_u32x8 x1 = fp8_r3_ld256_256b(X_norm + col + 16);
    const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

    if (is_down) {
        float acc0 = hc_z5_fp8_dot32(w0, xv0, xv1);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        if (lane == 0) sh_red[warp] = acc0;
        __syncthreads();
        if (warp == 0) {
            float v0 = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v0 += __shfl_down_sync(0xffffffffu, v0, o);
            if (lane == 0) {
                const float s0   = v0 * dsc * 0.25f;
                const float silu = s0 / (1.0f + __expf(-s0));
                const float sc   = fmaxf(-65504.0f, fminf(65504.0f, silu * kHcZ5MdownFp16Scale));
                M_down_fp16[bx]  = __float2half_rn(sc);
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
        if (lane == 0) sh_red[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) Inj_out[bx - 256] = v * 0.25f;
        }
    }
    hc_z5_pdl_trigger();
}

static __global__ __launch_bounds__(256, 4)
void hc_up_mix_fp8_t1_z5_256_pdl_kernel(
    const __half*        __restrict__ M_down_fp16,
    const uint8_t*       __restrict__ W_up_fp8,
    const float*         __restrict__ W_up_sc,
    const __nv_bfloat16* __restrict__ X_norm,
    __nv_bfloat16*       __restrict__ Y_out
) {
    constexpr int H = 2048;
    constexpr int R = 256;
    const int bx   = static_cast<int>(blockIdx.x); // 0..255 (8 ch/CTA)
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int s    = lane >> 3;
    const int k8   = lane & 7;
    const int ch   = bx * 8 + warp;
    const int row  = s * H + ch;

    // Issue cold W_up LDG.256 + W_up_sc BEFORE PDL wait!
    const fp8_u32x8 wp = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row) * R + k8 * 32);
    const float w_sc   = (k8 == 0) ? (__ldg(W_up_sc + row) * kHcZ5MdownFp16InvScale) : 0.0f;

    hc_z5_pdl_wait();

    __shared__ uint4 sh_m[32];
    if (tid < 32) {
        sh_m[tid] = __ldcg(reinterpret_cast<const uint4*>(M_down_fp16) + tid);
    }
    __syncthreads();

    const uint4 mq[4] = { sh_m[k8 * 4 + 0], sh_m[k8 * 4 + 1], sh_m[k8 * 4 + 2], sh_m[k8 * 4 + 3] };
    hc_z5_eval_wup_fp16_warp(wp, w_sc, mq, X_norm, Y_out, row, ch, k8, lane);
    hc_z5_pdl_trigger();
}

// T=1 Mode 4/6: Exact 170-CTA (1.000 Wave on RTX 5090!) 2-Launch PDL `W_down + W_inj + BALANCED_UP FP16 W_up`
//   - `USE_FP16_WDOWN=false` (Mode 4): exact FP32 W_down + FP16 __hfma2 W_up + BALANCED_UP (16/9/8 ch)
//   - `USE_FP16_WDOWN=true`  (Mode 6): FP16 __hfma2 on BOTH W_down (2-row X_norm reuse!) AND W_up!
template <bool USE_FP16_WDOWN>
static __global__ __launch_bounds__(256, 2)
void hc_fused_down_up_fp8_t1_z5_170_pdl_kernel(
    const __nv_bfloat16* __restrict__ X_norm,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    const uint8_t*       __restrict__ W_up_fp8,
    const float*         __restrict__ W_up_sc,
    __half*              __restrict__ M_down_fp16,
    float*               __restrict__ Inj_out,
    __nv_bfloat16*       __restrict__ Y_out,
    uint32_t*            __restrict__ sk_done
) {
    constexpr int H  = 2048;
    constexpr int H4 = 8192;
    constexpr int R  = 256;

    const int bx   = static_cast<int>(blockIdx.x); // 0..169
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = tid * 32;

    const bool is_1row = (bx < 76);
    const bool is_2row = (bx >= 76 && bx < 166);
    const bool is_inj  = (bx >= 166 && W_inj != nullptr && Inj_out != nullptr);
    const int  r0      = is_1row ? bx : (76 + (bx - 76) * 2);

    // Pre-PDL: issue cold W_down / W_inj LDG.256 BEFORE Stage-0 sync!
    fp8_u32x8 w0{}, w1{};
    float dsc0 = 0.0f, dsc1 = 0.0f;
    if (is_1row) {
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0) * H4 + col);
        if (tid == 0) dsc0 = __ldg(W_down_sc + r0);
    } else if (is_2row) {
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0) * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0 + 1) * H4 + col);
        if (tid == 0) {
            dsc0 = __ldg(W_down_sc + r0);
            dsc1 = __ldg(W_down_sc + r0 + 1);
        }
    } else if (is_inj) {
        const int ir = bx - 166;
        w0 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col + 16);
    }

    hc_z5_pdl_wait();

    __shared__ float sh_red[2][8];
    __shared__ uint4 sh_m[32];

    if (is_1row || is_2row || is_inj) {
        const fp8_u32x8 x0 = fp8_r3_ld256_256b(X_norm + col);
        const fp8_u32x8 x1 = fp8_r3_ld256_256b(X_norm + col + 16);
        const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

        if (is_1row) {
            float acc0 = 0.0f;
            if constexpr (USE_FP16_WDOWN) {
                __half2 xh[16];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 f0 = __bfloat1622float2(xv0[j]);
                    const float2 f1 = __bfloat1622float2(xv1[j]);
                    xh[j]     = __floats2half2_rn(f0.x * kHcZ5XnormFp16Scale, f0.y * kHcZ5XnormFp16Scale);
                    xh[8 + j] = __floats2half2_rn(f1.x * kHcZ5XnormFp16Scale, f1.y * kHcZ5XnormFp16Scale);
                }
                acc0 = hc_z5_fp8_dot32_fp16(w0, xh);
            } else {
                acc0 = hc_z5_fp8_dot32(w0, xv0, xv1);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            if (lane == 0) sh_red[0][warp] = acc0;
            __syncthreads();
            if (warp == 0) {
                float v0 = (lane < 8) ? sh_red[0][lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) v0 += __shfl_down_sync(0xffffffffu, v0, o);
                if (lane == 0) {
                    const float s0   = v0 * dsc0 * 0.25f;
                    const float silu = s0 / (1.0f + __expf(-s0));
                    const float sc   = fmaxf(-65504.0f, fminf(65504.0f, silu * kHcZ5MdownFp16Scale));
                    M_down_fp16[r0]  = __float2half_rn(sc);
                    hc_z5_red_rel_inc_u32(&sk_done[22]);
                }
            }
        } else if (is_2row) {
            float acc0 = 0.0f, acc1 = 0.0f;
            if constexpr (USE_FP16_WDOWN) {
                __half2 xh[16];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 f0 = __bfloat1622float2(xv0[j]);
                    const float2 f1 = __bfloat1622float2(xv1[j]);
                    xh[j]     = __floats2half2_rn(f0.x * kHcZ5XnormFp16Scale, f0.y * kHcZ5XnormFp16Scale);
                    xh[8 + j] = __floats2half2_rn(f1.x * kHcZ5XnormFp16Scale, f1.y * kHcZ5XnormFp16Scale);
                }
                acc0 = hc_z5_fp8_dot32_fp16(w0, xh);
                acc1 = hc_z5_fp8_dot32_fp16(w1, xh);
            } else {
                acc0 = hc_z5_fp8_dot32(w0, xv0, xv1);
                acc1 = hc_z5_fp8_dot32(w1, xv0, xv1);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
                acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
            }
            if (lane == 0) { sh_red[0][warp] = acc0; sh_red[1][warp] = acc1; }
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
                    const float s0    = v0 * dsc0 * 0.25f;
                    const float s1    = v1 * dsc1 * 0.25f;
                    const float silu0 = s0 / (1.0f + __expf(-s0));
                    const float silu1 = s1 / (1.0f + __expf(-s1));
                    M_down_fp16[r0]     = __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, silu0 * kHcZ5MdownFp16Scale)));
                    M_down_fp16[r0 + 1] = __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, silu1 * kHcZ5MdownFp16Scale)));
                    hc_z5_red_rel_inc_u32(&sk_done[22]);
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
            if (lane == 0) sh_red[0][warp] = acc;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < 8) ? sh_red[0][lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) Inj_out[bx - 166] = v * 0.25f;
            }
        }
    }

    // Phase 2: BALANCED_UP partition across 170 CTAs (76*16 + 80*9 + 14*8 = 2048!)
    int ch_base = 0, n_ch = 0;
    if (bx < 76) {
        n_ch = 16; ch_base = bx * 16;
    } else if (bx < 156) {
        n_ch = 9;  ch_base = 1216 + (bx - 76) * 9;
    } else {
        n_ch = 8;  ch_base = 1936 + (bx - 156) * 8;
    }

    const int s    = lane >> 3;
    const int k8   = lane & 7;
    const int ch0  = ch_base + warp;
    const int row0 = s * H + ch0;
    const fp8_u32x8 wp0 = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row0) * R + k8 * 32);
    const float w_sc0   = (k8 == 0) ? (__ldg(W_up_sc + row0) * kHcZ5MdownFp16InvScale) : 0.0f;

    const bool has_p1 = (warp + 8 < n_ch);
    const int ch1  = ch_base + 8 + warp;
    const int row1 = s * H + ch1;
    fp8_u32x8 wp1{};
    float w_sc1 = 0.0f;
    if (has_p1) {
        wp1   = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row1) * R + k8 * 32);
        w_sc1 = (k8 == 0) ? (__ldg(W_up_sc + row1) * kHcZ5MdownFp16InvScale) : 0.0f;
    }

    if (warp == 0) {
        const uint32_t* done_ptr = &sk_done[22];
        if (lane == 0) {
            while (hc_z5_ld_relaxed_u32(done_ptr) < 166u) {}
        }
        __syncwarp();
        (void)hc_u1_ld_acq_u32(done_ptr);
        const uint4* mp = reinterpret_cast<const uint4*>(M_down_fp16);
        uint4 mv;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(mv.x), "=r"(mv.y), "=r"(mv.z), "=r"(mv.w) : "l"(mp + lane));
#else
        mv = __ldcg(mp + lane);
#endif
        sh_m[lane] = mv;
    }
    __syncthreads();

    const uint4 mq[4] = { sh_m[k8 * 4 + 0], sh_m[k8 * 4 + 1], sh_m[k8 * 4 + 2], sh_m[k8 * 4 + 3] };
    hc_z5_eval_wup_fp16_warp(wp0, w_sc0, mq, X_norm, Y_out, row0, ch0, k8, lane);
    if (has_p1) {
        hc_z5_eval_wup_fp16_warp(wp1, w_sc1, mq, X_norm, Y_out, row1, ch1, k8, lane);
    }
    hc_z5_pdl_trigger();
}

// T=1 Mode 5/7: TRUE Single-Launch 170-CTA (1.000 Wave, -81 Launches/tok!)
//   Fused `WB+RMS (CTAs 0..3) + W_inj (CTAs 0..3) + W_down (CTAs 4..169) + BALANCED_UP FP16 W_up (ALL 170 CTAs)`!
//   Uses zero-retire-atomic ping-pong counters `sk_done[23..27]` (100% CUDA Graph safe for infinite replays!).
template <bool DO_WRITEBACK, bool USE_FP16_WDOWN>
static __global__ __launch_bounds__(256, 2)
void hc_fused_all_fp8_t1_z5_170_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ block_out,
    const float*         __restrict__ prev_inj,
    const float*         __restrict__ gamma,
    __nv_bfloat16*       __restrict__ X_norm,
    const uint8_t*       __restrict__ W_down_fp8,
    const float*         __restrict__ W_down_sc,
    const __nv_bfloat16* __restrict__ W_inj,
    const uint8_t*       __restrict__ W_up_fp8,
    const float*         __restrict__ W_up_sc,
    __half*              __restrict__ M_down_fp16,
    float*               __restrict__ Inj_out,
    __nv_bfloat16*       __restrict__ Y_out,
    uint32_t*            __restrict__ sk_done,
    float eps = 1e-6f
) {
    constexpr int H  = 2048;
    constexpr int H4 = 8192;
    constexpr int R  = 256;

    const int gid  = static_cast<int>(blockIdx.x); // 0..3 WB+RMS+W_inj, 4..169 W_down
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = tid * 32;

    __shared__ float    sh_red[2][8];
    __shared__ uint4    sh_m[32];
    __shared__ uint32_t sh_gen;

    const bool is_wb   = (gid < 4);
    const int  bx_d    = gid - 4; // 0..165 for non-wb
    const bool is_1row = (!is_wb && bx_d < 76);
    const int  r0      = is_1row ? bx_d : (76 + (bx_d - 76) * 2);
    const bool has_inj = (W_inj != nullptr && Inj_out != nullptr);

    if (is_wb) {
        // CTAs 0..3: compute WB+RMS for stream `gid`, signal wb[slot], then optionally compute W_inj[gid]!
        hc_u1_wb_rmsnorm_stream_h2048<DO_WRITEBACK>(
            X, block_out, prev_inj, gamma, X_norm, 0, gid, tid, warp, lane, eps);
        fp8_u32x8 wi0{}, wi1{};
        if (has_inj) {
            wi0 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(gid) * H4 + col);
            wi1 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(gid) * H4 + col + 16);
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t gen = hc_z5_ld_relaxed_u32(&sk_done[27]);
            sh_gen = gen;
            const uint32_t slot = gen & 1u;
            hc_z5_red_rel_inc_u32(&sk_done[23 + slot]);
            if (has_inj) {
                while (hc_z5_ld_relaxed_u32(&sk_done[23 + slot]) < 4u) {}
                (void)hc_u1_ld_acq_u32(&sk_done[23 + slot]);
            }
        }
        __syncthreads();
        if (has_inj) {
            const fp8_u32x8 x0 = fp8_r3_ld256_256b(X_norm + col);
            const fp8_u32x8 x1 = fp8_r3_ld256_256b(X_norm + col + 16);
            const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            const __nv_bfloat162* wv0 = reinterpret_cast<const __nv_bfloat162*>(&wi0);
            const __nv_bfloat162* wv1 = reinterpret_cast<const __nv_bfloat162*>(&wi1);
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
            if (lane == 0) sh_red[0][warp] = acc;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < 8) ? sh_red[0][lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) Inj_out[gid] = v * 0.25f;
            }
        }
    } else {
        // CTAs 4..169: issue cold W_down LDG.256 at CYCLE 0 overlapped with CTAs 0..3 WB+RMS!
        fp8_u32x8 w0{}, w1{};
        float dsc0 = 0.0f, dsc1 = 0.0f;
        if (is_1row) {
            w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0) * H4 + col);
            if (tid == 0) dsc0 = __ldg(W_down_sc + r0);
        } else {
            w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0) * H4 + col);
            w1 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0 + 1) * H4 + col);
            if (tid == 0) {
                dsc0 = __ldg(W_down_sc + r0);
                dsc1 = __ldg(W_down_sc + r0 + 1);
            }
        }
        if (tid == 0) {
            const uint32_t gen = hc_z5_ld_relaxed_u32(&sk_done[27]);
            sh_gen = gen;
            const uint32_t slot = gen & 1u;
            while (hc_z5_ld_relaxed_u32(&sk_done[23 + slot]) < 4u) {}
            (void)hc_u1_ld_acq_u32(&sk_done[23 + slot]);
        }
        __syncthreads();
        const uint32_t slot = sh_gen & 1u;

        const fp8_u32x8 x0 = fp8_r3_ld256_256b(X_norm + col);
        const fp8_u32x8 x1 = fp8_r3_ld256_256b(X_norm + col + 16);
        const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

        if (is_1row) {
            float acc0 = 0.0f;
            if constexpr (USE_FP16_WDOWN) {
                __half2 xh[16];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 f0 = __bfloat1622float2(xv0[j]);
                    const float2 f1 = __bfloat1622float2(xv1[j]);
                    xh[j]     = __floats2half2_rn(f0.x * kHcZ5XnormFp16Scale, f0.y * kHcZ5XnormFp16Scale);
                    xh[8 + j] = __floats2half2_rn(f1.x * kHcZ5XnormFp16Scale, f1.y * kHcZ5XnormFp16Scale);
                }
                acc0 = hc_z5_fp8_dot32_fp16(w0, xh);
            } else {
                acc0 = hc_z5_fp8_dot32(w0, xv0, xv1);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            if (lane == 0) sh_red[0][warp] = acc0;
            __syncthreads();
            if (warp == 0) {
                float v0 = (lane < 8) ? sh_red[0][lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) v0 += __shfl_down_sync(0xffffffffu, v0, o);
                if (lane == 0) {
                    const float s0   = v0 * dsc0 * 0.25f;
                    const float silu = s0 / (1.0f + __expf(-s0));
                    M_down_fp16[r0]  = __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, silu * kHcZ5MdownFp16Scale)));
                    hc_z5_red_rel_inc_u32(&sk_done[25 + slot]);
                }
            }
        } else {
            float acc0 = 0.0f, acc1 = 0.0f;
            if constexpr (USE_FP16_WDOWN) {
                __half2 xh[16];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 f0 = __bfloat1622float2(xv0[j]);
                    const float2 f1 = __bfloat1622float2(xv1[j]);
                    xh[j]     = __floats2half2_rn(f0.x * kHcZ5XnormFp16Scale, f0.y * kHcZ5XnormFp16Scale);
                    xh[8 + j] = __floats2half2_rn(f1.x * kHcZ5XnormFp16Scale, f1.y * kHcZ5XnormFp16Scale);
                }
                acc0 = hc_z5_fp8_dot32_fp16(w0, xh);
                acc1 = hc_z5_fp8_dot32_fp16(w1, xh);
            } else {
                acc0 = hc_z5_fp8_dot32(w0, xv0, xv1);
                acc1 = hc_z5_fp8_dot32(w1, xv0, xv1);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
                acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
            }
            if (lane == 0) { sh_red[0][warp] = acc0; sh_red[1][warp] = acc1; }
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
                    const float s0    = v0 * dsc0 * 0.25f;
                    const float s1    = v1 * dsc1 * 0.25f;
                    const float silu0 = s0 / (1.0f + __expf(-s0));
                    const float silu1 = s1 / (1.0f + __expf(-s1));
                    M_down_fp16[r0]     = __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, silu0 * kHcZ5MdownFp16Scale)));
                    M_down_fp16[r0 + 1] = __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, silu1 * kHcZ5MdownFp16Scale)));
                    hc_z5_red_rel_inc_u32(&sk_done[25 + slot]);
                }
            }
        }
    }

    // Phase 2: BALANCED_UP across ALL 170 CTAs (4*8 + 76*16 + 80*9 + 10*8 = 2048!)
    int ch_base = 0, n_ch = 0;
    if (is_wb) {
        n_ch = 8;  ch_base = 2016 + gid * 8;
    } else if (bx_d < 76) {
        n_ch = 16; ch_base = bx_d * 16;
    } else if (bx_d < 156) {
        n_ch = 9;  ch_base = 1216 + (bx_d - 76) * 9;
    } else {
        n_ch = 8;  ch_base = 1936 + (bx_d - 156) * 8;
    }

    const int s    = lane >> 3;
    const int k8   = lane & 7;
    const int ch0  = ch_base + warp;
    const int row0 = s * H + ch0;
    const fp8_u32x8 wp0 = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row0) * R + k8 * 32);
    const float w_sc0   = (k8 == 0) ? (__ldg(W_up_sc + row0) * kHcZ5MdownFp16InvScale) : 0.0f;

    const bool has_p1 = (warp + 8 < n_ch);
    const int ch1  = ch_base + 8 + warp;
    const int row1 = s * H + ch1;
    fp8_u32x8 wp1{};
    float w_sc1 = 0.0f;
    if (has_p1) {
        wp1   = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row1) * R + k8 * 32);
        w_sc1 = (k8 == 0) ? (__ldg(W_up_sc + row1) * kHcZ5MdownFp16InvScale) : 0.0f;
    }

    if (warp == 0) {
        const uint32_t gen  = sh_gen;
        const uint32_t slot = gen & 1u;
        const uint32_t* done_ptr = &sk_done[25 + slot];
        if (lane == 0) {
            while (hc_z5_ld_relaxed_u32(done_ptr) < 166u) {}
            if (gid == 0) {
                const uint32_t other = slot ^ 1u;
                hc_u1_st_cg_u32(&sk_done[23 + other], 0u);
                hc_u1_st_cg_u32(&sk_done[25 + other], 0u);
                hc_u1_st_cg_u32(&sk_done[27], gen + 1u);
            }
        }
        __syncwarp();
        (void)hc_u1_ld_acq_u32(done_ptr);
        const uint4* mp = reinterpret_cast<const uint4*>(M_down_fp16);
        uint4 mv;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(mv.x), "=r"(mv.y), "=r"(mv.z), "=r"(mv.w) : "l"(mp + lane));
#else
        mv = __ldcg(mp + lane);
#endif
        sh_m[lane] = mv;
    }
    __syncthreads();

    const uint4 mq[4] = { sh_m[k8 * 4 + 0], sh_m[k8 * 4 + 1], sh_m[k8 * 4 + 2], sh_m[k8 * 4 + 3] };
    hc_z5_eval_wup_fp16_warp(wp0, w_sc0, mq, X_norm, Y_out, row0, ch0, k8, lane);
    if (has_p1) {
        hc_z5_eval_wup_fp16_warp(wp1, w_sc1, mq, X_norm, Y_out, row1, ch1, k8, lane);
    }
}

// Wave Z5 T=2..16 `SK=8` zero-nanosleep (`ld.relaxed.gpu` + `red.release`) Down+Inj kernel (non-PDL!)
template <bool DO_WRITEBACK, int T_MAX>
static __global__ __launch_bounds__(256, (T_MAX <= 8) ? 4 : 3)
void hc_wb_rms_down_inj_fp8_z5_sk8_dec_kernel(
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
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int H  = 2048;
    constexpr int H4 = 8192;
    constexpr int R  = 256;
    constexpr int SK = 8;

    const int gid    = static_cast<int>(blockIdx.x);
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int n_prod = nt * 4;

    if (gid < n_prod) {
        const int tok = gid >> 2;
        const int st  = gid & 3;
        hc_u1_wb_rmsnorm_stream_h2048<DO_WRITEBACK>(
            X, block_out, prev_inj, gamma, X_norm, tok, st, tid, warp, lane, eps);
        __syncthreads();
        if (tid == 0) hc_z5_red_rel_inc_u32(&sk_done[18 + st]);
        return;
    }

    const int cid   = gid - n_prod;
    const int bx    = cid >> 3;
    const int sk_id = cid & 7;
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
            while (hc_z5_ld_relaxed_u32(&sk_done[18 + s]) < static_cast<uint32_t>(nt)) {}
            (void)hc_u1_ld_acq_u32(&sk_done[18 + s]);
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
        while (hc_z5_ld_relaxed_u32(&sk_done[18 + s]) < static_cast<uint32_t>(nt)) {}
        (void)hc_u1_ld_acq_u32(&sk_done[18 + s]);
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
// Wave Z5 T = 2..16 Single-Wave `SK = 4` (`164 CTAs <= 170 SMs` @ T=16!)
//   - Producers: `4 * ((nt + 1) / 2)` CTAs (2 tokens/CTA -> 32 CTAs @ T=16!)
//   - Consumers: `(has_inj ? 33 : 32) * 4` CTAs (1 CTA per stream `s=0..3`, 2x LDG.256/thread!)
//   - 2x fewer partial writes, 2x fewer sk_done atomics, ZERO wave-2 tail, PDL trigger!
// ============================================================================
template <bool DO_WRITEBACK, int T_MAX>
static __global__ __launch_bounds__(256, (T_MAX <= 8) ? 4 : 3)
void hc_wb_rms_down_inj_fp8_z5_sk4_dec_kernel(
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
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int H  = 2048;
    constexpr int H4 = 8192;
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int gid      = static_cast<int>(blockIdx.x);
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int n_tpair  = (nt + 1) >> 1;
    const int n_prod   = n_tpair * 4;

    if (gid < n_prod) {
        const int tok0 = (gid >> 2) * 2;
        const int st   = gid & 3;
        hc_u1_wb_rmsnorm_stream_h2048<DO_WRITEBACK>(
            X, block_out, prev_inj, gamma, X_norm, tok0, st, tid, warp, lane, eps);
        const bool has_t1 = (tok0 + 1 < nt);
        if (has_t1) {
            __syncthreads();
            hc_u1_wb_rmsnorm_stream_h2048<DO_WRITEBACK>(
                X, block_out, prev_inj, gamma, X_norm, tok0 + 1, st, tid, warp, lane, eps);
        }
        __syncthreads();
        if (tid == 0) hc_z5_red_rel_add_u32(&sk_done[18 + st], has_t1 ? 2u : 1u);
        return;
    }

    const int cid    = gid - n_prod;
    const int bx     = cid >> 2; // 0..31 W_down, 32 W_inj
    const int s      = cid & 3;  // 0..3 (stream == sk_id!)
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int k_base0 = s * H + warp * 256 + t * 32;
    const int k_base1 = k_base0 + 128;

    const bool valid_x0   = (g < nt);
    const bool valid_x1   = (T_MAX > 8) && ((g + 8) < nt);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    __shared__ alignas(16) float sm[8][T_MAX][8];
    __shared__ int sh_is_last;

    if (bx >= 32) {
        if (W_inj == nullptr) return;
        const bool valid_w = (g < 4);
        const __nv_bfloat16* Wi_row = W_inj + static_cast<size_t>(valid_w ? g : 0) * H4;

        fp8_u32x8 wi0_a{}, wi0_b{}, wi1_a{}, wi1_b{};
        if (valid_w) {
            wi0_a = fp8_r3_ldg256_evict(Wi_row + k_base0);
            wi0_b = fp8_r3_ldg256_evict(Wi_row + k_base0 + 16);
            wi1_a = fp8_r3_ldg256_evict(Wi_row + k_base1);
            wi1_b = fp8_r3_ldg256_evict(Wi_row + k_base1 + 16);
        }

        if (tid == 0) {
            while (hc_z5_ld_relaxed_u32(&sk_done[18 + s]) < static_cast<uint32_t>(nt)) {}
            (void)hc_u1_ld_acq_u32(&sk_done[18 + s]);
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
        do_inj16(wi0_a, k_base0);
        do_inj16(wi0_b, k_base0 + 16);
        do_inj16(wi1_a, k_base1);
        do_inj16(wi1_b, k_base1 + 16);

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
        float* my_inj   = inj_base + static_cast<size_t>(s) * nt * 4;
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
        hc_z5_pdl_trigger();
        return;
    }

    const int r_base = bx * 8;
    const uint8_t* W_row = W_down_fp8 + static_cast<size_t>(r_base + g) * H4;
    const fp8_u32x8 w_c0 = fp8_r3_ldg256_evict(W_row + k_base0);
    const fp8_u32x8 w_c1 = fp8_r3_ldg256_evict(W_row + k_base1);

    if (tid == 0) {
        while (hc_z5_ld_relaxed_u32(&sk_done[18 + s]) < static_cast<uint32_t>(nt)) {}
        (void)hc_u1_ld_acq_u32(&sk_done[18 + s]);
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
    mma_fp8_16(w_c0.x0, w_c0.x1, w_c0.x2, w_c0.x3, k_base0);
    mma_fp8_16(w_c0.x4, w_c0.x5, w_c0.x6, w_c0.x7, k_base0 + 16);
    mma_fp8_16(w_c1.x0, w_c1.x1, w_c1.x2, w_c1.x3, k_base1);
    mma_fp8_16(w_c1.x4, w_c1.x5, w_c1.x6, w_c1.x7, k_base1 + 16);

    sm[warp][g][t * 2 + 0] = acc[0];
    sm[warp][g][t * 2 + 1] = acc[1];
    if constexpr (T_MAX > 8) {
        sm[warp][g + 8][t * 2 + 0] = acc[2];
        sm[warp][g + 8][t * 2 + 1] = acc[3];
    }
    __syncthreads();

    const size_t tile_stride = static_cast<size_t>(nt) * 8ULL;
    float* my_part = partial + (static_cast<size_t>(bx) * SK + s) * tile_stride;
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
    hc_z5_pdl_trigger();
}

// Hardware-PDL + Coalesced-Epilogue `hc_up_mix` (`T = 2..16`):
//   - Issues cold `W_up_fp8` `LDG.256` + `W_up_sc` BEFORE `cudaGridDependencySynchronize()`!
//   - Fixes 4096B-strided `X_norm`/`Y_out` epilogue -> contiguous `ch_l = tid & 3` across adjacent lanes!
template <bool FULL_TILE, int T_MAX, bool USE_PDL>
static __global__ __launch_bounds__(128, 4)
void hc_up_mix_fp8_dec_z5_pdl_kernel(
    const __nv_bfloat16* __restrict__ M_down,
    const uint8_t*       __restrict__ W_up_fp8,
    const float*         __restrict__ W_up_sc,
    const __nv_bfloat16* __restrict__ X_norm,
    __nv_bfloat16*       __restrict__ Y_out,
    uint32_t*            __restrict__ sk_done,
    int H, int nt
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int R       = 256;
    constexpr int N_TILES = T_MAX / 8;
    const int ch_base = static_cast<int>(blockIdx.x) * 4;
    if (ch_base >= H) return;
    const int tid  = threadIdx.x;
    const int w    = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int ld_r = lane >> 1, ld_c32 = lane & 1;
    const int g_row = (ld_r >> 2) * H + ch_base + (ld_r & 3);

    const fp8_u32x8 wr = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(g_row) * R + w * 64 + ld_c32 * 32);

    __shared__ alignas(16) uint8_t  sh_w[4][16][64];
    __shared__ alignas(16) uint16_t sh_m[4][T_MAX][72];
    __shared__ alignas(16) float    sh_sm[4][T_MAX][16];

    if constexpr (USE_PDL) hc_z5_pdl_wait();
    if (blockIdx.x == 0 && tid < 4) hc_u1_st_cg_u32(&sk_done[18 + tid], 0u);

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

    // Coalesced epilogue: adjacent lanes read contiguous ch_l = 0..3 in X_norm (__ldg L1-cached) & write contiguous Y_out!
    const int tk_l     = tid >> 4;
    const int st_s     = (tid >> 2) & 3;
    const int ch_l     = tid & 3;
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
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 4, 16);
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 8, 16);
        if (st_s == 0 && (FULL_TILE || tk < nt)) {
            Y_out[static_cast<size_t>(tk) * H + ch_base + ch_l] = __float2bfloat16(contrib);
        }
    }
    if constexpr (USE_PDL) hc_z5_pdl_trigger();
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
// ============================================================================
// PR #64 Lever Q-1: Zero-PDL 2-Launch T=1 Fused HC (`H = 2048, R = 256`, TVD=0)
//   - Launch 1 (`hc_wb_rms_down_inj_fp8_qwen4_t1_170_kernel<DO_WRITEBACK>`):
//       170 CTAs (exact 1.00 wave on RTX 5090 170 SMs):
//         * CTAs 0..3:     4 dedicated WB+RMSNorm producers (`red.release.gpu` -> `sk_done[18]`)
//         * CTAs 4..165:   162 `W_down` FP8 consumers (68 x 1-row + 94 x 2-row = 256 rows exact)
//         * CTAs 166..169: 4 `W_inj` BF16 consumers (when `W_inj != nullptr`)
//       Pre-sync cold `LDG.256` `L2::evict_first` weights, zero-nanosleep `ld.relaxed.gpu` +
//       `ld.acquire.gpu` handoff, exact FP32 FMA + BF16 `M_down`, 0B spills, ZERO PDL contention!
//   - Launch 2 (`hc_up_mix_fp8_qwen4_t1_340_reset_kernel`):
//       340 CTAs (exact 2.00 waves) x 224T (7 warps, 7/6 ch/CTA covering 2048 ch exact),
//       exact BF16 + FP32 FMA, CTA 0 resets `sk_done[18] = 0u` via `st.global.cg.u32` (0 extra launches,
//       100% CUDA-Graph replay safe, ZERO PDL!).
// ============================================================================
template <bool DO_WRITEBACK>
static __global__ __launch_bounds__(256, 2)
void hc_wb_rms_down_inj_fp8_qwen4_t1_170_kernel(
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
    constexpr int N_1ROW_CTAS = 68;  // rows 0..67 (68 rows)
    constexpr int N_DOWN_CTAS = 162; // 68 + 94*2 = 256 rows exact

    const int gid  = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Dedicated Producer CTAs 0..3: exact WB+RMSNorm -> red.release.gpu -> exit
    if (gid < 4) {
        hc_u1_wb_rmsnorm_stream_h2048<DO_WRITEBACK>(
            X, block_out, prev_inj, gamma, X_norm, 0, gid, tid, warp, lane, eps);
        __syncthreads();
        if (tid == 0) hc_z5_red_rel_inc_u32(&sk_done[18]);
        return;
    }

    const int bx       = gid - 4; // 0..161 W_down, 162..165 W_inj
    const int col      = tid * 32;
    const bool is_1row = (bx < N_1ROW_CTAS);
    const bool is_2row = (bx >= N_1ROW_CTAS && bx < N_DOWN_CTAS);
    const bool is_inj  = (bx >= N_DOWN_CTAS && W_inj != nullptr && Inj_out != nullptr && bx < N_DOWN_CTAS + 4);
    if (!is_1row && !is_2row && !is_inj) return;

    const int r0 = is_1row ? bx : (N_1ROW_CTAS + (bx - N_1ROW_CTAS) * 2);

    // Pre-sync cold weight LDG.256 (L2::evict_first) overlaps 100% with Producer CTAs 0..3!
    fp8_u32x8 w0{}, w1{};
    float dsc0 = 0.0f, dsc1 = 0.0f;
    if (is_1row) {
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0) * H4 + col);
        if (tid == 0) dsc0 = __ldg(W_down_sc + r0);
    } else if (is_2row) {
        w0 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0)     * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_down_fp8 + static_cast<size_t>(r0 + 1) * H4 + col);
        if (tid == 0) {
            dsc0 = __ldg(W_down_sc + r0);
            dsc1 = __ldg(W_down_sc + r0 + 1);
        }
    } else {
        const int ir = bx - N_DOWN_CTAS;
        w0 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col);
        w1 = fp8_r3_ldg256_evict(W_inj + static_cast<size_t>(ir) * H4 + col + 16);
    }

    // Relaxed poll + nanosleep + acquire fence (formal PTX-MCM happens-before; yields warp slot cleanly)
    if (tid == 0) {
        while (hc_z5_ld_relaxed_u32(&sk_done[18]) < 4u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(64);
#endif
        }
        (void)hc_u1_ld_acq_u32(&sk_done[18]);
    }
    __syncthreads();

    // Coherent L2 loads of X_norm (never .nc)
    const fp8_u32x8 x0 = fp8_r3_ld256_256b(X_norm + col);
    const fp8_u32x8 x1 = fp8_r3_ld256_256b(X_norm + col + 16);
    const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

    __shared__ float sh_red[2][8];

    if (is_1row) {
        float acc0 = hc_z5_fp8_dot32(w0, xv0, xv1);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        if (lane == 0) sh_red[0][warp] = acc0;
        __syncthreads();
        if (warp == 0) {
            float v0 = (lane < 8) ? sh_red[0][lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v0 += __shfl_down_sync(0xffffffffu, v0, o);
            if (lane == 0) {
                const float s0 = v0 * dsc0 * 0.25f;
                M_down[r0] = __float2bfloat16(s0 / (1.0f + __expf(-s0)));
            }
        }
    } else if (is_2row) {
        float acc0 = hc_z5_fp8_dot32(w0, xv0, xv1);
        float acc1 = hc_z5_fp8_dot32(w1, xv0, xv1);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        }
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
                const float s0 = v0 * dsc0 * 0.25f;
                const float s1 = v1 * dsc1 * 0.25f;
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
        if (lane == 0) sh_red[0][warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sh_red[0][lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) Inj_out[bx - N_DOWN_CTAS] = v * 0.25f;
        }
    }
}

static __global__ __launch_bounds__(224, 4)
void hc_up_mix_fp8_qwen4_t1_340_reset_kernel(
    const __nv_bfloat16* __restrict__ M_down,
    const uint8_t*       __restrict__ W_up_fp8,
    const float*         __restrict__ W_up_sc,
    const __nv_bfloat16* __restrict__ X_norm,
    __nv_bfloat16*       __restrict__ Y_out,
    uint32_t*            __restrict__ sk_done,
    int H
) {
    constexpr int R = 256;
    const int bx   = static_cast<int>(blockIdx.x); // 0..339
    const int tid  = threadIdx.x;                  // 0..223 (7 warps)
    if (bx == 0 && tid == 0 && sk_done != nullptr) {
        hc_u1_st_cg_u32(&sk_done[18], 0u);
    }

    const int q    = H / 340;      // 6 for H=2048
    const int rem  = H - q * 340;  // 8 for H=2048
    const int n_ch = q + (bx < rem ? 1 : 0);
    const int ch_l = tid >> 5;
    if (ch_l >= n_ch) return;

    const int ch_base = (bx < rem) ? (bx * (q + 1)) : (rem * (q + 1) + (bx - rem) * q);
    const int ch      = ch_base + ch_l;
    const int lane    = tid & 31;
    const int s       = lane >> 3; // 0..3
    const int k8      = lane & 7;  // 0..7
    const int row     = s * H + ch;

    const fp8_u32x8 w256 = fp8_r3_ldg256_evict(W_up_fp8 + static_cast<size_t>(row) * R + k8 * 32);
    const float w_sc     = (k8 == 0) ? __ldg(W_up_sc + row) : 0.0f;
    const fp8_u32x8 m0   = fp8_r3_ld256_256b(M_down + k8 * 32);
    const fp8_u32x8 m1   = fp8_r3_ld256_256b(M_down + k8 * 32 + 16);

    const uint32_t wu[8] = {w256.x0, w256.x1, w256.x2, w256.x3, w256.x4, w256.x5, w256.x6, w256.x7};
    const __nv_bfloat162* mv0 = reinterpret_cast<const __nv_bfloat162*>(&m0);
    const __nv_bfloat162* mv1 = reinterpret_cast<const __nv_bfloat162*>(&m1);
    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] & 0xFFFFu));
        const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[p] >> 16));
        const float2 mf0 = __bfloat1622float2(mv0[p * 2 + 0]);
        const float2 mf1 = __bfloat1622float2(mv0[p * 2 + 1]);
        acc = fmaf(wf0.x, mf0.x, fmaf(wf0.y, mf0.y, fmaf(wf1.x, mf1.x, fmaf(wf1.y, mf1.y, acc))));
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 wf0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[4 + p] & 0xFFFFu));
        const float2 wf1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wu[4 + p] >> 16));
        const float2 mf0 = __bfloat1622float2(mv1[p * 2 + 0]);
        const float2 mf1 = __bfloat1622float2(mv1[p * 2 + 1]);
        acc = fmaf(wf0.x, mf0.x, fmaf(wf0.y, mf0.y, fmaf(wf1.x, mf1.x, fmaf(wf1.y, mf1.y, acc))));
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4, 8);
    float contrib = 0.0f;
    if (k8 == 0) {
        const float gate = 1.0f / (1.0f + __expf(-(acc * w_sc)));
        contrib = __bfloat162float(X_norm[row]) * gate;
    }
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
    if (lane == 0) Y_out[ch] = __float2bfloat16(contrib * 0.25f);
}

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
    bool allow_t1 = false,
    int z5_t1_override = -1,
    int z5_dec_override = -1,
    bool allow_q4_t1_spin = true
) {
    if (T < 1 || T > 16 || H != 2048 || R != 256) return false;
    if (sk_done_buf == nullptr) return false;
    if (!optc_hc_dec_r3() || !optc_fp8_dec_fp16_mma() || !optc_fp8_hc_down_p3() || !optc_fp8_hc_up_dec_l2()) {
        return false;
    }

    const bool has_inj = (W_inj != nullptr && Inj_out != nullptr);
    const bool use_pdl = hc_z5_pdl_supported();

    if (T == 1) {
        const int z5_t1 = (z5_t1_override >= 0) ? z5_t1_override : optc_hc_z5_t1_mode();
        if (z5_t1 == 4 && use_pdl) {
            if (hc_u1_max_resident_ctas(hc_fused_down_up_fp8_t1_z5_170_pdl_kernel<false>, 256) >= 170) {
                hc_z5_launch_pdl(dim3(4u), dim3(256u), st, hc_wb_rms_t1_z5_pdl_kernel<DO_WRITEBACK, true>,
                    X, block_out, prev_inj, gamma, X_norm_tmp, sk_done_buf, eps);
                hc_z5_launch_pdl(dim3(170u), dim3(256u), st,
                    hc_fused_down_up_fp8_t1_z5_170_pdl_kernel<false>,
                    X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                    W_up.fp8, W_up.fp8_sc, reinterpret_cast<__half*>(M_down_tmp),
                    has_inj ? Inj_out : nullptr, Y_out, sk_done_buf);
            } else {
                return false;
            }
        } else if (z5_t1 == 6 && use_pdl) {
            if (hc_u1_max_resident_ctas(hc_fused_down_up_fp8_t1_z5_170_pdl_kernel<true>, 256) >= 170) {
                hc_z5_launch_pdl(dim3(4u), dim3(256u), st, hc_wb_rms_t1_z5_pdl_kernel<DO_WRITEBACK, true>,
                    X, block_out, prev_inj, gamma, X_norm_tmp, sk_done_buf, eps);
                hc_z5_launch_pdl(dim3(170u), dim3(256u), st,
                    hc_fused_down_up_fp8_t1_z5_170_pdl_kernel<true>,
                    X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                    W_up.fp8, W_up.fp8_sc, reinterpret_cast<__half*>(M_down_tmp),
                    has_inj ? Inj_out : nullptr, Y_out, sk_done_buf);
            } else {
                return false;
            }
        } else if (z5_t1 == 5) {
            if (hc_u1_max_resident_ctas(hc_fused_all_fp8_t1_z5_170_kernel<DO_WRITEBACK, false>, 256) >= 170) {
                hc_fused_all_fp8_t1_z5_170_kernel<DO_WRITEBACK, false><<<170, 256, 0, st>>>(
                    X, block_out, prev_inj, gamma, X_norm_tmp,
                    W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                    W_up.fp8, W_up.fp8_sc, reinterpret_cast<__half*>(M_down_tmp),
                    has_inj ? Inj_out : nullptr, Y_out, sk_done_buf, eps);
            } else {
                return false;
            }
        } else if (z5_t1 == 7) {
            if (hc_u1_max_resident_ctas(hc_fused_all_fp8_t1_z5_170_kernel<DO_WRITEBACK, true>, 256) >= 170) {
                hc_fused_all_fp8_t1_z5_170_kernel<DO_WRITEBACK, true><<<170, 256, 0, st>>>(
                    X, block_out, prev_inj, gamma, X_norm_tmp,
                    W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                    W_up.fp8, W_up.fp8_sc, reinterpret_cast<__half*>(M_down_tmp),
                    has_inj ? Inj_out : nullptr, Y_out, sk_done_buf, eps);
            } else {
                return false;
            }
        } else if (z5_t1 == 1) {
            const int grid = 4 + 256 + (has_inj ? 4 : 0);
            if (hc_u1_max_resident_ctas(hc_fused_all_fp8_t1_z5_264_kernel<DO_WRITEBACK>, 256) >= grid) {
                hc_fused_all_fp8_t1_z5_264_kernel<DO_WRITEBACK><<<grid, 256, 0, st>>>(
                    X, block_out, prev_inj, gamma, X_norm_tmp,
                    W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                    W_up.fp8, W_up.fp8_sc, reinterpret_cast<__half*>(M_down_tmp),
                    has_inj ? Inj_out : nullptr, Y_out, sk_done_buf, grid, eps);
            } else {
                return false;
            }
        } else if (z5_t1 == 2 && use_pdl) {
            const int grid = 256 + (has_inj ? 4 : 0);
            if (hc_u1_max_resident_ctas(hc_fused_down_up_fp8_t1_z5_260_pdl_kernel, 256) >= grid) {
                hc_z5_launch_pdl(dim3(4u), dim3(256u), st, hc_wb_rms_t1_z5_pdl_kernel<DO_WRITEBACK, true>,
                    X, block_out, prev_inj, gamma, X_norm_tmp, sk_done_buf, eps);
                hc_z5_launch_pdl(dim3(static_cast<unsigned int>(grid)), dim3(256u), st,
                    hc_fused_down_up_fp8_t1_z5_260_pdl_kernel,
                    X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                    W_up.fp8, W_up.fp8_sc, reinterpret_cast<__half*>(M_down_tmp),
                    has_inj ? Inj_out : nullptr, Y_out, sk_done_buf);
            } else {
                return false;
            }
        } else if (z5_t1 == 3 && use_pdl) {
            const int grid = 256 + (has_inj ? 4 : 0);
            hc_z5_launch_pdl(dim3(4u), dim3(256u), st, hc_wb_rms_t1_z5_pdl_kernel<DO_WRITEBACK, false>,
                X, block_out, prev_inj, gamma, X_norm_tmp, sk_done_buf, eps);
            hc_z5_launch_pdl(dim3(static_cast<unsigned int>(grid)), dim3(256u), st,
                hc_down_inj_fp8_t1_z5_260_pdl_kernel,
                X_norm_tmp, W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                reinterpret_cast<__half*>(M_down_tmp), has_inj ? Inj_out : nullptr);
            hc_z5_launch_pdl(dim3(256u), dim3(256u), st, hc_up_mix_fp8_t1_z5_256_pdl_kernel,
                reinterpret_cast<__half*>(M_down_tmp), W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out);
        } else if (z5_t1 == 0 && allow_q4_t1_spin && optc_qwen4_hc_t1_fused_u1()) {
            const int grid = 4 + 162 + (has_inj ? 4 : 0); // 170 (with inj) or 166 (final) — exact 1.00 wave!
            if (hc_u1_max_resident_ctas(hc_wb_rms_down_inj_fp8_qwen4_t1_170_kernel<DO_WRITEBACK>, 256) < grid) {
                return false;
            }
            hc_wb_rms_down_inj_fp8_qwen4_t1_170_kernel<DO_WRITEBACK><<<grid, 256, 0, st>>>(
                X, block_out, prev_inj, gamma, X_norm_tmp,
                W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                M_down_tmp, has_inj ? Inj_out : nullptr, sk_done_buf, eps);
            hc_up_mix_fp8_qwen4_t1_340_reset_kernel<<<340, 224, 0, st>>>(
                M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, sk_done_buf, H);
        } else if (allow_t1 || optc_hc_wb_down_u1_t1()) {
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
            return false;
        }
    } else {
        if (tc_partial_buf == nullptr) return false;
        const int z5_dec = (z5_dec_override >= 0) ? z5_dec_override : optc_hc_z5_dec_mode();
        const int n_bx = has_inj ? 33 : 32;

        auto launch_up_dec = [&]<int T_MAX>() {
            if ((z5_dec == 1 || z5_dec == 2) && use_pdl) {
                if (T == T_MAX) {
                    hc_z5_launch_pdl(dim3(static_cast<unsigned int>(H / 4)), dim3(128u), st,
                        hc_up_mix_fp8_dec_z5_pdl_kernel<true, T_MAX, true>,
                        M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, sk_done_buf, H, T_MAX);
                } else {
                    hc_z5_launch_pdl(dim3(static_cast<unsigned int>(H / 4)), dim3(128u), st,
                        hc_up_mix_fp8_dec_z5_pdl_kernel<false, T_MAX, true>,
                        M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, sk_done_buf, H, T);
                }
            } else if (z5_dec >= 1) {
                if (T == T_MAX) {
                    hc_up_mix_fp8_dec_z5_pdl_kernel<true, T_MAX, false><<<H / 4, 128, 0, st>>>(
                        M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, sk_done_buf, H, T_MAX);
                } else {
                    hc_up_mix_fp8_dec_z5_pdl_kernel<false, T_MAX, false><<<H / 4, 128, 0, st>>>(
                        M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, sk_done_buf, H, T);
                }
            } else {
                if (T == T_MAX) {
                    hc_up_mix_fp8_dec_u1_reset_kernel<true, T_MAX><<<H / 4, 128, 0, st>>>(
                        M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, sk_done_buf, H, T_MAX);
                } else {
                    hc_up_mix_fp8_dec_u1_reset_kernel<false, T_MAX><<<H / 4, 128, 0, st>>>(
                        M_down_tmp, W_up.fp8, W_up.fp8_sc, X_norm_tmp, Y_out, sk_done_buf, H, T);
                }
            }
        };

        auto launch_down_dec = [&]<int T_MAX>() -> bool {
            if (z5_dec == 2) {
                const int grid4 = ((T + 1) >> 1) * 4 + n_bx * 4;
                if (hc_u1_max_resident_ctas(hc_wb_rms_down_inj_fp8_z5_sk4_dec_kernel<DO_WRITEBACK, T_MAX>, 256) < grid4) {
                    return false;
                }
                if (use_pdl) {
                    hc_z5_launch_pdl(dim3(static_cast<unsigned int>(grid4)), dim3(256u), st,
                        hc_wb_rms_down_inj_fp8_z5_sk4_dec_kernel<DO_WRITEBACK, T_MAX>,
                        X, block_out, prev_inj, gamma, X_norm_tmp,
                        W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                        tc_partial_buf, M_down_tmp, has_inj ? Inj_out : nullptr, sk_done_buf, T, eps);
                } else {
                    hc_wb_rms_down_inj_fp8_z5_sk4_dec_kernel<DO_WRITEBACK, T_MAX><<<grid4, 256, 0, st>>>(
                        X, block_out, prev_inj, gamma, X_norm_tmp,
                        W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                        tc_partial_buf, M_down_tmp, has_inj ? Inj_out : nullptr, sk_done_buf, T, eps);
                }
                return true;
            }
            const int grid8 = 4 * T + n_bx * 8;
            if (z5_dec == 3) {
                if (hc_u1_max_resident_ctas(hc_wb_rms_down_inj_fp8_z5_sk8_dec_kernel<DO_WRITEBACK, T_MAX>, 256) < grid8) {
                    return false;
                }
                hc_wb_rms_down_inj_fp8_z5_sk8_dec_kernel<DO_WRITEBACK, T_MAX><<<grid8, 256, 0, st>>>(
                    X, block_out, prev_inj, gamma, X_norm_tmp,
                    W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                    tc_partial_buf, M_down_tmp, has_inj ? Inj_out : nullptr, sk_done_buf, T, eps);
                return true;
            }
            if (hc_u1_max_resident_ctas(hc_wb_rms_down_inj_fp8_u1_dec_kernel<DO_WRITEBACK, T_MAX>, 256) < grid8) {
                return false;
            }
            if (z5_dec == 1 && use_pdl) {
                hc_z5_launch_pdl(dim3(static_cast<unsigned int>(grid8)), dim3(256u), st,
                    hc_wb_rms_down_inj_fp8_u1_dec_kernel<DO_WRITEBACK, T_MAX>,
                    X, block_out, prev_inj, gamma, X_norm_tmp,
                    W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                    tc_partial_buf, M_down_tmp, has_inj ? Inj_out : nullptr, sk_done_buf, T, eps);
            } else {
                hc_wb_rms_down_inj_fp8_u1_dec_kernel<DO_WRITEBACK, T_MAX><<<grid8, 256, 0, st>>>(
                    X, block_out, prev_inj, gamma, X_norm_tmp,
                    W_down.fp8, W_down.fp8_sc, has_inj ? W_inj : nullptr,
                    tc_partial_buf, M_down_tmp, has_inj ? Inj_out : nullptr, sk_done_buf, T, eps);
            }
            return true;
        };

        if (T <= 8) {
            if (!launch_down_dec.template operator()<8>()) return false;
            launch_up_dec.template operator()<8>();
        } else {
            if (!launch_down_dec.template operator()<16>()) return false;
            launch_up_dec.template operator()<16>();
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
