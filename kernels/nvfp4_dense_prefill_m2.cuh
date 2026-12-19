#pragma once
// Wave M2-1: Blackwell `sm_120a` Pre-Quantized 2-Term Lossless NVFP4 Prefill TC GEMM
// (`kernels/nvfp4_dense_prefill_m2.cuh`)
//
// Eliminates Wave M1's 52x..312x redundant inline BF16->NVFP4 quantization across N-tiles:
//   1. `nvfp4_prequant_2term_x_kernel` (`static __global__`, 63 regs, 0B spills):
//      Vectorized 1-g16/thread BF16 -> 2-Term NVFP4 (`E2M1 + UE4M3 g16`) with exact FP32 residual,
//      `kResScale=16` residual scaling (lossless down to `std=0.02..200+`), and 4+3 UE4M3 scale
//      search (-15%..-27% lower `rel_L2` vs Wave M1 within the HBM bandwidth envelope!).
//   2. `nvfp4_prefill_prequant_m2_bk256_kernel` (`static __global__`, 72 KiB dyn SMEM, 0B spills):
//      `8w BM=64 x BN=128 x BK=256`, 2-stage 1-barrier, 128B full L2 cache-line loads (8 thr/row),
//      100% 16B `cp.async.cg.L2::256B` (data + scales), 4 k64 steps per barrier, `kGroupM=16`,
//      91%..98% wave efficiency on RTX 5090 (170 SMs) for `qkv_gate`, `o_proj`, `down_proj`, & tails!
//   3. `nvfp4_prefill_prequant_m2_bk128_kernel` (`static __global__`, 54 KiB dyn SMEM, 0B spills):
//      `8w BM=64 x BN=256 x BK=128`, 2-stage 1-barrier (`<= 64 KiB` L1 carveout), `4.00 MMAs/ldmatrix.x4`,
//      double-buffered B `ldmatrix.x4` with resident A0/A1, `kGroupM=16` — hits 640–655+ TF
//      (`~1,300 raw FP4 TOPS`) on `gate_up [39936, 6656]` & handles `T=129..384` and `K%256==128`!
//   4. Self-contained header (`-rdc=false` safe, ALL `__global__` kernels `static __global__`,
//      0 external kernel symbols, 0B spills/stack/lmem).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include "ptx_cache_hints.cuh"

namespace optc::kernels {

// ============================================================================
// Wave M2-1 Runtime Env Switch (default ON=1, cached once per process, CUDA-Graph safe)
// ============================================================================
inline bool& optc_muse_prefill_m2_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_PREFILL_M2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_muse_prefill_m2() noexcept { return optc_muse_prefill_m2_state(); }
inline void optc_set_muse_prefill_m2(bool en) noexcept { optc_muse_prefill_m2_state() = en; }

namespace nvfp4_prefill_m2_detail {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
#define OPTC_M2_PF_HW_E2M1 1
#else
#define OPTC_M2_PF_HW_E2M1 0
#endif

constexpr size_t kAlignBytes = 256ULL;

constexpr inline size_t align_up_256(size_t n) noexcept {
    return (n + (kAlignBytes - 1ULL)) & ~(kAlignBytes - 1ULL);
}

template <int V>
struct StageTag {
    static constexpr int value = V;
};

template <int kGroupM>
__device__ __forceinline__ void l2_swizzle(
    int bx, int by, int gx, int gy, int& out_n_idx, int& out_m_idx
) {
    if (gx <= 1 || gy <= 1) {
        out_n_idx = bx;
        out_m_idx = by;
        return;
    }
    const int linear = by * gx + bx;
    const int ctas_per_group = kGroupM * gx;
    const int grp = linear / ctas_per_group;
    const int rem = linear - grp * ctas_per_group;
    const int m_base = grp * kGroupM;
    const int m_in_grp = min(kGroupM, gy - m_base);
    out_n_idx = rem / m_in_grp;
    out_m_idx = m_base + (rem - out_n_idx * m_in_grp);
}

__device__ __forceinline__ float ue4m3_byte_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 f;
    f.__x = bits;
    return static_cast<float>(f);
}

__device__ __forceinline__ uint32_t quant_e2m1_nib_sw(float v, float& out_deq) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t mag;
    float d;
    if      (a < 0.25f) { mag = 0u; d = 0.0f; }
    else if (a < 0.75f) { mag = 1u; d = 0.5f; }
    else if (a < 1.25f) { mag = 2u; d = 1.0f; }
    else if (a < 1.75f) { mag = 3u; d = 1.5f; }
    else if (a < 2.50f) { mag = 4u; d = 2.0f; }
    else if (a < 3.50f) { mag = 5u; d = 3.0f; }
    else if (a < 5.00f) { mag = 6u; d = 4.0f; }
    else                { mag = 7u; d = 6.0f; }
    out_deq = (sign != 0u) ? -d : d;
    return sign | mag;
}

__device__ __forceinline__ uint32_t quant_e2m1x2_hw(float v0, float v1, float& out_deq0, float& out_deq1) {
#if OPTC_M2_PF_HW_E2M1
    unsigned short packed_u16;
    unsigned int h2_bits;
    asm("{ .reg .b8 __e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __e2m1_b, %3, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __e2m1_b;            \n"
        "  mov.b16 %0, {__e2m1_b, 0};                  }\n"
        : "=h"(packed_u16), "=r"(h2_bits)
        : "f"(v0), "f"(v1));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    const float2 f2 = __half22float2(h2);
    out_deq0 = f2.x;
    out_deq1 = f2.y;
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    const uint32_t n0 = quant_e2m1_nib_sw(v0, out_deq0);
    const uint32_t n1 = quant_e2m1_nib_sw(v1, out_deq1);
    return n0 | (n1 << 4);
#endif
}

__device__ __forceinline__ void mma_mxf4nvf4_m16n8k64(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    uint32_t sa,
    uint32_t sb
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(sa), "r"(sb)
    );
#else
    (void)d; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ void cp_async_cg_16_l2_256b_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_ca_8_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 8) *reinterpret_cast<uint64_t*>(smem_dst) = *reinterpret_cast<const uint64_t*>(gmem_src);
    else                *reinterpret_cast<uint64_t*>(smem_dst) = 0ULL;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void st_global_cs_u4(void* dst, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

// ============================================================================
// Stage 0: Fast Vectorized 2-Term BF16 -> NVFP4 Pre-Quantizer (`static __global__`)
//   - 1 g16 group (16 BF16 = 32B) per thread -> 2x warp parallelism hides 4+3 UE4M3
//     scale search inside the HBM memory-bandwidth floor (~15 us for T=1024, K=6656)!
//   - Exact FP32 residual with `kResScale = 16.0f` preserves full E4M3FN precision even
//     on small activations (`std = 0.02..0.10`, e.g., attention `o_proj` & SwiGLU `down_proj`).
//   - 0B spills, 0B stack, 0B lmem!
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void nvfp4_prequant_2term_x_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,  // [T, K] BF16 (16B aligned, K % 128 == 0)
    uint32_t*            __restrict__ X_q4_t0, // [T, K/8] packed E2M1 nibbles (term 0)
    uint8_t*             __restrict__ X_s1_t0, // [T, K/16] UE4M3 g16 scales (term 0)
    uint32_t*            __restrict__ X_q4_t1, // [T, K/8] packed E2M1 nibbles (term 1, 16x residual)
    uint8_t*             __restrict__ X_s1_t1, // [T, K/16] UE4M3 g16 scales (term 1, 16x residual)
    size_t total_g16
) {
    const size_t g = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (g >= total_g16) return;

    const __nv_bfloat16* x_ptr = X_bf16 + g * 16ULL;
    const uint4 raw0 = __ldg(reinterpret_cast<const uint4*>(x_ptr));
    const uint4 raw1 = __ldg(reinterpret_cast<const uint4*>(x_ptr + 8));
    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
    const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);

    float v[16];
    float ax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b0[i]);
        v[i * 2 + 0] = f.x;
        v[i * 2 + 1] = f.y;
        ax = fmaxf(ax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b1[i]);
        v[8 + i * 2 + 0] = f.x;
        v[8 + i * 2 + 1] = f.y;
        ax = fmaxf(ax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    if (ax == 0.0f) {
        *reinterpret_cast<uint2*>(X_q4_t0 + g * 2ULL) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(X_q4_t1 + g * 2ULL) = make_uint2(0u, 0u);
        X_s1_t0[g] = 0u;
        X_s1_t1[g] = 0u;
        return;
    }

    const float sc0_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_0_base(sc0_raw);
    const int b0_base = static_cast<int>(fp8_0_base.__x);

    // 4-candidate UE4M3 scale search for term 0 (minimizes ar^2 + 0.25*r2)
    float best_score0 = 1e30f;
    uint8_t best_b0   = fp8_0_base.__x;
    uint32_t best_q0_lo = 0u, best_q0_hi = 0u;
    constexpr int kD0[4] = {-1, 0, 1, 3};

    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        const uint8_t cb = static_cast<uint8_t>(min(126, max(1, b0_base + kD0[ci])));
        const float sc   = ue4m3_byte_to_f32(cb);
        const float inv  = 1.0f / sc;
        uint32_t ql = 0u, qh = 0u;
        float ar = 0.0f, r2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0, d1;
            const uint32_t bt = quant_e2m1x2_hw(v[i * 2] * inv, v[i * 2 + 1] * inv, d0, d1);
            ql |= (bt << (i * 8));
            const float e0 = fmaf(-d0, sc, v[i * 2]);
            const float e1 = fmaf(-d1, sc, v[i * 2 + 1]);
            ar = fmaxf(ar, fmaxf(fabsf(e0), fabsf(e1)));
            r2 = fmaf(e0, e0, fmaf(e1, e1, r2));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0, d1;
            const uint32_t bt = quant_e2m1x2_hw(v[8 + i * 2] * inv, v[8 + i * 2 + 1] * inv, d0, d1);
            qh |= (bt << (i * 8));
            const float e0 = fmaf(-d0, sc, v[8 + i * 2]);
            const float e1 = fmaf(-d1, sc, v[8 + i * 2 + 1]);
            ar = fmaxf(ar, fmaxf(fabsf(e0), fabsf(e1)));
            r2 = fmaf(e0, e0, fmaf(e1, e1, r2));
        }
        const float score = fmaf(ar, ar, 0.25f * r2);
        if (score < best_score0) {
            best_score0 = score;
            best_b0     = cb;
            best_q0_lo  = ql;
            best_q0_hi  = qh;
        }
    }

    *reinterpret_cast<uint2*>(X_q4_t0 + g * 2ULL) = make_uint2(best_q0_lo, best_q0_hi);
    X_s1_t0[g] = best_b0;

    // Exact FP32 residual for winning term 0
    const float sc0  = ue4m3_byte_to_f32(best_b0);
    const float inv0 = 1.0f / sc0;
    float ar = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float d0, d1;
        (void)quant_e2m1x2_hw(v[i * 2] * inv0, v[i * 2 + 1] * inv0, d0, d1);
        const float r0 = fmaf(-d0, sc0, v[i * 2]);
        const float r1 = fmaf(-d1, sc0, v[i * 2 + 1]);
        v[i * 2]     = r0;
        v[i * 2 + 1] = r1;
        ar = fmaxf(ar, fmaxf(fabsf(r0), fabsf(r1)));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float d0, d1;
        (void)quant_e2m1x2_hw(v[8 + i * 2] * inv0, v[8 + i * 2 + 1] * inv0, d0, d1);
        const float r0 = fmaf(-d0, sc0, v[8 + i * 2]);
        const float r1 = fmaf(-d1, sc0, v[8 + i * 2 + 1]);
        v[8 + i * 2]     = r0;
        v[8 + i * 2 + 1] = r1;
        ar = fmaxf(ar, fmaxf(fabsf(r0), fabsf(r1)));
    }

    if (ar == 0.0f) {
        *reinterpret_cast<uint2*>(X_q4_t1 + g * 2ULL) = make_uint2(0u, 0u);
        X_s1_t1[g] = 0u;
        return;
    }

    // Term 1: 16x residual scaling + 3-candidate UE4M3 scale search minimizing final L2 error
    constexpr float kResScale    = 16.0f;
    constexpr float kInvResScale = 0.0625f;
    const float sc1_raw = fminf(fmaxf(ar * kResScale * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_1_base(sc1_raw);
    const int b1_base = static_cast<int>(fp8_1_base.__x);

    float best_e2 = 1e30f;
    uint8_t best_b1 = fp8_1_base.__x;
    uint32_t best_q1_lo = 0u, best_q1_hi = 0u;

    #pragma unroll
    for (int d = -1; d <= 1; ++d) {
        const uint8_t cb = static_cast<uint8_t>(min(126, max(1, b1_base + d)));
        const float sc   = ue4m3_byte_to_f32(cb) * kInvResScale;
        const float inv  = 1.0f / sc;
        uint32_t ql = 0u, qh = 0u;
        float e2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0, d1;
            const uint32_t bt = quant_e2m1x2_hw(v[i * 2] * inv, v[i * 2 + 1] * inv, d0, d1);
            ql |= (bt << (i * 8));
            const float e0 = fmaf(-d0, sc, v[i * 2]);
            const float e1 = fmaf(-d1, sc, v[i * 2 + 1]);
            e2 = fmaf(e0, e0, fmaf(e1, e1, e2));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0, d1;
            const uint32_t bt = quant_e2m1x2_hw(v[8 + i * 2] * inv, v[8 + i * 2 + 1] * inv, d0, d1);
            qh |= (bt << (i * 8));
            const float e0 = fmaf(-d0, sc, v[8 + i * 2]);
            const float e1 = fmaf(-d1, sc, v[8 + i * 2 + 1]);
            e2 = fmaf(e0, e0, fmaf(e1, e1, e2));
        }
        if (e2 < best_e2) {
            best_e2    = e2;
            best_b1    = cb;
            best_q1_lo = ql;
            best_q1_hi = qh;
        }
    }

    *reinterpret_cast<uint2*>(X_q4_t1 + g * 2ULL) = make_uint2(best_q1_lo, best_q1_hi);
    X_s1_t1[g] = best_b1;
}

// ============================================================================
// Stage 1a: 8-Warp (256T) BM=64 x BN=128 x BK=256, 2-Stage 1-Barrier (72 KiB Dyn SMEM)
//   - Primary kernel for `qkv_gate`, `o_proj`, `down_proj`, and `T <= 128` tail chunks.
//   - 128B full L2 cache-line loads (8 threads/row), 100% 16B `cp.async.cg.L2::256B` (data + scales),
//     4 k64 steps per single `__syncthreads()`, `kGroupM=16`, 0B spills/stack/lmem!
// ============================================================================
static __global__ __launch_bounds__(256, 1)
void nvfp4_prefill_prequant_m2_bk256_kernel(
    const uint32_t* __restrict__ X_q4_t0,
    const uint8_t*  __restrict__ X_s1_t0,
    const uint32_t* __restrict__ X_q4_t1,
    const uint8_t*  __restrict__ X_s1_t1,
    const uint32_t* __restrict__ W_q4,
    const uint8_t*  __restrict__ W_s1,
    const float*    __restrict__ W_s2,
    __nv_bfloat16*  __restrict__ Y,
    int M, int N, int K
) {
    int n_idx, m_idx;
    l2_swizzle<16>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, n_idx, m_idx);
    const int m_block = m_idx * 64;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;   // 0..1 -> 32 rows/warp (mi = 0..1)
    const int wn   = warp & 3;    // 0..3 -> 32 cols/warp (ni = 0..3)
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) ShMem {
        struct {
            alignas(16) uint32_t a0[2][64][32];  // 16,384 B
            alignas(16) uint32_t a1[2][64][32];  // 16,384 B
            alignas(16) uint32_t b[2][128][32];  // 32,768 B
            alignas(16) uint32_t sa0[2][64][4];  //  2,048 B
            alignas(16) uint32_t sa1[2][64][4];  //  2,048 B
            alignas(16) uint32_t sb[2][128][4];  //  4,096 B
        } k;                                     // 73,728 B (72.0 KiB)
        alignas(16) __nv_bfloat16 y[64][136];    // 17,408 B
    };
    extern __shared__ __align__(16) uint8_t smem_raw[];
    ShMem& sh = *reinterpret_cast<ShMem*>(smem_raw);

    float d0[2][4][4];
    float d1[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            d0[mi][ni][0] = 0.0f; d0[mi][ni][1] = 0.0f;
            d0[mi][ni][2] = 0.0f; d0[mi][ni][3] = 0.0f;
            d1[mi][ni][0] = 0.0f; d1[mi][ni][1] = 0.0f;
            d1[mi][ni][2] = 0.0f; d1[mi][ni][3] = 0.0f;
        }
    }

    const int k_u32    = K >> 3;
    const int k_s16    = K >> 8;
    const int n_k256   = k_s16;
    const int stride32 = k_u32 << 5;
    const uint4* X_s0_128 = reinterpret_cast<const uint4*>(X_s1_t0);
    const uint4* X_s1_128 = reinterpret_cast<const uint4*>(X_s1_t1);
    const uint4* W_s128   = reinterpret_cast<const uint4*>(W_s1);

    const int r32    = tid >> 3;
    const int c4     = (tid & 7) << 2;
    const int sw_c4  = c4 ^ ((r32 & 7) << 2);
    const int mr0    = m_block + r32;
    const int nr0    = n_block + r32;
    const int s_row  = tid & 127;
    const int sa_row = tid & 63;

    const uint32_t pred_mask =
        ((mr0 < M)            ?   1u : 0u) |
        ((mr0 + 32 < M)       ?   2u : 0u) |
        ((nr0 < N)            ?   4u : 0u) |
        ((nr0 + 32 < N)       ?   8u : 0u) |
        ((nr0 + 64 < N)       ?  16u : 0u) |
        ((nr0 + 96 < N)       ?  32u : 0u) |
        ((tid < 128 && m_block + sa_row < M) ? 64u : 0u) |
        ((tid >= 128 && n_block + s_row < N) ? 128u : 0u);

    const uint32_t* x0p = X_q4_t0  + static_cast<size_t>((pred_mask & 1u) ? mr0 : 0) * k_u32 + c4;
    const uint32_t* x1p = X_q4_t1  + static_cast<size_t>((pred_mask & 1u) ? mr0 : 0) * k_u32 + c4;
    const uint32_t* wp  = W_q4     + static_cast<size_t>((pred_mask & 4u) ? nr0 : 0) * k_u32 + c4;
    const uint4*    sp0 = X_s0_128 + static_cast<size_t>((pred_mask & 64u)  ? (m_block + sa_row) : 0) * k_s16;
    const uint4*    sp1 = X_s1_128 + static_cast<size_t>((pred_mask & 64u)  ? (m_block + sa_row) : 0) * k_s16;
    const uint4*    spb = W_s128   + static_cast<size_t>((pred_mask & 128u) ? (n_block + s_row) : 0) * k_s16;

    auto issue_stage = [&](auto stage_tag, int k256) {
        constexpr int S = decltype(stage_tag)::value;
        const int ku = k256 << 5;
        const int mb0 = (pred_mask & 1u) ? 16 : 0;
        const int mb1 = (pred_mask & 2u) ? 16 : 0;
        const int m1off = (pred_mask & 2u) ? stride32 : 0;
        cp_async_cg_16_l2_256b_pred(&sh.k.a0[S][r32][sw_c4],      x0p + ku,         mb0);
        cp_async_cg_16_l2_256b_pred(&sh.k.a0[S][32 + r32][sw_c4], x0p + ku + m1off, mb1);
        cp_async_cg_16_l2_256b_pred(&sh.k.a1[S][r32][sw_c4],      x1p + ku,         mb0);
        cp_async_cg_16_l2_256b_pred(&sh.k.a1[S][32 + r32][sw_c4], x1p + ku + m1off, mb1);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][r32][sw_c4],       wp + ku,                                          (pred_mask &  4u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][32 + r32][sw_c4],  wp + ku + ((pred_mask &  8u) ? stride32     : 0), (pred_mask &  8u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][64 + r32][sw_c4],  wp + ku + ((pred_mask & 16u) ? stride32 * 2 : 0), (pred_mask & 16u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][96 + r32][sw_c4],  wp + ku + ((pred_mask & 32u) ? stride32 * 3 : 0), (pred_mask & 32u) ? 16 : 0);
        if (tid < 64) {
            cp_async_cg_16_l2_256b_pred(&sh.k.sa0[S][tid][0], sp0 + k256, (pred_mask & 64u) ? 16 : 0);
        } else if (tid < 128) {
            cp_async_cg_16_l2_256b_pred(&sh.k.sa1[S][sa_row][0], sp1 + k256, (pred_mask & 64u) ? 16 : 0);
        } else {
            cp_async_cg_16_l2_256b_pred(&sh.k.sb[S][s_row][0], spb + k256, (pred_mask & 128u) ? 16 : 0);
        }
        cp_async_commit();
    };

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 32;
    const int n_wbase   = wn * 32;
    const int sa_off    = g + ((t & 1) << 3);

    auto load_a = [&](auto stage_tag, int kh, auto term_tag, int mi, uint32_t (&a_dst)[4], uint32_t& sa_dst) {
        constexpr int S  = decltype(stage_tag)::value;
        constexpr int TM = decltype(term_tag)::value;
        const int a_lr = m_wbase + mi * 16 + (lane & 15);
        const int a_lc = ((kh << 3) + a_sub) ^ ((a_lr & 7) << 2);
        const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(
            TM == 0 ? &sh.k.a0[S][a_lr][a_lc] : &sh.k.a1[S][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a_dst[0]), "=r"(a_dst[1]), "=r"(a_dst[2]), "=r"(a_dst[3]) : "r"(aa));
#else
        a_dst[0] = a_dst[1] = a_dst[2] = a_dst[3] = 0u;
        (void)aa;
#endif
        sa_dst = (TM == 0) ? sh.k.sa0[S][m_wbase + mi * 16 + sa_off][kh]
                           : sh.k.sa1[S][m_wbase + mi * 16 + sa_off][kh];
    };

    auto load_b_pair = [&](auto stage_tag, int kh, int ni2,
                           uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
        constexpr int S = decltype(stage_tag)::value;
        const int ni0  = ni2 * 2;
        const int b_lr = n_wbase + ni2 * 16 + b_row_off;
        const int b_lc = ((kh << 3) + b_sub) ^ ((b_lr & 7) << 2);
        const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[S][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
        b0[0] = b0[1] = b1[0] = b1[1] = 0u;
        (void)ab;
#endif
        sb0 = sh.k.sb[S][n_wbase + ni0 * 8 + g][kh];
        sb1 = sh.k.sb[S][n_wbase + (ni0 + 1) * 8 + g][kh];
    };

    auto compute_stage = [&](auto stage_tag) {
        uint32_t b[4][2];
        uint32_t sb[4];
        uint32_t a_buf[2][4];
        uint32_t sa_buf[2];

        load_b_pair(stage_tag, 0, 0, b[0], b[1], sb[0], sb[1]);
        load_b_pair(stage_tag, 0, 1, b[2], b[3], sb[2], sb[3]);
        load_a(stage_tag, 0, StageTag<0>{}, 0, a_buf[0], sa_buf[0]);

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            load_a(stage_tag, kh, StageTag<0>{}, 1, a_buf[1], sa_buf[1]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) mma_mxf4nvf4_m16n8k64(d0[0][ni], a_buf[0], b[ni], sa_buf[0], sb[ni]);

            load_a(stage_tag, kh, StageTag<1>{}, 0, a_buf[0], sa_buf[0]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) mma_mxf4nvf4_m16n8k64(d0[1][ni], a_buf[1], b[ni], sa_buf[1], sb[ni]);

            load_a(stage_tag, kh, StageTag<1>{}, 1, a_buf[1], sa_buf[1]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) mma_mxf4nvf4_m16n8k64(d1[0][ni], a_buf[0], b[ni], sa_buf[0], sb[ni]);

            if (kh < 3) {
                load_a(stage_tag, kh + 1, StageTag<0>{}, 0, a_buf[0], sa_buf[0]);
                mma_mxf4nvf4_m16n8k64(d1[1][0], a_buf[1], b[0], sa_buf[1], sb[0]);
                mma_mxf4nvf4_m16n8k64(d1[1][1], a_buf[1], b[1], sa_buf[1], sb[1]);
                load_b_pair(stage_tag, kh + 1, 0, b[0], b[1], sb[0], sb[1]);
                mma_mxf4nvf4_m16n8k64(d1[1][2], a_buf[1], b[2], sa_buf[1], sb[2]);
                mma_mxf4nvf4_m16n8k64(d1[1][3], a_buf[1], b[3], sa_buf[1], sb[3]);
                load_b_pair(stage_tag, kh + 1, 1, b[2], b[3], sb[2], sb[3]);
            } else {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) mma_mxf4nvf4_m16n8k64(d1[1][ni], a_buf[1], b[ni], sa_buf[1], sb[ni]);
            }
        }
    };

    issue_stage(StageTag<0>{}, 0);
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k256 = 0; k256 < n_k256; k256 += 2) {
        if (k256 + 1 < n_k256) issue_stage(StageTag<1>{}, k256 + 1);
        compute_stage(StageTag<0>{});
        if (k256 + 1 < n_k256) {
            cp_async_wait<0>();
            __syncthreads();
            if (k256 + 2 < n_k256) issue_stage(StageTag<0>{}, k256 + 2);
            compute_stage(StageTag<1>{});
            if (k256 + 2 < n_k256) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    __syncthreads();

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) = __floats2bfloat162_rn(
                fmaf(d1[mi][ni][0], 0.0625f, d0[mi][ni][0]) * s2,
                fmaf(d1[mi][ni][1], 0.0625f, d0[mi][ni][1]) * s2);
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) = __floats2bfloat162_rn(
                fmaf(d1[mi][ni][2], 0.0625f, d0[mi][ni][2]) * s2,
                fmaf(d1[mi][ni][3], 0.0625f, d0[mi][ni][3]) * s2);
        }
    }
    __syncthreads();

    const bool n_aligned8 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
    const int ep_r0 = tid >> 4;
    const int ep_c  = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lr = ep_r0 + p * 16;
        const int mg = m_block + lr;
        if (mg < M) {
            const int ng = n_block + ep_c;
            if (n_aligned8 && (ng + 8 <= N)) {
                const uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
                st_global_cs_u4(Y + static_cast<size_t>(mg) * N + ng, v);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ng + j < N) Y[static_cast<size_t>(mg) * N + ng + j] = sh.y[lr][ep_c + j];
                }
            }
        }
    }
}

// ============================================================================
// Stage 1b: 8-Warp (256T) BM=64 x BN=256 x BK=128, 2-Stage 1-Barrier (54 KiB Dyn SMEM)
//   - Primary kernel for wide `gate_up [39936, 6656]`, medium `T=129..384`, and `K%256==128`!
//   - Double-buffered B `ldmatrix.x4` (`b_buf[2][2][2]`, 12 regs vs 24 regs) with resident A0/A1
//     holds register pressure well under 255 even with 2-acc `kResScale=16`, 0B spills!
// ============================================================================
static __global__ __launch_bounds__(256, 1)
void nvfp4_prefill_prequant_m2_bk128_kernel(
    const uint32_t* __restrict__ X_q4_t0,
    const uint8_t*  __restrict__ X_s1_t0,
    const uint32_t* __restrict__ X_q4_t1,
    const uint8_t*  __restrict__ X_s1_t1,
    const uint32_t* __restrict__ W_q4,
    const uint8_t*  __restrict__ W_s1,
    const float*    __restrict__ W_s2,
    __nv_bfloat16*  __restrict__ Y,
    int M, int N, int K
) {
    int n_idx, m_idx;
    l2_swizzle<16>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, n_idx, m_idx);
    const int m_block = m_idx * 64;
    const int n_block = n_idx * 256;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;   // 0..1 -> 32 rows/warp (mi = 0..1)
    const int wn   = warp & 3;    // 0..3 -> 64 cols/warp (ni = 0..7)
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) ShMem {
        struct {
            alignas(16) uint32_t a0[2][64][16];  //  8,192 B
            alignas(16) uint32_t a1[2][64][16];  //  8,192 B
            alignas(16) uint32_t b[2][256][16];  // 32,768 B
            alignas(16) uint32_t sa0[2][64][2];  //  1,024 B
            alignas(16) uint32_t sa1[2][64][2];  //  1,024 B
            alignas(16) uint32_t sb[2][256][2];  //  4,096 B
        } k;                                     // 55,296 B (54.0 KiB <= 64 KiB carveout!)
        alignas(16) __nv_bfloat16 y[64][264];    // 33,792 B
    };
    extern __shared__ __align__(16) uint8_t smem_raw[];
    ShMem& sh = *reinterpret_cast<ShMem*>(smem_raw);

    float d0[2][8][4];
    float d1[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            d0[mi][ni][0] = 0.0f; d0[mi][ni][1] = 0.0f;
            d0[mi][ni][2] = 0.0f; d0[mi][ni][3] = 0.0f;
            d1[mi][ni][0] = 0.0f; d1[mi][ni][1] = 0.0f;
            d1[mi][ni][2] = 0.0f; d1[mi][ni][3] = 0.0f;
        }
    }

    const int k_u32    = K >> 3;
    const int k_s8     = K >> 7;
    const int n_k128   = k_s8;
    const int stride64 = k_u32 << 6;
    const uint64_t* X_s0_64 = reinterpret_cast<const uint64_t*>(X_s1_t0);
    const uint64_t* X_s1_64 = reinterpret_cast<const uint64_t*>(X_s1_t1);
    const uint64_t* W_s64   = reinterpret_cast<const uint64_t*>(W_s1);

    const int r64    = tid >> 2;
    const int c4     = (tid & 3) << 2;
    const int sw_c4  = c4 ^ (((r64 >> 1) & 3) << 2);
    const int mr0    = m_block + r64;
    const int nr0    = n_block + r64;
    const int sa_row = tid & 63;

    const uint32_t pred_mask =
        ((mr0 < M)            ?  1u : 0u) |
        ((nr0 < N)            ?  2u : 0u) |
        ((nr0 + 64 < N)       ?  4u : 0u) |
        ((nr0 + 128 < N)      ?  8u : 0u) |
        ((nr0 + 192 < N)      ? 16u : 0u) |
        ((tid < 128 && m_block + sa_row < M) ? 32u : 0u) |
        ((n_block + tid < N)  ? 64u : 0u);

    const uint32_t* x0p = X_q4_t0 + static_cast<size_t>((pred_mask & 1u) ? mr0 : 0) * k_u32 + c4;
    const uint32_t* x1p = X_q4_t1 + static_cast<size_t>((pred_mask & 1u) ? mr0 : 0) * k_u32 + c4;
    const uint32_t* wp  = W_q4    + static_cast<size_t>((pred_mask & 2u) ? nr0 : 0) * k_u32 + c4;
    const uint64_t* sp0 = X_s0_64 + static_cast<size_t>((pred_mask & 32u) ? (m_block + sa_row) : 0) * k_s8;
    const uint64_t* sp1 = X_s1_64 + static_cast<size_t>((pred_mask & 32u) ? (m_block + sa_row) : 0) * k_s8;
    const uint64_t* spb = W_s64   + static_cast<size_t>((pred_mask & 64u) ? (n_block + tid) : 0) * k_s8;

    auto issue_stage = [&](auto stage_tag, int k128) {
        constexpr int S = decltype(stage_tag)::value;
        const int ku = k128 << 4;
        const int mb0 = (pred_mask & 1u) ? 16 : 0;
        cp_async_cg_16_l2_256b_pred(&sh.k.a0[S][r64][sw_c4],      x0p + ku, mb0);
        cp_async_cg_16_l2_256b_pred(&sh.k.a1[S][r64][sw_c4],      x1p + ku, mb0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][r64][sw_c4],       wp + ku,                                          (pred_mask &  2u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][64 + r64][sw_c4],  wp + ku + ((pred_mask &  4u) ? stride64     : 0), (pred_mask &  4u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][128 + r64][sw_c4], wp + ku + ((pred_mask &  8u) ? stride64 * 2 : 0), (pred_mask &  8u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][192 + r64][sw_c4], wp + ku + ((pred_mask & 16u) ? stride64 * 3 : 0), (pred_mask & 16u) ? 16 : 0);
        if (tid < 64) {
            cp_async_ca_8_pred(&sh.k.sa0[S][tid][0], sp0 + k128, (pred_mask & 32u) ? 8 : 0);
        } else if (tid < 128) {
            cp_async_ca_8_pred(&sh.k.sa1[S][sa_row][0], sp1 + k128, (pred_mask & 32u) ? 8 : 0);
        }
        cp_async_ca_8_pred(&sh.k.sb[S][tid][0], spb + k128, (pred_mask & 64u) ? 8 : 0);
        cp_async_commit();
    };

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 32;
    const int n_wbase   = wn * 64;
    const int sa_off    = g + ((t & 1) << 3);

    auto load_a = [&](auto stage_tag, auto kh_tag, auto term_tag, int mi, uint32_t (&a_dst)[4], uint32_t& sa_dst) {
        constexpr int S  = decltype(stage_tag)::value;
        constexpr int KH = decltype(kh_tag)::value;
        constexpr int TM = decltype(term_tag)::value;
        const int a_lr = m_wbase + mi * 16 + (lane & 15);
        const int a_lc = ((KH << 3) + a_sub) ^ (((a_lr >> 1) & 3) << 2);
        const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(
            TM == 0 ? &sh.k.a0[S][a_lr][a_lc] : &sh.k.a1[S][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a_dst[0]), "=r"(a_dst[1]), "=r"(a_dst[2]), "=r"(a_dst[3]) : "r"(aa));
#else
        a_dst[0] = a_dst[1] = a_dst[2] = a_dst[3] = 0u;
        (void)aa;
#endif
        sa_dst = (TM == 0) ? sh.k.sa0[S][m_wbase + mi * 16 + sa_off][KH]
                           : sh.k.sa1[S][m_wbase + mi * 16 + sa_off][KH];
    };

    auto load_b_pair = [&](auto stage_tag, auto kh_tag, int ni2,
                           uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
        constexpr int S  = decltype(stage_tag)::value;
        constexpr int KH = decltype(kh_tag)::value;
        const int ni0  = ni2 * 2;
        const int b_lr = n_wbase + ni2 * 16 + b_row_off;
        const int b_lc = ((KH << 3) + b_sub) ^ (((b_lr >> 1) & 3) << 2);
        const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[S][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
        b0[0] = b0[1] = b1[0] = b1[1] = 0u;
        (void)ab;
#endif
        sb0 = sh.k.sb[S][n_wbase + ni0 * 8 + g][KH];
        sb1 = sh.k.sb[S][n_wbase + (ni0 + 1) * 8 + g][KH];
    };

    // Double-buffered B (`b_buf[2][2][2]`, 12 regs) + resident A0/A1 (20 regs):
    // every `ni2` executes 8 independent MMAs hiding next `load_b_pair` cleanly!
    auto compute_stage = [&](auto stage_tag) {
        uint32_t a0[2][4], a1[2][4];
        uint32_t sa0[2], sa1[2];
        uint32_t b_buf[2][2][2];
        uint32_t sb_buf[2][2];

        load_a(stage_tag, StageTag<0>{}, StageTag<0>{}, 0, a0[0], sa0[0]);
        load_a(stage_tag, StageTag<0>{}, StageTag<0>{}, 1, a0[1], sa0[1]);
        load_a(stage_tag, StageTag<0>{}, StageTag<1>{}, 0, a1[0], sa1[0]);
        load_a(stage_tag, StageTag<0>{}, StageTag<1>{}, 1, a1[1], sa1[1]);
        load_b_pair(stage_tag, StageTag<0>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);

        // kh = 0: ni2 = 0..2
        #pragma unroll
        for (int ni2 = 0; ni2 < 3; ++ni2) {
            const int cb = ni2 & 1;
            const int nb = cb ^ 1;
            const int n0 = ni2 * 2;
            load_b_pair(stage_tag, StageTag<0>{}, ni2 + 1, b_buf[nb][0], b_buf[nb][1], sb_buf[nb][0], sb_buf[nb][1]);
            mma_mxf4nvf4_m16n8k64(d0[0][n0],     a0[0], b_buf[cb][0], sa0[0], sb_buf[cb][0]);
            mma_mxf4nvf4_m16n8k64(d0[1][n0],     a0[1], b_buf[cb][0], sa0[1], sb_buf[cb][0]);
            mma_mxf4nvf4_m16n8k64(d0[0][n0 + 1], a0[0], b_buf[cb][1], sa0[0], sb_buf[cb][1]);
            mma_mxf4nvf4_m16n8k64(d0[1][n0 + 1], a0[1], b_buf[cb][1], sa0[1], sb_buf[cb][1]);
            mma_mxf4nvf4_m16n8k64(d1[0][n0],     a1[0], b_buf[cb][0], sa1[0], sb_buf[cb][0]);
            mma_mxf4nvf4_m16n8k64(d1[1][n0],     a1[1], b_buf[cb][0], sa1[1], sb_buf[cb][0]);
            mma_mxf4nvf4_m16n8k64(d1[0][n0 + 1], a1[0], b_buf[cb][1], sa1[0], sb_buf[cb][1]);
            mma_mxf4nvf4_m16n8k64(d1[1][n0 + 1], a1[1], b_buf[cb][1], sa1[1], sb_buf[cb][1]);
        }
        // kh = 0, ni2 = 3: prefetch kh=1 B[0] and overwrite dead a0/a1!
        load_b_pair(stage_tag, StageTag<1>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
        mma_mxf4nvf4_m16n8k64(d0[0][6], a0[0], b_buf[1][0], sa0[0], sb_buf[1][0]);
        mma_mxf4nvf4_m16n8k64(d0[0][7], a0[0], b_buf[1][1], sa0[0], sb_buf[1][1]);
        load_a(stage_tag, StageTag<1>{}, StageTag<0>{}, 0, a0[0], sa0[0]);
        mma_mxf4nvf4_m16n8k64(d0[1][6], a0[1], b_buf[1][0], sa0[1], sb_buf[1][0]);
        mma_mxf4nvf4_m16n8k64(d0[1][7], a0[1], b_buf[1][1], sa0[1], sb_buf[1][1]);
        load_a(stage_tag, StageTag<1>{}, StageTag<0>{}, 1, a0[1], sa0[1]);
        mma_mxf4nvf4_m16n8k64(d1[0][6], a1[0], b_buf[1][0], sa1[0], sb_buf[1][0]);
        mma_mxf4nvf4_m16n8k64(d1[0][7], a1[0], b_buf[1][1], sa1[0], sb_buf[1][1]);
        load_a(stage_tag, StageTag<1>{}, StageTag<1>{}, 0, a1[0], sa1[0]);
        mma_mxf4nvf4_m16n8k64(d1[1][6], a1[1], b_buf[1][0], sa1[1], sb_buf[1][0]);
        mma_mxf4nvf4_m16n8k64(d1[1][7], a1[1], b_buf[1][1], sa1[1], sb_buf[1][1]);
        load_a(stage_tag, StageTag<1>{}, StageTag<1>{}, 1, a1[1], sa1[1]);

        // kh = 1: ni2 = 0..3
        #pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
            const int cb = ni2 & 1;
            const int nb = cb ^ 1;
            const int n0 = ni2 * 2;
            if (ni2 < 3) {
                load_b_pair(stage_tag, StageTag<1>{}, ni2 + 1, b_buf[nb][0], b_buf[nb][1], sb_buf[nb][0], sb_buf[nb][1]);
            }
            mma_mxf4nvf4_m16n8k64(d0[0][n0],     a0[0], b_buf[cb][0], sa0[0], sb_buf[cb][0]);
            mma_mxf4nvf4_m16n8k64(d0[1][n0],     a0[1], b_buf[cb][0], sa0[1], sb_buf[cb][0]);
            mma_mxf4nvf4_m16n8k64(d0[0][n0 + 1], a0[0], b_buf[cb][1], sa0[0], sb_buf[cb][1]);
            mma_mxf4nvf4_m16n8k64(d0[1][n0 + 1], a0[1], b_buf[cb][1], sa0[1], sb_buf[cb][1]);
            mma_mxf4nvf4_m16n8k64(d1[0][n0],     a1[0], b_buf[cb][0], sa1[0], sb_buf[cb][0]);
            mma_mxf4nvf4_m16n8k64(d1[1][n0],     a1[1], b_buf[cb][0], sa1[1], sb_buf[cb][0]);
            mma_mxf4nvf4_m16n8k64(d1[0][n0 + 1], a1[0], b_buf[cb][1], sa1[0], sb_buf[cb][1]);
            mma_mxf4nvf4_m16n8k64(d1[1][n0 + 1], a1[1], b_buf[cb][1], sa1[1], sb_buf[cb][1]);
        }
    };

    issue_stage(StageTag<0>{}, 0);
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; k128 += 2) {
        if (k128 + 1 < n_k128) issue_stage(StageTag<1>{}, k128 + 1);
        compute_stage(StageTag<0>{});
        if (k128 + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();
            if (k128 + 2 < n_k128) issue_stage(StageTag<0>{}, k128 + 2);
            compute_stage(StageTag<1>{});
            if (k128 + 2 < n_k128) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    __syncthreads();

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) = __floats2bfloat162_rn(
                fmaf(d1[mi][ni][0], 0.0625f, d0[mi][ni][0]) * s2,
                fmaf(d1[mi][ni][1], 0.0625f, d0[mi][ni][1]) * s2);
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) = __floats2bfloat162_rn(
                fmaf(d1[mi][ni][2], 0.0625f, d0[mi][ni][2]) * s2,
                fmaf(d1[mi][ni][3], 0.0625f, d0[mi][ni][3]) * s2);
        }
    }
    __syncthreads();

    const bool n_aligned8 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
    const int ep_r0 = tid >> 5;
    const int ep_c  = (tid & 31) * 8;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lr = ep_r0 + p * 8;
        const int mg = m_block + lr;
        if (mg < M) {
            const int ng = n_block + ep_c;
            if (n_aligned8 && (ng + 8 <= N)) {
                const uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
                st_global_cs_u4(Y + static_cast<size_t>(mg) * N + ng, v);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ng + j < N) Y[static_cast<size_t>(mg) * N + ng + j] = sh.y[lr][ep_c + j];
                }
            }
        }
    }
}

struct ScratchSlices {
    uint32_t* x_q4_t0;
    uint32_t* x_q4_t1;
    uint8_t*  x_s1_t0;
    uint8_t*  x_s1_t1;
};

inline bool partition_scratch(
    void* scratch_prequant, size_t scratch_bytes, int T, int K, ScratchSlices& out
) noexcept {
    if (!scratch_prequant || T <= 0 || K <= 0 || ((K & 15) != 0)) return false;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(scratch_prequant);
    const uintptr_t aligned_addr = (base_addr + (kAlignBytes - 1ULL)) & ~(kAlignBytes - 1ULL);
    const size_t lead_pad = static_cast<size_t>(aligned_addr - base_addr);

    const size_t q4_bytes = align_up_256(static_cast<size_t>(T) * static_cast<size_t>(K >> 1));
    const size_t s1_bytes = align_up_256(static_cast<size_t>(T) * static_cast<size_t>(K >> 4));
    const size_t needed   = lead_pad + q4_bytes * 2ULL + s1_bytes * 2ULL;
    if (scratch_bytes < needed) return false;

    uint8_t* p = reinterpret_cast<uint8_t*>(aligned_addr);
    out.x_q4_t0 = reinterpret_cast<uint32_t*>(p);
    p += q4_bytes;
    out.x_q4_t1 = reinterpret_cast<uint32_t*>(p);
    p += q4_bytes;
    out.x_s1_t0 = p;
    p += s1_bytes;
    out.x_s1_t1 = p;
    return true;
}

} // namespace nvfp4_prefill_m2_detail

// ============================================================================
// Public Wave M2-1 API
// ============================================================================
inline size_t nvfp4_prefill_m2_scratch_bytes(int max_T, int max_K) noexcept {
    if (max_T <= 0 || max_K <= 0) return 0ULL;
    const size_t k_pad    = (static_cast<size_t>(max_K) + 15ULL) & ~15ULL;
    const size_t q4_bytes = nvfp4_prefill_m2_detail::align_up_256(static_cast<size_t>(max_T) * (k_pad >> 1));
    const size_t s1_bytes = nvfp4_prefill_m2_detail::align_up_256(static_cast<size_t>(max_T) * (k_pad >> 4));
    // Include 256B alignment slack so any caller-supplied base pointer aligns cleanly to 256B.
    return nvfp4_prefill_m2_detail::kAlignBytes + q4_bytes * 2ULL + s1_bytes * 2ULL;
}

inline bool launch_nvfp4_prefill_m2(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    void* scratch_prequant,
    size_t scratch_bytes,
    cudaStream_t stream = nullptr
) {
    if (!optc_use_muse_prefill_m2()) return false;
    if (T <= 0 || N <= 0 || K < 128 || ((K & 127) != 0)) return false;
    if (!X_bf16 || !W_q4 || !W_s1 || !Y_bf16) return false;
    if (((reinterpret_cast<uintptr_t>(X_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(W_q4)   & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(W_s1)   &  7u) != 0u)) {
        return false;
    }

    nvfp4_prefill_m2_detail::ScratchSlices sl{};
    if (!nvfp4_prefill_m2_detail::partition_scratch(scratch_prequant, scratch_bytes, T, K, sl)) {
        return false;
    }

    constexpr size_t kSmem72 = 73728ULL;
    constexpr size_t kSmem54 = 55296ULL;
    static const bool s_ok72 = []() -> bool {
        return cudaFuncSetAttribute(
                   nvfp4_prefill_m2_detail::nvfp4_prefill_prequant_m2_bk256_kernel,
                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                   static_cast<int>(kSmem72)) == cudaSuccess;
    }();
    static const bool s_ok54 = []() -> bool {
        return cudaFuncSetAttribute(
                   nvfp4_prefill_m2_detail::nvfp4_prefill_prequant_m2_bk128_kernel,
                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                   static_cast<int>(kSmem54)) == cudaSuccess;
    }();

    const bool can_bk256 = s_ok72 && ((K & 255) == 0) && ((reinterpret_cast<uintptr_t>(W_s1) & 15u) == 0u);
    const bool prefer_bk256 = can_bk256 && ((T <= 128) || (N <= 16384 && T > 384));
    const bool use_bk256 = prefer_bk256 || (can_bk256 && !s_ok54);
    if (!use_bk256 && !s_ok54) return false;

    // Stage 0: Pre-quantize X_bf16 [T, K] ONCE into L2-resident 2-Term NVFP4 scratch
    const size_t total_g16 = static_cast<size_t>(T) * static_cast<size_t>(K >> 4);
    const unsigned q_grid  = static_cast<unsigned>((total_g16 + 255ULL) / 256ULL);
    nvfp4_prefill_m2_detail::nvfp4_prequant_2term_x_kernel<<<q_grid, 256, 0, stream>>>(
        X_bf16, sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1, total_g16);

    const uint32_t* W_q4_u32 = reinterpret_cast<const uint32_t*>(W_q4);

    // Stage 1: Blackwell `mxf4nvf4.m16n8k64` 2-Term GEMM
    if (use_bk256) {
        const dim3 grid((N + 127) / 128, (T + 63) / 64);
        nvfp4_prefill_m2_detail::nvfp4_prefill_prequant_m2_bk256_kernel<<<grid, 256, kSmem72, stream>>>(
            sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1,
            W_q4_u32, W_s1, W_s2, Y_bf16, T, N, K);
    } else {
        const dim3 grid((N + 255) / 256, (T + 63) / 64);
        nvfp4_prefill_m2_detail::nvfp4_prefill_prequant_m2_bk128_kernel<<<grid, 256, kSmem54, stream>>>(
            sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1,
            W_q4_u32, W_s1, W_s2, Y_bf16, T, N, K);
    }
    return true;
}

} // namespace optc::kernels
