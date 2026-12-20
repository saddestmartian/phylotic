#pragma once
// Wave M4-1a & M4-1b: Blackwell `sm_120a` 32B-Scale 2-Term NVFP4 Prefill TC GEMM & Fused Prequant
//
// M4-1a (`OPTC_MUSE_PREFILL_M4=1`, default ON):
//   - Eliminates Blackwell 32-byte L2 cache sector scale overfetch (`M2 bk128` 8B = 4x overfetch,
//     `M2 bk256` 16B = 2x overfetch) via 32B quad-step (`BM=64xBN=256xBK=128`, 72 KiB SMEM) and
//     32B double-step (`BM=64xBN=128xBK=256`, 80 KiB SMEM) `cp.async.cg.L2::256B` scale prefetches!
//   - Deterministic 2-kernel Split-K (FP32 partials + vectorized reduce) for deep-K (`down_proj`)
//     and small-T (`T <= 128`, `T = 256`) wave-tail occupancy, with seamless M2-sized scratch fallback.
//   - 100% compatible with Wave M2 2-Term NVFP4 prequant scratch layout (`X_q4_t0, X_s1_t0, X_q4_t1, X_s1_t1`).
//   - 0B stack/spill/lmem on EVERY kernel; zero `L2::cache_hint` (hazard-free SASS on CUDA 13.2).
//
// M4-1b (`OPTC_MUSE_FUSED_PREQUANT=1`, default ON):
//   - `launch_post_norm_res_pre_norm_prequant_m4(...)`: single-pass post_norm + residual + pre_norm
//     that directly emits 2-Term NVFP4 `(X_q4_t0, X_s1_t0, X_q4_t1, X_s1_t1)` into `prequant_scratch`
//     (and skips BF16 `X_next` write when `X_next == nullptr`), with optional dense or strided DFlash-2 tap.
//   - `launch_swiglu_packed_prequant_m4(...)`: single-pass `silu(gate) * up` that directly emits
//     2-Term NVFP4 into `prequant_scratch` (and skips BF16 `out` write when `out == nullptr`).
//   - `launch_nvfp4_prefill_m4_from_prequant(...)`: skips Stage 0 `nvfp4_prequant_2term_x` when
//     `prequant_scratch` was already populated by M4-1b.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace optc::kernels {

// ============================================================================
// Runtime Feature Switches (cached once per process, CUDA-Graph safe, default ON)
// ============================================================================
namespace nvfp4_prefill_m4_detail {

inline std::atomic<int>& prefill_m4_override() {
    static std::atomic<int> v{-1}; // -1 = unset (read env once), 0 = off, 1 = on
    return v;
}

inline std::atomic<int>& fused_prequant_override() {
    static std::atomic<int> v{-1};
    return v;
}

inline bool parse_env_default_on(const char* name) {
    const char* s = std::getenv(name);
    if (!s || !*s) return true;
    return !(s[0] == '0' || s[0] == 'f' || s[0] == 'F' || s[0] == 'n' || s[0] == 'N');
}

} // namespace nvfp4_prefill_m4_detail

inline bool optc_use_muse_prefill_m4() {
    const int ov = nvfp4_prefill_m4_detail::prefill_m4_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_val = nvfp4_prefill_m4_detail::parse_env_default_on("OPTC_MUSE_PREFILL_M4");
    return env_val;
}

inline void optc_set_muse_prefill_m4(bool enabled) {
    nvfp4_prefill_m4_detail::prefill_m4_override().store(enabled ? 1 : 0, std::memory_order_relaxed);
}

inline bool optc_use_muse_fused_prequant() {
    const int ov = nvfp4_prefill_m4_detail::fused_prequant_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_val = nvfp4_prefill_m4_detail::parse_env_default_on("OPTC_MUSE_FUSED_PREQUANT");
    return env_val;
}

inline void optc_set_muse_fused_prequant(bool enabled) {
    nvfp4_prefill_m4_detail::fused_prequant_override().store(enabled ? 1 : 0, std::memory_order_relaxed);
}

// ============================================================================
// Scratch Sizing & Partitioning
// ============================================================================
namespace nvfp4_prefill_m4_detail {

constexpr size_t kAlign256 = 256ULL;

__host__ __device__ __forceinline__ size_t align_up_256(size_t n) {
    return (n + kAlign256 - 1ULL) & ~(kAlign256 - 1ULL);
}

struct ScratchSlices {
    uint32_t* x_q4_t0         = nullptr; // [T, K/8] uint32 (packed E2M1 nibbles)
    uint8_t*  x_s1_t0         = nullptr; // [T, K/16] UE4M3 scales
    uint32_t* x_q4_t1         = nullptr; // [T, K/8] uint32 (residual term)
    uint8_t*  x_s1_t1         = nullptr; // [T, K/16] UE4M3 scales
    float*    splitk_partials = nullptr; // optional [SK, T, N] FP32 workspace
    size_t    splitk_bytes    = 0ULL;
};

inline size_t prequant_only_bytes(int max_T, int max_K) {
    if (max_T <= 0 || max_K <= 0) return 0ULL;
    const size_t q4_bytes = align_up_256(static_cast<size_t>(max_T) * (static_cast<size_t>(max_K) / 2ULL));
    const size_t s1_bytes = align_up_256(static_cast<size_t>(max_T) * (static_cast<size_t>(max_K) / 16ULL));
    return 2ULL * q4_bytes + 2ULL * s1_bytes + kAlign256;
}

inline bool partition_scratch(void* scratch, size_t scratch_bytes, int T, int K, ScratchSlices& out) {
    if (scratch == nullptr || T <= 0 || K <= 0 || (K & 15) != 0) return false;
    const uintptr_t raw     = reinterpret_cast<uintptr_t>(scratch);
    const uintptr_t aligned = (raw + kAlign256 - 1ULL) & ~(kAlign256 - 1ULL);
    const size_t    pad     = static_cast<size_t>(aligned - raw);
    if (pad >= scratch_bytes) return false;

    const size_t q4_bytes = align_up_256(static_cast<size_t>(T) * (static_cast<size_t>(K) / 2ULL));
    const size_t s1_bytes = align_up_256(static_cast<size_t>(T) * (static_cast<size_t>(K) / 16ULL));
    const size_t pq_need  = 2ULL * q4_bytes + 2ULL * s1_bytes;
    if (pad + pq_need > scratch_bytes) return false;

    uint8_t* p = reinterpret_cast<uint8_t*>(aligned);
    out.x_q4_t0 = reinterpret_cast<uint32_t*>(p); p += q4_bytes;
    out.x_s1_t0 = p;                              p += s1_bytes;
    out.x_q4_t1 = reinterpret_cast<uint32_t*>(p); p += q4_bytes;
    out.x_s1_t1 = p;                              p += s1_bytes;

    const size_t rem = scratch_bytes - (pad + pq_need);
    out.splitk_partials = (rem >= kAlign256) ? reinterpret_cast<float*>(p) : nullptr;
    out.splitk_bytes    = (rem >= kAlign256) ? rem : 0ULL;
    return true;
}

// ============================================================================
// Low-Level PTX Helpers (Blackwell sm_120a, zero L2::cache_hint)
// ============================================================================
template <int V>
struct StageTag {
    static constexpr int value = V;
};

__device__ __forceinline__ void cp_async_cg_16_l2_256b_pred(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_ca_8_pred(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_PENDING>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_PENDING) : "memory");
}

__device__ __forceinline__ void st_global_cs_u4(void* ptr, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

template <uint32_t BYTE_OFF>
__device__ __forceinline__ uint32_t lds_u32_imm(uint32_t base_saddr) {
    uint32_t val;
    asm volatile("ld.shared.u32 %0, [%1+%2];\n" : "=r"(val) : "r"(base_saddr), "n"(BYTE_OFF));
    return val;
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb)
    );
#else
    (void)d; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

// L2-friendly CTA swizzle (grouped along M so W tiles stay L2-resident across GROUP_M M-tiles)
template <int GROUP_M>
__device__ __forceinline__ void l2_swizzle(
    int bx, int by, int gx, int gy, int& n_idx, int& m_idx
) {
    const int linear   = by * gx + bx;
    const int group_id = linear / (GROUP_M * gx);
    const int first_m  = group_id * GROUP_M;
    const int group_m  = min(gy - first_m, GROUP_M);
    const int in_group = linear - group_id * (GROUP_M * gx);
    m_idx = first_m + (in_group % group_m);
    n_idx = in_group / group_m;
}

// ============================================================================
// Shared Hardware 2-Term NVFP4 Group-16 Quantizer (exact match to Wave M2!)
// ============================================================================
__device__ __forceinline__ uint8_t f32_to_ue4m3_rn(float x) {
    __nv_fp8_e4m3 f(x);
    return f.__x;
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 f;
    f.__x = bits;
    return static_cast<float>(f);
}

__device__ __forceinline__ uint32_t quant_e2m1_nib_sw_m4(float v, float& out_deq) {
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

__device__ __forceinline__ uint32_t quant_e2m1x2_hw_m4(float v0, float v1, float& out_deq0, float& out_deq1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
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
    const uint32_t n0 = quant_e2m1_nib_sw_m4(v0, out_deq0);
    const uint32_t n1 = quant_e2m1_nib_sw_m4(v1, out_deq1);
    return n0 | (n1 << 4);
#endif
}

__device__ __forceinline__ void quantize_g16_2term_m4(
    float (&v)[16],
    uint2& out_q0, uint8_t& out_s0,
    uint2& out_q1, uint8_t& out_s1
) {
    float ax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ax = fmaxf(ax, fabsf(v[i]));

    if (ax == 0.0f) {
        out_q0 = make_uint2(0u, 0u); out_s0 = 0u;
        out_q1 = make_uint2(0u, 0u); out_s1 = 0u;
        return;
    }

    // Term 0: 4-candidate UE4M3 scale search (bit-exact match to Wave M2!)
    const float sc0_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_0_base(sc0_raw);
    const int b0_base = static_cast<int>(fp8_0_base.__x);

    float best_score0 = 1e30f;
    uint8_t best_b0   = fp8_0_base.__x;
    uint32_t best_q0_lo = 0u, best_q0_hi = 0u;
    constexpr int kD0[4] = {-1, 0, 1, 3};

    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        const uint8_t cb = static_cast<uint8_t>(min(126, max(1, b0_base + kD0[ci])));
        const float sc   = ue4m3_to_f32(cb);
        const float inv  = 1.0f / sc;
        uint32_t ql = 0u, qh = 0u;
        float ar = 0.0f, r2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0, d1;
            const uint32_t bt = quant_e2m1x2_hw_m4(v[i * 2] * inv, v[i * 2 + 1] * inv, d0, d1);
            ql |= (bt << (i * 8));
            const float e0 = fmaf(-d0, sc, v[i * 2]);
            const float e1 = fmaf(-d1, sc, v[i * 2 + 1]);
            ar = fmaxf(ar, fmaxf(fabsf(e0), fabsf(e1)));
            r2 = fmaf(e0, e0, fmaf(e1, e1, r2));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0, d1;
            const uint32_t bt = quant_e2m1x2_hw_m4(v[8 + i * 2] * inv, v[8 + i * 2 + 1] * inv, d0, d1);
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

    out_q0 = make_uint2(best_q0_lo, best_q0_hi);
    out_s0 = best_b0;

    // Exact FP32 residual for winning term 0
    const float sc0  = ue4m3_to_f32(best_b0);
    const float inv0 = 1.0f / sc0;
    float ar = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float d0, d1;
        (void)quant_e2m1x2_hw_m4(v[i * 2] * inv0, v[i * 2 + 1] * inv0, d0, d1);
        const float r0 = fmaf(-d0, sc0, v[i * 2]);
        const float r1 = fmaf(-d1, sc0, v[i * 2 + 1]);
        v[i * 2]     = r0;
        v[i * 2 + 1] = r1;
        ar = fmaxf(ar, fmaxf(fabsf(r0), fabsf(r1)));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float d0, d1;
        (void)quant_e2m1x2_hw_m4(v[8 + i * 2] * inv0, v[8 + i * 2 + 1] * inv0, d0, d1);
        const float r0 = fmaf(-d0, sc0, v[8 + i * 2]);
        const float r1 = fmaf(-d1, sc0, v[8 + i * 2 + 1]);
        v[8 + i * 2]     = r0;
        v[8 + i * 2 + 1] = r1;
        ar = fmaxf(ar, fmaxf(fabsf(r0), fabsf(r1)));
    }

    if (ar == 0.0f) {
        out_q1 = make_uint2(0u, 0u);
        out_s1 = 0u;
        return;
    }

    // Term 1: 16x residual scaling + 3-candidate UE4M3 scale search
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
        const float sc   = ue4m3_to_f32(cb) * kInvResScale;
        const float inv  = 1.0f / sc;
        uint32_t ql = 0u, qh = 0u;
        float e2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0, d1;
            const uint32_t bt = quant_e2m1x2_hw_m4(v[i * 2] * inv, v[i * 2 + 1] * inv, d0, d1);
            ql |= (bt << (i * 8));
            const float e0 = fmaf(-d0, sc, v[i * 2]);
            const float e1 = fmaf(-d1, sc, v[i * 2 + 1]);
            e2 = fmaf(e0, e0, fmaf(e1, e1, e2));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0, d1;
            const uint32_t bt = quant_e2m1x2_hw_m4(v[8 + i * 2] * inv, v[8 + i * 2 + 1] * inv, d0, d1);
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

    out_q1 = make_uint2(best_q1_lo, best_q1_hi);
    out_s1 = best_b1;
}

// ============================================================================
// Stage 0 Standalone Pre-Quantization Kernel (1 g16 group / thread)
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void nvfp4_prequant_2term_x_m4_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    uint32_t*            __restrict__ X_q4_t0,
    uint8_t*             __restrict__ X_s1_t0,
    uint32_t*            __restrict__ X_q4_t1,
    uint8_t*             __restrict__ X_s1_t1,
    size_t total_g16
) {
    const size_t g = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (g >= total_g16) return;

    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(X_bf16 + g * 16ULL));
    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(X_bf16 + g * 16ULL + 8ULL));
    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);

    float v[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(b0[i]);
        const float2 f1 = __bfloat1622float2(b1[i]);
        v[i * 2 + 0]     = f0.x;
        v[i * 2 + 1]     = f0.y;
        v[8 + i * 2 + 0] = f1.x;
        v[8 + i * 2 + 1] = f1.y;
    }

    uint2 q0, q1;
    uint8_t s0, s1;
    quantize_g16_2term_m4(v, q0, s0, q1, s1);

    reinterpret_cast<uint2*>(X_q4_t0)[g] = q0;
    X_s1_t0[g]                           = s0;
    reinterpret_cast<uint2*>(X_q4_t1)[g] = q1;
    X_s1_t1[g]                           = s1;
}

// ============================================================================
// M4-1a Kernel 1: BM=64 x BN=256 x BK=128, 8w, 72 KiB, 32B Quad-Step Scales
//   - 0% L2 cache sector overfetch on scales (2x 16B = 32B contiguous sector/k512!)
//   - 254 regs, 0B stack/spill/lmem!
//   - Hits ~742–747 TF (1,484–1,494 raw FP4 TOPS) on Muse gate_up!
// ============================================================================
static __global__ __launch_bounds__(256, 1)
void nvfp4_prefill_m4_bm64_bn256_bk128_32b_kernel(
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

    const int n_k512 = K >> 9;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2; // 0..1 (each 32 M-rows)
    const int wn   = warp & 3;  // 0..3 (each 64 N-cols)
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) ShMem {
        struct {
            alignas(16) uint32_t a0[2][64][16];  //  8,192 B
            alignas(16) uint32_t a1[2][64][16];  //  8,192 B
            alignas(16) uint32_t b[2][256][16];  // 32,768 B
            alignas(16) uint32_t sa0[2][64][8];  //  4,096 B
            alignas(16) uint32_t sa1[2][64][8];  //  4,096 B
            alignas(16) uint32_t sb[2][256][8];  // 16,384 B
        } k;                                     // 73,728 B (72.0 KiB)
        alignas(16) __nv_bfloat16 y[64][264];    // 33,792 B
    };
    extern __shared__ __align__(16) uint8_t smem_raw[];
    ShMem& sh = *reinterpret_cast<ShMem*>(smem_raw);

    float d0[2][8][4], d1[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            d0[mi][ni][0] = d0[mi][ni][1] = d0[mi][ni][2] = d0[mi][ni][3] = 0.0f;
            d1[mi][ni][0] = d1[mi][ni][1] = d1[mi][ni][2] = d1[mi][ni][3] = 0.0f;
        }

    const int k_u32    = K >> 3;
    const int stride64 = k_u32 << 6;
    const int r64      = tid >> 2;
    const int c4       = (tid & 3) << 2;
    const int sw_c4    = c4 ^ (((r64 >> 1) & 3) << 2);
    const int mr0      = m_block + r64;
    const int nr0      = n_block + r64;

    const uint32_t pm =
        ((mr0 < M) ? 1u : 0u) | ((nr0 < N) ? 2u : 0u) | ((nr0 + 64 < N) ? 4u : 0u) |
        ((nr0 + 128 < N) ? 8u : 0u) | ((nr0 + 192 < N) ? 16u : 0u);

    const uint32_t x_off = static_cast<uint32_t>((pm & 1u) ? mr0 : 0) * static_cast<uint32_t>(k_u32) + static_cast<uint32_t>(c4);
    const uint32_t w_off = static_cast<uint32_t>((pm & 2u) ? nr0 : 0) * static_cast<uint32_t>(k_u32) + static_cast<uint32_t>(c4);

    auto issue_data = [&](auto d_tag, int k128) {
        constexpr int S = decltype(d_tag)::value;
        const int ku = k128 << 4;
        const int mb0 = (pm & 1u) ? 16 : 0;
        const uint32_t* x0q = X_q4_t0 + static_cast<size_t>(x_off) + ku;
        const uint32_t* x1q = X_q4_t1 + static_cast<size_t>(x_off) + ku;
        const uint32_t* wq  = W_q4    + static_cast<size_t>(w_off) + ku;
        cp_async_cg_16_l2_256b_pred(&sh.k.a0[S][r64][sw_c4],      x0q, mb0);
        cp_async_cg_16_l2_256b_pred(&sh.k.a1[S][r64][sw_c4],      x1q, mb0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][r64][sw_c4],       wq,                                   (pm &  2u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][64 + r64][sw_c4],  wq + ((pm &  4u) ? stride64     : 0), (pm &  4u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][128 + r64][sw_c4], wq + ((pm &  8u) ? stride64 * 2 : 0), (pm &  8u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][192 + r64][sw_c4], wq + ((pm & 16u) ? stride64 * 3 : 0), (pm & 16u) ? 16 : 0);
    };

    // Scale pointer math computed on the fly once per 512 K -> zero live scale regs across inner loop!
    auto issue_scales32 = [&](int ss, int k512) {
        const int k_s16 = K >> 8;
        const int sr128 = tid >> 1;
        const int sc1   = tid & 1;
        const int sa_r  = sr128 & 63;
        const int ks    = (k512 << 1) + sc1;
        const int am    = m_block + sa_r;
        const int bn0   = n_block + sr128;
        const int bn1   = bn0 + 128;
        const uint4* Xs0 = reinterpret_cast<const uint4*>(X_s1_t0);
        const uint4* Xs1 = reinterpret_cast<const uint4*>(X_s1_t1);
        const uint4* Ws  = reinterpret_cast<const uint4*>(W_s1);
        if (warp < 4) cp_async_cg_16_l2_256b_pred(&sh.k.sa0[ss][sa_r][sc1 * 4], Xs0 + static_cast<size_t>(am < M ? am : 0) * k_s16 + ks, (am < M) ? 16 : 0);
        else          cp_async_cg_16_l2_256b_pred(&sh.k.sa1[ss][sa_r][sc1 * 4], Xs1 + static_cast<size_t>(am < M ? am : 0) * k_s16 + ks, (am < M) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.sb[ss][sr128][sc1 * 4],       Ws + static_cast<size_t>(bn0 < N ? bn0 : 0) * k_s16 + ks, (bn0 < N) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.sb[ss][128 + sr128][sc1 * 4], Ws + static_cast<size_t>(bn1 < N ? bn1 : 0) * k_s16 + ks, (bn1 < N) ? 16 : 0);
    };

    const int m_wbase = wm * 32;
    const int n_wbase = wn * 64;

    // Precompute ONE base SMEM address for sa0 (sa1 is at +4096 B!) and ONE for sb so every
    // (TM, mi, ni2, sb_base, kh) folds into a free LDS [R + const_imm] -> saves 18+ regs, 0B spills!
    static_assert(offsetof(ShMem, k.sa1) - offsetof(ShMem, k.sa0) == 4096, "sa1 must follow sa0 by 4096 B");
    const uint32_t sa0_s0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.sa0[0][m_wbase + g + ((t & 1) << 3)][0]));
    const uint32_t sb_s0  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.sb[0][n_wbase + g][0]));

    auto compute_stage = [&](auto d_tag, uint32_t ss_u, auto sb_tag) {
        constexpr int S  = decltype(d_tag)::value;
        constexpr int SB = decltype(sb_tag)::value;
        const int a_sub     = (lane >> 4) << 2;
        const int b_sub     = ((lane >> 3) & 1) << 2;
        const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
        const uint32_t sa0_base = sa0_s0 + (ss_u << 11); // 64*8*4 = 2048 B per stage
        const uint32_t sb_base  = sb_s0  + (ss_u << 13); // 256*8*4 = 8192 B per stage
        auto load_a = [&](auto kh_tag, auto tm_tag, auto mi_tag, uint32_t (&ad)[4], uint32_t& sad) {
            constexpr int KH = decltype(kh_tag)::value;
            constexpr int TM = decltype(tm_tag)::value;
            constexpr int MI = decltype(mi_tag)::value;
            const int a_lr = m_wbase + MI * 16 + (lane & 15);
            const int a_lc = ((KH << 3) + a_sub) ^ (((a_lr >> 1) & 3) << 2);
            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(
                TM == 0 ? &sh.k.a0[S][a_lr][a_lc] : &sh.k.a1[S][a_lr][a_lc]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(ad[0]), "=r"(ad[1]), "=r"(ad[2]), "=r"(ad[3]) : "r"(aa));
            constexpr uint32_t kSaOff = static_cast<uint32_t>(TM * 4096 + (MI * 16 * 8 + SB + KH) * 4);
            sad = lds_u32_imm<kSaOff>(sa0_base);
        };
        auto load_bp = [&](auto kh_tag, auto ni2_tag, uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
            constexpr int KH  = decltype(kh_tag)::value;
            constexpr int NI2 = decltype(ni2_tag)::value;
            const int b_lr = n_wbase + NI2 * 16 + b_row_off;
            const int b_lc = ((KH << 3) + b_sub) ^ (((b_lr >> 1) & 3) << 2);
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[S][b_lr][b_lc]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
            constexpr uint32_t kSb0Off = static_cast<uint32_t>((NI2 * 16 * 8 + SB + KH) * 4);
            constexpr uint32_t kSb1Off = static_cast<uint32_t>(((NI2 * 16 + 8) * 8 + SB + KH) * 4);
            sb0 = lds_u32_imm<kSb0Off>(sb_base);
            sb1 = lds_u32_imm<kSb1Off>(sb_base);
        };

        uint32_t a0[2][4], a1[2][4];
        uint32_t sa0[2], sa1[2];
        uint32_t b_buf[2][2][2];
        uint32_t sb_buf[2][2];

        load_a(StageTag<0>{}, StageTag<0>{}, StageTag<0>{}, a0[0], sa0[0]);
        load_a(StageTag<0>{}, StageTag<0>{}, StageTag<1>{}, a0[1], sa0[1]);
        load_a(StageTag<0>{}, StageTag<1>{}, StageTag<0>{}, a1[0], sa1[0]);
        load_a(StageTag<0>{}, StageTag<1>{}, StageTag<1>{}, a1[1], sa1[1]);
        load_bp(StageTag<0>{}, StageTag<0>{}, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);

        auto step_mma = [&](int cb, int n0) {
            mma_nvfp4_m16n8k64(d0[0][n0],     a0[0], b_buf[cb][0], sa0[0], sb_buf[cb][0]);
            mma_nvfp4_m16n8k64(d0[1][n0],     a0[1], b_buf[cb][0], sa0[1], sb_buf[cb][0]);
            mma_nvfp4_m16n8k64(d0[0][n0 + 1], a0[0], b_buf[cb][1], sa0[0], sb_buf[cb][1]);
            mma_nvfp4_m16n8k64(d0[1][n0 + 1], a0[1], b_buf[cb][1], sa0[1], sb_buf[cb][1]);
            mma_nvfp4_m16n8k64(d1[0][n0],     a1[0], b_buf[cb][0], sa1[0], sb_buf[cb][0]);
            mma_nvfp4_m16n8k64(d1[1][n0],     a1[1], b_buf[cb][0], sa1[1], sb_buf[cb][0]);
            mma_nvfp4_m16n8k64(d1[0][n0 + 1], a1[0], b_buf[cb][1], sa1[0], sb_buf[cb][1]);
            mma_nvfp4_m16n8k64(d1[1][n0 + 1], a1[1], b_buf[cb][1], sa1[1], sb_buf[cb][1]);
        };

        load_bp(StageTag<0>{}, StageTag<1>{}, b_buf[1][0], b_buf[1][1], sb_buf[1][0], sb_buf[1][1]);
        step_mma(0, 0);
        load_bp(StageTag<0>{}, StageTag<2>{}, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
        step_mma(1, 2);
        load_bp(StageTag<0>{}, StageTag<3>{}, b_buf[1][0], b_buf[1][1], sb_buf[1][0], sb_buf[1][1]);
        step_mma(0, 4);

        load_bp(StageTag<1>{}, StageTag<0>{}, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
        mma_nvfp4_m16n8k64(d0[0][6], a0[0], b_buf[1][0], sa0[0], sb_buf[1][0]);
        mma_nvfp4_m16n8k64(d0[0][7], a0[0], b_buf[1][1], sa0[0], sb_buf[1][1]);
        load_a(StageTag<1>{}, StageTag<0>{}, StageTag<0>{}, a0[0], sa0[0]);
        mma_nvfp4_m16n8k64(d0[1][6], a0[1], b_buf[1][0], sa0[1], sb_buf[1][0]);
        mma_nvfp4_m16n8k64(d0[1][7], a0[1], b_buf[1][1], sa0[1], sb_buf[1][1]);
        load_a(StageTag<1>{}, StageTag<0>{}, StageTag<1>{}, a0[1], sa0[1]);
        mma_nvfp4_m16n8k64(d1[0][6], a1[0], b_buf[1][0], sa1[0], sb_buf[1][0]);
        mma_nvfp4_m16n8k64(d1[0][7], a1[0], b_buf[1][1], sa1[0], sb_buf[1][1]);
        load_a(StageTag<1>{}, StageTag<1>{}, StageTag<0>{}, a1[0], sa1[0]);
        mma_nvfp4_m16n8k64(d1[1][6], a1[1], b_buf[1][0], sa1[1], sb_buf[1][0]);
        mma_nvfp4_m16n8k64(d1[1][7], a1[1], b_buf[1][1], sa1[1], sb_buf[1][1]);
        load_a(StageTag<1>{}, StageTag<1>{}, StageTag<1>{}, a1[1], sa1[1]);

        load_bp(StageTag<1>{}, StageTag<1>{}, b_buf[1][0], b_buf[1][1], sb_buf[1][0], sb_buf[1][1]);
        step_mma(0, 0);
        load_bp(StageTag<1>{}, StageTag<2>{}, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
        step_mma(1, 2);
        load_bp(StageTag<1>{}, StageTag<3>{}, b_buf[1][0], b_buf[1][1], sb_buf[1][0], sb_buf[1][1]);
        step_mma(0, 4);
        step_mma(1, 6);
    };

    uint32_t ss = 0u;
    issue_data(StageTag<0>{}, 0);
    issue_scales32(0, 0);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k512 = 0; k512 < n_k512; ++k512) {
        const int k0 = k512 * 4;
        issue_data(StageTag<1>{}, k0 + 1);
        cp_async_commit();
        compute_stage(StageTag<0>{}, ss, StageTag<0>{});
        cp_async_wait<0>();
        __syncthreads();

        issue_data(StageTag<0>{}, k0 + 2);
        cp_async_commit();
        compute_stage(StageTag<1>{}, ss, StageTag<2>{});
        cp_async_wait<0>();
        __syncthreads();

        issue_data(StageTag<1>{}, k0 + 3);
        cp_async_commit();
        compute_stage(StageTag<0>{}, ss, StageTag<4>{});
        cp_async_wait<0>();
        __syncthreads();

        const uint32_t next_ss = ss ^ 1u;
        if (k512 + 1 < n_k512) {
            issue_data(StageTag<0>{}, k0 + 4);
            issue_scales32(static_cast<int>(next_ss), k512 + 1);
            cp_async_commit();
        }
        compute_stage(StageTag<1>{}, ss, StageTag<6>{});
        if (k512 + 1 < n_k512) {
            cp_async_wait<0>();
            __syncthreads();
        }
        ss = next_ss;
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
                st_global_cs_u4(Y + static_cast<size_t>(mg) * N + ng,
                                *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]));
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
// M4-1a Kernel 2: BM=64 x BN=128 x BK=256, 8w, 80 KiB, 32B Double-Step Scales
//   - 0% L2 cache sector overfetch on scales (32B contiguous sector per k512!)
//   - Compile-time StageTag for BOTH scale stage (SS) AND scale offset (SB=0/4)
//   - 244/246 regs, 0B stack/spill/lmem on BOTH direct (<false>) and Split-K (<true>)!
//   - Beats Wave M2 on qkv_gate (607 TF), o_proj (595 TF), down_proj (679 TF / 513 TF @ T=256 / 254 TF @ T=64)!
// ============================================================================
template <bool IS_SPLITK, int GROUP_M = 16>
static __global__ __launch_bounds__(256, 1)
void nvfp4_prefill_m4_bm64_bn128_bk256_32b_kernel(
    const uint32_t* __restrict__ X_q4_t0,
    const uint8_t*  __restrict__ X_s1_t0,
    const uint32_t* __restrict__ X_q4_t1,
    const uint8_t*  __restrict__ X_s1_t1,
    const uint32_t* __restrict__ W_q4,
    const uint8_t*  __restrict__ W_s1,
    const float*    __restrict__ W_s2,
    __nv_bfloat16*  __restrict__ Y,
    float*          __restrict__ partials,
    int M, int N, int K, int split_k
) {
    int n_idx, m_idx;
    l2_swizzle<GROUP_M>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, n_idx, m_idx);
    const int m_block = m_idx * 64;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int n_k512_tot = K >> 9;
    int k512_start = 0;
    int k512_end   = n_k512_tot;
    if constexpr (IS_SPLITK) {
        const int sk_id = static_cast<int>(blockIdx.z);
        const int base  = n_k512_tot / split_k;
        const int rem   = n_k512_tot - base * split_k;
        k512_start = sk_id * base + min(sk_id, rem);
        k512_end   = k512_start + base + (sk_id < rem ? 1 : 0);
        if (k512_start >= k512_end) return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) ShMem {
        struct {
            alignas(16) uint32_t a0[2][64][32];  // 16,384 B
            alignas(16) uint32_t a1[2][64][32];  // 16,384 B
            alignas(16) uint32_t b[2][128][32];  // 32,768 B
            alignas(16) uint32_t sa0[2][64][8];  //  4,096 B
            alignas(16) uint32_t sa1[2][64][8];  //  4,096 B
            alignas(16) uint32_t sb[2][128][8];  //  8,192 B
        } k;                                     // 81,920 B (80.0 KiB)
        alignas(16) __nv_bfloat16 y[64][136];    // 17,408 B
        alignas(16) float         yf[64][136];   // 34,816 B (single-pass Split-K epilogue!)
    };
    extern __shared__ __align__(16) uint8_t smem_raw[];
    ShMem& sh = *reinterpret_cast<ShMem*>(smem_raw);

    float d0[2][4][4], d1[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            d0[mi][ni][0] = d0[mi][ni][1] = d0[mi][ni][2] = d0[mi][ni][3] = 0.0f;
            d1[mi][ni][0] = d1[mi][ni][1] = d1[mi][ni][2] = d1[mi][ni][3] = 0.0f;
        }

    const int k_u32    = K >> 3;
    const int k_s16    = K >> 8;
    const int stride32 = k_u32 << 5;

    const int r32   = tid >> 3;
    const int c4    = (tid & 7) << 2;
    const int sw_c4 = c4 ^ ((r32 & 7) << 2);
    const int mr0   = m_block + r32;
    const int nr0   = n_block + r32;

    const int sr128 = tid >> 1;
    const int sc1   = tid & 1;
    const int sa_r  = sr128 & 63;

    const uint32_t pm =
        ((mr0 < M) ? 1u : 0u) | ((mr0 + 32 < M) ? 2u : 0u) |
        ((nr0 < N) ? 4u : 0u) | ((nr0 + 32 < N) ? 8u : 0u) |
        ((nr0 + 64 < N) ? 16u : 0u) | ((nr0 + 96 < N) ? 32u : 0u) |
        ((m_block + sa_r < M) ? 64u : 0u) | ((n_block + sr128 < N) ? 128u : 0u);

    const uint32_t* x0p = X_q4_t0 + static_cast<size_t>((pm & 1u) ? mr0 : 0) * k_u32 + c4;
    const uint32_t* x1p = X_q4_t1 + static_cast<size_t>((pm & 1u) ? mr0 : 0) * k_u32 + c4;
    const uint32_t* wp  = W_q4    + static_cast<size_t>((pm & 4u) ? nr0 : 0) * k_u32 + c4;
    const uint4* spa    = reinterpret_cast<const uint4*>((warp < 4) ? X_s1_t0 : X_s1_t1)
                          + static_cast<size_t>((pm & 64u)  ? (m_block + sa_r) : 0) * k_s16 + sc1;
    const uint4* spb    = reinterpret_cast<const uint4*>(W_s1)
                          + static_cast<size_t>((pm & 128u) ? (n_block + sr128) : 0) * k_s16 + sc1;

    auto issue_stage = [&](auto d_tag, auto sc_tag, auto load_sc_tag, int k256) {
        constexpr int S   = decltype(d_tag)::value;
        constexpr int SS  = decltype(sc_tag)::value;
        constexpr int LSC = decltype(load_sc_tag)::value;
        const int ku = k256 << 5;
        const int mb0 = (pm & 1u) ? 16 : 0;
        const int mb1 = (pm & 2u) ? 16 : 0;
        const int m1o = (pm & 2u) ? stride32 : 0;
        cp_async_cg_16_l2_256b_pred(&sh.k.a0[S][r32][sw_c4],      x0p + ku, mb0);
        cp_async_cg_16_l2_256b_pred(&sh.k.a0[S][32 + r32][sw_c4], x0p + ku + m1o, mb1);
        cp_async_cg_16_l2_256b_pred(&sh.k.a1[S][r32][sw_c4],      x1p + ku, mb0);
        cp_async_cg_16_l2_256b_pred(&sh.k.a1[S][32 + r32][sw_c4], x1p + ku + m1o, mb1);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][r32][sw_c4],       wp + ku,                                   (pm &  4u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][32 + r32][sw_c4],  wp + ku + ((pm &  8u) ? stride32     : 0), (pm &  8u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][64 + r32][sw_c4],  wp + ku + ((pm & 16u) ? stride32 * 2 : 0), (pm & 16u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][96 + r32][sw_c4],  wp + ku + ((pm & 32u) ? stride32 * 3 : 0), (pm & 32u) ? 16 : 0);
        if constexpr (LSC == 1) {
            uint32_t* dst_sa = (warp < 4) ? &sh.k.sa0[SS][sa_r][sc1 * 4] : &sh.k.sa1[SS][sa_r][sc1 * 4];
            cp_async_cg_16_l2_256b_pred(dst_sa, spa + k256, (pm & 64u) ? 16 : 0);
            cp_async_cg_16_l2_256b_pred(&sh.k.sb[SS][sr128][sc1 * 4], spb + k256, (pm & 128u) ? 16 : 0);
        }
        cp_async_commit();
    };

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 32;
    const int n_wbase   = wn * 32;
    const int sa_off    = g + ((t & 1) << 3);

    auto compute_stage = [&](auto d_tag, auto sc_tag, auto sc_base_tag) {
        constexpr int S  = decltype(d_tag)::value;
        constexpr int SS = decltype(sc_tag)::value;
        constexpr int SB = decltype(sc_base_tag)::value;

        auto load_a = [&](int kh, auto tm_tag, int mi, uint32_t (&ad)[4], uint32_t& sad) {
            constexpr int TM = decltype(tm_tag)::value;
            const int a_lr = m_wbase + mi * 16 + (lane & 15);
            const int a_lc = ((kh << 3) + a_sub) ^ ((a_lr & 7) << 2);
            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(
                TM == 0 ? &sh.k.a0[S][a_lr][a_lc] : &sh.k.a1[S][a_lr][a_lc]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(ad[0]), "=r"(ad[1]), "=r"(ad[2]), "=r"(ad[3]) : "r"(aa));
            sad = (TM == 0) ? sh.k.sa0[SS][m_wbase + mi * 16 + sa_off][SB + kh]
                            : sh.k.sa1[SS][m_wbase + mi * 16 + sa_off][SB + kh];
        };
        auto load_bp = [&](int kh, int ni2, uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
            const int b_lr = n_wbase + ni2 * 16 + b_row_off;
            const int b_lc = ((kh << 3) + b_sub) ^ ((b_lr & 7) << 2);
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[S][b_lr][b_lc]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
            sb0 = sh.k.sb[SS][n_wbase + ni2 * 16 + g][SB + kh];
            sb1 = sh.k.sb[SS][n_wbase + ni2 * 16 + 8 + g][SB + kh];
        };

        uint32_t b[4][2];
        uint32_t sb[4];
        uint32_t a_buf[2][4];
        uint32_t sa_buf[2];

        load_bp(0, 0, b[0], b[1], sb[0], sb[1]);
        load_bp(0, 1, b[2], b[3], sb[2], sb[3]);
        load_a(0, StageTag<0>{}, 0, a_buf[0], sa_buf[0]);

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            load_a(kh, StageTag<0>{}, 1, a_buf[1], sa_buf[1]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) mma_nvfp4_m16n8k64(d0[0][ni], a_buf[0], b[ni], sa_buf[0], sb[ni]);
            load_a(kh, StageTag<1>{}, 0, a_buf[0], sa_buf[0]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) mma_nvfp4_m16n8k64(d0[1][ni], a_buf[1], b[ni], sa_buf[1], sb[ni]);
            load_a(kh, StageTag<1>{}, 1, a_buf[1], sa_buf[1]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) mma_nvfp4_m16n8k64(d1[0][ni], a_buf[0], b[ni], sa_buf[0], sb[ni]);
            if (kh < 3) {
                load_a(kh + 1, StageTag<0>{}, 0, a_buf[0], sa_buf[0]);
                mma_nvfp4_m16n8k64(d1[1][0], a_buf[1], b[0], sa_buf[1], sb[0]);
                mma_nvfp4_m16n8k64(d1[1][1], a_buf[1], b[1], sa_buf[1], sb[1]);
                load_bp(kh + 1, 0, b[0], b[1], sb[0], sb[1]);
                mma_nvfp4_m16n8k64(d1[1][2], a_buf[1], b[2], sa_buf[1], sb[2]);
                mma_nvfp4_m16n8k64(d1[1][3], a_buf[1], b[3], sa_buf[1], sb[3]);
                load_bp(kh + 1, 1, b[2], b[3], sb[2], sb[3]);
            } else {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) mma_nvfp4_m16n8k64(d1[1][ni], a_buf[1], b[ni], sa_buf[1], sb[ni]);
            }
        }
    };

    issue_stage(StageTag<0>{}, StageTag<0>{}, StageTag<1>{}, k512_start * 2);
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k512 = k512_start; k512 < k512_end; k512 += 2) {
        const int k0 = k512 * 2;
        issue_stage(StageTag<1>{}, StageTag<0>{}, StageTag<0>{}, k0 + 1);
        compute_stage(StageTag<0>{}, StageTag<0>{}, StageTag<0>{});
        cp_async_wait<0>();
        __syncthreads();
        if (k512 + 1 < k512_end) issue_stage(StageTag<0>{}, StageTag<1>{}, StageTag<1>{}, k0 + 2);
        compute_stage(StageTag<1>{}, StageTag<0>{}, StageTag<4>{});
        if (k512 + 1 < k512_end) {
            cp_async_wait<0>();
            __syncthreads();
            issue_stage(StageTag<1>{}, StageTag<1>{}, StageTag<0>{}, k0 + 3);
            compute_stage(StageTag<0>{}, StageTag<1>{}, StageTag<0>{});
            cp_async_wait<0>();
            __syncthreads();
            if (k512 + 2 < k512_end) issue_stage(StageTag<0>{}, StageTag<0>{}, StageTag<1>{}, k0 + 4);
            compute_stage(StageTag<1>{}, StageTag<1>{}, StageTag<4>{});
            if (k512 + 2 < k512_end) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    __syncthreads();
    if constexpr (!IS_SPLITK) {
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
                    st_global_cs_u4(Y + static_cast<size_t>(mg) * N + ng,
                                    *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]));
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (ng + j < N) Y[static_cast<size_t>(mg) * N + ng + j] = sh.y[lr][ep_c + j];
                    }
                }
            }
        }
    } else {
        float* dst_sk = partials + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(M) * N;
        const bool n_aligned4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(dst_sk) & 15u) == 0u);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = m_wbase + mi * 16 + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col = n_wbase + ni * 8 + t * 2;
                sh.yf[r0][col + 0] = fmaf(d1[mi][ni][0], 0.0625f, d0[mi][ni][0]);
                sh.yf[r0][col + 1] = fmaf(d1[mi][ni][1], 0.0625f, d0[mi][ni][1]);
                sh.yf[r1][col + 0] = fmaf(d1[mi][ni][2], 0.0625f, d0[mi][ni][2]);
                sh.yf[r1][col + 1] = fmaf(d1[mi][ni][3], 0.0625f, d0[mi][ni][3]);
            }
        }
        __syncthreads();
        const int ep_r0 = tid >> 5;
        const int ep_c  = (tid & 31) * 4;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int lr = ep_r0 + p * 8;
            const int mg = m_block + lr;
            if (mg < M) {
                const int ng = n_block + ep_c;
                if (n_aligned4 && (ng + 4 <= N)) {
                    *reinterpret_cast<float4*>(dst_sk + static_cast<size_t>(mg) * N + ng) =
                        *reinterpret_cast<const float4*>(&sh.yf[lr][ep_c]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (ng + j < N) dst_sk[static_cast<size_t>(mg) * N + ng + j] = sh.yf[lr][ep_c + j];
                    }
                }
            }
        }
    }
}

// ============================================================================
// M4-1a Kernel 3: BM=64 x BN=256 x BK=128, 8w, 54 KiB, 8B Scale Fallback
//   Handles any K % 128 == 0 (when K % 512 != 0) or 8B-aligned (non-16B) W_s1!
// ============================================================================
static __global__ __launch_bounds__(256, 1)
void nvfp4_prefill_m4_bm64_bn256_bk128_8b_kernel(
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
    const int wm   = warp >> 2;
    const int wn   = warp & 3;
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
        } k;                                     // 55,296 B (54.0 KiB)
        alignas(16) __nv_bfloat16 y[64][264];
    };
    extern __shared__ __align__(16) uint8_t smem_raw[];
    ShMem& sh = *reinterpret_cast<ShMem*>(smem_raw);

    float d0[2][8][4], d1[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            d0[mi][ni][0] = d0[mi][ni][1] = d0[mi][ni][2] = d0[mi][ni][3] = 0.0f;
            d1[mi][ni][0] = d1[mi][ni][1] = d1[mi][ni][2] = d1[mi][ni][3] = 0.0f;
        }

    const int k_u32    = K >> 3;
    const int k_s8     = K >> 7; // number of 8B (uint2) per row
    const int n_k128   = K >> 7;
    const int stride64 = k_u32 << 6;

    const int r64   = tid >> 2;
    const int c4    = (tid & 3) << 2;
    const int sw_c4 = c4 ^ (((r64 >> 1) & 3) << 2);
    const int mr0   = m_block + r64;
    const int nr0   = n_block + r64;

    const int sa_r = tid & 63;
    const uint32_t pm =
        ((mr0 < M) ? 1u : 0u) | ((nr0 < N) ? 2u : 0u) | ((nr0 + 64 < N) ? 4u : 0u) |
        ((nr0 + 128 < N) ? 8u : 0u) | ((nr0 + 192 < N) ? 16u : 0u) |
        ((m_block + sa_r < M) ? 32u : 0u) | ((n_block + tid < N) ? 64u : 0u);

    const uint32_t* x0p = X_q4_t0 + static_cast<size_t>((pm & 1u) ? mr0 : 0) * k_u32 + c4;
    const uint32_t* x1p = X_q4_t1 + static_cast<size_t>((pm & 1u) ? mr0 : 0) * k_u32 + c4;
    const uint32_t* wp  = W_q4    + static_cast<size_t>((pm & 2u) ? nr0 : 0) * k_u32 + c4;
    const uint2* spa    = reinterpret_cast<const uint2*>((tid < 64) ? X_s1_t0 : X_s1_t1)
                          + static_cast<size_t>((pm & 32u) ? (m_block + sa_r) : 0) * k_s8;
    const uint2* spb    = reinterpret_cast<const uint2*>(W_s1)
                          + static_cast<size_t>((pm & 64u) ? (n_block + tid) : 0) * k_s8;

    auto issue_stage = [&](auto d_tag, int k128) {
        constexpr int S = decltype(d_tag)::value;
        const int ku = k128 << 4;
        const int mb0 = (pm & 1u) ? 16 : 0;
        cp_async_cg_16_l2_256b_pred(&sh.k.a0[S][r64][sw_c4],      x0p + ku, mb0);
        cp_async_cg_16_l2_256b_pred(&sh.k.a1[S][r64][sw_c4],      x1p + ku, mb0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][r64][sw_c4],       wp + ku,                                   (pm &  2u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][64 + r64][sw_c4],  wp + ku + ((pm &  4u) ? stride64     : 0), (pm &  4u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][128 + r64][sw_c4], wp + ku + ((pm &  8u) ? stride64 * 2 : 0), (pm &  8u) ? 16 : 0);
        cp_async_cg_16_l2_256b_pred(&sh.k.b[S][192 + r64][sw_c4], wp + ku + ((pm & 16u) ? stride64 * 3 : 0), (pm & 16u) ? 16 : 0);
        if (tid < 128) {
            uint32_t* dst = (tid < 64) ? &sh.k.sa0[S][sa_r][0] : &sh.k.sa1[S][sa_r][0];
            cp_async_ca_8_pred(dst, spa + k128, (pm & 32u) ? 8 : 0);
        }
        cp_async_ca_8_pred(&sh.k.sb[S][tid][0], spb + k128, (pm & 64u) ? 8 : 0);
        cp_async_commit();
    };

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 32;
    const int n_wbase   = wn * 64;
    const int sa_off    = g + ((t & 1) << 3);

    auto compute_stage = [&](auto d_tag) {
        constexpr int S = decltype(d_tag)::value;
        auto load_a = [&](int kh, auto tm_tag, int mi, uint32_t (&ad)[4], uint32_t& sad) {
            constexpr int TM = decltype(tm_tag)::value;
            const int a_lr = m_wbase + mi * 16 + (lane & 15);
            const int a_lc = ((kh << 3) + a_sub) ^ (((a_lr >> 1) & 3) << 2);
            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(
                TM == 0 ? &sh.k.a0[S][a_lr][a_lc] : &sh.k.a1[S][a_lr][a_lc]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(ad[0]), "=r"(ad[1]), "=r"(ad[2]), "=r"(ad[3]) : "r"(aa));
            sad = (TM == 0) ? sh.k.sa0[S][m_wbase + mi * 16 + sa_off][kh]
                            : sh.k.sa1[S][m_wbase + mi * 16 + sa_off][kh];
        };
        auto load_bp = [&](int kh, int ni2, uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
            const int b_lr = n_wbase + ni2 * 16 + b_row_off;
            const int b_lc = ((kh << 3) + b_sub) ^ (((b_lr >> 1) & 3) << 2);
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[S][b_lr][b_lc]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
            sb0 = sh.k.sb[S][n_wbase + ni2 * 16 + g][kh];
            sb1 = sh.k.sb[S][n_wbase + ni2 * 16 + 8 + g][kh];
        };

        uint32_t a0[2][4], a1[2][4];
        uint32_t sa0[2], sa1[2];
        uint32_t b_buf[2][2][2];
        uint32_t sb_buf[2][2];

        load_a(0, StageTag<0>{}, 0, a0[0], sa0[0]);
        load_a(0, StageTag<0>{}, 1, a0[1], sa0[1]);
        load_a(0, StageTag<1>{}, 0, a1[0], sa1[0]);
        load_a(0, StageTag<1>{}, 1, a1[1], sa1[1]);
        load_bp(0, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);

        #pragma unroll
        for (int ni2 = 0; ni2 < 3; ++ni2) {
            const int cb = ni2 & 1, nb = cb ^ 1, n0 = ni2 * 2;
            load_bp(0, ni2 + 1, b_buf[nb][0], b_buf[nb][1], sb_buf[nb][0], sb_buf[nb][1]);
            mma_nvfp4_m16n8k64(d0[0][n0],     a0[0], b_buf[cb][0], sa0[0], sb_buf[cb][0]);
            mma_nvfp4_m16n8k64(d0[1][n0],     a0[1], b_buf[cb][0], sa0[1], sb_buf[cb][0]);
            mma_nvfp4_m16n8k64(d0[0][n0 + 1], a0[0], b_buf[cb][1], sa0[0], sb_buf[cb][1]);
            mma_nvfp4_m16n8k64(d0[1][n0 + 1], a0[1], b_buf[cb][1], sa0[1], sb_buf[cb][1]);
            mma_nvfp4_m16n8k64(d1[0][n0],     a1[0], b_buf[cb][0], sa1[0], sb_buf[cb][0]);
            mma_nvfp4_m16n8k64(d1[1][n0],     a1[1], b_buf[cb][0], sa1[1], sb_buf[cb][0]);
            mma_nvfp4_m16n8k64(d1[0][n0 + 1], a1[0], b_buf[cb][1], sa1[0], sb_buf[cb][1]);
            mma_nvfp4_m16n8k64(d1[1][n0 + 1], a1[1], b_buf[cb][1], sa1[1], sb_buf[cb][1]);
        }
        load_bp(1, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
        mma_nvfp4_m16n8k64(d0[0][6], a0[0], b_buf[1][0], sa0[0], sb_buf[1][0]);
        mma_nvfp4_m16n8k64(d0[0][7], a0[0], b_buf[1][1], sa0[0], sb_buf[1][1]);
        load_a(1, StageTag<0>{}, 0, a0[0], sa0[0]);
        mma_nvfp4_m16n8k64(d0[1][6], a0[1], b_buf[1][0], sa0[1], sb_buf[1][0]);
        mma_nvfp4_m16n8k64(d0[1][7], a0[1], b_buf[1][1], sa0[1], sb_buf[1][1]);
        load_a(1, StageTag<0>{}, 1, a0[1], sa0[1]);
        mma_nvfp4_m16n8k64(d1[0][6], a1[0], b_buf[1][0], sa1[0], sb_buf[1][0]);
        mma_nvfp4_m16n8k64(d1[0][7], a1[0], b_buf[1][1], sa1[0], sb_buf[1][1]);
        load_a(1, StageTag<1>{}, 0, a1[0], sa1[0]);
        mma_nvfp4_m16n8k64(d1[1][6], a1[1], b_buf[1][0], sa1[1], sb_buf[1][0]);
        mma_nvfp4_m16n8k64(d1[1][7], a1[1], b_buf[1][1], sa1[1], sb_buf[1][1]);
        load_a(1, StageTag<1>{}, 1, a1[1], sa1[1]);

        #pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
            const int cb = ni2 & 1, nb = cb ^ 1, n0 = ni2 * 2;
            if (ni2 < 3) load_bp(1, ni2 + 1, b_buf[nb][0], b_buf[nb][1], sb_buf[nb][0], sb_buf[nb][1]);
            mma_nvfp4_m16n8k64(d0[0][n0],     a0[0], b_buf[cb][0], sa0[0], sb_buf[cb][0]);
            mma_nvfp4_m16n8k64(d0[1][n0],     a0[1], b_buf[cb][0], sa0[1], sb_buf[cb][0]);
            mma_nvfp4_m16n8k64(d0[0][n0 + 1], a0[0], b_buf[cb][1], sa0[0], sb_buf[cb][1]);
            mma_nvfp4_m16n8k64(d0[1][n0 + 1], a0[1], b_buf[cb][1], sa0[1], sb_buf[cb][1]);
            mma_nvfp4_m16n8k64(d1[0][n0],     a1[0], b_buf[cb][0], sa1[0], sb_buf[cb][0]);
            mma_nvfp4_m16n8k64(d1[1][n0],     a1[1], b_buf[cb][0], sa1[1], sb_buf[cb][0]);
            mma_nvfp4_m16n8k64(d1[0][n0 + 1], a1[0], b_buf[cb][1], sa1[0], sb_buf[cb][1]);
            mma_nvfp4_m16n8k64(d1[1][n0 + 1], a1[1], b_buf[cb][1], sa1[1], sb_buf[cb][1]);
        }
    };

    issue_stage(StageTag<0>{}, 0);
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k = 0; k < n_k128; k += 2) {
        if (k + 1 < n_k128) issue_stage(StageTag<1>{}, k + 1);
        compute_stage(StageTag<0>{});
        if (k + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();
            if (k + 2 < n_k128) issue_stage(StageTag<0>{}, k + 2);
            compute_stage(StageTag<1>{});
            if (k + 2 < n_k128) {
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
                st_global_cs_u4(Y + static_cast<size_t>(mg) * N + ng,
                                *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]));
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
// M4-1a Kernel 4: Deterministic Split-K Reduction (FP32 partials -> BF16)
// ============================================================================
template <int SK>
static __global__ __launch_bounds__(256, 4)
void nvfp4_prefill_m4_splitk_reduce_kernel(
    const float*   __restrict__ partials,
    const float*   __restrict__ W_s2,
    __nv_bfloat16* __restrict__ Y,
    size_t total_elems
) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x) * 4ULL;
    if (idx >= total_elems) return;
    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;

    const bool vec_ok = (idx + 4ULL <= total_elems) && ((total_elems & 3ULL) == 0ULL) &&
                        ((reinterpret_cast<uintptr_t>(Y) & 7u) == 0u);
    if (vec_ok) {
        float4 acc = *reinterpret_cast<const float4*>(partials + idx);
        #pragma unroll
        for (int s = 1; s < SK; ++s) {
            const float4 v = *reinterpret_cast<const float4*>(partials + static_cast<size_t>(s) * total_elems + idx);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        uint2 out_bf;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_bf);
        ob[0] = __floats2bfloat162_rn(acc.x * s2, acc.y * s2);
        ob[1] = __floats2bfloat162_rn(acc.z * s2, acc.w * s2);
        *reinterpret_cast<uint2*>(Y + idx) = out_bf;
    } else {
        for (size_t i = idx; i < total_elems && i < idx + 4ULL; ++i) {
            float acc = partials[i];
            #pragma unroll
            for (int s = 1; s < SK; ++s) {
                acc += partials[static_cast<size_t>(s) * total_elems + i];
            }
            Y[i] = __float2bfloat16_rn(acc * s2);
        }
    }
}

// ============================================================================
// M4-1b Kernel 5: Fused post_norm + residual + pre_norm + 2-Term NVFP4 Prequant
//   - Register-cached fast path (BLOCK_T=512, handles H <= 8192, H % 16 == 0,
//     e.g. Muse H=6656 = 416 g16 groups: 1 contiguous g16 group per active thread!)
//   - Loop fallback (BLOCK_T=256) for any H > 8192 (H % 16 == 0).
//   - Exact BF16 rounding before quantize_g16_2term_m4 -> bit-exact parity vs unfused!
//   - Supports X_next == nullptr (skips BF16 X_next write -> saves 13.6 MiB/layer!)
//   - Supports dense tap_dst (tap_slot < 0) AND strided DFlash-2 tap_dst (tap_slot >= 0).
// ============================================================================
template <int N_WARPS>
__device__ __forceinline__ float block_reduce_sum_1bar_m4(float val, int tid, float* sh) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sh[warp] = val;
    __syncthreads();
    float sum = (lane < N_WARPS) ? sh[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    return sum;
}

template <int BLOCK_T>
static __global__ __launch_bounds__(BLOCK_T, 2)
void post_norm_res_pre_norm_prequant_m4_regcache_kernel(
    __nv_bfloat16*       __restrict__ H_res,
    const __nv_bfloat16* __restrict__ sub_out,
    const float*         __restrict__ post_w,
    const float*         __restrict__ pre_w,
    __nv_bfloat16*       __restrict__ X_next,    // optional (nullptr skips BF16 write!)
    uint32_t*            __restrict__ X_q4_t0,   // optional (nullptr skips 2-Term prequant!)
    uint8_t*             __restrict__ X_s1_t0,
    uint32_t*            __restrict__ X_q4_t1,
    uint8_t*             __restrict__ X_s1_t1,
    __nv_bfloat16*       __restrict__ tap_dst,   // optional
    int T, int H, int tap_slot, int n_taps,
    float post_eps, float pre_eps
) {
    constexpr int N_WARPS = BLOCK_T / 32;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int tid = threadIdx.x;
    const int col = tid * 16;
    const bool active = (col < H);

    __nv_bfloat16*       hr = H_res   + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sr = sub_out + static_cast<size_t>(t) * H;
    __nv_bfloat16*       xr = (X_next != nullptr) ? (X_next + static_cast<size_t>(t) * H) : nullptr;
    __nv_bfloat16*       tr = nullptr;
    if (tap_dst != nullptr) {
        if (tap_slot >= 0 && n_taps > 0) {
            tr = tap_dst + (static_cast<size_t>(t) * n_taps + tap_slot) * H;
        } else {
            tr = tap_dst + static_cast<size_t>(t) * H;
        }
    }

    const bool has_post = (post_w != nullptr);
    const bool has_pq   = (X_q4_t0 != nullptr);
    const bool has_pre  = (pre_w != nullptr) && (xr != nullptr || has_pq);

    uint4 s0 = make_uint4(0, 0, 0, 0), s1 = make_uint4(0, 0, 0, 0);
    uint4 h0 = make_uint4(0, 0, 0, 0), h1 = make_uint4(0, 0, 0, 0);
    float ss_post = 0.0f;

    if (active) {
        s0 = *reinterpret_cast<const uint4*>(sr + col);
        s1 = *reinterpret_cast<const uint4*>(sr + col + 8);
        h0 = *reinterpret_cast<const uint4*>(hr + col);
        h1 = *reinterpret_cast<const uint4*>(hr + col + 8);
        if (has_post) {
            const auto* sv0 = reinterpret_cast<const __nv_bfloat162*>(&s0);
            const auto* sv1 = reinterpret_cast<const __nv_bfloat162*>(&s1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f0 = __bfloat1622float2(sv0[p]);
                const float2 f1 = __bfloat1622float2(sv1[p]);
                ss_post = fmaf(f0.x, f0.x, ss_post);
                ss_post = fmaf(f0.y, f0.y, ss_post);
                ss_post = fmaf(f1.x, f1.x, ss_post);
                ss_post = fmaf(f1.y, f1.y, ss_post);
            }
        }
    }

    __shared__ alignas(16) float sh_post[N_WARPS];
    __shared__ alignas(16) float sh_pre[N_WARPS];

    float inv_post = 1.0f;
    if (has_post) {
        const float sum_post = block_reduce_sum_1bar_m4<N_WARPS>(ss_post, tid, sh_post);
        inv_post = rsqrtf(sum_post / static_cast<float>(H) + post_eps);
    }

    uint4 nh0 = make_uint4(0, 0, 0, 0), nh1 = make_uint4(0, 0, 0, 0);
    float ss_pre = 0.0f;

    if (active) {
        const auto* hv0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
        const auto* hv1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
        const auto* sv0 = reinterpret_cast<const __nv_bfloat162*>(&s0);
        const auto* sv1 = reinterpret_cast<const __nv_bfloat162*>(&s1);
        auto* nv0 = reinterpret_cast<__nv_bfloat162*>(&nh0);
        auto* nv1 = reinterpret_cast<__nv_bfloat162*>(&nh1);

        if (has_post) {
            const float4 pw0 = __ldg(reinterpret_cast<const float4*>(post_w + col));
            const float4 pw1 = __ldg(reinterpret_cast<const float4*>(post_w + col + 4));
            const float4 pw2 = __ldg(reinterpret_cast<const float4*>(post_w + col + 8));
            const float4 pw3 = __ldg(reinterpret_cast<const float4*>(post_w + col + 12));
            const float gw[16] = {
                pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w,
                pw2.x, pw2.y, pw2.z, pw2.w, pw3.x, pw3.y, pw3.z, pw3.w
            };
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv0[p]);
                const float2 sf = __bfloat1622float2(sv0[p]);
                const float2 ns = __bfloat1622float2(__floats2bfloat162_rn(
                    sf.x * inv_post * gw[p * 2], sf.y * inv_post * gw[p * 2 + 1]));
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + ns.x, hf.y + ns.y);
                nv0[p] = nh;
                if (has_pre) {
                    const float2 rf = __bfloat1622float2(nh);
                    ss_pre = fmaf(rf.x, rf.x, ss_pre);
                    ss_pre = fmaf(rf.y, rf.y, ss_pre);
                }
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv1[p]);
                const float2 sf = __bfloat1622float2(sv1[p]);
                const float2 ns = __bfloat1622float2(__floats2bfloat162_rn(
                    sf.x * inv_post * gw[8 + p * 2], sf.y * inv_post * gw[8 + p * 2 + 1]));
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + ns.x, hf.y + ns.y);
                nv1[p] = nh;
                if (has_pre) {
                    const float2 rf = __bfloat1622float2(nh);
                    ss_pre = fmaf(rf.x, rf.x, ss_pre);
                    ss_pre = fmaf(rf.y, rf.y, ss_pre);
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf0 = __bfloat1622float2(hv0[p]);
                const float2 sf0 = __bfloat1622float2(sv0[p]);
                const __nv_bfloat162 n0 = __floats2bfloat162_rn(hf0.x + sf0.x, hf0.y + sf0.y);
                nv0[p] = n0;
                const float2 hf1 = __bfloat1622float2(hv1[p]);
                const float2 sf1 = __bfloat1622float2(sv1[p]);
                const __nv_bfloat162 n1 = __floats2bfloat162_rn(hf1.x + sf1.x, hf1.y + sf1.y);
                nv1[p] = n1;
                if (has_pre) {
                    const float2 r0 = __bfloat1622float2(n0);
                    const float2 r1 = __bfloat1622float2(n1);
                    ss_pre = fmaf(r0.x, r0.x, ss_pre);
                    ss_pre = fmaf(r0.y, r0.y, ss_pre);
                    ss_pre = fmaf(r1.x, r1.x, ss_pre);
                    ss_pre = fmaf(r1.y, r1.y, ss_pre);
                }
            }
        }

        *reinterpret_cast<uint4*>(hr + col)     = nh0;
        *reinterpret_cast<uint4*>(hr + col + 8) = nh1;
        if (tr != nullptr) {
            *reinterpret_cast<uint4*>(tr + col)     = nh0;
            *reinterpret_cast<uint4*>(tr + col + 8) = nh1;
        }
    }

    if (!has_pre) return;

    const float sum_pre = block_reduce_sum_1bar_m4<N_WARPS>(ss_pre, tid, sh_pre);
    const float inv_pre = rsqrtf(sum_pre / static_cast<float>(H) + pre_eps);

    if (active) {
        const auto* nv0 = reinterpret_cast<const __nv_bfloat162*>(&nh0);
        const auto* nv1 = reinterpret_cast<const __nv_bfloat162*>(&nh1);
        const float4 rw0 = __ldg(reinterpret_cast<const float4*>(pre_w + col));
        const float4 rw1 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 4));
        const float4 rw2 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 8));
        const float4 rw3 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 12));
        const float gw[16] = {
            rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y, rw1.z, rw1.w,
            rw2.x, rw2.y, rw2.z, rw2.w, rw3.x, rw3.y, rw3.z, rw3.w
        };

        uint4 x0, x1;
        auto* xv0 = reinterpret_cast<__nv_bfloat162*>(&x0);
        auto* xv1 = reinterpret_cast<__nv_bfloat162*>(&x1);
        float vf[16];

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(nv0[p]);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                f0.x * inv_pre * gw[p * 2], f0.y * inv_pre * gw[p * 2 + 1]);
            xv0[p] = b0;
            const float2 qf0 = __bfloat1622float2(b0);
            vf[p * 2 + 0] = qf0.x;
            vf[p * 2 + 1] = qf0.y;
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f1 = __bfloat1622float2(nv1[p]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                f1.x * inv_pre * gw[8 + p * 2], f1.y * inv_pre * gw[8 + p * 2 + 1]);
            xv1[p] = b1;
            const float2 qf1 = __bfloat1622float2(b1);
            vf[8 + p * 2 + 0] = qf1.x;
            vf[8 + p * 2 + 1] = qf1.y;
        }

        if (xr != nullptr) {
            *reinterpret_cast<uint4*>(xr + col)     = x0;
            *reinterpret_cast<uint4*>(xr + col + 8) = x1;
        }
        if (has_pq) {
            uint2 q0, q1;
            uint8_t s0b, s1b;
            quantize_g16_2term_m4(vf, q0, s0b, q1, s1b);
            const size_t g_idx = static_cast<size_t>(t) * static_cast<size_t>(H >> 4) + static_cast<size_t>(tid);
            reinterpret_cast<uint2*>(X_q4_t0)[g_idx] = q0;
            X_s1_t0[g_idx]                           = s0b;
            reinterpret_cast<uint2*>(X_q4_t1)[g_idx] = q1;
            X_s1_t1[g_idx]                           = s1b;
        }
    }
}

// Loop fallback for arbitrary H > 8192 (H % 16 == 0)
static __global__ __launch_bounds__(256, 2)
void post_norm_res_pre_norm_prequant_m4_loop_kernel(
    __nv_bfloat16*       __restrict__ H_res,
    const __nv_bfloat16* __restrict__ sub_out,
    const float*         __restrict__ post_w,
    const float*         __restrict__ pre_w,
    __nv_bfloat16*       __restrict__ X_next,
    uint32_t*            __restrict__ X_q4_t0,
    uint8_t*             __restrict__ X_s1_t0,
    uint32_t*            __restrict__ X_q4_t1,
    uint8_t*             __restrict__ X_s1_t1,
    __nv_bfloat16*       __restrict__ tap_dst,
    int T, int H, int tap_slot, int n_taps,
    float post_eps, float pre_eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid   = threadIdx.x;
    const int n_g16 = H >> 4;

    __nv_bfloat16*       hr = H_res   + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sr = sub_out + static_cast<size_t>(t) * H;
    __nv_bfloat16*       xr = (X_next != nullptr) ? (X_next + static_cast<size_t>(t) * H) : nullptr;
    __nv_bfloat16*       tr = nullptr;
    if (tap_dst != nullptr) {
        tr = (tap_slot >= 0 && n_taps > 0)
                 ? (tap_dst + (static_cast<size_t>(t) * n_taps + tap_slot) * H)
                 : (tap_dst + static_cast<size_t>(t) * H);
    }

    const bool has_post = (post_w != nullptr);
    const bool has_pq   = (X_q4_t0 != nullptr);
    const bool has_pre  = (pre_w != nullptr) && (xr != nullptr || has_pq);

    __shared__ alignas(16) float sh_post[8];
    __shared__ alignas(16) float sh_pre[8];

    float inv_post = 1.0f;
    if (has_post) {
        float ss_post = 0.0f;
        for (int g = tid; g < n_g16; g += 256) {
            const int col = g * 16;
            const uint4 s0 = *reinterpret_cast<const uint4*>(sr + col);
            const uint4 s1 = *reinterpret_cast<const uint4*>(sr + col + 8);
            const auto* sv0 = reinterpret_cast<const __nv_bfloat162*>(&s0);
            const auto* sv1 = reinterpret_cast<const __nv_bfloat162*>(&s1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f0 = __bfloat1622float2(sv0[p]);
                const float2 f1 = __bfloat1622float2(sv1[p]);
                ss_post = fmaf(f0.x, f0.x, ss_post);
                ss_post = fmaf(f0.y, f0.y, ss_post);
                ss_post = fmaf(f1.x, f1.x, ss_post);
                ss_post = fmaf(f1.y, f1.y, ss_post);
            }
        }
        const float sum_post = block_reduce_sum_1bar_m4<8>(ss_post, tid, sh_post);
        inv_post = rsqrtf(sum_post / static_cast<float>(H) + post_eps);
    }

    float ss_pre = 0.0f;
    for (int g = tid; g < n_g16; g += 256) {
        const int col = g * 16;
        const uint4 s0 = *reinterpret_cast<const uint4*>(sr + col);
        const uint4 s1 = *reinterpret_cast<const uint4*>(sr + col + 8);
        const uint4 h0 = *reinterpret_cast<const uint4*>(hr + col);
        const uint4 h1 = *reinterpret_cast<const uint4*>(hr + col + 8);
        const auto* sv0 = reinterpret_cast<const __nv_bfloat162*>(&s0);
        const auto* sv1 = reinterpret_cast<const __nv_bfloat162*>(&s1);
        const auto* hv0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
        const auto* hv1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
        uint4 nh0, nh1;
        auto* nv0 = reinterpret_cast<__nv_bfloat162*>(&nh0);
        auto* nv1 = reinterpret_cast<__nv_bfloat162*>(&nh1);
        if (has_post) {
            const float4 pw0 = __ldg(reinterpret_cast<const float4*>(post_w + col));
            const float4 pw1 = __ldg(reinterpret_cast<const float4*>(post_w + col + 4));
            const float4 pw2 = __ldg(reinterpret_cast<const float4*>(post_w + col + 8));
            const float4 pw3 = __ldg(reinterpret_cast<const float4*>(post_w + col + 12));
            const float gw[16] = {
                pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w,
                pw2.x, pw2.y, pw2.z, pw2.w, pw3.x, pw3.y, pw3.z, pw3.w
            };
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv0[p]);
                const float2 sf = __bfloat1622float2(sv0[p]);
                const float2 ns = __bfloat1622float2(__floats2bfloat162_rn(
                    sf.x * inv_post * gw[p * 2], sf.y * inv_post * gw[p * 2 + 1]));
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + ns.x, hf.y + ns.y);
                nv0[p] = nh;
                if (has_pre) { const float2 rf = __bfloat1622float2(nh); ss_pre = fmaf(rf.x, rf.x, ss_pre); ss_pre = fmaf(rf.y, rf.y, ss_pre); }
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv1[p]);
                const float2 sf = __bfloat1622float2(sv1[p]);
                const float2 ns = __bfloat1622float2(__floats2bfloat162_rn(
                    sf.x * inv_post * gw[8 + p * 2], sf.y * inv_post * gw[8 + p * 2 + 1]));
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + ns.x, hf.y + ns.y);
                nv1[p] = nh;
                if (has_pre) { const float2 rf = __bfloat1622float2(nh); ss_pre = fmaf(rf.x, rf.x, ss_pre); ss_pre = fmaf(rf.y, rf.y, ss_pre); }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf0 = __bfloat1622float2(hv0[p]);
                const float2 sf0 = __bfloat1622float2(sv0[p]);
                const __nv_bfloat162 n0 = __floats2bfloat162_rn(hf0.x + sf0.x, hf0.y + sf0.y);
                nv0[p] = n0;
                const float2 hf1 = __bfloat1622float2(hv1[p]);
                const float2 sf1 = __bfloat1622float2(sv1[p]);
                const __nv_bfloat162 n1 = __floats2bfloat162_rn(hf1.x + sf1.x, hf1.y + sf1.y);
                nv1[p] = n1;
                if (has_pre) {
                    const float2 r0 = __bfloat1622float2(n0);
                    const float2 r1 = __bfloat1622float2(n1);
                    ss_pre = fmaf(r0.x, r0.x, ss_pre); ss_pre = fmaf(r0.y, r0.y, ss_pre);
                    ss_pre = fmaf(r1.x, r1.x, ss_pre); ss_pre = fmaf(r1.y, r1.y, ss_pre);
                }
            }
        }
        *reinterpret_cast<uint4*>(hr + col)     = nh0;
        *reinterpret_cast<uint4*>(hr + col + 8) = nh1;
        if (tr != nullptr) {
            *reinterpret_cast<uint4*>(tr + col)     = nh0;
            *reinterpret_cast<uint4*>(tr + col + 8) = nh1;
        }
    }

    if (!has_pre) return;

    const float sum_pre = block_reduce_sum_1bar_m4<8>(ss_pre, tid, sh_pre);
    const float inv_pre = rsqrtf(sum_pre / static_cast<float>(H) + pre_eps);

    for (int g = tid; g < n_g16; g += 256) {
        const int col = g * 16;
        const uint4 nh0 = *reinterpret_cast<const uint4*>(hr + col);
        const uint4 nh1 = *reinterpret_cast<const uint4*>(hr + col + 8);
        const auto* nv0 = reinterpret_cast<const __nv_bfloat162*>(&nh0);
        const auto* nv1 = reinterpret_cast<const __nv_bfloat162*>(&nh1);
        const float4 rw0 = __ldg(reinterpret_cast<const float4*>(pre_w + col));
        const float4 rw1 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 4));
        const float4 rw2 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 8));
        const float4 rw3 = __ldg(reinterpret_cast<const float4*>(pre_w + col + 12));
        const float gw[16] = {
            rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y, rw1.z, rw1.w,
            rw2.x, rw2.y, rw2.z, rw2.w, rw3.x, rw3.y, rw3.z, rw3.w
        };
        uint4 x0, x1;
        auto* xv0 = reinterpret_cast<__nv_bfloat162*>(&x0);
        auto* xv1 = reinterpret_cast<__nv_bfloat162*>(&x1);
        float vf[16];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(nv0[p]);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                f0.x * inv_pre * gw[p * 2], f0.y * inv_pre * gw[p * 2 + 1]);
            xv0[p] = b0;
            const float2 qf0 = __bfloat1622float2(b0);
            vf[p * 2 + 0] = qf0.x; vf[p * 2 + 1] = qf0.y;
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f1 = __bfloat1622float2(nv1[p]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                f1.x * inv_pre * gw[8 + p * 2], f1.y * inv_pre * gw[8 + p * 2 + 1]);
            xv1[p] = b1;
            const float2 qf1 = __bfloat1622float2(b1);
            vf[8 + p * 2 + 0] = qf1.x; vf[8 + p * 2 + 1] = qf1.y;
        }
        if (xr != nullptr) {
            *reinterpret_cast<uint4*>(xr + col)     = x0;
            *reinterpret_cast<uint4*>(xr + col + 8) = x1;
        }
        if (has_pq) {
            uint2 q0, q1;
            uint8_t s0b, s1b;
            quantize_g16_2term_m4(vf, q0, s0b, q1, s1b);
            const size_t g_idx = static_cast<size_t>(t) * static_cast<size_t>(n_g16) + static_cast<size_t>(g);
            reinterpret_cast<uint2*>(X_q4_t0)[g_idx] = q0;
            X_s1_t0[g_idx]                           = s0b;
            reinterpret_cast<uint2*>(X_q4_t1)[g_idx] = q1;
            X_s1_t1[g_idx]                           = s1b;
        }
    }
}

// ============================================================================
// M4-1b Kernel 6: Fused Packed SwiGLU (`silu(gate) * up`) + 2-Term NVFP4 Prequant
//   - 2D grid (ceil((I/16)/256), T), 256 threads/CTA, 0 B SMEM, 0B spills!
//   - Supports out == nullptr (skips BF16 out write -> saves 40.9 MiB/layer!)
//   - Exact BF16 rounding before quantize_g16_2term_m4 -> bit-exact parity vs unfused!
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void swiglu_packed_prequant_m4_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [T, 2*I]
    __nv_bfloat16*       __restrict__ out,     // [T, I], optional (nullptr skips BF16 write!)
    uint32_t*            __restrict__ X_q4_t0, // optional (nullptr skips prequant!)
    uint8_t*             __restrict__ X_s1_t0,
    uint32_t*            __restrict__ X_q4_t1,
    uint8_t*             __restrict__ X_s1_t1,
    int T, int I
) {
    const int n_g16 = I >> 4;
    const int g     = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int t     = static_cast<int>(blockIdx.y);
    if (g >= n_g16 || t >= T) return;

    const int col = g * 16;
    const size_t row_base = static_cast<size_t>(t) * static_cast<size_t>(2 * I);
    const uint4 g0 = __ldg(reinterpret_cast<const uint4*>(gate_up + row_base + col));
    const uint4 g1 = __ldg(reinterpret_cast<const uint4*>(gate_up + row_base + col + 8));
    const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(gate_up + row_base + I + col));
    const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(gate_up + row_base + I + col + 8));

    const auto* gv0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const auto* gv1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
    const auto* uv0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const auto* uv1 = reinterpret_cast<const __nv_bfloat162*>(&u1);

    uint4 o0, o1;
    auto* ov0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    auto* ov1 = reinterpret_cast<__nv_bfloat162*>(&o1);
    float vf[16];

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 gf = __bfloat1622float2(gv0[p]);
        const float2 uf = __bfloat1622float2(uv0[p]);
        const float y0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        const float y1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        const __nv_bfloat162 ob = __floats2bfloat162_rn(y0, y1);
        ov0[p] = ob;
        const float2 qf = __bfloat1622float2(ob);
        vf[p * 2 + 0] = qf.x;
        vf[p * 2 + 1] = qf.y;
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 gf = __bfloat1622float2(gv1[p]);
        const float2 uf = __bfloat1622float2(uv1[p]);
        const float y0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        const float y1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        const __nv_bfloat162 ob = __floats2bfloat162_rn(y0, y1);
        ov1[p] = ob;
        const float2 qf = __bfloat1622float2(ob);
        vf[8 + p * 2 + 0] = qf.x;
        vf[8 + p * 2 + 1] = qf.y;
    }

    if (out != nullptr) {
        const size_t obase = static_cast<size_t>(t) * I + col;
        *reinterpret_cast<uint4*>(out + obase)     = o0;
        *reinterpret_cast<uint4*>(out + obase + 8) = o1;
    }

    if (X_q4_t0 != nullptr) {
        uint2 q0, q1;
        uint8_t s0b, s1b;
        quantize_g16_2term_m4(vf, q0, s0b, q1, s1b);
        const size_t g_idx = static_cast<size_t>(t) * static_cast<size_t>(n_g16) + static_cast<size_t>(g);
        reinterpret_cast<uint2*>(X_q4_t0)[g_idx] = q0;
        X_s1_t0[g_idx]                           = s0b;
        reinterpret_cast<uint2*>(X_q4_t1)[g_idx] = q1;
        X_s1_t1[g_idx]                           = s1b;
    }
}

// ============================================================================
// Dynamic SMEM Configuration Helper (all constexpr literals for audit!)
// ============================================================================
inline void ensure_m4_smem_configured() {
    static std::atomic<bool> configured{false};
    if (configured.load(std::memory_order_acquire)) return;

    constexpr size_t kSmemBytesBm64Bn256_32b = 73728ULL; // 72.0 KiB
    constexpr size_t kSmemBytesBm64Bn128_32b = 81920ULL; // 80.0 KiB
    constexpr size_t kSmemBytesBm64Bn256_8b  = 55296ULL; // 54.0 KiB

    cudaFuncSetAttribute(
        nvfp4_prefill_m4_bm64_bn256_bk128_32b_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytesBm64Bn256_32b));
    cudaFuncSetAttribute(
        nvfp4_prefill_m4_bm64_bn128_bk256_32b_kernel<false, 16>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytesBm64Bn128_32b));
    cudaFuncSetAttribute(
        nvfp4_prefill_m4_bm64_bn128_bk256_32b_kernel<true, 16>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytesBm64Bn128_32b));
    cudaFuncSetAttribute(
        nvfp4_prefill_m4_bm64_bn256_bk128_8b_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytesBm64Bn256_8b));

    configured.store(true, std::memory_order_release);
}

inline void launch_splitk_reduce(
    int sk, const float* partials, const float* W_s2, __nv_bfloat16* Y, size_t total_elems, cudaStream_t stream
) {
    const unsigned grid = static_cast<unsigned>(((total_elems + 3ULL) / 4ULL + 255ULL) / 256ULL);
    if (sk == 2) {
        nvfp4_prefill_m4_splitk_reduce_kernel<2><<<grid, 256, 0, stream>>>(partials, W_s2, Y, total_elems);
    } else if (sk == 4) {
        nvfp4_prefill_m4_splitk_reduce_kernel<4><<<grid, 256, 0, stream>>>(partials, W_s2, Y, total_elems);
    } else {
        nvfp4_prefill_m4_splitk_reduce_kernel<6><<<grid, 256, 0, stream>>>(partials, W_s2, Y, total_elems);
    }
}

} // namespace nvfp4_prefill_m4_detail

// ============================================================================
// Public Host APIs (namespace optc::kernels)
// ============================================================================

// Prequant-only scratch bytes (identical layout & size to Wave M2!)
inline size_t nvfp4_prefill_m4_prequant_only_bytes(int max_T, int max_K) {
    return nvfp4_prefill_m4_detail::prequant_only_bytes(max_T, max_K);
}

// Recommended full M4 scratch bytes: prequant buffers + Split-K FP32 workspace.
// Note: callers may also pass an M2-sized prequant-only scratch; launch_nvfp4_prefill_m4*
// automatically checks remaining bytes and disables Split-K cleanly if smaller.
inline size_t nvfp4_prefill_m4_scratch_bytes(int max_T, int max_K, int max_splitk_N = 8704) {
    if (max_T <= 0 || max_K <= 0) return 0ULL;
    const size_t pq = nvfp4_prefill_m4_detail::prequant_only_bytes(max_T, max_K);
    if (max_splitk_N <= 0) return pq;
    const size_t sk_med   = 4ULL * static_cast<size_t>(max_T < 384 ? max_T : 384) * static_cast<size_t>(max_splitk_N) * sizeof(float);
    const size_t sk_small = 6ULL * static_cast<size_t>(max_T < 128 ? max_T : 128) * static_cast<size_t>(max_splitk_N) * sizeof(float);
    const size_t sk       = (sk_med > sk_small) ? sk_med : sk_small;
    return pq + nvfp4_prefill_m4_detail::align_up_256(sk);
}

// M4-1a GEMM from already-populated 2-Term NVFP4 `scratch_prequant` (skips Stage 0 prequant!).
// Returns true iff launched; returns false if disabled or unsupported shape/alignment/scratch.
inline bool launch_nvfp4_prefill_m4_from_prequant(
    const uint64_t* W_q4,
    const uint8_t*  W_s1,
    const float*    W_s2,
    __nv_bfloat16*  Y_bf16,
    int T, int N, int K,
    void* scratch_prequant,
    size_t scratch_bytes,
    cudaStream_t stream = nullptr
) {
    if (!optc_use_muse_prefill_m4()) return false;
    if (T <= 16 || N <= 0 || K < 128 || (K & 127) != 0) return false;
    if (W_q4 == nullptr || W_s1 == nullptr || Y_bf16 == nullptr || scratch_prequant == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(W_q4) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(W_s1) &  7u) != 0u) return false;

    nvfp4_prefill_m4_detail::ScratchSlices sl{};
    if (!nvfp4_prefill_m4_detail::partition_scratch(scratch_prequant, scratch_bytes, T, K, sl)) {
        return false;
    }

    nvfp4_prefill_m4_detail::ensure_m4_smem_configured();

    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(W_q4);
    const bool u32_idx_ok =
        (static_cast<uint64_t>(T) * static_cast<uint64_t>(K >> 3) < 0xF0000000ULL) &&
        (static_cast<uint64_t>(N) * static_cast<uint64_t>(K >> 3) < 0xF0000000ULL);
    const bool can_32b  = u32_idx_ok && ((K & 511) == 0) && ((reinterpret_cast<uintptr_t>(W_s1) & 15u) == 0u);
    const int  gy64     = (T + 63) / 64;
    const int  gx128    = (N + 127) / 128;
    const int  gx256    = (N + 255) / 256;

    if (!can_32b) {
        constexpr size_t kSmem54 = 55296ULL;
        nvfp4_prefill_m4_detail::nvfp4_prefill_m4_bm64_bn256_bk128_8b_kernel<<<dim3(gx256, gy64), 256, kSmem54, stream>>>(
            sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1, w32, W_s1, W_s2, Y_bf16, T, N, K);
        return true;
    }

    constexpr size_t kSmem72 = 73728ULL;
    constexpr size_t kSmem80 = 81920ULL;
    const size_t tot_elems   = static_cast<size_t>(T) * static_cast<size_t>(N);
    const size_t one_slice_b = tot_elems * sizeof(float);
    const int    sk_room     = (sl.splitk_partials != nullptr && one_slice_b > 0ULL)
                                   ? static_cast<int>(sl.splitk_bytes / one_slice_b)
                                   : 0;
    const int    n_k512      = K >> 9;

    // 1) Large-N projections (e.g. Muse gate_up [39936, 6656]):
    //    BM=64xBN=256xBK=128 32B-scale hits ~742–747 TF @ T=1024; for T<=64 use BM=64xBN=128 for 2x CTAs!
    if (N >= 16384) {
        if (T <= 64) {
            nvfp4_prefill_m4_detail::nvfp4_prefill_m4_bm64_bn128_bk256_32b_kernel<false, 16><<<dim3(gx128, gy64), 256, kSmem80, stream>>>(
                sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1, w32, W_s1, W_s2, Y_bf16, nullptr, T, N, K, 1);
        } else {
            nvfp4_prefill_m4_detail::nvfp4_prefill_m4_bm64_bn256_bk128_32b_kernel<<<dim3(gx256, gy64), 256, kSmem72, stream>>>(
                sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1, w32, W_s1, W_s2, Y_bf16, T, N, K);
        }
        return true;
    }

    // 2) Small-T tail chunks (T <= 128, e.g. T=64): Split-K on BM=64xBN=128xBK=256 fills all 170 SMs!
    if (T <= 128) {
        const int tiles_128 = gx128 * gy64;
        int sk = 1;
        if (tiles_128 < 170 && sk_room >= 2 && n_k512 >= 4) {
            if (n_k512 >= 6 && sk_room >= 6 && tiles_128 <= 85)      sk = 6;
            else if (n_k512 >= 4 && sk_room >= 4 && tiles_128 <= 110) sk = 4;
            else                                                       sk = 2;
        }
        if (sk >= 2) {
            nvfp4_prefill_m4_detail::nvfp4_prefill_m4_bm64_bn128_bk256_32b_kernel<true, 16><<<dim3(gx128, gy64, sk), 256, kSmem80, stream>>>(
                sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1, w32, W_s1, W_s2, Y_bf16, sl.splitk_partials, T, N, K, sk);
            nvfp4_prefill_m4_detail::launch_splitk_reduce(sk, sl.splitk_partials, W_s2, Y_bf16, tot_elems, stream);
        } else {
            nvfp4_prefill_m4_detail::nvfp4_prefill_m4_bm64_bn128_bk256_32b_kernel<false, 16><<<dim3(gx128, gy64), 256, kSmem80, stream>>>(
                sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1, w32, W_s1, W_s2, Y_bf16, nullptr, T, N, K, 1);
        }
        return true;
    }

    // 3) Medium-T chunks (128 < T <= 384, e.g. T=256):
    if (T <= 384) {
        if (K >= 12288 && sk_room >= 2 && n_k512 >= 8) {
            const int sk = (sk_room >= 4) ? 4 : 2;
            nvfp4_prefill_m4_detail::nvfp4_prefill_m4_bm64_bn128_bk256_32b_kernel<true, 16><<<dim3(gx128, gy64, sk), 256, kSmem80, stream>>>(
                sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1, w32, W_s1, W_s2, Y_bf16, sl.splitk_partials, T, N, K, sk);
            nvfp4_prefill_m4_detail::launch_splitk_reduce(sk, sl.splitk_partials, W_s2, Y_bf16, tot_elems, stream);
            return true;
        }
        // Step 5b Salvage #1: only use BN=256 when CTA grid fills RTX 5090 (>=150 CTAs); otherwise BN=128 gives 2x CTAs!
        if (N >= 4096 && gx256 * gy64 >= 150) {
            nvfp4_prefill_m4_detail::nvfp4_prefill_m4_bm64_bn256_bk128_32b_kernel<<<dim3(gx256, gy64), 256, kSmem72, stream>>>(
                sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1, w32, W_s1, W_s2, Y_bf16, T, N, K);
            return true;
        }
        nvfp4_prefill_m4_detail::nvfp4_prefill_m4_bm64_bn128_bk256_32b_kernel<false, 16><<<dim3(gx128, gy64), 256, kSmem80, stream>>>(
            sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1, w32, W_s1, W_s2, Y_bf16, nullptr, T, N, K, 1);
        return true;
    }

    // 4) Full chunks (T > 384, e.g. T=1024, N < 16384):
    //    BM=64xBN=128xBK=256 32B-scale (244 regs, 0B spills, zero Split-K scratch!) beats M2 across
    //    qkv_gate (607 TF), o_proj (596 TF), AND down_proj (679 TF)!
    nvfp4_prefill_m4_detail::nvfp4_prefill_m4_bm64_bn128_bk256_32b_kernel<false, 16><<<dim3(gx128, gy64), 256, kSmem80, stream>>>(
        sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1, w32, W_s1, W_s2, Y_bf16, nullptr, T, N, K, 1);
    return true;
}

// Standard M4-1a GEMM: runs Stage 0 `nvfp4_prequant_2term_x_m4_kernel` + M4 GEMM.
inline bool launch_nvfp4_prefill_m4(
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
    if (!optc_use_muse_prefill_m4()) return false;
    if (T <= 16 || N <= 0 || K < 128 || (K & 127) != 0) return false;
    if (X_bf16 == nullptr || W_q4 == nullptr || W_s1 == nullptr || Y_bf16 == nullptr || scratch_prequant == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(X_bf16) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(W_q4)   & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(W_s1)   &  7u) != 0u) return false;

    nvfp4_prefill_m4_detail::ScratchSlices sl{};
    if (!nvfp4_prefill_m4_detail::partition_scratch(scratch_prequant, scratch_bytes, T, K, sl)) {
        return false;
    }

    const size_t total_g16 = static_cast<size_t>(T) * static_cast<size_t>(K >> 4);
    const unsigned q_grid  = static_cast<unsigned>((total_g16 + 255ULL) / 256ULL);
    nvfp4_prefill_m4_detail::nvfp4_prequant_2term_x_m4_kernel<<<q_grid, 256, 0, stream>>>(
        X_bf16, sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1, total_g16);

    return launch_nvfp4_prefill_m4_from_prequant(
        W_q4, W_s1, W_s2, Y_bf16, T, N, K, scratch_prequant, scratch_bytes, stream);
}

// ============================================================================
// M4-1b Fused Prequant Launchers
// ============================================================================

// Single-pass post_norm + residual + pre_norm + direct 2-Term NVFP4 prequant!
// Matches `launch_post_norm_res_pre_norm_f32w` prefix + `(prequant_scratch, prequant_bytes, emit_prequant, ...)`.
// Always executes the post_norm + residual + pre_norm (writing H_res, optional tap_dst, optional X_next).
// Returns true iff `prequant_scratch` was populated with valid 2-Term NVFP4 for the next GEMM!
inline bool launch_post_norm_res_pre_norm_prequant_m4(
    __nv_bfloat16*       H_res,
    const __nv_bfloat16* sub_out,
    const float*         post_w,
    const float*         pre_w,
    __nv_bfloat16*       X_next,           // may be nullptr when emit_prequant==true (skips BF16 write!)
    int T, int H,
    float post_eps,
    float pre_eps,
    void*  prequant_scratch,
    size_t prequant_bytes,
    bool   emit_prequant = true,
    cudaStream_t stream  = nullptr,
    __nv_bfloat16* tap_dst = nullptr,      // optional: dense if tap_slot < 0, strided if tap_slot >= 0
    int tap_slot = -1,
    int n_taps   = 0
) {
    if (T <= 0 || H <= 0 || (H & 15) != 0 || H_res == nullptr || sub_out == nullptr) return false;

    nvfp4_prefill_m4_detail::ScratchSlices sl{};
    const bool can_pq = emit_prequant && optc_use_muse_fused_prequant() &&
                        (pre_w != nullptr) && (T > 16) && (H >= 128) && ((H & 127) == 0) &&
                        nvfp4_prefill_m4_detail::partition_scratch(prequant_scratch, prequant_bytes, T, H, sl);

    uint32_t* q0 = can_pq ? sl.x_q4_t0 : nullptr;
    uint8_t*  s0 = can_pq ? sl.x_s1_t0 : nullptr;
    uint32_t* q1 = can_pq ? sl.x_q4_t1 : nullptr;
    uint8_t*  s1 = can_pq ? sl.x_s1_t1 : nullptr;

    if (H <= 4096) {
        nvfp4_prefill_m4_detail::post_norm_res_pre_norm_prequant_m4_regcache_kernel<256><<<T, 256, 0, stream>>>(
            H_res, sub_out, post_w, pre_w, X_next, q0, s0, q1, s1, tap_dst,
            T, H, tap_slot, n_taps, post_eps, pre_eps);
    } else if (H <= 8192) {
        nvfp4_prefill_m4_detail::post_norm_res_pre_norm_prequant_m4_regcache_kernel<512><<<T, 512, 0, stream>>>(
            H_res, sub_out, post_w, pre_w, X_next, q0, s0, q1, s1, tap_dst,
            T, H, tap_slot, n_taps, post_eps, pre_eps);
    } else {
        nvfp4_prefill_m4_detail::post_norm_res_pre_norm_prequant_m4_loop_kernel<<<T, 256, 0, stream>>>(
            H_res, sub_out, post_w, pre_w, X_next, q0, s0, q1, s1, tap_dst,
            T, H, tap_slot, n_taps, post_eps, pre_eps);
    }
    return can_pq;
}

// Single-pass packed SwiGLU (`silu(gate) * up`) + direct 2-Term NVFP4 prequant!
// Returns true iff `prequant_scratch` was populated with valid 2-Term NVFP4 for `down_proj`!
inline bool launch_swiglu_packed_prequant_m4(
    const __nv_bfloat16* gate_up,          // [T, 2*I]
    __nv_bfloat16*       out,              // [T, I], may be nullptr when emit_prequant==true (skips BF16 write!)
    int T, int I,
    void*  prequant_scratch,
    size_t prequant_bytes,
    bool   emit_prequant = true,
    cudaStream_t stream  = nullptr
) {
    if (T <= 0 || I <= 0 || (I & 15) != 0 || gate_up == nullptr) return false;

    nvfp4_prefill_m4_detail::ScratchSlices sl{};
    const bool can_pq = emit_prequant && optc_use_muse_fused_prequant() &&
                        (T > 16) && (I >= 128) && ((I & 127) == 0) &&
                        nvfp4_prefill_m4_detail::partition_scratch(prequant_scratch, prequant_bytes, T, I, sl);

    if (!can_pq && out == nullptr) return false;

    const int n_g16 = I >> 4;
    const dim3 grid(static_cast<unsigned>((n_g16 + 255) / 256), static_cast<unsigned>(T));
    nvfp4_prefill_m4_detail::swiglu_packed_prequant_m4_kernel<<<grid, 256, 0, stream>>>(
        gate_up, out,
        can_pq ? sl.x_q4_t0 : nullptr,
        can_pq ? sl.x_s1_t0 : nullptr,
        can_pq ? sl.x_q4_t1 : nullptr,
        can_pq ? sl.x_s1_t1 : nullptr,
        T, I);
    return can_pq;
}

} // namespace optc::kernels
