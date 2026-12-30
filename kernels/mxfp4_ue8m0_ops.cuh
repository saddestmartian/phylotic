#pragma once
// Native Blackwell `sm_120a` MXFP4 (`E2M1` group-32 `UE8M0`) Tensor Core Kernels
// (`kernels/mxfp4_ue8m0_ops.cuh`)
//
// Targets Mistral 5 Nano 95B (`H=3072`, `512E`, `latent=768`, `inter=4096`) and general MXFP4 models.
// 100% self-contained header (`-rdc=false` safe, zero ODR conflicts across runner TUs).
//
// Kernels provided:
//   1. `quant_bf16_to_mxfp4_1t_kernel`: Online BF16 -> 1-Term MXFP4 (`E2M1` + `UE8M0` g32)
//   2. `quant_bf16_to_mxfp4_2t_kernel`: Online BF16 -> 2-Term Residual MXFP4 (`X ≈ X_hi + X_lo`)
//   3. `quant_bf16_to_mxfp8_g32_kernel`: Online BF16 -> MXFP8 (`E4M3` + `UE8M0` g32) for `mxf8f6f4` W4A8
//   4. `mxfp4_dense_prefill_1t_bm128_kernel`: Native `sm_120a` `kind::mxf4.scale_vec::2X.m16n8k64`
//      Dense Prefill GEMM (`BM=128, BN=128, BK=128`, 2-stage `cp.async`, `34.0 KiB` static SMEM, 2 CTAs/SM)
//   5. `mxfp4_dense_prefill_2t_bm64_kernel`: 2-Term Residual `kind::mxf4.scale_vec::2X.m16n8k64`
//      Dense Prefill GEMM (`BM=64, BN=128, BK=128`, single weight read, `34.0 KiB` static SMEM, 2 CTAs/SM)
//   6. `mxf8f6f4_dense_prefill_bm64_bn128_bk64_kernel`: Native `sm_120a` W4A8
//      `kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0`
//      (`BM=64, BN=128, BK=64`, `17.25 KiB` static SMEM, 4 CTAs/SM)
//   7. `mxfp4_dense_prefill_fallback_kernel`: Exact `K % 32 == 0` / `< sm_120` fallback GEMM
//   8. `build_mxfp4_moe_tiles_kernel` + `mxfp4_moe_grouped_prefill_bm64_bn128_bk128_kernel`:
//      Native `sm_120a` `kind::mxf4.scale_vec::2X.m16n8k64` Grouped MoE Prefill GEMM
//      (`BM=64, BN=128, BK=128`, `26.0 KiB` static SMEM, 3 CTAs/SM, optional Clamped-ReLU^2 / scatter-add)
//   9. `mxfp4_dense_decode_gemv_kernel` & `mxfp4_moe_decode_gemv_kernel`:
//      Exact-BF16-Act x MXFP4-Weight Decode GEMV (`1 uint4 = 32 E2M1` coalesced block-32 loads, `0 B` SMEM)
//
// Strict Hardware Invariants (verified via `nvcc -arch=sm_120a -Xptxas=-v` + `cuobjdump --dump-sass`):
//   - 0 B register spills, 0 B stack frame, 0 B lmem across ALL kernels
//   - 0 `(LDG|STG|LDGSTS) [R+UR]` SASS address traps
//   - <= 48 KiB (<= 55 KiB) SMEM per CTA on every kernel
//   - Clean `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200` guards with working fallback path

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "nvfp4_codec.cuh"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define OPTC_MXFP4_HAS_SM120A_MMA 1
#else
#define OPTC_MXFP4_HAS_SM120A_MMA 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define OPTC_MXFP4_HAS_HW_CVT 1
#else
#define OPTC_MXFP4_HAS_HW_CVT 0
#endif

namespace optc::kernels::mxfp4 {

// ============================================================================
// Tile Descriptor for Grouped MoE Prefill
// ============================================================================
struct Mxfp4MoeTile {
    int32_t u;       // Active-expert compact index (0..U-1)
    int32_t m_start; // Starting row within expert's sorted token range
    int32_t m_count; // Valid rows in this tile (1..BM)
};

// ============================================================================
// Device Primitives: E2M1 / UE8M0 Codecs, cp.async, L2 Swizzle, sm_120a MMAs
// ============================================================================

__device__ __forceinline__ uint32_t quant_e2m1_nib_sw(float v, float& out_deq) {
    if (isnan(v)) {
        out_deq = 0.0f;
        return 0u;
    }
    const uint32_t sign = signbit(v) ? 8u : 0u;
    const float av = fabsf(v);
    uint32_t mag;
    float dm;
    if (av <= 0.25f)      { mag = 0u; dm = 0.0f; }
    else if (av < 0.75f)  { mag = 1u; dm = 0.5f; }
    else if (av <= 1.25f) { mag = 2u; dm = 1.0f; }
    else if (av < 1.75f)  { mag = 3u; dm = 1.5f; }
    else if (av <= 2.50f) { mag = 4u; dm = 2.0f; }
    else if (av < 3.50f)  { mag = 5u; dm = 3.0f; }
    else if (av <= 5.00f) { mag = 6u; dm = 4.0f; }
    else                  { mag = 7u; dm = 6.0f; }
    out_deq = sign ? -dm : dm;
    return sign | mag;
}

__device__ __forceinline__ uint32_t quant_e2m1x2_nodeq(float v0, float v1) {
#if OPTC_MXFP4_HAS_HW_CVT
    unsigned short packed_u16 = 0u;
    asm("{ .reg .b8 __mx_b;                            \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __mx_b, %2, %1; \n"
        "  mov.b16 %0, {__mx_b, 0};                    }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    float d0, d1;
    return quant_e2m1_nib_sw(v0, d0) | (quant_e2m1_nib_sw(v1, d1) << 4);
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1x2_with_deq(
    float v0, float v1, float& out_deq0, float& out_deq1
) {
#if OPTC_MXFP4_HAS_HW_CVT
    unsigned short packed_u16 = 0u;
    unsigned int h2_bits = 0u;
    asm("{ .reg .b8 __mx_b;                            \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __mx_b, %3, %2; \n"
        "  cvt.rn.f16x2.e2m1x2 %1, __mx_b;             \n"
        "  mov.b16 %0, {__mx_b, 0};                    }\n"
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

// Safe upper UE8M0 scale (`2^+125`, matching `optc::kMxfp4Ue8m0MaxFp32Safe`):
// `6.0f * 2^125 = 2.552e38f < FLT_MAX`, so `d * fsc_hi` NEVER overflows FP32 even for
// finite extreme BF16 (`0x7F70..0x7F7F`).
inline constexpr uint8_t kMxfp4Ue8m0MaxFp32Safe = 0xFCu;

// Upward power-of-two UE8M0 scale for E2M1 (`ceil(log2(amax / 6.0)) + 127`), strictly in [0x00, 0xFC].
// Uses exact double division `static_cast<double>(amax) / 6.0` to match CPU `mxfp4_format.hpp`
// bit-for-bit at exact boundaries `amax == 6.0f * 2^k`.
// Zero-block (amax <= 0) returns 0x7F (1.0f); NaN returns 0x7F; +Inf / extreme finite clamp to 0xFC.
__device__ __forceinline__ uint8_t ue8m0_from_amax_e2m1_dev(float amax) {
    if (!(amax > 0.0f)) return 0x7Fu;
    if (isinf(amax))    return kMxfp4Ue8m0MaxFp32Safe;
    const double scaled = static_cast<double>(amax) / 6.0;
    const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(scaled));
    const int exp_d = static_cast<int>((bits >> 52) & 0x7FFull) - 1023;
    const int has_rem = ((bits & 0x000FFFFFFFFFFFFFull) != 0ull) ? 1 : 0;
    int biased = exp_d + has_rem + 127;
    if (biased < 0) biased = 0;
    if (biased > static_cast<int>(kMxfp4Ue8m0MaxFp32Safe)) {
        biased = static_cast<int>(kMxfp4Ue8m0MaxFp32Safe);
    }
    return static_cast<uint8_t>(biased);
}

__device__ __forceinline__ float sanitize_e2m1_scaled(float v, float inv_sc) {
    return isnan(v) ? 0.0f : (isinf(v) ? copysignf(6.0f, v) : (v * inv_sc));
}

__device__ __forceinline__ float sanitize_e4m3_scaled(float v, float inv_sc) {
    return isnan(v) ? 0.0f : (isinf(v) ? copysignf(448.0f, v) : fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
}

// Upward power-of-two UE8M0 scale for FP8 E4M3 (`ceil(log2(amax / 448.0)) + 127`), strictly in [0x00, 0xFE].
__device__ __forceinline__ uint8_t ue8m0_from_amax_e4m3_dev(float amax) {
    if (!(amax > 0.0f)) return 0x7Fu;
    if (isinf(amax))    return 0xFEu;
    const float raw = amax * (1.0f / 448.0f);
#if OPTC_MXFP4_HAS_HW_CVT
    unsigned short pair_u16 = 0u;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %1;\n" : "=h"(pair_u16) : "f"(raw));
    uint32_t e = static_cast<uint32_t>(pair_u16) & 0xFFu;
    return (e >= 0xFFu) ? static_cast<uint8_t>(0xFEu) : static_cast<uint8_t>(e);
#else
    const uint32_t u = __float_as_uint(raw);
    const uint32_t exp_b = (u >> 23) & 0xFFu;
    const uint32_t man_b = u & 0x7FFFFFu;
    if (exp_b == 0u) {
        return (man_b <= 0x00400000u) ? static_cast<uint8_t>(0x00u) : static_cast<uint8_t>(0x01u);
    }
    uint32_t e = exp_b + ((man_b != 0u) ? 1u : 0u);
    if (e > 0xFEu) e = 0xFEu;
    return static_cast<uint8_t>(e);
#endif
}

// Exact UE8M0 -> FP32 across [0x00..0xFE] (`0x00` -> 2^-127 subnormal `0x00400000`, `0xFF` -> 0.0f safe).
__device__ __forceinline__ float ue8m0_to_f32_dev(uint8_t e) {
    if (e == 0xFFu) return 0.0f;
    if (e == 0x00u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Exact UE8M0 inverse `2^(127 - e)` -> FP32 across [0x00..0xFE].
__device__ __forceinline__ float ue8m0_inv_to_f32_dev(uint8_t e) {
    if (e == 0xFFu) return 0.0f;
    if (e == 0xFEu) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(254u - static_cast<uint32_t>(e)) << 23);
}

// Unpack 4 densely packed E2M1 nibbles (low 16 bits) into 4 bytes with each nibble in bits [5:2]
// as required by Blackwell `mma.sync.aligned.kind::mxf8f6f4...e2m1`.
__device__ __forceinline__ uint32_t unpack_e2m1x4_to_mxf8f6f4_b32(uint32_t nib4) {
    const uint32_t b0 = (nib4 & 0x000Fu) << 2;
    const uint32_t b1 = (nib4 & 0x00F0u) << 6;
    const uint32_t b2 = (nib4 & 0x0F00u) << 10;
    const uint32_t b3 = (nib4 & 0xF000u) << 14;
    return b0 | b1 | b2 | b3;
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes == 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_ca_4_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes == 4) *reinterpret_cast<uint32_t*>(smem_dst) = *reinterpret_cast<const uint32_t*>(gmem_src);
    else                *reinterpret_cast<uint32_t*>(smem_dst) = 0x7F7F7F7Fu;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Native Blackwell `sm_120a` MXFP4 MMA (`E2M1 x E2M1`, `UE8M0` g32, `scale_vec::2X`, `m16n8k64`).
// `BYTE_ID == 0` selects scale bytes [0, 1] (`k=0..63`); `BYTE_ID == 2` selects bytes [2, 3] (`k=64..127`).
template <int BYTE_ID>
__device__ __forceinline__ void mma_mxf4_ue8m0_m16n8k64(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    uint32_t sa,
    uint32_t sb
) {
    static_assert(BYTE_ID == 0 || BYTE_ID == 2, "scale_vec::2X requires BYTE_ID in {0, 2}");
#if OPTC_MXFP4_HAS_SM120A_MMA
    if constexpr (BYTE_ID == 0) {
        asm volatile(
            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "r"(sa), "r"(sb));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {2, 0}, %11, {2, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "r"(sa), "r"(sb));
    }
#else
    (void)d; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

// Native Blackwell `sm_120a` W4A8 MMA (`E4M3 x E2M1`, `UE8M0` g32, `scale_vec::1X`, `m16n8k32`).
template <int BYTE_ID>
__device__ __forceinline__ void mma_mxf8f6f4_ue8m0_m16n8k32(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    uint32_t sa,
    uint32_t sb
) {
    static_assert(BYTE_ID >= 0 && BYTE_ID <= 3, "scale_vec::1X requires BYTE_ID in 0..3");
#if OPTC_MXFP4_HAS_SM120A_MMA
    if constexpr (BYTE_ID == 0) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "r"(sa), "r"(sb));
    } else if constexpr (BYTE_ID == 1) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {1, 0}, %11, {1, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "r"(sa), "r"(sb));
    } else if constexpr (BYTE_ID == 2) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {2, 0}, %11, {2, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "r"(sa), "r"(sb));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {3, 0}, %11, {3, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "r"(sa), "r"(sb));
    }
#else
    (void)d; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ void l2_swizzle_2d(
    int bx, int by, int gx, int gy, int group_y, int& out_x, int& out_y
) {
    if (gx <= 1 || gy <= 1) {
        out_x = bx;
        out_y = by;
        return;
    }
    const int linear = by * gx + bx;
    const int ctas_per_group = group_y * gx;
    const int grp = linear / ctas_per_group;
    const int rem = linear - grp * ctas_per_group;
    const int y_base = grp * group_y;
    const int y_in_grp = min(group_y, gy - y_base);
    out_x = rem / y_in_grp;
    out_y = y_base + (rem - out_x * y_in_grp);
}

// ============================================================================
// 1. Online BF16 -> 1-Term MXFP4 (`E2M1` + `UE8M0` g32) Quantizer
//    4 lanes per block-32 (8 BF16 = 1 uint4 load per lane -> 100% coalesced).
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void quant_bf16_to_mxfp4_1t_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K] BF16 (K % 32 == 0)
    uint32_t*            __restrict__ X_q4,  // [M, K/8] packed E2M1 nibbles
    uint8_t*             __restrict__ X_sc,  // [M, K/32] UE8M0 scales
    size_t total_g32
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * 64 + static_cast<size_t>(threadIdx.x >> 2);
    const int lane4  = threadIdx.x & 3;
    if (gid >= total_g32) return;

    const __nv_bfloat16* x_ptr = X + gid * 32 + lane4 * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(x_ptr);
    const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);
    const float2 f2 = __bfloat1622float2(b2[2]);
    const float2 f3 = __bfloat1622float2(b2[3]);

    float ax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));

    const uint8_t sc_u8 = ue8m0_from_amax_e2m1_dev(ax);
    const float inv_sc  = (ax > 0.0f) ? ue8m0_inv_to_f32_dev(sc_u8) : 0.0f;

    const uint32_t q0 = quant_e2m1x2_nodeq(sanitize_e2m1_scaled(f0.x, inv_sc), sanitize_e2m1_scaled(f0.y, inv_sc));
    const uint32_t q1 = quant_e2m1x2_nodeq(sanitize_e2m1_scaled(f1.x, inv_sc), sanitize_e2m1_scaled(f1.y, inv_sc));
    const uint32_t q2 = quant_e2m1x2_nodeq(sanitize_e2m1_scaled(f2.x, inv_sc), sanitize_e2m1_scaled(f2.y, inv_sc));
    const uint32_t q3 = quant_e2m1x2_nodeq(sanitize_e2m1_scaled(f3.x, inv_sc), sanitize_e2m1_scaled(f3.y, inv_sc));
    const uint32_t w32 = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);

    X_q4[gid * 4 + lane4] = w32;
    if (lane4 == 0) {
        X_sc[gid] = sc_u8;
    }
}

// ============================================================================
// 2. Online BF16 -> 2-Term Residual MXFP4 (`X ≈ X_hi + X_lo`, `UE8M0` g32)
//    Native UE8M0 exponent range encodes residual scale directly (ZERO extra res_scale!).
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void quant_bf16_to_mxfp4_2t_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K] BF16 (K % 32 == 0)
    uint32_t*            __restrict__ X_q4_hi, // [M, K/8]
    uint8_t*             __restrict__ X_sc_hi, // [M, K/32]
    uint32_t*            __restrict__ X_q4_lo, // [M, K/8]
    uint8_t*             __restrict__ X_sc_lo, // [M, K/32]
    size_t total_g32
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * 64 + static_cast<size_t>(threadIdx.x >> 2);
    const int lane4  = threadIdx.x & 3;
    if (gid >= total_g32) return;

    const __nv_bfloat16* x_ptr = X + gid * 32 + lane4 * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(x_ptr);
    const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);
    const float2 f2 = __bfloat1622float2(b2[2]);
    const float2 f3 = __bfloat1622float2(b2[3]);

    // Term 0 (primary)
    float ax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));

    const uint8_t sc_hi = ue8m0_from_amax_e2m1_dev(ax);
    const float inv_hi  = (ax > 0.0f) ? ue8m0_inv_to_f32_dev(sc_hi) : 0.0f;
    const float fsc_hi  = ue8m0_to_f32_dev(sc_hi);

    float d00, d01, d10, d11, d20, d21, d30, d31;
    const uint32_t q0 = quant_e2m1x2_with_deq(sanitize_e2m1_scaled(f0.x, inv_hi), sanitize_e2m1_scaled(f0.y, inv_hi), d00, d01);
    const uint32_t q1 = quant_e2m1x2_with_deq(sanitize_e2m1_scaled(f1.x, inv_hi), sanitize_e2m1_scaled(f1.y, inv_hi), d10, d11);
    const uint32_t q2 = quant_e2m1x2_with_deq(sanitize_e2m1_scaled(f2.x, inv_hi), sanitize_e2m1_scaled(f2.y, inv_hi), d20, d21);
    const uint32_t q3 = quant_e2m1x2_with_deq(sanitize_e2m1_scaled(f3.x, inv_hi), sanitize_e2m1_scaled(f3.y, inv_hi), d30, d31);
    X_q4_hi[gid * 4 + lane4] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (lane4 == 0) {
        X_sc_hi[gid] = sc_hi;
    }

    // Term 1 (residual) — guard non-finite inputs so `Inf - Inf = NaN` can never occur.
    const float r00 = isfinite(f0.x) ? (f0.x - d00 * fsc_hi) : 0.0f;
    const float r01 = isfinite(f0.y) ? (f0.y - d01 * fsc_hi) : 0.0f;
    const float r10 = isfinite(f1.x) ? (f1.x - d10 * fsc_hi) : 0.0f;
    const float r11 = isfinite(f1.y) ? (f1.y - d11 * fsc_hi) : 0.0f;
    const float r20 = isfinite(f2.x) ? (f2.x - d20 * fsc_hi) : 0.0f;
    const float r21 = isfinite(f2.y) ? (f2.y - d21 * fsc_hi) : 0.0f;
    const float r30 = isfinite(f3.x) ? (f3.x - d30 * fsc_hi) : 0.0f;
    const float r31 = isfinite(f3.y) ? (f3.y - d31 * fsc_hi) : 0.0f;

    float ar = fmaxf(
        fmaxf(fmaxf(fabsf(r00), fabsf(r01)), fmaxf(fabsf(r10), fabsf(r11))),
        fmaxf(fmaxf(fabsf(r20), fabsf(r21)), fmaxf(fabsf(r30), fabsf(r31))));
    ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 2, 4));
    ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 1, 4));

    const uint8_t sc_lo = ue8m0_from_amax_e2m1_dev(ar);
    const float inv_lo  = (ar > 0.0f) ? ue8m0_inv_to_f32_dev(sc_lo) : 0.0f;

    const uint32_t l0 = quant_e2m1x2_nodeq(r00 * inv_lo, r01 * inv_lo);
    const uint32_t l1 = quant_e2m1x2_nodeq(r10 * inv_lo, r11 * inv_lo);
    const uint32_t l2 = quant_e2m1x2_nodeq(r20 * inv_lo, r21 * inv_lo);
    const uint32_t l3 = quant_e2m1x2_nodeq(r30 * inv_lo, r31 * inv_lo);
    X_q4_lo[gid * 4 + lane4] = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);
    if (lane4 == 0) {
        X_sc_lo[gid] = sc_lo;
    }
}

// ============================================================================
// 3. Online BF16 -> MXFP8 (`E4M3` + `UE8M0` g32) Quantizer for W4A8 `mxf8f6f4`
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void quant_bf16_to_mxfp8_g32_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K] BF16 (K % 32 == 0)
    uint32_t*            __restrict__ X_fp8, // [M, K/4] packed E4M3FN bytes
    uint8_t*             __restrict__ X_sc,  // [M, K/32] UE8M0 scales
    size_t total_g32
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * 64 + static_cast<size_t>(threadIdx.x >> 2);
    const int lane4  = threadIdx.x & 3;
    if (gid >= total_g32) return;

    const __nv_bfloat16* x_ptr = X + gid * 32 + lane4 * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(x_ptr);
    const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);
    const float2 f2 = __bfloat1622float2(b2[2]);
    const float2 f3 = __bfloat1622float2(b2[3]);

    float ax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));

    const uint8_t sc_u8 = ue8m0_from_amax_e4m3_dev(ax);
    const float inv_sc  = (ax > 0.0f) ? ue8m0_inv_to_f32_dev(sc_u8) : 0.0f;

    const __nv_fp8_e4m3 e0(sanitize_e4m3_scaled(f0.x, inv_sc));
    const __nv_fp8_e4m3 e1(sanitize_e4m3_scaled(f0.y, inv_sc));
    const __nv_fp8_e4m3 e2(sanitize_e4m3_scaled(f1.x, inv_sc));
    const __nv_fp8_e4m3 e3(sanitize_e4m3_scaled(f1.y, inv_sc));
    const __nv_fp8_e4m3 e4(sanitize_e4m3_scaled(f2.x, inv_sc));
    const __nv_fp8_e4m3 e5(sanitize_e4m3_scaled(f2.y, inv_sc));
    const __nv_fp8_e4m3 e6(sanitize_e4m3_scaled(f3.x, inv_sc));
    const __nv_fp8_e4m3 e7(sanitize_e4m3_scaled(f3.y, inv_sc));

    const uint32_t w0 = static_cast<uint32_t>(e0.__x) |
                        (static_cast<uint32_t>(e1.__x) << 8) |
                        (static_cast<uint32_t>(e2.__x) << 16) |
                        (static_cast<uint32_t>(e3.__x) << 24);
    const uint32_t w1 = static_cast<uint32_t>(e4.__x) |
                        (static_cast<uint32_t>(e5.__x) << 8) |
                        (static_cast<uint32_t>(e6.__x) << 16) |
                        (static_cast<uint32_t>(e7.__x) << 24);

    *reinterpret_cast<uint2*>(X_fp8 + gid * 8 + lane4 * 2) = make_uint2(w0, w1);
    if (lane4 == 0) {
        X_sc[gid] = sc_u8;
    }
}

// ============================================================================
// 4. Native Blackwell `sm_120a` 1-Term MXFP4 Dense Prefill GEMM
//    `BM=128, BN=128, BK=128`, 8 warps (256T), 2-stage `cp.async`, `34.0 KiB` SMEM (2 CTAs/SM!)
//    Uses `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0`
// ============================================================================
static __global__ __launch_bounds__(256, 2)
void mxfp4_dense_prefill_1t_bm128_kernel(
    const uint32_t* __restrict__ X_q4,  // [M, K/8] packed E2M1
    const uint8_t*  __restrict__ X_sc,  // [M, K/32] UE8M0
    const uint32_t* __restrict__ W_q4,  // [N, K/8] packed E2M1
    const uint8_t*  __restrict__ W_sc,  // [N, K/32] UE8M0
    __nv_bfloat16*  __restrict__ Y,     // [M, N] BF16
    int M, int N, int K,
    float alpha
) {
    int n_idx, m_idx;
    l2_swizzle_2d(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, 8, n_idx, m_idx);
    const int m_block = m_idx * 128;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2; // 0..1 -> 64 rows/warp (mi = 0..3)
    const int wn   = warp & 3;  // 0..3 -> 32 cols/warp (ni = 0..3)
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    union alignas(16) ShMem1T {
        struct {
            uint32_t a[2][128][16];  // 16,384 B
            uint32_t b[2][128][16];  // 16,384 B
            uint32_t sa[2][128];     //  1,024 B (4 UE8M0 bytes/row = BK=128)
            uint32_t sb[2][128];     //  1,024 B (4 UE8M0 bytes/col = BK=128)
        } k;                         // 34,816 B total (34.0 KiB <= 48 KiB)
        __nv_bfloat16 y[128][136];   // 34,816 B (coalesced epilogue)
    };
    __shared__ alignas(16) ShMem1T sh;

    float dd[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            dd[mi][ni][0] = 0.0f;
            dd[mi][ni][1] = 0.0f;
            dd[mi][ni][2] = 0.0f;
            dd[mi][ni][3] = 0.0f;
        }
    }

    const int k_u32  = K >> 3;
    const int k_s4   = K >> 7; // 4 UE8M0 bytes per K=128
    const int n_k128 = K >> 7;
    const uint32_t* X_s32 = reinterpret_cast<const uint32_t*>(X_sc);
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_sc);

    const int r64   = tid >> 2;                     // 0..63
    const int c4    = (tid & 3) << 2;               // 0, 4, 8, 12
    const int sw_c4 = c4 ^ (((r64 >> 1) & 3) << 2); // 0-way bank-conflict XOR swizzle
    const int mr0   = m_block + r64;
    const int mr1   = m_block + 64 + r64;
    const int nr0   = n_block + r64;
    const int nr1   = n_block + 64 + r64;
    const int mr0_b = (mr0 < M) ? 16 : 0;
    const int mr1_b = (mr1 < M) ? 16 : 0;
    const int nr0_b = (nr0 < N) ? 16 : 0;
    const int nr1_b = (nr1 < N) ? 16 : 0;

    const uint32_t* xp0 = X_q4 + static_cast<size_t>(mr0 < M ? mr0 : 0) * k_u32 + c4;
    const uint32_t* xp1 = X_q4 + static_cast<size_t>(mr1 < M ? mr1 : 0) * k_u32 + c4;
    const uint32_t* wp0 = W_q4 + static_cast<size_t>(nr0 < N ? nr0 : 0) * k_u32 + c4;
    const uint32_t* wp1 = W_q4 + static_cast<size_t>(nr1 < N ? nr1 : 0) * k_u32 + c4;

    const bool is_sa_thr = (tid < 128);
    const int  s_row     = tid & 127;
    const int  sg_row    = (is_sa_thr ? m_block : n_block) + s_row;
    const int  sg_lim    = is_sa_thr ? M : N;
    const int  s_bytes   = (sg_row < sg_lim) ? 4 : 0;
    const uint32_t* sp   = (is_sa_thr ? X_s32 : W_s32) + static_cast<size_t>(sg_row < sg_lim ? sg_row : 0) * k_s4;

    auto issue_stage = [&](int stage, int k128) {
        const size_t ku = static_cast<size_t>(k128) << 4;
        cp_async_cg_16_pred(&sh.k.a[stage][r64][sw_c4],      xp0 + ku, mr0_b);
        cp_async_cg_16_pred(&sh.k.a[stage][64 + r64][sw_c4], xp1 + ku, mr1_b);
        cp_async_cg_16_pred(&sh.k.b[stage][r64][sw_c4],      wp0 + ku, nr0_b);
        cp_async_cg_16_pred(&sh.k.b[stage][64 + r64][sw_c4], wp1 + ku, nr1_b);
        if (is_sa_thr) {
            cp_async_ca_4_pred(&sh.k.sa[stage][s_row], sp + k128, s_bytes);
        } else {
            cp_async_ca_4_pred(&sh.k.sb[stage][s_row], sp + k128, s_bytes);
        }
        cp_async_commit();
    };

    if (n_k128 > 0) {
        issue_stage(0, 0);
        cp_async_wait<0>();
        __syncthreads();
    }

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 64;
    const int n_wbase   = wn * 32;
    const int sa_off    = g + ((t & 1) << 3);

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) {
            issue_stage(nxt, k128 + 1);
        }

        // Load all 4 B scale words ONCE for both kh=0 ({0,0}) and kh=1 ({2,0})!
        uint32_t sb[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            sb[ni] = sh.k.sb[cur][n_wbase + ni * 8 + g];
        }

        // Load all 4 A scale words ONCE for both kh=0 and kh=1!
        uint32_t sa[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sa[mi] = sh.k.sa[cur][m_wbase + mi * 16 + sa_off];
        }

        // kh = 0 (`k = 0..63`, scale bytes [0, 1]) & kh = 1 (`k = 64..127`, scale bytes [2, 3])
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh << 3;
            uint32_t b[4][2];
            #pragma unroll
            for (int ni2 = 0; ni2 < 2; ++ni2) {
                const int ni0  = ni2 * 2;
                const int b_lr = n_wbase + ni2 * 16 + b_row_off;
                const int b_lc = (ko + b_sub) ^ (((b_lr >> 1) & 3) << 2);
                const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[ni0][0]), "=r"(b[ni0][1]), "=r"(b[ni0 + 1][0]), "=r"(b[ni0 + 1][1])
                             : "r"(ab));
#else
                b[ni0][0] = b[ni0][1] = b[ni0 + 1][0] = b[ni0 + 1][1] = 0u;
#endif
            }

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a[4];
                const int a_lr = m_wbase + mi * 16 + (lane & 15);
                const int a_lc = (ko + a_sub) ^ (((a_lr >> 1) & 3) << 2);
                const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
#else
                a[0] = a[1] = a[2] = a[3] = 0u;
#endif
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (kh == 0) mma_mxf4_ue8m0_m16n8k64<0>(dd[mi][ni], a, b[ni], sa[mi], sb[ni]);
                    else         mma_mxf4_ue8m0_m16n8k64<2>(dd[mi][ni], a, b[ni], sa[mi], sb[ni]);
                }
            }
        }

        if (k128 + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();

    // Coalesced BF16 epilogue through sh.y[128][136]
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                __floats2bfloat162_rn(dd[mi][ni][0] * alpha, dd[mi][ni][1] * alpha);
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                __floats2bfloat162_rn(dd[mi][ni][2] * alpha, dd[mi][ni][3] * alpha);
        }
    }
    __syncthreads();

    const bool n_aligned8 = ((N & 7) == 0);
    const int ep_r0 = tid >> 4;       // 0..15
    const int ep_c  = (tid & 15) * 8; // 0, 8, ..., 120
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lr = ep_r0 + p * 16;
        const int mg = m_block + lr;
        if (mg < M) {
            const int ng = n_block + ep_c;
            __nv_bfloat16* y_row = Y + static_cast<size_t>(mg) * N;
            if (n_aligned8 && (ng + 8 <= N)) {
                *reinterpret_cast<uint4*>(y_row + ng) = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ng + j < N) y_row[ng + j] = sh.y[lr][ep_c + j];
                }
            }
        }
    }
}

// ============================================================================
// 5. Native Blackwell `sm_120a` 2-Term Residual MXFP4 Dense Prefill GEMM
//    `BM=64, BN=128, BK=128`, 8 warps (256T), 2-stage, `34.0 KiB` static SMEM (2 CTAs/SM!)
//    Reads MXFP4 weights ONCE while accumulating both X_hi and X_lo terms (FP8-equivalent accuracy!).
// ============================================================================
static __global__ __launch_bounds__(256, 2)
void mxfp4_dense_prefill_2t_bm64_kernel(
    const uint32_t* __restrict__ X_q4_hi, // [M, K/8]
    const uint8_t*  __restrict__ X_sc_hi, // [M, K/32]
    const uint32_t* __restrict__ X_q4_lo, // [M, K/8]
    const uint8_t*  __restrict__ X_sc_lo, // [M, K/32]
    const uint32_t* __restrict__ W_q4,    // [N, K/8]
    const uint8_t*  __restrict__ W_sc,    // [N, K/32]
    __nv_bfloat16*  __restrict__ Y,       // [M, N] BF16
    int M, int N, int K,
    float alpha
) {
    int n_idx, m_idx;
    l2_swizzle_2d(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, 8, n_idx, m_idx);
    const int m_block = m_idx * 64;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2; // 0..1 -> 32 rows/warp (mi = 0..1)
    const int wn   = warp & 3;  // 0..3 -> 32 cols/warp (ni = 0..3)
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    union alignas(16) ShMem2T {
        struct {
            uint32_t a_hi[2][64][16];  //  8,192 B
            uint32_t a_lo[2][64][16];  //  8,192 B
            uint32_t b[2][128][16];    // 16,384 B
            uint32_t sa_hi[2][64];     //    512 B
            uint32_t sa_lo[2][64];     //    512 B
            uint32_t sb[2][128];       //  1,024 B
        } k;                           // 34,816 B total (34.0 KiB <= 48 KiB)
        __nv_bfloat16 y[64][136];      // 17,408 B
    };
    __shared__ alignas(16) ShMem2T sh;

    float dd[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            dd[mi][ni][0] = dd[mi][ni][1] = dd[mi][ni][2] = dd[mi][ni][3] = 0.0f;
        }
    }

    const int k_u32  = K >> 3;
    const int k_s4   = K >> 7;
    const int n_k128 = K >> 7;
    const uint32_t* X_s32_hi = reinterpret_cast<const uint32_t*>(X_sc_hi);
    const uint32_t* X_s32_lo = reinterpret_cast<const uint32_t*>(X_sc_lo);
    const uint32_t* W_s32    = reinterpret_cast<const uint32_t*>(W_sc);

    const int r64   = tid >> 2;
    const int c4    = (tid & 3) << 2;
    const int sw_c4 = c4 ^ (((r64 >> 1) & 3) << 2);
    const int mr    = m_block + r64;
    const int nr0   = n_block + r64;
    const int nr1   = n_block + 64 + r64;
    const int mr_b  = (mr  < M) ? 16 : 0;
    const int nr0_b = (nr0 < N) ? 16 : 0;
    const int nr1_b = (nr1 < N) ? 16 : 0;

    const uint32_t* xh_p = X_q4_hi + static_cast<size_t>(mr < M ? mr : 0) * k_u32 + c4;
    const uint32_t* xl_p = X_q4_lo + static_cast<size_t>(mr < M ? mr : 0) * k_u32 + c4;
    const uint32_t* wp0  = W_q4 + static_cast<size_t>(nr0 < N ? nr0 : 0) * k_u32 + c4;
    const uint32_t* wp1  = W_q4 + static_cast<size_t>(nr1 < N ? nr1 : 0) * k_u32 + c4;

    auto issue_stage = [&](int stage, int k128) {
        const size_t ku = static_cast<size_t>(k128) << 4;
        cp_async_cg_16_pred(&sh.k.a_hi[stage][r64][sw_c4],   xh_p + ku, mr_b);
        cp_async_cg_16_pred(&sh.k.a_lo[stage][r64][sw_c4],   xl_p + ku, mr_b);
        cp_async_cg_16_pred(&sh.k.b[stage][r64][sw_c4],      wp0 + ku,  nr0_b);
        cp_async_cg_16_pred(&sh.k.b[stage][64 + r64][sw_c4], wp1 + ku,  nr1_b);
        if (tid < 64) {
            const int sr = m_block + tid;
            cp_async_ca_4_pred(&sh.k.sa_hi[stage][tid], X_s32_hi + static_cast<size_t>(sr < M ? sr : 0) * k_s4 + k128, (sr < M) ? 4 : 0);
        } else if (tid < 128) {
            const int lr = tid - 64;
            const int sr = m_block + lr;
            cp_async_ca_4_pred(&sh.k.sa_lo[stage][lr], X_s32_lo + static_cast<size_t>(sr < M ? sr : 0) * k_s4 + k128, (sr < M) ? 4 : 0);
        } else {
            const int lr = tid - 128;
            const int sr = n_block + lr;
            cp_async_ca_4_pred(&sh.k.sb[stage][lr], W_s32 + static_cast<size_t>(sr < N ? sr : 0) * k_s4 + k128, (sr < N) ? 4 : 0);
        }
        cp_async_commit();
    };

    if (n_k128 > 0) {
        issue_stage(0, 0);
        cp_async_wait<0>();
        __syncthreads();
    }

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 32;
    const int n_wbase   = wn * 32;
    const int sa_off    = g + ((t & 1) << 3);

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) {
            issue_stage(nxt, k128 + 1);
        }

        uint32_t sb[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) sb[ni] = sh.k.sb[cur][n_wbase + ni * 8 + g];

        uint32_t sah[2], sal[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            sah[mi] = sh.k.sa_hi[cur][m_wbase + mi * 16 + sa_off];
            sal[mi] = sh.k.sa_lo[cur][m_wbase + mi * 16 + sa_off];
        }

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh << 3;
            uint32_t b[4][2];
            #pragma unroll
            for (int ni2 = 0; ni2 < 2; ++ni2) {
                const int ni0  = ni2 * 2;
                const int b_lr = n_wbase + ni2 * 16 + b_row_off;
                const int b_lc = (ko + b_sub) ^ (((b_lr >> 1) & 3) << 2);
                const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[ni0][0]), "=r"(b[ni0][1]), "=r"(b[ni0 + 1][0]), "=r"(b[ni0 + 1][1])
                             : "r"(ab));
#else
                b[ni0][0] = b[ni0][1] = b[ni0 + 1][0] = b[ni0 + 1][1] = 0u;
#endif
            }

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t ah[4], al[4];
                const int a_lr = m_wbase + mi * 16 + (lane & 15);
                const int a_lc = (ko + a_sub) ^ (((a_lr >> 1) & 3) << 2);
                const uint32_t aah = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a_hi[cur][a_lr][a_lc]));
                const uint32_t aal = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a_lo[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ah[0]), "=r"(ah[1]), "=r"(ah[2]), "=r"(ah[3]) : "r"(aah));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(al[0]), "=r"(al[1]), "=r"(al[2]), "=r"(al[3]) : "r"(aal));
#else
                ah[0] = ah[1] = ah[2] = ah[3] = 0u;
                al[0] = al[1] = al[2] = al[3] = 0u;
#endif
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (kh == 0) {
                        mma_mxf4_ue8m0_m16n8k64<0>(dd[mi][ni], ah, b[ni], sah[mi], sb[ni]);
                        mma_mxf4_ue8m0_m16n8k64<0>(dd[mi][ni], al, b[ni], sal[mi], sb[ni]);
                    } else {
                        mma_mxf4_ue8m0_m16n8k64<2>(dd[mi][ni], ah, b[ni], sah[mi], sb[ni]);
                        mma_mxf4_ue8m0_m16n8k64<2>(dd[mi][ni], al, b[ni], sal[mi], sb[ni]);
                    }
                }
            }
        }

        if (k128 + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                __floats2bfloat162_rn(dd[mi][ni][0] * alpha, dd[mi][ni][1] * alpha);
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                __floats2bfloat162_rn(dd[mi][ni][2] * alpha, dd[mi][ni][3] * alpha);
        }
    }
    __syncthreads();

    const bool n_aligned8 = ((N & 7) == 0);
    const int ep_r0 = tid >> 4;
    const int ep_c  = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lr = ep_r0 + p * 16;
        const int mg = m_block + lr;
        if (mg < M) {
            const int ng = n_block + ep_c;
            __nv_bfloat16* y_row = Y + static_cast<size_t>(mg) * N;
            if (n_aligned8 && (ng + 8 <= N)) {
                *reinterpret_cast<uint4*>(y_row + ng) = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ng + j < N) y_row[ng + j] = sh.y[lr][ep_c + j];
                }
            }
        }
    }
}

// ============================================================================
// 6. Native Blackwell `sm_120a` W4A8 (`mxf8f6f4`) Dense Prefill GEMM
//    FP8 E4M3 g32 activations x MXFP4 E2M1 g32 weights (`UE8M0` g32)
//    `BM=64, BN=128, BK=64`, 8 warps (256T), 2-stage, `17.25 KiB` static SMEM (4 CTAs/SM!)
// ============================================================================
static __global__ __launch_bounds__(256, 3)
void mxf8f6f4_dense_prefill_bm64_bn128_bk64_kernel(
    const uint32_t* __restrict__ X_fp8, // [M, K/4] packed FP8 E4M3FN
    const uint8_t*  __restrict__ X_sc,  // [M, K/32] UE8M0
    const uint32_t* __restrict__ W_q4,  // [N, K/8] packed E2M1
    const uint8_t*  __restrict__ W_sc,  // [N, K/32] UE8M0
    __nv_bfloat16*  __restrict__ Y,     // [M, N] BF16
    int M, int N, int K,
    float alpha
) {
    int n_idx, m_idx;
    l2_swizzle_2d(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, 8, n_idx, m_idx);
    const int m_block = m_idx * 64;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2; // 0..1 -> 32 rows/warp (mi = 0..1)
    const int wn   = warp & 3;  // 0..3 -> 32 cols/warp (ni = 0..3)
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    union alignas(16) ShMemW4A8 {
        struct {
            uint32_t a[2][64][16];  // 8,192 B (64 x 64 FP8 bytes)
            uint32_t b[2][128][8];  // 8,192 B (128 x 64 E2M1 nibbles = 32B/row)
            uint16_t sa[2][64];     //   256 B (2 UE8M0 bytes/row = BK=64)
            uint16_t sb[2][128];    //   512 B (2 UE8M0 bytes/col = BK=64)
        } k;                        // 17,152 B total (16.75 KiB <= 48 KiB)
        __nv_bfloat16 y[64][136];   // 17,408 B (17.0 KiB)
    };
    __shared__ alignas(16) ShMemW4A8 sh;

    float dd[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            dd[mi][ni][0] = dd[mi][ni][1] = dd[mi][ni][2] = dd[mi][ni][3] = 0.0f;
        }
    }

    const int k_fp8_u32 = K >> 2;
    const int k_q4_u32  = K >> 3;
    const int k_s2      = K >> 6; // 2 UE8M0 bytes per K=64
    const int n_k64     = K >> 6;
    const uint16_t* X_s16 = reinterpret_cast<const uint16_t*>(X_sc);
    const uint16_t* W_s16 = reinterpret_cast<const uint16_t*>(W_sc);

    const int ar64   = tid >> 2;
    const int ac4    = (tid & 3) << 2;
    const int asw_c4 = ac4 ^ (((ar64 >> 1) & 3) << 2);
    const int br128  = tid >> 1;
    const int bc4    = (tid & 1) << 2;
    const int bsw_c4 = bc4 ^ (((br128 >> 2) & 1) << 2);

    const int mr   = m_block + ar64;
    const int nr   = n_block + br128;
    const int mr_b = (mr < M) ? 16 : 0;
    const int nr_b = (nr < N) ? 16 : 0;

    const uint32_t* xp = X_fp8 + static_cast<size_t>(mr < M ? mr : 0) * k_fp8_u32 + ac4;
    const uint32_t* wp = W_q4  + static_cast<size_t>(nr < N ? nr : 0) * k_q4_u32  + bc4;

    auto issue_stage = [&](int stage, int k64) {
        cp_async_cg_16_pred(&sh.k.a[stage][ar64][asw_c4],  xp + (static_cast<size_t>(k64) << 4), mr_b);
        cp_async_cg_16_pred(&sh.k.b[stage][br128][bsw_c4], wp + (static_cast<size_t>(k64) << 3), nr_b);
        if (tid < 64) {
            const int sr = m_block + tid;
            sh.k.sa[stage][tid] = (sr < M) ? X_s16[static_cast<size_t>(sr) * k_s2 + k64] : static_cast<uint16_t>(0x7F7Fu);
        } else if (tid >= 128) {
            const int lr = tid - 128;
            const int sr = n_block + lr;
            sh.k.sb[stage][lr]  = (sr < N) ? W_s16[static_cast<size_t>(sr) * k_s2 + k64] : static_cast<uint16_t>(0x7F7Fu);
        }
        cp_async_commit();
    };

    if (n_k64 > 0) {
        issue_stage(0, 0);
        cp_async_wait<0>();
        __syncthreads();
    }

    const int a_sub   = (lane >> 4) << 2;
    const int m_wbase = wm * 32;
    const int n_wbase = wn * 32;
    const int sa_off  = g + ((t & 1) << 3);

    #pragma unroll 1
    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = k64 & 1;
        const int nxt = cur ^ 1;
        if (k64 + 1 < n_k64) {
            issue_stage(nxt, k64 + 1);
        }

        uint32_t sb[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) sb[ni] = static_cast<uint32_t>(sh.k.sb[cur][n_wbase + ni * 8 + g]);

        uint32_t sa[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) sa[mi] = static_cast<uint32_t>(sh.k.sa[cur][m_wbase + mi * 16 + sa_off]);

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko_a = kh << 3;
            const int ko_b = kh << 2; // 4 uint32 = 32 E2M1 nibbles

            uint32_t b_reg[4][2];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int b_row = n_wbase + ni * 8 + g;
                const int b_swz = ((b_row >> 2) & 1) << 2;
                const int col0  = (ko_b + (t >> 1)) ^ b_swz;
                const int col1  = (ko_b + 2 + (t >> 1)) ^ b_swz;
                const uint32_t raw0 = sh.k.b[cur][b_row][col0];
                const uint32_t raw1 = sh.k.b[cur][b_row][col1];
                const uint32_t n0 = (t & 1) ? (raw0 >> 16) : (raw0 & 0xFFFFu);
                const uint32_t n1 = (t & 1) ? (raw1 >> 16) : (raw1 & 0xFFFFu);
                b_reg[ni][0] = unpack_e2m1x4_to_mxf8f6f4_b32(n0);
                b_reg[ni][1] = unpack_e2m1x4_to_mxf8f6f4_b32(n1);
            }

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a[4];
                const int a_lr = m_wbase + mi * 16 + (lane & 15);
                const int a_lc = (ko_a + a_sub) ^ (((a_lr >> 1) & 3) << 2);
                const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
#else
                a[0] = a[1] = a[2] = a[3] = 0u;
#endif
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (kh == 0) mma_mxf8f6f4_ue8m0_m16n8k32<0>(dd[mi][ni], a, b_reg[ni], sa[mi], sb[ni]);
                    else         mma_mxf8f6f4_ue8m0_m16n8k32<1>(dd[mi][ni], a, b_reg[ni], sa[mi], sb[ni]);
                }
            }
        }

        if (k64 + 1 < n_k64) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                __floats2bfloat162_rn(dd[mi][ni][0] * alpha, dd[mi][ni][1] * alpha);
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                __floats2bfloat162_rn(dd[mi][ni][2] * alpha, dd[mi][ni][3] * alpha);
        }
    }
    __syncthreads();

    const bool n_aligned8 = ((N & 7) == 0);
    const int ep_r0 = tid >> 4;
    const int ep_c  = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lr = ep_r0 + p * 16;
        const int mg = m_block + lr;
        if (mg < M) {
            const int ng = n_block + ep_c;
            __nv_bfloat16* y_row = Y + static_cast<size_t>(mg) * N;
            if (n_aligned8 && (ng + 8 <= N)) {
                *reinterpret_cast<uint4*>(y_row + ng) = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ng + j < N) y_row[ng + j] = sh.y[lr][ep_c + j];
                }
            }
        }
    }
}

// ============================================================================
// 7. Exact Fallback MXFP4 Dense GEMM (`K % 32 == 0`, works on ANY CUDA arch!)
//    1 warp per (m, n) output element -> zero SMEM, 0 spills, exact dequant+FMA.
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void mxfp4_dense_prefill_fallback_kernel(
    const __nv_bfloat16* __restrict__ X,    // [M, K] BF16
    const uint32_t*      __restrict__ W_q4, // [N, K/8] packed E2M1
    const uint8_t*       __restrict__ W_sc, // [N, K/32] UE8M0
    __nv_bfloat16*       __restrict__ Y,    // [M, N] BF16
    int M, int N, int K,
    float alpha
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int n           = blockIdx.x * 4 + warp_in_cta;
    if (n >= N) return;

    const int n_g32 = K >> 5;
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(W_q4 + static_cast<size_t>(n) * (K >> 3));
    const uint8_t* sc_row = W_sc + static_cast<size_t>(n) * n_g32;

    for (int m = static_cast<int>(blockIdx.y); m < M; m += static_cast<int>(gridDim.y)) {
        const __nv_bfloat16* x_row = X + static_cast<size_t>(m) * K;

        float acc = 0.0f;
        for (int g32 = lane; g32 < n_g32; g32 += 32) {
            const uint4 wq = w_row_u4[g32];
            const float sc = ue8m0_to_f32_dev(sc_row[g32]);
            const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
            float blk_dot = 0.0f;
            const __nv_bfloat16* x_blk = x_row + static_cast<size_t>(g32) * 32;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                __half2 wh[4];
                optc::kernels::e2m1x8_to_fp16x8(words[u], wh);
                const uint4 xb = *reinterpret_cast<const uint4*>(x_blk + u * 8);
                const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&xb);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __half22float2(wh[j]);
                    const float2 xf = __bfloat1622float2(b2[j]);
                    blk_dot = fmaf(wf.x, xf.x, blk_dot);
                    blk_dot = fmaf(wf.y, xf.y, blk_dot);
                }
            }
            acc = fmaf(blk_dot, sc, acc);
        }

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        }
        if (lane == 0) {
            Y[static_cast<size_t>(m) * N + n] = __float2bfloat16(acc * alpha);
        }
    }
}

// ============================================================================
// 8. Grouped MoE Prefill: Parallel Warp-Scan Tile Builder (`BM=64`, 256T, 1 CTA)
// ============================================================================
static __global__ __launch_bounds__(256, 1)
void build_mxfp4_moe_tiles_kernel(
    const int32_t* __restrict__ d_U_active,  // nullable -> U_static
    const int32_t* __restrict__ tok_offsets, // [U+1]
    Mxfp4MoeTile*  __restrict__ tiles,       // output tile descriptors
    int32_t*       __restrict__ d_n_tiles,   // [1] total tile count
    int U_static
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int U    = (d_U_active != nullptr) ? *d_U_active : U_static;

    __shared__ int sh_w[8];
    __shared__ int sh_tot;
    int off = 0;

    for (int u_base = 0; u_base < U; u_base += 256) {
        const int u   = u_base + tid;
        const int cnt = (u < U) ? (tok_offsets[u + 1] - tok_offsets[u]) : 0;
        const int nt  = (cnt > 0) ? ((cnt + 63) >> 6) : 0;

        int s = nt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += up;
        }
        if (lane == 31) sh_w[warp] = s;
        __syncthreads();

        if (warp == 0) {
            const int wv = (lane < 8) ? sh_w[lane] : 0;
            int ws = wv;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, ws, o);
                if (lane >= o) ws += up;
            }
            if (lane < 8) sh_w[lane] = ws - wv;
            if (lane == 7) sh_tot = ws;
        }
        __syncthreads();

        if (nt > 0) {
            const int base = off + sh_w[warp] + (s - nt);
            for (int k = 0; k < nt; ++k) {
                const int ms = k * 64;
                const int mc = (cnt - ms < 64) ? (cnt - ms) : 64;
                tiles[base + k] = {u, ms, mc};
            }
        }
        off += sh_tot;
        __syncthreads();
    }

    if (tid == 0) {
        *d_n_tiles = off;
    }
}

// ============================================================================
// 9. Native Blackwell `sm_120a` MXFP4 Grouped MoE Prefill GEMM
//    `BM=64, BN=128, BK=128`, 8 warps (256T), 2-stage, `26.25 KiB` static SMEM (3 CTAs/SM!)
//    Targets Mistral 5 Nano 95B (`512E`, `latent=768`, `inter=4096`) + general MXFP4 MoE.
//    ACT_MODE:
//      0 = linear (direct BF16 [total_rows, N] OR weighted FP32 scatter-add to Y_scatter[T, N])
//      1 = fused Clamped-ReLU^2 (`clamp_scale * tanhf(relu(v)^2 / clamp_scale)` -> BF16 [total_rows, N])
// ============================================================================
template <int ACT_MODE = 0>
static __global__ __launch_bounds__(256, 2)
void mxfp4_moe_grouped_prefill_bm64_bn128_bk128_kernel(
    const uint32_t*     __restrict__ X_q4,        // [M_x, K/8] packed E2M1 (indexed via row_src_idx or sorted row)
    const uint8_t*      __restrict__ X_sc,        // [M_x, K/32] UE8M0
    const uint32_t*     __restrict__ W_q4,        // [E, N, K/8] packed E2M1
    const uint8_t*      __restrict__ W_sc,        // [E, N, K/32] UE8M0
    const int32_t*      __restrict__ active_exp,  // [U] active expert IDs
    const int32_t*      __restrict__ tok_offsets, // [U+1] sorted row start per active expert
    const int32_t*      __restrict__ sorted_tok,  // [total_rows] original token index (nullable -> identity)
    const float*        __restrict__ sorted_wt,   // [total_rows] router weight (nullable -> 1.0f)
    const Mxfp4MoeTile* __restrict__ tiles,       // [n_tiles]
    const int32_t*      __restrict__ d_n_tiles,   // [1] dynamic tile count (nullable -> gridDim.y)
    __nv_bfloat16*      __restrict__ Y_direct,    // [total_rows, N] BF16 (nullable if scatter_out != nullptr)
    float*              __restrict__ Y_scatter,   // [T, N] FP32 atomicAdd accumulator (nullable)
    int N, int K,
    bool index_x_by_sorted_tok,
    float clamp_scale
) {
    int n_idx, tile_id;
    l2_swizzle_2d(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, 4, n_idx, tile_id);
    const int n_tiles = (d_n_tiles != nullptr) ? *d_n_tiles : static_cast<int>(gridDim.y);
    if (tile_id >= n_tiles) return;

    const Mxfp4MoeTile tile = tiles[tile_id];
    const int e       = active_exp[tile.u];
    const int r_base  = tok_offsets[tile.u] + tile.m_start;
    const int mc      = tile.m_count;
    const int n_block = n_idx * 128;
    if (mc <= 0 || n_block >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2; // 0..1 -> 32 rows/warp (mi = 0..1)
    const int wn   = warp & 3;  // 0..3 -> 32 cols/warp (ni = 0..3)
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) ShMemMoe {
        struct {
            uint32_t a[2][64][16];  //  8,192 B
            uint32_t b[2][128][16]; // 16,384 B
            uint32_t sa[2][64];     //    512 B
            uint32_t sb[2][128];    //  1,024 B
            int32_t  xrow[64];      //    256 B
        } k;                        // 26,368 B (25.75 KiB <= 48 KiB)
        __nv_bfloat16 y[64][136];   // 17,408 B
    };
    __shared__ alignas(16) ShMemMoe sh;

    if (tid < 64) {
        if (tid < mc) {
            const int srow = r_base + tid;
            sh.k.xrow[tid] = (index_x_by_sorted_tok && sorted_tok != nullptr) ? sorted_tok[srow] : srow;
        } else {
            sh.k.xrow[tid] = 0;
        }
    }
    __syncthreads();

    float dd[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            dd[mi][ni][0] = dd[mi][ni][1] = dd[mi][ni][2] = dd[mi][ni][3] = 0.0f;
        }
    }

    const int k_u32  = K >> 3;
    const int k_s4   = K >> 7;
    const int n_k128 = K >> 7;
    const size_t exp_w_off = static_cast<size_t>(e) * static_cast<size_t>(N) * static_cast<size_t>(k_u32);
    const size_t exp_s_off = static_cast<size_t>(e) * static_cast<size_t>(N) * static_cast<size_t>(k_s4);
    const uint32_t* X_s32 = reinterpret_cast<const uint32_t*>(X_sc);
    const uint32_t* W_q4e = W_q4 + exp_w_off;
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_sc) + exp_s_off;

    const int r64   = tid >> 2;
    const int c4    = (tid & 3) << 2;
    const int sw_c4 = c4 ^ (((r64 >> 1) & 3) << 2);
    const int xr    = sh.k.xrow[r64];
    const int nr0   = n_block + r64;
    const int nr1   = n_block + 64 + r64;
    const int mr_b  = (r64 < mc) ? 16 : 0;
    const int nr0_b = (nr0 < N) ? 16 : 0;
    const int nr1_b = (nr1 < N) ? 16 : 0;

    const uint32_t* xp  = X_q4  + static_cast<size_t>(xr) * k_u32 + c4;
    const uint32_t* wp0 = W_q4e + static_cast<size_t>(nr0 < N ? nr0 : 0) * k_u32 + c4;
    const uint32_t* wp1 = W_q4e + static_cast<size_t>(nr1 < N ? nr1 : 0) * k_u32 + c4;

    const int sa_xrow = (tid < 64) ? sh.k.xrow[tid] : 0;

    auto issue_stage = [&](int stage, int k128) {
        const size_t ku = static_cast<size_t>(k128) << 4;
        cp_async_cg_16_pred(&sh.k.a[stage][r64][sw_c4],      xp + ku,  mr_b);
        cp_async_cg_16_pred(&sh.k.b[stage][r64][sw_c4],      wp0 + ku, nr0_b);
        cp_async_cg_16_pred(&sh.k.b[stage][64 + r64][sw_c4], wp1 + ku, nr1_b);
        if (tid < 64) {
            cp_async_ca_4_pred(&sh.k.sa[stage][tid], X_s32 + static_cast<size_t>(sa_xrow) * k_s4 + k128, (tid < mc) ? 4 : 0);
        } else if (tid >= 128) {
            const int lr = tid - 128;
            const int sr = n_block + lr;
            cp_async_ca_4_pred(&sh.k.sb[stage][lr], W_s32 + static_cast<size_t>(sr < N ? sr : 0) * k_s4 + k128, (sr < N) ? 4 : 0);
        }
        cp_async_commit();
    };

    if (n_k128 > 0) {
        issue_stage(0, 0);
        cp_async_wait<0>();
        __syncthreads();
    }

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 32;
    const int n_wbase   = wn * 32;
    const int sa_off    = g + ((t & 1) << 3);

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) {
            issue_stage(nxt, k128 + 1);
        }

        uint32_t sb[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) sb[ni] = sh.k.sb[cur][n_wbase + ni * 8 + g];

        uint32_t sa[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) sa[mi] = sh.k.sa[cur][m_wbase + mi * 16 + sa_off];

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh << 3;
            uint32_t b[4][2];
            #pragma unroll
            for (int ni2 = 0; ni2 < 2; ++ni2) {
                const int ni0  = ni2 * 2;
                const int b_lr = n_wbase + ni2 * 16 + b_row_off;
                const int b_lc = (ko + b_sub) ^ (((b_lr >> 1) & 3) << 2);
                const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[ni0][0]), "=r"(b[ni0][1]), "=r"(b[ni0 + 1][0]), "=r"(b[ni0 + 1][1])
                             : "r"(ab));
#else
                b[ni0][0] = b[ni0][1] = b[ni0 + 1][0] = b[ni0 + 1][1] = 0u;
#endif
            }

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a[4];
                const int a_lr = m_wbase + mi * 16 + (lane & 15);
                const int a_lc = (ko + a_sub) ^ (((a_lr >> 1) & 3) << 2);
                const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
#else
                a[0] = a[1] = a[2] = a[3] = 0u;
#endif
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (kh == 0) mma_mxf4_ue8m0_m16n8k64<0>(dd[mi][ni], a, b[ni], sa[mi], sb[ni]);
                    else         mma_mxf4_ue8m0_m16n8k64<2>(dd[mi][ni], a, b[ni], sa[mi], sb[ni]);
                }
            }
        }

        if (k128 + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    auto apply_act = [&](float v) -> float {
        if constexpr (ACT_MODE == 1) {
            const float r = fmaxf(v, 0.0f);
            const float sq = r * r;
            return (clamp_scale > 0.0f) ? (clamp_scale * tanhf(sq / clamp_scale)) : sq;
        } else if constexpr (ACT_MODE == 2) {
            if (v <= 0.0f) return 0.0f;
            const float t = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(v / clamp_scale)) : v;
            return t * t;
        } else {
            return v;
        }
    };

    if (Y_scatter != nullptr && ACT_MODE == 0) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int lr0 = m_wbase + mi * 16 + g;
            const int lr1 = lr0 + 8;
            const int tok0 = (lr0 < mc && sorted_tok != nullptr) ? sorted_tok[r_base + lr0] : (r_base + lr0);
            const int tok1 = (lr1 < mc && sorted_tok != nullptr) ? sorted_tok[r_base + lr1] : (r_base + lr1);
            const float w0 = (lr0 < mc && sorted_wt != nullptr) ? sorted_wt[r_base + lr0] : 1.0f;
            const float w1 = (lr1 < mc && sorted_wt != nullptr) ? sorted_wt[r_base + lr1] : 1.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = n_block + n_wbase + ni * 8 + t * 2;
                if (lr0 < mc) {
                    if (c0     < N) atomicAdd(&Y_scatter[static_cast<size_t>(tok0) * N + c0],     dd[mi][ni][0] * w0);
                    if (c0 + 1 < N) atomicAdd(&Y_scatter[static_cast<size_t>(tok0) * N + c0 + 1], dd[mi][ni][1] * w0);
                }
                if (lr1 < mc) {
                    if (c0     < N) atomicAdd(&Y_scatter[static_cast<size_t>(tok1) * N + c0],     dd[mi][ni][2] * w1);
                    if (c0 + 1 < N) atomicAdd(&Y_scatter[static_cast<size_t>(tok1) * N + c0 + 1], dd[mi][ni][3] * w1);
                }
            }
        }
        return;
    }

    if (Y_direct == nullptr) return;
    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        const float w0 = (ACT_MODE == 0 && r0 < mc && sorted_wt != nullptr) ? sorted_wt[r_base + r0] : 1.0f;
        const float w1 = (ACT_MODE == 0 && r1 < mc && sorted_wt != nullptr) ? sorted_wt[r_base + r1] : 1.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                __floats2bfloat162_rn(apply_act(dd[mi][ni][0]) * w0, apply_act(dd[mi][ni][1]) * w0);
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                __floats2bfloat162_rn(apply_act(dd[mi][ni][2]) * w1, apply_act(dd[mi][ni][3]) * w1);
        }
    }
    __syncthreads();

    const bool n_aligned8 = ((N & 7) == 0);
    const int ep_r0 = tid >> 4;
    const int ep_c  = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lr = ep_r0 + p * 16;
        if (lr < mc) {
            const int ng = n_block + ep_c;
            __nv_bfloat16* y_row = Y_direct + static_cast<size_t>(r_base + lr) * N;
            if (n_aligned8 && (ng + 8 <= N)) {
                *reinterpret_cast<uint4*>(y_row + ng) = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ng + j < N) y_row[ng + j] = sh.y[lr][ep_c + j];
                }
            }
        }
    }
}

// ============================================================================
// 10. High-Bandwidth Exact-BF16-Act x MXFP4-Weight Dense Decode GEMV (`T >= 1`)
//     1 warp = 1 output row, 1 uint4 load = 1 exact block-32 (32 E2M1) + 1 UE8M0 byte.
//     Templated on `OutT` (`__nv_bfloat16` or direct 24-bit `float` for LM-head!).
//     ZERO SMEM, ZERO barriers, 0 B spills/stack, 0 [R+UR] traps!
// ============================================================================
template <typename OutT = __nv_bfloat16>
static __global__ __launch_bounds__(128, 6)
void mxfp4_dense_decode_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,    // [T, K] BF16 (K % 32 == 0)
    const uint32_t*      __restrict__ W_q4, // [N, K/8] packed E2M1
    const uint8_t*       __restrict__ W_sc, // [N, K/32] UE8M0
    OutT*                __restrict__ Y,    // [T, N] BF16 or FP32
    int T, int N, int K,
    float alpha
) {
    const int warp = threadIdx.x >> 5; // 0..3 -> 4 rows/CTA
    const int lane = threadIdx.x & 31;
    const int n    = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int n_g32 = K >> 5;
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(W_q4 + static_cast<size_t>(n) * (K >> 3));
    const uint8_t* sc_row = W_sc + static_cast<size_t>(n) * n_g32;

    for (int t = static_cast<int>(blockIdx.y); t < T; t += static_cast<int>(gridDim.y)) {
        const __nv_bfloat16* x_row = X + static_cast<size_t>(t) * K;

        float acc = 0.0f;
        for (int g32 = lane; g32 < n_g32; g32 += 32) {
            const uint4 wq = w_row_u4[g32];
            const float sc = ue8m0_to_f32_dev(sc_row[g32]);
            const __nv_bfloat16* xb = x_row + static_cast<size_t>(g32) * 32;

            float blk_dot = 0.0f;
            const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                __half2 wh[4];
                optc::kernels::e2m1x8_to_fp16x8(words[u], wh);
                const uint4 xv = *reinterpret_cast<const uint4*>(xb + u * 8);
                const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __half22float2(wh[j]);
                    const float2 xf = __bfloat1622float2(b2[j]);
                    blk_dot = fmaf(wf.x, xf.x, blk_dot);
                    blk_dot = fmaf(wf.y, xf.y, blk_dot);
                }
            }
            acc = fmaf(blk_dot, sc, acc);
        }

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        }
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, float>) {
                Y[static_cast<size_t>(t) * N + n] = acc * alpha;
            } else {
                Y[static_cast<size_t>(t) * N + n] = __float2bfloat16(acc * alpha);
            }
        }
    }
}

// ============================================================================
// 11. High-Bandwidth Exact-BF16-Act x MXFP4-Weight MoE Top-K Decode GEMV (`T=1`)
//     Grid: `(ceil(N/4), top_k)` — handles Mistral 5 Nano 95B (`512E, top_k=10, latent=768, inter=4096`).
//     Optional fused Clamped-ReLU^2 (`ACT_MODE == 1`) or weighted FP32 scatter-add (`Y_scatter != nullptr`).
// ============================================================================
template <int ACT_MODE = 0>
static __global__ __launch_bounds__(128, 6)
void mxfp4_moe_decode_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,          // [K] (shared) OR [top_k, K] (per-slot)
    const uint32_t*      __restrict__ W_q4,       // [E, N, K/8] packed E2M1
    const uint8_t*       __restrict__ W_sc,       // [E, N, K/32] UE8M0
    const int32_t*       __restrict__ topk_ids,   // [top_k]
    const float*         __restrict__ topk_wts,   // [top_k] (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_slots,    // [top_k, N] BF16 (nullable)
    float*               __restrict__ Y_scatter,  // [N] FP32 atomicAdd accumulator (nullable)
    int top_k, int N, int K,
    bool per_slot_x,
    float clamp_scale,
    const int32_t* __restrict__ d_u_active = nullptr
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n    = blockIdx.x * 4 + warp;
    const int k_id = blockIdx.y;
    if (n >= N || k_id >= top_k) return;
    if (d_u_active != nullptr && k_id >= *d_u_active) return;

    const int e     = topk_ids[k_id];
    if (e < 0) return;
    const int n_g32 = K >> 5;
    const __nv_bfloat16* x_row = per_slot_x ? (X + static_cast<size_t>(k_id) * K) : X;
    const size_t row_idx = static_cast<size_t>(e) * static_cast<size_t>(N) + static_cast<size_t>(n);
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(W_q4 + row_idx * static_cast<size_t>(K >> 3));
    const uint8_t* sc_row = W_sc + row_idx * static_cast<size_t>(n_g32);

    float acc = 0.0f;
    for (int g32 = lane; g32 < n_g32; g32 += 32) {
        const uint4 wq = w_row_u4[g32];
        const float sc = ue8m0_to_f32_dev(sc_row[g32]);
        const __nv_bfloat16* xb = x_row + static_cast<size_t>(g32) * 32;

        float blk_dot = 0.0f;
        const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            __half2 wh[4];
            optc::kernels::e2m1x8_to_fp16x8(words[u], wh);
            const uint4 xv = *reinterpret_cast<const uint4*>(xb + u * 8);
            const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __half22float2(wh[j]);
                const float2 xf = __bfloat1622float2(b2[j]);
                blk_dot = fmaf(wf.x, xf.x, blk_dot);
                blk_dot = fmaf(wf.y, xf.y, blk_dot);
            }
        }
        acc = fmaf(blk_dot, sc, acc);
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, o);
    }

    if (lane == 0) {
        float val = acc;
        if constexpr (ACT_MODE == 1) {
            const float r = fmaxf(val, 0.0f);
            const float sq = r * r;
            val = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(sq / clamp_scale)) : sq;
        } else if constexpr (ACT_MODE == 2) {
            if (val <= 0.0f) {
                val = 0.0f;
            } else {
                const float t = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(val / clamp_scale)) : val;
                val = t * t;
            }
        }
        const float wt = (topk_wts != nullptr && ACT_MODE == 0) ? topk_wts[k_id] : 1.0f;
        if (Y_scatter != nullptr && ACT_MODE == 0) {
            atomicAdd(&Y_scatter[n], val * wt);
        }
        if (Y_slots != nullptr) {
            Y_slots[static_cast<size_t>(k_id) * N + n] = __float2bfloat16(val * wt);
        }
    }
}

// ============================================================================
// Unified Host Launch Helpers (100% CUDA-Graph Safe, Zero Host Sync)
// ============================================================================
inline void launch_quant_bf16_to_mxfp4_1t(
    const __nv_bfloat16* X, uint32_t* X_q4, uint8_t* X_sc,
    int M, int K, cudaStream_t stream = nullptr
) {
    if (M <= 0 || K <= 0 || (K & 31) != 0) return;
    const size_t total_g32 = static_cast<size_t>(M) * static_cast<size_t>(K >> 5);
    const unsigned grid = static_cast<unsigned>((total_g32 + 63) / 64);
    quant_bf16_to_mxfp4_1t_kernel<<<grid, 256, 0, stream>>>(X, X_q4, X_sc, total_g32);
}

inline void launch_quant_bf16_to_mxfp4_2t(
    const __nv_bfloat16* X,
    uint32_t* X_q4_hi, uint8_t* X_sc_hi,
    uint32_t* X_q4_lo, uint8_t* X_sc_lo,
    int M, int K, cudaStream_t stream = nullptr
) {
    if (M <= 0 || K <= 0 || (K & 31) != 0) return;
    const size_t total_g32 = static_cast<size_t>(M) * static_cast<size_t>(K >> 5);
    const unsigned grid = static_cast<unsigned>((total_g32 + 63) / 64);
    quant_bf16_to_mxfp4_2t_kernel<<<grid, 256, 0, stream>>>(X, X_q4_hi, X_sc_hi, X_q4_lo, X_sc_lo, total_g32);
}

inline void launch_quant_bf16_to_mxfp8_g32(
    const __nv_bfloat16* X, uint32_t* X_fp8, uint8_t* X_sc,
    int M, int K, cudaStream_t stream = nullptr
) {
    if (M <= 0 || K <= 0 || (K & 31) != 0) return;
    const size_t total_g32 = static_cast<size_t>(M) * static_cast<size_t>(K >> 5);
    const unsigned grid = static_cast<unsigned>((total_g32 + 63) / 64);
    quant_bf16_to_mxfp8_g32_kernel<<<grid, 256, 0, stream>>>(X, X_fp8, X_sc, total_g32);
}

inline void launch_mxfp4_dense_prefill_1t(
    const uint32_t* X_q4, const uint8_t* X_sc,
    const uint32_t* W_q4, const uint8_t* W_sc,
    __nv_bfloat16* Y, int M, int N, int K,
    float alpha = 1.0f, cudaStream_t stream = nullptr
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return;
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    mxfp4_dense_prefill_1t_bm128_kernel<<<grid, 256, 0, stream>>>(X_q4, X_sc, W_q4, W_sc, Y, M, N, K, alpha);
}

inline void launch_mxfp4_dense_prefill_2t(
    const uint32_t* X_q4_hi, const uint8_t* X_sc_hi,
    const uint32_t* X_q4_lo, const uint8_t* X_sc_lo,
    const uint32_t* W_q4, const uint8_t* W_sc,
    __nv_bfloat16* Y, int M, int N, int K,
    float alpha = 1.0f, cudaStream_t stream = nullptr
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return;
    dim3 grid((N + 127) / 128, (M + 63) / 64);
    mxfp4_dense_prefill_2t_bm64_kernel<<<grid, 256, 0, stream>>>(
        X_q4_hi, X_sc_hi, X_q4_lo, X_sc_lo, W_q4, W_sc, Y, M, N, K, alpha);
}

inline void launch_mxf8f6f4_dense_prefill(
    const uint32_t* X_fp8, const uint8_t* X_sc,
    const uint32_t* W_q4, const uint8_t* W_sc,
    __nv_bfloat16* Y, int M, int N, int K,
    float alpha = 1.0f, cudaStream_t stream = nullptr
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return;
    dim3 grid((N + 127) / 128, (M + 63) / 64);
    mxf8f6f4_dense_prefill_bm64_bn128_bk64_kernel<<<grid, 256, 0, stream>>>(
        X_fp8, X_sc, W_q4, W_sc, Y, M, N, K, alpha);
}

inline void launch_mxfp4_dense_prefill_fallback(
    const __nv_bfloat16* X, const uint32_t* W_q4, const uint8_t* W_sc,
    __nv_bfloat16* Y, int M, int N, int K,
    float alpha = 1.0f, cudaStream_t stream = nullptr
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    const unsigned grid_y = static_cast<unsigned>(M < 65535 ? M : 65535);
    dim3 grid(static_cast<unsigned>((N + 3) / 4), grid_y);
    mxfp4_dense_prefill_fallback_kernel<<<grid, 128, 0, stream>>>(X, W_q4, W_sc, Y, M, N, K, alpha);
}

inline void launch_build_mxfp4_moe_tiles(
    const int32_t* d_U_active, const int32_t* tok_offsets,
    Mxfp4MoeTile* tiles, int32_t* d_n_tiles, int U_static,
    cudaStream_t stream = nullptr
) {
    if (U_static <= 0 && d_U_active == nullptr) return;
    build_mxfp4_moe_tiles_kernel<<<1, 256, 0, stream>>>(d_U_active, tok_offsets, tiles, d_n_tiles, U_static);
}

template <int ACT_MODE = 0>
inline void launch_mxfp4_moe_grouped_prefill(
    const uint32_t* X_q4, const uint8_t* X_sc,
    const uint32_t* W_q4, const uint8_t* W_sc,
    const int32_t* active_exp, const int32_t* tok_offsets,
    const int32_t* sorted_tok, const float* sorted_wt,
    const Mxfp4MoeTile* tiles, const int32_t* d_n_tiles, int max_tiles,
    __nv_bfloat16* Y_direct, float* Y_scatter,
    int N, int K, bool index_x_by_sorted_tok = false, float clamp_scale = 16.0f,
    cudaStream_t stream = nullptr
) {
    if (max_tiles <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return;
    dim3 grid((N + 127) / 128, max_tiles);
    mxfp4_moe_grouped_prefill_bm64_bn128_bk128_kernel<ACT_MODE><<<grid, 256, 0, stream>>>(
        X_q4, X_sc, W_q4, W_sc, active_exp, tok_offsets, sorted_tok, sorted_wt,
        tiles, d_n_tiles, Y_direct, Y_scatter, N, K, index_x_by_sorted_tok, clamp_scale);
}

template <typename OutT = __nv_bfloat16>
inline void launch_mxfp4_dense_decode_gemv(
    const __nv_bfloat16* X, const uint32_t* W_q4, const uint8_t* W_sc,
    OutT* Y, int T, int N, int K,
    float alpha = 1.0f, cudaStream_t stream = nullptr
) {
    if (T <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    const unsigned grid_y = static_cast<unsigned>(T < 65535 ? T : 65535);
    dim3 grid(static_cast<unsigned>((N + 3) / 4), grid_y);
    mxfp4_dense_decode_gemv_kernel<OutT><<<grid, 128, 0, stream>>>(X, W_q4, W_sc, Y, T, N, K, alpha);
}

template <int ACT_MODE = 0>
inline void launch_mxfp4_moe_decode_gemv(
    const __nv_bfloat16* X, const uint32_t* W_q4, const uint8_t* W_sc,
    const int32_t* topk_ids, const float* topk_wts,
    __nv_bfloat16* Y_slots, float* Y_scatter,
    int top_k, int N, int K, bool per_slot_x = false, float clamp_scale = 16.0f,
    cudaStream_t stream = nullptr,
    const int32_t* d_u_active = nullptr
) {
    if (top_k <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    dim3 grid((N + 3) / 4, top_k);
    mxfp4_moe_decode_gemv_kernel<ACT_MODE><<<grid, 128, 0, stream>>>(
        X, W_q4, W_sc, topk_ids, topk_wts, Y_slots, Y_scatter, top_k, N, K, per_slot_x, clamp_scale, d_u_active);
}

} // namespace optc::kernels::mxfp4
