#pragma once
// Unified Bit-Exact NVFP4 (`E2M1 -> FP16x2/BF16x2/FP16x8/BF16x8`) & FP8 (`E4M3FN -> FP16x2/BF16x2`)
// Device Codecs (`kernels/nvfp4_codec.cuh`)
//
// Clean-room, header-only, `-rdc=false` safe, ZERO branches, ZERO local memory, 0 B spills/stack.
//
// Architecture dispatch:
//   - E2M1 -> FP16x2 / BF16x2 / FP16x8 / BF16x8:
//       * Blackwell+ (`sm_100a` / `sm_120a` / `sm_121a`, `__CUDA_ARCH__ >= 1000` with arch/family feature):
//         native hardware `cvt.rn.f16x2.e2m1x2` (`F2FP.F16.E2M1.UNPACK_B`, zero overhead).
//       * Ampere / Ada (`sm_86` / `sm_89`, `__CUDA_ARCH__ < 1000`, plus explicit `*_prmt` callable on ANY arch):
//         bit-exact `prmt.b32` byte-LUT + parallel sign-bit insertion:
//           - `e2m1x8_to_fp16x8_prmt`: 13 instructions / 8 weights = 1.625 insts/weight
//           - `e2m1x8_to_bf16x8_prmt`: 15 instructions / 8 weights = 1.875 insts/weight
//           - Matches OCP FP4 E2M1 and Blackwell hardware `cvt.rn.f16x2.e2m1x2` bit-for-bit
//             across all 256 byte patterns (including `-0.0` for nibble `0x8`).
//   - E4M3FN -> FP16x2 / BF16x2:
//       * Ada+ (`sm_89+`, `__CUDA_ARCH__ >= 890`):
//         native hardware `cvt.rn.f16x2.e4m3x2` (`F2FP.F16.E4M3.UNPACK_B`).
//       * Ampere (`sm_86`, `__CUDA_ARCH__ < 890`, plus explicit `*_prmt` callable on ANY arch):
//         branchless `prmt.b32` + exponent-bias `hmul2` (`* 256.0h`) with branchless NaN detection
//         matching IEEE/OCP E4M3FN and `sm_89+` hardware `cvt.rn.f16x2.e4m3x2` bit-for-bit across
//         all 65,536 pairs: zeros (`0x00`/`0x80`), subnormals (`0x01..0x07`/`0x81..0x87`),
//         normals (`0x08..0x7E`/`0x88..0xFE`), and canonical qNaN (`0x7F`/`0xFF` -> `0x7FFF` FP16/BF16).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define OPTC_NVFP4_CODEC_HW_E2M1 1
#else
#define OPTC_NVFP4_CODEC_HW_E2M1 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#define OPTC_NVFP4_CODEC_HW_E4M3 1
#else
#define OPTC_NVFP4_CODEC_HW_E4M3 0
#endif

namespace optc::kernels {

namespace nvfp4_codec_detail {

// Pure functional `prmt.b32` wrapper (no `volatile` so ptxas hoists constant LUT operands into UR).
__device__ __forceinline__ uint32_t prmt_b32(uint32_t lo, uint32_t hi, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(out) : "r"(lo), "r"(hi), "r"(sel));
    return out;
}

// Single-instruction `LOP3.LUT` computing `a | (b & c)` (truth table 0xF8).
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;\n" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
#else
    return a | (b & c);
#endif
}

// Exact IEEE-754 non-FTZ `mul.rn.f16x2` (preserves FP16 subnormals and canonicalizes NaNs to 0x7FFF).
__device__ __forceinline__ uint32_t mul_rn_f16x2_u32(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    uint32_t out;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(out) : "r"(a), "r"(b));
    return out;
#else
    const __half2 ha = *reinterpret_cast<const __half2*>(&a);
    const __half2 hb = *reinterpret_cast<const __half2*>(&b);
    const __half2 hc = __hmul2(ha, hb);
    return *reinterpret_cast<const uint32_t*>(&hc);
#endif
}

// Bit-exact `FP16x2 -> BF16x2` conversion (preserves -0.0 and maps FP16 NaN -> NVIDIA BF16 qNaN 0x7FFF).
__device__ __forceinline__ uint32_t fp16x2_to_bf16x2_u32(uint32_t h2_u32) {
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_u32);
    const float2  f2 = __half22float2(h2);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t b2_u32;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(b2_u32) : "f"(f2.x), "f"(f2.y));
    return b2_u32;
#else
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
    return *reinterpret_cast<const uint32_t*>(&b2);
#endif
}

// Positive OCP E2M1 magnitude LUTs indexed by `mag = nibble & 0x7`:
//   mag:       0      1      2      3      4      5      6      7
//   value:    0.0    0.5    1.0    1.5    2.0    3.0    4.0    6.0
//   FP16:   0x0000 0x3800 0x3C00 0x3E00 0x4000 0x4200 0x4400 0x4600 (low byte is always 0x00!)
//   BF16:   0x0000 0x3F00 0x3F80 0x3FC0 0x4000 0x4040 0x4080 0x40C0
static constexpr uint32_t kE2M1Fp16HiLo = 0x3E3C3800u; // bytes 0..3: 0x00, 0x38, 0x3C, 0x3E
static constexpr uint32_t kE2M1Fp16HiHi = 0x46444240u; // bytes 4..7: 0x40, 0x42, 0x44, 0x46

static constexpr uint32_t kE2M1Bf16HiLo = 0x3F3F3F00u; // bytes 0..3: 0x00, 0x3F, 0x3F, 0x3F
static constexpr uint32_t kE2M1Bf16HiHi = 0x40404040u; // bytes 4..7: 0x40, 0x40, 0x40, 0x40
static constexpr uint32_t kE2M1Bf16LoLo = 0xC0800000u; // bytes 0..3: 0x00, 0x00, 0x80, 0xC0
static constexpr uint32_t kE2M1Bf16LoHi = 0xC0804000u; // bytes 4..7: 0x00, 0x40, 0x80, 0xC0

} // namespace nvfp4_codec_detail

// ============================================================================
// 1. Explicit Bit-Exact `PRMT` E2M1 Decoders (Callable & Testable on ANY Arch)
// ============================================================================

// Decode 2 packed E2M1 nibbles (`low nibble -> lane 0`, `high nibble -> lane 1`) -> `FP16x2` bits.
// 6 pure INT32/PRMT instructions, ZERO branches, ZERO local memory, bit-exact incl. `-0.0`.
__device__ __forceinline__ uint32_t e2m1x2_to_fp16x2_u32_prmt(uint8_t byte8) {
    const uint32_t b      = static_cast<uint32_t>(byte8);
    const uint32_t m      = b & 0x77u;
    const uint32_t hi     = nvfp4_codec_detail::prmt_b32(
        nvfp4_codec_detail::kE2M1Fp16HiLo, nvfp4_codec_detail::kE2M1Fp16HiHi, m);
    const uint32_t u      = nvfp4_codec_detail::prmt_b32(hi, 0u, 0x1404u);
    const uint32_t b_shl4 = b << 4;
    const uint32_t s      = nvfp4_codec_detail::prmt_b32(b_shl4, b, 0x4303u);
    return nvfp4_codec_detail::lop3_or_and(u, s, 0x80008000u);
}

__device__ __forceinline__ __half2 e2m1x2_to_fp16x2_prmt(uint8_t byte8) {
    const uint32_t h2 = e2m1x2_to_fp16x2_u32_prmt(byte8);
    return *reinterpret_cast<const __half2*>(&h2);
}

// Decode 2 packed E2M1 nibbles (`low nibble -> lane 0`, `high nibble -> lane 1`) -> `BF16x2` bits.
// 7 pure INT32/PRMT instructions, ZERO branches, ZERO local memory, bit-exact incl. `-0.0`.
__device__ __forceinline__ uint32_t e2m1x2_to_bf16x2_u32_prmt(uint8_t byte8) {
    const uint32_t b      = static_cast<uint32_t>(byte8);
    const uint32_t m      = b & 0x77u;
    const uint32_t hi     = nvfp4_codec_detail::prmt_b32(
        nvfp4_codec_detail::kE2M1Bf16HiLo, nvfp4_codec_detail::kE2M1Bf16HiHi, m);
    const uint32_t lo     = nvfp4_codec_detail::prmt_b32(
        nvfp4_codec_detail::kE2M1Bf16LoLo, nvfp4_codec_detail::kE2M1Bf16LoHi, m);
    const uint32_t u      = nvfp4_codec_detail::prmt_b32(lo, hi, 0x5140u);
    const uint32_t b_shl4 = b << 4;
    const uint32_t s      = nvfp4_codec_detail::prmt_b32(b_shl4, b, 0x4303u);
    return nvfp4_codec_detail::lop3_or_and(u, s, 0x80008000u);
}

__device__ __forceinline__ __nv_bfloat162 e2m1x2_to_bf16x2_prmt(uint8_t byte8) {
    const uint32_t b2 = e2m1x2_to_bf16x2_u32_prmt(byte8);
    return *reinterpret_cast<const __nv_bfloat162*>(&b2);
}

// Vectorized 8-weight (`uint32_t`) E2M1 -> 4x `FP16x2` (`out[0..3]` in canonical nibble order).
// 13 instructions / 8 weights = 1.625 insts/weight, ZERO branches, ZERO local memory.
__device__ __forceinline__ void e2m1x8_to_fp16x8_u32_prmt(uint32_t w32, uint32_t (&out)[4]) {
    const uint32_t m      = w32 & 0x77777777u;
    const uint32_t m_hi   = m >> 16;
    const uint32_t h0_mag = nvfp4_codec_detail::prmt_b32(
        nvfp4_codec_detail::kE2M1Fp16HiLo, nvfp4_codec_detail::kE2M1Fp16HiHi, m);
    const uint32_t h1_mag = nvfp4_codec_detail::prmt_b32(
        nvfp4_codec_detail::kE2M1Fp16HiLo, nvfp4_codec_detail::kE2M1Fp16HiHi, m_hi);

    const uint32_t w_shl4 = w32 << 4;
    const uint32_t s0     = nvfp4_codec_detail::prmt_b32(w_shl4, w32, 0x5140u);
    const uint32_t s1     = nvfp4_codec_detail::prmt_b32(w_shl4, w32, 0x7362u);

    const uint32_t h0     = nvfp4_codec_detail::lop3_or_and(h0_mag, s0, 0x80808080u);
    const uint32_t h1     = nvfp4_codec_detail::lop3_or_and(h1_mag, s1, 0x80808080u);

    out[0] = nvfp4_codec_detail::prmt_b32(h0, 0u, 0x1404u);
    out[1] = nvfp4_codec_detail::prmt_b32(h0, 0u, 0x3424u);
    out[2] = nvfp4_codec_detail::prmt_b32(h1, 0u, 0x1404u);
    out[3] = nvfp4_codec_detail::prmt_b32(h1, 0u, 0x3424u);
}

__device__ __forceinline__ void e2m1x8_to_fp16x8_prmt(uint32_t w32, __half2 (&out)[4]) {
    uint32_t u[4];
    e2m1x8_to_fp16x8_u32_prmt(w32, u);
    out[0] = *reinterpret_cast<const __half2*>(&u[0]);
    out[1] = *reinterpret_cast<const __half2*>(&u[1]);
    out[2] = *reinterpret_cast<const __half2*>(&u[2]);
    out[3] = *reinterpret_cast<const __half2*>(&u[3]);
}

// Vectorized 8-weight (`uint32_t`) E2M1 -> 4x `BF16x2` (`out[0..3]` in canonical nibble order).
// 15 instructions / 8 weights = 1.875 insts/weight, ZERO branches, ZERO local memory.
__device__ __forceinline__ void e2m1x8_to_bf16x8_u32_prmt(uint32_t w32, uint32_t (&out)[4]) {
    const uint32_t m      = w32 & 0x77777777u;
    const uint32_t m_hi   = m >> 16;
    const uint32_t hi0_m  = nvfp4_codec_detail::prmt_b32(
        nvfp4_codec_detail::kE2M1Bf16HiLo, nvfp4_codec_detail::kE2M1Bf16HiHi, m);
    const uint32_t lo0    = nvfp4_codec_detail::prmt_b32(
        nvfp4_codec_detail::kE2M1Bf16LoLo, nvfp4_codec_detail::kE2M1Bf16LoHi, m);
    const uint32_t hi1_m  = nvfp4_codec_detail::prmt_b32(
        nvfp4_codec_detail::kE2M1Bf16HiLo, nvfp4_codec_detail::kE2M1Bf16HiHi, m_hi);
    const uint32_t lo1    = nvfp4_codec_detail::prmt_b32(
        nvfp4_codec_detail::kE2M1Bf16LoLo, nvfp4_codec_detail::kE2M1Bf16LoHi, m_hi);

    const uint32_t w_shl4 = w32 << 4;
    const uint32_t s0     = nvfp4_codec_detail::prmt_b32(w_shl4, w32, 0x5140u);
    const uint32_t s1     = nvfp4_codec_detail::prmt_b32(w_shl4, w32, 0x7362u);

    const uint32_t hi0    = nvfp4_codec_detail::lop3_or_and(hi0_m, s0, 0x80808080u);
    const uint32_t hi1    = nvfp4_codec_detail::lop3_or_and(hi1_m, s1, 0x80808080u);

    out[0] = nvfp4_codec_detail::prmt_b32(lo0, hi0, 0x5140u);
    out[1] = nvfp4_codec_detail::prmt_b32(lo0, hi0, 0x7362u);
    out[2] = nvfp4_codec_detail::prmt_b32(lo1, hi1, 0x5140u);
    out[3] = nvfp4_codec_detail::prmt_b32(lo1, hi1, 0x7362u);
}

__device__ __forceinline__ void e2m1x8_to_bf16x8_prmt(uint32_t w32, __nv_bfloat162 (&out)[4]) {
    uint32_t u[4];
    e2m1x8_to_bf16x8_u32_prmt(w32, u);
    out[0] = *reinterpret_cast<const __nv_bfloat162*>(&u[0]);
    out[1] = *reinterpret_cast<const __nv_bfloat162*>(&u[1]);
    out[2] = *reinterpret_cast<const __nv_bfloat162*>(&u[2]);
    out[3] = *reinterpret_cast<const __nv_bfloat162*>(&u[3]);
}

// ============================================================================
// 2. Unified Arch-Dispatched E2M1 Decoders (HW on sm_100a/120a/121a, PRMT on <sm_100)
// ============================================================================

__device__ __forceinline__ uint32_t e2m1x2_to_fp16x2_u32(uint8_t byte8) {
#if OPTC_NVFP4_CODEC_HW_E2M1
    uint32_t h2_u32;
    const uint16_t b16 = static_cast<uint16_t>(byte8);
    asm("{ .reg .b8 __c_b0, __c_b1;\n"
        "  mov.b16 {__c_b0, __c_b1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __c_b0; }\n"
        : "=r"(h2_u32) : "h"(b16));
    return h2_u32;
#else
    return e2m1x2_to_fp16x2_u32_prmt(byte8);
#endif
}

__device__ __forceinline__ __half2 e2m1x2_to_fp16x2(uint8_t byte8) {
    const uint32_t h2 = e2m1x2_to_fp16x2_u32(byte8);
    return *reinterpret_cast<const __half2*>(&h2);
}

__device__ __forceinline__ uint32_t e2m1x2_to_bf16x2_u32(uint8_t byte8) {
#if OPTC_NVFP4_CODEC_HW_E2M1
    return nvfp4_codec_detail::fp16x2_to_bf16x2_u32(e2m1x2_to_fp16x2_u32(byte8));
#else
    return e2m1x2_to_bf16x2_u32_prmt(byte8);
#endif
}

__device__ __forceinline__ __nv_bfloat162 e2m1x2_to_bf16x2(uint8_t byte8) {
    const uint32_t b2 = e2m1x2_to_bf16x2_u32(byte8);
    return *reinterpret_cast<const __nv_bfloat162*>(&b2);
}

__device__ __forceinline__ void e2m1x8_to_fp16x8_u32(uint32_t w32, uint32_t (&out)[4]) {
#if OPTC_NVFP4_CODEC_HW_E2M1
    asm("{ .reg .b8 __c_b0, __c_b1, __c_b2, __c_b3;\n"
        "  mov.b32 {__c_b0, __c_b1, __c_b2, __c_b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __c_b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __c_b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, __c_b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, __c_b3; }\n"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
        : "r"(w32));
#else
    e2m1x8_to_fp16x8_u32_prmt(w32, out);
#endif
}

__device__ __forceinline__ void e2m1x8_to_fp16x8(uint32_t w32, __half2 (&out)[4]) {
    uint32_t u[4];
    e2m1x8_to_fp16x8_u32(w32, u);
    out[0] = *reinterpret_cast<const __half2*>(&u[0]);
    out[1] = *reinterpret_cast<const __half2*>(&u[1]);
    out[2] = *reinterpret_cast<const __half2*>(&u[2]);
    out[3] = *reinterpret_cast<const __half2*>(&u[3]);
}

__device__ __forceinline__ void e2m1x8_to_bf16x8_u32(uint32_t w32, uint32_t (&out)[4]) {
#if OPTC_NVFP4_CODEC_HW_E2M1
    uint32_t h[4];
    e2m1x8_to_fp16x8_u32(w32, h);
    out[0] = nvfp4_codec_detail::fp16x2_to_bf16x2_u32(h[0]);
    out[1] = nvfp4_codec_detail::fp16x2_to_bf16x2_u32(h[1]);
    out[2] = nvfp4_codec_detail::fp16x2_to_bf16x2_u32(h[2]);
    out[3] = nvfp4_codec_detail::fp16x2_to_bf16x2_u32(h[3]);
#else
    e2m1x8_to_bf16x8_u32_prmt(w32, out);
#endif
}

__device__ __forceinline__ void e2m1x8_to_bf16x8(uint32_t w32, __nv_bfloat162 (&out)[4]) {
    uint32_t u[4];
    e2m1x8_to_bf16x8_u32(w32, u);
    out[0] = *reinterpret_cast<const __nv_bfloat162*>(&u[0]);
    out[1] = *reinterpret_cast<const __nv_bfloat162*>(&u[1]);
    out[2] = *reinterpret_cast<const __nv_bfloat162*>(&u[2]);
    out[3] = *reinterpret_cast<const __nv_bfloat162*>(&u[3]);
}

__device__ __forceinline__ void e2m1x16_to_fp16x16(uint32_t lo, uint32_t hi, __half2 (&out)[8]) {
    uint32_t u0[4], u1[4];
    e2m1x8_to_fp16x8_u32(lo, u0);
    e2m1x8_to_fp16x8_u32(hi, u1);
    out[0] = *reinterpret_cast<const __half2*>(&u0[0]);
    out[1] = *reinterpret_cast<const __half2*>(&u0[1]);
    out[2] = *reinterpret_cast<const __half2*>(&u0[2]);
    out[3] = *reinterpret_cast<const __half2*>(&u0[3]);
    out[4] = *reinterpret_cast<const __half2*>(&u1[0]);
    out[5] = *reinterpret_cast<const __half2*>(&u1[1]);
    out[6] = *reinterpret_cast<const __half2*>(&u1[2]);
    out[7] = *reinterpret_cast<const __half2*>(&u1[3]);
}

__device__ __forceinline__ void e2m1x16_to_fp16x16(uint64_t q16, __half2 (&out)[8]) {
    e2m1x16_to_fp16x16(static_cast<uint32_t>(q16), static_cast<uint32_t>(q16 >> 32), out);
}

// ============================================================================
// 3. Explicit Bit-Exact `PRMT` + `HMUL2` E4M3FN Decoders (Testable on ANY Arch)
// ============================================================================
//
// Mathematical proof (for every byte `x = [s, e3..e0, m2..m0]`, OCP FP8 E4M3FN bias=7):
//   Place `s` at FP16 bit 15 and `(e3..e0, m2..m0)` at FP16 bits `[13:7]` (`u0`):
//     - Zero (`e=0, m=0`):      `u0 = ±0.0h`             -> `* 2^8` = `±0.0h`
//     - Subnormal (`e=0, m>0`): `u0 = ±(m/8) * 2^-14`    -> `* 2^8` = `±(m/8) * 2^-6` = `±m * 2^-9`
//     - Normal (`e>=1, !NaN`):  `u0 = ±(1+m/8)*2^(e-15)` -> `* 2^8` = `±(1+m/8) * 2^(e-7)`
//     - NaN (`e=15, m=7`):      `mag_shr == 0x3F80`, so `(mag_shr + 0x0080) & 0x4000 == 0x4000`
//                               sets bit 14 -> `u = 0x7F80`/`0xFF80` (FP16 qNaN)
//                               -> `mul.rn.f16x2(u, 0x5C005C00)` = `0x7FFF` (canonical NVIDIA FP16 qNaN,
//                               100% bit-exact match to `cvt.rn.f16x2.e4m3x2` for BOTH `0x7F` and `0xFF`!).

__device__ __forceinline__ uint32_t e4m3fnx2_to_fp16x2_u32_prmt(uint16_t raw_e4m3x2) {
    const uint32_t t       = nvfp4_codec_detail::prmt_b32(static_cast<uint32_t>(raw_e4m3x2), 0u, 0x1404u);
    const uint32_t mag_shr = (t >> 1) & 0x3F803F80u;
    const uint32_t nan_chk = mag_shr + 0x00800080u;
    const uint32_t u_abs   = nvfp4_codec_detail::lop3_or_and(mag_shr, nan_chk, 0x40004000u);
    const uint32_t u       = nvfp4_codec_detail::lop3_or_and(u_abs, t, 0x80008000u);
    return nvfp4_codec_detail::mul_rn_f16x2_u32(u, 0x5C005C00u); // * (256.0h, 256.0h) = 2^8
}

__device__ __forceinline__ __half2 e4m3fnx2_to_fp16x2_prmt(uint16_t raw_e4m3x2) {
    const uint32_t h2 = e4m3fnx2_to_fp16x2_u32_prmt(raw_e4m3x2);
    return *reinterpret_cast<const __half2*>(&h2);
}

__device__ __forceinline__ uint32_t e4m3fnx2_to_bf16x2_u32_prmt(uint16_t raw_e4m3x2) {
    return nvfp4_codec_detail::fp16x2_to_bf16x2_u32(e4m3fnx2_to_fp16x2_u32_prmt(raw_e4m3x2));
}

__device__ __forceinline__ __nv_bfloat162 e4m3fnx2_to_bf16x2_prmt(uint16_t raw_e4m3x2) {
    const uint32_t b2 = e4m3fnx2_to_bf16x2_u32_prmt(raw_e4m3x2);
    return *reinterpret_cast<const __nv_bfloat162*>(&b2);
}

// ============================================================================
// 4. Unified Arch-Dispatched E4M3FN Decoders (HW on sm_89+, PRMT+HMUL2 on sm_86)
// ============================================================================

__device__ __forceinline__ uint32_t e4m3fnx2_to_fp16x2_u32(uint16_t raw_e4m3x2) {
#if OPTC_NVFP4_CODEC_HW_E4M3
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_u32) : "h"(raw_e4m3x2));
    return h2_u32;
#else
    return e4m3fnx2_to_fp16x2_u32_prmt(raw_e4m3x2);
#endif
}

__device__ __forceinline__ __half2 e4m3fnx2_to_fp16x2(uint16_t raw_e4m3x2) {
    const uint32_t h2 = e4m3fnx2_to_fp16x2_u32(raw_e4m3x2);
    return *reinterpret_cast<const __half2*>(&h2);
}

__device__ __forceinline__ uint32_t e4m3fnx2_to_bf16x2_u32(uint16_t raw_e4m3x2) {
    return nvfp4_codec_detail::fp16x2_to_bf16x2_u32(e4m3fnx2_to_fp16x2_u32(raw_e4m3x2));
}

__device__ __forceinline__ __nv_bfloat162 e4m3fnx2_to_bf16x2(uint16_t raw_e4m3x2) {
    const uint32_t b2 = e4m3fnx2_to_bf16x2_u32(raw_e4m3x2);
    return *reinterpret_cast<const __nv_bfloat162*>(&b2);
}

__device__ __forceinline__ float2 e4m3fnx2_to_f32x2(uint16_t raw_e4m3x2) {
    return __half22float2(e4m3fnx2_to_fp16x2(raw_e4m3x2));
}

__device__ __forceinline__ __half2 e4m3fn_to_fp16x2_broadcast(uint8_t raw_e4m3) {
    const uint16_t dup = static_cast<uint16_t>(raw_e4m3) | (static_cast<uint16_t>(raw_e4m3) << 8);
    return e4m3fnx2_to_fp16x2(dup);
}

__device__ __forceinline__ float e4m3fn_to_f32(uint8_t raw_e4m3) {
    const uint16_t raw16 = static_cast<uint16_t>(raw_e4m3);
    return __low2float(e4m3fnx2_to_fp16x2(raw16));
}

} // namespace optc::kernels
