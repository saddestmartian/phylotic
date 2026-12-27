#pragma once
// Track E (E8-2) — Blackwell Block-16 NVFP4 QSA KV Cache CUDA Kernels (`kernels/qsa_nvfp4.cuh`)
// Target: RTX 5090 (sm_120a Blackwell), CUDA 13.2
//
// Contiguous 1,152-Byte per-4-token-block Block-16 NVFP4 PagedKV Layout (`T=4, H_kv=2, D=256`):
//   KV_pages_nvfp4 : [max_pages, Hkv, 128_blks, 288] uint32_t  (1,152 B / 4-tok block = 288 B / tok / hkv = 4.50 BPE)
//     - u32 [  0 .. 127] (512 B) : K_e2m1[4_toks][32_u32]     (128 B / tok, 8 consecutive dims/u32 as 4x e2m1x2)
//     - u32 [128 .. 255] (512 B) : V_e2m1[4_toks][32_u32]     (128 B / tok, 8 consecutive dims/u32 as 4x e2m1x2)
//     - u32 [256 .. 271] ( 64 B) : K_s1_e4m3[4_toks][4_u32]   ( 16 B / tok, 16x FP8 E4M3FN per-16 scales)
//     - u32 [272 .. 287] ( 64 B) : V_s1_e4m3[4_toks][4_u32]   ( 16 B / tok, 16x FP8 E4M3FN per-16 scales)
//   KV_pages_sc    : [max_pages, Hkv, 128_blks, 8] float      ( 32 B / 4-tok block = 8 B / tok / hkv, identical to K4V4/K8V8!)
//     - f32 [0 .. 3] : K_s2[0..3] (per-token FP32 tensor scale)
//     - f32 [4 .. 7] : V_s2[0..3] (per-token FP32 tensor scale)
//
// Properties:
//   - Native Blackwell `cvt.rn.satfinite.e2m1x2.f32`, `cvt.rn.f16x2.e2m1x2`, `cvt.rn.satfinite.e4m3x2.f32`,
//     and `cvt.rn.f16x2.e4m3x2` instructions (with portable software fallbacks).
//   - Zero WHT rotation required -> Q and Rolling FP16 Tail operate directly in original space!
//   - Reuses `qsa_k4v4::RollingTailView<TailT>` & `RollingTailConstView<TailT>` seamlessly.
//   - All kernels are 0 B register spills, 0 B stack frame, 0 [R+UR] traps, and 100% CUDA-Graph capturable!

#include "qsa_k4v4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace optc::kernels::qsa_nvfp4 {

static constexpr int kPageTokens       = 512;
static constexpr int kBlockTokens      = 4;
static constexpr int kBlocksPerPage    = 128;
static constexpr int kNvfp4BlockBytes  = 1152;
static constexpr int kNvfp4BlockU32    = 288; // 128 (K) + 128 (V) + 16 (K_s1) + 16 (V_s1)
static constexpr int kNvfp4KOffU32     = 0;
static constexpr int kNvfp4VOffU32     = 128;
static constexpr int kNvfp4KS1OffU32   = 256;
static constexpr int kNvfp4VS1OffU32   = 272;
static constexpr int kNvfp4PageBytesPerHkv = kBlocksPerPage * kNvfp4BlockBytes; // 147,456 B
static constexpr int kNvfp4FlashSplits = 42;
static constexpr int kMaxDecodeSplits  = 128;

namespace detail {

static constexpr float kE4m3Max = 448.0f;

__device__ __forceinline__ uint8_t f32_to_e4m3fn_rn(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t raw2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;\n" : "=h"(raw2) : "f"(x));
    return static_cast<uint8_t>(raw2 & 0xFFu);
#else
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
#endif
}

__device__ __forceinline__ float e4m3fn_to_f32(uint8_t bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const uint16_t pair = static_cast<uint16_t>(bits);
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_u32) : "h"(pair));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_u32);
    return __low2float(h2);
#else
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(bits, __NV_E4M3);
    return __half2float(__half(hr));
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1_nib_rtne_sw(float v) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t mag;
    if      (a <= 0.25f) mag = 0u;
    else if (a <  0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a <  1.75f) mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a <  3.50f) mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ uint32_t pack8_e2m1_u32(const float (&v)[8], float inv_sc) {
    const float q0 = v[0] * inv_sc;
    const float q1 = v[1] * inv_sc;
    const float q2 = v[2] * inv_sc;
    const float q3 = v[3] * inv_sc;
    const float q4 = v[4] * inv_sc;
    const float q5 = v[5] * inv_sc;
    const float q6 = v[6] * inv_sc;
    const float q7 = v[7] * inv_sc;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    uint32_t out;
    asm("{ .reg .b8 __b0, __b1, __b2, __b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7;\n"
        "  mov.b32 %0, {__b0, __b1, __b2, __b3}; }\n"
        : "=r"(out)
        : "f"(q0), "f"(q1), "f"(q2), "f"(q3),
          "f"(q4), "f"(q5), "f"(q6), "f"(q7));
    return out;
#else
    const uint32_t b0 = quant_e2m1_nib_rtne_sw(q0) | (quant_e2m1_nib_rtne_sw(q1) << 4);
    const uint32_t b1 = quant_e2m1_nib_rtne_sw(q2) | (quant_e2m1_nib_rtne_sw(q3) << 4);
    const uint32_t b2 = quant_e2m1_nib_rtne_sw(q4) | (quant_e2m1_nib_rtne_sw(q5) << 4);
    const uint32_t b3 = quant_e2m1_nib_rtne_sw(q6) | (quant_e2m1_nib_rtne_sw(q7) << 4);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

__device__ __forceinline__ void unpack8_e2m1_u32_f32(uint32_t w, float (&out)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    uint32_t h0, h1, h2, h3;
    asm("{ .reg .b8 __b0, __b1, __b2, __b3;\n"
        "  mov.b32 {__b0, __b1, __b2, __b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, __b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, __b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(w));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
#else
    const __half2 h0 = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w >>  0) & 0xFFu), __NV_E2M1));
    const __half2 h1 = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w >>  8) & 0xFFu), __NV_E2M1));
    const __half2 h2 = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w >> 16) & 0xFFu), __NV_E2M1));
    const __half2 h3 = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w >> 24) & 0xFFu), __NV_E2M1));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
#endif
}

// Compute per-token FP32 tensor scale `out_s2` and per-16-dim FP8 E4M3FN block scale `out_s1_u8`
// across 32 lanes x 8 dims/lane (= 256 dims = 16 blocks of 16; lanes 2*b and 2*b+1 share block b).
__device__ __forceinline__ float compute_nvfp4_scales_warp_8(
    const float (&v)[8],
    uint8_t& out_s1_u8,
    float& out_s2
) {
    float amax_lane = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax_lane = fmaxf(amax_lane, fabsf(v[i]));

    // 2 adjacent lanes = 16 consecutive dims (1 NVFP4 block-16!)
    const float amax_blk16 = fmaxf(amax_lane, __shfl_xor_sync(0xffffffffu, amax_lane, 1));

    // Warp-wide token amax across all 16 blocks
    float amax_tok = amax_blk16;
    amax_tok = fmaxf(amax_tok, __shfl_xor_sync(0xffffffffu, amax_tok, 2));
    amax_tok = fmaxf(amax_tok, __shfl_xor_sync(0xffffffffu, amax_tok, 4));
    amax_tok = fmaxf(amax_tok, __shfl_xor_sync(0xffffffffu, amax_tok, 8));
    amax_tok = fmaxf(amax_tok, __shfl_xor_sync(0xffffffffu, amax_tok, 16));

    if (!(amax_tok > 0.0f)) {
        out_s2    = 0.0f;
        out_s1_u8 = 0u;
        return 0.0f;
    }

    // Place the largest block scale at 256.0 in E4M3FN (exact power-of-two normal, 16,384x dynamic range down to 2^-6!)
    const float s2 = fmaxf(amax_tok * (1.0f / (6.0f * 256.0f)), 1e-20f);
    out_s2 = s2;

    if (!(amax_blk16 > 0.0f)) {
        out_s1_u8 = 0u;
        return 0.0f;
    }

    const float raw_s1 = fminf(amax_blk16 / (6.0f * s2), kE4m3Max);
    const uint8_t s1_u8 = f32_to_e4m3fn_rn(raw_s1);
    out_s1_u8 = s1_u8;
    const float s1_deq = e4m3fn_to_f32(s1_u8);
    const float eff_sc = s2 * s1_deq;
    return (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
}

// Store 16 per-block FP8 scales (replicated in lane 2*b and 2*b+1) as 4 contiguous uint32_t (16 B coalesced)
__device__ __forceinline__ void store_warp_s1_u8_as_u32x4(uint32_t* dst_u32, uint8_t s1_u8, int lane) {
    const uint32_t b0 = static_cast<uint32_t>(s1_u8);
    const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 2);
    const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 4);
    const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b1, 4);
    if ((lane & 7) == 0) {
        dst_u32[lane >> 3] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// Load lane's FP8 block-16 scale (for block b = lane >> 1) and convert to FP32
__device__ __forceinline__ float load_lane_s1_f32(const uint32_t* s1_u32_4, int lane) {
    const uint32_t w = __ldg(s1_u32_4 + (lane >> 3));
    const uint32_t shift = static_cast<uint32_t>((lane >> 1) & 3) * 8u;
    return e4m3fn_to_f32(static_cast<uint8_t>((w >> shift) & 0xFFu));
}

// Core 1,152-Byte Token Quantize & Store (`D = 256`, 1 warp = 32 lanes x 8 dims/lane)
__device__ __forceinline__ void quantize_store_nvfp4_token_d256(
    const float (&kf)[8],
    const float (&vf)[8],
    int lane,
    uint32_t* __restrict__ KV_pages_nvfp4,
    float*    __restrict__ KV_pages_sc,
    int phys_page, int hkv, int Hkv, int blk_in_page, int tok_in_blk
) {
    const size_t blk_idx = (static_cast<size_t>(phys_page) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
    uint32_t* blk_u32 = KV_pages_nvfp4 + blk_idx * kNvfp4BlockU32;
    float*    blk_sc  = KV_pages_sc    + blk_idx * 8;

    uint8_t k_s1 = 0u, v_s1 = 0u;
    float   k_s2 = 0.0f, v_s2 = 0.0f;
    const float inv_k = compute_nvfp4_scales_warp_8(kf, k_s1, k_s2);
    const float inv_v = compute_nvfp4_scales_warp_8(vf, v_s1, v_s2);

    const uint32_t kw = pack8_e2m1_u32(kf, inv_k);
    const uint32_t vw = pack8_e2m1_u32(vf, inv_v);

    blk_u32[kNvfp4KOffU32 + tok_in_blk * 32 + lane] = kw;
    blk_u32[kNvfp4VOffU32 + tok_in_blk * 32 + lane] = vw;
    store_warp_s1_u8_as_u32x4(blk_u32 + kNvfp4KS1OffU32 + tok_in_blk * 4, k_s1, lane);
    store_warp_s1_u8_as_u32x4(blk_u32 + kNvfp4VS1OffU32 + tok_in_blk * 4, v_s1, lane);

    if (lane == 0) {
        blk_sc[tok_in_blk]     = k_s2;
        blk_sc[4 + tok_in_blk] = v_s2;
    }
}

// Block-4 Attention Step for Decode (NO rotation -> accumulates directly into original-space `o8`!)
__device__ __forceinline__ void nvfp4_block_step_d256(
    const uint32_t* __restrict__ KV_pages_nvfp4,
    const float*    __restrict__ KV_pages_sc,
    int page_id, int blk_in_page, int hkv, int Hkv,
    int kv_base_pos, int causal_len,
    int lane,
    const float (&q_sc)[8], // Q * scale * log2e (original space!)
    float (&o8)[8], float& m_i, float& l_i
) {
    const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
    const uint32_t* blk_u32 = KV_pages_nvfp4 + blk_idx * kNvfp4BlockU32;
    const float*    blk_sc  = KV_pages_sc    + blk_idx * 8;

    // Coalesced 8-float tensor scale load (lanes 0..7 -> shfl broadcast)
    const float sc_my = (lane < 8) ? __ldg(blk_sc + lane) : 0.0f;
    const float ks2_0 = __shfl_sync(0xffffffffu, sc_my, 0);
    const float ks2_1 = __shfl_sync(0xffffffffu, sc_my, 1);
    const float ks2_2 = __shfl_sync(0xffffffffu, sc_my, 2);
    const float ks2_3 = __shfl_sync(0xffffffffu, sc_my, 3);
    const float vs2_0 = __shfl_sync(0xffffffffu, sc_my, 4);
    const float vs2_1 = __shfl_sync(0xffffffffu, sc_my, 5);
    const float vs2_2 = __shfl_sync(0xffffffffu, sc_my, 6);
    const float vs2_3 = __shfl_sync(0xffffffffu, sc_my, 7);

    // Load 4 tokens' K E2M1 words & FP8 block-16 scales
    const uint32_t kw0 = __ldg(blk_u32 + kNvfp4KOffU32 +  0 + lane);
    const uint32_t kw1 = __ldg(blk_u32 + kNvfp4KOffU32 + 32 + lane);
    const uint32_t kw2 = __ldg(blk_u32 + kNvfp4KOffU32 + 64 + lane);
    const uint32_t kw3 = __ldg(blk_u32 + kNvfp4KOffU32 + 96 + lane);

    const float ks0 = ks2_0 * load_lane_s1_f32(blk_u32 + kNvfp4KS1OffU32 +  0, lane);
    const float ks1 = ks2_1 * load_lane_s1_f32(blk_u32 + kNvfp4KS1OffU32 +  4, lane);
    const float ks2 = ks2_2 * load_lane_s1_f32(blk_u32 + kNvfp4KS1OffU32 +  8, lane);
    const float ks3 = ks2_3 * load_lane_s1_f32(blk_u32 + kNvfp4KS1OffU32 + 12, lane);

    // Pre-issue V loads
    const uint32_t vw0 = __ldg(blk_u32 + kNvfp4VOffU32 +  0 + lane);
    const uint32_t vw1 = __ldg(blk_u32 + kNvfp4VOffU32 + 32 + lane);
    const uint32_t vw2 = __ldg(blk_u32 + kNvfp4VOffU32 + 64 + lane);
    const uint32_t vw3 = __ldg(blk_u32 + kNvfp4VOffU32 + 96 + lane);

    const float vs0 = vs2_0 * load_lane_s1_f32(blk_u32 + kNvfp4VS1OffU32 +  0, lane);
    const float vs1 = vs2_1 * load_lane_s1_f32(blk_u32 + kNvfp4VS1OffU32 +  4, lane);
    const float vs2 = vs2_2 * load_lane_s1_f32(blk_u32 + kNvfp4VS1OffU32 +  8, lane);
    const float vs3 = vs2_3 * load_lane_s1_f32(blk_u32 + kNvfp4VS1OffU32 + 12, lane);

    auto dot_k = [&](uint32_t kw, float ks) -> float {
        float kv[8];
        unpack8_e2m1_u32_f32(kw, kv);
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc = fmaf(q_sc[i], kv[i], acc);
        return acc * ks;
    };

    float d0 = dot_k(kw0, ks0);
    float d1 = dot_k(kw1, ks1);
    float d2 = dot_k(kw2, ks2);
    float d3 = dot_k(kw3, ks3);

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, o);
        d1 += __shfl_xor_sync(0xffffffffu, d1, o);
        d2 += __shfl_xor_sync(0xffffffffu, d2, o);
        d3 += __shfl_xor_sync(0xffffffffu, d3, o);
    }

    const bool ok0 = (kv_base_pos + 0 < causal_len);
    const bool ok1 = (kv_base_pos + 1 < causal_len);
    const bool ok2 = (kv_base_pos + 2 < causal_len);
    const bool ok3 = (kv_base_pos + 3 < causal_len);
    if (!ok0) d0 = -1e30f;
    if (!ok1) d1 = -1e30f;
    if (!ok2) d2 = -1e30f;
    if (!ok3) d3 = -1e30f;

    const float m_blk   = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
    const float m_new   = fmaxf(m_i, m_blk);
    const float exp_old = (l_i > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_i - m_new) : 0.0f;
    const float w0 = ok0 ? qsa_k4v4_detail::ex2_approx(d0 - m_new) : 0.0f;
    const float w1 = ok1 ? qsa_k4v4_detail::ex2_approx(d1 - m_new) : 0.0f;
    const float w2 = ok2 ? qsa_k4v4_detail::ex2_approx(d2 - m_new) : 0.0f;
    const float w3 = ok3 ? qsa_k4v4_detail::ex2_approx(d3 - m_new) : 0.0f;

    const float we0 = w0 * vs0;
    const float we1 = w1 * vs1;
    const float we2 = w2 * vs2;
    const float we3 = w3 * vs3;

    float vv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

    unpack8_e2m1_u32_f32(vw0, vv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] = fmaf(we0, vv[i], o8[i]);

    unpack8_e2m1_u32_f32(vw1, vv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] = fmaf(we1, vv[i], o8[i]);

    unpack8_e2m1_u32_f32(vw2, vv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] = fmaf(we2, vv[i], o8[i]);

    unpack8_e2m1_u32_f32(vw3, vv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] = fmaf(we3, vv[i], o8[i]);

    l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
    m_i = m_new;
}

} // namespace detail

// ============================================================================
// 1) Rolling Tail Flush Kernels (FP16/BF16 Tail Page -> 1,152 B/blk NVFP4 History)
// ============================================================================
template <int D = 256, typename TailT = __half>
static __global__ void __launch_bounds__(256, 4)
qsa_nvfp4_flush_tail_page_if_needed_kernel(
    const TailT* __restrict__ K_tail,
    const TailT* __restrict__ V_tail,
    int32_t*     __restrict__ tail_page_ids,
    uint32_t*    __restrict__ KV_pages_nvfp4,
    float*       __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages,
    int target_slot_mode
) {
    static_assert(D == 256, "qsa_nvfp4_flush_tail_page_if_needed_kernel requires D == 256");
    if (tail_pages <= 0) return;

    bool has_valid = false;
    int min_pos = 0x7fffffff;
    int max_pos = -1;
    for (int i = 0; i < T; ++i) {
        const int p = __ldg(pos_ids + i);
        if (p < 0) continue;
        has_valid = true;
        if (p < min_pos) min_pos = p;
        if (p > max_pos) max_pos = p;
    }
    if (!has_valid) return;
    const int lp = (target_slot_mode == 0) ? (min_pos >> 9) : (max_pos >> 9);
    if (target_slot_mode == 1 && lp == (min_pos >> 9)) return;

    const int ring_slot = qsa_k4v4::detail::ring_slot_of(lp, tail_pages);
    const int old_lp    = __ldg(tail_page_ids + ring_slot);
    if (old_lp < 0 || old_lp == lp) return;

    const int hkv = static_cast<int>(blockIdx.y);
    if (hkv >= Hkv) return;

    const int tid         = threadIdx.x;
    const int warp_in_cta = tid >> 5;
    const int lane        = tid & 31;
    const int blk_in_page = static_cast<int>(blockIdx.x) * 2 + (warp_in_cta >> 2);
    const int tok_in_blk  = warp_in_cta & 3;
    if (blk_in_page >= kBlocksPerPage) return;

    const int slot_tok  = blk_in_page * 4 + tok_in_blk;
    const int phys_page = __ldg(page_table + old_lp);
    const size_t tail_off =
        (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane * 8;

    float kf[8], vf[8];
    qsa_k4v4::detail::load_vec8_f32(K_tail + tail_off, kf);
    qsa_k4v4::detail::load_vec8_f32(V_tail + tail_off, vf);

    detail::quantize_store_nvfp4_token_d256(
        kf, vf, lane, KV_pages_nvfp4, KV_pages_sc, phys_page, hkv, Hkv, blk_in_page, tok_in_blk);
}

template <int D = 256, typename TailT = __half>
static __global__ void __launch_bounds__(256, 4)
qsa_nvfp4_flush_aged_tail_slots_kernel(
    const TailT* __restrict__ K_tail,
    const TailT* __restrict__ V_tail,
    const int32_t* __restrict__ tail_page_ids,
    uint32_t*    __restrict__ KV_pages_nvfp4,
    float*       __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages
) {
    static_assert(D == 256, "qsa_nvfp4_flush_aged_tail_slots_kernel requires D == 256");
    const int ring_slot = static_cast<int>(blockIdx.z);
    if (ring_slot >= tail_pages) return;

    const int max_pos = max(__ldg(pos_ids), __ldg(pos_ids + (T - 1)));
    const int max_lp  = max_pos >> 9;
    const int tail_start_page = max(0, max_lp - tail_pages + 1);
    const int old_lp  = __ldg(tail_page_ids + ring_slot);
    if (old_lp < 0 || old_lp >= tail_start_page) return;

    const int hkv = static_cast<int>(blockIdx.y);
    if (hkv >= Hkv) return;

    const int tid         = threadIdx.x;
    const int warp_in_cta = tid >> 5;
    const int lane        = tid & 31;
    const int blk_in_page = static_cast<int>(blockIdx.x) * 2 + (warp_in_cta >> 2);
    const int tok_in_blk  = warp_in_cta & 3;
    if (blk_in_page >= kBlocksPerPage) return;

    const int slot_tok  = blk_in_page * 4 + tok_in_blk;
    const int phys_page = __ldg(page_table + old_lp);
    const size_t tail_off =
        (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane * 8;

    float kf[8], vf[8];
    qsa_k4v4::detail::load_vec8_f32(K_tail + tail_off, kf);
    qsa_k4v4::detail::load_vec8_f32(V_tail + tail_off, vf);

    detail::quantize_store_nvfp4_token_d256(
        kf, vf, lane, KV_pages_nvfp4, KV_pages_sc, phys_page, hkv, Hkv, blk_in_page, tok_in_blk);
}

// ============================================================================
// 2) Scatter / Write Kernels (Qwen4 Fused Norm+RoPE & Post-RoPE K,V)
// ============================================================================
template <int D = 256, int N_ROT = 64, typename TailT = __half>
static __global__ void __launch_bounds__(128, 6)
qsa_nvfp4_tail_fused_norm_rope_prefill_scatter_kernel(
    const __nv_bfloat16* __restrict__ QG_in,
    const __nv_bfloat16* __restrict__ KV_in,
    __nv_bfloat16*       __restrict__ Q_out,
    const float*         __restrict__ q_gamma,
    const float*         __restrict__ k_gamma,
    TailT*               __restrict__ K_tail,
    TailT*               __restrict__ V_tail,
    int32_t*             __restrict__ tail_page_ids,
    uint32_t*            __restrict__ KV_pages_nvfp4,
    float*               __restrict__ KV_pages_sc,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    int T, int Hq, int Hkv, int tail_pages,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    __nv_bfloat16*       __restrict__ Gate_out = nullptr
) {
    static_assert(D == 256, "qsa_nvfp4_tail_fused_norm_rope_prefill_scatter_kernel requires D == 256");
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid >> 5;
    const int lane       = tid & 31;
    const int t          = static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    if (t >= T) return;

    const int  h     = static_cast<int>(blockIdx.y);
    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane * 8;
    const int  pos   = __ldg(pos_ids + t);

    if (is_q) {
        const __nv_bfloat16* q_src = QG_in + static_cast<size_t>(t) * (2 * C_q) + h_idx * D + d0;
        if (Gate_out != nullptr) {
            const uint4 g_raw = *reinterpret_cast<const uint4*>(q_src + C_q);
            *reinterpret_cast<uint4*>(Gate_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0) = g_raw;
        }
        float qv[8];
        qsa_k4v4::detail::load_vec8_f32(q_src, qv);
        qsa_k4v4::detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(qv, q_gamma, tid, lane, d0, pos, rope_theta, eps);
        qsa_k4v4::detail::store_vec8_f32(Q_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0, qv);
        return;
    }

    if (pos < 0 || h_idx >= Hkv) return;

    const int max_pos         = max(__ldg(pos_ids), __ldg(pos_ids + (T - 1)));
    const int max_lp          = max_pos >> 9;
    const int tail_start_page = (tail_pages > 0) ? max(0, max_lp - tail_pages + 1) : (max_lp + 1);
    const int lp              = pos >> 9;

    const size_t kv_in_off = static_cast<size_t>(t) * (2 * C_kv) + h_idx * D + d0;
    float kf[8];
    qsa_k4v4::detail::load_vec8_f32(KV_in + kv_in_off, kf);
    qsa_k4v4::detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(kf, k_gamma, tid, lane, d0, pos, rope_theta, eps);

    if (lp >= tail_start_page && tail_pages > 0) {
        const int ring_slot = qsa_k4v4::detail::ring_slot_of(lp, tail_pages);
        const int slot_tok  = pos & 511;
        const size_t tail_off =
            (((static_cast<size_t>(ring_slot) * Hkv + h_idx) * kPageTokens) + slot_tok) * D + d0;
        qsa_k4v4::detail::store_vec8_f32(K_tail + tail_off, kf);
        qsa_k4v4::detail::copy_vec8(V_tail + tail_off, KV_in + kv_in_off + C_kv);
        if (h_idx == 0 && lane == 0) {
            tail_page_ids[ring_slot] = lp;
        }
    } else {
        float vf[8];
        qsa_k4v4::detail::load_vec8_f32(KV_in + kv_in_off + C_kv, vf);
        const int phys_page   = __ldg(page_table + lp);
        const int blk_in_page = (pos & 511) >> 2;
        const int tok_in_blk  = pos & 3;
        detail::quantize_store_nvfp4_token_d256(
            kf, vf, lane, KV_pages_nvfp4, KV_pages_sc, phys_page, h_idx, Hkv, blk_in_page, tok_in_blk);
    }
}

template <int D = 256, int N_ROT = 64>
static __global__ void __launch_bounds__(128, 6)
qsa_kv_only_norm_rope_scatter_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ KV_in,
    const float*         __restrict__ k_gamma,
    uint32_t*            __restrict__ KV_pages_nvfp4,
    float*               __restrict__ KV_pages_sc,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    int n_commit, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f
) {
    static_assert(D == 256, "qsa_kv_only_norm_rope_scatter_nvfp4_kernel requires D == 256");
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid >> 5;
    const int lane       = tid & 31;
    const int t          = static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    const int h_idx      = static_cast<int>(blockIdx.y);
    if (t >= n_commit || h_idx >= Hkv || KV_pages_nvfp4 == nullptr) return;
    const int pos = __ldg(pos_ids + t);
    if (pos < 0) return;

    const int C_kv = Hkv * D;
    const int d0   = lane * 8;
    const size_t kv_in_off = static_cast<size_t>(t) * (2 * C_kv) + h_idx * D + d0;
    float kf[8], vf[8];
    qsa_k4v4::detail::load_vec8_f32(KV_in + kv_in_off, kf);
    qsa_k4v4::detail::load_vec8_f32(KV_in + kv_in_off + C_kv, vf);
    qsa_k4v4::detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(kf, k_gamma, tid, lane, d0, pos, rope_theta, eps);

    const int phys_page   = __ldg(page_table + (pos >> 9));
    const int blk_in_page = (pos & 511) >> 2;
    const int tok_in_blk  = pos & 3;
    detail::quantize_store_nvfp4_token_d256(
        kf, vf, lane, KV_pages_nvfp4, KV_pages_sc, phys_page, h_idx, Hkv, blk_in_page, tok_in_blk);
}

template <int D = 256, typename TailT = __half, typename SrcT = __nv_bfloat16>
static __global__ void __launch_bounds__(128, 6)
qsa_nvfp4_tail_prefill_write_kv_kernel(
    const SrcT*    __restrict__ K_in,
    const SrcT*    __restrict__ V_in,
    TailT*         __restrict__ K_tail,
    TailT*         __restrict__ V_tail,
    int32_t*       __restrict__ tail_page_ids,
    uint32_t*      __restrict__ KV_pages_nvfp4,
    float*         __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages
) {
    static_assert(D == 256, "qsa_nvfp4_tail_prefill_write_kv_kernel requires D == 256");
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid >> 5;
    const int lane       = tid & 31;
    const int t          = static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    const int hkv        = static_cast<int>(blockIdx.y);
    if (t >= T || hkv >= Hkv) return;
    const int pos = __ldg(pos_ids + t);
    if (pos < 0) return;

    const int max_pos         = max(__ldg(pos_ids), __ldg(pos_ids + (T - 1)));
    const int max_lp          = max_pos >> 9;
    const int tail_start_page = (tail_pages > 0) ? max(0, max_lp - tail_pages + 1) : (max_lp + 1);
    const int lp              = pos >> 9;
    const size_t src_off      = (static_cast<size_t>(t) * Hkv + hkv) * D + lane * 8;

    if (lp >= tail_start_page && tail_pages > 0) {
        const int ring_slot = qsa_k4v4::detail::ring_slot_of(lp, tail_pages);
        const int slot_tok  = pos & 511;
        const size_t tail_off =
            (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane * 8;
        qsa_k4v4::detail::copy_vec8(K_tail + tail_off, K_in + src_off);
        qsa_k4v4::detail::copy_vec8(V_tail + tail_off, V_in + src_off);
        if (hkv == 0 && lane == 0) {
            tail_page_ids[ring_slot] = lp;
        }
    } else {
        float kf[8], vf[8];
        qsa_k4v4::detail::load_vec8_f32(K_in + src_off, kf);
        qsa_k4v4::detail::load_vec8_f32(V_in + src_off, vf);
        const int phys_page   = __ldg(page_table + lp);
        const int blk_in_page = (pos & 511) >> 2;
        const int tok_in_blk  = pos & 3;
        detail::quantize_store_nvfp4_token_d256(
            kf, vf, lane, KV_pages_nvfp4, KV_pages_sc, phys_page, hkv, Hkv, blk_in_page, tok_in_blk);
    }
}

// Public Launcher: Fused Q/K RMSNorm + Partial IMRoPE + Block-16 NVFP4 History / Rolling FP16 Tail Write
template <int D = 256, int N_ROT = 64, typename TailT = __half>
inline void launch_qsa_nvfp4_tail_fused_norm_rope_write_kv(
    const __nv_bfloat16* QG_in,
    const __nv_bfloat16* KV_in,
    __nv_bfloat16* Q_out,
    const float* q_gamma,
    const float* k_gamma,
    const qsa_k4v4::RollingTailView<TailT>& tail,
    uint32_t* KV_pages_nvfp4,
    float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    int T, int Hq, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr,
    __nv_bfloat16* Gate_out = nullptr
) {
    if (T <= 0 || (Hq + Hkv) <= 0) return;
    const dim3 grid_all((T + 3) / 4, Hq + Hkv);

    if (tail.tail_pages <= 0) {
        qsa_nvfp4_tail_fused_norm_rope_prefill_scatter_kernel<D, N_ROT, TailT><<<grid_all, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma,
            nullptr, nullptr, nullptr, KV_pages_nvfp4, KV_pages_sc,
            page_table, pos_ids, T, Hq, Hkv, 0, rope_theta, eps, Gate_out);
        return;
    }

    if (T > kPageTokens) {
        if (Hkv > 0) {
            qsa_nvfp4_flush_aged_tail_slots_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv, tail.tail_pages), 256, 0, stream>>>(
                tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_nvfp4, KV_pages_sc,
                page_table, pos_ids, T, Hkv, tail.tail_pages);
        }
        qsa_nvfp4_tail_fused_norm_rope_prefill_scatter_kernel<D, N_ROT, TailT><<<grid_all, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma,
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_nvfp4, KV_pages_sc,
            page_table, pos_ids, T, Hq, Hkv, tail.tail_pages, rope_theta, eps, Gate_out);
        return;
    }

    if (Hkv > 0) {
        qsa_nvfp4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), 256, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_nvfp4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages, /*target_slot_mode=*/0);
    }
    if (T > 1 && Hkv > 0) {
        qsa_k4v4::qsa_k4v4_tail_fused_norm_rope_scatter_kernel<D, N_ROT, TailT, 1><<<dim3((T + 3) / 4, Hkv), 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hq, Hkv, tail.tail_pages, rope_theta, eps, Gate_out);
        qsa_nvfp4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), 256, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_nvfp4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages, /*target_slot_mode=*/1);
        qsa_k4v4::qsa_k4v4_tail_fused_norm_rope_scatter_kernel<D, N_ROT, TailT, 2><<<grid_all, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hq, Hkv, tail.tail_pages, rope_theta, eps, Gate_out);
    } else {
        qsa_k4v4::qsa_k4v4_tail_fused_norm_rope_scatter_kernel<D, N_ROT, TailT, 0><<<grid_all, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hq, Hkv, tail.tail_pages, rope_theta, eps, Gate_out);
    }
}

// Public Launcher: Post-RoPE K,V Write (Block-16 NVFP4 History + Rolling FP16 Tail)
template <int D = 256, typename TailT = __half, typename SrcT = __nv_bfloat16>
inline void launch_qsa_nvfp4_tail_write_kv(
    const SrcT* K_in,
    const SrcT* V_in,
    const qsa_k4v4::RollingTailView<TailT>& tail,
    uint32_t* KV_pages_nvfp4,
    float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    int T, int Hkv,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || Hkv <= 0) return;
    const dim3 grid_kv((T + 3) / 4, Hkv);

    if (tail.tail_pages <= 0) {
        qsa_nvfp4_tail_prefill_write_kv_kernel<D, TailT, SrcT><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, nullptr, nullptr, nullptr, KV_pages_nvfp4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, 0);
        return;
    }

    if (T > kPageTokens) {
        qsa_nvfp4_flush_aged_tail_slots_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv, tail.tail_pages), 256, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_nvfp4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages);
        qsa_nvfp4_tail_prefill_write_kv_kernel<D, TailT, SrcT><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_nvfp4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages);
        return;
    }

    qsa_nvfp4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), 256, 0, stream>>>(
        tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_nvfp4, KV_pages_sc,
        page_table, pos_ids, T, Hkv, tail.tail_pages, /*target_slot_mode=*/0);
    if (T > 1) {
        qsa_k4v4::qsa_k4v4_tail_scatter_kv_kernel<D, TailT, SrcT, 1><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hkv, tail.tail_pages, 0);
        qsa_nvfp4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), 256, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_nvfp4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages, /*target_slot_mode=*/1);
        qsa_k4v4::qsa_k4v4_tail_scatter_kv_kernel<D, TailT, SrcT, 2><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hkv, tail.tail_pages, 0);
    } else {
        qsa_k4v4::qsa_k4v4_tail_scatter_kv_kernel<D, TailT, SrcT, 0><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hkv, tail.tail_pages, 0);
    }
}

// ============================================================================
// 3) Split-K FlashDecode + Reduce-Gate (Block-16 NVFP4 + Rolling FP16 Tail)
//    - Single original-space accumulator for both NVFP4 history and FP16 tail!
//    - 100% CUDA-Graph capturable, 0 B spills, 0 B stack!
// ============================================================================
template <int D = 256, typename TailT = __half>
static __global__ void __launch_bounds__(256, 2)
qsa_nvfp4_tail_decode_split_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t*      __restrict__ KV_pages_nvfp4,
    const float*         __restrict__ KV_pages_sc,
    qsa_k4v4::RollingTailConstView<TailT> tail,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    const int32_t*       __restrict__ sparse_blocks, int n_sparse_blocks,
    float*               __restrict__ part_m,
    float*               __restrict__ part_l,
    float*               __restrict__ part_o,
    int T, int Hq, int Hkv,
    float scale,
    int S_splits
) {
    static_assert(D == 256, "qsa_nvfp4_tail_decode_split_kernel requires D == 256");
    constexpr float kLog2e = 1.4426950408889634f;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 8) ? 1 : ((gqa + 7) >> 3);
    const int split_id = static_cast<int>(blockIdx.x) / n_hq_grp;
    const int hq_grp   = static_cast<int>(blockIdx.x) % n_hq_grp;
    const int hkv      = static_cast<int>(blockIdx.y);
    const int t        = static_cast<int>(blockIdx.z);
    if (t >= T || hkv >= Hkv || split_id >= S_splits) return;

    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int hq_local = hq_grp * 8 + warp;
    const int hq       = hkv * gqa + hq_local;

    __shared__ int32_t sh_tail_ids[qsa_k4v4::kMaxTailPages];
    if (threadIdx.x < qsa_k4v4::kMaxTailPages) {
        sh_tail_ids[threadIdx.x] = (threadIdx.x < tail.tail_pages && tail.tail_page_ids != nullptr)
            ? __ldg(tail.tail_page_ids + threadIdx.x) : -1;
    }
    __syncthreads();

    if (hq_local >= gqa || hq >= Hq) return;

    const int pos         = __ldg(pos_ids + t);
    const int causal_len  = pos + 1;
    const int total_blks  = (causal_len + 3) >> 2;
    const bool use_sparse = (sparse_blocks != nullptr && n_sparse_blocks > 0 && total_blks > n_sparse_blocks);
    const int n_work      = use_sparse ? n_sparse_blocks : total_blks;
    const int32_t* sb_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;

    const int blks_per_split = (n_work + S_splits - 1) / S_splits;
    const int b_beg = split_id * blks_per_split;
    const int b_end = min(b_beg + blks_per_split, n_work);

    const size_t part_idx = (static_cast<size_t>(t) * Hq + hq) * S_splits + split_id;
    if (b_beg >= b_end) {
        if (lane == 0) {
            part_m[part_idx] = -1e30f;
            part_l[part_idx] = 0.0f;
        }
        return;
    }

    const size_t q_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
    const float sc_log2 = scale * kLog2e;
    float q_sc[8];
    qsa_k4v4::detail::load_vec8_f32(Q + q_off, q_sc);
    #pragma unroll
    for (int i = 0; i < 8; ++i) q_sc[i] *= sc_log2;

    const qsa_k4v4::detail::PackedTailQ4<TailT> pq_tail =
        qsa_k4v4::detail::load_packed_tail_q4<TailT>(Q + q_off, sc_log2);

    float o8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i = -1e30f, l_i = 0.0f;

    for (int bi = b_beg; bi < b_end; ++bi) {
        const int blk_id = use_sparse ? __ldg(sb_row + bi) : bi;
        if (blk_id < 0 || blk_id >= total_blks) continue;

        const int kv_base_pos = blk_id << 2;
        const int lp          = kv_base_pos >> 9;
        const int blk_in_page = blk_id & 127;

        int hit_slot = -1;
        if (tail.tail_pages > 0) {
            const int rslot = qsa_k4v4::detail::ring_slot_of(lp, tail.tail_pages);
            if (sh_tail_ids[rslot] == lp) hit_slot = rslot;
        }

        if (hit_slot >= 0) {
            qsa_k4v4::detail::tail_block_step_d256<TailT>(
                tail.K_tail, tail.V_tail, hit_slot, blk_in_page, hkv, Hkv,
                kv_base_pos, causal_len, lane, pq_tail, o8, m_i, l_i);
        } else {
            const int phys_page = __ldg(page_table + lp);
            detail::nvfp4_block_step_d256(
                KV_pages_nvfp4, KV_pages_sc, phys_page, blk_in_page, hkv, Hkv,
                kv_base_pos, causal_len, lane, q_sc, o8, m_i, l_i);
        }
    }

    if (lane == 0) {
        part_m[part_idx] = m_i;
        part_l[part_idx] = l_i;
    }
    float* po = part_o + part_idx * D + lane * 8;
    *reinterpret_cast<float4*>(po + 0) = make_float4(o8[0], o8[1], o8[2], o8[3]);
    *reinterpret_cast<float4*>(po + 4) = make_float4(o8[4], o8[5], o8[6], o8[7]);
}

template <int D = 256, bool FUSE_H64_ROT = false>
static __global__ void __launch_bounds__(128, 6)
qsa_nvfp4_tail_decode_reduce_kernel(
    const float*         __restrict__ part_m,
    const float*         __restrict__ part_l,
    const float*         __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16*       __restrict__ Y,
    int T, int Hq, int gate_row_stride,
    int S_splits
) {
    static_assert(D == 256, "qsa_nvfp4_tail_decode_reduce_kernel requires D == 256");
    const int hq   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    if (t >= T || hq >= Hq) return;

    const int tid  = threadIdx.x; // 0..127 (2 dims/thread -> 256 dims)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_m[kMaxDecodeSplits];
    __shared__ float sh_w[kMaxDecodeSplits];
    __shared__ float sh_l_tot;

    const size_t base_idx = (static_cast<size_t>(t) * Hq + hq) * S_splits;
    if (tid < S_splits) {
        sh_m[tid] = part_m[base_idx + tid];
    }
    __syncthreads();

    if (warp == 0) {
        float m_max = -1e30f;
        for (int s = lane; s < S_splits; s += 32) {
            m_max = fmaxf(m_max, sh_m[s]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, o));

        float l_sum = 0.0f;
        for (int s = lane; s < S_splits; s += 32) {
            const float lp = part_l[base_idx + s];
            const float w  = (lp > 0.0f) ? qsa_k4v4_detail::ex2_approx(sh_m[s] - m_max) : 0.0f;
            sh_w[s] = w;
            l_sum += lp * w;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) l_sum += __shfl_xor_sync(0xffffffffu, l_sum, o);
        if (lane == 0) sh_l_tot = l_sum;
    }
    __syncthreads();

    const float inv_l = (sh_l_tot > 0.0f) ? (1.0f / sh_l_tot) : 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    for (int s = 0; s < S_splits; ++s) {
        const float w = sh_w[s];
        if (w > 0.0f) {
            const float2 ov = *reinterpret_cast<const float2*>(part_o + (base_idx + s) * D + tid * 2);
            o0 = fmaf(w, ov.x, o0);
            o1 = fmaf(w, ov.y, o1);
        }
    }

    float y0 = o0 * inv_l;
    float y1 = o1 * inv_l;
    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + tid * 2;
    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + tid * 2)
            : y_off;
        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + g_off));
        y0 *= (1.0f / (1.0f + __expf(-gf.x)));
        y1 *= (1.0f / (1.0f + __expf(-gf.y)));
    }

    if constexpr (!FUSE_H64_ROT) {
        *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = __floats2bfloat162_rn(y0, y1);
    } else {
        qsa_k4v4_detail::wht64_warp_2_unscaled(y0, y1, lane);
        __half* Yh = reinterpret_cast<__half*>(Y) + y_off;
        *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(y0 * 0.125f, y1 * 0.125f);
    }
}

template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_nvfp4_tail_decode(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_nvfp4,
    const float* KV_pages_sc,
    const qsa_k4v4::RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    int S_splits = kNvfp4FlashSplits,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || S_splits <= 0) return;
    if (S_splits > kMaxDecodeSplits) S_splits = kMaxDecodeSplits;
    const float scale  = 1.0f / std::sqrt(static_cast<float>(D));
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 8) ? 1 : ((gqa + 7) >> 3);
    const int threads  = (n_hq_grp == 1) ? (gqa * 32) : 256;
    qsa_nvfp4_tail_decode_split_kernel<D, TailT><<<dim3(S_splits * n_hq_grp, Hkv, T), threads, 0, stream>>>(
        Q, KV_pages_nvfp4, KV_pages_sc, tail, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, part_m, part_l, part_o,
        T, Hq, Hkv, scale, S_splits);
    qsa_nvfp4_tail_decode_reduce_kernel<D, FUSE_H64_ROT><<<dim3(Hq, T), 128, 0, stream>>>(
        part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S_splits);
}

// Tree-Verify Reduce-Gate Kernel (merges committed NVFP4/FP16-tail Split-K + transient tree KV)
template <int D = 256, bool FUSE_H64_ROT = false>
static __global__ void __launch_bounds__(128, 4)
qsa_nvfp4_tail_decode_tree_reduce_kernel(
    const float*         __restrict__ part_m,
    const float*         __restrict__ part_l,
    const float*         __restrict__ part_o,
    const __nv_bfloat16* __restrict__ Q_tree,
    const __nv_bfloat16* __restrict__ K_tree,
    const __nv_bfloat16* __restrict__ V_tree,
    const uint32_t*      __restrict__ ancestor_mask,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16*       __restrict__ Y,
    int T, int Hq, int Hkv,
    int base_pos_arg,
    float scale,
    int gate_row_stride,
    int S_splits,
    const int32_t*       __restrict__ d_base_pos = nullptr
) {
    static_assert(D == 256, "qsa_nvfp4_tail_decode_tree_reduce_kernel requires D == 256");
    const int hq   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (hq >= Hq || t >= T) return;

    const int hkv = hq / (Hq / Hkv);
    const int base_pos = (d_base_pos != nullptr) ? __ldg(d_base_pos) : base_pos_arg;
    const uint32_t anc_mask = __ldg(ancestor_mask + t);

    __shared__ float sh_m[kMaxDecodeSplits];
    __shared__ float sh_w[kMaxDecodeSplits];
    __shared__ float sh_wred[4];
    __shared__ float sh_m_comm;
    __shared__ float sh_l_comm;
    __shared__ float sh_score_j;

    float acc0 = 0.0f, acc1 = 0.0f;
    float m_comm = -1e30f;
    float l_comm = 0.0f;
    if (base_pos > 0) {
        const size_t base_idx = (static_cast<size_t>(t) * Hq + hq) * S_splits;
        if (tid < S_splits) sh_m[tid] = part_m[base_idx + tid];
        __syncthreads();

        if (warp == 0) {
            float mx = -1e30f;
            for (int s = lane; s < S_splits; s += 32) mx = fmaxf(mx, sh_m[s]);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) sh_m_comm = mx;
        }
        __syncthreads();
        m_comm = sh_m_comm;

        if (warp == 0) {
            float l_sum = 0.0f;
            for (int s = lane; s < S_splits; s += 32) {
                const float lp = part_l[base_idx + s];
                const float w  = (lp > 0.0f) ? qsa_k4v4_detail::ex2_approx(sh_m[s] - m_comm) : 0.0f;
                sh_w[s] = w;
                l_sum += lp * w;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) l_sum += __shfl_xor_sync(0xffffffffu, l_sum, o);
            if (lane == 0) sh_l_comm = l_sum;
        }
        __syncthreads();
        l_comm = sh_l_comm;

        if (l_comm > 0.0f) {
            for (int s = 0; s < S_splits; ++s) {
                const float w = sh_w[s];
                if (w > 0.0f) {
                    const float2 ov = *reinterpret_cast<const float2*>(part_o + (base_idx + s) * D + tid * 2);
                    acc0 = fmaf(w, ov.x, acc0);
                    acc1 = fmaf(w, ov.y, acc1);
                }
            }
        }
    }

    const float2 qv = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(Q_tree + (static_cast<size_t>(t) * Hq + hq) * D + tid * 2));
    const float scale_log2 = scale * 1.4426950408889634f;
    float m_tot = (l_comm > 0.0f) ? m_comm : -1e30f;
    float l_tot = l_comm;

    for (int j = 0; j < T; ++j) {
        if (((anc_mask >> j) & 1u) == 0u) continue;
        const size_t kv_off = (static_cast<size_t>(j) * Hkv + hkv) * D + tid * 2;
        const float2 kv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(K_tree + kv_off));
        float dot = fmaf(qv.x, kv.x, qv.y * kv.y);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (lane == 0) sh_wred[warp] = dot;
        __syncthreads();
        if (tid == 0) {
            sh_score_j = (sh_wred[0] + sh_wred[1] + sh_wred[2] + sh_wred[3]) * scale_log2;
        }
        __syncthreads();
        const float sc_j = sh_score_j;
        const float2 vv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(V_tree + kv_off));
        const float m_new = fmaxf(m_tot, sc_j);
        const float alpha = (l_tot > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_tot - m_new) : 0.0f;
        const float p_j   = qsa_k4v4_detail::ex2_approx(sc_j - m_new);
        acc0  = fmaf(p_j, vv.x, acc0 * alpha);
        acc1  = fmaf(p_j, vv.y, acc1 * alpha);
        l_tot = fmaf(l_tot, alpha, p_j);
        m_tot = m_new;
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float y0 = acc0 * inv_l;
    float y1 = acc1 * inv_l;
    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + tid * 2;
    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + tid * 2)
            : y_off;
        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + g_off));
        y0 *= (1.0f / (1.0f + __expf(-gf.x)));
        y1 *= (1.0f / (1.0f + __expf(-gf.y)));
    }
    if constexpr (!FUSE_H64_ROT) {
        *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = __floats2bfloat162_rn(y0, y1);
    } else {
        qsa_k4v4_detail::wht64_warp_2_unscaled(y0, y1, lane);
        __half* Yh = reinterpret_cast<__half*>(Y) + y_off;
        *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(y0 * 0.125f, y1 * 0.125f);
    }
}

template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_nvfp4_tail_decode_tree(
    const __nv_bfloat16* Q_tree,
    const __nv_bfloat16* K_tree,
    const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_nvfp4,
    const float* KV_pages_sc,
    const qsa_k4v4::RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* committed_pos_ids,
    const int32_t* d_base_pos,
    const uint32_t* ancestor_mask,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    int S_splits = kNvfp4FlashSplits,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) {
    if (T <= 0 || T > 32 || Hq <= 0 || Hkv <= 0 || S_splits <= 0) return;
    if (S_splits > kMaxDecodeSplits) S_splits = kMaxDecodeSplits;
    const float scale  = 1.0f / std::sqrt(static_cast<float>(D));
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 8) ? 1 : ((gqa + 7) >> 3);
    const int threads  = (n_hq_grp == 1) ? (gqa * 32) : 256;
    qsa_nvfp4_tail_decode_split_kernel<D, TailT><<<dim3(S_splits * n_hq_grp, Hkv, T), threads, 0, stream>>>(
        Q_tree, KV_pages_nvfp4, KV_pages_sc, tail, page_table, committed_pos_ids,
        sparse_blocks, n_sparse_blocks, part_m, part_l, part_o,
        T, Hq, Hkv, scale, S_splits);
    qsa_nvfp4_tail_decode_tree_reduce_kernel<D, FUSE_H64_ROT><<<dim3(Hq, T), 128, 0, stream>>>(
        part_m, part_l, part_o, Q_tree, K_tree, V_tree, ancestor_mask, gate, Y,
        T, Hq, Hkv, 0, scale, gate_row_stride, S_splits, d_base_pos);
}

// ============================================================================
// 4) BF16-TC (mma.sync.m16n8k16) Dense & Sparse Prefill Kernel
//    - Single-pass unified NVFP4 history + Rolling FP16 Tail (ZERO rotation!)
//    - <= 30 KB SMEM, 0 B dynamic SMEM, 0 B spills, 0 B stack!
// ============================================================================
template <int D = 256, int BMQ = 2, int HQT = 8, typename TailT = __half, bool FUSE_H64_ROT = false>
static __global__ void __launch_bounds__(128, 2)
qsa_nvfp4_tail_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t*      __restrict__ KV_pages_nvfp4,
    const float*         __restrict__ KV_pages_sc,
    qsa_k4v4::RollingTailConstView<TailT> tail,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    const int32_t*       __restrict__ sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate, int gate_row_stride,
    __nv_bfloat16*       __restrict__ Y,
    int T, int Hq, int Hkv,
    float scale,
    int idx_group
) {
    static_assert(D == 256, "qsa_nvfp4_tail_prefill_tc_kernel requires D == 256");
    static_assert(BMQ * HQT <= 16, "BMQ * HQT must fit 1 m16n8k16 M-tile (<= 16)");
    constexpr int kRows = BMQ * HQT;
    constexpr int kStr  = 264;
    constexpr float kLog2e = 1.4426950408889634f;
    (void)idx_group;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + HQT - 1) / HQT;
    const int t_tile   = static_cast<int>(blockIdx.x) / n_hq_grp;
    const int hq_grp   = static_cast<int>(blockIdx.x) % n_hq_grp;
    const int hkv      = static_cast<int>(blockIdx.y);
    const int t0       = t_tile * BMQ;
    const int hq_base  = hkv * gqa + hq_grp * HQT;
    if (t0 >= T || hkv >= Hkv) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 sh_Q[16][kStr]; // 8,448 B
    __shared__ __align__(16) __nv_bfloat16 sh_K[16][kStr]; // 8,448 B
    __shared__ __align__(16) __nv_bfloat16 sh_V[16][kStr]; // 8,448 B
    __shared__ __align__(16) float         sh_S[4][16][16]; // 4,096 B
    __shared__ __align__(16) __nv_bfloat16 sh_P[16][16];    //   512 B
    __shared__ float                       sh_m[16];
    __shared__ float                       sh_l[16];
    __shared__ float                       sh_exp_old[16];
    __shared__ int32_t                     sh_kv_pos[16];
    __shared__ int32_t                     sh_q_pos[BMQ];
    __shared__ int32_t                     sh_tail_ids[qsa_k4v4::kMaxTailPages];
    __shared__ int32_t                     sh_buf_blks[4];
    __shared__ int32_t                     sh_buf_slots[4];

    if (tid < BMQ) {
        const int ti = t0 + tid;
        sh_q_pos[tid] = (ti < T) ? __ldg(pos_ids + ti) : -1;
    }
    if (tid < qsa_k4v4::kMaxTailPages) {
        sh_tail_ids[tid] = (tid < tail.tail_pages && tail.tail_page_ids != nullptr)
            ? __ldg(tail.tail_page_ids + tid) : -1;
    }
    __syncthreads();

    int max_q_pos = -1;
    #pragma unroll
    for (int bt = 0; bt < BMQ; ++bt) {
        if (sh_q_pos[bt] > max_q_pos) max_q_pos = sh_q_pos[bt];
    }
    if (max_q_pos < 0) return;

    auto is_tail_blk = [&](int blk_id) -> int {
        if (tail.tail_pages <= 0) return -1;
        const int lp    = (blk_id << 2) >> 9;
        const int rslot = qsa_k4v4::detail::ring_slot_of(lp, tail.tail_pages);
        return (sh_tail_ids[rslot] == lp) ? rslot : -1;
    };

    // Load original Q directly into sh_Q (no rotation!)
    for (int r = warp; r < 16; r += 4) {
        const int bt = r / HQT;
        const int hl = r % HQT;
        const int ti = t0 + bt;
        const int hq = hq_base + hl;
        if (r < kRows && ti < T && hq < (hkv + 1) * gqa && hq < Hq) {
            *reinterpret_cast<uint4*>(&sh_Q[r][lane * 8]) =
                *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(ti) * Hq + hq) * D + lane * 8);
        } else {
            *reinterpret_cast<uint4*>(&sh_Q[r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 16) {
        sh_m[tid]       = -1e30f;
        sh_l[tid]       = 0.0f;
        sh_exp_old[tid] = 1.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
    }

    const int max_total_blks = (max_q_pos + 4) >> 2;
    const bool use_sparse    = (sparse_blocks != nullptr && n_sparse_blocks > 0 && max_total_blks > n_sparse_blocks);
    const int32_t* sb_row    = use_sparse ? (sparse_blocks + static_cast<size_t>(t0) * n_sparse_blocks) : nullptr;
    const int n_work         = use_sparse ? n_sparse_blocks : max_total_blks;

    const float sc_log2 = scale * kLog2e;
    const int row0_mma  = lane >> 2;
    const int col0_mma  = (lane & 3) * 2;

    auto run_tc_tile = [&](int n_kv_valid) {
        if (n_kv_valid <= 0) return;

        float s0[4] = {0, 0, 0, 0};
        float s1[4] = {0, 0, 0, 0};
        const int k_base = warp * 64;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            uint32_t a[4];
            qsa_k4v4_detail::ldmatrix_x4(a, &sh_Q[lane & 15][k_base + ks + ((lane >> 4) * 8)]);
            uint32_t b0[2], b1[2];
            qsa_k4v4_detail::ldmatrix_x2(b0, &sh_K[0 + (lane & 7)][k_base + ks + (((lane >> 3) & 1) * 8)]);
            qsa_k4v4_detail::ldmatrix_x2(b1, &sh_K[8 + (lane & 7)][k_base + ks + (((lane >> 3) & 1) * 8)]);
            qsa_k4v4_detail::mma_bf16_m16n8k16(s0, a, b0);
            qsa_k4v4_detail::mma_bf16_m16n8k16(s1, a, b1);
        }

        sh_S[warp][row0_mma + 0][col0_mma + 0]     = s0[0];
        sh_S[warp][row0_mma + 0][col0_mma + 1]     = s0[1];
        sh_S[warp][row0_mma + 8][col0_mma + 0]     = s0[2];
        sh_S[warp][row0_mma + 8][col0_mma + 1]     = s0[3];
        sh_S[warp][row0_mma + 0][8 + col0_mma + 0] = s1[0];
        sh_S[warp][row0_mma + 0][8 + col0_mma + 1] = s1[1];
        sh_S[warp][row0_mma + 8][8 + col0_mma + 0] = s1[2];
        sh_S[warp][row0_mma + 8][8 + col0_mma + 1] = s1[3];
        __syncthreads();

        const int r_s    = tid >> 3;
        const int c_sub  = (tid & 7) * 2;
        const int bt_r   = (r_s < kRows) ? (r_s / HQT) : 0;
        const int qpos_r = (r_s < kRows) ? sh_q_pos[bt_r] : -1;

        const int kp0 = sh_kv_pos[c_sub + 0];
        const int kp1 = sh_kv_pos[c_sub + 1];
        const bool ok0 = (r_s < kRows) && (qpos_r >= 0) && (c_sub + 0 < n_kv_valid) && (kp0 >= 0) && (kp0 <= qpos_r);
        const bool ok1 = (r_s < kRows) && (qpos_r >= 0) && (c_sub + 1 < n_kv_valid) && (kp1 >= 0) && (kp1 <= qpos_r);

        float v0 = ok0 ? ((sh_S[0][r_s][c_sub + 0] + sh_S[1][r_s][c_sub + 0] + sh_S[2][r_s][c_sub + 0] + sh_S[3][r_s][c_sub + 0]) * sc_log2) : -1e30f;
        float v1 = ok1 ? ((sh_S[0][r_s][c_sub + 1] + sh_S[1][r_s][c_sub + 1] + sh_S[2][r_s][c_sub + 1] + sh_S[3][r_s][c_sub + 1]) * sc_log2) : -1e30f;

        float rm = fmaxf(v0, v1);
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 4));
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));

        const float m_old = sh_m[r_s];
        const float l_old = sh_l[r_s];
        const float m_new = fmaxf(m_old, rm);
        const float exp_o = (l_old > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_old - m_new) : 0.0f;

        const float p0 = ok0 ? qsa_k4v4_detail::ex2_approx(v0 - m_new) : 0.0f;
        const float p1 = ok1 ? qsa_k4v4_detail::ex2_approx(v1 - m_new) : 0.0f;
        *reinterpret_cast<__nv_bfloat162*>(&sh_P[r_s][c_sub]) = __floats2bfloat162_rn(p0, p1);

        float pl = p0 + p1;
        pl += __shfl_xor_sync(0xffffffffu, pl, 4);
        pl += __shfl_xor_sync(0xffffffffu, pl, 2);
        pl += __shfl_xor_sync(0xffffffffu, pl, 1);

        if ((tid & 7) == 0) {
            sh_m[r_s]       = m_new;
            sh_l[r_s]       = l_old * exp_o + pl;
            sh_exp_old[r_s] = exp_o;
        }
        __syncthreads();

        const float eo0 = sh_exp_old[row0_mma + 0];
        const float eo8 = sh_exp_old[row0_mma + 8];
        uint32_t ap[4];
        qsa_k4v4_detail::ldmatrix_x4(ap, &sh_P[lane & 15][(lane >> 4) * 8]);
        const int d_base = warp * 64;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            o_acc[n][0] *= eo0; o_acc[n][1] *= eo0;
            o_acc[n][2] *= eo8; o_acc[n][3] *= eo8;
            uint32_t bv[2];
            qsa_k4v4_detail::ldmatrix_x2_trans(bv, &sh_V[lane & 15][d_base + n * 8]);
            qsa_k4v4_detail::mma_bf16_m16n8k16(o_acc[n], ap, bv);
        }
        __syncthreads();
    };

    // Single unified pass: each buffered block is either NVFP4 history (`slot < 0`) or Rolling FP16 Tail (`slot >= 0`)
    int n_buf = 0;

    auto flush_buf = [&]() {
        if (n_buf <= 0) return;
        __syncthreads();
        const int n_kv = n_buf * 4;
        if (warp < n_buf) {
            const int blk_id      = sh_buf_blks[warp];
            const int rslot       = sh_buf_slots[warp];
            const int kv_base_pos = blk_id << 2;
            const int blk_in_page = blk_id & 127;
            if (lane < 4) sh_kv_pos[warp * 4 + lane] = kv_base_pos + lane;

            if (rslot >= 0) {
                const int slot0 = blk_in_page << 2;
                const size_t base_off =
                    (((static_cast<size_t>(rslot) * Hkv + hkv) * kPageTokens) + slot0) * D + lane * 8;
                #pragma unroll
                for (int tk = 0; tk < 4; ++tk) {
                    qsa_k4v4::detail::copy_vec8(&sh_K[warp * 4 + tk][lane * 8], tail.K_tail + base_off + tk * D);
                    qsa_k4v4::detail::copy_vec8(&sh_V[warp * 4 + tk][lane * 8], tail.V_tail + base_off + tk * D);
                }
            } else {
                const int lp        = kv_base_pos >> 9;
                const int phys_page = __ldg(page_table + lp);
                const size_t blk_idx = (static_cast<size_t>(phys_page) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
                const uint32_t* blk_u32 = KV_pages_nvfp4 + blk_idx * kNvfp4BlockU32;
                const float*    blk_sc  = KV_pages_sc    + blk_idx * 8;
                const float sc_my = (lane < 8) ? __ldg(blk_sc + lane) : 0.0f;

                #pragma unroll
                for (int tk = 0; tk < 4; ++tk) {
                    const float ks2 = __shfl_sync(0xffffffffu, sc_my, tk);
                    const float vs2 = __shfl_sync(0xffffffffu, sc_my, 4 + tk);
                    const float ksc = ks2 * detail::load_lane_s1_f32(blk_u32 + kNvfp4KS1OffU32 + tk * 4, lane);
                    const float vsc = vs2 * detail::load_lane_s1_f32(blk_u32 + kNvfp4VS1OffU32 + tk * 4, lane);
                    const uint32_t kw = __ldg(blk_u32 + kNvfp4KOffU32 + tk * 32 + lane);
                    const uint32_t vw = __ldg(blk_u32 + kNvfp4VOffU32 + tk * 32 + lane);
                    float kv8[8], vv8[8];
                    detail::unpack8_e2m1_u32_f32(kw, kv8);
                    detail::unpack8_e2m1_u32_f32(vw, vv8);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        kv8[i] *= ksc;
                        vv8[i] *= vsc;
                    }
                    const int row_kv = warp * 4 + tk;
                    qsa_k4v4::detail::store_vec8_f32(&sh_K[row_kv][lane * 8], kv8);
                    qsa_k4v4::detail::store_vec8_f32(&sh_V[row_kv][lane * 8], vv8);
                }
            }
        } else {
            if (lane < 4) sh_kv_pos[warp * 4 + lane] = -1;
            #pragma unroll
            for (int tk = 0; tk < 4; ++tk) {
                *reinterpret_cast<uint4*>(&sh_K[warp * 4 + tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_V[warp * 4 + tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        run_tc_tile(n_kv);
        n_buf = 0;
    };

    for (int bi = 0; bi < n_work; ++bi) {
        const int blk_id = use_sparse ? __ldg(sb_row + bi) : bi;
        if (blk_id < 0 || blk_id >= max_total_blks) continue;
        const int rslot = is_tail_blk(blk_id);
        if (tid == 0) {
            sh_buf_blks[n_buf]  = blk_id;
            sh_buf_slots[n_buf] = rslot;
        }
        ++n_buf;
        if (n_buf == 4) flush_buf();
    }
    flush_buf();

    // Final Epilogue: scatter o_acc via sh_S (reused as [4][256] FP32), normalize, gate, optional H64, store Y
    float* sh_O4 = &sh_S[0][0][0];
    const int d_base = warp * 64;
    for (int rbase = 0; rbase < kRows; rbase += 4) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int rA = row0_mma + 0;
            const int rB = row0_mma + 8;
            if (rA >= rbase && rA < rbase + 4) {
                sh_O4[(rA - rbase) * 256 + d_base + n * 8 + col0_mma + 0] = o_acc[n][0];
                sh_O4[(rA - rbase) * 256 + d_base + n * 8 + col0_mma + 1] = o_acc[n][1];
            }
            if (rB >= rbase && rB < rbase + 4) {
                sh_O4[(rB - rbase) * 256 + d_base + n * 8 + col0_mma + 0] = o_acc[n][2];
                sh_O4[(rB - rbase) * 256 + d_base + n * 8 + col0_mma + 1] = o_acc[n][3];
            }
        }
        __syncthreads();
        const int r = rbase + warp;
        if (r < kRows) {
            const int bt = r / HQT;
            const int hl = r % HQT;
            const int ti = t0 + bt;
            const int hq = hq_base + hl;
            if (ti < T && hq < (hkv + 1) * gqa && hq < Hq) {
                const float inv_l = (sh_l[r] > 0.0f) ? (1.0f / sh_l[r]) : 0.0f;
                const float* rowp = sh_O4 + warp * 256 + lane * 8;
                const float4 v0 = *reinterpret_cast<const float4*>(rowp + 0);
                const float4 v1 = *reinterpret_cast<const float4*>(rowp + 4);
                float o8[8] = {
                    v0.x * inv_l, v0.y * inv_l, v0.z * inv_l, v0.w * inv_l,
                    v1.x * inv_l, v1.y * inv_l, v1.z * inv_l, v1.w * inv_l
                };
                const size_t y_off = (static_cast<size_t>(ti) * Hq + hq) * D + lane * 8;
                if (gate != nullptr) {
                    const size_t g_off = (gate_row_stride > 0)
                        ? (static_cast<size_t>(ti) * gate_row_stride + static_cast<size_t>(hq) * D + lane * 8)
                        : y_off;
                    float gv[8];
                    qsa_k4v4::detail::load_vec8_f32(gate + g_off, gv);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o8[i] *= (1.0f / (1.0f + __expf(-gv[i])));
                }
                if constexpr (!FUSE_H64_ROT) {
                    qsa_k4v4::detail::store_vec8_f32(Y + y_off, o8);
                } else {
                    qsa_k4v4_detail::wht64_warp_8(o8, lane);
                    __half* Yh = reinterpret_cast<__half*>(Y) + y_off;
                    qsa_k4v4::detail::store_vec8_f32(Yh, o8);
                }
            }
        }
        __syncthreads();
    }
}

template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_nvfp4_tail_prefill_tc(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_nvfp4,
    const float* KV_pages_sc,
    const qsa_k4v4::RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const __nv_bfloat16* gate, int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    cudaStream_t stream = nullptr,
    float scale_override = 0.0f
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || Hq < Hkv || (Hq % Hkv) != 0) return;
    const float scale = (scale_override > 0.0f) ? scale_override : (1.0f / std::sqrt(static_cast<float>(D)));
    const int gqa = Hq / Hkv;
    if (gqa == 12) {
        constexpr int kBMQ = 1, kHQT = 12;
        qsa_nvfp4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(T, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_nvfp4, KV_pages_sc, tail, page_table, pos_ids, nullptr, 0,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
    } else if (gqa >= 8) {
        constexpr int kBMQ = 2, kHQT = 8;
        const int n_t  = (T + kBMQ - 1) / kBMQ;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        qsa_nvfp4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(n_t * n_hg, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_nvfp4, KV_pages_sc, tail, page_table, pos_ids, nullptr, 0,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
    } else {
        constexpr int kBMQ = 4, kHQT = 4;
        const int n_t  = (T + kBMQ - 1) / kBMQ;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        qsa_nvfp4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(n_t * n_hg, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_nvfp4, KV_pages_sc, tail, page_table, pos_ids, nullptr, 0,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
    }
}

template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_nvfp4_tail_sparse_prefill_tc(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_nvfp4,
    const float* KV_pages_sc,
    const qsa_k4v4::RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate, int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    cudaStream_t stream = nullptr,
    int idx_group = 1,
    float scale_override = 0.0f
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || Hq < Hkv || (Hq % Hkv) != 0) return;
    if (sparse_blocks == nullptr || n_sparse_blocks <= 0) {
        launch_qsa_nvfp4_tail_prefill_tc<D, TailT, FUSE_H64_ROT>(
            Q, KV_pages_nvfp4, KV_pages_sc, tail, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, stream, scale_override);
        return;
    }
    const float scale = (scale_override > 0.0f) ? scale_override : (1.0f / std::sqrt(static_cast<float>(D)));
    const int gqa = Hq / Hkv;
    if (gqa == 12) {
        constexpr int kBMQ = 1, kHQT = 12;
        qsa_nvfp4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(T, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_nvfp4, KV_pages_sc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, idx_group);
    } else if (gqa >= 8 && idx_group >= 2) {
        constexpr int kBMQ = 2, kHQT = 8;
        const int n_t  = (T + kBMQ - 1) / kBMQ;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        qsa_nvfp4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(n_t * n_hg, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_nvfp4, KV_pages_sc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, idx_group);
    } else if (gqa >= 8) {
        constexpr int kBMQ = 1, kHQT = 8;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        qsa_nvfp4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(T * n_hg, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_nvfp4, KV_pages_sc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
    } else {
        constexpr int kBMQ = 1, kHQT = 4;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        qsa_nvfp4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(T * n_hg, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_nvfp4, KV_pages_sc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
    }
}

} // namespace optc::kernels::qsa_nvfp4
