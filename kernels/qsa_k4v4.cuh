#pragma once
// Standalone H256-Rotated Symmetric INT4 (K4V4) QSA KV Cache CUDA Kernels (`qsa_k4v4.cuh`)
// Target: RTX 5090 (sm_120a Blackwell), CUDA 13.2
//
// Enables 100% GPU-resident 1M (1,048,576) context in ~5.16 GiB KV VRAM (5.00 GiB K4V4 + 0.16 GiB FP32 scales)
// with full CUDA Graph capture compatibility (`10x Graph diff_bits == 0`) as a drop-in sibling of K8V8!
//
// Contiguous 1 KB per-4-token-block Persistent H256-Rotated K4V4 PagedKV Layout (exact 2x compression vs K8V8):
//   KV_pages_k4v4 : [max_pages, Hkv, 128_blks, 256] uint32_t  (1024 B / 4-tok block = 256 B / tok / hkv)
//     - u32 [  0..127] : K_u4[4_toks][32_u32]   (4 tokens x 128 B = 512 B)
//     - u32 [128..255] : V_u4[4_toks][32_u32]   (4 tokens x 128 B = 512 B)
//   KV_pages_sc   : [max_pages, Hkv, 128_blks, 8] float       (32 B / 4-tok block = 8 B / tok / hkv, identical to K8V8!)
//     - f32 [0..3] : K_sc[0..3]
//     - f32 [4..7] : V_sc[0..3]
//
// Offset-8 Interleaved Nibble Layout per uint32_t (8 consecutive dims d0..d7, u_i = q_i + 8 in [1..15]):
//   bits  0.. 3: u0   bits  4.. 7: u2   bits  8..11: u4   bits 12..15: u6
//   bits 16..19: u1   bits 20..23: u3   bits 24..27: u5   bits 28..31: u7
// Why this exact nibble permutation?
//   1. Fast __dp4a (decode) & INT8 m16n8k32 MMA (sparse prefill) Q@K^T:
//        k_a = word & 0x0F0F0F0Fu         -> 4 positive int8 bytes [u0, u4, u1, u5]
//        k_b = (word >> 4) & 0x0F0F0F0Fu  -> 4 positive int8 bytes [u2, u6, u3, u7]
//        dot(q, k) = dot(q_a, k_a) + dot(q_b, k_b) - 8 * sum(q)  (exact, 0 per-elem -8 sub!)
//   2. Fast LOP3 + __hsub2 BF16x2 MMA unpack (dense prefill):
//        pair (d_{2k}, d_{2k+1}) = __hsub2(((word >> (4*k)) & 0x000F000Fu) | 0x43004300u, 0x43084308u)
//        Exact BF16 [-7, +7] because 0x4300|u == bf16(128 + u) and 0x4308 == bf16(136)!
//   3. Zero-SMEM 128B-coalesced scatter for BOTH K and V across T=1..16384!
//
// Kernels & Launchers (ALL 0B stack, 0B spill stores, 0B spill loads!):
//   1. `launch_qsa_fused_norm_rope_scatter_k4v4<256, 64>`        — RMSNorm + IMRoPE(64) + H256(K,V) + K4V4 scatter
//   2. `launch_qsa_flash_dense_k4v4<256, FUSE_H64_ROT>`          — Multi-query BM BF16-TC causal dense prefill (<=2K)
//   3. `launch_qsa_flash_sparse_k4v4_prefill<256, FUSE_H64_ROT>` — Overlapped cp.async INT8-TC G=1/2/4 sparse prefill (1M)
//   4. `launch_qsa_flash_decode_k4v4<256, FUSE_H64_ROT>`         — Wave R2 S=42 Split-K FlashDecode + 4-warp Reduce-Gate
//   5. `qsa_quantize_bf16_pages_to_k4v4_kernel<256>`             — BF16 PagedKV -> H256 K4V4 page converter

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdlib>

namespace optc::kernels {

#ifndef OPTC_QSA_K4V4_SPLITS_DEFINED
#define OPTC_QSA_K4V4_SPLITS_DEFINED
static constexpr int kQsaK4V4FlashSplits = 42;
#endif

namespace qsa_k4v4_detail {

// ============================================================================
// Orthogonal Walsh-Hadamard Transform Helpers (Sylvester order: H256 = H4 (x) H64)
//   - H256^T = H256, H256 * H256 = I
//   - (I_4 (x) H64) * H256 = (H4 (x) I_64)  (exact algebraic identity!)
// ============================================================================

// In-warp normalized H256 across 32 lanes x 8 consecutive dims/lane (ZERO SMEM!)
__device__ __forceinline__ void wht256_warp_8(float (&v)[8], int lane, float extra_scale = 1.0f) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i],     b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    const float sc = 0.0625f * extra_scale; // 1/16
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
}

// In-warp normalized H64 across 4 independent 8-lane quarters (8 dims/lane, ZERO SMEM!)
__device__ __forceinline__ void wht64_warp_8(float (&v)[8], int lane, float extra_scale = 1.0f) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i],     b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    #pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    const float sc = 0.125f * extra_scale; // 1/8
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
}

// In-warp normalized (H4 (x) I_64) across 4 quarters of D=256 (8 dims/lane, only 2 shuffle stages!)
// Algebraically identical to H64(H256(x)) — saves 6 stages (3 reg + 3 shfl)!
__device__ __forceinline__ void wht4_x_i64_warp_8(float (&v)[8], int lane, float extra_scale = 1.0f) {
    #pragma unroll
    for (int mask = 8; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    const float sc = 0.5f * extra_scale; // 1/2
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
}

// In-warp unscaled WHT-64 on 2 consecutive dims/lane (32 lanes = 64 dims)
__device__ __forceinline__ void wht64_warp_2_unscaled(float& o0, float& o1, int lane) {
    float a = o0 + o1;
    float b = o0 - o1;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, a, mask);
        const float ob = __shfl_xor_sync(0xffffffffu, b, mask);
        const bool hi = (lane & mask) != 0;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }
    o0 = a;
    o1 = b;
}

// ============================================================================
// MSE-Optimal Gaussian-Clipped Scale + Offset-8 Interleaved INT4 Pack/Unpack
//   - After H256, activations are near-Gaussian; clipping at 2.60 * RMS (when
//     amax <= 4.0 * RMS, preserving any extreme DC spike) gains +1.2 dB SQNR
//     while staying 100% symmetric [-7, +7] (u4 = q + 8 in [1..15])!
// ============================================================================
__device__ __forceinline__ float compute_k4v4_scale_warp_8(const float (&v)[8]) {
    float amax = 0.0f;
    float sum2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(v[i]));
        sum2 = fmaf(v[i], v[i], sum2);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, o);
    }
    const float rms = sqrtf(sum2 * (1.0f / 256.0f));
    const float eff_max = (amax <= 4.0f * rms) ? fminf(amax, 2.55f * rms) : amax;
    return fmaxf(eff_max * (1.0f / 7.0f), 1e-12f);
}

__device__ __forceinline__ uint32_t pack8_s4_interleaved(const float (&v)[8], float inv_sc) {
    const uint32_t u0 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[0] * inv_sc))) + 8);
    const uint32_t u1 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[1] * inv_sc))) + 8);
    const uint32_t u2 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[2] * inv_sc))) + 8);
    const uint32_t u3 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[3] * inv_sc))) + 8);
    const uint32_t u4 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[4] * inv_sc))) + 8);
    const uint32_t u5 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[5] * inv_sc))) + 8);
    const uint32_t u6 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[6] * inv_sc))) + 8);
    const uint32_t u7 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[7] * inv_sc))) + 8);
    return (u0)       | (u2 << 4)  | (u4 << 8)  | (u6 << 12)
         | (u1 << 16) | (u3 << 20) | (u5 << 24) | (u7 << 28);
}

// Exact bit-level unpack of pair (d_{2k}, d_{2k+1}) from `word` into __nv_bfloat162 (raw uint32_t).
// 0x4300 | u == bf16(128.0f + u) exactly for u in [0..15]; subtract bf16(136.0f) (0x4308) -> exact (u - 8)!
__device__ __forceinline__ uint32_t unpack_s4_pair_to_bf16x2(uint32_t word, int shift4) {
    const uint32_t raw = ((word >> shift4) & 0x000F000Fu) | 0x43004300u;
    const uint32_t sub = 0x43084308u; // bf16x2(136.0f, 136.0f)
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&sub);
    const __nv_bfloat162 c = __hsub2(a, b);
    return *reinterpret_cast<const uint32_t*>(&c);
}

__device__ __forceinline__ uint4 unpack_s4x8_to_bf16x8(uint32_t word) {
    uint4 out;
    out.x = unpack_s4_pair_to_bf16x2(word, 0);
    out.y = unpack_s4_pair_to_bf16x2(word, 4);
    out.z = unpack_s4_pair_to_bf16x2(word, 8);
    out.w = unpack_s4_pair_to_bf16x2(word, 12);
    return out;
}

// Pack 1 unsigned nibble (in [0..15]) from 4 consecutive KV tokens into 4 positive s8 bytes for m16n8k32.s8.u8!
__device__ __forceinline__ uint32_t pack4_nibble_s8(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int g_shift
) {
    return ((w0 >> g_shift) & 0xFu)
         | (((w1 >> g_shift) & 0xFu) << 8)
         | (((w2 >> g_shift) & 0xFu) << 16)
         | (((w3 >> g_shift) & 0xFu) << 24);
}

// Fast 5-op Blackwell PRMT (__byte_perm) nibble pack (3x fewer ALU ops vs shift+mask+or!)
//   sel01  = byte_idx | ((byte_idx + 4u) << 4)  where byte_idx = ((g_p & 1) << 1) | (g_p >> 2)
//   nib_hi = (g_p & 2) << 1  (0 or 4)
__device__ __forceinline__ uint32_t pack4_nibble_s8_prmt(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t sel01, uint32_t nib_hi
) {
    const uint32_t p01   = __byte_perm(w0, w1, sel01);
    const uint32_t p23   = __byte_perm(w2, w3, sel01);
    const uint32_t p0123 = __byte_perm(p01, p23, 0x5410u);
    return (p0123 >> nib_hi) & 0x0F0F0F0Fu;
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t (&r)[2], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void ldg256_u64x4(const uint32_t* ptr, uint64_t (&out)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(out[0]), "=l"(out[1]), "=l"(out[2]), "=l"(out[3]) : "l"(ptr));
#else
    const ulonglong2 v0 = __ldg(reinterpret_cast<const ulonglong2*>(ptr));
    const ulonglong2 v1 = __ldg(reinterpret_cast<const ulonglong2*>(ptr + 4));
    out[0] = v0.x; out[1] = v0.y; out[2] = v1.x; out[3] = v1.y;
#endif
}

__device__ __forceinline__ void u64_to_u32x2(uint64_t v, uint32_t& lo, uint32_t& hi) {
    asm("mov.b64 {%0, %1}, %2;\n" : "=r"(lo), "=r"(hi) : "l"(v));
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_u16(float x0, float x1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(x0), "f"(x1));
    return out;
#else
    return __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
#endif
}

__device__ __forceinline__ uint32_t mxf4_quant_e2m1_nib_sw(float v) {
    const uint32_t sign = signbit(v) ? 8u : 0u;
    const float av = fabsf(v);
    uint32_t mag;
    if (av <= 0.25f)      mag = 0u;
    else if (av < 0.75f)  mag = 1u;
    else if (av <= 1.25f) mag = 2u;
    else if (av < 1.75f)  mag = 3u;
    else if (av <= 2.50f) mag = 4u;
    else if (av < 3.50f)  mag = 5u;
    else if (av <= 5.00f) mag = 6u;
    else                  mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ uint32_t mxf4_quant_e2m1x2_nodeq(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    unsigned short packed_u16;
    asm("{ .reg .b8 __k4_e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __k4_e2m1_b, %2, %1;\n"
        "  mov.b16 %0, {__k4_e2m1_b, 0};                   }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    return mxf4_quant_e2m1_nib_sw(v0) | (mxf4_quant_e2m1_nib_sw(v1) << 4);
#endif
}

__device__ __forceinline__ void emit_mxf4_g16_warp_8(
    const float (&o8)[8],
    int lane,
    size_t row_gid_base,
    uint32_t* __restrict__ X_mxf4_q4,
    uint8_t*  __restrict__ X_mxf4_s1
) {
    float ax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ax = fmaxf(ax, fabsf(o8[i]));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8(sc_raw);
    const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

    const uint32_t b0 = mxf4_quant_e2m1x2_nodeq(o8[0] * inv_sc, o8[1] * inv_sc);
    const uint32_t b1 = mxf4_quant_e2m1x2_nodeq(o8[2] * inv_sc, o8[3] * inv_sc);
    const uint32_t b2 = mxf4_quant_e2m1x2_nodeq(o8[4] * inv_sc, o8[5] * inv_sc);
    const uint32_t b3 = mxf4_quant_e2m1x2_nodeq(o8[6] * inv_sc, o8[7] * inv_sc);
    const uint32_t w_lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const uint32_t w_hi = __shfl_xor_sync(0xffffffffu, w_lo, 1);
    if ((lane & 1) == 0) {
        const size_t gid = row_gid_base + static_cast<size_t>(lane >> 1);
        *reinterpret_cast<uint2*>(X_mxf4_q4 + gid * 2) = make_uint2(w_lo, w_hi);
        X_mxf4_s1[gid] = (ax > 0.0f) ? fp8.__x : static_cast<uint8_t>(0);
    }
}

// Low-register SMEM-based K4V4 epilogue for a single 256-dim row (2 floats/lane, ZERO register bloat!):
// Used by dense BM kernel so `o_acc[32][4]` fits in <= 220 regs with 0B stack / 0B spills!
template <int D = 256, bool FUSE_H64_ROT = false>
__device__ __forceinline__ void k4v4_epilogue_row_smem_lowreg(
    float* sh_row, // [256] FP32 in SMEM (mutated in-place by H256!)
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int t_idx, int hq, int Hq, int lane
) {
    const size_t y_base = (static_cast<size_t>(t_idx) * Hq + hq) * D;
    const size_t g_base = (gate_row_stride > 0)
        ? (static_cast<size_t>(t_idx) * gate_row_stride + static_cast<size_t>(hq) * D)
        : y_base;
    const int j = lane * 2;

    if constexpr (FUSE_H64_ROT) {
        if (gate == nullptr) {
            // Exact identity: H64(H256(O_rot)) == (H4 x I_64)(O_rot) -> ZERO warp shuffles!
            const float2 q0 = *reinterpret_cast<const float2*>(sh_row +   0 + j);
            const float2 q1 = *reinterpret_cast<const float2*>(sh_row +  64 + j);
            const float2 q2 = *reinterpret_cast<const float2*>(sh_row + 128 + j);
            const float2 q3 = *reinterpret_cast<const float2*>(sh_row + 192 + j);
            const float a0 = q0.x + q1.x, a1 = q0.x - q1.x, a2 = q2.x + q3.x, a3 = q2.x - q3.x;
            const float b0 = q0.y + q1.y, b1 = q0.y - q1.y, b2 = q2.y + q3.y, b3 = q2.y - q3.y;
            __half* Yh = reinterpret_cast<__half*>(Y) + y_base;
            *reinterpret_cast<__half2*>(Yh +   0 + j) = __floats2half2_rn((a0 + a2) * 0.5f, (b0 + b2) * 0.5f);
            *reinterpret_cast<__half2*>(Yh +  64 + j) = __floats2half2_rn((a1 + a3) * 0.5f, (b1 + b3) * 0.5f);
            *reinterpret_cast<__half2*>(Yh + 128 + j) = __floats2half2_rn((a0 - a2) * 0.5f, (b0 - b2) * 0.5f);
            *reinterpret_cast<__half2*>(Yh + 192 + j) = __floats2half2_rn((a1 - a3) * 0.5f, (b1 - b3) * 0.5f);
            return;
        }
    }

    // Step 1: Intra-quarter WHT-64 on all 4 quarters in-place in sh_row (scale 1/16 folded in!)
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        float2 p = *reinterpret_cast<const float2*>(sh_row + ch * 64 + j);
        wht64_warp_2_unscaled(p.x, p.y, lane);
        *reinterpret_cast<float2*>(sh_row + ch * 64 + j) = make_float2(p.x * 0.0625f, p.y * 0.0625f);
    }
    __syncwarp();

    // Step 2: Cross-quarter WHT-4 (= exact H256!) + optional sigmoid(gate) + optional WHT-64!
    const float2 q0 = *reinterpret_cast<const float2*>(sh_row +   0 + j);
    const float2 q1 = *reinterpret_cast<const float2*>(sh_row +  64 + j);
    const float2 q2 = *reinterpret_cast<const float2*>(sh_row + 128 + j);
    const float2 q3 = *reinterpret_cast<const float2*>(sh_row + 192 + j);
    const float a0 = q0.x + q1.x, a1 = q0.x - q1.x, a2 = q2.x + q3.x, a3 = q2.x - q3.x;
    const float b0 = q0.y + q1.y, b1 = q0.y - q1.y, b2 = q2.y + q3.y, b3 = q2.y - q3.y;
    const float ox[4] = {a0 + a2, a1 + a3, a0 - a2, a1 - a3};
    const float oy[4] = {b0 + b2, b1 + b3, b0 - b2, b1 - b3};

    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const int off = ch * 64 + j;
        float vx = ox[ch], vy = oy[ch];
        if (gate != nullptr) {
            const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_base + off);
            const float2 gf = __bfloat1622float2(gv);
            vx *= (1.0f / (1.0f + __expf(-gf.x)));
            vy *= (1.0f / (1.0f + __expf(-gf.y)));
        }
        if constexpr (!FUSE_H64_ROT) {
            *reinterpret_cast<__nv_bfloat162*>(Y + y_base + off) = __floats2bfloat162_rn(vx, vy);
        } else {
            wht64_warp_2_unscaled(vx, vy, lane);
            __half* Yh = reinterpret_cast<__half*>(Y) + y_base + off;
            *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(vx * 0.125f, vy * 0.125f);
        }
    }
}

// Warp-level K4V4 epilogue on 8 consecutive dims/lane (`o8[0..7]` in H256-rotated space)
template <int D = 256, bool FUSE_H64_ROT = false>
__device__ __forceinline__ void k4v4_epilogue_warp_8(
    float (&o8)[8],
    float inv_l,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int t_idx, int hq, int Hq, int lane
) {
    const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + lane * 8;
    if constexpr (FUSE_H64_ROT) {
        if (gate == nullptr) {
            wht4_x_i64_warp_8(o8, lane, inv_l);
        } else {
            wht256_warp_8(o8, lane, inv_l);
            const size_t g_off = (gate_row_stride > 0)
                ? (static_cast<size_t>(t_idx) * gate_row_stride + static_cast<size_t>(hq) * D + lane * 8)
                : y_off;
            const uint4 graw = __ldg(reinterpret_cast<const uint4*>(gate + g_off));
            const auto* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 gf = __bfloat1622float2(gv[p]);
                o8[p * 2 + 0] *= (1.0f / (1.0f + __expf(-gf.x)));
                o8[p * 2 + 1] *= (1.0f / (1.0f + __expf(-gf.y)));
            }
            wht64_warp_8(o8, lane, 1.0f);
        }
        uint4 out_u4;
        auto* oh = reinterpret_cast<__half2*>(&out_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            oh[p] = __floats2half2_rn(o8[p * 2 + 0], o8[p * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(Y) + y_off) = out_u4;
    } else {
        wht256_warp_8(o8, lane, inv_l);
        if (gate != nullptr) {
            const size_t g_off = (gate_row_stride > 0)
                ? (static_cast<size_t>(t_idx) * gate_row_stride + static_cast<size_t>(hq) * D + lane * 8)
                : y_off;
            const uint4 graw = __ldg(reinterpret_cast<const uint4*>(gate + g_off));
            const auto* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 gf = __bfloat1622float2(gv[p]);
                o8[p * 2 + 0] *= (1.0f / (1.0f + __expf(-gf.x)));
                o8[p * 2 + 1] *= (1.0f / (1.0f + __expf(-gf.y)));
            }
        }
        uint4 out_u4;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            ob[p] = __floats2bfloat162_rn(o8[p * 2 + 0], o8[p * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(Y + y_off) = out_u4;
    }
}

} // namespace qsa_k4v4_detail

// ============================================================================
// 1) Fused Q/K RMSNorm + Partial IMRoPE(64) + H256-Rotated K4V4 PagedKV Scatter
//    - 128 threads/CTA = 4 warps = 4 consecutive tokens of head `h` (ZERO SMEM, ZERO __syncthreads()!)
//    - 100% coalesced 128B stores for K_u4 and V_u4 at ANY T (T=1 decode through T=16384 prefill!)
//    - Drop-in sibling of `launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>`
// ============================================================================
template <int D = 256, int N_ROT = 64>
__global__ void __launch_bounds__(128, 6) qsa_fused_norm_rope_scatter_k4v4_kernel(
    const __nv_bfloat16* __restrict__ QG_in,        // [T, 2*Hq*D] (Q in [0..C_q), Gate in [C_q..2*C_q))
    const __nv_bfloat16* __restrict__ KV_in,        // [T, 2*Hkv*D] (K in [0..C_kv), V in [C_kv..2*C_kv))
    __nv_bfloat16* __restrict__ Q_out,              // [T, Hq, D] BF16 (normed + RoPE'd)
    const float* __restrict__ q_gamma,              // [D]
    const float* __restrict__ k_gamma,              // [D]
    __nv_bfloat16* __restrict__ K_pages_bf16,       // optional [P, Hkv, 512, D] BF16 (nullptr in k4v4-only!)
    __nv_bfloat16* __restrict__ V_pages_bf16,       // optional [P, Hkv, 512, D] BF16 (nullptr in k4v4-only!)
    uint8_t* __restrict__ KV_pages_k4v4,            // [P, Hkv, 128, 1024] uint8_t (256 u32/block)
    float* __restrict__ KV_pages_sc,                // [P, Hkv, 128, 8] FP32 (K_sc[0..3], V_sc[0..3])
    const int32_t* __restrict__ page_table,         // [max_pages]
    const int32_t* __restrict__ pos_ids,            // [T]
    int T, int Hq, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    const int32_t* __restrict__ pos_to_phys_blk = nullptr,
    __nv_bfloat16* __restrict__ Gate_out = nullptr,
    __nv_bfloat16* __restrict__ spec_kv_save = nullptr
) {
    static_assert(D == 256 && N_ROT == 64, "qsa_fused_norm_rope_scatter_k4v4_kernel requires D==256, N_ROT==64");

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t    = static_cast<int>(blockIdx.x) * 4 + warp;
    if (t >= T) return;

    const int h      = static_cast<int>(blockIdx.y);
    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane * 8;
    const int  pos   = __ldg(pos_ids + t);

    if (is_q) {
        const __nv_bfloat16* q_src = QG_in + static_cast<size_t>(t) * (2 * C_q) + h_idx * D + d0;
        const uint4 raw = *reinterpret_cast<const uint4*>(q_src);
        if (Gate_out != nullptr) {
            const uint4 g_raw = *reinterpret_cast<const uint4*>(q_src + C_q);
            *reinterpret_cast<uint4*>(Gate_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0) = g_raw;
        }
        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float4 g0 = *reinterpret_cast<const float4*>(q_gamma + d0);
        const float4 g1 = *reinterpret_cast<const float4*>(q_gamma + d0 + 4);

        float v[8];
        float ss = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            v[p * 2 + 0] = f.x;
            v[p * 2 + 1] = f.y;
            ss = fmaf(f.x, f.x, ss);
            ss = fmaf(f.y, f.y, ss);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);

        v[0] *= inv_rms * g0.x; v[1] *= inv_rms * g0.y;
        v[2] *= inv_rms * g0.z; v[3] *= inv_rms * g0.w;
        v[4] *= inv_rms * g1.x; v[5] *= inv_rms * g1.y;
        v[6] *= inv_rms * g1.z; v[7] *= inv_rms * g1.w;

        if (lane < 8) {
            const bool  is_lo          = (lane < 4);
            const int   pair_base      = (lane & 3) * 8;
            const float neg_log2_theta = -log2f(rope_theta);
            const float inv_nrot       = 2.0f / static_cast<float>(N_ROT);
            const float pos_f          = static_cast<float>(pos);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float partner = __shfl_xor_sync(0x000000FFu, v[k], 4);
                const float freq    = exp2f(neg_log2_theta * (static_cast<float>(pair_base + k) * inv_nrot));
                float s, c;
                __sincosf(pos_f * freq, &s, &c);
                const float x0 = is_lo ? v[k]    : partner;
                const float x1 = is_lo ? partner : v[k];
                v[k] = is_lo ? fmaf(x0, c, -x1 * s) : fmaf(x1, c, x0 * s);
            }
        }

        uint4 out_raw;
        auto* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            ob2[p] = __floats2bfloat162_rn(v[p * 2 + 0], v[p * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(Q_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0) = out_raw;
        return;
    }

    const size_t kv_in_off = static_cast<size_t>(t) * (2 * C_kv) + h_idx * D + d0;
    const uint4 k_raw = *reinterpret_cast<const uint4*>(KV_in + kv_in_off);
    const uint4 v_raw = *reinterpret_cast<const uint4*>(KV_in + kv_in_off + C_kv);
    if (spec_kv_save != nullptr) {
        *reinterpret_cast<uint4*>(spec_kv_save + kv_in_off)        = k_raw;
        *reinterpret_cast<uint4*>(spec_kv_save + kv_in_off + C_kv) = v_raw;
    }

    const auto* kb2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
    const float4 g0 = *reinterpret_cast<const float4*>(k_gamma + d0);
    const float4 g1 = *reinterpret_cast<const float4*>(k_gamma + d0 + 4);

    float kf[8];
    float ss = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(kb2[p]);
        kf[p * 2 + 0] = f.x;
        kf[p * 2 + 1] = f.y;
        ss = fmaf(f.x, f.x, ss);
        ss = fmaf(f.y, f.y, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);

    kf[0] *= inv_rms * g0.x; kf[1] *= inv_rms * g0.y;
    kf[2] *= inv_rms * g0.z; kf[3] *= inv_rms * g0.w;
    kf[4] *= inv_rms * g1.x; kf[5] *= inv_rms * g1.y;
    kf[6] *= inv_rms * g1.z; kf[7] *= inv_rms * g1.w;

    if (lane < 8) {
        const bool  is_lo          = (lane < 4);
        const int   pair_base      = (lane & 3) * 8;
        const float neg_log2_theta = -log2f(rope_theta);
        const float inv_nrot       = 2.0f / static_cast<float>(N_ROT);
        const float pos_f          = static_cast<float>(pos);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float partner = __shfl_xor_sync(0x000000FFu, kf[k], 4);
            const float freq    = exp2f(neg_log2_theta * (static_cast<float>(pair_base + k) * inv_nrot));
            float s, c;
            __sincosf(pos_f * freq, &s, &c);
            const float x0 = is_lo ? kf[k]   : partner;
            const float x1 = is_lo ? partner : kf[k];
            kf[k] = is_lo ? fmaf(x0, c, -x1 * s) : fmaf(x1, c, x0 * s);
        }
    }

    if (K_pages_bf16 != nullptr || V_pages_bf16 != nullptr) {
        uint4 k_out_raw;
        auto* kob2 = reinterpret_cast<__nv_bfloat162*>(&k_out_raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            kob2[p] = __floats2bfloat162_rn(kf[p * 2 + 0], kf[p * 2 + 1]);
        }
        const int page_id_bf = __ldg(page_table + (pos >> 9));
        const int slot_bf    = pos & 511;
        const size_t kv_off  = (((static_cast<size_t>(page_id_bf) * Hkv + h_idx) * 512) + slot_bf) * D + d0;
        if (K_pages_bf16 != nullptr) *reinterpret_cast<uint4*>(K_pages_bf16 + kv_off) = k_out_raw;
        if (V_pages_bf16 != nullptr) *reinterpret_cast<uint4*>(V_pages_bf16 + kv_off) = v_raw;
    }

    if (KV_pages_k4v4 != nullptr) {
        const auto* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
        float vf[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 fv = __bfloat1622float2(vb2[p]);
            vf[p * 2 + 0] = fv.x;
            vf[p * 2 + 1] = fv.y;
        }

        qsa_k4v4_detail::wht256_warp_8(kf, lane);
        qsa_k4v4_detail::wht256_warp_8(vf, lane);

        const float ksc     = qsa_k4v4_detail::compute_k4v4_scale_warp_8(kf);
        const float vsc     = qsa_k4v4_detail::compute_k4v4_scale_warp_8(vf);
        const uint32_t k_u4 = qsa_k4v4_detail::pack8_s4_interleaved(kf, 1.0f / ksc);
        const uint32_t v_u4 = qsa_k4v4_detail::pack8_s4_interleaved(vf, 1.0f / vsc);

        const int phys_blk    = (pos_to_phys_blk != nullptr) ? __ldg(pos_to_phys_blk + t) : -1;
        const int k4_page_id  = (phys_blk >= 0) ? (phys_blk >> 7) : __ldg(page_table + (pos >> 9));
        const int blk_in_page = (phys_blk >= 0) ? (phys_blk & 127) : ((pos & 511) >> 2);
        const int tok_in_blk  = pos & 3;
        const size_t blk_idx  = (static_cast<size_t>(k4_page_id) * Hkv + h_idx) * 128 + blk_in_page;

        uint32_t* blk_u32 = reinterpret_cast<uint32_t*>(KV_pages_k4v4) + blk_idx * 256;
        blk_u32[tok_in_blk * 32 + lane]       = k_u4;
        blk_u32[128 + tok_in_blk * 32 + lane] = v_u4;
        if (lane == 0) {
            KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
    }
}

template <int D = 256, int N_ROT = 64>
inline void launch_qsa_fused_norm_rope_scatter_k4v4(
    const __nv_bfloat16* QG_in,
    const __nv_bfloat16* KV_in,
    __nv_bfloat16* Q_out,
    const float* q_gamma,
    const float* k_gamma,
    __nv_bfloat16* K_pages_bf16,
    __nv_bfloat16* V_pages_bf16,
    uint8_t* KV_pages_k4v4,
    float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    int T, int Hq, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr,
    const int32_t* pos_to_phys_blk = nullptr,
    __nv_bfloat16* Gate_out = nullptr,
    __nv_bfloat16* spec_kv_save = nullptr
) {
    if (T <= 0 || (Hq + Hkv) <= 0) return;
    dim3 grid((T + 3) / 4, Hq + Hkv);
    qsa_fused_norm_rope_scatter_k4v4_kernel<D, N_ROT><<<grid, 128, 0, stream>>>(
        QG_in, KV_in, Q_out, q_gamma, k_gamma,
        K_pages_bf16, V_pages_bf16, KV_pages_k4v4, KV_pages_sc,
        page_table, pos_ids, T, Hq, Hkv, rope_theta, eps, pos_to_phys_blk,
        Gate_out, spec_kv_save);
}

// Optional helper: convert existing BF16 KV pages into H256-rotated K4V4 pages
template <int D = 256>
__global__ void __launch_bounds__(128, 6) qsa_quantize_bf16_pages_to_k4v4_kernel(
    const __nv_bfloat16* __restrict__ K_pages_bf16,
    const __nv_bfloat16* __restrict__ V_pages_bf16,
    uint8_t* __restrict__ KV_pages_k4v4,
    float* __restrict__ KV_pages_sc,
    int n_pages, int Hkv
) {
    static_assert(D == 256, "qsa_quantize_bf16_pages_to_k4v4_kernel requires D == 256");
    const int page_id = blockIdx.x;
    const int hkv     = blockIdx.y;
    const int blk     = blockIdx.z;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    if (page_id >= n_pages || hkv >= Hkv || blk >= 128) return;

    const int slot = blk * 4 + warp;
    const size_t kv_off = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + slot) * D + lane * 8;
    const uint4 kraw = *reinterpret_cast<const uint4*>(K_pages_bf16 + kv_off);
    const uint4 vraw = *reinterpret_cast<const uint4*>(V_pages_bf16 + kv_off);
    const auto* kb2 = reinterpret_cast<const __nv_bfloat162*>(&kraw);
    const auto* vb2 = reinterpret_cast<const __nv_bfloat162*>(&vraw);

    float kf[8], vf[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fk = __bfloat1622float2(kb2[p]);
        const float2 fv = __bfloat1622float2(vb2[p]);
        kf[p * 2 + 0] = fk.x; kf[p * 2 + 1] = fk.y;
        vf[p * 2 + 0] = fv.x; vf[p * 2 + 1] = fv.y;
    }
    qsa_k4v4_detail::wht256_warp_8(kf, lane);
    qsa_k4v4_detail::wht256_warp_8(vf, lane);

    const float ksc = qsa_k4v4_detail::compute_k4v4_scale_warp_8(kf);
    const float vsc = qsa_k4v4_detail::compute_k4v4_scale_warp_8(vf);
    const uint32_t k_u4 = qsa_k4v4_detail::pack8_s4_interleaved(kf, 1.0f / ksc);
    const uint32_t v_u4 = qsa_k4v4_detail::pack8_s4_interleaved(vf, 1.0f / vsc);

    const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk;
    uint32_t* blk_u32 = reinterpret_cast<uint32_t*>(KV_pages_k4v4) + blk_idx * 256;
    blk_u32[warp * 32 + lane]       = k_u4;
    blk_u32[128 + warp * 32 + lane] = v_u4;
    if (lane == 0) {
        KV_pages_sc[blk_idx * 8 + warp]     = ksc;
        KV_pages_sc[blk_idx * 8 + 4 + warp] = vsc;
    }
}

// ============================================================================
// 2) Dense Causal Multi-Query BM K4V4 FlashAttention (`qsa_flash_dense_k4v4_bm_kernel`)
//    - Rotates Q by H256 once on load into XOR-swizzled BF16 SMEM
//    - 256-way parallel uint2 K4/V4 loads + exact LOP3+__hsub2 BF16x2 dequant (2x less HBM vs K8V8!)
//    - `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` + hardware `ldmatrix.x2.trans` on V
//    - Low-register SMEM inverse H256 + sigmoid(gate) + optional H64 epilogue -> 0B spills!
// ============================================================================
template <int D = 256, int BM_Q = 16, int HQ_TILE = 8, bool FUSE_H64_ROT = true>
__global__ void __launch_bounds__((BM_Q * HQ_TILE / 16) * 32, (BM_Q * HQ_TILE <= 64) ? 2 : 1)
qsa_flash_dense_k4v4_bm_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    static_assert(D == 256, "qsa_flash_dense_k4v4_bm_kernel requires D == 256");
    constexpr int BM_ROWS   = BM_Q * HQ_TILE;
    constexpr int N_WARPS   = BM_ROWS / 16;
    constexpr int N_THREADS = N_WARPS * 32;
    static_assert((BM_ROWS % 16) == 0, "BM_Q * HQ_TILE must be a multiple of 16");

    const int q_tile = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    const int t0     = q_tile * BM_Q;
    const int hkv    = blockIdx.y;
    const int hq_grp = blockIdx.z;
    if (t0 >= T || hkv >= Hkv) return;

    const int gqa     = Hq / Hkv;
    const int hq_sub0 = hq_grp * HQ_TILE;
    const int hq_cnt  = min(HQ_TILE, gqa - hq_sub0);
    if (hq_cnt <= 0) return;
    const int hq_base = hkv * gqa + hq_sub0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    extern __shared__ uint4 sh_dyn[];
    uint4* sh_Q  = sh_dyn;              // [BM_ROWS][32] uint4
    uint4* sh_KV = sh_Q + BM_ROWS * 32; // [512] uint4 (8 KB): [32 toks][16 uint4 = 128 BF16 dims]

    __shared__ uint32_t sh_blk_flat[8];
    __shared__ float    sh_ksc[32];
    __shared__ float    sh_vsc[32];
    __shared__ int32_t  sh_kpos[32];
    __shared__ int32_t  sh_qpos[BM_Q];

    // 1) Load Q tile, apply in-warp H256 rotation, store into XOR-swizzled BF16 sh_Q!
    #pragma unroll 1
    for (int r_loc = 0; r_loc < 16; ++r_loc) {
        const int r     = warp * 16 + r_loc;
        const int ql    = r / HQ_TILE;
        const int hl    = r - ql * HQ_TILE;
        const int t_idx = t0 + ql;
        uint4 out_u4 = make_uint4(0u, 0u, 0u, 0u);
        if (t_idx < T && hl < hq_cnt) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + hl)) * D + lane * 8);
            const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float qv[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(b2[p]);
                qv[p * 2 + 0] = f.x;
                qv[p * 2 + 1] = f.y;
            }
            qsa_k4v4_detail::wht256_warp_8(qv, lane);
            auto* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                ob2[p] = __floats2bfloat162_rn(qv[p * 2 + 0], qv[p * 2 + 1]);
            }
        }
        sh_Q[r * 32 + (lane ^ (r & 7))] = out_u4;
    }
    if (tid < BM_Q) {
        sh_qpos[tid] = (t0 + tid < T) ? __ldg(pos_ids + t0 + tid) : -1;
    }
    __syncthreads();

    int max_qpos = -1;
    #pragma unroll
    for (int q = 0; q < BM_Q; ++q) {
        max_qpos = max(max_qpos, sh_qpos[q]);
    }
    const int max_causal_len = max_qpos + 1;
    const int total_blks     = (max_causal_len > 0) ? ((max_causal_len + 3) >> 2) : 0;
    const int n_tiles        = (total_blks + 7) >> 3;

    const int row_lo  = warp * 16 + g;
    const int row_hi  = row_lo + 8;
    const int qpos_lo = sh_qpos[row_lo / HQ_TILE];
    const int qpos_hi = sh_qpos[row_hi / HQ_TILE];

    float row_m0 = -1e30f, row_m1 = -1e30f;
    float row_l0 = 0.0f,   row_l1 = 0.0f;
    float o_acc[32][4];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int a_row     = warp * 16 + (lane & 15);
    const int a_c8_off  = (lane >> 4);
    const int b_row_off = (lane & 7);
    const int b_c8_off  = (lane >> 3) & 1;

    for (int ti = 0; ti < n_tiles; ++ti) {
        if (tid < 32) {
            const int b_local    = tid >> 2;
            const int tok_in_blk = tid & 3;
            const int blk_id     = ti * 8 + b_local;
            const bool valid_blk = (blk_id < total_blks);
            const int safe_blk   = valid_blk ? blk_id : 0;
            const int phys_blk   = (blk_phys_slots != nullptr && valid_blk)
                ? __ldg(blk_phys_slots + static_cast<size_t>(blk_id))
                : safe_blk;
            const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (safe_blk >> 7));
            const uint32_t blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
            if (tok_in_blk == 0) sh_blk_flat[b_local] = valid_blk ? blk_flat : 0xFFFFFFFFu;
            const int kp = valid_blk ? ((blk_id << 2) + tok_in_blk) : -1;
            sh_kpos[tid] = (kp < max_causal_len) ? kp : -1;
            sh_ksc[tid]  = valid_blk ? (__ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + tok_in_blk) * scale) : 0.0f;
            sh_vsc[tid]  = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + 4 + tok_in_blk) : 0.0f;
        }
        __syncthreads();

        // 2) Q @ K^T across 2 D-halves: 256-way parallel uint2 loads (ALL 256 threads active!)
        float s_acc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
        }

        #pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            for (int idx = tid; idx < 256; idx += N_THREADS) {
                const int r       = idx >> 3; // 0..31 token
                const int c16     = idx & 7;  // 0..7 chunk of 16 dims (8 bytes = uint2!)
                const int b_local = r >> 2;
                const int tok     = r & 3;
                const uint32_t bf = sh_blk_flat[b_local];
                uint2 raw = make_uint2(0x88888888u, 0x88888888u);
                if (bf != 0xFFFFFFFFu) {
                    const uint32_t* src = KV_pages_k4v4 + static_cast<size_t>(bf) * 256 + tok * 32 + dh * 16 + c16 * 2;
                    raw = __ldg(reinterpret_cast<const uint2*>(src));
                }
                sh_KV[r * 16 + ((c16 * 2 + 0) ^ (r & 7))] = qsa_k4v4_detail::unpack_s4x8_to_bf16x8(raw.x);
                sh_KV[r * 16 + ((c16 * 2 + 1) ^ (r & 7))] = qsa_k4v4_detail::unpack_s4x8_to_bf16x8(raw.y);
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 16; ks += 2) {
                uint32_t a[4];
                qsa_k4v4_detail::ldmatrix_x4(a, &sh_Q[a_row * 32 + ((dh * 16 + ks + a_c8_off) ^ (a_row & 7))]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int b_row = ni * 8 + b_row_off;
                    uint32_t b[2];
                    qsa_k4v4_detail::ldmatrix_x2(b, &sh_KV[b_row * 16 + ((ks + b_c8_off) ^ (b_row & 7))]);
                    qsa_k4v4_detail::mma_bf16_m16n8k16(s_acc[ni], a, b);
                }
            }
            __syncthreads();
        }

        // 3) Causal mask + register-resident online softmax + P*V_sc BF16 fragment packing
        float tmax0 = -1e30f, tmax1 = -1e30f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int j0 = ni * 8 + tl * 2 + 0;
            const int j1 = j0 + 1;
            const int kp0 = sh_kpos[j0], kp1 = sh_kpos[j1];
            const float ksc0 = sh_ksc[j0], ksc1 = sh_ksc[j1];
            s_acc[ni][0] = (kp0 >= 0 && kp0 <= qpos_lo) ? (s_acc[ni][0] * ksc0) : -1e30f;
            s_acc[ni][1] = (kp1 >= 0 && kp1 <= qpos_lo) ? (s_acc[ni][1] * ksc1) : -1e30f;
            s_acc[ni][2] = (kp0 >= 0 && kp0 <= qpos_hi) ? (s_acc[ni][2] * ksc0) : -1e30f;
            s_acc[ni][3] = (kp1 >= 0 && kp1 <= qpos_hi) ? (s_acc[ni][3] * ksc1) : -1e30f;
            tmax0 = fmaxf(tmax0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            tmax1 = fmaxf(tmax1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1, 4));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2, 4));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1, 4));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2, 4));

        const float new_m0 = fmaxf(row_m0, tmax0);
        const float new_m1 = fmaxf(row_m1, tmax1);
        const float alpha0 = (row_m0 > -1e20f) ? __expf(row_m0 - new_m0) : 0.0f;
        const float alpha1 = (row_m1 > -1e20f) ? __expf(row_m1 - new_m1) : 0.0f;

        float psum0 = 0.0f, psum1 = 0.0f;
        float p_val[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            p_val[ni][0] = (s_acc[ni][0] > -1e20f) ? __expf(s_acc[ni][0] - new_m0) : 0.0f;
            p_val[ni][1] = (s_acc[ni][1] > -1e20f) ? __expf(s_acc[ni][1] - new_m0) : 0.0f;
            p_val[ni][2] = (s_acc[ni][2] > -1e20f) ? __expf(s_acc[ni][2] - new_m1) : 0.0f;
            p_val[ni][3] = (s_acc[ni][3] > -1e20f) ? __expf(s_acc[ni][3] - new_m1) : 0.0f;
            psum0 += p_val[ni][0] + p_val[ni][1];
            psum1 += p_val[ni][2] + p_val[ni][3];
        }
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1, 4);
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2, 4);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1, 4);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2, 4);

        row_m0 = new_m0;
        row_m1 = new_m1;
        row_l0 = row_l0 * alpha0 + psum0;
        row_l1 = row_l1 * alpha1 + psum1;

        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        uint32_t a_p[2][4];
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            const int n0 = kc * 2;
            const int n1 = n0 + 1;
            const float v00 = sh_vsc[n0 * 8 + tl * 2 + 0];
            const float v01 = sh_vsc[n0 * 8 + tl * 2 + 1];
            const float v10 = sh_vsc[n1 * 8 + tl * 2 + 0];
            const float v11 = sh_vsc[n1 * 8 + tl * 2 + 1];
            a_p[kc][0] = qsa_k4v4_detail::pack_bf16x2_u32(p_val[n0][0] * v00, p_val[n0][1] * v01);
            a_p[kc][1] = qsa_k4v4_detail::pack_bf16x2_u32(p_val[n0][2] * v00, p_val[n0][3] * v01);
            a_p[kc][2] = qsa_k4v4_detail::pack_bf16x2_u32(p_val[n1][0] * v10, p_val[n1][1] * v11);
            a_p[kc][3] = qsa_k4v4_detail::pack_bf16x2_u32(p_val[n1][2] * v10, p_val[n1][3] * v11);
        }

        // 4) P @ V across 2 D-halves: 256-way parallel uint2 loads + hardware ldmatrix.x2.trans!
        #pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            for (int idx = tid; idx < 256; idx += N_THREADS) {
                const int r       = idx >> 3;
                const int c16     = idx & 7;
                const int b_local = r >> 2;
                const int tok     = r & 3;
                const uint32_t bf = sh_blk_flat[b_local];
                uint2 raw = make_uint2(0x88888888u, 0x88888888u);
                if (bf != 0xFFFFFFFFu) {
                    const uint32_t* src = KV_pages_k4v4 + static_cast<size_t>(bf) * 256 + 128 + tok * 32 + dh * 16 + c16 * 2;
                    raw = __ldg(reinterpret_cast<const uint2*>(src));
                }
                sh_KV[r * 16 + ((c16 * 2 + 0) ^ (r & 7))] = qsa_k4v4_detail::unpack_s4x8_to_bf16x8(raw.x);
                sh_KV[r * 16 + ((c16 * 2 + 1) ^ (r & 7))] = qsa_k4v4_detail::unpack_s4x8_to_bf16x8(raw.y);
            }
            __syncthreads();

            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                #pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    const int v_row = kc * 16 + (lane & 15);
                    uint32_t b[2];
                    qsa_k4v4_detail::ldmatrix_x2_trans(b, &sh_KV[v_row * 16 + (ni ^ (v_row & 7))]);
                    qsa_k4v4_detail::mma_bf16_m16n8k16(o_acc[dh * 16 + ni], a_p[kc], b);
                }
            }
            __syncthreads();
        }
    }

    // 5) Low-register SMEM Epilogue: reuse sh_Q as [N_WARPS][8][256] FP32 -> 0B spills across ALL templates!
    __syncthreads();
    float* sh_out_w = reinterpret_cast<float*>(sh_Q) + warp * (8 * D);
    const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
    const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float inv_l = (half == 0) ? inv_l0 : inv_l1;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            sh_out_w[g * D + dt * 8 + tl * 2 + 0] = o_acc[dt][half * 2 + 0] * inv_l;
            sh_out_w[g * D + dt * 8 + tl * 2 + 1] = o_acc[dt][half * 2 + 1] * inv_l;
        }
        __syncwarp();
        #pragma unroll 1
        for (int r = 0; r < 8; ++r) {
            const int row   = warp * 16 + half * 8 + r;
            const int ql    = row / HQ_TILE;
            const int hl    = row - ql * HQ_TILE;
            const int t_idx = t0 + ql;
            if (t_idx < T && hl < hq_cnt) {
                qsa_k4v4_detail::k4v4_epilogue_row_smem_lowreg<D, FUSE_H64_ROT>(
                    sh_out_w + r * D, gate, gate_row_stride, Y, t_idx, hq_base + hl, Hq, lane);
            }
        }
        __syncwarp();
    }
}

template <int D = 256, bool FUSE_H64_ROT = true>
inline void launch_qsa_flash_dense_k4v4(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k4v4,
    const float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv, float scale,
    cudaStream_t stream = nullptr,
    const int32_t* blk_phys_slots = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const int gqa = Hq / Hkv;
    if (gqa >= 8 && T >= 1536) {
        constexpr int kBMQ = 16;
        constexpr int kHQT = 8;
        constexpr size_t kSmemBytes = static_cast<size_t>(kBMQ * kHQT * 32 + 512) * sizeof(uint4); // 73,728 B
        static bool s_attr_set = false;
        if (!s_attr_set) {
            cudaFuncSetAttribute(
                qsa_flash_dense_k4v4_bm_kernel<D, kBMQ, kHQT, FUSE_H64_ROT>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kSmemBytes));
            s_attr_set = true;
        }
        dim3 grid((T + kBMQ - 1) / kBMQ, Hkv, (gqa + kHQT - 1) / kHQT);
        qsa_flash_dense_k4v4_bm_kernel<D, kBMQ, kHQT, FUSE_H64_ROT><<<grid, 256, kSmemBytes, stream>>>(
            Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
    } else if (gqa >= 8) {
        constexpr int kBMQ = 8;
        constexpr int kHQT = 8;
        constexpr size_t kSmemBytes = static_cast<size_t>(kBMQ * kHQT * 32 + 512) * sizeof(uint4); // 40,960 B
        dim3 grid((T + kBMQ - 1) / kBMQ, Hkv, (gqa + kHQT - 1) / kHQT);
        qsa_flash_dense_k4v4_bm_kernel<D, kBMQ, kHQT, FUSE_H64_ROT><<<grid, 128, kSmemBytes, stream>>>(
            Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
    } else {
        constexpr int kBMQ = 16;
        constexpr int kHQT = 4;
        constexpr size_t kSmemBytes = static_cast<size_t>(kBMQ * kHQT * 32 + 512) * sizeof(uint4); // 40,960 B
        dim3 grid((T + kBMQ - 1) / kBMQ, Hkv, (gqa + kHQT - 1) / kHQT);
        qsa_flash_dense_k4v4_bm_kernel<D, kBMQ, kHQT, FUSE_H64_ROT><<<grid, 128, kSmemBytes, stream>>>(
            Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
    }
}

template <int D = 256, bool FUSE_H64_ROT = true>
inline void launch_qsa_flash_dense_k4v4_prefill(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k4v4,
    const float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv, float scale,
    cudaStream_t stream = nullptr,
    const int32_t* blk_phys_slots = nullptr
) {
    launch_qsa_flash_dense_k4v4<D, FUSE_H64_ROT>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        gate, gate_row_stride, Y, T, Hq, Hkv, scale, stream, blk_phys_slots);
}

// ============================================================================
// 3) High-Throughput INT8 Tensor-Core Overlapped cp.async Sparse Top-K K4V4 Prefill
//    (`qsa_flash_sparse_k4v4_impl<G>`)
//    - 256 threads (8 warps), BKV = 64 KV tokens (16 x 4-tok blocks) per tile
//    - ONLY 28.6 KB SMEM for G=4 (vs 45.5 KB for K8V8 H3!) -> 2-3 CTAs/SM on sm_120a!
//    - 100% overlapped cp.async.ca.L2::256B: V4[cur] loads during Q@K^T, K4[nxt] loads during P@V!
//    - Native INT8 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (Q@K^T, 8 steps!) +
//      `m16n8k32.row.col.s32.s8.u8.s32` (P@V, 2 halves!) with exact algebraic offset-8 bias subtraction!
//    - 0B stack, 0B spill stores, 0B spill loads!
// ============================================================================
template <int G, int D = 256, bool FUSE_H64_ROT = true>
__device__ __forceinline__ void qsa_flash_sparse_k4v4_impl(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots
) {
    static_assert(G == 1 || G == 2 || G == 4, "qsa_flash_sparse_k4v4_impl supports G in {1, 2, 4}");
    static_assert(D == 256, "qsa_flash_sparse_k4v4_impl requires D == 256");
    constexpr int Q_M_TILES = (G == 1) ? 1 : (G / 2);
    constexpr int Q_ROWS    = Q_M_TILES * 16;
    constexpr float kLog2e  = 1.44269504088896340736f;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    // Static SMEM (G=4: 8 KB Q + 8 KB K4/S + 8 KB V4/out + 2 KB PW2 + 2.6 KB meta = 28.6 KB!)
    __shared__ alignas(16) uint32_t sh_Q[Q_ROWS][64];       // XOR-swizzled s8 H256(Q)
    __shared__ alignas(16) uint32_t sh_K4[64][32];          // 8 KB packed K4 (aliased per warp with sh_S!)
    __shared__ alignas(16) uint32_t sh_V4[64][32];          // 8 KB packed V4 (aliased in epilogue with sh_out!)
    __shared__ alignas(16) uint2    sh_PW2[2][G][8][4];     // 2 KB (G=4) / 1 KB (G=2) / 0.5 KB (G=1)
    __shared__ alignas(16) float    sh_ksc[2][64];          // 512 B
    __shared__ alignas(16) float    sh_vsc[2][64];          // 512 B
    __shared__ alignas(16) int32_t  sh_kpos[2][64];         // 512 B
    __shared__ uint32_t             sh_blk_flat[2][16];     // 128 B
    __shared__ float                sh_qsc[G][8];
    __shared__ int32_t              sh_qbias[G][8];         // 8 * sum(q_i8) for exact offset-8 dot product!
    __shared__ float                sh_m[G][8];
    __shared__ float                sh_l[G][8];
    __shared__ alignas(8) float     sh_alpha[G][8];
    __shared__ alignas(8) float     sh_pwsc[2][G][8];
    __shared__ alignas(8) float     sh_pwbias[2][G][8];     // 8 * sum(pw_u8) * pw_sc for exact offset-8 P@V!
    __shared__ int32_t              sh_qpos[G];
    __shared__ int32_t              sh_cfg[8];

    // 1) Load Q, apply in-warp H256, quantize to symmetric s8 in nibble-split order -> sh_Q!
    {
        const int gqa_0      = Hq / Hkv;
        const int n_hq_grp_0 = (gqa_0 + 7) >> 3;
        const int hkv_0      = static_cast<int>(blockIdx.y);
        int t_grp_0, hq_grp_0;
        if (gridDim.z > 1u) {
            t_grp_0  = static_cast<int>(blockIdx.x);
            hq_grp_0 = static_cast<int>(blockIdx.z);
        } else {
            const int lin_x = static_cast<int>(blockIdx.x);
            hq_grp_0 = (n_hq_grp_0 == 1) ? 0 : (lin_x % n_hq_grp_0);
            t_grp_0  = (n_hq_grp_0 == 1) ? lin_x : (lin_x / n_hq_grp_0);
        }
        const int t0_0 = t_grp_0 * G;
        if (t0_0 >= T || hkv_0 >= Hkv || hq_grp_0 * 8 >= gqa_0) return;

        if (tid == 0) {
            sh_cfg[0] = t0_0;
            sh_cfg[1] = hkv_0;
            sh_cfg[2] = hq_grp_0;
            sh_cfg[3] = gqa_0;
            sh_cfg[4] = n_hq_grp_0;
        }
        if (tid < G) {
            sh_qpos[tid] = (t0_0 + tid < T) ? __ldg(pos_ids + t0_0 + tid) : -1;
        }

        const int hq_sub0 = hq_grp_0 * 8;
        const int hq_cnt  = min(8, gqa_0 - hq_sub0);
        const int hq_base = hkv_0 * gqa_0 + hq_sub0;
        const int qh      = warp;
        const int c4      = lane >> 1; // 0..15
        const int half    = lane & 1;  // 0..1
        const int c4_sw   = c4 ^ qh;

        #pragma unroll 1
        for (int q = 0; q < G; ++q) {
            const int t_idx = t0_0 + q;
            float qv[8];
            if (t_idx < T && qh < hq_cnt) {
                const uint4 r0 = *reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + qh)) * D + lane * 8);
                const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = __bfloat1622float2(b0[p]);
                    qv[p * 2 + 0] = f.x;
                    qv[p * 2 + 1] = f.y;
                }
                qsa_k4v4_detail::wht256_warp_8(qv, lane);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) qv[i] = 0.0f;
            }
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qv[i]));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float qsc     = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            const float inv_qsc = 1.0f / qsc;

            const int i0 = max(-127, min(127, __float2int_rn(qv[0] * inv_qsc)));
            const int i1 = max(-127, min(127, __float2int_rn(qv[1] * inv_qsc)));
            const int i2 = max(-127, min(127, __float2int_rn(qv[2] * inv_qsc)));
            const int i3 = max(-127, min(127, __float2int_rn(qv[3] * inv_qsc)));
            const int i4 = max(-127, min(127, __float2int_rn(qv[4] * inv_qsc)));
            const int i5 = max(-127, min(127, __float2int_rn(qv[5] * inv_qsc)));
            const int i6 = max(-127, min(127, __float2int_rn(qv[6] * inv_qsc)));
            const int i7 = max(-127, min(127, __float2int_rn(qv[7] * inv_qsc)));

            // Pack matching k_a = [u0, u4, u1, u5] and k_b = [u2, u6, u3, u7]!
            const uint32_t w0 = static_cast<uint32_t>(i0 & 0xFF)
                              | (static_cast<uint32_t>(i4 & 0xFF) << 8)
                              | (static_cast<uint32_t>(i1 & 0xFF) << 16)
                              | (static_cast<uint32_t>(i5 & 0xFF) << 24);
            const uint32_t w1 = static_cast<uint32_t>(i2 & 0xFF)
                              | (static_cast<uint32_t>(i6 & 0xFF) << 8)
                              | (static_cast<uint32_t>(i3 & 0xFF) << 16)
                              | (static_cast<uint32_t>(i7 & 0xFF) << 24);
            *reinterpret_cast<uint2*>(&sh_Q[q * 8 + qh][c4_sw * 4 + half * 2]) = make_uint2(w0, w1);

            int32_t qsum = (i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            if (lane == 0) {
                sh_qsc[q][qh]   = qsc * (scale * kLog2e);
                sh_qbias[q][qh] = qsum << 3;
                sh_m[q][qh]     = -1e30f;
                sh_l[q][qh]     = 0.0f;
            }
        }
        if constexpr (G == 1) {
            *reinterpret_cast<uint2*>(&sh_Q[8 + qh][c4_sw * 4 + half * 2]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int max_pos = -1;
        #pragma unroll
        for (int q = 0; q < G; ++q) max_pos = max(max_pos, sh_qpos[q]);
        const int mcl = max_pos + 1;
        const int usp = ((sparse_blocks != nullptr) && (mcl > n_sparse_blocks * 4)) ? 1 : 0;
        const int tbl = (mcl > 0) ? (usp ? n_sparse_blocks : ((mcl + 3) >> 2)) : 0;
        sh_cfg[5] = mcl;
        sh_cfg[6] = tbl;
        sh_cfg[7] = usp;
    }
    __syncthreads();
    const int n_tiles = (sh_cfg[6] + 15) >> 4;

    float o_acc[G][2][4];
    #pragma unroll
    for (int q = 0; q < G; ++q) {
        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            o_acc[q][dt][0] = 0.0f; o_acc[q][dt][1] = 0.0f;
            o_acc[q][dt][2] = 0.0f; o_acc[q][dt][3] = 0.0f;
        }
    }

    auto issue_k_and_meta = [&](int slot, int tile_idx) {
        const int ld_b    = tid >> 4;
        const int ld_l16  = tid & 15;
        const int lane_b0 = lane & 16;
        const int t0_k           = sh_cfg[0];
        const int hkv_k          = sh_cfg[1];
        const int max_causal_len = sh_cfg[5];
        const int total_blks     = sh_cfg[6];
        const bool use_sparse    = (sh_cfg[7] != 0);
        const int b_idx          = tile_idx * 16 + ld_b;
        int blk_id = -1;
        uint32_t blk_flat = 0u;
        if (ld_l16 == 0) {
            if (b_idx < total_blks) {
                const int cand = use_sparse
                    ? __ldg(sparse_blocks + static_cast<size_t>(t0_k) * n_sparse_blocks + b_idx)
                    : b_idx;
                if (cand >= 0 && (cand << 2) < max_causal_len) blk_id = cand;
            }
            if (blk_id >= 0) {
                const int phys_blk = (blk_phys_slots != nullptr)
                    ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t0_k) * n_sparse_blocks + b_idx) : static_cast<size_t>(b_idx)))
                    : blk_id;
                const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
                blk_flat = static_cast<uint32_t>((phys * Hkv + hkv_k) * 128 + (phys_blk & 127));
            }
            sh_blk_flat[slot][ld_b] = (blk_id >= 0) ? blk_flat : 0xFFFFFFFFu;
        }
        blk_id   = __shfl_sync(0xffffffffu, blk_id,   lane_b0);
        blk_flat = __shfl_sync(0xffffffffu, blk_flat, lane_b0);
        const bool valid_blk = (blk_id >= 0);
        const int  src_b     = valid_blk ? 16 : 0;

        if (ld_l16 < 4) {
            const int kp = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
            sh_kpos[slot][ld_b * 4 + ld_l16] = (kp < max_causal_len) ? kp : -1;
        }
        const float* sc_base = KV_pages_sc + static_cast<size_t>(blk_flat) * 8;
        if (ld_l16 == 0) {
            const uint32_t s_ksc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_ksc[slot][ld_b * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(s_ksc), "l"(sc_base), "r"(src_b));
        } else if (ld_l16 == 1) {
            const uint32_t s_vsc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_vsc[slot][ld_b * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(s_vsc), "l"(sc_base + 4), "r"(src_b));
        }

        const uint32_t* src_blk = KV_pages_k4v4 + static_cast<size_t>(blk_flat) * 256;
        const int tok_lo = ld_l16 >> 3;
        const int c4     = ld_l16 & 7;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tok   = p * 2 + tok_lo;
            const int r     = ld_b * 4 + tok;
            const int c4_sw = c4 ^ (r & 7);
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K4[r][c4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                         :: "r"(sk), "l"(src_blk + tok * 32 + c4 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_v_from_meta = [&](int slot) {
        const int ld_b   = tid >> 4;
        const int ld_l16 = tid & 15;
        const uint32_t bf    = sh_blk_flat[slot][ld_b];
        const bool valid_blk = (bf != 0xFFFFFFFFu);
        const uint32_t* src_blk = KV_pages_k4v4 + static_cast<size_t>(valid_blk ? bf : 0u) * 256 + 128;
        const int src_b  = valid_blk ? 16 : 0;
        const int tok_lo = ld_l16 >> 3;
        const int c4     = ld_l16 & 7;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tok   = p * 2 + tok_lo;
            const int r     = ld_b * 4 + tok;
            const int c4_sw = c4 ^ (r & 7);
            const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V4[r][c4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                         :: "r"(sv), "l"(src_blk + tok * 32 + c4 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (n_tiles > 0) issue_k_and_meta(0, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        issue_v_from_meta(cur);

        // 2) Full-D INT8 Q @ K^T: 8 warps x 8 K-tokens, ONLY 8 m16n8k32.s8.s8 steps, 2-op K4 unpack!
        {
            const int g_w       = lane >> 2;
            const int tl_w      = lane & 3;
            const int word_off  = tl_w >> 1;       // 0 or 1
            const int sh4       = (tl_w & 1) << 2; // 0 or 4
            const int k_row     = warp * 8 + g_w;
            const int a_row_off = lane & 15;
            const int a_c4_off  = lane >> 4;
            const int b_row_off = lane & 7;
            int s_acc[Q_M_TILES][4];
            #pragma unroll
            for (int qp = 0; qp < Q_M_TILES; ++qp) {
                s_acc[qp][0] = 0; s_acc[qp][1] = 0;
                s_acc[qp][2] = 0; s_acc[qp][3] = 0;
            }
            #pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                const int c4_sw = ks ^ g_w;
                const uint32_t kw0 = sh_K4[k_row][c4_sw * 4 + word_off];
                const uint32_t kw1 = sh_K4[k_row][c4_sw * 4 + 2 + word_off];
                const uint32_t b0  = (kw0 >> sh4) & 0x0F0F0F0Fu;
                const uint32_t b1  = (kw1 >> sh4) & 0x0F0F0F0Fu;
                #pragma unroll
                for (int qp = 0; qp < Q_M_TILES; ++qp) {
                    uint32_t a[4];
                    qsa_k4v4_detail::ldmatrix_x4(a, &sh_Q[qp * 16 + a_row_off][((ks * 2 + a_c4_off) ^ b_row_off) * 4]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(s_acc[qp][0]), "+r"(s_acc[qp][1]), "+r"(s_acc[qp][2]), "+r"(s_acc[qp][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
                }
            }

            // Warp `warp` overwrites its own 1 KB slice of sh_K4 with int2 sh_S (0 extra SMEM!)
            __syncwarp();
            const int h_sw_w = g_w ^ warp;
            int2* sh_S_wk = reinterpret_cast<int2*>(&sh_K4[warp * 8][0]);
            if constexpr (G == 1) {
                sh_S_wk[h_sw_w * 4 + tl_w] = make_int2(s_acc[0][0], s_acc[0][1]);
            } else {
                #pragma unroll
                for (int qp = 0; qp < Q_M_TILES; ++qp) {
                    sh_S_wk[(qp * 2 + 0) * 32 + h_sw_w * 4 + tl_w] = make_int2(s_acc[qp][0], s_acc[qp][1]);
                    sh_S_wk[(qp * 2 + 1) * 32 + h_sw_w * 4 + tl_w] = make_int2(s_acc[qp][2], s_acc[qp][3]);
                }
            }
        }
        __syncthreads();

        // 3) 1-Warp-Per-Head Online Softmax + Per-32-Key u8 P*V_sc Packing + Exact V offset-8 bias!
        {
            const int    sm_wk     = lane >> 2;
            const int    tl_s      = lane & 3;
            const int    h_sw_r    = warp ^ sm_wk;
            const int    kv_half_s = lane >> 4;
            const int    pw_col_s  = (lane >> 1) & 3;
            const int2   kp2       = *reinterpret_cast<const int2*>(&sh_kpos[cur][lane * 2]);
            const float2 ksc2      = *reinterpret_cast<const float2*>(&sh_ksc[cur][lane * 2]);
            const float2 vsc2      = *reinterpret_cast<const float2*>(&sh_vsc[cur][lane * 2]);
            const int2*  sh_S_r    = reinterpret_cast<const int2*>(&sh_K4[sm_wk * 8][0]);

            #pragma unroll 1
            for (int q = 0; q < G; ++q) {
                const int     qpos  = sh_qpos[q];
                const float   qsc2  = sh_qsc[q][warp];
                const int32_t qbias = sh_qbias[q][warp];
                const int2    dd    = sh_S_r[q * 32 + h_sw_r * 4 + tl_s];
                const bool    ok0   = (kp2.x >= 0) && (kp2.x <= qpos);
                const bool    ok1   = (kp2.y >= 0) && (kp2.y <= qpos);
                const float   v0    = ok0 ? (static_cast<float>(dd.x - qbias) * (qsc2 * ksc2.x)) : -1e30f;
                const float   v1    = ok1 ? (static_cast<float>(dd.y - qbias) * (qsc2 * ksc2.y)) : -1e30f;

                float tmax = fmaxf(v0, v1);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
                const float old_m = sh_m[q][warp];
                const float new_m = fmaxf(old_m, tmax);

                const float p0 = ok0 ? qsa_k4v4_detail::ex2_approx(v0 - new_m) : 0.0f;
                const float p1 = ok1 ? qsa_k4v4_detail::ex2_approx(v1 - new_m) : 0.0f;

                float psum = p0 + p1;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);

                const float pw0 = p0 * vsc2.x;
                const float pw1 = p1 * vsc2.y;
                float pwmax = fmaxf(pw0, pw1);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) pwmax = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o, 16));

                const float pwmax_c = fmaxf(pwmax, 1e-20f * 255.0f);
                const float pw_sc   = pwmax_c * (1.0f / 255.0f);
                const float inv_pw  = 255.0f * qsa_k4v4_detail::rcp_approx(pwmax_c);
                const uint32_t b0   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw0 * inv_pw))));
                const uint32_t b1   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw1 * inv_pw))));

                int32_t bsum = static_cast<int32_t>(b0 + b1);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, o, 16);

                const uint32_t pair16 = b0 | (b1 << 8);
                const uint32_t next16 = __shfl_down_sync(0xffffffffu, pair16, 1);
                const uint32_t packed = pair16 | (next16 << 16);
                const uint32_t hi_pk  = __shfl_down_sync(0xffffffffu, packed, 8);
                if ((lane & 9) == 0) {
                    sh_PW2[kv_half_s][q][warp][pw_col_s] = make_uint2(packed, hi_pk);
                }
                if (lane == 0) {
                    const float alpha = (old_m > -1e20f) ? qsa_k4v4_detail::ex2_approx(old_m - new_m) : 0.0f;
                    sh_m[q][warp]         = new_m;
                    sh_l[q][warp]         = sh_l[q][warp] * alpha + psum;
                    sh_alpha[q][warp]     = alpha;
                    sh_pwsc[0][q][warp]   = pw_sc;
                    sh_pwbias[0][q][warp] = static_cast<float>(bsum << 3) * pw_sc;
                } else if (lane == 16) {
                    sh_pwsc[1][q][warp]   = pw_sc;
                    sh_pwbias[1][q][warp] = static_cast<float>(bsum << 3) * pw_sc;
                }
            }
        }

        // Wait for V4[cur], then prefetch K4[nxt] + scales[nxt] overlapped with INT8 P@V!
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (ti + 1 < n_tiles) issue_k_and_meta(nxt, ti + 1);

        // 4) INT8 P @ V across 2 kv_halves (64 K-tokens) x 2 D-tiles (32 D-cols/warp)!
        {
            const int d_warp  = warp * 32;
            const int g_p     = lane >> 2;
            const int tl_p    = lane & 3;
            const int g_shift = ((g_p & 1) << 4) | ((g_p >> 1) << 2);

            #pragma unroll
            for (int kv_h = 0; kv_h < 2; ++kv_h) {
                const int k0 = kv_h * 32 + tl_p * 4;
                const int k1 = k0 + 16;
                #pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
                    const int d_u32 = (d_warp + dt * 16) >> 3;
                    const int c4    = d_u32 >> 2;
                    const int off2  = d_u32 & 2;
                    const uint2 a0 = *reinterpret_cast<const uint2*>(&sh_V4[k0 + 0][(c4 ^ ((k0 + 0) & 7)) * 4 + off2]);
                    const uint2 a1 = *reinterpret_cast<const uint2*>(&sh_V4[k0 + 1][(c4 ^ ((k0 + 1) & 7)) * 4 + off2]);
                    const uint2 a2 = *reinterpret_cast<const uint2*>(&sh_V4[k0 + 2][(c4 ^ ((k0 + 2) & 7)) * 4 + off2]);
                    const uint2 a3 = *reinterpret_cast<const uint2*>(&sh_V4[k0 + 3][(c4 ^ ((k0 + 3) & 7)) * 4 + off2]);
                    const uint2 b0 = *reinterpret_cast<const uint2*>(&sh_V4[k1 + 0][(c4 ^ ((k1 + 0) & 7)) * 4 + off2]);
                    const uint2 b1 = *reinterpret_cast<const uint2*>(&sh_V4[k1 + 1][(c4 ^ ((k1 + 1) & 7)) * 4 + off2]);
                    const uint2 b2 = *reinterpret_cast<const uint2*>(&sh_V4[k1 + 2][(c4 ^ ((k1 + 2) & 7)) * 4 + off2]);
                    const uint2 b3 = *reinterpret_cast<const uint2*>(&sh_V4[k1 + 3][(c4 ^ ((k1 + 3) & 7)) * 4 + off2]);
                    const uint32_t va0 = qsa_k4v4_detail::pack4_nibble_s8(a0.x, a1.x, a2.x, a3.x, g_shift);
                    const uint32_t va1 = qsa_k4v4_detail::pack4_nibble_s8(a0.y, a1.y, a2.y, a3.y, g_shift);
                    const uint32_t va2 = qsa_k4v4_detail::pack4_nibble_s8(b0.x, b1.x, b2.x, b3.x, g_shift);
                    const uint32_t va3 = qsa_k4v4_detail::pack4_nibble_s8(b0.y, b1.y, b2.y, b3.y, g_shift);
                    #pragma unroll
                    for (int q = 0; q < G; ++q) {
                        const uint2  pb = sh_PW2[kv_h][q][g_p][tl_p];
                        const float2 sq = *reinterpret_cast<const float2*>(&sh_pwsc[kv_h][q][tl_p * 2]);
                        const float2 bq = *reinterpret_cast<const float2*>(&sh_pwbias[kv_h][q][tl_p * 2]);
                        int dv[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                            : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb.x), "r"(pb.y));
                        if (kv_h == 0) {
                            const float2 aq = *reinterpret_cast<const float2*>(&sh_alpha[q][tl_p * 2]);
                            o_acc[q][dt][0] = fmaf(o_acc[q][dt][0], aq.x, fmaf(static_cast<float>(dv[0]), sq.x, -bq.x));
                            o_acc[q][dt][1] = fmaf(o_acc[q][dt][1], aq.y, fmaf(static_cast<float>(dv[1]), sq.y, -bq.y));
                            o_acc[q][dt][2] = fmaf(o_acc[q][dt][2], aq.x, fmaf(static_cast<float>(dv[2]), sq.x, -bq.x));
                            o_acc[q][dt][3] = fmaf(o_acc[q][dt][3], aq.y, fmaf(static_cast<float>(dv[3]), sq.y, -bq.y));
                        } else {
                            o_acc[q][dt][0] = fmaf(static_cast<float>(dv[0]), sq.x, o_acc[q][dt][0] - bq.x);
                            o_acc[q][dt][1] = fmaf(static_cast<float>(dv[1]), sq.y, o_acc[q][dt][1] - bq.y);
                            o_acc[q][dt][2] = fmaf(static_cast<float>(dv[2]), sq.x, o_acc[q][dt][2] - bq.x);
                            o_acc[q][dt][3] = fmaf(static_cast<float>(dv[3]), sq.y, o_acc[q][dt][3] - bq.y);
                        }
                    }
                    __syncwarp();
                }
            }
        }
    }

    // 5) Epilogue: reuse sh_V4 (8 KB) as float sh_out[8][256] sequentially per q!
    __syncthreads();
    const int t0      = sh_cfg[0];
    const int hkv     = sh_cfg[1];
    const int hq_grp  = sh_cfg[2];
    const int gqa     = sh_cfg[3];
    const int hq_sub0 = hq_grp * 8;
    const int hq_cnt  = min(8, gqa - hq_sub0);
    const int hq_base = hkv * gqa + hq_sub0;
    const int d_warp  = warp * 32;
    const int g_e     = lane >> 2;
    const int tl_e    = lane & 3;
    float* sh_out     = reinterpret_cast<float*>(&sh_V4[0][0]);

    #pragma unroll
    for (int q = 0; q < G; ++q) {
        const int t_idx = t0 + q;
        if (t_idx >= T) break;

        const float inv0 = (sh_l[q][tl_e * 2 + 0] > 0.0f) ? (1.0f / sh_l[q][tl_e * 2 + 0]) : 0.0f;
        const float inv1 = (sh_l[q][tl_e * 2 + 1] > 0.0f) ? (1.0f / sh_l[q][tl_e * 2 + 1]) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int d_base = d_warp + dt * 16;
            sh_out[(tl_e * 2 + 0) * 256 + d_base + g_e]     = o_acc[q][dt][0] * inv0;
            sh_out[(tl_e * 2 + 1) * 256 + d_base + g_e]     = o_acc[q][dt][1] * inv1;
            sh_out[(tl_e * 2 + 0) * 256 + d_base + g_e + 8] = o_acc[q][dt][2] * inv0;
            sh_out[(tl_e * 2 + 1) * 256 + d_base + g_e + 8] = o_acc[q][dt][3] * inv1;
        }
        __syncthreads();

        if (warp < hq_cnt) {
            float o8[8];
            const float* rp = sh_out + warp * 256 + lane * 8;
            const float4 f0 = *reinterpret_cast<const float4*>(rp);
            const float4 f1 = *reinterpret_cast<const float4*>(rp + 4);
            o8[0] = f0.x; o8[1] = f0.y; o8[2] = f0.z; o8[3] = f0.w;
            o8[4] = f1.x; o8[5] = f1.y; o8[6] = f1.z; o8[7] = f1.w;
            qsa_k4v4_detail::k4v4_epilogue_warp_8<D, FUSE_H64_ROT>(
                o8, 1.0f, gate, gate_row_stride, Y, t_idx, hq_base + warp, Hq, lane);
        }
        if (q + 1 < G) __syncthreads();
    }
}

// ============================================================================
// 3b) Wave S3 Optimized Sparse Top-K K4V4 Prefill (`qsa_flash_sparse_k4v4_s3_impl<G>`)
//   - 5-op `__byte_perm` (`PRMT`) nibble unpack in P@V (3x fewer ALU ops vs 14-op shift/mask/or!)
//   - 0-bank-conflict `sh_V4` swizzle `c4 ^ ((r >> 2) & 7)` (eliminates ALL 2-way bank conflicts on 32x LDS.64/tile!)
//   - Split `a/b` live ranges -> drops registers from 123 -> <= 80 regs (0B spills!)
//   - Unlocks 3 CTAs/SM (24 warps/SM = +50% occupancy!) AND optional double-buffered `sh_V4[2]`
//     with fused `issue_kv_and_meta` (K4+V4 requested back-to-back on same 1KB DRAM block, overlapping
//     V4[nxt] across P@V(cur) + Q@K^T(nxt) + Softmax(nxt)!)
// ============================================================================
inline int optc_qsa_k4v4_s3_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_QSA_K4V4_S3");
        if (!v || !*v) return 1; // 0 = legacy, 1 = S3 default winner
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        return std::atoi(v);
    }();
    return mode;
}

template <int G, int D = 256, bool FUSE_H64_ROT = true, bool DOUBLE_BUF_V = true>
__device__ __forceinline__ void qsa_flash_sparse_k4v4_s3_impl(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots
) {
    static_assert(G == 1 || G == 2 || G == 4, "qsa_flash_sparse_k4v4_s3_impl supports G in {1, 2, 4}");
    static_assert(D == 256, "qsa_flash_sparse_k4v4_s3_impl requires D == 256");
    constexpr int Q_M_TILES = (G == 1) ? 1 : (G / 2);
    constexpr int Q_ROWS    = Q_M_TILES * 16;
    constexpr int V_STAGES  = DOUBLE_BUF_V ? 2 : 1;
    constexpr float kLog2e  = 1.44269504088896340736f;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) uint32_t sh_Q[Q_ROWS][64];
    __shared__ alignas(16) uint32_t sh_K4[64][32];
    __shared__ alignas(16) uint32_t sh_V4[V_STAGES][64][32];
    __shared__ alignas(16) uint2    sh_PW2[2][G][8][4];
    __shared__ alignas(16) float    sh_ksc[2][64];
    __shared__ alignas(16) float    sh_vsc[2][64];
    __shared__ alignas(16) int32_t  sh_kpos[2][64];
    __shared__ uint32_t             sh_blk_flat[2][16];
    __shared__ float                sh_qsc[G][8];
    __shared__ int32_t              sh_qbias[G][8];
    __shared__ float                sh_m[G][8];
    __shared__ float                sh_l[G][8];
    __shared__ alignas(8) float     sh_alpha[G][8];
    __shared__ alignas(8) float     sh_pwsc[2][G][8];
    __shared__ alignas(8) float     sh_pwbias[2][G][8];
    __shared__ int32_t              sh_qpos[G];
    __shared__ int32_t              sh_cfg[8];

    // 1) Load Q, apply in-warp H256, quantize to symmetric s8 in nibble-split order -> sh_Q
    {
        const int gqa_0      = Hq / Hkv;
        const int n_hq_grp_0 = (gqa_0 + 7) >> 3;
        const int hkv_0      = static_cast<int>(blockIdx.y);
        int t_grp_0, hq_grp_0;
        if (gridDim.z > 1u) {
            t_grp_0  = static_cast<int>(blockIdx.x);
            hq_grp_0 = static_cast<int>(blockIdx.z);
        } else {
            const int lin_x = static_cast<int>(blockIdx.x);
            hq_grp_0 = (n_hq_grp_0 == 1) ? 0 : (lin_x % n_hq_grp_0);
            t_grp_0  = (n_hq_grp_0 == 1) ? lin_x : (lin_x / n_hq_grp_0);
        }
        const int t0_0 = t_grp_0 * G;
        if (t0_0 >= T || hkv_0 >= Hkv || hq_grp_0 * 8 >= gqa_0) return;

        if (tid == 0) {
            sh_cfg[0] = t0_0;
            sh_cfg[1] = hkv_0;
            sh_cfg[2] = hq_grp_0;
            sh_cfg[3] = gqa_0;
            sh_cfg[4] = n_hq_grp_0;
        }
        if (tid < G) {
            sh_qpos[tid] = (t0_0 + tid < T) ? __ldg(pos_ids + t0_0 + tid) : -1;
        }

        const int hq_sub0 = hq_grp_0 * 8;
        const int hq_cnt  = min(8, gqa_0 - hq_sub0);
        const int hq_base = hkv_0 * gqa_0 + hq_sub0;
        const int qh      = warp;
        const int c4      = lane >> 1;
        const int half    = lane & 1;
        const int c4_sw   = c4 ^ qh;

        #pragma unroll 1
        for (int q = 0; q < G; ++q) {
            const int t_idx = t0_0 + q;
            float qv[8];
            if (t_idx < T && qh < hq_cnt) {
                const uint4 r0 = *reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + qh)) * D + lane * 8);
                const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = __bfloat1622float2(b0[p]);
                    qv[p * 2 + 0] = f.x;
                    qv[p * 2 + 1] = f.y;
                }
                qsa_k4v4_detail::wht256_warp_8(qv, lane);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) qv[i] = 0.0f;
            }
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qv[i]));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float qsc     = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            const float inv_qsc = 1.0f / qsc;

            const int i0 = max(-127, min(127, __float2int_rn(qv[0] * inv_qsc)));
            const int i1 = max(-127, min(127, __float2int_rn(qv[1] * inv_qsc)));
            const int i2 = max(-127, min(127, __float2int_rn(qv[2] * inv_qsc)));
            const int i3 = max(-127, min(127, __float2int_rn(qv[3] * inv_qsc)));
            const int i4 = max(-127, min(127, __float2int_rn(qv[4] * inv_qsc)));
            const int i5 = max(-127, min(127, __float2int_rn(qv[5] * inv_qsc)));
            const int i6 = max(-127, min(127, __float2int_rn(qv[6] * inv_qsc)));
            const int i7 = max(-127, min(127, __float2int_rn(qv[7] * inv_qsc)));

            const uint32_t w0 = static_cast<uint32_t>(i0 & 0xFF)
                              | (static_cast<uint32_t>(i4 & 0xFF) << 8)
                              | (static_cast<uint32_t>(i1 & 0xFF) << 16)
                              | (static_cast<uint32_t>(i5 & 0xFF) << 24);
            const uint32_t w1 = static_cast<uint32_t>(i2 & 0xFF)
                              | (static_cast<uint32_t>(i6 & 0xFF) << 8)
                              | (static_cast<uint32_t>(i3 & 0xFF) << 16)
                              | (static_cast<uint32_t>(i7 & 0xFF) << 24);
            *reinterpret_cast<uint2*>(&sh_Q[q * 8 + qh][c4_sw * 4 + half * 2]) = make_uint2(w0, w1);

            int32_t qsum = (i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            if (lane == 0) {
                sh_qsc[q][qh]   = qsc * (scale * kLog2e);
                sh_qbias[q][qh] = qsum << 3;
                sh_m[q][qh]     = -1e30f;
                sh_l[q][qh]     = 0.0f;
            }
        }
        if constexpr (G == 1) {
            *reinterpret_cast<uint2*>(&sh_Q[8 + qh][c4_sw * 4 + half * 2]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int max_pos = -1;
        #pragma unroll
        for (int q = 0; q < G; ++q) max_pos = max(max_pos, sh_qpos[q]);
        const int mcl = max_pos + 1;
        const int usp = ((sparse_blocks != nullptr) && (mcl > n_sparse_blocks * 4)) ? 1 : 0;
        const int tbl = (mcl > 0) ? (usp ? n_sparse_blocks : ((mcl + 3) >> 2)) : 0;
        sh_cfg[5] = mcl;
        sh_cfg[6] = tbl;
        sh_cfg[7] = usp;
    }
    __syncthreads();
    const int n_tiles = (sh_cfg[6] + 15) >> 4;

    float o_acc[G][2][4];
    #pragma unroll
    for (int q = 0; q < G; ++q) {
        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            o_acc[q][dt][0] = 0.0f; o_acc[q][dt][1] = 0.0f;
            o_acc[q][dt][2] = 0.0f; o_acc[q][dt][3] = 0.0f;
        }
    }

    auto issue_k_and_meta = [&](int slot, int tile_idx) {
        const int ld_b           = tid >> 4;
        const int ld_l16         = tid & 15;
        const int lane_b0        = lane & 16;
        const int t0_k           = sh_cfg[0];
        const int hkv_k          = sh_cfg[1];
        const int max_causal_len = sh_cfg[5];
        const int total_blks     = sh_cfg[6];
        const bool use_sparse    = (sh_cfg[7] != 0);
        const int b_idx          = tile_idx * 16 + ld_b;
        int blk_id = -1;
        uint32_t blk_flat = 0u;
        if (ld_l16 == 0) {
            if (b_idx < total_blks) {
                const int cand = use_sparse
                    ? __ldg(sparse_blocks + static_cast<size_t>(t0_k) * n_sparse_blocks + b_idx)
                    : b_idx;
                if (cand >= 0 && (cand << 2) < max_causal_len) blk_id = cand;
            }
            if (blk_id >= 0) {
                const int phys_blk = (blk_phys_slots != nullptr)
                    ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t0_k) * n_sparse_blocks + b_idx) : static_cast<size_t>(b_idx)))
                    : blk_id;
                const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
                blk_flat = static_cast<uint32_t>((phys * Hkv + hkv_k) * 128 + (phys_blk & 127));
            }
            if constexpr (!DOUBLE_BUF_V) {
                sh_blk_flat[slot][ld_b] = (blk_id >= 0) ? blk_flat : 0xFFFFFFFFu;
            }
        }
        blk_id   = __shfl_sync(0xffffffffu, blk_id,   lane_b0);
        blk_flat = __shfl_sync(0xffffffffu, blk_flat, lane_b0);
        const bool valid_blk = (blk_id >= 0);
        const int  src_b     = valid_blk ? 16 : 0;

        if (ld_l16 < 4) {
            const int kp = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
            sh_kpos[slot][ld_b * 4 + ld_l16] = (kp < max_causal_len) ? kp : -1;
        }
        const float* sc_base = KV_pages_sc + static_cast<size_t>(blk_flat) * 8;
        if (ld_l16 == 0) {
            const uint32_t s_ksc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_ksc[slot][ld_b * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(s_ksc), "l"(sc_base), "r"(src_b));
        } else if (ld_l16 == 1) {
            const uint32_t s_vsc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_vsc[slot][ld_b * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(s_vsc), "l"(sc_base + 4), "r"(src_b));
        }

        const uint32_t* src_blk = KV_pages_k4v4 + static_cast<size_t>(blk_flat) * 256;
        const int tok_lo = ld_l16 >> 3;
        const int c4     = ld_l16 & 7;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tok   = p * 2 + tok_lo;
            const int r     = ld_b * 4 + tok;
            const int c4_sw = c4 ^ (r & 7);
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K4[r][c4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                         :: "r"(sk), "l"(src_blk + tok * 32 + c4 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");

        if constexpr (DOUBLE_BUF_V) {
            // Immediately stream V4[slot] from the exact same 1KB contiguous block (0 bank conflicts!)
            const int c4_vsw = c4 ^ (ld_b & 7);
            const uint32_t* src_v = src_blk + 128;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int tok = p * 2 + tok_lo;
                const int r   = ld_b * 4 + tok;
                const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V4[slot][r][c4_vsw * 4]));
                asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                             :: "r"(sv), "l"(src_v + tok * 32 + c4 * 4), "r"(src_b));
            }
            asm volatile("cp.async.commit_group;\n");
        }
    };

    auto issue_v_from_meta = [&](int slot) {
        if constexpr (!DOUBLE_BUF_V) {
            const int ld_b   = tid >> 4;
            const int ld_l16 = tid & 15;
            const uint32_t bf    = sh_blk_flat[slot][ld_b];
            const bool valid_blk = (bf != 0xFFFFFFFFu);
            const uint32_t* src_blk = KV_pages_k4v4 + static_cast<size_t>(valid_blk ? bf : 0u) * 256 + 128;
            const int src_b  = valid_blk ? 16 : 0;
            const int tok_lo = ld_l16 >> 3;
            const int c4     = ld_l16 & 7;
            // 0-bank-conflict V4 swizzle: c4 ^ (ld_b & 7) == c4 ^ ((r >> 2) & 7)!
            const int c4_vsw = c4 ^ (ld_b & 7);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int tok = p * 2 + tok_lo;
                const int r   = ld_b * 4 + tok;
                const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V4[0][r][c4_vsw * 4]));
                asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                             :: "r"(sv), "l"(src_blk + tok * 32 + c4 * 4), "r"(src_b));
            }
            asm volatile("cp.async.commit_group;\n");
        }
    };

    if (n_tiles > 0) issue_k_and_meta(0, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        if constexpr (DOUBLE_BUF_V) {
            // Wait ONLY for K4[cur] (oldest group); V4[cur] keeps streaming during Q@K^T + Softmax!
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        if constexpr (!DOUBLE_BUF_V) {
            issue_v_from_meta(cur);
        }

        // 2) Full-D INT8 Q @ K^T: 8 warps x 8 K-tokens, 8 m16n8k32.s8.s8 steps!
        {
            const int g_w       = lane >> 2;
            const int tl_w      = lane & 3;
            const int word_off  = tl_w >> 1;
            const int sh4       = (tl_w & 1) << 2;
            const int k_row     = warp * 8 + g_w;
            const int a_row_off = lane & 15;
            const int a_c4_off  = lane >> 4;
            const int b_row_off = lane & 7;
            int s_acc[Q_M_TILES][4];
            #pragma unroll
            for (int qp = 0; qp < Q_M_TILES; ++qp) {
                s_acc[qp][0] = 0; s_acc[qp][1] = 0;
                s_acc[qp][2] = 0; s_acc[qp][3] = 0;
            }
            #pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                const int c4_sw = ks ^ g_w;
                const uint32_t kw0 = sh_K4[k_row][c4_sw * 4 + word_off];
                const uint32_t kw1 = sh_K4[k_row][c4_sw * 4 + 2 + word_off];
                const uint32_t b0  = (kw0 >> sh4) & 0x0F0F0F0Fu;
                const uint32_t b1  = (kw1 >> sh4) & 0x0F0F0F0Fu;
                #pragma unroll
                for (int qp = 0; qp < Q_M_TILES; ++qp) {
                    uint32_t a[4];
                    qsa_k4v4_detail::ldmatrix_x4(a, &sh_Q[qp * 16 + a_row_off][((ks * 2 + a_c4_off) ^ b_row_off) * 4]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(s_acc[qp][0]), "+r"(s_acc[qp][1]), "+r"(s_acc[qp][2]), "+r"(s_acc[qp][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
                }
            }

            __syncwarp();
            const int h_sw_w = g_w ^ warp;
            int2* sh_S_wk = reinterpret_cast<int2*>(&sh_K4[warp * 8][0]);
            if constexpr (G == 1) {
                sh_S_wk[h_sw_w * 4 + tl_w] = make_int2(s_acc[0][0], s_acc[0][1]);
            } else {
                #pragma unroll
                for (int qp = 0; qp < Q_M_TILES; ++qp) {
                    sh_S_wk[(qp * 2 + 0) * 32 + h_sw_w * 4 + tl_w] = make_int2(s_acc[qp][0], s_acc[qp][1]);
                    sh_S_wk[(qp * 2 + 1) * 32 + h_sw_w * 4 + tl_w] = make_int2(s_acc[qp][2], s_acc[qp][3]);
                }
            }
        }
        __syncthreads();

        // 3) 1-Warp-Per-Head Online Softmax + Per-32-Key u8 P*V_sc Packing + Exact V offset-8 bias!
        {
            const int    sm_wk     = lane >> 2;
            const int    tl_s      = lane & 3;
            const int    h_sw_r    = warp ^ sm_wk;
            const int    kv_half_s = lane >> 4;
            const int    pw_col_s  = (lane >> 1) & 3;
            const int2   kp2       = *reinterpret_cast<const int2*>(&sh_kpos[cur][lane * 2]);
            const float2 ksc2      = *reinterpret_cast<const float2*>(&sh_ksc[cur][lane * 2]);
            const float2 vsc2      = *reinterpret_cast<const float2*>(&sh_vsc[cur][lane * 2]);
            const int2*  sh_S_r    = reinterpret_cast<const int2*>(&sh_K4[sm_wk * 8][0]);

            #pragma unroll 1
            for (int q = 0; q < G; ++q) {
                const int     qpos  = sh_qpos[q];
                const float   qsc2  = sh_qsc[q][warp];
                const int32_t qbias = sh_qbias[q][warp];
                const int2    dd    = sh_S_r[q * 32 + h_sw_r * 4 + tl_s];
                const bool    ok0   = (kp2.x >= 0) && (kp2.x <= qpos);
                const bool    ok1   = (kp2.y >= 0) && (kp2.y <= qpos);
                const float   v0    = ok0 ? (static_cast<float>(dd.x - qbias) * (qsc2 * ksc2.x)) : -1e30f;
                const float   v1    = ok1 ? (static_cast<float>(dd.y - qbias) * (qsc2 * ksc2.y)) : -1e30f;

                float tmax = fmaxf(v0, v1);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
                const float old_m = sh_m[q][warp];
                const float new_m = fmaxf(old_m, tmax);

                const float p0 = ok0 ? qsa_k4v4_detail::ex2_approx(v0 - new_m) : 0.0f;
                const float p1 = ok1 ? qsa_k4v4_detail::ex2_approx(v1 - new_m) : 0.0f;

                float psum = p0 + p1;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);

                const float pw0 = p0 * vsc2.x;
                const float pw1 = p1 * vsc2.y;
                float pwmax = fmaxf(pw0, pw1);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) pwmax = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o, 16));

                const float pwmax_c = fmaxf(pwmax, 1e-20f * 255.0f);
                const float pw_sc   = pwmax_c * (1.0f / 255.0f);
                const float inv_pw  = 255.0f * qsa_k4v4_detail::rcp_approx(pwmax_c);
                const uint32_t b0   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw0 * inv_pw))));
                const uint32_t b1   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw1 * inv_pw))));

                int32_t bsum = static_cast<int32_t>(b0 + b1);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, o, 16);

                const uint32_t pair16 = b0 | (b1 << 8);
                const uint32_t next16 = __shfl_down_sync(0xffffffffu, pair16, 1);
                const uint32_t packed = pair16 | (next16 << 16);
                const uint32_t hi_pk  = __shfl_down_sync(0xffffffffu, packed, 8);
                if ((lane & 9) == 0) {
                    sh_PW2[kv_half_s][q][warp][pw_col_s] = make_uint2(packed, hi_pk);
                }
                if (lane == 0) {
                    const float alpha = (old_m > -1e20f) ? qsa_k4v4_detail::ex2_approx(old_m - new_m) : 0.0f;
                    sh_m[q][warp]         = new_m;
                    sh_l[q][warp]         = sh_l[q][warp] * alpha + psum;
                    sh_alpha[q][warp]     = alpha;
                    sh_pwsc[0][q][warp]   = pw_sc;
                    sh_pwbias[0][q][warp] = static_cast<float>(bsum << 3) * pw_sc;
                } else if (lane == 16) {
                    sh_pwsc[1][q][warp]   = pw_sc;
                    sh_pwbias[1][q][warp] = static_cast<float>(bsum << 3) * pw_sc;
                }
            }
        }

        // Wait for V4[cur], then prefetch K4[nxt] (+ V4[nxt] if DOUBLE_BUF_V!) overlapped with P@V!
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (ti + 1 < n_tiles) issue_k_and_meta(nxt, ti + 1);

        // 4) INT8 P @ V with 0-bank-conflict sh_V4 swizzle + 5-op __byte_perm unpack + split live ranges!
        {
            const int g_p          = lane >> 2;
            const int tl_p         = lane & 3;
            const uint32_t byte_i  = static_cast<uint32_t>(((g_p & 1) << 1) | (g_p >> 2));
            const uint32_t sel01   = byte_i | ((byte_i + 4u) << 4);
            const uint32_t nib_hi  = static_cast<uint32_t>((g_p & 2) << 1);
            const int v_slot       = DOUBLE_BUF_V ? cur : 0;

            #pragma unroll 1
            for (int kv_h = 0; kv_h < 2; ++kv_h) {
                const int k0 = kv_h * 32 + tl_p * 4;
                const int k1 = k0 + 16;
                #pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
                    const int d_u32 = (warp * 32 + dt * 16) >> 3;
                    const int c4    = d_u32 >> 2;
                    const int off2  = d_u32 & 2;
                    const int col0  = (c4 ^ tl_p) * 4 + off2;
                    const int col1  = (c4 ^ (tl_p + 4)) * 4 + off2;

                    uint32_t va0, va1, va2, va3;
                    {
                        const uint2 a0 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k0 + 0][col0]);
                        const uint2 a1 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k0 + 1][col0]);
                        const uint32_t p01x = __byte_perm(a0.x, a1.x, sel01);
                        const uint32_t p01y = __byte_perm(a0.y, a1.y, sel01);
                        const uint2 a2 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k0 + 2][col0]);
                        const uint2 a3 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k0 + 3][col0]);
                        const uint32_t p23x = __byte_perm(a2.x, a3.x, sel01);
                        const uint32_t p23y = __byte_perm(a2.y, a3.y, sel01);
                        va0 = (__byte_perm(p01x, p23x, 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                        va1 = (__byte_perm(p01y, p23y, 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                    }
                    {
                        const uint2 b0 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k1 + 0][col1]);
                        const uint2 b1 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k1 + 1][col1]);
                        const uint32_t p01x = __byte_perm(b0.x, b1.x, sel01);
                        const uint32_t p01y = __byte_perm(b0.y, b1.y, sel01);
                        const uint2 b2 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k1 + 2][col1]);
                        const uint2 b3 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k1 + 3][col1]);
                        const uint32_t p23x = __byte_perm(b2.x, b3.x, sel01);
                        const uint32_t p23y = __byte_perm(b2.y, b3.y, sel01);
                        va2 = (__byte_perm(p01x, p23x, 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                        va3 = (__byte_perm(p01y, p23y, 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                    }
                    #pragma unroll
                    for (int q = 0; q < G; ++q) {
                        const uint2 pb = sh_PW2[kv_h][q][g_p][tl_p];
                        int dv[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                            : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb.x), "r"(pb.y));
                        const float2 sq = *reinterpret_cast<const float2*>(&sh_pwsc[kv_h][q][tl_p * 2]);
                        const float2 bq = *reinterpret_cast<const float2*>(&sh_pwbias[kv_h][q][tl_p * 2]);
                        if (kv_h == 0) {
                            const float2 aq = *reinterpret_cast<const float2*>(&sh_alpha[q][tl_p * 2]);
                            o_acc[q][dt][0] = fmaf(o_acc[q][dt][0], aq.x, fmaf(static_cast<float>(dv[0]), sq.x, -bq.x));
                            o_acc[q][dt][1] = fmaf(o_acc[q][dt][1], aq.y, fmaf(static_cast<float>(dv[1]), sq.y, -bq.y));
                            o_acc[q][dt][2] = fmaf(o_acc[q][dt][2], aq.x, fmaf(static_cast<float>(dv[2]), sq.x, -bq.x));
                            o_acc[q][dt][3] = fmaf(o_acc[q][dt][3], aq.y, fmaf(static_cast<float>(dv[3]), sq.y, -bq.y));
                        } else {
                            o_acc[q][dt][0] = fmaf(static_cast<float>(dv[0]), sq.x, o_acc[q][dt][0] - bq.x);
                            o_acc[q][dt][1] = fmaf(static_cast<float>(dv[1]), sq.y, o_acc[q][dt][1] - bq.y);
                            o_acc[q][dt][2] = fmaf(static_cast<float>(dv[2]), sq.x, o_acc[q][dt][2] - bq.x);
                            o_acc[q][dt][3] = fmaf(static_cast<float>(dv[3]), sq.y, o_acc[q][dt][3] - bq.y);
                        }
                    }
                    __syncwarp();
                }
            }
        }
    }

    // 5) Epilogue: reuse sh_V4[0] (8 KB) as float sh_out[8][256] sequentially per q!
    __syncthreads();
    const int t0      = sh_cfg[0];
    const int hkv     = sh_cfg[1];
    const int hq_grp  = sh_cfg[2];
    const int gqa     = sh_cfg[3];
    const int hq_sub0 = hq_grp * 8;
    const int hq_cnt  = min(8, gqa - hq_sub0);
    const int hq_base = hkv * gqa + hq_sub0;
    const int d_warp  = warp * 32;
    const int g_e     = lane >> 2;
    const int tl_e    = lane & 3;
    float* sh_out     = reinterpret_cast<float*>(&sh_V4[0][0][0]);

    #pragma unroll
    for (int q = 0; q < G; ++q) {
        const int t_idx = t0 + q;
        if (t_idx >= T) break;

        const float inv0 = (sh_l[q][tl_e * 2 + 0] > 0.0f) ? (1.0f / sh_l[q][tl_e * 2 + 0]) : 0.0f;
        const float inv1 = (sh_l[q][tl_e * 2 + 1] > 0.0f) ? (1.0f / sh_l[q][tl_e * 2 + 1]) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int d_base = d_warp + dt * 16;
            sh_out[(tl_e * 2 + 0) * 256 + d_base + g_e]     = o_acc[q][dt][0] * inv0;
            sh_out[(tl_e * 2 + 1) * 256 + d_base + g_e]     = o_acc[q][dt][1] * inv1;
            sh_out[(tl_e * 2 + 0) * 256 + d_base + g_e + 8] = o_acc[q][dt][2] * inv0;
            sh_out[(tl_e * 2 + 1) * 256 + d_base + g_e + 8] = o_acc[q][dt][3] * inv1;
        }
        __syncthreads();

        if (warp < hq_cnt) {
            float o8[8];
            const float* rp = sh_out + warp * 256 + lane * 8;
            const float4 f0 = *reinterpret_cast<const float4*>(rp);
            const float4 f1 = *reinterpret_cast<const float4*>(rp + 4);
            o8[0] = f0.x; o8[1] = f0.y; o8[2] = f0.z; o8[3] = f0.w;
            o8[4] = f1.x; o8[5] = f1.y; o8[6] = f1.z; o8[7] = f1.w;
            qsa_k4v4_detail::k4v4_epilogue_warp_8<D, FUSE_H64_ROT>(
                o8, 1.0f, gate, gate_row_stride, Y, t_idx, hq_base + warp, Hq, lane);
        }
        if (q + 1 < G) __syncthreads();
    }
}

template <int D = 256, bool FUSE_H64_ROT = true, bool DOUBLE_BUF_V = true, int MIN_CTAS = 3>
__global__ void __launch_bounds__(256, MIN_CTAS) qsa_flash_sparse_k4v4_s3_g2_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    qsa_flash_sparse_k4v4_s3_impl<2, D, FUSE_H64_ROT, DOUBLE_BUF_V>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots);
}

template <int D = 256, bool FUSE_H64_ROT = true, bool DOUBLE_BUF_V = true, int MIN_CTAS = 2>
__global__ void __launch_bounds__(256, MIN_CTAS) qsa_flash_sparse_k4v4_s3_g4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    qsa_flash_sparse_k4v4_s3_impl<4, D, FUSE_H64_ROT, DOUBLE_BUF_V>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots);
}

template <int D = 256, bool FUSE_H64_ROT = true, bool DOUBLE_BUF_V = true, int MIN_CTAS = 3>
__global__ void __launch_bounds__(256, MIN_CTAS) qsa_flash_sparse_k4v4_s3_g1_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    qsa_flash_sparse_k4v4_s3_impl<1, D, FUSE_H64_ROT, DOUBLE_BUF_V>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots);
}

template <int D = 256, bool FUSE_H64_ROT = true>
__global__ void __launch_bounds__(256, 2) qsa_flash_sparse_k4v4_g4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    qsa_flash_sparse_k4v4_impl<4, D, FUSE_H64_ROT>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots);
}

template <int D = 256, bool FUSE_H64_ROT = true>
__global__ void __launch_bounds__(256, 2) qsa_flash_sparse_k4v4_g2_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    qsa_flash_sparse_k4v4_impl<2, D, FUSE_H64_ROT>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots);
}

template <int D = 256, bool FUSE_H64_ROT = true>
__global__ void __launch_bounds__(256, 2) qsa_flash_sparse_k4v4_g1_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    qsa_flash_sparse_k4v4_impl<1, D, FUSE_H64_ROT>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots);
}

// ============================================================================
// 3c) Wave Z1b: Blackwell sm_120a Direct-LDG.256 Zero-KV-SMEM Sparse K4V4 Prefill
//     (`qsa_flash_sparse_k4v4_y3_g{1,2,4}_kernel`, controlled by `OPTC_QSA_K4V4_PREFILL_Z1`, default ON)
//   - Eliminates `sh_K4` (8 KB) AND `sh_V4[2]` (16 KB) completely via direct-to-register 1x LDG.256
//     (`ld.global.nc.L1::no_allocate.L2::256B.v4.b64`) for K_u4 and 1x LDG.256 for V_u4!
//   - Double-buffered `k_reg[4]` (8 regs) + `v_reg[4]` (8 regs) = 16 regs total -> 100% overlap:
//       * `V_u4[cur]` issued before Q@K^T -> hidden across Q@K^T + Barrier #1 + Softmax + Barrier #2
//       * `K_u4[nxt]` issued before P@V   -> hidden across full P@V
//   - Zero-SMEM 4-token x 4-byte in-warp butterfly transpose (6 shfl + 4 PRMT per 16-dim tile, amortized across G queries!)
//   - Drops static SMEM from 32+ KB -> 8,320 B (G=2) -> 5-6 CTAs/SM (20-24 warps/SM) + 64 KB L1, 2 barriers/tile, 0B spills!
//   - Preserves exact H256 rotation, exact `-8*sum(q)` & `-8*sum(pw)` offset-8 dequant, and all 4 epilogues!
// ============================================================================
inline bool optc_qsa_k4v4_prefill_z1() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_QSA_K4V4_PREFILL_Z1");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

template <
    int G,
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true,
    bool EMIT_FP8 = false
>
__device__ __forceinline__ void qsa_flash_sparse_k4v4_y3_impl(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots,
    uint32_t* __restrict__ X_mxf4_q4,
    uint8_t*  __restrict__ X_mxf4_s1,
    uint8_t*  __restrict__ fp8_out,
    float*    __restrict__ fp8_sc_out,
    float act_max
) {
    static_assert(G == 1 || G == 2 || G == 4, "qsa_flash_sparse_k4v4_y3_impl supports G in {1, 2, 4}");
    static_assert(D == 256, "qsa_flash_sparse_k4v4_y3_impl requires D == 256");
    constexpr int Q_M_TILES = (G == 1) ? 1 : (G / 2);
    constexpr int Q_ROWS    = Q_M_TILES * 16;
    constexpr float kLog2e  = 1.44269504088896340736f;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    // Static SMEM: G=2 -> 8,320 B (8.125 KB -> 5-6 CTAs/SM + 64 KB L1!); G=1 -> 8,288 B; G=4 -> 15,104 B
    union alignas(16) Y3K4V4SmemUnion {
        struct {
            alignas(16) uint32_t sh_Q[Q_ROWS][64];      // K-permuted + XOR-swizzled s8 H256(Q) for ldmatrix.x4
            alignas(16) int2     sh_S[G][8][16];        // XOR-swizzled int2 -> 0 bank conflicts!
            alignas(16) uint2    sh_PW2[G][8][4];       // packed u8 P*V_sc
            alignas(16) float    sh_ksc[2][32];         // 16B-aligned for cp.async
            alignas(16) float    sh_vsc[2][32];         // 16B-aligned for cp.async
            alignas(16) int32_t  sh_kpos[2][32];
            alignas(16) uint32_t sh_blk_flat[2][8];
            alignas(8)  float    sh_qsc[G][8];          // pre-multiplied by scale * LOG2E
            alignas(8)  int32_t  sh_qbias[G][8];        // 8 * sum(q_i8) for exact K offset-8 bias
            alignas(8)  float    sh_m[G][8];
            alignas(8)  float    sh_alpha[G][8];
            alignas(8)  float    sh_pwsc[G][8];
            alignas(8)  float    sh_pwbias[G][8];       // 8 * sum(pw_u8) * pw_sc for exact V offset-8 bias
            int32_t              sh_qpos[G];
        } m;
        alignas(16) float sh_out[8][256];               // 8,192 B (epilogue reuse for inverse H256)
    };
    __shared__ Y3K4V4SmemUnion sh;
    __shared__ alignas(8)  float   sh_l[G][8];          // persistent across loop -> epilogue
    __shared__ alignas(16) int32_t sh_cfg[12];          // [0]=t0 [1]=hkv [2]=hq_grp [3]=gqa [4]=n_hq_grp [5]=mcl [6]=total_blks [7]=use_sparse
    __shared__ alignas(16) float   sh_amax_w[4];        // for EMIT_FP8 epilogue

    // 1) Load Q, apply in-warp H256, quantize to symmetric s8 in K-permuted nibble-split order -> sh.m.sh_Q!
    //    Matches direct 1x LDG.256 K_u4 lane layout (`w = tl*8 + ks`), preserving exact int32 dot + `-8*sum(q)`!
    {
        const int gqa_0      = Hq / Hkv;
        const int n_hq_grp_0 = (gqa_0 + 7) >> 3;
        const int hkv_0      = static_cast<int>(blockIdx.y);
        int t_grp_0, hq_grp_0;
        if (gridDim.z > 1u) {
            t_grp_0  = static_cast<int>(blockIdx.x);
            hq_grp_0 = static_cast<int>(blockIdx.z);
        } else {
            const int lin_x = static_cast<int>(blockIdx.x);
            hq_grp_0 = (n_hq_grp_0 == 1) ? 0 : (lin_x % n_hq_grp_0);
            t_grp_0  = (n_hq_grp_0 == 1) ? lin_x : (lin_x / n_hq_grp_0);
        }
        const int t0_0 = t_grp_0 * G;
        if (t0_0 >= T || hkv_0 >= Hkv || hq_grp_0 * 8 >= gqa_0) return;

        if (tid == 0) {
            sh_cfg[0] = t0_0;
            sh_cfg[1] = hkv_0;
            sh_cfg[2] = hq_grp_0;
            sh_cfg[3] = gqa_0;
            sh_cfg[4] = n_hq_grp_0;
        }
        if (tid < G) {
            sh.m.sh_qpos[tid] = (t0_0 + tid < T) ? __ldg(pos_ids + t0_0 + tid) : -1;
        }

        const int hq_sub0 = hq_grp_0 * 8;
        const int hq_cnt  = min(8, gqa_0 - hq_sub0);
        const int hq_base = hkv_0 * gqa_0 + hq_sub0;
        const int tl_q    = lane >> 3; // 0..3
        const int ks_q    = lane & 7;  // 0..7 (lane == tl_q * 8 + ks_q == K4 word index w)

        #pragma unroll 1
        for (int q = 0; q < G; ++q) {
            const int t_idx = t0_0 + q;
            #pragma unroll 1
            for (int hp = 0; hp < 2; ++hp) {
                const int qh = warp + hp * 4; // 4 warps x 2 passes = all 8 heads!
                float qv[8];
                if (t_idx < T && qh < hq_cnt) {
                    const uint4 r0 = *reinterpret_cast<const uint4*>(
                        Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + qh)) * D + lane * 8);
                    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 f = __bfloat1622float2(b0[p]);
                        qv[p * 2 + 0] = f.x;
                        qv[p * 2 + 1] = f.y;
                    }
                    qsa_k4v4_detail::wht256_warp_8(qv, lane);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) qv[i] = 0.0f;
                }
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qv[i]));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float qsc     = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
                const float inv_qsc = 1.0f / qsc;

                const int i0 = max(-127, min(127, __float2int_rn(qv[0] * inv_qsc)));
                const int i1 = max(-127, min(127, __float2int_rn(qv[1] * inv_qsc)));
                const int i2 = max(-127, min(127, __float2int_rn(qv[2] * inv_qsc)));
                const int i3 = max(-127, min(127, __float2int_rn(qv[3] * inv_qsc)));
                const int i4 = max(-127, min(127, __float2int_rn(qv[4] * inv_qsc)));
                const int i5 = max(-127, min(127, __float2int_rn(qv[5] * inv_qsc)));
                const int i6 = max(-127, min(127, __float2int_rn(qv[6] * inv_qsc)));
                const int i7 = max(-127, min(127, __float2int_rn(qv[7] * inv_qsc)));

                const uint32_t w0 = static_cast<uint32_t>(i0 & 0xFF)
                                  | (static_cast<uint32_t>(i4 & 0xFF) << 8)
                                  | (static_cast<uint32_t>(i1 & 0xFF) << 16)
                                  | (static_cast<uint32_t>(i5 & 0xFF) << 24);
                const uint32_t w1 = static_cast<uint32_t>(i2 & 0xFF)
                                  | (static_cast<uint32_t>(i6 & 0xFF) << 8)
                                  | (static_cast<uint32_t>(i3 & 0xFF) << 16)
                                  | (static_cast<uint32_t>(i7 & 0xFF) << 24);
                sh.m.sh_Q[q * 8 + qh][((ks_q * 2 + 0) ^ qh) * 4 + tl_q] = w0;
                sh.m.sh_Q[q * 8 + qh][((ks_q * 2 + 1) ^ qh) * 4 + tl_q] = w1;

                int32_t qsum = (i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                if (lane == 0) {
                    sh.m.sh_qsc[q][qh]   = qsc * (scale * kLog2e);
                    sh.m.sh_qbias[q][qh] = qsum << 3;
                    sh.m.sh_m[q][qh]     = -1e30f;
                    sh_l[q][qh]          = 0.0f;
                }
            }
        }
        if constexpr (G == 1) {
            #pragma unroll
            for (int hp = 0; hp < 2; ++hp) {
                const int qh = warp + hp * 4;
                sh.m.sh_Q[8 + qh][((ks_q * 2 + 0) ^ qh) * 4 + tl_q] = 0u;
                sh.m.sh_Q[8 + qh][((ks_q * 2 + 1) ^ qh) * 4 + tl_q] = 0u;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int max_pos = -1;
        #pragma unroll
        for (int q = 0; q < G; ++q) max_pos = max(max_pos, sh.m.sh_qpos[q]);
        const int mcl = max_pos + 1;
        const int usp = ((sparse_blocks != nullptr) && (mcl > n_sparse_blocks * 4)) ? 1 : 0;
        const int tbl = (mcl > 0) ? (usp ? n_sparse_blocks : ((mcl + 3) >> 2)) : 0;
        sh_cfg[5] = mcl;
        sh_cfg[6] = tbl;
        sh_cfg[7] = usp;
    }
    __syncthreads();
    const int n_tiles = (sh_cfg[6] + 7) >> 3;

    float o_acc[G][4][4];
    #pragma unroll
    for (int q = 0; q < G; ++q) {
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o_acc[q][dt][0] = 0.0f;
            o_acc[q][dt][1] = 0.0f;
            o_acc[q][dt][2] = 0.0f;
            o_acc[q][dt][3] = 0.0f;
        }
    }

    auto prepare_meta = [&](int slot, int tile_idx) {
        const int ld_b           = tid >> 4;  // 0..7
        const int ld_l16         = tid & 15;  // 0..15
        const int lane_b0        = lane & 16; // broadcast root lane (0 or 16)
        const int t0_k           = sh_cfg[0];
        const int hkv_k          = sh_cfg[1];
        const int max_causal_len = sh_cfg[5];
        const int total_blks     = sh_cfg[6];
        const bool use_sparse    = (sh_cfg[7] != 0);
        const int b_idx          = tile_idx * 8 + ld_b;
        int blk_id = -1;
        uint32_t blk_flat = 0u;
        if (ld_l16 == 0) {
            if (b_idx < total_blks) {
                const int cand = use_sparse
                    ? __ldg(sparse_blocks + static_cast<size_t>(t0_k) * n_sparse_blocks + b_idx)
                    : b_idx;
                if (cand >= 0 && (cand << 2) < max_causal_len) blk_id = cand;
            }
            if (blk_id >= 0) {
                const int phys_blk = (blk_phys_slots != nullptr)
                    ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t0_k) * n_sparse_blocks + b_idx) : static_cast<size_t>(b_idx)))
                    : blk_id;
                const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
                blk_flat = static_cast<uint32_t>((phys * Hkv + hkv_k) * 128 + (phys_blk & 127));
            }
            sh.m.sh_blk_flat[slot][ld_b] = (blk_id >= 0) ? blk_flat : 0xFFFFFFFFu;
        }
        blk_id   = __shfl_sync(0xffffffffu, blk_id,   lane_b0);
        blk_flat = __shfl_sync(0xffffffffu, blk_flat, lane_b0);
        const bool valid_blk = (blk_id >= 0);
        const int  src_b     = valid_blk ? 16 : 0;

        if (ld_l16 < 4) {
            const int kp = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
            sh.m.sh_kpos[slot][ld_b * 4 + ld_l16] = (kp < max_causal_len) ? kp : -1;
        }
        const float* sc_base = KV_pages_sc + static_cast<size_t>(blk_flat) * 8;
        if (ld_l16 == 0) {
            const uint32_t s_ksc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.m.sh_ksc[slot][ld_b * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(s_ksc), "l"(sc_base), "r"(src_b));
        } else if (ld_l16 == 1) {
            const uint32_t s_vsc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.m.sh_vsc[slot][ld_b * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(s_vsc), "l"(sc_base + 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Double-buffered k_reg[4] + v_reg_buf[4] for !EMIT_FP8 (100% K & V overlap, 0B spills!);
    // single-buffered for EMIT_FP8 so extra fp8 pointer/scale args fit <=96 regs with 0B spills!
    constexpr bool DBUF_KV = !EMIT_FP8;
    uint64_t k_reg[4];
    uint64_t v_reg_buf[DBUF_KV ? 4 : 1];
    auto load_k_regs = [&](int slot) {
        const int g_k  = lane >> 2; // 0..7 (8 K-tokens per warp = 2 blocks)
        const int tl_k = lane & 3;  // 0..3 (4 x 32B = 128B per K-token)
        const uint32_t bf = sh.m.sh_blk_flat[slot][warp * 2 + (g_k >> 2)];
        if (bf != 0xFFFFFFFFu) {
            const uint32_t* p = KV_pages_k4v4 + static_cast<size_t>(bf) * 256 + (g_k & 3) * 32 + tl_k * 8;
            qsa_k4v4_detail::ldg256_u64x4(p, k_reg);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) k_reg[i] = 0ULL;
        }
    };
    auto load_v_regs = [&](int slot) {
        const int g_v  = lane >> 2; // 0..7 ((g_v&4) -> bf0/bf1, (g_v&3) -> tok 0..3)
        const int tl_v = lane & 3;  // 0..3 (block index within half)
        const uint32_t bf = sh.m.sh_blk_flat[slot][(g_v & 4) + tl_v];
        if constexpr (DBUF_KV) {
            if (bf != 0xFFFFFFFFu) {
                const uint32_t* p = KV_pages_k4v4 + static_cast<size_t>(bf) * 256 + 128 + (g_v & 3) * 32 + warp * 8;
                qsa_k4v4_detail::ldg256_u64x4(p, v_reg_buf);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) v_reg_buf[i] = 0ULL;
            }
        } else {
            if (bf != 0xFFFFFFFFu) {
                const uint32_t* p = KV_pages_k4v4 + static_cast<size_t>(bf) * 256 + 128 + (g_v & 3) * 32 + warp * 8;
                qsa_k4v4_detail::ldg256_u64x4(p, k_reg);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) k_reg[i] = 0ULL;
            }
        }
    };

    if (n_tiles > 0) {
        prepare_meta(0, 0);
        __syncthreads();
        load_k_regs(0);
    }

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;

        // Pre-issue 1x LDG.256 V_u4[cur] BEFORE Q@K^T when DBUF_KV -> overlapped across Q@K^T + Softmax!
        if constexpr (DBUF_KV) load_v_regs(cur);

        // 2) Full-D INT8 Q @ K^T: ldmatrix.x4(sh_Q) x direct-register k_reg (ZERO sh_K4!)
        {
            const int a_row_off = lane & 15;
            const int a_row_sw  = a_row_off & 7;
            const int a_c4_off  = lane >> 4;
            int s_acc[Q_M_TILES][4];
            #pragma unroll
            for (int qp = 0; qp < Q_M_TILES; ++qp) {
                s_acc[qp][0] = 0; s_acc[qp][1] = 0;
                s_acc[qp][2] = 0; s_acc[qp][3] = 0;
            }
            #pragma unroll
            for (int k2 = 0; k2 < 4; ++k2) {
                uint32_t kw_lo, kw_hi;
                qsa_k4v4_detail::u64_to_u32x2(k_reg[k2], kw_lo, kw_hi);
                {
                    const int ks = k2 * 2;
                    const uint32_t b0 = kw_lo & 0x0F0F0F0Fu;
                    const uint32_t b1 = (kw_lo >> 4) & 0x0F0F0F0Fu;
                    #pragma unroll
                    for (int qp = 0; qp < Q_M_TILES; ++qp) {
                        uint32_t a[4];
                        qsa_k4v4_detail::ldmatrix_x4(a, &sh.m.sh_Q[qp * 16 + a_row_off][((ks * 2 + a_c4_off) ^ a_row_sw) * 4]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+r"(s_acc[qp][0]), "+r"(s_acc[qp][1]), "+r"(s_acc[qp][2]), "+r"(s_acc[qp][3])
                            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
                    }
                }
                {
                    const int ks = k2 * 2 + 1;
                    const uint32_t b0 = kw_hi & 0x0F0F0F0Fu;
                    const uint32_t b1 = (kw_hi >> 4) & 0x0F0F0F0Fu;
                    #pragma unroll
                    for (int qp = 0; qp < Q_M_TILES; ++qp) {
                        uint32_t a[4];
                        qsa_k4v4_detail::ldmatrix_x4(a, &sh.m.sh_Q[qp * 16 + a_row_off][((ks * 2 + a_c4_off) ^ a_row_sw) * 4]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+r"(s_acc[qp][0]), "+r"(s_acc[qp][1]), "+r"(s_acc[qp][2]), "+r"(s_acc[qp][3])
                            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
                    }
                }
                if constexpr (G <= 2) {
                    if (k2 == 1) __syncwarp();
                }
            }
            const int g_s      = lane >> 2;
            const int tl_s     = lane & 3;
            const int s_wr_col = (warp * 4 + tl_s) ^ ((g_s & 3) << 2);
            if constexpr (G == 1) {
                sh.m.sh_S[0][g_s][s_wr_col] = make_int2(s_acc[0][0], s_acc[0][1]);
            } else {
                #pragma unroll
                for (int qp = 0; qp < Q_M_TILES; ++qp) {
                    sh.m.sh_S[qp * 2 + 0][g_s][s_wr_col] = make_int2(s_acc[qp][0], s_acc[qp][1]);
                    sh.m.sh_S[qp * 2 + 1][g_s][s_wr_col] = make_int2(s_acc[qp][2], s_acc[qp][3]);
                }
            }
        }

        // If !DBUF_KV (G==4), reuse k_reg for V_u4[cur] right after Q@K^T -> overlapped across Barrier #1 + Softmax!
        if constexpr (!DBUF_KV) load_v_regs(cur);

        // Barrier #1 of 2: sh_S + async sh_ksc[cur]/sh_vsc[cur] ready
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        // 3) Online Softmax + 2-shfl u8 P*V_sc quant + exact `-8*sum(q)` & `-8*sum(pw)` offset-8 biases!
        {
            const int    sm_h     = tid >> 4;
            const int    sm_l16   = tid & 15;
            const int    s_rd_col = sm_l16 ^ ((sm_h & 3) << 2);
            const int2   kp2      = *reinterpret_cast<const int2*>(&sh.m.sh_kpos[cur][sm_l16 * 2]);
            const float2 ksc2     = *reinterpret_cast<const float2*>(&sh.m.sh_ksc[cur][sm_l16 * 2]);
            const float2 vsc2     = *reinterpret_cast<const float2*>(&sh.m.sh_vsc[cur][sm_l16 * 2]);

            #pragma unroll 1
            for (int q = 0; q < G; ++q) {
                const int     qpos  = sh.m.sh_qpos[q];
                const float   qsc   = sh.m.sh_qsc[q][sm_h];
                const int32_t qbias = sh.m.sh_qbias[q][sm_h];
                const int2    dd    = sh.m.sh_S[q][sm_h][s_rd_col];
                const bool    ok0   = (kp2.x >= 0) && (kp2.x <= qpos);
                const bool    ok1   = (kp2.y >= 0) && (kp2.y <= qpos);
                const float   v0    = ok0 ? (static_cast<float>(dd.x - qbias) * (qsc * ksc2.x)) : -1e30f;
                const float   v1    = ok1 ? (static_cast<float>(dd.y - qbias) * (qsc * ksc2.y)) : -1e30f;

                float tmax = fmaxf(v0, v1);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
                const float old_m = sh.m.sh_m[q][sm_h];
                const float new_m = fmaxf(old_m, tmax);

                const float p0 = ok0 ? qsa_k4v4_detail::ex2_approx(v0 - new_m) : 0.0f;
                const float p1 = ok1 ? qsa_k4v4_detail::ex2_approx(v1 - new_m) : 0.0f;

                const float pw0 = ok0 ? (p0 * vsc2.x) : 0.0f;
                const float pw1 = ok1 ? (p1 * vsc2.y) : 0.0f;
                float psum  = p0 + p1;
                float pwmax = fmaxf(pw0, pw1);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    psum  += __shfl_xor_sync(0xffffffffu, psum,  o, 16);
                    pwmax  = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o, 16));
                }

                const float pwmax_c = fmaxf(pwmax, 1e-20f * 255.0f);
                const float pw_sc   = pwmax_c * (1.0f / 255.0f);
                const float inv_pw  = 255.0f * qsa_k4v4_detail::rcp_approx(pwmax_c);
                const uint32_t b0   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw0 * inv_pw))));
                const uint32_t b1   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw1 * inv_pw))));

                int32_t bsum = static_cast<int32_t>(b0 + b1);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, o, 16);

                const uint32_t pair = b0 | (b1 << 8);
                const uint32_t nxtp = __shfl_down_sync(0xffffffffu, pair, 1, 16);
                const uint32_t pk   = pair | (nxtp << 16);
                const uint32_t hi   = __shfl_down_sync(0xffffffffu, pk, 8, 16);
                if ((sm_l16 & 9) == 0) {
                    sh.m.sh_PW2[q][sm_h][sm_l16 >> 1] = make_uint2(pk, hi);
                }
                if (sm_l16 == 0) {
                    const float alpha = (old_m > -1e20f) ? qsa_k4v4_detail::ex2_approx(old_m - new_m) : 0.0f;
                    sh.m.sh_m[q][sm_h]      = new_m;
                    sh_l[q][sm_h]           = sh_l[q][sm_h] * alpha + psum;
                    sh.m.sh_alpha[q][sm_h]  = alpha;
                    sh.m.sh_pwsc[q][sm_h]   = pw_sc;
                    sh.m.sh_pwbias[q][sm_h] = static_cast<float>(bsum << 3) * pw_sc;
                }
            }
        }

        // Prefetch tile (ti+1) metadata + async scales BEFORE Barrier #2!
        if (ti + 1 < n_tiles) prepare_meta(nxt, ti + 1);

        // Barrier #2 of 2: sh_PW2, sh_alpha, sh_pwsc, sh_pwbias, sh_blk_flat[nxt], sh_kpos[nxt] ready!
        __syncthreads();

        // Pre-issue 1x LDG.256 K_u4[nxt] BEFORE P@V when DBUF_KV -> 100% overlapped with P@V compute!
        if constexpr (DBUF_KV) {
            if (ti + 1 < n_tiles) load_k_regs(nxt);
        }

        // 4) INT8 P @ V: Zero-SMEM 4-tok x 4-byte butterfly transpose + m16n8k32.s8.u8 (amortized across G!)
        {
            const int g_p  = lane >> 2;
            const int tl_p = lane & 3;
            const uint32_t sel1 = (g_p & 1) ? 0x3726u : 0x5140u;
            const uint32_t sel2 = (g_p & 2) ? 0x3276u : 0x5410u;
            const bool lo_half  = (g_p < 4);

            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                uint32_t wa, wb;
                if constexpr (DBUF_KV) {
                    qsa_k4v4_detail::u64_to_u32x2(v_reg_buf[dt], wa, wb);
                } else {
                    qsa_k4v4_detail::u64_to_u32x2(k_reg[dt], wa, wb);
                }
                uint32_t va0, va1, va2, va3;
                {
                    const uint32_t wa1 = __byte_perm(wa, __shfl_xor_sync(0xffffffffu, wa, 4), sel1);
                    const uint32_t ta  = __byte_perm(wa1, __shfl_xor_sync(0xffffffffu, wa1, 8), sel2);
                    const uint32_t ta_lo  = ta & 0x0F0F0F0Fu;
                    const uint32_t ta_hi  = (ta >> 4) & 0x0F0F0F0Fu;
                    const uint32_t peer_a = __shfl_xor_sync(0xffffffffu, lo_half ? ta_hi : ta_lo, 16);
                    va0 = lo_half ? ta_lo : peer_a;
                    va2 = lo_half ? peer_a : ta_hi;
                }
                {
                    const uint32_t wb1 = __byte_perm(wb, __shfl_xor_sync(0xffffffffu, wb, 4), sel1);
                    const uint32_t tb  = __byte_perm(wb1, __shfl_xor_sync(0xffffffffu, wb1, 8), sel2);
                    const uint32_t tb_lo  = tb & 0x0F0F0F0Fu;
                    const uint32_t tb_hi  = (tb >> 4) & 0x0F0F0F0Fu;
                    const uint32_t peer_b = __shfl_xor_sync(0xffffffffu, lo_half ? tb_hi : tb_lo, 16);
                    va1 = lo_half ? tb_lo : peer_b;
                    va3 = lo_half ? peer_b : tb_hi;
                }

                #pragma unroll
                for (int q = 0; q < G; ++q) {
                    const uint2  pb = sh.m.sh_PW2[q][g_p][tl_p];
                    int dv[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                        : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb.x), "r"(pb.y));
                    const float2 aq = *reinterpret_cast<const float2*>(&sh.m.sh_alpha[q][tl_p * 2]);
                    const float2 sq = *reinterpret_cast<const float2*>(&sh.m.sh_pwsc[q][tl_p * 2]);
                    const float2 bq = *reinterpret_cast<const float2*>(&sh.m.sh_pwbias[q][tl_p * 2]);
                    o_acc[q][dt][0] = fmaf(o_acc[q][dt][0], aq.x, fmaf(static_cast<float>(dv[0]), sq.x, -bq.x));
                    o_acc[q][dt][1] = fmaf(o_acc[q][dt][1], aq.y, fmaf(static_cast<float>(dv[1]), sq.y, -bq.y));
                    o_acc[q][dt][2] = fmaf(o_acc[q][dt][2], aq.x, fmaf(static_cast<float>(dv[2]), sq.x, -bq.x));
                    o_acc[q][dt][3] = fmaf(o_acc[q][dt][3], aq.y, fmaf(static_cast<float>(dv[3]), sq.y, -bq.y));
                }
                if constexpr (G <= 2) __syncwarp();
            }
            if constexpr (!DBUF_KV) {
                if (ti + 1 < n_tiles) load_k_regs(nxt);
            }
        }
    }

    // 5) Epilogue: reuse sh.sh_out[8][256] (8 KB), un-permute D (`d_in_w`), apply inverse H256 + epilogue!
    __syncthreads();
    const int t0       = sh_cfg[0];
    const int hkv      = sh_cfg[1];
    const int hq_grp   = sh_cfg[2];
    const int gqa      = sh_cfg[3];
    const int n_hq_grp = sh_cfg[4];
    const int hq_sub0  = hq_grp * 8;
    const int hq_cnt   = min(8, gqa - hq_sub0);
    const int hq_base  = hkv * gqa + hq_sub0;
    const int d_warp   = warp * 64;
    const int g_e      = lane >> 2;
    const int tl_e     = lane & 3;
    const int d_in_w   = (g_e & 1) | ((g_e & 2) << 1) | ((g_e & 4) >> 1);

    #pragma unroll
    for (int q = 0; q < G; ++q) {
        const int t_idx = t0 + q;
        if (t_idx >= T) break;

        const float inv0 = (sh_l[q][tl_e * 2 + 0] > 0.0f) ? (1.0f / sh_l[q][tl_e * 2 + 0]) : 0.0f;
        const float inv1 = (sh_l[q][tl_e * 2 + 1] > 0.0f) ? (1.0f / sh_l[q][tl_e * 2 + 1]) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d_base = d_warp + dt * 16;
            sh.sh_out[tl_e * 2 + 0][d_base + d_in_w]     = o_acc[q][dt][0] * inv0;
            sh.sh_out[tl_e * 2 + 1][d_base + d_in_w]     = o_acc[q][dt][1] * inv1;
            sh.sh_out[tl_e * 2 + 0][d_base + 8 + d_in_w] = o_acc[q][dt][2] * inv0;
            sh.sh_out[tl_e * 2 + 1][d_base + 8 + d_in_w] = o_acc[q][dt][3] * inv1;
        }
        __syncthreads();

        if constexpr (EMIT_FP8) {
            float amax = 0.0f;
            #pragma unroll 1
            for (int hp = 0; hp < 2; ++hp) {
                const int h = warp + hp * 4;
                if (h < hq_cnt) {
                    const int hq = hq_base + h;
                    float o8[8];
                    const float* rp = &sh.sh_out[h][lane * 8];
                    const float4 f0 = *reinterpret_cast<const float4*>(rp);
                    const float4 f1 = *reinterpret_cast<const float4*>(rp + 4);
                    o8[0] = f0.x; o8[1] = f0.y; o8[2] = f0.z; o8[3] = f0.w;
                    o8[4] = f1.x; o8[5] = f1.y; o8[6] = f1.z; o8[7] = f1.w;
                    qsa_k4v4_detail::wht256_warp_8(o8, lane, 1.0f);
                    const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + lane * 8;
                    if (gate != nullptr) {
                        const size_t g_off = (gate_row_stride > 0)
                            ? (static_cast<size_t>(t_idx) * gate_row_stride + static_cast<size_t>(hq) * D + lane * 8)
                            : y_off;
                        const uint4 graw = __ldg(reinterpret_cast<const uint4*>(gate + g_off));
                        const auto* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float2 gf = __bfloat1622float2(gv[p]);
                            o8[p * 2 + 0] *= (1.0f / (1.0f + __expf(-gf.x)));
                            o8[p * 2 + 1] *= (1.0f / (1.0f + __expf(-gf.y)));
                        }
                    }
                    if constexpr (ROUND_BF16) {
                        uint4 out_u4;
                        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            ob[p] = __floats2bfloat162_rn(o8[p * 2 + 0], o8[p * 2 + 1]);
                            const float2 yf = __bfloat1622float2(ob[p]);
                            o8[p * 2 + 0] = yf.x;
                            o8[p * 2 + 1] = yf.y;
                        }
                        if (Y != nullptr) *reinterpret_cast<uint4*>(Y + y_off) = out_u4;
                    } else if (Y != nullptr) {
                        uint4 out_u4;
                        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            ob[p] = __floats2bfloat162_rn(o8[p * 2 + 0], o8[p * 2 + 1]);
                        }
                        *reinterpret_cast<uint4*>(Y + y_off) = out_u4;
                    }
                    float* wp = &sh.sh_out[h][lane * 8];
                    *reinterpret_cast<float4*>(wp)     = make_float4(o8[0], o8[1], o8[2], o8[3]);
                    *reinterpret_cast<float4*>(wp + 4) = make_float4(o8[4], o8[5], o8[6], o8[7]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(o8[i]));
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            if (lane == 0) sh_amax_w[warp] = amax;
            __syncthreads();
            const float block_amax = fmaxf(fmaxf(sh_amax_w[0], sh_amax_w[1]), fmaxf(sh_amax_w[2], sh_amax_w[3]));
            const float sc     = fmaxf(block_amax / act_max, 1e-12f);
            const float inv_sc = 1.0f / sc;
            if (tid == 0 && fp8_sc_out != nullptr) {
                fp8_sc_out[(static_cast<size_t>(t_idx) * Hkv + hkv) * n_hq_grp + hq_grp] = sc;
            }
            if (fp8_out != nullptr) {
                #pragma unroll 1
                for (int hp = 0; hp < 2; ++hp) {
                    const int h = warp + hp * 4;
                    if (h < hq_cnt) {
                        const int hq = hq_base + h;
                        const float* rp = &sh.sh_out[h][lane * 8];
                        const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + lane * 8;
                        const uint16_t e0 = qsa_k4v4_detail::f32x2_to_e4m3x2_u16(rp[0] * inv_sc, rp[1] * inv_sc);
                        const uint16_t e1 = qsa_k4v4_detail::f32x2_to_e4m3x2_u16(rp[2] * inv_sc, rp[3] * inv_sc);
                        const uint16_t e2 = qsa_k4v4_detail::f32x2_to_e4m3x2_u16(rp[4] * inv_sc, rp[5] * inv_sc);
                        const uint16_t e3 = qsa_k4v4_detail::f32x2_to_e4m3x2_u16(rp[6] * inv_sc, rp[7] * inv_sc);
                        *reinterpret_cast<uint2*>(fp8_out + y_off) = make_uint2(
                            static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16),
                            static_cast<uint32_t>(e2) | (static_cast<uint32_t>(e3) << 16));
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (int hp = 0; hp < 2; ++hp) {
                const int h = warp + hp * 4;
                if (h < hq_cnt) {
                    const int hq = hq_base + h;
                    float o8[8];
                    const float* rp = &sh.sh_out[h][lane * 8];
                    const float4 f0 = *reinterpret_cast<const float4*>(rp);
                    const float4 f1 = *reinterpret_cast<const float4*>(rp + 4);
                    o8[0] = f0.x; o8[1] = f0.y; o8[2] = f0.z; o8[3] = f0.w;
                    o8[4] = f1.x; o8[5] = f1.y; o8[6] = f1.z; o8[7] = f1.w;
                    if constexpr (EMIT_MXF4_1T) {
                        qsa_k4v4_detail::wht256_warp_8(o8, lane, 1.0f);
                        const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + lane * 8;
                        if (gate != nullptr) {
                            const size_t g_off = (gate_row_stride > 0)
                                ? (static_cast<size_t>(t_idx) * gate_row_stride + static_cast<size_t>(hq) * D + lane * 8)
                                : y_off;
                            const uint4 graw = __ldg(reinterpret_cast<const uint4*>(gate + g_off));
                            const auto* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const float2 gf = __bfloat1622float2(gv[p]);
                                o8[p * 2 + 0] *= (1.0f / (1.0f + __expf(-gf.x)));
                                o8[p * 2 + 1] *= (1.0f / (1.0f + __expf(-gf.y)));
                            }
                        }
                        if constexpr (ROUND_BF16) {
                            uint4 out_u4;
                            auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                ob[p] = __floats2bfloat162_rn(o8[p * 2 + 0], o8[p * 2 + 1]);
                                const float2 yf = __bfloat1622float2(ob[p]);
                                o8[p * 2 + 0] = yf.x;
                                o8[p * 2 + 1] = yf.y;
                            }
                            if (Y != nullptr) *reinterpret_cast<uint4*>(Y + y_off) = out_u4;
                        } else if (Y != nullptr) {
                            uint4 out_u4;
                            auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                ob[p] = __floats2bfloat162_rn(o8[p * 2 + 0], o8[p * 2 + 1]);
                            }
                            *reinterpret_cast<uint4*>(Y + y_off) = out_u4;
                        }
                        const size_t row_gid_base = (static_cast<size_t>(t_idx) * Hq + hq) * (D >> 4);
                        qsa_k4v4_detail::emit_mxf4_g16_warp_8(o8, lane, row_gid_base, X_mxf4_q4, X_mxf4_s1);
                    } else {
                        qsa_k4v4_detail::k4v4_epilogue_warp_8<D, FUSE_H64_ROT>(
                            o8, 1.0f, gate, gate_row_stride, Y, t_idx, hq, Hq, lane);
                    }
                }
            }
        }
        if (q + 1 < G) __syncthreads();
    }
}

template <
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true,
    bool EMIT_FP8 = false
>
__global__ void __launch_bounds__(128, 5) qsa_flash_sparse_k4v4_y3_g2_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    uint32_t* __restrict__ X_mxf4_q4 = nullptr,
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr,
    uint8_t*  __restrict__ fp8_out = nullptr,
    float*    __restrict__ fp8_sc_out = nullptr,
    float act_max = 7.0f
) {
    qsa_flash_sparse_k4v4_y3_impl<2, D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, EMIT_FP8>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
        fp8_out, fp8_sc_out, act_max);
}

template <
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true,
    bool EMIT_FP8 = false
>
__global__ void __launch_bounds__(128, 4) qsa_flash_sparse_k4v4_y3_g4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    uint32_t* __restrict__ X_mxf4_q4 = nullptr,
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr,
    uint8_t*  __restrict__ fp8_out = nullptr,
    float*    __restrict__ fp8_sc_out = nullptr,
    float act_max = 7.0f
) {
    qsa_flash_sparse_k4v4_y3_impl<4, D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, EMIT_FP8>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
        fp8_out, fp8_sc_out, act_max);
}

template <
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true,
    bool EMIT_FP8 = false
>
__global__ void __launch_bounds__(128, 5) qsa_flash_sparse_k4v4_y3_g1_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    uint32_t* __restrict__ X_mxf4_q4 = nullptr,
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr,
    uint8_t*  __restrict__ fp8_out = nullptr,
    float*    __restrict__ fp8_sc_out = nullptr,
    float act_max = 7.0f
) {
    qsa_flash_sparse_k4v4_y3_impl<1, D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, EMIT_FP8>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
        fp8_out, fp8_sc_out, act_max);
}

template <int D = 256, bool FUSE_H64_ROT = true, bool EMIT_MXF4_1T = false, bool ROUND_BF16 = true>
inline void launch_qsa_flash_sparse_k4v4_prefill(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k4v4,
    const float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv, float scale,
    int idx_group = 4,
    cudaStream_t stream = nullptr,
    const int32_t* blk_phys_slots = nullptr,
    uint32_t* X_mxf4_q4 = nullptr,
    uint8_t*  X_mxf4_s1 = nullptr,
    uint8_t*  fp8_out = nullptr,
    float*    fp8_sc_out = nullptr,
    float     act_max = 7.0f
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) / 8;
    const bool emit_fp8 = (!FUSE_H64_ROT && !EMIT_MXF4_1T && fp8_out != nullptr && fp8_sc_out != nullptr);
    const bool use_z1  = (D == 256) && (optc_qsa_k4v4_prefill_z1() || EMIT_MXF4_1T || emit_fp8);
    if (use_z1) {
        if (idx_group == 4) {
            const int n_t = (T + 3) / 4;
            dim3 grid(n_t * n_hq_grp, Hkv, 1);
            if (emit_fp8) {
                qsa_flash_sparse_k4v4_y3_g4_kernel<D, false, false, ROUND_BF16, true><<<grid, 128, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
                    fp8_out, fp8_sc_out, act_max);
            } else {
                qsa_flash_sparse_k4v4_y3_g4_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, false><<<grid, 128, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
            }
            return;
        } else if (idx_group == 2) {
            const int n_t = (T + 1) / 2;
            dim3 grid(n_t * n_hq_grp, Hkv, 1);
            if (emit_fp8) {
                qsa_flash_sparse_k4v4_y3_g2_kernel<D, false, false, ROUND_BF16, true><<<grid, 128, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
                    fp8_out, fp8_sc_out, act_max);
            } else {
                qsa_flash_sparse_k4v4_y3_g2_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, false><<<grid, 128, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
            }
            return;
        } else if (EMIT_MXF4_1T || emit_fp8) {
            dim3 grid(T * n_hq_grp, Hkv, 1);
            if (emit_fp8) {
                qsa_flash_sparse_k4v4_y3_g1_kernel<D, false, false, ROUND_BF16, true><<<grid, 128, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1,
                    fp8_out, fp8_sc_out, act_max);
            } else {
                qsa_flash_sparse_k4v4_y3_g1_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16, false><<<grid, 128, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
            }
            return;
        }
    }
    const bool use_s3  = (optc_qsa_k4v4_s3_mode() != 0);
    if (idx_group == 4) {
        const int n_t = (T + 3) / 4;
        dim3 grid(n_t * n_hq_grp, Hkv, 1);
        if (use_s3) {
            qsa_flash_sparse_k4v4_s3_g4_kernel<D, FUSE_H64_ROT, true, 2><<<grid, 256, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                T, Hq, Hkv, scale, blk_phys_slots);
        } else {
            qsa_flash_sparse_k4v4_g4_kernel<D, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                T, Hq, Hkv, scale, blk_phys_slots);
        }
    } else if (idx_group == 2) {
        const int n_t = (T + 1) / 2;
        dim3 grid(n_t * n_hq_grp, Hkv, 1);
        if (use_s3) {
            qsa_flash_sparse_k4v4_s3_g2_kernel<D, FUSE_H64_ROT, true, 3><<<grid, 256, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                T, Hq, Hkv, scale, blk_phys_slots);
        } else {
            qsa_flash_sparse_k4v4_g2_kernel<D, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                T, Hq, Hkv, scale, blk_phys_slots);
        }
    } else {
        dim3 grid(T * n_hq_grp, Hkv, 1);
        if (use_s3) {
            qsa_flash_sparse_k4v4_s3_g1_kernel<D, FUSE_H64_ROT, true, 3><<<grid, 256, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                T, Hq, Hkv, scale, blk_phys_slots);
        } else {
            qsa_flash_sparse_k4v4_g1_kernel<D, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                T, Hq, Hkv, scale, blk_phys_slots);
        }
    }
}

// ============================================================================
// 4) Wave R2 Split-K (S=42) FlashDecode K4V4 + 4-Warp Vectorized Reduce-Gate
//    - Pre-issues ALL 1024 B (K4 + V4 + scales) in ONE parallel HBM burst to hide memory latency at T=1..16!
//    - Native __dp4a for Q@K^T (exact q_bias) + zero-cost V offset-8 bias folded into rescale FMA!
//    - 4-warp Reduce-Gate applies inverse H256 (+ gate + optional H64, or simplified (H4 x I_64) when gate==nullptr)!
//    - 100% CUDA-Graphable (`10x Graph diff_bits == 0`), 0B spills!
// ============================================================================
template <int D = 256, int S_SPLITS = kQsaK4V4FlashSplits>
__global__ void qsa_flash_split_gqa_k4v4_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [T, Hq, D]
    const uint32_t* __restrict__ KV_pages_k4v4,   // [P, Hkv, 128, 256] u32 (1024 B / 4-tok block)
    const float* __restrict__ KV_pages_sc,        // [P, Hkv, 128, 8] FP32 (K_sc[0..3], V_sc[0..3])
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [T]
    const int32_t* __restrict__ sparse_blocks,    // optional [T, n_blocks]; nullptr = dense!
    int n_sparse_blocks,
    float* __restrict__ part_m,                   // [T, Hq, S_SPLITS]
    float* __restrict__ part_l,                   // [T, Hq, S_SPLITS]
    float* __restrict__ part_o,                   // [T, Hq, S_SPLITS, D]
    int T, int Hq, int Hkv,
    float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    static_assert(D == 256, "qsa_flash_split_gqa_k4v4_kernel requires D == 256");
    const int sp   = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int t    = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa  = Hq / Hkv;
    const int hq   = hkv * gqa + warp;
    if (t >= T || warp >= gqa) return;

    const int causal_len  = __ldg(pos_ids + t) + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks  = (causal_len > 0)
        ? (use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2))
        : 0;

    const int b_chunk   = (total_blks + S_SPLITS - 1) / S_SPLITS;
    const int blk_beg   = sp * b_chunk;
    const int blk_end   = min(blk_beg + b_chunk, total_blks);
    const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS + sp;

    if (blk_beg >= blk_end) {
        if (lane == 0) {
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        return;
    }

    const uint4 qraw = *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8);
    const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    float qf[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(qv[p]);
        qf[p * 2 + 0] = f.x;
        qf[p * 2 + 1] = f.y;
    }
    qsa_k4v4_detail::wht256_warp_8(qf, lane);

    float qamax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qamax = fmaxf(qamax, fabsf(qf[i]));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));

    const float q_sc        = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
    const float q_inv       = 1.0f / q_sc;
    const float q_sc_scaled = q_sc * scale;

    const int i0 = max(-127, min(127, __float2int_rn(qf[0] * q_inv)));
    const int i1 = max(-127, min(127, __float2int_rn(qf[1] * q_inv)));
    const int i2 = max(-127, min(127, __float2int_rn(qf[2] * q_inv)));
    const int i3 = max(-127, min(127, __float2int_rn(qf[3] * q_inv)));
    const int i4 = max(-127, min(127, __float2int_rn(qf[4] * q_inv)));
    const int i5 = max(-127, min(127, __float2int_rn(qf[5] * q_inv)));
    const int i6 = max(-127, min(127, __float2int_rn(qf[6] * q_inv)));
    const int i7 = max(-127, min(127, __float2int_rn(qf[7] * q_inv)));

    const int32_t q8_a = static_cast<int32_t>((i0 & 0xFF) | ((i4 & 0xFF) << 8) | ((i1 & 0xFF) << 16) | ((i5 & 0xFF) << 24));
    const int32_t q8_b = static_cast<int32_t>((i2 & 0xFF) | ((i6 & 0xFF) << 8) | ((i3 & 0xFF) << 16) | ((i7 & 0xFF) << 24));

    int32_t q_sum = (i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) q_sum += __shfl_xor_sync(0xffffffffu, q_sum, o);
    const int32_t q_bias = q_sum << 3;

    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i = -1e30f;
    float l_i = 0.0f;
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int blk_id = use_sparse ? __ldg(sblk_row + bi) : bi;
        if (blk_id < 0) continue;
        const int kv_base_pos = blk_id << 2;
        if (kv_base_pos >= causal_len) continue;

        const int phys_blk = (blk_phys_slots != nullptr)
            ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t) * n_sparse_blocks + bi) : static_cast<size_t>(bi)))
            : blk_id;
        const int page_id     = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
        const int blk_in_page = phys_blk & 127;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
        const uint32_t* blk_u32 = KV_pages_k4v4 + blk_idx * 256;
        const float* sc_ptr     = KV_pages_sc + blk_idx * 8;
        const float4 k_sc4      = __ldg(reinterpret_cast<const float4*>(sc_ptr));
        const float4 v_sc4      = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));

        // Pre-issue V4 loads in parallel with K4 loads (single 1 KB DRAM burst -> hides V latency at T=1!)
        const uint32_t v0 = __ldg(blk_u32 + 128 + lane);
        const uint32_t v1 = __ldg(blk_u32 + 160 + lane);
        const uint32_t v2 = __ldg(blk_u32 + 192 + lane);
        const uint32_t v3 = __ldg(blk_u32 + 224 + lane);

        float w0, w1, w2, w3;
        float m_new, exp_old;

        if (kv_base_pos + 3 < causal_len) {
            const uint32_t k0 = __ldg(blk_u32 +  0 + lane);
            const uint32_t k1 = __ldg(blk_u32 + 32 + lane);
            const uint32_t k2 = __ldg(blk_u32 + 64 + lane);
            const uint32_t k3 = __ldg(blk_u32 + 96 + lane);

            int32_t id0 = __dp4a(q8_b, static_cast<int32_t>((k0 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k0 & 0x0F0F0F0Fu), 0));
            int32_t id1 = __dp4a(q8_b, static_cast<int32_t>((k1 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k1 & 0x0F0F0F0Fu), 0));
            int32_t id2 = __dp4a(q8_b, static_cast<int32_t>((k2 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k2 & 0x0F0F0F0Fu), 0));
            int32_t id3 = __dp4a(q8_b, static_cast<int32_t>((k3 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k3 & 0x0F0F0F0Fu), 0));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                id0 += __shfl_xor_sync(0xffffffffu, id0, o);
                id1 += __shfl_xor_sync(0xffffffffu, id1, o);
                id2 += __shfl_xor_sync(0xffffffffu, id2, o);
                id3 += __shfl_xor_sync(0xffffffffu, id3, o);
            }
            const float d0 = static_cast<float>(id0 - q_bias) * (q_sc_scaled * k_sc4.x);
            const float d1 = static_cast<float>(id1 - q_bias) * (q_sc_scaled * k_sc4.y);
            const float d2 = static_cast<float>(id2 - q_bias) * (q_sc_scaled * k_sc4.z);
            const float d3 = static_cast<float>(id3 - q_bias) * (q_sc_scaled * k_sc4.w);

            const float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
            m_new   = fmaxf(m_i, m_blk);
            exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            w0 = __expf(d0 - m_new);
            w1 = __expf(d1 - m_new);
            w2 = __expf(d2 - m_new);
            w3 = __expf(d3 - m_new);
        } else {
            const float ksc[4] = {k_sc4.x, k_sc4.y, k_sc4.z, k_sc4.w};
            float d4[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (kv_base_pos + j < causal_len) {
                    const uint32_t kj = __ldg(blk_u32 + j * 32 + lane);
                    int32_t idot = __dp4a(q8_b, static_cast<int32_t>((kj >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(kj & 0x0F0F0F0Fu), 0));
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, o);
                    d4[j] = static_cast<float>(idot - q_bias) * (q_sc_scaled * ksc[j]);
                } else {
                    d4[j] = -1e30f;
                }
            }
            const float m_blk = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
            m_new   = fmaxf(m_i, m_blk);
            exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            w0 = (kv_base_pos + 0 < causal_len) ? __expf(d4[0] - m_new) : 0.0f;
            w1 = (kv_base_pos + 1 < causal_len) ? __expf(d4[1] - m_new) : 0.0f;
            w2 = (kv_base_pos + 2 < causal_len) ? __expf(d4[2] - m_new) : 0.0f;
            w3 = (kv_base_pos + 3 < causal_len) ? __expf(d4[3] - m_new) : 0.0f;
        }

        const float we0 = w0 * v_sc4.x;
        const float we1 = w1 * v_sc4.y;
        const float we2 = w2 * v_sc4.z;
        const float we3 = w3 * v_sc4.w;

        const float bias_blk = -8.0f * ((we0 + we1) + (we2 + we3));
        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] = fmaf(o8[i], exp_old, bias_blk);

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            constexpr int sh_tbl[8] = {0, 16, 4, 20, 8, 24, 12, 28};
            const int sh = sh_tbl[p];
            float acc = fmaf(we0, static_cast<float>((v0 >> sh) & 0xFu), o8[p]);
            acc       = fmaf(we1, static_cast<float>((v1 >> sh) & 0xFu), acc);
            acc       = fmaf(we2, static_cast<float>((v2 >> sh) & 0xFu), acc);
            o8[p]     = fmaf(we3, static_cast<float>((v3 >> sh) & 0xFu), acc);
        }

        l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
        m_i = m_new;
    }

    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
    reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
}

// ============================================================================
// 4b) Wave U2 Tensor-Core Split-K FlashDecode K4V4 (`qsa_flash_split_gqa_k4v4_u2_kernel`)
//   - Toggle: `OPTC_QSA_K4V4_DEC_U2` (default ON=1; set 0 for exact legacy scalar A/B)
//   - Overlapped `cp.async.ca.shared.global.L2::256B` 16-block (64-tok) double-buffered K4+V4 tiles
//   - INT8 TC `mma.m16n8k32.s8.s8` Q@K^T (exact integer dot product) + `ex2_approx` online softmax
//   - FP16 TC `mma.m16n8k16.f32.f16.f16.f32` P@V with 3-op `PRMT` + `LOP3(0x64006400)` + `HSUB2(0x64086408)`
//     zero-bank-conflict register V unpack and per-32-key dynamic rescaling -> cos >= 0.9999999, 0B spills!
//   - Wave-balanced `S_splits(T)` schedule -> -54% to -65% Cold-L2 across T=1..16 (64K..1M)!
// ============================================================================
#ifndef OPTC_QSA_K4V4_DEC_U2_TOGGLE_DEFINED
#define OPTC_QSA_K4V4_DEC_U2_TOGGLE_DEFINED
inline bool& optc_qsa_k4v4_dec_u2_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_QSA_K4V4_DEC_U2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_qsa_k4v4_dec_u2() noexcept { return optc_qsa_k4v4_dec_u2_state(); }
inline void optc_set_qsa_k4v4_dec_u2(bool en) noexcept { optc_qsa_k4v4_dec_u2_state() = en; }
#endif

namespace qsa_k4v4_detail {

// 3-op Blackwell PRMT + LOP3 + HSUB2: unpacks 1 nibble from 2 consecutive KV tokens into exact half2(u-8) in [-7,+7]
//   sel01  = byte_i | ((byte_i + 4u) << 8)  (places byte_i(w0) in byte 0, byte_i(w1) in byte 2)
//   nib_hi = (g_p & 2) << 1                 (0 or 4)
__device__ __forceinline__ uint32_t unpack2_s4_prmt_f16x2(
    uint32_t w0, uint32_t w1, uint32_t sel01, uint32_t nib_hi
) {
    const uint32_t p01 = __byte_perm(w0, w1, sel01);
    const uint32_t raw = ((p01 >> nib_hi) & 0x000F000Fu) | 0x64006400u;
    const uint32_t sub = 0x64086408u; // half2(1032.0, 1032.0) -> exact (1024 + u) - 1032 == u - 8!
    const __half2 a = *reinterpret_cast<const __half2*>(&raw);
    const __half2 b = *reinterpret_cast<const __half2*>(&sub);
    const __half2 c = __hsub2(a, b);
    return *reinterpret_cast<const uint32_t*>(&c);
}

} // namespace qsa_k4v4_detail

template <int D = 256, bool DOUBLE_BUF_V = true, int MIN_CTAS = 3>
__global__ void __launch_bounds__(256, MIN_CTAS) qsa_flash_split_gqa_k4v4_u2_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [T, Hq, D]
    const uint32_t* __restrict__ KV_pages_k4v4,   // [P, Hkv, 128, 256] u32
    const float* __restrict__ KV_pages_sc,        // [P, Hkv, 128, 8] FP32
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [T]
    const int32_t* __restrict__ sparse_blocks,    // optional [T, n_blocks]; nullptr = dense!
    int n_sparse_blocks,
    float* __restrict__ part_m,                   // [T, Hq, S_splits]
    float* __restrict__ part_l,                   // [T, Hq, S_splits]
    float* __restrict__ part_o,                   // [T, Hq, S_splits, D]
    int T, int Hq, int Hkv,
    float scale,
    const int32_t* __restrict__ blk_phys_slots,
    int S_splits
) {
    static_assert(D == 256, "qsa_flash_split_gqa_k4v4_u2_kernel requires D == 256");
    constexpr float kLog2e = 1.44269504088896340736f;
    constexpr float kLn2   = 0.69314718055994530942f;
    constexpr int V_STAGES = DOUBLE_BUF_V ? 2 : 1;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int sp       = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int hq_grp   = (n_hq_grp == 1) ? 0     : (lin_x - sp * n_hq_grp);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int t        = static_cast<int>(blockIdx.z);
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    if (t >= T || hkv >= Hkv) return;

    const int hq_sub0  = hq_grp * 8;
    const int hq_cnt   = min(8, gqa - hq_sub0);
    if (hq_cnt <= 0) return;
    const int hq_base  = hkv * gqa + hq_sub0;

    const int causal_len  = __ldg(pos_ids + t) + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks  = (causal_len > 0) ? (use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2)) : 0;

    const int b_chunk = (total_blks + S_splits - 1) / S_splits;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);

    if (blk_beg >= blk_end) {
        if (warp < hq_cnt && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + (hq_base + warp)) * S_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        return;
    }

    __shared__ alignas(16) uint32_t sh_Q[16][64];
    __shared__ alignas(16) uint32_t sh_K4[64][32];
    __shared__ alignas(16) uint32_t sh_V4[V_STAGES][64][32];
    __shared__ alignas(16) uint32_t sh_PF16[2][8][16];
    __shared__ alignas(16) float    sh_ksc[2][64];
    __shared__ alignas(16) float    sh_vsc[2][64];
    __shared__ alignas(16) int32_t  sh_kpos[2][64];
    __shared__ uint32_t             sh_blk_flat[2][16];
    __shared__ float                sh_qsc[8];
    __shared__ int32_t              sh_qbias[8];
    __shared__ float                sh_m[8];
    __shared__ float                sh_l[8];
    __shared__ alignas(8) float     sh_alpha[8];
    __shared__ alignas(8) float     sh_pwsc[2][8];

    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;

    auto issue_kv_and_meta = [&](int slot, int bi0) {
        const int ld_b    = tid >> 4;
        const int ld_l16  = tid & 15;
        const int lane_b0 = lane & 16;
        const int bi      = bi0 + ld_b;
        int blk_id = -1;
        uint32_t blk_flat = 0u;
        if (ld_l16 == 0) {
            if (bi < blk_end) {
                const int cand = use_sparse ? __ldg(sblk_row + bi) : bi;
                if (cand >= 0 && (cand << 2) < causal_len) blk_id = cand;
            }
            if (blk_id >= 0) {
                const int phys_blk = (blk_phys_slots != nullptr)
                    ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t) * n_sparse_blocks + bi) : static_cast<size_t>(bi)))
                    : blk_id;
                const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
                blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
            }
            if constexpr (!DOUBLE_BUF_V) {
                sh_blk_flat[slot][ld_b] = (blk_id >= 0) ? blk_flat : 0xFFFFFFFFu;
            }
        }
        blk_id   = __shfl_sync(0xffffffffu, blk_id,   lane_b0);
        blk_flat = __shfl_sync(0xffffffffu, blk_flat, lane_b0);
        const bool valid_blk = (blk_id >= 0);
        const int  src_b     = valid_blk ? 16 : 0;

        if (ld_l16 < 4) {
            const int kp = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
            sh_kpos[slot][ld_b * 4 + ld_l16] = (kp < causal_len) ? kp : -1;
        }
        const float* sc_base = KV_pages_sc + static_cast<size_t>(blk_flat) * 8;
        if (ld_l16 == 0) {
            const uint32_t s_ksc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_ksc[slot][ld_b * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_ksc), "l"(sc_base), "r"(src_b));
        } else if (ld_l16 == 1) {
            const uint32_t s_vsc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_vsc[slot][ld_b * 4]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_vsc), "l"(sc_base + 4), "r"(src_b));
        }
        const uint32_t* src_blk = KV_pages_k4v4 + static_cast<size_t>(blk_flat) * 256;
        const int tok_lo = ld_l16 >> 3;
        const int c4     = ld_l16 & 7;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tok   = p * 2 + tok_lo;
            const int r     = ld_b * 4 + tok;
            const int c4_sw = c4 ^ (r & 7);
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K4[r][c4_sw * 4]));
            asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                         :: "r"(sk), "l"(src_blk + tok * 32 + c4 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");

        if constexpr (DOUBLE_BUF_V) {
            const int c4_vsw = c4 ^ (ld_b & 7);
            const uint32_t* src_v = src_blk + 128;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int tok = p * 2 + tok_lo;
                const int r   = ld_b * 4 + tok;
                const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V4[slot][r][c4_vsw * 4]));
                asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                             :: "r"(sv), "l"(src_v + tok * 32 + c4 * 4), "r"(src_b));
            }
            asm volatile("cp.async.commit_group;\n");
        }
    };

    // Issue tile 0 immediately BEFORE Q WHT256 + quantize!
    issue_kv_and_meta(0, blk_beg);

    // 1) Load Q, apply in-warp H256, quantize to symmetric s8 -> XOR-swizzled sh_Q
    {
        const int qh    = warp;
        const int c4    = lane >> 1;
        const int half  = lane & 1;
        const int c4_sw = c4 ^ qh;
        float qv[8];
        if (qh < hq_cnt) {
            const uint4 r0 = *reinterpret_cast<const uint4*>(
                Q + (static_cast<size_t>(t) * Hq + (hq_base + qh)) * D + lane * 8);
            const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(b0[p]);
                qv[p * 2 + 0] = f.x;
                qv[p * 2 + 1] = f.y;
            }
            qsa_k4v4_detail::wht256_warp_8(qv, lane);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) qv[i] = 0.0f;
        }
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qv[i]));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float qsc     = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
        const float inv_qsc = 1.0f / qsc;
        const int i0 = max(-127, min(127, __float2int_rn(qv[0] * inv_qsc)));
        const int i1 = max(-127, min(127, __float2int_rn(qv[1] * inv_qsc)));
        const int i2 = max(-127, min(127, __float2int_rn(qv[2] * inv_qsc)));
        const int i3 = max(-127, min(127, __float2int_rn(qv[3] * inv_qsc)));
        const int i4 = max(-127, min(127, __float2int_rn(qv[4] * inv_qsc)));
        const int i5 = max(-127, min(127, __float2int_rn(qv[5] * inv_qsc)));
        const int i6 = max(-127, min(127, __float2int_rn(qv[6] * inv_qsc)));
        const int i7 = max(-127, min(127, __float2int_rn(qv[7] * inv_qsc)));
        const uint32_t w0 = static_cast<uint32_t>(i0 & 0xFF)
                          | (static_cast<uint32_t>(i4 & 0xFF) << 8)
                          | (static_cast<uint32_t>(i1 & 0xFF) << 16)
                          | (static_cast<uint32_t>(i5 & 0xFF) << 24);
        const uint32_t w1 = static_cast<uint32_t>(i2 & 0xFF)
                          | (static_cast<uint32_t>(i6 & 0xFF) << 8)
                          | (static_cast<uint32_t>(i3 & 0xFF) << 16)
                          | (static_cast<uint32_t>(i7 & 0xFF) << 24);
        *reinterpret_cast<uint2*>(&sh_Q[qh][c4_sw * 4 + half * 2])     = make_uint2(w0, w1);
        *reinterpret_cast<uint2*>(&sh_Q[8 + qh][c4_sw * 4 + half * 2]) = make_uint2(0u, 0u);
        int32_t qsum = (i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
        if (lane == 0) {
            sh_qsc[qh]   = qsc * (scale * kLog2e);
            sh_qbias[qh] = qsum << 3;
            sh_m[qh]     = -1e30f;
            sh_l[qh]     = 0.0f;
        }
    }

    float o_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const int n_tiles = (blk_end - blk_beg + 15) >> 4;

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        if constexpr (DOUBLE_BUF_V) { asm volatile("cp.async.wait_group 1;\n"); }
        else                        { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();

        if constexpr (!DOUBLE_BUF_V) {
            const int ld_b   = tid >> 4;
            const int ld_l16 = tid & 15;
            const uint32_t bf = sh_blk_flat[cur][ld_b];
            const bool vb     = (bf != 0xFFFFFFFFu);
            const uint32_t* src_v = KV_pages_k4v4 + static_cast<size_t>(vb ? bf : 0u) * 256 + 128;
            const int src_b   = vb ? 16 : 0;
            const int tok_lo  = ld_l16 >> 3;
            const int c4      = ld_l16 & 7;
            const int c4_vsw  = c4 ^ (ld_b & 7);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int tok = p * 2 + tok_lo;
                const int r   = ld_b * 4 + tok;
                const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V4[0][r][c4_vsw * 4]));
                asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                             :: "r"(sv), "l"(src_v + tok * 32 + c4 * 4), "r"(src_b));
            }
            asm volatile("cp.async.commit_group;\n");
        }

        // 2) Full-D INT8 Q @ K^T: 8 warps x 8 K-tokens, 8 m16n8k32.s8.s8 steps
        {
            const int g_w       = lane >> 2;
            const int tl_w      = lane & 3;
            const int word_off  = tl_w >> 1;
            const int sh4       = (tl_w & 1) << 2;
            const int k_row     = warp * 8 + g_w;
            const int a_row_off = lane & 15;
            const int a_c4_off  = lane >> 4;
            const int b_row_off = lane & 7;
            int s_acc[4] = {0, 0, 0, 0};
            #pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                const int c4_sw = ks ^ g_w;
                const uint32_t kw0 = sh_K4[k_row][c4_sw * 4 + word_off];
                const uint32_t kw1 = sh_K4[k_row][c4_sw * 4 + 2 + word_off];
                const uint32_t b0  = (kw0 >> sh4) & 0x0F0F0F0Fu;
                const uint32_t b1  = (kw1 >> sh4) & 0x0F0F0F0Fu;
                uint32_t a[4];
                qsa_k4v4_detail::ldmatrix_x4(a, &sh_Q[a_row_off][((ks * 2 + a_c4_off) ^ b_row_off) * 4]);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(s_acc[0]), "+r"(s_acc[1]), "+r"(s_acc[2]), "+r"(s_acc[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            }
            __syncwarp();
            reinterpret_cast<int2*>(&sh_K4[warp * 8][0])[(g_w ^ warp) * 4 + tl_w] = make_int2(s_acc[0], s_acc[1]);
        }
        __syncthreads();

        // 3) 1-Warp-Per-Head Online Softmax + Per-32-Key Dynamically-Scaled FP16 P*V_sc
        {
            const int    sm_wk     = lane >> 2;
            const int    tl_s      = lane & 3;
            const int    h_sw_r    = warp ^ sm_wk;
            const int    kv_half_s = lane >> 4;
            const int    loc16     = lane & 15;
            const int2   kp2       = *reinterpret_cast<const int2*>(&sh_kpos[cur][lane * 2]);
            const float2 ksc2      = *reinterpret_cast<const float2*>(&sh_ksc[cur][lane * 2]);
            const float2 vsc2      = *reinterpret_cast<const float2*>(&sh_vsc[cur][lane * 2]);
            const int2   dd        = reinterpret_cast<const int2*>(&sh_K4[sm_wk * 8][0])[h_sw_r * 4 + tl_s];
            const float   qsc2     = sh_qsc[warp];
            const int32_t qbias    = sh_qbias[warp];
            const bool    ok0      = (kp2.x >= 0);
            const bool    ok1      = (kp2.y >= 0);
            const float   v0       = ok0 ? (static_cast<float>(dd.x - qbias) * (qsc2 * ksc2.x)) : -1e30f;
            const float   v1       = ok1 ? (static_cast<float>(dd.y - qbias) * (qsc2 * ksc2.y)) : -1e30f;

            float tmax = fmaxf(v0, v1);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
            const float old_m = sh_m[warp];
            const float new_m = fmaxf(old_m, tmax);
            const float p0 = ok0 ? qsa_k4v4_detail::ex2_approx(v0 - new_m) : 0.0f;
            const float p1 = ok1 ? qsa_k4v4_detail::ex2_approx(v1 - new_m) : 0.0f;
            float psum = p0 + p1;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);

            const float pw0 = p0 * vsc2.x;
            const float pw1 = p1 * vsc2.y;
            float pwmax = fmaxf(pw0, pw1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) pwmax = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o, 16));
            const float pwmax_c = fmaxf(pwmax, 1e-30f);
            const float inv_pw  = qsa_k4v4_detail::rcp_approx(pwmax_c);
            const __half2 ph2   = __floats2half2_rn(pw0 * inv_pw, pw1 * inv_pw);
            sh_PF16[kv_half_s][warp][loc16] = *reinterpret_cast<const uint32_t*>(&ph2);

            if (lane == 0) {
                const float alpha = (old_m > -1e20f) ? qsa_k4v4_detail::ex2_approx(old_m - new_m) : 0.0f;
                sh_m[warp]       = new_m;
                sh_l[warp]       = sh_l[warp] * alpha + psum;
                sh_alpha[warp]   = alpha;
                sh_pwsc[0][warp] = pwmax_c;
            } else if (lane == 16) {
                sh_pwsc[1][warp] = pwmax_c;
            }
        }

        // Wait for V4[cur], then prefetch K4[nxt] (+ V4[nxt]) overlapped with FP16 TC P@V!
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (ti + 1 < n_tiles) issue_kv_and_meta(nxt, blk_beg + (ti + 1) * 16);

        // 4) FP16 Tensor Core P @ V with 3-op PRMT+LOP3+HSUB2 V unpack (0 bank conflicts, 0 bias sub!)
        {
            const int g_p          = lane >> 2;
            const int tl_p         = lane & 3;
            const uint32_t byte_i  = static_cast<uint32_t>(((g_p & 1) << 1) | (g_p >> 2));
            const uint32_t sel01   = byte_i | ((byte_i + 4u) << 8);
            const uint32_t nib_hi  = static_cast<uint32_t>((g_p & 2) << 1);
            const int v_slot       = DOUBLE_BUF_V ? cur : 0;

            #pragma unroll
            for (int kv_h = 0; kv_h < 2; ++kv_h) {
                const int k_base = kv_h * 32;
                const uint32_t pb0_0 = sh_PF16[kv_h][g_p][tl_p +  0];
                const uint32_t pb0_1 = sh_PF16[kv_h][g_p][tl_p +  4];
                const uint32_t pb1_0 = sh_PF16[kv_h][g_p][tl_p +  8];
                const uint32_t pb1_1 = sh_PF16[kv_h][g_p][tl_p + 12];
                const int k0 = k_base + tl_p * 2;
                const int k1 = k0 + 8;
                const int k2 = k0 + 16;
                const int k3 = k0 + 24;

                #pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
                    const int d_u32 = (warp * 32 + dt * 16) >> 3;
                    const int c4    = d_u32 >> 2;
                    const int off2  = d_u32 & 2;
                    float dv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    {
                        const int col0 = (c4 ^ ((k0 >> 2) & 7)) * 4 + off2;
                        const int col1 = (c4 ^ ((k1 >> 2) & 7)) * 4 + off2;
                        const uint2 v00 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k0 + 0][col0]);
                        const uint2 v01 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k0 + 1][col0]);
                        const uint32_t a0 = qsa_k4v4_detail::unpack2_s4_prmt_f16x2(v00.x, v01.x, sel01, nib_hi);
                        const uint32_t a1 = qsa_k4v4_detail::unpack2_s4_prmt_f16x2(v00.y, v01.y, sel01, nib_hi);
                        const uint2 v10 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k1 + 0][col1]);
                        const uint2 v11 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k1 + 1][col1]);
                        const uint32_t a2 = qsa_k4v4_detail::unpack2_s4_prmt_f16x2(v10.x, v11.x, sel01, nib_hi);
                        const uint32_t a3 = qsa_k4v4_detail::unpack2_s4_prmt_f16x2(v10.y, v11.y, sel01, nib_hi);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+f"(dv[0]), "+f"(dv[1]), "+f"(dv[2]), "+f"(dv[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb0_0), "r"(pb0_1));
                    }
                    {
                        const int col2 = (c4 ^ ((k2 >> 2) & 7)) * 4 + off2;
                        const int col3 = (c4 ^ ((k3 >> 2) & 7)) * 4 + off2;
                        const uint2 v20 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k2 + 0][col2]);
                        const uint2 v21 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k2 + 1][col2]);
                        const uint32_t a0 = qsa_k4v4_detail::unpack2_s4_prmt_f16x2(v20.x, v21.x, sel01, nib_hi);
                        const uint32_t a1 = qsa_k4v4_detail::unpack2_s4_prmt_f16x2(v20.y, v21.y, sel01, nib_hi);
                        const uint2 v30 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k3 + 0][col3]);
                        const uint2 v31 = *reinterpret_cast<const uint2*>(&sh_V4[v_slot][k3 + 1][col3]);
                        const uint32_t a2 = qsa_k4v4_detail::unpack2_s4_prmt_f16x2(v30.x, v31.x, sel01, nib_hi);
                        const uint32_t a3 = qsa_k4v4_detail::unpack2_s4_prmt_f16x2(v30.y, v31.y, sel01, nib_hi);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+f"(dv[0]), "+f"(dv[1]), "+f"(dv[2]), "+f"(dv[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb1_0), "r"(pb1_1));
                    }
                    const float2 sq = *reinterpret_cast<const float2*>(&sh_pwsc[kv_h][tl_p * 2]);
                    if (kv_h == 0) {
                        const float2 aq = *reinterpret_cast<const float2*>(&sh_alpha[tl_p * 2]);
                        o_acc[dt][0] = fmaf(o_acc[dt][0], aq.x, dv[0] * sq.x);
                        o_acc[dt][1] = fmaf(o_acc[dt][1], aq.y, dv[1] * sq.y);
                        o_acc[dt][2] = fmaf(o_acc[dt][2], aq.x, dv[2] * sq.x);
                        o_acc[dt][3] = fmaf(o_acc[dt][3], aq.y, dv[3] * sq.y);
                    } else {
                        o_acc[dt][0] = fmaf(dv[0], sq.x, o_acc[dt][0]);
                        o_acc[dt][1] = fmaf(dv[1], sq.y, o_acc[dt][1]);
                        o_acc[dt][2] = fmaf(dv[2], sq.x, o_acc[dt][2]);
                        o_acc[dt][3] = fmaf(dv[3], sq.y, o_acc[dt][3]);
                    }
                }
            }
        }
    }

    // 5) Writeback partial m (converted to natural log), l, and coalesced float4 part_o!
    __syncthreads();
    float* sh_out    = reinterpret_cast<float*>(&sh_V4[0][0][0]);
    const int d_warp = warp * 32;
    const int g_e    = lane >> 2;
    const int tl_e   = lane & 3;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int d_base = d_warp + dt * 16;
        sh_out[(tl_e * 2 + 0) * 256 + d_base + g_e]     = o_acc[dt][0];
        sh_out[(tl_e * 2 + 1) * 256 + d_base + g_e]     = o_acc[dt][1];
        sh_out[(tl_e * 2 + 0) * 256 + d_base + g_e + 8] = o_acc[dt][2];
        sh_out[(tl_e * 2 + 1) * 256 + d_base + g_e + 8] = o_acc[dt][3];
    }
    __syncthreads();
    if (warp < hq_cnt) {
        const size_t sp_idx = (static_cast<size_t>(t) * Hq + (hq_base + warp)) * S_splits + sp;
        if (lane == 0) {
            const float lv = sh_l[warp];
            part_m[sp_idx] = (lv > 0.0f) ? (sh_m[warp] * kLn2) : -1e30f;
            part_l[sp_idx] = lv;
        }
        const float* rp = sh_out + warp * 256 + lane * 8;
        float* op = part_o + sp_idx * D + lane * 8;
        reinterpret_cast<float4*>(op)[0] = reinterpret_cast<const float4*>(rp)[0];
        reinterpret_cast<float4*>(op)[1] = reinterpret_cast<const float4*>(rp)[1];
    }
}

// Fast 4-Warp (128-Thread) Wave R2+U2 Vectorized Reduce-Gate + Inverse H256 (+ optional FUSE_H64_ROT)!
// 46 regs, 6 CTAs/SM, 0B spills!
template <int D = 256, bool FUSE_H64_ROT = false>
__global__ void __launch_bounds__(128, 6) qsa_flash_reduce_gate_k4v4_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq,
    int gate_row_stride,
    int S_splits
) {
    static_assert(D == 256, "qsa_flash_reduce_gate_k4v4_kernel requires D == 256");
    constexpr float kLog2e = 1.44269504088896340736f;
    const int hq   = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (hq >= Hq || t >= T) return;

    const size_t base_sp = (static_cast<size_t>(t) * Hq + hq) * S_splits;

    __shared__ float sh_w[kQsaK4V4FlashSplits];
    __shared__ int   sh_act[kQsaK4V4FlashSplits];
    __shared__ float sh_o[256];
    __shared__ int   sh_n_act;
    __shared__ float sh_inv_l;

    if (tid < 32) {
        const float m0 = (lane < S_splits) ? __ldg(part_m + base_sp + lane) : -1e30f;
        const float l0 = (lane < S_splits) ? __ldg(part_l + base_sp + lane) : 0.0f;
        if (S_splits <= 32) {
            float m_max = (l0 > 0.0f) ? m0 : -1e30f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, o));
            const float w0 = (l0 > 0.0f) ? qsa_k4v4_detail::ex2_approx((m0 - m_max) * kLog2e) : 0.0f;
            float l_tot = l0 * w0;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) l_tot += __shfl_xor_sync(0xffffffffu, l_tot, o);
            const uint32_t mask0 = __ballot_sync(0xffffffffu, l0 > 0.0f);
            const int n0 = __popc(mask0);
            if (l0 > 0.0f) {
                const int pos = __popc(mask0 & ((1u << lane) - 1u));
                sh_act[pos] = lane;
                sh_w[pos]   = w0;
            }
            if (lane == 0) {
                sh_n_act = n0;
                sh_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            }
        } else {
            const float m1 = (lane + 32 < S_splits) ? __ldg(part_m + base_sp + lane + 32) : -1e30f;
            const float l1 = (lane + 32 < S_splits) ? __ldg(part_l + base_sp + lane + 32) : 0.0f;

            float m_max = fmaxf((l0 > 0.0f) ? m0 : -1e30f, (l1 > 0.0f) ? m1 : -1e30f);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, o));

            const float w0 = (l0 > 0.0f) ? qsa_k4v4_detail::ex2_approx((m0 - m_max) * kLog2e) : 0.0f;
            const float w1 = (l1 > 0.0f) ? qsa_k4v4_detail::ex2_approx((m1 - m_max) * kLog2e) : 0.0f;
            float l_tot = l0 * w0 + l1 * w1;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) l_tot += __shfl_xor_sync(0xffffffffu, l_tot, o);

            const uint32_t mask0 = __ballot_sync(0xffffffffu, l0 > 0.0f);
            const uint32_t mask1 = __ballot_sync(0xffffffffu, l1 > 0.0f);
            const int n0 = __popc(mask0);
            const int n1 = __popc(mask1);
            if (l0 > 0.0f) {
                const int pos = __popc(mask0 & ((1u << lane) - 1u));
                sh_act[pos] = lane;
                sh_w[pos]   = w0;
            }
            if (l1 > 0.0f) {
                const int pos = n0 + __popc(mask1 & ((1u << lane) - 1u));
                sh_act[pos] = lane + 32;
                sh_w[pos]   = w1;
            }
            if (lane == 0) {
                sh_n_act = n0 + n1;
                sh_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            }
        }
    }
    __syncthreads();

    const int n_act   = sh_n_act;
    const float inv_l = sh_inv_l;
    float o0 = 0.0f, o1 = 0.0f;
    for (int k = 0; k < n_act; ++k) {
        const int s    = sh_act[k];
        const float ws = sh_w[k];
        const float2 po = reinterpret_cast<const float2*>(part_o + (base_sp + s) * D)[tid];
        o0 = fmaf(po.x, ws, o0);
        o1 = fmaf(po.y, ws, o1);
    }

    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + tid * 2;
    const int j = lane * 2;

    if constexpr (FUSE_H64_ROT) {
        if (gate == nullptr) {
            const float sc = inv_l * 0.5f;
            sh_o[tid * 2 + 0] = o0 * sc;
            sh_o[tid * 2 + 1] = o1 * sc;
            __syncthreads();

            const float2 q0 = *reinterpret_cast<const float2*>(&sh_o[  0 + j]);
            const float2 q1 = *reinterpret_cast<const float2*>(&sh_o[ 64 + j]);
            const float2 q2 = *reinterpret_cast<const float2*>(&sh_o[128 + j]);
            const float2 q3 = *reinterpret_cast<const float2*>(&sh_o[192 + j]);
            const float s0 = (warp & 1) ? -1.0f : 1.0f;
            const float s1 = (warp & 2) ? -1.0f : 1.0f;
            const float y0 = (q0.x + s0 * q1.x) + s1 * (q2.x + s0 * q3.x);
            const float y1 = (q0.y + s0 * q1.y) + s1 * (q2.y + s0 * q3.y);
            __half* Yh = reinterpret_cast<__half*>(Y) + y_off;
            *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(y0, y1);
            return;
        }
    }

    qsa_k4v4_detail::wht64_warp_2_unscaled(o0, o1, lane);
    const float sc16 = inv_l * 0.0625f;
    sh_o[tid * 2 + 0] = o0 * sc16;
    sh_o[tid * 2 + 1] = o1 * sc16;
    __syncthreads();

    const float2 q0 = *reinterpret_cast<const float2*>(&sh_o[  0 + j]);
    const float2 q1 = *reinterpret_cast<const float2*>(&sh_o[ 64 + j]);
    const float2 q2 = *reinterpret_cast<const float2*>(&sh_o[128 + j]);
    const float2 q3 = *reinterpret_cast<const float2*>(&sh_o[192 + j]);
    const float s0 = (warp & 1) ? -1.0f : 1.0f;
    const float s1 = (warp & 2) ? -1.0f : 1.0f;
    float y0 = (q0.x + s0 * q1.x) + s1 * (q2.x + s0 * q3.x);
    float y1 = (q0.y + s0 * q1.y) + s1 * (q2.y + s0 * q3.y);

    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + tid * 2)
            : y_off;
        const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off);
        const float2 gf = __bfloat1622float2(gv);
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

inline int qsa_k4v4_u2_pick_splits(int T, int Hkv, int n_sparse_blocks, bool has_sparse) noexcept {
    int s = (T <= 2) ? 32 : ((T <= 4) ? 16 : ((T <= 6) ? 12 : ((T <= 8) ? 16 : ((T <= 12) ? 11 : ((T <= 16) ? 10 : 8)))));
    if (Hkv > 2) {
        const int scaled = (s * 2 + Hkv - 1) / Hkv;
        s = (scaled > 4) ? scaled : 4;
    }
    if (has_sparse && n_sparse_blocks > 0) {
        const int blocks16 = (n_sparse_blocks + 15) / 16;
        const int max_useful = (blocks16 > 1) ? blocks16 : 1;
        if (s > max_useful) s = max_useful;
    }
    if (s > kQsaK4V4FlashSplits) s = kQsaK4V4FlashSplits;
    return s;
}

template <int D = 256, bool FUSE_H64_ROT = false>
inline void launch_qsa_flash_decode_k4v4(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k4v4,
    const float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0,
    const int32_t* blk_phys_slots = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int gqa     = Hq / Hkv;
    if (optc_use_qsa_k4v4_dec_u2()) {
        const int S        = qsa_k4v4_u2_pick_splits(T, Hkv, n_sparse_blocks, sparse_blocks != nullptr);
        const int n_hq_grp = (gqa + 7) >> 3;
        qsa_flash_split_gqa_k4v4_u2_kernel<D, true, 3><<<dim3(S * n_hq_grp, Hkv, T), 256, 0, stream>>>(
            Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
            part_m, part_l, part_o, T, Hq, Hkv, scale, blk_phys_slots, S);
        qsa_flash_reduce_gate_k4v4_kernel<D, FUSE_H64_ROT><<<dim3(Hq, T), 128, 0, stream>>>(
            part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S);
        return;
    }
    constexpr int S = kQsaK4V4FlashSplits;
    qsa_flash_split_gqa_k4v4_kernel<D, S><<<dim3(S, Hkv, T), gqa * 32, 0, stream>>>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
        part_m, part_l, part_o, T, Hq, Hkv, scale, blk_phys_slots);
    qsa_flash_reduce_gate_k4v4_kernel<D, FUSE_H64_ROT><<<dim3(Hq, T), 128, 0, stream>>>(
        part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S);
}

inline void launch_qsa_flash_decode_k4v4(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k4v4,
    const float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    bool fuse_h64_rot,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0,
    const int32_t* blk_phys_slots = nullptr
) {
    if (fuse_h64_rot) {
        launch_qsa_flash_decode_k4v4<256, true>(
            Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
            gate, part_m, part_l, part_o, Y, T, Hq, Hkv, stream, gate_row_stride, blk_phys_slots);
    } else {
        launch_qsa_flash_decode_k4v4<256, false>(
            Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
            gate, part_m, part_l, part_o, Y, T, Hq, Hkv, stream, gate_row_stride, blk_phys_slots);
    }
}

} // namespace optc::kernels
