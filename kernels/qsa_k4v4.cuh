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
#include "yarn_rope_table.cuh"
#if defined(__CUDACC__)
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif
#include <cooperative_groups.h>
#endif
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <type_traits>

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

template <typename ElemT>
__device__ __forceinline__ uint32_t pack_16bx2_u32(float a, float b) {
    if constexpr (std::is_same<ElemT, __half>::value) {
        const __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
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

__device__ __forceinline__ void mma_fp16_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <typename ElemT>
__device__ __forceinline__ void mma_16b_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]
) {
    if constexpr (std::is_same<ElemT, __half>::value) {
        mma_fp16_m16n8k16(d, a, b);
    } else {
        mma_bf16_m16n8k16(d, a, b);
    }
}

inline bool qsa_sm90_cluster_supported() noexcept {
    static const bool supported = []() -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major >= 9;
    }();
    return supported;
}

template <typename KernelFn>
inline void set_qsa_max_smem_carveout(KernelFn fn) noexcept {
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

template <typename KernelFn, typename... Args>
inline cudaError_t launch_qsa_cluster_kernel(
    int cluster_x,
    dim3 grid, dim3 block, size_t dynamic_smem_bytes, cudaStream_t stream,
    KernelFn fn, Args... args
) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = static_cast<unsigned int>(cluster_x);
    attr[0].val.clusterDim.y = 1u;
    attr[0].val.clusterDim.z = 1u;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = dynamic_smem_bytes;
    cfg.stream           = stream;
    cfg.attrs            = attr;
    cfg.numAttrs         = 1;
    return cudaLaunchKernelEx(&cfg, fn, args...);
#else
    (void)cluster_x; (void)grid; (void)block; (void)dynamic_smem_bytes; (void)stream; (void)fn;
    return cudaErrorNotSupported;
#endif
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

// In-place low-register H256 transform on a 256-float SMEM row (2 floats/lane, ZERO register bloat!)
__device__ __forceinline__ void wht256_row_smem_lowreg(float* sh_row, int lane) {
    const int j = lane * 2;
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        float2 p = *reinterpret_cast<const float2*>(sh_row + ch * 64 + j);
        wht64_warp_2_unscaled(p.x, p.y, lane);
        *reinterpret_cast<float2*>(sh_row + ch * 64 + j) = make_float2(p.x * 0.0625f, p.y * 0.0625f);
    }
    __syncwarp();
    const float2 q0 = *reinterpret_cast<const float2*>(sh_row +   0 + j);
    const float2 q1 = *reinterpret_cast<const float2*>(sh_row +  64 + j);
    const float2 q2 = *reinterpret_cast<const float2*>(sh_row + 128 + j);
    const float2 q3 = *reinterpret_cast<const float2*>(sh_row + 192 + j);
    const float a0 = q0.x + q1.x, a1 = q0.x - q1.x, a2 = q2.x + q3.x, a3 = q2.x - q3.x;
    const float b0 = q0.y + q1.y, b1 = q0.y - q1.y, b2 = q2.y + q3.y, b3 = q2.y - q3.y;
    *reinterpret_cast<float2*>(sh_row +   0 + j) = make_float2(a0 + a2, b0 + b2);
    *reinterpret_cast<float2*>(sh_row +  64 + j) = make_float2(a1 + a3, b1 + b3);
    *reinterpret_cast<float2*>(sh_row + 128 + j) = make_float2(a0 - a2, b0 - b2);
    *reinterpret_cast<float2*>(sh_row + 192 + j) = make_float2(a1 - a3, b1 - b3);
    __syncwarp();
}

// Low-register SMEM epilogue for a 256-dim row ALREADY in original space (optional gate + optional H64!)
template <int D = 256, bool FUSE_H64_ROT = false>
__device__ __forceinline__ void tail_orig_epilogue_row_smem_lowreg(
    const float* sh_row,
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
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const int off = ch * 64 + j;
        const float2 p = *reinterpret_cast<const float2*>(sh_row + off);
        float vx = p.x, vy = p.y;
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
            const double pos_d         = static_cast<double>(pos);
            const bool  yarn_on        = (N_ROT == 64 && optc::kernels::yarn_rope::c_yarn_rope.active != 0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float partner = __shfl_xor_sync(0x000000FFu, v[k], 4);
                float s, c;
                if (yarn_on) {
                    constexpr double kInvTwoPi = 0.15915494309189533577;
                    constexpr double kTwoPi    = 6.28318530717958647692;
                    const double turns = pos_d * optc::kernels::yarn_rope::c_yarn_rope.inv_freq[pair_base + k] * kInvTwoPi;
                    __sincosf(static_cast<float>((turns - rint(turns)) * kTwoPi), &s, &c);
                    const float sc = optc::kernels::yarn_rope::c_yarn_rope.attn_scale;
                    s *= sc; c *= sc;
                } else {
                    const float freq = exp2f(neg_log2_theta * (static_cast<float>(pair_base + k) * inv_nrot));
                    __sincosf(pos_f * freq, &s, &c);
                }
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
        const double pos_d         = static_cast<double>(pos);
        const bool  yarn_on        = (N_ROT == 64 && optc::kernels::yarn_rope::c_yarn_rope.active != 0);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float partner = __shfl_xor_sync(0x000000FFu, kf[k], 4);
            float s, c;
            if (yarn_on) {
                constexpr double kInvTwoPi = 0.15915494309189533577;
                constexpr double kTwoPi    = 6.28318530717958647692;
                const double turns = pos_d * optc::kernels::yarn_rope::c_yarn_rope.inv_freq[pair_base + k] * kInvTwoPi;
                __sincosf(static_cast<float>((turns - rint(turns)) * kTwoPi), &s, &c);
                const float sc = optc::kernels::yarn_rope::c_yarn_rope.attn_scale;
                s *= sc; c *= sc;
            } else {
                const float freq = exp2f(neg_log2_theta * (static_cast<float>(pair_base + k) * inv_nrot));
                __sincosf(pos_f * freq, &s, &c);
            }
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
//   - Double-buffered `k_reg[4]` (8 regs) + `v_reg[4]` (8 regs) = 16 regs total + early P1 K-prefetch:
//       * `V_u4[cur]` issued at top of tile -> hidden across Q@K^T + Barrier #1 + Softmax + Barrier #2
//       * `K_u4[nxt]` issued right after Barrier #1 -> hidden across Softmax + Barrier #2 + full P@V!
//   - Zero-SMEM 4-token x 4-byte in-warp butterfly transpose (6 shfl + 4 PRMT per 16-dim tile, amortized across G queries!)
//   - Drops static SMEM from 31.8 KB -> 8,288 B (G=2) -> 5 CTAs/SM (20 warps/SM) + 64 KB L1, 2 barriers/tile, 0B spills!
//   - Preserves exact H256 rotation, exact `-8*sum(q)` & `-8*sum(pw)` offset-8 dequant, hardened NaN-free masking,
//     and BF16 / FUSE_H64_ROT / EMIT_MXF4_1T epilogues!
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
    bool ROUND_BF16 = true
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
    uint8_t*  __restrict__ X_mxf4_s1
) {
    static_assert(G == 1 || G == 2 || G == 4, "qsa_flash_sparse_k4v4_y3_impl supports G in {1, 2, 4}");
    static_assert(D == 256, "qsa_flash_sparse_k4v4_y3_impl requires D == 256");
    constexpr int Q_M_TILES = (G == 1) ? 1 : (G / 2);
    constexpr int Q_ROWS    = Q_M_TILES * 16;
    constexpr float kLog2e  = 1.44269504088896340736f;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    // Static SMEM: G=2 -> 8,288 B (~8.09 KB -> 5 CTAs/SM + 64 KB L1!); G=1 -> 8,256 B; G=4 -> 15,088 B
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

    // Double-buffered k_reg[4] + v_reg[4] (16 regs total, 100% compute-overlapped K & V, 0B spills!)
    uint64_t k_reg[4], v_reg[4];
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
        if (bf != 0xFFFFFFFFu) {
            const uint32_t* p = KV_pages_k4v4 + static_cast<size_t>(bf) * 256 + 128 + (g_v & 3) * 32 + warp * 8;
            qsa_k4v4_detail::ldg256_u64x4(p, v_reg);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) v_reg[i] = 0ULL;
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

        // Pre-issue 1x LDG.256 V_u4[cur] BEFORE Q@K^T -> overlapped across Q@K^T + Barrier #1 + Softmax + Barrier #2!
        load_v_regs(cur);
        // Early K-prefetch (P1): prepare slot nxt at top of tile (dead since B2(ti-1)); commit empty group on last tile
        // so wait_group 1 at B1 always completes cur's scales and lets load_k_regs(nxt) start right after B1!
        if (ti + 1 < n_tiles) {
            prepare_meta(nxt, ti + 1);
        } else {
            asm volatile("cp.async.commit_group;\n");
        }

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

        // Barrier #1 of 2: sh_S + async sh_ksc[cur]/sh_vsc[cur] + sh_blk_flat[nxt] ready!
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        // Early K-prefetch (P1): k_reg is dead after Q@K^T -> hide K[nxt] across Softmax + B2 + full P@V!
        if (ti + 1 < n_tiles) load_k_regs(nxt);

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

        // Barrier #2 of 2: sh_PW2, sh_alpha, sh_pwsc, sh_pwbias ready!
        __syncthreads();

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
                qsa_k4v4_detail::u64_to_u32x2(v_reg[dt], wa, wb);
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
        }
    }
    if (n_tiles > 0) asm volatile("cp.async.wait_group 0;\n");

    // 5) Epilogue: reuse sh.sh_out[8][256] (8 KB), un-permute D (`d_in_w`), apply inverse H256 + epilogue!
    __syncthreads();
    const int t0      = sh_cfg[0];
    const int hkv     = sh_cfg[1];
    const int hq_grp  = sh_cfg[2];
    const int gqa     = sh_cfg[3];
    const int hq_sub0 = hq_grp * 8;
    const int hq_cnt  = min(8, gqa - hq_sub0);
    const int hq_base = hkv * gqa + hq_sub0;
    const int d_warp  = warp * 64;
    const int g_e     = lane >> 2;
    const int tl_e    = lane & 3;
    const int d_in_w  = (g_e & 1) | ((g_e & 2) << 1) | ((g_e & 4) >> 1);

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
        if (q + 1 < G) __syncthreads();
    }
}

template <
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true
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
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr
) {
    qsa_flash_sparse_k4v4_y3_impl<2, D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
}

template <
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true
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
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr
) {
    qsa_flash_sparse_k4v4_y3_impl<4, D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
}

template <
    int D = 256,
    bool FUSE_H64_ROT = true,
    bool EMIT_MXF4_1T = false,
    bool ROUND_BF16 = true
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
    uint8_t*  __restrict__ X_mxf4_s1 = nullptr
) {
    qsa_flash_sparse_k4v4_y3_impl<1, D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16>(
        Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
        T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
}

// PR #64 Lever Q-5a (`SG-Y4-2`, `OPTC_QWEN4_K4V4_PREFILL_Y3`, default ON = 1):
//   Extends the Wave Y3 direct-LDG.256 zero-KV-SMEM K4V4 prefill kernel to ALL idx_group in {1, 2, 4}
//   (closing the idx_group == 1 && !EMIT_MXF4_1T gap that fell back to SMEM-heavy s3_g1).
inline bool optc_qwen4_k4v4_prefill_y3() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_QWEN4_K4V4_PREFILL_Y3");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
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
    uint8_t*  X_mxf4_s1 = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) / 8;
    const bool y3_all  = optc_qwen4_k4v4_prefill_y3();
    const bool use_z1  = (D == 256) && (y3_all || optc_qsa_k4v4_prefill_z1() || EMIT_MXF4_1T);
    if (use_z1) {
        if (idx_group == 2) {
            const int n_t = (T + 1) / 2;
            dim3 grid(n_t * n_hq_grp, Hkv, 1);
            qsa_flash_sparse_k4v4_y3_g2_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16><<<grid, 128, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
            return;
        } else if (idx_group == 4) {
            const int n_t = (T + 3) / 4;
            dim3 grid(n_t * n_hq_grp, Hkv, 1);
            qsa_flash_sparse_k4v4_y3_g4_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16><<<grid, 128, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
            return;
        } else if (y3_all || EMIT_MXF4_1T) {
            dim3 grid(T * n_hq_grp, Hkv, 1);
            qsa_flash_sparse_k4v4_y3_g1_kernel<D, FUSE_H64_ROT, EMIT_MXF4_1T, ROUND_BF16><<<grid, 128, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, page_table, pos_ids,
                sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                T, Hq, Hkv, scale, blk_phys_slots, X_mxf4_q4, X_mxf4_s1);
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

// ============================================================================
// 5) Page-Aligned Rolling FP16/BF16 Recent-Token KV Tail (`optc::kernels::qsa_k4v4`)
//    Layered cleanly on top of H256/H128-rotated K4V4 PagedKV!
//
//    Architecture:
//      - Keeps the latest `tail_pages` (1 or 2) 512-token pages (512 or 1,024 tokens)
//        uncompressed in FP16 (`__half`) or BF16 (`__nv_bfloat16`) inside a tiny fixed
//        ring buffer `[tail_pages, Hkv, 512, D]` (~10-20 MiB across all QSA layers).
//      - Tracks resident logical page IDs in device metadata `tail_page_ids[tail_pages]`
//        (-1 = empty) so flush, rollback, and attention are 100% CUDA-Graph safe and
//        free of re-quantization drift on speculative rollback across page boundaries.
//      - Zero quantization during steady-state T=1..16 decode: when `pos` crosses a
//        512-token boundary and an older tail slot ages out (`old_lp < new_lp`), ONE
//        warp-WHT flush kernel quantizes that completed 512-token page directly into
//        its compressed K4V4 physical page (<5 us amortized over 512 tokens).
//      - Tail-aware split-KV decode partitions dense splits cleanly into pure K4V4
//        history splits and pure FP16/BF16 tail splits (bandwidth-balanced, zero
//        inner-loop branching) and rotates each tail split's FP32 accumulator into
//        H256/H128 space ONCE on exit so the unified reducer combines history + tail
//        seamlessly with exact online softmax (m, l, O) and a single inverse WHT!
//      - Supports D=256 (H256) and D=128 (H128), RoPE and NoPE geometries, FP16 and
//        BF16 tail storage, dense and sparse top-K attention, and optional gating.
// ============================================================================
namespace qsa_k4v4 {

static constexpr int kPageTokens       = 512;
static constexpr int kBlockTokens      = 4;
static constexpr int kBlocksPerPage    = kPageTokens / kBlockTokens; // 128
static constexpr int kDefaultTailPages = 2;                          // 1,024 tokens
static constexpr int kMaxTailPages     = 4;                          // power-of-2 ring up to 4 pages
static constexpr int kMaxDecodeSplits  = 128;

template <int D>
__host__ __device__ constexpr int k4v4_blk_u32_stride() noexcept {
    static_assert(D == 128 || D == 256, "qsa_k4v4 supports D == 128 or D == 256");
    return D; // 4 tokens * (D/8 u32 K + D/8 u32 V) = D u32 (1024 B for D=256, 512 B for D=128)
}

template <typename TailT = __half>
struct RollingTailView {
    TailT*   K_tail        = nullptr; // [tail_pages, Hkv, 512, D]
    TailT*   V_tail        = nullptr; // [tail_pages, Hkv, 512, D]
    int32_t* tail_page_ids = nullptr; // [tail_pages] device array (-1 = empty)
    int      tail_pages    = 0;       // 0 (disabled), 1, 2, or 4 (power of 2)
};

template <typename TailT = __half>
struct RollingTailConstView {
    const TailT*   K_tail        = nullptr;
    const TailT*   V_tail        = nullptr;
    const int32_t* tail_page_ids = nullptr;
    int            tail_pages    = 0;

    RollingTailConstView() = default;
    __host__ __device__ RollingTailConstView(
        const TailT* k, const TailT* v, const int32_t* pids, int pages
    ) : K_tail(k), V_tail(v), tail_page_ids(pids), tail_pages(pages) {}
    __host__ __device__ RollingTailConstView(const RollingTailView<TailT>& v)
        : K_tail(v.K_tail), V_tail(v.V_tail), tail_page_ids(v.tail_page_ids), tail_pages(v.tail_pages) {}
};

inline size_t rolling_tail_layer_bytes(int Hkv, int D, int tail_pages = kDefaultTailPages) noexcept {
    if (tail_pages <= 0 || Hkv <= 0 || D <= 0) return 0;
    const size_t kv_bytes   = static_cast<size_t>(tail_pages) * Hkv * kPageTokens * D * sizeof(uint16_t) * 2ULL;
    const size_t meta_bytes = static_cast<size_t>(kMaxTailPages) * sizeof(int32_t);
    return kv_bytes + meta_bytes;
}

namespace detail {

// Compile-time type checks for FP16 (__half) vs BF16 (__nv_bfloat16)
template <typename T> struct is_fp16 : std::false_type {};
template <> struct is_fp16<__half> : std::true_type {};

template <typename T> struct is_bf16 : std::false_type {};
template <> struct is_bf16<__nv_bfloat16> : std::true_type {};

// Vectorized 16-byte (8 x 16-bit) load -> float[8]
template <typename ElemT>
__device__ __forceinline__ void load_vec8_f32(const ElemT* __restrict__ ptr, float (&out)[8]) {
    static_assert(is_fp16<ElemT>::value || is_bf16<ElemT>::value, "ElemT must be __half or __nv_bfloat16");
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    if constexpr (is_fp16<ElemT>::value) {
        const auto* h2 = reinterpret_cast<const __half2*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __half22float2(h2[p]);
            out[p * 2 + 0] = f.x;
            out[p * 2 + 1] = f.y;
        }
    } else {
        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            out[p * 2 + 0] = f.x;
            out[p * 2 + 1] = f.y;
        }
    }
}

// Vectorized 16-byte (8 x 16-bit) store <- float[8]
template <typename ElemT>
__device__ __forceinline__ void store_vec8_f32(ElemT* __restrict__ ptr, const float (&v)[8]) {
    static_assert(is_fp16<ElemT>::value || is_bf16<ElemT>::value, "ElemT must be __half or __nv_bfloat16");
    uint4 raw;
    if constexpr (is_fp16<ElemT>::value) {
        auto* h2 = reinterpret_cast<__half2*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            h2[p] = __floats2half2_rn(v[p * 2 + 0], v[p * 2 + 1]);
        }
    } else {
        auto* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            b2[p] = __floats2bfloat162_rn(v[p * 2 + 0], v[p * 2 + 1]);
        }
    }
    *reinterpret_cast<uint4*>(ptr) = raw;
}

// Vectorized 16-byte copy with optional BF16 <-> FP16 conversion
template <typename DstT, typename SrcT>
__device__ __forceinline__ void copy_vec8(DstT* __restrict__ dst, const SrcT* __restrict__ src) {
    static_assert((is_fp16<DstT>::value || is_bf16<DstT>::value) &&
                  (is_fp16<SrcT>::value || is_bf16<SrcT>::value),
                  "DstT and SrcT must be __half or __nv_bfloat16");
    if constexpr (std::is_same<DstT, SrcT>::value) {
        *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
    } else {
        float tmp[8];
        load_vec8_f32(src, tmp);
        store_vec8_f32(dst, tmp);
    }
}

// Normalized orthogonal H128 across a 16-lane half-warp (16 lanes x 8 consecutive dims/lane = 128 dims).
// Uses half-warp mask (0x0000FFFFu / 0xFFFF0000u) so odd-T early exits on one half-warp stay 100% ITS-safe!
__device__ __forceinline__ void wht128_halfwarp_8(float (&v)[8], int lane16, float extra_scale = 1.0f) {
    const uint32_t hw_mask = ((threadIdx.x & 31) < 16) ? 0x0000FFFFu : 0xFFFF0000u;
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
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const bool hi = (lane16 & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor_sync(hw_mask, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    // 1 / sqrt(128) = 0.08838834764831845
    const float sc = 0.08838834764831845f * extra_scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
}

// MSE-optimal Gaussian-clipped symmetric INT4 scale for D=128 (16-lane half-warp, 8 dims/lane)
__device__ __forceinline__ float compute_k4v4_scale_halfwarp_8(const float (&v)[8]) {
    const uint32_t hw_mask = ((threadIdx.x & 31) < 16) ? 0x0000FFFFu : 0xFFFF0000u;
    float amax = 0.0f;
    float sum2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(v[i]));
        sum2 = fmaf(v[i], v[i], sum2);
    }
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, o));
        sum2 += __shfl_xor_sync(hw_mask, sum2, o);
    }
    const float rms     = sqrtf(sum2 * (1.0f / 128.0f));
    const float eff_max = (amax <= 4.0f * rms) ? fminf(amax, 2.55f * rms) : amax;
    return fmaxf(eff_max * (1.0f / 7.0f), 1e-12f);
}

// Unified WHT + scale dispatch by D in {128, 256}
template <int D>
__device__ __forceinline__ void wht_dim_8(float (&v)[8], int lane_d, float extra_scale = 1.0f) {
    static_assert(D == 128 || D == 256, "D must be 128 or 256");
    if constexpr (D == 256) {
        qsa_k4v4_detail::wht256_warp_8(v, lane_d, extra_scale);
    } else {
        wht128_halfwarp_8(v, lane_d, extra_scale);
    }
}

template <int D>
__device__ __forceinline__ float compute_k4v4_scale_dim_8(const float (&v)[8]) {
    static_assert(D == 128 || D == 256, "D must be 128 or 256");
    if constexpr (D == 256) {
        return qsa_k4v4_detail::compute_k4v4_scale_warp_8(v);
    } else {
        return compute_k4v4_scale_halfwarp_8(v);
    }
}

// Register-only selector for up to kMaxTailPages=4 resident page IDs (avoids local memory / spills!)
__device__ __forceinline__ int32_t select_tail_pid(
    int slot, int32_t tp0, int32_t tp1, int32_t tp2, int32_t tp3
) {
    return (slot == 0) ? tp0 : ((slot == 1) ? tp1 : ((slot == 2) ? tp2 : tp3));
}

__device__ __forceinline__ int ring_slot_of(int lp, int tail_pages) {
    // Fast bitmask for power-of-2 tail_pages in {1, 2, 4}, safe modulo fallback otherwise
    return ((tail_pages & (tail_pages - 1)) == 0) ? (lp & (tail_pages - 1)) : (lp % tail_pages);
}

// Shared Q/K RMSNorm + optional Partial IMRoPE(N_ROT=64) across D/8 lanes (D in {128, 256})
template <int D, int N_ROT>
__device__ __forceinline__ void apply_qsa_rmsnorm_rope_vec8(
    float (&v)[8],
    const float* __restrict__ gamma,
    int tid, int lane_d, int d0, int pos,
    float rope_theta, float eps
) {
    constexpr int kLanesPerTok = D / 8;
    const uint32_t lane_mask = (D == 256) ? 0xffffffffu
                                          : (((tid & 31) < 16) ? 0x0000FFFFu : 0xFFFF0000u);
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    #pragma unroll
    for (int o = kLanesPerTok >> 1; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(lane_mask, ss, o);
    }
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);
    const float4 g0 = *reinterpret_cast<const float4*>(gamma + d0);
    const float4 g1 = *reinterpret_cast<const float4*>(gamma + d0 + 4);
    v[0] *= inv_rms * g0.x; v[1] *= inv_rms * g0.y;
    v[2] *= inv_rms * g0.z; v[3] *= inv_rms * g0.w;
    v[4] *= inv_rms * g1.x; v[5] *= inv_rms * g1.y;
    v[6] *= inv_rms * g1.z; v[7] *= inv_rms * g1.w;

    if constexpr (N_ROT == 64) {
        // Note: half-warps for D=128 keep lane_d < 8 in each half-warp; mask handles both
        const int lane_in_warp = tid & 31;
        const uint32_t rot_mask = (D == 256) ? 0x000000FFu
                                             : ((lane_in_warp < 16) ? 0x000000FFu : 0x00FF0000u);
        if (lane_d < 8) {
            const bool  is_lo          = (lane_d < 4);
            const int   pair_base      = (lane_d & 3) * 8;
            const float neg_log2_theta = -log2f(rope_theta);
            const float inv_nrot       = 2.0f / static_cast<float>(N_ROT);
            const float pos_f          = static_cast<float>(pos);
            const double pos_d         = static_cast<double>(pos);
            const bool  yarn_on        = (N_ROT == 64 && optc::kernels::yarn_rope::c_yarn_rope.active != 0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float partner = __shfl_xor_sync(rot_mask, v[k], 4);
                float s, c;
                if (yarn_on) {
                    constexpr double kInvTwoPi = 0.15915494309189533577;
                    constexpr double kTwoPi    = 6.28318530717958647692;
                    const double turns = pos_d * optc::kernels::yarn_rope::c_yarn_rope.inv_freq[pair_base + k] * kInvTwoPi;
                    __sincosf(static_cast<float>((turns - rint(turns)) * kTwoPi), &s, &c);
                    const float sc = optc::kernels::yarn_rope::c_yarn_rope.attn_scale;
                    s *= sc; c *= sc;
                } else {
                    const float freq = exp2f(neg_log2_theta * (static_cast<float>(pair_base + k) * inv_nrot));
                    __sincosf(pos_f * freq, &s, &c);
                }
                const float x0 = is_lo ? v[k]    : partner;
                const float x1 = is_lo ? partner : v[k];
                v[k] = is_lo ? fmaf(x0, c, -x1 * s) : fmaf(x1, c, x0 * s);
            }
        }
    }
}

// Quantize a single token (held as float kf[8], vf[8] across D/8 lanes) into compressed K4V4 block
template <int D>
__device__ __forceinline__ void quantize_store_k4v4_token(
    float (&kf)[8],
    float (&vf)[8],
    int lane_d,        // 0..31 for D=256, 0..15 for D=128
    uint8_t* __restrict__ KV_pages_k4v4,
    float* __restrict__ KV_pages_sc,
    int phys_page,
    int hkv,
    int Hkv,
    int blk_in_page,
    int tok_in_blk
) {
    constexpr int kWordsPerTok = D / 8; // 32 for D=256, 16 for D=128
    constexpr int kBlkU32      = k4v4_blk_u32_stride<D>();

    wht_dim_8<D>(kf, lane_d);
    wht_dim_8<D>(vf, lane_d);

    const float ksc     = compute_k4v4_scale_dim_8<D>(kf);
    const float vsc     = compute_k4v4_scale_dim_8<D>(vf);
    const uint32_t k_u4 = qsa_k4v4_detail::pack8_s4_interleaved(kf, 1.0f / ksc);
    const uint32_t v_u4 = qsa_k4v4_detail::pack8_s4_interleaved(vf, 1.0f / vsc);

    const size_t blk_idx = (static_cast<size_t>(phys_page) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
    uint32_t* blk_u32    = reinterpret_cast<uint32_t*>(KV_pages_k4v4) + blk_idx * kBlkU32;
    blk_u32[tok_in_blk * kWordsPerTok + lane_d]                        = k_u4;
    blk_u32[4 * kWordsPerTok + tok_in_blk * kWordsPerTok + lane_d]     = v_u4;
    if (lane_d == 0) {
        KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
        KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
    }
}

// Track D3b (A7-v2) Additive Helper: Quantize & store a single K4V4 token directly into
// Host-RAM UVA `[max_blocks, Hkv, 1024 B]` + `[max_blocks, Hkv, 8 f32]` (and optionally mirror
// into GPU Hot-LRU `[hot_pages, Hkv, 128, 1024 B]` if `d_blk_to_slot[logical_blk] >= 0`).
template <int D>
__device__ __forceinline__ void quantize_store_k4v4_token_uva(
    float (&kf)[8],
    float (&vf)[8],
    int lane_d,        // 0..31 for D=256, 0..15 for D=128
    uint8_t* __restrict__ d_host_kv_uva,
    float* __restrict__ d_host_sc_uva,
    int logical_blk,
    int hkv,
    int Hkv,
    int tok_in_blk,
    const int32_t* __restrict__ d_blk_to_slot = nullptr,
    uint8_t* __restrict__ d_hot_kv = nullptr,
    float* __restrict__ d_hot_sc = nullptr
) {
    constexpr int kWordsPerTok = D / 8; // 32 for D=256, 16 for D=128
    constexpr int kBlkU32      = k4v4_blk_u32_stride<D>();

    wht_dim_8<D>(kf, lane_d);
    wht_dim_8<D>(vf, lane_d);

    const float ksc     = compute_k4v4_scale_dim_8<D>(kf);
    const float vsc     = compute_k4v4_scale_dim_8<D>(vf);
    const uint32_t k_u4 = qsa_k4v4_detail::pack8_s4_interleaved(kf, 1.0f / ksc);
    const uint32_t v_u4 = qsa_k4v4_detail::pack8_s4_interleaved(vf, 1.0f / vsc);

    const size_t host_bidx = static_cast<size_t>(logical_blk) * Hkv + hkv;
    uint32_t* host_u32     = reinterpret_cast<uint32_t*>(d_host_kv_uva) + host_bidx * kBlkU32;
    host_u32[tok_in_blk * kWordsPerTok + lane_d]                    = k_u4;
    host_u32[4 * kWordsPerTok + tok_in_blk * kWordsPerTok + lane_d] = v_u4;
    if (lane_d == 0) {
        d_host_sc_uva[host_bidx * 8 + tok_in_blk]     = ksc;
        d_host_sc_uva[host_bidx * 8 + 4 + tok_in_blk] = vsc;
    }

    if (d_blk_to_slot != nullptr && d_hot_kv != nullptr && d_hot_sc != nullptr) {
        const int32_t phys_slot = __ldg(d_blk_to_slot + logical_blk);
        if (phys_slot >= 0) {
            const int phys_page   = phys_slot >> 7;
            const int blk_in_page = phys_slot & 127;
            const size_t hot_bidx = (static_cast<size_t>(phys_page) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
            uint32_t* hot_u32     = reinterpret_cast<uint32_t*>(d_hot_kv) + hot_bidx * kBlkU32;
            hot_u32[tok_in_blk * kWordsPerTok + lane_d]                    = k_u4;
            hot_u32[4 * kWordsPerTok + tok_in_blk * kWordsPerTok + lane_d] = v_u4;
            if (lane_d == 0) {
                d_hot_sc[hot_bidx * 8 + tok_in_blk]     = ksc;
                d_hot_sc[hot_bidx * 8 + 4 + tok_in_blk] = vsc;
            }
        }
    }
}

// Native FP16x2 / BF16x2 packed Q helper (4 regs instead of 8 -> +33% occupancy & 4x fewer K-dot ops!)
template <typename TailT>
struct PackedTailQ4 {
    using Vec2 = typename std::conditional<is_fp16<TailT>::value, __half2, __nv_bfloat162>::type;
    Vec2 v[4];
};

template <typename TailT>
__device__ __forceinline__ PackedTailQ4<TailT> load_packed_tail_q4(
    const __nv_bfloat16* __restrict__ q_ptr, float scale_log2e
) {
    float qf[8];
    load_vec8_f32(q_ptr, qf);
    PackedTailQ4<TailT> out;
    if constexpr (is_fp16<TailT>::value) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            out.v[p] = __floats2half2_rn(qf[p * 2 + 0] * scale_log2e, qf[p * 2 + 1] * scale_log2e);
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            out.v[p] = __floats2bfloat162_rn(qf[p * 2 + 0] * scale_log2e, qf[p * 2 + 1] * scale_log2e);
        }
    }
    return out;
}

template <typename TailT>
__device__ __forceinline__ float dot_packed_u4_local(const PackedTailQ4<TailT>& pq, uint4 raw) {
    if constexpr (is_fp16<TailT>::value) {
        const auto* kh2 = reinterpret_cast<const __half2*>(&raw);
        __half2 acc = __hmul2(pq.v[0], kh2[0]);
        acc = __hfma2(pq.v[1], kh2[1], acc);
        acc = __hfma2(pq.v[2], kh2[2], acc);
        acc = __hfma2(pq.v[3], kh2[3], acc);
        const float2 f = __half22float2(acc);
        return f.x + f.y;
    } else {
        const auto* kb2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        __nv_bfloat162 acc = __hmul2(pq.v[0], kb2[0]);
        acc = __hfma2(pq.v[1], kb2[1], acc);
        acc = __hfma2(pq.v[2], kb2[2], acc);
        acc = __hfma2(pq.v[3], kb2[3], acc);
        const float2 f = __bfloat1622float2(acc);
        return f.x + f.y;
    }
}

// Compute dot product of a single FP16/BF16 tail token against packed Q (D=256)
template <typename TailT>
__device__ __forceinline__ float dot_tail_tok_d256(
    const PackedTailQ4<TailT>& pq, const TailT* __restrict__ k_ptr
) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(k_ptr));
    float dot = dot_packed_u4_local(pq, raw);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    return dot;
}

// Accumulate weighted FP16/BF16 tail V token into o8[8] (D=256)
template <typename TailT>
__device__ __forceinline__ void accum_tail_v_d256(
    float (&o8)[8], float w, const TailT* __restrict__ v_ptr
) {
    float vf[8];
    load_vec8_f32(v_ptr, vf);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] = fmaf(w, vf[i], o8[i]);
}

// Compute dot product of 2 FP16/BF16 tail tokens in parallel across 2 half-warps (D=128)
// Half-warp 0 (lane 0..15) evaluates k_ptr_a, half-warp 1 (lane 16..31) evaluates k_ptr_b.
// Both half-warps receive (dot_a, dot_b).
template <typename TailT>
__device__ __forceinline__ void dot_tail_pair_d128(
    const PackedTailQ4<TailT>& pq,
    const TailT* __restrict__ k_ptr,
    bool valid_lane_tok,
    int half_id,
    float& dot_lo,
    float& dot_hi
) {
    const uint32_t hw_mask = (half_id == 0) ? 0x0000FFFFu : 0xFFFF0000u;
    float dot = -1e30f;
    if (valid_lane_tok) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(k_ptr));
        dot = dot_packed_u4_local(pq, raw);
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) dot += __shfl_xor_sync(hw_mask, dot, o);
    }
    const float peer = __shfl_xor_sync(0xffffffffu, dot, 16);
    dot_lo = (half_id == 0) ? dot : peer;
    dot_hi = (half_id == 0) ? peer : dot;
}

} // namespace detail

// ============================================================================
// 5a) Reset & Speculative Rollback Kernels (100% CUDA-Graph Safe)
// ============================================================================
static __global__ void __launch_bounds__(32, 1) qsa_k4v4_tail_reset_kernel(
    int32_t* __restrict__ tail_page_ids,
    int tail_pages
) {
    const int tid = threadIdx.x;
    if (tid < tail_pages) {
        tail_page_ids[tid] = -1;
    }
}

template <typename TailT = __half>
inline void launch_qsa_k4v4_tail_reset(
    const RollingTailView<TailT>& tail,
    cudaStream_t stream = nullptr
) {
    if (tail.tail_pages <= 0 || tail.tail_page_ids == nullptr) return;
    qsa_k4v4_tail_reset_kernel<<<1, 32, 0, stream>>>(tail.tail_page_ids, tail.tail_pages);
}

// Invalidates any tail ring slot whose logical page exceeds `(valid_len - 1) / 512`.
// Pages <= max_valid_lp remain live in FP16/BF16 with ZERO re-quantization drift!
// Older pages already flushed to K4V4 remain intact in compressed KV_pages_k4v4.
static __global__ void __launch_bounds__(32, 1) qsa_k4v4_tail_rollback_kernel(
    int32_t* __restrict__ tail_page_ids,
    int tail_pages,
    const int32_t* __restrict__ d_valid_len,
    int valid_len_host
) {
    const int tid = threadIdx.x;
    if (tid >= tail_pages) return;
    const int valid_len    = (d_valid_len != nullptr) ? __ldg(d_valid_len) : valid_len_host;
    const int max_valid_lp = (valid_len > 0) ? ((valid_len - 1) >> 9) : -1;
    const int cur_lp       = tail_page_ids[tid];
    if (cur_lp > max_valid_lp) {
        tail_page_ids[tid] = -1;
    }
}

template <typename TailT = __half>
inline void launch_qsa_k4v4_tail_rollback(
    const RollingTailView<TailT>& tail,
    int valid_len,
    cudaStream_t stream = nullptr,
    const int32_t* d_valid_len = nullptr
) {
    if (tail.tail_pages <= 0 || tail.tail_page_ids == nullptr) return;
    qsa_k4v4_tail_rollback_kernel<<<1, 32, 0, stream>>>(
        tail.tail_page_ids, tail.tail_pages, d_valid_len, valid_len);
}

// 1-launch CUDA-Graph-capturable batched reset across all `n_layers` QSA layers
static __global__ void __launch_bounds__(128, 1) qsa_k4v4_tail_reset_batched_kernel(
    int32_t* __restrict__ all_tail_page_ids, // [n_layers, layer_stride]
    int n_layers,
    int tail_pages,
    int layer_stride
) {
    const int total = n_layers * tail_pages;
    const int idx   = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int layer = idx / tail_pages;
    const int slot  = idx - layer * tail_pages;
    all_tail_page_ids[static_cast<size_t>(layer) * layer_stride + slot] = -1;
}

inline void launch_qsa_k4v4_tail_reset_batched(
    int32_t* all_tail_page_ids,
    int n_layers,
    int tail_pages,
    cudaStream_t stream = nullptr,
    int layer_stride = kMaxTailPages
) {
    if (all_tail_page_ids == nullptr || n_layers <= 0 || tail_pages <= 0) return;
    if (layer_stride < tail_pages) layer_stride = tail_pages;
    const int total = n_layers * tail_pages;
    const int grid  = (total + 127) / 128;
    qsa_k4v4_tail_reset_batched_kernel<<<grid, 128, 0, stream>>>(
        all_tail_page_ids, n_layers, tail_pages, layer_stride);
}

// 1-launch CUDA-Graph-capturable batched speculative rollback across all `n_layers` QSA layers.
// Contiguous strided layout: layer `l` occupies `all_tail_page_ids[l * layer_stride + 0..tail_pages-1]`.
// When `d_valid_len != nullptr`, effective valid length is `*d_valid_len + valid_len_bias`;
// otherwise uses `valid_len_host`. Invalidates any slot with `cur_lp > (valid_len - 1) >> 9`.
static __global__ void __launch_bounds__(128, 1) qsa_k4v4_tail_rollback_batched_kernel(
    int32_t* __restrict__ all_tail_page_ids,
    int n_layers,
    int tail_pages,
    int layer_stride,
    const int32_t* __restrict__ d_valid_len,
    int valid_len_host,
    int valid_len_bias
) {
    const int total = n_layers * tail_pages;
    const int idx   = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int layer = idx / tail_pages;
    const int slot  = idx - layer * tail_pages;
    const int valid_len    = (d_valid_len != nullptr) ? (__ldg(d_valid_len) + valid_len_bias) : valid_len_host;
    const int max_valid_lp = (valid_len > 0) ? ((valid_len - 1) >> 9) : -1;
    int32_t* pids          = all_tail_page_ids + static_cast<size_t>(layer) * layer_stride;
    const int cur_lp       = pids[slot];
    if (cur_lp > max_valid_lp) {
        pids[slot] = -1;
    }
}

inline void launch_qsa_k4v4_tail_rollback_batched(
    int32_t* all_tail_page_ids,
    int n_layers,
    int tail_pages,
    int valid_len,
    cudaStream_t stream = nullptr,
    const int32_t* d_valid_len = nullptr,
    int layer_stride = kMaxTailPages,
    int valid_len_bias = 0
) {
    if (all_tail_page_ids == nullptr || n_layers <= 0 || tail_pages <= 0) return;
    if (layer_stride < tail_pages) layer_stride = tail_pages;
    const int total = n_layers * tail_pages;
    const int grid  = (total + 127) / 128;
    qsa_k4v4_tail_rollback_batched_kernel<<<grid, 128, 0, stream>>>(
        all_tail_page_ids, n_layers, tail_pages, layer_stride, d_valid_len, valid_len, valid_len_bias);
}

// Pointer-table overload for non-contiguous per-layer `tail_page_ids` device pointers.
static __global__ void __launch_bounds__(128, 1) qsa_k4v4_tail_rollback_batched_ptrs_kernel(
    int32_t* const* __restrict__ tail_page_ids_ptrs,
    int n_layers,
    int tail_pages,
    const int32_t* __restrict__ d_valid_len,
    int valid_len_host,
    int valid_len_bias
) {
    const int total = n_layers * tail_pages;
    const int idx   = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int layer = idx / tail_pages;
    const int slot  = idx - layer * tail_pages;
    int32_t* pids   = tail_page_ids_ptrs[layer];
    if (pids == nullptr) return;
    const int valid_len    = (d_valid_len != nullptr) ? (__ldg(d_valid_len) + valid_len_bias) : valid_len_host;
    const int max_valid_lp = (valid_len > 0) ? ((valid_len - 1) >> 9) : -1;
    const int cur_lp       = pids[slot];
    if (cur_lp > max_valid_lp) {
        pids[slot] = -1;
    }
}

inline void launch_qsa_k4v4_tail_rollback_batched(
    int32_t* const* d_tail_page_ids_ptrs,
    int n_layers,
    int tail_pages,
    int valid_len,
    cudaStream_t stream = nullptr,
    const int32_t* d_valid_len = nullptr,
    int valid_len_bias = 0
) {
    if (d_tail_page_ids_ptrs == nullptr || n_layers <= 0 || tail_pages <= 0) return;
    const int total = n_layers * tail_pages;
    const int grid  = (total + 127) / 128;
    qsa_k4v4_tail_rollback_batched_ptrs_kernel<<<grid, 128, 0, stream>>>(
        d_tail_page_ids_ptrs, n_layers, tail_pages, d_valid_len, valid_len, valid_len_bias);
}

// ============================================================================
// 5b) Zero-Overhead Page Flush Kernels (`qsa_k4v4_flush_tail_page_kernel`)
//     Quantizes ONE completed 512-token FP16/BF16 tail page -> H256/H128 K4V4 page!
//     Grid: (64_block_pairs, Hkv) = 128 CTAs for Hkv=2 (1 single wave on 170-SM GPU!)
//     Block: 256T (D=256, 8 toks/CTA) or 128T (D=128, 8 toks/CTA), 0 B SMEM, 0 B spills!
// ============================================================================
template <int D = 256, typename TailT = __half>
__global__ void __launch_bounds__((D == 256) ? 256 : 128, 4)
qsa_k4v4_flush_tail_page_kernel(
    const TailT* __restrict__ K_tail,          // [tail_pages, Hkv, 512, D]
    const TailT* __restrict__ V_tail,          // [tail_pages, Hkv, 512, D]
    uint8_t* __restrict__ KV_pages_k4v4,       // [P, Hkv, 128, D * 4] uint8_t
    float* __restrict__ KV_pages_sc,           // [P, Hkv, 128, 8] FP32
    int ring_slot,
    int dst_phys_page,
    int Hkv
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_flush_tail_page_kernel requires D == 128 or 256");
    const int blk_pair = static_cast<int>(blockIdx.x); // 0..63 (2 x 4-tok blocks = 8 toks/CTA)
    const int hkv      = static_cast<int>(blockIdx.y); // 0..Hkv-1
    if (blk_pair >= (kBlocksPerPage / 2) || hkv >= Hkv || dst_phys_page < 0 || ring_slot < 0) return;

    constexpr int kLanesPerTok = D / 8; // 32 (D=256) or 16 (D=128)
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid / kLanesPerTok; // 0..7
    const int lane_d     = tid % kLanesPerTok; // 0..31 or 0..15
    const int blk        = blk_pair * 2 + (tok_in_cta >> 2);
    const int tok_in_blk = tok_in_cta & 3;
    const int slot_tok   = blk_pair * 8 + tok_in_cta;

    const size_t tail_off =
        (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane_d * 8;
    float kf[8], vf[8];
    detail::load_vec8_f32(K_tail + tail_off, kf);
    detail::load_vec8_f32(V_tail + tail_off, vf);

    detail::quantize_store_k4v4_token<D>(
        kf, vf, lane_d, KV_pages_k4v4, KV_pages_sc, dst_phys_page, hkv, Hkv, blk, tok_in_blk);
}

// Device-conditional CUDA-Graph-safe flush: checks if `max(pos_ids[0..T-1]) >> 9`
// maps to a ring slot currently holding an older page `old_lp < new_lp`.
// Read-only on `tail_page_ids` (no inter-CTA race; subsequent write kernel updates metadata).
template <int D = 256, typename TailT = __half>
__global__ void __launch_bounds__((D == 256) ? 256 : 128, 4)
qsa_k4v4_flush_tail_page_if_needed_kernel(
    const TailT* __restrict__ K_tail,
    const TailT* __restrict__ V_tail,
    const int32_t* __restrict__ tail_page_ids,
    uint8_t* __restrict__ KV_pages_k4v4,
    float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_flush_tail_page_if_needed_kernel requires D == 128 or 256");
    if (T <= 0 || tail_pages <= 0) return;

    const int blk_pair = static_cast<int>(blockIdx.x);
    const int hkv      = static_cast<int>(blockIdx.y);
    if (blk_pair >= (kBlocksPerPage / 2) || hkv >= Hkv) return;

    // Fast path for T=1 (common decode) or small T<=16 (speculative verify)
    int max_pos = __ldg(pos_ids + (T - 1));
    if (T > 1) {
        const int p0 = __ldg(pos_ids);
        if (p0 > max_pos) max_pos = p0;
        for (int i = 1; i < T - 1; ++i) {
            const int pi = __ldg(pos_ids + i);
            if (pi > max_pos) max_pos = pi;
        }
    }
    if (max_pos < 0) return;

    const int new_lp    = max_pos >> 9;
    const int ring_slot = detail::ring_slot_of(new_lp, tail_pages);
    const int old_lp    = __ldg(tail_page_ids + ring_slot);
    if (old_lp < 0 || old_lp >= new_lp) return;

    const int dst_phys_page = __ldg(page_table + old_lp);
    if (dst_phys_page < 0) return;

    constexpr int kLanesPerTok = D / 8;
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid / kLanesPerTok; // 0..7
    const int lane_d     = tid % kLanesPerTok; // 0..31 or 0..15
    const int blk        = blk_pair * 2 + (tok_in_cta >> 2);
    const int tok_in_blk = tok_in_cta & 3;
    const int slot_tok   = blk_pair * 8 + tok_in_cta;

    const size_t tail_off =
        (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane_d * 8;
    float kf[8], vf[8];
    detail::load_vec8_f32(K_tail + tail_off, kf);
    detail::load_vec8_f32(V_tail + tail_off, vf);

    detail::quantize_store_k4v4_token<D>(
        kf, vf, lane_d, KV_pages_k4v4, KV_pages_sc, dst_phys_page, hkv, Hkv, blk, tok_in_blk);
}

// Multi-slot prefill flush: flushes ALL pre-existing tail slots `s` with `0 <= old_lp < tail_start_page`.
template <int D = 256, typename TailT = __half>
__global__ void __launch_bounds__((D == 256) ? 256 : 128, 4)
qsa_k4v4_flush_aged_tail_slots_kernel(
    const TailT* __restrict__ K_tail,
    const TailT* __restrict__ V_tail,
    const int32_t* __restrict__ tail_page_ids,
    uint8_t* __restrict__ KV_pages_k4v4,
    float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_flush_aged_tail_slots_kernel requires D == 128 or 256");
    if (T <= 0 || tail_pages <= 0) return;

    const int blk_pair  = static_cast<int>(blockIdx.x);
    const int hkv       = static_cast<int>(blockIdx.y);
    const int ring_slot = static_cast<int>(blockIdx.z);
    if (blk_pair >= (kBlocksPerPage / 2) || hkv >= Hkv || ring_slot >= tail_pages) return;

    const int max_pos = max(__ldg(pos_ids), __ldg(pos_ids + (T - 1)));
    if (max_pos < 0) return;
    const int max_lp          = max_pos >> 9;
    const int tail_start_page = max(0, max_lp - tail_pages + 1);
    const int old_lp          = __ldg(tail_page_ids + ring_slot);
    if (old_lp < 0 || old_lp >= tail_start_page) return;

    const int dst_phys_page = __ldg(page_table + old_lp);
    if (dst_phys_page < 0) return;

    constexpr int kLanesPerTok = D / 8;
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid / kLanesPerTok; // 0..7
    const int lane_d     = tid % kLanesPerTok; // 0..31 or 0..15
    const int blk        = blk_pair * 2 + (tok_in_cta >> 2);
    const int tok_in_blk = tok_in_cta & 3;
    const int slot_tok   = blk_pair * 8 + tok_in_cta;

    const size_t tail_off =
        (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane_d * 8;
    float kf[8], vf[8];
    detail::load_vec8_f32(K_tail + tail_off, kf);
    detail::load_vec8_f32(V_tail + tail_off, vf);

    detail::quantize_store_k4v4_token<D>(
        kf, vf, lane_d, KV_pages_k4v4, KV_pages_sc, dst_phys_page, hkv, Hkv, blk, tok_in_blk);
}

template <int D = 256, typename TailT = __half>
inline void launch_qsa_k4v4_tail_flush_page(
    const RollingTailConstView<TailT>& tail,
    uint8_t* KV_pages_k4v4,
    float* KV_pages_sc,
    int ring_slot,
    int dst_phys_page,
    int Hkv,
    cudaStream_t stream = nullptr
) {
    if (Hkv <= 0 || ring_slot < 0 || dst_phys_page < 0 || tail.tail_pages <= 0) return;
    constexpr int kFlushThreads = (D == 256) ? 256 : 128;
    qsa_k4v4_flush_tail_page_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), kFlushThreads, 0, stream>>>(
        tail.K_tail, tail.V_tail, KV_pages_k4v4, KV_pages_sc, ring_slot, dst_phys_page, Hkv);
}

template <int D = 256, typename TailT = __half>
inline void launch_qsa_k4v4_tail_flush_if_needed(
    const RollingTailConstView<TailT>& tail,
    uint8_t* KV_pages_k4v4,
    float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    int T, int Hkv,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || Hkv <= 0 || tail.tail_pages <= 0) return;
    constexpr int kFlushThreads = (D == 256) ? 256 : 128;
    qsa_k4v4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), kFlushThreads, 0, stream>>>(
        tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k4v4, KV_pages_sc,
        page_table, pos_ids, T, Hkv, tail.tail_pages);
}

// ============================================================================
// 5c) Tail-Aware KV Write Kernels (Geometry-Agnostic NoPE/RoPE + Fused QK-Norm/IMRoPE)
//     - Decode/Spec-Verify (T<=512): ZERO quantization, direct 128-bit FP16/BF16 stores
//       into active tail ring slot + conditional page flush on 512-tok boundary!
//     - Prefill / Bulk (T>512): History pages go straight to H256/H128-K4V4; final
//       `tail_pages` pages go straight to uncompressed FP16/BF16 tail ring!
// ============================================================================
// Mode filter for tail_pages == 1 multi-token boundary crossing:
//   FILTER_MODE = 0 : write all tokens (normal path)
//   FILTER_MODE = 1 : write ONLY tokens with (pos >> 9) < max_lp (complete old page before flush)
//   FILTER_MODE = 2 : write ONLY tokens with (pos >> 9) == max_lp (write new page after flush)
template <int D = 256, typename TailT = __half, typename InT = __nv_bfloat16, int FILTER_MODE = 0>
__global__ void __launch_bounds__((D == 256) ? 128 : 64, 6)
qsa_k4v4_tail_scatter_kv_kernel(
    const InT* __restrict__ K_in,         // [T, Hkv, D] (or row stride = kv_row_stride)
    const InT* __restrict__ V_in,         // [T, Hkv, D] (or row stride = kv_row_stride)
    TailT* __restrict__ K_tail,           // [tail_pages, Hkv, 512, D]
    TailT* __restrict__ V_tail,           // [tail_pages, Hkv, 512, D]
    int32_t* __restrict__ tail_page_ids,  // [tail_pages]
    const int32_t* __restrict__ pos_ids,  // [T]
    int T, int Hkv, int tail_pages,
    int kv_row_stride                     // 0 -> Hkv * D
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_tail_scatter_kv_kernel requires D == 128 or 256");
    constexpr int kLanesPerTok = D / 8;
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid / kLanesPerTok; // 0..3
    const int lane_d     = tid % kLanesPerTok; // 0..31 or 0..15
    const int t          = static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    const int hkv        = static_cast<int>(blockIdx.y);
    if (t >= T || hkv >= Hkv) return;

    const int pos = __ldg(pos_ids + t);
    if (pos < 0) return;
    const int lp = pos >> 9;

    if constexpr (FILTER_MODE != 0) {
        int max_pos = __ldg(pos_ids + (T - 1));
        for (int i = 0; i < T - 1; ++i) {
            const int pi = __ldg(pos_ids + i);
            if (pi > max_pos) max_pos = pi;
        }
        const int max_lp = max_pos >> 9;
        if constexpr (FILTER_MODE == 1) {
            if (lp >= max_lp) return;
        } else {
            if (lp < max_lp) return;
        }
    }

    const int ring_slot   = detail::ring_slot_of(lp, tail_pages);
    const int slot_tok    = pos & 511;
    const size_t stride   = (kv_row_stride > 0) ? static_cast<size_t>(kv_row_stride) : (static_cast<size_t>(Hkv) * D);
    const size_t src_off  = static_cast<size_t>(t) * stride + static_cast<size_t>(hkv) * D + lane_d * 8;
    const size_t tail_off =
        (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane_d * 8;

    detail::copy_vec8(K_tail + tail_off, K_in + src_off);
    detail::copy_vec8(V_tail + tail_off, V_in + src_off);

    if (hkv == 0 && lane_d == 0) {
        tail_page_ids[ring_slot] = lp;
    }
}

// Bulk / prefill write kernel: history pages (< tail_start_page) go directly to H256/H128-K4V4;
// recent pages (>= tail_start_page) go directly to uncompressed FP16/BF16 tail ring.
template <int D = 256, typename TailT = __half, typename InT = __nv_bfloat16>
__global__ void __launch_bounds__((D == 256) ? 128 : 64, 6)
qsa_k4v4_tail_prefill_write_kv_kernel(
    const InT* __restrict__ K_in,
    const InT* __restrict__ V_in,
    TailT* __restrict__ K_tail,
    TailT* __restrict__ V_tail,
    int32_t* __restrict__ tail_page_ids,
    uint8_t* __restrict__ KV_pages_k4v4,
    float* __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages,
    int kv_row_stride
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_tail_prefill_write_kv_kernel requires D == 128 or 256");
    constexpr int kLanesPerTok = D / 8;
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid / kLanesPerTok; // 0..3
    const int lane_d     = tid % kLanesPerTok; // 0..31 or 0..15
    const int t          = static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    const int hkv        = static_cast<int>(blockIdx.y);
    if (t >= T || hkv >= Hkv) return;

    const int pos = __ldg(pos_ids + t);
    if (pos < 0) return;

    const int max_pos         = max(__ldg(pos_ids), __ldg(pos_ids + (T - 1)));
    const int max_lp          = max_pos >> 9;
    const int tail_start_page = (tail_pages > 0) ? max(0, max_lp - tail_pages + 1) : (max_lp + 1);

    const int lp         = pos >> 9;
    const size_t stride  = (kv_row_stride > 0) ? static_cast<size_t>(kv_row_stride) : (static_cast<size_t>(Hkv) * D);
    const size_t src_off = static_cast<size_t>(t) * stride + static_cast<size_t>(hkv) * D + lane_d * 8;

    if (lp >= tail_start_page && tail_pages > 0) {
        const int ring_slot = detail::ring_slot_of(lp, tail_pages);
        const int slot_tok  = pos & 511;
        const size_t tail_off =
            (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane_d * 8;
        detail::copy_vec8(K_tail + tail_off, K_in + src_off);
        detail::copy_vec8(V_tail + tail_off, V_in + src_off);
        if (hkv == 0 && lane_d == 0) {
            tail_page_ids[ring_slot] = lp;
        }
    } else {
        float kf[8], vf[8];
        detail::load_vec8_f32(K_in + src_off, kf);
        detail::load_vec8_f32(V_in + src_off, vf);
        const int phys_page   = __ldg(page_table + lp);
        const int blk_in_page = (pos & 511) >> 2;
        const int tok_in_blk  = pos & 3;
        detail::quantize_store_k4v4_token<D>(
            kf, vf, lane_d, KV_pages_k4v4, KV_pages_sc, phys_page, hkv, Hkv, blk_in_page, tok_in_blk);
    }
}

// Unified drop-in KV writer supporting decode (T=1), speculative verify (T=2..16),
// prefill chunks (T=64..16384), D=128/256, FP16/BF16 tail, and tail_pages in {0,1,2,4}.
template <int D = 256, typename TailT = __half, typename InT = __nv_bfloat16>
inline void launch_qsa_k4v4_tail_write_kv(
    const InT* K_in,
    const InT* V_in,
    const RollingTailView<TailT>& tail,
    uint8_t* KV_pages_k4v4,
    float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    int T, int Hkv,
    cudaStream_t stream = nullptr,
    int kv_row_stride = 0
) {
    if (T <= 0 || Hkv <= 0) return;
    constexpr int kThreads = (D == 256) ? 128 : 64;
    const dim3 grid_tok((T + 3) / 4, Hkv);

    if (tail.tail_pages <= 0) {
        // Pure K4V4 fallback (tail disabled)
        qsa_k4v4_tail_prefill_write_kv_kernel<D, TailT, InT><<<grid_tok, kThreads, 0, stream>>>(
            K_in, V_in, nullptr, nullptr, nullptr, KV_pages_k4v4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, 0, kv_row_stride);
        return;
    }

    constexpr int kFlushThreads = (D == 256) ? 256 : 128;
    if (T > kPageTokens) {
        // Bulk / prefill path: flush any pre-existing aged tail pages, then split-write directly
        qsa_k4v4_flush_aged_tail_slots_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv, tail.tail_pages), kFlushThreads, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k4v4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages);
        qsa_k4v4_tail_prefill_write_kv_kernel<D, TailT, InT><<<grid_tok, kThreads, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k4v4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages, kv_row_stride);
        return;
    }

    if (tail.tail_pages == 1 && T > 1) {
        // Single-page tail with multi-token batch that may straddle a 512-token boundary:
        // (1) finish old page tokens -> (2) flush old page if needed -> (3) write new page tokens
        qsa_k4v4_tail_scatter_kv_kernel<D, TailT, InT, 1><<<grid_tok, kThreads, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hkv, tail.tail_pages, kv_row_stride);
        qsa_k4v4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), kFlushThreads, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k4v4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages);
        qsa_k4v4_tail_scatter_kv_kernel<D, TailT, InT, 2><<<grid_tok, kThreads, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hkv, tail.tail_pages, kv_row_stride);
        return;
    }

    // Fast decode / speculative-verify path (tail_pages >= 2 with T <= 512, or tail_pages == 1 with T == 1):
    // 100% CUDA-Graph safe, zero quantization during steady-state decode!
    qsa_k4v4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), kFlushThreads, 0, stream>>>(
        tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k4v4, KV_pages_sc,
        page_table, pos_ids, T, Hkv, tail.tail_pages);
    qsa_k4v4_tail_scatter_kv_kernel<D, TailT, InT, 0><<<grid_tok, kThreads, 0, stream>>>(
        K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
        pos_ids, T, Hkv, tail.tail_pages, kv_row_stride);
}

// Track D3b (A7-v2) Additive Cold-KV Rolling-Tail UVA Flush Kernels & Overload:
// Flushes aged 512-tok tail pages (and bulk prefill history pages) directly to Host-RAM UVA
// `[max_blocks, Hkv, 1024 B]` + `[max_blocks, Hkv, 8 f32]`, keeping GPU Hot-LRU 100% READ-ONLY!
template <int D = 256, typename TailT = __half>
__global__ void __launch_bounds__((D == 256) ? 256 : 128, 4)
qsa_k4v4_flush_tail_page_if_needed_uva_kernel(
    const TailT* __restrict__ K_tail,
    const TailT* __restrict__ V_tail,
    const int32_t* __restrict__ tail_page_ids,
    uint8_t* __restrict__ d_host_kv_uva,
    float* __restrict__ d_host_sc_uva,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages,
    const int32_t* __restrict__ d_blk_to_slot,
    uint8_t* __restrict__ d_hot_kv,
    float* __restrict__ d_hot_sc
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_flush_tail_page_if_needed_uva_kernel requires D == 128 or 256");
    if (T <= 0 || tail_pages <= 0) return;

    const int blk_pair = static_cast<int>(blockIdx.x);
    const int hkv      = static_cast<int>(blockIdx.y);
    if (blk_pair >= (kBlocksPerPage / 2) || hkv >= Hkv) return;

    int max_pos = __ldg(pos_ids + (T - 1));
    if (T > 1) {
        const int p0 = __ldg(pos_ids);
        if (p0 > max_pos) max_pos = p0;
        for (int i = 1; i < T - 1; ++i) {
            const int pi = __ldg(pos_ids + i);
            if (pi > max_pos) max_pos = pi;
        }
    }
    if (max_pos < 0) return;

    const int new_lp    = max_pos >> 9;
    const int ring_slot = detail::ring_slot_of(new_lp, tail_pages);
    const int old_lp    = __ldg(tail_page_ids + ring_slot);
    if (old_lp < 0 || old_lp >= new_lp) return;

    constexpr int kLanesPerTok = D / 8;
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid / kLanesPerTok; // 0..7
    const int lane_d     = tid % kLanesPerTok; // 0..31 or 0..15
    const int blk        = blk_pair * 2 + (tok_in_cta >> 2);
    const int tok_in_blk = tok_in_cta & 3;
    const int slot_tok   = blk_pair * 8 + tok_in_cta;
    const int logical_blk = old_lp * kBlocksPerPage + blk;

    const size_t tail_off =
        (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane_d * 8;
    float kf[8], vf[8];
    detail::load_vec8_f32(K_tail + tail_off, kf);
    detail::load_vec8_f32(V_tail + tail_off, vf);

    detail::quantize_store_k4v4_token_uva<D>(
        kf, vf, lane_d, d_host_kv_uva, d_host_sc_uva, logical_blk, hkv, Hkv, tok_in_blk,
        d_blk_to_slot, d_hot_kv, d_hot_sc);
}

template <int D = 256, typename TailT = __half>
__global__ void __launch_bounds__((D == 256) ? 256 : 128, 4)
qsa_k4v4_flush_aged_tail_slots_uva_kernel(
    const TailT* __restrict__ K_tail,
    const TailT* __restrict__ V_tail,
    const int32_t* __restrict__ tail_page_ids,
    uint8_t* __restrict__ d_host_kv_uva,
    float* __restrict__ d_host_sc_uva,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages,
    const int32_t* __restrict__ d_blk_to_slot,
    uint8_t* __restrict__ d_hot_kv,
    float* __restrict__ d_hot_sc
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_flush_aged_tail_slots_uva_kernel requires D == 128 or 256");
    if (T <= 0 || tail_pages <= 0) return;

    const int blk_pair  = static_cast<int>(blockIdx.x);
    const int hkv       = static_cast<int>(blockIdx.y);
    const int ring_slot = static_cast<int>(blockIdx.z);
    if (blk_pair >= (kBlocksPerPage / 2) || hkv >= Hkv || ring_slot >= tail_pages) return;

    const int max_pos = max(__ldg(pos_ids), __ldg(pos_ids + (T - 1)));
    if (max_pos < 0) return;
    const int max_lp          = max_pos >> 9;
    const int tail_start_page = max(0, max_lp - tail_pages + 1);
    const int old_lp          = __ldg(tail_page_ids + ring_slot);
    if (old_lp < 0 || old_lp >= tail_start_page) return;

    constexpr int kLanesPerTok = D / 8;
    const int tid         = threadIdx.x;
    const int tok_in_cta  = tid / kLanesPerTok; // 0..7
    const int lane_d      = tid % kLanesPerTok; // 0..31 or 0..15
    const int blk         = blk_pair * 2 + (tok_in_cta >> 2);
    const int tok_in_blk  = tok_in_cta & 3;
    const int slot_tok    = blk_pair * 8 + tok_in_cta;
    const int logical_blk = old_lp * kBlocksPerPage + blk;

    const size_t tail_off =
        (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane_d * 8;
    float kf[8], vf[8];
    detail::load_vec8_f32(K_tail + tail_off, kf);
    detail::load_vec8_f32(V_tail + tail_off, vf);

    detail::quantize_store_k4v4_token_uva<D>(
        kf, vf, lane_d, d_host_kv_uva, d_host_sc_uva, logical_blk, hkv, Hkv, tok_in_blk,
        d_blk_to_slot, d_hot_kv, d_hot_sc);
}

template <int D = 256, typename TailT = __half, typename InT = __nv_bfloat16>
__global__ void __launch_bounds__((D == 256) ? 128 : 64, 6)
qsa_k4v4_tail_prefill_write_kv_uva_kernel(
    const InT* __restrict__ K_in,
    const InT* __restrict__ V_in,
    TailT* __restrict__ K_tail,
    TailT* __restrict__ V_tail,
    int32_t* __restrict__ tail_page_ids,
    uint8_t* __restrict__ d_host_kv_uva,
    float* __restrict__ d_host_sc_uva,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages,
    int kv_row_stride,
    const int32_t* __restrict__ d_blk_to_slot,
    uint8_t* __restrict__ d_hot_kv,
    float* __restrict__ d_hot_sc
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_tail_prefill_write_kv_uva_kernel requires D == 128 or 256");
    constexpr int kLanesPerTok = D / 8;
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid / kLanesPerTok; // 0..3
    const int lane_d     = tid % kLanesPerTok; // 0..31 or 0..15
    const int t          = static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    const int hkv        = static_cast<int>(blockIdx.y);
    if (t >= T || hkv >= Hkv) return;

    const int pos = __ldg(pos_ids + t);
    if (pos < 0) return;

    const int max_pos         = max(__ldg(pos_ids), __ldg(pos_ids + (T - 1)));
    const int max_lp          = max_pos >> 9;
    const int tail_start_page = (tail_pages > 0) ? max(0, max_lp - tail_pages + 1) : (max_lp + 1);

    const int lp         = pos >> 9;
    const size_t stride  = (kv_row_stride > 0) ? static_cast<size_t>(kv_row_stride) : (static_cast<size_t>(Hkv) * D);
    const size_t src_off = static_cast<size_t>(t) * stride + static_cast<size_t>(hkv) * D + lane_d * 8;

    if (lp >= tail_start_page && tail_pages > 0) {
        const int ring_slot = detail::ring_slot_of(lp, tail_pages);
        const int slot_tok  = pos & 511;
        const size_t tail_off =
            (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane_d * 8;
        detail::copy_vec8(K_tail + tail_off, K_in + src_off);
        detail::copy_vec8(V_tail + tail_off, V_in + src_off);
        if (hkv == 0 && lane_d == 0) {
            tail_page_ids[ring_slot] = lp;
        }
    } else {
        float kf[8], vf[8];
        detail::load_vec8_f32(K_in + src_off, kf);
        detail::load_vec8_f32(V_in + src_off, vf);
        const int logical_blk = pos >> 2;
        const int tok_in_blk  = pos & 3;
        detail::quantize_store_k4v4_token_uva<D>(
            kf, vf, lane_d, d_host_kv_uva, d_host_sc_uva, logical_blk, hkv, Hkv, tok_in_blk,
            d_blk_to_slot, d_hot_kv, d_hot_sc);
    }
}

template <int D = 256, typename TailT = __half, typename InT = __nv_bfloat16>
inline void launch_qsa_k4v4_tail_write_kv_uva(
    const InT* K_in,
    const InT* V_in,
    const RollingTailView<TailT>& tail,
    uint8_t* d_host_kv_uva,
    float* d_host_sc_uva,
    const int32_t* pos_ids,
    int T, int Hkv,
    cudaStream_t stream = nullptr,
    int kv_row_stride = 0,
    const int32_t* d_blk_to_slot = nullptr,
    uint8_t* d_hot_kv = nullptr,
    float* d_hot_sc = nullptr
) {
    if (T <= 0 || Hkv <= 0) return;
    constexpr int kThreads = (D == 256) ? 128 : 64;
    const dim3 grid_tok((T + 3) / 4, Hkv);

    if (tail.tail_pages <= 0) {
        qsa_k4v4_tail_prefill_write_kv_uva_kernel<D, TailT, InT><<<grid_tok, kThreads, 0, stream>>>(
            K_in, V_in, nullptr, nullptr, nullptr, d_host_kv_uva, d_host_sc_uva,
            pos_ids, T, Hkv, 0, kv_row_stride, d_blk_to_slot, d_hot_kv, d_hot_sc);
        return;
    }

    constexpr int kFlushThreads = (D == 256) ? 256 : 128;
    if (T > kPageTokens) {
        qsa_k4v4_flush_aged_tail_slots_uva_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv, tail.tail_pages), kFlushThreads, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, d_host_kv_uva, d_host_sc_uva,
            pos_ids, T, Hkv, tail.tail_pages, d_blk_to_slot, d_hot_kv, d_hot_sc);
        qsa_k4v4_tail_prefill_write_kv_uva_kernel<D, TailT, InT><<<grid_tok, kThreads, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids, d_host_kv_uva, d_host_sc_uva,
            pos_ids, T, Hkv, tail.tail_pages, kv_row_stride, d_blk_to_slot, d_hot_kv, d_hot_sc);
        return;
    }

    if (tail.tail_pages == 1 && T > 1) {
        qsa_k4v4_tail_scatter_kv_kernel<D, TailT, InT, 1><<<grid_tok, kThreads, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hkv, tail.tail_pages, kv_row_stride);
        qsa_k4v4_flush_tail_page_if_needed_uva_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), kFlushThreads, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, d_host_kv_uva, d_host_sc_uva,
            pos_ids, T, Hkv, tail.tail_pages, d_blk_to_slot, d_hot_kv, d_hot_sc);
        qsa_k4v4_tail_scatter_kv_kernel<D, TailT, InT, 2><<<grid_tok, kThreads, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hkv, tail.tail_pages, kv_row_stride);
        return;
    }

    qsa_k4v4_flush_tail_page_if_needed_uva_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), kFlushThreads, 0, stream>>>(
        tail.K_tail, tail.V_tail, tail.tail_page_ids, d_host_kv_uva, d_host_sc_uva,
        pos_ids, T, Hkv, tail.tail_pages, d_blk_to_slot, d_hot_kv, d_hot_sc);
    qsa_k4v4_tail_scatter_kv_kernel<D, TailT, InT, 0><<<grid_tok, kThreads, 0, stream>>>(
        K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
        pos_ids, T, Hkv, tail.tail_pages, kv_row_stride);
}

// Fused Q/K RMSNorm + optional Partial IMRoPE(N_ROT=64 or 0 for NoPE) + Rolling Tail Scatter
// Drop-in tail-aware counterpart of `launch_qsa_fused_norm_rope_scatter_k4v4<256, 64>`!
// Mode filter for tail_pages == 1 multi-token boundary crossing (T <= 512):
//   FILTER_MODE = 0 : emit all Q/Gate + write all KV tokens to tail (normal path)
//   FILTER_MODE = 1 : KV-only (grid.y = Hkv), write ONLY tokens with (pos >> 9) < max_lp before flush
//   FILTER_MODE = 2 : emit all Q/Gate + write ONLY KV tokens with (pos >> 9) >= max_lp after flush
template <int D = 256, int N_ROT = 64, typename TailT = __half, int FILTER_MODE = 0>
static __global__ void __launch_bounds__((D == 256) ? 128 : 64, 6)
qsa_k4v4_tail_fused_norm_rope_scatter_kernel(
    const __nv_bfloat16* __restrict__ QG_in,   // [T, 2*Hq*D] (Q in [0..C_q), Gate in [C_q..2*C_q))
    const __nv_bfloat16* __restrict__ KV_in,   // [T, 2*Hkv*D] (K in [0..C_kv), V in [C_kv..2*C_kv))
    __nv_bfloat16* __restrict__ Q_out,         // [T, Hq, D]
    const float* __restrict__ q_gamma,         // [D]
    const float* __restrict__ k_gamma,         // [D]
    TailT* __restrict__ K_tail,                // [tail_pages, Hkv, 512, D]
    TailT* __restrict__ V_tail,                // [tail_pages, Hkv, 512, D]
    int32_t* __restrict__ tail_page_ids,       // [tail_pages]
    const int32_t* __restrict__ pos_ids,       // [T]
    int T, int Hq, int Hkv, int tail_pages,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    __nv_bfloat16* __restrict__ Gate_out = nullptr
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_tail_fused_norm_rope_scatter_kernel requires D == 128 or 256");
    static_assert(N_ROT == 0 || N_ROT == 64, "N_ROT must be 0 (NoPE) or 64 (Partial IMRoPE)");
    constexpr int kLanesPerTok = D / 8;
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid / kLanesPerTok; // 0..3
    const int lane_d     = tid % kLanesPerTok; // 0..31 or 0..15
    const int t          = static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    if (t >= T) return;

    const int  h     = static_cast<int>(blockIdx.y);
    const bool is_q  = (FILTER_MODE == 1) ? false : (h < Hq);
    const int  h_idx = is_q ? h : ((FILTER_MODE == 1) ? h : (h - Hq));
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane_d * 8;
    const int  pos   = __ldg(pos_ids + t);

    if constexpr (FILTER_MODE != 1) {
        if (is_q) {
            const __nv_bfloat16* q_src = QG_in + static_cast<size_t>(t) * (2 * C_q) + h_idx * D + d0;
            if (Gate_out != nullptr) {
                const uint4 g_raw = *reinterpret_cast<const uint4*>(q_src + C_q);
                *reinterpret_cast<uint4*>(Gate_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0) = g_raw;
            }
            float qv[8];
            detail::load_vec8_f32(q_src, qv);
            detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(qv, q_gamma, tid, lane_d, d0, pos, rope_theta, eps);
            detail::store_vec8_f32(Q_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0, qv);
            return;
        }
    }

    if (pos < 0 || h_idx >= Hkv) return;
    const int lp = pos >> 9;

    if constexpr (FILTER_MODE != 0) {
        int max_pos = __ldg(pos_ids + (T - 1));
        for (int i = 0; i < T - 1; ++i) {
            const int pi = __ldg(pos_ids + i);
            if (pi > max_pos) max_pos = pi;
        }
        const int max_lp = max_pos >> 9;
        if constexpr (FILTER_MODE == 1) {
            if (lp >= max_lp) return;
        } else {
            if (lp < max_lp) return;
        }
    }

    const size_t kv_in_off = static_cast<size_t>(t) * (2 * C_kv) + h_idx * D + d0;
    float kf[8];
    detail::load_vec8_f32(KV_in + kv_in_off, kf);
    detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(kf, k_gamma, tid, lane_d, d0, pos, rope_theta, eps);

    const int ring_slot = detail::ring_slot_of(lp, tail_pages);
    const int slot_tok  = pos & 511;
    const size_t tail_off =
        (((static_cast<size_t>(ring_slot) * Hkv + h_idx) * kPageTokens) + slot_tok) * D + d0;

    detail::store_vec8_f32(K_tail + tail_off, kf);
    detail::copy_vec8(V_tail + tail_off, KV_in + kv_in_off + C_kv);

    if (h_idx == 0 && lane_d == 0) {
        tail_page_ids[ring_slot] = lp;
    }
}

// Bulk / prefill fused Q/K RMSNorm + IMRoPE(64)/NoPE(0) + split History-to-K4V4 / Tail-to-FP16|BF16 scatter.
// History pages (< tail_start_page) go directly to H256/H128-K4V4; final `tail_pages` pages go directly to tail ring.
template <int D = 256, int N_ROT = 64, typename TailT = __half>
static __global__ void __launch_bounds__((D == 256) ? 128 : 64, 6)
qsa_k4v4_tail_fused_norm_rope_prefill_scatter_kernel(
    const __nv_bfloat16* __restrict__ QG_in,   // [T, 2*Hq*D] (Q in [0..C_q), Gate in [C_q..2*C_q))
    const __nv_bfloat16* __restrict__ KV_in,   // [T, 2*Hkv*D] (K in [0..C_kv), V in [C_kv..2*C_kv))
    __nv_bfloat16* __restrict__ Q_out,         // [T, Hq, D]
    const float* __restrict__ q_gamma,         // [D]
    const float* __restrict__ k_gamma,         // [D]
    TailT* __restrict__ K_tail,                // [tail_pages, Hkv, 512, D] (nullable if tail_pages == 0)
    TailT* __restrict__ V_tail,                // [tail_pages, Hkv, 512, D] (nullable if tail_pages == 0)
    int32_t* __restrict__ tail_page_ids,       // [tail_pages] (nullable if tail_pages == 0)
    uint8_t* __restrict__ KV_pages_k4v4,       // [P, Hkv, 128, D * 4] uint8_t
    float* __restrict__ KV_pages_sc,           // [P, Hkv, 128, 8] FP32
    const int32_t* __restrict__ page_table,    // [max_pages]
    const int32_t* __restrict__ pos_ids,       // [T]
    int T, int Hq, int Hkv, int tail_pages,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    __nv_bfloat16* __restrict__ Gate_out = nullptr
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_tail_fused_norm_rope_prefill_scatter_kernel requires D == 128 or 256");
    static_assert(N_ROT == 0 || N_ROT == 64, "N_ROT must be 0 (NoPE) or 64 (Partial IMRoPE)");
    constexpr int kLanesPerTok = D / 8;
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid / kLanesPerTok; // 0..3
    const int lane_d     = tid % kLanesPerTok; // 0..31 or 0..15
    const int t          = static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    if (t >= T) return;

    const int  h     = static_cast<int>(blockIdx.y);
    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane_d * 8;
    const int  pos   = __ldg(pos_ids + t);

    if (is_q) {
        const __nv_bfloat16* q_src = QG_in + static_cast<size_t>(t) * (2 * C_q) + h_idx * D + d0;
        if (Gate_out != nullptr) {
            const uint4 g_raw = *reinterpret_cast<const uint4*>(q_src + C_q);
            *reinterpret_cast<uint4*>(Gate_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0) = g_raw;
        }
        float qv[8];
        detail::load_vec8_f32(q_src, qv);
        detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(qv, q_gamma, tid, lane_d, d0, pos, rope_theta, eps);
        detail::store_vec8_f32(Q_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0, qv);
        return;
    }

    if (pos < 0 || h_idx >= Hkv) return;

    const int max_pos         = max(__ldg(pos_ids), __ldg(pos_ids + (T - 1)));
    const int max_lp          = max_pos >> 9;
    const int tail_start_page = (tail_pages > 0) ? max(0, max_lp - tail_pages + 1) : (max_lp + 1);
    const int lp              = pos >> 9;

    const size_t kv_in_off = static_cast<size_t>(t) * (2 * C_kv) + h_idx * D + d0;
    float kf[8];
    detail::load_vec8_f32(KV_in + kv_in_off, kf);
    detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(kf, k_gamma, tid, lane_d, d0, pos, rope_theta, eps);

    if (lp >= tail_start_page && tail_pages > 0) {
        const int ring_slot = detail::ring_slot_of(lp, tail_pages);
        const int slot_tok  = pos & 511;
        const size_t tail_off =
            (((static_cast<size_t>(ring_slot) * Hkv + h_idx) * kPageTokens) + slot_tok) * D + d0;
        detail::store_vec8_f32(K_tail + tail_off, kf);
        detail::copy_vec8(V_tail + tail_off, KV_in + kv_in_off + C_kv);
        if (h_idx == 0 && lane_d == 0) {
            tail_page_ids[ring_slot] = lp;
        }
    } else {
        float vf[8];
        detail::load_vec8_f32(KV_in + kv_in_off + C_kv, vf);
        const int phys_page   = __ldg(page_table + lp);
        const int blk_in_page = (pos & 511) >> 2;
        const int tok_in_blk  = pos & 3;
        detail::quantize_store_k4v4_token<D>(
            kf, vf, lane_d, KV_pages_k4v4, KV_pages_sc, phys_page, h_idx, Hkv, blk_in_page, tok_in_blk);
    }
}

template <int D = 256, int N_ROT = 64, typename TailT = __half>
inline void launch_qsa_k4v4_tail_fused_norm_rope_write_kv(
    const __nv_bfloat16* QG_in,
    const __nv_bfloat16* KV_in,
    __nv_bfloat16* Q_out,
    const float* q_gamma,
    const float* k_gamma,
    const RollingTailView<TailT>& tail,
    uint8_t* KV_pages_k4v4,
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
    constexpr int kThreads      = (D == 256) ? 128 : 64;
    constexpr int kFlushThreads = (D == 256) ? 256 : 128;
    const dim3 grid_all((T + 3) / 4, Hq + Hkv);

    if (tail.tail_pages <= 0) {
        // Pure K4V4 fallback (tail disabled)
        qsa_k4v4_tail_fused_norm_rope_prefill_scatter_kernel<D, N_ROT, TailT><<<grid_all, kThreads, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma,
            nullptr, nullptr, nullptr, KV_pages_k4v4, KV_pages_sc,
            page_table, pos_ids, T, Hq, Hkv, 0, rope_theta, eps, Gate_out);
        return;
    }

    if (T > kPageTokens) {
        // Bulk / prefill path: flush any pre-existing aged tail pages, then split-write directly
        if (Hkv > 0) {
            qsa_k4v4_flush_aged_tail_slots_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv, tail.tail_pages), kFlushThreads, 0, stream>>>(
                tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k4v4, KV_pages_sc,
                page_table, pos_ids, T, Hkv, tail.tail_pages);
        }
        qsa_k4v4_tail_fused_norm_rope_prefill_scatter_kernel<D, N_ROT, TailT><<<grid_all, kThreads, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma,
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k4v4, KV_pages_sc,
            page_table, pos_ids, T, Hq, Hkv, tail.tail_pages, rope_theta, eps, Gate_out);
        return;
    }

    if (tail.tail_pages == 1 && T > 1) {
        // Single-page tail with multi-token batch that may straddle a 512-token boundary:
        // (1) finish old-page KV tokens -> (2) flush old page if needed -> (3) emit Q/Gate + new-page KV tokens
        if (Hkv > 0) {
            qsa_k4v4_tail_fused_norm_rope_scatter_kernel<D, N_ROT, TailT, 1><<<dim3((T + 3) / 4, Hkv), kThreads, 0, stream>>>(
                QG_in, KV_in, Q_out, q_gamma, k_gamma, tail.K_tail, tail.V_tail, tail.tail_page_ids,
                pos_ids, T, Hq, Hkv, tail.tail_pages, rope_theta, eps, Gate_out);
            qsa_k4v4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), kFlushThreads, 0, stream>>>(
                tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k4v4, KV_pages_sc,
                page_table, pos_ids, T, Hkv, tail.tail_pages);
        }
        qsa_k4v4_tail_fused_norm_rope_scatter_kernel<D, N_ROT, TailT, 2><<<grid_all, kThreads, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hq, Hkv, tail.tail_pages, rope_theta, eps, Gate_out);
        return;
    }

    // Fast decode / speculative-verify path (tail_pages >= 2 with T <= 512, or tail_pages == 1 with T == 1):
    if (Hkv > 0) {
        qsa_k4v4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), kFlushThreads, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k4v4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages);
    }
    qsa_k4v4_tail_fused_norm_rope_scatter_kernel<D, N_ROT, TailT, 0><<<grid_all, kThreads, 0, stream>>>(
        QG_in, KV_in, Q_out, q_gamma, k_gamma, tail.K_tail, tail.V_tail, tail.tail_page_ids,
        pos_ids, T, Hq, Hkv, tail.tail_pages, rope_theta, eps, Gate_out);
}

// ============================================================================
// 5d) Tail-Aware Split-KV Decode Attention (`qsa_k4v4_tail_decode_split` + `reduce`)
//     - Dense mode: bandwidth-balanced split partitioning into pure K4V4 history splits
//       and pure FP16/BF16 tail splits (ZERO inner-loop tail branches, ZERO extra regs!)
//     - Sparse mode: two-pass history + tail with L1-resident part_o staging (ZERO extra regs!)
//     - Each tail split rotates its FP32 accumulator O_tail ONCE via orthogonal WHT
//       so history + tail combine seamlessly in H256/H128 space via exact online softmax!
//     - Supports D=256 and D=128, TailT=__half and __nv_bfloat16, dense and sparse,
//       arbitrary Hkv/gqa, up to 128 splits, 0 B spills, 0 [R+UR] SASS traps!
// ============================================================================
namespace detail {

// Inner K4V4 block update for D=256 (m_i in log2 domain; q_sc_scaled2 already multiplied by kLog2e)
__device__ __forceinline__ void k4v4_block_step_d256(
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    int page_id, int blk_in_page, int hkv, int Hkv,
    int kv_base_pos, int causal_len,
    int lane,
    int32_t q8_a, int32_t q8_b, int32_t q_bias, float q_sc_scaled2,
    float (&o8)[8], float& m_i, float& l_i
) {
    const size_t blk_idx    = (static_cast<size_t>(page_id) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
    const uint32_t* blk_u32 = KV_pages_k4v4 + blk_idx * 256;
    const float* sc_ptr     = KV_pages_sc + blk_idx * 8;
    const float4 k_sc4      = __ldg(reinterpret_cast<const float4*>(sc_ptr));
    const float4 v_sc4      = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));

    // Pre-issue V4 loads in parallel with K4 loads (single 1 KB DRAM burst)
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
        const float d0 = static_cast<float>(id0 - q_bias) * (q_sc_scaled2 * k_sc4.x);
        const float d1 = static_cast<float>(id1 - q_bias) * (q_sc_scaled2 * k_sc4.y);
        const float d2 = static_cast<float>(id2 - q_bias) * (q_sc_scaled2 * k_sc4.z);
        const float d3 = static_cast<float>(id3 - q_bias) * (q_sc_scaled2 * k_sc4.w);

        const float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
        m_new   = fmaxf(m_i, m_blk);
        exp_old = (l_i > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_i - m_new) : 0.0f;
        w0 = qsa_k4v4_detail::ex2_approx(d0 - m_new);
        w1 = qsa_k4v4_detail::ex2_approx(d1 - m_new);
        w2 = qsa_k4v4_detail::ex2_approx(d2 - m_new);
        w3 = qsa_k4v4_detail::ex2_approx(d3 - m_new);
    } else {
        float d0 = -1e30f, d1 = -1e30f, d2 = -1e30f, d3 = -1e30f;
        if (kv_base_pos + 0 < causal_len) {
            const uint32_t k0 = __ldg(blk_u32 + 0 + lane);
            int32_t id = __dp4a(q8_b, static_cast<int32_t>((k0 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k0 & 0x0F0F0F0Fu), 0));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) id += __shfl_xor_sync(0xffffffffu, id, o);
            d0 = static_cast<float>(id - q_bias) * (q_sc_scaled2 * k_sc4.x);
        }
        if (kv_base_pos + 1 < causal_len) {
            const uint32_t k1 = __ldg(blk_u32 + 32 + lane);
            int32_t id = __dp4a(q8_b, static_cast<int32_t>((k1 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k1 & 0x0F0F0F0Fu), 0));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) id += __shfl_xor_sync(0xffffffffu, id, o);
            d1 = static_cast<float>(id - q_bias) * (q_sc_scaled2 * k_sc4.y);
        }
        if (kv_base_pos + 2 < causal_len) {
            const uint32_t k2 = __ldg(blk_u32 + 64 + lane);
            int32_t id = __dp4a(q8_b, static_cast<int32_t>((k2 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k2 & 0x0F0F0F0Fu), 0));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) id += __shfl_xor_sync(0xffffffffu, id, o);
            d2 = static_cast<float>(id - q_bias) * (q_sc_scaled2 * k_sc4.z);
        }
        if (kv_base_pos + 3 < causal_len) {
            const uint32_t k3 = __ldg(blk_u32 + 96 + lane);
            int32_t id = __dp4a(q8_b, static_cast<int32_t>((k3 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k3 & 0x0F0F0F0Fu), 0));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) id += __shfl_xor_sync(0xffffffffu, id, o);
            d3 = static_cast<float>(id - q_bias) * (q_sc_scaled2 * k_sc4.w);
        }
        const float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
        m_new   = fmaxf(m_i, m_blk);
        exp_old = (l_i > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_i - m_new) : 0.0f;
        w0 = (kv_base_pos + 0 < causal_len) ? qsa_k4v4_detail::ex2_approx(d0 - m_new) : 0.0f;
        w1 = (kv_base_pos + 1 < causal_len) ? qsa_k4v4_detail::ex2_approx(d1 - m_new) : 0.0f;
        w2 = (kv_base_pos + 2 < causal_len) ? qsa_k4v4_detail::ex2_approx(d2 - m_new) : 0.0f;
        w3 = (kv_base_pos + 3 < causal_len) ? qsa_k4v4_detail::ex2_approx(d3 - m_new) : 0.0f;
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

// Inner K4V4 block update for D=128 (2 half-warps process 2 tokens in parallel; sum at end of loop!)
__device__ __forceinline__ void k4v4_block_step_d128(
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    int page_id, int blk_in_page, int hkv, int Hkv,
    int kv_base_pos, int causal_len,
    int lane, int half_id,
    int32_t q8_a, int32_t q8_b, int32_t q_bias, float q_sc_scaled2,
    float (&o8)[8], float& m_i, float& l_i
) {
    const size_t blk_idx    = (static_cast<size_t>(page_id) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
    const uint32_t* blk_u32 = KV_pages_k4v4 + blk_idx * 128;
    const float* sc_ptr     = KV_pages_sc + blk_idx * 8;
    const float4 k_sc4      = __ldg(reinterpret_cast<const float4*>(sc_ptr));
    const float4 v_sc4      = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));

    // Half-warp 0 (lane 0..15) loads tok 0 & 2; half-warp 1 (lane 16..31) loads tok 1 & 3!
    const uint32_t k01 = __ldg(blk_u32 +  0 + lane);
    const uint32_t k23 = __ldg(blk_u32 + 32 + lane);
    const uint32_t v01 = __ldg(blk_u32 + 64 + lane);
    const uint32_t v23 = __ldg(blk_u32 + 96 + lane);

    int32_t id_a = __dp4a(q8_b, static_cast<int32_t>((k01 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k01 & 0x0F0F0F0Fu), 0));
    int32_t id_b = __dp4a(q8_b, static_cast<int32_t>((k23 >> 4) & 0x0F0F0F0Fu), __dp4a(q8_a, static_cast<int32_t>(k23 & 0x0F0F0F0Fu), 0));
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        id_a += __shfl_xor_sync(0xffffffffu, id_a, o);
        id_b += __shfl_xor_sync(0xffffffffu, id_b, o);
    }
    const int32_t peer_a = __shfl_xor_sync(0xffffffffu, id_a, 16);
    const int32_t peer_b = __shfl_xor_sync(0xffffffffu, id_b, 16);
    const int32_t id0 = (half_id == 0) ? id_a   : peer_a;
    const int32_t id1 = (half_id == 0) ? peer_a : id_a;
    const int32_t id2 = (half_id == 0) ? id_b   : peer_b;
    const int32_t id3 = (half_id == 0) ? peer_b : id_b;

    const bool ok0 = (kv_base_pos + 0 < causal_len);
    const bool ok1 = (kv_base_pos + 1 < causal_len);
    const bool ok2 = (kv_base_pos + 2 < causal_len);
    const bool ok3 = (kv_base_pos + 3 < causal_len);

    const float d0 = ok0 ? (static_cast<float>(id0 - q_bias) * (q_sc_scaled2 * k_sc4.x)) : -1e30f;
    const float d1 = ok1 ? (static_cast<float>(id1 - q_bias) * (q_sc_scaled2 * k_sc4.y)) : -1e30f;
    const float d2 = ok2 ? (static_cast<float>(id2 - q_bias) * (q_sc_scaled2 * k_sc4.z)) : -1e30f;
    const float d3 = ok3 ? (static_cast<float>(id3 - q_bias) * (q_sc_scaled2 * k_sc4.w)) : -1e30f;

    const float m_blk   = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
    const float m_new   = fmaxf(m_i, m_blk);
    const float exp_old = (l_i > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_i - m_new) : 0.0f;
    const float w0 = ok0 ? qsa_k4v4_detail::ex2_approx(d0 - m_new) : 0.0f;
    const float w1 = ok1 ? qsa_k4v4_detail::ex2_approx(d1 - m_new) : 0.0f;
    const float w2 = ok2 ? qsa_k4v4_detail::ex2_approx(d2 - m_new) : 0.0f;
    const float w3 = ok3 ? qsa_k4v4_detail::ex2_approx(d3 - m_new) : 0.0f;

    const float we_a = (half_id == 0) ? (w0 * v_sc4.x) : (w1 * v_sc4.y);
    const float we_b = (half_id == 0) ? (w2 * v_sc4.z) : (w3 * v_sc4.w);
    const float bias_hw = -8.0f * (we_a + we_b);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] = fmaf(o8[i], exp_old, bias_hw);

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        constexpr int sh_tbl[8] = {0, 16, 4, 20, 8, 24, 12, 28};
        const int sh = sh_tbl[p];
        float acc = fmaf(we_a, static_cast<float>((v01 >> sh) & 0xFu), o8[p]);
        o8[p]     = fmaf(we_b, static_cast<float>((v23 >> sh) & 0xFu), acc);
    }

    l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
    m_i = m_new;
}

// Pipelined FP16/BF16 tail block update for D=256:
//   - Native FP16x2/BF16x2 `__hfma2` K-dot (4 ops/tok, 4 Q regs!)
//   - Pre-issues all 4 K_tail uint4 loads in ONE burst + 1 interleaved 4-way warp reduction
//   - Pre-issues V_tail uint4 loads BEFORE shuffle + softmax to hide HBM latency!
template <typename TailT>
__device__ __forceinline__ void tail_block_step_d256(
    const TailT* __restrict__ K_tail,
    const TailT* __restrict__ V_tail,
    int ring_slot, int blk_in_page, int hkv, int Hkv,
    int kv_base_pos, int causal_len,
    int lane,
    const PackedTailQ4<TailT>& pq,
    float (&o8)[8], float& m_i, float& l_i
) {
    const int slot0 = blk_in_page << 2;
    const size_t base_off =
        (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot0) * 256 + lane * 8;

    auto accum_u4_v = [&](float w, uint4 raw) {
        if constexpr (is_fp16<TailT>::value) {
            const auto* h2 = reinterpret_cast<const __half2*>(&raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __half22float2(h2[p]);
                o8[p * 2 + 0] = fmaf(w, f.x, o8[p * 2 + 0]);
                o8[p * 2 + 1] = fmaf(w, f.y, o8[p * 2 + 1]);
            }
        } else {
            const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(b2[p]);
                o8[p * 2 + 0] = fmaf(w, f.x, o8[p * 2 + 0]);
                o8[p * 2 + 1] = fmaf(w, f.y, o8[p * 2 + 1]);
            }
        }
    };

    if (kv_base_pos + 3 < causal_len) {
        // 1) Pre-issue all 4 K_tail uint4 loads simultaneously
        const uint4 kr0 = __ldg(reinterpret_cast<const uint4*>(K_tail + base_off + 0 * 256));
        const uint4 kr1 = __ldg(reinterpret_cast<const uint4*>(K_tail + base_off + 1 * 256));
        const uint4 kr2 = __ldg(reinterpret_cast<const uint4*>(K_tail + base_off + 2 * 256));
        const uint4 kr3 = __ldg(reinterpret_cast<const uint4*>(K_tail + base_off + 3 * 256));

        float d0 = dot_packed_u4_local(pq, kr0);
        float d1 = dot_packed_u4_local(pq, kr1);
        float d2 = dot_packed_u4_local(pq, kr2);
        float d3 = dot_packed_u4_local(pq, kr3);

        // 2) Pre-issue V_tail uint4 loads BEFORE shuffle + softmax (kr0..3 are now dead!)
        const uint4 vr0 = __ldg(reinterpret_cast<const uint4*>(V_tail + base_off + 0 * 256));
        const uint4 vr1 = __ldg(reinterpret_cast<const uint4*>(V_tail + base_off + 1 * 256));
        const uint4 vr2 = __ldg(reinterpret_cast<const uint4*>(V_tail + base_off + 2 * 256));
        const uint4 vr3 = __ldg(reinterpret_cast<const uint4*>(V_tail + base_off + 3 * 256));

        // 3) Single interleaved 4-way warp reduction
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o);
            d2 += __shfl_xor_sync(0xffffffffu, d2, o);
            d3 += __shfl_xor_sync(0xffffffffu, d3, o);
        }

        const float m_blk   = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
        const float m_new   = fmaxf(m_i, m_blk);
        const float exp_old = (l_i > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_i - m_new) : 0.0f;
        const float w0 = qsa_k4v4_detail::ex2_approx(d0 - m_new);
        const float w1 = qsa_k4v4_detail::ex2_approx(d1 - m_new);
        const float w2 = qsa_k4v4_detail::ex2_approx(d2 - m_new);
        const float w3 = qsa_k4v4_detail::ex2_approx(d3 - m_new);

        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

        accum_u4_v(w0, vr0);
        accum_u4_v(w1, vr1);
        accum_u4_v(w2, vr2);
        accum_u4_v(w3, vr3);

        l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
        m_i = m_new;
    } else {
        const bool ok0 = (kv_base_pos + 0 < causal_len);
        const bool ok1 = (kv_base_pos + 1 < causal_len);
        const bool ok2 = (kv_base_pos + 2 < causal_len);
        const bool ok3 = (kv_base_pos + 3 < causal_len);
        float d0 = ok0 ? dot_tail_tok_d256(pq, K_tail + base_off + 0 * 256) : -1e30f;
        float d1 = ok1 ? dot_tail_tok_d256(pq, K_tail + base_off + 1 * 256) : -1e30f;
        float d2 = ok2 ? dot_tail_tok_d256(pq, K_tail + base_off + 2 * 256) : -1e30f;
        float d3 = ok3 ? dot_tail_tok_d256(pq, K_tail + base_off + 3 * 256) : -1e30f;

        const float m_blk   = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
        const float m_new   = fmaxf(m_i, m_blk);
        const float exp_old = (l_i > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_i - m_new) : 0.0f;
        const float w0 = ok0 ? qsa_k4v4_detail::ex2_approx(d0 - m_new) : 0.0f;
        const float w1 = ok1 ? qsa_k4v4_detail::ex2_approx(d1 - m_new) : 0.0f;
        const float w2 = ok2 ? qsa_k4v4_detail::ex2_approx(d2 - m_new) : 0.0f;
        const float w3 = ok3 ? qsa_k4v4_detail::ex2_approx(d3 - m_new) : 0.0f;

        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

        if (ok0) accum_tail_v_d256(o8, w0, V_tail + base_off + 0 * 256);
        if (ok1) accum_tail_v_d256(o8, w1, V_tail + base_off + 1 * 256);
        if (ok2) accum_tail_v_d256(o8, w2, V_tail + base_off + 2 * 256);
        if (ok3) accum_tail_v_d256(o8, w3, V_tail + base_off + 3 * 256);

        l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
        m_i = m_new;
    }
}

// Inner FP16/BF16 tail block update for D=128 (2 half-warps evaluate 2 tokens in parallel!)
template <typename TailT>
__device__ __forceinline__ void tail_block_step_d128(
    const TailT* __restrict__ K_tail,
    const TailT* __restrict__ V_tail,
    int ring_slot, int blk_in_page, int hkv, int Hkv,
    int kv_base_pos, int causal_len,
    int lane16, int half_id,
    const PackedTailQ4<TailT>& pq,
    float (&o8)[8], float& m_i, float& l_i
) {
    const int slot0 = blk_in_page << 2;
    const size_t base_off =
        (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot0) * 128 + lane16 * 8;

    const bool ok_a = (kv_base_pos + half_id     < causal_len);
    const bool ok_b = (kv_base_pos + 2 + half_id < causal_len);

    float d0, d1, d2, d3;
    dot_tail_pair_d128(pq, K_tail + base_off + static_cast<size_t>(half_id) * 128,     ok_a, half_id, d0, d1);
    dot_tail_pair_d128(pq, K_tail + base_off + static_cast<size_t>(2 + half_id) * 128, ok_b, half_id, d2, d3);

    const bool ok0 = (kv_base_pos + 0 < causal_len);
    const bool ok1 = (kv_base_pos + 1 < causal_len);
    const bool ok2 = (kv_base_pos + 2 < causal_len);
    const bool ok3 = (kv_base_pos + 3 < causal_len);

    const float m_blk   = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
    const float m_new   = fmaxf(m_i, m_blk);
    const float exp_old = (l_i > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_i - m_new) : 0.0f;
    const float w0 = ok0 ? qsa_k4v4_detail::ex2_approx(d0 - m_new) : 0.0f;
    const float w1 = ok1 ? qsa_k4v4_detail::ex2_approx(d1 - m_new) : 0.0f;
    const float w2 = ok2 ? qsa_k4v4_detail::ex2_approx(d2 - m_new) : 0.0f;
    const float w3 = ok3 ? qsa_k4v4_detail::ex2_approx(d3 - m_new) : 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

    const float wa = (half_id == 0) ? w0 : w1;
    const float wb = (half_id == 0) ? w2 : w3;
    if (ok_a) accum_tail_v_d256(o8, wa, V_tail + base_off + static_cast<size_t>(half_id) * 128);
    if (ok_b) accum_tail_v_d256(o8, wb, V_tail + base_off + static_cast<size_t>(2 + half_id) * 128);

    l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
    m_i = m_new;
}

// Prepare quantized WHT(Q) for K4V4 __dp4a path (D=256 or D=128)
template <int D>
__device__ __forceinline__ void prepare_q_k4v4(
    const __nv_bfloat16* __restrict__ q_ptr,
    int lane_d,
    float scale_log2e,
    int32_t& q8_a, int32_t& q8_b, int32_t& q_bias, float& q_sc_scaled2
) {
    float qf[8];
    load_vec8_f32(q_ptr, qf);
    wht_dim_8<D>(qf, lane_d);

    float qamax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qamax = fmaxf(qamax, fabsf(qf[i]));
    constexpr int kRedInit = (D == 256) ? 16 : 8;
    #pragma unroll
    for (int o = kRedInit; o > 0; o >>= 1) {
        qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));
    }

    const float q_sc  = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
    const float q_inv = 1.0f / q_sc;
    q_sc_scaled2      = q_sc * scale_log2e;

    const int i0 = max(-127, min(127, __float2int_rn(qf[0] * q_inv)));
    const int i1 = max(-127, min(127, __float2int_rn(qf[1] * q_inv)));
    const int i2 = max(-127, min(127, __float2int_rn(qf[2] * q_inv)));
    const int i3 = max(-127, min(127, __float2int_rn(qf[3] * q_inv)));
    const int i4 = max(-127, min(127, __float2int_rn(qf[4] * q_inv)));
    const int i5 = max(-127, min(127, __float2int_rn(qf[5] * q_inv)));
    const int i6 = max(-127, min(127, __float2int_rn(qf[6] * q_inv)));
    const int i7 = max(-127, min(127, __float2int_rn(qf[7] * q_inv)));

    q8_a = static_cast<int32_t>((i0 & 0xFF) | ((i4 & 0xFF) << 8) | ((i1 & 0xFF) << 16) | ((i5 & 0xFF) << 24));
    q8_b = static_cast<int32_t>((i2 & 0xFF) | ((i6 & 0xFF) << 8) | ((i3 & 0xFF) << 16) | ((i7 & 0xFF) << 24));

    int32_t q_sum = (i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7);
    #pragma unroll
    for (int o = kRedInit; o > 0; o >>= 1) {
        q_sum += __shfl_xor_sync(0xffffffffu, q_sum, o);
    }
    q_bias = q_sum << 3;
}

} // namespace detail

// Tail-Aware Split-KV Decode Kernel
template <int D = 256, typename TailT = __half>
__global__ void __launch_bounds__(512, 1)
qsa_k4v4_tail_decode_split_kernel(
    const __nv_bfloat16* __restrict__ Q,            // [T, Hq, D]
    const uint32_t* __restrict__ KV_pages_k4v4,     // [P, Hkv, 128, D] u32
    const float* __restrict__ KV_pages_sc,          // [P, Hkv, 128, 8] FP32
    RollingTailConstView<TailT> tail,               // uncompressed FP16/BF16 rolling tail ring
    const int32_t* __restrict__ page_table,         // [max_pages]
    const int32_t* __restrict__ pos_ids,            // [T]
    const int32_t* __restrict__ sparse_blocks,      // optional [T, n_sparse_blocks]; nullptr = dense
    int n_sparse_blocks,
    float* __restrict__ part_m,                     // [T, Hq, S_splits]
    float* __restrict__ part_l,                     // [T, Hq, S_splits]
    float* __restrict__ part_o,                     // [T, Hq, S_splits, D] (in WHT space)
    int T, int Hq, int Hkv,
    float scale,
    int S_splits,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_tail_decode_split_kernel requires D == 128 or 256");
    constexpr float kLog2e = 1.44269504088896340736f;
    constexpr float kLn2   = 0.69314718055994530942f;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 16) ? 1 : ((gqa + 7) >> 3);
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int sp       = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int hq_grp   = (n_hq_grp == 1) ? 0     : (lin_x - sp * n_hq_grp);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int t        = static_cast<int>(blockIdx.z);
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int hq_sub0  = (n_hq_grp == 1) ? 0 : (hq_grp * 8);
    const int hq_cnt   = (n_hq_grp == 1) ? gqa : min(8, gqa - hq_sub0);
    if (t >= T || hkv >= Hkv || warp >= hq_cnt || sp >= S_splits) return;

    const int hq        = hkv * gqa + hq_sub0 + warp;
    const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * S_splits + sp;

    const int causal_len = __ldg(pos_ids + t) + 1;
    if (causal_len <= 0) {
        if (lane == 0) {
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        return;
    }

    // Load resident tail page IDs into scalar registers (zero local memory / spills!)
    const int tp_cnt = (tail.K_tail != nullptr && tail.V_tail != nullptr && tail.tail_page_ids != nullptr)
                       ? tail.tail_pages : 0;
    const int32_t tp0 = (tp_cnt > 0) ? __ldg(tail.tail_page_ids + 0) : -1;
    const int32_t tp1 = (tp_cnt > 1) ? __ldg(tail.tail_page_ids + 1) : -1;
    const int32_t tp2 = (tp_cnt > 2) ? __ldg(tail.tail_page_ids + 2) : -1;
    const int32_t tp3 = (tp_cnt > 3) ? __ldg(tail.tail_page_ids + 3) : -1;

    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int lane_d      = (D == 256) ? lane : (lane & 15);
    const int half_id     = (D == 256) ? 0    : (lane >> 4);
    const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(t) * Hq + hq) * D + lane_d * 8;
    const float scale_log2e    = scale * kLog2e;

    // ------------------------------------------------------------------------
    // PATH A: Dense causal attention -> homogeneous history vs tail splits!
    // ------------------------------------------------------------------------
    if (!use_sparse) {
        const int total_blks = (causal_len + 3) >> 2;
        const int p_cur      = (causal_len - 1) >> 9;

        // Detect exact contiguous suffix of logical pages resident in the FP16/BF16 tail
        int tail_first_page = p_cur + 1;
        if (tp_cnt > 0) {
            for (int k = 0; k < kMaxTailPages; ++k) {
                if (k >= tp_cnt) break;
                const int lp = p_cur - k;
                if (lp < 0) break;
                const int slot = detail::ring_slot_of(lp, tp_cnt);
                if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                    tail_first_page = lp;
                } else {
                    break;
                }
            }
        }

        const int hist_blks = min(total_blks, tail_first_page * kBlocksPerPage);

        // Exact uniform block partitioning across [0, total_blks):
        //   - Splits strictly < hist_blks run 100% pure K4V4 history (zero tail overhead)
        //   - Splits strictly >= hist_blks run 100% pure pipelined FP16/BF16 tail
        //   - At most ONE boundary split straddles hist_blks -> zero history split starvation!
        const int g_beg = (sp * total_blks) / S_splits;
        const int g_end = ((sp + 1) * total_blks) / S_splits;
        if (g_beg >= g_end) {
            if (lane == 0) {
                part_m[sp_idx] = -1e30f;
                part_l[sp_idx] = 0.0f;
            }
            return;
        }

        const int h_beg = g_beg;
        const int h_end = min(g_end, hist_blks);
        const int t_beg = max(g_beg, hist_blks);
        const int t_end = g_end;
        const bool run_hist = (h_beg < h_end);
        const bool run_tail = (t_beg < t_end);

        float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float m_i   = -1e30f;
        float l_i   = 0.0f;

        // Subpath A1: Compressed H256/H128-K4V4 history range [h_beg, h_end)
        if (run_hist) {
            int32_t q8_a, q8_b, q_bias;
            float q_sc_scaled2;
            detail::prepare_q_k4v4<D>(q_ptr, lane_d, scale_log2e, q8_a, q8_b, q_bias, q_sc_scaled2);

            for (int blk_id = h_beg; blk_id < h_end; ++blk_id) {
                const int kv_base_pos = blk_id << 2;
                const int phys_blk    = (blk_phys_slots != nullptr) ? __ldg(blk_phys_slots + blk_id) : blk_id;
                const int page_id     = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
                const int blk_in_page = phys_blk & 127;

                if constexpr (D == 256) {
                    detail::k4v4_block_step_d256(
                        KV_pages_k4v4, KV_pages_sc, page_id, blk_in_page, hkv, Hkv,
                        kv_base_pos, causal_len, lane, q8_a, q8_b, q_bias, q_sc_scaled2, o8, m_i, l_i);
                } else {
                    detail::k4v4_block_step_d128(
                        KV_pages_k4v4, KV_pages_sc, page_id, blk_in_page, hkv, Hkv,
                        kv_base_pos, causal_len, lane, half_id, q8_a, q8_b, q_bias, q_sc_scaled2, o8, m_i, l_i);
                }
            }
            if constexpr (D == 128) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o8[i] += __shfl_xor_sync(0xffffffffu, o8[i], 16);
            }
        }

        // If this boundary split covers BOTH history and tail, stage history O into L1-resident part_o
        float m_h = m_i, l_h = l_i;
        if (run_hist && run_tail && l_h > 0.0f) {
            if (D == 256 || half_id == 0) {
                float* op = part_o + sp_idx * D + lane_d * 8;
                reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
                reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) o8[i] = 0.0f;
            m_i = -1e30f;
            l_i = 0.0f;
        }

        // Subpath A2: Uncompressed FP16/BF16 tail range [t_beg, t_end) (native FP16x2/BF16x2 K-dot + FP32 V!)
        if (run_tail) {
            const detail::PackedTailQ4<TailT> pq = detail::load_packed_tail_q4<TailT>(q_ptr, scale_log2e);

            for (int blk_id = t_beg; blk_id < t_end; ++blk_id) {
                const int lp          = blk_id >> 7;
                const int ring_slot   = detail::ring_slot_of(lp, tp_cnt);
                const int blk_in_page = blk_id & 127;
                const int kv_base_pos = blk_id << 2;

                if constexpr (D == 256) {
                    detail::tail_block_step_d256(
                        tail.K_tail, tail.V_tail, ring_slot, blk_in_page, hkv, Hkv,
                        kv_base_pos, causal_len, lane, pq, o8, m_i, l_i);
                } else {
                    detail::tail_block_step_d128(
                        tail.K_tail, tail.V_tail, ring_slot, blk_in_page, hkv, Hkv,
                        kv_base_pos, causal_len, lane_d, half_id, pq, o8, m_i, l_i);
                }
            }
            if constexpr (D == 128) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o8[i] += __shfl_xor_sync(0xffffffffu, o8[i], 16);
            }
            // Rotate O_tail into H256/H128 space ONCE so reducer combines history + tail identically!
            if (l_i > 0.0f) {
                detail::wht_dim_8<D>(o8, lane_d);
            }
        }

        // Merge if S_splits == 1 ran both history and tail
        if (run_hist && run_tail && l_h > 0.0f) {
            if (l_i > 0.0f) {
                const float m_comb = fmaxf(m_h, m_i);
                const float wh     = qsa_k4v4_detail::ex2_approx(m_h - m_comb);
                const float wt     = qsa_k4v4_detail::ex2_approx(m_i - m_comb);
                if (D == 256 || half_id == 0) {
                    const float* op = part_o + sp_idx * D + lane_d * 8;
                    const float4 h0 = reinterpret_cast<const float4*>(op)[0];
                    const float4 h1 = reinterpret_cast<const float4*>(op)[1];
                    o8[0] = fmaf(h0.x, wh, o8[0] * wt); o8[1] = fmaf(h0.y, wh, o8[1] * wt);
                    o8[2] = fmaf(h0.z, wh, o8[2] * wt); o8[3] = fmaf(h0.w, wh, o8[3] * wt);
                    o8[4] = fmaf(h1.x, wh, o8[4] * wt); o8[5] = fmaf(h1.y, wh, o8[5] * wt);
                    o8[6] = fmaf(h1.z, wh, o8[6] * wt); o8[7] = fmaf(h1.w, wh, o8[7] * wt);
                }
                l_i = l_h * wh + l_i * wt;
                m_i = m_comb;
            } else {
                // Only history contributed; already in part_o!
                if (lane == 0) {
                    part_m[sp_idx] = m_h * kLn2;
                    part_l[sp_idx] = l_h;
                }
                return;
            }
        }

        if (lane == 0) {
            part_m[sp_idx] = (l_i > 0.0f) ? (m_i * kLn2) : -1e30f;
            part_l[sp_idx] = l_i;
        }
        if (l_i > 0.0f && (D == 256 || half_id == 0)) {
            float* op = part_o + sp_idx * D + lane_d * 8;
            reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
            reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
        }
        return;
    }

    // ------------------------------------------------------------------------
    // PATH B: Sparse Top-K attention -> two-pass history + tail (0 extra regs!)
    // ------------------------------------------------------------------------
    const int total_blks = n_sparse_blocks;
    const int blk_beg    = (sp * total_blks) / S_splits;
    const int blk_end    = ((sp + 1) * total_blks) / S_splits;
    if (blk_beg >= blk_end) {
        if (lane == 0) {
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        return;
    }

    const int32_t* sblk_row = sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks;
    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_h = -1e30f, l_h = 0.0f;
    bool any_hist = (tp_cnt == 0);
    bool any_tail = false;

    if (tp_cnt > 0) {
        for (int bi = blk_beg; bi < blk_end; ++bi) {
            const int blk_id = __ldg(sblk_row + bi);
            if (blk_id < 0 || (blk_id << 2) >= causal_len) continue;
            const int lp   = blk_id >> 7;
            const int slot = detail::ring_slot_of(lp, tp_cnt);
            if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                any_tail = true;
            } else {
                any_hist = true;
            }
            if (any_hist && any_tail) break;
        }
    }

    if (any_hist) {
        int32_t q8_a, q8_b, q_bias;
        float q_sc_scaled2;
        detail::prepare_q_k4v4<D>(q_ptr, lane_d, scale_log2e, q8_a, q8_b, q_bias, q_sc_scaled2);

        for (int bi = blk_beg; bi < blk_end; ++bi) {
            const int blk_id = __ldg(sblk_row + bi);
            if (blk_id < 0) continue;
            const int kv_base_pos = blk_id << 2;
            if (kv_base_pos >= causal_len) continue;

            if (any_tail) {
                const int lp   = blk_id >> 7;
                const int slot = detail::ring_slot_of(lp, tp_cnt);
                if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) continue;
            }

            const int phys_blk = (blk_phys_slots != nullptr)
                ? __ldg(blk_phys_slots + static_cast<size_t>(t) * n_sparse_blocks + bi)
                : blk_id;
            const int page_id     = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
            const int blk_in_page = phys_blk & 127;

            if constexpr (D == 256) {
                detail::k4v4_block_step_d256(
                    KV_pages_k4v4, KV_pages_sc, page_id, blk_in_page, hkv, Hkv,
                    kv_base_pos, causal_len, lane, q8_a, q8_b, q_bias, q_sc_scaled2, o8, m_h, l_h);
            } else {
                detail::k4v4_block_step_d128(
                    KV_pages_k4v4, KV_pages_sc, page_id, blk_in_page, hkv, Hkv,
                    kv_base_pos, causal_len, lane, half_id, q8_a, q8_b, q_bias, q_sc_scaled2, o8, m_h, l_h);
            }
        }
        if constexpr (D == 128) {
            if (l_h > 0.0f) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o8[i] += __shfl_xor_sync(0xffffffffu, o8[i], 16);
            }
        }
    }

    if (!any_tail) {
        if (lane == 0) {
            part_m[sp_idx] = (l_h > 0.0f) ? (m_h * kLn2) : -1e30f;
            part_l[sp_idx] = l_h;
        }
        if (l_h > 0.0f && (D == 256 || half_id == 0)) {
            float* op = part_o + sp_idx * D + lane_d * 8;
            reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
            reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
        }
        return;
    }

    // Stage history partial output to L1-resident part_o so tail pass reuses o8[8] with 0 extra regs
    if (l_h > 0.0f && (D == 256 || half_id == 0)) {
        float* op = part_o + sp_idx * D + lane_d * 8;
        reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
        reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] = 0.0f;
    float m_t = -1e30f, l_t = 0.0f;

    {
        const detail::PackedTailQ4<TailT> pq = detail::load_packed_tail_q4<TailT>(q_ptr, scale_log2e);

        for (int bi = blk_beg; bi < blk_end; ++bi) {
            const int blk_id = __ldg(sblk_row + bi);
            if (blk_id < 0) continue;
            const int kv_base_pos = blk_id << 2;
            if (kv_base_pos >= causal_len) continue;

            const int lp   = blk_id >> 7;
            const int slot = detail::ring_slot_of(lp, tp_cnt);
            if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) != lp) continue;

            const int blk_in_page = blk_id & 127;
            if constexpr (D == 256) {
                detail::tail_block_step_d256(
                    tail.K_tail, tail.V_tail, slot, blk_in_page, hkv, Hkv,
                    kv_base_pos, causal_len, lane, pq, o8, m_t, l_t);
            } else {
                detail::tail_block_step_d128(
                    tail.K_tail, tail.V_tail, slot, blk_in_page, hkv, Hkv,
                    kv_base_pos, causal_len, lane_d, half_id, pq, o8, m_t, l_t);
            }
        }
        if constexpr (D == 128) {
            if (l_t > 0.0f) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o8[i] += __shfl_xor_sync(0xffffffffu, o8[i], 16);
            }
        }
        if (l_t > 0.0f) {
            detail::wht_dim_8<D>(o8, lane_d);
        }
    }

    float m_fin = m_t, l_fin = l_t;
    if (l_h > 0.0f && l_t > 0.0f) {
        m_fin = fmaxf(m_h, m_t);
        const float wh = qsa_k4v4_detail::ex2_approx(m_h - m_fin);
        const float wt = qsa_k4v4_detail::ex2_approx(m_t - m_fin);
        if (D == 256 || half_id == 0) {
            const float* op = part_o + sp_idx * D + lane_d * 8;
            const float4 h0 = reinterpret_cast<const float4*>(op)[0];
            const float4 h1 = reinterpret_cast<const float4*>(op)[1];
            o8[0] = fmaf(h0.x, wh, o8[0] * wt); o8[1] = fmaf(h0.y, wh, o8[1] * wt);
            o8[2] = fmaf(h0.z, wh, o8[2] * wt); o8[3] = fmaf(h0.w, wh, o8[3] * wt);
            o8[4] = fmaf(h1.x, wh, o8[4] * wt); o8[5] = fmaf(h1.y, wh, o8[5] * wt);
            o8[6] = fmaf(h1.z, wh, o8[6] * wt); o8[7] = fmaf(h1.w, wh, o8[7] * wt);
        }
        l_fin = l_h * wh + l_t * wt;
    } else if (l_h > 0.0f) {
        if (lane == 0) {
            part_m[sp_idx] = m_h * kLn2;
            part_l[sp_idx] = l_h;
        }
        return;
    }

    if (lane == 0) {
        part_m[sp_idx] = (l_fin > 0.0f) ? (m_fin * kLn2) : -1e30f;
        part_l[sp_idx] = l_fin;
    }
    if (l_fin > 0.0f && (D == 256 || half_id == 0)) {
        float* op = part_o + sp_idx * D + lane_d * 8;
        reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
        reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
    }
}

// Unified Split-KV Reduce-Gate Kernel supporting D=256 (H256) and D=128 (H128),
// S_splits <= 128, optional sigmoid(gate), and optional FUSE_H64_ROT (D=256).
template <int D = 256, bool FUSE_H64_ROT = false>
__global__ void __launch_bounds__((D == 256) ? 128 : 64, 6)
qsa_k4v4_tail_decode_reduce_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq,
    int gate_row_stride,
    int S_splits
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_tail_decode_reduce_kernel requires D == 128 or 256");
    static_assert(!FUSE_H64_ROT || D == 256, "FUSE_H64_ROT requires D == 256");
    constexpr float kLog2e = 1.44269504088896340736f;

    const int hq   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (hq >= Hq || t >= T) return;

    const size_t base_sp = (static_cast<size_t>(t) * Hq + hq) * S_splits;

    __shared__ float sh_w[kMaxDecodeSplits];
    __shared__ int   sh_act[kMaxDecodeSplits];
    __shared__ float sh_o[D];
    __shared__ int   sh_n_act;
    __shared__ float sh_inv_l;

    // Warp 0 reduces (part_m, part_l) across up to 128 splits and compacts active splits
    if (warp == 0) {
        float m_max = -1e30f;
        for (int base = 0; base < S_splits; base += 32) {
            const int s = base + lane;
            const float ls = (s < S_splits) ? __ldg(part_l + base_sp + s) : 0.0f;
            const float ms = (s < S_splits && ls > 0.0f) ? __ldg(part_m + base_sp + s) : -1e30f;
            m_max = fmaxf(m_max, ms);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, o));

        float l_tot = 0.0f;
        int n_act   = 0;
        for (int base = 0; base < S_splits; base += 32) {
            const int s    = base + lane;
            const float ls = (s < S_splits) ? __ldg(part_l + base_sp + s) : 0.0f;
            const float ms = (s < S_splits) ? __ldg(part_m + base_sp + s) : -1e30f;
            const bool act = (s < S_splits) && (ls > 0.0f);
            const float ws = act ? qsa_k4v4_detail::ex2_approx((ms - m_max) * kLog2e) : 0.0f;
            l_tot += ls * ws;

            const uint32_t mask = __ballot_sync(0xffffffffu, act);
            if (act) {
                const int pos = n_act + __popc(mask & ((1u << lane) - 1u));
                sh_act[pos] = s;
                sh_w[pos]   = ws;
            }
            n_act += __popc(mask);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) l_tot += __shfl_xor_sync(0xffffffffu, l_tot, o);

        if (lane == 0) {
            sh_n_act = n_act;
            sh_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
    }
    __syncthreads();

    const int n_act   = sh_n_act;
    const float inv_l = sh_inv_l;
    float o0 = 0.0f, o1 = 0.0f;
    for (int k = 0; k < n_act; ++k) {
        const int s     = sh_act[k];
        const float ws  = sh_w[k];
        const float2 po = reinterpret_cast<const float2*>(part_o + (base_sp + s) * D)[tid];
        o0 = fmaf(po.x, ws, o0);
        o1 = fmaf(po.y, ws, o1);
    }

    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + tid * 2;
    const int j        = lane * 2;

    if constexpr (D == 256) {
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
    } else {
        // D == 128: exact inverse H128 = H2 (x) H64 across 2 warps (64 threads x 2 dims)
        qsa_k4v4_detail::wht64_warp_2_unscaled(o0, o1, lane);
        const float sc128 = inv_l * 0.08838834764831845f; // 1 / sqrt(128)
        sh_o[tid * 2 + 0] = o0 * sc128;
        sh_o[tid * 2 + 1] = o1 * sc128;
        __syncthreads();

        const float2 q0 = *reinterpret_cast<const float2*>(&sh_o[ 0 + j]);
        const float2 q1 = *reinterpret_cast<const float2*>(&sh_o[64 + j]);
        const float s0  = (warp & 1) ? -1.0f : 1.0f;
        float y0 = q0.x + s0 * q1.x;
        float y1 = q0.y + s0 * q1.y;

        if (gate != nullptr) {
            const size_t g_off = (gate_row_stride > 0)
                ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + tid * 2)
                : y_off;
            const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off);
            const float2 gf = __bfloat1622float2(gv);
            y0 *= (1.0f / (1.0f + __expf(-gf.x)));
            y1 *= (1.0f / (1.0f + __expf(-gf.y)));
        }
        *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = __floats2bfloat162_rn(y0, y1);
    }
}

template <int D = 256, typename TailT = __half>
inline void launch_qsa_k4v4_tail_decode_split(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k4v4,
    const float* KV_pages_sc,
    const RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    float* part_m, float* part_l, float* part_o,
    int T, int Hq, int Hkv,
    int S_splits = kQsaK4V4FlashSplits,
    cudaStream_t stream = nullptr,
    const int32_t* blk_phys_slots = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || S_splits <= 0) return;
    if (S_splits > kMaxDecodeSplits) S_splits = kMaxDecodeSplits;
    const float scale  = 1.0f / std::sqrt(static_cast<float>(D));
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 16) ? 1 : ((gqa + 7) >> 3);
    const int threads  = (n_hq_grp == 1) ? (gqa * 32) : 256;
    qsa_k4v4_tail_decode_split_kernel<D, TailT><<<dim3(S_splits * n_hq_grp, Hkv, T), threads, 0, stream>>>(
        Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, part_m, part_l, part_o,
        T, Hq, Hkv, scale, S_splits, blk_phys_slots);
}

template <int D = 256, bool FUSE_H64_ROT = false>
inline void launch_qsa_k4v4_tail_decode_reduce(
    const float* part_m,
    const float* part_l,
    const float* part_o,
    const __nv_bfloat16* gate,
    __nv_bfloat16* Y,
    int T, int Hq,
    int S_splits = kQsaK4V4FlashSplits,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) {
    if (T <= 0 || Hq <= 0 || S_splits <= 0) return;
    if (S_splits > kMaxDecodeSplits) S_splits = kMaxDecodeSplits;
    constexpr int kThreads = (D == 256) ? 128 : 64;
    qsa_k4v4_tail_decode_reduce_kernel<D, FUSE_H64_ROT><<<dim3(Hq, T), kThreads, 0, stream>>>(
        part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S_splits);
}

// Unified end-to-end tail-aware split-KV decode launcher (split + reduce-gate)
template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_k4v4_tail_decode(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k4v4,
    const float* KV_pages_sc,
    const RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    int S_splits = kQsaK4V4FlashSplits,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0,
    const int32_t* blk_phys_slots = nullptr
) {
    launch_qsa_k4v4_tail_decode_split<D, TailT>(
        Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, part_m, part_l, part_o,
        T, Hq, Hkv, S_splits, stream, blk_phys_slots);
    launch_qsa_k4v4_tail_decode_reduce<D, FUSE_H64_ROT>(
        part_m, part_l, part_o, gate, Y, T, Hq, S_splits, stream, gate_row_stride);
}

// Track B Rank 2 (B2.2): K4V4 + Rolling FP16 Tail Tree-Verify Reduce-Gate Kernel (0 B spills, CUDA-Graph safe!)
// Reduces committed Split-KV (log2-space `part_m`, H256-rotated `part_o`), unrotates H256 -> unrotated `o_comm`,
// computes exact FP32 ancestor-masked tree attention over `Q_tree @ K_tree^T` / `V_tree`, merges online softmax
// in log2 space, and applies sigmoid gate + optional inline WHT-64!
template <int D = 256, bool FUSE_H64_ROT = false>
static __global__ void __launch_bounds__((D == 256) ? 128 : 64, 4)
qsa_k4v4_tail_decode_tree_reduce_kernel(
    const float* __restrict__ part_m,            // [T, Hq, S_splits] (ln scale from split kernel; ignored when base_pos <= 0)
    const float* __restrict__ part_l,            // [T, Hq, S_splits]
    const float* __restrict__ part_o,            // [T, Hq, S_splits, D] (H256-rotated)
    const __nv_bfloat16* __restrict__ Q_tree,    // [T, Hq, D]
    const __nv_bfloat16* __restrict__ K_tree,    // [T, Hkv, D]
    const __nv_bfloat16* __restrict__ V_tree,    // [T, Hkv, D]
    const uint32_t* __restrict__ ancestor_mask,  // [T]
    const __nv_bfloat16* __restrict__ gate,      // [T, gate_row_stride] (nullable)
    __nv_bfloat16* __restrict__ Y,               // [T, Hq, D]
    int T, int Hq, int Hkv,
    int base_pos_arg,
    float scale,
    int gate_row_stride,
    int S_splits,
    const int32_t* __restrict__ d_base_pos = nullptr
) {
    static_assert(D == 256, "qsa_k4v4_tail_decode_tree_reduce_kernel currently specializes D == 256");
    const int hq   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (2 dims/thread -> 256 dims)
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    if (hq >= Hq || t >= T) return;

    const int hkv = hq / (Hq / Hkv);
    const int base_pos = (d_base_pos != nullptr) ? __ldg(d_base_pos) : base_pos_arg;
    const uint32_t anc_mask = __ldg(ancestor_mask + t);

    __shared__ float sh_m[kMaxDecodeSplits];
    __shared__ float sh_w[kMaxDecodeSplits];
    __shared__ float sh_o[D];
    __shared__ float sh_wred[4];
    __shared__ float sh_m_comm;
    __shared__ float sh_l_comm;
    __shared__ float sh_score_j;

    // 1) Reduce committed splits (when base_pos > 0; part_m is in natural-log `ln` scale!)
    //    and apply inverse H256 -> unrotated `(m_comm_log2, l_comm, oc0, oc1)`
    constexpr float kLog2e = 1.44269504088896340736f;
    float oc0 = 0.0f, oc1 = 0.0f;
    float m_comm_ln = -1e30f;
    float l_comm = 0.0f;
    if (base_pos > 0) {
        const size_t base_idx = (static_cast<size_t>(t) * Hq + hq) * S_splits;
        if (tid < S_splits) {
            const float lp = part_l[base_idx + tid];
            sh_m[tid] = (lp > 0.0f) ? part_m[base_idx + tid] : -1e30f;
        }
        __syncthreads();

        if (warp == 0) {
            float mx = -1e30f;
            for (int s = lane; s < S_splits; s += 32) mx = fmaxf(mx, sh_m[s]);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) sh_m_comm = mx;
        }
        __syncthreads();
        m_comm_ln = sh_m_comm;

        if (warp == 0) {
            float l_sum = 0.0f;
            for (int s = lane; s < S_splits; s += 32) {
                const float lp = part_l[base_idx + s];
                const float w  = (lp > 0.0f) ? qsa_k4v4_detail::ex2_approx((sh_m[s] - m_comm_ln) * kLog2e) : 0.0f;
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
            float o0 = 0.0f, o1 = 0.0f;
            for (int s = 0; s < S_splits; ++s) {
                const float w = sh_w[s];
                if (w > 0.0f) {
                    const float2 ov = *reinterpret_cast<const float2*>(part_o + (base_idx + s) * D + tid * 2);
                    o0 = fmaf(w, ov.x, o0);
                    o1 = fmaf(w, ov.y, o1);
                }
            }
            qsa_k4v4_detail::wht64_warp_2_unscaled(o0, o1, lane);
            sh_o[tid * 2 + 0] = o0 * 0.0625f;
            sh_o[tid * 2 + 1] = o1 * 0.0625f;
            __syncthreads();
            const int j = lane * 2;
            const float2 q0 = *reinterpret_cast<const float2*>(&sh_o[  0 + j]);
            const float2 q1 = *reinterpret_cast<const float2*>(&sh_o[ 64 + j]);
            const float2 q2 = *reinterpret_cast<const float2*>(&sh_o[128 + j]);
            const float2 q3 = *reinterpret_cast<const float2*>(&sh_o[192 + j]);
            const float s0 = (warp & 1) ? -1.0f : 1.0f;
            const float s1 = (warp & 2) ? -1.0f : 1.0f;
            oc0 = (q0.x + s0 * q1.x) + s1 * (q2.x + s0 * q3.x);
            oc1 = (q0.y + s0 * q1.y) + s1 * (q2.y + s0 * q3.y);
            __syncthreads();
        }
    }

    // 2) Exact FP32 ancestor-masked tree attention over `j in anc(t)` in log2 softmax space
    const float2 qv = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(Q_tree + (static_cast<size_t>(t) * Hq + hq) * D + tid * 2));
    const float scale_log2 = scale * kLog2e;
    float m_tot = (l_comm > 0.0f) ? (m_comm_ln * kLog2e) : -1e30f;
    float l_tot = l_comm;
    float acc0  = oc0;
    float acc1  = oc1;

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
inline void launch_qsa_k4v4_tail_decode_tree(
    const __nv_bfloat16* Q_tree,
    const __nv_bfloat16* K_tree,
    const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_k4v4,
    const float* KV_pages_sc,
    const RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* committed_pos_ids, // [T] = max(0, base_pos - 1)
    const int32_t* d_base_pos,        // [1] = base_pos
    const uint32_t* ancestor_mask,    // [T]
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    int S_splits = kQsaK4V4FlashSplits,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) {
    if (T <= 0 || T > 32 || Hq <= 0 || Hkv <= 0 || S_splits <= 0) return;
    if (S_splits > kMaxDecodeSplits) S_splits = kMaxDecodeSplits;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    launch_qsa_k4v4_tail_decode_split<D, TailT>(
        Q_tree, KV_pages_k4v4, KV_pages_sc, tail, page_table, committed_pos_ids,
        sparse_blocks, n_sparse_blocks, part_m, part_l, part_o,
        T, Hq, Hkv, S_splits, stream, nullptr);
    qsa_k4v4_tail_decode_tree_reduce_kernel<D, FUSE_H64_ROT><<<dim3(Hq, T), 128, 0, stream>>>(
        part_m, part_l, part_o, Q_tree, K_tree, V_tree, ancestor_mask, gate, Y,
        T, Hq, Hkv, 0, scale, gate_row_stride, S_splits, d_base_pos);
}

// ============================================================================
// 5e) Single-Pass Tail-Aware Causal Prefill Kernel (zero split workspace!)
//     Attends compressed K4V4 history + uncompressed FP16/BF16 tail in one pass
//     and applies inverse H256/H128 + optional gate + optional H64 epilogue!
// ============================================================================
template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
__global__ void __launch_bounds__(256, 2)
qsa_k4v4_tail_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    RollingTailConstView<TailT> tail,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv,
    float scale
) {
    static_assert(D == 128 || D == 256, "qsa_k4v4_tail_prefill_kernel requires D == 128 or 256");
    static_assert(!FUSE_H64_ROT || D == 256, "FUSE_H64_ROT requires D == 256");
    constexpr float kLog2e = 1.44269504088896340736f;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int t        = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int hq_grp   = (n_hq_grp == 1) ? 0     : (lin_x - t * n_hq_grp);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int hq_sub0  = hq_grp * 8;
    const int hq_cnt   = min(8, gqa - hq_sub0);
    if (t >= T || hkv >= Hkv || warp >= hq_cnt) return;

    const int hq         = hkv * gqa + hq_sub0 + warp;
    const int causal_len = __ldg(pos_ids + t) + 1;
    if (causal_len <= 0) return;

    const int tp_cnt  = (tail.K_tail != nullptr && tail.V_tail != nullptr && tail.tail_page_ids != nullptr)
                        ? tail.tail_pages : 0;
    const int32_t tp0 = (tp_cnt > 0) ? __ldg(tail.tail_page_ids + 0) : -1;
    const int32_t tp1 = (tp_cnt > 1) ? __ldg(tail.tail_page_ids + 1) : -1;
    const int32_t tp2 = (tp_cnt > 2) ? __ldg(tail.tail_page_ids + 2) : -1;
    const int32_t tp3 = (tp_cnt > 3) ? __ldg(tail.tail_page_ids + 3) : -1;

    const int total_blks = (causal_len + 3) >> 2;
    const int p_cur      = (causal_len - 1) >> 9;
    int tail_first_page  = p_cur + 1;
    if (tp_cnt > 0) {
        for (int k = 0; k < kMaxTailPages; ++k) {
            if (k >= tp_cnt) break;
            const int lp = p_cur - k;
            if (lp < 0) break;
            const int slot = detail::ring_slot_of(lp, tp_cnt);
            if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                tail_first_page = lp;
            } else {
                break;
            }
        }
    }
    const int hist_blks = min(total_blks, tail_first_page * kBlocksPerPage);

    const int lane_d  = (D == 256) ? lane : (lane & 15);
    const int half_id = (D == 256) ? 0    : (lane >> 4);
    const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(t) * Hq + hq) * D + lane_d * 8;
    const float scale_log2e    = scale * kLog2e;

    float o_h[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_h = -1e30f, l_h = 0.0f;

    if (hist_blks > 0) {
        int32_t q8_a, q8_b, q_bias;
        float q_sc_scaled2;
        detail::prepare_q_k4v4<D>(q_ptr, lane_d, scale_log2e, q8_a, q8_b, q_bias, q_sc_scaled2);
        for (int blk_id = 0; blk_id < hist_blks; ++blk_id) {
            const int page_id     = __ldg(page_table + (blk_id >> 7));
            const int blk_in_page = blk_id & 127;
            if constexpr (D == 256) {
                detail::k4v4_block_step_d256(
                    KV_pages_k4v4, KV_pages_sc, page_id, blk_in_page, hkv, Hkv,
                    blk_id << 2, causal_len, lane, q8_a, q8_b, q_bias, q_sc_scaled2, o_h, m_h, l_h);
            } else {
                detail::k4v4_block_step_d128(
                    KV_pages_k4v4, KV_pages_sc, page_id, blk_in_page, hkv, Hkv,
                    blk_id << 2, causal_len, lane, half_id, q8_a, q8_b, q_bias, q_sc_scaled2, o_h, m_h, l_h);
            }
        }
        if constexpr (D == 128) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_h[i] += __shfl_xor_sync(0xffffffffu, o_h[i], 16);
        }
        // Transform history accumulator back to original space ONCE so we combine directly with tail!
        if (l_h > 0.0f) {
            detail::wht_dim_8<D>(o_h, lane_d);
        }
    }

    // Attend uncompressed FP16/BF16 tail directly in original space on top of (m_h, l_h, o_h)
    if (hist_blks < total_blks) {
        const detail::PackedTailQ4<TailT> pq = detail::load_packed_tail_q4<TailT>(q_ptr, scale_log2e);

        if constexpr (D == 256) {
            for (int blk_id = hist_blks; blk_id < total_blks; ++blk_id) {
                const int lp        = blk_id >> 7;
                const int ring_slot = detail::ring_slot_of(lp, tp_cnt);
                detail::tail_block_step_d256(
                    tail.K_tail, tail.V_tail, ring_slot, blk_id & 127, hkv, Hkv,
                    blk_id << 2, causal_len, lane, pq, o_h, m_h, l_h);
            }
        } else {
            if (half_id == 1) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_h[i] = 0.0f;
            }
            for (int blk_id = hist_blks; blk_id < total_blks; ++blk_id) {
                const int lp        = blk_id >> 7;
                const int ring_slot = detail::ring_slot_of(lp, tp_cnt);
                detail::tail_block_step_d128(
                    tail.K_tail, tail.V_tail, ring_slot, blk_id & 127, hkv, Hkv,
                    blk_id << 2, causal_len, lane_d, half_id, pq, o_h, m_h, l_h);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_h[i] += __shfl_xor_sync(0xffffffffu, o_h[i], 16);
        }
    }

    const float inv_l = (l_h > 0.0f) ? (1.0f / l_h) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o_h[i] *= inv_l;

    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + lane_d * 8;
    if (gate != nullptr && (D == 256 || half_id == 0)) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + lane_d * 8)
            : y_off;
        float gf[8];
        detail::load_vec8_f32(gate + g_off, gf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_h[i] *= (1.0f / (1.0f + __expf(-gf[i])));
    }

    if constexpr (D == 256 && FUSE_H64_ROT) {
        qsa_k4v4_detail::wht64_warp_8(o_h, lane, 1.0f);
        detail::store_vec8_f32(reinterpret_cast<__half*>(Y) + y_off, o_h);
    } else if (D == 256 || half_id == 0) {
        detail::store_vec8_f32(Y + y_off, o_h);
    }
}

template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_k4v4_tail_prefill(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k4v4,
    const float* KV_pages_sc,
    const RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    const float scale  = 1.0f / std::sqrt(static_cast<float>(D));
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const int threads  = min(gqa, 8) * 32;
    qsa_k4v4_tail_prefill_kernel<D, TailT, FUSE_H64_ROT><<<dim3(T * n_hq_grp, Hkv), threads, 0, stream>>>(
        Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
        gate, gate_row_stride, Y, T, Hq, Hkv, scale);
}

// ============================================================================
// 5f) Wave F1: Blackwell Tensor-Core Rolling-Tail Dense & Sparse Prefill Kernels
//     - Dense (`launch_qsa_k4v4_tail_prefill_tc`):
//         Single-pass causal TC prefill over [0 .. causal_len - 1]:
//         * Phase 1 (K4V4 history pages): `mma.s8.m16n8k32` (Q@K^T) + `mma.bf16.m16n8k16` (P@V)
//         * In-SMEM low-register inverse H256 transition (0 extra SMEM, 0 B spills)
//         * Phase 2 (TailT pages): native `mma.{f16,bf16}.m16n8k16` continuing online softmax
//         * BM_ROWS=64 (BM_Q=5,HQ=12 for Flash-Next gqa=12; BM_Q=8,HQ=8 for Qwen4 gqa=8)
//         * Static SMEM = 41.0 KB <= 48 KB (2 CTAs/SM), 0 B spills/stack/lmem
//     - Sparse (`launch_qsa_k4v4_tail_sparse_prefill_tc`):
//         Single-pass sparse top-K TC prefill over `sparse_blocks[t, 0..n_sparse_blocks-1]`:
//         * Deterministic ballot+prefix SMEM compaction into dense K4V4 history + TailT lists
//         * HQ_TILE=16 single-CTA design (1x KV read for BOTH Flash-Next gqa=12 & Qwen4 gqa=8!)
//         * Phase 1 (K4V4): Direct-LDG.256 zero-KV-SMEM `mma.s8.m16n8k32` (Q@K^T + P@V)
//         * Phase 2 (TailT): 100%-overlapped double-buffered cp.async + `mma.{f16,bf16}.m16n8k16`
//         * Blackwell DSMEM Cluster-Split-KV (`C in {2,4,8}`) for short-suffix T <= 72 (0 workspace!)
//         * Static SMEM = 32.5 KB <= 48 KB (3 CTAs/SM), 0 B spills/stack/lmem, 10x Graph diff_bits=0!
// ============================================================================

namespace detail {

// Convert 8 BF16 values (uint4) -> 8 TailT values (uint4)
template <typename TailT>
__device__ __forceinline__ uint4 convert_bf16x8_to_tail(uint4 raw) {
    if constexpr (is_bf16<TailT>::value) {
        return raw;
    } else {
        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        uint4 out;
        auto* h2 = reinterpret_cast<__half2*>(&out);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            h2[p] = __floats2half2_rn(f.x, f.y);
        }
        return out;
    }
}

// Warp-level original-space epilogue (8 consecutive dims/lane -> optional gate -> optional H64 -> store)
template <int D = 256, bool FUSE_H64_ROT = false>
__device__ __forceinline__ void tail_orig_epilogue_warp_8(
    float (&o8)[8],
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int t_idx, int hq, int Hq, int lane
) {
    const size_t y_off = (static_cast<size_t>(t_idx) * Hq + hq) * D + lane * 8;
    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t_idx) * gate_row_stride + static_cast<size_t>(hq) * D + lane * 8)
            : y_off;
        float gf[8];
        load_vec8_f32(gate + g_off, gf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= (1.0f / (1.0f + __expf(-gf[i])));
    }
    if constexpr (FUSE_H64_ROT) {
        qsa_k4v4_detail::wht64_warp_8(o8, lane, 1.0f);
        store_vec8_f32(reinterpret_cast<__half*>(Y) + y_off, o8);
    } else {
        store_vec8_f32(Y + y_off, o8);
    }
}

} // namespace detail

// ----------------------------------------------------------------------------
// Kernel 1: Dense Causal Rolling-Tail Tensor-Core Prefill (BM_ROWS = 64, 128T)
// ----------------------------------------------------------------------------
template <int D = 256, int BM_Q = 8, int HQ_TILE = 8, typename TailT = __half, bool FUSE_H64_ROT = false>
__global__ void __launch_bounds__(128, 2)
qsa_k4v4_tail_dense_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    RollingTailConstView<TailT> tail,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    static_assert(D == 256, "qsa_k4v4_tail_dense_prefill_tc_kernel requires D == 256");
    static_assert(detail::is_fp16<TailT>::value || detail::is_bf16<TailT>::value,
                  "TailT must be __half or __nv_bfloat16");
    constexpr int BM_ROWS   = 64;
    constexpr int BM_ACTIVE = BM_Q * HQ_TILE;
    static_assert(BM_ACTIVE <= BM_ROWS, "BM_Q * HQ_TILE must be <= 64");
    constexpr int N_THREADS = 128;
    constexpr float kLog2e  = 1.44269504088896340736f;

    const int q_tile = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    const int t0     = q_tile * BM_Q;
    const int hkv    = static_cast<int>(blockIdx.y);
    const int hq_grp = static_cast<int>(blockIdx.z);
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

    // Static SMEM: 32 KB sh_Q + 8 KB sh_KV + ~1.0 KB meta = ~41.0 KB <= 48 KB!
    __shared__ alignas(16) uint4    sh_Q[BM_ROWS * 32];
    __shared__ alignas(16) uint4    sh_KV[32 * 16];
    __shared__ uint32_t             sh_blk_meta[8];
    __shared__ float                sh_ksc[32];
    __shared__ float                sh_vsc[32];
    __shared__ int32_t              sh_kpos[32];
    __shared__ int32_t              sh_qpos[BM_Q];
    __shared__ float                sh_qsc[BM_ROWS];
    __shared__ int32_t              sh_qbias[BM_ROWS];
    __shared__ int32_t              sh_dcfg[6]; // [0]=max_cl [1]=total_blks [2]=hist_blks [3]=tail_blks [4]=tp_cnt [5]=hq_cnt

    if (tid < BM_Q) {
        sh_qpos[tid] = (t0 + tid < T) ? __ldg(pos_ids + t0 + tid) : -1;
    }
    __syncthreads();

    if (tid == 0) {
        int max_qpos = -1;
        #pragma unroll
        for (int q = 0; q < BM_Q; ++q) max_qpos = max(max_qpos, sh_qpos[q]);
        const int mcl = max_qpos + 1;
        const int tbl = (mcl > 0) ? ((mcl + 3) >> 2) : 0;
        const int tp_c = (tail.K_tail != nullptr && tail.V_tail != nullptr && tail.tail_page_ids != nullptr)
                         ? tail.tail_pages : 0;
        const int32_t tp0 = (tp_c > 0) ? __ldg(tail.tail_page_ids + 0) : -1;
        const int32_t tp1 = (tp_c > 1) ? __ldg(tail.tail_page_ids + 1) : -1;
        const int32_t tp2 = (tp_c > 2) ? __ldg(tail.tail_page_ids + 2) : -1;
        const int32_t tp3 = (tp_c > 3) ? __ldg(tail.tail_page_ids + 3) : -1;
        const int p_cur = (mcl > 0) ? ((mcl - 1) >> 9) : -1;
        int tail_first_page = p_cur + 1;
        if (tp_c > 0 && p_cur >= 0) {
            #pragma unroll
            for (int k = 0; k < kMaxTailPages; ++k) {
                if (k >= tp_c) break;
                const int lp = p_cur - k;
                if (lp < 0) break;
                const int slot = detail::ring_slot_of(lp, tp_c);
                if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                    tail_first_page = lp;
                } else {
                    break;
                }
            }
        }
        const int hb = min(tbl, max(0, tail_first_page) * kBlocksPerPage);
        sh_dcfg[0] = mcl;
        sh_dcfg[1] = tbl;
        sh_dcfg[2] = hb;
        sh_dcfg[3] = tbl - hb;
        sh_dcfg[4] = tp_c;
        sh_dcfg[5] = hq_cnt;
    }
    __syncthreads();

    const int max_causal_len = sh_dcfg[0];
    const int total_blks     = sh_dcfg[1];
    const int hist_blks      = sh_dcfg[2];
    const int tail_blks      = sh_dcfg[3];
    const int tp_cnt         = sh_dcfg[4];

    const int row_lo  = warp * 16 + g;
    const int row_hi  = row_lo + 8;
    const int qpos_lo = (row_lo < BM_ACTIVE) ? sh_qpos[row_lo / HQ_TILE] : -1;
    const int qpos_hi = (row_hi < BM_ACTIVE) ? sh_qpos[row_hi / HQ_TILE] : -1;

    const float scale_log2e = scale * kLog2e;

    // Pre-load Q_s8 into sh_Q BEFORE declaring o_acc[32][4] so wht256_warp_8 never overlaps o_acc regs!
    if (hist_blks > 0) {
        uint32_t* sh_Q_s8 = reinterpret_cast<uint32_t*>(sh_Q); // [64][64] u32 = 16 KB
        const int c4_q    = lane >> 1; // 0..15
        const int half_q  = lane & 1;  // 0..1

        #pragma unroll 1
        for (int r_loc = 0; r_loc < 16; ++r_loc) {
            const int r = warp * 16 + r_loc;
            float qv[8];
            if (r < BM_ACTIVE) {
                const int ql    = r / HQ_TILE;
                const int hl    = r - ql * HQ_TILE;
                const int t_idx = t0 + ql;
                if (t_idx < T && hl < hq_cnt) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + hl)) * D + lane * 8));
                    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 f = __bfloat1622float2(b2[p]);
                        qv[p * 2 + 0] = f.x;
                        qv[p * 2 + 1] = f.y;
                    }
                    qsa_k4v4_detail::wht256_warp_8(qv, lane);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) qv[i] = 0.0f;
                }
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
            const int c4_sw = c4_q ^ (r & 7);
            *reinterpret_cast<uint2*>(&sh_Q_s8[r * 64 + c4_sw * 4 + half_q * 2]) = make_uint2(w0, w1);

            int32_t qsum = (i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            if (lane == 0) {
                sh_qsc[r]   = qsc * scale_log2e;
                sh_qbias[r] = qsum << 3;
            }
        }
        __syncthreads();
    }

    float row_m0 = -1e30f, row_m1 = -1e30f;
    float row_l0 = 0.0f,   row_l1 = 0.0f;
    float o_acc[32][4];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    // ------------------------------------------------------------------------
    // PHASE 1: Compressed H256-K4V4 History [0 .. hist_blks) via mma.s8.m16n8k32
    // ------------------------------------------------------------------------
    if (hist_blks > 0) {
        uint32_t* sh_Q_s8  = reinterpret_cast<uint32_t*>(sh_Q);
        uint32_t* sh_K4    = reinterpret_cast<uint32_t*>(sh_KV); // [32][32] u32 = 4 KB
        const int n_hist_tiles = (hist_blks + 7) >> 3;
        for (int ti = 0; ti < n_hist_tiles; ++ti) {
            if (tid < 32) {
                const int b_local    = tid >> 2;
                const int tok_in_blk = tid & 3;
                const int blk_id     = ti * 8 + b_local;
                const bool valid_blk = (blk_id < hist_blks);
                const int safe_blk   = valid_blk ? blk_id : 0;
                const int phys_blk   = (blk_phys_slots != nullptr && valid_blk)
                    ? __ldg(blk_phys_slots + static_cast<size_t>(blk_id))
                    : safe_blk;
                const int phys = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (safe_blk >> 7));
                const uint32_t blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
                if (tok_in_blk == 0) sh_blk_meta[b_local] = valid_blk ? blk_flat : 0xFFFFFFFFu;
                const int kp = valid_blk ? ((blk_id << 2) + tok_in_blk) : -1;
                sh_kpos[tid] = (kp < max_causal_len) ? kp : -1;
                sh_ksc[tid]  = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + tok_in_blk) : 0.0f;
                sh_vsc[tid]  = valid_blk ? __ldg(KV_pages_sc + static_cast<size_t>(blk_flat) * 8 + 4 + tok_in_blk) : 0.0f;
            }
            __syncthreads();

            // Load K4 [32 toks][32 u32] = 4 KB into sh_K4 (256 uint4s -> 2 loads/thread!)
            for (int idx = tid; idx < 256; idx += N_THREADS) {
                const int r       = idx >> 3;
                const int c4      = idx & 7;
                const uint32_t bf = sh_blk_meta[r >> 2];
                uint4 raw = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
                if (bf != 0xFFFFFFFFu) {
                    const uint32_t* src = KV_pages_k4v4 + static_cast<size_t>(bf) * 256 + (r & 3) * 32 + c4 * 4;
                    raw = __ldg(reinterpret_cast<const uint4*>(src));
                }
                *reinterpret_cast<uint4*>(&sh_K4[r * 32 + (c4 ^ (r & 7)) * 4]) = raw;
            }
            __syncthreads();

            // Q @ K^T via INT8 Tensor Core mma.s8.m16n8k32 + in-place online softmax (0 extra score arrays!)
            uint32_t a_p[2][4];
            {
                const int a_row    = warp * 16 + (lane & 15);
                const int a_c8_off = lane >> 4;
                const int a_row_sw = a_row & 7;
                const int word_off = tl >> 1;
                const int sh4      = (tl & 1) << 2;
                int s_i32[4][4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    s_i32[ni][0] = 0; s_i32[ni][1] = 0;
                    s_i32[ni][2] = 0; s_i32[ni][3] = 0;
                }
                #pragma unroll 1
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t a[4];
                    qsa_k4v4_detail::ldmatrix_x4(a, &sh_Q_s8[a_row * 64 + ((ks * 2 + a_c8_off) ^ a_row_sw) * 4]);
                    const int c4_sw = ks ^ g;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int k_row    = ni * 8 + g;
                        const uint32_t kw0 = sh_K4[k_row * 32 + c4_sw * 4 + word_off];
                        const uint32_t kw1 = sh_K4[k_row * 32 + c4_sw * 4 + 2 + word_off];
                        const uint32_t b0  = (kw0 >> sh4) & 0x0F0F0F0Fu;
                        const uint32_t b1  = (kw1 >> sh4) & 0x0F0F0F0Fu;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+r"(s_i32[ni][0]), "+r"(s_i32[ni][1]), "+r"(s_i32[ni][2]), "+r"(s_i32[ni][3])
                            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
                    }
                }
                __syncthreads();

                const float   qsc_lo   = sh_qsc[row_lo];
                const float   qsc_hi   = sh_qsc[row_hi];
                const int32_t qbias_lo = sh_qbias[row_lo];
                const int32_t qbias_hi = sh_qbias[row_hi];
                float s_f[4][4];
                float tmax0 = -1e30f, tmax1 = -1e30f;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int j0 = ni * 8 + tl * 2 + 0;
                    const int j1 = j0 + 1;
                    const int kp0 = sh_kpos[j0], kp1 = sh_kpos[j1];
                    const float ksc0 = sh_ksc[j0], ksc1 = sh_ksc[j1];
                    s_f[ni][0] = (kp0 >= 0 && kp0 <= qpos_lo) ? (static_cast<float>(s_i32[ni][0] - qbias_lo) * (qsc_lo * ksc0)) : -1e30f;
                    s_f[ni][1] = (kp1 >= 0 && kp1 <= qpos_lo) ? (static_cast<float>(s_i32[ni][1] - qbias_lo) * (qsc_lo * ksc1)) : -1e30f;
                    s_f[ni][2] = (kp0 >= 0 && kp0 <= qpos_hi) ? (static_cast<float>(s_i32[ni][2] - qbias_hi) * (qsc_hi * ksc0)) : -1e30f;
                    s_f[ni][3] = (kp1 >= 0 && kp1 <= qpos_hi) ? (static_cast<float>(s_i32[ni][3] - qbias_hi) * (qsc_hi * ksc1)) : -1e30f;
                    tmax0 = fmaxf(tmax0, fmaxf(s_f[ni][0], s_f[ni][1]));
                    tmax1 = fmaxf(tmax1, fmaxf(s_f[ni][2], s_f[ni][3]));
                }
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1, 4));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2, 4));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1, 4));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2, 4));

                const float new_m0 = fmaxf(row_m0, tmax0);
                const float new_m1 = fmaxf(row_m1, tmax1);
                const float alpha0 = (row_m0 > -1e20f) ? qsa_k4v4_detail::ex2_approx(row_m0 - new_m0) : 0.0f;
                const float alpha1 = (row_m1 > -1e20f) ? qsa_k4v4_detail::ex2_approx(row_m1 - new_m1) : 0.0f;

                float psum0 = 0.0f, psum1 = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    s_f[ni][0] = (s_f[ni][0] > -1e20f) ? qsa_k4v4_detail::ex2_approx(s_f[ni][0] - new_m0) : 0.0f;
                    s_f[ni][1] = (s_f[ni][1] > -1e20f) ? qsa_k4v4_detail::ex2_approx(s_f[ni][1] - new_m0) : 0.0f;
                    s_f[ni][2] = (s_f[ni][2] > -1e20f) ? qsa_k4v4_detail::ex2_approx(s_f[ni][2] - new_m1) : 0.0f;
                    s_f[ni][3] = (s_f[ni][3] > -1e20f) ? qsa_k4v4_detail::ex2_approx(s_f[ni][3] - new_m1) : 0.0f;
                    psum0 += s_f[ni][0] + s_f[ni][1];
                    psum1 += s_f[ni][2] + s_f[ni][3];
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
                    o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                    o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
                }

                #pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    const int n0 = kc * 2;
                    const int n1 = n0 + 1;
                    const float v00 = sh_vsc[n0 * 8 + tl * 2 + 0];
                    const float v01 = sh_vsc[n0 * 8 + tl * 2 + 1];
                    const float v10 = sh_vsc[n1 * 8 + tl * 2 + 0];
                    const float v11 = sh_vsc[n1 * 8 + tl * 2 + 1];
                    a_p[kc][0] = qsa_k4v4_detail::pack_bf16x2_u32(s_f[n0][0] * v00, s_f[n0][1] * v01);
                    a_p[kc][1] = qsa_k4v4_detail::pack_bf16x2_u32(s_f[n0][2] * v00, s_f[n0][3] * v01);
                    a_p[kc][2] = qsa_k4v4_detail::pack_bf16x2_u32(s_f[n1][0] * v10, s_f[n1][1] * v11);
                    a_p[kc][3] = qsa_k4v4_detail::pack_bf16x2_u32(s_f[n1][2] * v10, s_f[n1][3] * v11);
                }
            }

            // P @ V across 2 D-halves via exact BF16 unpack + ldmatrix.x2.trans + mma.bf16.m16n8k16
            #pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
                for (int idx = tid; idx < 256; idx += N_THREADS) {
                    const int r       = idx >> 3;
                    const int c16     = idx & 7;
                    const uint32_t bf = sh_blk_meta[r >> 2];
                    uint2 raw = make_uint2(0x88888888u, 0x88888888u);
                    if (bf != 0xFFFFFFFFu) {
                        const uint32_t* src = KV_pages_k4v4 + static_cast<size_t>(bf) * 256 + 128 + (r & 3) * 32 + dh * 16 + c16 * 2;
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

        // If Phase 2 will run, convert o_acc in-place from H256 space -> original space via sh_Q (32 KB)!
        if (tail_blks > 0) {
            __syncthreads();
            float* sh_out_w = reinterpret_cast<float*>(sh_Q) + warp * (8 * D);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                #pragma unroll
                for (int dt = 0; dt < 32; ++dt) {
                    sh_out_w[g * D + dt * 8 + tl * 2 + 0] = o_acc[dt][half * 2 + 0];
                    sh_out_w[g * D + dt * 8 + tl * 2 + 1] = o_acc[dt][half * 2 + 1];
                }
                __syncwarp();
                #pragma unroll 1
                for (int r = 0; r < 8; ++r) {
                    qsa_k4v4_detail::wht256_row_smem_lowreg(sh_out_w + r * D, lane);
                }
                #pragma unroll
                for (int dt = 0; dt < 32; ++dt) {
                    o_acc[dt][half * 2 + 0] = sh_out_w[g * D + dt * 8 + tl * 2 + 0];
                    o_acc[dt][half * 2 + 1] = sh_out_w[g * D + dt * 8 + tl * 2 + 1];
                }
                __syncwarp();
            }
            __syncthreads();
        }
    }

    // ------------------------------------------------------------------------
    // PHASE 2: Uncompressed TailT Pages [hist_blks .. total_blks) via mma.{f16,bf16}.m16n8k16
    // ------------------------------------------------------------------------
    if (tail_blks > 0) {
        // Load original-space Q (converted to TailT) into XOR-swizzled sh_Q [64][32] uint4 (32 KB)
        #pragma unroll 1
        for (int r_loc = 0; r_loc < 16; ++r_loc) {
            const int r = warp * 16 + r_loc;
            uint4 out_u4 = make_uint4(0u, 0u, 0u, 0u);
            if (r < BM_ACTIVE) {
                const int ql    = r / HQ_TILE;
                const int hl    = r - ql * HQ_TILE;
                const int t_idx = t0 + ql;
                if (t_idx < T && hl < hq_cnt) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + hl)) * D + lane * 8));
                    out_u4 = detail::convert_bf16x8_to_tail<TailT>(raw);
                }
            }
            sh_Q[r * 32 + (lane ^ (r & 7))] = out_u4;
        }
        __syncthreads();

        const int n_tail_tiles = (tail_blks + 7) >> 3;
        for (int ti = 0; ti < n_tail_tiles; ++ti) {
            if (tid < 32) {
                const int b_local    = tid >> 2;
                const int tok_in_blk = tid & 3;
                const int blk_id     = hist_blks + ti * 8 + b_local;
                const bool valid_blk = (blk_id < total_blks);
                if (tok_in_blk == 0) {
                    if (valid_blk) {
                        const int lp        = blk_id >> 7;
                        const int ring_slot = detail::ring_slot_of(lp, tp_cnt);
                        const int slot_tok0 = (blk_id & 127) << 2;
                        sh_blk_meta[b_local] = static_cast<uint32_t>(
                            ((ring_slot * Hkv + hkv) * kPageTokens) + slot_tok0);
                    } else {
                        sh_blk_meta[b_local] = 0xFFFFFFFFu;
                    }
                }
                const int kp = valid_blk ? ((blk_id << 2) + tok_in_blk) : -1;
                sh_kpos[tid] = (kp < max_causal_len) ? kp : -1;
            }
            __syncthreads();

            // Q @ K_tail^T + in-place online softmax (eliminating separate p_val array!)
            uint32_t a_p[2][4];
            {
                const int a_row     = warp * 16 + (lane & 15);
                const int a_c8_off  = lane >> 4;
                const int b_row_off = lane & 7;
                const int b_c8_off  = (lane >> 3) & 1;
                float s_acc[4][4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f;
                    s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
                }
                #pragma unroll 1
                for (int dh = 0; dh < 2; ++dh) {
                    const int c_ld  = tid & 15;
                    const int r_sub = tid >> 4;
                    #pragma unroll 1
                    for (int p = 0; p < 4; ++p) {
                        const int r       = p * 8 + r_sub;
                        const uint32_t tb = sh_blk_meta[r >> 2];
                        uint4 val = make_uint4(0u, 0u, 0u, 0u);
                        if (tb != 0xFFFFFFFFu) {
                            const size_t off = static_cast<size_t>(tb + (r & 3)) * D + dh * 128 + c_ld * 8;
                            val = __ldg(reinterpret_cast<const uint4*>(tail.K_tail + off));
                        }
                        sh_KV[r * 16 + (c_ld ^ (r & 7))] = val;
                    }
                    __syncthreads();

                    #pragma unroll 1
                    for (int ks = 0; ks < 16; ks += 2) {
                        uint32_t a[4];
                        qsa_k4v4_detail::ldmatrix_x4(a, &sh_Q[a_row * 32 + ((dh * 16 + ks + a_c8_off) ^ (a_row & 7))]);
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int b_row = ni * 8 + b_row_off;
                            uint32_t b[2];
                            qsa_k4v4_detail::ldmatrix_x2(b, &sh_KV[b_row * 16 + ((ks + b_c8_off) ^ (b_row & 7))]);
                            qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(s_acc[ni], a, b);
                        }
                    }
                    __syncthreads();
                }

                float tmax0 = -1e30f, tmax1 = -1e30f;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int j0 = ni * 8 + tl * 2 + 0;
                    const int j1 = j0 + 1;
                    const int kp0 = sh_kpos[j0], kp1 = sh_kpos[j1];
                    s_acc[ni][0] = (kp0 >= 0 && kp0 <= qpos_lo) ? (s_acc[ni][0] * scale_log2e) : -1e30f;
                    s_acc[ni][1] = (kp1 >= 0 && kp1 <= qpos_lo) ? (s_acc[ni][1] * scale_log2e) : -1e30f;
                    s_acc[ni][2] = (kp0 >= 0 && kp0 <= qpos_hi) ? (s_acc[ni][2] * scale_log2e) : -1e30f;
                    s_acc[ni][3] = (kp1 >= 0 && kp1 <= qpos_hi) ? (s_acc[ni][3] * scale_log2e) : -1e30f;
                    tmax0 = fmaxf(tmax0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
                    tmax1 = fmaxf(tmax1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
                }
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1, 4));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2, 4));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1, 4));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2, 4));

                const float new_m0 = fmaxf(row_m0, tmax0);
                const float new_m1 = fmaxf(row_m1, tmax1);
                const float alpha0 = (row_m0 > -1e20f) ? qsa_k4v4_detail::ex2_approx(row_m0 - new_m0) : 0.0f;
                const float alpha1 = (row_m1 > -1e20f) ? qsa_k4v4_detail::ex2_approx(row_m1 - new_m1) : 0.0f;

                float psum0 = 0.0f, psum1 = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    s_acc[ni][0] = (s_acc[ni][0] > -1e20f) ? qsa_k4v4_detail::ex2_approx(s_acc[ni][0] - new_m0) : 0.0f;
                    s_acc[ni][1] = (s_acc[ni][1] > -1e20f) ? qsa_k4v4_detail::ex2_approx(s_acc[ni][1] - new_m0) : 0.0f;
                    s_acc[ni][2] = (s_acc[ni][2] > -1e20f) ? qsa_k4v4_detail::ex2_approx(s_acc[ni][2] - new_m1) : 0.0f;
                    s_acc[ni][3] = (s_acc[ni][3] > -1e20f) ? qsa_k4v4_detail::ex2_approx(s_acc[ni][3] - new_m1) : 0.0f;
                    psum0 += s_acc[ni][0] + s_acc[ni][1];
                    psum1 += s_acc[ni][2] + s_acc[ni][3];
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
                    o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                    o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
                }

                #pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    const int n0 = kc * 2;
                    const int n1 = n0 + 1;
                    a_p[kc][0] = qsa_k4v4_detail::pack_16bx2_u32<TailT>(s_acc[n0][0], s_acc[n0][1]);
                    a_p[kc][1] = qsa_k4v4_detail::pack_16bx2_u32<TailT>(s_acc[n0][2], s_acc[n0][3]);
                    a_p[kc][2] = qsa_k4v4_detail::pack_16bx2_u32<TailT>(s_acc[n1][0], s_acc[n1][1]);
                    a_p[kc][3] = qsa_k4v4_detail::pack_16bx2_u32<TailT>(s_acc[n1][2], s_acc[n1][3]);
                }
            }

            // P @ V_tail across 2 D-halves via ldmatrix.x2.trans + mma.{f16,bf16}.m16n8k16
            #pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
                const int c_ld   = tid & 15;
                const int r_sub  = tid >> 4;
                #pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int r        = p * 8 + r_sub;
                    const uint32_t tb  = sh_blk_meta[r >> 2];
                    uint4 val = make_uint4(0u, 0u, 0u, 0u);
                    if (tb != 0xFFFFFFFFu) {
                        const size_t off = static_cast<size_t>(tb + (r & 3)) * D + dh * 128 + c_ld * 8;
                        val = __ldg(reinterpret_cast<const uint4*>(tail.V_tail + off));
                    }
                    sh_KV[r * 16 + (c_ld ^ (r & 7))] = val;
                }
                __syncthreads();

                #pragma unroll
                for (int ni = 0; ni < 16; ++ni) {
                    #pragma unroll
                    for (int kc = 0; kc < 2; ++kc) {
                        const int v_row = kc * 16 + (lane & 15);
                        uint32_t b[2];
                        qsa_k4v4_detail::ldmatrix_x2_trans(b, &sh_KV[v_row * 16 + (ni ^ (v_row & 7))]);
                        qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(o_acc[dh * 16 + ni], a_p[kc], b);
                    }
                }
                __syncthreads();
            }
        }
    }

    // ------------------------------------------------------------------------
    // Epilogue: reuse sh_Q as [4 warps][8 rows][256] FP32 -> 0 B spills!
    // ------------------------------------------------------------------------
    __syncthreads();
    float* sh_out_w = reinterpret_cast<float*>(sh_Q) + warp * (8 * D);
    const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
    const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
    const bool in_orig_space = (tail_blks > 0) || (hist_blks == 0);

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
            const int row = warp * 16 + half * 8 + r;
            if (row < BM_ACTIVE) {
                const int ql    = row / HQ_TILE;
                const int hl    = row - ql * HQ_TILE;
                const int t_idx = t0 + ql;
                if (t_idx < T && hl < hq_cnt) {
                    if (in_orig_space) {
                        qsa_k4v4_detail::tail_orig_epilogue_row_smem_lowreg<D, FUSE_H64_ROT>(
                            sh_out_w + r * D, gate, gate_row_stride, Y, t_idx, hq_base + hl, Hq, lane);
                    } else {
                        qsa_k4v4_detail::k4v4_epilogue_row_smem_lowreg<D, FUSE_H64_ROT>(
                            sh_out_w + r * D, gate, gate_row_stride, Y, t_idx, hq_base + hl, Hq, lane);
                    }
                }
            }
        }
        __syncwarp();
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: Sparse (and Short-T Cluster-Split-KV Dense/Sparse) Rolling-Tail TC
//           Prefill (`qsa_k4v4_tail_sparse_prefill_tc_kernel`)
//   - G * HQ_TILE == 16, 128 threads (4 warps), Static SMEM = 32.5 KB <= 48 KB!
//   - Single CTA covers ALL 12 heads of Flash-Next (gqa=12) or 8 heads of Qwen4 (gqa=8)
//     with ZERO duplicate KV reads!
//   - Phase 1 (K4V4): Blackwell Direct-LDG.256 zero-KV-SMEM `mma.s8.m16n8k32`
//   - Phase 2 (TailT): 100%-overlapped double-buffered cp.async + `mma.{f16,bf16}.m16n8k16`
//   - CLUSTER_SPLIT=true: Blackwell DSMEM Cluster Split-KV (C in {2,4,8}, ZERO workspace!)
// ----------------------------------------------------------------------------
template <
    int D = 256,
    int G = 1,
    int HQ_TILE = 16,
    typename TailT = __half,
    bool FUSE_H64_ROT = false,
    bool CLUSTER_SPLIT = false,
    bool LINEAR_UVA = false
>
__global__ void __launch_bounds__(128, 3)
qsa_k4v4_tail_sparse_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    RollingTailConstView<TailT> tail,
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
    static_assert(D == 256, "qsa_k4v4_tail_sparse_prefill_tc_kernel requires D == 256");
    static_assert(G * HQ_TILE == 16, "G * HQ_TILE must equal 16");
    static_assert(detail::is_fp16<TailT>::value || detail::is_bf16<TailT>::value,
                  "TailT must be __half or __nv_bfloat16");
    constexpr int   kCompactCap = 1024;
    constexpr float kLog2e      = 1.44269504088896340736f;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    int cl_rank = 0;
    int cl_size = 1;
    if constexpr (CLUSTER_SPLIT) {
        auto cl = cooperative_groups::this_cluster();
        cl_rank = static_cast<int>(cl.block_rank());
        cl_size = static_cast<int>(cl.num_blocks());
    }
#else
    constexpr int cl_rank = 0;
    constexpr int cl_size = 1;
#endif

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + HQ_TILE - 1) / HQ_TILE;
    const int hkv      = static_cast<int>(blockIdx.y);
    const int lin_x    = CLUSTER_SPLIT ? (static_cast<int>(blockIdx.x) / cl_size) : static_cast<int>(blockIdx.x);
    const int hq_grp   = (n_hq_grp == 1) ? 0 : (lin_x % n_hq_grp);
    const int t_grp    = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int t0       = t_grp * G;
    if (t0 >= T || hkv >= Hkv || hq_grp * HQ_TILE >= gqa) return;

    const int hq_sub0  = hq_grp * HQ_TILE;
    const int hq_cnt   = min(HQ_TILE, gqa - hq_sub0);
    const int hq_base  = hkv * gqa + hq_sub0;
    const int active_rows = (G == 1) ? hq_cnt : 16;
    const bool has_hi_rows = (active_rows > 8);

    // Static SMEM Union (~32.5 KB total <= 48 KB -> 3 CTAs/SM on RTX 5090!)
    union alignas(16) SparseTailSmemUnion {
        struct {
            alignas(16) uint32_t sh_Q_i8[16][64];     // 4,096 B (K-permuted s8 H256(Q))
            alignas(16) int2     sh_S_i32[2][8][16];  // 2,048 B (XOR-swizzled int2)
            alignas(16) uint2    sh_PW2[2][8][4];     //   512 B (packed u8 P*V_sc)
            alignas(16) float    sh_ksc[2][32];       //   256 B
            alignas(16) float    sh_vsc[2][32];       //   256 B
            alignas(16) int32_t  sh_kpos[2][32];      //   256 B
            alignas(16) uint32_t sh_blk_flat[2][8];   //    64 B
            alignas(8)  float    sh_qsc[2][8];        //    64 B
            alignas(8)  int32_t  sh_qbias[2][8];      //    64 B
            alignas(8)  float    sh_alpha[2][8];      //    64 B
            alignas(8)  float    sh_pwsc[2][8];       //    64 B
            alignas(8)  float    sh_pwbias[2][8];     //    64 B
        } p1;
        struct {
            alignas(16) uint4    sh_Q_tail[16][32];       //  8,192 B (XOR-swizzled TailT Q)
            alignas(16) uint4    sh_KV_tail[2][32][16];   // 16,384 B (2x8 KB double-buffered cp.async)
            alignas(16) float2   sh_S_f32[16][16];        //  2,048 B (XOR-swizzled float2)
            alignas(16) uint4    sh_P_tail[16][4];        //  1,024 B (0-bank-conflict c8 ^ ((r>>1)&3))
            alignas(16) int32_t  sh_kpos2[2][32];         //    256 B
            alignas(16) uint32_t sh_tok_base[2][8];       //     64 B
            alignas(8)  float    sh_alpha2[16];           //     64 B
        } p2;
        struct {
            alignas(16) float    sh_out[16][256];         // 16,384 B (transition H256 & epilogue)
        } ep;
    };
    __shared__ SparseTailSmemUnion sh;
    __shared__ alignas(16) int32_t sh_blks[kCompactCap];  // 4,096 B (hist [0..n_h), tail [cap-n_t..cap))
    __shared__ alignas(16) float   sh_m[16];              //    64 B
    __shared__ alignas(16) float   sh_l[16];              //    64 B
    __shared__ alignas(16) int32_t sh_row_qpos[16];       //    64 B
    __shared__ int32_t             sh_scan_h[4];          //    16 B
    __shared__ int32_t             sh_scan_t[4];          //    16 B
    __shared__ int32_t             sh_cnt[4];             //    16 B ([0]=n_hist, [1]=n_tail, [2]=max_cl, [3]=dense_hist_blks)

    // Load per-row qpos and initialize softmax state (sh_m, sh_l)
    if (tid < 16) {
        const int ql    = tid / HQ_TILE;
        const int hl    = tid - ql * HQ_TILE;
        const int t_idx = t0 + ql;
        sh_row_qpos[tid] = (t_idx < T && hl < hq_cnt) ? __ldg(pos_ids + t_idx) : -1;
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    // Load Rolling-Tail page IDs into scalar registers (0 spills!)
    const int tp_cnt  = (tail.K_tail != nullptr && tail.V_tail != nullptr && tail.tail_page_ids != nullptr)
                        ? tail.tail_pages : 0;
    const int32_t tp0 = (tp_cnt > 0) ? __ldg(tail.tail_page_ids + 0) : -1;
    const int32_t tp1 = (tp_cnt > 1) ? __ldg(tail.tail_page_ids + 1) : -1;
    const int32_t tp2 = (tp_cnt > 2) ? __ldg(tail.tail_page_ids + 2) : -1;
    const int32_t tp3 = (tp_cnt > 3) ? __ldg(tail.tail_page_ids + 3) : -1;

    const bool use_sparse = (sparse_blocks != nullptr) && (n_sparse_blocks > 0);
    if (tid == 0) {
        int max_pos = -1;
        #pragma unroll
        for (int r = 0; r < 16; ++r) max_pos = max(max_pos, sh_row_qpos[r]);
        const int mcl = max_pos + 1;
        sh_cnt[2] = mcl;
        if (!use_sparse) {
            const int total_blks = (mcl > 0) ? ((mcl + 3) >> 2) : 0;
            const int p_cur      = (mcl > 0) ? ((mcl - 1) >> 9) : -1;
            int tail_first_page  = p_cur + 1;
            if (tp_cnt > 0 && p_cur >= 0) {
                #pragma unroll
                for (int k = 0; k < kMaxTailPages; ++k) {
                    if (k >= tp_cnt) break;
                    const int lp = p_cur - k;
                    if (lp < 0) break;
                    const int slot = detail::ring_slot_of(lp, tp_cnt);
                    if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                        tail_first_page = lp;
                    } else {
                        break;
                    }
                }
            }
            const int hb = min(total_blks, max(0, tail_first_page) * kBlocksPerPage);
            sh_cnt[0] = hb;
            sh_cnt[1] = total_blks - hb;
            sh_cnt[3] = hb;
        } else {
            sh_cnt[0] = 0;
            sh_cnt[1] = 0;
            sh_cnt[3] = 0;
        }
    }
    __syncthreads();

    const int max_causal_len = sh_cnt[2];

    // Helper: deterministic 128-thread ballot+prefix compaction of sparse_blocks[t0, chunk_beg..chunk_end)
    // Packs valid history blocks into sh_blks[0..n_h-1] and valid tail blocks into sh_blks[kCompactCap-n_t..kCompactCap-1].
    auto compact_sparse_chunk = [&](int chunk_beg, int chunk_end) {
        if (tid == 0) { sh_cnt[0] = 0; sh_cnt[1] = 0; }
        __syncthreads();
        const int32_t* srow = sparse_blocks + static_cast<size_t>(t0) * n_sparse_blocks;
        for (int b0 = chunk_beg; b0 < chunk_end; b0 += 128) {
            const int bi = b0 + tid;
            int blk_id   = -1;
            bool is_hist = false;
            bool is_tail = false;
            if (bi < chunk_end) {
                blk_id = __ldg(srow + bi);
                if (blk_id >= 0 && (blk_id << 2) < max_causal_len) {
                    if (tp_cnt > 0) {
                        const int lp   = blk_id >> 7;
                        const int slot = detail::ring_slot_of(lp, tp_cnt);
                        is_tail = (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp);
                    }
                    is_hist = !is_tail;
                }
            }
            const uint32_t mh = __ballot_sync(0xffffffffu, is_hist);
            const uint32_t mt = __ballot_sync(0xffffffffu, is_tail);
            const uint32_t lo_mask = (1u << lane) - 1u;
            const int lh = __popc(mh & lo_mask);
            const int lt = __popc(mt & lo_mask);
            if (lane == 0) {
                sh_scan_h[warp] = __popc(mh);
                sh_scan_t[warp] = __popc(mt);
            }
            __syncthreads();
            const int base_h = sh_cnt[0];
            const int base_t = sh_cnt[1];
            int wh = 0, wt = 0;
            if (warp >= 1) { wh += sh_scan_h[0]; wt += sh_scan_t[0]; }
            if (warp >= 2) { wh += sh_scan_h[1]; wt += sh_scan_t[1]; }
            if (warp >= 3) { wh += sh_scan_h[2]; wt += sh_scan_t[2]; }
            if (is_hist) {
                sh_blks[base_h + wh + lh] = blk_id;
            } else if (is_tail) {
                sh_blks[(kCompactCap - 1) - (base_t + wt + lt)] = blk_id;
            }
            __syncthreads();
            if (tid == 0) {
                sh_cnt[0] = base_h + sh_scan_h[0] + sh_scan_h[1] + sh_scan_h[2] + sh_scan_h[3];
                sh_cnt[1] = base_t + sh_scan_t[0] + sh_scan_t[1] + sh_scan_t[2] + sh_scan_t[3];
            }
            __syncthreads();
        }
    };

    const bool single_compact = use_sparse && (n_sparse_blocks <= kCompactCap);
    if (single_compact) {
        compact_sparse_chunk(0, n_sparse_blocks);
    }

    const int n_hist_total = single_compact ? sh_cnt[0] : (use_sparse ? n_sparse_blocks : sh_cnt[0]);
    const int n_tail_total = single_compact ? sh_cnt[1] : (use_sparse ? (tp_cnt > 0 ? n_sparse_blocks : 0) : sh_cnt[1]);
    const int dense_hist_blks = sh_cnt[3];
    const float scale_log2e   = scale * kLog2e;

    bool did_phase1 = false;

    // ------------------------------------------------------------------------
    // PHASE 1: Compressed H256-K4V4 History via Blackwell Direct-LDG.256 `mma.s8.m16n8k32`
    // ------------------------------------------------------------------------
    if (n_hist_total > 0) {
        // Check if this cluster rank has ANY history tiles in the common single-compact / dense case
        bool rank_has_hist = true;
        if (single_compact || !use_sparse) {
            const int n_h_tiles_all = (n_hist_total + 7) >> 3;
            const int h_tbeg = (cl_rank * n_h_tiles_all) / cl_size;
            const int h_tend = ((cl_rank + 1) * n_h_tiles_all) / cl_size;
            rank_has_hist = (h_tbeg < h_tend);
        }

        if (rank_has_hist) {
            // 1a) Load Q, apply H256, quantize to K-permuted nibble-split s8 -> sh.p1.sh_Q_i8[16][64]
            {
                const int tl_q = lane >> 3; // 0..3
                const int ks_q = lane & 7;  // 0..7
                #pragma unroll 1
                for (int r = warp; r < 16; r += 4) {
                    const int ql    = r / HQ_TILE;
                    const int hl    = r - ql * HQ_TILE;
                    const int t_idx = t0 + ql;
                    float qv[8];
                    if (t_idx < T && hl < hq_cnt) {
                        const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(
                            Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + hl)) * D + lane * 8));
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
                    const int r_sw = r & 7;
                    sh.p1.sh_Q_i8[r][((ks_q * 2 + 0) ^ r_sw) * 4 + tl_q] = w0;
                    sh.p1.sh_Q_i8[r][((ks_q * 2 + 1) ^ r_sw) * 4 + tl_q] = w1;

                    int32_t qsum = (i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7);
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                    if (lane == 0) {
                        sh.p1.sh_qsc[r >> 3][r & 7]   = qsc * scale_log2e;
                        sh.p1.sh_qbias[r >> 3][r & 7] = qsum << 3;
                    }
                }
            }
            __syncthreads();

            float o_acc[2][4][4];
            #pragma unroll
            for (int hp = 0; hp < 2; ++hp) {
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    o_acc[hp][dt][0] = 0.0f; o_acc[hp][dt][1] = 0.0f;
                    o_acc[hp][dt][2] = 0.0f; o_acc[hp][dt][3] = 0.0f;
                }
            }

            uint64_t k_reg[4], v_reg[4];
            auto load_k_regs = [&](int slot) {
                const int g_k  = lane >> 2;
                const int tl_k = lane & 3;
                const uint32_t bf = sh.p1.sh_blk_flat[slot][warp * 2 + (g_k >> 2)];
                if (bf != 0xFFFFFFFFu) {
                    const uint32_t* p = KV_pages_k4v4 + static_cast<size_t>(bf) * 256 + (g_k & 3) * 32 + tl_k * 8;
                    qsa_k4v4_detail::ldg256_u64x4(p, k_reg);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) k_reg[i] = 0ULL;
                }
            };
            auto load_v_regs = [&](int slot) {
                const int g_v  = lane >> 2;
                const int tl_v = lane & 3;
                const uint32_t bf = sh.p1.sh_blk_flat[slot][(g_v & 4) + tl_v];
                if (bf != 0xFFFFFFFFu) {
                    const uint32_t* p = KV_pages_k4v4 + static_cast<size_t>(bf) * 256 + 128 + (g_v & 3) * 32 + warp * 8;
                    qsa_k4v4_detail::ldg256_u64x4(p, v_reg);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) v_reg[i] = 0ULL;
                }
            };

            const int n_macro = (!use_sparse || single_compact) ? 1 : ((n_sparse_blocks + kCompactCap - 1) / kCompactCap);
            for (int mc = 0; mc < n_macro; ++mc) {
                if (use_sparse && !single_compact) {
                    compact_sparse_chunk(mc * kCompactCap, min(n_sparse_blocks, (mc + 1) * kCompactCap));
                }
                const int n_h_chunk = use_sparse ? sh_cnt[0] : dense_hist_blks;
                const int n_h_tiles = (n_h_chunk + 7) >> 3;
                const int h_tbeg    = (cl_rank * n_h_tiles) / cl_size;
                const int h_tend    = ((cl_rank + 1) * n_h_tiles) / cl_size;
                if (h_tbeg >= h_tend) continue;
                did_phase1 = true;

                auto prepare_k4_meta = [&](int slot, int tile_idx) {
                    const int ld_b    = tid >> 4;
                    const int ld_l16  = tid & 15;
                    const int lane_b0 = lane & 16;
                    const int b_idx   = tile_idx * 8 + ld_b;
                    int blk_id        = -1;
                    uint32_t blk_flat = 0u;
                    if (ld_l16 == 0) {
                        if (b_idx < n_h_chunk) {
                            blk_id = use_sparse ? sh_blks[b_idx] : b_idx;
                        }
                        if (blk_id >= 0) {
                            if constexpr (LINEAR_UVA) {
                                // Direct linear Host-RAM UVA layout: [max_blocks, Hkv, 256 u32] & [max_blocks, Hkv, 8 f32]
                                blk_flat = static_cast<uint32_t>(blk_id * Hkv + hkv);
                            } else {
                                const int phys_blk = (blk_phys_slots != nullptr && !use_sparse)
                                    ? __ldg(blk_phys_slots + static_cast<size_t>(blk_id))
                                    : blk_id;
                                const int phys = (blk_phys_slots != nullptr && !use_sparse)
                                    ? (phys_blk >> 7)
                                    : __ldg(page_table + (blk_id >> 7));
                                blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
                            }
                        }
                        sh.p1.sh_blk_flat[slot][ld_b] = (blk_id >= 0) ? blk_flat : 0xFFFFFFFFu;
                    }
                    blk_id   = __shfl_sync(0xffffffffu, blk_id,   lane_b0);
                    blk_flat = __shfl_sync(0xffffffffu, blk_flat, lane_b0);
                    const bool valid_blk = (blk_id >= 0);
                    const int  src_b     = valid_blk ? 16 : 0;
                    if (ld_l16 < 4) {
                        const int kp = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
                        sh.p1.sh_kpos[slot][ld_b * 4 + ld_l16] = (kp < max_causal_len) ? kp : -1;
                    }
                    const float* sc_base = KV_pages_sc + static_cast<size_t>(blk_flat) * 8;
                    if constexpr (LINEAR_UVA) {
                        // Avoid cp.async on mapped host UVA memory (illegal/slow on system memory); use L2-cached float4 __ldg!
                        if (ld_l16 == 0) {
                            const float4 v = valid_blk ? __ldg(reinterpret_cast<const float4*>(sc_base))
                                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            *reinterpret_cast<float4*>(&sh.p1.sh_ksc[slot][ld_b * 4]) = v;
                        } else if (ld_l16 == 1) {
                            const float4 v = valid_blk ? __ldg(reinterpret_cast<const float4*>(sc_base + 4))
                                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            *reinterpret_cast<float4*>(&sh.p1.sh_vsc[slot][ld_b * 4]) = v;
                        }
                        asm volatile("cp.async.commit_group;\n");
                    } else {
                        if (ld_l16 == 0) {
                            const uint32_t s_ksc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.p1.sh_ksc[slot][ld_b * 4]));
                            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                                         :: "r"(s_ksc), "l"(sc_base), "r"(src_b));
                        } else if (ld_l16 == 1) {
                            const uint32_t s_vsc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.p1.sh_vsc[slot][ld_b * 4]));
                            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                                         :: "r"(s_vsc), "l"(sc_base + 4), "r"(src_b));
                        }
                        asm volatile("cp.async.commit_group;\n");
                    }
                };

                prepare_k4_meta(0, h_tbeg);
                __syncthreads();
                load_k_regs(0);

                const int n_local = h_tend - h_tbeg;
                for (int li = 0; li < n_local; ++li) {
                    const int cur = li & 1;
                    const int nxt = cur ^ 1;
                    load_v_regs(cur);
                    if (li + 1 < n_local) {
                        prepare_k4_meta(nxt, h_tbeg + li + 1);
                    } else {
                        asm volatile("cp.async.commit_group;\n");
                    }

                    // Q @ K^T: single M=16 tile covers ALL 16 rows (all 12 Flash-Next heads in 1 pass!)
                    {
                        const int a_row_off = lane & 15;
                        const int a_row_sw  = a_row_off & 7;
                        const int a_c4_off  = lane >> 4;
                        int s_acc[4] = {0, 0, 0, 0};
                        #pragma unroll
                        for (int k2 = 0; k2 < 4; ++k2) {
                            uint32_t kw_lo, kw_hi;
                            qsa_k4v4_detail::u64_to_u32x2(k_reg[k2], kw_lo, kw_hi);
                            {
                                const int ks = k2 * 2;
                                const uint32_t b0 = kw_lo & 0x0F0F0F0Fu;
                                const uint32_t b1 = (kw_lo >> 4) & 0x0F0F0F0Fu;
                                uint32_t a[4];
                                qsa_k4v4_detail::ldmatrix_x4(a, &sh.p1.sh_Q_i8[a_row_off][((ks * 2 + a_c4_off) ^ a_row_sw) * 4]);
                                asm volatile(
                                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                    : "+r"(s_acc[0]), "+r"(s_acc[1]), "+r"(s_acc[2]), "+r"(s_acc[3])
                                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
                            }
                            {
                                const int ks = k2 * 2 + 1;
                                const uint32_t b0 = kw_hi & 0x0F0F0F0Fu;
                                const uint32_t b1 = (kw_hi >> 4) & 0x0F0F0F0Fu;
                                uint32_t a[4];
                                qsa_k4v4_detail::ldmatrix_x4(a, &sh.p1.sh_Q_i8[a_row_off][((ks * 2 + a_c4_off) ^ a_row_sw) * 4]);
                                asm volatile(
                                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                    : "+r"(s_acc[0]), "+r"(s_acc[1]), "+r"(s_acc[2]), "+r"(s_acc[3])
                                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
                            }
                            if (k2 == 1) __syncwarp();
                        }
                        const int g_s      = lane >> 2;
                        const int tl_s     = lane & 3;
                        const int s_wr_col = (warp * 4 + tl_s) ^ ((g_s & 3) << 2);
                        sh.p1.sh_S_i32[0][g_s][s_wr_col] = make_int2(s_acc[0], s_acc[1]);
                        if (has_hi_rows) {
                            sh.p1.sh_S_i32[1][g_s][s_wr_col] = make_int2(s_acc[2], s_acc[3]);
                        }
                    }

                    asm volatile("cp.async.wait_group 1;\n");
                    __syncthreads();
                    if (li + 1 < n_local) load_k_regs(nxt);

                    // Online Softmax + u8 P*V_sc quant (8 half-warps x up to 2 passes = 16 rows!)
                    {
                        const int    sm_h     = tid >> 4;
                        const int    sm_l16   = tid & 15;
                        const int    s_rd_col = sm_l16 ^ ((sm_h & 3) << 2);
                        const int2   kp2      = *reinterpret_cast<const int2*>(&sh.p1.sh_kpos[cur][sm_l16 * 2]);
                        const float2 ksc2     = *reinterpret_cast<const float2*>(&sh.p1.sh_ksc[cur][sm_l16 * 2]);
                        const float2 vsc2     = *reinterpret_cast<const float2*>(&sh.p1.sh_vsc[cur][sm_l16 * 2]);

                        #pragma unroll 1
                        for (int hp = 0; hp < 2; ++hp) {
                            if (hp == 1 && !has_hi_rows) break;
                            const int     row   = hp * 8 + sm_h;
                            const int     qpos  = sh_row_qpos[row];
                            const float   qsc   = sh.p1.sh_qsc[hp][sm_h];
                            const int32_t qbias = sh.p1.sh_qbias[hp][sm_h];
                            const int2    dd    = sh.p1.sh_S_i32[hp][sm_h][s_rd_col];
                            const bool    ok0   = (kp2.x >= 0) && (kp2.x <= qpos);
                            const bool    ok1   = (kp2.y >= 0) && (kp2.y <= qpos);
                            const float   v0    = ok0 ? (static_cast<float>(dd.x - qbias) * (qsc * ksc2.x)) : -1e30f;
                            const float   v1    = ok1 ? (static_cast<float>(dd.y - qbias) * (qsc * ksc2.y)) : -1e30f;

                            float tmax = fmaxf(v0, v1);
                            #pragma unroll
                            for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
                            const float old_m = sh_m[row];
                            const float new_m = fmaxf(old_m, tmax);

                            const float p0  = ok0 ? qsa_k4v4_detail::ex2_approx(v0 - new_m) : 0.0f;
                            const float p1  = ok1 ? qsa_k4v4_detail::ex2_approx(v1 - new_m) : 0.0f;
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
                                sh.p1.sh_PW2[hp][sm_h][sm_l16 >> 1] = make_uint2(pk, hi);
                            }
                            if (sm_l16 == 0) {
                                const float alpha = (old_m > -1e20f) ? qsa_k4v4_detail::ex2_approx(old_m - new_m) : 0.0f;
                                sh_m[row]               = new_m;
                                sh_l[row]               = sh_l[row] * alpha + psum;
                                sh.p1.sh_alpha[hp][sm_h]  = alpha;
                                sh.p1.sh_pwsc[hp][sm_h]   = pw_sc;
                                sh.p1.sh_pwbias[hp][sm_h] = static_cast<float>(bsum << 3) * pw_sc;
                            }
                        }
                    }
                    __syncthreads();

                    // INT8 P @ V: Zero-SMEM butterfly transpose + mma.s8.u8 (amortized across hp=0..1!)
                    {
                        const int g_p  = lane >> 2;
                        const int tl_p = lane & 3;
                        const uint32_t sel1 = (g_p & 1) ? 0x3726u : 0x5140u;
                        const uint32_t sel2 = (g_p & 2) ? 0x3276u : 0x5410u;
                        const bool lo_half  = (g_p < 4);

                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) {
                            uint32_t wa, wb;
                            qsa_k4v4_detail::u64_to_u32x2(v_reg[dt], wa, wb);
                            uint32_t va0, va1, va2, va3;
                            {
                                const uint32_t wa1    = __byte_perm(wa, __shfl_xor_sync(0xffffffffu, wa, 4), sel1);
                                const uint32_t ta     = __byte_perm(wa1, __shfl_xor_sync(0xffffffffu, wa1, 8), sel2);
                                const uint32_t ta_lo  = ta & 0x0F0F0F0Fu;
                                const uint32_t ta_hi  = (ta >> 4) & 0x0F0F0F0Fu;
                                const uint32_t peer_a = __shfl_xor_sync(0xffffffffu, lo_half ? ta_hi : ta_lo, 16);
                                va0 = lo_half ? ta_lo : peer_a;
                                va2 = lo_half ? peer_a : ta_hi;
                            }
                            {
                                const uint32_t wb1    = __byte_perm(wb, __shfl_xor_sync(0xffffffffu, wb, 4), sel1);
                                const uint32_t tb     = __byte_perm(wb1, __shfl_xor_sync(0xffffffffu, wb1, 8), sel2);
                                const uint32_t tb_lo  = tb & 0x0F0F0F0Fu;
                                const uint32_t tb_hi  = (tb >> 4) & 0x0F0F0F0Fu;
                                const uint32_t peer_b = __shfl_xor_sync(0xffffffffu, lo_half ? tb_hi : tb_lo, 16);
                                va1 = lo_half ? tb_lo : peer_b;
                                va3 = lo_half ? peer_b : tb_hi;
                            }
                            #pragma unroll
                            for (int hp = 0; hp < 2; ++hp) {
                                if (hp == 1 && !has_hi_rows) break;
                                const uint2 pb = sh.p1.sh_PW2[hp][g_p][tl_p];
                                int dv[4] = {0, 0, 0, 0};
                                asm volatile(
                                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                    : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                                    : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb.x), "r"(pb.y));
                                const float2 aq = *reinterpret_cast<const float2*>(&sh.p1.sh_alpha[hp][tl_p * 2]);
                                const float2 sq = *reinterpret_cast<const float2*>(&sh.p1.sh_pwsc[hp][tl_p * 2]);
                                const float2 bq = *reinterpret_cast<const float2*>(&sh.p1.sh_pwbias[hp][tl_p * 2]);
                                o_acc[hp][dt][0] = fmaf(o_acc[hp][dt][0], aq.x, fmaf(static_cast<float>(dv[0]), sq.x, -bq.x));
                                o_acc[hp][dt][1] = fmaf(o_acc[hp][dt][1], aq.y, fmaf(static_cast<float>(dv[1]), sq.y, -bq.y));
                                o_acc[hp][dt][2] = fmaf(o_acc[hp][dt][2], aq.x, fmaf(static_cast<float>(dv[2]), sq.x, -bq.x));
                                o_acc[hp][dt][3] = fmaf(o_acc[hp][dt][3], aq.y, fmaf(static_cast<float>(dv[3]), sq.y, -bq.y));
                            }
                            __syncwarp();
                        }
                    }
                }
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }

            // Transition Phase 1 -> original space: dump o_acc to sh.ep.sh_out[16][256] & run inverse H256!
            if (did_phase1) {
                const int d_warp = warp * 64;
                const int g_e    = lane >> 2;
                const int tl_e   = lane & 3;
                const int d_in_w = (g_e & 1) | ((g_e & 2) << 1) | ((g_e & 4) >> 1);
                #pragma unroll
                for (int hp = 0; hp < 2; ++hp) {
                    if (hp == 1 && !has_hi_rows) break;
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int d_base = d_warp + dt * 16;
                        sh.ep.sh_out[hp * 8 + tl_e * 2 + 0][d_base + d_in_w]     = o_acc[hp][dt][0];
                        sh.ep.sh_out[hp * 8 + tl_e * 2 + 1][d_base + d_in_w]     = o_acc[hp][dt][1];
                        sh.ep.sh_out[hp * 8 + tl_e * 2 + 0][d_base + 8 + d_in_w] = o_acc[hp][dt][2];
                        sh.ep.sh_out[hp * 8 + tl_e * 2 + 1][d_base + 8 + d_in_w] = o_acc[hp][dt][3];
                    }
                }
                __syncthreads();

                // In-place orthogonal H256 across 4 warps (4 rows/warp -> ~40 cycles!)
                #pragma unroll 1
                for (int r = warp; r < active_rows; r += 4) {
                    float o8[8];
                    float* rp = &sh.ep.sh_out[r][lane * 8];
                    const float4 f0 = *reinterpret_cast<const float4*>(rp);
                    const float4 f1 = *reinterpret_cast<const float4*>(rp + 4);
                    o8[0] = f0.x; o8[1] = f0.y; o8[2] = f0.z; o8[3] = f0.w;
                    o8[4] = f1.x; o8[5] = f1.y; o8[6] = f1.z; o8[7] = f1.w;
                    qsa_k4v4_detail::wht256_warp_8(o8, lane, 1.0f);
                    *reinterpret_cast<float4*>(rp)     = make_float4(o8[0], o8[1], o8[2], o8[3]);
                    *reinterpret_cast<float4*>(rp + 4) = make_float4(o8[4], o8[5], o8[6], o8[7]);
                }
                __syncthreads();
            }
        }
    }

    // ------------------------------------------------------------------------
    // PHASE 2: Uncompressed TailT Pages via 100%-overlapped cp.async + mma.{f16,bf16}.m16n8k16
    // ------------------------------------------------------------------------
    if (n_tail_total > 0 && tp_cnt > 0) {
        bool rank_has_tail = true;
        if (single_compact || !use_sparse) {
            const int n_t_tiles_all = (n_tail_total + 7) >> 3;
            const int t_tbeg = (cl_rank * n_t_tiles_all) / cl_size;
            const int t_tend = ((cl_rank + 1) * n_t_tiles_all) / cl_size;
            rank_has_tail = (t_tbeg < t_tend);
        }

        if (rank_has_tail) {
            const int g_t  = lane >> 2; // 0..7
            const int tl_t = lane & 3;  // 0..3

            // Load original-space O_hist from sh.ep.sh_out into o_tail[8][4] (32 regs) BEFORE aliasing sh.p2!
            float o_tail[8][4];
            if (did_phase1) {
                #pragma unroll
                for (int dh = 0; dh < 2; ++dh) {
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int d_col = dh * 128 + (warp * 4 + dt) * 8 + tl_t * 2;
                        const float2 lo = *reinterpret_cast<const float2*>(&sh.ep.sh_out[g_t][d_col]);
                        o_tail[dh * 4 + dt][0] = lo.x;
                        o_tail[dh * 4 + dt][1] = lo.y;
                        if (has_hi_rows) {
                            const float2 hi = *reinterpret_cast<const float2*>(&sh.ep.sh_out[g_t + 8][d_col]);
                            o_tail[dh * 4 + dt][2] = hi.x;
                            o_tail[dh * 4 + dt][3] = hi.y;
                        } else {
                            o_tail[dh * 4 + dt][2] = 0.0f;
                            o_tail[dh * 4 + dt][3] = 0.0f;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_tail[dt][0] = 0.0f; o_tail[dt][1] = 0.0f;
                    o_tail[dt][2] = 0.0f; o_tail[dt][3] = 0.0f;
                }
            }
            __syncthreads();

            // Load original-space Q (converted to TailT) into XOR-swizzled sh.p2.sh_Q_tail[16][32] (8 KB)
            #pragma unroll 1
            for (int r = warp; r < 16; r += 4) {
                const int ql    = r / HQ_TILE;
                const int hl    = r - ql * HQ_TILE;
                const int t_idx = t0 + ql;
                uint4 q_u4 = make_uint4(0u, 0u, 0u, 0u);
                if (t_idx < T && hl < hq_cnt) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + hl)) * D + lane * 8));
                    q_u4 = detail::convert_bf16x8_to_tail<TailT>(raw);
                }
                sh.p2.sh_Q_tail[r][lane ^ (r & 7)] = q_u4;
            }
            __syncthreads();

            const int a_row_p2  = lane & 15;
            const int a_c8_p2   = lane >> 4;
            const int b_row_p2  = warp * 8 + (lane & 7);
            const int b_c8_p2   = (lane >> 3) & 1;

            bool did_phase2 = false;
            const int n_macro = (!use_sparse || single_compact) ? 1 : ((n_sparse_blocks + kCompactCap - 1) / kCompactCap);
            for (int mc = 0; mc < n_macro; ++mc) {
                if (use_sparse && !single_compact) {
                    compact_sparse_chunk(mc * kCompactCap, min(n_sparse_blocks, (mc + 1) * kCompactCap));
                }
                const int n_t_chunk = use_sparse ? sh_cnt[1] : (n_tail_total);
                const int n_t_tiles = (n_t_chunk + 7) >> 3;
                const int t_tbeg    = (cl_rank * n_t_tiles) / cl_size;
                const int t_tend    = ((cl_rank + 1) * n_t_tiles) / cl_size;
                if (t_tbeg >= t_tend) continue;
                did_phase2 = true;

                auto prepare_tail_meta = [&](int m_slot, int tile_idx) {
                    if (tid < 32) {
                        const int b_local    = tid >> 2;
                        const int tok_in_blk = tid & 3;
                        const int b_idx      = tile_idx * 8 + b_local;
                        int blk_id = -1;
                        if (b_idx < n_t_chunk) {
                            blk_id = use_sparse ? sh_blks[(kCompactCap - 1) - b_idx] : (dense_hist_blks + b_idx);
                        }
                        const bool valid_blk = (blk_id >= 0);
                        if (tok_in_blk == 0) {
                            if (valid_blk) {
                                const int lp        = blk_id >> 7;
                                const int ring_slot = detail::ring_slot_of(lp, tp_cnt);
                                const int slot_tok0 = (blk_id & 127) << 2;
                                sh.p2.sh_tok_base[m_slot][b_local] = static_cast<uint32_t>(
                                    ((ring_slot * Hkv + hkv) * kPageTokens) + slot_tok0);
                            } else {
                                sh.p2.sh_tok_base[m_slot][b_local] = 0xFFFFFFFFu;
                            }
                        }
                        const int kp = valid_blk ? ((blk_id << 2) + tok_in_blk) : -1;
                        sh.p2.sh_kpos2[m_slot][tid] = (kp < max_causal_len) ? kp : -1;
                    }
                };

                auto issue_tail_kv_half = [&](int stage, bool is_v, int dh, int m_slot) {
                    const TailT* base_ptr = is_v ? tail.V_tail : tail.K_tail;
                    const int c_ld        = tid & 15;
                    const int r_sub       = tid >> 4;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int r       = p * 8 + r_sub;
                        const uint32_t tb = sh.p2.sh_tok_base[m_slot][r >> 2];
                        const bool ok     = (tb != 0xFFFFFFFFu);
                        const int src_b   = ok ? 16 : 0;
                        const size_t off  = ok ? (static_cast<size_t>(tb + (r & 3)) * D + dh * 128 + c_ld * 8) : 0ULL;
                        const uint32_t sm = static_cast<uint32_t>(
                            __cvta_generic_to_shared(&sh.p2.sh_KV_tail[stage][r][c_ld ^ (r & 7)]));
                        asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                                     :: "r"(sm), "l"(base_ptr + off), "r"(src_b));
                    }
                    asm volatile("cp.async.commit_group;\n");
                };

                prepare_tail_meta(0, t_tbeg);
                __syncthreads();
                issue_tail_kv_half(0, false, 0, 0); // K_lo[0] -> stage 0

                const int n_local = t_tend - t_tbeg;
                for (int li = 0; li < n_local; ++li) {
                    const int m_cur = li & 1;
                    const int m_nxt = m_cur ^ 1;

                    // Prefetch K_hi[li] -> stage 1 while waiting for K_lo[li] in stage 0
                    issue_tail_kv_half(1, false, 1, m_cur);
                    asm volatile("cp.async.wait_group 1;\n");
                    __syncthreads();

                    float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int ks = 0; ks < 16; ks += 2) {
                        uint32_t a[4], b[2];
                        qsa_k4v4_detail::ldmatrix_x4(a, &sh.p2.sh_Q_tail[a_row_p2][(ks + a_c8_p2) ^ (a_row_p2 & 7)]);
                        qsa_k4v4_detail::ldmatrix_x2(b, &sh.p2.sh_KV_tail[0][b_row_p2][(ks + b_c8_p2) ^ (b_row_p2 & 7)]);
                        qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(s_acc, a, b);
                    }
                    __syncthreads();

                    // Prefetch V_lo[li] -> stage 0 while waiting for K_hi[li] in stage 1
                    issue_tail_kv_half(0, true, 0, m_cur);
                    asm volatile("cp.async.wait_group 1;\n");
                    __syncthreads();

                    #pragma unroll
                    for (int ks = 0; ks < 16; ks += 2) {
                        uint32_t a[4], b[2];
                        qsa_k4v4_detail::ldmatrix_x4(a, &sh.p2.sh_Q_tail[a_row_p2][(16 + ks + a_c8_p2) ^ (a_row_p2 & 7)]);
                        qsa_k4v4_detail::ldmatrix_x2(b, &sh.p2.sh_KV_tail[1][b_row_p2][(ks + b_c8_p2) ^ (b_row_p2 & 7)]);
                        qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(s_acc, a, b);
                    }
                    const int s_wr_col = (warp * 4 + tl_t) ^ ((g_t & 3) << 2);
                    sh.p2.sh_S_f32[g_t][s_wr_col] = make_float2(s_acc[0], s_acc[1]);
                    if (has_hi_rows) {
                        sh.p2.sh_S_f32[g_t + 8][s_wr_col] = make_float2(s_acc[2], s_acc[3]);
                    }
                    __syncthreads();

                    // Prefetch V_hi[li] -> stage 1 + prepare m_nxt metadata during Online Softmax!
                    issue_tail_kv_half(1, true, 1, m_cur);
                    if (li + 1 < n_local) {
                        prepare_tail_meta(m_nxt, t_tbeg + li + 1);
                    }

                    // Exact online softmax continuation + 0-bank-conflict sh_P_tail[16][4] packing!
                    {
                        const int  sm_h     = tid >> 4;
                        const int  sm_l16   = tid & 15;
                        const int  s_rd_col = sm_l16 ^ ((sm_h & 3) << 2);
                        const int2 kp2      = *reinterpret_cast<const int2*>(&sh.p2.sh_kpos2[m_cur][sm_l16 * 2]);
                        const int  c8_p     = sm_l16 >> 2;
                        const int  u32_p    = sm_l16 & 3;

                        #pragma unroll 1
                        for (int hp = 0; hp < 2; ++hp) {
                            if (hp == 1 && !has_hi_rows) break;
                            const int    row  = hp * 8 + sm_h;
                            const int    qpos = sh_row_qpos[row];
                            const float2 s2   = sh.p2.sh_S_f32[row][s_rd_col];
                            const bool   ok0  = (kp2.x >= 0) && (kp2.x <= qpos);
                            const bool   ok1  = (kp2.y >= 0) && (kp2.y <= qpos);
                            const float  v0   = ok0 ? (s2.x * scale_log2e) : -1e30f;
                            const float  v1   = ok1 ? (s2.y * scale_log2e) : -1e30f;

                            float tmax = fmaxf(v0, v1);
                            #pragma unroll
                            for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
                            const float old_m = sh_m[row];
                            const float new_m = fmaxf(old_m, tmax);

                            const float p0 = ok0 ? qsa_k4v4_detail::ex2_approx(v0 - new_m) : 0.0f;
                            const float p1 = ok1 ? qsa_k4v4_detail::ex2_approx(v1 - new_m) : 0.0f;
                            float psum = p0 + p1;
                            #pragma unroll
                            for (int o = 8; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);

                            const int c8_sw = c8_p ^ ((row >> 1) & 3);
                            reinterpret_cast<uint32_t*>(&sh.p2.sh_P_tail[row][c8_sw])[u32_p] =
                                qsa_k4v4_detail::pack_16bx2_u32<TailT>(p0, p1);

                            if (sm_l16 == 0) {
                                const float alpha = (old_m > -1e20f) ? qsa_k4v4_detail::ex2_approx(old_m - new_m) : 0.0f;
                                sh_m[row]            = new_m;
                                sh_l[row]            = sh_l[row] * alpha + psum;
                                sh.p2.sh_alpha2[row] = alpha;
                            }
                        }
                    }

                    // Wait for V_lo[li] in stage 0 (+ sh_P_tail/sh_alpha2/m_nxt ready)
                    asm volatile("cp.async.wait_group 1;\n");
                    __syncthreads();

                    // Rescale o_tail + load a_p[0..1] ONCE for both dh=0 and dh=1!
                    const float alpha_lo = sh.p2.sh_alpha2[g_t];
                    const float alpha_hi = has_hi_rows ? sh.p2.sh_alpha2[g_t + 8] : 0.0f;
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        o_tail[dt][0] *= alpha_lo; o_tail[dt][1] *= alpha_lo;
                        o_tail[dt][2] *= alpha_hi; o_tail[dt][3] *= alpha_hi;
                    }
                    uint32_t a_p[2][4];
                    #pragma unroll
                    for (int kc = 0; kc < 2; ++kc) {
                        const int c8_sw = (kc * 2 + a_c8_p2) ^ ((a_row_p2 >> 1) & 3);
                        qsa_k4v4_detail::ldmatrix_x4(a_p[kc], &sh.p2.sh_P_tail[a_row_p2][c8_sw]);
                    }

                    // P @ V_lo (dh = 0, stage 0)
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int ni = warp * 4 + dt;
                        #pragma unroll
                        for (int kc = 0; kc < 2; ++kc) {
                            const int v_row = kc * 16 + a_row_p2;
                            uint32_t b_v[2];
                            qsa_k4v4_detail::ldmatrix_x2_trans(b_v, &sh.p2.sh_KV_tail[0][v_row][ni ^ (v_row & 7)]);
                            qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(o_tail[dt], a_p[kc], b_v);
                        }
                    }
                    __syncthreads();

                    // Prefetch K_lo[li+1] -> stage 0 (or empty dummy group) while waiting for V_hi[li] in stage 1!
                    if (li + 1 < n_local) {
                        issue_tail_kv_half(0, false, 0, m_nxt);
                    } else {
                        asm volatile("cp.async.commit_group;\n");
                    }
                    asm volatile("cp.async.wait_group 1;\n");
                    __syncthreads();

                    // P @ V_hi (dh = 1, stage 1)
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int ni = warp * 4 + dt;
                        #pragma unroll
                        for (int kc = 0; kc < 2; ++kc) {
                            const int v_row = kc * 16 + a_row_p2;
                            uint32_t b_v[2];
                            qsa_k4v4_detail::ldmatrix_x2_trans(b_v, &sh.p2.sh_KV_tail[1][v_row][ni ^ (v_row & 7)]);
                            qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(o_tail[4 + dt], a_p[kc], b_v);
                        }
                    }
                    __syncthreads();
                }
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }

            // Dump final o_tail[8][4] -> sh.ep.sh_out[16][256] (if did_phase2, or even if only did_phase1!)
            if (did_phase2 || did_phase1) {
                #pragma unroll
                for (int dh = 0; dh < 2; ++dh) {
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int d_col = dh * 128 + (warp * 4 + dt) * 8 + tl_t * 2;
                        *reinterpret_cast<float2*>(&sh.ep.sh_out[g_t][d_col]) =
                            make_float2(o_tail[dh * 4 + dt][0], o_tail[dh * 4 + dt][1]);
                        if (has_hi_rows) {
                            *reinterpret_cast<float2*>(&sh.ep.sh_out[g_t + 8][d_col]) =
                                make_float2(o_tail[dh * 4 + dt][2], o_tail[dh * 4 + dt][3]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // ------------------------------------------------------------------------
    // Epilogue: Optional Blackwell DSMEM Cluster-Split-KV Reduction -> Gate/H64 -> Y
    // ------------------------------------------------------------------------
    if constexpr (CLUSTER_SPLIT) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (cl_size > 1) {
            auto cl = cooperative_groups::this_cluster();
            cl.sync();
            if (cl_rank == 0) {
                #pragma unroll 1
                for (int r = warp; r < active_rows; r += 4) {
                    const int ql    = r / HQ_TILE;
                    const int hl    = r - ql * HQ_TILE;
                    const int t_idx = t0 + ql;
                    if (t_idx >= T || hl >= hq_cnt) continue;

                    float m_max = -1e30f;
                    for (int pr = 0; pr < cl_size; ++pr) {
                        const float* p_m = cl.map_shared_rank(sh_m, pr);
                        const float* p_l = cl.map_shared_rank(sh_l, pr);
                        const float lp   = p_l[r];
                        const float mp   = (lp > 0.0f) ? p_m[r] : -1e30f;
                        m_max = fmaxf(m_max, mp);
                    }
                    float l_tot = 0.0f;
                    float o8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    for (int pr = 0; pr < cl_size; ++pr) {
                        const float* p_m = cl.map_shared_rank(sh_m, pr);
                        const float* p_l = cl.map_shared_rank(sh_l, pr);
                        const float lp   = p_l[r];
                        if (lp > 0.0f) {
                            const float w = qsa_k4v4_detail::ex2_approx(p_m[r] - m_max);
                            l_tot += lp * w;
                            const float* p_o = cl.map_shared_rank(&sh.ep.sh_out[0][0], pr) + r * 256 + lane * 8;
                            const float4 f0 = *reinterpret_cast<const float4*>(p_o);
                            const float4 f1 = *reinterpret_cast<const float4*>(p_o + 4);
                            o8[0] = fmaf(f0.x, w, o8[0]); o8[1] = fmaf(f0.y, w, o8[1]);
                            o8[2] = fmaf(f0.z, w, o8[2]); o8[3] = fmaf(f0.w, w, o8[3]);
                            o8[4] = fmaf(f1.x, w, o8[4]); o8[5] = fmaf(f1.y, w, o8[5]);
                            o8[6] = fmaf(f1.z, w, o8[6]); o8[7] = fmaf(f1.w, w, o8[7]);
                        }
                    }
                    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o8[i] *= inv_l;
                    detail::tail_orig_epilogue_warp_8<D, FUSE_H64_ROT>(
                        o8, gate, gate_row_stride, Y, t_idx, hq_base + hl, Hq, lane);
                }
            }
            cl.sync();
            return;
        }
#endif
    }

    // Non-cluster single-CTA epilogue (4 warps across active_rows)
    #pragma unroll 1
    for (int r = warp; r < active_rows; r += 4) {
        const int ql    = r / HQ_TILE;
        const int hl    = r - ql * HQ_TILE;
        const int t_idx = t0 + ql;
        if (t_idx >= T || hl >= hq_cnt) continue;
        const float lv    = sh_l[r];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        float o8[8];
        if (lv > 0.0f) {
            const float* rp = &sh.ep.sh_out[r][lane * 8];
            const float4 f0 = *reinterpret_cast<const float4*>(rp);
            const float4 f1 = *reinterpret_cast<const float4*>(rp + 4);
            o8[0] = f0.x * inv_l; o8[1] = f0.y * inv_l; o8[2] = f0.z * inv_l; o8[3] = f0.w * inv_l;
            o8[4] = f1.x * inv_l; o8[5] = f1.y * inv_l; o8[6] = f1.z * inv_l; o8[7] = f1.w * inv_l;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) o8[i] = 0.0f;
        }
        detail::tail_orig_epilogue_warp_8<D, FUSE_H64_ROT>(
            o8, gate, gate_row_stride, Y, t_idx, hq_base + hl, Hq, lane);
    }
}

// ----------------------------------------------------------------------------
// Kernel 3: High-Throughput 256-Thread G=4 Multi-Query Union+Mask TC Prefill
//           (`qsa_k4v4_tail_mq4_prefill_tc_kernel`)
//   - Processes G=4 consecutive query tokens x HQ_TILE heads in ONE CTA
//     (48 rows = 3 exact M=16 tiles for Flash-Next gqa=12; 32 rows = 2 M=16 tiles for Qwen4 gqa=8!)
//   - Deterministic SMEM hash-union + per-query 4-bit mask cuts K4V4 + FP16 Tail
//     L2 bandwidth by up to 4x while staying 100% mathematically exact per token
//     AND 100% deterministic (`10x` CUDA Graph `diff_bits == 0`)!
//   - Phase 1 (K4V4): BKV=64 tokens (16 blks/tile), overlapped cp.async + `mma.s8.m16n8k32` + 5-op PRMT
//   - Phase 2 (TailT): BKV=32 tokens (8 blks/tile), 8-warp split-K `mma.{f16,bf16}.m16n8k16`
//   - Static SMEM <= 46.5 KB (<= 48 KB gate -> 2 CTAs/SM = 16 warps/SM!), 0 B spills/stack/lmem!
// ----------------------------------------------------------------------------
template <
    int D = 256,
    int G = 4,
    int HQ_TILE = 12,
    typename TailT = __half,
    bool FUSE_H64_ROT = false
>
__global__ void __launch_bounds__(256, 2)
qsa_k4v4_tail_mq4_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    RollingTailConstView<TailT> tail,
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
    static_assert(D == 256, "qsa_k4v4_tail_mq4_prefill_tc_kernel requires D == 256");
    static_assert(G == 4, "qsa_k4v4_tail_mq4_prefill_tc_kernel requires G == 4");
    static_assert((G * HQ_TILE) % 16 == 0 && (G * HQ_TILE) <= 48,
                  "G * HQ_TILE must be 16, 32, or 48");
    static_assert(detail::is_fp16<TailT>::value || detail::is_bf16<TailT>::value,
                  "TailT must be __half or __nv_bfloat16");

    constexpr int   BM_ACTIVE = G * HQ_TILE;      // 48 (gqa=12), 32 (gqa=8), 16 (gqa=4)
    constexpr int   M_TILES   = BM_ACTIVE / 16;   // 3, 2, or 1
    constexpr int   N_RGRP    = BM_ACTIVE / 8;    // 6, 4, or 2
    constexpr int   kHistCap  = 1024;
    constexpr int   kHashSize = 2048;
    constexpr int   kHashMask = kHashSize - 1;
    constexpr int   kTailCap  = kMaxTailPages * kBlocksPerPage; // 512
    constexpr float kLog2e    = 1.44269504088896340736f;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + HQ_TILE - 1) / HQ_TILE;
    const int hkv      = static_cast<int>(blockIdx.y);
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int hq_grp   = (n_hq_grp == 1) ? 0 : (lin_x % n_hq_grp);
    const int t_grp_r  = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int n_t_grps = (T + G - 1) / G;
    const int t_grp    = (sparse_blocks == nullptr) ? ((n_t_grps - 1) - t_grp_r) : t_grp_r;
    const int t0       = t_grp * G;
    if (t0 >= T || hkv >= Hkv || hq_grp * HQ_TILE >= gqa) return;

    const int hq_sub0  = hq_grp * HQ_TILE;
    const int hq_cnt   = min(HQ_TILE, gqa - hq_sub0);
    const int hq_base  = hkv * gqa + hq_sub0;

    union alignas(16) Mq4SmemUnion {
        struct {
            union alignas(16) {
                struct {
                    alignas(16) int32_t  sh_ht_key[kHashSize];    // 8,192 B
                    alignas(16) uint32_t sh_ht_mask[kHashSize];   // 8,192 B
                    alignas(16) uint32_t sh_tail_bm[kTailCap / 4];//   512 B
                } comp;
                struct {
                    alignas(16) uint32_t sh_Q_i8[BM_ACTIVE][64];  // 12,288 B (48x256B)
                    alignas(16) uint32_t sh_K4_S[96][32];         // 12,288 B (8KB K4 -> 12KB int2 sh_S[48][32])
                    alignas(16) uint32_t sh_V4[64][32];           //  8,192 B (0-bank-conflict V4)
                    alignas(16) uint2    sh_PW2[2][BM_ACTIVE][4]; //  3,072 B
                    alignas(16) float    sh_ksc[2][64];           //    512 B
                    alignas(16) float    sh_vsc[2][64];           //    512 B
                    alignas(16) int32_t  sh_kpos[2][64];          //    512 B
                    alignas(16) uint32_t sh_blk_flat[2][16];      //    128 B
                    alignas(16) uint8_t  sh_bqmask[2][16];        //     32 B
                    alignas(16) float    sh_qsc[BM_ACTIVE];       //    192 B
                    alignas(16) int32_t  sh_qbias[BM_ACTIVE];     //    192 B
                    alignas(16) float    sh_alpha[BM_ACTIVE];     //    192 B
                    alignas(16) float    sh_pwsc[BM_ACTIVE];      //    192 B
                    alignas(16) float    sh_pwbias[BM_ACTIVE];    //    192 B
                } p1;
            } u;
            alignas(16) uint32_t sh_hist_packed[kHistCap];        //  4,096 B: (blk_id << 4) | qm
        } phase1;
        struct {
            alignas(16) uint4    sh_Q_tail[BM_ACTIVE][32];        // 24,576 B (48x512B)
            alignas(16) uint4    sh_KV_tail[2][32][16];           // 16,384 B (2 stages x 8KB; stage 1 aliases 6KB sh_S2!)
            alignas(16) uint4    sh_P_tail[BM_ACTIVE][4];         //  3,072 B (48x64B, 0-bank-conflict)
            alignas(16) int32_t  sh_kpos2[2][32];                 //    256 B
            alignas(16) uint32_t sh_tok_base[2][8];               //     64 B
            alignas(16) uint8_t  sh_tqmask2[2][8];                //     16 B
            alignas(16) float    sh_alpha2[BM_ACTIVE];            //    192 B
        } p2;
        struct {
            alignas(16) float    sh_out[16][256];                 // 16,384 B (1 M=16 tile at a time!)
        } ep;
    };
    __shared__ Mq4SmemUnion        sh;
    __shared__ alignas(16) int32_t sh_tail_blks[kTailCap];   // 2,048 B
    __shared__ alignas(16) uint8_t sh_tail_qmask[kTailCap];  //   512 B
    __shared__ alignas(16) float   sh_m[BM_ACTIVE];          //   192 B
    __shared__ alignas(16) float   sh_l[BM_ACTIVE];          //   192 B
    __shared__ int32_t             sh_qpos[G];               //    16 B
    __shared__ int32_t             sh_cnt[8];                //    32 B
    __shared__ int32_t             sh_scan[8];               //    32 B

    if (tid < G) {
        sh_qpos[tid] = (t0 + tid < T) ? __ldg(pos_ids + t0 + tid) : -1;
    }
    if (tid < BM_ACTIVE) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    const int tp_cnt  = (tail.K_tail != nullptr && tail.V_tail != nullptr && tail.tail_page_ids != nullptr)
                        ? tail.tail_pages : 0;
    const int32_t tp0 = (tp_cnt > 0) ? __ldg(tail.tail_page_ids + 0) : -1;
    const int32_t tp1 = (tp_cnt > 1) ? __ldg(tail.tail_page_ids + 1) : -1;
    const int32_t tp2 = (tp_cnt > 2) ? __ldg(tail.tail_page_ids + 2) : -1;
    const int32_t tp3 = (tp_cnt > 3) ? __ldg(tail.tail_page_ids + 3) : -1;

    const bool use_sparse = (sparse_blocks != nullptr) && (n_sparse_blocks > 0);
    if (tid == 0) {
        int max_pos = -1;
        #pragma unroll
        for (int q = 0; q < G; ++q) max_pos = max(max_pos, sh_qpos[q]);
        const int mcl = max_pos + 1;
        sh_cnt[2] = mcl;
        if (!use_sparse) {
            const int total_blks = (mcl > 0) ? ((mcl + 3) >> 2) : 0;
            const int p_cur      = (mcl > 0) ? ((mcl - 1) >> 9) : -1;
            int tail_first_page  = p_cur + 1;
            if (tp_cnt > 0 && p_cur >= 0) {
                #pragma unroll
                for (int k = 0; k < kMaxTailPages; ++k) {
                    if (k >= tp_cnt) break;
                    const int lp = p_cur - k;
                    if (lp < 0) break;
                    const int slot = detail::ring_slot_of(lp, tp_cnt);
                    if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                        tail_first_page = lp;
                    } else {
                        break;
                    }
                }
            }
            const int hb = min(total_blks, max(0, tail_first_page) * kBlocksPerPage);
            sh_cnt[0] = hb;
            sh_cnt[1] = total_blks - hb;
            sh_cnt[3] = hb;
            sh_cnt[4] = 0; // single pass
        } else {
            sh_cnt[0] = 0;
            sh_cnt[1] = 0;
            sh_cnt[3] = 0;
            sh_cnt[4] = 0;
        }
    }
    __syncthreads();

    const int max_causal_len = sh_cnt[2];
    const int dense_hist_blks = sh_cnt[3];
    const float scale_log2e  = scale * kLog2e;

    // Single shared accumulator buffer reused across Phase 1 (K4V4) and Phase 2 (TailT) -> ONLY 48 regs (gqa=12) / 32 regs (gqa=8)!
    float o_buf[M_TILES][4][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o_buf[mt][dt][0] = 0.0f; o_buf[mt][dt][1] = 0.0f;
            o_buf[mt][dt][2] = 0.0f; o_buf[mt][dt][3] = 0.0f;
        }
    }

    bool did_phase1     = false;
    bool chunked_sparse = false;
    int  n_macro        = 1;

    // For large sparse lists (> 600 blocks), collect ALL tail blocks once upfront
    if (use_sparse && n_sparse_blocks > 600) {
        chunked_sparse = true;
        n_macro        = (n_sparse_blocks + 249) / 250;
        if (tp_cnt > 0) {
            if (tid < kTailCap / 4) sh.phase1.u.comp.sh_tail_bm[tid] = 0u;
            __syncthreads();
            const int tot_entries = G * n_sparse_blocks;
            #pragma unroll 1
            for (int idx = tid; idx < tot_entries; idx += 256) {
                const int q  = idx / n_sparse_blocks;
                const int bi = idx - q * n_sparse_blocks;
                const int qp = sh_qpos[q];
                if (qp < 0) continue;
                const int blk_id = __ldg(sparse_blocks + static_cast<size_t>(t0 + q) * n_sparse_blocks + bi);
                if (blk_id < 0 || (blk_id << 2) > qp) continue;
                const int lp   = blk_id >> 7;
                const int slot = detail::ring_slot_of(lp, tp_cnt);
                if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                    const int t_idx = slot * kBlocksPerPage + (blk_id & 127);
                    atomicOr(&sh.phase1.u.comp.sh_tail_bm[t_idx >> 2], (1u << q) << ((t_idx & 3) * 8));
                }
            }
            __syncthreads();
            if (tid == 0) sh_cnt[1] = 0;
            __syncthreads();
            const int max_t = tp_cnt * kBlocksPerPage;
            #pragma unroll 1
            for (int b0 = 0; b0 < max_t; b0 += 256) {
                const int t_idx = b0 + tid;
                uint8_t qm = 0;
                int blk_id = -1;
                if (t_idx < max_t) {
                    const uint32_t w = sh.phase1.u.comp.sh_tail_bm[t_idx >> 2];
                    qm = static_cast<uint8_t>((w >> ((t_idx & 3) * 8)) & 0xFu);
                    if (qm != 0) {
                        const int slot = t_idx >> 7;
                        const int bip  = t_idx & 127;
                        const int lp   = detail::select_tail_pid(slot, tp0, tp1, tp2, tp3);
                        blk_id = (lp >= 0) ? (lp * kBlocksPerPage + bip) : -1;
                        if (blk_id < 0) qm = 0;
                    }
                }
                const bool ok = (qm != 0);
                const uint32_t m = __ballot_sync(0xffffffffu, ok);
                const int l_off  = __popc(m & ((1u << lane) - 1u));
                if (lane == 0) sh_scan[warp] = __popc(m);
                __syncthreads();
                const int base = sh_cnt[1];
                int w_off = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) if (w < warp) w_off += sh_scan[w];
                if (ok) {
                    sh_tail_blks[base + w_off + l_off]  = blk_id;
                    sh_tail_qmask[base + w_off + l_off] = qm;
                }
                __syncthreads();
                if (tid == 0) {
                    int tot = base;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) tot += sh_scan[w];
                    sh_cnt[1] = tot;
                }
                __syncthreads();
            }
        }
    }

    // ------------------------------------------------------------------------
    // PHASE 1: Compressed H256-K4V4 History (BKV=64, 256T, mma.s8.m16n8k32 + 5-op PRMT)
    //   Single-site sparse union (zero duplicate inlining -> fits in L1 I-cache!):
    //   - Identical-group fast-path: 0 atomics, 2 ballot passes!
    //   - General per-token varying path: coalesced insert + zero-global-reload compaction
    //     + 256T in-SMEM bitonic sort -> 100% deterministic ascending `blk_id` order!
    // ------------------------------------------------------------------------
    if (use_sparse || dense_hist_blks > 0) {
        #pragma unroll 1
        for (int mc = 0; mc < n_macro; ++mc) {
            if (use_sparse) {
                const int sp_beg        = chunked_sparse ? (mc * 250) : 0;
                const int sp_end        = chunked_sparse ? min(n_sparse_blocks, (mc + 1) * 250) : n_sparse_blocks;
                const bool collect_tail = !chunked_sparse;
                const int span          = sp_end - sp_beg;

                const int32_t* sr0 = sparse_blocks + static_cast<size_t>(t0 + 0) * n_sparse_blocks;
                const int32_t* sr1 = (t0 + 1 < T) ? (sparse_blocks + static_cast<size_t>(t0 + 1) * n_sparse_blocks) : sr0;
                const int32_t* sr2 = (t0 + 2 < T) ? (sparse_blocks + static_cast<size_t>(t0 + 2) * n_sparse_blocks) : sr0;
                const int32_t* sr3 = (t0 + 3 < T) ? (sparse_blocks + static_cast<size_t>(t0 + 3) * n_sparse_blocks) : sr0;
                const uint8_t full_qmask = static_cast<uint8_t>(
                    1u | ((t0 + 1 < T) ? 2u : 0u) | ((t0 + 2 < T) ? 4u : 0u) | ((t0 + 3 < T) ? 8u : 0u));

                // 1) Fast equality check across [sp_beg, sp_end) (only 2 iters for 513 blocks!)
                bool local_same = (span <= kHistCap);
                if (local_same) {
                    #pragma unroll 1
                    for (int bi = sp_beg + tid; bi < sp_end; bi += 256) {
                        const int32_t b0 = __ldg(sr0 + bi);
                        const int32_t b1 = __ldg(sr1 + bi);
                        const int32_t b2 = __ldg(sr2 + bi);
                        const int32_t b3 = __ldg(sr3 + bi);
                        if (b0 != b1 || b0 != b2 || b0 != b3) {
                            local_same = false;
                            break;
                        }
                    }
                }
                if (__syncthreads_and(local_same)) {
                    if (tid == 0) {
                        sh_cnt[0] = 0;
                        if (collect_tail) sh_cnt[1] = 0;
                        sh_cnt[4] = 0;
                    }
                    __syncthreads();
                    #pragma unroll 1
                    for (int b0 = sp_beg; b0 < sp_end; b0 += 256) {
                        const int bi = b0 + tid;
                        int blk_id = -1;
                        bool is_hist = false, is_tail = false;
                        if (bi < sp_end) {
                            blk_id = __ldg(sr0 + bi);
                            if (blk_id >= 0 && (blk_id << 2) < max_causal_len) {
                                if (tp_cnt > 0) {
                                    const int lp   = blk_id >> 7;
                                    const int slot = detail::ring_slot_of(lp, tp_cnt);
                                    is_tail = (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp);
                                }
                                is_hist = !is_tail;
                            }
                        }
                        const uint32_t mh = __ballot_sync(0xffffffffu, is_hist);
                        const uint32_t mt = __ballot_sync(0xffffffffu, collect_tail && is_tail);
                        const uint32_t lm = (1u << lane) - 1u;
                        const int lh = __popc(mh & lm);
                        const int lt = __popc(mt & lm);
                        if (lane == 0) {
                            sh_scan[warp] = __popc(mh) | (__popc(mt) << 16);
                        }
                        __syncthreads();
                        const int base_h = sh_cnt[0];
                        const int base_t = sh_cnt[1];
                        int wh = 0, wt = 0;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            if (w < warp) {
                                wh += (sh_scan[w] & 0xFFFF);
                                wt += (sh_scan[w] >> 16);
                            }
                        }
                        if (is_hist) {
                            const int dst = base_h + wh + lh;
                            sh.phase1.sh_hist_packed[dst] = (static_cast<uint32_t>(blk_id) << 4) | static_cast<uint32_t>(full_qmask);
                        } else if (collect_tail && is_tail) {
                            const int dst = base_t + wt + lt;
                            if (dst < kTailCap) {
                                sh_tail_blks[dst]  = blk_id;
                                sh_tail_qmask[dst] = full_qmask;
                            }
                        }
                        __syncthreads();
                        if (tid == 0) {
                            int th = base_h, tt = base_t;
                            #pragma unroll
                            for (int w = 0; w < 8; ++w) {
                                th += (sh_scan[w] & 0xFFFF);
                                tt += (sh_scan[w] >> 16);
                            }
                            sh_cnt[0] = th;
                            if (collect_tail) sh_cnt[1] = min(tt, kTailCap);
                        }
                        __syncthreads();
                    }
                } else {
                    // 2) General Per-Token Varying Sparse Path: SMEM Hash-Union + Zero-Reload Compaction + Bitonic Sort
                    #pragma unroll 1
                    for (int i = tid; i < kHashSize; i += 256) {
                        sh.phase1.u.comp.sh_ht_key[i]  = -1;
                        sh.phase1.u.comp.sh_ht_mask[i] = 0u;
                    }
                    if (collect_tail && tp_cnt > 0) {
                        if (tid < kTailCap / 4) sh.phase1.u.comp.sh_tail_bm[tid] = 0u;
                    }
                    if (tid == 0) {
                        sh_cnt[0] = 0;
                        sh_cnt[4] = 0;
                        sh_cnt[5] = 0;
                    }
                    __syncthreads();

                    auto ht_insert = [&](int blk_id, uint32_t qm_bits) {
                        uint32_t h = (static_cast<uint32_t>(blk_id) * 2654435761u) >> 21;
                        #pragma unroll 1
                        for (int probe = 0; probe < 64; ++probe) {
                            const int slot = static_cast<int>((h + probe) & kHashMask);
                            int32_t prev = sh.phase1.u.comp.sh_ht_key[slot];
                            if (prev == -1) {
                                prev = atomicCAS(&sh.phase1.u.comp.sh_ht_key[slot], -1, blk_id);
                                if (prev == -1) {
                                    const int cnt = atomicAdd(&sh_cnt[5], 1);
                                    if (cnt >= kHistCap) sh_cnt[4] = 1;
                                    prev = blk_id;
                                }
                            }
                            if (prev == blk_id) {
                                atomicOr(&sh.phase1.u.comp.sh_ht_mask[slot], qm_bits);
                                break;
                            }
                            if (probe == 63) sh_cnt[4] = 1;
                        }
                    };

                    // Coalesced insert: when all 4 queries share the same block at `bi`, insert ONCE!
                    #pragma unroll 1
                    for (int bi = sp_beg + tid; bi < sp_end; bi += 256) {
                        const int32_t b0 = __ldg(sr0 + bi);
                        const int32_t b1 = __ldg(sr1 + bi);
                        const int32_t b2 = __ldg(sr2 + bi);
                        const int32_t b3 = __ldg(sr3 + bi);
                        if (b0 == b1 && b0 == b2 && b0 == b3) {
                            if (b0 >= 0 && (b0 << 2) < max_causal_len) {
                                uint32_t qm = 0u;
                                if (sh_qpos[0] >= 0 && (b0 << 2) <= sh_qpos[0]) qm |= 1u;
                                if (sh_qpos[1] >= 0 && (b0 << 2) <= sh_qpos[1]) qm |= 2u;
                                if (sh_qpos[2] >= 0 && (b0 << 2) <= sh_qpos[2]) qm |= 4u;
                                if (sh_qpos[3] >= 0 && (b0 << 2) <= sh_qpos[3]) qm |= 8u;
                                if (qm != 0u) {
                                    bool is_t = false;
                                    if (tp_cnt > 0) {
                                        const int lp   = b0 >> 7;
                                        const int slot = detail::ring_slot_of(lp, tp_cnt);
                                        if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                                            is_t = true;
                                            if (collect_tail) {
                                                const int t_idx = slot * kBlocksPerPage + (b0 & 127);
                                                atomicOr(&sh.phase1.u.comp.sh_tail_bm[t_idx >> 2], qm << ((t_idx & 3) * 8));
                                            }
                                        }
                                    }
                                    if (!is_t) ht_insert(b0, qm);
                                }
                            }
                        } else {
                            #pragma unroll 1
                            for (int q = 0; q < 4; ++q) {
                                const int qp     = sh_qpos[q];
                                const int blk_id = (q == 0) ? b0 : ((q == 1) ? b1 : ((q == 2) ? b2 : b3));
                                if (qp < 0 || blk_id < 0 || (blk_id << 2) > qp) continue;
                                bool is_t = false;
                                if (tp_cnt > 0) {
                                    const int lp   = blk_id >> 7;
                                    const int slot = detail::ring_slot_of(lp, tp_cnt);
                                    if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                                        is_t = true;
                                        if (collect_tail) {
                                            const int t_idx = slot * kBlocksPerPage + (blk_id & 127);
                                            atomicOr(&sh.phase1.u.comp.sh_tail_bm[t_idx >> 2], (1u << q) << ((t_idx & 3) * 8));
                                        }
                                    }
                                }
                                if (!is_t) ht_insert(blk_id, 1u << q);
                            }
                        }
                    }
                    __syncthreads();

                    // Compact tail blocks deterministically in ascending (slot, bip) order!
                    if (collect_tail && tp_cnt > 0) {
                        if (tid == 0) sh_cnt[1] = 0;
                        __syncthreads();
                        const int max_t = tp_cnt * kBlocksPerPage;
                        #pragma unroll 1
                        for (int b0 = 0; b0 < max_t; b0 += 256) {
                            const int t_idx = b0 + tid;
                            uint8_t qm = 0;
                            int blk_id = -1;
                            if (t_idx < max_t) {
                                const uint32_t w = sh.phase1.u.comp.sh_tail_bm[t_idx >> 2];
                                qm = static_cast<uint8_t>((w >> ((t_idx & 3) * 8)) & 0xFu);
                                if (qm != 0) {
                                    const int slot = t_idx >> 7;
                                    const int bip  = t_idx & 127;
                                    const int lp   = detail::select_tail_pid(slot, tp0, tp1, tp2, tp3);
                                    blk_id = (lp >= 0) ? (lp * kBlocksPerPage + bip) : -1;
                                    if (blk_id < 0) qm = 0;
                                }
                            }
                            const bool ok = (qm != 0);
                            const uint32_t m = __ballot_sync(0xffffffffu, ok);
                            const int l_off  = __popc(m & ((1u << lane) - 1u));
                            if (lane == 0) sh_scan[warp] = __popc(m);
                            __syncthreads();
                            const int base = sh_cnt[1];
                            int w_off = 0;
                            #pragma unroll
                            for (int w = 0; w < 8; ++w) if (w < warp) w_off += sh_scan[w];
                            if (ok) {
                                const int dst = base + w_off + l_off;
                                sh_tail_blks[dst]  = blk_id;
                                sh_tail_qmask[dst] = qm;
                            }
                            __syncthreads();
                            if (tid == 0) {
                                int tot = base;
                                #pragma unroll
                                for (int w = 0; w < 8; ++w) tot += sh_scan[w];
                                sh_cnt[1] = tot;
                            }
                            __syncthreads();
                        }
                    }

                    // If single-pass hash table overflowed kHistCap (1024), retry in 250-block macro slices (tail already collected!)
                    if (sh_cnt[4] != 0 && !chunked_sparse) {
                        chunked_sparse = true;
                        n_macro        = (n_sparse_blocks + 249) / 250;
                        mc             = -1;
                        continue;
                    }

                    // Zero-global-reload compaction straight from sh_ht_key[0..2047] -> sh_hist_packed[0..n_h-1]!
                    #pragma unroll 1
                    for (int s0 = 0; s0 < kHashSize; s0 += 256) {
                        const int s      = s0 + tid;
                        const int blk_id = sh.phase1.u.comp.sh_ht_key[s];
                        const bool emit  = (blk_id >= 0);
                        const uint32_t m = __ballot_sync(0xffffffffu, emit);
                        const int l_off  = __popc(m & ((1u << lane) - 1u));
                        if (lane == 0) sh_scan[warp] = __popc(m);
                        __syncthreads();
                        const int base = sh_cnt[0];
                        int w_off = 0;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) if (w < warp) w_off += sh_scan[w];
                        if (emit) {
                            const int dst = base + w_off + l_off;
                            if (dst < kHistCap) {
                                const uint32_t qm = sh.phase1.u.comp.sh_ht_mask[s] & 0xFu;
                                sh.phase1.sh_hist_packed[dst] = (static_cast<uint32_t>(blk_id) << 4) | qm;
                            }
                        }
                        __syncthreads();
                        if (tid == 0) {
                            int tot = base;
                            #pragma unroll
                            for (int w = 0; w < 8; ++w) tot += sh_scan[w];
                            sh_cnt[0] = min(tot, kHistCap);
                        }
                        __syncthreads();
                    }

                    // Deterministic 256-thread in-SMEM bitonic sort -> ascending `blk_id` (0-bit Graph drift + sequential L2!)
                    const int n_h_sort = sh_cnt[0];
                    if (n_h_sort > 1) {
                        int pad = 1;
                        while (pad < n_h_sort) pad <<= 1;
                        #pragma unroll 1
                        for (int i = n_h_sort + tid; i < pad; i += 256) {
                            sh.phase1.sh_hist_packed[i] = 0xFFFFFFFFu;
                        }
                        __syncthreads();
                        const int half_pad = pad >> 1;
                        #pragma unroll 1
                        for (int k = 2; k <= pad; k <<= 1) {
                            #pragma unroll 1
                            for (int j = k >> 1; j > 0; j >>= 1) {
                                #pragma unroll 1
                                for (int pair = tid; pair < half_pad; pair += 256) {
                                    const int lo   = (pair & ~(j - 1)) << 1;
                                    const int idx  = lo | (pair & (j - 1));
                                    const int ixj  = idx | j;
                                    const bool asc = ((idx & k) == 0);
                                    const uint32_t a = sh.phase1.sh_hist_packed[idx];
                                    const uint32_t b = sh.phase1.sh_hist_packed[ixj];
                                    if ((a > b) == asc) {
                                        sh.phase1.sh_hist_packed[idx] = b;
                                        sh.phase1.sh_hist_packed[ixj] = a;
                                    }
                                }
                                if (j >= 64) {
                                    __syncthreads();
                                } else {
                                    __syncwarp();
                                }
                            }
                            if (k >= 64 && k < pad) {
                                __syncthreads();
                            }
                        }
                        __syncthreads();
                    }
                }
            }

            const int n_h_chunk = use_sparse ? sh_cnt[0] : dense_hist_blks;
            if (n_h_chunk <= 0) continue;
            did_phase1 = true;

            // Load Q -> H256 -> s8 into sh.phase1.u.p1.sh_Q_i8[BM_ACTIVE][64] (once for single-pass, or after comp union)
            if (mc == 0 || chunked_sparse) {
                const int c4_q   = lane >> 1;
                const int half_q = lane & 1;
                #pragma unroll 1
                for (int r = warp; r < BM_ACTIVE; r += 8) {
                    const int ql    = r / HQ_TILE;
                    const int hl    = r - ql * HQ_TILE;
                    const int t_idx = t0 + ql;
                    float qv[8];
                    if (t_idx < T && hl < hq_cnt) {
                        const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(
                            Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + hl)) * D + lane * 8));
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
                    const int c4_sw = c4_q ^ (r & 7);
                    *reinterpret_cast<uint2*>(&sh.phase1.u.p1.sh_Q_i8[r][c4_sw * 4 + half_q * 2]) = make_uint2(w0, w1);

                    int32_t qsum = (i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7);
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                    if (lane == 0) {
                        sh.phase1.u.p1.sh_qsc[r]   = qsc * scale_log2e;
                        sh.phase1.u.p1.sh_qbias[r] = qsum << 3;
                    }
                }
                __syncthreads();
            }

            auto issue_k_and_meta = [&](int slot, int tile_idx) {
                const int ld_b    = tid >> 4;  // 0..15 (16 blocks = 64 KV tokens!)
                const int ld_l16  = tid & 15;  // 0..15
                const int lane_b0 = lane & 16;
                const int b_idx   = tile_idx * 16 + ld_b;
                int blk_id        = -1;
                uint32_t blk_flat = 0u;
                uint8_t bqm       = 0u;
                if (ld_l16 == 0) {
                    if (b_idx < n_h_chunk) {
                        if (use_sparse) {
                            const uint32_t pk = sh.phase1.sh_hist_packed[b_idx];
                            blk_id = static_cast<int>(pk >> 4);
                            bqm    = static_cast<uint8_t>(pk & 0xFu);
                        } else {
                            blk_id = b_idx;
                            bqm    = 0xFu;
                        }
                    }
                    if (blk_id >= 0) {
                        const int phys_blk = (blk_phys_slots != nullptr && !use_sparse)
                            ? __ldg(blk_phys_slots + static_cast<size_t>(blk_id))
                            : blk_id;
                        const int phys = (blk_phys_slots != nullptr && !use_sparse)
                            ? (phys_blk >> 7)
                            : __ldg(page_table + (blk_id >> 7));
                        blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
                    }
                    sh.phase1.u.p1.sh_blk_flat[slot][ld_b] = (blk_id >= 0) ? blk_flat : 0xFFFFFFFFu;
                    sh.phase1.u.p1.sh_bqmask[slot][ld_b]   = bqm;
                }
                blk_id   = __shfl_sync(0xffffffffu, blk_id,   lane_b0);
                blk_flat = __shfl_sync(0xffffffffu, blk_flat, lane_b0);
                const bool valid_blk = (blk_id >= 0);
                const int  src_b     = valid_blk ? 16 : 0;

                if (ld_l16 < 4) {
                    const int kp = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
                    sh.phase1.u.p1.sh_kpos[slot][ld_b * 4 + ld_l16] = (kp < max_causal_len) ? kp : -1;
                }
                const float* sc_base = KV_pages_sc + static_cast<size_t>(blk_flat) * 8;
                if (ld_l16 == 0) {
                    const uint32_t s_ksc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.phase1.u.p1.sh_ksc[slot][ld_b * 4]));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                                 :: "r"(s_ksc), "l"(sc_base), "r"(src_b));
                } else if (ld_l16 == 1) {
                    const uint32_t s_vsc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.phase1.u.p1.sh_vsc[slot][ld_b * 4]));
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
                    const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.phase1.u.p1.sh_K4_S[r][c4_sw * 4]));
                    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                                 :: "r"(sk), "l"(src_blk + tok * 32 + c4 * 4), "r"(src_b));
                }
                asm volatile("cp.async.commit_group;\n");
            };

            auto issue_v_from_meta = [&](int slot) {
                const int ld_b   = tid >> 4;
                const int ld_l16 = tid & 15;
                const uint32_t bf    = sh.phase1.u.p1.sh_blk_flat[slot][ld_b];
                const bool valid_blk = (bf != 0xFFFFFFFFu);
                const uint32_t* src_blk = KV_pages_k4v4 + static_cast<size_t>(valid_blk ? bf : 0u) * 256 + 128;
                const int src_b  = valid_blk ? 16 : 0;
                const int tok_lo = ld_l16 >> 3;
                const int c4     = ld_l16 & 7;
                const int c4_vsw = c4 ^ (ld_b & 7);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int tok = p * 2 + tok_lo;
                    const int r   = ld_b * 4 + tok;
                    const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.phase1.u.p1.sh_V4[r][c4_vsw * 4]));
                    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                                 :: "r"(sv), "l"(src_blk + tok * 32 + c4 * 4), "r"(src_b));
                }
                asm volatile("cp.async.commit_group;\n");
            };

            const int n_h_tiles = (n_h_chunk + 15) >> 4;
            issue_k_and_meta(0, 0);

            for (int ti = 0; ti < n_h_tiles; ++ti) {
                const int cur = ti & 1;
                const int nxt = cur ^ 1;
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                issue_v_from_meta(cur);

                // Q @ K^T: 8 warps x 8 K-tokens = 64 K-tokens, amortized across ALL M_TILES (48 rows!)
                {
                    const int g_w       = lane >> 2;
                    const int tl_w      = lane & 3;
                    const int word_off  = tl_w >> 1;
                    const int sh4       = (tl_w & 1) << 2;
                    const int k_row     = warp * 8 + g_w;
                    const int a_row_off = lane & 15;
                    const int a_c4_off  = lane >> 4;
                    const int b_row_off = lane & 7;
                    int s_acc[M_TILES][4];
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        s_acc[mt][0] = 0; s_acc[mt][1] = 0;
                        s_acc[mt][2] = 0; s_acc[mt][3] = 0;
                    }
                    #pragma unroll 1
                    for (int ks = 0; ks < 8; ++ks) {
                        const int c4_sw = ks ^ g_w;
                        const uint32_t kw0 = sh.phase1.u.p1.sh_K4_S[k_row][c4_sw * 4 + word_off];
                        const uint32_t kw1 = sh.phase1.u.p1.sh_K4_S[k_row][c4_sw * 4 + 2 + word_off];
                        const uint32_t b0  = (kw0 >> sh4) & 0x0F0F0F0Fu;
                        const uint32_t b1  = (kw1 >> sh4) & 0x0F0F0F0Fu;
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            uint32_t a[4];
                            qsa_k4v4_detail::ldmatrix_x4(
                                a, &sh.phase1.u.p1.sh_Q_i8[mt * 16 + a_row_off][((ks * 2 + a_c4_off) ^ b_row_off) * 4]);
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                : "+r"(s_acc[mt][0]), "+r"(s_acc[mt][1]), "+r"(s_acc[mt][2]), "+r"(s_acc[mt][3])
                                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
                        }
                    }
                    __syncthreads(); // All 8 warps done reading sh_K4 -> safe to overwrite with 12 KB sh_S!

                    int2* sh_S = reinterpret_cast<int2*>(&sh.phase1.u.p1.sh_K4_S[0][0]);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int r0 = mt * 16 + g_w;
                        const int r1 = r0 + 8;
                        sh_S[r0 * 32 + ((warp * 4 + tl_w) ^ ((r0 & 3) << 2))] = make_int2(s_acc[mt][0], s_acc[mt][1]);
                        sh_S[r1 * 32 + ((warp * 4 + tl_w) ^ ((r1 & 3) << 2))] = make_int2(s_acc[mt][2], s_acc[mt][3]);
                    }
                }
                __syncthreads();

                // Online Softmax: 8 warps x 32 lanes (2 keys/lane = 64 keys/warp!) across BM_ACTIVE rows!
                {
                    const int    kv_half_s = lane >> 4;
                    const int    pw_col_s  = (lane >> 1) & 3;
                    const int2   kp2       = *reinterpret_cast<const int2*>(&sh.phase1.u.p1.sh_kpos[cur][lane * 2]);
                    const float2 ksc2      = *reinterpret_cast<const float2*>(&sh.phase1.u.p1.sh_ksc[cur][lane * 2]);
                    const float2 vsc2      = *reinterpret_cast<const float2*>(&sh.phase1.u.p1.sh_vsc[cur][lane * 2]);
                    const uint8_t bqm      = sh.phase1.u.p1.sh_bqmask[cur][lane >> 1];
                    const int2*  sh_S      = reinterpret_cast<const int2*>(&sh.phase1.u.p1.sh_K4_S[0][0]);

                    #pragma unroll 1
                    for (int r = warp; r < BM_ACTIVE; r += 8) {
                        const int     ql    = r / HQ_TILE;
                        const int     qpos  = sh_qpos[ql];
                        const bool    q_ok  = ((bqm >> ql) & 1u) != 0u;
                        const float   qsc2  = sh.phase1.u.p1.sh_qsc[r];
                        const int32_t qbias = sh.phase1.u.p1.sh_qbias[r];
                        const int2    dd    = sh_S[r * 32 + (lane ^ ((r & 3) << 2))];
                        const bool    ok0   = q_ok && (kp2.x >= 0) && (kp2.x <= qpos);
                        const bool    ok1   = q_ok && (kp2.y >= 0) && (kp2.y <= qpos);
                        const float   v0    = ok0 ? (static_cast<float>(dd.x - qbias) * (qsc2 * ksc2.x)) : -1e30f;
                        const float   v1    = ok1 ? (static_cast<float>(dd.y - qbias) * (qsc2 * ksc2.y)) : -1e30f;

                        float tmax = fmaxf(v0, v1);
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
                        const float old_m = sh_m[r];
                        const float new_m = fmaxf(old_m, tmax);

                        const float p0  = ok0 ? qsa_k4v4_detail::ex2_approx(v0 - new_m) : 0.0f;
                        const float p1  = ok1 ? qsa_k4v4_detail::ex2_approx(v1 - new_m) : 0.0f;
                        float psum = p0 + p1;
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);

                        const float pw0 = ok0 ? (p0 * vsc2.x) : 0.0f;
                        const float pw1 = ok1 ? (p1 * vsc2.y) : 0.0f;
                        float pwmax = fmaxf(pw0, pw1);
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) pwmax = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o));

                        const float pwmax_c = fmaxf(pwmax, 1e-20f * 255.0f);
                        const float pw_sc   = pwmax_c * (1.0f / 255.0f);
                        const float inv_pw  = 255.0f * qsa_k4v4_detail::rcp_approx(pwmax_c);
                        const uint32_t b0   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw0 * inv_pw))));
                        const uint32_t b1   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw1 * inv_pw))));

                        int32_t bsum = static_cast<int32_t>(b0 + b1);
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, o);

                        const uint32_t pair16 = b0 | (b1 << 8);
                        const uint32_t next16 = __shfl_down_sync(0xffffffffu, pair16, 1);
                        const uint32_t packed = pair16 | (next16 << 16);
                        const uint32_t hi_pk  = __shfl_down_sync(0xffffffffu, packed, 8);
                        if ((lane & 9) == 0) {
                            sh.phase1.u.p1.sh_PW2[kv_half_s][r][pw_col_s] = make_uint2(packed, hi_pk);
                        }
                        if (lane == 0) {
                            const float alpha = (old_m > -1e20f) ? qsa_k4v4_detail::ex2_approx(old_m - new_m) : 0.0f;
                            sh_m[r]                        = new_m;
                            sh_l[r]                        = sh_l[r] * alpha + psum;
                            sh.phase1.u.p1.sh_alpha[r]     = alpha;
                            sh.phase1.u.p1.sh_pwsc[r]      = pw_sc;
                            sh.phase1.u.p1.sh_pwbias[r]    = static_cast<float>(bsum << 3) * pw_sc;
                        }
                    }
                }

                // Wait for V4[cur], then prefetch K4[nxt] overlapped with INT8 P@V!
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                if (ti + 1 < n_h_tiles) issue_k_and_meta(nxt, ti + 1);

                // INT8 P @ V: 64-key single-scale 5-op __byte_perm V4 unpack (0 B spills, zero bq/FSUB on kv_h=1!)
                {
                    const int g_p         = lane >> 2;
                    const int tl_p        = lane & 3;
                    const uint32_t byte_i = static_cast<uint32_t>(((g_p & 1) << 1) | (g_p >> 2));
                    const uint32_t sel01  = byte_i | ((byte_i + 4u) << 4);
                    const uint32_t nib_hi = static_cast<uint32_t>((g_p & 2) << 1);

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
                                const uint2 a0 = *reinterpret_cast<const uint2*>(&sh.phase1.u.p1.sh_V4[k0 + 0][col0]);
                                const uint2 a1 = *reinterpret_cast<const uint2*>(&sh.phase1.u.p1.sh_V4[k0 + 1][col0]);
                                const uint32_t p01x = __byte_perm(a0.x, a1.x, sel01);
                                const uint32_t p01y = __byte_perm(a0.y, a1.y, sel01);
                                const uint2 a2 = *reinterpret_cast<const uint2*>(&sh.phase1.u.p1.sh_V4[k0 + 2][col0]);
                                const uint2 a3 = *reinterpret_cast<const uint2*>(&sh.phase1.u.p1.sh_V4[k0 + 3][col0]);
                                const uint32_t p23x = __byte_perm(a2.x, a3.x, sel01);
                                const uint32_t p23y = __byte_perm(a2.y, a3.y, sel01);
                                va0 = (__byte_perm(p01x, p23x, 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                                va1 = (__byte_perm(p01y, p23y, 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                            }
                            {
                                const uint2 b0 = *reinterpret_cast<const uint2*>(&sh.phase1.u.p1.sh_V4[k1 + 0][col1]);
                                const uint2 b1 = *reinterpret_cast<const uint2*>(&sh.phase1.u.p1.sh_V4[k1 + 1][col1]);
                                const uint32_t p01x = __byte_perm(b0.x, b1.x, sel01);
                                const uint32_t p01y = __byte_perm(b0.y, b1.y, sel01);
                                const uint2 b2 = *reinterpret_cast<const uint2*>(&sh.phase1.u.p1.sh_V4[k1 + 2][col1]);
                                const uint2 b3 = *reinterpret_cast<const uint2*>(&sh.phase1.u.p1.sh_V4[k1 + 3][col1]);
                                const uint32_t p23x = __byte_perm(b2.x, b3.x, sel01);
                                const uint32_t p23y = __byte_perm(b2.y, b3.y, sel01);
                                va2 = (__byte_perm(p01x, p23x, 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                                va3 = (__byte_perm(p01y, p23y, 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                            }
                            #pragma unroll
                            for (int rg = 0; rg < N_RGRP; ++rg) {
                                const int r_base = rg * 8;
                                const uint2 pb   = sh.phase1.u.p1.sh_PW2[kv_h][r_base + g_p][tl_p];
                                int dv[4] = {0, 0, 0, 0};
                                asm volatile(
                                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                    : "+r"(dv[0]), "+r"(dv[1]), "+r"(dv[2]), "+r"(dv[3])
                                    : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb.x), "r"(pb.y));
                                const float2 sq = *reinterpret_cast<const float2*>(&sh.phase1.u.p1.sh_pwsc[r_base + tl_p * 2]);
                                float (&dst)[4] = o_buf[rg >> 1][(rg & 1) * 2 + dt];
                                if (kv_h == 0) {
                                    const float2 aq = *reinterpret_cast<const float2*>(&sh.phase1.u.p1.sh_alpha[r_base + tl_p * 2]);
                                    const float2 bq = *reinterpret_cast<const float2*>(&sh.phase1.u.p1.sh_pwbias[r_base + tl_p * 2]);
                                    dst[0] = fmaf(dst[0], aq.x, fmaf(static_cast<float>(dv[0]), sq.x, -bq.x));
                                    dst[1] = fmaf(dst[1], aq.y, fmaf(static_cast<float>(dv[1]), sq.y, -bq.y));
                                    dst[2] = fmaf(dst[2], aq.x, fmaf(static_cast<float>(dv[2]), sq.x, -bq.x));
                                    dst[3] = fmaf(dst[3], aq.y, fmaf(static_cast<float>(dv[3]), sq.y, -bq.y));
                                } else {
                                    dst[0] = fmaf(static_cast<float>(dv[0]), sq.x, dst[0]);
                                    dst[1] = fmaf(static_cast<float>(dv[1]), sq.y, dst[1]);
                                    dst[2] = fmaf(static_cast<float>(dv[2]), sq.x, dst[2]);
                                    dst[3] = fmaf(static_cast<float>(dv[3]), sq.y, dst[3]);
                                }
                            }
                            __syncwarp();
                        }
                    }
                }
            }
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    const int n_tail_total = sh_cnt[1];

    // ------------------------------------------------------------------------
    // Transition Phase 1 -> Original Space (1 M=16 tile at a time in 16 KB sh_out!)
    //   - If n_tail_total == 0: go straight to final epilogue and return!
    //   - If n_tail_total > 0: transform o_buf in-place to original-space mma.m16n8k16 layout!
    // ------------------------------------------------------------------------
    if (did_phase1) {
        const int d_warp = warp * 32;
        const int g_e    = lane >> 2;
        const int tl_e   = lane & 3;

        if (n_tail_total <= 0 || tp_cnt <= 0) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                #pragma unroll
                for (int r_sub = 0; r_sub < 2; ++r_sub) {
                    #pragma unroll
                    for (int dt = 0; dt < 2; ++dt) {
                        const int d_base = d_warp + dt * 16;
                        const float (&src)[4] = o_buf[mt][r_sub * 2 + dt];
                        sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 0][d_base + g_e]     = src[0];
                        sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 1][d_base + g_e]     = src[1];
                        sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 0][d_base + g_e + 8] = src[2];
                        sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 1][d_base + g_e + 8] = src[3];
                    }
                }
                __syncthreads();
                #pragma unroll 1
                for (int rl = warp; rl < 16; rl += 8) {
                    const int row   = mt * 16 + rl;
                    const int ql    = row / HQ_TILE;
                    const int hl    = row - ql * HQ_TILE;
                    const int t_idx = t0 + ql;
                    if (t_idx < T && hl < hq_cnt) {
                        const float lv    = sh_l[row];
                        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                        float o8[8];
                        const float* rp = &sh.ep.sh_out[rl][lane * 8];
                        const float4 f0 = *reinterpret_cast<const float4*>(rp);
                        const float4 f1 = *reinterpret_cast<const float4*>(rp + 4);
                        o8[0] = f0.x; o8[1] = f0.y; o8[2] = f0.z; o8[3] = f0.w;
                        o8[4] = f1.x; o8[5] = f1.y; o8[6] = f1.z; o8[7] = f1.w;
                        qsa_k4v4_detail::k4v4_epilogue_warp_8<D, FUSE_H64_ROT>(
                            o8, inv_l, gate, gate_row_stride, Y, t_idx, hq_base + hl, Hq, lane);
                    }
                }
                __syncthreads();
            }
            return;
        }

        // Transform o_buf[mt] from Phase 1 H256 layout -> Phase 2 original-space mma.m16n8k16 layout!
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            #pragma unroll
            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                #pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
                    const int d_base = d_warp + dt * 16;
                    const float (&src)[4] = o_buf[mt][r_sub * 2 + dt];
                    sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 0][d_base + g_e]     = src[0];
                    sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 1][d_base + g_e]     = src[1];
                    sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 0][d_base + g_e + 8] = src[2];
                    sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 1][d_base + g_e + 8] = src[3];
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (int rl = warp; rl < 16; rl += 8) {
                float o8[8];
                float* rp = &sh.ep.sh_out[rl][lane * 8];
                const float4 f0 = *reinterpret_cast<const float4*>(rp);
                const float4 f1 = *reinterpret_cast<const float4*>(rp + 4);
                o8[0] = f0.x; o8[1] = f0.y; o8[2] = f0.z; o8[3] = f0.w;
                o8[4] = f1.x; o8[5] = f1.y; o8[6] = f1.z; o8[7] = f1.w;
                qsa_k4v4_detail::wht256_warp_8(o8, lane, 1.0f);
                *reinterpret_cast<float4*>(rp)     = make_float4(o8[0], o8[1], o8[2], o8[3]);
                *reinterpret_cast<float4*>(rp + 4) = make_float4(o8[4], o8[5], o8[6], o8[7]);
            }
            __syncthreads();

            // Reload o_buf[mt][dh*2 + dt_sub] for 8-warp Phase 2 P@V (each warp owns 16 cols in dh=0 & 16 in dh=1!)
            #pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
                #pragma unroll
                for (int dt_s = 0; dt_s < 2; ++dt_s) {
                    const int d_col = dh * 128 + (warp * 2 + dt_s) * 8 + tl_e * 2;
                    const float2 lo = *reinterpret_cast<const float2*>(&sh.ep.sh_out[g_e][d_col]);
                    const float2 hi = *reinterpret_cast<const float2*>(&sh.ep.sh_out[g_e + 8][d_col]);
                    o_buf[mt][dh * 2 + dt_s][0] = lo.x;
                    o_buf[mt][dh * 2 + dt_s][1] = lo.y;
                    o_buf[mt][dh * 2 + dt_s][2] = hi.x;
                    o_buf[mt][dh * 2 + dt_s][3] = hi.y;
                }
            }
            __syncthreads();
        }
    }

    // ------------------------------------------------------------------------
    // PHASE 2: Uncompressed TailT Pages (BKV=32, 256T, 100%-overlapped cp.async + 8-warp Split-K TC)
    // ------------------------------------------------------------------------
    if (n_tail_total > 0 && tp_cnt > 0) {
        // Load original-space Q (converted to TailT) into sh.p2.sh_Q_tail[BM_ACTIVE][32]
        #pragma unroll 1
        for (int r = warp; r < BM_ACTIVE; r += 8) {
            const int ql    = r / HQ_TILE;
            const int hl    = r - ql * HQ_TILE;
            const int t_idx = t0 + ql;
            uint4 q_u4 = make_uint4(0u, 0u, 0u, 0u);
            if (t_idx < T && hl < hq_cnt) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + hl)) * D + lane * 8));
                q_u4 = detail::convert_bf16x8_to_tail<TailT>(raw);
            }
            sh.p2.sh_Q_tail[r][lane ^ (r & 7)] = q_u4;
        }
        __syncthreads();

        const int g_t      = lane >> 2;
        const int tl_t     = lane & 3;
        const int a_row_p2 = lane & 15;
        const int a_c8_p2  = lane >> 4;
        const int w_n      = warp & 3;   // 0..3 (4 N-tiles = 32 KV tokens!)
        const int w_k      = warp >> 2;  // 0..1 (splits 8 k-steps per D-half -> 4 k-steps/warp!)
        const int b_row_p2 = w_n * 8 + (lane & 7);
        const int b_c8_p2  = (lane >> 3) & 1;

        auto prepare_tail_meta = [&](int m_slot, int tile_idx) {
            if (tid < 32) {
                const int b_local    = tid >> 2;
                const int tok_in_blk = tid & 3;
                const int b_idx      = tile_idx * 8 + b_local;
                int blk_id           = -1;
                uint8_t qm           = 0u;
                if (b_idx < n_tail_total) {
                    blk_id = use_sparse ? sh_tail_blks[b_idx] : (dense_hist_blks + b_idx);
                    qm     = use_sparse ? sh_tail_qmask[b_idx] : 0xFu;
                }
                const bool valid_blk = (blk_id >= 0);
                if (tok_in_blk == 0) {
                    if (valid_blk) {
                        const int lp        = blk_id >> 7;
                        const int ring_slot = detail::ring_slot_of(lp, tp_cnt);
                        const int slot_tok0 = (blk_id & 127) << 2;
                        sh.p2.sh_tok_base[m_slot][b_local] = static_cast<uint32_t>(
                            ((ring_slot * Hkv + hkv) * kPageTokens) + slot_tok0);
                    } else {
                        sh.p2.sh_tok_base[m_slot][b_local] = 0xFFFFFFFFu;
                    }
                    sh.p2.sh_tqmask2[m_slot][b_local] = qm;
                }
                const int kp = valid_blk ? ((blk_id << 2) + tok_in_blk) : -1;
                sh.p2.sh_kpos2[m_slot][tid] = (kp < max_causal_len) ? kp : -1;
            }
        };

        auto issue_tail_kv_half = [&](int stage, bool is_v, int dh, int m_slot) {
            const TailT* base_ptr = is_v ? tail.V_tail : tail.K_tail;
            const int c_ld  = tid & 15;
            const int r_sub = tid >> 4; // 0..15 (ONLY 2 cp.async/thread!)
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r       = p * 16 + r_sub;
                const uint32_t tb = sh.p2.sh_tok_base[m_slot][r >> 2];
                const bool ok     = (tb != 0xFFFFFFFFu);
                const int src_b   = ok ? 16 : 0;
                const size_t off  = ok ? (static_cast<size_t>(tb + (r & 3)) * D + dh * 128 + c_ld * 8) : 0ULL;
                const uint32_t sm = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.p2.sh_KV_tail[stage][r][c_ld ^ (r & 7)]));
                asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                             :: "r"(sm), "l"(base_ptr + off), "r"(src_b));
            }
            asm volatile("cp.async.commit_group;\n");
        };

        const int n_t_tiles = (n_tail_total + 7) >> 3;
        prepare_tail_meta(0, 0);
        __syncthreads();
        issue_tail_kv_half(0, false, 0, 0); // K_lo[0] -> stage 0

        for (int ti = 0; ti < n_t_tiles; ++ti) {
            const int m_cur = ti & 1;
            const int m_nxt = m_cur ^ 1;

            // Step 1: Prefetch K_hi[ti] -> stage 1 while waiting for K_lo[ti] in stage 0
            issue_tail_kv_half(1, false, 1, m_cur);
            asm volatile("cp.async.wait_group 1;\n");
            __syncthreads();

            float s_acc[M_TILES][4];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                s_acc[mt][0] = 0.0f; s_acc[mt][1] = 0.0f;
                s_acc[mt][2] = 0.0f; s_acc[mt][3] = 0.0f;
            }
            const int ks0 = w_k * 8;
            #pragma unroll
            for (int ks = ks0; ks < ks0 + 8; ks += 2) {
                uint32_t b[2];
                qsa_k4v4_detail::ldmatrix_x2(b, &sh.p2.sh_KV_tail[0][b_row_p2][(ks + b_c8_p2) ^ (b_row_p2 & 7)]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int ar = mt * 16 + a_row_p2;
                    uint32_t a[4];
                    qsa_k4v4_detail::ldmatrix_x4(a, &sh.p2.sh_Q_tail[ar][(ks + a_c8_p2) ^ (ar & 7)]);
                    qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(s_acc[mt], a, b);
                }
            }
            __syncthreads();

            // Step 2: Prefetch V_lo[ti] -> stage 0 while waiting for K_hi[ti] in stage 1
            issue_tail_kv_half(0, true, 0, m_cur);
            asm volatile("cp.async.wait_group 1;\n");
            __syncthreads();

            #pragma unroll
            for (int ks = ks0; ks < ks0 + 8; ks += 2) {
                uint32_t b[2];
                qsa_k4v4_detail::ldmatrix_x2(b, &sh.p2.sh_KV_tail[1][b_row_p2][(ks + b_c8_p2) ^ (b_row_p2 & 7)]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int ar = mt * 16 + a_row_p2;
                    uint32_t a[4];
                    qsa_k4v4_detail::ldmatrix_x4(a, &sh.p2.sh_Q_tail[ar][(16 + ks + a_c8_p2) ^ (ar & 7)]);
                    qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(s_acc[mt], a, b);
                }
            }
            __syncthreads();

            // Step 3: Stage 1 is idle while V_lo streams into stage 0 -> alias 6 KB sh_S2 into stage 1!
            float2* sh_S2 = reinterpret_cast<float2*>(&sh.p2.sh_KV_tail[1][0][0]);
            if (w_k == 0) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int r0 = mt * 16 + g_t;
                    const int r1 = r0 + 8;
                    sh_S2[r0 * 16 + ((w_n * 4 + tl_t) ^ ((r0 & 3) << 2))] = make_float2(s_acc[mt][0], s_acc[mt][1]);
                    sh_S2[r1 * 16 + ((w_n * 4 + tl_t) ^ ((r1 & 3) << 2))] = make_float2(s_acc[mt][2], s_acc[mt][3]);
                }
            }
            __syncthreads();
            if (w_k == 1) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int r0  = mt * 16 + g_t;
                    const int r1  = r0 + 8;
                    const int c0  = (w_n * 4 + tl_t) ^ ((r0 & 3) << 2);
                    const int c1  = (w_n * 4 + tl_t) ^ ((r1 & 3) << 2);
                    const float2 p0 = sh_S2[r0 * 16 + c0];
                    const float2 p1 = sh_S2[r1 * 16 + c1];
                    sh_S2[r0 * 16 + c0] = make_float2(p0.x + s_acc[mt][0], p0.y + s_acc[mt][1]);
                    sh_S2[r1 * 16 + c1] = make_float2(p1.x + s_acc[mt][2], p1.y + s_acc[mt][3]);
                }
            }
            __syncthreads();

            // Online Softmax: 16 half-warps x 16 lanes (2 keys/lane = 32 keys/half-warp!)
            {
                const int    sm_hw  = tid >> 4;  // 0..15
                const int    sm_l16 = tid & 15;  // 0..15
                const int2   kp2    = *reinterpret_cast<const int2*>(&sh.p2.sh_kpos2[m_cur][sm_l16 * 2]);
                const uint8_t tqm   = sh.p2.sh_tqmask2[m_cur][sm_l16 >> 1];
                const int    c8_p   = sm_l16 >> 2;
                const int    u32_p  = sm_l16 & 3;

                #pragma unroll 1
                for (int r = sm_hw; r < BM_ACTIVE; r += 16) {
                    const int    ql   = r / HQ_TILE;
                    const int    qpos = sh_qpos[ql];
                    const bool   q_ok = ((tqm >> ql) & 1u) != 0u;
                    const float2 s2   = sh_S2[r * 16 + (sm_l16 ^ ((r & 3) << 2))];
                    const bool   ok0  = q_ok && (kp2.x >= 0) && (kp2.x <= qpos);
                    const bool   ok1  = q_ok && (kp2.y >= 0) && (kp2.y <= qpos);
                    const float  v0   = ok0 ? (s2.x * scale_log2e) : -1e30f;
                    const float  v1   = ok1 ? (s2.y * scale_log2e) : -1e30f;

                    float tmax = fmaxf(v0, v1);
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
                    const float old_m = sh_m[r];
                    const float new_m = fmaxf(old_m, tmax);

                    const float p0 = ok0 ? qsa_k4v4_detail::ex2_approx(v0 - new_m) : 0.0f;
                    const float p1 = ok1 ? qsa_k4v4_detail::ex2_approx(v1 - new_m) : 0.0f;
                    float psum = p0 + p1;
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);

                    const int c8_sw = c8_p ^ ((r >> 1) & 3);
                    reinterpret_cast<uint32_t*>(&sh.p2.sh_P_tail[r][c8_sw])[u32_p] =
                        qsa_k4v4_detail::pack_16bx2_u32<TailT>(p0, p1);

                    if (sm_l16 == 0) {
                        const float alpha = (old_m > -1e20f) ? qsa_k4v4_detail::ex2_approx(old_m - new_m) : 0.0f;
                        sh_m[r]            = new_m;
                        sh_l[r]            = sh_l[r] * alpha + psum;
                        sh.p2.sh_alpha2[r] = alpha;
                    }
                }
            }
            if (ti + 1 < n_t_tiles) {
                prepare_tail_meta(m_nxt, ti + 1);
            }
            __syncthreads();

            // Step 4: Prefetch V_hi[ti] -> stage 1 while rescaling o_buf and waiting for V_lo[ti] in stage 0
            issue_tail_kv_half(1, true, 1, m_cur);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const float alo = sh.p2.sh_alpha2[mt * 16 + g_t];
                const float ahi = sh.p2.sh_alpha2[mt * 16 + g_t + 8];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    o_buf[mt][dt][0] *= alo; o_buf[mt][dt][1] *= alo;
                    o_buf[mt][dt][2] *= ahi; o_buf[mt][dt][3] *= ahi;
                }
            }
            asm volatile("cp.async.wait_group 1;\n");
            __syncthreads();

            #pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int v_row = kc * 16 + a_row_p2;
                uint32_t b_v0[2], b_v1[2];
                qsa_k4v4_detail::ldmatrix_x2_trans(b_v0, &sh.p2.sh_KV_tail[0][v_row][(warp * 2 + 0) ^ (v_row & 7)]);
                qsa_k4v4_detail::ldmatrix_x2_trans(b_v1, &sh.p2.sh_KV_tail[0][v_row][(warp * 2 + 1) ^ (v_row & 7)]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int pr    = mt * 16 + a_row_p2;
                    const int c8_sw = (kc * 2 + a_c8_p2) ^ ((pr >> 1) & 3);
                    uint32_t a_p[4];
                    qsa_k4v4_detail::ldmatrix_x4(a_p, &sh.p2.sh_P_tail[pr][c8_sw]);
                    qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(o_buf[mt][0], a_p, b_v0);
                    qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(o_buf[mt][1], a_p, b_v1);
                }
            }
            __syncthreads();

            // Step 5: Prefetch K_lo[ti+1] -> stage 0 while waiting for V_hi[ti] in stage 1
            if (ti + 1 < n_t_tiles) {
                issue_tail_kv_half(0, false, 0, m_nxt);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();

            #pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int v_row = kc * 16 + a_row_p2;
                uint32_t b_v0[2], b_v1[2];
                qsa_k4v4_detail::ldmatrix_x2_trans(b_v0, &sh.p2.sh_KV_tail[1][v_row][(warp * 2 + 0) ^ (v_row & 7)]);
                qsa_k4v4_detail::ldmatrix_x2_trans(b_v1, &sh.p2.sh_KV_tail[1][v_row][(warp * 2 + 1) ^ (v_row & 7)]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int pr    = mt * 16 + a_row_p2;
                    const int c8_sw = (kc * 2 + a_c8_p2) ^ ((pr >> 1) & 3);
                    uint32_t a_p[4];
                    qsa_k4v4_detail::ldmatrix_x4(a_p, &sh.p2.sh_P_tail[pr][c8_sw]);
                    qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(o_buf[mt][2], a_p, b_v0);
                    qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(o_buf[mt][3], a_p, b_v1);
                }
            }
            __syncthreads();
        }
    }

    // ------------------------------------------------------------------------
    // Final Epilogue (o_buf is in original-space Phase 2 layout, 1 M=16 tile at a time!)
    // ------------------------------------------------------------------------
    const int g_e  = lane >> 2;
    const int tl_e = lane & 3;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            #pragma unroll
            for (int dt_s = 0; dt_s < 2; ++dt_s) {
                const int d_col = dh * 128 + (warp * 2 + dt_s) * 8 + tl_e * 2;
                *reinterpret_cast<float2*>(&sh.ep.sh_out[g_e][d_col]) =
                    make_float2(o_buf[mt][dh * 2 + dt_s][0], o_buf[mt][dh * 2 + dt_s][1]);
                *reinterpret_cast<float2*>(&sh.ep.sh_out[g_e + 8][d_col]) =
                    make_float2(o_buf[mt][dh * 2 + dt_s][2], o_buf[mt][dh * 2 + dt_s][3]);
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int rl = warp; rl < 16; rl += 8) {
            const int row   = mt * 16 + rl;
            const int ql    = row / HQ_TILE;
            const int hl    = row - ql * HQ_TILE;
            const int t_idx = t0 + ql;
            if (t_idx < T && hl < hq_cnt) {
                const float lv    = sh_l[row];
                const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                float o8[8];
                if (lv > 0.0f) {
                    const float* rp = &sh.ep.sh_out[rl][lane * 8];
                    const float4 f0 = *reinterpret_cast<const float4*>(rp);
                    const float4 f1 = *reinterpret_cast<const float4*>(rp + 4);
                    o8[0] = f0.x * inv_l; o8[1] = f0.y * inv_l; o8[2] = f0.z * inv_l; o8[3] = f0.w * inv_l;
                    o8[4] = f1.x * inv_l; o8[5] = f1.y * inv_l; o8[6] = f1.z * inv_l; o8[7] = f1.w * inv_l;
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o8[i] = 0.0f;
                }
                detail::tail_orig_epilogue_warp_8<D, FUSE_H64_ROT>(
                    o8, gate, gate_row_stride, Y, t_idx, hq_base + hl, Hq, lane);
            }
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Kernel 4: Wave F2 Supercharged 2-CTA/SM (256T) Multi-Query TC Prefill (`mq_v2`)
//           (`qsa_k4v4_tail_mq_v2_prefill_tc_kernel`)
//   - 256T (8 warps) @ <=128 regs & <=48 KB static SMEM -> 2 CTAs/SM = 16 warps/SM, 0 B spills!
//   - Phase 1 (K4V4, BKV=64):
//     * Coalesced cp.async L2::256B for K4 & V4 (zero L2 sector amplification!)
//     * 16-lane half-warp Softmax (4 keys/lane = 1 LDS.128, 0 shfl_down(1), 2.3x fewer shuffles!)
//     * Fused dt=0+1 LDS.128 V4 unpack -> halves P@V SMEM loads (92 -> 46 LDS/tile!)
//     * Unrolled ks=0..7 Q@K^T + per-M-tile & per-row tile-mask skip!
//   - Sparse Union:
//     * Token-0 Direct Seed -> direct atomicOr into sh_hist_packed[0..n0-1] (0 atomicCAS on 75-92% shared!)
//     * 1-pass deterministic shared-vs-q0-private partition + Delta-Only bucketed sort!
//     * High-divergence overflow -> 2-pass query-half split ({0..G/2-1}, {G/2..G-1}) so inactive M-tiles skip 100%!
//   - Supports G=4/5 (HQ_TILE=12, Flash-Next) & G=4/8 (HQ_TILE=8, Qwen4), 10x Graph diff_bits==0!
// ----------------------------------------------------------------------------
template <
    int D = 256,
    int G = 4,
    int HQ_TILE = 12,
    typename TailT = __half,
    bool FUSE_H64_ROT = false,
    bool LINEAR_UVA = false
>
__global__ void __launch_bounds__(256, 2)
qsa_k4v4_tail_mq_v2_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_k4v4,
    const float* __restrict__ KV_pages_sc,
    RollingTailConstView<TailT> tail,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    int idx_group = 1
) {
    static_assert(D == 256, "qsa_k4v4_tail_mq_v2_prefill_tc_kernel requires D == 256");
    static_assert(G >= 1 && G <= 8, "qsa_k4v4_tail_mq_v2_prefill_tc_kernel requires 1 <= G <= 8");
    static_assert(G * HQ_TILE <= 48, "G * HQ_TILE must be <= 48 (3 M-tiles @ 2 CTAs/SM <= 48 KB!)");
    static_assert(detail::is_fp16<TailT>::value || detail::is_bf16<TailT>::value,
                  "TailT must be __half or __nv_bfloat16");

    constexpr int   BM_ACTIVE   = G * HQ_TILE;
    constexpr int   M_TILES     = (BM_ACTIVE + 15) / 16;             // 2, 3, or 4
    constexpr int   BM_PAD      = M_TILES * 16;                      // 32, 48, or 64
    constexpr int   N_RGRP      = M_TILES * 2;                       // 4, 6, or 8
    constexpr int   kHistCap    = (BM_PAD <= 48) ? 1408 : 1024;      // Fits <= 48 KB @ 2 CTAs/SM!
    constexpr int   kHashSize   = 2048;
    constexpr int   kHashMask   = kHashSize - 1;
    constexpr int   kTailCap    = kMaxTailPages * kBlocksPerPage;    // 512
    constexpr int   kTailStages = (BM_PAD <= 48) ? 2 : 1;
    constexpr bool  kAliasS     = (BM_PAD > 32);                     // BM=32 has free SMEM -> no K4/S alias barrier!
    constexpr int   kSBytes     = BM_PAD * 64 * 4;                   // 8192 / 12288 / 16384 B
    constexpr int   kK4SBytes   = kAliasS ? ((kSBytes > 8192) ? kSBytes : 8192) : 8192;
    constexpr int   kSepSWords  = kAliasS ? 1 : (BM_PAD * 32);       // int2 count when !kAliasS
    constexpr float kLog2e      = 1.44269504088896340736f;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + HQ_TILE - 1) / HQ_TILE;
    const int hkv      = static_cast<int>(blockIdx.y);
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int hq_grp   = (n_hq_grp == 1) ? 0 : (lin_x % n_hq_grp);
    const int t_grp_r  = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int n_t_grps = (T + G - 1) / G;
    const int t_grp    = (sparse_blocks == nullptr) ? ((n_t_grps - 1) - t_grp_r) : t_grp_r;
    const int t0       = t_grp * G;
    if (t0 >= T || hkv >= Hkv || hq_grp * HQ_TILE >= gqa) return;

    const int hq_sub0  = hq_grp * HQ_TILE;
    const int hq_cnt   = min(HQ_TILE, gqa - hq_sub0);
    const int hq_base  = hkv * gqa + hq_sub0;

    union alignas(16) MqV2SmemUnion {
        struct {
            union alignas(16) {
                struct {
                    alignas(16) int32_t  sh_ht_key[kHashSize];       //  8,192 B
                    alignas(16) uint32_t sh_ht_mask4[kHashSize / 4]; //  2,048 B (4x u8 per u32)
                    alignas(16) int16_t  sh_ht_pos[kHashSize];       //  4,096 B (>=0: sh_hist_packed idx, -1: delta!)
                    alignas(16) uint32_t sh_tail_bm[kTailCap / 4];   //    512 B
                } comp; // 14,848 B
                struct {
                    alignas(16) uint32_t sh_Q_i8[BM_PAD][64];        // 12,288 / 16,384 B
                    alignas(16) uint32_t sh_K4_S[kK4SBytes / 128][32]; // 8,192 / 12,288 B
                    alignas(16) int2     sh_S_sep[kSepSWords];       // 8,192 B (BM=32) / 8 B (BM=48)
                    alignas(16) uint32_t sh_V4[64][32];              //  8,192 B
                    alignas(16) uint2    sh_PW2[2][BM_PAD][4];       //  3,072 /  4,096 B
                    alignas(16) float    sh_ksc[2][64];              //    512 B
                    alignas(16) float    sh_vsc[2][64];              //    512 B
                    alignas(16) int32_t  sh_kpos[2][64];             //    512 B
                    alignas(16) uint32_t sh_blk_flat[2][16];         //    128 B
                    alignas(16) uint8_t  sh_bqmask[2][16];           //     32 B
                    alignas(16) float    sh_qsc[BM_PAD];             //    256 B
                    alignas(16) int32_t  sh_qbias[BM_PAD];           //    256 B
                    alignas(16) float    sh_alpha[BM_PAD];           //    256 B
                    alignas(16) float    sh_pwsc[BM_PAD];            //    256 B
                    alignas(16) float    sh_pwbias[BM_PAD];          //    256 B
                } p1; // 38,816 B (BM=48) / 48,032 B (BM=64 -> wait: BM=64 needs kHistCap=0? Checked below!)
            } u;
            alignas(16) uint32_t sh_hist_packed[kHistCap];           //  5,632 B (BM=48) / 4,096 B (BM=64)
        } phase1;
        struct {
            alignas(16) uint4    sh_Q_tail[BM_PAD][32];              // 24,576 B (BM=48) / 32,768 B (BM=64)
            alignas(16) uint4    sh_KV_tail[kTailStages][32][16];    // 16,384 B (BM=48) /  8,192 B (BM=64)
            alignas(16) uint4    sh_P_tail[BM_PAD][4];               //  3,072 B (BM=48) /  4,096 B (BM=64)
            alignas(16) float    sh_alpha2[BM_PAD];                  //    192 B / 256 B
            alignas(16) int32_t  sh_kpos2[2][32];                    //    256 B
            alignas(16) uint32_t sh_tok_base[2][8];                  //     64 B
            alignas(16) uint8_t  sh_tqmask2[2][8];                   //     16 B
        } p2;
        struct {
            alignas(16) float    sh_out[16][256];                    // 16,384 B
        } ep;
    };
    static_assert(sizeof(MqV2SmemUnion) <= 45900, "MqV2SmemUnion must keep total static SMEM <= 48 KB!");
    __shared__ MqV2SmemUnion       sh;
    __shared__ alignas(16) int32_t sh_tail_blks[kTailCap];   // 2,048 B
    __shared__ alignas(16) uint8_t sh_tail_qmask[kTailCap];  //   512 B
    __shared__ alignas(16) float   sh_m[BM_PAD];             // <= 256 B
    __shared__ alignas(16) float   sh_l[BM_PAD];             // <= 256 B
    __shared__ int32_t             sh_qpos[G];               // <=  32 B
    __shared__ int32_t             sh_cnt[8];                //     32 B
    __shared__ int32_t             sh_scan[8];               //     32 B
    __shared__ uint8_t             sh_mt_qmask[M_TILES];     //  <=  4 B
    __shared__ uint8_t             sh_rg_qmask[N_RGRP];      //  <=  8 B

    if (tid < G) {
        sh_qpos[tid] = (t0 + tid < T) ? __ldg(pos_ids + t0 + tid) : -1;
    }
    if (tid < BM_PAD) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    const int tp_cnt  = (tail.K_tail != nullptr && tail.V_tail != nullptr && tail.tail_page_ids != nullptr)
                        ? tail.tail_pages : 0;
    const int32_t tp0 = (tp_cnt > 0) ? __ldg(tail.tail_page_ids + 0) : -1;
    const int32_t tp1 = (tp_cnt > 1) ? __ldg(tail.tail_page_ids + 1) : -1;
    const int32_t tp2 = (tp_cnt > 2) ? __ldg(tail.tail_page_ids + 2) : -1;
    const int32_t tp3 = (tp_cnt > 3) ? __ldg(tail.tail_page_ids + 3) : -1;

    const bool use_sparse = (sparse_blocks != nullptr) && (n_sparse_blocks > 0);
    if (tid == 0) {
        int max_pos = -1;
        uint32_t fqm = 0u;
        #pragma unroll
        for (int q = 0; q < G; ++q) {
            max_pos = max(max_pos, sh_qpos[q]);
            if (sh_qpos[q] >= 0) fqm |= (1u << q);
        }
        const int mcl = max_pos + 1;
        sh_cnt[2] = mcl;
        sh_cnt[5] = static_cast<int32_t>(fqm);
        if (!use_sparse) {
            const int total_blks = (mcl > 0) ? ((mcl + 3) >> 2) : 0;
            const int p_cur      = (mcl > 0) ? ((mcl - 1) >> 9) : -1;
            int tail_first_page  = p_cur + 1;
            if (tp_cnt > 0 && p_cur >= 0) {
                #pragma unroll
                for (int k = 0; k < kMaxTailPages; ++k) {
                    if (k >= tp_cnt) break;
                    const int lp = p_cur - k;
                    if (lp < 0) break;
                    const int slot = detail::ring_slot_of(lp, tp_cnt);
                    if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                        tail_first_page = lp;
                    } else {
                        break;
                    }
                }
            }
            const int hb = min(total_blks, max(0, tail_first_page) * kBlocksPerPage);
            sh_cnt[0] = hb;
            sh_cnt[1] = total_blks - hb;
            sh_cnt[3] = hb;
            sh_cnt[4] = 0;
        } else {
            sh_cnt[0] = 0;
            sh_cnt[1] = 0;
            sh_cnt[3] = 0;
            sh_cnt[4] = 0;
        }
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t m = 0u;
            #pragma unroll
            for (int rl = 0; rl < 16; ++rl) {
                const int r = mt * 16 + rl;
                if (r < BM_ACTIVE) {
                    const int ql = r / HQ_TILE;
                    if (sh_qpos[ql] >= 0) m |= (1u << ql);
                }
            }
            sh_mt_qmask[mt] = static_cast<uint8_t>(m);
        }
        #pragma unroll
        for (int rg = 0; rg < N_RGRP; ++rg) {
            uint32_t m = 0u;
            #pragma unroll
            for (int rl = 0; rl < 8; ++rl) {
                const int r = rg * 8 + rl;
                if (r < BM_ACTIVE) {
                    const int ql = r / HQ_TILE;
                    if (sh_qpos[ql] >= 0) m |= (1u << ql);
                }
            }
            sh_rg_qmask[rg] = static_cast<uint8_t>(m);
        }
    }
    __syncthreads();

    const int      max_causal_len  = sh_cnt[2];
    const int      dense_hist_blks = sh_cnt[3];
    const uint32_t full_qmask      = static_cast<uint32_t>(sh_cnt[5]);
    const float    scale_log2e     = scale * kLog2e;
    const int      eff_ig          = (idx_group > 1 && (t0 % idx_group) == 0) ? min(G, idx_group) : 1;

    auto compact_tail_bitmap = [&]() {
        if (tid == 0) sh_cnt[1] = 0;
        __syncthreads();
        const int max_t = tp_cnt * kBlocksPerPage;
        #pragma unroll 1
        for (int b0 = 0; b0 < max_t; b0 += 256) {
            const int t_idx = b0 + tid;
            uint8_t qm = 0u;
            int blk_id = -1;
            if (t_idx < max_t) {
                const uint32_t w = sh.phase1.u.comp.sh_tail_bm[t_idx >> 2];
                qm = static_cast<uint8_t>((w >> ((t_idx & 3) * 8)) & 0xFFu);
                if (qm != 0u) {
                    const int slot = t_idx >> 7;
                    const int bip  = t_idx & 127;
                    const int lp   = detail::select_tail_pid(slot, tp0, tp1, tp2, tp3);
                    blk_id = (lp >= 0) ? (lp * kBlocksPerPage + bip) : -1;
                    if (blk_id < 0) qm = 0u;
                }
            }
            const bool ok    = (qm != 0u);
            const uint32_t m = __ballot_sync(0xffffffffu, ok);
            const int l_off  = __popc(m & ((1u << lane) - 1u));
            if (lane == 0) sh_scan[warp] = __popc(m);
            __syncthreads();
            const int base = sh_cnt[1];
            int w_off = 0, tot = base;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) w_off += sh_scan[w];
                tot += sh_scan[w];
            }
            if (ok) {
                const int dst = base + w_off + l_off;
                sh_tail_blks[dst]  = blk_id;
                sh_tail_qmask[dst] = qm;
            }
            __syncthreads();
            if (tid == 0) sh_cnt[1] = tot;
            __syncthreads();
        }
    };

    float o_buf[M_TILES][4][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o_buf[mt][dt][0] = 0.0f; o_buf[mt][dt][1] = 0.0f;
            o_buf[mt][dt][2] = 0.0f; o_buf[mt][dt][3] = 0.0f;
        }
    }

    bool did_phase1     = false;
    bool chunked_sparse = false;
    bool qsplit_mode    = false; // High-divergence overflow -> 2-pass query-half split ({0..G/2-1}, {G/2..G-1})
    int  n_macro        = 1;
    const int macro_step = max(64, (kHistCap - 64) / max(1, (G + eff_ig - 1) / eff_ig));

    if (use_sparse && n_sparse_blocks > (kHistCap >> 1)) {
        chunked_sparse = true;
        n_macro        = (n_sparse_blocks + macro_step - 1) / macro_step;
        if (tp_cnt > 0) {
            if (tid < kTailCap / 4) sh.phase1.u.comp.sh_tail_bm[tid] = 0u;
            __syncthreads();
            const int n_q_rep     = (G + eff_ig - 1) / eff_ig;
            const int tot_entries = n_q_rep * n_sparse_blocks;
            #pragma unroll 1
            for (int idx = tid; idx < tot_entries; idx += 256) {
                const int qr = idx / n_sparse_blocks;
                const int bi = idx - qr * n_sparse_blocks;
                const int q0 = qr * eff_ig;
                if (sh_qpos[q0] < 0) continue;
                const int blk_id = __ldg(sparse_blocks + static_cast<size_t>(t0 + q0) * n_sparse_blocks + bi);
                if (blk_id < 0) continue;
                uint32_t qm = 0u;
                const int q_end = min(G, q0 + eff_ig);
                for (int q = q0; q < q_end; ++q) {
                    if (sh_qpos[q] >= 0 && (blk_id << 2) <= sh_qpos[q]) qm |= (1u << q);
                }
                if (qm == 0u) continue;
                const int lp   = blk_id >> 7;
                const int slot = detail::ring_slot_of(lp, tp_cnt);
                if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                    const int t_idx = slot * kBlocksPerPage + (blk_id & 127);
                    atomicOr(&sh.phase1.u.comp.sh_tail_bm[t_idx >> 2], qm << ((t_idx & 3) * 8));
                }
            }
            __syncthreads();
            compact_tail_bitmap();
        }
    }

    // ------------------------------------------------------------------------
    // PHASE 1: Compressed H256-K4V4 (BKV=64, 16-lane Softmax, Fused LDS.128 V4!)
    // ------------------------------------------------------------------------
    if (use_sparse || dense_hist_blks > 0) {
        #pragma unroll 1
        for (int mc = 0; mc < n_macro; ++mc) {
            if (use_sparse) {
                const int q_beg         = qsplit_mode ? (mc * (G >> 1)) : 0;
                const int q_lim         = qsplit_mode ? ((mc == 0) ? (G >> 1) : G) : G;
                const int sp_beg        = (chunked_sparse && !qsplit_mode) ? (mc * macro_step) : 0;
                const int sp_end        = (chunked_sparse && !qsplit_mode) ? min(n_sparse_blocks, (mc + 1) * macro_step) : n_sparse_blocks;
                const bool collect_tail = !chunked_sparse && !qsplit_mode;
                const int span          = sp_end - sp_beg;
                const int32_t* sr_base  = sparse_blocks + static_cast<size_t>(t0 + q_beg) * n_sparse_blocks;

                // 1) Fast identical-group check (ZERO atomics!)
                bool local_same = (!qsplit_mode) && (span <= kHistCap);
                if (local_same && (eff_ig < G)) {
                    #pragma unroll 1
                    for (int bi = sp_beg + tid; bi < sp_end; bi += 256) {
                        const int32_t b0 = __ldg(sr_base + bi);
                        for (int q = eff_ig; q < G; q += eff_ig) {
                            if (t0 + q < T) {
                                const int32_t bq = __ldg(sparse_blocks + static_cast<size_t>(t0 + q) * n_sparse_blocks + bi);
                                if (bq != b0) { local_same = false; break; }
                            }
                        }
                        if (!local_same) break;
                    }
                }

                if (__syncthreads_and(local_same)) {
                    if (tid == 0) {
                        sh_cnt[0] = 0;
                        if (collect_tail) sh_cnt[1] = 0;
                        sh_cnt[4] = 0;
                    }
                    __syncthreads();
                    #pragma unroll 1
                    for (int b0 = sp_beg; b0 < sp_end; b0 += 256) {
                        const int bi = b0 + tid;
                        int blk_id = -1;
                        bool is_hist = false, is_tail = false;
                        if (bi < sp_end) {
                            blk_id = __ldg(sr_base + bi);
                            if (blk_id >= 0 && (blk_id << 2) < max_causal_len) {
                                if (tp_cnt > 0) {
                                    const int lp   = blk_id >> 7;
                                    const int slot = detail::ring_slot_of(lp, tp_cnt);
                                    is_tail = (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp);
                                }
                                is_hist = !is_tail;
                            }
                        }
                        const uint32_t mh = __ballot_sync(0xffffffffu, is_hist);
                        const uint32_t mt = __ballot_sync(0xffffffffu, collect_tail && is_tail);
                        const uint32_t lm = (1u << lane) - 1u;
                        const int lh = __popc(mh & lm);
                        const int lt = __popc(mt & lm);
                        if (lane == 0) sh_scan[warp] = __popc(mh) | (__popc(mt) << 16);
                        __syncthreads();
                        const int base_h = sh_cnt[0];
                        const int base_t = sh_cnt[1];
                        int wh = 0, wt = 0;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            if (w < warp) {
                                wh += (sh_scan[w] & 0xFFFF);
                                wt += (sh_scan[w] >> 16);
                            }
                        }
                        if (is_hist) {
                            sh.phase1.sh_hist_packed[base_h + wh + lh] =
                                ((static_cast<uint32_t>(blk_id) & 0xFFFFFu) << 8) | (full_qmask & 0xFFu);
                        } else if (collect_tail && is_tail) {
                            const int dst = base_t + wt + lt;
                            if (dst < kTailCap) {
                                sh_tail_blks[dst]  = blk_id;
                                sh_tail_qmask[dst] = static_cast<uint8_t>(full_qmask);
                            }
                        }
                        __syncthreads();
                        if (tid == 0) {
                            int th = base_h, tt = base_t;
                            #pragma unroll
                            for (int w = 0; w < 8; ++w) {
                                th += (sh_scan[w] & 0xFFFF);
                                tt += (sh_scan[w] >> 16);
                            }
                            sh_cnt[0] = th;
                            if (collect_tail) sh_cnt[1] = min(tt, kTailCap);
                        }
                        __syncthreads();
                    }
                } else {
                    // 2) Direct Token-0 Seed -> direct atomicOr into sh_hist_packed[0..n0-1] (0 Pass C!)
                    #pragma unroll
                    for (int i = tid; i < kHashSize; i += 256) {
                        sh.phase1.u.comp.sh_ht_key[i] = -1;
                        sh.phase1.u.comp.sh_ht_pos[i] = -1;
                    }
                    #pragma unroll
                    for (int i = tid; i < kHashSize / 4; i += 256) {
                        sh.phase1.u.comp.sh_ht_mask4[i] = 0u;
                    }
                    if (collect_tail && tp_cnt > 0 && tid < kTailCap / 4) {
                        sh.phase1.u.comp.sh_tail_bm[tid] = 0u;
                    }
                    if (tid == 0) {
                        sh_cnt[0] = 0;
                        sh_cnt[4] = 0;
                        sh_cnt[6] = 0; // n0
                    }
                    __syncthreads();

                    // Pass A: Compact seed token (q = q_beg) straight into sh_hist_packed[0..n0-1] & seed hash!
                    const int qpos_s = sh_qpos[q_beg];
                    if (qpos_s >= 0) {
                        const int q_s_end = min(q_lim, q_beg + eff_ig);
                        #pragma unroll 1
                        for (int b0 = sp_beg; b0 < sp_end; b0 += 256) {
                            const int bi = b0 + tid;
                            int blk_id   = -1;
                            uint32_t qm  = 0u;
                            bool is_hist = false;
                            if (bi < sp_end) {
                                blk_id = __ldg(sr_base + bi);
                                if (blk_id >= 0 && (blk_id << 2) < max_causal_len) {
                                    if (eff_ig == 1) {
                                        if ((blk_id << 2) <= qpos_s) qm = (1u << q_beg);
                                    } else {
                                        for (int q = q_beg; q < q_s_end; ++q) {
                                            if (sh_qpos[q] >= 0 && (blk_id << 2) <= sh_qpos[q]) qm |= (1u << q);
                                        }
                                    }
                                    if (qm != 0u) {
                                        bool is_t = false;
                                        if (tp_cnt > 0) {
                                            const int lp   = blk_id >> 7;
                                            const int slot = detail::ring_slot_of(lp, tp_cnt);
                                            if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                                                is_t = true;
                                                if (collect_tail) {
                                                    const int t_idx = slot * kBlocksPerPage + (blk_id & 127);
                                                    atomicOr(&sh.phase1.u.comp.sh_tail_bm[t_idx >> 2], qm << ((t_idx & 3) * 8));
                                                }
                                            }
                                        }
                                        is_hist = !is_t;
                                    }
                                }
                            }
                            // Insert into hash first to guard against rare duplicate blk_ids inside seed token
                            int my_slot = -1;
                            if (is_hist) {
                                uint32_t h = static_cast<uint32_t>(blk_id);
                                h = (h ^ (h >> 11)) * 0x45d9f3bu;
                                h = (h ^ (h >> 16)) & kHashMask;
                                #pragma unroll 1
                                for (int probe = 0; probe < kHashSize; ++probe) {
                                    const int slot = static_cast<int>((h + probe) & kHashMask);
                                    int32_t prev = sh.phase1.u.comp.sh_ht_key[slot];
                                    if (prev == -1) {
                                        prev = atomicCAS(&sh.phase1.u.comp.sh_ht_key[slot], -1, blk_id);
                                        if (prev == -1) { my_slot = slot; break; }
                                    }
                                    if (prev == blk_id) { is_hist = false; break; } // duplicate inside seed
                                    if (probe == kHashSize - 1) { sh_cnt[4] = 1; is_hist = false; break; }
                                }
                            }
                            const uint32_t mh = __ballot_sync(0xffffffffu, is_hist);
                            const int lh      = __popc(mh & ((1u << lane) - 1u));
                            if (lane == 0) sh_scan[warp] = __popc(mh);
                            __syncthreads();
                            const int base_h = sh_cnt[6];
                            int wh = 0, tot = base_h;
                            #pragma unroll
                            for (int w = 0; w < 8; ++w) {
                                if (w < warp) wh += sh_scan[w];
                                tot += sh_scan[w];
                            }
                            if (is_hist) {
                                const int dst = base_h + wh + lh;
                                if (dst < kHistCap) {
                                    sh.phase1.sh_hist_packed[dst] =
                                        ((static_cast<uint32_t>(blk_id) & 0xFFFFFu) << 8) | qm;
                                    sh.phase1.u.comp.sh_ht_pos[my_slot] = static_cast<int16_t>(dst);
                                } else {
                                    sh_cnt[4] = 1;
                                }
                            }
                            __syncthreads();
                            if (tid == 0) sh_cnt[6] = min(tot, kHistCap);
                            __syncthreads();
                        }
                    }

                    // Pass B: Probe remaining queries in [q_beg + eff_ig .. q_lim)
                    //   -> Hit in seed (75-92%): direct atomicOr(&sh_hist_packed[pos], qm) — ZERO atomicCAS!
                    //   -> Miss (delta): atomicCAS into hash table!
                    const int n_q_sub = (q_lim - q_beg + eff_ig - 1) / eff_ig;
                    if (n_q_sub > 1) {
                        const int tot_rem = (n_q_sub - 1) * span;
                        #pragma unroll 1
                        for (int idx = tid; idx < tot_rem; idx += 256) {
                            const int qr = 1 + (idx / span);
                            const int bi = sp_beg + (idx - (qr - 1) * span);
                            const int q0 = q_beg + qr * eff_ig;
                            if (sh_qpos[q0] < 0) continue;
                            const int blk_id = __ldg(sparse_blocks + static_cast<size_t>(t0 + q0) * n_sparse_blocks + bi);
                            if (blk_id < 0 || (blk_id << 2) >= max_causal_len) continue;
                            uint32_t qm = 0u;
                            if (eff_ig == 1) {
                                if ((blk_id << 2) <= sh_qpos[q0]) qm = (1u << q0);
                            } else {
                                const int q_end = min(q_lim, q0 + eff_ig);
                                for (int q = q0; q < q_end; ++q) {
                                    if (sh_qpos[q] >= 0 && (blk_id << 2) <= sh_qpos[q]) qm |= (1u << q);
                                }
                            }
                            if (qm == 0u) continue;
                            bool is_t = false;
                            if (tp_cnt > 0) {
                                const int lp   = blk_id >> 7;
                                const int slot = detail::ring_slot_of(lp, tp_cnt);
                                if (detail::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                                    is_t = true;
                                    if (collect_tail) {
                                        const int t_idx = slot * kBlocksPerPage + (blk_id & 127);
                                        atomicOr(&sh.phase1.u.comp.sh_tail_bm[t_idx >> 2], qm << ((t_idx & 3) * 8));
                                    }
                                }
                            }
                            if (!is_t) {
                                uint32_t h = static_cast<uint32_t>(blk_id);
                                h = (h ^ (h >> 11)) * 0x45d9f3bu;
                                h = (h ^ (h >> 16)) & kHashMask;
                                #pragma unroll 1
                                for (int probe = 0; probe < kHashSize; ++probe) {
                                    const int slot = static_cast<int>((h + probe) & kHashMask);
                                    int32_t prev = sh.phase1.u.comp.sh_ht_key[slot];
                                    if (prev == blk_id) {
                                        const int pos = static_cast<int>(sh.phase1.u.comp.sh_ht_pos[slot]);
                                        if (pos >= 0) {
                                            atomicOr(&sh.phase1.sh_hist_packed[pos], qm);
                                        } else {
                                            atomicOr(&sh.phase1.u.comp.sh_ht_mask4[slot >> 2], qm << ((slot & 3) * 8));
                                        }
                                        break;
                                    }
                                    if (prev == -1) {
                                        prev = atomicCAS(&sh.phase1.u.comp.sh_ht_key[slot], -1, blk_id);
                                        if (prev == -1) prev = blk_id;
                                        if (prev == blk_id) {
                                            const int pos = static_cast<int>(sh.phase1.u.comp.sh_ht_pos[slot]);
                                            if (pos >= 0) {
                                                atomicOr(&sh.phase1.sh_hist_packed[pos], qm);
                                            } else {
                                                atomicOr(&sh.phase1.u.comp.sh_ht_mask4[slot >> 2], qm << ((slot & 3) * 8));
                                            }
                                            break;
                                        }
                                    }
                                    if (probe == kHashSize - 1) sh_cnt[4] = 1;
                                }
                            }
                        }
                    }
                    __syncthreads();

                    if (collect_tail && tp_cnt > 0) {
                        compact_tail_bitmap();
                    }

                    // Count delta entries (1 barrier!)
                    const int n0_cnt = sh_cnt[6];
                    int w_del = 0;
                    #pragma unroll
                    for (int s0 = 0; s0 < kHashSize; s0 += 256) {
                        const int s = s0 + tid;
                        const bool delta = (sh.phase1.u.comp.sh_ht_key[s] >= 0) && (sh.phase1.u.comp.sh_ht_pos[s] < 0);
                        w_del += __popc(__ballot_sync(0xffffffffu, delta));
                    }
                    if (lane == 0) sh_scan[warp] = w_del;
                    __syncthreads();

                    int total_delta = 0, w_del_base = 0;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        if (w < warp) w_del_base += sh_scan[w];
                        total_delta += sh_scan[w];
                    }
                    const int total_unique = n0_cnt + total_delta;
                    if (tid == 0) {
                        sh_cnt[0] = total_unique;
                        if (total_unique > kHistCap) sh_cnt[4] = 1;
                    }
                    __syncthreads();

                    // High-divergence overflow -> 2-pass query-half split ({0..G/2-1}, {G/2..G-1}) or macro-slice!
                    if (sh_cnt[4] != 0 && !chunked_sparse && !qsplit_mode) {
                        if (G >= 4 && eff_ig <= (G >> 1) && n_sparse_blocks * (G >> 1) <= kHistCap) {
                            qsplit_mode = true;
                            n_macro     = 2;
                        } else {
                            chunked_sparse = true;
                            n_macro        = (n_sparse_blocks + macro_step - 1) / macro_step;
                        }
                        mc = -1;
                        continue;
                    }

                    // Emit ONLY delta blocks into sh_hist_packed[n0_cnt .. total_unique-1] & sort ONLY delta!
                    if (total_delta > 0) {
                        int w_cur = n0_cnt + w_del_base;
                        #pragma unroll
                        for (int s0 = 0; s0 < kHashSize; s0 += 256) {
                            const int s      = s0 + tid;
                            const int blk_id = sh.phase1.u.comp.sh_ht_key[s];
                            const bool emit  = (blk_id >= 0) && (sh.phase1.u.comp.sh_ht_pos[s] < 0);
                            const uint32_t m = __ballot_sync(0xffffffffu, emit);
                            if (emit) {
                                const int dst = w_cur + __popc(m & ((1u << lane) - 1u));
                                if (dst < kHistCap) {
                                    const uint32_t qm  = (sh.phase1.u.comp.sh_ht_mask4[s >> 2] >> ((s & 3) * 8)) & 0xFFu;
                                    const uint32_t bkt = static_cast<uint32_t>(__ffs(qm) - 1) & 0xFu;
                                    sh.phase1.sh_hist_packed[dst] =
                                        (bkt << 28) | ((static_cast<uint32_t>(blk_id) & 0xFFFFFu) << 8) | qm;
                                }
                            }
                            w_cur += __popc(m);
                        }
                        __syncthreads();

                        const int n_d_sort = min(total_delta, kHistCap - n0_cnt);
                        if (n_d_sort > 1) {
                            int pad = 1;
                            while (pad < n_d_sort) pad <<= 1;
                            uint32_t* d_arr = &sh.phase1.sh_hist_packed[n0_cnt];
                            const int half_pad = pad >> 1;
                            if (n0_cnt + pad <= kHistCap) {
                                #pragma unroll 1
                                for (int i = n_d_sort + tid; i < pad; i += 256) d_arr[i] = 0xFFFFFFFFu;
                                __syncthreads();
                                #pragma unroll 1
                                for (int k = 2; k <= pad; k <<= 1) {
                                    #pragma unroll 1
                                    for (int j = k >> 1; j > 0; j >>= 1) {
                                        #pragma unroll 1
                                        for (int pair = tid; pair < half_pad; pair += 256) {
                                            const int lo   = (pair & ~(j - 1)) << 1;
                                            const int idx  = lo | (pair & (j - 1));
                                            const int ixj  = idx | j;
                                            const bool asc = ((idx & k) == 0);
                                            const uint32_t a = d_arr[idx];
                                            const uint32_t b = d_arr[ixj];
                                            if ((a > b) == asc) { d_arr[idx] = b; d_arr[ixj] = a; }
                                        }
                                        if (j >= 64) __syncthreads(); else __syncwarp();
                                    }
                                    if (k >= 64 && k < pad) __syncthreads();
                                }
                                __syncthreads();
                            } else {
                                #pragma unroll 1
                                for (int k = 2; k <= pad; k <<= 1) {
                                    #pragma unroll 1
                                    for (int j = k >> 1; j > 0; j >>= 1) {
                                        #pragma unroll 1
                                        for (int pair = tid; pair < half_pad; pair += 256) {
                                            const int lo   = (pair & ~(j - 1)) << 1;
                                            const int idx  = lo | (pair & (j - 1));
                                            const int ixj  = idx | j;
                                            if (ixj < n_d_sort) {
                                                const bool asc = ((idx & k) == 0);
                                                const uint32_t a = d_arr[idx];
                                                const uint32_t b = d_arr[ixj];
                                                if ((a > b) == asc) { d_arr[idx] = b; d_arr[ixj] = a; }
                                            }
                                        }
                                        if (j >= 64) __syncthreads(); else __syncwarp();
                                    }
                                    if (k >= 64 && k < pad) __syncthreads();
                                }
                                __syncthreads();
                            }
                        }
                    }
                    // Partition sh_hist_packed[0..n0_cnt-1] into [q0-shared | q0-private] using dead sh_ht_key scratch!
                    // Packs all q0-private blocks into pure single-query tiles so inactive M-tiles & rgs skip 100%!
                    if (total_delta > 0 && n0_cnt > 16 && n0_cnt <= kHashSize) {
                        const uint32_t q0_only = (1u << q_beg);
                        int w_sh = 0, w_pr = 0;
                        #pragma unroll 1
                        for (int b0 = 0; b0 < n0_cnt; b0 += 256) {
                            const int bi   = b0 + tid;
                            const bool ok  = (bi < n0_cnt);
                            const uint32_t pk = ok ? sh.phase1.sh_hist_packed[bi] : 0u;
                            const bool ish = ok && ((pk & 0xFFu) != q0_only);
                            const bool ipr = ok && ((pk & 0xFFu) == q0_only);
                            w_sh += __popc(__ballot_sync(0xffffffffu, ish));
                            w_pr += __popc(__ballot_sync(0xffffffffu, ipr));
                        }
                        if (lane == 0) sh_scan[warp] = w_sh | (w_pr << 16);
                        __syncthreads();
                        int total_sh = 0, w_sh_base = 0, w_pr_off = 0;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            const int sv = sh_scan[w];
                            if (w < warp) {
                                w_sh_base += (sv & 0xFFFF);
                                w_pr_off  += (sv >> 16);
                            }
                            total_sh += (sv & 0xFFFF);
                        }
                        if (total_sh > 0 && total_sh < n0_cnt) {
                            int w_pr_base = total_sh + w_pr_off;
                            #pragma unroll 1
                            for (int b0 = 0; b0 < n0_cnt; b0 += 256) {
                                const int bi      = b0 + tid;
                                const bool ok     = (bi < n0_cnt);
                                const uint32_t pk = ok ? sh.phase1.sh_hist_packed[bi] : 0u;
                                const bool ish    = ok && ((pk & 0xFFu) != q0_only);
                                const bool ipr    = ok && ((pk & 0xFFu) == q0_only);
                                const uint32_t ms = __ballot_sync(0xffffffffu, ish);
                                const uint32_t mp = __ballot_sync(0xffffffffu, ipr);
                                const uint32_t lm = (1u << lane) - 1u;
                                if (ish) {
                                    reinterpret_cast<uint32_t*>(sh.phase1.u.comp.sh_ht_key)[w_sh_base + __popc(ms & lm)] = pk;
                                } else if (ipr) {
                                    reinterpret_cast<uint32_t*>(sh.phase1.u.comp.sh_ht_key)[w_pr_base + __popc(mp & lm)] = pk;
                                }
                                w_sh_base += __popc(ms);
                                w_pr_base += __popc(mp);
                            }
                            __syncthreads();
                            #pragma unroll 1
                            for (int bi = tid; bi < n0_cnt; bi += 256) {
                                sh.phase1.sh_hist_packed[bi] =
                                    reinterpret_cast<const uint32_t*>(sh.phase1.u.comp.sh_ht_key)[bi];
                            }
                            __syncthreads();
                        }
                    }
                    if (tid == 0) sh_cnt[0] = min(total_unique, kHistCap);
                    __syncthreads();
                }
            }

            const int n_h_chunk = use_sparse ? sh_cnt[0] : dense_hist_blks;
            if (n_h_chunk <= 0) continue;
            did_phase1 = true;

            // Load Q -> H256 -> s8 into sh.phase1.u.p1.sh_Q_i8[BM_PAD][64]
            if (mc == 0 || chunked_sparse || qsplit_mode) {
                const int c4_q   = lane >> 1;
                const int half_q = lane & 1;
                #pragma unroll 1
                for (int r = warp; r < BM_PAD; r += 8) {
                    float qv[8];
                    if (r < BM_ACTIVE) {
                        const int ql    = r / HQ_TILE;
                        const int hl    = r - ql * HQ_TILE;
                        const int t_idx = t0 + ql;
                        if (t_idx < T && hl < hq_cnt) {
                            const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(
                                Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + hl)) * D + lane * 8));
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
                    const int c4_sw = c4_q ^ (r & 7);
                    *reinterpret_cast<uint2*>(&sh.phase1.u.p1.sh_Q_i8[r][c4_sw * 4 + half_q * 2]) = make_uint2(w0, w1);

                    int32_t qsum = (i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7);
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                    if (lane == 0) {
                        sh.phase1.u.p1.sh_qsc[r]   = qsc * scale_log2e;
                        sh.phase1.u.p1.sh_qbias[r] = qsum << 3;
                    }
                }
                __syncthreads();
            }

            auto issue_k_and_meta = [&](int slot, int tile_idx) {
                const int ld_b    = tid >> 4;
                const int ld_l16  = tid & 15;
                const int lane_b0 = lane & 16;
                const int b_idx   = tile_idx * 16 + ld_b;
                int blk_id        = -1;
                uint32_t blk_flat = 0u;
                uint8_t bqm       = 0u;
                if (ld_l16 == 0) {
                    if (b_idx < n_h_chunk) {
                        if (use_sparse) {
                            const uint32_t pk = sh.phase1.sh_hist_packed[b_idx];
                            blk_id = static_cast<int>((pk >> 8) & 0xFFFFFu);
                            bqm    = static_cast<uint8_t>(pk & 0xFFu);
                        } else {
                            blk_id = b_idx;
                            bqm    = static_cast<uint8_t>(full_qmask);
                        }
                    }
                    if (blk_id >= 0) {
                        if constexpr (LINEAR_UVA) {
                            // Direct linear Host-RAM UVA layout: [max_blocks, Hkv, 256 u32] & [max_blocks, Hkv, 8 f32]
                            blk_flat = static_cast<uint32_t>(blk_id * Hkv + hkv);
                        } else {
                            const int phys_blk = (blk_phys_slots != nullptr && !use_sparse)
                                ? __ldg(blk_phys_slots + static_cast<size_t>(blk_id))
                                : blk_id;
                            const int phys = (blk_phys_slots != nullptr && !use_sparse)
                                ? (phys_blk >> 7)
                                : __ldg(page_table + (blk_id >> 7));
                            blk_flat = static_cast<uint32_t>((phys * Hkv + hkv) * 128 + (phys_blk & 127));
                        }
                    }
                    sh.phase1.u.p1.sh_blk_flat[slot][ld_b] = (blk_id >= 0) ? blk_flat : 0xFFFFFFFFu;
                    sh.phase1.u.p1.sh_bqmask[slot][ld_b]   = bqm;
                }
                blk_id   = __shfl_sync(0xffffffffu, blk_id,   lane_b0);
                blk_flat = __shfl_sync(0xffffffffu, blk_flat, lane_b0);
                const bool valid_blk = (blk_id >= 0);
                const int  src_b     = valid_blk ? 16 : 0;

                if (ld_l16 < 4) {
                    const int kp = valid_blk ? ((blk_id << 2) + ld_l16) : -1;
                    sh.phase1.u.p1.sh_kpos[slot][ld_b * 4 + ld_l16] = (kp < max_causal_len) ? kp : -1;
                }
                const float* sc_base = KV_pages_sc + static_cast<size_t>(valid_blk ? blk_flat : 0u) * 8;
                const uint32_t* src_blk = KV_pages_k4v4 + static_cast<size_t>(valid_blk ? blk_flat : 0u) * 256;
                const int tok_lo = ld_l16 >> 3;
                const int c4     = ld_l16 & 7;
                if constexpr (LINEAR_UVA) {
                    // Coalesced L2-cached __ldg from mapped Host-RAM UVA (avoid cp.async on system memory!)
                    if (ld_l16 == 0) {
                        *reinterpret_cast<float4*>(&sh.phase1.u.p1.sh_ksc[slot][ld_b * 4]) =
                            valid_blk ? __ldg(reinterpret_cast<const float4*>(sc_base))
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    } else if (ld_l16 == 1) {
                        *reinterpret_cast<float4*>(&sh.phase1.u.p1.sh_vsc[slot][ld_b * 4]) =
                            valid_blk ? __ldg(reinterpret_cast<const float4*>(sc_base + 4))
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int tok   = p * 2 + tok_lo;
                        const int r     = ld_b * 4 + tok;
                        const int c4_sw = c4 ^ (r & 7);
                        *reinterpret_cast<uint4*>(&sh.phase1.u.p1.sh_K4_S[r][c4_sw * 4]) =
                            valid_blk ? __ldg(reinterpret_cast<const uint4*>(src_blk + tok * 32 + c4 * 4))
                                      : make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    if (ld_l16 == 0) {
                        const uint32_t s_ksc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.phase1.u.p1.sh_ksc[slot][ld_b * 4]));
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                                     :: "r"(s_ksc), "l"(sc_base), "r"(src_b));
                    } else if (ld_l16 == 1) {
                        const uint32_t s_vsc = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.phase1.u.p1.sh_vsc[slot][ld_b * 4]));
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                                     :: "r"(s_vsc), "l"(sc_base + 4), "r"(src_b));
                    }

                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int tok   = p * 2 + tok_lo;
                        const int r     = ld_b * 4 + tok;
                        const int c4_sw = c4 ^ (r & 7);
                        const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.phase1.u.p1.sh_K4_S[r][c4_sw * 4]));
                        asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                                     :: "r"(sk), "l"(src_blk + tok * 32 + c4 * 4), "r"(src_b));
                    }
                    asm volatile("cp.async.commit_group;\n");
                }
            };

            auto issue_v_from_meta = [&](int slot) {
                const int ld_b   = tid >> 4;
                const int ld_l16 = tid & 15;
                const uint32_t bf    = sh.phase1.u.p1.sh_blk_flat[slot][ld_b];
                const bool valid_blk = (bf != 0xFFFFFFFFu);
                const uint32_t* src_blk = KV_pages_k4v4 + static_cast<size_t>(valid_blk ? bf : 0u) * 256 + 128;
                const int src_b  = valid_blk ? 16 : 0;
                const int tok_lo = ld_l16 >> 3;
                const int c4     = ld_l16 & 7;
                const int c4_vsw = c4 ^ (ld_b & 7);
                if constexpr (LINEAR_UVA) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int tok = p * 2 + tok_lo;
                        const int r   = ld_b * 4 + tok;
                        *reinterpret_cast<uint4*>(&sh.phase1.u.p1.sh_V4[r][c4_vsw * 4]) =
                            valid_blk ? __ldg(reinterpret_cast<const uint4*>(src_blk + tok * 32 + c4 * 4))
                                      : make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int tok = p * 2 + tok_lo;
                        const int r   = ld_b * 4 + tok;
                        const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.phase1.u.p1.sh_V4[r][c4_vsw * 4]));
                        asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                                     :: "r"(sv), "l"(src_blk + tok * 32 + c4 * 4), "r"(src_b));
                    }
                    asm volatile("cp.async.commit_group;\n");
                }
            };

            const int n_h_tiles = (n_h_chunk + 15) >> 4;
            issue_k_and_meta(0, 0);

            #pragma unroll 1
            for (int ti = 0; ti < n_h_tiles; ++ti) {
                const int cur = ti & 1;
                const int nxt = cur ^ 1;
                if constexpr (!LINEAR_UVA) asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                issue_v_from_meta(cur);

                uint32_t tile_qmask = (lane < 16) ? static_cast<uint32_t>(sh.phase1.u.p1.sh_bqmask[cur][lane]) : 0u;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) tile_qmask |= __shfl_xor_sync(0xffffffffu, tile_qmask, o);

                // 1) Q @ K^T: unrolled ks=0..7 with per-M-tile skip!
                {
                    const int g_w       = lane >> 2;
                    const int tl_w      = lane & 3;
                    const int word_off  = tl_w >> 1;
                    const int sh4       = (tl_w & 1) << 2;
                    const int k_row     = warp * 8 + g_w;
                    const int a_row_off = lane & 15;
                    const int a_c4_off  = lane >> 4;
                    const int b_row_off = lane & 7;
                    int s_acc[M_TILES][4];
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        s_acc[mt][0] = 0; s_acc[mt][1] = 0;
                        s_acc[mt][2] = 0; s_acc[mt][3] = 0;
                    }
                    #pragma unroll 2
                    for (int ks = 0; ks < 8; ++ks) {
                        const int c4_sw = ks ^ g_w;
                        const uint32_t kw0 = sh.phase1.u.p1.sh_K4_S[k_row][c4_sw * 4 + word_off];
                        const uint32_t kw1 = sh.phase1.u.p1.sh_K4_S[k_row][c4_sw * 4 + 2 + word_off];
                        const uint32_t b0  = (kw0 >> sh4) & 0x0F0F0F0Fu;
                        const uint32_t b1  = (kw1 >> sh4) & 0x0F0F0F0Fu;
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            if ((tile_qmask & sh_mt_qmask[mt]) == 0u) continue;
                            uint32_t a[4];
                            qsa_k4v4_detail::ldmatrix_x4(
                                a, &sh.phase1.u.p1.sh_Q_i8[mt * 16 + a_row_off][((ks * 2 + a_c4_off) ^ b_row_off) * 4]);
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                : "+r"(s_acc[mt][0]), "+r"(s_acc[mt][1]), "+r"(s_acc[mt][2]), "+r"(s_acc[mt][3])
                                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
                        }
                    }
                    if constexpr (kAliasS) __syncthreads(); // Safe to overwrite sh_K4_S with sh_S!

                    int2* sh_S = kAliasS ? reinterpret_cast<int2*>(&sh.phase1.u.p1.sh_K4_S[0][0])
                                         : sh.phase1.u.p1.sh_S_sep;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        if ((tile_qmask & sh_mt_qmask[mt]) == 0u) continue;
                        const int r0 = mt * 16 + g_w;
                        const int r1 = r0 + 8;
                        sh_S[r0 * 32 + ((warp * 4 + tl_w) ^ ((r0 & 3) << 2))] = make_int2(s_acc[mt][0], s_acc[mt][1]);
                        sh_S[r1 * 32 + ((warp * 4 + tl_w) ^ ((r1 & 3) << 2))] = make_int2(s_acc[mt][2], s_acc[mt][3]);
                    }
                }
                __syncthreads();

                // 2) 16-Lane Half-Warp Softmax (4 keys/lane = 1 LDS.128, 0 shfl_down(1), 2.3x fewer shuffles!)
                {
                    const int    sm_hw  = tid >> 4; // 0..15 (16 rows in parallel!)
                    const int    sm_l16 = tid & 15; // 0..15 (1 block = 4 keys per lane!)
                    const int4   kp4    = *reinterpret_cast<const int4*>(&sh.phase1.u.p1.sh_kpos[cur][sm_l16 * 4]);
                    const float4 ksc4   = *reinterpret_cast<const float4*>(&sh.phase1.u.p1.sh_ksc[cur][sm_l16 * 4]);
                    const float4 vsc4   = *reinterpret_cast<const float4*>(&sh.phase1.u.p1.sh_vsc[cur][sm_l16 * 4]);
                    const uint8_t bqm   = sh.phase1.u.p1.sh_bqmask[cur][sm_l16];
                    const int4*  sh_S4  = kAliasS ? reinterpret_cast<const int4*>(&sh.phase1.u.p1.sh_K4_S[0][0])
                                                  : reinterpret_cast<const int4*>(sh.phase1.u.p1.sh_S_sep);
                    const int    kv_hs  = sm_l16 >> 3;
                    const int    pw_cs  = sm_l16 & 3;

                    #pragma unroll 1
                    for (int r = sm_hw; r < BM_ACTIVE; r += 16) {
                        const int ql = r / HQ_TILE;
                        if ((tile_qmask & (1u << ql)) == 0u) {
                            if (sm_l16 == 0) {
                                sh.phase1.u.p1.sh_alpha[r]  = 1.0f;
                                sh.phase1.u.p1.sh_pwsc[r]   = 0.0f;
                                sh.phase1.u.p1.sh_pwbias[r] = 0.0f;
                            }
                            if ((sm_l16 & 4) == 0) {
                                sh.phase1.u.p1.sh_PW2[kv_hs][r][pw_cs] = make_uint2(0u, 0u);
                            }
                            continue;
                        }
                        const int     qpos  = sh_qpos[ql];
                        const bool    q_ok  = ((bqm >> ql) & 1u) != 0u;
                        const float   qsc2  = sh.phase1.u.p1.sh_qsc[r];
                        const int32_t qbias = sh.phase1.u.p1.sh_qbias[r];
                        const int4    dd    = sh_S4[r * 16 + (sm_l16 ^ ((r & 3) << 1))];
                        const bool    ok0   = q_ok && (kp4.x >= 0) && (kp4.x <= qpos);
                        const bool    ok1   = q_ok && (kp4.y >= 0) && (kp4.y <= qpos);
                        const bool    ok2   = q_ok && (kp4.z >= 0) && (kp4.z <= qpos);
                        const bool    ok3   = q_ok && (kp4.w >= 0) && (kp4.w <= qpos);
                        const float   v0    = ok0 ? (static_cast<float>(dd.x - qbias) * (qsc2 * ksc4.x)) : -1e30f;
                        const float   v1    = ok1 ? (static_cast<float>(dd.y - qbias) * (qsc2 * ksc4.y)) : -1e30f;
                        const float   v2    = ok2 ? (static_cast<float>(dd.z - qbias) * (qsc2 * ksc4.z)) : -1e30f;
                        const float   v3    = ok3 ? (static_cast<float>(dd.w - qbias) * (qsc2 * ksc4.w)) : -1e30f;

                        float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
                        #pragma unroll
                        for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
                        const float old_m = sh_m[r];
                        const float new_m = fmaxf(old_m, tmax);

                        const float p0  = ok0 ? qsa_k4v4_detail::ex2_approx(v0 - new_m) : 0.0f;
                        const float p1  = ok1 ? qsa_k4v4_detail::ex2_approx(v1 - new_m) : 0.0f;
                        const float p2  = ok2 ? qsa_k4v4_detail::ex2_approx(v2 - new_m) : 0.0f;
                        const float p3  = ok3 ? qsa_k4v4_detail::ex2_approx(v3 - new_m) : 0.0f;
                        const float pw0 = p0 * vsc4.x;
                        const float pw1 = p1 * vsc4.y;
                        const float pw2 = p2 * vsc4.z;
                        const float pw3 = p3 * vsc4.w;
                        float psum  = (p0 + p1) + (p2 + p3);
                        float pwmax = fmaxf(fmaxf(pw0, pw1), fmaxf(pw2, pw3));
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
                        const uint32_t b2   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw2 * inv_pw))));
                        const uint32_t b3   = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pw3 * inv_pw))));

                        int32_t bsum = static_cast<int32_t>((b0 + b1) + (b2 + b3));
                        #pragma unroll
                        for (int o = 8; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, o, 16);

                        const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                        const uint32_t hi_pk  = __shfl_down_sync(0xffffffffu, packed, 4, 16);
                        if ((sm_l16 & 4) == 0) {
                            sh.phase1.u.p1.sh_PW2[kv_hs][r][pw_cs] = make_uint2(packed, hi_pk);
                        }
                        if (sm_l16 == 0) {
                            const float alpha = (old_m > -1e20f) ? qsa_k4v4_detail::ex2_approx(old_m - new_m) : 0.0f;
                            sh_m[r]                        = new_m;
                            sh_l[r]                        = sh_l[r] * alpha + psum;
                            sh.phase1.u.p1.sh_alpha[r]     = alpha;
                            sh.phase1.u.p1.sh_pwsc[r]      = pw_sc;
                            sh.phase1.u.p1.sh_pwbias[r]    = static_cast<float>(bsum << 3) * pw_sc;
                        }
                    }
                }

                // Wait for V4[cur], then prefetch K4[nxt] overlapped with INT8 P@V!
                if constexpr (!LINEAR_UVA) asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                if (ti + 1 < n_h_tiles) issue_k_and_meta(nxt, ti + 1);

                // 3) Fused dt=0+1 LDS.128 V4 Unpack -> HALVES P@V SMEM loads (92 -> 46 LDS/tile!)
                {
                    const int g_p         = lane >> 2;
                    const int tl_p        = lane & 3;
                    const uint32_t byte_i = static_cast<uint32_t>(((g_p & 1) << 1) | (g_p >> 2));
                    const uint32_t sel01  = byte_i | ((byte_i + 4u) << 4);
                    const uint32_t nib_hi = static_cast<uint32_t>((g_p & 2) << 1);
                    const int col0        = (warp ^ tl_p) * 4;
                    const int col1        = (warp ^ (tl_p + 4)) * 4;

                    #pragma unroll 1
                    for (int kv_h = 0; kv_h < 2; ++kv_h) {
                        const int k0 = kv_h * 32 + tl_p * 4;
                        const int k1 = k0 + 16;

                        uint32_t va0_0, va1_0, va2_0, va3_0;
                        uint32_t va0_1, va1_1, va2_1, va3_1;
                        {
                            const uint4 a0 = *reinterpret_cast<const uint4*>(&sh.phase1.u.p1.sh_V4[k0 + 0][col0]);
                            const uint4 a1 = *reinterpret_cast<const uint4*>(&sh.phase1.u.p1.sh_V4[k0 + 1][col0]);
                            const uint4 a2 = *reinterpret_cast<const uint4*>(&sh.phase1.u.p1.sh_V4[k0 + 2][col0]);
                            const uint4 a3 = *reinterpret_cast<const uint4*>(&sh.phase1.u.p1.sh_V4[k0 + 3][col0]);
                            va0_0 = (__byte_perm(__byte_perm(a0.x, a1.x, sel01), __byte_perm(a2.x, a3.x, sel01), 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                            va1_0 = (__byte_perm(__byte_perm(a0.y, a1.y, sel01), __byte_perm(a2.y, a3.y, sel01), 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                            va0_1 = (__byte_perm(__byte_perm(a0.z, a1.z, sel01), __byte_perm(a2.z, a3.z, sel01), 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                            va1_1 = (__byte_perm(__byte_perm(a0.w, a1.w, sel01), __byte_perm(a2.w, a3.w, sel01), 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                        }
                        {
                            const uint4 b0 = *reinterpret_cast<const uint4*>(&sh.phase1.u.p1.sh_V4[k1 + 0][col1]);
                            const uint4 b1 = *reinterpret_cast<const uint4*>(&sh.phase1.u.p1.sh_V4[k1 + 1][col1]);
                            const uint4 b2 = *reinterpret_cast<const uint4*>(&sh.phase1.u.p1.sh_V4[k1 + 2][col1]);
                            const uint4 b3 = *reinterpret_cast<const uint4*>(&sh.phase1.u.p1.sh_V4[k1 + 3][col1]);
                            va2_0 = (__byte_perm(__byte_perm(b0.x, b1.x, sel01), __byte_perm(b2.x, b3.x, sel01), 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                            va3_0 = (__byte_perm(__byte_perm(b0.y, b1.y, sel01), __byte_perm(b2.y, b3.y, sel01), 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                            va2_1 = (__byte_perm(__byte_perm(b0.z, b1.z, sel01), __byte_perm(b2.z, b3.z, sel01), 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                            va3_1 = (__byte_perm(__byte_perm(b0.w, b1.w, sel01), __byte_perm(b2.w, b3.w, sel01), 0x5410u) >> nib_hi) & 0x0F0F0F0Fu;
                        }
                        #pragma unroll
                        for (int rg = 0; rg < N_RGRP; ++rg) {
                            if ((tile_qmask & sh_rg_qmask[rg]) == 0u) continue;
                            const int mt = rg >> 1;
                            const int r_base = rg * 8;
                            const uint2  pb  = sh.phase1.u.p1.sh_PW2[kv_h][r_base + g_p][tl_p];
                            const float2 sq  = *reinterpret_cast<const float2*>(&sh.phase1.u.p1.sh_pwsc[r_base + tl_p * 2]);
                            int dv0[4] = {0, 0, 0, 0};
                            int dv1[4] = {0, 0, 0, 0};
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                : "+r"(dv0[0]), "+r"(dv0[1]), "+r"(dv0[2]), "+r"(dv0[3])
                                : "r"(va0_0), "r"(va1_0), "r"(va2_0), "r"(va3_0), "r"(pb.x), "r"(pb.y));
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                : "+r"(dv1[0]), "+r"(dv1[1]), "+r"(dv1[2]), "+r"(dv1[3])
                                : "r"(va0_1), "r"(va1_1), "r"(va2_1), "r"(va3_1), "r"(pb.x), "r"(pb.y));
                            float (&d0)[4] = o_buf[mt][(rg & 1) * 2 + 0];
                            float (&d1)[4] = o_buf[mt][(rg & 1) * 2 + 1];
                            if (kv_h == 0) {
                                const float2 aq = *reinterpret_cast<const float2*>(&sh.phase1.u.p1.sh_alpha[r_base + tl_p * 2]);
                                const float2 bq = *reinterpret_cast<const float2*>(&sh.phase1.u.p1.sh_pwbias[r_base + tl_p * 2]);
                                d0[0] = fmaf(d0[0], aq.x, fmaf(static_cast<float>(dv0[0]), sq.x, -bq.x));
                                d0[1] = fmaf(d0[1], aq.y, fmaf(static_cast<float>(dv0[1]), sq.y, -bq.y));
                                d0[2] = fmaf(d0[2], aq.x, fmaf(static_cast<float>(dv0[2]), sq.x, -bq.x));
                                d0[3] = fmaf(d0[3], aq.y, fmaf(static_cast<float>(dv0[3]), sq.y, -bq.y));
                                d1[0] = fmaf(d1[0], aq.x, fmaf(static_cast<float>(dv1[0]), sq.x, -bq.x));
                                d1[1] = fmaf(d1[1], aq.y, fmaf(static_cast<float>(dv1[1]), sq.y, -bq.y));
                                d1[2] = fmaf(d1[2], aq.x, fmaf(static_cast<float>(dv1[2]), sq.x, -bq.x));
                                d1[3] = fmaf(d1[3], aq.y, fmaf(static_cast<float>(dv1[3]), sq.y, -bq.y));
                            } else {
                                d0[0] = fmaf(static_cast<float>(dv0[0]), sq.x, d0[0]);
                                d0[1] = fmaf(static_cast<float>(dv0[1]), sq.y, d0[1]);
                                d0[2] = fmaf(static_cast<float>(dv0[2]), sq.x, d0[2]);
                                d0[3] = fmaf(static_cast<float>(dv0[3]), sq.y, d0[3]);
                                d1[0] = fmaf(static_cast<float>(dv1[0]), sq.x, d1[0]);
                                d1[1] = fmaf(static_cast<float>(dv1[1]), sq.y, d1[1]);
                                d1[2] = fmaf(static_cast<float>(dv1[2]), sq.x, d1[2]);
                                d1[3] = fmaf(static_cast<float>(dv1[3]), sq.y, d1[3]);
                            }
                        }
                        __syncwarp();
                    }
                }
            }
            if constexpr (!LINEAR_UVA) asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    const int n_tail_total = sh_cnt[1];

    // ------------------------------------------------------------------------
    // Transition Phase 1 -> Original Space
    // ------------------------------------------------------------------------
    if (did_phase1) {
        const int d_warp = warp * 32;
        const int g_e    = lane >> 2;
        const int tl_e   = lane & 3;

        if (n_tail_total <= 0 || tp_cnt <= 0) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                #pragma unroll
                for (int r_sub = 0; r_sub < 2; ++r_sub) {
                    #pragma unroll
                    for (int dt = 0; dt < 2; ++dt) {
                        const int d_base = d_warp + dt * 16;
                        const float (&src)[4] = o_buf[mt][r_sub * 2 + dt];
                        sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 0][d_base + g_e]     = src[0];
                        sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 1][d_base + g_e]     = src[1];
                        sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 0][d_base + g_e + 8] = src[2];
                        sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 1][d_base + g_e + 8] = src[3];
                    }
                }
                __syncthreads();
                #pragma unroll 1
                for (int rl = warp; rl < 16; rl += 8) {
                    const int row = mt * 16 + rl;
                    if (row < BM_ACTIVE) {
                        const int ql    = row / HQ_TILE;
                        const int hl    = row - ql * HQ_TILE;
                        const int t_idx = t0 + ql;
                        if (t_idx < T && hl < hq_cnt) {
                            const float lv    = sh_l[row];
                            const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                            float o8[8];
                            const float* rp = &sh.ep.sh_out[rl][lane * 8];
                            const float4 f0 = *reinterpret_cast<const float4*>(rp);
                            const float4 f1 = *reinterpret_cast<const float4*>(rp + 4);
                            o8[0] = f0.x; o8[1] = f0.y; o8[2] = f0.z; o8[3] = f0.w;
                            o8[4] = f1.x; o8[5] = f1.y; o8[6] = f1.z; o8[7] = f1.w;
                            qsa_k4v4_detail::k4v4_epilogue_warp_8<D, FUSE_H64_ROT>(
                                o8, inv_l, gate, gate_row_stride, Y, t_idx, hq_base + hl, Hq, lane);
                        }
                    }
                }
                __syncthreads();
            }
            return;
        }

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            #pragma unroll
            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                #pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
                    const int d_base = d_warp + dt * 16;
                    const float (&src)[4] = o_buf[mt][r_sub * 2 + dt];
                    sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 0][d_base + g_e]     = src[0];
                    sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 1][d_base + g_e]     = src[1];
                    sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 0][d_base + g_e + 8] = src[2];
                    sh.ep.sh_out[r_sub * 8 + tl_e * 2 + 1][d_base + g_e + 8] = src[3];
                }
            }
            __syncthreads();
            #pragma unroll 1
            for (int rl = warp; rl < 16; rl += 8) {
                float o8[8];
                float* rp = &sh.ep.sh_out[rl][lane * 8];
                const float4 f0 = *reinterpret_cast<const float4*>(rp);
                const float4 f1 = *reinterpret_cast<const float4*>(rp + 4);
                o8[0] = f0.x; o8[1] = f0.y; o8[2] = f0.z; o8[3] = f0.w;
                o8[4] = f1.x; o8[5] = f1.y; o8[6] = f1.z; o8[7] = f1.w;
                qsa_k4v4_detail::wht256_warp_8(o8, lane, 1.0f);
                *reinterpret_cast<float4*>(rp)     = make_float4(o8[0], o8[1], o8[2], o8[3]);
                *reinterpret_cast<float4*>(rp + 4) = make_float4(o8[4], o8[5], o8[6], o8[7]);
            }
            __syncthreads();
            #pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
                #pragma unroll
                for (int dt_s = 0; dt_s < 2; ++dt_s) {
                    const int d_col = dh * 128 + (warp * 2 + dt_s) * 8 + tl_e * 2;
                    const float2 lo = *reinterpret_cast<const float2*>(&sh.ep.sh_out[g_e][d_col]);
                    const float2 hi = *reinterpret_cast<const float2*>(&sh.ep.sh_out[g_e + 8][d_col]);
                    o_buf[mt][dh * 2 + dt_s][0] = lo.x;
                    o_buf[mt][dh * 2 + dt_s][1] = lo.y;
                    o_buf[mt][dh * 2 + dt_s][2] = hi.x;
                    o_buf[mt][dh * 2 + dt_s][3] = hi.y;
                }
            }
            __syncthreads();
        }
    }

    // ------------------------------------------------------------------------
    // PHASE 2: Uncompressed TailT Pages (BKV=32, 256T, 2 CTAs/SM!)
    // ------------------------------------------------------------------------
    if (n_tail_total > 0 && tp_cnt > 0) {
        #pragma unroll 1
        for (int r = warp; r < BM_PAD; r += 8) {
            uint4 q_u4 = make_uint4(0u, 0u, 0u, 0u);
            if (r < BM_ACTIVE) {
                const int ql    = r / HQ_TILE;
                const int hl    = r - ql * HQ_TILE;
                const int t_idx = t0 + ql;
                if (t_idx < T && hl < hq_cnt) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        Q + (static_cast<size_t>(t_idx) * Hq + (hq_base + hl)) * D + lane * 8));
                    q_u4 = detail::convert_bf16x8_to_tail<TailT>(raw);
                }
            }
            sh.p2.sh_Q_tail[r][lane ^ (r & 7)] = q_u4;
        }
        __syncthreads();

        const int g_t      = lane >> 2;
        const int tl_t     = lane & 3;
        const int a_row_p2 = lane & 15;
        const int a_c8_p2  = lane >> 4;
        const int w_n      = warp & 3;
        const int w_k      = warp >> 2;
        const int b_row_p2 = w_n * 8 + (lane & 7);
        const int b_c8_p2  = (lane >> 3) & 1;

        auto prepare_tail_meta = [&](int m_slot, int tile_idx) {
            if (tid < 32) {
                const int b_local    = tid >> 2;
                const int tok_in_blk = tid & 3;
                const int b_idx      = tile_idx * 8 + b_local;
                int blk_id           = -1;
                uint8_t qm           = 0u;
                if (b_idx < n_tail_total) {
                    blk_id = use_sparse ? sh_tail_blks[b_idx] : (dense_hist_blks + b_idx);
                    qm     = use_sparse ? sh_tail_qmask[b_idx] : static_cast<uint8_t>(full_qmask);
                }
                const bool valid_blk = (blk_id >= 0);
                if (tok_in_blk == 0) {
                    if (valid_blk) {
                        const int lp        = blk_id >> 7;
                        const int ring_slot = detail::ring_slot_of(lp, tp_cnt);
                        const int slot_tok0 = (blk_id & 127) << 2;
                        sh.p2.sh_tok_base[m_slot][b_local] = static_cast<uint32_t>(
                            ((ring_slot * Hkv + hkv) * kPageTokens) + slot_tok0);
                    } else {
                        sh.p2.sh_tok_base[m_slot][b_local] = 0xFFFFFFFFu;
                    }
                    sh.p2.sh_tqmask2[m_slot][b_local] = qm;
                }
                const int kp = valid_blk ? ((blk_id << 2) + tok_in_blk) : -1;
                sh.p2.sh_kpos2[m_slot][tid] = (kp < max_causal_len) ? kp : -1;
            }
        };

        auto issue_tail_kv_half = [&](int stage, bool is_v, int dh, int m_slot) {
            const TailT* base_ptr = is_v ? tail.V_tail : tail.K_tail;
            const int c_ld  = tid & 15;
            const int r_sub = tid >> 4;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r       = p * 16 + r_sub;
                const uint32_t tb = sh.p2.sh_tok_base[m_slot][r >> 2];
                const bool ok     = (tb != 0xFFFFFFFFu);
                const int src_b   = ok ? 16 : 0;
                const size_t off  = ok ? (static_cast<size_t>(tb + (r & 3)) * D + dh * 128 + c_ld * 8) : 0ULL;
                const uint32_t sm = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.p2.sh_KV_tail[stage][r][c_ld ^ (r & 7)]));
                asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                             :: "r"(sm), "l"(base_ptr + off), "r"(src_b));
            }
            asm volatile("cp.async.commit_group;\n");
        };

        const int n_t_tiles = (n_tail_total + 7) >> 3;
        prepare_tail_meta(0, 0);
        __syncthreads();
        if constexpr (kTailStages == 2) {
            issue_tail_kv_half(0, false, 0, 0);
        }

        #pragma unroll 1
        for (int ti = 0; ti < n_t_tiles; ++ti) {
            const int m_cur = ti & 1;
            const int m_nxt = m_cur ^ 1;
            constexpr int kS0 = 0;
            constexpr int kS1 = (kTailStages == 2) ? 1 : 0;

            if constexpr (kTailStages == 2) {
                issue_tail_kv_half(1, false, 1, m_cur);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                issue_tail_kv_half(0, false, 0, m_cur);
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();

            float s_acc[M_TILES][4];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                s_acc[mt][0] = 0.0f; s_acc[mt][1] = 0.0f;
                s_acc[mt][2] = 0.0f; s_acc[mt][3] = 0.0f;
            }
            const int ks0 = w_k * 8;
            #pragma unroll
            for (int ks = ks0; ks < ks0 + 8; ks += 2) {
                uint32_t b[2];
                qsa_k4v4_detail::ldmatrix_x2(b, &sh.p2.sh_KV_tail[kS0][b_row_p2][(ks + b_c8_p2) ^ (b_row_p2 & 7)]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int ar = mt * 16 + a_row_p2;
                    uint32_t a[4];
                    qsa_k4v4_detail::ldmatrix_x4(a, &sh.p2.sh_Q_tail[ar][(ks + a_c8_p2) ^ (ar & 7)]);
                    qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(s_acc[mt], a, b);
                }
            }
            __syncthreads();

            if constexpr (kTailStages == 2) {
                issue_tail_kv_half(0, true, 0, m_cur);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                issue_tail_kv_half(0, false, 1, m_cur);
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();

            #pragma unroll
            for (int ks = ks0; ks < ks0 + 8; ks += 2) {
                uint32_t b[2];
                qsa_k4v4_detail::ldmatrix_x2(b, &sh.p2.sh_KV_tail[kS1][b_row_p2][(ks + b_c8_p2) ^ (b_row_p2 & 7)]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int ar = mt * 16 + a_row_p2;
                    uint32_t a[4];
                    qsa_k4v4_detail::ldmatrix_x4(a, &sh.p2.sh_Q_tail[ar][(16 + ks + a_c8_p2) ^ (ar & 7)]);
                    qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(s_acc[mt], a, b);
                }
            }
            __syncthreads();

            float2* sh_S2 = reinterpret_cast<float2*>(&sh.p2.sh_KV_tail[kS1][0][0]);
            if (w_k == 0) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int r0 = mt * 16 + g_t;
                    const int r1 = r0 + 8;
                    sh_S2[r0 * 16 + ((w_n * 4 + tl_t) ^ ((r0 & 3) << 2))] = make_float2(s_acc[mt][0], s_acc[mt][1]);
                    sh_S2[r1 * 16 + ((w_n * 4 + tl_t) ^ ((r1 & 3) << 2))] = make_float2(s_acc[mt][2], s_acc[mt][3]);
                }
            }
            __syncthreads();
            if (w_k == 1) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int r0  = mt * 16 + g_t;
                    const int r1  = r0 + 8;
                    const int c0  = (w_n * 4 + tl_t) ^ ((r0 & 3) << 2);
                    const int c1  = (w_n * 4 + tl_t) ^ ((r1 & 3) << 2);
                    const float2 p0 = sh_S2[r0 * 16 + c0];
                    const float2 p1 = sh_S2[r1 * 16 + c1];
                    sh_S2[r0 * 16 + c0] = make_float2(p0.x + s_acc[mt][0], p0.y + s_acc[mt][1]);
                    sh_S2[r1 * 16 + c1] = make_float2(p1.x + s_acc[mt][2], p1.y + s_acc[mt][3]);
                }
            }
            __syncthreads();

            {
                const int    sm_hw  = tid >> 4;
                const int    sm_l16 = tid & 15;
                const int2   kp2    = *reinterpret_cast<const int2*>(&sh.p2.sh_kpos2[m_cur][sm_l16 * 2]);
                const uint8_t tqm   = sh.p2.sh_tqmask2[m_cur][sm_l16 >> 1];
                const int    c8_p   = sm_l16 >> 2;
                const int    u32_p  = sm_l16 & 3;

                #pragma unroll 1
                for (int r = sm_hw; r < BM_ACTIVE; r += 16) {
                    const int    ql   = r / HQ_TILE;
                    const int    qpos = sh_qpos[ql];
                    const bool   q_ok = ((tqm >> ql) & 1u) != 0u;
                    const float2 s2   = sh_S2[r * 16 + (sm_l16 ^ ((r & 3) << 2))];
                    const bool   ok0  = q_ok && (kp2.x >= 0) && (kp2.x <= qpos);
                    const bool   ok1  = q_ok && (kp2.y >= 0) && (kp2.y <= qpos);
                    const float  v0   = ok0 ? (s2.x * scale_log2e) : -1e30f;
                    const float  v1   = ok1 ? (s2.y * scale_log2e) : -1e30f;

                    float tmax = fmaxf(v0, v1);
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
                    const float old_m = sh_m[r];
                    const float new_m = fmaxf(old_m, tmax);

                    const float p0 = ok0 ? qsa_k4v4_detail::ex2_approx(v0 - new_m) : 0.0f;
                    const float p1 = ok1 ? qsa_k4v4_detail::ex2_approx(v1 - new_m) : 0.0f;
                    float psum = p0 + p1;
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);

                    const int c8_sw = c8_p ^ ((r >> 1) & 3);
                    reinterpret_cast<uint32_t*>(&sh.p2.sh_P_tail[r][c8_sw])[u32_p] =
                        qsa_k4v4_detail::pack_16bx2_u32<TailT>(p0, p1);

                    if (sm_l16 == 0) {
                        const float alpha = (old_m > -1e20f) ? qsa_k4v4_detail::ex2_approx(old_m - new_m) : 0.0f;
                        sh_m[r]            = new_m;
                        sh_l[r]            = sh_l[r] * alpha + psum;
                        sh.p2.sh_alpha2[r] = alpha;
                    }
                }
            }
            if (ti + 1 < n_t_tiles) prepare_tail_meta(m_nxt, ti + 1);
            __syncthreads();

            if constexpr (kTailStages == 2) {
                issue_tail_kv_half(1, true, 1, m_cur);
            } else {
                issue_tail_kv_half(0, true, 0, m_cur);
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const float alo = sh.p2.sh_alpha2[mt * 16 + g_t];
                const float ahi = sh.p2.sh_alpha2[mt * 16 + g_t + 8];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    o_buf[mt][dt][0] *= alo; o_buf[mt][dt][1] *= alo;
                    o_buf[mt][dt][2] *= ahi; o_buf[mt][dt][3] *= ahi;
                }
            }
            if constexpr (kTailStages == 2) {
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();

            #pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int v_row = kc * 16 + a_row_p2;
                uint32_t b_v0[2], b_v1[2];
                qsa_k4v4_detail::ldmatrix_x2_trans(b_v0, &sh.p2.sh_KV_tail[kS0][v_row][(warp * 2 + 0) ^ (v_row & 7)]);
                qsa_k4v4_detail::ldmatrix_x2_trans(b_v1, &sh.p2.sh_KV_tail[kS0][v_row][(warp * 2 + 1) ^ (v_row & 7)]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int pr    = mt * 16 + a_row_p2;
                    const int c8_sw = (kc * 2 + a_c8_p2) ^ ((pr >> 1) & 3);
                    uint32_t a_p[4];
                    qsa_k4v4_detail::ldmatrix_x4(a_p, &sh.p2.sh_P_tail[pr][c8_sw]);
                    qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(o_buf[mt][0], a_p, b_v0);
                    qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(o_buf[mt][1], a_p, b_v1);
                }
            }
            __syncthreads();

            if constexpr (kTailStages == 2) {
                if (ti + 1 < n_t_tiles) {
                    issue_tail_kv_half(0, false, 0, m_nxt);
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
            } else {
                issue_tail_kv_half(0, true, 1, m_cur);
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();

            #pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int v_row = kc * 16 + a_row_p2;
                uint32_t b_v0[2], b_v1[2];
                qsa_k4v4_detail::ldmatrix_x2_trans(b_v0, &sh.p2.sh_KV_tail[kS1][v_row][(warp * 2 + 0) ^ (v_row & 7)]);
                qsa_k4v4_detail::ldmatrix_x2_trans(b_v1, &sh.p2.sh_KV_tail[kS1][v_row][(warp * 2 + 1) ^ (v_row & 7)]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int pr    = mt * 16 + a_row_p2;
                    const int c8_sw = (kc * 2 + a_c8_p2) ^ ((pr >> 1) & 3);
                    uint32_t a_p[4];
                    qsa_k4v4_detail::ldmatrix_x4(a_p, &sh.p2.sh_P_tail[pr][c8_sw]);
                    qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(o_buf[mt][2], a_p, b_v0);
                    qsa_k4v4_detail::mma_16b_m16n8k16<TailT>(o_buf[mt][3], a_p, b_v1);
                }
            }
            __syncthreads();
        }
    }

    // ------------------------------------------------------------------------
    // Final Epilogue
    // ------------------------------------------------------------------------
    const int g_e  = lane >> 2;
    const int tl_e = lane & 3;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            #pragma unroll
            for (int dt_s = 0; dt_s < 2; ++dt_s) {
                const int d_col = dh * 128 + (warp * 2 + dt_s) * 8 + tl_e * 2;
                *reinterpret_cast<float2*>(&sh.ep.sh_out[g_e][d_col]) =
                    make_float2(o_buf[mt][dh * 2 + dt_s][0], o_buf[mt][dh * 2 + dt_s][1]);
                *reinterpret_cast<float2*>(&sh.ep.sh_out[g_e + 8][d_col]) =
                    make_float2(o_buf[mt][dh * 2 + dt_s][2], o_buf[mt][dh * 2 + dt_s][3]);
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int rl = warp; rl < 16; rl += 8) {
            const int row = mt * 16 + rl;
            if (row < BM_ACTIVE) {
                const int ql    = row / HQ_TILE;
                const int hl    = row - ql * HQ_TILE;
                const int t_idx = t0 + ql;
                if (t_idx < T && hl < hq_cnt) {
                    const float lv    = sh_l[row];
                    const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                    float o8[8];
                    if (lv > 0.0f) {
                        const float* rp = &sh.ep.sh_out[rl][lane * 8];
                        const float4 f0 = *reinterpret_cast<const float4*>(rp);
                        const float4 f1 = *reinterpret_cast<const float4*>(rp + 4);
                        o8[0] = f0.x * inv_l; o8[1] = f0.y * inv_l; o8[2] = f0.z * inv_l; o8[3] = f0.w * inv_l;
                        o8[4] = f1.x * inv_l; o8[5] = f1.y * inv_l; o8[6] = f1.z * inv_l; o8[7] = f1.w * inv_l;
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) o8[i] = 0.0f;
                    }
                    detail::tail_orig_epilogue_warp_8<D, FUSE_H64_ROT>(
                        o8, gate, gate_row_stride, Y, t_idx, hq_base + hl, Hq, lane);
                }
            }
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Public Launcher 1: Dense Causal Rolling-Tail Tensor-Core Prefill
// ----------------------------------------------------------------------------
template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_k4v4_tail_prefill_tc(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k4v4,
    const float* KV_pages_sc,
    const RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    cudaStream_t stream = nullptr,
    const int32_t* blk_phys_slots = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    if constexpr (D != 256) {
        (void)blk_phys_slots;
        launch_qsa_k4v4_tail_prefill<D, TailT, FUSE_H64_ROT>(
            Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, stream);
        return;
    } else {
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int gqa     = Hq / Hkv;

        // Short-suffix dense prefill (T <= 32): use Blackwell Cluster-Split-KV TC to saturate SMs!
        if (T <= 32 && qsa_k4v4_detail::qsa_sm90_cluster_supported()) {
            static bool s_carve_sp_cl = false;
            if (!s_carve_sp_cl) {
                qsa_k4v4_detail::set_qsa_max_smem_carveout(
                    qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 1, 16, TailT, FUSE_H64_ROT, true>);
                s_carve_sp_cl = true;
            }
            const int n_hq_grp  = (gqa + 15) / 16;
            const int base_ctas = T * Hkv * n_hq_grp;
            const int cluster_x = (base_ctas <= 24) ? 8 : ((base_ctas <= 72) ? 4 : 2);
            dim3 grid(T * n_hq_grp * cluster_x, Hkv, 1);
            const cudaError_t err = qsa_k4v4_detail::launch_qsa_cluster_kernel(
                cluster_x, grid, dim3(128), 0, stream,
                qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 1, 16, TailT, FUSE_H64_ROT, true>,
                Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                static_cast<const int32_t*>(nullptr), 0,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
            if (err == cudaSuccess) return;
        }

        // Wave F2 Supercharged 2-CTA/SM mq_v2 TC path (T >= 256: fused LDS.128 V4 + 16-lane Softmax!)
        //   - gqa==12 (Flash-Next): G=4, HQ_TILE=12 (48 rows/CTA, 2 CTAs/SM)
        //   - gqa>= 8 (Qwen4):      G=6, HQ_TILE= 8 (48 rows/CTA, 2 CTAs/SM -> 1.29x vs mq4 on Dense!)
        if (T >= 256) {
            if (gqa == 12) {
                static bool s_carve_dv2_12 = false;
                if (!s_carve_dv2_12) {
                    qsa_k4v4_detail::set_qsa_max_smem_carveout(
                        qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4, 12, TailT, FUSE_H64_ROT>);
                    s_carve_dv2_12 = true;
                }
                dim3 grid((T + 3) / 4, Hkv, 1);
                qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4, 12, TailT, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                    static_cast<const int32_t*>(nullptr), 0,
                    gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots, 1);
                return;
            } else if (gqa >= 8) {
                static bool s_carve_dv2_68 = false;
                if (!s_carve_dv2_68) {
                    qsa_k4v4_detail::set_qsa_max_smem_carveout(
                        qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 6, 8, TailT, FUSE_H64_ROT>);
                    s_carve_dv2_68 = true;
                }
                const int n_t      = (T + 5) / 6;
                const int n_hq_grp = (gqa + 7) / 8;
                dim3 grid(n_t * n_hq_grp, Hkv, 1);
                qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 6, 8, TailT, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                    static_cast<const int32_t*>(nullptr), 0,
                    gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots, 1);
                return;
            }
        }

        // High-throughput 256T G=4 Multi-Query TC fallback (128 <= T < 256 or gqa < 8)
        if (T >= 128) {
            const int n_t = (T + 3) / 4;
            if (gqa == 12) {
                static bool s_carve_mq12 = false;
                if (!s_carve_mq12) {
                    qsa_k4v4_detail::set_qsa_max_smem_carveout(
                        qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 12, TailT, FUSE_H64_ROT>);
                    s_carve_mq12 = true;
                }
                dim3 grid(n_t, Hkv, 1);
                qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 12, TailT, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                    static_cast<const int32_t*>(nullptr), 0,
                    gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
                return;
            } else if (gqa >= 8) {
                static bool s_carve_mq8 = false;
                if (!s_carve_mq8) {
                    qsa_k4v4_detail::set_qsa_max_smem_carveout(
                        qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 8, TailT, FUSE_H64_ROT>);
                    s_carve_mq8 = true;
                }
                const int n_hq_grp = (gqa + 7) / 8;
                dim3 grid(n_t * n_hq_grp, Hkv, 1);
                qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 8, TailT, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                    static_cast<const int32_t*>(nullptr), 0,
                    gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
                return;
            } else {
                static bool s_carve_mq4 = false;
                if (!s_carve_mq4) {
                    qsa_k4v4_detail::set_qsa_max_smem_carveout(
                        qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 4, TailT, FUSE_H64_ROT>);
                    s_carve_mq4 = true;
                }
                const int n_hq_grp = (gqa + 3) / 4;
                dim3 grid(n_t * n_hq_grp, Hkv, 1);
                qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 4, TailT, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                    static_cast<const int32_t*>(nullptr), 0,
                    gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
                return;
            }
        }

        if (gqa == 12) {
            constexpr int kBMQ = 5;
            constexpr int kHQT = 12;
            static bool s_carve_d12 = false;
            if (!s_carve_d12) {
                qsa_k4v4_detail::set_qsa_max_smem_carveout(
                    qsa_k4v4_tail_dense_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT>);
                s_carve_d12 = true;
            }
            dim3 grid((T + kBMQ - 1) / kBMQ, Hkv, 1);
            qsa_k4v4_tail_dense_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<grid, 128, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
        } else if (gqa >= 8) {
            constexpr int kBMQ = 8;
            constexpr int kHQT = 8;
            static bool s_carve_d8 = false;
            if (!s_carve_d8) {
                qsa_k4v4_detail::set_qsa_max_smem_carveout(
                    qsa_k4v4_tail_dense_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT>);
                s_carve_d8 = true;
            }
            dim3 grid((T + kBMQ - 1) / kBMQ, Hkv, (gqa + kHQT - 1) / kHQT);
            qsa_k4v4_tail_dense_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<grid, 128, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
        } else {
            constexpr int kBMQ = 16;
            constexpr int kHQT = 4;
            static bool s_carve_d4 = false;
            if (!s_carve_d4) {
                qsa_k4v4_detail::set_qsa_max_smem_carveout(
                    qsa_k4v4_tail_dense_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT>);
                s_carve_d4 = true;
            }
            dim3 grid((T + kBMQ - 1) / kBMQ, Hkv, (gqa + kHQT - 1) / kHQT);
            qsa_k4v4_tail_dense_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<grid, 128, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, blk_phys_slots);
        }
    }
}

// ----------------------------------------------------------------------------
// Public Launcher 2: Sparse Top-K Rolling-Tail Tensor-Core Prefill
//   - Supports per-token `sparse_blocks[T, n_sparse_blocks]` (`idx_group=1`, Flash-Next default!)
//     AND optional grouped `idx_group=2` (for gqa=8 Qwen4!)
//   - T >= 128: High-throughput 256T G=4 Multi-Query Union+Mask TC (up to 4x less L2 KV traffic!)
//   - T <= 72: Blackwell DSMEM Cluster-Split-KV (`C in {2,4,8}`, ZERO workspace!)
// ----------------------------------------------------------------------------
template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_k4v4_tail_sparse_prefill_tc(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k4v4,
    const float* KV_pages_sc,
    const RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks,
    int n_sparse_blocks,
    const __nv_bfloat16* gate,
    int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    cudaStream_t stream = nullptr,
    int idx_group = 1,
    const int32_t* blk_phys_slots = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0) return;
    if (sparse_blocks == nullptr || n_sparse_blocks <= 0) {
        launch_qsa_k4v4_tail_prefill_tc<D, TailT, FUSE_H64_ROT>(
            Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, stream, blk_phys_slots);
        return;
    }
    if constexpr (D != 256) {
        (void)idx_group; (void)blk_phys_slots;
        launch_qsa_k4v4_tail_prefill<D, TailT, FUSE_H64_ROT>(
            Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, stream);
        return;
    } else {
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int gqa     = Hq / Hkv;

        // Track D3b Direct Linear UVA Sparse TC Prefill (`page_table == nullptr && blk_phys_slots == nullptr`):
        // Full Blackwell Tensor Core `mma.s8.m16n8k32` directly over linear Host-RAM UVA `[max_blocks, Hkv, 1024 B]`!
        // For bulk prefill (`T >= 128`, `gqa >= 8`), dispatch 2-CTA/SM `mq_v2` (`G=4` Union+Mask sharing KV blocks across
        // 4 adjacent queries -> ~2.5-3.5x lower PCIe UVA traffic vs `G=1`!) with coalesced `__ldg` (0 `cp.async` on UVA).
        if (page_table == nullptr && blk_phys_slots == nullptr) {
            if (T >= 128 && gqa == 12) {
                static bool s_carve_uva_12 = false;
                if (!s_carve_uva_12) {
                    qsa_k4v4_detail::set_qsa_max_smem_carveout(
                        qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4, 12, TailT, FUSE_H64_ROT, true>);
                    s_carve_uva_12 = true;
                }
                const int eff_ig_arg = (idx_group >= 1) ? idx_group : 1;
                dim3 grid((T + 3) / 4, Hkv, 1);
                qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4, 12, TailT, FUSE_H64_ROT, true><<<grid, 256, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots, eff_ig_arg);
                return;
            } else if (T >= 128 && gqa >= 8) {
                static bool s_carve_uva_8 = false;
                if (!s_carve_uva_8) {
                    qsa_k4v4_detail::set_qsa_max_smem_carveout(
                        qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4, 8, TailT, FUSE_H64_ROT, true>);
                    s_carve_uva_8 = true;
                }
                const int eff_ig_arg = (idx_group >= 1) ? idx_group : 1;
                const int n_hq_grp   = (gqa + 7) / 8;
                dim3 grid(((T + 3) / 4) * n_hq_grp, Hkv, 1);
                qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4, 8, TailT, FUSE_H64_ROT, true><<<grid, 256, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots, eff_ig_arg);
                return;
            }
            static bool s_carve_uva = false;
            if (!s_carve_uva) {
                qsa_k4v4_detail::set_qsa_max_smem_carveout(
                    qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 1, 16, TailT, FUSE_H64_ROT, false, true>);
                s_carve_uva = true;
            }
            const int n_hq_grp = (gqa + 15) / 16;
            dim3 grid(T * n_hq_grp, Hkv, 1);
            qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 1, 16, TailT, FUSE_H64_ROT, false, true><<<grid, 128, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                T, Hq, Hkv, scale, blk_phys_slots);
            return;
        }

        // Wave F2 Supercharged 2-CTA/SM mq_v2 Sparse TC path (T >= 256):
        //   - Fused LDS.128 V4 unpack + 16-lane Softmax + Token-0 Direct Seed + q0-partition + rg-skip!
        //   - 1.21x-1.45x over Wave F1 mq4 across 1.0x/1.3x/1.8x/worst-div (0 B spills, <=48 KB SMEM, 2 CTAs/SM!)
        if (T >= 256) {
            const int eff_ig_arg = (idx_group >= 1) ? idx_group : 1;
            if (gqa == 12) {
                static bool s_carve_sv2_12 = false;
                if (!s_carve_sv2_12) {
                    qsa_k4v4_detail::set_qsa_max_smem_carveout(
                        qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4, 12, TailT, FUSE_H64_ROT>);
                    s_carve_sv2_12 = true;
                }
                dim3 grid((T + 3) / 4, Hkv, 1);
                qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4, 12, TailT, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots, eff_ig_arg);
                return;
            } else if (gqa >= 8) {
                const int n_hq_grp = (gqa + 7) / 8;
                if (eff_ig_arg >= 6) {
                    static bool s_carve_sv2_68 = false;
                    if (!s_carve_sv2_68) {
                        qsa_k4v4_detail::set_qsa_max_smem_carveout(
                            qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 6, 8, TailT, FUSE_H64_ROT>);
                        s_carve_sv2_68 = true;
                    }
                    const int n_t = (T + 5) / 6;
                    dim3 grid(n_t * n_hq_grp, Hkv, 1);
                    qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 6, 8, TailT, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                        Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                        T, Hq, Hkv, scale, blk_phys_slots, eff_ig_arg);
                    return;
                } else {
                    static bool s_carve_sv2_48 = false;
                    if (!s_carve_sv2_48) {
                        qsa_k4v4_detail::set_qsa_max_smem_carveout(
                            qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4, 8, TailT, FUSE_H64_ROT>);
                        s_carve_sv2_48 = true;
                    }
                    const int n_t = (T + 3) / 4;
                    dim3 grid(n_t * n_hq_grp, Hkv, 1);
                    qsa_k4v4_tail_mq_v2_prefill_tc_kernel<D, 4, 8, TailT, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                        Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                        sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                        T, Hq, Hkv, scale, blk_phys_slots, eff_ig_arg);
                    return;
                }
            }
        }

        // High-throughput 256T G=4 Multi-Query Union+Mask TC fallback (128 <= T < 256 or gqa < 8)!
        if (T >= 128 && idx_group == 1) {
            const int n_t = (T + 3) / 4;
            if (gqa == 12) {
                static bool s_carve_smq12 = false;
                if (!s_carve_smq12) {
                    qsa_k4v4_detail::set_qsa_max_smem_carveout(
                        qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 12, TailT, FUSE_H64_ROT>);
                    s_carve_smq12 = true;
                }
                dim3 grid(n_t, Hkv, 1);
                qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 12, TailT, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots);
                return;
            } else if (gqa >= 8) {
                static bool s_carve_smq8 = false;
                if (!s_carve_smq8) {
                    qsa_k4v4_detail::set_qsa_max_smem_carveout(
                        qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 8, TailT, FUSE_H64_ROT>);
                    s_carve_smq8 = true;
                }
                const int n_hq_grp = (gqa + 7) / 8;
                dim3 grid(n_t * n_hq_grp, Hkv, 1);
                qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 8, TailT, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots);
                return;
            } else {
                static bool s_carve_smq4 = false;
                if (!s_carve_smq4) {
                    qsa_k4v4_detail::set_qsa_max_smem_carveout(
                        qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 4, TailT, FUSE_H64_ROT>);
                    s_carve_smq4 = true;
                }
                const int n_hq_grp = (gqa + 3) / 4;
                dim3 grid(n_t * n_hq_grp, Hkv, 1);
                qsa_k4v4_tail_mq4_prefill_tc_kernel<D, 4, 4, TailT, FUSE_H64_ROT><<<grid, 256, 0, stream>>>(
                    Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                    sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                    T, Hq, Hkv, scale, blk_phys_slots);
                return;
            }
        }

        // Optional G=2, HQ_TILE=8 grouped-indexer fast path (16/16 rows filled for gqa=8!)
        if (idx_group == 2 && (gqa <= 8 || (gqa % 8) == 0) && T >= 64) {
            static bool s_carve_g2 = false;
            if (!s_carve_g2) {
                qsa_k4v4_detail::set_qsa_max_smem_carveout(
                    qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 2, 8, TailT, FUSE_H64_ROT, false>);
                s_carve_g2 = true;
            }
            const int n_t      = (T + 1) / 2;
            const int n_hq_grp = (gqa + 7) / 8;
            dim3 grid(n_t * n_hq_grp, Hkv, 1);
            qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 2, 8, TailT, FUSE_H64_ROT, false><<<grid, 128, 0, stream>>>(
                Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                T, Hq, Hkv, scale, blk_phys_slots);
            return;
        }

        // Default G=1, HQ_TILE=16: single CTA owns ALL 12 Flash-Next heads or ALL 8 Qwen4 heads!
        const int n_hq_grp  = (gqa + 15) / 16;
        const int base_ctas = T * Hkv * n_hq_grp;

        // Short-suffix Warm Prefill (T = 1..72): Blackwell DSMEM Cluster-Split-KV (ZERO workspace!)
        if (base_ctas <= 144 && qsa_k4v4_detail::qsa_sm90_cluster_supported()) {
            static bool s_carve_cl = false;
            if (!s_carve_cl) {
                qsa_k4v4_detail::set_qsa_max_smem_carveout(
                    qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 1, 16, TailT, FUSE_H64_ROT, true>);
                s_carve_cl = true;
            }
            const int cluster_x = (base_ctas <= 24) ? 8 : ((base_ctas <= 72) ? 4 : 2);
            dim3 grid(T * n_hq_grp * cluster_x, Hkv, 1);
            const cudaError_t err = qsa_k4v4_detail::launch_qsa_cluster_kernel(
                cluster_x, grid, dim3(128), 0, stream,
                qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 1, 16, TailT, FUSE_H64_ROT, true>,
                Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
                sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
                T, Hq, Hkv, scale, blk_phys_slots);
            if (err == cudaSuccess) return;
        }

        static bool s_carve_g1 = false;
        if (!s_carve_g1) {
            qsa_k4v4_detail::set_qsa_max_smem_carveout(
                qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 1, 16, TailT, FUSE_H64_ROT, false>);
            s_carve_g1 = true;
        }
        dim3 grid(T * n_hq_grp, Hkv, 1);
        qsa_k4v4_tail_sparse_prefill_tc_kernel<D, 1, 16, TailT, FUSE_H64_ROT, false><<<grid, 128, 0, stream>>>(
            Q, KV_pages_k4v4, KV_pages_sc, tail, page_table, pos_ids,
            sparse_blocks, n_sparse_blocks, gate, gate_row_stride, Y,
            T, Hq, Hkv, scale, blk_phys_slots);
    }
}

} // namespace qsa_k4v4

} // namespace optc::kernels
