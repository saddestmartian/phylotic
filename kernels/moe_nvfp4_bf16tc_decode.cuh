#pragma once
// Wave B (Lever 1): Blackwell Native (`sm_120a`) BF16-Activation Tensor-Core MoE Decode Kernel
//
// Targets T = 1..8 (primary T = 2..8), K <= 8, E <= 256 (Qwen4-35B-A3B: E=256, H=2048, I=512;
// also supports Flash-Next-125B: H=2560, I=640).
//
// Architecture (3-kernel, 100% CUDA-Graph capture safe, ZERO CSR sort, ZERO OutSlots HBM traffic,
// ZERO activation quantization error):
//   Kernel 0 (`moe_bf16tc_router_worklist_kernel`):
//     128-CTA single-launch fused turnstile BF16 `m16n8k16` router GEMM + optional `W_sh_gate` dot
//     + exact `optc` softmax/top-K/renorm + 64-bit `__ballot_sync` unique-expert worklist builder.
//   Kernel 1 (`moe_bf16tc_gu_swiglu_kernel`):
//     Exact BF16 activations `X[T, H]` x NVFP4 (`E2M1 * UE4M3(g16) -> BF16x2` bit-exact via
//     Blackwell `cvt.rn.bf16x2.e2m1x2`) `m16n8k16` Gate+Up in a single 16-row tile (rows 0..7 = Wg,
//     rows 8..15 = Wu -> zero shuffle for SwiGLU!), writing `Mid_bf16[(tok*8 + k), I]`.
//   Kernel 2 (`moe_bf16tc_down_combine_hc_kernel`):
//     128-CTA (H/16) x 512T (4 column groups x 4 experts in flight, ping-pong SMEM reduction)
//     exact BF16 `Mid` x NVFP4 `Wd` `m16n8k16` Down + deterministic weighted combine in SMEM
//     `ybuf[MAX_T][8][18]` + fused `shared_expert_gate` + 4-stream HC writeback into `X_hc4[T, 4, H]`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include "ptx_cache_hints.cuh"
#include "optc/tier_c_codesign.hpp"

namespace optc::kernels {

static constexpr int kMoeBf16TcMaxT         = 16;
static constexpr int kMoeBf16TcMaxK         = 8;
static constexpr int kMoeBf16TcMaxSlots     = kMoeBf16TcMaxT * kMoeBf16TcMaxK; // 128
static constexpr int kMoeBf16TcMaxRouterE   = 256;
static constexpr int kMoeBf16TcMaxRouterSK  = 16;
static constexpr int kMoeBf16TcMaxDownH     = 4096;
static constexpr int kMoeBf16TcMaxDownTiles = kMoeBf16TcMaxDownH / 16;         // 256

// Self-contained GPU workspace (~900 KB for E=256, I=512; L2-resident on RTX 5090).
// 100% CUDA-Graph capture safe (fixed pointers, zero dynamic allocations, self-resetting counters).
struct MoeBf16TcWorkspace {
    float*         logits_partials  = nullptr; // [kMoeBf16TcMaxT * kMoeBf16TcMaxRouterSK * E] FP32
    float*         sh_gate_partials = nullptr; // [kMoeBf16TcMaxRouterSK * kMoeBf16TcMaxT] FP32
    float*         sh_gate          = nullptr; // [kMoeBf16TcMaxT] FP32
    uint32_t*      router_done_ctr  = nullptr; // [1] zero-init once, self-resetting turnstile (legacy)
    int32_t*       d_u_active       = nullptr; // [1] unique active expert count U <= T*K <= 128
    int32_t*       unique_exp       = nullptr; // [128] unique expert ids [0..U-1]
    uint32_t*      slot_mask_lo     = nullptr; // [128] bits 0..31:   tokens  0..3  x ranks 0..7
    uint32_t*      slot_mask_hi     = nullptr; // [128] bits 32..63:  tokens  4..7  x ranks 0..7
    uint32_t*      slot_mask_w2     = nullptr; // [128] bits 64..95:  tokens  8..11 x ranks 0..7
    uint32_t*      slot_mask_w3     = nullptr; // [128] bits 96..127: tokens 12..15 x ranks 0..7
    float*         tok_weights      = nullptr; // [128] padded [16, 8] weights at tok*8 + k
    __nv_bfloat16* mid_bf16         = nullptr; // [128, I] BF16 SwiGLU intermediates
    float*         down_partials    = nullptr; // [kMoeBf16TcMaxDownTiles * 2 * kMoeBf16TcMaxT * 16] FP32 (D1c Split-U)
    uint32_t*      down_tile_done   = nullptr; // [kMoeBf16TcMaxDownTiles] zero-init once, self-resetting per-tile turnstile

    bool valid() const noexcept {
        return logits_partials != nullptr && sh_gate_partials != nullptr &&
               sh_gate != nullptr && router_done_ctr != nullptr &&
               d_u_active != nullptr && unique_exp != nullptr &&
               slot_mask_lo != nullptr && slot_mask_hi != nullptr &&
               slot_mask_w2 != nullptr && slot_mask_w3 != nullptr &&
               tok_weights != nullptr && mid_bf16 != nullptr &&
               down_partials != nullptr && down_tile_done != nullptr;
    }
};

namespace moe_bf16tc_detail {

inline constexpr size_t align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

__device__ __forceinline__ uint4 ldg_stream_na_256b_u4(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint16_t ldg_stream_na_u16(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(ptr), "l"(pol));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];"
                 : "=h"(v) : "l"(ptr));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint16_t*>(ptr);
#endif
}

__device__ __forceinline__ uint4 ld_global_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 ld_cg_f4(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ void unpack_bf16x8_f32(const uint4 raw, float (&f)[8]) {
    f[0] = __uint_as_float(raw.x << 16);
    f[1] = __uint_as_float(raw.x & 0xFFFF0000u);
    f[2] = __uint_as_float(raw.y << 16);
    f[3] = __uint_as_float(raw.y & 0xFFFF0000u);
    f[4] = __uint_as_float(raw.z << 16);
    f[5] = __uint_as_float(raw.z & 0xFFFF0000u);
    f[6] = __uint_as_float(raw.w << 16);
    f[7] = __uint_as_float(raw.w & 0xFFFF0000u);
}

__device__ __forceinline__ float dot_bf16x8_u4_f32(const uint4 xraw, const float (&w)[8], float acc) {
    acc = fmaf(__uint_as_float(xraw.x << 16),         w[0], acc);
    acc = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), w[1], acc);
    acc = fmaf(__uint_as_float(xraw.y << 16),         w[2], acc);
    acc = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), w[3], acc);
    acc = fmaf(__uint_as_float(xraw.z << 16),         w[4], acc);
    acc = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), w[5], acc);
    acc = fmaf(__uint_as_float(xraw.w << 16),         w[6], acc);
    acc = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), w[7], acc);
    return acc;
}

struct ChunkNvfp4 {
    uint4    q; // 32 E2M1 nibbles (even element in low nibble, odd in high nibble)
    uint16_t s; // 2 UE4M3 block scales (16 elements each)
};

struct FragNvfp4 {
    ChunkNvfp4 r0;    // MMA rows 0..7 (g)
    ChunkNvfp4 r1;    // MMA rows 8..15 (g + 8)
    uint32_t   x[16]; // 32 BF16 activations for token g
};

__device__ __forceinline__ ChunkNvfp4 load_nvfp4_chunk(
    const uint8_t* codes, const uint8_t* scales, int c, uint64_t pol
) {
    ChunkNvfp4 ch;
    ch.q = ldg_stream_na_256b_u4(codes + static_cast<size_t>(c) * 16, pol);
    ch.s = ldg_stream_na_u16(scales + static_cast<size_t>(c) * 2, pol);
    return ch;
}

__device__ __forceinline__ void load_x_chunk(
    FragNvfp4& f, const __nv_bfloat16* xrow, int c
) {
    if (xrow != nullptr) {
        const uint8_t* xp = reinterpret_cast<const uint8_t*>(xrow + c * 32);
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = ld_global_u4(xp + v * 16);
            f.x[4 * v + 0] = q.x;
            f.x[4 * v + 1] = q.y;
            f.x[4 * v + 2] = q.z;
            f.x[4 * v + 3] = q.w;
        }
    } else {
        #pragma unroll
        for (int v = 0; v < 16; ++v) f.x[v] = 0u;
    }
}

// Native Blackwell `sm_120a` (`__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000`) uses hardware
// `cvt.rn.bf16x2.e2m1x2` (1x F2FP.BF16.E2M1 + 1x HMUL2.BF16 per pair).
// Generic virtual PTX (`compute_120` pass without family suffix) uses official `<cuda_fp4.h>` fallback.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define OPTC_BF16TC_USE_NATIVE_E2M1 1
#else
#define OPTC_BF16TC_USE_NATIVE_E2M1 0
#endif

__device__ __forceinline__ void bf16x2_from_e2m1x4(uint32_t w, uint32_t (&b)[4]) {
#if OPTC_BF16TC_USE_NATIVE_E2M1
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
        : "r"(w));
#else
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h2 = __half2(__nv_cvt_fp4x2_to_halfraw2(
            static_cast<__nv_fp4x2_storage_t>((w >> (i * 8)) & 0xFFu), __NV_E2M1));
        const float2 f2 = __half22float2(h2);
        const __nv_bfloat162 bf2 = __floats2bfloat162_rn(f2.x, f2.y);
        b[i] = *reinterpret_cast<const uint32_t*>(&bf2);
    }
#endif
}

__device__ __forceinline__ __half2 decode_e4m3x2_to_h2(uint16_t s16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_u32) : "h"(s16));
    return *reinterpret_cast<const __half2*>(&h2_u32);
#else
    (void)s16;
    return __float2half2_rn(0.0f);
#endif
}

__device__ __forceinline__ void mma_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Streams 4 words (32 elements) through native Blackwell E2M1*UE4M3 -> BF16x2 (0-ULP exact!)
// and 8x m16n8k16 MMA, keeping only 8 temporary weight regs live (zero spills!).
__device__ __forceinline__ void mma_frag_nvfp4_bf16(const FragNvfp4& f, float (&d)[4]) {
    const float2 sf0 = __half22float2(decode_e4m3x2_to_h2(f.r0.s));
    const float2 sf1 = __half22float2(decode_e4m3x2_to_h2(f.r1.s));
    const __nv_bfloat162 s0_lo = __float2bfloat162_rn(sf0.x);
    const __nv_bfloat162 s0_hi = __float2bfloat162_rn(sf0.y);
    const __nv_bfloat162 s1_lo = __float2bfloat162_rn(sf1.x);
    const __nv_bfloat162 s1_hi = __float2bfloat162_rn(sf1.y);
    const uint32_t w0[4] = {f.r0.q.x, f.r0.q.y, f.r0.q.z, f.r0.q.w};
    const uint32_t w1[4] = {f.r1.q.x, f.r1.q.y, f.r1.q.z, f.r1.q.w};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        bf16x2_from_e2m1x4(w0[w], a);
        bf16x2_from_e2m1x4(w1[w], b);
        const __nv_bfloat162 sc0 = (w < 2) ? s0_lo : s0_hi;
        const __nv_bfloat162 sc1 = (w < 2) ? s1_lo : s1_hi;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const __nv_bfloat162 ca = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a[i]), sc0);
            const __nv_bfloat162 cb = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b[i]), sc1);
            a[i] = *reinterpret_cast<const uint32_t*>(&ca);
            b[i] = *reinterpret_cast<const uint32_t*>(&cb);
#else
            (void)sc0; (void)sc1;
#endif
        }
        mma_bf16(d, a[0], b[0], a[1], b[1], f.x[4 * w + 0], f.x[4 * w + 1]);
        mma_bf16(d, a[2], b[2], a[3], b[3], f.x[4 * w + 2], f.x[4 * w + 3]);
    }
}

// Bank-conflict-free involutive XOR swizzle for uint4 SMEM tile X_sh[8][64] (8 tokens x 512 BF16).
// Guarantees 0 bank conflicts on both 32-lane coalesced warp stores (fixed tok, lane=0..31)
// and quarter-warp MMA loads (g in {2q, 2q+1}, tl=0..3, idx4 = 16*kw + 4*tl + w).
__device__ __forceinline__ int swiz_x_idx4(int tok, int idx4) {
    return idx4 ^ ((idx4 >> 3) & 1) ^ ((tok & 1) << 1);
}

// Same 0-ULP Blackwell E2M1*UE4M3 -> BF16x2 + 8x m16n8k16 MMA as mma_frag_nvfp4_bf16,
// reading BF16 activations directly from bank-conflict-free SMEM X_sh[8][64] (saves 16-32 regs!).
__device__ __forceinline__ void mma_chunk_nvfp4_smem_x(
    const ChunkNvfp4& r0,
    const ChunkNvfp4& r1,
    const uint4 (&x_tile)[8][64],
    int g,
    int c_local,
    float (&d)[4]
) {
    const float2 sf0 = __half22float2(decode_e4m3x2_to_h2(r0.s));
    const float2 sf1 = __half22float2(decode_e4m3x2_to_h2(r1.s));
    const __nv_bfloat162 s0_lo = __float2bfloat162_rn(sf0.x);
    const __nv_bfloat162 s0_hi = __float2bfloat162_rn(sf0.y);
    const __nv_bfloat162 s1_lo = __float2bfloat162_rn(sf1.x);
    const __nv_bfloat162 s1_hi = __float2bfloat162_rn(sf1.y);
    const uint32_t w0[4] = {r0.q.x, r0.q.y, r0.q.z, r0.q.w};
    const uint32_t w1[4] = {r1.q.x, r1.q.y, r1.q.z, r1.q.w};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint4 xq = x_tile[g][swiz_x_idx4(g, c_local * 4 + w)];
        uint32_t a[4], b[4];
        bf16x2_from_e2m1x4(w0[w], a);
        bf16x2_from_e2m1x4(w1[w], b);
        const __nv_bfloat162 sc0 = (w < 2) ? s0_lo : s0_hi;
        const __nv_bfloat162 sc1 = (w < 2) ? s1_lo : s1_hi;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const __nv_bfloat162 ca = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a[i]), sc0);
            const __nv_bfloat162 cb = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b[i]), sc1);
            a[i] = *reinterpret_cast<const uint32_t*>(&ca);
            b[i] = *reinterpret_cast<const uint32_t*>(&cb);
#else
            (void)sc0; (void)sc1;
#endif
        }
        mma_bf16(d, a[0], b[0], a[1], b[1], xq.x, xq.y);
        mma_bf16(d, a[2], b[2], a[3], b[3], xq.z, xq.w);
    }
}

// Streams 4 words (32 elements) through native Blackwell E2M1*UE4M3 -> BF16x2 (0-ULP exact!)
// loading L1/L2-hot BF16 activations on-the-fly per word (saves 28+ regs vs double-buffered FragNvfp4.x!)
// and reusing decoded weights across BOTH N_TILES=1 (tokens 0..7) and N_TILES=2 (tokens 0..15)!
template <int N_TILES>
__device__ __forceinline__ void mma_chunk_nvfp4_stream_x(
    const ChunkNvfp4& r0,
    const ChunkNvfp4& r1,
    const __nv_bfloat16* xrow0,
    const __nv_bfloat16* xrow1,
    int c,
    bool has_lo,
    bool has_hi,
    float (&d0)[4],
    float (&d1)[4]
) {
    const float2 sf0 = __half22float2(decode_e4m3x2_to_h2(r0.s));
    const float2 sf1 = __half22float2(decode_e4m3x2_to_h2(r1.s));
    const __nv_bfloat162 s0_lo = __float2bfloat162_rn(sf0.x);
    const __nv_bfloat162 s0_hi = __float2bfloat162_rn(sf0.y);
    const __nv_bfloat162 s1_lo = __float2bfloat162_rn(sf1.x);
    const __nv_bfloat162 s1_hi = __float2bfloat162_rn(sf1.y);
    const uint32_t w0[4] = {r0.q.x, r0.q.y, r0.q.z, r0.q.w};
    const uint32_t w1[4] = {r1.q.x, r1.q.y, r1.q.z, r1.q.w};
    const int k_base = c * 32;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        bf16x2_from_e2m1x4(w0[w], a);
        bf16x2_from_e2m1x4(w1[w], b);
        const __nv_bfloat162 sc0 = (w < 2) ? s0_lo : s0_hi;
        const __nv_bfloat162 sc1 = (w < 2) ? s1_lo : s1_hi;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const __nv_bfloat162 ca = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a[i]), sc0);
            const __nv_bfloat162 cb = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b[i]), sc1);
            a[i] = *reinterpret_cast<const uint32_t*>(&ca);
            b[i] = *reinterpret_cast<const uint32_t*>(&cb);
#else
            (void)sc0; (void)sc1;
#endif
        }
        if (has_lo) {
            const uint4 xq0 = (xrow0 != nullptr) ? ld_global_u4(xrow0 + k_base + w * 8) : make_uint4(0u, 0u, 0u, 0u);
            mma_bf16(d0, a[0], b[0], a[1], b[1], xq0.x, xq0.y);
            mma_bf16(d0, a[2], b[2], a[3], b[3], xq0.z, xq0.w);
        }
        if constexpr (N_TILES == 2) {
            if (has_hi) {
                const uint4 xq1 = (xrow1 != nullptr) ? ld_global_u4(xrow1 + k_base + w * 8) : make_uint4(0u, 0u, 0u, 0u);
                mma_bf16(d1, a[0], b[0], a[1], b[1], xq1.x, xq1.y);
                mma_bf16(d1, a[2], b[2], a[3], b[3], xq1.z, xq1.w);
            }
        } else {
            (void)xrow1; (void)has_hi; (void)d1;
        }
    }
}

__device__ __forceinline__ uint32_t warp_redux_max_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t res;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(res) : "r"(v));
    return res;
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t ov = __shfl_xor_sync(0xffffffffu, v, o);
        if (ov > v) v = ov;
    }
    return v;
#endif
}

__device__ __forceinline__ uint32_t warp_redux_min_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t res;
    asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(res) : "r"(v));
    return res;
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t ov = __shfl_xor_sync(0xffffffffu, v, o);
        if (ov < v) v = ov;
    }
    return v;
#endif
}

__device__ __forceinline__ void cp_async_cg_16_evict_256b(
    void* smem_ptr, const void* gmem_ptr, uint64_t pol
) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
        :: "r"(saddr), "l"(gmem_ptr), "l"(pol) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
        :: "r"(saddr), "l"(gmem_ptr) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_ca_16_zfill(
    void* smem_ptr, const void* gmem_ptr, int src_bytes
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(saddr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    if (src_bytes == 16) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_group_0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// ============================================================================
// Wave Q1 Blackwell sm_120a PTX Helpers (LDG.256, L1-cached X, fns.b32)
// ============================================================================
__device__ __forceinline__ uint4 q1_ld_global_ca_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

struct Chunk256 {
    uint4 lo; // bytes 0..15  (32 E2M1 nibbles)
    uint4 hi; // bytes 16..31 (32 E2M1 nibbles)
};

// Native Blackwell sm_120a 256-bit (32B/lane -> 128B/row across tl=0..3) streaming load with L2::evict_first
__device__ __forceinline__ Chunk256 q1_ldg_stream_256b(const void* ptr, uint64_t pol) {
    Chunk256 out;
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    (void)pol;
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3)
                 : "l"(ptr));
    out.lo.x = static_cast<uint32_t>(r0);
    out.lo.y = static_cast<uint32_t>(r0 >> 32);
    out.lo.z = static_cast<uint32_t>(r1);
    out.lo.w = static_cast<uint32_t>(r1 >> 32);
    out.hi.x = static_cast<uint32_t>(r2);
    out.hi.y = static_cast<uint32_t>(r2 >> 32);
    out.hi.z = static_cast<uint32_t>(r3);
    out.hi.w = static_cast<uint32_t>(r3 >> 32);
#else
    const auto* p = static_cast<const uint8_t*>(ptr);
    out.lo = ldg_stream_na_256b_u4(p, pol);
    out.hi = ldg_stream_na_256b_u4(p + 16, pol);
#endif
    return out;
}

// 1-instruction PTX `fns.b32`: returns 0-based bit index of the (n+1)-th set bit in mask (or -1 if none).
__device__ __forceinline__ int q1_nth_set_bit(uint32_t mask, int n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    int pos;
    asm("fns.b32 %0, %1, 0, %2;\n" : "=r"(pos) : "r"(mask), "r"(n + 1));
    return pos;
#else
    uint32_t m = mask;
    for (int i = 0; i < n; ++i) {
        if (m == 0u) return -1;
        m &= (m - 1u);
    }
    return (m != 0u) ? (__ffs(static_cast<int>(m)) - 1) : -1;
#endif
}

__device__ __forceinline__ uint32_t q1_active_tok_mask(
    uint64_t mask_lo, uint64_t mask_hi, int T, int lane
) {
    uint32_t km = 0u;
    if (lane < T) {
        km = (lane < 8)
            ? (static_cast<uint32_t>(mask_lo >> (8 * lane)) & 0xFFu)
            : (static_cast<uint32_t>(mask_hi >> (8 * (lane - 8))) & 0xFFu);
    }
    return __ballot_sync(0xFFFFFFFFu, km != 0u);
}

// Streams 64 NVFP4 elements (Chunk256: 8 words) + 4 UE4M3 scales through exact BF16-MMA (`m16n8k16`)
__device__ __forceinline__ void q1_mma_chunk64_bf16(
    const Chunk256& r0,
    const Chunk256& r1,
    uint32_t s0_raw,
    uint32_t s1_raw,
    const __nv_bfloat16* xrow,
    int k_base,
    float (&d)[4]
) {
    const uint32_t w0[8] = {
        r0.lo.x, r0.lo.y, r0.lo.z, r0.lo.w,
        r0.hi.x, r0.hi.y, r0.hi.z, r0.hi.w
    };
    const uint32_t w1[8] = {
        r1.lo.x, r1.lo.y, r1.lo.z, r1.lo.w,
        r1.hi.x, r1.hi.y, r1.hi.z, r1.hi.w
    };
    const float2 f0_01 = __half22float2(decode_e4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu)));
    const float2 f0_23 = __half22float2(decode_e4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16)));
    const float2 f1_01 = __half22float2(decode_e4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu)));
    const float2 f1_23 = __half22float2(decode_e4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16)));
    const __nv_bfloat162 sc0[4] = {
        __float2bfloat162_rn(f0_01.x), __float2bfloat162_rn(f0_01.y),
        __float2bfloat162_rn(f0_23.x), __float2bfloat162_rn(f0_23.y)
    };
    const __nv_bfloat162 sc1[4] = {
        __float2bfloat162_rn(f1_01.x), __float2bfloat162_rn(f1_01.y),
        __float2bfloat162_rn(f1_23.x), __float2bfloat162_rn(f1_23.y)
    };
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint4 xq = (xrow != nullptr)
            ? q1_ld_global_ca_u4(xrow + k_base + w * 8)
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t a[4], b[4];
        bf16x2_from_e2m1x4(w0[w], a);
        bf16x2_from_e2m1x4(w1[w], b);
        const __nv_bfloat162 s0 = sc0[w >> 1];
        const __nv_bfloat162 s1 = sc1[w >> 1];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const __nv_bfloat162 ca = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a[i]), s0);
            const __nv_bfloat162 cb = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b[i]), s1);
            a[i] = *reinterpret_cast<const uint32_t*>(&ca);
            b[i] = *reinterpret_cast<const uint32_t*>(&cb);
#else
            (void)s0; (void)s1;
#endif
        }
        mma_bf16(d, a[0], b[0], a[1], b[1], xq.x, xq.y);
        mma_bf16(d, a[2], b[2], a[3], b[3], xq.z, xq.w);
    }
}

// ============================================================================
// Wave V2 Blackwell sm_120a PTX Helpers (L1-hot LDG.256 & L1-bypass u32 s1)
// ============================================================================
__device__ __forceinline__ Chunk256 v2_ldg_hot_256b(const void* ptr) {
    Chunk256 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    out.lo.x = static_cast<uint32_t>(r0);
    out.lo.y = static_cast<uint32_t>(r0 >> 32);
    out.lo.z = static_cast<uint32_t>(r1);
    out.lo.w = static_cast<uint32_t>(r1 >> 32);
    out.hi.x = static_cast<uint32_t>(r2);
    out.hi.y = static_cast<uint32_t>(r2 >> 32);
    out.hi.z = static_cast<uint32_t>(r3);
    out.hi.w = static_cast<uint32_t>(r3 >> 32);
#else
    const auto* p = static_cast<const uint8_t*>(ptr);
    out.lo = q1_ld_global_ca_u4(p);
    out.hi = q1_ld_global_ca_u4(p + 16);
#endif
    return out;
}

__device__ __forceinline__ uint32_t v2_ldg_stream_na_u32(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;\n"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n"
                 : "=r"(v) : "l"(ptr));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

} // namespace moe_bf16tc_detail

inline size_t moe_bf16tc_workspace_bytes(int E, int I) noexcept {
    using moe_bf16tc_detail::align256;
    size_t off = 0;
    off = align256(off + sizeof(float) * static_cast<size_t>(kMoeBf16TcMaxT) * kMoeBf16TcMaxRouterSK * E);
    off = align256(off + sizeof(float) * static_cast<size_t>(kMoeBf16TcMaxRouterSK) * kMoeBf16TcMaxT);
    off = align256(off + sizeof(float) * kMoeBf16TcMaxT);
    off = align256(off + sizeof(uint32_t));
    off = align256(off + sizeof(int32_t));
    off = align256(off + sizeof(int32_t) * kMoeBf16TcMaxSlots);
    off = align256(off + sizeof(uint32_t) * kMoeBf16TcMaxSlots);
    off = align256(off + sizeof(uint32_t) * kMoeBf16TcMaxSlots);
    off = align256(off + sizeof(uint32_t) * kMoeBf16TcMaxSlots);
    off = align256(off + sizeof(uint32_t) * kMoeBf16TcMaxSlots);
    off = align256(off + sizeof(float) * kMoeBf16TcMaxSlots);
    off = align256(off + sizeof(__nv_bfloat16) * static_cast<size_t>(kMoeBf16TcMaxSlots) * I);
    off = align256(off + sizeof(float) * static_cast<size_t>(kMoeBf16TcMaxDownTiles) * 2 * kMoeBf16TcMaxT * 16);
    off = align256(off + sizeof(uint32_t) * kMoeBf16TcMaxDownTiles);
    return off;
}

inline MoeBf16TcWorkspace make_moe_bf16tc_workspace(void* base, int E, int I) noexcept {
    using moe_bf16tc_detail::align256;
    auto* p = static_cast<uint8_t*>(base);
    MoeBf16TcWorkspace ws{};
    size_t off = 0;
    ws.logits_partials = reinterpret_cast<float*>(p + off);
    off = align256(off + sizeof(float) * static_cast<size_t>(kMoeBf16TcMaxT) * kMoeBf16TcMaxRouterSK * E);
    ws.sh_gate_partials = reinterpret_cast<float*>(p + off);
    off = align256(off + sizeof(float) * static_cast<size_t>(kMoeBf16TcMaxRouterSK) * kMoeBf16TcMaxT);
    ws.sh_gate = reinterpret_cast<float*>(p + off);
    off = align256(off + sizeof(float) * kMoeBf16TcMaxT);
    ws.router_done_ctr = reinterpret_cast<uint32_t*>(p + off);
    off = align256(off + sizeof(uint32_t));
    ws.d_u_active = reinterpret_cast<int32_t*>(p + off);
    off = align256(off + sizeof(int32_t));
    ws.unique_exp = reinterpret_cast<int32_t*>(p + off);
    off = align256(off + sizeof(int32_t) * kMoeBf16TcMaxSlots);
    ws.slot_mask_lo = reinterpret_cast<uint32_t*>(p + off);
    off = align256(off + sizeof(uint32_t) * kMoeBf16TcMaxSlots);
    ws.slot_mask_hi = reinterpret_cast<uint32_t*>(p + off);
    off = align256(off + sizeof(uint32_t) * kMoeBf16TcMaxSlots);
    ws.slot_mask_w2 = reinterpret_cast<uint32_t*>(p + off);
    off = align256(off + sizeof(uint32_t) * kMoeBf16TcMaxSlots);
    ws.slot_mask_w3 = reinterpret_cast<uint32_t*>(p + off);
    off = align256(off + sizeof(uint32_t) * kMoeBf16TcMaxSlots);
    ws.tok_weights = reinterpret_cast<float*>(p + off);
    off = align256(off + sizeof(float) * kMoeBf16TcMaxSlots);
    ws.mid_bf16 = reinterpret_cast<__nv_bfloat16*>(p + off);
    off = align256(off + sizeof(__nv_bfloat16) * static_cast<size_t>(kMoeBf16TcMaxSlots) * I);
    ws.down_partials = reinterpret_cast<float*>(p + off);
    off = align256(off + sizeof(float) * static_cast<size_t>(kMoeBf16TcMaxDownTiles) * 2 * kMoeBf16TcMaxT * 16);
    ws.down_tile_done = reinterpret_cast<uint32_t*>(p + off);
    return ws;
}

inline cudaError_t init_moe_bf16tc_workspace(
    const MoeBf16TcWorkspace& ws, cudaStream_t stream = nullptr
) {
    if (ws.router_done_ctr == nullptr || ws.down_tile_done == nullptr) return cudaErrorInvalidValue;
    cudaError_t err = cudaMemsetAsync(ws.router_done_ctr, 0, sizeof(uint32_t), stream);
    if (err != cudaSuccess) return err;
    return cudaMemsetAsync(ws.down_tile_done, 0, sizeof(uint32_t) * kMoeBf16TcMaxDownTiles, stream);
}

// ============================================================================
// Kernel 0-I2 (Wave I2): Single-Launch SK=1 Fused Router GEMM + W_sh_gate +
//   Coalesced L2-CG Softmax/Top-K (`redux.sync`) + O(1) Parallel Ballot Worklist
//   - Eliminates the second kernel launch barrier (~1.8 us) AND 8x SK partials traffic
//     (8 KB @ T=8 / 16 KB @ T=16 vs 64 KB / 128 KB in 2-kernel SK=8!).
//   - Grid: (E / E_PER_CTA) + (W_sh_gate != nullptr ? 1 : 0) CTAs, Block: 256T (8 warps).
//     * E_PER_CTA=2 (default): 128+1 CTAs = 0.76 wave on 170 SMs, 2x X register reuse,
//       1-pass H=2048 coalesced uint4 L1::no_allocate + L2::evict_first + L2::256B W_gate,
//       dedicated parallel CTA for W_sh_gate (zero imbalance!), 129 turnstile atomics.
//     * E_PER_CTA=1 (optional OPTC_MOE_ROUTER_DEC_I2_E1=1): 256+1 CTAs across all 170 SMs.
//   - Self-resetting turnstile on ws.router_done_ctr: 100% CUDA-Graph capture safe!
// ============================================================================
template <int MAX_T, int E_PER_CTA, bool H_IS_2048, bool PRUNE_EN = false>
__global__ __launch_bounds__(256, 4)
void moe_bf16tc_router_i2_kernel(
    const __nv_bfloat16* __restrict__ X,                // [T, H] BF16
    const __nv_bfloat16* __restrict__ W_gate,           // [E, H] BF16
    const __nv_bfloat16* __restrict__ W_sh_gate,        // [H] BF16 (nullable -> 1.0f)
    float*               __restrict__ logits_buf,       // [T, E] FP32 (reuses ws.logits_partials)
    float*               __restrict__ sh_gate_out,      // [16] FP32
    uint32_t*            __restrict__ router_done_ctr,  // [1] zero-init once, self-resetting
    int32_t*             __restrict__ d_u_active,       // [1]
    int32_t*             __restrict__ unique_exp,       // [MAX_T * 8]
    uint32_t*            __restrict__ slot_mask_lo,     // [MAX_T * 8]
    uint32_t*            __restrict__ slot_mask_hi,     // [MAX_T * 8]
    uint32_t*            __restrict__ slot_mask_w2,     // [128] (used when MAX_T == 16)
    uint32_t*            __restrict__ slot_mask_w3,     // [128] (used when MAX_T == 16)
    float*               __restrict__ tok_weights,      // [MAX_T * 8] padded [MAX_T, 8]
    int32_t*             __restrict__ raw_exp_out,      // optional [T * K]
    float*               __restrict__ raw_w_out,        // optional [T * K]
    int T, int H, int E, int K,
    float prune_topp = 1.0f, float prune_min_rel_w = 0.0f, int prune_min_k = 0
) {
    using namespace moe_bf16tc_detail;
    static_assert(MAX_T == 8 || MAX_T == 16, "MAX_T must be 8 or 16");
    static_assert(E_PER_CTA == 1 || E_PER_CTA == 2, "E_PER_CTA must be 1 or 2");

    constexpr int N_HALVES  = MAX_T / 8;
    constexpr int N_EM_WDS  = MAX_T / 4;
    constexpr int MAX_SLOTS = MAX_T * 8;

    const int b          = static_cast<int>(blockIdx.x);
    const int n_exp_ctas = E / E_PER_CTA;
    const int tid        = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp       = tid >> 5;                      // 0..7
    const int lane       = tid & 31;                      // 0..31

    union alignas(16) ShI2 {
        float red[E_PER_CTA][8][9]; // 288 B (E1) or 576 B (E2), stride 9 -> 0 bank conflicts
        struct {
            uint32_t em[N_EM_WDS][kMoeBf16TcMaxRouterE];  // 2 KB (T<=8) or 4 KB (T<=16)
            int32_t  slot_exp[MAX_SLOTS];                 // 256 B (T<=8) or 512 B (T<=16)
        } bal;
    };
    __shared__ alignas(16) ShI2 sh;
    __shared__ int sh_is_last;

    const uint64_t wpol = optc_l2_evict_first_policy();

    if (b < n_exp_ctas) {
        const int e0 = b * E_PER_CTA;
        const __nv_bfloat16* wrow0 = W_gate + static_cast<size_t>(e0) * H;
        const __nv_bfloat16* wrow1 = (E_PER_CTA == 2) ? (wrow0 + H) : nullptr;

        if constexpr (H_IS_2048) {
            const int col = tid * 8;
            float w0[8];
            unpack_bf16x8_f32(ldg_stream_na_256b_u4(wrow0 + col, wpol), w0);
            float w1[8];
            if constexpr (E_PER_CTA == 2) {
                unpack_bf16x8_f32(ldg_stream_na_256b_u4(wrow1 + col, wpol), w1);
            }

            #pragma unroll
            for (int half = 0; half < N_HALVES; ++half) {
                const int t_base = half * 8;
                const int nt = (t_base + 8 <= T) ? 8 : (T - t_base);
                if (nt > 0) {
                    if constexpr (N_HALVES > 1) {
                        if (half > 0) __syncthreads();
                    }
                    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t < nt) {
                            const uint4 xraw = ld_global_u4(X + static_cast<size_t>(t_base + t) * 2048 + col);
                            float xf[8];
                            unpack_bf16x8_f32(xraw, xf);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) acc0[t] = fmaf(xf[j], w0[j], acc0[t]);
                            if constexpr (E_PER_CTA == 2) {
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) acc1[t] = fmaf(xf[j], w1[j], acc1[t]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t < nt) {
                            float v0 = acc0[t];
                            #pragma unroll
                            for (int o = 16; o > 0; o >>= 1) v0 += __shfl_down_sync(0xffffffffu, v0, o);
                            if (lane == 0) sh.red[0][t][warp] = v0;
                            if constexpr (E_PER_CTA == 2) {
                                float v1 = acc1[t];
                                #pragma unroll
                                for (int o = 16; o > 0; o >>= 1) v1 += __shfl_down_sync(0xffffffffu, v1, o);
                                if (lane == 0) sh.red[1][t][warp] = v1;
                            }
                        }
                    }
                    __syncthreads();
                    if (tid < nt) {
                        const float s0 = ((sh.red[0][tid][0] + sh.red[0][tid][1]) +
                                          (sh.red[0][tid][2] + sh.red[0][tid][3])) +
                                         ((sh.red[0][tid][4] + sh.red[0][tid][5]) +
                                          (sh.red[0][tid][6] + sh.red[0][tid][7]));
                        if constexpr (E_PER_CTA == 2) {
                            const float s1 = ((sh.red[1][tid][0] + sh.red[1][tid][1]) +
                                              (sh.red[1][tid][2] + sh.red[1][tid][3])) +
                                             ((sh.red[1][tid][4] + sh.red[1][tid][5]) +
                                              (sh.red[1][tid][6] + sh.red[1][tid][7]));
                            *reinterpret_cast<float2*>(
                                logits_buf + static_cast<size_t>(t_base + tid) * E + e0) = make_float2(s0, s1);
                        } else {
                            logits_buf[static_cast<size_t>(t_base + tid) * E + e0] = s0;
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int half = 0; half < N_HALVES; ++half) {
                const int t_base = half * 8;
                const int nt = (t_base + 8 <= T) ? 8 : (T - t_base);
                if (nt > 0) {
                    if constexpr (N_HALVES > 1) {
                        if (half > 0) __syncthreads();
                    }
                    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll 1
                    for (int col = tid * 8; col < H; col += 2048) {
                        float w0[8];
                        unpack_bf16x8_f32(ldg_stream_na_256b_u4(wrow0 + col, wpol), w0);
                        float w1[8];
                        if constexpr (E_PER_CTA == 2) {
                            unpack_bf16x8_f32(ldg_stream_na_256b_u4(wrow1 + col, wpol), w1);
                        }
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            if (t < nt) {
                                const uint4 xraw = ld_global_u4(X + static_cast<size_t>(t_base + t) * H + col);
                                acc0[t] = dot_bf16x8_u4_f32(xraw, w0, acc0[t]);
                                if constexpr (E_PER_CTA == 2) {
                                    acc1[t] = dot_bf16x8_u4_f32(xraw, w1, acc1[t]);
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t < nt) {
                            float v0 = acc0[t];
                            #pragma unroll
                            for (int o = 16; o > 0; o >>= 1) v0 += __shfl_down_sync(0xffffffffu, v0, o);
                            if (lane == 0) sh.red[0][t][warp] = v0;
                            if constexpr (E_PER_CTA == 2) {
                                float v1 = acc1[t];
                                #pragma unroll
                                for (int o = 16; o > 0; o >>= 1) v1 += __shfl_down_sync(0xffffffffu, v1, o);
                                if (lane == 0) sh.red[1][t][warp] = v1;
                            }
                        }
                    }
                    __syncthreads();
                    if (tid < nt) {
                        const float s0 = ((sh.red[0][tid][0] + sh.red[0][tid][1]) +
                                          (sh.red[0][tid][2] + sh.red[0][tid][3])) +
                                         ((sh.red[0][tid][4] + sh.red[0][tid][5]) +
                                          (sh.red[0][tid][6] + sh.red[0][tid][7]));
                        if constexpr (E_PER_CTA == 2) {
                            const float s1 = ((sh.red[1][tid][0] + sh.red[1][tid][1]) +
                                              (sh.red[1][tid][2] + sh.red[1][tid][3])) +
                                             ((sh.red[1][tid][4] + sh.red[1][tid][5]) +
                                              (sh.red[1][tid][6] + sh.red[1][tid][7]));
                            *reinterpret_cast<float2*>(
                                logits_buf + static_cast<size_t>(t_base + tid) * E + e0) = make_float2(s0, s1);
                        } else {
                            logits_buf[static_cast<size_t>(t_base + tid) * E + e0] = s0;
                        }
                    }
                }
            }
        }
    } else if (W_sh_gate != nullptr) {
        // Dedicated parallel CTA for W_sh_gate dot + sigmoid (runs concurrently with expert CTAs!)
        if constexpr (H_IS_2048) {
            const int col = tid * 8;
            float wg[8];
            unpack_bf16x8_f32(ldg_stream_na_256b_u4(W_sh_gate + col, wpol), wg);
            #pragma unroll
            for (int half = 0; half < N_HALVES; ++half) {
                const int t_base = half * 8;
                const int nt = (t_base + 8 <= T) ? 8 : (T - t_base);
                if (nt > 0) {
                    if constexpr (N_HALVES > 1) {
                        if (half > 0) __syncthreads();
                    }
                    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t < nt) {
                            const uint4 xraw = ld_global_u4(X + static_cast<size_t>(t_base + t) * 2048 + col);
                            float xf[8];
                            unpack_bf16x8_f32(xraw, xf);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) acc[t] = fmaf(xf[j], wg[j], acc[t]);
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t < nt) {
                            float v = acc[t];
                            #pragma unroll
                            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                            if (lane == 0) sh.red[0][t][warp] = v;
                        }
                    }
                    __syncthreads();
                    if (tid < nt) {
                        const float sdot = ((sh.red[0][tid][0] + sh.red[0][tid][1]) +
                                            (sh.red[0][tid][2] + sh.red[0][tid][3])) +
                                           ((sh.red[0][tid][4] + sh.red[0][tid][5]) +
                                            (sh.red[0][tid][6] + sh.red[0][tid][7]));
                        sh_gate_out[t_base + tid] = 1.0f / (1.0f + __expf(-sdot));
                    }
                }
            }
        } else {
            #pragma unroll
            for (int half = 0; half < N_HALVES; ++half) {
                const int t_base = half * 8;
                const int nt = (t_base + 8 <= T) ? 8 : (T - t_base);
                if (nt > 0) {
                    if constexpr (N_HALVES > 1) {
                        if (half > 0) __syncthreads();
                    }
                    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll 1
                    for (int col = tid * 8; col < H; col += 2048) {
                        float wg[8];
                        unpack_bf16x8_f32(ldg_stream_na_256b_u4(W_sh_gate + col, wpol), wg);
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            if (t < nt) {
                                const uint4 xraw = ld_global_u4(X + static_cast<size_t>(t_base + t) * H + col);
                                acc[t] = dot_bf16x8_u4_f32(xraw, wg, acc[t]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t < nt) {
                            float v = acc[t];
                            #pragma unroll
                            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                            if (lane == 0) sh.red[0][t][warp] = v;
                        }
                    }
                    __syncthreads();
                    if (tid < nt) {
                        const float sdot = ((sh.red[0][tid][0] + sh.red[0][tid][1]) +
                                            (sh.red[0][tid][2] + sh.red[0][tid][3])) +
                                           ((sh.red[0][tid][4] + sh.red[0][tid][5]) +
                                            (sh.red[0][tid][6] + sh.red[0][tid][7]));
                        sh_gate_out[t_base + tid] = 1.0f / (1.0f + __expf(-sdot));
                    }
                }
            }
        }
        if (tid >= T && tid < kMoeBf16TcMaxT) {
            sh_gate_out[tid] = 1.0f;
        }
    }

    // Self-resetting turnstile (100% CUDA-Graph capture safe)
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x);
        const uint32_t done       = atomicAdd(router_done_ctr, 1u) + 1u;
        const bool is_last        = (done == total_ctas);
        if (is_last) atomicExch(router_done_ctr, 0u);
        sh_is_last = is_last ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;
    __threadfence();

    // ========================================================================
    // Last retiring CTA: 8-warp parallel SK=1 L2-CG softmax + redux.sync Top-K
    //                    + O(1) parallel SMEM-bitmask ballot worklist compaction
    // ========================================================================
    #pragma unroll
    for (int w = 0; w < N_EM_WDS; ++w) {
        sh.bal.em[w][tid] = 0u;
    }
    if (tid < MAX_SLOTS) sh.bal.slot_exp[tid] = -1;
    if (W_sh_gate == nullptr && tid < kMoeBf16TcMaxT) {
        sh_gate_out[tid] = 1.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int half = 0; half < N_HALVES; ++half) {
        const int t = half * 8 + warp;
        if (t < T) {
            const float* trow = logits_buf + static_cast<size_t>(t) * E;
            float vals[8];
            float mx = -1e30f;
            bool local_nonfinite = false;

            // 2x 512B coalesced L2-CG float4 loads per warp (ZERO SK reduction shuffles!)
            // Lane `lane` owns experts {lane*4+0..3, 128+lane*4+0..3} (strictly increasing!)
            const int e_lo = lane * 4;
            const int e_hi = 128 + lane * 4;
            if (e_lo < E) {
                const float4 v0 = ld_cg_f4(trow + e_lo);
                if constexpr (PRUNE_EN) {
                    if (!isfinite(v0.x) || !isfinite(v0.y) || !isfinite(v0.z) || !isfinite(v0.w)) local_nonfinite = true;
                }
                vals[0] = isfinite(v0.x) ? v0.x : -1e30f;
                vals[1] = isfinite(v0.y) ? v0.y : -1e30f;
                vals[2] = isfinite(v0.z) ? v0.z : -1e30f;
                vals[3] = isfinite(v0.w) ? v0.w : -1e30f;
            } else {
                vals[0] = -1e30f; vals[1] = -1e30f; vals[2] = -1e30f; vals[3] = -1e30f;
            }
            if (e_hi < E) {
                const float4 v1 = ld_cg_f4(trow + e_hi);
                if constexpr (PRUNE_EN) {
                    if (!isfinite(v1.x) || !isfinite(v1.y) || !isfinite(v1.z) || !isfinite(v1.w)) local_nonfinite = true;
                }
                vals[4] = isfinite(v1.x) ? v1.x : -1e30f;
                vals[5] = isfinite(v1.y) ? v1.y : -1e30f;
                vals[6] = isfinite(v1.z) ? v1.z : -1e30f;
                vals[7] = isfinite(v1.w) ? v1.w : -1e30f;
            } else {
                vals[4] = -1e30f; vals[5] = -1e30f; vals[6] = -1e30f; vals[7] = -1e30f;
            }

            mx = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                       fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

            float sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int e = ((r >> 2) << 7) + (lane << 2) + (r & 3);
                const float p = (e < E) ? __expf(vals[r] - mx) : 0.0f;
                vals[r] = p;
                sum += p;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float inv_s = 1.0f / fmaxf(sum, 1e-12f);

            uint32_t keys[8];
            uint32_t lb_key = 0u;
            uint32_t lbe    = 1000000u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int e = ((r >> 2) << 7) + (lane << 2) + (r & 3);
                const uint32_t key = (e < E) ? (__float_as_uint(vals[r] * inv_s) + 1u) : 0u;
                keys[r] = key;
                // e is strictly increasing with r -> strict `>` preserves lower-expert-id tie-break!
                if (key > lb_key) {
                    lb_key = key;
                    lbe    = static_cast<uint32_t>(e);
                }
            }

            int   my_e  = 0;
            float my_w  = 0.0f;
            float w_sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const uint32_t best_key = warp_redux_max_u32(lb_key);
                const uint32_t cand_e   = (lb_key == best_key) ? lbe : 1000000u;
                int be = static_cast<int>(warp_redux_min_u32(cand_e));
                const float bv = (best_key != 0u) ? __uint_as_float(best_key - 1u) : -1.0f;
                if (be >= E) be = 0;
                if (lane == k) {
                    my_e = be;
                    my_w = bv;
                }
                w_sum += bv;
                if (k + 1 < K && lane == ((be & 127) >> 2)) {
                    const int win_r = ((be >> 7) << 2) | (be & 3);
                    lb_key = 0u;
                    lbe    = 1000000u;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r == win_r) keys[r] = 0u;
                        if (keys[r] > lb_key) {
                            lb_key = keys[r];
                            lbe    = static_cast<uint32_t>(((r >> 2) << 7) + (lane << 2) + (r & 3));
                        }
                    }
                }
            }

            if constexpr (PRUNE_EN) {
                const bool row_nonfinite = (__ballot_sync(0xffffffffu, local_nonfinite) != 0u);
                bool keep = false;
                float cw  = 0.0f;
                optc::tier_c::moe_prune_softmax_topk_warp(
                    lane, my_w, w_sum, K, prune_topp, prune_min_rel_w, prune_min_k, row_nonfinite, keep, cw);
                if (lane < 8) {
                    const int slot = t * 8 + lane;
                    if (lane < K) {
                        if (keep) {
                            sh.bal.slot_exp[slot] = my_e;
                            atomicOr(&sh.bal.em[t >> 2][my_e], 1u << ((t & 3) * 8 + lane));
                            tok_weights[slot] = cw;
                            if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                            if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
                        } else {
                            tok_weights[slot] = 0.0f;
                            if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = -1;
                            if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = 0.0f;
                        }
                    } else {
                        tok_weights[slot] = 0.0f;
                    }
                }
            } else {
                if (lane < 8) {
                    const int slot = t * 8 + lane;
                    if (lane < K) {
                        const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
                        const float cw    = my_w * inv_w;
                        sh.bal.slot_exp[slot] = my_e;
                        atomicOr(&sh.bal.em[t >> 2][my_e], 1u << ((t & 3) * 8 + lane));
                        tok_weights[slot] = cw;
                        if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                        if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
                    } else {
                        tok_weights[slot] = 0.0f;
                    }
                }
            }
        } else {
            if (lane < 8) {
                tok_weights[t * 8 + lane] = 0.0f;
            }
        }
    }
    __syncthreads();

    // O(1) parallel ballot worklist compaction (exact first-appearance order!)
    if (warp == 0) {
        const uint32_t below = (1u << lane) - 1u;
        if constexpr (MAX_T == 8) {
            const int e0 = sh.bal.slot_exp[lane];
            const int e1 = sh.bal.slot_exp[lane + 32];
            uint32_t m0_lo = 0u, m0_hi = 0u;
            uint32_t m1_lo = 0u, m1_hi = 0u;
            bool first0 = false, first1 = false;
            if (e0 >= 0) {
                m0_lo  = sh.bal.em[0][e0];
                m0_hi  = sh.bal.em[1][e0];
                first0 = ((m0_lo & below) == 0u);
            }
            if (e1 >= 0) {
                m1_lo  = sh.bal.em[0][e1];
                m1_hi  = sh.bal.em[1][e1];
                first1 = (m1_lo == 0u) && ((m1_hi & below) == 0u);
            }
            const uint32_t b0 = __ballot_sync(0xffffffffu, first0);
            const uint32_t b1 = __ballot_sync(0xffffffffu, first1);
            const int u0_cnt = __popc(b0);
            const int u_tot  = u0_cnt + __popc(b1);
            if (first0) {
                const int u = __popc(b0 & below);
                unique_exp[u]   = e0;
                slot_mask_lo[u] = m0_lo;
                slot_mask_hi[u] = m0_hi;
            }
            if (first1) {
                const int u = u0_cnt + __popc(b1 & below);
                unique_exp[u]   = e1;
                slot_mask_lo[u] = m1_lo;
                slot_mask_hi[u] = m1_hi;
            }
            if (lane == 0) *d_u_active = u_tot;
        } else {
            const int e0 = sh.bal.slot_exp[lane];
            const int e1 = sh.bal.slot_exp[lane + 32];
            const int e2 = sh.bal.slot_exp[lane + 64];
            const int e3 = sh.bal.slot_exp[lane + 96];

            uint32_t m0[4] = {0u, 0u, 0u, 0u};
            uint32_t m1[4] = {0u, 0u, 0u, 0u};
            uint32_t m2[4] = {0u, 0u, 0u, 0u};
            uint32_t m3[4] = {0u, 0u, 0u, 0u};
            bool f0 = false, f1 = false, f2 = false, f3 = false;

            if (e0 >= 0) {
                m0[0] = sh.bal.em[0][e0]; m0[1] = sh.bal.em[1][e0];
                m0[2] = sh.bal.em[2][e0]; m0[3] = sh.bal.em[3][e0];
                f0 = ((m0[0] & below) == 0u);
            }
            if (e1 >= 0) {
                m1[0] = sh.bal.em[0][e1]; m1[1] = sh.bal.em[1][e1];
                m1[2] = sh.bal.em[2][e1]; m1[3] = sh.bal.em[3][e1];
                f1 = (m1[0] == 0u) && ((m1[1] & below) == 0u);
            }
            if (e2 >= 0) {
                m2[0] = sh.bal.em[0][e2]; m2[1] = sh.bal.em[1][e2];
                m2[2] = sh.bal.em[2][e2]; m2[3] = sh.bal.em[3][e2];
                f2 = ((m2[0] | m2[1]) == 0u) && ((m2[2] & below) == 0u);
            }
            if (e3 >= 0) {
                m3[0] = sh.bal.em[0][e3]; m3[1] = sh.bal.em[1][e3];
                m3[2] = sh.bal.em[2][e3]; m3[3] = sh.bal.em[3][e3];
                f3 = ((m3[0] | m3[1] | m3[2]) == 0u) && ((m3[3] & below) == 0u);
            }

            const uint32_t b0 = __ballot_sync(0xffffffffu, f0);
            const uint32_t b1 = __ballot_sync(0xffffffffu, f1);
            const uint32_t b2 = __ballot_sync(0xffffffffu, f2);
            const uint32_t b3 = __ballot_sync(0xffffffffu, f3);
            const int o1    = __popc(b0);
            const int o2    = o1 + __popc(b1);
            const int o3    = o2 + __popc(b2);
            const int u_tot = o3 + __popc(b3);

            if (f0) {
                const int u = __popc(b0 & below);
                unique_exp[u]   = e0;
                slot_mask_lo[u] = m0[0]; slot_mask_hi[u] = m0[1];
                slot_mask_w2[u] = m0[2]; slot_mask_w3[u] = m0[3];
            }
            if (f1) {
                const int u = o1 + __popc(b1 & below);
                unique_exp[u]   = e1;
                slot_mask_lo[u] = m1[0]; slot_mask_hi[u] = m1[1];
                slot_mask_w2[u] = m1[2]; slot_mask_w3[u] = m1[3];
            }
            if (f2) {
                const int u = o2 + __popc(b2 & below);
                unique_exp[u]   = e2;
                slot_mask_lo[u] = m2[0]; slot_mask_hi[u] = m2[1];
                slot_mask_w2[u] = m2[2]; slot_mask_w3[u] = m2[3];
            }
            if (f3) {
                const int u = o3 + __popc(b3 & below);
                unique_exp[u]   = e3;
                slot_mask_lo[u] = m3[0]; slot_mask_hi[u] = m3[1];
                slot_mask_w2[u] = m3[2]; slot_mask_w3[u] = m3[3];
            }
            if (lane == 0) *d_u_active = u_tot;
        }
    }
}

// ============================================================================
// Kernel 0a (D1a): 100%-Coalesced Zero-Turnstile SMEM-Staged Router TC-GEMM
//   - Grid: dim3(E / 16, SK), Block: 256T (8 warps) -> 128 CTAs for E=256, H=2048 (SK=8).
//   - Coalesced uint4 loads of W_gate[16][256] (L2::evict_first) + X[8][256] (cached) into SMEM,
//     m16n8k16 BF16 MMA across 8 warps, writing contiguous [T, E, SK] FP32 partials into
//     ws.logits_partials + coalesced W_sh_gate dot partials [T, SK] in e_tile == 0.
//   - ZERO turnstile, ZERO __threadfence(), ZERO global atomics!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void moe_bf16tc_router_gemm_coalesced_kernel(
    const __nv_bfloat16* __restrict__ X,                // [T, H] BF16
    const __nv_bfloat16* __restrict__ W_gate,           // [E, H] BF16
    const __nv_bfloat16* __restrict__ W_sh_gate,        // [H] BF16 (nullable)
    float*               __restrict__ logits_partials,  // [T, E, SK] FP32 contiguous in SK
    float*               __restrict__ sh_gate_partials, // [T, SK] FP32 contiguous in SK
    int T, int H, int E, int SK
) {
    using namespace moe_bf16tc_detail;

    const int e_tile = static_cast<int>(blockIdx.x);
    const int sk     = static_cast<int>(blockIdx.y);
    const int e_base = e_tile * 16;
    if (e_base >= E) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    const int k_per_cta = H / SK;                   // 256 for H=2048/SK=8 and H=2560/SK=10
    const int k_beg     = sk * k_per_cta;
    const int k_end     = k_beg + k_per_cta;
    const uint64_t wpol = optc_l2_evict_first_policy();

    union alignas(16) ShRouterTc {
        struct {
            __nv_bfloat16 w[16][256]; // 8 KB
            __nv_bfloat16 x[8][256];  // 4 KB
        } k;
        float sm[8][16][9];           // 4.6 KB (stride 9 -> 0 bank conflicts)
    };
    __shared__ alignas(16) ShRouterTc sh;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sdot = 0.0f;
    const bool do_sh_gate = (e_tile == 0) && (W_sh_gate != nullptr) && (warp < T);

    for (int k0 = k_beg; k0 < k_end; k0 += 256) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 256;
            const int wr  = idx >> 5;
            const int wc  = (idx & 31) * 8;
            *reinterpret_cast<uint4*>(&sh.k.w[wr][wc]) =
                ldg_stream_na_256b_u4(W_gate + static_cast<size_t>(e_base + wr) * H + k0 + wc, wpol);
        }
        {
            const int x_row = tid >> 5;
            const int x_col = (tid & 31) * 8;
            if (x_row < T) {
                *reinterpret_cast<uint4*>(&sh.k.x[x_row][x_col]) =
                    ld_global_u4(X + static_cast<size_t>(x_row) * H + k0 + x_col);
            } else {
                *reinterpret_cast<uint4*>(&sh.k.x[x_row][x_col]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // Fused coalesced W_sh_gate dot product reading X directly from SMEM (e_tile == 0 only)
        if (do_sh_gate) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(&sh.k.x[warp][lane * 8]);
            const uint4 wraw = ld_global_u4(W_sh_gate + k0 + lane * 8);
            sdot = fmaf(__uint_as_float(xraw.x << 16),          __uint_as_float(wraw.x << 16),          sdot);
            sdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u),  __uint_as_float(wraw.x & 0xFFFF0000u),  sdot);
            sdot = fmaf(__uint_as_float(xraw.y << 16),          __uint_as_float(wraw.y << 16),          sdot);
            sdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u),  __uint_as_float(wraw.y & 0xFFFF0000u),  sdot);
            sdot = fmaf(__uint_as_float(xraw.z << 16),          __uint_as_float(wraw.z << 16),          sdot);
            sdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u),  __uint_as_float(wraw.z & 0xFFFF0000u),  sdot);
            sdot = fmaf(__uint_as_float(xraw.w << 16),          __uint_as_float(wraw.w << 16),          sdot);
            sdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u),  __uint_as_float(wraw.w & 0xFFFF0000u),  sdot);
        }

        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g][kc + tl * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][kc + tl * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g][kc + 8 + tl * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][kc + 8 + tl * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + tl * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + 8 + tl * 2]);
            mma_bf16(d, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    if (do_sh_gate) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sdot += __shfl_down_sync(0xffffffffu, sdot, o);
        if (lane == 0) {
            sh_gate_partials[warp * SK + sk] = sdot;
        }
    }

    sh.sm[warp][g][tl * 2 + 0]     = d[0];
    sh.sm[warp][g][tl * 2 + 1]     = d[1];
    sh.sm[warp][g + 8][tl * 2 + 0] = d[2];
    sh.sm[warp][g + 8][tl * 2 + 1] = d[3];
    __syncthreads();

    if (tid < T * 16) {
        const int tok = tid >> 4;
        const int er  = tid & 15;
        const float sum = ((sh.sm[0][er][tok] + sh.sm[1][er][tok]) +
                           (sh.sm[2][er][tok] + sh.sm[3][er][tok])) +
                          ((sh.sm[4][er][tok] + sh.sm[5][er][tok]) +
                           (sh.sm[6][er][tok] + sh.sm[7][er][tok]));
        logits_partials[(static_cast<size_t>(tok) * E + (e_base + er)) * SK + sk] = sum;
    }
}

// Kernel 0a-T16: 100%-Coalesced Zero-Turnstile SMEM-Staged Router TC-GEMM for 9 <= T <= 16 (N_TILES=2)
// Streams W_gate ONCE across all 16 tokens!
__global__ __launch_bounds__(256, 3)
void moe_bf16tc_router_gemm_coalesced_t16_kernel(
    const __nv_bfloat16* __restrict__ X,                // [T, H] BF16
    const __nv_bfloat16* __restrict__ W_gate,           // [E, H] BF16
    const __nv_bfloat16* __restrict__ W_sh_gate,        // [H] BF16 (nullable)
    float*               __restrict__ logits_partials,  // [T, E, SK] FP32 contiguous in SK
    float*               __restrict__ sh_gate_partials, // [T, SK] FP32 contiguous in SK
    int T, int H, int E, int SK
) {
    using namespace moe_bf16tc_detail;

    const int e_tile = static_cast<int>(blockIdx.x);
    const int sk     = static_cast<int>(blockIdx.y);
    const int e_base = e_tile * 16;
    if (e_base >= E) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    const int k_per_cta = H / SK;
    const int k_beg     = sk * k_per_cta;
    const int k_end     = k_beg + k_per_cta;
    const uint64_t wpol = optc_l2_evict_first_policy();

    union alignas(16) ShRouterTc16 {
        struct {
            __nv_bfloat16 w[16][256]; // 8 KB
            __nv_bfloat16 x[16][256]; // 8 KB
        } k;
        float sm[8][16][17];          // 8.7 KB (stride 17 -> 0 bank conflicts)
    };
    __shared__ alignas(16) ShRouterTc16 sh;

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sdot0 = 0.0f;
    float sdot1 = 0.0f;
    const bool do_sh0 = (e_tile == 0) && (W_sh_gate != nullptr) && (warp < T);
    const bool do_sh1 = (e_tile == 0) && (W_sh_gate != nullptr) && ((warp + 8) < T);

    for (int k0 = k_beg; k0 < k_end; k0 += 256) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 256;
            const int wr  = idx >> 5;
            const int wc  = (idx & 31) * 8;
            *reinterpret_cast<uint4*>(&sh.k.w[wr][wc]) =
                ldg_stream_na_256b_u4(W_gate + static_cast<size_t>(e_base + wr) * H + k0 + wc, wpol);
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx   = tid + pass * 256;
            const int x_row = idx >> 5;
            const int x_col = (idx & 31) * 8;
            if (x_row < T) {
                *reinterpret_cast<uint4*>(&sh.k.x[x_row][x_col]) =
                    ld_global_u4(X + static_cast<size_t>(x_row) * H + k0 + x_col);
            } else {
                *reinterpret_cast<uint4*>(&sh.k.x[x_row][x_col]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (do_sh0 || do_sh1) {
            const uint4 wraw = ld_global_u4(W_sh_gate + k0 + lane * 8);
            if (do_sh0) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(&sh.k.x[warp][lane * 8]);
                sdot0 = fmaf(__uint_as_float(xraw.x << 16),          __uint_as_float(wraw.x << 16),          sdot0);
                sdot0 = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u),  __uint_as_float(wraw.x & 0xFFFF0000u),  sdot0);
                sdot0 = fmaf(__uint_as_float(xraw.y << 16),          __uint_as_float(wraw.y << 16),          sdot0);
                sdot0 = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u),  __uint_as_float(wraw.y & 0xFFFF0000u),  sdot0);
                sdot0 = fmaf(__uint_as_float(xraw.z << 16),          __uint_as_float(wraw.z << 16),          sdot0);
                sdot0 = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u),  __uint_as_float(wraw.z & 0xFFFF0000u),  sdot0);
                sdot0 = fmaf(__uint_as_float(xraw.w << 16),          __uint_as_float(wraw.w << 16),          sdot0);
                sdot0 = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u),  __uint_as_float(wraw.w & 0xFFFF0000u),  sdot0);
            }
            if (do_sh1) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(&sh.k.x[warp + 8][lane * 8]);
                sdot1 = fmaf(__uint_as_float(xraw.x << 16),          __uint_as_float(wraw.x << 16),          sdot1);
                sdot1 = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u),  __uint_as_float(wraw.x & 0xFFFF0000u),  sdot1);
                sdot1 = fmaf(__uint_as_float(xraw.y << 16),          __uint_as_float(wraw.y << 16),          sdot1);
                sdot1 = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u),  __uint_as_float(wraw.y & 0xFFFF0000u),  sdot1);
                sdot1 = fmaf(__uint_as_float(xraw.z << 16),          __uint_as_float(wraw.z << 16),          sdot1);
                sdot1 = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u),  __uint_as_float(wraw.z & 0xFFFF0000u),  sdot1);
                sdot1 = fmaf(__uint_as_float(xraw.w << 16),          __uint_as_float(wraw.w << 16),          sdot1);
                sdot1 = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u),  __uint_as_float(wraw.w & 0xFFFF0000u),  sdot1);
            }
        }

        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g][kc + tl * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][kc + tl * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g][kc + 8 + tl * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][kc + 8 + tl * 2]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + tl * 2]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + 8 + tl * 2]);
            mma_bf16(d0, a0, a1, a2, a3, b00, b01);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][kc + tl * 2]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][kc + 8 + tl * 2]);
            mma_bf16(d1, a0, a1, a2, a3, b10, b11);
        }
        __syncthreads();
    }

    if (do_sh0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sdot0 += __shfl_down_sync(0xffffffffu, sdot0, o);
        if (lane == 0) sh_gate_partials[warp * SK + sk] = sdot0;
    }
    if (do_sh1) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sdot1 += __shfl_down_sync(0xffffffffu, sdot1, o);
        if (lane == 0) sh_gate_partials[(warp + 8) * SK + sk] = sdot1;
    }

    sh.sm[warp][g][tl * 2 + 0]         = d0[0];
    sh.sm[warp][g][tl * 2 + 1]         = d0[1];
    sh.sm[warp][g + 8][tl * 2 + 0]     = d0[2];
    sh.sm[warp][g + 8][tl * 2 + 1]     = d0[3];
    sh.sm[warp][g][8 + tl * 2 + 0]     = d1[0];
    sh.sm[warp][g][8 + tl * 2 + 1]     = d1[1];
    sh.sm[warp][g + 8][8 + tl * 2 + 0] = d1[2];
    sh.sm[warp][g + 8][8 + tl * 2 + 1] = d1[3];
    __syncthreads();

    if (tid < T * 16) {
        const int tok = tid >> 4;
        const int er  = tid & 15;
        const float sum = ((sh.sm[0][er][tok] + sh.sm[1][er][tok]) +
                           (sh.sm[2][er][tok] + sh.sm[3][er][tok])) +
                          ((sh.sm[4][er][tok] + sh.sm[5][er][tok]) +
                           (sh.sm[6][er][tok] + sh.sm[7][er][tok]));
        logits_partials[(static_cast<size_t>(tok) * E + (e_base + er)) * SK + sk] = sum;
    }
}

// Kernel 0b-v2-T16: 16-Warp (512T) 1-CTA Coalesced Reduce + Hardware redux.sync Top-K + 128-bit Parallel Ballot
__global__ __launch_bounds__(512, 1)
void moe_bf16tc_router_ballot_1cta_v2_t16_kernel(
    const float*         __restrict__ logits_partials,  // [T, E, SK] FP32
    const float*         __restrict__ sh_gate_partials, // [T, SK] FP32
    float*               __restrict__ sh_gate_out,      // [16] FP32
    int32_t*             __restrict__ d_u_active,       // [1]
    int32_t*             __restrict__ unique_exp,       // [128]
    uint32_t*            __restrict__ slot_mask_lo,     // [128]
    uint32_t*            __restrict__ slot_mask_hi,     // [128]
    uint32_t*            __restrict__ slot_mask_w2,     // [128]
    uint32_t*            __restrict__ slot_mask_w3,     // [128]
    float*               __restrict__ tok_weights,      // [128] padded [16, 8]
    int32_t*             __restrict__ raw_exp_out,      // optional [T * K]
    float*               __restrict__ raw_w_out,        // optional [T * K]
    int T, int E, int K, int SK, int has_w_sh_gate
) {
    using namespace moe_bf16tc_detail;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511 (16 warps)
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31

    __shared__ int32_t  sh_slot_exp[128];
    __shared__ uint32_t sh_em[4][kMoeBf16TcMaxRouterE]; // 4 KB

    if (tid < 256) {
        sh_em[0][tid] = 0u;
        sh_em[1][tid] = 0u;
    } else {
        sh_em[2][tid - 256] = 0u;
        sh_em[3][tid - 256] = 0u;
    }
    if (tid < 128) sh_slot_exp[tid] = -1;
    __syncthreads();

    if (warp < T) {
        const int t = warp;

        float4 sg_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_w_sh_gate && SK == 8 && lane < 2) {
            sg_v = reinterpret_cast<const float4*>(sh_gate_partials + t * 8)[lane];
        }

        float vals[8];
        float mx = -1e30f;

        if (SK == 8 && E == 256) {
            const float4* p4 = reinterpret_cast<const float4*>(
                logits_partials + static_cast<size_t>(t) * 256 * 8);
            const int src = ((lane & 15) << 1) | (lane >> 4);
            #pragma unroll
            for (int r = 0; r < 8; r += 2) {
                const float4 v0 = p4[(r + 0) * 64 + lane];
                const float4 v1 = p4[(r + 0) * 64 + 32 + lane];
                const float4 v2 = p4[(r + 1) * 64 + lane];
                const float4 v3 = p4[(r + 1) * 64 + 32 + lane];

                float s0 = (v0.x + v0.y) + (v0.z + v0.w);
                float s1 = (v1.x + v1.y) + (v1.z + v1.w);
                float s2 = (v2.x + v2.y) + (v2.z + v2.w);
                float s3 = (v3.x + v3.y) + (v3.z + v3.w);

                s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
                s3 += __shfl_xor_sync(0xffffffffu, s3, 1);

                const float lv0 = __shfl_sync(0xffffffffu, ((lane & 1) == 0) ? s0 : s1, src);
                const float lv1 = __shfl_sync(0xffffffffu, ((lane & 1) == 0) ? s2 : s3, src);

                vals[r + 0] = isfinite(lv0) ? lv0 : -1e30f;
                vals[r + 1] = isfinite(lv1) ? lv1 : -1e30f;
                mx = fmaxf(mx, fmaxf(vals[r + 0], vals[r + 1]));

                if (r == 0) {
                    if (has_w_sh_gate) {
                        const float bx = __shfl_sync(0xffffffffu, sg_v.x, 1);
                        const float by = __shfl_sync(0xffffffffu, sg_v.y, 1);
                        const float bz = __shfl_sync(0xffffffffu, sg_v.z, 1);
                        const float bw = __shfl_sync(0xffffffffu, sg_v.w, 1);
                        if (lane == 0) {
                            const float sdot = ((((((sg_v.x + sg_v.y) + sg_v.z) + sg_v.w) + bx) + by) + bz) + bw;
                            sh_gate_out[t] = 1.0f / (1.0f + __expf(-sdot));
                        }
                    } else if (lane == 0) {
                        sh_gate_out[t] = 1.0f;
                    }
                }
            }
        } else if (SK == 8 && (E & 15) == 0) {
            const float4* p4 = reinterpret_cast<const float4*>(
                logits_partials + static_cast<size_t>(t) * E * 8);
            const int src = ((lane & 15) << 1) | (lane >> 4);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int eb = r * 32;
                float s0 = -1e30f;
                float s1 = -1e30f;
                if (eb < E) {
                    const float4 v0 = p4[r * 64 + lane];
                    s0 = (v0.x + v0.y) + (v0.z + v0.w);
                    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                }
                if (eb + 16 < E) {
                    const float4 v1 = p4[r * 64 + 32 + lane];
                    s1 = (v1.x + v1.y) + (v1.z + v1.w);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                }
                const float lv = __shfl_sync(0xffffffffu, ((lane & 1) == 0) ? s0 : s1, src);
                vals[r] = isfinite(lv) ? lv : -1e30f;
                mx = fmaxf(mx, vals[r]);
            }
            if (has_w_sh_gate) {
                const float bx = __shfl_sync(0xffffffffu, sg_v.x, 1);
                const float by = __shfl_sync(0xffffffffu, sg_v.y, 1);
                const float bz = __shfl_sync(0xffffffffu, sg_v.z, 1);
                const float bw = __shfl_sync(0xffffffffu, sg_v.w, 1);
                if (lane == 0) {
                    const float sdot = ((((((sg_v.x + sg_v.y) + sg_v.z) + sg_v.w) + bx) + by) + bz) + bw;
                    sh_gate_out[t] = 1.0f / (1.0f + __expf(-sdot));
                }
            } else if (lane == 0) {
                sh_gate_out[t] = 1.0f;
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int e = lane + r * 32;
                float lv = -1e30f;
                if (e < E) {
                    const float* ep = logits_partials + (static_cast<size_t>(t) * E + e) * SK;
                    if ((SK & 3) == 0) {
                        const float4* p4 = reinterpret_cast<const float4*>(ep);
                        const int n4 = SK >> 2;
                        lv = 0.0f;
                        for (int s4 = 0; s4 < n4; ++s4) {
                            const float4 v = p4[s4];
                            lv += (v.x + v.y) + (v.z + v.w);
                        }
                    } else {
                        lv = 0.0f;
                        for (int s = 0; s < SK; ++s) lv += ep[s];
                    }
                }
                vals[r] = isfinite(lv) ? lv : -1e30f;
                mx = fmaxf(mx, vals[r]);
            }
            if (lane == 0) {
                if (has_w_sh_gate) {
                    const float* sp = sh_gate_partials + t * SK;
                    float sdot = 0.0f;
                    for (int s = 0; s < SK; ++s) sdot += sp[s];
                    sh_gate_out[t] = 1.0f / (1.0f + __expf(-sdot));
                } else {
                    sh_gate_out[t] = 1.0f;
                }
            }
        }

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = lane + r * 32;
            const float p = (e < E) ? __expf(vals[r] - mx) : 0.0f;
            vals[r] = p;
            sum += p;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv_s = 1.0f / fmaxf(sum, 1e-12f);

        uint32_t keys[8];
        uint32_t lb_key = 0u;
        uint32_t lbe    = 1000000u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float prob   = vals[r] * inv_s;
            const uint32_t key = __float_as_uint(prob) + 1u;
            keys[r] = key;
            if (key > lb_key) {
                lb_key = key;
                lbe    = static_cast<uint32_t>(lane + r * 32);
            }
        }

        int   my_e  = 0;
        float my_w  = 0.0f;
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const uint32_t best_key = warp_redux_max_u32(lb_key);
            const uint32_t cand_e   = (lb_key == best_key) ? lbe : 1000000u;
            int be = static_cast<int>(warp_redux_min_u32(cand_e));
            const float bv = (best_key != 0u) ? __uint_as_float(best_key - 1u) : -1.0f;
            if (be >= E) be = 0;
            if (lane == k) {
                my_e = be;
                my_w = bv;
            }
            w_sum += bv;
            if (k + 1 < K && lane == (be & 31)) {
                const int win_r = be >> 5;
                lb_key = 0u;
                lbe    = 1000000u;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r == win_r) keys[r] = 0u;
                    if (keys[r] > lb_key) {
                        lb_key = keys[r];
                        lbe    = static_cast<uint32_t>(lane + r * 32);
                    }
                }
            }
        }

        if (lane < 8) {
            const int slot = t * 8 + lane;
            if (lane < K) {
                const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
                const float cw    = my_w * inv_w;
                sh_slot_exp[slot] = my_e;
                atomicOr(&sh_em[t >> 2][my_e], 1u << ((t & 3) * 8 + lane));
                tok_weights[slot] = cw;
                if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
            } else {
                tok_weights[slot] = 0.0f;
            }
        }
    } else {
        if (lane == 0) sh_gate_out[warp] = 1.0f;
        if (lane < 8)  tok_weights[warp * 8 + lane] = 0.0f;
    }
    __syncthreads();

    // O(1) parallel 128-bit ballot worklist compaction (exact first-appearance order!)
    if (warp == 0) {
        const uint32_t below = (1u << lane) - 1u;
        const int e0 = sh_slot_exp[lane];
        const int e1 = sh_slot_exp[lane + 32];
        const int e2 = sh_slot_exp[lane + 64];
        const int e3 = sh_slot_exp[lane + 96];

        uint32_t m0[4] = {0u, 0u, 0u, 0u};
        uint32_t m1[4] = {0u, 0u, 0u, 0u};
        uint32_t m2[4] = {0u, 0u, 0u, 0u};
        uint32_t m3[4] = {0u, 0u, 0u, 0u};
        bool f0 = false, f1 = false, f2 = false, f3 = false;

        if (e0 >= 0) {
            m0[0] = sh_em[0][e0]; m0[1] = sh_em[1][e0]; m0[2] = sh_em[2][e0]; m0[3] = sh_em[3][e0];
            f0 = ((m0[0] & below) == 0u);
        }
        if (e1 >= 0) {
            m1[0] = sh_em[0][e1]; m1[1] = sh_em[1][e1]; m1[2] = sh_em[2][e1]; m1[3] = sh_em[3][e1];
            f1 = (m1[0] == 0u) && ((m1[1] & below) == 0u);
        }
        if (e2 >= 0) {
            m2[0] = sh_em[0][e2]; m2[1] = sh_em[1][e2]; m2[2] = sh_em[2][e2]; m2[3] = sh_em[3][e2];
            f2 = ((m2[0] | m2[1]) == 0u) && ((m2[2] & below) == 0u);
        }
        if (e3 >= 0) {
            m3[0] = sh_em[0][e3]; m3[1] = sh_em[1][e3]; m3[2] = sh_em[2][e3]; m3[3] = sh_em[3][e3];
            f3 = ((m3[0] | m3[1] | m3[2]) == 0u) && ((m3[3] & below) == 0u);
        }

        const uint32_t b0 = __ballot_sync(0xffffffffu, f0);
        const uint32_t b1 = __ballot_sync(0xffffffffu, f1);
        const uint32_t b2 = __ballot_sync(0xffffffffu, f2);
        const uint32_t b3 = __ballot_sync(0xffffffffu, f3);
        const int o1    = __popc(b0);
        const int o2    = o1 + __popc(b1);
        const int o3    = o2 + __popc(b2);
        const int u_tot = o3 + __popc(b3);

        if (f0) {
            const int u = __popc(b0 & below);
            unique_exp[u]   = e0;
            slot_mask_lo[u] = m0[0]; slot_mask_hi[u] = m0[1];
            slot_mask_w2[u] = m0[2]; slot_mask_w3[u] = m0[3];
        }
        if (f1) {
            const int u = o1 + __popc(b1 & below);
            unique_exp[u]   = e1;
            slot_mask_lo[u] = m1[0]; slot_mask_hi[u] = m1[1];
            slot_mask_w2[u] = m1[2]; slot_mask_w3[u] = m1[3];
        }
        if (f2) {
            const int u = o2 + __popc(b2 & below);
            unique_exp[u]   = e2;
            slot_mask_lo[u] = m2[0]; slot_mask_hi[u] = m2[1];
            slot_mask_w2[u] = m2[2]; slot_mask_w3[u] = m2[3];
        }
        if (f3) {
            const int u = o3 + __popc(b3 & below);
            unique_exp[u]   = e3;
            slot_mask_lo[u] = m3[0]; slot_mask_hi[u] = m3[1];
            slot_mask_w2[u] = m3[2]; slot_mask_w3[u] = m3[3];
        }
        if (lane == 0) *d_u_active = u_tot;
    }
}

// ============================================================================
// Kernel 0b-v2 (Wave E3): 100% Coalesced 512B L2 Reduce + Hardware redux.sync 1-Lane-Rescan Top-K
//                         + O(1) Parallel SMEM-Bitmask Ballot Worklist Compaction
//   - Grid: 1 CTA, Block: 256T (8 warps = 1 warp/token).
//   - Specialized fast path for SK == 8, E == 256 (plus SK == 8, E%16 == 0 and general fallback):
//     16 contiguous 512B warp float4 loads per token (8x fewer L2 transactions vs legacy!) +
//     1-shuffle exact FP32 pair-sum into lane-ordered vals[0..7] (ZERO SMEM for logits!).
//   - Hardware `redux.sync.{max,min}.u32` + 1-lane-rescan exact Top-K (0 SHFLs in Top-K,
//     100% bit-exact softmax + lower-expert-id tie-break + renorm).
//   - O(1) parallel SMEM bitmask deduplication + coalesced warp-0 compaction (ZERO serial U-loop!).
// ============================================================================
__global__ __launch_bounds__(256, 1)
void moe_bf16tc_router_ballot_1cta_v2_kernel(
    const float*         __restrict__ logits_partials,  // [T, E, SK] FP32
    const float*         __restrict__ sh_gate_partials, // [T, SK] FP32
    float*               __restrict__ sh_gate_out,      // [8] FP32
    int32_t*             __restrict__ d_u_active,       // [1]
    int32_t*             __restrict__ unique_exp,       // [64]
    uint32_t*            __restrict__ slot_mask_lo,     // [64]
    uint32_t*            __restrict__ slot_mask_hi,     // [64]
    float*               __restrict__ tok_weights,      // [64] padded [8, 8]
    int32_t*             __restrict__ raw_exp_out,      // optional [T * K]
    float*               __restrict__ raw_w_out,        // optional [T * K]
    int T, int E, int K, int SK, int has_w_sh_gate
) {
    using namespace moe_bf16tc_detail;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    __shared__ int32_t  sh_slot_exp[64];
    __shared__ uint32_t sh_em_lo[kMoeBf16TcMaxRouterE];
    __shared__ uint32_t sh_em_hi[kMoeBf16TcMaxRouterE];

    sh_em_lo[tid] = 0u;
    sh_em_hi[tid] = 0u;
    if (tid < 64) sh_slot_exp[tid] = -1;
    __syncthreads();

    if (warp < T) {
        const int t = warp;

        // Overlap 32B coalesced sh_gate_partials load with logits_partials L2 latency
        float4 sg_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_w_sh_gate && SK == 8 && lane < 2) {
            sg_v = reinterpret_cast<const float4*>(sh_gate_partials + t * 8)[lane];
        }

        float vals[8];
        float mx = -1e30f;

        if (SK == 8 && E == 256) {
            const float4* p4 = reinterpret_cast<const float4*>(
                logits_partials + static_cast<size_t>(t) * 256 * 8);
            const int src = ((lane & 15) << 1) | (lane >> 4);
            #pragma unroll
            for (int r = 0; r < 8; r += 2) {
                const float4 v0 = p4[(r + 0) * 64 + lane];
                const float4 v1 = p4[(r + 0) * 64 + 32 + lane];
                const float4 v2 = p4[(r + 1) * 64 + lane];
                const float4 v3 = p4[(r + 1) * 64 + 32 + lane];

                float s0 = (v0.x + v0.y) + (v0.z + v0.w);
                float s1 = (v1.x + v1.y) + (v1.z + v1.w);
                float s2 = (v2.x + v2.y) + (v2.z + v2.w);
                float s3 = (v3.x + v3.y) + (v3.z + v3.w);

                s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
                s3 += __shfl_xor_sync(0xffffffffu, s3, 1);

                const float lv0 = __shfl_sync(0xffffffffu, ((lane & 1) == 0) ? s0 : s1, src);
                const float lv1 = __shfl_sync(0xffffffffu, ((lane & 1) == 0) ? s2 : s3, src);

                vals[r + 0] = isfinite(lv0) ? lv0 : -1e30f;
                vals[r + 1] = isfinite(lv1) ? lv1 : -1e30f;
                mx = fmaxf(mx, fmaxf(vals[r + 0], vals[r + 1]));

                if (r == 0) {
                    if (has_w_sh_gate) {
                        const float bx = __shfl_sync(0xffffffffu, sg_v.x, 1);
                        const float by = __shfl_sync(0xffffffffu, sg_v.y, 1);
                        const float bz = __shfl_sync(0xffffffffu, sg_v.z, 1);
                        const float bw = __shfl_sync(0xffffffffu, sg_v.w, 1);
                        if (lane == 0) {
                            const float sdot = ((((((sg_v.x + sg_v.y) + sg_v.z) + sg_v.w) + bx) + by) + bz) + bw;
                            sh_gate_out[t] = 1.0f / (1.0f + __expf(-sdot));
                        }
                    } else if (lane == 0) {
                        sh_gate_out[t] = 1.0f;
                    }
                }
            }
        } else if (SK == 8 && (E & 15) == 0) {
            const float4* p4 = reinterpret_cast<const float4*>(
                logits_partials + static_cast<size_t>(t) * E * 8);
            const int src = ((lane & 15) << 1) | (lane >> 4);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int eb = r * 32;
                float s0 = -1e30f;
                float s1 = -1e30f;
                if (eb < E) {
                    const float4 v0 = p4[r * 64 + lane];
                    s0 = (v0.x + v0.y) + (v0.z + v0.w);
                    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                }
                if (eb + 16 < E) {
                    const float4 v1 = p4[r * 64 + 32 + lane];
                    s1 = (v1.x + v1.y) + (v1.z + v1.w);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                }
                const float lv = __shfl_sync(0xffffffffu, ((lane & 1) == 0) ? s0 : s1, src);
                vals[r] = isfinite(lv) ? lv : -1e30f;
                mx = fmaxf(mx, vals[r]);
            }
            if (has_w_sh_gate) {
                const float bx = __shfl_sync(0xffffffffu, sg_v.x, 1);
                const float by = __shfl_sync(0xffffffffu, sg_v.y, 1);
                const float bz = __shfl_sync(0xffffffffu, sg_v.z, 1);
                const float bw = __shfl_sync(0xffffffffu, sg_v.w, 1);
                if (lane == 0) {
                    const float sdot = ((((((sg_v.x + sg_v.y) + sg_v.z) + sg_v.w) + bx) + by) + bz) + bw;
                    sh_gate_out[t] = 1.0f / (1.0f + __expf(-sdot));
                }
            } else if (lane == 0) {
                sh_gate_out[t] = 1.0f;
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int e = lane + r * 32;
                float lv = -1e30f;
                if (e < E) {
                    const float* ep = logits_partials + (static_cast<size_t>(t) * E + e) * SK;
                    if ((SK & 3) == 0) {
                        const float4* p4 = reinterpret_cast<const float4*>(ep);
                        const int n4 = SK >> 2;
                        lv = 0.0f;
                        for (int s4 = 0; s4 < n4; ++s4) {
                            const float4 v = p4[s4];
                            lv += (v.x + v.y) + (v.z + v.w);
                        }
                    } else {
                        lv = 0.0f;
                        for (int s = 0; s < SK; ++s) {
                            lv += ep[s];
                        }
                    }
                }
                vals[r] = isfinite(lv) ? lv : -1e30f;
                mx = fmaxf(mx, vals[r]);
            }
            if (lane == 0) {
                if (has_w_sh_gate) {
                    const float* sp = sh_gate_partials + t * SK;
                    float sdot = 0.0f;
                    for (int s = 0; s < SK; ++s) sdot += sp[s];
                    sh_gate_out[t] = 1.0f / (1.0f + __expf(-sdot));
                } else {
                    sh_gate_out[t] = 1.0f;
                }
            }
        }

        // Exact `optc` softmax (bit-exact reduction order)
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = lane + r * 32;
            const float p = (e < E) ? __expf(vals[r] - mx) : 0.0f;
            vals[r] = p;
            sum += p;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv_s = 1.0f / fmaxf(sum, 1e-12f);

        // Convert non-negative finite probs to monotonic uint32 keys (+1 so 0u = masked) + initial local best
        uint32_t keys[8];
        uint32_t lb_key = 0u;
        uint32_t lbe    = 1000000u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float prob   = vals[r] * inv_s;
            const uint32_t key = __float_as_uint(prob) + 1u;
            keys[r] = key;
            // e = lane + r * 32 is strictly increasing with r -> strict `>` preserves lower-id tie-break!
            if (key > lb_key) {
                lb_key = key;
                lbe    = static_cast<uint32_t>(lane + r * 32);
            }
        }

        // Hardware `redux.sync` + 1-lane-rescan exact Top-K (tie-break: lower expert id)
        int   my_e  = 0;
        float my_w  = 0.0f;
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const uint32_t best_key = warp_redux_max_u32(lb_key);
            const uint32_t cand_e   = (lb_key == best_key) ? lbe : 1000000u;
            int be = static_cast<int>(warp_redux_min_u32(cand_e));
            const float bv = (best_key != 0u) ? __uint_as_float(best_key - 1u) : -1.0f;
            if (be >= E) be = 0;
            if (lane == k) {
                my_e = be;
                my_w = bv;
            }
            w_sum += bv;
            // Rescan ONLY the single winning lane (compile-time constant r -> 0 spills!)
            if (k + 1 < K && lane == (be & 31)) {
                const int win_r = be >> 5;
                lb_key = 0u;
                lbe    = 1000000u;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r == win_r) keys[r] = 0u;
                    if (keys[r] > lb_key) {
                        lb_key = keys[r];
                        lbe    = static_cast<uint32_t>(lane + r * 32);
                    }
                }
            }
        }

        if (lane < 8) {
            const int slot = t * 8 + lane;
            if (lane < K) {
                const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
                const float cw    = my_w * inv_w;
                sh_slot_exp[slot] = my_e;
                if (t < 4) {
                    atomicOr(&sh_em_lo[my_e], 1u << slot);
                } else {
                    atomicOr(&sh_em_hi[my_e], 1u << (slot - 32));
                }
                tok_weights[slot] = cw;
                if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
            } else {
                tok_weights[slot] = 0.0f;
            }
        }
    } else {
        if (lane == 0) {
            sh_gate_out[warp] = 1.0f;
        }
        if (lane < 8) {
            tok_weights[warp * 8 + lane] = 0.0f;
        }
    }
    __syncthreads();

    // O(1) parallel ballot worklist compaction (exact legacy first-appearance order, coalesced writes!)
    if (warp == 0) {
        const int e0 = sh_slot_exp[lane];
        const int e1 = sh_slot_exp[lane + 32];
        const uint32_t below = (1u << lane) - 1u;
        uint32_t m0_lo = 0u, m0_hi = 0u;
        uint32_t m1_lo = 0u, m1_hi = 0u;
        bool first0 = false;
        bool first1 = false;
        if (e0 >= 0) {
            m0_lo  = sh_em_lo[e0];
            m0_hi  = sh_em_hi[e0];
            first0 = ((m0_lo & below) == 0u);
        }
        if (e1 >= 0) {
            m1_lo  = sh_em_lo[e1];
            m1_hi  = sh_em_hi[e1];
            first1 = (m1_lo == 0u) && ((m1_hi & below) == 0u);
        }
        const uint32_t b0 = __ballot_sync(0xffffffffu, first0);
        const uint32_t b1 = __ballot_sync(0xffffffffu, first1);
        const int u0_cnt = __popc(b0);
        const int u_tot  = u0_cnt + __popc(b1);
        if (first0) {
            const int u = __popc(b0 & below);
            unique_exp[u]   = e0;
            slot_mask_lo[u] = m0_lo;
            slot_mask_hi[u] = m0_hi;
        }
        if (first1) {
            const int u = u0_cnt + __popc(b1 & below);
            unique_exp[u]   = e1;
            slot_mask_lo[u] = m1_lo;
            slot_mask_hi[u] = m1_hi;
        }
        if (lane == 0) {
            *d_u_active = u_tot;
        }
    }
}

// ============================================================================
// Kernel 0-M2 (Wave M2): Single-Launch Fused Router TC-GEMM + Self-Resetting Turnstile
//                        + L2-Hot Coalesced Reduce + Softmax/Top-K (`redux.sync`) + O(1) Ballot
//   - Applies to T in [1..8], E == 256, (H % (256 * SK)) == 0, ws.router_done_ctr != nullptr.
//   - Grid: dim3(16, SK) -> 128 CTAs (SK=8) or 64 CTAs (SK=4), Block: 256T (8 warps).
//   - Eliminates the 2nd kernel launch + grid-drain barrier (`111 us/40L` L1 / `222 us/80L` L2).
//   - Phase 1: `cp.async.cg.16.L2::256B.L2::cache_hint` (W_gate, evict_first) + plain
//     `cp.async.ca.16` (X, L1-cached, hardware zfill) into 0-bank-conflict padded SMEM (`stride 264`),
//     `m16n8k16` BF16 MMA + overlapped `W_sh_gate` dot product (`e_tile == 0`).
//   - Turnstile: 100% CUDA-Graph capture safe self-resetting `router_done_ctr` (`atomicExch(..., 0u)`).
//   - Phase 2 (single last CTA): L2-coherent `ld_cg_f4` coalesced partial reduction (`SK=8` bit-exact
//     with 2-kernel `router_gemm_coalesced + router_ballot_1cta_v2`; `SK=4` 0-shuffle 1x float4/expert)
//     + exact softmax + hardware `redux.sync` Top-K + O(1) parallel SMEM ballot worklist compaction.
// ============================================================================
template <int SK>
__global__ __launch_bounds__(256, 4)
void moe_bf16tc_router_fused_1pass_kernel(
    const __nv_bfloat16* __restrict__ X,                // [T, H] BF16
    const __nv_bfloat16* __restrict__ W_gate,           // [256, H] BF16
    const __nv_bfloat16* __restrict__ W_sh_gate,        // [H] BF16 (nullable -> 1.0f)
    float*               __restrict__ logits_partials,  // [T, 256, SK] FP32 contiguous in SK
    float*               __restrict__ sh_gate_partials, // [T, SK] FP32 contiguous in SK
    float*               __restrict__ sh_gate_out,      // [8] FP32
    uint32_t*            __restrict__ router_done_ctr,  // [1] zero-init once, self-resetting
    int32_t*             __restrict__ d_u_active,       // [1]
    int32_t*             __restrict__ unique_exp,       // [64]
    uint32_t*            __restrict__ slot_mask_lo,     // [64]
    uint32_t*            __restrict__ slot_mask_hi,     // [64]
    float*               __restrict__ tok_weights,      // [64] padded [8, 8]
    int32_t*             __restrict__ raw_exp_out,      // optional [T * K]
    float*               __restrict__ raw_w_out,        // optional [T * K]
    int T, int H, int E, int K
) {
    using namespace moe_bf16tc_detail;
    static_assert(SK == 4 || SK == 8, "SK must be 4 or 8");

    const int e_tile = static_cast<int>(blockIdx.x); // 0..15
    const int sk     = static_cast<int>(blockIdx.y); // 0..SK-1
    const int e_base = e_tile * 16;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    const int k_per_cta = H / SK;
    const int k_beg     = sk * k_per_cta;
    const int k_end     = k_beg + k_per_cta;
    const uint64_t wpol = optc_l2_evict_first_policy();

    union alignas(16) ShRouterFused {
        struct {
            __nv_bfloat16 w[16][264]; // 8,448 B (stride 264 BF16 = 528 B -> 16B aligned, 0 bank conflicts)
            __nv_bfloat16 x[8][264];  // 4,224 B (stride 264 BF16 = 528 B -> 16B aligned, 0 bank conflicts)
        } k;
        float sm[8][16][9];           // 4,608 B (stride 9 -> 0 bank conflicts)
        struct {
            uint32_t em_lo[kMoeBf16TcMaxRouterE]; // 1,024 B
            uint32_t em_hi[kMoeBf16TcMaxRouterE]; // 1,024 B
            int32_t  slot_exp[64];                //   256 B
        } bal;
    };
    __shared__ alignas(16) ShRouterFused sh;
    __shared__ int sh_is_last;

    // ------------------------------------------------------------------------
    // Phase 1: Coalesced BF16 m16n8k16 Router GEMM + W_sh_gate dot (e_tile==0)
    // ------------------------------------------------------------------------
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sdot = 0.0f;
    const bool do_sh_gate = (e_tile == 0) && (W_sh_gate != nullptr) && (warp < T);

    for (int k0 = k_beg; k0 < k_end; k0 += 256) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 256;
            const int wr  = idx >> 5;
            const int wc  = (idx & 31) * 8;
            cp_async_cg_16_evict_256b(
                &sh.k.w[wr][wc],
                W_gate + static_cast<size_t>(e_base + wr) * H + k0 + wc,
                wpol);
        }
        {
            const int x_row      = warp;
            const int x_col      = lane * 8;
            const int x_safe_row = (x_row < T) ? x_row : 0;
            const int src_bytes  = (x_row < T) ? 16 : 0;
            cp_async_ca_16_zfill(
                &sh.k.x[x_row][x_col],
                X + static_cast<size_t>(x_safe_row) * H + k0 + x_col,
                src_bytes);
        }
        cp_async_commit_group();

        uint4 wraw_sh = make_uint4(0u, 0u, 0u, 0u);
        if (do_sh_gate) {
            wraw_sh = ld_global_u4(W_sh_gate + k0 + lane * 8);
        }

        cp_async_wait_group_0();
        __syncthreads();

        if (do_sh_gate) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(&sh.k.x[warp][lane * 8]);
            sdot = fmaf(__uint_as_float(xraw.x << 16),          __uint_as_float(wraw_sh.x << 16),          sdot);
            sdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u),  __uint_as_float(wraw_sh.x & 0xFFFF0000u),  sdot);
            sdot = fmaf(__uint_as_float(xraw.y << 16),          __uint_as_float(wraw_sh.y << 16),          sdot);
            sdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u),  __uint_as_float(wraw_sh.y & 0xFFFF0000u),  sdot);
            sdot = fmaf(__uint_as_float(xraw.z << 16),          __uint_as_float(wraw_sh.z << 16),          sdot);
            sdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u),  __uint_as_float(wraw_sh.z & 0xFFFF0000u),  sdot);
            sdot = fmaf(__uint_as_float(xraw.w << 16),          __uint_as_float(wraw_sh.w << 16),          sdot);
            sdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u),  __uint_as_float(wraw_sh.w & 0xFFFF0000u),  sdot);
        }

        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g][kc + tl * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][kc + tl * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g][kc + 8 + tl * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][kc + 8 + tl * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + tl * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + 8 + tl * 2]);
            mma_bf16(d, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    if (do_sh_gate) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sdot += __shfl_down_sync(0xffffffffu, sdot, o);
        if (lane == 0) {
            sh_gate_partials[warp * SK + sk] = sdot;
        }
    }

    sh.sm[warp][g][tl * 2 + 0]     = d[0];
    sh.sm[warp][g][tl * 2 + 1]     = d[1];
    sh.sm[warp][g + 8][tl * 2 + 0] = d[2];
    sh.sm[warp][g + 8][tl * 2 + 1] = d[3];
    __syncthreads();

    if (tid < T * 16) {
        const int tok = tid >> 4;
        const int er  = tid & 15;
        const float sum = ((sh.sm[0][er][tok] + sh.sm[1][er][tok]) +
                           (sh.sm[2][er][tok] + sh.sm[3][er][tok])) +
                          ((sh.sm[4][er][tok] + sh.sm[5][er][tok]) +
                           (sh.sm[6][er][tok] + sh.sm[7][er][tok]));
        logits_partials[(static_cast<size_t>(tok) * 256 + (e_base + er)) * SK + sk] = sum;
    }

    // ------------------------------------------------------------------------
    // Self-resetting CUDA-Graph-safe turnstile (all 16*SK CTAs -> last CTA only)
    // ------------------------------------------------------------------------
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        constexpr uint32_t kTotalCtas = static_cast<uint32_t>(16 * SK);
        const uint32_t prev = atomicAdd(router_done_ctr, 1u);
        const bool is_last  = (prev == kTotalCtas - 1u);
        if (is_last) {
            atomicExch(router_done_ctr, 0u);
        }
        sh_is_last = is_last ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;
    __threadfence();

    // ------------------------------------------------------------------------
    // Phase 2 (Single Last CTA): L2-CG Coalesced Reduce + Softmax + redux.sync
    //                            Top-K + O(1) Parallel SMEM Ballot Compaction
    // ------------------------------------------------------------------------
    sh.bal.em_lo[tid] = 0u;
    sh.bal.em_hi[tid] = 0u;
    if (tid < 64) sh.bal.slot_exp[tid] = -1;
    __syncthreads();

    const bool has_w_sh_gate = (W_sh_gate != nullptr);

    if (warp < T) {
        const int t = warp;

        float vals[8];
        float mx = -1e30f;

        if constexpr (SK == 8) {
            float4 sg_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (has_w_sh_gate && lane < 2) {
                sg_v = ld_cg_f4(sh_gate_partials + t * 8 + lane * 4);
            }
            const float* pbase = logits_partials + static_cast<size_t>(t) * 256 * 8;
            const int src = ((lane & 15) << 1) | (lane >> 4);
            #pragma unroll
            for (int r = 0; r < 8; r += 2) {
                const float4 v0 = ld_cg_f4(pbase + ((r + 0) * 64 + lane) * 4);
                const float4 v1 = ld_cg_f4(pbase + ((r + 0) * 64 + 32 + lane) * 4);
                const float4 v2 = ld_cg_f4(pbase + ((r + 1) * 64 + lane) * 4);
                const float4 v3 = ld_cg_f4(pbase + ((r + 1) * 64 + 32 + lane) * 4);

                float s0 = (v0.x + v0.y) + (v0.z + v0.w);
                float s1 = (v1.x + v1.y) + (v1.z + v1.w);
                float s2 = (v2.x + v2.y) + (v2.z + v2.w);
                float s3 = (v3.x + v3.y) + (v3.z + v3.w);

                s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
                s3 += __shfl_xor_sync(0xffffffffu, s3, 1);

                const float lv0 = __shfl_sync(0xffffffffu, ((lane & 1) == 0) ? s0 : s1, src);
                const float lv1 = __shfl_sync(0xffffffffu, ((lane & 1) == 0) ? s2 : s3, src);

                vals[r + 0] = isfinite(lv0) ? lv0 : -1e30f;
                vals[r + 1] = isfinite(lv1) ? lv1 : -1e30f;
                mx = fmaxf(mx, fmaxf(vals[r + 0], vals[r + 1]));

                if (r == 0) {
                    if (has_w_sh_gate) {
                        const float bx = __shfl_sync(0xffffffffu, sg_v.x, 1);
                        const float by = __shfl_sync(0xffffffffu, sg_v.y, 1);
                        const float bz = __shfl_sync(0xffffffffu, sg_v.z, 1);
                        const float bw = __shfl_sync(0xffffffffu, sg_v.w, 1);
                        if (lane == 0) {
                            const float sh_sum = ((((((sg_v.x + sg_v.y) + sg_v.z) + sg_v.w) + bx) + by) + bz) + bw;
                            sh_gate_out[t] = 1.0f / (1.0f + __expf(-sh_sum));
                        }
                    } else if (lane == 0) {
                        sh_gate_out[t] = 1.0f;
                    }
                }
            }
        } else {
            // SK == 4: 1x float4 per expert -> 8 coalesced 512B loads/warp, ZERO shuffles!
            float4 sg_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (has_w_sh_gate && lane == 0) {
                sg_v = ld_cg_f4(sh_gate_partials + t * 4);
            }
            const float* pbase = logits_partials + static_cast<size_t>(t) * 256 * 4;
            #pragma unroll
            for (int r = 0; r < 8; r += 2) {
                const float4 v0 = ld_cg_f4(pbase + ((r + 0) * 32 + lane) * 4);
                const float4 v1 = ld_cg_f4(pbase + ((r + 1) * 32 + lane) * 4);
                const float lv0 = (v0.x + v0.y) + (v0.z + v0.w);
                const float lv1 = (v1.x + v1.y) + (v1.z + v1.w);

                vals[r + 0] = isfinite(lv0) ? lv0 : -1e30f;
                vals[r + 1] = isfinite(lv1) ? lv1 : -1e30f;
                mx = fmaxf(mx, fmaxf(vals[r + 0], vals[r + 1]));

                if (r == 0 && lane == 0) {
                    if (has_w_sh_gate) {
                        const float sh_sum = (sg_v.x + sg_v.y) + (sg_v.z + sg_v.w);
                        sh_gate_out[t] = 1.0f / (1.0f + __expf(-sh_sum));
                    } else {
                        sh_gate_out[t] = 1.0f;
                    }
                }
            }
        }

        // Exact `optc` softmax (bit-exact reduction order)
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float p = __expf(vals[r] - mx);
            vals[r] = p;
            sum += p;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv_s = 1.0f / fmaxf(sum, 1e-12f);

        // Convert non-negative finite probs to monotonic uint32 keys (+1 so 0u = masked)
        uint32_t keys[8];
        uint32_t lb_key = 0u;
        uint32_t lbe    = 1000000u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float prob   = vals[r] * inv_s;
            const uint32_t key = __float_as_uint(prob) + 1u;
            keys[r] = key;
            if (key > lb_key) {
                lb_key = key;
                lbe    = static_cast<uint32_t>(lane + r * 32);
            }
        }

        // Hardware `redux.sync` + 1-lane-rescan exact Top-K (tie-break: lower expert id)
        int   my_e  = 0;
        float my_w  = 0.0f;
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const uint32_t best_key = warp_redux_max_u32(lb_key);
            const uint32_t cand_e   = (lb_key == best_key) ? lbe : 1000000u;
            int be = static_cast<int>(warp_redux_min_u32(cand_e));
            const float bv = (best_key != 0u) ? __uint_as_float(best_key - 1u) : -1.0f;
            if (be >= E) be = 0;
            if (lane == k) {
                my_e = be;
                my_w = bv;
            }
            w_sum += bv;
            if (k + 1 < K && lane == (be & 31)) {
                const int win_r = be >> 5;
                lb_key = 0u;
                lbe    = 1000000u;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r == win_r) keys[r] = 0u;
                    if (keys[r] > lb_key) {
                        lb_key = keys[r];
                        lbe    = static_cast<uint32_t>(lane + r * 32);
                    }
                }
            }
        }

        if (lane < 8) {
            const int slot = t * 8 + lane;
            if (lane < K) {
                const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
                const float cw    = my_w * inv_w;
                sh.bal.slot_exp[slot] = my_e;
                if (t < 4) {
                    atomicOr(&sh.bal.em_lo[my_e], 1u << slot);
                } else {
                    atomicOr(&sh.bal.em_hi[my_e], 1u << (slot - 32));
                }
                tok_weights[slot] = cw;
                if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
            } else {
                tok_weights[slot] = 0.0f;
            }
        }
    } else {
        if (lane == 0) {
            sh_gate_out[warp] = 1.0f;
        }
        if (lane < 8) {
            tok_weights[warp * 8 + lane] = 0.0f;
        }
    }
    __syncthreads();

    // O(1) parallel ballot worklist compaction (exact first-appearance order, coalesced writes!)
    if (warp == 0) {
        const int e0 = sh.bal.slot_exp[lane];
        const int e1 = sh.bal.slot_exp[lane + 32];
        const uint32_t below = (1u << lane) - 1u;
        uint32_t m0_lo = 0u, m0_hi = 0u;
        uint32_t m1_lo = 0u, m1_hi = 0u;
        bool first0 = false;
        bool first1 = false;
        if (e0 >= 0) {
            m0_lo  = sh.bal.em_lo[e0];
            m0_hi  = sh.bal.em_hi[e0];
            first0 = ((m0_lo & below) == 0u);
        }
        if (e1 >= 0) {
            m1_lo  = sh.bal.em_lo[e1];
            m1_hi  = sh.bal.em_hi[e1];
            first1 = (m1_lo == 0u) && ((m1_hi & below) == 0u);
        }
        const uint32_t b0 = __ballot_sync(0xffffffffu, first0);
        const uint32_t b1 = __ballot_sync(0xffffffffu, first1);
        const int u0_cnt = __popc(b0);
        const int u_tot  = u0_cnt + __popc(b1);
        if (first0) {
            const int u = __popc(b0 & below);
            unique_exp[u]   = e0;
            slot_mask_lo[u] = m0_lo;
            slot_mask_hi[u] = m0_hi;
        }
        if (first1) {
            const int u = u0_cnt + __popc(b1 & below);
            unique_exp[u]   = e1;
            slot_mask_lo[u] = m1_lo;
            slot_mask_hi[u] = m1_hi;
        }
        if (lane == 0) {
            *d_u_active = u_tot;
        }
    }
}

// ============================================================================
// Wave S1 (Target 2): Single-Launch Fused Router TC-GEMM + Turnstile +
//   Softmax/Top-K + O(1) 128-Bit Ballot Worklist for T = 9..16 (E = 256)
//   - Eliminates 2nd launch (`moe_bf16tc_router_ballot_1cta_v2_t16_kernel`) + grid barrier!
//   - Phase 1: Identical BF16 m16n8k16 GEMM (N_TILES=2, 1.0x W_gate read via cp.async +
//              L2::evict_first) + W_sh_gate dot on e_tile==0 -> bit-identical partials!
//   - Turnstile: Self-resetting CUDA-Graph-safe `router_done_ctr` (`atomicExch(..., 0u)`).
//   - Phase 2 (Last CTA, 8 warps x 2 halves): L2-CG `ld_cg_f4` reduction + exact softmax +
//              `redux.sync` Top-K + O(1) 128-bit parallel ballot compaction -> bit-identical!
// ============================================================================
template <int SK>
__global__ __launch_bounds__(256, 3)
void moe_bf16tc_router_fused_1pass_t16_kernel(
    const __nv_bfloat16* __restrict__ X,                // [T, H] BF16
    const __nv_bfloat16* __restrict__ W_gate,           // [256, H] BF16
    const __nv_bfloat16* __restrict__ W_sh_gate,        // [H] BF16 (nullable -> 1.0f)
    float*               __restrict__ logits_partials,  // [T, 256, SK] FP32 contiguous in SK
    float*               __restrict__ sh_gate_partials, // [T, SK] FP32 contiguous in SK
    float*               __restrict__ sh_gate_out,      // [16] FP32
    uint32_t*            __restrict__ router_done_ctr,  // [1] zero-init once, self-resetting
    int32_t*             __restrict__ d_u_active,       // [1]
    int32_t*             __restrict__ unique_exp,       // [128]
    uint32_t*            __restrict__ slot_mask_lo,     // [128]
    uint32_t*            __restrict__ slot_mask_hi,     // [128]
    uint32_t*            __restrict__ slot_mask_w2,     // [128]
    uint32_t*            __restrict__ slot_mask_w3,     // [128]
    float*               __restrict__ tok_weights,      // [128] padded [16, 8]
    int32_t*             __restrict__ raw_exp_out,      // optional [T * K]
    float*               __restrict__ raw_w_out,        // optional [T * K]
    int T, int H, int E, int K
) {
    using namespace moe_bf16tc_detail;
    static_assert(SK == 4 || SK == 8, "SK must be 4 or 8");

    const int e_tile = static_cast<int>(blockIdx.x); // 0..15
    const int sk     = static_cast<int>(blockIdx.y); // 0..SK-1
    const int e_base = e_tile * 16;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    const int k_per_cta = H / SK;
    const int k_beg     = sk * k_per_cta;
    const int k_end     = k_beg + k_per_cta;
    const uint64_t wpol = optc_l2_evict_first_policy();

    union alignas(16) ShRouterFusedT16 {
        struct {
            __nv_bfloat16 w[16][264]; // 8,448 B (0 bank conflicts)
            __nv_bfloat16 x[16][264]; // 8,448 B (0 bank conflicts)
        } k;
        float sm[8][16][17];          // 8,704 B (stride 17 -> 0 bank conflicts)
        struct {
            uint32_t em[4][kMoeBf16TcMaxRouterE]; // 4,096 B
            int32_t  slot_exp[128];               //   512 B
        } bal;
    };
    __shared__ alignas(16) ShRouterFusedT16 sh;
    __shared__ int sh_is_last;

    // ------------------------------------------------------------------------
    // Phase 1: Coalesced BF16 m16n8k16 Router GEMM (N_TILES=2) + W_sh_gate dot
    // ------------------------------------------------------------------------
    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sdot0 = 0.0f;
    float sdot1 = 0.0f;
    const bool do_sh0 = (e_tile == 0) && (W_sh_gate != nullptr) && (warp < T);
    const bool do_sh1 = (e_tile == 0) && (W_sh_gate != nullptr) && ((warp + 8) < T);

    for (int k0 = k_beg; k0 < k_end; k0 += 256) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 256;
            const int wr  = idx >> 5;
            const int wc  = (idx & 31) * 8;
            cp_async_cg_16_evict_256b(
                &sh.k.w[wr][wc],
                W_gate + static_cast<size_t>(e_base + wr) * H + k0 + wc,
                wpol);
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int x_row      = warp + pass * 8;
            const int x_col      = lane * 8;
            const int x_safe_row = (x_row < T) ? x_row : 0;
            const int src_bytes  = (x_row < T) ? 16 : 0;
            cp_async_ca_16_zfill(
                &sh.k.x[x_row][x_col],
                X + static_cast<size_t>(x_safe_row) * H + k0 + x_col,
                src_bytes);
        }
        cp_async_commit_group();

        uint4 wraw_sh = make_uint4(0u, 0u, 0u, 0u);
        if (do_sh0 || do_sh1) {
            wraw_sh = ld_global_u4(W_sh_gate + k0 + lane * 8);
        }

        cp_async_wait_group_0();
        __syncthreads();

        if (do_sh0) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(&sh.k.x[warp][lane * 8]);
            sdot0 = fmaf(__uint_as_float(xraw.x << 16),          __uint_as_float(wraw_sh.x << 16),          sdot0);
            sdot0 = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u),  __uint_as_float(wraw_sh.x & 0xFFFF0000u),  sdot0);
            sdot0 = fmaf(__uint_as_float(xraw.y << 16),          __uint_as_float(wraw_sh.y << 16),          sdot0);
            sdot0 = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u),  __uint_as_float(wraw_sh.y & 0xFFFF0000u),  sdot0);
            sdot0 = fmaf(__uint_as_float(xraw.z << 16),          __uint_as_float(wraw_sh.z << 16),          sdot0);
            sdot0 = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u),  __uint_as_float(wraw_sh.z & 0xFFFF0000u),  sdot0);
            sdot0 = fmaf(__uint_as_float(xraw.w << 16),          __uint_as_float(wraw_sh.w << 16),          sdot0);
            sdot0 = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u),  __uint_as_float(wraw_sh.w & 0xFFFF0000u),  sdot0);
        }
        if (do_sh1) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(&sh.k.x[warp + 8][lane * 8]);
            sdot1 = fmaf(__uint_as_float(xraw.x << 16),          __uint_as_float(wraw_sh.x << 16),          sdot1);
            sdot1 = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u),  __uint_as_float(wraw_sh.x & 0xFFFF0000u),  sdot1);
            sdot1 = fmaf(__uint_as_float(xraw.y << 16),          __uint_as_float(wraw_sh.y << 16),          sdot1);
            sdot1 = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u),  __uint_as_float(wraw_sh.y & 0xFFFF0000u),  sdot1);
            sdot1 = fmaf(__uint_as_float(xraw.z << 16),          __uint_as_float(wraw_sh.z << 16),          sdot1);
            sdot1 = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u),  __uint_as_float(wraw_sh.z & 0xFFFF0000u),  sdot1);
            sdot1 = fmaf(__uint_as_float(xraw.w << 16),          __uint_as_float(wraw_sh.w << 16),          sdot1);
            sdot1 = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u),  __uint_as_float(wraw_sh.w & 0xFFFF0000u),  sdot1);
        }

        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&sh.k.w[g][kc + tl * 2]);
            const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][kc + tl * 2]);
            const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&sh.k.w[g][kc + 8 + tl * 2]);
            const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][kc + 8 + tl * 2]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + tl * 2]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g][kc + 8 + tl * 2]);
            mma_bf16(d0, a0, a1, a2, a3, b00, b01);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][kc + tl * 2]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sh.k.x[g + 8][kc + 8 + tl * 2]);
            mma_bf16(d1, a0, a1, a2, a3, b10, b11);
        }
        __syncthreads();
    }

    if (do_sh0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sdot0 += __shfl_down_sync(0xffffffffu, sdot0, o);
        if (lane == 0) sh_gate_partials[warp * SK + sk] = sdot0;
    }
    if (do_sh1) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sdot1 += __shfl_down_sync(0xffffffffu, sdot1, o);
        if (lane == 0) sh_gate_partials[(warp + 8) * SK + sk] = sdot1;
    }

    sh.sm[warp][g][tl * 2 + 0]         = d0[0];
    sh.sm[warp][g][tl * 2 + 1]         = d0[1];
    sh.sm[warp][g + 8][tl * 2 + 0]     = d0[2];
    sh.sm[warp][g + 8][tl * 2 + 1]     = d0[3];
    sh.sm[warp][g][8 + tl * 2 + 0]     = d1[0];
    sh.sm[warp][g][8 + tl * 2 + 1]     = d1[1];
    sh.sm[warp][g + 8][8 + tl * 2 + 0] = d1[2];
    sh.sm[warp][g + 8][8 + tl * 2 + 1] = d1[3];
    __syncthreads();

    if (tid < T * 16) {
        const int tok = tid >> 4;
        const int er  = tid & 15;
        const float sum = ((sh.sm[0][er][tok] + sh.sm[1][er][tok]) +
                           (sh.sm[2][er][tok] + sh.sm[3][er][tok])) +
                          ((sh.sm[4][er][tok] + sh.sm[5][er][tok]) +
                           (sh.sm[6][er][tok] + sh.sm[7][er][tok]));
        logits_partials[(static_cast<size_t>(tok) * 256 + (e_base + er)) * SK + sk] = sum;
    }

    // ------------------------------------------------------------------------
    // Self-resetting CUDA-Graph-safe turnstile (all 16*SK CTAs -> last CTA only)
    // ------------------------------------------------------------------------
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        constexpr uint32_t kTotalCtas = static_cast<uint32_t>(16 * SK);
        const uint32_t prev = atomicAdd(router_done_ctr, 1u);
        const bool is_last  = (prev == kTotalCtas - 1u);
        if (is_last) {
            atomicExch(router_done_ctr, 0u);
        }
        sh_is_last = is_last ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;
    __threadfence();

    // ------------------------------------------------------------------------
    // Phase 2 (Single Last CTA): 8 warps x 2 halves -> Softmax + redux.sync
    //                            Top-K + O(1) 128-bit Parallel Ballot Compaction
    // ------------------------------------------------------------------------
    sh.bal.em[0][tid] = 0u;
    sh.bal.em[1][tid] = 0u;
    sh.bal.em[2][tid] = 0u;
    sh.bal.em[3][tid] = 0u;
    if (tid < 128) sh.bal.slot_exp[tid] = -1;
    __syncthreads();

    const bool has_w_sh_gate = (W_sh_gate != nullptr);

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int t = warp + half * 8;
        if (t < T) {
            float vals[8];
            float mx = -1e30f;

            if constexpr (SK == 8) {
                float4 sg_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (has_w_sh_gate && lane < 2) {
                    sg_v = ld_cg_f4(sh_gate_partials + t * 8 + lane * 4);
                }
                const float* pbase = logits_partials + static_cast<size_t>(t) * 256 * 8;
                const int src = ((lane & 15) << 1) | (lane >> 4);
                #pragma unroll
                for (int r = 0; r < 8; r += 2) {
                    const float4 v0 = ld_cg_f4(pbase + ((r + 0) * 64 + lane) * 4);
                    const float4 v1 = ld_cg_f4(pbase + ((r + 0) * 64 + 32 + lane) * 4);
                    const float4 v2 = ld_cg_f4(pbase + ((r + 1) * 64 + lane) * 4);
                    const float4 v3 = ld_cg_f4(pbase + ((r + 1) * 64 + 32 + lane) * 4);

                    float s0 = (v0.x + v0.y) + (v0.z + v0.w);
                    float s1 = (v1.x + v1.y) + (v1.z + v1.w);
                    float s2 = (v2.x + v2.y) + (v2.z + v2.w);
                    float s3 = (v3.x + v3.y) + (v3.z + v3.w);

                    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                    s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
                    s3 += __shfl_xor_sync(0xffffffffu, s3, 1);

                    const float lv0 = __shfl_sync(0xffffffffu, ((lane & 1) == 0) ? s0 : s1, src);
                    const float lv1 = __shfl_sync(0xffffffffu, ((lane & 1) == 0) ? s2 : s3, src);

                    vals[r + 0] = isfinite(lv0) ? lv0 : -1e30f;
                    vals[r + 1] = isfinite(lv1) ? lv1 : -1e30f;
                    mx = fmaxf(mx, fmaxf(vals[r + 0], vals[r + 1]));

                    if (r == 0) {
                        if (has_w_sh_gate) {
                            const float bx = __shfl_sync(0xffffffffu, sg_v.x, 1);
                            const float by = __shfl_sync(0xffffffffu, sg_v.y, 1);
                            const float bz = __shfl_sync(0xffffffffu, sg_v.z, 1);
                            const float bw = __shfl_sync(0xffffffffu, sg_v.w, 1);
                            if (lane == 0) {
                                const float sh_sum = ((((((sg_v.x + sg_v.y) + sg_v.z) + sg_v.w) + bx) + by) + bz) + bw;
                                sh_gate_out[t] = 1.0f / (1.0f + __expf(-sh_sum));
                            }
                        } else if (lane == 0) {
                            sh_gate_out[t] = 1.0f;
                        }
                    }
                }
            } else {
                float4 sg_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (has_w_sh_gate && lane == 0) {
                    sg_v = ld_cg_f4(sh_gate_partials + t * 4);
                }
                const float* pbase = logits_partials + static_cast<size_t>(t) * 256 * 4;
                #pragma unroll
                for (int r = 0; r < 8; r += 2) {
                    const float4 v0 = ld_cg_f4(pbase + ((r + 0) * 32 + lane) * 4);
                    const float4 v1 = ld_cg_f4(pbase + ((r + 1) * 32 + lane) * 4);
                    const float lv0 = (v0.x + v0.y) + (v0.z + v0.w);
                    const float lv1 = (v1.x + v1.y) + (v1.z + v1.w);

                    vals[r + 0] = isfinite(lv0) ? lv0 : -1e30f;
                    vals[r + 1] = isfinite(lv1) ? lv1 : -1e30f;
                    mx = fmaxf(mx, fmaxf(vals[r + 0], vals[r + 1]));

                    if (r == 0 && lane == 0) {
                        if (has_w_sh_gate) {
                            const float sh_sum = (sg_v.x + sg_v.y) + (sg_v.z + sg_v.w);
                            sh_gate_out[t] = 1.0f / (1.0f + __expf(-sh_sum));
                        } else {
                            sh_gate_out[t] = 1.0f;
                        }
                    }
                }
            }

            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

            float sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float p = __expf(vals[r] - mx);
                vals[r] = p;
                sum += p;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float inv_s = 1.0f / fmaxf(sum, 1e-12f);

            uint32_t keys[8];
            uint32_t lb_key = 0u;
            uint32_t lbe    = 1000000u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float prob   = vals[r] * inv_s;
                const uint32_t key = __float_as_uint(prob) + 1u;
                keys[r] = key;
                if (key > lb_key) {
                    lb_key = key;
                    lbe    = static_cast<uint32_t>(lane + r * 32);
                }
            }

            int   my_e  = 0;
            float my_w  = 0.0f;
            float w_sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const uint32_t best_key = warp_redux_max_u32(lb_key);
                const uint32_t cand_e   = (lb_key == best_key) ? lbe : 1000000u;
                int be = static_cast<int>(warp_redux_min_u32(cand_e));
                const float bv = (best_key != 0u) ? __uint_as_float(best_key - 1u) : -1.0f;
                if (be >= E) be = 0;
                if (lane == k) {
                    my_e = be;
                    my_w = bv;
                }
                w_sum += bv;
                if (k + 1 < K && lane == (be & 31)) {
                    const int win_r = be >> 5;
                    lb_key = 0u;
                    lbe    = 1000000u;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r == win_r) keys[r] = 0u;
                        if (keys[r] > lb_key) {
                            lb_key = keys[r];
                            lbe    = static_cast<uint32_t>(lane + r * 32);
                        }
                    }
                }
            }

            if (lane < 8) {
                const int slot = t * 8 + lane;
                if (lane < K) {
                    const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
                    const float cw    = my_w * inv_w;
                    sh.bal.slot_exp[slot] = my_e;
                    atomicOr(&sh.bal.em[t >> 2][my_e], 1u << ((t & 3) * 8 + lane));
                    tok_weights[slot] = cw;
                    if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                    if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
                } else {
                    tok_weights[slot] = 0.0f;
                }
            }
        } else {
            if (lane == 0) sh_gate_out[t] = 1.0f;
            if (lane < 8)  tok_weights[t * 8 + lane] = 0.0f;
        }
    }
    __syncthreads();

    // O(1) parallel 128-bit ballot worklist compaction (exact first-appearance order!)
    if (warp == 0) {
        const uint32_t below = (1u << lane) - 1u;
        const int e0 = sh.bal.slot_exp[lane];
        const int e1 = sh.bal.slot_exp[lane + 32];
        const int e2 = sh.bal.slot_exp[lane + 64];
        const int e3 = sh.bal.slot_exp[lane + 96];

        uint32_t m0[4] = {0u, 0u, 0u, 0u};
        uint32_t m1[4] = {0u, 0u, 0u, 0u};
        uint32_t m2[4] = {0u, 0u, 0u, 0u};
        uint32_t m3[4] = {0u, 0u, 0u, 0u};
        bool f0 = false, f1 = false, f2 = false, f3 = false;

        if (e0 >= 0) {
            m0[0] = sh.bal.em[0][e0]; m0[1] = sh.bal.em[1][e0]; m0[2] = sh.bal.em[2][e0]; m0[3] = sh.bal.em[3][e0];
            f0 = ((m0[0] & below) == 0u);
        }
        if (e1 >= 0) {
            m1[0] = sh.bal.em[0][e1]; m1[1] = sh.bal.em[1][e1]; m1[2] = sh.bal.em[2][e1]; m1[3] = sh.bal.em[3][e1];
            f1 = (m1[0] == 0u) && ((m1[1] & below) == 0u);
        }
        if (e2 >= 0) {
            m2[0] = sh.bal.em[0][e2]; m2[1] = sh.bal.em[1][e2]; m2[2] = sh.bal.em[2][e2]; m2[3] = sh.bal.em[3][e2];
            f2 = ((m2[0] | m2[1]) == 0u) && ((m2[2] & below) == 0u);
        }
        if (e3 >= 0) {
            m3[0] = sh.bal.em[0][e3]; m3[1] = sh.bal.em[1][e3]; m3[2] = sh.bal.em[2][e3]; m3[3] = sh.bal.em[3][e3];
            f3 = ((m3[0] | m3[1] | m3[2]) == 0u) && ((m3[3] & below) == 0u);
        }

        const uint32_t b0 = __ballot_sync(0xffffffffu, f0);
        const uint32_t b1 = __ballot_sync(0xffffffffu, f1);
        const uint32_t b2 = __ballot_sync(0xffffffffu, f2);
        const uint32_t b3 = __ballot_sync(0xffffffffu, f3);
        const int o1    = __popc(b0);
        const int o2    = o1 + __popc(b1);
        const int o3    = o2 + __popc(b2);
        const int u_tot = o3 + __popc(b3);

        if (f0) {
            const int u = __popc(b0 & below);
            unique_exp[u]   = e0;
            slot_mask_lo[u] = m0[0]; slot_mask_hi[u] = m0[1];
            slot_mask_w2[u] = m0[2]; slot_mask_w3[u] = m0[3];
        }
        if (f1) {
            const int u = o1 + __popc(b1 & below);
            unique_exp[u]   = e1;
            slot_mask_lo[u] = m1[0]; slot_mask_hi[u] = m1[1];
            slot_mask_w2[u] = m1[2]; slot_mask_w3[u] = m1[3];
        }
        if (f2) {
            const int u = o2 + __popc(b2 & below);
            unique_exp[u]   = e2;
            slot_mask_lo[u] = m2[0]; slot_mask_hi[u] = m2[1];
            slot_mask_w2[u] = m2[2]; slot_mask_w3[u] = m2[3];
        }
        if (f3) {
            const int u = o3 + __popc(b3 & below);
            unique_exp[u]   = e3;
            slot_mask_lo[u] = m3[0]; slot_mask_hi[u] = m3[1];
            slot_mask_w2[u] = m3[2]; slot_mask_w3[u] = m3[3];
        }
        if (lane == 0) *d_u_active = u_tot;
    }
}

// ============================================================================
// Kernel 0b (D1a): 1-CTA Vectorized Partial Reduce + Softmax/Top-K + 64-bit Ballot Worklist
//   - Grid: 1 CTA, Block: 256T (8 warps = 1 warp/token).
//   - Vectorized float4 L2-hot reads of contiguous [T, E, SK] partials (2x float4 = 1 L2 sector for SK=8!).
//   - Exact `optc` softmax + top-K (tie-break lower expert id) + renorm + sh_gate sigmoid
//     + 64-bit __ballot_sync unique-expert worklist compaction.
// ============================================================================
__global__ __launch_bounds__(256, 1)
void moe_bf16tc_router_ballot_1cta_kernel(
    const float*         __restrict__ logits_partials,  // [T, E, SK] FP32
    const float*         __restrict__ sh_gate_partials, // [T, SK] FP32
    float*               __restrict__ sh_gate_out,      // [8] FP32
    int32_t*             __restrict__ d_u_active,       // [1]
    int32_t*             __restrict__ unique_exp,       // [64]
    uint32_t*            __restrict__ slot_mask_lo,     // [64]
    uint32_t*            __restrict__ slot_mask_hi,     // [64]
    float*               __restrict__ tok_weights,      // [64] padded [8, 8]
    int32_t*             __restrict__ raw_exp_out,      // optional [T * K]
    float*               __restrict__ raw_w_out,        // optional [T * K]
    int T, int E, int K, int SK, int has_w_sh_gate
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    __shared__ int32_t sh_slot_exp[64];
    if (tid < 64) sh_slot_exp[tid] = -1;

    if (warp == 0 && lane < kMoeBf16TcMaxT) {
        if (lane < T && has_w_sh_gate) {
            const float* sp = sh_gate_partials + lane * SK;
            float sdot = 0.0f;
            for (int s = 0; s < SK; ++s) sdot += sp[s];
            sh_gate_out[lane] = 1.0f / (1.0f + __expf(-sdot));
        } else {
            sh_gate_out[lane] = 1.0f;
        }
    }

    if (warp < T) {
        const int t = warp;
        float vals[8];
        float mx = -1e30f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = lane + r * 32;
            float lv = -1e30f;
            if (e < E) {
                const float* ep = logits_partials + (static_cast<size_t>(t) * E + e) * SK;
                if (SK == 8) {
                    const float4* p4 = reinterpret_cast<const float4*>(ep);
                    const float4 v0 = p4[0];
                    const float4 v1 = p4[1];
                    lv = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
                } else if ((SK & 3) == 0) {
                    const float4* p4 = reinterpret_cast<const float4*>(ep);
                    const int n4 = SK >> 2;
                    lv = 0.0f;
                    for (int s4 = 0; s4 < n4; ++s4) {
                        const float4 v = p4[s4];
                        lv += (v.x + v.y) + (v.z + v.w);
                    }
                } else {
                    lv = 0.0f;
                    for (int s = 0; s < SK; ++s) {
                        lv += ep[s];
                    }
                }
            }
            vals[r] = isfinite(lv) ? lv : -1e30f;
            mx = fmaxf(mx, vals[r]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = lane + r * 32;
            const float p = (e < E) ? __expf(vals[r] - mx) : 0.0f;
            vals[r] = p;
            sum += p;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv_s = 1.0f / fmaxf(sum, 1e-12f);
        #pragma unroll
        for (int r = 0; r < 8; ++r) vals[r] *= inv_s;

        // Exact `optc` router_topk_sort_1cta_kernel top-K selection (tie-break: lower expert id)
        int   my_e  = 0;
        float my_w  = 0.0f;
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bv = -1.0f;
            int   be = 1000000;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int e = lane + r * 32;
                if (vals[r] > bv || (vals[r] == bv && e < be)) { bv = vals[r]; be = e; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int   oe = __shfl_xor_sync(0xffffffffu, be, o);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
            }
            if (be >= E) be = 0;
            if (lane == k) {
                my_e = be;
                my_w = bv;
            }
            w_sum += bv;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (lane + r * 32 == be) vals[r] = -2.0f;
            }
        }

        if (lane < 8) {
            if (lane < K) {
                const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
                const float cw    = my_w * inv_w;
                sh_slot_exp[t * 8 + lane] = my_e;
                tok_weights[t * 8 + lane] = cw;
                if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
            } else {
                tok_weights[t * 8 + lane] = 0.0f;
            }
        }
    } else if (lane < 8) {
        tok_weights[warp * 8 + lane] = 0.0f;
    }
    __syncthreads();

    if (warp == 0) {
        const int lo = sh_slot_exp[lane];
        const int hi = sh_slot_exp[lane + 32];
        uint64_t remaining = static_cast<uint64_t>(__ballot_sync(0xffffffffu, lo >= 0)) |
                             (static_cast<uint64_t>(__ballot_sync(0xffffffffu, hi >= 0)) << 32);
        int u = 0;
        while (remaining != 0ULL) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xffffffffu, (s < 32) ? lo : hi, s & 31);
            const uint32_t m0 = __ballot_sync(0xffffffffu, lo == e);
            const uint32_t m1 = __ballot_sync(0xffffffffu, hi == e);
            const uint64_t mask = static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32);
            remaining &= ~mask;
            if (lane == 0) {
                unique_exp[u]   = e;
                slot_mask_lo[u] = m0;
                slot_mask_hi[u] = m1;
            }
            ++u;
        }
        if (lane == 0) {
            *d_u_active = u;
        }
    }
}

// ============================================================================
// Kernel 0 (Legacy): Fused Single-Launch Router TC-GEMM + Softmax/Top-K + 64-bit Ballot Worklist
//   - Grid: dim3(E / 16, SK), Block: 256T (8 warps) -> 128 CTAs for E=256, H=2048 (SK=8).
//   - Zero SMEM for X/W_gate: direct register m16n8k16 MMA (1x uint4/lane per 256-K chunk!).
//   - Self-resetting lock-free turnstile: last retiring CTA executes exact `optc`
//     softmax + top-K + tie-break + renorm across 8 parallel warps + 64-bit `__ballot_sync`
//     unique-expert worklist compaction (ZERO global histogram/sort!).
//   - Also fuses `W_sh_gate` dot product + sigmoid into `sh_gate[0..T-1]` at ~0 extra cost!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void moe_bf16tc_router_worklist_kernel(
    const __nv_bfloat16* __restrict__ X,                // [T, H] BF16
    const __nv_bfloat16* __restrict__ W_gate,           // [E, H] BF16
    const __nv_bfloat16* __restrict__ W_sh_gate,        // [H] BF16 (nullable -> 1.0f)
    float*               __restrict__ logits_partials,  // [T, SK, E] FP32
    float*               __restrict__ sh_gate_partials, // [SK, 8] FP32
    float*               __restrict__ sh_gate_out,      // [8] FP32
    uint32_t*            __restrict__ router_done_ctr,  // [1] zero-init, self-resetting
    int32_t*             __restrict__ d_u_active,       // [1]
    int32_t*             __restrict__ unique_exp,       // [64]
    uint32_t*            __restrict__ slot_mask_lo,     // [64]
    uint32_t*            __restrict__ slot_mask_hi,     // [64]
    float*               __restrict__ tok_weights,      // [64] padded [8, 8]
    int32_t*             __restrict__ raw_exp_out,      // optional [T * K]
    float*               __restrict__ raw_w_out,        // optional [T * K]
    int T, int H, int E, int K, int SK
) {
    using namespace moe_bf16tc_detail;

    const int e_tile = static_cast<int>(blockIdx.x);
    const int sk_id  = static_cast<int>(blockIdx.y);
    const int e_base = e_tile * 16;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    const int n_k32_total = H >> 5;                 // H / 32
    const int k32_beg     = (sk_id * n_k32_total) / SK;
    const int k32_end     = ((sk_id + 1) * n_k32_total) / SK;

    const uint64_t wpol = optc_l2_evict_first_policy();
    const __nv_bfloat16* wr0 = W_gate + static_cast<size_t>(e_base + g) * H;
    const __nv_bfloat16* wr1 = W_gate + static_cast<size_t>(e_base + g + 8) * H;
    const __nv_bfloat16* xr  = (g < T) ? (X + static_cast<size_t>(g) * H) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k32 = k32_beg + warp; k32 < k32_end; k32 += 8) {
        const int col = k32 * 32 + tl * 8;
        const uint4 w0 = ldg_stream_na_256b_u4(wr0 + col, wpol);
        const uint4 w1 = ldg_stream_na_256b_u4(wr1 + col, wpol);
        const uint4 xv = (xr != nullptr) ? ld_global_u4(xr + col) : make_uint4(0u, 0u, 0u, 0u);
        mma_bf16(d, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_bf16(d, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }

    // Optional fused shared_expert_gate partial dot product in e_tile == 0 (zero extra launch!)
    if (e_tile == 0 && W_sh_gate != nullptr && warp < T) {
        const __nv_bfloat16* x_tok = X + static_cast<size_t>(warp) * H;
        float sdot = 0.0f;
        for (int k32 = k32_beg; k32 < k32_end; k32 += 8) {
            const int col = k32 * 32 + lane * 8;
            if (col < k32_end * 32) {
                const uint4 xraw = ld_global_u4(x_tok + col);
                const uint4 wraw = ld_global_u4(W_sh_gate + col);
                sdot = fmaf(__uint_as_float(xraw.x << 16),          __uint_as_float(wraw.x << 16),          sdot);
                sdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u),  __uint_as_float(wraw.x & 0xFFFF0000u),  sdot);
                sdot = fmaf(__uint_as_float(xraw.y << 16),          __uint_as_float(wraw.y << 16),          sdot);
                sdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u),  __uint_as_float(wraw.y & 0xFFFF0000u),  sdot);
                sdot = fmaf(__uint_as_float(xraw.z << 16),          __uint_as_float(wraw.z << 16),          sdot);
                sdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u),  __uint_as_float(wraw.z & 0xFFFF0000u),  sdot);
                sdot = fmaf(__uint_as_float(xraw.w << 16),          __uint_as_float(wraw.w << 16),          sdot);
                sdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u),  __uint_as_float(wraw.w & 0xFFFF0000u),  sdot);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sdot += __shfl_down_sync(0xffffffffu, sdot, o);
        if (lane == 0) {
            sh_gate_partials[sk_id * kMoeBf16TcMaxT + warp] = sdot;
        }
    }

    __shared__ float   sh_red[8][16][9]; // 4.6 KB, stride 9 = zero bank conflicts
    __shared__ int32_t sh_slot_exp[64];
    __shared__ int     sh_is_last;

    sh_red[warp][g][tl * 2 + 0]     = d[0];
    sh_red[warp][g][tl * 2 + 1]     = d[1];
    sh_red[warp][g + 8][tl * 2 + 0] = d[2];
    sh_red[warp][g + 8][tl * 2 + 1] = d[3];
    if (tid < 64) sh_slot_exp[tid] = -1;
    __syncthreads();

    if (tid < T * 16) {
        const int tok = tid >> 4;
        const int er  = tid & 15;
        const float sum = ((sh_red[0][er][tok] + sh_red[1][er][tok]) +
                           (sh_red[2][er][tok] + sh_red[3][er][tok])) +
                          ((sh_red[4][er][tok] + sh_red[5][er][tok]) +
                           (sh_red[6][er][tok] + sh_red[7][er][tok]));
        logits_partials[(static_cast<size_t>(tok) * SK + sk_id) * E + (e_base + er)] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(gridDim.y);
        const uint32_t done = atomicAdd(router_done_ctr, 1u) + 1u;
        const bool is_last = (done == total_ctas);
        if (is_last) atomicExch(router_done_ctr, 0u);
        sh_is_last = is_last ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;
    __threadfence();

    // Last retiring CTA: finalize sh_gate[0..T-1] + 8-warp parallel softmax/top-K + 64-bit ballot worklist!
    if (warp == 0 && lane < kMoeBf16TcMaxT) {
        if (lane < T && W_sh_gate != nullptr) {
            float sdot = 0.0f;
            for (int s = 0; s < SK; ++s) {
                sdot += ld_cg_f32(sh_gate_partials + s * kMoeBf16TcMaxT + lane);
            }
            sh_gate_out[lane] = 1.0f / (1.0f + __expf(-sdot));
        } else {
            sh_gate_out[lane] = 1.0f;
        }
    }

    if (warp < T) {
        const int t = warp;
        float vals[8];
        float mx = -1e30f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = lane + r * 32;
            float lv = -1e30f;
            if (e < E) {
                lv = 0.0f;
                for (int s = 0; s < SK; ++s) {
                    lv += ld_cg_f32(logits_partials + (static_cast<size_t>(t) * SK + s) * E + e);
                }
            }
            vals[r] = isfinite(lv) ? lv : -1e30f;
            mx = fmaxf(mx, vals[r]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = lane + r * 32;
            const float p = (e < E) ? __expf(vals[r] - mx) : 0.0f;
            vals[r] = p;
            sum += p;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv_s = 1.0f / fmaxf(sum, 1e-12f);
        #pragma unroll
        for (int r = 0; r < 8; ++r) vals[r] *= inv_s;

        // Exact `optc` router_topk_sort_1cta_kernel top-K selection (tie-break: lower expert id)
        int   my_e  = 0;
        float my_w  = 0.0f;
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bv = -1.0f;
            int   be = 1000000;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int e = lane + r * 32;
                if (vals[r] > bv || (vals[r] == bv && e < be)) { bv = vals[r]; be = e; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int   oe = __shfl_xor_sync(0xffffffffu, be, o);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
            }
            if (be >= E) be = 0;
            if (lane == k) {
                my_e = be;
                my_w = bv;
            }
            w_sum += bv;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (lane + r * 32 == be) vals[r] = -2.0f;
            }
        }

        if (lane < 8) {
            if (lane < K) {
                const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
                const float cw    = my_w * inv_w;
                sh_slot_exp[t * 8 + lane] = my_e;
                tok_weights[t * 8 + lane] = cw;
                if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
            } else {
                tok_weights[t * 8 + lane] = 0.0f;
            }
        }
    } else if (lane < 8) {
        tok_weights[warp * 8 + lane] = 0.0f;
    }
    __syncthreads();

    // Warp 0: 64-bit __ballot_sync unique-expert worklist builder (zero global histogram/sort!)
    if (warp == 0) {
        const int lo = sh_slot_exp[lane];      // slots 0..31  (tokens 0..3, ranks 0..7)
        const int hi = sh_slot_exp[lane + 32]; // slots 32..63 (tokens 4..7, ranks 0..7)
        uint64_t remaining = static_cast<uint64_t>(__ballot_sync(0xffffffffu, lo >= 0)) |
                             (static_cast<uint64_t>(__ballot_sync(0xffffffffu, hi >= 0)) << 32);
        int u = 0;
        while (remaining != 0ULL) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xffffffffu, (s < 32) ? lo : hi, s & 31);
            const uint32_t m0 = __ballot_sync(0xffffffffu, lo == e);
            const uint32_t m1 = __ballot_sync(0xffffffffu, hi == e);
            const uint64_t mask = static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32);
            remaining &= ~mask;
            if (lane == 0) {
                unique_exp[u]   = e;
                slot_mask_lo[u] = m0;
                slot_mask_hi[u] = m1;
            }
            ++u;
        }
        if (lane == 0) {
            *d_u_active = u;
        }
    }
}

// ============================================================================
// Kernel 1 (D1b v2): 2x-Row Higher-Reuse BF16-Act x NVFP4 Gate+Up + Fused SwiGLU (`m16n8k16`)
//   - Grid: dim3(I / 16, U_grid) (2,048 CTAs for I=512, U_grid=64 -> halves CTA launch/tail waste!).
//   - Block: 256T (8 warps = 2 row-tiles of 8 Gate + 8 Up sharing the SAME X[T, H] in swizzled SMEM).
//   - Cuts redundant global X loads by 2x, upgrades X loads to 100%-coalesced 512B/warp (active tokens only),
//     double-buffers Wg/Wu + X global loads against m16n8k16 MMA, and frees 16-32 regs (0B spills!).
// ============================================================================
template <int FIXED_H = 0>
__global__ __launch_bounds__(256, 3)
void moe_bf16tc_gu_swiglu_v2_kernel(
    const __nv_bfloat16* __restrict__ X,            // [T, H] exact BF16
    const uint64_t*      __restrict__ Wg_q4,        // [E, I, H/16]
    const uint8_t*       __restrict__ Wg_s1,        // [E, I, H/16]
    const float*         __restrict__ Wg_s2,        // [E]
    const uint64_t*      __restrict__ Wu_q4,        // [E, I, H/16]
    const uint8_t*       __restrict__ Wu_s1,        // [E, I, H/16]
    const float*         __restrict__ Wu_s2,        // [E]
    const int32_t*       __restrict__ d_u_active,   // [1]
    const int32_t*       __restrict__ unique_exp,   // [64]
    const uint32_t*      __restrict__ slot_mask_lo, // [64]
    const uint32_t*      __restrict__ slot_mask_hi, // [64]
    __nv_bfloat16*       __restrict__ Mid_bf16,     // [64, I]
    int T, int H_arg, int I
) {
    using namespace moe_bf16tc_detail;

    const int u = static_cast<int>(blockIdx.y);
    if (u >= __ldg(d_u_active)) return;

    const int H        = (FIXED_H > 0) ? FIXED_H : H_arg;
    const int tile     = static_cast<int>(blockIdx.x);
    const int row_base = tile * 16;
    if (row_base >= I) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3
    const int rh   = warp >> 2;                     // 0..1 (row half: 0..7 or 8..15)
    const int kw   = warp & 3;                      // 0..3 (K-slice within 512-K tile)

    const int e = __ldg(unique_exp + u);
    const uint64_t mask = static_cast<uint64_t>(__ldg(slot_mask_lo + u)) |
                          (static_cast<uint64_t>(__ldg(slot_mask_hi + u)) << 32);

    // Coalesced 32-lane warp-per-token X loader (only active tokens issue global reads!)
    const bool load_tok_on = (warp < T) && (((mask >> (8 * warp)) & 0xffu) != 0u);
    const __nv_bfloat16* x_load_row = load_tok_on ? (X + static_cast<size_t>(warp) * H) : nullptr;

    const size_t cb = static_cast<size_t>(H >> 1);
    const size_t sb = static_cast<size_t>(H >> 4);
    const size_t row_idx = static_cast<size_t>(e) * I + row_base + rh * 8 + g;
    const uint8_t* wg_q = reinterpret_cast<const uint8_t*>(Wg_q4) + row_idx * cb;
    const uint8_t* wg_s = Wg_s1 + row_idx * sb;
    const uint8_t* wu_q = reinterpret_cast<const uint8_t*>(Wu_q4) + row_idx * cb;
    const uint8_t* wu_s = Wu_s1 + row_idx * sb;
    const uint64_t wpol = optc_l2_evict_first_policy();

    // 16 KB double-buffered bank-conflict-free X tile, unioned with 4 KB epilogue reduction buffer
    union alignas(16) ShGuV2 {
        uint4 x[2][8][64];     // [stage][tok 0..7][64 uint4 = 512 BF16] = 16 KB
        float red[2][4][32][4]; // [rh 0..1][kw 0..3][lane][4] = 4 KB
    };
    __shared__ alignas(16) ShGuV2 sh;

    const int c_local = 4 * kw + tl;

    auto fetch_x_regs = [&](int k0, uint4& x0, uint4& x1) {
        if (x_load_row != nullptr) {
            x0 = ld_global_u4(x_load_row + k0 + lane * 8);
            x1 = ld_global_u4(x_load_row + k0 + (lane + 32) * 8);
        } else {
            x0 = make_uint4(0u, 0u, 0u, 0u);
            x1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_x_regs = [&](int st, const uint4& x0, const uint4& x1) {
        sh.x[st][warp][swiz_x_idx4(warp, lane)]      = x0;
        sh.x[st][warp][swiz_x_idx4(warp, lane + 32)] = x1;
    };

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (FIXED_H > 0) {
        constexpr int N_TILES = FIXED_H / 512;
        uint4 x0, x1;
        fetch_x_regs(0, x0, x1);
        ChunkNvfp4 nxt0 = load_nvfp4_chunk(wg_q, wg_s, c_local, wpol);
        ChunkNvfp4 nxt1 = load_nvfp4_chunk(wu_q, wu_s, c_local, wpol);
        store_x_regs(0, x0, x1);
        __syncthreads();

        #pragma unroll 1
        for (int it = 0; it < N_TILES; ++it) {
            const int st = it & 1;
            const ChunkNvfp4 cur0 = nxt0;
            const ChunkNvfp4 cur1 = nxt1;
            uint4 xpf0, xpf1;
            if (it + 1 < N_TILES) {
                fetch_x_regs((it + 1) * 512, xpf0, xpf1);
                nxt0 = load_nvfp4_chunk(wg_q, wg_s, (it + 1) * 16 + c_local, wpol);
                nxt1 = load_nvfp4_chunk(wu_q, wu_s, (it + 1) * 16 + c_local, wpol);
            }
            mma_chunk_nvfp4_smem_x(cur0, cur1, sh.x[st], g, c_local, d);
            if (it + 1 < N_TILES) {
                store_x_regs(st ^ 1, xpf0, xpf1);
                __syncthreads();
            }
        }
    } else {
        const int n_tiles = H >> 9; // H / 512
        if (n_tiles > 0) {
            uint4 x0, x1;
            fetch_x_regs(0, x0, x1);
            ChunkNvfp4 nxt0 = load_nvfp4_chunk(wg_q, wg_s, c_local, wpol);
            ChunkNvfp4 nxt1 = load_nvfp4_chunk(wu_q, wu_s, c_local, wpol);
            store_x_regs(0, x0, x1);
            __syncthreads();

            for (int it = 0; it < n_tiles; ++it) {
                const int st = it & 1;
                const ChunkNvfp4 cur0 = nxt0;
                const ChunkNvfp4 cur1 = nxt1;
                uint4 xpf0, xpf1;
                if (it + 1 < n_tiles) {
                    fetch_x_regs((it + 1) * 512, xpf0, xpf1);
                    nxt0 = load_nvfp4_chunk(wg_q, wg_s, (it + 1) * 16 + c_local, wpol);
                    nxt1 = load_nvfp4_chunk(wu_q, wu_s, (it + 1) * 16 + c_local, wpol);
                }
                mma_chunk_nvfp4_smem_x(cur0, cur1, sh.x[st], g, c_local, d);
                if (it + 1 < n_tiles) {
                    store_x_regs(st ^ 1, xpf0, xpf1);
                    __syncthreads();
                }
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int v = 0; v < 4; ++v) sh.red[rh][kw][lane][v] = d[v];
    __syncthreads();

    if (kw == 0) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ww = 0; ww < 4; ++ww) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += sh.red[rh][ww][lane][v];
        }
        const float s2g = __ldg(Wg_s2 + e);
        const float s2u = __ldg(Wu_s2 + e);
        const float g0 = s[0] * s2g;
        const float g1 = s[1] * s2g;
        const float u0 = s[2] * s2u;
        const float u1 = s[3] * s2u;

        const int p  = row_base + rh * 8 + g;
        const int n0 = 2 * tl;
        const int n1 = 2 * tl + 1;

        uint32_t km0 = (n0 < T) ? (static_cast<uint32_t>(mask >> (8 * n0)) & 0xffu) : 0u;
        if (km0 != 0u) {
            const __nv_bfloat16 a0 = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
            while (km0 != 0u) {
                const int k = __ffs(static_cast<int>(km0)) - 1;
                km0 &= km0 - 1u;
                Mid_bf16[(static_cast<size_t>(n0) * 8 + k) * I + p] = a0;
            }
        }
        uint32_t km1 = (n1 < T) ? (static_cast<uint32_t>(mask >> (8 * n1)) & 0xffu) : 0u;
        if (km1 != 0u) {
            const __nv_bfloat16 a1 = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
            while (km1 != 0u) {
                const int k = __ffs(static_cast<int>(km1)) - 1;
                km1 &= km1 - 1u;
                Mid_bf16[(static_cast<size_t>(n1) * 8 + k) * I + p] = a1;
            }
        }
    }
}

// ============================================================================
// Kernel 1-Stream (Wave G3): Low-Register Streaming-X BF16-Act x NVFP4 Gate+Up + Fused SwiGLU
//   - Supports BOTH N_TILES=1 (T <= 8, 8 CTAs/SM target) and N_TILES=2 (9 <= T <= 16, 6-8 CTAs/SM!).
//   - Double-buffers ONLY NVFP4 weight chunks (Wg, Wu); loads L1/L2-hot BF16 X on-the-fly per word.
//   - Uniform CTA-level `has_lo` / `has_hi` guards skip 50% of MMAs for single-half experts (~85% at T=16!).
// ============================================================================
template <int FIXED_H = 0, int N_TILES = 2>
__global__ __launch_bounds__(128, N_TILES == 1 ? 8 : 6)
void moe_bf16tc_gu_swiglu_stream_kernel(
    const __nv_bfloat16* __restrict__ X,            // [T, H] exact BF16
    const uint64_t*      __restrict__ Wg_q4,        // [E, I, H/16]
    const uint8_t*       __restrict__ Wg_s1,        // [E, I, H/16]
    const float*         __restrict__ Wg_s2,        // [E]
    const uint64_t*      __restrict__ Wu_q4,        // [E, I, H/16]
    const uint8_t*       __restrict__ Wu_s1,        // [E, I, H/16]
    const float*         __restrict__ Wu_s2,        // [E]
    const int32_t*       __restrict__ d_u_active,   // [1]
    const int32_t*       __restrict__ unique_exp,   // [128]
    const uint32_t*      __restrict__ slot_mask_lo, // [128]
    const uint32_t*      __restrict__ slot_mask_hi, // [128]
    const uint32_t*      __restrict__ slot_mask_w2, // [128] (used iff N_TILES == 2)
    const uint32_t*      __restrict__ slot_mask_w3, // [128] (used iff N_TILES == 2)
    __nv_bfloat16*       __restrict__ Mid_bf16,     // [128, I]
    int T, int H_arg, int I
) {
    using namespace moe_bf16tc_detail;

    const int u = static_cast<int>(blockIdx.y);
    if (u >= __ldg(d_u_active)) return;

    constexpr int UP_WARPS = 4;
    const int H        = (FIXED_H > 0) ? FIXED_H : H_arg;
    const int tile     = static_cast<int>(blockIdx.x);
    const int row_base = tile * 8;
    if (row_base >= I) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31; // 0..31
    const int g    = lane >> 2;                          // 0..7
    const int tl   = lane & 3;                           // 0..3

    const int e = __ldg(unique_exp + u);
    const uint64_t mask_lo = static_cast<uint64_t>(__ldg(slot_mask_lo + u)) |
                             (static_cast<uint64_t>(__ldg(slot_mask_hi + u)) << 32);
    const uint64_t mask_hi = (N_TILES == 2)
        ? (static_cast<uint64_t>(__ldg(slot_mask_w2 + u)) |
           (static_cast<uint64_t>(__ldg(slot_mask_w3 + u)) << 32))
        : 0ULL;

    const bool has_lo = (mask_lo != 0ULL);
    const bool has_hi = (N_TILES == 2) && (mask_hi != 0ULL);

    const bool on0 = (g < T) && (((mask_lo >> (8 * g)) & 0xffu) != 0u);
    const __nv_bfloat16* xrow0 = on0 ? (X + static_cast<size_t>(g) * H) : nullptr;
    const bool on1 = (N_TILES == 2) && ((g + 8) < T) && (((mask_hi >> (8 * g)) & 0xffu) != 0u);
    const __nv_bfloat16* xrow1 = on1 ? (X + static_cast<size_t>(g + 8) * H) : nullptr;

    const size_t cb = static_cast<size_t>(H >> 1);
    const size_t sb = static_cast<size_t>(H >> 4);
    const size_t row_idx = static_cast<size_t>(e) * I + row_base + g;
    const uint8_t* wg_q = reinterpret_cast<const uint8_t*>(Wg_q4) + row_idx * cb;
    const uint8_t* wg_s = Wg_s1 + row_idx * sb;
    const uint8_t* wu_q = reinterpret_cast<const uint8_t*>(Wu_q4) + row_idx * cb;
    const uint8_t* wu_s = Wu_s1 + row_idx * sb;
    const uint64_t wpol = optc_l2_evict_first_policy();

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (FIXED_H > 0) {
        constexpr int UP_ITERS = (FIXED_H / 128) / UP_WARPS;
        ChunkNvfp4 nxt0 = load_nvfp4_chunk(wg_q, wg_s, 4 * warp + tl, wpol);
        ChunkNvfp4 nxt1 = load_nvfp4_chunk(wu_q, wu_s, 4 * warp + tl, wpol);
        #pragma unroll
        for (int it = 0; it < UP_ITERS; ++it) {
            const int c = 4 * (warp + it * UP_WARPS) + tl;
            const ChunkNvfp4 cur0 = nxt0;
            const ChunkNvfp4 cur1 = nxt1;
            if (it + 1 < UP_ITERS) {
                const int cn = 4 * (warp + (it + 1) * UP_WARPS) + tl;
                nxt0 = load_nvfp4_chunk(wg_q, wg_s, cn, wpol);
                nxt1 = load_nvfp4_chunk(wu_q, wu_s, cn, wpol);
            }
            mma_chunk_nvfp4_stream_x<N_TILES>(cur0, cur1, xrow0, xrow1, c, has_lo, has_hi, d0, d1);
        }
    } else {
        const int n_groups128 = H >> 7;
        const int n_iters = (n_groups128 - warp + UP_WARPS - 1) / UP_WARPS;
        if (n_iters > 0) {
            ChunkNvfp4 nxt0 = load_nvfp4_chunk(wg_q, wg_s, 4 * warp + tl, wpol);
            ChunkNvfp4 nxt1 = load_nvfp4_chunk(wu_q, wu_s, 4 * warp + tl, wpol);
            for (int it = 0; it < n_iters; ++it) {
                const int c = 4 * (warp + it * UP_WARPS) + tl;
                const ChunkNvfp4 cur0 = nxt0;
                const ChunkNvfp4 cur1 = nxt1;
                if (it + 1 < n_iters) {
                    const int cn = 4 * (warp + (it + 1) * UP_WARPS) + tl;
                    nxt0 = load_nvfp4_chunk(wg_q, wg_s, cn, wpol);
                    nxt1 = load_nvfp4_chunk(wu_q, wu_s, cn, wpol);
                }
                mma_chunk_nvfp4_stream_x<N_TILES>(cur0, cur1, xrow0, xrow1, c, has_lo, has_hi, d0, d1);
            }
        }
    }

    __shared__ float red[UP_WARPS][32][4 * N_TILES];
    #pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d0[v];
    if constexpr (N_TILES == 2) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][4 + v] = d1[v];
    }
    __syncthreads();

    if (warp == 0) {
        const float s2g = __ldg(Wg_s2 + e);
        const float s2u = __ldg(Wu_s2 + e);
        const int p = row_base + g;

        if (has_lo) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ww = 0; ww < UP_WARPS; ++ww) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
            }
            const float g0 = s[0] * s2g;
            const float g1 = s[1] * s2g;
            const float u0 = s[2] * s2u;
            const float u1 = s[3] * s2u;
            const int n0 = 2 * tl;
            const int n1 = 2 * tl + 1;

            uint32_t km0 = (n0 < T) ? (static_cast<uint32_t>(mask_lo >> (8 * n0)) & 0xffu) : 0u;
            if (km0 != 0u) {
                const __nv_bfloat16 a0 = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
                while (km0 != 0u) {
                    const int k = __ffs(static_cast<int>(km0)) - 1;
                    km0 &= km0 - 1u;
                    Mid_bf16[(static_cast<size_t>(n0) * 8 + k) * I + p] = a0;
                }
            }
            uint32_t km1 = (n1 < T) ? (static_cast<uint32_t>(mask_lo >> (8 * n1)) & 0xffu) : 0u;
            if (km1 != 0u) {
                const __nv_bfloat16 a1 = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
                while (km1 != 0u) {
                    const int k = __ffs(static_cast<int>(km1)) - 1;
                    km1 &= km1 - 1u;
                    Mid_bf16[(static_cast<size_t>(n1) * 8 + k) * I + p] = a1;
                }
            }
        }

        if constexpr (N_TILES == 2) {
            if (has_hi) {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int ww = 0; ww < UP_WARPS; ++ww) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][4 + v];
                }
                const float g0 = s[0] * s2g;
                const float g1 = s[1] * s2g;
                const float u0 = s[2] * s2u;
                const float u1 = s[3] * s2u;
                const int n0 = 8 + 2 * tl;
                const int n1 = 8 + 2 * tl + 1;

                uint32_t km0 = (n0 < T) ? (static_cast<uint32_t>(mask_hi >> (8 * (2 * tl))) & 0xffu) : 0u;
                if (km0 != 0u) {
                    const __nv_bfloat16 a0 = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
                    while (km0 != 0u) {
                        const int k = __ffs(static_cast<int>(km0)) - 1;
                        km0 &= km0 - 1u;
                        Mid_bf16[(static_cast<size_t>(n0) * 8 + k) * I + p] = a0;
                    }
                }
                uint32_t km1 = (n1 < T) ? (static_cast<uint32_t>(mask_hi >> (8 * (2 * tl + 1))) & 0xffu) : 0u;
                if (km1 != 0u) {
                    const __nv_bfloat16 a1 = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
                    while (km1 != 0u) {
                        const int k = __ffs(static_cast<int>(km1)) - 1;
                        km1 &= km1 - 1u;
                        Mid_bf16[(static_cast<size_t>(n1) * 8 + k) * I + p] = a1;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel 1 (Legacy): Exact BF16-Act x NVFP4 Gate+Up + Fused SwiGLU (`m16n8k16`)
//   - Grid: dim3(I / 8, U_grid), Block: 128T (4 warps), 6 CTAs/SM target, 0 spills!
//   - Each CTA computes 8 output channels of BOTH Gate (MMA rows 0..7) and Up (MMA rows 8..15)
//     for 1 unique expert across all active tokens simultaneously -> ZERO shuffle for SwiGLU!
//   - Streams Wg and Wu ONCE per active unique expert with L1::no_allocate + L2::evict_first.
// ============================================================================
template <int FIXED_H = 0>
__global__ __launch_bounds__(128, 6)
void moe_bf16tc_gu_swiglu_kernel(
    const __nv_bfloat16* __restrict__ X,            // [T, H] exact BF16
    const uint64_t*      __restrict__ Wg_q4,        // [E, I, H/16]
    const uint8_t*       __restrict__ Wg_s1,        // [E, I, H/16]
    const float*         __restrict__ Wg_s2,        // [E]
    const uint64_t*      __restrict__ Wu_q4,        // [E, I, H/16]
    const uint8_t*       __restrict__ Wu_s1,        // [E, I, H/16]
    const float*         __restrict__ Wu_s2,        // [E]
    const int32_t*       __restrict__ d_u_active,   // [1]
    const int32_t*       __restrict__ unique_exp,   // [64]
    const uint32_t*      __restrict__ slot_mask_lo, // [64]
    const uint32_t*      __restrict__ slot_mask_hi, // [64]
    __nv_bfloat16*       __restrict__ Mid_bf16,     // [64, I]
    int T, int H_arg, int I
) {
    using namespace moe_bf16tc_detail;

    const int u = static_cast<int>(blockIdx.y);
    if (u >= __ldg(d_u_active)) return;

    constexpr int UP_WARPS = 4;
    const int H = (FIXED_H > 0) ? FIXED_H : H_arg;
    const int tile = static_cast<int>(blockIdx.x);
    const int row_base = tile * 8;
    if (row_base >= I) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31; // 0..31
    const int g    = lane >> 2;                          // 0..7
    const int tl   = lane & 3;                           // 0..3

    const int e = __ldg(unique_exp + u);
    const uint64_t mask = static_cast<uint64_t>(__ldg(slot_mask_lo + u)) |
                          (static_cast<uint64_t>(__ldg(slot_mask_hi + u)) << 32);

    const bool on = (g < T) && (((mask >> (8 * g)) & 0xffu) != 0u);
    const __nv_bfloat16* xrow = on ? (X + static_cast<size_t>(g) * H) : nullptr;

    const size_t cb = static_cast<size_t>(H >> 1);
    const size_t sb = static_cast<size_t>(H >> 4);
    const size_t row_idx = static_cast<size_t>(e) * I + row_base + g;
    const uint8_t* wg_q = reinterpret_cast<const uint8_t*>(Wg_q4) + row_idx * cb;
    const uint8_t* wg_s = Wg_s1 + row_idx * sb;
    const uint8_t* wu_q = reinterpret_cast<const uint8_t*>(Wu_q4) + row_idx * cb;
    const uint8_t* wu_s = Wu_s1 + row_idx * sb;
    const uint64_t wpol = optc_l2_evict_first_policy();

    auto load_frag = [&](FragNvfp4& f, int c) {
        f.r0 = load_nvfp4_chunk(wg_q, wg_s, c, wpol);
        f.r1 = load_nvfp4_chunk(wu_q, wu_s, c, wpol);
        load_x_chunk(f, xrow, c);
    };

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (FIXED_H > 0) {
        constexpr int UP_ITERS = (FIXED_H / 128) / UP_WARPS;
        FragNvfp4 nxt;
        load_frag(nxt, 4 * warp + tl);
        #pragma unroll
        for (int it = 0; it < UP_ITERS; ++it) {
            const FragNvfp4 cur = nxt;
            if (it + 1 < UP_ITERS) {
                load_frag(nxt, 4 * (warp + (it + 1) * UP_WARPS) + tl);
            }
            mma_frag_nvfp4_bf16(cur, d);
        }
    } else {
        const int n_groups128 = H >> 7;
        const int n_iters = (n_groups128 - warp + UP_WARPS - 1) / UP_WARPS;
        if (n_iters > 0) {
            FragNvfp4 nxt;
            load_frag(nxt, 4 * warp + tl);
            for (int it = 0; it < n_iters; ++it) {
                const FragNvfp4 cur = nxt;
                if (it + 1 < n_iters) {
                    load_frag(nxt, 4 * (warp + (it + 1) * UP_WARPS) + tl);
                }
                mma_frag_nvfp4_bf16(cur, d);
            }
        }
    }

    __shared__ float red[UP_WARPS][32][4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();

    if (warp == 0) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ww = 0; ww < UP_WARPS; ++ww) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
        }
        const float s2g = __ldg(Wg_s2 + e);
        const float s2u = __ldg(Wu_s2 + e);
        const float g0 = s[0] * s2g;
        const float g1 = s[1] * s2g;
        const float u0 = s[2] * s2u;
        const float u1 = s[3] * s2u;

        const int p  = row_base + g;
        const int n0 = 2 * tl;
        const int n1 = 2 * tl + 1;

        uint32_t km0 = (n0 < T) ? (static_cast<uint32_t>(mask >> (8 * n0)) & 0xffu) : 0u;
        if (km0 != 0u) {
            const __nv_bfloat16 a0 = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
            while (km0 != 0u) {
                const int k = __ffs(static_cast<int>(km0)) - 1;
                km0 &= km0 - 1u;
                Mid_bf16[(static_cast<size_t>(n0) * 8 + k) * I + p] = a0;
            }
        }
        uint32_t km1 = (n1 < T) ? (static_cast<uint32_t>(mask >> (8 * n1)) & 0xffu) : 0u;
        if (km1 != 0u) {
            const __nv_bfloat16 a1 = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
            while (km1 != 0u) {
                const int k = __ffs(static_cast<int>(km1)) - 1;
                km1 &= km1 - 1u;
                Mid_bf16[(static_cast<size_t>(n1) * 8 + k) * I + p] = a1;
            }
        }
    }
}

// ============================================================================
// Kernel 2 (D1c v2): Full-170-SM Split-U BF16-Act x NVFP4 Down + Combine + Shared Gate + 4-Stream HC WB
//   - Grid: dim3(H / 16, 2) (256 CTAs for H=2048 -> saturates ALL 170 SMs with 0 idle SMs!).
//   - Block: 256T (8 warps = DOWN_PAR=4 experts in flight x DOWN_GROUPS=2 column groups -> 2-3 CTAs/SM!).
//   - Register-accumulated weighted combine in warps (0,2,4,6) -> ZERO ybuf SMEM, HALF the part SMEM (8 KB),
//     HALF the __syncthreads() barriers (~6-7 per CTA vs 13-16)!
//   - Zero-contention per-tile 2-CTA self-resetting turnstile (only 2 CTAs touch down_tile_done[tile]!)
//     over L2-hot down_partials (64-128 KB); bit-exact commutative half_acc + other_acc!
// ============================================================================
template <int FIXED_I = 0>
__global__ __launch_bounds__(256, 3)
void moe_bf16tc_down_combine_hc_v2_kernel(
    const __nv_bfloat16* __restrict__ Mid_bf16,       // [64, I] exact BF16
    const uint64_t*      __restrict__ Wd_q4,          // [E, H, I/16]
    const uint8_t*       __restrict__ Wd_s1,          // [E, H, I/16]
    const float*         __restrict__ Wd_s2,          // [E]
    const int32_t*       __restrict__ d_u_active,     // [1]
    const int32_t*       __restrict__ unique_exp,     // [64]
    const uint32_t*      __restrict__ slot_mask_lo,   // [64]
    const uint32_t*      __restrict__ slot_mask_hi,   // [64]
    const float*         __restrict__ tok_weights,    // [64] padded [8, 8]
    const float*         __restrict__ sh_gate,        // [8] precomputed sigmoid(X . W_sh_gate) (nullable -> 1.0f)
    const __nv_bfloat16* __restrict__ SharedOut,      // [T, H] BF16 (nullable -> 0)
    const float*         __restrict__ hc_inj,         // [T, 4] FP32 pre-sigmoid HC injection logits
    __nv_bfloat16*       __restrict__ X_hc4,          // [T, 4, H] BF16 updated in-place (nullable -> Y_out)
    __nv_bfloat16*       __restrict__ Y_out,          // optional [T, H] BF16 when X_hc4 == nullptr
    float*               __restrict__ down_partials,  // [tiles * 2 * 128] FP32 L2-hot
    uint32_t*            __restrict__ down_tile_done, // [tiles] zero-init, self-resetting
    int T, int H, int I_arg
) {
    using namespace moe_bf16tc_detail;

    constexpr int TILE        = 16;
    constexpr int DOWN_GROUPS = 2;
    constexpr int DOWN_PAR    = 4;
    constexpr int DOWN_WARPS  = DOWN_GROUPS * DOWN_PAR; // 8 warps (256 threads)

    const int I    = (FIXED_I > 0) ? FIXED_I : I_arg;
    const int tile = static_cast<int>(blockIdx.x);
    const int s    = static_cast<int>(blockIdx.y); // 0 or 1 (Split-U half)
    if (tile * TILE >= H) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    __shared__ float    part[2][DOWN_WARPS][32][4]; // 8 KB (ping-pong)
    __shared__ int32_t  sh_uexp[64];
    __shared__ uint64_t sh_umask[64];
    __shared__ float    sh_tw[64];
    __shared__ float    sh_ws[kMoeBf16TcMaxT][4];
    __shared__ float    sh_gsh[kMoeBf16TcMaxT];
    __shared__ int32_t  sh_U;
    __shared__ int      sh_is_last;

    if (tid == 0) sh_U = __ldg(d_u_active);
    if (tid < 64) {
        sh_uexp[tid]  = __ldg(unique_exp + tid);
        sh_umask[tid] = static_cast<uint64_t>(__ldg(slot_mask_lo + tid)) |
                        (static_cast<uint64_t>(__ldg(slot_mask_hi + tid)) << 32);
        sh_tw[tid]    = __ldg(tok_weights + tid);
    }
    if (hc_inj != nullptr && tid < T * 4) {
        sh_ws[tid >> 2][tid & 3] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
    }
    if (tid < T) {
        sh_gsh[tid] = (sh_gate != nullptr) ? __ldg(sh_gate + tid) : 1.0f;
    }
    __syncthreads();

    const int U     = sh_U;
    const int u_mid = (U + 1) >> 1;
    const int u_beg = (s == 0) ? 0 : u_mid;
    const int u_end = (s == 0) ? u_mid : U;

    const int p   = warp >> 1; // 0..3 (expert slot in parallel batch)
    const int grp = warp & 1;  // 0..1 (column group)
    const size_t cb = static_cast<size_t>(I >> 1);
    const size_t sb = static_cast<size_t>(I >> 4);
    const uint64_t wpol = optc_l2_evict_first_policy();
    const uint8_t* wd_q_base = reinterpret_cast<const uint8_t*>(Wd_q4);

    auto get_xrow = [&](int u) -> const __nv_bfloat16* {
        const uint32_t kmask = (g < T) ? (static_cast<uint32_t>(sh_umask[u] >> (8 * g)) & 0xffu) : 0u;
        return (kmask != 0u)
            ? (Mid_bf16 + (static_cast<size_t>(g) * 8 + (__ffs(static_cast<int>(kmask)) - 1)) * I)
            : nullptr;
    };

    auto load_down_frag = [&](int u, int c_chunk, FragNvfp4& f) {
        const int e = sh_uexp[u];
        const size_t row0 = static_cast<size_t>(e) * H + tile * TILE + g;
        const size_t row1 = row0 + 8;
        f.r0 = load_nvfp4_chunk(wd_q_base + row0 * cb, Wd_s1 + row0 * sb, c_chunk, wpol);
        f.r1 = load_nvfp4_chunk(wd_q_base + row1 * cb, Wd_s1 + row1 * sb, c_chunk, wpol);
        load_x_chunk(f, get_xrow(u), c_chunk);
    };

    auto accum_expert = [&](int st, int u, float (&acc)[4]) {
        const float wf = __ldg(Wd_s2 + sh_uexp[u]);
        const uint64_t um = sh_umask[u];
        float sv[4];
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            sv[v] = (part[st][warp][lane][v] + part[st][warp + 1][lane][v]) * wf;
        }
        const int n0 = 2 * tl;
        const int n1 = 2 * tl + 1;
        if (n0 < T) {
            uint32_t km0 = static_cast<uint32_t>(um >> (8 * n0)) & 0xffu;
            if (km0 != 0u) {
                float w0 = 0.0f;
                while (km0 != 0u) {
                    const int k = __ffs(static_cast<int>(km0)) - 1;
                    km0 &= km0 - 1u;
                    w0 += sh_tw[n0 * 8 + k];
                }
                acc[0] = fmaf(w0, sv[0], acc[0]);
                acc[2] = fmaf(w0, sv[2], acc[2]);
            }
        }
        if (n1 < T) {
            uint32_t km1 = static_cast<uint32_t>(um >> (8 * n1)) & 0xffu;
            if (km1 != 0u) {
                float w1 = 0.0f;
                while (km1 != 0u) {
                    const int k = __ffs(static_cast<int>(km1)) - 1;
                    km1 &= km1 - 1u;
                    w1 += sh_tw[n1 * 8 + k];
                }
                acc[1] = fmaf(w1, sv[1], acc[1]);
                acc[3] = fmaf(w1, sv[3], acc[3]);
            }
        }
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (FIXED_I == 512) {
        const int c0 = 4 * grp + tl;       // chunks 0..7
        const int c1 = 4 * (grp + 2) + tl; // chunks 8..15
        FragNvfp4 nxt;
        if (u_beg + p < u_end) load_down_frag(u_beg + p, c0, nxt);

        int stage = 0;
        #pragma unroll 1
        for (int base = u_beg; base < u_end; base += DOWN_PAR) {
            const int st = stage;
            const int u  = base + p;

            const FragNvfp4 cur0 = nxt;
            if (u < u_end) load_down_frag(u, c1, nxt);

            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (u < u_end) mma_frag_nvfp4_bf16(cur0, d);

            const FragNvfp4 cur1 = nxt;
            if (u + DOWN_PAR < u_end) load_down_frag(u + DOWN_PAR, c0, nxt);

            if (u < u_end) mma_frag_nvfp4_bf16(cur1, d);

            #pragma unroll
            for (int v = 0; v < 4; ++v) part[st][warp][lane][v] = d[v];
            __syncthreads();

            if (grp == 0 && u < u_end) {
                accum_expert(st, u, acc);
            }
            stage ^= 1;
        }
    } else {
        const int n_groups128 = I >> 7;
        int stage = 0;
        #pragma unroll 1
        for (int base = u_beg; base < u_end; base += DOWN_PAR) {
            const int st = stage;
            const int u  = base + p;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (u < u_end) {
                for (int g128 = grp; g128 < n_groups128; g128 += DOWN_GROUPS) {
                    FragNvfp4 cur;
                    load_down_frag(u, 4 * g128 + tl, cur);
                    mma_frag_nvfp4_bf16(cur, d);
                }
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) part[st][warp][lane][v] = d[v];
            __syncthreads();

            if (grp == 0 && u < u_end) {
                accum_expert(st, u, acc);
            }
            stage ^= 1;
        }
    }

    // Reduce the 4 parallel expert accumulators into part[0][0..3]
    __syncthreads();
    if (grp == 0) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) part[0][p][lane][v] = acc[v];
    }
    __syncthreads();

    // Write this Split-U half's coalesced 128-float partial to L2-hot down_partials
    const size_t my_slot_base = (static_cast<size_t>(tile) * 2 + s) * (kMoeBf16TcMaxT * TILE);
    float half_acc = 0.0f;
    if (tid < TILE * T) {
        const int r        = tid & (TILE - 1);
        const int n        = tid >> 4;
        const int src_lane = ((r & 7) << 2) | (n >> 1);
        const int src_v    = (((r >> 3) & 1) << 1) | (n & 1);
        half_acc = ((part[0][0][src_lane][src_v] + part[0][1][src_lane][src_v]) +
                    (part[0][2][src_lane][src_v] + part[0][3][src_lane][src_v]));
        down_partials[my_slot_base + tid] = half_acc;
    }
    __syncthreads();

    // Per-tile 2-CTA zero-contention self-resetting turnstile
    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(down_tile_done + tile, 1u);
        if (prev == 1u) {
            atomicExch(down_tile_done + tile, 0u);
            sh_is_last = 1;
        } else {
            sh_is_last = 0;
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    // 2nd arriving CTA combines half_0 + half_1 (bit-exact commutative!) and executes fused Shared + HC4 epilogue
    if (tid < TILE * T) {
        const size_t other_slot_base = (static_cast<size_t>(tile) * 2 + (s ^ 1)) * (kMoeBf16TcMaxT * TILE);
        const float other_acc = ld_cg_f32(down_partials + other_slot_base + tid);
        const float total_acc = half_acc + other_acc;

        const int r  = tid & (TILE - 1);
        const int n  = tid >> 4;
        const int ch = tile * TILE + r;

        // Match `optc` moe_reduce_shared_hc_wb_kernel exact BF16 rounding boundaries!
        const float m = __bfloat162float(__float2bfloat16_rn(total_acc));
        const float comb = (SharedOut != nullptr)
            ? __bfloat162float(__float2bfloat16_rn(
                  fmaf(sh_gsh[n], __bfloat162float(__ldg(SharedOut + static_cast<size_t>(n) * H + ch)), m)))
            : m;

        if (X_hc4 != nullptr && hc_inj != nullptr) {
            __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            xbase[0 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][0], comb, __bfloat162float(xbase[0 * H])));
            xbase[1 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][1], comb, __bfloat162float(xbase[1 * H])));
            xbase[2 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][2], comb, __bfloat162float(xbase[2 * H])));
            xbase[3 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][3], comb, __bfloat162float(xbase[3 * H])));
        } else if (Y_out != nullptr) {
            Y_out[static_cast<size_t>(n) * H + ch] = __float2bfloat16_rn(comb);
        }
    }
}

// ============================================================================
// Kernel 2 (Legacy): Exact BF16-Act x NVFP4 Down + Deterministic Combine + Shared Gate + 4-Stream HC WB
//   - Grid: dim3(H / 16) (128 CTAs for H=2048 -> 1 single wave on RTX 5090 170 SMs!).
//   - Block: 512T (16 warps = 4 column groups x 4 active experts in flight).
//   - Ping-pong 2-stage SMEM `part[2][16][32][4]` -> only 1 __syncthreads() per 4-expert batch!
//   - Deterministic weighted accumulation in bank-conflict-free SMEM `ybuf[MAX_T][8][18]`.
//   - Zero `OutSlots` HBM traffic, zero global atomics, zero extra combine/HC kernel launch!
// ============================================================================
template <int MAX_T, int FIXED_I = 0>
__global__ __launch_bounds__(512, 1)
void moe_bf16tc_down_combine_hc_kernel(
    const __nv_bfloat16* __restrict__ Mid_bf16,     // [64, I] exact BF16
    const uint64_t*      __restrict__ Wd_q4,        // [E, H, I/16]
    const uint8_t*       __restrict__ Wd_s1,        // [E, H, I/16]
    const float*         __restrict__ Wd_s2,        // [E]
    const int32_t*       __restrict__ d_u_active,   // [1]
    const int32_t*       __restrict__ unique_exp,   // [64]
    const uint32_t*      __restrict__ slot_mask_lo, // [64]
    const uint32_t*      __restrict__ slot_mask_hi, // [64]
    const float*         __restrict__ tok_weights,  // [64] padded [8, 8]
    const float*         __restrict__ sh_gate,      // [8] precomputed sigmoid(X . W_sh_gate) (nullable -> 1.0f)
    const __nv_bfloat16* __restrict__ SharedOut,    // [T, H] BF16 (nullable -> 0)
    const float*         __restrict__ hc_inj,       // [T, 4] FP32 pre-sigmoid HC injection logits
    __nv_bfloat16*       __restrict__ X_hc4,        // [T, 4, H] BF16 updated in-place (nullable -> Y_out)
    __nv_bfloat16*       __restrict__ Y_out,        // optional [T, H] BF16 when X_hc4 == nullptr
    int T, int K_topk, int H, int I_arg
) {
    using namespace moe_bf16tc_detail;

    constexpr int TILE        = 16;
    constexpr int DOWN_GROUPS = 4;
    constexpr int DOWN_PAR    = 4;
    constexpr int DOWN_WARPS  = DOWN_GROUPS * DOWN_PAR; // 16 warps (512 threads)
    constexpr int kYbufStride = TILE + 2;               // 18 floats -> 0 bank conflicts

    const int I    = (FIXED_I > 0) ? FIXED_I : I_arg;
    const int tile = static_cast<int>(blockIdx.x);
    if (tile * TILE >= H) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    __shared__ float    part[2][DOWN_WARPS][32][4]; // 16 KB
    __shared__ float    ybuf[MAX_T][8][kYbufStride]; // 2.25 KB (MAX_T=4) / 4.5 KB (MAX_T=8)
    __shared__ int32_t  sh_uexp[64];
    __shared__ uint64_t sh_umask[64];
    __shared__ float    sh_ws[MAX_T][4];
    __shared__ float    sh_gsh[MAX_T];
    __shared__ int32_t  sh_U;

    if (tid == 0) sh_U = __ldg(d_u_active);
    if (tid < 64) {
        sh_uexp[tid]  = __ldg(unique_exp + tid);
        sh_umask[tid] = static_cast<uint64_t>(__ldg(slot_mask_lo + tid)) |
                        (static_cast<uint64_t>(__ldg(slot_mask_hi + tid)) << 32);
    }
    if (hc_inj != nullptr && tid < T * 4) {
        sh_ws[tid >> 2][tid & 3] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
    }
    if (tid < T) {
        sh_gsh[tid] = (sh_gate != nullptr) ? __ldg(sh_gate + tid) : 1.0f;
    }
    __syncthreads();

    const int U = sh_U;
    const int p = warp / DOWN_GROUPS; // 0..3 (expert slot in parallel batch)
    const int grp = warp % DOWN_GROUPS; // 0..3 (column group)
    const size_t cb = static_cast<size_t>(I >> 1);
    const size_t sb = static_cast<size_t>(I >> 4);
    const uint64_t wpol = optc_l2_evict_first_policy();
    const uint8_t* wd_q_base = reinterpret_cast<const uint8_t*>(Wd_q4);

    auto get_xrow = [&](int u) -> const __nv_bfloat16* {
        const uint32_t kmask = (g < T) ? (static_cast<uint32_t>(sh_umask[u] >> (8 * g)) & 0xffu) : 0u;
        return (kmask != 0u)
            ? (Mid_bf16 + (static_cast<size_t>(g) * 8 + (__ffs(static_cast<int>(kmask)) - 1)) * I)
            : nullptr;
    };

    auto load_down_frag = [&](int u, int c_chunk, FragNvfp4& f) {
        const int e = sh_uexp[u];
        const size_t row0 = static_cast<size_t>(e) * H + tile * TILE + g;
        const size_t row1 = row0 + 8;
        f.r0 = load_nvfp4_chunk(wd_q_base + row0 * cb, Wd_s1 + row0 * sb, c_chunk, wpol);
        f.r1 = load_nvfp4_chunk(wd_q_base + row1 * cb, Wd_s1 + row1 * sb, c_chunk, wpol);
        load_x_chunk(f, get_xrow(u), c_chunk);
    };

    // Preload epilogue inputs (SharedOut, X_hc4[0..3]) so DRAM/L2 latency hides behind the W2 loop!
    __nv_bfloat16 pre_ys = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x0 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x1 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x2 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x3 = __float2bfloat16_rn(0.0f);
    if (tid < TILE * T) {
        const int r  = tid & (TILE - 1);
        const int n  = tid >> 4;
        const int ch = tile * TILE + r;
        if (SharedOut != nullptr) {
            pre_ys = __ldg(SharedOut + static_cast<size_t>(n) * H + ch);
        }
        if (X_hc4 != nullptr) {
            const __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            pre_x0 = xbase[0 * H];
            pre_x1 = xbase[1 * H];
            pre_x2 = xbase[2 * H];
            pre_x3 = xbase[3 * H];
        }
    }

    if constexpr (FIXED_I == 512) {
        const int c = 4 * grp + tl;
        FragNvfp4 nxt;
        if (p < U) load_down_frag(p, c, nxt);

        int stage = 0;
        #pragma unroll 1
        for (int base = 0; base < U; base += DOWN_PAR) {
            const int st = stage;
            const FragNvfp4 cur = nxt;
            const int u = base + p;
            if (u + DOWN_PAR < U) load_down_frag(u + DOWN_PAR, c, nxt);

            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (u < U) mma_frag_nvfp4_bf16(cur, d);

            #pragma unroll
            for (int v = 0; v < 4; ++v) part[st][warp][lane][v] = d[v];
            __syncthreads();

            if (tid < DOWN_PAR * 32 && base + (tid >> 5) < U) {
                const int pp = tid >> 5;
                const int uu = base + pp;
                const float wf = __ldg(Wd_s2 + sh_uexp[uu]);
                const uint64_t um = sh_umask[uu];
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int j = 0; j < DOWN_GROUPS; ++j) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] += part[st][pp * DOWN_GROUPS + j][lane][v];
                }
                #pragma unroll
                for (int v = 0; v < 4; ++v) s[v] *= wf;

                const int n0 = 2 * tl;
                const int n1 = 2 * tl + 1;
                if (n0 < MAX_T) {
                    uint32_t km0 = static_cast<uint32_t>(um >> (8 * n0)) & 0xffu;
                    while (km0 != 0u) {
                        const int k = __ffs(static_cast<int>(km0)) - 1;
                        km0 &= km0 - 1u;
                        ybuf[n0][k][g]     = s[0];
                        ybuf[n0][k][g + 8] = s[2];
                    }
                }
                if (n1 < MAX_T) {
                    uint32_t km1 = static_cast<uint32_t>(um >> (8 * n1)) & 0xffu;
                    while (km1 != 0u) {
                        const int k = __ffs(static_cast<int>(km1)) - 1;
                        km1 &= km1 - 1u;
                        ybuf[n1][k][g]     = s[1];
                        ybuf[n1][k][g + 8] = s[3];
                    }
                }
            }
            stage ^= 1;
        }
    } else {
        const int n_groups128 = I >> 7;
        int stage = 0;
        #pragma unroll 1
        for (int base = 0; base < U; base += DOWN_PAR) {
            const int st = stage;
            const int u = base + p;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (u < U) {
                for (int g128 = grp; g128 < n_groups128; g128 += DOWN_GROUPS) {
                    FragNvfp4 cur;
                    load_down_frag(u, 4 * g128 + tl, cur);
                    mma_frag_nvfp4_bf16(cur, d);
                }
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) part[st][warp][lane][v] = d[v];
            __syncthreads();

            if (tid < DOWN_PAR * 32 && base + (tid >> 5) < U) {
                const int pp = tid >> 5;
                const int uu = base + pp;
                const float wf = __ldg(Wd_s2 + sh_uexp[uu]);
                const uint64_t um = sh_umask[uu];
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int j = 0; j < DOWN_GROUPS; ++j) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] += part[st][pp * DOWN_GROUPS + j][lane][v];
                }
                #pragma unroll
                for (int v = 0; v < 4; ++v) s[v] *= wf;

                const int n0 = 2 * tl;
                const int n1 = 2 * tl + 1;
                if (n0 < MAX_T) {
                    uint32_t km0 = static_cast<uint32_t>(um >> (8 * n0)) & 0xffu;
                    while (km0 != 0u) {
                        const int k = __ffs(static_cast<int>(km0)) - 1;
                        km0 &= km0 - 1u;
                        ybuf[n0][k][g]     = s[0];
                        ybuf[n0][k][g + 8] = s[2];
                    }
                }
                if (n1 < MAX_T) {
                    uint32_t km1 = static_cast<uint32_t>(um >> (8 * n1)) & 0xffu;
                    while (km1 != 0u) {
                        const int k = __ffs(static_cast<int>(km1)) - 1;
                        km1 &= km1 - 1u;
                        ybuf[n1][k][g]     = s[1];
                        ybuf[n1][k][g + 8] = s[3];
                    }
                }
            }
            stage ^= 1;
        }
    }
    __syncthreads();

    if (tid < TILE * T) {
        const int r  = tid & (TILE - 1);
        const int n  = tid >> 4;
        const int ch = tile * TILE + r;

        float acc = 0.0f;
        for (int k = 0; k < K_topk; ++k) {
            const float tw = __ldg(tok_weights + n * 8 + k);
            if (tw != 0.0f) {
                acc = fmaf(tw, ybuf[n][k][r], acc);
            }
        }

        // Match `optc` moe_reduce_shared_hc_wb_kernel exact BF16 rounding boundaries!
        const float m = __bfloat162float(__float2bfloat16_rn(acc));
        const float comb = (SharedOut != nullptr)
            ? __bfloat162float(__float2bfloat16_rn(fmaf(sh_gsh[n], __bfloat162float(pre_ys), m)))
            : m;

        if (X_hc4 != nullptr && hc_inj != nullptr) {
            __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            xbase[0 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][0], comb, __bfloat162float(pre_x0)));
            xbase[1 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][1], comb, __bfloat162float(pre_x1)));
            xbase[2 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][2], comb, __bfloat162float(pre_x2)));
            xbase[3 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][3], comb, __bfloat162float(pre_x3)));
        } else if (Y_out != nullptr) {
            Y_out[static_cast<size_t>(n) * H + ch] = __float2bfloat16_rn(comb);
        }
    }
}

// ============================================================================
// Kernel 2-T16 (Wave G3): 9 <= T <= 16 BF16-Act x NVFP4 Down + Combine + Shared Gate + 4-Stream HC WB
//   - Grid: dim3(H / 16) (128 CTAs), Block: 512T (16 warps = 4 column groups x 4 experts in flight).
//   - Streams Wd ONCE across all 16 tokens with uniform `has_lo`/`has_hi` skip (~85% single-half experts!).
//   - Zero global partials, zero turnstile, 0B spills!
// ============================================================================
template <int FIXED_I = 0>
__global__ __launch_bounds__(512, 1)
void moe_bf16tc_down_combine_hc_t16_kernel(
    const __nv_bfloat16* __restrict__ Mid_bf16,     // [128, I] exact BF16
    const uint64_t*      __restrict__ Wd_q4,        // [E, H, I/16]
    const uint8_t*       __restrict__ Wd_s1,        // [E, H, I/16]
    const float*         __restrict__ Wd_s2,        // [E]
    const int32_t*       __restrict__ d_u_active,   // [1]
    const int32_t*       __restrict__ unique_exp,   // [128]
    const uint32_t*      __restrict__ slot_mask_lo, // [128]
    const uint32_t*      __restrict__ slot_mask_hi, // [128]
    const uint32_t*      __restrict__ slot_mask_w2, // [128]
    const uint32_t*      __restrict__ slot_mask_w3, // [128]
    const float*         __restrict__ tok_weights,  // [128] padded [16, 8]
    const float*         __restrict__ sh_gate,      // [16]
    const __nv_bfloat16* __restrict__ SharedOut,    // [T, H] BF16 (nullable -> 0)
    const float*         __restrict__ hc_inj,       // [T, 4] FP32 pre-sigmoid HC injection logits
    __nv_bfloat16*       __restrict__ X_hc4,        // [T, 4, H] BF16 updated in-place (nullable -> Y_out)
    __nv_bfloat16*       __restrict__ Y_out,        // optional [T, H] BF16 when X_hc4 == nullptr
    int T, int K_topk, int H, int I_arg
) {
    using namespace moe_bf16tc_detail;

    constexpr int TILE        = 16;
    constexpr int DOWN_GROUPS = 4;
    constexpr int DOWN_PAR    = 4;
    constexpr int DOWN_WARPS  = DOWN_GROUPS * DOWN_PAR; // 16 warps (512 threads)
    constexpr int kYbufStride = TILE + 2;               // 18 floats -> 0 bank conflicts

    const int I    = (FIXED_I > 0) ? FIXED_I : I_arg;
    const int tile = static_cast<int>(blockIdx.x);
    if (tile * TILE >= H) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    __shared__ float    part[2][DOWN_WARPS][32][8]; // 32 KB (d0[4] + d1[4], ping-pong)
    __shared__ float    ybuf[16][8][kYbufStride];   // 9 KB
    __shared__ int32_t  sh_uexp[128];               // 0.5 KB
    __shared__ uint64_t sh_umask_lo[128];           // 1 KB
    __shared__ uint64_t sh_umask_hi[128];           // 1 KB
    __shared__ float    sh_ws[16][4];
    __shared__ float    sh_gsh[16];
    __shared__ int32_t  sh_U;

    if (tid == 0) sh_U = __ldg(d_u_active);
    if (tid < 128) {
        sh_uexp[tid]     = __ldg(unique_exp + tid);
        sh_umask_lo[tid] = static_cast<uint64_t>(__ldg(slot_mask_lo + tid)) |
                           (static_cast<uint64_t>(__ldg(slot_mask_hi + tid)) << 32);
        sh_umask_hi[tid] = static_cast<uint64_t>(__ldg(slot_mask_w2 + tid)) |
                           (static_cast<uint64_t>(__ldg(slot_mask_w3 + tid)) << 32);
    }
    if (hc_inj != nullptr && tid < T * 4) {
        sh_ws[tid >> 2][tid & 3] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
    }
    if (tid < T) {
        sh_gsh[tid] = (sh_gate != nullptr) ? __ldg(sh_gate + tid) : 1.0f;
    }
    __syncthreads();

    const int U = sh_U;
    const int p = warp / DOWN_GROUPS;   // 0..3
    const int grp = warp % DOWN_GROUPS; // 0..3
    const size_t cb = static_cast<size_t>(I >> 1);
    const size_t sb = static_cast<size_t>(I >> 4);
    const uint64_t wpol = optc_l2_evict_first_policy();
    const uint8_t* wd_q_base = reinterpret_cast<const uint8_t*>(Wd_q4);

    auto get_xrow0 = [&](int u) -> const __nv_bfloat16* {
        const uint32_t km = (g < T) ? (static_cast<uint32_t>(sh_umask_lo[u] >> (8 * g)) & 0xffu) : 0u;
        return (km != 0u)
            ? (Mid_bf16 + (static_cast<size_t>(g) * 8 + (__ffs(static_cast<int>(km)) - 1)) * I)
            : nullptr;
    };
    auto get_xrow1 = [&](int u) -> const __nv_bfloat16* {
        const uint32_t km = ((g + 8) < T) ? (static_cast<uint32_t>(sh_umask_hi[u] >> (8 * g)) & 0xffu) : 0u;
        return (km != 0u)
            ? (Mid_bf16 + (static_cast<size_t>(g + 8) * 8 + (__ffs(static_cast<int>(km)) - 1)) * I)
            : nullptr;
    };

    auto load_down_w = [&](int u, int c_chunk, ChunkNvfp4& r0, ChunkNvfp4& r1) {
        const int e = sh_uexp[u];
        const size_t row0 = static_cast<size_t>(e) * H + tile * TILE + g;
        const size_t row1 = row0 + 8;
        r0 = load_nvfp4_chunk(wd_q_base + row0 * cb, Wd_s1 + row0 * sb, c_chunk, wpol);
        r1 = load_nvfp4_chunk(wd_q_base + row1 * cb, Wd_s1 + row1 * sb, c_chunk, wpol);
    };

    __nv_bfloat16 pre_ys = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x0 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x1 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x2 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x3 = __float2bfloat16_rn(0.0f);
    if (tid < TILE * T) {
        const int r  = tid & (TILE - 1);
        const int n  = tid >> 4;
        const int ch = tile * TILE + r;
        if (SharedOut != nullptr) pre_ys = __ldg(SharedOut + static_cast<size_t>(n) * H + ch);
        if (X_hc4 != nullptr) {
            const __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            pre_x0 = xbase[0 * H];
            pre_x1 = xbase[1 * H];
            pre_x2 = xbase[2 * H];
            pre_x3 = xbase[3 * H];
        }
    }

    auto write_ybuf_batch = [&](int st, int base) {
        if (tid < DOWN_PAR * 32 && base + (tid >> 5) < U) {
            const int pp = tid >> 5;
            const int uu = base + pp;
            const float wf = __ldg(Wd_s2 + sh_uexp[uu]);
            const uint64_t um_lo = sh_umask_lo[uu];
            const uint64_t um_hi = sh_umask_hi[uu];

            if (um_lo != 0ULL) {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int j = 0; j < DOWN_GROUPS; ++j) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] += part[st][pp * DOWN_GROUPS + j][lane][v];
                }
                #pragma unroll
                for (int v = 0; v < 4; ++v) s[v] *= wf;

                const int n0 = 2 * tl;
                const int n1 = 2 * tl + 1;
                uint32_t km0 = static_cast<uint32_t>(um_lo >> (8 * n0)) & 0xffu;
                while (km0 != 0u) {
                    const int k = __ffs(static_cast<int>(km0)) - 1;
                    km0 &= km0 - 1u;
                    ybuf[n0][k][g]     = s[0];
                    ybuf[n0][k][g + 8] = s[2];
                }
                uint32_t km1 = static_cast<uint32_t>(um_lo >> (8 * n1)) & 0xffu;
                while (km1 != 0u) {
                    const int k = __ffs(static_cast<int>(km1)) - 1;
                    km1 &= km1 - 1u;
                    ybuf[n1][k][g]     = s[1];
                    ybuf[n1][k][g + 8] = s[3];
                }
            }
            if (um_hi != 0ULL) {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int j = 0; j < DOWN_GROUPS; ++j) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] += part[st][pp * DOWN_GROUPS + j][lane][4 + v];
                }
                #pragma unroll
                for (int v = 0; v < 4; ++v) s[v] *= wf;

                const int n0 = 8 + 2 * tl;
                const int n1 = 8 + 2 * tl + 1;
                uint32_t km0 = static_cast<uint32_t>(um_hi >> (8 * (2 * tl))) & 0xffu;
                while (km0 != 0u) {
                    const int k = __ffs(static_cast<int>(km0)) - 1;
                    km0 &= km0 - 1u;
                    ybuf[n0][k][g]     = s[0];
                    ybuf[n0][k][g + 8] = s[2];
                }
                uint32_t km1 = static_cast<uint32_t>(um_hi >> (8 * (2 * tl + 1))) & 0xffu;
                while (km1 != 0u) {
                    const int k = __ffs(static_cast<int>(km1)) - 1;
                    km1 &= km1 - 1u;
                    ybuf[n1][k][g]     = s[1];
                    ybuf[n1][k][g + 8] = s[3];
                }
            }
        }
    };

    if constexpr (FIXED_I == 512) {
        const int c = 4 * grp + tl;
        ChunkNvfp4 nxt0, nxt1;
        if (p < U) load_down_w(p, c, nxt0, nxt1);

        int stage = 0;
        #pragma unroll 1
        for (int base = 0; base < U; base += DOWN_PAR) {
            const int st = stage;
            const ChunkNvfp4 cur0 = nxt0;
            const ChunkNvfp4 cur1 = nxt1;
            const int u = base + p;
            if (u + DOWN_PAR < U) load_down_w(u + DOWN_PAR, c, nxt0, nxt1);

            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (u < U) {
                const bool has_lo = (sh_umask_lo[u] != 0ULL);
                const bool has_hi = (sh_umask_hi[u] != 0ULL);
                mma_chunk_nvfp4_stream_x<2>(cur0, cur1, get_xrow0(u), get_xrow1(u), c, has_lo, has_hi, d0, d1);
            }

            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                part[st][warp][lane][v]     = d0[v];
                part[st][warp][lane][4 + v] = d1[v];
            }
            __syncthreads();

            write_ybuf_batch(st, base);
            stage ^= 1;
        }
    } else {
        const int n_groups128 = I >> 7;
        int stage = 0;
        #pragma unroll 1
        for (int base = 0; base < U; base += DOWN_PAR) {
            const int st = stage;
            const int u = base + p;
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (u < U) {
                const bool has_lo = (sh_umask_lo[u] != 0ULL);
                const bool has_hi = (sh_umask_hi[u] != 0ULL);
                const __nv_bfloat16* xr0 = get_xrow0(u);
                const __nv_bfloat16* xr1 = get_xrow1(u);
                for (int g128 = grp; g128 < n_groups128; g128 += DOWN_GROUPS) {
                    const int c = 4 * g128 + tl;
                    ChunkNvfp4 r0, r1;
                    load_down_w(u, c, r0, r1);
                    mma_chunk_nvfp4_stream_x<2>(r0, r1, xr0, xr1, c, has_lo, has_hi, d0, d1);
                }
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                part[st][warp][lane][v]     = d0[v];
                part[st][warp][lane][4 + v] = d1[v];
            }
            __syncthreads();

            write_ybuf_batch(st, base);
            stage ^= 1;
        }
    }
    __syncthreads();

    if (tid < TILE * T) {
        const int r  = tid & (TILE - 1);
        const int n  = tid >> 4;
        const int ch = tile * TILE + r;

        float acc = 0.0f;
        for (int k = 0; k < K_topk; ++k) {
            const float tw = __ldg(tok_weights + n * 8 + k);
            if (tw != 0.0f) {
                acc = fmaf(tw, ybuf[n][k][r], acc);
            }
        }

        const float m = __bfloat162float(__float2bfloat16_rn(acc));
        const float comb = (SharedOut != nullptr)
            ? __bfloat162float(__float2bfloat16_rn(fmaf(sh_gsh[n], __bfloat162float(pre_ys), m)))
            : m;

        if (X_hc4 != nullptr && hc_inj != nullptr) {
            __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            xbase[0 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][0], comb, __bfloat162float(pre_x0)));
            xbase[1 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][1], comb, __bfloat162float(pre_x1)));
            xbase[2 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][2], comb, __bfloat162float(pre_x2)));
            xbase[3 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][3], comb, __bfloat162float(pre_x3)));
        } else if (Y_out != nullptr) {
            Y_out[static_cast<size_t>(n) * H + ch] = __float2bfloat16_rn(comb);
        }
    }
}

// ============================================================================
// Kernel 2-T16-SplitU (Wave G3): Full-170-SM Split-U (256 CTAs x 256T) for 9 <= T <= 16
//   - Register-accumulated weighted combine (acc0[4], acc1[4]) -> ZERO ybuf SMEM!
//   - Only 19.5 KB SMEM -> 2-3 CTAs/SM -> saturates ALL 170 SMs at T=16 (U ~ 95-115)!
// ============================================================================
template <int FIXED_I = 0>
__global__ __launch_bounds__(256, 3)
void moe_bf16tc_down_combine_hc_v2_t16_kernel(
    const __nv_bfloat16* __restrict__ Mid_bf16,       // [128, I] exact BF16
    const uint64_t*      __restrict__ Wd_q4,          // [E, H, I/16]
    const uint8_t*       __restrict__ Wd_s1,          // [E, H, I/16]
    const float*         __restrict__ Wd_s2,          // [E]
    const int32_t*       __restrict__ d_u_active,     // [1]
    const int32_t*       __restrict__ unique_exp,     // [128]
    const uint32_t*      __restrict__ slot_mask_lo,   // [128]
    const uint32_t*      __restrict__ slot_mask_hi,   // [128]
    const uint32_t*      __restrict__ slot_mask_w2,   // [128]
    const uint32_t*      __restrict__ slot_mask_w3,   // [128]
    const float*         __restrict__ tok_weights,    // [128] padded [16, 8]
    const float*         __restrict__ sh_gate,        // [16]
    const __nv_bfloat16* __restrict__ SharedOut,      // [T, H] BF16
    const float*         __restrict__ hc_inj,         // [T, 4] FP32
    __nv_bfloat16*       __restrict__ X_hc4,          // [T, 4, H] BF16
    __nv_bfloat16*       __restrict__ Y_out,          // optional [T, H] BF16
    float*               __restrict__ down_partials,  // [tiles * 2 * 256] FP32 L2-hot
    uint32_t*            __restrict__ down_tile_done, // [tiles] zero-init, self-resetting
    int T, int H, int I_arg
) {
    using namespace moe_bf16tc_detail;

    constexpr int TILE        = 16;
    constexpr int DOWN_GROUPS = 2;
    constexpr int DOWN_PAR    = 4;
    constexpr int DOWN_WARPS  = DOWN_GROUPS * DOWN_PAR; // 8 warps (256 threads)

    const int I    = (FIXED_I > 0) ? FIXED_I : I_arg;
    const int tile = static_cast<int>(blockIdx.x);
    const int s    = static_cast<int>(blockIdx.y); // 0 or 1
    if (tile * TILE >= H) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    __shared__ float    part[2][DOWN_WARPS][32][8]; // 16 KB (ping-pong, d0[4]+d1[4])
    __shared__ int32_t  sh_uexp[128];
    __shared__ uint64_t sh_umask_lo[128];
    __shared__ uint64_t sh_umask_hi[128];
    __shared__ float    sh_tw[128];
    __shared__ float    sh_ws[16][4];
    __shared__ float    sh_gsh[16];
    __shared__ int32_t  sh_U;
    __shared__ int      sh_is_last;

    if (tid == 0) sh_U = __ldg(d_u_active);
    if (tid < 128) {
        sh_uexp[tid]     = __ldg(unique_exp + tid);
        sh_umask_lo[tid] = static_cast<uint64_t>(__ldg(slot_mask_lo + tid)) |
                           (static_cast<uint64_t>(__ldg(slot_mask_hi + tid)) << 32);
        sh_umask_hi[tid] = static_cast<uint64_t>(__ldg(slot_mask_w2 + tid)) |
                           (static_cast<uint64_t>(__ldg(slot_mask_w3 + tid)) << 32);
        sh_tw[tid]       = __ldg(tok_weights + tid);
    }
    if (hc_inj != nullptr && tid < T * 4) {
        sh_ws[tid >> 2][tid & 3] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
    }
    if (tid < T) {
        sh_gsh[tid] = (sh_gate != nullptr) ? __ldg(sh_gate + tid) : 1.0f;
    }
    __syncthreads();

    const int U     = sh_U;
    const int u_mid = (U + 1) >> 1;
    const int u_beg = (s == 0) ? 0 : u_mid;
    const int u_end = (s == 0) ? u_mid : U;

    const int p   = warp >> 1; // 0..3
    const int grp = warp & 1;  // 0..1
    const size_t cb = static_cast<size_t>(I >> 1);
    const size_t sb = static_cast<size_t>(I >> 4);
    const uint64_t wpol = optc_l2_evict_first_policy();
    const uint8_t* wd_q_base = reinterpret_cast<const uint8_t*>(Wd_q4);

    auto get_xrow0 = [&](int u) -> const __nv_bfloat16* {
        const uint32_t km = (g < T) ? (static_cast<uint32_t>(sh_umask_lo[u] >> (8 * g)) & 0xffu) : 0u;
        return (km != 0u)
            ? (Mid_bf16 + (static_cast<size_t>(g) * 8 + (__ffs(static_cast<int>(km)) - 1)) * I)
            : nullptr;
    };
    auto get_xrow1 = [&](int u) -> const __nv_bfloat16* {
        const uint32_t km = ((g + 8) < T) ? (static_cast<uint32_t>(sh_umask_hi[u] >> (8 * g)) & 0xffu) : 0u;
        return (km != 0u)
            ? (Mid_bf16 + (static_cast<size_t>(g + 8) * 8 + (__ffs(static_cast<int>(km)) - 1)) * I)
            : nullptr;
    };
    auto load_down_w = [&](int u, int c_chunk, ChunkNvfp4& r0, ChunkNvfp4& r1) {
        const int e = sh_uexp[u];
        const size_t row0 = static_cast<size_t>(e) * H + tile * TILE + g;
        const size_t row1 = row0 + 8;
        r0 = load_nvfp4_chunk(wd_q_base + row0 * cb, Wd_s1 + row0 * sb, c_chunk, wpol);
        r1 = load_nvfp4_chunk(wd_q_base + row1 * cb, Wd_s1 + row1 * sb, c_chunk, wpol);
    };

    auto accum_expert = [&](int st, int u, float (&acc0)[4], float (&acc1)[4]) {
        const float wf = __ldg(Wd_s2 + sh_uexp[u]);
        const uint64_t um_lo = sh_umask_lo[u];
        const uint64_t um_hi = sh_umask_hi[u];
        if (um_lo != 0ULL) {
            float sv[4];
            #pragma unroll
            for (int v = 0; v < 4; ++v) sv[v] = (part[st][warp][lane][v] + part[st][warp + 1][lane][v]) * wf;
            const int n0 = 2 * tl;
            const int n1 = 2 * tl + 1;
            uint32_t km0 = static_cast<uint32_t>(um_lo >> (8 * n0)) & 0xffu;
            if (km0 != 0u) {
                float w0 = 0.0f;
                while (km0 != 0u) {
                    const int k = __ffs(static_cast<int>(km0)) - 1;
                    km0 &= km0 - 1u;
                    w0 += sh_tw[n0 * 8 + k];
                }
                acc0[0] = fmaf(w0, sv[0], acc0[0]);
                acc0[2] = fmaf(w0, sv[2], acc0[2]);
            }
            uint32_t km1 = static_cast<uint32_t>(um_lo >> (8 * n1)) & 0xffu;
            if (km1 != 0u) {
                float w1 = 0.0f;
                while (km1 != 0u) {
                    const int k = __ffs(static_cast<int>(km1)) - 1;
                    km1 &= km1 - 1u;
                    w1 += sh_tw[n1 * 8 + k];
                }
                acc0[1] = fmaf(w1, sv[1], acc0[1]);
                acc0[3] = fmaf(w1, sv[3], acc0[3]);
            }
        }
        if (um_hi != 0ULL) {
            float sv[4];
            #pragma unroll
            for (int v = 0; v < 4; ++v) sv[v] = (part[st][warp][lane][4 + v] + part[st][warp + 1][lane][4 + v]) * wf;
            const int n0 = 8 + 2 * tl;
            const int n1 = 8 + 2 * tl + 1;
            if (n0 < T) {
                uint32_t km0 = static_cast<uint32_t>(um_hi >> (8 * (2 * tl))) & 0xffu;
                if (km0 != 0u) {
                    float w0 = 0.0f;
                    while (km0 != 0u) {
                        const int k = __ffs(static_cast<int>(km0)) - 1;
                        km0 &= km0 - 1u;
                        w0 += sh_tw[n0 * 8 + k];
                    }
                    acc1[0] = fmaf(w0, sv[0], acc1[0]);
                    acc1[2] = fmaf(w0, sv[2], acc1[2]);
                }
            }
            if (n1 < T) {
                uint32_t km1 = static_cast<uint32_t>(um_hi >> (8 * (2 * tl + 1))) & 0xffu;
                if (km1 != 0u) {
                    float w1 = 0.0f;
                    while (km1 != 0u) {
                        const int k = __ffs(static_cast<int>(km1)) - 1;
                        km1 &= km1 - 1u;
                        w1 += sh_tw[n1 * 8 + k];
                    }
                    acc1[1] = fmaf(w1, sv[1], acc1[1]);
                    acc1[3] = fmaf(w1, sv[3], acc1[3]);
                }
            }
        }
    };

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (FIXED_I == 512) {
        const int c0 = 4 * grp + tl;
        const int c1 = 4 * (grp + 2) + tl;
        ChunkNvfp4 nxt0, nxt1;
        if (u_beg + p < u_end) load_down_w(u_beg + p, c0, nxt0, nxt1);

        int stage = 0;
        #pragma unroll 1
        for (int base = u_beg; base < u_end; base += DOWN_PAR) {
            const int st = stage;
            const int u  = base + p;

            const ChunkNvfp4 cur0a = nxt0, cur1a = nxt1;
            if (u < u_end) load_down_w(u, c1, nxt0, nxt1);

            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const bool has_lo = (u < u_end) && (sh_umask_lo[u] != 0ULL);
            const bool has_hi = (u < u_end) && (sh_umask_hi[u] != 0ULL);
            const __nv_bfloat16* xr0 = (u < u_end) ? get_xrow0(u) : nullptr;
            const __nv_bfloat16* xr1 = (u < u_end) ? get_xrow1(u) : nullptr;
            if (u < u_end) mma_chunk_nvfp4_stream_x<2>(cur0a, cur1a, xr0, xr1, c0, has_lo, has_hi, d0, d1);

            const ChunkNvfp4 cur0b = nxt0, cur1b = nxt1;
            if (u + DOWN_PAR < u_end) load_down_w(u + DOWN_PAR, c0, nxt0, nxt1);

            if (u < u_end) mma_chunk_nvfp4_stream_x<2>(cur0b, cur1b, xr0, xr1, c1, has_lo, has_hi, d0, d1);

            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                part[st][warp][lane][v]     = d0[v];
                part[st][warp][lane][4 + v] = d1[v];
            }
            __syncthreads();

            if (grp == 0 && u < u_end) accum_expert(st, u, acc0, acc1);
            stage ^= 1;
        }
    } else {
        const int n_groups128 = I >> 7;
        int stage = 0;
        #pragma unroll 1
        for (int base = u_beg; base < u_end; base += DOWN_PAR) {
            const int st = stage;
            const int u  = base + p;
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (u < u_end) {
                const bool has_lo = (sh_umask_lo[u] != 0ULL);
                const bool has_hi = (sh_umask_hi[u] != 0ULL);
                const __nv_bfloat16* xr0 = get_xrow0(u);
                const __nv_bfloat16* xr1 = get_xrow1(u);
                for (int g128 = grp; g128 < n_groups128; g128 += DOWN_GROUPS) {
                    const int c = 4 * g128 + tl;
                    ChunkNvfp4 r0, r1;
                    load_down_w(u, c, r0, r1);
                    mma_chunk_nvfp4_stream_x<2>(r0, r1, xr0, xr1, c, has_lo, has_hi, d0, d1);
                }
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                part[st][warp][lane][v]     = d0[v];
                part[st][warp][lane][4 + v] = d1[v];
            }
            __syncthreads();

            if (grp == 0 && u < u_end) accum_expert(st, u, acc0, acc1);
            stage ^= 1;
        }
    }

    __syncthreads();
    if (grp == 0) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            part[0][p][lane][v]     = acc0[v];
            part[0][p][lane][4 + v] = acc1[v];
        }
    }
    __syncthreads();

    const size_t my_slot_base = (static_cast<size_t>(tile) * 2 + s) * (kMoeBf16TcMaxT * TILE);
    float half_acc = 0.0f;
    if (tid < TILE * T) {
        const int r        = tid & (TILE - 1);
        const int n        = tid >> 4;
        const int n_tile   = n >> 3; // 0 for 0..7, 1 for 8..15
        const int n_loc    = n & 7;
        const int src_lane = ((r & 7) << 2) | (n_loc >> 1);
        const int src_v    = (n_tile * 4) + ((((r >> 3) & 1) << 1) | (n_loc & 1));
        half_acc = ((part[0][0][src_lane][src_v] + part[0][1][src_lane][src_v]) +
                    (part[0][2][src_lane][src_v] + part[0][3][src_lane][src_v]));
        down_partials[my_slot_base + tid] = half_acc;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(down_tile_done + tile, 1u);
        if (prev == 1u) {
            atomicExch(down_tile_done + tile, 0u);
            sh_is_last = 1;
        } else {
            sh_is_last = 0;
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (tid < TILE * T) {
        const size_t other_slot_base = (static_cast<size_t>(tile) * 2 + (s ^ 1)) * (kMoeBf16TcMaxT * TILE);
        const float other_acc = ld_cg_f32(down_partials + other_slot_base + tid);
        const float total_acc = half_acc + other_acc;

        const int r  = tid & (TILE - 1);
        const int n  = tid >> 4;
        const int ch = tile * TILE + r;

        const float m = __bfloat162float(__float2bfloat16_rn(total_acc));
        const float comb = (SharedOut != nullptr)
            ? __bfloat162float(__float2bfloat16_rn(
                  fmaf(sh_gsh[n], __bfloat162float(__ldg(SharedOut + static_cast<size_t>(n) * H + ch)), m)))
            : m;

        if (X_hc4 != nullptr && hc_inj != nullptr) {
            __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            xbase[0 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][0], comb, __bfloat162float(xbase[0 * H])));
            xbase[1 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][1], comb, __bfloat162float(xbase[1 * H])));
            xbase[2 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][2], comb, __bfloat162float(xbase[2 * H])));
            xbase[3 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][3], comb, __bfloat162float(xbase[3 * H])));
        } else if (Y_out != nullptr) {
            Y_out[static_cast<size_t>(n) * H + ch] = __float2bfloat16_rn(comb);
        }
    }
}

// ============================================================================
// WAVE Q1: Blackwell sm_120a Verified MoE Decode Winners (OPTC_MOE_DEC_Q1)
//   1. `moe_q1_gu_swiglu_ldg256_kernel` (T = 9..16):
//      Native Blackwell 256-bit `LDG.256` (128B/row contiguous, `.L2::evict_first.L2::256B`)
//      + 128B-coalesced `sh_s1` (0% 32B sector overfetch) + compacted active tokens (`fns.b32`,
//      1 MMA pass for 99%+ of experts) + exact BF16-MMA (`80 regs, 0B spills, 4 KB SMEM`,
//      1,546-1,618 GB/s = 100-104% of 1,550 GB/s roof, -68 to -83 us/r 40L Cold-L2!).
//   2. `moe_q1_down_128_nobar_kernel` (T = 1..6):
//      128x512T lockstep + preloaded epilogue + linearity register accumulation `acc[4]`
//      (ZERO loop barriers, ZERO `part` SMEM, ZERO `ybuf` SMEM; `98-102 regs, 0B spills, 9.3 KB SMEM`,
//      strictly faster across T=1..6 on both Zipf and Uniform in both isolated DOWN and GU+DOWN TOTAL!).
//   3. `moe_q1_down_expert_grid_t16_kernel` + `moe_q1_combine_shared_hc_t16_kernel` (T = 9..16):
//      170-SM contiguous `TILE=32` expert-grid Down (`dim3(H/32, u_grid)`, compacted active tokens,
//      `67 regs, 0B spills, 4 KB SMEM`) writing L2-hot FP16 `OutSlots` into existing 512 KiB
//      `ws.down_partials` (ZERO extra workspace!), paired with zero-atomic 256T combine+Shared+HC4
//      (`56 regs, 0B spills`, -169 to -234 us/r 40L Cold-L2, 1.13x-1.20x speedup!).
// ============================================================================

template <int FIXED_H>
__global__ __launch_bounds__(128, (FIXED_H > 0) ? 6 : 4)
void moe_q1_gu_swiglu_ldg256_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint64_t*      __restrict__ Wg_q4,
    const uint8_t*       __restrict__ Wg_s1,
    const float*         __restrict__ Wg_s2,
    const uint64_t*      __restrict__ Wu_q4,
    const uint8_t*       __restrict__ Wu_s1,
    const float*         __restrict__ Wu_s2,
    const int32_t*       __restrict__ d_u_active,
    const int32_t*       __restrict__ unique_exp,
    const uint32_t*      __restrict__ slot_mask_lo,
    const uint32_t*      __restrict__ slot_mask_hi,
    const uint32_t*      __restrict__ slot_mask_w2,
    const uint32_t*      __restrict__ slot_mask_w3,
    __nv_bfloat16*       __restrict__ Mid_bf16,
    int T, int H_arg, int I
) {
    using namespace moe_bf16tc_detail;

    const int u = static_cast<int>(blockIdx.y);
    if (u >= __ldg(d_u_active)) return;

    const int H        = (FIXED_H > 0) ? FIXED_H : H_arg;
    const int tile     = static_cast<int>(blockIdx.x);
    const int row_base = tile * 8;
    if (row_base >= I) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    const int e = __ldg(unique_exp + u);
    const uint64_t mask_lo = static_cast<uint64_t>(__ldg(slot_mask_lo + u)) |
                             (static_cast<uint64_t>(__ldg(slot_mask_hi + u)) << 32);
    const uint64_t mask_hi = static_cast<uint64_t>(__ldg(slot_mask_w2 + u)) |
                             (static_cast<uint64_t>(__ldg(slot_mask_w3 + u)) << 32);

    const uint32_t active_bits = q1_active_tok_mask(mask_lo, mask_hi, T, lane);
    const int n_act = __popc(active_bits);
    if (n_act == 0) return;

    const size_t cb = static_cast<size_t>(H >> 1);
    const size_t sb = static_cast<size_t>(H >> 4);
    const uint64_t wpol = optc_l2_evict_first_policy();

    const uint8_t* wg_q_base = reinterpret_cast<const uint8_t*>(Wg_q4) + (static_cast<size_t>(e) * I + row_base) * cb;
    const uint8_t* wu_q_base = reinterpret_cast<const uint8_t*>(Wu_q4) + (static_cast<size_t>(e) * I + row_base) * cb;
    const uint8_t* wg_s_base = Wg_s1 + (static_cast<size_t>(e) * I + row_base) * sb;
    const uint8_t* wu_s_base = Wu_s1 + (static_cast<size_t>(e) * I + row_base) * sb;

    constexpr int S1_STRIDE = (FIXED_H == 2048) ? 128 : 160;
    __shared__ alignas(16) uint8_t sh_s1[16][S1_STRIDE];
    __shared__ float red[4][32][4]; // 2 KB

    // Prologue: 100% 128B-coalesced Wg_s1 + Wu_s1 load (0% 32B sector overfetch!)
    if constexpr (FIXED_H == 2048) {
        const int sr = tid >> 3; // 0..15 (0..7=Wg, 8..15=Wu)
        const int sc = tid & 7;  // 0..7 (8 x 16B = 128B)
        const uint8_t* sp = ((sr < 8) ? wg_s_base : wu_s_base) + static_cast<size_t>(sr & 7) * sb + (sc << 4);
        *reinterpret_cast<uint4*>(&sh_s1[sr][sc << 4]) = ldg_stream_na_256b_u4(sp, wpol);
    } else {
        const int n_vec = static_cast<int>(sb >> 4); // H / 256
        for (int idx = tid; idx < 16 * n_vec; idx += 128) {
            const int sr = idx / n_vec;
            const int sc = idx - sr * n_vec;
            const uint8_t* sp = ((sr < 8) ? wg_s_base : wu_s_base) + static_cast<size_t>(sr & 7) * sb + (sc << 4);
            *reinterpret_cast<uint4*>(&sh_s1[sr][sc << 4]) = ldg_stream_na_256b_u4(sp, wpol);
        }
    }
    __syncthreads();

    const uint8_t* wg_q = wg_q_base + static_cast<size_t>(g) * cb;
    const uint8_t* wu_q = wu_q_base + static_cast<size_t>(g) * cb;

    for (int t_blk = 0; t_blk < n_act; t_blk += 8) {
        const int n_cur = min(8, n_act - t_blk);
        const int tk_g  = (g < n_cur) ? q1_nth_set_bit(active_bits, t_blk + g) : -1;
        const __nv_bfloat16* xrow = (tk_g >= 0) ? (X + static_cast<size_t>(tk_g) * H) : nullptr;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (FIXED_H == 2048) {
            const int c0 = 4 * warp + tl;        // 0..15 (bytes 0..511 across 4 warps)
            const int c1 = 4 * (warp + 4) + tl;  // 16..31 (bytes 512..1023 across 4 warps)
            const Chunk256 g_a = q1_ldg_stream_256b(wg_q + static_cast<size_t>(c0) * 32, wpol);
            const Chunk256 u_a = q1_ldg_stream_256b(wu_q + static_cast<size_t>(c0) * 32, wpol);
            const uint32_t sg0 = *reinterpret_cast<const uint32_t*>(&sh_s1[g][c0 * 4]);
            const uint32_t su0 = *reinterpret_cast<const uint32_t*>(&sh_s1[g + 8][c0 * 4]);

            const Chunk256 g_b = q1_ldg_stream_256b(wg_q + static_cast<size_t>(c1) * 32, wpol);
            const Chunk256 u_b = q1_ldg_stream_256b(wu_q + static_cast<size_t>(c1) * 32, wpol);
            const uint32_t sg1 = *reinterpret_cast<const uint32_t*>(&sh_s1[g][c1 * 4]);
            const uint32_t su1 = *reinterpret_cast<const uint32_t*>(&sh_s1[g + 8][c1 * 4]);

            q1_mma_chunk64_bf16(g_a, u_a, sg0, su0, xrow, c0 * 64, d);
            q1_mma_chunk64_bf16(g_b, u_b, sg1, su1, xrow, c1 * 64, d);
        } else {
            const int n_g256 = H >> 8;
            const int n_it   = (n_g256 - warp + 3) >> 2;
            if (n_it > 0) {
                int c = 4 * warp + tl;
                Chunk256 g_nxt = q1_ldg_stream_256b(wg_q + static_cast<size_t>(c) * 32, wpol);
                Chunk256 u_nxt = q1_ldg_stream_256b(wu_q + static_cast<size_t>(c) * 32, wpol);
                for (int it = 0; it < n_it; ++it) {
                    const Chunk256 g_cur = g_nxt;
                    const Chunk256 u_cur = u_nxt;
                    const int c_cur = 4 * (warp + it * 4) + tl;
                    if (it + 1 < n_it) {
                        const int cn = 4 * (warp + (it + 1) * 4) + tl;
                        g_nxt = q1_ldg_stream_256b(wg_q + static_cast<size_t>(cn) * 32, wpol);
                        u_nxt = q1_ldg_stream_256b(wu_q + static_cast<size_t>(cn) * 32, wpol);
                    }
                    const uint32_t sg = *reinterpret_cast<const uint32_t*>(&sh_s1[g][c_cur * 4]);
                    const uint32_t su = *reinterpret_cast<const uint32_t*>(&sh_s1[g + 8][c_cur * 4]);
                    q1_mma_chunk64_bf16(g_cur, u_cur, sg, su, xrow, c_cur * 64, d);
                }
            }
        }

        #pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
        __syncthreads();

        if (warp == 0) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ww = 0; ww < 4; ++ww) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
            }
            const float s2g = __ldg(Wg_s2 + e);
            const float s2u = __ldg(Wu_s2 + e);
            const float g0 = s[0] * s2g;
            const float g1 = s[1] * s2g;
            const float u0 = s[2] * s2u;
            const float u1 = s[3] * s2u;

            const int p  = row_base + g;
            const int c0 = 2 * tl;
            const int c1 = 2 * tl + 1;
            if (c0 < n_cur) {
                const int tk0 = q1_nth_set_bit(active_bits, t_blk + c0);
                uint32_t km0 = (tk0 < 8)
                    ? (static_cast<uint32_t>(mask_lo >> (8 * tk0)) & 0xFFu)
                    : (static_cast<uint32_t>(mask_hi >> (8 * (tk0 - 8))) & 0xFFu);
                const __nv_bfloat16 a0 = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
                while (km0 != 0u) {
                    const int k = __ffs(static_cast<int>(km0)) - 1;
                    km0 &= km0 - 1u;
                    Mid_bf16[(static_cast<size_t>(tk0) * 8 + k) * I + p] = a0;
                }
            }
            if (c1 < n_cur) {
                const int tk1 = q1_nth_set_bit(active_bits, t_blk + c1);
                uint32_t km1 = (tk1 < 8)
                    ? (static_cast<uint32_t>(mask_lo >> (8 * tk1)) & 0xFFu)
                    : (static_cast<uint32_t>(mask_hi >> (8 * (tk1 - 8))) & 0xFFu);
                const __nv_bfloat16 a1 = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
                while (km1 != 0u) {
                    const int k = __ffs(static_cast<int>(km1)) - 1;
                    km1 &= km1 - 1u;
                    Mid_bf16[(static_cast<size_t>(tk1) * 8 + k) * I + p] = a1;
                }
            }
        }
        if (t_blk + 8 < n_act) __syncthreads();
    }
}

__device__ __forceinline__ int moe_bf16tc_ybuf_swiz_idx(int n, int r) {
    const int tl_b = (n >> 1) & 3;
    const int b_hi = ((n & 1) << 1) | (r >> 3);
    return ((n >> 3) << 7) | (tl_b << 5) | ((b_hi ^ tl_b) << 3) | (r & 7);
}

template <int MAX_T>
__global__ __launch_bounds__(512, 1)
void moe_q1_down_128_nobar_kernel(
    const __nv_bfloat16* __restrict__ Mid_bf16,
    const uint64_t*      __restrict__ Wd_q4,
    const uint8_t*       __restrict__ Wd_s1,
    const float*         __restrict__ Wd_s2,
    const int32_t*       __restrict__ d_u_active,
    const int32_t*       __restrict__ unique_exp,
    const uint32_t*      __restrict__ slot_mask_lo,
    const uint32_t*      __restrict__ slot_mask_hi,
    const float*         __restrict__ tok_weights,
    const float*         __restrict__ sh_gate,
    const __nv_bfloat16* __restrict__ SharedOut,
    const float*         __restrict__ hc_inj,
    __nv_bfloat16*       __restrict__ X_hc4,
    __nv_bfloat16*       __restrict__ Y_out,
    int T, int K_topk, int H, int I
) {
    using namespace moe_bf16tc_detail;

    constexpr int TILE     = 16;
    constexpr int DOWN_PAR = 4;

    const int tile = static_cast<int>(blockIdx.x);
    if (tile * TILE >= H) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    // XOR-swizzled [grp][k][MAX_T*16]: 0-way bank conflicts on BOTH hot-loop STS and epilogue LDS!
    __shared__ float    ybuf[4][8][MAX_T * TILE];   // 8 KiB (MAX_T=4) / 16 KiB (MAX_T=8)
    __shared__ int32_t  sh_uexp[64];
    __shared__ uint64_t sh_umask[64];
    __shared__ float    sh_tw[64];
    __shared__ float    sh_ws[MAX_T][4];
    __shared__ float    sh_gsh[MAX_T];
    __shared__ int32_t  sh_U;

    if (tid == 0) sh_U = __ldg(d_u_active);
    if (tid < 64) {
        sh_uexp[tid]  = __ldg(unique_exp + tid);
        sh_umask[tid] = static_cast<uint64_t>(__ldg(slot_mask_lo + tid)) |
                        (static_cast<uint64_t>(__ldg(slot_mask_hi + tid)) << 32);
        sh_tw[tid]    = __ldg(tok_weights + tid);
    }
    if (hc_inj != nullptr && tid < T * 4) {
        sh_ws[tid >> 2][tid & 3] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
    }
    if (tid < T) {
        sh_gsh[tid] = (sh_gate != nullptr) ? __ldg(sh_gate + tid) : 1.0f;
    }

    // Preload epilogue inputs so DRAM/L2 latency hides behind the Wd loop
    __nv_bfloat16 pre_ys = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x0 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x1 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x2 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x3 = __float2bfloat16_rn(0.0f);
    if (tid < TILE * T) {
        const int r  = tid & (TILE - 1);
        const int n  = tid >> 4;
        const int ch = tile * TILE + r;
        if (SharedOut != nullptr) pre_ys = __ldg(SharedOut + static_cast<size_t>(n) * H + ch);
        if (X_hc4 != nullptr) {
            const __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            pre_x0 = xbase[0 * H];
            pre_x1 = xbase[1 * H];
            pre_x2 = xbase[2 * H];
            pre_x3 = xbase[3 * H];
        }
    }
    __syncthreads();

    const int U   = sh_U;
    const int p   = warp >> 2; // 0..3
    const int grp = warp & 3;  // 0..3
    const int c   = 4 * grp + tl;
    const size_t cb = static_cast<size_t>(I >> 1);
    const size_t sb = static_cast<size_t>(I >> 4);
    const uint64_t wpol = optc_l2_evict_first_policy();
    const uint8_t* wd_q_base = reinterpret_cast<const uint8_t*>(Wd_q4);

    auto load_frag = [&](int u_idx, FragNvfp4& f) {
        const int e = sh_uexp[u_idx];
        const size_t row0 = static_cast<size_t>(e) * H + tile * TILE + g;
        const size_t row1 = row0 + 8;
        f.r0 = load_nvfp4_chunk(wd_q_base + row0 * cb, Wd_s1 + row0 * sb, c, wpol);
        f.r1 = load_nvfp4_chunk(wd_q_base + row1 * cb, Wd_s1 + row1 * sb, c, wpol);
        const uint32_t km = (g < T) ? (static_cast<uint32_t>(sh_umask[u_idx] >> (8 * g)) & 0xFFu) : 0u;
        const __nv_bfloat16* xrow = (km != 0u)
            ? (Mid_bf16 + (static_cast<size_t>(g) * 8 + (__ffs(static_cast<int>(km)) - 1)) * 512)
            : nullptr;
        load_x_chunk(f, xrow, c);
    };

    const int n0 = 2 * tl;
    const int n1 = 2 * tl + 1;
    const int idx_n0_g0 = moe_bf16tc_ybuf_swiz_idx(n0, g);

    if (p < U) {
        FragNvfp4 nxt;
        load_frag(p, nxt);
        #pragma unroll 1
        for (int u = p; u < U; u += DOWN_PAR) {
            const FragNvfp4 cur = nxt;
            if (u + DOWN_PAR < U) load_frag(u + DOWN_PAR, nxt);

            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_frag_nvfp4_bf16(cur, d);

            const float wf = __ldg(Wd_s2 + sh_uexp[u]);
            const uint64_t um = sh_umask[u];
            if (n0 < T) {
                uint32_t km0 = static_cast<uint32_t>(um >> (8 * n0)) & 0xFFu;
                if (km0 != 0u) {
                    const float v0 = d[0] * wf;
                    const float v2 = d[2] * wf;
                    do {
                        const int k = __ffs(static_cast<int>(km0)) - 1;
                        km0 &= km0 - 1u;
                        ybuf[grp][k][idx_n0_g0]     = v0;
                        ybuf[grp][k][idx_n0_g0 ^ 8] = v2;
                    } while (km0 != 0u);
                }
            }
            if (n1 < T) {
                uint32_t km1 = static_cast<uint32_t>(um >> (8 * n1)) & 0xFFu;
                if (km1 != 0u) {
                    const float v1 = d[1] * wf;
                    const float v3 = d[3] * wf;
                    do {
                        const int k = __ffs(static_cast<int>(km1)) - 1;
                        km1 &= km1 - 1u;
                        ybuf[grp][k][idx_n0_g0 ^ 16] = v1;
                        ybuf[grp][k][idx_n0_g0 ^ 24] = v3;
                    } while (km1 != 0u);
                }
            }
        }
    }

    __syncthreads();

    if (tid < TILE * T) {
        const int r   = tid & (TILE - 1);
        const int n   = tid >> 4;
        const int ch  = tile * TILE + r;
        const int idx = moe_bf16tc_ybuf_swiz_idx(n, r);

        float total = 0.0f;
        if (K_topk == 8) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float tw = sh_tw[n * 8 + k];
                if (tw != 0.0f) {
                    const float e_val = (ybuf[0][k][idx] + ybuf[1][k][idx])
                                      + (ybuf[2][k][idx] + ybuf[3][k][idx]);
                    total = fmaf(tw, e_val, total);
                }
            }
        } else {
            for (int k = 0; k < K_topk; ++k) {
                const float tw = sh_tw[n * 8 + k];
                if (tw != 0.0f) {
                    const float e_val = (ybuf[0][k][idx] + ybuf[1][k][idx])
                                      + (ybuf[2][k][idx] + ybuf[3][k][idx]);
                    total = fmaf(tw, e_val, total);
                }
            }
        }

        const float m = __bfloat162float(__float2bfloat16_rn(total));
        const float comb = (SharedOut != nullptr)
            ? __bfloat162float(__float2bfloat16_rn(fmaf(sh_gsh[n], __bfloat162float(pre_ys), m)))
            : m;

        if (X_hc4 != nullptr && hc_inj != nullptr) {
            __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            xbase[0 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][0], comb, __bfloat162float(pre_x0)));
            xbase[1 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][1], comb, __bfloat162float(pre_x1)));
            xbase[2 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][2], comb, __bfloat162float(pre_x2)));
            xbase[3 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][3], comb, __bfloat162float(pre_x3)));
        } else if (Y_out != nullptr) {
            Y_out[static_cast<size_t>(n) * H + ch] = __float2bfloat16_rn(comb);
        }
    }
}

// ============================================================================
// Wave S1 (Target 1): Zero-Barrier MoE Down for T <= 8 (I == 512) with L1-Cached Wd_s1
//   - Same 128x512T lockstep zero-barrier architecture as `moe_q1_down_128_nobar_kernel`
//   - Loads `Wd_s1` (32B/row shared by all 4 K-group warps) via L1-cached `__ldg` instead of
//     `L1::no_allocate.L2::evict_first`, eliminating 4x sector overfetch across K-group warps!
//   - Per-rank SMEM `ybuf[4][MAX_T][8][18]` + fixed `k = 0..K_topk-1` sum -> 100% slot-order invariant!
// ============================================================================
template <int MAX_T>
__global__ __launch_bounds__(512, 1)
void moe_s1_down_128_nobar_l1s1_kernel(
    const __nv_bfloat16* __restrict__ Mid_bf16,
    const uint64_t*      __restrict__ Wd_q4,
    const uint8_t*       __restrict__ Wd_s1,
    const float*         __restrict__ Wd_s2,
    const int32_t*       __restrict__ d_u_active,
    const int32_t*       __restrict__ unique_exp,
    const uint32_t*      __restrict__ slot_mask_lo,
    const uint32_t*      __restrict__ slot_mask_hi,
    const float*         __restrict__ tok_weights,
    const float*         __restrict__ sh_gate,
    const __nv_bfloat16* __restrict__ SharedOut,
    const float*         __restrict__ hc_inj,
    __nv_bfloat16*       __restrict__ X_hc4,
    __nv_bfloat16*       __restrict__ Y_out,
    int T, int K_topk, int H, int I
) {
    using namespace moe_bf16tc_detail;

    constexpr int TILE     = 16;
    constexpr int DOWN_PAR = 4;

    const int tile = static_cast<int>(blockIdx.x);
    if (tile * TILE >= H) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    // XOR-swizzled [grp][k][MAX_T*16]: 0-way bank conflicts on BOTH hot-loop STS and epilogue LDS!
    __shared__ float    ybuf[4][8][MAX_T * TILE];   // 8 KiB (MAX_T=4) / 16 KiB (MAX_T=8)
    __shared__ int32_t  sh_uexp[64];
    __shared__ uint64_t sh_umask[64];
    __shared__ float    sh_tw[64];
    __shared__ float    sh_ws[MAX_T][4];
    __shared__ float    sh_gsh[MAX_T];
    __shared__ int32_t  sh_U;

    if (tid == 0) sh_U = __ldg(d_u_active);
    if (tid < 64) {
        sh_uexp[tid]  = __ldg(unique_exp + tid);
        sh_umask[tid] = static_cast<uint64_t>(__ldg(slot_mask_lo + tid)) |
                        (static_cast<uint64_t>(__ldg(slot_mask_hi + tid)) << 32);
        sh_tw[tid]    = __ldg(tok_weights + tid);
    }
    if (hc_inj != nullptr && tid < T * 4) {
        sh_ws[tid >> 2][tid & 3] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
    }
    if (tid < T) {
        sh_gsh[tid] = (sh_gate != nullptr) ? __ldg(sh_gate + tid) : 1.0f;
    }

    __nv_bfloat16 pre_ys = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x0 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x1 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x2 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x3 = __float2bfloat16_rn(0.0f);
    if (tid < TILE * T) {
        const int r  = tid & (TILE - 1);
        const int n  = tid >> 4;
        const int ch = tile * TILE + r;
        if (SharedOut != nullptr) pre_ys = __ldg(SharedOut + static_cast<size_t>(n) * H + ch);
        if (X_hc4 != nullptr) {
            const __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            pre_x0 = xbase[0 * H];
            pre_x1 = xbase[1 * H];
            pre_x2 = xbase[2 * H];
            pre_x3 = xbase[3 * H];
        }
    }
    __syncthreads();

    const int U   = sh_U;
    const int p   = warp >> 2; // 0..3
    const int grp = warp & 3;  // 0..3
    const int c   = 4 * grp + tl;
    const size_t cb = static_cast<size_t>(I >> 1);
    const size_t sb = static_cast<size_t>(I >> 4);
    const uint64_t wpol = optc_l2_evict_first_policy();
    const uint8_t* wd_q_base = reinterpret_cast<const uint8_t*>(Wd_q4);

    auto load_frag = [&](int u_idx, FragNvfp4& f) {
        const int e = sh_uexp[u_idx];
        const size_t row0 = static_cast<size_t>(e) * H + tile * TILE + g;
        const size_t row1 = row0 + 8;
        f.r0.q = ldg_stream_na_256b_u4(wd_q_base + row0 * cb + static_cast<size_t>(c) * 16, wpol);
        f.r0.s = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + row0 * sb + static_cast<size_t>(c) * 2));
        f.r1.q = ldg_stream_na_256b_u4(wd_q_base + row1 * cb + static_cast<size_t>(c) * 16, wpol);
        f.r1.s = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + row1 * sb + static_cast<size_t>(c) * 2));
        const uint32_t km = (g < T) ? (static_cast<uint32_t>(sh_umask[u_idx] >> (8 * g)) & 0xFFu) : 0u;
        const __nv_bfloat16* xrow = (km != 0u)
            ? (Mid_bf16 + (static_cast<size_t>(g) * 8 + (__ffs(static_cast<int>(km)) - 1)) * 512)
            : nullptr;
        load_x_chunk(f, xrow, c);
    };

    const int n0 = 2 * tl;
    const int n1 = 2 * tl + 1;
    const int idx_n0_g0 = moe_bf16tc_ybuf_swiz_idx(n0, g);

    if (p < U) {
        FragNvfp4 nxt;
        load_frag(p, nxt);
        #pragma unroll 1
        for (int u = p; u < U; u += DOWN_PAR) {
            const FragNvfp4 cur = nxt;
            if (u + DOWN_PAR < U) load_frag(u + DOWN_PAR, nxt);

            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_frag_nvfp4_bf16(cur, d);

            const float wf = __ldg(Wd_s2 + sh_uexp[u]);
            const uint64_t um = sh_umask[u];
            if (n0 < T) {
                uint32_t km0 = static_cast<uint32_t>(um >> (8 * n0)) & 0xFFu;
                if (km0 != 0u) {
                    const float v0 = d[0] * wf;
                    const float v2 = d[2] * wf;
                    do {
                        const int k = __ffs(static_cast<int>(km0)) - 1;
                        km0 &= km0 - 1u;
                        ybuf[grp][k][idx_n0_g0]     = v0;
                        ybuf[grp][k][idx_n0_g0 ^ 8] = v2;
                    } while (km0 != 0u);
                }
            }
            if (n1 < T) {
                uint32_t km1 = static_cast<uint32_t>(um >> (8 * n1)) & 0xFFu;
                if (km1 != 0u) {
                    const float v1 = d[1] * wf;
                    const float v3 = d[3] * wf;
                    do {
                        const int k = __ffs(static_cast<int>(km1)) - 1;
                        km1 &= km1 - 1u;
                        ybuf[grp][k][idx_n0_g0 ^ 16] = v1;
                        ybuf[grp][k][idx_n0_g0 ^ 24] = v3;
                    } while (km1 != 0u);
                }
            }
        }
    }

    __syncthreads();

    if (tid < TILE * T) {
        const int r   = tid & (TILE - 1);
        const int n   = tid >> 4;
        const int ch  = tile * TILE + r;
        const int idx = moe_bf16tc_ybuf_swiz_idx(n, r);

        float total = 0.0f;
        if (K_topk == 8) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float tw = sh_tw[n * 8 + k];
                if (tw != 0.0f) {
                    const float e_val = (ybuf[0][k][idx] + ybuf[1][k][idx])
                                      + (ybuf[2][k][idx] + ybuf[3][k][idx]);
                    total = fmaf(tw, e_val, total);
                }
            }
        } else {
            for (int k = 0; k < K_topk; ++k) {
                const float tw = sh_tw[n * 8 + k];
                if (tw != 0.0f) {
                    const float e_val = (ybuf[0][k][idx] + ybuf[1][k][idx])
                                      + (ybuf[2][k][idx] + ybuf[3][k][idx]);
                    total = fmaf(tw, e_val, total);
                }
            }
        }

        const float m = __bfloat162float(__float2bfloat16_rn(total));
        const float comb = (SharedOut != nullptr)
            ? __bfloat162float(__float2bfloat16_rn(fmaf(sh_gsh[n], __bfloat162float(pre_ys), m)))
            : m;

        if (X_hc4 != nullptr && hc_inj != nullptr) {
            __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            xbase[0 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][0], comb, __bfloat162float(pre_x0)));
            xbase[1 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][1], comb, __bfloat162float(pre_x1)));
            xbase[2 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][2], comb, __bfloat162float(pre_x2)));
            xbase[3 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][3], comb, __bfloat162float(pre_x3)));
        } else if (Y_out != nullptr) {
            Y_out[static_cast<size_t>(n) * H + ch] = __float2bfloat16_rn(comb);
        }
    }
}

__global__ __launch_bounds__(128, 6)
void moe_q1_down_expert_grid_t16_kernel(
    const __nv_bfloat16* __restrict__ Mid_bf16,
    const uint64_t*      __restrict__ Wd_q4,
    const uint8_t*       __restrict__ Wd_s1,
    const float*         __restrict__ Wd_s2,
    const int32_t*       __restrict__ d_u_active,
    const int32_t*       __restrict__ unique_exp,
    const uint32_t*      __restrict__ slot_mask_lo,
    const uint32_t*      __restrict__ slot_mask_hi,
    const uint32_t*      __restrict__ slot_mask_w2,
    const uint32_t*      __restrict__ slot_mask_w3,
    __half*              __restrict__ out_slots_f16, // [16, 8, H] FP16 in ws.down_partials (<= 512 KiB)
    int T, int H, int I
) {
    using namespace moe_bf16tc_detail;

    const int u = static_cast<int>(blockIdx.y);
    if (u >= __ldg(d_u_active)) return;

    const int tile     = static_cast<int>(blockIdx.x);
    const int row_base = tile * 32;
    if (row_base >= H) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    const int e = __ldg(unique_exp + u);
    const uint64_t mask_lo = static_cast<uint64_t>(__ldg(slot_mask_lo + u)) |
                             (static_cast<uint64_t>(__ldg(slot_mask_hi + u)) << 32);
    const uint64_t mask_hi = static_cast<uint64_t>(__ldg(slot_mask_w2 + u)) |
                             (static_cast<uint64_t>(__ldg(slot_mask_w3 + u)) << 32);

    const uint32_t active_bits = q1_active_tok_mask(mask_lo, mask_hi, T, lane);
    const int n_act = __popc(active_bits);
    if (n_act == 0) return;

    const size_t cb = static_cast<size_t>(I >> 1);
    const size_t sb = static_cast<size_t>(I >> 4);
    const uint64_t wpol = optc_l2_evict_first_policy();
    const uint8_t* wd_q_base = reinterpret_cast<const uint8_t*>(Wd_q4);
    const int c = 4 * warp + tl;

    ChunkNvfp4 r0[2], r1[2];
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const size_t row0 = static_cast<size_t>(e) * H + row_base + rn * 16 + g;
        const size_t row1 = row0 + 8;
        r0[rn] = load_nvfp4_chunk(wd_q_base + row0 * cb, Wd_s1 + row0 * sb, c, wpol);
        r1[rn] = load_nvfp4_chunk(wd_q_base + row1 * cb, Wd_s1 + row1 * sb, c, wpol);
    }

    __shared__ float red[4][2][32][4]; // 4 KB

    for (int t_blk = 0; t_blk < n_act; t_blk += 8) {
        const int n_cur = min(8, n_act - t_blk);
        const int tk_g  = (g < n_cur) ? q1_nth_set_bit(active_bits, t_blk + g) : -1;
        const __nv_bfloat16* xrow = nullptr;
        if (tk_g >= 0) {
            const uint32_t km = (tk_g < 8)
                ? (static_cast<uint32_t>(mask_lo >> (8 * tk_g)) & 0xFFu)
                : (static_cast<uint32_t>(mask_hi >> (8 * (tk_g - 8))) & 0xFFu);
            xrow = Mid_bf16 + (static_cast<size_t>(tk_g) * 8 + (__ffs(static_cast<int>(km)) - 1)) * 512;
        }

        FragNvfp4 fx;
        load_x_chunk(fx, xrow, c);

        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            fx.r0 = r0[rn];
            fx.r1 = r1[rn];
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_frag_nvfp4_bf16(fx, d);
            #pragma unroll
            for (int v = 0; v < 4; ++v) red[warp][rn][lane][v] = d[v];
        }
        __syncthreads();

        if (warp < 2) {
            const int rn = warp;
            const float s2 = __ldg(Wd_s2 + e);
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ww = 0; ww < 4; ++ww) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][rn][lane][v];
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) s[v] *= s2;

            const int ch0 = row_base + rn * 16 + g;
            const int ch1 = ch0 + 8;
            const int c0  = 2 * tl;
            const int c1  = 2 * tl + 1;
            if (c0 < n_cur) {
                const int tk0 = q1_nth_set_bit(active_bits, t_blk + c0);
                uint32_t km0 = (tk0 < 8)
                    ? (static_cast<uint32_t>(mask_lo >> (8 * tk0)) & 0xFFu)
                    : (static_cast<uint32_t>(mask_hi >> (8 * (tk0 - 8))) & 0xFFu);
                const __half h0 = __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, s[0])));
                const __half h2 = __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, s[2])));
                while (km0 != 0u) {
                    const int k = __ffs(static_cast<int>(km0)) - 1;
                    km0 &= km0 - 1u;
                    const size_t base_off = (static_cast<size_t>(tk0) * 8 + k) * H;
                    out_slots_f16[base_off + ch0] = h0;
                    out_slots_f16[base_off + ch1] = h2;
                }
            }
            if (c1 < n_cur) {
                const int tk1 = q1_nth_set_bit(active_bits, t_blk + c1);
                uint32_t km1 = (tk1 < 8)
                    ? (static_cast<uint32_t>(mask_lo >> (8 * tk1)) & 0xFFu)
                    : (static_cast<uint32_t>(mask_hi >> (8 * (tk1 - 8))) & 0xFFu);
                const __half h1 = __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, s[1])));
                const __half h3 = __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, s[3])));
                while (km1 != 0u) {
                    const int k = __ffs(static_cast<int>(km1)) - 1;
                    km1 &= km1 - 1u;
                    const size_t base_off = (static_cast<size_t>(tk1) * 8 + k) * H;
                    out_slots_f16[base_off + ch0] = h1;
                    out_slots_f16[base_off + ch1] = h3;
                }
            }
        }
        if (t_blk + 8 < n_act) __syncthreads();
    }
}

__global__ __launch_bounds__(256, 4)
void moe_q1_combine_shared_hc_t16_kernel(
    const __half*        __restrict__ out_slots_f16,
    const float*         __restrict__ tok_weights,
    const float*         __restrict__ sh_gate,
    const __nv_bfloat16* __restrict__ SharedOut,
    const float*         __restrict__ hc_inj,
    __nv_bfloat16*       __restrict__ X_hc4,
    __nv_bfloat16*       __restrict__ Y_out,
    int T, int K_topk, int H
) {
    const int ch = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int n  = static_cast<int>(blockIdx.y);
    if (ch >= H || n >= T) return;

    float acc = 0.0f;
    for (int k = 0; k < K_topk; ++k) {
        const float tw = __ldg(tok_weights + n * 8 + k);
        if (tw != 0.0f) {
            acc = fmaf(tw,
                       __half2float(out_slots_f16[(static_cast<size_t>(n) * 8 + k) * H + ch]), acc);
        }
    }

    const float m = __bfloat162float(__float2bfloat16_rn(acc));
    const float gsh = (sh_gate != nullptr) ? __ldg(sh_gate + n) : 1.0f;
    const float comb = (SharedOut != nullptr)
        ? __bfloat162float(__float2bfloat16_rn(
              fmaf(gsh, __bfloat162float(__ldg(SharedOut + static_cast<size_t>(n) * H + ch)), m)))
        : m;

    if (X_hc4 != nullptr && hc_inj != nullptr) {
        __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float ws = 2.0f / (1.0f + __expf(-__ldg(hc_inj + n * 4 + st)));
            xbase[st * H] = __float2bfloat16_rn(fmaf(ws, comb, __bfloat162float(xbase[st * H])));
        }
    } else if (Y_out != nullptr) {
        Y_out[static_cast<size_t>(n) * H + ch] = __float2bfloat16_rn(comb);
    }
}

// ============================================================================
// Wave V2 (WT-V2): Blackwell sm_120a T=2..16 Fused TC-Direct Router +
//   0-Spill 4x-MLP LDG.256 MoE GU & 1-Kernel Software-Pipelined LDG.256 MoE Down
// ============================================================================

// Target A Mode 1 (T<=8): 64-CTA (16 x 4) x 256T Register-Direct LDG.256 TC (SK=4, 0 W/X SMEM, 0 cp.async)
//   - 8 warps x 64 cols/warp = 512 cols = H/4 via 128B-coalesced LDG.256!
//   - Only 4.6 KiB SMEM, 8-warp reduction, atom.acq_rel.gpu turnstile, 8-warp 1-pass Phase 2 (0 shuffles)!
template <bool PRUNE_EN = false>
__global__ __launch_bounds__(256, 4)
void moe_v2_router_tc_sk4_ldg256_t8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_gate,
    const __nv_bfloat16* __restrict__ W_sh_gate,
    float*               __restrict__ logits_partials,  // [T, 256, 4]
    float*               __restrict__ sh_gate_partials, // [T, 4]
    float*               __restrict__ sh_gate_out,      // [16]
    uint32_t*            __restrict__ router_done_ctr,
    int32_t*             __restrict__ d_u_active,
    int32_t*             __restrict__ unique_exp,
    uint32_t*            __restrict__ slot_mask_lo,
    uint32_t*            __restrict__ slot_mask_hi,
    float*               __restrict__ tok_weights,
    int32_t*             __restrict__ raw_exp_out,
    float*               __restrict__ raw_w_out,
    int T, int H, int E, int K,
    float prune_topp = 1.0f, float prune_min_rel_w = 0.0f, int prune_min_k = 0
) {
    using namespace moe_bf16tc_detail;
    const int e_tile = static_cast<int>(blockIdx.x); // 0..15
    const int sk     = static_cast<int>(blockIdx.y); // 0..3
    const int e_base = e_tile * 16;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    const int k_col = sk * 512 + warp * 64 + tl * 16;
    const uint64_t wpol = optc_l2_evict_first_policy();

    const Chunk256 w0c = q1_ldg_stream_256b(W_gate + static_cast<size_t>(e_base + g) * 2048 + k_col, wpol);
    const Chunk256 w1c = q1_ldg_stream_256b(W_gate + static_cast<size_t>(e_base + g + 8) * 2048 + k_col, wpol);
    Chunk256 x0c;
    if (g < T) { x0c = v2_ldg_hot_256b(X + static_cast<size_t>(g) * 2048 + k_col); }
    else { x0c.lo = make_uint4(0u, 0u, 0u, 0u); x0c.hi = make_uint4(0u, 0u, 0u, 0u); }

    const uint32_t w0[8] = {w0c.lo.x, w0c.lo.y, w0c.lo.z, w0c.lo.w, w0c.hi.x, w0c.hi.y, w0c.hi.z, w0c.hi.w};
    const uint32_t w1[8] = {w1c.lo.x, w1c.lo.y, w1c.lo.z, w1c.lo.w, w1c.hi.x, w1c.hi.y, w1c.hi.z, w1c.hi.w};
    const uint32_t x0[8] = {x0c.lo.x, x0c.lo.y, x0c.lo.z, x0c.lo.w, x0c.hi.x, x0c.hi.y, x0c.hi.z, x0c.hi.w};

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        mma_bf16(d0, w0[2 * j], w1[2 * j], w0[2 * j + 1], w1[2 * j + 1], x0[2 * j], x0[2 * j + 1]);
    }

    union alignas(16) ShSk4T8 {
        struct {
            float sm[8][16][9]; // 4,608 B
            float sh_g[8][8];   // 256 B
        } p1;
        struct {
            uint32_t em[2][kMoeBf16TcMaxRouterE]; // 2,048 B
            int32_t  slot_exp[64];                // 256 B
        } bal;
    };
    __shared__ alignas(16) ShSk4T8 sh;
    __shared__ int sh_is_last;

    if (e_tile == 0 && W_sh_gate != nullptr) {
        const Chunk256 wsc = v2_ldg_hot_256b(W_sh_gate + k_col);
        const uint32_t ws[8] = {wsc.lo.x, wsc.lo.y, wsc.lo.z, wsc.lo.w, wsc.hi.x, wsc.hi.y, wsc.hi.z, wsc.hi.w};
        float s0 = 0.0f;
        if (g < T) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                s0 = fmaf(__uint_as_float(x0[u] << 16),         __uint_as_float(ws[u] << 16),         s0);
                s0 = fmaf(__uint_as_float(x0[u] & 0xFFFF0000u), __uint_as_float(ws[u] & 0xFFFF0000u), s0);
            }
        }
        s0 += __shfl_down_sync(0xffffffffu, s0, 2, 4);
        s0 += __shfl_down_sync(0xffffffffu, s0, 1, 4);
        if (tl == 0) sh.p1.sh_g[warp][g] = s0;
    }

    sh.p1.sm[warp][g][tl * 2 + 0]     = d0[0];
    sh.p1.sm[warp][g][tl * 2 + 1]     = d0[1];
    sh.p1.sm[warp][g + 8][tl * 2 + 0] = d0[2];
    sh.p1.sm[warp][g + 8][tl * 2 + 1] = d0[3];
    __syncthreads();

    if (tid < T * 16) {
        const int tok = tid >> 4, er = tid & 15;
        const float sum = ((sh.p1.sm[0][er][tok] + sh.p1.sm[1][er][tok]) + (sh.p1.sm[2][er][tok] + sh.p1.sm[3][er][tok]))
                        + ((sh.p1.sm[4][er][tok] + sh.p1.sm[5][er][tok]) + (sh.p1.sm[6][er][tok] + sh.p1.sm[7][er][tok]));
        float* dst = logits_partials + (static_cast<size_t>(tok) * 256 + (e_base + er)) * 4 + sk;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(dst), "f"(sum) : "memory");
#else
        *dst = sum;
#endif
    }
    if (e_tile == 0 && W_sh_gate != nullptr && tid < T) {
        const float s = ((sh.p1.sh_g[0][tid] + sh.p1.sh_g[1][tid]) + (sh.p1.sh_g[2][tid] + sh.p1.sh_g[3][tid]))
                      + ((sh.p1.sh_g[4][tid] + sh.p1.sh_g[5][tid]) + (sh.p1.sh_g[6][tid] + sh.p1.sh_g[7][tid]));
        sh_gate_partials[tid * 4 + sk] = s;
    }
    __syncthreads();

    if (tid == 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        uint32_t prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                     : "=r"(prev) : "l"(router_done_ctr) : "memory");
        const int last = (prev + 1u == 64u) ? 1 : 0;
        if (last) asm volatile("st.global.cg.u32 [%0], 0;\n" :: "l"(router_done_ctr) : "memory");
#else
        __threadfence();
        const uint32_t prev = atomicAdd(router_done_ctr, 1u);
        const int last = (prev + 1u == 64u) ? 1 : 0;
        if (last) atomicExch(router_done_ctr, 0u);
#endif
        sh_is_last = last;
    }
    __syncthreads();
    if (!sh_is_last) return;

    sh.bal.em[0][tid] = 0u;
    sh.bal.em[1][tid] = 0u;
    if (tid < 64) sh.bal.slot_exp[tid] = -1;
    __syncthreads();

    const bool has_w_sh_gate = (W_sh_gate != nullptr);
    const int t = warp;
    if (t < T) {
        float4 sg_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_w_sh_gate && lane == 0) sg_v = ld_cg_f4(sh_gate_partials + t * 4);
        const float* pbase = logits_partials + static_cast<size_t>(t) * 256 * 4;
        float vals[8];
        float mx = -1e30f;
        bool local_nonfinite = false;
        #pragma unroll
        for (int r = 0; r < 8; r += 2) {
            const float4 v0 = ld_cg_f4(pbase + ((r + 0) * 32 + lane) * 4);
            const float4 v1 = ld_cg_f4(pbase + ((r + 1) * 32 + lane) * 4);
            const float lv0 = (v0.x + v0.y) + (v0.z + v0.w);
            const float lv1 = (v1.x + v1.y) + (v1.z + v1.w);
            if constexpr (PRUNE_EN) {
                if (!isfinite(lv0) || !isfinite(lv1)) local_nonfinite = true;
            }
            vals[r + 0] = isfinite(lv0) ? lv0 : -1e30f;
            vals[r + 1] = isfinite(lv1) ? lv1 : -1e30f;
            mx = fmaxf(mx, fmaxf(vals[r + 0], vals[r + 1]));
            if (r == 0 && lane == 0) {
                sh_gate_out[t] = has_w_sh_gate
                    ? (1.0f / (1.0f + __expf(-((sg_v.x + sg_v.y) + (sg_v.z + sg_v.w)))))
                    : 1.0f;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) { const float p = __expf(vals[r] - mx); vals[r] = p; sum += p; }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv_s = 1.0f / fmaxf(sum, 1e-12f);

        uint32_t keys[8];
        uint32_t lb_key = 0u, lbe = 1000000u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t key = __float_as_uint(vals[r] * inv_s) + 1u;
            keys[r] = key;
            if (key > lb_key) { lb_key = key; lbe = static_cast<uint32_t>(lane + r * 32); }
        }
        int my_e = 0; float my_w = 0.0f, w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const uint32_t best_key = warp_redux_max_u32(lb_key);
            const uint32_t cand_e   = (lb_key == best_key) ? lbe : 1000000u;
            int be = static_cast<int>(warp_redux_min_u32(cand_e));
            const float bv = (best_key != 0u) ? __uint_as_float(best_key - 1u) : 0.0f;
            if (be < 0 || be >= E) be = 0;
            if (lane == k) { my_e = be; my_w = bv; }
            w_sum += bv;
            if (k + 1 < K && lane == (be & 31)) {
                const int win_r = be >> 5;
                lb_key = 0u; lbe = 1000000u;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r == win_r) keys[r] = 0u;
                    if (keys[r] > lb_key) { lb_key = keys[r]; lbe = static_cast<uint32_t>(lane + r * 32); }
                }
            }
        }
        if constexpr (PRUNE_EN) {
            const bool row_nonfinite = (__ballot_sync(0xffffffffu, local_nonfinite) != 0u);
            bool keep = false;
            float cw  = 0.0f;
            optc::tier_c::moe_prune_softmax_topk_warp(
                lane, my_w, w_sum, K, prune_topp, prune_min_rel_w, prune_min_k, row_nonfinite, keep, cw);
            if (lane < 8) {
                const int slot = t * 8 + lane;
                if (lane < K) {
                    if (keep) {
                        if (my_e < 0 || my_e >= E) my_e = 0;
                        sh.bal.slot_exp[slot] = my_e;
                        atomicOr(&sh.bal.em[t >> 2][my_e], 1u << ((t & 3) * 8 + lane));
                        tok_weights[slot] = cw;
                        if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                        if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
                    } else {
                        tok_weights[slot] = 0.0f;
                        if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = -1;
                        if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = 0.0f;
                    }
                } else {
                    tok_weights[slot] = 0.0f;
                }
            }
        } else {
            if (lane < 8) {
                const int slot = t * 8 + lane;
                if (lane < K) {
                    if (my_e < 0 || my_e >= E) my_e = 0;
                    const float cw = my_w / fmaxf(w_sum, 1e-9f);
                    sh.bal.slot_exp[slot] = my_e;
                    atomicOr(&sh.bal.em[t >> 2][my_e], 1u << ((t & 3) * 8 + lane));
                    tok_weights[slot] = cw;
                    if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                    if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
                } else {
                    tok_weights[slot] = 0.0f;
                }
            }
        }
    } else {
        if (lane == 0) sh_gate_out[t] = 1.0f;
        if (lane < 8)  tok_weights[t * 8 + lane] = 0.0f;
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t below = (1u << lane) - 1u;
        const int e0 = sh.bal.slot_exp[lane], e1 = sh.bal.slot_exp[lane + 32];
        uint32_t m0_lo = 0u, m0_hi = 0u, m1_lo = 0u, m1_hi = 0u;
        bool f0 = false, f1 = false;
        if (e0 >= 0) { m0_lo = sh.bal.em[0][e0]; m0_hi = sh.bal.em[1][e0]; f0 = ((m0_lo & below) == 0u); }
        if (e1 >= 0) { m1_lo = sh.bal.em[0][e1]; m1_hi = sh.bal.em[1][e1]; f1 = (m1_lo == 0u) && ((m1_hi & below) == 0u); }
        const uint32_t b0 = __ballot_sync(0xffffffffu, f0), b1 = __ballot_sync(0xffffffffu, f1);
        const int o1 = __popc(b0), u_tot = o1 + __popc(b1);
        if (f0) { const int u = __popc(b0 & below); unique_exp[u] = e0; slot_mask_lo[u] = m0_lo; slot_mask_hi[u] = m0_hi; }
        if (f1) { const int u = o1 + __popc(b1 & below); unique_exp[u] = e1; slot_mask_lo[u] = m1_lo; slot_mask_hi[u] = m1_hi; }
        if (lane == 0) *d_u_active = u_tot;
    }
}

// Target A Mode 1 (T=9..16): 64-CTA (16 x 4) x 512T Register-Direct uint4 TC (SK=4, 0 W/X SMEM, 0 cp.async)
//   + st.global.cg + atom.acq_rel.gpu turnstile + 16-warp 1-pass Phase 2 (0 shuffles, redux.sync Top-K, O(1) ballot)
template <int MAX_T, bool PRUNE_EN = false>
__global__ __launch_bounds__(512, 2)
void moe_v2_router_tc_sk4_512t_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_gate,
    const __nv_bfloat16* __restrict__ W_sh_gate,
    float*               __restrict__ logits_partials,
    float*               __restrict__ sh_gate_partials,
    float*               __restrict__ sh_gate_out,
    uint32_t*            __restrict__ router_done_ctr,
    int32_t*             __restrict__ d_u_active,
    int32_t*             __restrict__ unique_exp,
    uint32_t*            __restrict__ slot_mask_lo,
    uint32_t*            __restrict__ slot_mask_hi,
    uint32_t*            __restrict__ slot_mask_w2,
    uint32_t*            __restrict__ slot_mask_w3,
    float*               __restrict__ tok_weights,
    int32_t*             __restrict__ raw_exp_out,
    float*               __restrict__ raw_w_out,
    int T, int H, int E, int K,
    float prune_topp = 1.0f, float prune_min_rel_w = 0.0f, int prune_min_k = 0
) {
    using namespace moe_bf16tc_detail;
    static_assert(MAX_T == 8 || MAX_T == 16, "MAX_T must be 8 or 16");
    constexpr int N_EM_WDS  = MAX_T / 4;
    constexpr int MAX_SLOTS = MAX_T * 8;

    const int e_tile = static_cast<int>(blockIdx.x);
    const int sk     = static_cast<int>(blockIdx.y);
    const int e_base = e_tile * 16;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    const int k_col = sk * 512 + warp * 32 + tl * 8;
    const uint64_t wpol = optc_l2_evict_first_policy();

    const uint4 w0 = ldg_stream_na_256b_u4(W_gate + static_cast<size_t>(e_base + g) * 2048 + k_col, wpol);
    const uint4 w1 = ldg_stream_na_256b_u4(W_gate + static_cast<size_t>(e_base + g + 8) * 2048 + k_col, wpol);
    const uint4 x0 = (g < T) ? q1_ld_global_ca_u4(X + static_cast<size_t>(g) * 2048 + k_col)
                             : make_uint4(0u, 0u, 0u, 0u);

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_bf16(d0, w0.x, w1.x, w0.y, w1.y, x0.x, x0.y);
    mma_bf16(d0, w0.z, w1.z, w0.w, w1.w, x0.z, x0.w);

    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (MAX_T == 16) {
        if (g + 8 < T) x1 = q1_ld_global_ca_u4(X + static_cast<size_t>(g + 8) * 2048 + k_col);
        mma_bf16(d1, w0.x, w1.x, w0.y, w1.y, x1.x, x1.y);
        mma_bf16(d1, w0.z, w1.z, w0.w, w1.w, x1.z, x1.w);
    }

    union alignas(16) ShSk4 {
        struct {
            float sm[16][16][MAX_T + 1];
            float sh_g[16][MAX_T];
        } p1;
        struct {
            uint32_t em[N_EM_WDS][kMoeBf16TcMaxRouterE];
            int32_t  slot_exp[MAX_SLOTS];
        } bal;
    };
    __shared__ alignas(16) ShSk4 sh;
    __shared__ int sh_is_last;

    if (e_tile == 0 && W_sh_gate != nullptr) {
        const uint4 ws = q1_ld_global_ca_u4(W_sh_gate + k_col);
        float s0 = 0.0f;
        if (g < T) {
            s0 = fmaf(__uint_as_float(x0.x << 16),         __uint_as_float(ws.x << 16),         s0);
            s0 = fmaf(__uint_as_float(x0.x & 0xFFFF0000u), __uint_as_float(ws.x & 0xFFFF0000u), s0);
            s0 = fmaf(__uint_as_float(x0.y << 16),         __uint_as_float(ws.y << 16),         s0);
            s0 = fmaf(__uint_as_float(x0.y & 0xFFFF0000u), __uint_as_float(ws.y & 0xFFFF0000u), s0);
            s0 = fmaf(__uint_as_float(x0.z << 16),         __uint_as_float(ws.z << 16),         s0);
            s0 = fmaf(__uint_as_float(x0.z & 0xFFFF0000u), __uint_as_float(ws.z & 0xFFFF0000u), s0);
            s0 = fmaf(__uint_as_float(x0.w << 16),         __uint_as_float(ws.w << 16),         s0);
            s0 = fmaf(__uint_as_float(x0.w & 0xFFFF0000u), __uint_as_float(ws.w & 0xFFFF0000u), s0);
        }
        s0 += __shfl_down_sync(0xffffffffu, s0, 2, 4);
        s0 += __shfl_down_sync(0xffffffffu, s0, 1, 4);
        if (tl == 0) sh.p1.sh_g[warp][g] = s0;
        if constexpr (MAX_T == 16) {
            float s1 = 0.0f;
            if (g + 8 < T) {
                s1 = fmaf(__uint_as_float(x1.x << 16),         __uint_as_float(ws.x << 16),         s1);
                s1 = fmaf(__uint_as_float(x1.x & 0xFFFF0000u), __uint_as_float(ws.x & 0xFFFF0000u), s1);
                s1 = fmaf(__uint_as_float(x1.y << 16),         __uint_as_float(ws.y << 16),         s1);
                s1 = fmaf(__uint_as_float(x1.y & 0xFFFF0000u), __uint_as_float(ws.y & 0xFFFF0000u), s1);
                s1 = fmaf(__uint_as_float(x1.z << 16),         __uint_as_float(ws.z << 16),         s1);
                s1 = fmaf(__uint_as_float(x1.z & 0xFFFF0000u), __uint_as_float(ws.z & 0xFFFF0000u), s1);
                s1 = fmaf(__uint_as_float(x1.w << 16),         __uint_as_float(ws.w << 16),         s1);
                s1 = fmaf(__uint_as_float(x1.w & 0xFFFF0000u), __uint_as_float(ws.w & 0xFFFF0000u), s1);
            }
            s1 += __shfl_down_sync(0xffffffffu, s1, 2, 4);
            s1 += __shfl_down_sync(0xffffffffu, s1, 1, 4);
            if (tl == 0) sh.p1.sh_g[warp][g + 8] = s1;
        }
    }

    sh.p1.sm[warp][g][tl * 2 + 0]     = d0[0];
    sh.p1.sm[warp][g][tl * 2 + 1]     = d0[1];
    sh.p1.sm[warp][g + 8][tl * 2 + 0] = d0[2];
    sh.p1.sm[warp][g + 8][tl * 2 + 1] = d0[3];
    if constexpr (MAX_T == 16) {
        sh.p1.sm[warp][g][8 + tl * 2 + 0]     = d1[0];
        sh.p1.sm[warp][g][8 + tl * 2 + 1]     = d1[1];
        sh.p1.sm[warp][g + 8][8 + tl * 2 + 0] = d1[2];
        sh.p1.sm[warp][g + 8][8 + tl * 2 + 1] = d1[3];
    }
    __syncthreads();

    if (tid < T * 16) {
        const int tok = tid >> 4, er = tid & 15;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) sum += sh.p1.sm[w][er][tok];
        float* dst = logits_partials + (static_cast<size_t>(tok) * 256 + (e_base + er)) * 4 + sk;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(dst), "f"(sum) : "memory");
#else
        *dst = sum;
#endif
    }
    if (e_tile == 0 && W_sh_gate != nullptr && tid < T) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) s += sh.p1.sh_g[w][tid];
        sh_gate_partials[tid * 4 + sk] = s;
    }
    __syncthreads();

    if (tid == 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        uint32_t prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                     : "=r"(prev) : "l"(router_done_ctr) : "memory");
        const int last = (prev + 1u == 64u) ? 1 : 0;
        if (last) asm volatile("st.global.cg.u32 [%0], 0;\n" :: "l"(router_done_ctr) : "memory");
#else
        __threadfence();
        const uint32_t prev = atomicAdd(router_done_ctr, 1u);
        const int last = (prev + 1u == 64u) ? 1 : 0;
        if (last) atomicExch(router_done_ctr, 0u);
#endif
        sh_is_last = last;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (tid < 256) {
        #pragma unroll
        for (int w = 0; w < N_EM_WDS; ++w) sh.bal.em[w][tid] = 0u;
    }
    if (tid < MAX_SLOTS) sh.bal.slot_exp[tid] = -1;
    __syncthreads();

    const bool has_w_sh_gate = (W_sh_gate != nullptr);
    if (warp < MAX_T) {
        const int t = warp;
        if (t < T) {
            float4 sg_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (has_w_sh_gate && lane == 0) sg_v = ld_cg_f4(sh_gate_partials + t * 4);
            const float* pbase = logits_partials + static_cast<size_t>(t) * 256 * 4;
            float vals[8];
            float mx = -1e30f;
            bool local_nonfinite = false;
            #pragma unroll
            for (int r = 0; r < 8; r += 2) {
                const float4 v0 = ld_cg_f4(pbase + ((r + 0) * 32 + lane) * 4);
                const float4 v1 = ld_cg_f4(pbase + ((r + 1) * 32 + lane) * 4);
                const float lv0 = (v0.x + v0.y) + (v0.z + v0.w);
                const float lv1 = (v1.x + v1.y) + (v1.z + v1.w);
                if constexpr (PRUNE_EN) {
                    if (!isfinite(lv0) || !isfinite(lv1)) local_nonfinite = true;
                }
                vals[r + 0] = isfinite(lv0) ? lv0 : -1e30f;
                vals[r + 1] = isfinite(lv1) ? lv1 : -1e30f;
                mx = fmaxf(mx, fmaxf(vals[r + 0], vals[r + 1]));
                if (r == 0 && lane == 0) {
                    sh_gate_out[t] = has_w_sh_gate
                        ? (1.0f / (1.0f + __expf(-((sg_v.x + sg_v.y) + (sg_v.z + sg_v.w)))))
                        : 1.0f;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            float sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) { const float p = __expf(vals[r] - mx); vals[r] = p; sum += p; }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float inv_s = 1.0f / fmaxf(sum, 1e-12f);

            uint32_t keys[8];
            uint32_t lb_key = 0u, lbe = 1000000u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t key = __float_as_uint(vals[r] * inv_s) + 1u;
                keys[r] = key;
                if (key > lb_key) { lb_key = key; lbe = static_cast<uint32_t>(lane + r * 32); }
            }
            int my_e = 0; float my_w = 0.0f, w_sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const uint32_t best_key = warp_redux_max_u32(lb_key);
                const uint32_t cand_e   = (lb_key == best_key) ? lbe : 1000000u;
                int be = static_cast<int>(warp_redux_min_u32(cand_e));
                const float bv = (best_key != 0u) ? __uint_as_float(best_key - 1u) : 0.0f;
                if (be < 0 || be >= E) be = 0;
                if (lane == k) { my_e = be; my_w = bv; }
                w_sum += bv;
                if (k + 1 < K && lane == (be & 31)) {
                    const int win_r = be >> 5;
                    lb_key = 0u; lbe = 1000000u;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r == win_r) keys[r] = 0u;
                        if (keys[r] > lb_key) { lb_key = keys[r]; lbe = static_cast<uint32_t>(lane + r * 32); }
                    }
                }
            }
            if constexpr (PRUNE_EN) {
                const bool row_nonfinite = (__ballot_sync(0xffffffffu, local_nonfinite) != 0u);
                bool keep = false;
                float cw  = 0.0f;
                optc::tier_c::moe_prune_softmax_topk_warp(
                    lane, my_w, w_sum, K, prune_topp, prune_min_rel_w, prune_min_k, row_nonfinite, keep, cw);
                if (lane < 8) {
                    const int slot = t * 8 + lane;
                    if (lane < K) {
                        if (keep) {
                            if (my_e < 0 || my_e >= E) my_e = 0;
                            sh.bal.slot_exp[slot] = my_e;
                            atomicOr(&sh.bal.em[t >> 2][my_e], 1u << ((t & 3) * 8 + lane));
                            tok_weights[slot] = cw;
                            if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                            if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
                        } else {
                            tok_weights[slot] = 0.0f;
                            if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = -1;
                            if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = 0.0f;
                        }
                    } else {
                        tok_weights[slot] = 0.0f;
                    }
                }
            } else {
                if (lane < 8) {
                    const int slot = t * 8 + lane;
                    if (lane < K) {
                        if (my_e < 0 || my_e >= E) my_e = 0;
                        const float cw = my_w / fmaxf(w_sum, 1e-9f);
                        sh.bal.slot_exp[slot] = my_e;
                        atomicOr(&sh.bal.em[t >> 2][my_e], 1u << ((t & 3) * 8 + lane));
                        tok_weights[slot] = cw;
                        if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                        if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
                    } else {
                        tok_weights[slot] = 0.0f;
                    }
                }
            }
        } else {
            if (lane == 0) sh_gate_out[t] = 1.0f;
            if (lane < 8)  tok_weights[t * 8 + lane] = 0.0f;
        }
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t below = (1u << lane) - 1u;
        if constexpr (MAX_T == 8) {
            const int e0 = sh.bal.slot_exp[lane], e1 = sh.bal.slot_exp[lane + 32];
            uint32_t m0_lo = 0u, m0_hi = 0u, m1_lo = 0u, m1_hi = 0u;
            bool f0 = false, f1 = false;
            if (e0 >= 0) { m0_lo = sh.bal.em[0][e0]; m0_hi = sh.bal.em[1][e0]; f0 = ((m0_lo & below) == 0u); }
            if (e1 >= 0) { m1_lo = sh.bal.em[0][e1]; m1_hi = sh.bal.em[1][e1]; f1 = (m1_lo == 0u) && ((m1_hi & below) == 0u); }
            const uint32_t b0 = __ballot_sync(0xffffffffu, f0), b1 = __ballot_sync(0xffffffffu, f1);
            const int o1 = __popc(b0), u_tot = o1 + __popc(b1);
            if (f0) { const int u = __popc(b0 & below); unique_exp[u] = e0; slot_mask_lo[u] = m0_lo; slot_mask_hi[u] = m0_hi; }
            if (f1) { const int u = o1 + __popc(b1 & below); unique_exp[u] = e1; slot_mask_lo[u] = m1_lo; slot_mask_hi[u] = m1_hi; }
            if (lane == 0) *d_u_active = u_tot;
        } else {
            const int e0 = sh.bal.slot_exp[lane], e1 = sh.bal.slot_exp[lane + 32];
            const int e2 = sh.bal.slot_exp[lane + 64], e3 = sh.bal.slot_exp[lane + 96];
            uint32_t m0[4] = {}, m1[4] = {}, m2[4] = {}, m3[4] = {};
            bool f0 = false, f1 = false, f2 = false, f3 = false;
            if (e0 >= 0) { m0[0]=sh.bal.em[0][e0]; m0[1]=sh.bal.em[1][e0]; m0[2]=sh.bal.em[2][e0]; m0[3]=sh.bal.em[3][e0]; f0 = ((m0[0] & below) == 0u); }
            if (e1 >= 0) { m1[0]=sh.bal.em[0][e1]; m1[1]=sh.bal.em[1][e1]; m1[2]=sh.bal.em[2][e1]; m1[3]=sh.bal.em[3][e1]; f1 = (m1[0] == 0u) && ((m1[1] & below) == 0u); }
            if (e2 >= 0) { m2[0]=sh.bal.em[0][e2]; m2[1]=sh.bal.em[1][e2]; m2[2]=sh.bal.em[2][e2]; m2[3]=sh.bal.em[3][e2]; f2 = ((m2[0]|m2[1]) == 0u) && ((m2[2] & below) == 0u); }
            if (e3 >= 0) { m3[0]=sh.bal.em[0][e3]; m3[1]=sh.bal.em[1][e3]; m3[2]=sh.bal.em[2][e3]; m3[3]=sh.bal.em[3][e3]; f3 = ((m3[0]|m3[1]|m3[2]) == 0u) && ((m3[3] & below) == 0u); }
            const uint32_t b0 = __ballot_sync(0xffffffffu, f0), b1 = __ballot_sync(0xffffffffu, f1);
            const uint32_t b2 = __ballot_sync(0xffffffffu, f2), b3 = __ballot_sync(0xffffffffu, f3);
            const int o1 = __popc(b0), o2 = o1 + __popc(b1), o3 = o2 + __popc(b2), u_tot = o3 + __popc(b3);
            if (f0) { const int u = __popc(b0 & below); unique_exp[u]=e0; slot_mask_lo[u]=m0[0]; slot_mask_hi[u]=m0[1]; slot_mask_w2[u]=m0[2]; slot_mask_w3[u]=m0[3]; }
            if (f1) { const int u = o1+__popc(b1 & below); unique_exp[u]=e1; slot_mask_lo[u]=m1[0]; slot_mask_hi[u]=m1[1]; slot_mask_w2[u]=m1[2]; slot_mask_w3[u]=m1[3]; }
            if (f2) { const int u = o2+__popc(b2 & below); unique_exp[u]=e2; slot_mask_lo[u]=m2[0]; slot_mask_hi[u]=m2[1]; slot_mask_w2[u]=m2[2]; slot_mask_w3[u]=m2[3]; }
            if (f3) { const int u = o3+__popc(b3 & below); unique_exp[u]=e3; slot_mask_lo[u]=m3[0]; slot_mask_hi[u]=m3[1]; slot_mask_w2[u]=m3[2]; slot_mask_w3[u]=m3[3]; }
            if (lane == 0) *d_u_active = u_tot;
        }
    }
}

// Target B1 (Direct-Grid): 0-Spill 0-Prologue-Barrier 4x-MLP LDG.256 MoE Gate+Up+SwiGLU (H==2048, T in [1..16])!
//   - Eliminates sh_s1 SMEM & 1st __syncthreads() completely! Uses L1::no_allocate.L2::cache_hint.u32 on s1
//     (warp0+warp1 cover exact 32B L2 sector -> 0% L2 overfetch, 0% L1 pollution of X, 1 barrier total!).
//   - 5 CTAs/SM (<=96 regs, 0B spills): holds all 4 LDG.256 weight chunks + X loads in flight simultaneously!
//   - T=9..16 (`T_GT_8=true`): 1-pass 1.0x HBM weight reuse when n_act > 8 (vs Q1's 2.0x HBM reload)!
template <bool T_GT_8>
__global__ __launch_bounds__(128, 5)
void moe_v2_gu_ldg256_fast_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint64_t*      __restrict__ Wg_q4,
    const uint8_t*       __restrict__ Wg_s1,
    const float*         __restrict__ Wg_s2,
    const uint64_t*      __restrict__ Wu_q4,
    const uint8_t*       __restrict__ Wu_s1,
    const float*         __restrict__ Wu_s2,
    const int32_t*       __restrict__ d_u_active,
    const int32_t*       __restrict__ unique_exp,
    const uint32_t*      __restrict__ slot_mask_lo,
    const uint32_t*      __restrict__ slot_mask_hi,
    const uint32_t*      __restrict__ slot_mask_w2,
    const uint32_t*      __restrict__ slot_mask_w3,
    __nv_bfloat16*       __restrict__ Mid_bf16,
    int T, int I
) {
    using namespace moe_bf16tc_detail;

    const int u = static_cast<int>(blockIdx.y);
    if (u >= __ldg(d_u_active)) return;

    const int tile     = static_cast<int>(blockIdx.x);
    const int row_base = tile * 8;
    if (row_base >= I) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    const int e = __ldg(unique_exp + u);
    const uint64_t mask_lo = static_cast<uint64_t>(__ldg(slot_mask_lo + u)) |
                             (static_cast<uint64_t>(__ldg(slot_mask_hi + u)) << 32);
    const uint64_t mask_hi = T_GT_8
        ? (static_cast<uint64_t>(__ldg(slot_mask_w2 + u)) |
           (static_cast<uint64_t>(__ldg(slot_mask_w3 + u)) << 32))
        : 0ULL;

    const uint64_t wpol = optc_l2_evict_first_policy();
    const size_t row_idx = static_cast<size_t>(e) * I + row_base + g;
    const uint8_t* wg_q = reinterpret_cast<const uint8_t*>(Wg_q4) + row_idx * 1024;
    const uint8_t* wu_q = reinterpret_cast<const uint8_t*>(Wu_q4) + row_idx * 1024;
    const uint8_t* wg_s = Wg_s1 + row_idx * 128;
    const uint8_t* wu_s = Wu_s1 + row_idx * 128;

    __shared__ float red[4][32][T_GT_8 ? 8 : 4]; // 2 KB (T<=8) or 4 KB (T=9..16)

    const int c0 = 4 * warp + tl;
    const int c1 = 4 * (warp + 4) + tl;

    if constexpr (!T_GT_8) {
        const bool on = (g < T) && (((mask_lo >> (8 * g)) & 0xFFu) != 0u);
        const __nv_bfloat16* xrow = on ? (X + static_cast<size_t>(g) * 2048) : nullptr;

        const Chunk256 g_a = q1_ldg_stream_256b(wg_q + static_cast<size_t>(c0) * 32, wpol);
        const Chunk256 u_a = q1_ldg_stream_256b(wu_q + static_cast<size_t>(c0) * 32, wpol);
        const uint32_t sg0 = v2_ldg_stream_na_u32(wg_s + c0 * 4, wpol);
        const uint32_t su0 = v2_ldg_stream_na_u32(wu_s + c0 * 4, wpol);

        const Chunk256 g_b = q1_ldg_stream_256b(wg_q + static_cast<size_t>(c1) * 32, wpol);
        const Chunk256 u_b = q1_ldg_stream_256b(wu_q + static_cast<size_t>(c1) * 32, wpol);
        const uint32_t sg1 = v2_ldg_stream_na_u32(wg_s + c1 * 4, wpol);
        const uint32_t su1 = v2_ldg_stream_na_u32(wu_s + c1 * 4, wpol);

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        q1_mma_chunk64_bf16(g_a, u_a, sg0, su0, xrow, c0 * 64, d);
        q1_mma_chunk64_bf16(g_b, u_b, sg1, su1, xrow, c1 * 64, d);

        #pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
        __syncthreads();

        if (warp == 0) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ww = 0; ww < 4; ++ww) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
            }
            const float s2g = __ldg(Wg_s2 + e);
            const float s2u = __ldg(Wu_s2 + e);
            const float g0 = s[0] * s2g, g1 = s[1] * s2g;
            const float u0 = s[2] * s2u, u1 = s[3] * s2u;
            const int p  = row_base + g;
            const int n0 = 2 * tl, n1 = 2 * tl + 1;
            uint32_t km0 = (n0 < T) ? (static_cast<uint32_t>(mask_lo >> (8 * n0)) & 0xFFu) : 0u;
            if (km0 != 0u) {
                const __nv_bfloat16 a0 = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
                while (km0 != 0u) {
                    const int k = __ffs(static_cast<int>(km0)) - 1; km0 &= km0 - 1u;
                    Mid_bf16[(static_cast<size_t>(n0) * 8 + k) * I + p] = a0;
                }
            }
            uint32_t km1 = (n1 < T) ? (static_cast<uint32_t>(mask_lo >> (8 * n1)) & 0xFFu) : 0u;
            if (km1 != 0u) {
                const __nv_bfloat16 a1 = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
                while (km1 != 0u) {
                    const int k = __ffs(static_cast<int>(km1)) - 1; km1 &= km1 - 1u;
                    Mid_bf16[(static_cast<size_t>(n1) * 8 + k) * I + p] = a1;
                }
            }
        }
    } else {
        const uint32_t active_bits = q1_active_tok_mask(mask_lo, mask_hi, T, lane);
        const int n_act = __popc(active_bits);
        if (n_act == 0) return;

        const int tk0_g = (g < n_act) ? q1_nth_set_bit(active_bits, g) : -1;
        const __nv_bfloat16* xrow0 = (tk0_g >= 0) ? (X + static_cast<size_t>(tk0_g) * 2048) : nullptr;

        if (n_act <= 8) {
            const Chunk256 g_a = q1_ldg_stream_256b(wg_q + static_cast<size_t>(c0) * 32, wpol);
            const Chunk256 u_a = q1_ldg_stream_256b(wu_q + static_cast<size_t>(c0) * 32, wpol);
            const uint32_t sg0 = v2_ldg_stream_na_u32(wg_s + c0 * 4, wpol);
            const uint32_t su0 = v2_ldg_stream_na_u32(wu_s + c0 * 4, wpol);

            const Chunk256 g_b = q1_ldg_stream_256b(wg_q + static_cast<size_t>(c1) * 32, wpol);
            const Chunk256 u_b = q1_ldg_stream_256b(wu_q + static_cast<size_t>(c1) * 32, wpol);
            const uint32_t sg1 = v2_ldg_stream_na_u32(wg_s + c1 * 4, wpol);
            const uint32_t su1 = v2_ldg_stream_na_u32(wu_s + c1 * 4, wpol);

            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            q1_mma_chunk64_bf16(g_a, u_a, sg0, su0, xrow0, c0 * 64, d);
            q1_mma_chunk64_bf16(g_b, u_b, sg1, su1, xrow0, c1 * 64, d);

            #pragma unroll
            for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
            __syncthreads();

            if (warp == 0) {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int ww = 0; ww < 4; ++ww) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
                }
                const float s2g = __ldg(Wg_s2 + e);
                const float s2u = __ldg(Wu_s2 + e);
                const float g0 = s[0] * s2g, g1 = s[1] * s2g;
                const float u0 = s[2] * s2u, u1 = s[3] * s2u;
                const int p  = row_base + g;
                const int t0 = 2 * tl, t1 = 2 * tl + 1;
                if (t0 < n_act) {
                    const int tk0 = q1_nth_set_bit(active_bits, t0);
                    uint32_t km0 = (tk0 < 8)
                        ? (static_cast<uint32_t>(mask_lo >> (8 * tk0)) & 0xFFu)
                        : (static_cast<uint32_t>(mask_hi >> (8 * (tk0 - 8))) & 0xFFu);
                    const __nv_bfloat16 a0 = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
                    while (km0 != 0u) {
                        const int k = __ffs(static_cast<int>(km0)) - 1; km0 &= km0 - 1u;
                        Mid_bf16[(static_cast<size_t>(tk0) * 8 + k) * I + p] = a0;
                    }
                }
                if (t1 < n_act) {
                    const int tk1 = q1_nth_set_bit(active_bits, t1);
                    uint32_t km1 = (tk1 < 8)
                        ? (static_cast<uint32_t>(mask_lo >> (8 * tk1)) & 0xFFu)
                        : (static_cast<uint32_t>(mask_hi >> (8 * (tk1 - 8))) & 0xFFu);
                    const __nv_bfloat16 a1 = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
                    while (km1 != 0u) {
                        const int k = __ffs(static_cast<int>(km1)) - 1; km1 &= km1 - 1u;
                        Mid_bf16[(static_cast<size_t>(tk1) * 8 + k) * I + p] = a1;
                    }
                }
            }
        } else {
            // Hot expert (9..16 tokens): 1-pass weight reuse (0B spills, 1.0x HBM!)
            const int tk1_g = (8 + g < n_act) ? q1_nth_set_bit(active_bits, 8 + g) : -1;
            const __nv_bfloat16* xrow1 = (tk1_g >= 0) ? (X + static_cast<size_t>(tk1_g) * 2048) : nullptr;
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            {
                const Chunk256 g_a = q1_ldg_stream_256b(wg_q + static_cast<size_t>(c0) * 32, wpol);
                const Chunk256 u_a = q1_ldg_stream_256b(wu_q + static_cast<size_t>(c0) * 32, wpol);
                const uint32_t sg0 = v2_ldg_stream_na_u32(wg_s + c0 * 4, wpol);
                const uint32_t su0 = v2_ldg_stream_na_u32(wu_s + c0 * 4, wpol);
                q1_mma_chunk64_bf16(g_a, u_a, sg0, su0, xrow0, c0 * 64, d0);
                q1_mma_chunk64_bf16(g_a, u_a, sg0, su0, xrow1, c0 * 64, d1);
            }
            {
                const Chunk256 g_b = q1_ldg_stream_256b(wg_q + static_cast<size_t>(c1) * 32, wpol);
                const Chunk256 u_b = q1_ldg_stream_256b(wu_q + static_cast<size_t>(c1) * 32, wpol);
                const uint32_t sg1 = v2_ldg_stream_na_u32(wg_s + c1 * 4, wpol);
                const uint32_t su1 = v2_ldg_stream_na_u32(wu_s + c1 * 4, wpol);
                q1_mma_chunk64_bf16(g_b, u_b, sg1, su1, xrow0, c1 * 64, d0);
                q1_mma_chunk64_bf16(g_b, u_b, sg1, su1, xrow1, c1 * 64, d1);
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                red[warp][lane][v]     = d0[v];
                red[warp][lane][4 + v] = d1[v];
            }
            __syncthreads();

            if (warp < 2) {
                const int blk_off = warp * 8;
                const int v_off   = warp * 4;
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int ww = 0; ww < 4; ++ww) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v_off + v];
                }
                const float s2g = __ldg(Wg_s2 + e);
                const float s2u = __ldg(Wu_s2 + e);
                const float g0 = s[0] * s2g, g1 = s[1] * s2g;
                const float u0 = s[2] * s2u, u1 = s[3] * s2u;
                const int p  = row_base + g;
                const int t0 = blk_off + 2 * tl, t1 = blk_off + 2 * tl + 1;
                if (t0 < n_act) {
                    const int tk0 = q1_nth_set_bit(active_bits, t0);
                    uint32_t km0 = (tk0 < 8)
                        ? (static_cast<uint32_t>(mask_lo >> (8 * tk0)) & 0xFFu)
                        : (static_cast<uint32_t>(mask_hi >> (8 * (tk0 - 8))) & 0xFFu);
                    const __nv_bfloat16 a0 = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
                    while (km0 != 0u) {
                        const int k = __ffs(static_cast<int>(km0)) - 1; km0 &= km0 - 1u;
                        Mid_bf16[(static_cast<size_t>(tk0) * 8 + k) * I + p] = a0;
                    }
                }
                if (t1 < n_act) {
                    const int tk1 = q1_nth_set_bit(active_bits, t1);
                    uint32_t km1 = (tk1 < 8)
                        ? (static_cast<uint32_t>(mask_lo >> (8 * tk1)) & 0xFFu)
                        : (static_cast<uint32_t>(mask_hi >> (8 * (tk1 - 8))) & 0xFFu);
                    const __nv_bfloat16 a1 = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
                    while (km1 != 0u) {
                        const int k = __ffs(static_cast<int>(km1)) - 1; km1 &= km1 - 1u;
                        Mid_bf16[(static_cast<size_t>(tk1) * 8 + k) * I + p] = a1;
                    }
                }
            }
        }
    }
}

// Target B2 (Mode 1, T=9..16): 1-Kernel 128-CTA x 512T DOWN_PAR=4 FragNvfp4-Pipelined Zero-Barrier MoE Down!
//   - Pipelines Wd_q4 + Wd_s1 + primary-half Mid_bf16 in FragNvfp4 (ZERO Mid_bf16 stall on 100% of single-half experts!)
//   - Dual-half experts reuse cur.r0,cur.r1 in registers via mma_chunk_nvfp4_stream_x<1> (1.0x HBM, 0B spills!)
//   - 4 experts x 4 K-warps (2.5x lower warp tail than DOWN_PAR=8), L1-cached Wd_s1, 0 loop barriers!
template <bool PRELOAD_FRAG_X>
__global__ __launch_bounds__(512, 1)
void moe_v2_down_1k_128cta_par4_t16_kernel(
    const __nv_bfloat16* __restrict__ Mid_bf16,
    const uint64_t*      __restrict__ Wd_q4,
    const uint8_t*       __restrict__ Wd_s1,
    const float*         __restrict__ Wd_s2,
    const int32_t*       __restrict__ d_u_active,
    const int32_t*       __restrict__ unique_exp,
    const uint32_t*      __restrict__ slot_mask_lo,
    const uint32_t*      __restrict__ slot_mask_hi,
    const uint32_t*      __restrict__ slot_mask_w2,
    const uint32_t*      __restrict__ slot_mask_w3,
    const float*         __restrict__ tok_weights,
    const float*         __restrict__ sh_gate,
    const __nv_bfloat16* __restrict__ SharedOut,
    const float*         __restrict__ hc_inj,
    __nv_bfloat16*       __restrict__ X_hc4,
    __nv_bfloat16*       __restrict__ Y_out,
    int T, int K_topk, int H
) {
    using namespace moe_bf16tc_detail;

    constexpr int TILE = 16;

    const int tile = static_cast<int>(blockIdx.x);
    if (tile * TILE >= H) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    // XOR-swizzled [grp][k][256]: 0-way bank conflicts on BOTH STS & LDS, 32 KiB (total 36.1 KiB <= 48 KiB!)
    __shared__ float    ybuf[4][8][16 * TILE];      // 32,768 B (saves 4 KiB SMEM -> more L1!)
    __shared__ int32_t  sh_uexp[128];
    __shared__ uint64_t sh_um_lo[128];
    __shared__ uint64_t sh_um_hi[128];
    __shared__ float    sh_tw[128];
    __shared__ float    sh_ws[16][4];
    __shared__ float    sh_gsh[16];
    __shared__ int32_t  sh_U;

    if (tid == 0) sh_U = __ldg(d_u_active);
    if (tid < 128) {
        sh_uexp[tid]  = __ldg(unique_exp + tid);
        sh_um_lo[tid] = static_cast<uint64_t>(__ldg(slot_mask_lo + tid)) |
                        (static_cast<uint64_t>(__ldg(slot_mask_hi + tid)) << 32);
        sh_um_hi[tid] = static_cast<uint64_t>(__ldg(slot_mask_w2 + tid)) |
                        (static_cast<uint64_t>(__ldg(slot_mask_w3 + tid)) << 32);
        sh_tw[tid] = __ldg(tok_weights + tid);
    }
    if (hc_inj != nullptr && tid < T * 4) {
        sh_ws[tid >> 2][tid & 3] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
    }
    if (tid < T) {
        sh_gsh[tid] = (sh_gate != nullptr) ? __ldg(sh_gate + tid) : 1.0f;
    }

    __nv_bfloat16 pre_ys = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x0 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x1 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x2 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 pre_x3 = __float2bfloat16_rn(0.0f);
    if (tid < TILE * T) {
        const int r = tid & 15, n = tid >> 4, ch = tile * TILE + r;
        if (SharedOut != nullptr) pre_ys = __ldg(SharedOut + static_cast<size_t>(n) * H + ch);
        if (X_hc4 != nullptr) {
            const __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            pre_x0 = xbase[0 * H]; pre_x1 = xbase[1 * H]; pre_x2 = xbase[2 * H]; pre_x3 = xbase[3 * H];
        }
    }
    __syncthreads();

    const int U   = sh_U;
    const int p   = warp >> 2; // 0..3 (4 experts in flight!)
    const int grp = warp & 3;  // 0..3 (4 K-warps!)
    const int c   = 4 * grp + tl;
    const uint64_t wpol = optc_l2_evict_first_policy();
    const uint8_t* wd_q_base = reinterpret_cast<const uint8_t*>(Wd_q4);

    const int n0 = 2 * tl, n1 = 2 * tl + 1;
    const int idx_n0_g0 = moe_bf16tc_ybuf_swiz_idx(n0, g);

    if constexpr (PRELOAD_FRAG_X) {
        auto load_frag = [&](int u_idx, FragNvfp4& f) {
            const int e = sh_uexp[u_idx];
            const size_t row0 = static_cast<size_t>(e) * H + tile * TILE + g;
            const size_t row1 = row0 + 8;
            f.r0.q = ldg_stream_na_256b_u4(wd_q_base + row0 * 256 + static_cast<size_t>(c) * 16, wpol);
            f.r0.s = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + row0 * 32 + static_cast<size_t>(c) * 2));
            f.r1.q = ldg_stream_na_256b_u4(wd_q_base + row1 * 256 + static_cast<size_t>(c) * 16, wpol);
            f.r1.s = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + row1 * 32 + static_cast<size_t>(c) * 2));
            const uint64_t um_lo = sh_um_lo[u_idx];
            if (um_lo != 0ULL) {
                const uint32_t km = static_cast<uint32_t>(um_lo >> (8 * g)) & 0xFFu;
                const __nv_bfloat16* xrow = (km != 0u)
                    ? (Mid_bf16 + (static_cast<size_t>(g) * 8 + (__ffs(static_cast<int>(km)) - 1)) * 512)
                    : nullptr;
                load_x_chunk(f, xrow, c);
            } else {
                const uint64_t um_hi = sh_um_hi[u_idx];
                const uint32_t km = ((g + 8) < T) ? (static_cast<uint32_t>(um_hi >> (8 * g)) & 0xFFu) : 0u;
                const __nv_bfloat16* xrow = (km != 0u)
                    ? (Mid_bf16 + (static_cast<size_t>(g + 8) * 8 + (__ffs(static_cast<int>(km)) - 1)) * 512)
                    : nullptr;
                load_x_chunk(f, xrow, c);
            }
        };

        if (p < U) {
            FragNvfp4 nxt;
            load_frag(p, nxt);
            #pragma unroll 1
            for (int u = p; u < U; u += 4) {
                const FragNvfp4 cur = nxt;
                if (u + 4 < U) load_frag(u + 4, nxt);

                const float wf = __ldg(Wd_s2 + sh_uexp[u]);
                const uint64_t um_lo = sh_um_lo[u];
                const uint64_t um_hi = sh_um_hi[u];

                if (um_lo != 0ULL) {
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_frag_nvfp4_bf16(cur, d);
                    uint32_t km0 = static_cast<uint32_t>(um_lo >> (8 * n0)) & 0xFFu;
                    if (km0 != 0u) {
                        const float v0 = d[0] * wf, v2 = d[2] * wf;
                        do {
                            const int k = __ffs(static_cast<int>(km0)) - 1; km0 &= km0 - 1u;
                            ybuf[grp][k][idx_n0_g0]     = v0;
                            ybuf[grp][k][idx_n0_g0 ^ 8] = v2;
                        } while (km0 != 0u);
                    }
                    uint32_t km1 = static_cast<uint32_t>(um_lo >> (8 * n1)) & 0xFFu;
                    if (km1 != 0u) {
                        const float v1 = d[1] * wf, v3 = d[3] * wf;
                        do {
                            const int k = __ffs(static_cast<int>(km1)) - 1; km1 &= km1 - 1u;
                            ybuf[grp][k][idx_n0_g0 ^ 16] = v1;
                            ybuf[grp][k][idx_n0_g0 ^ 24] = v3;
                        } while (km1 != 0u);
                    }
                    if (um_hi != 0ULL) {
                        const uint32_t km_g = ((g + 8) < T) ? (static_cast<uint32_t>(um_hi >> (8 * g)) & 0xFFu) : 0u;
                        const __nv_bfloat16* xrow = (km_g != 0u)
                            ? (Mid_bf16 + (static_cast<size_t>(g + 8) * 8 + (__ffs(static_cast<int>(km_g)) - 1)) * 512)
                            : nullptr;
                        float d_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma_chunk_nvfp4_stream_x<1>(cur.r0, cur.r1, xrow, nullptr, c, true, false, d_hi, d_hi);
                        uint32_t km0h = ((8 + n0) < T) ? (static_cast<uint32_t>(um_hi >> (8 * n0)) & 0xFFu) : 0u;
                        if (km0h != 0u) {
                            const float v0 = d_hi[0] * wf, v2 = d_hi[2] * wf;
                            do {
                                const int k = __ffs(static_cast<int>(km0h)) - 1; km0h &= km0h - 1u;
                                ybuf[grp][k][idx_n0_g0 | 128]       = v0;
                                ybuf[grp][k][(idx_n0_g0 ^ 8) | 128] = v2;
                            } while (km0h != 0u);
                        }
                        uint32_t km1h = ((8 + n1) < T) ? (static_cast<uint32_t>(um_hi >> (8 * n1)) & 0xFFu) : 0u;
                        if (km1h != 0u) {
                            const float v1 = d_hi[1] * wf, v3 = d_hi[3] * wf;
                            do {
                                const int k = __ffs(static_cast<int>(km1h)) - 1; km1h &= km1h - 1u;
                                ybuf[grp][k][(idx_n0_g0 ^ 16) | 128] = v1;
                                ybuf[grp][k][(idx_n0_g0 ^ 24) | 128] = v3;
                            } while (km1h != 0u);
                        }
                    }
                } else if (um_hi != 0ULL) {
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_frag_nvfp4_bf16(cur, d);
                    uint32_t km0 = ((8 + n0) < T) ? (static_cast<uint32_t>(um_hi >> (8 * n0)) & 0xFFu) : 0u;
                    if (km0 != 0u) {
                        const float v0 = d[0] * wf, v2 = d[2] * wf;
                        do {
                            const int k = __ffs(static_cast<int>(km0)) - 1; km0 &= km0 - 1u;
                            ybuf[grp][k][idx_n0_g0 | 128]       = v0;
                            ybuf[grp][k][(idx_n0_g0 ^ 8) | 128] = v2;
                        } while (km0 != 0u);
                    }
                    uint32_t km1 = ((8 + n1) < T) ? (static_cast<uint32_t>(um_hi >> (8 * n1)) & 0xFFu) : 0u;
                    if (km1 != 0u) {
                        const float v1 = d[1] * wf, v3 = d[3] * wf;
                        do {
                            const int k = __ffs(static_cast<int>(km1)) - 1; km1 &= km1 - 1u;
                            ybuf[grp][k][(idx_n0_g0 ^ 16) | 128] = v1;
                            ybuf[grp][k][(idx_n0_g0 ^ 24) | 128] = v3;
                        } while (km1 != 0u);
                    }
                }
            }
        }
    } else {
        struct PipeW4 { ChunkNvfp4 r0, r1; };
        auto load_w4 = [&](int u_idx, PipeW4& pw) {
            const int e = sh_uexp[u_idx];
            const size_t row0 = static_cast<size_t>(e) * H + tile * TILE + g;
            const size_t row1 = row0 + 8;
            pw.r0.q = ldg_stream_na_256b_u4(wd_q_base + row0 * 256 + static_cast<size_t>(c) * 16, wpol);
            pw.r0.s = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + row0 * 32 + static_cast<size_t>(c) * 2));
            pw.r1.q = ldg_stream_na_256b_u4(wd_q_base + row1 * 256 + static_cast<size_t>(c) * 16, wpol);
            pw.r1.s = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + row1 * 32 + static_cast<size_t>(c) * 2));
        };

        if (p < U) {
            PipeW4 nxt;
            load_w4(p, nxt);
            #pragma unroll 1
            for (int u = p; u < U; u += 4) {
                const PipeW4 cur = nxt;
                if (u + 4 < U) load_w4(u + 4, nxt);

                const float wf = __ldg(Wd_s2 + sh_uexp[u]);
                const uint64_t um_lo = sh_um_lo[u];
                const uint64_t um_hi = sh_um_hi[u];

                if (um_lo != 0ULL) {
                    const uint32_t km_g = static_cast<uint32_t>(um_lo >> (8 * g)) & 0xFFu;
                    const __nv_bfloat16* xrow = (km_g != 0u)
                        ? (Mid_bf16 + (static_cast<size_t>(g) * 8 + (__ffs(static_cast<int>(km_g)) - 1)) * 512)
                        : nullptr;
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_chunk_nvfp4_stream_x<1>(cur.r0, cur.r1, xrow, nullptr, c, true, false, d, d);
                    uint32_t km0 = static_cast<uint32_t>(um_lo >> (8 * n0)) & 0xFFu;
                    if (km0 != 0u) {
                        const float v0 = d[0] * wf, v2 = d[2] * wf;
                        do {
                            const int k = __ffs(static_cast<int>(km0)) - 1; km0 &= km0 - 1u;
                            ybuf[grp][k][idx_n0_g0]     = v0;
                            ybuf[grp][k][idx_n0_g0 ^ 8] = v2;
                        } while (km0 != 0u);
                    }
                    uint32_t km1 = static_cast<uint32_t>(um_lo >> (8 * n1)) & 0xFFu;
                    if (km1 != 0u) {
                        const float v1 = d[1] * wf, v3 = d[3] * wf;
                        do {
                            const int k = __ffs(static_cast<int>(km1)) - 1; km1 &= km1 - 1u;
                            ybuf[grp][k][idx_n0_g0 ^ 16] = v1;
                            ybuf[grp][k][idx_n0_g0 ^ 24] = v3;
                        } while (km1 != 0u);
                    }
                }
                if (um_hi != 0ULL) {
                    const uint32_t km_g = ((g + 8) < T) ? (static_cast<uint32_t>(um_hi >> (8 * g)) & 0xFFu) : 0u;
                    const __nv_bfloat16* xrow = (km_g != 0u)
                        ? (Mid_bf16 + (static_cast<size_t>(g + 8) * 8 + (__ffs(static_cast<int>(km_g)) - 1)) * 512)
                        : nullptr;
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_chunk_nvfp4_stream_x<1>(cur.r0, cur.r1, xrow, nullptr, c, true, false, d, d);
                    uint32_t km0 = ((8 + n0) < T) ? (static_cast<uint32_t>(um_hi >> (8 * n0)) & 0xFFu) : 0u;
                    if (km0 != 0u) {
                        const float v0 = d[0] * wf, v2 = d[2] * wf;
                        do {
                            const int k = __ffs(static_cast<int>(km0)) - 1; km0 &= km0 - 1u;
                            ybuf[grp][k][idx_n0_g0 | 128]       = v0;
                            ybuf[grp][k][(idx_n0_g0 ^ 8) | 128] = v2;
                        } while (km0 != 0u);
                    }
                    uint32_t km1 = ((8 + n1) < T) ? (static_cast<uint32_t>(um_hi >> (8 * n1)) & 0xFFu) : 0u;
                    if (km1 != 0u) {
                        const float v1 = d[1] * wf, v3 = d[3] * wf;
                        do {
                            const int k = __ffs(static_cast<int>(km1)) - 1; km1 &= km1 - 1u;
                            ybuf[grp][k][(idx_n0_g0 ^ 16) | 128] = v1;
                            ybuf[grp][k][(idx_n0_g0 ^ 24) | 128] = v3;
                        } while (km1 != 0u);
                    }
                }
            }
        }
    }

    __syncthreads();

    if (tid < TILE * T) {
        const int r   = tid & 15;
        const int n   = tid >> 4;
        const int ch  = tile * TILE + r;
        const int idx = moe_bf16tc_ybuf_swiz_idx(n, r);
        float total = 0.0f;
        if (K_topk == 8) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float tw = sh_tw[n * 8 + k];
                if (tw != 0.0f) {
                    const float e_val = (ybuf[0][k][idx] + ybuf[1][k][idx])
                                      + (ybuf[2][k][idx] + ybuf[3][k][idx]);
                    total = fmaf(tw, e_val, total);
                }
            }
        } else {
            for (int k = 0; k < K_topk; ++k) {
                const float tw = sh_tw[n * 8 + k];
                if (tw != 0.0f) {
                    const float e_val = (ybuf[0][k][idx] + ybuf[1][k][idx])
                                      + (ybuf[2][k][idx] + ybuf[3][k][idx]);
                    total = fmaf(tw, e_val, total);
                }
            }
        }
        const float m = __bfloat162float(__float2bfloat16_rn(total));
        const float comb = (SharedOut != nullptr)
            ? __bfloat162float(__float2bfloat16_rn(fmaf(sh_gsh[n], __bfloat162float(pre_ys), m)))
            : m;
        if (X_hc4 != nullptr && hc_inj != nullptr) {
            __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            xbase[0 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][0], comb, __bfloat162float(pre_x0)));
            xbase[1 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][1], comb, __bfloat162float(pre_x1)));
            xbase[2 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][2], comb, __bfloat162float(pre_x2)));
            xbase[3 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][3], comb, __bfloat162float(pre_x3)));
        } else if (Y_out != nullptr) {
            Y_out[static_cast<size_t>(n) * H + ch] = __float2bfloat16_rn(comb);
        }
    }
}

// ============================================================================
// Public Launchers (100% CUDA-Graph Capture Safe)
// ============================================================================

inline bool moe_bf16tc_env_flag(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    return (v[0] != '0');
}

inline bool moe_bf16tc_fast_router_enabled() noexcept {
    static const bool enabled = moe_bf16tc_env_flag("OPTC_MOE_BF16TC_FAST_ROUTER", true);
    return enabled;
}

inline bool moe_bf16tc_fast_ballot_enabled() noexcept {
    static const bool enabled = moe_bf16tc_env_flag("OPTC_MOE_BF16TC_FAST_BALLOT", true);
    return enabled;
}

inline bool moe_bf16tc_gu_v2_enabled() noexcept {
    static const bool enabled = moe_bf16tc_env_flag("OPTC_MOE_BF16TC_GU_V2", false);
    return enabled;
}

inline bool moe_bf16tc_gu_lowreg_enabled() noexcept {
    static const bool enabled = moe_bf16tc_env_flag("OPTC_MOE_BF16TC_GU_LOWREG", false);
    return enabled;
}

inline bool moe_bf16tc_down_v2_enabled() noexcept {
    static const bool enabled = moe_bf16tc_env_flag("OPTC_MOE_BF16TC_DOWN_V2", false);
    return enabled;
}

inline bool moe_bf16tc_down_t16_splitu_enabled() noexcept {
    static const bool enabled = moe_bf16tc_env_flag("OPTC_MOE_BF16TC_DOWN_T16_SPLIT_U", false);
    return enabled;
}

// Wave Q1 Blackwell sm_120a MoE Decode toggle (`OPTC_MOE_DEC_Q1`, default ON; 100% CUDA-Graph safe)
inline bool& moe_dec_q1_state() noexcept {
    static bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_MOE_DEC_Q1");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline bool optc_use_moe_dec_q1() noexcept {
    return moe_dec_q1_state();
}

inline void optc_set_moe_dec_q1_enabled(bool en) noexcept {
    moe_dec_q1_state() = en;
}

inline int moe_bf16tc_router_sk_override() noexcept {
    static const int ov = []() noexcept -> int {
        const char* v = std::getenv("OPTC_MOE_BF16TC_ROUTER_SK");
        if (!v || !*v) return 0;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        return (end != v && parsed > 0) ? static_cast<int>(parsed) : 0;
    }();
    return ov;
}

inline int moe_bf16tc_resolve_router_sk(int H) noexcept {
    const int n_k32 = H >> 5;
    const int ov = moe_bf16tc_router_sk_override();
    if (ov >= 1 && ov <= kMoeBf16TcMaxRouterSK && n_k32 > 0 && (n_k32 % ov) == 0) {
        return ov;
    }
    return (H >= 256 && (H % 256) == 0 && (H / 256) <= kMoeBf16TcMaxRouterSK) ? (H / 256) : 1;
}

// Wave I2 Decode Router toggle (default OFF — E2 was 0.94x Graph, E1 was 0.80x @ T=16 & regressed live L2; opt-in via OPTC_MOE_ROUTER_DEC_I2=1)
inline bool& moe_bf16tc_router_dec_i2_state() noexcept {
    static bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_MOE_ROUTER_DEC_I2");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline bool moe_bf16tc_router_dec_i2_enabled() noexcept {
    return moe_bf16tc_router_dec_i2_state();
}

inline void optc_set_moe_router_dec_i2_enabled(bool en) noexcept {
    moe_bf16tc_router_dec_i2_state() = en;
}

inline bool& moe_bf16tc_router_dec_i2_e1_state() noexcept {
    static bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_MOE_ROUTER_DEC_I2_E1");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline bool moe_bf16tc_router_dec_i2_e1_enabled() noexcept {
    return moe_bf16tc_router_dec_i2_e1_state();
}

inline void optc_set_moe_router_dec_i2_e1_enabled(bool en) noexcept {
    moe_bf16tc_router_dec_i2_e1_state() = en;
}

// Wave M2 Fused Single-Launch MoE Router toggle:
//   0 = ref 2-kernel (router_gemm_coalesced + router_ballot_1cta_v2)
//   1 = fused single-launch SK=8 (128 CTAs, default)
//   2 = fused single-launch SK=4 (64 CTAs)
inline int& moe_bf16tc_router_fused_m2_state() noexcept {
    static int mode = []() noexcept -> int {
        const char* v = std::getenv("OPTC_MOE_ROUTER_FUSED_M2");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        if (v[0] == '2' && v[1] == '\0') return 2;
        return 1;
    }();
    return mode;
}

inline int moe_bf16tc_router_fused_m2_mode() noexcept {
    return moe_bf16tc_router_fused_m2_state();
}

inline void optc_set_moe_router_fused_m2_mode(int mode) noexcept {
    moe_bf16tc_router_fused_m2_state() = mode;
}

// Wave S1 (Target 2): Single-Launch Fused Router toggle for T = 9..16:
//   0 = off (2-launch router_gemm_coalesced_t16 + router_ballot_1cta_v2_t16)
//   1 = fused single-launch SK=8 (128 CTAs, default)
//   2 = fused single-launch SK=4 (64 CTAs)
inline int& moe_bf16tc_router_fused_s1_t16_state() noexcept {
    static int mode = []() noexcept -> int {
        const char* v = std::getenv("OPTC_MOE_ROUTER_FUSED_S1_T16");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        if (v[0] == '2' && v[1] == '\0') return 2;
        return 1;
    }();
    return mode;
}

inline int moe_bf16tc_router_fused_s1_t16_mode() noexcept {
    return moe_bf16tc_router_fused_s1_t16_state();
}

inline void optc_set_moe_router_fused_s1_t16_mode(int mode) noexcept {
    moe_bf16tc_router_fused_s1_t16_state() = mode;
}

// Wave S1 (Target 1): MoE Down T<=8 zero-barrier + L1-cached Wd_s1 toggle:
//   0 = off (legacy Wave Q1: nobar T<=6, combine_hc T=7..8)
//   1 = moe_s1_down_128_nobar_l1s1_kernel<4/8> for T<=8 (default; -50..-75 us/40L Cold-L2!)
//   2 = moe_q1_down_128_nobar_kernel<8> for T<=8 (A/B comparison without L1 Wd_s1 fix)
inline int& moe_down_s1_t8_state() noexcept {
    static int mode = []() noexcept -> int {
        const char* v = std::getenv("OPTC_MOE_DOWN_S1_T8");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        if (v[0] == '2' && v[1] == '\0') return 2;
        return 1;
    }();
    return mode;
}

inline int moe_down_s1_t8_mode() noexcept {
    return moe_down_s1_t8_state();
}

inline void optc_set_moe_down_s1_t8_mode(int mode) noexcept {
    moe_down_s1_t8_state() = mode;
}

// Wave V2 Target A: T=1..16 Register-Direct SK=4 Fused TC Router (`OPTC_ROUTER_T16_V2`, default 1)
//   0 = off (Wave M2 / S1 baseline)
//   1 = 64-CTA (16x4) Register-Direct LDG.256/uint4 m16n8k16 TC + atom.acq_rel.gpu turnstile + 1-pass Phase 2
inline int& optc_router_t16_v2_state() noexcept {
    static int mode = []() noexcept -> int {
        const char* v = std::getenv("OPTC_ROUTER_T16_V2");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        return 1;
    }();
    return mode;
}

inline int optc_router_t16_v2_mode() noexcept {
    return optc_router_t16_v2_state();
}

inline void optc_set_router_t16_v2_mode(int mode) noexcept {
    optc_router_t16_v2_state() = mode;
}

// Wave V2 Target B: T=9..16 0-Spill 0-Prologue-Barrier LDG.256 GU & 1-Kernel FragNvfp4-Pipelined Down (`OPTC_MOE_T16_V2`, default 1)
//   0 = off (Wave Q1 / S1 baseline)
//   1 = 0-prologue-barrier 1-pass n_act>8 LDG.256 GU + 1-kernel 128-CTA DOWN_PAR=4 FragNvfp4-pipelined Down
inline int& optc_moe_t16_v2_state() noexcept {
    static int mode = []() noexcept -> int {
        const char* v = std::getenv("OPTC_MOE_T16_V2");
        if (!v || !*v) return 1;
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            return 0;
        }
        return 1;
    }();
    return mode;
}

inline int optc_moe_t16_v2_mode() noexcept {
    return optc_moe_t16_v2_state();
}

inline void optc_set_moe_t16_v2_mode(int mode) noexcept {
    optc_moe_t16_v2_state() = mode;
}

// ============================================================================
// PR #64 Lever Q-3 (`OPTC_QWEN4_MOE_ROUTER_OPT=1`, `OPTC_QWEN4_MOE_DOWN_OPT=1`):
//   1) `moe_qwen4_router_tc_sk8_ldg256_t8_kernel`: 128-CTA (16 x 8) x 128T (2x SM fill vs 64 CTAs)
//      with `L2::evict_first` `LDG.256`, exact `SK=8` FP32 sum, self-resetting turnstile (TVD=0).
//   2) `moe_qwen4_down_256_nobar_l1s1_kernel<MAX_T>`: 256-CTA (`dim3(H/16, 2)`) x 256T Split-U=2
//      filling all 170 SMs (vs 128 CTAs), L1-cached `Wd_s1` + `L2::evict_first` `Wd_q4`,
//      L2-hot `ws.down_partials` + self-resetting `ws.down_tile_done` turnstile, summing
//      `k = 0..K_topk-1` in exact canonical order (0-ULP bit-exact TVD=0 vs `s1_down_128`).
// ============================================================================
inline bool optc_qwen4_bf16tc_router_opt() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_QWEN4_MOE_ROUTER_OPT");
        if (!v || !*v) return false; // Default OFF per RTX 5090 ablation
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

inline bool optc_qwen4_bf16tc_down_opt() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_QWEN4_MOE_DOWN_OPT");
        if (!v || !*v) return false; // Default OFF per RTX 5090 ablation (-1.32% DMTP)
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

__global__ __launch_bounds__(128, 6)
void moe_qwen4_router_tc_sk8_ldg256_t8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_gate,
    const __nv_bfloat16* __restrict__ W_sh_gate,
    float*               __restrict__ logits_partials,
    float*               __restrict__ sh_gate_partials,
    float*               __restrict__ sh_gate_out,
    uint32_t*            __restrict__ router_done_ctr,
    int32_t*             __restrict__ d_u_active,
    int32_t*             __restrict__ unique_exp,
    uint32_t*            __restrict__ slot_mask_lo,
    uint32_t*            __restrict__ slot_mask_hi,
    float*               __restrict__ tok_weights,
    int32_t*             __restrict__ raw_exp_out,
    float*               __restrict__ raw_w_out,
    int T, int H, int E, int K
) {
    using namespace moe_bf16tc_detail;
    const int e_tile = static_cast<int>(blockIdx.x); // 0..15
    const int sk     = static_cast<int>(blockIdx.y); // 0..7
    const int e_base = e_tile * 16;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 warps)
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    const int k_col = sk * 256 + warp * 64 + tl * 16;
    const uint64_t wpol = optc_l2_evict_first_policy();

    const Chunk256 w0c = q1_ldg_stream_256b(W_gate + static_cast<size_t>(e_base + g) * 2048 + k_col, wpol);
    const Chunk256 w1c = q1_ldg_stream_256b(W_gate + static_cast<size_t>(e_base + g + 8) * 2048 + k_col, wpol);
    Chunk256 x0c;
    if (g < T) { x0c = v2_ldg_hot_256b(X + static_cast<size_t>(g) * 2048 + k_col); }
    else { x0c.lo = make_uint4(0u, 0u, 0u, 0u); x0c.hi = make_uint4(0u, 0u, 0u, 0u); }

    const uint32_t w0[8] = {w0c.lo.x, w0c.lo.y, w0c.lo.z, w0c.lo.w, w0c.hi.x, w0c.hi.y, w0c.hi.z, w0c.hi.w};
    const uint32_t w1[8] = {w1c.lo.x, w1c.lo.y, w1c.lo.z, w1c.lo.w, w1c.hi.x, w1c.hi.y, w1c.hi.z, w1c.hi.w};
    const uint32_t x0[8] = {x0c.lo.x, x0c.lo.y, x0c.lo.z, x0c.lo.w, x0c.hi.x, x0c.hi.y, x0c.hi.z, x0c.hi.w};

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        mma_bf16(d0, w0[2 * j], w1[2 * j], w0[2 * j + 1], w1[2 * j + 1], x0[2 * j], x0[2 * j + 1]);
    }

    union alignas(16) ShSk8T8 {
        struct {
            float sm[4][16][9]; // 2,304 B
            float sh_g[4][8];   // 128 B
        } p1;
        struct {
            uint32_t em[2][kMoeBf16TcMaxRouterE]; // 2,048 B
            int32_t  slot_exp[64];                // 256 B
        } bal;
    };
    __shared__ alignas(16) ShSk8T8 sh;
    __shared__ int sh_is_last;

    if (e_tile == 0 && W_sh_gate != nullptr) {
        const Chunk256 wsc = v2_ldg_hot_256b(W_sh_gate + k_col);
        const uint32_t ws[8] = {wsc.lo.x, wsc.lo.y, wsc.lo.z, wsc.lo.w, wsc.hi.x, wsc.hi.y, wsc.hi.z, wsc.hi.w};
        float s0 = 0.0f;
        if (g < T) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                s0 = fmaf(__uint_as_float(x0[u] << 16),         __uint_as_float(ws[u] << 16),         s0);
                s0 = fmaf(__uint_as_float(x0[u] & 0xFFFF0000u), __uint_as_float(ws[u] & 0xFFFF0000u), s0);
            }
        }
        s0 += __shfl_down_sync(0xffffffffu, s0, 2, 4);
        s0 += __shfl_down_sync(0xffffffffu, s0, 1, 4);
        if (tl == 0) sh.p1.sh_g[warp][g] = s0;
    }

    sh.p1.sm[warp][g][tl * 2 + 0]     = d0[0];
    sh.p1.sm[warp][g][tl * 2 + 1]     = d0[1];
    sh.p1.sm[warp][g + 8][tl * 2 + 0] = d0[2];
    sh.p1.sm[warp][g + 8][tl * 2 + 1] = d0[3];
    __syncthreads();

    if (tid < T * 16) {
        const int tok = tid >> 4, er = tid & 15;
        const float sum = (sh.p1.sm[0][er][tok] + sh.p1.sm[1][er][tok])
                        + (sh.p1.sm[2][er][tok] + sh.p1.sm[3][er][tok]);
        float* dst = logits_partials + (static_cast<size_t>(tok) * 256 + (e_base + er)) * 8 + sk;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(dst), "f"(sum) : "memory");
#else
        *dst = sum;
#endif
    }
    if (e_tile == 0 && W_sh_gate != nullptr && tid < T) {
        const float s = (sh.p1.sh_g[0][tid] + sh.p1.sh_g[1][tid])
                      + (sh.p1.sh_g[2][tid] + sh.p1.sh_g[3][tid]);
        float* sgdst = sh_gate_partials + tid * 8 + sk;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(sgdst), "f"(s) : "memory");
#else
        *sgdst = s;
#endif
    }
    __syncthreads();

    if (tid == 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        uint32_t prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                     : "=r"(prev) : "l"(router_done_ctr) : "memory");
        const int last = (prev + 1u == 128u) ? 1 : 0;
        if (last) asm volatile("st.global.cg.u32 [%0], 0;\n" :: "l"(router_done_ctr) : "memory");
#else
        __threadfence();
        const uint32_t prev = atomicAdd(router_done_ctr, 1u);
        const int last = (prev + 1u == 128u) ? 1 : 0;
        if (last) atomicExch(router_done_ctr, 0u);
#endif
        sh_is_last = last;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Reset ballot table (128 threads -> 2 entries/thread)
    sh.bal.em[0][tid]       = 0u;
    sh.bal.em[0][tid + 128] = 0u;
    sh.bal.em[1][tid]       = 0u;
    sh.bal.em[1][tid + 128] = 0u;
    if (tid < 64) sh.bal.slot_exp[tid] = -1;
    __syncthreads();

    const bool has_w_sh_gate = (W_sh_gate != nullptr);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int t = warp + pass * 4;
        if (t < T) {
            float4 sg0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 sg1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (has_w_sh_gate && lane == 0) {
                sg0 = ld_cg_f4(sh_gate_partials + t * 8 + 0);
                sg1 = ld_cg_f4(sh_gate_partials + t * 8 + 4);
            }
            const float* pbase = logits_partials + static_cast<size_t>(t) * 256 * 8;
            float vals[8];
            float mx = -1e30f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float* ep = pbase + (r * 32 + lane) * 8;
                const float4 v0 = ld_cg_f4(ep + 0);
                const float4 v1 = ld_cg_f4(ep + 4);
                const float lv  = ((v0.x + v0.y) + (v0.z + v0.w))
                                + ((v1.x + v1.y) + (v1.z + v1.w));
                vals[r] = isfinite(lv) ? lv : -1e30f;
                mx = fmaxf(mx, vals[r]);
                if (r == 0 && lane == 0) {
                    const float sg_sum = ((sg0.x + sg0.y) + (sg0.z + sg0.w))
                                       + ((sg1.x + sg1.y) + (sg1.z + sg1.w));
                    sh_gate_out[t] = has_w_sh_gate ? (1.0f / (1.0f + __expf(-sg_sum))) : 1.0f;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            float sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) { const float p = __expf(vals[r] - mx); vals[r] = p; sum += p; }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float inv_s = 1.0f / fmaxf(sum, 1e-12f);

            uint32_t keys[8];
            uint32_t lb_key = 0u, lbe = 1000000u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t key = __float_as_uint(vals[r] * inv_s) + 1u;
                keys[r] = key;
                if (key > lb_key) { lb_key = key; lbe = static_cast<uint32_t>(lane + r * 32); }
            }
            int my_e = 0; float my_w = 0.0f, w_sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const uint32_t best_key = warp_redux_max_u32(lb_key);
                const uint32_t cand_e   = (lb_key == best_key) ? lbe : 1000000u;
                int be = static_cast<int>(warp_redux_min_u32(cand_e));
                const float bv = (best_key != 0u) ? __uint_as_float(best_key - 1u) : 0.0f;
                if (be < 0 || be >= E) be = 0;
                if (lane == k) { my_e = be; my_w = bv; }
                w_sum += bv;
                if (k + 1 < K && lane == (be & 31)) {
                    const int win_r = be >> 5;
                    lb_key = 0u; lbe = 1000000u;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r == win_r) keys[r] = 0u;
                        if (keys[r] > lb_key) { lb_key = keys[r]; lbe = static_cast<uint32_t>(lane + r * 32); }
                    }
                }
            }
            if (lane < 8) {
                const int slot = t * 8 + lane;
                if (lane < K) {
                    if (my_e < 0 || my_e >= E) my_e = 0;
                    const float cw = my_w / fmaxf(w_sum, 1e-9f);
                    sh.bal.slot_exp[slot] = my_e;
                    atomicOr(&sh.bal.em[t >> 2][my_e], 1u << ((t & 3) * 8 + lane));
                    tok_weights[slot] = cw;
                    if (raw_exp_out != nullptr) raw_exp_out[t * K + lane] = my_e;
                    if (raw_w_out   != nullptr) raw_w_out[t * K + lane]   = cw;
                } else {
                    tok_weights[slot] = 0.0f;
                }
            }
        } else {
            if (lane == 0) sh_gate_out[t] = 1.0f;
            if (lane < 8)  tok_weights[t * 8 + lane] = 0.0f;
        }
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t below = (1u << lane) - 1u;
        const int e0 = sh.bal.slot_exp[lane], e1 = sh.bal.slot_exp[lane + 32];
        uint32_t m0_lo = 0u, m0_hi = 0u, m1_lo = 0u, m1_hi = 0u;
        bool f0 = false, f1 = false;
        if (e0 >= 0) { m0_lo = sh.bal.em[0][e0]; m0_hi = sh.bal.em[1][e0]; f0 = ((m0_lo & below) == 0u); }
        if (e1 >= 0) { m1_lo = sh.bal.em[0][e1]; m1_hi = sh.bal.em[1][e1]; f1 = (m1_lo == 0u) && ((m1_hi & below) == 0u); }
        const uint32_t b0 = __ballot_sync(0xffffffffu, f0), b1 = __ballot_sync(0xffffffffu, f1);
        const int o1 = __popc(b0), u_tot = o1 + __popc(b1);
        if (f0) { const int u = __popc(b0 & below); unique_exp[u] = e0; slot_mask_lo[u] = m0_lo; slot_mask_hi[u] = m0_hi; }
        if (f1) { const int u = o1 + __popc(b1 & below); unique_exp[u] = e1; slot_mask_lo[u] = m1_lo; slot_mask_hi[u] = m1_hi; }
        if (lane == 0) *d_u_active = u_tot;
    }
}

template <int MAX_T>
__global__ __launch_bounds__(256, 2)
void moe_qwen4_down_256_nobar_l1s1_kernel(
    const __nv_bfloat16* __restrict__ Mid_bf16,
    const uint64_t*      __restrict__ Wd_q4,
    const uint8_t*       __restrict__ Wd_s1,
    const float*         __restrict__ Wd_s2,
    const int32_t*       __restrict__ d_u_active,
    const int32_t*       __restrict__ unique_exp,
    const uint32_t*      __restrict__ slot_mask_lo,
    const uint32_t*      __restrict__ slot_mask_hi,
    const float*         __restrict__ tok_weights,
    const float*         __restrict__ sh_gate,
    const __nv_bfloat16* __restrict__ SharedOut,
    const float*         __restrict__ hc_inj,
    __nv_bfloat16*       __restrict__ X_hc4,
    __nv_bfloat16*       __restrict__ Y_out,
    float*               __restrict__ down_partials,  // [n_tiles * MAX_T * 8 * 16] FP32 (<= 512 KiB L2-hot)
    uint32_t*            __restrict__ down_tile_done, // [n_tiles] self-resetting turnstile
    int T, int K_topk, int H, int I
) {
    using namespace moe_bf16tc_detail;

    constexpr int TILE     = 16;
    constexpr int DOWN_PAR = 4; // 2 split-U CTAs x 2 p-groups/CTA = 4 experts in flight!

    const int tile = static_cast<int>(blockIdx.x); // 0..127 for H=2048
    const int su   = static_cast<int>(blockIdx.y); // 0 or 1
    if (tile * TILE >= H) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    // XOR-swizzled [grp][k][MAX_T*16]: 8 KiB (MAX_T=4) / 16 KiB (MAX_T=8) -> 2 CTAs/SM easily!
    __shared__ float    ybuf[4][8][MAX_T * TILE];
    __shared__ int32_t  sh_uexp[64];
    __shared__ uint64_t sh_umask[64];
    __shared__ float    sh_tw[64];
    __shared__ float    sh_ws[MAX_T][4];
    __shared__ float    sh_gsh[MAX_T];
    __shared__ int32_t  sh_U;
    __shared__ int      sh_is_last;

    if (tid == 0) sh_U = __ldg(d_u_active);
    if (tid < 64) {
        sh_uexp[tid]  = __ldg(unique_exp + tid);
        sh_umask[tid] = static_cast<uint64_t>(__ldg(slot_mask_lo + tid)) |
                        (static_cast<uint64_t>(__ldg(slot_mask_hi + tid)) << 32);
        sh_tw[tid]    = __ldg(tok_weights + tid);
    }
    if (hc_inj != nullptr && tid < T * 4) {
        sh_ws[tid >> 2][tid & 3] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
    }
    if (tid < T) {
        sh_gsh[tid] = (sh_gate != nullptr) ? __ldg(sh_gate + tid) : 1.0f;
    }
    __syncthreads();

    const int U        = sh_U;
    const int p_local  = warp >> 2;         // 0..1
    const int p_global = su * 2 + p_local;  // su=0 -> 0,1; su=1 -> 2,3
    const int grp      = warp & 3;          // 0..3
    const int c        = 4 * grp + tl;
    const size_t cb    = static_cast<size_t>(I >> 1);
    const size_t sb    = static_cast<size_t>(I >> 4);
    const uint64_t wpol = optc_l2_evict_first_policy();
    const uint8_t* wd_q_base = reinterpret_cast<const uint8_t*>(Wd_q4);

    auto load_frag = [&](int u_idx, FragNvfp4& f) {
        const int e = sh_uexp[u_idx];
        const size_t row0 = static_cast<size_t>(e) * H + tile * TILE + g;
        const size_t row1 = row0 + 8;
        f.r0.q = ldg_stream_na_256b_u4(wd_q_base + row0 * cb + static_cast<size_t>(c) * 16, wpol);
        f.r0.s = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + row0 * sb + static_cast<size_t>(c) * 2));
        f.r1.q = ldg_stream_na_256b_u4(wd_q_base + row1 * cb + static_cast<size_t>(c) * 16, wpol);
        f.r1.s = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + row1 * sb + static_cast<size_t>(c) * 2));
        const uint32_t km = (g < T) ? (static_cast<uint32_t>(sh_umask[u_idx] >> (8 * g)) & 0xFFu) : 0u;
        const __nv_bfloat16* xrow = (km != 0u)
            ? (Mid_bf16 + (static_cast<size_t>(g) * 8 + (__ffs(static_cast<int>(km)) - 1)) * 512)
            : nullptr;
        load_x_chunk(f, xrow, c);
    };

    const int n0 = 2 * tl;
    const int n1 = 2 * tl + 1;
    const int idx_n0_g0 = moe_bf16tc_ybuf_swiz_idx(n0, g);

    if (p_global < U) {
        FragNvfp4 nxt;
        load_frag(p_global, nxt);
        #pragma unroll 1
        for (int u = p_global; u < U; u += DOWN_PAR) {
            const FragNvfp4 cur = nxt;
            if (u + DOWN_PAR < U) load_frag(u + DOWN_PAR, nxt);

            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_frag_nvfp4_bf16(cur, d);

            const float wf = __ldg(Wd_s2 + sh_uexp[u]);
            const uint64_t um = sh_umask[u];
            if (n0 < T) {
                uint32_t km0 = static_cast<uint32_t>(um >> (8 * n0)) & 0xFFu;
                if (km0 != 0u) {
                    const float v0 = d[0] * wf;
                    const float v2 = d[2] * wf;
                    do {
                        const int k = __ffs(static_cast<int>(km0)) - 1;
                        km0 &= km0 - 1u;
                        ybuf[grp][k][idx_n0_g0]     = v0;
                        ybuf[grp][k][idx_n0_g0 ^ 8] = v2;
                    } while (km0 != 0u);
                }
            }
            if (n1 < T) {
                uint32_t km1 = static_cast<uint32_t>(um >> (8 * n1)) & 0xFFu;
                if (km1 != 0u) {
                    const float v1 = d[1] * wf;
                    const float v3 = d[3] * wf;
                    do {
                        const int k = __ffs(static_cast<int>(km1)) - 1;
                        km1 &= km1 - 1u;
                        ybuf[grp][k][idx_n0_g0 ^ 16] = v1;
                        ybuf[grp][k][idx_n0_g0 ^ 24] = v3;
                    } while (km1 != 0u);
                }
            }
        }
    }

    __syncthreads();

    // Compute exact disjoint slot mask owned by THIS CTA (`su`)
    uint64_t my_mask = 0ULL;
    for (int u = su * 2; u < U; u += DOWN_PAR) {
        my_mask |= sh_umask[u];
        if (u + 1 < U) my_mask |= sh_umask[u + 1];
    }

    // Publish this CTA's owned (n, k) values into L2-hot `down_partials` (no atomicAdd, exact values!)
    float* tile_part = down_partials + static_cast<size_t>(tile) * MAX_T * 8 * TILE;
    if (tid < TILE * T) {
        const int r   = tid & (TILE - 1);
        const int n   = tid >> 4;
        const int idx = moe_bf16tc_ybuf_swiz_idx(n, r);
        uint32_t nm = static_cast<uint32_t>(my_mask >> (8 * n)) & 0xFFu;
        while (nm != 0u) {
            const int k = __ffs(static_cast<int>(nm)) - 1;
            nm &= nm - 1u;
            const float e_val = (ybuf[0][k][idx] + ybuf[1][k][idx])
                              + (ybuf[2][k][idx] + ybuf[3][k][idx]);
            float* dst = tile_part + (static_cast<size_t>(n) * 8 + k) * TILE + r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(dst), "f"(e_val) : "memory");
#else
            *dst = e_val;
#endif
        }
    }
    __syncthreads();

    if (tid == 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        uint32_t prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                     : "=r"(prev) : "l"(down_tile_done + tile) : "memory");
        const int last = (prev == 1u) ? 1 : 0;
        if (last) asm volatile("st.global.cg.u32 [%0], 0;\n" :: "l"(down_tile_done + tile) : "memory");
#else
        __threadfence();
        const uint32_t prev = atomicAdd(down_tile_done + tile, 1u);
        const int last = (prev == 1u) ? 1 : 0;
        if (last) atomicExch(down_tile_done + tile, 0u);
#endif
        sh_is_last = last;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last CTA combines all k = 0..K_topk-1 in EXACT canonical order (0-ULP TVD=0 vs s1_down_128!)
    if (tid < TILE * T) {
        const int r   = tid & (TILE - 1);
        const int n   = tid >> 4;
        const int ch  = tile * TILE + r;
        const int idx = moe_bf16tc_ybuf_swiz_idx(n, r);
        const uint32_t nm = static_cast<uint32_t>(my_mask >> (8 * n)) & 0xFFu;

        float total = 0.0f;
        if (K_topk == 8) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float tw = sh_tw[n * 8 + k];
                if (tw != 0.0f) {
                    const float e_val = ((nm >> k) & 1u)
                        ? ((ybuf[0][k][idx] + ybuf[1][k][idx]) + (ybuf[2][k][idx] + ybuf[3][k][idx]))
                        : ld_cg_f32(tile_part + (static_cast<size_t>(n) * 8 + k) * TILE + r);
                    total = fmaf(tw, e_val, total);
                }
            }
        } else {
            for (int k = 0; k < K_topk; ++k) {
                const float tw = sh_tw[n * 8 + k];
                if (tw != 0.0f) {
                    const float e_val = ((nm >> k) & 1u)
                        ? ((ybuf[0][k][idx] + ybuf[1][k][idx]) + (ybuf[2][k][idx] + ybuf[3][k][idx]))
                        : ld_cg_f32(tile_part + (static_cast<size_t>(n) * 8 + k) * TILE + r);
                    total = fmaf(tw, e_val, total);
                }
            }
        }

        const float m = __bfloat162float(__float2bfloat16_rn(total));
        const float comb = (SharedOut != nullptr)
            ? __bfloat162float(__float2bfloat16_rn(fmaf(sh_gsh[n], __bfloat162float(__ldg(SharedOut + static_cast<size_t>(n) * H + ch)), m)))
            : m;

        if (X_hc4 != nullptr && hc_inj != nullptr) {
            __nv_bfloat16* xbase = X_hc4 + static_cast<size_t>(n) * 4 * H + ch;
            xbase[0 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][0], comb, __bfloat162float(xbase[0 * H])));
            xbase[1 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][1], comb, __bfloat162float(xbase[1 * H])));
            xbase[2 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][2], comb, __bfloat162float(xbase[2 * H])));
            xbase[3 * H] = __float2bfloat16_rn(fmaf(sh_ws[n][3], comb, __bfloat162float(xbase[3 * H])));
        } else if (Y_out != nullptr) {
            Y_out[static_cast<size_t>(n) * H + ch] = __float2bfloat16_rn(comb);
        }
    }
}

inline void launch_moe_bf16tc_router_worklist(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_gate,
    const __nv_bfloat16* W_sh_gate,
    const MoeBf16TcWorkspace& ws,
    int T, int H, int E, int K,
    cudaStream_t stream = nullptr,
    int32_t* raw_exp_out = nullptr,
    float*   raw_w_out   = nullptr,
    int router_fused_override = -1,
    const optc::tier_c::MoeRouterPruneConfig* prune = nullptr
) {
    if (T <= 0 || T > kMoeBf16TcMaxT || K <= 0 || K > kMoeBf16TcMaxK) return;

    const bool prune_active = (prune != nullptr && prune->active_for(T, K));
    const float p_topp = prune_active ? prune->topp : 1.0f;
    const float p_rel  = prune_active ? prune->min_rel_w : 0.0f;
    const int   p_mink = prune_active ? prune->effective_min_k(K) : K;

    // Wave V2 Target A + PR #64 Q-3: Fused TC-Direct Router for T=1..16 (H==2048, E==256)
    // Honor explicit `router_fused_override == 0` by routing to `i2<PRUNE_EN>` instead of forcing `v2`.
    const bool allow_v2 = (router_fused_override != 0);
    const int v2_rtr = allow_v2 ? optc_router_t16_v2_mode() : 0;
    if (allow_v2 && (v2_rtr > 0 || prune_active) && E == 256 && H == 2048 && ws.router_done_ctr != nullptr) {
        if (!prune_active && T <= 8 && optc_qwen4_bf16tc_router_opt()) {
            const dim3 grid_q4(16u, 8u); // 128 CTAs x 128T (2x SM fill vs 64 CTAs SK=4!)
            moe_qwen4_router_tc_sk8_ldg256_t8_kernel<<<grid_q4, 128, 0, stream>>>(
                X, W_gate, W_sh_gate,
                ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
                ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                ws.slot_mask_lo, ws.slot_mask_hi,
                ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K);
            return;
        }
        const dim3 grid_v2(16u, 4u);
        if (T <= 8) {
            if (prune_active) {
                moe_v2_router_tc_sk4_ldg256_t8_kernel<true><<<grid_v2, 256, 0, stream>>>(
                    X, W_gate, W_sh_gate,
                    ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
                    ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                    ws.slot_mask_lo, ws.slot_mask_hi,
                    ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K,
                    p_topp, p_rel, p_mink);
            } else {
                moe_v2_router_tc_sk4_ldg256_t8_kernel<false><<<grid_v2, 256, 0, stream>>>(
                    X, W_gate, W_sh_gate,
                    ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
                    ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                    ws.slot_mask_lo, ws.slot_mask_hi,
                    ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K);
            }
        } else {
            if (prune_active) {
                moe_v2_router_tc_sk4_512t_kernel<16, true><<<grid_v2, 512, 0, stream>>>(
                    X, W_gate, W_sh_gate,
                    ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
                    ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                    ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                    ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K,
                    p_topp, p_rel, p_mink);
            } else {
                moe_v2_router_tc_sk4_512t_kernel<16, false><<<grid_v2, 512, 0, stream>>>(
                    X, W_gate, W_sh_gate,
                    ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
                    ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                    ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                    ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K);
            }
        }
        return;
    }

    // Wave I2: Single-launch SK=1 fused router GEMM + W_sh_gate + L2-CG softmax/Top-K + O(1) ballot
    if ((moe_bf16tc_router_dec_i2_enabled() || prune_active) &&
        (E > 0) && (E <= kMoeBf16TcMaxRouterE) && ((E & 15) == 0) &&
        (H > 0) && ((H & 7) == 0) &&
        (ws.router_done_ctr != nullptr)) {
        const int extra_sh = (W_sh_gate != nullptr) ? 1 : 0;
        const bool use_e1  = moe_bf16tc_router_dec_i2_e1_enabled();
        const int n_ctas   = (use_e1 ? E : (E / 2)) + extra_sh;
        if (prune_active) {
            if (T <= 8) {
                if (use_e1) {
                    if (H == 2048) {
                        moe_bf16tc_router_i2_kernel<8, 1, true, true><<<n_ctas, 256, 0, stream>>>(
                            X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                            ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                            ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                            ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K,
                            p_topp, p_rel, p_mink);
                    } else {
                        moe_bf16tc_router_i2_kernel<8, 1, false, true><<<n_ctas, 256, 0, stream>>>(
                            X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                            ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                            ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                            ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K,
                            p_topp, p_rel, p_mink);
                    }
                } else {
                    if (H == 2048) {
                        moe_bf16tc_router_i2_kernel<8, 2, true, true><<<n_ctas, 256, 0, stream>>>(
                            X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                            ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                            ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                            ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K,
                            p_topp, p_rel, p_mink);
                    } else {
                        moe_bf16tc_router_i2_kernel<8, 2, false, true><<<n_ctas, 256, 0, stream>>>(
                            X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                            ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                            ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                            ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K,
                            p_topp, p_rel, p_mink);
                    }
                }
            } else {
                if (use_e1) {
                    if (H == 2048) {
                        moe_bf16tc_router_i2_kernel<16, 1, true, true><<<n_ctas, 256, 0, stream>>>(
                            X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                            ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                            ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                            ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K,
                            p_topp, p_rel, p_mink);
                    } else {
                        moe_bf16tc_router_i2_kernel<16, 1, false, true><<<n_ctas, 256, 0, stream>>>(
                            X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                            ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                            ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                            ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K,
                            p_topp, p_rel, p_mink);
                    }
                } else {
                    if (H == 2048) {
                        moe_bf16tc_router_i2_kernel<16, 2, true, true><<<n_ctas, 256, 0, stream>>>(
                            X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                            ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                            ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                            ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K,
                            p_topp, p_rel, p_mink);
                    } else {
                        moe_bf16tc_router_i2_kernel<16, 2, false, true><<<n_ctas, 256, 0, stream>>>(
                            X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                            ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                            ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                            ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K,
                            p_topp, p_rel, p_mink);
                    }
                }
            }
            return;
        }
        if (T <= 8) {
            if (use_e1) {
                if (H == 2048) {
                    moe_bf16tc_router_i2_kernel<8, 1, true><<<n_ctas, 256, 0, stream>>>(
                        X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                        ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                        ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                        ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K);
                } else {
                    moe_bf16tc_router_i2_kernel<8, 1, false><<<n_ctas, 256, 0, stream>>>(
                        X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                        ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                        ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                        ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K);
                }
            } else {
                if (H == 2048) {
                    moe_bf16tc_router_i2_kernel<8, 2, true><<<n_ctas, 256, 0, stream>>>(
                        X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                        ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                        ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                        ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K);
                } else {
                    moe_bf16tc_router_i2_kernel<8, 2, false><<<n_ctas, 256, 0, stream>>>(
                        X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                        ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                        ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                        ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K);
                }
            }
        } else {
            if (use_e1) {
                if (H == 2048) {
                    moe_bf16tc_router_i2_kernel<16, 1, true><<<n_ctas, 256, 0, stream>>>(
                        X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                        ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                        ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                        ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K);
                } else {
                    moe_bf16tc_router_i2_kernel<16, 1, false><<<n_ctas, 256, 0, stream>>>(
                        X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                        ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                        ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                        ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K);
                }
            } else {
                if (H == 2048) {
                    moe_bf16tc_router_i2_kernel<16, 2, true><<<n_ctas, 256, 0, stream>>>(
                        X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                        ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                        ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                        ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K);
                } else {
                    moe_bf16tc_router_i2_kernel<16, 2, false><<<n_ctas, 256, 0, stream>>>(
                        X, W_gate, W_sh_gate, ws.logits_partials, ws.sh_gate,
                        ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                        ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                        ws.tok_weights, raw_exp_out, raw_w_out, T, H, E, K);
                }
            }
        }
        return;
    }

    // Fail-closed guard: fallback router paths below do not implement Top-P pruning.
    if (prune_active) {
        std::fprintf(stderr,
            "[OPTC-WARN] launch_moe_bf16tc_router_worklist: prune_active unsupported on fallback router "
            "(T=%d, H=%d, E=%d, K=%d, router_done_ctr=%p); running unpruned fail-closed.\n",
            T, H, E, K, static_cast<const void*>(ws.router_done_ctr));
        assert(!prune_active && "launch_moe_bf16tc_router_worklist: prune_active hit unsupported fallback router");
    }

    // Wave M2: Single-Launch Fused Router TC-GEMM + Turnstile + Softmax/Top-K + O(1) Ballot
    const int m2_mode = (router_fused_override >= 0) ? router_fused_override : moe_bf16tc_router_fused_m2_mode();
    if (m2_mode > 0 && T >= 1 && T <= 8 && E == 256 && (H > 0) && ((H % 256) == 0) &&
        ws.router_done_ctr != nullptr) {
        if (m2_mode == 2 && (H % (256 * 4)) == 0) {
            const dim3 grid_m2(16u, 4u);
            moe_bf16tc_router_fused_1pass_kernel<4><<<grid_m2, 256, 0, stream>>>(
                X, W_gate, W_sh_gate,
                ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
                ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                ws.slot_mask_lo, ws.slot_mask_hi, ws.tok_weights,
                raw_exp_out, raw_w_out,
                T, H, E, K);
            return;
        } else if (m2_mode == 1 && (H % (256 * 8)) == 0) {
            const dim3 grid_m2(16u, 8u);
            moe_bf16tc_router_fused_1pass_kernel<8><<<grid_m2, 256, 0, stream>>>(
                X, W_gate, W_sh_gate,
                ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
                ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                ws.slot_mask_lo, ws.slot_mask_hi, ws.tok_weights,
                raw_exp_out, raw_w_out,
                T, H, E, K);
            return;
        }
    }

    const int sk = moe_bf16tc_resolve_router_sk(H);
    const dim3 grid(static_cast<unsigned int>(E / 16), static_cast<unsigned int>(sk));

    if (T > 8) {
        const int s1_t16_mode = (router_fused_override >= 0) ? router_fused_override : moe_bf16tc_router_fused_s1_t16_mode();
        if (s1_t16_mode > 0 && E == 256 && (H > 0) && ((H % 256) == 0) && ws.router_done_ctr != nullptr) {
            if (s1_t16_mode == 2 && (H % (256 * 4)) == 0) {
                const dim3 grid_s1(16u, 4u);
                moe_bf16tc_router_fused_1pass_t16_kernel<4><<<grid_s1, 256, 0, stream>>>(
                    X, W_gate, W_sh_gate,
                    ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
                    ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                    ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                    ws.tok_weights, raw_exp_out, raw_w_out,
                    T, H, E, K);
                return;
            } else if (s1_t16_mode == 1 && (H % (256 * 8)) == 0) {
                const dim3 grid_s1(16u, 8u);
                moe_bf16tc_router_fused_1pass_t16_kernel<8><<<grid_s1, 256, 0, stream>>>(
                    X, W_gate, W_sh_gate,
                    ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
                    ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
                    ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                    ws.tok_weights, raw_exp_out, raw_w_out,
                    T, H, E, K);
                return;
            }
        }
        moe_bf16tc_router_gemm_coalesced_t16_kernel<<<grid, 256, 0, stream>>>(
            X, W_gate, W_sh_gate,
            ws.logits_partials, ws.sh_gate_partials,
            T, H, E, sk);
        moe_bf16tc_router_ballot_1cta_v2_t16_kernel<<<1, 512, 0, stream>>>(
            ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
            ws.d_u_active, ws.unique_exp,
            ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
            ws.tok_weights, raw_exp_out, raw_w_out,
            T, E, K, sk, (W_sh_gate != nullptr) ? 1 : 0);
        return;
    }

    const bool use_fast = moe_bf16tc_fast_router_enabled() &&
                          (E > 0) && ((E % 16) == 0) &&
                          (H >= 256) && ((H % (256 * sk)) == 0) &&
                          (T <= 8);
    if (use_fast) {
        moe_bf16tc_router_gemm_coalesced_kernel<<<grid, 256, 0, stream>>>(
            X, W_gate, W_sh_gate,
            ws.logits_partials, ws.sh_gate_partials,
            T, H, E, sk);
        if (moe_bf16tc_fast_ballot_enabled() && E <= kMoeBf16TcMaxRouterE) {
            moe_bf16tc_router_ballot_1cta_v2_kernel<<<1, 256, 0, stream>>>(
                ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
                ws.d_u_active, ws.unique_exp,
                ws.slot_mask_lo, ws.slot_mask_hi, ws.tok_weights,
                raw_exp_out, raw_w_out,
                T, E, K, sk, (W_sh_gate != nullptr) ? 1 : 0);
        } else {
            moe_bf16tc_router_ballot_1cta_kernel<<<1, 256, 0, stream>>>(
                ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
                ws.d_u_active, ws.unique_exp,
                ws.slot_mask_lo, ws.slot_mask_hi, ws.tok_weights,
                raw_exp_out, raw_w_out,
                T, E, K, sk, (W_sh_gate != nullptr) ? 1 : 0);
        }
    } else {
        moe_bf16tc_router_worklist_kernel<<<grid, 256, 0, stream>>>(
            X, W_gate, W_sh_gate,
            ws.logits_partials, ws.sh_gate_partials, ws.sh_gate,
            ws.router_done_ctr, ws.d_u_active, ws.unique_exp,
            ws.slot_mask_lo, ws.slot_mask_hi, ws.tok_weights,
            raw_exp_out, raw_w_out,
            T, H, E, K, sk);
    }
}

inline void launch_moe_bf16tc_gu_swiglu(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const MoeBf16TcWorkspace& ws,
    int T, int K, int H, int I, int E,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || T > kMoeBf16TcMaxT || K <= 0 || K > kMoeBf16TcMaxK) return;
    const int u_grid = (T * K < E) ? (T * K) : E;

    // Wave V2 Target B1 (T=9..16): 0-Spill 0-Prologue-Barrier 4x-MLP LDG.256 GU+SwiGLU (H==2048, I%8==0)
    //   - 1-pass 1.0x HBM weight reuse when n_act > 8 (eliminates Q1's 2.0x HBM reload on hot Zipf experts!)
    //   - T<=8 stays on 0-spill 79-reg pipelined FragNvfp4 GU (already 1,571 GB/s, zero regression!)
    const int v2_moe = optc_moe_t16_v2_mode();
    if (v2_moe > 0 && T > 8 && H == 2048 && I >= 8 && ((I & 7) == 0)) {
        const dim3 grid(static_cast<unsigned int>(I >> 3), static_cast<unsigned int>(u_grid));
        moe_v2_gu_ldg256_fast_kernel<true><<<grid, 128, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
            ws.d_u_active, ws.unique_exp,
            ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
            ws.mid_bf16, T, I);
        return;
    }

    if (T > 8) {
        const dim3 grid(static_cast<unsigned int>(I / 8), static_cast<unsigned int>(u_grid));
        if (optc_use_moe_dec_q1() && H >= 256 && ((H % 256) == 0) && H <= 2560 && I >= 8 && ((I % 8) == 0)) {
            if (H == 2048) {
                moe_q1_gu_swiglu_ldg256_kernel<2048><<<grid, 128, 0, stream>>>(
                    X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                    ws.d_u_active, ws.unique_exp,
                    ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                    ws.mid_bf16, T, H, I);
            } else {
                moe_q1_gu_swiglu_ldg256_kernel<0><<<grid, 128, 0, stream>>>(
                    X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                    ws.d_u_active, ws.unique_exp,
                    ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                    ws.mid_bf16, T, H, I);
            }
            return;
        }
        if (H == 2048) {
            moe_bf16tc_gu_swiglu_stream_kernel<2048, 2><<<grid, 128, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                ws.d_u_active, ws.unique_exp,
                ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                ws.mid_bf16, T, H, I);
        } else {
            moe_bf16tc_gu_swiglu_stream_kernel<0, 2><<<grid, 128, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                ws.d_u_active, ws.unique_exp,
                ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                ws.mid_bf16, T, H, I);
        }
        return;
    }

    if (moe_bf16tc_gu_lowreg_enabled()) {
        const dim3 grid(static_cast<unsigned int>(I / 8), static_cast<unsigned int>(u_grid));
        if (H == 2048) {
            moe_bf16tc_gu_swiglu_stream_kernel<2048, 1><<<grid, 128, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                ws.d_u_active, ws.unique_exp,
                ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                ws.mid_bf16, T, H, I);
        } else {
            moe_bf16tc_gu_swiglu_stream_kernel<0, 1><<<grid, 128, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                ws.d_u_active, ws.unique_exp,
                ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                ws.mid_bf16, T, H, I);
        }
        return;
    }

    const bool use_v2 = moe_bf16tc_gu_v2_enabled() &&
                        (I >= 16) && ((I % 16) == 0) &&
                        (H >= 512) && ((H % 512) == 0);
    if (use_v2) {
        const dim3 grid(static_cast<unsigned int>(I / 16), static_cast<unsigned int>(u_grid));
        if (H == 2048) {
            moe_bf16tc_gu_swiglu_v2_kernel<2048><<<grid, 256, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                ws.mid_bf16, T, H, I);
        } else {
            moe_bf16tc_gu_swiglu_v2_kernel<0><<<grid, 256, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                ws.mid_bf16, T, H, I);
        }
    } else {
        const dim3 grid(static_cast<unsigned int>(I / 8), static_cast<unsigned int>(u_grid));
        if (H == 2048) {
            moe_bf16tc_gu_swiglu_kernel<2048><<<grid, 128, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                ws.mid_bf16, T, H, I);
        } else {
            moe_bf16tc_gu_swiglu_kernel<0><<<grid, 128, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                ws.mid_bf16, T, H, I);
        }
    }
}

inline void launch_moe_bf16tc_down_combine_hc(
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const MoeBf16TcWorkspace& ws,
    const __nv_bfloat16* SharedOut,
    const float* hc_inj,
    __nv_bfloat16* X_hc4,
    int T, int K, int H, int I,
    cudaStream_t stream = nullptr,
    __nv_bfloat16* Y_out = nullptr
) {
    if (T <= 0 || T > kMoeBf16TcMaxT || K <= 0 || K > kMoeBf16TcMaxK) return;

    // Wave V2 Target B2 (T=9..16): 1-Kernel 128-CTA x 512T DOWN_PAR=4 FragNvfp4-Pipelined Zero-Barrier MoE Down!
    //   - Pipelines Wd_q4 + Wd_s1 + primary-half Mid_bf16 in FragNvfp4 (0B spills, 114 regs, 1,611 GB/s!)
    //   - T<=8 stays on S1 (0-spill 102-reg FragNvfp4-pipelined DOWN_PAR=4, zero regression!)
    const int v2_moe = optc_moe_t16_v2_mode();
    if (v2_moe > 0 && T > 8 && I == 512 && H >= 16 && H <= 2048 && ((H & 15) == 0)) {
        const dim3 grid(static_cast<unsigned int>(H >> 4));
        moe_v2_down_1k_128cta_par4_t16_kernel<true><<<grid, 512, 0, stream>>>(
            ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2, ws.d_u_active, ws.unique_exp,
            ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
            ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out, T, K, H);
        return;
    }

    if (T > 8) {
        if (optc_use_moe_dec_q1() && I == 512 && H >= 32 && H <= 2048 && ((H % 32) == 0) &&
            ws.down_partials != nullptr) {
            const int u_grid = (T * K < 256) ? (T * K) : 256;
            const dim3 grid(static_cast<unsigned int>(H / 32), static_cast<unsigned int>(u_grid));
            const dim3 cgrid(static_cast<unsigned int>((H + 255) / 256), static_cast<unsigned int>(T));
            auto* out_f16 = reinterpret_cast<__half*>(ws.down_partials);
            moe_q1_down_expert_grid_t16_kernel<<<grid, 128, 0, stream>>>(
                ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2, ws.d_u_active, ws.unique_exp,
                ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                out_f16, T, H, I);
            moe_q1_combine_shared_hc_t16_kernel<<<cgrid, 256, 0, stream>>>(
                out_f16, ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out, T, K, H);
            return;
        }
        const bool use_splitu = moe_bf16tc_down_t16_splitu_enabled() &&
                                (H >= 16) && ((H % 16) == 0) &&
                                (H <= kMoeBf16TcMaxDownH) &&
                                (ws.down_partials != nullptr) && (ws.down_tile_done != nullptr);
        if (use_splitu) {
            const dim3 grid(static_cast<unsigned int>(H / 16), 2u);
            if (I == 512) {
                moe_bf16tc_down_combine_hc_v2_t16_kernel<512><<<grid, 256, 0, stream>>>(
                    ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                    ws.d_u_active, ws.unique_exp,
                    ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                    ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                    ws.down_partials, ws.down_tile_done, T, H, I);
            } else {
                moe_bf16tc_down_combine_hc_v2_t16_kernel<0><<<grid, 256, 0, stream>>>(
                    ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                    ws.d_u_active, ws.unique_exp,
                    ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                    ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                    ws.down_partials, ws.down_tile_done, T, H, I);
            }
        } else {
            const dim3 grid(static_cast<unsigned int>(H / 16));
            if (I == 512) {
                moe_bf16tc_down_combine_hc_t16_kernel<512><<<grid, 512, 0, stream>>>(
                    ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                    ws.d_u_active, ws.unique_exp,
                    ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                    ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                    T, K, H, I);
            } else {
                moe_bf16tc_down_combine_hc_t16_kernel<0><<<grid, 512, 0, stream>>>(
                    ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                    ws.d_u_active, ws.unique_exp,
                    ws.slot_mask_lo, ws.slot_mask_hi, ws.slot_mask_w2, ws.slot_mask_w3,
                    ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                    T, K, H, I);
            }
        }
        return;
    }

    const bool use_v2 = moe_bf16tc_down_v2_enabled() &&
                        (H >= 16) && ((H % 16) == 0) &&
                        (H <= kMoeBf16TcMaxDownH) &&
                        (ws.down_partials != nullptr) && (ws.down_tile_done != nullptr);
    if (use_v2) {
        const dim3 grid(static_cast<unsigned int>(H / 16), 2u);
        if (I == 512) {
            moe_bf16tc_down_combine_hc_v2_kernel<512><<<grid, 256, 0, stream>>>(
                ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                ws.down_partials, ws.down_tile_done, T, H, I);
        } else {
            moe_bf16tc_down_combine_hc_v2_kernel<0><<<grid, 256, 0, stream>>>(
                ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                ws.down_partials, ws.down_tile_done, T, H, I);
        }
        return;
    }

    const dim3 grid(static_cast<unsigned int>(H / 16));
    // M-5/L-7 invariant: `down_partials` holds 256*2*16*16 = 131,072 floats = (2048/16)*8*8*16; strictly requires H <= 2048 & T <= 8!
    if (optc_qwen4_bf16tc_down_opt() && optc_use_moe_dec_q1() && I == 512
        && T >= 1 && T <= 8 && H >= 16 && H <= 2048 && ((H % 16) == 0)
        && ws.down_partials != nullptr && ws.down_tile_done != nullptr) {
        const dim3 grid_q4(static_cast<unsigned int>(H / 16), 2u); // 256 CTAs x 256T -> 100% SM saturation!
        if (T <= 4) {
            moe_qwen4_down_256_nobar_l1s1_kernel<4><<<grid_q4, 256, 0, stream>>>(
                ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                ws.down_partials, ws.down_tile_done, T, K, H, I);
        } else {
            moe_qwen4_down_256_nobar_l1s1_kernel<8><<<grid_q4, 256, 0, stream>>>(
                ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                ws.down_partials, ws.down_tile_done, T, K, H, I);
        }
        return;
    }
    if (optc_use_moe_dec_q1() && I == 512 && H >= 16 && ((H % 16) == 0)) {
        const int s1_t8 = moe_down_s1_t8_mode();
        if (s1_t8 == 1) {
            if (T <= 4) {
                moe_s1_down_128_nobar_l1s1_kernel<4><<<grid, 512, 0, stream>>>(
                    ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                    ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                    ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                    T, K, H, I);
            } else {
                moe_s1_down_128_nobar_l1s1_kernel<8><<<grid, 512, 0, stream>>>(
                    ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                    ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                    ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                    T, K, H, I);
            }
            return;
        }
        if (T <= 6 || s1_t8 == 2) {
            if (T <= 4) {
                moe_q1_down_128_nobar_kernel<4><<<grid, 512, 0, stream>>>(
                    ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                    ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                    ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                    T, K, H, I);
            } else {
                moe_q1_down_128_nobar_kernel<8><<<grid, 512, 0, stream>>>(
                    ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                    ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                    ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                    T, K, H, I);
            }
            return;
        }
    }
    if (T <= 4) {
        if (I == 512) {
            moe_bf16tc_down_combine_hc_kernel<4, 512><<<grid, 512, 0, stream>>>(
                ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                T, K, H, I);
        } else {
            moe_bf16tc_down_combine_hc_kernel<4, 0><<<grid, 512, 0, stream>>>(
                ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                T, K, H, I);
        }
    } else {
        if (I == 512) {
            moe_bf16tc_down_combine_hc_kernel<8, 512><<<grid, 512, 0, stream>>>(
                ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                T, K, H, I);
        } else {
            moe_bf16tc_down_combine_hc_kernel<8, 0><<<grid, 512, 0, stream>>>(
                ws.mid_bf16, Wd_q4, Wd_s1, Wd_s2,
                ws.d_u_active, ws.unique_exp, ws.slot_mask_lo, ws.slot_mask_hi,
                ws.tok_weights, ws.sh_gate, SharedOut, hc_inj, X_hc4, Y_out,
                T, K, H, I);
        }
    }
}

inline void launch_moe_nvfp4_bf16tc_decode(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_gate,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const __nv_bfloat16* SharedOut,
    const __nv_bfloat16* W_sh_gate,
    const float* hc_inj,
    __nv_bfloat16* X_hc4,
    const MoeBf16TcWorkspace& ws,
    int T, int K, int H, int I, int E,
    cudaStream_t stream = nullptr,
    int32_t* raw_exp_out = nullptr,
    float*   raw_w_out   = nullptr,
    const optc::tier_c::MoeRouterPruneConfig* prune = nullptr
) {
    if (T <= 0 || T > kMoeBf16TcMaxT || K <= 0 || K > kMoeBf16TcMaxK) return;
    launch_moe_bf16tc_router_worklist(
        X, W_gate, W_sh_gate, ws, T, H, E, K, stream, raw_exp_out, raw_w_out, -1, prune);
    launch_moe_bf16tc_gu_swiglu(
        X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, ws, T, K, H, I, E, stream);
    launch_moe_bf16tc_down_combine_hc(
        Wd_q4, Wd_s1, Wd_s2, ws, SharedOut, hc_inj, X_hc4, T, K, H, I, stream, nullptr);
}

} // namespace optc::kernels
