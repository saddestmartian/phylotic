#pragma once
// Wave J3 — High-Bandwidth Blackwell `sm_120a` Exact BF16-Act x NVFP4-Weight Decode Kernels (`mxf4_dense_decode_j3.cuh`)
// Target: RTX 5090 (`sm_120a`, CUDA 13.2), 0B register spills, 100% CUDA Graph capturable (zero host sync).
//
// Why Wave J3 closes the NVFP4 vs FP8-E4M3 decode bandwidth gap on `MIX3_GDN` (29 GDN layers, ~400 MiB saved/round):
//   1. Native 1-instruction `cvt.rn.f16x2.e2m1x2` (`F2FP.F16.E2M1.UNPACK_B`) + 1-instruction `cvt.rn.f16x2.e4m3x2`
//      (`F2FP.F16.E4M3.UNPACK_B`) + `HMUL2` -> native `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`!
//      Eliminates baseline's 16x `SHFL.IDX`, 8x `F2F.F32.F16`, and 4x `F2FP.BF16.F32` per K128 (36 -> 13 insts/MMA).
//      Note: E2M1 (3 sig bits) x UE4M3 (4 sig bits) = <= 7 sig bits in [2^-10, 2688], which is 100% BIT-EXACT in FP16
//      (11 sig bits, normal range [2^-14, 65504])! Clamped BF16->FP16 activation conversion matches Wave F4 FP8 (lossless).
//   2. True async `cp.async.cg.shared.global.L2::256B.L2::cache_hint` (`LDGSTS.E.BYPASS.LTC256B.128`) on `W_q4` AND
//      32B-coalesced `K=512` `W_s1` scale tiles with `L2::evict_first` (0% HBM sector overfetch, protects 62.9 MiB
//      L2-resident GDN state `S_t`), overlapped with L2-cached `cp.async.cg.L2::256B` on `X_bf16` + `ldmatrix.m8n8.x2`!
//   3. Zero-SplitK (`SK=1`) on `gdn_qkvz [12288, 2048]` and `qsa_qg [8192, 2048]` (ZERO `Y_part`, ZERO `__threadfence`,
//      ZERO atomics!), and wave-balanced `SK=4` (Mode 1 `BM_W=32`) / `SK=2` (Mode 2 `BM_W=16`) on `gdn_out_proj [2048, 4096]`
//      vs baseline's `SK=16` (4x-8x less `Y_part` traffic and atomic contention!).
//   4. 100% scratch-safe with existing `(max_N + 63) / 64` `done_ctr` buffers via packed 16-bit (Mode 1) / 8-bit (Mode 2)
//      self-resetting turnstile counters!
//
// Runtime Env Switches (cached once per process, 100% CUDA-Graph safe):
//   - `OPTC_MXF4_DEC_J3`      (default `true`):  master toggle for Wave J3/P2 decode dispatcher.
//   - `OPTC_MXF4_DEC_J3_MODE` (default `1`):     `1` = auto (Wave P2 if enabled, else J3-M1), `2` = J3-M2 (BM_W=16).
//   - `OPTC_MXF4_DEC_P2`      (default `true`):  Wave P2 Blackwell sm_120a decode optimizations:
//       1. L1-cached `cp.async.ca.shared.global.L2::256B` on `X_bf16` (eliminates L2 crossbar storm & T>=5 cliff!).
//       2. Hardware `cvt.rn.satfinite.f16x2.f32` BF16->FP16 activation clamp (3 insts vs 5 insts, 0 Inf/NaN).
//       3. Transposed `A=X[16,16], B=W[8,16]` MMA (`1x ldmatrix.m8n8.x4`) for `T=9..16` (B=16 DMTP!).
//       4. Shape-adaptive `BM_W=16` (3-stage@T<=8, XW@T=9..16) for `N<=2048` + `float4` `acq_rel.gpu` Split-K
//          turnstile (ZERO `__threadfence()`, `uint2` 64-bit coalesced BF16 epilogue stores) on `gdn_out [2048,4096]`!

#include "ptx_cache_hints.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace optc::kernels {

// ============================================================================
// Runtime Env Switches (cached once per process, 100% CUDA-Graph safe)
// ============================================================================
inline bool optc_use_mxf4_dec_j3() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MXF4_DEC_J3");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline int optc_mxf4_dec_j3_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_MXF4_DEC_J3_MODE");
        if (!v || !*v) return 1;
        const int parsed = std::atoi(v);
        return (parsed == 2) ? 2 : 1;
    }();
    return mode;
}

inline bool optc_use_mxf4_dec_p2() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MXF4_DEC_P2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

#ifndef OPTC_MXF4_DENSE_V3_TOGGLE_DEFINED
#define OPTC_MXF4_DENSE_V3_TOGGLE_DEFINED
// Wave V3 Blackwell sm_120a GDN MXF4 Dense T=1..16 toggle (default true; set OPTC_MXF4_DENSE_V3=0 for baseline A/B)
inline bool& optc_mxf4_dense_v3_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MXF4_DENSE_V3");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_mxf4_dense_v3() noexcept { return optc_mxf4_dense_v3_state(); }
inline void optc_set_mxf4_dense_v3(bool en) noexcept { optc_mxf4_dense_v3_state() = en; }
#endif

// ============================================================================
// Blackwell sm_120a PTX Helpers (L2::evict_first cp.async + 1-inst E2M1/E4M3)
// ============================================================================
__device__ __forceinline__ void mxf4_j3_cp_async_cg_16_l2_256b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

// Wave P2: L1+L2 cached 16B async load for shared activations `X_bf16` (eliminates L2 crossbar storm on T>=5!)
__device__ __forceinline__ void mxf4_p2_cp_async_ca_16_l2_256b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

// Wave P2: 3-instruction hardware satfinite BF16x2 -> FP16x2 clamped to [-65504, +65504] (0 Inf/NaN, -2 insts vs HMIN2+HMAX2!)
__device__ __forceinline__ uint32_t mxf4_p2_bf16x2_to_f16x2_satf_u32(uint32_t b2_u32) {
    const float f0 = __uint_as_float(b2_u32 << 16);
    const float f1 = __uint_as_float(b2_u32 & 0xFFFF0000u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t h2_u32;
    asm("cvt.rn.satfinite.f16x2.f32 %0, %2, %1;\n" : "=r"(h2_u32) : "f"(f0), "f"(f1));
    return h2_u32;
#else
    const float c0 = fmaxf(-65504.0f, fminf(65504.0f, f0));
    const float c1 = fmaxf(-65504.0f, fminf(65504.0f, f1));
    const __half2 h2 = __floats2half2_rn(c0, c1);
    return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

// Wave P2: GPU-scope strong relaxed Split-K partial store/load + acquire-release atomic (eliminates `__threadfence()`!)
__device__ __forceinline__ void mxf4_p2_stg_rel_f32(float* dst, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.relaxed.gpu.f32 [%0], %1;\n" :: "l"(dst), "f"(v) : "memory");
#else
    *dst = v;
#endif
}

__device__ __forceinline__ void mxf4_p2_stg_rel_f4(float* dst, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.relaxed.gpu.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *reinterpret_cast<float4*>(dst) = v;
#endif
}

__device__ __forceinline__ float mxf4_p2_ldg_rel_f32_evict(const float* src, uint64_t l2_pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.relaxed.gpu.L2::cache_hint.f32 %0, [%1], %2;\n" : "=f"(v) : "l"(src), "l"(l2_pol));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)l2_pol;
    float v;
    asm volatile("ld.global.relaxed.gpu.f32 %0, [%1];\n" : "=f"(v) : "l"(src));
    return v;
#else
    (void)l2_pol;
    return *src;
#endif
}

__device__ __forceinline__ float4 mxf4_p2_ldg_rel_f4_evict(const float* src, uint64_t l2_pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    asm volatile("ld.global.relaxed.gpu.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(src), "l"(l2_pol));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)l2_pol;
    float4 v;
    asm volatile("ld.global.relaxed.gpu.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(src));
    return v;
#else
    (void)l2_pol;
    return *reinterpret_cast<const float4*>(src);
#endif
}

__device__ __forceinline__ uint32_t mxf4_p2_atom_acq_rel_add_u32(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n" : "=r"(prev) : "l"(addr), "r"(val) : "memory");
    return prev;
#else
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ uint32_t mxf4_p2_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void mxf4_j3_cp_async_cg_16_stream(
    void* smem_dst, const void* gmem_src, uint64_t l2_pol
) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "l"(l2_pol));
#else
    (void)l2_pol;
    mxf4_j3_cp_async_cg_16_l2_256b(smem_dst, gmem_src);
#endif
}

__device__ __forceinline__ void mxf4_j3_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void mxf4_j3_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (N_WAIT == 0)      asm volatile("cp.async.wait_group 0;\n");
    else if constexpr (N_WAIT == 1) asm volatile("cp.async.wait_group 1;\n");
    else                            asm volatile("cp.async.wait_group 2;\n");
#endif
}

// 1-instruction Blackwell `cvt.rn.f16x2.e2m1x2` (`F2FP.F16.E2M1.UNPACK_B`)
__device__ __forceinline__ __half2 mxf4_j3_e2m1x2_to_h2(uint8_t byte8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    uint32_t h2_u32;
    const uint16_t b16 = static_cast<uint16_t>(byte8);
    asm("{ .reg .b8 __j3_b0, __j3_b1;\n"
        "  mov.b16 {__j3_b0, __j3_b1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __j3_b0; }\n"
        : "=r"(h2_u32) : "h"(b16));
    return *reinterpret_cast<const __half2*>(&h2_u32);
#else
    return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte8), __NV_E2M1));
#endif
}

// 1-instruction Blackwell `cvt.rn.f16x2.e4m3x2` (`F2FP.F16.E4M3.UNPACK_B`) for 2 consecutive g16 UE4M3 scales
__device__ __forceinline__ __half2 mxf4_j3_ue4m3x2_to_h2(uint16_t raw_e4m3x2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_u32) : "h"(raw_e4m3x2));
    return *reinterpret_cast<const __half2*>(&h2_u32);
#else
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(raw_e4m3x2, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);
#endif
}

// Fast 5-instruction BF16x2 -> FP16x2 clamped to [-65504, +65504] (0 Inf/NaN in FP16-MMA; identical to Wave F4 FP8!)
__device__ __forceinline__ uint32_t mxf4_j3_bf16x2_to_f16x2_clamped_u32(uint32_t b2_u32) {
    const float f0 = __uint_as_float(b2_u32 << 16);
    const float f1 = __uint_as_float(b2_u32 & 0xFFFF0000u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(h2_u32) : "f"(f0), "f"(f1));
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2_u32);
    h2 = __hmax2(__float2half2_rn(-65504.0f), __hmin2(__float2half2_rn(65504.0f), h2));
    return *reinterpret_cast<const uint32_t*>(&h2);
#else
    const float c0 = fmaxf(-65504.0f, fminf(65504.0f, f0));
    const float c1 = fmaxf(-65504.0f, fminf(65504.0f, f1));
    const __half2 h2 = __floats2half2_rn(c0, c1);
    return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

__device__ __forceinline__ void mxf4_j3_stg_cg_f32(float* dst, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(dst), "f"(v) : "memory");
#else
    *dst = v;
#endif
}

__device__ __forceinline__ float mxf4_j3_ldg_cg_f32_evict(const float* src, uint64_t l2_pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.cg.L2::cache_hint.f32 %0, [%1], %2;\n" : "=f"(v) : "l"(src), "l"(l2_pol));
    return v;
#else
    (void)l2_pol;
    return __ldcg(src);
#endif
}

__device__ __forceinline__ uint32_t mxf4_j3_hmul2_u32(__half2 a, __half2 b) {
    const __half2 p = __hmul2(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

// ============================================================================
// Split-K Pickers (Wave-balanced on 170 SMs, always K_split % 512 == 0 & <= baseline scratch!)
// ============================================================================
inline int mxf4_j3_pick_splitk_m32(int N, int K, bool has_scratch) noexcept {
    if (!has_scratch || K < 1024 || (K % 512) != 0) return 1;
    const int n_tiles = (N + 31) / 32;
    if (n_tiles >= 192) return 1; // ZERO Split-K on gdn_qkvz [12288,2048] (384 CTAs) & qsa_qg [8192,2048] (256 CTAs)!
    const int max_sk_k = K / 512; // Keeps k_per_split >= 512 (100% 32B W_s1 sector util!)
    int sk = 1;
    while ((sk * 2) <= 4 && (sk * 2) <= max_sk_k && (n_tiles * sk) < 192) {
        sk *= 2;
    }
    // Check even divisibility of K into 256-elem chunks across sk splits
    if ((K % (sk * 256)) != 0) sk = 1;
    return sk;
}

inline int mxf4_j3_pick_splitk_m16(int N, int K, bool has_scratch) noexcept {
    if (!has_scratch || K < 1024 || (K % 512) != 0) return 1;
    const int n_tiles = (N + 15) / 16;
    if (n_tiles >= 192) return 1; // ZERO Split-K on N >= 3072 (768 CTAs on gdn_qkvz, 512 on qsa_qg)!
    const int max_sk_k = K / 512;
    int sk = 1;
    while ((sk * 2) <= 4 && (sk * 2) <= max_sk_k && (n_tiles * sk) < 192) {
        sk *= 2;
    }
    if ((K % (sk * 256)) != 0) sk = 1;
    return sk;
}

// ============================================================================
// MODE 1: High-Reuse `BM_W = 32`, `BK = 256`, 4-Warp 2-Stage `cp.async.cg` FP16-MMA Decode
//   - 32 output rows/CTA (2x m=16 tiles sharing the same X tile -> 2x less L2->SMEM X traffic & 2x less BF16->FP16 X cvt!)
//   - 2-stage SMEM: 19 KB @ T_MAX=8 (5 CTAs/SM -> 20 warps/SM!), 27 KB @ T_MAX=16 (3 CTAs/SM -> 12 warps/SM!)
//   - `W_q4` (128B/row) & 32B `K=512` `W_s1` streamed with `L2::evict_first` + `L2::256B` + L1 bypass (0% L2 eviction of GDN S_t!)
//   - 0-way SMEM bank conflicts on `w`, `s1[48]`, and `x` (`ldmatrix.m8n8.x2`), 0B spills!
//   - `SPLIT_K = true` uses packed 2x16-bit self-resetting turnstile in `done_ctr[n_tile >> 1]` (100% scratch-safe!).
// ============================================================================
template <bool SPLIT_K, int T_MAX>
__global__ __launch_bounds__(128, (T_MAX <= 8) ? 4 : 3)
void mxf4_j3_m32_fp16mma_decode_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,   // [T, K] BF16
    const uint8_t*       __restrict__ W_q4_u8,  // [N, K/2] packed E2M1 nibbles
    const uint8_t*       __restrict__ W_s1,     // [N, K/16] UE4M3 g16 scales
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_bf16,   // [T, N] BF16
    float*               __restrict__ Y_part,   // [N/32, SK, T, 32] FP32 (nullable iff !SPLIT_K)
    uint32_t*            __restrict__ done_ctr, // [(N+63)/64] zero-init, packed 2x16-bit self-resetting
    int T, int N, int K, int k_per_split
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int N_TILES = T_MAX / 8;

    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * 32;
    if (row_base >= N) return;

    const int sk_id   = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK      = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    const int k_start = SPLIT_K ? (sk_id * k_per_split) : 0;
    const int k_end   = SPLIT_K ? min(K, k_start + k_per_split) : K;
    const int n_k     = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;    // 0..3 -> wk = warp * 64
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3
    const int wk   = warp * 64;

    union ShMemM32 {
        struct {
            alignas(16) uint8_t       w[2][32][128];     //  8 KB (XOR-swizzled 16B chunks, 0-way conflict)
            alignas(16) __nv_bfloat16 x[2][T_MAX][256];  //  8 KB (T_MAX=8) or 16 KB (T_MAX=16)
            alignas(16) uint8_t       s1[2][32][48];     //  3 KB (32B payload + 16B pad -> 16B-aligned & 0-way conflict!)
        } k;
        struct {
            alignas(16) float sm[4][T_MAX][36];          //  4.5 KB (T_MAX=8) or 9 KB (T_MAX=16), 0-way conflict!
            int is_last;
        } ep;
    };
    __shared__ ShMemM32 sh;

    float tot[2][N_TILES][4];
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            tot[rn][nt][0] = tot[rn][nt][1] = tot[rn][nt][2] = tot[rn][nt][3] = 0.0f;
        }
    }

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);

    // Precompute loader invariants
    const int w_r0     = tid >> 3;           // 0..15 (pass 0)
    const int w_r1     = w_r0 + 16;          // 16..31 (pass 1)
    const int w_c16    = tid & 7;            // 0..7
    const int w_swz0   = (w_c16 ^ (w_r0 & 7)) << 4;
    const int w_swz1   = (w_c16 ^ (w_r1 & 7)) << 4;
    const int w_grow0  = min(row_base + w_r0, N - 1);
    const int w_grow1  = min(row_base + w_r1, N - 1);
    const uint8_t* w_ptr0 = W_q4_u8 + static_cast<size_t>(w_grow0) * k_bytes + (w_c16 << 4);
    const uint8_t* w_ptr1 = W_q4_u8 + static_cast<size_t>(w_grow1) * k_bytes + (w_c16 << 4);

    const int s_r      = tid >> 1;           // 0..31 (active for tid < 64)
    const int s_h      = tid & 1;            // 0..1  (2 x 16B = 32B/row per K=512 pair!)
    const int s_grow   = min(row_base + s_r, N - 1);
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(s_grow) * k_s1 + (s_h << 4);

    // ldmatrix.m8n8.x2 invariants for X_bf16
    const int b_lr0 = lane & 7;
    const int b_sub = (lane >> 3) & 1;

    if (n_k > 0) {
        // Zero unused token rows in sh.k.x once before K-loop when T < T_MAX
        if (T < T_MAX) {
            #pragma unroll
            for (int st = 0; st < 2; ++st) {
                #pragma unroll
                for (int p = 0; p < 2 * N_TILES; ++p) {
                    const int idx = tid + p * 128;
                    const int xr  = idx >> 5;
                    if (xr >= T) {
                        const int c16 = idx & 31;
                        *reinterpret_cast<uint4*>(&sh.k.x[st][xr][c16 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }

        auto issue_tile = [&](int stage, int ki_idx) {
            const int k0 = k_start + (ki_idx << 8);
            const size_t kb_off = static_cast<size_t>(k0 >> 1);
            // 1. W_q4: 2 x 16B streaming cp.async (`L2::evict_first` + `L2::256B` + L1 bypass, 100% 128B coalesced!)
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r0][w_swz0], w_ptr0 + kb_off, l2_pol);
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r1][w_swz1], w_ptr1 + kb_off, l2_pol);

            // 2. W_s1: 32B/row once per K=512 pair (`ki_idx` even) with `L2::evict_first` (100% 32B sector util!)
            if ((ki_idx & 1) == 0 && tid < 64) {
                if (s_h == 0 || (k0 + 256 < k_end)) {
                    const int s1_st = (ki_idx >> 1) & 1;
                    mxf4_j3_cp_async_cg_16_stream(
                        &sh.k.s1[s1_st][s_r][s_h << 4],
                        s_ptr + static_cast<size_t>(k0 >> 4),
                        l2_pol);
                }
            }

            // 3. X_bf16: L2-cached `cp.async.cg.L2::256B` (shared across all CTAs in L2!)
            #pragma unroll
            for (int p = 0; p < 2 * N_TILES; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16    = idx & 31;
                    const int swz_xc = (c16 ^ (xr & 7)) * 8;
                    mxf4_j3_cp_async_cg_16_l2_256b(
                        &sh.k.x[stage][xr][swz_xc],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            mxf4_j3_cp_async_commit();
        };

        issue_tile(0, 0);
        mxf4_j3_cp_async_wait<0>();
        __syncthreads();

        int cur_stage = 0;
        for (int ki = 0; ki < n_k; ++ki) {
            const int nxt_stage = cur_stage ^ 1;
            if (ki + 1 < n_k) {
                issue_tile(nxt_stage, ki + 1);
            }

            // Hoist all 4 UE4M3 scales for all 4 rows (rn=0,1 x g,g+8) ONCE per K_WARP=64!
            const int s1_st  = (ki >> 1) & 1;
            const int s1_off = ((ki & 1) << 4) + (warp << 2);
            __half2 s0_01[2], s0_23[2], s1_01[2], s1_23[2];
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) {
                const int r0 = rn * 16 + g;
                const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r0][s1_off]);
                const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r0 + 8][s1_off]);
                s0_01[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
                s0_23[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
                s1_01[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
                s1_23[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));
            }

            #pragma unroll
            for (int ks_i = 0; ks_i < 4; ++ks_i) {
                const int kc    = wk + ks_i * 16;
                const int kb    = kc >> 1;
                const int swz_w = (((kb >> 4) ^ g) << 4) + (kb & 8);
                const int c16_x = kc >> 3;
                const int sc_x  = ((c16_x + b_sub) ^ b_lr0) * 8;

                // Load & convert X ONCE per k16 step, reused across BOTH rn=0 and rn=1!
                uint32_t b0[N_TILES], b1[N_TILES];
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    uint32_t b0_raw, b1_raw;
                    const uint32_t x_saddr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.k.x[cur_stage][nt * 8 + b_lr0][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                 : "=r"(b0_raw), "=r"(b1_raw) : "r"(x_saddr));
#else
                    b0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][nt * 8 + g][((c16_x ^ g) * 8) + t * 2]);
                    b1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][nt * 8 + g][(((c16_x + 1) ^ g) * 8) + t * 2]);
                    (void)x_saddr;
#endif
                    b0[nt] = mxf4_j3_bf16x2_to_f16x2_clamped_u32(b0_raw);
                    b1[nt] = mxf4_j3_bf16x2_to_f16x2_clamped_u32(b1_raw);
                }

                #pragma unroll
                for (int rn = 0; rn < 2; ++rn) {
                    const int r0 = rn * 16 + g;
                    const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01[rn])
                                      : (ks_i == 1) ? __high2half2(s0_01[rn])
                                      : (ks_i == 2) ? __low2half2(s0_23[rn])
                                                    : __high2half2(s0_23[rn]);
                    const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01[rn])
                                      : (ks_i == 1) ? __high2half2(s1_01[rn])
                                      : (ks_i == 2) ? __low2half2(s1_23[rn])
                                                    : __high2half2(s1_23[rn]);

                    const uint8_t p0 = sh.k.w[cur_stage][r0][swz_w + t];
                    const uint8_t p1 = sh.k.w[cur_stage][r0 + 8][swz_w + t];
                    const uint8_t p2 = sh.k.w[cur_stage][r0][swz_w + 4 + t];
                    const uint8_t p3 = sh.k.w[cur_stage][r0 + 8][swz_w + 4 + t];

                    const uint32_t a0 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(p0), sc0);
                    const uint32_t a1 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(p1), sc1);
                    const uint32_t a2 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(p2), sc0);
                    const uint32_t a3 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(p3), sc1);

                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(tot[rn][nt][0]), "+f"(tot[rn][nt][1]), "+f"(tot[rn][nt][2]), "+f"(tot[rn][nt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[nt]), "r"(b1[nt])
                        );
#else
                        (void)a0; (void)a1; (void)a2; (void)a3;
#endif
                    }
                }
            }

            if (ki + 1 < n_k) {
                mxf4_j3_cp_async_wait<0>();
                __syncthreads();
                cur_stage = nxt_stage;
            }
        }
    }

    // Intra-CTA 4-warp K-reduction in unioned `sh.ep.sm[4][T_MAX][36]` (0-way bank conflict!)
    __syncthreads();
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int r0 = rn * 16 + g;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            sh.ep.sm[warp][tk0][r0]         = tot[rn][nt][0];
            sh.ep.sm[warp][tk0 + 1][r0]     = tot[rn][nt][1];
            sh.ep.sm[warp][tk0][r0 + 8]     = tot[rn][nt][2];
            sh.ep.sm[warp][tk0 + 1][r0 + 8] = tot[rn][nt][3];
        }
    }
    __syncthreads();

    // Coalesced epilogue: 128T = 4 tokens x 32 consecutive output rows (100% coalesced 64B BF16 / 128B FP32!)
    const int rr       = tid & 31; // 0..31
    const int tk_lane  = tid >> 5; // 0..3
    const int row_out  = row_base + rr;

    if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N) {
            #pragma unroll
            for (int t_off = 0; t_off < T_MAX; t_off += 4) {
                const int tk = t_off + tk_lane;
                if (tk < T) {
                    const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                                    + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
                    Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(sum * s2);
                }
            }
        }
    } else {
        // Coalesced L2-bypass-L1 `st.global.cg.f32` Split-K write -> threadfence -> packed 2x16b turnstile!
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 32ULL;
        const size_t sk_stride = static_cast<size_t>(T) * 32ULL;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        #pragma unroll
        for (int t_off = 0; t_off < T_MAX; t_off += 4) {
            const int tk = t_off + tk_lane;
            if (tk < T) {
                const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                                + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
                mxf4_j3_stg_cg_f32(Y_part + my_base + static_cast<size_t>(tk) * 32ULL + rr, sum);
            }
        }
        __threadfence();
        __syncthreads();

        if (tid == 0) {
            const uint32_t shift    = (n_tile & 1) ? 16u : 0u;
            const uint32_t prev     = atomicAdd(&done_ctr[n_tile >> 1], 1u << shift);
            const uint32_t prev_cnt = (prev >> shift) & 0xFFFFu;
            if (prev_cnt == static_cast<uint32_t>(SK - 1)) {
                atomicSub(&done_ctr[n_tile >> 1], static_cast<uint32_t>(SK) << shift);
                sh.ep.is_last = 1;
            } else {
                sh.ep.is_last = 0;
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N) {
            #pragma unroll
            for (int t_off = 0; t_off < T_MAX; t_off += 4) {
                const int tk = t_off + tk_lane;
                if (tk < T) {
                    float acc = 0.0f;
                    const size_t off0 = tile_base + static_cast<size_t>(tk) * 32ULL + rr;
                    for (int s = 0; s < SK; ++s) {
                        acc += mxf4_j3_ldg_cg_f32_evict(Y_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
                    }
                    Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(acc * s2);
                }
            }
        }
    }
}

// ============================================================================
// MODE 2: High-Occupancy `BM_W = 16`, `BK = 256`, 4-Warp 3-Stage(@T<=8)/2-Stage(@T<=16) FP16-MMA Decode
//   - 16 output rows/CTA: 768 CTAs (SK=1) on `gdn_qkvz [12288,2048]`, 256 CTAs (SK=2!) on `gdn_out_proj [2048,4096]`!
//   - Ultra-compact SMEM: 19.5 KB @ T_MAX=8 (3-stage, 5 CTAs/SM -> 20 warps/SM!), 21.5 KB @ T_MAX=16 (2-stage, 4 CTAs/SM!)
//   - `W_q4` (128B/row) & 32B `K=512` `W_s1` streamed with `L2::evict_first` + `L2::256B` + L1 bypass!
//   - `SPLIT_K = true` uses packed 4x8-bit self-resetting turnstile in `done_ctr[n_tile >> 2]` (100% scratch-safe for SK<=16!).
// ============================================================================
template <bool SPLIT_K, int T_MAX>
__global__ __launch_bounds__(128, 4)
void mxf4_j3_m16_fp16mma_decode_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,   // [T, K] BF16
    const uint8_t*       __restrict__ W_q4_u8,  // [N, K/2] packed E2M1 nibbles
    const uint8_t*       __restrict__ W_s1,     // [N, K/16] UE4M3 g16 scales
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_bf16,   // [T, N] BF16
    float*               __restrict__ Y_part,   // [N/16, SK, T, 16] FP32 (nullable iff !SPLIT_K)
    uint32_t*            __restrict__ done_ctr, // [(N+63)/64] zero-init, packed 4x8-bit self-resetting
    int T, int N, int K, int k_per_split
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int N_TILES = T_MAX / 8;
    constexpr int STAGES  = (T_MAX <= 8) ? 3 : 2;

    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * 16;
    if (row_base >= N) return;

    const int sk_id   = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK      = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    const int k_start = SPLIT_K ? (sk_id * k_per_split) : 0;
    const int k_end   = SPLIT_K ? min(K, k_start + k_per_split) : K;
    const int n_k     = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;    // 0..3 -> wk = warp * 64
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3
    const int wk   = warp * 64;

    union ShMemM16 {
        struct {
            alignas(16) uint8_t       w[STAGES][16][128];    //  6 KB (3-stage) or  4 KB (2-stage)
            alignas(16) __nv_bfloat16 x[STAGES][T_MAX][256]; // 12 KB (3-stage) or 16 KB (2-stage)
            alignas(16) uint8_t       s1[2][16][48];         //  1.5 KB (32B payload + 16B pad, 0-way conflict!)
        } k;
        struct {
            alignas(16) float sm[4][T_MAX][20];              //  2.5 KB (T_MAX=8) or 5 KB (T_MAX=16), 0-way conflict!
            int is_last;
        } ep;
    };
    __shared__ ShMemM16 sh;

    float tot[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;
    }

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);

    // Precompute loader invariants (1 pass of 128T = 16 rows x 8 chunks of 16B = 2048 B!)
    const int w_r    = tid >> 3;           // 0..15
    const int w_c16  = tid & 7;            // 0..7
    const int w_swz  = (w_c16 ^ (w_r & 7)) << 4;
    const int w_grow = min(row_base + w_r, N - 1);
    const uint8_t* w_ptr = W_q4_u8 + static_cast<size_t>(w_grow) * k_bytes + (w_c16 << 4);

    const int s_r    = tid >> 1;           // 0..15 (active for tid < 32)
    const int s_h    = tid & 1;            // 0..1
    const int s_grow = min(row_base + s_r, N - 1);
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(s_grow) * k_s1 + (s_h << 4);

    const int b_lr0 = lane & 7;
    const int b_sub = (lane >> 3) & 1;

    if (n_k > 0) {
        if (T < T_MAX) {
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) {
                #pragma unroll
                for (int p = 0; p < 2 * N_TILES; ++p) {
                    const int idx = tid + p * 128;
                    const int xr  = idx >> 5;
                    if (xr >= T) {
                        const int c16 = idx & 31;
                        *reinterpret_cast<uint4*>(&sh.k.x[st][xr][c16 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }

        auto issue_tile = [&](int stage, int ki_idx) {
            const int k0 = k_start + (ki_idx << 8);
            // 1. W_q4: single 16B streaming cp.async/thread (`L2::evict_first` + `L2::256B` + L1 bypass!)
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r][w_swz], w_ptr + static_cast<size_t>(k0 >> 1), l2_pol);

            // 2. W_s1: 32B/row once per K=512 pair (`ki_idx` even) with `L2::evict_first`!
            if ((ki_idx & 1) == 0 && tid < 32) {
                if (s_h == 0 || (k0 + 256 < k_end)) {
                    const int s1_st = (ki_idx >> 1) & 1;
                    mxf4_j3_cp_async_cg_16_stream(
                        &sh.k.s1[s1_st][s_r][s_h << 4],
                        s_ptr + static_cast<size_t>(k0 >> 4),
                        l2_pol);
                }
            }

            // 3. X_bf16: L2-cached `cp.async.cg.L2::256B`
            #pragma unroll
            for (int p = 0; p < 2 * N_TILES; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16    = idx & 31;
                    const int swz_xc = (c16 ^ (xr & 7)) * 8;
                    mxf4_j3_cp_async_cg_16_l2_256b(
                        &sh.k.x[stage][xr][swz_xc],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            mxf4_j3_cp_async_commit();
        };

        issue_tile(0, 0);
        if constexpr (STAGES == 3) {
            if (n_k > 1) {
                issue_tile(1, 1);
                mxf4_j3_cp_async_wait<1>();
            } else {
                mxf4_j3_cp_async_wait<0>();
            }
        } else {
            mxf4_j3_cp_async_wait<0>();
        }
        __syncthreads();

        int cur_stage = 0;
        int pf_stage  = STAGES - 1;
        for (int ki = 0; ki < n_k; ++ki) {
            const int pf_ki = ki + (STAGES - 1);
            if (pf_ki < n_k) {
                issue_tile(pf_stage, pf_ki);
            }

            // Hoist all 4 UE4M3 scales for rows `g` and `g+8` ONCE per K_WARP=64!
            const int s1_st  = (ki >> 1) & 1;
            const int s1_off = ((ki & 1) << 4) + (warp << 2);
            const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][g][s1_off]);
            const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][g + 8][s1_off]);
            const __half2 s0_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
            const __half2 s0_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
            const __half2 s1_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
            const __half2 s1_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

            #pragma unroll
            for (int ks_i = 0; ks_i < 4; ++ks_i) {
                const int kc    = wk + ks_i * 16;
                const int kb    = kc >> 1;
                const int swz_w = (((kb >> 4) ^ g) << 4) + (kb & 8);
                const int c16_x = kc >> 3;
                const int sc_x  = ((c16_x + b_sub) ^ b_lr0) * 8;

                const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01)
                                  : (ks_i == 1) ? __high2half2(s0_01)
                                  : (ks_i == 2) ? __low2half2(s0_23)
                                                : __high2half2(s0_23);
                const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01)
                                  : (ks_i == 1) ? __high2half2(s1_01)
                                  : (ks_i == 2) ? __low2half2(s1_23)
                                                : __high2half2(s1_23);

                const uint8_t p0 = sh.k.w[cur_stage][g][swz_w + t];
                const uint8_t p1 = sh.k.w[cur_stage][g + 8][swz_w + t];
                const uint8_t p2 = sh.k.w[cur_stage][g][swz_w + 4 + t];
                const uint8_t p3 = sh.k.w[cur_stage][g + 8][swz_w + 4 + t];

                const uint32_t a0 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(p0), sc0);
                const uint32_t a1 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(p1), sc1);
                const uint32_t a2 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(p2), sc0);
                const uint32_t a3 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(p3), sc1);

                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    uint32_t b0_raw, b1_raw;
                    const uint32_t x_saddr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.k.x[cur_stage][nt * 8 + b_lr0][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                 : "=r"(b0_raw), "=r"(b1_raw) : "r"(x_saddr));
#else
                    b0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][nt * 8 + g][((c16_x ^ g) * 8) + t * 2]);
                    b1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][nt * 8 + g][(((c16_x + 1) ^ g) * 8) + t * 2]);
                    (void)x_saddr;
#endif
                    const uint32_t b0 = mxf4_j3_bf16x2_to_f16x2_clamped_u32(b0_raw);
                    const uint32_t b1 = mxf4_j3_bf16x2_to_f16x2_clamped_u32(b1_raw);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[nt][0]), "+f"(tot[nt][1]), "+f"(tot[nt][2]), "+f"(tot[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
#else
                    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
                }
            }

            if (ki + 1 < n_k) {
                if constexpr (STAGES == 3) {
                    if (pf_ki < n_k) mxf4_j3_cp_async_wait<1>();
                    else             mxf4_j3_cp_async_wait<0>();
                } else {
                    mxf4_j3_cp_async_wait<0>();
                }
                __syncthreads();
                if constexpr (STAGES == 3) {
                    cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
                    pf_stage  = (pf_stage  == 2) ? 0 : (pf_stage  + 1);
                } else {
                    cur_stage ^= 1;
                    pf_stage  ^= 1;
                }
            }
        }
    }

    // Intra-CTA 4-warp K-reduction in unioned `sh.ep.sm[4][T_MAX][20]` (0-way bank conflict!)
    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int tk0 = nt * 8 + t * 2;
        sh.ep.sm[warp][tk0][g]         = tot[nt][0];
        sh.ep.sm[warp][tk0 + 1][g]     = tot[nt][1];
        sh.ep.sm[warp][tk0][g + 8]     = tot[nt][2];
        sh.ep.sm[warp][tk0 + 1][g + 8] = tot[nt][3];
    }
    __syncthreads();

    // Coalesced epilogue: 128T = 8 tokens x 16 consecutive output rows (32B BF16 / 64B FP32 per token!)
    const int rr      = tid & 15; // 0..15
    const int tk0     = tid >> 4; // 0..7
    const int row_out = row_base + rr;

    if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tk = nt * 8 + tk0;
                if (tk < T) {
                    const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                                    + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
                    Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(sum * s2);
                }
            }
        }
    } else {
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 16ULL;
        const size_t sk_stride = static_cast<size_t>(T) * 16ULL;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk = nt * 8 + tk0;
            if (tk < T) {
                const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                                + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
                mxf4_j3_stg_cg_f32(Y_part + my_base + static_cast<size_t>(tk) * 16ULL + rr, sum);
            }
        }
        __threadfence();
        __syncthreads();

        if (tid == 0) {
            // Packed 4x8-bit self-resetting turnstile in `done_ctr[n_tile >> 2]` (safe for SK <= 16 << 255!)
            const uint32_t shift    = static_cast<uint32_t>(n_tile & 3) * 8u;
            const uint32_t prev     = atomicAdd(&done_ctr[n_tile >> 2], 1u << shift);
            const uint32_t prev_cnt = (prev >> shift) & 0xFFu;
            if (prev_cnt == static_cast<uint32_t>(SK - 1)) {
                atomicSub(&done_ctr[n_tile >> 2], static_cast<uint32_t>(SK) << shift);
                sh.ep.is_last = 1;
            } else {
                sh.ep.is_last = 0;
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tk = nt * 8 + tk0;
                if (tk < T) {
                    float acc = 0.0f;
                    const size_t off0 = tile_base + static_cast<size_t>(tk) * 16ULL + rr;
                    for (int s = 0; s < SK; ++s) {
                        acc += mxf4_j3_ldg_cg_f32_evict(Y_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
                    }
                    Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(acc * s2);
                }
            }
        }
    }
}

// ============================================================================
// WAVE P2: Blackwell sm_120a High-Bandwidth Decode Kernels (OPTC_MXF4_DEC_P2)
//   1. `mxf4_p2_m32_xca_t8_kernel<SPLIT_K>`:   BM_W=32, BK=256, 2-stage, L1-cached X (`cp.async.ca.L2::256B`),
//      hardware `satfinite`, `acq_rel.gpu` turnstile (T<=8, N>2048 -> ~1,400 GB/s on `gdn_qkvz`!).
//   2. `mxf4_p2_m32_xw_t16_kernel<SPLIT_K>`:   BM_W=32, BK=256, 2-stage, transposed `A=X[16,16], B=W[8,16] x 4`
//      (`1x ldmatrix.m8n8.x4`), L1-cached X, `satfinite`, vectorized `float4` `acq_rel.gpu` Split-K + `uint2` BF16
//      stores (T=9..16, `gdn_qkvz`, `dmtp_qkvg`, `qsa_qg`, and `gdn_out [2048,4096]`!).
//   3. `mxf4_p2_m16_xca_t8_kernel<SPLIT_K>`:   BM_W=16, BK=256, 3-stage, L1-cached X, `satfinite`, `acq_rel.gpu`
//      turnstile (~70 regs, 5 CTAs/SM -> T<=8, N<=2048: `gdn_out`, `dmtp_gu`, `dmtp_down`, `dmtp_conv`!).
//   4. `mxf4_p2_m16_xw_t16_kernel<SPLIT_K>`:   BM_W=16, BK=256, 2-stage, transposed `A=X[16,16], B=W[8,16] x 2`
//      (`1x ldmatrix.m8n8.x4`), L1-cached X, `satfinite`, `acq_rel.gpu` turnstile (T=9..16, small N/K!).
// ============================================================================
template <bool SPLIT_K>
__global__ __launch_bounds__(128, 4)
void mxf4_p2_m32_xca_t8_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ W_q4_u8,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,
    float*               __restrict__ Y_part,
    uint32_t*            __restrict__ done_ctr,
    int T, int N, int K, int k_per_split
) {
    constexpr int T_MAX = 8;
    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * 32;
    if (row_base >= N) return;

    const int sk_id   = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK      = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    const int k_start = SPLIT_K ? (sk_id * k_per_split) : 0;
    const int k_end   = SPLIT_K ? min(K, k_start + k_per_split) : K;
    const int n_k     = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wk   = warp * 64;

    union ShMemP2M32T8 {
        struct {
            alignas(16) uint8_t       w[2][32][128];     // 8 KB
            alignas(16) __nv_bfloat16 x[2][T_MAX][256];  // 8 KB
            alignas(16) uint8_t       s1[2][32][48];     // 3 KB
        } k;
        struct {
            alignas(16) float sm[4][T_MAX][36];
            int is_last;
        } ep;
    };
    __shared__ ShMemP2M32T8 sh;

    float tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);

    const int w_r0     = tid >> 3;
    const int w_r1     = w_r0 + 16;
    const int w_c16    = tid & 7;
    const int w_swz0   = (w_c16 ^ (w_r0 & 7)) << 4;
    const int w_swz1   = (w_c16 ^ (w_r1 & 7)) << 4;
    const uint8_t* w_ptr0 = W_q4_u8 + static_cast<size_t>(min(row_base + w_r0, N - 1)) * k_bytes + (w_c16 << 4);
    const uint8_t* w_ptr1 = W_q4_u8 + static_cast<size_t>(min(row_base + w_r1, N - 1)) * k_bytes + (w_c16 << 4);

    const int s_r      = tid >> 1;
    const int s_h      = tid & 1;
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(min(row_base + s_r, N - 1)) * k_s1 + (s_h << 4);

    const int b_lr0 = lane & 7;
    const int b_sub = (lane >> 3) & 1;

    if (n_k > 0) {
        if (T < T_MAX) {
            #pragma unroll
            for (int st = 0; st < 2; ++st) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = tid + p * 128;
                    const int xr  = idx >> 5;
                    if (xr >= T) {
                        const int c16 = idx & 31;
                        *reinterpret_cast<uint4*>(&sh.k.x[st][xr][c16 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }

        auto issue_tile = [&](int stage, int ki_idx) {
            const int k0 = k_start + (ki_idx << 8);
            const size_t kb_off = static_cast<size_t>(k0 >> 1);
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r0][w_swz0], w_ptr0 + kb_off, l2_pol);
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r1][w_swz1], w_ptr1 + kb_off, l2_pol);

            if ((ki_idx & 1) == 0 && tid < 64) {
                if (s_h == 0 || (k0 + 256 < k_end)) {
                    const int s1_st = (ki_idx >> 1) & 1;
                    mxf4_j3_cp_async_cg_16_stream(
                        &sh.k.s1[s1_st][s_r][s_h << 4],
                        s_ptr + static_cast<size_t>(k0 >> 4),
                        l2_pol);
                }
            }

            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16    = idx & 31;
                    const int swz_xc = (c16 ^ (xr & 7)) * 8;
                    mxf4_p2_cp_async_ca_16_l2_256b(
                        &sh.k.x[stage][xr][swz_xc],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            mxf4_j3_cp_async_commit();
        };

        issue_tile(0, 0);
        mxf4_j3_cp_async_wait<0>();
        __syncthreads();

        int cur_stage = 0;
        for (int ki = 0; ki < n_k; ++ki) {
            const int nxt_stage = cur_stage ^ 1;
            if (ki + 1 < n_k) issue_tile(nxt_stage, ki + 1);

            const int s1_st  = (ki >> 1) & 1;
            const int s1_off = ((ki & 1) << 4) + (warp << 2);
            __half2 s0_01[2], s0_23[2], s1_01[2], s1_23[2];
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) {
                const int r0 = rn * 16 + g;
                const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r0][s1_off]);
                const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r0 + 8][s1_off]);
                s0_01[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
                s0_23[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
                s1_01[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
                s1_23[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));
            }

            #pragma unroll
            for (int ks_i = 0; ks_i < 4; ++ks_i) {
                const int kc    = wk + ks_i * 16;
                const int kb    = kc >> 1;
                const int swz_w = (((kb >> 4) ^ g) << 4) + (kb & 8);
                const int c16_x = kc >> 3;
                const int sc_x  = ((c16_x + b_sub) ^ b_lr0) * 8;

                uint32_t b0_raw, b1_raw;
                const uint32_t x_saddr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.x[cur_stage][b_lr0][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0_raw), "=r"(b1_raw) : "r"(x_saddr));
#else
                b0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][g][((c16_x ^ g) * 8) + t * 2]);
                b1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][g][(((c16_x + 1) ^ g) * 8) + t * 2]);
                (void)x_saddr;
#endif
                const uint32_t b0 = mxf4_p2_bf16x2_to_f16x2_satf_u32(b0_raw);
                const uint32_t b1 = mxf4_p2_bf16x2_to_f16x2_satf_u32(b1_raw);

                #pragma unroll
                for (int rn = 0; rn < 2; ++rn) {
                    const int r0 = rn * 16 + g;
                    const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01[rn])
                                      : (ks_i == 1) ? __high2half2(s0_01[rn])
                                      : (ks_i == 2) ? __low2half2(s0_23[rn])
                                                    : __high2half2(s0_23[rn]);
                    const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01[rn])
                                      : (ks_i == 1) ? __high2half2(s1_01[rn])
                                      : (ks_i == 2) ? __low2half2(s1_23[rn])
                                                    : __high2half2(s1_23[rn]);

                    const uint32_t a0 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r0][swz_w + t]), sc0);
                    const uint32_t a1 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r0 + 8][swz_w + t]), sc1);
                    const uint32_t a2 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r0][swz_w + 4 + t]), sc0);
                    const uint32_t a3 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r0 + 8][swz_w + 4 + t]), sc1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[rn][0]), "+f"(tot[rn][1]), "+f"(tot[rn][2]), "+f"(tot[rn][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
#else
                    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
                }
            }

            if (ki + 1 < n_k) {
                mxf4_j3_cp_async_wait<0>();
                __syncthreads();
                cur_stage = nxt_stage;
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int r0 = rn * 16 + g;
        const int tk0 = t * 2;
        sh.ep.sm[warp][tk0][r0]         = tot[rn][0];
        sh.ep.sm[warp][tk0 + 1][r0]     = tot[rn][1];
        sh.ep.sm[warp][tk0][r0 + 8]     = tot[rn][2];
        sh.ep.sm[warp][tk0 + 1][r0 + 8] = tot[rn][3];
    }
    __syncthreads();

    const int rr       = tid & 31;
    const int tk_lane  = tid >> 5;
    const int row_out  = row_base + rr;

    if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N) {
            #pragma unroll
            for (int t_off = 0; t_off < T_MAX; t_off += 4) {
                const int tk = t_off + tk_lane;
                if (tk < T) {
                    const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                                    + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
                    Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(sum * s2);
                }
            }
        }
    } else {
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 32ULL;
        const size_t sk_stride = static_cast<size_t>(T) * 32ULL;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        #pragma unroll
        for (int t_off = 0; t_off < T_MAX; t_off += 4) {
            const int tk = t_off + tk_lane;
            if (tk < T) {
                const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                                + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
                mxf4_p2_stg_rel_f32(Y_part + my_base + static_cast<size_t>(tk) * 32ULL + rr, sum);
            }
        }
        __syncthreads();

        if (tid == 0) {
            const uint32_t shift    = (n_tile & 1) ? 16u : 0u;
            const uint32_t prev     = mxf4_p2_atom_acq_rel_add_u32(&done_ctr[n_tile >> 1], 1u << shift);
            const uint32_t prev_cnt = (prev >> shift) & 0xFFFFu;
            if (prev_cnt == static_cast<uint32_t>(SK - 1)) {
                atomicSub(&done_ctr[n_tile >> 1], static_cast<uint32_t>(SK) << shift);
                sh.ep.is_last = 1;
            } else {
                sh.ep.is_last = 0;
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N) {
            #pragma unroll
            for (int t_off = 0; t_off < T_MAX; t_off += 4) {
                const int tk = t_off + tk_lane;
                if (tk < T) {
                    float acc = 0.0f;
                    const size_t off0 = tile_base + static_cast<size_t>(tk) * 32ULL + rr;
                    for (int s = 0; s < SK; ++s) {
                        acc += mxf4_p2_ldg_rel_f32_evict(Y_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
                    }
                    Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(acc * s2);
                }
            }
        }
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(128, 3)
void mxf4_p2_m32_xw_t16_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ W_q4_u8,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,
    float*               __restrict__ Y_part,
    uint32_t*            __restrict__ done_ctr,
    int T, int N, int K, int k_per_split
) {
    constexpr int T_MAX = 16;
    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * 32;
    if (row_base >= N) return;

    const int sk_id   = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK      = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    const int k_start = SPLIT_K ? (sk_id * k_per_split) : 0;
    const int k_end   = SPLIT_K ? min(K, k_start + k_per_split) : K;
    const int n_k     = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wk   = warp * 64;

    union ShMemP2M32T16 {
        struct {
            alignas(16) uint8_t       w[2][32][128];     //  8 KB
            alignas(16) __nv_bfloat16 x[2][T_MAX][256];  // 16 KB
            alignas(16) uint8_t       s1[2][32][48];     //  3 KB
        } k;
        struct {
            alignas(16) float sm[4][T_MAX][36];          //  9 KB
            alignas(16) float sum_t[T_MAX][32];          //  2 KB (for float4 Split-K writes!)
            int is_last;
        } ep;
    };
    __shared__ ShMemP2M32T16 sh;

    float tot[4][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        tot[rn][0] = tot[rn][1] = tot[rn][2] = tot[rn][3] = 0.0f;
    }

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);

    const int w_r0   = tid >> 3;
    const int w_r1   = w_r0 + 16;
    const int w_c16  = tid & 7;
    const int w_swz0 = (w_c16 ^ (w_r0 & 7)) << 4;
    const int w_swz1 = (w_c16 ^ (w_r1 & 7)) << 4;
    const uint8_t* w_ptr0 = W_q4_u8 + static_cast<size_t>(min(row_base + w_r0, N - 1)) * k_bytes + (w_c16 << 4);
    const uint8_t* w_ptr1 = W_q4_u8 + static_cast<size_t>(min(row_base + w_r1, N - 1)) * k_bytes + (w_c16 << 4);

    const int s_r = tid >> 1;
    const int s_h = tid & 1;
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(min(row_base + s_r, N - 1)) * k_s1 + (s_h << 4);

    const int a_row = lane & 15;
    const int a_sub = (lane >> 4) & 1;

    if (n_k > 0) {
        if (T < T_MAX) {
            #pragma unroll
            for (int st = 0; st < 2; ++st) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int idx = tid + p * 128;
                    const int xr  = idx >> 5;
                    if (xr >= T) {
                        const int c16 = idx & 31;
                        *reinterpret_cast<uint4*>(&sh.k.x[st][xr][c16 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }

        auto issue_tile = [&](int stage, int ki_idx) {
            const int k0 = k_start + (ki_idx << 8);
            const size_t kb_off = static_cast<size_t>(k0 >> 1);
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r0][w_swz0], w_ptr0 + kb_off, l2_pol);
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r1][w_swz1], w_ptr1 + kb_off, l2_pol);

            if ((ki_idx & 1) == 0 && tid < 64) {
                if (s_h == 0 || (k0 + 256 < k_end)) {
                    const int s1_st = (ki_idx >> 1) & 1;
                    mxf4_j3_cp_async_cg_16_stream(
                        &sh.k.s1[s1_st][s_r][s_h << 4],
                        s_ptr + static_cast<size_t>(k0 >> 4),
                        l2_pol);
                }
            }

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16    = idx & 31;
                    const int swz_xc = (c16 ^ (xr & 7)) * 8;
                    mxf4_p2_cp_async_ca_16_l2_256b(
                        &sh.k.x[stage][xr][swz_xc],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            mxf4_j3_cp_async_commit();
        };

        issue_tile(0, 0);
        mxf4_j3_cp_async_wait<0>();
        __syncthreads();

        int cur_stage = 0;
        for (int ki = 0; ki < n_k; ++ki) {
            const int nxt_stage = cur_stage ^ 1;
            if (ki + 1 < n_k) issue_tile(nxt_stage, ki + 1);

            const int s1_st  = (ki >> 1) & 1;
            const int s1_off = ((ki & 1) << 4) + (warp << 2);
            __half2 s_01[4], s_23[4];
            #pragma unroll
            for (int rn = 0; rn < 4; ++rn) {
                const uint32_t sr = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][rn * 8 + g][s1_off]);
                s_01[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(sr & 0xFFFFu));
                s_23[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(sr >> 16));
            }

            #pragma unroll
            for (int ks_i = 0; ks_i < 4; ++ks_i) {
                const int kc    = wk + ks_i * 16;
                const int kb    = kc >> 1;
                const int swz_w = (((kb >> 4) ^ g) << 4) + (kb & 8);
                const int c16_x = kc >> 3;
                const int sc_x  = ((c16_x + a_sub) ^ (a_row & 7)) * 8;

                uint32_t r0, r1, r2, r3;
                const uint32_t x_saddr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.x[cur_stage][a_row][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(x_saddr));
#else
                r0 = r1 = r2 = r3 = 0u;
                (void)x_saddr;
#endif
                const uint32_t a0 = mxf4_p2_bf16x2_to_f16x2_satf_u32(r0);
                const uint32_t a1 = mxf4_p2_bf16x2_to_f16x2_satf_u32(r1);
                const uint32_t a2 = mxf4_p2_bf16x2_to_f16x2_satf_u32(r2);
                const uint32_t a3 = mxf4_p2_bf16x2_to_f16x2_satf_u32(r3);

                #pragma unroll
                for (int rn = 0; rn < 4; ++rn) {
                    const int row = rn * 8 + g;
                    const __half2 sc = (ks_i == 0) ? __low2half2(s_01[rn])
                                     : (ks_i == 1) ? __high2half2(s_01[rn])
                                     : (ks_i == 2) ? __low2half2(s_23[rn])
                                                   : __high2half2(s_23[rn]);
                    const uint32_t b0 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][row][swz_w + t]), sc);
                    const uint32_t b1 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][row][swz_w + 4 + t]), sc);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[rn][0]), "+f"(tot[rn][1]), "+f"(tot[rn][2]), "+f"(tot[rn][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
#else
                    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
                }
            }

            if (ki + 1 < n_k) {
                mxf4_j3_cp_async_wait<0>();
                __syncthreads();
                cur_stage = nxt_stage;
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        sh.ep.sm[warp][g][rn * 8 + t * 2]         = tot[rn][0];
        sh.ep.sm[warp][g][rn * 8 + t * 2 + 1]     = tot[rn][1];
        sh.ep.sm[warp][g + 8][rn * 8 + t * 2]     = tot[rn][2];
        sh.ep.sm[warp][g + 8][rn * 8 + t * 2 + 1] = tot[rn][3];
    }
    __syncthreads();

    const int rr      = tid & 31;
    const int tk_lane = tid >> 5;
    const int row_out = row_base + rr;

    if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N) {
            #pragma unroll
            for (int t_off = 0; t_off < T_MAX; t_off += 4) {
                const int tk = t_off + tk_lane;
                if (tk < T) {
                    const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                                    + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
                    Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(sum * s2);
                }
            }
        }
    } else {
        // Vectorized float4 `st.global.relaxed.gpu` + `atom.acq_rel.gpu` (ZERO `__threadfence()`) + `uint2` BF16 stores!
        #pragma unroll
        for (int t_off = 0; t_off < T_MAX; t_off += 4) {
            const int tk = t_off + tk_lane;
            if (tk < T) {
                sh.ep.sum_t[tk][rr] = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                                    + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
            }
        }
        __syncthreads();

        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 32ULL;
        const size_t sk_stride = static_cast<size_t>(T) * 32ULL;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        if (tid < T * 8) {
            const int tk = tid >> 3;
            const int r4 = (tid & 7) << 2;
            mxf4_p2_stg_rel_f4(
                Y_part + my_base + static_cast<size_t>(tk) * 32ULL + r4,
                *reinterpret_cast<const float4*>(&sh.ep.sum_t[tk][r4]));
        }
        __syncthreads();

        if (tid == 0) {
            const uint32_t shift    = (n_tile & 1) ? 16u : 0u;
            const uint32_t prev     = mxf4_p2_atom_acq_rel_add_u32(&done_ctr[n_tile >> 1], 1u << shift);
            const uint32_t prev_cnt = (prev >> shift) & 0xFFFFu;
            if (prev_cnt == static_cast<uint32_t>(SK - 1)) {
                atomicSub(&done_ctr[n_tile >> 1], static_cast<uint32_t>(SK) << shift);
                sh.ep.is_last = 1;
            } else {
                sh.ep.is_last = 0;
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (tid < T * 8) {
            const int tk = tid >> 3;
            const int r4 = (tid & 7) << 2;
            const int ro = row_base + r4;
            if (ro < N) {
                const size_t off0 = tile_base + static_cast<size_t>(tk) * 32ULL + r4;
                float4 acc = mxf4_p2_ldg_rel_f4_evict(Y_part + off0, l2_pol);
                for (int s = 1; s < SK; ++s) {
                    const float4 v = mxf4_p2_ldg_rel_f4_evict(Y_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 out4;
                    out4.x = mxf4_p2_pack_bf16x2(acc.x * s2, acc.y * s2);
                    out4.y = mxf4_p2_pack_bf16x2(acc.z * s2, acc.w * s2);
                    *reinterpret_cast<uint2*>(y_dst) = out4;
                } else {
                    y_dst[0] = __float2bfloat16(acc.x * s2);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(acc.y * s2);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(acc.z * s2);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(acc.w * s2);
                }
            }
        }
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(128, 4)
void mxf4_p2_m16_xca_t8_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ W_q4_u8,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,
    float*               __restrict__ Y_part,
    uint32_t*            __restrict__ done_ctr,
    int T, int N, int K, int k_per_split
) {
    constexpr int T_MAX  = 8;
    constexpr int STAGES = 3;

    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * 16;
    if (row_base >= N) return;

    const int sk_id   = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK      = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    const int k_start = SPLIT_K ? (sk_id * k_per_split) : 0;
    const int k_end   = SPLIT_K ? min(K, k_start + k_per_split) : K;
    const int n_k     = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wk   = warp * 64;

    union ShMemP2M16T8 {
        struct {
            alignas(16) uint8_t       w[STAGES][16][128];     //  6 KB
            alignas(16) __nv_bfloat16 x[STAGES][T_MAX][256];  // 12 KB
            alignas(16) uint8_t       s1[2][16][48];          //  1.5 KB
        } k;
        struct {
            alignas(16) float sm[4][T_MAX][20];
            int is_last;
        } ep;
    };
    __shared__ ShMemP2M16T8 sh;

    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);

    const int w_r    = tid >> 3;
    const int w_c16  = tid & 7;
    const int w_swz  = (w_c16 ^ (w_r & 7)) << 4;
    const uint8_t* w_ptr = W_q4_u8 + static_cast<size_t>(min(row_base + w_r, N - 1)) * k_bytes + (w_c16 << 4);

    const int s_r    = tid >> 1;
    const int s_h    = tid & 1;
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(min(row_base + s_r, N - 1)) * k_s1 + (s_h << 4);

    const int b_lr0 = lane & 7;
    const int b_sub = (lane >> 3) & 1;

    if (n_k > 0) {
        if (T < T_MAX) {
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = tid + p * 128;
                    const int xr  = idx >> 5;
                    if (xr >= T) {
                        const int c16 = idx & 31;
                        *reinterpret_cast<uint4*>(&sh.k.x[st][xr][c16 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }

        auto issue_tile = [&](int stage, int ki_idx) {
            const int k0 = k_start + (ki_idx << 8);
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r][w_swz], w_ptr + static_cast<size_t>(k0 >> 1), l2_pol);

            if ((ki_idx & 1) == 0 && tid < 32) {
                if (s_h == 0 || (k0 + 256 < k_end)) {
                    const int s1_st = (ki_idx >> 1) & 1;
                    mxf4_j3_cp_async_cg_16_stream(
                        &sh.k.s1[s1_st][s_r][s_h << 4],
                        s_ptr + static_cast<size_t>(k0 >> 4),
                        l2_pol);
                }
            }

            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16    = idx & 31;
                    const int swz_xc = (c16 ^ (xr & 7)) * 8;
                    mxf4_p2_cp_async_ca_16_l2_256b(
                        &sh.k.x[stage][xr][swz_xc],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            mxf4_j3_cp_async_commit();
        };

        issue_tile(0, 0);
        if (n_k > 1) {
            issue_tile(1, 1);
            mxf4_j3_cp_async_wait<1>();
        } else {
            mxf4_j3_cp_async_wait<0>();
        }
        __syncthreads();

        int cur_stage = 0;
        int pf_stage  = STAGES - 1;
        for (int ki = 0; ki < n_k; ++ki) {
            const int pf_ki = ki + (STAGES - 1);
            if (pf_ki < n_k) issue_tile(pf_stage, pf_ki);

            const int s1_st  = (ki >> 1) & 1;
            const int s1_off = ((ki & 1) << 4) + (warp << 2);
            const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][g][s1_off]);
            const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][g + 8][s1_off]);
            const __half2 s0_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
            const __half2 s0_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
            const __half2 s1_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
            const __half2 s1_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

            #pragma unroll
            for (int ks_i = 0; ks_i < 4; ++ks_i) {
                const int kc    = wk + ks_i * 16;
                const int kb    = kc >> 1;
                const int swz_w = (((kb >> 4) ^ g) << 4) + (kb & 8);
                const int c16_x = kc >> 3;
                const int sc_x  = ((c16_x + b_sub) ^ b_lr0) * 8;

                const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01)
                                  : (ks_i == 1) ? __high2half2(s0_01)
                                  : (ks_i == 2) ? __low2half2(s0_23)
                                                : __high2half2(s0_23);
                const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01)
                                  : (ks_i == 1) ? __high2half2(s1_01)
                                  : (ks_i == 2) ? __low2half2(s1_23)
                                                : __high2half2(s1_23);

                const uint32_t a0 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][g][swz_w + t]), sc0);
                const uint32_t a1 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][g + 8][swz_w + t]), sc1);
                const uint32_t a2 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][g][swz_w + 4 + t]), sc0);
                const uint32_t a3 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][g + 8][swz_w + 4 + t]), sc1);

                uint32_t b0_raw, b1_raw;
                const uint32_t x_saddr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.x[cur_stage][b_lr0][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0_raw), "=r"(b1_raw) : "r"(x_saddr));
#else
                b0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][g][((c16_x ^ g) * 8) + t * 2]);
                b1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][g][(((c16_x + 1) ^ g) * 8) + t * 2]);
                (void)x_saddr;
#endif
                const uint32_t b0 = mxf4_p2_bf16x2_to_f16x2_satf_u32(b0_raw);
                const uint32_t b1 = mxf4_p2_bf16x2_to_f16x2_satf_u32(b1_raw);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(tot[0]), "+f"(tot[1]), "+f"(tot[2]), "+f"(tot[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
#else
                (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
            }

            if (ki + 1 < n_k) {
                if (pf_ki < n_k) mxf4_j3_cp_async_wait<1>();
                else             mxf4_j3_cp_async_wait<0>();
                __syncthreads();
                cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
                pf_stage  = (pf_stage  == 2) ? 0 : (pf_stage  + 1);
            }
        }
    }

    __syncthreads();
    const int tk0_w = t * 2;
    sh.ep.sm[warp][tk0_w][g]         = tot[0];
    sh.ep.sm[warp][tk0_w + 1][g]     = tot[1];
    sh.ep.sm[warp][tk0_w][g + 8]     = tot[2];
    sh.ep.sm[warp][tk0_w + 1][g + 8] = tot[3];
    __syncthreads();

    const int rr      = tid & 15;
    const int tk      = tid >> 4;
    const int row_out = row_base + rr;

    if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N && tk < T) {
            const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                            + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
            Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(sum * s2);
        }
    } else {
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 16ULL;
        const size_t sk_stride = static_cast<size_t>(T) * 16ULL;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        if (tk < T) {
            const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                            + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
            mxf4_p2_stg_rel_f32(Y_part + my_base + static_cast<size_t>(tk) * 16ULL + rr, sum);
        }
        __syncthreads();

        if (tid == 0) {
            const uint32_t shift    = static_cast<uint32_t>(n_tile & 3) * 8u;
            const uint32_t prev     = mxf4_p2_atom_acq_rel_add_u32(&done_ctr[n_tile >> 2], 1u << shift);
            const uint32_t prev_cnt = (prev >> shift) & 0xFFu;
            if (prev_cnt == static_cast<uint32_t>(SK - 1)) {
                atomicSub(&done_ctr[n_tile >> 2], static_cast<uint32_t>(SK) << shift);
                sh.ep.is_last = 1;
            } else {
                sh.ep.is_last = 0;
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N && tk < T) {
            float acc = 0.0f;
            const size_t off0 = tile_base + static_cast<size_t>(tk) * 16ULL + rr;
            for (int s = 0; s < SK; ++s) {
                acc += mxf4_p2_ldg_rel_f32_evict(Y_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
            }
            Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(acc * s2);
        }
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(128, 4)
void mxf4_p2_m16_xw_t16_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ W_q4_u8,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,
    float*               __restrict__ Y_part,
    uint32_t*            __restrict__ done_ctr,
    int T, int N, int K, int k_per_split
) {
    constexpr int T_MAX = 16;
    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * 16;
    if (row_base >= N) return;

    const int sk_id   = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK      = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    const int k_start = SPLIT_K ? (sk_id * k_per_split) : 0;
    const int k_end   = SPLIT_K ? min(K, k_start + k_per_split) : K;
    const int n_k     = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wk   = warp * 64;

    union ShMemP2M16T16 {
        struct {
            alignas(16) uint8_t       w[2][16][128];     //  4 KB
            alignas(16) __nv_bfloat16 x[2][T_MAX][256];  // 16 KB
            alignas(16) uint8_t       s1[2][16][48];     //  1.5 KB
        } k;
        struct {
            alignas(16) float sm[4][T_MAX][20];
            int is_last;
        } ep;
    };
    __shared__ ShMemP2M16T16 sh;

    float tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);

    const int w_r    = tid >> 3;
    const int w_c16  = tid & 7;
    const int w_swz  = (w_c16 ^ (w_r & 7)) << 4;
    const uint8_t* w_ptr = W_q4_u8 + static_cast<size_t>(min(row_base + w_r, N - 1)) * k_bytes + (w_c16 << 4);

    const int s_r    = tid >> 1;
    const int s_h    = tid & 1;
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(min(row_base + s_r, N - 1)) * k_s1 + (s_h << 4);

    const int a_row = lane & 15;
    const int a_sub = (lane >> 4) & 1;

    if (n_k > 0) {
        if (T < T_MAX) {
            #pragma unroll
            for (int st = 0; st < 2; ++st) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int idx = tid + p * 128;
                    const int xr  = idx >> 5;
                    if (xr >= T) {
                        const int c16 = idx & 31;
                        *reinterpret_cast<uint4*>(&sh.k.x[st][xr][c16 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }

        auto issue_tile = [&](int stage, int ki_idx) {
            const int k0 = k_start + (ki_idx << 8);
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r][w_swz], w_ptr + static_cast<size_t>(k0 >> 1), l2_pol);

            if ((ki_idx & 1) == 0 && tid < 32) {
                if (s_h == 0 || (k0 + 256 < k_end)) {
                    const int s1_st = (ki_idx >> 1) & 1;
                    mxf4_j3_cp_async_cg_16_stream(
                        &sh.k.s1[s1_st][s_r][s_h << 4],
                        s_ptr + static_cast<size_t>(k0 >> 4),
                        l2_pol);
                }
            }

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16    = idx & 31;
                    const int swz_xc = (c16 ^ (xr & 7)) * 8;
                    mxf4_p2_cp_async_ca_16_l2_256b(
                        &sh.k.x[stage][xr][swz_xc],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            mxf4_j3_cp_async_commit();
        };

        issue_tile(0, 0);
        mxf4_j3_cp_async_wait<0>();
        __syncthreads();

        int cur_stage = 0;
        for (int ki = 0; ki < n_k; ++ki) {
            const int nxt_stage = cur_stage ^ 1;
            if (ki + 1 < n_k) issue_tile(nxt_stage, ki + 1);

            const int s1_st  = (ki >> 1) & 1;
            const int s1_off = ((ki & 1) << 4) + (warp << 2);
            const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][g][s1_off]);
            const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][g + 8][s1_off]);
            const __half2 s0_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
            const __half2 s0_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
            const __half2 s1_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
            const __half2 s1_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

            #pragma unroll
            for (int ks_i = 0; ks_i < 4; ++ks_i) {
                const int kc    = wk + ks_i * 16;
                const int kb    = kc >> 1;
                const int swz_w = (((kb >> 4) ^ g) << 4) + (kb & 8);
                const int c16_x = kc >> 3;
                const int sc_x  = ((c16_x + a_sub) ^ (a_row & 7)) * 8;

                uint32_t r0, r1, r2, r3;
                const uint32_t x_saddr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.x[cur_stage][a_row][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(x_saddr));
#else
                r0 = r1 = r2 = r3 = 0u;
                (void)x_saddr;
#endif
                const uint32_t a0 = mxf4_p2_bf16x2_to_f16x2_satf_u32(r0);
                const uint32_t a1 = mxf4_p2_bf16x2_to_f16x2_satf_u32(r1);
                const uint32_t a2 = mxf4_p2_bf16x2_to_f16x2_satf_u32(r2);
                const uint32_t a3 = mxf4_p2_bf16x2_to_f16x2_satf_u32(r3);

                const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01)
                                  : (ks_i == 1) ? __high2half2(s0_01)
                                  : (ks_i == 2) ? __low2half2(s0_23)
                                                : __high2half2(s0_23);
                const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01)
                                  : (ks_i == 1) ? __high2half2(s1_01)
                                  : (ks_i == 2) ? __low2half2(s1_23)
                                                : __high2half2(s1_23);

                const uint32_t b00 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][g][swz_w + t]), sc0);
                const uint32_t b01 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][g][swz_w + 4 + t]), sc0);
                const uint32_t b10 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][g + 8][swz_w + t]), sc1);
                const uint32_t b11 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][g + 8][swz_w + 4 + t]), sc1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(tot[0][0]), "+f"(tot[0][1]), "+f"(tot[0][2]), "+f"(tot[0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(tot[1][0]), "+f"(tot[1][1]), "+f"(tot[1][2]), "+f"(tot[1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11)
                );
#else
                (void)a0; (void)a1; (void)a2; (void)a3; (void)b00; (void)b01; (void)b10; (void)b11;
#endif
            }

            if (ki + 1 < n_k) {
                mxf4_j3_cp_async_wait<0>();
                __syncthreads();
                cur_stage = nxt_stage;
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        sh.ep.sm[warp][g][rn * 8 + t * 2]         = tot[rn][0];
        sh.ep.sm[warp][g][rn * 8 + t * 2 + 1]     = tot[rn][1];
        sh.ep.sm[warp][g + 8][rn * 8 + t * 2]     = tot[rn][2];
        sh.ep.sm[warp][g + 8][rn * 8 + t * 2 + 1] = tot[rn][3];
    }
    __syncthreads();

    const int rr      = tid & 15;
    const int tk0     = tid >> 4;
    const int row_out = row_base + rr;

    if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int tk = nt * 8 + tk0;
                if (tk < T) {
                    const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                                    + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
                    Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(sum * s2);
                }
            }
        }
    } else {
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 16ULL;
        const size_t sk_stride = static_cast<size_t>(T) * 16ULL;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int tk = nt * 8 + tk0;
            if (tk < T) {
                const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                                + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
                mxf4_p2_stg_rel_f32(Y_part + my_base + static_cast<size_t>(tk) * 16ULL + rr, sum);
            }
        }
        __syncthreads();

        if (tid == 0) {
            const uint32_t shift    = static_cast<uint32_t>(n_tile & 3) * 8u;
            const uint32_t prev     = mxf4_p2_atom_acq_rel_add_u32(&done_ctr[n_tile >> 2], 1u << shift);
            const uint32_t prev_cnt = (prev >> shift) & 0xFFu;
            if (prev_cnt == static_cast<uint32_t>(SK - 1)) {
                atomicSub(&done_ctr[n_tile >> 2], static_cast<uint32_t>(SK) << shift);
                sh.ep.is_last = 1;
            } else {
                sh.ep.is_last = 0;
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int tk = nt * 8 + tk0;
                if (tk < T) {
                    float acc = 0.0f;
                    const size_t off0 = tile_base + static_cast<size_t>(tk) * 16ULL + rr;
                    for (int s = 0; s < SK; ++s) {
                        acc += mxf4_p2_ldg_rel_f32_evict(Y_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
                    }
                    Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(acc * s2);
                }
            }
        }
    }
}

// ============================================================================
// WAVE V3: Blackwell sm_120a GDN MXF4 Decode Upgrades (`OPTC_MXF4_DENSE_V3`, default ON)
//   1. `mxf4_v3_m16_xca_t8_5cta_kernel<SPLIT_K>`: 3-stage BM_W=16 (`72` regs, 5 CTAs/SM, 0B spills)
//      with 170-SM wave-balanced `SK=4` (512 CTAs) on `gdn_out_proj [2048,4096]` (`T <= 8`).
//   2. `mxf4_v3_m32_xca_t8_kernel<SPLIT_K>`: 2-stage BM_W=32 with coalesced `uint2` BF16 stores +
//      fused `float4` Split-K (`0B` spills) on `gdn_qkvz [12288/10240, 2048]` (`T <= 8`).
//   3. `mxf4_v3_m32_2m2k_bk256_t16_kernel<SPLIT_K>`: BM_W=32 `2M x 2K` (`BK=256`, 2-stage, 0B spills)
//      with fused 2-warp reduce, `float4` `acq_rel.gpu` Split-K, `uint2` BF16 stores, and arbitrary
//      256-aligned Split-K (`SK=5` -> 320 CTAs = 1.88 waves on 170 SMs for `gdn_out_proj [2048,4096]`!).
// ============================================================================
__device__ __forceinline__ void mxf4_v3_splitk_range_256(int K, int sk_id, int SK, int& k_start, int& k_end) {
    const int total_c = K >> 8;
    const int base_c  = total_c / SK;
    const int rem_c   = total_c - base_c * SK;
    const int c_start = (sk_id < rem_c) ? (sk_id * (base_c + 1)) : (rem_c * (base_c + 1) + (sk_id - rem_c) * base_c);
    const int c_cnt   = (sk_id < rem_c) ? (base_c + 1) : base_c;
    k_start = c_start << 8;
    k_end   = (c_start + c_cnt) << 8;
}

inline int mxf4_v3_pick_splitk_m16_t8(int N, int K, bool has_scratch) noexcept {
    if (!has_scratch || K < 1024 || (K % 512) != 0) return 1;
    const int n_tiles = (N + 15) / 16;
    if (n_tiles >= 192) return 1;
    // On `gdn_out_proj [2048,4096]` (n_tiles=128, K=4096): SK=4 -> 512 CTAs (3.01 waves on 170 SMs, 5 CTAs/SM!)
    if (K >= 4096 && n_tiles == 128) return 4;
    return mxf4_j3_pick_splitk_m16(N, K, has_scratch);
}

inline int mxf4_v3_pick_splitk_m32_t16(int N, int K, bool has_scratch) noexcept {
    if (!has_scratch || K < 1024 || (K % 256) != 0) return 1;
    const int n_tiles = (N + 31) / 32;
    if (n_tiles >= 192) return 1;
    // On `gdn_out_proj [2048,4096]` (n_tiles=64, K=4096): SK=5 -> 320 CTAs (1.88 waves on 170 SMs, balanced 256-chunks!)
    if (K >= 4096 && n_tiles <= 64 && (n_tiles * 5) <= 384) return 5;
    return mxf4_j3_pick_splitk_m32(N, K, has_scratch);
}

template <bool SPLIT_K>
__global__ __launch_bounds__(128, 5)
void mxf4_v3_m16_xca_t8_5cta_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ W_q4_u8,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,
    float*               __restrict__ Y_part,
    uint32_t*            __restrict__ done_ctr,
    int T, int N, int K
) {
    constexpr int T_MAX  = 8;
    constexpr int STAGES = 3;

    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * 16;
    if (row_base >= N) return;

    const int sk_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK    = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) mxf4_v3_splitk_range_256(K, sk_id, SK, k_start, k_end);
    const int n_k = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wk   = warp * 64;

    union ShV3M16T8 {
        struct {
            alignas(16) uint8_t       w[STAGES][16][128];
            alignas(16) __nv_bfloat16 x[STAGES][T_MAX][256];
            alignas(16) uint8_t       s1[2][16][48];
        } k;
        struct {
            alignas(16) float sm[4][T_MAX][20];
            int is_last;
        } ep;
    };
    __shared__ ShV3M16T8 sh;

    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);

    const int w_r   = tid >> 3;
    const int w_c16 = tid & 7;
    const int w_swz = (w_c16 ^ (w_r & 7)) << 4;
    const uint8_t* w_ptr = W_q4_u8 + static_cast<size_t>(min(row_base + w_r, N - 1)) * k_bytes + (w_c16 << 4);

    const int s_r   = tid >> 1;
    const int s_h   = tid & 1;
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(min(row_base + s_r, N - 1)) * k_s1 + (s_h << 4);

    const int b_lr0 = lane & 7;
    const int b_sub = (lane >> 3) & 1;

    if (n_k > 0) {
        if (T < T_MAX) {
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = tid + p * 128;
                    const int xr  = idx >> 5;
                    if (xr >= T) {
                        *reinterpret_cast<uint4*>(&sh.k.x[st][xr][(idx & 31) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }
        auto issue_tile = [&](int stage, int ki_idx) {
            const int k0 = k_start + (ki_idx << 8);
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r][w_swz], w_ptr + static_cast<size_t>(k0 >> 1), l2_pol);
            if ((ki_idx & 1) == 0 && tid < 32) {
                if (s_h == 0 || (k0 + 256 < k_end)) {
                    mxf4_j3_cp_async_cg_16_stream(
                        &sh.k.s1[(ki_idx >> 1) & 1][s_r][s_h << 4],
                        s_ptr + static_cast<size_t>(k0 >> 4), l2_pol);
                }
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16 = idx & 31;
                    mxf4_p2_cp_async_ca_16_l2_256b(
                        &sh.k.x[stage][xr][(c16 ^ (xr & 7)) * 8],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            mxf4_j3_cp_async_commit();
        };

        issue_tile(0, 0);
        if (n_k > 1) { issue_tile(1, 1); mxf4_j3_cp_async_wait<1>(); }
        else         { mxf4_j3_cp_async_wait<0>(); }
        __syncthreads();

        int cur_stage = 0, pf_stage = 2;
        for (int ki = 0; ki < n_k; ++ki) {
            const int pf_ki = ki + 2;
            if (pf_ki < n_k) issue_tile(pf_stage, pf_ki);

            const int s1_st  = (ki >> 1) & 1;
            const int s1_off = ((ki & 1) << 4) + (warp << 2);
            const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][g][s1_off]);
            const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][g + 8][s1_off]);
            const __half2 s0_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
            const __half2 s0_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
            const __half2 s1_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
            const __half2 s1_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

            #pragma unroll
            for (int ks_i = 0; ks_i < 4; ++ks_i) {
                const int kc    = wk + ks_i * 16;
                const int kb    = kc >> 1;
                const int swz_w = (((kb >> 4) ^ g) << 4) + (kb & 8);
                const int c16_x = kc >> 3;
                const int sc_x  = ((c16_x + b_sub) ^ b_lr0) * 8;

                const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01) : (ks_i == 1) ? __high2half2(s0_01)
                                  : (ks_i == 2) ? __low2half2(s0_23) : __high2half2(s0_23);
                const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01) : (ks_i == 1) ? __high2half2(s1_01)
                                  : (ks_i == 2) ? __low2half2(s1_23) : __high2half2(s1_23);

                const uint32_t a0 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][g][swz_w + t]), sc0);
                const uint32_t a1 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][g + 8][swz_w + t]), sc1);
                const uint32_t a2 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][g][swz_w + 4 + t]), sc0);
                const uint32_t a3 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][g + 8][swz_w + 4 + t]), sc1);

                uint32_t b0_raw, b1_raw;
                const uint32_t x_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur_stage][b_lr0][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0_raw), "=r"(b1_raw) : "r"(x_saddr));
#else
                b0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][g][((c16_x ^ g) * 8) + t * 2]);
                b1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][g][(((c16_x + 1) ^ g) * 8) + t * 2]);
                (void)x_saddr;
#endif
                const uint32_t b0 = mxf4_p2_bf16x2_to_f16x2_satf_u32(b0_raw);
                const uint32_t b1 = mxf4_p2_bf16x2_to_f16x2_satf_u32(b1_raw);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(tot[0]), "+f"(tot[1]), "+f"(tot[2]), "+f"(tot[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
                (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
            }
            if (ki + 1 < n_k) {
                if (pf_ki < n_k) mxf4_j3_cp_async_wait<1>();
                else             mxf4_j3_cp_async_wait<0>();
                __syncthreads();
                cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
                pf_stage  = (pf_stage  == 2) ? 0 : (pf_stage  + 1);
            }
        }
    }

    __syncthreads();
    const int tk0_w = t * 2;
    sh.ep.sm[warp][tk0_w][g]         = tot[0];
    sh.ep.sm[warp][tk0_w + 1][g]     = tot[1];
    sh.ep.sm[warp][tk0_w][g + 8]     = tot[2];
    sh.ep.sm[warp][tk0_w + 1][g + 8] = tot[3];
    __syncthreads();

    const int rr      = tid & 15;
    const int tk      = tid >> 4;
    const int row_out = row_base + rr;

    if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N && tk < T) {
            const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                            + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
            Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(sum * s2);
        }
    } else {
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 16ULL;
        const size_t sk_stride = static_cast<size_t>(T) * 16ULL;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        if (tk < T) {
            const float sum = (sh.ep.sm[0][tk][rr] + sh.ep.sm[1][tk][rr])
                            + (sh.ep.sm[2][tk][rr] + sh.ep.sm[3][tk][rr]);
            mxf4_p2_stg_rel_f32(Y_part + my_base + static_cast<size_t>(tk) * 16ULL + rr, sum);
        }
        __syncthreads();

        if (tid == 0) {
            const uint32_t shift    = static_cast<uint32_t>(n_tile & 3) * 8u;
            const uint32_t prev     = mxf4_p2_atom_acq_rel_add_u32(&done_ctr[n_tile >> 2], 1u << shift);
            const uint32_t prev_cnt = (prev >> shift) & 0xFFu;
            if (prev_cnt == static_cast<uint32_t>(SK - 1)) {
                atomicSub(&done_ctr[n_tile >> 2], static_cast<uint32_t>(SK) << shift);
                sh.ep.is_last = 1;
            } else {
                sh.ep.is_last = 0;
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (row_out < N && tk < T) {
            float acc = 0.0f;
            const size_t off0 = tile_base + static_cast<size_t>(tk) * 16ULL + rr;
            for (int s = 0; s < SK; ++s) {
                acc += mxf4_p2_ldg_rel_f32_evict(Y_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
            }
            Y_bf16[static_cast<size_t>(tk) * N + row_out] = __float2bfloat16(acc * s2);
        }
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(128, 4)
void mxf4_v3_m32_xca_t8_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ W_q4_u8,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,
    float*               __restrict__ Y_part,
    uint32_t*            __restrict__ done_ctr,
    int T, int N, int K
) {
    constexpr int T_MAX = 8;
    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * 32;
    if (row_base >= N) return;

    const int sk_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK    = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) mxf4_v3_splitk_range_256(K, sk_id, SK, k_start, k_end);
    const int n_k = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wk   = warp * 64;

    union ShV3M32T8 {
        struct {
            alignas(16) uint8_t       w[2][32][128];
            alignas(16) __nv_bfloat16 x[2][T_MAX][256];
            alignas(16) uint8_t       s1[2][32][48];
        } k;
        struct {
            alignas(16) float sm[4][T_MAX][36];
            int is_last;
        } ep;
    };
    __shared__ ShV3M32T8 sh;

    float tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);

    const int w_r0   = tid >> 3;
    const int w_r1   = w_r0 + 16;
    const int w_c16  = tid & 7;
    const int w_swz0 = (w_c16 ^ (w_r0 & 7)) << 4;
    const int w_swz1 = (w_c16 ^ (w_r1 & 7)) << 4;
    const uint8_t* w_ptr0 = W_q4_u8 + static_cast<size_t>(min(row_base + w_r0, N - 1)) * k_bytes + (w_c16 << 4);
    const uint8_t* w_ptr1 = W_q4_u8 + static_cast<size_t>(min(row_base + w_r1, N - 1)) * k_bytes + (w_c16 << 4);
    const int s_r = tid >> 1, s_h = tid & 1;
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(min(row_base + s_r, N - 1)) * k_s1 + (s_h << 4);
    const int b_lr0 = lane & 7, b_sub = (lane >> 3) & 1;

    if (n_k > 0) {
        if (T < T_MAX) {
            #pragma unroll
            for (int st = 0; st < 2; ++st) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = tid + p * 128;
                    const int xr  = idx >> 5;
                    if (xr >= T) {
                        *reinterpret_cast<uint4*>(&sh.k.x[st][xr][(idx & 31) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }
        auto issue_tile = [&](int stage, int ki_idx) {
            const int k0 = k_start + (ki_idx << 8);
            const size_t kb = static_cast<size_t>(k0 >> 1);
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r0][w_swz0], w_ptr0 + kb, l2_pol);
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r1][w_swz1], w_ptr1 + kb, l2_pol);
            if ((ki_idx & 1) == 0 && tid < 64) {
                if (s_h == 0 || (k0 + 256 < k_end)) {
                    mxf4_j3_cp_async_cg_16_stream(
                        &sh.k.s1[(ki_idx >> 1) & 1][s_r][s_h << 4],
                        s_ptr + static_cast<size_t>(k0 >> 4), l2_pol);
                }
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16 = idx & 31;
                    mxf4_p2_cp_async_ca_16_l2_256b(
                        &sh.k.x[stage][xr][(c16 ^ (xr & 7)) * 8],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            mxf4_j3_cp_async_commit();
        };

        issue_tile(0, 0);
        mxf4_j3_cp_async_wait<0>();
        __syncthreads();

        int cur_stage = 0;
        for (int ki = 0; ki < n_k; ++ki) {
            const int nxt_stage = cur_stage ^ 1;
            if (ki + 1 < n_k) issue_tile(nxt_stage, ki + 1);

            const int s1_st  = (ki >> 1) & 1;
            const int s1_off = ((ki & 1) << 4) + (warp << 2);
            __half2 s0_01[2], s0_23[2], s1_01[2], s1_23[2];
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) {
                const int r0 = rn * 16 + g;
                const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r0][s1_off]);
                const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r0 + 8][s1_off]);
                s0_01[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
                s0_23[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
                s1_01[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
                s1_23[rn] = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));
            }

            #pragma unroll
            for (int ks_i = 0; ks_i < 4; ++ks_i) {
                const int kc    = wk + ks_i * 16;
                const int kb    = kc >> 1;
                const int swz_w = (((kb >> 4) ^ g) << 4) + (kb & 8);
                const int c16_x = kc >> 3;
                const int sc_x  = ((c16_x + b_sub) ^ b_lr0) * 8;

                uint32_t b0_raw, b1_raw;
                const uint32_t x_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur_stage][b_lr0][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0_raw), "=r"(b1_raw) : "r"(x_saddr));
#else
                b0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][g][((c16_x ^ g) * 8) + t * 2]);
                b1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][g][(((c16_x + 1) ^ g) * 8) + t * 2]);
                (void)x_saddr;
#endif
                const uint32_t b0 = mxf4_p2_bf16x2_to_f16x2_satf_u32(b0_raw);
                const uint32_t b1 = mxf4_p2_bf16x2_to_f16x2_satf_u32(b1_raw);

                #pragma unroll
                for (int rn = 0; rn < 2; ++rn) {
                    const int r0 = rn * 16 + g;
                    const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01[rn]) : (ks_i == 1) ? __high2half2(s0_01[rn])
                                      : (ks_i == 2) ? __low2half2(s0_23[rn]) : __high2half2(s0_23[rn]);
                    const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01[rn]) : (ks_i == 1) ? __high2half2(s1_01[rn])
                                      : (ks_i == 2) ? __low2half2(s1_23[rn]) : __high2half2(s1_23[rn]);
                    const uint32_t a0 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r0][swz_w + t]), sc0);
                    const uint32_t a1 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r0 + 8][swz_w + t]), sc1);
                    const uint32_t a2 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r0][swz_w + 4 + t]), sc0);
                    const uint32_t a3 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r0 + 8][swz_w + 4 + t]), sc1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[rn][0]), "+f"(tot[rn][1]), "+f"(tot[rn][2]), "+f"(tot[rn][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
                    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
                }
            }
            if (ki + 1 < n_k) {
                mxf4_j3_cp_async_wait<0>();
                __syncthreads();
                cur_stage = nxt_stage;
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int r0 = rn * 16 + g, tk0 = t * 2;
        sh.ep.sm[warp][tk0][r0]         = tot[rn][0];
        sh.ep.sm[warp][tk0 + 1][r0]     = tot[rn][1];
        sh.ep.sm[warp][tk0][r0 + 8]     = tot[rn][2];
        sh.ep.sm[warp][tk0 + 1][r0 + 8] = tot[rn][3];
    }
    __syncthreads();

    if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (tid < T * 8) {
            const int tk = tid >> 3, r4 = (tid & 7) << 2, ro = row_base + r4;
            if (ro < N) {
                const float4 v0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
                const float4 v1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
                const float4 v2 = *reinterpret_cast<const float4*>(&sh.ep.sm[2][tk][r4]);
                const float4 v3 = *reinterpret_cast<const float4*>(&sh.ep.sm[3][tk][r4]);
                const float s0 = ((v0.x + v1.x) + (v2.x + v3.x)) * s2;
                const float s1 = ((v0.y + v1.y) + (v2.y + v3.y)) * s2;
                const float s2v = ((v0.z + v1.z) + (v2.z + v3.z)) * s2;
                const float s3 = ((v0.w + v1.w) + (v2.w + v3.w)) * s2;
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = mxf4_p2_pack_bf16x2(s0, s1);
                    pack.y = mxf4_p2_pack_bf16x2(s2v, s3);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(s0);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(s1);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(s2v);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(s3);
                }
            }
        }
    } else {
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 32ULL;
        const size_t sk_stride = static_cast<size_t>(T) * 32ULL;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        if (tid < T * 8) {
            const int tk = tid >> 3, r4 = (tid & 7) << 2;
            const float4 v0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
            const float4 v2 = *reinterpret_cast<const float4*>(&sh.ep.sm[2][tk][r4]);
            const float4 v3 = *reinterpret_cast<const float4*>(&sh.ep.sm[3][tk][r4]);
            mxf4_p2_stg_rel_f4(
                Y_part + my_base + static_cast<size_t>(tk) * 32ULL + r4,
                make_float4((v0.x + v1.x) + (v2.x + v3.x), (v0.y + v1.y) + (v2.y + v3.y),
                            (v0.z + v1.z) + (v2.z + v3.z), (v0.w + v1.w) + (v2.w + v3.w)));
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t shift = (n_tile & 1) ? 16u : 0u;
            const uint32_t prev  = mxf4_p2_atom_acq_rel_add_u32(&done_ctr[n_tile >> 1], 1u << shift);
            if (((prev >> shift) & 0xFFFFu) == static_cast<uint32_t>(SK - 1)) {
                atomicSub(&done_ctr[n_tile >> 1], static_cast<uint32_t>(SK) << shift);
                sh.ep.is_last = 1;
            } else {
                sh.ep.is_last = 0;
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (tid < T * 8) {
            const int tk = tid >> 3, r4 = (tid & 7) << 2, ro = row_base + r4;
            if (ro < N) {
                const size_t off0 = tile_base + static_cast<size_t>(tk) * 32ULL + r4;
                float4 acc = mxf4_p2_ldg_rel_f4_evict(Y_part + off0, l2_pol);
                for (int s = 1; s < SK; ++s) {
                    const float4 v = mxf4_p2_ldg_rel_f4_evict(Y_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = mxf4_p2_pack_bf16x2(acc.x * s2, acc.y * s2);
                    pack.y = mxf4_p2_pack_bf16x2(acc.z * s2, acc.w * s2);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(acc.x * s2);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(acc.y * s2);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(acc.z * s2);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(acc.w * s2);
                }
            }
        }
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(128, 3)
void mxf4_v3_m32_2m2k_bk256_t16_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ W_q4_u8,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y_bf16,
    float*               __restrict__ Y_part,
    uint32_t*            __restrict__ done_ctr,
    int T, int N, int K
) {
    constexpr int T_MAX = 16;
    const int n_tile   = static_cast<int>(blockIdx.x);
    const int row_base = n_tile * 32;
    if (row_base >= N) return;

    const int sk_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK    = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) mxf4_v3_splitk_range_256(K, sk_id, SK, k_start, k_end);
    const int n_k = (k_start < k_end) ? ((k_end - k_start) >> 8) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mw   = warp >> 1; // 0..1 (16 rows/warp)
    const int kw   = warp & 1;  // 0..1 (K=0..127 or 128..255)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wk   = kw * 128;

    union ShV3M32T16 {
        struct {
            alignas(16) uint8_t       w[2][32][128];     //  8 KB
            alignas(16) __nv_bfloat16 x[2][T_MAX][256];  // 16 KB
            alignas(16) uint8_t       s1[2][32][48];     //  3 KB -> 27 KB (3 CTAs/SM)
        } k;
        struct {
            alignas(16) float sm[2][T_MAX][36];          //  4.5 KB
            int is_last;
        } ep;
    };
    __shared__ ShV3M32T16 sh;

    float tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const size_t k_bytes  = static_cast<size_t>(K >> 1);
    const size_t k_s1     = static_cast<size_t>(K >> 4);

    const int w_r0   = tid >> 3;
    const int w_r1   = w_r0 + 16;
    const int w_c16  = tid & 7;
    const int w_swz0 = (w_c16 ^ (w_r0 & 7)) << 4;
    const int w_swz1 = (w_c16 ^ (w_r1 & 7)) << 4;
    const uint8_t* w_ptr0 = W_q4_u8 + static_cast<size_t>(min(row_base + w_r0, N - 1)) * k_bytes + (w_c16 << 4);
    const uint8_t* w_ptr1 = W_q4_u8 + static_cast<size_t>(min(row_base + w_r1, N - 1)) * k_bytes + (w_c16 << 4);
    const int s_r = tid >> 1, s_h = tid & 1;
    const uint8_t* s_ptr = W_s1 + static_cast<size_t>(min(row_base + s_r, N - 1)) * k_s1 + (s_h << 4);
    const int a_row = lane & 15, a_sub = (lane >> 4) & 1;

    if (n_k > 0) {
        if (T < T_MAX) {
            #pragma unroll
            for (int st = 0; st < 2; ++st) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int idx = tid + p * 128;
                    const int xr  = idx >> 5;
                    if (xr >= T) {
                        *reinterpret_cast<uint4*>(&sh.k.x[st][xr][(idx & 31) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }
        auto issue_tile = [&](int stage, int ki_idx) {
            const int k0 = k_start + (ki_idx << 8);
            const size_t kb = static_cast<size_t>(k0 >> 1);
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r0][w_swz0], w_ptr0 + kb, l2_pol);
            mxf4_j3_cp_async_cg_16_stream(&sh.k.w[stage][w_r1][w_swz1], w_ptr1 + kb, l2_pol);
            if ((ki_idx & 1) == 0 && tid < 64) {
                if (s_h == 0 || (k0 + 256 < k_end)) {
                    mxf4_j3_cp_async_cg_16_stream(
                        &sh.k.s1[(ki_idx >> 1) & 1][s_r][s_h << 4],
                        s_ptr + static_cast<size_t>(k0 >> 4), l2_pol);
                }
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr < T) {
                    const int c16 = idx & 31;
                    mxf4_p2_cp_async_ca_16_l2_256b(
                        &sh.k.x[stage][xr][(c16 ^ (xr & 7)) * 8],
                        X_bf16 + static_cast<size_t>(xr) * K + k0 + c16 * 8);
                }
            }
            mxf4_j3_cp_async_commit();
        };

        issue_tile(0, 0);
        mxf4_j3_cp_async_wait<0>();
        __syncthreads();

        int cur_stage = 0;
        const int r_base_w = mw * 16;
        for (int ki = 0; ki < n_k; ++ki) {
            const int nxt_stage = cur_stage ^ 1;
            if (ki + 1 < n_k) issue_tile(nxt_stage, ki + 1);

            const int s1_st   = (ki >> 1) & 1;
            const int s1_base = ((ki & 1) << 4) + (kw << 3);

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int s1_off = s1_base + (kh << 2);
                const uint32_t s0_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g][s1_off]);
                const uint32_t s1_raw = *reinterpret_cast<const uint32_t*>(&sh.k.s1[s1_st][r_base_w + g + 8][s1_off]);
                const __half2 s0_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw & 0xFFFFu));
                const __half2 s0_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s0_raw >> 16));
                const __half2 s1_01 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw & 0xFFFFu));
                const __half2 s1_23 = mxf4_j3_ue4m3x2_to_h2(static_cast<uint16_t>(s1_raw >> 16));

                #pragma unroll
                for (int ks_i = 0; ks_i < 4; ++ks_i) {
                    const int kc    = wk + kh * 64 + ks_i * 16;
                    const int kb    = kc >> 1;
                    const int swz_w = (((kb >> 4) ^ g) << 4) + (kb & 8);
                    const int c16_x = kc >> 3;
                    const int sc_x  = ((c16_x + a_sub) ^ (a_row & 7)) * 8;

                    uint32_t r0, r1, r2, r3;
                    const uint32_t x_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur_stage][a_row][sc_x]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(x_saddr));
#else
                    r0 = r1 = r2 = r3 = 0u;
                    (void)x_saddr;
#endif
                    const uint32_t a0 = mxf4_p2_bf16x2_to_f16x2_satf_u32(r0);
                    const uint32_t a1 = mxf4_p2_bf16x2_to_f16x2_satf_u32(r1);
                    const uint32_t a2 = mxf4_p2_bf16x2_to_f16x2_satf_u32(r2);
                    const uint32_t a3 = mxf4_p2_bf16x2_to_f16x2_satf_u32(r3);

                    const __half2 sc0 = (ks_i == 0) ? __low2half2(s0_01) : (ks_i == 1) ? __high2half2(s0_01)
                                      : (ks_i == 2) ? __low2half2(s0_23) : __high2half2(s0_23);
                    const __half2 sc1 = (ks_i == 0) ? __low2half2(s1_01) : (ks_i == 1) ? __high2half2(s1_01)
                                      : (ks_i == 2) ? __low2half2(s1_23) : __high2half2(s1_23);

                    const uint32_t b00 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r_base_w + g][swz_w + t]), sc0);
                    const uint32_t b01 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r_base_w + g][swz_w + 4 + t]), sc0);
                    const uint32_t b10 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r_base_w + g + 8][swz_w + t]), sc1);
                    const uint32_t b11 = mxf4_j3_hmul2_u32(mxf4_j3_e2m1x2_to_h2(sh.k.w[cur_stage][r_base_w + g + 8][swz_w + 4 + t]), sc1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[0][0]), "+f"(tot[0][1]), "+f"(tot[0][2]), "+f"(tot[0][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(tot[1][0]), "+f"(tot[1][1]), "+f"(tot[1][2]), "+f"(tot[1][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
#else
                    (void)a0; (void)a1; (void)a2; (void)a3; (void)b00; (void)b01; (void)b10; (void)b11;
#endif
                }
            }
            if (ki + 1 < n_k) {
                mxf4_j3_cp_async_wait<0>();
                __syncthreads();
                cur_stage = nxt_stage;
            }
        }
    }

    __syncthreads();
    const int c_off = mw * 16;
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        sh.ep.sm[kw][g    ][c_off + rn * 8 + t * 2    ] = tot[rn][0];
        sh.ep.sm[kw][g    ][c_off + rn * 8 + t * 2 + 1] = tot[rn][1];
        sh.ep.sm[kw][g + 8][c_off + rn * 8 + t * 2    ] = tot[rn][2];
        sh.ep.sm[kw][g + 8][c_off + rn * 8 + t * 2 + 1] = tot[rn][3];
    }
    __syncthreads();

    if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (tid < T * 8) {
            const int tk = tid >> 3, r4 = (tid & 7) << 2, ro = row_base + r4;
            if (ro < N) {
                const float4 v0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
                const float4 v1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
                const float s0  = (v0.x + v1.x) * s2;
                const float s1  = (v0.y + v1.y) * s2;
                const float s2v = (v0.z + v1.z) * s2;
                const float s3  = (v0.w + v1.w) * s2;
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = mxf4_p2_pack_bf16x2(s0, s1);
                    pack.y = mxf4_p2_pack_bf16x2(s2v, s3);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(s0);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(s1);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(s2v);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(s3);
                }
            }
        }
    } else {
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 32ULL;
        const size_t sk_stride = static_cast<size_t>(T) * 32ULL;
        const size_t my_base   = tile_base + static_cast<size_t>(sk_id) * sk_stride;
        if (tid < T * 8) {
            const int tk = tid >> 3, r4 = (tid & 7) << 2;
            const float4 v0 = *reinterpret_cast<const float4*>(&sh.ep.sm[0][tk][r4]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sh.ep.sm[1][tk][r4]);
            mxf4_p2_stg_rel_f4(
                Y_part + my_base + static_cast<size_t>(tk) * 32ULL + r4,
                make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w));
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t shift = (n_tile & 1) ? 16u : 0u;
            const uint32_t prev  = mxf4_p2_atom_acq_rel_add_u32(&done_ctr[n_tile >> 1], 1u << shift);
            if (((prev >> shift) & 0xFFFFu) == static_cast<uint32_t>(SK - 1)) {
                atomicSub(&done_ctr[n_tile >> 1], static_cast<uint32_t>(SK) << shift);
                sh.ep.is_last = 1;
            } else {
                sh.ep.is_last = 0;
            }
        }
        __syncthreads();
        if (!sh.ep.is_last) return;

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if (tid < T * 8) {
            const int tk = tid >> 3, r4 = (tid & 7) << 2, ro = row_base + r4;
            if (ro < N) {
                const size_t off0 = tile_base + static_cast<size_t>(tk) * 32ULL + r4;
                float4 acc = mxf4_p2_ldg_rel_f4_evict(Y_part + off0, l2_pol);
                for (int s = 1; s < SK; ++s) {
                    const float4 v = mxf4_p2_ldg_rel_f4_evict(Y_part + off0 + static_cast<size_t>(s) * sk_stride, l2_pol);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
                __nv_bfloat16* y_dst = Y_bf16 + static_cast<size_t>(tk) * N + ro;
                if (ro + 3 < N && ((reinterpret_cast<uintptr_t>(y_dst) & 7u) == 0u)) {
                    uint2 pack;
                    pack.x = mxf4_p2_pack_bf16x2(acc.x * s2, acc.y * s2);
                    pack.y = mxf4_p2_pack_bf16x2(acc.z * s2, acc.w * s2);
                    *reinterpret_cast<uint2*>(y_dst) = pack;
                } else {
                    y_dst[0] = __float2bfloat16(acc.x * s2);
                    if (ro + 1 < N) y_dst[1] = __float2bfloat16(acc.y * s2);
                    if (ro + 2 < N) y_dst[2] = __float2bfloat16(acc.z * s2);
                    if (ro + 3 < N) y_dst[3] = __float2bfloat16(acc.w * s2);
                }
            }
        }
    }
}

// ============================================================================
// Wave P2 + V3 Shape-Adaptive Dispatcher (100% CUDA-Graph safe, 100% scratch-safe)
// ============================================================================
inline void launch_mxf4_dense_bf16act_decode_p2(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    cudaStream_t stream = nullptr,
    float*    splitk_y_part = nullptr,
    uint32_t* splitk_done_ctr = nullptr
) {
    if (T <= 0 || N <= 0 || K < 256 || (K % 256) != 0) return;
    const auto* W_u8 = reinterpret_cast<const uint8_t*>(W_q4);
    const bool has_scratch = (splitk_y_part != nullptr && splitk_done_ctr != nullptr);
    const bool use_v3 = optc_use_mxf4_dense_v3();

    for (int off = 0; off < T; off += 16) {
        const int tc = (T - off > 16) ? 16 : (T - off);
        const __nv_bfloat16* xr = X_bf16 + static_cast<size_t>(off) * K;
        __nv_bfloat16*       yr = Y_bf16 + static_cast<size_t>(off) * N;

        if (tc <= 8) {
            if (N <= 2048) {
                // High-occupancy 3-stage BM_W=16 (`gdn_out`, `dmtp_gu`, `dmtp_down`, `dmtp_conv`, `qsa_kv`)
                const int n_tiles = (N + 15) / 16;
                if (use_v3) {
                    const int sk = mxf4_v3_pick_splitk_m16_t8(N, K, has_scratch);
                    if (sk == 1) {
                        mxf4_v3_m16_xca_t8_5cta_kernel<false><<<n_tiles, 128, 0, stream>>>(
                            xr, W_u8, W_s1, W_s2, yr, nullptr, nullptr, tc, N, K);
                    } else {
                        mxf4_v3_m16_xca_t8_5cta_kernel<true><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                            xr, W_u8, W_s1, W_s2, yr, splitk_y_part, splitk_done_ctr, tc, N, K);
                    }
                } else {
                    const int sk = mxf4_j3_pick_splitk_m16(N, K, has_scratch);
                    const int k_per_split = K / sk;
                    if (sk == 1) {
                        mxf4_p2_m16_xca_t8_kernel<false><<<n_tiles, 128, 0, stream>>>(
                            xr, W_u8, W_s1, W_s2, yr, nullptr, nullptr, tc, N, K, K);
                    } else {
                        mxf4_p2_m16_xca_t8_kernel<true><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                            xr, W_u8, W_s1, W_s2, yr, splitk_y_part, splitk_done_ctr, tc, N, K, k_per_split);
                    }
                }
            } else {
                // High-reuse 2-stage BM_W=32 (`gdn_qkvz`, `dmtp_qkvg`, `qsa_qg`)
                const int n_tiles = (N + 31) / 32;
                const int sk = mxf4_j3_pick_splitk_m32(N, K, has_scratch);
                if (use_v3) {
                    if (sk == 1) {
                        mxf4_v3_m32_xca_t8_kernel<false><<<n_tiles, 128, 0, stream>>>(
                            xr, W_u8, W_s1, W_s2, yr, nullptr, nullptr, tc, N, K);
                    } else {
                        mxf4_v3_m32_xca_t8_kernel<true><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                            xr, W_u8, W_s1, W_s2, yr, splitk_y_part, splitk_done_ctr, tc, N, K);
                    }
                } else {
                    const int k_per_split = K / sk;
                    if (sk == 1) {
                        mxf4_p2_m32_xca_t8_kernel<false><<<n_tiles, 128, 0, stream>>>(
                            xr, W_u8, W_s1, W_s2, yr, nullptr, nullptr, tc, N, K, K);
                    } else {
                        mxf4_p2_m32_xca_t8_kernel<true><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                            xr, W_u8, W_s1, W_s2, yr, splitk_y_part, splitk_done_ctr, tc, N, K, k_per_split);
                    }
                }
            }
        } else {
            // T = 9..16 (B=16 DMTP target): transposed `A=X[16,16], B=W[8,16]` (`1x ldmatrix.m8n8.x4`!)
            // Use BM_W=16 on small N/K (`dmtp_gu`, `dmtp_down`, `dmtp_conv`, `qsa_kv`);
            // use Wave V3 `2M x 2K` BM_W=32 + fused float4 Split-K (`SK=5` on `gdn_out [2048,4096]`, `SK=1` on `gdn_qkvz`)!
            if (N <= 2048 && !(N >= 2048 && K >= 4096)) {
                const int n_tiles = (N + 15) / 16;
                const int sk = mxf4_j3_pick_splitk_m16(N, K, has_scratch);
                const int k_per_split = K / sk;
                if (sk == 1) {
                    mxf4_p2_m16_xw_t16_kernel<false><<<n_tiles, 128, 0, stream>>>(
                        xr, W_u8, W_s1, W_s2, yr, nullptr, nullptr, tc, N, K, K);
                } else {
                    mxf4_p2_m16_xw_t16_kernel<true><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                        xr, W_u8, W_s1, W_s2, yr, splitk_y_part, splitk_done_ctr, tc, N, K, k_per_split);
                }
            } else {
                const int n_tiles = (N + 31) / 32;
                if (use_v3) {
                    const int sk = mxf4_v3_pick_splitk_m32_t16(N, K, has_scratch);
                    if (sk == 1) {
                        mxf4_v3_m32_2m2k_bk256_t16_kernel<false><<<n_tiles, 128, 0, stream>>>(
                            xr, W_u8, W_s1, W_s2, yr, nullptr, nullptr, tc, N, K);
                    } else {
                        mxf4_v3_m32_2m2k_bk256_t16_kernel<true><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                            xr, W_u8, W_s1, W_s2, yr, splitk_y_part, splitk_done_ctr, tc, N, K);
                    }
                } else {
                    const int sk = mxf4_j3_pick_splitk_m32(N, K, has_scratch);
                    const int k_per_split = K / sk;
                    if (sk == 1) {
                        mxf4_p2_m32_xw_t16_kernel<false><<<n_tiles, 128, 0, stream>>>(
                            xr, W_u8, W_s1, W_s2, yr, nullptr, nullptr, tc, N, K, K);
                    } else {
                        mxf4_p2_m32_xw_t16_kernel<true><<<dim3(n_tiles, sk), 128, 0, stream>>>(
                            xr, W_u8, W_s1, W_s2, yr, splitk_y_part, splitk_done_ctr, tc, N, K, k_per_split);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Public Dispatcher (`launch_mxf4_dense_bf16act_decode_j3`)
// ============================================================================
inline bool can_use_mxf4_dense_bf16act_decode_j3(int T, int N, int K) noexcept {
    return optc_use_mxf4_dec_j3() && (T >= 2) && (T <= 16) && (N > 0) && (K >= 256) && ((K % 256) == 0);
}

inline void launch_mxf4_dense_bf16act_decode_j3(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    cudaStream_t stream = nullptr,
    float*    splitk_y_part = nullptr,
    uint32_t* splitk_done_ctr = nullptr,
    int mode_override = 0 // 0 = auto (Wave P2 if OPTC_MXF4_DEC_P2=1, else J3), 1 = J3-M1, 2 = J3-M2, 3 = Wave P2
) {
    if (T <= 0 || N <= 0 || K < 256 || (K % 256) != 0) return;
    if (mode_override == 3 || (mode_override == 0 && optc_use_mxf4_dec_p2() && optc_mxf4_dec_j3_mode() == 1)) {
        launch_mxf4_dense_bf16act_decode_p2(
            X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream, splitk_y_part, splitk_done_ctr);
        return;
    }
    const auto* W_u8 = reinterpret_cast<const uint8_t*>(W_q4);
    const int mode = (mode_override == 1 || mode_override == 2) ? mode_override : optc_mxf4_dec_j3_mode();
    const bool has_scratch = (splitk_y_part != nullptr && splitk_done_ctr != nullptr);

    // Chunk if ever called with T > 16 (keeps 100% safety; main decode path is T = 2..16 -> 1 launch)
    for (int off = 0; off < T; off += 16) {
        const int tc = (T - off > 16) ? 16 : (T - off);
        const __nv_bfloat16* xr = X_bf16 + static_cast<size_t>(off) * K;
        __nv_bfloat16*       yr = Y_bf16 + static_cast<size_t>(off) * N;

        if (mode == 2) {
            const int n_tiles = (N + 15) / 16;
            const int sk = mxf4_j3_pick_splitk_m16(N, K, has_scratch);
            const int k_per_split = K / sk;
            if (sk == 1) {
                if (tc <= 8) {
                    mxf4_j3_m16_fp16mma_decode_kernel<false, 8><<<n_tiles, 128, 0, stream>>>(
                        xr, W_u8, W_s1, W_s2, yr, nullptr, nullptr, tc, N, K, K);
                } else {
                    mxf4_j3_m16_fp16mma_decode_kernel<false, 16><<<n_tiles, 128, 0, stream>>>(
                        xr, W_u8, W_s1, W_s2, yr, nullptr, nullptr, tc, N, K, K);
                }
            } else {
                const dim3 grid(n_tiles, sk);
                if (tc <= 8) {
                    mxf4_j3_m16_fp16mma_decode_kernel<true, 8><<<grid, 128, 0, stream>>>(
                        xr, W_u8, W_s1, W_s2, yr, splitk_y_part, splitk_done_ctr, tc, N, K, k_per_split);
                } else {
                    mxf4_j3_m16_fp16mma_decode_kernel<true, 16><<<grid, 128, 0, stream>>>(
                        xr, W_u8, W_s1, W_s2, yr, splitk_y_part, splitk_done_ctr, tc, N, K, k_per_split);
                }
            }
        } else {
            const int n_tiles = (N + 31) / 32;
            const int sk = mxf4_j3_pick_splitk_m32(N, K, has_scratch);
            const int k_per_split = K / sk;
            if (sk == 1) {
                if (tc <= 8) {
                    mxf4_j3_m32_fp16mma_decode_kernel<false, 8><<<n_tiles, 128, 0, stream>>>(
                        xr, W_u8, W_s1, W_s2, yr, nullptr, nullptr, tc, N, K, K);
                } else {
                    mxf4_j3_m32_fp16mma_decode_kernel<false, 16><<<n_tiles, 128, 0, stream>>>(
                        xr, W_u8, W_s1, W_s2, yr, nullptr, nullptr, tc, N, K, K);
                }
            } else {
                const dim3 grid(n_tiles, sk);
                if (tc <= 8) {
                    mxf4_j3_m32_fp16mma_decode_kernel<true, 8><<<grid, 128, 0, stream>>>(
                        xr, W_u8, W_s1, W_s2, yr, splitk_y_part, splitk_done_ctr, tc, N, K, k_per_split);
                } else {
                    mxf4_j3_m32_fp16mma_decode_kernel<true, 16><<<grid, 128, 0, stream>>>(
                        xr, W_u8, W_s1, W_s2, yr, splitk_y_part, splitk_done_ctr, tc, N, K, k_per_split);
                }
            }
        }
    }
}

} // namespace optc::kernels
