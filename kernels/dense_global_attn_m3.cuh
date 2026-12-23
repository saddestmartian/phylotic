#pragma once
// Wave M3 — Blackwell `sm_120a` Global NoPE Paged Attention Kernels (`kernels/dense_global_attn_m3.cuh`)
//
// Self-contained header (namespace `optc::kernels`), ZERO external kernel deps, `-rdc=false` safe
// (ALL `__global__` kernels are `static __global__`, 0 external kernel symbols), 0B spills/stack/lmem.
//
// Delivers:
//   - P0-1 (`OPTC_MUSE_GLOBAL_M3=1`, default ON):
//     KV-Shared Split-KV Tensor-Core FlashDecoding (`T=1..16`, `K8V8`, `K4V4`, `BF16`):
//       * `T == 1`: Dedicated warp-split-KV `NW=4` kernel with ZERO `__syncthreads()` in the KV loop!
//         Each warp processes all `gqa <= 16` Q-heads via `m16n8k32` INT8-TC (`838 TOPS` on RTX 5090:
//         `s8*s8` Q@K^T + `u8*s8` P@V for `K8V8`, `s8*u8` + `u8*u8` H128-rotated for `K4V4`) or
//         `m16n8k16` BF16-TC (`BF16`), with per-warp overlapped `cp.async.cg.L2::256B.L2::cache_hint`
//         (`L2::evict_first` so Global KV never evicts the 78 MiB SWA rings!) and 1.00x KV read!
//       * `T = 2..16`: Shared-KV `BQ=64`/`BQ=128` `BKV=64` K/V-overlapped Split-KV INT8/BF16-TC kernel
//         saturating all 170 SMs on RTX 5090 (dynamic `eff_sp` inside CUDA Graphs!) + PDL-overlapped
//         deterministic ascending-order `reduce_gate` (`10x` Graph `diff_bits == 0`).
//   - P0-3a (`OPTC_MUSE_GLOBAL_PREFILL_M3=1`, default ON):
//     * Warm suffix prefill (`T = 17..256`): Split-KV `BQ=128, BKV=64` saturating 170 SMs (`20x-100x`
//       vs Wave M2's 14-24 CTA starvation on `T=27..46 @ 64K`!).
//     * Cold long prefill (`T > 256`, or when scratch omitted): Direct fused-gate `BQ=128/64, BKV=64`
//       K/V-overlapped `cp.async` INT8-TC (`K8V8`/`K4V4`) / BF16-TC (`BF16`) with unmasked interior
//       fast-path and folded `LOG2E` `ex2.approx` softmax (`>= 2x-5x` vs Wave M2 `dense_global_prefill_tc`).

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
// Wave M3 Runtime Env Switches (default ON=1, cached once per process, CUDA-Graph safe)
// ============================================================================
inline bool& optc_muse_global_m3_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_GLOBAL_M3");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_muse_global_m3() noexcept { return optc_muse_global_m3_state(); }
inline void optc_set_muse_global_m3(bool en) noexcept { optc_muse_global_m3_state() = en; }

inline bool& optc_muse_global_prefill_m3_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_GLOBAL_PREFILL_M3");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_muse_global_prefill_m3() noexcept { return optc_muse_global_prefill_m3_state(); }
inline void optc_set_muse_global_prefill_m3(bool en) noexcept { optc_muse_global_prefill_m3_state() = en; }

// Wave M4-2c Runtime switch (`OPTC_MUSE_GLOBAL_PREFILL_M4`, default ON; cached once per process, CUDA-Graph safe)
inline bool& optc_muse_global_prefill_m4_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_GLOBAL_PREFILL_M4");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_muse_global_prefill_m4() noexcept { return optc_muse_global_prefill_m4_state(); }
inline void optc_set_muse_global_prefill_m4(bool en) noexcept { optc_muse_global_prefill_m4_state() = en; }

// Wave M7-2 Salvage Runtime switch (`OPTC_MUSE_M7_GLOB_V2`, default OFF=0; cached once per process, CUDA-Graph safe)
// Enables:
//   1. `K8V8`/`K4V4` M4-ported 2-stage double-buffered `BKV=64` Split-KV decode (`IS_TREE` & causal,
//      hoisted `page_id`, 2-way `m`-interleaving, unified 64-tok `P@V`, `mn > m` rescale guard,
//      `cvt.pack.sat.u8` P-pack, `L2`-cached for `q_blks > 1`, `S=42`).
//   2. `NVFP4-g16` `BQ=128` (`S=42`, `L2`-cached for `q_blks > 1`) + `BQ=256` tile-local FP16-accum
//      `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (419 TF TC) with safe Q head-scale clamping
//      and 32-tok FP32 `P@V` promotion (plus `T==1` double-buffered `NVFP4-g16`).
//   3. 512-CTA 4-warp cooperative Split-KV reduce for `T <= 32, S >= 16` (+0 B scratch, ~95% HBM/L2!).
inline bool& optc_muse_m7_glob_v2_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_M7_GLOB_V2");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_muse_m7_glob_v2() noexcept { return optc_muse_m7_glob_v2_state(); }
inline void optc_set_muse_m7_glob_v2(bool en) noexcept { optc_muse_m7_glob_v2_state() = en; }

// Legacy Wave M7-2 Iter-3 switch (`OPTC_MUSE_M7_GLOB_BQ256`, default OFF=0; kept for compatibility)
inline bool& optc_muse_m7_glob_bq256_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_M7_GLOB_BQ256");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_muse_m7_glob_bq256() noexcept { return optc_muse_m7_glob_bq256_state(); }
inline void optc_set_muse_m7_glob_bq256(bool en) noexcept { optc_muse_m7_glob_bq256_state() = en; }

inline bool optc_muse_global_m3_pdl() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_GLOBAL_M3_PDL");
        if (!v || !*v) v = std::getenv("OPTC_MUSE_T1_PDL");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

namespace dense_global_m3_detail {

static constexpr int    kHeadDim      = 128;
static constexpr int    kKvModeBf16   = 0;
static constexpr int    kKvModeK8V8   = 1;
static constexpr int    kKvModeK4V4   = 2;
static constexpr int    kKvModeNvfp4  = 3;
static constexpr float  kLog2e        = 1.44269504088896340736f;
static constexpr size_t kAlignBytes   = 256ULL;

constexpr inline size_t align_up_256(size_t n) noexcept {
    return (n + (kAlignBytes - 1ULL)) & ~(kAlignBytes - 1ULL);
}

// ============================================================================
// PDL Launch & Device Sync Helpers (sm_90+ / sm_120a)
// ============================================================================
inline bool pdl_supported() noexcept {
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
inline void launch_with_optional_pdl(
    bool enable_pdl,
    dim3 grid, dim3 block, size_t dynamic_smem_bytes, cudaStream_t st,
    KernelFn fn, Args... args
) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    if (enable_pdl && pdl_supported()) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = dynamic_smem_bytes;
        cfg.stream           = st;
        cfg.attrs            = attr;
        cfg.numAttrs         = 1;
        (void)cudaLaunchKernelEx(&cfg, fn, args...);
        return;
    }
#else
    (void)enable_pdl;
#endif
    fn<<<grid, block, dynamic_smem_bytes, st>>>(args...);
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// ============================================================================
// Blackwell sm_120a PTX Helpers (L2::evict_first cp.async, ex2, ldmatrix, mma)
// ============================================================================
__device__ __forceinline__ float ex2_approx_f32(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void cp_async_cg_16_stream(void* smem_dst, const void* gmem_src, uint64_t l2_pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    // Materialize `saddr` into a regular GPR so CUDA 13.2 sm_120a ptxas never folds a uniform-register
    // offset `[R+UR]` into `LDGSTS.E.BYPASS.LTC256B.128` alongside `desc[UR<even>]`.
    asm volatile("" : "+r"(saddr));
    asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "l"(l2_pol) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)l2_pol;
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("" : "+r"(saddr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    (void)l2_pol;
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_cached(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("" : "+r"(saddr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

template <bool STREAM_KV>
__device__ __forceinline__ void cp_async_saddr_16(uint32_t saddr, const void* gmem_src, uint64_t l2_pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (STREAM_KV) {
#if OPTC_ENABLE_L2_EVICT_FIRST
        asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                     :: "r"(saddr), "l"(gmem_src), "l"(l2_pol) : "memory");
#else
        (void)l2_pol;
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                     :: "r"(saddr), "l"(gmem_src) : "memory");
#endif
    } else {
        (void)l2_pol;
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                     :: "r"(saddr), "l"(gmem_src) : "memory");
    }
#else
    (void)saddr; (void)gmem_src; (void)l2_pol;
#endif
}

// Identity-shuffled SMEM load helper preventing sm_120a ptxas `[R+UR]` folding
__device__ __forceinline__ int32_t lds_s32_shfl(const int32_t* ptr, int lane) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t a = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(ptr)), lane);
    int32_t v;
    asm volatile("ld.shared.s32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
#else
    return *ptr;
#endif
}

// XOR-swizzled SMEM index helpers (ZERO bank conflicts!)
// - 128-byte rows (D=128 int8/uint8): 8 chunks of 16B per row
__device__ __forceinline__ int swz_i8_128_b(int row, int c16) {
    return (c16 ^ (row & 7)) << 4;
}
// - 128-byte rows indexed as 32 uint32_t (c4 = 0..31 -> c16 = c4 >> 2, sub = c4 & 3)
__device__ __forceinline__ int swz_i8_128_u32(int row, int c4) {
    return (((c4 >> 2) ^ (row & 7)) << 2) | (c4 & 3);
}
// - 256-byte rows (D=128 BF16): 16 chunks of 16B (8 BF16) per row
__device__ __forceinline__ int swz_bf16_128_chunk(int row, int c8) {
    return (c8 ^ (row & 7)) << 3;
}
// - 512-byte V_blk rows (128 u32 = 32 chunks of 16B) for m16n8k32 B-operand (0 bank conflicts!)
__device__ __forceinline__ int swz_vblk_u32(int blk, int d_chunk4) {
    return (d_chunk4 ^ ((blk & 3) << 1)) << 2;
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k32_s8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_s8_u8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_u8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_u8_u8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 419 TF FP16-accum Tensor Core MMA on Blackwell RTX 5090 sm_120a (2x throughput vs .f32 accum!)
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f2_f162_u32(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(h2_u32) : "f"(a), "f"(b));
    return h2_u32;
#else
    const __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_satf_u32(uint32_t b2_u32) {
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

__device__ __forceinline__ uint4 bf16x8_to_f16x8_satf_u4(uint4 b8) {
    uint4 out;
    out.x = bf16x2_to_f16x2_satf_u32(b8.x);
    out.y = bf16x2_to_f16x2_satf_u32(b8.y);
    out.z = bf16x2_to_f16x2_satf_u32(b8.z);
    out.w = bf16x2_to_f16x2_satf_u32(b8.w);
    return out;
}

// 1-instruction Blackwell `cvt.rn.f16x2.e4m3x2` broadcasting 1 E4M3FN byte to __half2(sc, sc)
__device__ __forceinline__ __half2 e4m3fn_byte_to_h2_splat(uint8_t sc_byte) {
    const uint16_t sc_pair = static_cast<uint16_t>(sc_byte) | (static_cast<uint16_t>(sc_byte) << 8);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_u32) : "h"(sc_pair));
    return *reinterpret_cast<const __half2*>(&h2_u32);
#else
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(sc_pair, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);
#endif
}

// Native Blackwell `cvt.rn.f16x2.e2m1x2` + `HMUL2`: unpack 8 E2M1 nibbles (1 uint32_t) * E4M3FN scale -> 8 bit-exact FP16!
// Note: E2M1 (3 sig bits) * E4M3FN (4 sig bits) <= 7 sig bits in [2^-10, 2688] -> 100% BIT-EXACT in FP16!
__device__ __forceinline__ uint4 nvfp4_u32_to_f16x8_scaled(uint32_t w4, __half2 sc_h2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    uint32_t h0, h1, h2, h3;
    asm("{ .reg .b8 __nv_b0, __nv_b1, __nv_b2, __nv_b3;\n"
        "  mov.b32 {__nv_b0, __nv_b1, __nv_b2, __nv_b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __nv_b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __nv_b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, __nv_b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, __nv_b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(w4));
    const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc_h2);
    const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc_h2);
    const __half2 p2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), sc_h2);
    const __half2 p3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), sc_h2);
#else
    const __half2 p0 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(w4 & 0xFFu), __NV_E2M1)), sc_h2);
    const __half2 p1 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w4 >> 8) & 0xFFu), __NV_E2M1)), sc_h2);
    const __half2 p2 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w4 >> 16) & 0xFFu), __NV_E2M1)), sc_h2);
    const __half2 p3 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w4 >> 24) & 0xFFu), __NV_E2M1)), sc_h2);
#endif
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&p0);
    out.y = *reinterpret_cast<const uint32_t*>(&p1);
    out.z = *reinterpret_cast<const uint32_t*>(&p2);
    out.w = *reinterpret_cast<const uint32_t*>(&p3);
    return out;
}

__device__ __forceinline__ uint32_t pack_f2_bf162_u32(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack4_s8_u32(float a, float b, float c, float d, float inv_sc) {
    const int i0 = max(-127, min(127, __float2int_rn(a * inv_sc)));
    const int i1 = max(-127, min(127, __float2int_rn(b * inv_sc)));
    const int i2 = max(-127, min(127, __float2int_rn(c * inv_sc)));
    const int i3 = max(-127, min(127, __float2int_rn(d * inv_sc)));
    return static_cast<uint32_t>((i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24));
}

__device__ __forceinline__ uint32_t quant_u8_clamped(float x) {
    const int v = __float2int_rn(x);
    return static_cast<uint32_t>(max(0, min(255, v)));
}

// Fast 6-instruction clamped u8x4 packing via `cvt.pack.sat.u8.s32.b32` (exact match to quant_u8_clamped!)
__device__ __forceinline__ uint32_t pack4_u8_cvt_sat(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int32_t ia = __float2int_rn(a);
    const int32_t ib = __float2int_rn(b);
    const int32_t ic = __float2int_rn(c);
    const int32_t id = __float2int_rn(d);
    uint32_t res = 0u;
    asm("cvt.pack.sat.u8.s32.b32 %0, %2, %1, %0;\n" : "+r"(res) : "r"(ic), "r"(id));
    asm("cvt.pack.sat.u8.s32.b32 %0, %2, %1, %0;\n" : "+r"(res) : "r"(ia), "r"(ib));
    return res;
#else
    return quant_u8_clamped(a)
         | (quant_u8_clamped(b) << 8)
         | (quant_u8_clamped(c) << 16)
         | (quant_u8_clamped(d) << 24);
#endif
}

__device__ __forceinline__ void quant_pack_p32_u8_with_inv_fast(
    const float (&p)[4][4],
    float inv_lo, float inv_hi,
    int lane, int t4,
    uint32_t (&pa)[4]
) {
    const int src0 = (lane & ~3) | ((t4 & 1) << 1);
    const int src1 = src0 | 1;
    const uint32_t perm = (t4 < 2) ? 0x5410u : 0x7632u;
    {
        const uint32_t w_lo = pack4_u8_cvt_sat(p[0][0] * inv_lo, p[0][1] * inv_lo, p[1][0] * inv_lo, p[1][1] * inv_lo);
        const uint32_t w_hi = pack4_u8_cvt_sat(p[0][2] * inv_hi, p[0][3] * inv_hi, p[1][2] * inv_hi, p[1][3] * inv_hi);
        const uint32_t lo0 = __shfl_sync(0xffffffffu, w_lo, src0);
        const uint32_t lo1 = __shfl_sync(0xffffffffu, w_lo, src1);
        const uint32_t hi0 = __shfl_sync(0xffffffffu, w_hi, src0);
        const uint32_t hi1 = __shfl_sync(0xffffffffu, w_hi, src1);
        pa[0] = __byte_perm(lo0, lo1, perm);
        pa[1] = __byte_perm(hi0, hi1, perm);
    }
    {
        const uint32_t w_lo = pack4_u8_cvt_sat(p[2][0] * inv_lo, p[2][1] * inv_lo, p[3][0] * inv_lo, p[3][1] * inv_lo);
        const uint32_t w_hi = pack4_u8_cvt_sat(p[2][2] * inv_hi, p[2][3] * inv_hi, p[3][2] * inv_hi, p[3][3] * inv_hi);
        const uint32_t lo0 = __shfl_sync(0xffffffffu, w_lo, src0);
        const uint32_t lo1 = __shfl_sync(0xffffffffu, w_lo, src1);
        const uint32_t hi0 = __shfl_sync(0xffffffffu, w_hi, src0);
        const uint32_t hi1 = __shfl_sync(0xffffffffu, w_hi, src1);
        pa[2] = __byte_perm(lo0, lo1, perm);
        pa[3] = __byte_perm(hi0, hi1, perm);
    }
}

// Unpack 4 offset-8 nibbles [1..15] in uint16_t into 4 uint8_t bytes in uint32_t
__device__ __forceinline__ uint32_t unpack4_u4_to_u8x4(uint32_t u16) {
    return (u16 & 0x000Fu)
         | ((u16 & 0x00F0u) << 4)
         | ((u16 & 0x0F00u) << 8)
         | ((u16 & 0xF000u) << 12);
}

// Exact orthogonal normalized Sylvester Walsh-Hadamard Transform H128 (`H128^T = H128, H128*H128 = I`)
__device__ __forceinline__ void wht128_warp_4(float (&v)[4], int lane) {
    {
        const float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
        v[0] = a0 + b0; v[1] = a0 - b0;
        v[2] = a1 + b1; v[3] = a1 - b1;
    }
    {
        const float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
        v[0] = a0 + b0; v[2] = a0 - b0;
        v[1] = a1 + b1; v[3] = a1 - b1;
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;
}

// Deterministic dynamic effective split count (shared between split & reduce kernels, 100% Graph-safe!)
// Floor division ensures every active split receives >= min_blks_per_split blocks AND guarantees
// eff_sp == 1 for short contexts (causal_len <= 124 with min_blks=16) so T=1 and T=2..16 match bit-for-bit!
__device__ __forceinline__ int compute_eff_splits(int max_causal_len, int S_launch, int min_blks_per_split) {
    const int total_blks = (max_causal_len + 3) >> 2;
    const int want = total_blks / min_blks_per_split;
    return max(1, min(S_launch, want));
}

// Pack 32-token P*vsc weights (4 n8-tiles x 2 rows per lane) into m16n8k32 A-fragment `pa[4]`
// using 2 shuffles + PRMT (ZERO SMEM!)
__device__ __forceinline__ void quant_pack_p32_u8(
    const float (&p)[4][4],       // p[m=0..3][0..3] (already multiplied by vsc!)
    int lane, int t4,
    uint32_t (&pa)[4],
    float& out_sc_lo,
    float& out_sc_hi
) {
    float pmax_lo = 0.0f;
    float pmax_hi = 0.0f;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        pmax_lo = fmaxf(pmax_lo, fmaxf(p[m][0], p[m][1]));
        pmax_hi = fmaxf(pmax_hi, fmaxf(p[m][2], p[m][3]));
    }
    pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xffffffffu, pmax_lo, 1));
    pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xffffffffu, pmax_lo, 2));
    pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xffffffffu, pmax_hi, 1));
    pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xffffffffu, pmax_hi, 2));

    const float inv_lo = (pmax_lo > 0.0f) ? (255.0f / pmax_lo) : 0.0f;
    const float inv_hi = (pmax_hi > 0.0f) ? (255.0f / pmax_hi) : 0.0f;
    out_sc_lo = pmax_lo * (1.0f / 255.0f);
    out_sc_hi = pmax_hi * (1.0f / 255.0f);

    const int src0 = (lane & ~3) | ((t4 & 1) << 1);
    const int src1 = src0 | 1;
    const uint32_t perm = (t4 < 2) ? 0x5410u : 0x7632u;

    // Tokens 0..15 -> pa[0] (row g), pa[1] (row g+8)
    {
        const uint32_t w_lo = quant_u8_clamped(p[0][0] * inv_lo)
                            | (quant_u8_clamped(p[0][1] * inv_lo) << 8)
                            | (quant_u8_clamped(p[1][0] * inv_lo) << 16)
                            | (quant_u8_clamped(p[1][1] * inv_lo) << 24);
        const uint32_t w_hi = quant_u8_clamped(p[0][2] * inv_hi)
                            | (quant_u8_clamped(p[0][3] * inv_hi) << 8)
                            | (quant_u8_clamped(p[1][2] * inv_hi) << 16)
                            | (quant_u8_clamped(p[1][3] * inv_hi) << 24);
        const uint32_t lo0 = __shfl_sync(0xffffffffu, w_lo, src0);
        const uint32_t lo1 = __shfl_sync(0xffffffffu, w_lo, src1);
        const uint32_t hi0 = __shfl_sync(0xffffffffu, w_hi, src0);
        const uint32_t hi1 = __shfl_sync(0xffffffffu, w_hi, src1);
        pa[0] = __byte_perm(lo0, lo1, perm);
        pa[1] = __byte_perm(hi0, hi1, perm);
    }
    // Tokens 16..31 -> pa[2] (row g), pa[3] (row g+8)
    {
        const uint32_t w_lo = quant_u8_clamped(p[2][0] * inv_lo)
                            | (quant_u8_clamped(p[2][1] * inv_lo) << 8)
                            | (quant_u8_clamped(p[3][0] * inv_lo) << 16)
                            | (quant_u8_clamped(p[3][1] * inv_lo) << 24);
        const uint32_t w_hi = quant_u8_clamped(p[2][2] * inv_hi)
                            | (quant_u8_clamped(p[2][3] * inv_hi) << 8)
                            | (quant_u8_clamped(p[3][2] * inv_hi) << 16)
                            | (quant_u8_clamped(p[3][3] * inv_hi) << 24);
        const uint32_t lo0 = __shfl_sync(0xffffffffu, w_lo, src0);
        const uint32_t lo1 = __shfl_sync(0xffffffffu, w_lo, src1);
        const uint32_t hi0 = __shfl_sync(0xffffffffu, w_hi, src0);
        const uint32_t hi1 = __shfl_sync(0xffffffffu, w_hi, src1);
        pa[2] = __byte_perm(lo0, lo1, perm);
        pa[3] = __byte_perm(hi0, hi1, perm);
    }
}

// ============================================================================
// Scratch Partitioning Helper (256B aligned)
// ============================================================================
struct ScratchViews {
    float* part_m;
    float* part_l;
    float* part_o;
};

inline size_t scratch_bytes_for_ts(size_t ts, int Hq) noexcept {
    const size_t ml_bytes = align_up_256(ts * static_cast<size_t>(Hq) * sizeof(float));
    const size_t o_bytes  = align_up_256(ts * static_cast<size_t>(Hq) * static_cast<size_t>(kHeadDim) * sizeof(float));
    return ml_bytes * 2ULL + o_bytes;
}

inline int max_splits_fitting_scratch(int T, int Hq, size_t scratch_bytes) noexcept {
    if (T <= 0 || Hq <= 0 || scratch_bytes < 768ULL) return 0;
    const size_t per_s_approx = static_cast<size_t>(T) * static_cast<size_t>(Hq) * (2ULL + kHeadDim) * sizeof(float);
    if (per_s_approx == 0ULL) return 0;
    size_t s = scratch_bytes / per_s_approx;
    while (s > 0 && scratch_bytes_for_ts(static_cast<size_t>(T) * s, Hq) > scratch_bytes) {
        --s;
    }
    return (s > 512ULL) ? 512 : static_cast<int>(s);
}

inline ScratchViews bind_scratch(void* base, int T, int Hq, int S) noexcept {
    const size_t ts = static_cast<size_t>(T) * static_cast<size_t>(S);
    const size_t ml_bytes = align_up_256(ts * static_cast<size_t>(Hq) * sizeof(float));
    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    ScratchViews v;
    v.part_m = reinterpret_cast<float*>(p);
    v.part_l = reinterpret_cast<float*>(p + ml_bytes);
    v.part_o = reinterpret_cast<float*>(p + ml_bytes * 2ULL);
    return v;
}

// ============================================================================
// KERNEL 1: Dedicated `T == 1` Warp-Split-KV INT8-TC Kernel (`K8V8` & `K4V4`)
//   - NW = 4 warps (128 threads/CTA), ZERO `__syncthreads()` in the main KV loop!
//   - Each warp processes ALL `<= 16` GQA heads on its own strided 32-token (8-block) chunks.
//   - Per-warp K/V overlapped `cp.async.cg.L2::256B.L2::cache_hint` (`L2::evict_first`) for K8V8,
//     and 256B-coalesced `ldg_stream` nibble unpack for K4V4.
//   - `m16n8k32` INT8-TC (`838 TOPS`) for BOTH `Q@K^T` and `P@V`!
//   - Deterministic ascending 4-warp merge in epilogue + PDL trigger.
// ============================================================================
template <int KV_MODE, int NW = 4>
static __global__ __launch_bounds__(NW * 32, 2)
void dense_global_m3_t1_i8_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [1, Hq, 128]
    const uint32_t*      __restrict__ KV_pages_q, // K8V8: [P,Hkv,128,256] | K4V4: [P,Hkv,128,128]
    const float*         __restrict__ KV_pages_sc,// [P, Hkv, 128, 8]
    const int32_t*       __restrict__ page_table, // [max_pages]
    const int32_t*       __restrict__ pos_ids,    // [1]
    float*               __restrict__ part_m,     // [1, Hq, S_SPLITS] (log2 scale!)
    float*               __restrict__ part_l,     // [1, Hq, S_SPLITS]
    float*               __restrict__ part_o,     // [1, Hq, S_SPLITS, 128]
    int Hq, int Hkv, int S_SPLITS, int min_blks_per_split, float scale
) {
    constexpr int D = kHeadDim;
    const int sp     = static_cast<int>(blockIdx.x);
    const int gqa    = Hq / Hkv;
    const int q_grps = (gqa + 15) >> 4;
    const int hkv    = static_cast<int>(blockIdx.y) / q_grps;
    const int q_grp  = static_cast<int>(blockIdx.y) - hkv * q_grps;
    if (hkv >= Hkv || sp >= S_SPLITS) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int q_row_base = q_grp * 16;
    const int q_rows_cnt = min(16, gqa - q_row_base);

    const int causal_len = __ldg(pos_ids) + 1;
    const int total_blks = (causal_len + 3) >> 2;
    const int eff_sp     = compute_eff_splits(causal_len, S_SPLITS, min_blks_per_split);

    if (sp >= eff_sp || total_blks <= 0) {
        if (tid < q_rows_cnt) {
            const int hq = hkv * gqa + q_row_base + tid;
            part_l[static_cast<size_t>(hq) * S_SPLITS + sp] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    const int b_chunk = (total_blks + eff_sp - 1) / eff_sp;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);
    if (blk_beg >= blk_end) {
        if (tid < q_rows_cnt) {
            const int hq = hkv * gqa + q_row_base + tid;
            part_l[static_cast<size_t>(hq) * S_SPLITS + sp] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // Total static SMEM: 33,856 B (~33 KiB -> 2 CTAs/SM on RTX 5090!)
    __shared__ union {
        struct {
            alignas(16) uint8_t  k[NW][32][D];    // 16,384 B (4 KiB/warp, XOR-swizzled)
            alignas(16) uint32_t v[NW][8][D];     // 16,384 B (4 KiB/warp, XOR-swizzled)
        } kv;
        alignas(16) uint8_t q_i8[16][D];          // 2,048 B (prologue)
        alignas(16) float   ep_o[NW][16][D];      // 32,768 B (epilogue 4-warp merge!)
    } sh;
    __shared__ alignas(16) float   sh_ksc[NW][32];
    __shared__ alignas(16) float   sh_vsc[NW][32];
    __shared__ alignas(16) float   sh_qsc_hi[16];
    __shared__ alignas(16) float   sh_qsc_lo[16];
    __shared__ alignas(16) int32_t sh_qbias_hi[16];
    __shared__ alignas(16) int32_t sh_qbias_lo[16];
    __shared__ alignas(16) float   sh_ep_m[NW][16];
    __shared__ alignas(16) float   sh_ep_l[NW][16];

    // 1. Prologue: 2-term Q_i8 (`Q = qsc_hi*Q_hi + qsc_lo*Q_lo`, 14-bit mantissa -> FP32-exact Q@K^T!)
    uint32_t qa_hi[4][4];
    uint32_t qa_lo[4][4];
    {
        const int d0   = lane * 4;
        const int rq   = lane & 15;
        const int cq_h = lane >> 4;
        uint32_t q8_lo_reg[4] = {0u, 0u, 0u, 0u};

        // Pass A: compute Q_hi -> sh.q_i8, cache Q_lo in registers (4 rows/warp for NW=4)
        for (int idx_r = 0; idx_r < 16 / NW; ++idx_r) {
            const int r = wp + idx_r * NW;
            uint32_t q8_hi = 0u, q8_lo = 0u;
            float qsc_hi_eff = 0.0f, qsc_lo_eff = 0.0f;
            int32_t qbias_hi = 0, qbias_lo = 0;
            if (r < q_rows_cnt) {
                const int hq = hkv * gqa + q_row_base + r;
                const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(Q + static_cast<size_t>(hq) * D + d0));
                const auto* qb   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                const float2 f0  = __bfloat1622float2(qb[0]);
                const float2 f1  = __bfloat1622float2(qb[1]);
                float qf[4] = {f0.x, f0.y, f1.x, f1.y};
                if constexpr (KV_MODE == kKvModeK4V4) {
                    wht128_warp_4(qf, lane);
                }
                float amax_hi = fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])), fmaxf(fabsf(qf[2]), fabsf(qf[3])));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xffffffffu, amax_hi, off));
                const float sc_hi = fmaxf(amax_hi * (1.0f / 127.0f), 1e-12f);
                qsc_hi_eff = sc_hi * scale * kLog2e;
                q8_hi = pack4_s8_u32(qf[0], qf[1], qf[2], qf[3], 1.0f / sc_hi);

                float qr[4] = {
                    qf[0] - static_cast<float>(static_cast<int8_t>(q8_hi & 0xFFu)) * sc_hi,
                    qf[1] - static_cast<float>(static_cast<int8_t>((q8_hi >> 8) & 0xFFu)) * sc_hi,
                    qf[2] - static_cast<float>(static_cast<int8_t>((q8_hi >> 16) & 0xFFu)) * sc_hi,
                    qf[3] - static_cast<float>(static_cast<int8_t>((q8_hi >> 24) & 0xFFu)) * sc_hi
                };
                float amax_lo = fmaxf(fmaxf(fabsf(qr[0]), fabsf(qr[1])), fmaxf(fabsf(qr[2]), fabsf(qr[3])));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xffffffffu, amax_lo, off));
                const float sc_lo = fmaxf(amax_lo * (1.0f / 127.0f), 1e-12f);
                qsc_lo_eff = sc_lo * scale * kLog2e;
                q8_lo = pack4_s8_u32(qr[0], qr[1], qr[2], qr[3], 1.0f / sc_lo);

                if constexpr (KV_MODE == kKvModeK4V4) {
                    int32_t s_hi = __dp4a(static_cast<int32_t>(q8_hi), 0x01010101, 0);
                    int32_t s_lo = __dp4a(static_cast<int32_t>(q8_lo), 0x01010101, 0);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
                        s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
                    }
                    qbias_hi = s_hi * 8;
                    qbias_lo = s_lo * 8;
                }
            }
            reinterpret_cast<uint32_t*>(sh.q_i8[r])[swz_i8_128_u32(r, lane)] = q8_hi;
            q8_lo_reg[idx_r] = q8_lo;
            if (lane == 0) {
                sh_qsc_hi[r]   = qsc_hi_eff;
                sh_qsc_lo[r]   = qsc_lo_eff;
                sh_qbias_hi[r] = qbias_hi;
                sh_qbias_lo[r] = qbias_lo;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.q_i8[rq][swz_i8_128_b(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], aq);
        }
        __syncthreads();

        // Pass B: stage Q_lo into the same sh.q_i8 -> ldmatrix into qa_lo[4][4]
        for (int idx_r = 0; idx_r < 16 / NW; ++idx_r) {
            const int r = wp + idx_r * NW;
            reinterpret_cast<uint32_t*>(sh.q_i8[r])[swz_i8_128_u32(r, lane)] = q8_lo_reg[idx_r];
        }
        __syncthreads();
        #pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.q_i8[rq][swz_i8_128_b(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], aq);
        }
    }
    const float   qsc_hi_0   = sh_qsc_hi[g];
    const float   qsc_hi_1   = sh_qsc_hi[g + 8];
    const float   qsc_lo_0   = sh_qsc_lo[g];
    const float   qsc_lo_1   = sh_qsc_lo[g + 8];
    const int32_t qbias_hi_0 = sh_qbias_hi[g];
    const int32_t qbias_hi_1 = sh_qbias_hi[g + 8];
    const int32_t qbias_lo_0 = sh_qbias_lo[g];
    const int32_t qbias_lo_1 = sh_qbias_lo[g + 8];
    __syncthreads(); // Free sh.q_i8 before warps write sh.kv!

    // 2. Main Per-Warp Independent KV Loop (ZERO `__syncthreads()` inside!)
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int rk    = lane & 7;
    const int ck_h  = (lane >> 3) & 1;
    const int k_tok = lane >> 3;  // 0..3
    const int k_c16 = lane & 7;   // 0..7

    const int n_blks_sp = blk_end - blk_beg;
    const int n_chunks  = (n_blks_sp + 7) >> 3; // 8-block (32-token) chunks in this split
    const int kv_end_sp = min(blk_end << 2, causal_len);

    auto issue_k_k8v8 = [&](int chunk_blk0) {
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int bi = chunk_blk0 + b;
            const int tk = b * 4 + k_tok;
            uint8_t* dst = &sh.kv.k[wp][tk][swz_i8_128_b(tk, k_c16)];
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                const uint32_t* src = KV_pages_q + blk_idx * 256 + k_tok * 32 + k_c16 * 4;
                cp_async_cg_16_stream(dst, src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int bi = chunk_blk0 + lane;
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                cp_async_cg_16_stream(&sh_ksc[wp][lane * 4], KV_pages_sc + blk_idx * 8, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(&sh_ksc[wp][lane * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    auto issue_v_k8v8 = [&](int chunk_blk0) {
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int bi = chunk_blk0 + b;
            uint32_t* dst = &sh.kv.v[wp][b][swz_vblk_u32(b, lane)];
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                const uint32_t* src = KV_pages_q + blk_idx * 256 + 128 + lane * 4;
                cp_async_cg_16_stream(dst, src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int bi = chunk_blk0 + lane;
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                cp_async_cg_16_stream(&sh_vsc[wp][lane * 4], KV_pages_sc + blk_idx * 8 + 4, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(&sh_vsc[wp][lane * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    auto load_kv_k4v4 = [&](int chunk_blk0) {
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int bi = chunk_blk0 + b;
            const int tk = b * 4 + k_tok;
            uint8_t* k_dst = &sh.kv.k[wp][tk][swz_i8_128_b(tk, k_c16)];
            uint32_t* v_dst = &sh.kv.v[wp][b][swz_vblk_u32(b, lane)];
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                const uint32_t* blk_u32 = KV_pages_q + blk_idx * 128;

                // K_u4: 256B coalesced load (uint2/lane -> 16 nibbles -> 16 u8 -> 1 uint4 SMEM store!)
                const uint2 ku2 = ldg_stream_u2(reinterpret_cast<const uint2*>(blk_u32) + lane, l2_pol);
                uint4 k_unp;
                k_unp.x = unpack4_u4_to_u8x4(ku2.x & 0xFFFFu);
                k_unp.y = unpack4_u4_to_u8x4(ku2.x >> 16);
                k_unp.z = unpack4_u4_to_u8x4(ku2.y & 0xFFFFu);
                k_unp.w = unpack4_u4_to_u8x4(ku2.y >> 16);
                *reinterpret_cast<uint4*>(k_dst) = k_unp;

                // V_u4: 4 x 64B coalesced u16 loads -> 4x4 nibble transpose -> 1 uint4 SMEM store!
                const uint16_t* v_u16 = reinterpret_cast<const uint16_t*>(blk_u32 + 64);
                const uint32_t v0 = ldg_stream_u16(v_u16 + 0 * 32 + lane, l2_pol);
                const uint32_t v1 = ldg_stream_u16(v_u16 + 1 * 32 + lane, l2_pol);
                const uint32_t v2 = ldg_stream_u16(v_u16 + 2 * 32 + lane, l2_pol);
                const uint32_t v3 = ldg_stream_u16(v_u16 + 3 * 32 + lane, l2_pol);
                uint4 v_unp;
                v_unp.x = (v0 & 0xFu) | ((v1 & 0xFu) << 8) | ((v2 & 0xFu) << 16) | ((v3 & 0xFu) << 24);
                v_unp.y = ((v0 >> 4) & 0xFu) | (((v1 >> 4) & 0xFu) << 8) | (((v2 >> 4) & 0xFu) << 16) | (((v3 >> 4) & 0xFu) << 24);
                v_unp.z = ((v0 >> 8) & 0xFu) | (((v1 >> 8) & 0xFu) << 8) | (((v2 >> 8) & 0xFu) << 16) | (((v3 >> 8) & 0xFu) << 24);
                v_unp.w = ((v0 >> 12) & 0xFu) | (((v1 >> 12) & 0xFu) << 8) | (((v2 >> 12) & 0xFu) << 16) | (((v3 >> 12) & 0xFu) << 24);
                *reinterpret_cast<uint4*>(v_dst) = v_unp;
            } else {
                *reinterpret_cast<uint4*>(k_dst) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(v_dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int bi = chunk_blk0 + lane;
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                *reinterpret_cast<uint4*>(&sh_ksc[wp][lane * 4]) =
                    ldg_stream_u4(reinterpret_cast<const uint4*>(KV_pages_sc + blk_idx * 8), l2_pol);
                *reinterpret_cast<uint4*>(&sh_vsc[wp][lane * 4]) =
                    ldg_stream_u4(reinterpret_cast<const uint4*>(KV_pages_sc + blk_idx * 8 + 4), l2_pol);
            } else {
                *reinterpret_cast<uint4*>(&sh_ksc[wp][lane * 4]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_vsc[wp][lane * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncwarp();
    };

    if constexpr (KV_MODE == kKvModeK8V8) {
        if (wp < n_chunks) {
            issue_k_k8v8(blk_beg + wp * 8);
            cp_async_wait_all();
            __syncwarp();
        }
    }

    for (int ci = wp; ci < n_chunks; ci += NW) {
        const int chunk_blk0 = blk_beg + ci * 8;
        const int tile_kv0   = chunk_blk0 << 2;
        const int tile_n     = min(32, kv_end_sp - tile_kv0);

        if constexpr (KV_MODE == kKvModeK8V8) {
            // Overlap V[cur] load with Q@K^T + Softmax!
            issue_v_k8v8(chunk_blk0);
        } else {
            load_kv_k4v4(chunk_blk0);
        }

        // 2-Term Q[16, 128] @ K[32, 128]^T -> id_hi[4][4] + id_lo[4][4] (14-bit precision!)
        int32_t id_hi[4][4] = {};
        int32_t id_lo[4][4] = {};
        #pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[wp][r_k][swz_i8_128_b(r_k, kd * 2 + ck_h)]));
                ldmatrix_x2(b0, b1, ak);
                if constexpr (KV_MODE == kKvModeK8V8) {
                    mma_m16n8k32_s8_s8(id_hi[nt][0], id_hi[nt][1], id_hi[nt][2], id_hi[nt][3],
                                       qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b0, b1);
                    mma_m16n8k32_s8_s8(id_lo[nt][0], id_lo[nt][1], id_lo[nt][2], id_lo[nt][3],
                                       qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b0, b1);
                } else {
                    mma_m16n8k32_s8_u8(id_hi[nt][0], id_hi[nt][1], id_hi[nt][2], id_hi[nt][3],
                                       qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b0, b1);
                    mma_m16n8k32_s8_u8(id_lo[nt][0], id_lo[nt][1], id_lo[nt][2], id_lo[nt][3],
                                       qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b0, b1);
                }
            }
        }

        // Dequant 2-term scores (already in log2 scale!) + exact causal mask + online softmax
        float s[4][4];
        float mt_lo = -1e30f;
        float mt_hi = -1e30f;
        if (tile_n == 32) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tk0 = nt * 8 + t4 * 2;
                const float ksc0 = sh_ksc[wp][tk0];
                const float ksc1 = sh_ksc[wp][tk0 + 1];
                if constexpr (KV_MODE == kKvModeK8V8) {
                    s[nt][0] = fmaf(static_cast<float>(id_lo[nt][0]), qsc_lo_0, static_cast<float>(id_hi[nt][0]) * qsc_hi_0) * ksc0;
                    s[nt][1] = fmaf(static_cast<float>(id_lo[nt][1]), qsc_lo_0, static_cast<float>(id_hi[nt][1]) * qsc_hi_0) * ksc1;
                    s[nt][2] = fmaf(static_cast<float>(id_lo[nt][2]), qsc_lo_1, static_cast<float>(id_hi[nt][2]) * qsc_hi_1) * ksc0;
                    s[nt][3] = fmaf(static_cast<float>(id_lo[nt][3]), qsc_lo_1, static_cast<float>(id_hi[nt][3]) * qsc_hi_1) * ksc1;
                } else {
                    s[nt][0] = fmaf(static_cast<float>(id_lo[nt][0] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[nt][0] - qbias_hi_0) * qsc_hi_0) * ksc0;
                    s[nt][1] = fmaf(static_cast<float>(id_lo[nt][1] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[nt][1] - qbias_hi_0) * qsc_hi_0) * ksc1;
                    s[nt][2] = fmaf(static_cast<float>(id_lo[nt][2] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[nt][2] - qbias_hi_1) * qsc_hi_1) * ksc0;
                    s[nt][3] = fmaf(static_cast<float>(id_lo[nt][3] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[nt][3] - qbias_hi_1) * qsc_hi_1) * ksc1;
                }
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tk0 = nt * 8 + t4 * 2;
                const int tk1 = tk0 + 1;
                const float ksc0 = sh_ksc[wp][tk0];
                const float ksc1 = sh_ksc[wp][tk1];
                const bool v0 = (tk0 < tile_n);
                const bool v1 = (tk1 < tile_n);
                if constexpr (KV_MODE == kKvModeK8V8) {
                    s[nt][0] = v0 ? (fmaf(static_cast<float>(id_lo[nt][0]), qsc_lo_0, static_cast<float>(id_hi[nt][0]) * qsc_hi_0) * ksc0) : -1e30f;
                    s[nt][1] = v1 ? (fmaf(static_cast<float>(id_lo[nt][1]), qsc_lo_0, static_cast<float>(id_hi[nt][1]) * qsc_hi_0) * ksc1) : -1e30f;
                    s[nt][2] = v0 ? (fmaf(static_cast<float>(id_lo[nt][2]), qsc_lo_1, static_cast<float>(id_hi[nt][2]) * qsc_hi_1) * ksc0) : -1e30f;
                    s[nt][3] = v1 ? (fmaf(static_cast<float>(id_lo[nt][3]), qsc_lo_1, static_cast<float>(id_hi[nt][3]) * qsc_hi_1) * ksc1) : -1e30f;
                } else {
                    s[nt][0] = v0 ? (fmaf(static_cast<float>(id_lo[nt][0] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[nt][0] - qbias_hi_0) * qsc_hi_0) * ksc0) : -1e30f;
                    s[nt][1] = v1 ? (fmaf(static_cast<float>(id_lo[nt][1] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[nt][1] - qbias_hi_0) * qsc_hi_0) * ksc1) : -1e30f;
                    s[nt][2] = v0 ? (fmaf(static_cast<float>(id_lo[nt][2] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[nt][2] - qbias_hi_1) * qsc_hi_1) * ksc0) : -1e30f;
                    s[nt][3] = v1 ? (fmaf(static_cast<float>(id_lo[nt][3] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[nt][3] - qbias_hi_1) * qsc_hi_1) * ksc1) : -1e30f;
                }
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        }

        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const bool any_lo = (mt_lo > -1e29f);
        const bool any_hi = (mt_hi > -1e29f);
        const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
        const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
        const float al_lo = any_lo ? ((l_lo > 0.0f) ? ex2_approx_f32(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi = any_hi ? ((l_hi > 0.0f) ? ex2_approx_f32(m_hi - mn_hi) : 0.0f) : 1.0f;

        if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                o[dt][2] *= al_hi; o[dt][3] *= al_hi;
            }
        }

        if constexpr (KV_MODE == kKvModeK8V8) {
            cp_async_wait_all();
            __syncwarp();
        }

        // Compute exp2 probabilities, update l/m, fold V_sc, quantize P_u8[16, 32]
        float ps_lo = 0.0f, ps_hi = 0.0f;
        float pv[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tk0 = nt * 8 + t4 * 2;
            const float vsc0 = sh_vsc[wp][tk0];
            const float vsc1 = sh_vsc[wp][tk0 + 1];
            const float p0 = (s[nt][0] > -1e29f) ? ex2_approx_f32(s[nt][0] - mn_lo) : 0.0f;
            const float p1 = (s[nt][1] > -1e29f) ? ex2_approx_f32(s[nt][1] - mn_lo) : 0.0f;
            const float p2 = (s[nt][2] > -1e29f) ? ex2_approx_f32(s[nt][2] - mn_hi) : 0.0f;
            const float p3 = (s[nt][3] > -1e29f) ? ex2_approx_f32(s[nt][3] - mn_hi) : 0.0f;
            ps_lo += p0 + p1;
            ps_hi += p2 + p3;
            pv[nt][0] = p0 * vsc0;
            pv[nt][1] = p1 * vsc1;
            pv[nt][2] = p2 * vsc0;
            pv[nt][3] = p3 * vsc1;
        }
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
        if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

        uint32_t pa[4];
        float sc_plo, sc_phi;
        quant_pack_p32_u8(pv, lane, t4, pa, sc_plo, sc_phi);

        int32_t pbias_lo = 0, pbias_hi = 0;
        if constexpr (KV_MODE == kKvModeK4V4) {
            uint32_t sum_lo = __dp4a(pa[0], 0x01010101u, 0u) + __dp4a(pa[2], 0x01010101u, 0u);
            uint32_t sum_hi = __dp4a(pa[1], 0x01010101u, 0u) + __dp4a(pa[3], 0x01010101u, 0u);
            sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 1);
            sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
            sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 1);
            sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
            pbias_lo = static_cast<int32_t>(sum_lo * 8u);
            pbias_hi = static_cast<int32_t>(sum_hi * 8u);
        }

        // Overlap K[next] load with P@V!
        if constexpr (KV_MODE == kKvModeK8V8) {
            if (ci + NW < n_chunks) {
                issue_k_k8v8(blk_beg + (ci + NW) * 8);
            }
        }

        // O[16, 128] += P_u8[16, 32] @ V[32, 128]
        const int b0_idx = t4;
        const int b1_idx = t4 + 4;
        const int g_hi   = g >> 2;
        const int g_lo   = g & 3;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_chunk4 = dt * 2 + g_hi;
            const int swz_c    = swz_vblk_u32(t4, d_chunk4) + g_lo;
            const uint32_t vb0 = sh.kv.v[wp][b0_idx][swz_c];
            const uint32_t vb1 = sh.kv.v[wp][b1_idx][swz_c];
            int32_t dv[4] = {0, 0, 0, 0};
            if constexpr (KV_MODE == kKvModeK8V8) {
                mma_m16n8k32_u8_s8(dv[0], dv[1], dv[2], dv[3], pa[0], pa[1], pa[2], pa[3], vb0, vb1);
                o[dt][0] = fmaf(static_cast<float>(dv[0]), sc_plo, o[dt][0]);
                o[dt][1] = fmaf(static_cast<float>(dv[1]), sc_plo, o[dt][1]);
                o[dt][2] = fmaf(static_cast<float>(dv[2]), sc_phi, o[dt][2]);
                o[dt][3] = fmaf(static_cast<float>(dv[3]), sc_phi, o[dt][3]);
            } else {
                mma_m16n8k32_u8_u8(dv[0], dv[1], dv[2], dv[3], pa[0], pa[1], pa[2], pa[3], vb0, vb1);
                o[dt][0] = fmaf(static_cast<float>(dv[0] - pbias_lo), sc_plo, o[dt][0]);
                o[dt][1] = fmaf(static_cast<float>(dv[1] - pbias_lo), sc_plo, o[dt][1]);
                o[dt][2] = fmaf(static_cast<float>(dv[2] - pbias_hi), sc_phi, o[dt][2]);
                o[dt][3] = fmaf(static_cast<float>(dv[3] - pbias_hi), sc_phi, o[dt][3]);
            }
        }

        if constexpr (KV_MODE == kKvModeK8V8) {
            if (ci + NW < n_chunks) {
                cp_async_wait_all();
                __syncwarp();
            }
        }
    }

    // 3. Epilogue: deterministic ascending merge across NW warps -> write (part_m, part_l, part_o)
    __syncthreads();
    if (t4 == 0) {
        sh_ep_m[wp][g]     = m_lo;
        sh_ep_l[wp][g]     = l_lo;
        sh_ep_m[wp][g + 8] = m_hi;
        sh_ep_l[wp][g + 8] = l_hi;
    }
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        sh.ep_o[wp][g][dt * 8 + t4 * 2 + 0]     = o[dt][0];
        sh.ep_o[wp][g][dt * 8 + t4 * 2 + 1]     = o[dt][1];
        sh.ep_o[wp][g + 8][dt * 8 + t4 * 2 + 0] = o[dt][2];
        sh.ep_o[wp][g + 8][dt * 8 + t4 * 2 + 1] = o[dt][3];
    }
    __syncthreads();

    const int d0 = lane * 4;
    for (int r = wp; r < q_rows_cnt; r += NW) {
        float mt = -1e30f;
        float lt = 0.0f;
        float ot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float lw = sh_ep_l[w][r];
            if (lw <= 0.0f) continue;
            const float mw = sh_ep_m[w][r];
            const float4 ov = *reinterpret_cast<const float4*>(&sh.ep_o[w][r][d0]);
            const float mn = fmaxf(mt, mw);
            const float al = (lt > 0.0f) ? ex2_approx_f32(mt - mn) : 0.0f;
            const float bt = ex2_approx_f32(mw - mn);
            ot[0] = fmaf(bt, ov.x, ot[0] * al);
            ot[1] = fmaf(bt, ov.y, ot[1] * al);
            ot[2] = fmaf(bt, ov.z, ot[2] * al);
            ot[3] = fmaf(bt, ov.w, ot[3] * al);
            lt = lt * al + lw * bt;
            mt = mn;
        }
        const int hq = hkv * gqa + q_row_base + r;
        const size_t sp_idx = static_cast<size_t>(hq) * S_SPLITS + sp;
        if (lane == 0) {
            part_m[sp_idx] = mt;
            part_l[sp_idx] = lt;
        }
        *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(ot[0], ot[1], ot[2], ot[3]);
    }
    pdl_trigger();
}

// ============================================================================
// KERNEL 2: Dedicated `T == 1` Warp-Split-KV BF16-TC Kernel (`BF16`)
//   - NW = 4 warps (128 threads/CTA), ZERO `__syncthreads()` in the main KV loop!
//   - Per-warp K/V overlapped `cp.async.cg.L2::256B.L2::cache_hint` (`L2::evict_first`)
//     on `16`-token chunks -> `m16n8k16` BF16-TC!
// ============================================================================
template <int NW = 4>
static __global__ __launch_bounds__(NW * 32, 2)
void dense_global_m3_t1_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,            // [1, Hq, 128]
    const __nv_bfloat16* __restrict__ K_pages_bf16, // [P, Hkv, 512, 128]
    const __nv_bfloat16* __restrict__ V_pages_bf16, // [P, Hkv, 512, 128]
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [1]
    float*               __restrict__ part_m,       // [1, Hq, S_SPLITS] (log2 scale!)
    float*               __restrict__ part_l,       // [1, Hq, S_SPLITS]
    float*               __restrict__ part_o,       // [1, Hq, S_SPLITS, 128]
    int Hq, int Hkv, int S_SPLITS, int min_blks_per_split, float scale
) {
    constexpr int D = kHeadDim;
    const int sp     = static_cast<int>(blockIdx.x);
    const int gqa    = Hq / Hkv;
    const int q_grps = (gqa + 15) >> 4;
    const int hkv    = static_cast<int>(blockIdx.y) / q_grps;
    const int q_grp  = static_cast<int>(blockIdx.y) - hkv * q_grps;
    if (hkv >= Hkv || sp >= S_SPLITS) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int q_row_base = q_grp * 16;
    const int q_rows_cnt = min(16, gqa - q_row_base);

    const int causal_len = __ldg(pos_ids) + 1;
    const int total_blks = (causal_len + 3) >> 2;
    const int eff_sp     = compute_eff_splits(causal_len, S_SPLITS, min_blks_per_split);

    if (sp >= eff_sp || total_blks <= 0) {
        if (tid < q_rows_cnt) {
            const int hq = hkv * gqa + q_row_base + tid;
            part_l[static_cast<size_t>(hq) * S_SPLITS + sp] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    const int b_chunk = (total_blks + eff_sp - 1) / eff_sp;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);
    const int kv_beg  = blk_beg << 2;
    const int kv_end  = min(blk_end << 2, causal_len);
    if (kv_beg >= kv_end) {
        if (tid < q_rows_cnt) {
            const int hq = hkv * gqa + q_row_base + tid;
            part_l[static_cast<size_t>(hq) * S_SPLITS + sp] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // Total static SMEM: 36,992 B (~36 KiB -> 2 CTAs/SM!)
    __shared__ alignas(16) __nv_bfloat16 sh_q[16][D]; // 4,096 B
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[NW][16][D];   // 16,384 B
            alignas(16) __nv_bfloat16 v[NW][16][D];   // 16,384 B
        } kv;
        alignas(16) float ep_o[NW][16][D];            // 32,768 B
    } sh;
    __shared__ alignas(16) float sh_ep_m[NW][16];
    __shared__ alignas(16) float sh_ep_l[NW][16];

    // 1. Cooperative Q load into XOR-swizzled sh_q[16][128]
    {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = wp * 4 + p * 2 + r_hi;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (r < q_rows_cnt) {
                const int hq = hkv * gqa + q_row_base + r;
                qv = __ldg(reinterpret_cast<const uint4*>(Q + static_cast<size_t>(hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_q[r][swz_bf16_128_chunk(r, c8)]) = qv;
        }
    }
    __syncthreads();

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const float scale_log2e = scale * kLog2e;
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int rq   = lane & 15;
    const int cq_h = lane >> 4;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int rv   = lane & 15;
    const int ld_c8 = lane & 15;
    const int ld_r  = lane >> 4; // 0..1

    const int n_chunks32 = ((kv_end - kv_beg) + 31) >> 5;
    const bool seq_short = (n_chunks32 <= 4); // <= 128 toks (all eff_sp==1): single-warp exact match with T=2..16 BKV=32!

    auto issue_bf16_16 = [&](int chunk_kv0, bool is_v) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int tk = p * 2 + ld_r;
            const int kv_pos = chunk_kv0 + tk;
            __nv_bfloat16* dst = is_v
                ? &sh.kv.v[wp][tk][swz_bf16_128_chunk(tk, ld_c8)]
                : &sh.kv.k[wp][tk][swz_bf16_128_chunk(tk, ld_c8)];
            if (kv_pos < kv_end) {
                const int page_id = __ldg(page_table + (kv_pos >> 9));
                const int slot    = kv_pos & 511;
                const size_t off  = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + slot) * D + ld_c8 * 8;
                const __nv_bfloat16* src = (is_v ? V_pages_bf16 : K_pages_bf16) + off;
                cp_async_cg_16_stream(dst, src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    const int ci_start = seq_short ? (wp == 0 ? 0 : n_chunks32) : wp;
    const int ci_step  = seq_short ? 1 : NW;

    for (int ci = ci_start; ci < n_chunks32; ci += ci_step) {
        const int chunk_kv0 = kv_beg + ci * 32;
        const int tile_n    = min(32, kv_end - chunk_kv0);

        // Compute Q @ K[0..31]^T in two 16-token halves reusing sh.kv.k[wp] (ZERO extra SMEM!)
        float s[4][4] = {};
        issue_bf16_16(chunk_kv0, false);
        cp_async_wait_all();
        __syncwarp();
        // Overlap V[0..15] load with Q @ K[0..15]^T!
        issue_bf16_16(chunk_kv0, true);
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[rq][swz_bf16_128_chunk(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(a0, a1, a2, a3, aq);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[wp][r_k][swz_bf16_128_chunk(r_k, kd * 2 + ck_h)]));
                ldmatrix_x2(b0, b1, ak);
                mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        if (tile_n > 16) {
            // Load K[16..31] into sh.kv.k[wp] (V[0..15] is in sh.kv.v[wp], wait both cleanly!)
            issue_bf16_16(chunk_kv0 + 16, false);
            cp_async_wait_all();
            __syncwarp();
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                uint32_t a0, a1, a2, a3;
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh_q[rq][swz_bf16_128_chunk(rq, kd * 2 + cq_h)]));
                ldmatrix_x4(a0, a1, a2, a3, aq);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t b0, b1;
                    const int r_k = nt * 8 + rk;
                    const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.kv.k[wp][r_k][swz_bf16_128_chunk(r_k, kd * 2 + ck_h)]));
                    ldmatrix_x2(b0, b1, ak);
                    mma_m16n8k16_bf16(s[2 + nt][0], s[2 + nt][1], s[2 + nt][2], s[2 + nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
        } else {
            cp_async_wait_all();
            __syncwarp();
        }

        // Exact 32-token online softmax (bit-identical to dense_global_m3_bf16_kernel BKV=32!)
        float mt_lo = -1e30f, mt_hi = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tk0 = nt * 8 + t4 * 2;
            const int tk1 = tk0 + 1;
            const bool v0 = (tk0 < tile_n);
            const bool v1 = (tk1 < tile_n);
            s[nt][0] = v0 ? (s[nt][0] * scale_log2e) : -1e30f;
            s[nt][1] = v1 ? (s[nt][1] * scale_log2e) : -1e30f;
            s[nt][2] = v0 ? (s[nt][2] * scale_log2e) : -1e30f;
            s[nt][3] = v1 ? (s[nt][3] * scale_log2e) : -1e30f;
            mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
            mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const bool any_lo = (mt_lo > -1e29f);
        const bool any_hi = (mt_hi > -1e29f);
        const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
        const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
        const float al_lo = any_lo ? ((l_lo > 0.0f) ? ex2_approx_f32(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi = any_hi ? ((l_hi > 0.0f) ? ex2_approx_f32(m_hi - mn_hi) : 0.0f) : 1.0f;

        if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                o[dt][2] *= al_hi; o[dt][3] *= al_hi;
            }
        }

        float ps_lo = 0.0f, ps_hi = 0.0f;
        uint32_t pa[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int n0 = ks * 2;
            const int n1 = n0 + 1;
            const float p00 = (s[n0][0] > -1e29f) ? ex2_approx_f32(s[n0][0] - mn_lo) : 0.0f;
            const float p01 = (s[n0][1] > -1e29f) ? ex2_approx_f32(s[n0][1] - mn_lo) : 0.0f;
            const float p10 = (s[n1][0] > -1e29f) ? ex2_approx_f32(s[n1][0] - mn_lo) : 0.0f;
            const float p11 = (s[n1][1] > -1e29f) ? ex2_approx_f32(s[n1][1] - mn_lo) : 0.0f;
            ps_lo += (p00 + p01) + (p10 + p11);
            const float p02 = (s[n0][2] > -1e29f) ? ex2_approx_f32(s[n0][2] - mn_hi) : 0.0f;
            const float p03 = (s[n0][3] > -1e29f) ? ex2_approx_f32(s[n0][3] - mn_hi) : 0.0f;
            const float p12 = (s[n1][2] > -1e29f) ? ex2_approx_f32(s[n1][2] - mn_hi) : 0.0f;
            const float p13 = (s[n1][3] > -1e29f) ? ex2_approx_f32(s[n1][3] - mn_hi) : 0.0f;
            ps_hi += (p02 + p03) + (p12 + p13);
            pa[ks][0] = pack_f2_bf162_u32(p00, p01);
            pa[ks][1] = pack_f2_bf162_u32(p02, p03);
            pa[ks][2] = pack_f2_bf162_u32(p10, p11);
            pa[ks][3] = pack_f2_bf162_u32(p12, p13);
        }
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
        if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

        // P[0..15] @ V[0..15] (V[0..15] is already ready in sh.kv.v[wp]!)
        // Overlap V[16..31] load into sh.kv.k[wp] (free!) while computing P[0..15] @ V[0..15]!
        if (tile_n > 16) {
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int tk = p * 2 + ld_r;
                const int kv_pos = chunk_kv0 + 16 + tk;
                __nv_bfloat16* dst = &sh.kv.k[wp][tk][swz_bf16_128_chunk(tk, ld_c8)];
                if (kv_pos < kv_end) {
                    const int page_id = __ldg(page_table + (kv_pos >> 9));
                    const int slot    = kv_pos & 511;
                    const size_t off  = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + slot) * D + ld_c8 * 8;
                    cp_async_cg_16_stream(dst, V_pages_bf16 + off, l2_pol);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();
        }
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t vb0, vb1;
            const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.v[wp][rv][swz_bf16_128_chunk(rv, dt)]));
            ldmatrix_x2_trans(vb0, vb1, av);
            mma_m16n8k16_bf16(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa[0][0], pa[0][1], pa[0][2], pa[0][3], vb0, vb1);
        }
        if (tile_n > 16) {
            cp_async_wait_all();
            __syncwarp();
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[wp][rv][swz_bf16_128_chunk(rv, dt)]));
                ldmatrix_x2_trans(vb0, vb1, av);
                mma_m16n8k16_bf16(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa[1][0], pa[1][1], pa[1][2], pa[1][3], vb0, vb1);
            }
        }
        __syncwarp();
    }

    // Epilogue: deterministic ascending merge across NW warps
    __syncthreads();
    if (t4 == 0) {
        sh_ep_m[wp][g]     = m_lo;
        sh_ep_l[wp][g]     = l_lo;
        sh_ep_m[wp][g + 8] = m_hi;
        sh_ep_l[wp][g + 8] = l_hi;
    }
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        sh.ep_o[wp][g][dt * 8 + t4 * 2 + 0]     = o[dt][0];
        sh.ep_o[wp][g][dt * 8 + t4 * 2 + 1]     = o[dt][1];
        sh.ep_o[wp][g + 8][dt * 8 + t4 * 2 + 0] = o[dt][2];
        sh.ep_o[wp][g + 8][dt * 8 + t4 * 2 + 1] = o[dt][3];
    }
    __syncthreads();

    const int d0 = lane * 4;
    for (int r = wp; r < q_rows_cnt; r += NW) {
        float mt = -1e30f;
        float lt = 0.0f;
        float ot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float lw = sh_ep_l[w][r];
            if (lw <= 0.0f) continue;
            const float mw = sh_ep_m[w][r];
            const float4 ov = *reinterpret_cast<const float4*>(&sh.ep_o[w][r][d0]);
            const float mn = fmaxf(mt, mw);
            const float al = (lt > 0.0f) ? ex2_approx_f32(mt - mn) : 0.0f;
            const float bt = ex2_approx_f32(mw - mn);
            ot[0] = fmaf(bt, ov.x, ot[0] * al);
            ot[1] = fmaf(bt, ov.y, ot[1] * al);
            ot[2] = fmaf(bt, ov.z, ot[2] * al);
            ot[3] = fmaf(bt, ov.w, ot[3] * al);
            lt = lt * al + lw * bt;
            mt = mn;
        }
        const int hq = hkv * gqa + q_row_base + r;
        const size_t sp_idx = static_cast<size_t>(hq) * S_SPLITS + sp;
        if (lane == 0) {
            part_m[sp_idx] = mt;
            part_l[sp_idx] = lt;
        }
        *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(ot[0], ot[1], ot[2], ot[3]);
    }
    pdl_trigger();
}

// ============================================================================
// KERNEL 3: Shared-KV `BKV = 64` K/V-Overlapped INT8-TC Kernel (`K8V8` & `K4V4`)
//   - Handles BOTH Split-KV (`WRITE_PARTIAL=true`: `T=2..16` & `T=17..256` suffix)
//     AND Direct Prefill (`WRITE_PARTIAL=false`: `T > 256` cold 64K/120K)!
//   - `NW = 4` (`BQ = 64`, 128T) or `NW = 8` (`BQ = 128`, 256T): ONLY ~17.5 KiB SMEM!
//   - `Q_i8` kept permanently in 16 registers (`qa[4][4]`) -> ZERO `sh_q` SMEM in main loop!
//   - `m16n8k32` INT8-TC (`838 TOPS`) for BOTH `Q@K^T` and `P@V`, unmasked interior fast-path!
// ============================================================================
template <int KV_MODE, int NW, bool WRITE_PARTIAL, bool IS_TREE = false>
static __global__ __launch_bounds__(NW * 32, (NW == 8 ? 1 : 2))
void dense_global_m3_i8_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ Gate,          // nullable; [T, gate_row_stride] (when !WRITE_PARTIAL)
    const uint32_t*      __restrict__ KV_pages_q,    // K8V8: [P,Hkv,128,256] | K4V4: [P,Hkv,128,128]
    const float*         __restrict__ KV_pages_sc,   // [P, Hkv, 128, 8]
    const int32_t*       __restrict__ page_table,    // [max_pages]
    const int32_t*       __restrict__ pos_ids,       // [T] (used when !IS_TREE)
    __nv_bfloat16*       __restrict__ Out,           // [T, Hq, 128] (when !WRITE_PARTIAL)
    float*               __restrict__ part_m,        // [T, Hq, S_SPLITS] (when WRITE_PARTIAL)
    float*               __restrict__ part_l,        // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,        // [T, Hq, S_SPLITS, 128]
    int T, int Hq, int Hkv, int S_SPLITS, int min_blks_per_split,
    int gate_row_stride, float scale,
    const int32_t*       __restrict__ d_anchor_pos = nullptr,    // [1] when IS_TREE
    const uint32_t*      __restrict__ d_ancestor_mask = nullptr  // [T] when IS_TREE
) {
    constexpr int D   = kHeadDim;
    constexpr int BQ  = NW * 16;
    constexpr int BKV = 64;
    constexpr int N_THREADS = NW * 32;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int qb      = static_cast<int>(blockIdx.x);
    const int sp      = WRITE_PARTIAL ? static_cast<int>(blockIdx.y) : 0;
    const int hkv     = WRITE_PARTIAL ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);
    const int q_base  = qb * BQ;
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int anchor_pos = IS_TREE ? __ldg(d_anchor_pos) : 0;
    const int q_last     = min(total_q - 1, q_base + BQ - 1);
    const int t_last     = q_last / gqa;
    const int kv_end_cta = IS_TREE ? (anchor_pos + T) : (__ldg(pos_ids + t_last) + 1);
    const int cta_blks   = (kv_end_cta + 3) >> 2;

    int blk_beg = 0;
    int blk_end = cta_blks;

    if constexpr (WRITE_PARTIAL) {
        const int max_causal_len = IS_TREE ? (anchor_pos + T) : (__ldg(pos_ids + T - 1) + 1);
        const int total_blks_all = (max_causal_len + 3) >> 2;
        const int eff_sp = compute_eff_splits(max_causal_len, S_SPLITS, min_blks_per_split);
        if (sp >= eff_sp || cta_blks <= 0) {
            for (int i = tid; i < BQ; i += N_THREADS) {
                const int q_idx = q_base + i;
                if (q_idx < total_q) {
                    const int qt = q_idx / gqa;
                    const int lq = q_idx - qt * gqa;
                    const int hq = hkv * gqa + lq;
                    part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                }
            }
            pdl_trigger();
            return;
        }
        const int b_chunk = (total_blks_all + eff_sp - 1) / eff_sp;
        blk_beg = sp * b_chunk;
        blk_end = min(min(blk_beg + b_chunk, total_blks_all), cta_blks);
        if (blk_beg >= blk_end) {
            for (int i = tid; i < BQ; i += N_THREADS) {
                const int q_idx = q_base + i;
                if (q_idx < total_q) {
                    const int qt = q_idx / gqa;
                    const int lq = q_idx - qt * gqa;
                    const int hq = hkv * gqa + lq;
                    part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                }
            }
            pdl_trigger();
            return;
        }
    }

    // Total static SMEM (~18.9 KiB for K8V8 NW=8, ~27.1 KiB for K4V4 NW=8 with cp.async staging!)
    __shared__ union {
        struct {
            alignas(16) uint8_t  k[BKV][D];  // 8,192 B (64 x 128 int8/u8, XOR-swizzled)
            alignas(16) uint32_t v[16][D];   // 8,192 B (16 blks x 128 u32, XOR-swizzled)
        } kv;
        alignas(16) uint8_t q_i8[NW][16][D]; // 8,192 B (NW=4) or 16,384 B (NW=8)
        alignas(16) float   ep[NW][2][D];    // 4,096 B (NW=4) or 8,192 B (NW=8)
    } sh;
    // Raw 4 KiB staging buffers for K4V4 overlapped cp.async (eliminates all HBM stalls on K4V4!)
    __shared__ alignas(16) uint32_t sh_k4_raw[KV_MODE == kKvModeK4V4 ? 2 : 1][KV_MODE == kKvModeK4V4 ? 1024 : 4];
    __shared__ alignas(16) float   sh_ksc[BKV];
    __shared__ alignas(16) float   sh_vsc[BKV];
    __shared__ alignas(16) float   sh_qsc_hi[NW][16];
    __shared__ alignas(16) float   sh_qsc_lo[NW][16];
    __shared__ alignas(16) int32_t sh_qbias_hi[NW][16];
    __shared__ alignas(16) int32_t sh_qbias_lo[NW][16];

    // 1. Prologue: 2-term Q_i8 (`Q = qsc_hi*Q_hi + qsc_lo*Q_lo`, 14-bit precision!) -> qa_hi & qa_lo
    uint32_t qa_hi[4][4];
    uint32_t qa_lo[4][4];
    {
        const int d0   = lane * 4;
        const int rq   = lane & 15;
        const int cq_h = lane >> 4;
        // Pass A: Q_hi -> sh.q_i8[wp] -> qa_hi
        for (int r = 0; r < 16; ++r) {
            const int q_idx = q_base + wp * 16 + r;
            uint32_t q8_hi = 0u;
            float qsc_hi_eff = 0.0f;
            int32_t qbias_hi = 0;
            if (q_idx < total_q) {
                const int qt = q_idx / gqa;
                const int lq = q_idx - qt * gqa;
                const int hq = hkv * gqa + lq;
                const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + d0));
                const auto* qb  = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                const float2 f0 = __bfloat1622float2(qb[0]);
                const float2 f1 = __bfloat1622float2(qb[1]);
                float qf[4] = {f0.x, f0.y, f1.x, f1.y};
                if constexpr (KV_MODE == kKvModeK4V4) {
                    wht128_warp_4(qf, lane);
                }
                float amax_hi = fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])), fmaxf(fabsf(qf[2]), fabsf(qf[3])));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xffffffffu, amax_hi, off));
                const float sc_hi = fmaxf(amax_hi * (1.0f / 127.0f), 1e-12f);
                qsc_hi_eff = sc_hi * scale * kLog2e;
                q8_hi = pack4_s8_u32(qf[0], qf[1], qf[2], qf[3], 1.0f / sc_hi);
                if constexpr (KV_MODE == kKvModeK4V4) {
                    int32_t s_hi = __dp4a(static_cast<int32_t>(q8_hi), 0x01010101, 0);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
                    qbias_hi = s_hi * 8;
                }
            }
            reinterpret_cast<uint32_t*>(sh.q_i8[wp][r])[swz_i8_128_u32(r, lane)] = q8_hi;
            if (lane == 0) {
                sh_qsc_hi[wp][r]   = qsc_hi_eff;
                sh_qbias_hi[wp][r] = qbias_hi;
            }
        }
        __syncwarp();
        #pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.q_i8[wp][rq][swz_i8_128_b(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], aq);
        }
        __syncwarp();

        // Pass B: Q_lo residual -> sh.q_i8[wp] -> qa_lo (Q is L1-hot, 0 extra SMEM!)
        for (int r = 0; r < 16; ++r) {
            const int q_idx = q_base + wp * 16 + r;
            uint32_t q8_lo = 0u;
            float qsc_lo_eff = 0.0f;
            int32_t qbias_lo = 0;
            if (q_idx < total_q) {
                const int qt = q_idx / gqa;
                const int lq = q_idx - qt * gqa;
                const int hq = hkv * gqa + lq;
                const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + d0));
                const auto* qb  = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                const float2 f0 = __bfloat1622float2(qb[0]);
                const float2 f1 = __bfloat1622float2(qb[1]);
                float qf[4] = {f0.x, f0.y, f1.x, f1.y};
                if constexpr (KV_MODE == kKvModeK4V4) {
                    wht128_warp_4(qf, lane);
                }
                const uint32_t q8_hi = reinterpret_cast<uint32_t*>(sh.q_i8[wp][r])[swz_i8_128_u32(r, lane)];
                const float sc_hi = sh_qsc_hi[wp][r] / (scale * kLog2e);
                float qr[4] = {
                    qf[0] - static_cast<float>(static_cast<int8_t>(q8_hi & 0xFFu)) * sc_hi,
                    qf[1] - static_cast<float>(static_cast<int8_t>((q8_hi >> 8) & 0xFFu)) * sc_hi,
                    qf[2] - static_cast<float>(static_cast<int8_t>((q8_hi >> 16) & 0xFFu)) * sc_hi,
                    qf[3] - static_cast<float>(static_cast<int8_t>((q8_hi >> 24) & 0xFFu)) * sc_hi
                };
                float amax_lo = fmaxf(fmaxf(fabsf(qr[0]), fabsf(qr[1])), fmaxf(fabsf(qr[2]), fabsf(qr[3])));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xffffffffu, amax_lo, off));
                const float sc_lo = fmaxf(amax_lo * (1.0f / 127.0f), 1e-12f);
                qsc_lo_eff = sc_lo * scale * kLog2e;
                q8_lo = pack4_s8_u32(qr[0], qr[1], qr[2], qr[3], 1.0f / sc_lo);
                if constexpr (KV_MODE == kKvModeK4V4) {
                    int32_t s_lo = __dp4a(static_cast<int32_t>(q8_lo), 0x01010101, 0);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
                    qbias_lo = s_lo * 8;
                }
            }
            reinterpret_cast<uint32_t*>(sh.q_i8[wp][r])[swz_i8_128_u32(r, lane)] = q8_lo;
            if (lane == 0) {
                sh_qsc_lo[wp][r]   = qsc_lo_eff;
                sh_qbias_lo[wp][r] = qbias_lo;
            }
        }
        __syncwarp();
        #pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.q_i8[wp][rq][swz_i8_128_b(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], aq);
        }
    }
    __syncthreads(); // Free sh.q_i8 before main loop uses sh.kv!

    const int q_idx_min = q_base + wp * 16;
    const int q_pos_min_warp = (!IS_TREE && q_idx_min < total_q) ? __ldg(pos_ids + (q_idx_min / gqa)) : -1;
    const int q_idx_lo = q_idx_min + g;
    const int q_idx_hi = q_idx_lo + 8;
    const int q_pos_lo = (!IS_TREE && q_idx_lo < total_q) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi = (!IS_TREE && q_idx_hi < total_q) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;
    const uint32_t q_anc_lo = (IS_TREE && q_idx_lo < total_q) ? __ldg(d_ancestor_mask + (q_idx_lo / gqa)) : 0u;
    const uint32_t q_anc_hi = (IS_TREE && q_idx_hi < total_q) ? __ldg(d_ancestor_mask + (q_idx_hi / gqa)) : 0u;

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;

    // Cooperative K8V8 loaders (512 16B chunks = 2 passes for NW=8, 4 passes for NW=4!)
    constexpr int kPassesK8 = 512 / N_THREADS;

    auto issue_k_k8v8 = [&](int tile_blk0) {
        #pragma unroll 1
        for (int p = 0; p < kPassesK8; ++p) {
            const int idx = p * N_THREADS + tid; // 0..511
            const int tk  = idx >> 3;            // 0..63
            const int c16 = idx & 7;             // 0..7
            const int b   = tk >> 2;             // 0..15
            const int bi  = tile_blk0 + b;
            uint8_t* dst  = &sh.kv.k[tk][swz_i8_128_b(tk, c16)];
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                const uint32_t* src = KV_pages_q + blk_idx * 256 + (tk & 3) * 32 + c16 * 4;
                cp_async_cg_16_stream(dst, src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16) {
            const int bi = tile_blk0 + tid;
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                cp_async_cg_16_stream(&sh_ksc[tid * 4], KV_pages_sc + blk_idx * 8, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(&sh_ksc[tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    auto issue_v_k8v8 = [&](int tile_blk0) {
        #pragma unroll 1
        for (int p = 0; p < kPassesK8; ++p) {
            const int idx      = p * N_THREADS + tid; // 0..511
            const int b        = idx >> 5;            // 0..15
            const int d_chunk4 = idx & 31;            // 0..31
            const int bi       = tile_blk0 + b;
            uint32_t* dst      = &sh.kv.v[b][swz_vblk_u32(b, d_chunk4)];
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                const uint32_t* src = KV_pages_q + blk_idx * 256 + 128 + d_chunk4 * 4;
                cp_async_cg_16_stream(dst, src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16) {
            const int bi = tile_blk0 + tid;
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                cp_async_cg_16_stream(&sh_vsc[tid * 4], KV_pages_sc + blk_idx * 8 + 4, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(&sh_vsc[tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    // Cooperative K4V4 async prefetchers (256 uint4s = 1 cp.async/thread for NW=8, 2 for NW=4!)
    constexpr int kPassesK4 = 256 / N_THREADS;

    auto issue_k_k4v4_async = [&](int tile_blk0) {
        if constexpr (KV_MODE == kKvModeK4V4) {
            #pragma unroll 1
            for (int p = 0; p < kPassesK4; ++p) {
                const int idx = p * N_THREADS + tid; // 0..255
                const int b   = idx >> 4;            // 0..15 (16 blocks)
                const int u4i = idx & 15;            // 0..15 (16 uint4s = 256B = K_u4 of 1 block!)
                const int bi  = tile_blk0 + b;
                uint32_t* dst = &sh_k4_raw[0][idx * 4];
                if (bi < blk_end) {
                    const int page_id = __ldg(page_table + (bi >> 7));
                    const int blk_in_page = bi & 127;
                    const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                    cp_async_cg_16_stream(dst, KV_pages_q + blk_idx * 128 + u4i * 4, l2_pol);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 16) {
                const int bi = tile_blk0 + tid;
                if (bi < blk_end) {
                    const int page_id = __ldg(page_table + (bi >> 7));
                    const int blk_in_page = bi & 127;
                    const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                    cp_async_cg_16_stream(&sh_ksc[tid * 4], KV_pages_sc + blk_idx * 8, l2_pol);
                } else {
                    *reinterpret_cast<uint4*>(&sh_ksc[tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();
        }
    };

    auto issue_v_k4v4_async = [&](int tile_blk0) {
        if constexpr (KV_MODE == kKvModeK4V4) {
            #pragma unroll 1
            for (int p = 0; p < kPassesK4; ++p) {
                const int idx = p * N_THREADS + tid; // 0..255
                const int b   = idx >> 4;            // 0..15
                const int u4i = idx & 15;            // 0..15 (256B = V_u4 of 1 block!)
                const int bi  = tile_blk0 + b;
                uint32_t* dst = &sh_k4_raw[1][idx * 4];
                if (bi < blk_end) {
                    const int page_id = __ldg(page_table + (bi >> 7));
                    const int blk_in_page = bi & 127;
                    const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                    cp_async_cg_16_stream(dst, KV_pages_q + blk_idx * 128 + 64 + u4i * 4, l2_pol);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 16) {
                const int bi = tile_blk0 + tid;
                if (bi < blk_end) {
                    const int page_id = __ldg(page_table + (bi >> 7));
                    const int blk_in_page = bi & 127;
                    const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                    cp_async_cg_16_stream(&sh_vsc[tid * 4], KV_pages_sc + blk_idx * 8 + 4, l2_pol);
                } else {
                    *reinterpret_cast<uint4*>(&sh_vsc[tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();
        }
    };

    auto unpack_k_k4v4_from_smem = [&]() {
        if constexpr (KV_MODE == kKvModeK4V4) {
            #pragma unroll 1
            for (int p = 0; p < kPassesK4; ++p) {
                const int idx = p * N_THREADS + tid; // 0..255
                const int tk  = idx >> 2;            // 0..63
                const int c4  = idx & 3;             // 0..3
                const uint4 ku4 = *reinterpret_cast<const uint4*>(&sh_k4_raw[0][idx * 4]);
                uint4 u0, u1;
                u0.x = unpack4_u4_to_u8x4(ku4.x & 0xFFFFu);
                u0.y = unpack4_u4_to_u8x4(ku4.x >> 16);
                u0.z = unpack4_u4_to_u8x4(ku4.y & 0xFFFFu);
                u0.w = unpack4_u4_to_u8x4(ku4.y >> 16);
                u1.x = unpack4_u4_to_u8x4(ku4.z & 0xFFFFu);
                u1.y = unpack4_u4_to_u8x4(ku4.z >> 16);
                u1.z = unpack4_u4_to_u8x4(ku4.w & 0xFFFFu);
                u1.w = unpack4_u4_to_u8x4(ku4.w >> 16);
                *reinterpret_cast<uint4*>(&sh.kv.k[tk][swz_i8_128_b(tk, c4 * 2 + 0)]) = u0;
                *reinterpret_cast<uint4*>(&sh.kv.k[tk][swz_i8_128_b(tk, c4 * 2 + 1)]) = u1;
            }
        }
    };

    auto unpack_v_k4v4_from_smem = [&]() {
        if constexpr (KV_MODE == kKvModeK4V4) {
            #pragma unroll 1
            for (int p = 0; p < kPassesK4; ++p) {
                const int idx = p * N_THREADS + tid; // 0..255
                const int b   = idx >> 4;            // 0..15
                const int lt  = idx & 15;            // 0..15
                const uint32_t* v_base = &sh_k4_raw[1][b * 64];
                const uint32_t v0 = v_base[0 * 16 + lt];
                const uint32_t v1 = v_base[1 * 16 + lt];
                const uint32_t v2 = v_base[2 * 16 + lt];
                const uint32_t v3 = v_base[3 * 16 + lt];
                uint4 o0, o1;
                o0.x = (v0 & 0xFu) | ((v1 & 0xFu) << 8) | ((v2 & 0xFu) << 16) | ((v3 & 0xFu) << 24);
                o0.y = ((v0 >> 4) & 0xFu) | (((v1 >> 4) & 0xFu) << 8) | (((v2 >> 4) & 0xFu) << 16) | (((v3 >> 4) & 0xFu) << 24);
                o0.z = ((v0 >> 8) & 0xFu) | (((v1 >> 8) & 0xFu) << 8) | (((v2 >> 8) & 0xFu) << 16) | (((v3 >> 8) & 0xFu) << 24);
                o0.w = ((v0 >> 12) & 0xFu) | (((v1 >> 12) & 0xFu) << 8) | (((v2 >> 12) & 0xFu) << 16) | (((v3 >> 12) & 0xFu) << 24);
                o1.x = ((v0 >> 16) & 0xFu) | (((v1 >> 16) & 0xFu) << 8) | (((v2 >> 16) & 0xFu) << 16) | (((v3 >> 16) & 0xFu) << 24);
                o1.y = ((v0 >> 20) & 0xFu) | (((v1 >> 20) & 0xFu) << 8) | (((v2 >> 20) & 0xFu) << 16) | (((v3 >> 20) & 0xFu) << 24);
                o1.z = ((v0 >> 24) & 0xFu) | (((v1 >> 24) & 0xFu) << 8) | (((v2 >> 24) & 0xFu) << 16) | (((v3 >> 24) & 0xFu) << 24);
                o1.w = ((v0 >> 28) & 0xFu) | (((v1 >> 28) & 0xFu) << 8) | (((v2 >> 28) & 0xFu) << 16) | (((v3 >> 28) & 0xFu) << 24);
                *reinterpret_cast<uint4*>(&sh.kv.v[b][swz_vblk_u32(b, lt * 2 + 0)]) = o0;
                *reinterpret_cast<uint4*>(&sh.kv.v[b][swz_vblk_u32(b, lt * 2 + 1)]) = o1;
            }
        }
    };

    // Prefetch first K tile
    if (blk_beg < blk_end) {
        if constexpr (KV_MODE == kKvModeK8V8) {
            issue_k_k8v8(blk_beg);
            cp_async_wait_all();
            __syncthreads();
        } else {
            issue_k_k4v4_async(blk_beg);
            cp_async_wait_all();
            __syncthreads();
            unpack_k_k4v4_from_smem();
            __syncthreads();
        }
    }

    // 2. Main BKV=64 K/V-Overlapped Loop (100% cp.async overlap for BOTH K8V8 and K4V4!)
    const int kv_end_sp = min(blk_end << 2, kv_end_cta);
    for (int tile_blk0 = blk_beg; tile_blk0 < blk_end; tile_blk0 += 16) {
        const int tile_kv0 = tile_blk0 << 2;
        const int tile_n   = min(BKV, kv_end_sp - tile_kv0);

        // Start V[cur] async load BEFORE Q@K^T (overlaps HBM latency with Q@K^T + Softmax!)
        if constexpr (KV_MODE == kKvModeK8V8) {
            issue_v_k8v8(tile_blk0);
        } else {
            issue_v_k4v4_async(tile_blk0);
        }

        // 2-Term Q[16, 128] @ K[64, 128]^T -> static register tiles s0[4][4], s1[4][4]
        // (1 tile per sub-pass -> 8 regs for id_hi/id_lo -> 0B stack frame, 0B spills!)
        float s0[4][4], s1[4][4];
        float mt_lo = -1e30f;
        float mt_hi = -1e30f;
        const bool all_unmasked = IS_TREE
            ? ((tile_n == BKV) && (tile_kv0 + BKV - 1 < anchor_pos))
            : ((tile_n == BKV) && (tile_kv0 + BKV - 1 <= q_pos_min_warp));

        auto compute_qk_half = [&](float (&s_out)[4][4], int nt_base) {
            const float   qsc_hi_0   = sh_qsc_hi[wp][g];
            const float   qsc_hi_1   = sh_qsc_hi[wp][g + 8];
            const float   qsc_lo_0   = sh_qsc_lo[wp][g];
            const float   qsc_lo_1   = sh_qsc_lo[wp][g + 8];
            const int32_t qbias_hi_0 = sh_qbias_hi[wp][g];
            const int32_t qbias_hi_1 = sh_qbias_hi[wp][g + 8];
            const int32_t qbias_lo_0 = sh_qbias_lo[wp][g];
            const int32_t qbias_lo_1 = sh_qbias_lo[wp][g + 8];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int nt = nt_base + m;
                int32_t id_hi[4] = {0, 0, 0, 0};
                int32_t id_lo[4] = {0, 0, 0, 0};
                const int r_k = nt * 8 + rk;
                #pragma unroll
                for (int kd = 0; kd < 4; ++kd) {
                    uint32_t b0, b1;
                    const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.kv.k[r_k][swz_i8_128_b(r_k, kd * 2 + ck_h)]));
                    ldmatrix_x2(b0, b1, ak);
                    if constexpr (KV_MODE == kKvModeK8V8) {
                        mma_m16n8k32_s8_s8(id_hi[0], id_hi[1], id_hi[2], id_hi[3],
                                           qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b0, b1);
                        mma_m16n8k32_s8_s8(id_lo[0], id_lo[1], id_lo[2], id_lo[3],
                                           qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b0, b1);
                    } else {
                        mma_m16n8k32_s8_u8(id_hi[0], id_hi[1], id_hi[2], id_hi[3],
                                           qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b0, b1);
                        mma_m16n8k32_s8_u8(id_lo[0], id_lo[1], id_lo[2], id_lo[3],
                                           qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b0, b1);
                    }
                }
                const int tk0 = nt * 8 + t4 * 2;
                const float ksc0 = sh_ksc[tk0];
                const float ksc1 = sh_ksc[tk0 + 1];
                if (all_unmasked) {
                    if constexpr (KV_MODE == kKvModeK8V8) {
                        s_out[m][0] = fmaf(static_cast<float>(id_lo[0]), qsc_lo_0, static_cast<float>(id_hi[0]) * qsc_hi_0) * ksc0;
                        s_out[m][1] = fmaf(static_cast<float>(id_lo[1]), qsc_lo_0, static_cast<float>(id_hi[1]) * qsc_hi_0) * ksc1;
                        s_out[m][2] = fmaf(static_cast<float>(id_lo[2]), qsc_lo_1, static_cast<float>(id_hi[2]) * qsc_hi_1) * ksc0;
                        s_out[m][3] = fmaf(static_cast<float>(id_lo[3]), qsc_lo_1, static_cast<float>(id_hi[3]) * qsc_hi_1) * ksc1;
                    } else {
                        s_out[m][0] = fmaf(static_cast<float>(id_lo[0] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[0] - qbias_hi_0) * qsc_hi_0) * ksc0;
                        s_out[m][1] = fmaf(static_cast<float>(id_lo[1] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[1] - qbias_hi_0) * qsc_hi_0) * ksc1;
                        s_out[m][2] = fmaf(static_cast<float>(id_lo[2] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[2] - qbias_hi_1) * qsc_hi_1) * ksc0;
                        s_out[m][3] = fmaf(static_cast<float>(id_lo[3] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[3] - qbias_hi_1) * qsc_hi_1) * ksc1;
                    }
                } else {
                    const int tk1 = tk0 + 1;
                    const int p0  = tile_kv0 + tk0;
                    const int p1  = tile_kv0 + tk1;
                    bool v0_lo, v1_lo, v0_hi, v1_hi;
                    if constexpr (IS_TREE) {
                        const bool in0   = (tk0 < tile_n);
                        const bool in1   = (tk1 < tile_n);
                        const bool hist0 = (p0 < anchor_pos);
                        const bool hist1 = (p1 < anchor_pos);
                        const uint32_t j0 = static_cast<uint32_t>(p0 - anchor_pos);
                        const uint32_t j1 = static_cast<uint32_t>(p1 - anchor_pos);
                        const uint32_t bit0 = (in0 && !hist0 && j0 < 32u) ? (1u << j0) : 0u;
                        const uint32_t bit1 = (in1 && !hist1 && j1 < 32u) ? (1u << j1) : 0u;
                        v0_lo = in0 && (hist0 || ((q_anc_lo & bit0) != 0u));
                        v1_lo = in1 && (hist1 || ((q_anc_lo & bit1) != 0u));
                        v0_hi = in0 && (hist0 || ((q_anc_hi & bit0) != 0u));
                        v1_hi = in1 && (hist1 || ((q_anc_hi & bit1) != 0u));
                    } else {
                        v0_lo = (tk0 < tile_n) && (p0 <= q_pos_lo);
                        v1_lo = (tk1 < tile_n) && (p1 <= q_pos_lo);
                        v0_hi = (tk0 < tile_n) && (p0 <= q_pos_hi);
                        v1_hi = (tk1 < tile_n) && (p1 <= q_pos_hi);
                    }
                    if constexpr (KV_MODE == kKvModeK8V8) {
                        s_out[m][0] = v0_lo ? (fmaf(static_cast<float>(id_lo[0]), qsc_lo_0, static_cast<float>(id_hi[0]) * qsc_hi_0) * ksc0) : -1e30f;
                        s_out[m][1] = v1_lo ? (fmaf(static_cast<float>(id_lo[1]), qsc_lo_0, static_cast<float>(id_hi[1]) * qsc_hi_0) * ksc1) : -1e30f;
                        s_out[m][2] = v0_hi ? (fmaf(static_cast<float>(id_lo[2]), qsc_lo_1, static_cast<float>(id_hi[2]) * qsc_hi_1) * ksc0) : -1e30f;
                        s_out[m][3] = v1_hi ? (fmaf(static_cast<float>(id_lo[3]), qsc_lo_1, static_cast<float>(id_hi[3]) * qsc_hi_1) * ksc1) : -1e30f;
                    } else {
                        s_out[m][0] = v0_lo ? (fmaf(static_cast<float>(id_lo[0] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[0] - qbias_hi_0) * qsc_hi_0) * ksc0) : -1e30f;
                        s_out[m][1] = v1_lo ? (fmaf(static_cast<float>(id_lo[1] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[1] - qbias_hi_0) * qsc_hi_0) * ksc1) : -1e30f;
                        s_out[m][2] = v0_hi ? (fmaf(static_cast<float>(id_lo[2] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[2] - qbias_hi_1) * qsc_hi_1) * ksc0) : -1e30f;
                        s_out[m][3] = v1_hi ? (fmaf(static_cast<float>(id_lo[3] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[3] - qbias_hi_1) * qsc_hi_1) * ksc1) : -1e30f;
                    }
                }
                mt_lo = fmaxf(mt_lo, fmaxf(s_out[m][0], s_out[m][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s_out[m][2], s_out[m][3]));
            }
        };

        compute_qk_half(s0, 0);
        compute_qk_half(s1, 4);

        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const bool any_lo = (mt_lo > -1e29f);
        const bool any_hi = (mt_hi > -1e29f);
        const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
        const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
        const float al_lo = any_lo ? ((l_lo > 0.0f) ? ex2_approx_f32(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi = any_hi ? ((l_hi > 0.0f) ? ex2_approx_f32(m_hi - mn_hi) : 0.0f) : 1.0f;

        if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                o[dt][2] *= al_hi; o[dt][3] *= al_hi;
            }
        }

        // Wait for V[cur] ready (and unpack K4V4 V from fast SMEM!)
        cp_async_wait_all();
        __syncthreads();
        if constexpr (KV_MODE == kKvModeK4V4) {
            unpack_v_k4v4_from_smem();
            __syncthreads();
        }

        // Start K[next] async load BEFORE P@V (sh.kv.k is already free; overlaps with BOTH ks=0 & ks=1!)
        const bool has_next = (tile_blk0 + 16 < blk_end);
        if (has_next) {
            if constexpr (KV_MODE == kKvModeK8V8) {
                issue_k_k8v8(tile_blk0 + 16);
            } else {
                issue_k_k4v4_async(tile_blk0 + 16);
            }
        }

        // Sequential ks=0 then ks=1 P_u8 quant + P@V (reuses pa[4], sc, pbias -> saves 8+ regs!)
        float ps_lo = 0.0f, ps_hi = 0.0f;
        const int g_hi = g >> 2;
        const int g_lo = g & 3;
        auto run_pv_half = [&](const float (&s_in)[4][4], int nt_base, int blk_off) {
            float pv[4][4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int tk0 = (nt_base + m) * 8 + t4 * 2;
                const float vsc0 = sh_vsc[tk0];
                const float vsc1 = sh_vsc[tk0 + 1];
                const float p0 = (s_in[m][0] > -1e29f) ? ex2_approx_f32(s_in[m][0] - mn_lo) : 0.0f;
                const float p1 = (s_in[m][1] > -1e29f) ? ex2_approx_f32(s_in[m][1] - mn_lo) : 0.0f;
                const float p2 = (s_in[m][2] > -1e29f) ? ex2_approx_f32(s_in[m][2] - mn_hi) : 0.0f;
                const float p3 = (s_in[m][3] > -1e29f) ? ex2_approx_f32(s_in[m][3] - mn_hi) : 0.0f;
                ps_lo += p0 + p1;
                ps_hi += p2 + p3;
                pv[m][0] = p0 * vsc0;
                pv[m][1] = p1 * vsc1;
                pv[m][2] = p2 * vsc0;
                pv[m][3] = p3 * vsc1;
            }
            uint32_t pa[4];
            float sc_lo, sc_hi;
            quant_pack_p32_u8(pv, lane, t4, pa, sc_lo, sc_hi);
            int32_t pb_lo = 0, pb_hi = 0;
            if constexpr (KV_MODE == kKvModeK4V4) {
                uint32_t sl = __dp4a(pa[0], 0x01010101u, 0u) + __dp4a(pa[2], 0x01010101u, 0u);
                uint32_t sh = __dp4a(pa[1], 0x01010101u, 0u) + __dp4a(pa[3], 0x01010101u, 0u);
                sl += __shfl_xor_sync(0xffffffffu, sl, 1); sl += __shfl_xor_sync(0xffffffffu, sl, 2);
                sh += __shfl_xor_sync(0xffffffffu, sh, 1); sh += __shfl_xor_sync(0xffffffffu, sh, 2);
                pb_lo = static_cast<int32_t>(sl * 8u);
                pb_hi = static_cast<int32_t>(sh * 8u);
            }
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d_chunk4 = dt * 2 + g_hi;
                const int swz_c    = swz_vblk_u32(t4, d_chunk4) + g_lo;
                const uint32_t vb0 = sh.kv.v[blk_off + t4][swz_c];
                const uint32_t vb1 = sh.kv.v[blk_off + 4 + t4][swz_c];
                int32_t dv[4] = {0, 0, 0, 0};
                if constexpr (KV_MODE == kKvModeK8V8) {
                    mma_m16n8k32_u8_s8(dv[0], dv[1], dv[2], dv[3], pa[0], pa[1], pa[2], pa[3], vb0, vb1);
                    o[dt][0] = fmaf(static_cast<float>(dv[0]), sc_lo, o[dt][0]);
                    o[dt][1] = fmaf(static_cast<float>(dv[1]), sc_lo, o[dt][1]);
                    o[dt][2] = fmaf(static_cast<float>(dv[2]), sc_hi, o[dt][2]);
                    o[dt][3] = fmaf(static_cast<float>(dv[3]), sc_hi, o[dt][3]);
                } else {
                    mma_m16n8k32_u8_u8(dv[0], dv[1], dv[2], dv[3], pa[0], pa[1], pa[2], pa[3], vb0, vb1);
                    o[dt][0] = fmaf(static_cast<float>(dv[0] - pb_lo), sc_lo, o[dt][0]);
                    o[dt][1] = fmaf(static_cast<float>(dv[1] - pb_lo), sc_lo, o[dt][1]);
                    o[dt][2] = fmaf(static_cast<float>(dv[2] - pb_hi), sc_hi, o[dt][2]);
                    o[dt][3] = fmaf(static_cast<float>(dv[3] - pb_hi), sc_hi, o[dt][3]);
                }
            }
        };

        run_pv_half(s0, 0, 0);
        run_pv_half(s1, 4, 8);

        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
        if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

        if (has_next) {
            cp_async_wait_all();
            __syncthreads();
            if constexpr (KV_MODE == kKvModeK4V4) {
                unpack_k_k4v4_from_smem();
                __syncthreads();
            }
        }
    }

    // 3. Epilogue (2 rows/warp x 8 passes via sh.ep[NW][2][128])
    __syncthreads();
    const int d0 = lane * 4;
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    if constexpr (WRITE_PARTIAL) {
        if (t4 == 0) {
            if (q_idx_lo < total_q) {
                const int qt = q_idx_lo / gqa;
                const int hq = hkv * gqa + (q_idx_lo - qt * gqa);
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                part_m[sp_idx] = m_lo;
                part_l[sp_idx] = l_lo;
            }
            if (q_idx_hi < total_q) {
                const int qt = q_idx_hi / gqa;
                const int hq = hkv * gqa + (q_idx_hi - qt * gqa);
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                part_m[sp_idx] = m_hi;
                part_l[sp_idx] = l_hi;
            }
        }
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float mult = WRITE_PARTIAL ? 1.0f : ((half == 0) ? inv_lo : inv_hi);
        #pragma unroll 1
        for (int grp = 0; grp < 4; ++grp) {
            const int r0 = grp * 2;
            if (g == r0 || g == r0 + 1) {
                const int slot = g - r0;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    sh.ep[wp][slot][dt * 8 + t4 * 2 + 0] = ((half == 0) ? o[dt][0] : o[dt][2]) * mult;
                    sh.ep[wp][slot][dt * 8 + t4 * 2 + 1] = ((half == 0) ? o[dt][1] : o[dt][3]) * mult;
                }
            }
            __syncwarp();
            #pragma unroll
            for (int slot = 0; slot < 2; ++slot) {
                const int q_idx = q_base + wp * 16 + half * 8 + r0 + slot;
                if (q_idx >= total_q) continue;
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                float ov[4] = {
                    sh.ep[wp][slot][d0 + 0],
                    sh.ep[wp][slot][d0 + 1],
                    sh.ep[wp][slot][d0 + 2],
                    sh.ep[wp][slot][d0 + 3]
                };
                if constexpr (WRITE_PARTIAL) {
                    const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                    *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
                } else {
                    if constexpr (KV_MODE == kKvModeK4V4) {
                        wht128_warp_4(ov, lane);
                    }
                    if (Gate != nullptr) {
                        const uint2 graw = *reinterpret_cast<const uint2*>(
                            Gate + static_cast<size_t>(qt) * gate_row_stride + static_cast<size_t>(hq) * D + d0);
                        const auto* gb  = reinterpret_cast<const __nv_bfloat162*>(&graw);
                        const float2 g0 = __bfloat1622float2(gb[0]);
                        const float2 g1 = __bfloat1622float2(gb[1]);
                        ov[0] *= 1.0f / (1.0f + __expf(-g0.x));
                        ov[1] *= 1.0f / (1.0f + __expf(-g0.y));
                        ov[2] *= 1.0f / (1.0f + __expf(-g1.x));
                        ov[3] *= 1.0f / (1.0f + __expf(-g1.y));
                    }
                    uint2 out_raw;
                    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
                    ob[0] = __floats2bfloat162_rn(ov[0], ov[1]);
                    ob[1] = __floats2bfloat162_rn(ov[2], ov[3]);
                    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + d0) = out_raw;
                }
            }
            __syncwarp();
        }
    }
    if constexpr (WRITE_PARTIAL) {
        pdl_trigger();
    }
}

// ============================================================================
// KERNEL 4: Shared-KV `BKV = 32` K/V-Overlapped BF16-TC Kernel (`BF16`)
//   - Handles BOTH Split-KV (`WRITE_PARTIAL=true`: `T=2..256`) AND Direct Prefill (`T > 256`)!
//   - `NW = 4` (`BQ = 64`, 128T): `sh_q` (16 KiB) + `sh_k[32]` (8 KiB) + `sh_v[32]` (8 KiB) = 32 KiB
//     -> GUARANTEED 2-3 CTAs/SM (8-12 warps/SM) on RTX 5090 with 100% K/V overlapped `cp.async.cg`!
// ============================================================================
template <int NW, bool WRITE_PARTIAL, bool IS_TREE = false>
static __global__ __launch_bounds__(NW * 32, 2)
void dense_global_m3_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,            // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ Gate,         // nullable; [T, gate_row_stride]
    const __nv_bfloat16* __restrict__ K_pages_bf16, // [P, Hkv, 512, 128]
    const __nv_bfloat16* __restrict__ V_pages_bf16, // [P, Hkv, 512, 128]
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [T] (used when !IS_TREE)
    __nv_bfloat16*       __restrict__ Out,          // [T, Hq, 128]
    float*               __restrict__ part_m,       // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,       // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,       // [T, Hq, S_SPLITS, 128]
    int T, int Hq, int Hkv, int S_SPLITS, int min_blks_per_split,
    int gate_row_stride, float scale,
    const int32_t*       __restrict__ d_anchor_pos = nullptr,    // [1] when IS_TREE
    const uint32_t*      __restrict__ d_ancestor_mask = nullptr  // [T] when IS_TREE
) {
    constexpr int D   = kHeadDim;
    constexpr int BQ  = NW * 16;
    constexpr int BKV = 32;
    constexpr int N_THREADS = NW * 32;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int qb      = static_cast<int>(blockIdx.x);
    const int sp      = WRITE_PARTIAL ? static_cast<int>(blockIdx.y) : 0;
    const int hkv     = WRITE_PARTIAL ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);
    const int q_base  = qb * BQ;
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int anchor_pos = IS_TREE ? __ldg(d_anchor_pos) : 0;
    const int q_last     = min(total_q - 1, q_base + BQ - 1);
    const int t_last     = q_last / gqa;
    const int kv_end_cta = IS_TREE ? (anchor_pos + T) : (__ldg(pos_ids + t_last) + 1);
    const int cta_blks   = (kv_end_cta + 3) >> 2;

    int blk_beg = 0;
    int blk_end = cta_blks;

    if constexpr (WRITE_PARTIAL) {
        const int max_causal_len = IS_TREE ? (anchor_pos + T) : (__ldg(pos_ids + T - 1) + 1);
        const int total_blks_all = (max_causal_len + 3) >> 2;
        const int eff_sp = compute_eff_splits(max_causal_len, S_SPLITS, min_blks_per_split);
        if (sp >= eff_sp || cta_blks <= 0) {
            for (int i = tid; i < BQ; i += N_THREADS) {
                const int q_idx = q_base + i;
                if (q_idx < total_q) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                }
            }
            pdl_trigger();
            return;
        }
        const int b_chunk = (total_blks_all + eff_sp - 1) / eff_sp;
        blk_beg = sp * b_chunk;
        blk_end = min(min(blk_beg + b_chunk, total_blks_all), cta_blks);
        if (blk_beg >= blk_end) {
            for (int i = tid; i < BQ; i += N_THREADS) {
                const int q_idx = q_base + i;
                if (q_idx < total_q) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                }
            }
            pdl_trigger();
            return;
        }
    }

    const int kv_beg = blk_beg << 2;
    const int kv_end = min(blk_end << 2, kv_end_cta);

    // Total static SMEM for NW=4: 16 KiB + 16 KiB = 32 KiB -> 2-3 CTAs/SM!
    __shared__ alignas(16) __nv_bfloat16 sh_q[NW][16][D];
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[BKV][D]; // 8,192 B
            alignas(16) __nv_bfloat16 v[BKV][D]; // 8,192 B
        } kv;
        alignas(16) float ep[NW][8][D];          // 16,384 B
    } sh;

    // 1. Stage Q[NW][16][128] into XOR-swizzled SMEM
    {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r     = p * 2 + r_hi;
            const int q_idx = q_base + wp * 16 + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q_idx < total_q) {
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_q[wp][r][swz_bf16_128_chunk(r, c8)]) = qv;
        }
        __syncwarp();
    }

    const int q_idx_min = q_base + wp * 16;
    const int q_pos_min_warp = (!IS_TREE && q_idx_min < total_q) ? __ldg(pos_ids + (q_idx_min / gqa)) : -1;
    const int q_idx_lo = q_idx_min + g;
    const int q_idx_hi = q_idx_lo + 8;
    const int q_pos_lo = (!IS_TREE && q_idx_lo < total_q) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi = (!IS_TREE && q_idx_hi < total_q) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;
    const uint32_t q_anc_lo = (IS_TREE && q_idx_lo < total_q) ? __ldg(d_ancestor_mask + (q_idx_lo / gqa)) : 0u;
    const uint32_t q_anc_hi = (IS_TREE && q_idx_hi < total_q) ? __ldg(d_ancestor_mask + (q_idx_hi / gqa)) : 0u;

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const uint64_t l2_pol   = optc_l2_evict_first_policy();
    const float scale_log2e = scale * kLog2e;
    const int rq   = lane & 15;
    const int cq_h = lane >> 4;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int rv   = lane & 15;
    constexpr int kPassesBf = (BKV * 16) / N_THREADS; // 512 / 128 = 4

    auto issue_bf16_tile = [&](int tile_kv0, bool is_v) {
        #pragma unroll
        for (int p = 0; p < kPassesBf; ++p) {
            const int idx    = p * N_THREADS + tid; // 0..511
            const int tk     = idx >> 4;            // 0..31
            const int c8     = idx & 15;            // 0..15
            const int kv_pos = tile_kv0 + tk;
            __nv_bfloat16* dst = is_v
                ? &sh.kv.v[tk][swz_bf16_128_chunk(tk, c8)]
                : &sh.kv.k[tk][swz_bf16_128_chunk(tk, c8)];
            if (kv_pos < kv_end) {
                const int page_id = __ldg(page_table + (kv_pos >> 9));
                const int slot    = kv_pos & 511;
                const size_t off  = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + slot) * D + c8 * 8;
                const __nv_bfloat16* src = (is_v ? V_pages_bf16 : K_pages_bf16) + off;
                cp_async_cg_16_stream(dst, src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    if (kv_beg < kv_end) {
        issue_bf16_tile(kv_beg, false);
        cp_async_wait_all();
        __syncthreads();
    }

    for (int tile_kv0 = kv_beg; tile_kv0 < kv_end; tile_kv0 += BKV) {
        const int tile_n = min(BKV, kv_end - tile_kv0);

        issue_bf16_tile(tile_kv0, true); // Overlap V[cur] with Q@K^T!

        float s[4][4] = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[wp][rq][swz_bf16_128_chunk(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(a0, a1, a2, a3, aq);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[r_k][swz_bf16_128_chunk(r_k, kd * 2 + ck_h)]));
                ldmatrix_x2(b0, b1, ak);
                mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        float mt_lo = -1e30f, mt_hi = -1e30f;
        const bool all_unmasked = IS_TREE
            ? ((tile_n == BKV) && (tile_kv0 + BKV - 1 < anchor_pos))
            : ((tile_n == BKV) && (tile_kv0 + BKV - 1 <= q_pos_min_warp));
        if (all_unmasked) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] *= scale_log2e;
                s[nt][1] *= scale_log2e;
                s[nt][2] *= scale_log2e;
                s[nt][3] *= scale_log2e;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tk0 = nt * 8 + t4 * 2;
                const int tk1 = tk0 + 1;
                const int p0  = tile_kv0 + tk0;
                const int p1  = tile_kv0 + tk1;
                bool v0_lo, v1_lo, v0_hi, v1_hi;
                if constexpr (IS_TREE) {
                    const bool in0   = (tk0 < tile_n);
                    const bool in1   = (tk1 < tile_n);
                    const bool hist0 = (p0 < anchor_pos);
                    const bool hist1 = (p1 < anchor_pos);
                    const uint32_t j0 = static_cast<uint32_t>(p0 - anchor_pos);
                    const uint32_t j1 = static_cast<uint32_t>(p1 - anchor_pos);
                    const uint32_t bit0 = (in0 && !hist0 && j0 < 32u) ? (1u << j0) : 0u;
                    const uint32_t bit1 = (in1 && !hist1 && j1 < 32u) ? (1u << j1) : 0u;
                    v0_lo = in0 && (hist0 || ((q_anc_lo & bit0) != 0u));
                    v1_lo = in1 && (hist1 || ((q_anc_lo & bit1) != 0u));
                    v0_hi = in0 && (hist0 || ((q_anc_hi & bit0) != 0u));
                    v1_hi = in1 && (hist1 || ((q_anc_hi & bit1) != 0u));
                } else {
                    v0_lo = (tk0 < tile_n) && (p0 <= q_pos_lo);
                    v1_lo = (tk1 < tile_n) && (p1 <= q_pos_lo);
                    v0_hi = (tk0 < tile_n) && (p0 <= q_pos_hi);
                    v1_hi = (tk1 < tile_n) && (p1 <= q_pos_hi);
                }
                s[nt][0] = v0_lo ? (s[nt][0] * scale_log2e) : -1e30f;
                s[nt][1] = v1_lo ? (s[nt][1] * scale_log2e) : -1e30f;
                s[nt][2] = v0_hi ? (s[nt][2] * scale_log2e) : -1e30f;
                s[nt][3] = v1_hi ? (s[nt][3] * scale_log2e) : -1e30f;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const bool any_lo = (mt_lo > -1e29f);
        const bool any_hi = (mt_hi > -1e29f);
        const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
        const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
        const float al_lo = any_lo ? ((l_lo > 0.0f) ? ex2_approx_f32(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi = any_hi ? ((l_hi > 0.0f) ? ex2_approx_f32(m_hi - mn_hi) : 0.0f) : 1.0f;

        if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                o[dt][2] *= al_hi; o[dt][3] *= al_hi;
            }
        }

        float ps_lo = 0.0f, ps_hi = 0.0f;
        uint32_t pa[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int n0 = ks * 2;
            const int n1 = n0 + 1;
            const float p00 = (s[n0][0] > -1e29f) ? ex2_approx_f32(s[n0][0] - mn_lo) : 0.0f;
            const float p01 = (s[n0][1] > -1e29f) ? ex2_approx_f32(s[n0][1] - mn_lo) : 0.0f;
            const float p10 = (s[n1][0] > -1e29f) ? ex2_approx_f32(s[n1][0] - mn_lo) : 0.0f;
            const float p11 = (s[n1][1] > -1e29f) ? ex2_approx_f32(s[n1][1] - mn_lo) : 0.0f;
            ps_lo += (p00 + p01) + (p10 + p11);
            const float p02 = (s[n0][2] > -1e29f) ? ex2_approx_f32(s[n0][2] - mn_hi) : 0.0f;
            const float p03 = (s[n0][3] > -1e29f) ? ex2_approx_f32(s[n0][3] - mn_hi) : 0.0f;
            const float p12 = (s[n1][2] > -1e29f) ? ex2_approx_f32(s[n1][2] - mn_hi) : 0.0f;
            const float p13 = (s[n1][3] > -1e29f) ? ex2_approx_f32(s[n1][3] - mn_hi) : 0.0f;
            ps_hi += (p02 + p03) + (p12 + p13);
            pa[ks][0] = pack_f2_bf162_u32(p00, p01);
            pa[ks][1] = pack_f2_bf162_u32(p02, p03);
            pa[ks][2] = pack_f2_bf162_u32(p10, p11);
            pa[ks][3] = pack_f2_bf162_u32(p12, p13);
        }
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
        if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

        cp_async_wait_all();
        __syncthreads();

        const bool has_next = (tile_kv0 + BKV < kv_end);
        if (has_next) {
            issue_bf16_tile(tile_kv0 + BKV, false); // Overlap K[next] with P@V!
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int r_v = ks * 16 + rv;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.v[r_v][swz_bf16_128_chunk(r_v, dt)]));
                ldmatrix_x2_trans(vb0, vb1, av);
                mma_m16n8k16_bf16(o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                                  pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
            }
        }

        if (has_next) {
            cp_async_wait_all();
            __syncthreads();
        }
    }

    // Epilogue
    __syncthreads();
    const int d0 = lane * 4;
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    if constexpr (WRITE_PARTIAL) {
        if (t4 == 0) {
            if (q_idx_lo < total_q) {
                const int qt = q_idx_lo / gqa;
                const int hq = hkv * gqa + (q_idx_lo - qt * gqa);
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                part_m[sp_idx] = m_lo;
                part_l[sp_idx] = l_lo;
            }
            if (q_idx_hi < total_q) {
                const int qt = q_idx_hi / gqa;
                const int hq = hkv * gqa + (q_idx_hi - qt * gqa);
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                part_m[sp_idx] = m_hi;
                part_l[sp_idx] = l_hi;
            }
        }
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float mult = WRITE_PARTIAL ? 1.0f : ((half == 0) ? inv_lo : inv_hi);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            sh.ep[wp][g][dt * 8 + t4 * 2 + 0] = ((half == 0) ? o[dt][0] : o[dt][2]) * mult;
            sh.ep[wp][g][dt * 8 + t4 * 2 + 1] = ((half == 0) ? o[dt][1] : o[dt][3]) * mult;
        }
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            const int q_idx = q_base + wp * 16 + half * 8 + r;
            if (q_idx >= total_q) break;
            const int qt = q_idx / gqa;
            const int hq = hkv * gqa + (q_idx - qt * gqa);
            float ov[4] = {
                sh.ep[wp][r][d0 + 0],
                sh.ep[wp][r][d0 + 1],
                sh.ep[wp][r][d0 + 2],
                sh.ep[wp][r][d0 + 3]
            };
            if constexpr (WRITE_PARTIAL) {
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
            } else {
                if (Gate != nullptr) {
                    const uint2 graw = *reinterpret_cast<const uint2*>(
                        Gate + static_cast<size_t>(qt) * gate_row_stride + static_cast<size_t>(hq) * D + d0);
                    const auto* gb  = reinterpret_cast<const __nv_bfloat162*>(&graw);
                    const float2 g0 = __bfloat1622float2(gb[0]);
                    const float2 g1 = __bfloat1622float2(gb[1]);
                    ov[0] *= 1.0f / (1.0f + __expf(-g0.x));
                    ov[1] *= 1.0f / (1.0f + __expf(-g0.y));
                    ov[2] *= 1.0f / (1.0f + __expf(-g1.x));
                    ov[3] *= 1.0f / (1.0f + __expf(-g1.y));
                }
                uint2 out_raw;
                auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
                ob[0] = __floats2bfloat162_rn(ov[0], ov[1]);
                ob[1] = __floats2bfloat162_rn(ov[2], ov[3]);
                *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + d0) = out_raw;
            }
        }
        __syncwarp();
    }
    if constexpr (WRITE_PARTIAL) {
        pdl_trigger();
    }
}

// ============================================================================
// Wave M4-2c (`OPTC_MUSE_GLOBAL_PREFILL_M4=1`):
//   High-Throughput Direct Global Prefill (`K8V8`, `K4V4`, `BF16`, `BKV = 64`)
//   - 2-stage `cp.async.cg.shared.global.L2::256B` double-buffering (1 `__syncthreads()` per 64-tok
//     tile on K8V8, 2 on K4V4; L2-cached across 128+ Q-blocks sharing the exact same KV head!).
//   - Single uniform hoisted `page_id` per 16-block (`64`-tok) tile (0 per-thread page_table lookups!).
//   - Unified 64-token `P@V` INT32 accumulation (cuts I2F + FFMA in half, in-place s0/s1 overwrite!).
//   - Register-resident BF16 `Q` (`qa[8][4]`, ZERO `sh_q` SMEM in inner loop!) enabling `BQ=128, BKV=64`
//     in just 32.0 KiB static SMEM!
//   - 0B spills/stack/lmem, <= 36 KiB static SMEM, `10x` CUDA Graph `diff_bits == 0`.
// ============================================================================
__device__ __forceinline__ void quant_pack_p32_u8_with_inv(
    const float (&p)[4][4],
    float inv_lo, float inv_hi,
    int lane, int t4,
    uint32_t (&pa)[4]
) {
    const int src0 = (lane & ~3) | ((t4 & 1) << 1);
    const int src1 = src0 | 1;
    const uint32_t perm = (t4 < 2) ? 0x5410u : 0x7632u;

    {
        const uint32_t w_lo = quant_u8_clamped(p[0][0] * inv_lo)
                            | (quant_u8_clamped(p[0][1] * inv_lo) << 8)
                            | (quant_u8_clamped(p[1][0] * inv_lo) << 16)
                            | (quant_u8_clamped(p[1][1] * inv_lo) << 24);
        const uint32_t w_hi = quant_u8_clamped(p[0][2] * inv_hi)
                            | (quant_u8_clamped(p[0][3] * inv_hi) << 8)
                            | (quant_u8_clamped(p[1][2] * inv_hi) << 16)
                            | (quant_u8_clamped(p[1][3] * inv_hi) << 24);
        const uint32_t lo0 = __shfl_sync(0xffffffffu, w_lo, src0);
        const uint32_t lo1 = __shfl_sync(0xffffffffu, w_lo, src1);
        const uint32_t hi0 = __shfl_sync(0xffffffffu, w_hi, src0);
        const uint32_t hi1 = __shfl_sync(0xffffffffu, w_hi, src1);
        pa[0] = __byte_perm(lo0, lo1, perm);
        pa[1] = __byte_perm(hi0, hi1, perm);
    }
    {
        const uint32_t w_lo = quant_u8_clamped(p[2][0] * inv_lo)
                            | (quant_u8_clamped(p[2][1] * inv_lo) << 8)
                            | (quant_u8_clamped(p[3][0] * inv_lo) << 16)
                            | (quant_u8_clamped(p[3][1] * inv_lo) << 24);
        const uint32_t w_hi = quant_u8_clamped(p[2][2] * inv_hi)
                            | (quant_u8_clamped(p[2][3] * inv_hi) << 8)
                            | (quant_u8_clamped(p[3][2] * inv_hi) << 16)
                            | (quant_u8_clamped(p[3][3] * inv_hi) << 24);
        const uint32_t lo0 = __shfl_sync(0xffffffffu, w_lo, src0);
        const uint32_t lo1 = __shfl_sync(0xffffffffu, w_lo, src1);
        const uint32_t hi0 = __shfl_sync(0xffffffffu, w_hi, src0);
        const uint32_t hi1 = __shfl_sync(0xffffffffu, w_hi, src1);
        pa[2] = __byte_perm(lo0, lo1, perm);
        pa[3] = __byte_perm(hi0, hi1, perm);
    }
}

template <int KV_MODE, int NW, bool WRITE_PARTIAL = false>
static __global__ __launch_bounds__(NW * 32, (NW == 8 ? 1 : 2))
void dense_global_prefill_m4_i8_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ Gate,          // nullable; [T, gate_row_stride]
    const uint32_t*      __restrict__ KV_pages_q,    // K8V8: [P,Hkv,128,256] | K4V4: [P,Hkv,128,128]
    const float*         __restrict__ KV_pages_sc,   // [P, Hkv, 128, 8]
    const int32_t*       __restrict__ page_table,    // [max_pages]
    const int32_t*       __restrict__ pos_ids,       // [T]
    __nv_bfloat16*       __restrict__ Out,           // [T, Hq, 128]
    float*               __restrict__ part_m,        // [T, Hq, S_SPLITS] (when WRITE_PARTIAL)
    float*               __restrict__ part_l,        // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,        // [T, Hq, S_SPLITS, 128]
    int T, int Hq, int Hkv, int S_SPLITS, int min_blks_per_split,
    int gate_row_stride, float scale
) {
    constexpr int D         = kHeadDim;
    constexpr int BKV       = 64;
    constexpr int N_THREADS = NW * 32;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int qb      = static_cast<int>(blockIdx.x);
    const int grid_x  = static_cast<int>(gridDim.x);
    const int sp      = WRITE_PARTIAL ? static_cast<int>(blockIdx.y) : 0;
    const int hkv     = WRITE_PARTIAL ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);
    if (hkv >= Hkv || total_q <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    // Static SMEM: 32,768 B (union) + 3,072 B (scales/biases) = 35,840 B (35.0 KiB <= 48 KiB!)
    __shared__ union {
        struct {
            alignas(16) uint8_t  k[2][BKV][D];  // 16,384 B (2-stage K8V8)
            alignas(16) uint32_t v[2][16][D];   // 16,384 B (2-stage K8V8)
        } kv2;
        struct {
            alignas(16) uint8_t  k[BKV][D];     //  8,192 B (unpacked K4V4)
            alignas(16) uint32_t v[16][D];      //  8,192 B (unpacked K4V4)
            alignas(16) uint32_t raw[2][2048];  // 16,384 B (2-stage raw 8 KiB K4V4!)
        } k4;
        alignas(16) uint8_t q_i8[NW][16][D];    //  8,192 B (NW=4) or 16,384 B (NW=8)
        alignas(16) float   ep[NW][2][D];       //  4,096 B (NW=4) or  8,192 B (NW=8)
    } sh;
    __shared__ alignas(16) float   sh_ksc[2][BKV];
    __shared__ alignas(16) float   sh_vsc[2][BKV];
    __shared__ alignas(16) float   sh_qsc_hi[NW][16];
    __shared__ alignas(16) float   sh_qsc_lo[NW][16];
    __shared__ alignas(16) int32_t sh_qbias_hi[NW][16];
    __shared__ alignas(16) int32_t sh_qbias_lo[NW][16];

    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int g_hi = g >> 2;
    const int g_lo = g & 3;
    constexpr int kPasses512 = 512 / N_THREADS; // 2 for NW=8, 4 for NW=4
    constexpr int kPasses256 = 256 / N_THREADS; // 1 for NW=8, 2 for NW=4

    const int n_qwarps       = (total_q + 15) >> 4;
    const int warps_per_wave = grid_x * NW;
    const int n_passes       = WRITE_PARTIAL ? 1 : ((n_qwarps + warps_per_wave - 1) / warps_per_wave);

    for (int pass = 0; pass < n_passes; ++pass) {
        int w_beg = 0, w_cnt = 0;
        if constexpr (WRITE_PARTIAL) {
            w_beg = qb * NW;
            w_cnt = min(NW, n_qwarps - w_beg);
        } else {
            const int pass_global_beg = pass * warps_per_wave;
            const int pass_total      = min(warps_per_wave, n_qwarps - pass_global_beg);
            const int idx_cta         = ((pass & 1) == 0) ? qb : (grid_x - 1 - qb);
            const int base_w          = pass_total / grid_x;
            const int rem_w           = pass_total - base_w * grid_x;
            w_cnt = base_w + ((idx_cta < rem_w) ? 1 : 0);
            w_beg = pass_global_beg + idx_cta * base_w + min(idx_cta, rem_w);
        }
        if (w_cnt <= 0) continue;

        const int q_base     = w_beg * 16;
        const int pass_q_end = min(total_q, (w_beg + w_cnt) * 16);
        if (q_base >= pass_q_end) continue;

        const int q_last     = pass_q_end - 1;
        const int kv_end_cta = __ldg(pos_ids + (q_last / gqa)) + 1;
        const int cta_blks   = (kv_end_cta + 3) >> 2;
        const bool warp_act  = (wp < w_cnt);

        int blk_beg = 0;
        int blk_end = cta_blks;
        if constexpr (WRITE_PARTIAL) {
            const int max_causal_len = __ldg(pos_ids + T - 1) + 1;
            const int total_blks_all = (max_causal_len + 3) >> 2;
            const int eff_sp = compute_eff_splits(max_causal_len, S_SPLITS, min_blks_per_split);
            if (sp >= eff_sp || cta_blks <= 0) {
                for (int i = tid; i < w_cnt * 16; i += N_THREADS) {
                    const int q_idx = q_base + i;
                    if (q_idx < pass_q_end) {
                        const int qt = q_idx / gqa;
                        const int hq = hkv * gqa + (q_idx - qt * gqa);
                        part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                    }
                }
                pdl_trigger();
                return;
            }
            // Align split chunk to 16 blocks (64 tokens) -> EVERY tile stays inside ONE single 128-blk page!
            const int raw_chunk = (total_blks_all + eff_sp - 1) / eff_sp;
            const int b_chunk   = (raw_chunk + 15) & ~15;
            blk_beg = sp * b_chunk;
            blk_end = min(min(blk_beg + b_chunk, total_blks_all), cta_blks);
            if (blk_beg >= blk_end) {
                for (int i = tid; i < w_cnt * 16; i += N_THREADS) {
                    const int q_idx = q_base + i;
                    if (q_idx < pass_q_end) {
                        const int qt = q_idx / gqa;
                        const int hq = hkv * gqa + (q_idx - qt * gqa);
                        part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                    }
                }
                pdl_trigger();
                return;
            }
        }

        if (pass > 0) {
            __syncthreads(); // Ensure previous pass epilogue finished reading sh.ep!
        }

        // 1. Prologue: 2-term Q_i8 (`Q = qsc_hi*Q_hi + qsc_lo*Q_lo`, 14-bit exactness!) -> qa_hi & qa_lo
        uint32_t qa_hi[4][4];
        uint32_t qa_lo[4][4];
        if (warp_act) {
            const int d0   = lane * 4;
            const int rq   = lane & 15;
            const int cq_h = lane >> 4;
            for (int r = 0; r < 16; ++r) {
                const int q_idx = q_base + wp * 16 + r;
                uint32_t q8_hi = 0u;
                float qsc_hi_eff = 0.0f;
                int32_t qbias_hi = 0;
                if (q_idx < pass_q_end) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                        Q + (static_cast<size_t>(qt) * Hq + hq) * D + d0));
                    const auto* qb_p = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                    const float2 f0  = __bfloat1622float2(qb_p[0]);
                    const float2 f1  = __bfloat1622float2(qb_p[1]);
                    float qf[4] = {f0.x, f0.y, f1.x, f1.y};
                    if constexpr (KV_MODE == kKvModeK4V4) {
                        wht128_warp_4(qf, lane);
                    }
                    float amax_hi = fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])), fmaxf(fabsf(qf[2]), fabsf(qf[3])));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xffffffffu, amax_hi, off));
                    const float sc_hi = fmaxf(amax_hi * (1.0f / 127.0f), 1e-12f);
                    qsc_hi_eff = sc_hi * scale * kLog2e;
                    q8_hi = pack4_s8_u32(qf[0], qf[1], qf[2], qf[3], 1.0f / sc_hi);
                    if constexpr (KV_MODE == kKvModeK4V4) {
                        int32_t s_hi = __dp4a(static_cast<int32_t>(q8_hi), 0x01010101, 0);
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
                        qbias_hi = s_hi * 8;
                    }
                }
                reinterpret_cast<uint32_t*>(sh.q_i8[wp][r])[swz_i8_128_u32(r, lane)] = q8_hi;
                if (lane == 0) {
                    sh_qsc_hi[wp][r]   = qsc_hi_eff;
                    sh_qbias_hi[wp][r] = qbias_hi;
                }
            }
            __syncwarp();
            #pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.q_i8[wp][rq][swz_i8_128_b(rq, kd * 2 + cq_h)]));
                ldmatrix_x4(qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], aq);
            }
            __syncwarp();

            for (int r = 0; r < 16; ++r) {
                const int q_idx = q_base + wp * 16 + r;
                uint32_t q8_lo = 0u;
                float qsc_lo_eff = 0.0f;
                int32_t qbias_lo = 0;
                if (q_idx < pass_q_end) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                        Q + (static_cast<size_t>(qt) * Hq + hq) * D + d0));
                    const auto* qb_p = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                    const float2 f0  = __bfloat1622float2(qb_p[0]);
                    const float2 f1  = __bfloat1622float2(qb_p[1]);
                    float qf[4] = {f0.x, f0.y, f1.x, f1.y};
                    if constexpr (KV_MODE == kKvModeK4V4) {
                        wht128_warp_4(qf, lane);
                    }
                    const uint32_t q8_hi = reinterpret_cast<uint32_t*>(sh.q_i8[wp][r])[swz_i8_128_u32(r, lane)];
                    const float sc_hi = sh_qsc_hi[wp][r] / (scale * kLog2e);
                    float qr[4] = {
                        qf[0] - static_cast<float>(static_cast<int8_t>(q8_hi & 0xFFu)) * sc_hi,
                        qf[1] - static_cast<float>(static_cast<int8_t>((q8_hi >> 8) & 0xFFu)) * sc_hi,
                        qf[2] - static_cast<float>(static_cast<int8_t>((q8_hi >> 16) & 0xFFu)) * sc_hi,
                        qf[3] - static_cast<float>(static_cast<int8_t>((q8_hi >> 24) & 0xFFu)) * sc_hi
                    };
                    float amax_lo = fmaxf(fmaxf(fabsf(qr[0]), fabsf(qr[1])), fmaxf(fabsf(qr[2]), fabsf(qr[3])));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xffffffffu, amax_lo, off));
                    const float sc_lo = fmaxf(amax_lo * (1.0f / 127.0f), 1e-12f);
                    qsc_lo_eff = sc_lo * scale * kLog2e;
                    q8_lo = pack4_s8_u32(qr[0], qr[1], qr[2], qr[3], 1.0f / sc_lo);
                    if constexpr (KV_MODE == kKvModeK4V4) {
                        int32_t s_lo = __dp4a(static_cast<int32_t>(q8_lo), 0x01010101, 0);
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
                        qbias_lo = s_lo * 8;
                    }
                }
                reinterpret_cast<uint32_t*>(sh.q_i8[wp][r])[swz_i8_128_u32(r, lane)] = q8_lo;
                if (lane == 0) {
                    sh_qsc_lo[wp][r]   = qsc_lo_eff;
                    sh_qbias_lo[wp][r] = qbias_lo;
                }
            }
            __syncwarp();
            #pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.q_i8[wp][rq][swz_i8_128_b(rq, kd * 2 + cq_h)]));
                ldmatrix_x4(qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], aq);
            }
        }
        __syncthreads(); // Free sh.q_i8 before 2-stage KV loads!

        const int q_idx_min      = q_base + wp * 16;
        const bool warp_full     = warp_act && (q_idx_min + 15 < pass_q_end);
        const int q_pos_min_warp = warp_full ? __ldg(pos_ids + (q_idx_min / gqa)) : -1;
        const int q_idx_lo       = q_idx_min + g;
        const int q_idx_hi       = q_idx_lo + 8;
        const int q_pos_lo       = (warp_act && q_idx_lo < pass_q_end) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
        const int q_pos_hi       = (warp_act && q_idx_hi < pass_q_end) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;

        float m_lo = -1e30f, l_lo = 0.0f;
        float m_hi = -1e30f, l_hi = 0.0f;
        float o[16][4];
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
        }

        auto issue_kv_tile = [&](int stage, int tile_blk0) {
            const int page_id = __ldg(page_table + (tile_blk0 >> 7));
            const size_t tile_blk_base = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + (tile_blk0 & 127);
            const float* tile_sc = KV_pages_sc + tile_blk_base * 8;
            const bool full_tile = (tile_blk0 + 16 <= blk_end);

            if constexpr (KV_MODE == kKvModeK8V8) {
                const uint32_t* tile_q = KV_pages_q + tile_blk_base * 256;
                if (full_tile) {
                    #pragma unroll
                    for (int p = 0; p < kPasses512; ++p) {
                        const int idx = p * N_THREADS + tid;
                        const int tk  = idx >> 3;
                        const int c16 = idx & 7;
                        const int bk  = tk >> 2;
                        cp_async_cg_16_cached(&sh.kv2.k[stage][tk][swz_i8_128_b(tk, c16)],
                                              tile_q + bk * 256 + (tk & 3) * 32 + c16 * 4);
                        const int bv   = idx >> 5;
                        const int d_c4 = idx & 31;
                        cp_async_cg_16_cached(&sh.kv2.v[stage][bv][swz_vblk_u32(bv, d_c4)],
                                              tile_q + bv * 256 + 128 + d_c4 * 4);
                    }
                    if (tid < 16) {
                        cp_async_cg_16_cached(&sh_ksc[stage][tid * 4], tile_sc + tid * 8);
                        cp_async_cg_16_cached(&sh_vsc[stage][tid * 4], tile_sc + tid * 8 + 4);
                    }
                } else {
                    #pragma unroll 1
                    for (int p = 0; p < kPasses512; ++p) {
                        const int idx = p * N_THREADS + tid;
                        const int tk  = idx >> 3;
                        const int c16 = idx & 7;
                        const int bk  = tk >> 2;
                        uint8_t* kdst = &sh.kv2.k[stage][tk][swz_i8_128_b(tk, c16)];
                        if (tile_blk0 + bk < blk_end) {
                            cp_async_cg_16_cached(kdst, tile_q + bk * 256 + (tk & 3) * 32 + c16 * 4);
                        } else {
                            *reinterpret_cast<uint4*>(kdst) = make_uint4(0u, 0u, 0u, 0u);
                        }
                        const int bv   = idx >> 5;
                        const int d_c4 = idx & 31;
                        uint32_t* vdst = &sh.kv2.v[stage][bv][swz_vblk_u32(bv, d_c4)];
                        if (tile_blk0 + bv < blk_end) {
                            cp_async_cg_16_cached(vdst, tile_q + bv * 256 + 128 + d_c4 * 4);
                        } else {
                            *reinterpret_cast<uint4*>(vdst) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    if (tid < 16) {
                        if (tile_blk0 + tid < blk_end) {
                            cp_async_cg_16_cached(&sh_ksc[stage][tid * 4], tile_sc + tid * 8);
                            cp_async_cg_16_cached(&sh_vsc[stage][tid * 4], tile_sc + tid * 8 + 4);
                        } else {
                            *reinterpret_cast<uint4*>(&sh_ksc[stage][tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(&sh_vsc[stage][tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            } else {
                const uint32_t* tile_q = KV_pages_q + tile_blk_base * 128;
                if (full_tile) {
                    #pragma unroll
                    for (int p = 0; p < kPasses512; ++p) {
                        const int idx = p * N_THREADS + tid;
                        cp_async_cg_16_cached(&sh.k4.raw[stage][idx * 4], tile_q + idx * 4);
                    }
                    if (tid < 16) {
                        cp_async_cg_16_cached(&sh_ksc[stage][tid * 4], tile_sc + tid * 8);
                        cp_async_cg_16_cached(&sh_vsc[stage][tid * 4], tile_sc + tid * 8 + 4);
                    }
                } else {
                    #pragma unroll 1
                    for (int p = 0; p < kPasses512; ++p) {
                        const int idx = p * N_THREADS + tid;
                        const int b   = idx >> 5;
                        uint32_t* dst = &sh.k4.raw[stage][idx * 4];
                        if (tile_blk0 + b < blk_end) {
                            cp_async_cg_16_cached(dst, tile_q + idx * 4);
                        } else {
                            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    if (tid < 16) {
                        if (tile_blk0 + tid < blk_end) {
                            cp_async_cg_16_cached(&sh_ksc[stage][tid * 4], tile_sc + tid * 8);
                            cp_async_cg_16_cached(&sh_vsc[stage][tid * 4], tile_sc + tid * 8 + 4);
                        } else {
                            *reinterpret_cast<uint4*>(&sh_ksc[stage][tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(&sh_vsc[stage][tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            }
            cp_async_commit();
        };

        auto unpack_k4v4_stage = [&](int stage) {
            if constexpr (KV_MODE == kKvModeK4V4) {
                #pragma unroll
                for (int p = 0; p < kPasses256; ++p) {
                    const int idx = p * N_THREADS + tid; // 0..255
                    const int b   = idx >> 4;            // 0..15
                    const int sub = idx & 15;            // 0..15
                    // 1) PRMT-accelerated K nibble unpack (4 instrs per 8 nibbles!)
                    const int tok_in_b = sub >> 2;
                    const int c4       = sub & 3;
                    const int tk       = b * 4 + tok_in_b;
                    const uint4 ku4 = *reinterpret_cast<const uint4*>(&sh.k4.raw[stage][b * 128 + sub * 4]);
                    const uint32_t k0l = ku4.x & 0x0F0F0F0Fu, k0h = (ku4.x >> 4) & 0x0F0F0F0Fu;
                    const uint32_t k1l = ku4.y & 0x0F0F0F0Fu, k1h = (ku4.y >> 4) & 0x0F0F0F0Fu;
                    const uint32_t k2l = ku4.z & 0x0F0F0F0Fu, k2h = (ku4.z >> 4) & 0x0F0F0F0Fu;
                    const uint32_t k3l = ku4.w & 0x0F0F0F0Fu, k3h = (ku4.w >> 4) & 0x0F0F0F0Fu;
                    uint4 u0, u1;
                    u0.x = __byte_perm(k0l, k0h, 0x5140u);
                    u0.y = __byte_perm(k0l, k0h, 0x7362u);
                    u0.z = __byte_perm(k1l, k1h, 0x5140u);
                    u0.w = __byte_perm(k1l, k1h, 0x7362u);
                    u1.x = __byte_perm(k2l, k2h, 0x5140u);
                    u1.y = __byte_perm(k2l, k2h, 0x7362u);
                    u1.z = __byte_perm(k3l, k3h, 0x5140u);
                    u1.w = __byte_perm(k3l, k3h, 0x7362u);
                    *reinterpret_cast<uint4*>(&sh.k4.k[tk][swz_i8_128_b(tk, c4 * 2 + 0)]) = u0;
                    *reinterpret_cast<uint4*>(&sh.k4.k[tk][swz_i8_128_b(tk, c4 * 2 + 1)]) = u1;

                    // 2) PRMT-accelerated V 4x8 nibble transpose (2.7x fewer bit-ops!)
                    const uint32_t* vb = &sh.k4.raw[stage][b * 128 + 64];
                    const uint32_t v0 = vb[0 * 16 + sub];
                    const uint32_t v1 = vb[1 * 16 + sub];
                    const uint32_t v2 = vb[2 * 16 + sub];
                    const uint32_t v3 = vb[3 * 16 + sub];
                    const uint32_t v0l = v0 & 0x0F0F0F0Fu, v1l = v1 & 0x0F0F0F0Fu;
                    const uint32_t v2l = v2 & 0x0F0F0F0Fu, v3l = v3 & 0x0F0F0F0Fu;
                    const uint32_t v0h = (v0 >> 4) & 0x0F0F0F0Fu, v1h = (v1 >> 4) & 0x0F0F0F0Fu;
                    const uint32_t v2h = (v2 >> 4) & 0x0F0F0F0Fu, v3h = (v3 >> 4) & 0x0F0F0F0Fu;
                    const uint32_t t0l = __byte_perm(v0l, v1l, 0x5140u);
                    const uint32_t t1l = __byte_perm(v2l, v3l, 0x5140u);
                    const uint32_t t2l = __byte_perm(v0l, v1l, 0x7362u);
                    const uint32_t t3l = __byte_perm(v2l, v3l, 0x7362u);
                    const uint32_t t0h = __byte_perm(v0h, v1h, 0x5140u);
                    const uint32_t t1h = __byte_perm(v2h, v3h, 0x5140u);
                    const uint32_t t2h = __byte_perm(v0h, v1h, 0x7362u);
                    const uint32_t t3h = __byte_perm(v2h, v3h, 0x7362u);
                    uint4 o0, o1;
                    o0.x = __byte_perm(t0l, t1l, 0x5410u);
                    o0.y = __byte_perm(t0h, t1h, 0x5410u);
                    o0.z = __byte_perm(t0l, t1l, 0x7632u);
                    o0.w = __byte_perm(t0h, t1h, 0x7632u);
                    o1.x = __byte_perm(t2l, t3l, 0x5410u);
                    o1.y = __byte_perm(t2h, t3h, 0x5410u);
                    o1.z = __byte_perm(t2l, t3l, 0x7632u);
                    o1.w = __byte_perm(t2h, t3h, 0x7632u);
                    *reinterpret_cast<uint4*>(&sh.k4.v[b][swz_vblk_u32(b, sub * 2 + 0)]) = o0;
                    *reinterpret_cast<uint4*>(&sh.k4.v[b][swz_vblk_u32(b, sub * 2 + 1)]) = o1;
                }
            }
        };

        // Prefetch first tile into stage 0
        if (blk_beg < blk_end) {
            issue_kv_tile(0, blk_beg);
        }

        // 2. Main 2-Stage Double-Buffered BKV=64 Loop (ALL warps cooperate on KV; only `warp_act` computes!)
        int cur = 0;
        const int kv_end_loop = min(blk_end << 2, kv_end_cta);
        for (int tile_blk0 = blk_beg; tile_blk0 < blk_end; tile_blk0 += 16) {
            const int tile_kv0 = tile_blk0 << 2;
            const int tile_n   = min(BKV, kv_end_loop - tile_kv0);

            cp_async_wait_all();
            __syncthreads();

            if (tile_blk0 + 16 < blk_end) {
                issue_kv_tile(cur ^ 1, tile_blk0 + 16);
            }
            if constexpr (KV_MODE == kKvModeK4V4) {
                unpack_k4v4_stage(cur);
                __syncthreads();
            }

            if (warp_act) {
                float s0[4][4], s1[4][4];
                float mt_lo = -1e30f;
                float mt_hi = -1e30f;
                const bool all_unmasked = (tile_n == BKV) && warp_full && (tile_kv0 + BKV - 1 <= q_pos_min_warp);

                auto compute_qk_half = [&](float (&s_out)[4][4], int nt_base) {
                    const float   qsc_hi_0   = sh_qsc_hi[wp][g];
                    const float   qsc_hi_1   = sh_qsc_hi[wp][g + 8];
                    const float   qsc_lo_0   = sh_qsc_lo[wp][g];
                    const float   qsc_lo_1   = sh_qsc_lo[wp][g + 8];
                    const int32_t qbias_hi_0 = sh_qbias_hi[wp][g];
                    const int32_t qbias_hi_1 = sh_qbias_hi[wp][g + 8];
                    const int32_t qbias_lo_0 = sh_qbias_lo[wp][g];
                    const int32_t qbias_lo_1 = sh_qbias_lo[wp][g + 8];
                    // 2-way interleaved m-pairs -> 4 independent IMMA chains per warp (hides 16-cycle latency!)
                    #pragma unroll
                    for (int mp = 0; mp < 2; ++mp) {
                        const int m0  = mp * 2;
                        const int m1  = m0 + 1;
                        const int nt0 = nt_base + m0;
                        const int nt1 = nt_base + m1;
                        int32_t id0_hi[4] = {0, 0, 0, 0}, id0_lo[4] = {0, 0, 0, 0};
                        int32_t id1_hi[4] = {0, 0, 0, 0}, id1_lo[4] = {0, 0, 0, 0};
                        const int r_k0 = nt0 * 8 + rk;
                        const int r_k1 = nt1 * 8 + rk;
                        #pragma unroll
                        for (int kd = 0; kd < 4; ++kd) {
                            uint32_t b00, b01, b10, b11;
                            const uint8_t* kp0 = (KV_MODE == kKvModeK8V8)
                                ? &sh.kv2.k[cur][r_k0][swz_i8_128_b(r_k0, kd * 2 + ck_h)]
                                : &sh.k4.k[r_k0][swz_i8_128_b(r_k0, kd * 2 + ck_h)];
                            const uint8_t* kp1 = (KV_MODE == kKvModeK8V8)
                                ? &sh.kv2.k[cur][r_k1][swz_i8_128_b(r_k1, kd * 2 + ck_h)]
                                : &sh.k4.k[r_k1][swz_i8_128_b(r_k1, kd * 2 + ck_h)];
                            ldmatrix_x2(b00, b01, static_cast<uint32_t>(__cvta_generic_to_shared(kp0)));
                            ldmatrix_x2(b10, b11, static_cast<uint32_t>(__cvta_generic_to_shared(kp1)));
                            if constexpr (KV_MODE == kKvModeK8V8) {
                                mma_m16n8k32_s8_s8(id0_hi[0], id0_hi[1], id0_hi[2], id0_hi[3],
                                                   qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b00, b01);
                                mma_m16n8k32_s8_s8(id1_hi[0], id1_hi[1], id1_hi[2], id1_hi[3],
                                                   qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b10, b11);
                                mma_m16n8k32_s8_s8(id0_lo[0], id0_lo[1], id0_lo[2], id0_lo[3],
                                                   qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b00, b01);
                                mma_m16n8k32_s8_s8(id1_lo[0], id1_lo[1], id1_lo[2], id1_lo[3],
                                                   qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b10, b11);
                            } else {
                                mma_m16n8k32_s8_u8(id0_hi[0], id0_hi[1], id0_hi[2], id0_hi[3],
                                                   qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b00, b01);
                                mma_m16n8k32_s8_u8(id1_hi[0], id1_hi[1], id1_hi[2], id1_hi[3],
                                                   qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b10, b11);
                                mma_m16n8k32_s8_u8(id0_lo[0], id0_lo[1], id0_lo[2], id0_lo[3],
                                                   qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b00, b01);
                                mma_m16n8k32_s8_u8(id1_lo[0], id1_lo[1], id1_lo[2], id1_lo[3],
                                                   qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b10, b11);
                            }
                        }
                        auto finalize_m = [&](int m, int nt, const int32_t (&id_hi)[4], const int32_t (&id_lo)[4]) {
                            const int tk0 = nt * 8 + t4 * 2;
                            const float ksc0 = sh_ksc[cur][tk0];
                            const float ksc1 = sh_ksc[cur][tk0 + 1];
                            if (all_unmasked) {
                                if constexpr (KV_MODE == kKvModeK8V8) {
                                    s_out[m][0] = fmaf(static_cast<float>(id_lo[0]), qsc_lo_0, static_cast<float>(id_hi[0]) * qsc_hi_0) * ksc0;
                                    s_out[m][1] = fmaf(static_cast<float>(id_lo[1]), qsc_lo_0, static_cast<float>(id_hi[1]) * qsc_hi_0) * ksc1;
                                    s_out[m][2] = fmaf(static_cast<float>(id_lo[2]), qsc_lo_1, static_cast<float>(id_hi[2]) * qsc_hi_1) * ksc0;
                                    s_out[m][3] = fmaf(static_cast<float>(id_lo[3]), qsc_lo_1, static_cast<float>(id_hi[3]) * qsc_hi_1) * ksc1;
                                } else {
                                    s_out[m][0] = fmaf(static_cast<float>(id_lo[0] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[0] - qbias_hi_0) * qsc_hi_0) * ksc0;
                                    s_out[m][1] = fmaf(static_cast<float>(id_lo[1] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[1] - qbias_hi_0) * qsc_hi_0) * ksc1;
                                    s_out[m][2] = fmaf(static_cast<float>(id_lo[2] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[2] - qbias_hi_1) * qsc_hi_1) * ksc0;
                                    s_out[m][3] = fmaf(static_cast<float>(id_lo[3] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[3] - qbias_hi_1) * qsc_hi_1) * ksc1;
                                }
                            } else {
                                const int tk1 = tk0 + 1;
                                const int p0  = tile_kv0 + tk0;
                                const int p1  = tile_kv0 + tk1;
                                const bool v0_lo = (tk0 < tile_n) && (p0 <= q_pos_lo);
                                const bool v1_lo = (tk1 < tile_n) && (p1 <= q_pos_lo);
                                const bool v0_hi = (tk0 < tile_n) && (p0 <= q_pos_hi);
                                const bool v1_hi = (tk1 < tile_n) && (p1 <= q_pos_hi);
                                if constexpr (KV_MODE == kKvModeK8V8) {
                                    s_out[m][0] = v0_lo ? (fmaf(static_cast<float>(id_lo[0]), qsc_lo_0, static_cast<float>(id_hi[0]) * qsc_hi_0) * ksc0) : -1e30f;
                                    s_out[m][1] = v1_lo ? (fmaf(static_cast<float>(id_lo[1]), qsc_lo_0, static_cast<float>(id_hi[1]) * qsc_hi_0) * ksc1) : -1e30f;
                                    s_out[m][2] = v0_hi ? (fmaf(static_cast<float>(id_lo[2]), qsc_lo_1, static_cast<float>(id_hi[2]) * qsc_hi_1) * ksc0) : -1e30f;
                                    s_out[m][3] = v1_hi ? (fmaf(static_cast<float>(id_lo[3]), qsc_lo_1, static_cast<float>(id_hi[3]) * qsc_hi_1) * ksc1) : -1e30f;
                                } else {
                                    s_out[m][0] = v0_lo ? (fmaf(static_cast<float>(id_lo[0] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[0] - qbias_hi_0) * qsc_hi_0) * ksc0) : -1e30f;
                                    s_out[m][1] = v1_lo ? (fmaf(static_cast<float>(id_lo[1] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[1] - qbias_hi_0) * qsc_hi_0) * ksc1) : -1e30f;
                                    s_out[m][2] = v0_hi ? (fmaf(static_cast<float>(id_lo[2] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[2] - qbias_hi_1) * qsc_hi_1) * ksc0) : -1e30f;
                                    s_out[m][3] = v1_hi ? (fmaf(static_cast<float>(id_lo[3] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[3] - qbias_hi_1) * qsc_hi_1) * ksc1) : -1e30f;
                                }
                            }
                            mt_lo = fmaxf(mt_lo, fmaxf(s_out[m][0], s_out[m][1]));
                            mt_hi = fmaxf(mt_hi, fmaxf(s_out[m][2], s_out[m][3]));
                        };
                        finalize_m(m0, nt0, id0_hi, id0_lo);
                        finalize_m(m1, nt1, id1_hi, id1_lo);
                    }
                };

                compute_qk_half(s0, 0);
                compute_qk_half(s1, 4);

                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

                const bool any_lo = (mt_lo > -1e29f);
                const bool any_hi = (mt_hi > -1e29f);
                const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
                const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
                const float al_lo = any_lo ? ((l_lo > 0.0f) ? ex2_approx_f32(m_lo - mn_lo) : 0.0f) : 1.0f;
                const float al_hi = any_hi ? ((l_hi > 0.0f) ? ex2_approx_f32(m_hi - mn_hi) : 0.0f) : 1.0f;

                if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                        o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                    }
                }

                float ps_lo = 0.0f, ps_hi = 0.0f;
                float pmax_lo = 0.0f, pmax_hi = 0.0f;
                auto softmax_vsc_inplace = [&](float (&s_io)[4][4], int nt_base) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const int tk0 = (nt_base + m) * 8 + t4 * 2;
                        const float vsc0 = sh_vsc[cur][tk0];
                        const float vsc1 = sh_vsc[cur][tk0 + 1];
                        const float p0 = (s_io[m][0] > -1e29f) ? ex2_approx_f32(s_io[m][0] - mn_lo) : 0.0f;
                        const float p1 = (s_io[m][1] > -1e29f) ? ex2_approx_f32(s_io[m][1] - mn_lo) : 0.0f;
                        const float p2 = (s_io[m][2] > -1e29f) ? ex2_approx_f32(s_io[m][2] - mn_hi) : 0.0f;
                        const float p3 = (s_io[m][3] > -1e29f) ? ex2_approx_f32(s_io[m][3] - mn_hi) : 0.0f;
                        ps_lo += p0 + p1;
                        ps_hi += p2 + p3;
                        const float pv0 = p0 * vsc0;
                        const float pv1 = p1 * vsc1;
                        const float pv2 = p2 * vsc0;
                        const float pv3 = p3 * vsc1;
                        s_io[m][0] = pv0; s_io[m][1] = pv1;
                        s_io[m][2] = pv2; s_io[m][3] = pv3;
                        pmax_lo = fmaxf(pmax_lo, fmaxf(pv0, pv1));
                        pmax_hi = fmaxf(pmax_hi, fmaxf(pv2, pv3));
                    }
                };
                softmax_vsc_inplace(s0, 0);
                softmax_vsc_inplace(s1, 4);

                ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
                ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
                ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
                ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
                if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
                if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

                pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xffffffffu, pmax_lo, 1));
                pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xffffffffu, pmax_lo, 2));
                pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xffffffffu, pmax_hi, 1));
                pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xffffffffu, pmax_hi, 2));

                const float inv_lo = (pmax_lo > 0.0f) ? (255.0f / pmax_lo) : 0.0f;
                const float inv_hi = (pmax_hi > 0.0f) ? (255.0f / pmax_hi) : 0.0f;
                const float sc_lo  = pmax_lo * (1.0f / 255.0f);
                const float sc_hi  = pmax_hi * (1.0f / 255.0f);

                uint32_t pa0[4], pa1[4];
                quant_pack_p32_u8_with_inv(s0, inv_lo, inv_hi, lane, t4, pa0);
                quant_pack_p32_u8_with_inv(s1, inv_lo, inv_hi, lane, t4, pa1);

                int32_t pb_lo = 0, pb_hi = 0;
                if constexpr (KV_MODE == kKvModeK4V4) {
                    uint32_t sl = __dp4a(pa0[0], 0x01010101u, 0u) + __dp4a(pa0[2], 0x01010101u, 0u)
                                + __dp4a(pa1[0], 0x01010101u, 0u) + __dp4a(pa1[2], 0x01010101u, 0u);
                    uint32_t sh_b = __dp4a(pa0[1], 0x01010101u, 0u) + __dp4a(pa0[3], 0x01010101u, 0u)
                                  + __dp4a(pa1[1], 0x01010101u, 0u) + __dp4a(pa1[3], 0x01010101u, 0u);
                    sl   += __shfl_xor_sync(0xffffffffu, sl,   1); sl   += __shfl_xor_sync(0xffffffffu, sl,   2);
                    sh_b += __shfl_xor_sync(0xffffffffu, sh_b, 1); sh_b += __shfl_xor_sync(0xffffffffu, sh_b, 2);
                    pb_lo = static_cast<int32_t>(sl * 8u);
                    pb_hi = static_cast<int32_t>(sh_b * 8u);
                }

                const uint32_t (*v_stage)[D] = (KV_MODE == kKvModeK8V8) ? sh.kv2.v[cur] : sh.k4.v;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_chunk4 = dt * 2 + g_hi;
                    const int swz_c    = swz_vblk_u32(t4, d_chunk4) + g_lo;
                    int32_t dv[4] = {0, 0, 0, 0};
                    if constexpr (KV_MODE == kKvModeK8V8) {
                        mma_m16n8k32_u8_s8(dv[0], dv[1], dv[2], dv[3], pa0[0], pa0[1], pa0[2], pa0[3],
                                           v_stage[t4][swz_c], v_stage[4 + t4][swz_c]);
                        mma_m16n8k32_u8_s8(dv[0], dv[1], dv[2], dv[3], pa1[0], pa1[1], pa1[2], pa1[3],
                                           v_stage[8 + t4][swz_c], v_stage[12 + t4][swz_c]);
                        o[dt][0] = fmaf(static_cast<float>(dv[0]), sc_lo, o[dt][0]);
                        o[dt][1] = fmaf(static_cast<float>(dv[1]), sc_lo, o[dt][1]);
                        o[dt][2] = fmaf(static_cast<float>(dv[2]), sc_hi, o[dt][2]);
                        o[dt][3] = fmaf(static_cast<float>(dv[3]), sc_hi, o[dt][3]);
                    } else {
                        mma_m16n8k32_u8_u8(dv[0], dv[1], dv[2], dv[3], pa0[0], pa0[1], pa0[2], pa0[3],
                                           v_stage[t4][swz_c], v_stage[4 + t4][swz_c]);
                        mma_m16n8k32_u8_u8(dv[0], dv[1], dv[2], dv[3], pa1[0], pa1[1], pa1[2], pa1[3],
                                           v_stage[8 + t4][swz_c], v_stage[12 + t4][swz_c]);
                        o[dt][0] = fmaf(static_cast<float>(dv[0] - pb_lo), sc_lo, o[dt][0]);
                        o[dt][1] = fmaf(static_cast<float>(dv[1] - pb_lo), sc_lo, o[dt][1]);
                        o[dt][2] = fmaf(static_cast<float>(dv[2] - pb_hi), sc_hi, o[dt][2]);
                        o[dt][3] = fmaf(static_cast<float>(dv[3] - pb_hi), sc_hi, o[dt][3]);
                    }
                }
            }

            cur ^= 1;
        }

        // 3. Epilogue (either WRITE_PARTIAL Split-KV or direct coalesced BF16 + WHT128 + Gate)
        __syncthreads();
        if (warp_act) {
            const int d0 = lane * 4;
            const float inv_lo_out = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
            const float inv_hi_out = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

            if constexpr (WRITE_PARTIAL) {
                if (t4 == 0) {
                    if (q_idx_lo < pass_q_end) {
                        const int qt = q_idx_lo / gqa;
                        const int hq = hkv * gqa + (q_idx_lo - qt * gqa);
                        const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                        part_m[sp_idx] = m_lo;
                        part_l[sp_idx] = l_lo;
                    }
                    if (q_idx_hi < pass_q_end) {
                        const int qt = q_idx_hi / gqa;
                        const int hq = hkv * gqa + (q_idx_hi - qt * gqa);
                        const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                        part_m[sp_idx] = m_hi;
                        part_l[sp_idx] = l_hi;
                    }
                }
            }

            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float mult = WRITE_PARTIAL ? 1.0f : ((half == 0) ? inv_lo_out : inv_hi_out);
                #pragma unroll 1
                for (int grp = 0; grp < 4; ++grp) {
                    const int r0 = grp * 2;
                    if (g == r0 || g == r0 + 1) {
                        const int slot = g - r0;
                        #pragma unroll
                        for (int dt = 0; dt < 16; ++dt) {
                            sh.ep[wp][slot][dt * 8 + t4 * 2 + 0] = ((half == 0) ? o[dt][0] : o[dt][2]) * mult;
                            sh.ep[wp][slot][dt * 8 + t4 * 2 + 1] = ((half == 0) ? o[dt][1] : o[dt][3]) * mult;
                        }
                    }
                    __syncwarp();
                    #pragma unroll
                    for (int slot = 0; slot < 2; ++slot) {
                        const int q_idx = q_base + wp * 16 + half * 8 + r0 + slot;
                        if (q_idx >= pass_q_end) continue;
                        const int qt = q_idx / gqa;
                        const int hq = hkv * gqa + (q_idx - qt * gqa);
                        float ov[4] = {
                            sh.ep[wp][slot][d0 + 0],
                            sh.ep[wp][slot][d0 + 1],
                            sh.ep[wp][slot][d0 + 2],
                            sh.ep[wp][slot][d0 + 3]
                        };
                        if constexpr (WRITE_PARTIAL) {
                            const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                            *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
                        } else {
                            if constexpr (KV_MODE == kKvModeK4V4) {
                                wht128_warp_4(ov, lane);
                            }
                            if (Gate != nullptr) {
                                const uint2 graw = *reinterpret_cast<const uint2*>(
                                    Gate + static_cast<size_t>(qt) * gate_row_stride + static_cast<size_t>(hq) * D + d0);
                                const auto* gb  = reinterpret_cast<const __nv_bfloat162*>(&graw);
                                const float2 g0 = __bfloat1622float2(gb[0]);
                                const float2 g1 = __bfloat1622float2(gb[1]);
                                ov[0] *= 1.0f / (1.0f + __expf(-g0.x));
                                ov[1] *= 1.0f / (1.0f + __expf(-g0.y));
                                ov[2] *= 1.0f / (1.0f + __expf(-g1.x));
                                ov[3] *= 1.0f / (1.0f + __expf(-g1.y));
                            }
                            uint2 out_raw;
                            auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
                            ob[0] = __floats2bfloat162_rn(ov[0], ov[1]);
                            ob[1] = __floats2bfloat162_rn(ov[2], ov[3]);
                            *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + d0) = out_raw;
                        }
                    }
                    __syncwarp();
                }
            }
        }
        if constexpr (WRITE_PARTIAL) {
            pdl_trigger();
        }
    }
}

template <int NW, bool WRITE_PARTIAL = false>
static __global__ __launch_bounds__(NW * 32, (NW == 8 ? 1 : 2))
void dense_global_prefill_m4_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,            // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ Gate,         // nullable; [T, gate_row_stride]
    const __nv_bfloat16* __restrict__ K_pages_bf16, // [P, Hkv, 512, 128]
    const __nv_bfloat16* __restrict__ V_pages_bf16, // [P, Hkv, 512, 128]
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [T]
    __nv_bfloat16*       __restrict__ Out,          // [T, Hq, 128]
    float*               __restrict__ part_m,       // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,       // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,       // [T, Hq, S_SPLITS, 128]
    int T, int Hq, int Hkv, int S_SPLITS, int min_blks_per_split,
    int gate_row_stride, float scale
) {
    constexpr int D         = kHeadDim;
    constexpr int BKV       = 64;
    constexpr int N_THREADS = NW * 32;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int qb      = static_cast<int>(blockIdx.x);
    const int grid_x  = static_cast<int>(gridDim.x);
    const int sp      = WRITE_PARTIAL ? static_cast<int>(blockIdx.y) : 0;
    const int hkv     = WRITE_PARTIAL ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);
    if (hkv >= Hkv || total_q <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    // Static SMEM: EXACTLY 32,768 B (32.0 KiB!) — Q kept in registers `qa[8][4]`!
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[BKV][D]; // 16,384 B
            alignas(16) __nv_bfloat16 v[BKV][D]; // 16,384 B
        } kv;
        alignas(16) __nv_bfloat16 q_bf16[NW][16][D]; // 16,384 B (NW=4) or 32,768 B (NW=8)
        alignas(16) float         ep[NW][2][D];      //  4,096 B (NW=4) or  8,192 B (NW=8)
    } sh;

    const float scale_log2e = scale * kLog2e;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int rv   = lane & 15;
    constexpr int kPassesBf64 = (BKV * 16) / N_THREADS;

    const int n_qwarps       = (total_q + 15) >> 4;
    const int warps_per_wave = grid_x * NW;
    const int n_passes       = WRITE_PARTIAL ? 1 : ((n_qwarps + warps_per_wave - 1) / warps_per_wave);

    for (int pass = 0; pass < n_passes; ++pass) {
        int w_beg = 0, w_cnt = 0;
        if constexpr (WRITE_PARTIAL) {
            w_beg = qb * NW;
            w_cnt = min(NW, n_qwarps - w_beg);
        } else {
            const int pass_global_beg = pass * warps_per_wave;
            const int pass_total      = min(warps_per_wave, n_qwarps - pass_global_beg);
            const int idx_cta         = ((pass & 1) == 0) ? qb : (grid_x - 1 - qb);
            const int base_w          = pass_total / grid_x;
            const int rem_w           = pass_total - base_w * grid_x;
            w_cnt = base_w + ((idx_cta < rem_w) ? 1 : 0);
            w_beg = pass_global_beg + idx_cta * base_w + min(idx_cta, rem_w);
        }
        if (w_cnt <= 0) continue;

        const int q_base     = w_beg * 16;
        const int pass_q_end = min(total_q, (w_beg + w_cnt) * 16);
        if (q_base >= pass_q_end) continue;

        const int q_last     = pass_q_end - 1;
        const int kv_end_cta = __ldg(pos_ids + (q_last / gqa)) + 1;
        const int cta_blks   = (kv_end_cta + 3) >> 2;
        const bool warp_act  = (wp < w_cnt);

        int blk_beg = 0;
        int blk_end = cta_blks;
        if constexpr (WRITE_PARTIAL) {
            const int max_causal_len = __ldg(pos_ids + T - 1) + 1;
            const int total_blks_all = (max_causal_len + 3) >> 2;
            const int eff_sp = compute_eff_splits(max_causal_len, S_SPLITS, min_blks_per_split);
            if (sp >= eff_sp || cta_blks <= 0) {
                for (int i = tid; i < w_cnt * 16; i += N_THREADS) {
                    const int q_idx = q_base + i;
                    if (q_idx < pass_q_end) {
                        const int qt = q_idx / gqa;
                        const int hq = hkv * gqa + (q_idx - qt * gqa);
                        part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                    }
                }
                pdl_trigger();
                return;
            }
            const int raw_chunk = (total_blks_all + eff_sp - 1) / eff_sp;
            const int b_chunk   = (raw_chunk + 15) & ~15; // 64-token aligned -> single 512-tok page!
            blk_beg = sp * b_chunk;
            blk_end = min(min(blk_beg + b_chunk, total_blks_all), cta_blks);
            if (blk_beg >= blk_end) {
                for (int i = tid; i < w_cnt * 16; i += N_THREADS) {
                    const int q_idx = q_base + i;
                    if (q_idx < pass_q_end) {
                        const int qt = q_idx / gqa;
                        const int hq = hkv * gqa + (q_idx - qt * gqa);
                        part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                    }
                }
                pdl_trigger();
                return;
            }
        }

        const int kv_beg = blk_beg << 2;
        const int kv_end = min(blk_end << 2, kv_end_cta);

        if (pass > 0) {
            __syncthreads();
        }

        // 1. Prologue: stage Q into sh.q_bf16 -> load permanently into register fragments qa[8][4]
        uint32_t qa[8][4];
        if (warp_act) {
            const int c8   = lane & 15;
            const int r_hi = lane >> 4;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int r     = p * 2 + r_hi;
                const int q_idx = q_base + wp * 16 + r;
                uint4 qv = make_uint4(0u, 0u, 0u, 0u);
                if (q_idx < pass_q_end) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    qv = __ldg(reinterpret_cast<const uint4*>(
                        Q + (static_cast<size_t>(qt) * Hq + hq) * D + c8 * 8));
                }
                *reinterpret_cast<uint4*>(&sh.q_bf16[wp][r][swz_bf16_128_chunk(r, c8)]) = qv;
            }
            __syncwarp();
            const int rq   = lane & 15;
            const int cq_h = lane >> 4;
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.q_bf16[wp][rq][swz_bf16_128_chunk(rq, kd * 2 + cq_h)]));
                ldmatrix_x4(qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], aq);
            }
        }
        __syncthreads(); // Free sh.q_bf16 before KV loads!

        const int q_idx_min      = q_base + wp * 16;
        const bool warp_full     = warp_act && (q_idx_min + 15 < pass_q_end);
        const int q_pos_min_warp = warp_full ? __ldg(pos_ids + (q_idx_min / gqa)) : -1;
        const int q_idx_lo       = q_idx_min + g;
        const int q_idx_hi       = q_idx_lo + 8;
        const int q_pos_lo       = (warp_act && q_idx_lo < pass_q_end) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
        const int q_pos_hi       = (warp_act && q_idx_hi < pass_q_end) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;

        float m_lo = -1e30f, l_lo = 0.0f;
        float m_hi = -1e30f, l_hi = 0.0f;
        float o[16][4];
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
        }

        auto issue_bf16_tile = [&](int tile_kv0, bool is_v) {
            const int page_id = __ldg(page_table + (tile_kv0 >> 9));
            const int slot0   = tile_kv0 & 511;
            const size_t base_off = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + slot0) * D;
            const __nv_bfloat16* src_base = (is_v ? V_pages_bf16 : K_pages_bf16) + base_off;
            const bool full_tile = (tile_kv0 + BKV <= kv_end);
            if (full_tile) {
                #pragma unroll
                for (int p = 0; p < kPassesBf64; ++p) {
                    const int idx = p * N_THREADS + tid;
                    const int tk  = idx >> 4;
                    const int c8  = idx & 15;
                    __nv_bfloat16* dst = is_v
                        ? &sh.kv.v[tk][swz_bf16_128_chunk(tk, c8)]
                        : &sh.kv.k[tk][swz_bf16_128_chunk(tk, c8)];
                    cp_async_cg_16_cached(dst, src_base + static_cast<size_t>(tk) * D + c8 * 8);
                }
            } else {
                #pragma unroll 1
                for (int p = 0; p < kPassesBf64; ++p) {
                    const int idx = p * N_THREADS + tid;
                    const int tk  = idx >> 4;
                    const int c8  = idx & 15;
                    __nv_bfloat16* dst = is_v
                        ? &sh.kv.v[tk][swz_bf16_128_chunk(tk, c8)]
                        : &sh.kv.k[tk][swz_bf16_128_chunk(tk, c8)];
                    if (tile_kv0 + tk < kv_end) {
                        cp_async_cg_16_cached(dst, src_base + static_cast<size_t>(tk) * D + c8 * 8);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            cp_async_commit();
        };

        if (kv_beg < kv_end) {
            issue_bf16_tile(kv_beg, false);
            cp_async_wait_all();
            __syncthreads();
        }

        for (int tile_kv0 = kv_beg; tile_kv0 < kv_end; tile_kv0 += BKV) {
            const int tile_n = min(BKV, kv_end - tile_kv0);

            issue_bf16_tile(tile_kv0, true); // Overlap V[cur] with Q@K^T!

            float s0[4][4], s1[4][4];
            float mn_lo = m_lo, mn_hi = m_hi;
            float al_lo = 1.0f, al_hi = 1.0f;
            bool any_lo = false, any_hi = false;

            if (warp_act) {
                float mt_lo = -1e30f, mt_hi = -1e30f;
                const bool all_unmasked = (tile_n == BKV) && warp_full && (tile_kv0 + BKV - 1 <= q_pos_min_warp);

                auto compute_qk_bf16 = [&](float (&s_out)[4][4], int nt_base) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        s_out[m][0] = 0.0f; s_out[m][1] = 0.0f; s_out[m][2] = 0.0f; s_out[m][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int kd = 0; kd < 8; ++kd) {
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            uint32_t b0, b1;
                            const int r_k = (nt_base + m) * 8 + rk;
                            const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                                &sh.kv.k[r_k][swz_bf16_128_chunk(r_k, kd * 2 + ck_h)]));
                            ldmatrix_x2(b0, b1, ak);
                            mma_m16n8k16_bf16(s_out[m][0], s_out[m][1], s_out[m][2], s_out[m][3],
                                              qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], b0, b1);
                        }
                    }
                    if (all_unmasked) {
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            s_out[m][0] *= scale_log2e;
                            s_out[m][1] *= scale_log2e;
                            s_out[m][2] *= scale_log2e;
                            s_out[m][3] *= scale_log2e;
                            mt_lo = fmaxf(mt_lo, fmaxf(s_out[m][0], s_out[m][1]));
                            mt_hi = fmaxf(mt_hi, fmaxf(s_out[m][2], s_out[m][3]));
                        }
                    } else {
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            const int tk0 = (nt_base + m) * 8 + t4 * 2;
                            const int tk1 = tk0 + 1;
                            const int p0  = tile_kv0 + tk0;
                            const int p1  = tile_kv0 + tk1;
                            const bool v0_lo = (tk0 < tile_n) && (p0 <= q_pos_lo);
                            const bool v1_lo = (tk1 < tile_n) && (p1 <= q_pos_lo);
                            const bool v0_hi = (tk0 < tile_n) && (p0 <= q_pos_hi);
                            const bool v1_hi = (tk1 < tile_n) && (p1 <= q_pos_hi);
                            s_out[m][0] = v0_lo ? (s_out[m][0] * scale_log2e) : -1e30f;
                            s_out[m][1] = v1_lo ? (s_out[m][1] * scale_log2e) : -1e30f;
                            s_out[m][2] = v0_hi ? (s_out[m][2] * scale_log2e) : -1e30f;
                            s_out[m][3] = v1_hi ? (s_out[m][3] * scale_log2e) : -1e30f;
                            mt_lo = fmaxf(mt_lo, fmaxf(s_out[m][0], s_out[m][1]));
                            mt_hi = fmaxf(mt_hi, fmaxf(s_out[m][2], s_out[m][3]));
                        }
                    }
                };

                compute_qk_bf16(s0, 0);
                compute_qk_bf16(s1, 4);

                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

                any_lo = (mt_lo > -1e29f);
                any_hi = (mt_hi > -1e29f);
                mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
                mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
                al_lo = any_lo ? ((l_lo > 0.0f) ? ex2_approx_f32(m_lo - mn_lo) : 0.0f) : 1.0f;
                al_hi = any_hi ? ((l_hi > 0.0f) ? ex2_approx_f32(m_hi - mn_hi) : 0.0f) : 1.0f;

                if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                        o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                    }
                }
            }

            cp_async_wait_all();
            __syncthreads();

            const bool has_next = (tile_kv0 + BKV < kv_end);
            if (has_next) {
                issue_bf16_tile(tile_kv0 + BKV, false); // Overlap K[next] with P@V!
            }

            if (warp_act) {
                float ps_lo = 0.0f, ps_hi = 0.0f;
                auto run_pv_bf16_half = [&](const float (&s_in)[4][4], int row_off) {
                    uint32_t pa[2][4];
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int n0 = ks * 2;
                        const int n1 = n0 + 1;
                        const float p00 = (s_in[n0][0] > -1e29f) ? ex2_approx_f32(s_in[n0][0] - mn_lo) : 0.0f;
                        const float p01 = (s_in[n0][1] > -1e29f) ? ex2_approx_f32(s_in[n0][1] - mn_lo) : 0.0f;
                        const float p10 = (s_in[n1][0] > -1e29f) ? ex2_approx_f32(s_in[n1][0] - mn_lo) : 0.0f;
                        const float p11 = (s_in[n1][1] > -1e29f) ? ex2_approx_f32(s_in[n1][1] - mn_lo) : 0.0f;
                        ps_lo += (p00 + p01) + (p10 + p11);
                        const float p02 = (s_in[n0][2] > -1e29f) ? ex2_approx_f32(s_in[n0][2] - mn_hi) : 0.0f;
                        const float p03 = (s_in[n0][3] > -1e29f) ? ex2_approx_f32(s_in[n0][3] - mn_hi) : 0.0f;
                        const float p12 = (s_in[n1][2] > -1e29f) ? ex2_approx_f32(s_in[n1][2] - mn_hi) : 0.0f;
                        const float p13 = (s_in[n1][3] > -1e29f) ? ex2_approx_f32(s_in[n1][3] - mn_hi) : 0.0f;
                        ps_hi += (p02 + p03) + (p12 + p13);
                        pa[ks][0] = pack_f2_bf162_u32(p00, p01);
                        pa[ks][1] = pack_f2_bf162_u32(p02, p03);
                        pa[ks][2] = pack_f2_bf162_u32(p10, p11);
                        pa[ks][3] = pack_f2_bf162_u32(p12, p13);
                    }
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int r_v = row_off + ks * 16 + rv;
                        #pragma unroll
                        for (int dt = 0; dt < 16; ++dt) {
                            uint32_t vb0, vb1;
                            const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                                &sh.kv.v[r_v][swz_bf16_128_chunk(r_v, dt)]));
                            ldmatrix_x2_trans(vb0, vb1, av);
                            mma_m16n8k16_bf16(o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                                              pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
                        }
                    }
                };

                run_pv_bf16_half(s0, 0);
                run_pv_bf16_half(s1, 32);

                ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
                ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
                ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
                ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
                if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
                if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }
            }

            if (has_next) {
                cp_async_wait_all();
                __syncthreads();
            }
        }

        // Epilogue (either WRITE_PARTIAL Split-KV or direct coalesced BF16 + Gate)
        __syncthreads();
        if (warp_act) {
            const int d0 = lane * 4;
            const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
            const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

            if constexpr (WRITE_PARTIAL) {
                if (t4 == 0) {
                    if (q_idx_lo < pass_q_end) {
                        const int qt = q_idx_lo / gqa;
                        const int hq = hkv * gqa + (q_idx_lo - qt * gqa);
                        const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                        part_m[sp_idx] = m_lo;
                        part_l[sp_idx] = l_lo;
                    }
                    if (q_idx_hi < pass_q_end) {
                        const int qt = q_idx_hi / gqa;
                        const int hq = hkv * gqa + (q_idx_hi - qt * gqa);
                        const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                        part_m[sp_idx] = m_hi;
                        part_l[sp_idx] = l_hi;
                    }
                }
            }

            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float mult = WRITE_PARTIAL ? 1.0f : ((half == 0) ? inv_lo : inv_hi);
                #pragma unroll 1
                for (int grp = 0; grp < 4; ++grp) {
                    const int r0 = grp * 2;
                    if (g == r0 || g == r0 + 1) {
                        const int slot = g - r0;
                        #pragma unroll
                        for (int dt = 0; dt < 16; ++dt) {
                            sh.ep[wp][slot][dt * 8 + t4 * 2 + 0] = ((half == 0) ? o[dt][0] : o[dt][2]) * mult;
                            sh.ep[wp][slot][dt * 8 + t4 * 2 + 1] = ((half == 0) ? o[dt][1] : o[dt][3]) * mult;
                        }
                    }
                    __syncwarp();
                    #pragma unroll
                    for (int slot = 0; slot < 2; ++slot) {
                        const int q_idx = q_base + wp * 16 + half * 8 + r0 + slot;
                        if (q_idx >= pass_q_end) continue;
                        const int qt = q_idx / gqa;
                        const int hq = hkv * gqa + (q_idx - qt * gqa);
                        float ov[4] = {
                            sh.ep[wp][slot][d0 + 0],
                            sh.ep[wp][slot][d0 + 1],
                            sh.ep[wp][slot][d0 + 2],
                            sh.ep[wp][slot][d0 + 3]
                        };
                        if constexpr (WRITE_PARTIAL) {
                            const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                            *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
                        } else {
                            if (Gate != nullptr) {
                                const uint2 graw = *reinterpret_cast<const uint2*>(
                                    Gate + static_cast<size_t>(qt) * gate_row_stride + static_cast<size_t>(hq) * D + d0);
                                const auto* gb  = reinterpret_cast<const __nv_bfloat162*>(&graw);
                                const float2 g0 = __bfloat1622float2(gb[0]);
                                const float2 g1 = __bfloat1622float2(gb[1]);
                                ov[0] *= 1.0f / (1.0f + __expf(-g0.x));
                                ov[1] *= 1.0f / (1.0f + __expf(-g0.y));
                                ov[2] *= 1.0f / (1.0f + __expf(-g1.x));
                                ov[3] *= 1.0f / (1.0f + __expf(-g1.y));
                            }
                            uint2 out_raw;
                            auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
                            ob[0] = __floats2bfloat162_rn(ov[0], ov[1]);
                            ob[1] = __floats2bfloat162_rn(ov[2], ov[3]);
                            *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + d0) = out_raw;
                        }
                    }
                    __syncwarp();
                }
            }
        }
        if constexpr (WRITE_PARTIAL) {
            pdl_trigger();
        }
    }
}

// ============================================================================
// KERNEL 5: Deterministic Ascending-Order Split-KV Reduce + Fused Gate + PDL
//   - Two specializations:
//     (a) `dense_global_m3_reduce_gate_fast_kernel`: 4 warps cooperate on 1 `(hq, t)` (for T <= 4, S >= 16)
//     (b) `dense_global_m3_reduce_gate_multi_kernel`: 4 Q-heads/CTA (for T > 4 or small S)
//   - Both read `part_m` in log2 units, use `ex2_approx_f32`, `compute_eff_splits` early stop,
//     optional `wht128_warp_4` (`INVERSE_H128`), and optional `* sigmoid(Gate)`.
// ============================================================================
template <bool INVERSE_H128, bool IS_TREE = false>
static __global__ __launch_bounds__(128, 6)
void dense_global_m3_reduce_gate_fast_kernel(
    const float*         __restrict__ part_m,   // [T, Hq, S_SPLITS] (log2!)
    const float*         __restrict__ part_l,   // [T, Hq, S_SPLITS]
    const float*         __restrict__ part_o,   // [T, Hq, S_SPLITS, 128]
    const int32_t*       __restrict__ pos_ids,  // [T] (or [1] d_anchor_pos when IS_TREE)
    const __nv_bfloat16* __restrict__ Gate,     // nullable; [T, gate_row_stride]
    __nv_bfloat16*       __restrict__ Out,      // [T, Hq, 128]
    int T, int Hq, int S_SPLITS, int min_blks_per_split, int gate_row_stride
) {
    constexpr int D  = kHeadDim;
    constexpr int NW = 4;
    const int hq = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(blockIdx.y);
    if (hq >= Hq || t >= T) return;

    const int wp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d0   = lane * 4;

    __shared__ alignas(16) float sh_m[NW];
    __shared__ alignas(16) float sh_l[NW];
    __shared__ alignas(16) float sh_o[NW][D];

    pdl_wait();

    const int max_causal_len = IS_TREE ? (__ldg(pos_ids) + T) : (__ldg(pos_ids + T - 1) + 1);
    const int eff_sp = compute_eff_splits(max_causal_len, S_SPLITS, min_blks_per_split);

    const size_t base_ml = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS;
    const size_t base_o  = base_ml * D + d0;

    const int chunk = (eff_sp + NW - 1) / NW;
    const int s_beg = wp * chunk;
    const int s_end = min(s_beg + chunk, eff_sp);

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int s = s_beg; s < s_end; ++s) {
        const float ls = part_l[base_ml + s];
        if (ls <= 0.0f) continue;
        const float ms = part_m[base_ml + s];
        const float4 ov = *reinterpret_cast<const float4*>(part_o + base_o + static_cast<size_t>(s) * D);
        const float mn = fmaxf(m_w, ms);
        const float al = (l_w > 0.0f) ? ex2_approx_f32(m_w - mn) : 0.0f;
        const float bt = ex2_approx_f32(ms - mn);
        o_w[0] = fmaf(bt, ov.x, o_w[0] * al);
        o_w[1] = fmaf(bt, ov.y, o_w[1] * al);
        o_w[2] = fmaf(bt, ov.z, o_w[2] * al);
        o_w[3] = fmaf(bt, ov.w, o_w[3] * al);
        l_w = l_w * al + ls * bt;
        m_w = mn;
    }

    if (lane == 0) {
        sh_m[wp] = m_w;
        sh_l[wp] = l_w;
    }
    *reinterpret_cast<float4*>(&sh_o[wp][d0]) = make_float4(o_w[0], o_w[1], o_w[2], o_w[3]);
    __syncthreads();

    if (wp == 0) {
        float m_tot = -1e30f;
        float l_tot = 0.0f;
        float o[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float lw = sh_l[w];
            if (lw <= 0.0f) continue;
            const float mw = sh_m[w];
            const float4 ov = *reinterpret_cast<const float4*>(&sh_o[w][d0]);
            const float mn = fmaxf(m_tot, mw);
            const float al = (l_tot > 0.0f) ? ex2_approx_f32(m_tot - mn) : 0.0f;
            const float bt = ex2_approx_f32(mw - mn);
            o[0] = fmaf(bt, ov.x, o[0] * al);
            o[1] = fmaf(bt, ov.y, o[1] * al);
            o[2] = fmaf(bt, ov.z, o[2] * al);
            o[3] = fmaf(bt, ov.w, o[3] * al);
            l_tot = l_tot * al + lw * bt;
            m_tot = mn;
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= inv_l;

        if constexpr (INVERSE_H128) {
            wht128_warp_4(o, lane);
        }
        if (Gate != nullptr) {
            const uint2 graw = *reinterpret_cast<const uint2*>(
                Gate + static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + d0);
            const auto* gb  = reinterpret_cast<const __nv_bfloat162*>(&graw);
            const float2 g0 = __bfloat1622float2(gb[0]);
            const float2 g1 = __bfloat1622float2(gb[1]);
            o[0] *= 1.0f / (1.0f + __expf(-g0.x));
            o[1] *= 1.0f / (1.0f + __expf(-g0.y));
            o[2] *= 1.0f / (1.0f + __expf(-g1.x));
            o[3] *= 1.0f / (1.0f + __expf(-g1.y));
        }
        uint2 out_raw;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        ob[0] = __floats2bfloat162_rn(o[0], o[1]);
        ob[1] = __floats2bfloat162_rn(o[2], o[3]);
        *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(t) * Hq + hq) * D + d0) = out_raw;
    }
}

template <bool INVERSE_H128, bool IS_TREE = false>
static __global__ __launch_bounds__(128, 6)
void dense_global_m3_reduce_gate_multi_kernel(
    const float*         __restrict__ part_m,   // [T, Hq, S_SPLITS] (log2!)
    const float*         __restrict__ part_l,   // [T, Hq, S_SPLITS]
    const float*         __restrict__ part_o,   // [T, Hq, S_SPLITS, 128]
    const int32_t*       __restrict__ pos_ids,  // [T] (or [1] d_anchor_pos when IS_TREE)
    const __nv_bfloat16* __restrict__ Gate,     // nullable; [T, gate_row_stride]
    __nv_bfloat16*       __restrict__ Out,      // [T, Hq, 128]
    int T, int Hq, int S_SPLITS, int min_blks_per_split, int gate_row_stride
) {
    constexpr int D = kHeadDim;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int hq   = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t    = static_cast<int>(blockIdx.y);
    if (hq >= Hq || t >= T) return;

    pdl_wait();

    const int max_causal_len = IS_TREE ? (__ldg(pos_ids) + T) : (__ldg(pos_ids + T - 1) + 1);
    const int eff_sp = compute_eff_splits(max_causal_len, S_SPLITS, min_blks_per_split);

    const size_t base_ml = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS;
    const size_t base_o  = base_ml * D + lane * 4;

    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float o[4]  = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int s = 0; s < eff_sp; ++s) {
        const float ls = part_l[base_ml + s];
        if (ls <= 0.0f) continue;
        const float ms = part_m[base_ml + s];
        const float4 ov = *reinterpret_cast<const float4*>(part_o + base_o + static_cast<size_t>(s) * D);
        const float mn = fmaxf(m_tot, ms);
        const float al = (l_tot > 0.0f) ? ex2_approx_f32(m_tot - mn) : 0.0f;
        const float bt = ex2_approx_f32(ms - mn);
        o[0] = fmaf(bt, ov.x, o[0] * al);
        o[1] = fmaf(bt, ov.y, o[1] * al);
        o[2] = fmaf(bt, ov.z, o[2] * al);
        o[3] = fmaf(bt, ov.w, o[3] * al);
        l_tot = l_tot * al + ls * bt;
        m_tot = mn;
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o[i] *= inv_l;

    if constexpr (INVERSE_H128) {
        wht128_warp_4(o, lane);
    }
    if (Gate != nullptr) {
        const uint2 graw = *reinterpret_cast<const uint2*>(
            Gate + static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + lane * 4);
        const auto* gb  = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gb[0]);
        const float2 g1 = __bfloat1622float2(gb[1]);
        o[0] *= 1.0f / (1.0f + __expf(-g0.x));
        o[1] *= 1.0f / (1.0f + __expf(-g0.y));
        o[2] *= 1.0f / (1.0f + __expf(-g1.x));
        o[3] *= 1.0f / (1.0f + __expf(-g1.y));
    }
    uint2 out_raw;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob[0] = __floats2bfloat162_rn(o[0], o[1]);
    ob[1] = __floats2bfloat162_rn(o[2], o[3]);
    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(t) * Hq + hq) * D + lane * 4) = out_raw;
}

template <bool INVERSE_H128, bool IS_TREE = false>
inline void launch_reduce_gate(
    const ScratchViews& sv, const int32_t* pos_ids, const __nv_bfloat16* Gate, __nv_bfloat16* Out,
    int T, int Hq, int S_SPLITS, int min_blks_per_split, int gate_row_stride,
    bool use_pdl, cudaStream_t stream, bool use_fast_v2 = false
) noexcept {
    if ((T <= 4 || (use_fast_v2 && T <= 32)) && S_SPLITS >= 16) {
        launch_with_optional_pdl(
            use_pdl, dim3(Hq, T), dim3(128), 0, stream,
            dense_global_m3_reduce_gate_fast_kernel<INVERSE_H128, IS_TREE>,
            sv.part_m, sv.part_l, sv.part_o, pos_ids, Gate, Out,
            T, Hq, S_SPLITS, min_blks_per_split, gate_row_stride);
    } else {
        launch_with_optional_pdl(
            use_pdl, dim3((Hq + 3) / 4, T), dim3(128), 0, stream,
            dense_global_m3_reduce_gate_multi_kernel<INVERSE_H128, IS_TREE>,
            sv.part_m, sv.part_l, sv.part_o, pos_ids, Gate, Out,
            T, Hq, S_SPLITS, min_blks_per_split, gate_row_stride);
    }
}

// ============================================================================
// KERNEL 6 (Wave M5): 1-Launch 13-Layer PDL Ascending Global KV Compaction
//   - grid = (n_global_layers, Hkv), block = (256) (8 warps per (layer, hkv), 136 B SMEM!)
//   - 2-Pass Register-Staged Parallel Compaction:
//       Pass 1: all active warps read `slot(P + win_path[k])` into registers in parallel
//               (skipping `win_path[k] <= k`, hoisted page_table lookup!).
//       `__syncthreads()` — guarantees ALL source slots are read before ANY destination is written.
//       Pass 2: all active warps write `slot(P + k)` in parallel.
//   - 100% race-free in-place across ALL 3 exact 4-tok block layouts (`BF16`, `K8V8`,
//     `K4V4`), even when `src_slot` and `dst_slot` share the same 4-token block or
//     cross a 512-token page boundary, with 64-bit `size_t` addressing up to >= 1M ctx.
// ============================================================================
template <int KV_MODE>
static __global__ __launch_bounds__(256, 2)
void dense_global_compact_tree_all_layers_kernel(
    __nv_bfloat16* const* __restrict__ K_pages_bf16_ptrs, // [n_global_layers] (KV_MODE == 0)
    __nv_bfloat16* const* __restrict__ V_pages_bf16_ptrs, // [n_global_layers] (KV_MODE == 0)
    uint32_t* const*      __restrict__ KV_pages_q_ptrs,   // [n_global_layers] (KV_MODE == 1 or 2)
    float* const*         __restrict__ KV_pages_sc_ptrs,  // [n_global_layers] (KV_MODE == 1 or 2)
    const int32_t*        __restrict__ page_table,        // [max_pages]
    const int32_t*        __restrict__ d_anchor_pos,      // optional [1] pre-commit anchor_pos P
    const int32_t*        __restrict__ d_n_commit,        // optional [1] n_commit in [0..32]
    const int32_t*        __restrict__ d_win_path,        // [n_commit] win_path[k] >= k
    int n_global_layers, int Hkv,
    int host_anchor_pos, int host_n_commit
) {
    constexpr int D = kHeadDim;
    const int layer = static_cast<int>(blockIdx.x);
    const int hkv   = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x); // 0..255
    const int wp    = tid >> 5;                      // 0..7
    const int lane  = tid & 31;                      // 0..31
    if (layer >= n_global_layers || hkv >= Hkv) return;

    pdl_wait();

    int nc = (d_n_commit != nullptr) ? __ldg(d_n_commit) : host_n_commit;
    if (nc > 32) nc = 32;
    const int P = (d_anchor_pos != nullptr) ? __ldg(d_anchor_pos) : host_anchor_pos;
    if (nc <= 0 || P < 0) {
        pdl_trigger();
        return;
    }

    __shared__ alignas(16) int32_t sh_win[32];
    __shared__ int32_t sh_pg[2];
    const int base_pg_idx = P >> 9;

    if (tid < 32) {
        const int32_t w = (tid < nc) ? __ldg(d_win_path + tid) : 0;
        if (tid < nc) sh_win[tid] = w;
        int32_t max_w = w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            max_w = max(max_w, __shfl_xor_sync(0xffffffffu, max_w, off));
        }
        if (tid == 0) {
            const int pg0 = __ldg(page_table + base_pg_idx);
            const int pg1 = (((P & 511) + max_w) >= 512) ? __ldg(page_table + base_pg_idx + 1) : pg0;
            sh_pg[0] = pg0;
            sh_pg[1] = pg1;
        }
    }
    __syncthreads();

    const int pg0 = sh_pg[0];
    const int pg1 = sh_pg[1];
    auto lookup_pg = [&](int pos) -> int {
        const int pi = pos >> 9;
        if (pi == base_pg_idx) return pg0;
        if (pi == base_pg_idx + 1) return pg1;
        return __ldg(page_table + pi);
    };

    const int n_passes = (nc + 7) >> 3; // 1 for nc<=8, 2 for nc<=16, <=4 for nc<=32

    if constexpr (KV_MODE == kKvModeBf16) {
        __nv_bfloat16* K_base = K_pages_bf16_ptrs[layer];
        __nv_bfloat16* V_base = V_pages_bf16_ptrs[layer];
        if (!K_base || !V_base) {
            pdl_trigger();
            return;
        }
        const bool is_v = (lane >= 16);
        const int  c16  = lane & 15; // 16 x uint4 = 256 B = 128 BF16
        __nv_bfloat16* kv_base = is_v ? V_base : K_base;

        uint4 buf[4];
        size_t dst_offs[4];
        bool active[4];

        // Pass 1: parallel read of all winning source slots
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            active[r] = false;
            if (r >= n_passes) continue;
            const int k = wp + r * 8;
            if (k >= nc) continue;
            const int wk = sh_win[k];
            if (wk <= k) continue;
            const int src_pos = P + wk;
            const int dst_pos = P + k;
            const int src_pg  = lookup_pg(src_pos);
            const int dst_pg  = lookup_pg(dst_pos);
            const size_t src_off = (((static_cast<size_t>(src_pg) * static_cast<size_t>(Hkv) + static_cast<size_t>(hkv)) * 512ULL) + static_cast<size_t>(src_pos & 511)) * static_cast<size_t>(D);
            dst_offs[r]          = (((static_cast<size_t>(dst_pg) * static_cast<size_t>(Hkv) + static_cast<size_t>(hkv)) * 512ULL) + static_cast<size_t>(dst_pos & 511)) * static_cast<size_t>(D);
            buf[r] = reinterpret_cast<const uint4*>(kv_base + src_off)[c16];
            active[r] = true;
        }
        __syncthreads();

        // Pass 2: parallel write to compacted destination slots
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (!active[r]) continue;
            reinterpret_cast<uint4*>(kv_base + dst_offs[r])[c16] = buf[r];
        }
    } else if constexpr (KV_MODE == kKvModeK8V8) {
        uint32_t* KV_q  = KV_pages_q_ptrs[layer];
        float*    KV_sc = KV_pages_sc_ptrs[layer];
        if (!KV_q || !KV_sc) {
            pdl_trigger();
            return;
        }

        uint32_t k_buf[4];
        uint32_t v_pack[4];
        float    ksc_buf[4];
        float    vsc_buf[4];
        size_t   dst_blks[4];
        int      dst_lanes[4];
        bool     active[4];

        // Pass 1: parallel read of all winning source slots (K + 4 strided V bytes + scales)
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            active[r] = false;
            if (r >= n_passes) continue;
            const int k = wp + r * 8;
            if (k >= nc) continue;
            const int wk = sh_win[k];
            if (wk <= k) continue;
            const int src_pos  = P + wk;
            const int dst_pos  = P + k;
            const int src_pg   = lookup_pg(src_pos);
            const int dst_pg   = lookup_pg(dst_pos);
            const int src_slot = src_pos & 511;
            const int dst_slot = dst_pos & 511;
            const int src_lane = src_slot & 3;
            const size_t src_blk_idx = (static_cast<size_t>(src_pg) * static_cast<size_t>(Hkv) + static_cast<size_t>(hkv)) * 128ULL + static_cast<size_t>(src_slot >> 2);
            dst_blks[r]  = (static_cast<size_t>(dst_pg) * static_cast<size_t>(Hkv) + static_cast<size_t>(hkv)) * 128ULL + static_cast<size_t>(dst_slot >> 2);
            dst_lanes[r] = dst_slot & 3;

            const uint32_t* src_u32 = KV_q + src_blk_idx * 256ULL;
            k_buf[r] = src_u32[src_lane * 32 + lane];
            const uint8_t* src_v = reinterpret_cast<const uint8_t*>(src_u32 + 128);
            const uint32_t v0 = src_v[(lane +  0) * 4 + src_lane];
            const uint32_t v1 = src_v[(lane + 32) * 4 + src_lane];
            const uint32_t v2 = src_v[(lane + 64) * 4 + src_lane];
            const uint32_t v3 = src_v[(lane + 96) * 4 + src_lane];
            v_pack[r] = v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
            if (lane == 0) {
                ksc_buf[r] = KV_sc[src_blk_idx * 8ULL + src_lane];
                vsc_buf[r] = KV_sc[src_blk_idx * 8ULL + 4ULL + src_lane];
            }
            active[r] = true;
        }
        __syncthreads();

        // Pass 2: parallel write to compacted destination slots (every thread writes distinct byte offsets!)
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (!active[r]) continue;
            const size_t dst_blk_idx = dst_blks[r];
            const int    dst_lane    = dst_lanes[r];
            uint32_t* dst_u32 = KV_q + dst_blk_idx * 256ULL;
            dst_u32[dst_lane * 32 + lane] = k_buf[r];
            uint8_t* dst_v = reinterpret_cast<uint8_t*>(dst_u32 + 128);
            const uint32_t vp = v_pack[r];
            dst_v[(lane +  0) * 4 + dst_lane] = static_cast<uint8_t>(vp & 0xFFu);
            dst_v[(lane + 32) * 4 + dst_lane] = static_cast<uint8_t>((vp >> 8) & 0xFFu);
            dst_v[(lane + 64) * 4 + dst_lane] = static_cast<uint8_t>((vp >> 16) & 0xFFu);
            dst_v[(lane + 96) * 4 + dst_lane] = static_cast<uint8_t>((vp >> 24) & 0xFFu);
            if (lane == 0) {
                KV_sc[dst_blk_idx * 8ULL + dst_lane]        = ksc_buf[r];
                KV_sc[dst_blk_idx * 8ULL + 4ULL + dst_lane] = vsc_buf[r];
            }
        }
    } else if constexpr (KV_MODE == kKvModeK4V4) {
        // KV_MODE == kKvModeK4V4 (64B K = 4 x uint4, 64B V = 4 x uint4, 2 x FP32 scales — all 10 lanes parallel!)
        uint32_t* KV_q  = KV_pages_q_ptrs[layer];
        float*    KV_sc = KV_pages_sc_ptrs[layer];
        if (!KV_q || !KV_sc) {
            pdl_trigger();
            return;
        }

        uint4  kv_u4[4];
        float  sc_val[4];
        size_t dst_blks[4];
        int    dst_lanes[4];
        bool   active[4];

        // Pass 1: lanes 0..3 read K (uint4), lanes 4..7 read V (uint4), lane 8 reads K_sc, lane 9 reads V_sc!
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            active[r] = false;
            if (r >= n_passes) continue;
            const int k = wp + r * 8;
            if (k >= nc) continue;
            const int wk = sh_win[k];
            if (wk <= k) continue;
            const int src_pos  = P + wk;
            const int dst_pos  = P + k;
            const int src_pg   = lookup_pg(src_pos);
            const int dst_pg   = lookup_pg(dst_pos);
            const int src_slot = src_pos & 511;
            const int dst_slot = dst_pos & 511;
            const int src_lane = src_slot & 3;
            const size_t src_blk_idx = (static_cast<size_t>(src_pg) * static_cast<size_t>(Hkv) + static_cast<size_t>(hkv)) * 128ULL + static_cast<size_t>(src_slot >> 2);
            dst_blks[r]  = (static_cast<size_t>(dst_pg) * static_cast<size_t>(Hkv) + static_cast<size_t>(hkv)) * 128ULL + static_cast<size_t>(dst_slot >> 2);
            dst_lanes[r] = dst_slot & 3;

            const uint4* src_u4 = reinterpret_cast<const uint4*>(KV_q + src_blk_idx * 128ULL);
            if (lane < 4) {
                kv_u4[r] = src_u4[src_lane * 4 + lane];
            } else if (lane < 8) {
                kv_u4[r] = src_u4[16 + src_lane * 4 + (lane - 4)];
            } else if (lane == 8) {
                sc_val[r] = KV_sc[src_blk_idx * 8ULL + src_lane];
            } else if (lane == 9) {
                sc_val[r] = KV_sc[src_blk_idx * 8ULL + 4ULL + src_lane];
            }
            active[r] = true;
        }
        __syncthreads();

        // Pass 2: parallel write of K, V, K_sc, V_sc!
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (!active[r]) continue;
            const size_t dst_blk_idx = dst_blks[r];
            const int    dst_lane    = dst_lanes[r];
            uint4* dst_u4 = reinterpret_cast<uint4*>(KV_q + dst_blk_idx * 128ULL);
            if (lane < 4) {
                dst_u4[dst_lane * 4 + lane] = kv_u4[r];
            } else if (lane < 8) {
                dst_u4[16 + dst_lane * 4 + (lane - 4)] = kv_u4[r];
            } else if (lane == 8) {
                KV_sc[dst_blk_idx * 8ULL + dst_lane] = sc_val[r];
            } else if (lane == 9) {
                KV_sc[dst_blk_idx * 8ULL + 4ULL + dst_lane] = sc_val[r];
            }
        }
    } else if constexpr (KV_MODE == kKvModeNvfp4) {
        // KV_MODE == kKvModeNvfp4 (64B K = 4 x uint4, 64B V = 4 x uint4, 8B K_sc = uint2, 8B V_sc = uint2)
        uint32_t* KV_q  = KV_pages_q_ptrs[layer];
        float*    KV_sc = KV_pages_sc_ptrs[layer];
        if (!KV_q || !KV_sc) {
            pdl_trigger();
            return;
        }

        uint4  kv_u4[4];
        uint2  sc_u2[4];
        size_t dst_blks[4];
        int    dst_lanes[4];
        bool   active[4];

        // Pass 1: lanes 0..3 read K (uint4), lanes 4..7 read V (uint4), lane 8 reads K_sc (uint2), lane 9 reads V_sc (uint2)!
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            active[r] = false;
            if (r >= n_passes) continue;
            const int k = wp + r * 8;
            if (k >= nc) continue;
            const int wk = sh_win[k];
            if (wk <= k) continue;
            const int src_pos  = P + wk;
            const int dst_pos  = P + k;
            const int src_pg   = lookup_pg(src_pos);
            const int dst_pg   = lookup_pg(dst_pos);
            const int src_slot = src_pos & 511;
            const int dst_slot = dst_pos & 511;
            const int src_lane = src_slot & 3;
            const size_t src_blk_idx = (static_cast<size_t>(src_pg) * static_cast<size_t>(Hkv) + static_cast<size_t>(hkv)) * 128ULL + static_cast<size_t>(src_slot >> 2);
            dst_blks[r]  = (static_cast<size_t>(dst_pg) * static_cast<size_t>(Hkv) + static_cast<size_t>(hkv)) * 128ULL + static_cast<size_t>(dst_slot >> 2);
            dst_lanes[r] = dst_slot & 3;

            const uint4* src_u4 = reinterpret_cast<const uint4*>(KV_q + src_blk_idx * 128ULL);
            const uint2* src_sc = reinterpret_cast<const uint2*>(KV_sc + src_blk_idx * 16ULL);
            if (lane < 4) {
                kv_u4[r] = src_u4[src_lane * 4 + lane];
            } else if (lane < 8) {
                kv_u4[r] = src_u4[16 + src_lane * 4 + (lane - 4)];
            } else if (lane == 8) {
                sc_u2[r] = src_sc[src_lane];
            } else if (lane == 9) {
                sc_u2[r] = src_sc[4 + src_lane];
            }
            active[r] = true;
        }
        __syncthreads();

        // Pass 2: parallel write of K, V, K_sc, V_sc!
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (!active[r]) continue;
            const size_t dst_blk_idx = dst_blks[r];
            const int    dst_lane    = dst_lanes[r];
            uint4* dst_u4 = reinterpret_cast<uint4*>(KV_q + dst_blk_idx * 128ULL);
            uint2* dst_sc = reinterpret_cast<uint2*>(KV_sc + dst_blk_idx * 16ULL);
            if (lane < 4) {
                dst_u4[dst_lane * 4 + lane] = kv_u4[r];
            } else if (lane < 8) {
                dst_u4[16 + dst_lane * 4 + (lane - 4)] = kv_u4[r];
            } else if (lane == 8) {
                dst_sc[dst_lane] = sc_u2[r];
            } else if (lane == 9) {
                dst_sc[4 + dst_lane] = sc_u2[r];
            }
        }
    }

    pdl_trigger();
}

// ============================================================================
// KERNEL 7 (Wave M6 Lever #2): QAT-Exact Unit-Scale Block-16 NVFP4 Blackwell
//          FP16-TC Attention Kernels (`T == 1`, `M3 BKV=32 / IS_TREE`, `M4 BKV=64`)
//   - Native `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` + `HMUL2` (0 ULP exact!)
//     feeding `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
//   - Unit `global_scale = 1.0`, ZERO WHT128, 72 B/head (64B E2M1 + 8B E4M3FN).
//   - 0 B spills/stack/lmem, <= 41 KiB static SMEM, 0 `[R+UR]` SASS!
// ============================================================================
template <int NW = 4>
static __global__ __launch_bounds__(NW * 32, 2)
void dense_global_m3_t1_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q,            // [1, Hq, 128]
    const uint32_t*      __restrict__ KV_pages_q,   // [P, Hkv, 128, 128] u32 (512 B/4-tok blk)
    const float*         __restrict__ KV_pages_sc,  // [P, Hkv, 128, 16] u32/f32 (64 B/4-tok blk E4M3FN)
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [1]
    float*               __restrict__ part_m,       // [1, Hq, S_SPLITS] (log2 scale!)
    float*               __restrict__ part_l,       // [1, Hq, S_SPLITS]
    float*               __restrict__ part_o,       // [1, Hq, S_SPLITS, 128]
    int Hq, int Hkv, int S_SPLITS, int min_blks_per_split, float scale
) {
    constexpr int D = kHeadDim;
    const int sp     = static_cast<int>(blockIdx.x);
    const int gqa    = Hq / Hkv;
    const int q_grps = (gqa + 15) >> 4;
    const int hkv    = static_cast<int>(blockIdx.y) / q_grps;
    const int q_grp  = static_cast<int>(blockIdx.y) - hkv * q_grps;
    if (hkv >= Hkv || sp >= S_SPLITS) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int q_row_base = q_grp * 16;
    const int q_rows_cnt = min(16, gqa - q_row_base);

    const int causal_len = __ldg(pos_ids) + 1;
    const int total_blks = (causal_len + 3) >> 2;
    const int eff_sp     = compute_eff_splits(causal_len, S_SPLITS, min_blks_per_split);

    if (sp >= eff_sp || total_blks <= 0) {
        if (tid < q_rows_cnt) {
            const int hq = hkv * gqa + q_row_base + tid;
            part_l[static_cast<size_t>(hq) * S_SPLITS + sp] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    const int b_chunk = (total_blks + eff_sp - 1) / eff_sp;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);
    const int kv_beg  = blk_beg << 2;
    const int kv_end  = min(blk_end << 2, causal_len);
    if (kv_beg >= kv_end) {
        if (tid < q_rows_cnt) {
            const int hq = hkv * gqa + q_row_base + tid;
            part_l[static_cast<size_t>(hq) * S_SPLITS + sp] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // Total static SMEM: 41,984 B (41.0 KiB -> 2 CTAs/SM on RTX 5090!)
    __shared__ alignas(16) __half sh_q[16][D]; // 4,096 B
    __shared__ union {
        struct {
            alignas(16) __half k[NW][16][D];   // 16,384 B
            alignas(16) __half v[NW][16][D];   // 16,384 B
        } kv;
        alignas(16) float ep_o[NW][16][D];     // 32,768 B
    } sh;
    __shared__ alignas(16) uint32_t sh_raw[NW][256]; // 4,096 B (1 KiB/warp = 4 blks E2M1)
    __shared__ alignas(16) uint32_t sh_sc[NW][32];   //   512 B (128 B/warp = 4 blks E4M3FN)
    __shared__ alignas(16) float sh_ep_m[NW][16];
    __shared__ alignas(16) float sh_ep_l[NW][16];

    // 1. Cooperative Q load BF16 -> satfinite FP16 into XOR-swizzled sh_q[16][128]
    {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = wp * 4 + p * 2 + r_hi;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (r < q_rows_cnt) {
                const int hq = hkv * gqa + q_row_base + r;
                const uint4 qbf = __ldg(reinterpret_cast<const uint4*>(Q + static_cast<size_t>(hq) * D + c8 * 8));
                qv = bf16x8_to_f16x8_satf_u4(qbf);
            }
            *reinterpret_cast<uint4*>(&sh_q[r][swz_bf16_128_chunk(r, c8)]) = qv;
        }
    }
    __syncthreads();

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const float scale_log2e = scale * kLog2e;
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int rq   = lane & 15;
    const int cq_h = lane >> 4;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int rv   = lane & 15;
    const int ld_c8 = lane & 15;
    const int ld_r  = lane >> 4; // 0..1

    const uint32_t* KV_sc_u32 = reinterpret_cast<const uint32_t*>(KV_pages_sc);
    const int n_blks_sp  = blk_end - blk_beg;
    const int n_chunks32 = (n_blks_sp + 7) >> 3;
    const bool seq_short = (n_chunks32 <= 4);

    auto issue_nvfp4_16 = [&](int chunk_blk0, bool is_v) {
        const size_t q_off  = is_v ? 64ULL : 0ULL;
        const size_t sc_off = is_v ? 8ULL  : 0ULL;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 32 + lane; // 0..63
            const int b   = idx >> 4;      // 0..3
            const int u4i = idx & 15;      // 0..15
            const int bi  = chunk_blk0 + b;
            uint32_t* dst = &sh_raw[wp][idx * 4];
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;
                const uint32_t* src = KV_pages_q + blk_idx * 128ULL + q_off + u4i * 4;
                cp_async_cg_16_stream(dst, src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int b   = lane >> 1; // 0..3
            const int sub = lane & 1;  // 0..1
            const int bi  = chunk_blk0 + b;
            uint32_t* dst = &sh_sc[wp][lane * 4];
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;
                const uint32_t* src = KV_sc_u32 + blk_idx * 16ULL + sc_off + sub * 4;
                cp_async_cg_16_stream(dst, src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    auto unpack_nvfp4_16 = [&](__half (&dst_mat)[16][D], int valid_n) {
        const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(sh_sc[wp]);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int tk = p * 2 + ld_r;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tk < valid_n) {
                const uint32_t w4  = sh_raw[wp][tk * 16 + ld_c8];
                const uint8_t sc_b = sc_bytes[tk * 8 + (ld_c8 >> 1)];
                val = nvfp4_u32_to_f16x8_scaled(w4, e4m3fn_byte_to_h2_splat(sc_b));
            }
            *reinterpret_cast<uint4*>(&dst_mat[tk][swz_bf16_128_chunk(tk, ld_c8)]) = val;
        }
        __syncwarp();
    };

    const int ci_start = seq_short ? (wp == 0 ? 0 : n_chunks32) : wp;
    const int ci_step  = seq_short ? 1 : NW;

    for (int ci = ci_start; ci < n_chunks32; ci += ci_step) {
        const int chunk_blk0 = blk_beg + ci * 8;
        const int chunk_kv0  = chunk_blk0 << 2;
        const int tile_n     = min(32, kv_end - chunk_kv0);
        const int n0_valid   = min(16, tile_n);

        // Load + unpack K[0..15]
        float s[4][4] = {};
        issue_nvfp4_16(chunk_blk0, false);
        cp_async_wait_all();
        __syncwarp();
        unpack_nvfp4_16(sh.kv.k[wp], n0_valid);

        // Overlap V[0..15] raw cp.async with Q @ K[0..15]^T!
        issue_nvfp4_16(chunk_blk0, true);
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[rq][swz_bf16_128_chunk(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(a0, a1, a2, a3, aq);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[wp][r_k][swz_bf16_128_chunk(r_k, kd * 2 + ck_h)]));
                ldmatrix_x2(b0, b1, ak);
                mma_m16n8k16_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        cp_async_wait_all();
        __syncwarp();
        unpack_nvfp4_16(sh.kv.v[wp], n0_valid);

        if (tile_n > 16) {
            const int n1_valid = tile_n - 16;
            issue_nvfp4_16(chunk_blk0 + 4, false);
            cp_async_wait_all();
            __syncwarp();
            unpack_nvfp4_16(sh.kv.k[wp], n1_valid);

            // Overlap V[16..31] raw cp.async with Q @ K[16..31]^T + Softmax + P[0..15] @ V[0..15]!
            issue_nvfp4_16(chunk_blk0 + 4, true);
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                uint32_t a0, a1, a2, a3;
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh_q[rq][swz_bf16_128_chunk(rq, kd * 2 + cq_h)]));
                ldmatrix_x4(a0, a1, a2, a3, aq);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t b0, b1;
                    const int r_k = nt * 8 + rk;
                    const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.kv.k[wp][r_k][swz_bf16_128_chunk(r_k, kd * 2 + ck_h)]));
                    ldmatrix_x2(b0, b1, ak);
                    mma_m16n8k16_f16(s[2 + nt][0], s[2 + nt][1], s[2 + nt][2], s[2 + nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        // Exact 32-token online softmax
        float mt_lo = -1e30f, mt_hi = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tk0 = nt * 8 + t4 * 2;
            const int tk1 = tk0 + 1;
            const bool v0 = (tk0 < tile_n);
            const bool v1 = (tk1 < tile_n);
            s[nt][0] = v0 ? (s[nt][0] * scale_log2e) : -1e30f;
            s[nt][1] = v1 ? (s[nt][1] * scale_log2e) : -1e30f;
            s[nt][2] = v0 ? (s[nt][2] * scale_log2e) : -1e30f;
            s[nt][3] = v1 ? (s[nt][3] * scale_log2e) : -1e30f;
            mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
            mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const bool any_lo = (mt_lo > -1e29f);
        const bool any_hi = (mt_hi > -1e29f);
        const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
        const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
        const float al_lo = any_lo ? ((l_lo > 0.0f) ? ex2_approx_f32(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi = any_hi ? ((l_hi > 0.0f) ? ex2_approx_f32(m_hi - mn_hi) : 0.0f) : 1.0f;

        if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                o[dt][2] *= al_hi; o[dt][3] *= al_hi;
            }
        }

        float ps_lo = 0.0f, ps_hi = 0.0f;
        uint32_t pa[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int n0 = ks * 2;
            const int n1 = n0 + 1;
            const float p00 = (s[n0][0] > -1e29f) ? ex2_approx_f32(s[n0][0] - mn_lo) : 0.0f;
            const float p01 = (s[n0][1] > -1e29f) ? ex2_approx_f32(s[n0][1] - mn_lo) : 0.0f;
            const float p10 = (s[n1][0] > -1e29f) ? ex2_approx_f32(s[n1][0] - mn_lo) : 0.0f;
            const float p11 = (s[n1][1] > -1e29f) ? ex2_approx_f32(s[n1][1] - mn_lo) : 0.0f;
            ps_lo += (p00 + p01) + (p10 + p11);
            const float p02 = (s[n0][2] > -1e29f) ? ex2_approx_f32(s[n0][2] - mn_hi) : 0.0f;
            const float p03 = (s[n0][3] > -1e29f) ? ex2_approx_f32(s[n0][3] - mn_hi) : 0.0f;
            const float p12 = (s[n1][2] > -1e29f) ? ex2_approx_f32(s[n1][2] - mn_hi) : 0.0f;
            const float p13 = (s[n1][3] > -1e29f) ? ex2_approx_f32(s[n1][3] - mn_hi) : 0.0f;
            ps_hi += (p02 + p03) + (p12 + p13);
            pa[ks][0] = pack_f2_f162_u32(p00, p01);
            pa[ks][1] = pack_f2_f162_u32(p02, p03);
            pa[ks][2] = pack_f2_f162_u32(p10, p11);
            pa[ks][3] = pack_f2_f162_u32(p12, p13);
        }
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
        if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

        // P[0..15] @ V[0..15] (already unpacked in sh.kv.v[wp]!)
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t vb0, vb1;
            const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.v[wp][rv][swz_bf16_128_chunk(rv, dt)]));
            ldmatrix_x2_trans(vb0, vb1, av);
            mma_m16n8k16_f16(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa[0][0], pa[0][1], pa[0][2], pa[0][3], vb0, vb1);
        }
        if (tile_n > 16) {
            cp_async_wait_all();
            __syncwarp();
            unpack_nvfp4_16(sh.kv.k[wp], tile_n - 16);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[wp][rv][swz_bf16_128_chunk(rv, dt)]));
                ldmatrix_x2_trans(vb0, vb1, av);
                mma_m16n8k16_f16(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa[1][0], pa[1][1], pa[1][2], pa[1][3], vb0, vb1);
            }
        }
        __syncwarp();
    }

    // Epilogue: deterministic ascending merge across NW warps
    __syncthreads();
    if (t4 == 0) {
        sh_ep_m[wp][g]     = m_lo;
        sh_ep_l[wp][g]     = l_lo;
        sh_ep_m[wp][g + 8] = m_hi;
        sh_ep_l[wp][g + 8] = l_hi;
    }
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        sh.ep_o[wp][g][dt * 8 + t4 * 2 + 0]     = o[dt][0];
        sh.ep_o[wp][g][dt * 8 + t4 * 2 + 1]     = o[dt][1];
        sh.ep_o[wp][g + 8][dt * 8 + t4 * 2 + 0] = o[dt][2];
        sh.ep_o[wp][g + 8][dt * 8 + t4 * 2 + 1] = o[dt][3];
    }
    __syncthreads();

    const int d0 = lane * 4;
    for (int r = wp; r < q_rows_cnt; r += NW) {
        float mt = -1e30f;
        float lt = 0.0f;
        float ot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float lw = sh_ep_l[w][r];
            if (lw <= 0.0f) continue;
            const float mw = sh_ep_m[w][r];
            const float4 ov = *reinterpret_cast<const float4*>(&sh.ep_o[w][r][d0]);
            const float mn = fmaxf(mt, mw);
            const float al = (lt > 0.0f) ? ex2_approx_f32(mt - mn) : 0.0f;
            const float bt = ex2_approx_f32(mw - mn);
            ot[0] = fmaf(bt, ov.x, ot[0] * al);
            ot[1] = fmaf(bt, ov.y, ot[1] * al);
            ot[2] = fmaf(bt, ov.z, ot[2] * al);
            ot[3] = fmaf(bt, ov.w, ot[3] * al);
            lt = lt * al + lw * bt;
            mt = mn;
        }
        const int hq = hkv * gqa + q_row_base + r;
        const size_t sp_idx = static_cast<size_t>(hq) * S_SPLITS + sp;
        if (lane == 0) {
            part_m[sp_idx] = mt;
            part_l[sp_idx] = lt;
        }
        *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(ot[0], ot[1], ot[2], ot[3]);
    }
    pdl_trigger();
}

// Shared-KV `BKV = 32` K/V-Overlapped NVFP4 FP16-TC Kernel (Split-KV `T=2..256`, `IS_TREE`, Direct Fallback)
template <int NW, bool WRITE_PARTIAL, bool IS_TREE = false>
static __global__ __launch_bounds__(NW * 32, 2)
void dense_global_m3_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q,            // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ Gate,         // nullable; [T, gate_row_stride]
    const uint32_t*      __restrict__ KV_pages_q,   // [P, Hkv, 128, 128] u32
    const float*         __restrict__ KV_pages_sc,  // [P, Hkv, 128, 16] E4M3FN
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [T] (used when !IS_TREE)
    __nv_bfloat16*       __restrict__ Out,          // [T, Hq, 128]
    float*               __restrict__ part_m,       // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,       // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,       // [T, Hq, S_SPLITS, 128]
    int T, int Hq, int Hkv, int S_SPLITS, int min_blks_per_split,
    int gate_row_stride, float scale,
    const int32_t*       __restrict__ d_anchor_pos = nullptr,    // [1] when IS_TREE
    const uint32_t*      __restrict__ d_ancestor_mask = nullptr  // [T] when IS_TREE
) {
    constexpr int D   = kHeadDim;
    constexpr int BQ  = NW * 16;
    constexpr int BKV = 32;
    constexpr int N_THREADS = NW * 32;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int qb      = static_cast<int>(blockIdx.x);
    const int sp      = WRITE_PARTIAL ? static_cast<int>(blockIdx.y) : 0;
    const int hkv     = WRITE_PARTIAL ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);
    const int q_base  = qb * BQ;
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int anchor_pos = IS_TREE ? __ldg(d_anchor_pos) : 0;
    const int q_last     = min(total_q - 1, q_base + BQ - 1);
    const int t_last     = q_last / gqa;
    const int kv_end_cta = IS_TREE ? (anchor_pos + T) : (__ldg(pos_ids + t_last) + 1);
    const int cta_blks   = (kv_end_cta + 3) >> 2;

    int blk_beg = 0;
    int blk_end = cta_blks;

    if constexpr (WRITE_PARTIAL) {
        const int max_causal_len = IS_TREE ? (anchor_pos + T) : (__ldg(pos_ids + T - 1) + 1);
        const int total_blks_all = (max_causal_len + 3) >> 2;
        const int eff_sp = compute_eff_splits(max_causal_len, S_SPLITS, min_blks_per_split);
        if (sp >= eff_sp || cta_blks <= 0) {
            for (int i = tid; i < BQ; i += N_THREADS) {
                const int q_idx = q_base + i;
                if (q_idx < total_q) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                }
            }
            pdl_trigger();
            return;
        }
        const int b_chunk = (total_blks_all + eff_sp - 1) / eff_sp;
        blk_beg = sp * b_chunk;
        blk_end = min(min(blk_beg + b_chunk, total_blks_all), cta_blks);
        if (blk_beg >= blk_end) {
            for (int i = tid; i < BQ; i += N_THREADS) {
                const int q_idx = q_base + i;
                if (q_idx < total_q) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                }
            }
            pdl_trigger();
            return;
        }
    }

    const int kv_end = min(blk_end << 2, kv_end_cta);

    // Total static SMEM for NW=4: 2 KiB + 256 B + 16 KiB + 16 KiB = 35,072 B (34.25 KiB -> 2 CTAs/SM!)
    // Place sh_raw & sh_sc at offset 0 so LDGSTS uses pure [R+imm] (0 [R+UR] SASS on sm_120a!).
    __shared__ struct {
        alignas(16) uint32_t raw[512]; // 2,048 B (8 blks x 256 B E2M1)
        alignas(16) uint32_t sc[64];   //   256 B (8 blks x 32 B E4M3FN)
    } sh_nv;
    __shared__ alignas(16) __half sh_q[NW][16][D];
    __shared__ union {
        struct {
            alignas(16) __half k[BKV][D]; // 8,192 B
            alignas(16) __half v[BKV][D]; // 8,192 B
        } kv;
        alignas(16) float ep[NW][8][D];   // 16,384 B
    } sh;

    // 1. Stage Q[NW][16][128] BF16 -> satfinite FP16 into XOR-swizzled SMEM
    {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r     = p * 2 + r_hi;
            const int q_idx = q_base + wp * 16 + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q_idx < total_q) {
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                const uint4 qbf = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + c8 * 8));
                qv = bf16x8_to_f16x8_satf_u4(qbf);
            }
            *reinterpret_cast<uint4*>(&sh_q[wp][r][swz_bf16_128_chunk(r, c8)]) = qv;
        }
        __syncwarp();
    }

    const int q_idx_min = q_base + wp * 16;
    const int q_pos_min_warp = (!IS_TREE && q_idx_min < total_q) ? __ldg(pos_ids + (q_idx_min / gqa)) : -1;
    const int q_idx_lo = q_idx_min + g;
    const int q_idx_hi = q_idx_lo + 8;
    const int q_pos_lo = (!IS_TREE && q_idx_lo < total_q) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi = (!IS_TREE && q_idx_hi < total_q) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;
    const uint32_t q_anc_lo = (IS_TREE && q_idx_lo < total_q) ? __ldg(d_ancestor_mask + (q_idx_lo / gqa)) : 0u;
    const uint32_t q_anc_hi = (IS_TREE && q_idx_hi < total_q) ? __ldg(d_ancestor_mask + (q_idx_hi / gqa)) : 0u;

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const uint64_t l2_pol   = optc_l2_evict_first_policy();
    const float scale_log2e = scale * kLog2e;
    const int rq   = lane & 15;
    const int cq_h = lane >> 4;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int rv   = lane & 15;
    const uint32_t* KV_sc_u32 = reinterpret_cast<const uint32_t*>(KV_pages_sc);
    constexpr int kPassesRaw  = 128 / N_THREADS; // 1 for NW=4
    constexpr int kPassesUnp  = (BKV * 16) / N_THREADS; // 4 for NW=4

    // Pre-materialize per-thread SMEM byte addresses through an identity warp shuffle (0.1 ns once before loop)
    // so sm_120a ptxas CANNOT decompose saddr into [R+UR] on LDGSTS!
    uint32_t saddr_raw_0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_nv.raw[tid * 4]));
    uint32_t saddr_sc_0  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_nv.sc[(tid & 15) * 4]));
    saddr_raw_0 = __shfl_sync(0xffffffffu, saddr_raw_0, lane);
    saddr_sc_0  = __shfl_sync(0xffffffffu, saddr_sc_0,  lane);

    auto cp_async_saddr_stream = [&](uint32_t saddr, const void* gmem_src) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                     :: "r"(saddr), "l"(gmem_src), "l"(l2_pol) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                     :: "r"(saddr), "l"(gmem_src) : "memory");
#else
        (void)saddr; (void)gmem_src;
#endif
    };

    auto issue_nvfp4_tile = [&](int tile_blk0, bool is_v) {
        const size_t q_off  = is_v ? 64ULL : 0ULL;
        const size_t sc_off = is_v ? 8ULL  : 0ULL;
        #pragma unroll
        for (int p = 0; p < kPassesRaw; ++p) {
            const int idx = p * N_THREADS + tid; // 0..127
            const int b   = idx >> 4;            // 0..7
            const int u4i = idx & 15;            // 0..15
            const int bi  = tile_blk0 + b;
            uint32_t* dst = &sh_nv.raw[idx * 4];
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;
                const uint32_t* gsrc = KV_pages_q + blk_idx * 128ULL + q_off + u4i * 4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const uint32_t sa = (p == 0) ? saddr_raw_0 : (saddr_raw_0 + static_cast<uint32_t>(p * N_THREADS * 16));
                cp_async_saddr_stream(sa, gsrc);
#else
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(gsrc);
#endif
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16) {
            const int b   = tid >> 1; // 0..7
            const int sub = tid & 1;  // 0..1
            const int bi  = tile_blk0 + b;
            uint32_t* dst = &sh_nv.sc[tid * 4];
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;
                const uint32_t* gsrc = KV_sc_u32 + blk_idx * 16ULL + sc_off + sub * 4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                cp_async_saddr_stream(saddr_sc_0, gsrc);
#else
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(gsrc);
#endif
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    auto unpack_nvfp4_tile = [&](__half (&dst_mat)[BKV][D], int tile_n) {
        const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(sh_nv.sc);
        #pragma unroll
        for (int p = 0; p < kPassesUnp; ++p) {
            const int idx = p * N_THREADS + tid; // 0..511
            const int tk  = idx >> 4;            // 0..31
            const int c8  = idx & 15;            // 0..15
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tile_n) {
                const uint32_t w4  = sh_nv.raw[tk * 16 + c8];
                const uint8_t sc_b = sc_bytes[tk * 8 + (c8 >> 1)];
                val = nvfp4_u32_to_f16x8_scaled(w4, e4m3fn_byte_to_h2_splat(sc_b));
            }
            *reinterpret_cast<uint4*>(&dst_mat[tk][swz_bf16_128_chunk(tk, c8)]) = val;
        }
    };

    if (blk_beg < blk_end) {
        issue_nvfp4_tile(blk_beg, false);
        cp_async_wait_all();
        __syncthreads();
        unpack_nvfp4_tile(sh.kv.k, min(BKV, kv_end - (blk_beg << 2)));
        __syncthreads();
    }

    for (int tile_blk0 = blk_beg; tile_blk0 < blk_end; tile_blk0 += 8) {
        const int tile_kv0 = tile_blk0 << 2;
        const int tile_n   = min(BKV, kv_end - tile_kv0);

        issue_nvfp4_tile(tile_blk0, true); // Overlap V[cur] raw cp.async with Q@K^T!

        float s[4][4] = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[wp][rq][swz_bf16_128_chunk(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(a0, a1, a2, a3, aq);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[r_k][swz_bf16_128_chunk(r_k, kd * 2 + ck_h)]));
                ldmatrix_x2(b0, b1, ak);
                mma_m16n8k16_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        float mt_lo = -1e30f, mt_hi = -1e30f;
        const bool all_unmasked = IS_TREE
            ? ((tile_n == BKV) && (tile_kv0 + BKV - 1 < anchor_pos))
            : ((tile_n == BKV) && (tile_kv0 + BKV - 1 <= q_pos_min_warp));
        if (all_unmasked) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] *= scale_log2e;
                s[nt][1] *= scale_log2e;
                s[nt][2] *= scale_log2e;
                s[nt][3] *= scale_log2e;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tk0 = nt * 8 + t4 * 2;
                const int tk1 = tk0 + 1;
                const int p0  = tile_kv0 + tk0;
                const int p1  = tile_kv0 + tk1;
                bool v0_lo, v1_lo, v0_hi, v1_hi;
                if constexpr (IS_TREE) {
                    const bool in0   = (tk0 < tile_n);
                    const bool in1   = (tk1 < tile_n);
                    const bool hist0 = (p0 < anchor_pos);
                    const bool hist1 = (p1 < anchor_pos);
                    const uint32_t j0 = static_cast<uint32_t>(p0 - anchor_pos);
                    const uint32_t j1 = static_cast<uint32_t>(p1 - anchor_pos);
                    const uint32_t bit0 = (in0 && !hist0 && j0 < 32u) ? (1u << j0) : 0u;
                    const uint32_t bit1 = (in1 && !hist1 && j1 < 32u) ? (1u << j1) : 0u;
                    v0_lo = in0 && (hist0 || ((q_anc_lo & bit0) != 0u));
                    v1_lo = in1 && (hist1 || ((q_anc_lo & bit1) != 0u));
                    v0_hi = in0 && (hist0 || ((q_anc_hi & bit0) != 0u));
                    v1_hi = in1 && (hist1 || ((q_anc_hi & bit1) != 0u));
                } else {
                    v0_lo = (tk0 < tile_n) && (p0 <= q_pos_lo);
                    v1_lo = (tk1 < tile_n) && (p1 <= q_pos_lo);
                    v0_hi = (tk0 < tile_n) && (p0 <= q_pos_hi);
                    v1_hi = (tk1 < tile_n) && (p1 <= q_pos_hi);
                }
                s[nt][0] = v0_lo ? (s[nt][0] * scale_log2e) : -1e30f;
                s[nt][1] = v1_lo ? (s[nt][1] * scale_log2e) : -1e30f;
                s[nt][2] = v0_hi ? (s[nt][2] * scale_log2e) : -1e30f;
                s[nt][3] = v1_hi ? (s[nt][3] * scale_log2e) : -1e30f;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const bool any_lo = (mt_lo > -1e29f);
        const bool any_hi = (mt_hi > -1e29f);
        const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
        const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
        const float al_lo = any_lo ? ((l_lo > 0.0f) ? ex2_approx_f32(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi = any_hi ? ((l_hi > 0.0f) ? ex2_approx_f32(m_hi - mn_hi) : 0.0f) : 1.0f;

        if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                o[dt][2] *= al_hi; o[dt][3] *= al_hi;
            }
        }

        float ps_lo = 0.0f, ps_hi = 0.0f;
        uint32_t pa[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int n0 = ks * 2;
            const int n1 = n0 + 1;
            const float p00 = (s[n0][0] > -1e29f) ? ex2_approx_f32(s[n0][0] - mn_lo) : 0.0f;
            const float p01 = (s[n0][1] > -1e29f) ? ex2_approx_f32(s[n0][1] - mn_lo) : 0.0f;
            const float p10 = (s[n1][0] > -1e29f) ? ex2_approx_f32(s[n1][0] - mn_lo) : 0.0f;
            const float p11 = (s[n1][1] > -1e29f) ? ex2_approx_f32(s[n1][1] - mn_lo) : 0.0f;
            ps_lo += (p00 + p01) + (p10 + p11);
            const float p02 = (s[n0][2] > -1e29f) ? ex2_approx_f32(s[n0][2] - mn_hi) : 0.0f;
            const float p03 = (s[n0][3] > -1e29f) ? ex2_approx_f32(s[n0][3] - mn_hi) : 0.0f;
            const float p12 = (s[n1][2] > -1e29f) ? ex2_approx_f32(s[n1][2] - mn_hi) : 0.0f;
            const float p13 = (s[n1][3] > -1e29f) ? ex2_approx_f32(s[n1][3] - mn_hi) : 0.0f;
            ps_hi += (p02 + p03) + (p12 + p13);
            pa[ks][0] = pack_f2_f162_u32(p00, p01);
            pa[ks][1] = pack_f2_f162_u32(p02, p03);
            pa[ks][2] = pack_f2_f162_u32(p10, p11);
            pa[ks][3] = pack_f2_f162_u32(p12, p13);
        }
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
        if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

        cp_async_wait_all();
        __syncthreads();
        unpack_nvfp4_tile(sh.kv.v, tile_n);
        __syncthreads();

        const bool has_next = (tile_blk0 + 8 < blk_end);
        if (has_next) {
            issue_nvfp4_tile(tile_blk0 + 8, false); // Overlap K[next] raw cp.async with P@V!
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int r_v = ks * 16 + rv;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.v[r_v][swz_bf16_128_chunk(r_v, dt)]));
                ldmatrix_x2_trans(vb0, vb1, av);
                mma_m16n8k16_f16(o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                                 pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
            }
        }

        if (has_next) {
            cp_async_wait_all();
            __syncthreads();
            unpack_nvfp4_tile(sh.kv.k, min(BKV, kv_end - ((tile_blk0 + 8) << 2)));
            __syncthreads();
        }
    }

    // Epilogue
    __syncthreads();
    const int d0 = lane * 4;
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    if constexpr (WRITE_PARTIAL) {
        if (t4 == 0) {
            if (q_idx_lo < total_q) {
                const int qt = q_idx_lo / gqa;
                const int hq = hkv * gqa + (q_idx_lo - qt * gqa);
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                part_m[sp_idx] = m_lo;
                part_l[sp_idx] = l_lo;
            }
            if (q_idx_hi < total_q) {
                const int qt = q_idx_hi / gqa;
                const int hq = hkv * gqa + (q_idx_hi - qt * gqa);
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                part_m[sp_idx] = m_hi;
                part_l[sp_idx] = l_hi;
            }
        }
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float mult = WRITE_PARTIAL ? 1.0f : ((half == 0) ? inv_lo : inv_hi);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            sh.ep[wp][g][dt * 8 + t4 * 2 + 0] = ((half == 0) ? o[dt][0] : o[dt][2]) * mult;
            sh.ep[wp][g][dt * 8 + t4 * 2 + 1] = ((half == 0) ? o[dt][1] : o[dt][3]) * mult;
        }
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            const int q_idx = q_base + wp * 16 + half * 8 + r;
            if (q_idx >= total_q) break;
            const int qt = q_idx / gqa;
            const int hq = hkv * gqa + (q_idx - qt * gqa);
            float ov[4] = {
                sh.ep[wp][r][d0 + 0],
                sh.ep[wp][r][d0 + 1],
                sh.ep[wp][r][d0 + 2],
                sh.ep[wp][r][d0 + 3]
            };
            if constexpr (WRITE_PARTIAL) {
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
            } else {
                if (Gate != nullptr) {
                    const uint2 graw = *reinterpret_cast<const uint2*>(
                        Gate + static_cast<size_t>(qt) * gate_row_stride + static_cast<size_t>(hq) * D + d0);
                    const auto* gb  = reinterpret_cast<const __nv_bfloat162*>(&graw);
                    const float2 g0 = __bfloat1622float2(gb[0]);
                    const float2 g1 = __bfloat1622float2(gb[1]);
                    ov[0] *= 1.0f / (1.0f + __expf(-g0.x));
                    ov[1] *= 1.0f / (1.0f + __expf(-g0.y));
                    ov[2] *= 1.0f / (1.0f + __expf(-g1.x));
                    ov[3] *= 1.0f / (1.0f + __expf(-g1.y));
                }
                uint2 out_raw;
                auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
                ob[0] = __floats2bfloat162_rn(ov[0], ov[1]);
                ob[1] = __floats2bfloat162_rn(ov[2], ov[3]);
                *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + d0) = out_raw;
            }
        }
        __syncwarp();
    }
    if constexpr (WRITE_PARTIAL) {
        pdl_trigger();
    }
}

// Wave M4 Full-8-Warp `BKV = 64` NVFP4 FP16-TC Prefill Kernel (`36.5 KiB` static SMEM, Q in regs `qa[8][4]`)
template <int NW, bool WRITE_PARTIAL = false>
static __global__ __launch_bounds__(NW * 32, (NW == 8 ? 1 : 2))
void dense_global_prefill_m4_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q,            // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ Gate,         // nullable; [T, gate_row_stride]
    const uint32_t*      __restrict__ KV_pages_q,   // [P, Hkv, 128, 128] u32
    const float*         __restrict__ KV_pages_sc,  // [P, Hkv, 128, 16] E4M3FN
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [T]
    __nv_bfloat16*       __restrict__ Out,          // [T, Hq, 128]
    float*               __restrict__ part_m,       // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,       // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,       // [T, Hq, S_SPLITS, 128]
    int T, int Hq, int Hkv, int S_SPLITS, int min_blks_per_split,
    int gate_row_stride, float scale
) {
    constexpr int D         = kHeadDim;
    constexpr int BKV       = 64;
    constexpr int N_THREADS = NW * 32;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int qb      = static_cast<int>(blockIdx.x);
    const int grid_x  = static_cast<int>(gridDim.x);
    const int sp      = WRITE_PARTIAL ? static_cast<int>(blockIdx.y) : 0;
    const int hkv     = WRITE_PARTIAL ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);
    if (hkv >= Hkv || total_q <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    // Static SMEM: 37,376 B (36.5 KiB!) — Q kept in registers `qa[8][4]`!
    __shared__ union {
        struct {
            alignas(16) __half k[BKV][D]; // 16,384 B
            alignas(16) __half v[BKV][D]; // 16,384 B
        } kv;
        alignas(16) __half q_f16[NW][16][D]; // 16,384 B (NW=4) or 32,768 B (NW=8)
        alignas(16) float  ep[NW][2][D];     //  4,096 B (NW=4) or  8,192 B (NW=8)
    } sh;
    __shared__ alignas(16) uint32_t sh_raw[1024]; // 4,096 B (16 blks x 256 B E2M1)
    __shared__ alignas(16) uint32_t sh_sc[128];   //   512 B (16 blks x 32 B E4M3FN)

    const float scale_log2e = scale * kLog2e;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int rv   = lane & 15;
    const uint32_t* KV_sc_u32 = reinterpret_cast<const uint32_t*>(KV_pages_sc);
    constexpr int kPassesRaw64 = 256 / N_THREADS;      // 1 (NW=8) or 2 (NW=4)
    constexpr int kPassesUnp64 = (BKV * 16) / N_THREADS; // 4 (NW=8) or 8 (NW=4)

    const int n_qwarps       = (total_q + 15) >> 4;
    const int warps_per_wave = grid_x * NW;
    const int n_passes       = WRITE_PARTIAL ? 1 : ((n_qwarps + warps_per_wave - 1) / warps_per_wave);

    for (int pass = 0; pass < n_passes; ++pass) {
        int w_beg = 0, w_cnt = 0;
        if constexpr (WRITE_PARTIAL) {
            w_beg = qb * NW;
            w_cnt = min(NW, n_qwarps - w_beg);
        } else {
            const int pass_global_beg = pass * warps_per_wave;
            const int pass_total      = min(warps_per_wave, n_qwarps - pass_global_beg);
            const int idx_cta         = ((pass & 1) == 0) ? qb : (grid_x - 1 - qb);
            const int base_w          = pass_total / grid_x;
            const int rem_w           = pass_total - base_w * grid_x;
            w_cnt = base_w + ((idx_cta < rem_w) ? 1 : 0);
            w_beg = pass_global_beg + idx_cta * base_w + min(idx_cta, rem_w);
        }
        if (w_cnt <= 0) continue;

        const int q_base     = w_beg * 16;
        const int pass_q_end = min(total_q, (w_beg + w_cnt) * 16);
        if (q_base >= pass_q_end) continue;

        const int q_last     = pass_q_end - 1;
        const int kv_end_cta = __ldg(pos_ids + (q_last / gqa)) + 1;
        const int cta_blks   = (kv_end_cta + 3) >> 2;
        const bool warp_act  = (wp < w_cnt);

        int blk_beg = 0;
        int blk_end = cta_blks;
        if constexpr (WRITE_PARTIAL) {
            const int max_causal_len = __ldg(pos_ids + T - 1) + 1;
            const int total_blks_all = (max_causal_len + 3) >> 2;
            const int eff_sp = compute_eff_splits(max_causal_len, S_SPLITS, min_blks_per_split);
            if (sp >= eff_sp || cta_blks <= 0) {
                for (int i = tid; i < w_cnt * 16; i += N_THREADS) {
                    const int q_idx = q_base + i;
                    if (q_idx < pass_q_end) {
                        const int qt = q_idx / gqa;
                        const int hq = hkv * gqa + (q_idx - qt * gqa);
                        part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                    }
                }
                pdl_trigger();
                return;
            }
            const int raw_chunk = (total_blks_all + eff_sp - 1) / eff_sp;
            const int b_chunk   = (raw_chunk + 15) & ~15; // 64-token aligned -> single 512-tok page!
            blk_beg = sp * b_chunk;
            blk_end = min(min(blk_beg + b_chunk, total_blks_all), cta_blks);
            if (blk_beg >= blk_end) {
                for (int i = tid; i < w_cnt * 16; i += N_THREADS) {
                    const int q_idx = q_base + i;
                    if (q_idx < pass_q_end) {
                        const int qt = q_idx / gqa;
                        const int hq = hkv * gqa + (q_idx - qt * gqa);
                        part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                    }
                }
                pdl_trigger();
                return;
            }
        }

        const int kv_end = min(blk_end << 2, kv_end_cta);

        if (pass > 0) {
            __syncthreads();
        }

        // 1. Prologue: stage Q BF16 -> satfinite FP16 into sh.q_f16 -> load permanently into qa[8][4]
        uint32_t qa[8][4];
        if (warp_act) {
            const int c8   = lane & 15;
            const int r_hi = lane >> 4;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int r     = p * 2 + r_hi;
                const int q_idx = q_base + wp * 16 + r;
                uint4 qv = make_uint4(0u, 0u, 0u, 0u);
                if (q_idx < pass_q_end) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    const uint4 qbf = __ldg(reinterpret_cast<const uint4*>(
                        Q + (static_cast<size_t>(qt) * Hq + hq) * D + c8 * 8));
                    qv = bf16x8_to_f16x8_satf_u4(qbf);
                }
                *reinterpret_cast<uint4*>(&sh.q_f16[wp][r][swz_bf16_128_chunk(r, c8)]) = qv;
            }
            __syncwarp();
            const int rq   = lane & 15;
            const int cq_h = lane >> 4;
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.q_f16[wp][rq][swz_bf16_128_chunk(rq, kd * 2 + cq_h)]));
                ldmatrix_x4(qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], aq);
            }
        }
        __syncthreads();

        const int q_idx_min      = q_base + wp * 16;
        const bool warp_full     = warp_act && (q_idx_min + 15 < pass_q_end);
        const int q_pos_min_warp = warp_full ? __ldg(pos_ids + (q_idx_min / gqa)) : -1;
        const int q_idx_lo       = q_idx_min + g;
        const int q_idx_hi       = q_idx_lo + 8;
        const int q_pos_lo       = (warp_act && q_idx_lo < pass_q_end) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
        const int q_pos_hi       = (warp_act && q_idx_hi < pass_q_end) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;

        float m_lo = -1e30f, l_lo = 0.0f;
        float m_hi = -1e30f, l_hi = 0.0f;
        float o[16][4];
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
        }

        auto issue_nvfp4_tile64 = [&](int tile_blk0, bool is_v) {
            const int page_id      = __ldg(page_table + (tile_blk0 >> 7));
            const int blk_in_page0 = tile_blk0 & 127;
            const size_t base_blk  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page0;
            const size_t q_off     = is_v ? 64ULL : 0ULL;
            const size_t sc_off    = is_v ? 8ULL  : 0ULL;
            #pragma unroll
            for (int p = 0; p < kPassesRaw64; ++p) {
                const int idx = p * N_THREADS + tid; // 0..255
                const int b   = idx >> 4;            // 0..15
                const int u4i = idx & 15;            // 0..15
                uint32_t* dst = &sh_raw[idx * 4];
                if (tile_blk0 + b < blk_end) {
                    cp_async_cg_16_cached(dst, KV_pages_q + (base_blk + b) * 128ULL + q_off + u4i * 4);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 32) {
                const int b   = tid >> 1; // 0..15
                const int sub = tid & 1;  // 0..1
                uint32_t* dst = &sh_sc[tid * 4];
                if (tile_blk0 + b < blk_end) {
                    cp_async_cg_16_cached(dst, KV_sc_u32 + (base_blk + b) * 16ULL + sc_off + sub * 4);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();
        };

        auto unpack_nvfp4_tile64 = [&](__half (&dst_mat)[BKV][D], int tile_n) {
            const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(sh_sc);
            #pragma unroll
            for (int p = 0; p < kPassesUnp64; ++p) {
                const int idx = p * N_THREADS + tid; // 0..1023
                const int tk  = idx >> 4;            // 0..63
                const int c8  = idx & 15;            // 0..15
                uint4 val = make_uint4(0u, 0u, 0u, 0u);
                if (tk < tile_n) {
                    const uint32_t w4  = sh_raw[tk * 16 + c8];
                    const uint8_t sc_b = sc_bytes[tk * 8 + (c8 >> 1)];
                    val = nvfp4_u32_to_f16x8_scaled(w4, e4m3fn_byte_to_h2_splat(sc_b));
                }
                *reinterpret_cast<uint4*>(&dst_mat[tk][swz_bf16_128_chunk(tk, c8)]) = val;
            }
        };

        if (blk_beg < blk_end) {
            issue_nvfp4_tile64(blk_beg, false);
            cp_async_wait_all();
            __syncthreads();
            unpack_nvfp4_tile64(sh.kv.k, min(BKV, kv_end - (blk_beg << 2)));
            __syncthreads();
        }

        for (int tile_blk0 = blk_beg; tile_blk0 < blk_end; tile_blk0 += 16) {
            const int tile_kv0 = tile_blk0 << 2;
            const int tile_n   = min(BKV, kv_end - tile_kv0);

            issue_nvfp4_tile64(tile_blk0, true); // Overlap V[cur] raw cp.async with Q@K^T!

            float s0[4][4], s1[4][4];
            float mn_lo = m_lo, mn_hi = m_hi;
            float al_lo = 1.0f, al_hi = 1.0f;
            bool any_lo = false, any_hi = false;

            if (warp_act) {
                float mt_lo = -1e30f, mt_hi = -1e30f;
                const bool all_unmasked = (tile_n == BKV) && warp_full && (tile_kv0 + BKV - 1 <= q_pos_min_warp);

                auto compute_qk_f16 = [&](float (&s_out)[4][4], int nt_base) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        s_out[m][0] = 0.0f; s_out[m][1] = 0.0f; s_out[m][2] = 0.0f; s_out[m][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int kd = 0; kd < 8; ++kd) {
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            uint32_t b0, b1;
                            const int r_k = (nt_base + m) * 8 + rk;
                            const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                                &sh.kv.k[r_k][swz_bf16_128_chunk(r_k, kd * 2 + ck_h)]));
                            ldmatrix_x2(b0, b1, ak);
                            mma_m16n8k16_f16(s_out[m][0], s_out[m][1], s_out[m][2], s_out[m][3],
                                             qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], b0, b1);
                        }
                    }
                    if (all_unmasked) {
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            s_out[m][0] *= scale_log2e;
                            s_out[m][1] *= scale_log2e;
                            s_out[m][2] *= scale_log2e;
                            s_out[m][3] *= scale_log2e;
                            mt_lo = fmaxf(mt_lo, fmaxf(s_out[m][0], s_out[m][1]));
                            mt_hi = fmaxf(mt_hi, fmaxf(s_out[m][2], s_out[m][3]));
                        }
                    } else {
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            const int tk0 = (nt_base + m) * 8 + t4 * 2;
                            const int tk1 = tk0 + 1;
                            const int p0  = tile_kv0 + tk0;
                            const int p1  = tile_kv0 + tk1;
                            const bool v0_lo = (tk0 < tile_n) && (p0 <= q_pos_lo);
                            const bool v1_lo = (tk1 < tile_n) && (p1 <= q_pos_lo);
                            const bool v0_hi = (tk0 < tile_n) && (p0 <= q_pos_hi);
                            const bool v1_hi = (tk1 < tile_n) && (p1 <= q_pos_hi);
                            s_out[m][0] = v0_lo ? (s_out[m][0] * scale_log2e) : -1e30f;
                            s_out[m][1] = v1_lo ? (s_out[m][1] * scale_log2e) : -1e30f;
                            s_out[m][2] = v0_hi ? (s_out[m][2] * scale_log2e) : -1e30f;
                            s_out[m][3] = v1_hi ? (s_out[m][3] * scale_log2e) : -1e30f;
                            mt_lo = fmaxf(mt_lo, fmaxf(s_out[m][0], s_out[m][1]));
                            mt_hi = fmaxf(mt_hi, fmaxf(s_out[m][2], s_out[m][3]));
                        }
                    }
                };

                compute_qk_f16(s0, 0);
                compute_qk_f16(s1, 4);

                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

                any_lo = (mt_lo > -1e29f);
                any_hi = (mt_hi > -1e29f);
                mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
                mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
                al_lo = any_lo ? ((l_lo > 0.0f) ? ex2_approx_f32(m_lo - mn_lo) : 0.0f) : 1.0f;
                al_hi = any_hi ? ((l_hi > 0.0f) ? ex2_approx_f32(m_hi - mn_hi) : 0.0f) : 1.0f;

                if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                        o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                    }
                }
            }

            cp_async_wait_all();
            __syncthreads();
            unpack_nvfp4_tile64(sh.kv.v, tile_n);
            __syncthreads();

            const bool has_next = (tile_blk0 + 16 < blk_end);
            if (has_next) {
                issue_nvfp4_tile64(tile_blk0 + 16, false); // Overlap K[next] raw cp.async with P@V!
            }

            if (warp_act) {
                float ps_lo = 0.0f, ps_hi = 0.0f;
                auto run_pv_f16_half = [&](const float (&s_in)[4][4], int row_off) {
                    uint32_t pa[2][4];
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int n0 = ks * 2;
                        const int n1 = n0 + 1;
                        const float p00 = (s_in[n0][0] > -1e29f) ? ex2_approx_f32(s_in[n0][0] - mn_lo) : 0.0f;
                        const float p01 = (s_in[n0][1] > -1e29f) ? ex2_approx_f32(s_in[n0][1] - mn_lo) : 0.0f;
                        const float p10 = (s_in[n1][0] > -1e29f) ? ex2_approx_f32(s_in[n1][0] - mn_lo) : 0.0f;
                        const float p11 = (s_in[n1][1] > -1e29f) ? ex2_approx_f32(s_in[n1][1] - mn_lo) : 0.0f;
                        ps_lo += (p00 + p01) + (p10 + p11);
                        const float p02 = (s_in[n0][2] > -1e29f) ? ex2_approx_f32(s_in[n0][2] - mn_hi) : 0.0f;
                        const float p03 = (s_in[n0][3] > -1e29f) ? ex2_approx_f32(s_in[n0][3] - mn_hi) : 0.0f;
                        const float p12 = (s_in[n1][2] > -1e29f) ? ex2_approx_f32(s_in[n1][2] - mn_hi) : 0.0f;
                        const float p13 = (s_in[n1][3] > -1e29f) ? ex2_approx_f32(s_in[n1][3] - mn_hi) : 0.0f;
                        ps_hi += (p02 + p03) + (p12 + p13);
                        pa[ks][0] = pack_f2_f162_u32(p00, p01);
                        pa[ks][1] = pack_f2_f162_u32(p02, p03);
                        pa[ks][2] = pack_f2_f162_u32(p10, p11);
                        pa[ks][3] = pack_f2_f162_u32(p12, p13);
                    }
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int r_v = row_off + ks * 16 + rv;
                        #pragma unroll
                        for (int dt = 0; dt < 16; ++dt) {
                            uint32_t vb0, vb1;
                            const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                                &sh.kv.v[r_v][swz_bf16_128_chunk(r_v, dt)]));
                            ldmatrix_x2_trans(vb0, vb1, av);
                            mma_m16n8k16_f16(o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                                             pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
                        }
                    }
                };

                run_pv_f16_half(s0, 0);
                run_pv_f16_half(s1, 32);

                ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
                ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
                ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
                ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
                if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
                if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }
            }

            if (has_next) {
                cp_async_wait_all();
                __syncthreads();
                unpack_nvfp4_tile64(sh.kv.k, min(BKV, kv_end - ((tile_blk0 + 16) << 2)));
                __syncthreads();
            }
        }

        // Epilogue (either WRITE_PARTIAL Split-KV or direct coalesced BF16 + Gate)
        __syncthreads();
        if (warp_act) {
            const int d0 = lane * 4;
            const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
            const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

            if constexpr (WRITE_PARTIAL) {
                if (t4 == 0) {
                    if (q_idx_lo < pass_q_end) {
                        const int qt = q_idx_lo / gqa;
                        const int hq = hkv * gqa + (q_idx_lo - qt * gqa);
                        const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                        part_m[sp_idx] = m_lo;
                        part_l[sp_idx] = l_lo;
                    }
                    if (q_idx_hi < pass_q_end) {
                        const int qt = q_idx_hi / gqa;
                        const int hq = hkv * gqa + (q_idx_hi - qt * gqa);
                        const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                        part_m[sp_idx] = m_hi;
                        part_l[sp_idx] = l_hi;
                    }
                }
            }

            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float mult = WRITE_PARTIAL ? 1.0f : ((half == 0) ? inv_lo : inv_hi);
                #pragma unroll 1
                for (int grp = 0; grp < 4; ++grp) {
                    const int r0 = grp * 2;
                    if (g == r0 || g == r0 + 1) {
                        const int slot = g - r0;
                        #pragma unroll
                        for (int dt = 0; dt < 16; ++dt) {
                            sh.ep[wp][slot][dt * 8 + t4 * 2 + 0] = ((half == 0) ? o[dt][0] : o[dt][2]) * mult;
                            sh.ep[wp][slot][dt * 8 + t4 * 2 + 1] = ((half == 0) ? o[dt][1] : o[dt][3]) * mult;
                        }
                    }
                    __syncwarp();
                    #pragma unroll
                    for (int slot = 0; slot < 2; ++slot) {
                        const int q_idx = q_base + wp * 16 + half * 8 + r0 + slot;
                        if (q_idx >= pass_q_end) continue;
                        const int qt = q_idx / gqa;
                        const int hq = hkv * gqa + (q_idx - qt * gqa);
                        float ov[4] = {
                            sh.ep[wp][slot][d0 + 0],
                            sh.ep[wp][slot][d0 + 1],
                            sh.ep[wp][slot][d0 + 2],
                            sh.ep[wp][slot][d0 + 3]
                        };
                        if constexpr (WRITE_PARTIAL) {
                            const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                            *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
                        } else {
                            if (Gate != nullptr) {
                                const uint2 graw = *reinterpret_cast<const uint2*>(
                                    Gate + static_cast<size_t>(qt) * gate_row_stride + static_cast<size_t>(hq) * D + d0);
                                const auto* gb  = reinterpret_cast<const __nv_bfloat162*>(&graw);
                                const float2 g0 = __bfloat1622float2(gb[0]);
                                const float2 g1 = __bfloat1622float2(gb[1]);
                                ov[0] *= 1.0f / (1.0f + __expf(-g0.x));
                                ov[1] *= 1.0f / (1.0f + __expf(-g0.y));
                                ov[2] *= 1.0f / (1.0f + __expf(-g1.x));
                                ov[3] *= 1.0f / (1.0f + __expf(-g1.y));
                            }
                            uint2 out_raw;
                            auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
                            ob[0] = __floats2bfloat162_rn(ov[0], ov[1]);
                            ob[1] = __floats2bfloat162_rn(ov[2], ov[3]);
                            *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + d0) = out_raw;
                        }
                    }
                    __syncwarp();
                }
            }
        }
        if constexpr (WRITE_PARTIAL) {
            pdl_trigger();
        }
    }
}

// ============================================================================
// Wave M7-2 Salvage (`OPTC_MUSE_M7_GLOB_V2=1`, default OFF):
//   1. `dense_global_m7_i8_v2_kernel<KV_MODE, NW, IS_TREE, STREAM_KV>`:
//      Split-KV decode port of `dense_global_prefill_m4_i8_kernel` (`BQ=128` for `NW=8` / `BQ=64`
//      for `NW=4`, `BKV=64`, 2-stage double-buffer, hoisted `page_id`, balanced 16-blk-aligned splits,
//      2-way `m`-interleaving, unified 64-tok `P@V`, `mn > m` rescale guard, `all_unmasked` fast
//      softmax, `cvt.pack.sat.u8` P-pack, `L2`-cached for `q_blks > 1`, `<= 35.8 KiB` SMEM, `0 B` spills).
//   2. `dense_global_m7_nvfp4_v2_kernel<NW, IS_TREE, STREAM_KV>`:
//      `BQ=128` (`NW=8`, `q_blks=2`, `S=42`) / `BQ=64` (`NW=4`, 2 CTAs/SM) double-buffered `BKV=64`
//      NVFP4-g16 Split-KV decode using 419 TF `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`
//      for `Q@K^T` (with zero-cost warp-uniform `qpost` overflow clamp) and 4-way `dt`-interleaved
//      32-tok `P@V` promoted to FP32 every 32 tokens (zero drift at 256K!), register `m`/`l`,
//      `L2`-cached for `q_blks > 1`, `<= 41.5 KiB` static SMEM, `0 B` spills!
//   3. `dense_global_m7_bq256_nvfp4_kernel<IS_TREE, STREAM_KV>`:
//      Single-CTA `BQ=256` (`q_blks=1`) + double-buffered `BKV=64` NVFP4 upgraded to 419 TF
//      FP16-accum `mma` with `__syncwarp()` fix after `sh_m`/`sh_l` update (`45.1 KiB` SMEM, `0 B` spills).
//   4. `dense_global_m7_t1_nvfp4_db_kernel<NW=4>`:
//      `T==1` warp-split-KV double-buffered NVFP4 (`45.5 KiB` static SMEM <= 48 KiB, 0 `__syncthreads()`
//      in KV loop, 100% HBM overlap for K0/V0/K1/V1 via `cp.async.wait_group 1`).
// ============================================================================
template <int KV_MODE, int NW, bool IS_TREE, bool STREAM_KV>
static __global__ __launch_bounds__(NW * 32, (NW == 8 ? 1 : 2))
void dense_global_m7_i8_v2_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [T, Hq, 128]
    const uint32_t*      __restrict__ KV_pages_q,    // K8V8: [P,Hkv,128,256] | K4V4: [P,Hkv,128,128]
    const float*         __restrict__ KV_pages_sc,   // [P, Hkv, 128, 8]
    const int32_t*       __restrict__ page_table,    // [max_pages]
    const int32_t*       __restrict__ pos_ids,       // [T] (used when !IS_TREE)
    float*               __restrict__ part_m,        // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,        // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,        // [T, Hq, S_SPLITS, 128]
    int T, int Hq, int Hkv, int S_SPLITS, int min_blks_per_split,
    float scale,
    const int32_t*       __restrict__ d_anchor_pos = nullptr,    // [1] when IS_TREE
    const uint32_t*      __restrict__ d_ancestor_mask = nullptr  // [T] when IS_TREE
) {
    constexpr int D         = kHeadDim;
    constexpr int BKV       = 64;
    constexpr int BQ        = NW * 16;
    constexpr int N_THREADS = NW * 32;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int qb      = static_cast<int>(blockIdx.x);
    const int sp      = static_cast<int>(blockIdx.y);
    const int hkv     = static_cast<int>(blockIdx.z);
    const int q_base  = qb * BQ;
    if (hkv >= Hkv || q_base >= total_q) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int anchor_pos     = IS_TREE ? __ldg(d_anchor_pos) : 0;
    const int pass_q_end     = min(total_q, q_base + BQ);
    const int q_last         = pass_q_end - 1;
    const int kv_end_cta     = IS_TREE ? (anchor_pos + T) : (__ldg(pos_ids + (q_last / gqa)) + 1);
    const int cta_blks       = (kv_end_cta + 3) >> 2;
    const int max_causal_len = IS_TREE ? (anchor_pos + T) : (__ldg(pos_ids + T - 1) + 1);
    const int total_blks_all = (max_causal_len + 3) >> 2;
    const int eff_sp         = compute_eff_splits(max_causal_len, S_SPLITS, min_blks_per_split);

    if (sp >= eff_sp || cta_blks <= 0) {
        if (tid < BQ) {
            const int q_idx = q_base + tid;
            if (q_idx < pass_q_end) {
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
            }
        }
        pdl_trigger();
        return;
    }

    // Balanced 16-block (64-tok) tile splits -> EVERY tile stays inside ONE single 128-blk page!
    const int n_tiles_all = (total_blks_all + 15) >> 4;
    const int base_t      = n_tiles_all / eff_sp;
    const int rem_t       = n_tiles_all - base_t * eff_sp;
    const int t_beg       = sp * base_t + min(sp, rem_t);
    const int t_end       = t_beg + base_t + ((sp < rem_t) ? 1 : 0);
    const int blk_beg     = t_beg << 4;
    const int blk_end     = min(t_end << 4, cta_blks);
    if (blk_beg >= blk_end) {
        if (tid < BQ) {
            const int q_idx = q_base + tid;
            if (q_idx < pass_q_end) {
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
            }
        }
        pdl_trigger();
        return;
    }

    // Static SMEM: 32,768 B (union) + 3,072 B (scales/biases) = 35,840 B (35.0 KiB <= 48 KiB!)
    __shared__ union {
        struct {
            alignas(16) uint8_t  k[2][BKV][D];  // 16,384 B (2-stage K8V8)
            alignas(16) uint32_t v[2][16][D];   // 16,384 B (2-stage K8V8)
        } kv2;
        struct {
            alignas(16) uint8_t  k[BKV][D];     //  8,192 B (unpacked K4V4)
            alignas(16) uint32_t v[16][D];      //  8,192 B (unpacked K4V4)
            alignas(16) uint32_t raw[2][2048];  // 16,384 B (2-stage raw 8 KiB K4V4!)
        } k4;
        alignas(16) uint8_t q_i8[NW][16][D];    //  8,192 B (NW=4) or 16,384 B (NW=8)
        alignas(16) float   ep[NW][2][D];       //  4,096 B (NW=4) or  8,192 B (NW=8)
    } sh;
    __shared__ alignas(16) float   sh_ksc[2][BKV];
    __shared__ alignas(16) float   sh_vsc[2][BKV];
    __shared__ alignas(16) float   sh_qsc_hi[NW][16];
    __shared__ alignas(16) float   sh_qsc_lo[NW][16];
    __shared__ alignas(16) int32_t sh_qbias_hi[NW][16];
    __shared__ alignas(16) int32_t sh_qbias_lo[NW][16];

    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int g_hi = g >> 2;
    const int g_lo = g & 3;
    constexpr int kPasses512 = 512 / N_THREADS; // 2 for NW=8, 4 for NW=4
    constexpr int kPasses256 = 256 / N_THREADS; // 1 for NW=8, 2 for NW=4

    const int q_idx_min = q_base + wp * 16;
    const bool warp_act = (q_idx_min < pass_q_end);

    // 1. Prologue: 2-term Q_i8 (`Q = qsc_hi*Q_hi + qsc_lo*Q_lo`, 14-bit exactness!) -> qa_hi & qa_lo
    uint32_t qa_hi[4][4];
    uint32_t qa_lo[4][4];
    if (warp_act) {
        const int d0   = lane * 4;
        const int rq   = lane & 15;
        const int cq_h = lane >> 4;
        for (int r = 0; r < 16; ++r) {
            const int q_idx = q_idx_min + r;
            uint32_t q8_hi = 0u;
            float qsc_hi_eff = 0.0f;
            int32_t qbias_hi = 0;
            if (q_idx < pass_q_end) {
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + d0));
                const auto* qb_p = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                const float2 f0  = __bfloat1622float2(qb_p[0]);
                const float2 f1  = __bfloat1622float2(qb_p[1]);
                float qf[4] = {f0.x, f0.y, f1.x, f1.y};
                if constexpr (KV_MODE == kKvModeK4V4) {
                    wht128_warp_4(qf, lane);
                }
                float amax_hi = fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])), fmaxf(fabsf(qf[2]), fabsf(qf[3])));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xffffffffu, amax_hi, off));
                const float sc_hi = fmaxf(amax_hi * (1.0f / 127.0f), 1e-12f);
                qsc_hi_eff = sc_hi * scale * kLog2e;
                q8_hi = pack4_s8_u32(qf[0], qf[1], qf[2], qf[3], 1.0f / sc_hi);
                if constexpr (KV_MODE == kKvModeK4V4) {
                    int32_t s_hi = __dp4a(static_cast<int32_t>(q8_hi), 0x01010101, 0);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) s_hi += __shfl_xor_sync(0xffffffffu, s_hi, off);
                    qbias_hi = s_hi * 8;
                }
            }
            reinterpret_cast<uint32_t*>(sh.q_i8[wp][r])[swz_i8_128_u32(r, lane)] = q8_hi;
            if (lane == 0) {
                sh_qsc_hi[wp][r]   = qsc_hi_eff;
                sh_qbias_hi[wp][r] = qbias_hi;
            }
        }
        __syncwarp();
        #pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.q_i8[wp][rq][swz_i8_128_b(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], aq);
        }
        __syncwarp();

        for (int r = 0; r < 16; ++r) {
            const int q_idx = q_idx_min + r;
            uint32_t q8_lo = 0u;
            float qsc_lo_eff = 0.0f;
            int32_t qbias_lo = 0;
            if (q_idx < pass_q_end) {
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + d0));
                const auto* qb_p = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                const float2 f0  = __bfloat1622float2(qb_p[0]);
                const float2 f1  = __bfloat1622float2(qb_p[1]);
                float qf[4] = {f0.x, f0.y, f1.x, f1.y};
                if constexpr (KV_MODE == kKvModeK4V4) {
                    wht128_warp_4(qf, lane);
                }
                const uint32_t q8_hi = reinterpret_cast<uint32_t*>(sh.q_i8[wp][r])[swz_i8_128_u32(r, lane)];
                const float sc_hi = sh_qsc_hi[wp][r] / (scale * kLog2e);
                float qr[4] = {
                    qf[0] - static_cast<float>(static_cast<int8_t>(q8_hi & 0xFFu)) * sc_hi,
                    qf[1] - static_cast<float>(static_cast<int8_t>((q8_hi >> 8) & 0xFFu)) * sc_hi,
                    qf[2] - static_cast<float>(static_cast<int8_t>((q8_hi >> 16) & 0xFFu)) * sc_hi,
                    qf[3] - static_cast<float>(static_cast<int8_t>((q8_hi >> 24) & 0xFFu)) * sc_hi
                };
                float amax_lo = fmaxf(fmaxf(fabsf(qr[0]), fabsf(qr[1])), fmaxf(fabsf(qr[2]), fabsf(qr[3])));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xffffffffu, amax_lo, off));
                const float sc_lo = fmaxf(amax_lo * (1.0f / 127.0f), 1e-12f);
                qsc_lo_eff = sc_lo * scale * kLog2e;
                q8_lo = pack4_s8_u32(qr[0], qr[1], qr[2], qr[3], 1.0f / sc_lo);
                if constexpr (KV_MODE == kKvModeK4V4) {
                    int32_t s_lo = __dp4a(static_cast<int32_t>(q8_lo), 0x01010101, 0);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
                    qbias_lo = s_lo * 8;
                }
            }
            reinterpret_cast<uint32_t*>(sh.q_i8[wp][r])[swz_i8_128_u32(r, lane)] = q8_lo;
            if (lane == 0) {
                sh_qsc_lo[wp][r]   = qsc_lo_eff;
                sh_qbias_lo[wp][r] = qbias_lo;
            }
        }
        __syncwarp();
        #pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.q_i8[wp][rq][swz_i8_128_b(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], aq);
        }
    }
    __syncthreads(); // Free sh.q_i8 before 2-stage KV loads!

    const bool warp_full     = warp_act && (q_idx_min + 15 < pass_q_end);
    const int q_pos_min_warp = (!IS_TREE && warp_full) ? __ldg(pos_ids + (q_idx_min / gqa)) : -1;
    const int q_idx_lo       = q_idx_min + g;
    const int q_idx_hi       = q_idx_lo + 8;
    const int q_pos_lo       = (!IS_TREE && warp_act && q_idx_lo < pass_q_end) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi       = (!IS_TREE && warp_act && q_idx_hi < pass_q_end) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;
    const uint32_t q_anc_lo  = (IS_TREE && warp_act && q_idx_lo < pass_q_end) ? __ldg(d_ancestor_mask + (q_idx_lo / gqa)) : 0u;
    const uint32_t q_anc_hi  = (IS_TREE && warp_act && q_idx_hi < pass_q_end) ? __ldg(d_ancestor_mask + (q_idx_hi / gqa)) : 0u;

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const uint64_t l2_pol = STREAM_KV ? optc_l2_evict_first_policy() : 0ULL;
    auto issue_cp16 = [&](void* dst, const void* src) {
        if constexpr (STREAM_KV) {
            cp_async_cg_16_stream(dst, src, l2_pol);
        } else {
            cp_async_cg_16_cached(dst, src);
        }
    };

    auto issue_kv_tile = [&](int stage, int tile_blk0) {
        const int page_id = __ldg(page_table + (tile_blk0 >> 7));
        const size_t tile_blk_base = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + (tile_blk0 & 127);
        const float* tile_sc = KV_pages_sc + tile_blk_base * 8;
        const bool full_tile = (tile_blk0 + 16 <= blk_end);

        if constexpr (KV_MODE == kKvModeK8V8) {
            const uint32_t* tile_q = KV_pages_q + tile_blk_base * 256;
            if (full_tile) {
                #pragma unroll
                for (int p = 0; p < kPasses512; ++p) {
                    const int idx = p * N_THREADS + tid;
                    const int tk  = idx >> 3;
                    const int c16 = idx & 7;
                    const int bk  = tk >> 2;
                    issue_cp16(&sh.kv2.k[stage][tk][swz_i8_128_b(tk, c16)],
                               tile_q + bk * 256 + (tk & 3) * 32 + c16 * 4);
                    const int bv   = idx >> 5;
                    const int d_c4 = idx & 31;
                    issue_cp16(&sh.kv2.v[stage][bv][swz_vblk_u32(bv, d_c4)],
                               tile_q + bv * 256 + 128 + d_c4 * 4);
                }
                if (tid < 16) {
                    issue_cp16(&sh_ksc[stage][tid * 4], tile_sc + tid * 8);
                    issue_cp16(&sh_vsc[stage][tid * 4], tile_sc + tid * 8 + 4);
                }
            } else {
                #pragma unroll 1
                for (int p = 0; p < kPasses512; ++p) {
                    const int idx = p * N_THREADS + tid;
                    const int tk  = idx >> 3;
                    const int c16 = idx & 7;
                    const int bk  = tk >> 2;
                    uint8_t* kdst = &sh.kv2.k[stage][tk][swz_i8_128_b(tk, c16)];
                    if (tile_blk0 + bk < blk_end) {
                        issue_cp16(kdst, tile_q + bk * 256 + (tk & 3) * 32 + c16 * 4);
                    } else {
                        *reinterpret_cast<uint4*>(kdst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    const int bv   = idx >> 5;
                    const int d_c4 = idx & 31;
                    uint32_t* vdst = &sh.kv2.v[stage][bv][swz_vblk_u32(bv, d_c4)];
                    if (tile_blk0 + bv < blk_end) {
                        issue_cp16(vdst, tile_q + bv * 256 + 128 + d_c4 * 4);
                    } else {
                        *reinterpret_cast<uint4*>(vdst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (tid < 16) {
                    if (tile_blk0 + tid < blk_end) {
                        issue_cp16(&sh_ksc[stage][tid * 4], tile_sc + tid * 8);
                        issue_cp16(&sh_vsc[stage][tid * 4], tile_sc + tid * 8 + 4);
                    } else {
                        *reinterpret_cast<uint4*>(&sh_ksc[stage][tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(&sh_vsc[stage][tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        } else {
            const uint32_t* tile_q = KV_pages_q + tile_blk_base * 128;
            if (full_tile) {
                #pragma unroll
                for (int p = 0; p < kPasses512; ++p) {
                    const int idx = p * N_THREADS + tid;
                    issue_cp16(&sh.k4.raw[stage][idx * 4], tile_q + idx * 4);
                }
                if (tid < 16) {
                    issue_cp16(&sh_ksc[stage][tid * 4], tile_sc + tid * 8);
                    issue_cp16(&sh_vsc[stage][tid * 4], tile_sc + tid * 8 + 4);
                }
            } else {
                #pragma unroll 1
                for (int p = 0; p < kPasses512; ++p) {
                    const int idx = p * N_THREADS + tid;
                    const int b   = idx >> 5;
                    uint32_t* dst = &sh.k4.raw[stage][idx * 4];
                    if (tile_blk0 + b < blk_end) {
                        issue_cp16(dst, tile_q + idx * 4);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (tid < 16) {
                    if (tile_blk0 + tid < blk_end) {
                        issue_cp16(&sh_ksc[stage][tid * 4], tile_sc + tid * 8);
                        issue_cp16(&sh_vsc[stage][tid * 4], tile_sc + tid * 8 + 4);
                    } else {
                        *reinterpret_cast<uint4*>(&sh_ksc[stage][tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(&sh_vsc[stage][tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }
        cp_async_commit();
    };

    auto unpack_k4v4_stage = [&](int stage) {
        if constexpr (KV_MODE == kKvModeK4V4) {
            #pragma unroll
            for (int p = 0; p < kPasses256; ++p) {
                const int idx      = p * N_THREADS + tid;
                const int b        = idx >> 4;
                const int sub      = idx & 15;
                const int tok_in_b = sub >> 2;
                const int c4       = sub & 3;
                const int tk       = b * 4 + tok_in_b;
                const uint4 ku4 = *reinterpret_cast<const uint4*>(&sh.k4.raw[stage][b * 128 + sub * 4]);
                const uint32_t k0l = ku4.x & 0x0F0F0F0Fu, k0h = (ku4.x >> 4) & 0x0F0F0F0Fu;
                const uint32_t k1l = ku4.y & 0x0F0F0F0Fu, k1h = (ku4.y >> 4) & 0x0F0F0F0Fu;
                const uint32_t k2l = ku4.z & 0x0F0F0F0Fu, k2h = (ku4.z >> 4) & 0x0F0F0F0Fu;
                const uint32_t k3l = ku4.w & 0x0F0F0F0Fu, k3h = (ku4.w >> 4) & 0x0F0F0F0Fu;
                uint4 u0, u1;
                u0.x = __byte_perm(k0l, k0h, 0x5140u);
                u0.y = __byte_perm(k0l, k0h, 0x7362u);
                u0.z = __byte_perm(k1l, k1h, 0x5140u);
                u0.w = __byte_perm(k1l, k1h, 0x7362u);
                u1.x = __byte_perm(k2l, k2h, 0x5140u);
                u1.y = __byte_perm(k2l, k2h, 0x7362u);
                u1.z = __byte_perm(k3l, k3h, 0x5140u);
                u1.w = __byte_perm(k3l, k3h, 0x7362u);
                *reinterpret_cast<uint4*>(&sh.k4.k[tk][swz_i8_128_b(tk, c4 * 2 + 0)]) = u0;
                *reinterpret_cast<uint4*>(&sh.k4.k[tk][swz_i8_128_b(tk, c4 * 2 + 1)]) = u1;

                const uint32_t* vb = &sh.k4.raw[stage][b * 128 + 64];
                const uint32_t v0 = vb[0 * 16 + sub];
                const uint32_t v1 = vb[1 * 16 + sub];
                const uint32_t v2 = vb[2 * 16 + sub];
                const uint32_t v3 = vb[3 * 16 + sub];
                const uint32_t v0l = v0 & 0x0F0F0F0Fu, v1l = v1 & 0x0F0F0F0Fu;
                const uint32_t v2l = v2 & 0x0F0F0F0Fu, v3l = v3 & 0x0F0F0F0Fu;
                const uint32_t v0h = (v0 >> 4) & 0x0F0F0F0Fu, v1h = (v1 >> 4) & 0x0F0F0F0Fu;
                const uint32_t v2h = (v2 >> 4) & 0x0F0F0F0Fu, v3h = (v3 >> 4) & 0x0F0F0F0Fu;
                const uint32_t t0l = __byte_perm(v0l, v1l, 0x5140u);
                const uint32_t t1l = __byte_perm(v2l, v3l, 0x5140u);
                const uint32_t t2l = __byte_perm(v0l, v1l, 0x7362u);
                const uint32_t t3l = __byte_perm(v2l, v3l, 0x7362u);
                const uint32_t t0h = __byte_perm(v0h, v1h, 0x5140u);
                const uint32_t t1h = __byte_perm(v2h, v3h, 0x5140u);
                const uint32_t t2h = __byte_perm(v0h, v1h, 0x7362u);
                const uint32_t t3h = __byte_perm(v2h, v3h, 0x7362u);
                uint4 o0, o1;
                o0.x = __byte_perm(t0l, t1l, 0x5410u);
                o0.y = __byte_perm(t0h, t1h, 0x5410u);
                o0.z = __byte_perm(t0l, t1l, 0x7632u);
                o0.w = __byte_perm(t0h, t1h, 0x7632u);
                o1.x = __byte_perm(t2l, t3l, 0x5410u);
                o1.y = __byte_perm(t2h, t3h, 0x5410u);
                o1.z = __byte_perm(t2l, t3l, 0x7632u);
                o1.w = __byte_perm(t2h, t3h, 0x7632u);
                *reinterpret_cast<uint4*>(&sh.k4.v[b][swz_vblk_u32(b, sub * 2 + 0)]) = o0;
                *reinterpret_cast<uint4*>(&sh.k4.v[b][swz_vblk_u32(b, sub * 2 + 1)]) = o1;
            }
        }
    };

    // Prefetch first tile into stage 0
    issue_kv_tile(0, blk_beg);

    int cur = 0;
    const int kv_end_loop = min(blk_end << 2, kv_end_cta);
    for (int tile_blk0 = blk_beg; tile_blk0 < blk_end; tile_blk0 += 16) {
        const int tile_kv0 = tile_blk0 << 2;
        const int tile_n   = min(BKV, kv_end_loop - tile_kv0);

        cp_async_wait_all();
        __syncthreads();

        if (tile_blk0 + 16 < blk_end) {
            issue_kv_tile(cur ^ 1, tile_blk0 + 16);
        }
        if constexpr (KV_MODE == kKvModeK4V4) {
            unpack_k4v4_stage(cur);
            __syncthreads();
        }

        if (warp_act) {
            float s0[4][4], s1[4][4];
            float mt_lo = -1e30f;
            float mt_hi = -1e30f;
            const bool all_unmasked = IS_TREE
                ? ((tile_n == BKV) && warp_full && (tile_kv0 + BKV - 1 < anchor_pos))
                : ((tile_n == BKV) && warp_full && (tile_kv0 + BKV - 1 <= q_pos_min_warp));

            auto compute_qk_half = [&](float (&s_out)[4][4], int nt_base) {
                const float   qsc_hi_0   = sh_qsc_hi[wp][g];
                const float   qsc_hi_1   = sh_qsc_hi[wp][g + 8];
                const float   qsc_lo_0   = sh_qsc_lo[wp][g];
                const float   qsc_lo_1   = sh_qsc_lo[wp][g + 8];
                const int32_t qbias_hi_0 = sh_qbias_hi[wp][g];
                const int32_t qbias_hi_1 = sh_qbias_hi[wp][g + 8];
                const int32_t qbias_lo_0 = sh_qbias_lo[wp][g];
                const int32_t qbias_lo_1 = sh_qbias_lo[wp][g + 8];
                #pragma unroll
                for (int mp = 0; mp < 2; ++mp) {
                    const int m0  = mp * 2;
                    const int m1  = m0 + 1;
                    const int nt0 = nt_base + m0;
                    const int nt1 = nt_base + m1;
                    int32_t id0_hi[4] = {0, 0, 0, 0}, id0_lo[4] = {0, 0, 0, 0};
                    int32_t id1_hi[4] = {0, 0, 0, 0}, id1_lo[4] = {0, 0, 0, 0};
                    const int r_k0 = nt0 * 8 + rk;
                    const int r_k1 = nt1 * 8 + rk;
                    #pragma unroll
                    for (int kd = 0; kd < 4; ++kd) {
                        uint32_t b00, b01, b10, b11;
                        const uint8_t* kp0 = (KV_MODE == kKvModeK8V8)
                            ? &sh.kv2.k[cur][r_k0][swz_i8_128_b(r_k0, kd * 2 + ck_h)]
                            : &sh.k4.k[r_k0][swz_i8_128_b(r_k0, kd * 2 + ck_h)];
                        const uint8_t* kp1 = (KV_MODE == kKvModeK8V8)
                            ? &sh.kv2.k[cur][r_k1][swz_i8_128_b(r_k1, kd * 2 + ck_h)]
                            : &sh.k4.k[r_k1][swz_i8_128_b(r_k1, kd * 2 + ck_h)];
                        ldmatrix_x2(b00, b01, static_cast<uint32_t>(__cvta_generic_to_shared(kp0)));
                        ldmatrix_x2(b10, b11, static_cast<uint32_t>(__cvta_generic_to_shared(kp1)));
                        if constexpr (KV_MODE == kKvModeK8V8) {
                            mma_m16n8k32_s8_s8(id0_hi[0], id0_hi[1], id0_hi[2], id0_hi[3],
                                               qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b00, b01);
                            mma_m16n8k32_s8_s8(id1_hi[0], id1_hi[1], id1_hi[2], id1_hi[3],
                                               qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b10, b11);
                            mma_m16n8k32_s8_s8(id0_lo[0], id0_lo[1], id0_lo[2], id0_lo[3],
                                               qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b00, b01);
                            mma_m16n8k32_s8_s8(id1_lo[0], id1_lo[1], id1_lo[2], id1_lo[3],
                                               qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b10, b11);
                        } else {
                            mma_m16n8k32_s8_u8(id0_hi[0], id0_hi[1], id0_hi[2], id0_hi[3],
                                               qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b00, b01);
                            mma_m16n8k32_s8_u8(id1_hi[0], id1_hi[1], id1_hi[2], id1_hi[3],
                                               qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b10, b11);
                            mma_m16n8k32_s8_u8(id0_lo[0], id0_lo[1], id0_lo[2], id0_lo[3],
                                               qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b00, b01);
                            mma_m16n8k32_s8_u8(id1_lo[0], id1_lo[1], id1_lo[2], id1_lo[3],
                                               qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b10, b11);
                        }
                    }
                    auto finalize_m = [&](int m, int nt, const int32_t (&id_hi)[4], const int32_t (&id_lo)[4]) {
                        const int tk0 = nt * 8 + t4 * 2;
                        const float ksc0 = sh_ksc[cur][tk0];
                        const float ksc1 = sh_ksc[cur][tk0 + 1];
                        if (all_unmasked) {
                            if constexpr (KV_MODE == kKvModeK8V8) {
                                s_out[m][0] = fmaf(static_cast<float>(id_lo[0]), qsc_lo_0, static_cast<float>(id_hi[0]) * qsc_hi_0) * ksc0;
                                s_out[m][1] = fmaf(static_cast<float>(id_lo[1]), qsc_lo_0, static_cast<float>(id_hi[1]) * qsc_hi_0) * ksc1;
                                s_out[m][2] = fmaf(static_cast<float>(id_lo[2]), qsc_lo_1, static_cast<float>(id_hi[2]) * qsc_hi_1) * ksc0;
                                s_out[m][3] = fmaf(static_cast<float>(id_lo[3]), qsc_lo_1, static_cast<float>(id_hi[3]) * qsc_hi_1) * ksc1;
                            } else {
                                s_out[m][0] = fmaf(static_cast<float>(id_lo[0] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[0] - qbias_hi_0) * qsc_hi_0) * ksc0;
                                s_out[m][1] = fmaf(static_cast<float>(id_lo[1] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[1] - qbias_hi_0) * qsc_hi_0) * ksc1;
                                s_out[m][2] = fmaf(static_cast<float>(id_lo[2] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[2] - qbias_hi_1) * qsc_hi_1) * ksc0;
                                s_out[m][3] = fmaf(static_cast<float>(id_lo[3] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[3] - qbias_hi_1) * qsc_hi_1) * ksc1;
                            }
                        } else {
                            const int tk1 = tk0 + 1;
                            const int p0  = tile_kv0 + tk0;
                            const int p1  = tile_kv0 + tk1;
                            bool v0_lo, v1_lo, v0_hi, v1_hi;
                            if constexpr (IS_TREE) {
                                const bool in0   = (tk0 < tile_n);
                                const bool in1   = (tk1 < tile_n);
                                const bool hist0 = (p0 < anchor_pos);
                                const bool hist1 = (p1 < anchor_pos);
                                const uint32_t j0 = static_cast<uint32_t>(p0 - anchor_pos);
                                const uint32_t j1 = static_cast<uint32_t>(p1 - anchor_pos);
                                const uint32_t bit0 = (in0 && !hist0 && j0 < 32u) ? (1u << j0) : 0u;
                                const uint32_t bit1 = (in1 && !hist1 && j1 < 32u) ? (1u << j1) : 0u;
                                v0_lo = in0 && (hist0 || ((q_anc_lo & bit0) != 0u));
                                v1_lo = in1 && (hist1 || ((q_anc_lo & bit1) != 0u));
                                v0_hi = in0 && (hist0 || ((q_anc_hi & bit0) != 0u));
                                v1_hi = in1 && (hist1 || ((q_anc_hi & bit1) != 0u));
                            } else {
                                v0_lo = (tk0 < tile_n) && (p0 <= q_pos_lo);
                                v1_lo = (tk1 < tile_n) && (p1 <= q_pos_lo);
                                v0_hi = (tk0 < tile_n) && (p0 <= q_pos_hi);
                                v1_hi = (tk1 < tile_n) && (p1 <= q_pos_hi);
                            }
                            if constexpr (KV_MODE == kKvModeK8V8) {
                                s_out[m][0] = v0_lo ? (fmaf(static_cast<float>(id_lo[0]), qsc_lo_0, static_cast<float>(id_hi[0]) * qsc_hi_0) * ksc0) : -1e30f;
                                s_out[m][1] = v1_lo ? (fmaf(static_cast<float>(id_lo[1]), qsc_lo_0, static_cast<float>(id_hi[1]) * qsc_hi_0) * ksc1) : -1e30f;
                                s_out[m][2] = v0_hi ? (fmaf(static_cast<float>(id_lo[2]), qsc_lo_1, static_cast<float>(id_hi[2]) * qsc_hi_1) * ksc0) : -1e30f;
                                s_out[m][3] = v1_hi ? (fmaf(static_cast<float>(id_lo[3]), qsc_lo_1, static_cast<float>(id_hi[3]) * qsc_hi_1) * ksc1) : -1e30f;
                            } else {
                                s_out[m][0] = v0_lo ? (fmaf(static_cast<float>(id_lo[0] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[0] - qbias_hi_0) * qsc_hi_0) * ksc0) : -1e30f;
                                s_out[m][1] = v1_lo ? (fmaf(static_cast<float>(id_lo[1] - qbias_lo_0), qsc_lo_0, static_cast<float>(id_hi[1] - qbias_hi_0) * qsc_hi_0) * ksc1) : -1e30f;
                                s_out[m][2] = v0_hi ? (fmaf(static_cast<float>(id_lo[2] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[2] - qbias_hi_1) * qsc_hi_1) * ksc0) : -1e30f;
                                s_out[m][3] = v1_hi ? (fmaf(static_cast<float>(id_lo[3] - qbias_lo_1), qsc_lo_1, static_cast<float>(id_hi[3] - qbias_hi_1) * qsc_hi_1) * ksc1) : -1e30f;
                            }
                        }
                        mt_lo = fmaxf(mt_lo, fmaxf(s_out[m][0], s_out[m][1]));
                        mt_hi = fmaxf(mt_hi, fmaxf(s_out[m][2], s_out[m][3]));
                    };
                    finalize_m(m0, nt0, id0_hi, id0_lo);
                    finalize_m(m1, nt1, id1_hi, id1_lo);
                }
            };

            compute_qk_half(s0, 0);
            compute_qk_half(s1, 4);

            mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
            mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
            mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
            mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

            const bool any_lo = (mt_lo > -1e29f);
            const bool any_hi = (mt_hi > -1e29f);
            const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
            const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
            const bool rescale_lo = any_lo && (l_lo > 0.0f) && (mn_lo > m_lo);
            const bool rescale_hi = any_hi && (l_hi > 0.0f) && (mn_hi > m_hi);
            const float al_lo = rescale_lo ? ex2_approx_f32(m_lo - mn_lo) : 1.0f;
            const float al_hi = rescale_hi ? ex2_approx_f32(m_hi - mn_hi) : 1.0f;

            // Skip 64 FMULs/tile whenever neither row's running max grew!
            if (rescale_lo || rescale_hi) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                    o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                }
            }

            float ps_lo = 0.0f, ps_hi = 0.0f;
            float pmax_lo = 0.0f, pmax_hi = 0.0f;
            auto softmax_vsc_inplace = [&](float (&s_io)[4][4], int nt_base) {
                if (all_unmasked) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const int tk0 = (nt_base + m) * 8 + t4 * 2;
                        const float vsc0 = sh_vsc[cur][tk0];
                        const float vsc1 = sh_vsc[cur][tk0 + 1];
                        const float p0 = ex2_approx_f32(s_io[m][0] - mn_lo);
                        const float p1 = ex2_approx_f32(s_io[m][1] - mn_lo);
                        const float p2 = ex2_approx_f32(s_io[m][2] - mn_hi);
                        const float p3 = ex2_approx_f32(s_io[m][3] - mn_hi);
                        ps_lo += p0 + p1;
                        ps_hi += p2 + p3;
                        const float pv0 = p0 * vsc0;
                        const float pv1 = p1 * vsc1;
                        const float pv2 = p2 * vsc0;
                        const float pv3 = p3 * vsc1;
                        s_io[m][0] = pv0; s_io[m][1] = pv1;
                        s_io[m][2] = pv2; s_io[m][3] = pv3;
                        pmax_lo = fmaxf(pmax_lo, fmaxf(pv0, pv1));
                        pmax_hi = fmaxf(pmax_hi, fmaxf(pv2, pv3));
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const int tk0 = (nt_base + m) * 8 + t4 * 2;
                        const float vsc0 = sh_vsc[cur][tk0];
                        const float vsc1 = sh_vsc[cur][tk0 + 1];
                        const float p0 = (s_io[m][0] > -1e29f) ? ex2_approx_f32(s_io[m][0] - mn_lo) : 0.0f;
                        const float p1 = (s_io[m][1] > -1e29f) ? ex2_approx_f32(s_io[m][1] - mn_lo) : 0.0f;
                        const float p2 = (s_io[m][2] > -1e29f) ? ex2_approx_f32(s_io[m][2] - mn_hi) : 0.0f;
                        const float p3 = (s_io[m][3] > -1e29f) ? ex2_approx_f32(s_io[m][3] - mn_hi) : 0.0f;
                        ps_lo += p0 + p1;
                        ps_hi += p2 + p3;
                        const float pv0 = p0 * vsc0;
                        const float pv1 = p1 * vsc1;
                        const float pv2 = p2 * vsc0;
                        const float pv3 = p3 * vsc1;
                        s_io[m][0] = pv0; s_io[m][1] = pv1;
                        s_io[m][2] = pv2; s_io[m][3] = pv3;
                        pmax_lo = fmaxf(pmax_lo, fmaxf(pv0, pv1));
                        pmax_hi = fmaxf(pmax_hi, fmaxf(pv2, pv3));
                    }
                }
            };
            softmax_vsc_inplace(s0, 0);
            softmax_vsc_inplace(s1, 4);

            ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
            ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
            ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
            ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
            if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
            if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

            pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xffffffffu, pmax_lo, 1));
            pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xffffffffu, pmax_lo, 2));
            pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xffffffffu, pmax_hi, 1));
            pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xffffffffu, pmax_hi, 2));

            const float inv_lo = (pmax_lo > 0.0f) ? (255.0f / pmax_lo) : 0.0f;
            const float inv_hi = (pmax_hi > 0.0f) ? (255.0f / pmax_hi) : 0.0f;
            const float sc_lo  = pmax_lo * (1.0f / 255.0f);
            const float sc_hi  = pmax_hi * (1.0f / 255.0f);

            uint32_t pa0[4], pa1[4];
            quant_pack_p32_u8_with_inv_fast(s0, inv_lo, inv_hi, lane, t4, pa0);
            quant_pack_p32_u8_with_inv_fast(s1, inv_lo, inv_hi, lane, t4, pa1);

            int32_t pb_lo = 0, pb_hi = 0;
            if constexpr (KV_MODE == kKvModeK4V4) {
                uint32_t sl = __dp4a(pa0[0], 0x01010101u, 0u) + __dp4a(pa0[2], 0x01010101u, 0u)
                            + __dp4a(pa1[0], 0x01010101u, 0u) + __dp4a(pa1[2], 0x01010101u, 0u);
                uint32_t sh_b = __dp4a(pa0[1], 0x01010101u, 0u) + __dp4a(pa0[3], 0x01010101u, 0u)
                              + __dp4a(pa1[1], 0x01010101u, 0u) + __dp4a(pa1[3], 0x01010101u, 0u);
                sl   += __shfl_xor_sync(0xffffffffu, sl,   1); sl   += __shfl_xor_sync(0xffffffffu, sl,   2);
                sh_b += __shfl_xor_sync(0xffffffffu, sh_b, 1); sh_b += __shfl_xor_sync(0xffffffffu, sh_b, 2);
                pb_lo = static_cast<int32_t>(sl * 8u);
                pb_hi = static_cast<int32_t>(sh_b * 8u);
            }

            // 4-way dt-interleaved unified 64-tok P@V -> hides IMMA latency & halves I2F/FFMA!
            const uint32_t (*v_stage)[D] = (KV_MODE == kKvModeK8V8) ? sh.kv2.v[cur] : sh.k4.v;
            #pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                const int dt0 = dp * 4;
                int32_t dv[4][4] = {};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int swz_c = swz_vblk_u32(t4, (dt0 + u) * 2 + g_hi) + g_lo;
                    if constexpr (KV_MODE == kKvModeK8V8) {
                        mma_m16n8k32_u8_s8(dv[u][0], dv[u][1], dv[u][2], dv[u][3],
                                           pa0[0], pa0[1], pa0[2], pa0[3],
                                           v_stage[t4][swz_c], v_stage[4 + t4][swz_c]);
                    } else {
                        mma_m16n8k32_u8_u8(dv[u][0], dv[u][1], dv[u][2], dv[u][3],
                                           pa0[0], pa0[1], pa0[2], pa0[3],
                                           v_stage[t4][swz_c], v_stage[4 + t4][swz_c]);
                    }
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int swz_c = swz_vblk_u32(t4, (dt0 + u) * 2 + g_hi) + g_lo;
                    if constexpr (KV_MODE == kKvModeK8V8) {
                        mma_m16n8k32_u8_s8(dv[u][0], dv[u][1], dv[u][2], dv[u][3],
                                           pa1[0], pa1[1], pa1[2], pa1[3],
                                           v_stage[8 + t4][swz_c], v_stage[12 + t4][swz_c]);
                    } else {
                        mma_m16n8k32_u8_u8(dv[u][0], dv[u][1], dv[u][2], dv[u][3],
                                           pa1[0], pa1[1], pa1[2], pa1[3],
                                           v_stage[8 + t4][swz_c], v_stage[12 + t4][swz_c]);
                    }
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if constexpr (KV_MODE == kKvModeK8V8) {
                        o[dt0 + u][0] = fmaf(static_cast<float>(dv[u][0]), sc_lo, o[dt0 + u][0]);
                        o[dt0 + u][1] = fmaf(static_cast<float>(dv[u][1]), sc_lo, o[dt0 + u][1]);
                        o[dt0 + u][2] = fmaf(static_cast<float>(dv[u][2]), sc_hi, o[dt0 + u][2]);
                        o[dt0 + u][3] = fmaf(static_cast<float>(dv[u][3]), sc_hi, o[dt0 + u][3]);
                    } else {
                        o[dt0 + u][0] = fmaf(static_cast<float>(dv[u][0] - pb_lo), sc_lo, o[dt0 + u][0]);
                        o[dt0 + u][1] = fmaf(static_cast<float>(dv[u][1] - pb_lo), sc_lo, o[dt0 + u][1]);
                        o[dt0 + u][2] = fmaf(static_cast<float>(dv[u][2] - pb_hi), sc_hi, o[dt0 + u][2]);
                        o[dt0 + u][3] = fmaf(static_cast<float>(dv[u][3] - pb_hi), sc_hi, o[dt0 + u][3]);
                    }
                }
            }
        }

        cur ^= 1;
    }

    // 3. Epilogue (WRITE_PARTIAL Split-KV)
    __syncthreads();
    if (warp_act) {
        const int d0 = lane * 4;
        if (t4 == 0) {
            if (q_idx_lo < pass_q_end) {
                const int qt = q_idx_lo / gqa;
                const int hq = hkv * gqa + (q_idx_lo - qt * gqa);
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                part_m[sp_idx] = m_lo;
                part_l[sp_idx] = l_lo;
            }
            if (q_idx_hi < pass_q_end) {
                const int qt = q_idx_hi / gqa;
                const int hq = hkv * gqa + (q_idx_hi - qt * gqa);
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                part_m[sp_idx] = m_hi;
                part_l[sp_idx] = l_hi;
            }
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll 1
            for (int grp = 0; grp < 4; ++grp) {
                const int r0 = grp * 2;
                if (g == r0 || g == r0 + 1) {
                    const int slot = g - r0;
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        sh.ep[wp][slot][dt * 8 + t4 * 2 + 0] = (half == 0) ? o[dt][0] : o[dt][2];
                        sh.ep[wp][slot][dt * 8 + t4 * 2 + 1] = (half == 0) ? o[dt][1] : o[dt][3];
                    }
                }
                __syncwarp();
                #pragma unroll
                for (int slot = 0; slot < 2; ++slot) {
                    const int q_idx = q_idx_min + half * 8 + r0 + slot;
                    if (q_idx >= pass_q_end) continue;
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                    *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(
                        sh.ep[wp][slot][d0 + 0], sh.ep[wp][slot][d0 + 1],
                        sh.ep[wp][slot][d0 + 2], sh.ep[wp][slot][d0 + 3]);
                }
                __syncwarp();
            }
        }
    }
    pdl_trigger();
}

template <int NW, bool IS_TREE, bool STREAM_KV>
static __global__ __launch_bounds__(NW * 32, (NW == 8 ? 1 : 2))
void dense_global_m7_nvfp4_v2_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [T, Hq, 128]
    const uint32_t*      __restrict__ KV_pages_q,    // [P, Hkv, 128, 128] u32
    const float*         __restrict__ KV_pages_sc,   // [P, Hkv, 128, 16] E4M3FN
    const int32_t*       __restrict__ page_table,    // [max_pages]
    const int32_t*       __restrict__ pos_ids,       // [T] (used when !IS_TREE)
    float*               __restrict__ part_m,        // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,        // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,        // [T, Hq, S_SPLITS, 128]
    int T, int Hq, int Hkv, int S_SPLITS, int min_blks_per_split,
    float scale,
    const int32_t*       __restrict__ d_anchor_pos = nullptr,    // [1] when IS_TREE
    const uint32_t*      __restrict__ d_ancestor_mask = nullptr  // [T] when IS_TREE
) {
    constexpr int D           = kHeadDim;
    constexpr int BKV         = 64;
    constexpr int BQ          = NW * 16;
    constexpr int N_THREADS   = NW * 32;
    constexpr int kPasses256  = 256 / N_THREADS;  // 1 for NW=8, 2 for NW=4
    constexpr int kPasses1024 = 1024 / N_THREADS; // 4 for NW=8, 8 for NW=4

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int qb      = static_cast<int>(blockIdx.x);
    const int sp      = static_cast<int>(blockIdx.y);
    const int hkv     = static_cast<int>(blockIdx.z);
    const int q_base  = qb * BQ;
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int anchor_pos     = IS_TREE ? __ldg(d_anchor_pos) : 0;
    const int pass_q_end     = min(total_q, q_base + BQ);
    const int q_last         = pass_q_end - 1;
    const int kv_end_cta     = IS_TREE ? (anchor_pos + T) : (__ldg(pos_ids + (q_last / gqa)) + 1);
    const int cta_blks       = (kv_end_cta + 3) >> 2;
    const int max_causal_len = IS_TREE ? (anchor_pos + T) : (__ldg(pos_ids + T - 1) + 1);
    const int total_blks_all = (max_causal_len + 3) >> 2;
    const int eff_sp         = compute_eff_splits(max_causal_len, S_SPLITS, min_blks_per_split);

    if (sp >= eff_sp || cta_blks <= 0) {
        if (tid < BQ) {
            const int q_idx = q_base + tid;
            if (q_idx < pass_q_end) {
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
            }
        }
        pdl_trigger();
        return;
    }

    const int n_tiles_all = (total_blks_all + 15) >> 4;
    const int base_t      = n_tiles_all / eff_sp;
    const int rem_t       = n_tiles_all - base_t * eff_sp;
    const int t_beg       = sp * base_t + min(sp, rem_t);
    const int t_end       = t_beg + base_t + ((sp < rem_t) ? 1 : 0);
    const int blk_beg     = t_beg << 4;
    const int blk_end     = min(t_end << 4, cta_blks);
    if (blk_beg >= blk_end) {
        if (tid < BQ) {
            const int q_idx = q_base + tid;
            if (q_idx < pass_q_end) {
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
            }
        }
        pdl_trigger();
        return;
    }

    // Static SMEM: 9,216 B (sh_nv) + 32,768 B (sh) = 41,984 B (41.0 KiB <= 48 KiB!)
    __shared__ struct {
        alignas(16) uint32_t raw_k[1024]; // 4,096 B
        alignas(16) uint32_t raw_v[1024]; // 4,096 B
        alignas(16) uint32_t sc_k[128];   //   512 B
        alignas(16) uint32_t sc_v[128];   //   512 B
    } sh_nv;
    __shared__ union {
        struct {
            alignas(16) __half k[BKV][D]; // 16,384 B
            alignas(16) __half v[BKV][D]; // 16,384 B
        } kv;
        alignas(16) __half q_f16[NW][16][D]; // 16,384 B (NW=4) or 32,768 B (NW=8)
        alignas(16) float  ep[NW][2][D];     //  4,096 B (NW=4) or  8,192 B (NW=8)
    } sh;

    const float scale_log2e = scale * kLog2e;
    const int q_idx_min     = q_base + wp * 16;
    const bool warp_act     = (q_idx_min < pass_q_end);

    // 1. Prologue: pre-scale Q by `scale_log2e` -> satfinite FP16 into qa[8][4]
    //    (Post-QK-norm RMS~1 -> |Q_pre . K| ~ O(10) << 65504 FP16 limit, saves 32 FMULs/tile!)
    uint32_t qa[8][4];
    if (warp_act) {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4;
        const int rq   = lane & 15;
        const int cq_h = lane >> 4;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r     = p * 2 + r_hi;
            const int q_idx = q_idx_min + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q_idx < pass_q_end) {
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                const uint4 qbf = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + c8 * 8));
                auto scale_b2_f16 = [&](uint32_t b2) -> uint32_t {
                    const float f0 = __uint_as_float(b2 << 16) * scale_log2e;
                    const float f1 = __uint_as_float(b2 & 0xFFFF0000u) * scale_log2e;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    uint32_t h2;
                    asm("cvt.rn.satfinite.f16x2.f32 %0, %2, %1;\n" : "=r"(h2) : "f"(f0), "f"(f1));
                    return h2;
#else
                    const __half2 p2 = __floats2half2_rn(fmaxf(-65504.0f, fminf(65504.0f, f0)),
                                                         fmaxf(-65504.0f, fminf(65504.0f, f1)));
                    return *reinterpret_cast<const uint32_t*>(&p2);
#endif
                };
                qv.x = scale_b2_f16(qbf.x);
                qv.y = scale_b2_f16(qbf.y);
                qv.z = scale_b2_f16(qbf.z);
                qv.w = scale_b2_f16(qbf.w);
            }
            *reinterpret_cast<uint4*>(&sh.q_f16[wp][r][swz_bf16_128_chunk(r, c8)]) = qv;
        }
        __syncwarp();
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.q_f16[wp][rq][swz_bf16_128_chunk(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], aq);
        }
    }
    __syncthreads(); // Free sh.q_f16 before KV unpack!

    const bool warp_full     = warp_act && (q_idx_min + 15 < pass_q_end);
    const int q_pos_min_warp = (!IS_TREE && warp_full) ? __ldg(pos_ids + (q_idx_min / gqa)) : -1;
    const int q_idx_lo       = q_idx_min + g;
    const int q_idx_hi       = q_idx_lo + 8;
    const int q_pos_lo       = (!IS_TREE && warp_act && q_idx_lo < pass_q_end) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi       = (!IS_TREE && warp_act && q_idx_hi < pass_q_end) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;
    const uint32_t q_anc_lo  = (IS_TREE && warp_act && q_idx_lo < pass_q_end) ? __ldg(d_ancestor_mask + (q_idx_lo / gqa)) : 0u;
    const uint32_t q_anc_hi  = (IS_TREE && warp_act && q_idx_hi < pass_q_end) ? __ldg(d_ancestor_mask + (q_idx_hi / gqa)) : 0u;

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int rv   = lane & 15;
    const uint32_t* KV_sc_u32 = reinterpret_cast<const uint32_t*>(KV_pages_sc);

    auto issue_nvfp4_kv64 = [&](int tile_blk0) {
        const uint64_t l2_pol  = STREAM_KV ? optc_l2_evict_first_policy() : 0ULL;
        const int page_id      = __ldg(page_table + (tile_blk0 >> 7));
        const int blk_in_page0 = tile_blk0 & 127;
        const size_t base_blk  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page0;
        #pragma unroll
        for (int p = 0; p < kPasses256; ++p) {
            const int idx = p * N_THREADS + tid;
            const int b   = idx >> 4;
            const int u4i = idx & 15;
            uint32_t* kdst = &sh_nv.raw_k[idx * 4];
            uint32_t* vdst = &sh_nv.raw_v[idx * 4];
            const uint32_t sa_rk = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(kdst)), lane);
            const uint32_t sa_rv = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(vdst)), lane);
            if (tile_blk0 + b < blk_end) {
                cp_async_saddr_16<STREAM_KV>(sa_rk, KV_pages_q + (base_blk + b) * 128ULL + u4i * 4, l2_pol);
                cp_async_saddr_16<STREAM_KV>(sa_rv, KV_pages_q + (base_blk + b) * 128ULL + 64ULL + u4i * 4, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(kdst) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(vdst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (wp == 0) {
            const int sb  = lane >> 1;
            const int sub = lane & 1;
            uint32_t* sk_dst = &sh_nv.sc_k[lane * 4];
            uint32_t* sv_dst = &sh_nv.sc_v[lane * 4];
            const uint32_t sa_sk = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(sk_dst)), lane);
            const uint32_t sa_sv = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(sv_dst)), lane);
            if (tile_blk0 + sb < blk_end) {
                cp_async_saddr_16<STREAM_KV>(sa_sk, KV_sc_u32 + (base_blk + sb) * 16ULL + sub * 4, l2_pol);
                cp_async_saddr_16<STREAM_KV>(sa_sv, KV_sc_u32 + (base_blk + sb) * 16ULL + 8ULL + sub * 4, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(sk_dst) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(sv_dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    auto unpack_nvfp4_kv64 = [&](int tile_n) {
        const uint8_t* sck_b = reinterpret_cast<const uint8_t*>(sh_nv.sc_k);
        const uint32_t sck_addr0 = __shfl_sync(
            0xffffffffu,
            static_cast<uint32_t>(__cvta_generic_to_shared(&sck_b[tid >> 1])),
            lane);
        #pragma unroll
        for (int p = 0; p < kPasses1024; ++p) {
            const int idx = p * N_THREADS + tid;
            const int tk  = idx >> 4;
            const int c8  = idx & 15;
            uint4 vk = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tile_n) {
                const uint32_t wk = sh_nv.raw_k[tk * 16 + c8];
                const uint32_t wv = sh_nv.raw_v[tk * 16 + c8];
                uint32_t bk_u32 = 0u, bv_u32 = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const uint32_t ak = sck_addr0 + static_cast<uint32_t>(p * (N_THREADS >> 1));
                const uint32_t av = ak + 512u; // sc_v immediately follows sc_k (512 B)
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(bk_u32) : "r"(ak));
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(bv_u32) : "r"(av));
#else
                bk_u32 = sck_b[idx >> 1];
                bv_u32 = reinterpret_cast<const uint8_t*>(sh_nv.sc_v)[idx >> 1];
#endif
                vk = nvfp4_u32_to_f16x8_scaled(wk, e4m3fn_byte_to_h2_splat(static_cast<uint8_t>(bk_u32)));
                vv = nvfp4_u32_to_f16x8_scaled(wv, e4m3fn_byte_to_h2_splat(static_cast<uint8_t>(bv_u32)));
            }
            const int swz = swz_bf16_128_chunk(tk, c8);
            *reinterpret_cast<uint4*>(&sh.kv.k[tk][swz]) = vk;
            *reinterpret_cast<uint4*>(&sh.kv.v[tk][swz]) = vv;
        }
    };

    // Prefetch first 64-tok tile (K+V) into sh_nv
    issue_nvfp4_kv64(blk_beg);

    const int kv_end_sp = min(blk_end << 2, kv_end_cta);
    for (int tile_blk0 = blk_beg; tile_blk0 < blk_end; tile_blk0 += 16) {
        const int tile_kv0 = tile_blk0 << 2;
        const int tile_n   = min(BKV, kv_end_sp - tile_kv0);

        cp_async_wait_all();
        __syncthreads();

        unpack_nvfp4_kv64(tile_n);
        __syncthreads();

        if (tile_blk0 + 16 < blk_end) {
            issue_nvfp4_kv64(tile_blk0 + 16);
        }

        if (warp_act) {
            const bool all_unmasked = IS_TREE
                ? ((tile_n == BKV) && warp_full && (tile_kv0 + BKV - 1 < anchor_pos))
                : ((tile_n == BKV) && warp_full && (tile_kv0 + BKV - 1 <= q_pos_min_warp));

            #pragma unroll 1
            for (int hk = 0; hk < 2; ++hk) {
                const int row_off = hk * 32;
                uint32_t sh16[4][2] = {};
                #pragma unroll
                for (int kd = 0; kd < 8; ++kd) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t b0, b1;
                        const int r_k = row_off + nt * 8 + rk;
                        const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                            &sh.kv.k[r_k][swz_bf16_128_chunk(r_k, kd * 2 + ck_h)]));
                        ldmatrix_x2(b0, b1, ak);
                        mma_m16n8k16_f16_f16(sh16[nt][0], sh16[nt][1],
                                             qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], b0, b1);
                    }
                }

                float s[4][4];
                float mt_lo = -1e30f, mt_hi = -1e30f;
                if (all_unmasked) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sh16[nt][0]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sh16[nt][1]));
                        s[nt][0] = f0.x; s[nt][1] = f0.y;
                        s[nt][2] = f1.x; s[nt][3] = f1.y;
                        mt_lo = fmaxf(mt_lo, fmaxf(f0.x, f0.y));
                        mt_hi = fmaxf(mt_hi, fmaxf(f1.x, f1.y));
                    }
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sh16[nt][0]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sh16[nt][1]));
                        const int tk0 = row_off + nt * 8 + t4 * 2;
                        const int tk1 = tk0 + 1;
                        const int p0  = tile_kv0 + tk0;
                        const int p1  = tile_kv0 + tk1;
                        bool v0_lo, v1_lo, v0_hi, v1_hi;
                        if constexpr (IS_TREE) {
                            const bool in0   = (tk0 < tile_n);
                            const bool in1   = (tk1 < tile_n);
                            const bool hist0 = (p0 < anchor_pos);
                            const bool hist1 = (p1 < anchor_pos);
                            const uint32_t j0 = static_cast<uint32_t>(p0 - anchor_pos);
                            const uint32_t j1 = static_cast<uint32_t>(p1 - anchor_pos);
                            const uint32_t bit0 = (in0 && !hist0 && j0 < 32u) ? (1u << j0) : 0u;
                            const uint32_t bit1 = (in1 && !hist1 && j1 < 32u) ? (1u << j1) : 0u;
                            v0_lo = in0 && (hist0 || ((q_anc_lo & bit0) != 0u));
                            v1_lo = in1 && (hist1 || ((q_anc_lo & bit1) != 0u));
                            v0_hi = in0 && (hist0 || ((q_anc_hi & bit0) != 0u));
                            v1_hi = in1 && (hist1 || ((q_anc_hi & bit1) != 0u));
                        } else {
                            v0_lo = (tk0 < tile_n) && (p0 <= q_pos_lo);
                            v1_lo = (tk1 < tile_n) && (p1 <= q_pos_lo);
                            v0_hi = (tk0 < tile_n) && (p0 <= q_pos_hi);
                            v1_hi = (tk1 < tile_n) && (p1 <= q_pos_hi);
                        }
                        s[nt][0] = v0_lo ? f0.x : -1e30f;
                        s[nt][1] = v1_lo ? f0.y : -1e30f;
                        s[nt][2] = v0_hi ? f1.x : -1e30f;
                        s[nt][3] = v1_hi ? f1.y : -1e30f;
                        mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                        mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
                    }
                }

                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

                const bool any_lo = (mt_lo > -1e29f);
                const bool any_hi = (mt_hi > -1e29f);
                const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
                const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
                const bool rescale_lo = any_lo && (l_lo > 0.0f) && (mn_lo > m_lo);
                const bool rescale_hi = any_hi && (l_hi > 0.0f) && (mn_hi > m_hi);
                const float al_lo = rescale_lo ? ex2_approx_f32(m_lo - mn_lo) : 1.0f;
                const float al_hi = rescale_hi ? ex2_approx_f32(m_hi - mn_hi) : 1.0f;

                if (rescale_lo || rescale_hi) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                        o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                    }
                }

                float ps_lo = 0.0f, ps_hi = 0.0f;
                uint32_t pa[2][4];
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int n0 = ks * 2, n1 = n0 + 1;
                    const float p00 = (s[n0][0] > -1e29f) ? ex2_approx_f32(s[n0][0] - mn_lo) : 0.0f;
                    const float p01 = (s[n0][1] > -1e29f) ? ex2_approx_f32(s[n0][1] - mn_lo) : 0.0f;
                    const float p10 = (s[n1][0] > -1e29f) ? ex2_approx_f32(s[n1][0] - mn_lo) : 0.0f;
                    const float p11 = (s[n1][1] > -1e29f) ? ex2_approx_f32(s[n1][1] - mn_lo) : 0.0f;
                    ps_lo += (p00 + p01) + (p10 + p11);
                    const float p02 = (s[n0][2] > -1e29f) ? ex2_approx_f32(s[n0][2] - mn_hi) : 0.0f;
                    const float p03 = (s[n0][3] > -1e29f) ? ex2_approx_f32(s[n0][3] - mn_hi) : 0.0f;
                    const float p12 = (s[n1][2] > -1e29f) ? ex2_approx_f32(s[n1][2] - mn_hi) : 0.0f;
                    const float p13 = (s[n1][3] > -1e29f) ? ex2_approx_f32(s[n1][3] - mn_hi) : 0.0f;
                    ps_hi += (p02 + p03) + (p12 + p13);
                    pa[ks][0] = pack_f2_f162_u32(p00, p01);
                    pa[ks][1] = pack_f2_f162_u32(p02, p03);
                    pa[ks][2] = pack_f2_f162_u32(p10, p11);
                    pa[ks][3] = pack_f2_f162_u32(p12, p13);
                }

                // 4-way dt-interleaved 32-tok FP16-accum P@V -> promoted to FP32 every 32 tokens!
                const int r_v0 = row_off + rv;
                const int r_v1 = row_off + 16 + rv;
                #pragma unroll
                for (int dtg = 0; dtg < 4; ++dtg) {
                    const int d0i = dtg * 4;
                    uint32_t dv[4][2] = {};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint32_t vb0, vb1;
                        ldmatrix_x2_trans(vb0, vb1, static_cast<uint32_t>(__cvta_generic_to_shared(
                            &sh.kv.v[r_v0][swz_bf16_128_chunk(r_v0, d0i + u)])));
                        mma_m16n8k16_f16_f16(dv[u][0], dv[u][1],
                                             pa[0][0], pa[0][1], pa[0][2], pa[0][3], vb0, vb1);
                    }
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint32_t vb0, vb1;
                        ldmatrix_x2_trans(vb0, vb1, static_cast<uint32_t>(__cvta_generic_to_shared(
                            &sh.kv.v[r_v1][swz_bf16_128_chunk(r_v1, d0i + u)])));
                        mma_m16n8k16_f16_f16(dv[u][0], dv[u][1],
                                             pa[1][0], pa[1][1], pa[1][2], pa[1][3], vb0, vb1);
                    }
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&dv[u][0]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&dv[u][1]));
                        o[d0i + u][0] += f0.x; o[d0i + u][1] += f0.y;
                        o[d0i + u][2] += f1.x; o[d0i + u][3] += f1.y;
                    }
                }

                ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
                ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
                ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
                ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
                if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
                if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }
            }
        }
    }

    // 3. Epilogue
    __syncthreads();
    if (warp_act) {
        const int d0 = lane * 4;
        if (t4 == 0) {
            if (q_idx_lo < pass_q_end) {
                const int qt = q_idx_lo / gqa;
                const int hq = hkv * gqa + (q_idx_lo - qt * gqa);
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                part_m[sp_idx] = m_lo;
                part_l[sp_idx] = l_lo;
            }
            if (q_idx_hi < pass_q_end) {
                const int qt = q_idx_hi / gqa;
                const int hq = hkv * gqa + (q_idx_hi - qt * gqa);
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                part_m[sp_idx] = m_hi;
                part_l[sp_idx] = l_hi;
            }
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll 1
            for (int grp = 0; grp < 4; ++grp) {
                const int r0 = grp * 2;
                if (g == r0 || g == r0 + 1) {
                    const int slot = g - r0;
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        sh.ep[wp][slot][dt * 8 + t4 * 2 + 0] = (half == 0) ? o[dt][0] : o[dt][2];
                        sh.ep[wp][slot][dt * 8 + t4 * 2 + 1] = (half == 0) ? o[dt][1] : o[dt][3];
                    }
                }
                __syncwarp();
                #pragma unroll
                for (int slot = 0; slot < 2; ++slot) {
                    const int q_idx = q_idx_min + half * 8 + r0 + slot;
                    if (q_idx >= pass_q_end) continue;
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                    *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(
                        sh.ep[wp][slot][d0 + 0], sh.ep[wp][slot][d0 + 1],
                        sh.ep[wp][slot][d0 + 2], sh.ep[wp][slot][d0 + 3]);
                }
                __syncwarp();
            }
        }
    }
    pdl_trigger();
}

template <bool IS_TREE, bool STREAM_KV>
static __global__ __launch_bounds__(256, 1)
void dense_global_m7_bq256_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [T, Hq, 128]
    const uint32_t*      __restrict__ KV_pages_q,    // [P, Hkv, 128, 128] u32
    const float*         __restrict__ KV_pages_sc,   // [P, Hkv, 128, 16] E4M3FN
    const int32_t*       __restrict__ page_table,    // [max_pages]
    const int32_t*       __restrict__ pos_ids,       // [T] (used when !IS_TREE)
    float*               __restrict__ part_m,        // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,        // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,        // [T, Hq, S_SPLITS, 128]
    int T, int Hq, int Hkv, int S_SPLITS, int min_blks_per_split,
    float scale,
    const int32_t*       __restrict__ d_anchor_pos = nullptr,    // [1] when IS_TREE
    const uint32_t*      __restrict__ d_ancestor_mask = nullptr  // [T] when IS_TREE
) {
    constexpr int D         = kHeadDim;
    constexpr int NW        = 8;
    constexpr int BQ        = 256;
    constexpr int BKV       = 64;
    constexpr int N_THREADS = 256;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int qb      = static_cast<int>(blockIdx.x);
    const int sp      = static_cast<int>(blockIdx.y);
    const int hkv     = static_cast<int>(blockIdx.z);
    const int q_base  = qb * BQ;
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int anchor_pos     = IS_TREE ? __ldg(d_anchor_pos) : 0;
    const int q_last         = min(total_q - 1, q_base + BQ - 1);
    const int kv_end_cta     = IS_TREE ? (anchor_pos + T) : (__ldg(pos_ids + (q_last / gqa)) + 1);
    const int cta_blks       = (kv_end_cta + 3) >> 2;
    const int max_causal_len = IS_TREE ? (anchor_pos + T) : (__ldg(pos_ids + T - 1) + 1);
    const int total_blks_all = (max_causal_len + 3) >> 2;
    const int eff_sp         = compute_eff_splits(max_causal_len, S_SPLITS, min_blks_per_split);

    if (sp >= eff_sp || cta_blks <= 0) {
        const int q_idx = q_base + tid;
        if (q_idx < total_q) {
            const int qt = q_idx / gqa;
            const int hq = hkv * gqa + (q_idx - qt * gqa);
            part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    const int n_tiles_all = (total_blks_all + 15) >> 4;
    const int base_t      = n_tiles_all / eff_sp;
    const int rem_t       = n_tiles_all - base_t * eff_sp;
    const int t_beg       = sp * base_t + min(sp, rem_t);
    const int t_end       = t_beg + base_t + ((sp < rem_t) ? 1 : 0);
    const int blk_beg     = t_beg << 4;
    const int blk_end     = min(t_end << 4, cta_blks);
    if (blk_beg >= blk_end) {
        const int q_idx = q_base + tid;
        if (q_idx < total_q) {
            const int qt = q_idx / gqa;
            const int hq = hkv * gqa + (q_idx - qt * gqa);
            part_l[(static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // Static SMEM: 9,216 B (sh_nv) + 32,768 B (sh) + 1,088 B (qmeta) + 2,048 B (m/l) + 1,024 B (qpost) = 46,144 B (45.06 KiB <= 48 KiB!)
    __shared__ struct {
        alignas(16) uint32_t raw_k[1024]; // 4,096 B
        alignas(16) uint32_t raw_v[1024]; // 4,096 B
        alignas(16) uint32_t sc_k[128];   //   512 B
        alignas(16) uint32_t sc_v[128];   //   512 B
    } sh_nv;
    __shared__ union {
        struct {
            alignas(16) __half k[BKV][D]; // 16,384 B
            alignas(16) __half v[BKV][D]; // 16,384 B
        } kv;
        alignas(16) __half q_f16[NW][16][D]; // 32,768 B
        alignas(16) float  ep[NW][2][D];     //  8,192 B
    } sh;
    __shared__ alignas(16) uint32_t sh_qmeta[2][NW][16];
    __shared__ alignas(16) int32_t  sh_qmin[2][NW];
    __shared__ alignas(16) float    sh_m[2][NW][16];
    __shared__ alignas(16) float    sh_l[2][NW][16];
    __shared__ alignas(16) float    sh_qpost[2][NW][16];

    const bool has_qt1      = (q_base + 128 < total_q);
    const float scale_log2e = scale * kLog2e;

    // 1. Prologue: stage pre-scaled Q -> FP16 into qa0[8][4] (and qa1[8][4] if has_qt1)
    uint32_t qa0[8][4];
    uint32_t qa1[8][4];
    {
        const int d0   = lane * 4;
        const int c8   = lane >> 1;
        const int sub  = lane & 1;
        const int rq   = lane & 15;
        const int cq_h = lane >> 4;

        auto stage_q_f16 = [&](int qt_slot, uint32_t (&qa)[8][4]) {
            const int q_tile_base = q_base + qt_slot * 128 + wp * 16;
            for (int r = 0; r < 16; ++r) {
                const int q_idx = q_tile_base + r;
                uint32_t h0 = 0u, h1 = 0u;
                float qpost = 1.0f;
                if (q_idx < total_q) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                        Q + (static_cast<size_t>(qt) * Hq + hq) * D + d0));
                    const auto* qb_p = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                    const float2 f0  = __bfloat1622float2(qb_p[0]);
                    const float2 f1  = __bfloat1622float2(qb_p[1]);
                    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                    qpost = fmaxf(1.0f, amax * (1.0f / 16.0f));
                    const float qpre = scale_log2e / qpost;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm("cvt.rn.satfinite.f16x2.f32 %0, %2, %1;\n" : "=r"(h0) : "f"(f0.x * qpre), "f"(f0.y * qpre));
                    asm("cvt.rn.satfinite.f16x2.f32 %0, %2, %1;\n" : "=r"(h1) : "f"(f1.x * qpre), "f"(f1.y * qpre));
#else
                    const __half2 p0 = __floats2half2_rn(fmaxf(-65504.0f, fminf(65504.0f, f0.x * qpre)),
                                                         fmaxf(-65504.0f, fminf(65504.0f, f0.y * qpre)));
                    const __half2 p1 = __floats2half2_rn(fmaxf(-65504.0f, fminf(65504.0f, f1.x * qpre)),
                                                         fmaxf(-65504.0f, fminf(65504.0f, f1.y * qpre)));
                    h0 = *reinterpret_cast<const uint32_t*>(&p0);
                    h1 = *reinterpret_cast<const uint32_t*>(&p1);
#endif
                }
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sh.q_f16[wp][r][swz_bf16_128_chunk(r, c8)]);
                dst32[sub * 2 + 0] = h0;
                dst32[sub * 2 + 1] = h1;
                if (lane == 0) sh_qpost[qt_slot][wp][r] = qpost;
            }
            __syncwarp();
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.q_f16[wp][rq][swz_bf16_128_chunk(rq, kd * 2 + cq_h)]));
                ldmatrix_x4(qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], aq);
            }
            if (lane < 16) {
                const int q_idx = q_tile_base + lane;
                sh_m[qt_slot][wp][lane] = -1e30f;
                sh_l[qt_slot][wp][lane] = 0.0f;
                if constexpr (IS_TREE) {
                    sh_qmeta[qt_slot][wp][lane] = (q_idx < total_q) ? __ldg(d_ancestor_mask + (q_idx / gqa)) : 0u;
                } else {
                    const int p = (q_idx < total_q) ? __ldg(pos_ids + (q_idx / gqa)) : -1;
                    sh_qmeta[qt_slot][wp][lane] = static_cast<uint32_t>(p);
                    if (lane == 0) {
                        sh_qmin[qt_slot][wp] = (q_tile_base + 15 < total_q) ? p : -1;
                    }
                }
            }
            __syncwarp();
        };

        stage_q_f16(0, qa0);
        if (has_qt1) {
            stage_q_f16(1, qa1);
        }
    }
    __syncthreads();

    float o0[16][4];
    float o1[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o0[dt][0] = 0.0f; o0[dt][1] = 0.0f; o0[dt][2] = 0.0f; o0[dt][3] = 0.0f;
        o1[dt][0] = 0.0f; o1[dt][1] = 0.0f; o1[dt][2] = 0.0f; o1[dt][3] = 0.0f;
    }

    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int rv   = lane & 15;
    const uint32_t* KV_sc_u32 = reinterpret_cast<const uint32_t*>(KV_pages_sc);

    auto issue_nvfp4_kv64 = [&](int tile_blk0) {
        const uint64_t l2_pol  = STREAM_KV ? optc_l2_evict_first_policy() : 0ULL;
        const int page_id      = __ldg(page_table + (tile_blk0 >> 7));
        const int blk_in_page0 = tile_blk0 & 127;
        const size_t base_blk  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page0;
        const int b   = tid >> 4;
        const int u4i = tid & 15;
        uint32_t* kdst = &sh_nv.raw_k[tid * 4];
        uint32_t* vdst = &sh_nv.raw_v[tid * 4];
        const uint32_t sa_rk = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(kdst)), lane);
        const uint32_t sa_rv = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(vdst)), lane);
        if (tile_blk0 + b < blk_end) {
            cp_async_saddr_16<STREAM_KV>(sa_rk, KV_pages_q + (base_blk + b) * 128ULL + u4i * 4, l2_pol);
            cp_async_saddr_16<STREAM_KV>(sa_rv, KV_pages_q + (base_blk + b) * 128ULL + 64ULL + u4i * 4, l2_pol);
        } else {
            *reinterpret_cast<uint4*>(kdst) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(vdst) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (wp == 0) {
            const int sb  = lane >> 1;
            const int sub = lane & 1;
            uint32_t* sk_dst = &sh_nv.sc_k[lane * 4];
            uint32_t* sv_dst = &sh_nv.sc_v[lane * 4];
            const uint32_t sa_sk = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(sk_dst)), lane);
            const uint32_t sa_sv = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(sv_dst)), lane);
            if (tile_blk0 + sb < blk_end) {
                cp_async_saddr_16<STREAM_KV>(sa_sk, KV_sc_u32 + (base_blk + sb) * 16ULL + sub * 4, l2_pol);
                cp_async_saddr_16<STREAM_KV>(sa_sv, KV_sc_u32 + (base_blk + sb) * 16ULL + 8ULL + sub * 4, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(sk_dst) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(sv_dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    auto unpack_nvfp4_kv64 = [&](int tile_n) {
        const uint8_t* sck_b = reinterpret_cast<const uint8_t*>(sh_nv.sc_k);
        const uint32_t sck_addr0 = __shfl_sync(
            0xffffffffu,
            static_cast<uint32_t>(__cvta_generic_to_shared(&sck_b[tid >> 1])),
            lane);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = p * N_THREADS + tid;
            const int tk  = idx >> 4;
            const int c8  = idx & 15;
            uint4 vk = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tile_n) {
                const uint32_t wk = sh_nv.raw_k[tk * 16 + c8];
                const uint32_t wv = sh_nv.raw_v[tk * 16 + c8];
                uint32_t bk_u32 = 0u, bv_u32 = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const uint32_t ak = sck_addr0 + static_cast<uint32_t>(p * 128);
                const uint32_t av = ak + 512u;
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(bk_u32) : "r"(ak));
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(bv_u32) : "r"(av));
#else
                bk_u32 = sck_b[idx >> 1];
                bv_u32 = reinterpret_cast<const uint8_t*>(sh_nv.sc_v)[idx >> 1];
#endif
                vk = nvfp4_u32_to_f16x8_scaled(wk, e4m3fn_byte_to_h2_splat(static_cast<uint8_t>(bk_u32)));
                vv = nvfp4_u32_to_f16x8_scaled(wv, e4m3fn_byte_to_h2_splat(static_cast<uint8_t>(bv_u32)));
            }
            const int swz = swz_bf16_128_chunk(tk, c8);
            *reinterpret_cast<uint4*>(&sh.kv.k[tk][swz]) = vk;
            *reinterpret_cast<uint4*>(&sh.kv.v[tk][swz]) = vv;
        }
    };

    issue_nvfp4_kv64(blk_beg);

    const int kv_end_sp = min(blk_end << 2, kv_end_cta);
    for (int tile_blk0 = blk_beg; tile_blk0 < blk_end; tile_blk0 += 16) {
        const int tile_kv0 = tile_blk0 << 2;
        const int tile_n   = min(BKV, kv_end_sp - tile_kv0);

        cp_async_wait_all();
        __syncthreads();

        unpack_nvfp4_kv64(tile_n);
        __syncthreads();

        if (tile_blk0 + 16 < blk_end) {
            issue_nvfp4_kv64(tile_blk0 + 16);
        }

        auto run_qtile_f16 = [&](int qt_slot, const uint32_t (&qa)[8][4],
                                 float (&o)[16][4]) {
            const float qpost_lo = sh_qpost[qt_slot][wp][g];
            const float qpost_hi = sh_qpost[qt_slot][wp][g + 8];
            const bool all_unmasked = IS_TREE
                ? ((tile_n == BKV) && (tile_kv0 + BKV - 1 < anchor_pos))
                : ((tile_n == BKV) && (tile_kv0 + BKV - 1 <= lds_s32_shfl(&sh_qmin[qt_slot][wp], lane)));

            #pragma unroll 1
            for (int hk = 0; hk < 2; ++hk) {
                const int row_off = hk * 32;
                uint32_t sh16[4][2] = {};
                #pragma unroll
                for (int kd = 0; kd < 8; ++kd) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t b0, b1;
                        const int r_k = row_off + nt * 8 + rk;
                        const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                            &sh.kv.k[r_k][swz_bf16_128_chunk(r_k, kd * 2 + ck_h)]));
                        ldmatrix_x2(b0, b1, ak);
                        mma_m16n8k16_f16_f16(sh16[nt][0], sh16[nt][1],
                                             qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], b0, b1);
                    }
                }

                float s[4][4];
                float mt_lo = -1e30f, mt_hi = -1e30f;
                if (all_unmasked) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sh16[nt][0]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sh16[nt][1]));
                        s[nt][0] = f0.x * qpost_lo; s[nt][1] = f0.y * qpost_lo;
                        s[nt][2] = f1.x * qpost_hi; s[nt][3] = f1.y * qpost_hi;
                        mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                        mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
                    }
                } else {
                    const uint32_t ma = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(&sh_qmeta[qt_slot][wp][g])), lane);
                    uint32_t meta_lo = 0u, meta_hi = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("ld.shared.u32 %0, [%2];\nld.shared.u32 %1, [%2+32];"
                                 : "=r"(meta_lo), "=r"(meta_hi) : "r"(ma));
#else
                    meta_lo = sh_qmeta[qt_slot][wp][g];
                    meta_hi = sh_qmeta[qt_slot][wp][g + 8];
#endif
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sh16[nt][0]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sh16[nt][1]));
                        const int tk0 = row_off + nt * 8 + t4 * 2;
                        const int tk1 = tk0 + 1;
                        const int p0  = tile_kv0 + tk0;
                        const int p1  = tile_kv0 + tk1;
                        bool v0_lo, v1_lo, v0_hi, v1_hi;
                        if constexpr (IS_TREE) {
                            const bool in0   = (tk0 < tile_n);
                            const bool in1   = (tk1 < tile_n);
                            const bool hist0 = (p0 < anchor_pos);
                            const bool hist1 = (p1 < anchor_pos);
                            const uint32_t j0 = static_cast<uint32_t>(p0 - anchor_pos);
                            const uint32_t j1 = static_cast<uint32_t>(p1 - anchor_pos);
                            const uint32_t bit0 = (in0 && !hist0 && j0 < 32u) ? (1u << j0) : 0u;
                            const uint32_t bit1 = (in1 && !hist1 && j1 < 32u) ? (1u << j1) : 0u;
                            v0_lo = in0 && (hist0 || ((meta_lo & bit0) != 0u));
                            v1_lo = in1 && (hist1 || ((meta_lo & bit1) != 0u));
                            v0_hi = in0 && (hist0 || ((meta_hi & bit0) != 0u));
                            v1_hi = in1 && (hist1 || ((meta_hi & bit1) != 0u));
                        } else {
                            const int qpl = static_cast<int>(meta_lo);
                            const int qph = static_cast<int>(meta_hi);
                            v0_lo = (tk0 < tile_n) && (p0 <= qpl);
                            v1_lo = (tk1 < tile_n) && (p1 <= qpl);
                            v0_hi = (tk0 < tile_n) && (p0 <= qph);
                            v1_hi = (tk1 < tile_n) && (p1 <= qph);
                        }
                        s[nt][0] = v0_lo ? (f0.x * qpost_lo) : -1e30f;
                        s[nt][1] = v1_lo ? (f0.y * qpost_lo) : -1e30f;
                        s[nt][2] = v0_hi ? (f1.x * qpost_hi) : -1e30f;
                        s[nt][3] = v1_hi ? (f1.y * qpost_hi) : -1e30f;
                        mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                        mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
                    }
                }
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

                float m_lo = sh_m[qt_slot][wp][g];
                float l_lo = sh_l[qt_slot][wp][g];
                float m_hi = sh_m[qt_slot][wp][g + 8];
                float l_hi = sh_l[qt_slot][wp][g + 8];

                const bool any_lo = (mt_lo > -1e29f);
                const bool any_hi = (mt_hi > -1e29f);
                const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
                const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
                const bool rescale_lo = any_lo && (l_lo > 0.0f) && (mn_lo > m_lo);
                const bool rescale_hi = any_hi && (l_hi > 0.0f) && (mn_hi > m_hi);
                const float al_lo = rescale_lo ? ex2_approx_f32(m_lo - mn_lo) : 1.0f;
                const float al_hi = rescale_hi ? ex2_approx_f32(m_hi - mn_hi) : 1.0f;

                if (rescale_lo || rescale_hi) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                        o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                    }
                }

                float ps_lo = 0.0f, ps_hi = 0.0f;
                uint32_t pa[2][4];
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int n0 = ks * 2, n1 = n0 + 1;
                    const float p00 = (s[n0][0] > -1e29f) ? ex2_approx_f32(s[n0][0] - mn_lo) : 0.0f;
                    const float p01 = (s[n0][1] > -1e29f) ? ex2_approx_f32(s[n0][1] - mn_lo) : 0.0f;
                    const float p10 = (s[n1][0] > -1e29f) ? ex2_approx_f32(s[n1][0] - mn_lo) : 0.0f;
                    const float p11 = (s[n1][1] > -1e29f) ? ex2_approx_f32(s[n1][1] - mn_lo) : 0.0f;
                    ps_lo += (p00 + p01) + (p10 + p11);
                    const float p02 = (s[n0][2] > -1e29f) ? ex2_approx_f32(s[n0][2] - mn_hi) : 0.0f;
                    const float p03 = (s[n0][3] > -1e29f) ? ex2_approx_f32(s[n0][3] - mn_hi) : 0.0f;
                    const float p12 = (s[n1][2] > -1e29f) ? ex2_approx_f32(s[n1][2] - mn_hi) : 0.0f;
                    const float p13 = (s[n1][3] > -1e29f) ? ex2_approx_f32(s[n1][3] - mn_hi) : 0.0f;
                    ps_hi += (p02 + p03) + (p12 + p13);
                    pa[ks][0] = pack_f2_f162_u32(p00, p01);
                    pa[ks][1] = pack_f2_f162_u32(p02, p03);
                    pa[ks][2] = pack_f2_f162_u32(p10, p11);
                    pa[ks][3] = pack_f2_f162_u32(p12, p13);
                }

                // 2-way dt-interleaved 32-tok FP16-accum P@V -> promoted to FP32 every 32 tokens (0 B spills!)
                const int r_v0 = row_off + rv;
                const int r_v1 = row_off + 16 + rv;
                #pragma unroll
                for (int dtg = 0; dtg < 8; ++dtg) {
                    const int d0i = dtg * 2;
                    uint32_t dv00 = 0u, dv01 = 0u, dv10 = 0u, dv11 = 0u;
                    uint32_t vb0, vb1, vb2, vb3;
                    ldmatrix_x2_trans(vb0, vb1, static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.kv.v[r_v0][swz_bf16_128_chunk(r_v0, d0i)])));
                    ldmatrix_x2_trans(vb2, vb3, static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.kv.v[r_v0][swz_bf16_128_chunk(r_v0, d0i + 1)])));
                    mma_m16n8k16_f16_f16(dv00, dv01, pa[0][0], pa[0][1], pa[0][2], pa[0][3], vb0, vb1);
                    mma_m16n8k16_f16_f16(dv10, dv11, pa[0][0], pa[0][1], pa[0][2], pa[0][3], vb2, vb3);
                    ldmatrix_x2_trans(vb0, vb1, static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.kv.v[r_v1][swz_bf16_128_chunk(r_v1, d0i)])));
                    ldmatrix_x2_trans(vb2, vb3, static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.kv.v[r_v1][swz_bf16_128_chunk(r_v1, d0i + 1)])));
                    mma_m16n8k16_f16_f16(dv00, dv01, pa[1][0], pa[1][1], pa[1][2], pa[1][3], vb0, vb1);
                    mma_m16n8k16_f16_f16(dv10, dv11, pa[1][0], pa[1][1], pa[1][2], pa[1][3], vb2, vb3);
                    const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&dv00));
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dv01));
                    const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&dv10));
                    const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&dv11));
                    o[d0i][0]     += f00.x; o[d0i][1]     += f00.y;
                    o[d0i][2]     += f01.x; o[d0i][3]     += f01.y;
                    o[d0i + 1][0] += f10.x; o[d0i + 1][1] += f10.y;
                    o[d0i + 1][2] += f11.x; o[d0i + 1][3] += f11.y;
                }

                ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
                ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
                ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
                ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
                if (t4 == 0) {
                    if (any_lo) { sh_l[qt_slot][wp][g]     = l_lo * al_lo + ps_lo; sh_m[qt_slot][wp][g]     = mn_lo; }
                    if (any_hi) { sh_l[qt_slot][wp][g + 8] = l_hi * al_hi + ps_hi; sh_m[qt_slot][wp][g + 8] = mn_hi; }
                }
                __syncwarp(); // Required before hk=1 reads sh_m/sh_l across t4=1,2,3!
            }
        };

        run_qtile_f16(0, qa0, o0);
        if (has_qt1) {
            run_qtile_f16(1, qa1, o1);
        }
    }

    // 3. Epilogue
    __syncthreads();
    const int d0 = lane * 4;
    auto write_qtile_epilogue = [&](int qt_slot, const float (&o)[16][4]) {
        const int q_tile_base = q_base + qt_slot * 128 + wp * 16;
        if (t4 == 0) {
            const int qi0 = q_tile_base + g;
            const int qi1 = qi0 + 8;
            if (qi0 < total_q) {
                const int qt = qi0 / gqa;
                const int hq = hkv * gqa + (qi0 - qt * gqa);
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                part_m[sp_idx] = sh_m[qt_slot][wp][g];
                part_l[sp_idx] = sh_l[qt_slot][wp][g];
            }
            if (qi1 < total_q) {
                const int qt = qi1 / gqa;
                const int hq = hkv * gqa + (qi1 - qt * gqa);
                const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                part_m[sp_idx] = sh_m[qt_slot][wp][g + 8];
                part_l[sp_idx] = sh_l[qt_slot][wp][g + 8];
            }
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll 1
            for (int grp = 0; grp < 4; ++grp) {
                const int r0 = grp * 2;
                if (g == r0 || g == r0 + 1) {
                    const int slot = g - r0;
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        sh.ep[wp][slot][dt * 8 + t4 * 2 + 0] = (half == 0) ? o[dt][0] : o[dt][2];
                        sh.ep[wp][slot][dt * 8 + t4 * 2 + 1] = (half == 0) ? o[dt][1] : o[dt][3];
                    }
                }
                __syncwarp();
                #pragma unroll
                for (int slot = 0; slot < 2; ++slot) {
                    const int q_idx = q_tile_base + half * 8 + r0 + slot;
                    if (q_idx >= total_q) continue;
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    const size_t sp_idx = (static_cast<size_t>(qt) * Hq + hq) * S_SPLITS + sp;
                    *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(
                        sh.ep[wp][slot][d0 + 0], sh.ep[wp][slot][d0 + 1],
                        sh.ep[wp][slot][d0 + 2], sh.ep[wp][slot][d0 + 3]);
                }
                __syncwarp();
            }
        }
    };

    write_qtile_epilogue(0, o0);
    if (has_qt1) {
        write_qtile_epilogue(1, o1);
    }
    pdl_trigger();
}

template <int NW = 4>
static __global__ __launch_bounds__(NW * 32, 2)
void dense_global_m7_t1_nvfp4_db_kernel(
    const __nv_bfloat16* __restrict__ Q,            // [1, Hq, 128]
    const uint32_t*      __restrict__ KV_pages_q,   // [P, Hkv, 128, 128] u32
    const float*         __restrict__ KV_pages_sc,  // [P, Hkv, 128, 16] E4M3FN
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [1]
    float*               __restrict__ part_m,       // [1, Hq, S_SPLITS]
    float*               __restrict__ part_l,       // [1, Hq, S_SPLITS]
    float*               __restrict__ part_o,       // [1, Hq, S_SPLITS, 128]
    int Hq, int Hkv, int S_SPLITS, int min_blks_per_split, float scale
) {
    constexpr int D = kHeadDim;
    const int sp     = static_cast<int>(blockIdx.x);
    const int gqa    = Hq / Hkv;
    const int q_grps = (gqa + 15) >> 4;
    const int hkv    = static_cast<int>(blockIdx.y) / q_grps;
    const int q_grp  = static_cast<int>(blockIdx.y) - hkv * q_grps;
    if (hkv >= Hkv || sp >= S_SPLITS) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int q_row_base = q_grp * 16;
    const int q_rows_cnt = min(16, gqa - q_row_base);

    const int causal_len = __ldg(pos_ids) + 1;
    const int total_blks = (causal_len + 3) >> 2;
    const int eff_sp     = compute_eff_splits(causal_len, S_SPLITS, min_blks_per_split);

    if (sp >= eff_sp || total_blks <= 0) {
        if (tid < q_rows_cnt) {
            const int hq = hkv * gqa + q_row_base + tid;
            part_l[static_cast<size_t>(hq) * S_SPLITS + sp] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    const int b_chunk = (total_blks + eff_sp - 1) / eff_sp;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);
    const int kv_beg  = blk_beg << 2;
    const int kv_end  = min(blk_end << 2, causal_len);
    if (kv_beg >= kv_end) {
        if (tid < q_rows_cnt) {
            const int hq = hkv * gqa + q_row_base + tid;
            part_l[static_cast<size_t>(hq) * S_SPLITS + sp] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // Total static SMEM: 9,216 (sh_nv) + 4,096 (sh_q) + 32,768 (sh) + 512 (ep_m/l) = 46,592 B (45.5 KiB <= 48 KiB, 2 CTAs/SM!)
    __shared__ struct {
        alignas(16) uint32_t raw[NW][2][256]; // 8,192 B (2 stages x 1 KiB/warp = 4 blks E2M1)
        alignas(16) uint32_t sc[NW][2][32];   // 1,024 B (2 stages x 128 B/warp = 4 blks E4M3FN)
    } sh_nv;
    __shared__ alignas(16) __half sh_q[16][D]; // 4,096 B
    __shared__ union {
        struct {
            alignas(16) __half k[NW][16][D];   // 16,384 B
            alignas(16) __half v[NW][16][D];   // 16,384 B
        } kv;
        alignas(16) float ep_o[NW][16][D];     // 32,768 B
    } sh;
    __shared__ alignas(16) float sh_ep_m[NW][16];
    __shared__ alignas(16) float sh_ep_l[NW][16];

    // 1. Cooperative Q load BF16 -> satfinite FP16 into XOR-swizzled sh_q[16][128]
    {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = wp * 4 + p * 2 + r_hi;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (r < q_rows_cnt) {
                const int hq = hkv * gqa + q_row_base + r;
                const uint4 qbf = __ldg(reinterpret_cast<const uint4*>(Q + static_cast<size_t>(hq) * D + c8 * 8));
                qv = bf16x8_to_f16x8_satf_u4(qbf);
            }
            *reinterpret_cast<uint4*>(&sh_q[r][swz_bf16_128_chunk(r, c8)]) = qv;
        }
    }
    __syncthreads();

    const uint64_t l2_pol   = optc_l2_evict_first_policy();
    const float scale_log2e = scale * kLog2e;
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int rq    = lane & 15;
    const int cq_h  = lane >> 4;
    const int rk    = lane & 7;
    const int ck_h  = (lane >> 3) & 1;
    const int rv    = lane & 15;
    const int ld_c8 = lane & 15;
    const int ld_r  = lane >> 4;

    const uint32_t* KV_sc_u32 = reinterpret_cast<const uint32_t*>(KV_pages_sc);
    const int n_blks_sp  = blk_end - blk_beg;
    const int n_chunks32 = (n_blks_sp + 7) >> 3;
    const bool seq_short = (n_chunks32 <= 4);

    // Pre-materialize per-lane SMEM addresses via identity shuffle -> 0 [R+UR] SASS on sm_120a!
    const uint32_t sa_raw0_p0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(&sh_nv.raw[wp][0][lane * 4])), lane);
    const uint32_t sa_raw0_p1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(&sh_nv.raw[wp][0][(32 + lane) * 4])), lane);
    const uint32_t sa_raw1_p0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(&sh_nv.raw[wp][1][lane * 4])), lane);
    const uint32_t sa_raw1_p1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(&sh_nv.raw[wp][1][(32 + lane) * 4])), lane);
    const uint32_t sa_sc0     = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(&sh_nv.sc[wp][0][(lane & 7) * 4])), lane);
    const uint32_t sa_sc1     = __shfl_sync(0xffffffffu, static_cast<uint32_t>(__cvta_generic_to_shared(&sh_nv.sc[wp][1][(lane & 7) * 4])), lane);

    auto issue_nvfp4_16_buf = [&](int buf, int chunk_blk0, bool is_v) {
        const size_t q_off  = is_v ? 64ULL : 0ULL;
        const size_t sc_off = is_v ? 8ULL  : 0ULL;
        const uint32_t sa0  = (buf == 0) ? sa_raw0_p0 : sa_raw1_p0;
        const uint32_t sa1  = (buf == 0) ? sa_raw0_p1 : sa_raw1_p1;
        const uint32_t sasc = (buf == 0) ? sa_sc0     : sa_sc1;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 32 + lane;
            const int b   = idx >> 4;
            const int u4i = idx & 15;
            const int bi  = chunk_blk0 + b;
            uint32_t* dst = &sh_nv.raw[wp][buf][idx * 4];
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;
                const uint32_t* src = KV_pages_q + blk_idx * 128ULL + q_off + u4i * 4;
                cp_async_saddr_16<true>((p == 0) ? sa0 : sa1, src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 8) {
            const int b   = lane >> 1;
            const int sub = lane & 1;
            const int bi  = chunk_blk0 + b;
            uint32_t* dst = &sh_nv.sc[wp][buf][lane * 4];
            if (bi < blk_end) {
                const int page_id = __ldg(page_table + (bi >> 7));
                const int blk_in_page = bi & 127;
                const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page;
                const uint32_t* src = KV_sc_u32 + blk_idx * 16ULL + sc_off + sub * 4;
                cp_async_saddr_16<true>(sasc, src, l2_pol);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    auto unpack_nvfp4_16_buf = [&](int buf, __half (&dst_mat)[16][D], int valid_n) {
        const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(sh_nv.sc[wp][buf]);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int tk = p * 2 + ld_r;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tk < valid_n) {
                const uint32_t w4  = sh_nv.raw[wp][buf][tk * 16 + ld_c8];
                const uint8_t sc_b = sc_bytes[tk * 8 + (ld_c8 >> 1)];
                val = nvfp4_u32_to_f16x8_scaled(w4, e4m3fn_byte_to_h2_splat(sc_b));
            }
            *reinterpret_cast<uint4*>(&dst_mat[tk][swz_bf16_128_chunk(tk, ld_c8)]) = val;
        }
        __syncwarp();
    };

    const int ci_start = seq_short ? (wp == 0 ? 0 : n_chunks32) : wp;
    const int ci_step  = seq_short ? 1 : NW;

    // Prefetch K0 of first chunk into buf=0 (in_flight = 1)
    if (ci_start < n_chunks32) {
        issue_nvfp4_16_buf(0, blk_beg + ci_start * 8, false);
    }

    for (int ci = ci_start; ci < n_chunks32; ci += ci_step) {
        const int chunk_blk0 = blk_beg + ci * 8;
        const int chunk_kv0  = chunk_blk0 << 2;
        const int tile_n     = min(32, kv_end - chunk_kv0);
        const int n0_valid   = min(16, tile_n);
        const bool has_next  = (ci + ci_step < n_chunks32);

        // K0[ci] is in buf=0 (in_flight = 1 -> wait 0 -> in_flight = 0)
        float s[4][4] = {};
        cp_async_wait_group<0>();
        __syncwarp();

        // Issue V0[ci] into buf=1 (in_flight = 1) while unpacking K0[ci] from buf=0!
        issue_nvfp4_16_buf(1, chunk_blk0, true);
        unpack_nvfp4_16_buf(0, sh.kv.k[wp], n0_valid);

        // Issue K1[ci] into buf=0 (in_flight = 2: [V0, K1]) overlapping Q @ K0^T!
        if (tile_n > 16) {
            issue_nvfp4_16_buf(0, chunk_blk0 + 4, false);
        }

        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[rq][swz_bf16_128_chunk(rq, kd * 2 + cq_h)]));
            ldmatrix_x4(a0, a1, a2, a3, aq);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[wp][r_k][swz_bf16_128_chunk(r_k, kd * 2 + ck_h)]));
                ldmatrix_x2(b0, b1, ak);
                mma_m16n8k16_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        if (tile_n > 16) {
            const int n1_valid = tile_n - 16;
            // Wait V0[ci] (in_flight = 2 -> wait 1 -> in_flight = 1: [K1])
            cp_async_wait_group<1>();
            __syncwarp();
            unpack_nvfp4_16_buf(1, sh.kv.v[wp], n0_valid);

            // Issue V1[ci] into buf=1 (in_flight = 2: [K1, V1]), wait K1[ci] (wait 1 -> in_flight = 1: [V1])
            issue_nvfp4_16_buf(1, chunk_blk0 + 4, true);
            cp_async_wait_group<1>();
            __syncwarp();
            unpack_nvfp4_16_buf(0, sh.kv.k[wp], n1_valid);

            // Prefetch K0[next] into buf=0 (in_flight = 2: [V1, K0_next]) overlapping Q @ K1^T + Softmax + P@V!
            if (has_next) {
                issue_nvfp4_16_buf(0, blk_beg + (ci + ci_step) * 8, false);
            }

            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                uint32_t a0, a1, a2, a3;
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh_q[rq][swz_bf16_128_chunk(rq, kd * 2 + cq_h)]));
                ldmatrix_x4(a0, a1, a2, a3, aq);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t b0, b1;
                    const int r_k = nt * 8 + rk;
                    const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.kv.k[wp][r_k][swz_bf16_128_chunk(r_k, kd * 2 + ck_h)]));
                    ldmatrix_x2(b0, b1, ak);
                    mma_m16n8k16_f16(s[2 + nt][0], s[2 + nt][1], s[2 + nt][2], s[2 + nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
        } else {
            // Tail chunk (<= 16 toks): wait V0[ci] (in_flight = 1 -> wait 0 -> in_flight = 0)
            cp_async_wait_group<0>();
            __syncwarp();
            unpack_nvfp4_16_buf(1, sh.kv.v[wp], n0_valid);
            if (has_next) {
                issue_nvfp4_16_buf(0, blk_beg + (ci + ci_step) * 8, false);
            }
        }

        // Exact 32-token online softmax
        float mt_lo = -1e30f, mt_hi = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tk0 = nt * 8 + t4 * 2;
            const int tk1 = tk0 + 1;
            const bool v0 = (tk0 < tile_n);
            const bool v1 = (tk1 < tile_n);
            s[nt][0] = v0 ? (s[nt][0] * scale_log2e) : -1e30f;
            s[nt][1] = v1 ? (s[nt][1] * scale_log2e) : -1e30f;
            s[nt][2] = v0 ? (s[nt][2] * scale_log2e) : -1e30f;
            s[nt][3] = v1 ? (s[nt][3] * scale_log2e) : -1e30f;
            mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
            mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const bool any_lo = (mt_lo > -1e29f);
        const bool any_hi = (mt_hi > -1e29f);
        const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
        const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
        const float al_lo = (any_lo && l_lo > 0.0f) ? ((mn_lo > m_lo) ? ex2_approx_f32(m_lo - mn_lo) : 1.0f) : 1.0f;
        const float al_hi = (any_hi && l_hi > 0.0f) ? ((mn_hi > m_hi) ? ex2_approx_f32(m_hi - mn_hi) : 1.0f) : 1.0f;

        if ((any_lo && l_lo > 0.0f && mn_lo > m_lo) || (any_hi && l_hi > 0.0f && mn_hi > m_hi)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                o[dt][2] *= al_hi; o[dt][3] *= al_hi;
            }
        }

        float ps_lo = 0.0f, ps_hi = 0.0f;
        uint32_t pa[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int n0 = ks * 2;
            const int n1 = n0 + 1;
            const float p00 = (s[n0][0] > -1e29f) ? ex2_approx_f32(s[n0][0] - mn_lo) : 0.0f;
            const float p01 = (s[n0][1] > -1e29f) ? ex2_approx_f32(s[n0][1] - mn_lo) : 0.0f;
            const float p10 = (s[n1][0] > -1e29f) ? ex2_approx_f32(s[n1][0] - mn_lo) : 0.0f;
            const float p11 = (s[n1][1] > -1e29f) ? ex2_approx_f32(s[n1][1] - mn_lo) : 0.0f;
            ps_lo += (p00 + p01) + (p10 + p11);
            const float p02 = (s[n0][2] > -1e29f) ? ex2_approx_f32(s[n0][2] - mn_hi) : 0.0f;
            const float p03 = (s[n0][3] > -1e29f) ? ex2_approx_f32(s[n0][3] - mn_hi) : 0.0f;
            const float p12 = (s[n1][2] > -1e29f) ? ex2_approx_f32(s[n1][2] - mn_hi) : 0.0f;
            const float p13 = (s[n1][3] > -1e29f) ? ex2_approx_f32(s[n1][3] - mn_hi) : 0.0f;
            ps_hi += (p02 + p03) + (p12 + p13);
            pa[ks][0] = pack_f2_f162_u32(p00, p01);
            pa[ks][1] = pack_f2_f162_u32(p02, p03);
            pa[ks][2] = pack_f2_f162_u32(p10, p11);
            pa[ks][3] = pack_f2_f162_u32(p12, p13);
        }
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
        if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

        // P[0..15] @ V[0..15]
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t vb0, vb1;
            const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.v[wp][rv][swz_bf16_128_chunk(rv, dt)]));
            ldmatrix_x2_trans(vb0, vb1, av);
            mma_m16n8k16_f16(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa[0][0], pa[0][1], pa[0][2], pa[0][3], vb0, vb1);
        }
        if (tile_n > 16) {
            // Wait V1[ci] (keep K0[next] in flight if has_next!)
            if (has_next) {
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncwarp();
            unpack_nvfp4_16_buf(1, sh.kv.k[wp], tile_n - 16);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[wp][rv][swz_bf16_128_chunk(rv, dt)]));
                ldmatrix_x2_trans(vb0, vb1, av);
                mma_m16n8k16_f16(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa[1][0], pa[1][1], pa[1][2], pa[1][3], vb0, vb1);
            }
        }
        __syncwarp();
    }

    // Epilogue: deterministic ascending merge across NW warps
    __syncthreads();
    if (t4 == 0) {
        sh_ep_m[wp][g]     = m_lo;
        sh_ep_l[wp][g]     = l_lo;
        sh_ep_m[wp][g + 8] = m_hi;
        sh_ep_l[wp][g + 8] = l_hi;
    }
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        sh.ep_o[wp][g][dt * 8 + t4 * 2 + 0]     = o[dt][0];
        sh.ep_o[wp][g][dt * 8 + t4 * 2 + 1]     = o[dt][1];
        sh.ep_o[wp][g + 8][dt * 8 + t4 * 2 + 0] = o[dt][2];
        sh.ep_o[wp][g + 8][dt * 8 + t4 * 2 + 1] = o[dt][3];
    }
    __syncthreads();

    const int d0 = lane * 4;
    for (int r = wp; r < q_rows_cnt; r += NW) {
        float mt = -1e30f;
        float lt = 0.0f;
        float ot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float lw = sh_ep_l[w][r];
            if (lw <= 0.0f) continue;
            const float mw = sh_ep_m[w][r];
            const float4 ov = *reinterpret_cast<const float4*>(&sh.ep_o[w][r][d0]);
            const float mn = fmaxf(mt, mw);
            const float al = (lt > 0.0f) ? ex2_approx_f32(mt - mn) : 0.0f;
            const float bt = ex2_approx_f32(mw - mn);
            ot[0] = fmaf(bt, ov.x, ot[0] * al);
            ot[1] = fmaf(bt, ov.y, ot[1] * al);
            ot[2] = fmaf(bt, ov.z, ot[2] * al);
            ot[3] = fmaf(bt, ov.w, ot[3] * al);
            lt = lt * al + lw * bt;
            mt = mn;
        }
        const int hq = hkv * gqa + q_row_base + r;
        const size_t sp_idx = static_cast<size_t>(hq) * S_SPLITS + sp;
        if (lane == 0) {
            part_m[sp_idx] = mt;
            part_l[sp_idx] = lt;
        }
        *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(ot[0], ot[1], ot[2], ot[3]);
    }
    pdl_trigger();
}

// Wave-aligned split selector on RTX 5090 (170 SMs):
//   - Avoids wave-tail penalties (e.g. 172 CTAs = 2 waves at 1 CTA/SM!) AND minimizes part_o traffic!
//   - `slots_per_wave` = 170 * ctas_per_sm (170 for NW=8 1 CTA/SM, 340 for NW=4 2 CTAs/SM).
inline int choose_split_count(int base_ctas, int max_splits, int s_fit, int slots_per_wave) noexcept {
    const int cap = (max_splits < s_fit) ? max_splits : s_fit;
    if (cap <= 1 || base_ctas <= 0) return (cap < 1) ? 0 : 1;
    // Try fitting strictly in 1 full wave (floor) first; if efficiency < 85%, allow 2 full waves (floor)!
    int s1 = slots_per_wave / base_ctas;
    if (s1 > cap) s1 = cap;
    if (s1 >= 1 && (s1 * base_ctas * 100) >= (slots_per_wave * 85)) {
        return s1;
    }
    int s2 = (slots_per_wave * 2) / base_ctas;
    if (s2 > cap) s2 = cap;
    if (s2 < 1) s2 = 1;
    if (s1 >= 1) {
        // Pick whichever of s1 (1 wave) or s2 (<= 2 waves) gives higher wave efficiency
        const int w1 = (s1 * base_ctas + slots_per_wave - 1) / slots_per_wave;
        const int w2 = (s2 * base_ctas + slots_per_wave - 1) / slots_per_wave;
        const double e1 = static_cast<double>(s1 * base_ctas) / static_cast<double>(w1 * slots_per_wave);
        const double e2 = static_cast<double>(s2 * base_ctas) / static_cast<double>(w2 * slots_per_wave);
        return (e2 > e1 + 0.05) ? s2 : s1;
    }
    return s2;
}

template <int KV_MODE>
inline bool launch_decode_impl(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const __nv_bfloat16* K_pages_bf16,
    const __nv_bfloat16* V_pages_bf16,
    const uint32_t*      KV_pages_q,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       pos_ids,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream,
    int gate_row_stride
) noexcept {
    if (!optc_use_muse_global_m3()) return false;
    if (T <= 0 || T > 16 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0) return false;
    if (!Q || !page_table || !pos_ids || !Out) return false;
    if constexpr (KV_MODE == kKvModeBf16) {
        if (!K_pages_bf16 || !V_pages_bf16) return false;
    } else {
        if (!KV_pages_q || !KV_pages_sc) return false;
    }
    if (!m3_scratch || max_splits <= 0) return false;

    const int s_fit = max_splits_fitting_scratch(T, Hq, m3_scratch_bytes);
    if (s_fit < 1) return false;

    const int gqa = Hq / Hkv;
    const int g_stride = (gate_row_stride > 0) ? gate_row_stride : (Hq * kHeadDim);
    const bool use_pdl = optc_muse_global_m3_pdl();
    constexpr bool kInvH128 = (KV_MODE == kKvModeK4V4);

    if (T == 1) {
        const int q_grps = (gqa + 15) >> 4;
        const int base_ctas = Hkv * q_grps;
        const int S = choose_split_count(base_ctas, max_splits, s_fit, 340);
        // Min 32 blocks (128 tokens = 4 warps x 32 toks) per split for K8V8/K4V4, 16 blocks (64 toks) for BF16
        const int min_blks = (KV_MODE == kKvModeBf16) ? 16 : 32;
        const ScratchViews sv = bind_scratch(m3_scratch, 1, Hq, S);
        // Producer split kernels do NOT set PDL secondary-launch attribute (no pdl_wait on prep);
        // they call pdl_trigger() at completion so the dependent reduce_gate (with PDL attr) overlaps safely!
        if constexpr (KV_MODE == kKvModeBf16) {
            dense_global_m3_t1_bf16_kernel<4><<<dim3(S, base_ctas, 1), dim3(128), 0, stream>>>(
                Q, K_pages_bf16, V_pages_bf16, page_table, pos_ids,
                sv.part_m, sv.part_l, sv.part_o, Hq, Hkv, S, min_blks, scale);
        } else if constexpr (KV_MODE == kKvModeNvfp4) {
            if (optc_muse_m7_glob_v2() || optc_use_muse_m7_glob_bq256()) {
                dense_global_m7_t1_nvfp4_db_kernel<4><<<dim3(S, base_ctas, 1), dim3(128), 0, stream>>>(
                    Q, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                    sv.part_m, sv.part_l, sv.part_o, Hq, Hkv, S, min_blks, scale);
            } else {
                dense_global_m3_t1_nvfp4_kernel<4><<<dim3(S, base_ctas, 1), dim3(128), 0, stream>>>(
                    Q, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                    sv.part_m, sv.part_l, sv.part_o, Hq, Hkv, S, min_blks, scale);
            }
        } else {
            dense_global_m3_t1_i8_kernel<KV_MODE, 4><<<dim3(S, base_ctas, 1), dim3(128), 0, stream>>>(
                Q, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                sv.part_m, sv.part_l, sv.part_o, Hq, Hkv, S, min_blks, scale);
        }
        launch_reduce_gate<kInvH128>(sv, pos_ids, Gate, Out, 1, Hq, S, min_blks, g_stride, use_pdl, stream, optc_muse_m7_glob_v2());
        return true;
    }

    // T = 2..16 Split-KV
    const int total_q = T * gqa;
    const int min_blks = 16; // 1 BKV=64 tile per split minimum
    const bool use_m7_v2    = optc_muse_m7_glob_v2();
    const bool use_m7_bq256 = optc_use_muse_m7_glob_bq256();
    if constexpr (KV_MODE == kKvModeBf16) {
        const int q_blks = (total_q + 63) / 64;
        const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 340);
        const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
        dense_global_m3_bf16_kernel<4, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
            Q, nullptr, K_pages_bf16, V_pages_bf16, page_table, pos_ids,
            nullptr, sv.part_m, sv.part_l, sv.part_o,
            T, Hq, Hkv, S, min_blks, g_stride, scale);
        launch_reduce_gate<false>(sv, pos_ids, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, use_m7_v2);
    } else if constexpr (KV_MODE == kKvModeNvfp4) {
        if (use_m7_v2) {
            if (total_q <= 64) {
                const int q_blks = (total_q + 63) / 64;
                const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 340);
                const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
                dense_global_m7_nvfp4_v2_kernel<4, false, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
                    Q, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                    sv.part_m, sv.part_l, sv.part_o,
                    T, Hq, Hkv, S, min_blks, scale);
                launch_reduce_gate<false>(sv, pos_ids, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, true);
            } else {
                const int q_blks = (total_q + 127) / 128;
                const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 170);
                const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
                if (q_blks == 1) {
                    dense_global_m7_nvfp4_v2_kernel<8, false, true><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                        Q, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                        sv.part_m, sv.part_l, sv.part_o,
                        T, Hq, Hkv, S, min_blks, scale);
                } else {
                    dense_global_m7_nvfp4_v2_kernel<8, false, false><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                        Q, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                        sv.part_m, sv.part_l, sv.part_o,
                        T, Hq, Hkv, S, min_blks, scale);
                }
                launch_reduce_gate<false>(sv, pos_ids, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, true);
            }
        } else if (use_m7_bq256) {
            const int q_blks = (total_q + 255) / 256;
            const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 170);
            const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
            if (q_blks == 1) {
                dense_global_m7_bq256_nvfp4_kernel<false, true><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                    Q, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                    sv.part_m, sv.part_l, sv.part_o,
                    T, Hq, Hkv, S, min_blks, scale);
            } else {
                dense_global_m7_bq256_nvfp4_kernel<false, false><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                    Q, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                    sv.part_m, sv.part_l, sv.part_o,
                    T, Hq, Hkv, S, min_blks, scale);
            }
            launch_reduce_gate<false>(sv, pos_ids, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, false);
        } else {
            const int q_blks = (total_q + 63) / 64;
            const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 340);
            const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
            dense_global_m3_nvfp4_kernel<4, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
                Q, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                nullptr, sv.part_m, sv.part_l, sv.part_o,
                T, Hq, Hkv, S, min_blks, g_stride, scale);
            launch_reduce_gate<false>(sv, pos_ids, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, false);
        }
    } else if (total_q <= 64) {
        const int q_blks = (total_q + 63) / 64;
        const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 340);
        const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
        if (use_m7_v2) {
            dense_global_m7_i8_v2_kernel<KV_MODE, 4, false, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
                Q, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                sv.part_m, sv.part_l, sv.part_o,
                T, Hq, Hkv, S, min_blks, scale);
        } else {
            dense_global_m3_i8_kernel<KV_MODE, 4, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
                Q, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                nullptr, sv.part_m, sv.part_l, sv.part_o,
                T, Hq, Hkv, S, min_blks, g_stride, scale);
        }
        launch_reduce_gate<kInvH128>(sv, pos_ids, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, use_m7_v2);
    } else if (use_m7_v2) {
        const int q_blks = (total_q + 127) / 128;
        const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 170);
        const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
        if (q_blks == 1) {
            dense_global_m7_i8_v2_kernel<KV_MODE, 8, false, true><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                Q, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                sv.part_m, sv.part_l, sv.part_o,
                T, Hq, Hkv, S, min_blks, scale);
        } else {
            dense_global_m7_i8_v2_kernel<KV_MODE, 8, false, false><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                Q, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                sv.part_m, sv.part_l, sv.part_o,
                T, Hq, Hkv, S, min_blks, scale);
        }
        launch_reduce_gate<kInvH128>(sv, pos_ids, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, true);
    } else {
        const int q_blks = (total_q + 127) / 128;
        const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 170);
        const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
        dense_global_m3_i8_kernel<KV_MODE, 8, true><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
            Q, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids,
            nullptr, sv.part_m, sv.part_l, sv.part_o,
            T, Hq, Hkv, S, min_blks, g_stride, scale);
        launch_reduce_gate<kInvH128>(sv, pos_ids, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, false);
    }
    return true;
}

template <int KV_MODE>
inline bool launch_decode_tree_impl(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const __nv_bfloat16* K_pages_bf16,
    const __nv_bfloat16* V_pages_bf16,
    const uint32_t*      KV_pages_q,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       d_anchor_pos,
    const uint32_t*      d_ancestor_mask,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream,
    int gate_row_stride
) noexcept {
    if (!optc_use_muse_global_m3()) return false;
    if (T <= 0 || T > 32 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0) return false;
    if (!Q || !page_table || !d_anchor_pos || !d_ancestor_mask || !Out) return false;
    if constexpr (KV_MODE == kKvModeBf16) {
        if (!K_pages_bf16 || !V_pages_bf16) return false;
    } else {
        if (!KV_pages_q || !KV_pages_sc) return false;
    }
    if (!m3_scratch || max_splits <= 0) return false;

    const int s_fit = max_splits_fitting_scratch(T, Hq, m3_scratch_bytes);
    if (s_fit < 1) return false;

    const int gqa = Hq / Hkv;
    const int total_q = T * gqa;
    const int g_stride = (gate_row_stride > 0) ? gate_row_stride : (Hq * kHeadDim);
    const bool use_pdl = optc_muse_global_m3_pdl();
    constexpr bool kInvH128 = (KV_MODE == kKvModeK4V4);
    const int min_blks = 16; // 1 BKV=64 tile per split minimum

    const bool use_m7_v2    = optc_muse_m7_glob_v2();
    const bool use_m7_bq256 = optc_use_muse_m7_glob_bq256();
    if constexpr (KV_MODE == kKvModeBf16) {
        const int q_blks = (total_q + 63) / 64;
        const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 340);
        const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
        dense_global_m3_bf16_kernel<4, true, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
            Q, nullptr, K_pages_bf16, V_pages_bf16, page_table, nullptr,
            nullptr, sv.part_m, sv.part_l, sv.part_o,
            T, Hq, Hkv, S, min_blks, g_stride, scale, d_anchor_pos, d_ancestor_mask);
        launch_reduce_gate<false, true>(sv, d_anchor_pos, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, use_m7_v2);
    } else if constexpr (KV_MODE == kKvModeNvfp4) {
        if (use_m7_v2) {
            if (total_q <= 64) {
                const int q_blks = (total_q + 63) / 64;
                const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 340);
                const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
                dense_global_m7_nvfp4_v2_kernel<4, true, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
                    Q, KV_pages_q, KV_pages_sc, page_table, nullptr,
                    sv.part_m, sv.part_l, sv.part_o,
                    T, Hq, Hkv, S, min_blks, scale, d_anchor_pos, d_ancestor_mask);
                launch_reduce_gate<false, true>(sv, d_anchor_pos, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, true);
            } else {
                const int q_blks = (total_q + 127) / 128;
                const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 170);
                const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
                if (q_blks == 1) {
                    dense_global_m7_nvfp4_v2_kernel<8, true, true><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                        Q, KV_pages_q, KV_pages_sc, page_table, nullptr,
                        sv.part_m, sv.part_l, sv.part_o,
                        T, Hq, Hkv, S, min_blks, scale, d_anchor_pos, d_ancestor_mask);
                } else {
                    dense_global_m7_nvfp4_v2_kernel<8, true, false><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                        Q, KV_pages_q, KV_pages_sc, page_table, nullptr,
                        sv.part_m, sv.part_l, sv.part_o,
                        T, Hq, Hkv, S, min_blks, scale, d_anchor_pos, d_ancestor_mask);
                }
                launch_reduce_gate<false, true>(sv, d_anchor_pos, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, true);
            }
        } else if (use_m7_bq256) {
            const int q_blks = (total_q + 255) / 256;
            const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 170);
            const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
            if (q_blks == 1) {
                dense_global_m7_bq256_nvfp4_kernel<true, true><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                    Q, KV_pages_q, KV_pages_sc, page_table, nullptr,
                    sv.part_m, sv.part_l, sv.part_o,
                    T, Hq, Hkv, S, min_blks, scale, d_anchor_pos, d_ancestor_mask);
            } else {
                dense_global_m7_bq256_nvfp4_kernel<true, false><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                    Q, KV_pages_q, KV_pages_sc, page_table, nullptr,
                    sv.part_m, sv.part_l, sv.part_o,
                    T, Hq, Hkv, S, min_blks, scale, d_anchor_pos, d_ancestor_mask);
            }
            launch_reduce_gate<false, true>(sv, d_anchor_pos, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, false);
        } else {
            const int q_blks = (total_q + 63) / 64;
            const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 340);
            const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
            dense_global_m3_nvfp4_kernel<4, true, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
                Q, nullptr, KV_pages_q, KV_pages_sc, page_table, nullptr,
                nullptr, sv.part_m, sv.part_l, sv.part_o,
                T, Hq, Hkv, S, min_blks, g_stride, scale, d_anchor_pos, d_ancestor_mask);
            launch_reduce_gate<false, true>(sv, d_anchor_pos, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, false);
        }
    } else if (total_q <= 64) {
        const int q_blks = (total_q + 63) / 64;
        const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 340);
        const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
        if (use_m7_v2) {
            dense_global_m7_i8_v2_kernel<KV_MODE, 4, true, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
                Q, KV_pages_q, KV_pages_sc, page_table, nullptr,
                sv.part_m, sv.part_l, sv.part_o,
                T, Hq, Hkv, S, min_blks, scale, d_anchor_pos, d_ancestor_mask);
        } else {
            dense_global_m3_i8_kernel<KV_MODE, 4, true, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
                Q, nullptr, KV_pages_q, KV_pages_sc, page_table, nullptr,
                nullptr, sv.part_m, sv.part_l, sv.part_o,
                T, Hq, Hkv, S, min_blks, g_stride, scale, d_anchor_pos, d_ancestor_mask);
        }
        launch_reduce_gate<kInvH128, true>(sv, d_anchor_pos, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, use_m7_v2);
    } else if (use_m7_v2) {
        const int q_blks = (total_q + 127) / 128;
        const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 170);
        const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
        if (q_blks == 1) {
            dense_global_m7_i8_v2_kernel<KV_MODE, 8, true, true><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                Q, KV_pages_q, KV_pages_sc, page_table, nullptr,
                sv.part_m, sv.part_l, sv.part_o,
                T, Hq, Hkv, S, min_blks, scale, d_anchor_pos, d_ancestor_mask);
        } else {
            dense_global_m7_i8_v2_kernel<KV_MODE, 8, true, false><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                Q, KV_pages_q, KV_pages_sc, page_table, nullptr,
                sv.part_m, sv.part_l, sv.part_o,
                T, Hq, Hkv, S, min_blks, scale, d_anchor_pos, d_ancestor_mask);
        }
        launch_reduce_gate<kInvH128, true>(sv, d_anchor_pos, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, true);
    } else {
        const int q_blks = (total_q + 127) / 128;
        const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, 170);
        const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
        dense_global_m3_i8_kernel<KV_MODE, 8, true, true><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
            Q, nullptr, KV_pages_q, KV_pages_sc, page_table, nullptr,
            nullptr, sv.part_m, sv.part_l, sv.part_o,
            T, Hq, Hkv, S, min_blks, g_stride, scale, d_anchor_pos, d_ancestor_mask);
        launch_reduce_gate<kInvH128, true>(sv, d_anchor_pos, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream, false);
    }
    return true;
}

template <int KV_MODE>
inline bool launch_prefill_impl(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const __nv_bfloat16* K_pages_bf16,
    const __nv_bfloat16* V_pages_bf16,
    const uint32_t*      KV_pages_q,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       pos_ids,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream,
    int gate_row_stride
) noexcept {
    if (!optc_use_muse_global_prefill_m3()) return false;
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0) return false;
    if (!Q || !page_table || !pos_ids || !Out) return false;
    if constexpr (KV_MODE == kKvModeBf16) {
        if (!K_pages_bf16 || !V_pages_bf16) return false;
    } else {
        if (!KV_pages_q || !KV_pages_sc) return false;
    }

    const int gqa      = Hq / Hkv;
    const int total_q  = T * gqa;
    const int g_stride = (gate_row_stride > 0) ? gate_row_stride : (Hq * kHeadDim);
    const bool use_pdl = optc_muse_global_m3_pdl();
    constexpr bool kInvH128 = (KV_MODE == kKvModeK4V4);

    // Suffix prefill Split-KV path (T <= 256, saturates 170 SMs when causal_len is large,
    // and auto-shrinks eff_sp -> 1 on short causal_len with zero host sync!)
    if (T <= 256 && m3_scratch != nullptr && max_splits > 1) {
        const int s_fit = max_splits_fitting_scratch(T, Hq, m3_scratch_bytes);
        if (s_fit >= 2) {
            const int min_blks = 64; // Split only when causal_len > 256 tokens
            const bool use_m4_split = optc_use_muse_global_prefill_m4() && (total_q > 64);
            if constexpr (KV_MODE == kKvModeBf16) {
                const int q_blks = use_m4_split ? ((total_q + 127) / 128) : ((total_q + 63) / 64);
                const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, use_m4_split ? 170 : 340);
                if (S >= 2) {
                    const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
                    if (use_m4_split) {
                        dense_global_prefill_m4_bf16_kernel<8, true><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                            Q, nullptr, K_pages_bf16, V_pages_bf16, page_table, pos_ids,
                            nullptr, sv.part_m, sv.part_l, sv.part_o,
                            T, Hq, Hkv, S, min_blks, g_stride, scale);
                    } else {
                        dense_global_m3_bf16_kernel<4, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
                            Q, nullptr, K_pages_bf16, V_pages_bf16, page_table, pos_ids,
                            nullptr, sv.part_m, sv.part_l, sv.part_o,
                            T, Hq, Hkv, S, min_blks, g_stride, scale);
                    }
                    launch_reduce_gate<false>(sv, pos_ids, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream);
                    return true;
                }
            } else if constexpr (KV_MODE == kKvModeNvfp4) {
                const int q_blks = use_m4_split ? ((total_q + 127) / 128) : ((total_q + 63) / 64);
                const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, use_m4_split ? 170 : 340);
                if (S >= 2) {
                    const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
                    if (use_m4_split) {
                        dense_global_prefill_m4_nvfp4_kernel<8, true><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                            Q, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                            nullptr, sv.part_m, sv.part_l, sv.part_o,
                            T, Hq, Hkv, S, min_blks, g_stride, scale);
                    } else {
                        dense_global_m3_nvfp4_kernel<4, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
                            Q, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                            nullptr, sv.part_m, sv.part_l, sv.part_o,
                            T, Hq, Hkv, S, min_blks, g_stride, scale);
                    }
                    launch_reduce_gate<false>(sv, pos_ids, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream);
                    return true;
                }
            } else {
                const bool use_nw4 = (total_q <= 64);
                const int q_blks = use_nw4 ? ((total_q + 63) / 64) : ((total_q + 127) / 128);
                const int S = choose_split_count(q_blks * Hkv, max_splits, s_fit, use_nw4 ? 340 : 170);
                if (S >= 2) {
                    const ScratchViews sv = bind_scratch(m3_scratch, T, Hq, S);
                    if (use_nw4) {
                        dense_global_m3_i8_kernel<KV_MODE, 4, true><<<dim3(q_blks, S, Hkv), dim3(128), 0, stream>>>(
                            Q, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                            nullptr, sv.part_m, sv.part_l, sv.part_o,
                            T, Hq, Hkv, S, min_blks, g_stride, scale);
                    } else if (use_m4_split) {
                        dense_global_prefill_m4_i8_kernel<KV_MODE, 8, true><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                            Q, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                            nullptr, sv.part_m, sv.part_l, sv.part_o,
                            T, Hq, Hkv, S, min_blks, g_stride, scale);
                    } else {
                        dense_global_m3_i8_kernel<KV_MODE, 8, true><<<dim3(q_blks, S, Hkv), dim3(256), 0, stream>>>(
                            Q, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                            nullptr, sv.part_m, sv.part_l, sv.part_o,
                            T, Hq, Hkv, S, min_blks, g_stride, scale);
                    }
                    launch_reduce_gate<kInvH128>(sv, pos_ids, Gate, Out, T, Hq, S, min_blks, g_stride, use_pdl, stream);
                    return true;
                }
            }
        }
    }

    // Direct non-split prefill path (T > 256 cold 64K/120K prefill, or scratch-free fallback)
    if (optc_use_muse_global_prefill_m4()) {
        // Full-8-Warp Wave-Optimal Decomposition on RTX 5090 (170 SMs, NW=8 = 2 warps/sub-partition):
        //   Every phase keeps ALL 170 SMs at FULL 8 warps/SM (2 warps/sub-partition for 100% IMMA/BF16
        //   latency hiding!) with ZERO Wave-2 tail:
        //     - Phase 1 (`T_p1` = multiple of `max_x_1wave * 128 / gqa`, e.g. `680` toks @ T=1024):
        //       Direct 1-wave `170` CTAs, `NW=8`, `64K` KV/CTA, ZERO scratch!
        //     - Phase 2 (`T_p2` = `336` toks @ T=1024):
        //       M4 2-stage Split-KV `S=2`, `42 * 2 * 2 = 168` CTAs, FULL `NW=8` warps/SM, `32K` KV/CTA!
        //     - Phase 3 (`T_tail` = `8` toks @ T=1024):
        //       Split-KV across all `170` SMs (`~50 us`)!
        const int n_qwarps     = (total_q + 15) >> 4;
        const int q_blks_1pass = (n_qwarps + 7) >> 3;
        const int max_x_1wave  = (170 >= Hkv) ? (170 / Hkv) : 1;
        const int grid_x_nw8   = (q_blks_1pass <= max_x_1wave) ? q_blks_1pass : max_x_1wave;

        auto launch_m4_direct_nw8 = [&](const __nv_bfloat16* q_p, const __nv_bfloat16* g_p,
                                        const int32_t* pos_p, __nv_bfloat16* out_p, int t_len, int gx) {
            if constexpr (KV_MODE == kKvModeBf16) {
                dense_global_prefill_m4_bf16_kernel<8, false><<<dim3(gx, Hkv, 1), 256, 0, stream>>>(
                    q_p, g_p, K_pages_bf16, V_pages_bf16, page_table, pos_p,
                    out_p, nullptr, nullptr, nullptr, t_len, Hq, Hkv, 1, 1, g_stride, scale);
            } else if constexpr (KV_MODE == kKvModeNvfp4) {
                dense_global_prefill_m4_nvfp4_kernel<8, false><<<dim3(gx, Hkv, 1), 256, 0, stream>>>(
                    q_p, g_p, KV_pages_q, KV_pages_sc, page_table, pos_p,
                    out_p, nullptr, nullptr, nullptr, t_len, Hq, Hkv, 1, 1, g_stride, scale);
            } else {
                dense_global_prefill_m4_i8_kernel<KV_MODE, 8, false><<<dim3(gx, Hkv, 1), 256, 0, stream>>>(
                    q_p, g_p, KV_pages_q, KV_pages_sc, page_table, pos_p,
                    out_p, nullptr, nullptr, nullptr, t_len, Hq, Hkv, 1, 1, g_stride, scale);
            }
        };

        auto launch_m4_split_slice = [&](const __nv_bfloat16* q_p, const __nv_bfloat16* g_p,
                                         const int32_t* pos_p, __nv_bfloat16* out_p,
                                         int t_len, int S_t, int min_blks_t) {
            const int tq = t_len * gqa;
            const ScratchViews sv = bind_scratch(m3_scratch, t_len, Hq, S_t);
            if (tq <= 64) {
                const int qb_t = (tq + 63) / 64;
                if constexpr (KV_MODE == kKvModeBf16) {
                    dense_global_m3_bf16_kernel<4, true><<<dim3(qb_t, S_t, Hkv), dim3(128), 0, stream>>>(
                        q_p, nullptr, K_pages_bf16, V_pages_bf16, page_table, pos_p,
                        nullptr, sv.part_m, sv.part_l, sv.part_o,
                        t_len, Hq, Hkv, S_t, min_blks_t, g_stride, scale);
                } else if constexpr (KV_MODE == kKvModeNvfp4) {
                    dense_global_m3_nvfp4_kernel<4, true><<<dim3(qb_t, S_t, Hkv), dim3(128), 0, stream>>>(
                        q_p, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_p,
                        nullptr, sv.part_m, sv.part_l, sv.part_o,
                        t_len, Hq, Hkv, S_t, min_blks_t, g_stride, scale);
                } else {
                    dense_global_m3_i8_kernel<KV_MODE, 4, true><<<dim3(qb_t, S_t, Hkv), dim3(128), 0, stream>>>(
                        q_p, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_p,
                        nullptr, sv.part_m, sv.part_l, sv.part_o,
                        t_len, Hq, Hkv, S_t, min_blks_t, g_stride, scale);
                }
            } else {
                const int qb_t = (tq + 127) / 128;
                if constexpr (KV_MODE == kKvModeBf16) {
                    dense_global_prefill_m4_bf16_kernel<8, true><<<dim3(qb_t, S_t, Hkv), dim3(256), 0, stream>>>(
                        q_p, nullptr, K_pages_bf16, V_pages_bf16, page_table, pos_p,
                        nullptr, sv.part_m, sv.part_l, sv.part_o,
                        t_len, Hq, Hkv, S_t, min_blks_t, g_stride, scale);
                } else if constexpr (KV_MODE == kKvModeNvfp4) {
                    dense_global_prefill_m4_nvfp4_kernel<8, true><<<dim3(qb_t, S_t, Hkv), dim3(256), 0, stream>>>(
                        q_p, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_p,
                        nullptr, sv.part_m, sv.part_l, sv.part_o,
                        t_len, Hq, Hkv, S_t, min_blks_t, g_stride, scale);
                } else {
                    dense_global_prefill_m4_i8_kernel<KV_MODE, 8, true><<<dim3(qb_t, S_t, Hkv), dim3(256), 0, stream>>>(
                        q_p, nullptr, KV_pages_q, KV_pages_sc, page_table, pos_p,
                        nullptr, sv.part_m, sv.part_l, sv.part_o,
                        t_len, Hq, Hkv, S_t, min_blks_t, g_stride, scale);
                }
            }
            launch_reduce_gate<kInvH128>(sv, pos_p, g_p, out_p, t_len, Hq, S_t, min_blks_t, g_stride, use_pdl, stream);
        };

        if (total_q > 64 && q_blks_1pass > max_x_1wave && m3_scratch != nullptr && max_splits >= 2) {
            const int q_wave1 = max_x_1wave * 128;
            if ((q_wave1 % gqa) == 0) {
                const int t_wave1 = q_wave1 / gqa;
                const int T_p1    = (T / t_wave1) * t_wave1;
                const int T_rem   = T - T_p1;
                if (T_p1 > 0 && T_rem > 0) {
                    const int max_x_s2 = max_x_1wave / 2; // 42 -> 42*2*2 = 168 CTAs!
                    const int t_s2     = (max_x_s2 > 0 && ((max_x_s2 * 128) % gqa) == 0)
                                         ? ((max_x_s2 * 128) / gqa) : 0;
                    if (t_s2 > 0 && T_rem >= t_s2) {
                        const int T_p2   = t_s2;
                        const int T_tail = T_rem - T_p2;
                        const int s_fit2 = max_splits_fitting_scratch(T_p2, Hq, m3_scratch_bytes);
                        const int s_fitt = (T_tail > 0) ? max_splits_fitting_scratch(T_tail, Hq, m3_scratch_bytes) : 2;
                        if (s_fit2 >= 2 && s_fitt >= 2) {
                            // Phase 1: Full-8-warp direct wave(s) (`T_p1 = 680`)
                            launch_m4_direct_nw8(Q, Gate, pos_ids, Out, T_p1, max_x_1wave);
                            // Phase 2: Full-8-warp S=2 Split-KV wave (`T_p2 = 336`, `168` CTAs!)
                            const __nv_bfloat16* Q2   = Q + static_cast<size_t>(T_p1) * Hq * kHeadDim;
                            const __nv_bfloat16* G2   = (Gate != nullptr) ? (Gate + static_cast<size_t>(T_p1) * g_stride) : nullptr;
                            const int32_t*       P2   = pos_ids + T_p1;
                            __nv_bfloat16*       Out2 = Out + static_cast<size_t>(T_p1) * Hq * kHeadDim;
                            launch_m4_split_slice(Q2, G2, P2, Out2, T_p2, 2, 64);
                            // Phase 3: Tiny straggler tail (`T_tail = 8`, Split-KV across 170 SMs!)
                            if (T_tail > 0) {
                                const int off3 = T_p1 + T_p2;
                                const __nv_bfloat16* Q3   = Q + static_cast<size_t>(off3) * Hq * kHeadDim;
                                const __nv_bfloat16* G3   = (Gate != nullptr) ? (Gate + static_cast<size_t>(off3) * g_stride) : nullptr;
                                const int32_t*       P3   = pos_ids + off3;
                                __nv_bfloat16*       Out3 = Out + static_cast<size_t>(off3) * Hq * kHeadDim;
                                const int tq3 = T_tail * gqa;
                                const int qb3 = (tq3 <= 64) ? ((tq3 + 63) / 64) : ((tq3 + 127) / 128);
                                const int S3  = choose_split_count(qb3 * Hkv, max_splits, s_fitt, (tq3 <= 64) ? 340 : 170);
                                launch_m4_split_slice(Q3, G3, P3, Out3, T_tail, S3, 16);
                            }
                            return true;
                        }
                    } else {
                        // T_rem < t_s2 (e.g. T=800 -> T_p1=680, T_rem=120): Phase 1 direct + Phase 2 Split-KV!
                        const int s_fitr = max_splits_fitting_scratch(T_rem, Hq, m3_scratch_bytes);
                        if (s_fitr >= 2) {
                            launch_m4_direct_nw8(Q, Gate, pos_ids, Out, T_p1, max_x_1wave);
                            const __nv_bfloat16* Q2   = Q + static_cast<size_t>(T_p1) * Hq * kHeadDim;
                            const __nv_bfloat16* G2   = (Gate != nullptr) ? (Gate + static_cast<size_t>(T_p1) * g_stride) : nullptr;
                            const int32_t*       P2   = pos_ids + T_p1;
                            __nv_bfloat16*       Out2 = Out + static_cast<size_t>(T_p1) * Hq * kHeadDim;
                            const int tq2 = T_rem * gqa;
                            const int qb2 = (tq2 <= 64) ? ((tq2 + 63) / 64) : ((tq2 + 127) / 128);
                            const int S2  = choose_split_count(qb2 * Hkv, max_splits, s_fitr, (tq2 <= 64) ? 340 : 170);
                            if (S2 >= 2) {
                                launch_m4_split_slice(Q2, G2, P2, Out2, T_rem, S2, 32);
                                return true;
                            }
                        }
                    }
                }
            }
        }

        if constexpr (KV_MODE == kKvModeBf16) {
            if (total_q <= 64) {
                const int q_blks = (total_q + 63) / 64;
                dense_global_prefill_m4_bf16_kernel<4, false><<<dim3(q_blks, Hkv, 1), 128, 0, stream>>>(
                    Q, Gate, K_pages_bf16, V_pages_bf16, page_table, pos_ids,
                    Out, nullptr, nullptr, nullptr, T, Hq, Hkv, 1, 1, g_stride, scale);
            } else {
                launch_m4_direct_nw8(Q, Gate, pos_ids, Out, T, grid_x_nw8);
            }
        } else if constexpr (KV_MODE == kKvModeNvfp4) {
            if (total_q <= 64) {
                const int q_blks = (total_q + 63) / 64;
                dense_global_prefill_m4_nvfp4_kernel<4, false><<<dim3(q_blks, Hkv, 1), 128, 0, stream>>>(
                    Q, Gate, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                    Out, nullptr, nullptr, nullptr, T, Hq, Hkv, 1, 1, g_stride, scale);
            } else {
                launch_m4_direct_nw8(Q, Gate, pos_ids, Out, T, grid_x_nw8);
            }
        } else if (total_q <= 64) {
            const int q_blks = (total_q + 63) / 64;
            dense_global_prefill_m4_i8_kernel<KV_MODE, 4, false><<<dim3(q_blks, Hkv, 1), 128, 0, stream>>>(
                Q, Gate, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                Out, nullptr, nullptr, nullptr, T, Hq, Hkv, 1, 1, g_stride, scale);
        } else {
            launch_m4_direct_nw8(Q, Gate, pos_ids, Out, T, grid_x_nw8);
        }
        return true;
    }

    if constexpr (KV_MODE == kKvModeBf16) {
        const int q_blks = (total_q + 63) / 64;
        dense_global_m3_bf16_kernel<4, false><<<dim3(q_blks, Hkv, 1), 128, 0, stream>>>(
            Q, Gate, K_pages_bf16, V_pages_bf16, page_table, pos_ids,
            Out, nullptr, nullptr, nullptr,
            T, Hq, Hkv, 1, 1, g_stride, scale);
    } else if constexpr (KV_MODE == kKvModeNvfp4) {
        const int q_blks = (total_q + 63) / 64;
        dense_global_m3_nvfp4_kernel<4, false><<<dim3(q_blks, Hkv, 1), 128, 0, stream>>>(
            Q, Gate, KV_pages_q, KV_pages_sc, page_table, pos_ids,
            Out, nullptr, nullptr, nullptr,
            T, Hq, Hkv, 1, 1, g_stride, scale);
    } else if (total_q <= 64) {
        const int q_blks = (total_q + 63) / 64;
        dense_global_m3_i8_kernel<KV_MODE, 4, false><<<dim3(q_blks, Hkv, 1), 128, 0, stream>>>(
            Q, Gate, KV_pages_q, KV_pages_sc, page_table, pos_ids,
            Out, nullptr, nullptr, nullptr,
            T, Hq, Hkv, 1, 1, g_stride, scale);
    } else {
        const int q_blks = (total_q + 127) / 128;
        dense_global_m3_i8_kernel<KV_MODE, 8, false><<<dim3(q_blks, Hkv, 1), 256, 0, stream>>>(
            Q, Gate, KV_pages_q, KV_pages_sc, page_table, pos_ids,
            Out, nullptr, nullptr, nullptr,
            T, Hq, Hkv, 1, 1, g_stride, scale);
    }
    return true;
}

} // namespace dense_global_m3_detail

// ============================================================================
// Public Wave M3 Global Attention API
// ============================================================================
inline size_t dense_global_m3_scratch_bytes(int max_T, int Hq, int max_splits) noexcept {
    if (max_T <= 0 || Hq <= 0 || max_splits <= 0) return 0ULL;
    const size_t eff_t   = static_cast<size_t>((max_T > 256) ? 256 : max_T);
    const size_t eff_sp  = static_cast<size_t>((max_splits > 256) ? 256 : max_splits);
    const size_t prod    = eff_t * eff_sp;
    const size_t min_ts  = (eff_t * 4ULL > 2048ULL) ? (eff_t * 4ULL) : 2048ULL;
    const size_t cap_ts  = (eff_sp > min_ts) ? eff_sp : min_ts;
    const size_t max_ts  = (prod < cap_ts) ? prod : cap_ts;
    return dense_global_m3_detail::scratch_bytes_for_ts(max_ts, Hq);
}

inline bool launch_dense_global_decode_m3_k8v8(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const uint32_t*      KV_pages_k8v8,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       pos_ids,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) noexcept {
    return dense_global_m3_detail::launch_decode_impl<dense_global_m3_detail::kKvModeK8V8>(
        Q, Gate, nullptr, nullptr, KV_pages_k8v8, KV_pages_sc,
        page_table, pos_ids, Out, T, Hq, Hkv, scale,
        max_splits, m3_scratch, m3_scratch_bytes, stream, gate_row_stride);
}

inline bool launch_dense_global_decode_m3_k4v4(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const uint32_t*      KV_pages_k4v4,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       pos_ids,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) noexcept {
    return dense_global_m3_detail::launch_decode_impl<dense_global_m3_detail::kKvModeK4V4>(
        Q, Gate, nullptr, nullptr, KV_pages_k4v4, KV_pages_sc,
        page_table, pos_ids, Out, T, Hq, Hkv, scale,
        max_splits, m3_scratch, m3_scratch_bytes, stream, gate_row_stride);
}

inline bool launch_dense_global_decode_m3_nvfp4(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const uint32_t*      KV_pages_nvfp4,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       pos_ids,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) noexcept {
    return dense_global_m3_detail::launch_decode_impl<dense_global_m3_detail::kKvModeNvfp4>(
        Q, Gate, nullptr, nullptr, KV_pages_nvfp4, KV_pages_sc,
        page_table, pos_ids, Out, T, Hq, Hkv, scale,
        max_splits, m3_scratch, m3_scratch_bytes, stream, gate_row_stride);
}

inline bool launch_dense_global_decode_m3_bf16(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const __nv_bfloat16* K_pages_bf16,
    const __nv_bfloat16* V_pages_bf16,
    const int32_t*       page_table,
    const int32_t*       pos_ids,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) noexcept {
    return dense_global_m3_detail::launch_decode_impl<dense_global_m3_detail::kKvModeBf16>(
        Q, Gate, K_pages_bf16, V_pages_bf16, nullptr, nullptr,
        page_table, pos_ids, Out, T, Hq, Hkv, scale,
        max_splits, m3_scratch, m3_scratch_bytes, stream, gate_row_stride);
}

inline bool launch_dense_global_prefill_m3_k8v8(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const uint32_t*      KV_pages_k8v8,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       pos_ids,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) noexcept {
    return dense_global_m3_detail::launch_prefill_impl<dense_global_m3_detail::kKvModeK8V8>(
        Q, Gate, nullptr, nullptr, KV_pages_k8v8, KV_pages_sc,
        page_table, pos_ids, Out, T, Hq, Hkv, scale,
        max_splits, m3_scratch, m3_scratch_bytes, stream, gate_row_stride);
}

inline bool launch_dense_global_prefill_m3_k4v4(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const uint32_t*      KV_pages_k4v4,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       pos_ids,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) noexcept {
    return dense_global_m3_detail::launch_prefill_impl<dense_global_m3_detail::kKvModeK4V4>(
        Q, Gate, nullptr, nullptr, KV_pages_k4v4, KV_pages_sc,
        page_table, pos_ids, Out, T, Hq, Hkv, scale,
        max_splits, m3_scratch, m3_scratch_bytes, stream, gate_row_stride);
}

inline bool launch_dense_global_prefill_m3_nvfp4(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const uint32_t*      KV_pages_nvfp4,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       pos_ids,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) noexcept {
    return dense_global_m3_detail::launch_prefill_impl<dense_global_m3_detail::kKvModeNvfp4>(
        Q, Gate, nullptr, nullptr, KV_pages_nvfp4, KV_pages_sc,
        page_table, pos_ids, Out, T, Hq, Hkv, scale,
        max_splits, m3_scratch, m3_scratch_bytes, stream, gate_row_stride);
}

inline bool launch_dense_global_prefill_m3_bf16(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const __nv_bfloat16* K_pages_bf16,
    const __nv_bfloat16* V_pages_bf16,
    const int32_t*       page_table,
    const int32_t*       pos_ids,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) noexcept {
    return dense_global_m3_detail::launch_prefill_impl<dense_global_m3_detail::kKvModeBf16>(
        Q, Gate, K_pages_bf16, V_pages_bf16, nullptr, nullptr,
        page_table, pos_ids, Out, T, Hq, Hkv, scale,
        max_splits, m3_scratch, m3_scratch_bytes, stream, gate_row_stride);
}

// ============================================================================
// Public Wave M5 Global Tree-Decode Attention & 1-Launch 13L Compaction API
// ============================================================================
inline bool launch_dense_global_decode_tree_m3_k8v8(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const uint32_t*      KV_pages_k8v8,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       d_anchor_pos,
    const uint32_t*      d_ancestor_mask,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) noexcept {
    return dense_global_m3_detail::launch_decode_tree_impl<dense_global_m3_detail::kKvModeK8V8>(
        Q, Gate, nullptr, nullptr, KV_pages_k8v8, KV_pages_sc,
        page_table, d_anchor_pos, d_ancestor_mask, Out, T, Hq, Hkv, scale,
        max_splits, m3_scratch, m3_scratch_bytes, stream, gate_row_stride);
}

inline bool launch_dense_global_decode_tree_m3_k4v4(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const uint32_t*      KV_pages_k4v4,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       d_anchor_pos,
    const uint32_t*      d_ancestor_mask,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) noexcept {
    return dense_global_m3_detail::launch_decode_tree_impl<dense_global_m3_detail::kKvModeK4V4>(
        Q, Gate, nullptr, nullptr, KV_pages_k4v4, KV_pages_sc,
        page_table, d_anchor_pos, d_ancestor_mask, Out, T, Hq, Hkv, scale,
        max_splits, m3_scratch, m3_scratch_bytes, stream, gate_row_stride);
}

inline bool launch_dense_global_decode_tree_m3_nvfp4(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const uint32_t*      KV_pages_nvfp4,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       d_anchor_pos,
    const uint32_t*      d_ancestor_mask,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) noexcept {
    return dense_global_m3_detail::launch_decode_tree_impl<dense_global_m3_detail::kKvModeNvfp4>(
        Q, Gate, nullptr, nullptr, KV_pages_nvfp4, KV_pages_sc,
        page_table, d_anchor_pos, d_ancestor_mask, Out, T, Hq, Hkv, scale,
        max_splits, m3_scratch, m3_scratch_bytes, stream, gate_row_stride);
}

inline bool launch_dense_global_decode_tree_m3_bf16(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const __nv_bfloat16* K_pages_bf16,
    const __nv_bfloat16* V_pages_bf16,
    const int32_t*       page_table,
    const int32_t*       d_anchor_pos,
    const uint32_t*      d_ancestor_mask,
    __nv_bfloat16*       Out,
    int T, int Hq, int Hkv, float scale,
    int max_splits,
    void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) noexcept {
    return dense_global_m3_detail::launch_decode_tree_impl<dense_global_m3_detail::kKvModeBf16>(
        Q, Gate, K_pages_bf16, V_pages_bf16, nullptr, nullptr,
        page_table, d_anchor_pos, d_ancestor_mask, Out, T, Hq, Hkv, scale,
        max_splits, m3_scratch, m3_scratch_bytes, stream, gate_row_stride);
}

inline void launch_dense_global_compact_tree_all_layers(
    __nv_bfloat16* const* K_pages_bf16_ptrs, // [n_global_layers] device ptrs (kv_mode == 0)
    __nv_bfloat16* const* V_pages_bf16_ptrs, // [n_global_layers] device ptrs (kv_mode == 0)
    uint32_t* const*      KV_pages_q_ptrs,   // [n_global_layers] device ptrs (kv_mode == 1 or 2)
    float* const*         KV_pages_sc_ptrs,  // [n_global_layers] device ptrs (kv_mode == 1 or 2)
    const int32_t*        page_table,        // [max_pages] device logical->physical page map
    const int32_t*        d_anchor_pos,      // optional [1] device pre-commit anchor_pos P
    const int32_t*        d_n_commit,        // optional [1] device n_commit in [0..32]
    const int32_t*        d_win_path,        // [n_commit] device win_path[k] >= k
    int n_global_layers,
    int Hkv,
    int kv_mode,                             // 0 = BF16, 1 = K8V8, 2 = K4V4
    cudaStream_t stream = nullptr,
    int host_anchor_pos = 0,
    int host_n_commit = 0
) noexcept {
    if (n_global_layers <= 0 || Hkv <= 0 || !page_table || !d_win_path) return;
    const bool use_pdl = optc_muse_global_m3_pdl();
    const dim3 grid(static_cast<unsigned int>(n_global_layers), static_cast<unsigned int>(Hkv), 1u);
    const dim3 block(256u, 1u, 1u);
    if (kv_mode == dense_global_m3_detail::kKvModeBf16) {
        if (!K_pages_bf16_ptrs || !V_pages_bf16_ptrs) return;
        dense_global_m3_detail::launch_with_optional_pdl(
            use_pdl, grid, block, 0, stream,
            dense_global_m3_detail::dense_global_compact_tree_all_layers_kernel<dense_global_m3_detail::kKvModeBf16>,
            K_pages_bf16_ptrs, V_pages_bf16_ptrs, nullptr, nullptr,
            page_table, d_anchor_pos, d_n_commit, d_win_path,
            n_global_layers, Hkv, host_anchor_pos, host_n_commit);
    } else if (kv_mode == dense_global_m3_detail::kKvModeK8V8) {
        if (!KV_pages_q_ptrs || !KV_pages_sc_ptrs) return;
        dense_global_m3_detail::launch_with_optional_pdl(
            use_pdl, grid, block, 0, stream,
            dense_global_m3_detail::dense_global_compact_tree_all_layers_kernel<dense_global_m3_detail::kKvModeK8V8>,
            nullptr, nullptr, KV_pages_q_ptrs, KV_pages_sc_ptrs,
            page_table, d_anchor_pos, d_n_commit, d_win_path,
            n_global_layers, Hkv, host_anchor_pos, host_n_commit);
    } else if (kv_mode == dense_global_m3_detail::kKvModeK4V4) {
        if (!KV_pages_q_ptrs || !KV_pages_sc_ptrs) return;
        dense_global_m3_detail::launch_with_optional_pdl(
            use_pdl, grid, block, 0, stream,
            dense_global_m3_detail::dense_global_compact_tree_all_layers_kernel<dense_global_m3_detail::kKvModeK4V4>,
            nullptr, nullptr, KV_pages_q_ptrs, KV_pages_sc_ptrs,
            page_table, d_anchor_pos, d_n_commit, d_win_path,
            n_global_layers, Hkv, host_anchor_pos, host_n_commit);
    } else if (kv_mode == dense_global_m3_detail::kKvModeNvfp4) {
        if (!KV_pages_q_ptrs || !KV_pages_sc_ptrs) return;
        dense_global_m3_detail::launch_with_optional_pdl(
            use_pdl, grid, block, 0, stream,
            dense_global_m3_detail::dense_global_compact_tree_all_layers_kernel<dense_global_m3_detail::kKvModeNvfp4>,
            nullptr, nullptr, KV_pages_q_ptrs, KV_pages_sc_ptrs,
            page_table, d_anchor_pos, d_n_commit, d_win_path,
            n_global_layers, Hkv, host_anchor_pos, host_n_commit);
    }
}

} // namespace optc::kernels
