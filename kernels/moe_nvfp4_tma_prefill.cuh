#pragma once
// Track A Rank 3 (A1 Remainder): Blackwell `sm_120a` Warp-Specialized 3D TMA Grouped MoE Prefill
// (`kernels/moe_nvfp4_tma_prefill.cuh`)
//
// Ports Wave M6 2D/3D TMA warp-specialized pipeline (`BM=128 x BN=128 x BK=128`, 3 data stages + 2 32B scale stages)
// to Qwen4 1-Term Grouped MoE Prefill (`MOE_GU` + `MOE_DOWN`), with:
//   - Single 3D `CUtensorMap` per weight bank (`Wg_q4/Wu_q4/Wd_q4` & `Wg_s1/Wu_s1/Wd_s1`) covering ALL E experts
//     and ALL `H_STRIPE=256` output stripes with ZERO per-expert descriptor updates!
//   - By-value `thread_local` `CUtensorMap` cache + dynamic `cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled")`
//     (ZERO static `nvcuda.dll` import — Windows binary stays strictly `WS2_32.dll + KERNEL32.dll` ONLY!).
//   - `MOE_GU`: Hybrid Warp-Specialized `384T` (128T Producer `setmaxnreg 56`: Warp 0 issues 3D TMA for Wg/Wu + scales;
//     all 128 producer threads issue `cp.async.cg.16.L2::256B` + `cp.async.ca.8` gather of L2-resident `X` arriving via
//     4-warp `mbar_a_full`; 256T Consumer `setmaxnreg 224`: zero global loads in K-loop, 0-ULP exact SwiGLU + NVFP4!).
//     Dynamic SMEM = `93,312 B` (`<= 101,376 B`).
//   - `MOE_DOWN`: Pure 2D (`M_q4_hi/M_s1_hi`) + 3D (`Wd_q4/Wd_s1`) TMA `384T`, deterministic `H_STRIPE=256` `OutSlots`
//     & coalesced `atomicAdd` epilogue. Dynamic SMEM = `65,664 B` (`<= 101,376 B`).
//   - Independently gated by `OPTC_MOE_TMA_GU_1T` and `OPTC_MOE_TMA_DOWN_1T`.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cmath>

namespace optc::kernels {

// Must match `MoeTcTile` in `kernels/moe_nvfp4_tc_prefill.cuh` identically (verified by static_assert in caller TU).
#ifndef OPTC_MOE_TC_TILE_DEFINED
#define OPTC_MOE_TC_TILE_DEFINED
struct MoeTcTile {
    int32_t u;
    int32_t m_start;
    int32_t m_count;
};
#endif

namespace moe_tma_detail {

// ============================================================================
// Dynamic CUDA Driver API Resolver (ZERO static nvcuda.dll import!)
// ============================================================================
using PfnCuTensorMapEncodeTiled = CUresult (CUDAAPI *)(
    CUtensorMap* tensorMap,
    CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank,
    void* globalAddress,
    const cuuint64_t* globalDim,
    const cuuint64_t* globalStrides,
    const cuuint32_t* boxDim,
    const cuuint32_t* elementStrides,
    CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion,
    CUtensorMapFloatOOBfill oobFill);

inline PfnCuTensorMapEncodeTiled resolve_tma_encode_tiled() noexcept {
    static const PfnCuTensorMapEncodeTiled fn = []() -> PfnCuTensorMapEncodeTiled {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12050)
        void* raw_ptr = nullptr;
        cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
        const cudaError_t err = cudaGetDriverEntryPointByVersion(
            "cuTensorMapEncodeTiled", &raw_ptr, 12000u, cudaEnableDefault, &status);
        if (err == cudaSuccess && status == cudaDriverEntryPointSuccess && raw_ptr != nullptr) {
            return reinterpret_cast<PfnCuTensorMapEncodeTiled>(raw_ptr);
        }
#endif
        return nullptr;
    }();
    return fn;
}

inline bool device_supports_tma_sm120(int* out_dev = nullptr) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
    if (out_dev != nullptr) *out_dev = dev;
    if (dev < 64) {
        static std::atomic<uint64_t> probed_mask{0ULL};
        static std::atomic<uint64_t> ok_mask{0ULL};
        const uint64_t bit = 1ULL << static_cast<unsigned>(dev);
        if ((probed_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
            return (ok_mask.load(std::memory_order_acquire) & bit) != 0ULL;
        }
        int maj = 0;
        const bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (maj >= 12);
        if (ok) ok_mask.fetch_or(bit, std::memory_order_release);
        probed_mask.fetch_or(bit, std::memory_order_release);
        return ok;
    }
    int maj = 0;
    return (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (maj >= 12);
}

inline bool encode_tma_2d_u8(
    CUtensorMap& out_map,
    const void* global_ptr,
    uint64_t cols_bytes,
    uint64_t rows,
    uint32_t box_cols_bytes,
    uint32_t box_rows,
    CUtensorMapSwizzle swizzle
) noexcept {
    const auto encode_fn = resolve_tma_encode_tiled();
    if (encode_fn == nullptr || global_ptr == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(global_ptr) & 15u) != 0u) return false;
    if (cols_bytes == 0ULL || rows == 0ULL || (cols_bytes & 15ULL) != 0ULL) return false;

    const cuuint64_t global_dim[2]     = {static_cast<cuuint64_t>(cols_bytes), static_cast<cuuint64_t>(rows)};
    const cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(cols_bytes)};
    const cuuint32_t box_dim[2]        = {static_cast<cuuint32_t>(box_cols_bytes), static_cast<cuuint32_t>(box_rows)};
    const cuuint32_t elem_strides[2]   = {1u, 1u};

    const CUresult rc = encode_fn(
        &out_map,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2u,
        const_cast<void*>(global_ptr),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return rc == CUDA_SUCCESS;
}

inline bool encode_tma_3d_u8(
    CUtensorMap& out_map,
    const void* global_ptr,
    uint64_t dim0_bytes,
    uint64_t dim1_rows,
    uint64_t dim2_experts,
    uint32_t box0_bytes,
    uint32_t box1_rows,
    CUtensorMapSwizzle swizzle
) noexcept {
    const auto encode_fn = resolve_tma_encode_tiled();
    if (encode_fn == nullptr || global_ptr == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(global_ptr) & 15u) != 0u) return false;
    if (dim0_bytes == 0ULL || dim1_rows == 0ULL || dim2_experts == 0ULL) return false;
    if ((dim0_bytes & 15ULL) != 0ULL) return false;
    const uint64_t expert_stride = dim1_rows * dim0_bytes;
    if ((expert_stride & 15ULL) != 0ULL) return false;

    const cuuint64_t global_dim[3]     = {
        static_cast<cuuint64_t>(dim0_bytes),
        static_cast<cuuint64_t>(dim1_rows),
        static_cast<cuuint64_t>(dim2_experts)};
    const cuuint64_t global_strides[2] = {
        static_cast<cuuint64_t>(dim0_bytes),
        static_cast<cuuint64_t>(expert_stride)};
    const cuuint32_t box_dim[3]        = {
        static_cast<cuuint32_t>(box0_bytes),
        static_cast<cuuint32_t>(box1_rows),
        1u};
    const cuuint32_t elem_strides[3]   = {1u, 1u, 1u};

    const CUresult rc = encode_fn(
        &out_map,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        3u,
        const_cast<void*>(global_ptr),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return rc == CUDA_SUCCESS;
}

// Thread-local by-value CUtensorMap cache (zero heap allocs, 100% CUDA-Graph & multi-thread safe!)
struct TmaMapCacheKey {
    const void* ptr       = nullptr;
    uint64_t    dim0      = 0;
    uint64_t    dim1      = 0;
    uint64_t    dim2      = 0; // 0 => 2D, >0 => 3D
    uint32_t    box0      = 0;
    uint32_t    box1      = 0;
    uint32_t    swizzle   = 0;
    int32_t     device_id = 0;

    bool operator==(const TmaMapCacheKey& o) const noexcept {
        return ptr == o.ptr && dim0 == o.dim0 && dim1 == o.dim1 && dim2 == o.dim2
            && box0 == o.box0 && box1 == o.box1 && swizzle == o.swizzle && device_id == o.device_id;
    }
};

struct TmaMapCacheEntry {
    TmaMapCacheKey key{};
    bool           valid = false; // placed before 64B-aligned CUtensorMap to eliminate trailing 63B padding
    CUtensorMap    map{};
};

// Wave Z8-P1 Runtime Feature Switch (`OPTC_QWEN4_Z8_TMA_CACHE`, default ON=1, kill-switch =0, CUDA-Graph safe):
// Per-device thread-local 4-way 256-set (1,024-entry) LRU 3D & 2-way 128-set (256-entry) LRU 2D `CUtensorMap`
// caches (eliminates open-addressing probe chains & Poisson 3+ conflict thrashing on 240+ 3D expert descriptors!).
inline bool& optc_qwen4_z8_tma_cache_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_QWEN4_Z8_TMA_CACHE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
        if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return true;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N')) return true;
        return true;
    }();
    return enabled;
}
inline bool optc_qwen4_z8_tma_cache() noexcept { return optc_qwen4_z8_tma_cache_state(); }
inline void optc_set_qwen4_z8_tma_cache(bool en) noexcept { optc_qwen4_z8_tma_cache_state() = en; }

struct TmaMapCacheSet2Way {
    TmaMapCacheEntry ways[2]{};
    uint8_t          lru = 0;
};

struct TmaMapCacheSet4Way {
    TmaMapCacheEntry ways[4]{};
    uint32_t         touch[4]{};
    uint32_t         clock = 0;
};

inline bool get_cached_tma_3d_z8(
    CUtensorMap& out_map,
    int32_t device_id,
    const void* ptr,
    uint64_t dim0, uint64_t dim1, uint64_t dim2,
    uint32_t box0, uint32_t box1,
    CUtensorMapSwizzle swizzle
) noexcept {
    constexpr size_t kSets = 256; // 1,024 entries (4-way LRU, zero 3+ conflict thrash on 240+ banks)
    thread_local std::array<TmaMapCacheSet4Way, kSets> sets{};
    const TmaMapCacheKey key{ptr, dim0, dim1, dim2, box0, box1, static_cast<uint32_t>(swizzle), device_id};
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    uint64_t h = static_cast<uint64_t>(p >> 4) ^ (dim1 * 0x9E3779B97F4A7C15ULL) ^
                 (dim0 * 0xBF58476D1CE4E5B9ULL) ^ (dim2 * 0x94D049BB133111EBULL) ^
                 (static_cast<uint64_t>(box0) * 0x2545F4914F6CDD1DULL) ^
                 (static_cast<uint64_t>(box1) << 1) ^ static_cast<uint64_t>(swizzle) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(device_id)) * 0x517CC1B727220A95ULL);
    h ^= (h >> 27);
    auto& set = sets[h & (kSets - 1)];
    for (int w = 0; w < 4; ++w) {
        if (set.ways[w].valid && set.ways[w].key == key) {
            set.touch[w] = ++set.clock;
            out_map = set.ways[w].map;
            return true;
        }
    }
    if (!encode_tma_3d_u8(out_map, ptr, dim0, dim1, dim2, box0, box1, swizzle)) return false;
    int vic = 0;
    for (int w = 0; w < 4; ++w) {
        if (!set.ways[w].valid) { vic = w; break; }
        if (set.touch[w] < set.touch[vic]) vic = w;
    }
    set.ways[vic].key   = key;
    set.ways[vic].map   = out_map;
    set.ways[vic].valid = true;
    set.touch[vic]      = ++set.clock;
    return true;
}

inline bool get_cached_tma_2d_z8(
    CUtensorMap& out_map,
    int32_t device_id,
    const void* ptr,
    uint64_t dim0, uint64_t dim1,
    uint32_t box0, uint32_t box1,
    CUtensorMapSwizzle swizzle
) noexcept {
    constexpr size_t kSets = 128; // 256 entries (2-way LRU, compact TLS footprint)
    thread_local std::array<TmaMapCacheSet2Way, kSets> sets{};
    const TmaMapCacheKey key{ptr, dim0, dim1, 0ULL, box0, box1, static_cast<uint32_t>(swizzle), device_id};
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    uint64_t h = static_cast<uint64_t>(p >> 4) ^ (dim1 * 0x9E3779B97F4A7C15ULL) ^
                 (dim0 * 0xBF58476D1CE4E5B9ULL) ^
                 (static_cast<uint64_t>(box0) * 0x2545F4914F6CDD1DULL) ^
                 (static_cast<uint64_t>(box1) << 1) ^ static_cast<uint64_t>(swizzle) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(device_id)) * 0x94D049BB133111EBULL);
    h ^= (h >> 27);
    auto& set = sets[h & (kSets - 1)];
    for (int w = 0; w < 2; ++w) {
        if (set.ways[w].valid && set.ways[w].key == key) {
            set.lru = static_cast<uint8_t>(w ^ 1);
            out_map = set.ways[w].map;
            return true;
        }
    }
    if (!encode_tma_2d_u8(out_map, ptr, dim0, dim1, box0, box1, swizzle)) return false;
    const int vic = set.ways[0].valid ? (set.ways[1].valid ? static_cast<int>(set.lru) : 1) : 0;
    set.ways[vic].key   = key;
    set.ways[vic].map   = out_map;
    set.ways[vic].valid = true;
    set.lru             = static_cast<uint8_t>(vic ^ 1);
    return true;
}

inline bool get_cached_tma_3d(
    CUtensorMap& out_map,
    int32_t device_id,
    const void* ptr,
    uint64_t dim0, uint64_t dim1, uint64_t dim2,
    uint32_t box0, uint32_t box1,
    CUtensorMapSwizzle swizzle
) noexcept {
    if (optc_qwen4_z8_tma_cache()) {
        return get_cached_tma_3d_z8(out_map, device_id, ptr, dim0, dim1, dim2, box0, box1, swizzle);
    }
    constexpr size_t kCap = 512; // 40L * 6 banks = 240 weight descriptors -> 100% cache hit after layer 0!
    thread_local std::array<TmaMapCacheEntry, kCap> cache{};
    const TmaMapCacheKey key{ptr, dim0, dim1, dim2, box0, box1, static_cast<uint32_t>(swizzle), device_id};
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const size_t h = ((p >> 8) ^ (p >> 19) ^ (dim0 * 1315423911ULL) ^ (dim1 * 2654435761ULL) ^ (dim2 << 7) ^ static_cast<size_t>(device_id * 17)) & (kCap - 1);
    for (size_t probe = 0; probe < 8; ++probe) {
        auto& e = cache[(h + probe) & (kCap - 1)];
        if (e.valid && e.key == key) {
            out_map = e.map;
            return true;
        }
        if (!e.valid) {
            if (!encode_tma_3d_u8(out_map, ptr, dim0, dim1, dim2, box0, box1, swizzle)) return false;
            e.key   = key;
            e.map   = out_map;
            e.valid = true;
            return true;
        }
    }
    if (!encode_tma_3d_u8(out_map, ptr, dim0, dim1, dim2, box0, box1, swizzle)) return false;
    auto& e = cache[h];
    e.key   = key;
    e.map   = out_map;
    e.valid = true;
    return true;
}

inline bool get_cached_tma_2d(
    CUtensorMap& out_map,
    int32_t device_id,
    const void* ptr,
    uint64_t dim0, uint64_t dim1,
    uint32_t box0, uint32_t box1,
    CUtensorMapSwizzle swizzle
) noexcept {
    if (optc_qwen4_z8_tma_cache()) {
        return get_cached_tma_2d_z8(out_map, device_id, ptr, dim0, dim1, box0, box1, swizzle);
    }
    constexpr size_t kCap = 128;
    thread_local std::array<TmaMapCacheEntry, kCap> cache{};
    const TmaMapCacheKey key{ptr, dim0, dim1, 0ULL, box0, box1, static_cast<uint32_t>(swizzle), device_id};
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const size_t h = ((p >> 8) ^ (dim0 * 1315423911ULL) ^ (dim1 * 2654435761ULL) ^ static_cast<size_t>(device_id * 17)) & (kCap - 1);
    for (size_t probe = 0; probe < 4; ++probe) {
        auto& e = cache[(h + probe) & (kCap - 1)];
        if (e.valid && e.key == key) {
            out_map = e.map;
            return true;
        }
        if (!e.valid) {
            if (!encode_tma_2d_u8(out_map, ptr, dim0, dim1, box0, box1, swizzle)) return false;
            e.key   = key;
            e.map   = out_map;
            e.valid = true;
            return true;
        }
    }
    if (!encode_tma_2d_u8(out_map, ptr, dim0, dim1, box0, box1, swizzle)) return false;
    auto& e = cache[h];
    e.key   = key;
    e.map   = out_map;
    e.valid = true;
    return true;
}

// ============================================================================
// Low-Level Blackwell sm_120a PTX Primitives (0 [R+UR] SASS, 0 L2::cache_hint)
// ============================================================================
__device__ __forceinline__ uint32_t elect_one_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t pred = 0u;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  elect.sync _|p, 0xffffffff;\n"
        "  selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(pred)
    );
    return pred;
#else
    return ((threadIdx.x & 31) == 0) ? 1u : 0u;
#endif
}

template <int NREGS>
__device__ __forceinline__ void setmaxnreg_dec() {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(NREGS) : "memory");
#endif
}

template <int NREGS>
__device__ __forceinline__ void setmaxnreg_inc() {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NREGS) : "memory");
#endif
}

__device__ __forceinline__ void mbarrier_init(uint32_t mbar_saddr, uint32_t arrive_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_saddr), "r"(arrive_count) : "memory");
#else
    (void)mbar_saddr; (void)arrive_count;
#endif
}

__device__ __forceinline__ void fence_mbarrier_init() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint32_t mbar_saddr, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(mbar_saddr), "r"(tx_bytes) : "memory");
#else
    (void)mbar_saddr; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void mbarrier_arrive(uint32_t mbar_saddr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mbar_saddr) : "memory");
#else
    (void)mbar_saddr;
#endif
}

__device__ __forceinline__ void cp_async_commit_tma() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait0_tma() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_mbarrier_arrive(uint32_t mbar_saddr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n" :: "r"(mbar_saddr) : "memory");
#else
    (void)mbar_saddr;
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity(uint32_t mbar_saddr, uint32_t phase) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "{\n"
        "  .reg .pred P1;\n"
        "  MTMA_WAIT_%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "  @P1 bra MTMA_DONE_%=;\n"
        "  bra MTMA_WAIT_%=;\n"
        "  MTMA_DONE_%=:\n"
        "}\n"
        :: "r"(mbar_saddr), "r"(phase) : "memory"
    );
#else
    (void)mbar_saddr; (void)phase;
#endif
}

__device__ __forceinline__ void tma_load_2d(
    uint32_t smem_saddr, const CUtensorMap* tmap_ptr, int32_t crd0, int32_t crd1, uint32_t mbar_saddr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint64_t tmap_u64 = reinterpret_cast<uint64_t>(tmap_ptr);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(smem_saddr), "l"(tmap_u64), "r"(crd0), "r"(crd1), "r"(mbar_saddr) : "memory"
    );
#else
    (void)smem_saddr; (void)tmap_ptr; (void)crd0; (void)crd1; (void)mbar_saddr;
#endif
}

__device__ __forceinline__ void tma_load_3d(
    uint32_t smem_saddr, const CUtensorMap* tmap_ptr, int32_t crd0, int32_t crd1, int32_t crd2, uint32_t mbar_saddr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint64_t tmap_u64 = reinterpret_cast<uint64_t>(tmap_ptr);
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4}], [%5];\n"
        :: "r"(smem_saddr), "l"(tmap_u64), "r"(crd0), "r"(crd1), "r"(crd2), "r"(mbar_saddr) : "memory"
    );
#else
    (void)smem_saddr; (void)tmap_ptr; (void)crd0; (void)crd1; (void)crd2; (void)mbar_saddr;
#endif
}

__device__ __forceinline__ void cp_async_cg_16_l2_256b_pred(uint32_t smem_saddr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_saddr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    (void)smem_saddr; (void)gmem_ptr; (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_ca_8_pred(uint32_t smem_saddr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_saddr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    (void)smem_saddr; (void)gmem_ptr; (void)src_bytes;
#endif
}

__device__ __forceinline__ void consumer_bar_sync_256() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
#else
    __syncthreads();
#endif
}

template <uint32_t BYTE_OFF>
__device__ __forceinline__ uint32_t lds_u32_imm(uint32_t base_saddr) {
    uint32_t val;
    asm volatile("ld.shared.u32 %0, [%1+%2];\n" : "=r"(val) : "r"(base_saddr), "n"(BYTE_OFF));
    return val;
}

template <uint32_t BYTE_OFF>
__device__ __forceinline__ void ldmatrix_x4_imm(uint32_t (&dst)[4], uint32_t base_saddr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4+%5];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(base_saddr), "n"(BYTE_OFF)
    );
#else
    dst[0] = dst[1] = dst[2] = dst[3] = 0u; (void)base_saddr;
#endif
}

template <uint32_t BYTE_OFF>
__device__ __forceinline__ void ldmatrix_x4_pair_imm(uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t base_saddr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4+%5];\n"
        : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1])
        : "r"(base_saddr), "n"(BYTE_OFF)
    );
#else
    b0[0] = b0[1] = b1[0] = b1[1] = 0u; (void)base_saddr;
#endif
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
          "r"(b[0]), "r"(b[1]),
          "r"(sa), "r"(sb)
    );
#else
    (void)d; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1x2_hw_nodeq(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    unsigned short packed_u16;
    asm("{ .reg .b8 __e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __e2m1_b, %2, %1;\n"
        "  mov.b16 %0, {__e2m1_b, 0};                  }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    auto q1 = [](float v) -> uint32_t {
        uint32_t s = signbit(v) ? 8u : 0u;
        float av = fabsf(v);
        uint32_t m = (av <= 0.25f) ? 0u : (av < 0.75f) ? 1u : (av <= 1.25f) ? 2u
                   : (av < 1.75f) ? 3u : (av <= 2.50f) ? 4u : (av < 3.50f) ? 5u
                   : (av <= 5.00f) ? 6u : 7u;
        return s | m;
    };
    return q1(v0) | (q1(v1) << 4);
#endif
}

__device__ __forceinline__ void moe_l2_swizzle_tma(
    int bx, int by, int gx, int gy, bool swizzle_l2, int& out_n_idx, int& out_tile_id
) {
    if (!swizzle_l2 || gx <= 1 || gy <= 1) {
        out_n_idx = bx;
        out_tile_id = by;
        return;
    }
    constexpr int kGroupT = 4;
    const int linear = by * gx + bx;
    const int ctas_per_group = kGroupT * gx;
    const int grp = linear / ctas_per_group;
    const int rem = linear - grp * ctas_per_group;
    const int t_base = grp * kGroupT;
    const int t_in_grp = (kGroupT < gy - t_base) ? kGroupT : (gy - t_base);
    out_n_idx   = rem / t_in_grp;
    out_tile_id = t_base + (rem - out_n_idx * t_in_grp);
}

// ============================================================================
// Kernel 1: Hybrid Warp-Specialized 3D TMA + cp.async Gather MOE_GU + SwiGLU
//   - 384T (128T Producer `setmaxnreg 56` + 256T Consumer `setmaxnreg 224`)
//   - 93,312 B dynamic SMEM (91.125 KiB <= 101,376 B sm_120a ceiling)
//   - Requires (H & 511) == 0 so n_k128 % 4 == 0 keeps ss scale parity exact across m_off chunks.
//   - 0-ULP exact vs `moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2_kernel`!
// ============================================================================
constexpr size_t kSmemMoeGuTma = 93312ULL;

struct alignas(128) ShMemMoeGuTma {
    alignas(128) uint32_t a[3][128][16];    // 24,576 B (3 stages x 8,192 B, XOR-64B)
    alignas(128) uint32_t bg[3][128][16];   // 24,576 B (3 stages x 8,192 B, 3D TMA SWIZZLE_64B)
    alignas(128) uint32_t bu[3][128][16];   // 24,576 B (3 stages x 8,192 B, 3D TMA SWIZZLE_64B)
    alignas(128) uint32_t sa[3][128][2];    //  3,072 B (3 stages x 1,024 B, cp.async.ca 8B)
    alignas(128) uint32_t sbg[2][128][8];   //  8,192 B (2 stages x 4,096 B, 3D TMA 32B/row = k512)
    alignas(128) uint32_t sbu[2][128][8];   //  8,192 B (2 stages x 4,096 B, 3D TMA 32B/row = k512)
    alignas(128) uint64_t mbar_b_full[3];   // 24 B
    uint64_t              mbar_a_full[3];   // 24 B
    uint64_t              mbar_d_empty[3];  // 24 B
    uint64_t              mbar_sb_full[2];  // 16 B
    uint64_t              mbar_sb_empty[2]; // 16 B
    int32_t               meta[6];          // 24 B (e, beg_base, tot_mc, n_block, H, I -> saves consumer regs!)
};
static_assert(sizeof(ShMemMoeGuTma) == kSmemMoeGuTma, "ShMemMoeGuTma exact size check");

__global__ __launch_bounds__(384, 1)
void moe_nvfp4_tma_gu_swiglu_bm128_bn128_1t_3s_kernel(
    const __grid_constant__ CUtensorMap tmap_bg,
    const __grid_constant__ CUtensorMap tmap_bu,
    const __grid_constant__ CUtensorMap tmap_sbg,
    const __grid_constant__ CUtensorMap tmap_sbu,
    const uint32_t* __restrict__ X_q4_hi,
    const uint8_t*  __restrict__ X_s1_hi,
    const float*    __restrict__ Wg_s2,
    const float*    __restrict__ Wu_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    uint32_t*       __restrict__ M_q4_hi,
    uint8_t*        __restrict__ M_s1_hi,
    int H, int I,
    bool swizzle_l2,
    bool async_mbar
) {
    int n_idx, tile_id;
    moe_l2_swizzle_tma(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                       static_cast<int>(gridDim.x), static_cast<int>(gridDim.y),
                       swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = n_idx * 128;
    if (n_block >= I) return;

    const MoeTcTile tl = tiles[tile_id];
    const int tot_mc = tl.m_count;
    if (tot_mc <= 0) return;

    const int e        = active_exp[tl.u];
    const int t_off_u  = tok_offsets[tl.u];
    const int beg_base = t_off_u + tl.m_start;
    const int n_k128   = H >> 7;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    ShMemMoeGuTma& sh = *reinterpret_cast<ShMemMoeGuTma*>(smem_raw);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_b_full[s])), 1u);
            mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_a_full[s])), async_mbar ? 128u : 4u);
            mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_d_empty[s])), 8u);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_sb_full[s])), 1u);
            mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_sb_empty[s])), 8u);
        }
        sh.meta[0] = e;
        sh.meta[1] = beg_base;
        sh.meta[2] = tot_mc;
        sh.meta[3] = n_block;
        sh.meta[4] = H;
        sh.meta[5] = I;
        fence_mbarrier_init();
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Producer Warpgroup (Warps 0..3 = 128T): 3D TMA Weights + cp.async X Gather
    // ------------------------------------------------------------------------
    if (warp < 4) {
        setmaxnreg_dec<56>();

        const uint32_t af_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_a_full[0]));
        const uint32_t de_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_d_empty[0]));

        const int r32   = tid >> 2;                     // 0..31
        const int c4    = (tid & 3) << 2;               // 0, 4, 8, 12
        const int sw_c4 = c4 ^ (((r32 >> 1) & 3) << 2); // invariant under +32/+64/+96
        const uint32_t a_s0_r0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.a[0][r32][sw_c4]));
        const uint32_t sa_s0_t = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.sa[0][tid][0]));

        const int k_u32 = H >> 3;
        const int k_s8  = H >> 7;
        const bool is_tma_leader = (warp == 0 && elect_one_sync() != 0u);

        int ds = 0;
        uint32_t d_empty_phase = 1u;
        int ss = 0;
        uint32_t s_empty_phase = 1u;

        for (int m_off = 0; m_off < tot_mc; m_off += 128) {
            const int beg = beg_base + m_off;
            const int mc  = (tot_mc - m_off < 128) ? (tot_mc - m_off) : 128;

            const int tok0   = (r32      < mc) ? tok_ids[beg + r32]      : -1;
            const int tok1   = (32 + r32 < mc) ? tok_ids[beg + 32 + r32] : -1;
            const int tok2   = (64 + r32 < mc) ? tok_ids[beg + 64 + r32] : -1;
            const int tok3   = (96 + r32 < mc) ? tok_ids[beg + 96 + r32] : -1;
            const int tok_xs = (tid      < mc) ? tok_ids[beg + tid]      : -1;

            const uint32_t* X_r0 = X_q4_hi + static_cast<size_t>(tok0 >= 0 ? tok0 : 0) * k_u32 + c4;
            const uint32_t* X_r1 = X_q4_hi + static_cast<size_t>(tok1 >= 0 ? tok1 : 0) * k_u32 + c4;
            const uint32_t* X_r2 = X_q4_hi + static_cast<size_t>(tok2 >= 0 ? tok2 : 0) * k_u32 + c4;
            const uint32_t* X_r3 = X_q4_hi + static_cast<size_t>(tok3 >= 0 ? tok3 : 0) * k_u32 + c4;
            const uint64_t* Xs_r = reinterpret_cast<const uint64_t*>(X_s1_hi) + static_cast<size_t>(tok_xs >= 0 ? tok_xs : 0) * k_s8;

            #pragma unroll 1
            for (int k128 = 0; k128 < n_k128; ++k128) {
                const uint32_t de_addr = de_base + static_cast<uint32_t>(ds << 3);
                mbarrier_wait_parity(de_addr, d_empty_phase);

                if (is_tma_leader) {
                    if ((k128 & 3) == 0) {
                        const uint32_t se_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_sb_empty[ss]));
                        const uint32_t sf_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_sb_full[ss]));
                        mbarrier_wait_parity(se_addr, s_empty_phase);
                        mbarrier_arrive_expect_tx(sf_addr, 8192u); // 4096B sbg + 4096B sbu
                        const int32_t k_s_byte = (k128 >> 2) << 5;
                        tma_load_3d(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.sbg[ss][0][0])), &tmap_sbg, k_s_byte, n_block, e, sf_addr);
                        tma_load_3d(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.sbu[ss][0][0])), &tmap_sbu, k_s_byte, n_block, e, sf_addr);
                        ss ^= 1;
                        if (ss == 0) s_empty_phase ^= 1u;
                    }
                    const uint32_t bf_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_b_full[ds]));
                    mbarrier_arrive_expect_tx(bf_addr, 16384u); // 8192B bg + 8192B bu
                    const int32_t k_d_byte = k128 << 6;
                    tma_load_3d(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.bg[ds][0][0])), &tmap_bg, k_d_byte, n_block, e, bf_addr);
                    tma_load_3d(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.bu[ds][0][0])), &tmap_bu, k_d_byte, n_block, e, bf_addr);
                }

                const uint32_t a_off = a_s0_r0 + static_cast<uint32_t>(ds << 13);
                const int ku = k128 << 4;
                cp_async_cg_16_l2_256b_pred(a_off,         X_r0 + ku, (tok0   >= 0) ? 16 : 0);
                cp_async_cg_16_l2_256b_pred(a_off + 2048u, X_r1 + ku, (tok1   >= 0) ? 16 : 0);
                cp_async_cg_16_l2_256b_pred(a_off + 4096u, X_r2 + ku, (tok2   >= 0) ? 16 : 0);
                cp_async_cg_16_l2_256b_pred(a_off + 6144u, X_r3 + ku, (tok3   >= 0) ? 16 : 0);
                cp_async_ca_8_pred(sa_s0_t + static_cast<uint32_t>(ds << 10), Xs_r + k128, (tok_xs >= 0) ? 8 : 0);
                if (async_mbar) {
                    // Wave Z7-1a: True 3-stage async cp.async -> mbarrier completion (zero producer stall!)
                    cp_async_mbarrier_arrive(af_base + static_cast<uint32_t>(ds << 3));
                } else {
                    cp_async_commit_tma();
                    cp_async_wait0_tma();
                    __syncwarp();
                    if ((tid & 31) == 0) {
                        mbarrier_arrive(af_base + static_cast<uint32_t>(ds << 3));
                    }
                }

                ++ds;
                if (ds == 3) {
                    ds = 0;
                    d_empty_phase ^= 1u;
                }
            }
        }
        if (async_mbar) {
            cp_async_commit_tma();
            cp_async_wait0_tma();
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Consumer Warpgroups (Warps 4..11 = 256T): Pure MMA + 0-ULP SwiGLU Quant
    // ------------------------------------------------------------------------
    setmaxnreg_inc<224>();

    const int c_tid  = tid - 128;   // 0..255
    const int c_warp = c_tid >> 5;  // 0..7
    const int lane   = c_tid & 31;  // 0..31
    const int wm     = c_warp >> 2; // 0..1 -> 64 rows/warp (mi = 0..3)
    const int wn     = c_warp & 3;  // 0..3 -> 32 cols Gate + 32 cols Up (ni = 0..3)

    const int a_row0  = wm * 64 + (lane & 15);
    const int a_sub   = (lane >> 4) << 2;
    const int a_sw    = ((a_row0 >> 1) & 3) << 2;
    const int b_row0  = wn * 32 + ((lane >> 4) << 3) + (lane & 7);
    const int b_sub   = ((lane >> 3) & 1) << 2;
    const int b_sw    = ((b_row0 >> 1) & 3) << 2;
    const int sa_row0 = wm * 64 + (lane >> 2) + ((lane & 1) << 3);
    const int sb_row0 = wn * 32 + (lane >> 2);

    // Only 5 base SMEM addresses live in the K-loop (k1 == k0 ^ 32u, bu == bg + 24576u, sbu == sbg + 8192u,
    // mbarriers at fixed byte offsets from bf_base -> 0 B register spills at 168 regs!)
    const uint32_t a_s0_k0  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.a[0][a_row0][a_sub ^ a_sw]));
    const uint32_t bg_s0_k0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.bg[0][b_row0][b_sub ^ b_sw]));
    const uint32_t sa_s0    = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.sa[0][sa_row0][0]));
    const uint32_t sbg_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.sbg[0][sb_row0][0]));
    const uint32_t bf_base  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_b_full[0]));

    int ds = 0;
    uint32_t d_full_phase = 0u;
    int ss = 0;
    uint32_t s_full_phase = 0u;

    for (int m_off = 0; m_off < sh.meta[2]; m_off += 128) {
        float dg[4][4][4], du[4][4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                dg[mi][ni][0] = 0.0f; dg[mi][ni][1] = 0.0f; dg[mi][ni][2] = 0.0f; dg[mi][ni][3] = 0.0f;
                du[mi][ni][0] = 0.0f; du[mi][ni][1] = 0.0f; du[mi][ni][2] = 0.0f; du[mi][ni][3] = 0.0f;
            }
        }

        const int k_iters = sh.meta[4] >> 7;
        #pragma unroll 1
        for (int k128 = 0; k128 < k_iters; ++k128) {
            const int sub_k = k128 & 3;
            const uint32_t ds8 = static_cast<uint32_t>(ds << 3);
            const uint32_t ss8 = static_cast<uint32_t>(ss << 3);
            if (sub_k == 0) {
                mbarrier_wait_parity(bf_base + 72u + ss8, s_full_phase);
            }
            mbarrier_wait_parity(bf_base + ds8, d_full_phase);
            mbarrier_wait_parity(bf_base + 24u + ds8, d_full_phase);

            const uint32_t d_off    = static_cast<uint32_t>(ds << 13);
            const uint32_t a_k0_cur = a_s0_k0  + d_off;
            const uint32_t a_k1_cur = a_k0_cur ^ 32u;
            const uint32_t bg_k0    = bg_s0_k0 + d_off;
            const uint32_t bg_k1    = bg_k0    ^ 32u;
            const uint32_t bu_k0    = bg_k0    + 24576u;
            const uint32_t bu_k1    = bg_k1    + 24576u;
            const uint32_t sa_cur   = sa_s0    + static_cast<uint32_t>(ds << 10);
            const uint32_t sbg_cur  = sbg_s0   + static_cast<uint32_t>(ss << 12) + static_cast<uint32_t>(sub_k << 3);
            const uint32_t sbu_cur  = sbg_cur  + 8192u;

            uint32_t a[4][4];
            uint32_t sa[4];
            uint32_t b_buf[2][2][2];
            uint32_t sb_buf[2][2];

            // kh = 0
            ldmatrix_x4_imm<0u>(a[0], a_k0_cur);    sa[0] = lds_u32_imm<0u>(sa_cur);
            ldmatrix_x4_imm<1024u>(a[1], a_k0_cur); sa[1] = lds_u32_imm<128u>(sa_cur);
            ldmatrix_x4_imm<2048u>(a[2], a_k0_cur); sa[2] = lds_u32_imm<256u>(sa_cur);
            ldmatrix_x4_imm<3072u>(a[3], a_k0_cur); sa[3] = lds_u32_imm<384u>(sa_cur);

            ldmatrix_x4_pair_imm<0u>(b_buf[0][0], b_buf[0][1], bg_k0);
            sb_buf[0][0] = lds_u32_imm<0u>(sbg_cur);
            sb_buf[0][1] = lds_u32_imm<256u>(sbg_cur);

            ldmatrix_x4_pair_imm<1024u>(b_buf[1][0], b_buf[1][1], bg_k0);
            sb_buf[1][0] = lds_u32_imm<512u>(sbg_cur);
            sb_buf[1][1] = lds_u32_imm<768u>(sbg_cur);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(dg[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(dg[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

            ldmatrix_x4_pair_imm<0u>(b_buf[0][0], b_buf[0][1], bu_k0);
            sb_buf[0][0] = lds_u32_imm<0u>(sbu_cur);
            sb_buf[0][1] = lds_u32_imm<256u>(sbu_cur);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(dg[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(dg[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);

            ldmatrix_x4_pair_imm<1024u>(b_buf[1][0], b_buf[1][1], bu_k0);
            sb_buf[1][0] = lds_u32_imm<512u>(sbu_cur);
            sb_buf[1][1] = lds_u32_imm<768u>(sbu_cur);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(du[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(du[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

            // Overlap kh=1 bg pair 0 + A tiles!
            ldmatrix_x4_pair_imm<0u>(b_buf[0][0], b_buf[0][1], bg_k1);
            sb_buf[0][0] = lds_u32_imm<4u>(sbg_cur);
            sb_buf[0][1] = lds_u32_imm<260u>(sbg_cur);

            mma_nvfp4_m16n8k64(du[0][2], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(du[0][3], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
            ldmatrix_x4_imm<0u>(a[0], a_k1_cur);    sa[0] = lds_u32_imm<4u>(sa_cur);

            mma_nvfp4_m16n8k64(du[1][2], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(du[1][3], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);
            ldmatrix_x4_imm<1024u>(a[1], a_k1_cur); sa[1] = lds_u32_imm<132u>(sa_cur);

            mma_nvfp4_m16n8k64(du[2][2], a[2], b_buf[1][0], sa[2], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(du[2][3], a[2], b_buf[1][1], sa[2], sb_buf[1][1]);
            ldmatrix_x4_imm<2048u>(a[2], a_k1_cur); sa[2] = lds_u32_imm<260u>(sa_cur);

            mma_nvfp4_m16n8k64(du[3][2], a[3], b_buf[1][0], sa[3], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(du[3][3], a[3], b_buf[1][1], sa[3], sb_buf[1][1]);
            ldmatrix_x4_imm<3072u>(a[3], a_k1_cur); sa[3] = lds_u32_imm<388u>(sa_cur);

            // kh = 1
            ldmatrix_x4_pair_imm<1024u>(b_buf[1][0], b_buf[1][1], bg_k1);
            sb_buf[1][0] = lds_u32_imm<516u>(sbg_cur);
            sb_buf[1][1] = lds_u32_imm<772u>(sbg_cur);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(dg[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(dg[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

            ldmatrix_x4_pair_imm<0u>(b_buf[0][0], b_buf[0][1], bu_k1);
            sb_buf[0][0] = lds_u32_imm<4u>(sbu_cur);
            sb_buf[0][1] = lds_u32_imm<260u>(sbu_cur);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(dg[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(dg[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);

            ldmatrix_x4_pair_imm<1024u>(b_buf[1][0], b_buf[1][1], bu_k1);
            sb_buf[1][0] = lds_u32_imm<516u>(sbu_cur);
            sb_buf[1][1] = lds_u32_imm<772u>(sbu_cur);

            // Release stage ds (and ss on last sub_k) IMMEDIATELY after final ldmatrix/lds!
            __syncwarp();
            if (lane == 0) {
                mbarrier_arrive(bf_base + 48u + ds8);
                if (sub_k == 3 || (k128 + 1 == k_iters)) {
                    mbarrier_arrive(bf_base + 88u + ss8);
                }
            }

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(du[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(du[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(du[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_nvfp4_m16n8k64(du[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);

            ++ds;
            if (ds == 3) {
                ds = 0;
                d_full_phase ^= 1u;
            }
            if (sub_k == 3 || (k128 + 1 == k_iters)) {
                ss ^= 1;
                if (ss == 0) s_full_phase ^= 1u;
            }
        }

        // Exact 0-ULP register-only SwiGLU + 1-Term NVFP4 quant epilogue (matches y2 verbatim!)
        const int e_ep    = sh.meta[0];
        const int beg     = sh.meta[1] + m_off;
        const int rem_mc  = sh.meta[2] - m_off;
        const int mc      = (rem_mc < 128) ? rem_mc : 128;
        const int nb_ep   = sh.meta[3];
        const int I_ep    = sh.meta[5];
        const int g       = lane >> 2;
        const int t       = lane & 3;
        const int m_wbase = wm * 64;
        const float s2g   = Wg_s2[e_ep];
        const float s2u   = Wu_s2[e_ep];
        const int n_g16   = I_ep >> 4;
        const int g_base  = (nb_ep + wn * 32) >> 4;

        auto quant_g16_4 = [&](float m0, float m1, float m2, float m3,
                               uint32_t& out_p0, uint32_t& out_p1, uint8_t& out_s) {
            float ax = fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3)));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
            const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            const __nv_fp8_e4m3 fp8_hi(sc_raw);
            const float sc_hi  = static_cast<float>(fp8_hi);
            const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

            const uint32_t b01 = quant_e2m1x2_hw_nodeq(m0 * inv_hi, m1 * inv_hi);
            const uint32_t b23 = quant_e2m1x2_hw_nodeq(m2 * inv_hi, m3 * inv_hi);
            uint32_t p0 = b01 << (t * 8);
            uint32_t p1 = b23 << (t * 8);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 1, 4);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 2, 4);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 1, 4);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 2, 4);
            out_p0 = p0;
            out_p1 = p1;
            out_s  = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
        };

        auto swiglu_1t = [&](float g_v, float u_v) -> float {
            const float gv = g_v * s2g;
            const float uv = u_v * s2u;
            return (gv / (1.0f + __expf(-gv))) * uv;
        };

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = m_wbase + mi * 16 + g;
            const int r1 = r0 + 8;

            uint32_t p0_a, p1_a, p0_b, p1_b;
            uint8_t  s_a, s_b;

            // Row r0
            quant_g16_4(
                swiglu_1t(dg[mi][0][0], du[mi][0][0]), swiglu_1t(dg[mi][0][1], du[mi][0][1]),
                swiglu_1t(dg[mi][1][0], du[mi][1][0]), swiglu_1t(dg[mi][1][1], du[mi][1][1]),
                p0_a, p1_a, s_a);
            quant_g16_4(
                swiglu_1t(dg[mi][2][0], du[mi][2][0]), swiglu_1t(dg[mi][2][1], du[mi][2][1]),
                swiglu_1t(dg[mi][3][0], du[mi][3][0]), swiglu_1t(dg[mi][3][1], du[mi][3][1]),
                p0_b, p1_b, s_b);
            if (r0 < mc && t == 0) {
                const size_t slot0 = static_cast<size_t>(beg + r0);
                *reinterpret_cast<uint4*>(M_q4_hi + slot0 * (I_ep >> 3) + g_base * 2) = make_uint4(p0_a, p1_a, p0_b, p1_b);
                uint16_t s_pair = static_cast<uint16_t>(s_a) | (static_cast<uint16_t>(s_b) << 8);
                *reinterpret_cast<uint16_t*>(M_s1_hi + slot0 * n_g16 + g_base) = s_pair;
            }

            // Row r1
            quant_g16_4(
                swiglu_1t(dg[mi][0][2], du[mi][0][2]), swiglu_1t(dg[mi][0][3], du[mi][0][3]),
                swiglu_1t(dg[mi][1][2], du[mi][1][2]), swiglu_1t(dg[mi][1][3], du[mi][1][3]),
                p0_a, p1_a, s_a);
            quant_g16_4(
                swiglu_1t(dg[mi][2][2], du[mi][2][2]), swiglu_1t(dg[mi][2][3], du[mi][2][3]),
                swiglu_1t(dg[mi][3][2], du[mi][3][2]), swiglu_1t(dg[mi][3][3], du[mi][3][3]),
                p0_b, p1_b, s_b);
            if (r1 < mc && t == 0) {
                const size_t slot1 = static_cast<size_t>(beg + r1);
                *reinterpret_cast<uint4*>(M_q4_hi + slot1 * (I_ep >> 3) + g_base * 2) = make_uint4(p0_a, p1_a, p0_b, p1_b);
                uint16_t s_pair = static_cast<uint16_t>(s_a) | (static_cast<uint16_t>(s_b) << 8);
                *reinterpret_cast<uint16_t*>(M_s1_hi + slot1 * n_g16 + g_base) = s_pair;
            }
        }
    }
}

// ============================================================================
// Kernel 2: Pure 2D (M) + 3D (Wd) TMA MOE_DOWN (BM=128 x BN=128 x BK=128 x S=3)
//   - 384T (128T Producer `setmaxnreg 40` + 256T Consumer `setmaxnreg 232`)
//   - 65,664 B dynamic SMEM (64.125 KiB <= 101,376 B sm_120a ceiling)
//   - Exact `H_STRIPE=256` `WRITE_OUT_SLOTS=true` and coalesced `atomicAdd` epilogue!
// ============================================================================
constexpr size_t kSmemMoeDownTma = 65664ULL;

struct alignas(128) ShMemMoeDownTma {
    union alignas(128) {
        struct {
            alignas(128) uint32_t a[3][128][16];  // 24,576 B (2D TMA M_q4_hi, SWIZZLE_64B)
            alignas(128) uint32_t b[3][128][16];  // 24,576 B (3D TMA Wd_q4, SWIZZLE_64B)
            alignas(128) uint32_t sa[2][128][8];  //  8,192 B (2D TMA M_s1_hi, 32B/row)
            alignas(128) uint32_t sb[2][128][8];  //  8,192 B (3D TMA Wd_s1, 32B/row)
        } k;                                      // 65,536 B
        struct {
            alignas(128) uint32_t buf[128][68];   // 34,816 B
            int32_t               tids[128];      //    512 B
        } epi;
    } u;
    alignas(128) uint64_t mbar_d_full[3];   // 24 B
    uint64_t              mbar_d_empty[3];  // 24 B
    uint64_t              mbar_s_full[2];   // 16 B
    uint64_t              mbar_s_empty[2];  // 16 B
    uint64_t              mbar_epi_done;    //  8 B
    uint64_t              mbar_pad[5];      // 40 B -> 128 B
};
static_assert(sizeof(ShMemMoeDownTma) == kSmemMoeDownTma, "ShMemMoeDownTma exact size check");

template <bool WRITE_OUT_SLOTS>
__global__ __launch_bounds__(384, 1)
void moe_nvfp4_tma_down_bm128_bn128_1t_3s_kernel(
    const __grid_constant__ CUtensorMap tmap_m,
    const __grid_constant__ CUtensorMap tmap_ms,
    const __grid_constant__ CUtensorMap tmap_wd,
    const __grid_constant__ CUtensorMap tmap_wsd,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const float*    __restrict__ tok_weights,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    __nv_bfloat16*  __restrict__ Y_moe_bf16,
    int H, int I,
    bool swizzle_l2,
    int h_beg,
    int out_stride
) {
    int n_idx, tile_id;
    moe_l2_swizzle_tma(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                       static_cast<int>(gridDim.x), static_cast<int>(gridDim.y),
                       swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = h_beg + n_idx * 128;
    if (n_block >= H) return;

    const MoeTcTile tl = tiles[tile_id];
    const int tot_mc = tl.m_count;
    if (tot_mc <= 0) return;

    const int e        = active_exp[tl.u];
    const int t_off_u  = tok_offsets[tl.u];
    const int beg_base = t_off_u + tl.m_start;
    const int n_k128   = I >> 7;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    ShMemMoeDownTma& sh = *reinterpret_cast<ShMemMoeDownTma*>(smem_raw);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_d_full[s])), 1u);
            mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_d_empty[s])), 8u);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_s_full[s])), 1u);
            mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_s_empty[s])), 8u);
        }
        mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_epi_done)), 8u);
        fence_mbarrier_init();
    }
    __syncthreads();

    if (warp < 4) {
        setmaxnreg_dec<40>();
        if (warp == 0 && elect_one_sync() != 0u) {
            const uint32_t a_s0    = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.a[0][0][0]));
            const uint32_t b_s0    = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.b[0][0][0]));
            const uint32_t sa_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sa[0][0][0]));
            const uint32_t sb_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sb[0][0][0]));
            const uint32_t df_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_d_full[0]));
            const uint32_t de_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_d_empty[0]));
            const uint32_t sf_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_s_full[0]));
            const uint32_t se_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_s_empty[0]));
            const uint32_t epi_mb  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_epi_done));

            int ds = 0;
            uint32_t d_empty_phase = 1u;
            int ss = 0;
            uint32_t s_empty_phase = 1u;
            uint32_t epi_phase = 0u;

            for (int m_off = 0; m_off < tot_mc; m_off += 128) {
                if (m_off > 0) {
                    mbarrier_wait_parity(epi_mb, epi_phase);
                    epi_phase ^= 1u;
                }
                const int beg = beg_base + m_off;
                #pragma unroll 1
                for (int k128 = 0; k128 < n_k128; ++k128) {
                    if ((k128 & 3) == 0) {
                        const uint32_t se_addr = se_base + static_cast<uint32_t>(ss << 3);
                        const uint32_t sf_addr = sf_base + static_cast<uint32_t>(ss << 3);
                        mbarrier_wait_parity(se_addr, s_empty_phase);
                        mbarrier_arrive_expect_tx(sf_addr, 8192u);
                        const int32_t k_s_byte = (k128 >> 2) << 5;
                        tma_load_2d(sa_s0 + static_cast<uint32_t>(ss << 12), &tmap_ms,  k_s_byte, beg, sf_addr);
                        tma_load_3d(sb_s0 + static_cast<uint32_t>(ss << 12), &tmap_wsd, k_s_byte, n_block, e, sf_addr);
                        ss ^= 1;
                        if (ss == 0) s_empty_phase ^= 1u;
                    }
                    const uint32_t de_addr = de_base + static_cast<uint32_t>(ds << 3);
                    const uint32_t df_addr = df_base + static_cast<uint32_t>(ds << 3);
                    mbarrier_wait_parity(de_addr, d_empty_phase);
                    mbarrier_arrive_expect_tx(df_addr, 16384u);
                    const int32_t k_d_byte = k128 << 6;
                    tma_load_2d(a_s0 + static_cast<uint32_t>(ds << 13), &tmap_m,  k_d_byte, beg, df_addr);
                    tma_load_3d(b_s0 + static_cast<uint32_t>(ds << 13), &tmap_wd, k_d_byte, n_block, e, df_addr);

                    ++ds;
                    if (ds == 3) {
                        ds = 0;
                        d_empty_phase ^= 1u;
                    }
                }
            }
        }
        return;
    }

    setmaxnreg_inc<232>();

    const int c_tid  = tid - 128;   // 0..255
    const int c_warp = c_tid >> 5;  // 0..7
    const int lane   = c_tid & 31;  // 0..31
    const int wm     = c_warp >> 1; // 0..3 -> 32 rows/warp (mi = 0..1)
    const int wn     = c_warp & 1;  // 0..1 -> 64 cols/warp (ni = 0..7)
    const int g      = lane >> 2;   // 0..7
    const int t      = lane & 3;    // 0..3

    const int m_wbase = wm * 32;
    const int n_wbase = wn * 64;
    const int a_row0  = m_wbase + (lane & 15);
    const int a_sub   = (lane >> 4) << 2;
    const int a_sw    = ((a_row0 >> 1) & 3) << 2;
    const int b_row0  = n_wbase + ((lane >> 4) << 3) + (lane & 7);
    const int b_sub   = ((lane >> 3) & 1) << 2;
    const int b_sw    = ((b_row0 >> 1) & 3) << 2;
    const int sa_row0 = m_wbase + g + ((t & 1) << 3);
    const int sb_row0 = n_wbase + g;

    const uint32_t a_s0_k0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.a[0][a_row0][a_sub ^ a_sw]));
    const uint32_t a_s0_k1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.a[0][a_row0][(8 + a_sub) ^ a_sw]));
    const uint32_t b_s0_k0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.b[0][b_row0][b_sub ^ b_sw]));
    const uint32_t b_s0_k1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.b[0][b_row0][(8 + b_sub) ^ b_sw]));
    const uint32_t sa_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sa[0][sa_row0][0]));
    const uint32_t sb_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sb[0][sb_row0][0]));

    const uint32_t df_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_d_full[0]));
    const uint32_t de_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_d_empty[0]));
    const uint32_t sf_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_s_full[0]));
    const uint32_t se_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_s_empty[0]));
    const uint32_t epi_mb  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_epi_done));

    const float s2d = Wd_s2[e];

    int ds = 0;
    uint32_t d_full_phase = 0u;
    int ss = 0;
    uint32_t s_full_phase = 0u;

    for (int m_off = 0; m_off < tot_mc; m_off += 128) {
        const int beg = beg_base + m_off;
        const int mc  = (tot_mc - m_off < 128) ? (tot_mc - m_off) : 128;

        float dd[2][8][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                dd[mi][ni][0] = 0.0f; dd[mi][ni][1] = 0.0f; dd[mi][ni][2] = 0.0f; dd[mi][ni][3] = 0.0f;
            }
        }

        #pragma unroll 1
        for (int k128 = 0; k128 < n_k128; ++k128) {
            const int sub_k = k128 & 3;
            if (sub_k == 0) {
                mbarrier_wait_parity(sf_base + static_cast<uint32_t>(ss << 3), s_full_phase);
            }
            mbarrier_wait_parity(df_base + static_cast<uint32_t>(ds << 3), d_full_phase);

            const uint32_t d_off    = static_cast<uint32_t>(ds << 13);
            const uint32_t a_k0_cur = a_s0_k0 + d_off;
            const uint32_t a_k1_cur = a_s0_k1 + d_off;
            const uint32_t b_k0_cur = b_s0_k0 + d_off;
            const uint32_t b_k1_cur = b_s0_k1 + d_off;
            const uint32_t sa_cur   = sa_s0 + static_cast<uint32_t>(ss << 12) + static_cast<uint32_t>(sub_k << 3);
            const uint32_t sb_cur   = sb_s0 + static_cast<uint32_t>(ss << 12) + static_cast<uint32_t>(sub_k << 3);

            uint32_t a[2][4];
            uint32_t sa[2];
            uint32_t b_buf[2][2][2];
            uint32_t sb_buf[2][2];

            // kh = 0
            ldmatrix_x4_imm<0u>(a[0], a_k0_cur);    sa[0] = lds_u32_imm<0u>(sa_cur);
            ldmatrix_x4_imm<1024u>(a[1], a_k0_cur); sa[1] = lds_u32_imm<512u>(sa_cur);

            ldmatrix_x4_pair_imm<0u>(b_buf[0][0], b_buf[0][1], b_k0_cur);
            sb_buf[0][0] = lds_u32_imm<0u>(sb_cur);
            sb_buf[0][1] = lds_u32_imm<256u>(sb_cur);

            ldmatrix_x4_pair_imm<1024u>(b_buf[1][0], b_buf[1][1], b_k0_cur);
            sb_buf[1][0] = lds_u32_imm<512u>(sb_cur);
            sb_buf[1][1] = lds_u32_imm<768u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][0], a[0], b_buf[0][0], sa[0], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[1][0], a[1], b_buf[0][0], sa[1], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[0][1], a[0], b_buf[0][1], sa[0], sb_buf[0][1]);
            mma_nvfp4_m16n8k64(dd[1][1], a[1], b_buf[0][1], sa[1], sb_buf[0][1]);

            ldmatrix_x4_pair_imm<2048u>(b_buf[0][0], b_buf[0][1], b_k0_cur);
            sb_buf[0][0] = lds_u32_imm<1024u>(sb_cur);
            sb_buf[0][1] = lds_u32_imm<1280u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][2], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[1][2], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[0][3], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
            mma_nvfp4_m16n8k64(dd[1][3], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);

            ldmatrix_x4_pair_imm<3072u>(b_buf[1][0], b_buf[1][1], b_k0_cur);
            sb_buf[1][0] = lds_u32_imm<1536u>(sb_cur);
            sb_buf[1][1] = lds_u32_imm<1792u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][4], a[0], b_buf[0][0], sa[0], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[1][4], a[1], b_buf[0][0], sa[1], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[0][5], a[0], b_buf[0][1], sa[0], sb_buf[0][1]);
            mma_nvfp4_m16n8k64(dd[1][5], a[1], b_buf[0][1], sa[1], sb_buf[0][1]);

            ldmatrix_x4_pair_imm<0u>(b_buf[0][0], b_buf[0][1], b_k1_cur);
            sb_buf[0][0] = lds_u32_imm<4u>(sb_cur);
            sb_buf[0][1] = lds_u32_imm<260u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][6], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[0][7], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
            ldmatrix_x4_imm<0u>(a[0], a_k1_cur);    sa[0] = lds_u32_imm<4u>(sa_cur);
            mma_nvfp4_m16n8k64(dd[1][6], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[1][7], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);
            ldmatrix_x4_imm<1024u>(a[1], a_k1_cur); sa[1] = lds_u32_imm<516u>(sa_cur);

            // kh = 1
            ldmatrix_x4_pair_imm<1024u>(b_buf[1][0], b_buf[1][1], b_k1_cur);
            sb_buf[1][0] = lds_u32_imm<516u>(sb_cur);
            sb_buf[1][1] = lds_u32_imm<772u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][0], a[0], b_buf[0][0], sa[0], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[1][0], a[1], b_buf[0][0], sa[1], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[0][1], a[0], b_buf[0][1], sa[0], sb_buf[0][1]);
            mma_nvfp4_m16n8k64(dd[1][1], a[1], b_buf[0][1], sa[1], sb_buf[0][1]);

            ldmatrix_x4_pair_imm<2048u>(b_buf[0][0], b_buf[0][1], b_k1_cur);
            sb_buf[0][0] = lds_u32_imm<1028u>(sb_cur);
            sb_buf[0][1] = lds_u32_imm<1284u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][2], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[1][2], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[0][3], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
            mma_nvfp4_m16n8k64(dd[1][3], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);

            ldmatrix_x4_pair_imm<3072u>(b_buf[1][0], b_buf[1][1], b_k1_cur);
            sb_buf[1][0] = lds_u32_imm<1540u>(sb_cur);
            sb_buf[1][1] = lds_u32_imm<1796u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][4], a[0], b_buf[0][0], sa[0], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[1][4], a[1], b_buf[0][0], sa[1], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[0][5], a[0], b_buf[0][1], sa[0], sb_buf[0][1]);
            mma_nvfp4_m16n8k64(dd[1][5], a[1], b_buf[0][1], sa[1], sb_buf[0][1]);

            __syncwarp();
            if (lane == 0) {
                mbarrier_arrive(de_base + static_cast<uint32_t>(ds << 3));
                if (sub_k == 3 || (k128 + 1 == n_k128)) {
                    mbarrier_arrive(se_base + static_cast<uint32_t>(ss << 3));
                }
            }

            mma_nvfp4_m16n8k64(dd[0][6], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[1][6], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[0][7], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
            mma_nvfp4_m16n8k64(dd[1][7], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);

            ++ds;
            if (ds == 3) {
                ds = 0;
                d_full_phase ^= 1u;
            }
            if (sub_k == 3 || (k128 + 1 == n_k128)) {
                ss ^= 1;
                if (ss == 0) s_full_phase ^= 1u;
            }
        }

        // All 8 consumer warps sync before sh.u.epi aliases sh.u.k (producer waits on mbar_epi_done before next m_off!)
        consumer_bar_sync_256();

        if constexpr (!WRITE_OUT_SLOTS) {
            if (c_tid < 128) {
                sh.u.epi.tids[c_tid] = (c_tid < mc) ? tok_ids[beg + c_tid] : -1;
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm * 32 + mi * 16 + g;
            const int r1 = r0 + 8;
            const float tw0 = (r0 < mc) ? (tok_weights[beg + r0] * s2d) : 0.0f;
            const float tw1 = (r1 < mc) ? (tok_weights[beg + r1] * s2d) : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int col2 = wn * 32 + ni * 4 + t;
                __nv_bfloat162 b01 = __floats2bfloat162_rn(dd[mi][ni][0] * tw0, dd[mi][ni][1] * tw0);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(dd[mi][ni][2] * tw1, dd[mi][ni][3] * tw1);
                *reinterpret_cast<__nv_bfloat162*>(&sh.u.epi.buf[r0][col2]) = b01;
                *reinterpret_cast<__nv_bfloat162*>(&sh.u.epi.buf[r1][col2]) = b23;
            }
        }
        consumer_bar_sync_256();

        if constexpr (WRITE_OUT_SLOTS) {
            const int o_stride = (out_stride > 0) ? out_stride : H;
            const int o_nblock = (out_stride > 0) ? (n_idx * 128) : n_block;
            const bool y_aligned16 = ((reinterpret_cast<uintptr_t>(Y_moe_bf16) & 15u) == 0u);
            if (y_aligned16 && (o_stride & 7) == 0 && n_block + 128 <= H && o_nblock + 128 <= o_stride) {
                const int hl   = lane & 15;
                const int half = lane >> 4;
                const int c_u4 = o_nblock + hl * 8;
                for (int row = c_warp * 2 + half; row < mc; row += 16) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&sh.u.epi.buf[row][hl * 4]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                    *reinterpret_cast<uint4*>(dst_row + c_u4) = v;
                }
            } else {
                const int c0  = n_block + lane * 2;
                const int c1  = c0 + 64;
                const int oc0 = o_nblock + lane * 2;
                const int oc1 = oc0 + 64;
                const bool ok_c0 = (c0 + 1 < H) && (oc0 + 1 < o_stride);
                const bool ok_c1 = (c1 + 1 < H) && (oc1 + 1 < o_stride);
                for (int row = c_warp; row < mc; row += 8) {
                    const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&sh.u.epi.buf[row][lane]);
                    const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&sh.u.epi.buf[row][32 + lane]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                    if (ok_c0) *reinterpret_cast<__nv_bfloat162*>(dst_row + oc0) = v0;
                    if (ok_c1) *reinterpret_cast<__nv_bfloat162*>(dst_row + oc1) = v1;
                }
            }
        } else {
            const int c0 = n_block + lane * 2;
            const int c1 = c0 + 64;
            const bool ok_c0 = (c0 + 1 < H);
            const bool ok_c1 = (c1 + 1 < H);
            for (int row = c_warp; row < mc; row += 8) {
                const int tok = sh.u.epi.tids[row];
                if (tok >= 0) {
                    const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&sh.u.epi.buf[row][lane]);
                    const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&sh.u.epi.buf[row][32 + lane]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(tok) * H;
                    if (ok_c0) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c0), v0);
                    if (ok_c1) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c1), v1);
                }
            }
        }

        if (m_off + 128 < tot_mc) {
            fence_mbarrier_init(); // generic-proxy sh.u.epi reads/writes -> async-proxy TMA sh.u.k reuse fence
            __syncwarp();
            if (lane == 0) {
                mbarrier_arrive(epi_mb);
            }
        }
    }
}

// ============================================================================
// Kernel 3 (Wave Z7-1b): 2-CTA/SM 40.1 KiB 2D (M) + 3D (Wd) TMA MOE_DOWN
//   - 256T (8 warps, ALL 8 compute MMAs; Warp 0 leader issues 2D+3D TMA)
//   - `__launch_bounds__(256, 2)` -> 2 CTAs/SM = 16 warps/SM (<= 128 regs/thread)
//   - 41,088 B static SMEM (40.125 KiB <= 49,152 B -> ZERO cudaFuncSetAttribute, 2 CTAs/SM!)
//   - 2 data stages (64B x 128 SWIZZLE_64B) + 2 scale stages (16B x 128 = k256 -> ANY I % 256 == 0)
//   - Overlaps epilogue of CTA #0 with Tensor Core MMAs of CTA #1 while eliminating 100% of
//     M3's software cp.async LSU address overhead! 0-ULP exact vs M3 and A1 3-stage TMA!
// ============================================================================
struct alignas(128) ShMemMoeDownTma2Cta {
    union alignas(128) {
        struct {
            alignas(128) uint32_t a[2][128][16];  // 16,384 B (2D TMA M_q4_hi, SWIZZLE_64B)
            alignas(128) uint32_t b[2][128][16];  // 16,384 B (3D TMA Wd_q4,   SWIZZLE_64B)
            alignas(128) uint32_t sa[2][128][4];  //  4,096 B (2D TMA M_s1_hi, 16B/row = k256)
            alignas(128) uint32_t sb[2][128][4];  //  4,096 B (3D TMA Wd_s1,   16B/row = k256)
        } k;                                      // 40,960 B
        struct {
            alignas(128) uint32_t buf[128][68];   // 34,816 B
            int32_t               tids[128];      //    512 B
        } epi;                                    // 35,328 B
    } u;
    alignas(128) uint64_t mbar_d_full[2];         // 16 B
    uint64_t              mbar_s_full[2];         // 16 B
    int32_t               meta[8];                // 32 B (e, beg_base, tot_mc, n_block, n_idx, n_k128, pad, pad)
    uint64_t              mbar_pad[8];            // 64 B -> 128 B
};
static_assert(sizeof(ShMemMoeDownTma2Cta) == 41088ULL, "ShMemMoeDownTma2Cta exact size check");

template <bool WRITE_OUT_SLOTS>
__global__ __launch_bounds__(256, 2)
void moe_nvfp4_tma_down_bm128_bn128_1t_2s_2cta_kernel(
    const __grid_constant__ CUtensorMap tmap_m,
    const __grid_constant__ CUtensorMap tmap_ms,
    const __grid_constant__ CUtensorMap tmap_wd,
    const __grid_constant__ CUtensorMap tmap_wsd,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const float*    __restrict__ tok_weights,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    __nv_bfloat16*  __restrict__ Y_moe_bf16,
    int H, int I,
    bool swizzle_l2,
    int h_beg,
    int out_stride
) {
    int n_idx, tile_id;
    moe_l2_swizzle_tma(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                       static_cast<int>(gridDim.x), static_cast<int>(gridDim.y),
                       swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = h_beg + n_idx * 128;
    if (n_block >= H) return;

    const MoeTcTile tl = tiles[tile_id];
    const int tot_mc = tl.m_count;
    if (tot_mc <= 0) return;

    __shared__ ShMemMoeDownTma2Cta sh;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31
    const int wm   = warp >> 1; // 0..3 -> 32 rows/warp (mi = 0..1)
    const int wn   = warp & 1;  // 0..1 -> 64 cols/warp (ni = 0..7)
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    if (tid == 0) {
        mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_d_full[0])), 1u);
        mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_d_full[1])), 1u);
        mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_s_full[0])), 1u);
        mbarrier_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_s_full[1])), 1u);
        sh.meta[0] = active_exp[tl.u];
        sh.meta[1] = tok_offsets[tl.u] + tl.m_start;
        sh.meta[2] = tot_mc;
        sh.meta[3] = n_block;
        sh.meta[4] = n_idx;
        sh.meta[5] = I >> 7;
        fence_mbarrier_init();
    }
    __syncthreads();

    const bool is_tma_leader = (warp == 0 && elect_one_sync() != 0u);

    const int a_row0  = wm * 32 + (lane & 15);
    const int a_sub   = (lane >> 4) << 2;
    const int a_sw    = ((a_row0 >> 1) & 3) << 2;
    const int b_row0  = wn * 64 + ((lane >> 4) << 3) + (lane & 7);
    const int b_sub   = ((lane >> 3) & 1) << 2;
    const int b_sw    = ((b_row0 >> 1) & 3) << 2;
    const int sa_row0 = wm * 32 + g + ((t & 1) << 3);
    const int sb_row0 = wn * 64 + g;

    // Only 5 SMEM base addresses + 1 packed phase reg live in K-loop (0 B spills at 128 regs / 2 CTAs/SM!)
    const uint32_t a_s0_k0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.a[0][a_row0][a_sub ^ a_sw]));
    const uint32_t b_s0_k0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.b[0][b_row0][b_sub ^ b_sw]));
    const uint32_t sa_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sa[0][sa_row0][0]));
    const uint32_t sb_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sb[0][sb_row0][0]));
    const uint32_t df_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_d_full[0]));

    uint32_t phases = 0u; // bit 0: d0, bit 1: d1, bit 2: s0, bit 3: s1

    for (int m_off = 0; m_off < sh.meta[2]; m_off += 128) {
        if (m_off > 0) {
            fence_mbarrier_init(); // generic-proxy sh.u.epi reads/writes -> async-proxy TMA sh.u.k reuse fence
            __syncthreads();
        }

        // Prologue: issue k128=0 data (stage 0) + k=0..255 scales (stage 0)
        if (is_tma_leader) {
            const int e_cur   = sh.meta[0];
            const int beg_cur = sh.meta[1] + m_off;
            const int nb_cur  = sh.meta[3];
            mbarrier_arrive_expect_tx(df_base + 16u, 4096u);
            tma_load_2d(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sa[0][0][0])), &tmap_ms,  0, beg_cur, df_base + 16u);
            tma_load_3d(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sb[0][0][0])), &tmap_wsd, 0, nb_cur, e_cur, df_base + 16u);
            mbarrier_arrive_expect_tx(df_base, 16384u);
            tma_load_2d(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.a[0][0][0])),  &tmap_m,   0, beg_cur, df_base);
            tma_load_3d(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.b[0][0][0])),  &tmap_wd,  0, nb_cur, e_cur, df_base);
        }

        float dd[2][8][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                dd[mi][ni][0] = 0.0f; dd[mi][ni][1] = 0.0f; dd[mi][ni][2] = 0.0f; dd[mi][ni][3] = 0.0f;
            }
        }

        const int k_iters = sh.meta[5];
        #pragma unroll 1
        for (int k128 = 0; k128 < k_iters; ++k128) {
            const int ds    = k128 & 1;
            const int ss    = (k128 >> 1) & 1;
            const int sub_k = ds;

            if (sub_k == 0) {
                const uint32_t sbit = static_cast<uint32_t>(2 + ss);
                mbarrier_wait_parity(df_base + 16u + static_cast<uint32_t>(ss << 3), (phases >> sbit) & 1u);
                phases ^= (1u << sbit);
            }
            {
                const uint32_t dbit = static_cast<uint32_t>(ds);
                mbarrier_wait_parity(df_base + static_cast<uint32_t>(ds << 3), (phases >> dbit) & 1u);
                phases ^= (1u << dbit);
            }

            // Prefetch next K-stage data (and next scale stage on sub_k == 0) concurrently with current MMAs!
            if (is_tma_leader) {
                const int e_cur   = sh.meta[0];
                const int beg_cur = sh.meta[1] + m_off;
                const int nb_cur  = sh.meta[3];
                if (k128 + 1 < k_iters) {
                    const int nds = ds ^ 1;
                    const uint32_t ndf    = df_base + static_cast<uint32_t>(nds << 3);
                    const uint32_t nd_off = static_cast<uint32_t>(nds << 13);
                    const int32_t nk_byte = (k128 + 1) << 6;
                    mbarrier_arrive_expect_tx(ndf, 16384u);
                    tma_load_2d(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.a[0][0][0])) + nd_off, &tmap_m,  nk_byte, beg_cur, ndf);
                    tma_load_3d(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.b[0][0][0])) + nd_off, &tmap_wd, nk_byte, nb_cur, e_cur, ndf);
                }
                if (sub_k == 0 && (k128 + 2 < k_iters)) {
                    const int nss = ss ^ 1;
                    const uint32_t nsf    = df_base + 16u + static_cast<uint32_t>(nss << 3);
                    const uint32_t ns_off = static_cast<uint32_t>(nss << 11);
                    const int32_t ns_byte = ((k128 + 2) >> 1) << 4;
                    mbarrier_arrive_expect_tx(nsf, 4096u);
                    tma_load_2d(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sa[0][0][0])) + ns_off, &tmap_ms,  ns_byte, beg_cur, nsf);
                    tma_load_3d(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sb[0][0][0])) + ns_off, &tmap_wsd, ns_byte, nb_cur, e_cur, nsf);
                }
            }

            const uint32_t d_off    = static_cast<uint32_t>(ds << 13);
            const uint32_t a_k0_cur = a_s0_k0 + d_off;
            const uint32_t b_k0_cur = b_s0_k0 + d_off;
            const uint32_t s_off    = static_cast<uint32_t>(ss << 11) + static_cast<uint32_t>(sub_k << 3);
            const uint32_t sa_cur   = sa_s0 + s_off;
            const uint32_t sb_cur   = sb_s0 + s_off;

            uint32_t a[2][4];
            uint32_t sa[2];
            uint32_t b_buf[2][2][2];
            uint32_t sb_buf[2][2];

            // kh = 0
            ldmatrix_x4_imm<0u>(a[0], a_k0_cur);    sa[0] = lds_u32_imm<0u>(sa_cur);
            ldmatrix_x4_imm<1024u>(a[1], a_k0_cur); sa[1] = lds_u32_imm<256u>(sa_cur);

            ldmatrix_x4_pair_imm<0u>(b_buf[0][0], b_buf[0][1], b_k0_cur);
            sb_buf[0][0] = lds_u32_imm<0u>(sb_cur);
            sb_buf[0][1] = lds_u32_imm<128u>(sb_cur);

            ldmatrix_x4_pair_imm<1024u>(b_buf[1][0], b_buf[1][1], b_k0_cur);
            sb_buf[1][0] = lds_u32_imm<256u>(sb_cur);
            sb_buf[1][1] = lds_u32_imm<384u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][0], a[0], b_buf[0][0], sa[0], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[1][0], a[1], b_buf[0][0], sa[1], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[0][1], a[0], b_buf[0][1], sa[0], sb_buf[0][1]);
            mma_nvfp4_m16n8k64(dd[1][1], a[1], b_buf[0][1], sa[1], sb_buf[0][1]);

            ldmatrix_x4_pair_imm<2048u>(b_buf[0][0], b_buf[0][1], b_k0_cur);
            sb_buf[0][0] = lds_u32_imm<512u>(sb_cur);
            sb_buf[0][1] = lds_u32_imm<640u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][2], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[1][2], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[0][3], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
            mma_nvfp4_m16n8k64(dd[1][3], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);

            ldmatrix_x4_pair_imm<3072u>(b_buf[1][0], b_buf[1][1], b_k0_cur);
            sb_buf[1][0] = lds_u32_imm<768u>(sb_cur);
            sb_buf[1][1] = lds_u32_imm<896u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][4], a[0], b_buf[0][0], sa[0], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[1][4], a[1], b_buf[0][0], sa[1], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[0][5], a[0], b_buf[0][1], sa[0], sb_buf[0][1]);
            mma_nvfp4_m16n8k64(dd[1][5], a[1], b_buf[0][1], sa[1], sb_buf[0][1]);

            const uint32_t b_k1_cur = b_k0_cur ^ 32u;
            const uint32_t a_k1_cur = a_k0_cur ^ 32u;
            ldmatrix_x4_pair_imm<0u>(b_buf[0][0], b_buf[0][1], b_k1_cur);
            sb_buf[0][0] = lds_u32_imm<4u>(sb_cur);
            sb_buf[0][1] = lds_u32_imm<132u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][6], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[0][7], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
            ldmatrix_x4_imm<0u>(a[0], a_k1_cur);    sa[0] = lds_u32_imm<4u>(sa_cur);
            mma_nvfp4_m16n8k64(dd[1][6], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[1][7], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);
            ldmatrix_x4_imm<1024u>(a[1], a_k1_cur); sa[1] = lds_u32_imm<260u>(sa_cur);

            // kh = 1
            ldmatrix_x4_pair_imm<1024u>(b_buf[1][0], b_buf[1][1], b_k1_cur);
            sb_buf[1][0] = lds_u32_imm<260u>(sb_cur);
            sb_buf[1][1] = lds_u32_imm<388u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][0], a[0], b_buf[0][0], sa[0], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[1][0], a[1], b_buf[0][0], sa[1], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[0][1], a[0], b_buf[0][1], sa[0], sb_buf[0][1]);
            mma_nvfp4_m16n8k64(dd[1][1], a[1], b_buf[0][1], sa[1], sb_buf[0][1]);

            ldmatrix_x4_pair_imm<2048u>(b_buf[0][0], b_buf[0][1], b_k1_cur);
            sb_buf[0][0] = lds_u32_imm<516u>(sb_cur);
            sb_buf[0][1] = lds_u32_imm<644u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][2], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[1][2], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[0][3], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
            mma_nvfp4_m16n8k64(dd[1][3], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);

            ldmatrix_x4_pair_imm<3072u>(b_buf[1][0], b_buf[1][1], b_k1_cur);
            sb_buf[1][0] = lds_u32_imm<772u>(sb_cur);
            sb_buf[1][1] = lds_u32_imm<900u>(sb_cur);
            mma_nvfp4_m16n8k64(dd[0][4], a[0], b_buf[0][0], sa[0], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[1][4], a[1], b_buf[0][0], sa[1], sb_buf[0][0]);
            mma_nvfp4_m16n8k64(dd[0][5], a[0], b_buf[0][1], sa[0], sb_buf[0][1]);
            mma_nvfp4_m16n8k64(dd[1][5], a[1], b_buf[0][1], sa[1], sb_buf[0][1]);

            mma_nvfp4_m16n8k64(dd[0][6], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[1][6], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
            mma_nvfp4_m16n8k64(dd[0][7], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
            mma_nvfp4_m16n8k64(dd[1][7], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);

            __syncthreads();
        }

        const int e_ep    = sh.meta[0];
        const int beg     = sh.meta[1] + m_off;
        const int rem_mc  = sh.meta[2] - m_off;
        const int mc      = (rem_mc < 128) ? rem_mc : 128;
        const int nb_ep   = sh.meta[3];
        const int nidx_ep = sh.meta[4];
        const float s2d   = Wd_s2[e_ep];

        if constexpr (!WRITE_OUT_SLOTS) {
            if (tid < 128) {
                sh.u.epi.tids[tid] = (tid < mc) ? tok_ids[beg + tid] : -1;
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm * 32 + mi * 16 + g;
            const int r1 = r0 + 8;
            const float tw0 = (r0 < mc) ? (tok_weights[beg + r0] * s2d) : 0.0f;
            const float tw1 = (r1 < mc) ? (tok_weights[beg + r1] * s2d) : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int col2 = wn * 32 + ni * 4 + t;
                __nv_bfloat162 b01 = __floats2bfloat162_rn(dd[mi][ni][0] * tw0, dd[mi][ni][1] * tw0);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(dd[mi][ni][2] * tw1, dd[mi][ni][3] * tw1);
                *reinterpret_cast<__nv_bfloat162*>(&sh.u.epi.buf[r0][col2]) = b01;
                *reinterpret_cast<__nv_bfloat162*>(&sh.u.epi.buf[r1][col2]) = b23;
            }
        }
        __syncthreads();

        if constexpr (WRITE_OUT_SLOTS) {
            const int o_stride = (out_stride > 0) ? out_stride : H;
            const int o_nblock = (out_stride > 0) ? (nidx_ep * 128) : nb_ep;
            const bool y_aligned16 = ((reinterpret_cast<uintptr_t>(Y_moe_bf16) & 15u) == 0u);
            if (y_aligned16 && (o_stride & 7) == 0 && nb_ep + 128 <= H && o_nblock + 128 <= o_stride) {
                const int hl   = lane & 15;
                const int half = lane >> 4;
                const int c_u4 = o_nblock + hl * 8;
                for (int row = warp * 2 + half; row < mc; row += 16) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&sh.u.epi.buf[row][hl * 4]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                    *reinterpret_cast<uint4*>(dst_row + c_u4) = v;
                }
            } else {
                const int c0  = nb_ep + lane * 2;
                const int c1  = c0 + 64;
                const int oc0 = o_nblock + lane * 2;
                const int oc1 = oc0 + 64;
                const bool ok_c0 = (c0 + 1 < H) && (oc0 + 1 < o_stride);
                const bool ok_c1 = (c1 + 1 < H) && (oc1 + 1 < o_stride);
                for (int row = warp; row < mc; row += 8) {
                    const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&sh.u.epi.buf[row][lane]);
                    const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&sh.u.epi.buf[row][32 + lane]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                    if (ok_c0) *reinterpret_cast<__nv_bfloat162*>(dst_row + oc0) = v0;
                    if (ok_c1) *reinterpret_cast<__nv_bfloat162*>(dst_row + oc1) = v1;
                }
            }
        } else {
            const int c0 = nb_ep + lane * 2;
            const int c1 = c0 + 64;
            const bool ok_c0 = (c0 + 1 < H);
            const bool ok_c1 = (c1 + 1 < H);
            for (int row = warp; row < mc; row += 8) {
                const int tok = sh.u.epi.tids[row];
                if (tok >= 0) {
                    const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&sh.u.epi.buf[row][lane]);
                    const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&sh.u.epi.buf[row][32 + lane]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(tok) * H;
                    if (ok_c0) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c0), v0);
                    if (ok_c1) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c1), v1);
                }
            }
        }
    }
}

inline bool optc_moe_tma_gu_async_mbar() noexcept {
    static const bool en = []() -> bool {
        const char* v = std::getenv("OPTC_MOE_TMA_GU_ASYNC_MBAR");
        if (!v || !*v) return false;
        return std::atoi(v) != 0;
    }();
    return en;
}

inline bool optc_moe_tma_down_2cta() noexcept {
    static const bool en = []() -> bool {
        const char* v = std::getenv("OPTC_MOE_TMA_DOWN_2CTA");
        if (!v || !*v) return false;
        return std::atoi(v) != 0;
    }();
    return en;
}

// ============================================================================
// Dynamic SMEM Configuration (Thread-Safe, Per-Device, Capture-Safe) & Launchers
// ============================================================================
inline bool ensure_moe_tma_smem_configured(int dev, cudaStream_t stream = nullptr) noexcept {
    static std::atomic<uint64_t> configured_mask{0ULL};
    const bool trackable = (dev >= 0 && dev < 64);
    const uint64_t bit = trackable ? (1ULL << static_cast<unsigned>(dev)) : 0ULL;
    if (trackable && (configured_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
        return true;
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
    bool ok = true;
    ok &= (cudaFuncSetAttribute(moe_nvfp4_tma_gu_swiglu_bm128_bn128_1t_3s_kernel,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(kSmemMoeGuTma)) == cudaSuccess);
    ok &= (cudaFuncSetAttribute(moe_nvfp4_tma_gu_swiglu_bm128_bn128_1t_3s_kernel,
                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared) == cudaSuccess);
    ok &= (cudaFuncSetAttribute(moe_nvfp4_tma_down_bm128_bn128_1t_3s_kernel<true>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(kSmemMoeDownTma)) == cudaSuccess);
    ok &= (cudaFuncSetAttribute(moe_nvfp4_tma_down_bm128_bn128_1t_3s_kernel<true>,
                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared) == cudaSuccess);
    ok &= (cudaFuncSetAttribute(moe_nvfp4_tma_down_bm128_bn128_1t_3s_kernel<false>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(kSmemMoeDownTma)) == cudaSuccess);
    ok &= (cudaFuncSetAttribute(moe_nvfp4_tma_down_bm128_bn128_1t_3s_kernel<false>,
                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared) == cudaSuccess);
    if (ok && trackable) configured_mask.fetch_or(bit, std::memory_order_release);
    return ok;
}

inline bool launch_moe_nvfp4_tma_gu_1t(
    const uint32_t* X_q4_hi, const uint8_t* X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    int max_tiles, int E, int H, int I,
    cudaStream_t stream, bool swizzle_l2
) noexcept {
    if (max_tiles <= 0 || E <= 0 || H <= 0 || I <= 0) return false;
    if ((H & 511) != 0 || (I & 127) != 0) return false;
    if (X_q4_hi == nullptr || X_s1_hi == nullptr || Wg_s2 == nullptr || Wu_s2 == nullptr ||
        active_exp == nullptr || tok_offsets == nullptr || tok_ids == nullptr ||
        tiles == nullptr || d_n_tiles == nullptr || M_q4_hi == nullptr || M_s1_hi == nullptr) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(X_q4_hi) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(X_s1_hi) & 7u)  != 0u ||
        (reinterpret_cast<uintptr_t>(M_q4_hi) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(M_s1_hi) & 1u)  != 0u) {
        return false;
    }
    int dev = 0;
    if (!device_supports_tma_sm120(&dev) || !ensure_moe_tma_smem_configured(dev, stream)) return false;

    CUtensorMap tmap_bg{}, tmap_bu{}, tmap_sbg{}, tmap_sbu{};
    const uint64_t h_q4_bytes = static_cast<uint64_t>(H) >> 1;
    const uint64_t h_s1_bytes = static_cast<uint64_t>(H) >> 4;
    if (!get_cached_tma_3d(tmap_bg,  dev, Wg_q4, h_q4_bytes, static_cast<uint64_t>(I), static_cast<uint64_t>(E), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
    if (!get_cached_tma_3d(tmap_bu,  dev, Wu_q4, h_q4_bytes, static_cast<uint64_t>(I), static_cast<uint64_t>(E), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
    if (!get_cached_tma_3d(tmap_sbg, dev, Wg_s1, h_s1_bytes, static_cast<uint64_t>(I), static_cast<uint64_t>(E), 32u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE)) return false;
    if (!get_cached_tma_3d(tmap_sbu, dev, Wu_s1, h_s1_bytes, static_cast<uint64_t>(I), static_cast<uint64_t>(E), 32u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE)) return false;

    const dim3 grid(static_cast<unsigned int>((I + 127) >> 7), static_cast<unsigned int>(max_tiles));
    const bool async_mbar = optc_moe_tma_gu_async_mbar();
    moe_nvfp4_tma_gu_swiglu_bm128_bn128_1t_3s_kernel<<<grid, 384, kSmemMoeGuTma, stream>>>(
        tmap_bg, tmap_bu, tmap_sbg, tmap_sbu,
        X_q4_hi, X_s1_hi, Wg_s2, Wu_s2,
        active_exp, tok_offsets, tok_ids, tiles, d_n_tiles,
        M_q4_hi, M_s1_hi, H, I, swizzle_l2, async_mbar);
    return true; // Never fall back after kernel submission (prevents double-launch on unrelated sticky CUDA error)
}

inline bool launch_moe_nvfp4_tma_down_1t(
    const uint32_t* M_q4_hi, const uint8_t* M_s1_hi,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    __nv_bfloat16* Y_moe_bf16,
    int max_tiles, int M_total, int E, int H, int I,
    cudaStream_t stream, bool swizzle_l2, bool write_out_slots, int h_beg, int out_stride
) noexcept {
    if (max_tiles <= 0 || M_total <= 0 || E <= 0 || H <= 0 || I <= 0) return false;
    if ((I & 255) != 0 || (H & 127) != 0 || h_beg < 0 || out_stride < 0 || (h_beg & 127) != 0) return false;
    if (Wd_s2 == nullptr || active_exp == nullptr || tok_offsets == nullptr || tok_ids == nullptr ||
        tok_weights == nullptr || tiles == nullptr || d_n_tiles == nullptr || Y_moe_bf16 == nullptr) {
        return false;
    }
    int dev = 0;
    if (!device_supports_tma_sm120(&dev)) return false;

    const uint64_t i_q4_bytes = static_cast<uint64_t>(I) >> 1;
    const uint64_t i_s1_bytes = static_cast<uint64_t>(I) >> 4;
    const int h_span = (write_out_slots && out_stride > 0) ? out_stride : H;
    const dim3 grid(static_cast<unsigned int>((h_span + 127) >> 7), static_cast<unsigned int>(max_tiles));

    // Wave Z7-1b: Prefer 2-CTA/SM 40.1 KiB 2D+3D TMA Down for short-K experts (I <= 1024, e.g. Qwen4 I=512)!
    const bool prefer_2cta = optc_moe_tma_down_2cta() && (I <= 1024);
    if (prefer_2cta) {
        CUtensorMap tmap_m{}, tmap_ms{}, tmap_wd{}, tmap_wsd{};
        if (get_cached_tma_2d(tmap_m,   dev, M_q4_hi, i_q4_bytes, static_cast<uint64_t>(M_total), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B) &&
            get_cached_tma_2d(tmap_ms,  dev, M_s1_hi, i_s1_bytes, static_cast<uint64_t>(M_total), 16u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE) &&
            get_cached_tma_3d(tmap_wd,  dev, Wd_q4,   i_q4_bytes, static_cast<uint64_t>(H), static_cast<uint64_t>(E), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B) &&
            get_cached_tma_3d(tmap_wsd, dev, Wd_s1,   i_s1_bytes, static_cast<uint64_t>(H), static_cast<uint64_t>(E), 16u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE)) {
            if (write_out_slots) {
                moe_nvfp4_tma_down_bm128_bn128_1t_2s_2cta_kernel<true><<<grid, 256, 0, stream>>>(
                    tmap_m, tmap_ms, tmap_wd, tmap_wsd,
                    Wd_s2, active_exp, tok_offsets, tok_ids, tok_weights,
                    tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
            } else {
                moe_nvfp4_tma_down_bm128_bn128_1t_2s_2cta_kernel<false><<<grid, 256, 0, stream>>>(
                    tmap_m, tmap_ms, tmap_wd, tmap_wsd,
                    Wd_s2, active_exp, tok_offsets, tok_ids, tok_weights,
                    tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
            }
            return true;
        }
    }

    if ((I & 511) != 0 || !ensure_moe_tma_smem_configured(dev, stream)) return false;

    CUtensorMap tmap_m{}, tmap_ms{}, tmap_wd{}, tmap_wsd{};
    if (!get_cached_tma_2d(tmap_m,   dev, M_q4_hi, i_q4_bytes, static_cast<uint64_t>(M_total), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
    if (!get_cached_tma_2d(tmap_ms,  dev, M_s1_hi, i_s1_bytes, static_cast<uint64_t>(M_total), 32u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE)) return false;
    if (!get_cached_tma_3d(tmap_wd,  dev, Wd_q4,   i_q4_bytes, static_cast<uint64_t>(H), static_cast<uint64_t>(E), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
    if (!get_cached_tma_3d(tmap_wsd, dev, Wd_s1,   i_s1_bytes, static_cast<uint64_t>(H), static_cast<uint64_t>(E), 32u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE)) return false;

    if (write_out_slots) {
        moe_nvfp4_tma_down_bm128_bn128_1t_3s_kernel<true><<<grid, 384, kSmemMoeDownTma, stream>>>(
            tmap_m, tmap_ms, tmap_wd, tmap_wsd,
            Wd_s2, active_exp, tok_offsets, tok_ids, tok_weights,
            tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
    } else {
        moe_nvfp4_tma_down_bm128_bn128_1t_3s_kernel<false><<<grid, 384, kSmemMoeDownTma, stream>>>(
            tmap_m, tmap_ms, tmap_wd, tmap_wsd,
            Wd_s2, active_exp, tok_offsets, tok_ids, tok_weights,
            tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
    }
    return true; // Never fall back after kernel submission (prevents 2x atomicAdd corruption on sticky CUDA error)
}

} // namespace moe_tma_detail
} // namespace optc::kernels
