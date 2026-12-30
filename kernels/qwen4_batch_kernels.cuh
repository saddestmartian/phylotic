#pragma once
// Phylotic v3 D1 Phase 3 — Blackwell `sm_120a` Qwen4 Continuous Batching (`c=2..64`) Kernels
// (`kernels/qwen4_batch_kernels.cuh`)
//
// Self-contained header (`namespace optc::kernels::q4_batch`):
//   - ALL `__global__` kernels are `static __global__` and ALL host launchers are `inline`
//     (zero LNK2005 duplicate symbols under `-rdc=false` across both
//     `src/runners/qwen4_batch_kernels.cu` and `tests/test_qwen4_batch_parity.cu`).
//   - Hard PTXAS/SASS invariants:
//       * 0 bytes spill stores, 0 bytes spill loads, 0 bytes stack frame
//       * <= 48 KiB static SMEM per CTA across all kernels
//       * 0 `[R+UR]` indexed register-indirect SASS instructions
//   - Hard Semantic invariants:
//       * Dummy-row invariance (`row_to_slot[r] < 0` / `emit_slot_id[e] < 0` never reads
//         `d_slot_ptrs[slot]` or `d_block_tables[slot * ...]`)
//       * Zero BF16 7-bit dot truncation in QSA attention (exact FP32 / INT32 `__dp4a`)
//       * Exact solo parity on PLE dilation (3 & 4), GDN paired-row FP32 + USE_SIGMOID + DO_WHT64,
//         QSA BF16/K8V8/K4V4 + FUSE_H64_ROT + per-row dense bypass, K4V4 rolling FP16 tail
//         migration, and `sampler.cuh` Philox4x32-10 Gumbel-max + min_p/top_p/top_k/penalties.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace optc::kernels::q4_batch {

// ============================================================================
// Compile-Time Constants & Contract POD Descriptors (ABI-checked in .cu)
// ============================================================================
static constexpr int kQwen4BatchMaxSlots           = 64;
static constexpr int kQwen4BatchMaxSubTensors      = 4;
static constexpr int kQwen4BatchMaxTokBudget       = 4096;
static constexpr int kQwen4BatchKvPageTokens       = 512;
static constexpr int kQwen4BatchIdxBlockTokens     = 4;
static constexpr int kQwen4BatchIdxBlocksPerPage   = 128;
static constexpr int kQwen4BatchIdxBudgetBlocks    = 512;
static constexpr int kQwen4BatchIdxScoreTileRows   = 64;
static constexpr int kQwen4BatchGraphPenEntriesCap = 65536;
static constexpr int kQwen4BatchSamplerStage1Blks  = 64;
static constexpr int kQwen4BatchSamplerMaxTopK     = 64;
static constexpr int kQwen4BatchNumBuckets         = 11;
static constexpr int kQwen4BatchBuckets[kQwen4BatchNumBuckets] = {
    1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64
};

enum Qwen4BatchKvMode : int32_t {
    QWEN4_KV_BF16 = 0,
    QWEN4_KV_K8V8 = 1,
    QWEN4_KV_K4V4 = 2,
};

// ABI-identical mirror of `optc::PagedKvDeviceView` (`include/optc/paged_kv_pool.hpp`).
struct Qwen4BatchQsaKvDesc {
    uint8_t* pool_base          = nullptr;
    int32_t* d_block_tables     = nullptr;
    int32_t  bt_stride          = 0;
    int32_t  max_slots          = 0;
    int32_t  num_layers         = 0;
    int32_t  page_tokens        = kQwen4BatchKvPageTokens;
    int32_t  num_sub_tensors    = 0;
    uint64_t page_stride_bytes  = 0;
    uint64_t layer_stride_bytes = 0;
    uint64_t sub_offsets[kQwen4BatchMaxSubTensors] = {0, 0, 0, 0};
    uint64_t sub_bytes[kQwen4BatchMaxSubTensors]   = {0, 0, 0, 0};

    __host__ __device__ inline int32_t lookup_page(int32_t slot_id, int32_t logical_page) const noexcept {
        return d_block_tables[static_cast<size_t>(slot_id) * static_cast<size_t>(bt_stride) +
                              static_cast<size_t>(logical_page)];
    }

    __host__ __device__ inline uint8_t* page_sub_ptr(
        int32_t phys_page, int32_t layer_idx, int32_t sub_idx
    ) const noexcept {
        return pool_base
             + static_cast<size_t>(phys_page) * static_cast<size_t>(page_stride_bytes)
             + static_cast<size_t>(layer_idx) * static_cast<size_t>(layer_stride_bytes)
             + static_cast<size_t>(sub_offsets[sub_idx]);
    }
};

struct Qwen4BatchStateSlabDesc {
    void* const* d_slot_ptrs           = nullptr;
    size_t       off_gdn_S             = 0;
    size_t       gdn_s_layer_bytes     = 0;
    size_t       off_gdn_conv          = 0;
    size_t       gdn_conv_layer_bytes  = 0;
    size_t       off_ple_conv          = 0;
    size_t       off_idx_k_raw         = 0;
    size_t       idx_k_raw_layer_bytes = 0;
    int32_t      n_gdn_layers          = 0;
    int32_t      n_qsa_layers          = 0;
    int32_t      max_slots             = kQwen4BatchMaxSlots;
    int32_t      gdn_s_fp16            = 0;

    __device__ __forceinline__ float* gdn_s_ptr(int32_t slot_id, int32_t gdn_layer_idx) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot_id]);
        return reinterpret_cast<float*>(
            base + off_gdn_S + static_cast<size_t>(gdn_layer_idx) * gdn_s_layer_bytes);
    }

    __device__ __forceinline__ __half* gdn_s_fp16_ptr(int32_t slot_id, int32_t gdn_layer_idx) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot_id]);
        return reinterpret_cast<__half*>(
            base + off_gdn_S + static_cast<size_t>(gdn_layer_idx) * gdn_s_layer_bytes);
    }

    __device__ __forceinline__ __nv_bfloat16* gdn_conv_ptr(int32_t slot_id, int32_t gdn_layer_idx) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot_id]);
        return reinterpret_cast<__nv_bfloat16*>(
            base + off_gdn_conv + static_cast<size_t>(gdn_layer_idx) * gdn_conv_layer_bytes);
    }

    __device__ __forceinline__ __nv_bfloat16* ple_conv_ptr(int32_t slot_id) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot_id]);
        return reinterpret_cast<__nv_bfloat16*>(base + off_ple_conv);
    }

    __device__ __forceinline__ float* idx_k_raw_ptr(int32_t slot_id, int32_t qsa_layer_idx) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot_id]);
        return reinterpret_cast<float*>(
            base + off_idx_k_raw + static_cast<size_t>(qsa_layer_idx) * idx_k_raw_layer_bytes);
    }
};

struct Qwen4BatchSampleParamsDevice {
    float    temperature        = 0.0f;
    float    top_p              = 1.0f;
    float    min_p              = 0.0f;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    float    repetition_penalty = 1.0f;
    int32_t  top_k              = 1;
    int32_t  pos                = 0;
    uint64_t seed               = 0ULL;
};

struct Qwen4SparsePenaltyEntry {
    int32_t token_id = -1;
    int32_t count    = 0;
};

struct Qwen4BatchSparsePenalties {
    const Qwen4SparsePenaltyEntry* entries     = nullptr;
    const int32_t*                 row_offsets = nullptr;
    const int32_t*                 use_pen     = nullptr;
};

struct Qwen4SoloQsaLayerSrc {
    const uint8_t* kv_a         = nullptr;
    const uint8_t* kv_b         = nullptr;
    const int32_t* idx_k_i8     = nullptr;
    const float*   idx_k_sc     = nullptr;
    const float*   idx_k_raw    = nullptr;
    const __half*  k4_k_tail    = nullptr;
    const __half*  k4_v_tail    = nullptr;
    const int32_t* k4_tail_pids = nullptr;
};

struct Qwen4BatchColdKvDesc {
    uint8_t*         d_hot_kv      = nullptr;
    float*           d_hot_sc      = nullptr;
    uint8_t*         d_host_kv_uva = nullptr;
    float*           d_host_sc_uva = nullptr;
    const int32_t*   d_blk_to_slot = nullptr;
    int32_t          hot_cap       = 0;
    int32_t          max_blocks    = 0;
    int32_t          Hkv           = 2;
    Qwen4BatchKvMode kv_mode       = QWEN4_KV_K8V8;
};

// ============================================================================
// Internal Device & Host Helpers (Zero Spills, Zero Local Memory)
// ============================================================================
namespace detail {

static constexpr size_t kAlignBytes = 256ULL;
static constexpr int    kQsaHeadDim = 256;
static constexpr int    kQsaNRot    = 64;
static constexpr int    kTopkHiBits = 9;
static constexpr int    kTopkLoBits = 7;
static constexpr int    kTopkHiBins = 1 << kTopkHiBits; // 512
static constexpr int    kTopkLoBins = 1 << kTopkLoBits; // 128
static constexpr int    kTopkMaxCand = 2048;

constexpr inline size_t align_up_256(size_t n) noexcept {
    return (n + (kAlignBytes - 1ULL)) & ~(kAlignBytes - 1ULL);
}

struct SplitScratchViews {
    float* part_m;
    float* part_l;
    float* part_o;
};

inline size_t qsa_split_scratch_bytes_for(int max_rows, int Hq, int max_splits) noexcept {
    if (max_rows <= 0 || Hq <= 0 || max_splits <= 0) return 0ULL;
    const size_t ts       = static_cast<size_t>(max_rows) * static_cast<size_t>(max_splits);
    const size_t ml_bytes = align_up_256(ts * static_cast<size_t>(Hq) * sizeof(float));
    const size_t o_bytes  = align_up_256(ts * static_cast<size_t>(Hq) * static_cast<size_t>(kQsaHeadDim) * sizeof(float));
    return ml_bytes * 2ULL + o_bytes;
}

inline int max_qsa_splits_fitting(int n_rows, int Hq, size_t scratch_bytes, int cap_splits) noexcept {
    if (n_rows <= 0 || Hq <= 0 || scratch_bytes < 768ULL || cap_splits <= 1) return 1;
    const size_t per_s = static_cast<size_t>(n_rows) * static_cast<size_t>(Hq) *
                         (2ULL + static_cast<size_t>(kQsaHeadDim)) * sizeof(float);
    if (per_s == 0ULL) return 1;
    size_t s = scratch_bytes / per_s;
    if (s > static_cast<size_t>(cap_splits)) s = static_cast<size_t>(cap_splits);
    while (s > 1ULL && qsa_split_scratch_bytes_for(n_rows, Hq, static_cast<int>(s)) > scratch_bytes) {
        --s;
    }
    return (s < 1ULL) ? 1 : static_cast<int>(s);
}

inline SplitScratchViews bind_qsa_split_scratch(void* base, int n_rows, int Hq, int S) noexcept {
    const size_t ts       = static_cast<size_t>(n_rows) * static_cast<size_t>(S);
    const size_t ml_bytes = align_up_256(ts * static_cast<size_t>(Hq) * sizeof(float));
    uint8_t* p = static_cast<uint8_t*>(base);
    SplitScratchViews v;
    v.part_m = reinterpret_cast<float*>(p);
    v.part_l = reinterpret_cast<float*>(p + ml_bytes);
    v.part_o = reinterpret_cast<float*>(p + ml_bytes * 2ULL);
    return v;
}

__device__ __forceinline__ int qsa_compute_s_eff(int total_blks, int S_launch) {
    if (S_launch <= 1 || total_blks <= 64) return 1;
    int s_eff = (total_blks + 15) >> 4;
    if (s_eff > S_launch) s_eff = S_launch;
    if (s_eff < 1) s_eff = 1;
    return s_eff;
}

__device__ __forceinline__ void store_release_sys_s32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile int32_t*>(ptr) = val;
#endif
}

// Branchless register-only 12-element selector (avoids local memory / `[R+UR]` for generic dilation!)
__device__ __forceinline__ float select12(
    float h0, float h1, float h2, float h3,
    float h4, float h5, float h6, float h7,
    float h8, float h9, float h10, float h11,
    int idx
) {
    const float lo = (idx < 4)
        ? ((idx < 2) ? ((idx == 0) ? h0 : h1) : ((idx == 2) ? h2 : h3))
        : ((idx < 6) ? ((idx == 4) ? h4 : h5) : ((idx == 6) ? h6 : h7));
    const float hi = (idx < 10)
        ? ((idx == 8) ? h8 : h9)
        : ((idx == 10) ? h10 : h11);
    return (idx < 8) ? lo : hi;
}

// In-warp normalized H256 across 32 lanes x 8 consecutive dims/lane (ZERO SMEM, matches `qsa_k4v4.cuh`)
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
    const float sc = 0.0625f * extra_scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
}

// In-warp normalized H64 across 4 independent 8-lane quarters (8 dims/lane, ZERO SMEM)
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
    const float sc = 0.125f * extra_scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
}

// In-warp normalized (H4 (x) I_64) == H64(H256(x)) (ZERO SMEM, matches `qsa_k4v4.cuh`)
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
    const float sc = 0.5f * extra_scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
}

// Exact MSE-optimal Gaussian-clipped symmetric INT4 scale matching `qsa_k4v4.cuh`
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
    const float rms     = sqrtf(sum2 * (1.0f / 256.0f));
    const float eff_max = (amax <= 4.0f * rms) ? fminf(amax, 2.55f * rms) : amax;
    return fmaxf(eff_max * (1.0f / 7.0f), 1e-12f);
}

// Exact offset-8 interleaved nibble pack matching `qsa_k4v4.cuh`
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

// LDG.256 helper for sm_120a (clean int4/uint4 fallback on earlier arches)
struct alignas(32) u256_t {
    uint4 a;
    uint4 b;
};

__device__ __forceinline__ u256_t ldg256_u256(const u256_t* __restrict__ ptr) {
    u256_t out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.v4.u64 {%0, %1, %2, %3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    out.a.x = static_cast<uint32_t>(r0);
    out.a.y = static_cast<uint32_t>(r0 >> 32);
    out.a.z = static_cast<uint32_t>(r1);
    out.a.w = static_cast<uint32_t>(r1 >> 32);
    out.b.x = static_cast<uint32_t>(r2);
    out.b.y = static_cast<uint32_t>(r2 >> 32);
    out.b.z = static_cast<uint32_t>(r3);
    out.b.w = static_cast<uint32_t>(r3 >> 32);
#else
    out.a = __ldg(&ptr->a);
    out.b = __ldg(&ptr->b);
#endif
    return out;
}

__device__ __forceinline__ void ldg256_i32x8(const int32_t* __restrict__ ptr, int32_t (&out)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    out[0] = static_cast<int32_t>(static_cast<uint32_t>(r0));
    out[1] = static_cast<int32_t>(static_cast<uint32_t>(r0 >> 32));
    out[2] = static_cast<int32_t>(static_cast<uint32_t>(r1));
    out[3] = static_cast<int32_t>(static_cast<uint32_t>(r1 >> 32));
    out[4] = static_cast<int32_t>(static_cast<uint32_t>(r2));
    out[5] = static_cast<int32_t>(static_cast<uint32_t>(r2 >> 32));
    out[6] = static_cast<int32_t>(static_cast<uint32_t>(r3));
    out[7] = static_cast<int32_t>(static_cast<uint32_t>(r3 >> 32));
#else
    const int4 v0 = __ldg(reinterpret_cast<const int4*>(ptr));
    const int4 v1 = __ldg(reinterpret_cast<const int4*>(ptr + 4));
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
#endif
}

__device__ __forceinline__ void ldg256_u32x8(const uint32_t* __restrict__ ptr, uint4& vu0, uint4& vu1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    vu0.x = static_cast<uint32_t>(r0);
    vu0.y = static_cast<uint32_t>(r0 >> 32);
    vu0.z = static_cast<uint32_t>(r1);
    vu0.w = static_cast<uint32_t>(r1 >> 32);
    vu1.x = static_cast<uint32_t>(r2);
    vu1.y = static_cast<uint32_t>(r2 >> 32);
    vu1.z = static_cast<uint32_t>(r3);
    vu1.w = static_cast<uint32_t>(r3 >> 32);
#else
    vu0 = __ldg(reinterpret_cast<const uint4*>(ptr));
    vu1 = __ldg(reinterpret_cast<const uint4*>(ptr + 4));
#endif
}

// Exact FP16 sortable key conversions matching `qsa_topk_z2_single_reg_kernel`
__device__ __forceinline__ uint16_t half_bits_to_sortable_u16(uint16_t h) {
    if (h == 0x8000u) return 0x8000u;
    return (h & 0x8000u) ? static_cast<uint16_t>(~h) : static_cast<uint16_t>(h ^ 0x8000u);
}

__device__ __forceinline__ uint32_t half2_bits_to_sortable_u16x2(uint32_t w) {
    const uint32_t s = w & 0x80008000u;
    const uint32_t m = (s - (s >> 15)) | 0x80008000u;
    const uint32_t k = w ^ m;
    const uint32_t is_neg0 = (~k) & ((k & 0x7FFF7FFFu) + 0x00010001u) & 0x80008000u;
    return k + (is_neg0 >> 15);
}

__device__ __forceinline__ uint32_t hmax_u16x2(uint32_t ab) {
    return max(ab & 0xFFFFu, ab >> 16);
}

__device__ __forceinline__ uint32_t extract_u16_from_u4(
    uint32_t k01, uint32_t k23, uint32_t k45, uint32_t k67, int j
) {
    const uint32_t w = (j < 4) ? ((j < 2) ? k01 : k23) : ((j < 6) ? k45 : k67);
    return (j & 1) ? (w >> 16) : (w & 0xFFFFu);
}

__device__ __forceinline__ uint32_t ge_mask_u4(
    uint32_t k01, uint32_t k23, uint32_t k45, uint32_t k67, uint32_t thresh
) {
    uint32_t m = 0u;
    if ((k01 & 0xFFFFu) >= thresh) m |= 1u;
    if ((k01 >> 16)     >= thresh) m |= 2u;
    if ((k23 & 0xFFFFu) >= thresh) m |= 4u;
    if ((k23 >> 16)     >= thresh) m |= 8u;
    if ((k45 & 0xFFFFu) >= thresh) m |= 16u;
    if ((k45 >> 16)     >= thresh) m |= 32u;
    if ((k67 & 0xFFFFu) >= thresh) m |= 64u;
    if ((k67 >> 16)     >= thresh) m |= 128u;
    return m;
}

__device__ __forceinline__ void hist_add_u16x2_hi9(uint32_t* __restrict__ sh_bank, uint32_t k01) {
    atomicAdd(&sh_bank[(k01 & 0xFFFFu) >> kTopkLoBits], 1u);
    atomicAdd(&sh_bank[k01 >> (16 + kTopkLoBits)],      1u);
}

__device__ __forceinline__ void hist_add_vec8_hi9(uint32_t* __restrict__ sh_bank, const uint4& v) {
    hist_add_u16x2_hi9(sh_bank, half2_bits_to_sortable_u16x2(v.x));
    hist_add_u16x2_hi9(sh_bank, half2_bits_to_sortable_u16x2(v.y));
    hist_add_u16x2_hi9(sh_bank, half2_bits_to_sortable_u16x2(v.z));
    hist_add_u16x2_hi9(sh_bank, half2_bits_to_sortable_u16x2(v.w));
}

__device__ __forceinline__ void warp_append_i32(
    bool pred, int32_t val, uint32_t* sh_cnt, int32_t* sh_dst, uint32_t cap, int lane
) {
    const unsigned m = __ballot_sync(0xffffffffu, pred);
    if (m) {
        uint32_t base = 0u;
        if (lane == 0) base = atomicAdd(sh_cnt, static_cast<uint32_t>(__popc(m)));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (pred) {
            const uint32_t idx = base + static_cast<uint32_t>(__popc(m & ((1u << lane) - 1u)));
            if (idx < cap) sh_dst[idx] = val;
        }
    }
}

__device__ __forceinline__ void block_prefix_256(
    uint32_t my_cnt, uint32_t* sh_w_sum, uint32_t* sh_w_exc, int warp, int lane,
    uint32_t& my_exc, uint32_t& tot
) {
    uint32_t w_inc = my_cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += up;
    }
    if (lane == 31) sh_w_sum[warp] = w_inc;
    __syncthreads();
    if (warp == 0) {
        const uint32_t ws = (lane < 8) ? sh_w_sum[lane] : 0u;
        uint32_t ws_inc = ws;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, ws_inc, off);
            if (lane >= off) ws_inc += up;
        }
        if (lane < 8) sh_w_exc[lane] = ws_inc - ws;
    }
    __syncthreads();
    my_exc = sh_w_exc[warp] + (w_inc - my_cnt);
    tot    = sh_w_exc[7] + sh_w_sum[7];
}

__device__ __forceinline__ void scan_lo128_warp0(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    int b0, uint32_t rem1, int lane,
    uint32_t& sh_t_lo, uint32_t& sh_gt_lo, uint32_t& sh_cnt_lo
) {
    const uint32_t s4 = c0 + c1 + c2 + c3;
    uint32_t inc4 = s4;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, inc4, off);
        if (lane >= off) inc4 += up;
    }
    const uint32_t exc4 = inc4 - s4;
    if (exc4 < rem1 && inc4 >= rem1) {
        if (exc4 + c0 >= rem1) {
            sh_t_lo = static_cast<uint32_t>(b0);     sh_gt_lo = exc4;                sh_cnt_lo = c0;
        } else if (exc4 + c0 + c1 >= rem1) {
            sh_t_lo = static_cast<uint32_t>(b0 - 1); sh_gt_lo = exc4 + c0;           sh_cnt_lo = c1;
        } else if (exc4 + c0 + c1 + c2 >= rem1) {
            sh_t_lo = static_cast<uint32_t>(b0 - 2); sh_gt_lo = exc4 + c0 + c1;      sh_cnt_lo = c2;
        } else {
            sh_t_lo = static_cast<uint32_t>(b0 - 3); sh_gt_lo = exc4 + c0 + c1 + c2; sh_cnt_lo = c3;
        }
    }
}

__device__ __forceinline__ void bitonic_sort_smem_i32_256(int32_t* __restrict__ sh_buf, int n, int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int n_pow2 = 32;
    while (n_pow2 < n) n_pow2 <<= 1;
    for (int i = n + tid; i < n_pow2; i += 256) sh_buf[i] = 0x7FFFFFFF;
    __syncthreads();

    const int n_chunks = n_pow2 >> 5;
    for (int c = warp; c < n_chunks; c += 8) {
        const int idx = (c << 5) | lane;
        int32_t v = sh_buf[idx];
        #pragma unroll 1
        for (int k = 2; k <= 16; k <<= 1) {
            const bool asc = ((lane & k) == 0);
            #pragma unroll 1
            for (int j = k >> 1; j >= 1; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                const bool keep_min = ((lane & j) == 0) ? asc : !asc;
                v = keep_min ? min(v, other) : max(v, other);
            }
        }
        {
            const bool asc32 = ((c & 1) == 0);
            #pragma unroll 1
            for (int j = 16; j >= 1; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                const bool keep_min = ((lane & j) == 0) ? asc32 : !asc32;
                v = keep_min ? min(v, other) : max(v, other);
            }
        }
        sh_buf[idx] = v;
    }
    __syncthreads();

    const int half_n = n_pow2 >> 1;
    #pragma unroll 1
    for (int k = 64; k <= n_pow2; k <<= 1) {
        #pragma unroll 1
        for (int j = k >> 1; j >= 32; j >>= 1) {
            for (int p = tid; p < half_n; p += 256) {
                const int low  = p & (j - 1);
                const int i0   = ((p - low) << 1) | low;
                const int i1   = i0 | j;
                const bool asc = ((i0 & k) == 0);
                const int32_t a  = sh_buf[i0];
                const int32_t b  = sh_buf[i1];
                const int32_t lo = min(a, b);
                const int32_t hi = max(a, b);
                sh_buf[i0] = asc ? lo : hi;
                sh_buf[i1] = asc ? hi : lo;
            }
            __syncthreads();
        }
        for (int c = warp; c < n_chunks; c += 8) {
            const int idx = (c << 5) | lane;
            int32_t v = sh_buf[idx];
            const bool asc = (((c << 5) & k) == 0);
            #pragma unroll 1
            for (int j = 16; j >= 1; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                const bool keep_min = ((lane & j) == 0) ? asc : !asc;
                v = keep_min ? min(v, other) : max(v, other);
            }
            sh_buf[idx] = v;
        }
        __syncthreads();
    }
}

// Exact Philox4x32-10 Gumbel-max RNG matching solo `kernels/sampler.cuh:554-581`!
__host__ __device__ __forceinline__ float philox4x32_10_gumbel(
    uint64_t seed, uint32_t abs_pos, uint32_t token_id
) {
    uint32_t c0 = token_id;
    uint32_t c1 = abs_pos;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0  = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1  = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const float u = (static_cast<float>(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

__device__ __forceinline__ uint32_t f32_to_sortable(float v) {
    v += 0.0f; // canonicalize -0.0f -> +0.0f
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void bitonic_sort_64_desc(
    uint32_t* sh_k, float* sh_v, int32_t* sh_i, int tid
) {
    if (tid < 64) {
        uint32_t my_k = sh_k[tid];
        float    my_v = sh_v[tid];
        int32_t  my_i = sh_i[tid];

        auto warp_bitonic = [&](int size, int start_step) {
            const bool dir_desc = ((tid & size) == 0);
            #pragma unroll
            for (int step = 16; step >= 1; step >>= 1) {
                if (step <= start_step) {
                    const uint32_t pk = __shfl_xor_sync(0xffffffffu, my_k, step);
                    const float    pv = __shfl_xor_sync(0xffffffffu, my_v, step);
                    const int32_t  pi = __shfl_xor_sync(0xffffffffu, my_i, step);
                    const int partner = tid ^ step;
                    const bool keep_better = (tid < partner) ? dir_desc : !dir_desc;
                    const bool my_better   = (my_k > pk) || (my_k == pk && my_i < pi);
                    if (my_better != keep_better) {
                        my_k = pk; my_v = pv; my_i = pi;
                    }
                }
            }
        };

        warp_bitonic(2,  1);
        warp_bitonic(4,  2);
        warp_bitonic(8,  4);
        warp_bitonic(16, 8);
        warp_bitonic(32, 16);

        sh_k[tid] = my_k; sh_v[tid] = my_v; sh_i[tid] = my_i;
    }
    __syncthreads();
    if (tid < 32) {
        const int partner = tid + 32;
        const uint32_t ka = sh_k[tid], kb = sh_k[partner];
        const int32_t  ia = sh_i[tid], ib = sh_i[partner];
        const bool a_gt_b = (ka > kb) || (ka == kb && ia < ib);
        if (!a_gt_b) {
            const float va = sh_v[tid], vb = sh_v[partner];
            sh_k[tid] = kb; sh_k[partner] = ka;
            sh_v[tid] = vb; sh_v[partner] = va;
            sh_i[tid] = ib; sh_i[partner] = ia;
        }
    }
    __syncthreads();
    if (tid < 64) {
        uint32_t my_k = sh_k[tid];
        float    my_v = sh_v[tid];
        int32_t  my_i = sh_i[tid];
        #pragma unroll
        for (int step = 16; step >= 1; step >>= 1) {
            const uint32_t pk = __shfl_xor_sync(0xffffffffu, my_k, step);
            const float    pv = __shfl_xor_sync(0xffffffffu, my_v, step);
            const int32_t  pi = __shfl_xor_sync(0xffffffffu, my_i, step);
            const int partner = tid ^ step;
            const bool keep_better = (tid < partner);
            const bool my_better   = (my_k > pk) || (my_k == pk && my_i < pi);
            if (my_better != keep_better) {
                my_k = pk; my_v = pv; my_i = pi;
            }
        }
        sh_k[tid] = my_k; sh_v[tid] = my_v; sh_i[tid] = my_i;
    }
    __syncthreads();
}

__device__ __forceinline__ void bitonic_sort_256_desc(
    uint32_t* sh_k, float* sh_v, int32_t* sh_i, int tid
) {
    uint32_t my_k = sh_k[tid];
    float    my_v = sh_v[tid];
    int32_t  my_i = sh_i[tid];

    auto warp_bitonic = [&](int size, int start_step) {
        const bool dir_desc = ((tid & size) == 0);
        #pragma unroll
        for (int step = 16; step >= 1; step >>= 1) {
            if (step <= start_step) {
                const uint32_t pk = __shfl_xor_sync(0xffffffffu, my_k, step);
                const float    pv = __shfl_xor_sync(0xffffffffu, my_v, step);
                const int32_t  pi = __shfl_xor_sync(0xffffffffu, my_i, step);
                const int partner = tid ^ step;
                const bool keep_better = (tid < partner) ? dir_desc : !dir_desc;
                const bool my_better   = (my_k > pk) || (my_k == pk && my_i < pi);
                if (my_better != keep_better) {
                    my_k = pk; my_v = pv; my_i = pi;
                }
            }
        }
    };

    warp_bitonic(2,  1);
    warp_bitonic(4,  2);
    warp_bitonic(8,  4);
    warp_bitonic(16, 8);
    warp_bitonic(32, 16);

    #pragma unroll
    for (int stage = 0; stage < 3; ++stage) {
        const int size = 64 << stage;
        const bool dir_desc = ((tid & size) == 0);
        sh_k[tid] = my_k; sh_v[tid] = my_v; sh_i[tid] = my_i;
        __syncthreads();
        for (int step = size >> 1; step >= 32; step >>= 1) {
            const int partner = tid ^ step;
            if (partner > tid) {
                const uint32_t ka = sh_k[tid], kb = sh_k[partner];
                const int32_t  ia = sh_i[tid], ib = sh_i[partner];
                const bool a_gt_b = (ka > kb) || (ka == kb && ia < ib);
                if (dir_desc ? (!a_gt_b) : a_gt_b) {
                    const float va = sh_v[tid], vb = sh_v[partner];
                    sh_k[tid] = kb; sh_k[partner] = ka;
                    sh_v[tid] = vb; sh_v[partner] = va;
                    sh_i[tid] = ib; sh_i[partner] = ia;
                }
            }
            __syncthreads();
        }
        my_k = sh_k[tid]; my_v = sh_v[tid]; my_i = sh_i[tid];
        warp_bitonic(size, 16);
    }

    sh_k[tid] = my_k; sh_v[tid] = my_v; sh_i[tid] = my_i;
    __syncthreads();
}

// QSA Epilogue: BF16 / K8V8 (already in original space) -> optional Sigmoid Gate + optional WHT-64
template <bool FUSE_H64_ROT>
__device__ __forceinline__ void qsa_orig_epilogue_warp(
    float (&o8)[8],
    float inv_l,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int r, int hq, int Hq, int lane
) {
    const size_t y_off = (static_cast<size_t>(r) * Hq + hq) * kQsaHeadDim + lane * 8;
    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(r) * gate_row_stride + static_cast<size_t>(hq) * kQsaHeadDim + lane * 8)
            : y_off;
        const uint4 graw = __ldg(reinterpret_cast<const uint4*>(gate + g_off));
        const auto* gv   = reinterpret_cast<const __nv_bfloat162*>(&graw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gf = __bfloat1622float2(gv[p]);
            o8[p * 2 + 0] = (o8[p * 2 + 0] * inv_l) * (1.0f / (1.0f + __expf(-gf.x)));
            o8[p * 2 + 1] = (o8[p * 2 + 1] * inv_l) * (1.0f / (1.0f + __expf(-gf.y)));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) o8[i] *= inv_l;
    }

    if constexpr (!FUSE_H64_ROT) {
        uint4 out_u4;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            ob[p] = __floats2bfloat162_rn(o8[p * 2 + 0], o8[p * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(Y + y_off) = out_u4;
    } else {
        wht64_warp_8(o8, lane, 1.0f);
        uint4 out_u4;
        auto* oh = reinterpret_cast<__half2*>(&out_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            oh[p] = __floats2half2_rn(o8[p * 2 + 0], o8[p * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(Y) + y_off) = out_u4;
    }
}

// QSA Epilogue: K4V4 (in H256-rotated space) -> inverse H256 + optional Sigmoid Gate + optional WHT-64
template <bool FUSE_H64_ROT>
__device__ __forceinline__ void qsa_k4v4_epilogue_warp(
    float (&o8)[8],
    float inv_l,
    const __nv_bfloat16* __restrict__ gate,
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int r, int hq, int Hq, int lane
) {
    const size_t y_off = (static_cast<size_t>(r) * Hq + hq) * kQsaHeadDim + lane * 8;
    if constexpr (FUSE_H64_ROT) {
        if (gate == nullptr) {
            wht4_x_i64_warp_8(o8, lane, inv_l);
        } else {
            wht256_warp_8(o8, lane, inv_l);
            const size_t g_off = (gate_row_stride > 0)
                ? (static_cast<size_t>(r) * gate_row_stride + static_cast<size_t>(hq) * kQsaHeadDim + lane * 8)
                : y_off;
            const uint4 graw = __ldg(reinterpret_cast<const uint4*>(gate + g_off));
            const auto* gv   = reinterpret_cast<const __nv_bfloat162*>(&graw);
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
                ? (static_cast<size_t>(r) * gate_row_stride + static_cast<size_t>(hq) * kQsaHeadDim + lane * 8)
                : y_off;
            const uint4 graw = __ldg(reinterpret_cast<const uint4*>(gate + g_off));
            const auto* gv   = reinterpret_cast<const __nv_bfloat162*>(&graw);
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

// Shared QSA Indexer 4-token block packer: RMSNorm + IMRoPE(64, p0) + INT8 quant -> paged sub[2..3]
__device__ __forceinline__ void idx_pack_mean_to_paged_128(
    float mean_v,
    const float* __restrict__ k_norm_w,
    const Qwen4BatchQsaKvDesc& kv_desc,
    int qsa_layer_idx,
    int32_t slot,
    int blk,
    float rope_theta,
    float eps,
    float* __restrict__ sh_v, // [128]
    float* __restrict__ sh_r, // [4]
    int d                     // threadIdx.x in 0..127
) {
    float ss = mean_v * mean_v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_r[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (d == 0) sh_r[0] = rsqrtf(v / 128.0f + eps);
    }
    __syncthreads();
    sh_v[d] = mean_v * sh_r[0] * __ldg(k_norm_w + d);
    __syncthreads();

    float out_v = sh_v[d];
    if (d < kQsaNRot) {
        constexpr int half = kQsaNRot >> 1;
        const int pi = (d < half) ? d : (d - half);
        const float p0_f = static_cast<float>(blk << 2);
        const float ang  = p0_f * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(kQsaNRot));
        float s, c;
        __sincosf(ang, &s, &c);
        const float x0 = sh_v[pi];
        const float x1 = sh_v[pi + half];
        out_v = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    __syncthreads();
    sh_v[d] = out_v;

    float amax = fabsf(out_v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    if ((d & 31) == 0) sh_r[d >> 5] = amax;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (d == 0) sh_r[0] = fmaxf(v / 127.0f, 1e-8f);
    }
    __syncthreads();

    const int32_t phys_page = kv_desc.lookup_page(slot, blk >> 7);
    if (phys_page < 0) return;
    const int blk_in_page = blk & 127;
    const float sc     = sh_r[0];
    const float inv_sc = 1.0f / sc;
    if (d == 0) {
        float* k_sc = reinterpret_cast<float*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 3));
        k_sc[blk_in_page] = sc;
    }
    if (d < 32) {
        int32_t packed = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_sc, -127.0f), 127.0f));
            packed |= (q & 0xFF) << (c * 8);
        }
        int32_t* k_i8 = reinterpret_cast<int32_t*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 2));
        k_i8[static_cast<size_t>(blk_in_page) * 32 + d] = packed;
    }
}

// Coalesced 16B copy helper for migration kernel
__device__ __forceinline__ void copy_bytes_cta_256(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    size_t n_bytes,
    int tid
) {
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (aligned16) {
        const size_t n16 = n_bytes >> 4;
        const uint4* s4  = reinterpret_cast<const uint4*>(src);
        uint4*       d4  = reinterpret_cast<uint4*>(dst);
        for (size_t i = static_cast<size_t>(tid); i < n16; i += 256ULL) {
            d4[i] = __ldg(s4 + i);
        }
        const size_t tail = n16 << 4;
        for (size_t i = tail + static_cast<size_t>(tid); i < n_bytes; i += 256ULL) {
            dst[i] = src[i];
        }
    } else {
        for (size_t i = static_cast<size_t>(tid); i < n_bytes; i += 256ULL) {
            dst[i] = src[i];
        }
    }
}

} // namespace detail

// ============================================================================
// Group A — Kernels 1 & 2: Batched Layer-1 PLE Dilated Conv1d
// ============================================================================

// Kernel 1: PLE Dilated Conv1d Decode (`B <= 64`, CUDA-Graph safe, 0 SMEM, 0 spills, 0 `[R+UR]`)
template <int DILATION>
static __global__ __launch_bounds__(256, 4)
void qwen4_batch_ple_dilated_conv_decode_kernel(
    const __nv_bfloat16* __restrict__ gv_raw,        // [B, C]
    const __nv_bfloat16* __restrict__ gv_norm,       // [B, C]
    Qwen4BatchStateSlabDesc           slab,
    const __nv_bfloat16* __restrict__ conv_w,        // [C, 4]
    __nv_bfloat16*       __restrict__ X_hc4,         // [B, C] in-place
    const int32_t*       __restrict__ d_row_to_slot, // [B]
    int B, int C, int runtime_dilation
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (c >= C || r >= B) return;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c) * 4));
    const auto* wb   = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);

    __nv_bfloat16* st = slab.ple_conv_ptr(slot) + static_cast<size_t>(c) * 12;
    const __nv_bfloat16 s0  = st[0],  s1  = st[1],  s2  = st[2],  s3  = st[3];
    const __nv_bfloat16 s4  = st[4],  s5  = st[5],  s6  = st[6],  s7  = st[7];
    const __nv_bfloat16 s8  = st[8],  s9  = st[9],  s10 = st[10], s11 = st[11];

    float t0, t1, t2;
    if constexpr (DILATION == 3) {
        t0 = __bfloat162float(s3);
        t1 = __bfloat162float(s6);
        t2 = __bfloat162float(s9);
    } else if constexpr (DILATION == 4) {
        t0 = __bfloat162float(s0);
        t1 = __bfloat162float(s4);
        t2 = __bfloat162float(s8);
    } else {
        const int i0 = 12 - 3 * runtime_dilation;
        const int i1 = 12 - 2 * runtime_dilation;
        const int i2 = 12 - 1 * runtime_dilation;
        t0 = __bfloat162float(st[i0]);
        t1 = __bfloat162float(st[i1]);
        t2 = __bfloat162float(st[i2]);
    }

    const size_t off  = static_cast<size_t>(r) * C + c;
    const __nv_bfloat16 x_bf = __ldg(gv_norm + off);
    const float x   = __bfloat162float(x_bf);
    const float y   = w01.x * t0 + w01.y * t1 + w23.x * t2 + w23.y * x;
    const float sy  = y / (1.0f + __expf(-y));
    const float add = __bfloat162float(__ldg(gv_raw + off)) + sy;
    X_hc4[off] = __float2bfloat16(__bfloat162float(X_hc4[off]) + add);

    st[0] = s1; st[1] = s2; st[2] = s3;  st[3] = s4;
    st[4] = s5; st[5] = s6; st[6] = s7;  st[7] = s8;
    st[8] = s9; st[9] = s10; st[10] = s11; st[11] = x_bf;
}

inline void launch_qwen4_batch_ple_dilated_conv_decode(
    const __nv_bfloat16*           gv_raw,
    const __nv_bfloat16*           gv_norm,
    const Qwen4BatchStateSlabDesc& slab,
    const __nv_bfloat16*           conv_w,
    __nv_bfloat16*                 X_hc4,
    const int32_t*                 d_row_to_slot,
    int B, int C, int dilation,
    cudaStream_t stream = nullptr
) {
    if (B <= 0 || C <= 0) return;
    const dim3 grid(static_cast<unsigned>((C + 255) / 256), static_cast<unsigned>(B));
    if (dilation == 3) {
        qwen4_batch_ple_dilated_conv_decode_kernel<3><<<grid, 256, 0, stream>>>(
            gv_raw, gv_norm, slab, conv_w, X_hc4, d_row_to_slot, B, C, 3);
    } else if (dilation == 4) {
        qwen4_batch_ple_dilated_conv_decode_kernel<4><<<grid, 256, 0, stream>>>(
            gv_raw, gv_norm, slab, conv_w, X_hc4, d_row_to_slot, B, C, 4);
    } else {
        qwen4_batch_ple_dilated_conv_decode_kernel<0><<<grid, 256, 0, stream>>>(
            gv_raw, gv_norm, slab, conv_w, X_hc4, d_row_to_slot, B, C, dilation);
    }
}

// Kernel 2: PLE Dilated Conv1d Varlen Prefill / Spec Verify (`T <= 512`, `n_seqs <= 64`, 0 SMEM, 0 spills, 0 `[R+UR]`)
template <int DILATION, bool SPEC_READ_ONLY = false>
static __global__ __launch_bounds__(256, 4)
void qwen4_batch_ple_dilated_conv_varlen_kernel(
    const __nv_bfloat16* __restrict__ gv_raw,
    const __nv_bfloat16* __restrict__ gv_norm,
    Qwen4BatchStateSlabDesc           slab,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16*       __restrict__ X_hc4,
    const int32_t*       __restrict__ d_seq_slot_id,
    const int32_t*       __restrict__ d_seq_row_start,
    int n_seqs, int C, int runtime_dilation,
    __nv_bfloat16*       __restrict__ d_ple_conv_in_cache
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int q = static_cast<int>(blockIdx.y);
    if (c >= C || q >= n_seqs) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    if (t_beg >= t_end) return;

    const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c) * 4));
    const auto* wb   = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);

    __nv_bfloat16* st = slab.ple_conv_ptr(slot) + static_cast<size_t>(c) * 12;
    float h0  = __bfloat162float(st[0]),  h1  = __bfloat162float(st[1]);
    float h2  = __bfloat162float(st[2]),  h3  = __bfloat162float(st[3]);
    float h4  = __bfloat162float(st[4]),  h5  = __bfloat162float(st[5]);
    float h6  = __bfloat162float(st[6]),  h7  = __bfloat162float(st[7]);
    float h8  = __bfloat162float(st[8]),  h9  = __bfloat162float(st[9]);
    float h10 = __bfloat162float(st[10]), h11 = __bfloat162float(st[11]);

    const int i0 = 12 - 3 * runtime_dilation;
    const int i1 = 12 - 2 * runtime_dilation;
    const int i2 = 12 - 1 * runtime_dilation;
    const bool copy_cache = SPEC_READ_ONLY && (d_ple_conv_in_cache != nullptr) && (d_ple_conv_in_cache != gv_norm);

    for (int t = t_beg; t < t_end; ++t) {
        const size_t off = static_cast<size_t>(t) * C + c;
        const __nv_bfloat16 x_bf = __ldg(gv_norm + off);
        if constexpr (SPEC_READ_ONLY) {
            if (copy_cache) d_ple_conv_in_cache[off] = x_bf;
        }
        const float x = __bfloat162float(x_bf);
        float t0, t1, t2;
        if constexpr (DILATION == 3) {
            t0 = h3; t1 = h6; t2 = h9;
        } else if constexpr (DILATION == 4) {
            t0 = h0; t1 = h4; t2 = h8;
        } else {
            t0 = detail::select12(h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, i0);
            t1 = detail::select12(h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, i1);
            t2 = detail::select12(h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, i2);
        }
        const float y   = w01.x * t0 + w01.y * t1 + w23.x * t2 + w23.y * x;
        const float sy  = y / (1.0f + __expf(-y));
        const float add = __bfloat162float(__ldg(gv_raw + off)) + sy;
        X_hc4[off] = __float2bfloat16(__bfloat162float(X_hc4[off]) + add);

        h0 = h1; h1 = h2; h2 = h3;  h3 = h4;
        h4 = h5; h5 = h6; h6 = h7;  h7 = h8;
        h8 = h9; h9 = h10; h10 = h11; h11 = x;
    }

    if constexpr (!SPEC_READ_ONLY) {
        st[0] = __float2bfloat16(h0);  st[1] = __float2bfloat16(h1);
        st[2] = __float2bfloat16(h2);  st[3] = __float2bfloat16(h3);
        st[4] = __float2bfloat16(h4);  st[5] = __float2bfloat16(h5);
        st[6] = __float2bfloat16(h6);  st[7] = __float2bfloat16(h7);
        st[8] = __float2bfloat16(h8);  st[9] = __float2bfloat16(h9);
        st[10] = __float2bfloat16(h10); st[11] = __float2bfloat16(h11);
    }
}

inline void launch_qwen4_batch_ple_dilated_conv_varlen(
    const __nv_bfloat16*           gv_raw,
    const __nv_bfloat16*           gv_norm,
    const Qwen4BatchStateSlabDesc& slab,
    const __nv_bfloat16*           conv_w,
    __nv_bfloat16*                 X_hc4,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    int n_seqs, int C, int dilation,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false,
    __nv_bfloat16* d_ple_conv_in_cache = nullptr
) {
    if (n_seqs <= 0 || C <= 0) return;
    const dim3 grid(static_cast<unsigned>((C + 255) / 256), static_cast<unsigned>(n_seqs));
    if (!spec_read_only) {
        if (dilation == 3) {
            qwen4_batch_ple_dilated_conv_varlen_kernel<3, false><<<grid, 256, 0, stream>>>(
                gv_raw, gv_norm, slab, conv_w, X_hc4, d_seq_slot_id, d_seq_row_start, n_seqs, C, 3, nullptr);
        } else if (dilation == 4) {
            qwen4_batch_ple_dilated_conv_varlen_kernel<4, false><<<grid, 256, 0, stream>>>(
                gv_raw, gv_norm, slab, conv_w, X_hc4, d_seq_slot_id, d_seq_row_start, n_seqs, C, 4, nullptr);
        } else {
            qwen4_batch_ple_dilated_conv_varlen_kernel<0, false><<<grid, 256, 0, stream>>>(
                gv_raw, gv_norm, slab, conv_w, X_hc4, d_seq_slot_id, d_seq_row_start, n_seqs, C, dilation, nullptr);
        }
    } else {
        if (dilation == 3) {
            qwen4_batch_ple_dilated_conv_varlen_kernel<3, true><<<grid, 256, 0, stream>>>(
                gv_raw, gv_norm, slab, conv_w, X_hc4, d_seq_slot_id, d_seq_row_start, n_seqs, C, 3, d_ple_conv_in_cache);
        } else if (dilation == 4) {
            qwen4_batch_ple_dilated_conv_varlen_kernel<4, true><<<grid, 256, 0, stream>>>(
                gv_raw, gv_norm, slab, conv_w, X_hc4, d_seq_slot_id, d_seq_row_start, n_seqs, C, 4, d_ple_conv_in_cache);
        } else {
            qwen4_batch_ple_dilated_conv_varlen_kernel<0, true><<<grid, 256, 0, stream>>>(
                gv_raw, gv_norm, slab, conv_w, X_hc4, d_seq_slot_id, d_seq_row_start, n_seqs, C, dilation, d_ple_conv_in_cache);
        }
    }
}

// Kernel 2b: PLE Dilated Conv1d Post-Verify Selective Commit (0 B SMEM, 0 B spills, 0 `[R+UR]`)
static __global__ __launch_bounds__(256, 4)
void qwen4_batch_ple_spec_commit_kernel(
    const __nv_bfloat16* __restrict__ d_ple_conv_in_cache, // [n_rows, C]
    Qwen4BatchStateSlabDesc           slab,
    const int32_t*       __restrict__ d_seq_slot_id,       // [n_seqs]
    const int32_t*       __restrict__ d_seq_row_start,     // [n_seqs + 1]
    const int32_t*       __restrict__ d_seq_n_commit,      // [n_seqs] exact a_i >= 0
    int n_seqs, int C
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int q = static_cast<int>(blockIdx.y);
    if (c >= C || q >= n_seqs) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int32_t a = __ldg(d_seq_n_commit + q);
    if (a <= 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = t_beg + a;
    __nv_bfloat16* st = slab.ple_conv_ptr(slot) + static_cast<size_t>(c) * 12;

    if (a >= 12) {
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            st[k] = __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_end - 12 + k) * C + c);
        }
        return;
    }

    // Read all 12 new values BEFORE mutating st[0..11] (zero dynamic register indexing -> 0 [R+UR]!; plain load on RW `st`)
    const __nv_bfloat16 n0  = (0  + a < 12) ? st[0  + a] : __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_beg + (0  + a - 12)) * C + c);
    const __nv_bfloat16 n1  = (1  + a < 12) ? st[1  + a] : __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_beg + (1  + a - 12)) * C + c);
    const __nv_bfloat16 n2  = (2  + a < 12) ? st[2  + a] : __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_beg + (2  + a - 12)) * C + c);
    const __nv_bfloat16 n3  = (3  + a < 12) ? st[3  + a] : __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_beg + (3  + a - 12)) * C + c);
    const __nv_bfloat16 n4  = (4  + a < 12) ? st[4  + a] : __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_beg + (4  + a - 12)) * C + c);
    const __nv_bfloat16 n5  = (5  + a < 12) ? st[5  + a] : __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_beg + (5  + a - 12)) * C + c);
    const __nv_bfloat16 n6  = (6  + a < 12) ? st[6  + a] : __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_beg + (6  + a - 12)) * C + c);
    const __nv_bfloat16 n7  = (7  + a < 12) ? st[7  + a] : __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_beg + (7  + a - 12)) * C + c);
    const __nv_bfloat16 n8  = (8  + a < 12) ? st[8  + a] : __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_beg + (8  + a - 12)) * C + c);
    const __nv_bfloat16 n9  = (9  + a < 12) ? st[9  + a] : __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_beg + (9  + a - 12)) * C + c);
    const __nv_bfloat16 n10 = (10 + a < 12) ? st[10 + a] : __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_beg + (10 + a - 12)) * C + c);
    const __nv_bfloat16 n11 = (11 + a < 12) ? st[11 + a] : __ldg(d_ple_conv_in_cache + static_cast<size_t>(t_beg + (11 + a - 12)) * C + c);

    st[0] = n0; st[1] = n1; st[2] = n2;  st[3] = n3;
    st[4] = n4; st[5] = n5; st[6] = n6;  st[7] = n7;
    st[8] = n8; st[9] = n9; st[10] = n10; st[11] = n11;
}

inline void launch_qwen4_batch_ple_spec_commit(
    const __nv_bfloat16*           d_ple_conv_in_cache,
    const Qwen4BatchStateSlabDesc& slab,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    const int32_t*                 d_seq_n_commit,
    int n_seqs, int C,
    cudaStream_t stream = nullptr
) {
    if (n_seqs <= 0 || C <= 0 || d_ple_conv_in_cache == nullptr) return;
    const dim3 grid(static_cast<unsigned>((C + 255) / 256), static_cast<unsigned>(n_seqs));
    qwen4_batch_ple_spec_commit_kernel<<<grid, 256, 0, stream>>>(
        d_ple_conv_in_cache, slab, d_seq_slot_id, d_seq_row_start, d_seq_n_commit, n_seqs, C);
}

// ============================================================================
// Group B — Kernels 3..6: Batched GDN Conv1d + SiLU + L2-Norm & Recurrence
// ============================================================================

// Kernel 3: Batched GDN Conv1d + SiLU + L2-Norm Decode (`B <= 64`, CUDA-Graph safe, 16 B SMEM, 0 spills)
static __global__ __launch_bounds__(128, 6)
void qwen4_batch_gdn_conv_silu_l2norm_decode_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,
    Qwen4BatchStateSlabDesc           slab,
    int                               gdn_layer_idx,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16*       __restrict__ Q,
    __nv_bfloat16*       __restrict__ K,
    __nv_bfloat16*       __restrict__ V,
    __nv_bfloat16*       __restrict__ Z,
    const int32_t*       __restrict__ d_row_to_slot,
    int B, int Hk, int Hv, float eps
) {
    const int h = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..127
    if (r >= B) return;

    const int C_k   = Hk * 128;
    const int C_v   = Hv * 128;
    const int C_qkv = 2 * C_k + C_v;
    const int tot   = C_qkv + C_v;

    // Z copy slice (independent of slot state; still skip dummy rows to avoid useless traffic)
    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    if (h >= 2 * Hk + Hv) {
        const int hv = h - (2 * Hk + Hv);
        if (d < 16) {
            const int c8 = d * 8;
            *reinterpret_cast<uint4*>(Z + (static_cast<size_t>(r) * Hv + hv) * 128 + c8) =
                __ldg(reinterpret_cast<const uint4*>(qkvz_in + static_cast<size_t>(r) * tot + C_qkv + hv * 128 + c8));
        }
        return;
    }

    const int c = h * 128 + d;
    const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c) * 4));
    const float w0 = __uint_as_float(wraw.x << 16);
    const float w1 = __uint_as_float(wraw.x & 0xFFFF0000u);
    const float w2 = __uint_as_float(wraw.y << 16);
    const float w3 = __uint_as_float(wraw.y & 0xFFFF0000u);

    __nv_bfloat16* cs_ptr = slab.gdn_conv_ptr(slot, gdn_layer_idx) + static_cast<size_t>(c) * 3;
    const float s0 = __bfloat162float(cs_ptr[0]);
    const float s1 = __bfloat162float(cs_ptr[1]);
    const float s2 = __bfloat162float(cs_ptr[2]);

    const __nv_bfloat16 x_bf = __ldg(qkvz_in + static_cast<size_t>(r) * tot + c);
    const float x = __bfloat162float(x_bf);
    const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    const __nv_bfloat16 sy_bf = __float2bfloat16(y / (1.0f + __expf(-y)));

    cs_ptr[0] = __float2bfloat16(s1);
    cs_ptr[1] = __float2bfloat16(s2);
    cs_ptr[2] = x_bf;

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        V[(static_cast<size_t>(r) * Hv + hv) * 128 + d] = sy_bf;
        return;
    }

    const bool  is_q  = (h < Hk);
    const int   hk    = is_q ? h : (h - Hk);
    const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
    const float v_bf  = __bfloat162float(sy_bf);

    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ alignas(16) float sm[4];

    float ss = v_bf * v_bf;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();

    const float4 w4 = *reinterpret_cast<const float4*>(&sm[0]);
    const float sv  = (w4.x + w4.z) + (w4.y + w4.w);
    const float inv = rsqrtf(sv + eps) * q_mul;
    __nv_bfloat16* dst = is_q ? Q : K;
    dst[(static_cast<size_t>(r) * Hk + hk) * 128 + d] = __float2bfloat16(v_bf * inv);
}

inline void launch_qwen4_batch_gdn_conv_silu_l2norm_decode(
    const __nv_bfloat16*           qkvz_in,
    const Qwen4BatchStateSlabDesc& slab,
    int                            gdn_layer_idx,
    const __nv_bfloat16*           conv_w,
    __nv_bfloat16*                 Q,
    __nv_bfloat16*                 K,
    __nv_bfloat16*                 V,
    __nv_bfloat16*                 Z,
    const int32_t*                 d_row_to_slot,
    int B, int Hk, int Hv,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr
) {
    if (B <= 0 || Hk <= 0 || Hv <= 0) return;
    const dim3 grid(static_cast<unsigned>(2 * Hk + 2 * Hv), static_cast<unsigned>(B));
    qwen4_batch_gdn_conv_silu_l2norm_decode_kernel<<<grid, 128, 0, stream>>>(
        qkvz_in, slab, gdn_layer_idx, conv_w, Q, K, V, Z, d_row_to_slot, B, Hk, Hv, eps);
}

// Kernel 4: Batched GDN Conv1d + SiLU + L2-Norm Varlen Prefill / Spec Verify (`T <= 512`, `n_seqs <= 64`, 16 B SMEM, 0 spills)
template <bool SPEC_READ_ONLY = false>
static __global__ __launch_bounds__(128, 6)
void qwen4_batch_gdn_conv_silu_l2norm_varlen_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,
    Qwen4BatchStateSlabDesc           slab,
    int                               gdn_layer_idx,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16*       __restrict__ Q,
    __nv_bfloat16*       __restrict__ K,
    __nv_bfloat16*       __restrict__ V,
    __nv_bfloat16*       __restrict__ Z,
    const int32_t*       __restrict__ d_seq_slot_id,
    const int32_t*       __restrict__ d_seq_row_start,
    int n_seqs, int Hk, int Hv, float eps,
    __nv_bfloat16*       __restrict__ spec_conv_in_dst
) {
    const int h = static_cast<int>(blockIdx.x);
    const int q = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..127
    if (q >= n_seqs) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    if (t_beg >= t_end) return;

    const int C_k   = Hk * 128;
    const int C_v   = Hv * 128;
    const int C_qkv = 2 * C_k + C_v;
    const int tot   = C_qkv + C_v;

    if (h >= 2 * Hk + Hv) {
        const int hv  = h - (2 * Hk + Hv);
        const int len = t_end - t_beg;
        const int total_u4 = len * 16;
        for (int i = d; i < total_u4; i += 128) {
            const int t  = t_beg + (i >> 4);
            const int c8 = (i & 15) * 8;
            *reinterpret_cast<uint4*>(Z + (static_cast<size_t>(t) * Hv + hv) * 128 + c8) =
                __ldg(reinterpret_cast<const uint4*>(qkvz_in + static_cast<size_t>(t) * tot + C_qkv + hv * 128 + c8));
        }
        return;
    }

    const int c = h * 128 + d;
    const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c) * 4));
    const float w0 = __uint_as_float(wraw.x << 16);
    const float w1 = __uint_as_float(wraw.x & 0xFFFF0000u);
    const float w2 = __uint_as_float(wraw.y << 16);
    const float w3 = __uint_as_float(wraw.y & 0xFFFF0000u);

    __nv_bfloat16* cs_ptr = slab.gdn_conv_ptr(slot, gdn_layer_idx) + static_cast<size_t>(c) * 3;
    float s0 = __bfloat162float(cs_ptr[0]);
    float s1 = __bfloat162float(cs_ptr[1]);
    float s2 = __bfloat162float(cs_ptr[2]);

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        for (int t = t_beg; t < t_end; ++t) {
            const __nv_bfloat16 x_bf = __ldg(qkvz_in + static_cast<size_t>(t) * tot + c);
            if constexpr (SPEC_READ_ONLY) {
                if (spec_conv_in_dst != nullptr) {
                    spec_conv_in_dst[static_cast<size_t>(t) * C_qkv + c] = x_bf;
                }
            }
            const float x = __bfloat162float(x_bf);
            const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
            V[(static_cast<size_t>(t) * Hv + hv) * 128 + d] = __float2bfloat16(y / (1.0f + __expf(-y)));
            s0 = s1; s1 = s2; s2 = x;
        }
        if constexpr (!SPEC_READ_ONLY) {
            cs_ptr[0] = __float2bfloat16(s0);
            cs_ptr[1] = __float2bfloat16(s1);
            cs_ptr[2] = __float2bfloat16(s2);
        }
        return;
    }

    const bool  is_q  = (h < Hk);
    const int   hk    = is_q ? h : (h - Hk);
    const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
    __nv_bfloat16* dst = is_q ? Q : K;

    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ alignas(16) float sm[4];

    for (int t = t_beg; t < t_end; ++t) {
        const __nv_bfloat16 x_bf = __ldg(qkvz_in + static_cast<size_t>(t) * tot + c);
        if constexpr (SPEC_READ_ONLY) {
            if (spec_conv_in_dst != nullptr) {
                spec_conv_in_dst[static_cast<size_t>(t) * C_qkv + c] = x_bf;
            }
        }
        const float x    = __bfloat162float(x_bf);
        const float y    = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        const float v_bf = __bfloat162float(__float2bfloat16(y / (1.0f + __expf(-y))));
        s0 = s1; s1 = s2; s2 = x;

        float ss = v_bf * v_bf;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sm[warp] = ss;
        __syncthreads();

        const float4 w4 = *reinterpret_cast<const float4*>(&sm[0]);
        const float sv  = (w4.x + w4.z) + (w4.y + w4.w);
        const float inv = rsqrtf(sv + eps) * q_mul;
        dst[(static_cast<size_t>(t) * Hk + hk) * 128 + d] = __float2bfloat16(v_bf * inv);
        __syncthreads();
    }

    if constexpr (!SPEC_READ_ONLY) {
        cs_ptr[0] = __float2bfloat16(s0);
        cs_ptr[1] = __float2bfloat16(s1);
        cs_ptr[2] = __float2bfloat16(s2);
    }
}

inline void launch_qwen4_batch_gdn_conv_silu_l2norm_varlen(
    const __nv_bfloat16*           qkvz_in,
    const Qwen4BatchStateSlabDesc& slab,
    int                            gdn_layer_idx,
    const __nv_bfloat16*           conv_w,
    __nv_bfloat16*                 Q,
    __nv_bfloat16*                 K,
    __nv_bfloat16*                 V,
    __nv_bfloat16*                 Z,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    int n_seqs, int Hk, int Hv,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false,
    __nv_bfloat16* spec_conv_in_dst = nullptr
) {
    if (n_seqs <= 0 || Hk <= 0 || Hv <= 0) return;
    const dim3 grid(static_cast<unsigned>(2 * Hk + 2 * Hv), static_cast<unsigned>(n_seqs));
    if (!spec_read_only) {
        qwen4_batch_gdn_conv_silu_l2norm_varlen_kernel<false><<<grid, 128, 0, stream>>>(
            qkvz_in, slab, gdn_layer_idx, conv_w, Q, K, V, Z, d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps, nullptr);
    } else {
        qwen4_batch_gdn_conv_silu_l2norm_varlen_kernel<true><<<grid, 128, 0, stream>>>(
            qkvz_in, slab, gdn_layer_idx, conv_w, Q, K, V, Z, d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps, spec_conv_in_dst);
    }
}

// Kernel 5: Batched GDN Decode Step + RMSNorm + Output Gate (+ optional WHT-64 FP16 output)
// Wave D1b Lever Q-D1: Shared FP32 (`16x float4`) / FP16 (`8x uint4` of `__half2`) GDN state S load/store.
// Recurrence ALWAYS stays 100% FP32 in registers (`s_reg[64]`); FP16 halves HBM traffic & VRAM (`60 -> 30 MiB/slot`)!
template <bool FP16_S>
__device__ __forceinline__ void qwen4_batch_gdn_load_s64(
    const Qwen4BatchStateSlabDesc& slab, int32_t slot, int gdn_layer_idx,
    int hv, int r, int c0, float (&s_reg)[64]
) {
    constexpr int D = 128;
    if constexpr (!FP16_S) {
        const float4* s_ptr4 = reinterpret_cast<const float4*>(
            slab.gdn_s_ptr(slot, gdn_layer_idx) + (static_cast<size_t>(hv) * D + r) * D + c0);
        #pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            const float4 v4 = s_ptr4[i];
            s_reg[i * 4 + 0] = v4.x;
            s_reg[i * 4 + 1] = v4.y;
            s_reg[i * 4 + 2] = v4.z;
            s_reg[i * 4 + 3] = v4.w;
        }
    } else {
        const uint4* s_u4 = reinterpret_cast<const uint4*>(
            slab.gdn_s_fp16_ptr(slot, gdn_layer_idx) + (static_cast<size_t>(hv) * D + r) * D + c0);
        #pragma unroll
        for (int i = 0; i < D / 16; ++i) {
            const uint4 u = s_u4[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f2 = __half22float2(h2[p]);
                s_reg[i * 8 + p * 2 + 0] = f2.x;
                s_reg[i * 8 + p * 2 + 1] = f2.y;
            }
        }
    }
}

template <bool FP16_S>
__device__ __forceinline__ void qwen4_batch_gdn_store_s64(
    const Qwen4BatchStateSlabDesc& slab, int32_t slot, int gdn_layer_idx,
    int hv, int r, int c0, const float (&s_reg)[64]
) {
    constexpr int D = 128;
    if constexpr (!FP16_S) {
        float4* s_ptr4 = reinterpret_cast<float4*>(
            slab.gdn_s_ptr(slot, gdn_layer_idx) + (static_cast<size_t>(hv) * D + r) * D + c0);
        #pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            s_ptr4[i] = make_float4(s_reg[i * 4 + 0], s_reg[i * 4 + 1], s_reg[i * 4 + 2], s_reg[i * 4 + 3]);
        }
    } else {
        uint4* s_u4 = reinterpret_cast<uint4*>(
            slab.gdn_s_fp16_ptr(slot, gdn_layer_idx) + (static_cast<size_t>(hv) * D + r) * D + c0);
        #pragma unroll
        for (int i = 0; i < D / 16; ++i) {
            uint4 u;
            __half2* h2 = reinterpret_cast<__half2*>(&u);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float raw0 = s_reg[i * 8 + p * 2 + 0];
                const float raw1 = s_reg[i * 8 + p * 2 + 1];
                const float v0 = isnan(raw0) ? raw0 : fminf(fmaxf(raw0, -65504.0f), 65504.0f);
                const float v1 = isnan(raw1) ? raw1 : fminf(fmaxf(raw1, -65504.0f), 65504.0f);
                h2[p] = __floats2half2_rn(v0, v1);
            }
            s_u4[i] = u;
        }
    }
}

// Exact 256T paired-row `s_reg[64]` FP32 parity with solo `fused_gdn_step_norm_kernel`, 0 B spill!
template <bool USE_SIGMOID, bool DO_WHT64, bool FP16_S = false>
static __global__ __launch_bounds__(256, 1)
void qwen4_batch_gdn_decode_step_kernel(
    Qwen4BatchStateSlabDesc           slab,
    int                               gdn_layer_idx,
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ Z,
    const float*         __restrict__ decay,
    const float*         __restrict__ beta,
    const float*         __restrict__ gamma,
    __nv_bfloat16*       __restrict__ Y,
    const int32_t*       __restrict__ d_row_to_slot,
    int B, int Hk, int Hv, float eps
) {
    constexpr int D = 128;
    const int hv = static_cast<int>(blockIdx.x);
    const int b  = static_cast<int>(blockIdx.y);
    if (hv >= Hv || b >= B) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int32_t slot = __ldg(d_row_to_slot + b);
    if (slot < 0) {
        if (tid < D) {
            Y[(static_cast<size_t>(b) * Hv + hv) * D + tid] = __float2bfloat16(0.0f);
        }
        return;
    }

    const int hk  = hv / (Hv / Hk);
    const int r   = tid >> 1; // 0..127
    const int hlf = tid & 1;  // 0 or 1
    const int c0  = hlf * (D / 2);

    __shared__ float sh_q[D];
    __shared__ float sh_k[D];
    __shared__ float sh_norm[8];
    __shared__ float sh_y[D];

    if (tid < D) {
        sh_q[tid] = __bfloat162float(__ldg(Q + (static_cast<size_t>(b) * Hk + hk) * D + tid));
        sh_k[tid] = __bfloat162float(__ldg(K + (static_cast<size_t>(b) * Hk + hk) * D + tid));
    }

    float s_reg[D / 2];
    qwen4_batch_gdn_load_s64<FP16_S>(slab, slot, gdn_layer_idx, hv, r, c0, s_reg);
    __syncthreads();

    const float alpha = __expf(__ldg(decay + static_cast<size_t>(b) * Hv + hv));
    const float bt    = __ldg(beta + static_cast<size_t>(b) * Hv + hv);
    const float v_r   = __bfloat162float(__ldg(V + (static_cast<size_t>(b) * Hv + hv) * D + r));

    float pred_part = 0.0f;
    #pragma unroll
    for (int c = 0; c < D / 2; ++c) {
        const float sc = s_reg[c] * alpha;
        s_reg[c]  = sc;
        pred_part = fmaf(sc, sh_k[c0 + c], pred_part);
    }
    const float pred_r  = pred_part + __shfl_xor_sync(0xffffffffu, pred_part, 1);
    const float delta_r = bt * (v_r - pred_r);

    float y_part = 0.0f;
    #pragma unroll
    for (int c = 0; c < D / 2; ++c) {
        const float s_new = fmaf(delta_r, sh_k[c0 + c], s_reg[c]);
        s_reg[c] = s_new;
        y_part   = fmaf(s_new, sh_q[c0 + c], y_part);
    }
    const float y_r = y_part + __shfl_xor_sync(0xffffffffu, y_part, 1);

    // Write updated S_reg back (16x float4 or 8x uint4 FP16)
    qwen4_batch_gdn_store_s64<FP16_S>(slab, slot, gdn_layer_idx, hv, r, c0, s_reg);

    // Per-head RMSNorm across r = 0..127 (only hlf == 0 contributes)
    float ss = (hlf == 0) ? (y_r * y_r) : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sh_norm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float sum = (tid < 8) ? sh_norm[tid] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (tid == 0) sh_norm[0] = rsqrtf(sum / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float g_w = __ldg(gamma + r);
    if constexpr (!DO_WHT64) {
        if (hlf == 0) {
            const float z_r    = __bfloat162float(__ldg(Z + (static_cast<size_t>(b) * Hv + hv) * D + r));
            const float sig_z  = 1.0f / (1.0f + __expf(-z_r));
            const float gate_z = USE_SIGMOID ? sig_z : (z_r * sig_z);
            const float out_r  = (y_r * sh_norm[0] * g_w) * gate_z;
            Y[(static_cast<size_t>(b) * Hv + hv) * D + r] = __float2bfloat16(out_r);
        }
    } else {
        if (hlf == 0) {
            const float z_r    = __bfloat162float(__ldg(Z + (static_cast<size_t>(b) * Hv + hv) * D + r));
            const float sig_z  = 1.0f / (1.0f + __expf(-z_r));
            const float gate_z = USE_SIGMOID ? sig_z : (z_r * sig_z);
            sh_y[r] = (y_r * sh_norm[0] * g_w) * gate_z;
        }
        __syncthreads();
        if (tid < 64) {
            const int blk  = tid >> 5;
            const int lane = tid & 31;
            const int i0   = blk * 64 + lane * 2;
            float a = sh_y[i0];
            float b_v = sh_y[i0 + 1];
            const float t0 = a + b_v, t1 = a - b_v;
            a = t0; b_v = t1;
            #pragma unroll
            for (int mask = 1; mask <= 16; mask <<= 1) {
                const float oa = __shfl_xor_sync(0xffffffffu, a, mask);
                const float ob = __shfl_xor_sync(0xffffffffu, b_v, mask);
                const bool  hi = (lane & mask) != 0;
                a   = hi ? (oa - a)   : (a + oa);
                b_v = hi ? (ob - b_v) : (b_v + ob);
            }
            __half* Yh = reinterpret_cast<__half*>(Y) + (static_cast<size_t>(b) * Hv + hv) * D + i0;
            *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b_v * 0.125f);
        }
    }
}

inline void launch_qwen4_batch_gdn_decode_step(
    const Qwen4BatchStateSlabDesc& slab,
    int                            gdn_layer_idx,
    const __nv_bfloat16*           Q,
    const __nv_bfloat16*           K,
    const __nv_bfloat16*           V,
    const __nv_bfloat16*           Z,
    const float*                   decay,
    const float*                   beta,
    const float*                   gamma,
    __nv_bfloat16*                 Y,
    const int32_t*                 d_row_to_slot,
    int B, int Hk, int Hv,
    bool use_sigmoid = true,
    bool do_wht64    = false,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr
) {
    if (B <= 0 || Hk <= 0 || Hv <= 0) return;
    const dim3 grid(static_cast<unsigned>(Hv), static_cast<unsigned>(B));
    if (slab.gdn_s_fp16 != 0) {
        if (use_sigmoid) {
            if (do_wht64) {
                qwen4_batch_gdn_decode_step_kernel<true, true, true><<<grid, 256, 0, stream>>>(
                    slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_row_to_slot, B, Hk, Hv, eps);
            } else {
                qwen4_batch_gdn_decode_step_kernel<true, false, true><<<grid, 256, 0, stream>>>(
                    slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_row_to_slot, B, Hk, Hv, eps);
            }
        } else {
            if (do_wht64) {
                qwen4_batch_gdn_decode_step_kernel<false, true, true><<<grid, 256, 0, stream>>>(
                    slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_row_to_slot, B, Hk, Hv, eps);
            } else {
                qwen4_batch_gdn_decode_step_kernel<false, false, true><<<grid, 256, 0, stream>>>(
                    slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_row_to_slot, B, Hk, Hv, eps);
            }
        }
        return;
    }
    if (use_sigmoid) {
        if (do_wht64) {
            qwen4_batch_gdn_decode_step_kernel<true, true, false><<<grid, 256, 0, stream>>>(
                slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_row_to_slot, B, Hk, Hv, eps);
        } else {
            qwen4_batch_gdn_decode_step_kernel<true, false, false><<<grid, 256, 0, stream>>>(
                slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_row_to_slot, B, Hk, Hv, eps);
        }
    } else {
        if (do_wht64) {
            qwen4_batch_gdn_decode_step_kernel<false, true, false><<<grid, 256, 0, stream>>>(
                slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_row_to_slot, B, Hk, Hv, eps);
        } else {
            qwen4_batch_gdn_decode_step_kernel<false, false, false><<<grid, 256, 0, stream>>>(
                slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_row_to_slot, B, Hk, Hv, eps);
        }
    }
}

// Kernel 6: Batched GDN Varlen Prefill / Spec Verify Recurrence + RMSNorm + Output Gate (+ optional WHT-64)
// Loads S ONCE into `s_reg[64]`, loops over all tokens of sequence `q`, writes S ONCE at end (unless SPEC_READ_ONLY!) (0 B spill!)
template <bool USE_SIGMOID, bool DO_WHT64, bool SPEC_READ_ONLY = false, bool FP16_S = false>
static __global__ __launch_bounds__(256, 1)
void qwen4_batch_gdn_varlen_prefill_kernel(
    Qwen4BatchStateSlabDesc           slab,
    int                               gdn_layer_idx,
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ Z,
    const float*         __restrict__ decay,
    const float*         __restrict__ beta,
    const float*         __restrict__ gamma,
    __nv_bfloat16*       __restrict__ Y,
    const int32_t*       __restrict__ d_seq_slot_id,
    const int32_t*       __restrict__ d_seq_row_start,
    int n_seqs, int Hk, int Hv, float eps
) {
    constexpr int D = 128;
    const int hv = static_cast<int>(blockIdx.x);
    const int q  = static_cast<int>(blockIdx.y);
    if (hv >= Hv || q >= n_seqs) return;

    const int tid   = static_cast<int>(threadIdx.x); // 0..255
    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    if (t_beg >= t_end) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) {
        if (tid < D) {
            for (int t = t_beg; t < t_end; ++t) {
                Y[(static_cast<size_t>(t) * Hv + hv) * D + tid] = __float2bfloat16(0.0f);
            }
        }
        return;
    }

    const int hk  = hv / (Hv / Hk);
    const int r   = tid >> 1;
    const int hlf = tid & 1;
    const int c0  = hlf * (D / 2);

    __shared__ float sh_q[D];
    __shared__ float sh_k[D];
    __shared__ float sh_norm[8];
    __shared__ float sh_y[D];

    float s_reg[D / 2];
    qwen4_batch_gdn_load_s64<FP16_S>(slab, slot, gdn_layer_idx, hv, r, c0, s_reg);

    const float g_w = __ldg(gamma + r);

    for (int t = t_beg; t < t_end; ++t) {
        if (tid < D) {
            sh_q[tid] = __bfloat162float(__ldg(Q + (static_cast<size_t>(t) * Hk + hk) * D + tid));
            sh_k[tid] = __bfloat162float(__ldg(K + (static_cast<size_t>(t) * Hk + hk) * D + tid));
        }
        __syncthreads();

        const float alpha = __expf(__ldg(decay + static_cast<size_t>(t) * Hv + hv));
        const float bt    = __ldg(beta + static_cast<size_t>(t) * Hv + hv);
        const float v_r   = __bfloat162float(__ldg(V + (static_cast<size_t>(t) * Hv + hv) * D + r));

        float pred_part = 0.0f;
        #pragma unroll
        for (int c = 0; c < D / 2; ++c) {
            const float sc = s_reg[c] * alpha;
            s_reg[c]  = sc;
            pred_part = fmaf(sc, sh_k[c0 + c], pred_part);
        }
        const float pred_r  = pred_part + __shfl_xor_sync(0xffffffffu, pred_part, 1);
        const float delta_r = bt * (v_r - pred_r);

        float y_part = 0.0f;
        #pragma unroll
        for (int c = 0; c < D / 2; ++c) {
            const float s_new = fmaf(delta_r, sh_k[c0 + c], s_reg[c]);
            s_reg[c] = s_new;
            y_part   = fmaf(s_new, sh_q[c0 + c], y_part);
        }
        const float y_r = y_part + __shfl_xor_sync(0xffffffffu, y_part, 1);

        float ss = (hlf == 0) ? (y_r * y_r) : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if ((tid & 31) == 0) sh_norm[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            float sum = (tid < 8) ? sh_norm[tid] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
            if (tid == 0) sh_norm[0] = rsqrtf(sum / static_cast<float>(D) + eps);
        }
        __syncthreads();

        if constexpr (!DO_WHT64) {
            if (hlf == 0) {
                const float z_r    = __bfloat162float(__ldg(Z + (static_cast<size_t>(t) * Hv + hv) * D + r));
                const float sig_z  = 1.0f / (1.0f + __expf(-z_r));
                const float gate_z = USE_SIGMOID ? sig_z : (z_r * sig_z);
                const float out_r  = (y_r * sh_norm[0] * g_w) * gate_z;
                Y[(static_cast<size_t>(t) * Hv + hv) * D + r] = __float2bfloat16(out_r);
            }
            __syncthreads();
        } else {
            if (hlf == 0) {
                const float z_r    = __bfloat162float(__ldg(Z + (static_cast<size_t>(t) * Hv + hv) * D + r));
                const float sig_z  = 1.0f / (1.0f + __expf(-z_r));
                const float gate_z = USE_SIGMOID ? sig_z : (z_r * sig_z);
                sh_y[r] = (y_r * sh_norm[0] * g_w) * gate_z;
            }
            __syncthreads();
            if (tid < 64) {
                const int blk  = tid >> 5;
                const int lane = tid & 31;
                const int i0   = blk * 64 + lane * 2;
                float a = sh_y[i0];
                float b_v = sh_y[i0 + 1];
                const float t0 = a + b_v, t1 = a - b_v;
                a = t0; b_v = t1;
                #pragma unroll
                for (int mask = 1; mask <= 16; mask <<= 1) {
                    const float oa = __shfl_xor_sync(0xffffffffu, a, mask);
                    const float ob = __shfl_xor_sync(0xffffffffu, b_v, mask);
                    const bool  hi = (lane & mask) != 0;
                    a   = hi ? (oa - a)   : (a + oa);
                    b_v = hi ? (ob - b_v) : (b_v + ob);
                }
                __half* Yh = reinterpret_cast<__half*>(Y) + (static_cast<size_t>(t) * Hv + hv) * D + i0;
                *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b_v * 0.125f);
            }
            __syncthreads();
        }
        if constexpr (SPEC_READ_ONLY && FP16_S) {
            if (t + 1 < t_end) {
                #pragma unroll
                for (int c = 0; c < D / 2; ++c) {
                    const float raw = s_reg[c];
                    const float cl  = isnan(raw) ? raw : fminf(fmaxf(raw, -65504.0f), 65504.0f);
                    s_reg[c] = __half2float(__float2half_rn(cl));
                }
            }
        }
    }

    if constexpr (!SPEC_READ_ONLY) {
        qwen4_batch_gdn_store_s64<FP16_S>(slab, slot, gdn_layer_idx, hv, r, c0, s_reg);
    }
}

inline void launch_qwen4_batch_gdn_varlen_prefill(
    const Qwen4BatchStateSlabDesc& slab,
    int                            gdn_layer_idx,
    const __nv_bfloat16*           Q,
    const __nv_bfloat16*           K,
    const __nv_bfloat16*           V,
    const __nv_bfloat16*           Z,
    const float*                   decay,
    const float*                   beta,
    const float*                   gamma,
    __nv_bfloat16*                 Y,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    int n_seqs, int Hk, int Hv,
    bool use_sigmoid = true,
    bool do_wht64    = false,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false
) {
    if (n_seqs <= 0 || Hk <= 0 || Hv <= 0) return;
    const dim3 grid(static_cast<unsigned>(Hv), static_cast<unsigned>(n_seqs));
    auto dispatch_fp16 = [&](auto fp16_tag) {
        constexpr bool FP16_S = decltype(fp16_tag)::value;
        if (!spec_read_only) {
            if (use_sigmoid) {
                if (do_wht64) {
                    qwen4_batch_gdn_varlen_prefill_kernel<true, true, false, FP16_S><<<grid, 256, 0, stream>>>(
                        slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps);
                } else {
                    qwen4_batch_gdn_varlen_prefill_kernel<true, false, false, FP16_S><<<grid, 256, 0, stream>>>(
                        slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps);
                }
            } else {
                if (do_wht64) {
                    qwen4_batch_gdn_varlen_prefill_kernel<false, true, false, FP16_S><<<grid, 256, 0, stream>>>(
                        slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps);
                } else {
                    qwen4_batch_gdn_varlen_prefill_kernel<false, false, false, FP16_S><<<grid, 256, 0, stream>>>(
                        slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps);
                }
            }
        } else {
            if (use_sigmoid) {
                if (do_wht64) {
                    qwen4_batch_gdn_varlen_prefill_kernel<true, true, true, FP16_S><<<grid, 256, 0, stream>>>(
                        slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps);
                } else {
                    qwen4_batch_gdn_varlen_prefill_kernel<true, false, true, FP16_S><<<grid, 256, 0, stream>>>(
                        slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps);
                }
            } else {
                if (do_wht64) {
                    qwen4_batch_gdn_varlen_prefill_kernel<false, true, true, FP16_S><<<grid, 256, 0, stream>>>(
                        slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps);
                } else {
                    qwen4_batch_gdn_varlen_prefill_kernel<false, false, true, FP16_S><<<grid, 256, 0, stream>>>(
                        slab, gdn_layer_idx, Q, K, V, Z, decay, beta, gamma, Y, d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps);
                }
            }
        }
    };
    if (slab.gdn_s_fp16 != 0) dispatch_fp16(std::true_type{});
    else                      dispatch_fp16(std::false_type{});
}

// Kernel 6b: Fused GDN Post-Verify Selective Commit (ALL n_gdn_layers x n_seqs x Hv, S + conv, 0 B SMEM, 0 B spills, 0 `[R+UR]`)
template <bool FP16_S = false>
static __global__ __launch_bounds__(256, 1)
void qwen4_batch_gdn_spec_commit_kernel(
    Qwen4BatchStateSlabDesc           slab,
    const __nv_bfloat16* __restrict__ spec_gdn_K_all,       // [n_gdn, spec_T_stride, Hk, 128]
    const __nv_bfloat16* __restrict__ spec_gdn_V_all,       // [n_gdn, spec_T_stride, Hv, 128]
    const float*         __restrict__ spec_gdn_dec_all,     // [n_gdn, spec_T_stride, Hv]
    const float*         __restrict__ spec_gdn_beta_all,    // [n_gdn, spec_T_stride, Hv]
    const __nv_bfloat16* __restrict__ spec_gdn_conv_in_all, // [n_gdn, spec_T_stride, C_qkv]
    const int32_t*       __restrict__ d_seq_slot_id,        // [n_seqs]
    const int32_t*       __restrict__ d_seq_row_start,      // [n_seqs + 1]
    const int32_t*       __restrict__ d_seq_n_commit,       // [n_seqs] exact a_i >= 0
    int spec_T_stride, int n_seqs, int n_gdn_layers, int Hk, int Hv
) {
    constexpr int D = 128;
    const int hv = static_cast<int>(blockIdx.x);
    const int q  = static_cast<int>(blockIdx.y);
    const int gi = static_cast<int>(blockIdx.z);
    if (hv >= Hv || q >= n_seqs || gi >= n_gdn_layers) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int32_t a = __ldg(d_seq_n_commit + q);
    if (a <= 0) return;

    const int tid   = static_cast<int>(threadIdx.x); // 0..255
    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = t_beg + a;

    // 1) Replay exact `a` accepted rows onto `slab.S[slot, gi, hv]` (0 B SMEM, L1-cached K uint4!)
    const int hk  = hv / (Hv / Hk);
    const int r   = tid >> 1;
    const int hlf = tid & 1;
    const int c0  = hlf * (D / 2);

    const size_t C_k = static_cast<size_t>(Hk) * D;
    const size_t C_v = static_cast<size_t>(Hv) * D;
    const __nv_bfloat16* K_layer    = spec_gdn_K_all    + static_cast<size_t>(gi) * spec_T_stride * C_k;
    const __nv_bfloat16* V_layer    = spec_gdn_V_all    + static_cast<size_t>(gi) * spec_T_stride * C_v;
    const float*         dec_layer  = spec_gdn_dec_all  + static_cast<size_t>(gi) * spec_T_stride * Hv;
    const float*         beta_layer = spec_gdn_beta_all + static_cast<size_t>(gi) * spec_T_stride * Hv;

    float s_reg[D / 2];
    qwen4_batch_gdn_load_s64<FP16_S>(slab, slot, gi, hv, r, c0, s_reg);

    for (int t = t_beg; t < t_end; ++t) {
        const float alpha = __expf(__ldg(dec_layer  + static_cast<size_t>(t) * Hv + hv));
        const float bt    = __ldg(beta_layer + static_cast<size_t>(t) * Hv + hv);
        const float v_r   = __bfloat162float(__ldg(V_layer + (static_cast<size_t>(t) * Hv + hv) * D + r));
        const __nv_bfloat16* k_ptr = K_layer + (static_cast<size_t>(t) * Hk + hk) * D + c0;

        float pred_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(k_ptr + i * 8));
            const auto* kb2  = reinterpret_cast<const __nv_bfloat162*>(&kraw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 kf = __bfloat1622float2(kb2[p]);
                const int idx   = i * 8 + p * 2;
                const float s0  = s_reg[idx + 0] * alpha;
                const float s1  = s_reg[idx + 1] * alpha;
                s_reg[idx + 0]  = s0;
                s_reg[idx + 1]  = s1;
                pred_part       = fmaf(s0, kf.x, pred_part);
                pred_part       = fmaf(s1, kf.y, pred_part);
            }
        }
        const float pred_r  = pred_part + __shfl_xor_sync(0xffffffffu, pred_part, 1);
        const float delta_r = bt * (v_r - pred_r);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(k_ptr + i * 8));
            const auto* kb2  = reinterpret_cast<const __nv_bfloat162*>(&kraw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 kf = __bfloat1622float2(kb2[p]);
                const int idx   = i * 8 + p * 2;
                s_reg[idx + 0]  = fmaf(delta_r, kf.x, s_reg[idx + 0]);
                s_reg[idx + 1]  = fmaf(delta_r, kf.y, s_reg[idx + 1]);
            }
        }
        if constexpr (FP16_S) {
            if (t + 1 < t_end) {
                #pragma unroll
                for (int c = 0; c < D / 2; ++c) {
                    const float raw = s_reg[c];
                    const float cl  = isnan(raw) ? raw : fminf(fmaxf(raw, -65504.0f), 65504.0f);
                    s_reg[c] = __half2float(__float2half_rn(cl));
                }
            }
        }
    }

    qwen4_batch_gdn_store_s64<FP16_S>(slab, slot, gi, hv, r, c0, s_reg);

    // 2) Update `slab.conv[slot, gi]` to exact tail at `a - 1` across all `C_qkv` channels (strided by `Hv * 256`)
    if (spec_gdn_conv_in_all != nullptr) {
        const int C_qkv = static_cast<int>(2 * C_k + C_v);
        const __nv_bfloat16* conv_in_layer = spec_gdn_conv_in_all + static_cast<size_t>(gi) * spec_T_stride * C_qkv;
        __nv_bfloat16* conv_base = slab.gdn_conv_ptr(slot, gi);
        const int stride = Hv * 256;
        for (int c = hv * 256 + tid; c < C_qkv; c += stride) {
            __nv_bfloat16* cs_ptr = conv_base + static_cast<size_t>(c) * 3;
            __nv_bfloat16 n0, n1, n2;
            if (a >= 3) {
                n0 = __ldg(conv_in_layer + static_cast<size_t>(t_end - 3) * C_qkv + c);
                n1 = __ldg(conv_in_layer + static_cast<size_t>(t_end - 2) * C_qkv + c);
                n2 = __ldg(conv_in_layer + static_cast<size_t>(t_end - 1) * C_qkv + c);
            } else if (a == 2) {
                n0 = cs_ptr[2];
                n1 = __ldg(conv_in_layer + static_cast<size_t>(t_end - 2) * C_qkv + c);
                n2 = __ldg(conv_in_layer + static_cast<size_t>(t_end - 1) * C_qkv + c);
            } else { // a == 1
                n0 = cs_ptr[1];
                n1 = cs_ptr[2];
                n2 = __ldg(conv_in_layer + static_cast<size_t>(t_end - 1) * C_qkv + c);
            }
            cs_ptr[0] = n0;
            cs_ptr[1] = n1;
            cs_ptr[2] = n2;
        }
    }
}

inline void launch_qwen4_batch_gdn_spec_commit(
    const Qwen4BatchStateSlabDesc& slab,
    const __nv_bfloat16*           spec_gdn_K_all,
    const __nv_bfloat16*           spec_gdn_V_all,
    const float*                   spec_gdn_dec_all,
    const float*                   spec_gdn_beta_all,
    const __nv_bfloat16*           spec_gdn_conv_in_all,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    const int32_t*                 d_seq_n_commit,
    int spec_T_stride, int n_seqs, int n_gdn_layers, int Hk, int Hv,
    cudaStream_t stream = nullptr
) {
    if (n_seqs <= 0 || n_gdn_layers <= 0 || Hk <= 0 || Hv <= 0) return;
    const dim3 grid(static_cast<unsigned>(Hv), static_cast<unsigned>(n_seqs), static_cast<unsigned>(n_gdn_layers));
    if (slab.gdn_s_fp16 != 0) {
        qwen4_batch_gdn_spec_commit_kernel<true><<<grid, 256, 0, stream>>>(
            slab, spec_gdn_K_all, spec_gdn_V_all, spec_gdn_dec_all, spec_gdn_beta_all, spec_gdn_conv_in_all,
            d_seq_slot_id, d_seq_row_start, d_seq_n_commit, spec_T_stride, n_seqs, n_gdn_layers, Hk, Hv);
    } else {
        qwen4_batch_gdn_spec_commit_kernel<false><<<grid, 256, 0, stream>>>(
            slab, spec_gdn_K_all, spec_gdn_V_all, spec_gdn_dec_all, spec_gdn_beta_all, spec_gdn_conv_in_all,
            d_seq_slot_id, d_seq_row_start, d_seq_n_commit, spec_T_stride, n_seqs, n_gdn_layers, Hk, Hv);
    }
}

// Kernel 6c: Wave D1b Lever Q-D1 — Solo FP32 `gdn_S_all` -> Slot[slot_id] FP16 `slab.gdn_S` (+ conv/PLE copy)
// Coalesced float4 reads -> clamped [-65504, 65504] uint2 (__half2x2) stores; 0 B SMEM, 0 B spills, 0 `[R+UR]`.
static __global__ __launch_bounds__(256, 4)
void qwen4_batch_convert_solo_gdn_s_to_fp16_kernel(
    const float* __restrict__ src_gdn_S_all,
    Qwen4BatchStateSlabDesc   slab,
    int                       slot_id,
    int                       n_gdn_layers,
    size_t                    layer_elems
) {
    const int gi = static_cast<int>(blockIdx.y);
    if (gi >= n_gdn_layers || slot_id < 0 || slot_id >= slab.max_slots) return;
    if (slab.d_slot_ptrs == nullptr || slab.d_slot_ptrs[slot_id] == nullptr) return;

    const size_t n_vec4 = layer_elems >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src_gdn_S_all + static_cast<size_t>(gi) * layer_elems);
    uint2*        dst2 = reinterpret_cast<uint2*>(slab.gdn_s_fp16_ptr(slot_id, gi));
    const size_t  idx0 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t  step = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx0; i < n_vec4; i += step) {
        const float4 v = __ldg(src4 + i);
        const float x0 = isnan(v.x) ? v.x : fminf(fmaxf(v.x, -65504.0f), 65504.0f);
        const float x1 = isnan(v.y) ? v.y : fminf(fmaxf(v.y, -65504.0f), 65504.0f);
        const float x2 = isnan(v.z) ? v.z : fminf(fmaxf(v.z, -65504.0f), 65504.0f);
        const float x3 = isnan(v.w) ? v.w : fminf(fmaxf(v.w, -65504.0f), 65504.0f);
        const __half2 h01 = __floats2half2_rn(x0, x1);
        const __half2 h23 = __floats2half2_rn(x2, x3);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h01);
        out.y = *reinterpret_cast<const uint32_t*>(&h23);
        dst2[i] = out;
    }
}

static __global__ __launch_bounds__(256, 4)
void qwen4_batch_copy_solo_conv_ple_kernel(
    const __nv_bfloat16* __restrict__ solo_gdn_conv_all,
    const __nv_bfloat16* __restrict__ solo_ple_conv,
    Qwen4BatchStateSlabDesc           slab,
    int                               slot_id,
    int                               n_gdn_layers,
    size_t                            gdn_conv_layer_elems,
    size_t                            ple_conv_elems
) {
    if (slot_id < 0 || slot_id >= slab.max_slots) return;
    if (slab.d_slot_ptrs == nullptr || slab.d_slot_ptrs[slot_id] == nullptr) return;
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (blk < n_gdn_layers) {
        if (solo_gdn_conv_all == nullptr || gdn_conv_layer_elems == 0) return;
        const __nv_bfloat16* src = solo_gdn_conv_all + static_cast<size_t>(blk) * gdn_conv_layer_elems;
        __nv_bfloat16*       dst = slab.gdn_conv_ptr(slot_id, blk);
        for (size_t i = static_cast<size_t>(tid); i < gdn_conv_layer_elems; i += 256) {
            dst[i] = __ldg(src + i);
        }
    } else if (blk == n_gdn_layers) {
        if (solo_ple_conv == nullptr || ple_conv_elems == 0) return;
        __nv_bfloat16* dst = slab.ple_conv_ptr(slot_id);
        for (size_t i = static_cast<size_t>(tid); i < ple_conv_elems; i += 256) {
            dst[i] = __ldg(solo_ple_conv + i);
        }
    }
}

inline void launch_qwen4_batch_convert_solo_gdn_s_to_fp16(
    const float*                   solo_gdn_S_all,
    const __nv_bfloat16*           solo_gdn_conv_all,
    const __nv_bfloat16*           solo_ple_conv,
    const Qwen4BatchStateSlabDesc& slab,
    int                            slot_id,
    int                            n_gdn_layers,
    int                            Hv,
    size_t                         gdn_conv_layer_elems,
    size_t                         ple_conv_elems,
    cudaStream_t                   stream = nullptr
) {
    if (slot_id < 0 || slot_id >= slab.max_slots) return;
    if (solo_gdn_S_all != nullptr && n_gdn_layers > 0 && Hv > 0 && slab.gdn_s_fp16 != 0) {
        const size_t layer_elems = static_cast<size_t>(Hv) * 128ULL * 128ULL;
        const size_t n_vec4      = layer_elems >> 2;
        const unsigned gx        = static_cast<unsigned>((n_vec4 + 255ULL) / 256ULL);
        const dim3 grid(gx > 256u ? 256u : gx, static_cast<unsigned>(n_gdn_layers));
        qwen4_batch_convert_solo_gdn_s_to_fp16_kernel<<<grid, 256, 0, stream>>>(
            solo_gdn_S_all, slab, slot_id, n_gdn_layers, layer_elems);
    }
    const int copy_blks = n_gdn_layers + ((solo_ple_conv != nullptr && ple_conv_elems > 0) ? 1 : 0);
    if (copy_blks > 0) {
        qwen4_batch_copy_solo_conv_ple_kernel<<<static_cast<unsigned>(copy_blks), 256, 0, stream>>>(
            solo_gdn_conv_all, solo_ple_conv, slab, slot_id, n_gdn_layers, gdn_conv_layer_elems, ple_conv_elems);
    }
}

// ============================================================================
// Group C — Kernels 7..12: QSA Paged Scatter, Indexer & Attention
// ============================================================================

// Kernel 7: Unified QSA QK-RMSNorm + Partial IMRoPE(64) + Paged KV Scatter (`BF16`/`K8V8`/`K4V4`)
// 128 threads = 4 warps = 4 rows/CTA, 0 B SMEM, 0 B spills, dummy-row invariant!
template <Qwen4BatchKvMode KV_MODE>
static __global__ __launch_bounds__(128, 4)
void qwen4_batch_qsa_norm_rope_scatter_kernel(
    const __nv_bfloat16* __restrict__ QG_in,         // [n_rows, 2*Hq*256]
    const __nv_bfloat16* __restrict__ KV_in,         // [n_rows, 2*Hkv*256]
    __nv_bfloat16*       __restrict__ Q_out,         // [n_rows, Hq, 256]
    const float*         __restrict__ q_gamma,       // [256]
    const float*         __restrict__ k_gamma,       // [256]
    Qwen4BatchQsaKvDesc               kv_desc,
    int                               qsa_layer_idx,
    const int32_t*       __restrict__ d_row_to_slot, // [n_rows]
    const int32_t*       __restrict__ d_row_pos,     // [n_rows]
    int n_rows, int Hq, int Hkv,
    float rope_theta, float eps
) {
    constexpr int D     = detail::kQsaHeadDim; // 256
    constexpr int N_ROT = detail::kQsaNRot;    // 64

    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31; // 0..31 (8 dims/lane)
    const int r    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h    = static_cast<int>(blockIdx.y);       // 0 .. Hq + Hkv - 1
    if (r >= n_rows || h >= Hq + Hkv) return;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int  pos   = __ldg(d_row_pos + r);
    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane * 8;

    auto apply_rmsnorm_imrope = [&](float (&v)[8], const float* gam) {
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);

        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gam + d0));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gam + d0 + 4));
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
    };

    if (is_q) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            QG_in + static_cast<size_t>(r) * (2 * C_q) + h_idx * D + d0));
        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float qf[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            qf[p * 2 + 0] = f.x;
            qf[p * 2 + 1] = f.y;
        }
        apply_rmsnorm_imrope(qf, q_gamma);

        uint4 out_raw;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            ob[p] = __floats2bfloat162_rn(qf[p * 2 + 0], qf[p * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(Q_out + (static_cast<size_t>(r) * Hq + h_idx) * D + d0) = out_raw;
        return;
    }

    const int32_t phys_page = kv_desc.lookup_page(slot, pos >> 9);
    if (phys_page < 0) return;

    const size_t kv_in_off = static_cast<size_t>(r) * (2 * C_kv) + h_idx * D + d0;
    const uint4 k_raw = __ldg(reinterpret_cast<const uint4*>(KV_in + kv_in_off));
    const uint4 v_raw = __ldg(reinterpret_cast<const uint4*>(KV_in + kv_in_off + C_kv));
    const auto* kb2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
    const auto* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);

    float kf[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(kb2[p]);
        kf[p * 2 + 0] = f.x;
        kf[p * 2 + 1] = f.y;
    }
    apply_rmsnorm_imrope(kf, k_gamma);

    if constexpr (KV_MODE == QWEN4_KV_BF16) {
        uint4 k_out_raw;
        auto* kob = reinterpret_cast<__nv_bfloat162*>(&k_out_raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            kob[p] = __floats2bfloat162_rn(kf[p * 2 + 0], kf[p * 2 + 1]);
        }
        const int slot_tok = pos & 511;
        const size_t dst_off = (static_cast<size_t>(h_idx) * 512 + slot_tok) * D + d0;
        __nv_bfloat16* k_dst = reinterpret_cast<__nv_bfloat16*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 0));
        __nv_bfloat16* v_dst = reinterpret_cast<__nv_bfloat16*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 1));
        *reinterpret_cast<uint4*>(k_dst + dst_off) = k_out_raw;
        *reinterpret_cast<uint4*>(v_dst + dst_off) = v_raw;
    } else if constexpr (KV_MODE == QWEN4_KV_K8V8) {
        // Round K via BF16 to match solo `qsa_fused_norm_rope_scatter_k8v8_kernel` bit-for-bit!
        float vf[8];
        float kamax = 0.0f, vamax = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const __nv_bfloat162 kb = __floats2bfloat162_rn(kf[p * 2 + 0], kf[p * 2 + 1]);
            const float2 fk = __bfloat1622float2(kb);
            const float2 fv = __bfloat1622float2(vb2[p]);
            kf[p * 2 + 0] = fk.x; kf[p * 2 + 1] = fk.y;
            vf[p * 2 + 0] = fv.x; vf[p * 2 + 1] = fv.y;
            kamax = fmaxf(kamax, fmaxf(fabsf(fk.x), fabsf(fk.y)));
            vamax = fmaxf(vamax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, o));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, o));
        }
        const float ksc  = fmaxf(kamax * (1.0f / 127.0f), 1e-12f);
        const float vsc  = fmaxf(vamax * (1.0f / 127.0f), 1e-12f);
        const float kinv = 1.0f / ksc;
        const float vinv = 1.0f / vsc;

        const int blk_in_page = (pos & 511) >> 2;
        const int tok_in_blk  = pos & 3;
        const size_t blk_idx  = static_cast<size_t>(h_idx) * 128 + blk_in_page;
        uint8_t* blk_ptr = kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 0) + blk_idx * 2048;
        float*   sc_ptr  = reinterpret_cast<float*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 1)) + blk_idx * 8;

        auto pack4_i8 = [](float a, float b, float c, float d_v, float inv) -> uint32_t {
            const int q0 = max(-127, min(127, __float2int_rn(a * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(b * inv)));
            const int q2 = max(-127, min(127, __float2int_rn(c * inv)));
            const int q3 = max(-127, min(127, __float2int_rn(d_v * inv)));
            return static_cast<uint32_t>(q0 & 0xFF)
                 | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                 | (static_cast<uint32_t>(q2 & 0xFF) << 16)
                 | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        };
        const uint2 k_u2 = make_uint2(
            pack4_i8(kf[0], kf[1], kf[2], kf[3], kinv),
            pack4_i8(kf[4], kf[5], kf[6], kf[7], kinv));
        *reinterpret_cast<uint2*>(blk_ptr + tok_in_blk * D + d0) = k_u2;

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int8_t vq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[p] * vinv))));
            blk_ptr[1024 + (d0 + p) * 4 + tok_in_blk] = static_cast<uint8_t>(vq);
        }
        if (lane == 0) {
            sc_ptr[tok_in_blk]     = ksc;
            sc_ptr[4 + tok_in_blk] = vsc;
        }
    } else { // QWEN4_KV_K4V4
        float vf[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 fv = __bfloat1622float2(vb2[p]);
            vf[p * 2 + 0] = fv.x;
            vf[p * 2 + 1] = fv.y;
        }
        detail::wht256_warp_8(kf, lane);
        detail::wht256_warp_8(vf, lane);

        const float ksc     = detail::compute_k4v4_scale_warp_8(kf);
        const float vsc     = detail::compute_k4v4_scale_warp_8(vf);
        const uint32_t k_u4 = detail::pack8_s4_interleaved(kf, 1.0f / ksc);
        const uint32_t v_u4 = detail::pack8_s4_interleaved(vf, 1.0f / vsc);

        const int blk_in_page = (pos & 511) >> 2;
        const int tok_in_blk  = pos & 3;
        const size_t blk_idx  = static_cast<size_t>(h_idx) * 128 + blk_in_page;
        uint32_t* blk_u32 = reinterpret_cast<uint32_t*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 0)) + blk_idx * 256;
        float*    sc_ptr  = reinterpret_cast<float*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 1)) + blk_idx * 8;

        blk_u32[tok_in_blk * 32 + lane]       = k_u4;
        blk_u32[128 + tok_in_blk * 32 + lane] = v_u4;
        if (lane == 0) {
            sc_ptr[tok_in_blk]     = ksc;
            sc_ptr[4 + tok_in_blk] = vsc;
        }
    }
}

inline void launch_qwen4_batch_qsa_norm_rope_scatter(
    const __nv_bfloat16*       QG_in,
    const __nv_bfloat16*       KV_in,
    __nv_bfloat16*             Q_out,
    const float*               q_gamma,
    const float*               k_gamma,
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr
) {
    if (n_rows <= 0 || Hq <= 0 || Hkv <= 0) return;
    const dim3 grid(static_cast<unsigned>((n_rows + 3) / 4), static_cast<unsigned>(Hq + Hkv));
    if (kv_mode == QWEN4_KV_BF16) {
        qwen4_batch_qsa_norm_rope_scatter_kernel<QWEN4_KV_BF16><<<grid, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, kv_desc, qsa_layer_idx,
            d_row_to_slot, d_row_pos, n_rows, Hq, Hkv, rope_theta, eps);
    } else if (kv_mode == QWEN4_KV_K8V8) {
        qwen4_batch_qsa_norm_rope_scatter_kernel<QWEN4_KV_K8V8><<<grid, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, kv_desc, qsa_layer_idx,
            d_row_to_slot, d_row_pos, n_rows, Hq, Hkv, rope_theta, eps);
    } else {
        qwen4_batch_qsa_norm_rope_scatter_kernel<QWEN4_KV_K4V4><<<grid, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, kv_desc, qsa_layer_idx,
            d_row_to_slot, d_row_pos, n_rows, Hq, Hkv, rope_theta, eps);
    }
}

// Kernel 8: Batched QSA Indexer Q Norm + IMRoPE(64) + INT8 Quant (`D_idx=128`, 528 B SMEM, 0 spills)
static __global__ __launch_bounds__(128, 6)
void qwen4_batch_qsa_idx_q_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ QK_raw,        // [n_rows, (H_idx + 1) * 128]
    const float*         __restrict__ q_norm_w,      // [128]
    const int32_t*       __restrict__ d_row_to_slot, // [n_rows]
    const int32_t*       __restrict__ d_row_pos,     // [n_rows]
    int32_t*             __restrict__ Q_i8x4,        // [n_rows, H_idx, 32]
    float*               __restrict__ Q_sc,          // [n_rows, H_idx]
    int n_rows, int H_idx,
    float rope_theta, float eps
) {
    constexpr int D_IDX = 128;
    constexpr int N_ROT = detail::kQsaNRot;

    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..127
    if (r >= n_rows || h >= H_idx) return;

    if (__ldg(d_row_to_slot + r) < 0) return;
    const int pos    = __ldg(d_row_pos + r);
    const int stride = (H_idx + 1) * D_IDX;

    __shared__ float sh_v[D_IDX];
    __shared__ float sh_r[4];

    const float x = __bfloat162float(__ldg(QK_raw + static_cast<size_t>(r) * stride + h * D_IDX + d));
    float ss = x * x;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_r[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (d == 0) sh_r[0] = rsqrtf(v / static_cast<float>(D_IDX) + eps);
    }
    __syncthreads();
    sh_v[d] = x * sh_r[0] * __ldg(q_norm_w + d);
    __syncthreads();

    float out_v = sh_v[d];
    if (d < N_ROT) {
        constexpr int half = N_ROT >> 1;
        const int pi = (d < half) ? d : (d - half);
        const float ang = static_cast<float>(pos) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        const float x0 = sh_v[pi], x1 = sh_v[pi + half];
        out_v = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    __syncthreads();
    sh_v[d] = out_v;

    float amax = fabsf(out_v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    if ((d & 31) == 0) sh_r[d >> 5] = amax;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (d == 0) sh_r[0] = fmaxf(v / 127.0f, 1e-8f);
    }
    __syncthreads();

    const float sc     = sh_r[0];
    const float inv_sc = 1.0f / sc;
    if (d == 0) Q_sc[static_cast<size_t>(r) * H_idx + h] = sc;
    if (d < (D_IDX >> 2)) {
        int32_t packed = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_sc, -127.0f), 127.0f));
            packed |= (q & 0xFF) << (c * 8);
        }
        Q_i8x4[(static_cast<size_t>(r) * H_idx + h) * (D_IDX >> 2) + d] = packed;
    }
}

inline void launch_qwen4_batch_qsa_idx_q_norm_rope(
    const __nv_bfloat16* QK_raw,
    const float*         q_norm_w,
    const int32_t*       d_row_to_slot,
    const int32_t*       d_row_pos,
    int32_t*             Q_i8x4,
    float*               Q_sc,
    int n_rows, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr
) {
    (void)D_idx;
    if (n_rows <= 0 || H_idx <= 0) return;
    const dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(H_idx));
    qwen4_batch_qsa_idx_q_norm_rope_kernel<<<grid, 128, 0, stream>>>(
        QK_raw, q_norm_w, d_row_to_slot, d_row_pos, Q_i8x4, Q_sc, n_rows, H_idx, rope_theta, eps);
}

// Kernel 9a: Batched QSA Indexer K Pack — Decode (`B <= 64`, CUDA-Graph safe, 528 B SMEM, 0 spills)
static __global__ __launch_bounds__(128, 6)
void qwen4_batch_qsa_idx_k_pack_decode_kernel(
    const __nv_bfloat16* __restrict__ QK_raw,
    const float*         __restrict__ k_norm_w,
    Qwen4BatchStateSlabDesc           slab,
    Qwen4BatchQsaKvDesc               kv_desc,
    int                               qsa_layer_idx,
    const int32_t*       __restrict__ d_row_to_slot,
    const int32_t*       __restrict__ d_row_pos,
    int B, int H_idx,
    float rope_theta, float eps
) {
    constexpr int D_IDX = 128;
    const int r = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (r >= B) return;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int pos        = __ldg(d_row_pos + r);
    const int tok_in_blk = pos & 3;
    const int blk        = pos >> 2;
    const int stride     = (H_idx + 1) * D_IDX;

    float* raw_ptr = slab.idx_k_raw_ptr(slot, qsa_layer_idx);
    const float kv = __bfloat162float(__ldg(QK_raw + static_cast<size_t>(r) * stride + static_cast<size_t>(H_idx) * D_IDX + d));
    raw_ptr[static_cast<size_t>(tok_in_blk) * D_IDX + d] = kv;

    float sum_v = kv;
    for (int j = 0; j < tok_in_blk; ++j) {
        sum_v += raw_ptr[static_cast<size_t>(j) * D_IDX + d];
    }
    const float mean_v = sum_v / static_cast<float>(tok_in_blk + 1);

    __shared__ float sh_v[D_IDX];
    __shared__ float sh_r[4];
    detail::idx_pack_mean_to_paged_128(
        mean_v, k_norm_w, kv_desc, qsa_layer_idx, slot, blk, rope_theta, eps, sh_v, sh_r, d);
}

inline void launch_qwen4_batch_qsa_idx_k_pack_decode(
    const __nv_bfloat16*           QK_raw,
    const float*                   k_norm_w,
    const Qwen4BatchStateSlabDesc& slab,
    const Qwen4BatchQsaKvDesc&     kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    int B, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr
) {
    (void)D_idx;
    if (B <= 0 || kv_desc.num_sub_tensors < 4) return;
    qwen4_batch_qsa_idx_k_pack_decode_kernel<<<static_cast<unsigned>(B), 128, 0, stream>>>(
        QK_raw, k_norm_w, slab, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos, B, H_idx, rope_theta, eps);
}

// Kernel 9b: Batched QSA Indexer K Pack — Varlen Prefill / Spec Verify (`T <= 512`, `n_seqs <= 64`, 528 B SMEM, 0 spills)
// When `save_trailing_raw == false`, preserves pre-step `slab.idx_k_raw` so Kernel 10c can compute exact
// causal self-block scores across chunk splits; call `launch_qwen4_batch_qsa_idx_k_save_tail_varlen` after scoring
// (or `launch_qwen4_batch_qsa_idx_k_spec_commit` post-verify when `spec_idx_k_raw_dst != nullptr`!).
static __global__ __launch_bounds__(128, 6)
void qwen4_batch_qsa_idx_k_pack_varlen_kernel(
    const __nv_bfloat16* __restrict__ QK_raw,
    const float*         __restrict__ k_norm_w,
    Qwen4BatchStateSlabDesc           slab,
    Qwen4BatchQsaKvDesc               kv_desc,
    int                               qsa_layer_idx,
    const int32_t*       __restrict__ d_seq_slot_id,
    const int32_t*       __restrict__ d_seq_row_start,
    const int32_t*       __restrict__ d_row_pos,
    int n_seqs, int H_idx,
    float rope_theta, float eps,
    int save_trailing_raw,
    float*               __restrict__ spec_idx_k_raw_dst
) {
    constexpr int D_IDX = 128;
    const int q = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (q >= n_seqs) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    if (t_beg >= t_end) return;

    const int pos_beg = __ldg(d_row_pos + t_beg);
    const int pos_end = __ldg(d_row_pos + t_end - 1);
    const int blk_beg = pos_beg >> 2;
    const int blk_end = pos_end >> 2;
    const int stride  = (H_idx + 1) * D_IDX;
    const int k_off   = H_idx * D_IDX + d;

    if (spec_idx_k_raw_dst != nullptr) {
        for (int r = t_beg; r < t_end; ++r) {
            spec_idx_k_raw_dst[static_cast<size_t>(r) * D_IDX + d] =
                __bfloat162float(__ldg(QK_raw + static_cast<size_t>(r) * stride + k_off));
        }
    }

    float* raw_ptr = slab.idx_k_raw_ptr(slot, qsa_layer_idx);
    __shared__ float sh_v[D_IDX];
    __shared__ float sh_r[4];

    for (int blk = blk_beg; blk <= blk_end; ++blk) {
        const int p0  = blk << 2;
        const int cnt = min(4, pos_end - p0 + 1);
        float sum_v = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            const int abs_p = p0 + j;
            if (abs_p < pos_beg) {
                sum_v += raw_ptr[static_cast<size_t>(j) * D_IDX + d];
            } else {
                const int r = t_beg + (abs_p - pos_beg);
                sum_v += __bfloat162float(__ldg(QK_raw + static_cast<size_t>(r) * stride + k_off));
            }
        }
        const float mean_v = sum_v / static_cast<float>(cnt);
        detail::idx_pack_mean_to_paged_128(
            mean_v, k_norm_w, kv_desc, qsa_layer_idx, slot, blk, rope_theta, eps, sh_v, sh_r, d);
        __syncthreads();
    }

    if (save_trailing_raw) {
        // Save final trailing partial block [blk_end*4 .. pos_end] into slot's `idx_k_raw`
        const int p0_end  = blk_end << 2;
        const int cnt_end = pos_end - p0_end + 1;
        for (int j = 0; j < cnt_end; ++j) {
            const int abs_p = p0_end + j;
            if (abs_p >= pos_beg) {
                const int r = t_beg + (abs_p - pos_beg);
                raw_ptr[static_cast<size_t>(j) * D_IDX + d] =
                    __bfloat162float(__ldg(QK_raw + static_cast<size_t>(r) * stride + k_off));
            }
        }
    }
}

// Kernel 9d: Post-Verify QSA Indexer Selective Commit across ALL QSA layers & seqs (528 B SMEM, 0 B spills, 0 `[R+UR]`)
// Repacks every touched 4-token block in [start_pos .. start_pos + a_i - 1] into paged sub[2..3] BEFORE updating
// `slab.idx_k_raw[slot, qi]` with the exact trailing `min(4, a_i)` accepted raw keys!
static __global__ __launch_bounds__(128, 6)
void qwen4_batch_qsa_idx_k_spec_commit_kernel(
    const float*         __restrict__ spec_idx_k_raw_all, // [n_qsa_layers, spec_T_stride, 128]
    const float* const*  __restrict__ d_k_norm_ptrs,      // [n_qsa_layers] -> lw.qsa_idx_kn (nullable per layer)
    Qwen4BatchStateSlabDesc           slab,
    Qwen4BatchQsaKvDesc               kv_desc,
    const int32_t*       __restrict__ d_seq_slot_id,      // [n_seqs]
    const int32_t*       __restrict__ d_seq_row_start,    // [n_seqs + 1]
    const int32_t*       __restrict__ d_row_pos,          // [n_rows]
    const int32_t*       __restrict__ d_seq_n_commit,     // [n_seqs] exact a_i >= 0
    int spec_T_stride, int n_seqs, int n_qsa_layers,
    float rope_theta, float eps
) {
    constexpr int D_IDX = 128;
    const int q  = static_cast<int>(blockIdx.x);
    const int qi = static_cast<int>(blockIdx.y);
    const int d  = static_cast<int>(threadIdx.x);
    if (q >= n_seqs || qi >= n_qsa_layers) return;

    const float* k_norm_w = d_k_norm_ptrs[qi];
    if (k_norm_w == nullptr) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int32_t a = __ldg(d_seq_n_commit + q);
    if (a <= 0) return;

    const int t_beg   = __ldg(d_seq_row_start + q);
    const int pos_beg = __ldg(d_row_pos + t_beg);
    const int pos_end = pos_beg + a - 1;
    const int blk_beg = pos_beg >> 2;
    const int blk_end = pos_end >> 2;

    const float* spec_raw = spec_idx_k_raw_all + static_cast<size_t>(qi) * spec_T_stride * D_IDX;
    float* raw_ptr        = slab.idx_k_raw_ptr(slot, qi);

    __shared__ float sh_v[D_IDX];
    __shared__ float sh_r[4];

    if (kv_desc.num_sub_tensors >= 4) {
        for (int blk = blk_beg; blk <= blk_end; ++blk) {
            const int p0  = blk << 2;
            const int cnt = min(4, pos_end - p0 + 1);
            float sum_v = 0.0f;
            for (int j = 0; j < cnt; ++j) {
                const int abs_p = p0 + j;
                if (abs_p < pos_beg) {
                    sum_v += raw_ptr[static_cast<size_t>(j) * D_IDX + d];
                } else {
                    const int r = t_beg + (abs_p - pos_beg);
                    sum_v += __ldg(spec_raw + static_cast<size_t>(r) * D_IDX + d);
                }
            }
            const float mean_v = sum_v / static_cast<float>(cnt);
            detail::idx_pack_mean_to_paged_128(
                mean_v, k_norm_w, kv_desc, qi, slot, blk, rope_theta, eps, sh_v, sh_r, d);
            __syncthreads();
        }
    }

    // Now safely update `slab.idx_k_raw[slot, qi]` with trailing partial block [blk_end*4 .. pos_end]
    const int p0_end  = blk_end << 2;
    const int cnt_end = pos_end - p0_end + 1;
    for (int j = 0; j < cnt_end; ++j) {
        const int abs_p = p0_end + j;
        if (abs_p >= pos_beg) {
            const int r = t_beg + (abs_p - pos_beg);
            raw_ptr[static_cast<size_t>(j) * D_IDX + d] = __ldg(spec_raw + static_cast<size_t>(r) * D_IDX + d);
        }
    }
}

inline void launch_qwen4_batch_qsa_idx_k_spec_commit(
    const float*                   spec_idx_k_raw_all,
    const float* const*            d_k_norm_ptrs,
    const Qwen4BatchStateSlabDesc& slab,
    const Qwen4BatchQsaKvDesc&     kv_desc,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    const int32_t*                 d_row_pos,
    const int32_t*                 d_seq_n_commit,
    int spec_T_stride, int n_seqs, int n_qsa_layers,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr
) {
    if (n_seqs <= 0 || n_qsa_layers <= 0 || spec_idx_k_raw_all == nullptr || d_k_norm_ptrs == nullptr) return;
    const dim3 grid(static_cast<unsigned>(n_seqs), static_cast<unsigned>(n_qsa_layers));
    qwen4_batch_qsa_idx_k_spec_commit_kernel<<<grid, 128, 0, stream>>>(
        spec_idx_k_raw_all, d_k_norm_ptrs, slab, kv_desc,
        d_seq_slot_id, d_seq_row_start, d_row_pos, d_seq_n_commit,
        spec_T_stride, n_seqs, n_qsa_layers, rope_theta, eps);
}

// Kernel 9c: Save trailing partial block into `slab.idx_k_raw` after varlen self-block scoring (0 SMEM, 0 spills!)
static __global__ __launch_bounds__(128, 6)
void qwen4_batch_qsa_idx_k_save_tail_varlen_kernel(
    const __nv_bfloat16* __restrict__ QK_raw,
    Qwen4BatchStateSlabDesc           slab,
    int                               qsa_layer_idx,
    const int32_t*       __restrict__ d_seq_slot_id,
    const int32_t*       __restrict__ d_seq_row_start,
    const int32_t*       __restrict__ d_row_pos,
    int n_seqs, int H_idx
) {
    constexpr int D_IDX = 128;
    const int q = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (q >= n_seqs) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    if (t_beg >= t_end) return;

    const int pos_beg = __ldg(d_row_pos + t_beg);
    const int pos_end = __ldg(d_row_pos + t_end - 1);
    const int p0_end  = (pos_end >> 2) << 2;
    const int cnt_end = pos_end - p0_end + 1;
    const int stride  = (H_idx + 1) * D_IDX;
    const int k_off   = H_idx * D_IDX + d;

    float* raw_ptr = slab.idx_k_raw_ptr(slot, qsa_layer_idx);
    for (int j = 0; j < cnt_end; ++j) {
        const int abs_p = p0_end + j;
        if (abs_p >= pos_beg) {
            const int r = t_beg + (abs_p - pos_beg);
            raw_ptr[static_cast<size_t>(j) * D_IDX + d] =
                __bfloat162float(__ldg(QK_raw + static_cast<size_t>(r) * stride + k_off));
        }
    }
}

inline void launch_qwen4_batch_qsa_idx_k_pack_varlen(
    const __nv_bfloat16*           QK_raw,
    const float*                   k_norm_w,
    const Qwen4BatchStateSlabDesc& slab,
    const Qwen4BatchQsaKvDesc&     kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    const int32_t*                 d_row_pos,
    int n_seqs, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr,
    bool save_trailing_raw = true,
    float* spec_idx_k_raw_dst = nullptr
) {
    (void)D_idx;
    if (n_seqs <= 0 || kv_desc.num_sub_tensors < 4) return;
    qwen4_batch_qsa_idx_k_pack_varlen_kernel<<<static_cast<unsigned>(n_seqs), 128, 0, stream>>>(
        QK_raw, k_norm_w, slab, kv_desc, qsa_layer_idx, d_seq_slot_id, d_seq_row_start, d_row_pos,
        n_seqs, H_idx, rope_theta, eps, save_trailing_raw ? 1 : 0, spec_idx_k_raw_dst);
}

inline void launch_qwen4_batch_qsa_idx_k_save_tail_varlen(
    const __nv_bfloat16*           QK_raw,
    const Qwen4BatchStateSlabDesc& slab,
    int                            qsa_layer_idx,
    const int32_t*                 d_seq_slot_id,
    const int32_t*                 d_seq_row_start,
    const int32_t*                 d_row_pos,
    int n_seqs, int H_idx = 4, int D_idx = 128,
    cudaStream_t stream = nullptr
) {
    (void)D_idx;
    if (n_seqs <= 0) return;
    qwen4_batch_qsa_idx_k_save_tail_varlen_kernel<<<static_cast<unsigned>(n_seqs), 128, 0, stream>>>(
        QK_raw, slab, qsa_layer_idx, d_seq_slot_id, d_seq_row_start, d_row_pos, n_seqs, H_idx);
}

// Kernel 10c: Batched Varlen Prefill Self-Block Causal Score Fixup (matches solo `qsa_indexer_fix_self_block_score_fp16_kernel`)
// Replaces row `r`'s self-block score `d_scores_fp16[r_local, pos>>2]` using strictly causal mean over [p0 .. pos]
// (excluding future tokens in the same 4-token block!). Uses `QK_raw` for in-batch keys and pre-step `slab.idx_k_raw`
// for leading keys from a prior chunk. 528 B SMEM, 0 B spills, 0 `[R+UR]`.
static __global__ __launch_bounds__(128, 6)
void qwen4_batch_qsa_idx_fix_self_block_score_fp16_kernel(
    const __nv_bfloat16* __restrict__ QK_raw_full,     // [T_full, (H_idx + 1) * 128]
    const float*         __restrict__ k_norm_w,        // [128]
    Qwen4BatchStateSlabDesc           slab,
    int                               qsa_layer_idx,
    const int32_t*       __restrict__ d_row_to_slot_full, // [T_full]
    const int32_t*       __restrict__ d_row_pos_full,     // [T_full]
    const int32_t*       __restrict__ Q_i8x4_tile,        // [tile_rows, H_idx, 32]
    const float*         __restrict__ Q_sc_tile,          // [tile_rows, H_idx]
    __half*              __restrict__ d_scores_fp16,      // [tile_rows, scores_stride]
    int row_offset, int tile_rows, int scores_stride, int idx_budget, int H_idx,
    float rope_theta, float eps
) {
    constexpr int D_IDX = 128;
    constexpr int N_ROT = detail::kQsaNRot;

    const int r_loc = static_cast<int>(blockIdx.x);
    const int d     = static_cast<int>(threadIdx.x);
    if (r_loc >= tile_rows) return;

    const int r_glob = row_offset + r_loc;
    const int32_t slot = __ldg(d_row_to_slot_full + r_glob);
    if (slot < 0) return;

    const int pos = __ldg(d_row_pos_full + r_glob);
    if (pos + 1 <= idx_budget) return; // Dense causal bypass; indexer scores not used!
    const int blk = pos >> 2;
    if (blk >= scores_stride) return;

    const int p0         = blk << 2;
    const int tok_in_blk = pos & 3;
    const int cnt        = tok_in_blk + 1;
    const int stride     = (H_idx + 1) * D_IDX;
    const int k_off      = H_idx * D_IDX + d;
    const float* raw_ptr = slab.idx_k_raw_ptr(slot, qsa_layer_idx);

    float sum_v = 0.0f;
    for (int j = 0; j < cnt; ++j) {
        const int abs_p = p0 + j;
        const int r_src = r_glob - (pos - abs_p);
        if (r_src >= 0 &&
            __ldg(d_row_to_slot_full + r_src) == slot &&
            __ldg(d_row_pos_full + r_src) == abs_p) {
            sum_v += __bfloat162float(__ldg(QK_raw_full + static_cast<size_t>(r_src) * stride + k_off));
        } else {
            sum_v += raw_ptr[static_cast<size_t>(j) * D_IDX + d];
        }
    }
    const float mean_v = sum_v / static_cast<float>(cnt);

    __shared__ float sh_v[D_IDX];
    __shared__ float sh_r[4];

    float ss = mean_v * mean_v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_r[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (d == 0) sh_r[0] = rsqrtf(v / static_cast<float>(D_IDX) + eps);
    }
    __syncthreads();
    sh_v[d] = mean_v * sh_r[0] * __ldg(k_norm_w + d);
    __syncthreads();

    float out_v = sh_v[d];
    if (d < N_ROT) {
        constexpr int half = N_ROT >> 1;
        const int pi = (d < half) ? d : (d - half);
        const float ang = static_cast<float>(p0) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        const float x0 = sh_v[pi], x1 = sh_v[pi + half];
        out_v = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    __syncthreads();
    sh_v[d] = out_v;

    float amax = fabsf(out_v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    if ((d & 31) == 0) sh_r[d >> 5] = amax;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (d == 0) sh_r[0] = fmaxf(v / 127.0f, 1e-8f);
    }
    __syncthreads();

    if (d < 32) {
        const float ks     = sh_r[0];
        const float inv_ks = 1.0f / ks;
        int32_t kv = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_ks, -127.0f), 127.0f));
            kv |= (q & 0xFF) << (c * 8);
        }
        float total = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            const int32_t qv = __ldg(Q_i8x4_tile + (static_cast<size_t>(r_loc) * H_idx + h) * 32 + d);
            int dot = __dp4a(qv, kv, 0);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            if (d == 0) {
                total += fmaxf(static_cast<float>(dot) * __ldg(Q_sc_tile + static_cast<size_t>(r_loc) * H_idx + h) * ks, 0.0f);
            }
        }
        if (d == 0) {
            d_scores_fp16[static_cast<size_t>(r_loc) * scores_stride + blk] = __float2half(fminf(total, 65504.0f));
        }
    }
}

inline void launch_qwen4_batch_qsa_idx_fix_self_block_score(
    const __nv_bfloat16*           QK_raw_full,
    const float*                   k_norm_w,
    const Qwen4BatchStateSlabDesc& slab,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot_full,
    const int32_t*                 d_row_pos_full,
    const int32_t*                 Q_i8x4_tile,
    const float*                   Q_sc_tile,
    __half*                        d_scores_fp16,
    int row_offset, int tile_rows, int scores_stride,
    int idx_budget = 2048, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr
) {
    (void)D_idx;
    if (tile_rows <= 0 || scores_stride <= 0) return;
    qwen4_batch_qsa_idx_fix_self_block_score_fp16_kernel<<<static_cast<unsigned>(tile_rows), 128, 0, stream>>>(
        QK_raw_full, k_norm_w, slab, qsa_layer_idx, d_row_to_slot_full, d_row_pos_full,
        Q_i8x4_tile, Q_sc_tile, d_scores_fp16, row_offset, tile_rows, scores_stride,
        idx_budget, H_idx, rope_theta, eps);
}

// Kernel 10a: Batched QSA Paged Indexer Scorer (CUDA-Graph safe, per-row dense bypass, 0 B SMEM, 0 spills!)
static __global__ __launch_bounds__(256, 2)
void qwen4_batch_qsa_idx_score_paged_kernel(
    const int32_t* __restrict__ Q_i8x4,        // [n_rows, 4, 32]
    const float*   __restrict__ Q_sc,          // [n_rows, 4]
    Qwen4BatchQsaKvDesc         kv_desc,
    int                         qsa_layer_idx,
    const int32_t* __restrict__ d_row_to_slot, // [n_rows]
    const int32_t* __restrict__ d_row_pos,     // [n_rows]
    __half*        __restrict__ d_scores_fp16, // [n_rows, scores_stride]
    int n_rows, int scores_stride, int idx_budget,
    int exclude_unwritten_self_blk
) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= n_rows) return;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int pos        = __ldg(d_row_pos + r);
    const int causal_len = pos + 1;
    if (causal_len <= idx_budget) return; // Per-row dense bypass!

    const int nb_eff            = min(scores_stride, (pos >> 2) + 1);
    const int unwritten_self    = (exclude_unwritten_self_blk && ((pos & 3) == 0)) ? (pos >> 2) : -1;
    const int warp   = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int grp    = lane >> 2; // 0..7 -> 8 consecutive K-blocks per warp (always same 128-blk page!)
    const int sub    = lane & 3;  // 0..3 -> 32B (8 int32) per lane
    const int nwarps = static_cast<int>(gridDim.x) * 8;
    const int wid    = static_cast<int>(blockIdx.x) * 8 + warp;

    if (wid * 8 >= nb_eff) return;

    const float* qsc_row   = Q_sc   + static_cast<size_t>(r) * 4;
    const int32_t* qi8_row = Q_i8x4 + static_cast<size_t>(r) * 128;
    const float qs0 = __ldg(qsc_row + 0);
    const float qs1 = __ldg(qsc_row + 1);
    const float qs2 = __ldg(qsc_row + 2);
    const float qs3 = __ldg(qsc_row + 3);

    int32_t q0[8], q1[8], q2[8], q3[8];
    auto load_q = [&](int h, int32_t (&dst)[8]) {
        const int4 v0 = __ldg(reinterpret_cast<const int4*>(qi8_row + h * 32 + sub * 8));
        const int4 v1 = __ldg(reinterpret_cast<const int4*>(qi8_row + h * 32 + sub * 8 + 4));
        dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
        dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
    };
    load_q(0, q0);
    load_q(1, q1);
    load_q(2, q2);
    load_q(3, q3);

    __half* s_row = d_scores_fp16 + static_cast<size_t>(r) * scores_stride;
    const int stride_blks = nwarps * 8;

    for (int b0 = wid * 8; b0 < nb_eff; b0 += stride_blks) {
        // Because b0 is a multiple of 8 and 128 % 8 == 0, all 8 blocks b0..b0+7 share ONE page!
        const int32_t phys_page = kv_desc.lookup_page(slot, b0 >> 7);
        const int b = b0 + grp;
        const bool is_unwritten = (b == unwritten_self);
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        float ks = 0.0f;
        if (b < nb_eff && !is_unwritten && phys_page >= 0) {
            const int blk_in_page = b & 127;
            const int32_t* k_i8_page = reinterpret_cast<const int32_t*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 2));
            const float*   k_sc_page = reinterpret_cast<const float*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 3));
            int32_t kv[8];
            detail::ldg256_i32x8(k_i8_page + static_cast<size_t>(blk_in_page) * 32 + sub * 8, kv);
            if (sub == 0) ks = __ldg(k_sc_page + blk_in_page);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                d0 = __dp4a(q0[i], kv[i], d0);
                d1 = __dp4a(q1[i], kv[i], d1);
                d2 = __dp4a(q2[i], kv[i], d2);
                d3 = __dp4a(q3[i], kv[i], d3);
            }
        }
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o);
            d2 += __shfl_xor_sync(0xffffffffu, d2, o);
            d3 += __shfl_xor_sync(0xffffffffu, d3, o);
        }
        float s = 0.0f;
        if (sub == 0 && b < nb_eff) {
            if (is_unwritten) {
                s = __uint_as_float(0xFF800000u); // -inf (block not packed yet at L-3!)
            } else {
                const float h0 = static_cast<float>(max(d0, 0)) * qs0;
                const float h1 = static_cast<float>(max(d1, 0)) * qs1;
                const float h2 = static_cast<float>(max(d2, 0)) * qs2;
                const float h3 = static_cast<float>(max(d3, 0)) * qs3;
                s = ((h0 + h1) + (h2 + h3)) * ks;
            }
        }
        const float sc   = is_unwritten ? __uint_as_float(0xFF800000u) : fminf(s, 65504.0f);
        const float s_hi = __shfl_down_sync(0xffffffffu, sc, 4);
        const __half2 h2 = __floats2half2_rn(sc, s_hi);
        const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&h2);
        const uint32_t w0 = __shfl_sync(0xffffffffu, u2, 0);
        const uint32_t w1 = __shfl_sync(0xffffffffu, u2, 8);
        const uint32_t w2 = __shfl_sync(0xffffffffu, u2, 16);
        const uint32_t w3 = __shfl_sync(0xffffffffu, u2, 24);
        if (b0 + 7 < nb_eff && ((reinterpret_cast<uintptr_t>(s_row + b0) & 15u) == 0u)) {
            if (lane == 0) *reinterpret_cast<uint4*>(s_row + b0) = make_uint4(w0, w1, w2, w3);
        } else if (sub == 0 && b < nb_eff) {
            s_row[b] = __float2half_rn(sc);
        }
    }
}

inline void launch_qwen4_batch_qsa_idx_score_paged(
    const int32_t*             Q_i8x4,
    const float*               Q_sc,
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    __half*                    d_scores_fp16,
    int n_rows, int scores_stride,
    int idx_budget = 2048, int H_idx = 4, int D_idx = 128,
    cudaStream_t stream = nullptr,
    bool exclude_unwritten_self_blk = false
) {
    (void)H_idx; (void)D_idx;
    if (n_rows <= 0 || scores_stride <= 0 || kv_desc.num_sub_tensors < 4) return;
    int s_blks = (scores_stride + 63) / 64;
    const int max_s = (n_rows <= 4) ? 64 : ((n_rows <= 16) ? 16 : 8);
    if (s_blks > max_s) s_blks = max_s;
    if (s_blks < 1) s_blks = 1;
    const dim3 grid(static_cast<unsigned>(s_blks), static_cast<unsigned>(n_rows));
    qwen4_batch_qsa_idx_score_paged_kernel<<<grid, 256, 0, stream>>>(
        Q_i8x4, Q_sc, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos, d_scores_fp16,
        n_rows, scores_stride, idx_budget, exclude_unwritten_self_blk ? 1 : 0);
}

// Kernel 10b: Batched QSA Indexer Top-K (`B_budget = 512`, CUDA-Graph safe, 11.2 KiB SMEM, 0 spills!)
// Exact 9+7-bit radix histogram + deterministic ascending block-ID tie-break matching `qsa_topk_z2_single_reg_kernel`.
static __global__ __launch_bounds__(256, 2)
void qwen4_batch_qsa_idx_topk_kernel(
    const __half*  __restrict__ d_scores_fp16,   // [n_rows, scores_stride]
    const int32_t* __restrict__ d_row_to_slot,   // [n_rows]
    const int32_t* __restrict__ d_row_pos,       // [n_rows]
    int32_t*       __restrict__ d_sparse_blocks, // [n_rows, B_budget]
    int n_rows, int scores_stride, int B_budget, int idx_budget
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;

    if (__ldg(d_row_to_slot + r) < 0) return;

    const int pos        = __ldg(d_row_pos + r);
    const int causal_len = pos + 1;
    if (causal_len <= idx_budget) return; // Per-row dense bypass!

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int eff_B   = min(B_budget, kQwen4BatchIdxBudgetBlocks);
    const int max_blk = max(0, min(scores_stride, (pos >> 2) + 1));
    int32_t* out = d_sparse_blocks + static_cast<size_t>(r) * B_budget;
    if (max_blk <= eff_B) {
        for (int i = tid; i < B_budget; i += 256) out[i] = (i < max_blk) ? i : max_blk;
        return;
    }

    union SingleUnion {
        alignas(16) uint32_t hist[4][detail::kTopkHiBins]; // 8 KB
        alignas(16) uint32_t cand[detail::kTopkMaxCand];   // 8 KB
    };
    __shared__ SingleUnion sh_u;
    __shared__ uint32_t sh_lo_hist[2][detail::kTopkLoBins]; // 1 KB
    __shared__ alignas(16) int32_t sh_win_id[512];          // 2 KB
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_t_hi;
    __shared__ uint32_t sh_cnt_eq_hi;
    __shared__ uint32_t sh_rem1;
    __shared__ uint32_t sh_t_lo;
    __shared__ uint32_t sh_gt_lo;
    __shared__ uint32_t sh_cnt_lo;
    __shared__ uint32_t sh_cnt_out;
    __shared__ uint32_t sh_cnt_cand;

    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* h4 = reinterpret_cast<uint4*>(sh_u.hist);
        h4[tid]       = z4;
        h4[tid + 256] = z4;
        sh_lo_hist[tid >> 7][tid & 127] = 0u;
        if (tid == 0) { sh_cnt_out = 0u; sh_cnt_cand = 0u; }
    }
    __syncthreads();

    uint32_t* const sh_bank  = sh_u.hist[warp & 3];
    const __half*   srow     = d_scores_fp16 + static_cast<size_t>(r) * scores_stride;
    const uintptr_t addr     = reinterpret_cast<uintptr_t>(srow);
    const int lead           = min(max_blk, static_cast<int>((16u - ((addr >> 1) & 15u)) & 15u));
    const int rem_blk        = max_blk - lead;
    const int n16_tot        = rem_blk >> 4;
    const int tail_beg       = lead + (n16_tot << 4);
    const detail::u256_t* p16 = reinterpret_cast<const detail::u256_t*>(srow + lead);
    const uint16_t* srow_u16  = reinterpret_cast<const uint16_t*>(srow);

    const bool reg_cached = (n16_tot <= 512);
    uint4 rk0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rk1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rk2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rk3 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t th_max = 0u;

    auto cvt_u4_hist = [&](const uint4& raw, uint4& rk_out) {
        rk_out.x = detail::half2_bits_to_sortable_u16x2(raw.x);
        rk_out.y = detail::half2_bits_to_sortable_u16x2(raw.y);
        rk_out.z = detail::half2_bits_to_sortable_u16x2(raw.z);
        rk_out.w = detail::half2_bits_to_sortable_u16x2(raw.w);
        detail::hist_add_u16x2_hi9(sh_bank, rk_out.x);
        detail::hist_add_u16x2_hi9(sh_bank, rk_out.y);
        detail::hist_add_u16x2_hi9(sh_bank, rk_out.z);
        detail::hist_add_u16x2_hi9(sh_bank, rk_out.w);
        const uint32_t m2 = __vmaxu2(__vmaxu2(rk_out.x, rk_out.y), __vmaxu2(rk_out.z, rk_out.w));
        th_max = max(th_max, detail::hmax_u16x2(m2));
    };

    if (tid < lead) {
        const uint32_t k = static_cast<uint32_t>(detail::half_bits_to_sortable_u16(__ldg(srow_u16 + tid)));
        atomicAdd(&sh_bank[k >> detail::kTopkLoBits], 1u);
    }
    if (reg_cached) {
        if (tid < n16_tot) {
            const detail::u256_t v = detail::ldg256_u256(p16 + tid);
            cvt_u4_hist(v.a, rk0);
            cvt_u4_hist(v.b, rk1);
        }
        if (tid + 256 < n16_tot) {
            const detail::u256_t v = detail::ldg256_u256(p16 + tid + 256);
            cvt_u4_hist(v.a, rk2);
            cvt_u4_hist(v.b, rk3);
        }
    } else {
        for (int i16 = tid; i16 < n16_tot; i16 += 256) {
            const detail::u256_t v = detail::ldg256_u256(p16 + i16);
            detail::hist_add_vec8_hi9(sh_bank, v.a);
            detail::hist_add_vec8_hi9(sh_bank, v.b);
        }
    }
    if (tail_beg + tid < max_blk) {
        const uint32_t k = static_cast<uint32_t>(detail::half_bits_to_sortable_u16(__ldg(srow_u16 + tail_beg + tid)));
        atomicAdd(&sh_bank[k >> detail::kTopkLoBits], 1u);
    }
    __syncthreads();

    const int b0 = (detail::kTopkHiBins - 1) - (tid << 1);
    const int b1 = b0 - 1;
    const uint32_t c0   = sh_u.hist[0][b0] + sh_u.hist[1][b0] + sh_u.hist[2][b0] + sh_u.hist[3][b0];
    const uint32_t c1   = sh_u.hist[0][b1] + sh_u.hist[1][b1] + sh_u.hist[2][b1] + sh_u.hist[3][b1];
    const uint32_t sum2 = c0 + c1;
    uint32_t blk_exc = 0u, tot_h = 0u;
    detail::block_prefix_256(sum2, sh_w_sum, sh_w_exc, warp, lane, blk_exc, tot_h);
    const uint32_t blk_inc = blk_exc + sum2;
    const uint32_t B_u32   = static_cast<uint32_t>(eff_B);
    if (blk_exc < B_u32 && blk_inc >= B_u32) {
        if (blk_exc + c0 >= B_u32) {
            sh_t_hi = static_cast<uint32_t>(b0); sh_cnt_eq_hi = c0; sh_rem1 = B_u32 - blk_exc;
        } else {
            sh_t_hi = static_cast<uint32_t>(b1); sh_cnt_eq_hi = c1; sh_rem1 = B_u32 - (blk_exc + c0);
        }
    }
    __syncthreads();

    const uint32_t t_hi      = sh_t_hi;
    const uint32_t t_hi_lo   = t_hi << detail::kTopkLoBits;
    const uint32_t t_hi_end  = (t_hi + 1u) << detail::kTopkLoBits;
    const uint32_t cnt_eq_hi = sh_cnt_eq_hi;
    const uint32_t rem1      = sh_rem1;
    const bool exact_hi      = (cnt_eq_hi == rem1);
    const bool compact_ok    = (!exact_hi) && (cnt_eq_hi <= static_cast<uint32_t>(detail::kTopkMaxCand));
    const int  l_bank        = warp & 1;

    auto emit_u4_keys = [&](uint32_t k01, uint32_t k23, uint32_t k45, uint32_t k67, int blk0) {
        uint32_t ge_mask = detail::ge_mask_u4(k01, k23, k45, k67, t_hi_lo);
        while (ge_mask != 0u) {
            const int j = __ffs(ge_mask) - 1;
            ge_mask &= (ge_mask - 1u);
            const uint32_t k = detail::extract_u16_from_u4(k01, k23, k45, k67, j);
            const int blk_id = blk0 + j;
            if (exact_hi || k >= t_hi_end) {
                const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                if (idx < B_u32) sh_win_id[idx] = blk_id;
            } else {
                const uint32_t lo = k & 127u;
                if (compact_ok) {
                    const uint32_t cidx = atomicAdd(&sh_cnt_cand, 1u);
                    if (cidx < static_cast<uint32_t>(detail::kTopkMaxCand)) {
                        sh_u.cand[cidx] = (lo << 25) | static_cast<uint32_t>(blk_id);
                    }
                }
                atomicAdd(&sh_lo_hist[l_bank][lo], 1u);
            }
        }
    };

    auto emit_scalar = [&](uint32_t k, int blk_id) {
        if (k < t_hi_lo) return;
        if (exact_hi || k >= t_hi_end) {
            const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
            if (idx < B_u32) sh_win_id[idx] = blk_id;
        } else {
            const uint32_t lo = k & 127u;
            if (compact_ok) {
                const uint32_t cidx = atomicAdd(&sh_cnt_cand, 1u);
                if (cidx < static_cast<uint32_t>(detail::kTopkMaxCand)) {
                    sh_u.cand[cidx] = (lo << 25) | static_cast<uint32_t>(blk_id);
                }
            }
            atomicAdd(&sh_lo_hist[l_bank][lo], 1u);
        }
    };

    if (tid < lead) {
        emit_scalar(static_cast<uint32_t>(detail::half_bits_to_sortable_u16(__ldg(srow_u16 + tid))), tid);
    }
    if (reg_cached) {
        if (th_max >= t_hi_lo) {
            #pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const int i16 = tid + ((q >= 2) ? 256 : 0);
                if (i16 < n16_tot) {
                    const uint4 rr = (q == 0) ? rk0 : ((q == 1) ? rk1 : ((q == 2) ? rk2 : rk3));
                    const uint32_t m2 = __vmaxu2(__vmaxu2(rr.x, rr.y), __vmaxu2(rr.z, rr.w));
                    if (detail::hmax_u16x2(m2) >= t_hi_lo) {
                        emit_u4_keys(rr.x, rr.y, rr.z, rr.w, lead + (i16 << 4) + ((q & 1) << 3));
                    }
                }
            }
        }
    } else {
        for (int i16 = tid; i16 < n16_tot; i16 += 256) {
            const detail::u256_t v = detail::ldg256_u256(p16 + i16);
            const uint32_t a0  = detail::half2_bits_to_sortable_u16x2(v.a.x);
            const uint32_t a1  = detail::half2_bits_to_sortable_u16x2(v.a.y);
            const uint32_t a2  = detail::half2_bits_to_sortable_u16x2(v.a.z);
            const uint32_t a3  = detail::half2_bits_to_sortable_u16x2(v.a.w);
            const uint32_t bb0 = detail::half2_bits_to_sortable_u16x2(v.b.x);
            const uint32_t bb1 = detail::half2_bits_to_sortable_u16x2(v.b.y);
            const uint32_t bb2 = detail::half2_bits_to_sortable_u16x2(v.b.z);
            const uint32_t bb3 = detail::half2_bits_to_sortable_u16x2(v.b.w);
            const uint32_t ma  = __vmaxu2(__vmaxu2(a0, a1), __vmaxu2(a2, a3));
            const uint32_t mb  = __vmaxu2(__vmaxu2(bb0, bb1), __vmaxu2(bb2, bb3));
            if (detail::hmax_u16x2(__vmaxu2(ma, mb)) >= t_hi_lo) {
                const int blk0 = lead + (i16 << 4);
                #pragma unroll 1
                for (int sub = 0; sub < 2; ++sub) {
                    if (detail::hmax_u16x2(sub == 0 ? ma : mb) >= t_hi_lo) {
                        emit_u4_keys(sub == 0 ? a0 : bb0, sub == 0 ? a1 : bb1,
                                     sub == 0 ? a2 : bb2, sub == 0 ? a3 : bb3,
                                     blk0 + (sub << 3));
                    }
                }
            }
        }
    }
    if (tail_beg + tid < max_blk) {
        emit_scalar(static_cast<uint32_t>(detail::half_bits_to_sortable_u16(__ldg(srow_u16 + tail_beg + tid))), tail_beg + tid);
    }
    __syncthreads();

    if (!exact_hi) {
        if (warp == 0) {
            const int lb0 = (detail::kTopkLoBins - 1) - (lane << 2);
            detail::scan_lo128_warp0(
                sh_lo_hist[0][lb0 - 0] + sh_lo_hist[1][lb0 - 0],
                sh_lo_hist[0][lb0 - 1] + sh_lo_hist[1][lb0 - 1],
                sh_lo_hist[0][lb0 - 2] + sh_lo_hist[1][lb0 - 2],
                sh_lo_hist[0][lb0 - 3] + sh_lo_hist[1][lb0 - 3],
                lb0, rem1, lane, sh_t_lo, sh_gt_lo, sh_cnt_lo);
        }
        __syncthreads();

        const uint32_t t_lo      = sh_t_lo;
        const uint32_t gt_lo_cnt = sh_gt_lo;
        const uint32_t cnt_eq_lo = sh_cnt_lo;
        const uint32_t tie_q     = rem1 - gt_lo_cnt;

        if (compact_ok) {
            const uint32_t n_cand = min(sh_cnt_cand, static_cast<uint32_t>(detail::kTopkMaxCand));
            const uint32_t n_loop = (n_cand + 255u) & ~255u;
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_loop; i += 256u) {
                bool is_w = false;
                int32_t b = 0;
                if (i < n_cand) {
                    const uint32_t entry = sh_u.cand[i];
                    const uint32_t lo    = entry >> 25;
                    b = static_cast<int32_t>(entry & 0x01FFFFFFu);
                    if (lo > t_lo || (lo == t_lo && cnt_eq_lo == tie_q)) is_w = true;
                    sh_u.cand[i] = (lo == t_lo) ? static_cast<uint32_t>(b) : 0x7FFFFFFFu;
                }
                detail::warp_append_i32(is_w, b, &sh_cnt_out, sh_win_id, B_u32, lane);
            }
            __syncthreads();
            if (cnt_eq_lo > tie_q) {
                int32_t* tie_in_place = reinterpret_cast<int32_t*>(sh_u.cand);
                detail::bitonic_sort_smem_i32_256(tie_in_place, static_cast<int>(n_cand), tid);
                const uint32_t base_out = sh_cnt_out;
                for (uint32_t i = static_cast<uint32_t>(tid); i < tie_q; i += 256u) {
                    if (base_out + i < B_u32) sh_win_id[base_out + i] = tie_in_place[i];
                }
                __syncthreads();
            }
        } else {
            // Exact deterministic ascending overflow scan when > 2048 candidates share top-9 bin
            const uint32_t t_key = t_hi_lo | t_lo;
            int32_t* sh_tie_out  = reinterpret_cast<int32_t*>(sh_u.cand);
            uint32_t cur_tie     = 0u;
            for (int base = 0; base < max_blk; base += 256) {
                if (gt_lo_cnt == 0u && cur_tie >= tie_q) break;
                const int b = base + tid;
                uint32_t is_eq = 0u;
                if (b < max_blk) {
                    const uint32_t k = static_cast<uint32_t>(detail::half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
                    if (k == t_key) is_eq = 1u;
                    else if (gt_lo_cnt != 0u && k > t_key && k < t_hi_end) {
                        const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                        if (idx < B_u32) sh_win_id[idx] = b;
                    }
                }
                if (cur_tie < tie_q) {
                    uint32_t my_exc = 0u, iter_tot = 0u;
                    detail::block_prefix_256(is_eq, sh_w_sum, sh_w_exc, warp, lane, my_exc, iter_tot);
                    if (is_eq && (cur_tie + my_exc) < tie_q) sh_tie_out[cur_tie + my_exc] = b;
                    cur_tie = min(tie_q, cur_tie + iter_tot);
                    __syncthreads();
                }
            }
            __syncthreads();
            const uint32_t base_out = sh_cnt_out;
            for (uint32_t i = static_cast<uint32_t>(tid); i < tie_q; i += 256u) {
                if (base_out + i < B_u32) sh_win_id[base_out + i] = sh_tie_out[i];
            }
            __syncthreads();
        }
    }

    detail::bitonic_sort_smem_i32_256(sh_win_id, eff_B, tid);
    if (((eff_B & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
        const int B4 = eff_B >> 2;
        const int4* src4 = reinterpret_cast<const int4*>(sh_win_id);
        int4* dst4       = reinterpret_cast<int4*>(out);
        for (int i = tid; i < B4; i += 256) dst4[i] = src4[i];
    } else {
        for (int i = tid; i < eff_B; i += 256) out[i] = sh_win_id[i];
    }
}

inline void launch_qwen4_batch_qsa_idx_topk(
    const __half*  d_scores_fp16,
    const int32_t* d_row_to_slot,
    const int32_t* d_row_pos,
    int32_t*       d_sparse_blocks,
    int n_rows, int scores_stride,
    int B_budget = kQwen4BatchIdxBudgetBlocks,
    int idx_budget = 2048,
    cudaStream_t stream = nullptr
) {
    if (n_rows <= 0 || scores_stride <= 0 || B_budget <= 0) return;
    qwen4_batch_qsa_idx_topk_kernel<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
        d_scores_fp16, d_row_to_slot, d_row_pos, d_sparse_blocks, n_rows, scores_stride, B_budget, idx_budget);
}

// Kernels 11 & 12: Batched QSA Paged Attention (`BF16`/`K8V8`/`K4V4`, `FUSE_H64_ROT` false/true)
// Unified Split-KV (`S_eff = 1` fast-path skips `part_m/l/o` completely!) + Deterministic Ascending Reduce.
// Zero BF16 7-bit dot truncation, 0 B SMEM, 0 B spills, dummy-row invariant!
template <Qwen4BatchKvMode KV_MODE, bool FUSE_H64_ROT>
static __global__ __launch_bounds__(256, 2)
void qwen4_batch_qsa_split_kernel(
    const __nv_bfloat16* __restrict__ Q,                // [n_rows, Hq, 256]
    const __nv_bfloat16* __restrict__ gate,             // [n_rows, gate_row_stride] or nullptr
    int                               gate_row_stride,
    Qwen4BatchQsaKvDesc               kv_desc,
    int                               qsa_layer_idx,
    const int32_t*       __restrict__ d_row_to_slot,    // [n_rows]
    const int32_t*       __restrict__ d_row_pos,        // [n_rows]
    const int32_t*       __restrict__ d_sparse_blocks,  // optional [n_rows, idx_budget_blocks]
    int                               idx_budget_blocks,
    float*               __restrict__ part_m,           // [n_rows, Hq, S_launch] (nullable if S_launch==1)
    float*               __restrict__ part_l,           // [n_rows, Hq, S_launch]
    float*               __restrict__ part_o,           // [n_rows, Hq, S_launch, 256]
    __nv_bfloat16*       __restrict__ Y,                // [n_rows, Hq, 256] (or __half* if FUSE_H64_ROT)
    int n_rows, int Hq, int Hkv, int S_launch
) {
    constexpr int   D     = detail::kQsaHeadDim; // 256
    constexpr float scale = 0.0625f;             // 1 / sqrt(256)

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int sp       = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int hq_grp   = (n_hq_grp == 1) ? 0     : (lin_x - sp * n_hq_grp);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int r        = static_cast<int>(blockIdx.z);
    if (r >= n_rows || hkv >= Hkv) return;

    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int hq_local = hq_grp * 8 + warp;
    if (hq_local >= gqa) return;
    const int hq = hkv * gqa + hq_local;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) {
        if (sp == 0) {
            const size_t y_off = (static_cast<size_t>(r) * Hq + hq) * D + lane * 8;
            *reinterpret_cast<uint4*>(Y + y_off) = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    const int  pos        = __ldg(d_row_pos + r);
    const int  causal_len = pos + 1;
    const bool use_sparse = (d_sparse_blocks != nullptr) && (idx_budget_blocks > 0) &&
                            (causal_len > idx_budget_blocks * 4);
    const int  total_blks = (causal_len > 0)
        ? (use_sparse ? idx_budget_blocks : ((causal_len + 3) >> 2))
        : 0;

    const int S_eff = detail::qsa_compute_s_eff(total_blks, S_launch);
    if (sp >= S_eff) return;

    const int b_chunk = (total_blks + S_eff - 1) / S_eff;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);

    // Load Q[r, hq, lane*8 .. lane*8+7] into FP32 registers
    const uint4 qraw = __ldg(reinterpret_cast<const uint4*>(
        Q + (static_cast<size_t>(r) * Hq + hq) * D + lane * 8));
    const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    float qf[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(qv[p]);
        qf[p * 2 + 0] = f.x;
        qf[p * 2 + 1] = f.y;
    }

    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i   = -1e30f;
    float l_i   = 0.0f;
    const int32_t* sblk_row = use_sparse ? (d_sparse_blocks + static_cast<size_t>(r) * idx_budget_blocks) : nullptr;

    if constexpr (KV_MODE == QWEN4_KV_BF16) {
        // Exact FP32 Q@K^T and P@V — ZERO BF16 7-bit dot truncation!
        #pragma unroll
        for (int i = 0; i < 8; ++i) qf[i] *= scale;

        for (int bi = blk_beg; bi < blk_end; ++bi) {
            const int blk_id = use_sparse ? __ldg(sblk_row + bi) : bi;
            if (blk_id < 0) continue;
            const int kv_base_pos = blk_id << 2;
            if (kv_base_pos >= causal_len) continue;

            const int32_t phys_page = kv_desc.lookup_page(slot, blk_id >> 7);
            if (phys_page < 0) continue;
            const int slot0 = (blk_id & 127) << 2;
            const size_t base_off = (static_cast<size_t>(hkv) * 512 + slot0) * D + lane * 8;
            const __nv_bfloat16* k_page = reinterpret_cast<const __nv_bfloat16*>(
                kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 0));
            const __nv_bfloat16* v_page = reinterpret_cast<const __nv_bfloat16*>(
                kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 1));

            float d4[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (kv_base_pos + j < causal_len) {
                    const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(
                        k_page + base_off + static_cast<size_t>(j) * D));
                    const auto* kv = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 kf = __bfloat1622float2(kv[p]);
                        dot = fmaf(qf[p * 2 + 0], kf.x, dot);
                        dot = fmaf(qf[p * 2 + 1], kf.y, dot);
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                    d4[j] = dot;
                } else {
                    d4[j] = -1e30f;
                }
            }

            const float m_blk   = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
            const float m_new   = fmaxf(m_i, m_blk);
            const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            const float w0 = (kv_base_pos + 0 < causal_len) ? __expf(d4[0] - m_new) : 0.0f;
            const float w1 = (kv_base_pos + 1 < causal_len) ? __expf(d4[1] - m_new) : 0.0f;
            const float w2 = (kv_base_pos + 2 < causal_len) ? __expf(d4[2] - m_new) : 0.0f;
            const float w3 = (kv_base_pos + 3 < causal_len) ? __expf(d4[3] - m_new) : 0.0f;

            #pragma unroll
            for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

            const float ws[4] = {w0, w1, w2, w3};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (kv_base_pos + j < causal_len) {
                    const uint4 vraw = __ldg(reinterpret_cast<const uint4*>(
                        v_page + base_off + static_cast<size_t>(j) * D));
                    const auto* vv = reinterpret_cast<const __nv_bfloat162*>(&vraw);
                    const float w  = ws[j];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 vf = __bfloat1622float2(vv[p]);
                        o8[p * 2 + 0] = fmaf(w, vf.x, o8[p * 2 + 0]);
                        o8[p * 2 + 1] = fmaf(w, vf.y, o8[p * 2 + 1]);
                    }
                }
            }

            l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
            m_i = m_new;
        }
    } else if constexpr (KV_MODE == QWEN4_KV_K8V8) {
        // Exact per-head INT8 `__dp4a` -> INT32 -> FP32 Q@K^T + exact FP32 P@V (matches `qsa_r2_k8v8_accum_range`)
        float qamax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qamax = fmaxf(qamax, fabsf(qf[i]));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));
        const float q_sc        = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
        const float q_inv       = 1.0f / q_sc;
        const float q_sc_scaled = q_sc * scale;

        auto pack4_s8 = [&](float a, float b, float c, float d_v) -> int32_t {
            const int i0 = max(-127, min(127, __float2int_rn(a * q_inv)));
            const int i1 = max(-127, min(127, __float2int_rn(b * q_inv)));
            const int i2 = max(-127, min(127, __float2int_rn(c * q_inv)));
            const int i3 = max(-127, min(127, __float2int_rn(d_v * q_inv)));
            return static_cast<int32_t>((i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24));
        };
        const int32_t q8_0 = pack4_s8(qf[0], qf[1], qf[2], qf[3]);
        const int32_t q8_1 = pack4_s8(qf[4], qf[5], qf[6], qf[7]);

        const int k_lane_u32 = lane * 2;
        const int v_lane_u32 = 256 + lane * 8;

        for (int bi = blk_beg; bi < blk_end; ++bi) {
            const int blk_id = use_sparse ? __ldg(sblk_row + bi) : bi;
            if (blk_id < 0) continue;
            const int kv_base_pos = blk_id << 2;
            if (kv_base_pos >= causal_len) continue;

            const int32_t phys_page = kv_desc.lookup_page(slot, blk_id >> 7);
            if (phys_page < 0) continue;
            const int blk_in_page = blk_id & 127;
            const size_t blk_idx  = static_cast<size_t>(hkv) * 128 + blk_in_page;
            const uint32_t* blk_u32 = reinterpret_cast<const uint32_t*>(
                kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 0)) + blk_idx * 512;
            const float* sc_ptr = reinterpret_cast<const float*>(
                kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 1)) + blk_idx * 8;

            const float4 k_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr));
            const float4 v_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));

            float w0, w1, w2, w3;
            float m_new, exp_old;

            if (kv_base_pos + 3 < causal_len) {
                const uint2 k2_0 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + 0 * 64 + k_lane_u32));
                const uint2 k2_1 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + 1 * 64 + k_lane_u32));
                const uint2 k2_2 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + 2 * 64 + k_lane_u32));
                const uint2 k2_3 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + 3 * 64 + k_lane_u32));

                int32_t id0 = __dp4a(q8_1, static_cast<int32_t>(k2_0.y), __dp4a(q8_0, static_cast<int32_t>(k2_0.x), 0));
                int32_t id1 = __dp4a(q8_1, static_cast<int32_t>(k2_1.y), __dp4a(q8_0, static_cast<int32_t>(k2_1.x), 0));
                int32_t id2 = __dp4a(q8_1, static_cast<int32_t>(k2_2.y), __dp4a(q8_0, static_cast<int32_t>(k2_2.x), 0));
                int32_t id3 = __dp4a(q8_1, static_cast<int32_t>(k2_3.y), __dp4a(q8_0, static_cast<int32_t>(k2_3.x), 0));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    id0 += __shfl_xor_sync(0xffffffffu, id0, o);
                    id1 += __shfl_xor_sync(0xffffffffu, id1, o);
                    id2 += __shfl_xor_sync(0xffffffffu, id2, o);
                    id3 += __shfl_xor_sync(0xffffffffu, id3, o);
                }
                const float d0 = static_cast<float>(id0) * (q_sc_scaled * k_sc4.x);
                const float d1 = static_cast<float>(id1) * (q_sc_scaled * k_sc4.y);
                const float d2 = static_cast<float>(id2) * (q_sc_scaled * k_sc4.z);
                const float d3 = static_cast<float>(id3) * (q_sc_scaled * k_sc4.w);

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
                        const uint2 k2 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + j * 64 + k_lane_u32));
                        int32_t idot = __dp4a(q8_1, static_cast<int32_t>(k2.y), __dp4a(q8_0, static_cast<int32_t>(k2.x), 0));
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, o);
                        d4[j] = static_cast<float>(idot) * (q_sc_scaled * ksc[j]);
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

            uint4 vu0, vu1;
            detail::ldg256_u32x8(blk_u32 + v_lane_u32, vu0, vu1);

            #pragma unroll
            for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

            const float we0 = w0 * v_sc4.x;
            const float we1 = w1 * v_sc4.y;
            const float we2 = w2 * v_sc4.z;
            const float we3 = w3 * v_sc4.w;
            const uint32_t vw[8] = {vu0.x, vu0.y, vu0.z, vu0.w, vu1.x, vu1.y, vu1.z, vu1.w};

            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t pack = vw[p];
                const float v0 = static_cast<float>(static_cast<int8_t>(pack & 0xFFu));
                const float v1 = static_cast<float>(static_cast<int8_t>((pack >> 8) & 0xFFu));
                const float v2 = static_cast<float>(static_cast<int8_t>((pack >> 16) & 0xFFu));
                const float v3 = static_cast<float>(static_cast<int8_t>((pack >> 24) & 0xFFu));
                float acc = fmaf(we0, v0, o8[p]);
                acc   = fmaf(we1, v1, acc);
                acc   = fmaf(we2, v2, acc);
                o8[p] = fmaf(we3, v3, acc);
            }

            l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
            m_i = m_new;
        }
    } else { // QWEN4_KV_K4V4
        // Exact H256(Q) + offset-8 nibble `__dp4a` + FP32 P@V (matches `qsa_flash_split_gqa_k4v4_kernel`)
        detail::wht256_warp_8(qf, lane);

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

        for (int bi = blk_beg; bi < blk_end; ++bi) {
            const int blk_id = use_sparse ? __ldg(sblk_row + bi) : bi;
            if (blk_id < 0) continue;
            const int kv_base_pos = blk_id << 2;
            if (kv_base_pos >= causal_len) continue;

            const int32_t phys_page = kv_desc.lookup_page(slot, blk_id >> 7);
            if (phys_page < 0) continue;
            const int blk_in_page = blk_id & 127;
            const size_t blk_idx  = static_cast<size_t>(hkv) * 128 + blk_in_page;
            const uint32_t* blk_u32 = reinterpret_cast<const uint32_t*>(
                kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 0)) + blk_idx * 256;
            const float* sc_ptr = reinterpret_cast<const float*>(
                kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 1)) + blk_idx * 8;

            const float4 k_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr));
            const float4 v_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));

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

            const float we0      = w0 * v_sc4.x;
            const float we1      = w1 * v_sc4.y;
            const float we2      = w2 * v_sc4.z;
            const float we3      = w3 * v_sc4.w;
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
    }

    // S_eff == 1 fast path: write Y directly (ZERO part_m/l/o traffic!)
    if (S_eff == 1) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        if constexpr (KV_MODE == QWEN4_KV_K4V4) {
            detail::qsa_k4v4_epilogue_warp<FUSE_H64_ROT>(o8, inv_l, gate, gate_row_stride, Y, r, hq, Hq, lane);
        } else {
            detail::qsa_orig_epilogue_warp<FUSE_H64_ROT>(o8, inv_l, gate, gate_row_stride, Y, r, hq, Hq, lane);
        }
        return;
    }

    // Multi-split path: write partials [sp] for deterministic ascending reduce
    const size_t sp_idx = (static_cast<size_t>(r) * Hq + hq) * S_launch + sp;
    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
    reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
}

// Deterministic Ascending Split-KV Reduce + Optional Inverse H256 + Sigmoid Gate + Optional WHT-64
// Launched ONLY when `S_launch > 1`; skips rows with `slot < 0` or `S_eff == 1` cleanly!
template <bool IS_K4V4, bool FUSE_H64_ROT>
static __global__ __launch_bounds__(128, 4)
void qwen4_batch_qsa_reduce_kernel(
    const float*         __restrict__ part_m,          // [n_rows, Hq, S_launch]
    const float*         __restrict__ part_l,          // [n_rows, Hq, S_launch]
    const float*         __restrict__ part_o,          // [n_rows, Hq, S_launch, 256]
    const __nv_bfloat16* __restrict__ gate,            // [n_rows, gate_row_stride] or nullptr
    int                               gate_row_stride,
    __nv_bfloat16*       __restrict__ Y,               // [n_rows, Hq, 256] (or __half* if FUSE_H64_ROT)
    const int32_t*       __restrict__ d_row_to_slot,   // [n_rows]
    const int32_t*       __restrict__ d_row_pos,       // [n_rows]
    const int32_t*       __restrict__ d_sparse_blocks, // non-null iff sparse enabled
    int                               idx_budget_blocks,
    int n_rows, int Hq, int S_launch
) {
    constexpr int D = detail::kQsaHeadDim;
    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31; // 0..31 (8 dims/lane)
    const int hq   = static_cast<int>(blockIdx.x) * 4 + warp;
    const int r    = static_cast<int>(blockIdx.y);
    if (hq >= Hq || r >= n_rows) return;

    if (__ldg(d_row_to_slot + r) < 0) return; // already zeroed by split sp==0

    const int  pos        = __ldg(d_row_pos + r);
    const int  causal_len = pos + 1;
    const bool use_sparse = (d_sparse_blocks != nullptr) && (idx_budget_blocks > 0) &&
                            (causal_len > idx_budget_blocks * 4);
    const int  total_blks = (causal_len > 0)
        ? (use_sparse ? idx_budget_blocks : ((causal_len + 3) >> 2))
        : 0;
    const int  S_eff      = detail::qsa_compute_s_eff(total_blks, S_launch);
    if (S_eff <= 1) return; // Split kernel wrote Y directly!

    const size_t base_ml = (static_cast<size_t>(r) * Hq + hq) * S_launch;
    const size_t base_o  = base_ml * D + lane * 8;

    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int s = 0; s < S_eff; ++s) {
        const float ls = part_l[base_ml + s];
        if (ls <= 0.0f) continue;
        const float  ms = part_m[base_ml + s];
        const float* op = part_o + base_o + static_cast<size_t>(s) * D;
        const float4 p0 = *reinterpret_cast<const float4*>(op);
        const float4 p1 = *reinterpret_cast<const float4*>(op + 4);

        const float m_new = fmaxf(m_tot, ms);
        const float alpha = (l_tot > 0.0f) ? __expf(m_tot - m_new) : 0.0f;
        const float beta  = __expf(ms - m_new);
        o8[0] = fmaf(beta, p0.x, o8[0] * alpha);
        o8[1] = fmaf(beta, p0.y, o8[1] * alpha);
        o8[2] = fmaf(beta, p0.z, o8[2] * alpha);
        o8[3] = fmaf(beta, p0.w, o8[3] * alpha);
        o8[4] = fmaf(beta, p1.x, o8[4] * alpha);
        o8[5] = fmaf(beta, p1.y, o8[5] * alpha);
        o8[6] = fmaf(beta, p1.z, o8[6] * alpha);
        o8[7] = fmaf(beta, p1.w, o8[7] * alpha);
        l_tot = l_tot * alpha + ls * beta;
        m_tot = m_new;
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    if constexpr (IS_K4V4) {
        detail::qsa_k4v4_epilogue_warp<FUSE_H64_ROT>(o8, inv_l, gate, gate_row_stride, Y, r, hq, Hq, lane);
    } else {
        detail::qsa_orig_epilogue_warp<FUSE_H64_ROT>(o8, inv_l, gate, gate_row_stride, Y, r, hq, Hq, lane);
    }
}

template <Qwen4BatchKvMode KV_MODE, bool FUSE_H64_ROT>
inline void launch_qwen4_batch_qsa_impl(
    const __nv_bfloat16*       Q,
    const __nv_bfloat16*       gate,
    int                        gate_row_stride,
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    const int32_t*             d_sparse_blocks,
    int                        idx_budget_blocks,
    void*                      split_scratch,
    size_t                     split_scratch_bytes,
    int                        max_splits,
    __nv_bfloat16*             Y,
    int n_rows, int Hq, int Hkv,
    cudaStream_t stream
) {
    if (n_rows <= 0 || Hq <= 0 || Hkv <= 0) return;
    int S_launch = 1;
    detail::SplitScratchViews sv{nullptr, nullptr, nullptr};
    if (split_scratch != nullptr && split_scratch_bytes > 0 && max_splits > 1) {
        S_launch = detail::max_qsa_splits_fitting(n_rows, Hq, split_scratch_bytes, max_splits);
        if (S_launch > 1) {
            sv = detail::bind_qsa_split_scratch(split_scratch, n_rows, Hq, S_launch);
        }
    }

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const dim3 grid_split(
        static_cast<unsigned>(S_launch * n_hq_grp),
        static_cast<unsigned>(Hkv),
        static_cast<unsigned>(n_rows));
    qwen4_batch_qsa_split_kernel<KV_MODE, FUSE_H64_ROT><<<grid_split, 256, 0, stream>>>(
        Q, gate, gate_row_stride, kv_desc, qsa_layer_idx,
        d_row_to_slot, d_row_pos, d_sparse_blocks, idx_budget_blocks,
        sv.part_m, sv.part_l, sv.part_o, Y, n_rows, Hq, Hkv, S_launch);

    if (S_launch > 1) {
        const dim3 grid_red(static_cast<unsigned>((Hq + 3) / 4), static_cast<unsigned>(n_rows));
        qwen4_batch_qsa_reduce_kernel<(KV_MODE == QWEN4_KV_K4V4), FUSE_H64_ROT><<<grid_red, 128, 0, stream>>>(
            sv.part_m, sv.part_l, sv.part_o, gate, gate_row_stride, Y,
            d_row_to_slot, d_row_pos, d_sparse_blocks, idx_budget_blocks,
            n_rows, Hq, S_launch);
    }
}

inline void launch_qwen4_batch_qsa_dispatch(
    const __nv_bfloat16*       Q,
    const __nv_bfloat16*       gate,
    int                        gate_row_stride,
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    const int32_t*             d_sparse_blocks,
    int                        idx_budget_blocks,
    void*                      split_scratch,
    size_t                     split_scratch_bytes,
    int                        max_splits,
    __nv_bfloat16*             Y,
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot,
    cudaStream_t stream
) {
    if (kv_mode == QWEN4_KV_BF16) {
        if (fuse_h64_rot) {
            launch_qwen4_batch_qsa_impl<QWEN4_KV_BF16, true>(
                Q, gate, gate_row_stride, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos,
                d_sparse_blocks, idx_budget_blocks, split_scratch, split_scratch_bytes, max_splits,
                Y, n_rows, Hq, Hkv, stream);
        } else {
            launch_qwen4_batch_qsa_impl<QWEN4_KV_BF16, false>(
                Q, gate, gate_row_stride, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos,
                d_sparse_blocks, idx_budget_blocks, split_scratch, split_scratch_bytes, max_splits,
                Y, n_rows, Hq, Hkv, stream);
        }
    } else if (kv_mode == QWEN4_KV_K8V8) {
        if (fuse_h64_rot) {
            launch_qwen4_batch_qsa_impl<QWEN4_KV_K8V8, true>(
                Q, gate, gate_row_stride, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos,
                d_sparse_blocks, idx_budget_blocks, split_scratch, split_scratch_bytes, max_splits,
                Y, n_rows, Hq, Hkv, stream);
        } else {
            launch_qwen4_batch_qsa_impl<QWEN4_KV_K8V8, false>(
                Q, gate, gate_row_stride, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos,
                d_sparse_blocks, idx_budget_blocks, split_scratch, split_scratch_bytes, max_splits,
                Y, n_rows, Hq, Hkv, stream);
        }
    } else {
        if (fuse_h64_rot) {
            launch_qwen4_batch_qsa_impl<QWEN4_KV_K4V4, true>(
                Q, gate, gate_row_stride, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos,
                d_sparse_blocks, idx_budget_blocks, split_scratch, split_scratch_bytes, max_splits,
                Y, n_rows, Hq, Hkv, stream);
        } else {
            launch_qwen4_batch_qsa_impl<QWEN4_KV_K4V4, false>(
                Q, gate, gate_row_stride, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos,
                d_sparse_blocks, idx_budget_blocks, split_scratch, split_scratch_bytes, max_splits,
                Y, n_rows, Hq, Hkv, stream);
        }
    }
}

inline void launch_qwen4_batch_qsa_decode(
    const __nv_bfloat16*       Q,
    const __nv_bfloat16*       gate,
    int                        gate_row_stride,
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    const int32_t*             d_sparse_blocks,
    int                        idx_budget_blocks,
    void*                      split_scratch,
    size_t                     split_scratch_bytes,
    int                        max_splits,
    __nv_bfloat16*             Y,
    int B, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr
) {
    launch_qwen4_batch_qsa_dispatch(
        Q, gate, gate_row_stride, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos,
        d_sparse_blocks, idx_budget_blocks, split_scratch, split_scratch_bytes, max_splits,
        Y, B, Hq, Hkv, kv_mode, fuse_h64_rot, stream);
}

inline void launch_qwen4_batch_qsa_varlen_prefill(
    const __nv_bfloat16*       Q,
    const __nv_bfloat16*       gate,
    int                        gate_row_stride,
    const Qwen4BatchQsaKvDesc& kv_desc,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    const int32_t*             d_sparse_blocks,
    int                        idx_budget_blocks,
    void*                      split_scratch,
    size_t                     split_scratch_bytes,
    int                        max_splits,
    __nv_bfloat16*             Y,
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr
) {
    // When n_rows >= 85 (e.g. chunked prefill), n_rows * Hkv >= 170 CTAs already saturates GPU with S=1!
    const int eff_max_splits = (n_rows >= 85) ? 1 : max_splits;
    launch_qwen4_batch_qsa_dispatch(
        Q, gate, gate_row_stride, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos,
        d_sparse_blocks, idx_budget_blocks, split_scratch, split_scratch_bytes, eff_max_splits,
        Y, n_rows, Hq, Hkv, kv_mode, fuse_h64_rot, stream);
}

inline size_t qwen4_batch_qsa_split_scratch_bytes(int max_rows, int Hq, int max_splits) noexcept {
    return detail::qsa_split_scratch_bytes_for(max_rows, Hq, max_splits);
}

// ============================================================================
// Group D — Kernels 13..16: Emit Gather, Sparse Penalties, Sampler & Migration
// ============================================================================

// Kernel 13: Gather `n_emit <= 64` 4-stream HC rows `X_hc4[emit_row_idx[e], 0..3, :] -> X_emit_hc4[e, 0..3, :]`
static __global__ __launch_bounds__(256, 4)
void qwen4_batch_gather_emit_hc4_kernel(
    const __nv_bfloat16* __restrict__ X_hc4,          // [n_rows, 4, H]
    const int32_t*       __restrict__ d_emit_row_idx, // [n_emit]
    const int32_t*       __restrict__ d_emit_slot_id, // [n_emit]
    __nv_bfloat16*       __restrict__ X_emit_hc4,     // [n_emit, 4, H]
    int n_emit, int H
) {
    const int e   = static_cast<int>(blockIdx.x);
    const int s   = static_cast<int>(blockIdx.y); // 0..3
    const int tid = static_cast<int>(threadIdx.x);
    if (e >= n_emit || s >= 4) return;

    __nv_bfloat16* dst = X_emit_hc4 + (static_cast<size_t>(e) * 4 + s) * H;
    const bool is_dummy = (d_emit_slot_id != nullptr && __ldg(d_emit_slot_id + e) < 0);
    const bool vec_ok = ((H & 7) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);

    if (is_dummy) {
        if (vec_ok) {
            const int h8 = H >> 3;
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int i = tid; i < h8; i += 256) d4[i] = z4;
        } else {
            const __nv_bfloat16 z = __float2bfloat16(0.0f);
            for (int i = tid; i < H; i += 256) dst[i] = z;
        }
        return;
    }

    const int src_row = __ldg(d_emit_row_idx + e);
    const __nv_bfloat16* src = X_hc4 + (static_cast<size_t>(src_row) * 4 + s) * H;
    if (vec_ok && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
        const int h8 = H >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4*       d4 = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < h8; i += 256) d4[i] = __ldg(s4 + i);
    } else {
        for (int i = tid; i < H; i += 256) dst[i] = __ldg(src + i);
    }
}

inline void launch_qwen4_batch_gather_emit_hc4(
    const __nv_bfloat16* X_hc4,
    const int32_t*       d_emit_row_idx,
    const int32_t*       d_emit_slot_id,
    __nv_bfloat16*       X_emit_hc4,
    int n_emit, int H,
    cudaStream_t stream = nullptr
) {
    if (n_emit <= 0 || H <= 0) return;
    const dim3 grid(static_cast<unsigned>(n_emit), 4u);
    qwen4_batch_gather_emit_hc4_kernel<<<grid, 256, 0, stream>>>(
        X_hc4, d_emit_row_idx, d_emit_slot_id, X_emit_hc4, n_emit, H);
}

// Kernel 14: In-Place Sparse CSR Penalties on `Logits[n_emit, V]` (CUDA-Graph safe, 0 B SMEM, 0 spills!)
// Exact solo `sampler.cuh` order: repetition_penalty -> presence_penalty + frequency_penalty * count.
static __global__ __launch_bounds__(256, 4)
void qwen4_batch_apply_sparse_penalties_kernel(
    float*                              __restrict__ Logits,         // [n_emit, V]
    const Qwen4BatchSampleParamsDevice* __restrict__ d_params,       // [n_emit]
    const int32_t*                      __restrict__ d_emit_slot_id, // [n_emit]
    Qwen4BatchSparsePenalties                        penalties,
    int n_emit, int V
) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= n_emit) return;
    if (d_emit_slot_id != nullptr && __ldg(d_emit_slot_id + e) < 0) return;
    if (penalties.entries == nullptr || penalties.row_offsets == nullptr) return;
    if (penalties.use_pen != nullptr && __ldg(penalties.use_pen + e) == 0) return;

    const Qwen4BatchSampleParamsDevice p = d_params[e];
    if (p.temperature <= 0.0f || p.top_k <= 1) return; // Match solo: greedy/top_k<=1 skips penalties!
    const bool has_rep = (p.repetition_penalty > 0.0f && p.repetition_penalty != 1.0f);
    if (!has_rep && p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f) return;

    const int32_t beg = __ldg(penalties.row_offsets + e);
    const int32_t end = __ldg(penalties.row_offsets + e + 1);
    if (beg >= end) return;

    float* row = Logits + static_cast<size_t>(e) * V;
    for (int32_t idx = beg + static_cast<int32_t>(threadIdx.x); idx < end; idx += 256) {
        const Qwen4SparsePenaltyEntry ent = penalties.entries[idx];
        if (ent.token_id >= 0 && ent.token_id < V && ent.count > 0) {
            float v = row[ent.token_id];
            if (!isnan(v)) {
                if (has_rep) {
                    v = (v > 0.0f) ? (v / p.repetition_penalty) : (v * p.repetition_penalty);
                }
                v -= (p.presence_penalty + p.frequency_penalty * static_cast<float>(ent.count));
                row[ent.token_id] = v;
            }
        }
    }
}

inline void launch_qwen4_batch_apply_sparse_penalties(
    float*                              Logits,
    const Qwen4BatchSampleParamsDevice* d_params,
    const int32_t*                      d_emit_slot_id,
    const Qwen4BatchSparsePenalties&    penalties,
    int n_emit, int V,
    cudaStream_t stream = nullptr
) {
    if (n_emit <= 0 || V <= 0 || Logits == nullptr || d_params == nullptr) return;
    if (penalties.entries == nullptr || penalties.row_offsets == nullptr) return;
    qwen4_batch_apply_sparse_penalties_kernel<<<static_cast<unsigned>(n_emit), 256, 0, stream>>>(
        Logits, d_params, d_emit_slot_id, penalties, n_emit, V);
}

// Kernel 15a: Batched Sampler Stage 1 (`dim3(64, n_emit)`, Block 256, ~3.3 KiB SMEM, 0 spills!)
// Exact parity with solo `sampler_radix_stage1_kernel<64, 64>` (`kernels/sampler.cuh`).
static __global__ __launch_bounds__(256, 2)
void qwen4_batch_sample_stage1_kernel(
    const float*                        __restrict__ Logits,         // [n_emit, V]
    float*                              __restrict__ blk_val,        // [n_emit, 64, 64]
    int32_t*                            __restrict__ blk_idx,        // [n_emit, 64, 64]
    const Qwen4BatchSampleParamsDevice* __restrict__ d_params,       // [n_emit]
    const int32_t*                      __restrict__ d_emit_slot_id, // [n_emit]
    int n_emit, int V
) {
    constexpr int NB    = kQwen4BatchSamplerStage1Blks; // 64
    constexpr int MAX_K = kQwen4BatchSamplerMaxTopK;    // 64

    const int e   = static_cast<int>(blockIdx.y);
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;
    if (e >= n_emit) return;
    if (d_emit_slot_id != nullptr && __ldg(d_emit_slot_id + e) < 0) return;

    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ int32_t  sh_cand_cnt;

    Qwen4BatchSampleParamsDevice p{};
    if (d_params != nullptr) p = d_params[e];
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int  K      = greedy ? 1 : min(max(p.top_k, 1), MAX_K);

    const float* row      = Logits + static_cast<size_t>(e) * static_cast<size_t>(V);
    const size_t out_base = (static_cast<size_t>(e) * NB + b) * MAX_K;

    const int chunk = (((V + NB - 1) / NB) + 3) & ~3;
    const int s_beg = b * chunk;
    const int s_end = min(V, s_beg + chunk);
    const int s_len = max(0, s_end - s_beg);

    if (s_len == 0) {
        if (tid < K) {
            blk_val[out_base + tid] = -3.402823466e+38f;
            blk_idx[out_base + tid] = 0x7fffffff;
        }
        return;
    }

    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int  eff_k   = min(K, s_len);

    auto clean_f = [](float v) -> float {
        if (isnan(v)) return -3.402823466e+38f;
        return (v < -3.402823466e+38f) ? -3.402823466e+38f : v;
    };

    auto load4 = [&](int32_t base_i) -> float4 {
        if (base_i >= s_end) return make_float4(-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f);
        float4 f;
        if (vec4_ok && (base_i + 4 <= s_end)) {
            f = __ldg(reinterpret_cast<const float4*>(row + base_i));
        } else {
            f.x = (base_i + 0 < s_end) ? __ldg(row + base_i + 0) : -3.402823466e+38f;
            f.y = (base_i + 1 < s_end) ? __ldg(row + base_i + 1) : -3.402823466e+38f;
            f.z = (base_i + 2 < s_end) ? __ldg(row + base_i + 2) : -3.402823466e+38f;
            f.w = (base_i + 3 < s_end) ? __ldg(row + base_i + 3) : -3.402823466e+38f;
        }
        f.x = clean_f(f.x);
        f.y = clean_f(f.y);
        f.z = clean_f(f.z);
        f.w = clean_f(f.w);
        return f;
    };

    auto emit_eq_slice = [&](float4 f, int32_t base_i, uint32_t cut_key) {
        if (sh_cand_cnt >= eff_k) return;
        const bool m0 = (base_i + 0 < s_end) && (detail::f32_to_sortable(f.x) == cut_key);
        const bool m1 = (base_i + 1 < s_end) && (detail::f32_to_sortable(f.y) == cut_key);
        const bool m2 = (base_i + 2 < s_end) && (detail::f32_to_sortable(f.z) == cut_key);
        const bool m3 = (base_i + 3 < s_end) && (detail::f32_to_sortable(f.w) == cut_key);
        const int tc = (m0 ? 1 : 0) + (m1 ? 1 : 0) + (m2 ? 1 : 0) + (m3 ? 1 : 0);
        int wp_exc = tc;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, wp_exc, o);
            if (ln >= o) wp_exc += up;
        }
        if (ln == 31) sh_warp_sum[wp] = static_cast<uint32_t>(wp_exc);
        wp_exc -= tc;
        __syncthreads();
        int blk_off = 0;
        for (int w = 0; w < wp; ++w) blk_off += static_cast<int>(sh_warp_sum[w]);
        const int cur_base = sh_cand_cnt;
        int pos = cur_base + blk_off + wp_exc;
        if (m0 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.x; sh_cand_i[pos] = base_i + 0; ++pos; }
        if (m1 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.y; sh_cand_i[pos] = base_i + 1; ++pos; }
        if (m2 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.z; sh_cand_i[pos] = base_i + 2; ++pos; }
        if (m3 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.w; sh_cand_i[pos] = base_i + 3; ++pos; }
        __syncthreads();
        if (tid == 0) {
            int tot_eq = 0;
            for (int w = 0; w < 8; ++w) tot_eq += static_cast<int>(sh_warp_sum[w]);
            sh_cand_cnt = min(eff_k, cur_base + tot_eq);
        }
        __syncthreads();
    };

    if (chunk <= 4096) {
        const int32_t bi0 = s_beg + (tid << 2);
        const float4 fv0 = load4(bi0 + 0);
        const float4 fv1 = load4(bi0 + 1024);
        const float4 fv2 = load4(bi0 + 2048);
        const float4 fv3 = load4(bi0 + 3072);

        float   bv = -3.402823466e+38f;
        int32_t bi = 0x7fffffff;
        auto upd_best4 = [&](float4 f, int32_t base_i) {
            if (base_i + 0 < s_end && (f.x > bv || (f.x == bv && base_i + 0 < bi))) { bv = f.x; bi = base_i + 0; }
            if (base_i + 1 < s_end && (f.y > bv || (f.y == bv && base_i + 1 < bi))) { bv = f.y; bi = base_i + 1; }
            if (base_i + 2 < s_end && (f.z > bv || (f.z == bv && base_i + 2 < bi))) { bv = f.z; bi = base_i + 2; }
            if (base_i + 3 < s_end && (f.w > bv || (f.w == bv && base_i + 3 < bi))) { bv = f.w; bi = base_i + 3; }
        };
        upd_best4(fv0, bi0 + 0);
        upd_best4(fv1, bi0 + 1024);
        upd_best4(fv2, bi0 + 2048);
        upd_best4(fv3, bi0 + 3072);

        if (K == 1) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
            __syncthreads();
            if (tid < 32) {
                float   vv = (tid < 8) ? sh_cand_v[tid] : -3.402823466e+38f;
                int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    const float   ov = __shfl_down_sync(0xffffffffu, vv, o);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                    if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
                }
                if (tid == 0) {
                    blk_val[out_base] = vv;
                    blk_idx[out_base] = ii;
                }
            }
            return;
        }

        if (s_len <= 256) {
            if (tid < 64) {
                const int dd = tid << 2;
                const int32_t id0 = (bi0 + 0 < s_end) ? (bi0 + 0) : 0x7fffffff;
                const int32_t id1 = (bi0 + 1 < s_end) ? (bi0 + 1) : 0x7fffffff;
                const int32_t id2 = (bi0 + 2 < s_end) ? (bi0 + 2) : 0x7fffffff;
                const int32_t id3 = (bi0 + 3 < s_end) ? (bi0 + 3) : 0x7fffffff;
                sh_cand_k[dd + 0] = (id0 != 0x7fffffff) ? detail::f32_to_sortable(fv0.x) : 0u; sh_cand_v[dd + 0] = fv0.x; sh_cand_i[dd + 0] = id0;
                sh_cand_k[dd + 1] = (id1 != 0x7fffffff) ? detail::f32_to_sortable(fv0.y) : 0u; sh_cand_v[dd + 1] = fv0.y; sh_cand_i[dd + 1] = id1;
                sh_cand_k[dd + 2] = (id2 != 0x7fffffff) ? detail::f32_to_sortable(fv0.z) : 0u; sh_cand_v[dd + 2] = fv0.z; sh_cand_i[dd + 2] = id2;
                sh_cand_k[dd + 3] = (id3 != 0x7fffffff) ? detail::f32_to_sortable(fv0.w) : 0u; sh_cand_v[dd + 3] = fv0.w; sh_cand_i[dd + 3] = id3;
            }
            __syncthreads();
            detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
        } else {
            const uint32_t bk = (bi != 0x7fffffff) ? detail::f32_to_sortable(bv) : 0u;
            sh_cand_k[tid] = bk;
            sh_cand_v[tid] = bv;
            sh_cand_i[tid] = bi;
            __syncthreads();
            detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

            uint32_t tk = sh_cand_k[K - 1];
            int32_t  ti = sh_cand_i[K - 1];
            if (tid == 0) sh_cand_cnt = K;
            __syncthreads();

            const bool active_thr = (bi != 0x7fffffff) && ((bk > tk) || (bk == tk && bi <= ti));
            if (active_thr) {
                auto try_push4 = [&](float4 f, int32_t base_i) {
                    auto tp = [&](float v, int32_t idx) {
                        if (idx < s_end && idx != bi) {
                            const uint32_t k = detail::f32_to_sortable(v);
                            if ((k > tk) || (k == tk && idx < ti)) {
                                const int pos = atomicAdd(&sh_cand_cnt, 1);
                                if (pos < 256) {
                                    sh_cand_k[pos] = k; sh_cand_v[pos] = v; sh_cand_i[pos] = idx;
                                }
                            }
                        }
                    };
                    tp(f.x, base_i + 0); tp(f.y, base_i + 1); tp(f.z, base_i + 2); tp(f.w, base_i + 3);
                };
                try_push4(fv0, bi0 + 0);
                try_push4(fv1, bi0 + 1024);
                try_push4(fv2, bi0 + 2048);
                try_push4(fv3, bi0 + 3072);
            }
            __syncthreads();

            const int tot = sh_cand_cnt;
            if (tot <= 256) {
                if (tot > K) {
                    if (tot <= 64) {
                        if (tid >= tot && tid < 64) {
                            sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                        }
                        __syncthreads();
                        detail::bitonic_sort_64_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                    } else {
                        if (tid >= tot) {
                            sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                        }
                        __syncthreads();
                        detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                    }
                }
            } else if (sh_cand_k[0] == tk) {
                if (tid == 0) sh_cand_cnt = 0;
                __syncthreads();
                emit_eq_slice(load4(bi0 + 0),    bi0 + 0,    tk);
                emit_eq_slice(load4(bi0 + 1024), bi0 + 1024, tk);
                emit_eq_slice(load4(bi0 + 2048), bi0 + 2048, tk);
                emit_eq_slice(load4(bi0 + 3072), bi0 + 3072, tk);
            } else {
                if (tid == 0) sh_cand_cnt = K;
                __syncthreads();
                auto step_one = [&](float v, int32_t idx) {
                    if (active_thr && idx < s_end && idx != bi) {
                        const uint32_t k = detail::f32_to_sortable(v);
                        if ((k > tk) || (k == tk && idx < ti)) {
                            const int pos = atomicAdd(&sh_cand_cnt, 1);
                            sh_cand_k[pos] = k; sh_cand_v[pos] = v; sh_cand_i[pos] = idx;
                        }
                    }
                    __syncthreads();
                    const int cur = sh_cand_cnt;
                    if (cur > 192) {
                        if (tid >= cur) {
                            sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                        }
                        __syncthreads();
                        detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                        tk = sh_cand_k[K - 1];
                        ti = sh_cand_i[K - 1];
                        if (tid == 0) sh_cand_cnt = K;
                        __syncthreads();
                    }
                };
                auto step4 = [&](float4 f, int32_t base_i) {
                    step_one(f.x, base_i + 0); step_one(f.y, base_i + 1);
                    step_one(f.z, base_i + 2); step_one(f.w, base_i + 3);
                };
                step4(load4(bi0 + 0),    bi0 + 0);
                step4(load4(bi0 + 1024), bi0 + 1024);
                step4(load4(bi0 + 2048), bi0 + 2048);
                step4(load4(bi0 + 3072), bi0 + 3072);
                const int fin = sh_cand_cnt;
                if (fin > K) {
                    if (tid >= fin) {
                        sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                    }
                    __syncthreads();
                    detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                }
            }
        }

        if (tid < K) {
            blk_val[out_base + tid] = sh_cand_v[tid];
            blk_idx[out_base + tid] = sh_cand_i[tid];
        }
        return;
    }

    // General streaming fallback for V > 262,144
    float   bv = -3.402823466e+38f;
    int32_t bi = 0x7fffffff;
    for (int b0 = s_beg; b0 < s_end; b0 += 1024) {
        const int32_t base_i = b0 + (tid << 2);
        const float4 f = load4(base_i);
        if (base_i + 0 < s_end && (f.x > bv || (f.x == bv && base_i + 0 < bi))) { bv = f.x; bi = base_i + 0; }
        if (base_i + 1 < s_end && (f.y > bv || (f.y == bv && base_i + 1 < bi))) { bv = f.y; bi = base_i + 1; }
        if (base_i + 2 < s_end && (f.z > bv || (f.z == bv && base_i + 2 < bi))) { bv = f.z; bi = base_i + 2; }
        if (base_i + 3 < s_end && (f.w > bv || (f.w == bv && base_i + 3 < bi))) { bv = f.w; bi = base_i + 3; }
    }
    if (K == 1) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
        __syncthreads();
        if (tid < 32) {
            float   vv = (tid < 8) ? sh_cand_v[tid] : -3.402823466e+38f;
            int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, vv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
            }
            if (tid == 0) { blk_val[out_base] = vv; blk_idx[out_base] = ii; }
        }
        return;
    }

    const uint32_t bk = (bi != 0x7fffffff) ? detail::f32_to_sortable(bv) : 0u;
    sh_cand_k[tid] = bk; sh_cand_v[tid] = bv; sh_cand_i[tid] = bi;
    __syncthreads();
    detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
    uint32_t tk = sh_cand_k[eff_k - 1];
    int32_t  ti = sh_cand_i[eff_k - 1];
    if (tid == 0) sh_cand_cnt = 0;
    __syncthreads();

    for (int b0 = s_beg; b0 < s_end; b0 += 192) {
        if (tid < 192) {
            const int32_t idx = b0 + tid;
            if (idx < s_end) {
                const float v = clean_f(__ldg(row + idx));
                const uint32_t k = detail::f32_to_sortable(v);
                if ((k > tk) || (k == tk && idx <= ti)) {
                    const int pos = atomicAdd(&sh_cand_cnt, 1);
                    sh_cand_k[pos] = k; sh_cand_v[pos] = v; sh_cand_i[pos] = idx;
                }
            }
        }
        __syncthreads();
        const int cur = sh_cand_cnt;
        if (cur > 64 || (b0 + 192 >= s_end && cur > 0)) {
            if (tid >= cur) {
                sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
            }
            __syncthreads();
            detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
            if (cur >= eff_k) { tk = sh_cand_k[eff_k - 1]; ti = sh_cand_i[eff_k - 1]; }
            if (tid == 0) sh_cand_cnt = min(cur, eff_k);
            __syncthreads();
        }
    }
    if (tid < K) {
        blk_val[out_base + tid] = (tid < sh_cand_cnt) ? sh_cand_v[tid] : -3.402823466e+38f;
        blk_idx[out_base + tid] = (tid < sh_cand_cnt) ? sh_cand_i[tid] : 0x7fffffff;
    }
}

// Kernel 15b: Batched Sampler Stage 2 (`dim3(n_emit)`, Block 256, ~3.8 KiB SMEM, 0 spills!)
// Exact parity with solo `sampler_radix_stage2_kernel<64, 64, 0>`:
//   greedy tie-break (val DESC, tok ASC), Top-K (<=64), min_p, top_p, Philox4x32-10 Gumbel-max!
static __global__ __launch_bounds__(256, 2)
void qwen4_batch_sample_stage2_kernel(
    const float*                        __restrict__ blk_val,           // [n_emit, 64, 64]
    const int32_t*                      __restrict__ blk_idx,           // [n_emit, 64, 64]
    const Qwen4BatchSampleParamsDevice* __restrict__ d_params,          // [n_emit]
    const int32_t*                      __restrict__ d_emit_pos,        // optional [n_emit]
    const int32_t*                      __restrict__ d_emit_slot_id,    // [n_emit]
    int32_t*                            __restrict__ out_tokens,        // [n_emit]
    int32_t*                            __restrict__ out_tokens_mapped, // optional [n_emit]
    int n_emit, int V
) {
    constexpr int NB    = kQwen4BatchSamplerStage1Blks; // 64
    constexpr int MAX_K = kQwen4BatchSamplerMaxTopK;    // 64

    const int e   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;
    if (e >= n_emit) return;

    auto emit_out = [&](int32_t tok) {
        if (out_tokens != nullptr) out_tokens[e] = tok;
        if (out_tokens_mapped != nullptr) detail::store_release_sys_s32(out_tokens_mapped + e, tok);
    };

    if (d_emit_slot_id != nullptr && __ldg(d_emit_slot_id + e) < 0) {
        if (tid == 0) emit_out(-1);
        return;
    }

    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ float    sh_probs[MAX_K];
    __shared__ float    sh_gumbel_sc[MAX_K];
    __shared__ int32_t  sh_cand_cnt;

    Qwen4BatchSampleParamsDevice p{};
    if (d_params != nullptr) p = d_params[e];
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int  K      = greedy ? 1 : min(max(p.top_k, 1), MAX_K);

    // Greedy fast path (K == 1)
    if (K == 1) {
        float   bv = -3.402823466e+38f;
        int32_t bi = 0x7fffffff;
        if (tid < NB) {
            const size_t base = (static_cast<size_t>(e) * NB + tid) * MAX_K;
            bv = __ldg(blk_val + base);
            bi = __ldg(blk_idx + base);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
        __syncthreads();
        if (tid < 32) {
            constexpr int kActiveWarps = (NB + 31) >> 5;
            float   vv = (tid < kActiveWarps) ? sh_cand_v[tid] : -3.402823466e+38f;
            int32_t ii = (tid < kActiveWarps) ? sh_cand_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, vv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
            }
            if (tid == 0) {
                emit_out((ii >= 0 && ii < V) ? ii : 0);
            }
        }
        return;
    }

    const int total_n = NB * MAX_K;
    const float*   val_row = blk_val + static_cast<size_t>(e) * total_n;
    const int32_t* idx_row = blk_idx + static_cast<size_t>(e) * total_n;

    // 4 threads per Stage-1 block load top-4 of all 64 blocks
    const int my_blk      = tid >> 2;
    const int my_lane     = tid & 3;
    const size_t my_base  = static_cast<size_t>(my_blk) * MAX_K;

    float   v0 = -3.402823466e+38f;
    int32_t i0 = 0x7fffffff;
    if (my_lane < K) {
        i0 = __ldg(idx_row + my_base + my_lane);
        if (i0 != 0x7fffffff) v0 = __ldg(val_row + my_base + my_lane);
    }
    const uint32_t k0 = (i0 != 0x7fffffff) ? detail::f32_to_sortable(v0) : 0u;
    sh_cand_k[tid] = k0;
    sh_cand_v[tid] = v0;
    sh_cand_i[tid] = i0;
    __syncthreads();
    detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

    constexpr int kInitDepth = 4;
    if (K > kInitDepth) {
        uint32_t tk = sh_cand_k[K - 1];
        int32_t  ti = sh_cand_i[K - 1];
        if (tid == 0) sh_cand_cnt = K;
        __syncthreads();

        const bool active_blk = (my_lane == 3) && (i0 != 0x7fffffff) && ((k0 > tk) || (k0 == tk && i0 <= ti));
        if (active_blk) {
            for (int k = kInitDepth; k < K; ++k) {
                const int32_t idx = __ldg(idx_row + my_base + k);
                if (idx == 0x7fffffff) break;
                const float    v   = __ldg(val_row + my_base + k);
                const uint32_t key = detail::f32_to_sortable(v);
                if ((key > tk) || (key == tk && idx < ti)) {
                    const int dst_pos = atomicAdd(&sh_cand_cnt, 1);
                    if (dst_pos < 256) {
                        sh_cand_k[dst_pos] = key; sh_cand_v[dst_pos] = v; sh_cand_i[dst_pos] = idx;
                    }
                } else {
                    break;
                }
            }
        }
        __syncthreads();

        const int tot = sh_cand_cnt;
        if (tot <= 256) {
            if (tot > K) {
                if (tot <= 64) {
                    if (tid >= tot && tid < 64) {
                        sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                    }
                    __syncthreads();
                    detail::bitonic_sort_64_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                } else {
                    if (tid >= tot) {
                        sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                    }
                    __syncthreads();
                    detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                }
            }
        } else if (sh_cand_k[0] == tk) {
            if (tid == 0) sh_cand_cnt = 0;
            __syncthreads();
            for (int b0 = 0; b0 < NB; ++b0) {
                if (sh_cand_cnt >= K) break;
                int32_t idx = 0x7fffffff;
                float   v   = -3.402823466e+38f;
                bool    m   = false;
                if (tid < K) {
                    const size_t pos = static_cast<size_t>(b0) * MAX_K + tid;
                    idx = __ldg(idx_row + pos);
                    if (idx != 0x7fffffff) {
                        v = __ldg(val_row + pos);
                        m = (detail::f32_to_sortable(v) == tk);
                    }
                }
                const uint32_t mask = __ballot_sync(0xffffffffu, m);
                const int lc = __popc(mask & ((1u << ln) - 1u));
                if (ln == 0) sh_warp_sum[wp] = static_cast<uint32_t>(__popc(mask));
                __syncthreads();
                int boff = 0;
                for (int w = 0; w < wp; ++w) boff += static_cast<int>(sh_warp_sum[w]);
                const int cur_base = sh_cand_cnt;
                if (m) {
                    const int dst_pos = cur_base + boff + lc;
                    if (dst_pos < K) {
                        sh_cand_k[dst_pos] = tk; sh_cand_v[dst_pos] = v; sh_cand_i[dst_pos] = idx;
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    int tot_eq = 0;
                    for (int w = 0; w < 8; ++w) tot_eq += static_cast<int>(sh_warp_sum[w]);
                    sh_cand_cnt = min(K, cur_base + tot_eq);
                }
                __syncthreads();
            }
        } else {
            if (tid == 0) sh_cand_cnt = K;
            __syncthreads();
            bool alive = active_blk;
            for (int k = kInitDepth; k < K; ++k) {
                if (alive) {
                    const int32_t idx = __ldg(idx_row + my_base + k);
                    if (idx == 0x7fffffff) {
                        alive = false;
                    } else {
                        const float    v   = __ldg(val_row + my_base + k);
                        const uint32_t key = detail::f32_to_sortable(v);
                        if ((key > tk) || (key == tk && idx < ti)) {
                            const int dst_pos = atomicAdd(&sh_cand_cnt, 1);
                            sh_cand_k[dst_pos] = key; sh_cand_v[dst_pos] = v; sh_cand_i[dst_pos] = idx;
                        } else {
                            alive = false;
                        }
                    }
                }
                __syncthreads();
                const int cur = sh_cand_cnt;
                if (cur > 232 || (k + 1 == K && cur > K)) {
                    if (tid >= cur) {
                        sh_cand_k[tid] = 0u; sh_cand_v[tid] = -3.402823466e+38f; sh_cand_i[tid] = 0x7fffffff;
                    }
                    __syncthreads();
                    detail::bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                    tk = sh_cand_k[K - 1];
                    ti = sh_cand_i[K - 1];
                    if (tid == 0) sh_cand_cnt = K;
                    __syncthreads();
                }
            }
        }
    }

    if (tid < K) {
        const int32_t tok_id = sh_cand_i[tid];
        if (tok_id >= 0 && tok_id < V) {
            const float inv_t  = 1.0f / fmaxf(p.temperature, 1e-5f);
            const float scaled = (sh_cand_v[tid] - sh_cand_v[0]) * inv_t;
            sh_probs[tid] = expf(scaled);
            const uint32_t abs_pos = (d_emit_pos != nullptr)
                ? static_cast<uint32_t>(__ldg(d_emit_pos + e))
                : static_cast<uint32_t>(p.pos);
            sh_gumbel_sc[tid] = scaled + detail::philox4x32_10_gumbel(p.seed, abs_pos, static_cast<uint32_t>(tok_id));
        } else {
            sh_probs[tid]     = 0.0f;
            sh_gumbel_sc[tid] = -3.402823466e+38f;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int n_valid = 0;
        while (n_valid < K && sh_cand_i[n_valid] >= 0 && sh_cand_i[n_valid] < V) {
            ++n_valid;
        }
        if (n_valid <= 0) {
            emit_out(0);
        } else if (n_valid == 1) {
            emit_out(sh_cand_i[0]);
        } else {
            float sum_p = 0.0f;
            for (int k = 0; k < n_valid; ++k) sum_p += sh_probs[k];

            int eff_k = n_valid;
            if (p.min_p > 0.0f) {
                const float min_thresh = p.min_p * sh_probs[0];
                int mk = 1;
                for (int k = 1; k < eff_k; ++k) {
                    if (sh_probs[k] >= min_thresh) mk = k + 1;
                    else break;
                }
                eff_k = mk;
            }
            if (p.top_p > 0.0f && p.top_p < 1.0f) {
                const float p_thresh = p.top_p * sum_p;
                float cum = 0.0f;
                int pk = 1;
                for (int k = 0; k < eff_k; ++k) {
                    if (k > 0 && cum >= p_thresh) break;
                    cum += sh_probs[k];
                    pk = k + 1;
                }
                eff_k = pk;
            }

            float   best_sc  = -3.402823466e+38f;
            int32_t best_tok = sh_cand_i[0];
            for (int k = 0; k < eff_k; ++k) {
                const float sc = sh_gumbel_sc[k];
                if (sc > best_sc || (sc == best_sc && sh_cand_i[k] < best_tok)) {
                    best_sc  = sc;
                    best_tok = sh_cand_i[k];
                }
            }
            emit_out(best_tok);
        }
    }
}

inline void launch_qwen4_batch_sample(
    const float*                        Logits,
    float*                              blk_val,
    int32_t*                            blk_idx,
    const Qwen4BatchSampleParamsDevice* d_params,
    const int32_t*                      d_emit_pos,
    const int32_t*                      d_emit_slot_id,
    int32_t*                            out_tokens,
    int32_t*                            out_tokens_mapped,
    int n_emit, int V,
    cudaStream_t stream = nullptr
) {
    if (n_emit <= 0 || V <= 0) return;
    qwen4_batch_sample_stage1_kernel<<<dim3(kQwen4BatchSamplerStage1Blks, static_cast<unsigned>(n_emit)), 256, 0, stream>>>(
        Logits, blk_val, blk_idx, d_params, d_emit_slot_id, n_emit, V);
    qwen4_batch_sample_stage2_kernel<<<dim3(static_cast<unsigned>(n_emit)), 256, 0, stream>>>(
        blk_val, blk_idx, d_params, d_emit_pos, d_emit_slot_id, out_tokens, out_tokens_mapped, n_emit, V);
}

// Kernel 16: Solo -> Paged QSA KV + Indexer K + Partial `idx_k_raw` Boundary Migration
// Supports BF16, K8V8, and K4V4 (including inline H256+INT4 quantization of active solo K4V4 rolling FP16 tail pages!).
template <Qwen4BatchKvMode KV_MODE>
static __global__ __launch_bounds__(256, 2)
void qwen4_migrate_solo_qsa_kv_to_paged_kernel(
    const Qwen4SoloQsaLayerSrc* __restrict__ d_solo_layers, // [n_qsa_layers]
    Qwen4BatchQsaKvDesc                      kv_desc,
    Qwen4BatchStateSlabDesc                  slab,
    int32_t                                  slot_id,
    int32_t                                  committed_pos,
    int32_t                                  n_pages,
    int32_t                                  Hkv,
    bool                                     any_qsa_idx,
    int32_t                                  idx_head_dim,
    int32_t                                  idx_raw_ring_mask,
    int32_t                                  k4v4_tail_pages
) {
    constexpr int D = detail::kQsaHeadDim; // 256
    const int lp  = static_cast<int>(blockIdx.x);
    const int qi  = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    if (lp >= n_pages || qi >= kv_desc.num_layers || slot_id < 0) return;

    const int32_t phys_p = kv_desc.lookup_page(slot_id, lp);
    if (phys_p < 0) return;

    const Qwen4SoloQsaLayerSrc src = d_solo_layers[qi];

    // 1) Migrate QSA KV (`sub[0]` & `sub[1]`)
    if constexpr (KV_MODE == QWEN4_KV_BF16) {
        const size_t page_bytes = static_cast<size_t>(Hkv) * 512ULL * D * sizeof(__nv_bfloat16);
        if (src.kv_a != nullptr) {
            detail::copy_bytes_cta_256(
                kv_desc.page_sub_ptr(phys_p, qi, 0),
                src.kv_a + static_cast<size_t>(lp) * page_bytes,
                page_bytes, tid);
        }
        if (src.kv_b != nullptr && kv_desc.num_sub_tensors >= 2) {
            detail::copy_bytes_cta_256(
                kv_desc.page_sub_ptr(phys_p, qi, 1),
                src.kv_b + static_cast<size_t>(lp) * page_bytes,
                page_bytes, tid);
        }
    } else if constexpr (KV_MODE == QWEN4_KV_K8V8) {
        const size_t k8_bytes = static_cast<size_t>(Hkv) * 128ULL * 2048ULL;
        const size_t sc_bytes = static_cast<size_t>(Hkv) * 128ULL * 8ULL * sizeof(float);
        if (src.kv_a != nullptr) {
            detail::copy_bytes_cta_256(
                kv_desc.page_sub_ptr(phys_p, qi, 0),
                src.kv_a + static_cast<size_t>(lp) * k8_bytes,
                k8_bytes, tid);
        }
        if (src.kv_b != nullptr && kv_desc.num_sub_tensors >= 2) {
            detail::copy_bytes_cta_256(
                kv_desc.page_sub_ptr(phys_p, qi, 1),
                src.kv_b + static_cast<size_t>(lp) * sc_bytes,
                sc_bytes, tid);
        }
    } else { // QWEN4_KV_K4V4
        bool in_tail   = false;
        int  ring_slot = -1;
        if (k4v4_tail_pages > 0 && src.k4_tail_pids != nullptr &&
            src.k4_k_tail != nullptr && src.k4_v_tail != nullptr) {
            ring_slot = ((k4v4_tail_pages & (k4v4_tail_pages - 1)) == 0)
                ? (lp & (k4v4_tail_pages - 1))
                : (lp % k4v4_tail_pages);
            in_tail = (__ldg(src.k4_tail_pids + ring_slot) == lp);
        }

        if (in_tail) {
            // Inline H256 + MSE-optimal INT4 quantization of active solo rolling FP16 tail page!
            const int warp = tid >> 5; // 0..7 -> 8 tokens/iter
            const int lane = tid & 31; // 0..31 -> 8 dims/lane
            uint32_t* dst_k4 = reinterpret_cast<uint32_t*>(kv_desc.page_sub_ptr(phys_p, qi, 0));
            float*    dst_sc = reinterpret_cast<float*>(kv_desc.page_sub_ptr(phys_p, qi, 1));
            const int page_tok_base = lp << 9;

            for (int hkv = 0; hkv < Hkv; ++hkv) {
                for (int tok0 = 0; tok0 < 512; tok0 += 8) {
                    const int slot_tok   = tok0 + warp;
                    const int blk        = slot_tok >> 2;
                    const int tok_in_blk = slot_tok & 3;
                    float kf[8], vf[8];
                    if (page_tok_base + slot_tok < committed_pos) {
                        const size_t tail_off =
                            (((static_cast<size_t>(ring_slot) * Hkv + hkv) * 512ULL) + slot_tok) * D + lane * 8;
                        const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(src.k4_k_tail + tail_off));
                        const uint4 vraw = __ldg(reinterpret_cast<const uint4*>(src.k4_v_tail + tail_off));
                        const auto* kh2  = reinterpret_cast<const __half2*>(&kraw);
                        const auto* vh2  = reinterpret_cast<const __half2*>(&vraw);
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float2 fk = __half22float2(kh2[p]);
                            const float2 fv = __half22float2(vh2[p]);
                            kf[p * 2 + 0] = fk.x; kf[p * 2 + 1] = fk.y;
                            vf[p * 2 + 0] = fv.x; vf[p * 2 + 1] = fv.y;
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) { kf[i] = 0.0f; vf[i] = 0.0f; }
                    }

                    detail::wht256_warp_8(kf, lane);
                    detail::wht256_warp_8(vf, lane);

                    const float ksc     = detail::compute_k4v4_scale_warp_8(kf);
                    const float vsc     = detail::compute_k4v4_scale_warp_8(vf);
                    const uint32_t k_u4 = detail::pack8_s4_interleaved(kf, 1.0f / ksc);
                    const uint32_t v_u4 = detail::pack8_s4_interleaved(vf, 1.0f / vsc);

                    const size_t blk_idx = static_cast<size_t>(hkv) * 128 + blk;
                    uint32_t* blk_u32 = dst_k4 + blk_idx * 256;
                    blk_u32[tok_in_blk * 32 + lane]       = k_u4;
                    blk_u32[128 + tok_in_blk * 32 + lane] = v_u4;
                    if (lane == 0) {
                        dst_sc[blk_idx * 8 + tok_in_blk]     = ksc;
                        dst_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
                    }
                }
            }
        } else {
            const size_t k4_bytes = static_cast<size_t>(Hkv) * 128ULL * 1024ULL;
            const size_t sc_bytes = static_cast<size_t>(Hkv) * 128ULL * 8ULL * sizeof(float);
            if (src.kv_a != nullptr) {
                detail::copy_bytes_cta_256(
                    kv_desc.page_sub_ptr(phys_p, qi, 0),
                    src.kv_a + static_cast<size_t>(lp) * k4_bytes,
                    k4_bytes, tid);
            }
            if (src.kv_b != nullptr && kv_desc.num_sub_tensors >= 2) {
                detail::copy_bytes_cta_256(
                    kv_desc.page_sub_ptr(phys_p, qi, 1),
                    src.kv_b + static_cast<size_t>(lp) * sc_bytes,
                    sc_bytes, tid);
            }
        }
    }

    // 2) Migrate QSA Indexer K (`sub[2]` & `sub[3]`)
    if (any_qsa_idx && kv_desc.num_sub_tensors >= 4 &&
        src.idx_k_i8 != nullptr && src.idx_k_sc != nullptr) {
        const int total_blks   = (committed_pos + 3) >> 2;
        const int page_blk_beg = lp << 7;
        const int valid_blks   = min(128, max(0, total_blks - page_blk_beg));
        const int words_per_blk = idx_head_dim >> 2; // 32

        int32_t* dst_i8 = reinterpret_cast<int32_t*>(kv_desc.page_sub_ptr(phys_p, qi, 2));
        float*   dst_sc = reinterpret_cast<float*>(kv_desc.page_sub_ptr(phys_p, qi, 3));

        const int total_i8_words = 128 * words_per_blk;
        const int valid_i8_words = valid_blks * words_per_blk;
        const int32_t* src_i8_page = src.idx_k_i8 + static_cast<size_t>(page_blk_beg) * words_per_blk;
        for (int i = tid; i < total_i8_words; i += 256) {
            dst_i8[i] = (i < valid_i8_words) ? __ldg(src_i8_page + i) : 0;
        }
        if (tid < 128) {
            dst_sc[tid] = (tid < valid_blks) ? __ldg(src.idx_k_sc + page_blk_beg + tid) : 0.0f;
        }
    }

    // 3) Copy <= 4 raw rows of trailing partial 4-token block into Slot 0's `slab.idx_k_raw[qi]` (lp == 0 once!)
    if (lp == 0 && any_qsa_idx && src.idx_k_raw != nullptr &&
        slab.d_slot_ptrs != nullptr && slab.idx_k_raw_layer_bytes > 0) {
        const int rem = committed_pos & 3;
        const int p0  = committed_pos & ~3;
        float* dst_raw = slab.idx_k_raw_ptr(slot_id, qi);
        const int total_f = 4 * idx_head_dim;
        for (int i = tid; i < total_f; i += 256) {
            const int j = i / idx_head_dim;
            const int d = i - j * idx_head_dim;
            if (j < rem) {
                dst_raw[i] = __ldg(src.idx_k_raw + static_cast<size_t>((p0 + j) & idx_raw_ring_mask) * idx_head_dim + d);
            } else {
                dst_raw[i] = 0.0f;
            }
        }
    }
}

inline void launch_qwen4_migrate_solo_qsa_kv_to_paged(
    const Qwen4SoloQsaLayerSrc*    d_solo_layers,
    const Qwen4BatchQsaKvDesc&     kv_desc,
    const Qwen4BatchStateSlabDesc& slab,
    int32_t                        slot_id,
    int32_t                        committed_pos,
    int32_t                        Hkv,
    Qwen4BatchKvMode               kv_mode,
    bool                           any_qsa_idx,
    int32_t                        idx_head_dim,
    int32_t                        idx_raw_ring_mask,
    int32_t                        k4v4_tail_pages,
    cudaStream_t                   stream = nullptr
) {
    if (d_solo_layers == nullptr || committed_pos <= 0 || kv_desc.num_layers <= 0 || Hkv <= 0 || slot_id < 0) {
        return;
    }
    const int32_t n_pages = (committed_pos + 511) / 512;
    const dim3 grid(static_cast<unsigned>(n_pages), static_cast<unsigned>(kv_desc.num_layers));
    if (kv_mode == QWEN4_KV_BF16) {
        qwen4_migrate_solo_qsa_kv_to_paged_kernel<QWEN4_KV_BF16><<<grid, 256, 0, stream>>>(
            d_solo_layers, kv_desc, slab, slot_id, committed_pos, n_pages, Hkv,
            any_qsa_idx, idx_head_dim, idx_raw_ring_mask, 0);
    } else if (kv_mode == QWEN4_KV_K8V8) {
        qwen4_migrate_solo_qsa_kv_to_paged_kernel<QWEN4_KV_K8V8><<<grid, 256, 0, stream>>>(
            d_solo_layers, kv_desc, slab, slot_id, committed_pos, n_pages, Hkv,
            any_qsa_idx, idx_head_dim, idx_raw_ring_mask, 0);
    } else {
        qwen4_migrate_solo_qsa_kv_to_paged_kernel<QWEN4_KV_K4V4><<<grid, 256, 0, stream>>>(
            d_solo_layers, kv_desc, slab, slot_id, committed_pos, n_pages, Hkv,
            any_qsa_idx, idx_head_dim, idx_raw_ring_mask, k4v4_tail_pages);
    }
}

// ============================================================================
// Group E — Track D3b A2: Batched Cold-KV DeepSelect-v2 (`K8V8` & `K4V4`)
//   0 B spills / stack, <= 528 B static SMEM, 0 `[R+UR]`, CUDA-Graph safe!
// ============================================================================

// E1. Batched QSA QK-RMSNorm + Partial IMRoPE(64) + Cold-KV Write-Through Scatter (`K8V8` & `K4V4`)
//     Writes quantized KV + scales to Host-RAM UVA AND mirrors into GPU Hot-LRU when resident (0 dirty evicts!).
template <Qwen4BatchKvMode KV_MODE>
static __global__ __launch_bounds__(128, 4)
void qwen4_batch_qsa_norm_rope_scatter_cold_kernel(
    const __nv_bfloat16* __restrict__ QG_in,         // [n_rows, 2*Hq*256]
    const __nv_bfloat16* __restrict__ KV_in,         // [n_rows, 2*Hkv*256]
    __nv_bfloat16*       __restrict__ Q_out,         // [n_rows, Hq, 256]
    const float*         __restrict__ q_gamma,       // [256]
    const float*         __restrict__ k_gamma,       // [256]
    Qwen4BatchQsaKvDesc               kv_desc,
    Qwen4BatchColdKvDesc              cold_desc,
    const int32_t*       __restrict__ d_row_to_slot, // [n_rows]
    const int32_t*       __restrict__ d_row_pos,     // [n_rows]
    int n_rows, int Hq, int Hkv,
    float rope_theta, float eps
) {
    constexpr int D     = detail::kQsaHeadDim; // 256
    constexpr int N_ROT = detail::kQsaNRot;    // 64

    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31; // 0..31 (8 dims/lane)
    const int r    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h    = static_cast<int>(blockIdx.y);       // 0 .. Hq + Hkv - 1
    if (r >= n_rows || h >= Hq + Hkv) return;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int  pos   = __ldg(d_row_pos + r);
    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane * 8;

    auto apply_rmsnorm_imrope = [&](float (&v)[8], const float* gam) {
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);

        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gam + d0));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gam + d0 + 4));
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
    };

    if (is_q) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            QG_in + static_cast<size_t>(r) * (2 * C_q) + h_idx * D + d0));
        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float qf[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            qf[p * 2 + 0] = f.x;
            qf[p * 2 + 1] = f.y;
        }
        apply_rmsnorm_imrope(qf, q_gamma);

        uint4 out_raw;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            ob[p] = __floats2bfloat162_rn(qf[p * 2 + 0], qf[p * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(Q_out + (static_cast<size_t>(r) * Hq + h_idx) * D + d0) = out_raw;
        return;
    }

    const int32_t phys_page = kv_desc.lookup_page(slot, pos >> 9);
    if (phys_page < 0) return;
    const int blk_in_page = (pos & 511) >> 2;
    const int tok_in_blk  = pos & 3;
    const int global_blk  = phys_page * 128 + blk_in_page;
    if (global_blk < 0 || global_blk >= cold_desc.max_blocks) return;

    const size_t kv_in_off = static_cast<size_t>(r) * (2 * C_kv) + h_idx * D + d0;
    const uint4 k_raw = __ldg(reinterpret_cast<const uint4*>(KV_in + kv_in_off));
    const uint4 v_raw = __ldg(reinterpret_cast<const uint4*>(KV_in + kv_in_off + C_kv));
    const auto* kb2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
    const auto* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);

    float kf[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(kb2[p]);
        kf[p * 2 + 0] = f.x;
        kf[p * 2 + 1] = f.y;
    }
    apply_rmsnorm_imrope(kf, k_gamma);

    const size_t host_bidx = static_cast<size_t>(global_blk) * Hkv + h_idx;
    int32_t hot_slot = -1;
    if (cold_desc.d_blk_to_slot != nullptr && cold_desc.d_hot_kv != nullptr && cold_desc.d_hot_sc != nullptr) {
        const int32_t cand = __ldg(cold_desc.d_blk_to_slot + global_blk);
        if (cand >= 0 && cand < cold_desc.hot_cap) hot_slot = cand;
    }

    if constexpr (KV_MODE == QWEN4_KV_K8V8) {
        // Round K via BF16 to match `qwen4_batch_qsa_norm_rope_scatter_kernel<K8V8>` bit-for-bit!
        float vf[8];
        float kamax = 0.0f, vamax = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const __nv_bfloat162 kb = __floats2bfloat162_rn(kf[p * 2 + 0], kf[p * 2 + 1]);
            const float2 fk = __bfloat1622float2(kb);
            const float2 fv = __bfloat1622float2(vb2[p]);
            kf[p * 2 + 0] = fk.x; kf[p * 2 + 1] = fk.y;
            vf[p * 2 + 0] = fv.x; vf[p * 2 + 1] = fv.y;
            kamax = fmaxf(kamax, fmaxf(fabsf(fk.x), fabsf(fk.y)));
            vamax = fmaxf(vamax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, o));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, o));
        }
        const float ksc  = fmaxf(kamax * (1.0f / 127.0f), 1e-12f);
        const float vsc  = fmaxf(vamax * (1.0f / 127.0f), 1e-12f);
        const float kinv = 1.0f / ksc;
        const float vinv = 1.0f / vsc;

        auto pack4_i8 = [](float a, float b, float c, float d_v, float inv) -> uint32_t {
            const int q0 = max(-127, min(127, __float2int_rn(a * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(b * inv)));
            const int q2 = max(-127, min(127, __float2int_rn(c * inv)));
            const int q3 = max(-127, min(127, __float2int_rn(d_v * inv)));
            return static_cast<uint32_t>(q0 & 0xFF)
                 | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                 | (static_cast<uint32_t>(q2 & 0xFF) << 16)
                 | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        };
        const uint2 k_u2 = make_uint2(
            pack4_i8(kf[0], kf[1], kf[2], kf[3], kinv),
            pack4_i8(kf[4], kf[5], kf[6], kf[7], kinv));
        const uint32_t v_pk0 = pack4_i8(vf[0], vf[1], vf[2], vf[3], vinv);
        const uint32_t v_pk1 = pack4_i8(vf[4], vf[5], vf[6], vf[7], vinv);

        auto write_k8v8_blk = [&](uint8_t* blk_ptr, float* sc_ptr) {
            *reinterpret_cast<uint2*>(blk_ptr + tok_in_blk * D + d0) = k_u2;
            blk_ptr[1024 + (d0 + 0) * 4 + tok_in_blk] = static_cast<uint8_t>(v_pk0 & 0xFFu);
            blk_ptr[1024 + (d0 + 1) * 4 + tok_in_blk] = static_cast<uint8_t>((v_pk0 >> 8) & 0xFFu);
            blk_ptr[1024 + (d0 + 2) * 4 + tok_in_blk] = static_cast<uint8_t>((v_pk0 >> 16) & 0xFFu);
            blk_ptr[1024 + (d0 + 3) * 4 + tok_in_blk] = static_cast<uint8_t>((v_pk0 >> 24) & 0xFFu);
            blk_ptr[1024 + (d0 + 4) * 4 + tok_in_blk] = static_cast<uint8_t>(v_pk1 & 0xFFu);
            blk_ptr[1024 + (d0 + 5) * 4 + tok_in_blk] = static_cast<uint8_t>((v_pk1 >> 8) & 0xFFu);
            blk_ptr[1024 + (d0 + 6) * 4 + tok_in_blk] = static_cast<uint8_t>((v_pk1 >> 16) & 0xFFu);
            blk_ptr[1024 + (d0 + 7) * 4 + tok_in_blk] = static_cast<uint8_t>((v_pk1 >> 24) & 0xFFu);
            if (lane == 0) {
                sc_ptr[tok_in_blk]     = ksc;
                sc_ptr[4 + tok_in_blk] = vsc;
            }
        };

        // 1) Write directly to Host-RAM UVA `[max_blocks, Hkv, 2048 B]` + `[max_blocks, Hkv, 8 f32]`
        write_k8v8_blk(cold_desc.d_host_kv_uva + host_bidx * 2048ULL,
                       cold_desc.d_host_sc_uva + host_bidx * 8ULL);

        // 2) Write-through mirror into GPU Hot-LRU when resident (keeps Hot-LRU 100% coherent, 0 dirty evicts!)
        if (hot_slot >= 0) {
            const int hp = hot_slot >> 7;
            const int hb = hot_slot & 127;
            const size_t hot_bidx = (static_cast<size_t>(hp) * Hkv + h_idx) * 128ULL + hb;
            write_k8v8_blk(cold_desc.d_hot_kv + hot_bidx * 2048ULL,
                           cold_desc.d_hot_sc + hot_bidx * 8ULL);
        }
    } else { // QWEN4_KV_K4V4
        float vf[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 fv = __bfloat1622float2(vb2[p]);
            vf[p * 2 + 0] = fv.x;
            vf[p * 2 + 1] = fv.y;
        }
        detail::wht256_warp_8(kf, lane);
        detail::wht256_warp_8(vf, lane);

        const float ksc     = detail::compute_k4v4_scale_warp_8(kf);
        const float vsc     = detail::compute_k4v4_scale_warp_8(vf);
        const uint32_t k_u4 = detail::pack8_s4_interleaved(kf, 1.0f / ksc);
        const uint32_t v_u4 = detail::pack8_s4_interleaved(vf, 1.0f / vsc);

        // 1) Write directly to Host-RAM UVA `[max_blocks, Hkv, 1024 B]` + `[max_blocks, Hkv, 8 f32]`
        uint32_t* host_u32 = reinterpret_cast<uint32_t*>(cold_desc.d_host_kv_uva) + host_bidx * 256ULL;
        host_u32[tok_in_blk * 32 + lane]       = k_u4;
        host_u32[128 + tok_in_blk * 32 + lane] = v_u4;
        if (lane == 0) {
            cold_desc.d_host_sc_uva[host_bidx * 8ULL + tok_in_blk]     = ksc;
            cold_desc.d_host_sc_uva[host_bidx * 8ULL + 4 + tok_in_blk] = vsc;
        }

        // 2) Write-through mirror into GPU Hot-LRU when resident (0 dirty evicts!)
        if (hot_slot >= 0) {
            const int hp = hot_slot >> 7;
            const int hb = hot_slot & 127;
            const size_t hot_bidx = (static_cast<size_t>(hp) * Hkv + h_idx) * 128ULL + hb;
            uint32_t* hot_u32 = reinterpret_cast<uint32_t*>(cold_desc.d_hot_kv) + hot_bidx * 256ULL;
            hot_u32[tok_in_blk * 32 + lane]       = k_u4;
            hot_u32[128 + tok_in_blk * 32 + lane] = v_u4;
            if (lane == 0) {
                cold_desc.d_hot_sc[hot_bidx * 8ULL + tok_in_blk]     = ksc;
                cold_desc.d_hot_sc[hot_bidx * 8ULL + 4 + tok_in_blk] = vsc;
            }
        }
    }
}

inline void launch_qwen4_batch_qsa_norm_rope_scatter_cold(
    const __nv_bfloat16*        QG_in,
    const __nv_bfloat16*        KV_in,
    __nv_bfloat16*              Q_out,
    const float*                q_gamma,
    const float*                k_gamma,
    const Qwen4BatchQsaKvDesc&  kv_desc,
    const Qwen4BatchColdKvDesc& cold_desc,
    const int32_t*              d_row_to_slot,
    const int32_t*              d_row_pos,
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr
) {
    if (n_rows <= 0 || Hq <= 0 || Hkv <= 0) return;
    const dim3 grid(static_cast<unsigned>((n_rows + 3) / 4), static_cast<unsigned>(Hq + Hkv));
    if (kv_mode == QWEN4_KV_K4V4) {
        qwen4_batch_qsa_norm_rope_scatter_cold_kernel<QWEN4_KV_K4V4><<<grid, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, kv_desc, cold_desc,
            d_row_to_slot, d_row_pos, n_rows, Hq, Hkv, rope_theta, eps);
    } else {
        qwen4_batch_qsa_norm_rope_scatter_cold_kernel<QWEN4_KV_K8V8><<<grid, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, kv_desc, cold_desc,
            d_row_to_slot, d_row_pos, n_rows, Hq, Hkv, rope_theta, eps);
    }
}

// E2. Batched QSA Indexer Q Norm + IMRoPE(64) + Optional 0.5 Rotated-Q Lerp (`D_idx=128`, 528 B SMEM, 0 spills)
static __global__ __launch_bounds__(128, 6)
void qwen4_batch_qsa_idx_q_norm_rope_lerp_kernel(
    const __nv_bfloat16* __restrict__ QK_raw,               // [n_rows, qk_row_stride]
    const float*         __restrict__ q_norm_w,             // [128]
    const int32_t*       __restrict__ d_row_to_slot,        // [n_rows]
    const int32_t*       __restrict__ d_row_pos,            // [n_rows]
    int32_t*             __restrict__ Q_i8x4,               // [n_rows, H_idx, 32]
    float*               __restrict__ Q_sc,                 // [n_rows, H_idx]
    __half*              __restrict__ d_q_prev_slots,       // [max_slots, H_idx, 128] (nullable)
    int32_t*             __restrict__ d_q_prev_valid_slots, // [max_slots] (nullable)
    int n_rows, int qk_row_stride, int H_idx,
    float rope_theta, float eps,
    int lerp_prev, int save_prev
) {
    constexpr int D_IDX = 128;
    constexpr int N_ROT = detail::kQsaNRot;

    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..127
    if (r >= n_rows || h >= H_idx) return;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;
    const int pos = __ldg(d_row_pos + r);

    __shared__ float sh_v[D_IDX];
    __shared__ float sh_r[4];

    const float x = __bfloat162float(__ldg(QK_raw + static_cast<size_t>(r) * qk_row_stride + h * D_IDX + d));
    float ss = x * x;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_r[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (d == 0) sh_r[0] = rsqrtf(v / static_cast<float>(D_IDX) + eps);
    }
    __syncthreads();
    sh_v[d] = x * sh_r[0] * __ldg(q_norm_w + d);
    __syncthreads();

    float out_v = sh_v[d];
    if (d < N_ROT) {
        constexpr int half = N_ROT >> 1;
        const int pi = (d < half) ? d : (d - half);
        const float ang = static_cast<float>(pos) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        const float x0 = sh_v[pi], x1 = sh_v[pi + half];
        out_v = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (save_prev && d_q_prev_slots != nullptr) {
        d_q_prev_slots[(static_cast<size_t>(slot) * H_idx + h) * D_IDX + d] = __float2half_rn(out_v);
        if (h == 0 && d == 0 && d_q_prev_valid_slots != nullptr) {
            d_q_prev_valid_slots[slot] = 1;
        }
    } else if (lerp_prev && d_q_prev_slots != nullptr) {
        const bool valid = (d_q_prev_valid_slots == nullptr) || (__ldg(d_q_prev_valid_slots + slot) != 0);
        if (valid) {
            const float prev_v = __half2float(__ldg(
                d_q_prev_slots + (static_cast<size_t>(slot) * H_idx + h) * D_IDX + d));
            out_v = fmaf(0.5f, out_v, 0.5f * prev_v);
        }
    }
    __syncthreads();
    sh_v[d] = out_v;

    float amax = fabsf(out_v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    if ((d & 31) == 0) sh_r[d >> 5] = amax;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (d == 0) sh_r[0] = fmaxf(v / 127.0f, 1e-8f);
    }
    __syncthreads();

    const float sc     = sh_r[0];
    const float inv_sc = 1.0f / sc;
    if (d == 0) Q_sc[static_cast<size_t>(r) * H_idx + h] = sc;
    if (d < (D_IDX >> 2)) {
        int32_t packed = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_sc, -127.0f), 127.0f));
            packed |= (q & 0xFF) << (c * 8);
        }
        Q_i8x4[(static_cast<size_t>(r) * H_idx + h) * (D_IDX >> 2) + d] = packed;
    }
}

inline void launch_qwen4_batch_qsa_idx_q_norm_rope_lerp(
    const __nv_bfloat16* QK_raw,
    const float*         q_norm_w,
    const int32_t*       d_row_to_slot,
    const int32_t*       d_row_pos,
    int32_t*             Q_i8x4,
    float*               Q_sc,
    __half*              d_q_prev_slots,
    int32_t*             d_q_prev_valid_slots,
    int n_rows, int qk_row_stride, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    bool lerp_prev   = false,
    bool save_prev   = false,
    cudaStream_t stream = nullptr
) {
    (void)D_idx;
    if (n_rows <= 0 || H_idx <= 0 || qk_row_stride <= 0) return;
    const dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(H_idx));
    qwen4_batch_qsa_idx_q_norm_rope_lerp_kernel<<<grid, 128, 0, stream>>>(
        QK_raw, q_norm_w, d_row_to_slot, d_row_pos, Q_i8x4, Q_sc,
        d_q_prev_slots, d_q_prev_valid_slots, n_rows, qk_row_stride, H_idx,
        rope_theta, eps, lerp_prev ? 1 : 0, save_prev ? 1 : 0);
}

// E3. Batched Paged Residency Bonus on FP16 Indexer Scores (68 B SMEM, 0 spills, CUDA-Graph safe)
static __global__ __launch_bounds__(256, 4)
void qwen4_batch_qsa_idx_add_residency_paged_kernel(
    __half*             __restrict__ d_scores_fp16,
    Qwen4BatchQsaKvDesc              kv_desc,
    const int32_t*      __restrict__ d_blk_to_slot,
    const float*        __restrict__ d_price,
    int qsa_layer_idx,
    const int32_t*      __restrict__ d_row_to_slot,
    const int32_t*      __restrict__ d_row_pos,
    int n_rows, int scores_stride, int max_blocks, int idx_budget, float base_scale
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int pos = __ldg(d_row_pos + r);
    if (pos + 1 <= idx_budget) return; // Qwen4 dense bypass
    const int nb = min(scores_stride, (pos >> 2) + 1);
    if (nb <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __half* srow   = d_scores_fp16 + static_cast<size_t>(r) * scores_stride;

    float   sum = 0.0f;
    int32_t cnt = 0;
    for (int b = tid; b < nb; b += 256) {
        const float v = __half2float(__ldg(srow + b));
        if ((__float_as_uint(v) & 0x7F800000u) != 0x7F800000u) {
            sum += v;
            ++cnt;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        cnt += __shfl_xor_sync(0xffffffffu, cnt, o);
    }
    __shared__ float   sh_sum[8];
    __shared__ int32_t sh_cnt[8];
    __shared__ float   sh_delta;
    if (lane == 0) { sh_sum[warp] = sum; sh_cnt[warp] = cnt; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f; int32_t tc = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { ts += sh_sum[w]; tc += sh_cnt[w]; }
        const float mean = (tc > 0) ? (ts / static_cast<float>(tc)) : 0.0f;
        const float pq   = (d_price != nullptr) ? __ldg(d_price + qsa_layer_idx) : 0.0f;
        sh_delta = (base_scale + pq) * fmaxf(mean, 0.1f);
    }
    __syncthreads();
    const float delta = sh_delta;
    if (delta == 0.0f) return;

    for (int b = tid; b < nb; b += 256) {
        const int32_t pp = kv_desc.lookup_page(slot, b >> 7);
        if (pp >= 0) {
            const int gblk = pp * 128 + (b & 127);
            if (gblk >= 0 && gblk < max_blocks && __ldg(d_blk_to_slot + gblk) >= 0) {
                const float v = __half2float(__ldg(srow + b));
                srow[b] = __float2half_rn(fminf(v + delta, 65504.0f));
            }
        }
    }
}

inline void launch_qwen4_batch_qsa_idx_add_residency_paged(
    __half*                    d_scores_fp16,
    const Qwen4BatchQsaKvDesc& kv_desc,
    const int32_t*             d_blk_to_slot,
    const float*               d_price,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    int n_rows, int scores_stride, int max_blocks,
    int idx_budget = 2048, float base_scale = 0.05f,
    cudaStream_t stream = nullptr
) {
    if (n_rows <= 0 || scores_stride <= 0 || d_blk_to_slot == nullptr) return;
    qwen4_batch_qsa_idx_add_residency_paged_kernel<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
        d_scores_fp16, kv_desc, d_blk_to_slot, d_price, qsa_layer_idx,
        d_row_to_slot, d_row_pos, n_rows, scores_stride, max_blocks, idx_budget, base_scale);
}

// E4. Map Per-Row Logical Sparse Block IDs `[n_rows, B_budget]` -> Global Cold-KV Block IDs (0 B SMEM, 0 spills)
static __global__ __launch_bounds__(256, 4)
void qwen4_batch_qsa_idx_map_to_global_blks_kernel(
    const int32_t*      __restrict__ d_sparse_blocks,
    Qwen4BatchQsaKvDesc              kv_desc,
    const int32_t*      __restrict__ d_row_to_slot,
    const int32_t*      __restrict__ d_row_pos,
    int32_t*            __restrict__ d_global_blks,
    int32_t*            __restrict__ d_row_valid_k,
    int n_rows, int B_budget, int max_blocks, int idx_budget
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const int tid = static_cast<int>(threadIdx.x);

    const int32_t slot = __ldg(d_row_to_slot + r);
    const int pos        = (slot >= 0) ? __ldg(d_row_pos + r) : -1;
    const int causal_len = (slot >= 0 && pos >= 0) ? (pos + 1) : 0;
    const bool use_sparse = (causal_len > idx_budget) && (d_sparse_blocks != nullptr);
    const int valid_k = (slot < 0 || causal_len <= 0)
        ? 0
        : (use_sparse ? B_budget : min((causal_len + 3) >> 2, B_budget));
    if (tid == 0 && d_row_valid_k != nullptr) {
        d_row_valid_k[r] = valid_k;
    }

    const int32_t* srow = (d_sparse_blocks != nullptr) ? (d_sparse_blocks + static_cast<size_t>(r) * B_budget) : nullptr;
    int32_t*       grow = d_global_blks + static_cast<size_t>(r) * B_budget;
    for (int k = tid; k < B_budget; k += 256) {
        int32_t gblk = -1;
        if (k < valid_k) {
            const int32_t lb = use_sparse ? __ldg(srow + k) : k;
            if (lb >= 0 && (lb << 2) < causal_len) {
                const int32_t pp = kv_desc.lookup_page(slot, lb >> 7);
                if (pp >= 0) {
                    const int32_t cand = pp * 128 + (lb & 127);
                    if (cand >= 0 && cand < max_blocks) gblk = cand;
                }
            }
        }
        grow[k] = gblk;
    }
}

inline void launch_qwen4_batch_qsa_idx_map_to_global_blks(
    const int32_t*             d_sparse_blocks,
    const Qwen4BatchQsaKvDesc& kv_desc,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    int32_t*                   d_global_blks,
    int32_t*                   d_row_valid_k,
    int n_rows, int B_budget, int max_blocks,
    int idx_budget = 2048,
    cudaStream_t stream = nullptr
) {
    if (n_rows <= 0 || B_budget <= 0 || d_global_blks == nullptr) return;
    qwen4_batch_qsa_idx_map_to_global_blks_kernel<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
        d_sparse_blocks, kv_desc, d_row_to_slot, d_row_pos,
        d_global_blks, d_row_valid_k, n_rows, B_budget, max_blocks, idx_budget);
}

// E5. Cold-Skipping Resident-Only Paged Indexer Scorer (0 B SMEM, 0 spills, CUDA-Graph safe)
//     Scores ONLY blocks where `d_blk_to_slot[gblk] >= 0` or `j == self_blk`; writes `-inf` for cold blocks
//     without touching `sub[2..3]` and skips fully-cold 32-block warps via `__any_sync`!
static __global__ __launch_bounds__(256, 4)
void qwen4_batch_qsa_idx_score_resident_paged_kernel(
    const int32_t*      __restrict__ Q_i8x4,        // [n_rows, 4, 32]
    const float*        __restrict__ Q_sc,          // [n_rows, 4]
    Qwen4BatchQsaKvDesc              kv_desc,
    const int32_t*      __restrict__ d_blk_to_slot, // [max_blocks]
    int qsa_layer_idx,
    const int32_t*      __restrict__ d_row_to_slot, // [n_rows]
    const int32_t*      __restrict__ d_row_pos,     // [n_rows]
    __half*             __restrict__ d_scores_fp16, // [n_rows, scores_stride]
    int n_rows, int scores_stride, int max_blocks,
    int idx_budget, int H_idx,
    int stride_s, const int32_t* __restrict__ d_step_idx
) {
    if (stride_s > 1 && d_step_idx != nullptr && ((__ldg(d_step_idx) % stride_s) != 0)) return;
    const int r = static_cast<int>(blockIdx.y);
    if (r >= n_rows) return;
    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int pos = __ldg(d_row_pos + r);
    if (pos + 1 <= idx_budget) return; // Qwen4 dense bypass
    const int nb = min(scores_stride, (pos >> 2) + 1);
    if (nb <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t q_row = static_cast<size_t>(r) * static_cast<size_t>(H_idx);
    const int32_t q0 = __ldg(Q_i8x4 + (q_row + 0) * 32ULL + lane);
    const int32_t q1 = __ldg(Q_i8x4 + (q_row + 1) * 32ULL + lane);
    const int32_t q2 = __ldg(Q_i8x4 + (q_row + 2) * 32ULL + lane);
    const int32_t q3 = __ldg(Q_i8x4 + (q_row + 3) * 32ULL + lane);
    const float qs0 = __ldg(Q_sc + q_row + 0);
    const float qs1 = __ldg(Q_sc + q_row + 1);
    const float qs2 = __ldg(Q_sc + q_row + 2);
    const float qs3 = __ldg(Q_sc + q_row + 3);

    __half* srow = d_scores_fp16 + static_cast<size_t>(r) * scores_stride;
    const __half neg_inf_h = __ushort_as_half(0xFC00u); // -inf
    const int self_blk = pos >> 2;
    const int grid_step = static_cast<int>(gridDim.x) * 256;

    for (int j0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 32; j0 < nb; j0 += grid_step) {
        const int j = j0 + lane;
        const bool in_row = (j < nb);
        bool is_res = false;
        int32_t pp_j = -1;
        if (in_row) {
            pp_j = kv_desc.lookup_page(slot, j >> 7);
            if (pp_j >= 0) {
                const int gblk = pp_j * 128 + (j & 127);
                is_res = (j == self_blk) ||
                         (gblk >= 0 && gblk < max_blocks && __ldg(d_blk_to_slot + gblk) >= 0);
            }
        }
        if (in_row && !is_res) {
            srow[j] = neg_inf_h;
        }
        if (!__any_sync(0xffffffffu, is_res)) continue;

        uint32_t res_mask = __ballot_sync(0xffffffffu, is_res);
        while (res_mask != 0u) {
            const int bit = __ffs(static_cast<int>(res_mask)) - 1;
            res_mask &= (res_mask - 1u);
            const int jb = j0 + bit;
            const int32_t pp = __shfl_sync(0xffffffffu, pp_j, bit);
            const int bip = jb & 127;
            const int32_t* ki8 = reinterpret_cast<const int32_t*>(kv_desc.page_sub_ptr(pp, qsa_layer_idx, 2));
            const float*   ksc = reinterpret_cast<const float*>(kv_desc.page_sub_ptr(pp, qsa_layer_idx, 3));
            const int32_t kv = __ldg(ki8 + static_cast<size_t>(bip) * 32ULL + lane);
            int32_t d0 = __dp4a(q0, kv, 0);
            int32_t d1 = __dp4a(q1, kv, 0);
            int32_t d2 = __dp4a(q2, kv, 0);
            int32_t d3 = __dp4a(q3, kv, 0);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, o);
                d1 += __shfl_xor_sync(0xffffffffu, d1, o);
                d2 += __shfl_xor_sync(0xffffffffu, d2, o);
                d3 += __shfl_xor_sync(0xffffffffu, d3, o);
            }
            if (lane == 0) {
                const float ks = __ldg(ksc + bip);
                const float h0 = static_cast<float>(max(d0, 0)) * qs0;
                const float h1 = static_cast<float>(max(d1, 0)) * qs1;
                const float h2 = static_cast<float>(max(d2, 0)) * qs2;
                const float h3 = static_cast<float>(max(d3, 0)) * qs3;
                srow[jb] = __float2half_rn(fminf(((h0 + h1) + (h2 + h3)) * ks, 65504.0f));
            }
        }
    }
}

inline void launch_qwen4_batch_qsa_idx_score_resident_paged(
    const int32_t*             Q_i8x4,
    const float*               Q_sc,
    const Qwen4BatchQsaKvDesc& kv_desc,
    const int32_t*             d_blk_to_slot,
    int                        qsa_layer_idx,
    const int32_t*             d_row_to_slot,
    const int32_t*             d_row_pos,
    __half*                    d_scores_fp16,
    int n_rows, int scores_stride, int max_blocks,
    int idx_budget = 2048, int H_idx = 4, int D_idx = 128,
    int stride_s = 1, const int32_t* d_step_idx = nullptr,
    cudaStream_t stream = nullptr
) {
    (void)D_idx;
    if (n_rows <= 0 || scores_stride <= 0 || d_blk_to_slot == nullptr || kv_desc.num_sub_tensors < 4) return;
    const int gx = (scores_stride + 255) / 256;
    const int gx_clamped = (gx < 1024) ? ((gx > 0) ? gx : 1) : 1024;
    const dim3 grid(static_cast<unsigned>(gx_clamped), static_cast<unsigned>(n_rows));
    qwen4_batch_qsa_idx_score_resident_paged_kernel<<<grid, 256, 0, stream>>>(
        Q_i8x4, Q_sc, kv_desc, d_blk_to_slot, qsa_layer_idx,
        d_row_to_slot, d_row_pos, d_scores_fp16, n_rows, scores_stride, max_blocks,
        idx_budget, H_idx, stride_s, d_step_idx);
}

// E6/E7. Batched QSA Cold-KV Split-KV Attention (`K8V8` & `K4V4`, `FUSE_H64_ROT` false/true)
//        Hot-LRU hit (`hot_slot >= 0`) reads VRAM `d_hot_kv`/`d_hot_sc`; miss (`hot_slot < 0`) falls back
//        transparently to zero-copy `d_host_kv_uva`/`d_host_sc_uva`! Reuses `qwen4_batch_qsa_reduce_kernel`.
//        0 B SMEM, 0 B spills, 0 `[R+UR]`, dummy-row invariant!
template <Qwen4BatchKvMode KV_MODE, bool FUSE_H64_ROT>
static __global__ __launch_bounds__(256, 2)
void qwen4_batch_qsa_split_cold_kernel(
    const __nv_bfloat16* __restrict__ Q,                  // [n_rows, Hq, 256]
    const __nv_bfloat16* __restrict__ gate,               // [n_rows, gate_row_stride] or nullptr
    int                               gate_row_stride,
    Qwen4BatchQsaKvDesc               kv_desc,
    Qwen4BatchColdKvDesc              cold_desc,
    const int32_t*       __restrict__ d_row_to_slot,      // [n_rows]
    const int32_t*       __restrict__ d_row_pos,          // [n_rows]
    const int32_t*       __restrict__ d_sparse_blocks,    // optional [n_rows, idx_budget_blocks]
    const int32_t*       __restrict__ d_sparse_hot_slots, // optional [n_rows, idx_budget_blocks] (-1 -> UVA)
    int                               idx_budget_blocks,
    float*               __restrict__ part_m,             // [n_rows, Hq, S_launch]
    float*               __restrict__ part_l,             // [n_rows, Hq, S_launch]
    float*               __restrict__ part_o,             // [n_rows, Hq, S_launch, 256]
    __nv_bfloat16*       __restrict__ Y,                  // [n_rows, Hq, 256] (or __half* if FUSE_H64_ROT)
    int n_rows, int Hq, int Hkv, int S_launch
) {
    constexpr int   D     = detail::kQsaHeadDim; // 256
    constexpr float scale = 0.0625f;             // 1 / sqrt(256)

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int sp       = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int hq_grp   = (n_hq_grp == 1) ? 0     : (lin_x - sp * n_hq_grp);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int r        = static_cast<int>(blockIdx.z);
    if (r >= n_rows || hkv >= Hkv) return;

    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int hq_local = hq_grp * 8 + warp;
    if (hq_local >= gqa) return;
    const int hq = hkv * gqa + hq_local;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) {
        if (sp == 0) {
            const size_t y_off = (static_cast<size_t>(r) * Hq + hq) * D + lane * 8;
            *reinterpret_cast<uint4*>(Y + y_off) = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    const int  pos        = __ldg(d_row_pos + r);
    const int  causal_len = pos + 1;
    const bool use_sparse = (d_sparse_blocks != nullptr) && (idx_budget_blocks > 0) &&
                            (causal_len > idx_budget_blocks * 4);
    const int  total_blks = (causal_len > 0)
        ? (use_sparse ? idx_budget_blocks : ((causal_len + 3) >> 2))
        : 0;

    const int S_eff = detail::qsa_compute_s_eff(total_blks, S_launch);
    if (sp >= S_eff) return;

    const int b_chunk = (total_blks + S_eff - 1) / S_eff;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);

    const uint4 qraw = __ldg(reinterpret_cast<const uint4*>(
        Q + (static_cast<size_t>(r) * Hq + hq) * D + lane * 8));
    const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    float qf[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(qv[p]);
        qf[p * 2 + 0] = f.x;
        qf[p * 2 + 1] = f.y;
    }

    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i   = -1e30f;
    float l_i   = 0.0f;
    const int32_t* sblk_row = use_sparse ? (d_sparse_blocks + static_cast<size_t>(r) * idx_budget_blocks) : nullptr;
    const int32_t* hlot_row = (d_sparse_hot_slots != nullptr && idx_budget_blocks > 0)
        ? (d_sparse_hot_slots + static_cast<size_t>(r) * idx_budget_blocks) : nullptr;

    auto resolve_cold_blk_ptrs = [&](int bi, int blk_id, const uint32_t*& blk_u32, const float*& sc_ptr) -> bool {
        constexpr size_t kBlkU32 = (KV_MODE == QWEN4_KV_K4V4) ? 256ULL : 512ULL;
        int32_t hot_slot = -1;
        int32_t global_blk = -1;
        if (hlot_row != nullptr && bi < idx_budget_blocks) {
            hot_slot = __ldg(hlot_row + bi);
        } else {
            const int32_t pp = kv_desc.lookup_page(slot, blk_id >> 7);
            if (pp < 0) return false;
            global_blk = pp * 128 + (blk_id & 127);
            if (cold_desc.d_blk_to_slot != nullptr && global_blk >= 0 && global_blk < cold_desc.max_blocks) {
                hot_slot = __ldg(cold_desc.d_blk_to_slot + global_blk);
            }
        }
        if (hot_slot >= 0 && hot_slot < cold_desc.hot_cap &&
            cold_desc.d_hot_kv != nullptr && cold_desc.d_hot_sc != nullptr) {
            const int hp = hot_slot >> 7;
            const int hb = hot_slot & 127;
            const size_t hot_bidx = (static_cast<size_t>(hp) * Hkv + hkv) * 128ULL + hb;
            blk_u32 = reinterpret_cast<const uint32_t*>(cold_desc.d_hot_kv) + hot_bidx * kBlkU32;
            sc_ptr  = cold_desc.d_hot_sc + hot_bidx * 8ULL;
            return true;
        }
        if (global_blk < 0) {
            const int32_t pp = kv_desc.lookup_page(slot, blk_id >> 7);
            if (pp < 0) return false;
            global_blk = pp * 128 + (blk_id & 127);
        }
        if (global_blk < 0 || global_blk >= cold_desc.max_blocks ||
            cold_desc.d_host_kv_uva == nullptr || cold_desc.d_host_sc_uva == nullptr) return false;
        const size_t host_bidx = static_cast<size_t>(global_blk) * Hkv + hkv;
        blk_u32 = reinterpret_cast<const uint32_t*>(cold_desc.d_host_kv_uva) + host_bidx * kBlkU32;
        sc_ptr  = cold_desc.d_host_sc_uva + host_bidx * 8ULL;
        return true;
    };

    if constexpr (KV_MODE == QWEN4_KV_K8V8) {
        float qamax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qamax = fmaxf(qamax, fabsf(qf[i]));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, o));
        const float q_sc        = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
        const float q_inv       = 1.0f / q_sc;
        const float q_sc_scaled = q_sc * scale;

        auto pack4_s8 = [&](float a, float b, float c, float d_v) -> int32_t {
            const int i0 = max(-127, min(127, __float2int_rn(a * q_inv)));
            const int i1 = max(-127, min(127, __float2int_rn(b * q_inv)));
            const int i2 = max(-127, min(127, __float2int_rn(c * q_inv)));
            const int i3 = max(-127, min(127, __float2int_rn(d_v * q_inv)));
            return static_cast<int32_t>((i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24));
        };
        const int32_t q8_0 = pack4_s8(qf[0], qf[1], qf[2], qf[3]);
        const int32_t q8_1 = pack4_s8(qf[4], qf[5], qf[6], qf[7]);

        const int k_lane_u32 = lane * 2;
        const int v_lane_u32 = 256 + lane * 8;

        for (int bi = blk_beg; bi < blk_end; ++bi) {
            const int blk_id = use_sparse ? __ldg(sblk_row + bi) : bi;
            if (blk_id < 0) continue;
            const int kv_base_pos = blk_id << 2;
            if (kv_base_pos >= causal_len) continue;

            const uint32_t* blk_u32 = nullptr;
            const float*    sc_ptr  = nullptr;
            if (!resolve_cold_blk_ptrs(bi, blk_id, blk_u32, sc_ptr)) continue;

            const float4 k_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr));
            const float4 v_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));

            float w0, w1, w2, w3;
            float we0, we1, we2, we3;
            float m_new, exp_old;

            if (kv_base_pos + 3 < causal_len) {
                const uint2 k2_0 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + 0 * 64 + k_lane_u32));
                const uint2 k2_1 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + 1 * 64 + k_lane_u32));
                const uint2 k2_2 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + 2 * 64 + k_lane_u32));
                const uint2 k2_3 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + 3 * 64 + k_lane_u32));

                int32_t id0 = __dp4a(q8_1, static_cast<int32_t>(k2_0.y), __dp4a(q8_0, static_cast<int32_t>(k2_0.x), 0));
                int32_t id1 = __dp4a(q8_1, static_cast<int32_t>(k2_1.y), __dp4a(q8_0, static_cast<int32_t>(k2_1.x), 0));
                int32_t id2 = __dp4a(q8_1, static_cast<int32_t>(k2_2.y), __dp4a(q8_0, static_cast<int32_t>(k2_2.x), 0));
                int32_t id3 = __dp4a(q8_1, static_cast<int32_t>(k2_3.y), __dp4a(q8_0, static_cast<int32_t>(k2_3.x), 0));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    id0 += __shfl_xor_sync(0xffffffffu, id0, o);
                    id1 += __shfl_xor_sync(0xffffffffu, id1, o);
                    id2 += __shfl_xor_sync(0xffffffffu, id2, o);
                    id3 += __shfl_xor_sync(0xffffffffu, id3, o);
                }
                const float d0 = static_cast<float>(id0) * (q_sc_scaled * k_sc4.x);
                const float d1 = static_cast<float>(id1) * (q_sc_scaled * k_sc4.y);
                const float d2 = static_cast<float>(id2) * (q_sc_scaled * k_sc4.z);
                const float d3 = static_cast<float>(id3) * (q_sc_scaled * k_sc4.w);

                const float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                m_new   = fmaxf(m_i, m_blk);
                exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
                w0  = __expf(d0 - m_new); w1 = __expf(d1 - m_new);
                w2  = __expf(d2 - m_new); w3 = __expf(d3 - m_new);
                we0 = w0 * v_sc4.x; we1 = w1 * v_sc4.y;
                we2 = w2 * v_sc4.z; we3 = w3 * v_sc4.w;
            } else {
                const float ksc[4] = {k_sc4.x, k_sc4.y, k_sc4.z, k_sc4.w};
                float d4[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (kv_base_pos + j < causal_len) {
                        const uint2 k2 = __ldg(reinterpret_cast<const uint2*>(blk_u32 + j * 64 + k_lane_u32));
                        int32_t idot = __dp4a(q8_1, static_cast<int32_t>(k2.y), __dp4a(q8_0, static_cast<int32_t>(k2.x), 0));
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, o);
                        d4[j] = static_cast<float>(idot) * (q_sc_scaled * ksc[j]);
                    } else {
                        d4[j] = -1e30f;
                    }
                }
                const float m_blk = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
                m_new   = fmaxf(m_i, m_blk);
                exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
                const bool vld0 = (kv_base_pos + 0 < causal_len);
                const bool vld1 = (kv_base_pos + 1 < causal_len);
                const bool vld2 = (kv_base_pos + 2 < causal_len);
                const bool vld3 = (kv_base_pos + 3 < causal_len);
                w0  = vld0 ? __expf(d4[0] - m_new) : 0.0f;
                w1  = vld1 ? __expf(d4[1] - m_new) : 0.0f;
                w2  = vld2 ? __expf(d4[2] - m_new) : 0.0f;
                w3  = vld3 ? __expf(d4[3] - m_new) : 0.0f;
                we0 = vld0 ? (w0 * v_sc4.x) : 0.0f;
                we1 = vld1 ? (w1 * v_sc4.y) : 0.0f;
                we2 = vld2 ? (w2 * v_sc4.z) : 0.0f;
                we3 = vld3 ? (w3 * v_sc4.w) : 0.0f;
            }

            uint4 vu0, vu1;
            detail::ldg256_u32x8(blk_u32 + v_lane_u32, vu0, vu1);

            #pragma unroll
            for (int i = 0; i < 8; ++i) o8[i] *= exp_old;

            const uint32_t vw[8] = {vu0.x, vu0.y, vu0.z, vu0.w, vu1.x, vu1.y, vu1.z, vu1.w};
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t pack = vw[p];
                const float v0 = static_cast<float>(static_cast<int8_t>(pack & 0xFFu));
                const float v1 = static_cast<float>(static_cast<int8_t>((pack >> 8) & 0xFFu));
                const float v2 = static_cast<float>(static_cast<int8_t>((pack >> 16) & 0xFFu));
                const float v3 = static_cast<float>(static_cast<int8_t>((pack >> 24) & 0xFFu));
                float acc = fmaf(we0, v0, o8[p]);
                acc   = fmaf(we1, v1, acc);
                acc   = fmaf(we2, v2, acc);
                o8[p] = fmaf(we3, v3, acc);
            }

            l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
            m_i = m_new;
        }
    } else { // QWEN4_KV_K4V4
        detail::wht256_warp_8(qf, lane);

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

        for (int bi = blk_beg; bi < blk_end; ++bi) {
            const int blk_id = use_sparse ? __ldg(sblk_row + bi) : bi;
            if (blk_id < 0) continue;
            const int kv_base_pos = blk_id << 2;
            if (kv_base_pos >= causal_len) continue;

            const uint32_t* blk_u32 = nullptr;
            const float*    sc_ptr  = nullptr;
            if (!resolve_cold_blk_ptrs(bi, blk_id, blk_u32, sc_ptr)) continue;

            const float4 k_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr));
            const float4 v_sc4 = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));

            const uint32_t v0 = __ldg(blk_u32 + 128 + lane);
            const uint32_t v1 = __ldg(blk_u32 + 160 + lane);
            const uint32_t v2 = __ldg(blk_u32 + 192 + lane);
            const uint32_t v3 = __ldg(blk_u32 + 224 + lane);

            float w0, w1, w2, w3;
            float we0, we1, we2, we3;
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
                w0  = __expf(d0 - m_new); w1 = __expf(d1 - m_new);
                w2  = __expf(d2 - m_new); w3 = __expf(d3 - m_new);
                we0 = w0 * v_sc4.x; we1 = w1 * v_sc4.y;
                we2 = w2 * v_sc4.z; we3 = w3 * v_sc4.w;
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
                const bool vld0 = (kv_base_pos + 0 < causal_len);
                const bool vld1 = (kv_base_pos + 1 < causal_len);
                const bool vld2 = (kv_base_pos + 2 < causal_len);
                const bool vld3 = (kv_base_pos + 3 < causal_len);
                w0  = vld0 ? __expf(d4[0] - m_new) : 0.0f;
                w1  = vld1 ? __expf(d4[1] - m_new) : 0.0f;
                w2  = vld2 ? __expf(d4[2] - m_new) : 0.0f;
                w3  = vld3 ? __expf(d4[3] - m_new) : 0.0f;
                we0 = vld0 ? (w0 * v_sc4.x) : 0.0f;
                we1 = vld1 ? (w1 * v_sc4.y) : 0.0f;
                we2 = vld2 ? (w2 * v_sc4.z) : 0.0f;
                we3 = vld3 ? (w3 * v_sc4.w) : 0.0f;
            }

            const float bias_blk = -8.0f * ((we0 + we1) + (we2 + we3));
            #pragma unroll
            for (int i = 0; i < 8; ++i) o8[i] = fmaf(o8[i], exp_old, bias_blk);

            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int sh = (p & 1) ? (16 + ((p >> 1) << 2)) : ((p >> 1) << 2);
                float acc = fmaf(we0, static_cast<float>((v0 >> sh) & 0xFu), o8[p]);
                acc       = fmaf(we1, static_cast<float>((v1 >> sh) & 0xFu), acc);
                acc       = fmaf(we2, static_cast<float>((v2 >> sh) & 0xFu), acc);
                o8[p]     = fmaf(we3, static_cast<float>((v3 >> sh) & 0xFu), acc);
            }

            l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
            m_i = m_new;
        }
    }

    if (S_eff == 1) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        if constexpr (KV_MODE == QWEN4_KV_K4V4) {
            detail::qsa_k4v4_epilogue_warp<FUSE_H64_ROT>(o8, inv_l, gate, gate_row_stride, Y, r, hq, Hq, lane);
        } else {
            detail::qsa_orig_epilogue_warp<FUSE_H64_ROT>(o8, inv_l, gate, gate_row_stride, Y, r, hq, Hq, lane);
        }
        return;
    }

    const size_t sp_idx = (static_cast<size_t>(r) * Hq + hq) * S_launch + sp;
    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    reinterpret_cast<float4*>(op)[0] = make_float4(o8[0], o8[1], o8[2], o8[3]);
    reinterpret_cast<float4*>(op)[1] = make_float4(o8[4], o8[5], o8[6], o8[7]);
}

template <Qwen4BatchKvMode KV_MODE, bool FUSE_H64_ROT>
inline void launch_qwen4_batch_qsa_cold_impl(
    const __nv_bfloat16*        Q,
    const __nv_bfloat16*        gate,
    int                         gate_row_stride,
    const Qwen4BatchQsaKvDesc&  kv_desc,
    const Qwen4BatchColdKvDesc& cold_desc,
    const int32_t*              d_row_to_slot,
    const int32_t*              d_row_pos,
    const int32_t*              d_sparse_blocks,
    const int32_t*              d_sparse_hot_slots,
    int                         idx_budget_blocks,
    void*                       split_scratch,
    size_t                      split_scratch_bytes,
    int                         max_splits,
    __nv_bfloat16*              Y,
    int n_rows, int Hq, int Hkv,
    cudaStream_t stream
) {
    if (n_rows <= 0 || Hq <= 0 || Hkv <= 0) return;
    int S_launch = 1;
    detail::SplitScratchViews sv{nullptr, nullptr, nullptr};
    if (split_scratch != nullptr && split_scratch_bytes > 0 && max_splits > 1) {
        S_launch = detail::max_qsa_splits_fitting(n_rows, Hq, split_scratch_bytes, max_splits);
        if (S_launch > 1) {
            sv = detail::bind_qsa_split_scratch(split_scratch, n_rows, Hq, S_launch);
        }
    }

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const dim3 grid_split(
        static_cast<unsigned>(S_launch * n_hq_grp),
        static_cast<unsigned>(Hkv),
        static_cast<unsigned>(n_rows));
    qwen4_batch_qsa_split_cold_kernel<KV_MODE, FUSE_H64_ROT><<<grid_split, 256, 0, stream>>>(
        Q, gate, gate_row_stride, kv_desc, cold_desc,
        d_row_to_slot, d_row_pos, d_sparse_blocks, d_sparse_hot_slots, idx_budget_blocks,
        sv.part_m, sv.part_l, sv.part_o, Y, n_rows, Hq, Hkv, S_launch);

    if (S_launch > 1) {
        const dim3 grid_red(static_cast<unsigned>((Hq + 3) / 4), static_cast<unsigned>(n_rows));
        qwen4_batch_qsa_reduce_kernel<(KV_MODE == QWEN4_KV_K4V4), FUSE_H64_ROT><<<grid_red, 128, 0, stream>>>(
            sv.part_m, sv.part_l, sv.part_o, gate, gate_row_stride, Y,
            d_row_to_slot, d_row_pos, d_sparse_blocks, idx_budget_blocks,
            n_rows, Hq, S_launch);
    }
}

inline void launch_qwen4_batch_qsa_cold_dispatch(
    const __nv_bfloat16*        Q,
    const __nv_bfloat16*        gate,
    int                         gate_row_stride,
    const Qwen4BatchQsaKvDesc&  kv_desc,
    const Qwen4BatchColdKvDesc& cold_desc,
    const int32_t*              d_row_to_slot,
    const int32_t*              d_row_pos,
    const int32_t*              d_sparse_blocks,
    const int32_t*              d_sparse_hot_slots,
    int                         idx_budget_blocks,
    void*                       split_scratch,
    size_t                      split_scratch_bytes,
    int                         max_splits,
    __nv_bfloat16*              Y,
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot,
    cudaStream_t stream
) {
    if (kv_mode == QWEN4_KV_K4V4) {
        if (fuse_h64_rot) {
            launch_qwen4_batch_qsa_cold_impl<QWEN4_KV_K4V4, true>(
                Q, gate, gate_row_stride, kv_desc, cold_desc, d_row_to_slot, d_row_pos,
                d_sparse_blocks, d_sparse_hot_slots, idx_budget_blocks,
                split_scratch, split_scratch_bytes, max_splits, Y, n_rows, Hq, Hkv, stream);
        } else {
            launch_qwen4_batch_qsa_cold_impl<QWEN4_KV_K4V4, false>(
                Q, gate, gate_row_stride, kv_desc, cold_desc, d_row_to_slot, d_row_pos,
                d_sparse_blocks, d_sparse_hot_slots, idx_budget_blocks,
                split_scratch, split_scratch_bytes, max_splits, Y, n_rows, Hq, Hkv, stream);
        }
    } else {
        if (fuse_h64_rot) {
            launch_qwen4_batch_qsa_cold_impl<QWEN4_KV_K8V8, true>(
                Q, gate, gate_row_stride, kv_desc, cold_desc, d_row_to_slot, d_row_pos,
                d_sparse_blocks, d_sparse_hot_slots, idx_budget_blocks,
                split_scratch, split_scratch_bytes, max_splits, Y, n_rows, Hq, Hkv, stream);
        } else {
            launch_qwen4_batch_qsa_cold_impl<QWEN4_KV_K8V8, false>(
                Q, gate, gate_row_stride, kv_desc, cold_desc, d_row_to_slot, d_row_pos,
                d_sparse_blocks, d_sparse_hot_slots, idx_budget_blocks,
                split_scratch, split_scratch_bytes, max_splits, Y, n_rows, Hq, Hkv, stream);
        }
    }
}

inline void launch_qwen4_batch_qsa_decode_cold(
    const __nv_bfloat16*        Q,
    const __nv_bfloat16*        gate,
    int                         gate_row_stride,
    const Qwen4BatchQsaKvDesc&  kv_desc,
    const Qwen4BatchColdKvDesc& cold_desc,
    const int32_t*              d_row_to_slot,
    const int32_t*              d_row_pos,
    const int32_t*              d_sparse_blocks,
    const int32_t*              d_sparse_hot_slots,
    int                         idx_budget_blocks,
    void*                       split_scratch,
    size_t                      split_scratch_bytes,
    int                         max_splits,
    __nv_bfloat16*              Y,
    int B, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr
) {
    launch_qwen4_batch_qsa_cold_dispatch(
        Q, gate, gate_row_stride, kv_desc, cold_desc, d_row_to_slot, d_row_pos,
        d_sparse_blocks, d_sparse_hot_slots, idx_budget_blocks,
        split_scratch, split_scratch_bytes, max_splits, Y, B, Hq, Hkv, kv_mode, fuse_h64_rot, stream);
}

inline void launch_qwen4_batch_qsa_varlen_prefill_cold(
    const __nv_bfloat16*        Q,
    const __nv_bfloat16*        gate,
    int                         gate_row_stride,
    const Qwen4BatchQsaKvDesc&  kv_desc,
    const Qwen4BatchColdKvDesc& cold_desc,
    const int32_t*              d_row_to_slot,
    const int32_t*              d_row_pos,
    const int32_t*              d_sparse_blocks,
    const int32_t*              d_sparse_hot_slots,
    int                         idx_budget_blocks,
    void*                       split_scratch,
    size_t                      split_scratch_bytes,
    int                         max_splits,
    __nv_bfloat16*              Y,
    int n_rows, int Hq, int Hkv, Qwen4BatchKvMode kv_mode,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr
) {
    const int eff_max_splits = (n_rows >= 85) ? 1 : max_splits;
    launch_qwen4_batch_qsa_cold_dispatch(
        Q, gate, gate_row_stride, kv_desc, cold_desc, d_row_to_slot, d_row_pos,
        d_sparse_blocks, d_sparse_hot_slots, idx_budget_blocks,
        split_scratch, split_scratch_bytes, eff_max_splits, Y, n_rows, Hq, Hkv, kv_mode, fuse_h64_rot, stream);
}

} // namespace optc::kernels::q4_batch
