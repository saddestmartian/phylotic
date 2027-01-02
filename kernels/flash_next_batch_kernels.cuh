#pragma once
// Phylotic v3 D1 Phase 4b — Blackwell `sm_120a` Flash-Next-125B Continuous Batching (`c=2..64`) Kernels
// (`kernels/flash_next_batch_kernels.cuh`)
//
// Self-contained header (`namespace optc::kernels::fn_batch`):
//   - ALL 17 `__global__` kernels are `static __global__` and ALL host launchers are `inline`
//     (zero LNK2005 duplicate symbols under `-rdc=false` across both
//     `src/runners/flash_next_batch_kernels.cu` and `tests/test_flash_next_batch_parity.cu`).
//   - Hard PTXAS/SASS invariants:
//       * 0 bytes spill stores, 0 bytes spill loads, 0 bytes stack frame / local memory
//       * <= 48 KiB (`49,152 B`) static SMEM per CTA, 0 B dynamic SMEM across all kernels
//       * Zero `L2::cache_hint` PTX -> zero `[R+UR]` SASS traps on CUDA 13.2
//   - Hard Semantic invariants:
//       * Dummy-row invariance (`row_to_slot[r] < 0` / `seq_slot_id[q] < 0` / `emit_slot_id[e] < 0`
//         never reads `d_slot_ptrs[slot]`, `d_block_tables[slot * ...]`, `pool_base`, or `out_tokens`)
//       * Runtime-parameterized dimensions (`H`, `Hk`, `Hv`, `Hq`, `Hkv`, `idx_budget`, `q_scale`)
//         supporting BOTH 125B (`GQA=12`, 384-thread QSA) AND mini (`GQA=2`, 64-thread QSA)!
//       * K4V4-only QSA, time-major `[3, C_qkv]` BF16 GDN conv state, FP16 `[4*H, 9]` PLE conv state,
//         interleaved FP16 `qg_raw`, pre-folded `1+w` norms (`ADD_ONE=false`), FP16-rounded 4-tok
//         indexer mean K, exact range-reduced IMRoPE(64), Philox4x32-10 Gumbel-max sampler parity,
//         and Solo->Paged K4V4 migration with inline FP16 rolling tail quantization.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include "yarn_rope_table.cuh"

namespace optc::kernels::fn_batch {

// ============================================================================
// Compile-Time Constants & Contract POD Descriptors (ABI-checked in .cu)
// ============================================================================
static constexpr int   kFnBatchMaxSlots           = 64;
static constexpr int   kFnBatchMaxSubTensors      = 4;
static constexpr int   kFnBatchMaxTokBudget       = 2048;
static constexpr int   kFnBatchKvPageTokens       = 512;
static constexpr int   kFnBatchIdxBlockTokens     = 4;
static constexpr int   kFnBatchIdxBlocksPerPage   = 128;
static constexpr int   kFnBatchIdxBudgetBlocksMax = 512;
static constexpr int   kFnBatchIdxSlotCapMax      = 513;
static constexpr int   kFnBatchIdxScoreTileRows   = 64;
static constexpr int   kFnBatchGraphPenEntriesCap = 65536;
static constexpr int   kFnBatchSamplerStage1Blks  = 64;
static constexpr int   kFnBatchSamplerMaxTopK     = 64;
static constexpr int   kFnBatchPleConvStateLen    = 9;
static constexpr int   kFnBatchPleConvDilation    = 3;
static constexpr int   kFnBatchIdxKRawRows        = 3;
static constexpr int   kFnBatchSpecMaxTokens      = 32;
static constexpr int   kFnBatchMaxQsaLayers       = 16;
static constexpr float kFnBatchGdnDefaultQScale   = 0.08838834764831845f;
static constexpr int   kFnBatchNumBuckets         = 11;
static constexpr int   kFnBatchBuckets[kFnBatchNumBuckets] = {
    1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64
};

// ABI-identical mirror of `optc::PagedKvDeviceView` (`include/optc/paged_kv_pool.hpp`).
struct FlashNextBatchQsaKvDesc {
    uint8_t* pool_base          = nullptr;
    int32_t* d_block_tables     = nullptr;
    int32_t  bt_stride          = 0;
    int32_t  max_slots          = 0;
    int32_t  num_layers         = 0;
    int32_t  page_tokens        = kFnBatchKvPageTokens;
    int32_t  num_sub_tensors    = 0;
    uint64_t page_stride_bytes  = 0;
    uint64_t layer_stride_bytes = 0;
    uint64_t sub_offsets[kFnBatchMaxSubTensors] = {0, 0, 0, 0};
    uint64_t sub_bytes[kFnBatchMaxSubTensors]   = {0, 0, 0, 0};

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

struct FlashNextBatchStateSlabDesc {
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
    int32_t      max_slots             = kFnBatchMaxSlots;
    int32_t      s_fp16                = 0;

    __device__ __forceinline__ float* gdn_s_ptr(int32_t slot_id, int32_t gdn_layer_idx) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot_id]);
        return reinterpret_cast<float*>(
            base + off_gdn_S + static_cast<size_t>(gdn_layer_idx) * gdn_s_layer_bytes);
    }

    __device__ __forceinline__ __half* gdn_s_ptr_f16(int32_t slot_id, int32_t gdn_layer_idx) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot_id]);
        return reinterpret_cast<__half*>(
            base + off_gdn_S + static_cast<size_t>(gdn_layer_idx) * gdn_s_layer_bytes);
    }

    __device__ __forceinline__ __nv_bfloat16* gdn_conv_ptr(int32_t slot_id, int32_t gdn_layer_idx) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot_id]);
        return reinterpret_cast<__nv_bfloat16*>(
            base + off_gdn_conv + static_cast<size_t>(gdn_layer_idx) * gdn_conv_layer_bytes);
    }

    __device__ __forceinline__ __half* ple_conv_ptr(int32_t slot_id) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot_id]);
        return reinterpret_cast<__half*>(base + off_ple_conv);
    }

    __device__ __forceinline__ float* idx_k_raw_ptr(int32_t slot_id, int32_t qsa_layer_idx) const noexcept {
        uint8_t* base = static_cast<uint8_t*>(d_slot_ptrs[slot_id]);
        return reinterpret_cast<float*>(
            base + off_idx_k_raw + static_cast<size_t>(qsa_layer_idx) * idx_k_raw_layer_bytes);
    }
};

struct FlashNextBatchSampleParamsDevice {
    float    temperature        = 0.0f;
    float    top_p              = 1.0f;
    float    min_p              = 0.0f;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    float    repetition_penalty = 1.0f;
    int32_t  top_k              = 1;
    int32_t  pos                = 0;
    uint64_t seed               = 0x517CC1B727220A95ULL;
};

struct FlashNextSparsePenaltyEntry {
    int32_t token_id = -1;
    int32_t count    = 0;
};

struct FlashNextBatchSparsePenalties {
    const FlashNextSparsePenaltyEntry* entries     = nullptr;
    const int32_t*                     row_offsets = nullptr;
    const int32_t*                     use_pen     = nullptr;
};

struct FlashNextSoloQsaLayerSrc {
    const uint8_t* kv_k4v4      = nullptr;
    const float*   kv_sc        = nullptr;
    const int32_t* idx_k_i8     = nullptr;
    const float*   idx_k_sc     = nullptr;
    const float*   idx_k_raw    = nullptr;
    const __half*  k4_k_tail    = nullptr;
    const __half*  k4_v_tail    = nullptr;
    const int32_t* k4_tail_pids = nullptr;
};

struct FlashNextBatchIdxCommitDesc {
    int32_t      n_qsa_layers                       = 0;
    const float* k_norm_w[kFnBatchMaxQsaLayers]     = {};
};

// ============================================================================
// Internal Device & Host Helpers (Zero Spills, Zero Local Memory)
// ============================================================================
namespace detail {

static constexpr size_t kAlignBytes  = 256ULL;
static constexpr int    kQsaHeadDim  = 256;
static constexpr int    kQsaNRot     = 64;
static constexpr int    kIdxHeadDim  = 128;
static constexpr float  kInvSqrt128  = 0.08838834764831845f;
static constexpr int    kTopkHiBits  = 9;
static constexpr int    kTopkLoBits  = 7;
static constexpr int    kTopkHiBins  = 1 << kTopkHiBits; // 512
static constexpr int    kTopkLoBins  = 1 << kTopkLoBits; // 128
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

// Exact FP64 `1e7^(-2*p/64)` table + [-pi, +pi] range reduction matching solo `flash_next_ops.cuh`
__device__ __forceinline__ double inv_freq_nrot64_f64(int p, float rope_theta) {
    if (optc::kernels::yarn_rope::c_yarn_rope.active != 0) {
        return optc::kernels::yarn_rope::c_yarn_rope.inv_freq[p];
    }
    if (rope_theta == 10000000.0f) {
        static constexpr double kInvFreq1e7[32] = {
            1.00000000000000000e+00, 6.04296390238132830e-01, 3.65174127254837705e-01, 2.20673406908458980e-01,
            1.33352143216332402e-01, 8.05842187761481924e-02, 4.86967525165863078e-02, 2.94272717620928179e-02,
            1.77827941003892282e-02, 1.07460782832131747e-02, 6.49381631576211270e-03, 3.92418975848453602e-03,
            2.37137370566165519e-03, 1.43301257023696269e-03, 8.65964323360065341e-04, 5.23299114681494649e-04,
            3.16227766016837933e-04, 1.91095297497044075e-04, 1.15478198468945826e-04, 6.97830584859866468e-05,
            4.21696503428582242e-05, 2.54829674797934643e-05, 1.53992652605949202e-05, 9.30572040929699015e-06,
            5.62341325190349080e-06, 3.39820832894255926e-06, 2.05352502645714611e-06, 1.24093776075171950e-06,
            7.49894209332455827e-07, 4.53158363760081741e-07, 2.73841963426436120e-07, 1.65481709994318144e-07
        };
        return kInvFreq1e7[p];
    }
    return exp(-log(static_cast<double>(rope_theta)) * (static_cast<double>(2 * p) / static_cast<double>(kQsaNRot)));
}

__device__ __forceinline__ void rope_sincos_f32(double pos_d, double inv_freq, float& sv, float& cv) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647692;
    const double turns = pos_d * inv_freq * kInvTwoPi;
    const float  ang   = static_cast<float>((turns - rint(turns)) * kTwoPi);
    __sincosf(ang, &sv, &cv);
    if (optc::kernels::yarn_rope::c_yarn_rope.active != 0) {
        const float sc = optc::kernels::yarn_rope::c_yarn_rope.attn_scale;
        sv *= sc;
        cv *= sc;
    }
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

__device__ __forceinline__ int8_t f32_to_i8_sat(float x) {
    return static_cast<int8_t>(__float2int_rn(fminf(fmaxf(x, -127.0f), 127.0f)));
}

__device__ __forceinline__ int32_t pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return static_cast<int32_t>(static_cast<uint8_t>(a))
         | (static_cast<int32_t>(static_cast<uint8_t>(b)) << 8)
         | (static_cast<int32_t>(static_cast<uint8_t>(c)) << 16)
         | (static_cast<int32_t>(static_cast<uint8_t>(d)) << 24);
}

// LDG.256 helpers for sm_120a (ZERO L2::cache_hint -> ZERO [R+UR] SASS!)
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

// Warp-level FP16-rounded 4-tok Indexer K packer (32 lanes x 4 dims = 128, ZERO SMEM, pre-folded k_norm_w!)
__device__ __forceinline__ void idx_norm_rope_quant_warp_128(
    float (&v)[4],
    const float* __restrict__ k_norm_w,
    int p0,
    float rope_theta,
    float eps,
    int lane,
    int32_t& out_packed,
    float& out_sc
) {
    // Round 4-token mean through FP16 matching solo `fn_idx_pool_dev_pos_kernel` & `qsa_compact_tree_all_layers`!
    v[0] = __half2float(__float2half_rn(v[0]));
    v[1] = __half2float(__float2half_rn(v[1]));
    v[2] = __half2float(__float2half_rn(v[2]));
    v[3] = __half2float(__float2half_rn(v[3]));

    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(kIdxHeadDim)) + eps);

    const float4 gw = __ldg(reinterpret_cast<const float4*>(k_norm_w + lane * 4));
    v[0] *= inv_rms * gw.x;
    v[1] *= inv_rms * gw.y;
    v[2] *= inv_rms * gw.z;
    v[3] *= inv_rms * gw.w;

    const bool   is_lo     = (lane < 8);
    const int    pair_base = (lane & 7) * 4;
    const double pos_d     = static_cast<double>(p0);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float partner = __shfl_xor_sync(0xffffffffu, v[i], 8);
        if (lane < 16) {
            const double inv_f = inv_freq_nrot64_f64(pair_base + i, rope_theta);
            float sv, cv;
            rope_sincos_f32(pos_d, inv_f, sv, cv);
            v[i] = is_lo ? fmaf(v[i], cv, -partner * sv) : fmaf(v[i], cv, partner * sv);
        }
    }

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc     = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    const float inv_sc = 1.0f / sc;

    out_packed = pack_i8x4(
        f32_to_i8_sat(v[0] * inv_sc), f32_to_i8_sat(v[1] * inv_sc),
        f32_to_i8_sat(v[2] * inv_sc), f32_to_i8_sat(v[3] * inv_sc));
    out_sc = sc;
}

__device__ __forceinline__ void idx_pack_mean_to_paged_warp_128(
    float (&v)[4],
    const float* __restrict__ k_norm_w,
    const FlashNextBatchQsaKvDesc& kv_desc,
    int qsa_layer_idx,
    int32_t slot,
    int blk,
    float rope_theta,
    float eps,
    int lane
) {
    int32_t packed = 0;
    float   sc     = 1e-8f;
    idx_norm_rope_quant_warp_128(v, k_norm_w, blk << 2, rope_theta, eps, lane, packed, sc);

    const int32_t phys_page = kv_desc.lookup_page(slot, blk >> 7);
    if (phys_page < 0) return;
    const int blk_in_page = blk & 127;
    int32_t* k_i8 = reinterpret_cast<int32_t*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 2));
    k_i8[static_cast<size_t>(blk_in_page) * 32 + lane] = packed;
    if (lane == 0) {
        float* k_sc = reinterpret_cast<float*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 3));
        k_sc[blk_in_page] = sc;
    }
}

// QSA K4V4 Epilogue: Inverse H256 + Optional Sigmoid Gate (BF16 contiguous or FP16 interleaved qg_raw) -> BF16 Y
__device__ __forceinline__ void qsa_k4v4_epilogue_warp(
    float (&o8)[8],
    float inv_l,
    const __nv_bfloat16* __restrict__ gate,
    const __half*        __restrict__ qg_raw_interleaved,
    __nv_bfloat16*       __restrict__ Y,
    int r, int hq, int Hq, int lane
) {
    wht256_warp_8(o8, lane, inv_l);
    const size_t y_off = (static_cast<size_t>(r) * Hq + hq) * kQsaHeadDim + lane * 8;
    if (gate != nullptr) {
        const uint4 graw = __ldg(reinterpret_cast<const uint4*>(gate + y_off));
        const auto* gv   = reinterpret_cast<const __nv_bfloat162*>(&graw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gf = __bfloat1622float2(gv[p]);
            o8[p * 2 + 0] *= (1.0f / (1.0f + __expf(-gf.x)));
            o8[p * 2 + 1] *= (1.0f / (1.0f + __expf(-gf.y)));
        }
    } else if (qg_raw_interleaved != nullptr) {
        const size_t g_off = ((static_cast<size_t>(r) * Hq + hq) * 2ULL + 1ULL) * kQsaHeadDim + lane * 8;
        const uint4 graw = __ldg(reinterpret_cast<const uint4*>(qg_raw_interleaved + g_off));
        const auto* gh   = reinterpret_cast<const __half2*>(&graw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gf = __half22float2(gh[p]);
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

// Exact FP16 sortable key conversions for radix Top-K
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

// Exact Philox4x32-10 Gumbel-max RNG matching solo `fn_sample_topk_kernel`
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
// Group A — Kernels 1 & 2: Batched Layer-1 PLE Dilated Conv1d (`dilation=3, k=4`)
// ============================================================================

// Kernel 1: PLE Dilated Conv1d Decode (`B <= 64`, CUDA-Graph safe, 0 B SMEM, 0 B spills, dummy-row invariant)
static __global__ __launch_bounds__(256, 4)
void fn_batch_ple_dilated_conv_decode_kernel(
    const float*                __restrict__ gated,         // [B, C] FP32
    const __half*               __restrict__ normed,        // [B, C] FP16
    FlashNextBatchStateSlabDesc              slab,
    const __half*               __restrict__ conv_w,        // [C, 4] FP16
    __nv_bfloat16*              __restrict__ X_hc4,         // [B, C] BF16 in-place
    const int32_t*              __restrict__ d_row_to_slot, // [B]
    int B, int C
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (c >= C || r >= B) return;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const uint2  wraw = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c) * 4));
    const auto*  wh   = reinterpret_cast<const __half2*>(&wraw);
    const float2 w01  = __half22float2(wh[0]);
    const float2 w23  = __half22float2(wh[1]);

    __half* st = slab.ple_conv_ptr(slot) + static_cast<size_t>(c) * kFnBatchPleConvStateLen;
    const __half s0 = st[0], s1 = st[1], s2 = st[2];
    const __half s3 = st[3], s4 = st[4], s5 = st[5];
    const __half s6 = st[6], s7 = st[7], s8 = st[8];

    const size_t off  = static_cast<size_t>(r) * C + c;
    const __half x_h  = __ldg(normed + off);
    const float  x    = __half2float(x_h);
    const float  cv   = fmaf(w01.x, __half2float(s0),
                        fmaf(w01.y, __half2float(s3),
                        fmaf(w23.x, __half2float(s6), w23.y * x)));
    const float  sy   = cv / (1.0f + expf(-cv));
    X_hc4[off] = __float2bfloat16_rn((__bfloat162float(X_hc4[off]) + __ldg(gated + off)) + sy);

    st[0] = s1; st[1] = s2; st[2] = s3;
    st[3] = s4; st[4] = s5; st[5] = s6;
    st[6] = s7; st[7] = s8; st[8] = x_h;
}

inline void launch_fn_batch_ple_dilated_conv_decode(
    const float*                       gated,
    const __half*                      normed,
    const FlashNextBatchStateSlabDesc& slab,
    const __half*                      conv_w,
    __nv_bfloat16*                     X_hc4,
    const int32_t*                     d_row_to_slot,
    int B, int C,
    cudaStream_t stream = nullptr
) {
    if (B <= 0 || C <= 0) return;
    const dim3 grid(static_cast<unsigned>((C + 255) / 256), static_cast<unsigned>(B));
    fn_batch_ple_dilated_conv_decode_kernel<<<grid, 256, 0, stream>>>(
        gated, normed, slab, conv_w, X_hc4, d_row_to_slot, B, C);
}

// Kernel 2: PLE Dilated Conv1d Varlen Prefill / Read-Only Spec Verify (`n_seqs <= 64`, 0 B SMEM, 0 B spills)
static __global__ __launch_bounds__(256, 4)
void fn_batch_ple_dilated_conv_varlen_kernel(
    const float*                __restrict__ gated,
    const __half*               __restrict__ normed,
    FlashNextBatchStateSlabDesc              slab,
    const __half*               __restrict__ conv_w,
    __nv_bfloat16*              __restrict__ X_hc4,
    const int32_t*              __restrict__ d_seq_slot_id,
    const int32_t*              __restrict__ d_seq_row_start,
    int n_seqs, int C,
    int spec_read_only,
    __half*                     __restrict__ d_ple_normed_spec
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int q = static_cast<int>(blockIdx.y);
    if (c >= C || q >= n_seqs) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    if (t_beg >= t_end) return;

    const uint2  wraw = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c) * 4));
    const auto*  wh   = reinterpret_cast<const __half2*>(&wraw);
    const float2 w01  = __half22float2(wh[0]);
    const float2 w23  = __half22float2(wh[1]);

    __half* st = slab.ple_conv_ptr(slot) + static_cast<size_t>(c) * kFnBatchPleConvStateLen;
    float h0 = __half2float(st[0]), h1 = __half2float(st[1]), h2 = __half2float(st[2]);
    float h3 = __half2float(st[3]), h4 = __half2float(st[4]), h5 = __half2float(st[5]);
    float h6 = __half2float(st[6]), h7 = __half2float(st[7]), h8 = __half2float(st[8]);

    for (int t = t_beg; t < t_end; ++t) {
        const size_t off = static_cast<size_t>(t) * C + c;
        const __half x_h = __ldg(normed + off);
        if (spec_read_only != 0 && d_ple_normed_spec != nullptr) {
            d_ple_normed_spec[off] = x_h;
        }
        const float  x   = __half2float(x_h);
        const float  cv  = fmaf(w01.x, h0, fmaf(w01.y, h3, fmaf(w23.x, h6, w23.y * x)));
        const float  sy  = cv / (1.0f + expf(-cv));
        X_hc4[off] = __float2bfloat16_rn((__bfloat162float(X_hc4[off]) + __ldg(gated + off)) + sy);

        h0 = h1; h1 = h2; h2 = h3;
        h3 = h4; h4 = h5; h5 = h6;
        h6 = h7; h7 = h8; h8 = x;
    }

    if (spec_read_only == 0) {
        st[0] = __float2half_rn(h0); st[1] = __float2half_rn(h1); st[2] = __float2half_rn(h2);
        st[3] = __float2half_rn(h3); st[4] = __float2half_rn(h4); st[5] = __float2half_rn(h5);
        st[6] = __float2half_rn(h6); st[7] = __float2half_rn(h7); st[8] = __float2half_rn(h8);
    }
}

inline void launch_fn_batch_ple_dilated_conv_varlen(
    const float*                       gated,
    const __half*                      normed,
    const FlashNextBatchStateSlabDesc& slab,
    const __half*                      conv_w,
    __nv_bfloat16*                     X_hc4,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    int n_seqs, int C,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false,
    __half* d_ple_normed_spec = nullptr
) {
    if (n_seqs <= 0 || C <= 0) return;
    const dim3 grid(static_cast<unsigned>((C + 255) / 256), static_cast<unsigned>(n_seqs));
    fn_batch_ple_dilated_conv_varlen_kernel<<<grid, 256, 0, stream>>>(
        gated, normed, slab, conv_w, X_hc4, d_seq_slot_id, d_seq_row_start, n_seqs, C,
        spec_read_only ? 1 : 0, d_ple_normed_spec);
}

// Kernel 2b: PLE Dilated Conv1d Post-Verify Selective Commit (0 B SMEM, 0 B spills, 0 B checkpoint slab)
static __global__ __launch_bounds__(256, 4)
void fn_batch_ple_spec_commit_kernel(
    FlashNextBatchStateSlabDesc slab,
    const __half*  __restrict__ d_ple_normed_spec, // [T_verify <= 64, C] FP16
    const int32_t* __restrict__ d_seq_slot_id,     // [n_seqs]
    const int32_t* __restrict__ d_seq_row_start,   // [n_seqs + 1]
    const int32_t* __restrict__ d_seq_n_commit,    // [n_seqs]
    int n_seqs, int C
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int q = static_cast<int>(blockIdx.y);
    if (c >= C || q >= n_seqs) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    int a = __ldg(d_seq_n_commit + q);
    if (a <= 0 || t_beg >= t_end) return;
    const int max_a = t_end - t_beg;
    if (a > max_a) a = max_a;

    __half* st = slab.ple_conv_ptr(slot) + static_cast<size_t>(c) * kFnBatchPleConvStateLen;
    if (a >= kFnBatchPleConvStateLen) {
        const int src_beg = t_beg + a - kFnBatchPleConvStateLen;
        #pragma unroll
        for (int i = 0; i < kFnBatchPleConvStateLen; ++i) {
            st[i] = __ldg(d_ple_normed_spec + static_cast<size_t>(src_beg + i) * C + c);
        }
    } else {
        const int keep = kFnBatchPleConvStateLen - a;
        for (int i = 0; i < keep; ++i) {
            st[i] = st[i + a];
        }
        for (int j = 0; j < a; ++j) {
            st[keep + j] = __ldg(d_ple_normed_spec + static_cast<size_t>(t_beg + j) * C + c);
        }
    }
}

inline void launch_fn_batch_ple_spec_commit(
    const FlashNextBatchStateSlabDesc& slab,
    const __half*                      d_ple_normed_spec,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    const int32_t*                     d_seq_n_commit,
    int n_seqs, int C,
    cudaStream_t stream = nullptr
) {
    if (n_seqs <= 0 || C <= 0 || d_ple_normed_spec == nullptr) return;
    const dim3 grid(static_cast<unsigned>((C + 255) / 256), static_cast<unsigned>(n_seqs));
    fn_batch_ple_spec_commit_kernel<<<grid, 256, 0, stream>>>(
        slab, d_ple_normed_spec, d_seq_slot_id, d_seq_row_start, d_seq_n_commit, n_seqs, C);
}

// ============================================================================
// Group B — Kernels 3..6: Batched GDN Conv1d + SiLU + L2-Norm & Recurrence
// ============================================================================

// Kernel 3: Batched GDN Causal Conv1d(k=4) + SiLU + Q/K L2-Norm Decode (`B <= 64`, 16 B SMEM, 0 B spills)
// Separate FP16 `qkv_raw [B, C_qkv]`, time-major BF16 `conv_state [3, C_qkv]`, parameterized `q_scale`!
static __global__ __launch_bounds__(128, 6)
void fn_batch_gdn_conv_silu_l2norm_decode_kernel(
    const __half*               __restrict__ qkv_raw,       // [B, C_qkv] FP16
    FlashNextBatchStateSlabDesc              slab,
    int                                      gdn_layer_idx,
    const __nv_bfloat16*        __restrict__ conv_w,        // [C_qkv, 4] BF16
    __nv_bfloat16*              __restrict__ Q,             // [B, Hk, 128]
    __nv_bfloat16*              __restrict__ K,             // [B, Hk, 128]
    __nv_bfloat16*              __restrict__ V,             // [B, Hv, 128]
    const int32_t*              __restrict__ d_row_to_slot, // [B]
    int B, int Hk, int Hv, float q_scale, float eps
) {
    const int h = static_cast<int>(blockIdx.x); // 0 .. 2*Hk + Hv - 1
    const int r = static_cast<int>(blockIdx.y); // 0 .. B - 1
    const int d = static_cast<int>(threadIdx.x); // 0..127
    if (r >= B || h >= 2 * Hk + Hv) return;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int C_qkv = (2 * Hk + Hv) * 128;
    const int c     = h * 128 + d;

    const uint2  wraw = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c) * 4));
    const auto*  wb   = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    const float2 w01  = __bfloat1622float2(wb[0]);
    const float2 w23  = __bfloat1622float2(wb[1]);

    // Time-major `[3, C_qkv]` BF16 state matching solo Flash-Next `d_gdn_conv_all_`!
    __nv_bfloat16* cs_base = slab.gdn_conv_ptr(slot, gdn_layer_idx);
    const __nv_bfloat16 s0_bf = __ldg(cs_base + static_cast<size_t>(0) * C_qkv + c);
    const __nv_bfloat16 s1_bf = __ldg(cs_base + static_cast<size_t>(1) * C_qkv + c);
    const __nv_bfloat16 s2_bf = __ldg(cs_base + static_cast<size_t>(2) * C_qkv + c);

    const float x = __half2float(__ldg(qkv_raw + static_cast<size_t>(r) * C_qkv + c));
    const float cv = fmaf(w01.x, __bfloat162float(s0_bf),
                     fmaf(w01.y, __bfloat162float(s1_bf),
                     fmaf(w23.x, __bfloat162float(s2_bf), w23.y * x)));
    const __nv_bfloat16 sy_bf = __float2bfloat16_rn(cv / (1.0f + expf(-cv)));

    cs_base[static_cast<size_t>(0) * C_qkv + c] = s1_bf;
    cs_base[static_cast<size_t>(1) * C_qkv + c] = s2_bf;
    cs_base[static_cast<size_t>(2) * C_qkv + c] = __float2bfloat16_rn(x);

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        V[(static_cast<size_t>(r) * Hv + hv) * 128 + d] = sy_bf;
        return;
    }

    const bool  is_q  = (h < Hk);
    const int   hk    = is_q ? h : (h - Hk);
    const float q_mul = is_q ? q_scale : 1.0f;
    const float v_bf  = __bfloat162float(sy_bf);

    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ alignas(16) float sm[4];

    float ss = v_bf * v_bf;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();

    const float4 w4  = *reinterpret_cast<const float4*>(&sm[0]);
    const float  sv  = (w4.x + w4.z) + (w4.y + w4.w);
    const float  inv = rsqrtf(sv + eps) * q_mul;
    __nv_bfloat16* dst = is_q ? Q : K;
    dst[(static_cast<size_t>(r) * Hk + hk) * 128 + d] = __float2bfloat16_rn(v_bf * inv);
}

inline void launch_fn_batch_gdn_conv_silu_l2norm_decode(
    const __half*                      qkv_raw,
    const FlashNextBatchStateSlabDesc& slab,
    int                                gdn_layer_idx,
    const __nv_bfloat16*               conv_w,
    __nv_bfloat16*                     Q,
    __nv_bfloat16*                     K,
    __nv_bfloat16*                     V,
    const int32_t*                     d_row_to_slot,
    int B, int Hk, int Hv,
    float q_scale = kFnBatchGdnDefaultQScale,
    float eps     = 1e-6f,
    cudaStream_t stream = nullptr
) {
    if (B <= 0 || Hk <= 0 || Hv <= 0) return;
    const dim3 grid(static_cast<unsigned>(2 * Hk + Hv), static_cast<unsigned>(B));
    fn_batch_gdn_conv_silu_l2norm_decode_kernel<<<grid, 128, 0, stream>>>(
        qkv_raw, slab, gdn_layer_idx, conv_w, Q, K, V, d_row_to_slot, B, Hk, Hv, q_scale, eps);
}

// Kernel 4: Batched GDN Causal Conv1d(k=4) + SiLU + Q/K L2-Norm Varlen Prefill / Read-Only Verify (16 B SMEM, 0 B spills)
static __global__ __launch_bounds__(128, 6)
void fn_batch_gdn_conv_silu_l2norm_varlen_kernel(
    const __half*               __restrict__ qkv_raw,
    FlashNextBatchStateSlabDesc              slab,
    int                                      gdn_layer_idx,
    const __nv_bfloat16*        __restrict__ conv_w,
    __nv_bfloat16*              __restrict__ Q,
    __nv_bfloat16*              __restrict__ K,
    __nv_bfloat16*              __restrict__ V,
    const int32_t*              __restrict__ d_seq_slot_id,
    const int32_t*              __restrict__ d_seq_row_start,
    int n_seqs, int Hk, int Hv, float q_scale, float eps,
    int spec_read_only,
    __nv_bfloat16*              __restrict__ d_gdn_raw_spec_layer
) {
    const int h = static_cast<int>(blockIdx.x);
    const int q = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..127
    if (q >= n_seqs || h >= 2 * Hk + Hv) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    if (t_beg >= t_end) return;

    const int C_qkv = (2 * Hk + Hv) * 128;
    const int c     = h * 128 + d;

    const uint2  wraw = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c) * 4));
    const auto*  wb   = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    const float2 w01  = __bfloat1622float2(wb[0]);
    const float2 w23  = __bfloat1622float2(wb[1]);

    // Time-major `[3, C_qkv]` BF16 state
    __nv_bfloat16* cs_base = slab.gdn_conv_ptr(slot, gdn_layer_idx);
    float s0 = __bfloat162float(__ldg(cs_base + static_cast<size_t>(0) * C_qkv + c));
    float s1 = __bfloat162float(__ldg(cs_base + static_cast<size_t>(1) * C_qkv + c));
    float s2 = __bfloat162float(__ldg(cs_base + static_cast<size_t>(2) * C_qkv + c));

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        for (int t = t_beg; t < t_end; ++t) {
            const float x  = __half2float(__ldg(qkv_raw + static_cast<size_t>(t) * C_qkv + c));
            const float cv = fmaf(w01.x, s0, fmaf(w01.y, s1, fmaf(w23.x, s2, w23.y * x)));
            V[(static_cast<size_t>(t) * Hv + hv) * 128 + d] = __float2bfloat16_rn(cv / (1.0f + expf(-cv)));
            if (spec_read_only != 0) {
                const __nv_bfloat16 x_bf = __float2bfloat16_rn(x);
                if (d_gdn_raw_spec_layer != nullptr) {
                    d_gdn_raw_spec_layer[static_cast<size_t>(t) * C_qkv + c] = x_bf;
                }
                s0 = s1; s1 = s2; s2 = __bfloat162float(x_bf);
            } else {
                s0 = s1; s1 = s2; s2 = x;
            }
        }
        if (spec_read_only == 0) {
            cs_base[static_cast<size_t>(0) * C_qkv + c] = __float2bfloat16_rn(s0);
            cs_base[static_cast<size_t>(1) * C_qkv + c] = __float2bfloat16_rn(s1);
            cs_base[static_cast<size_t>(2) * C_qkv + c] = __float2bfloat16_rn(s2);
        }
        return;
    }

    const bool  is_q  = (h < Hk);
    const int   hk    = is_q ? h : (h - Hk);
    const float q_mul = is_q ? q_scale : 1.0f;
    __nv_bfloat16* dst = is_q ? Q : K;

    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ alignas(16) float sm[4];

    for (int t = t_beg; t < t_end; ++t) {
        const float x    = __half2float(__ldg(qkv_raw + static_cast<size_t>(t) * C_qkv + c));
        const float cv   = fmaf(w01.x, s0, fmaf(w01.y, s1, fmaf(w23.x, s2, w23.y * x)));
        const float v_bf = __bfloat162float(__float2bfloat16_rn(cv / (1.0f + expf(-cv))));
        if (spec_read_only != 0) {
            const __nv_bfloat16 x_bf = __float2bfloat16_rn(x);
            if (d_gdn_raw_spec_layer != nullptr) {
                d_gdn_raw_spec_layer[static_cast<size_t>(t) * C_qkv + c] = x_bf;
            }
            s0 = s1; s1 = s2; s2 = __bfloat162float(x_bf);
        } else {
            s0 = s1; s1 = s2; s2 = x;
        }

        float ss = v_bf * v_bf;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sm[warp] = ss;
        __syncthreads();

        const float4 w4  = *reinterpret_cast<const float4*>(&sm[0]);
        const float  sv  = (w4.x + w4.z) + (w4.y + w4.w);
        const float  inv = rsqrtf(sv + eps) * q_mul;
        dst[(static_cast<size_t>(t) * Hk + hk) * 128 + d] = __float2bfloat16_rn(v_bf * inv);
        __syncthreads();
    }

    if (spec_read_only == 0) {
        cs_base[static_cast<size_t>(0) * C_qkv + c] = __float2bfloat16_rn(s0);
        cs_base[static_cast<size_t>(1) * C_qkv + c] = __float2bfloat16_rn(s1);
        cs_base[static_cast<size_t>(2) * C_qkv + c] = __float2bfloat16_rn(s2);
    }
}

inline void launch_fn_batch_gdn_conv_silu_l2norm_varlen(
    const __half*                      qkv_raw,
    const FlashNextBatchStateSlabDesc& slab,
    int                                gdn_layer_idx,
    const __nv_bfloat16*               conv_w,
    __nv_bfloat16*                     Q,
    __nv_bfloat16*                     K,
    __nv_bfloat16*                     V,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    int n_seqs, int Hk, int Hv,
    float q_scale = kFnBatchGdnDefaultQScale,
    float eps     = 1e-6f,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false,
    __nv_bfloat16* d_gdn_raw_spec_layer = nullptr
) {
    if (n_seqs <= 0 || Hk <= 0 || Hv <= 0) return;
    const dim3 grid(static_cast<unsigned>(2 * Hk + Hv), static_cast<unsigned>(n_seqs));
    fn_batch_gdn_conv_silu_l2norm_varlen_kernel<<<grid, 128, 0, stream>>>(
        qkv_raw, slab, gdn_layer_idx, conv_w, Q, K, V, d_seq_slot_id, d_seq_row_start,
        n_seqs, Hk, Hv, q_scale, eps, spec_read_only ? 1 : 0, d_gdn_raw_spec_layer);
}

__device__ __forceinline__ void fn_gdn_load_s64_f16(const __half* p, float s_reg[64]) {
    const uint4* p4 = reinterpret_cast<const uint4*>(p);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint4 raw = p4[i];
        const auto* h2 = reinterpret_cast<const __half2*>(&raw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            s_reg[i * 8 + j * 2 + 0] = f.x;
            s_reg[i * 8 + j * 2 + 1] = f.y;
        }
    }
}

__device__ __forceinline__ void fn_gdn_store_s64_f16(__half* p, const float s_reg[64]) {
    auto clamp_f16 = [](float x) -> float { return isnan(x) ? x : fminf(fmaxf(x, -65504.0f), 65504.0f); };
    uint4* p4 = reinterpret_cast<uint4*>(p);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint4 out;
        auto* h2 = reinterpret_cast<__half2*>(&out);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            h2[j] = __floats2half2_rn(
                clamp_f16(s_reg[i * 8 + j * 2 + 0]),
                clamp_f16(s_reg[i * 8 + j * 2 + 1]));
        }
        p4[i] = out;
    }
}

static __global__ __launch_bounds__(256, 4)
void fn_batch_convert_solo_gdn_s_to_fp16_kernel(
    const uint8_t* __restrict__ solo_base,
    size_t                      solo_s_layer_bytes,
    uint8_t*       __restrict__ dst_base,
    size_t                      dst_s_layer_bytes,
    size_t                      n_vec8_per_layer,
    int                         n_gdn_layers
) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= n_gdn_layers) return;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + static_cast<size_t>(threadIdx.x);
    if (idx >= n_vec8_per_layer) return;
    const float* src = reinterpret_cast<const float*>(solo_base + static_cast<size_t>(g) * solo_s_layer_bytes);
    __half*      dst = reinterpret_cast<__half*>(dst_base + static_cast<size_t>(g) * dst_s_layer_bytes);
    const float4 v0 = *reinterpret_cast<const float4*>(src + idx * 8ULL + 0ULL);
    const float4 v1 = *reinterpret_cast<const float4*>(src + idx * 8ULL + 4ULL);
    auto clamp_f16 = [](float x) -> float { return isnan(x) ? x : fminf(fmaxf(x, -65504.0f), 65504.0f); };
    uint4 out;
    auto* h2 = reinterpret_cast<__half2*>(&out);
    h2[0] = __floats2half2_rn(clamp_f16(v0.x), clamp_f16(v0.y));
    h2[1] = __floats2half2_rn(clamp_f16(v0.z), clamp_f16(v0.w));
    h2[2] = __floats2half2_rn(clamp_f16(v1.x), clamp_f16(v1.y));
    h2[3] = __floats2half2_rn(clamp_f16(v1.z), clamp_f16(v1.w));
    *reinterpret_cast<uint4*>(dst + idx * 8ULL) = out;
}

inline void launch_fn_batch_convert_solo_gdn_s_to_fp16(
    const uint8_t* solo_base,
    size_t         solo_s_layer_bytes,
    uint8_t*       dst_base,
    size_t         dst_s_layer_bytes,
    int            Hv,
    int            n_gdn_layers,
    cudaStream_t   stream = nullptr
) {
    if (solo_base == nullptr || dst_base == nullptr || Hv <= 0 || n_gdn_layers <= 0) return;
    const size_t n_vec8 = (static_cast<size_t>(Hv) * 128ULL * 128ULL) / 8ULL;
    const unsigned blocks = static_cast<unsigned>((n_vec8 + 255ULL) / 256ULL);
    fn_batch_convert_solo_gdn_s_to_fp16_kernel<<<dim3(blocks, static_cast<unsigned>(n_gdn_layers)), 256, 0, stream>>>(
        solo_base, solo_s_layer_bytes, dst_base, dst_s_layer_bytes, n_vec8, n_gdn_layers);
}

// Kernel 5: Batched GDN Delta-Rule Decode Step + Plain-Weight RMSNorm + Sigmoid Gate (FP16 Z/Y, NO WHT-64, 0 B spills)
template <bool S_FP16 = false>
static __global__ __launch_bounds__(256, 1)
void fn_batch_gdn_decode_step_kernel(
    FlashNextBatchStateSlabDesc              slab,
    int                                      gdn_layer_idx,
    const __nv_bfloat16*        __restrict__ Q,
    const __nv_bfloat16*        __restrict__ K,
    const __nv_bfloat16*        __restrict__ V,
    const __half*               __restrict__ Z_in,
    const float*                __restrict__ decay,
    const float*                __restrict__ beta,
    const float*                __restrict__ norm_w, // [128] plain w (NO +1)
    __half*                     __restrict__ Y_out,
    const int32_t*              __restrict__ d_row_to_slot,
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
            Y_out[(static_cast<size_t>(b) * Hv + hv) * D + tid] = __float2half_rn(0.0f);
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

    if (tid < D) {
        sh_q[tid] = __bfloat162float(__ldg(Q + (static_cast<size_t>(b) * Hk + hk) * D + tid));
        sh_k[tid] = __bfloat162float(__ldg(K + (static_cast<size_t>(b) * Hk + hk) * D + tid));
    }

    const size_t s_elem_off = (static_cast<size_t>(hv) * D + r) * D + c0;
    float s_reg[D / 2];
    if constexpr (S_FP16) {
        fn_gdn_load_s64_f16(slab.gdn_s_ptr_f16(slot, gdn_layer_idx) + s_elem_off, s_reg);
    } else {
        const float4* s_ptr4 = reinterpret_cast<const float4*>(slab.gdn_s_ptr(slot, gdn_layer_idx) + s_elem_off);
        #pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            const float4 v4 = s_ptr4[i];
            s_reg[i * 4 + 0] = v4.x;
            s_reg[i * 4 + 1] = v4.y;
            s_reg[i * 4 + 2] = v4.z;
            s_reg[i * 4 + 3] = v4.w;
        }
    }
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

    if constexpr (S_FP16) {
        fn_gdn_store_s64_f16(slab.gdn_s_ptr_f16(slot, gdn_layer_idx) + s_elem_off, s_reg);
    } else {
        float4* s_ptr4 = reinterpret_cast<float4*>(slab.gdn_s_ptr(slot, gdn_layer_idx) + s_elem_off);
        #pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            s_ptr4[i] = make_float4(s_reg[i * 4 + 0], s_reg[i * 4 + 1], s_reg[i * 4 + 2], s_reg[i * 4 + 3]);
        }
    }

    float ss = (hlf == 0) ? (y_r * y_r) : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sh_norm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float sum = (tid < 8) ? sh_norm[tid] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (tid == 0) sh_norm[0] = rsqrtf(sum * (1.0f / static_cast<float>(D)) + eps);
    }
    __syncthreads();

    if (hlf == 0) {
        const float g_w   = __ldg(norm_w + r);
        const float z_r   = __half2float(__ldg(Z_in + (static_cast<size_t>(b) * Hv + hv) * D + r));
        const float sig_z = 1.0f / (1.0f + __expf(-z_r));
        const float out_r = (y_r * sh_norm[0] * g_w) * sig_z;
        Y_out[(static_cast<size_t>(b) * Hv + hv) * D + r] = __float2half_rn(out_r);
    }
}

inline void launch_fn_batch_gdn_decode_step(
    const FlashNextBatchStateSlabDesc& slab,
    int                                gdn_layer_idx,
    const __nv_bfloat16*               Q,
    const __nv_bfloat16*               K,
    const __nv_bfloat16*               V,
    const __half*                      Z_in,
    const float*                       decay,
    const float*                       beta,
    const float*                       norm_w,
    __half*                            Y_out,
    const int32_t*                     d_row_to_slot,
    int B, int Hk, int Hv,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr
) {
    if (B <= 0 || Hk <= 0 || Hv <= 0) return;
    const dim3 grid(static_cast<unsigned>(Hv), static_cast<unsigned>(B));
    if (slab.s_fp16 != 0) {
        fn_batch_gdn_decode_step_kernel<true><<<grid, 256, 0, stream>>>(
            slab, gdn_layer_idx, Q, K, V, Z_in, decay, beta, norm_w, Y_out, d_row_to_slot, B, Hk, Hv, eps);
    } else {
        fn_batch_gdn_decode_step_kernel<false><<<grid, 256, 0, stream>>>(
            slab, gdn_layer_idx, Q, K, V, Z_in, decay, beta, norm_w, Y_out, d_row_to_slot, B, Hk, Hv, eps);
    }
}

// Kernel 6: Batched GDN Varlen Prefill / Read-Only Verify Recurrence + Plain-Weight RMSNorm + Sigmoid Gate (0 B spills)
template <bool S_FP16 = false>
static __global__ __launch_bounds__(256, 1)
void fn_batch_gdn_varlen_prefill_kernel(
    FlashNextBatchStateSlabDesc              slab,
    int                                      gdn_layer_idx,
    const __nv_bfloat16*        __restrict__ Q,
    const __nv_bfloat16*        __restrict__ K,
    const __nv_bfloat16*        __restrict__ V,
    const __half*               __restrict__ Z_in,
    const float*                __restrict__ decay,
    const float*                __restrict__ beta,
    const float*                __restrict__ norm_w,
    __half*                     __restrict__ Y_out,
    const int32_t*              __restrict__ d_seq_slot_id,
    const int32_t*              __restrict__ d_seq_row_start,
    int n_seqs, int Hk, int Hv, float eps,
    int spec_read_only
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
                Y_out[(static_cast<size_t>(t) * Hv + hv) * D + tid] = __float2half_rn(0.0f);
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

    const size_t s_elem_off = (static_cast<size_t>(hv) * D + r) * D + c0;
    float s_reg[D / 2];
    if constexpr (S_FP16) {
        fn_gdn_load_s64_f16(slab.gdn_s_ptr_f16(slot, gdn_layer_idx) + s_elem_off, s_reg);
    } else {
        const float4* s_ptr4 = reinterpret_cast<const float4*>(slab.gdn_s_ptr(slot, gdn_layer_idx) + s_elem_off);
        #pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            const float4 v4 = s_ptr4[i];
            s_reg[i * 4 + 0] = v4.x;
            s_reg[i * 4 + 1] = v4.y;
            s_reg[i * 4 + 2] = v4.z;
            s_reg[i * 4 + 3] = v4.w;
        }
    }

    const float g_w = __ldg(norm_w + r);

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
            if (tid == 0) sh_norm[0] = rsqrtf(sum * (1.0f / static_cast<float>(D)) + eps);
        }
        __syncthreads();

        if (hlf == 0) {
            const float z_r   = __half2float(__ldg(Z_in + (static_cast<size_t>(t) * Hv + hv) * D + r));
            const float sig_z = 1.0f / (1.0f + __expf(-z_r));
            const float out_r = (y_r * sh_norm[0] * g_w) * sig_z;
            Y_out[(static_cast<size_t>(t) * Hv + hv) * D + r] = __float2half_rn(out_r);
        }
        if constexpr (S_FP16) {
            if (spec_read_only != 0 && t + 1 < t_end) {
                #pragma unroll
                for (int c = 0; c < 64; ++c) {
                    const float raw = s_reg[c];
                    const float cl  = isnan(raw) ? raw : fminf(fmaxf(raw, -65504.0f), 65504.0f);
                    s_reg[c] = __half2float(__float2half_rn(cl));
                }
            }
        }
        __syncthreads();
    }

    if (spec_read_only == 0) {
        if constexpr (S_FP16) {
            fn_gdn_store_s64_f16(slab.gdn_s_ptr_f16(slot, gdn_layer_idx) + s_elem_off, s_reg);
        } else {
            float4* s_ptr4 = reinterpret_cast<float4*>(slab.gdn_s_ptr(slot, gdn_layer_idx) + s_elem_off);
            #pragma unroll
            for (int i = 0; i < D / 8; ++i) {
                s_ptr4[i] = make_float4(s_reg[i * 4 + 0], s_reg[i * 4 + 1], s_reg[i * 4 + 2], s_reg[i * 4 + 3]);
            }
        }
    }
}

inline void launch_fn_batch_gdn_varlen_prefill(
    const FlashNextBatchStateSlabDesc& slab,
    int                                gdn_layer_idx,
    const __nv_bfloat16*               Q,
    const __nv_bfloat16*               K,
    const __nv_bfloat16*               V,
    const __half*                      Z_in,
    const float*                       decay,
    const float*                       beta,
    const float*                       norm_w,
    __half*                            Y_out,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    int n_seqs, int Hk, int Hv,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr,
    bool spec_read_only = false
) {
    if (n_seqs <= 0 || Hk <= 0 || Hv <= 0) return;
    const dim3 grid(static_cast<unsigned>(Hv), static_cast<unsigned>(n_seqs));
    if (slab.s_fp16 != 0) {
        fn_batch_gdn_varlen_prefill_kernel<true><<<grid, 256, 0, stream>>>(
            slab, gdn_layer_idx, Q, K, V, Z_in, decay, beta, norm_w, Y_out,
            d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps, spec_read_only ? 1 : 0);
    } else {
        fn_batch_gdn_varlen_prefill_kernel<false><<<grid, 256, 0, stream>>>(
            slab, gdn_layer_idx, Q, K, V, Z_in, decay, beta, norm_w, Y_out,
            d_seq_slot_id, d_seq_row_start, n_seqs, Hk, Hv, eps, spec_read_only ? 1 : 0);
    }
}

// Kernel 6b: Batched GDN State `S` Post-Verify Selective Commit (0 B SMEM, 0 B spills, 0 B checkpoint slab!)
template <bool S_FP16 = false>
static __global__ __launch_bounds__(256, 1)
void fn_batch_gdn_spec_commit_kernel(
    FlashNextBatchStateSlabDesc              slab,
    const __nv_bfloat16*        __restrict__ d_gdn_K_spec,    // [n_gdn_layers, spec_cap, Hk, 128]
    const __nv_bfloat16*        __restrict__ d_gdn_V_spec,    // [n_gdn_layers, spec_cap, Hv, 128]
    const float*                __restrict__ d_gdn_dec_spec,  // [n_gdn_layers, spec_cap, Hv]
    const float*                __restrict__ d_gdn_beta_spec, // [n_gdn_layers, spec_cap, Hv]
    const int32_t*              __restrict__ d_seq_slot_id,   // [n_seqs]
    const int32_t*              __restrict__ d_seq_row_start, // [n_seqs + 1]
    const int32_t*              __restrict__ d_seq_n_commit,  // [n_seqs]
    int n_seqs, int spec_cap, int n_gdn_layers, int Hk, int Hv
) {
    constexpr int D = 128;
    const int hv = static_cast<int>(blockIdx.x);
    const int g  = static_cast<int>(blockIdx.y);
    const int q  = static_cast<int>(blockIdx.z);
    if (hv >= Hv || g >= n_gdn_layers || q >= n_seqs) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    int a = __ldg(d_seq_n_commit + q);
    if (a <= 0 || t_beg >= t_end) return;
    if (a > (t_end - t_beg)) a = t_end - t_beg;
    const int t_lim = t_beg + a;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int hk  = hv / (Hv / Hk);
    const int r   = tid >> 1; // 0..127
    const int hlf = tid & 1;  // 0 or 1
    const int c0  = hlf * (D / 2);

    const size_t s_elem_off = (static_cast<size_t>(hv) * D + r) * D + c0;
    float s_reg[D / 2];
    if constexpr (S_FP16) {
        fn_gdn_load_s64_f16(slab.gdn_s_ptr_f16(slot, g) + s_elem_off, s_reg);
    } else {
        const float4* s_ptr4 = reinterpret_cast<const float4*>(slab.gdn_s_ptr(slot, g) + s_elem_off);
        #pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            const float4 v4 = s_ptr4[i];
            s_reg[i * 4 + 0] = v4.x;
            s_reg[i * 4 + 1] = v4.y;
            s_reg[i * 4 + 2] = v4.z;
            s_reg[i * 4 + 3] = v4.w;
        }
    }

    const __nv_bfloat16* K_layer    = d_gdn_K_spec    + static_cast<size_t>(g) * spec_cap * Hk * D;
    const __nv_bfloat16* V_layer    = d_gdn_V_spec    + static_cast<size_t>(g) * spec_cap * Hv * D;
    const float*         dec_layer  = d_gdn_dec_spec  + static_cast<size_t>(g) * spec_cap * Hv;
    const float*         beta_layer = d_gdn_beta_spec + static_cast<size_t>(g) * spec_cap * Hv;

    for (int t = t_beg; t < t_lim; ++t) {
        const float alpha = __expf(__ldg(dec_layer + static_cast<size_t>(t) * Hv + hv));
        const float bt    = __ldg(beta_layer + static_cast<size_t>(t) * Hv + hv);
        const float v_r   = __bfloat162float(__ldg(V_layer + (static_cast<size_t>(t) * Hv + hv) * D + r));
        const __nv_bfloat16* k_row = K_layer + (static_cast<size_t>(t) * Hk + hk) * D + c0;

        float pred_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint4 ku = __ldg(reinterpret_cast<const uint4*>(k_row + i * 8));
            const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 kf = __bfloat1622float2(kb[p]);
                const int ci = i * 8 + p * 2;
                const float s0 = s_reg[ci + 0] * alpha;
                const float s1 = s_reg[ci + 1] * alpha;
                s_reg[ci + 0] = s0;
                s_reg[ci + 1] = s1;
                pred_part = fmaf(s0, kf.x, pred_part);
                pred_part = fmaf(s1, kf.y, pred_part);
            }
        }
        const float pred_r  = pred_part + __shfl_xor_sync(0xffffffffu, pred_part, 1);
        const float delta_r = bt * (v_r - pred_r);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint4 ku = __ldg(reinterpret_cast<const uint4*>(k_row + i * 8));
            const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 kf = __bfloat1622float2(kb[p]);
                const int ci = i * 8 + p * 2;
                s_reg[ci + 0] = fmaf(delta_r, kf.x, s_reg[ci + 0]);
                s_reg[ci + 1] = fmaf(delta_r, kf.y, s_reg[ci + 1]);
            }
        }
        if constexpr (S_FP16) {
            if (t + 1 < t_end) {
                #pragma unroll
                for (int c = 0; c < 64; ++c) {
                    const float raw = s_reg[c];
                    const float cl  = isnan(raw) ? raw : fminf(fmaxf(raw, -65504.0f), 65504.0f);
                    s_reg[c] = __half2float(__float2half_rn(cl));
                }
            }
        }
    }

    if constexpr (S_FP16) {
        fn_gdn_store_s64_f16(slab.gdn_s_ptr_f16(slot, g) + s_elem_off, s_reg);
    } else {
        float4* s_ptr4 = reinterpret_cast<float4*>(slab.gdn_s_ptr(slot, g) + s_elem_off);
        #pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            s_ptr4[i] = make_float4(s_reg[i * 4 + 0], s_reg[i * 4 + 1], s_reg[i * 4 + 2], s_reg[i * 4 + 3]);
        }
    }
}

// Kernel 6c: Batched GDN Conv1d Time-Major `[3, C_qkv]` Selective Commit (0 B SMEM, 0 B spills)
static __global__ __launch_bounds__(256, 4)
void fn_batch_gdn_conv_spec_commit_kernel(
    FlashNextBatchStateSlabDesc              slab,
    const __nv_bfloat16*        __restrict__ d_gdn_raw_spec,  // [n_gdn_layers, spec_cap, C_qkv]
    const int32_t*              __restrict__ d_seq_slot_id,   // [n_seqs]
    const int32_t*              __restrict__ d_seq_row_start, // [n_seqs + 1]
    const int32_t*              __restrict__ d_seq_n_commit,  // [n_seqs]
    int n_seqs, int spec_cap, int n_gdn_layers, int C_qkv
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int q = static_cast<int>(blockIdx.z);
    if (c >= C_qkv || g >= n_gdn_layers || q >= n_seqs) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    int a = __ldg(d_seq_n_commit + q);
    if (a <= 0 || t_beg >= t_end) return;
    if (a > (t_end - t_beg)) a = t_end - t_beg;

    __nv_bfloat16*       cs_base  = slab.gdn_conv_ptr(slot, g);
    const __nv_bfloat16* raw_base = d_gdn_raw_spec + static_cast<size_t>(g) * spec_cap * C_qkv;
    const size_t C = static_cast<size_t>(C_qkv);

    if (a >= 3) {
        cs_base[0ULL * C + c] = __ldg(raw_base + static_cast<size_t>(t_beg + a - 3) * C + c);
        cs_base[1ULL * C + c] = __ldg(raw_base + static_cast<size_t>(t_beg + a - 2) * C + c);
        cs_base[2ULL * C + c] = __ldg(raw_base + static_cast<size_t>(t_beg + a - 1) * C + c);
    } else if (a == 2) {
        const __nv_bfloat16 old2 = __ldg(cs_base + 2ULL * C + c);
        cs_base[0ULL * C + c] = old2;
        cs_base[1ULL * C + c] = __ldg(raw_base + static_cast<size_t>(t_beg + 0) * C + c);
        cs_base[2ULL * C + c] = __ldg(raw_base + static_cast<size_t>(t_beg + 1) * C + c);
    } else {
        const __nv_bfloat16 old1 = __ldg(cs_base + 1ULL * C + c);
        const __nv_bfloat16 old2 = __ldg(cs_base + 2ULL * C + c);
        cs_base[0ULL * C + c] = old1;
        cs_base[1ULL * C + c] = old2;
        cs_base[2ULL * C + c] = __ldg(raw_base + static_cast<size_t>(t_beg + 0) * C + c);
    }
}

inline void launch_fn_batch_gdn_spec_commit(
    const FlashNextBatchStateSlabDesc& slab,
    const __nv_bfloat16*               d_gdn_K_spec,
    const __nv_bfloat16*               d_gdn_V_spec,
    const float*                       d_gdn_dec_spec,
    const float*                       d_gdn_beta_spec,
    const __nv_bfloat16*               d_gdn_raw_spec,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    const int32_t*                     d_seq_n_commit,
    int n_seqs, int spec_cap, int n_gdn_layers, int Hk, int Hv,
    cudaStream_t stream = nullptr
) {
    if (n_seqs <= 0 || n_gdn_layers <= 0 || Hk <= 0 || Hv <= 0) return;
    const dim3 grid_s(static_cast<unsigned>(Hv), static_cast<unsigned>(n_gdn_layers), static_cast<unsigned>(n_seqs));
    if (slab.s_fp16 != 0) {
        fn_batch_gdn_spec_commit_kernel<true><<<grid_s, 256, 0, stream>>>(
            slab, d_gdn_K_spec, d_gdn_V_spec, d_gdn_dec_spec, d_gdn_beta_spec,
            d_seq_slot_id, d_seq_row_start, d_seq_n_commit, n_seqs, spec_cap, n_gdn_layers, Hk, Hv);
    } else {
        fn_batch_gdn_spec_commit_kernel<false><<<grid_s, 256, 0, stream>>>(
            slab, d_gdn_K_spec, d_gdn_V_spec, d_gdn_dec_spec, d_gdn_beta_spec,
            d_seq_slot_id, d_seq_row_start, d_seq_n_commit, n_seqs, spec_cap, n_gdn_layers, Hk, Hv);
    }
    const int C_qkv = (2 * Hk + Hv) * 128;
    const dim3 grid_c(static_cast<unsigned>((C_qkv + 255) / 256), static_cast<unsigned>(n_gdn_layers), static_cast<unsigned>(n_seqs));
    fn_batch_gdn_conv_spec_commit_kernel<<<grid_c, 256, 0, stream>>>(
        slab, d_gdn_raw_spec, d_seq_slot_id, d_seq_row_start, d_seq_n_commit, n_seqs, spec_cap, n_gdn_layers, C_qkv);
}

// ============================================================================
// Group C — Kernels 7..15: QSA K4V4 Paged Scatter, Indexer & Attention
// ============================================================================

// Kernel 7: Unified QSA Interleaved FP16 QG Split + Pre-Folded QK-RMSNorm + Partial IMRoPE(64) + K4V4 Scatter
// 128 threads = 4 warps = 4 rows/CTA, 0 B SMEM, 0 B spills, dummy-row invariant!
static __global__ __launch_bounds__(128, 4)
void fn_batch_qsa_norm_rope_scatter_k4v4_kernel(
    const __half*           __restrict__ qg_raw,        // [n_rows, Hq, 2, 256] FP16 interleaved
    const __half*           __restrict__ k_raw,         // [n_rows, Hkv, 256] FP16
    const __half*           __restrict__ v_raw,         // [n_rows, Hkv, 256] FP16
    __nv_bfloat16*          __restrict__ Q_out,         // [n_rows, Hq, 256] BF16
    __nv_bfloat16*          __restrict__ gate_out,      // optional [n_rows, Hq, 256] BF16
    const float*            __restrict__ q_norm_w,      // [256] pre-folded 1+w
    const float*            __restrict__ k_norm_w,      // [256] pre-folded 1+w
    FlashNextBatchQsaKvDesc              kv_desc,
    int                                  qsa_layer_idx,
    const int32_t*          __restrict__ d_row_to_slot, // [n_rows]
    const int32_t*          __restrict__ d_row_pos,     // [n_rows]
    int n_rows, int Hq, int Hkv,
    float rope_theta, float eps
) {
    constexpr int D = detail::kQsaHeadDim; // 256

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

        const bool   is_lo     = (lane < 4);
        const int    pair_base = (lane & 3) * 8;
        const double pos_d     = static_cast<double>(pos);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float partner = __shfl_xor_sync(0xffffffffu, v[i], 4);
            if (lane < 8) {
                const double inv_f = detail::inv_freq_nrot64_f64(pair_base + i, rope_theta);
                float sv, cv;
                detail::rope_sincos_f32(pos_d, inv_f, sv, cv);
                v[i] = is_lo ? fmaf(v[i], cv, -partner * sv) : fmaf(v[i], cv, partner * sv);
            }
        }
    };

    if (is_q) {
        const size_t q_src_off = (static_cast<size_t>(r) * Hq + h_idx) * (2ULL * D) + d0;
        const uint4  q_raw_u4  = __ldg(reinterpret_cast<const uint4*>(qg_raw + q_src_off));
        const auto*  qh2       = reinterpret_cast<const __half2*>(&q_raw_u4);
        float qf[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __half22float2(qh2[p]);
            qf[p * 2 + 0] = f.x;
            qf[p * 2 + 1] = f.y;
        }
        if (gate_out != nullptr) {
            const uint4 g_raw_u4 = __ldg(reinterpret_cast<const uint4*>(qg_raw + q_src_off + D));
            const auto* gh2      = reinterpret_cast<const __half2*>(&g_raw_u4);
            uint4 g_out_u4;
            auto* gb2 = reinterpret_cast<__nv_bfloat162*>(&g_out_u4);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fg = __half22float2(gh2[p]);
                gb2[p] = __floats2bfloat162_rn(fg.x, fg.y);
            }
            *reinterpret_cast<uint4*>(gate_out + (static_cast<size_t>(r) * Hq + h_idx) * D + d0) = g_out_u4;
        }

        apply_rmsnorm_imrope(qf, q_norm_w);

        uint4 out_u4;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            ob[p] = __floats2bfloat162_rn(qf[p * 2 + 0], qf[p * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(Q_out + (static_cast<size_t>(r) * Hq + h_idx) * D + d0) = out_u4;
        return;
    }

    const int32_t phys_page = kv_desc.lookup_page(slot, pos >> 9);
    if (phys_page < 0) return;

    const size_t kv_off  = (static_cast<size_t>(r) * Hkv + h_idx) * D + d0;
    const uint4  k_u4    = __ldg(reinterpret_cast<const uint4*>(k_raw + kv_off));
    const uint4  v_u4    = __ldg(reinterpret_cast<const uint4*>(v_raw + kv_off));
    const auto*  kh2     = reinterpret_cast<const __half2*>(&k_u4);
    const auto*  vh2     = reinterpret_cast<const __half2*>(&v_u4);

    float kf[8], vf[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fk = __half22float2(kh2[p]);
        const float2 fv = __half22float2(vh2[p]);
        kf[p * 2 + 0] = fk.x; kf[p * 2 + 1] = fk.y;
        // Round V via BF16 to match solo `f16_to_bf16 + qsa_k4v4_tail_write_kv` bit-for-bit!
        const __nv_bfloat162 vb = __floats2bfloat162_rn(fv.x, fv.y);
        const float2 fvb = __bfloat1622float2(vb);
        vf[p * 2 + 0] = fvb.x; vf[p * 2 + 1] = fvb.y;
    }
    apply_rmsnorm_imrope(kf, k_norm_w);

    // Round K via BF16 to match solo `qsa_qk_norm_rope -> K_out BF16 -> qsa_k4v4_tail_write_kv`!
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const __nv_bfloat162 kb = __floats2bfloat162_rn(kf[p * 2 + 0], kf[p * 2 + 1]);
        const float2 fkb = __bfloat1622float2(kb);
        kf[p * 2 + 0] = fkb.x; kf[p * 2 + 1] = fkb.y;
    }

    detail::wht256_warp_8(kf, lane);
    detail::wht256_warp_8(vf, lane);

    const float    ksc   = detail::compute_k4v4_scale_warp_8(kf);
    const float    vsc   = detail::compute_k4v4_scale_warp_8(vf);
    const uint32_t k_pk  = detail::pack8_s4_interleaved(kf, 1.0f / ksc);
    const uint32_t v_pk  = detail::pack8_s4_interleaved(vf, 1.0f / vsc);

    const int    blk_in_page = (pos & 511) >> 2;
    const int    tok_in_blk  = pos & 3;
    const size_t blk_idx     = static_cast<size_t>(h_idx) * 128 + blk_in_page;
    uint32_t* blk_u32 = reinterpret_cast<uint32_t*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 0)) + blk_idx * 256;
    float*    sc_ptr  = reinterpret_cast<float*>(kv_desc.page_sub_ptr(phys_page, qsa_layer_idx, 1)) + blk_idx * 8;

    blk_u32[tok_in_blk * 32 + lane]       = k_pk;
    blk_u32[128 + tok_in_blk * 32 + lane] = v_pk;
    if (lane == 0) {
        sc_ptr[tok_in_blk]     = ksc;
        sc_ptr[4 + tok_in_blk] = vsc;
    }
}

inline void launch_fn_batch_qsa_norm_rope_scatter_k4v4(
    const __half*                  qg_raw,
    const __half*                  k_raw,
    const __half*                  v_raw,
    __nv_bfloat16*                 Q_out,
    __nv_bfloat16*                 gate_out,
    const float*                   q_norm_w,
    const float*                   k_norm_w,
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    int n_rows, int Hq, int Hkv,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr
) {
    if (n_rows <= 0 || Hq <= 0 || Hkv <= 0) return;
    const dim3 grid(static_cast<unsigned>((n_rows + 3) / 4), static_cast<unsigned>(Hq + Hkv));
    fn_batch_qsa_norm_rope_scatter_k4v4_kernel<<<grid, 128, 0, stream>>>(
        qg_raw, k_raw, v_raw, Q_out, gate_out, q_norm_w, k_norm_w,
        kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos, n_rows, Hq, Hkv, rope_theta, eps);
}

// Kernel 8: Batched QSA Indexer Q Pre-Folded RMSNorm + Partial IMRoPE(64) + INT8 Quant (1 warp/head, 0 B SMEM, 0 B spills)
// Folds `1/sqrt(128)` into `Q_sc` matching solo `indexer_q_norm_rope_quant_kernel`!
static __global__ __launch_bounds__(32)
void fn_batch_qsa_idx_q_norm_rope_kernel(
    const __half*  __restrict__ qk_raw,        // [n_rows, (H_idx + 1) * 128] FP16
    const float*   __restrict__ q_norm_w,      // [128] pre-folded 1+w
    const int32_t* __restrict__ d_row_to_slot, // [n_rows]
    const int32_t* __restrict__ d_row_pos,     // [n_rows]
    int32_t*       __restrict__ Q_i8x4,        // [n_rows, H_idx, 32]
    float*         __restrict__ Q_sc,          // [n_rows, H_idx]
    int n_rows, int H_idx,
    float rope_theta, float eps
) {
    constexpr int D_IDX = detail::kIdxHeadDim; // 128

    const int r    = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 (4 dims/lane)
    if (r >= n_rows || h >= H_idx) return;

    if (__ldg(d_row_to_slot + r) < 0) return;

    const int pos    = __ldg(d_row_pos + r);
    const int stride = (H_idx + 1) * D_IDX;
    const int d0     = lane * 4;

    const uint2  raw = __ldg(reinterpret_cast<const uint2*>(qk_raw + static_cast<size_t>(r) * stride + h * D_IDX + d0));
    const auto*  h2  = reinterpret_cast<const __half2*>(&raw);
    const float2 f0  = __half22float2(h2[0]);
    const float2 f1  = __half22float2(h2[1]);
    float v[4] = {f0.x, f0.y, f1.x, f1.y};

    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D_IDX)) + eps);

    const float4 gw = __ldg(reinterpret_cast<const float4*>(q_norm_w + d0));
    v[0] *= inv_rms * gw.x;
    v[1] *= inv_rms * gw.y;
    v[2] *= inv_rms * gw.z;
    v[3] *= inv_rms * gw.w;

    const bool   is_lo     = (lane < 8);
    const int    pair_base = (lane & 7) * 4;
    const double pos_d     = static_cast<double>(pos);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float partner = __shfl_xor_sync(0xffffffffu, v[i], 8);
        if (lane < 16) {
            const double inv_f = detail::inv_freq_nrot64_f64(pair_base + i, rope_theta);
            float sv, cv;
            detail::rope_sincos_f32(pos_d, inv_f, sv, cv);
            v[i] = is_lo ? fmaf(v[i], cv, -partner * sv) : fmaf(v[i], cv, partner * sv);
        }
    }

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc     = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    const float inv_sc = 1.0f / sc;

    const int32_t packed = detail::pack_i8x4(
        detail::f32_to_i8_sat(v[0] * inv_sc), detail::f32_to_i8_sat(v[1] * inv_sc),
        detail::f32_to_i8_sat(v[2] * inv_sc), detail::f32_to_i8_sat(v[3] * inv_sc));

    if (lane == 0) {
        Q_sc[static_cast<size_t>(r) * H_idx + h] = sc * detail::kInvSqrt128;
    }
    Q_i8x4[(static_cast<size_t>(r) * H_idx + h) * 32ULL + lane] = packed;
}

inline void launch_fn_batch_qsa_idx_q_norm_rope(
    const __half*  qk_raw,
    const float*   q_norm_w,
    const int32_t* d_row_to_slot,
    const int32_t* d_row_pos,
    int32_t*       Q_i8x4,
    float*         Q_sc,
    int n_rows, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr
) {
    (void)D_idx;
    if (n_rows <= 0 || H_idx <= 0) return;
    const dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(H_idx));
    fn_batch_qsa_idx_q_norm_rope_kernel<<<grid, 32, 0, stream>>>(
        qk_raw, q_norm_w, d_row_to_slot, d_row_pos, Q_i8x4, Q_sc, n_rows, H_idx, rope_theta, eps);
}

// Kernel 9: Batched QSA Indexer K Pack — Decode (`B <= 64`, 1 warp/row, 0 B SMEM, 0 B spills)
// Uses 3-row `idx_k_raw [3, 128]` FP32 in slot slab. Packs complete 4-tok block when `(pos & 3) == 3`!
static __global__ __launch_bounds__(32)
void fn_batch_qsa_idx_k_pack_decode_kernel(
    const __half*               __restrict__ qk_raw,
    const float*                __restrict__ k_norm_w,
    FlashNextBatchStateSlabDesc              slab,
    FlashNextBatchQsaKvDesc                  kv_desc,
    int                                      qsa_layer_idx,
    const int32_t*              __restrict__ d_row_to_slot,
    const int32_t*              __restrict__ d_row_pos,
    int B, int H_idx,
    float rope_theta, float eps
) {
    constexpr int D_IDX = detail::kIdxHeadDim; // 128
    const int r    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 (4 dims/lane)
    if (r >= B) return;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int pos    = __ldg(d_row_pos + r);
    const int rem    = pos & 3;
    const int blk    = pos >> 2;
    const int stride = (H_idx + 1) * D_IDX;
    const int d0     = lane * 4;

    const uint2  raw = __ldg(reinterpret_cast<const uint2*>(
        qk_raw + static_cast<size_t>(r) * stride + static_cast<size_t>(H_idx) * D_IDX + d0));
    const auto*  h2  = reinterpret_cast<const __half2*>(&raw);
    const float2 f0  = __half22float2(h2[0]);
    const float2 f1  = __half22float2(h2[1]);

    float* raw_ptr = slab.idx_k_raw_ptr(slot, qsa_layer_idx);
    if (rem < 3) {
        *reinterpret_cast<float4*>(raw_ptr + static_cast<size_t>(rem) * D_IDX + d0) =
            make_float4(f0.x, f0.y, f1.x, f1.y);
        return;
    }

    const float4 r0 = *reinterpret_cast<const float4*>(raw_ptr + static_cast<size_t>(0) * D_IDX + d0);
    const float4 r1 = *reinterpret_cast<const float4*>(raw_ptr + static_cast<size_t>(1) * D_IDX + d0);
    const float4 r2 = *reinterpret_cast<const float4*>(raw_ptr + static_cast<size_t>(2) * D_IDX + d0);

    float mean_v[4] = {
        (r0.x + r1.x + r2.x + f0.x) * 0.25f,
        (r0.y + r1.y + r2.y + f0.y) * 0.25f,
        (r0.z + r1.z + r2.z + f1.x) * 0.25f,
        (r0.w + r1.w + r2.w + f1.y) * 0.25f
    };

    detail::idx_pack_mean_to_paged_warp_128(
        mean_v, k_norm_w, kv_desc, qsa_layer_idx, slot, blk, rope_theta, eps, lane);
}

inline void launch_fn_batch_qsa_idx_k_pack_decode(
    const __half*                      qk_raw,
    const float*                       k_norm_w,
    const FlashNextBatchStateSlabDesc& slab,
    const FlashNextBatchQsaKvDesc&     kv_desc,
    int                                qsa_layer_idx,
    const int32_t*                     d_row_to_slot,
    const int32_t*                     d_row_pos,
    int B, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr
) {
    (void)D_idx;
    if (B <= 0 || kv_desc.num_sub_tensors < 4) return;
    fn_batch_qsa_idx_k_pack_decode_kernel<<<static_cast<unsigned>(B), 32, 0, stream>>>(
        qk_raw, k_norm_w, slab, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos, B, H_idx, rope_theta, eps);
}

// Kernel 10: Batched QSA Indexer K Pack — Varlen Prefill / Read-Only Verify (`n_seqs <= 64`, 0 B SMEM, 0 B spills)
static __global__ __launch_bounds__(32)
void fn_batch_qsa_idx_k_pack_varlen_kernel(
    const __half*               __restrict__ qk_raw,
    const float*                __restrict__ k_norm_w,
    FlashNextBatchStateSlabDesc              slab,
    FlashNextBatchQsaKvDesc                  kv_desc,
    int                                      qsa_layer_idx,
    const int32_t*              __restrict__ d_seq_slot_id,
    const int32_t*              __restrict__ d_seq_row_start,
    const int32_t*              __restrict__ d_row_pos,
    int n_seqs, int H_idx,
    float rope_theta, float eps,
    int save_trailing_raw,
    float*                      __restrict__ d_idx_k_raw_spec_layer
) {
    constexpr int D_IDX = detail::kIdxHeadDim; // 128
    const int q    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 (4 dims/lane)
    if (q >= n_seqs) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    if (t_beg >= t_end) return;

    const int pos_beg      = __ldg(d_row_pos + t_beg);
    const int pos_end      = __ldg(d_row_pos + t_end - 1);
    const int blk_beg      = pos_beg >> 2;
    const int blk_end_excl = (pos_end + 1) >> 2; // Strictly complete 4-tok blocks!
    const int stride       = (H_idx + 1) * D_IDX;
    const int d0           = lane * 4;
    const int k_off        = H_idx * D_IDX + d0;

    if (d_idx_k_raw_spec_layer != nullptr) {
        for (int r = t_beg; r < t_end; ++r) {
            const uint2  raw = __ldg(reinterpret_cast<const uint2*>(qk_raw + static_cast<size_t>(r) * stride + k_off));
            const auto*  h2  = reinterpret_cast<const __half2*>(&raw);
            const float2 f0  = __half22float2(h2[0]);
            const float2 f1  = __half22float2(h2[1]);
            *reinterpret_cast<float4*>(d_idx_k_raw_spec_layer + static_cast<size_t>(r) * D_IDX + d0) =
                make_float4(f0.x, f0.y, f1.x, f1.y);
        }
    }

    float* raw_ptr = slab.idx_k_raw_ptr(slot, qsa_layer_idx);

    for (int blk = blk_beg; blk < blk_end_excl; ++blk) {
        const int p0 = blk << 2;
        float sum_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int abs_p = p0 + j;
            if (abs_p < pos_beg) {
                const float4 rv = *reinterpret_cast<const float4*>(raw_ptr + static_cast<size_t>(j) * D_IDX + d0);
                sum_v[0] += rv.x; sum_v[1] += rv.y; sum_v[2] += rv.z; sum_v[3] += rv.w;
            } else {
                const int    r   = t_beg + (abs_p - pos_beg);
                const uint2  raw = __ldg(reinterpret_cast<const uint2*>(qk_raw + static_cast<size_t>(r) * stride + k_off));
                const auto*  h2  = reinterpret_cast<const __half2*>(&raw);
                const float2 f0  = __half22float2(h2[0]);
                const float2 f1  = __half22float2(h2[1]);
                sum_v[0] += f0.x; sum_v[1] += f0.y; sum_v[2] += f1.x; sum_v[3] += f1.y;
            }
        }
        float mean_v[4] = {sum_v[0] * 0.25f, sum_v[1] * 0.25f, sum_v[2] * 0.25f, sum_v[3] * 0.25f};
        detail::idx_pack_mean_to_paged_warp_128(
            mean_v, k_norm_w, kv_desc, qsa_layer_idx, slot, blk, rope_theta, eps, lane);
    }

    if (save_trailing_raw) {
        const int rem = (pos_end + 1) & 3; // 0..3 trailing vectors in incomplete block
        if (rem > 0) {
            const int p0_tail = blk_end_excl << 2;
            for (int j = 0; j < rem; ++j) {
                const int abs_p = p0_tail + j;
                if (abs_p >= pos_beg) {
                    const int    r   = t_beg + (abs_p - pos_beg);
                    const uint2  raw = __ldg(reinterpret_cast<const uint2*>(qk_raw + static_cast<size_t>(r) * stride + k_off));
                    const auto*  h2  = reinterpret_cast<const __half2*>(&raw);
                    const float2 f0  = __half22float2(h2[0]);
                    const float2 f1  = __half22float2(h2[1]);
                    *reinterpret_cast<float4*>(raw_ptr + static_cast<size_t>(j) * D_IDX + d0) =
                        make_float4(f0.x, f0.y, f1.x, f1.y);
                }
            }
        }
    }
}

inline void launch_fn_batch_qsa_idx_k_pack_varlen(
    const __half*                      qk_raw,
    const float*                       k_norm_w,
    const FlashNextBatchStateSlabDesc& slab,
    const FlashNextBatchQsaKvDesc&     kv_desc,
    int                                qsa_layer_idx,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    const int32_t*                     d_row_pos,
    int n_seqs, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr,
    bool save_trailing_raw = true,
    float* d_idx_k_raw_spec_layer = nullptr
) {
    (void)D_idx;
    if (n_seqs <= 0 || kv_desc.num_sub_tensors < 4) return;
    fn_batch_qsa_idx_k_pack_varlen_kernel<<<static_cast<unsigned>(n_seqs), 32, 0, stream>>>(
        qk_raw, k_norm_w, slab, kv_desc, qsa_layer_idx, d_seq_slot_id, d_seq_row_start, d_row_pos,
        n_seqs, H_idx, rope_theta, eps, save_trailing_raw ? 1 : 0, d_idx_k_raw_spec_layer);
}

// Kernel 11b: QSA Indexer K Post-Verify Selective Commit (packs completed 4-tok blocks + updates 3-row `slab.idx_k_raw`)
// 0 B SMEM, 0 B spills, 0 B stack frame (compile-time unrolled cmem lookup for `desc.k_norm_w`).
static __global__ __launch_bounds__(32)
void fn_batch_qsa_idx_k_spec_commit_kernel(
    const float*                __restrict__ d_idx_k_raw_spec_all, // [n_qsa_layers, spec_cap, 128] FP32
    FlashNextBatchIdxCommitDesc              desc,
    FlashNextBatchStateSlabDesc              slab,
    FlashNextBatchQsaKvDesc                  kv_desc,
    const int32_t*              __restrict__ d_seq_slot_id,        // [n_seqs]
    const int32_t*              __restrict__ d_seq_row_start,      // [n_seqs + 1]
    const int32_t*              __restrict__ d_seq_start_pos,      // [n_seqs]
    const int32_t*              __restrict__ d_seq_n_commit,       // [n_seqs]
    int n_seqs, int spec_cap,
    float rope_theta, float eps
) {
    constexpr int D_IDX = detail::kIdxHeadDim; // 128
    const int q    = static_cast<int>(blockIdx.x);
    const int qi   = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 (4 dims/lane)
    if (q >= n_seqs || qi >= desc.n_qsa_layers) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    int a = __ldg(d_seq_n_commit + q);
    if (a <= 0 || t_beg >= t_end) return;
    if (a > (t_end - t_beg)) a = t_end - t_beg;

    const float* k_norm_w = nullptr;
    #pragma unroll
    for (int k = 0; k < kFnBatchMaxQsaLayers; ++k) {
        if (k == qi) k_norm_w = desc.k_norm_w[k];
    }

    const int pos_beg      = __ldg(d_seq_start_pos + q);
    const int pos_end      = pos_beg + a - 1;
    const int blk_beg      = pos_beg >> 2;
    const int blk_end_excl = (pos_end + 1) >> 2;
    const int d0           = lane * 4;

    const float* spec_layer = d_idx_k_raw_spec_all + static_cast<size_t>(qi) * spec_cap * D_IDX;
    float*       raw_ptr    = slab.idx_k_raw_ptr(slot, qi);

    if (k_norm_w != nullptr && kv_desc.num_sub_tensors >= 4) {
        for (int blk = blk_beg; blk < blk_end_excl; ++blk) {
            const int p0 = blk << 2;
            float sum_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int abs_p = p0 + j;
                float4 rv;
                if (abs_p < pos_beg) {
                    rv = *reinterpret_cast<const float4*>(raw_ptr + static_cast<size_t>(j) * D_IDX + d0);
                } else {
                    const int r = t_beg + (abs_p - pos_beg);
                    rv = __ldg(reinterpret_cast<const float4*>(spec_layer + static_cast<size_t>(r) * D_IDX + d0));
                }
                sum_v[0] += rv.x; sum_v[1] += rv.y; sum_v[2] += rv.z; sum_v[3] += rv.w;
            }
            float mean_v[4] = {sum_v[0] * 0.25f, sum_v[1] * 0.25f, sum_v[2] * 0.25f, sum_v[3] * 0.25f};
            detail::idx_pack_mean_to_paged_warp_128(
                mean_v, k_norm_w, kv_desc, qi, slot, blk, rope_theta, eps, lane);
        }
    }

    const int rem = (pos_end + 1) & 3;
    if (rem > 0) {
        const int p0_tail = blk_end_excl << 2;
        for (int j = 0; j < rem; ++j) {
            const int abs_p = p0_tail + j;
            if (abs_p >= pos_beg) {
                const int r = t_beg + (abs_p - pos_beg);
                const float4 rv = __ldg(reinterpret_cast<const float4*>(spec_layer + static_cast<size_t>(r) * D_IDX + d0));
                *reinterpret_cast<float4*>(raw_ptr + static_cast<size_t>(j) * D_IDX + d0) = rv;
            }
        }
    }
}

inline void launch_fn_batch_qsa_idx_k_spec_commit(
    const float*                       d_idx_k_raw_spec_all,
    const FlashNextBatchIdxCommitDesc& desc,
    const FlashNextBatchStateSlabDesc& slab,
    const FlashNextBatchQsaKvDesc&     kv_desc,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    const int32_t*                     d_seq_start_pos,
    const int32_t*                     d_seq_n_commit,
    int n_seqs, int spec_cap, int n_qsa_layers, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr
) {
    (void)D_idx;
    if (n_seqs <= 0 || n_qsa_layers <= 0 || d_idx_k_raw_spec_all == nullptr) return;
    FlashNextBatchIdxCommitDesc d = desc;
    d.n_qsa_layers = (n_qsa_layers < kFnBatchMaxQsaLayers) ? n_qsa_layers : kFnBatchMaxQsaLayers;
    const dim3 grid(static_cast<unsigned>(n_seqs), static_cast<unsigned>(d.n_qsa_layers));
    fn_batch_qsa_idx_k_spec_commit_kernel<<<grid, 32, 0, stream>>>(
        d_idx_k_raw_spec_all, d, slab, kv_desc,
        d_seq_slot_id, d_seq_row_start, d_seq_start_pos, d_seq_n_commit,
        n_seqs, spec_cap, rope_theta, eps);
}

// Kernel 11: Save trailing 1..3 raw FP32 K vectors into 3-row `slab.idx_k_raw` AFTER self-block fixup (0 B SMEM, 0 B spills)
static __global__ __launch_bounds__(32)
void fn_batch_qsa_idx_k_save_tail_varlen_kernel(
    const __half*               __restrict__ qk_raw,
    FlashNextBatchStateSlabDesc              slab,
    int                                      qsa_layer_idx,
    const int32_t*              __restrict__ d_seq_slot_id,
    const int32_t*              __restrict__ d_seq_row_start,
    const int32_t*              __restrict__ d_row_pos,
    int n_seqs, int H_idx
) {
    constexpr int D_IDX = detail::kIdxHeadDim; // 128
    const int q    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    if (q >= n_seqs) return;

    const int32_t slot = __ldg(d_seq_slot_id + q);
    if (slot < 0) return;

    const int t_beg = __ldg(d_seq_row_start + q);
    const int t_end = __ldg(d_seq_row_start + q + 1);
    if (t_beg >= t_end) return;

    const int pos_beg = __ldg(d_row_pos + t_beg);
    const int pos_end = __ldg(d_row_pos + t_end - 1);
    const int rem     = (pos_end + 1) & 3; // 0..3
    if (rem == 0) return;

    const int p0_tail = ((pos_end + 1) >> 2) << 2;
    const int stride  = (H_idx + 1) * D_IDX;
    const int d0      = lane * 4;
    const int k_off   = H_idx * D_IDX + d0;

    float* raw_ptr = slab.idx_k_raw_ptr(slot, qsa_layer_idx);
    for (int j = 0; j < rem; ++j) {
        const int abs_p = p0_tail + j;
        if (abs_p >= pos_beg) {
            const int    r   = t_beg + (abs_p - pos_beg);
            const uint2  raw = __ldg(reinterpret_cast<const uint2*>(qk_raw + static_cast<size_t>(r) * stride + k_off));
            const auto*  h2  = reinterpret_cast<const __half2*>(&raw);
            const float2 f0  = __half22float2(h2[0]);
            const float2 f1  = __half22float2(h2[1]);
            *reinterpret_cast<float4*>(raw_ptr + static_cast<size_t>(j) * D_IDX + d0) =
                make_float4(f0.x, f0.y, f1.x, f1.y);
        }
    }
}

inline void launch_fn_batch_qsa_idx_k_save_tail_varlen(
    const __half*                      qk_raw,
    const FlashNextBatchStateSlabDesc& slab,
    int                                qsa_layer_idx,
    const int32_t*                     d_seq_slot_id,
    const int32_t*                     d_seq_row_start,
    const int32_t*                     d_row_pos,
    int n_seqs, int H_idx = 4, int D_idx = 128,
    cudaStream_t stream = nullptr
) {
    (void)D_idx;
    if (n_seqs <= 0) return;
    fn_batch_qsa_idx_k_save_tail_varlen_kernel<<<static_cast<unsigned>(n_seqs), 32, 0, stream>>>(
        qk_raw, slab, qsa_layer_idx, d_seq_slot_id, d_seq_row_start, d_row_pos, n_seqs, H_idx);
}

// Kernel 12: Varlen Prefill Self-Block Causal Score Fixup (past `idx_budget`, 1 warp/row, 0 B SMEM, 0 B spills)
// Ensures strict Flash-Next causal complete-block visibility (`b < ((pos + 1) >> 2)`):
//   - `(pos & 3) < 3`: masks `d_scores_fp16[r_loc, pos >> 2] = -inf`
//   - `(pos & 3) == 3`: computes exact causal 4-tok FP16-rounded mean score using `qk_raw_full` & pre-step `slab.idx_k_raw`.
static __global__ __launch_bounds__(32)
void fn_batch_qsa_idx_fix_self_block_score_kernel(
    const __half*               __restrict__ qk_raw_full,
    const float*                __restrict__ k_norm_w,
    FlashNextBatchStateSlabDesc              slab,
    int                                      qsa_layer_idx,
    const int32_t*              __restrict__ d_row_to_slot_full,
    const int32_t*              __restrict__ d_row_pos_full,
    const int32_t*              __restrict__ Q_i8x4_tile,
    const float*                __restrict__ Q_sc_tile,
    __half*                     __restrict__ d_scores_fp16,
    int row_offset, int tile_rows, int scores_stride, int idx_budget, int H_idx,
    float rope_theta, float eps
) {
    constexpr int D_IDX = detail::kIdxHeadDim; // 128
    const int r_loc = static_cast<int>(blockIdx.x);
    const int lane  = static_cast<int>(threadIdx.x); // 0..31
    if (r_loc >= tile_rows) return;

    const int     r_glob = row_offset + r_loc;
    const int32_t slot   = __ldg(d_row_to_slot_full + r_glob);
    if (slot < 0) return;

    const int pos      = __ldg(d_row_pos_full + r_glob);
    const int nb_vis   = (pos + 1) >> 2;
    const int B_budget = idx_budget >> 2;
    if (nb_vis <= B_budget) return; // Dense bypass

    const int blk = pos >> 2;
    if (blk >= scores_stride) return;

    if ((pos & 3) < 3) {
        if (lane == 0) {
            d_scores_fp16[static_cast<size_t>(r_loc) * scores_stride + blk] = __ushort_as_half(0xFC00u); // -inf
        }
        return;
    }

    // `(pos & 3) == 3`: block `blk` is complete at `pos` (`4*blk .. pos`)
    const int p0     = blk << 2;
    const int stride = (H_idx + 1) * D_IDX;
    const int d0     = lane * 4;
    const int k_off  = H_idx * D_IDX + d0;
    const float* raw_ptr = slab.idx_k_raw_ptr(slot, qsa_layer_idx);

    float sum_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int abs_p = p0 + j;
        const int r_src = r_glob - (pos - abs_p);
        if (r_src >= 0 &&
            __ldg(d_row_to_slot_full + r_src) == slot &&
            __ldg(d_row_pos_full + r_src) == abs_p) {
            const uint2  raw = __ldg(reinterpret_cast<const uint2*>(qk_raw_full + static_cast<size_t>(r_src) * stride + k_off));
            const auto*  h2  = reinterpret_cast<const __half2*>(&raw);
            const float2 f0  = __half22float2(h2[0]);
            const float2 f1  = __half22float2(h2[1]);
            sum_v[0] += f0.x; sum_v[1] += f0.y; sum_v[2] += f1.x; sum_v[3] += f1.y;
        } else {
            const float4 rv = *reinterpret_cast<const float4*>(raw_ptr + static_cast<size_t>(j) * D_IDX + d0);
            sum_v[0] += rv.x; sum_v[1] += rv.y; sum_v[2] += rv.z; sum_v[3] += rv.w;
        }
    }
    float mean_v[4] = {sum_v[0] * 0.25f, sum_v[1] * 0.25f, sum_v[2] * 0.25f, sum_v[3] * 0.25f};

    int32_t kv = 0;
    float   ks = 1e-8f;
    detail::idx_norm_rope_quant_warp_128(mean_v, k_norm_w, p0, rope_theta, eps, lane, kv, ks);

    float total = 0.0f;
    for (int h = 0; h < H_idx; ++h) {
        const int32_t qv = __ldg(Q_i8x4_tile + (static_cast<size_t>(r_loc) * H_idx + h) * 32 + lane);
        int32_t dot = __dp4a(qv, kv, 0);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        if (lane == 0) {
            // Note: `Q_sc_tile` already has `1/sqrt(128)` folded!
            total += fmaxf(static_cast<float>(dot) * __ldg(Q_sc_tile + static_cast<size_t>(r_loc) * H_idx + h) * ks, 0.0f);
        }
    }
    if (lane == 0) {
        d_scores_fp16[static_cast<size_t>(r_loc) * scores_stride + blk] = __float2half_rn(fminf(total, 65504.0f));
    }
}

inline void launch_fn_batch_qsa_idx_fix_self_block_score(
    const __half*                      qk_raw_full,
    const float*                       k_norm_w,
    const FlashNextBatchStateSlabDesc& slab,
    int                                qsa_layer_idx,
    const int32_t*                     d_row_to_slot_full,
    const int32_t*                     d_row_pos_full,
    const int32_t*                     Q_i8x4_tile,
    const float*                       Q_sc_tile,
    __half*                            d_scores_fp16,
    int row_offset, int tile_rows, int scores_stride,
    int idx_budget = 2048, int H_idx = 4, int D_idx = 128,
    float rope_theta = 10000000.0f,
    float eps        = 1e-6f,
    cudaStream_t stream = nullptr
) {
    (void)D_idx;
    if (tile_rows <= 0 || scores_stride <= 0) return;
    fn_batch_qsa_idx_fix_self_block_score_kernel<<<static_cast<unsigned>(tile_rows), 32, 0, stream>>>(
        qk_raw_full, k_norm_w, slab, qsa_layer_idx, d_row_to_slot_full, d_row_pos_full,
        Q_i8x4_tile, Q_sc_tile, d_scores_fp16, row_offset, tile_rows, scores_stride,
        idx_budget, H_idx, rope_theta, eps);
}

// Kernel 13: Batched QSA Paged Indexer Scorer (CUDA-Graph safe, 0 B SMEM, 0 B spills, causal `b < ((pos+1)>>2)`)
static __global__ __launch_bounds__(256, 2)
void fn_batch_qsa_idx_score_paged_kernel(
    const int32_t*          __restrict__ Q_i8x4,        // [n_rows, 4, 32]
    const float*            __restrict__ Q_sc,          // [n_rows, 4] (1/sqrt(128) ALREADY folded!)
    FlashNextBatchQsaKvDesc              kv_desc,
    int                                  qsa_layer_idx,
    const int32_t*          __restrict__ d_row_to_slot, // [n_rows]
    const int32_t*          __restrict__ d_row_pos,     // [n_rows]
    __half*                 __restrict__ d_scores_fp16, // [n_rows, scores_stride]
    int n_rows, int scores_stride, int idx_budget
) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= n_rows) return;

    const int32_t slot = __ldg(d_row_to_slot + r);
    if (slot < 0) return;

    const int pos      = __ldg(d_row_pos + r);
    const int nb_vis   = (pos + 1) >> 2;
    const int B_budget = idx_budget >> 2;
    if (nb_vis <= B_budget) return; // Per-row dense bypass (`pos + 1 <= idx_budget + 3`)!

    const int nb_eff = min(scores_stride, nb_vis);
    const int warp   = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int grp    = lane >> 2; // 0..7 -> 8 consecutive K-blocks/warp (always same 128-blk page!)
    const int sub    = lane & 3;  // 0..3 -> 32B (8 int32) per lane
    const int nwarps = static_cast<int>(gridDim.x) * 8;
    const int wid    = static_cast<int>(blockIdx.x) * 8 + warp;

    if (wid * 8 >= nb_eff) return;

    const float*   qsc_row = Q_sc   + static_cast<size_t>(r) * 4;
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
        const int32_t phys_page = kv_desc.lookup_page(slot, b0 >> 7);
        const int b = b0 + grp;
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        float ks = 0.0f;
        if (b < nb_eff && phys_page >= 0) {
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
            const float h0 = static_cast<float>(max(d0, 0)) * qs0;
            const float h1 = static_cast<float>(max(d1, 0)) * qs1;
            const float h2 = static_cast<float>(max(d2, 0)) * qs2;
            const float h3 = static_cast<float>(max(d3, 0)) * qs3;
            s = ((h0 + h1) + (h2 + h3)) * ks;
        }
        const float sc   = fminf(s, 65504.0f);
        const float s_hi = __shfl_down_sync(0xffffffffu, sc, 4);
        const __half2  h2 = __floats2half2_rn(sc, s_hi);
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

inline void launch_fn_batch_qsa_idx_score_paged(
    const int32_t*                 Q_i8x4,
    const float*                   Q_sc,
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    __half*                        d_scores_fp16,
    int n_rows, int scores_stride,
    int idx_budget = 2048, int H_idx = 4, int D_idx = 128,
    cudaStream_t stream = nullptr
) {
    (void)H_idx; (void)D_idx;
    if (n_rows <= 0 || scores_stride <= 0 || kv_desc.num_sub_tensors < 4) return;
    int s_blks = (scores_stride + 63) / 64;
    const int max_s = (n_rows <= 4) ? 64 : ((n_rows <= 16) ? 16 : 8);
    if (s_blks > max_s) s_blks = max_s;
    if (s_blks < 1) s_blks = 1;
    const dim3 grid(static_cast<unsigned>(s_blks), static_cast<unsigned>(n_rows));
    fn_batch_qsa_idx_score_paged_kernel<<<grid, 256, 0, stream>>>(
        Q_i8x4, Q_sc, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos, d_scores_fp16,
        n_rows, scores_stride, idx_budget);
}

// Kernel 14: Batched QSA Indexer Top-K (`[n_rows, B_budget + 1]`, ~11.2 KiB SMEM, 0 B spills)
// Dense identity bypass when `nb_vis <= B_budget`; trailing partial block in slot `B_budget`; dummy `slot < 0` fills `-1`!
static __global__ __launch_bounds__(256, 2)
void fn_batch_qsa_idx_topk_kernel(
    const __half*  __restrict__ d_scores_fp16,   // [n_rows, scores_stride]
    const int32_t* __restrict__ d_row_to_slot,   // [n_rows]
    const int32_t* __restrict__ d_row_pos,       // [n_rows]
    int32_t*       __restrict__ d_sparse_blocks, // [n_rows, B_budget + 1]
    int n_rows, int scores_stride, int B_budget, int idx_budget
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int out_stride = B_budget + 1;
    int32_t*  out        = d_sparse_blocks + static_cast<size_t>(r) * out_stride;

    if (__ldg(d_row_to_slot + r) < 0) {
        for (int i = tid; i < out_stride; i += 256) out[i] = -1;
        return;
    }

    const int pos        = __ldg(d_row_pos + r);
    const int causal_len = pos + 1;
    const int nb_vis     = (causal_len > 0) ? (causal_len >> 2) : 0;
    const int total_blks = (causal_len > 0) ? ((causal_len + 3) >> 2) : 0;
    const int eff_B      = min(B_budget, kFnBatchIdxBudgetBlocksMax);
    (void)idx_budget;

    // Dense identity bypass (`nb_vis <= eff_B`, guarantees `total_blks <= out_stride`)
    if (nb_vis <= eff_B) {
        for (int i = tid; i < out_stride; i += 256) {
            out[i] = (i < total_blks) ? i : -1;
        }
        return;
    }

    const int max_blk = max(0, min(scores_stride, nb_vis));
    if (max_blk <= eff_B) {
        for (int i = tid; i < B_budget; i += 256) out[i] = (i < max_blk) ? i : -1;
        if (tid == 0) out[B_budget] = (total_blks > nb_vis) ? nb_vis : -1;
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

    uint32_t* const       sh_bank  = sh_u.hist[warp & 3];
    const __half*         srow     = d_scores_fp16 + static_cast<size_t>(r) * scores_stride;
    const uintptr_t       addr     = reinterpret_cast<uintptr_t>(srow);
    const int             lead     = min(max_blk, static_cast<int>((16u - ((addr >> 1) & 15u)) & 15u));
    const int             rem_blk  = max_blk - lead;
    const int             n16_tot  = rem_blk >> 4;
    const int             tail_beg = lead + (n16_tot << 4);
    const detail::u256_t* p16      = reinterpret_cast<const detail::u256_t*>(srow + lead);
    const uint16_t*       srow_u16 = reinterpret_cast<const uint16_t*>(srow);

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
        int4*       dst4 = reinterpret_cast<int4*>(out);
        for (int i = tid; i < B4; i += 256) dst4[i] = src4[i];
    } else {
        for (int i = tid; i < eff_B; i += 256) out[i] = sh_win_id[i];
    }
    for (int i = eff_B + tid; i < B_budget; i += 256) out[i] = -1;
    if (tid == 0) {
        out[B_budget] = (total_blks > nb_vis) ? nb_vis : -1;
    }
}

inline void launch_fn_batch_qsa_idx_topk(
    const __half*  d_scores_fp16,
    const int32_t* d_row_to_slot,
    const int32_t* d_row_pos,
    int32_t*       d_sparse_blocks,
    int n_rows, int scores_stride,
    int B_budget   = kFnBatchIdxBudgetBlocksMax,
    int idx_budget = 2048,
    cudaStream_t stream = nullptr
) {
    if (n_rows <= 0 || scores_stride <= 0 || B_budget <= 0) return;
    fn_batch_qsa_idx_topk_kernel<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
        d_scores_fp16, d_row_to_slot, d_row_pos, d_sparse_blocks, n_rows, scores_stride, B_budget, idx_budget);
}

// Kernel 15a: Batched QSA K4V4 Paged Split-KV Attention (`n_hq_grp = (gqa<=12) ? 1 : ((gqa+7)>>3)`)
// Supports BOTH 125B (`GQA=12` -> 384 threads = 1 CTA/KV-head!) AND mini (`GQA=2` -> 64 threads!).
// 0 B SMEM, 0 barriers, 0 B spills, dummy-row invariant!
static __global__ __launch_bounds__(384, 1)
void fn_batch_qsa_k4v4_split_kernel(
    const __nv_bfloat16*    __restrict__ Q,                   // [n_rows, Hq, 256]
    const __nv_bfloat16*    __restrict__ gate,                // optional [n_rows, Hq, 256] BF16
    const __half*           __restrict__ qg_raw_interleaved,  // optional [n_rows, Hq, 2, 256] FP16
    FlashNextBatchQsaKvDesc              kv_desc,
    int                                  qsa_layer_idx,
    const int32_t*          __restrict__ d_row_to_slot,       // [n_rows]
    const int32_t*          __restrict__ d_row_pos,           // [n_rows]
    const int32_t*          __restrict__ d_sparse_blocks,     // optional [n_rows, idx_budget_blocks + 1]
    int                                  idx_budget_blocks,
    float*                  __restrict__ part_m,              // [n_rows, Hq, S_launch]
    float*                  __restrict__ part_l,              // [n_rows, Hq, S_launch]
    float*                  __restrict__ part_o,              // [n_rows, Hq, S_launch, 256]
    __nv_bfloat16*          __restrict__ Y,                   // [n_rows, Hq, 256] BF16
    int n_rows, int Hq, int Hkv, int S_launch
) {
    constexpr int   D     = detail::kQsaHeadDim; // 256
    constexpr float scale = 0.0625f;             // 1 / sqrt(256)

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 12) ? 1 : ((gqa + 7) >> 3);
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int sp       = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int hq_grp   = (n_hq_grp == 1) ? 0     : (lin_x - sp * n_hq_grp);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int r        = static_cast<int>(blockIdx.z);
    if (r >= n_rows || hkv >= Hkv) return;

    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int hq_local = (n_hq_grp == 1) ? warp : (hq_grp * 8 + warp);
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

    const int  pos         = __ldg(d_row_pos + r);
    const int  causal_len  = pos + 1;
    const int  nb_vis      = (causal_len > 0) ? (causal_len >> 2) : 0;
    const int  sblk_stride = idx_budget_blocks + 1;
    const bool use_sparse  = (d_sparse_blocks != nullptr) && (idx_budget_blocks > 0) && (nb_vis > idx_budget_blocks);
    const int  total_blks  = (causal_len > 0)
        ? (use_sparse ? sblk_stride : ((causal_len + 3) >> 2))
        : 0;

    const int S_eff = detail::qsa_compute_s_eff(total_blks, S_launch);
    if (sp >= S_eff) return;

    const int b_chunk = (total_blks + S_eff - 1) / S_eff;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);

    // Load Q[r, hq, lane*8 .. lane*8+7] -> H256(Q) -> INT8 quant for offset-8 K4V4 `__dp4a`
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

    float o8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i   = -1e30f;
    float l_i   = 0.0f;
    const int32_t* sblk_row = use_sparse ? (d_sparse_blocks + static_cast<size_t>(r) * sblk_stride) : nullptr;

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int blk_id = use_sparse ? __ldg(sblk_row + bi) : bi;
        if (blk_id < 0) continue;
        const int kv_base_pos = blk_id << 2;
        if (kv_base_pos >= causal_len) continue;

        const int32_t phys_page = kv_desc.lookup_page(slot, blk_id >> 7);
        if (phys_page < 0) continue;
        const int    blk_in_page = blk_id & 127;
        const size_t blk_idx     = static_cast<size_t>(hkv) * 128 + blk_in_page;
        const uint32_t* blk_u32  = reinterpret_cast<const uint32_t*>(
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
            w0  = __expf(d0 - m_new);
            w1  = __expf(d1 - m_new);
            w2  = __expf(d2 - m_new);
            w3  = __expf(d3 - m_new);
            we0 = w0 * v_sc4.x;
            we1 = w1 * v_sc4.y;
            we2 = w2 * v_sc4.z;
            we3 = w3 * v_sc4.w;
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
            // Explicitly mask unused value scales so uninitialized NaN/Inf in partial blocks never poisons `bias_blk`.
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

    // S_eff == 1 fast path: write Y directly (ZERO part_m/l/o traffic!)
    if (S_eff == 1) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        detail::qsa_k4v4_epilogue_warp(o8, inv_l, gate, qg_raw_interleaved, Y, r, hq, Hq, lane);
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

// Kernel 15b: Deterministic Ascending Split-KV Reduce + Inverse H256 + Sigmoid Gate (0 B SMEM, 0 B spills)
static __global__ __launch_bounds__(128, 4)
void fn_batch_qsa_k4v4_reduce_gate_kernel(
    const float*         __restrict__ part_m,              // [n_rows, Hq, S_launch]
    const float*         __restrict__ part_l,              // [n_rows, Hq, S_launch]
    const float*         __restrict__ part_o,              // [n_rows, Hq, S_launch, 256]
    const __nv_bfloat16* __restrict__ gate,                // optional [n_rows, Hq, 256] BF16
    const __half*        __restrict__ qg_raw_interleaved,  // optional [n_rows, Hq, 2, 256] FP16
    __nv_bfloat16*       __restrict__ Y,                   // [n_rows, Hq, 256] BF16
    const int32_t*       __restrict__ d_row_to_slot,       // [n_rows]
    const int32_t*       __restrict__ d_row_pos,           // [n_rows]
    const int32_t*       __restrict__ d_sparse_blocks,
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

    const int  pos         = __ldg(d_row_pos + r);
    const int  causal_len  = pos + 1;
    const int  nb_vis      = (causal_len > 0) ? (causal_len >> 2) : 0;
    const int  sblk_stride = idx_budget_blocks + 1;
    const bool use_sparse  = (d_sparse_blocks != nullptr) && (idx_budget_blocks > 0) && (nb_vis > idx_budget_blocks);
    const int  total_blks  = (causal_len > 0)
        ? (use_sparse ? sblk_stride : ((causal_len + 3) >> 2))
        : 0;
    const int  S_eff       = detail::qsa_compute_s_eff(total_blks, S_launch);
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
    detail::qsa_k4v4_epilogue_warp(o8, inv_l, gate, qg_raw_interleaved, Y, r, hq, Hq, lane);
}

inline void launch_fn_batch_qsa_k4v4_impl(
    const __nv_bfloat16*           Q,
    const __nv_bfloat16*           gate,
    const __half*                  qg_raw_interleaved,
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    const int32_t*                 d_sparse_blocks,
    int                            idx_budget_blocks,
    void*                          split_scratch,
    size_t                         split_scratch_bytes,
    int                            max_splits,
    __nv_bfloat16*                 Y,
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
    const int n_hq_grp = (gqa <= 12) ? 1 : ((gqa + 7) >> 3);
    const int threads  = (n_hq_grp == 1) ? (gqa * 32) : 256;
    const dim3 grid_split(
        static_cast<unsigned>(S_launch * n_hq_grp),
        static_cast<unsigned>(Hkv),
        static_cast<unsigned>(n_rows));
    fn_batch_qsa_k4v4_split_kernel<<<grid_split, static_cast<unsigned>(threads), 0, stream>>>(
        Q, gate, qg_raw_interleaved, kv_desc, qsa_layer_idx,
        d_row_to_slot, d_row_pos, d_sparse_blocks, idx_budget_blocks,
        sv.part_m, sv.part_l, sv.part_o, Y, n_rows, Hq, Hkv, S_launch);

    if (S_launch > 1) {
        const dim3 grid_red(static_cast<unsigned>((Hq + 3) / 4), static_cast<unsigned>(n_rows));
        fn_batch_qsa_k4v4_reduce_gate_kernel<<<grid_red, 128, 0, stream>>>(
            sv.part_m, sv.part_l, sv.part_o, gate, qg_raw_interleaved, Y,
            d_row_to_slot, d_row_pos, d_sparse_blocks, idx_budget_blocks,
            n_rows, Hq, S_launch);
    }
}

inline void launch_fn_batch_qsa_k4v4_decode(
    const __nv_bfloat16*           Q,
    const __nv_bfloat16*           gate,
    const __half*                  qg_raw_interleaved,
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    const int32_t*                 d_sparse_blocks,
    int                            idx_budget_blocks,
    void*                          split_scratch,
    size_t                         split_scratch_bytes,
    int                            max_splits,
    __nv_bfloat16*                 Y,
    int B, int Hq, int Hkv,
    cudaStream_t stream = nullptr
) {
    launch_fn_batch_qsa_k4v4_impl(
        Q, gate, qg_raw_interleaved, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos,
        d_sparse_blocks, idx_budget_blocks, split_scratch, split_scratch_bytes, max_splits,
        Y, B, Hq, Hkv, stream);
}

inline void launch_fn_batch_qsa_k4v4_varlen_prefill(
    const __nv_bfloat16*           Q,
    const __nv_bfloat16*           gate,
    const __half*                  qg_raw_interleaved,
    const FlashNextBatchQsaKvDesc& kv_desc,
    int                            qsa_layer_idx,
    const int32_t*                 d_row_to_slot,
    const int32_t*                 d_row_pos,
    const int32_t*                 d_sparse_blocks,
    int                            idx_budget_blocks,
    void*                          split_scratch,
    size_t                         split_scratch_bytes,
    int                            max_splits,
    __nv_bfloat16*                 Y,
    int n_rows, int Hq, int Hkv,
    cudaStream_t stream = nullptr
) {
    // When n_rows >= 85, n_rows * Hkv >= 170 CTAs already saturates GPU with S=1!
    const int eff_max_splits = (n_rows >= 85) ? 1 : max_splits;
    launch_fn_batch_qsa_k4v4_impl(
        Q, gate, qg_raw_interleaved, kv_desc, qsa_layer_idx, d_row_to_slot, d_row_pos,
        d_sparse_blocks, idx_budget_blocks, split_scratch, split_scratch_bytes, eff_max_splits,
        Y, n_rows, Hq, Hkv, stream);
}

inline size_t fn_batch_qsa_split_scratch_bytes(int max_rows, int Hq, int max_splits) noexcept {
    return detail::qsa_split_scratch_bytes_for(max_rows, Hq, max_splits);
}

// ============================================================================
// Group D — Kernels 16 & 17: Emit Gather, Sparse Penalties, Sampler & Migration
// ============================================================================

// Kernel 16: Gather `n_emit <= 64` 4-stream HC rows `X_hc4[emit_row_idx[e], 0..3, :] -> X_emit_hc4[e, 0..3, :]`
static __global__ __launch_bounds__(256, 4)
void fn_batch_gather_emit_hc4_kernel(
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
    const bool vec_ok   = ((H & 7) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);

    if (is_dummy) {
        if (vec_ok) {
            const int    h8 = H >> 3;
            uint4*       d4 = reinterpret_cast<uint4*>(dst);
            const uint4  z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int i = tid; i < h8; i += 256) d4[i] = z4;
        } else {
            const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
            for (int i = tid; i < H; i += 256) dst[i] = z;
        }
        return;
    }

    const int src_row = __ldg(d_emit_row_idx + e);
    const __nv_bfloat16* src = X_hc4 + (static_cast<size_t>(src_row) * 4 + s) * H;
    if (vec_ok && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
        const int    h8 = H >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4*       d4 = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < h8; i += 256) d4[i] = __ldg(s4 + i);
    } else {
        for (int i = tid; i < H; i += 256) dst[i] = __ldg(src + i);
    }
}

inline void launch_fn_batch_gather_emit_hc4(
    const __nv_bfloat16* X_hc4,
    const int32_t*       d_emit_row_idx,
    const int32_t*       d_emit_slot_id,
    __nv_bfloat16*       X_emit_hc4,
    int n_emit, int H,
    cudaStream_t stream = nullptr
) {
    if (n_emit <= 0 || H <= 0) return;
    const dim3 grid(static_cast<unsigned>(n_emit), 4u);
    fn_batch_gather_emit_hc4_kernel<<<grid, 256, 0, stream>>>(
        X_hc4, d_emit_row_idx, d_emit_slot_id, X_emit_hc4, n_emit, H);
}

// Kernel 17a: In-Place Sparse CSR Penalties on `Logits[n_emit, V]` (CUDA-Graph safe, 0 B SMEM, 0 B spills)
static __global__ __launch_bounds__(256, 4)
void fn_batch_apply_sparse_penalties_kernel(
    float*                                  __restrict__ Logits,         // [n_emit, V]
    const FlashNextBatchSampleParamsDevice* __restrict__ d_params,       // [n_emit]
    const int32_t*                          __restrict__ d_emit_slot_id, // [n_emit]
    FlashNextBatchSparsePenalties                        penalties,
    int n_emit, int V
) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= n_emit) return;
    if (d_emit_slot_id != nullptr && __ldg(d_emit_slot_id + e) < 0) return;
    if (penalties.entries == nullptr || penalties.row_offsets == nullptr) return;
    if (penalties.use_pen != nullptr && __ldg(penalties.use_pen + e) == 0) return;

    const FlashNextBatchSampleParamsDevice p = d_params[e];
    if (p.temperature <= 0.0f || p.top_k <= 1) return; // Match solo: greedy/top_k<=1 skips penalties!
    const bool has_rep = (p.repetition_penalty > 0.0f && p.repetition_penalty != 1.0f);
    if (!has_rep && p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f) return;

    const int32_t beg = __ldg(penalties.row_offsets + e);
    const int32_t end = __ldg(penalties.row_offsets + e + 1);
    if (beg >= end) return;

    float* row = Logits + static_cast<size_t>(e) * V;
    for (int32_t idx = beg + static_cast<int32_t>(threadIdx.x); idx < end; idx += 256) {
        const FlashNextSparsePenaltyEntry ent = penalties.entries[idx];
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

inline void launch_fn_batch_apply_sparse_penalties(
    float*                                  Logits,
    const FlashNextBatchSampleParamsDevice* d_params,
    const int32_t*                          d_emit_slot_id,
    const FlashNextBatchSparsePenalties&    penalties,
    int n_emit, int V,
    cudaStream_t stream = nullptr
) {
    if (n_emit <= 0 || V <= 0 || Logits == nullptr || d_params == nullptr) return;
    if (penalties.entries == nullptr || penalties.row_offsets == nullptr) return;
    fn_batch_apply_sparse_penalties_kernel<<<static_cast<unsigned>(n_emit), 256, 0, stream>>>(
        Logits, d_params, d_emit_slot_id, penalties, n_emit, V);
}

// Kernel 17b-1: Batched Sampler Stage 1 (`dim3(64, n_emit)`, Block 256, ~3.3 KiB SMEM, 0 B spills)
static __global__ __launch_bounds__(256, 2)
void fn_batch_sample_stage1_kernel(
    const float*                            __restrict__ Logits,         // [n_emit, V]
    float*                                  __restrict__ blk_val,        // [n_emit, 64, 64]
    int32_t*                                __restrict__ blk_idx,        // [n_emit, 64, 64]
    const FlashNextBatchSampleParamsDevice* __restrict__ d_params,       // [n_emit]
    const int32_t*                          __restrict__ d_emit_slot_id, // [n_emit]
    int n_emit, int V
) {
    constexpr int NB    = kFnBatchSamplerStage1Blks; // 64
    constexpr int MAX_K = kFnBatchSamplerMaxTopK;    // 64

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

    FlashNextBatchSampleParamsDevice p{};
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
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        if (active_thr && (tid >> 6) == w && idx < s_end && idx != bi) {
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
                const float    v = clean_f(__ldg(row + idx));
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

// Kernel 17b-2: Batched Sampler Stage 2 (`dim3(n_emit)`, Block 256, ~3.8 KiB SMEM, 0 B spills)
static __global__ __launch_bounds__(256, 2)
void fn_batch_sample_stage2_kernel(
    const float*                            __restrict__ blk_val,           // [n_emit, 64, 64]
    const int32_t*                          __restrict__ blk_idx,           // [n_emit, 64, 64]
    const FlashNextBatchSampleParamsDevice* __restrict__ d_params,          // [n_emit]
    const int32_t*                          __restrict__ d_emit_pos,        // optional [n_emit]
    const int32_t*                          __restrict__ d_emit_slot_id,    // [n_emit]
    int32_t*                                __restrict__ out_tokens,        // [n_emit]
    int32_t*                                __restrict__ out_tokens_mapped, // optional [n_emit]
    int n_emit, int V
) {
    constexpr int NB    = kFnBatchSamplerStage1Blks; // 64
    constexpr int MAX_K = kFnBatchSamplerMaxTopK;    // 64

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

    FlashNextBatchSampleParamsDevice p{};
    if (d_params != nullptr) p = d_params[e];
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int  K      = greedy ? 1 : min(max(p.top_k, 1), MAX_K);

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

    const int      total_n = NB * MAX_K;
    const float*   val_row = blk_val + static_cast<size_t>(e) * total_n;
    const int32_t* idx_row = blk_idx + static_cast<size_t>(e) * total_n;

    const int    my_blk  = tid >> 2;
    const int    my_lane = tid & 3;
    const size_t my_base = static_cast<size_t>(my_blk) * MAX_K;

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
                if (cur > 192 || (k + 1 == K && cur > K)) {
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

inline void launch_fn_batch_sample(
    const float*                            Logits,
    float*                                  blk_val,
    int32_t*                                blk_idx,
    const FlashNextBatchSampleParamsDevice* d_params,
    const int32_t*                          d_emit_pos,
    const int32_t*                          d_emit_slot_id,
    int32_t*                                out_tokens,
    int32_t*                                out_tokens_mapped,
    int n_emit, int V,
    cudaStream_t stream = nullptr
) {
    if (n_emit <= 0 || V <= 0) return;
    fn_batch_sample_stage1_kernel<<<dim3(kFnBatchSamplerStage1Blks, static_cast<unsigned>(n_emit)), 256, 0, stream>>>(
        Logits, blk_val, blk_idx, d_params, d_emit_slot_id, n_emit, V);
    fn_batch_sample_stage2_kernel<<<dim3(static_cast<unsigned>(n_emit)), 256, 0, stream>>>(
        blk_val, blk_idx, d_params, d_emit_pos, d_emit_slot_id, out_tokens, out_tokens_mapped, n_emit, V);
}

// Kernel 17c: Solo -> Paged K4V4 QSA KV + Indexer K + 3-Row Partial `idx_k_raw` Boundary Migration
// Quantizes live solo rolling FP16 `K_tail`/`V_tail` pages inline via exact WHT-256 + INT4 K4V4!
// 0 B SMEM, 0 B spills, dummy-slot invariant (`slot_id < 0` returns immediately).
static __global__ __launch_bounds__(256, 2)
void fn_migrate_solo_qsa_kv_to_paged_kernel(
    const FlashNextSoloQsaLayerSrc* __restrict__ d_solo_layers,     // [n_qsa_layers]
    FlashNextBatchQsaKvDesc                      kv_desc,
    FlashNextBatchStateSlabDesc                  slab,
    int32_t                                      slot_id,
    int32_t                                      committed_pos,
    int32_t                                      n_pages,
    int32_t                                      Hkv,
    int32_t                                      idx_head_dim,
    int32_t                                      idx_raw_ring_mask,
    int32_t                                      k4v4_tail_pages
) {
    constexpr int D = detail::kQsaHeadDim; // 256
    const int lp  = static_cast<int>(blockIdx.x);
    const int qi  = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    if (lp >= n_pages || qi >= kv_desc.num_layers || slot_id < 0) return;

    const int32_t phys_p = kv_desc.lookup_page(slot_id, lp);
    if (phys_p < 0) return;

    const FlashNextSoloQsaLayerSrc src = d_solo_layers[qi];

    // 1) Migrate K4V4 QSA KV (`sub[0]` & `sub[1]`): quantize live FP16 tail pages inline, else copy K4V4 page!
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
        const int warp          = tid >> 5; // 0..7 -> 8 tokens/iter
        const int lane          = tid & 31; // 0..31 -> 8 dims/lane
        uint32_t* dst_k4        = reinterpret_cast<uint32_t*>(kv_desc.page_sub_ptr(phys_p, qi, 0));
        float*    dst_sc        = reinterpret_cast<float*>(kv_desc.page_sub_ptr(phys_p, qi, 1));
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

                const float    ksc  = detail::compute_k4v4_scale_warp_8(kf);
                const float    vsc  = detail::compute_k4v4_scale_warp_8(vf);
                const uint32_t k_u4 = detail::pack8_s4_interleaved(kf, 1.0f / ksc);
                const uint32_t v_u4 = detail::pack8_s4_interleaved(vf, 1.0f / vsc);

                const size_t blk_idx = static_cast<size_t>(hkv) * 128 + blk;
                uint32_t*    blk_u32 = dst_k4 + blk_idx * 256;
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
        if (src.kv_k4v4 != nullptr) {
            detail::copy_bytes_cta_256(
                kv_desc.page_sub_ptr(phys_p, qi, 0),
                src.kv_k4v4 + static_cast<size_t>(lp) * k4_bytes,
                k4_bytes, tid);
        }
        if (src.kv_sc != nullptr && kv_desc.num_sub_tensors >= 2) {
            detail::copy_bytes_cta_256(
                kv_desc.page_sub_ptr(phys_p, qi, 1),
                reinterpret_cast<const uint8_t*>(src.kv_sc) + static_cast<size_t>(lp) * sc_bytes,
                sc_bytes, tid);
        }
    }

    // 2) Migrate QSA Indexer K complete blocks (`sub[2]` & `sub[3]`)
    if (kv_desc.num_sub_tensors >= 4 && src.idx_k_i8 != nullptr && src.idx_k_sc != nullptr) {
        const int complete_blks = committed_pos >> 2;
        const int page_blk_beg  = lp << 7;
        const int valid_blks    = min(128, max(0, complete_blks - page_blk_beg));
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

    // 3) Copy `committed_pos & 3` partial raw FP32 K rows into Slot[0]'s 3-row `slab.idx_k_raw[qi]` (lp == 0 once!)
    if (lp == 0 && src.idx_k_raw != nullptr &&
        slab.d_slot_ptrs != nullptr && slab.idx_k_raw_layer_bytes > 0) {
        const int rem     = committed_pos & 3; // 0..3
        const int p0      = committed_pos & ~3;
        float*    dst_raw = slab.idx_k_raw_ptr(slot_id, qi);
        const int total_f = kFnBatchIdxKRawRows * idx_head_dim; // 3 * 128 = 384 floats
        for (int i = tid; i < total_f; i += 256) {
            const int j = i / idx_head_dim; // 0..2
            const int d = i - j * idx_head_dim;
            if (j < rem) {
                dst_raw[i] = __ldg(src.idx_k_raw + static_cast<size_t>((p0 + j) & idx_raw_ring_mask) * idx_head_dim + d);
            } else {
                dst_raw[i] = 0.0f;
            }
        }
    }
}

inline void launch_fn_migrate_solo_qsa_kv_to_paged(
    const FlashNextSoloQsaLayerSrc*    d_solo_layers,
    const FlashNextBatchQsaKvDesc&     kv_desc,
    const FlashNextBatchStateSlabDesc& slab,
    int32_t                            slot_id,
    int32_t                            committed_pos,
    int32_t                            Hkv,
    int32_t                            idx_head_dim,
    int32_t                            idx_raw_ring_mask,
    int32_t                            k4v4_tail_pages,
    cudaStream_t                       stream = nullptr
) {
    if (d_solo_layers == nullptr || committed_pos <= 0 || kv_desc.num_layers <= 0 || Hkv <= 0 || slot_id < 0) {
        return;
    }
    const int32_t n_pages = (committed_pos + 511) / 512;
    const dim3 grid(static_cast<unsigned>(n_pages), static_cast<unsigned>(kv_desc.num_layers));
    fn_migrate_solo_qsa_kv_to_paged_kernel<<<grid, 256, 0, stream>>>(
        d_solo_layers, kv_desc, slab, slot_id, committed_pos, n_pages, Hkv,
        idx_head_dim, idx_raw_ring_mask, k4v4_tail_pages);
}

// Kernel 18: Compact Accepted Multi-Tap Rows `[T_verify, row_elems] -> [T_acc, row_elems]` BF16 (0 B SMEM, 0 B spills)
static __global__ __launch_bounds__(256, 4)
void fn_batch_compact_taps_kernel(
    const __nv_bfloat16* __restrict__ tap_src,  // [T_verify, row_elems]
    const int32_t*       __restrict__ src_rows, // [T_acc]
    __nv_bfloat16*       __restrict__ tap_dst,  // [T_acc, row_elems]
    int T_acc, int row_elems
) {
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= T_acc) return;

    const int src_r = __ldg(src_rows + r);
    const __nv_bfloat16* sp = tap_src + static_cast<size_t>(src_r) * row_elems;
    __nv_bfloat16*       dp = tap_dst + static_cast<size_t>(r) * row_elems;

    const bool vec_ok = ((row_elems & 7) == 0)
                     && ((reinterpret_cast<uintptr_t>(sp) & 15u) == 0u)
                     && ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u);
    if (vec_ok) {
        const int    n8 = row_elems >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(sp);
        uint4*       d4 = reinterpret_cast<uint4*>(dp);
        for (int i = tid; i < n8; i += 256) d4[i] = __ldg(s4 + i);
    } else {
        for (int i = tid; i < row_elems; i += 256) dp[i] = __ldg(sp + i);
    }
}

inline void launch_fn_batch_compact_taps(
    const __nv_bfloat16* tap_src,
    const int32_t*       src_rows,
    __nv_bfloat16*       tap_dst,
    int T_acc, int row_elems,
    cudaStream_t stream = nullptr
) {
    if (T_acc <= 0 || row_elems <= 0 || tap_src == nullptr || src_rows == nullptr || tap_dst == nullptr) return;
    fn_batch_compact_taps_kernel<<<static_cast<unsigned>(T_acc), 256, 0, stream>>>(
        tap_src, src_rows, tap_dst, T_acc, row_elems);
}

} // namespace optc::kernels::fn_batch
