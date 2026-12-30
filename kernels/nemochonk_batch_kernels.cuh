#pragma once
// Phase 4a — NemoChonk-Nano-95B-A7B Continuous Batching (`c=2..64`) Blackwell sm_120a Kernels
// (`kernels/nemochonk_batch_kernels.cuh`, namespace `optc::kernels::nemo_batch`)
//
// Self-contained header-only `static __global__` kernels (ZERO `nemochonk_ops.cuh` include,
// ZERO extern device symbols, ZERO global device BSS arrays).
//
// Hard Blackwell (`sm_120a`) Invariants:
//   - Every kernel is `static __global__`
//   - Static SMEM <= 48 KiB (49,152 B), 0 B dynamic SMEM
//   - 0 B register spills / stack / local memory (`ptxas_nemochonk_spill_smem_gate`)
//   - 0 `[R+UR]` SASS hazard instructions
//   - Every stateful kernel checks `slot < 0 || slot >= max_slots` BEFORE touching
//     `d_slot_ptrs`, `d_block_tables`, `pool_base`, or `out_tokens` (dummy-row `-1` invariance)
//   - Batched QSA decode & varlen natively support arbitrary `1 <= Hq <= 16` (`if (hq < Hq)`)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "ptx_cache_hints.cuh"

namespace optc::kernels::nemo_batch {

// ============================================================================
// Constants, Enums & POD Descriptors (ABI-checked via static_assert in .cu)
// ============================================================================
static constexpr int      kNemoBatchMaxSlots                 = 64;
static constexpr int      kNemoBatchSpecMaxSlots             = 8;
static constexpr int      kNemoBatchSpecMaxTokens            = 32;
static constexpr int      kNemoBatchMaxSubTensors            = 4;
static constexpr int      kNemoBatchMaxTokBudget             = 2048;
static constexpr int      kNemoBatchKvPageTokens             = 512;
static constexpr int      kNemoBatchGdpDk                    = 128;
static constexpr int      kNemoBatchGdpDv                    = 64;
static constexpr int      kNemoBatchGdpP                     = 3;
static constexpr int      kNemoBatchGdpConvK                 = 4;
static constexpr int      kNemoBatchQsaD                     = 256;
static constexpr int      kNemoBatchQsaHqMax                 = 16;
static constexpr int      kNemoBatchIdxH                     = 4;
static constexpr int      kNemoBatchIdxD                     = 128;
static constexpr int      kNemoBatchSamplerStage1Blks        = 64;
static constexpr int      kNemoBatchSamplerMaxTopK           = 64;
static constexpr int      kNemoBatchMaxPenaltyEntriesPerSlot = 16384;
static constexpr int      kNemoBatchGraphPenEntriesCap       = 65536;
static constexpr int      kNemoBatchNumBuckets               = 11;
static constexpr uint32_t kNemoBatchPhiloxSalt               = 0xA511E9B3u;
static constexpr uint64_t kNemoBatchDefaultSeed              = 0x517CC1B727220A95ULL;

enum NemoBatchKvMode : int32_t {
    NEMO_KV_FP16 = 0,
    NEMO_KV_K8V8 = 1,
    NEMO_KV_K4V4 = 2,
};

struct NemoBatchKvPoolDesc {
    uint8_t* pool_base          = nullptr;
    int32_t* d_block_tables     = nullptr;
    int32_t  bt_stride          = 0;
    int32_t  max_slots          = 0;
    int32_t  num_layers         = 0;
    int32_t  page_tokens        = kNemoBatchKvPageTokens;
    int32_t  num_sub_tensors    = 0;
    uint64_t page_stride_bytes  = 0;
    uint64_t layer_stride_bytes = 0;
    uint64_t sub_offsets[kNemoBatchMaxSubTensors] = {0, 0, 0, 0};
    uint64_t sub_bytes[kNemoBatchMaxSubTensors]   = {0, 0, 0, 0};
};

struct NemoBatchStateSlabDesc {
    void* const* d_slot_ptrs    = nullptr;
    size_t       off_gdp_S      = 0;
    size_t       gdp_s_bytes    = 0;
    size_t       off_gdp_conv   = 0;
    size_t       gdp_conv_bytes = 0;
    int32_t      n_gdp_layers   = 0;
    int32_t      max_slots      = kNemoBatchMaxSlots;
    int32_t      s_fp16         = 0;
};

__device__ __forceinline__ float4 gdp_load_s4_f16(const __half* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float4 gdp_round_s4_f16(float4 v) {
    auto r1 = [](float x) -> float {
        const float cl = isnan(x) ? x : fminf(fmaxf(x, -65504.0f), 65504.0f);
        return __half2float(__float2half_rn(cl));
    };
    return make_float4(r1(v.x), r1(v.y), r1(v.z), r1(v.w));
}

__device__ __forceinline__ void gdp_store_s4_f16(__half* p, float4 v) {
    auto clamp_f16 = [](float x) -> float { return isnan(x) ? x : fminf(fmaxf(x, -65504.0f), 65504.0f); };
    uint2 out;
    *reinterpret_cast<__half2*>(&out.x) = __floats2half2_rn(clamp_f16(v.x), clamp_f16(v.y));
    *reinterpret_cast<__half2*>(&out.y) = __floats2half2_rn(clamp_f16(v.z), clamp_f16(v.w));
    *reinterpret_cast<uint2*>(p) = out;
}

static __global__ __launch_bounds__(256, 4)
void nemo_batch_convert_solo_gdp_s_to_fp16_kernel(
    const uint8_t* __restrict__ solo_base,
    size_t                      solo_s_stride_bytes,
    uint8_t*       __restrict__ dst_base,
    size_t                      dst_s_stride_bytes,
    size_t                      n_vec4_per_layer,
    int                         n_gdp_layers
) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= n_gdp_layers) return;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + static_cast<size_t>(threadIdx.x);
    if (idx >= n_vec4_per_layer) return;
    const float* src = reinterpret_cast<const float*>(solo_base + static_cast<size_t>(g) * solo_s_stride_bytes);
    __half*      dst = reinterpret_cast<__half*>(dst_base + static_cast<size_t>(g) * dst_s_stride_bytes);
    const float4 v = *reinterpret_cast<const float4*>(src + idx * 4ULL);
    gdp_store_s4_f16(dst + idx * 4ULL, v);
}

struct NemoBatchGdpCommitCacheDesc {
    float*         k_norm           = nullptr; // [n_layers][T_cap, H, 3, 128] FP32
    float*         v_tilde          = nullptr; // [n_layers][T_cap, H, 3, 64]  FP32
    float*         beta_decay       = nullptr; // [n_layers][T_cap, H, 4]      FP32
    __nv_bfloat16* conv_in          = nullptr; // [n_layers][T_cap, d_tot]     BF16
    size_t         k_layer_elems    = 0;
    size_t         v_layer_elems    = 0;
    size_t         bd_layer_elems   = 0;
    size_t         conv_layer_elems = 0;
    int32_t        n_layers         = 0;
    int32_t        T_cap            = 0;
    int32_t        H                = 0;
    int32_t        d_tot            = 0;
};

struct NemoBatchSampleParamsDevice {
    float    temperature        = 0.0f;
    float    top_p              = 1.0f;
    float    min_p              = 0.0f;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    float    repetition_penalty = 1.0f;
    int32_t  top_k              = 1;
    int32_t  pos                = 0;
    uint64_t seed               = kNemoBatchDefaultSeed;
};

struct NemoBatchPenaltyEntry {
    int32_t token_id = -1;
    int32_t count    = 0;
};

struct NemoBatchPenaltyCsrDesc {
    const NemoBatchPenaltyEntry* entries     = nullptr;
    const int32_t*               row_offsets = nullptr;
    const int32_t*               use_pen     = nullptr;
    const int32_t*               overflow    = nullptr;
};

struct NemoSoloQsaLayerSrc {
    const uint8_t* k_pages            = nullptr;
    const uint8_t* v_pages            = nullptr;
    const float*   k_scales           = nullptr;
    const float*   v_scales           = nullptr;
    const uint8_t* k_idx_pages        = nullptr;
    const uint8_t* k_idx_scales_ue8m0 = nullptr;
};

__host__ __device__ inline constexpr size_t kv_half_bytes(NemoBatchKvMode mode) noexcept {
    if (mode == NEMO_KV_FP16) return static_cast<size_t>(kNemoBatchKvPageTokens) * kNemoBatchQsaD * sizeof(__half);
    if (mode == NEMO_KV_K8V8) return static_cast<size_t>(kNemoBatchKvPageTokens) * kNemoBatchQsaD * sizeof(int8_t);
    return static_cast<size_t>(kNemoBatchKvPageTokens) * (kNemoBatchQsaD / 2) * sizeof(uint8_t);
}

__host__ __device__ inline constexpr size_t kv_scale_half_bytes() noexcept {
    return static_cast<size_t>(kNemoBatchKvPageTokens) * sizeof(float); // 2,048 B
}

// ============================================================================
// Self-Contained Device Math & Conversion Helpers (Exact Solo Parity)
// ============================================================================
template <typename T>
__device__ __forceinline__ float to_f32(T v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __half2float(v);
    } else {
        return __bfloat162float(v);
    }
}

template <typename T>
__device__ __forceinline__ T from_f32(float v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __float2half_rn(v);
    } else {
        return __float2bfloat16_rn(v);
    }
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ uint32_t pack_half2_u32(__half lo, __half hi) {
    __half2 h2 = __halves2half2(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void store4_f16(__half* dst, float r0, float r1, float r2, float r3) {
    uint2 raw;
    auto* h2 = reinterpret_cast<__half2*>(&raw);
    h2[0] = __floats2half2_rn(r0, r1);
    h2[1] = __floats2half2_rn(r2, r3);
    *reinterpret_cast<uint2*>(dst) = raw;
}

__device__ __forceinline__ uint8_t ue8m0_ceil_exp_from_amax_e4m3(float amax) {
    const float raw = fmaxf(amax * (1.0f / 448.0f), 1.17549435e-38f);
    const uint32_t bits = __float_as_uint(raw);
    const uint32_t ceil_exp = ((bits + 0x007FFFFFu) & 0x7F800000u) >> 23;
    const uint32_t clamped = (ceil_exp < 1u) ? 1u : ((ceil_exp > 253u) ? 253u : ceil_exp);
    return static_cast<uint8_t>(clamped);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t exp_u8) {
    return __uint_as_float(static_cast<uint32_t>(exp_u8) << 23);
}

__device__ __forceinline__ float ue8m0_inv_to_f32(uint8_t exp_u8) {
    return __uint_as_float((254u - static_cast<uint32_t>(exp_u8)) << 23);
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_u16(float v0, float v1) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4_u32(float v0, float v1, float v2, float v3) {
    const uint32_t lo = static_cast<uint32_t>(f32x2_to_e4m3x2_u16(v0, v1));
    const uint32_t hi = static_cast<uint32_t>(f32x2_to_e4m3x2_u16(v2, v3));
    return lo | (hi << 16);
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float v) {
    if (isnan(v)) return 0u;
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ uint32_t samp_f32_to_sortable(float v) {
    v += 0.0f; // canonicalize -0.0f -> +0.0f matching solo sampler
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void store_release_sys_s32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile int32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ float philox4x32_10_u01(uint64_t seed, uint32_t pos, uint32_t salt) {
    uint32_t c0 = pos;
    uint32_t c1 = salt;
    uint32_t c2 = 0x9E3779B9u;
    uint32_t c3 = 0xBB67AE85u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    const float u = static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

__device__ __forceinline__ size_t paged_layer_base(
    const NemoBatchKvPoolDesc& kv_desc, int32_t phys_page, int qsa_layer_idx
) {
    return static_cast<size_t>(phys_page) * static_cast<size_t>(kv_desc.page_stride_bytes)
         + static_cast<size_t>(qsa_layer_idx) * static_cast<size_t>(kv_desc.layer_stride_bytes);
}

// ============================================================================
// Kernel #1: Batched GDP Causal Conv1d(k=4) + SiLU — Decode (`B <= 64`)
//   Grid: dim3(cdiv(d_tot, 128), B), Block: 128, Static SMEM: 0 B
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void nemo_batch_gdp_conv1d_silu_decode_kernel(
    const __half* __restrict__ q_raw,           // [B, d_q] (or packed [B, d_tot] if k_raw == nullptr)
    const __half* __restrict__ k_raw,           // [B, d_k] or nullptr
    const __half* __restrict__ v_raw,           // [B, d_v] or nullptr
    const __nv_bfloat16* __restrict__ conv_w,   // [d_tot, 4]
    const float* __restrict__ conv_bias,        // optional [d_tot]
    NemoBatchStateSlabDesc slab,
    int gdp_layer_idx,
    const int32_t* __restrict__ d_row_slot_ids, // [B]
    float* __restrict__ q_out,                  // [B, d_q] (or packed [B, d_tot])
    float* __restrict__ k_out,                  // [B, d_k] or nullptr
    float* __restrict__ v_out,                  // [B, d_v] or nullptr
    int B, int d_q, int d_k, int d_v
) {
    const int d_tot = d_q + d_k + d_v;
    const int r = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (r >= B || c >= d_tot) return;

    const int32_t slot = d_row_slot_ids[r];
    if (slot < 0 || slot >= slab.max_slots) return;

    uint8_t* slot_base = static_cast<uint8_t*>(slab.d_slot_ptrs[slot]);
    if (slot_base == nullptr) return;

    __nv_bfloat16* conv_live = reinterpret_cast<__nv_bfloat16*>(
        slot_base + slab.off_gdp_conv + static_cast<size_t>(gdp_layer_idx) * slab.gdp_conv_bytes);

    const float w0 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 0));
    const float w1 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 1));
    const float w2 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 2));
    const float w3 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 3));
    const float b  = (conv_bias != nullptr) ? __ldg(conv_bias + c) : 0.0f;

    const float s0 = to_f32(conv_live[static_cast<size_t>(0) * d_tot + c]);
    const float s1 = to_f32(conv_live[static_cast<size_t>(1) * d_tot + c]);
    const float s2 = to_f32(conv_live[static_cast<size_t>(2) * d_tot + c]);

    const __half* in_base = q_raw;
    int in_stride = d_tot;
    int in_col = c;
    if (k_raw != nullptr) {
        if (c < d_q) {
            in_base = q_raw; in_stride = d_q; in_col = c;
        } else if (c < d_q + d_k) {
            in_base = k_raw; in_stride = d_k; in_col = c - d_q;
        } else {
            in_base = v_raw; in_stride = d_v; in_col = c - d_q - d_k;
        }
    }

    float* out_base = q_out;
    int out_stride = d_tot;
    int out_col = c;
    if (k_out != nullptr) {
        if (c < d_q) {
            out_base = q_out; out_stride = d_q; out_col = c;
        } else if (c < d_q + d_k) {
            out_base = k_out; out_stride = d_k; out_col = c - d_q;
        } else {
            out_base = v_out; out_stride = d_v; out_col = c - d_q - d_k;
        }
    }

    const float u = to_f32(in_base[static_cast<size_t>(r) * in_stride + in_col]);
    const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, u, b))));
    out_base[static_cast<size_t>(r) * out_stride + out_col] = silu_f32(acc);

    conv_live[static_cast<size_t>(0) * d_tot + c] = from_f32<__nv_bfloat16>(s1);
    conv_live[static_cast<size_t>(1) * d_tot + c] = from_f32<__nv_bfloat16>(s2);
    conv_live[static_cast<size_t>(2) * d_tot + c] = from_f32<__nv_bfloat16>(u);
}

// ============================================================================
// Kernel #2: Batched GDP Causal Conv1d(k=4) + SiLU — Varlen Prefill
//   Grid: dim3(cdiv(d_tot, 128), n_seqs), Block: 128, Static SMEM: 0 B
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void nemo_batch_gdp_conv1d_silu_varlen_kernel(
    const __half* __restrict__ q_raw,
    const __half* __restrict__ k_raw,
    const __half* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ conv_bias,
    NemoBatchStateSlabDesc slab,
    int gdp_layer_idx,
    const int32_t* __restrict__ d_seq_slot_ids,
    const int32_t* __restrict__ d_seq_row_offsets,
    const int32_t* __restrict__ d_seq_row_lens,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int n_seqs, int d_q, int d_k, int d_v,
    int spec_read_only = 0,
    __nv_bfloat16* __restrict__ conv_in_cache = nullptr
) {
    const int d_tot = d_q + d_k + d_v;
    const int seq = static_cast<int>(blockIdx.y);
    const int c   = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (seq >= n_seqs || c >= d_tot) return;

    const int32_t slot = d_seq_slot_ids[seq];
    if (slot < 0 || slot >= slab.max_slots) return;

    const int r0  = d_seq_row_offsets[seq];
    const int len = (d_seq_row_lens != nullptr)
        ? d_seq_row_lens[seq]
        : (d_seq_row_offsets[seq + 1] - r0);
    if (len <= 0) return;

    uint8_t* slot_base = static_cast<uint8_t*>(slab.d_slot_ptrs[slot]);
    if (slot_base == nullptr) return;

    __nv_bfloat16* conv_live = reinterpret_cast<__nv_bfloat16*>(
        slot_base + slab.off_gdp_conv + static_cast<size_t>(gdp_layer_idx) * slab.gdp_conv_bytes);

    const float w0 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 0));
    const float w1 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 1));
    const float w2 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 2));
    const float w3 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 3));
    const float b  = (conv_bias != nullptr) ? __ldg(conv_bias + c) : 0.0f;

    float s0 = to_f32(conv_live[static_cast<size_t>(0) * d_tot + c]);
    float s1 = to_f32(conv_live[static_cast<size_t>(1) * d_tot + c]);
    float s2 = to_f32(conv_live[static_cast<size_t>(2) * d_tot + c]);

    const __half* in_base = q_raw;
    int in_stride = d_tot;
    int in_col = c;
    if (k_raw != nullptr) {
        if (c < d_q) {
            in_base = q_raw; in_stride = d_q; in_col = c;
        } else if (c < d_q + d_k) {
            in_base = k_raw; in_stride = d_k; in_col = c - d_q;
        } else {
            in_base = v_raw; in_stride = d_v; in_col = c - d_q - d_k;
        }
    }

    float* out_base = q_out;
    int out_stride = d_tot;
    int out_col = c;
    if (k_out != nullptr) {
        if (c < d_q) {
            out_base = q_out; out_stride = d_q; out_col = c;
        } else if (c < d_q + d_k) {
            out_base = k_out; out_stride = d_k; out_col = c - d_q;
        } else {
            out_base = v_out; out_stride = d_v; out_col = c - d_q - d_k;
        }
    }

    const int r_end = r0 + len;
    for (int t = r0; t < r_end; ++t) {
        const float u = to_f32(in_base[static_cast<size_t>(t) * in_stride + in_col]);
        const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, u, b))));
        out_base[static_cast<size_t>(t) * out_stride + out_col] = silu_f32(acc);
        if (conv_in_cache != nullptr) {
            const __nv_bfloat16 u_bf16 = from_f32<__nv_bfloat16>(u);
            conv_in_cache[static_cast<size_t>(t) * d_tot + c] = u_bf16;
            s0 = s1;
            s1 = s2;
            s2 = to_f32(u_bf16);
        } else {
            s0 = s1;
            s1 = s2;
            s2 = u;
        }
    }

    if (spec_read_only == 0) {
        conv_live[static_cast<size_t>(0) * d_tot + c] = from_f32<__nv_bfloat16>(s0);
        conv_live[static_cast<size_t>(1) * d_tot + c] = from_f32<__nv_bfloat16>(s1);
        conv_live[static_cast<size_t>(2) * d_tot + c] = from_f32<__nv_bfloat16>(s2);
    }
}

// ============================================================================
// Shared Device Step Body for Kernels #3 & #4 (GDP P=3 Householder + Gated RMSNorm)
//   256 threads = 64 `Dv` rows (`v_row = tid >> 2`) x 4 `Dk` quads (`k_grp = tid & 3`).
//   Each thread holds 32 FP32 `S` regs (`8 float4`s); 3,088 B SMEM; 0 B spills!
// ============================================================================
__device__ __forceinline__ void gdp_step_one_token_256(
    const float* __restrict__ q_tilde,
    const float* __restrict__ k_tilde,
    const float* __restrict__ v_tilde,
    const __half* __restrict__ z_gate,
    const __half* __restrict__ b_raw,
    const __half* __restrict__ a_raw,
    __half* __restrict__ out,
    int t, int h, int H,
    int warp, int lane, int v_row, int k_grp,
    float neg_exp_a, float dt_b, float ow0, float ow1,
    float rms_norm_eps, bool has_decay_lower_bound, float decay_lower_bound,
    float* __restrict__ sh_q,
    float sh_k[kNemoBatchGdpP][kNemoBatchGdpDk],
    float sh_v[kNemoBatchGdpP][kNemoBatchGdpDv],
    float* __restrict__ sh_o,
    float* __restrict__ sh_beta,
    float& sh_decay,
    float4& s0, float4& s1, float4& s2, float4& s3,
    float4& s4, float4& s5, float4& s6, float4& s7,
    float* __restrict__ k_norm_cache = nullptr,
    float* __restrict__ v_tilde_cache = nullptr,
    float* __restrict__ beta_decay_cache = nullptr
) {
    constexpr int DK = kNemoBatchGdpDk;
    constexpr int DV = kNemoBatchGdpDv;
    constexpr int P  = kNemoBatchGdpP;
    constexpr float q_scale = 0.08838834764831845f; // 128^-0.5

    // 1) Cooperatively load & L2-normalize q[t,h], k[t,h,0..2], v[t,h,0..2], beta, decay
    if (warp < 4) {
        const float* src = (warp == 0)
            ? (q_tilde + (static_cast<size_t>(t) * H + h) * DK)
            : (k_tilde + ((static_cast<size_t>(t) * H + h) * P + (warp - 1)) * DK);
        const float4 xv = *reinterpret_cast<const float4*>(src + lane * 4);
        float ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss + 1e-6f) * ((warp == 0) ? q_scale : 1.0f);
        const float4 nv = make_float4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
        float* dst = (warp == 0) ? sh_q : sh_k[warp - 1];
        *reinterpret_cast<float4*>(dst + lane * 4) = nv;
        if (warp >= 1 && k_norm_cache != nullptr) {
            const size_t kc_off = ((static_cast<size_t>(t) * H + h) * P + (warp - 1)) * DK + lane * 4;
            *reinterpret_cast<float4*>(k_norm_cache + kc_off) = nv;
        }
    } else if (warp == 4) {
        const float* vbase = v_tilde + (static_cast<size_t>(t) * H + h) * P * DV;
        float* vdst = (v_tilde_cache != nullptr)
            ? (v_tilde_cache + (static_cast<size_t>(t) * H + h) * P * DV)
            : nullptr;
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const float v0 = vbase[p * DV + lane];
            const float v1 = vbase[p * DV + lane + 32];
            sh_v[p][lane]      = v0;
            sh_v[p][lane + 32] = v1;
            if (vdst != nullptr) {
                vdst[p * DV + lane]      = v0;
                vdst[p * DV + lane + 32] = v1;
            }
        }
        if (lane < P) {
            const float bv = sigmoid_f32(__half2float(b_raw[(static_cast<size_t>(t) * H + h) * P + lane]));
            sh_beta[lane] = bv;
            if (beta_decay_cache != nullptr) {
                beta_decay_cache[(static_cast<size_t>(t) * H + h) * (P + 1) + lane] = bv;
            }
        }
        if (lane == 0) {
            float gv = neg_exp_a * softplus_f32(__half2float(a_raw[static_cast<size_t>(t) * H + h]) + dt_b);
            if (has_decay_lower_bound) gv = fmaxf(gv, decay_lower_bound);
            const float dv = expf(gv);
            sh_decay = dv;
            if (beta_decay_cache != nullptr) {
                beta_decay_cache[(static_cast<size_t>(t) * H + h) * (P + 1) + P] = dv;
            }
        }
    }
    __syncthreads();

    // 2) Scalar decay + P=3 sequential rank-1 Householder updates (2-step quad reduction, ZERO barriers!)
    const float decay = sh_decay;
    s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
    s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
    s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
    s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;
    s4.x *= decay; s4.y *= decay; s4.z *= decay; s4.w *= decay;
    s5.x *= decay; s5.y *= decay; s5.z *= decay; s5.w *= decay;
    s6.x *= decay; s6.y *= decay; s6.z *= decay; s6.w *= decay;
    s7.x *= decay; s7.y *= decay; s7.z *= decay; s7.w *= decay;

    #pragma unroll 1
    for (int p = 0; p < P; ++p) {
        const float* kp = sh_k[p] + k_grp * 4;
        float pred = 0.0f;
        {
            const float4 k0 = *reinterpret_cast<const float4*>(kp +  0);
            const float4 k1 = *reinterpret_cast<const float4*>(kp + 16);
            const float4 k2 = *reinterpret_cast<const float4*>(kp + 32);
            const float4 k3 = *reinterpret_cast<const float4*>(kp + 48);
            pred = fmaf(s0.x, k0.x, pred); pred = fmaf(s0.y, k0.y, pred); pred = fmaf(s0.z, k0.z, pred); pred = fmaf(s0.w, k0.w, pred);
            pred = fmaf(s1.x, k1.x, pred); pred = fmaf(s1.y, k1.y, pred); pred = fmaf(s1.z, k1.z, pred); pred = fmaf(s1.w, k1.w, pred);
            pred = fmaf(s2.x, k2.x, pred); pred = fmaf(s2.y, k2.y, pred); pred = fmaf(s2.z, k2.z, pred); pred = fmaf(s2.w, k2.w, pred);
            pred = fmaf(s3.x, k3.x, pred); pred = fmaf(s3.y, k3.y, pred); pred = fmaf(s3.z, k3.z, pred); pred = fmaf(s3.w, k3.w, pred);
        }
        {
            const float4 k4 = *reinterpret_cast<const float4*>(kp +  64);
            const float4 k5 = *reinterpret_cast<const float4*>(kp +  80);
            const float4 k6 = *reinterpret_cast<const float4*>(kp +  96);
            const float4 k7 = *reinterpret_cast<const float4*>(kp + 112);
            pred = fmaf(s4.x, k4.x, pred); pred = fmaf(s4.y, k4.y, pred); pred = fmaf(s4.z, k4.z, pred); pred = fmaf(s4.w, k4.w, pred);
            pred = fmaf(s5.x, k5.x, pred); pred = fmaf(s5.y, k5.y, pred); pred = fmaf(s5.z, k5.z, pred); pred = fmaf(s5.w, k5.w, pred);
            pred = fmaf(s6.x, k6.x, pred); pred = fmaf(s6.y, k6.y, pred); pred = fmaf(s6.z, k6.z, pred); pred = fmaf(s6.w, k6.w, pred);
            pred = fmaf(s7.x, k7.x, pred); pred = fmaf(s7.y, k7.y, pred); pred = fmaf(s7.z, k7.z, pred); pred = fmaf(s7.w, k7.w, pred);
        }
        pred += __shfl_xor_sync(0xffffffffu, pred, 2);
        pred += __shfl_xor_sync(0xffffffffu, pred, 1);

        const float delta = (sh_v[p][v_row] - pred) * sh_beta[p];
        {
            const float4 k0 = *reinterpret_cast<const float4*>(kp +  0);
            const float4 k1 = *reinterpret_cast<const float4*>(kp + 16);
            const float4 k2 = *reinterpret_cast<const float4*>(kp + 32);
            const float4 k3 = *reinterpret_cast<const float4*>(kp + 48);
            s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y); s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
            s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y); s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
            s2.x = fmaf(delta, k2.x, s2.x); s2.y = fmaf(delta, k2.y, s2.y); s2.z = fmaf(delta, k2.z, s2.z); s2.w = fmaf(delta, k2.w, s2.w);
            s3.x = fmaf(delta, k3.x, s3.x); s3.y = fmaf(delta, k3.y, s3.y); s3.z = fmaf(delta, k3.z, s3.z); s3.w = fmaf(delta, k3.w, s3.w);
        }
        {
            const float4 k4 = *reinterpret_cast<const float4*>(kp +  64);
            const float4 k5 = *reinterpret_cast<const float4*>(kp +  80);
            const float4 k6 = *reinterpret_cast<const float4*>(kp +  96);
            const float4 k7 = *reinterpret_cast<const float4*>(kp + 112);
            s4.x = fmaf(delta, k4.x, s4.x); s4.y = fmaf(delta, k4.y, s4.y); s4.z = fmaf(delta, k4.z, s4.z); s4.w = fmaf(delta, k4.w, s4.w);
            s5.x = fmaf(delta, k5.x, s5.x); s5.y = fmaf(delta, k5.y, s5.y); s5.z = fmaf(delta, k5.z, s5.z); s5.w = fmaf(delta, k5.w, s5.w);
            s6.x = fmaf(delta, k6.x, s6.x); s6.y = fmaf(delta, k6.y, s6.y); s6.z = fmaf(delta, k6.z, s6.z); s6.w = fmaf(delta, k6.w, s6.w);
            s7.x = fmaf(delta, k7.x, s7.x); s7.y = fmaf(delta, k7.y, s7.y); s7.z = fmaf(delta, k7.z, s7.z); s7.w = fmaf(delta, k7.w, s7.w);
        }
    }

    // 3) Query output o[t, h, v_row] = dot(S[v_row, :], sh_q) * silu(z_gate)
    {
        const float* qp = sh_q + k_grp * 4;
        float ov = 0.0f;
        {
            const float4 q0 = *reinterpret_cast<const float4*>(qp +  0);
            const float4 q1 = *reinterpret_cast<const float4*>(qp + 16);
            const float4 q2 = *reinterpret_cast<const float4*>(qp + 32);
            const float4 q3 = *reinterpret_cast<const float4*>(qp + 48);
            ov = fmaf(s0.x, q0.x, ov); ov = fmaf(s0.y, q0.y, ov); ov = fmaf(s0.z, q0.z, ov); ov = fmaf(s0.w, q0.w, ov);
            ov = fmaf(s1.x, q1.x, ov); ov = fmaf(s1.y, q1.y, ov); ov = fmaf(s1.z, q1.z, ov); ov = fmaf(s1.w, q1.w, ov);
            ov = fmaf(s2.x, q2.x, ov); ov = fmaf(s2.y, q2.y, ov); ov = fmaf(s2.z, q2.z, ov); ov = fmaf(s2.w, q2.w, ov);
            ov = fmaf(s3.x, q3.x, ov); ov = fmaf(s3.y, q3.y, ov); ov = fmaf(s3.z, q3.z, ov); ov = fmaf(s3.w, q3.w, ov);
        }
        {
            const float4 q4 = *reinterpret_cast<const float4*>(qp +  64);
            const float4 q5 = *reinterpret_cast<const float4*>(qp +  80);
            const float4 q6 = *reinterpret_cast<const float4*>(qp +  96);
            const float4 q7 = *reinterpret_cast<const float4*>(qp + 112);
            ov = fmaf(s4.x, q4.x, ov); ov = fmaf(s4.y, q4.y, ov); ov = fmaf(s4.z, q4.z, ov); ov = fmaf(s4.w, q4.w, ov);
            ov = fmaf(s5.x, q5.x, ov); ov = fmaf(s5.y, q5.y, ov); ov = fmaf(s5.z, q5.z, ov); ov = fmaf(s5.w, q5.w, ov);
            ov = fmaf(s6.x, q6.x, ov); ov = fmaf(s6.y, q6.y, ov); ov = fmaf(s6.z, q6.z, ov); ov = fmaf(s6.w, q6.w, ov);
            ov = fmaf(s7.x, q7.x, ov); ov = fmaf(s7.y, q7.y, ov); ov = fmaf(s7.z, q7.z, ov); ov = fmaf(s7.w, q7.w, ov);
        }
        ov += __shfl_xor_sync(0xffffffffu, ov, 2);
        ov += __shfl_xor_sync(0xffffffffu, ov, 1);

        if (k_grp == 0) {
            const float zv = __half2float(z_gate[(static_cast<size_t>(t) * H + h) * DV + v_row]);
            sh_o[v_row] = ov * silu_f32(zv);
        }
    }
    __syncthreads();

    // 4) Single-warp gate-first per-head RMSNorm across DV=64
    if (warp == 0) {
        const float u0 = sh_o[lane];
        const float u1 = sh_o[lane + 32];
        float ssq = fmaf(u0, u0, u1 * u1);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        const float inv_rms = rsqrtf(ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
        const size_t o_base = (static_cast<size_t>(t) * H + h) * DV;
        out[o_base + lane]      = __float2half_rn(u0 * inv_rms * ow0);
        out[o_base + lane + 32] = __float2half_rn(u1 * inv_rms * ow1);
    }
}

// ============================================================================
// Kernel #3: Batched GDP P=3 Householder Decode + Gated SiLU + RMSNorm (`B <= 64`)
//   Grid: dim3(H, B), Block: 256, Static SMEM: 3,088 B (~3.0 KiB), 0 B spills!
// ============================================================================
template <bool S_FP16 = false>
static __global__ __launch_bounds__(256, 2)
void nemo_batch_gdp_decode_fused_kernel(
    const float* __restrict__ q_tilde,
    const float* __restrict__ k_tilde,
    const float* __restrict__ v_tilde,
    const __half* __restrict__ z_gate,
    const __half* __restrict__ b_raw,
    const __half* __restrict__ a_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    NemoBatchStateSlabDesc slab,
    int gdp_layer_idx,
    const int32_t* __restrict__ d_row_slot_ids,
    __half* __restrict__ out,
    int B, int H,
    float rms_norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
    constexpr int DK = kNemoBatchGdpDk;
    constexpr int DV = kNemoBatchGdpDv;
    constexpr int P  = kNemoBatchGdpP;

    const int h = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (h >= H || r >= B) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int32_t slot = d_row_slot_ids[r];
    if (slot < 0 || slot >= slab.max_slots) {
        if (tid < DV) out[(static_cast<size_t>(r) * H + h) * DV + tid] = __float2half_rn(0.0f);
        return;
    }

    uint8_t* slot_base = static_cast<uint8_t*>(slab.d_slot_ptrs[slot]);
    if (slot_base == nullptr) {
        if (tid < DV) out[(static_cast<size_t>(r) * H + h) * DV + tid] = __float2half_rn(0.0f);
        return;
    }

    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int v_row = tid >> 2; // 0..63
    const int k_grp = tid & 3;  // 0..3

    const float neg_exp_a = -expf(__ldg(A_log + h));
    const float dt_b      = __ldg(dt_bias + h);
    const float ow0       = (warp == 0) ? __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane)      : 0.0f;
    const float ow1       = (warp == 0) ? __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane + 32) : 0.0f;

    uint8_t* S_raw = slot_base + slab.off_gdp_S + static_cast<size_t>(gdp_layer_idx) * slab.gdp_s_bytes;
    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;

    float4 s0, s1, s2, s3, s4, s5, s6, s7;
    if constexpr (S_FP16) {
        const __half* S_h = reinterpret_cast<const __half*>(S_raw);
        s0 = gdp_load_s4_f16(S_h + row_s_off +   0);
        s1 = gdp_load_s4_f16(S_h + row_s_off +  16);
        s2 = gdp_load_s4_f16(S_h + row_s_off +  32);
        s3 = gdp_load_s4_f16(S_h + row_s_off +  48);
        s4 = gdp_load_s4_f16(S_h + row_s_off +  64);
        s5 = gdp_load_s4_f16(S_h + row_s_off +  80);
        s6 = gdp_load_s4_f16(S_h + row_s_off +  96);
        s7 = gdp_load_s4_f16(S_h + row_s_off + 112);
    } else {
        const float* S_live = reinterpret_cast<const float*>(S_raw);
        s0 = *reinterpret_cast<const float4*>(S_live + row_s_off +   0);
        s1 = *reinterpret_cast<const float4*>(S_live + row_s_off +  16);
        s2 = *reinterpret_cast<const float4*>(S_live + row_s_off +  32);
        s3 = *reinterpret_cast<const float4*>(S_live + row_s_off +  48);
        s4 = *reinterpret_cast<const float4*>(S_live + row_s_off +  64);
        s5 = *reinterpret_cast<const float4*>(S_live + row_s_off +  80);
        s6 = *reinterpret_cast<const float4*>(S_live + row_s_off +  96);
        s7 = *reinterpret_cast<const float4*>(S_live + row_s_off + 112);
    }

    __shared__ float sh_q[DK];
    __shared__ float sh_k[P][DK];
    __shared__ float sh_v[P][DV];
    __shared__ float sh_o[DV];
    __shared__ float sh_beta[P];
    __shared__ float sh_decay;

    gdp_step_one_token_256(
        q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw, out,
        r, h, H, warp, lane, v_row, k_grp,
        neg_exp_a, dt_b, ow0, ow1,
        rms_norm_eps, has_decay_lower_bound, decay_lower_bound,
        sh_q, sh_k, sh_v, sh_o, sh_beta, sh_decay,
        s0, s1, s2, s3, s4, s5, s6, s7);

    if constexpr (S_FP16) {
        __half* S_h = reinterpret_cast<__half*>(S_raw);
        gdp_store_s4_f16(S_h + row_s_off +   0, s0);
        gdp_store_s4_f16(S_h + row_s_off +  16, s1);
        gdp_store_s4_f16(S_h + row_s_off +  32, s2);
        gdp_store_s4_f16(S_h + row_s_off +  48, s3);
        gdp_store_s4_f16(S_h + row_s_off +  64, s4);
        gdp_store_s4_f16(S_h + row_s_off +  80, s5);
        gdp_store_s4_f16(S_h + row_s_off +  96, s6);
        gdp_store_s4_f16(S_h + row_s_off + 112, s7);
    } else {
        float* S_live = reinterpret_cast<float*>(S_raw);
        *reinterpret_cast<float4*>(S_live + row_s_off +   0) = s0;
        *reinterpret_cast<float4*>(S_live + row_s_off +  16) = s1;
        *reinterpret_cast<float4*>(S_live + row_s_off +  32) = s2;
        *reinterpret_cast<float4*>(S_live + row_s_off +  48) = s3;
        *reinterpret_cast<float4*>(S_live + row_s_off +  64) = s4;
        *reinterpret_cast<float4*>(S_live + row_s_off +  80) = s5;
        *reinterpret_cast<float4*>(S_live + row_s_off +  96) = s6;
        *reinterpret_cast<float4*>(S_live + row_s_off + 112) = s7;
    }
}

// ============================================================================
// Kernel #4: Batched GDP P=3 Householder Varlen Prefill (`n_seqs <= 64`)
//   Grid: dim3(H, n_seqs), Block: 256, Static SMEM: 3,088 B (~3.0 KiB), 0 B spills!
//   Loads `S` ONCE from HBM, streams all `len` tokens in registers, stores `S` ONCE!
// ============================================================================
template <bool S_FP16 = false>
static __global__ __launch_bounds__(256, 2)
void nemo_batch_gdp_varlen_kernel(
    const float* __restrict__ q_tilde,
    const float* __restrict__ k_tilde,
    const float* __restrict__ v_tilde,
    const __half* __restrict__ z_gate,
    const __half* __restrict__ b_raw,
    const __half* __restrict__ a_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    NemoBatchStateSlabDesc slab,
    int gdp_layer_idx,
    const int32_t* __restrict__ d_seq_slot_ids,
    const int32_t* __restrict__ d_seq_row_offsets,
    const int32_t* __restrict__ d_seq_row_lens,
    __half* __restrict__ out,
    int n_seqs, int H,
    float rms_norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound,
    int spec_read_only = 0,
    float* __restrict__ k_norm_cache = nullptr,
    float* __restrict__ v_tilde_cache = nullptr,
    float* __restrict__ beta_decay_cache = nullptr
) {
    constexpr int DK = kNemoBatchGdpDk;
    constexpr int DV = kNemoBatchGdpDv;
    constexpr int P  = kNemoBatchGdpP;

    const int h   = static_cast<int>(blockIdx.x);
    const int seq = static_cast<int>(blockIdx.y);
    if (h >= H || seq >= n_seqs) return;

    const int r0  = d_seq_row_offsets[seq];
    const int len = (d_seq_row_lens != nullptr)
        ? d_seq_row_lens[seq]
        : (d_seq_row_offsets[seq + 1] - r0);
    if (len <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int32_t slot = d_seq_slot_ids[seq];
    if (slot < 0 || slot >= slab.max_slots) {
        if (tid < DV) {
            for (int t = r0; t < r0 + len; ++t) {
                out[(static_cast<size_t>(t) * H + h) * DV + tid] = __float2half_rn(0.0f);
            }
        }
        return;
    }

    uint8_t* slot_base = static_cast<uint8_t*>(slab.d_slot_ptrs[slot]);
    if (slot_base == nullptr) {
        if (tid < DV) {
            for (int t = r0; t < r0 + len; ++t) {
                out[(static_cast<size_t>(t) * H + h) * DV + tid] = __float2half_rn(0.0f);
            }
        }
        return;
    }

    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int v_row = tid >> 2;
    const int k_grp = tid & 3;

    const float neg_exp_a = -expf(__ldg(A_log + h));
    const float dt_b      = __ldg(dt_bias + h);
    const float ow0       = (warp == 0) ? __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane)      : 0.0f;
    const float ow1       = (warp == 0) ? __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane + 32) : 0.0f;

    uint8_t* S_raw = slot_base + slab.off_gdp_S + static_cast<size_t>(gdp_layer_idx) * slab.gdp_s_bytes;
    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;

    float4 s0, s1, s2, s3, s4, s5, s6, s7;
    if constexpr (S_FP16) {
        const __half* S_h = reinterpret_cast<const __half*>(S_raw);
        s0 = gdp_load_s4_f16(S_h + row_s_off +   0);
        s1 = gdp_load_s4_f16(S_h + row_s_off +  16);
        s2 = gdp_load_s4_f16(S_h + row_s_off +  32);
        s3 = gdp_load_s4_f16(S_h + row_s_off +  48);
        s4 = gdp_load_s4_f16(S_h + row_s_off +  64);
        s5 = gdp_load_s4_f16(S_h + row_s_off +  80);
        s6 = gdp_load_s4_f16(S_h + row_s_off +  96);
        s7 = gdp_load_s4_f16(S_h + row_s_off + 112);
    } else {
        const float* S_live = reinterpret_cast<const float*>(S_raw);
        s0 = *reinterpret_cast<const float4*>(S_live + row_s_off +   0);
        s1 = *reinterpret_cast<const float4*>(S_live + row_s_off +  16);
        s2 = *reinterpret_cast<const float4*>(S_live + row_s_off +  32);
        s3 = *reinterpret_cast<const float4*>(S_live + row_s_off +  48);
        s4 = *reinterpret_cast<const float4*>(S_live + row_s_off +  64);
        s5 = *reinterpret_cast<const float4*>(S_live + row_s_off +  80);
        s6 = *reinterpret_cast<const float4*>(S_live + row_s_off +  96);
        s7 = *reinterpret_cast<const float4*>(S_live + row_s_off + 112);
    }

    __shared__ float sh_q[DK];
    __shared__ float sh_k[P][DK];
    __shared__ float sh_v[P][DV];
    __shared__ float sh_o[DV];
    __shared__ float sh_beta[P];
    __shared__ float sh_decay;

    const int r_end = r0 + len;
    for (int t = r0; t < r_end; ++t) {
        gdp_step_one_token_256(
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw, out,
            t, h, H, warp, lane, v_row, k_grp,
            neg_exp_a, dt_b, ow0, ow1,
            rms_norm_eps, has_decay_lower_bound, decay_lower_bound,
            sh_q, sh_k, sh_v, sh_o, sh_beta, sh_decay,
            s0, s1, s2, s3, s4, s5, s6, s7,
            k_norm_cache, v_tilde_cache, beta_decay_cache);
        if constexpr (S_FP16) {
            if (spec_read_only != 0 && t + 1 < r_end) {
                s0 = gdp_round_s4_f16(s0); s1 = gdp_round_s4_f16(s1);
                s2 = gdp_round_s4_f16(s2); s3 = gdp_round_s4_f16(s3);
                s4 = gdp_round_s4_f16(s4); s5 = gdp_round_s4_f16(s5);
                s6 = gdp_round_s4_f16(s6); s7 = gdp_round_s4_f16(s7);
            }
        }
        if (t + 1 < r_end) __syncthreads();
    }

    if (spec_read_only == 0) {
        if constexpr (S_FP16) {
            __half* S_h = reinterpret_cast<__half*>(S_raw);
            gdp_store_s4_f16(S_h + row_s_off +   0, s0);
            gdp_store_s4_f16(S_h + row_s_off +  16, s1);
            gdp_store_s4_f16(S_h + row_s_off +  32, s2);
            gdp_store_s4_f16(S_h + row_s_off +  48, s3);
            gdp_store_s4_f16(S_h + row_s_off +  64, s4);
            gdp_store_s4_f16(S_h + row_s_off +  80, s5);
            gdp_store_s4_f16(S_h + row_s_off +  96, s6);
            gdp_store_s4_f16(S_h + row_s_off + 112, s7);
        } else {
            float* S_live = reinterpret_cast<float*>(S_raw);
            *reinterpret_cast<float4*>(S_live + row_s_off +   0) = s0;
            *reinterpret_cast<float4*>(S_live + row_s_off +  16) = s1;
            *reinterpret_cast<float4*>(S_live + row_s_off +  32) = s2;
            *reinterpret_cast<float4*>(S_live + row_s_off +  48) = s3;
            *reinterpret_cast<float4*>(S_live + row_s_off +  64) = s4;
            *reinterpret_cast<float4*>(S_live + row_s_off +  80) = s5;
            *reinterpret_cast<float4*>(S_live + row_s_off +  96) = s6;
            *reinterpret_cast<float4*>(S_live + row_s_off + 112) = s7;
        }
    }
}

// ============================================================================
// Kernel #5: Batched DSA K LayerNorm(D=128) + FP8 E4M3 + UE8M0 Paged Scatter
//   Grid: dim3(cdiv(R_total, 4)), Block: 128 (4 warps/CTA), Static SMEM: 0 B
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void nemo_batch_dsa_k_ln_quant_scatter_fp8_kernel(
    const __half* __restrict__ k_raw,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    NemoBatchKvPoolDesc kv_desc,
    int qsa_layer_idx,
    const int32_t* __restrict__ d_row_slot_ids,
    const int32_t* __restrict__ d_row_pos_ids,
    int R_total, float eps
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r    = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= R_total) return;

    const int32_t slot = d_row_slot_ids[r];
    if (slot < 0 || slot >= kv_desc.max_slots) return;

    const int32_t pos = d_row_pos_ids[r];
    if (pos < 0) return;
    const int32_t lp = pos >> 9;
    if (lp >= kv_desc.bt_stride) return;

    const int32_t phys = kv_desc.d_block_tables[static_cast<size_t>(slot) * kv_desc.bt_stride + lp];
    if (phys < 0) return;

    const int d0 = lane * 4;
    const __half* row = k_raw + static_cast<size_t>(r) * 128 + d0;
    const float v0 = __half2float(row[0]);
    const float v1 = __half2float(row[1]);
    const float v2 = __half2float(row[2]);
    const float v3 = __half2float(row[3]);

    float s = (v0 + v1) + (v2 + v3);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s * (1.0f / 128.0f);

    const float df0 = v0 - mean;
    const float df1 = v1 - mean;
    const float df2 = v2 - mean;
    const float df3 = v3 - mean;
    float sq = fmaf(df0, df0, fmaf(df1, df1, fmaf(df2, df2, df3 * df3)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv_std = rsqrtf(sq * (1.0f / 128.0f) + eps);

    const float4 w4 = *reinterpret_cast<const float4*>(weight + d0);
    const float4 b4 = (bias != nullptr) ? *reinterpret_cast<const float4*>(bias + d0)
                                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float y0 = fmaf(df0 * inv_std, w4.x, b4.x);
    const float y1 = fmaf(df1 * inv_std, w4.y, b4.y);
    const float y2 = fmaf(df2 * inv_std, w4.z, b4.z);
    const float y3 = fmaf(df3 * inv_std, w4.w, b4.w);

    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));

    const uint8_t  exp_u8 = ue8m0_ceil_exp_from_amax_e4m3(amax);
    const float    inv_sc = ue8m0_inv_to_f32(exp_u8);
    const uint32_t q4     = f32x4_to_e4m3x4_u32(y0 * inv_sc, y1 * inv_sc, y2 * inv_sc, y3 * inv_sc);

    const size_t lbase   = paged_layer_base(kv_desc, phys, qsa_layer_idx);
    uint8_t* k_idx_dst   = kv_desc.pool_base + lbase + kv_desc.sub_offsets[2];
    uint8_t* k_idx_sc    = kv_desc.pool_base + lbase + kv_desc.sub_offsets[3];
    const int p_slot     = pos & 511;
    *reinterpret_cast<uint32_t*>(k_idx_dst + static_cast<size_t>(p_slot) * 128 + d0) = q4;
    if (lane == 0) {
        k_idx_sc[p_slot] = exp_u8;
    }
}

// ============================================================================
// Kernel #6: Batched DSA K LayerNorm(D=128) + FP16 Paged Scatter (Legacy)
//   Grid: dim3(R_total), Block: 128, Static SMEM: 16 B
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void nemo_batch_dsa_k_ln_scatter_fp16_kernel(
    const __half* __restrict__ k_raw,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    NemoBatchKvPoolDesc kv_desc,
    int qsa_layer_idx,
    const int32_t* __restrict__ d_row_slot_ids,
    const int32_t* __restrict__ d_row_pos_ids,
    int R_total, float eps
) {
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    if (r >= R_total) return;

    const int32_t slot = d_row_slot_ids[r];
    if (slot < 0 || slot >= kv_desc.max_slots) return;

    const int32_t pos = d_row_pos_ids[r];
    if (pos < 0) return;
    const int32_t lp = pos >> 9;
    if (lp >= kv_desc.bt_stride) return;

    const int32_t phys = kv_desc.d_block_tables[static_cast<size_t>(slot) * kv_desc.bt_stride + lp];
    if (phys < 0) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh_red[4];

    const float v = __half2float(k_raw[static_cast<size_t>(r) * 128 + tid]);
    float s = v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) sh_red[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 4) ? sh_red[lane] : 0.0f;
        m += __shfl_down_sync(0xffffffffu, m, 2);
        m += __shfl_down_sync(0xffffffffu, m, 1);
        if (lane == 0) sh_red[0] = m * (1.0f / 128.0f);
    }
    __syncthreads();
    const float mean = sh_red[0];

    const float df = v - mean;
    float sq = df * df;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, o);
    if (lane == 0) sh_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 4) ? sh_red[lane] : 0.0f;
        m += __shfl_down_sync(0xffffffffu, m, 2);
        m += __shfl_down_sync(0xffffffffu, m, 1);
        if (lane == 0) sh_red[0] = rsqrtf(m * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    const float b = (bias != nullptr) ? bias[tid] : 0.0f;
    const float y = fmaf(df * sh_red[0], weight[tid], b);

    const size_t lbase = paged_layer_base(kv_desc, phys, qsa_layer_idx);
    __half* k_idx_dst  = reinterpret_cast<__half*>(kv_desc.pool_base + lbase + kv_desc.sub_offsets[2]);
    const int p_slot   = pos & 511;
    k_idx_dst[static_cast<size_t>(p_slot) * 128 + tid] = __float2half_rn(y);
}

// ============================================================================
// Kernel #7: Batched NoPE MQA Paged KV Scatter (`FP16` / `K8V8` / `K4V4`)
//   Grid: dim3(R_total), Block: 256, Static SMEM: 64 B
// ============================================================================
template <NemoBatchKvMode KV_MODE>
static __global__ __launch_bounds__(256, 4)
void nemo_batch_qsa_kv_scatter_kernel(
    const __half* __restrict__ K_in,
    const __half* __restrict__ V_in,
    NemoBatchKvPoolDesc kv_desc,
    int qsa_layer_idx,
    const int32_t* __restrict__ d_row_slot_ids,
    const int32_t* __restrict__ d_row_pos_ids,
    int R_total
) {
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    if (r >= R_total) return;

    const int32_t slot = d_row_slot_ids[r];
    if (slot < 0 || slot >= kv_desc.max_slots) return;

    const int32_t pos = d_row_pos_ids[r];
    if (pos < 0) return;
    const int32_t lp = pos >> 9;
    if (lp >= kv_desc.bt_stride) return;

    const int32_t phys = kv_desc.d_block_tables[static_cast<size_t>(slot) * kv_desc.bt_stride + lp];
    if (phys < 0) return;

    const size_t lbase = paged_layer_base(kv_desc, phys, qsa_layer_idx);
    uint8_t* sub0      = kv_desc.pool_base + lbase + kv_desc.sub_offsets[0];
    uint8_t* sub1      = kv_desc.pool_base + lbase + kv_desc.sub_offsets[1];
    const int p_slot   = pos & 511;

    constexpr size_t kHalfBytes = kv_half_bytes(KV_MODE);
    constexpr size_t kScHalf    = kv_scale_half_bytes();

    const float kf = __half2float(K_in[static_cast<size_t>(r) * 256 + tid]);
    const float vf = __half2float(V_in[static_cast<size_t>(r) * 256 + tid]);

    if constexpr (KV_MODE == NEMO_KV_FP16) {
        __half* k_dst = reinterpret_cast<__half*>(sub0);
        __half* v_dst = reinterpret_cast<__half*>(sub0 + kHalfBytes);
        k_dst[static_cast<size_t>(p_slot) * 256 + tid] = __float2half_rn(kf);
        v_dst[static_cast<size_t>(p_slot) * 256 + tid] = __float2half_rn(vf);
    } else {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ float sh_km[8];
        __shared__ float sh_vm[8];

        float km = fabsf(kf);
        float vm = fabsf(vf);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            km = fmaxf(km, __shfl_down_sync(0xffffffffu, km, o));
            vm = fmaxf(vm, __shfl_down_sync(0xffffffffu, vm, o));
        }
        if (lane == 0) { sh_km[warp] = km; sh_vm[warp] = vm; }
        __syncthreads();

        if (warp == 0) {
            float kmax = (lane < 8) ? sh_km[lane] : 0.0f;
            float vmax = (lane < 8) ? sh_vm[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                kmax = fmaxf(kmax, __shfl_down_sync(0xffffffffu, kmax, o));
                vmax = fmaxf(vmax, __shfl_down_sync(0xffffffffu, vmax, o));
            }
            if (lane == 0) {
                constexpr float kInvQMax = (KV_MODE == NEMO_KV_K8V8) ? (1.0f / 127.0f) : (1.0f / 7.0f);
                const float ksc = fmaxf(kmax * kInvQMax, 1e-12f);
                const float vsc = fmaxf(vmax * kInvQMax, 1e-12f);
                reinterpret_cast<float*>(sub1)[p_slot]            = ksc;
                reinterpret_cast<float*>(sub1 + kScHalf)[p_slot]  = vsc;
                sh_km[0] = 1.0f / ksc;
                sh_vm[0] = 1.0f / vsc;
            }
        }
        __syncthreads();

        if constexpr (KV_MODE == NEMO_KV_K8V8) {
            int8_t* k_dst = reinterpret_cast<int8_t*>(sub0);
            int8_t* v_dst = reinterpret_cast<int8_t*>(sub0 + kHalfBytes);
            const int kq = max(-127, min(127, __float2int_rn(kf * sh_km[0])));
            const int vq = max(-127, min(127, __float2int_rn(vf * sh_vm[0])));
            k_dst[static_cast<size_t>(p_slot) * 256 + tid] = static_cast<int8_t>(kq);
            v_dst[static_cast<size_t>(p_slot) * 256 + tid] = static_cast<int8_t>(vq);
        } else {
            const int qk    = max(-7, min(7, __float2int_rn(kf * sh_km[0]))) + 8;
            const int qv    = max(-7, min(7, __float2int_rn(vf * sh_vm[0]))) + 8;
            const int qk_hi = __shfl_xor_sync(0xffffffffu, qk, 1);
            const int qv_hi = __shfl_xor_sync(0xffffffffu, qv, 1);
            if ((tid & 1) == 0) {
                uint8_t* k_dst = sub0;
                uint8_t* v_dst = sub0 + kHalfBytes;
                k_dst[static_cast<size_t>(p_slot) * 128 + (tid >> 1)] =
                    static_cast<uint8_t>((qk & 0xF) | ((qk_hi & 0xF) << 4));
                v_dst[static_cast<size_t>(p_slot) * 128 + (tid >> 1)] =
                    static_cast<uint8_t>((qv & 0xF) | ((qv_hi & 0xF) << 4));
            }
        }
    }
}

// ============================================================================
// Kernel #8: Batched Blackwell FP8 TC DSA Indexer Scorer (`idx_cr = 1`)
//   Grid: dim3(k_blocks, R_tile), Block: 256 (8 warps x 16 keys = 128 keys/tile),
//   Static SMEM: 528 B, 0 B spills, exact parity with solo `dsa_indexer_score_fp8_t1_kernel`!
// ============================================================================
static __global__ __launch_bounds__(256, 2)
void nemo_batch_dsa_score_fp8_kernel(
    const __half* __restrict__ q_idx,          // [R_tile, 4, 128]
    const __half* __restrict__ w_idx,          // [R_tile, 4]
    NemoBatchKvPoolDesc kv_desc,
    int qsa_layer_idx,
    const int32_t* __restrict__ d_row_slot_ids,// [R_tile]
    const int32_t* __restrict__ d_row_pos_ids, // [R_tile]
    float* __restrict__ scores,                // [R_tile, score_stride]
    int R_tile, int score_stride, int topk,
    float weight_scale
) {
    constexpr int HI = kNemoBatchIdxH;
    constexpr int DI = kNemoBatchIdxD;

    const int r = static_cast<int>(blockIdx.y);
    if (r >= R_tile) return;

    const int32_t slot = d_row_slot_ids[r];
    if (slot < 0 || slot >= kv_desc.max_slots) return;

    const int32_t pos_q = d_row_pos_ids[r];
    if (pos_q < 0) return;

    const int max_pool_pos = kv_desc.bt_stride * kNemoBatchKvPageTokens;
    const int causal_len   = min(pos_q + 1, min(score_stride, max_pool_pos));
    if (topk > 0 && causal_len <= topk) return;

    const int tile0 = static_cast<int>(blockIdx.x) * 128;
    if (tile0 >= causal_len) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tr   = lane & 3;                      // 0..3

    __shared__ alignas(16) uint8_t sh_q_fp8[HI][DI]; // 512 B
    __shared__ float sh_w[HI];                       //  16 B

    if (warp < HI) {
        const __half* qptr = q_idx + (static_cast<size_t>(r) * HI + warp) * DI;
        const int c = lane * 4;
        const float q0 = __half2float(qptr[c + 0]);
        const float q1 = __half2float(qptr[c + 1]);
        const float q2 = __half2float(qptr[c + 2]);
        const float q3 = __half2float(qptr[c + 3]);
        float amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t q_ue8 = ue8m0_ceil_exp_from_amax_e4m3(amax);
        const float   q_inv = ue8m0_inv_to_f32(q_ue8);
        *reinterpret_cast<uint32_t*>(&sh_q_fp8[warp][c]) =
            f32x4_to_e4m3x4_u32(q0 * q_inv, q1 * q_inv, q2 * q_inv, q3 * q_inv);
        if (lane == 0) {
            sh_w[warp] = __half2float(w_idx[static_cast<size_t>(r) * HI + warp]) * weight_scale * ue8m0_to_f32(q_ue8);
        }
    }
    __syncthreads();

    uint32_t qb00 = 0u, qb01 = 0u, qb10 = 0u, qb11 = 0u;
    uint32_t qb20 = 0u, qb21 = 0u, qb30 = 0u, qb31 = 0u;
    if (g < HI) {
        const uint4 qlo = *reinterpret_cast<const uint4*>(&sh_q_fp8[g][tr * 16]);
        const uint4 qhi = *reinterpret_cast<const uint4*>(&sh_q_fp8[g][64 + tr * 16]);
        qb00 = qlo.x; qb01 = qlo.y;
        qb10 = qlo.z; qb11 = qlo.w;
        qb20 = qhi.x; qb21 = qhi.y;
        qb30 = qhi.z; qb31 = qhi.w;
    }
    const float w0 = sh_w[0], w1 = sh_w[1], w2 = sh_w[2], w3 = sh_w[3];
    const uint64_t pol = ::optc::kernels::optc_l2_evict_first_policy();
    const int32_t* pt  = kv_desc.d_block_tables + static_cast<size_t>(slot) * kv_desc.bt_stride;
    float* srow        = scores + static_cast<size_t>(r) * score_stride;
    const int grid_step = static_cast<int>(gridDim.x) * 128;

    for (int tile_base = tile0; tile_base < causal_len; tile_base += grid_step) {
        const int s_base = tile_base + warp * 16; // always multiple of 16 -> single 512-tok page!
        if (s_base >= causal_len) continue;

        const int s_lo = s_base + g;
        const int s_hi = s_base + g + 8;
        const bool v_lo = (s_lo < causal_len);
        const bool v_hi = (s_hi < causal_len);

        uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = u0, u2 = u0, u3 = u0;
        uint8_t sc_lo_u8 = 127u, sc_hi_u8 = 127u;

        const int32_t phys = __ldg(pt + (s_base >> 9));
        if (phys >= 0) {
            const size_t lbase    = paged_layer_base(kv_desc, phys, qsa_layer_idx);
            const uint8_t* k_page = kv_desc.pool_base + lbase + kv_desc.sub_offsets[2];
            const uint8_t* s_page = kv_desc.pool_base + lbase + kv_desc.sub_offsets[3];
            const int p_slot_base = s_base & 511;
            const int ps_lo = p_slot_base + g;
            const int ps_hi = p_slot_base + g + 8;
            if (v_lo) {
                const uint8_t* kp_lo = k_page + static_cast<size_t>(ps_lo) * DI;
                u0 = ::optc::kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(kp_lo + tr * 16), pol);
                u1 = ::optc::kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(kp_lo + 64 + tr * 16), pol);
                if (tr == 0) sc_lo_u8 = __ldg(s_page + ps_lo);
            }
            if (v_hi) {
                const uint8_t* kp_hi = k_page + static_cast<size_t>(ps_hi) * DI;
                u2 = ::optc::kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(kp_hi + tr * 16), pol);
                u3 = ::optc::kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(kp_hi + 64 + tr * 16), pol);
                if (tr == 0) sc_hi_u8 = __ldg(s_page + ps_hi);
            }
        }

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(u0.x), "r"(u2.x), "r"(u0.y), "r"(u2.y), "r"(qb00), "r"(qb01));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(u0.z), "r"(u2.z), "r"(u0.w), "r"(u2.w), "r"(qb10), "r"(qb11));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(u1.x), "r"(u3.x), "r"(u1.y), "r"(u3.y), "r"(qb20), "r"(qb21));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(u1.z), "r"(u3.z), "r"(u1.w), "r"(u3.w), "r"(qb30), "r"(qb31));

        const float wa = (tr == 0) ? w0 : ((tr == 1) ? w2 : 0.0f);
        const float wb = (tr == 0) ? w1 : ((tr == 1) ? w3 : 0.0f);
        float p_lo = fmaf(wa, fmaxf(d0, 0.0f), wb * fmaxf(d1, 0.0f));
        float p_hi = fmaf(wa, fmaxf(d2, 0.0f), wb * fmaxf(d3, 0.0f));
        p_lo += __shfl_xor_sync(0xffffffffu, p_lo, 1);
        p_hi += __shfl_xor_sync(0xffffffffu, p_hi, 1);

        if (tr == 0) {
            if (v_lo) srow[s_lo] = p_lo * ue8m0_to_f32(sc_lo_u8);
            if (v_hi) srow[s_hi] = p_hi * ue8m0_to_f32(sc_hi_u8);
        }
    }
}

// ============================================================================
// Kernel #9: Batched Legacy FP16 DSA Indexer Scorer (`!use_fp8_dsa` fallback)
//   Grid: dim3(k_blocks, R_tile), Block: 256, Static SMEM: 2,064 B (~2.1 KiB)
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void nemo_batch_dsa_score_fp16_kernel(
    const __half* __restrict__ q_idx,
    const __half* __restrict__ w_idx,
    NemoBatchKvPoolDesc kv_desc,
    int qsa_layer_idx,
    const int32_t* __restrict__ d_row_slot_ids,
    const int32_t* __restrict__ d_row_pos_ids,
    float* __restrict__ scores,
    int R_tile, int score_stride, int topk,
    float weight_scale
) {
    constexpr int HI = kNemoBatchIdxH;
    constexpr int DI = kNemoBatchIdxD;

    const int r = static_cast<int>(blockIdx.y);
    if (r >= R_tile) return;

    const int32_t slot = d_row_slot_ids[r];
    if (slot < 0 || slot >= kv_desc.max_slots) return;

    const int32_t pos_q = d_row_pos_ids[r];
    if (pos_q < 0) return;

    const int max_pool_pos = kv_desc.bt_stride * kNemoBatchKvPageTokens;
    const int causal_len   = min(pos_q + 1, min(score_stride, max_pool_pos));
    if (topk > 0 && causal_len <= topk) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    __shared__ float sh_q[HI][DI]; // 2,048 B
    __shared__ float sh_w[HI];     //    16 B

    const __half* qbase = q_idx + static_cast<size_t>(r) * HI * DI;
    sh_q[tid >> 7][tid & 127]                 = __half2float(qbase[tid]);
    sh_q[(tid + 256) >> 7][(tid + 256) & 127] = __half2float(qbase[tid + 256]);
    if (tid < HI) {
        sh_w[tid] = __half2float(w_idx[static_cast<size_t>(r) * HI + tid]) * weight_scale;
    }
    __syncthreads();

    const int k_local = tid >> 2; // 0..63
    const int grp     = tid & 3;  // 0..3 (32 dims/thread)
    const int step_k  = static_cast<int>(gridDim.x) * 64;
    const int32_t* pt = kv_desc.d_block_tables + static_cast<size_t>(slot) * kv_desc.bt_stride;
    float* srow       = scores + static_cast<size_t>(r) * score_stride;

    for (int k_beg = static_cast<int>(blockIdx.x) * 64; k_beg < causal_len; k_beg += step_k) {
        const int s = k_beg + k_local;
        if (s >= causal_len) continue;

        const int32_t phys = __ldg(pt + (s >> 9));
        if (phys < 0) {
            if (grp == 0) srow[s] = 0.0f;
            continue;
        }
        const size_t lbase   = paged_layer_base(kv_desc, phys, qsa_layer_idx);
        const __half* k_page = reinterpret_cast<const __half*>(kv_desc.pool_base + lbase + kv_desc.sub_offsets[2]);
        const __half* kptr   = k_page + static_cast<size_t>(s & 511) * DI + grp * 32;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i += 8) {
            const uint4 kraw = *reinterpret_cast<const uint4*>(kptr + i);
            const __half2* kv = reinterpret_cast<const __half2*>(&kraw);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 kf = __half22float2(kv[u]);
                const int c = grp * 32 + i + u * 2;
                d0 = fmaf(kf.x, sh_q[0][c], fmaf(kf.y, sh_q[0][c + 1], d0));
                d1 = fmaf(kf.x, sh_q[1][c], fmaf(kf.y, sh_q[1][c + 1], d1));
                d2 = fmaf(kf.x, sh_q[2][c], fmaf(kf.y, sh_q[2][c + 1], d2));
                d3 = fmaf(kf.x, sh_q[3][c], fmaf(kf.y, sh_q[3][c + 1], d3));
            }
        }

        d0 += __shfl_xor_sync(0xffffffffu, d0, 2); d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 2); d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
        d2 += __shfl_xor_sync(0xffffffffu, d2, 2); d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
        d3 += __shfl_xor_sync(0xffffffffu, d3, 2); d3 += __shfl_xor_sync(0xffffffffu, d3, 1);

        if (grp == 0) {
            srow[s] = fmaf(sh_w[0], fmaxf(d0, 0.0f),
                      fmaf(sh_w[1], fmaxf(d1, 0.0f),
                      fmaf(sh_w[2], fmaxf(d2, 0.0f),
                           sh_w[3] * fmaxf(d3, 0.0f))));
        }
    }
}

// ============================================================================
// Kernel #10: Batched 12+10+10-Bit Radix DSA Top-K Selector
//   Grid: dim3(R_tile), Block: 256, Static SMEM: 45,208 B (<= 48 KiB), 0 B spills!
//   Exact port of solo `dsa_topk_select_fast_vec_kernel<true>` with `-1` slot guard.
// ============================================================================
template <int BINS>
__device__ __forceinline__ void dsa_radix_find_bin_desc(
    const uint32_t* __restrict__ sh_hist,
    int32_t target,
    int tid, int warp, int lane,
    int32_t* __restrict__ sh_warp_scan,
    uint32_t& sh_chosen_bin,
    int32_t& sh_chosen_gt,
    int32_t& sh_chosen_cnt,
    int32_t& sh_chosen_rem
) {
    constexpr int PER_T = BINS / 256;
    uint32_t my_sum = 0u;
    #pragma unroll
    for (int k = 0; k < PER_T; ++k) {
        my_sum += sh_hist[(BINS - 1) - (tid * PER_T + k)];
    }
    uint32_t scan = my_sum;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, scan, o);
        if (lane >= o) scan += up;
    }
    if (lane == 31) sh_warp_scan[warp] = static_cast<int32_t>(scan);
    __syncthreads();
    if (warp == 0) {
        const uint32_t wv = (lane < 8) ? static_cast<uint32_t>(sh_warp_scan[lane]) : 0u;
        uint32_t ws = wv;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, ws, o);
            if (lane >= o) ws += up;
        }
        if (lane < 8) sh_warp_scan[lane] = static_cast<int32_t>(ws - wv);
    }
    __syncthreads();

    const uint32_t excl = static_cast<uint32_t>(sh_warp_scan[warp]) + (scan - my_sum);
    const uint32_t targ = static_cast<uint32_t>(target);
    if (excl < targ && excl + my_sum >= targ) {
        uint32_t run = excl;
        for (int k = 0; k < PER_T; ++k) {
            const uint32_t b = static_cast<uint32_t>((BINS - 1) - (tid * PER_T + k));
            const uint32_t c = sh_hist[b];
            if (run + c >= targ) {
                sh_chosen_bin = b;
                sh_chosen_gt  = static_cast<int32_t>(run);
                sh_chosen_cnt = static_cast<int32_t>(c);
                sh_chosen_rem = static_cast<int32_t>(targ - run);
                break;
            }
            run += c;
        }
    }
    __syncthreads();
}

static __global__ __launch_bounds__(256, 1)
void nemo_batch_dsa_topk_select_kernel(
    const float* __restrict__ scores,          // [R_tile, score_stride]
    const int32_t* __restrict__ d_row_slot_ids,// [R_tile]
    const int32_t* __restrict__ d_row_pos_ids, // [R_tile]
    int32_t* __restrict__ topk_indices,        // [R_tile, topk]
    int R_tile, int score_stride, int topk, int max_slots
) {
    constexpr int kMaxCandSmem = 3584;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= R_tile) return;

    const int32_t slot = d_row_slot_ids[r];
    if (slot < 0 || slot >= max_slots) return;

    const int32_t pos_q = d_row_pos_ids[r];
    if (pos_q < 0) return;

    const int causal_len = min(pos_q + 1, score_stride);
    if (causal_len <= topk) return; // QSA uses dense 0..pos_q directly!

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* srow = scores + static_cast<size_t>(r) * score_stride;
    int32_t* out_row  = topk_indices + static_cast<size_t>(r) * topk;

    __shared__ uint32_t sh_hist[4096];             // 16,384 B
    __shared__ uint32_t sh_cand_key[kMaxCandSmem]; // 14,336 B
    __shared__ int32_t  sh_cand_idx[kMaxCandSmem]; // 14,336 B
    __shared__ uint32_t sh_bin;
    __shared__ int32_t  sh_gt;
    __shared__ int32_t  sh_cnt;
    __shared__ int32_t  sh_rem;
    __shared__ int32_t  sh_gt_base;
    __shared__ int32_t  sh_eq_base;
    __shared__ int32_t  sh_warp_gt[2][8];
    __shared__ int32_t  sh_warp_eq[2][8];          // Total: 45,208 B <= 49,152 B

    // Pass 0: 12-bit MSB histogram (4096 bins)
    #pragma unroll
    for (int i = 0; i < 16; ++i) sh_hist[tid + i * 256] = 0u;
    __syncthreads();

    const int n4 = causal_len >> 2;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    if (aligned16) {
        for (int s4 = tid; s4 < n4; s4 += 256) {
            const float4 v = *reinterpret_cast<const float4*>(srow + s4 * 4);
            atomicAdd(&sh_hist[float_to_sortable_u32(v.x) >> 20], 1u);
            atomicAdd(&sh_hist[float_to_sortable_u32(v.y) >> 20], 1u);
            atomicAdd(&sh_hist[float_to_sortable_u32(v.z) >> 20], 1u);
            atomicAdd(&sh_hist[float_to_sortable_u32(v.w) >> 20], 1u);
        }
        for (int s = (n4 << 2) + tid; s < causal_len; s += 256) {
            atomicAdd(&sh_hist[float_to_sortable_u32(srow[s]) >> 20], 1u);
        }
    } else {
        for (int s = tid; s < causal_len; s += 256) {
            atomicAdd(&sh_hist[float_to_sortable_u32(srow[s]) >> 20], 1u);
        }
    }
    __syncthreads();

    dsa_radix_find_bin_desc<4096>(sh_hist, topk, tid, warp, lane, sh_warp_gt[0], sh_bin, sh_gt, sh_cnt, sh_rem);
    const uint32_t bin0 = sh_bin;
    const int32_t  gt0  = sh_gt;
    const int32_t  c0   = sh_cnt;
    const int32_t  rem0 = sh_rem;

    if (tid == 0) { sh_gt_base = 0; sh_eq_base = 0; }
    __syncthreads();

    if (c0 <= kMaxCandSmem) {
        int iter = 0;
        for (int s0 = 0; s0 < causal_len; s0 += 1024, ++iter) {
            const int buf = iter & 1;
            const int sb  = s0 + tid * 4;
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            uint32_t m_gt = 0u, m_eq = 0u;
            if (aligned16 && sb + 4 <= causal_len) {
                const float4 v = *reinterpret_cast<const float4*>(srow + sb);
                k0 = float_to_sortable_u32(v.x);
                k1 = float_to_sortable_u32(v.y);
                k2 = float_to_sortable_u32(v.z);
                k3 = float_to_sortable_u32(v.w);
                const uint32_t b0 = k0 >> 20, b1 = k1 >> 20, b2 = k2 >> 20, b3 = k3 >> 20;
                m_gt = ((b0 > bin0) ? 1u : 0u) | ((b1 > bin0) ? 2u : 0u) |
                       ((b2 > bin0) ? 4u : 0u) | ((b3 > bin0) ? 8u : 0u);
                m_eq = ((b0 == bin0) ? 1u : 0u) | ((b1 == bin0) ? 2u : 0u) |
                       ((b2 == bin0) ? 4u : 0u) | ((b3 == bin0) ? 8u : 0u);
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (sb + u < causal_len) {
                        const uint32_t ku = float_to_sortable_u32(srow[sb + u]);
                        if (u == 0) k0 = ku; else if (u == 1) k1 = ku; else if (u == 2) k2 = ku; else k3 = ku;
                        const uint32_t bu = ku >> 20;
                        if (bu > bin0) m_gt |= (1u << u);
                        else if (bu == bin0) m_eq |= (1u << u);
                    }
                }
            }
            const int32_t my_gt = __popc(m_gt);
            const int32_t my_eq = __popc(m_eq);
            int32_t w_gt = my_gt, w_eq = my_eq;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int32_t ug = __shfl_up_sync(0xffffffffu, w_gt, o);
                const int32_t ue = __shfl_up_sync(0xffffffffu, w_eq, o);
                if (lane >= o) { w_gt += ug; w_eq += ue; }
            }
            const int32_t base_gt = sh_gt_base;
            const int32_t base_eq = sh_eq_base;
            if (lane == 31) {
                sh_warp_gt[buf][warp] = w_gt;
                sh_warp_eq[buf][warp] = w_eq;
            }
            __syncthreads();
            if (warp == 0) {
                const int32_t wg = (lane < 8) ? sh_warp_gt[buf][lane] : 0;
                const int32_t we = (lane < 8) ? sh_warp_eq[buf][lane] : 0;
                int32_t sg = wg, se = we;
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                    const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                    if (lane >= o) { sg += ug; se += ue; }
                }
                if (lane < 8) {
                    sh_warp_gt[buf][lane] = sg - wg;
                    sh_warp_eq[buf][lane] = se - we;
                }
                if (lane == 7) {
                    sh_gt_base = base_gt + sg;
                    sh_eq_base = base_eq + se;
                }
            }
            __syncthreads();

            if (m_gt | m_eq) {
                int32_t dst_gt = base_gt + sh_warp_gt[buf][warp] + (w_gt - my_gt);
                int32_t dst_eq = base_eq + sh_warp_eq[buf][warp] + (w_eq - my_eq);
                auto emit = [&](int u, uint32_t ku) {
                    if (m_gt & (1u << u)) {
                        if (dst_gt < gt0) out_row[dst_gt] = sb + u;
                        ++dst_gt;
                    } else if (m_eq & (1u << u)) {
                        if (dst_eq < c0) {
                            sh_cand_key[dst_eq] = ku;
                            sh_cand_idx[dst_eq] = sb + u;
                        }
                        ++dst_eq;
                    }
                };
                emit(0, k0); emit(1, k1); emit(2, k2); emit(3, k3);
            }
        }
        __syncthreads();

        if (rem0 == c0) {
            for (int i = tid; i < c0; i += 256) out_row[gt0 + i] = sh_cand_idx[i];
            return;
        }

        // SMEM Pass 1: 10-bit middle radix ((key >> 10) & 0x3FF)
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int i = tid; i < c0; i += 256) atomicAdd(&sh_hist[(sh_cand_key[i] >> 10) & 0x3FFu], 1u);
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem0, tid, warp, lane, sh_warp_gt[0], sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t prefix22 = (bin0 << 10) | sh_bin;
        const int32_t  rem1     = sh_rem;

        // SMEM Pass 2: 10-bit LSB radix (key & 0x3FF)
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int i = tid; i < c0; i += 256) {
            const uint32_t k = sh_cand_key[i];
            if ((k >> 10) == prefix22) atomicAdd(&sh_hist[k & 0x3FFu], 1u);
        }
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem1, tid, warp, lane, sh_warp_gt[0], sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t thresh = (prefix22 << 10) | sh_bin;
        const int32_t  rem_eq = sh_rem;
        const int32_t  gt1    = rem0 - rem_eq;

        if (tid == 0) { sh_gt_base = 0; sh_eq_base = 0; }
        __syncthreads();

        int c_iter = 0;
        for (int i0 = 0; i0 < c0; i0 += 256, ++c_iter) {
            const int buf = c_iter & 1;
            const int i = i0 + tid;
            bool is_gt = false, is_eq = false;
            int32_t orig_s = 0;
            if (i < c0) {
                const uint32_t k = sh_cand_key[i];
                orig_s = sh_cand_idx[i];
                is_gt  = (k > thresh);
                is_eq  = (k == thresh);
            }
            const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
            const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
            const int32_t base_gt = sh_gt_base;
            const int32_t base_eq = sh_eq_base;
            if (lane == 0) {
                sh_warp_gt[buf][warp] = __popc(m_gt);
                sh_warp_eq[buf][warp] = __popc(m_eq);
            }
            __syncthreads();
            if (warp == 0) {
                const int32_t wg = (lane < 8) ? sh_warp_gt[buf][lane] : 0;
                const int32_t we = (lane < 8) ? sh_warp_eq[buf][lane] : 0;
                int32_t sg = wg, se = we;
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                    const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                    if (lane >= o) { sg += ug; se += ue; }
                }
                if (lane < 8) {
                    sh_warp_gt[buf][lane] = sg - wg;
                    sh_warp_eq[buf][lane] = se - we;
                }
                if (lane == 7) {
                    sh_gt_base = base_gt + sg;
                    sh_eq_base = base_eq + se;
                }
            }
            __syncthreads();
            if (is_gt) {
                const int32_t dst = base_gt + sh_warp_gt[buf][warp] + l_gt;
                if (dst < gt1) out_row[gt0 + dst] = orig_s;
            } else if (is_eq) {
                const int32_t epos = base_eq + sh_warp_eq[buf][warp] + l_eq;
                if (epos < rem_eq) out_row[gt0 + gt1 + epos] = orig_s;
            }
        }
        return;
    }

    // Fallback when boundary bin has > 3584 entries (e.g. pathological all-equal scores)
    #pragma unroll
    for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
    __syncthreads();
    for (int s = tid; s < causal_len; s += 256) {
        const uint32_t key = float_to_sortable_u32(srow[s]);
        if ((key >> 20) == bin0) atomicAdd(&sh_hist[(key >> 10) & 0x3FFu], 1u);
    }
    __syncthreads();
    dsa_radix_find_bin_desc<1024>(sh_hist, rem0, tid, warp, lane, sh_warp_gt[0], sh_bin, sh_gt, sh_cnt, sh_rem);
    const uint32_t prefix22 = (bin0 << 10) | sh_bin;
    const int32_t  rem1     = sh_rem;

    #pragma unroll
    for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
    __syncthreads();
    for (int s = tid; s < causal_len; s += 256) {
        const uint32_t key = float_to_sortable_u32(srow[s]);
        if ((key >> 10) == prefix22) atomicAdd(&sh_hist[key & 0x3FFu], 1u);
    }
    __syncthreads();
    dsa_radix_find_bin_desc<1024>(sh_hist, rem1, tid, warp, lane, sh_warp_gt[0], sh_bin, sh_gt, sh_cnt, sh_rem);

    const uint32_t thresh = (prefix22 << 10) | sh_bin;
    const int32_t  rem_eq = sh_rem;
    const int32_t  gt_cnt = topk - rem_eq;

    if (tid == 0) { sh_gt_base = 0; sh_eq_base = 0; }
    __syncthreads();

    int f_iter = 0;
    for (int s0 = 0; s0 < causal_len; s0 += 256, ++f_iter) {
        const int buf = f_iter & 1;
        const int s = s0 + tid;
        bool is_gt = false, is_eq = false;
        if (s < causal_len) {
            const uint32_t key = float_to_sortable_u32(srow[s]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }
        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
        const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
        const int32_t base_gt = sh_gt_base;
        const int32_t base_eq = sh_eq_base;
        if (lane == 0) {
            sh_warp_gt[buf][warp] = __popc(m_gt);
            sh_warp_eq[buf][warp] = __popc(m_eq);
        }
        __syncthreads();
        if (warp == 0) {
            const int32_t wg = (lane < 8) ? sh_warp_gt[buf][lane] : 0;
            const int32_t we = (lane < 8) ? sh_warp_eq[buf][lane] : 0;
            int32_t sg = wg, se = we;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                if (lane >= o) { sg += ug; se += ue; }
            }
            if (lane < 8) {
                sh_warp_gt[buf][lane] = sg - wg;
                sh_warp_eq[buf][lane] = se - we;
            }
            if (lane == 7) {
                sh_gt_base = base_gt + sg;
                sh_eq_base = base_eq + se;
            }
        }
        __syncthreads();
        if (is_gt) {
            const int32_t dst = base_gt + sh_warp_gt[buf][warp] + l_gt;
            if (dst < gt_cnt) out_row[dst] = s;
        } else if (is_eq) {
            const int32_t eq_pos = base_eq + sh_warp_eq[buf][warp] + l_eq;
            if (eq_pos < rem_eq) out_row[gt_cnt + eq_pos] = s;
        }
    }
}

// ============================================================================
// Kernel #11: Batched NoPE Sparse MQA Split-KV Decode (`FP16`/`K8V8`/`K4V4`)
//   Grid: dim3(n_splits, B), Block: 512, Static SMEM: 32,896 B (<= 48 KiB)
//   Natively supports arbitrary `1 <= Hq <= 16` (`if (hq < Hq)` — zero pad!)
// ============================================================================
template <NemoBatchKvMode KV_MODE>
static __global__ __launch_bounds__(512, 1)
void nemo_batch_qsa_decode_split_kernel(
    const __half* __restrict__ Q,              // [B, Hq, 256]
    NemoBatchKvPoolDesc kv_desc,
    int qsa_layer_idx,
    const int32_t* __restrict__ d_row_slot_ids,// [B]
    const int32_t* __restrict__ d_row_pos_ids, // [B]
    const int32_t* __restrict__ d_sparse_idx,  // optional [B, topk]
    int topk, int n_splits,
    float* __restrict__ part_m,                // [B, Hq, n_splits]
    float* __restrict__ part_l,                // [B, Hq, n_splits]
    float* __restrict__ part_o,                // [B, Hq, n_splits, 256]
    int B, int Hq, float scale
) {
    constexpr int D  = kNemoBatchQsaD;
    constexpr int BK = 16;
    constexpr size_t kHalfBytes = kv_half_bytes(KV_MODE);
    constexpr size_t kScHalf    = kv_scale_half_bytes();

    const int sp = static_cast<int>(blockIdx.x);
    const int r  = static_cast<int>(blockIdx.y);
    if (r >= B || sp >= n_splits) return;

    const int32_t slot = d_row_slot_ids[r];
    if (slot < 0 || slot >= kv_desc.max_slots) return;

    const int32_t pos_q = d_row_pos_ids[r];
    if (pos_q < 0) return;

    const int causal_len    = pos_q + 1;
    const bool use_sparse   = (d_sparse_idx != nullptr) && (causal_len > topk);
    const int total_items   = use_sparse ? topk : causal_len;
    const int active_splits = min(n_splits, max(1, (total_items + 15) / 16));
    if (sp >= active_splits) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int hq   = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31

    const int chunk = (total_items + active_splits - 1) / active_splits;
    const int beg   = sp * chunk;
    const int end   = min(beg + chunk, total_items);

    if (beg >= end) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(r) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        return;
    }

    float4 q_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (hq < Hq) {
        const __half* qptr = Q + (static_cast<size_t>(r) * Hq + hq) * D + lane * 8;
        q_lo = make_float4(
            __half2float(qptr[0]) * scale, __half2float(qptr[1]) * scale,
            __half2float(qptr[2]) * scale, __half2float(qptr[3]) * scale);
        q_hi = make_float4(
            __half2float(qptr[4]) * scale, __half2float(qptr[5]) * scale,
            __half2float(qptr[6]) * scale, __half2float(qptr[7]) * scale);
    }

    float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ float   sh_K[BK][D];   // 16,384 B
    __shared__ float   sh_V[BK][D];   // 16,384 B
    __shared__ int32_t sh_valid[BK];  //     64 B
    __shared__ int32_t sh_phys[BK];   //     64 B (total: 32,896 B <= 48 KiB)

    const int32_t* pt   = kv_desc.d_block_tables + static_cast<size_t>(slot) * kv_desc.bt_stride;
    const int32_t* srow = use_sparse ? (d_sparse_idx + static_cast<size_t>(r) * topk) : nullptr;
    const uint64_t pol  = ::optc::kernels::optc_l2_evict_first_policy();

    for (int base = beg; base < end; base += BK) {
        const int n_cur = min(BK, end - base);
        if (tid < BK) {
            int32_t pos  = -1;
            int32_t phys = -1;
            if (tid < n_cur) {
                pos = use_sparse ? srow[base + tid] : (base + tid);
                if (pos < 0 || pos >= causal_len || (pos >> 9) >= kv_desc.bt_stride) {
                    pos = -1;
                } else {
                    phys = __ldg(pt + (pos >> 9));
                    if (phys < 0) pos = -1;
                }
            }
            sh_valid[tid] = pos;
            sh_phys[tid]  = phys;
        }
        __syncthreads();

        // 1 warp per KV token (16 warps x 32 lanes x 8 dims = 16 x 256)
        const int k_j  = hq;
        const int pos  = sh_valid[k_j];
        const int phys = sh_phys[k_j];
        if (pos >= 0 && phys >= 0) {
            const size_t lbase  = paged_layer_base(kv_desc, phys, qsa_layer_idx);
            const uint8_t* sub0 = kv_desc.pool_base + lbase + kv_desc.sub_offsets[0];
            const uint8_t* sub1 = kv_desc.pool_base + lbase + kv_desc.sub_offsets[1];
            const int p_slot    = pos & 511;
            const int d0        = lane * 8;

            if constexpr (KV_MODE == NEMO_KV_FP16) {
                const __half* k_pg = reinterpret_cast<const __half*>(sub0);
                const __half* v_pg = reinterpret_cast<const __half*>(sub0 + kHalfBytes);
                const size_t off   = static_cast<size_t>(p_slot) * D + d0;
                const uint4 kr = ::optc::kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(k_pg + off), pol);
                const uint4 vr = ::optc::kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(v_pg + off), pol);
                const __half2* kh = reinterpret_cast<const __half2*>(&kr);
                const __half2* vh = reinterpret_cast<const __half2*>(&vr);
                const float2 k0 = __half22float2(kh[0]), k1 = __half22float2(kh[1]);
                const float2 k2 = __half22float2(kh[2]), k3 = __half22float2(kh[3]);
                const float2 v0 = __half22float2(vh[0]), v1 = __half22float2(vh[1]);
                const float2 v2 = __half22float2(vh[2]), v3 = __half22float2(vh[3]);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) = make_float4(k0.x, k0.y, k1.x, k1.y);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) = make_float4(k2.x, k2.y, k3.x, k3.y);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) = make_float4(v0.x, v0.y, v1.x, v1.y);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) = make_float4(v2.x, v2.y, v3.x, v3.y);
            } else if constexpr (KV_MODE == NEMO_KV_K8V8) {
                const float ksc    = __ldg(reinterpret_cast<const float*>(sub1) + p_slot);
                const float vsc    = __ldg(reinterpret_cast<const float*>(sub1 + kScHalf) + p_slot);
                const int8_t* k_pg = reinterpret_cast<const int8_t*>(sub0);
                const int8_t* v_pg = reinterpret_cast<const int8_t*>(sub0 + kHalfBytes);
                const size_t off   = static_cast<size_t>(p_slot) * D + d0;
                const uint2 kr = ::optc::kernels::ldg_stream_u2(reinterpret_cast<const uint2*>(k_pg + off), pol);
                const uint2 vr = ::optc::kernels::ldg_stream_u2(reinterpret_cast<const uint2*>(v_pg + off), pol);
                const char4 k0 = *reinterpret_cast<const char4*>(&kr.x);
                const char4 k1 = *reinterpret_cast<const char4*>(&kr.y);
                const char4 v0 = *reinterpret_cast<const char4*>(&vr.x);
                const char4 v1 = *reinterpret_cast<const char4*>(&vr.y);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) =
                    make_float4(k0.x * ksc, k0.y * ksc, k0.z * ksc, k0.w * ksc);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) =
                    make_float4(k1.x * ksc, k1.y * ksc, k1.z * ksc, k1.w * ksc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) =
                    make_float4(v0.x * vsc, v0.y * vsc, v0.z * vsc, v0.w * vsc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) =
                    make_float4(v1.x * vsc, v1.y * vsc, v1.z * vsc, v1.w * vsc);
            } else {
                const float ksc = __ldg(reinterpret_cast<const float*>(sub1) + p_slot);
                const float vsc = __ldg(reinterpret_cast<const float*>(sub1 + kScHalf) + p_slot);
                const size_t boff = static_cast<size_t>(p_slot) * 128 + lane * 4;
                const uint32_t kw = ::optc::kernels::ldg_stream_u32(
                    reinterpret_cast<const uint32_t*>(sub0 + boff), pol);
                const uint32_t vw = ::optc::kernels::ldg_stream_u32(
                    reinterpret_cast<const uint32_t*>(sub0 + kHalfBytes + boff), pol);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) = make_float4(
                    static_cast<float>(static_cast<int>((kw >>  0) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >>  4) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >>  8) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 12) & 0xFu) - 8) * ksc);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) = make_float4(
                    static_cast<float>(static_cast<int>((kw >> 16) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 20) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 24) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 28) & 0xFu) - 8) * ksc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) = make_float4(
                    static_cast<float>(static_cast<int>((vw >>  0) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >>  4) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >>  8) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 12) & 0xFu) - 8) * vsc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) = make_float4(
                    static_cast<float>(static_cast<int>((vw >> 16) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 20) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 24) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 28) & 0xFu) - 8) * vsc);
            }
        }
        __syncthreads();

        if (hq < Hq) {
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                if (j >= n_cur || sh_valid[j] < 0) continue;
                const float4 k_lo = *reinterpret_cast<const float4*>(&sh_K[j][lane * 8 + 0]);
                const float4 k_hi = *reinterpret_cast<const float4*>(&sh_K[j][lane * 8 + 4]);
                float dot = fmaf(q_lo.x, k_lo.x, fmaf(q_lo.y, k_lo.y, fmaf(q_lo.z, k_lo.z, q_lo.w * k_lo.w)));
                dot = fmaf(q_hi.x, k_hi.x, fmaf(q_hi.y, k_hi.y, fmaf(q_hi.z, k_hi.z, fmaf(q_hi.w, k_hi.w, dot))));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

                const float m_new = fmaxf(m_i, dot);
                const float alpha = expf(m_i - m_new);
                const float w     = expf(dot - m_new);
                l_i = fmaf(l_i, alpha, w);
                m_i = m_new;

                const float4 v_lo = *reinterpret_cast<const float4*>(&sh_V[j][lane * 8 + 0]);
                const float4 v_hi = *reinterpret_cast<const float4*>(&sh_V[j][lane * 8 + 4]);
                o_lo.x = fmaf(o_lo.x, alpha, w * v_lo.x);
                o_lo.y = fmaf(o_lo.y, alpha, w * v_lo.y);
                o_lo.z = fmaf(o_lo.z, alpha, w * v_lo.z);
                o_lo.w = fmaf(o_lo.w, alpha, w * v_lo.w);
                o_hi.x = fmaf(o_hi.x, alpha, w * v_hi.x);
                o_hi.y = fmaf(o_hi.y, alpha, w * v_hi.y);
                o_hi.z = fmaf(o_hi.z, alpha, w * v_hi.z);
                o_hi.w = fmaf(o_hi.w, alpha, w * v_hi.w);
            }
        }
        if (base + BK < end) __syncthreads();
    }

    if (hq < Hq) {
        const size_t sp_idx = (static_cast<size_t>(r) * Hq + hq) * n_splits + sp;
        if (lane == 0) {
            part_m[sp_idx] = m_i;
            part_l[sp_idx] = l_i;
        }
        float* op = part_o + sp_idx * D + lane * 8;
        *reinterpret_cast<float4*>(op + 0) = o_lo;
        *reinterpret_cast<float4*>(op + 4) = o_hi;
    }
}

// ============================================================================
// Kernel #12: Batched NoPE Sparse MQA Adaptive Split-KV Combine
//   Grid: dim3(Hq * 4, B), Block: 256, Static SMEM: 5,156 B (~5.2 KiB)
//   Fixed ascending `sg=0..15` reduction -> 100% deterministic `diff_bits == 0`!
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void nemo_batch_qsa_decode_combine_kernel(
    const float* __restrict__ part_m,          // [B, Hq, n_splits]
    const float* __restrict__ part_l,          // [B, Hq, n_splits]
    const float* __restrict__ part_o,          // [B, Hq, n_splits, 256]
    const int32_t* __restrict__ d_row_slot_ids,// [B]
    const int32_t* __restrict__ d_row_pos_ids, // [B]
    int has_sparse, int topk,
    __half* __restrict__ out,                  // [B, Hq, 256]
    int B, int Hq, int n_splits, int max_slots
) {
    const int hq_tile = static_cast<int>(blockIdx.x); // 0..Hq*4-1
    const int hq      = hq_tile >> 2;                 // 0..Hq-1
    const int d_tile  = hq_tile & 3;                  // 0..3 (64 dims/tile)
    const int r       = static_cast<int>(blockIdx.y);
    if (r >= B || hq >= Hq) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int32_t slot = d_row_slot_ids[r];
    if (slot < 0 || slot >= max_slots) {
        if (tid < 64) {
            out[(static_cast<size_t>(r) * Hq + hq) * 256 + d_tile * 64 + tid] = __float2half_rn(0.0f);
        }
        return;
    }

    const int32_t pos_q = d_row_pos_ids[r];
    if (pos_q < 0) {
        if (tid < 64) {
            out[(static_cast<size_t>(r) * Hq + hq) * 256 + d_tile * 64 + tid] = __float2half_rn(0.0f);
        }
        return;
    }

    const int causal_len    = pos_q + 1;
    const int total_items   = (has_sparse != 0 && causal_len > topk) ? topk : causal_len;
    const int active_splits = min(n_splits, max(1, (total_items + 15) / 16));

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t base = (static_cast<size_t>(r) * Hq + hq) * n_splits;

    __shared__ alignas(16) float  sh_a[256];      // 1,024 B
    __shared__ alignas(16) float  sh_red[8];      //    32 B
    __shared__ alignas(16) float  sh_inv_l;       //     4 B
    __shared__ alignas(16) float4 sh_acc[16][16]; // 4,096 B

    const float ls = (tid < active_splits) ? part_l[base + tid] : 0.0f;
    const float ms = (tid < active_splits && ls > 0.0f) ? part_m[base + tid] : -1e30f;

    float wm = ms;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, o));
    if (lane == 0) sh_red[warp] = wm;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sh_red[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) sh_red[0] = m;
    }
    __syncthreads();
    const float m_max = sh_red[0];

    const bool is_act = (tid < active_splits) && (ls > 0.0f);
    const float a_val = is_act ? expf(ms - m_max) : 0.0f;
    sh_a[tid] = a_val;

    float wl = a_val * ls;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) wl += __shfl_xor_sync(0xffffffffu, wl, o);
    if (lane == 0) sh_red[warp] = wl;
    __syncthreads();
    if (warp == 0) {
        float sl = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sl += __shfl_xor_sync(0xffffffffu, sl, o);
        if (lane == 0) sh_inv_l = (sl > 0.0f) ? (1.0f / sl) : 0.0f;
    }
    __syncthreads();

    const int sg = tid >> 4; // 0..15
    const int dl = tid & 15; // 0..15 float4 within 64-dim tile
    const int d0 = d_tile * 64 + dl * 4;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = sg; s < active_splits; s += 16) {
        const float aw = sh_a[s];
        if (aw != 0.0f) {
            const float4 vo = *reinterpret_cast<const float4*>(part_o + (base + s) * 256 + d0);
            acc.x = fmaf(aw, vo.x, acc.x);
            acc.y = fmaf(aw, vo.y, acc.y);
            acc.z = fmaf(aw, vo.z, acc.z);
            acc.w = fmaf(aw, vo.w, acc.w);
        }
    }
    sh_acc[sg][dl] = acc;
    __syncthreads();

    const int active_sg = (active_splits < 16) ? active_splits : 16;
    if (sg == 0) {
        float4 tot = sh_acc[0][dl];
        for (int g_i = 1; g_i < active_sg; ++g_i) {
            const float4 v = sh_acc[g_i][dl];
            tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
        }
        const float inv_l = sh_inv_l;
        store4_f16(
            out + (static_cast<size_t>(r) * Hq + hq) * 256 + d0,
            tot.x * inv_l, tot.y * inv_l, tot.z * inv_l, tot.w * inv_l);
    }
}

// ============================================================================
// Kernel #13: Batched NoPE Sparse MQA Varlen Prefill (`FP16`/`K8V8`/`K4V4`)
//   Grid: dim3(R_total), Block: 128, Static SMEM: 28,224 B (~27.6 KiB <= 40 KiB)
//   Blackwell native `mma.sync.aligned.m16n8k16`, arbitrary `1 <= Hq <= 16`!
// ============================================================================
template <NemoBatchKvMode KV_MODE>
static __global__ __launch_bounds__(128, 2)
void nemo_batch_qsa_varlen_prefill_kernel(
    const __half* __restrict__ Q,              // [R_total, Hq, 256]
    NemoBatchKvPoolDesc kv_desc,
    int qsa_layer_idx,
    const int32_t* __restrict__ d_row_slot_ids,// [R_total]
    const int32_t* __restrict__ d_row_pos_ids, // [R_total]
    const int32_t* __restrict__ d_sparse_idx,  // optional [R_total, topk]
    int topk,
    __half* __restrict__ out,                  // [R_total, Hq, 256]
    int R_total, int Hq, float scale
) {
    constexpr int HQ_MAX = kNemoBatchQsaHqMax;
    constexpr int D      = kNemoBatchQsaD;
    constexpr int BK     = 16;
    constexpr int D_PAD  = 264;
    constexpr size_t kHalfBytes = kv_half_bytes(KV_MODE);
    constexpr size_t kScHalf    = kv_scale_half_bytes();

    const int r = static_cast<int>(blockIdx.x);
    if (r >= R_total) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int32_t slot = d_row_slot_ids[r];
    if (slot < 0 || slot >= kv_desc.max_slots) {
        __half* o_tok = out + static_cast<size_t>(r) * Hq * D;
        for (int idx = tid; idx < Hq * D; idx += 128) o_tok[idx] = __float2half_rn(0.0f);
        return;
    }

    const int32_t pos_q = d_row_pos_ids[r];
    if (pos_q < 0) {
        __half* o_tok = out + static_cast<size_t>(r) * Hq * D;
        for (int idx = tid; idx < Hq * D; idx += 128) o_tok[idx] = __float2half_rn(0.0f);
        return;
    }

    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;  // 0..31
    const int g    = lane >> 2; // 0..7
    const int tr   = lane & 3;  // 0..3

    const int causal_len  = pos_q + 1;
    const bool use_sparse = (d_sparse_idx != nullptr) && (causal_len > topk);
    const int total_items = use_sparse ? topk : causal_len;
    const int32_t* pt     = kv_desc.d_block_tables + static_cast<size_t>(slot) * kv_desc.bt_stride;
    const int32_t* srow   = use_sparse ? (d_sparse_idx + static_cast<size_t>(r) * topk) : nullptr;

    __shared__ alignas(16) __half  sh_Q[HQ_MAX][D_PAD]; //  8,448 B
    __shared__ alignas(16) __half  sh_K[BK][D_PAD];     //  8,448 B
    __shared__ alignas(16) __half  sh_V[BK][D_PAD];     //  8,448 B
    __shared__ float   sh_S[2][HQ_MAX][BK]; //  2,048 B
    __shared__ __half  sh_P[HQ_MAX][BK];    //    512 B
    __shared__ float   sh_m[HQ_MAX];        //     64 B
    __shared__ float   sh_l[HQ_MAX];        //     64 B
    __shared__ float   sh_alpha[HQ_MAX];    //     64 B
    __shared__ int32_t sh_valid[BK];        //     64 B
    __shared__ int32_t sh_phys[BK];         //     64 B (total: 28,224 B <= 48 KiB)

    const __half* q_tok = Q + static_cast<size_t>(r) * Hq * D;
    for (int idx = tid; idx < HQ_MAX * D; idx += 128) {
        const int rh = idx >> 8;
        const int c  = idx & 255;
        sh_Q[rh][c] = (rh < Hq) ? __float2half_rn(__half2float(q_tok[static_cast<size_t>(rh) * D + c]) * scale)
                                : __float2half_rn(0.0f);
    }
    if (tid < HQ_MAX) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    float o[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    auto unpack8_u4_to_f16 = [](uint32_t packed, float sc) -> uint4 {
        const float f0 = static_cast<float>(static_cast<int>((packed >>  0) & 0xFu) - 8) * sc;
        const float f1 = static_cast<float>(static_cast<int>((packed >>  4) & 0xFu) - 8) * sc;
        const float f2 = static_cast<float>(static_cast<int>((packed >>  8) & 0xFu) - 8) * sc;
        const float f3 = static_cast<float>(static_cast<int>((packed >> 12) & 0xFu) - 8) * sc;
        const float f4 = static_cast<float>(static_cast<int>((packed >> 16) & 0xFu) - 8) * sc;
        const float f5 = static_cast<float>(static_cast<int>((packed >> 20) & 0xFu) - 8) * sc;
        const float f6 = static_cast<float>(static_cast<int>((packed >> 24) & 0xFu) - 8) * sc;
        const float f7 = static_cast<float>(static_cast<int>((packed >> 28) & 0xFu) - 8) * sc;
        uint4 out_u4;
        auto* h2 = reinterpret_cast<__half2*>(&out_u4);
        h2[0] = __floats2half2_rn(f0, f1);
        h2[1] = __floats2half2_rn(f2, f3);
        h2[2] = __floats2half2_rn(f4, f5);
        h2[3] = __floats2half2_rn(f6, f7);
        return out_u4;
    };

    for (int base = 0; base < total_items; base += BK) {
        const int n_cur = min(BK, total_items - base);
        if (tid < BK) {
            int32_t pos  = -1;
            int32_t phys = -1;
            if (tid < n_cur) {
                pos = use_sparse ? srow[base + tid] : (base + tid);
                if (pos < 0 || pos >= causal_len || (pos >> 9) >= kv_desc.bt_stride) {
                    pos = -1;
                } else {
                    phys = __ldg(pt + (pos >> 9));
                    if (phys < 0) pos = -1;
                }
            }
            sh_valid[tid] = pos;
            sh_phys[tid]  = phys;
        }
        __syncthreads();

        if constexpr (KV_MODE == NEMO_KV_K4V4) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx8  = tid + p * 128; // 0..511
                const int j     = idx8 >> 5;     // 0..15
                const int w_idx = idx8 & 31;     // 0..31 (4 bytes = 8 dims)
                const int d0    = w_idx << 3;
                const int pos   = sh_valid[j];
                const int phys  = sh_phys[j];
                if (pos >= 0 && phys >= 0) {
                    const size_t lbase  = paged_layer_base(kv_desc, phys, qsa_layer_idx);
                    const uint8_t* sub0 = kv_desc.pool_base + lbase + kv_desc.sub_offsets[0];
                    const uint8_t* sub1 = kv_desc.pool_base + lbase + kv_desc.sub_offsets[1];
                    const int p_slot    = pos & 511;
                    const float ksc     = __ldg(reinterpret_cast<const float*>(sub1) + p_slot);
                    const float vsc     = __ldg(reinterpret_cast<const float*>(sub1 + kScHalf) + p_slot);
                    const size_t boff   = static_cast<size_t>(p_slot) * 128 + w_idx * 4;
                    const uint32_t kw   = *reinterpret_cast<const uint32_t*>(sub0 + boff);
                    const uint32_t vw   = *reinterpret_cast<const uint32_t*>(sub0 + kHalfBytes + boff);
                    *reinterpret_cast<uint4*>(&sh_K[j][d0]) = unpack8_u4_to_f16(kw, ksc);
                    *reinterpret_cast<uint4*>(&sh_V[j][d0]) = unpack8_u4_to_f16(vw, vsc);
                } else {
                    *reinterpret_cast<uint4*>(&sh_K[j][d0]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sh_V[j][d0]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (int idx4 = tid; idx4 < (BK * D) / 4; idx4 += 128) {
                const int j    = (idx4 * 4) >> 8;
                const int d0   = (idx4 * 4) & 255;
                const int pos  = sh_valid[j];
                const int phys = sh_phys[j];
                if (pos >= 0 && phys >= 0) {
                    const size_t lbase  = paged_layer_base(kv_desc, phys, qsa_layer_idx);
                    const uint8_t* sub0 = kv_desc.pool_base + lbase + kv_desc.sub_offsets[0];
                    const uint8_t* sub1 = kv_desc.pool_base + lbase + kv_desc.sub_offsets[1];
                    const int p_slot    = pos & 511;
                    const size_t off    = static_cast<size_t>(p_slot) * D + d0;
                    if constexpr (KV_MODE == NEMO_KV_FP16) {
                        const __half* k_pg = reinterpret_cast<const __half*>(sub0);
                        const __half* v_pg = reinterpret_cast<const __half*>(sub0 + kHalfBytes);
                        *reinterpret_cast<uint2*>(&sh_K[j][d0]) = *reinterpret_cast<const uint2*>(k_pg + off);
                        *reinterpret_cast<uint2*>(&sh_V[j][d0]) = *reinterpret_cast<const uint2*>(v_pg + off);
                    } else {
                        const float ksc    = __ldg(reinterpret_cast<const float*>(sub1) + p_slot);
                        const float vsc    = __ldg(reinterpret_cast<const float*>(sub1 + kScHalf) + p_slot);
                        const char4 kr     = *reinterpret_cast<const char4*>(reinterpret_cast<const int8_t*>(sub0) + off);
                        const char4 vr     = *reinterpret_cast<const char4*>(reinterpret_cast<const int8_t*>(sub0 + kHalfBytes) + off);
                        sh_K[j][d0 + 0] = __float2half_rn(kr.x * ksc);
                        sh_K[j][d0 + 1] = __float2half_rn(kr.y * ksc);
                        sh_K[j][d0 + 2] = __float2half_rn(kr.z * ksc);
                        sh_K[j][d0 + 3] = __float2half_rn(kr.w * ksc);
                        sh_V[j][d0 + 0] = __float2half_rn(vr.x * vsc);
                        sh_V[j][d0 + 1] = __float2half_rn(vr.y * vsc);
                        sh_V[j][d0 + 2] = __float2half_rn(vr.z * vsc);
                        sh_V[j][d0 + 3] = __float2half_rn(vr.w * vsc);
                    }
                } else {
                    *reinterpret_cast<uint2*>(&sh_K[j][d0]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sh_V[j][d0]) = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        // 1) Q[16, 256] @ K[16, 256]^T via Blackwell m16n8k16
        {
            const int n_off = (warp >> 1) * 8;
            const int k_beg = (warp & 1) * 128;
            const int sk    = warp & 1;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                const int kc = k_beg + ks;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_Q[g][kc + tr * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_Q[g + 8][kc + tr * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_Q[g][kc + 8 + tr * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_Q[g + 8][kc + 8 + tr * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_K[n_off + g][kc + tr * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_K[n_off + g][kc + 8 + tr * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            sh_S[sk][g][n_off + tr * 2 + 0]     = s0;
            sh_S[sk][g][n_off + tr * 2 + 1]     = s1;
            sh_S[sk][g + 8][n_off + tr * 2 + 0] = s2;
            sh_S[sk][g + 8][n_off + tr * 2 + 1] = s3;
        }
        __syncthreads();

        // 2) Online Softmax for all Q heads
        if (tid < HQ_MAX) {
            const int row = tid;
            float m_old = sh_m[row];
            float m_new = m_old;
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                if (sh_valid[j] >= 0) {
                    const float sv = sh_S[0][row][j] + sh_S[1][row][j];
                    sh_S[0][row][j] = sv;
                    m_new = fmaxf(m_new, sv);
                }
            }
            const float alpha = expf(m_old - m_new);
            float l_new = sh_l[row] * alpha;
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                float p = 0.0f;
                if (sh_valid[j] >= 0) {
                    p = expf(sh_S[0][row][j] - m_new);
                    l_new += p;
                }
                sh_P[row][j] = __float2half_rn(p);
            }
            sh_m[row]     = m_new;
            sh_l[row]     = l_new;
            sh_alpha[row] = alpha;
        }
        __syncthreads();

        // 3) Rescale O & compute P[16, 16] @ V[16, 256] via m16n8k16
        const float ag0 = sh_alpha[g];
        const float ag1 = sh_alpha[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_P[g][tr * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_P[g + 8][tr * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_P[g][8 + tr * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_P[g + 8][8 + tr * 2]);

        const int w_d0 = warp * 64;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o[nt][0] *= ag0;
            o[nt][1] *= ag0;
            o[nt][2] *= ag1;
            o[nt][3] *= ag1;
            const int d_col = w_d0 + nt * 8 + g;
            const uint32_t vb0 = pack_half2_u32(sh_V[tr * 2][d_col], sh_V[tr * 2 + 1][d_col]);
            const uint32_t vb1 = pack_half2_u32(sh_V[8 + tr * 2][d_col], sh_V[8 + tr * 2 + 1][d_col]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1));
        }
        __syncthreads();
    }

    // 4) Final normalize by 1/l and store out[r, 0..Hq-1, 256]
    const float inv_l0 = (sh_l[g] > 0.0f)     ? (1.0f / sh_l[g])     : 0.0f;
    const float inv_l1 = (sh_l[g + 8] > 0.0f) ? (1.0f / sh_l[g + 8]) : 0.0f;
    __half* o_tok = out + static_cast<size_t>(r) * Hq * D;
    const int w_d0 = warp * 64;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = w_d0 + nt * 8 + tr * 2;
        if (g < Hq) {
            o_tok[static_cast<size_t>(g) * D + c0 + 0] = __float2half_rn(o[nt][0] * inv_l0);
            o_tok[static_cast<size_t>(g) * D + c0 + 1] = __float2half_rn(o[nt][1] * inv_l0);
        }
        if (g + 8 < Hq) {
            o_tok[static_cast<size_t>(g + 8) * D + c0 + 0] = __float2half_rn(o[nt][2] * inv_l1);
            o_tok[static_cast<size_t>(g + 8) * D + c0 + 1] = __float2half_rn(o[nt][3] * inv_l1);
        }
    }
}

// ============================================================================
// Kernel #14: Batched HC3 Emit-Row Readout + Final RMSNorm
//   Grid: dim3(n_emit), Block: 256, Static SMEM: 32 B
//   Exact parity with solo `wide_residual_read_rmsnorm` (`sigmoid(read_logit)`!)
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void nemo_batch_hc3_emit_read_rmsnorm_kernel(
    const float* __restrict__ streams,             // [R_total, 3, H] FP32
    const float* __restrict__ read_logit,          // [3] FP32
    const float* __restrict__ rmsnorm_weight,      // [H] FP32 (optional)
    const int32_t* __restrict__ d_emit_row_indices,// optional [n_emit]
    const int32_t* __restrict__ d_emit_slot_ids,   // [n_emit]
    __half* __restrict__ out,                      // [n_emit, H] FP16
    int n_emit, int H, int max_slots, float eps
) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= n_emit) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    __half* out_row = out + static_cast<size_t>(e) * H;

    const int32_t slot = d_emit_slot_ids[e];
    if (slot < 0 || slot >= max_slots) {
        for (int d = tid; d < H; d += 256) out_row[d] = __float2half_rn(0.0f);
        return;
    }

    const int32_t src_r = (d_emit_row_indices != nullptr) ? d_emit_row_indices[e] : e;
    if (src_r < 0) {
        for (int d = tid; d < H; d += 256) out_row[d] = __float2half_rn(0.0f);
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float a0 = sigmoid_f32(read_logit[0]);
    const float a1 = sigmoid_f32(read_logit[1]);
    const float a2 = sigmoid_f32(read_logit[2]);

    const float* s0_ptr = streams + (static_cast<size_t>(src_r) * 3 + 0) * H;
    const float* s1_ptr = streams + (static_cast<size_t>(src_r) * 3 + 1) * H;
    const float* s2_ptr = streams + (static_cast<size_t>(src_r) * 3 + 2) * H;

    __shared__ float sh_red[8];

    // Fast 1-pass register-cached path for exact Nano hidden size H == 3072
    if (H == 3072) {
        const int idx0 = tid * 4;
        const int idx1 = (tid + 256) * 4;
        const int idx2 = (tid + 512) * 4;

        auto mix4 = [&](int idx) -> float4 {
            const float4 v0 = *reinterpret_cast<const float4*>(s0_ptr + idx);
            const float4 v1 = *reinterpret_cast<const float4*>(s1_ptr + idx);
            const float4 v2 = *reinterpret_cast<const float4*>(s2_ptr + idx);
            return make_float4(
                fmaf(a0, v0.x, fmaf(a1, v1.x, a2 * v2.x)),
                fmaf(a0, v0.y, fmaf(a1, v1.y, a2 * v2.y)),
                fmaf(a0, v0.z, fmaf(a1, v1.z, a2 * v2.z)),
                fmaf(a0, v0.w, fmaf(a1, v1.w, a2 * v2.w)));
        };

        const float4 y0 = mix4(idx0);
        const float4 y1 = mix4(idx1);
        const float4 y2 = mix4(idx2);

        if (rmsnorm_weight != nullptr) {
            float ss = 0.0f;
            ss = fmaf(y0.x, y0.x, ss); ss = fmaf(y0.y, y0.y, ss);
            ss = fmaf(y0.z, y0.z, ss); ss = fmaf(y0.w, y0.w, ss);
            ss = fmaf(y1.x, y1.x, ss); ss = fmaf(y1.y, y1.y, ss);
            ss = fmaf(y1.z, y1.z, ss); ss = fmaf(y1.w, y1.w, ss);
            ss = fmaf(y2.x, y2.x, ss); ss = fmaf(y2.y, y2.y, ss);
            ss = fmaf(y2.z, y2.z, ss); ss = fmaf(y2.w, y2.w, ss);

            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            if (lane == 0) sh_red[warp] = ss;
            __syncthreads();
            if (warp == 0) {
                float s = (lane < 8) ? sh_red[lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
                if (lane == 0) sh_red[0] = rsqrtf(s * (1.0f / 3072.0f) + eps);
            }
            __syncthreads();
            const float inv = sh_red[0];

            auto store_norm4 = [&](int idx, float4 y) {
                const float4 g = *reinterpret_cast<const float4*>(rmsnorm_weight + idx);
                store4_f16(out_row + idx, y.x * inv * g.x, y.y * inv * g.y, y.z * inv * g.z, y.w * inv * g.w);
            };
            store_norm4(idx0, y0);
            store_norm4(idx1, y1);
            store_norm4(idx2, y2);
        } else {
            store4_f16(out_row + idx0, y0.x, y0.y, y0.z, y0.w);
            store4_f16(out_row + idx1, y1.x, y1.y, y1.z, y1.w);
            store4_f16(out_row + idx2, y2.x, y2.y, y2.z, y2.w);
        }
        return;
    }

    // General path for arbitrary H (e.g. mini model H == 256)
    float inv = 1.0f;
    if (rmsnorm_weight != nullptr) {
        float ss = 0.0f;
        for (int d = tid; d < H; d += 256) {
            const float y = fmaf(a0, s0_ptr[d], fmaf(a1, s1_ptr[d], a2 * s2_ptr[d]));
            ss = fmaf(y, y, ss);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
            if (lane == 0) sh_red[0] = rsqrtf(s / static_cast<float>(H) + eps);
        }
        __syncthreads();
        inv = sh_red[0];
    }
    for (int d = tid; d < H; d += 256) {
        float y = fmaf(a0, s0_ptr[d], fmaf(a1, s1_ptr[d], a2 * s2_ptr[d]));
        if (rmsnorm_weight != nullptr) y = y * inv * rmsnorm_weight[d];
        out_row[d] = __float2half_rn(y);
    }
}

// ============================================================================
// Kernel #15: Batched In-Place Sparse CSR Penalties on `logits[n_emit, V]`
//   Grid: dim3(n_emit), Block: 256, Static SMEM: 0 B
//   Skips row if `slot < 0`, `temp <= 0 || top_k <= 1`, `!has_pen`, `use_pen==0`, or `overflow!=0`.
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void nemo_batch_apply_sparse_penalties_kernel(
    float* __restrict__ logits,
    const NemoBatchSampleParamsDevice* __restrict__ d_sample_params,
    const int32_t* __restrict__ d_emit_slot_ids,
    NemoBatchPenaltyCsrDesc csr,
    int n_emit, int V, int max_slots
) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= n_emit) return;

    const int32_t slot = d_emit_slot_ids[e];
    if (slot < 0 || slot >= max_slots) return;

    if (csr.entries == nullptr || csr.row_offsets == nullptr || d_sample_params == nullptr) return;
    if (csr.use_pen != nullptr && csr.use_pen[e] == 0) return;
    if (csr.overflow != nullptr && csr.overflow[e] != 0) return;

    const NemoBatchSampleParamsDevice sp = d_sample_params[e];
    if (sp.temperature <= 0.0f || sp.top_k <= 1) return;

    const bool has_rep = (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f);
    const bool has_pf  = (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f);
    if (!has_rep && !has_pf) return;

    const int32_t beg = csr.row_offsets[e];
    const int32_t end = csr.row_offsets[e + 1];
    if (beg < 0 || end <= beg) return;

    float* row = logits + static_cast<size_t>(e) * V;
    const int tid = static_cast<int>(threadIdx.x);
    for (int32_t idx = beg + tid; idx < end; idx += 256) {
        const NemoBatchPenaltyEntry ent = csr.entries[idx];
        if (ent.token_id >= 0 && ent.token_id < V && ent.count > 0) {
            float v = row[ent.token_id];
            if (isfinite(v)) {
                if (has_rep) {
                    v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                }
                if (has_pf) {
                    v -= sp.presence_penalty + sp.frequency_penalty * static_cast<float>(ent.count);
                }
                row[ent.token_id] = v;
            }
        }
    }
}

// ============================================================================
// Sampler Helpers (Exact Solo `nemochonk_ops_kernels.cu` Parity)
// ============================================================================
__device__ __forceinline__ void samp_bitonic_sort_256_desc(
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
                    my_k = pk;
                    my_v = pv;
                    my_i = pi;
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
        sh_k[tid] = my_k;
        sh_v[tid] = my_v;
        sh_i[tid] = my_i;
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
        my_k = sh_k[tid];
        my_v = sh_v[tid];
        my_i = sh_i[tid];
        warp_bitonic(size, 16);
    }

    sh_k[tid] = my_k;
    sh_v[tid] = my_v;
    sh_i[tid] = my_i;
    __syncthreads();
}

__device__ __forceinline__ void samp_find_hist_cutoff(
    const uint32_t* sh_hist, uint32_t* sh_warp_sum,
    uint32_t& sh_cut_bin, uint32_t& sh_gt_cnt, uint32_t& sh_eq_cnt,
    int n_bins, int target, int tid
) {
    const int wp = tid >> 5;
    const int ln = tid & 31;
    const int bins_per_warp = n_bins >> 3;
    const int w_hi = n_bins - 1 - wp * bins_per_warp;
    const int w_lo = w_hi - bins_per_warp + 1;

    uint32_t s = 0u;
    for (int b = w_lo + ln; b <= w_hi; b += 32) s += sh_hist[b];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (ln == 0) sh_warp_sum[wp] = s;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int hit_w = 7;
        for (int w = 0; w < 8; ++w) {
            if (acc + sh_warp_sum[w] >= static_cast<uint32_t>(target)) {
                hit_w = w;
                break;
            }
            acc += sh_warp_sum[w];
        }
        const int hi = n_bins - 1 - hit_w * bins_per_warp;
        const int lo = hi - bins_per_warp + 1;
        uint32_t cut = static_cast<uint32_t>(lo);
        uint32_t eq  = 0u;
        for (int b = hi; b >= lo; --b) {
            const uint32_t c = sh_hist[b];
            if (acc + c >= static_cast<uint32_t>(target)) {
                cut = static_cast<uint32_t>(b);
                eq  = c;
                break;
            }
            acc += c;
        }
        sh_cut_bin = cut;
        sh_gt_cnt  = acc;
        sh_eq_cnt  = eq;
    }
    __syncthreads();
}

// ============================================================================
// Kernel #16: Batched Top-K Sampler Stage 1 (`kStage1Blocks = 64`, `K <= 64`)
//   Grid: dim3(64, n_emit), Block: 256, Static SMEM: ~11.6 KiB (<= 16 KiB)
// ============================================================================
static __global__ __launch_bounds__(256, 2)
void nemo_batch_sample_topk_stage1_kernel(
    const float* __restrict__ logits,
    const NemoBatchSampleParamsDevice* __restrict__ d_sample_params,
    const int32_t* __restrict__ d_emit_slot_ids,
    float* __restrict__ blk_val,   // [n_emit, 64, 64]
    int32_t* __restrict__ blk_idx, // [n_emit, 64, 64]
    int n_emit, int V, int max_slots
) {
    constexpr int kS1Blks  = kNemoBatchSamplerStage1Blks;
    constexpr int kMaxTopK = kNemoBatchSamplerMaxTopK;

    const int e = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.x);
    if (e >= n_emit || b >= kS1Blks) return;

    const int32_t slot = d_emit_slot_ids[e];
    if (slot < 0 || slot >= max_slots) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    const NemoBatchSampleParamsDevice sp = d_sample_params[e];
    const int K = (sp.temperature <= 0.0f) ? 1 : max(1, min(sp.top_k, kMaxTopK));

    const float* row      = logits + static_cast<size_t>(e) * V;
    const size_t out_base = (static_cast<size_t>(e) * kS1Blks + b) * kMaxTopK;

    const int chunk = (((V + kS1Blks - 1) / kS1Blks) + 3) & ~3;
    const int s_beg = b * chunk;
    const int s_end = min(V, s_beg + chunk);
    const int s_len = max(0, s_end - s_beg);

    if (s_len == 0) {
        if (tid < K) {
            blk_val[out_base + tid] = -1e30f;
            blk_idx[out_base + tid] = 0x7fffffff;
        }
        return;
    }

    __shared__ uint32_t sh_hist[2048];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ int32_t  sh_cand_cnt;
    __shared__ uint32_t sh_cut_bin;
    __shared__ uint32_t sh_gt_cnt;
    __shared__ uint32_t sh_eq_cnt;

    auto clean_val = [](float v) -> float {
        if (!isfinite(v)) return -1e30f;
        return (v < -1e30f) ? -1e30f : v;
    };

    const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int  eff_k   = min(K, s_len);

    if (chunk <= 4096) {
        const int32_t i0 = s_beg + (tid << 2);
        const int32_t i1 = i0 + 1024;
        const int32_t i2 = i0 + 2048;
        const int32_t i3 = i0 + 3072;

        auto load4 = [&](int32_t base_i) -> float4 {
            if (base_i >= s_end) return make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
            float4 f;
            if (vec4_ok && base_i + 4 <= s_end) {
                f = *reinterpret_cast<const float4*>(row + base_i);
            } else {
                f.x = (base_i + 0 < s_end) ? row[base_i + 0] : -1e30f;
                f.y = (base_i + 1 < s_end) ? row[base_i + 1] : -1e30f;
                f.z = (base_i + 2 < s_end) ? row[base_i + 2] : -1e30f;
                f.w = (base_i + 3 < s_end) ? row[base_i + 3] : -1e30f;
            }
            if (base_i + 0 < s_end) f.x = clean_val(f.x);
            if (base_i + 1 < s_end) f.y = clean_val(f.y);
            if (base_i + 2 < s_end) f.z = clean_val(f.z);
            if (base_i + 3 < s_end) f.w = clean_val(f.w);
            return f;
        };

        const float4 fv0 = load4(i0);
        const float4 fv1 = load4(i1);
        const float4 fv2 = load4(i2);
        const float4 fv3 = load4(i3);

        if (K == 1) {
            float bv = -1e30f;
            int32_t bi = 0x7fffffff;
            auto upd4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end && (f.x > bv || (f.x == bv && base_i + 0 < bi))) { bv = f.x; bi = base_i + 0; }
                if (base_i + 1 < s_end && (f.y > bv || (f.y == bv && base_i + 1 < bi))) { bv = f.y; bi = base_i + 1; }
                if (base_i + 2 < s_end && (f.z > bv || (f.z == bv && base_i + 2 < bi))) { bv = f.z; bi = base_i + 2; }
                if (base_i + 3 < s_end && (f.w > bv || (f.w == bv && base_i + 3 < bi))) { bv = f.w; bi = base_i + 3; }
            };
            upd4(fv0, i0); upd4(fv1, i1); upd4(fv2, i2); upd4(fv3, i3);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
            __syncthreads();
            if (tid < 32) {
                float vv = (tid < 8) ? sh_cand_v[tid] : -1e30f;
                int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, vv, o);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                    if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
                }
                if (tid == 0) {
                    blk_val[out_base] = vv;
                    blk_idx[out_base] = (ii == 0x7fffffff) ? 0 : ii;
                }
            }
            return;
        }

        // Pass 1: 11-bit MSB histogram (2048 bins)
        for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
        if (tid == 0) sh_cand_cnt = 0;
        __syncthreads();

        auto hist_one = [&](float v, int32_t idx) {
            if (idx < s_end) atomicAdd(&sh_hist[samp_f32_to_sortable(v) >> 21], 1u);
        };
        auto hist4 = [&](float4 f, int32_t base_i) {
            hist_one(f.x, base_i + 0); hist_one(f.y, base_i + 1);
            hist_one(f.z, base_i + 2); hist_one(f.w, base_i + 3);
        };
        hist4(fv0, i0); hist4(fv1, i1); hist4(fv2, i2); hist4(fv3, i3);
        __syncthreads();

        samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, eff_k, tid);
        const uint32_t cut1 = sh_cut_bin;
        const uint32_t tot1 = sh_gt_cnt + sh_eq_cnt;

        auto push_cand = [&](float v, int32_t idx, uint32_t key) {
            const int pos = atomicAdd(&sh_cand_cnt, 1);
            if (pos < 256) {
                sh_cand_k[pos] = key;
                sh_cand_v[pos] = v;
                sh_cand_i[pos] = idx;
            }
        };

        if (tot1 <= 256u) {
            auto emit4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) >= cut1) push_cand(f.x, base_i + 0, k); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) >= cut1) push_cand(f.y, base_i + 1, k); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) >= cut1) push_cand(f.z, base_i + 2, k); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) >= cut1) push_cand(f.w, base_i + 3, k); }
            };
            emit4(fv0, i0); emit4(fv1, i1); emit4(fv2, i2); emit4(fv3, i3);
            __syncthreads();
        } else {
            auto emit_gt1 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) > cut1) push_cand(f.x, base_i + 0, k); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) > cut1) push_cand(f.y, base_i + 1, k); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) > cut1) push_cand(f.z, base_i + 2, k); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) > cut1) push_cand(f.w, base_i + 3, k); }
            };
            emit_gt1(fv0, i0); emit_gt1(fv1, i1); emit_gt1(fv2, i2); emit_gt1(fv3, i3);
            for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
            __syncthreads();

            const int rem1 = eff_k - sh_cand_cnt;
            auto hist2_4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
            };
            hist2_4(fv0, i0); hist2_4(fv1, i1); hist2_4(fv2, i2); hist2_4(fv3, i3);
            __syncthreads();
            samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, rem1, tid);
            const uint32_t pfx2 = (cut1 << 11) | sh_cut_bin;

            if (static_cast<uint32_t>(sh_cand_cnt) + sh_gt_cnt + sh_eq_cnt <= 256u) {
                auto emit_ge2 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.w, base_i + 3, k); }
                };
                emit_ge2(fv0, i0); emit_ge2(fv1, i1); emit_ge2(fv2, i2); emit_ge2(fv3, i3);
                __syncthreads();
            } else {
                auto emit_gt2 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.w, base_i + 3, k); }
                };
                emit_gt2(fv0, i0); emit_gt2(fv1, i1); emit_gt2(fv2, i2); emit_gt2(fv3, i3);
                for (int u = tid; u < 1024; u += 256) sh_hist[u] = 0u;
                __syncthreads();

                const int rem2 = eff_k - sh_cand_cnt;
                auto hist3_4 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                };
                hist3_4(fv0, i0); hist3_4(fv1, i1); hist3_4(fv2, i2); hist3_4(fv3, i3);
                __syncthreads();
                samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 1024, rem2, tid);
                const uint32_t cut_key = (pfx2 << 10) | sh_cut_bin;

                auto emit_gt3 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.w, base_i + 3, k); }
                };
                emit_gt3(fv0, i0); emit_gt3(fv1, i1); emit_gt3(fv2, i2); emit_gt3(fv3, i3);
                __syncthreads();

                auto emit_eq_slice = [&](float4 f, int32_t base_i) {
                    const int need = eff_k - sh_cand_cnt;
                    if (need <= 0) return;
                    const bool m0 = (base_i + 0 < s_end) && (samp_f32_to_sortable(f.x) == cut_key);
                    const bool m1 = (base_i + 1 < s_end) && (samp_f32_to_sortable(f.y) == cut_key);
                    const bool m2 = (base_i + 2 < s_end) && (samp_f32_to_sortable(f.z) == cut_key);
                    const bool m3 = (base_i + 3 < s_end) && (samp_f32_to_sortable(f.w) == cut_key);
                    int tc = (m0 ? 1 : 0) + (m1 ? 1 : 0) + (m2 ? 1 : 0) + (m3 ? 1 : 0);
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
                    int cur_base = sh_cand_cnt;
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
                emit_eq_slice(fv0, i0);
                emit_eq_slice(fv1, i1);
                emit_eq_slice(fv2, i2);
                emit_eq_slice(fv3, i3);
            }
        }

        const int cnt = min(sh_cand_cnt, 256);
        if (tid >= cnt) {
            sh_cand_k[tid] = 0u;
            sh_cand_v[tid] = -1e30f;
            sh_cand_i[tid] = 0x7fffffff;
        }
        __syncthreads();
        samp_bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

        if (tid < K) {
            blk_val[out_base + tid] = sh_cand_v[tid];
            blk_idx[out_base + tid] = (sh_cand_i[tid] == 0x7fffffff) ? 0x7fffffff : sh_cand_i[tid];
        }
        return;
    }

    // General fallback for V > 262,144
    __shared__ int32_t sh_win[kMaxTopK];
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int32_t bi = 0x7fffffff;
        for (int i = s_beg + tid; i < s_end; i += 256) {
            bool taken = false;
            for (int p = 0; p < k; ++p) {
                if (sh_win[p] == i) { taken = true; break; }
            }
            if (taken) continue;
            const float v = clean_val(row[i]);
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
        __syncthreads();
        if (tid < 32) {
            float vv = (tid < 8) ? sh_cand_v[tid] : -1e30f;
            int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, vv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
            }
            if (tid == 0) {
                blk_val[out_base + k] = vv;
                blk_idx[out_base + k] = ii;
                sh_win[k] = ii;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel #17: Batched Top-K Sampler Stage 2 (`min_p -> top_p -> inverse-CDF`)
//   Grid: dim3(n_emit), Block: 256, Static SMEM: ~11.8 KiB (<= 32 KiB)
//   Exact Philox4x32-10 (`salt = 0xA511E9B3u`) bit-identical solo parity!
//   Dummy rows (`slot < 0 || slot >= max_slots`) exit without touching `out_tokens`!
// ============================================================================
static __global__ __launch_bounds__(256, 2)
void nemo_batch_sample_topk_stage2_kernel(
    const float* __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    const NemoBatchSampleParamsDevice* __restrict__ d_sample_params,
    const int32_t* __restrict__ d_emit_pos_ids,
    const int32_t* __restrict__ d_emit_slot_ids,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_tokens_mapped,
    int n_emit, int max_slots
) {
    constexpr int kS1Blks  = kNemoBatchSamplerStage1Blks;
    constexpr int kMaxTopK = kNemoBatchSamplerMaxTopK;

    const int e = static_cast<int>(blockIdx.x);
    if (e >= n_emit) return;

    const int32_t slot = d_emit_slot_ids[e];
    if (slot < 0 || slot >= max_slots) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    const NemoBatchSampleParamsDevice sp = d_sample_params[e];
    const int K = (sp.temperature <= 0.0f) ? 1 : max(1, min(sp.top_k, kMaxTopK));

    __shared__ uint32_t sh_hist[2048];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ int32_t  sh_cand_cnt;
    __shared__ uint32_t sh_cut_bin;
    __shared__ uint32_t sh_gt_cnt;
    __shared__ uint32_t sh_eq_cnt;
    __shared__ float    sh_probs[kMaxTopK];

    // Fast path for K == 1 (greedy): 64-element reduction
    if (K == 1) {
        float bv = -1e30f;
        int32_t bi = 0x7fffffff;
        if (tid < kS1Blks) {
            const size_t base = (static_cast<size_t>(e) * kS1Blks + tid) * kMaxTopK;
            bv = blk_val[base];
            bi = blk_idx[base];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float vv = sh_cand_v[0];
            int32_t ii = sh_cand_i[0];
            for (int w = 1; w < 2; ++w) {
                if (sh_cand_v[w] > vv || (sh_cand_v[w] == vv && sh_cand_i[w] < ii)) {
                    vv = sh_cand_v[w];
                    ii = sh_cand_i[w];
                }
            }
            const int32_t chosen = (ii == 0x7fffffff) ? 0 : ii;
            if (out_tokens != nullptr) out_tokens[e] = chosen;
            if (out_tokens_mapped != nullptr) store_release_sys_s32(out_tokens_mapped + e, chosen);
        }
        return;
    }

    const int blk   = tid >> 2; // 0..63
    const int lane4 = tid & 3;  // 0..3
    const size_t blk_base = (static_cast<size_t>(e) * kS1Blks + blk) * kMaxTopK;

    float   rv[16];
    int32_t ri[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int kk = (j << 2) + lane4;
        if (kk < K) {
            rv[j] = blk_val[blk_base + kk];
            ri[j] = blk_idx[blk_base + kk];
        } else {
            rv[j] = -1e30f;
            ri[j] = 0x7fffffff;
        }
    }

    for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
    if (tid == 0) sh_cand_cnt = 0;
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (ri[j] != 0x7fffffff) {
            atomicAdd(&sh_hist[samp_f32_to_sortable(rv[j]) >> 21], 1u);
        }
    }
    __syncthreads();

    samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, K, tid);
    const uint32_t cut1 = sh_cut_bin;
    const uint32_t tot1 = sh_gt_cnt + sh_eq_cnt;

    auto push_cand = [&](float v, int32_t idx, uint32_t key) {
        const int pos = atomicAdd(&sh_cand_cnt, 1);
        if (pos < 256) {
            sh_cand_k[pos] = key;
            sh_cand_v[pos] = v;
            sh_cand_i[pos] = idx;
        }
    };

    if (tot1 <= 256u) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = samp_f32_to_sortable(rv[j]);
                if ((k >> 21) >= cut1) push_cand(rv[j], ri[j], k);
            }
        }
        __syncthreads();
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = samp_f32_to_sortable(rv[j]);
                if ((k >> 21) > cut1) push_cand(rv[j], ri[j], k);
            }
        }
        for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
        __syncthreads();
        const int rem1 = K - sh_cand_cnt;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = samp_f32_to_sortable(rv[j]);
                if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u);
            }
        }
        __syncthreads();
        samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, rem1, tid);
        const uint32_t pfx2 = (cut1 << 11) | sh_cut_bin;

        if (static_cast<uint32_t>(sh_cand_cnt) + sh_gt_cnt + sh_eq_cnt <= 256u) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(rv[j], ri[j], k);
                }
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(rv[j], ri[j], k);
                }
            }
            for (int u = tid; u < 1024; u += 256) sh_hist[u] = 0u;
            __syncthreads();
            const int rem2 = K - sh_cand_cnt;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u);
                }
            }
            __syncthreads();
            samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 1024, rem2, tid);
            const uint32_t cut_key = (pfx2 << 10) | sh_cut_bin;

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 10) == pfx2 && k > cut_key) push_cand(rv[j], ri[j], k);
                }
            }
            __syncthreads();

            const int need_eq = K - sh_cand_cnt;
            if (need_eq > 0) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const bool m = (ri[j] != 0x7fffffff) && (samp_f32_to_sortable(rv[j]) == cut_key);
                    const uint32_t mask = __ballot_sync(0xffffffffu, m);
                    const int lc = __popc(mask & ((1u << ln) - 1u));
                    if (ln == 0) sh_warp_sum[wp] = static_cast<uint32_t>(__popc(mask));
                    __syncthreads();
                    int boff = 0;
                    for (int w = 0; w < wp; ++w) boff += static_cast<int>(sh_warp_sum[w]);
                    const int cur_base = sh_cand_cnt;
                    if (m) {
                        const int pos = cur_base + boff + lc;
                        if (pos < K) {
                            sh_cand_k[pos] = cut_key;
                            sh_cand_v[pos] = rv[j];
                            sh_cand_i[pos] = ri[j];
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
            }
        }
    }

    const int cnt = min(sh_cand_cnt, 256);
    if (tid >= cnt) {
        sh_cand_k[tid] = 0u;
        sh_cand_v[tid] = -1e30f;
        sh_cand_i[tid] = 0x7fffffff;
    }
    __syncthreads();
    samp_bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

    if (tid == 0) {
        int32_t chosen = (sh_cand_i[0] == 0x7fffffff) ? 0 : sh_cand_i[0];
        if (sp.temperature > 0.0f && K > 1) {
            const float inv_t = 1.0f / fmaxf(sp.temperature, 1e-5f);
            const float m0    = sh_cand_v[0] * inv_t;
            float sum_p = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float p = (sh_cand_i[k] != 0x7fffffff) ? expf(sh_cand_v[k] * inv_t - m0) : 0.0f;
                sh_probs[k] = p;
                sum_p += p;
            }
            const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
            int eff_k = K;
            if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
                const float thresh = sp.min_p * sh_probs[0];
                int mk = 1;
                for (int k = 1; k < eff_k; ++k) {
                    if (sh_probs[k] >= thresh) mk = k + 1;
                    else break;
                }
                eff_k = mk;
            }
            if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
                float cum = 0.0f;
                int pk = 1;
                for (int k = 0; k < eff_k; ++k) {
                    cum += sh_probs[k] * inv_sum;
                    pk = k + 1;
                    if (cum >= sp.top_p) break;
                }
                eff_k = pk;
            }
            const uint32_t pos_u = (d_emit_pos_ids != nullptr)
                ? static_cast<uint32_t>(d_emit_pos_ids[e])
                : static_cast<uint32_t>(sp.pos);
            const float u = philox4x32_10_u01(sp.seed, pos_u, kNemoBatchPhiloxSalt);
            float norm_p = 0.0f;
            for (int k = 0; k < eff_k; ++k) norm_p += sh_probs[k];
            const float target = u * norm_p;
            float run = 0.0f;
            chosen = (sh_cand_i[eff_k - 1] == 0x7fffffff) ? 0 : sh_cand_i[eff_k - 1];
            for (int k = 0; k < eff_k; ++k) {
                run += sh_probs[k];
                if (run >= target) {
                    chosen = (sh_cand_i[k] == 0x7fffffff) ? 0 : sh_cand_i[k];
                    break;
                }
            }
        }
        if (out_tokens != nullptr) out_tokens[e] = chosen;
        if (out_tokens_mapped != nullptr) store_release_sys_s32(out_tokens_mapped + e, chosen);
    }
}

// ============================================================================
// Kernel #18: Single-Launch Bit-Lossless Solo -> Paged QSA KV + DSA Migration
//   Grid: dim3(n_pages, n_qsa_layers), Block: 256, Static SMEM: 0 B
//   Supports ALL 6 combinations: {FP16, K8V8, K4V4} x {FP8-DSA, FP16-DSA}!
// ============================================================================
__device__ __forceinline__ void copy_bytes_vec16(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    size_t nbytes,
    int tid
) {
    const size_t n16 = nbytes >> 4;
    auto*       d16 = reinterpret_cast<uint4*>(dst);
    const auto* s16 = reinterpret_cast<const uint4*>(src);
    for (size_t i = static_cast<size_t>(tid); i < n16; i += 256) {
        d16[i] = s16[i];
    }
    const size_t tail = n16 << 4;
    if (tail + static_cast<size_t>(tid) < nbytes) {
        dst[tail + static_cast<size_t>(tid)] = src[tail + static_cast<size_t>(tid)];
    }
}

template <NemoBatchKvMode KV_MODE, bool FP8_DSA>
static __global__ __launch_bounds__(256, 4)
void nemo_batch_migrate_solo_to_paged_kv_kernel(
    const NemoSoloQsaLayerSrc* __restrict__ d_solo_layers,
    const int32_t* __restrict__ d_solo_page_table,
    NemoBatchKvPoolDesc kv_desc,
    const int32_t* __restrict__ d_dst_pages,
    int32_t slot_id,
    int n_pages, int n_qsa_layers
) {
    const int p = static_cast<int>(blockIdx.x);
    const int q = static_cast<int>(blockIdx.y);
    if (p >= n_pages || q >= n_qsa_layers) return;

    int32_t dst_page = -1;
    if (d_dst_pages != nullptr) {
        dst_page = d_dst_pages[p];
    } else {
        if (slot_id < 0 || slot_id >= kv_desc.max_slots || p >= kv_desc.bt_stride) return;
        dst_page = kv_desc.d_block_tables[static_cast<size_t>(slot_id) * kv_desc.bt_stride + p];
    }
    if (dst_page < 0) return;

    const int32_t src_page = (d_solo_page_table != nullptr) ? d_solo_page_table[p] : p;
    if (src_page < 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const NemoSoloQsaLayerSrc src = d_solo_layers[q];
    const size_t dst_lbase = paged_layer_base(kv_desc, dst_page, q);

    constexpr size_t kHalfBytes = kv_half_bytes(KV_MODE);
    constexpr size_t kScHalf    = kv_scale_half_bytes();
    constexpr size_t kIdxBytes  = static_cast<size_t>(kNemoBatchKvPageTokens) * kNemoBatchIdxD * (FP8_DSA ? 1ULL : sizeof(__half));
    constexpr size_t kIdxScBytes = static_cast<size_t>(kNemoBatchKvPageTokens);

    // 1) sub[0]: K half + V half
    uint8_t* dst_sub0 = kv_desc.pool_base + dst_lbase + kv_desc.sub_offsets[0];
    if (src.k_pages != nullptr) {
        copy_bytes_vec16(dst_sub0, src.k_pages + static_cast<size_t>(src_page) * kHalfBytes, kHalfBytes, tid);
    }
    if (src.v_pages != nullptr) {
        copy_bytes_vec16(dst_sub0 + kHalfBytes, src.v_pages + static_cast<size_t>(src_page) * kHalfBytes, kHalfBytes, tid);
    }

    // 2) sub[1]: K_sc + V_sc (K8V8 & K4V4 only)
    if constexpr (KV_MODE != NEMO_KV_FP16) {
        uint8_t* dst_sub1 = kv_desc.pool_base + dst_lbase + kv_desc.sub_offsets[1];
        if (src.k_scales != nullptr) {
            copy_bytes_vec16(
                dst_sub1,
                reinterpret_cast<const uint8_t*>(src.k_scales + static_cast<size_t>(src_page) * kNemoBatchKvPageTokens),
                kScHalf, tid);
        }
        if (src.v_scales != nullptr) {
            copy_bytes_vec16(
                dst_sub1 + kScHalf,
                reinterpret_cast<const uint8_t*>(src.v_scales + static_cast<size_t>(src_page) * kNemoBatchKvPageTokens),
                kScHalf, tid);
        }
    }

    // 3) sub[2]: DSA K_idx (FP8 E4M3 or FP16)
    if (src.k_idx_pages != nullptr) {
        uint8_t* dst_sub2 = kv_desc.pool_base + dst_lbase + kv_desc.sub_offsets[2];
        copy_bytes_vec16(dst_sub2, src.k_idx_pages + static_cast<size_t>(src_page) * kIdxBytes, kIdxBytes, tid);
    }

    // 4) sub[3]: DSA K_idx UE8M0 scales (FP8-DSA only)
    if constexpr (FP8_DSA) {
        if (src.k_idx_scales_ue8m0 != nullptr) {
            uint8_t* dst_sub3 = kv_desc.pool_base + dst_lbase + kv_desc.sub_offsets[3];
            copy_bytes_vec16(
                dst_sub3,
                src.k_idx_scales_ue8m0 + static_cast<size_t>(src_page) * kIdxScBytes,
                kIdxScBytes, tid);
        }
    }
}

// ============================================================================
// Kernel #19: CoW Copy-on-Write Page Duplicator inside `VmmPagedBlockPool`
//   Grid: dim3(n_pages, n_qsa_layers), Block: 256, Static SMEM: 0 B
//   Copies full `layer_stride_bytes` per `(page, layer)` via vectorized `uint4`.
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void nemo_batch_copy_paged_kv_pages_kernel(
    NemoBatchKvPoolDesc kv_desc,
    const int32_t* __restrict__ d_src_pages,
    const int32_t* __restrict__ d_dst_pages,
    int32_t src_page_scalar,
    int32_t dst_page_scalar,
    int n_pages, int n_qsa_layers
) {
    const int p = static_cast<int>(blockIdx.x);
    const int q = static_cast<int>(blockIdx.y);
    if (p >= n_pages || q >= n_qsa_layers) return;

    const int32_t src_page = (d_src_pages != nullptr) ? d_src_pages[p] : src_page_scalar;
    const int32_t dst_page = (d_dst_pages != nullptr) ? d_dst_pages[p] : dst_page_scalar;
    if (src_page < 0 || dst_page < 0 || src_page == dst_page) return;

    const size_t src_lbase = paged_layer_base(kv_desc, src_page, q);
    const size_t dst_lbase = paged_layer_base(kv_desc, dst_page, q);
    const uint8_t* src_ptr = kv_desc.pool_base + src_lbase;
    uint8_t*       dst_ptr = kv_desc.pool_base + dst_lbase;

    copy_bytes_vec16(dst_ptr, src_ptr, static_cast<size_t>(kv_desc.layer_stride_bytes), static_cast<int>(threadIdx.x));
}

// ============================================================================
// Kernel #20: Batched Speculative GDP Selective Commit (ALL GDP Layers in 1 Launch!)
//   Grid: dim3(H, n_seqs, n_gdp_layers), Block: 256, Static SMEM: 0 B, 0 B spills!
//   Replays exact `d_seq_n_commit[seq]` cached post-conv rows onto `S_live` + shifts `conv_live`.
//   Dummy/invalid slots (`slot < 0 || slot >= slab.max_slots || nc <= 0`) exit immediately.
// ============================================================================
template <bool S_FP16 = false>
static __global__ __launch_bounds__(256, 2)
void nemo_batch_gdp_spec_commit_kernel(
    NemoBatchStateSlabDesc slab,
    NemoBatchGdpCommitCacheDesc cache,
    const int32_t* __restrict__ d_seq_slot_ids,
    const int32_t* __restrict__ d_seq_row_offsets,
    const int32_t* __restrict__ d_seq_n_commit,
    int n_seqs
) {
    constexpr int DK = kNemoBatchGdpDk;
    constexpr int DV = kNemoBatchGdpDv;
    constexpr int P  = kNemoBatchGdpP;

    const int h   = static_cast<int>(blockIdx.x);
    const int seq = static_cast<int>(blockIdx.y);
    const int g   = static_cast<int>(blockIdx.z);
    if (h >= cache.H || seq >= n_seqs || g >= cache.n_layers) return;

    const int32_t slot = __ldg(d_seq_slot_ids + seq);
    if (slot < 0 || slot >= slab.max_slots) return;

    const int nc = __ldg(d_seq_n_commit + seq);
    if (nc <= 0) return;

    const int r0 = __ldg(d_seq_row_offsets + seq);
    if (r0 < 0 || (r0 + nc) > cache.T_cap) return;

    uint8_t* slot_base = static_cast<uint8_t*>(slab.d_slot_ptrs[slot]);
    if (slot_base == nullptr) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int v_row = tid >> 2; // 0..63
    const int k_grp = tid & 3;  // 0..3
    const int H     = cache.H;

    // 1) Replay exact `nc` cached rows onto `S_live[g]` (0 B SMEM, L1 broadcast of `k_norm`)
    uint8_t* S_raw = slot_base + slab.off_gdp_S + static_cast<size_t>(g) * slab.gdp_s_bytes;
    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;

    float4 s0, s1, s2, s3, s4, s5, s6, s7;
    if constexpr (S_FP16) {
        const __half* S_h = reinterpret_cast<const __half*>(S_raw);
        s0 = gdp_load_s4_f16(S_h + row_s_off +   0);
        s1 = gdp_load_s4_f16(S_h + row_s_off +  16);
        s2 = gdp_load_s4_f16(S_h + row_s_off +  32);
        s3 = gdp_load_s4_f16(S_h + row_s_off +  48);
        s4 = gdp_load_s4_f16(S_h + row_s_off +  64);
        s5 = gdp_load_s4_f16(S_h + row_s_off +  80);
        s6 = gdp_load_s4_f16(S_h + row_s_off +  96);
        s7 = gdp_load_s4_f16(S_h + row_s_off + 112);
    } else {
        const float* S_live = reinterpret_cast<const float*>(S_raw);
        s0 = *reinterpret_cast<const float4*>(S_live + row_s_off +   0);
        s1 = *reinterpret_cast<const float4*>(S_live + row_s_off +  16);
        s2 = *reinterpret_cast<const float4*>(S_live + row_s_off +  32);
        s3 = *reinterpret_cast<const float4*>(S_live + row_s_off +  48);
        s4 = *reinterpret_cast<const float4*>(S_live + row_s_off +  64);
        s5 = *reinterpret_cast<const float4*>(S_live + row_s_off +  80);
        s6 = *reinterpret_cast<const float4*>(S_live + row_s_off +  96);
        s7 = *reinterpret_cast<const float4*>(S_live + row_s_off + 112);
    }

    const float* k_layer  = cache.k_norm     + static_cast<size_t>(g) * cache.k_layer_elems;
    const float* v_layer  = cache.v_tilde    + static_cast<size_t>(g) * cache.v_layer_elems;
    const float* bd_layer = cache.beta_decay + static_cast<size_t>(g) * cache.bd_layer_elems;

    for (int j = 0; j < nc; ++j) {
        const int t = r0 + j;
        const size_t th = static_cast<size_t>(t) * H + h;
        const float decay = __ldg(bd_layer + th * (P + 1) + P);
        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
        s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;
        s4.x *= decay; s4.y *= decay; s4.z *= decay; s4.w *= decay;
        s5.x *= decay; s5.y *= decay; s5.z *= decay; s5.w *= decay;
        s6.x *= decay; s6.y *= decay; s6.z *= decay; s6.w *= decay;
        s7.x *= decay; s7.y *= decay; s7.z *= decay; s7.w *= decay;

        #pragma unroll 1
        for (int p = 0; p < P; ++p) {
            const float* kp = k_layer + (th * P + p) * DK + k_grp * 4;
            const float vp  = __ldg(v_layer + (th * P + p) * DV + v_row);
            const float bp  = __ldg(bd_layer + th * (P + 1) + p);

            float pred = 0.0f;
            {
                const float4 k0 = __ldg(reinterpret_cast<const float4*>(kp +  0));
                const float4 k1 = __ldg(reinterpret_cast<const float4*>(kp + 16));
                const float4 k2 = __ldg(reinterpret_cast<const float4*>(kp + 32));
                const float4 k3 = __ldg(reinterpret_cast<const float4*>(kp + 48));
                pred = fmaf(s0.x, k0.x, pred); pred = fmaf(s0.y, k0.y, pred); pred = fmaf(s0.z, k0.z, pred); pred = fmaf(s0.w, k0.w, pred);
                pred = fmaf(s1.x, k1.x, pred); pred = fmaf(s1.y, k1.y, pred); pred = fmaf(s1.z, k1.z, pred); pred = fmaf(s1.w, k1.w, pred);
                pred = fmaf(s2.x, k2.x, pred); pred = fmaf(s2.y, k2.y, pred); pred = fmaf(s2.z, k2.z, pred); pred = fmaf(s2.w, k2.w, pred);
                pred = fmaf(s3.x, k3.x, pred); pred = fmaf(s3.y, k3.y, pred); pred = fmaf(s3.z, k3.z, pred); pred = fmaf(s3.w, k3.w, pred);
            }
            {
                const float4 k4 = __ldg(reinterpret_cast<const float4*>(kp +  64));
                const float4 k5 = __ldg(reinterpret_cast<const float4*>(kp +  80));
                const float4 k6 = __ldg(reinterpret_cast<const float4*>(kp +  96));
                const float4 k7 = __ldg(reinterpret_cast<const float4*>(kp + 112));
                pred = fmaf(s4.x, k4.x, pred); pred = fmaf(s4.y, k4.y, pred); pred = fmaf(s4.z, k4.z, pred); pred = fmaf(s4.w, k4.w, pred);
                pred = fmaf(s5.x, k5.x, pred); pred = fmaf(s5.y, k5.y, pred); pred = fmaf(s5.z, k5.z, pred); pred = fmaf(s5.w, k5.w, pred);
                pred = fmaf(s6.x, k6.x, pred); pred = fmaf(s6.y, k6.y, pred); pred = fmaf(s6.z, k6.z, pred); pred = fmaf(s6.w, k6.w, pred);
                pred = fmaf(s7.x, k7.x, pred); pred = fmaf(s7.y, k7.y, pred); pred = fmaf(s7.z, k7.z, pred); pred = fmaf(s7.w, k7.w, pred);
            }
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);

            const float delta = (vp - pred) * bp;
            {
                const float4 k0 = __ldg(reinterpret_cast<const float4*>(kp +  0));
                const float4 k1 = __ldg(reinterpret_cast<const float4*>(kp + 16));
                const float4 k2 = __ldg(reinterpret_cast<const float4*>(kp + 32));
                const float4 k3 = __ldg(reinterpret_cast<const float4*>(kp + 48));
                s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y); s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
                s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y); s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
                s2.x = fmaf(delta, k2.x, s2.x); s2.y = fmaf(delta, k2.y, s2.y); s2.z = fmaf(delta, k2.z, s2.z); s2.w = fmaf(delta, k2.w, s2.w);
                s3.x = fmaf(delta, k3.x, s3.x); s3.y = fmaf(delta, k3.y, s3.y); s3.z = fmaf(delta, k3.z, s3.z); s3.w = fmaf(delta, k3.w, s3.w);
            }
            {
                const float4 k4 = __ldg(reinterpret_cast<const float4*>(kp +  64));
                const float4 k5 = __ldg(reinterpret_cast<const float4*>(kp +  80));
                const float4 k6 = __ldg(reinterpret_cast<const float4*>(kp +  96));
                const float4 k7 = __ldg(reinterpret_cast<const float4*>(kp + 112));
                s4.x = fmaf(delta, k4.x, s4.x); s4.y = fmaf(delta, k4.y, s4.y); s4.z = fmaf(delta, k4.z, s4.z); s4.w = fmaf(delta, k4.w, s4.w);
                s5.x = fmaf(delta, k5.x, s5.x); s5.y = fmaf(delta, k5.y, s5.y); s5.z = fmaf(delta, k5.z, s5.z); s5.w = fmaf(delta, k5.w, s5.w);
                s6.x = fmaf(delta, k6.x, s6.x); s6.y = fmaf(delta, k6.y, s6.y); s6.z = fmaf(delta, k6.z, s6.z); s6.w = fmaf(delta, k6.w, s6.w);
                s7.x = fmaf(delta, k7.x, s7.x); s7.y = fmaf(delta, k7.y, s7.y); s7.z = fmaf(delta, k7.z, s7.z); s7.w = fmaf(delta, k7.w, s7.w);
            }
        }
        if constexpr (S_FP16) {
            if (j + 1 < nc) {
                s0 = gdp_round_s4_f16(s0); s1 = gdp_round_s4_f16(s1);
                s2 = gdp_round_s4_f16(s2); s3 = gdp_round_s4_f16(s3);
                s4 = gdp_round_s4_f16(s4); s5 = gdp_round_s4_f16(s5);
                s6 = gdp_round_s4_f16(s6); s7 = gdp_round_s4_f16(s7);
            }
        }
    }

    if constexpr (S_FP16) {
        __half* S_h = reinterpret_cast<__half*>(S_raw);
        gdp_store_s4_f16(S_h + row_s_off +   0, s0);
        gdp_store_s4_f16(S_h + row_s_off +  16, s1);
        gdp_store_s4_f16(S_h + row_s_off +  32, s2);
        gdp_store_s4_f16(S_h + row_s_off +  48, s3);
        gdp_store_s4_f16(S_h + row_s_off +  64, s4);
        gdp_store_s4_f16(S_h + row_s_off +  80, s5);
        gdp_store_s4_f16(S_h + row_s_off +  96, s6);
        gdp_store_s4_f16(S_h + row_s_off + 112, s7);
    } else {
        float* S_live = reinterpret_cast<float*>(S_raw);
        *reinterpret_cast<float4*>(S_live + row_s_off +   0) = s0;
        *reinterpret_cast<float4*>(S_live + row_s_off +  16) = s1;
        *reinterpret_cast<float4*>(S_live + row_s_off +  32) = s2;
        *reinterpret_cast<float4*>(S_live + row_s_off +  48) = s3;
        *reinterpret_cast<float4*>(S_live + row_s_off +  64) = s4;
        *reinterpret_cast<float4*>(S_live + row_s_off +  80) = s5;
        *reinterpret_cast<float4*>(S_live + row_s_off +  96) = s6;
        *reinterpret_cast<float4*>(S_live + row_s_off + 112) = s7;
    }

    // 2) Shift `conv_live[g]` by exact `nc` rows across all `H * 256` threads per `(seq, g)`
    const int d_tot = cache.d_tot;
    __nv_bfloat16* conv_live = reinterpret_cast<__nv_bfloat16*>(
        slot_base + slab.off_gdp_conv + static_cast<size_t>(g) * slab.gdp_conv_bytes);
    const __nv_bfloat16* conv_layer = cache.conv_in + static_cast<size_t>(g) * cache.conv_layer_elems;

    const int gtid    = h * 256 + tid;
    const int gstride = H * 256;
    for (int c = gtid; c < d_tot; c += gstride) {
        if (nc >= 3) {
            conv_live[static_cast<size_t>(0) * d_tot + c] = __ldg(conv_layer + static_cast<size_t>(r0 + nc - 3) * d_tot + c);
            conv_live[static_cast<size_t>(1) * d_tot + c] = __ldg(conv_layer + static_cast<size_t>(r0 + nc - 2) * d_tot + c);
            conv_live[static_cast<size_t>(2) * d_tot + c] = __ldg(conv_layer + static_cast<size_t>(r0 + nc - 1) * d_tot + c);
        } else if (nc == 2) {
            const __nv_bfloat16 old2 = conv_live[static_cast<size_t>(2) * d_tot + c];
            conv_live[static_cast<size_t>(0) * d_tot + c] = old2;
            conv_live[static_cast<size_t>(1) * d_tot + c] = __ldg(conv_layer + static_cast<size_t>(r0 + 0) * d_tot + c);
            conv_live[static_cast<size_t>(2) * d_tot + c] = __ldg(conv_layer + static_cast<size_t>(r0 + 1) * d_tot + c);
        } else {
            const __nv_bfloat16 old1 = conv_live[static_cast<size_t>(1) * d_tot + c];
            const __nv_bfloat16 old2 = conv_live[static_cast<size_t>(2) * d_tot + c];
            conv_live[static_cast<size_t>(0) * d_tot + c] = old1;
            conv_live[static_cast<size_t>(1) * d_tot + c] = old2;
            conv_live[static_cast<size_t>(2) * d_tot + c] = __ldg(conv_layer + static_cast<size_t>(r0 + 0) * d_tot + c);
        }
    }
}

// ============================================================================
// Kernel #21: Mixed-Slot Spec Verify Token Pack & Zero-Copy Mapped Mirror (0 B SMEM)
//   Grid: 1, Block: 32, Static SMEM: 0 B
//   Eliminates any mid-step host sync between Draft and Target Verify!
// ============================================================================
static __global__ __launch_bounds__(32, 1)
void nemo_batch_spec_scatter_verify_toks_kernel(
    const int32_t* __restrict__ verify_seq_row_start,       // [n_verify_seqs + 1]
    const int32_t* __restrict__ verify_seq_anchor_tok,      // [n_verify_seqs]
    const int32_t* __restrict__ verify_seq_draft_row_start, // [n_verify_seqs] (-1 if K_i == 0)
    const int32_t* __restrict__ d_draft_verify_toks,        // optional [T_draft] `[anchor, d_0..]`
    int32_t*       __restrict__ out_tok_in,                 // [T_verify]
    int32_t*       __restrict__ out_tok_mapped,             // optional [T_verify] zero-copy host mirror
    int n_verify_seqs, int T_verify, int V
) {
    for (int r = static_cast<int>(threadIdx.x); r < T_verify; r += 32) {
        int s = 0;
        for (int i = 0; i < n_verify_seqs; ++i) {
            if (r < __ldg(verify_seq_row_start + i + 1)) {
                s = i;
                break;
            }
        }
        const int r0      = __ldg(verify_seq_row_start + s);
        const int local_b = r - r0;
        int32_t tok;
        if (local_b == 0) {
            tok = __ldg(verify_seq_anchor_tok + s);
        } else {
            const int dr0 = __ldg(verify_seq_draft_row_start + s);
            tok = (dr0 >= 0 && d_draft_verify_toks != nullptr)
                ? __ldg(d_draft_verify_toks + dr0 + local_b)
                : __ldg(verify_seq_anchor_tok + s);
        }
        if (tok < 0 || tok >= V) tok = 0;
        out_tok_in[r] = tok;
        if (out_tok_mapped != nullptr) {
            store_release_sys_s32(out_tok_mapped + r, tok);
        }
    }
}

// ============================================================================
// Kernel #22: Compact Accepted BF16 Target Taps `[T_verify, row_elems]` -> `[T_acc, row_elems]`
//   Grid: dim3(cdiv(row_elems/8, 128), T_acc), Block: 128, Static SMEM: 0 B
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void nemo_batch_gather_taps_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ src_taps,        // [T_verify, row_elems] (16B aligned)
    const int32_t*       __restrict__ d_src_rows,      // [T_acc]
    __nv_bfloat16*       __restrict__ dst_taps,        // [T_acc, row_elems] (16B aligned)
    int T_acc, int row_elems
) {
    const int dst_r = static_cast<int>(blockIdx.y);
    const int blk   = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    const int n8    = row_elems >> 3;
    if (dst_r >= T_acc || blk >= n8) return;

    const int src_r = __ldg(d_src_rows + dst_r);
    if (src_r < 0) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
        src_taps + static_cast<size_t>(src_r) * row_elems) + blk);
    *(reinterpret_cast<uint4*>(dst_taps + static_cast<size_t>(dst_r) * row_elems) + blk) = v;
}

static __global__ __launch_bounds__(256, 4)
void nemo_batch_gather_taps_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ src_taps,
    const int32_t*       __restrict__ d_src_rows,
    __nv_bfloat16*       __restrict__ dst_taps,
    int T_acc, int row_elems
) {
    const int dst_r = static_cast<int>(blockIdx.y);
    const int c     = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (dst_r >= T_acc || c >= row_elems) return;

    const int src_r = __ldg(d_src_rows + dst_r);
    if (src_r < 0) return;
    dst_taps[static_cast<size_t>(dst_r) * row_elems + c] =
        __ldg(src_taps + static_cast<size_t>(src_r) * row_elems + c);
}

} // namespace optc::kernels::nemo_batch
