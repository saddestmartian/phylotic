#pragma once
// Phylotic v3 D1 Phase 2 — Blackwell `sm_120a` Continuous Batching (`c=2..64`) Kernels
// (`kernels/dense_hybrid_batch_attn.cuh`)
//
// Self-contained header (`namespace optc::kernels::dense_batch`):
//   - ALL `__global__` kernels are `static __global__` and ALL host launchers are `inline`
//     (zero LNK2005 duplicate symbols under `-rdc=false` across both
//     `src/runners/dense_hybrid_batch_kernels.cu` and standalone `tests/test_muse_batch_parity.cu`).
//   - PTXAS/SASS invariants: 0 B register spills, 0 B stack frame / lmem, <= 36.5 KiB static SMEM
//     (<= 48 KiB budget), 0 `[R+UR]` SASS instructions.
//   - 100% bucketed CUDA-Graph safe (`slot_id < 0` dummy padding invariance -> `diff_bits == 0`,
//     deterministic ascending Split-KV reduction -> `10x` Graph replay `diff_bits == 0`).
//   - Full parity with solo `dense_hybrid_attn.cuh` / `dense_hybrid_gemm_kernels.cu` across:
//       * SWA-2048 decode (slot-indexed ring slab) & Lock #4 varlen (zero ring overwrite aliasing)
//       * Global NoPE paged KV (`BF16`, `K8V8`, `H128-K4V4`, unit-scale block-16 `NVFP4`)
//       * Batched per-row sampler (exact greedy tie-break, Philox4x32-10, sparse CSR penalties)
//       * Solo -> Paged Global KV D2D migration (`Slot[0]` promotion)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace optc::kernels::dense_batch {

// ============================================================================
// Compile-Time Constants & Contract POD Descriptors (ABI-checked in .cu)
// ============================================================================
static constexpr int kDenseBatchHeadDim         = 128;
static constexpr int kDenseBatchMaxSlots        = 64;
static constexpr int kDenseBatchMaxSubTensors   = 4;
static constexpr int kDenseBatchMaxTokBudget    = 4096;
static constexpr int kDenseBatchNumGraphBuckets = 11;
static constexpr int kDenseBatchMaxPenaltyToks  = 64;
static constexpr int kMaxTopK                   = 64;
static constexpr int kStage1Blocks              = 256;
static constexpr int kTopkStage1Blocks          = 64;

enum DenseKvMode : int {
    DENSE_KV_BF16  = 0,
    DENSE_KV_K8V8  = 1,
    DENSE_KV_K4V4  = 2,
    DENSE_KV_NVFP4 = 3,
};

// ABI-identical mirror of `optc::PagedKvDeviceView` (`include/optc/paged_kv_pool.hpp`).
struct DenseBatchGlobalKvDesc {
    uint8_t* pool_base          = nullptr;
    int32_t* d_block_tables     = nullptr; // [max_slots, bt_stride]
    int32_t  bt_stride          = 0;       // max_pages_per_slot
    int32_t  max_slots          = 0;
    int32_t  num_layers         = 0;
    int32_t  page_tokens        = 512;
    int32_t  num_sub_tensors    = 0;
    uint64_t page_stride_bytes  = 0;
    uint64_t layer_stride_bytes = 0;
    uint64_t sub_offsets[kDenseBatchMaxSubTensors] = {0, 0, 0, 0};
    uint64_t sub_bytes[kDenseBatchMaxSubTensors]   = {0, 0, 0, 0};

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

// Slot-indexed SWA-2048 ring slab descriptor backed by `LazySlotStateSlab`.
struct DenseBatchSwaSlabDesc {
    void* const* d_slot_ptrs    = nullptr; // [max_slots]
    size_t       swa_ring_bytes = 0;       // align_up_256(Hkv * ring_cap * 128 * 2)
    int32_t      n_swa_layers   = 0;
    int32_t      ring_cap       = 0;       // e.g. 2048 or 2112
    int32_t      swa_window     = 2048;
    int32_t      max_slots      = kDenseBatchMaxSlots;

    __device__ __forceinline__ __nv_bfloat16* k_ring_ptr(int32_t slot_id, int32_t swa_layer_idx) const noexcept {
        uint8_t* base = reinterpret_cast<uint8_t*>(d_slot_ptrs[slot_id]);
        return reinterpret_cast<__nv_bfloat16*>(
            base + static_cast<size_t>(2 * swa_layer_idx) * swa_ring_bytes);
    }

    __device__ __forceinline__ __nv_bfloat16* v_ring_ptr(int32_t slot_id, int32_t swa_layer_idx) const noexcept {
        uint8_t* base = reinterpret_cast<uint8_t*>(d_slot_ptrs[slot_id]);
        return reinterpret_cast<__nv_bfloat16*>(
            base + static_cast<size_t>(2 * swa_layer_idx + 1) * swa_ring_bytes);
    }
};

struct SparsePenaltyEntry {
    int32_t token_id = -1;
    int32_t count    = 0;
};

struct DenseBatchSparsePenalties {
    const SparsePenaltyEntry* entries     = nullptr;
    const int32_t*            row_offsets = nullptr; // [n_emit + 1]
    const int32_t*            use_pen     = nullptr; // [n_emit] 0 or 1
};

struct SampleParamsDevice {
    int32_t  top_k;
    float    temperature;
    float    top_p;
    float    min_p;
    uint64_t seed;
    float    presence_penalty;
    float    frequency_penalty;
    float    repetition_penalty;
};

namespace detail {

static constexpr size_t kAlignBytes    = 256ULL;
static constexpr float  kNvfp4ScaleMin = 0.001953125f; // 2^-9 (E4M3FN min positive subnormal 0x01)
static constexpr float  kNvfp4ScaleMax = 448.0f;       // E4M3FN max finite normal 0x7E

constexpr inline size_t align_up_256(size_t n) noexcept {
    return (n + (kAlignBytes - 1ULL)) & ~(kAlignBytes - 1ULL);
}

struct SplitScratchViews {
    float* part_m;
    float* part_l;
    float* part_o;
};

inline size_t split_scratch_bytes_for_ts(size_t ts, int Hq) noexcept {
    const size_t ml_bytes = align_up_256(ts * static_cast<size_t>(Hq) * sizeof(float));
    const size_t o_bytes  = align_up_256(ts * static_cast<size_t>(Hq) * static_cast<size_t>(kDenseBatchHeadDim) * sizeof(float));
    return ml_bytes * 2ULL + o_bytes;
}

inline int max_splits_fitting_scratch(int n_rows, int Hq, size_t scratch_bytes) noexcept {
    if (n_rows <= 0 || Hq <= 0 || scratch_bytes < 768ULL) return 0;
    const size_t per_s_approx = static_cast<size_t>(n_rows) * static_cast<size_t>(Hq) *
                                (2ULL + static_cast<size_t>(kDenseBatchHeadDim)) * sizeof(float);
    if (per_s_approx == 0ULL) return 0;
    size_t s = scratch_bytes / per_s_approx;
    while (s > 0 && split_scratch_bytes_for_ts(static_cast<size_t>(n_rows) * s, Hq) > scratch_bytes) {
        --s;
    }
    return (s > 512ULL) ? 512 : static_cast<int>(s);
}

inline SplitScratchViews bind_split_scratch(void* base, int n_rows, int Hq, int S) noexcept {
    const size_t ts = static_cast<size_t>(n_rows) * static_cast<size_t>(S);
    const size_t ml_bytes = align_up_256(ts * static_cast<size_t>(Hq) * sizeof(float));
    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    SplitScratchViews v;
    v.part_m = reinterpret_cast<float*>(p);
    v.part_l = reinterpret_cast<float*>(p + ml_bytes);
    v.part_o = reinterpret_cast<float*>(p + ml_bytes * 2ULL);
    return v;
}

__device__ __forceinline__ void store_release_sys_s32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile int32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ int swa_ring_slot(int pos, int rcap) {
    return ((rcap & (rcap - 1)) == 0) ? (pos & (rcap - 1)) : (pos % rcap);
}

// Exact FP64 single-pair NeoX RoPE sincos (matches solo `dense_swa_t16_m3.cuh` & `dense_hybrid_attn.cuh`)
__device__ __forceinline__ void rope_neox_pair_fp64(
    int pos, int pair_i, float rope_theta, float& out_c, float& out_s
) {
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double neg_log_step = (rope_theta == 500000.0f)
        ? -0.20503692777194263
        : (-log(static_cast<double>(rope_theta)) * (1.0 / 64.0));
    const double freq   = exp(neg_log_step * static_cast<double>(pair_i));
    const double cycles = static_cast<double>(pos) * freq * kInvTwoPi;
    const float  ang    = static_cast<float>((cycles - floor(cycles)) * kTwoPi);
    __sincosf(ang, &out_s, &out_c);
}

__device__ __forceinline__ void rope_neox_sincos_fp64_4(
    int pos, int pair_base, float rope_theta,
    float (&out_s)[4], float (&out_c)[4]
) {
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double neg_log_step = (rope_theta == 500000.0f)
        ? -0.20503692777194263
        : (-log(static_cast<double>(rope_theta)) * (1.0 / 64.0));
    double freq           = exp(neg_log_step * static_cast<double>(pair_base));
    const double step_mul = exp(neg_log_step);
    const double pos_d    = static_cast<double>(pos);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const double cycles = pos_d * freq * kInvTwoPi;
        const float  ang    = static_cast<float>((cycles - floor(cycles)) * kTwoPi);
        __sincosf(ang, &out_s[k], &out_c[k]);
        freq *= step_mul;
    }
}

// Exact orthogonal normalized Sylvester Walsh-Hadamard Transform H128 (`H128*H128 = I`)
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

__device__ __forceinline__ float compute_k4v4_scale_128_warp_4(const float (&v)[4]) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float sum2 = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, o);
    }
    const float rms = sqrtf(sum2 * (1.0f / 128.0f));
    const float eff_max = (amax <= 4.0f * rms) ? fminf(amax, 2.55f * rms) : amax;
    return fmaxf(eff_max * (1.0f / 7.0f), 1e-12f);
}

__device__ __forceinline__ uint16_t pack4_s4_u16(const float (&v)[4], float inv_sc) {
    const uint32_t u0 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[0] * inv_sc))) + 8);
    const uint32_t u1 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[1] * inv_sc))) + 8);
    const uint32_t u2 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[2] * inv_sc))) + 8);
    const uint32_t u3 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[3] * inv_sc))) + 8);
    return static_cast<uint16_t>(u0 | (u1 << 4) | (u2 << 8) | (u3 << 12));
}

__device__ __forceinline__ void unpack4_u4_to_f32(uint16_t u16, float (&out)[4]) {
    out[0] = static_cast<float>(static_cast<int>(u16 & 0xFu) - 8);
    out[1] = static_cast<float>(static_cast<int>((u16 >> 4) & 0xFu) - 8);
    out[2] = static_cast<float>(static_cast<int>((u16 >> 8) & 0xFu) - 8);
    out[3] = static_cast<float>(static_cast<int>((u16 >> 12) & 0xFu) - 8);
}

__device__ __forceinline__ int32_t pack4_s8_i32(float a, float b, float c, float d, float inv_sc) {
    const int i0 = max(-127, min(127, __float2int_rn(a * inv_sc)));
    const int i1 = max(-127, min(127, __float2int_rn(b * inv_sc)));
    const int i2 = max(-127, min(127, __float2int_rn(c * inv_sc)));
    const int i3 = max(-127, min(127, __float2int_rn(d * inv_sc)));
    return static_cast<int32_t>((i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24));
}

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

__device__ __forceinline__ uint8_t compute_nvfp4_block16_scale_u8(const float (&v)[4], float& out_sc_deq) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float raw_sc = fminf(fmaxf(__fdiv_rn(amax, 6.0f), kNvfp4ScaleMin), kNvfp4ScaleMax);
    const uint8_t sc_u8 = f32_to_e4m3fn_rn(raw_sc);
    out_sc_deq = e4m3fn_to_f32(sc_u8);
    return sc_u8;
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

__device__ __forceinline__ uint16_t pack4_e2m1_u16(const float (&v)[4], float sc_deq) {
    const float q0 = __fdiv_rn(v[0], sc_deq);
    const float q1 = __fdiv_rn(v[1], sc_deq);
    const float q2 = __fdiv_rn(v[2], sc_deq);
    const float q3 = __fdiv_rn(v[3], sc_deq);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    uint16_t out;
    asm("{ .reg .b8 __b0, __b1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3;\n"
        "  mov.b16 %0, {__b0, __b1}; }\n"
        : "=h"(out)
        : "f"(q0), "f"(q1), "f"(q2), "f"(q3));
    return out;
#else
    const uint32_t n0 = quant_e2m1_nib_rtne_sw(q0);
    const uint32_t n1 = quant_e2m1_nib_rtne_sw(q1);
    const uint32_t n2 = quant_e2m1_nib_rtne_sw(q2);
    const uint32_t n3 = quant_e2m1_nib_rtne_sw(q3);
    return static_cast<uint16_t>(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));
#endif
}

__device__ __forceinline__ void unpack4_e2m1_u16_scaled_f32(uint16_t u16, float sc_deq, float (&out)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    uint32_t h0, h1;
    asm("{ .reg .b8 __b0, __b1;\n"
        "  mov.b16 {__b0, __b1}, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __b1; }\n"
        : "=r"(h0), "=r"(h1)
        : "h"(u16));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    out[0] = f0.x * sc_deq;
    out[1] = f0.y * sc_deq;
    out[2] = f1.x * sc_deq;
    out[3] = f1.y * sc_deq;
#else
    const __half2 h0 = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(u16 & 0xFFu), __NV_E2M1));
    const __half2 h1 = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(u16 >> 8), __NV_E2M1));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    out[0] = f0.x * sc_deq;
    out[1] = f0.y * sc_deq;
    out[2] = f1.x * sc_deq;
    out[3] = f1.y * sc_deq;
#endif
}

// XOR-swizzled SMEM indexing for D=128 BF16 (0 bank conflicts!)
__device__ __forceinline__ int swz128_chunk(int row, int chunk) {
    return (chunk ^ (row & 7)) << 3;
}

__device__ __forceinline__ int swz128_col4(int row, int col4) {
    return (((col4 >> 3) ^ (row & 7)) << 3) | (col4 & 4);
}

__device__ __forceinline__ void ldmatrix_x4_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(smem_addr));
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

__device__ __forceinline__ uint32_t pack_f2_bf162_u32(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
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

__device__ __forceinline__ uint32_t pack_f2_f162_satf_u32(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t h2_u32;
    asm("cvt.rn.satfinite.f16x2.f32 %0, %2, %1;\n" : "=r"(h2_u32) : "f"(a), "f"(b));
    return h2_u32;
#else
    const float c0 = fmaxf(-65504.0f, fminf(65504.0f, a));
    const float c1 = fmaxf(-65504.0f, fminf(65504.0f, b));
    const __half2 v = __floats2half2_rn(c0, c1);
    return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_satf_u32(uint32_t b2_u32) {
    const float f0 = __uint_as_float(b2_u32 << 16);
    const float f1 = __uint_as_float(b2_u32 & 0xFFFF0000u);
    return pack_f2_f162_satf_u32(f0, f1);
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8_satf_u4(uint4 b8) {
    uint4 out;
    out.x = bf16x2_to_f16x2_satf_u32(b8.x);
    out.y = bf16x2_to_f16x2_satf_u32(b8.y);
    out.z = bf16x2_to_f16x2_satf_u32(b8.z);
    out.w = bf16x2_to_f16x2_satf_u32(b8.w);
    return out;
}

// Binary search CSR `d_seq_cu_rows[0..n_seqs]` to locate sequence owning row `r`.
__device__ __forceinline__ int find_seq_for_row(const int32_t* __restrict__ d_seq_cu_rows, int n_seqs, int r) {
    int lo = 0;
    int hi = n_seqs - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (__ldg(d_seq_cu_rows + mid) <= r) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// Exact Philox4x32-10 RNG matching solo `dense_hybrid_gemm_kernels.cu`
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

__device__ __forceinline__ uint32_t samp_f32_to_sortable(float v) {
    v += 0.0f; // canonicalize -0.0f -> +0.0f
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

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

} // namespace detail

// ============================================================================
// 1. Batched RoPE cos/sin Precomputation (`[n_rows, 64] float2`; skips `slot < 0`)
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dense_batch_precompute_rope_kernel(
    const int32_t* __restrict__ d_row_pos,
    const int32_t* __restrict__ d_row_to_slot,
    float2*        __restrict__ d_rope_cos_sin,
    int n_rows, float rope_theta
) {
    const int local_r = static_cast<int>(threadIdx.x) >> 6; // 0..3
    const int pair_i  = static_cast<int>(threadIdx.x) & 63; // 0..63
    const int r       = static_cast<int>(blockIdx.x) * 4 + local_r;
    if (r >= n_rows) return;

    if (d_row_to_slot != nullptr && __ldg(d_row_to_slot + r) < 0) {
        d_rope_cos_sin[static_cast<size_t>(r) * 64 + pair_i] = make_float2(1.0f, 0.0f);
        return;
    }

    const int pos = __ldg(d_row_pos + r);
    float c, s;
    detail::rope_neox_pair_fp64(pos, pair_i, rope_theta, c, s);
    d_rope_cos_sin[static_cast<size_t>(r) * 64 + pair_i] = make_float2(c, s);
}

inline void launch_dense_batch_precompute_rope(
    const int32_t* d_row_pos,
    const int32_t* d_row_to_slot,
    float2*        d_rope_cos_sin,
    int n_rows, float rope_theta,
    cudaStream_t stream = nullptr
) {
    if (n_rows <= 0 || d_row_pos == nullptr || d_rope_cos_sin == nullptr) return;
    const int grid_x = (n_rows + 3) / 4;
    dense_batch_precompute_rope_kernel<<<dim3(grid_x), dim3(256), 0, stream>>>(
        d_row_pos, d_row_to_slot, d_rope_cos_sin, n_rows, rope_theta);
}

// ============================================================================
// Shared Deterministic Ascending Split-KV Reduce + Optional H128 Inverse + Gate
// (Used by both `launch_dense_batch_swa_decode` and `launch_dense_batch_global_decode`!)
// ============================================================================
template <bool INVERSE_H128>
static __global__ __launch_bounds__(128, 6)
void dense_batch_reduce_gate_kernel(
    const float*         __restrict__ part_m,        // [n_rows, Hq, S_SPLITS]
    const float*         __restrict__ part_l,        // [n_rows, Hq, S_SPLITS]
    const float*         __restrict__ part_o,        // [n_rows, Hq, S_SPLITS, 128]
    const __nv_bfloat16* __restrict__ Gate_src,      // optional [n_rows, gate_row_stride]
    __nv_bfloat16*       __restrict__ Out,           // [n_rows, Hq, 128]
    const int32_t*       __restrict__ d_row_to_slot, // [n_rows] (-1 -> zero row!)
    int n_rows, int Hq, int S_SPLITS,
    int gate_row_stride, int gate_col_offset
) {
    constexpr int D = kDenseBatchHeadDim;
    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31; // 0..31 (4 dims/lane)
    const int hq   = static_cast<int>(blockIdx.x) * 4 + warp;
    const int r    = static_cast<int>(blockIdx.y);
    if (hq >= Hq || r >= n_rows) return;

    const int d0 = lane * 4;
    if (d_row_to_slot != nullptr && __ldg(d_row_to_slot + r) < 0) {
        *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(r) * Hq + hq) * D + d0) = make_uint2(0u, 0u);
        return;
    }

    const size_t base_ml = (static_cast<size_t>(r) * Hq + hq) * S_SPLITS;
    const size_t base_o  = base_ml * D + d0;

    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float o[4]  = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int s = 0; s < S_SPLITS; ++s) {
        const float ls = part_l[base_ml + s];
        if (ls <= 0.0f) continue;
        const float ms = part_m[base_ml + s];
        const float4 ov = *reinterpret_cast<const float4*>(part_o + base_o + static_cast<size_t>(s) * D);

        const float m_new = fmaxf(m_tot, ms);
        const float alpha = (l_tot > 0.0f) ? __expf(m_tot - m_new) : 0.0f;
        const float beta  = __expf(ms - m_new);
        o[0] = fmaf(beta, ov.x, o[0] * alpha);
        o[1] = fmaf(beta, ov.y, o[1] * alpha);
        o[2] = fmaf(beta, ov.z, o[2] * alpha);
        o[3] = fmaf(beta, ov.w, o[3] * alpha);
        l_tot = l_tot * alpha + ls * beta;
        m_tot = m_new;
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o[i] *= inv_l;

    if constexpr (INVERSE_H128) {
        detail::wht128_warp_4(o, lane);
    }

    if (Gate_src != nullptr) {
        const uint2 graw = *reinterpret_cast<const uint2*>(
            Gate_src + static_cast<size_t>(r) * gate_row_stride + gate_col_offset +
            static_cast<size_t>(hq) * D + d0);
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
    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(r) * Hq + hq) * D + d0) = out_raw;
}

// ============================================================================
// 2 & 3 Helper: Batched SWA QK-Norm + NeoX RoPE Prep
//   - `DIRECT_RING == true`:  writes K, V directly into `swa_slab(slot, swa_layer_idx)` (decode!)
//   - `DIRECT_RING == false`: writes K, V to linear `K_chunk`/`V_chunk` (Lock #4 varlen!)
//   - Skips `d_row_to_slot[r] < 0` cleanly (zero OOB / zero slot writes).
// ============================================================================
template <bool DIRECT_RING>
static __global__ __launch_bounds__(128, 4)
void dense_batch_swa_prep_kernel(
    const __nv_bfloat16* __restrict__ QKV_G,          // [n_rows, row_stride]
    __nv_bfloat16*       __restrict__ Q_scratch,      // [n_rows, Hq, 128]
    __nv_bfloat16*       __restrict__ K_chunk,        // [n_rows, Hkv, 128] (if !DIRECT_RING)
    __nv_bfloat16*       __restrict__ V_chunk,        // [n_rows, Hkv, 128] (if !DIRECT_RING)
    DenseBatchSwaSlabDesc             swa_slab,       // used iff DIRECT_RING
    int                               swa_layer_idx,
    const int32_t*       __restrict__ d_row_to_slot,  // [n_rows]
    const int32_t*       __restrict__ d_row_pos,      // [n_rows]
    const float2*        __restrict__ d_rope_cos_sin, // optional [n_rows, 64] float2(cos, sin)
    int n_rows, int Hq, int Hkv, int row_stride,
    float rope_theta, float eps
) {
    constexpr int D = kDenseBatchHeadDim;
    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31; // 0..31 (4 dims/lane)
    const int h    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int r    = static_cast<int>(blockIdx.y);
    if (r >= n_rows || h >= Hq + Hkv) return;

    const int32_t slot = (d_row_to_slot != nullptr) ? __ldg(d_row_to_slot + r) : 0;
    if (slot < 0) return;

    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane * 4;
    const size_t row_off = static_cast<size_t>(r) * row_stride;

    const __nv_bfloat16* src = is_q
        ? (QKV_G + row_off + static_cast<size_t>(h_idx) * D + d0)
        : (QKV_G + row_off + C_q + static_cast<size_t>(h_idx) * D + d0);

    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);

    float v[4] = {f0.x, f0.y, f1.x, f1.y};
    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv_rms;

    const bool is_lo     = (lane < 16);
    const int  pair_base = (lane & 15) * 4;
    float rs[4], rc[4];
    if (d_rope_cos_sin != nullptr) {
        const float2* rrow = d_rope_cos_sin + static_cast<size_t>(r) * 64 + pair_base;
        const float4 cs01  = __ldg(reinterpret_cast<const float4*>(rrow));
        const float4 cs23  = __ldg(reinterpret_cast<const float4*>(rrow + 2));
        rc[0] = cs01.x; rs[0] = cs01.y;
        rc[1] = cs01.z; rs[1] = cs01.w;
        rc[2] = cs23.x; rs[2] = cs23.y;
        rc[3] = cs23.z; rs[3] = cs23.w;
    } else {
        const int pos = __ldg(d_row_pos + r);
        detail::rope_neox_sincos_fp64_4(pos, pair_base, rope_theta, rs, rc);
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float partner = __shfl_xor_sync(0xffffffffu, v[k], 16);
        const float x0 = is_lo ? v[k]    : partner;
        const float x1 = is_lo ? partner : v[k];
        v[k] = is_lo ? fmaf(x0, rc[k], -x1 * rs[k]) : fmaf(x1, rc[k], x0 * rs[k]);
    }

    uint2 out_raw;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob[0] = __floats2bfloat162_rn(v[0], v[1]);
    ob[1] = __floats2bfloat162_rn(v[2], v[3]);

    if (is_q) {
        *reinterpret_cast<uint2*>(Q_scratch + (static_cast<size_t>(r) * Hq + h_idx) * D + d0) = out_raw;
    } else {
        const uint2 v_raw = *reinterpret_cast<const uint2*>(
            QKV_G + row_off + C_q + C_kv + static_cast<size_t>(h_idx) * D + d0);
        if constexpr (DIRECT_RING) {
            const int rcap = (swa_slab.ring_cap > 0) ? swa_slab.ring_cap : swa_slab.swa_window;
            const int pos  = __ldg(d_row_pos + r);
            const int ring_idx = detail::swa_ring_slot(pos, rcap);
            __nv_bfloat16* K_ring = swa_slab.k_ring_ptr(slot, swa_layer_idx);
            __nv_bfloat16* V_ring = swa_slab.v_ring_ptr(slot, swa_layer_idx);
            const size_t dst_off  = (static_cast<size_t>(h_idx) * rcap + ring_idx) * D + d0;
            *reinterpret_cast<uint2*>(K_ring + dst_off) = out_raw;
            *reinterpret_cast<uint2*>(V_ring + dst_off) = v_raw;
        } else {
            const size_t dst_off = (static_cast<size_t>(r) * Hkv + h_idx) * D + d0;
            *reinterpret_cast<uint2*>(K_chunk + dst_off) = out_raw;
            *reinterpret_cast<uint2*>(V_chunk + dst_off) = v_raw;
        }
    }
}

// ============================================================================
// 2. Batched Decode-Only SWA-2048 KV-Shared Split-KV FlashDecode (BF16 TC `m16n8k16`)
//    - 1 CTA holds <= 16 GQA heads -> 1.00x HBM read of `swa_slab(slot, swa_layer_idx)`!
//    - 4 warps/CTA split KV internally with ZERO `__syncthreads()` in the KV loop!
//    - Static SMEM: 37,376 B (`36.5 KiB <= 48 KiB`), 0 B spills/stack, 0 `[R+UR]` SASS.
//    - `S_IS_ONE == true`: direct `* sigmoid(Gate)` -> `Attn_out` (zero split scratch).
//    - `S_IS_ONE == false`: writes `part_m/l/o` for deterministic ascending reduce+gate.
// ============================================================================
template <bool S_IS_ONE>
static __global__ __launch_bounds__(128, 2)
void dense_batch_swa_decode_split_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [bucket_seqs, Hq, 128]
    const __nv_bfloat16* __restrict__ Gate_src,      // optional [bucket_seqs, gate_row_stride] (if S_IS_ONE)
    DenseBatchSwaSlabDesc             swa_slab,
    int                               swa_layer_idx,
    __nv_bfloat16*       __restrict__ Attn_out,      // [bucket_seqs, Hq, 128] (if S_IS_ONE)
    float*               __restrict__ part_m,        // [bucket_seqs, Hq, S_SPLITS] (if !S_IS_ONE)
    float*               __restrict__ part_l,        // [bucket_seqs, Hq, S_SPLITS]
    float*               __restrict__ part_o,        // [bucket_seqs, Hq, S_SPLITS, 128]
    const int32_t*       __restrict__ d_row_to_slot, // [bucket_seqs]
    const int32_t*       __restrict__ d_row_pos,     // [bucket_seqs]
    int bucket_seqs, int Hq, int Hkv, int S_SPLITS,
    int gate_row_stride, int gate_col_offset, float scale
) {
    constexpr int D      = kDenseBatchHeadDim;
    constexpr int kWarps = 4;
    constexpr int BKV_W  = 16;

    const int sp         = S_IS_ONE ? 0 : static_cast<int>(blockIdx.x);
    const int gqa        = Hq / Hkv;
    const int q_m16_grps = (gqa + 15) >> 4;
    const int hkv        = static_cast<int>(blockIdx.y) / q_m16_grps;
    const int q_grp      = static_cast<int>(blockIdx.y) - hkv * q_m16_grps;
    const int r          = static_cast<int>(blockIdx.z);
    if (r >= bucket_seqs || hkv >= Hkv || sp >= S_SPLITS) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wp   = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int t4   = lane & 3;                      // 0..3
    const int d0   = lane * 4;

    const int32_t slot = (d_row_to_slot != nullptr) ? __ldg(d_row_to_slot + r) : 0;
    if (slot < 0) {
        if constexpr (S_IS_ONE) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int local_q = q_grp * 16 + wp * 4 + rr;
                if (local_q < gqa) {
                    const int hq = hkv * gqa + local_q;
                    *reinterpret_cast<uint2*>(Attn_out + (static_cast<size_t>(r) * Hq + hq) * D + d0) = make_uint2(0u, 0u);
                }
            }
        }
        return;
    }

    const int swa_window = swa_slab.swa_window;
    const int rcap       = (swa_slab.ring_cap > 0) ? swa_slab.ring_cap : swa_window;
    const int pos        = __ldg(d_row_pos + r);
    const int kv_beg     = max(0, pos - (swa_window - 1));
    const int kv_len     = (pos >= 0) ? (pos - kv_beg + 1) : 0;

    int sp_beg = 0;
    int sp_end = kv_len;
    if constexpr (!S_IS_ONE) {
        const int eff_sp = max(1, min(S_SPLITS, (kv_len + 63) >> 6));
        if (sp >= eff_sp || kv_len <= 0) {
            if (tid < 16) {
                const int local_q = q_grp * 16 + tid;
                if (local_q < gqa) {
                    const int hq = hkv * gqa + local_q;
                    part_l[(static_cast<size_t>(r) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                }
            }
            return;
        }
        const int chunk = (kv_len + eff_sp - 1) / eff_sp;
        sp_beg = sp * chunk;
        sp_end = min(sp_beg + chunk, kv_len);
        if (sp_beg >= sp_end) {
            if (tid < 16) {
                const int local_q = q_grp * 16 + tid;
                if (local_q < gqa) {
                    const int hq = hkv * gqa + local_q;
                    part_l[(static_cast<size_t>(r) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                }
            }
            return;
        }
    } else {
        if (kv_len <= 0) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int local_q = q_grp * 16 + wp * 4 + rr;
                if (local_q < gqa) {
                    const int hq = hkv * gqa + local_q;
                    *reinterpret_cast<uint2*>(Attn_out + (static_cast<size_t>(r) * Hq + hq) * D + d0) = make_uint2(0u, 0u);
                }
            }
            return;
        }
    }

    __shared__ alignas(16) __nv_bfloat16 sh_q[16][D]; // 4,096 B
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[kWarps][BKV_W][D]; // 16,384 B
            alignas(16) __nv_bfloat16 v[kWarps][BKV_W][D]; // 16,384 B
        } kv;
        alignas(16) float red_o[kWarps][16][D];            // 32,768 B (aliased!)
    } sh;
    __shared__ float sh_m[kWarps][16];
    __shared__ float sh_l[kWarps][16];

    // 1. Cooperatively stage up to 16 Q-heads into XOR-swizzled `sh_q[16][128]`
    {
        const int c8 = tid & 15;
        const int r0 = tid >> 4;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int row_q   = r0 + p * 8;
            const int local_q = q_grp * 16 + row_q;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (local_q < gqa) {
                const int hq = hkv * gqa + local_q;
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(r) * Hq + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_q[row_q][detail::swz128_chunk(row_q, c8)]) = qv;
        }
    }
    __syncthreads();

    const __nv_bfloat16* K_ring = swa_slab.k_ring_ptr(slot, swa_layer_idx);
    const __nv_bfloat16* V_ring = swa_slab.v_ring_ptr(slot, swa_layer_idx);

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int ld_c8   = lane & 15;
    const int ld_r_hi = lane >> 4;
    const int rq      = lane & 15;
    const int cq_half = lane >> 4;
    const int rk      = lane & 7;
    const int ck_half = (lane >> 3) & 1;
    const int rv      = lane & 15;

    // 2. Decoupled 4-warp KV loop (ZERO `__syncthreads()` inside!)
    for (int tile_off = sp_beg + wp * BKV_W; tile_off < sp_end; tile_off += kWarps * BKV_W) {
        const int tile_n = min(BKV_W, sp_end - tile_off);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int tk = p * 2 + ld_r_hi;
            uint4 kv_val = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv_val = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tile_n) {
                const int kv_pos   = kv_beg + tile_off + tk;
                const int ring_idx = detail::swa_ring_slot(kv_pos, rcap);
                const size_t off   = (static_cast<size_t>(hkv) * rcap + ring_idx) * D + ld_c8 * 8;
                kv_val = __ldg(reinterpret_cast<const uint4*>(K_ring + off));
                vv_val = __ldg(reinterpret_cast<const uint4*>(V_ring + off));
            }
            const int swz_c = detail::swz128_chunk(tk, ld_c8);
            *reinterpret_cast<uint4*>(&sh.kv.k[wp][tk][swz_c]) = kv_val;
            *reinterpret_cast<uint4*>(&sh.kv.v[wp][tk][swz_c]) = vv_val;
        }
        __syncwarp();

        // S[16, 16] = Q[16, 128] @ K[16, 128]^T
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[rq][detail::swz128_chunk(rq, kd * 2 + cq_half)]));
            detail::ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

            uint32_t b0, b1;
            const uint32_t ak0 = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.k[wp][rk][detail::swz128_chunk(rk, kd * 2 + ck_half)]));
            detail::ldmatrix_x2_bf16(b0, b1, ak0);
            detail::mma_m16n8k16_bf16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);

            const uint32_t ak1 = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.k[wp][8 + rk][detail::swz128_chunk(8 + rk, kd * 2 + ck_half)]));
            detail::ldmatrix_x2_bf16(b0, b1, ak1);
            detail::mma_m16n8k16_bf16(s10, s11, s12, s13, a0, a1, a2, a3, b0, b1);
        }

        const int k0 = t4 * 2;
        const int k1 = k0 + 1;
        const int k2 = 8 + k0;
        const int k3 = 8 + k1;
        s00 = (k0 < tile_n) ? (s00 * scale) : -1e30f;
        s01 = (k1 < tile_n) ? (s01 * scale) : -1e30f;
        s10 = (k2 < tile_n) ? (s10 * scale) : -1e30f;
        s11 = (k3 < tile_n) ? (s11 * scale) : -1e30f;
        s02 = (k0 < tile_n) ? (s02 * scale) : -1e30f;
        s03 = (k1 < tile_n) ? (s03 * scale) : -1e30f;
        s12 = (k2 < tile_n) ? (s12 * scale) : -1e30f;
        s13 = (k3 < tile_n) ? (s13 * scale) : -1e30f;

        float mt_lo = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));

        float mt_hi = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const float mn_lo = fmaxf(m_lo, mt_lo);
        const float al_lo = (l_lo > 0.0f) ? __expf(m_lo - mn_lo) : 0.0f;
        const float mn_hi = fmaxf(m_hi, mt_hi);
        const float al_hi = (l_hi > 0.0f) ? __expf(m_hi - mn_hi) : 0.0f;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o[dt][0] *= al_lo; o[dt][1] *= al_lo;
            o[dt][2] *= al_hi; o[dt][3] *= al_hi;
        }

        const float p00 = (k0 < tile_n) ? __expf(s00 - mn_lo) : 0.0f;
        const float p01 = (k1 < tile_n) ? __expf(s01 - mn_lo) : 0.0f;
        const float p10 = (k2 < tile_n) ? __expf(s10 - mn_lo) : 0.0f;
        const float p11 = (k3 < tile_n) ? __expf(s11 - mn_lo) : 0.0f;
        float ps_lo = (p00 + p01) + (p10 + p11);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        l_lo = l_lo * al_lo + ps_lo;
        m_lo = mn_lo;

        const float p02 = (k0 < tile_n) ? __expf(s02 - mn_hi) : 0.0f;
        const float p03 = (k1 < tile_n) ? __expf(s03 - mn_hi) : 0.0f;
        const float p12 = (k2 < tile_n) ? __expf(s12 - mn_hi) : 0.0f;
        const float p13 = (k3 < tile_n) ? __expf(s13 - mn_hi) : 0.0f;
        float ps_hi = (p02 + p03) + (p12 + p13);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        l_hi = l_hi * al_hi + ps_hi;
        m_hi = mn_hi;

        const uint32_t pa0 = detail::pack_f2_bf162_u32(p00, p01);
        const uint32_t pa1 = detail::pack_f2_bf162_u32(p02, p03);
        const uint32_t pa2 = detail::pack_f2_bf162_u32(p10, p11);
        const uint32_t pa3 = detail::pack_f2_bf162_u32(p12, p13);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t vb0, vb1;
            const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.v[wp][rv][detail::swz128_chunk(rv, dt)]));
            detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
            detail::mma_m16n8k16_bf16(
                o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncwarp();
    }

    // 3. Deterministic ascending-order 4-warp merge in aliased `sh.red_o`
    __syncthreads();
    if (t4 == 0) {
        sh_m[wp][g]     = m_lo;
        sh_l[wp][g]     = l_lo;
        sh_m[wp][g + 8] = m_hi;
        sh_l[wp][g + 8] = l_hi;
    }
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        sh.red_o[wp][g][dt * 8 + t4 * 2 + 0]     = o[dt][0];
        sh.red_o[wp][g][dt * 8 + t4 * 2 + 1]     = o[dt][1];
        sh.red_o[wp][g + 8][dt * 8 + t4 * 2 + 0] = o[dt][2];
        sh.red_o[wp][g + 8][dt * 8 + t4 * 2 + 1] = o[dt][3];
    }
    __syncthreads();

    // 4 warps each reduce 4 rows (32 lanes x 4 dims = 128 dims coalesced!)
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int row_q   = wp * 4 + rr;
        const int local_q = q_grp * 16 + row_q;
        if (local_q >= gqa) continue;
        const int hq = hkv * gqa + local_q;

        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sh_l[w][row_q] > 0.0f) gm = fmaxf(gm, sh_m[w][row_q]);
        }
        float gl = 0.0f;
        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float lw = sh_l[w][row_q];
            if (lw > 0.0f) {
                const float sc  = __expf(sh_m[w][row_q] - gm);
                const float4 fv = *reinterpret_cast<const float4*>(&sh.red_o[w][row_q][d0]);
                gl    = fmaf(lw, sc, gl);
                ov[0] = fmaf(fv.x, sc, ov[0]);
                ov[1] = fmaf(fv.y, sc, ov[1]);
                ov[2] = fmaf(fv.z, sc, ov[2]);
                ov[3] = fmaf(fv.w, sc, ov[3]);
            }
        }

        if constexpr (S_IS_ONE) {
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            ov[0] *= inv_l; ov[1] *= inv_l; ov[2] *= inv_l; ov[3] *= inv_l;
            if (Gate_src != nullptr) {
                const uint2 graw = *reinterpret_cast<const uint2*>(
                    Gate_src + static_cast<size_t>(r) * gate_row_stride + gate_col_offset +
                    static_cast<size_t>(hq) * D + d0);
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
            *reinterpret_cast<uint2*>(Attn_out + (static_cast<size_t>(r) * Hq + hq) * D + d0) = out_raw;
        } else {
            const size_t sp_idx = (static_cast<size_t>(r) * Hq + hq) * S_SPLITS + sp;
            if (lane == 0) {
                part_m[sp_idx] = gm;
                part_l[sp_idx] = gl;
            }
            *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
        }
    }
}

inline size_t dense_batch_swa_decode_scratch_bytes(int max_slots, int Hq, int max_splits) noexcept {
    if (max_slots <= 0 || Hq <= 0 || max_splits <= 0) return 0ULL;
    return detail::split_scratch_bytes_for_ts(
        static_cast<size_t>(max_slots) * static_cast<size_t>(max_splits), Hq);
}

inline void launch_dense_batch_swa_decode(
    const __nv_bfloat16*         QKV_G,
    __nv_bfloat16*               Q_scratch,
    const DenseBatchSwaSlabDesc& swa_slab,
    int                          swa_layer_idx,
    __nv_bfloat16*               Attn_out,
    float*                       part_m,
    float*                       part_l,
    float*                       part_o,
    const int32_t*               d_row_to_slot,
    const int32_t*               d_row_pos,
    int bucket_seqs, int Hq, int Hkv, bool has_gate,
    float rope_theta, float qk_scale_factor, float eps,
    int max_splits,
    const float2*                d_rope_cos_sin = nullptr,
    cudaStream_t                 stream         = nullptr
) {
    if (bucket_seqs <= 0 || Hq <= 0 || Hkv <= 0 || swa_slab.swa_window <= 0) return;
    constexpr int D = kDenseBatchHeadDim;
    const int C_q        = Hq * D;
    const int C_kv       = Hkv * D;
    const int row_stride = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
    const int gate_off   = C_q + 2 * C_kv;
    const __nv_bfloat16* gate_ptr = has_gate ? QKV_G : nullptr;
    const float scale    = qk_scale_factor / sqrtf(static_cast<float>(D));
    const int gqa        = Hq / Hkv;
    const int q_m16_grps = (gqa + 15) >> 4;
    const int prep_h_blks = (Hq + Hkv + 3) / 4;

    // Step 1: QK-Norm + NeoX RoPE + direct slot-ring write (skips slot < 0!)
    dense_batch_swa_prep_kernel<true><<<dim3(prep_h_blks, bucket_seqs), dim3(128), 0, stream>>>(
        QKV_G, Q_scratch, nullptr, nullptr, swa_slab, swa_layer_idx,
        d_row_to_slot, d_row_pos, d_rope_cos_sin,
        bucket_seqs, Hq, Hkv, row_stride, rope_theta, eps);

    // Step 2: Bucket-invariant Split-KV count S (depends ONLY on max_splits & swa_window -> 0-bit diff across buckets!)
    const int S = (part_m != nullptr && part_l != nullptr && part_o != nullptr &&
                   max_splits > 1 && swa_slab.swa_window > 64)
                      ? ((max_splits < 8) ? max_splits : 8)
                      : 1;

    if (S == 1) {
        dense_batch_swa_decode_split_kernel<true><<<dim3(1, Hkv * q_m16_grps, bucket_seqs), dim3(128), 0, stream>>>(
            Q_scratch, gate_ptr, swa_slab, swa_layer_idx, Attn_out,
            nullptr, nullptr, nullptr, d_row_to_slot, d_row_pos,
            bucket_seqs, Hq, Hkv, 1, row_stride, gate_off, scale);
    } else {
        dense_batch_swa_decode_split_kernel<false><<<dim3(S, Hkv * q_m16_grps, bucket_seqs), dim3(128), 0, stream>>>(
            Q_scratch, nullptr, swa_slab, swa_layer_idx, nullptr,
            part_m, part_l, part_o, d_row_to_slot, d_row_pos,
            bucket_seqs, Hq, Hkv, S, row_stride, gate_off, scale);
        dense_batch_reduce_gate_kernel<false><<<dim3((Hq + 3) / 4, bucket_seqs), dim3(128), 0, stream>>>(
            part_m, part_l, part_o, gate_ptr, Attn_out, d_row_to_slot,
            bucket_seqs, Hq, S, row_stride, gate_off);
    }
}

// ============================================================================
// 3. Batched Mixed / Varlen Sarathi SWA-2048 Attention (Lock #4 Safe!)
//    Step A: `dense_batch_swa_prep_kernel<false>` -> linear `K_chunk`/`V_chunk`
//    Step B: `dense_batch_swa_varlen_attn_kernel` -> causal per-seq attention over
//            pre-chunk `swa_slab(slot, swa_layer_idx)` + linear chunk KV
//    Step C: `dense_batch_swa_varlen_commit_kernel` -> commit trailing
//            `min(seq_len, min(swa_window, rcap))` tokens per seq into slot ring!
// ============================================================================
static __global__ __launch_bounds__(128, 2)
void dense_batch_swa_varlen_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,               // [n_rows, Hq, 128]
    const __nv_bfloat16* __restrict__ K_chunk,         // [n_rows, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_chunk,         // [n_rows, Hkv, 128]
    const __nv_bfloat16* __restrict__ Gate_src,        // optional [n_rows, gate_row_stride]
    DenseBatchSwaSlabDesc             swa_slab,
    int                               swa_layer_idx,
    __nv_bfloat16*       __restrict__ Attn_out,        // [n_rows, Hq, 128]
    const int32_t*       __restrict__ d_row_to_slot,   // [n_rows]
    const int32_t*       __restrict__ d_row_pos,       // [n_rows]
    const int32_t*       __restrict__ d_seq_slots,     // [n_seqs]
    const int32_t*       __restrict__ d_seq_cu_rows,   // [n_seqs + 1]
    const int32_t*       __restrict__ d_seq_start_pos, // [n_seqs]
    int n_rows, int n_seqs, int Hq, int Hkv,
    int gate_row_stride, int gate_col_offset, float scale
) {
    constexpr int D      = kDenseBatchHeadDim;
    constexpr int kWarps = 4;
    constexpr int BKV_W  = 16;

    const int r          = static_cast<int>(blockIdx.x);
    const int gqa        = Hq / Hkv;
    const int q_m16_grps = (gqa + 15) >> 4;
    const int hkv        = static_cast<int>(blockIdx.y) / q_m16_grps;
    const int q_grp      = static_cast<int>(blockIdx.y) - hkv * q_m16_grps;
    if (r >= n_rows || hkv >= Hkv) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int d0   = lane * 4;

    const int32_t row_slot = (d_row_to_slot != nullptr) ? __ldg(d_row_to_slot + r) : 0;
    const int s = (n_seqs > 0) ? detail::find_seq_for_row(d_seq_cu_rows, n_seqs, r) : -1;
    const int row_beg = (s >= 0) ? __ldg(d_seq_cu_rows + s) : 0;
    const int row_end = (s >= 0) ? __ldg(d_seq_cu_rows + s + 1) : 0;
    const int32_t slot = (s >= 0 && r >= row_beg && r < row_end)
                             ? ((d_seq_slots != nullptr) ? __ldg(d_seq_slots + s) : row_slot)
                             : -1;
    if (row_slot < 0 || slot < 0) {
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int local_q = q_grp * 16 + wp * 4 + rr;
            if (local_q < gqa) {
                const int hq = hkv * gqa + local_q;
                *reinterpret_cast<uint2*>(Attn_out + (static_cast<size_t>(r) * Hq + hq) * D + d0) = make_uint2(0u, 0u);
            }
        }
        return;
    }

    const int swa_window      = swa_slab.swa_window;
    const int rcap            = (swa_slab.ring_cap > 0) ? swa_slab.ring_cap : swa_window;
    const int chunk_start_pos = __ldg(d_seq_start_pos + s);
    const int pos             = __ldg(d_row_pos + r);
    const int kv_beg          = max(0, pos - (swa_window - 1));
    const int kv_len          = (pos >= 0) ? (pos - kv_beg + 1) : 0;

    if (kv_len <= 0) {
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int local_q = q_grp * 16 + wp * 4 + rr;
            if (local_q < gqa) {
                const int hq = hkv * gqa + local_q;
                *reinterpret_cast<uint2*>(Attn_out + (static_cast<size_t>(r) * Hq + hq) * D + d0) = make_uint2(0u, 0u);
            }
        }
        return;
    }

    __shared__ alignas(16) __nv_bfloat16 sh_q[16][D]; // 4,096 B
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[kWarps][BKV_W][D]; // 16,384 B
            alignas(16) __nv_bfloat16 v[kWarps][BKV_W][D]; // 16,384 B
        } kv;
        alignas(16) float red_o[kWarps][16][D];            // 32,768 B (aliased!)
    } sh;
    __shared__ float sh_m[kWarps][16];
    __shared__ float sh_l[kWarps][16];

    {
        const int c8 = tid & 15;
        const int r0 = tid >> 4;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int row_q   = r0 + p * 8;
            const int local_q = q_grp * 16 + row_q;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (local_q < gqa) {
                const int hq = hkv * gqa + local_q;
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(r) * Hq + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_q[row_q][detail::swz128_chunk(row_q, c8)]) = qv;
        }
    }
    __syncthreads();

    const __nv_bfloat16* K_ring = swa_slab.k_ring_ptr(slot, swa_layer_idx);
    const __nv_bfloat16* V_ring = swa_slab.v_ring_ptr(slot, swa_layer_idx);

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int ld_c8   = lane & 15;
    const int ld_r_hi = lane >> 4;
    const int rq      = lane & 15;
    const int cq_half = lane >> 4;
    const int rk      = lane & 7;
    const int ck_half = (lane >> 3) & 1;
    const int rv      = lane & 15;

    for (int tile_off = wp * BKV_W; tile_off < kv_len; tile_off += kWarps * BKV_W) {
        const int tile_n = min(BKV_W, kv_len - tile_off);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int tk = p * 2 + ld_r_hi;
            uint4 kv_val = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv_val = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tile_n) {
                const int kv_pos = kv_beg + tile_off + tk;
                if (kv_pos < chunk_start_pos) {
                    const int ring_idx = detail::swa_ring_slot(kv_pos, rcap);
                    const size_t off   = (static_cast<size_t>(hkv) * rcap + ring_idx) * D + ld_c8 * 8;
                    kv_val = __ldg(reinterpret_cast<const uint4*>(K_ring + off));
                    vv_val = __ldg(reinterpret_cast<const uint4*>(V_ring + off));
                } else {
                    const int c_row  = row_beg + (kv_pos - chunk_start_pos);
                    const size_t off = (static_cast<size_t>(c_row) * Hkv + hkv) * D + ld_c8 * 8;
                    kv_val = __ldg(reinterpret_cast<const uint4*>(K_chunk + off));
                    vv_val = __ldg(reinterpret_cast<const uint4*>(V_chunk + off));
                }
            }
            const int swz_c = detail::swz128_chunk(tk, ld_c8);
            *reinterpret_cast<uint4*>(&sh.kv.k[wp][tk][swz_c]) = kv_val;
            *reinterpret_cast<uint4*>(&sh.kv.v[wp][tk][swz_c]) = vv_val;
        }
        __syncwarp();

        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[rq][detail::swz128_chunk(rq, kd * 2 + cq_half)]));
            detail::ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

            uint32_t b0, b1;
            const uint32_t ak0 = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.k[wp][rk][detail::swz128_chunk(rk, kd * 2 + ck_half)]));
            detail::ldmatrix_x2_bf16(b0, b1, ak0);
            detail::mma_m16n8k16_bf16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);

            const uint32_t ak1 = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.k[wp][8 + rk][detail::swz128_chunk(8 + rk, kd * 2 + ck_half)]));
            detail::ldmatrix_x2_bf16(b0, b1, ak1);
            detail::mma_m16n8k16_bf16(s10, s11, s12, s13, a0, a1, a2, a3, b0, b1);
        }

        const int k0 = t4 * 2;
        const int k1 = k0 + 1;
        const int k2 = 8 + k0;
        const int k3 = 8 + k1;
        s00 = (k0 < tile_n) ? (s00 * scale) : -1e30f;
        s01 = (k1 < tile_n) ? (s01 * scale) : -1e30f;
        s10 = (k2 < tile_n) ? (s10 * scale) : -1e30f;
        s11 = (k3 < tile_n) ? (s11 * scale) : -1e30f;
        s02 = (k0 < tile_n) ? (s02 * scale) : -1e30f;
        s03 = (k1 < tile_n) ? (s03 * scale) : -1e30f;
        s12 = (k2 < tile_n) ? (s12 * scale) : -1e30f;
        s13 = (k3 < tile_n) ? (s13 * scale) : -1e30f;

        float mt_lo = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));

        float mt_hi = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const float mn_lo = fmaxf(m_lo, mt_lo);
        const float al_lo = (l_lo > 0.0f) ? __expf(m_lo - mn_lo) : 0.0f;
        const float mn_hi = fmaxf(m_hi, mt_hi);
        const float al_hi = (l_hi > 0.0f) ? __expf(m_hi - mn_hi) : 0.0f;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o[dt][0] *= al_lo; o[dt][1] *= al_lo;
            o[dt][2] *= al_hi; o[dt][3] *= al_hi;
        }

        const float p00 = (k0 < tile_n) ? __expf(s00 - mn_lo) : 0.0f;
        const float p01 = (k1 < tile_n) ? __expf(s01 - mn_lo) : 0.0f;
        const float p10 = (k2 < tile_n) ? __expf(s10 - mn_lo) : 0.0f;
        const float p11 = (k3 < tile_n) ? __expf(s11 - mn_lo) : 0.0f;
        float ps_lo = (p00 + p01) + (p10 + p11);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        l_lo = l_lo * al_lo + ps_lo;
        m_lo = mn_lo;

        const float p02 = (k0 < tile_n) ? __expf(s02 - mn_hi) : 0.0f;
        const float p03 = (k1 < tile_n) ? __expf(s03 - mn_hi) : 0.0f;
        const float p12 = (k2 < tile_n) ? __expf(s12 - mn_hi) : 0.0f;
        const float p13 = (k3 < tile_n) ? __expf(s13 - mn_hi) : 0.0f;
        float ps_hi = (p02 + p03) + (p12 + p13);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        l_hi = l_hi * al_hi + ps_hi;
        m_hi = mn_hi;

        const uint32_t pa0 = detail::pack_f2_bf162_u32(p00, p01);
        const uint32_t pa1 = detail::pack_f2_bf162_u32(p02, p03);
        const uint32_t pa2 = detail::pack_f2_bf162_u32(p10, p11);
        const uint32_t pa3 = detail::pack_f2_bf162_u32(p12, p13);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t vb0, vb1;
            const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.v[wp][rv][detail::swz128_chunk(rv, dt)]));
            detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
            detail::mma_m16n8k16_bf16(
                o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncwarp();
    }

    __syncthreads();
    if (t4 == 0) {
        sh_m[wp][g]     = m_lo;
        sh_l[wp][g]     = l_lo;
        sh_m[wp][g + 8] = m_hi;
        sh_l[wp][g + 8] = l_hi;
    }
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        sh.red_o[wp][g][dt * 8 + t4 * 2 + 0]     = o[dt][0];
        sh.red_o[wp][g][dt * 8 + t4 * 2 + 1]     = o[dt][1];
        sh.red_o[wp][g + 8][dt * 8 + t4 * 2 + 0] = o[dt][2];
        sh.red_o[wp][g + 8][dt * 8 + t4 * 2 + 1] = o[dt][3];
    }
    __syncthreads();

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int row_q   = wp * 4 + rr;
        const int local_q = q_grp * 16 + row_q;
        if (local_q >= gqa) continue;
        const int hq = hkv * gqa + local_q;

        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sh_l[w][row_q] > 0.0f) gm = fmaxf(gm, sh_m[w][row_q]);
        }
        float gl = 0.0f;
        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float lw = sh_l[w][row_q];
            if (lw > 0.0f) {
                const float sc  = __expf(sh_m[w][row_q] - gm);
                const float4 fv = *reinterpret_cast<const float4*>(&sh.red_o[w][row_q][d0]);
                gl    = fmaf(lw, sc, gl);
                ov[0] = fmaf(fv.x, sc, ov[0]);
                ov[1] = fmaf(fv.y, sc, ov[1]);
                ov[2] = fmaf(fv.z, sc, ov[2]);
                ov[3] = fmaf(fv.w, sc, ov[3]);
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ov[0] *= inv_l; ov[1] *= inv_l; ov[2] *= inv_l; ov[3] *= inv_l;
        if (Gate_src != nullptr) {
            const uint2 graw = *reinterpret_cast<const uint2*>(
                Gate_src + static_cast<size_t>(r) * gate_row_stride + gate_col_offset +
                static_cast<size_t>(hq) * D + d0);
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
        *reinterpret_cast<uint2*>(Attn_out + (static_cast<size_t>(r) * Hq + hq) * D + d0) = out_raw;
    }
}

// Lock #4 Step C: Commit trailing `min(seq_len, min(swa_window, rcap))` tokens per sequence into slot ring
static __global__ __launch_bounds__(128, 8)
void dense_batch_swa_varlen_commit_kernel(
    const __nv_bfloat16* __restrict__ K_chunk,       // [n_rows, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_chunk,       // [n_rows, Hkv, 128]
    DenseBatchSwaSlabDesc             swa_slab,
    int                               swa_layer_idx,
    const int32_t*       __restrict__ d_row_to_slot, // [n_rows]
    const int32_t*       __restrict__ d_row_pos,     // [n_rows]
    const int32_t*       __restrict__ d_seq_slots,   // [n_seqs]
    const int32_t*       __restrict__ d_seq_cu_rows, // [n_seqs + 1]
    int n_rows, int n_seqs, int Hkv
) {
    constexpr int D = kDenseBatchHeadDim;
    const int pair_idx = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 4);
    const int lane16   = static_cast<int>(threadIdx.x) & 15;
    if (pair_idx >= n_rows * Hkv) return;

    const int r   = pair_idx / Hkv;
    const int hkv = pair_idx - r * Hkv;

    if (d_row_to_slot != nullptr && __ldg(d_row_to_slot + r) < 0) return;
    if (n_seqs <= 0) return;

    const int s       = detail::find_seq_for_row(d_seq_cu_rows, n_seqs, r);
    const int row_beg = __ldg(d_seq_cu_rows + s);
    const int row_end = __ldg(d_seq_cu_rows + s + 1);
    if (r < row_beg || r >= row_end) return;

    const int32_t slot = (d_seq_slots != nullptr) ? __ldg(d_seq_slots + s) : 0;
    if (slot < 0) return;

    const int rcap     = (swa_slab.ring_cap > 0) ? swa_slab.ring_cap : swa_slab.swa_window;
    const int max_keep = (swa_slab.swa_window < rcap) ? swa_slab.swa_window : rcap;
    if (r < row_end - max_keep) return; // Only commit trailing tokens (zero write-write race!)

    const int pos      = __ldg(d_row_pos + r);
    const int ring_idx = detail::swa_ring_slot(pos, rcap);
    __nv_bfloat16* K_ring = swa_slab.k_ring_ptr(slot, swa_layer_idx);
    __nv_bfloat16* V_ring = swa_slab.v_ring_ptr(slot, swa_layer_idx);

    const size_t src_off = (static_cast<size_t>(r) * Hkv + hkv) * D + lane16 * 8;
    const size_t dst_off = (static_cast<size_t>(hkv) * rcap + ring_idx) * D + lane16 * 8;
    *reinterpret_cast<uint4*>(K_ring + dst_off) = *reinterpret_cast<const uint4*>(K_chunk + src_off);
    *reinterpret_cast<uint4*>(V_ring + dst_off) = *reinterpret_cast<const uint4*>(V_chunk + src_off);
}

inline void launch_dense_batch_swa_varlen(
    const __nv_bfloat16*         QKV_G,
    __nv_bfloat16*               Q_scratch,
    __nv_bfloat16*               K_chunk,
    __nv_bfloat16*               V_chunk,
    const DenseBatchSwaSlabDesc& swa_slab,
    int                          swa_layer_idx,
    __nv_bfloat16*               Attn_out,
    const int32_t*               d_row_to_slot,
    const int32_t*               d_row_pos,
    const int32_t*               d_seq_slots,
    const int32_t*               d_seq_cu_rows,
    const int32_t*               d_seq_start_pos,
    int n_rows, int n_seqs, int Hq, int Hkv, bool has_gate,
    float rope_theta, float qk_scale_factor, float eps,
    const float2*                d_rope_cos_sin = nullptr,
    cudaStream_t                 stream         = nullptr
) {
    if (n_rows <= 0 || n_seqs <= 0 || Hq <= 0 || Hkv <= 0 || swa_slab.swa_window <= 0) return;
    constexpr int D = kDenseBatchHeadDim;
    const int C_q        = Hq * D;
    const int C_kv       = Hkv * D;
    const int row_stride = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
    const int gate_off   = C_q + 2 * C_kv;
    const __nv_bfloat16* gate_ptr = has_gate ? QKV_G : nullptr;
    const float scale    = qk_scale_factor / sqrtf(static_cast<float>(D));
    const int gqa        = Hq / Hkv;
    const int q_m16_grps = (gqa + 15) >> 4;
    const int prep_h_blks = (Hq + Hkv + 3) / 4;

    // Step A: QK-Norm + NeoX RoPE -> linear K_chunk/V_chunk (ZERO ring mutation!)
    dense_batch_swa_prep_kernel<false><<<dim3(prep_h_blks, n_rows), dim3(128), 0, stream>>>(
        QKV_G, Q_scratch, K_chunk, V_chunk, swa_slab, swa_layer_idx,
        d_row_to_slot, d_row_pos, d_rope_cos_sin,
        n_rows, Hq, Hkv, row_stride, rope_theta, eps);

    // Step B: Per-row causal SWA attention over pre-chunk slot ring + linear K_chunk/V_chunk
    dense_batch_swa_varlen_attn_kernel<<<dim3(n_rows, Hkv * q_m16_grps), dim3(128), 0, stream>>>(
        Q_scratch, K_chunk, V_chunk, gate_ptr, swa_slab, swa_layer_idx, Attn_out,
        d_row_to_slot, d_row_pos, d_seq_slots, d_seq_cu_rows, d_seq_start_pos,
        n_rows, n_seqs, Hq, Hkv, row_stride, gate_off, scale);

    // Step C: Lock #4 post-attention ring commit of trailing tokens per sequence
    dense_batch_swa_varlen_commit_kernel<<<dim3((n_rows * Hkv + 7) / 8), dim3(128), 0, stream>>>(
        K_chunk, V_chunk, swa_slab, swa_layer_idx,
        d_row_to_slot, d_row_pos, d_seq_slots, d_seq_cu_rows,
        n_rows, n_seqs, Hkv);
}

// ============================================================================
// 4. Batched Global NoPE QK-Norm + Multi-Slot `DenseBatchGlobalKvDesc` Scatter
//    Exact byte/quant format parity with solo `dense_attn_prep_global_nope_kernel`
//    across ALL 4 KV modes (`BF16`, `K8V8`, `K4V4`, `NVFP4`); skips `slot < 0`!
// ============================================================================
template <int KV_MODE>
static __global__ __launch_bounds__(128, 4)
void dense_batch_global_prep_scatter_kernel(
    const __nv_bfloat16* __restrict__ QKV_G,         // [n_rows, row_stride]
    __nv_bfloat16*       __restrict__ Q_scratch,     // [n_rows, Hq, 128]
    DenseBatchGlobalKvDesc            kv_desc,
    int                               global_layer_idx,
    const int32_t*       __restrict__ d_row_to_slot, // [n_rows]
    const int32_t*       __restrict__ d_row_pos,     // [n_rows]
    int n_rows, int Hq, int Hkv, int row_stride, float eps
) {
    constexpr int D = kDenseBatchHeadDim;
    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31; // 0..31 (4 consecutive dims/lane)
    const int r    = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y) * 4 + warp;
    if (r >= n_rows || h >= Hq + Hkv) return;

    const int32_t slot = (d_row_to_slot != nullptr) ? __ldg(d_row_to_slot + r) : 0;
    if (slot < 0) return;

    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane * 4;
    const size_t row_off = static_cast<size_t>(r) * row_stride;

    const __nv_bfloat16* src = is_q
        ? (QKV_G + row_off + static_cast<size_t>(h_idx) * D + d0)
        : (QKV_G + row_off + C_q + static_cast<size_t>(h_idx) * D + d0);

    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);

    float v[4] = {f0.x, f0.y, f1.x, f1.y};
    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv_rms;

    if (is_q) {
        uint2 out_raw;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        ob[0] = __floats2bfloat162_rn(v[0], v[1]);
        ob[1] = __floats2bfloat162_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(Q_scratch + (static_cast<size_t>(r) * Hq + h_idx) * D + d0) = out_raw;
        return;
    }

    const int pos          = __ldg(d_row_pos + r);
    const int32_t phys_pg  = kv_desc.lookup_page(slot, pos >> 9);
    if (phys_pg < 0 || kv_desc.pool_base == nullptr) return;
    const int tok_in_page  = pos & 511;

    uint8_t* sub0 = kv_desc.page_sub_ptr(phys_pg, global_layer_idx, 0);
    uint8_t* sub1 = kv_desc.page_sub_ptr(phys_pg, global_layer_idx, 1);

    const uint2 v_bf_raw = *reinterpret_cast<const uint2*>(
        QKV_G + row_off + C_q + C_kv + static_cast<size_t>(h_idx) * D + d0);

    if constexpr (KV_MODE == DENSE_KV_BF16) {
        uint2 k_bf_raw;
        auto* kb = reinterpret_cast<__nv_bfloat162*>(&k_bf_raw);
        kb[0] = __floats2bfloat162_rn(v[0], v[1]);
        kb[1] = __floats2bfloat162_rn(v[2], v[3]);
        const size_t kv_off = (static_cast<size_t>(h_idx) * 512 + tok_in_page) * D + d0;
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(sub0) + kv_off) = k_bf_raw;
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(sub1) + kv_off) = v_bf_raw;
    } else if constexpr (KV_MODE == DENSE_KV_K8V8) {
        const auto* vb   = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        float kamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float vamax = fmaxf(fmaxf(fabsf(vf0.x), fabsf(vf0.y)), fmaxf(fabsf(vf1.x), fabsf(vf1.y)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, o));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, o));
        }
        const float ksc     = fmaxf(kamax * (1.0f / 127.0f), 1e-12f);
        const float vsc     = fmaxf(vamax * (1.0f / 127.0f), 1e-12f);
        const float inv_ksc = 1.0f / ksc;
        const float inv_vsc = 1.0f / vsc;

        const int blk_in_page   = tok_in_page >> 2;
        const int tok_in_blk    = tok_in_page & 3;
        const size_t local_blk  = static_cast<size_t>(h_idx) * 128 + blk_in_page;
        uint32_t* blk_u32       = reinterpret_cast<uint32_t*>(sub0) + local_blk * 256;
        float*    sc_f32        = reinterpret_cast<float*>(sub1) + local_blk * 8;

        blk_u32[tok_in_blk * 32 + lane] = static_cast<uint32_t>(
            detail::pack4_s8_i32(v[0], v[1], v[2], v[3], inv_ksc));

        uint8_t* v_bytes = reinterpret_cast<uint8_t*>(blk_u32 + 128);
        const float vf_arr[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int8_t vq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf_arr[i] * inv_vsc))));
            v_bytes[(d0 + i) * 4 + tok_in_blk] = static_cast<uint8_t>(vq);
        }
        if (lane == 0) {
            sc_f32[tok_in_blk]     = ksc;
            sc_f32[4 + tok_in_blk] = vsc;
        }
    } else if constexpr (KV_MODE == DENSE_KV_K4V4) {
        const auto* vb   = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        float kf[4] = {v[0], v[1], v[2], v[3]};
        float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        detail::wht128_warp_4(kf, lane);
        detail::wht128_warp_4(vf, lane);

        const float ksc     = detail::compute_k4v4_scale_128_warp_4(kf);
        const float vsc     = detail::compute_k4v4_scale_128_warp_4(vf);
        const uint16_t kq16 = detail::pack4_s4_u16(kf, 1.0f / ksc);
        const uint16_t vq16 = detail::pack4_s4_u16(vf, 1.0f / vsc);

        const int blk_in_page  = tok_in_page >> 2;
        const int tok_in_blk   = tok_in_page & 3;
        const size_t local_blk = static_cast<size_t>(h_idx) * 128 + blk_in_page;
        uint16_t* blk_u16      = reinterpret_cast<uint16_t*>(reinterpret_cast<uint32_t*>(sub0) + local_blk * 128);
        float*    sc_f32       = reinterpret_cast<float*>(sub1) + local_blk * 8;

        blk_u16[tok_in_blk * 32 + lane]       = kq16;
        blk_u16[128 + tok_in_blk * 32 + lane] = vq16;
        if (lane == 0) {
            sc_f32[tok_in_blk]     = ksc;
            sc_f32[4 + tok_in_blk] = vsc;
        }
    } else if constexpr (KV_MODE == DENSE_KV_NVFP4) {
        const auto* vb   = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        const float kf[4] = {v[0], v[1], v[2], v[3]};
        const float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        float ksc_deq = 0.0f, vsc_deq = 0.0f;
        const uint8_t ksc_u8 = detail::compute_nvfp4_block16_scale_u8(kf, ksc_deq);
        const uint8_t vsc_u8 = detail::compute_nvfp4_block16_scale_u8(vf, vsc_deq);
        const uint16_t kq16  = detail::pack4_e2m1_u16(kf, ksc_deq);
        const uint16_t vq16  = detail::pack4_e2m1_u16(vf, vsc_deq);

        const int blk_in_page  = tok_in_page >> 2;
        const int tok_in_blk   = tok_in_page & 3;
        const size_t local_blk = static_cast<size_t>(h_idx) * 128 + blk_in_page;
        uint16_t* blk_u16      = reinterpret_cast<uint16_t*>(reinterpret_cast<uint32_t*>(sub0) + local_blk * 128);

        blk_u16[tok_in_blk * 32 + lane]       = kq16;
        blk_u16[128 + tok_in_blk * 32 + lane] = vq16;

        const uint32_t ksc_g = __shfl_sync(0xffffffffu, static_cast<uint32_t>(ksc_u8), (lane & 7) * 4);
        const uint32_t vsc_g = __shfl_sync(0xffffffffu, static_cast<uint32_t>(vsc_u8), (lane & 7) * 4);
        if (lane < 8) {
            uint8_t* sc_bytes = sub1 + local_blk * 64;
            sc_bytes[tok_in_blk * 8 + lane]      = static_cast<uint8_t>(ksc_g);
            sc_bytes[32 + tok_in_blk * 8 + lane] = static_cast<uint8_t>(vsc_g);
        }
    }
}

inline void launch_dense_batch_global_prep_scatter(
    const __nv_bfloat16*          QKV_G,
    __nv_bfloat16*                Q_scratch,
    const DenseBatchGlobalKvDesc& kv_desc,
    int                           global_layer_idx,
    const int32_t*                d_row_to_slot,
    const int32_t*                d_row_pos,
    int n_rows, int Hq, int Hkv, DenseKvMode kv_mode,
    bool has_gate, float eps,
    cudaStream_t stream = nullptr
) {
    if (n_rows <= 0 || Hq <= 0 || Hkv <= 0) return;
    constexpr int D = kDenseBatchHeadDim;
    const int C_q        = Hq * D;
    const int C_kv       = Hkv * D;
    const int row_stride = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
    const dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>((Hq + Hkv + 3) / 4));

    if (kv_mode == DENSE_KV_BF16) {
        dense_batch_global_prep_scatter_kernel<DENSE_KV_BF16><<<grid, dim3(128), 0, stream>>>(
            QKV_G, Q_scratch, kv_desc, global_layer_idx, d_row_to_slot, d_row_pos,
            n_rows, Hq, Hkv, row_stride, eps);
    } else if (kv_mode == DENSE_KV_K8V8) {
        dense_batch_global_prep_scatter_kernel<DENSE_KV_K8V8><<<grid, dim3(128), 0, stream>>>(
            QKV_G, Q_scratch, kv_desc, global_layer_idx, d_row_to_slot, d_row_pos,
            n_rows, Hq, Hkv, row_stride, eps);
    } else if (kv_mode == DENSE_KV_K4V4) {
        dense_batch_global_prep_scatter_kernel<DENSE_KV_K4V4><<<grid, dim3(128), 0, stream>>>(
            QKV_G, Q_scratch, kv_desc, global_layer_idx, d_row_to_slot, d_row_pos,
            n_rows, Hq, Hkv, row_stride, eps);
    } else {
        dense_batch_global_prep_scatter_kernel<DENSE_KV_NVFP4><<<grid, dim3(128), 0, stream>>>(
            QKV_G, Q_scratch, kv_desc, global_layer_idx, d_row_to_slot, d_row_pos,
            n_rows, Hq, Hkv, row_stride, eps);
    }
}

// ============================================================================
// 5 & 6. Batched Global NoPE KV-Shared Split-KV & Varlen Attention (`m16n8k16` BF16 TC)
//   - Supports ALL 4 KV modes: `BF16`, `K8V8`, `H128-K4V4`, `NVFP4` via `DenseBatchGlobalKvDesc`.
//   - 1 CTA holds <= 16 GQA heads -> 1.00x KV read from paged pool!
//   - 4 warps/CTA split 16-token (4-block) tiles independently (ZERO `__syncthreads()` in KV loop!).
//   - Static SMEM: 37,376 B (`36.5 KiB <= 48 KiB`), 0 B spills/stack, 0 `[R+UR]` SASS.
//   - `S_IS_ONE == true`:  used for `launch_dense_batch_global_varlen` and `S == 1` decode.
//   - `S_IS_ONE == false`: writes `part_m/l/o` into `m3_scratch` for deterministic ascending reduce+gate.
// ============================================================================
template <int KV_MODE, bool S_IS_ONE>
static __global__ __launch_bounds__(128, 2)
void dense_batch_global_attn_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [n_rows, Hq, 128]
    const __nv_bfloat16* __restrict__ Gate_src,      // optional [n_rows, gate_row_stride] (if S_IS_ONE)
    DenseBatchGlobalKvDesc            kv_desc,
    int                               global_layer_idx,
    __nv_bfloat16*       __restrict__ Attn_out,      // [n_rows, Hq, 128] (if S_IS_ONE)
    float*               __restrict__ part_m,        // [n_rows, Hq, S_SPLITS] (if !S_IS_ONE)
    float*               __restrict__ part_l,        // [n_rows, Hq, S_SPLITS]
    float*               __restrict__ part_o,        // [n_rows, Hq, S_SPLITS, 128]
    const int32_t*       __restrict__ d_row_to_slot, // [n_rows]
    const int32_t*       __restrict__ d_row_pos,     // [n_rows]
    int n_rows, int Hq, int Hkv, int S_SPLITS,
    int gate_row_stride, int gate_col_offset, float scale
) {
    constexpr int D      = kDenseBatchHeadDim;
    constexpr int kWarps = 4;
    constexpr int BKV_W  = 16; // 4 x 4-token blocks per warp

    const int sp         = S_IS_ONE ? 0 : static_cast<int>(blockIdx.x);
    const int gqa        = Hq / Hkv;
    const int q_m16_grps = (gqa + 15) >> 4;
    const int hkv        = static_cast<int>(blockIdx.y) / q_m16_grps;
    const int q_grp      = static_cast<int>(blockIdx.y) - hkv * q_m16_grps;
    const int r          = static_cast<int>(blockIdx.z);
    if (r >= n_rows || hkv >= Hkv || sp >= S_SPLITS) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int d0   = lane * 4;

    const int32_t slot = (d_row_to_slot != nullptr) ? __ldg(d_row_to_slot + r) : 0;
    if (slot < 0) {
        if constexpr (S_IS_ONE) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int local_q = q_grp * 16 + wp * 4 + rr;
                if (local_q < gqa) {
                    const int hq = hkv * gqa + local_q;
                    *reinterpret_cast<uint2*>(Attn_out + (static_cast<size_t>(r) * Hq + hq) * D + d0) = make_uint2(0u, 0u);
                }
            }
        }
        return;
    }

    const int pos        = __ldg(d_row_pos + r);
    const int causal_len = (pos >= 0) ? (pos + 1) : 0;
    const int total_blks = (causal_len + 3) >> 2;

    int blk_beg = 0;
    int blk_end = total_blks;
    if constexpr (!S_IS_ONE) {
        const int eff_sp = max(1, min(S_SPLITS, (total_blks + 15) >> 4));
        if (sp >= eff_sp || total_blks <= 0) {
            if (tid < 16) {
                const int local_q = q_grp * 16 + tid;
                if (local_q < gqa) {
                    const int hq = hkv * gqa + local_q;
                    part_l[(static_cast<size_t>(r) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                }
            }
            return;
        }
        const int b_chunk = (total_blks + eff_sp - 1) / eff_sp;
        blk_beg = sp * b_chunk;
        blk_end = min(blk_beg + b_chunk, total_blks);
        if (blk_beg >= blk_end) {
            if (tid < 16) {
                const int local_q = q_grp * 16 + tid;
                if (local_q < gqa) {
                    const int hq = hkv * gqa + local_q;
                    part_l[(static_cast<size_t>(r) * Hq + hq) * S_SPLITS + sp] = 0.0f;
                }
            }
            return;
        }
    } else {
        if (total_blks <= 0) {
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int local_q = q_grp * 16 + wp * 4 + rr;
                if (local_q < gqa) {
                    const int hq = hkv * gqa + local_q;
                    *reinterpret_cast<uint2*>(Attn_out + (static_cast<size_t>(r) * Hq + hq) * D + d0) = make_uint2(0u, 0u);
                }
            }
            return;
        }
    }

    // Quantized KV modes (K8V8/K4V4/NVFP4) use FP16 Tensor Core (`m16n8k16.f16`: 10-bit mantissa vs
    // BF16's 7-bit) so K8V8/K4V4 avoid BF16 double-rounding (~8x tighter parity vs solo INT8-TC) and
    // NVFP4 (E2M1 * E4M3FN) is 100% bit-exact in SMEM! Raw BF16 KV stays native BF16 TC.
    constexpr bool USE_FP16_TC = (KV_MODE != DENSE_KV_BF16);

    __shared__ alignas(16) uint16_t sh_q[16][D]; // 4,096 B (BF16 or FP16)
    __shared__ union {
        struct {
            alignas(16) uint16_t k[kWarps][BKV_W][D]; // 16,384 B
            alignas(16) uint16_t v[kWarps][BKV_W][D]; // 16,384 B
        } kv;
        alignas(16) float red_o[kWarps][16][D];       // 32,768 B (aliased!)
    } sh;
    __shared__ float sh_m[kWarps][16];
    __shared__ float sh_l[kWarps][16];

    // 1. Stage up to 16 Q-heads into XOR-swizzled `sh_q[16][128]` (applying H128 WHT if K4V4)
    if constexpr (KV_MODE == DENSE_KV_K4V4) {
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int row_q   = wp * 4 + rr;
            const int local_q = q_grp * 16 + row_q;
            uint2 q_out_raw = make_uint2(0u, 0u);
            if (local_q < gqa) {
                const int hq = hkv * gqa + local_q;
                const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                    Q + (static_cast<size_t>(r) * Hq + hq) * D + d0));
                const auto* qb   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                const float2 f0  = __bfloat1622float2(qb[0]);
                const float2 f1  = __bfloat1622float2(qb[1]);
                float qf[4] = {f0.x, f0.y, f1.x, f1.y};
                detail::wht128_warp_4(qf, lane);
                q_out_raw.x = detail::pack_f2_f162_satf_u32(qf[0], qf[1]);
                q_out_raw.y = detail::pack_f2_f162_satf_u32(qf[2], qf[3]);
            }
            *reinterpret_cast<uint2*>(&sh_q[row_q][detail::swz128_col4(row_q, d0)]) = q_out_raw;
        }
    } else {
        const int c8 = tid & 15;
        const int r0 = tid >> 4;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int row_q   = r0 + p * 8;
            const int local_q = q_grp * 16 + row_q;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (local_q < gqa) {
                const int hq = hkv * gqa + local_q;
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(r) * Hq + hq) * D + c8 * 8));
                if constexpr (USE_FP16_TC) {
                    qv = detail::bf16x8_to_f16x8_satf_u4(qv);
                }
            }
            *reinterpret_cast<uint4*>(&sh_q[row_q][detail::swz128_chunk(row_q, c8)]) = qv;
        }
    }
    __syncthreads();

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int rq      = lane & 15;
    const int cq_half = lane >> 4;
    const int rk      = lane & 7;
    const int ck_half = (lane >> 3) & 1;
    const int rv      = lane & 15;
    const int blk_g   = lane >> 2; // 0..7 for NVFP4 block-16 scales

    // 2. Decoupled 4-warp paged KV loop (4 x 4-tok blocks = 16 tokens/warp-tile, ZERO __syncthreads())
    for (int tile_blk0 = blk_beg + wp * 4; tile_blk0 < blk_end; tile_blk0 += kWarps * 4) {
        const int tile_kv0 = tile_blk0 << 2;
        const int kv_end_sp = min(blk_end << 2, causal_len);
        const int tile_n = min(BKV_W, kv_end_sp - tile_kv0);

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int bi  = tile_blk0 + b;
            const int tk0 = b * 4;
            const int32_t phys_pg = (bi < blk_end) ? kv_desc.lookup_page(slot, bi >> 7) : -1;
            const bool has_page   = (bi < blk_end && phys_pg >= 0 && kv_desc.pool_base != nullptr);
            if (has_page) {
                const int blk_in_page = bi & 127;
                const uint8_t* sub0   = kv_desc.page_sub_ptr(phys_pg, global_layer_idx, 0);
                const uint8_t* sub1   = kv_desc.page_sub_ptr(phys_pg, global_layer_idx, 1);

                if constexpr (KV_MODE == DENSE_KV_BF16) {
                    const int slot0 = blk_in_page << 2;
                    const __nv_bfloat16* k_p =
                        reinterpret_cast<const __nv_bfloat16*>(sub0) + (static_cast<size_t>(hkv) * 512 + slot0) * D + d0;
                    const __nv_bfloat16* v_p =
                        reinterpret_cast<const __nv_bfloat16*>(sub1) + (static_cast<size_t>(hkv) * 512 + slot0) * D + d0;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tk = tk0 + j;
                        uint2 kb = make_uint2(0u, 0u);
                        uint2 vb = make_uint2(0u, 0u);
                        if (tk < tile_n) {
                            kb = __ldg(reinterpret_cast<const uint2*>(k_p + static_cast<size_t>(j) * D));
                            vb = __ldg(reinterpret_cast<const uint2*>(v_p + static_cast<size_t>(j) * D));
                        }
                        const int swz4 = detail::swz128_col4(tk, d0);
                        *reinterpret_cast<uint2*>(&sh.kv.k[wp][tk][swz4]) = kb;
                        *reinterpret_cast<uint2*>(&sh.kv.v[wp][tk][swz4]) = vb;
                    }
                } else if constexpr (KV_MODE == DENSE_KV_K8V8) {
                    const size_t local_blk  = static_cast<size_t>(hkv) * 128 + blk_in_page;
                    const uint32_t* blk_u32 = reinterpret_cast<const uint32_t*>(sub0) + local_blk * 256;
                    const float*    sc_ptr  = reinterpret_cast<const float*>(sub1) + local_blk * 8;
                    const float4 ksc4       = __ldg(reinterpret_cast<const float4*>(sc_ptr));
                    const float4 vsc4       = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));
                    const float ksc[4]      = {ksc4.x, ksc4.y, ksc4.z, ksc4.w};
                    const float vsc[4]      = {vsc4.x, vsc4.y, vsc4.z, vsc4.w};
                    const uint4 vu          = __ldg(reinterpret_cast<const uint4*>(blk_u32 + 128 + lane * 4));
                    const uint32_t vw[4]    = {vu.x, vu.y, vu.z, vu.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tk = tk0 + j;
                        uint2 kb = make_uint2(0u, 0u);
                        uint2 vb = make_uint2(0u, 0u);
                        if (tk < tile_n) {
                            const uint32_t kpack = __ldg(blk_u32 + j * 32 + lane);
                            const float ks = ksc[j];
                            kb.x = detail::pack_f2_f162_satf_u32(
                                static_cast<float>(static_cast<int8_t>(kpack & 0xFFu)) * ks,
                                static_cast<float>(static_cast<int8_t>((kpack >> 8) & 0xFFu)) * ks);
                            kb.y = detail::pack_f2_f162_satf_u32(
                                static_cast<float>(static_cast<int8_t>((kpack >> 16) & 0xFFu)) * ks,
                                static_cast<float>(static_cast<int8_t>((kpack >> 24) & 0xFFu)) * ks);

                            const int shft = j * 8;
                            const float vs = vsc[j];
                            vb.x = detail::pack_f2_f162_satf_u32(
                                static_cast<float>(static_cast<int8_t>((vw[0] >> shft) & 0xFFu)) * vs,
                                static_cast<float>(static_cast<int8_t>((vw[1] >> shft) & 0xFFu)) * vs);
                            vb.y = detail::pack_f2_f162_satf_u32(
                                static_cast<float>(static_cast<int8_t>((vw[2] >> shft) & 0xFFu)) * vs,
                                static_cast<float>(static_cast<int8_t>((vw[3] >> shft) & 0xFFu)) * vs);
                        }
                        const int swz4 = detail::swz128_col4(tk, d0);
                        *reinterpret_cast<uint2*>(&sh.kv.k[wp][tk][swz4]) = kb;
                        *reinterpret_cast<uint2*>(&sh.kv.v[wp][tk][swz4]) = vb;
                    }
                } else if constexpr (KV_MODE == DENSE_KV_K4V4) {
                    const size_t local_blk  = static_cast<size_t>(hkv) * 128 + blk_in_page;
                    const uint16_t* blk_u16 = reinterpret_cast<const uint16_t*>(
                        reinterpret_cast<const uint32_t*>(sub0) + local_blk * 128);
                    const float* sc_ptr     = reinterpret_cast<const float*>(sub1) + local_blk * 8;
                    const float4 ksc4       = __ldg(reinterpret_cast<const float4*>(sc_ptr));
                    const float4 vsc4       = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));
                    const float ksc[4]      = {ksc4.x, ksc4.y, ksc4.z, ksc4.w};
                    const float vsc[4]      = {vsc4.x, vsc4.y, vsc4.z, vsc4.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tk = tk0 + j;
                        uint2 kb = make_uint2(0u, 0u);
                        uint2 vb = make_uint2(0u, 0u);
                        if (tk < tile_n) {
                            float kf[4], vf[4];
                            detail::unpack4_u4_to_f32(__ldg(blk_u16 + j * 32 + lane), kf);
                            detail::unpack4_u4_to_f32(__ldg(blk_u16 + 128 + j * 32 + lane), vf);
                            kb.x = detail::pack_f2_f162_satf_u32(kf[0] * ksc[j], kf[1] * ksc[j]);
                            kb.y = detail::pack_f2_f162_satf_u32(kf[2] * ksc[j], kf[3] * ksc[j]);
                            vb.x = detail::pack_f2_f162_satf_u32(vf[0] * vsc[j], vf[1] * vsc[j]);
                            vb.y = detail::pack_f2_f162_satf_u32(vf[2] * vsc[j], vf[3] * vsc[j]);
                        }
                        const int swz4 = detail::swz128_col4(tk, d0);
                        *reinterpret_cast<uint2*>(&sh.kv.k[wp][tk][swz4]) = kb;
                        *reinterpret_cast<uint2*>(&sh.kv.v[wp][tk][swz4]) = vb;
                    }
                } else {
                    // DENSE_KV_NVFP4
                    const size_t local_blk  = static_cast<size_t>(hkv) * 128 + blk_in_page;
                    const uint16_t* blk_u16 = reinterpret_cast<const uint16_t*>(
                        reinterpret_cast<const uint32_t*>(sub0) + local_blk * 128);
                    const uint8_t* sc_ptr   = sub1 + local_blk * 64;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tk = tk0 + j;
                        uint2 kb = make_uint2(0u, 0u);
                        uint2 vb = make_uint2(0u, 0u);
                        if (tk < tile_n) {
                            const float ksc = detail::e4m3fn_to_f32(__ldg(sc_ptr + j * 8 + blk_g));
                            const float vsc = detail::e4m3fn_to_f32(__ldg(sc_ptr + 32 + j * 8 + blk_g));
                            float kf[4], vf[4];
                            detail::unpack4_e2m1_u16_scaled_f32(__ldg(blk_u16 + j * 32 + lane), ksc, kf);
                            detail::unpack4_e2m1_u16_scaled_f32(__ldg(blk_u16 + 128 + j * 32 + lane), vsc, vf);
                            kb.x = detail::pack_f2_f162_satf_u32(kf[0], kf[1]);
                            kb.y = detail::pack_f2_f162_satf_u32(kf[2], kf[3]);
                            vb.x = detail::pack_f2_f162_satf_u32(vf[0], vf[1]);
                            vb.y = detail::pack_f2_f162_satf_u32(vf[2], vf[3]);
                        }
                        const int swz4 = detail::swz128_col4(tk, d0);
                        *reinterpret_cast<uint2*>(&sh.kv.k[wp][tk][swz4]) = kb;
                        *reinterpret_cast<uint2*>(&sh.kv.v[wp][tk][swz4]) = vb;
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int tk   = tk0 + j;
                    const int swz4 = detail::swz128_col4(tk, d0);
                    *reinterpret_cast<uint2*>(&sh.kv.k[wp][tk][swz4]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sh.kv.v[wp][tk][swz4]) = make_uint2(0u, 0u);
                }
            }
        }
        __syncwarp();

        // S[16, 16] = Q[16, 128] @ K[16, 128]^T
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[rq][detail::swz128_chunk(rq, kd * 2 + cq_half)]));
            detail::ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

            uint32_t b0, b1;
            const uint32_t ak0 = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.k[wp][rk][detail::swz128_chunk(rk, kd * 2 + ck_half)]));
            detail::ldmatrix_x2_bf16(b0, b1, ak0);
            if constexpr (USE_FP16_TC) {
                detail::mma_m16n8k16_f16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);
            } else {
                detail::mma_m16n8k16_bf16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);
            }

            const uint32_t ak1 = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.k[wp][8 + rk][detail::swz128_chunk(8 + rk, kd * 2 + ck_half)]));
            detail::ldmatrix_x2_bf16(b0, b1, ak1);
            if constexpr (USE_FP16_TC) {
                detail::mma_m16n8k16_f16(s10, s11, s12, s13, a0, a1, a2, a3, b0, b1);
            } else {
                detail::mma_m16n8k16_bf16(s10, s11, s12, s13, a0, a1, a2, a3, b0, b1);
            }
        }

        const int k0 = t4 * 2;
        const int k1 = k0 + 1;
        const int k2 = 8 + k0;
        const int k3 = 8 + k1;
        s00 = (k0 < tile_n) ? (s00 * scale) : -1e30f;
        s01 = (k1 < tile_n) ? (s01 * scale) : -1e30f;
        s10 = (k2 < tile_n) ? (s10 * scale) : -1e30f;
        s11 = (k3 < tile_n) ? (s11 * scale) : -1e30f;
        s02 = (k0 < tile_n) ? (s02 * scale) : -1e30f;
        s03 = (k1 < tile_n) ? (s03 * scale) : -1e30f;
        s12 = (k2 < tile_n) ? (s12 * scale) : -1e30f;
        s13 = (k3 < tile_n) ? (s13 * scale) : -1e30f;

        float mt_lo = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));

        float mt_hi = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const float mn_lo = fmaxf(m_lo, mt_lo);
        const float al_lo = (l_lo > 0.0f) ? __expf(m_lo - mn_lo) : 0.0f;
        const float mn_hi = fmaxf(m_hi, mt_hi);
        const float al_hi = (l_hi > 0.0f) ? __expf(m_hi - mn_hi) : 0.0f;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o[dt][0] *= al_lo; o[dt][1] *= al_lo;
            o[dt][2] *= al_hi; o[dt][3] *= al_hi;
        }

        const float p00 = (k0 < tile_n) ? __expf(s00 - mn_lo) : 0.0f;
        const float p01 = (k1 < tile_n) ? __expf(s01 - mn_lo) : 0.0f;
        const float p10 = (k2 < tile_n) ? __expf(s10 - mn_lo) : 0.0f;
        const float p11 = (k3 < tile_n) ? __expf(s11 - mn_lo) : 0.0f;
        float ps_lo = (p00 + p01) + (p10 + p11);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        l_lo = l_lo * al_lo + ps_lo;
        m_lo = mn_lo;

        const float p02 = (k0 < tile_n) ? __expf(s02 - mn_hi) : 0.0f;
        const float p03 = (k1 < tile_n) ? __expf(s03 - mn_hi) : 0.0f;
        const float p12 = (k2 < tile_n) ? __expf(s12 - mn_hi) : 0.0f;
        const float p13 = (k3 < tile_n) ? __expf(s13 - mn_hi) : 0.0f;
        float ps_hi = (p02 + p03) + (p12 + p13);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        l_hi = l_hi * al_hi + ps_hi;
        m_hi = mn_hi;

        const uint32_t pa0 = USE_FP16_TC ? detail::pack_f2_f162_u32(p00, p01) : detail::pack_f2_bf162_u32(p00, p01);
        const uint32_t pa1 = USE_FP16_TC ? detail::pack_f2_f162_u32(p02, p03) : detail::pack_f2_bf162_u32(p02, p03);
        const uint32_t pa2 = USE_FP16_TC ? detail::pack_f2_f162_u32(p10, p11) : detail::pack_f2_bf162_u32(p10, p11);
        const uint32_t pa3 = USE_FP16_TC ? detail::pack_f2_f162_u32(p12, p13) : detail::pack_f2_bf162_u32(p12, p13);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t vb0, vb1;
            const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.v[wp][rv][detail::swz128_chunk(rv, dt)]));
            detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
            if constexpr (USE_FP16_TC) {
                detail::mma_m16n8k16_f16(
                    o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                    pa0, pa1, pa2, pa3, vb0, vb1);
            } else {
                detail::mma_m16n8k16_bf16(
                    o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                    pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        __syncwarp();
    }

    // 3. Deterministic ascending-order 4-warp merge in aliased `sh.red_o`
    __syncthreads();
    if (t4 == 0) {
        sh_m[wp][g]     = m_lo;
        sh_l[wp][g]     = l_lo;
        sh_m[wp][g + 8] = m_hi;
        sh_l[wp][g + 8] = l_hi;
    }
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        sh.red_o[wp][g][dt * 8 + t4 * 2 + 0]     = o[dt][0];
        sh.red_o[wp][g][dt * 8 + t4 * 2 + 1]     = o[dt][1];
        sh.red_o[wp][g + 8][dt * 8 + t4 * 2 + 0] = o[dt][2];
        sh.red_o[wp][g + 8][dt * 8 + t4 * 2 + 1] = o[dt][3];
    }
    __syncthreads();

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int row_q   = wp * 4 + rr;
        const int local_q = q_grp * 16 + row_q;
        if (local_q >= gqa) continue;
        const int hq = hkv * gqa + local_q;

        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sh_l[w][row_q] > 0.0f) gm = fmaxf(gm, sh_m[w][row_q]);
        }
        float gl = 0.0f;
        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float lw = sh_l[w][row_q];
            if (lw > 0.0f) {
                const float sc  = __expf(sh_m[w][row_q] - gm);
                const float4 fv = *reinterpret_cast<const float4*>(&sh.red_o[w][row_q][d0]);
                gl    = fmaf(lw, sc, gl);
                ov[0] = fmaf(fv.x, sc, ov[0]);
                ov[1] = fmaf(fv.y, sc, ov[1]);
                ov[2] = fmaf(fv.z, sc, ov[2]);
                ov[3] = fmaf(fv.w, sc, ov[3]);
            }
        }

        if constexpr (S_IS_ONE) {
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            ov[0] *= inv_l; ov[1] *= inv_l; ov[2] *= inv_l; ov[3] *= inv_l;
            if constexpr (KV_MODE == DENSE_KV_K4V4) {
                detail::wht128_warp_4(ov, lane);
            }
            if (Gate_src != nullptr) {
                const uint2 graw = *reinterpret_cast<const uint2*>(
                    Gate_src + static_cast<size_t>(r) * gate_row_stride + gate_col_offset +
                    static_cast<size_t>(hq) * D + d0);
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
            *reinterpret_cast<uint2*>(Attn_out + (static_cast<size_t>(r) * Hq + hq) * D + d0) = out_raw;
        } else {
            const size_t sp_idx = (static_cast<size_t>(r) * Hq + hq) * S_SPLITS + sp;
            if (lane == 0) {
                part_m[sp_idx] = gm;
                part_l[sp_idx] = gl;
            }
            *reinterpret_cast<float4*>(part_o + sp_idx * D + d0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
        }
    }
}

inline void launch_dense_batch_global_decode(
    const __nv_bfloat16*          Q_scratch,
    const __nv_bfloat16*          QKV_G,
    const DenseBatchGlobalKvDesc& kv_desc,
    int                           global_layer_idx,
    __nv_bfloat16*                Attn_out,
    void*                         m3_scratch,
    size_t                        m3_scratch_bytes,
    const int32_t*                d_row_to_slot,
    const int32_t*                d_row_pos,
    int bucket_seqs, int Hq, int Hkv, DenseKvMode kv_mode,
    bool has_gate, float qk_scale_factor, int max_splits,
    cudaStream_t stream = nullptr
) {
    if (bucket_seqs <= 0 || Hq <= 0 || Hkv <= 0) return;
    constexpr int D = kDenseBatchHeadDim;
    const int C_q        = Hq * D;
    const int C_kv       = Hkv * D;
    const int row_stride = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
    const int gate_off   = C_q + 2 * C_kv;
    const __nv_bfloat16* gate_ptr = has_gate ? QKV_G : nullptr;
    const float scale    = qk_scale_factor / sqrtf(static_cast<float>(D));
    const int gqa        = Hq / Hkv;
    const int q_m16_grps = (gqa + 15) >> 4;

    int S = 1;
    if (m3_scratch != nullptr && max_splits > 1) {
        const int fit = detail::max_splits_fitting_scratch(bucket_seqs, Hq, m3_scratch_bytes);
        if (fit >= 2) {
            S = (max_splits < fit) ? max_splits : fit;
        }
    }

    if (S == 1) {
        const dim3 grid(1u, static_cast<unsigned>(Hkv * q_m16_grps), static_cast<unsigned>(bucket_seqs));
        if (kv_mode == DENSE_KV_BF16) {
            dense_batch_global_attn_tc_kernel<DENSE_KV_BF16, true><<<grid, dim3(128), 0, stream>>>(
                Q_scratch, gate_ptr, kv_desc, global_layer_idx, Attn_out,
                nullptr, nullptr, nullptr, d_row_to_slot, d_row_pos,
                bucket_seqs, Hq, Hkv, 1, row_stride, gate_off, scale);
        } else if (kv_mode == DENSE_KV_K8V8) {
            dense_batch_global_attn_tc_kernel<DENSE_KV_K8V8, true><<<grid, dim3(128), 0, stream>>>(
                Q_scratch, gate_ptr, kv_desc, global_layer_idx, Attn_out,
                nullptr, nullptr, nullptr, d_row_to_slot, d_row_pos,
                bucket_seqs, Hq, Hkv, 1, row_stride, gate_off, scale);
        } else if (kv_mode == DENSE_KV_K4V4) {
            dense_batch_global_attn_tc_kernel<DENSE_KV_K4V4, true><<<grid, dim3(128), 0, stream>>>(
                Q_scratch, gate_ptr, kv_desc, global_layer_idx, Attn_out,
                nullptr, nullptr, nullptr, d_row_to_slot, d_row_pos,
                bucket_seqs, Hq, Hkv, 1, row_stride, gate_off, scale);
        } else {
            dense_batch_global_attn_tc_kernel<DENSE_KV_NVFP4, true><<<grid, dim3(128), 0, stream>>>(
                Q_scratch, gate_ptr, kv_desc, global_layer_idx, Attn_out,
                nullptr, nullptr, nullptr, d_row_to_slot, d_row_pos,
                bucket_seqs, Hq, Hkv, 1, row_stride, gate_off, scale);
        }
        return;
    }

    const detail::SplitScratchViews sv = detail::bind_split_scratch(m3_scratch, bucket_seqs, Hq, S);
    const dim3 grid_sp(static_cast<unsigned>(S), static_cast<unsigned>(Hkv * q_m16_grps), static_cast<unsigned>(bucket_seqs));
    const dim3 grid_rd(static_cast<unsigned>((Hq + 3) / 4), static_cast<unsigned>(bucket_seqs));

    if (kv_mode == DENSE_KV_BF16) {
        dense_batch_global_attn_tc_kernel<DENSE_KV_BF16, false><<<grid_sp, dim3(128), 0, stream>>>(
            Q_scratch, nullptr, kv_desc, global_layer_idx, nullptr,
            sv.part_m, sv.part_l, sv.part_o, d_row_to_slot, d_row_pos,
            bucket_seqs, Hq, Hkv, S, row_stride, gate_off, scale);
        dense_batch_reduce_gate_kernel<false><<<grid_rd, dim3(128), 0, stream>>>(
            sv.part_m, sv.part_l, sv.part_o, gate_ptr, Attn_out, d_row_to_slot,
            bucket_seqs, Hq, S, row_stride, gate_off);
    } else if (kv_mode == DENSE_KV_K8V8) {
        dense_batch_global_attn_tc_kernel<DENSE_KV_K8V8, false><<<grid_sp, dim3(128), 0, stream>>>(
            Q_scratch, nullptr, kv_desc, global_layer_idx, nullptr,
            sv.part_m, sv.part_l, sv.part_o, d_row_to_slot, d_row_pos,
            bucket_seqs, Hq, Hkv, S, row_stride, gate_off, scale);
        dense_batch_reduce_gate_kernel<false><<<grid_rd, dim3(128), 0, stream>>>(
            sv.part_m, sv.part_l, sv.part_o, gate_ptr, Attn_out, d_row_to_slot,
            bucket_seqs, Hq, S, row_stride, gate_off);
    } else if (kv_mode == DENSE_KV_K4V4) {
        dense_batch_global_attn_tc_kernel<DENSE_KV_K4V4, false><<<grid_sp, dim3(128), 0, stream>>>(
            Q_scratch, nullptr, kv_desc, global_layer_idx, nullptr,
            sv.part_m, sv.part_l, sv.part_o, d_row_to_slot, d_row_pos,
            bucket_seqs, Hq, Hkv, S, row_stride, gate_off, scale);
        dense_batch_reduce_gate_kernel<true><<<grid_rd, dim3(128), 0, stream>>>(
            sv.part_m, sv.part_l, sv.part_o, gate_ptr, Attn_out, d_row_to_slot,
            bucket_seqs, Hq, S, row_stride, gate_off);
    } else {
        dense_batch_global_attn_tc_kernel<DENSE_KV_NVFP4, false><<<grid_sp, dim3(128), 0, stream>>>(
            Q_scratch, nullptr, kv_desc, global_layer_idx, nullptr,
            sv.part_m, sv.part_l, sv.part_o, d_row_to_slot, d_row_pos,
            bucket_seqs, Hq, Hkv, S, row_stride, gate_off, scale);
        dense_batch_reduce_gate_kernel<false><<<grid_rd, dim3(128), 0, stream>>>(
            sv.part_m, sv.part_l, sv.part_o, gate_ptr, Attn_out, d_row_to_slot,
            bucket_seqs, Hq, S, row_stride, gate_off);
    }
}

inline void launch_dense_batch_global_varlen(
    const __nv_bfloat16*          Q_scratch,
    const __nv_bfloat16*          QKV_G,
    const DenseBatchGlobalKvDesc& kv_desc,
    int                           global_layer_idx,
    __nv_bfloat16*                Attn_out,
    const int32_t*                d_row_to_slot,
    const int32_t*                d_row_pos,
    int n_rows, int Hq, int Hkv, DenseKvMode kv_mode,
    bool has_gate, float qk_scale_factor,
    cudaStream_t stream = nullptr
) {
    if (n_rows <= 0 || Hq <= 0 || Hkv <= 0) return;
    constexpr int D = kDenseBatchHeadDim;
    const int C_q        = Hq * D;
    const int C_kv       = Hkv * D;
    const int row_stride = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
    const int gate_off   = C_q + 2 * C_kv;
    const __nv_bfloat16* gate_ptr = has_gate ? QKV_G : nullptr;
    const float scale    = qk_scale_factor / sqrtf(static_cast<float>(D));
    const int gqa        = Hq / Hkv;
    const int q_m16_grps = (gqa + 15) >> 4;
    const dim3 grid(1u, static_cast<unsigned>(Hkv * q_m16_grps), static_cast<unsigned>(n_rows));

    if (kv_mode == DENSE_KV_BF16) {
        dense_batch_global_attn_tc_kernel<DENSE_KV_BF16, true><<<grid, dim3(128), 0, stream>>>(
            Q_scratch, gate_ptr, kv_desc, global_layer_idx, Attn_out,
            nullptr, nullptr, nullptr, d_row_to_slot, d_row_pos,
            n_rows, Hq, Hkv, 1, row_stride, gate_off, scale);
    } else if (kv_mode == DENSE_KV_K8V8) {
        dense_batch_global_attn_tc_kernel<DENSE_KV_K8V8, true><<<grid, dim3(128), 0, stream>>>(
            Q_scratch, gate_ptr, kv_desc, global_layer_idx, Attn_out,
            nullptr, nullptr, nullptr, d_row_to_slot, d_row_pos,
            n_rows, Hq, Hkv, 1, row_stride, gate_off, scale);
    } else if (kv_mode == DENSE_KV_K4V4) {
        dense_batch_global_attn_tc_kernel<DENSE_KV_K4V4, true><<<grid, dim3(128), 0, stream>>>(
            Q_scratch, gate_ptr, kv_desc, global_layer_idx, Attn_out,
            nullptr, nullptr, nullptr, d_row_to_slot, d_row_pos,
            n_rows, Hq, Hkv, 1, row_stride, gate_off, scale);
    } else {
        dense_batch_global_attn_tc_kernel<DENSE_KV_NVFP4, true><<<grid, dim3(128), 0, stream>>>(
            Q_scratch, gate_ptr, kv_desc, global_layer_idx, Attn_out,
            nullptr, nullptr, nullptr, d_row_to_slot, d_row_pos,
            n_rows, Hq, Hkv, 1, row_stride, gate_off, scale);
    }
}

// ============================================================================
// 7. Gather `n_emit <= 64` Emit Rows from `X_all [n_rows, H]` -> `X_emit [n_emit, H]`
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dense_batch_gather_emit_rows_u4_kernel(
    const __nv_bfloat16* __restrict__ X_all,
    const int32_t*       __restrict__ d_emit_idx,
    const int32_t*       __restrict__ d_emit_slot,
    __nv_bfloat16*       __restrict__ X_emit,
    int n_emit, int H
) {
    const int e    = static_cast<int>(blockIdx.y);
    const int idx8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int h8   = H >> 3;
    if (e >= n_emit || idx8 >= h8) return;

    const int32_t slot = (d_emit_slot != nullptr) ? __ldg(d_emit_slot + e) : 0;
    const int32_t src  = (d_emit_idx  != nullptr) ? __ldg(d_emit_idx + e)  : e;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (slot >= 0 && src >= 0) {
        v = __ldg(reinterpret_cast<const uint4*>(X_all + static_cast<size_t>(src) * H) + idx8);
    }
    reinterpret_cast<uint4*>(X_emit + static_cast<size_t>(e) * H)[idx8] = v;
}

static __global__ __launch_bounds__(256, 4)
void dense_batch_gather_emit_rows_scalar_kernel(
    const __nv_bfloat16* __restrict__ X_all,
    const int32_t*       __restrict__ d_emit_idx,
    const int32_t*       __restrict__ d_emit_slot,
    __nv_bfloat16*       __restrict__ X_emit,
    int n_emit, int H
) {
    const int e = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (e >= n_emit || c >= H) return;

    const int32_t slot = (d_emit_slot != nullptr) ? __ldg(d_emit_slot + e) : 0;
    const int32_t src  = (d_emit_idx  != nullptr) ? __ldg(d_emit_idx + e)  : e;
    __nv_bfloat16 v = __float2bfloat16(0.0f);
    if (slot >= 0 && src >= 0) {
        v = __ldg(X_all + static_cast<size_t>(src) * H + c);
    }
    X_emit[static_cast<size_t>(e) * H + c] = v;
}

inline void launch_dense_batch_gather_emit_rows(
    const __nv_bfloat16* X_all,
    const int32_t*       d_emit_idx,
    const int32_t*       d_emit_slot,
    __nv_bfloat16*       X_emit,
    int n_emit, int H,
    cudaStream_t stream = nullptr
) {
    if (n_emit <= 0 || H <= 0) return;
    const bool u4_ok = ((H & 7) == 0) &&
                       ((reinterpret_cast<uintptr_t>(X_all)  & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(X_emit) & 15u) == 0u);
    if (u4_ok) {
        const int h8 = H >> 3;
        dense_batch_gather_emit_rows_u4_kernel<<<dim3((h8 + 255) / 256, n_emit), dim3(256), 0, stream>>>(
            X_all, d_emit_idx, d_emit_slot, X_emit, n_emit, H);
    } else {
        dense_batch_gather_emit_rows_scalar_kernel<<<dim3((H + 255) / 256, n_emit), dim3(256), 0, stream>>>(
            X_all, d_emit_idx, d_emit_slot, X_emit, n_emit, H);
    }
}

// ============================================================================
// 8. Batched Per-Row Sampler (`SampleParamsDevice[n_emit]` + `DenseBatchSparsePenalties`)
//    Exact parity with solo `dense_sample_topk_stage1/stage2_kernel`:
//      - Exact greedy tie-breaking (value desc, token_id asc)
//      - Exact Philox4x32-10 RNG (`salt = 0xA511E9B3u`, `pos = d_emit_pos[t]`)
//      - Exact `min_p` -> `top_p` -> categorical draw
//      - Exact sparse CSR presence/frequency penalty (`v -= pres_pen + freq_pen * count`)
//      - Writes `-1` to `out_tok[t]` / `out_tok_mapped[t]` when `d_emit_slot[t] < 0`
// ============================================================================
static __global__ __launch_bounds__(256, 2)
void dense_batch_sample_topk_stage1_kernel(
    const float*              __restrict__ logits,      // [n_emit, V]
    const SampleParamsDevice* __restrict__ d_sp,        // [n_emit]
    const int32_t*            __restrict__ d_emit_slot, // [n_emit]
    DenseBatchSparsePenalties              penalties,
    float*                    __restrict__ blk_val,     // [n_emit, kTopkStage1Blocks, kMaxTopK]
    int32_t*                  __restrict__ blk_idx,     // [n_emit, kTopkStage1Blocks, kMaxTopK]
    int V
) {
    const int t   = static_cast<int>(blockIdx.y);
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    if (d_emit_slot != nullptr && __ldg(d_emit_slot + t) < 0) return;

    SampleParamsDevice sp;
    if (d_sp != nullptr) {
        sp = d_sp[t];
    } else {
        sp.top_k = 1; sp.temperature = 0.0f; sp.top_p = 1.0f; sp.min_p = 0.0f;
        sp.seed = 0ULL; sp.presence_penalty = 0.0f; sp.frequency_penalty = 0.0f; sp.repetition_penalty = 1.0f;
    }

    const int K = (sp.temperature <= 0.0f) ? 1 : max(1, min(sp.top_k, kMaxTopK));

    const float* row = logits + static_cast<size_t>(t) * V;
    const size_t out_base = (static_cast<size_t>(t) * kTopkStage1Blocks + b) * kMaxTopK;

    const int chunk = (((V + kTopkStage1Blocks - 1) / kTopkStage1Blocks) + 3) & ~3;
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

    __shared__ uint32_t sh_hist[2048];     // 8,192 B
    __shared__ uint32_t sh_warp_sum[8];    //    32 B
    __shared__ uint32_t sh_cand_k[256];    // 1,024 B
    __shared__ float    sh_cand_v[256];    // 1,024 B
    __shared__ int32_t  sh_cand_i[256];    // 1,024 B
    __shared__ int32_t  sh_pen_id[256];    // 1,024 B
    __shared__ int32_t  sh_pen_cnt[256];   // 1,024 B
    __shared__ int32_t  sh_win[kMaxTopK];  //   256 B
    __shared__ int32_t  sh_cand_cnt;
    __shared__ int32_t  sh_local_pen_cnt;
    __shared__ uint32_t sh_cut_bin;
    __shared__ uint32_t sh_gt_cnt;
    __shared__ uint32_t sh_eq_cnt;

    const bool has_csr  = (penalties.entries != nullptr && penalties.row_offsets != nullptr);
    const bool has_rep  = (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f);
    const bool pen_flag = (penalties.use_pen != nullptr)
        ? (__ldg(penalties.use_pen + t) != 0)
        : (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f || has_rep);
    const int32_t pen_beg = (has_csr && pen_flag) ? __ldg(penalties.row_offsets + t) : 0;
    const int32_t pen_end = (has_csr && pen_flag) ? __ldg(penalties.row_offsets + t + 1) : 0;
    const int32_t n_pen   = (pen_end > pen_beg) ? (pen_end - pen_beg) : 0;

    if (tid == 0) sh_local_pen_cnt = 0;
    __syncthreads();

    if (n_pen > 0) {
        for (int p = tid; p < n_pen; p += 256) {
            const SparsePenaltyEntry e = penalties.entries[pen_beg + p];
            if (e.count > 0 && e.token_id >= s_beg && e.token_id < s_end) {
                const int dst = atomicAdd(&sh_local_pen_cnt, 1);
                if (dst < 256) {
                    sh_pen_id[dst]  = e.token_id;
                    sh_pen_cnt[dst] = e.count;
                }
            }
        }
        __syncthreads();
    }

    const int n_local_pen = sh_local_pen_cnt;
    const bool pen_overflow = (n_local_pen > 256);

    auto clean_val = [&](float v, int32_t idx) -> float {
        if (!isfinite(v)) return -1e30f;
        if (n_local_pen > 0) {
            int32_t c = 0;
            if (!pen_overflow) {
                for (int u = 0; u < n_local_pen; ++u) {
                    if (sh_pen_id[u] == idx) c += sh_pen_cnt[u];
                }
            } else {
                for (int p = 0; p < n_pen; ++p) {
                    const SparsePenaltyEntry e = penalties.entries[pen_beg + p];
                    if (e.token_id == idx && e.count > 0) c += e.count;
                }
            }
            if (c > 0) {
                if (has_rep) {
                    v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                }
                v -= sp.presence_penalty + sp.frequency_penalty * static_cast<float>(c);
            }
        }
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
            if (base_i + 0 < s_end) f.x = clean_val(f.x, base_i + 0);
            if (base_i + 1 < s_end) f.y = clean_val(f.y, base_i + 1);
            if (base_i + 2 < s_end) f.z = clean_val(f.z, base_i + 2);
            if (base_i + 3 < s_end) f.w = clean_val(f.w, base_i + 3);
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

        for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
        if (tid == 0) sh_cand_cnt = 0;
        __syncthreads();

        auto hist_one = [&](float v, int32_t idx) {
            if (idx < s_end) atomicAdd(&sh_hist[detail::samp_f32_to_sortable(v) >> 21], 1u);
        };
        auto hist4 = [&](float4 f, int32_t base_i) {
            hist_one(f.x, base_i + 0); hist_one(f.y, base_i + 1);
            hist_one(f.z, base_i + 2); hist_one(f.w, base_i + 3);
        };
        hist4(fv0, i0); hist4(fv1, i1); hist4(fv2, i2); hist4(fv3, i3);
        __syncthreads();

        detail::samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, eff_k, tid);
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
                if (base_i + 0 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.x); if ((k >> 21) >= cut1) push_cand(f.x, base_i + 0, k); }
                if (base_i + 1 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.y); if ((k >> 21) >= cut1) push_cand(f.y, base_i + 1, k); }
                if (base_i + 2 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.z); if ((k >> 21) >= cut1) push_cand(f.z, base_i + 2, k); }
                if (base_i + 3 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.w); if ((k >> 21) >= cut1) push_cand(f.w, base_i + 3, k); }
            };
            emit4(fv0, i0); emit4(fv1, i1); emit4(fv2, i2); emit4(fv3, i3);
            __syncthreads();
        } else {
            auto emit_gt1 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.x); if ((k >> 21) > cut1) push_cand(f.x, base_i + 0, k); }
                if (base_i + 1 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.y); if ((k >> 21) > cut1) push_cand(f.y, base_i + 1, k); }
                if (base_i + 2 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.z); if ((k >> 21) > cut1) push_cand(f.z, base_i + 2, k); }
                if (base_i + 3 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.w); if ((k >> 21) > cut1) push_cand(f.w, base_i + 3, k); }
            };
            emit_gt1(fv0, i0); emit_gt1(fv1, i1); emit_gt1(fv2, i2); emit_gt1(fv3, i3);
            for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
            __syncthreads();

            const int rem1 = eff_k - sh_cand_cnt;
            auto hist2_4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.x); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 1 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.y); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 2 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.z); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 3 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.w); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
            };
            hist2_4(fv0, i0); hist2_4(fv1, i1); hist2_4(fv2, i2); hist2_4(fv3, i3);
            __syncthreads();
            detail::samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, rem1, tid);
            const uint32_t pfx2 = (cut1 << 11) | sh_cut_bin;

            if (static_cast<uint32_t>(sh_cand_cnt) + sh_gt_cnt + sh_eq_cnt <= 256u) {
                auto emit_ge2 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.x); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.y); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.z); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.w); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.w, base_i + 3, k); }
                };
                emit_ge2(fv0, i0); emit_ge2(fv1, i1); emit_ge2(fv2, i2); emit_ge2(fv3, i3);
                __syncthreads();
            } else {
                auto emit_gt2 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.x); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.y); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.z); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.w); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.w, base_i + 3, k); }
                };
                emit_gt2(fv0, i0); emit_gt2(fv1, i1); emit_gt2(fv2, i2); emit_gt2(fv3, i3);
                for (int u = tid; u < 1024; u += 256) sh_hist[u] = 0u;
                __syncthreads();

                const int rem2 = eff_k - sh_cand_cnt;
                auto hist3_4 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.x); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 1 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.y); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 2 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.z); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 3 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.w); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                };
                hist3_4(fv0, i0); hist3_4(fv1, i1); hist3_4(fv2, i2); hist3_4(fv3, i3);
                __syncthreads();
                detail::samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 1024, rem2, tid);
                const uint32_t cut_key = (pfx2 << 10) | sh_cut_bin;

                auto emit_gt3 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.x); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.y); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.z); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = detail::samp_f32_to_sortable(f.w); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.w, base_i + 3, k); }
                };
                emit_gt3(fv0, i0); emit_gt3(fv1, i1); emit_gt3(fv2, i2); emit_gt3(fv3, i3);
                __syncthreads();

                auto emit_eq_slice = [&](float4 f, int32_t base_i) {
                    const int need = eff_k - sh_cand_cnt;
                    if (need <= 0) return;
                    const bool m0 = (base_i + 0 < s_end) && (detail::samp_f32_to_sortable(f.x) == cut_key);
                    const bool m1 = (base_i + 1 < s_end) && (detail::samp_f32_to_sortable(f.y) == cut_key);
                    const bool m2 = (base_i + 2 < s_end) && (detail::samp_f32_to_sortable(f.z) == cut_key);
                    const bool m3 = (base_i + 3 < s_end) && (detail::samp_f32_to_sortable(f.w) == cut_key);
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
        detail::samp_bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

        if (tid < K) {
            blk_val[out_base + tid] = sh_cand_v[tid];
            blk_idx[out_base + tid] = (sh_cand_i[tid] == 0x7fffffff) ? 0x7fffffff : sh_cand_i[tid];
        }
        return;
    }

    // General fallback for V > 262,144
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int32_t bi = 0x7fffffff;
        for (int i = s_beg + tid; i < s_end; i += 256) {
            bool taken = false;
            for (int p = 0; p < k; ++p) {
                if (sh_win[p] == i) { taken = true; break; }
            }
            if (taken) continue;
            const float v = clean_val(row[i], i);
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

static __global__ __launch_bounds__(256, 2)
void dense_batch_sample_topk_stage2_kernel(
    const float*              __restrict__ blk_val,
    const int32_t*            __restrict__ blk_idx,
    const SampleParamsDevice* __restrict__ d_sp,        // [n_emit]
    const int32_t*            __restrict__ d_emit_pos,  // [n_emit]
    const int32_t*            __restrict__ d_emit_slot, // [n_emit]
    int32_t*                  __restrict__ out_tok,
    int32_t*                  __restrict__ out_tok_mapped
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    if (d_emit_slot != nullptr && __ldg(d_emit_slot + t) < 0) {
        if (tid == 0) {
            if (out_tok != nullptr) out_tok[t] = -1;
            if (out_tok_mapped != nullptr) detail::store_release_sys_s32(out_tok_mapped + t, -1);
        }
        return;
    }

    SampleParamsDevice sp;
    if (d_sp != nullptr) {
        sp = d_sp[t];
    } else {
        sp.top_k = 1; sp.temperature = 0.0f; sp.top_p = 1.0f; sp.min_p = 0.0f;
        sp.seed = 0ULL; sp.presence_penalty = 0.0f; sp.frequency_penalty = 0.0f; sp.repetition_penalty = 1.0f;
    }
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

    if (K == 1) {
        float bv = -1e30f;
        int32_t bi = 0x7fffffff;
        if (tid < kTopkStage1Blocks) {
            const size_t base = (static_cast<size_t>(t) * kTopkStage1Blocks + tid) * kMaxTopK;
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
            if (out_tok != nullptr) out_tok[t] = chosen;
            if (out_tok_mapped != nullptr) detail::store_release_sys_s32(out_tok_mapped + t, chosen);
        }
        return;
    }

    const int blk   = tid >> 2;
    const int lane4 = tid & 3;
    const size_t blk_base = (static_cast<size_t>(t) * kTopkStage1Blocks + blk) * kMaxTopK;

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
            atomicAdd(&sh_hist[detail::samp_f32_to_sortable(rv[j]) >> 21], 1u);
        }
    }
    __syncthreads();

    detail::samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, K, tid);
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
                const uint32_t k = detail::samp_f32_to_sortable(rv[j]);
                if ((k >> 21) >= cut1) push_cand(rv[j], ri[j], k);
            }
        }
        __syncthreads();
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = detail::samp_f32_to_sortable(rv[j]);
                if ((k >> 21) > cut1) push_cand(rv[j], ri[j], k);
            }
        }
        for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
        __syncthreads();
        const int rem1 = K - sh_cand_cnt;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = detail::samp_f32_to_sortable(rv[j]);
                if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u);
            }
        }
        __syncthreads();
        detail::samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, rem1, tid);
        const uint32_t pfx2 = (cut1 << 11) | sh_cut_bin;

        if (static_cast<uint32_t>(sh_cand_cnt) + sh_gt_cnt + sh_eq_cnt <= 256u) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = detail::samp_f32_to_sortable(rv[j]);
                    if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(rv[j], ri[j], k);
                }
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = detail::samp_f32_to_sortable(rv[j]);
                    if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(rv[j], ri[j], k);
                }
            }
            for (int u = tid; u < 1024; u += 256) sh_hist[u] = 0u;
            __syncthreads();
            const int rem2 = K - sh_cand_cnt;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = detail::samp_f32_to_sortable(rv[j]);
                    if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u);
                }
            }
            __syncthreads();
            detail::samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 1024, rem2, tid);
            const uint32_t cut_key = (pfx2 << 10) | sh_cut_bin;

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = detail::samp_f32_to_sortable(rv[j]);
                    if ((k >> 10) == pfx2 && k > cut_key) push_cand(rv[j], ri[j], k);
                }
            }
            __syncthreads();

            const int need_eq = K - sh_cand_cnt;
            if (need_eq > 0) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const bool m = (ri[j] != 0x7fffffff) && (detail::samp_f32_to_sortable(rv[j]) == cut_key);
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
    detail::samp_bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

    if (tid == 0) {
        int32_t chosen = (sh_cand_i[0] == 0x7fffffff) ? 0 : sh_cand_i[0];
        if (sp.temperature > 0.0f && K > 1) {
            const float inv_t = 1.0f / fmaxf(sp.temperature, 1e-5f);
            const float m0 = sh_cand_v[0] * inv_t;
            float sum_p = 0.0f;
            int valid_k = 0;
            for (int k = 0; k < K; ++k) {
                const bool ok = (sh_cand_i[k] != 0x7fffffff);
                const float p = ok ? expf(sh_cand_v[k] * inv_t - m0) : 0.0f;
                sh_probs[k] = p;
                sum_p += p;
                if (ok) valid_k = k + 1;
            }
            const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
            int eff_k = (valid_k > 0) ? valid_k : 1;
            if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
                const float thresh = sp.min_p * sh_probs[0];
                int mk = 1;
                for (int k = 1; k < eff_k; ++k) {
                    if (sh_cand_i[k] != 0x7fffffff && sh_probs[k] >= thresh) mk = k + 1;
                    else break;
                }
                eff_k = mk;
            }
            if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
                float cum = 0.0f;
                int pk = 1;
                for (int k = 0; k < eff_k; ++k) {
                    if (sh_cand_i[k] == 0x7fffffff) break;
                    cum += sh_probs[k] * inv_sum;
                    pk = k + 1;
                    if (cum >= sp.top_p) break;
                }
                eff_k = pk;
            }
            const uint32_t pos_u = (d_emit_pos != nullptr)
                ? static_cast<uint32_t>(d_emit_pos[t])
                : static_cast<uint32_t>(t);
            const float u = detail::philox4x32_10_u01(sp.seed, pos_u, 0xA511E9B3u);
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
        if (out_tok != nullptr) out_tok[t] = chosen;
        if (out_tok_mapped != nullptr) detail::store_release_sys_s32(out_tok_mapped + t, chosen);
    }
}

inline void launch_dense_batch_sample_logits(
    const float*                     Logits,
    float*                           blk_val,
    int32_t*                         blk_idx,
    const SampleParamsDevice*        d_emit_params,
    const int32_t*                   d_emit_pos,
    const int32_t*                   d_emit_slot,
    const DenseBatchSparsePenalties& penalties,
    int32_t*                         out_tok,
    int32_t*                         out_tok_mapped,
    int n_emit, int V,
    cudaStream_t stream = nullptr
) {
    if (n_emit <= 0 || V <= 0) return;
    dense_batch_sample_topk_stage1_kernel<<<dim3(kTopkStage1Blocks, n_emit), dim3(256), 0, stream>>>(
        Logits, d_emit_params, d_emit_slot, penalties, blk_val, blk_idx, V);
    dense_batch_sample_topk_stage2_kernel<<<dim3(n_emit), dim3(256), 0, stream>>>(
        blk_val, blk_idx, d_emit_params, d_emit_pos, d_emit_slot, out_tok, out_tok_mapped);
}

// ============================================================================
// 9. Solo -> Paged Global KV D2D Migration Kernel (`c=1 -> c=2` Promotion)
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dense_copy_solo_global_to_paged_kernel(
    const uint8_t* const*  __restrict__ d_solo_a_ptrs, // [num_layers]
    const uint8_t* const*  __restrict__ d_solo_b_ptrs, // [num_layers] (optional)
    DenseBatchGlobalKvDesc              kv_desc,
    int32_t                             slot_id,
    int32_t                             n_pages,
    size_t                              solo_page_bytes_a,
    size_t                              solo_page_bytes_b
) {
    const int logical_p = static_cast<int>(blockIdx.y);
    const int layer_idx = static_cast<int>(blockIdx.z);
    if (logical_p >= n_pages || layer_idx >= kv_desc.num_layers) return;

    const int32_t phys_p = kv_desc.lookup_page(slot_id, logical_p);
    if (phys_p < 0) return;

    const size_t gid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    // Copy sub-tensor 0 (K_bf16 or KV_q)
    if (d_solo_a_ptrs != nullptr && solo_page_bytes_a > 0 && kv_desc.num_sub_tensors >= 1) {
        const uint8_t* src_base = d_solo_a_ptrs[layer_idx];
        if (src_base != nullptr) {
            const uint8_t* src = src_base + static_cast<size_t>(logical_p) * solo_page_bytes_a;
            uint8_t*       dst = kv_desc.page_sub_ptr(phys_p, layer_idx, 0);
            const bool aligned16 = (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
            if (aligned16) {
                const size_t n16 = solo_page_bytes_a >> 4;
                const uint4* s4  = reinterpret_cast<const uint4*>(src);
                uint4*       d4  = reinterpret_cast<uint4*>(dst);
                for (size_t i = gid; i < n16; i += stride) {
                    d4[i] = __ldg(s4 + i);
                }
                const size_t tail_beg = n16 << 4;
                for (size_t i = tail_beg + gid; i < solo_page_bytes_a; i += stride) {
                    dst[i] = src[i];
                }
            } else {
                for (size_t i = gid; i < solo_page_bytes_a; i += stride) {
                    dst[i] = src[i];
                }
            }
        }
    }

    // Copy sub-tensor 1 (V_bf16 or KV_sc)
    if (d_solo_b_ptrs != nullptr && solo_page_bytes_b > 0 && kv_desc.num_sub_tensors >= 2) {
        const uint8_t* src_base = d_solo_b_ptrs[layer_idx];
        if (src_base != nullptr) {
            const uint8_t* src = src_base + static_cast<size_t>(logical_p) * solo_page_bytes_b;
            uint8_t*       dst = kv_desc.page_sub_ptr(phys_p, layer_idx, 1);
            const bool aligned16 = (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
            if (aligned16) {
                const size_t n16 = solo_page_bytes_b >> 4;
                const uint4* s4  = reinterpret_cast<const uint4*>(src);
                uint4*       d4  = reinterpret_cast<uint4*>(dst);
                for (size_t i = gid; i < n16; i += stride) {
                    d4[i] = __ldg(s4 + i);
                }
                const size_t tail_beg = n16 << 4;
                for (size_t i = tail_beg + gid; i < solo_page_bytes_b; i += stride) {
                    dst[i] = src[i];
                }
            } else {
                for (size_t i = gid; i < solo_page_bytes_b; i += stride) {
                    dst[i] = src[i];
                }
            }
        }
    }
}

inline void launch_dense_copy_solo_global_to_paged(
    const uint8_t* const*         d_solo_a_ptrs,
    const uint8_t* const*         d_solo_b_ptrs,
    const DenseBatchGlobalKvDesc& kv_desc,
    int32_t                       slot_id,
    int32_t                       n_pages,
    size_t                        solo_page_bytes_a,
    size_t                        solo_page_bytes_b,
    cudaStream_t                  stream = nullptr
) {
    if (n_pages <= 0 || kv_desc.num_layers <= 0 || slot_id < 0 || slot_id >= kv_desc.max_slots) return;
    if (solo_page_bytes_a == 0 && solo_page_bytes_b == 0) return;
    const size_t max_bytes = (solo_page_bytes_a > solo_page_bytes_b) ? solo_page_bytes_a : solo_page_bytes_b;
    int ctas_x = static_cast<int>((max_bytes + 16383ULL) / 16384ULL);
    if (ctas_x < 1)  ctas_x = 1;
    if (ctas_x > 16) ctas_x = 16;
    const dim3 grid(static_cast<unsigned>(ctas_x),
                    static_cast<unsigned>(n_pages),
                    static_cast<unsigned>(kv_desc.num_layers));
    dense_copy_solo_global_to_paged_kernel<<<grid, dim3(256), 0, stream>>>(
        d_solo_a_ptrs, d_solo_b_ptrs, kv_desc, slot_id, n_pages,
        solo_page_bytes_a, solo_page_bytes_b);
}

} // namespace optc::kernels::dense_batch
