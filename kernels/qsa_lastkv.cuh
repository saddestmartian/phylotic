#pragma once
// Cross-Layer KV Sharing (LastKV) CUDA Kernels (`kernels/qsa_lastkv.cuh`)
// Target: sm_120a Blackwell, CUDA 13.2 (0 B register spills, 0 B stack frame, 0 [R+UR])
//
// Supports BOTH:
//   1. Cross-Head Dual-Subspace Adapter (`xhdual`) + Bounded Gated SwiGLU Dynamic Residuals
//      (`DynQ` / `DynO`) matching `LastKV-Qwen4-Preview` (`10L -> 1L [L27]`, `sliding_1c`).
//   2. Per-Head Dual-Subspace Adapter (`Q_past = Q @ M_k^T`, `O_donor <- O_donor @ M_v`)
//      for pure-donor 0-byte consumer layers and generic cross-layer KV sharing.
//
// Composes cleanly with ALL 5 Phylotic QSA KV formats without mutating the shared donor KV:
//   - BF16   (unrotated)
//   - K8V8   (unrotated 2048 B/4-tok block + FP32 scales)
//   - K4V4   (H256-rotated 1024 B/4-tok block + FP32 scales; exact orthogonal invariance!)
//   - NVFP4  (unrotated 1152 B/4-tok block + FP32 scales)
//   - DEFECT (H128*D128 LM2 2-bit 544 B/4-tok block; exact orthogonal invariance!)

#include "qsa_k4v4.cuh"
#include "qsa_nvfp4.cuh"
#include "qsa_defect_kv.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace optc::kernels::qsa_lastkv {

static constexpr int kLastKvDefaultSplits = 16;
static constexpr int kLastKvMaxSplits     = 64;

enum class LastKvStorageKind : uint8_t {
    BF16   = 0,
    K8V8   = 1,
    K4V4   = 2,
    NVFP4  = 3,
    DEFECT = 4,
};

// Per-consumer-layer adapter descriptor (all pointers live in GPU VRAM; null when unused).
struct LastKvAdapterDesc {
    // RoPE-equivariant cross-head rotation [H_kv, H_kv, half_r] FP32 (xhdual)
    // or per-head [H_kv, half_r] FP32 when cross_head == false (optional; if null, full [H_kv, D, D] M_k used).
    const float*         mk_rope_a = nullptr;
    const float*         mk_rope_b = nullptr;

    // Cross-head NoPE projection [H_kv, nope_d, H_kv * nope_d] BF16 (pre-permuted BMM layout)
    // OR full per-head M_k [H_kv, D, D] BF16 (row-major [d_out, d_in] so Q_past = Q @ M_k^T) when !cross_head.
    const __nv_bfloat16* mk_nope   = nullptr;

    // Cross-head V output projection [H_kv, H_kv * D, D] BF16 (pre-permuted BMM layout)
    // OR per-head M_v [H_kv, D, D] BF16 (O_donor @ M_v) when !cross_head.
    const __nv_bfloat16* mv        = nullptr;

    // Optional rank-R gated SwiGLU dynamic residuals (xhdual):
    //   dynq_w1: [H_q, nope_d, R] BF16, dynq_w3: [H_q, nope_d, R] BF16, dynq_w2: [H_q, R, H_kv * nope_d] BF16
    //   dyno_w1: [H_q, H_kv * D, R] BF16, dyno_wq: [H_q, nope_d, R] BF16, dyno_w2: [H_q, R, D] BF16
    const __nv_bfloat16* dynq_w1   = nullptr;
    const __nv_bfloat16* dynq_w3   = nullptr;
    const __nv_bfloat16* dynq_w2   = nullptr;
    const __nv_bfloat16* dyno_w1   = nullptr;
    const __nv_bfloat16* dyno_wq   = nullptr;
    const __nv_bfloat16* dyno_w2   = nullptr;

    // Optional per-KV-head prev-chunk blend alphas [H_kv] FP32 (used only when prev_chunk_mode != 1)
    const float*         alpha_k   = nullptr;
    const float*         alpha_v   = nullptr;

    bool cross_head = true;
    bool has_dyn    = false;
    int  dyn_rank   = 0;
    int  rope_dim   = 64;
    int  nope_dim   = 192;
};

// Zone boundary and consumer own-KV configuration for LastKV attention.
// Note: `batch_start_pos` is NEVER frozen as a host value — `lastkv_attn_splitk_kernel`
// reads `pos_ids[0]` dynamically from device memory so captured CUDA Graphs stay exact
// across advancing decode/spec steps when `donor_after_consumer == true`.
struct LastKvZoneConfig {
    int  chunk_size           = 2048; // 0 => pure-donor mode (0 own KV)
    int  sink_tokens          = 1024; // 0 => no sink zone
    int  prev_chunk_mode      = 1;    // 0=blend, 1=sliding_1c, 2=sliding_1c_blend_1c
    bool donor_after_consumer = true; // true for layers before donor (e.g. L3..L23 with donor L27)
    int  own_cap_pages        = 0;    // 0 => pure-donor 0-byte consumer; >0 => bounded sink+ring pages
};

// Unified pointer bundle for any of the 5 Phylotic QSA KV storage formats.
struct LastKvCacheView {
    LastKvStorageKind    kind      = LastKvStorageKind::BF16;
    const __nv_bfloat16* bf16_k    = nullptr;
    const __nv_bfloat16* bf16_v    = nullptr;
    const uint32_t*      quant_kv  = nullptr; // K8V8 (u32[512]/blk), K4V4 (u32[256]/blk), NVFP4 (u32[288]/blk), DEFECT (u32[136]/blk)
    const float*         quant_sc  = nullptr; // [P, Hkv, 128, 8] (nullptr for BF16/DEFECT)
    const int32_t*       page_tbl  = nullptr; // [max_pages] logical page -> physical page
    qsa_k4v4::RollingTailConstView<__half> tail{}; // optional donor Rolling FP16 Tail (tail_pages == 0 if unused)
};

// Scratch workspace allocated ONCE only when `model_shape.lastkv.enabled == true` (0 B on standard `.jane`).
struct LastKvScratchView {
    __nv_bfloat16* q_hi0     = nullptr; // [max_T, Hq, D]
    __nv_bfloat16* q_hi1     = nullptr; // [max_T, Hq, D]
    __nv_bfloat16* qn_u      = nullptr; // [max_T, Hq, nope_d]
    float*         qn_flat   = nullptr; // [max_T, Hq, 2 * nope_d]
    __nv_bfloat16* out_own   = nullptr; // [max_T, Hq, D]
    __nv_bfloat16* out_h0    = nullptr; // [max_T, Hq, D]
    __nv_bfloat16* out_h1    = nullptr; // [max_T, Hq, D]
    float*         part_own  = nullptr; // [splits_cap, dec_T_cap, Hq, D]
    float*         part_h0   = nullptr; // [splits_cap, dec_T_cap, Hq, D]
    float*         part_h1   = nullptr; // [splits_cap, dec_T_cap, Hq, D]
    float*         part_lse  = nullptr; // [splits_cap, dec_T_cap, Hq]
    int            max_T     = 0;
    int            dec_T_cap = 0;
    int            splits_cap = 0;
};

namespace detail {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float tanh_clamped(float x) {
    const float c = fminf(fmaxf(x, -20.0f), 20.0f);
    return tanhf(c);
}

__device__ __forceinline__ float e2m1_nib_to_f32(uint32_t nib) {
    const float mag_lut = (nib & 4u)
        ? ((nib & 2u) ? ((nib & 1u) ? 6.0f : 4.0f) : ((nib & 1u) ? 3.0f : 2.0f))
        : ((nib & 2u) ? ((nib & 1u) ? 1.5f : 1.0f) : ((nib & 1u) ? 0.5f : 0.0f));
    return (nib & 8u) ? -mag_lut : mag_lut;
}

// ============================================================================
// Multi-Format Single-Token KV Loaders (32 lanes x 8 dims/lane = 256 dims)
// Every loader returns 8 floats for lane `lane` (dims `lane*8 .. lane*8 + 7`).
// For K4V4, returned vectors are in H256-rotated space (matching rotated Q).
// For DEFECT Mode 0, returned vectors are in H128*D128-rotated space (matching rotated Q).
// ============================================================================
template <LastKvStorageKind FMT>
__device__ __forceinline__ void load_kv_token_vec8(
    const LastKvCacheView& cv,
    int phys_page, int tok_in_page, int hkv, int Hkv, int lane,
    bool load_v,
    float (&out)[8]
) {
    const int blk = tok_in_page >> 2;
    const int sub = tok_in_page & 3;
    const size_t ph = static_cast<size_t>(phys_page) * Hkv + static_cast<size_t>(hkv);

    if constexpr (FMT == LastKvStorageKind::BF16) {
        const __nv_bfloat16* base = (load_v ? cv.bf16_v : cv.bf16_k)
                                  + (ph * 512ULL + static_cast<size_t>(tok_in_page)) * 256ULL
                                  + lane * 8;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(base));
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f2 = __bfloat1622float2(bv[p]);
            out[2 * p + 0] = f2.x;
            out[2 * p + 1] = f2.y;
        }
    } else if constexpr (FMT == LastKvStorageKind::K8V8) {
        const size_t blk_idx = ph * 128ULL + static_cast<size_t>(blk);
        const uint32_t* bptr = cv.quant_kv + blk_idx * 512ULL;
        const float sc = __ldg(cv.quant_sc + blk_idx * 8ULL + (load_v ? 4 : 0) + sub);
        if (!load_v) {
            const uint32_t w0 = __ldg(bptr + sub * 64 + lane * 2 + 0);
            const uint32_t w1 = __ldg(bptr + sub * 64 + lane * 2 + 1);
            out[0] = static_cast<float>(static_cast<int8_t>((w0 >>  0) & 0xFFu)) * sc;
            out[1] = static_cast<float>(static_cast<int8_t>((w0 >>  8) & 0xFFu)) * sc;
            out[2] = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)) * sc;
            out[3] = static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu)) * sc;
            out[4] = static_cast<float>(static_cast<int8_t>((w1 >>  0) & 0xFFu)) * sc;
            out[5] = static_cast<float>(static_cast<int8_t>((w1 >>  8) & 0xFFu)) * sc;
            out[6] = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)) * sc;
            out[7] = static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu)) * sc;
        } else {
            const uint32_t* vptr = bptr + 256 + lane * 8;
            const int sh = sub * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint32_t vw = __ldg(vptr + c);
                out[c] = static_cast<float>(static_cast<int8_t>((vw >> sh) & 0xFFu)) * sc;
            }
        }
    } else if constexpr (FMT == LastKvStorageKind::K4V4) {
        const size_t blk_idx = ph * 128ULL + static_cast<size_t>(blk);
        const uint32_t* bptr = cv.quant_kv + blk_idx * 256ULL + (load_v ? 128 : 0);
        const float sc = __ldg(cv.quant_sc + blk_idx * 8ULL + (load_v ? 4 : 0) + sub);
        const uint32_t w = __ldg(bptr + sub * 32 + lane);
        out[0] = (static_cast<float>((w >>  0) & 0xFu) - 8.0f) * sc;
        out[2] = (static_cast<float>((w >>  4) & 0xFu) - 8.0f) * sc;
        out[4] = (static_cast<float>((w >>  8) & 0xFu) - 8.0f) * sc;
        out[6] = (static_cast<float>((w >> 12) & 0xFu) - 8.0f) * sc;
        out[1] = (static_cast<float>((w >> 16) & 0xFu) - 8.0f) * sc;
        out[3] = (static_cast<float>((w >> 20) & 0xFu) - 8.0f) * sc;
        out[5] = (static_cast<float>((w >> 24) & 0xFu) - 8.0f) * sc;
        out[7] = (static_cast<float>((w >> 28) & 0xFu) - 8.0f) * sc;
    } else if constexpr (FMT == LastKvStorageKind::NVFP4) {
        const size_t blk_idx = ph * 128ULL + static_cast<size_t>(blk);
        const uint32_t* bptr = cv.quant_kv + blk_idx * 288ULL;
        const uint32_t w = __ldg(bptr + (load_v ? 128 : 0) + sub * 32 + lane);
        const int g16 = lane >> 1; // 0..15
        const uint32_t s1w = __ldg(bptr + (load_v ? 272 : 256) + sub * 4 + (g16 >> 2));
        const uint8_t s1b = static_cast<uint8_t>((s1w >> ((g16 & 3) * 8)) & 0xFFu);
        const float s2 = __ldg(cv.quant_sc + blk_idx * 8ULL + (load_v ? 4 : 0) + sub);
        const float sc = qsa_nvfp4::detail::e4m3fn_to_f32(s1b) * s2;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte_v = (w >> (b * 8)) & 0xFFu;
            out[2 * b + 0] = e2m1_nib_to_f32(byte_v & 0xFu) * sc;
            out[2 * b + 1] = e2m1_nib_to_f32((byte_v >> 4) & 0xFu) * sc;
        }
    } else { // LastKvStorageKind::DEFECT (Mode 0 Zero-Cal H128*D128 LM2)
        const size_t blk_idx = ph * 128ULL + static_cast<size_t>(blk);
        const uint32_t* bptr = cv.quant_kv + blk_idx * 136ULL;
        const uint32_t u16 = qsa_defect::detail::load_warp_u16_from_u32x16(
            bptr + (load_v ? 64 : 0) + sub * 16, lane);
        const uint32_t meta_w = __ldg(bptr + 128 + sub * 2 + (load_v ? 1 : 0));
        const __half2 h2 = *reinterpret_cast<const __half2*>(&meta_w);
        const float2 f2 = __half22float2(h2);
        const float sc = (lane < 16) ? f2.x : f2.y;
        qsa_defect::detail::unpack8_lm2(u16, sc, out);
    }
}

// Optional donor Rolling FP16 Tail lookup (transforms into FMT's native dot-product space if hit).
template <LastKvStorageKind FMT>
__device__ __forceinline__ bool try_load_tail_token_vec8(
    const LastKvCacheView& cv,
    int logical_page, int tok_in_page, int hkv, int Hkv, int lane,
    bool load_v,
    float (&out)[8]
) {
    if constexpr (FMT == LastKvStorageKind::BF16 || FMT == LastKvStorageKind::K8V8) {
        return false;
    } else {
        if (cv.tail.tail_pages <= 0 || cv.tail.tail_page_ids == nullptr) return false;
        const int slot = logical_page & (cv.tail.tail_pages - 1);
        if (__ldg(cv.tail.tail_page_ids + slot) != logical_page) return false;
        const __half* base = (load_v ? cv.tail.V_tail : cv.tail.K_tail)
                           + ((static_cast<size_t>(slot) * Hkv + static_cast<size_t>(hkv)) * 512ULL
                              + static_cast<size_t>(tok_in_page)) * 256ULL
                           + lane * 8;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(base));
        const auto* hv = reinterpret_cast<const __half2*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f2 = __half22float2(hv[p]);
            out[2 * p + 0] = f2.x;
            out[2 * p + 1] = f2.y;
        }
        if constexpr (FMT == LastKvStorageKind::K4V4) {
            qsa_k4v4_detail::wht256_warp_8(out, lane, 1.0f);
        } else if constexpr (FMT == LastKvStorageKind::DEFECT) {
            qsa_defect::detail::apply_rademacher_8(out, lane * 8);
            qsa_defect::detail::wht128_half_warp_8(out, lane, 1.0f);
        }
        return true;
    }
}

template <LastKvStorageKind FMT>
__device__ __forceinline__ void load_kv_token_with_tail_vec8(
    const LastKvCacheView& cv,
    int logical_page, int tok_in_page, int hkv, int Hkv, int lane,
    bool load_v,
    float (&out)[8]
) {
    if (try_load_tail_token_vec8<FMT>(cv, logical_page, tok_in_page, hkv, Hkv, lane, load_v, out)) {
        return;
    }
    const int phys_page = __ldg(cv.page_tbl + logical_page);
    load_kv_token_vec8<FMT>(cv, phys_page, tok_in_page, hkv, Hkv, lane, load_v, out);
}

template <LastKvStorageKind FMT>
__device__ __forceinline__ void transform_to_kv_space(float (&v)[8], int lane) {
    if constexpr (FMT == LastKvStorageKind::K4V4) {
        qsa_k4v4_detail::wht256_warp_8(v, lane, 1.0f);
    } else if constexpr (FMT == LastKvStorageKind::DEFECT) {
        qsa_defect::detail::apply_rademacher_8(v, lane * 8);
        qsa_defect::detail::wht128_half_warp_8(v, lane, 1.0f);
    }
}

template <LastKvStorageKind FMT>
__device__ __forceinline__ void transform_from_kv_space(float (&v)[8], int lane) {
    if constexpr (FMT == LastKvStorageKind::K4V4) {
        qsa_k4v4_detail::wht256_warp_8(v, lane, 1.0f);
    } else if constexpr (FMT == LastKvStorageKind::DEFECT) {
        qsa_defect::detail::wht128_half_warp_8(v, lane, 1.0f);
        qsa_defect::detail::apply_rademacher_8(v, lane * 8);
    }
}

__device__ __forceinline__ void pack_f8_to_bf16x4(const float (&v)[8], uint4& dst) {
    auto* b = reinterpret_cast<__nv_bfloat162*>(&dst);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        b[p] = __floats2bfloat162_rn(v[2 * p + 0], v[2 * p + 1]);
    }
}

__device__ __forceinline__ void unpack_bf16x4_to_f8(const uint4& src, float (&v)[8]) {
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&src);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f2 = __bfloat1622float2(b[p]);
        v[2 * p + 0] = f2.x;
        v[2 * p + 1] = f2.y;
    }
}

} // namespace detail

// ============================================================================
// 1. Q-Only RMSNorm + Partial IMRoPE(64) for Pure-Donor 0-Byte Consumer Layers
//    Writes ZERO K/V cache bytes (skips K/V completely when own_cap_pages == 0).
// ============================================================================
template <int D = 256, int N_ROT = 64>
__global__ void __launch_bounds__(256, 4) qsa_q_only_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ QG_in, // [T, 2*Hq*D]
    __nv_bfloat16* __restrict__ Q_out,       // [T, Hq, D]
    const float* __restrict__ q_gamma,       // [D]
    const int32_t* __restrict__ pos_ids,     // [T]
    int T, int Hq, float rope_theta = 10000000.0f, float eps = 1e-6f
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= T || h >= Hq) return;
    const int tid = threadIdx.x;
    const int pos = pos_ids[t];
    const int C_q = Hq * D;
    const __nv_bfloat16* src = QG_in + static_cast<size_t>(t) * (2 * C_q) + h * D;

    __shared__ float sh_v[D];
    __shared__ float sh_r[8];
    const float x = __bfloat162float(src[tid]);
    float ss = detail::warp_reduce_sum(x * x);
    if ((tid & 31) == 0) sh_r[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < 8) ? sh_r[tid] : 0.0f;
        tot = detail::warp_reduce_sum(tot);
        if (tid == 0) sh_r[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    sh_v[tid] = x * sh_r[0] * q_gamma[tid];
    __syncthreads();

    float out_v = sh_v[tid];
    if (tid < N_ROT) {
        constexpr int kHalf = N_ROT >> 1;
        const int pi = (tid < kHalf) ? tid : (tid - kHalf);
        const double inv_f = qsa_defect::detail::rope_inv_freq_d64_f64(pi, rope_theta);
        float sn, cs;
        qsa_defect::detail::rope_sincos_2m_safe(pos, inv_f, sn, cs);
        const float x0 = sh_v[pi];
        const float x1 = sh_v[pi + kHalf];
        out_v = (tid < kHalf) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    }
    Q_out[(static_cast<size_t>(t) * Hq + h) * D + tid] = __float2bfloat16(out_v);
}

// ============================================================================
// 2A. Cross-Head Dual-Q Linear Projection + NoPE RMSNorm (`xhdual`)
//     Computes QN_u = RMSNorm(Q_nope) and QN_flat = Q_nope @ mk_nope[o_kv].
//     When !has_dyn, also fuses RoPE rotation and writes final Q_hi0, Q_hi1!
// ============================================================================
template <int D = 256, int ROPE_D = 64>
__global__ void __launch_bounds__(128, 4) lastkv_xhdual_q_linear_kernel(
    const __nv_bfloat16* __restrict__ Q_raw,     // [T, Hq, D]
    const float* __restrict__ mk_rope_a,         // [2, 2, 32] ([donor_i, o_kv, f])
    const float* __restrict__ mk_rope_b,         // [2, 2, 32]
    const __nv_bfloat16* __restrict__ mk_nope,   // [2, 192, 384] ([o_kv, nope_in, 2*nope_out])
    __nv_bfloat16* __restrict__ QN_u,            // [T, Hq, 192]
    float* __restrict__ QN_flat,                 // [T, Hq, 384]
    __nv_bfloat16* __restrict__ Q_hi0,           // [T, Hq, D] (written here if !write_qn_flat_only)
    __nv_bfloat16* __restrict__ Q_hi1,           // [T, Hq, D]
    int T, int Hq, bool write_qn_flat_only
) {
    constexpr int kHalfR = ROPE_D / 2;
    constexpr int kNopeD = D - ROPE_D; // 192
    const int row = blockIdx.x;
    if (row >= T * Hq) return;
    const int hq = row % Hq;
    const int g = Hq / 2;
    const int o_kv = hq / g;
    const int tid = threadIdx.x; // 0..127

    const __nv_bfloat16* q_row = Q_raw + static_cast<size_t>(row) * D;
    __shared__ float sh_qn[kNopeD];
    __shared__ float sh_red[4];

    float ss = 0.0f;
    for (int i = tid; i < kNopeD; i += 128) {
        const float v = __bfloat162float(q_row[ROPE_D + i]);
        sh_qn[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = detail::warp_reduce_sum(ss);
    if ((tid & 31) == 0) sh_red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < 4) ? sh_red[tid] : 0.0f;
        tot = detail::warp_reduce_sum(tot);
        if (tid == 0) sh_red[0] = rsqrtf(tot / static_cast<float>(kNopeD) + 1e-6f);
    }
    __syncthreads();

    const float inv_rms = sh_red[0];
    if (QN_u != nullptr) {
        __nv_bfloat16* qnu_row = QN_u + static_cast<size_t>(row) * kNopeD;
        for (int i = tid; i < kNopeD; i += 128) {
            qnu_row[i] = __float2bfloat16(sh_qn[i] * inv_rms);
        }
    }

    // 384 outputs / 128 threads = exact 3 outputs per thread: c0=tid, c1=tid+128, c2=tid+256
    const __nv_bfloat16* mk_base = mk_nope + static_cast<size_t>(o_kv) * (kNopeD * 2 * kNopeD);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    for (int k = 0; k < kNopeD; ++k) {
        const float xk = sh_qn[k];
        const __nv_bfloat16* wrow = mk_base + static_cast<size_t>(k) * (2 * kNopeD);
        acc0 = fmaf(xk, __bfloat162float(wrow[tid]), acc0);
        acc1 = fmaf(xk, __bfloat162float(wrow[tid + 128]), acc1);
        acc2 = fmaf(xk, __bfloat162float(wrow[tid + 256]), acc2);
    }

    if (write_qn_flat_only) {
        float* qnf = QN_flat + static_cast<size_t>(row) * (2 * kNopeD);
        qnf[tid]       = acc0;
        qnf[tid + 128] = acc1;
        qnf[tid + 256] = acc2;
        return;
    }

    __nv_bfloat16* hi0 = Q_hi0 + static_cast<size_t>(row) * D;
    __nv_bfloat16* hi1 = Q_hi1 + static_cast<size_t>(row) * D;
    if (tid < kHalfR) {
        const float q0 = __bfloat162float(q_row[tid]);
        const float q1 = __bfloat162float(q_row[kHalfR + tid]);
        const float a0 = mk_rope_a[(0 * 2 + o_kv) * kHalfR + tid];
        const float b0 = mk_rope_b[(0 * 2 + o_kv) * kHalfR + tid];
        const float a1 = mk_rope_a[(1 * 2 + o_kv) * kHalfR + tid];
        const float b1 = mk_rope_b[(1 * 2 + o_kv) * kHalfR + tid];
        hi0[tid]          = __float2bfloat16(a0 * q0 + b0 * q1);
        hi0[kHalfR + tid] = __float2bfloat16(-b0 * q0 + a0 * q1);
        hi1[tid]          = __float2bfloat16(a1 * q0 + b1 * q1);
        hi1[kHalfR + tid] = __float2bfloat16(-b1 * q0 + a1 * q1);
    }
    auto store_nope = [&](int c, float v) {
        if (c < kNopeD) hi0[ROPE_D + c] = __float2bfloat16(v);
        else            hi1[ROPE_D + (c - kNopeD)] = __float2bfloat16(v);
    };
    store_nope(tid, acc0);
    store_nope(tid + 128, acc1);
    store_nope(tid + 256, acc2);
}

// ============================================================================
// 2B. Bounded Nonlinear Gated SwiGLU DynQ + RoPE Pack Kernel (`R = 128`)
//     QN_flat += tanh( (SiLU(QN_u @ W1) * (QN_u @ W3)) @ W2 ) * RMS(QN_flat)
// ============================================================================
template <int D = 256, int ROPE_D = 64>
__global__ void __launch_bounds__(128, 4) lastkv_xhdual_dynq_pack_kernel(
    const __nv_bfloat16* __restrict__ Q_raw,     // [T, Hq, D]
    const __nv_bfloat16* __restrict__ QN_u,      // [T, Hq, 192]
    const float* __restrict__ QN_flat,           // [T, Hq, 384]
    const float* __restrict__ mk_rope_a,         // [2, 2, 32]
    const float* __restrict__ mk_rope_b,         // [2, 2, 32]
    const __nv_bfloat16* __restrict__ dynq_w1,   // [Hq, 192, R]
    const __nv_bfloat16* __restrict__ dynq_w3,   // [Hq, 192, R]
    const __nv_bfloat16* __restrict__ dynq_w2,   // [Hq, R, 384]
    __nv_bfloat16* __restrict__ Q_hi0,           // [T, Hq, D]
    __nv_bfloat16* __restrict__ Q_hi1,           // [T, Hq, D]
    int T, int Hq, int R
) {
    constexpr int kHalfR = ROPE_D / 2;
    constexpr int kNopeD = D - ROPE_D; // 192
    const int row = blockIdx.x;
    if (row >= T * Hq) return;
    const int hq = row % Hq;
    const int g = Hq / 2;
    const int o_kv = hq / g;
    const int tid = threadIdx.x; // 0..127

    __shared__ float sh_qnu[kNopeD];
    __shared__ float sh_act[256]; // supports R <= 256
    __shared__ float sh_red[4];

    const __nv_bfloat16* qnu_row = QN_u + static_cast<size_t>(row) * kNopeD;
    for (int i = tid; i < kNopeD; i += 128) {
        sh_qnu[i] = __bfloat162float(qnu_row[i]);
    }
    __syncthreads();

    const __nv_bfloat16* w1_h = dynq_w1 + static_cast<size_t>(hq) * (kNopeD * R);
    const __nv_bfloat16* w3_h = dynq_w3 + static_cast<size_t>(hq) * (kNopeD * R);
    for (int r = tid; r < R; r += 128) {
        float h1 = 0.0f, h3 = 0.0f;
        for (int k = 0; k < kNopeD; ++k) {
            const float xk = sh_qnu[k];
            h1 = fmaf(xk, __bfloat162float(w1_h[static_cast<size_t>(k) * R + r]), h1);
            h3 = fmaf(xk, __bfloat162float(w3_h[static_cast<size_t>(k) * R + r]), h3);
        }
        sh_act[r] = detail::silu_f32(h1) * h3;
    }

    // Load QN_flat[0..383] and compute RMS(QN_flat)
    const float* qnf = QN_flat + static_cast<size_t>(row) * (2 * kNopeD);
    const float n0 = qnf[tid];
    const float n1 = qnf[tid + 128];
    const float n2 = qnf[tid + 256];
    float ss = n0 * n0 + n1 * n1 + n2 * n2;
    ss = detail::warp_reduce_sum(ss);
    if ((tid & 31) == 0) sh_red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < 4) ? sh_red[tid] : 0.0f;
        tot = detail::warp_reduce_sum(tot);
        if (tid == 0) sh_red[0] = sqrtf(tot / static_cast<float>(2 * kNopeD) + 1e-6f);
    }
    __syncthreads();

    const float qn_rms = sh_red[0];
    const __nv_bfloat16* w2_h = dynq_w2 + static_cast<size_t>(hq) * (R * 2 * kNopeD);
    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f;
    for (int r = 0; r < R; ++r) {
        const float ar = sh_act[r];
        const __nv_bfloat16* wrow = w2_h + static_cast<size_t>(r) * (2 * kNopeD);
        dq0 = fmaf(ar, __bfloat162float(wrow[tid]), dq0);
        dq1 = fmaf(ar, __bfloat162float(wrow[tid + 128]), dq1);
        dq2 = fmaf(ar, __bfloat162float(wrow[tid + 256]), dq2);
    }

    __nv_bfloat16* hi0 = Q_hi0 + static_cast<size_t>(row) * D;
    __nv_bfloat16* hi1 = Q_hi1 + static_cast<size_t>(row) * D;
    if (tid < kHalfR) {
        const __nv_bfloat16* q_row = Q_raw + static_cast<size_t>(row) * D;
        const float q0 = __bfloat162float(q_row[tid]);
        const float q1 = __bfloat162float(q_row[kHalfR + tid]);
        const float a0 = mk_rope_a[(0 * 2 + o_kv) * kHalfR + tid];
        const float b0 = mk_rope_b[(0 * 2 + o_kv) * kHalfR + tid];
        const float a1 = mk_rope_a[(1 * 2 + o_kv) * kHalfR + tid];
        const float b1 = mk_rope_b[(1 * 2 + o_kv) * kHalfR + tid];
        hi0[tid]          = __float2bfloat16(a0 * q0 + b0 * q1);
        hi0[kHalfR + tid] = __float2bfloat16(-b0 * q0 + a0 * q1);
        hi1[tid]          = __float2bfloat16(a1 * q0 + b1 * q1);
        hi1[kHalfR + tid] = __float2bfloat16(-b1 * q0 + a1 * q1);
    }
    auto store_nope = [&](int c, float base_v, float d_v) {
        const float v = base_v + detail::tanh_clamped(d_v) * qn_rms;
        if (c < kNopeD) hi0[ROPE_D + c] = __float2bfloat16(v);
        else            hi1[ROPE_D + (c - kNopeD)] = __float2bfloat16(v);
    };
    store_nope(tid,       n0, dq0);
    store_nope(tid + 128, n1, dq1);
    store_nope(tid + 256, n2, dq2);
}

// ============================================================================
// 2C. Per-Head Dual-Q Projection (`Q_past = Q @ M_k^T`, non-xhdual mode)
//     Supports EITHER full [H_kv, D, D] M_k OR RoPE-equivariant [H_kv, half_r] + [H_kv, nope_d, nope_d].
// ============================================================================
template <int D = 256>
__global__ void __launch_bounds__(128, 4) lastkv_perhead_dual_q_kernel(
    const __nv_bfloat16* __restrict__ Q_raw, // [T, Hq, D]
    const __nv_bfloat16* __restrict__ M_k,   // [Hkv, D, D] row-major (Q_past[d] = dot(Q, M_k[hkv, d, :]))
    __nv_bfloat16* __restrict__ Q_past,      // [T, Hq, D]
    int T, int Hq, int Hkv
) {
    const int row = blockIdx.x;
    if (row >= T * Hq) return;
    const int hq = row % Hq;
    const int g = Hq / Hkv;
    const int hkv = hq / g;
    const int tid = threadIdx.x; // 0..127 -> computes dims tid and tid+128

    __shared__ float sh_q[D];
    const __nv_bfloat16* qr = Q_raw + static_cast<size_t>(row) * D;
    sh_q[tid]       = __bfloat162float(qr[tid]);
    sh_q[tid + 128] = __bfloat162float(qr[tid + 128]);
    __syncthreads();

    const __nv_bfloat16* mk_h = M_k + static_cast<size_t>(hkv) * (D * D);
    const __nv_bfloat16* r0 = mk_h + static_cast<size_t>(tid) * D;
    const __nv_bfloat16* r1 = mk_h + static_cast<size_t>(tid + 128) * D;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = 0; k < D; ++k) {
        const float qk = sh_q[k];
        a0 = fmaf(qk, __bfloat162float(r0[k]), a0);
        a1 = fmaf(qk, __bfloat162float(r1[k]), a1);
    }
    __nv_bfloat16* dst = Q_past + static_cast<size_t>(row) * D;
    dst[tid]       = __float2bfloat16(a0);
    dst[tid + 128] = __float2bfloat16(a1);
}

// ============================================================================
// 3. Unified Multi-Format Online-Softmax LastKV Attention Kernel
//    1 warp (32 lanes x 8 dims/lane = 256 dims) per (t, hq, split), 4 warps/CTA.
//    Composes with ALL 5 KV formats (BF16, K8V8, K4V4, NVFP4, DEFECT) + Tail.
// ============================================================================
template <LastKvStorageKind FMT, bool XHDUAL, int D = 256>
__global__ void __launch_bounds__(128, 3) lastkv_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ Q_raw,         // [T, Hq, D]
    const __nv_bfloat16* __restrict__ Q_hi0,         // [T, Hq, D] (or Q_past when !XHDUAL)
    const __nv_bfloat16* __restrict__ Q_hi1,         // [T, Hq, D] (unused when !XHDUAL)
    LastKvCacheView                   own_kv,        // Consumer's O(1) own KV (null/unused if own_cap_pages == 0)
    LastKvCacheView                   donor_kv,      // Shared immutable Donor KV (e.g. L27)
    const int32_t* __restrict__       pos_ids,       // [T]
    const int32_t* __restrict__       sparse_blocks, // [T, B_budget] 4-tok block IDs (nullptr => dense causal)
    int                               B_budget,
    const float* __restrict__         alpha_k,       // [Hkv] (nullable when prev_chunk_mode == 1)
    const float* __restrict__         alpha_v,       // [Hkv]
    LastKvZoneConfig                  zone,
    float* __restrict__               part_own,      // [splits, T, Hq, D] (used if splits > 1)
    float* __restrict__               part_h0,       // [splits, T, Hq, D]
    float* __restrict__               part_h1,       // [splits, T, Hq, D]
    float* __restrict__               part_lse,      // [splits, T, Hq]
    __nv_bfloat16* __restrict__       out_own,       // [T, Hq, D] (used if splits == 1)
    __nv_bfloat16* __restrict__       out_h0,        // [T, Hq, D]
    __nv_bfloat16* __restrict__       out_h1,        // [T, Hq, D]
    int T, int Hq, int Hkv, int num_splits, float scale
) {
    const int t        = blockIdx.x;
    const int hq_base  = blockIdx.y * 4;
    const int split_id = blockIdx.z;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int hq       = hq_base + warp;
    if (t >= T || hq >= Hq) return;

    const int g    = Hq / Hkv;
    const int o_kv = hq / g;
    const int q_pos = pos_ids[t];
    // Read batch_start_pos dynamically from device memory (`pos_ids[0]`) so CUDA Graphs
    // captured at cur_pos=0 remain 100% exact as positions advance (no host-scalar freeze!).
    const int batch_start_pos = pos_ids[0];
    const int total_blks = (q_pos + 4) >> 2;
    // Exact parity with upstream Qwen4 LastKV (`keep_own_indexer=true`):
    // Qwen4's own QSA indexer scores ALL 0..q_pos 4-tok blocks (sink + distant + recent window +
    // current chunk, always preserving the self-block) into top-K `B_budget` (512 blocks = 2048 tok),
    // and each selected block is routed dynamically below to `own_kv` vs `donor_kv`.
    const bool use_sparse = (sparse_blocks != nullptr && B_budget > 0 && total_blks > B_budget);
    const int n_blks = use_sparse ? B_budget : total_blks;
    const int32_t* sp_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * B_budget) : nullptr;

    // Zone cuts (exact parity with LastKV 3-mode logic)
    int own_cut = 0;
    int prev_cut = 0;
    const bool has_own_kv = (zone.own_cap_pages > 0);
    if (!has_own_kv) {
        own_cut  = q_pos + 1; // pure-donor mode: no token is_cur
        prev_cut = q_pos + 1;
    } else if (zone.prev_chunk_mode == 0) {
        own_cut  = (zone.chunk_size > 0) ? ((q_pos / zone.chunk_size) * zone.chunk_size) : (q_pos + 1);
        prev_cut = (zone.chunk_size > 0) ? max(own_cut - zone.chunk_size, 0) : own_cut;
    } else if (zone.prev_chunk_mode == 1) {
        own_cut  = (zone.chunk_size > 0) ? max(q_pos - zone.chunk_size + 1, 0) : (q_pos + 1);
        prev_cut = own_cut;
    } else {
        own_cut  = (zone.chunk_size > 0) ? max(q_pos - zone.chunk_size + 1, 0) : (q_pos + 1);
        prev_cut = (zone.chunk_size > 0) ? max(q_pos - 2 * zone.chunk_size + 1, 0) : own_cut;
    }

    const float ak = (zone.prev_chunk_mode != 1 && alpha_k != nullptr) ? alpha_k[o_kv] : 0.0f;
    const float av = (zone.prev_chunk_mode != 1 && alpha_v != nullptr) ? alpha_v[o_kv] : 0.0f;

    // Load Q, Q_hi0, (Q_hi1) and transform into KV format's native dot-product space ONCE!
    // Store packed in BF16x2 (uint4 = 4 regs each) to keep register pressure tiny -> 0 B spills!
    const size_t q_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
    uint4 q_own_u4, q_h0_u4, q_h1_u4;
    {
        float tmp[8];
        detail::unpack_bf16x4_to_f8(__ldg(reinterpret_cast<const uint4*>(Q_raw + q_off)), tmp);
        detail::transform_to_kv_space<FMT>(tmp, lane);
        detail::pack_f8_to_bf16x4(tmp, q_own_u4);

        detail::unpack_bf16x4_to_f8(__ldg(reinterpret_cast<const uint4*>(Q_hi0 + q_off)), tmp);
        detail::transform_to_kv_space<FMT>(tmp, lane);
        detail::pack_f8_to_bf16x4(tmp, q_h0_u4);

        if constexpr (XHDUAL) {
            detail::unpack_bf16x4_to_f8(__ldg(reinterpret_cast<const uint4*>(Q_hi1 + q_off)), tmp);
            detail::transform_to_kv_space<FMT>(tmp, lane);
            detail::pack_f8_to_bf16x4(tmp, q_h1_u4);
        } else {
            q_h1_u4 = make_uint4(0, 0, 0, 0);
        }
    }

    float acc_own[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_h0[8]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_h1[8]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_i = -1.0e20f;
    float l_i = 0.0f;

    auto dot_u4_f8 = [&](const uint4& q_u4, const float (&kv)[8]) -> float {
        const auto* b = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
        float s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 qf = __bfloat1622float2(b[p]);
            s = fmaf(qf.x, kv[2 * p + 0], s);
            s = fmaf(qf.y, kv[2 * p + 1], s);
        }
        return detail::warp_reduce_sum(s);
    };

    const int blk_per_split = (n_blks + num_splits - 1) / num_splits;
    const int b_beg = split_id * blk_per_split;
    const int b_end = min(n_blks, b_beg + blk_per_split);

    for (int bi = b_beg; bi < b_end; ++bi) {
        const int blk_id = use_sparse ? sp_row[bi] : bi;
        if (blk_id < 0) continue;
        const int base_pos = blk_id << 2;
        if (base_pos > q_pos) continue;
        const int max_sub = min(4, q_pos - base_pos + 1);
        const int lp = base_pos >> 9;

        for (int sub = 0; sub < max_sub; ++sub) {
            const int tok_pos = base_pos + sub;
            const int tok_in_page = tok_pos & 511;

            bool is_cur = false;
            if (has_own_kv) {
                is_cur = (tok_pos >= own_cut);
                if (zone.donor_after_consumer && tok_pos >= batch_start_pos) is_cur = true;
                if (zone.sink_tokens > 0 && tok_pos < zone.sink_tokens) is_cur = true;
            }
            const bool is_prev = (has_own_kv && zone.prev_chunk_mode != 1 && !is_cur && tok_pos >= prev_cut);

            float kv_buf[8];
            float score = 0.0f;
            if (is_cur) {
                detail::load_kv_token_with_tail_vec8<FMT>(own_kv, lp, tok_in_page, o_kv, Hkv, lane, false, kv_buf);
                score = dot_u4_f8(q_own_u4, kv_buf) * scale;
            } else if (!is_prev) {
                if constexpr (XHDUAL) {
                    detail::load_kv_token_with_tail_vec8<FMT>(donor_kv, lp, tok_in_page, 0, Hkv, lane, false, kv_buf);
                    const float s0 = dot_u4_f8(q_h0_u4, kv_buf);
                    detail::load_kv_token_with_tail_vec8<FMT>(donor_kv, lp, tok_in_page, 1, Hkv, lane, false, kv_buf);
                    const float s1 = dot_u4_f8(q_h1_u4, kv_buf);
                    score = (s0 + s1) * scale;
                } else {
                    detail::load_kv_token_with_tail_vec8<FMT>(donor_kv, lp, tok_in_page, o_kv, Hkv, lane, false, kv_buf);
                    score = dot_u4_f8(q_h0_u4, kv_buf) * scale;
                }
            } else {
                detail::load_kv_token_with_tail_vec8<FMT>(own_kv, lp, tok_in_page, o_kv, Hkv, lane, false, kv_buf);
                const float s_own = dot_u4_f8(q_own_u4, kv_buf);
                float s_don = 0.0f;
                if constexpr (XHDUAL) {
                    detail::load_kv_token_with_tail_vec8<FMT>(donor_kv, lp, tok_in_page, 0, Hkv, lane, false, kv_buf);
                    s_don = dot_u4_f8(q_h0_u4, kv_buf);
                    detail::load_kv_token_with_tail_vec8<FMT>(donor_kv, lp, tok_in_page, 1, Hkv, lane, false, kv_buf);
                    s_don += dot_u4_f8(q_h1_u4, kv_buf);
                } else {
                    detail::load_kv_token_with_tail_vec8<FMT>(donor_kv, lp, tok_in_page, o_kv, Hkv, lane, false, kv_buf);
                    s_don = dot_u4_f8(q_h0_u4, kv_buf);
                }
                score = ((1.0f - ak) * s_don + ak * s_own) * scale;
            }

            // Online softmax update
            const float m_new = fmaxf(m_i, score);
            const float alpha = __expf(m_i - m_new);
            const float prob  = __expf(score - m_new);
            l_i = l_i * alpha + prob;
            m_i = m_new;

            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                acc_own[c] *= alpha;
                acc_h0[c]  *= alpha;
                if constexpr (XHDUAL) acc_h1[c] *= alpha;
            }

            if (is_cur) {
                detail::load_kv_token_with_tail_vec8<FMT>(own_kv, lp, tok_in_page, o_kv, Hkv, lane, true, kv_buf);
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc_own[c] = fmaf(prob, kv_buf[c], acc_own[c]);
            } else if (!is_prev) {
                if constexpr (XHDUAL) {
                    detail::load_kv_token_with_tail_vec8<FMT>(donor_kv, lp, tok_in_page, 0, Hkv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) acc_h0[c] = fmaf(prob, kv_buf[c], acc_h0[c]);
                    detail::load_kv_token_with_tail_vec8<FMT>(donor_kv, lp, tok_in_page, 1, Hkv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) acc_h1[c] = fmaf(prob, kv_buf[c], acc_h1[c]);
                } else {
                    detail::load_kv_token_with_tail_vec8<FMT>(donor_kv, lp, tok_in_page, o_kv, Hkv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) acc_h0[c] = fmaf(prob, kv_buf[c], acc_h0[c]);
                }
            } else {
                const float p_own = av * prob;
                const float p_don = (1.0f - av) * prob;
                detail::load_kv_token_with_tail_vec8<FMT>(own_kv, lp, tok_in_page, o_kv, Hkv, lane, true, kv_buf);
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc_own[c] = fmaf(p_own, kv_buf[c], acc_own[c]);
                if constexpr (XHDUAL) {
                    detail::load_kv_token_with_tail_vec8<FMT>(donor_kv, lp, tok_in_page, 0, Hkv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) acc_h0[c] = fmaf(p_don, kv_buf[c], acc_h0[c]);
                    detail::load_kv_token_with_tail_vec8<FMT>(donor_kv, lp, tok_in_page, 1, Hkv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) acc_h1[c] = fmaf(p_don, kv_buf[c], acc_h1[c]);
                } else {
                    detail::load_kv_token_with_tail_vec8<FMT>(donor_kv, lp, tok_in_page, o_kv, Hkv, lane, true, kv_buf);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) acc_h0[c] = fmaf(p_don, kv_buf[c], acc_h0[c]);
                }
            }
        }
    }

    // Normalize & invert orthogonal KV rotation back to original space!
    const bool has_val = (l_i > 0.0f);
    const float inv_l = has_val ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        acc_own[c] *= inv_l;
        acc_h0[c]  *= inv_l;
        if constexpr (XHDUAL) acc_h1[c] *= inv_l;
    }
    detail::transform_from_kv_space<FMT>(acc_own, lane);
    detail::transform_from_kv_space<FMT>(acc_h0, lane);
    if constexpr (XHDUAL) detail::transform_from_kv_space<FMT>(acc_h1, lane);

    if (num_splits == 1) {
        const size_t dst_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
        uint4 u_own, u_h0, u_h1;
        detail::pack_f8_to_bf16x4(acc_own, u_own);
        detail::pack_f8_to_bf16x4(acc_h0,  u_h0);
        *reinterpret_cast<uint4*>(out_own + dst_off) = u_own;
        *reinterpret_cast<uint4*>(out_h0  + dst_off) = u_h0;
        if constexpr (XHDUAL) {
            detail::pack_f8_to_bf16x4(acc_h1, u_h1);
            *reinterpret_cast<uint4*>(out_h1 + dst_off) = u_h1;
        }
    } else {
        const size_t p_row = (static_cast<size_t>(split_id) * T + t) * Hq + hq;
        if (lane == 0) {
            part_lse[p_row] = has_val ? (m_i + __logf(l_i)) : -1.0e30f;
        }
        const size_t p_off = p_row * D + lane * 8;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            part_own[p_off + c] = acc_own[c];
            part_h0[p_off + c]  = acc_h0[c];
            if constexpr (XHDUAL) part_h1[p_off + c] = acc_h1[c];
        }
    }
}

// ============================================================================
// 3B. Split-K LSE Reduction Kernel (merges num_splits > 1 -> out_own/out_h0/out_h1)
// ============================================================================
template <bool XHDUAL, int D = 256>
__global__ void __launch_bounds__(128, 4) lastkv_attn_reduce_kernel(
    const float* __restrict__   part_own, // [splits, T, Hq, D]
    const float* __restrict__   part_h0,  // [splits, T, Hq, D]
    const float* __restrict__   part_h1,  // [splits, T, Hq, D]
    const float* __restrict__   part_lse, // [splits, T, Hq]
    __nv_bfloat16* __restrict__ out_own,  // [T, Hq, D]
    __nv_bfloat16* __restrict__ out_h0,   // [T, Hq, D]
    __nv_bfloat16* __restrict__ out_h1,   // [T, Hq, D]
    int T, int Hq, int num_splits
) {
    const int row = blockIdx.x;
    if (row >= T * Hq) return;
    const int tid = threadIdx.x; // 0..127 -> dims tid and tid+128

    __shared__ float sh_w[kLastKvMaxSplits];
    __shared__ float sh_inv_d;
    if (tid == 0) {
        float m_max = -1.0e29f;
        for (int s = 0; s < num_splits; ++s) {
            const float lse = part_lse[static_cast<size_t>(s) * (T * Hq) + row];
            if (lse > m_max) m_max = lse;
        }
        float denom = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float lse = part_lse[static_cast<size_t>(s) * (T * Hq) + row];
            const float w = (lse > -1.0e28f) ? __expf(lse - m_max) : 0.0f;
            sh_w[s] = w;
            denom += w;
        }
        sh_inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();

    const float inv_d = sh_inv_d;
    float o0 = 0.0f, o1 = 0.0f;
    float h0_0 = 0.0f, h0_1 = 0.0f;
    float h1_0 = 0.0f, h1_1 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float w = sh_w[s];
        if (w == 0.0f) continue;
        const size_t base = (static_cast<size_t>(s) * (T * Hq) + row) * D;
        o0   = fmaf(w, part_own[base + tid], o0);
        o1   = fmaf(w, part_own[base + tid + 128], o1);
        h0_0 = fmaf(w, part_h0[base + tid], h0_0);
        h0_1 = fmaf(w, part_h0[base + tid + 128], h0_1);
        if constexpr (XHDUAL) {
            h1_0 = fmaf(w, part_h1[base + tid], h1_0);
            h1_1 = fmaf(w, part_h1[base + tid + 128], h1_1);
        }
    }
    const size_t dst = static_cast<size_t>(row) * D;
    out_own[dst + tid]       = __float2bfloat16(o0 * inv_d);
    out_own[dst + tid + 128] = __float2bfloat16(o1 * inv_d);
    out_h0[dst + tid]        = __float2bfloat16(h0_0 * inv_d);
    out_h0[dst + tid + 128]  = __float2bfloat16(h0_1 * inv_d);
    if constexpr (XHDUAL) {
        out_h1[dst + tid]       = __float2bfloat16(h1_0 * inv_d);
        out_h1[dst + tid + 128] = __float2bfloat16(h1_1 * inv_d);
    }
}

// ============================================================================
// 4A. Cross-Head Dual-V Combine + Bounded DynO + Sigmoid Gate + Optional WHT-64
// ============================================================================
template <bool FUSE_H64_ROT, int D = 256, int ROPE_D = 64>
__global__ void __launch_bounds__(128, 4) lastkv_xhdual_combine_gate_kernel(
    const __nv_bfloat16* __restrict__ out_own,    // [T, Hq, D]
    const __nv_bfloat16* __restrict__ out_h0,     // [T, Hq, D]
    const __nv_bfloat16* __restrict__ out_h1,     // [T, Hq, D]
    const __nv_bfloat16* __restrict__ QN_u,       // [T, Hq, 192] (nullable when !has_dyno)
    const __nv_bfloat16* __restrict__ mv,         // [2, 512, 256] ([o_kv, 2*D, D])
    const __nv_bfloat16* __restrict__ dyno_w1,    // [Hq, 512, R]
    const __nv_bfloat16* __restrict__ dyno_wq,    // [Hq, 192, R]
    const __nv_bfloat16* __restrict__ dyno_w2,    // [Hq, R, 256]
    const __nv_bfloat16* __restrict__ gate,       // [T, gate_row_stride] (gate at hq*D)
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y_out,            // [T, Hq, D] BF16 (or __half* WHT-64 if FUSE_H64_ROT)
    int T, int Hq, int R, bool has_dyno
) {
    constexpr int kNopeD = D - ROPE_D; // 192
    const int row = blockIdx.x;
    if (row >= T * Hq) return;
    const int t  = row / Hq;
    const int hq = row % Hq;
    const int g  = Hq / 2;
    const int o_kv = hq / g;
    const int tid = threadIdx.x; // 0..127

    __shared__ float sh_oh[2 * D];   // 512 floats (2 KB)
    __shared__ float sh_qnu[kNopeD]; // 192 floats (768 B)
    __shared__ float sh_gact[256];   // up to R <= 256 (1 KB), reused for WHT-64 epilogue staging
    __shared__ float sh_red[4];

    const size_t base = static_cast<size_t>(row) * D;
    const __nv_bfloat16* oh0_r = out_h0 + base;
    const __nv_bfloat16* oh1_r = out_h1 + base;
    sh_oh[tid]           = __bfloat162float(oh0_r[tid]);
    sh_oh[tid + 128]     = __bfloat162float(oh0_r[tid + 128]);
    sh_oh[D + tid]       = __bfloat162float(oh1_r[tid]);
    sh_oh[D + tid + 128] = __bfloat162float(oh1_r[tid + 128]);
    __syncthreads();

    // O_lin = [out_h0, out_h1] @ mv[o_kv]
    const __nv_bfloat16* mv_base = mv + static_cast<size_t>(o_kv) * (2 * D * D);
    float olin0 = 0.0f, olin1 = 0.0f;
    for (int k = 0; k < 2 * D; ++k) {
        const float xk = sh_oh[k];
        const __nv_bfloat16* wrow = mv_base + static_cast<size_t>(k) * D;
        olin0 = fmaf(xk, __bfloat162float(wrow[tid]), olin0);
        olin1 = fmaf(xk, __bfloat162float(wrow[tid + 128]), olin1);
    }

    float comb0 = __bfloat162float(out_own[base + tid]) + olin0;
    float comb1 = __bfloat162float(out_own[base + tid + 128]) + olin1;

    if (has_dyno && dyno_w2 != nullptr && R > 0) {
        // Compute RMSNorm(OH) in-place in sh_oh
        float ss_oh = sh_oh[tid] * sh_oh[tid]
                    + sh_oh[tid + 128] * sh_oh[tid + 128]
                    + sh_oh[D + tid] * sh_oh[D + tid]
                    + sh_oh[D + tid + 128] * sh_oh[D + tid + 128];
        ss_oh = detail::warp_reduce_sum(ss_oh);
        if ((tid & 31) == 0) sh_red[tid >> 5] = ss_oh;
        __syncthreads();
        if (tid < 32) {
            float tot = (tid < 4) ? sh_red[tid] : 0.0f;
            tot = detail::warp_reduce_sum(tot);
            if (tid == 0) sh_red[0] = rsqrtf(tot / static_cast<float>(2 * D) + 1e-6f);
        }
        __syncthreads();
        const float inv_oh = sh_red[0];
        sh_oh[tid]           *= inv_oh;
        sh_oh[tid + 128]     *= inv_oh;
        sh_oh[D + tid]       *= inv_oh;
        sh_oh[D + tid + 128] *= inv_oh;

        const __nv_bfloat16* qnu_r = QN_u + static_cast<size_t>(row) * kNopeD;
        for (int i = tid; i < kNopeD; i += 128) {
            sh_qnu[i] = __bfloat162float(qnu_r[i]);
        }
        __syncthreads();

        // Compute g1 = silu(oh_u @ dyno_w1) and gq = qn_u @ dyno_wq for all r in [0..R)
        const __nv_bfloat16* dw1_h = dyno_w1 + static_cast<size_t>(hq) * (2 * D * R);
        const __nv_bfloat16* dwq_h = dyno_wq + static_cast<size_t>(hq) * (kNopeD * R);
        for (int r = tid; r < R; r += 128) {
            float g1 = 0.0f, gq = 0.0f;
            for (int k = 0; k < 2 * D; ++k) {
                g1 = fmaf(sh_oh[k], __bfloat162float(dw1_h[static_cast<size_t>(k) * R + r]), g1);
            }
            for (int k = 0; k < kNopeD; ++k) {
                gq = fmaf(sh_qnu[k], __bfloat162float(dwq_h[static_cast<size_t>(k) * R + r]), gq);
            }
            sh_gact[r] = detail::silu_f32(g1) * gq;
        }

        // Compute ol_rms over O_lin[0..255]
        float ss_ol = olin0 * olin0 + olin1 * olin1;
        ss_ol = detail::warp_reduce_sum(ss_ol);
        if ((tid & 31) == 0) sh_red[tid >> 5] = ss_ol;
        __syncthreads();
        if (tid < 32) {
            float tot = (tid < 4) ? sh_red[tid] : 0.0f;
            tot = detail::warp_reduce_sum(tot);
            if (tid == 0) sh_red[0] = sqrtf(tot / static_cast<float>(D) + 1e-6f);
        }
        __syncthreads();

        const float ol_rms = sh_red[0];
        const __nv_bfloat16* dw2_h = dyno_w2 + static_cast<size_t>(hq) * (R * D);
        float do0 = 0.0f, do1 = 0.0f;
        for (int r = 0; r < R; ++r) {
            const float gr = sh_gact[r];
            const __nv_bfloat16* wrow = dw2_h + static_cast<size_t>(r) * D;
            do0 = fmaf(gr, __bfloat162float(wrow[tid]), do0);
            do1 = fmaf(gr, __bfloat162float(wrow[tid + 128]), do1);
        }
        comb0 += detail::tanh_clamped(do0) * ol_rms;
        comb1 += detail::tanh_clamped(do1) * ol_rms;
    }

    if (gate != nullptr) {
        const size_t g_base = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D)
            : base;
        const float g0 = __bfloat162float(gate[g_base + tid]);
        const float g1 = __bfloat162float(gate[g_base + tid + 128]);
        comb0 *= 1.0f / (1.0f + __expf(-g0));
        comb1 *= 1.0f / (1.0f + __expf(-g1));
    }

    if constexpr (!FUSE_H64_ROT) {
        Y_out[base + tid]       = __float2bfloat16(comb0);
        Y_out[base + tid + 128] = __float2bfloat16(comb1);
    } else {
        // Stage [256] into sh_gact so each warp (4 warps x 32 lanes x 2 elems = 256) owns one 64-dim block!
        __syncthreads();
        sh_gact[tid]       = comb0;
        sh_gact[tid + 128] = comb1;
        __syncthreads();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int d0   = warp * 64 + lane * 2;
        float v0 = sh_gact[d0];
        float v1 = sh_gact[d0 + 1];
        qsa_k4v4_detail::wht64_warp_2_unscaled(v0, v1, lane);
        *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(Y_out) + base + d0) =
            __floats2half2_rn(v0 * 0.125f, v1 * 0.125f);
    }
}

// ============================================================================
// 4B. Per-Head Dual-V Combine + Sigmoid Gate + Optional WHT-64 (`O_own + O_donor @ M_v`)
// ============================================================================
template <bool FUSE_H64_ROT, int D = 256>
__global__ void __launch_bounds__(128, 4) lastkv_perhead_combine_gate_kernel(
    const __nv_bfloat16* __restrict__ out_own, // [T, Hq, D]
    const __nv_bfloat16* __restrict__ out_don, // [T, Hq, D]
    const __nv_bfloat16* __restrict__ M_v,     // [Hkv, D, D] row-major (O_don @ M_v)
    const __nv_bfloat16* __restrict__ gate,    // [T, gate_row_stride]
    int gate_row_stride,
    __nv_bfloat16* __restrict__ Y_out,         // [T, Hq, D] BF16 (or __half* WHT-64)
    int T, int Hq, int Hkv
) {
    const int row = blockIdx.x;
    if (row >= T * Hq) return;
    const int t   = row / Hq;
    const int hq  = row % Hq;
    const int hkv = hq / (Hq / Hkv);
    const int tid = threadIdx.x;

    __shared__ float sh_od[D];
    const size_t base = static_cast<size_t>(row) * D;
    sh_od[tid]       = __bfloat162float(out_don[base + tid]);
    sh_od[tid + 128] = __bfloat162float(out_don[base + tid + 128]);
    __syncthreads();

    const __nv_bfloat16* mv_h = M_v + static_cast<size_t>(hkv) * (D * D);
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = 0; k < D; ++k) {
        const float ok = sh_od[k];
        const __nv_bfloat16* wrow = mv_h + static_cast<size_t>(k) * D;
        a0 = fmaf(ok, __bfloat162float(wrow[tid]), a0);
        a1 = fmaf(ok, __bfloat162float(wrow[tid + 128]), a1);
    }
    float comb0 = __bfloat162float(out_own[base + tid]) + a0;
    float comb1 = __bfloat162float(out_own[base + tid + 128]) + a1;

    if (gate != nullptr) {
        const size_t g_base = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D)
            : base;
        comb0 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_base + tid])));
        comb1 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_base + tid + 128])));
    }

    if constexpr (!FUSE_H64_ROT) {
        Y_out[base + tid]       = __float2bfloat16(comb0);
        Y_out[base + tid + 128] = __float2bfloat16(comb1);
    } else {
        __syncthreads();
        sh_od[tid]       = comb0;
        sh_od[tid + 128] = comb1;
        __syncthreads();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int d0   = warp * 64 + lane * 2;
        float v0 = sh_od[d0];
        float v1 = sh_od[d0 + 1];
        qsa_k4v4_detail::wht64_warp_2_unscaled(v0, v1, lane);
        *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(Y_out) + base + d0) =
            __floats2half2_rn(v0 * 0.125f, v1 * 0.125f);
    }
}

// ============================================================================
// 5. High-Level Unified LastKV Consumer Attention Launcher
// ============================================================================
template <bool FUSE_H64_ROT, int D = 256, int ROPE_D = 64>
inline void launch_lastkv_consumer_attention(
    const __nv_bfloat16*     Q_raw,
    const LastKvCacheView&   own_kv,
    const LastKvCacheView&   donor_kv,
    const LastKvAdapterDesc& adapter,
    const LastKvZoneConfig&  zone,
    const LastKvScratchView& ws,
    const int32_t*           pos_ids,
    const int32_t*           sparse_blocks,
    int                      B_budget,
    const __nv_bfloat16*     gate,
    int                      gate_row_stride,
    __nv_bfloat16*           Y_out,
    int T, int Hq, int Hkv,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int max_splits = (ws.splits_cap < kLastKvMaxSplits) ? ws.splits_cap : kLastKvMaxSplits;
    const int num_splits = (T <= ws.dec_T_cap && max_splits > 1) ? max_splits : 1;
    const dim3 attn_grid(T, (Hq + 3) / 4, num_splits);

    if (adapter.cross_head) {
        const bool do_dynq = adapter.has_dyn && adapter.dynq_w1 != nullptr &&
                             adapter.dynq_w3 != nullptr && adapter.dynq_w2 != nullptr && adapter.dyn_rank > 0;
        lastkv_xhdual_q_linear_kernel<D, ROPE_D><<<T * Hq, 128, 0, stream>>>(
            Q_raw, adapter.mk_rope_a, adapter.mk_rope_b, adapter.mk_nope,
            ws.qn_u, ws.qn_flat, ws.q_hi0, ws.q_hi1, T, Hq, do_dynq);
        if (do_dynq) {
            lastkv_xhdual_dynq_pack_kernel<D, ROPE_D><<<T * Hq, 128, 0, stream>>>(
                Q_raw, ws.qn_u, ws.qn_flat, adapter.mk_rope_a, adapter.mk_rope_b,
                adapter.dynq_w1, adapter.dynq_w3, adapter.dynq_w2,
                ws.q_hi0, ws.q_hi1, T, Hq, adapter.dyn_rank);
        }

        auto launch_attn = [&]<LastKvStorageKind FMT>() {
            lastkv_attn_splitk_kernel<FMT, true, D><<<attn_grid, 128, 0, stream>>>(
                Q_raw, ws.q_hi0, ws.q_hi1, own_kv, donor_kv, pos_ids, sparse_blocks, B_budget,
                adapter.alpha_k, adapter.alpha_v, zone,
                ws.part_own, ws.part_h0, ws.part_h1, ws.part_lse,
                ws.out_own, ws.out_h0, ws.out_h1, T, Hq, Hkv, num_splits, scale);
        };
        switch (donor_kv.kind) {
            case LastKvStorageKind::BF16:   launch_attn.template operator()<LastKvStorageKind::BF16>(); break;
            case LastKvStorageKind::K8V8:   launch_attn.template operator()<LastKvStorageKind::K8V8>(); break;
            case LastKvStorageKind::K4V4:   launch_attn.template operator()<LastKvStorageKind::K4V4>(); break;
            case LastKvStorageKind::NVFP4:  launch_attn.template operator()<LastKvStorageKind::NVFP4>(); break;
            case LastKvStorageKind::DEFECT: launch_attn.template operator()<LastKvStorageKind::DEFECT>(); break;
        }
        if (num_splits > 1) {
            lastkv_attn_reduce_kernel<true, D><<<T * Hq, 128, 0, stream>>>(
                ws.part_own, ws.part_h0, ws.part_h1, ws.part_lse,
                ws.out_own, ws.out_h0, ws.out_h1, T, Hq, num_splits);
        }
        const bool do_dyno = adapter.has_dyn && adapter.dyno_w1 != nullptr &&
                             adapter.dyno_wq != nullptr && adapter.dyno_w2 != nullptr && adapter.dyn_rank > 0;
        lastkv_xhdual_combine_gate_kernel<FUSE_H64_ROT, D, ROPE_D><<<T * Hq, 128, 0, stream>>>(
            ws.out_own, ws.out_h0, ws.out_h1, ws.qn_u, adapter.mv,
            adapter.dyno_w1, adapter.dyno_wq, adapter.dyno_w2,
            gate, gate_row_stride, Y_out, T, Hq, adapter.dyn_rank, do_dyno);
    } else {
        lastkv_perhead_dual_q_kernel<D><<<T * Hq, 128, 0, stream>>>(
            Q_raw, adapter.mk_nope, ws.q_hi0, T, Hq, Hkv);
        auto launch_attn = [&]<LastKvStorageKind FMT>() {
            lastkv_attn_splitk_kernel<FMT, false, D><<<attn_grid, 128, 0, stream>>>(
                Q_raw, ws.q_hi0, nullptr, own_kv, donor_kv, pos_ids, sparse_blocks, B_budget,
                adapter.alpha_k, adapter.alpha_v, zone,
                ws.part_own, ws.part_h0, ws.part_h1, ws.part_lse,
                ws.out_own, ws.out_h0, ws.out_h1, T, Hq, Hkv, num_splits, scale);
        };
        switch (donor_kv.kind) {
            case LastKvStorageKind::BF16:   launch_attn.template operator()<LastKvStorageKind::BF16>(); break;
            case LastKvStorageKind::K8V8:   launch_attn.template operator()<LastKvStorageKind::K8V8>(); break;
            case LastKvStorageKind::K4V4:   launch_attn.template operator()<LastKvStorageKind::K4V4>(); break;
            case LastKvStorageKind::NVFP4:  launch_attn.template operator()<LastKvStorageKind::NVFP4>(); break;
            case LastKvStorageKind::DEFECT: launch_attn.template operator()<LastKvStorageKind::DEFECT>(); break;
        }
        if (num_splits > 1) {
            lastkv_attn_reduce_kernel<false, D><<<T * Hq, 128, 0, stream>>>(
                ws.part_own, ws.part_h0, ws.part_h1, ws.part_lse,
                ws.out_own, ws.out_h0, ws.out_h1, T, Hq, num_splits);
        }
        lastkv_perhead_combine_gate_kernel<FUSE_H64_ROT, D><<<T * Hq, 128, 0, stream>>>(
            ws.out_own, ws.out_h0, adapter.mv, gate, gate_row_stride, Y_out, T, Hq, Hkv);
    }
}

} // namespace optc::kernels::qsa_lastkv
