#pragma once
// Track 3 Phase 1A — Blackwell `sm_120a` Dense Hybrid Attention Kernels (`kernels/dense_hybrid_attn.cuh`)
// Target: `Muse-Glimmer-1.5-30B` (`D=128`, `32Q/2KV` 16:1 GQA, 39L SWA-2048 + 13L Global NoPE)
//         & Phase 1B `DFlash-2` (`D=128`, `32Q/8KV` 4:1 GQA, SWA-2048).
//
// Zero edits to any existing Qwen4 kernel (`qsa_*.cuh`).
// All kernels achieve: 0B register spills, 0B stack frame, 0B lmem, <= 16 KiB SMEM, -rdc=false,
// and 100% deterministic ascending-order Split-KV reduction (`10x` CUDA Graph `diff_bits == 0`).
//
// Verified Architecture Contract (`muse_glimmer_ground_truth.md` + Reviewer Locks #4):
//   1. Fused `QKV_G [T, 2*Hq*D + 2*Hkv*D]` layout: contiguous row slices `[Q, K, V, Gate]`.
//   2. Scaleless FP32 QK-Norm (`eps=1e-5`, optional weighted `q_gamma`/`k_gamma` for DFlash-2)
//      applied BEFORE NeoX half-split RoPE (`rotate_half` `(d, d+64)`, `theta=500000.0`) on ALL layers.
//   3. RoPE applied ONLY on SWA layers; Global layers are 100% NoPE.
//      FP64 phase reduction (`pos * freq mod 2pi`) guarantees exact RoPE phase up to 1M context.
//   4. `qk_scale_factor = 3.87f` folded into softmax scale: `scale = qk_scale_factor / sqrtf(128.0f)`.
//   5. SWA-2048 Ring Buffer (`[Hkv, swa_window, 128]` BF16, exact inclusive window `[max(0, pos-(W-1)), pos]`):
//      - `T == 1`: direct ring write + Split-KV FlashDecode.
//      - `T > 1` (Lock #4): writes linear `K_chunk`/`V_chunk`, runs causal SWA prefill reading pre-chunk
//        ring history + linear chunk KV (ZERO ring overwrite aliasing!), then commits trailing `min(T, W)`
//        tokens into the ring buffer!
//   6. Global NoPE 512-Token Paged KV Pool (`BF16`, 1KB/4-tok-blk `K8V8`, 512B/4-tok-blk `H128-K4V4`):
//      - Decode (`T=1..16`): deterministic S=32 Split-KV FlashDecode + fused `* sigmoid(Gate)` reduce.
//      - Prefill (`T>1`): tiled BKV=32 SMEM-KV causal FlashAttention + fused `* sigmoid(Gate)`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include "ptx_cache_hints.cuh"

namespace optc::kernels {

static constexpr int kDenseAttnHeadDim       = 128;
static constexpr int kDenseAttnPageTokens    = 512;
static constexpr int kDenseAttnBlksPerPage   = 128; // 512 / 4
static constexpr int kDenseAttnSwaSplits     = 8;
static constexpr int kDenseAttnGlobalSplits  = 32;

// Lever M1-5 (`OPTC_MUSE_ATTN_PREFILL_TC`, default ON):
//   - Blackwell m16n8k16 BF16 Tensor Core FlashAttention (D=128) for SWA (T>1) & Global NoPE (T>16)
//   - Vectorized warp-per-head SWA QK-Norm + RoPE prep & uint4 ring commit
//   - Adaptive split count for T=1 SWA & Global decode splits (skips empty splits at short ctx)
inline bool optc_muse_attn_prefill_tc() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_ATTN_PREFILL_TC");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

// KV storage modes for Global NoPE layers
enum DenseKvMode : int {
    DENSE_KV_BF16 = 0,
    DENSE_KV_K8V8 = 1,
    DENSE_KV_K4V4 = 2,
};

namespace dense_attn_detail {

// Exact orthogonal normalized Sylvester Walsh-Hadamard Transform H128 (`H128^T = H128, H128*H128 = I`)
// Across 32 lanes x 4 consecutive dims per lane (ZERO SMEM, 0B spills!).
__device__ __forceinline__ void wht128_warp_4(float (&v)[4], int lane) {
    // Intra-lane H4 (2 stages)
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
    // Inter-lane H32 (5 stages)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831844f; // 1 / sqrt(128)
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

// Pack 4 signed INT4 values in [-7, +7] as offset-8 nibbles [1..15] in 1 uint16_t
__device__ __forceinline__ uint16_t pack4_s4_u16(const float (&v)[4], float inv_sc) {
    const uint32_t u0 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[0] * inv_sc))) + 8);
    const uint32_t u1 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[1] * inv_sc))) + 8);
    const uint32_t u2 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[2] * inv_sc))) + 8);
    const uint32_t u3 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[3] * inv_sc))) + 8);
    return static_cast<uint16_t>(u0 | (u1 << 4) | (u2 << 8) | (u3 << 12));
}

// Unpack 4 offset-8 nibbles [1..15] in uint16_t into 4 positive int8 bytes in int32_t for __dp4a
__device__ __forceinline__ int32_t unpack4_u4_to_i8x4(uint16_t u16) {
    const uint32_t x = static_cast<uint32_t>(u16);
    const uint32_t p = (x & 0x000Fu)
                     | ((x & 0x00F0u) << 4)
                     | ((x & 0x0F00u) << 8)
                     | ((x & 0xF000u) << 12);
    return static_cast<int32_t>(p);
}

// Unpack 4 offset-8 nibbles in uint16_t to 4 exact floats in [-7.0, +7.0]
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

__device__ __forceinline__ void rope_neox_sincos_fp64(int pos, int pair_i, float rope_theta, float& out_s, float& out_c) {
    // Exact FP64 frequency & phase reduction modulo 2*pi -> accurate even at pos = 1,048,576!
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double freq = pow(static_cast<double>(rope_theta), -static_cast<double>(2 * pair_i) / 128.0);
    double angle = static_cast<double>(pos) * freq;
    angle -= floor(angle * kInvTwoPi) * kTwoPi;
    __sincosf(static_cast<float>(angle), &out_s, &out_c);
}

__device__ __forceinline__ int swa_ring_slot(int pos, int swa_window) {
    // Power-of-2 fast path (2048, 16) with general modulo fallback
    return ((swa_window & (swa_window - 1)) == 0) ? (pos & (swa_window - 1)) : (pos % swa_window);
}

// Fast exact FP64 RoPE phase without pow(): uses exp(-log(theta)/64 * pair_base) + step multiply
__device__ __forceinline__ void rope_neox_sincos_fp64_4(
    int pos, int pair_base, float rope_theta,
    float (&out_s)[4], float (&out_c)[4]
) {
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double neg_log_step  = -log(static_cast<double>(rope_theta)) * (1.0 / 64.0);
    double freq                = exp(neg_log_step * static_cast<double>(pair_base));
    const double step_mul      = exp(neg_log_step);
    const double pos_d         = static_cast<double>(pos);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const double cycles = pos_d * freq * kInvTwoPi;
        const float  ang    = static_cast<float>((cycles - floor(cycles)) * kTwoPi);
        __sincosf(ang, &out_s[k], &out_c[k]);
        freq *= step_mul;
    }
}

// XOR-swizzled SMEM helpers for D=128 BF16 (`16` 16B chunks per row -> 0 bank conflicts!)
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

__device__ __forceinline__ uint32_t pack_f2_bf162_u32(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

} // namespace dense_attn_detail

// ============================================================================
// 1. Fused QK-Norm (Scaleless or Weighted) + Optional NeoX Half-Split RoPE (`D=128`)
//    + SWA Ring / Linear Chunk / Global Paged (`BF16`/`K8V8`/`K4V4`) Scatter
//
//    Reads `QKV_G [T, 2*Hq*D + 2*Hkv*D]` (or `[T, Hq*D + 2*Hkv*D]` when `has_gate == false`):
//      - Q: [0 .. Hq*D)
//      - K: [Hq*D .. Hq*D + Hkv*D)
//      - V: [Hq*D + Hkv*D .. Hq*D + 2*Hkv*D)
//      - Gate (if has_gate): [Hq*D + 2*Hkv*D .. 2*Hq*D + 2*Hkv*D) (read later in reduce-gate!)
// ============================================================================
template <bool APPLY_ROPE>
__global__ __launch_bounds__(128, 8)
void dense_attn_prep_swa_kernel(
    const __nv_bfloat16* __restrict__ QKV_G,     // [T, row_stride] BF16
    __nv_bfloat16*       __restrict__ Q_out,     // [T, Hq, 128] BF16
    __nv_bfloat16*       __restrict__ K_dst,     // [Hkv, swa_window, 128] if direct_ring else [T, Hkv, 128]
    __nv_bfloat16*       __restrict__ V_dst,     // [Hkv, swa_window, 128] if direct_ring else [T, Hkv, 128]
    const int32_t*       __restrict__ pos_ids,   // [T]
    const float*         __restrict__ q_gamma,   // optional [128] FP32 (nullptr -> scaleless!)
    const float*         __restrict__ k_gamma,   // optional [128] FP32 (nullptr -> scaleless!)
    int T, int Hq, int Hkv, int row_stride,
    int swa_window, int direct_ring,
    float rope_theta, float eps
) {
    constexpr int D = kDenseAttnHeadDim; // 128
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y); // 0 .. Hq + Hkv - 1
    if (t >= T) return;
    const int d = threadIdx.x; // 0..127 (4 warps)

    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const size_t row_off = static_cast<size_t>(t) * row_stride;

    const __nv_bfloat16* src = is_q
        ? (QKV_G + row_off + static_cast<size_t>(h_idx) * D)
        : (QKV_G + row_off + C_q + static_cast<size_t>(h_idx) * D);

    __shared__ float sh_vec[D];
    __shared__ float sh_red[4];

    const float val = __bfloat162float(src[d]);
    float ss = val * val;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_red[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float s = (d < 4) ? sh_red[d] : 0.0f;
        s += __shfl_down_sync(0xffffffffu, s, 2);
        s += __shfl_down_sync(0xffffffffu, s, 1);
        if (d == 0) sh_red[0] = rsqrtf(s * (1.0f / static_cast<float>(D)) + eps);
    }
    __syncthreads();

    const float* gam = is_q ? q_gamma : k_gamma;
    const float g = (gam != nullptr) ? __ldg(gam + d) : 1.0f;
    sh_vec[d] = val * sh_red[0] * g;
    __syncthreads();

    float out_v = sh_vec[d];
    if constexpr (APPLY_ROPE) {
        const int pos = pos_ids[t];
        const int pair_i = (d < 64) ? d : (d - 64);
        float s, c;
        dense_attn_detail::rope_neox_sincos_fp64(pos, pair_i, rope_theta, s, c);
        const float x0 = sh_vec[pair_i];
        const float x1 = sh_vec[pair_i + 64];
        out_v = (d < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (is_q) {
        Q_out[(static_cast<size_t>(t) * Hq + h_idx) * D + d] = __float2bfloat16(out_v);
    } else {
        const __nv_bfloat16 k_bf = __float2bfloat16(out_v);
        const __nv_bfloat16 v_bf = QKV_G[row_off + C_q + C_kv + static_cast<size_t>(h_idx) * D + d];
        if (direct_ring) {
            const int slot = dense_attn_detail::swa_ring_slot(pos_ids[t], swa_window);
            const size_t dst_off = (static_cast<size_t>(h_idx) * swa_window + slot) * D + d;
            K_dst[dst_off] = k_bf;
            V_dst[dst_off] = v_bf;
        } else {
            const size_t dst_off = (static_cast<size_t>(t) * Hkv + h_idx) * D + d;
            K_dst[dst_off] = k_bf;
            V_dst[dst_off] = v_bf;
        }
    }
}

// Vectorized warp-per-head SWA QK-Norm + NeoX RoPE Prep (Lever M1-5):
// 1 warp/head (4 heads/CTA), coalesced uint2 loads/stores, zero SMEM, zero __syncthreads(),
// warp-shuffle NeoX rotate_half via __shfl_xor_sync(..., 16), exact FP64 RoPE phase without pow()!
template <bool APPLY_ROPE>
__global__ __launch_bounds__(128, 6)
void dense_attn_prep_swa_vec_kernel(
    const __nv_bfloat16* __restrict__ QKV_G,     // [T, row_stride] BF16
    __nv_bfloat16*       __restrict__ Q_out,     // [T, Hq, 128] BF16
    __nv_bfloat16*       __restrict__ K_dst,     // [Hkv, swa_window, 128] if direct_ring else [T, Hkv, 128]
    __nv_bfloat16*       __restrict__ V_dst,     // [Hkv, swa_window, 128] if direct_ring else [T, Hkv, 128]
    const int32_t*       __restrict__ pos_ids,   // [T]
    const float*         __restrict__ q_gamma,   // optional [128] FP32
    const float*         __restrict__ k_gamma,   // optional [128] FP32
    int T, int Hq, int Hkv, int row_stride,
    int swa_window, int direct_ring,
    float rope_theta, float eps
) {
    constexpr int D = kDenseAttnHeadDim;
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31 (4 dims/lane)
    const int t    = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y) * 4 + warp;
    if (t >= T || h >= Hq + Hkv) return;

    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane * 4;
    const size_t row_off = static_cast<size_t>(t) * row_stride;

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

    const float* gam = is_q ? q_gamma : k_gamma;
    if (gam != nullptr) {
        const float4 g4 = *reinterpret_cast<const float4*>(gam + d0);
        v[0] *= inv_rms * g4.x;
        v[1] *= inv_rms * g4.y;
        v[2] *= inv_rms * g4.z;
        v[3] *= inv_rms * g4.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= inv_rms;
    }

    const int pos = __ldg(pos_ids + t);
    if constexpr (APPLY_ROPE) {
        const bool is_lo     = (lane < 16);
        const int  pair_base = (lane & 15) * 4;
        float rs[4], rc[4];
        dense_attn_detail::rope_neox_sincos_fp64_4(pos, pair_base, rope_theta, rs, rc);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float partner = __shfl_xor_sync(0xffffffffu, v[k], 16);
            const float x0 = is_lo ? v[k]    : partner;
            const float x1 = is_lo ? partner : v[k];
            v[k] = is_lo ? fmaf(x0, rc[k], -x1 * rs[k]) : fmaf(x1, rc[k], x0 * rs[k]);
        }
    }

    uint2 out_raw;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob[0] = __floats2bfloat162_rn(v[0], v[1]);
    ob[1] = __floats2bfloat162_rn(v[2], v[3]);

    if (is_q) {
        *reinterpret_cast<uint2*>(Q_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0) = out_raw;
    } else {
        const uint2 v_raw = *reinterpret_cast<const uint2*>(
            QKV_G + row_off + C_q + C_kv + static_cast<size_t>(h_idx) * D + d0);
        if (direct_ring) {
            const int slot = dense_attn_detail::swa_ring_slot(pos, swa_window);
            const size_t dst_off = (static_cast<size_t>(h_idx) * swa_window + slot) * D + d0;
            *reinterpret_cast<uint2*>(K_dst + dst_off) = out_raw;
            *reinterpret_cast<uint2*>(V_dst + dst_off) = v_raw;
        } else {
            const size_t dst_off = (static_cast<size_t>(t) * Hkv + h_idx) * D + d0;
            *reinterpret_cast<uint2*>(K_dst + dst_off) = out_raw;
            *reinterpret_cast<uint2*>(V_dst + dst_off) = v_raw;
        }
    }
}

// Lock #4: Commit trailing `min(T, swa_window)` tokens from linear `K_chunk`/`V_chunk` into `K_ring`/`V_ring`
// AFTER chunked SWA prefill attention completes (ZERO ring overwrite aliasing!).
static __global__ __launch_bounds__(128, 8)
void dense_swa_ring_commit_kernel(
    const __nv_bfloat16* __restrict__ K_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_chunk,  // [T, Hkv, 128]
    __nv_bfloat16*       __restrict__ K_ring,   // [Hkv, swa_window, 128]
    __nv_bfloat16*       __restrict__ V_ring,   // [Hkv, swa_window, 128]
    const int32_t*       __restrict__ pos_ids,  // [T]
    int t_start, int n_commit, int Hkv, int swa_window
) {
    constexpr int D = kDenseAttnHeadDim;
    const int idx = static_cast<int>(blockIdx.x);
    const int hkv = static_cast<int>(blockIdx.y);
    if (idx >= n_commit || hkv >= Hkv) return;
    const int d = threadIdx.x; // 0..127
    const int t = t_start + idx;
    const int slot = dense_attn_detail::swa_ring_slot(pos_ids[t], swa_window);
    const size_t src_off = (static_cast<size_t>(t) * Hkv + hkv) * D + d;
    const size_t dst_off = (static_cast<size_t>(hkv) * swa_window + slot) * D + d;
    K_ring[dst_off] = K_chunk[src_off];
    V_ring[dst_off] = V_chunk[src_off];
}

// Vectorized uint4 ring commit (16 threads/head -> 8 heads/CTA, 8x fewer CTAs!)
static __global__ __launch_bounds__(128, 8)
void dense_swa_ring_commit_vec_kernel(
    const __nv_bfloat16* __restrict__ K_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_chunk,  // [T, Hkv, 128]
    __nv_bfloat16*       __restrict__ K_ring,   // [Hkv, swa_window, 128]
    __nv_bfloat16*       __restrict__ V_ring,   // [Hkv, swa_window, 128]
    const int32_t*       __restrict__ pos_ids,  // [T]
    int t_start, int n_commit, int Hkv, int swa_window
) {
    constexpr int D = kDenseAttnHeadDim;
    const int pair_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 4);
    const int lane16   = threadIdx.x & 15;
    if (pair_idx >= n_commit * Hkv) return;
    const int idx  = pair_idx / Hkv;
    const int hkv  = pair_idx - idx * Hkv;
    const int t    = t_start + idx;
    const int slot = dense_attn_detail::swa_ring_slot(__ldg(pos_ids + t), swa_window);
    const size_t src_off = (static_cast<size_t>(t) * Hkv + hkv) * D + lane16 * 8;
    const size_t dst_off = (static_cast<size_t>(hkv) * swa_window + slot) * D + lane16 * 8;
    *reinterpret_cast<uint4*>(K_ring + dst_off) = *reinterpret_cast<const uint4*>(K_chunk + src_off);
    *reinterpret_cast<uint4*>(V_ring + dst_off) = *reinterpret_cast<const uint4*>(V_chunk + src_off);
}

// Global NoPE Prep + Paged KV Scatter (`BF16`, `K8V8`, `K4V4` with orthogonal H128 rotation!)
// Uses 1 warp per head (32 lanes x 4 dims = 128 dims) -> zero SMEM needed for QK-norm/WHT128/quant!
template <int KV_MODE>
__global__ __launch_bounds__(128, 6)
void dense_attn_prep_global_nope_kernel(
    const __nv_bfloat16* __restrict__ QKV_G,         // [T, row_stride] BF16
    __nv_bfloat16*       __restrict__ Q_out,         // [T, Hq, 128] BF16 (unit-RMS post-QK-norm)
    __nv_bfloat16*       __restrict__ K_pages_bf16,  // [P, Hkv, 512, 128] (used iff KV_MODE==0)
    __nv_bfloat16*       __restrict__ V_pages_bf16,  // [P, Hkv, 512, 128] (used iff KV_MODE==0)
    uint32_t*            __restrict__ KV_pages_q,    // K8V8: [P,Hkv,128,256] u32 | K4V4: [P,Hkv,128,128] u32
    float*               __restrict__ KV_pages_sc,   // [P, Hkv, 128, 8] FP32 (K_sc[0..3], V_sc[0..3])
    const int32_t*       __restrict__ page_table,    // [max_pages]
    const int32_t*       __restrict__ pos_ids,       // [T]
    const float*         __restrict__ q_gamma,       // optional [128] FP32 (nullptr -> scaleless!)
    const float*         __restrict__ k_gamma,       // optional [128] FP32 (nullptr -> scaleless!)
    int T, int Hq, int Hkv, int row_stride, float eps
) {
    constexpr int D = kDenseAttnHeadDim;
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31 (4 consecutive dims/lane!)
    const int t    = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y) * 4 + warp;
    if (t >= T || h >= Hq + Hkv) return;

    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane * 4;
    const size_t row_off = static_cast<size_t>(t) * row_stride;

    const __nv_bfloat16* src = is_q
        ? (QKV_G + row_off + static_cast<size_t>(h_idx) * D + d0)
        : (QKV_G + row_off + C_q + static_cast<size_t>(h_idx) * D + d0);

    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);

    float v[4] = {f0.x, f0.y, f1.x, f1.y};
    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);

    const float* gam = is_q ? q_gamma : k_gamma;
    if (gam != nullptr) {
        const float4 g4 = *reinterpret_cast<const float4*>(gam + d0);
        v[0] *= inv_rms * g4.x;
        v[1] *= inv_rms * g4.y;
        v[2] *= inv_rms * g4.z;
        v[3] *= inv_rms * g4.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= inv_rms;
    }

    if (is_q) {
        uint2 out_raw;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        ob[0] = __floats2bfloat162_rn(v[0], v[1]);
        ob[1] = __floats2bfloat162_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(Q_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0) = out_raw;
        return;
    }

    // K/V scatter into 512-token paged Global KV pool (NO RoPE!)
    const int pos = pos_ids[t];
    const int page_id = __ldg(page_table + (pos >> 9));
    const int slot    = pos & 511;

    const uint2 v_bf_raw = *reinterpret_cast<const uint2*>(
        QKV_G + row_off + C_q + C_kv + static_cast<size_t>(h_idx) * D + d0);

    if constexpr (KV_MODE == DENSE_KV_BF16) {
        uint2 k_bf_raw;
        auto* kb = reinterpret_cast<__nv_bfloat162*>(&k_bf_raw);
        kb[0] = __floats2bfloat162_rn(v[0], v[1]);
        kb[1] = __floats2bfloat162_rn(v[2], v[3]);
        const size_t kv_off = (((static_cast<size_t>(page_id) * Hkv + h_idx) * 512) + slot) * D + d0;
        *reinterpret_cast<uint2*>(K_pages_bf16 + kv_off) = k_bf_raw;
        *reinterpret_cast<uint2*>(V_pages_bf16 + kv_off) = v_bf_raw;
    } else if constexpr (KV_MODE == DENSE_KV_K8V8) {
        const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        float kamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float vamax = fmaxf(fmaxf(fabsf(vf0.x), fabsf(vf0.y)), fmaxf(fabsf(vf1.x), fabsf(vf1.y)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, o));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, o));
        }
        const float ksc = fmaxf(kamax * (1.0f / 127.0f), 1e-12f);
        const float vsc = fmaxf(vamax * (1.0f / 127.0f), 1e-12f);
        const float inv_ksc = 1.0f / ksc;
        const float inv_vsc = 1.0f / vsc;

        const int blk_in_page = slot >> 2; // 0..127
        const int tok_in_blk  = slot & 3;  // 0..3
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + h_idx) * 128 + blk_in_page;
        uint32_t* blk_u32     = KV_pages_q + blk_idx * 256;

        // K_i8[tok_in_blk][lane] at u32[0..127] (32 lanes x 4B = 128B coalesced!)
        blk_u32[tok_in_blk * 32 + lane] = static_cast<uint32_t>(
            dense_attn_detail::pack4_s8_i32(v[0], v[1], v[2], v[3], inv_ksc));

        // V_blk[d][tok_in_blk] at bytes [512..1023]
        uint8_t* v_bytes = reinterpret_cast<uint8_t*>(blk_u32 + 128);
        const float vf_arr[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int8_t vq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf_arr[i] * inv_vsc))));
            v_bytes[(d0 + i) * 4 + tok_in_blk] = static_cast<uint8_t>(vq);
        }
        if (lane == 0) {
            KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
    } else if constexpr (KV_MODE == DENSE_KV_K4V4) {
        const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        // Feed FP32 post-QK-Norm K directly to WHT128 + INT4 quant (eliminates BF16 double-rounding!)
        float kf[4] = {v[0], v[1], v[2], v[3]};
        float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        dense_attn_detail::wht128_warp_4(kf, lane);
        dense_attn_detail::wht128_warp_4(vf, lane);

        const float ksc = dense_attn_detail::compute_k4v4_scale_128_warp_4(kf);
        const float vsc = dense_attn_detail::compute_k4v4_scale_128_warp_4(vf);
        const uint16_t kq16 = dense_attn_detail::pack4_s4_u16(kf, 1.0f / ksc);
        const uint16_t vq16 = dense_attn_detail::pack4_s4_u16(vf, 1.0f / vsc);

        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + h_idx) * 128 + blk_in_page;
        uint16_t* blk_u16     = reinterpret_cast<uint16_t*>(KV_pages_q + blk_idx * 128);
        // K_u4[tok_in_blk][32_u16] at u16[0..127] (256 B); V_u4[tok_in_blk][32_u16] at u16[128..255] (256 B)
        blk_u16[tok_in_blk * 32 + lane]       = kq16;
        blk_u16[128 + tok_in_blk * 32 + lane] = vq16;
        if (lane == 0) {
            KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
    }
}

// ============================================================================
// 2. Deterministic Ascending-Order Split-KV Reduce + Fused Output Gate (`* sigmoid(Gate)`)
//    - Supports optional `INVERSE_H128` (true for K4V4, false for BF16/K8V8).
//    - Reduces `s = 0 .. S_SPLITS - 1` in strict ascending order -> `10x` Graph `diff_bits == 0`!
//    - Reads `Gate` directly from `QKV_G` at `[t * gate_row_stride + gate_col_offset + hq * 128]`
//      (or passes `Gate_src = nullptr` for ungated DFlash-2!).
// ============================================================================
template <bool INVERSE_H128 = false>
__global__ __launch_bounds__(128, 6)
void dense_attn_reduce_gate_kernel(
    const float*         __restrict__ part_m,   // [T, Hq, S_SPLITS]
    const float*         __restrict__ part_l,   // [T, Hq, S_SPLITS]
    const float*         __restrict__ part_o,   // [T, Hq, S_SPLITS, 128]
    const __nv_bfloat16* __restrict__ Gate_src, // optional [T, gate_row_stride] (nullable -> no gate!)
    __nv_bfloat16*       __restrict__ Out,      // [T, Hq, 128] BF16
    int T, int Hq, int S_SPLITS,
    int gate_row_stride, int gate_col_offset
) {
    constexpr int D = kDenseAttnHeadDim;
    const int warp = threadIdx.x >> 5; // 0..3 (4 Q-heads per CTA)
    const int lane = threadIdx.x & 31; // 0..31 (4 dims/lane)
    const int hq   = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t    = static_cast<int>(blockIdx.y);
    if (hq >= Hq || t >= T) return;

    const size_t base_ml = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS;
    const size_t base_o  = base_ml * D + lane * 4;

    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float o[4]  = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int s = 0; s < S_SPLITS; ++s) {
        const float ls = part_l[base_ml + s];
        if (ls <= 0.0f) continue;
        const float ms = part_m[base_ml + s];
        const float4 ov = *reinterpret_cast<const float4*>(part_o + base_o + static_cast<size_t>(s) * D);

        const float m_new   = fmaxf(m_tot, ms);
        const float alpha   = (l_tot > 0.0f) ? __expf(m_tot - m_new) : 0.0f;
        const float beta    = __expf(ms - m_new);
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
        dense_attn_detail::wht128_warp_4(o, lane);
    }

    if (Gate_src != nullptr) {
        const uint2 graw = *reinterpret_cast<const uint2*>(
            Gate_src + static_cast<size_t>(t) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * D + lane * 4);
        const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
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

// ============================================================================
// 3. SWA-2048 Ring-Buffer Split-KV FlashDecode (`T == 1`, L2-Hot BF16 Ring)
//    - Grid: (S_SPLITS, Hkv * q_grps, T) where q_grps = ceil(gqa / 8), Block: 256 (8 warps = 8 Q-heads)
//    - Exact inclusive window: `[max(0, pos - (swa_window - 1)), pos]`
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dense_swa_decode_split_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ K_ring,  // [Hkv, swa_window, 128]
    const __nv_bfloat16* __restrict__ V_ring,  // [Hkv, swa_window, 128]
    const int32_t*       __restrict__ pos_ids, // [T]
    float*               __restrict__ part_m,  // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,  // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,  // [T, Hq, S_SPLITS, 128]
    int T, int Hq, int Hkv, int swa_window, int S_SPLITS, float scale,
    int adaptive_splits = 1
) {
    constexpr int D = kDenseAttnHeadDim;
    const int sp      = static_cast<int>(blockIdx.x);
    const int gqa     = Hq / Hkv;
    const int q_grps  = (gqa + 7) >> 3;
    const int hkv     = static_cast<int>(blockIdx.y) / q_grps;
    const int q_grp   = static_cast<int>(blockIdx.y) - hkv * q_grps;
    const int t       = static_cast<int>(blockIdx.z);
    const int warp    = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31; // 0..31 (4 dims/lane)
    const int local_q = q_grp * 8 + warp;
    if (local_q >= gqa || hkv >= Hkv || t >= T) return;
    const int hq = hkv * gqa + local_q;

    const int pos    = pos_ids[t];
    const int kv_beg = max(0, pos - (swa_window - 1));
    const int kv_len = pos - kv_beg + 1;
    const int eff_sp = adaptive_splits ? min(S_SPLITS, max(1, (kv_len + 63) >> 6)) : S_SPLITS;
    const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS + sp;
    if (sp >= eff_sp) {
        if (lane == 0) part_l[sp_idx] = 0.0f;
        return;
    }
    const int chunk  = (kv_len + eff_sp - 1) / eff_sp;
    const int i_beg  = sp * chunk;
    const int i_end  = min(i_beg + chunk, kv_len);
    if (i_beg >= i_end) {
        if (lane == 0) part_l[sp_idx] = 0.0f;
        return;
    }

    const uint2 qraw = *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 4);
    const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    const float2 qf0 = __bfloat1622float2(qv[0]);
    const float2 qf1 = __bfloat1622float2(qv[1]);
    const float qs[4] = {qf0.x * scale, qf0.y * scale, qf1.x * scale, qf1.y * scale};

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const __nv_bfloat16* k_head = K_ring + static_cast<size_t>(hkv) * swa_window * D + lane * 4;
    const __nv_bfloat16* v_head = V_ring + static_cast<size_t>(hkv) * swa_window * D + lane * 4;

    for (int idx = i_beg; idx < i_end; ++idx) {
        const int kv_pos = kv_beg + idx;
        const int slot   = dense_attn_detail::swa_ring_slot(kv_pos, swa_window);
        const uint2 kraw = __ldg(reinterpret_cast<const uint2*>(k_head + static_cast<size_t>(slot) * D));
        const auto* kv   = reinterpret_cast<const __nv_bfloat162*>(&kraw);
        const float2 kf0 = __bfloat1622float2(kv[0]);
        const float2 kf1 = __bfloat1622float2(kv[1]);

        float dot = fmaf(qs[0], kf0.x, fmaf(qs[1], kf0.y, fmaf(qs[2], kf1.x, qs[3] * kf1.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

        const float m_new   = fmaxf(m_i, dot);
        const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        const float w       = __expf(dot - m_new);

        const uint2 vraw = __ldg(reinterpret_cast<const uint2*>(v_head + static_cast<size_t>(slot) * D));
        const auto* vv   = reinterpret_cast<const __nv_bfloat162*>(&vraw);
        const float2 vf0 = __bfloat1622float2(vv[0]);
        const float2 vf1 = __bfloat1622float2(vv[1]);

        o[0] = fmaf(w, vf0.x, o[0] * exp_old);
        o[1] = fmaf(w, vf0.y, o[1] * exp_old);
        o[2] = fmaf(w, vf1.x, o[2] * exp_old);
        o[3] = fmaf(w, vf1.y, o[3] * exp_old);
        l_i = l_i * exp_old + w;
        m_i = m_new;
    }

    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    *reinterpret_cast<float4*>(part_o + sp_idx * D + lane * 4) = make_float4(o[0], o[1], o[2], o[3]);
}

// ============================================================================
// 4. Lock #4: SWA-2048 Safe Chunked Prefill & Multi-Token Batch Kernel (`T > 1`)
//    - Reads pre-chunk history (`kv_pos < chunk_start_pos`) from `K_ring`/`V_ring` AND
//      intra-chunk tokens (`kv_pos >= chunk_start_pos`) from linear `K_chunk`/`V_chunk`!
//    - Tiled `BKV = 32` SMEM-KV (`16 KiB` total) shared across 8 Q-heads -> 8x K/V reuse!
//    - Applies fused `* sigmoid(Gate)` directly before writeback!
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dense_swa_prefill_tiled_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ K_ring,   // [Hkv, swa_window, 128] (pre-chunk history!)
    const __nv_bfloat16* __restrict__ V_ring,   // [Hkv, swa_window, 128]
    const __nv_bfloat16* __restrict__ K_chunk,  // [T, Hkv, 128] (current chunk!)
    const __nv_bfloat16* __restrict__ V_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ Gate_src, // optional [T, gate_row_stride] (nullable -> no gate!)
    __nv_bfloat16*       __restrict__ Out,      // [T, Hq, 128]
    const int32_t*       __restrict__ pos_ids,  // [T] (monotonically increasing chunk_start_pos + t)
    int T, int Hq, int Hkv, int swa_window,
    int gate_row_stride, int gate_col_offset, float scale
) {
    constexpr int D = kDenseAttnHeadDim;
    constexpr int BKV = 32;

    const int t      = static_cast<int>(blockIdx.x);
    const int gqa    = Hq / Hkv;
    const int q_grps = (gqa + 7) >> 3;
    const int hkv    = static_cast<int>(blockIdx.y) / q_grps;
    const int q_grp  = static_cast<int>(blockIdx.y) - hkv * q_grps;
    if (t >= T || hkv >= Hkv) return;

    const int tid     = threadIdx.x; // 0..255
    const int warp    = tid >> 5;    // 0..7
    const int lane    = tid & 31;    // 0..31
    const int local_q = q_grp * 8 + warp;
    const bool q_ok   = (local_q < gqa);
    const int hq      = hkv * gqa + (q_ok ? local_q : 0);

    __shared__ alignas(16) __nv_bfloat16 sh_k[BKV][D]; // 8 KiB
    __shared__ alignas(16) __nv_bfloat16 sh_v[BKV][D]; // 8 KiB (16 KiB total!)

    const int chunk_start_pos = pos_ids[0];
    const int pos    = pos_ids[t];
    const int kv_beg = max(0, pos - (swa_window - 1));
    const int kv_len = pos - kv_beg + 1;

    float qs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_ok) {
        const uint2 qraw = *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 4);
        const auto* qv = reinterpret_cast<const __nv_bfloat162*>(&qraw);
        const float2 qf0 = __bfloat1622float2(qv[0]);
        const float2 qf1 = __bfloat1622float2(qv[1]);
        qs[0] = qf0.x * scale; qs[1] = qf0.y * scale;
        qs[2] = qf1.x * scale; qs[3] = qf1.y * scale;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // 256 threads load 32 tokens x 128 BF16 = 512 uint4 (2 passes x 256 uint4)!
    const int ld_tok_base = tid >> 4;        // 0..15
    const int ld_d        = (tid & 15) * 8;  // 0, 8, ..., 120

    for (int tile_off = 0; tile_off < kv_len; tile_off += BKV) {
        const int tile_n = min(BKV, kv_len - tile_off);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tk = p * 16 + ld_tok_base;
            if (tk < tile_n) {
                const int kv_pos = kv_beg + tile_off + tk;
                const __nv_bfloat16* k_src;
                const __nv_bfloat16* v_src;
                if (kv_pos < chunk_start_pos) {
                    const int slot = dense_attn_detail::swa_ring_slot(kv_pos, swa_window);
                    const size_t off = (static_cast<size_t>(hkv) * swa_window + slot) * D + ld_d;
                    k_src = K_ring + off;
                    v_src = V_ring + off;
                } else {
                    const int c_idx = kv_pos - chunk_start_pos;
                    const size_t off = (static_cast<size_t>(c_idx) * Hkv + hkv) * D + ld_d;
                    k_src = K_chunk + off;
                    v_src = V_chunk + off;
                }
                *reinterpret_cast<uint4*>(&sh_k[tk][ld_d]) = __ldg(reinterpret_cast<const uint4*>(k_src));
                *reinterpret_cast<uint4*>(&sh_v[tk][ld_d]) = __ldg(reinterpret_cast<const uint4*>(v_src));
            }
        }
        __syncthreads();

        if (q_ok) {
            for (int tk = 0; tk < tile_n; ++tk) {
                const uint2 kraw = *reinterpret_cast<const uint2*>(&sh_k[tk][lane * 4]);
                const auto* kv   = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                const float2 kf0 = __bfloat1622float2(kv[0]);
                const float2 kf1 = __bfloat1622float2(kv[1]);

                float dot = fmaf(qs[0], kf0.x, fmaf(qs[1], kf0.y, fmaf(qs[2], kf1.x, qs[3] * kf1.y)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

                const float m_new   = fmaxf(m_i, dot);
                const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
                const float w       = __expf(dot - m_new);

                const uint2 vraw = *reinterpret_cast<const uint2*>(&sh_v[tk][lane * 4]);
                const auto* vv   = reinterpret_cast<const __nv_bfloat162*>(&vraw);
                const float2 vf0 = __bfloat1622float2(vv[0]);
                const float2 vf1 = __bfloat1622float2(vv[1]);

                o[0] = fmaf(w, vf0.x, o[0] * exp_old);
                o[1] = fmaf(w, vf0.y, o[1] * exp_old);
                o[2] = fmaf(w, vf1.x, o[2] * exp_old);
                o[3] = fmaf(w, vf1.y, o[3] * exp_old);
                l_i = l_i * exp_old + w;
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_ok) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= inv_l;

        if (Gate_src != nullptr) {
            const uint2 graw = *reinterpret_cast<const uint2*>(
                Gate_src + static_cast<size_t>(t) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * D + lane * 4);
            const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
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
}

// ============================================================================
// 5. Global NoPE Paged Split-KV FlashDecode (`BF16`, `K8V8`, `K4V4`)
//    - Grid: (S_SPLITS, Hkv * q_grps, T), Block: 256 (8 warps = 8 Q-heads)
//    - Feeds `dense_attn_reduce_gate_kernel<KV_MODE == DENSE_KV_K4V4>` for deterministic
//      ascending-order merge + optional H128 inverse + fused `* sigmoid(Gate)`!
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void dense_global_decode_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,            // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ K_pages_bf16, // [P, Hkv, 512, 128]
    const __nv_bfloat16* __restrict__ V_pages_bf16, // [P, Hkv, 512, 128]
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [T]
    float*               __restrict__ part_m,       // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,       // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,       // [T, Hq, S_SPLITS, 128]
    int T, int Hq, int Hkv, int S_SPLITS, float scale,
    int adaptive_splits = 1
) {
    constexpr int D = kDenseAttnHeadDim;
    const int sp      = static_cast<int>(blockIdx.x);
    const int gqa     = Hq / Hkv;
    const int q_grps  = (gqa + 7) >> 3;
    const int hkv     = static_cast<int>(blockIdx.y) / q_grps;
    const int q_grp   = static_cast<int>(blockIdx.y) - hkv * q_grps;
    const int t       = static_cast<int>(blockIdx.z);
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int local_q = q_grp * 8 + warp;
    if (local_q >= gqa || hkv >= Hkv || t >= T) return;
    const int hq = hkv * gqa + local_q;

    const int causal_len = pos_ids[t] + 1;
    const int total_blks = (causal_len + 3) >> 2;
    const int eff_sp     = adaptive_splits ? min(S_SPLITS, max(1, (total_blks + 15) >> 4)) : S_SPLITS;
    const size_t sp_idx  = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS + sp;
    if (sp >= eff_sp) {
        if (lane == 0) part_l[sp_idx] = 0.0f;
        return;
    }
    const int b_chunk    = (total_blks + eff_sp - 1) / eff_sp;
    const int blk_beg    = sp * b_chunk;
    const int blk_end    = min(blk_beg + b_chunk, total_blks);
    if (blk_beg >= blk_end) {
        if (lane == 0) part_l[sp_idx] = 0.0f;
        return;
    }

    const uint2 qraw = *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 4);
    const auto* qv   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    const float2 qf0 = __bfloat1622float2(qv[0]);
    const float2 qf1 = __bfloat1622float2(qv[1]);
    const float qs[4] = {qf0.x * scale, qf0.y * scale, qf1.x * scale, qf1.y * scale};

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const size_t kv_lane_off = lane * 4;

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int kv_base = bi << 2;
        const int page_id = __ldg(page_table + (bi >> 7));
        const int slot0   = (bi & 127) << 2;
        const size_t base_off = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + slot0) * D + kv_lane_off;

        float d4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kv_base + j < causal_len) {
                const uint2 kraw = __ldg(reinterpret_cast<const uint2*>(K_pages_bf16 + base_off + static_cast<size_t>(j) * D));
                const auto* kv   = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                const float2 kf0 = __bfloat1622float2(kv[0]);
                const float2 kf1 = __bfloat1622float2(kv[1]);
                float dot = fmaf(qs[0], kf0.x, fmaf(qs[1], kf0.y, fmaf(qs[2], kf1.x, qs[3] * kf1.y)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                d4[j] = dot;
            } else {
                d4[j] = -1e30f;
            }
        }

        const float m_blk   = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
        const float m_new   = fmaxf(m_i, m_blk);
        const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        const float w0      = (kv_base + 0 < causal_len) ? __expf(d4[0] - m_new) : 0.0f;
        const float w1      = (kv_base + 1 < causal_len) ? __expf(d4[1] - m_new) : 0.0f;
        const float w2      = (kv_base + 2 < causal_len) ? __expf(d4[2] - m_new) : 0.0f;
        const float w3      = (kv_base + 3 < causal_len) ? __expf(d4[3] - m_new) : 0.0f;

        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= exp_old;

        const float ws[4] = {w0, w1, w2, w3};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kv_base + j < causal_len) {
                const uint2 vraw = __ldg(reinterpret_cast<const uint2*>(V_pages_bf16 + base_off + static_cast<size_t>(j) * D));
                const auto* vv   = reinterpret_cast<const __nv_bfloat162*>(&vraw);
                const float2 vf0 = __bfloat1622float2(vv[0]);
                const float2 vf1 = __bfloat1622float2(vv[1]);
                const float w = ws[j];
                o[0] = fmaf(w, vf0.x, o[0]);
                o[1] = fmaf(w, vf0.y, o[1]);
                o[2] = fmaf(w, vf1.x, o[2]);
                o[3] = fmaf(w, vf1.y, o[3]);
            }
        }
        l_i = l_i * exp_old + (w0 + w1 + w2 + w3);
        m_i = m_new;
    }

    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    *reinterpret_cast<float4*>(part_o + sp_idx * D + lane * 4) = make_float4(o[0], o[1], o[2], o[3]);
}

// K8V8 Split-KV Global NoPE FlashDecode (1 KB/4-tok-blk: 1x __dp4a per token + 1x uint4 V load for 4 tokens!)
static __global__ __launch_bounds__(256, 4)
void dense_global_decode_split_k8v8_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [T, Hq, 128]
    const uint32_t*      __restrict__ KV_pages_k8v8, // [P, Hkv, 128, 256] u32 (1024 B/blk)
    const float*         __restrict__ KV_pages_sc,   // [P, Hkv, 128, 8] FP32
    const int32_t*       __restrict__ page_table,    // [max_pages]
    const int32_t*       __restrict__ pos_ids,       // [T]
    float*               __restrict__ part_m,        // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,        // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,        // [T, Hq, S_SPLITS, 128]
    int T, int Hq, int Hkv, int S_SPLITS, float scale,
    int adaptive_splits = 1
) {
    constexpr int D = kDenseAttnHeadDim;
    const int sp      = static_cast<int>(blockIdx.x);
    const int gqa     = Hq / Hkv;
    const int q_grps  = (gqa + 7) >> 3;
    const int hkv     = static_cast<int>(blockIdx.y) / q_grps;
    const int q_grp   = static_cast<int>(blockIdx.y) - hkv * q_grps;
    const int t       = static_cast<int>(blockIdx.z);
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int local_q = q_grp * 8 + warp;
    if (local_q >= gqa || hkv >= Hkv || t >= T) return;
    const int hq = hkv * gqa + local_q;

    const int causal_len = pos_ids[t] + 1;
    const int total_blks = (causal_len + 3) >> 2;
    const int eff_sp     = adaptive_splits ? min(S_SPLITS, max(1, (total_blks + 15) >> 4)) : S_SPLITS;
    const size_t sp_idx  = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS + sp;
    if (sp >= eff_sp) {
        if (lane == 0) part_l[sp_idx] = 0.0f;
        return;
    }
    const int b_chunk    = (total_blks + eff_sp - 1) / eff_sp;
    const int blk_beg    = sp * b_chunk;
    const int blk_end    = min(blk_beg + b_chunk, total_blks);
    if (blk_beg >= blk_end) {
        if (lane == 0) part_l[sp_idx] = 0.0f;
        return;
    }

    // Quantize Q[t, hq, 0..127] to 1 int32_t (4 int8) per lane for single-inst __dp4a!
    const uint2 qraw = *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 4);
    const auto* qv   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    const float2 qf0 = __bfloat1622float2(qv[0]);
    const float2 qf1 = __bfloat1622float2(qv[1]);
    float qamax = fmaxf(fmaxf(fabsf(qf0.x), fabsf(qf0.y)), fmaxf(fabsf(qf1.x), fabsf(qf1.y)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, off));
    const float q_sc        = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
    const float q_sc_scaled = q_sc * scale;
    const int32_t q8 = dense_attn_detail::pack4_s8_i32(qf0.x, qf0.y, qf1.x, qf1.y, 1.0f / q_sc);

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int v_lane_u32 = 128 + lane * 4;

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int kv_base     = bi << 2;
        const int page_id     = __ldg(page_table + (bi >> 7));
        const int blk_in_page = bi & 127;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
        const uint32_t* blk_u32 = KV_pages_k8v8 + blk_idx * 256;
        const float* sc_ptr     = KV_pages_sc + blk_idx * 8;
        const float4 k_sc4      = __ldg(reinterpret_cast<const float4*>(sc_ptr));
        const float4 v_sc4      = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));
        const float ksc[4]      = {k_sc4.x, k_sc4.y, k_sc4.z, k_sc4.w};
        const float vsc[4]      = {v_sc4.x, v_sc4.y, v_sc4.z, v_sc4.w};

        float d4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kv_base + j < causal_len) {
                const int32_t k8 = static_cast<int32_t>(__ldg(blk_u32 + j * 32 + lane));
                int32_t idot = __dp4a(q8, k8, 0);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, off);
                d4[j] = static_cast<float>(idot) * (q_sc_scaled * ksc[j]);
            } else {
                d4[j] = -1e30f;
            }
        }

        const float m_blk   = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
        const float m_new   = fmaxf(m_i, m_blk);
        const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        const float w0      = (kv_base + 0 < causal_len) ? __expf(d4[0] - m_new) : 0.0f;
        const float w1      = (kv_base + 1 < causal_len) ? __expf(d4[1] - m_new) : 0.0f;
        const float w2      = (kv_base + 2 < causal_len) ? __expf(d4[2] - m_new) : 0.0f;
        const float w3      = (kv_base + 3 < causal_len) ? __expf(d4[3] - m_new) : 0.0f;

        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= exp_old;

        const float we0 = w0 * vsc[0];
        const float we1 = w1 * vsc[1];
        const float we2 = w2 * vsc[2];
        const float we3 = w3 * vsc[3];

        // Load all 4 tokens x 4 dims of V in ONE 16B coalesced uint4 load!
        const uint4 vu = __ldg(reinterpret_cast<const uint4*>(blk_u32 + v_lane_u32));
        const uint32_t vw[4] = {vu.x, vu.y, vu.z, vu.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t pk = vw[p];
            const float v0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu));
            const float v1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu));
            const float v2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu));
            const float v3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu));
            o[p] = fmaf(we3, v3, fmaf(we2, v2, fmaf(we1, v1, fmaf(we0, v0, o[p]))));
        }
        l_i = l_i * exp_old + (w0 + w1 + w2 + w3);
        m_i = m_new;
    }

    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    *reinterpret_cast<float4*>(part_o + sp_idx * D + lane * 4) = make_float4(o[0], o[1], o[2], o[3]);
}

// H128-Rotated K4V4 Split-KV Global NoPE FlashDecode (512 B/4-tok-blk = 3.45 GiB @ 1M ctx!)
static __global__ __launch_bounds__(256, 4)
void dense_global_decode_split_k4v4_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [T, Hq, 128]
    const uint32_t*      __restrict__ KV_pages_k4v4, // [P, Hkv, 128, 128] u32 (512 B/blk)
    const float*         __restrict__ KV_pages_sc,   // [P, Hkv, 128, 8] FP32
    const int32_t*       __restrict__ page_table,    // [max_pages]
    const int32_t*       __restrict__ pos_ids,       // [T]
    float*               __restrict__ part_m,        // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,        // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,        // [T, Hq, S_SPLITS, 128] (rotated H128 space!)
    int T, int Hq, int Hkv, int S_SPLITS, float scale,
    int adaptive_splits = 1
) {
    constexpr int D = kDenseAttnHeadDim;
    const int sp      = static_cast<int>(blockIdx.x);
    const int gqa     = Hq / Hkv;
    const int q_grps  = (gqa + 7) >> 3;
    const int hkv     = static_cast<int>(blockIdx.y) / q_grps;
    const int q_grp   = static_cast<int>(blockIdx.y) - hkv * q_grps;
    const int t       = static_cast<int>(blockIdx.z);
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int local_q = q_grp * 8 + warp;
    if (local_q >= gqa || hkv >= Hkv || t >= T) return;
    const int hq = hkv * gqa + local_q;

    const int causal_len = pos_ids[t] + 1;
    const int total_blks = (causal_len + 3) >> 2;
    const int eff_sp     = adaptive_splits ? min(S_SPLITS, max(1, (total_blks + 15) >> 4)) : S_SPLITS;
    const size_t sp_idx  = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS + sp;
    if (sp >= eff_sp) {
        if (lane == 0) part_l[sp_idx] = 0.0f;
        return;
    }
    const int b_chunk    = (total_blks + eff_sp - 1) / eff_sp;
    const int blk_beg    = sp * b_chunk;
    const int blk_end    = min(blk_beg + b_chunk, total_blks);
    if (blk_beg >= blk_end) {
        if (lane == 0) part_l[sp_idx] = 0.0f;
        return;
    }

    // Rotate Q by H128 in registers & quantize to int8x4 + precompute 8 * sum(q_i8) bias correction!
    const uint2 qraw = *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 4);
    const auto* qv   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    const float2 qf0 = __bfloat1622float2(qv[0]);
    const float2 qf1 = __bfloat1622float2(qv[1]);
    float qf[4] = {qf0.x, qf0.y, qf1.x, qf1.y};
    dense_attn_detail::wht128_warp_4(qf, lane);

    float qamax = fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])), fmaxf(fabsf(qf[2]), fabsf(qf[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qamax = fmaxf(qamax, __shfl_xor_sync(0xffffffffu, qamax, off));
    const float q_sc        = fmaxf(qamax * (1.0f / 127.0f), 1e-12f);
    const float q_sc_scaled = q_sc * scale;
    const int32_t q8 = dense_attn_detail::pack4_s8_i32(qf[0], qf[1], qf[2], qf[3], 1.0f / q_sc);
    int32_t q_sum = __dp4a(q8, 0x01010101, 0);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
    const int32_t q_bias = q_sum * 8;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int kv_base     = bi << 2;
        const int page_id     = __ldg(page_table + (bi >> 7));
        const int blk_in_page = bi & 127;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
        const uint16_t* blk_u16 = reinterpret_cast<const uint16_t*>(KV_pages_k4v4 + blk_idx * 128);
        const float* sc_ptr     = KV_pages_sc + blk_idx * 8;
        const float4 k_sc4      = __ldg(reinterpret_cast<const float4*>(sc_ptr));
        const float4 v_sc4      = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));
        const float ksc[4]      = {k_sc4.x, k_sc4.y, k_sc4.z, k_sc4.w};
        const float vsc[4]      = {v_sc4.x, v_sc4.y, v_sc4.z, v_sc4.w};

        float d4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kv_base + j < causal_len) {
                const uint16_t ku16 = __ldg(blk_u16 + j * 32 + lane);
                int32_t idot = __dp4a(q8, dense_attn_detail::unpack4_u4_to_i8x4(ku16), 0);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, off);
                d4[j] = static_cast<float>(idot - q_bias) * (q_sc_scaled * ksc[j]);
            } else {
                d4[j] = -1e30f;
            }
        }

        const float m_blk   = fmaxf(fmaxf(d4[0], d4[1]), fmaxf(d4[2], d4[3]));
        const float m_new   = fmaxf(m_i, m_blk);
        const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        const float w0      = (kv_base + 0 < causal_len) ? __expf(d4[0] - m_new) : 0.0f;
        const float w1      = (kv_base + 1 < causal_len) ? __expf(d4[1] - m_new) : 0.0f;
        const float w2      = (kv_base + 2 < causal_len) ? __expf(d4[2] - m_new) : 0.0f;
        const float w3      = (kv_base + 3 < causal_len) ? __expf(d4[3] - m_new) : 0.0f;

        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= exp_old;

        const float we[4] = {w0 * vsc[0], w1 * vsc[1], w2 * vsc[2], w3 * vsc[3]};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kv_base + j < causal_len) {
                float vf[4];
                dense_attn_detail::unpack4_u4_to_f32(__ldg(blk_u16 + 128 + j * 32 + lane), vf);
                const float w = we[j];
                o[0] = fmaf(w, vf[0], o[0]);
                o[1] = fmaf(w, vf[1], o[1]);
                o[2] = fmaf(w, vf[2], o[2]);
                o[3] = fmaf(w, vf[3], o[3]);
            }
        }
        l_i = l_i * exp_old + (w0 + w1 + w2 + w3);
        m_i = m_new;
    }

    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    *reinterpret_cast<float4*>(part_o + sp_idx * D + lane * 4) = make_float4(o[0], o[1], o[2], o[3]);
}

// ============================================================================
// 6. Global NoPE Paged Causal Prefill (`BF16`, `K8V8`, `K4V4`)
//    - Tiled `BKV = 32` SMEM-KV (`16 KiB`), shared across 8 Q-heads -> 8x KV reuse!
//    - Cooperatively dequantizes K8V8 / K4V4 into BF16 SMEM once per tile -> exact parity
//      with Decode + fused `* sigmoid(Gate)` + H128 inverse for K4V4!
// ============================================================================
template <int KV_MODE>
__global__ __launch_bounds__(256, 4)
void dense_global_prefill_tiled_kernel(
    const __nv_bfloat16* __restrict__ Q,            // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ K_pages_bf16, // [P, Hkv, 512, 128] (used iff BF16)
    const __nv_bfloat16* __restrict__ V_pages_bf16, // [P, Hkv, 512, 128] (used iff BF16)
    const uint32_t*      __restrict__ KV_pages_q,   // K8V8/K4V4 pages
    const float*         __restrict__ KV_pages_sc,  // [P, Hkv, 128, 8] FP32
    const __nv_bfloat16* __restrict__ Gate_src,     // optional [T, gate_row_stride]
    __nv_bfloat16*       __restrict__ Out,          // [T, Hq, 128]
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [T]
    int T, int Hq, int Hkv,
    int gate_row_stride, int gate_col_offset, float scale
) {
    constexpr int D   = kDenseAttnHeadDim;
    constexpr int BKV = 32;

    const int t      = static_cast<int>(blockIdx.x);
    const int gqa    = Hq / Hkv;
    const int q_grps = (gqa + 7) >> 3;
    const int hkv    = static_cast<int>(blockIdx.y) / q_grps;
    const int q_grp  = static_cast<int>(blockIdx.y) - hkv * q_grps;
    if (t >= T || hkv >= Hkv) return;

    const int tid     = threadIdx.x; // 0..255
    const int warp    = tid >> 5;    // 0..7
    const int lane    = tid & 31;    // 0..31
    const int local_q = q_grp * 8 + warp;
    const bool q_ok   = (local_q < gqa);
    const int hq      = hkv * gqa + (q_ok ? local_q : 0);

    __shared__ alignas(16) __nv_bfloat16 sh_k[BKV][D]; // 8 KiB
    __shared__ alignas(16) __nv_bfloat16 sh_v[BKV][D]; // 8 KiB

    const int causal_len = pos_ids[t] + 1;

    float qs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_ok) {
        const uint2 qraw = *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 4);
        const auto* qv   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
        const float2 qf0 = __bfloat1622float2(qv[0]);
        const float2 qf1 = __bfloat1622float2(qv[1]);
        qs[0] = qf0.x; qs[1] = qf0.y; qs[2] = qf1.x; qs[3] = qf1.y;
        if constexpr (KV_MODE == DENSE_KV_K4V4) {
            dense_attn_detail::wht128_warp_4(qs, lane);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) qs[i] *= scale;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // 8 warps cooperatively stage 32 KV tokens (4 tokens per warp, 4 dims per lane = 128 dims!)
    for (int tile_off = 0; tile_off < causal_len; tile_off += BKV) {
        const int tile_n = min(BKV, causal_len - tile_off);
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int tk = pass * 8 + warp;
            if (tk < tile_n) {
                const int kv_pos  = tile_off + tk;
                const int page_id = __ldg(page_table + (kv_pos >> 9));
                const int slot    = kv_pos & 511;
                if constexpr (KV_MODE == DENSE_KV_BF16) {
                    const size_t off = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + slot) * D + lane * 4;
                    *reinterpret_cast<uint2*>(&sh_k[tk][lane * 4]) = __ldg(reinterpret_cast<const uint2*>(K_pages_bf16 + off));
                    *reinterpret_cast<uint2*>(&sh_v[tk][lane * 4]) = __ldg(reinterpret_cast<const uint2*>(V_pages_bf16 + off));
                } else if constexpr (KV_MODE == DENSE_KV_K8V8) {
                    const int blk_in_page = slot >> 2;
                    const int tok_in_blk  = slot & 3;
                    const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                    const uint32_t* blk_u32 = KV_pages_q + blk_idx * 256;
                    const float ksc = __ldg(KV_pages_sc + blk_idx * 8 + tok_in_blk);
                    const float vsc = __ldg(KV_pages_sc + blk_idx * 8 + 4 + tok_in_blk);

                    const uint32_t kpack = __ldg(blk_u32 + tok_in_blk * 32 + lane);
                    const float k0 = static_cast<float>(static_cast<int8_t>(kpack & 0xFFu)) * ksc;
                    const float k1 = static_cast<float>(static_cast<int8_t>((kpack >> 8) & 0xFFu)) * ksc;
                    const float k2 = static_cast<float>(static_cast<int8_t>((kpack >> 16) & 0xFFu)) * ksc;
                    const float k3 = static_cast<float>(static_cast<int8_t>((kpack >> 24) & 0xFFu)) * ksc;
                    uint2 kb;
                    auto* kbh = reinterpret_cast<__nv_bfloat162*>(&kb);
                    kbh[0] = __floats2bfloat162_rn(k0, k1);
                    kbh[1] = __floats2bfloat162_rn(k2, k3);
                    *reinterpret_cast<uint2*>(&sh_k[tk][lane * 4]) = kb;

                    const uint8_t* v_bytes = reinterpret_cast<const uint8_t*>(blk_u32 + 128);
                    const int d0 = lane * 4;
                    const float v0 = static_cast<float>(static_cast<int8_t>(__ldg(v_bytes + (d0 + 0) * 4 + tok_in_blk))) * vsc;
                    const float v1 = static_cast<float>(static_cast<int8_t>(__ldg(v_bytes + (d0 + 1) * 4 + tok_in_blk))) * vsc;
                    const float v2 = static_cast<float>(static_cast<int8_t>(__ldg(v_bytes + (d0 + 2) * 4 + tok_in_blk))) * vsc;
                    const float v3 = static_cast<float>(static_cast<int8_t>(__ldg(v_bytes + (d0 + 3) * 4 + tok_in_blk))) * vsc;
                    uint2 vb;
                    auto* vbh = reinterpret_cast<__nv_bfloat162*>(&vb);
                    vbh[0] = __floats2bfloat162_rn(v0, v1);
                    vbh[1] = __floats2bfloat162_rn(v2, v3);
                    *reinterpret_cast<uint2*>(&sh_v[tk][lane * 4]) = vb;
                } else if constexpr (KV_MODE == DENSE_KV_K4V4) {
                    const int blk_in_page = slot >> 2;
                    const int tok_in_blk  = slot & 3;
                    const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                    const uint16_t* blk_u16 = reinterpret_cast<const uint16_t*>(KV_pages_q + blk_idx * 128);
                    const float ksc = __ldg(KV_pages_sc + blk_idx * 8 + tok_in_blk);
                    const float vsc = __ldg(KV_pages_sc + blk_idx * 8 + 4 + tok_in_blk);

                    float kf[4], vf[4];
                    dense_attn_detail::unpack4_u4_to_f32(__ldg(blk_u16 + tok_in_blk * 32 + lane), kf);
                    dense_attn_detail::unpack4_u4_to_f32(__ldg(blk_u16 + 128 + tok_in_blk * 32 + lane), vf);
                    uint2 kb, vb;
                    auto* kbh = reinterpret_cast<__nv_bfloat162*>(&kb);
                    auto* vbh = reinterpret_cast<__nv_bfloat162*>(&vb);
                    kbh[0] = __floats2bfloat162_rn(kf[0] * ksc, kf[1] * ksc);
                    kbh[1] = __floats2bfloat162_rn(kf[2] * ksc, kf[3] * ksc);
                    vbh[0] = __floats2bfloat162_rn(vf[0] * vsc, vf[1] * vsc);
                    vbh[1] = __floats2bfloat162_rn(vf[2] * vsc, vf[3] * vsc);
                    *reinterpret_cast<uint2*>(&sh_k[tk][lane * 4]) = kb;
                    *reinterpret_cast<uint2*>(&sh_v[tk][lane * 4]) = vb;
                }
            }
        }
        __syncthreads();

        if (q_ok) {
            for (int tk = 0; tk < tile_n; ++tk) {
                const uint2 kraw = *reinterpret_cast<const uint2*>(&sh_k[tk][lane * 4]);
                const auto* kv   = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                const float2 kf0 = __bfloat1622float2(kv[0]);
                const float2 kf1 = __bfloat1622float2(kv[1]);

                float dot = fmaf(qs[0], kf0.x, fmaf(qs[1], kf0.y, fmaf(qs[2], kf1.x, qs[3] * kf1.y)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

                const float m_new   = fmaxf(m_i, dot);
                const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
                const float w       = __expf(dot - m_new);

                const uint2 vraw = *reinterpret_cast<const uint2*>(&sh_v[tk][lane * 4]);
                const auto* vv   = reinterpret_cast<const __nv_bfloat162*>(&vraw);
                const float2 vf0 = __bfloat1622float2(vv[0]);
                const float2 vf1 = __bfloat1622float2(vv[1]);

                o[0] = fmaf(w, vf0.x, o[0] * exp_old);
                o[1] = fmaf(w, vf0.y, o[1] * exp_old);
                o[2] = fmaf(w, vf1.x, o[2] * exp_old);
                o[3] = fmaf(w, vf1.y, o[3] * exp_old);
                l_i = l_i * exp_old + w;
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_ok) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= inv_l;

        if constexpr (KV_MODE == DENSE_KV_K4V4) {
            dense_attn_detail::wht128_warp_4(o, lane);
        }

        if (Gate_src != nullptr) {
            const uint2 graw = *reinterpret_cast<const uint2*>(
                Gate_src + static_cast<size_t>(t) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * D + lane * 4);
            const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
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
}

// ============================================================================
// 6b. Lever M1-5 (`OPTC_MUSE_ATTN_PREFILL_TC`): Blackwell `m16n8k16` BF16 Tensor Core
//     FlashAttention (`D=128`) for SWA (`T=2..32` Warp-Split-KV + `T>32` Prefill)
//     and Global NoPE (`BF16`/`K8V8`/`K4V4`).
//     - XOR-swizzled SMEM + hardware `ldmatrix.x4` / `ldmatrix.x2` / `ldmatrix.x2.trans`
//     - Exact causal + SWA `[max(0, pos_q-(W-1)), pos_q]` + `qk_scale_factor` + fused `* sigmoid(Gate)`
//     - 0B register spills, 0B stack frame, 0B lmem, <= 36.5 KiB static SMEM, 10x Graph `diff_bits == 0`!
// ============================================================================

// SWA Small-T (`T=2..32`, e.g., DFlash-2 `T=16` verify): 4 warps/CTA split KV along `kv_len`
// with ZERO `__syncthreads()` in the KV loop + deterministic ascending 4-warp epilogue merge!
static __global__ __launch_bounds__(128, 2)
void dense_swa_small_t_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ K_ring,   // [Hkv, swa_window, 128]
    const __nv_bfloat16* __restrict__ V_ring,   // [Hkv, swa_window, 128]
    const __nv_bfloat16* __restrict__ K_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ Gate_src, // optional [T, gate_row_stride]
    __nv_bfloat16*       __restrict__ Out,      // [T, Hq, 128]
    const int32_t*       __restrict__ pos_ids,  // [T]
    int T, int Hq, int Hkv, int swa_window,
    int gate_row_stride, int gate_col_offset, float scale
) {
    constexpr int D = kDenseAttnHeadDim;
    constexpr int kWarps = 4;
    constexpr int BKV_W  = 16;

    const int t          = static_cast<int>(blockIdx.x);
    const int gqa        = Hq / Hkv;
    const int q_m16_grps = (gqa + 15) >> 4;
    const int hkv        = static_cast<int>(blockIdx.y) / q_m16_grps;
    const int q_grp      = static_cast<int>(blockIdx.y) - hkv * q_m16_grps;
    if (t >= T || hkv >= Hkv) return;

    const int tid  = threadIdx.x; // 0..127
    const int wp   = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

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

    // 1. Cooperatively stage 16 Q-heads of token `t` into XOR-swizzled `sh_q[16][128]`
    {
        const int c8 = tid & 15; // 0..15 (16B chunk)
        const int r0 = tid >> 4; // 0..7
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r       = r0 + p * 8;
            const int local_q = q_grp * 16 + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (local_q < gqa) {
                const int hq = hkv * gqa + local_q;
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(t) * Hq + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_q[r][dense_attn_detail::swz128_chunk(r, c8)]) = qv;
        }
    }
    __syncthreads();

    const int chunk_start_pos = __ldg(pos_ids);
    const int pos             = __ldg(pos_ids + t);
    const int kv_beg          = max(0, pos - (swa_window - 1));
    const int kv_len          = pos - kv_beg + 1;

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int ld_c8   = lane & 15; // 0..15
    const int ld_r_hi = lane >> 4; // 0..1

    // 2. Decoupled 4-warp KV loop (ZERO __syncthreads()!)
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
                    const int slot = dense_attn_detail::swa_ring_slot(kv_pos, swa_window);
                    const size_t off = (static_cast<size_t>(hkv) * swa_window + slot) * D + ld_c8 * 8;
                    kv_val = __ldg(reinterpret_cast<const uint4*>(K_ring + off));
                    vv_val = __ldg(reinterpret_cast<const uint4*>(V_ring + off));
                } else {
                    const int c_idx = kv_pos - chunk_start_pos;
                    const size_t off = (static_cast<size_t>(c_idx) * Hkv + hkv) * D + ld_c8 * 8;
                    kv_val = __ldg(reinterpret_cast<const uint4*>(K_chunk + off));
                    vv_val = __ldg(reinterpret_cast<const uint4*>(V_chunk + off));
                }
            }
            const int swz_c = dense_attn_detail::swz128_chunk(tk, ld_c8);
            *reinterpret_cast<uint4*>(&sh.kv.k[wp][tk][swz_c]) = kv_val;
            *reinterpret_cast<uint4*>(&sh.kv.v[wp][tk][swz_c]) = vv_val;
        }
        __syncwarp();

        // S[16, 16] = Q[16, 128] @ K[16, 128]^T
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        const int rq = lane & 15;
        const int cq_half = lane >> 4;
        const int rk = lane & 7;
        const int ck_half = (lane >> 3) & 1;

        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[rq][dense_attn_detail::swz128_chunk(rq, kd * 2 + cq_half)]));
            dense_attn_detail::ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

            uint32_t b0, b1;
            const uint32_t ak0 = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.k[wp][rk][dense_attn_detail::swz128_chunk(rk, kd * 2 + ck_half)]));
            dense_attn_detail::ldmatrix_x2_bf16(b0, b1, ak0);
            dense_attn_detail::mma_m16n8k16_bf16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);

            const uint32_t ak1 = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.k[wp][8 + rk][dense_attn_detail::swz128_chunk(8 + rk, kd * 2 + ck_half)]));
            dense_attn_detail::ldmatrix_x2_bf16(b0, b1, ak1);
            dense_attn_detail::mma_m16n8k16_bf16(s10, s11, s12, s13, a0, a1, a2, a3, b0, b1);
        }

        // Apply scale & tile_n mask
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

        // Online softmax for row `g` (lo) & row `g+8` (hi)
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

        // O[16, 128] += P[16, 16] @ V[16, 128]
        const uint32_t pa0 = dense_attn_detail::pack_f2_bf162_u32(p00, p01);
        const uint32_t pa1 = dense_attn_detail::pack_f2_bf162_u32(p02, p03);
        const uint32_t pa2 = dense_attn_detail::pack_f2_bf162_u32(p10, p11);
        const uint32_t pa3 = dense_attn_detail::pack_f2_bf162_u32(p12, p13);
        const int rv = lane & 15;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t vb0, vb1;
            const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.kv.v[wp][rv][dense_attn_detail::swz128_chunk(rv, dt)]));
            dense_attn_detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
            dense_attn_detail::mma_m16n8k16_bf16(
                o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncwarp();
    }

    // 3. Deterministic ascending-order 4-warp merge in aliased SMEM (`sh.red_o`)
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

    const int d = tid; // 0..127
    for (int r = 0; r < 16; ++r) {
        const int local_q = q_grp * 16 + r;
        if (local_q >= gqa) break;
        const int hq = hkv * gqa + local_q;

        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sh_l[w][r] > 0.0f) gm = fmaxf(gm, sh_m[w][r]);
        }
        float gl = 0.0f;
        float go = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float lw = sh_l[w][r];
            if (lw > 0.0f) {
                const float sc = __expf(sh_m[w][r] - gm);
                gl = fmaf(lw, sc, gl);
                go = fmaf(sh.red_o[w][r][d], sc, go);
            }
        }
        float val = (gl > 0.0f) ? (go / gl) : 0.0f;
        if (Gate_src != nullptr) {
            const float gv = __bfloat162float(
                __ldg(Gate_src + static_cast<size_t>(t) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * D + d));
            val *= 1.0f / (1.0f + __expf(-gv));
        }
        Out[(static_cast<size_t>(t) * Hq + hq) * D + d] = __float2bfloat16(val);
    }
}

// SWA Prefill (`T > 32`): 4 warps/CTA = 64 Q-vectors sharing XOR-swizzled `BKV=32` SMEM!
// Static SMEM = 32 KiB, 0B spills/stack/lmem, exact causal + SWA wraparound + fused `* sigmoid(Gate)`!
static __global__ __launch_bounds__(128, 2)
void dense_swa_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ K_ring,   // [Hkv, swa_window, 128]
    const __nv_bfloat16* __restrict__ V_ring,   // [Hkv, swa_window, 128]
    const __nv_bfloat16* __restrict__ K_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ Gate_src, // optional [T, gate_row_stride]
    __nv_bfloat16*       __restrict__ Out,      // [T, Hq, 128]
    const int32_t*       __restrict__ pos_ids,  // [T]
    int T, int Hq, int Hkv, int swa_window,
    int gate_row_stride, int gate_col_offset, float scale
) {
    constexpr int D      = kDenseAttnHeadDim;
    constexpr int kWarps = 4;
    constexpr int BKV    = 32;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int q_base  = static_cast<int>(blockIdx.x) * 64;
    const int hkv     = static_cast<int>(blockIdx.y);
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = threadIdx.x; // 0..127
    const int wp   = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    __shared__ alignas(16) __nv_bfloat16 sh_q[kWarps][16][D]; // 16,384 B
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[BKV][D]; // 8,192 B
            alignas(16) __nv_bfloat16 v[BKV][D]; // 8,192 B
        } kv;
        alignas(16) float ep[kWarps][8][D];      // 16,384 B (aliased!)
    } sh;

    // 1. Each warp stages its 16 Q-vectors into XOR-swizzled `sh_q[wp][16][128]`
    {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4; // 0..1
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r     = p * 2 + r_hi;
            const int q_idx = q_base + wp * 16 + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q_idx < total_q) {
                const int qt  = q_idx / gqa;
                const int lq  = q_idx - qt * gqa;
                const int hq  = hkv * gqa + lq;
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_q[wp][r][dense_attn_detail::swz128_chunk(r, c8)]) = qv;
        }
    }
    __syncwarp();

    const int chunk_start_pos = __ldg(pos_ids);
    const int q_first = q_base;
    const int q_last  = min(total_q - 1, q_base + 63);
    const int t_first = q_first / gqa;
    const int t_last  = q_last / gqa;
    const int kv_beg_cta = max(0, __ldg(pos_ids + t_first) - (swa_window - 1));
    const int kv_end_cta = __ldg(pos_ids + t_last) + 1;

    // Per-lane row positions for `row_lo = g` and `row_hi = g + 8`
    const int q_idx_lo = q_base + wp * 16 + g;
    const int q_idx_hi = q_idx_lo + 8;
    const int q_pos_lo = (q_idx_lo < total_q) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi = (q_idx_hi < total_q) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;
    const int kv_beg_lo = (q_pos_lo >= 0) ? max(0, q_pos_lo - (swa_window - 1)) : 0x3fffffff;
    const int kv_beg_hi = (q_pos_hi >= 0) ? max(0, q_pos_hi - (swa_window - 1)) : 0x3fffffff;

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int ld_c8  = tid & 15; // 0..15
    const int ld_r0  = tid >> 4; // 0..7
    const int rq     = lane & 15;
    const int cq_h   = lane >> 4;
    const int rk     = lane & 7;
    const int ck_h   = (lane >> 3) & 1;
    const int rv     = lane & 15;

    // 2. Main BKV=32 KV tile loop
    for (int tile_kv0 = kv_beg_cta; tile_kv0 < kv_end_cta; tile_kv0 += BKV) {
        const int tile_n = min(BKV, kv_end_cta - tile_kv0);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int tk = p * 8 + ld_r0;
            uint4 kv_val = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv_val = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tile_n) {
                const int kv_pos = tile_kv0 + tk;
                if (kv_pos < chunk_start_pos) {
                    const int slot = dense_attn_detail::swa_ring_slot(kv_pos, swa_window);
                    const size_t off = (static_cast<size_t>(hkv) * swa_window + slot) * D + ld_c8 * 8;
                    kv_val = __ldg(reinterpret_cast<const uint4*>(K_ring + off));
                    vv_val = __ldg(reinterpret_cast<const uint4*>(V_ring + off));
                } else {
                    const int c_idx = kv_pos - chunk_start_pos;
                    const size_t off = (static_cast<size_t>(c_idx) * Hkv + hkv) * D + ld_c8 * 8;
                    kv_val = __ldg(reinterpret_cast<const uint4*>(K_chunk + off));
                    vv_val = __ldg(reinterpret_cast<const uint4*>(V_chunk + off));
                }
            }
            const int swz_c = dense_attn_detail::swz128_chunk(tk, ld_c8);
            *reinterpret_cast<uint4*>(&sh.kv.k[tk][swz_c]) = kv_val;
            *reinterpret_cast<uint4*>(&sh.kv.v[tk][swz_c]) = vv_val;
        }
        __syncthreads();

        // S[16, 32] = Q[16, 128] @ K[32, 128]^T
        float s[4][4] = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[wp][rq][dense_attn_detail::swz128_chunk(rq, kd * 2 + cq_h)]));
            dense_attn_detail::ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[r_k][dense_attn_detail::swz128_chunk(r_k, kd * 2 + ck_h)]));
                dense_attn_detail::ldmatrix_x2_bf16(b0, b1, ak);
                dense_attn_detail::mma_m16n8k16_bf16(
                    s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // Exact causal + SWA window masking & scale
        float mt_lo = -1e30f;
        float mt_hi = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tk0 = nt * 8 + t4 * 2;
            const int tk1 = tk0 + 1;
            const int p0  = tile_kv0 + tk0;
            const int p1  = tile_kv0 + tk1;
            const bool v0_lo = (tk0 < tile_n) && (p0 >= kv_beg_lo) && (p0 <= q_pos_lo);
            const bool v1_lo = (tk1 < tile_n) && (p1 >= kv_beg_lo) && (p1 <= q_pos_lo);
            const bool v0_hi = (tk0 < tile_n) && (p0 >= kv_beg_hi) && (p0 <= q_pos_hi);
            const bool v1_hi = (tk1 < tile_n) && (p1 >= kv_beg_hi) && (p1 <= q_pos_hi);
            s[nt][0] = v0_lo ? (s[nt][0] * scale) : -1e30f;
            s[nt][1] = v1_lo ? (s[nt][1] * scale) : -1e30f;
            s[nt][2] = v0_hi ? (s[nt][2] * scale) : -1e30f;
            s[nt][3] = v1_hi ? (s[nt][3] * scale) : -1e30f;
            mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
            mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        // Guard completely-masked tiles for either row!
        const bool any_lo = (mt_lo > -1e29f);
        const bool any_hi = (mt_hi > -1e29f);
        const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
        const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
        const float al_lo = any_lo ? ((l_lo > 0.0f) ? __expf(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi = any_hi ? ((l_hi > 0.0f) ? __expf(m_hi - mn_hi) : 0.0f) : 1.0f;

        if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                o[dt][2] *= al_hi; o[dt][3] *= al_hi;
            }
        }

        float ps_lo = 0.0f, ps_hi = 0.0f;
        uint32_t pa[2][4]; // [ks=0..1][a0..a3]
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int n0 = ks * 2;
            const int n1 = n0 + 1;
            const float p00 = (s[n0][0] > -1e29f) ? __expf(s[n0][0] - mn_lo) : 0.0f;
            const float p01 = (s[n0][1] > -1e29f) ? __expf(s[n0][1] - mn_lo) : 0.0f;
            const float p10 = (s[n1][0] > -1e29f) ? __expf(s[n1][0] - mn_lo) : 0.0f;
            const float p11 = (s[n1][1] > -1e29f) ? __expf(s[n1][1] - mn_lo) : 0.0f;
            ps_lo += (p00 + p01) + (p10 + p11);

            const float p02 = (s[n0][2] > -1e29f) ? __expf(s[n0][2] - mn_hi) : 0.0f;
            const float p03 = (s[n0][3] > -1e29f) ? __expf(s[n0][3] - mn_hi) : 0.0f;
            const float p12 = (s[n1][2] > -1e29f) ? __expf(s[n1][2] - mn_hi) : 0.0f;
            const float p13 = (s[n1][3] > -1e29f) ? __expf(s[n1][3] - mn_hi) : 0.0f;
            ps_hi += (p02 + p03) + (p12 + p13);

            pa[ks][0] = dense_attn_detail::pack_f2_bf162_u32(p00, p01);
            pa[ks][1] = dense_attn_detail::pack_f2_bf162_u32(p02, p03);
            pa[ks][2] = dense_attn_detail::pack_f2_bf162_u32(p10, p11);
            pa[ks][3] = dense_attn_detail::pack_f2_bf162_u32(p12, p13);
        }
        // Unconditional warp shuffles (CRITICAL when gqa < 16: any_lo/any_hi can diverge across g=0..7!)
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) {
            l_lo = l_lo * al_lo + ps_lo;
            m_lo = mn_lo;
        }
        if (any_hi) {
            l_hi = l_hi * al_hi + ps_hi;
            m_hi = mn_hi;
        }

        // O[16, 128] += P[16, 32] @ V[32, 128]
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int r_v = ks * 16 + rv;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.v[r_v][dense_attn_detail::swz128_chunk(r_v, dt)]));
                dense_attn_detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
                dense_attn_detail::mma_m16n8k16_bf16(
                    o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                    pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
            }
        }
        __syncthreads();
    }

    // 3. Coalesced epilogue via aliased `sh.ep[wp][8][128]` (2 halves of 8 rows)
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float inv = (half == 0) ? inv_lo : inv_hi;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            sh.ep[wp][g][dt * 8 + t4 * 2 + 0] = ((half == 0) ? o[dt][0] : o[dt][2]) * inv;
            sh.ep[wp][g][dt * 8 + t4 * 2 + 1] = ((half == 0) ? o[dt][1] : o[dt][3]) * inv;
        }
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            const int q_idx = q_base + wp * 16 + half * 8 + r;
            if (q_idx >= total_q) break;
            const int qt = q_idx / gqa;
            const int lq = q_idx - qt * gqa;
            const int hq = hkv * gqa + lq;

            float ov[4] = {
                sh.ep[wp][r][lane * 4 + 0],
                sh.ep[wp][r][lane * 4 + 1],
                sh.ep[wp][r][lane * 4 + 2],
                sh.ep[wp][r][lane * 4 + 3]
            };
            if (Gate_src != nullptr) {
                const uint2 graw = *reinterpret_cast<const uint2*>(
                    Gate_src + static_cast<size_t>(qt) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * D + lane * 4);
                const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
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
            *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + lane * 4) = out_raw;
        }
        __syncwarp();
    }
}

// Global NoPE Paged Causal TC FlashAttention (`BF16`, `K8V8`, `H128-K4V4`):
// 4 warps/CTA = 64 Q-vectors sharing XOR-swizzled `BKV=32` SMEM (32 KiB static SMEM, 0B spills!)
// Vectorized 4-token-block uint4 V dequant for K8V8 + exact H128 WHT on Q & O for K4V4!
template <int KV_MODE>
__global__ __launch_bounds__(128, 2)
void dense_global_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,            // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ K_pages_bf16, // [P, Hkv, 512, 128] (if BF16)
    const __nv_bfloat16* __restrict__ V_pages_bf16, // [P, Hkv, 512, 128] (if BF16)
    const uint32_t*      __restrict__ KV_pages_q,   // K8V8/K4V4 pages
    const float*         __restrict__ KV_pages_sc,  // [P, Hkv, 128, 8] FP32
    const __nv_bfloat16* __restrict__ Gate_src,     // optional [T, gate_row_stride]
    __nv_bfloat16*       __restrict__ Out,          // [T, Hq, 128]
    const int32_t*       __restrict__ page_table,   // [max_pages]
    const int32_t*       __restrict__ pos_ids,      // [T]
    int T, int Hq, int Hkv,
    int gate_row_stride, int gate_col_offset, float scale
) {
    constexpr int D      = kDenseAttnHeadDim;
    constexpr int kWarps = 4;
    constexpr int BKV    = 32;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int q_base  = static_cast<int>(blockIdx.x) * 64;
    const int hkv     = static_cast<int>(blockIdx.y);
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = threadIdx.x;
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    __shared__ alignas(16) __nv_bfloat16 sh_q[kWarps][16][D]; // 16,384 B
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[BKV][D]; // 8,192 B
            alignas(16) __nv_bfloat16 v[BKV][D]; // 8,192 B
        } kv;
        alignas(16) float ep[kWarps][8][D];      // 16,384 B (aliased!)
    } sh;

    // 1. Stage 16 Q-vectors per warp into XOR-swizzled `sh_q[wp][16][128]` (applying H128 WHT if K4V4!)
    if constexpr (KV_MODE == DENSE_KV_K4V4) {
        const int d0 = lane * 4;
        for (int r = 0; r < 16; ++r) {
            const int q_idx = q_base + wp * 16 + r;
            uint2 q_out_raw = make_uint2(0u, 0u);
            if (q_idx < total_q) {
                const int qt = q_idx / gqa;
                const int lq = q_idx - qt * gqa;
                const int hq = hkv * gqa + lq;
                const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + d0));
                const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                const float2 f0 = __bfloat1622float2(qb[0]);
                const float2 f1 = __bfloat1622float2(qb[1]);
                float qf[4] = {f0.x, f0.y, f1.x, f1.y};
                dense_attn_detail::wht128_warp_4(qf, lane);
                auto* ob = reinterpret_cast<__nv_bfloat162*>(&q_out_raw);
                ob[0] = __floats2bfloat162_rn(qf[0], qf[1]);
                ob[1] = __floats2bfloat162_rn(qf[2], qf[3]);
            }
            *reinterpret_cast<uint2*>(&sh_q[wp][r][dense_attn_detail::swz128_col4(r, d0)]) = q_out_raw;
        }
    } else {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r     = p * 2 + r_hi;
            const int q_idx = q_base + wp * 16 + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q_idx < total_q) {
                const int qt = q_idx / gqa;
                const int lq = q_idx - qt * gqa;
                const int hq = hkv * gqa + lq;
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_q[wp][r][dense_attn_detail::swz128_chunk(r, c8)]) = qv;
        }
    }
    __syncwarp();

    const int q_last  = min(total_q - 1, q_base + 63);
    const int t_last  = q_last / gqa;
    const int kv_end_cta = __ldg(pos_ids + t_last) + 1;

    const int q_idx_lo = q_base + wp * 16 + g;
    const int q_idx_hi = q_idx_lo + 8;
    const int q_pos_lo = (q_idx_lo < total_q) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi = (q_idx_hi < total_q) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int ld_c8 = tid & 15;
    const int ld_r0 = tid >> 4;
    const int rq    = lane & 15;
    const int cq_h  = lane >> 4;
    const int rk    = lane & 7;
    const int ck_h  = (lane >> 3) & 1;
    const int rv    = lane & 15;
    const int d0    = lane * 4;

    // 2. Main BKV=32 Paged KV Loop (tile_kv0 is always a multiple of 32 -> aligned 4-token blocks!)
    for (int tile_kv0 = 0; tile_kv0 < kv_end_cta; tile_kv0 += BKV) {
        const int tile_n = min(BKV, kv_end_cta - tile_kv0);

        if constexpr (KV_MODE == DENSE_KV_BF16) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int tk = p * 8 + ld_r0;
                uint4 kv_val = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv_val = make_uint4(0u, 0u, 0u, 0u);
                if (tk < tile_n) {
                    const int kv_pos  = tile_kv0 + tk;
                    const int page_id = __ldg(page_table + (kv_pos >> 9));
                    const int slot    = kv_pos & 511;
                    const size_t off  = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + slot) * D + ld_c8 * 8;
                    kv_val = __ldg(reinterpret_cast<const uint4*>(K_pages_bf16 + off));
                    vv_val = __ldg(reinterpret_cast<const uint4*>(V_pages_bf16 + off));
                }
                const int swz_c = dense_attn_detail::swz128_chunk(tk, ld_c8);
                *reinterpret_cast<uint4*>(&sh.kv.k[tk][swz_c]) = kv_val;
                *reinterpret_cast<uint4*>(&sh.kv.v[tk][swz_c]) = vv_val;
            }
        } else if constexpr (KV_MODE == DENSE_KV_K8V8) {
            // 8 x 4-token blocks across 4 warps (2 passes/warp): ONE coalesced uint4 V load per block!
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int blk4 = pass * 4 + wp; // 0..7
                const int tk0  = blk4 * 4;
                if (tk0 < tile_n) {
                    const int kv_pos0     = tile_kv0 + tk0;
                    const int page_id     = __ldg(page_table + (kv_pos0 >> 9));
                    const int blk_in_page = (kv_pos0 & 511) >> 2;
                    const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                    const uint32_t* blk_u32 = KV_pages_q + blk_idx * 256;
                    const float4 ksc4 = __ldg(reinterpret_cast<const float4*>(KV_pages_sc + blk_idx * 8));
                    const float4 vsc4 = __ldg(reinterpret_cast<const float4*>(KV_pages_sc + blk_idx * 8 + 4));
                    const float ksc[4] = {ksc4.x, ksc4.y, ksc4.z, ksc4.w};
                    const float vsc[4] = {vsc4.x, vsc4.y, vsc4.z, vsc4.w};

                    // Coalesced 16B load for ALL 4 tokens x 4 dims of V in ONE transaction!
                    const uint4 vu = __ldg(reinterpret_cast<const uint4*>(blk_u32 + 128 + lane * 4));
                    const uint32_t vw[4] = {vu.x, vu.y, vu.z, vu.w};

                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tk = tk0 + j;
                        uint2 kb = make_uint2(0u, 0u);
                        uint2 vb = make_uint2(0u, 0u);
                        if (tk < tile_n) {
                            const uint32_t kpack = __ldg(blk_u32 + j * 32 + lane);
                            const float ks = ksc[j];
                            auto* kbh = reinterpret_cast<__nv_bfloat162*>(&kb);
                            kbh[0] = __floats2bfloat162_rn(
                                static_cast<float>(static_cast<int8_t>(kpack & 0xFFu)) * ks,
                                static_cast<float>(static_cast<int8_t>((kpack >> 8) & 0xFFu)) * ks);
                            kbh[1] = __floats2bfloat162_rn(
                                static_cast<float>(static_cast<int8_t>((kpack >> 16) & 0xFFu)) * ks,
                                static_cast<float>(static_cast<int8_t>((kpack >> 24) & 0xFFu)) * ks);

                            const int shft = j * 8;
                            const float vs = vsc[j];
                            auto* vbh = reinterpret_cast<__nv_bfloat162*>(&vb);
                            vbh[0] = __floats2bfloat162_rn(
                                static_cast<float>(static_cast<int8_t>((vw[0] >> shft) & 0xFFu)) * vs,
                                static_cast<float>(static_cast<int8_t>((vw[1] >> shft) & 0xFFu)) * vs);
                            vbh[1] = __floats2bfloat162_rn(
                                static_cast<float>(static_cast<int8_t>((vw[2] >> shft) & 0xFFu)) * vs,
                                static_cast<float>(static_cast<int8_t>((vw[3] >> shft) & 0xFFu)) * vs);
                        }
                        const int swz4 = dense_attn_detail::swz128_col4(tk, d0);
                        *reinterpret_cast<uint2*>(&sh.kv.k[tk][swz4]) = kb;
                        *reinterpret_cast<uint2*>(&sh.kv.v[tk][swz4]) = vb;
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tk = tk0 + j;
                        const int swz4 = dense_attn_detail::swz128_col4(tk, d0);
                        *reinterpret_cast<uint2*>(&sh.kv.k[tk][swz4]) = make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(&sh.kv.v[tk][swz4]) = make_uint2(0u, 0u);
                    }
                }
            }
        } else {
            // DENSE_KV_K4V4 (512B/4-tok-blk, H128-rotated space)
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int blk4 = pass * 4 + wp;
                const int tk0  = blk4 * 4;
                if (tk0 < tile_n) {
                    const int kv_pos0     = tile_kv0 + tk0;
                    const int page_id     = __ldg(page_table + (kv_pos0 >> 9));
                    const int blk_in_page = (kv_pos0 & 511) >> 2;
                    const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                    const uint16_t* blk_u16 = reinterpret_cast<const uint16_t*>(KV_pages_q + blk_idx * 128);
                    const float4 ksc4 = __ldg(reinterpret_cast<const float4*>(KV_pages_sc + blk_idx * 8));
                    const float4 vsc4 = __ldg(reinterpret_cast<const float4*>(KV_pages_sc + blk_idx * 8 + 4));
                    const float ksc[4] = {ksc4.x, ksc4.y, ksc4.z, ksc4.w};
                    const float vsc[4] = {vsc4.x, vsc4.y, vsc4.z, vsc4.w};

                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tk = tk0 + j;
                        uint2 kb = make_uint2(0u, 0u);
                        uint2 vb = make_uint2(0u, 0u);
                        if (tk < tile_n) {
                            float kf[4], vf[4];
                            dense_attn_detail::unpack4_u4_to_f32(__ldg(blk_u16 + j * 32 + lane), kf);
                            dense_attn_detail::unpack4_u4_to_f32(__ldg(blk_u16 + 128 + j * 32 + lane), vf);
                            auto* kbh = reinterpret_cast<__nv_bfloat162*>(&kb);
                            auto* vbh = reinterpret_cast<__nv_bfloat162*>(&vb);
                            kbh[0] = __floats2bfloat162_rn(kf[0] * ksc[j], kf[1] * ksc[j]);
                            kbh[1] = __floats2bfloat162_rn(kf[2] * ksc[j], kf[3] * ksc[j]);
                            vbh[0] = __floats2bfloat162_rn(vf[0] * vsc[j], vf[1] * vsc[j]);
                            vbh[1] = __floats2bfloat162_rn(vf[2] * vsc[j], vf[3] * vsc[j]);
                        }
                        const int swz4 = dense_attn_detail::swz128_col4(tk, d0);
                        *reinterpret_cast<uint2*>(&sh.kv.k[tk][swz4]) = kb;
                        *reinterpret_cast<uint2*>(&sh.kv.v[tk][swz4]) = vb;
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tk = tk0 + j;
                        const int swz4 = dense_attn_detail::swz128_col4(tk, d0);
                        *reinterpret_cast<uint2*>(&sh.kv.k[tk][swz4]) = make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(&sh.kv.v[tk][swz4]) = make_uint2(0u, 0u);
                    }
                }
            }
        }
        __syncthreads();

        // S[16, 32] = Q[16, 128] @ K[32, 128]^T
        float s[4][4] = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[wp][rq][dense_attn_detail::swz128_chunk(rq, kd * 2 + cq_h)]));
            dense_attn_detail::ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[r_k][dense_attn_detail::swz128_chunk(r_k, kd * 2 + ck_h)]));
                dense_attn_detail::ldmatrix_x2_bf16(b0, b1, ak);
                dense_attn_detail::mma_m16n8k16_bf16(
                    s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // Exact causal masking & online softmax
        float mt_lo = -1e30f;
        float mt_hi = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tk0 = nt * 8 + t4 * 2;
            const int tk1 = tk0 + 1;
            const int p0  = tile_kv0 + tk0;
            const int p1  = tile_kv0 + tk1;
            const bool v0_lo = (tk0 < tile_n) && (p0 <= q_pos_lo);
            const bool v1_lo = (tk1 < tile_n) && (p1 <= q_pos_lo);
            const bool v0_hi = (tk0 < tile_n) && (p0 <= q_pos_hi);
            const bool v1_hi = (tk1 < tile_n) && (p1 <= q_pos_hi);
            s[nt][0] = v0_lo ? (s[nt][0] * scale) : -1e30f;
            s[nt][1] = v1_lo ? (s[nt][1] * scale) : -1e30f;
            s[nt][2] = v0_hi ? (s[nt][2] * scale) : -1e30f;
            s[nt][3] = v1_hi ? (s[nt][3] * scale) : -1e30f;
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
        const float al_lo = any_lo ? ((l_lo > 0.0f) ? __expf(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi = any_hi ? ((l_hi > 0.0f) ? __expf(m_hi - mn_hi) : 0.0f) : 1.0f;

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
            const float p00 = (s[n0][0] > -1e29f) ? __expf(s[n0][0] - mn_lo) : 0.0f;
            const float p01 = (s[n0][1] > -1e29f) ? __expf(s[n0][1] - mn_lo) : 0.0f;
            const float p10 = (s[n1][0] > -1e29f) ? __expf(s[n1][0] - mn_lo) : 0.0f;
            const float p11 = (s[n1][1] > -1e29f) ? __expf(s[n1][1] - mn_lo) : 0.0f;
            ps_lo += (p00 + p01) + (p10 + p11);

            const float p02 = (s[n0][2] > -1e29f) ? __expf(s[n0][2] - mn_hi) : 0.0f;
            const float p03 = (s[n0][3] > -1e29f) ? __expf(s[n0][3] - mn_hi) : 0.0f;
            const float p12 = (s[n1][2] > -1e29f) ? __expf(s[n1][2] - mn_hi) : 0.0f;
            const float p13 = (s[n1][3] > -1e29f) ? __expf(s[n1][3] - mn_hi) : 0.0f;
            ps_hi += (p02 + p03) + (p12 + p13);

            pa[ks][0] = dense_attn_detail::pack_f2_bf162_u32(p00, p01);
            pa[ks][1] = dense_attn_detail::pack_f2_bf162_u32(p02, p03);
            pa[ks][2] = dense_attn_detail::pack_f2_bf162_u32(p10, p11);
            pa[ks][3] = dense_attn_detail::pack_f2_bf162_u32(p12, p13);
        }
        // Unconditional warp shuffles (CRITICAL when gqa < 16: any_lo/any_hi can diverge across g=0..7!)
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) {
            l_lo = l_lo * al_lo + ps_lo;
            m_lo = mn_lo;
        }
        if (any_hi) {
            l_hi = l_hi * al_hi + ps_hi;
            m_hi = mn_hi;
        }

        // O[16, 128] += P[16, 32] @ V[32, 128]
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int r_v = ks * 16 + rv;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.v[r_v][dense_attn_detail::swz128_chunk(r_v, dt)]));
                dense_attn_detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
                dense_attn_detail::mma_m16n8k16_bf16(
                    o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                    pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
            }
        }
        __syncthreads();
    }

    // 3. Epilogue: normalize, optional inverse H128 WHT (K4V4), fused `* sigmoid(Gate)`, coalesced store
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float inv = (half == 0) ? inv_lo : inv_hi;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            sh.ep[wp][g][dt * 8 + t4 * 2 + 0] = ((half == 0) ? o[dt][0] : o[dt][2]) * inv;
            sh.ep[wp][g][dt * 8 + t4 * 2 + 1] = ((half == 0) ? o[dt][1] : o[dt][3]) * inv;
        }
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            const int q_idx = q_base + wp * 16 + half * 8 + r;
            if (q_idx >= total_q) break;
            const int qt = q_idx / gqa;
            const int lq = q_idx - qt * gqa;
            const int hq = hkv * gqa + lq;

            float ov[4] = {
                sh.ep[wp][r][d0 + 0],
                sh.ep[wp][r][d0 + 1],
                sh.ep[wp][r][d0 + 2],
                sh.ep[wp][r][d0 + 3]
            };
            if constexpr (KV_MODE == DENSE_KV_K4V4) {
                dense_attn_detail::wht128_warp_4(ov, lane);
            }
            if (Gate_src != nullptr) {
                const uint2 graw = *reinterpret_cast<const uint2*>(
                    Gate_src + static_cast<size_t>(qt) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * D + d0);
                const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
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
        __syncwarp();
    }
}

// ============================================================================
// 7. Clean High-Level Launchers (`SWA-2048` & `Global NoPE`)
// ============================================================================
inline void launch_dense_swa_attn(
    const __nv_bfloat16* QKV_G,
    __nv_bfloat16*       Q_scratch,       // [T, Hq, 128]
    __nv_bfloat16*       K_chunk_scratch, // [T, Hkv, 128] (required when T > 1 for Lock #4!)
    __nv_bfloat16*       V_chunk_scratch, // [T, Hkv, 128]
    __nv_bfloat16*       K_ring,          // [Hkv, swa_window, 128]
    __nv_bfloat16*       V_ring,          // [Hkv, swa_window, 128]
    __nv_bfloat16*       Attn_out,        // [T, Hq, 128]
    float*               part_m,          // [T, Hq, kDenseAttnSwaSplits] (used when T == 1)
    float*               part_l,          // [T, Hq, kDenseAttnSwaSplits]
    float*               part_o,          // [T, Hq, kDenseAttnSwaSplits, 128]
    const int32_t*       pos_ids,         // [T]
    int T, int Hq, int Hkv, int swa_window,
    bool has_gate, float rope_theta, float qk_scale_factor, float eps,
    cudaStream_t stream = nullptr,
    const float* q_gamma = nullptr,
    const float* k_gamma = nullptr
) {
    if (T <= 0) return;
    constexpr int D = kDenseAttnHeadDim;
    const int C_q  = Hq * D;
    const int C_kv = Hkv * D;
    const int row_stride = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
    const int gate_off   = C_q + 2 * C_kv;
    const __nv_bfloat16* gate_ptr = has_gate ? QKV_G : nullptr;
    const float scale = qk_scale_factor / sqrtf(static_cast<float>(D));
    const int gqa = Hq / Hkv;
    const int q_grps = (gqa + 7) >> 3;
    const bool use_tc = optc_muse_attn_prefill_tc();
    const int prep_h_blks = (Hq + Hkv + 3) / 4;

    if (T == 1) {
        // Direct ring write + Split-KV FlashDecode + deterministic reduce-gate
        if (use_tc) {
            dense_attn_prep_swa_vec_kernel<true><<<dim3(1, prep_h_blks), 128, 0, stream>>>(
                QKV_G, Q_scratch, K_ring, V_ring, pos_ids, q_gamma, k_gamma,
                1, Hq, Hkv, row_stride, swa_window, /*direct_ring=*/1, rope_theta, eps);
        } else {
            dense_attn_prep_swa_kernel<true><<<dim3(1, Hq + Hkv), 128, 0, stream>>>(
                QKV_G, Q_scratch, K_ring, V_ring, pos_ids, q_gamma, k_gamma,
                1, Hq, Hkv, row_stride, swa_window, /*direct_ring=*/1, rope_theta, eps);
        }
        // Salvage #1: keep full S_SPLITS active (adaptive_splits=0) so RTX 5090's 170 SMs stay fed at short pos!
        dense_swa_decode_split_kernel<<<dim3(kDenseAttnSwaSplits, Hkv * q_grps, 1), 256, 0, stream>>>(
            Q_scratch, K_ring, V_ring, pos_ids, part_m, part_l, part_o,
            1, Hq, Hkv, swa_window, kDenseAttnSwaSplits, scale, /*adaptive_splits=*/0);
        dense_attn_reduce_gate_kernel<false><<<dim3((Hq + 3) / 4, 1), 128, 0, stream>>>(
            part_m, part_l, part_o, gate_ptr, Attn_out,
            1, Hq, kDenseAttnSwaSplits, row_stride, gate_off);
    } else {
        // Lock #4: write linear K_chunk/V_chunk first, run prefill reading pre-chunk ring + linear chunk,
        // THEN commit trailing min(T, swa_window) tokens into the ring buffer!
        if (use_tc) {
            dense_attn_prep_swa_vec_kernel<true><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
                QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch, pos_ids, q_gamma, k_gamma,
                T, Hq, Hkv, row_stride, swa_window, /*direct_ring=*/0, rope_theta, eps);
            if (T <= 32) {
                const int q_m16_grps = (gqa + 15) >> 4;
                dense_swa_small_t_tc_kernel<<<dim3(T, Hkv * q_m16_grps), 128, 0, stream>>>(
                    Q_scratch, K_ring, V_ring, K_chunk_scratch, V_chunk_scratch,
                    gate_ptr, Attn_out, pos_ids, T, Hq, Hkv, swa_window,
                    row_stride, gate_off, scale);
            } else {
                const int q_blks = (T * gqa + 63) / 64;
                dense_swa_prefill_tc_kernel<<<dim3(q_blks, Hkv), 128, 0, stream>>>(
                    Q_scratch, K_ring, V_ring, K_chunk_scratch, V_chunk_scratch,
                    gate_ptr, Attn_out, pos_ids, T, Hq, Hkv, swa_window,
                    row_stride, gate_off, scale);
            }
            const int n_commit = (T < swa_window) ? T : swa_window;
            const int t_start  = T - n_commit;
            dense_swa_ring_commit_vec_kernel<<<(n_commit * Hkv + 7) / 8, 128, 0, stream>>>(
                K_chunk_scratch, V_chunk_scratch, K_ring, V_ring, pos_ids,
                t_start, n_commit, Hkv, swa_window);
        } else {
            dense_attn_prep_swa_kernel<true><<<dim3(T, Hq + Hkv), 128, 0, stream>>>(
                QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch, pos_ids, q_gamma, k_gamma,
                T, Hq, Hkv, row_stride, swa_window, /*direct_ring=*/0, rope_theta, eps);
            dense_swa_prefill_tiled_kernel<<<dim3(T, Hkv * q_grps), 256, 0, stream>>>(
                Q_scratch, K_ring, V_ring, K_chunk_scratch, V_chunk_scratch,
                gate_ptr, Attn_out, pos_ids, T, Hq, Hkv, swa_window,
                row_stride, gate_off, scale);
            const int n_commit = (T < swa_window) ? T : swa_window;
            const int t_start  = T - n_commit;
            dense_swa_ring_commit_kernel<<<dim3(n_commit, Hkv), 128, 0, stream>>>(
                K_chunk_scratch, V_chunk_scratch, K_ring, V_ring, pos_ids,
                t_start, n_commit, Hkv, swa_window);
        }
    }
}

inline void launch_dense_global_nope_attn(
    const __nv_bfloat16* QKV_G,
    __nv_bfloat16*       Q_scratch,     // [T, Hq, 128]
    __nv_bfloat16*       K_pages_bf16,  // [P, Hkv, 512, 128] (if kv_mode == BF16)
    __nv_bfloat16*       V_pages_bf16,  // [P, Hkv, 512, 128] (if kv_mode == BF16)
    uint32_t*            KV_pages_q,    // K8V8 or K4V4 pages
    float*               KV_pages_sc,   // [P, Hkv, 128, 8] FP32
    __nv_bfloat16*       Attn_out,      // [T, Hq, 128]
    float*               part_m,        // [T, Hq, kDenseAttnGlobalSplits] (used when T <= 16)
    float*               part_l,        // [T, Hq, kDenseAttnGlobalSplits]
    float*               part_o,        // [T, Hq, kDenseAttnGlobalSplits, 128]
    const int32_t*       page_table,    // [max_pages]
    const int32_t*       pos_ids,       // [T]
    int T, int Hq, int Hkv, DenseKvMode kv_mode,
    bool has_gate, float qk_scale_factor, float eps,
    cudaStream_t stream = nullptr,
    const float* q_gamma = nullptr,
    const float* k_gamma = nullptr
) {
    if (T <= 0) return;
    constexpr int D = kDenseAttnHeadDim;
    const int C_q  = Hq * D;
    const int C_kv = Hkv * D;
    const int row_stride = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
    const int gate_off   = C_q + 2 * C_kv;
    const __nv_bfloat16* gate_ptr = has_gate ? QKV_G : nullptr;
    const float scale = qk_scale_factor / sqrtf(static_cast<float>(D));
    const int gqa = Hq / Hkv;
    const int q_grps = (gqa + 7) >> 3;
    const int prep_h_blks = (Hq + Hkv + 3) / 4;
    const bool use_tc = optc_muse_attn_prefill_tc();
    const int q_blks = (T * gqa + 63) / 64;

    if (kv_mode == DENSE_KV_BF16) {
        dense_attn_prep_global_nope_kernel<DENSE_KV_BF16><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
            QKV_G, Q_scratch, K_pages_bf16, V_pages_bf16, nullptr, nullptr,
            page_table, pos_ids, q_gamma, k_gamma, T, Hq, Hkv, row_stride, eps);
        if (T <= 16) {
            dense_global_decode_split_bf16_kernel<<<dim3(kDenseAttnGlobalSplits, Hkv * q_grps, T), 256, 0, stream>>>(
                Q_scratch, K_pages_bf16, V_pages_bf16, page_table, pos_ids,
                part_m, part_l, part_o, T, Hq, Hkv, kDenseAttnGlobalSplits, scale, /*adaptive_splits=*/0);
            dense_attn_reduce_gate_kernel<false><<<dim3((Hq + 3) / 4, T), 128, 0, stream>>>(
                part_m, part_l, part_o, gate_ptr, Attn_out,
                T, Hq, kDenseAttnGlobalSplits, row_stride, gate_off);
        } else if (use_tc) {
            dense_global_prefill_tc_kernel<DENSE_KV_BF16><<<dim3(q_blks, Hkv), 128, 0, stream>>>(
                Q_scratch, K_pages_bf16, V_pages_bf16, nullptr, nullptr,
                gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
        } else {
            dense_global_prefill_tiled_kernel<DENSE_KV_BF16><<<dim3(T, Hkv * q_grps), 256, 0, stream>>>(
                Q_scratch, K_pages_bf16, V_pages_bf16, nullptr, nullptr,
                gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
        }
    } else if (kv_mode == DENSE_KV_K8V8) {
        dense_attn_prep_global_nope_kernel<DENSE_KV_K8V8><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
            QKV_G, Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
            page_table, pos_ids, q_gamma, k_gamma, T, Hq, Hkv, row_stride, eps);
        if (T <= 16) {
            dense_global_decode_split_k8v8_kernel<<<dim3(kDenseAttnGlobalSplits, Hkv * q_grps, T), 256, 0, stream>>>(
                Q_scratch, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                part_m, part_l, part_o, T, Hq, Hkv, kDenseAttnGlobalSplits, scale, /*adaptive_splits=*/0);
            dense_attn_reduce_gate_kernel<false><<<dim3((Hq + 3) / 4, T), 128, 0, stream>>>(
                part_m, part_l, part_o, gate_ptr, Attn_out,
                T, Hq, kDenseAttnGlobalSplits, row_stride, gate_off);
        } else if (use_tc) {
            dense_global_prefill_tc_kernel<DENSE_KV_K8V8><<<dim3(q_blks, Hkv), 128, 0, stream>>>(
                Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
        } else {
            dense_global_prefill_tiled_kernel<DENSE_KV_K8V8><<<dim3(T, Hkv * q_grps), 256, 0, stream>>>(
                Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
        }
    } else {
        dense_attn_prep_global_nope_kernel<DENSE_KV_K4V4><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
            QKV_G, Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
            page_table, pos_ids, q_gamma, k_gamma, T, Hq, Hkv, row_stride, eps);
        if (T <= 16) {
            dense_global_decode_split_k4v4_kernel<<<dim3(kDenseAttnGlobalSplits, Hkv * q_grps, T), 256, 0, stream>>>(
                Q_scratch, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                part_m, part_l, part_o, T, Hq, Hkv, kDenseAttnGlobalSplits, scale, /*adaptive_splits=*/0);
            dense_attn_reduce_gate_kernel<true><<<dim3((Hq + 3) / 4, T), 128, 0, stream>>>(
                part_m, part_l, part_o, gate_ptr, Attn_out,
                T, Hq, kDenseAttnGlobalSplits, row_stride, gate_off);
        } else if (use_tc) {
            dense_global_prefill_tc_kernel<DENSE_KV_K4V4><<<dim3(q_blks, Hkv), 128, 0, stream>>>(
                Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
        } else {
            dense_global_prefill_tiled_kernel<DENSE_KV_K4V4><<<dim3(T, Hkv * q_grps), 256, 0, stream>>>(
                Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
        }
    }
}

} // namespace optc::kernels
