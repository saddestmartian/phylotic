#pragma once
// DEFECT Track 2 (arXiv:2612.22714) Main QSA KV Cache CUDA Kernels (`qsa_defect_kv.cuh`)
// Target: RTX 5090 (sm_120a Blackwell), CUDA 13.2
//
// Contiguous 544-Byte per-4-token-block Main QSA KV Layout (`136 B / tok / hkv` = exact `2.125 BPE`,
// ZERO external `KV_pages_sc` buffer -> `-48.48%` Main KV VRAM vs K4V4's `1,056 B/blk`!):
//   KV_pages_defect : [max_pages, Hkv, 128_blks, 136] uint32_t  (544 B / 4-tok block = 17 x 32B sectors)
//     - u32 [  0 ..  63] (256 B) : K_codes[4_toks][16_u32]   (64 B / tok = 2.000 BPE)
//     - u32 [ 64 .. 127] (256 B) : V_int2[4_toks][16_u32]    (64 B / tok = 2.000 BPE)
//     - u32 [128 .. 135] ( 32 B) : Meta[4_toks][2_u32]       ( 8 B / tok = 0.250 BPE)
//
// Supports TWO seamless modes in the EXACT same 544 B/blk layout + Rolling FP16 Tail:
//   Mode 0 — Zero-Calibration Universal (`desc.cb_k == nullptr`):
//     - K (post-RoPE): H128 * D_128 orthogonal Rademacher-Hadamard (2 halves of 128 dims) +
//       Lloyd-Max optimal 2-bit Gaussian codes (`64 B/tok`) + 2 x FP16 half-scales (`4 B/tok`).
//     - V: H128 * D_128 orthogonal Rademacher-Hadamard + Lloyd-Max 2-bit (`64 B/tok`) +
//       2 x FP16 half-scales (`4 B/tok`).
//     - Zero calibration required; works out of the box on Qwen4, Flash-Next, and Nano!
//   Mode 1 — Calibrated DEFECT Track 2 `DKM1` (`desc.cb_k != nullptr`):
//     - K (pre-RoPE): Per-(layer, hkv, pair) calibrated 2D-VQ, 128 pairs x 4b/pair = 16 __half2
//       centroids/pair (`8 KB` SMEM, `64 B/tok`, 0 B scale!). Exploits Partial-IMRoPE (`N_ROT=64`):
//       75% of K (96/128 pairs) is pure NoPE (ZERO runtime RoPE trig!), 25% (32/128 pairs) uses
//       block-4 2-FMA angle recurrence.
//     - V: H64 * D_64 orthogonal Rademacher-Hadamard (4 groups of 64 dims) + Lloyd-Max 2-bit
//       (`64 B/tok`) + 4 x FP16 quarter-scales (`8 B/tok` = 32 B/blk!).
//
// Reuses `RollingTailView<TailT>` & `RollingTailConstView<TailT>` from `qsa_k4v4.cuh` so the
// newest `tail_pages` (default 2 = 1,024 tokens) remain lossless FP16 and flush seamlessly into
// 544 B/blk DEFECT history. All kernels are 0 B spill / 0 B stack / CUDA-Graph capturable!

#include "qsa_k4v4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace optc::kernels::qsa_defect {

static constexpr int kPageTokens       = 512;
static constexpr int kBlockTokens      = 4;
static constexpr int kBlocksPerPage    = 128;
static constexpr int kDefectBlockBytes = 544;
static constexpr int kDefectBlockU32   = 136; // 64 (K) + 64 (V) + 8 (Meta)
static constexpr int kDefectKOffU32    = 0;
static constexpr int kDefectVOffU32    = 64;
static constexpr int kDefectMetaOffU32 = 128;
static constexpr int kDefectPageBytesPerHkv = kBlocksPerPage * kDefectBlockBytes; // 69,632 B
static constexpr int kDefectFlashSplits = 42;
static constexpr int kMaxDecodeSplits   = 128;
static constexpr int kPairsPerHead256   = 128;
static constexpr int kCentroidsPerPair  = 16;
static constexpr int kCodebookElemsPerHkv = kPairsPerHead256 * kCentroidsPerPair; // 2,048 __half2 = 8,192 B

// Per-layer descriptor for DEFECT Track 2 Main QSA KV (`D == 256`).
// When `cb_k == nullptr`, kernels automatically run Mode 0 (Zero-Cal H128*D_128 Lloyd-Max 2-bit).
// When `cb_k != nullptr`, `cb_k` points to `[Hkv, 128, 16]` __half2 centroids (16B-aligned).
struct DefectMainKvLayerDesc {
    const __half2* cb_k       = nullptr;
    float          rope_theta = 10000000.0f;

    __host__ __device__ __forceinline__ bool has_codebook() const noexcept {
        return cb_k != nullptr;
    }
};

namespace detail {

// Optimal 2-bit Gaussian Lloyd-Max constants:
//   Thresholds: {-0.9815988, 0.0, +0.9815988}
//   Levels:     {-1.5104176, -0.4527800, +0.4527800, +1.5104176}
//   2-bit encoding: bit 1 = sign (1 => +, 0 => -), bit 0 = outer (1 => 1.5104, 0 => 0.4528)
static constexpr float    kLm2Thresh = 0.9815988f;
static constexpr uint32_t kLm2LoBits = 0x3EE7D2C5u; // +0.4527800f
static constexpr uint32_t kLm2HiBits = 0x3FC1555Eu; // +1.5104176f

// Balanced deterministic Rademacher sign masks (exact 32 ones / 32 zeros per 64-dim quarter)
__device__ __forceinline__ float rademacher_sign(int d) {
    static constexpr uint64_t kMasks[4] = {
        0xA5C3965A3C69A53Cull,
        0x5A3C69A5C3965A63ull,
        0x965AA53C5A63C396ull,
        0x69A55AC3A59C3C69ull
    };
    const uint64_t m = kMasks[(d >> 6) & 3];
    return ((m >> (d & 63)) & 1ull) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void apply_rademacher_8(float (&v)[8], int d0) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= rademacher_sign(d0 + i);
    }
}

// Orthogonal H128 across 2 independent 16-lane halves (lanes 0..15 = d 0..127, lanes 16..31 = d 128..255)
// ZERO SMEM, 3 register butterflies + 4 warp shuffles! Exact involution (H128 * H128 = I).
__device__ __forceinline__ void wht128_half_warp_8(float (&v)[8], int lane, float extra_scale = 1.0f) {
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
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    const float sc = 0.08838834764831845f * extra_scale; // 1 / sqrt(128)
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
}

// Orthogonal H64 across 4 independent 8-lane quarters (8 dims/lane, ZERO SMEM, 3 warp shuffles!)
__device__ __forceinline__ void wht64_qtr_warp_8(float (&v)[8], int lane, float extra_scale = 1.0f) {
    qsa_k4v4_detail::wht64_warp_8(v, lane, extra_scale);
}

// Branch-free, LUT-free, 0-spill Lloyd-Max 2-bit encode (8 floats -> uint16_t)
__device__ __forceinline__ uint16_t pack8_lm2(const float (&v)[8], float inv_sigma) {
    uint32_t packed = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float u = v[i] * inv_sigma;
        const uint32_t code = (u >= 0.0f ? 2u : 0u) | (fabsf(u) >= kLm2Thresh ? 1u : 0u);
        packed |= (code << (2 * i));
    }
    return static_cast<uint16_t>(packed);
}

// Branch-free IEEE-754 sign-bit + magnitude select Lloyd-Max 2-bit decode
__device__ __forceinline__ float decode_lm2_1(uint32_t code2) {
    const uint32_t mag  = (code2 & 1u) ? kLm2HiBits : kLm2LoBits;
    const uint32_t sign = ((~code2) & 2u) << 30;
    return __uint_as_float(mag | sign);
}

__device__ __forceinline__ void unpack8_lm2(uint32_t u16, float scale, float (&out)[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = decode_lm2_1((u16 >> (2 * i)) & 3u) * scale;
    }
}

// Per-128-dim-half RMS scale (lanes 0..15 reduce half 0; lanes 16..31 reduce half 1)
// Clamped to [1e-6, 43000.0] so FP16 packing never overflows +inf and 1.5104*scale fits FP16 MMA!
__device__ __forceinline__ float compute_rms_half128(const float (&v)[8]) {
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    return fminf(fmaxf(sqrtf(ss * (1.0f / 128.0f)), 1e-6f), 43000.0f);
}

// Per-64-dim-quarter RMS scale (each 8-lane group reduces its 64 dims)
__device__ __forceinline__ float compute_rms_qtr64(const float (&v)[8]) {
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    return fminf(fmaxf(sqrtf(ss * (1.0f / 64.0f)), 1e-6f), 43000.0f);
}

// Pack 32 uint16_t values across warp lanes into 16 contiguous uint32_t (64 B coalesced store)
__device__ __forceinline__ void store_warp_u16_as_u32x16(uint32_t* dst_u32, uint16_t val, int lane) {
    const uint32_t lo = static_cast<uint32_t>(val);
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, lo, 1);
    if ((lane & 1) == 0) {
        dst_u32[lane >> 1] = lo | (hi << 16);
    }
}

// Load lane's uint16_t from 16 contiguous uint32_t (64 B coalesced load)
__device__ __forceinline__ uint32_t load_warp_u16_from_u32x16(const uint32_t* src_u32, int lane) {
    const uint32_t w = __ldg(src_u32 + (lane >> 1));
    return (lane & 1) ? (w >> 16) : (w & 0xFFFFu);
}

// Helper: pack two floats into __half2 raw uint32_t
__device__ __forceinline__ uint32_t pack_f2_half2_u32(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Exact RMSNorm ONLY (no RoPE) for D=256 (32 lanes x 8 dims/lane)
__device__ __forceinline__ void apply_qsa_rmsnorm_only_vec8_d256(
    float (&v)[8],
    const float* __restrict__ gamma,
    int lane,
    float eps
) {
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);
    const int d0 = lane * 8;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + d0));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + d0 + 4));
    v[0] *= inv_rms * g0.x; v[1] *= inv_rms * g0.y;
    v[2] *= inv_rms * g0.z; v[3] *= inv_rms * g0.w;
    v[4] *= inv_rms * g1.x; v[5] *= inv_rms * g1.y;
    v[6] *= inv_rms * g1.z; v[7] *= inv_rms * g1.w;
}

// Accurate Partial-IMRoPE(64) frequency & 2M-safe phase reduction (matches qsa_k4v4.cuh + double mod 2pi!)
__device__ __forceinline__ double rope_inv_freq_d64_f64(int pair_idx, float rope_theta) {
    return pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(pair_idx) / 64.0);
}

__device__ __forceinline__ void rope_sincos_2m_safe(int pos, double inv_freq, float& sn, float& cs) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647692;
    const double ang = static_cast<double>(pos) * inv_freq;
    const double red = ang - kTwoPi * floor(ang * kInvTwoPi);
    sincosf(static_cast<float>(red), &sn, &cs);
}

// Apply forward (+1) or inverse (-1) Partial-IMRoPE(64) on D=256 (32 lanes x 8 dims/lane).
// Lanes 0..3 hold dims 0..31; lanes 4..7 hold dims 32..63; lanes 8..31 (NoPE) are untouched!
template <int N_ROT, int DIR>
__device__ __forceinline__ void apply_partial_imrope_vec8_d256(
    float (&v)[8], int lane, int pos, float rope_theta
) {
    if constexpr (N_ROT == 64) {
        const bool is_rot = (lane < 8);
        const int  rot_d0 = (lane & 3) * 8;
        const bool is_hi  = (lane >= 4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[i], 4);
            if (is_rot) {
                const int    pair_idx = rot_d0 + i;
                const double inv_f    = rope_inv_freq_d64_f64(pair_idx, rope_theta);
                float sn, cs;
                rope_sincos_2m_safe(pos, inv_f, sn, cs);
                if constexpr (DIR < 0) sn = -sn;
                const float x = is_hi ? peer : v[i];
                const float y = is_hi ? v[i] : peer;
                v[i] = is_hi ? (x * sn + y * cs) : (x * cs - y * sn);
            }
        }
    }
}

// Repack 8 consecutive dims/lane (`kf[0..7]` in lane 0..31) into 4 2D pairs/lane for D=256:
//   - N_ROT == 64:
//       lanes 0..7 : RoPE pairs p = 4*lane + s -> dims (p, p + 32)
//       lanes 8..31: NoPE pairs p = 4*lane + s -> dims (64 + 2*(p-32), 64 + 2*(p-32) + 1) (already local!)
//   - N_ROT == 0:
//       all lanes 0..31: NoPE pairs p = 4*lane + s -> dims (2*p, 2*p + 1) (already local!)
template <int N_ROT>
__device__ __forceinline__ void gather_4pairs_from_vec8_d256(
    const float (&kf)[8], int lane, float (&px)[4], float (&py)[4]
) {
    if constexpr (N_ROT == 64) {
        const int src_lo = lane >> 1;      // 0..3 for lane 0..7
        const int src_hi = src_lo + 4;     // 4..7 for lane 0..7
        const int half4  = (lane & 1) * 4; // 0 or 4
        float lo_a[4], lo_b[4], hi_a[4], hi_b[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            lo_a[s] = __shfl_sync(0xffffffffu, kf[s],     src_lo);
            lo_b[s] = __shfl_sync(0xffffffffu, kf[s + 4], src_lo);
            hi_a[s] = __shfl_sync(0xffffffffu, kf[s],     src_hi);
            hi_b[s] = __shfl_sync(0xffffffffu, kf[s + 4], src_hi);
        }
        if (lane < 8) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                px[s] = half4 ? lo_b[s] : lo_a[s];
                py[s] = half4 ? hi_b[s] : hi_a[s];
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                px[s] = kf[2 * s + 0];
                py[s] = kf[2 * s + 1];
            }
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            px[s] = kf[2 * s + 0];
            py[s] = kf[2 * s + 1];
        }
    }
}

// Encode 4 pairs (px[0..3], py[0..3]) in lane `lane` against 16-centroid 2D codebook `cb_hkv[128*16]`
// Returns uint16_t packing 4 4-bit codes in nibbles 0..3.
__device__ __forceinline__ uint16_t encode_4pairs_vq16(
    const float (&px)[4], const float (&py)[4],
    const __half2* __restrict__ cb_hkv,
    int lane
) {
    uint32_t out = 0u;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int p = lane * 4 + s;
        const __half2* cbp = cb_hkv + p * 16;
        const float x = px[s];
        const float y = py[s];
        float best_d2 = 3.402823466e+38f;
        uint32_t best_k = 0u;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float2 cv = __half22float2(__ldg(cbp + k));
            const float dx = x - cv.x;
            const float dy = y - cv.y;
            const float d2 = fmaf(dx, dx, dy * dy);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_k = static_cast<uint32_t>(k);
            }
        }
        out |= (best_k << (4 * s));
    }
    return static_cast<uint16_t>(out);
}

// ============================================================================
// Core 544-Byte Token Quantize & Store (BOTH Zero-Cal and Calibrated DKM1!)
//   - If `cb_k_hkv == nullptr` (Mode 0 Zero-Cal):
//       `kf` MUST be post-RoPE K! Applies H128*D_128 + LM2 to both K and V, stores
//       [K_sc_lo, K_sc_hi] (FP16x2) in Meta[tok][0] and [V_sc_lo, V_sc_hi] in Meta[tok][1].
//   - If `cb_k_hkv != nullptr` (Mode 1 Calibrated DKM1):
//       `kf` MUST be PRE-RoPE K! Encodes 128 pairs x 4b/pair into K_codes[tok],
//       applies H64*D_64 + LM2 to V, stores 4 x FP16 V quarter-scales in Meta[tok][0..1].
// ============================================================================
template <int N_ROT>
__device__ __forceinline__ void quantize_store_defect_token_d256(
    float (&kf)[8],
    float (&vf)[8],
    int lane,
    uint32_t* __restrict__ KV_pages_defect,
    const __half2* __restrict__ cb_k_hkv,
    int phys_page, int hkv, int Hkv, int blk_in_page, int tok_in_blk
) {
    const size_t blk_idx = (static_cast<size_t>(phys_page) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
    uint32_t* blk_u32 = KV_pages_defect + blk_idx * kDefectBlockU32;
    const int d0 = lane * 8;

    if (cb_k_hkv == nullptr) {
        // Mode 0: Zero-Cal H128 * D_128 + Lloyd-Max 2-bit on BOTH K (post-RoPE) and V
        apply_rademacher_8(kf, d0);
        apply_rademacher_8(vf, d0);
        wht128_half_warp_8(kf, lane);
        wht128_half_warp_8(vf, lane);

        const float k_sc_f = compute_rms_half128(kf);
        const float v_sc_f = compute_rms_half128(vf);
        const float k_sc_h = __half2float(__float2half_rn(k_sc_f));
        const float v_sc_h = __half2float(__float2half_rn(v_sc_f));

        const uint16_t k_u16 = pack8_lm2(kf, 1.0f / fmaxf(k_sc_h, 1e-7f));
        const uint16_t v_u16 = pack8_lm2(vf, 1.0f / fmaxf(v_sc_h, 1e-7f));

        store_warp_u16_as_u32x16(blk_u32 + kDefectKOffU32 + tok_in_blk * 16, k_u16, lane);
        store_warp_u16_as_u32x16(blk_u32 + kDefectVOffU32 + tok_in_blk * 16, v_u16, lane);

        // Broadcast half-1 scales from lane 16 to lane 0 and write Meta[tok][0..1]
        const float k_sc_hi = __shfl_sync(0xffffffffu, k_sc_f, 16);
        const float v_sc_hi = __shfl_sync(0xffffffffu, v_sc_f, 16);
        if (lane == 0) {
            blk_u32[kDefectMetaOffU32 + tok_in_blk * 2 + 0] = pack_f2_half2_u32(k_sc_f, k_sc_hi);
            blk_u32[kDefectMetaOffU32 + tok_in_blk * 2 + 1] = pack_f2_half2_u32(v_sc_f, v_sc_hi);
        }
    } else {
        // Mode 1: Calibrated DEFECT Track 2 (DKM1 Pre-RoPE 2D-VQ K + H64*D_64 LM2 V with 4x FP16 scales)
        float px[4], py[4];
        gather_4pairs_from_vec8_d256<N_ROT>(kf, lane, px, py);
        const uint16_t k_u16 = encode_4pairs_vq16(px, py, cb_k_hkv, lane);
        store_warp_u16_as_u32x16(blk_u32 + kDefectKOffU32 + tok_in_blk * 16, k_u16, lane);

        apply_rademacher_8(vf, d0);
        wht64_qtr_warp_8(vf, lane);
        const float v_sc_f = compute_rms_qtr64(vf);
        const float v_sc_h = __half2float(__float2half_rn(v_sc_f));
        const uint16_t v_u16 = pack8_lm2(vf, 1.0f / fmaxf(v_sc_h, 1e-7f));
        store_warp_u16_as_u32x16(blk_u32 + kDefectVOffU32 + tok_in_blk * 16, v_u16, lane);

        const float vs0 = __shfl_sync(0xffffffffu, v_sc_f, 0);
        const float vs1 = __shfl_sync(0xffffffffu, v_sc_f, 8);
        const float vs2 = __shfl_sync(0xffffffffu, v_sc_f, 16);
        const float vs3 = __shfl_sync(0xffffffffu, v_sc_f, 24);
        if (lane == 0) {
            blk_u32[kDefectMetaOffU32 + tok_in_blk * 2 + 0] = pack_f2_half2_u32(vs0, vs1);
            blk_u32[kDefectMetaOffU32 + tok_in_blk * 2 + 1] = pack_f2_half2_u32(vs2, vs3);
        }
    }
}

// ============================================================================
// Block-4 Attention Step for Decode (Mode 0 Zero-Cal & Mode 1 Calibrated DKM1)
// ============================================================================
__device__ __forceinline__ void defect_block_step_zerocal_d256(
    const uint32_t* __restrict__ KV_pages_defect,
    int page_id, int blk_in_page, int hkv, int Hkv,
    int kv_base_pos, int causal_len,
    int lane,
    const float (&q_rot)[8], // H128*D_128 rotated Q * scale * log2e
    float (&o8)[8], float& m_i, float& l_i
) {
    const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
    const uint32_t* blk_u32 = KV_pages_defect + blk_idx * kDefectBlockU32;
    const bool is_hi_half = (lane >= 16);

    // Load 4 tokens' K codes (1 uint16_t/tok/lane) and Meta (8 u32 total, broadcast via shfl)
    const uint32_t k0 = load_warp_u16_from_u32x16(blk_u32 + kDefectKOffU32 +  0, lane);
    const uint32_t k1 = load_warp_u16_from_u32x16(blk_u32 + kDefectKOffU32 + 16, lane);
    const uint32_t k2 = load_warp_u16_from_u32x16(blk_u32 + kDefectKOffU32 + 32, lane);
    const uint32_t k3 = load_warp_u16_from_u32x16(blk_u32 + kDefectKOffU32 + 48, lane);

    // Lanes 0..7 load Meta[0..7] coalesced (1 32B transaction!)
    const uint32_t meta_my = (lane < 8) ? __ldg(blk_u32 + kDefectMetaOffU32 + lane) : 0u;
    const uint32_t km0 = __shfl_sync(0xffffffffu, meta_my, 0);
    const uint32_t vm0 = __shfl_sync(0xffffffffu, meta_my, 1);
    const uint32_t km1 = __shfl_sync(0xffffffffu, meta_my, 2);
    const uint32_t vm1 = __shfl_sync(0xffffffffu, meta_my, 3);
    const uint32_t km2 = __shfl_sync(0xffffffffu, meta_my, 4);
    const uint32_t vm2 = __shfl_sync(0xffffffffu, meta_my, 5);
    const uint32_t km3 = __shfl_sync(0xffffffffu, meta_my, 6);
    const uint32_t vm3 = __shfl_sync(0xffffffffu, meta_my, 7);

    auto half_sc = [&](uint32_t packed_h2) -> float {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&packed_h2));
        return is_hi_half ? f.y : f.x;
    };
    const float ksc0 = half_sc(km0), ksc1 = half_sc(km1), ksc2 = half_sc(km2), ksc3 = half_sc(km3);
    const float vsc0 = half_sc(vm0), vsc1 = half_sc(vm1), vsc2 = half_sc(vm2), vsc3 = half_sc(vm3);

    // Pre-issue V codes while computing K dots
    const uint32_t v0 = load_warp_u16_from_u32x16(blk_u32 + kDefectVOffU32 +  0, lane);
    const uint32_t v1 = load_warp_u16_from_u32x16(blk_u32 + kDefectVOffU32 + 16, lane);
    const uint32_t v2 = load_warp_u16_from_u32x16(blk_u32 + kDefectVOffU32 + 32, lane);
    const uint32_t v3 = load_warp_u16_from_u32x16(blk_u32 + kDefectVOffU32 + 48, lane);

    auto dot8 = [&](uint32_t k_u16, float ksc) -> float {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(q_rot[i], decode_lm2_1((k_u16 >> (2 * i)) & 3u), acc);
        }
        return acc * ksc;
    };

    float d0 = dot8(k0, ksc0);
    float d1 = dot8(k1, ksc1);
    float d2 = dot8(k2, ksc2);
    float d3 = dot8(k3, ksc3);

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, o);
        d1 += __shfl_xor_sync(0xffffffffu, d1, o);
        d2 += __shfl_xor_sync(0xffffffffu, d2, o);
        d3 += __shfl_xor_sync(0xffffffffu, d3, o);
    }

    const bool ok0 = (kv_base_pos + 0 < causal_len);
    const bool ok1 = (kv_base_pos + 1 < causal_len);
    const bool ok2 = (kv_base_pos + 2 < causal_len);
    const bool ok3 = (kv_base_pos + 3 < causal_len);
    if (!ok0) d0 = -1e30f;
    if (!ok1) d1 = -1e30f;
    if (!ok2) d2 = -1e30f;
    if (!ok3) d3 = -1e30f;

    const float m_blk   = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
    const float m_new   = fmaxf(m_i, m_blk);
    const float exp_old = (l_i > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_i - m_new) : 0.0f;
    const float w0 = ok0 ? qsa_k4v4_detail::ex2_approx(d0 - m_new) : 0.0f;
    const float w1 = ok1 ? qsa_k4v4_detail::ex2_approx(d1 - m_new) : 0.0f;
    const float w2 = ok2 ? qsa_k4v4_detail::ex2_approx(d2 - m_new) : 0.0f;
    const float w3 = ok3 ? qsa_k4v4_detail::ex2_approx(d3 - m_new) : 0.0f;

    const float we0 = w0 * vsc0;
    const float we1 = w1 * vsc1;
    const float we2 = w2 * vsc2;
    const float we3 = w3 * vsc3;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = o8[i] * exp_old;
        acc = fmaf(we0, decode_lm2_1((v0 >> (2 * i)) & 3u), acc);
        acc = fmaf(we1, decode_lm2_1((v1 >> (2 * i)) & 3u), acc);
        acc = fmaf(we2, decode_lm2_1((v2 >> (2 * i)) & 3u), acc);
        o8[i] = fmaf(we3, decode_lm2_1((v3 >> (2 * i)) & 3u), acc);
    }

    l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
    m_i = m_new;
}

template <int N_ROT>
__device__ __forceinline__ void defect_block_step_dkm1_d256(
    const uint32_t* __restrict__ KV_pages_defect,
    const __half2* __restrict__ sh_cb_k, // [2048] in SMEM (128 pairs x 16 centroids)
    int page_id, int blk_in_page, int hkv, int Hkv,
    int kv_base_pos, int causal_len,
    int lane,
    const float (&qx)[4], const float (&qy)[4],       // Pair-ordered Q * scale * log2e
    const double (&r_freq)[4], const float (&r_cs)[4], const float (&r_sn)[4], // Precomputed for lane < 8
    float (&o8)[8], float& m_i, float& l_i
) {
    const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
    const uint32_t* blk_u32 = KV_pages_defect + blk_idx * kDefectBlockU32;
    const int qtr_id = lane >> 3; // 0..3

    const uint32_t k0 = load_warp_u16_from_u32x16(blk_u32 + kDefectKOffU32 +  0, lane);
    const uint32_t k1 = load_warp_u16_from_u32x16(blk_u32 + kDefectKOffU32 + 16, lane);
    const uint32_t k2 = load_warp_u16_from_u32x16(blk_u32 + kDefectKOffU32 + 32, lane);
    const uint32_t k3 = load_warp_u16_from_u32x16(blk_u32 + kDefectKOffU32 + 48, lane);

    const uint32_t meta_my = (lane < 8) ? __ldg(blk_u32 + kDefectMetaOffU32 + lane) : 0u;
    const uint32_t vm0_lo = __shfl_sync(0xffffffffu, meta_my, 0);
    const uint32_t vm0_hi = __shfl_sync(0xffffffffu, meta_my, 1);
    const uint32_t vm1_lo = __shfl_sync(0xffffffffu, meta_my, 2);
    const uint32_t vm1_hi = __shfl_sync(0xffffffffu, meta_my, 3);
    const uint32_t vm2_lo = __shfl_sync(0xffffffffu, meta_my, 4);
    const uint32_t vm2_hi = __shfl_sync(0xffffffffu, meta_my, 5);
    const uint32_t vm3_lo = __shfl_sync(0xffffffffu, meta_my, 6);
    const uint32_t vm3_hi = __shfl_sync(0xffffffffu, meta_my, 7);

    auto qtr_sc = [&](uint32_t lo_u32, uint32_t hi_u32) -> float {
        const uint32_t sel = (qtr_id >= 2) ? hi_u32 : lo_u32;
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&sel));
        return (qtr_id & 1) ? f.y : f.x;
    };
    const float vsc0 = qtr_sc(vm0_lo, vm0_hi);
    const float vsc1 = qtr_sc(vm1_lo, vm1_hi);
    const float vsc2 = qtr_sc(vm2_lo, vm2_hi);
    const float vsc3 = qtr_sc(vm3_lo, vm3_hi);

    // Pre-issue V loads
    const uint32_t v0 = load_warp_u16_from_u32x16(blk_u32 + kDefectVOffU32 +  0, lane);
    const uint32_t v1 = load_warp_u16_from_u32x16(blk_u32 + kDefectVOffU32 + 16, lane);
    const uint32_t v2 = load_warp_u16_from_u32x16(blk_u32 + kDefectVOffU32 + 32, lane);
    const uint32_t v3 = load_warp_u16_from_u32x16(blk_u32 + kDefectVOffU32 + 48, lane);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if constexpr (N_ROT == 64) {
        if (lane < 8) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int cb_base = (lane * 4 + s) * 16;
                float sn, cs;
                rope_sincos_2m_safe(kv_base_pos, r_freq[s], sn, cs);
                const float c_step = r_cs[s];
                const float s_step = r_sn[s];

                const float2 c0 = __half22float2(sh_cb_k[cb_base + ((k0 >> (4 * s)) & 0xFu)]);
                d0 = fmaf(qx[s], c0.x * cs - c0.y * sn, d0);
                d0 = fmaf(qy[s], c0.x * sn + c0.y * cs, d0);

                float ncs = cs * c_step - sn * s_step;
                float nsn = sn * c_step + cs * s_step;
                cs = ncs; sn = nsn;
                const float2 c1 = __half22float2(sh_cb_k[cb_base + ((k1 >> (4 * s)) & 0xFu)]);
                d1 = fmaf(qx[s], c1.x * cs - c1.y * sn, d1);
                d1 = fmaf(qy[s], c1.x * sn + c1.y * cs, d1);

                ncs = cs * c_step - sn * s_step;
                nsn = sn * c_step + cs * s_step;
                cs = ncs; sn = nsn;
                const float2 c2 = __half22float2(sh_cb_k[cb_base + ((k2 >> (4 * s)) & 0xFu)]);
                d2 = fmaf(qx[s], c2.x * cs - c2.y * sn, d2);
                d2 = fmaf(qy[s], c2.x * sn + c2.y * cs, d2);

                ncs = cs * c_step - sn * s_step;
                nsn = sn * c_step + cs * s_step;
                cs = ncs; sn = nsn;
                const float2 c3 = __half22float2(sh_cb_k[cb_base + ((k3 >> (4 * s)) & 0xFu)]);
                d3 = fmaf(qx[s], c3.x * cs - c3.y * sn, d3);
                d3 = fmaf(qy[s], c3.x * sn + c3.y * cs, d3);
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int cb_base = (lane * 4 + s) * 16;
                const float2 c0 = __half22float2(sh_cb_k[cb_base + ((k0 >> (4 * s)) & 0xFu)]);
                const float2 c1 = __half22float2(sh_cb_k[cb_base + ((k1 >> (4 * s)) & 0xFu)]);
                const float2 c2 = __half22float2(sh_cb_k[cb_base + ((k2 >> (4 * s)) & 0xFu)]);
                const float2 c3 = __half22float2(sh_cb_k[cb_base + ((k3 >> (4 * s)) & 0xFu)]);
                d0 = fmaf(qx[s], c0.x, fmaf(qy[s], c0.y, d0));
                d1 = fmaf(qx[s], c1.x, fmaf(qy[s], c1.y, d1));
                d2 = fmaf(qx[s], c2.x, fmaf(qy[s], c2.y, d2));
                d3 = fmaf(qx[s], c3.x, fmaf(qy[s], c3.y, d3));
            }
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int cb_base = (lane * 4 + s) * 16;
            const float2 c0 = __half22float2(sh_cb_k[cb_base + ((k0 >> (4 * s)) & 0xFu)]);
            const float2 c1 = __half22float2(sh_cb_k[cb_base + ((k1 >> (4 * s)) & 0xFu)]);
            const float2 c2 = __half22float2(sh_cb_k[cb_base + ((k2 >> (4 * s)) & 0xFu)]);
            const float2 c3 = __half22float2(sh_cb_k[cb_base + ((k3 >> (4 * s)) & 0xFu)]);
            d0 = fmaf(qx[s], c0.x, fmaf(qy[s], c0.y, d0));
            d1 = fmaf(qx[s], c1.x, fmaf(qy[s], c1.y, d1));
            d2 = fmaf(qx[s], c2.x, fmaf(qy[s], c2.y, d2));
            d3 = fmaf(qx[s], c3.x, fmaf(qy[s], c3.y, d3));
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, o);
        d1 += __shfl_xor_sync(0xffffffffu, d1, o);
        d2 += __shfl_xor_sync(0xffffffffu, d2, o);
        d3 += __shfl_xor_sync(0xffffffffu, d3, o);
    }

    const bool ok0 = (kv_base_pos + 0 < causal_len);
    const bool ok1 = (kv_base_pos + 1 < causal_len);
    const bool ok2 = (kv_base_pos + 2 < causal_len);
    const bool ok3 = (kv_base_pos + 3 < causal_len);
    if (!ok0) d0 = -1e30f;
    if (!ok1) d1 = -1e30f;
    if (!ok2) d2 = -1e30f;
    if (!ok3) d3 = -1e30f;

    const float m_blk   = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
    const float m_new   = fmaxf(m_i, m_blk);
    const float exp_old = (l_i > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_i - m_new) : 0.0f;
    const float w0 = ok0 ? qsa_k4v4_detail::ex2_approx(d0 - m_new) : 0.0f;
    const float w1 = ok1 ? qsa_k4v4_detail::ex2_approx(d1 - m_new) : 0.0f;
    const float w2 = ok2 ? qsa_k4v4_detail::ex2_approx(d2 - m_new) : 0.0f;
    const float w3 = ok3 ? qsa_k4v4_detail::ex2_approx(d3 - m_new) : 0.0f;

    const float we0 = w0 * vsc0;
    const float we1 = w1 * vsc1;
    const float we2 = w2 * vsc2;
    const float we3 = w3 * vsc3;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = o8[i] * exp_old;
        acc = fmaf(we0, decode_lm2_1((v0 >> (2 * i)) & 3u), acc);
        acc = fmaf(we1, decode_lm2_1((v1 >> (2 * i)) & 3u), acc);
        acc = fmaf(we2, decode_lm2_1((v2 >> (2 * i)) & 3u), acc);
        o8[i] = fmaf(we3, decode_lm2_1((v3 >> (2 * i)) & 3u), acc);
    }

    l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
    m_i = m_new;
}

// Helper: cooperatively load 2,048 __half2 (8,192 B) codebook for `hkv` into SMEM
__device__ __forceinline__ void load_cb_k_smem(
    __half2* __restrict__ sh_cb_k,
    const __half2* __restrict__ cb_k_hkv,
    int tid, int nthreads
) {
    // 2,048 __half2 = 512 uint4 (8,192 B)
    const uint4* src = reinterpret_cast<const uint4*>(cb_k_hkv);
    uint4*       dst = reinterpret_cast<uint4*>(sh_cb_k);
    for (int i = tid; i < 512; i += nthreads) {
        dst[i] = __ldg(src + i);
    }
}

} // namespace detail

// ============================================================================
// 1) Rolling Tail Flush Kernels (FP16/BF16 Tail Page -> 544 B/blk DEFECT History)
//    - Preserves exact consistency with direct prefill writes (applies inverse-RoPE
//      on 32 RoPE pairs when `desc.cb_k != nullptr && N_ROT == 64`).
// ============================================================================
template <int D = 256, int N_ROT = 64, typename TailT = __half>
static __global__ void __launch_bounds__(256, 4)
qsa_defect_flush_tail_page_if_needed_kernel(
    const TailT* __restrict__ K_tail,
    const TailT* __restrict__ V_tail,
    int32_t* __restrict__ tail_page_ids,
    uint32_t* __restrict__ KV_pages_defect,
    DefectMainKvLayerDesc desc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages,
    int target_slot_mode
) {
    static_assert(D == 256, "qsa_defect_flush_tail_page_if_needed_kernel requires D == 256");
    if (tail_pages <= 0) return;

    bool has_valid = false;
    int min_pos = 0x7fffffff;
    int max_pos = -1;
    for (int i = 0; i < T; ++i) {
        const int p = __ldg(pos_ids + i);
        if (p < 0) continue;
        has_valid = true;
        if (p < min_pos) min_pos = p;
        if (p > max_pos) max_pos = p;
    }
    if (!has_valid) return;
    const int lp = (target_slot_mode == 0) ? (min_pos >> 9) : (max_pos >> 9);
    if (target_slot_mode == 1 && lp == (min_pos >> 9)) return;

    const int ring_slot = qsa_k4v4::detail::ring_slot_of(lp, tail_pages);
    const int old_lp    = __ldg(tail_page_ids + ring_slot);
    if (old_lp < 0 || old_lp == lp) return;

    const int hkv = static_cast<int>(blockIdx.y);
    if (hkv >= Hkv) return;

    const int tid        = threadIdx.x;
    const int warp_in_cta = tid >> 5;   // 0..7 (2 blocks x 4 toks/block)
    const int lane       = tid & 31;
    const int blk_in_page = static_cast<int>(blockIdx.x) * 2 + (warp_in_cta >> 2);
    const int tok_in_blk  = warp_in_cta & 3;
    if (blk_in_page >= kBlocksPerPage) return;

    const int slot_tok  = blk_in_page * 4 + tok_in_blk;
    const int phys_page = __ldg(page_table + old_lp);
    const size_t tail_off =
        (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane * 8;

    float kf[8], vf[8];
    qsa_k4v4::detail::load_vec8_f32(K_tail + tail_off, kf);
    qsa_k4v4::detail::load_vec8_f32(V_tail + tail_off, vf);

    const __half2* cb_hkv = desc.has_codebook()
        ? (desc.cb_k + static_cast<size_t>(hkv) * kCodebookElemsPerHkv) : nullptr;
    if (cb_hkv != nullptr) {
        const int old_pos = old_lp * kPageTokens + slot_tok;
        detail::apply_partial_imrope_vec8_d256<N_ROT, -1>(kf, lane, old_pos, desc.rope_theta);
    }

    detail::quantize_store_defect_token_d256<N_ROT>(
        kf, vf, lane, KV_pages_defect, cb_hkv, phys_page, hkv, Hkv, blk_in_page, tok_in_blk);
}

template <int D = 256, int N_ROT = 64, typename TailT = __half>
static __global__ void __launch_bounds__(256, 4)
qsa_defect_flush_aged_tail_slots_kernel(
    const TailT* __restrict__ K_tail,
    const TailT* __restrict__ V_tail,
    const int32_t* __restrict__ tail_page_ids,
    uint32_t* __restrict__ KV_pages_defect,
    DefectMainKvLayerDesc desc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages
) {
    static_assert(D == 256, "qsa_defect_flush_aged_tail_slots_kernel requires D == 256");
    const int ring_slot = static_cast<int>(blockIdx.z);
    if (ring_slot >= tail_pages) return;

    const int max_pos = max(__ldg(pos_ids), __ldg(pos_ids + (T - 1)));
    const int max_lp  = max_pos >> 9;
    const int tail_start_page = max(0, max_lp - tail_pages + 1);
    const int old_lp  = __ldg(tail_page_ids + ring_slot);
    if (old_lp < 0 || old_lp >= tail_start_page) return;

    const int hkv = static_cast<int>(blockIdx.y);
    if (hkv >= Hkv) return;

    const int tid         = threadIdx.x;
    const int warp_in_cta = tid >> 5;
    const int lane        = tid & 31;
    const int blk_in_page = static_cast<int>(blockIdx.x) * 2 + (warp_in_cta >> 2);
    const int tok_in_blk  = warp_in_cta & 3;
    if (blk_in_page >= kBlocksPerPage) return;

    const int slot_tok  = blk_in_page * 4 + tok_in_blk;
    const int phys_page = __ldg(page_table + old_lp);
    const size_t tail_off =
        (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane * 8;

    float kf[8], vf[8];
    qsa_k4v4::detail::load_vec8_f32(K_tail + tail_off, kf);
    qsa_k4v4::detail::load_vec8_f32(V_tail + tail_off, vf);

    const __half2* cb_hkv = desc.has_codebook()
        ? (desc.cb_k + static_cast<size_t>(hkv) * kCodebookElemsPerHkv) : nullptr;
    if (cb_hkv != nullptr) {
        const int old_pos = old_lp * kPageTokens + slot_tok;
        detail::apply_partial_imrope_vec8_d256<N_ROT, -1>(kf, lane, old_pos, desc.rope_theta);
    }

    detail::quantize_store_defect_token_d256<N_ROT>(
        kf, vf, lane, KV_pages_defect, cb_hkv, phys_page, hkv, Hkv, blk_in_page, tok_in_blk);
}

// ============================================================================
// 2) Scatter / Write Kernels (Qwen4 Fused Norm+RoPE & Flash-Next Post-RoPE K,V)
// ============================================================================
template <int D = 256, int N_ROT = 64, typename TailT = __half>
static __global__ void __launch_bounds__(128, 6)
qsa_defect_tail_fused_norm_rope_prefill_scatter_kernel(
    const __nv_bfloat16* __restrict__ QG_in,
    const __nv_bfloat16* __restrict__ KV_in,
    __nv_bfloat16* __restrict__ Q_out,
    const float* __restrict__ q_gamma,
    const float* __restrict__ k_gamma,
    TailT* __restrict__ K_tail,
    TailT* __restrict__ V_tail,
    int32_t* __restrict__ tail_page_ids,
    uint32_t* __restrict__ KV_pages_defect,
    DefectMainKvLayerDesc desc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hq, int Hkv, int tail_pages,
    float eps = 1e-6f,
    __nv_bfloat16* __restrict__ Gate_out = nullptr
) {
    static_assert(D == 256, "qsa_defect_tail_fused_norm_rope_prefill_scatter_kernel requires D == 256");
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid >> 5; // 0..3
    const int lane       = tid & 31;
    const int t          = static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    if (t >= T) return;

    const int  h     = static_cast<int>(blockIdx.y);
    const bool is_q  = (h < Hq);
    const int  h_idx = is_q ? h : (h - Hq);
    const int  C_q   = Hq * D;
    const int  C_kv  = Hkv * D;
    const int  d0    = lane * 8;
    const int  pos   = __ldg(pos_ids + t);

    if (is_q) {
        const __nv_bfloat16* q_src = QG_in + static_cast<size_t>(t) * (2 * C_q) + h_idx * D + d0;
        if (Gate_out != nullptr) {
            const uint4 g_raw = *reinterpret_cast<const uint4*>(q_src + C_q);
            *reinterpret_cast<uint4*>(Gate_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0) = g_raw;
        }
        float qv[8];
        qsa_k4v4::detail::load_vec8_f32(q_src, qv);
        qsa_k4v4::detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(qv, q_gamma, tid, lane, d0, pos, desc.rope_theta, eps);
        qsa_k4v4::detail::store_vec8_f32(Q_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0, qv);
        return;
    }

    if (pos < 0 || h_idx >= Hkv) return;

    const int max_pos         = max(__ldg(pos_ids), __ldg(pos_ids + (T - 1)));
    const int max_lp          = max_pos >> 9;
    const int tail_start_page = (tail_pages > 0) ? max(0, max_lp - tail_pages + 1) : (max_lp + 1);
    const int lp              = pos >> 9;

    const size_t kv_in_off = static_cast<size_t>(t) * (2 * C_kv) + h_idx * D + d0;
    float kf[8];
    qsa_k4v4::detail::load_vec8_f32(KV_in + kv_in_off, kf);

    if (lp >= tail_start_page && tail_pages > 0) {
        qsa_k4v4::detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(kf, k_gamma, tid, lane, d0, pos, desc.rope_theta, eps);
        const int ring_slot = qsa_k4v4::detail::ring_slot_of(lp, tail_pages);
        const int slot_tok  = pos & 511;
        const size_t tail_off =
            (((static_cast<size_t>(ring_slot) * Hkv + h_idx) * kPageTokens) + slot_tok) * D + d0;
        qsa_k4v4::detail::store_vec8_f32(K_tail + tail_off, kf);
        qsa_k4v4::detail::copy_vec8(V_tail + tail_off, KV_in + kv_in_off + C_kv);
        if (h_idx == 0 && lane == 0) {
            tail_page_ids[ring_slot] = lp;
        }
    } else {
        const __half2* cb_hkv = desc.has_codebook()
            ? (desc.cb_k + static_cast<size_t>(h_idx) * kCodebookElemsPerHkv) : nullptr;
        if (cb_hkv != nullptr) {
            // DKM1: Pre-RoPE K! RMSNorm ONLY, ZERO RoPE needed for history write!
            detail::apply_qsa_rmsnorm_only_vec8_d256(kf, k_gamma, lane, eps);
        } else {
            // Zero-Cal: Post-RoPE K!
            qsa_k4v4::detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(kf, k_gamma, tid, lane, d0, pos, desc.rope_theta, eps);
        }
        float vf[8];
        qsa_k4v4::detail::load_vec8_f32(KV_in + kv_in_off + C_kv, vf);
        const int phys_page   = __ldg(page_table + lp);
        const int blk_in_page = (pos & 511) >> 2;
        const int tok_in_blk  = pos & 3;
        detail::quantize_store_defect_token_d256<N_ROT>(
            kf, vf, lane, KV_pages_defect, cb_hkv, phys_page, h_idx, Hkv, blk_in_page, tok_in_blk);
    }
}

// Qwen4 branch-commit non-tail KV-only RMSNorm + RoPE + DEFECT scatter
template <int D = 256, int N_ROT = 64>
static __global__ void __launch_bounds__(128, 6)
qsa_kv_only_norm_rope_scatter_defect_kernel(
    const __nv_bfloat16* __restrict__ KV_in,
    const float* __restrict__ k_gamma,
    uint32_t* __restrict__ KV_pages_defect,
    DefectMainKvLayerDesc desc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int n_commit, int Hkv,
    float eps = 1e-6f
) {
    static_assert(D == 256, "qsa_kv_only_norm_rope_scatter_defect_kernel requires D == 256");
    const int tid = threadIdx.x;
    const int tok_in_cta = tid >> 5;
    const int lane = tid & 31;
    const int t = static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    const int h_idx = static_cast<int>(blockIdx.y);
    if (t >= n_commit || h_idx >= Hkv || KV_pages_defect == nullptr) return;
    const int pos = __ldg(pos_ids + t);
    if (pos < 0) return;

    const int C_kv = Hkv * D;
    const int d0 = lane * 8;
    const size_t kv_in_off = static_cast<size_t>(t) * (2 * C_kv) + h_idx * D + d0;
    float kf[8], vf[8];
    qsa_k4v4::detail::load_vec8_f32(KV_in + kv_in_off, kf);
    qsa_k4v4::detail::load_vec8_f32(KV_in + kv_in_off + C_kv, vf);

    const __half2* cb_hkv = desc.has_codebook()
        ? (desc.cb_k + static_cast<size_t>(h_idx) * kCodebookElemsPerHkv) : nullptr;
    if (cb_hkv != nullptr) {
        detail::apply_qsa_rmsnorm_only_vec8_d256(kf, k_gamma, lane, eps);
    } else {
        qsa_k4v4::detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(kf, k_gamma, tid, lane, d0, pos, desc.rope_theta, eps);
    }
    const int phys_page   = __ldg(page_table + (pos >> 9));
    const int blk_in_page = (pos & 511) >> 2;
    const int tok_in_blk  = pos & 3;
    detail::quantize_store_defect_token_d256<N_ROT>(
        kf, vf, lane, KV_pages_defect, cb_hkv, phys_page, h_idx, Hkv, blk_in_page, tok_in_blk);
}

// Flash-Next post-RoPE K, V bulk split-write kernel (history -> DEFECT 544 B/blk, recent -> FP16 tail)
template <int D = 256, int N_ROT = 64, typename TailT = __half, typename SrcT = __nv_bfloat16>
static __global__ void __launch_bounds__(128, 6)
qsa_defect_tail_prefill_write_kv_kernel(
    const SrcT* __restrict__ K_in,
    const SrcT* __restrict__ V_in,
    TailT* __restrict__ K_tail,
    TailT* __restrict__ V_tail,
    int32_t* __restrict__ tail_page_ids,
    uint32_t* __restrict__ KV_pages_defect,
    DefectMainKvLayerDesc desc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages
) {
    static_assert(D == 256, "qsa_defect_tail_prefill_write_kv_kernel requires D == 256");
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid >> 5;
    const int lane       = tid & 31;
    const int t          = static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    const int hkv        = static_cast<int>(blockIdx.y);
    if (t >= T || hkv >= Hkv) return;
    const int pos = __ldg(pos_ids + t);
    if (pos < 0) return;

    const int max_pos         = max(__ldg(pos_ids), __ldg(pos_ids + (T - 1)));
    const int max_lp          = max_pos >> 9;
    const int tail_start_page = (tail_pages > 0) ? max(0, max_lp - tail_pages + 1) : (max_lp + 1);
    const int lp              = pos >> 9;
    const size_t src_off      = (static_cast<size_t>(t) * Hkv + hkv) * D + lane * 8;

    if (lp >= tail_start_page && tail_pages > 0) {
        const int ring_slot = qsa_k4v4::detail::ring_slot_of(lp, tail_pages);
        const int slot_tok  = pos & 511;
        const size_t tail_off =
            (((static_cast<size_t>(ring_slot) * Hkv + hkv) * kPageTokens) + slot_tok) * D + lane * 8;
        qsa_k4v4::detail::copy_vec8(K_tail + tail_off, K_in + src_off);
        qsa_k4v4::detail::copy_vec8(V_tail + tail_off, V_in + src_off);
        if (hkv == 0 && lane == 0) {
            tail_page_ids[ring_slot] = lp;
        }
    } else {
        float kf[8], vf[8];
        qsa_k4v4::detail::load_vec8_f32(K_in + src_off, kf);
        qsa_k4v4::detail::load_vec8_f32(V_in + src_off, vf);
        const __half2* cb_hkv = desc.has_codebook()
            ? (desc.cb_k + static_cast<size_t>(hkv) * kCodebookElemsPerHkv) : nullptr;
        if (cb_hkv != nullptr) {
            detail::apply_partial_imrope_vec8_d256<N_ROT, -1>(kf, lane, pos, desc.rope_theta);
        }
        const int phys_page   = __ldg(page_table + lp);
        const int blk_in_page = (pos & 511) >> 2;
        const int tok_in_blk  = pos & 3;
        detail::quantize_store_defect_token_d256<N_ROT>(
            kf, vf, lane, KV_pages_defect, cb_hkv, phys_page, hkv, Hkv, blk_in_page, tok_in_blk);
    }
}

// Public Launcher: Qwen4 Fused Q/K RMSNorm + IMRoPE + DEFECT History / FP16 Tail Write
template <int D = 256, int N_ROT = 64, typename TailT = __half>
inline void launch_qsa_defect_tail_fused_norm_rope_write_kv(
    const __nv_bfloat16* QG_in,
    const __nv_bfloat16* KV_in,
    __nv_bfloat16* Q_out,
    const float* q_gamma,
    const float* k_gamma,
    const qsa_k4v4::RollingTailView<TailT>& tail,
    uint32_t* KV_pages_defect,
    const DefectMainKvLayerDesc& desc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    int T, int Hq, int Hkv,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr,
    __nv_bfloat16* Gate_out = nullptr
) {
    if (T <= 0 || (Hq + Hkv) <= 0) return;
    const dim3 grid_all((T + 3) / 4, Hq + Hkv);

    if (tail.tail_pages <= 0) {
        qsa_defect_tail_fused_norm_rope_prefill_scatter_kernel<D, N_ROT, TailT><<<grid_all, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma,
            nullptr, nullptr, nullptr, KV_pages_defect, desc,
            page_table, pos_ids, T, Hq, Hkv, 0, eps, Gate_out);
        return;
    }

    if (T > kPageTokens) {
        if (Hkv > 0) {
            qsa_defect_flush_aged_tail_slots_kernel<D, N_ROT, TailT><<<dim3(kBlocksPerPage / 2, Hkv, tail.tail_pages), 256, 0, stream>>>(
                tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_defect, desc,
                page_table, pos_ids, T, Hkv, tail.tail_pages);
        }
        qsa_defect_tail_fused_norm_rope_prefill_scatter_kernel<D, N_ROT, TailT><<<grid_all, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma,
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_defect, desc,
            page_table, pos_ids, T, Hq, Hkv, tail.tail_pages, eps, Gate_out);
        return;
    }

    // Small-T path (T <= 512, 100% CUDA-Graph capturable):
    //   1. Flush slot(min_pos>>9) if holding an older page
    //   2. Write pre-boundary KV (lp < max_lp) if T > 1
    //   3. Flush slot(max_pos>>9) if crossing page boundary (only when T > 1)
    //   4. Write Q + remaining KV into FP16 tail
    if (Hkv > 0) {
        qsa_defect_flush_tail_page_if_needed_kernel<D, N_ROT, TailT><<<dim3(kBlocksPerPage / 2, Hkv), 256, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_defect, desc,
            page_table, pos_ids, T, Hkv, tail.tail_pages, /*target_slot_mode=*/0);
    }
    if (T > 1 && Hkv > 0) {
        // Reuse qsa_k4v4's exact FP16 tail scatter kernels (FILTER_MODE 1 & 2)!
        qsa_k4v4::qsa_k4v4_tail_fused_norm_rope_scatter_kernel<D, N_ROT, TailT, 1><<<dim3((T + 3) / 4, Hkv), 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hq, Hkv, tail.tail_pages, desc.rope_theta, eps, Gate_out);
        qsa_defect_flush_tail_page_if_needed_kernel<D, N_ROT, TailT><<<dim3(kBlocksPerPage / 2, Hkv), 256, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_defect, desc,
            page_table, pos_ids, T, Hkv, tail.tail_pages, /*target_slot_mode=*/1);
        qsa_k4v4::qsa_k4v4_tail_fused_norm_rope_scatter_kernel<D, N_ROT, TailT, 2><<<grid_all, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hq, Hkv, tail.tail_pages, desc.rope_theta, eps, Gate_out);
    } else {
        qsa_k4v4::qsa_k4v4_tail_fused_norm_rope_scatter_kernel<D, N_ROT, TailT, 0><<<grid_all, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hq, Hkv, tail.tail_pages, desc.rope_theta, eps, Gate_out);
    }
}

// Public Launcher: Flash-Next Post-RoPE K,V Write (DEFECT History + Rolling FP16 Tail)
template <int D = 256, int N_ROT = 64, typename TailT = __half, typename SrcT = __nv_bfloat16>
inline void launch_qsa_defect_tail_write_kv(
    const SrcT* K_in,
    const SrcT* V_in,
    const qsa_k4v4::RollingTailView<TailT>& tail,
    uint32_t* KV_pages_defect,
    const DefectMainKvLayerDesc& desc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    int T, int Hkv,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || Hkv <= 0) return;
    const dim3 grid_kv((T + 3) / 4, Hkv);

    if (tail.tail_pages <= 0) {
        qsa_defect_tail_prefill_write_kv_kernel<D, N_ROT, TailT, SrcT><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, nullptr, nullptr, nullptr, KV_pages_defect, desc,
            page_table, pos_ids, T, Hkv, 0);
        return;
    }

    if (T > kPageTokens) {
        qsa_defect_flush_aged_tail_slots_kernel<D, N_ROT, TailT><<<dim3(kBlocksPerPage / 2, Hkv, tail.tail_pages), 256, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_defect, desc,
            page_table, pos_ids, T, Hkv, tail.tail_pages);
        qsa_defect_tail_prefill_write_kv_kernel<D, N_ROT, TailT, SrcT><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_defect, desc,
            page_table, pos_ids, T, Hkv, tail.tail_pages);
        return;
    }

    qsa_defect_flush_tail_page_if_needed_kernel<D, N_ROT, TailT><<<dim3(kBlocksPerPage / 2, Hkv), 256, 0, stream>>>(
        tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_defect, desc,
        page_table, pos_ids, T, Hkv, tail.tail_pages, /*target_slot_mode=*/0);
    if (T > 1) {
        qsa_k4v4::qsa_k4v4_tail_scatter_kv_kernel<D, TailT, SrcT, 1><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hkv, tail.tail_pages, 0);
        qsa_defect_flush_tail_page_if_needed_kernel<D, N_ROT, TailT><<<dim3(kBlocksPerPage / 2, Hkv), 256, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_defect, desc,
            page_table, pos_ids, T, Hkv, tail.tail_pages, /*target_slot_mode=*/1);
        qsa_k4v4::qsa_k4v4_tail_scatter_kv_kernel<D, TailT, SrcT, 2><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hkv, tail.tail_pages, 0);
    } else {
        qsa_k4v4::qsa_k4v4_tail_scatter_kv_kernel<D, TailT, SrcT, 0><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hkv, tail.tail_pages, 0);
    }
}

// ============================================================================
// 3) Split-K FlashDecode + Reduce-Gate (BOTH Zero-Cal & DKM1 + Rolling FP16 Tail)
//    - 100% CUDA-Graph capturable, 0 B spills, 0 B stack, +0 B extra workspace!
// ============================================================================
template <int D = 256, int N_ROT = 64, typename TailT = __half, bool USE_CB = false>
static __global__ void __launch_bounds__(256, 2)
qsa_defect_tail_decode_split_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_defect,
    DefectMainKvLayerDesc desc,
    qsa_k4v4::RollingTailConstView<TailT> tail,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks, int n_sparse_blocks,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int T, int Hq, int Hkv,
    float scale,
    int S_splits
) {
    static_assert(D == 256, "qsa_defect_tail_decode_split_kernel requires D == 256");
    constexpr float kLog2e = 1.4426950408889634f;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 8) ? 1 : ((gqa + 7) >> 3);
    const int split_id = static_cast<int>(blockIdx.x) / n_hq_grp;
    const int hq_grp   = static_cast<int>(blockIdx.x) % n_hq_grp;
    const int hkv      = static_cast<int>(blockIdx.y);
    const int t        = static_cast<int>(blockIdx.z);
    if (t >= T || hkv >= Hkv || split_id >= S_splits) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hq_local = hq_grp * 8 + warp;
    const int hq = hkv * gqa + hq_local;

    // In DKM1 mode, cooperatively load 8 KB codebook for this hkv into SMEM once per CTA.
    // Populate sh_tail_ids BEFORE the single unconditional __syncthreads() so all warps see valid IDs!
    __shared__ __align__(16) __half2 sh_cb_k[USE_CB ? kCodebookElemsPerHkv : 1];
    __shared__ int32_t sh_tail_ids[qsa_k4v4::kMaxTailPages];
    if constexpr (USE_CB) {
        detail::load_cb_k_smem(
            sh_cb_k, desc.cb_k + static_cast<size_t>(hkv) * kCodebookElemsPerHkv,
            threadIdx.x, blockDim.x);
    }
    if (threadIdx.x < qsa_k4v4::kMaxTailPages) {
        sh_tail_ids[threadIdx.x] = (threadIdx.x < tail.tail_pages && tail.tail_page_ids != nullptr)
            ? __ldg(tail.tail_page_ids + threadIdx.x) : -1;
    }
    __syncthreads();

    if (hq_local >= gqa || hq >= Hq) return;

    const int pos        = __ldg(pos_ids + t);
    const int causal_len = pos + 1;
    const int total_blks = (causal_len + 3) >> 2;
    const bool use_sparse = (sparse_blocks != nullptr && n_sparse_blocks > 0 && total_blks > n_sparse_blocks);
    const int n_work     = use_sparse ? n_sparse_blocks : total_blks;
    const int32_t* sb_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;

    const int blks_per_split = (n_work + S_splits - 1) / S_splits;
    const int b_beg = split_id * blks_per_split;
    const int b_end = min(b_beg + blks_per_split, n_work);

    const size_t part_idx = (static_cast<size_t>(t) * Hq + hq) * S_splits + split_id;
    if (b_beg >= b_end) {
        if (lane == 0) {
            part_m[part_idx] = -1e30f;
            part_l[part_idx] = 0.0f;
        }
        return;
    }

    // Load Q[t, hq] once per warp
    const size_t q_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
    float qf[8];
    qsa_k4v4::detail::load_vec8_f32(Q + q_off, qf);

    // Prepare packed FP16/BF16 Q for exact tail blocks (scale * log2e baked in)
    const float sc_log2 = scale * kLog2e;
    const qsa_k4v4::detail::PackedTailQ4<TailT> pq_tail =
        qsa_k4v4::detail::load_packed_tail_q4<TailT>(Q + q_off, sc_log2);

    // Prepare Q for history blocks (Mode 0: H128*D_128 rotated; Mode 1: pair-ordered + RoPE freqs)
    float q_rot[8];
    float qx[4], qy[4];
    double r_freq[4];
    float  r_cs[4], r_sn[4];
    if constexpr (!USE_CB) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) q_rot[i] = qf[i] * sc_log2;
        detail::apply_rademacher_8(q_rot, lane * 8);
        detail::wht128_half_warp_8(q_rot, lane);
    } else {
        float q_sc[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) q_sc[i] = qf[i] * sc_log2;
        detail::gather_4pairs_from_vec8_d256<N_ROT>(q_sc, lane, qx, qy);
        if constexpr (N_ROT == 64) {
            if (lane < 8) {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int p = lane * 4 + s;
                    r_freq[s] = detail::rope_inv_freq_d64_f64(p, desc.rope_theta);
                    sincosf(static_cast<float>(r_freq[s]), &r_sn[s], &r_cs[s]);
                }
            }
        }
    }

    float o_hist[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_hist = -1e30f, l_hist = 0.0f;
    float o_tail[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_tail = -1e30f, l_tail = 0.0f;

    for (int bi = b_beg; bi < b_end; ++bi) {
        const int blk_id = use_sparse ? __ldg(sb_row + bi) : bi;
        if (blk_id < 0 || blk_id >= total_blks) continue;

        const int kv_base_pos = blk_id << 2;
        const int lp          = kv_base_pos >> 9;
        const int blk_in_page = blk_id & 127;

        int hit_slot = -1;
        if (tail.tail_pages > 0) {
            const int rslot = qsa_k4v4::detail::ring_slot_of(lp, tail.tail_pages);
            if (sh_tail_ids[rslot] == lp) hit_slot = rslot;
        }

        if (hit_slot >= 0) {
            qsa_k4v4::detail::tail_block_step_d256<TailT>(
                tail.K_tail, tail.V_tail, hit_slot, blk_in_page, hkv, Hkv,
                kv_base_pos, causal_len, lane, pq_tail, o_tail, m_tail, l_tail);
        } else {
            const int phys_page = __ldg(page_table + lp);
            if constexpr (!USE_CB) {
                detail::defect_block_step_zerocal_d256(
                    KV_pages_defect, phys_page, blk_in_page, hkv, Hkv,
                    kv_base_pos, causal_len, lane, q_rot, o_hist, m_hist, l_hist);
            } else {
                detail::defect_block_step_dkm1_d256<N_ROT>(
                    KV_pages_defect, sh_cb_k, phys_page, blk_in_page, hkv, Hkv,
                    kv_base_pos, causal_len, lane, qx, qy, r_freq, r_cs, r_sn,
                    o_hist, m_hist, l_hist);
            }
        }
    }

    // Rotate `o_tail` ONCE into history V-transform space (H128*D_128 for Zero-Cal, H64*D_64 for DKM1)
    // and merge via exact online softmax so `part_o` stays single-buffer!
    if (l_tail > 0.0f) {
        detail::apply_rademacher_8(o_tail, lane * 8);
        if constexpr (!USE_CB) {
            detail::wht128_half_warp_8(o_tail, lane);
        } else {
            detail::wht64_qtr_warp_8(o_tail, lane);
        }
    }

    float m_tot, l_tot;
    float o_tot[8];
    if (l_hist <= 0.0f && l_tail <= 0.0f) {
        m_tot = -1e30f; l_tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_tot[i] = 0.0f;
    } else if (l_tail <= 0.0f) {
        m_tot = m_hist; l_tot = l_hist;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_tot[i] = o_hist[i];
    } else if (l_hist <= 0.0f) {
        m_tot = m_tail; l_tot = l_tail;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_tot[i] = o_tail[i];
    } else {
        m_tot = fmaxf(m_hist, m_tail);
        const float eh = qsa_k4v4_detail::ex2_approx(m_hist - m_tot);
        const float et = qsa_k4v4_detail::ex2_approx(m_tail - m_tot);
        l_tot = l_hist * eh + l_tail * et;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_tot[i] = o_hist[i] * eh + o_tail[i] * et;
    }

    if (lane == 0) {
        part_m[part_idx] = m_tot;
        part_l[part_idx] = l_tot;
    }
    float* po = part_o + part_idx * D + lane * 8;
    *reinterpret_cast<float4*>(po + 0) = make_float4(o_tot[0], o_tot[1], o_tot[2], o_tot[3]);
    *reinterpret_cast<float4*>(po + 4) = make_float4(o_tot[4], o_tot[5], o_tot[6], o_tot[7]);
}

// Reduce-Gate-Unrotate Epilogue (`USE_H64_V == false`: D_128 * H128; `USE_H64_V == true`: D_64 * H64)
template <int D = 256, bool FUSE_H64_ROT = false, bool USE_H64_V = false>
static __global__ void __launch_bounds__(128, 6)
qsa_defect_tail_decode_reduce_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int gate_row_stride,
    int S_splits
) {
    static_assert(D == 256, "qsa_defect_tail_decode_reduce_kernel requires D == 256");
    const int hq   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    if (t >= T || hq >= Hq) return;

    const int tid  = threadIdx.x; // 0..127 (each thread owns 2 dims: tid*2, tid*2+1)
    const int warp = tid >> 5;    // 0..3 (quarter 0..3 of D=256!)
    const int lane = tid & 31;

    __shared__ __align__(16) float sh_o[256];
    __shared__ float sh_m[kMaxDecodeSplits];
    __shared__ float sh_w[kMaxDecodeSplits];
    __shared__ float sh_l_tot;

    const size_t base_idx = (static_cast<size_t>(t) * Hq + hq) * S_splits;
    if (tid < S_splits) {
        sh_m[tid] = part_m[base_idx + tid];
    }
    __syncthreads();

    if (warp == 0) {
        float m_max = -1e30f;
        for (int s = lane; s < S_splits; s += 32) {
            m_max = fmaxf(m_max, sh_m[s]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, o));

        float l_sum = 0.0f;
        for (int s = lane; s < S_splits; s += 32) {
            const float lp = part_l[base_idx + s];
            const float w  = (lp > 0.0f) ? qsa_k4v4_detail::ex2_approx(sh_m[s] - m_max) : 0.0f;
            sh_w[s] = w;
            l_sum += lp * w;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) l_sum += __shfl_xor_sync(0xffffffffu, l_sum, o);
        if (lane == 0) sh_l_tot = l_sum;
    }
    __syncthreads();

    const float inv_l = (sh_l_tot > 0.0f) ? (1.0f / sh_l_tot) : 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    for (int s = 0; s < S_splits; ++s) {
        const float w = sh_w[s];
        if (w > 0.0f) {
            const float2 ov = *reinterpret_cast<const float2*>(part_o + (base_idx + s) * D + tid * 2);
            o0 = fmaf(w, ov.x, o0);
            o1 = fmaf(w, ov.y, o1);
        }
    }

    // Apply exact inverse H64 within each 64-dim quarter (32 lanes x 2 dims = 64 dims!)
    qsa_k4v4_detail::wht64_warp_2_unscaled(o0, o1, lane);

    float y0, y1;
    if constexpr (USE_H64_V) {
        // Exact D_64 * H64 inverse
        const float sc64 = inv_l * 0.125f;
        y0 = o0 * sc64 * detail::rademacher_sign(tid * 2 + 0);
        y1 = o1 * sc64 * detail::rademacher_sign(tid * 2 + 1);
    } else {
        // Exact D_128 * H128 = D_128 * (H2 (x) H64) across paired warps (0<->1, 2<->3)
        const float sc128 = inv_l * 0.08838834764831845f; // 1 / sqrt(128)
        sh_o[tid * 2 + 0] = o0 * sc128;
        sh_o[tid * 2 + 1] = o1 * sc128;
        __syncthreads();

        const int half_base = (warp >> 1) * 128; // 0 or 128
        const int j = lane * 2;
        const float2 q0 = *reinterpret_cast<const float2*>(&sh_o[half_base +  0 + j]);
        const float2 q1 = *reinterpret_cast<const float2*>(&sh_o[half_base + 64 + j]);
        const float sgn = (warp & 1) ? -1.0f : 1.0f;
        y0 = (q0.x + sgn * q1.x) * detail::rademacher_sign(tid * 2 + 0);
        y1 = (q0.y + sgn * q1.y) * detail::rademacher_sign(tid * 2 + 1);
    }

    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + tid * 2;
    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + tid * 2)
            : y_off;
        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + g_off));
        y0 *= (1.0f / (1.0f + __expf(-gf.x)));
        y1 *= (1.0f / (1.0f + __expf(-gf.y)));
    }

    if constexpr (!FUSE_H64_ROT) {
        *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = __floats2bfloat162_rn(y0, y1);
    } else {
        qsa_k4v4_detail::wht64_warp_2_unscaled(y0, y1, lane);
        __half* Yh = reinterpret_cast<__half*>(Y) + y_off;
        *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(y0 * 0.125f, y1 * 0.125f);
    }
}

template <int D = 256, int N_ROT = 64, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_defect_tail_decode(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_defect,
    const DefectMainKvLayerDesc& desc,
    const qsa_k4v4::RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    int S_splits = kDefectFlashSplits,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || S_splits <= 0) return;
    if (S_splits > kMaxDecodeSplits) S_splits = kMaxDecodeSplits;
    const float scale  = 1.0f / std::sqrt(static_cast<float>(D));
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 8) ? 1 : ((gqa + 7) >> 3);
    const int threads  = (n_hq_grp == 1) ? (gqa * 32) : 256;
    if (desc.has_codebook()) {
        qsa_defect_tail_decode_split_kernel<D, N_ROT, TailT, true><<<dim3(S_splits * n_hq_grp, Hkv, T), threads, 0, stream>>>(
            Q, KV_pages_defect, desc, tail, page_table, pos_ids,
            sparse_blocks, n_sparse_blocks, part_m, part_l, part_o,
            T, Hq, Hkv, scale, S_splits);
        qsa_defect_tail_decode_reduce_kernel<D, FUSE_H64_ROT, true><<<dim3(Hq, T), 128, 0, stream>>>(
            part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S_splits);
    } else {
        qsa_defect_tail_decode_split_kernel<D, N_ROT, TailT, false><<<dim3(S_splits * n_hq_grp, Hkv, T), threads, 0, stream>>>(
            Q, KV_pages_defect, desc, tail, page_table, pos_ids,
            sparse_blocks, n_sparse_blocks, part_m, part_l, part_o,
            T, Hq, Hkv, scale, S_splits);
        qsa_defect_tail_decode_reduce_kernel<D, FUSE_H64_ROT, false><<<dim3(Hq, T), 128, 0, stream>>>(
            part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S_splits);
    }
}

// Track B Rank 2 (B2.2): DEFECT Track 2 (544 B/blk) + Rolling FP16 Tail Tree-Verify Reduce-Gate Kernel
// Supports BOTH Mode 0 (Zero-Cal H128*D_128, USE_H64_V=false) and Mode 1 (Calibrated DKM1 H64*D_64, USE_H64_V=true)!
template <int D = 256, bool FUSE_H64_ROT = false, bool USE_H64_V = false>
static __global__ void __launch_bounds__(128, 4)
qsa_defect_tail_decode_tree_reduce_kernel(
    const float* __restrict__ part_m,            // [T, Hq, S_splits] (log2 scale; ignored when base_pos <= 0)
    const float* __restrict__ part_l,            // [T, Hq, S_splits]
    const float* __restrict__ part_o,            // [T, Hq, S_splits, D] (H*D-rotated)
    const __nv_bfloat16* __restrict__ Q_tree,    // [T, Hq, D]
    const __nv_bfloat16* __restrict__ K_tree,    // [T, Hkv, D]
    const __nv_bfloat16* __restrict__ V_tree,    // [T, Hkv, D]
    const uint32_t* __restrict__ ancestor_mask,  // [T]
    const __nv_bfloat16* __restrict__ gate,      // [T, gate_row_stride] (nullable)
    __nv_bfloat16* __restrict__ Y,               // [T, Hq, D]
    int T, int Hq, int Hkv,
    int base_pos_arg,
    float scale,
    int gate_row_stride,
    int S_splits,
    const int32_t* __restrict__ d_base_pos = nullptr
) {
    static_assert(D == 256, "qsa_defect_tail_decode_tree_reduce_kernel requires D == 256");
    const int hq   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (2 dims/thread -> 256 dims)
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    if (hq >= Hq || t >= T) return;

    const int hkv = hq / (Hq / Hkv);
    const int base_pos = (d_base_pos != nullptr) ? __ldg(d_base_pos) : base_pos_arg;
    const uint32_t anc_mask = __ldg(ancestor_mask + t);

    __shared__ float sh_m[kMaxDecodeSplits];
    __shared__ float sh_w[kMaxDecodeSplits];
    __shared__ float sh_o[D];
    __shared__ float sh_wred[4];
    __shared__ float sh_m_comm;
    __shared__ float sh_l_comm;
    __shared__ float sh_score_j;

    float oc0 = 0.0f, oc1 = 0.0f;
    float m_comm = -1e30f;
    float l_comm = 0.0f;
    if (base_pos > 0) {
        const size_t base_idx = (static_cast<size_t>(t) * Hq + hq) * S_splits;
        if (tid < S_splits) sh_m[tid] = part_m[base_idx + tid];
        __syncthreads();

        if (warp == 0) {
            float mx = -1e30f;
            for (int s = lane; s < S_splits; s += 32) mx = fmaxf(mx, sh_m[s]);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) sh_m_comm = mx;
        }
        __syncthreads();
        m_comm = sh_m_comm;

        if (warp == 0) {
            float l_sum = 0.0f;
            for (int s = lane; s < S_splits; s += 32) {
                const float lp = part_l[base_idx + s];
                const float w  = (lp > 0.0f) ? qsa_k4v4_detail::ex2_approx(sh_m[s] - m_comm) : 0.0f;
                sh_w[s] = w;
                l_sum += lp * w;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) l_sum += __shfl_xor_sync(0xffffffffu, l_sum, o);
            if (lane == 0) sh_l_comm = l_sum;
        }
        __syncthreads();
        l_comm = sh_l_comm;

        if (l_comm > 0.0f) {
            float o0 = 0.0f, o1 = 0.0f;
            for (int s = 0; s < S_splits; ++s) {
                const float w = sh_w[s];
                if (w > 0.0f) {
                    const float2 ov = *reinterpret_cast<const float2*>(part_o + (base_idx + s) * D + tid * 2);
                    o0 = fmaf(w, ov.x, o0);
                    o1 = fmaf(w, ov.y, o1);
                }
            }
            qsa_k4v4_detail::wht64_warp_2_unscaled(o0, o1, lane);
            if constexpr (USE_H64_V) {
                oc0 = o0 * 0.125f * detail::rademacher_sign(tid * 2 + 0);
                oc1 = o1 * 0.125f * detail::rademacher_sign(tid * 2 + 1);
            } else {
                constexpr float kInvSqrt128 = 0.08838834764831845f;
                sh_o[tid * 2 + 0] = o0 * kInvSqrt128;
                sh_o[tid * 2 + 1] = o1 * kInvSqrt128;
                __syncthreads();
                const int half_base = (warp >> 1) * 128;
                const int j = lane * 2;
                const float2 q0 = *reinterpret_cast<const float2*>(&sh_o[half_base +  0 + j]);
                const float2 q1 = *reinterpret_cast<const float2*>(&sh_o[half_base + 64 + j]);
                const float sgn = (warp & 1) ? -1.0f : 1.0f;
                oc0 = (q0.x + sgn * q1.x) * detail::rademacher_sign(tid * 2 + 0);
                oc1 = (q0.y + sgn * q1.y) * detail::rademacher_sign(tid * 2 + 1);
                __syncthreads();
            }
        }
    }

    const float2 qv = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(Q_tree + (static_cast<size_t>(t) * Hq + hq) * D + tid * 2));
    const float scale_log2 = scale * 1.4426950408889634f;
    float m_tot = (l_comm > 0.0f) ? m_comm : -1e30f;
    float l_tot = l_comm;
    float acc0  = oc0;
    float acc1  = oc1;

    for (int j = 0; j < T; ++j) {
        if (((anc_mask >> j) & 1u) == 0u) continue;
        const size_t kv_off = (static_cast<size_t>(j) * Hkv + hkv) * D + tid * 2;
        const float2 kv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(K_tree + kv_off));
        float dot = fmaf(qv.x, kv.x, qv.y * kv.y);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (lane == 0) sh_wred[warp] = dot;
        __syncthreads();
        if (tid == 0) {
            sh_score_j = (sh_wred[0] + sh_wred[1] + sh_wred[2] + sh_wred[3]) * scale_log2;
        }
        __syncthreads();
        const float sc_j = sh_score_j;
        const float2 vv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(V_tree + kv_off));
        const float m_new = fmaxf(m_tot, sc_j);
        const float alpha = (l_tot > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_tot - m_new) : 0.0f;
        const float p_j   = qsa_k4v4_detail::ex2_approx(sc_j - m_new);
        acc0  = fmaf(p_j, vv.x, acc0 * alpha);
        acc1  = fmaf(p_j, vv.y, acc1 * alpha);
        l_tot = fmaf(l_tot, alpha, p_j);
        m_tot = m_new;
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float y0 = acc0 * inv_l;
    float y1 = acc1 * inv_l;
    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + tid * 2;
    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + tid * 2)
            : y_off;
        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + g_off));
        y0 *= (1.0f / (1.0f + __expf(-gf.x)));
        y1 *= (1.0f / (1.0f + __expf(-gf.y)));
    }
    if constexpr (!FUSE_H64_ROT) {
        *reinterpret_cast<__nv_bfloat162*>(Y + y_off) = __floats2bfloat162_rn(y0, y1);
    } else {
        qsa_k4v4_detail::wht64_warp_2_unscaled(y0, y1, lane);
        __half* Yh = reinterpret_cast<__half*>(Y) + y_off;
        *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(y0 * 0.125f, y1 * 0.125f);
    }
}

template <int D = 256, int N_ROT = 64, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_defect_tail_decode_tree(
    const __nv_bfloat16* Q_tree,
    const __nv_bfloat16* K_tree,
    const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_defect,
    const DefectMainKvLayerDesc& desc,
    const qsa_k4v4::RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* committed_pos_ids, // [T] = max(0, base_pos - 1)
    const int32_t* d_base_pos,        // [1] = base_pos
    const uint32_t* ancestor_mask,    // [T]
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    int S_splits = kDefectFlashSplits,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) {
    if (T <= 0 || T > 32 || Hq <= 0 || Hkv <= 0 || S_splits <= 0) return;
    if (S_splits > kMaxDecodeSplits) S_splits = kMaxDecodeSplits;
    const float scale  = 1.0f / std::sqrt(static_cast<float>(D));
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 8) ? 1 : ((gqa + 7) >> 3);
    const int threads  = (n_hq_grp == 1) ? (gqa * 32) : 256;
    if (desc.has_codebook()) {
        qsa_defect_tail_decode_split_kernel<D, N_ROT, TailT, true><<<dim3(S_splits * n_hq_grp, Hkv, T), threads, 0, stream>>>(
            Q_tree, KV_pages_defect, desc, tail, page_table, committed_pos_ids,
            sparse_blocks, n_sparse_blocks, part_m, part_l, part_o,
            T, Hq, Hkv, scale, S_splits);
        qsa_defect_tail_decode_tree_reduce_kernel<D, FUSE_H64_ROT, true><<<dim3(Hq, T), 128, 0, stream>>>(
            part_m, part_l, part_o, Q_tree, K_tree, V_tree, ancestor_mask, gate, Y,
            T, Hq, Hkv, 0, scale, gate_row_stride, S_splits, d_base_pos);
    } else {
        qsa_defect_tail_decode_split_kernel<D, N_ROT, TailT, false><<<dim3(S_splits * n_hq_grp, Hkv, T), threads, 0, stream>>>(
            Q_tree, KV_pages_defect, desc, tail, page_table, committed_pos_ids,
            sparse_blocks, n_sparse_blocks, part_m, part_l, part_o,
            T, Hq, Hkv, scale, S_splits);
        qsa_defect_tail_decode_tree_reduce_kernel<D, FUSE_H64_ROT, false><<<dim3(Hq, T), 128, 0, stream>>>(
            part_m, part_l, part_o, Q_tree, K_tree, V_tree, ancestor_mask, gate, Y,
            T, Hq, Hkv, 0, scale, gate_row_stride, S_splits, d_base_pos);
    }
}

// ============================================================================
// 4) BF16-TC (mma.sync.m16n8k16) Dense & Sparse Prefill Kernel (`<= 38 KB` SMEM,
//    0 B dynamic SMEM, 0 B spills, 0 B stack, 2-3 CTAs/SM!)
//    - Handles BOTH dense causal prefill (`sparse_blocks == nullptr`) AND sparse
//      Top-K prefill (`sparse_blocks != nullptr`, `idx_group` = 1, 2, 4)!
//    - Handles BOTH Mode 0 (Zero-Cal H128*D_128) AND Mode 1 (Calibrated DKM1)!
//    - Processes History DEFECT-544 blocks first -> unrotates `O` ONCE -> processes
//      Rolling FP16 Tail blocks directly into the same `O` accumulator!
// ============================================================================
template <int D = 256, int N_ROT = 64, int BMQ = 2, int HQT = 8, typename TailT = __half, bool FUSE_H64_ROT = false, bool USE_CB = false>
static __global__ void __launch_bounds__(128, 2)
qsa_defect_tail_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t* __restrict__ KV_pages_defect,
    DefectMainKvLayerDesc desc,
    qsa_k4v4::RollingTailConstView<TailT> tail,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate, int gate_row_stride,
    __nv_bfloat16* __restrict__ Y,
    int T, int Hq, int Hkv,
    float scale,
    int idx_group
) {
    static_assert(D == 256, "qsa_defect_tail_prefill_tc_kernel requires D == 256");
    static_assert(BMQ * HQT <= 16, "BMQ * HQT must fit 1 m16n8k16 M-tile (<= 16)");
    constexpr int kRows = BMQ * HQT;
    constexpr int kStr  = 264; // 256 + 8 BF16 padding -> zero ldmatrix bank conflicts!
    constexpr float kLog2e = 1.4426950408889634f;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + HQT - 1) / HQT;
    const int t_tile   = static_cast<int>(blockIdx.x) / n_hq_grp;
    const int hq_grp   = static_cast<int>(blockIdx.x) % n_hq_grp;
    const int hkv      = static_cast<int>(blockIdx.y);
    const int t0       = t_tile * BMQ;
    const int hq_base  = hkv * gqa + hq_grp * HQT;
    if (t0 >= T || hkv >= Hkv) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 sh_Q[16][kStr]; // 8,448 B
    __shared__ __align__(16) __nv_bfloat16 sh_K[16][kStr]; // 8,448 B
    __shared__ __align__(16) __nv_bfloat16 sh_V[16][kStr]; // 8,448 B
    __shared__ __align__(16) float         sh_S[4][16][16]; // 4,096 B (reused for O unrotate!)
    __shared__ __align__(16) __nv_bfloat16 sh_P[16][16];    //   512 B
    __shared__ float                       sh_m[16];
    __shared__ float                       sh_l[16];
    __shared__ float                       sh_exp_old[16];
    __shared__ int32_t                     sh_kv_pos[16];
    __shared__ int32_t                     sh_q_pos[BMQ];
    __shared__ int32_t                     sh_tail_ids[qsa_k4v4::kMaxTailPages];
    __shared__ int32_t                     sh_buf_blks[4];
    __shared__ int32_t                     sh_buf_slots[4];
    __shared__ __align__(16) __half2       sh_cb_k[USE_CB ? kCodebookElemsPerHkv : 1]; // 8,192 B (if USE_CB)

    if constexpr (USE_CB) {
        detail::load_cb_k_smem(
            sh_cb_k, desc.cb_k + static_cast<size_t>(hkv) * kCodebookElemsPerHkv,
            tid, 128);
    }

    if (tid < BMQ) {
        const int ti = t0 + tid;
        sh_q_pos[tid] = (ti < T) ? __ldg(pos_ids + ti) : -1;
    }
    if (tid < qsa_k4v4::kMaxTailPages) {
        sh_tail_ids[tid] = (tid < tail.tail_pages && tail.tail_page_ids != nullptr)
            ? __ldg(tail.tail_page_ids + tid) : -1;
    }
    __syncthreads();

    int max_q_pos = -1;
    #pragma unroll
    for (int bt = 0; bt < BMQ; ++bt) {
        if (sh_q_pos[bt] > max_q_pos) max_q_pos = sh_q_pos[bt];
    }
    if (max_q_pos < 0) return;

    auto is_tail_blk = [&](int blk_id) -> int {
        if (tail.tail_pages <= 0) return -1;
        const int lp = (blk_id << 2) >> 9;
        const int rslot = qsa_k4v4::detail::ring_slot_of(lp, tail.tail_pages);
        return (sh_tail_ids[rslot] == lp) ? rslot : -1;
    };

    // Load Q into sh_Q (for Mode 0 history pass: H128*D_128 rotated; for Mode 1 DKM1: original Q!)
    // Each of 4 warps loads rows r = warp, warp+4, warp+8, warp+12 (up to 4 rows/warp)
    for (int r = warp; r < 16; r += 4) {
        const int bt = r / HQT;
        const int hl = r % HQT;
        const int ti = t0 + bt;
        const int hq = hq_base + hl;
        if (r < kRows && ti < T && hq < (hkv + 1) * gqa && hq < Hq) {
            float qv[8];
            qsa_k4v4::detail::load_vec8_f32(Q + (static_cast<size_t>(ti) * Hq + hq) * D + lane * 8, qv);
            if constexpr (!USE_CB) {
                detail::apply_rademacher_8(qv, lane * 8);
                detail::wht128_half_warp_8(qv, lane);
            }
            qsa_k4v4::detail::store_vec8_f32(&sh_Q[r][lane * 8], qv);
        } else {
            *reinterpret_cast<uint4*>(&sh_Q[r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 16) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
        sh_exp_old[tid] = 1.0f;
    }
    __syncthreads();

    // Per-warp O accumulators: warp `warp` owns D-slice [warp*64 .. warp*64 + 63] = 8 N-tiles of 8!
    float o_acc[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
    }

    const int max_total_blks = (max_q_pos + 4) >> 2;
    const bool use_sparse = (sparse_blocks != nullptr && n_sparse_blocks > 0 && max_total_blks > n_sparse_blocks);
    // Note: when use_sparse is true, caller guarantees all BMQ tokens in this tile share one sparse row
    // (i.e. BMQ == 1 when idx_group == 1, or BMQ == 2 when idx_group >= 2 and t0 is aligned!)
    const int32_t* sb_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t0) * n_sparse_blocks) : nullptr;
    const int n_work = use_sparse ? n_sparse_blocks : max_total_blks;

    const float sc_log2 = scale * kLog2e;
    const int row0_mma = lane >> 2;        // 0..7
    const int col0_mma = (lane & 3) * 2;   // 0, 2, 4, 6

    // Helper lambda: run one m16n8k16 tile on sh_Q @ sh_K^T -> softmax -> sh_P @ sh_V -> o_acc
    auto run_tc_tile = [&](int n_kv_valid) {
        if (n_kv_valid <= 0) return;

        // 1) S = sh_Q[16, 256] @ sh_K[16, 256]^T (4 warps split K=256 into 4x64)
        float s0[4] = {0, 0, 0, 0};
        float s1[4] = {0, 0, 0, 0};
        const int k_base = warp * 64;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            uint32_t a[4];
            qsa_k4v4_detail::ldmatrix_x4(a, &sh_Q[lane & 15][k_base + ks + ((lane >> 4) * 8)]);
            uint32_t b0[2], b1[2];
            qsa_k4v4_detail::ldmatrix_x2(b0, &sh_K[0 + (lane & 7)][k_base + ks + (((lane >> 3) & 1) * 8)]);
            qsa_k4v4_detail::ldmatrix_x2(b1, &sh_K[8 + (lane & 7)][k_base + ks + (((lane >> 3) & 1) * 8)]);
            qsa_k4v4_detail::mma_bf16_m16n8k16(s0, a, b0);
            qsa_k4v4_detail::mma_bf16_m16n8k16(s1, a, b1);
        }

        sh_S[warp][row0_mma + 0][col0_mma + 0] = s0[0];
        sh_S[warp][row0_mma + 0][col0_mma + 1] = s0[1];
        sh_S[warp][row0_mma + 8][col0_mma + 0] = s0[2];
        sh_S[warp][row0_mma + 8][col0_mma + 1] = s0[3];
        sh_S[warp][row0_mma + 0][8 + col0_mma + 0] = s1[0];
        sh_S[warp][row0_mma + 0][8 + col0_mma + 1] = s1[1];
        sh_S[warp][row0_mma + 8][8 + col0_mma + 0] = s1[2];
        sh_S[warp][row0_mma + 8][8 + col0_mma + 1] = s1[3];
        __syncthreads();

        // 2) Online softmax across 16 rows (16 rows x 8 threads/row or 1 thread/row? Use 1 warp = 4 rows x 8? Even simpler: tid 0..127 -> 8 threads/row? No, 16 rows -> 1 thread per (row, col/2) or 16 rows x 16 cols -> 1 thread per row with 16 elems, only 16 threads? Better: 16 rows x 8 lanes = 128 threads = 100% occupancy!)
        const int r_s   = tid >> 3;        // 0..15
        const int c_sub = (tid & 7) * 2;   // 0, 2, 4, 6, 8, 10, 12, 14
        const int bt_r  = (r_s < kRows) ? (r_s / HQT) : 0;
        const int qpos_r = (r_s < kRows) ? sh_q_pos[bt_r] : -1;

        const int kp0 = sh_kv_pos[c_sub + 0];
        const int kp1 = sh_kv_pos[c_sub + 1];
        const bool ok0 = (r_s < kRows) && (qpos_r >= 0) && (c_sub + 0 < n_kv_valid) && (kp0 >= 0) && (kp0 <= qpos_r);
        const bool ok1 = (r_s < kRows) && (qpos_r >= 0) && (c_sub + 1 < n_kv_valid) && (kp1 >= 0) && (kp1 <= qpos_r);

        float v0 = ok0 ? ((sh_S[0][r_s][c_sub + 0] + sh_S[1][r_s][c_sub + 0] + sh_S[2][r_s][c_sub + 0] + sh_S[3][r_s][c_sub + 0]) * sc_log2) : -1e30f;
        float v1 = ok1 ? ((sh_S[0][r_s][c_sub + 1] + sh_S[1][r_s][c_sub + 1] + sh_S[2][r_s][c_sub + 1] + sh_S[3][r_s][c_sub + 1]) * sc_log2) : -1e30f;

        float rm = fmaxf(v0, v1);
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 4));
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));

        const float m_old = sh_m[r_s];
        const float l_old = sh_l[r_s];
        const float m_new = fmaxf(m_old, rm);
        const float exp_o = (l_old > 0.0f) ? qsa_k4v4_detail::ex2_approx(m_old - m_new) : 0.0f;

        const float p0 = ok0 ? qsa_k4v4_detail::ex2_approx(v0 - m_new) : 0.0f;
        const float p1 = ok1 ? qsa_k4v4_detail::ex2_approx(v1 - m_new) : 0.0f;
        *reinterpret_cast<__nv_bfloat162*>(&sh_P[r_s][c_sub]) = __floats2bfloat162_rn(p0, p1);

        float pl = p0 + p1;
        pl += __shfl_xor_sync(0xffffffffu, pl, 4);
        pl += __shfl_xor_sync(0xffffffffu, pl, 2);
        pl += __shfl_xor_sync(0xffffffffu, pl, 1);

        if ((tid & 7) == 0) {
            sh_m[r_s]       = m_new;
            sh_l[r_s]       = l_old * exp_o + pl;
            sh_exp_old[r_s] = exp_o;
        }
        __syncthreads();

        // 3) Rescale o_acc and accumulate O += sh_P[16, 16] @ sh_V[16, 256]
        const float eo0 = sh_exp_old[row0_mma + 0];
        const float eo8 = sh_exp_old[row0_mma + 8];
        uint32_t ap[4];
        qsa_k4v4_detail::ldmatrix_x4(ap, &sh_P[lane & 15][(lane >> 4) * 8]);
        const int d_base = warp * 64;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            o_acc[n][0] *= eo0; o_acc[n][1] *= eo0;
            o_acc[n][2] *= eo8; o_acc[n][3] *= eo8;
            uint32_t bv[2];
            qsa_k4v4_detail::ldmatrix_x2_trans(bv, &sh_V[lane & 15][d_base + n * 8]);
            qsa_k4v4_detail::mma_bf16_m16n8k16(o_acc[n], ap, bv);
        }
        __syncthreads();
    };

    // Pass 1: Process ALL History (DEFECT-544) blocks in tiles of up to 4 blocks (16 KV tokens)
    int n_buf = 0;
    int tail_count = 0;

    auto flush_hist_buf = [&]() {
        if (n_buf <= 0) return;
        __syncthreads();
        const int n_kv = n_buf * 4;
        // 4 warps each decode 1 block (4 tokens/block) into sh_K[warp*4 + tk] and sh_V[warp*4 + tk]!
        if (warp < n_buf) {
            const int blk_id      = sh_buf_blks[warp];
            const int kv_base_pos = blk_id << 2;
            const int lp          = kv_base_pos >> 9;
            const int blk_in_page = blk_id & 127;
            const int phys_page   = __ldg(page_table + lp);
            const size_t blk_idx  = (static_cast<size_t>(phys_page) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
            const uint32_t* blk_u32 = KV_pages_defect + blk_idx * kDefectBlockU32;

            if (lane < 4) sh_kv_pos[warp * 4 + lane] = kv_base_pos + lane;

            const uint32_t meta_my = (lane < 8) ? __ldg(blk_u32 + kDefectMetaOffU32 + lane) : 0u;
            const bool is_hi_half = (lane >= 16);
            const int  qtr_id     = lane >> 3;

            #pragma unroll
            for (int tk = 0; tk < 4; ++tk) {
                const uint32_t k_u16 = detail::load_warp_u16_from_u32x16(blk_u32 + kDefectKOffU32 + tk * 16, lane);
                const uint32_t v_u16 = detail::load_warp_u16_from_u32x16(blk_u32 + kDefectVOffU32 + tk * 16, lane);
                const uint32_t m_lo  = __shfl_sync(0xffffffffu, meta_my, tk * 2 + 0);
                const uint32_t m_hi  = __shfl_sync(0xffffffffu, meta_my, tk * 2 + 1);
                const int row_kv     = warp * 4 + tk;

                if constexpr (!USE_CB) {
                    const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&m_lo));
                    const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&m_hi));
                    const float ksc = is_hi_half ? kf2.y : kf2.x;
                    const float vsc = is_hi_half ? vf2.y : vf2.x;
                    float kv8[8], vv8[8];
                    detail::unpack8_lm2(k_u16, ksc, kv8);
                    detail::unpack8_lm2(v_u16, vsc, vv8);
                    qsa_k4v4::detail::store_vec8_f32(&sh_K[row_kv][lane * 8], kv8);
                    qsa_k4v4::detail::store_vec8_f32(&sh_V[row_kv][lane * 8], vv8);
                } else {
                    // Decode V (H64*D_64 with 4x FP16 scales)
                    const uint32_t vsel = (qtr_id >= 2) ? m_hi : m_lo;
                    const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vsel));
                    const float vsc  = (qtr_id & 1) ? vf2.y : vf2.x;
                    float vv8[8];
                    detail::unpack8_lm2(v_u16, vsc, vv8);
                    qsa_k4v4::detail::store_vec8_f32(&sh_V[row_kv][lane * 8], vv8);

                    // Decode K from 8 KB SMEM DKM1 codebook + 2M-safe RoPE on 32 pairs (lanes 0..7)
                    if constexpr (N_ROT == 64) {
                        if (lane < 8) {
                            const int pos_tk = kv_base_pos + tk;
                            #pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const int p = lane * 4 + s;
                                const float2 cv = __half22float2(sh_cb_k[p * 16 + ((k_u16 >> (4 * s)) & 0xFu)]);
                                const double inv_f = detail::rope_inv_freq_d64_f64(p, desc.rope_theta);
                                float sn, cs;
                                detail::rope_sincos_2m_safe(pos_tk, inv_f, sn, cs);
                                sh_K[row_kv][p]      = __float2bfloat16_rn(cv.x * cs - cv.y * sn);
                                sh_K[row_kv][p + 32] = __float2bfloat16_rn(cv.x * sn + cv.y * cs);
                            }
                        } else {
                            float kv8[8];
                            #pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                const int p = lane * 4 + s;
                                const float2 cv = __half22float2(sh_cb_k[p * 16 + ((k_u16 >> (4 * s)) & 0xFu)]);
                                kv8[2 * s + 0] = cv.x;
                                kv8[2 * s + 1] = cv.y;
                            }
                            qsa_k4v4::detail::store_vec8_f32(&sh_K[row_kv][lane * 8], kv8);
                        }
                    } else {
                        float kv8[8];
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const int p = lane * 4 + s;
                            const float2 cv = __half22float2(sh_cb_k[p * 16 + ((k_u16 >> (4 * s)) & 0xFu)]);
                            kv8[2 * s + 0] = cv.x;
                            kv8[2 * s + 1] = cv.y;
                        }
                        qsa_k4v4::detail::store_vec8_f32(&sh_K[row_kv][lane * 8], kv8);
                    }
                }
            }
        } else {
            // Zero padded rows
            if (lane < 4) sh_kv_pos[warp * 4 + lane] = -1;
            #pragma unroll
            for (int tk = 0; tk < 4; ++tk) {
                *reinterpret_cast<uint4*>(&sh_K[warp * 4 + tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_V[warp * 4 + tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        run_tc_tile(n_kv);
        n_buf = 0;
    };

    for (int bi = 0; bi < n_work; ++bi) {
        const int blk_id = use_sparse ? __ldg(sb_row + bi) : bi;
        if (blk_id < 0 || blk_id >= max_total_blks) continue;
        if (is_tail_blk(blk_id) >= 0) {
            ++tail_count;
            continue;
        }
        if (tid == 0) sh_buf_blks[n_buf] = blk_id;
        ++n_buf;
        if (n_buf == 4) flush_hist_buf();
    }
    flush_hist_buf();

    // Unrotate accumulated history O ONCE (D_128*H128 for Zero-Cal, D_64*H64 for DKM1)
    // Reuse sh_S (4,096 B = 4 rows x 256 FP32!) in 4 batches of 4 rows so O moves into original space!
    float* sh_O4 = &sh_S[0][0][0]; // [4][256] FP32
    auto unrotate_o_in_place = [&]() {
        const int d_base = warp * 64;
        for (int rbase = 0; rbase < kRows; rbase += 4) {
            // Scatter 4 rows of o_acc into sh_O4[0..3][0..255]
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int rA = row0_mma + 0;
                const int rB = row0_mma + 8;
                if (rA >= rbase && rA < rbase + 4) {
                    sh_O4[(rA - rbase) * 256 + d_base + n * 8 + col0_mma + 0] = o_acc[n][0];
                    sh_O4[(rA - rbase) * 256 + d_base + n * 8 + col0_mma + 1] = o_acc[n][1];
                }
                if (rB >= rbase && rB < rbase + 4) {
                    sh_O4[(rB - rbase) * 256 + d_base + n * 8 + col0_mma + 0] = o_acc[n][2];
                    sh_O4[(rB - rbase) * 256 + d_base + n * 8 + col0_mma + 1] = o_acc[n][3];
                }
            }
            __syncthreads();
            // Each of the 4 warps unrotates 1 full row (256 dims = 32 lanes x 8 dims)
            const int r = rbase + warp;
            if (r < kRows) {
                float ov[8];
                float* rowp = sh_O4 + warp * 256 + lane * 8;
                const float4 v0 = *reinterpret_cast<const float4*>(rowp + 0);
                const float4 v1 = *reinterpret_cast<const float4*>(rowp + 4);
                ov[0] = v0.x; ov[1] = v0.y; ov[2] = v0.z; ov[3] = v0.w;
                ov[4] = v1.x; ov[5] = v1.y; ov[6] = v1.z; ov[7] = v1.w;
                if constexpr (!USE_CB) {
                    detail::wht128_half_warp_8(ov, lane);
                } else {
                    detail::wht64_qtr_warp_8(ov, lane);
                }
                detail::apply_rademacher_8(ov, lane * 8);
                *reinterpret_cast<float4*>(rowp + 0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
                *reinterpret_cast<float4*>(rowp + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
            }
            __syncthreads();
            // Reload unrotated 4 rows back into o_acc
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int rA = row0_mma + 0;
                const int rB = row0_mma + 8;
                if (rA >= rbase && rA < rbase + 4) {
                    o_acc[n][0] = sh_O4[(rA - rbase) * 256 + d_base + n * 8 + col0_mma + 0];
                    o_acc[n][1] = sh_O4[(rA - rbase) * 256 + d_base + n * 8 + col0_mma + 1];
                }
                if (rB >= rbase && rB < rbase + 4) {
                    o_acc[n][2] = sh_O4[(rB - rbase) * 256 + d_base + n * 8 + col0_mma + 0];
                    o_acc[n][3] = sh_O4[(rB - rbase) * 256 + d_base + n * 8 + col0_mma + 1];
                }
            }
            __syncthreads();
        }
    };

    // Pass 2: If any tail blocks exist, unrotate history O once -> reload unrotated Q (for Zero-Cal) -> run tail blocks!
    if (tail_count > 0) {
        unrotate_o_in_place();
        if constexpr (!USE_CB) {
            // Reload original unrotated Q into sh_Q for exact FP16 tail dot products
            for (int r = warp; r < 16; r += 4) {
                const int bt = r / HQT;
                const int hl = r % HQT;
                const int ti = t0 + bt;
                const int hq = hq_base + hl;
                if (r < kRows && ti < T && hq < (hkv + 1) * gqa && hq < Hq) {
                    *reinterpret_cast<uint4*>(&sh_Q[r][lane * 8]) =
                        *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(ti) * Hq + hq) * D + lane * 8);
                } else {
                    *reinterpret_cast<uint4*>(&sh_Q[r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
        }

        int nt_buf = 0;

        auto flush_tail_buf = [&]() {
            if (nt_buf <= 0) return;
            __syncthreads();
            const int n_kv = nt_buf * 4;
            if (warp < nt_buf) {
                const int blk_id      = sh_buf_blks[warp];
                const int rslot       = sh_buf_slots[warp];
                const int kv_base_pos = blk_id << 2;
                const int blk_in_page = blk_id & 127;
                if (lane < 4) sh_kv_pos[warp * 4 + lane] = kv_base_pos + lane;
                const int slot0 = blk_in_page << 2;
                const size_t base_off =
                    (((static_cast<size_t>(rslot) * Hkv + hkv) * kPageTokens) + slot0) * D + lane * 8;
                #pragma unroll
                for (int tk = 0; tk < 4; ++tk) {
                    qsa_k4v4::detail::copy_vec8(&sh_K[warp * 4 + tk][lane * 8], tail.K_tail + base_off + tk * D);
                    qsa_k4v4::detail::copy_vec8(&sh_V[warp * 4 + tk][lane * 8], tail.V_tail + base_off + tk * D);
                }
            } else {
                if (lane < 4) sh_kv_pos[warp * 4 + lane] = -1;
                #pragma unroll
                for (int tk = 0; tk < 4; ++tk) {
                    *reinterpret_cast<uint4*>(&sh_K[warp * 4 + tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sh_V[warp * 4 + tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            run_tc_tile(n_kv);
            nt_buf = 0;
        };

        for (int bi = 0; bi < n_work; ++bi) {
            const int blk_id = use_sparse ? __ldg(sb_row + bi) : bi;
            if (blk_id < 0 || blk_id >= max_total_blks) continue;
            const int rslot = is_tail_blk(blk_id);
            if (rslot < 0) continue;
            if (tid == 0) {
                sh_buf_blks[nt_buf]  = blk_id;
                sh_buf_slots[nt_buf] = rslot;
            }
            ++nt_buf;
            if (nt_buf == 4) flush_tail_buf();
        }
        flush_tail_buf();
    } else {
        // Pure history tile: unrotate O once before final epilogue
        unrotate_o_in_place();
    }

    // Final Epilogue: normalize by 1/l, apply optional sigmoid(gate), optional FUSE_H64_ROT, store Y!
    const int d_base = warp * 64;
    for (int rbase = 0; rbase < kRows; rbase += 4) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int rA = row0_mma + 0;
            const int rB = row0_mma + 8;
            if (rA >= rbase && rA < rbase + 4) {
                sh_O4[(rA - rbase) * 256 + d_base + n * 8 + col0_mma + 0] = o_acc[n][0];
                sh_O4[(rA - rbase) * 256 + d_base + n * 8 + col0_mma + 1] = o_acc[n][1];
            }
            if (rB >= rbase && rB < rbase + 4) {
                sh_O4[(rB - rbase) * 256 + d_base + n * 8 + col0_mma + 0] = o_acc[n][2];
                sh_O4[(rB - rbase) * 256 + d_base + n * 8 + col0_mma + 1] = o_acc[n][3];
            }
        }
        __syncthreads();
        const int r = rbase + warp;
        if (r < kRows) {
            const int bt = r / HQT;
            const int hl = r % HQT;
            const int ti = t0 + bt;
            const int hq = hq_base + hl;
            if (ti < T && hq < (hkv + 1) * gqa && hq < Hq) {
                const float inv_l = (sh_l[r] > 0.0f) ? (1.0f / sh_l[r]) : 0.0f;
                const float* rowp = sh_O4 + warp * 256 + lane * 8;
                const float4 v0 = *reinterpret_cast<const float4*>(rowp + 0);
                const float4 v1 = *reinterpret_cast<const float4*>(rowp + 4);
                float o8[8] = {
                    v0.x * inv_l, v0.y * inv_l, v0.z * inv_l, v0.w * inv_l,
                    v1.x * inv_l, v1.y * inv_l, v1.z * inv_l, v1.w * inv_l
                };
                const size_t y_off = (static_cast<size_t>(ti) * Hq + hq) * D + lane * 8;
                if (gate != nullptr) {
                    const size_t g_off = (gate_row_stride > 0)
                        ? (static_cast<size_t>(ti) * gate_row_stride + static_cast<size_t>(hq) * D + lane * 8)
                        : y_off;
                    float gv[8];
                    qsa_k4v4::detail::load_vec8_f32(gate + g_off, gv);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o8[i] *= (1.0f / (1.0f + __expf(-gv[i])));
                    }
                }
                if constexpr (!FUSE_H64_ROT) {
                    qsa_k4v4::detail::store_vec8_f32(Y + y_off, o8);
                } else {
                    detail::wht64_qtr_warp_8(o8, lane);
                    __half* Yh = reinterpret_cast<__half*>(Y) + y_off;
                    qsa_k4v4::detail::store_vec8_f32(Yh, o8);
                }
            }
        }
        __syncthreads();
    }
}

// Public Launcher: Dense Causal DEFECT-544 + Rolling FP16 Tail Tensor-Core Prefill
template <int D = 256, int N_ROT = 64, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_defect_tail_prefill_tc(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_defect,
    const DefectMainKvLayerDesc& desc,
    const qsa_k4v4::RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const __nv_bfloat16* gate, int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    cudaStream_t stream = nullptr,
    float scale_override = 0.0f
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || Hq < Hkv || (Hq % Hkv) != 0) return;
    const float scale = (scale_override > 0.0f) ? scale_override : (1.0f / std::sqrt(static_cast<float>(D)));
    const int gqa = Hq / Hkv;
    if (gqa == 12) {
        constexpr int kBMQ = 1, kHQT = 12;
        dim3 grid(T, Hkv, 1);
        if (desc.has_codebook()) {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, true><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, nullptr, 0,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
        } else {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, false><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, nullptr, 0,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
        }
    } else if (gqa >= 8) {
        constexpr int kBMQ = 2, kHQT = 8;
        const int n_t = (T + kBMQ - 1) / kBMQ;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        dim3 grid(n_t * n_hg, Hkv, 1);
        if (desc.has_codebook()) {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, true><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, nullptr, 0,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
        } else {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, false><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, nullptr, 0,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
        }
    } else {
        constexpr int kBMQ = 4, kHQT = 4;
        const int n_t = (T + kBMQ - 1) / kBMQ;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        dim3 grid(n_t * n_hg, Hkv, 1);
        if (desc.has_codebook()) {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, true><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, nullptr, 0,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
        } else {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, false><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, nullptr, 0,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
        }
    }
}

// Public Launcher: Sparse Top-K DEFECT-544 + Rolling FP16 Tail Tensor-Core Prefill
template <int D = 256, int N_ROT = 64, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_defect_tail_sparse_prefill_tc(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_defect,
    const DefectMainKvLayerDesc& desc,
    const qsa_k4v4::RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate, int gate_row_stride,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    cudaStream_t stream = nullptr,
    int idx_group = 1,
    float scale_override = 0.0f
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || Hq < Hkv || (Hq % Hkv) != 0) return;
    if (sparse_blocks == nullptr || n_sparse_blocks <= 0) {
        launch_qsa_defect_tail_prefill_tc<D, N_ROT, TailT, FUSE_H64_ROT>(
            Q, KV_pages_defect, desc, tail, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, stream, scale_override);
        return;
    }
    const float scale = (scale_override > 0.0f) ? scale_override : (1.0f / std::sqrt(static_cast<float>(D)));
    const int gqa = Hq / Hkv;
    if (gqa == 12) {
        constexpr int kBMQ = 1, kHQT = 12;
        dim3 grid(T, Hkv, 1);
        if (desc.has_codebook()) {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, true><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, idx_group);
        } else {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, false><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, idx_group);
        }
    } else if (gqa >= 8 && idx_group >= 2) {
        // Exact 2-token grouped sparse tile: 2 tokens x 8 heads = 16 rows sharing 1 sparse_blocks row!
        constexpr int kBMQ = 2, kHQT = 8;
        const int n_t  = (T + kBMQ - 1) / kBMQ;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        dim3 grid(n_t * n_hg, Hkv, 1);
        if (desc.has_codebook()) {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, true><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, idx_group);
        } else {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, false><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, idx_group);
        }
    } else if (gqa >= 8) {
        constexpr int kBMQ = 1, kHQT = 8;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        dim3 grid(T * n_hg, Hkv, 1);
        if (desc.has_codebook()) {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, true><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
        } else {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, false><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
        }
    } else {
        constexpr int kBMQ = 1, kHQT = 4;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        dim3 grid(T * n_hg, Hkv, 1);
        if (desc.has_codebook()) {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, true><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
        } else {
            qsa_defect_tail_prefill_tc_kernel<D, N_ROT, kBMQ, kHQT, TailT, FUSE_H64_ROT, false><<<grid, 128, 0, stream>>>(
                Q, KV_pages_defect, desc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
                gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
        }
    }
}

} // namespace optc::kernels::qsa_defect
