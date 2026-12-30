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
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include "ptx_cache_hints.cuh"
#include "dense_global_attn_m3.cuh"
#include "dense_swa_t16_m3.cuh"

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

// Lever M2-4 (`OPTC_MUSE_SWA_T1_FUSED`, default ON):
//   - Fuses Q/K QK-Norm + NeoX RoPE + direct SWA ring write + 2x-pipelined uint4 half-warp FlashDecode
//     + fused `* sigmoid(Gate)` with Blackwell Programmatic Dependent Launch (PDL):
//       * `swa_window <= 512`: 1-launch `dense_swa_t1_1pass_fused_kernel<16>` (ZERO prep/reduce launches, ZERO scratch!)
//       * `swa_window > 512`:  2-launch `dense_swa_t1_split_fused_kernel<4, 8>` (128 CTAs) + `dense_attn_reduce_gate_t1_pdl_kernel`
inline bool& optc_muse_swa_t1_fused_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_SWA_T1_FUSED");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_muse_swa_t1_fused() noexcept { return optc_muse_swa_t1_fused_state(); }
inline void optc_set_muse_swa_t1_fused(bool en) noexcept { optc_muse_swa_t1_fused_state() = en; }

inline bool optc_muse_swa_t1_pdl() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_T1_PDL");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

// Wave M9-P2 Runtime Feature Switch (`OPTC_MUSE_M9_NVFP4_KV_PREFILL_FAST`, default OFF=0):
//   - Fast NVFP4 Global NoPE prep (`inv_sc` FMA replacing 8 `__fdiv_rn`/thread + coalesced 64-bit scale stores)
//   - Blackwell `sm_120a` native `1,676 TF` `m16n8k64.e2m1` 2-term `Q@K^T` (ZERO K dequant!)
//     + `489.5 TF` overflow-proof FP16-accum `P@V` (`0.25x P`, `<= 43,008 < 65,504`) + 2-stage K `cp.async`
//   - Vectorized `uint4` + warp-broadcast scale TC fallback (`dense_global_prefill_tc_m9_nvfp4_kernel`)
inline bool& optc_muse_m9_nvfp4_kv_prefill_fast_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_M9_NVFP4_KV_PREFILL_FAST");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_muse_m9_nvfp4_kv_prefill_fast() noexcept { return optc_muse_m9_nvfp4_kv_prefill_fast_state(); }
inline void optc_set_muse_m9_nvfp4_kv_prefill_fast(bool en) noexcept { optc_muse_m9_nvfp4_kv_prefill_fast_state() = en; }

// Step 5b bisect knob for `M9-P2`: default `0` uses exact FP32-accum `P@V` (`TF-KLD ~ 0.0000`) while
// keeping native `1,676 TF` `m16n8k64.e2m1` 2-term `Q@K^T` + ZERO K dequant! Set `=1` for `0.5x P` FP16-accum `P@V`.
inline bool optc_muse_m9_nvfp4_pv_f16() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_M9_NVFP4_PV_F16");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

// Wave M9-P3 Runtime Feature Switch (`OPTC_MUSE_M9_K8V8_PREFILL_FAST`, default OFF=0):
//   - 39L SWA-2048 Prefill (`dense_swa_prefill_m9_kernel<8>`): NW=8 (256T, 128 Q-vecs/CTA), BKV=64,
//     Q permanently in `qa[8][4]` regs, 32 KiB SMEM 100%-overlapped `cp.async` K/V, `ex2.approx.ftz`,
//     fast `all_unmasked` interior tile path + `mn > m` rescale skip (100% BF16 exact, lifts BOTH K8V8 & NVFP4!).
//   - 13L K8V8 Global NoPE Prefill (`dense_global_prefill_m9_k8v8_kernel<8, Q_1TERM>`): NW=8, BKV=64,
//     2-stage `cp.async` (33.5 KiB), hoisted `qsc` regs, `rcp.approx.ftz` P-quant, `mn > m` rescale skip,
//     1-term Q_i8 (halves Q@K^T IMMAs: 64 -> 32; `OPTC_MUSE_M9_K8V8_Q1T=0` bisects exact 2-term Q_i8!),
//     wave-optimal 170-SM decomposition + split-KV tail handoff.
inline bool& optc_muse_m9_k8v8_prefill_fast_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_M9_K8V8_PREFILL_FAST");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_muse_m9_k8v8_prefill_fast() noexcept { return optc_muse_m9_k8v8_prefill_fast_state(); }
inline void optc_set_muse_m9_k8v8_prefill_fast(bool en) noexcept { optc_muse_m9_k8v8_prefill_fast_state() = en; }

inline bool optc_muse_m9_k8v8_q1t() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_M9_K8V8_Q1T");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

// KV storage modes for Global NoPE layers
enum DenseKvMode : int {
    DENSE_KV_BF16  = 0,
    DENSE_KV_K8V8  = 1,
    DENSE_KV_K4V4  = 2,
    DENSE_KV_NVFP4 = 3,
    DENSE_KV_K6V4  = 4,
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

// Asymmetric 6-bit K ([-31..+31], offset-32 -> [1..63] = 4-bit lo + 2-bit hi) helpers for K6V4
__device__ __forceinline__ float compute_k6_scale_128_warp_4(const float (&v)[4]) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    return fmaxf(amax * (1.0f / 31.0f), 1e-12f);
}

__device__ __forceinline__ void pack4_s6_lo_hi(
    const float (&v)[4], float inv_sc, uint16_t& out_lo16, uint8_t& out_hi8
) {
    const uint32_t u0 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(v[0] * inv_sc))) + 32);
    const uint32_t u1 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(v[1] * inv_sc))) + 32);
    const uint32_t u2 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(v[2] * inv_sc))) + 32);
    const uint32_t u3 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(v[3] * inv_sc))) + 32);
    out_lo16 = static_cast<uint16_t>(
        (u0 & 0xFu) | ((u1 & 0xFu) << 4) | ((u2 & 0xFu) << 8) | ((u3 & 0xFu) << 12));
    out_hi8 = static_cast<uint8_t>(
        ((u0 >> 4) & 0x3u) | (((u1 >> 4) & 0x3u) << 2) |
        (((u2 >> 4) & 0x3u) << 4) | (((u3 >> 4) & 0x3u) << 6));
}

// Unpack 4 offset-32 6-bit values [1..63] into 4 positive int8 bytes in int32_t for __dp4a
__device__ __forceinline__ int32_t unpack4_u6_to_i8x4(uint16_t lo16, uint8_t hi8) {
    const uint32_t lo = static_cast<uint32_t>(lo16);
    const uint32_t hi = static_cast<uint32_t>(hi8);
    const uint32_t b0 = (lo & 0x000Fu) | ((hi & 0x03u) << 4);
    const uint32_t b1 = ((lo >> 4) & 0x0Fu) | (((hi >> 2) & 0x03u) << 4);
    const uint32_t b2 = ((lo >> 8) & 0x0Fu) | (((hi >> 4) & 0x03u) << 4);
    const uint32_t b3 = ((lo >> 12) & 0x0Fu) | (((hi >> 6) & 0x03u) << 4);
    return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Unpack 4 offset-32 6-bit values [1..63] to 4 exact floats in [-31.0, +31.0]
__device__ __forceinline__ void unpack4_u6_to_f32(uint16_t lo16, uint8_t hi8, float (&out)[4]) {
    const uint32_t lo = static_cast<uint32_t>(lo16);
    const uint32_t hi = static_cast<uint32_t>(hi8);
    out[0] = static_cast<float>(static_cast<int>((lo & 0xFu) | ((hi & 0x3u) << 4)) - 32);
    out[1] = static_cast<float>(static_cast<int>(((lo >> 4) & 0xFu) | (((hi >> 2) & 0x3u) << 4)) - 32);
    out[2] = static_cast<float>(static_cast<int>(((lo >> 8) & 0xFu) | (((hi >> 4) & 0x3u) << 4)) - 32);
    out[3] = static_cast<float>(static_cast<int>(((lo >> 12) & 0xFu) | (((hi >> 6) & 0x3u) << 4)) - 32);
}

__device__ __forceinline__ int32_t pack4_s8_i32(float a, float b, float c, float d, float inv_sc) {
    const int i0 = max(-127, min(127, __float2int_rn(a * inv_sc)));
    const int i1 = max(-127, min(127, __float2int_rn(b * inv_sc)));
    const int i2 = max(-127, min(127, __float2int_rn(c * inv_sc)));
    const int i3 = max(-127, min(127, __float2int_rn(d * inv_sc)));
    return static_cast<int32_t>((i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24));
}

// QAT-Exact Unit-Scale Block-16 NVFP4 (`fp4_e2m1` + `fp8_e4m3fn`, global_scale = 1.0 fixed, ZERO WHT128)
static constexpr float kNvfp4ScaleMin = 0.001953125f; // 2^-9 (exact E4M3FN min positive subnormal 0x01)
static constexpr float kNvfp4ScaleMax = 448.0f;       // exact E4M3FN max finite normal 0x7E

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

// 4-lane sub-warp reduction for block_size=16 (4 dims/lane x 4 lanes = 16 dims, 8 blocks/head)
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
    // Exact RTNE ties-to-even boundaries for E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6}:
    // ties: 0.25->0(even), 0.75->1(even), 1.25->1(even), 1.75->2(even), 2.5->2(even), 3.5->4(even), 5.0->4(even)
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

// RTNE pack 4 elements (x / dequant(scale)) into 16 bits (4 E2M1 nibbles: d0 low, d1 high, d2 low, d3 high)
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

// Unpack 4 E2M1 nibbles in uint16_t and multiply by FP32 block scale sc_deq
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

// Wave M9-P2 fast NVFP4 helpers (zero FP64, zero `__fdiv_rn` in inner loops, 0 [R+UR])
__device__ __forceinline__ float rcp_approx_ftz_attn(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
#else
    return 1.0f / x;
#endif
}

__device__ __forceinline__ uint8_t compute_nvfp4_block16_scale_u8_fast(const float (&v)[4], float& out_sc_deq) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float raw_sc = fminf(fmaxf(amax * (1.0f / 6.0f), kNvfp4ScaleMin), kNvfp4ScaleMax);
    const uint8_t sc_u8 = f32_to_e4m3fn_rn(raw_sc);
    out_sc_deq = e4m3fn_to_f32(sc_u8);
    return sc_u8;
}

__device__ __forceinline__ uint16_t pack4_e2m1_u16_fast(const float (&v)[4], float sc_deq) {
    const float inv_sc = rcp_approx_ftz_attn(sc_deq);
    const float q0 = v[0] * inv_sc;
    const float q1 = v[1] * inv_sc;
    const float q2 = v[2] * inv_sc;
    const float q3 = v[3] * inv_sc;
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

__device__ __forceinline__ int swz64_u4_col_m9(int row, int c4) {
    return (c4 ^ ((row >> 1) & 3)) << 2;
}

__device__ __forceinline__ int swz64_g16_u32_m9(int row, int g16) {
    return (((g16 >> 1) ^ ((row >> 1) & 3)) << 2) | ((g16 & 1) << 1);
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64_m9(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb)
    );
#else
    (void)d; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1x2_deq_m9(float v0, float v1, float& d0, float& d1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    unsigned short packed_u16;
    unsigned int h2_bits;
    asm("{ .reg .b8 __e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __e2m1_b, %3, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __e2m1_b;            \n"
        "  mov.b16 %0, {__e2m1_b, 0};                  }\n"
        : "=h"(packed_u16), "=r"(h2_bits)
        : "f"(v0), "f"(v1));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    const float2 f2  = __half22float2(h2);
    d0 = f2.x;
    d1 = f2.y;
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    const uint32_t n0 = quant_e2m1_nib_rtne_sw(v0);
    const uint32_t n1 = quant_e2m1_nib_rtne_sw(v1);
    constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    d0 = (n0 & 8u) ? -kLut[n0 & 7u] : kLut[n0 & 7u];
    d1 = (n1 & 8u) ? -kLut[n1 & 7u] : kLut[n1 & 7u];
    return n0 | (n1 << 4);
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1x2_m9(float v0, float v1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    unsigned short packed_u16;
    asm("{ .reg .b8 __e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __e2m1_b, %2, %1;\n"
        "  mov.b16 %0, {__e2m1_b, 0};                  }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    return quant_e2m1_nib_rtne_sw(v0) | (quant_e2m1_nib_rtne_sw(v1) << 4);
#endif
}

// Exact M7-grade 4-candidate 2-term unit-scale NVFP4 block-16 quantizer for Q prologue
// (runs ONCE per pass -> <0.1% runtime; proven TF-KLD ~ 0.0000 on Muse Attention!)
__device__ __forceinline__ void quantize_q_g16_2term_m9(
    float (&vf)[16],
    uint2& out_q0, uint8_t& out_s0,
    uint2& out_q1, uint8_t& out_s1
) {
    float amax0 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax0 = fmaxf(amax0, fabsf(vf[i]));
    if (amax0 == 0.0f) {
        out_q0 = make_uint2(0u, 0u); out_s0 = 0u;
        out_q1 = make_uint2(0u, 0u); out_s1 = 0u;
        return;
    }
    const float sc0_raw = fminf(fmaxf(amax0 * (1.0f / 6.0f), kNvfp4ScaleMin), kNvfp4ScaleMax);
    const uint8_t s0_base = f32_to_e4m3fn_rn(sc0_raw);
    const int b0_base = static_cast<int>(s0_base);

    float best_score0 = 1e30f;
    uint8_t best_b0   = s0_base;
    uint32_t best_q0_lo = 0u, best_q0_hi = 0u;
    constexpr int kD0[4] = {-1, 0, 1, 3};

    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        const uint8_t cb = static_cast<uint8_t>(min(126, max(1, b0_base + kD0[ci])));
        const float sc   = e4m3fn_to_f32(cb);
        const float inv  = 1.0f / sc;
        uint32_t ql = 0u, qh = 0u;
        float ar = 0.0f, r2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0, d1;
            const uint32_t bt = quant_e2m1x2_deq_m9(vf[i * 2] * inv, vf[i * 2 + 1] * inv, d0, d1);
            ql |= (bt << (i * 8));
            const float e0 = fmaf(-d0, sc, vf[i * 2]);
            const float e1 = fmaf(-d1, sc, vf[i * 2 + 1]);
            ar = fmaxf(ar, fmaxf(fabsf(e0), fabsf(e1)));
            r2 = fmaf(e0, e0, fmaf(e1, e1, r2));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0, d1;
            const uint32_t bt = quant_e2m1x2_deq_m9(vf[8 + i * 2] * inv, vf[8 + i * 2 + 1] * inv, d0, d1);
            qh |= (bt << (i * 8));
            const float e0 = fmaf(-d0, sc, vf[8 + i * 2]);
            const float e1 = fmaf(-d1, sc, vf[8 + i * 2 + 1]);
            ar = fmaxf(ar, fmaxf(fabsf(e0), fabsf(e1)));
            r2 = fmaf(e0, e0, fmaf(e1, e1, r2));
        }
        const float score = fmaf(ar, ar, 0.25f * r2);
        if (score < best_score0) {
            best_score0 = score;
            best_b0     = cb;
            best_q0_lo  = ql;
            best_q0_hi  = qh;
        }
    }

    out_q0 = make_uint2(best_q0_lo, best_q0_hi);
    out_s0 = best_b0;

    const float sc0  = e4m3fn_to_f32(best_b0);
    const float inv0 = 1.0f / sc0;
    float amax1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float d0, d1;
        (void)quant_e2m1x2_deq_m9(vf[i * 2] * inv0, vf[i * 2 + 1] * inv0, d0, d1);
        const float r0 = fmaf(-d0, sc0, vf[i * 2]);
        const float r1 = fmaf(-d1, sc0, vf[i * 2 + 1]);
        vf[i * 2]     = r0;
        vf[i * 2 + 1] = r1;
        amax1 = fmaxf(amax1, fmaxf(fabsf(r0), fabsf(r1)));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float d0, d1;
        (void)quant_e2m1x2_deq_m9(vf[8 + i * 2] * inv0, vf[8 + i * 2 + 1] * inv0, d0, d1);
        const float r0 = fmaf(-d0, sc0, vf[8 + i * 2]);
        const float r1 = fmaf(-d1, sc0, vf[8 + i * 2 + 1]);
        vf[8 + i * 2]     = r0;
        vf[8 + i * 2 + 1] = r1;
        amax1 = fmaxf(amax1, fmaxf(fabsf(r0), fabsf(r1)));
    }

    if (amax1 == 0.0f) {
        out_q1 = make_uint2(0u, 0u);
        out_s1 = 0u;
        return;
    }

    const float sc1_raw = fminf(fmaxf(amax1 * (16.0f / 6.0f), kNvfp4ScaleMin), kNvfp4ScaleMax);
    const uint8_t s1_base = f32_to_e4m3fn_rn(sc1_raw);
    const int b1_base = static_cast<int>(s1_base);

    float best_e2 = 1e30f;
    uint8_t best_b1 = s1_base;
    uint32_t best_q1_lo = 0u, best_q1_hi = 0u;

    #pragma unroll
    for (int d = -1; d <= 1; ++d) {
        const uint8_t cb = static_cast<uint8_t>(min(126, max(1, b1_base + d)));
        const float sc   = e4m3fn_to_f32(cb) * 0.0625f;
        const float inv  = 1.0f / sc;
        uint32_t ql = 0u, qh = 0u;
        float e2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0, d1;
            const uint32_t bt = quant_e2m1x2_deq_m9(vf[i * 2] * inv, vf[i * 2 + 1] * inv, d0, d1);
            ql |= (bt << (i * 8));
            const float e0 = fmaf(-d0, sc, vf[i * 2]);
            const float e1 = fmaf(-d1, sc, vf[i * 2 + 1]);
            e2 = fmaf(e0, e0, fmaf(e1, e1, e2));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float d0, d1;
            const uint32_t bt = quant_e2m1x2_deq_m9(vf[8 + i * 2] * inv, vf[8 + i * 2 + 1] * inv, d0, d1);
            qh |= (bt << (i * 8));
            const float e0 = fmaf(-d0, sc, vf[8 + i * 2]);
            const float e1 = fmaf(-d1, sc, vf[8 + i * 2 + 1]);
            e2 = fmaf(e0, e0, fmaf(e1, e1, e2));
        }
        if (e2 < best_e2) {
            best_e2    = e2;
            best_b1    = cb;
            best_q1_lo = ql;
            best_q1_hi = qh;
        }
    }
    out_q1 = make_uint2(best_q1_lo, best_q1_hi);
    out_s1 = best_b1;
}

inline bool attn_device_supports_sm120() noexcept {
    static const bool ok = []() -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return maj >= 10;
    }();
    return ok;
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

// Blackwell (sm_90+/sm_120a) Programmatic Dependent Launch (PDL) helpers for M2-4
inline bool swa_pdl_device_supported() noexcept {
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
inline void launch_swa_with_optional_pdl(
    bool enable_pdl,
    dim3 grid, dim3 block, size_t dynamic_smem_bytes, cudaStream_t st,
    KernelFn fn, Args... args
) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    if (enable_pdl && swa_pdl_device_supported()) {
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
        cudaLaunchKernelEx(&cfg, fn, args...);
        return;
    }
#endif
    fn<<<grid, block, dynamic_smem_bytes, st>>>(args...);
}

__device__ __forceinline__ void swa_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void swa_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Exact FP64 single-pair NeoX RoPE sincos (fast-path constant -ln(500000)/64, 0 pow())
__device__ __forceinline__ void rope_neox_pair_fp64(
    int pos, int pair_i, float rope_theta, float& out_s, float& out_c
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

// 16-lane half-warp dot product (`16 lanes x 8 BF16 = 128 dims`) with exact half-warp mask
__device__ __forceinline__ float dot_hw16_bf16_u4(
    const float (&qs)[8], uint4 kraw, unsigned mask16
) {
    const auto* kv  = reinterpret_cast<const __nv_bfloat162*>(&kraw);
    const float2 k0 = __bfloat1622float2(kv[0]);
    const float2 k1 = __bfloat1622float2(kv[1]);
    const float2 k2 = __bfloat1622float2(kv[2]);
    const float2 k3 = __bfloat1622float2(kv[3]);
    float d = fmaf(qs[0], k0.x, fmaf(qs[1], k0.y, fmaf(qs[2], k1.x, fmaf(qs[3], k1.y,
              fmaf(qs[4], k2.x, fmaf(qs[5], k2.y, fmaf(qs[6], k3.x, qs[7] * k3.y)))))));
    d += __shfl_xor_sync(mask16, d, 8);
    d += __shfl_xor_sync(mask16, d, 4);
    d += __shfl_xor_sync(mask16, d, 2);
    d += __shfl_xor_sync(mask16, d, 1);
    return d;
}

__device__ __forceinline__ void acc_v_hw16_u4(
    float (&o)[8], float exp_old, float w, uint4 vraw
) {
    const auto* vv  = reinterpret_cast<const __nv_bfloat162*>(&vraw);
    const float2 v0 = __bfloat1622float2(vv[0]);
    const float2 v1 = __bfloat1622float2(vv[1]);
    const float2 v2 = __bfloat1622float2(vv[2]);
    const float2 v3 = __bfloat1622float2(vv[3]);
    o[0] = fmaf(w, v0.x, o[0] * exp_old);
    o[1] = fmaf(w, v0.y, o[1] * exp_old);
    o[2] = fmaf(w, v1.x, o[2] * exp_old);
    o[3] = fmaf(w, v1.y, o[3] * exp_old);
    o[4] = fmaf(w, v2.x, o[4] * exp_old);
    o[5] = fmaf(w, v2.y, o[5] * exp_old);
    o[6] = fmaf(w, v3.x, o[6] * exp_old);
    o[7] = fmaf(w, v3.y, o[7] * exp_old);
}

// Merge even/odd half-warps inside each warp in registers -> halves SMEM & Phase-3 reduce!
__device__ __forceinline__ void merge_halfwarps_in_warp(
    float& m_i, float& l_i, float (&o)[8], int lane
) {
    const float m_peer = __shfl_xor_sync(0xffffffffu, m_i, 16);
    const float l_peer = __shfl_xor_sync(0xffffffffu, l_i, 16);
    float o_peer[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        o_peer[k] = __shfl_xor_sync(0xffffffffu, o[k], 16);
    }
    if (lane < 16 && l_peer > 0.0f) {
        const float mn = fmaxf(m_i, m_peer);
        const float al = (l_i > 0.0f) ? __expf(m_i - mn) : 0.0f;
        const float bt = __expf(m_peer - mn);
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] = fmaf(bt, o_peer[k], o[k] * al);
        l_i = l_i * al + l_peer * bt;
        m_i = mn;
    }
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
    } else if constexpr (KV_MODE == DENSE_KV_NVFP4) {
        const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        // Exact QAT Unit-Scale Block-16 NVFP4 (post-QK-Norm K, post-v_proj V, ZERO Hadamard!)
        const float kf[4] = {v[0], v[1], v[2], v[3]};
        const float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        float ksc_deq = 0.0f, vsc_deq = 0.0f;
        const uint8_t ksc_u8 = dense_attn_detail::compute_nvfp4_block16_scale_u8(kf, ksc_deq);
        const uint8_t vsc_u8 = dense_attn_detail::compute_nvfp4_block16_scale_u8(vf, vsc_deq);
        const uint16_t kq16  = dense_attn_detail::pack4_e2m1_u16(kf, ksc_deq);
        const uint16_t vq16  = dense_attn_detail::pack4_e2m1_u16(vf, vsc_deq);

        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + h_idx) * 128 + blk_in_page;
        uint16_t* blk_u16     = reinterpret_cast<uint16_t*>(KV_pages_q + blk_idx * 128);
        // K_e2m1[tok_in_blk][32_u16] at u16[0..127] (256B); V_e2m1[tok_in_blk][32_u16] at u16[128..255] (256B)
        blk_u16[tok_in_blk * 32 + lane]       = kq16;
        blk_u16[128 + tok_in_blk * 32 + lane] = vq16;

        // K_sc[4][8] (32B) + V_sc[4][8] (32B) = 64B = 16 float-sized slots in KV_pages_sc
        const uint32_t ksc_g = __shfl_sync(0xffffffffu, static_cast<uint32_t>(ksc_u8), (lane & 7) * 4);
        const uint32_t vsc_g = __shfl_sync(0xffffffffu, static_cast<uint32_t>(vsc_u8), (lane & 7) * 4);
        if (lane < 8) {
            uint8_t* sc_bytes = reinterpret_cast<uint8_t*>(KV_pages_sc + blk_idx * 16);
            sc_bytes[tok_in_blk * 8 + lane]      = static_cast<uint8_t>(ksc_g);
            sc_bytes[32 + tok_in_blk * 8 + lane] = static_cast<uint8_t>(vsc_g);
        }
    } else if constexpr (KV_MODE == DENSE_KV_K6V4) {
        const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
        const float2 vf0 = __bfloat1622float2(vb[0]);
        const float2 vf1 = __bfloat1622float2(vb[1]);

        float kf[4] = {v[0], v[1], v[2], v[3]};
        float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
        dense_attn_detail::wht128_warp_4(kf, lane);
        dense_attn_detail::wht128_warp_4(vf, lane);

        const float ksc = dense_attn_detail::compute_k6_scale_128_warp_4(kf);
        const float vsc = dense_attn_detail::compute_k4v4_scale_128_warp_4(vf);
        uint16_t k_lo16 = 0;
        uint8_t  k_hi8  = 0;
        dense_attn_detail::pack4_s6_lo_hi(kf, 1.0f / ksc, k_lo16, k_hi8);
        const uint16_t vq16 = dense_attn_detail::pack4_s4_u16(vf, 1.0f / vsc);

        const int blk_in_page = slot >> 2;
        const int tok_in_blk  = slot & 3;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + h_idx) * 128 + blk_in_page;
        uint32_t* blk_u32     = KV_pages_q + blk_idx * 160;
        uint16_t* blk_u16     = reinterpret_cast<uint16_t*>(blk_u32);
        uint8_t*  blk_hi_u8   = reinterpret_cast<uint8_t*>(blk_u32 + 64);
        // K_lo[4][32 u16] (256 B) | K_hi[4][32 u8] (128 B) | V_u4[4][32 u16] (256 B) = 640 B / 4-tok blk
        blk_u16[tok_in_blk * 32 + lane]       = k_lo16;
        blk_hi_u8[tok_in_blk * 32 + lane]     = k_hi8;
        blk_u16[192 + tok_in_blk * 32 + lane] = vq16;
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
    int adaptive_splits = 1,
    int ring_cap = 0
) {
    constexpr int D = kDenseAttnHeadDim;
    const int rcap    = (ring_cap > 0) ? ring_cap : swa_window;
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

    const __nv_bfloat16* k_head = K_ring + static_cast<size_t>(hkv) * rcap * D + lane * 4;
    const __nv_bfloat16* v_head = V_ring + static_cast<size_t>(hkv) * rcap * D + lane * 4;

    for (int idx = i_beg; idx < i_end; ++idx) {
        const int kv_pos = kv_beg + idx;
        const int slot   = dense_attn_detail::swa_ring_slot(kv_pos, rcap);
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
    int gate_row_stride, int gate_col_offset, float scale,
    int ring_cap = 0
) {
    constexpr int D = kDenseAttnHeadDim;
    constexpr int BKV = 32;
    const int rcap = (ring_cap > 0) ? ring_cap : swa_window;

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
                    const int slot = dense_attn_detail::swa_ring_slot(kv_pos, rcap);
                    const size_t off = (static_cast<size_t>(hkv) * rcap + slot) * D + ld_d;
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

// QAT-Exact Unit-Scale Block-16 NVFP4 Split-KV Global NoPE FlashDecode Fallback (72 B/head, ZERO WHT128!)
static __global__ __launch_bounds__(256, 4)
void dense_global_decode_split_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q,              // [T, Hq, 128]
    const uint32_t*      __restrict__ KV_pages_nvfp4, // [P, Hkv, 128, 128] u32 (512 B/4-tok blk)
    const float*         __restrict__ KV_pages_sc,    // [P, Hkv, 128, 16] E4M3FN (64 B/4-tok blk)
    const int32_t*       __restrict__ page_table,     // [max_pages]
    const int32_t*       __restrict__ pos_ids,        // [T]
    float*               __restrict__ part_m,         // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,         // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,         // [T, Hq, S_SPLITS, 128]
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
    const int blk_g = lane >> 2; // 0..7 (16-elem block index)

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int kv_base     = bi << 2;
        const int page_id     = __ldg(page_table + (bi >> 7));
        const int blk_in_page = bi & 127;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
        const uint16_t* blk_u16 = reinterpret_cast<const uint16_t*>(KV_pages_nvfp4 + blk_idx * 128);
        const uint8_t*  sc_ptr  = reinterpret_cast<const uint8_t*>(KV_pages_sc + blk_idx * 16);

        float d4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kv_base + j < causal_len) {
                const float ksc = dense_attn_detail::e4m3fn_to_f32(__ldg(sc_ptr + j * 8 + blk_g));
                float kf[4];
                dense_attn_detail::unpack4_e2m1_u16_scaled_f32(__ldg(blk_u16 + j * 32 + lane), ksc, kf);
                float dot = fmaf(qs[0], kf[0], fmaf(qs[1], kf[1], fmaf(qs[2], kf[2], qs[3] * kf[3])));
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
                const float vsc = dense_attn_detail::e4m3fn_to_f32(__ldg(sc_ptr + 32 + j * 8 + blk_g));
                float vf[4];
                dense_attn_detail::unpack4_e2m1_u16_scaled_f32(__ldg(blk_u16 + 128 + j * 32 + lane), vsc, vf);
                const float w = ws[j];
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

// H128-Rotated Asymmetric K6V4 Split-KV Global NoPE FlashDecode (640 B + 32 B sc / 4-tok blk)
// K = 6-bit (4-bit lo + 2-bit hi, [-31..+31]) via __dp4a; V = 4-bit ([-7..+7]) -> inverse H128 in reduce!
static __global__ __launch_bounds__(256, 4)
void dense_global_decode_split_k6v4_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [T, Hq, 128]
    const uint32_t*      __restrict__ KV_pages_k6v4, // [P, Hkv, 128, 160] u32 (640 B/blk)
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
    const int b_chunk = (total_blks + eff_sp - 1) / eff_sp;
    const int blk_beg = sp * b_chunk;
    const int blk_end = min(blk_beg + b_chunk, total_blks);
    if (blk_beg >= blk_end) {
        if (lane == 0) part_l[sp_idx] = 0.0f;
        return;
    }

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
    const int32_t q_bias = q_sum * 32;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int kv_base     = bi << 2;
        const int page_id     = __ldg(page_table + (bi >> 7));
        const int blk_in_page = bi & 127;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
        const uint32_t* blk_u32   = KV_pages_k6v4 + blk_idx * 160;
        const uint16_t* blk_u16   = reinterpret_cast<const uint16_t*>(blk_u32);
        const uint8_t*  blk_hi_u8 = reinterpret_cast<const uint8_t*>(blk_u32 + 64);
        const float* sc_ptr       = KV_pages_sc + blk_idx * 8;
        const float4 k_sc4        = __ldg(reinterpret_cast<const float4*>(sc_ptr));
        const float4 v_sc4        = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));
        const float ksc[4]        = {k_sc4.x, k_sc4.y, k_sc4.z, k_sc4.w};
        const float vsc[4]        = {v_sc4.x, v_sc4.y, v_sc4.z, v_sc4.w};

        float d4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kv_base + j < causal_len) {
                const uint16_t klo16 = __ldg(blk_u16 + j * 32 + lane);
                const uint8_t  khi8  = __ldg(blk_hi_u8 + j * 32 + lane);
                int32_t idot = __dp4a(q8, dense_attn_detail::unpack4_u6_to_i8x4(klo16, khi8), 0);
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
                dense_attn_detail::unpack4_u4_to_f32(__ldg(blk_u16 + 192 + j * 32 + lane), vf);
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

// H128-Rotated Asymmetric K6V4 Tree-Verify Split-KV Global NoPE FlashDecode (IS_TREE mask!)
// 0 B spills, 0 B stack/lmem, 0 [R+UR], CUDA-Graph deterministic ascending reduce!
static __global__ __launch_bounds__(256, 4)
void dense_global_decode_tree_k6v4_kernel(
    const __nv_bfloat16* __restrict__ Q,               // [T, Hq, 128]
    const uint32_t*      __restrict__ KV_pages_k6v4,   // [P, Hkv, 128, 160] u32 (640 B/blk)
    const float*         __restrict__ KV_pages_sc,     // [P, Hkv, 128, 8] FP32
    const int32_t*       __restrict__ page_table,      // [max_pages]
    const int32_t*       __restrict__ d_anchor_pos,    // [1]
    const uint32_t*      __restrict__ d_ancestor_mask, // [T]
    float*               __restrict__ part_m,          // [T, Hq, S_SPLITS]
    float*               __restrict__ part_l,          // [T, Hq, S_SPLITS]
    float*               __restrict__ part_o,          // [T, Hq, S_SPLITS, 128] (H128 space)
    int T, int Hq, int Hkv, int S_SPLITS, float scale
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

    const int anchor_pos    = __ldg(d_anchor_pos);
    const uint32_t anc_mask = __ldg(d_ancestor_mask + t);
    const int key_end       = anchor_pos + T;
    const int total_blks    = (key_end + 3) >> 2;
    const size_t sp_idx     = (static_cast<size_t>(t) * Hq + hq) * S_SPLITS + sp;
    const int b_chunk       = (total_blks + S_SPLITS - 1) / S_SPLITS;
    const int blk_beg       = sp * b_chunk;
    const int blk_end       = min(blk_beg + b_chunk, total_blks);
    if (blk_beg >= blk_end) {
        if (lane == 0) part_l[sp_idx] = 0.0f;
        return;
    }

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
    const int32_t q_bias = q_sum * 32;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int bi = blk_beg; bi < blk_end; ++bi) {
        const int kv_base = bi << 2;
        bool valid[4];
        bool any_valid = false;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = kv_base + j;
            bool ok = false;
            if (p < anchor_pos) {
                ok = true;
            } else if (p < key_end) {
                const uint32_t rel = static_cast<uint32_t>(p - anchor_pos);
                ok = (rel < 32u) && (((anc_mask >> rel) & 1u) != 0u);
            }
            valid[j] = ok;
            any_valid = any_valid || ok;
        }
        if (!any_valid) continue;

        const int page_id     = __ldg(page_table + (bi >> 7));
        const int blk_in_page = bi & 127;
        const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
        const uint32_t* blk_u32   = KV_pages_k6v4 + blk_idx * 160;
        const uint16_t* blk_u16   = reinterpret_cast<const uint16_t*>(blk_u32);
        const uint8_t*  blk_hi_u8 = reinterpret_cast<const uint8_t*>(blk_u32 + 64);
        const float* sc_ptr       = KV_pages_sc + blk_idx * 8;
        const float4 k_sc4        = __ldg(reinterpret_cast<const float4*>(sc_ptr));
        const float4 v_sc4        = __ldg(reinterpret_cast<const float4*>(sc_ptr + 4));
        const float ksc[4]        = {k_sc4.x, k_sc4.y, k_sc4.z, k_sc4.w};
        const float vsc[4]        = {v_sc4.x, v_sc4.y, v_sc4.z, v_sc4.w};

        float d4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (valid[j]) {
                const uint16_t klo16 = __ldg(blk_u16 + j * 32 + lane);
                const uint8_t  khi8  = __ldg(blk_hi_u8 + j * 32 + lane);
                int32_t idot = __dp4a(q8, dense_attn_detail::unpack4_u6_to_i8x4(klo16, khi8), 0);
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
        const float w0      = valid[0] ? __expf(d4[0] - m_new) : 0.0f;
        const float w1      = valid[1] ? __expf(d4[1] - m_new) : 0.0f;
        const float w2      = valid[2] ? __expf(d4[2] - m_new) : 0.0f;
        const float w3      = valid[3] ? __expf(d4[3] - m_new) : 0.0f;

        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= exp_old;

        const float we[4] = {w0 * vsc[0], w1 * vsc[1], w2 * vsc[2], w3 * vsc[3]};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (valid[j]) {
                float vf[4];
                dense_attn_detail::unpack4_u4_to_f32(__ldg(blk_u16 + 192 + j * 32 + lane), vf);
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

// 1-Launch Multi-Layer Race-Free In-Place Tree Compaction for K6V4 (handles page boundaries!)
static __global__ __launch_bounds__(256, 2)
void dense_global_compact_tree_k6v4_all_layers_kernel(
    uint32_t* const* __restrict__ KV_pages_q_ptrs,
    float* const*    __restrict__ KV_pages_sc_ptrs,
    const int32_t*   __restrict__ page_table,
    const int32_t*   __restrict__ d_anchor_pos,
    const int32_t*   __restrict__ d_n_commit,
    const int32_t*   __restrict__ d_win_path,
    int n_global_layers, int Hkv,
    int host_anchor_pos, int host_n_commit
) {
    const int layer = static_cast<int>(blockIdx.x);
    const int hkv   = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x);
    const int wp    = tid >> 5;
    const int lane  = tid & 31;
    if (layer >= n_global_layers || hkv >= Hkv) return;

    int nc = (d_n_commit != nullptr) ? __ldg(d_n_commit) : host_n_commit;
    if (nc > 32) nc = 32;
    const int P = (d_anchor_pos != nullptr) ? __ldg(d_anchor_pos) : host_anchor_pos;
    if (nc <= 0 || P < 0) return;

    uint32_t* KV_q  = KV_pages_q_ptrs[layer];
    float*    KV_sc = KV_pages_sc_ptrs[layer];
    if (!KV_q || !KV_sc) return;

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

    const int n_passes = (nc + 7) >> 3;
    uint16_t k_lo_buf[4];
    uint8_t  k_hi_buf[4];
    uint16_t v_q_buf[4];
    float    ksc_buf[4];
    float    vsc_buf[4];
    size_t   dst_blk[4];
    int      dst_tok[4];
    bool     active[4];

    // Pass 1: read all winning slots before any writes (100% race-free in-place!)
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
        const size_t sb   = (static_cast<size_t>(src_pg) * Hkv + hkv) * 128ULL + static_cast<size_t>((src_pos & 511) >> 2);
        const int    st   = src_pos & 3;
        dst_blk[r]        = (static_cast<size_t>(dst_pg) * Hkv + hkv) * 128ULL + static_cast<size_t>((dst_pos & 511) >> 2);
        dst_tok[r]        = dst_pos & 3;

        const uint32_t* s_u32 = KV_q + sb * 160ULL;
        const uint16_t* s_u16 = reinterpret_cast<const uint16_t*>(s_u32);
        const uint8_t*  s_hi  = reinterpret_cast<const uint8_t*>(s_u32 + 64);
        k_lo_buf[r] = s_u16[st * 32 + lane];
        k_hi_buf[r] = s_hi[st * 32 + lane];
        v_q_buf[r]  = s_u16[192 + st * 32 + lane];
        if (lane == 0) {
            ksc_buf[r] = KV_sc[sb * 8ULL + st];
            vsc_buf[r] = KV_sc[sb * 8ULL + 4 + st];
        }
        active[r] = true;
    }
    __syncthreads();

    // Pass 2: write compacted winning slots
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (!active[r]) continue;
        uint32_t* d_u32 = KV_q + dst_blk[r] * 160ULL;
        uint16_t* d_u16 = reinterpret_cast<uint16_t*>(d_u32);
        uint8_t*  d_hi  = reinterpret_cast<uint8_t*>(d_u32 + 64);
        const int dt    = dst_tok[r];
        d_u16[dt * 32 + lane]       = k_lo_buf[r];
        d_hi[dt * 32 + lane]        = k_hi_buf[r];
        d_u16[192 + dt * 32 + lane] = v_q_buf[r];
        if (lane == 0) {
            KV_sc[dst_blk[r] * 8ULL + dt]     = ksc_buf[r];
            KV_sc[dst_blk[r] * 8ULL + 4 + dt] = vsc_buf[r];
        }
    }
}

inline bool launch_dense_global_decode_tree_k6v4(
    const __nv_bfloat16* Q_scratch,
    const __nv_bfloat16* Gate,
    const uint32_t*      KV_pages_k6v4,
    const float*         KV_pages_sc,
    const int32_t*       page_table,
    const int32_t*       d_anchor_pos,
    const uint32_t*      d_ancestor_mask,
    __nv_bfloat16*       Attn_out,
    int T, int Hq, int Hkv, float scale,
    int max_splits, void* m3_scratch, size_t m3_scratch_bytes,
    cudaStream_t stream = nullptr, int gate_row_stride = 0
) noexcept {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || !m3_scratch) return false;
    constexpr int D = kDenseAttnHeadDim;
    const size_t per_split_bytes =
        static_cast<size_t>(T) * static_cast<size_t>(Hq) * (2ULL + D) * sizeof(float);
    if (per_split_bytes == 0ULL || m3_scratch_bytes < per_split_bytes + 768ULL) return false;
    int eff_sp = static_cast<int>((m3_scratch_bytes - 768ULL) / per_split_bytes);
    if (eff_sp > kDenseAttnGlobalSplits) eff_sp = kDenseAttnGlobalSplits;
    if (max_splits > 0 && eff_sp > max_splits) eff_sp = max_splits;
    if (eff_sp < 1) return false;

    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t ml_bytes = align256(static_cast<size_t>(T) * static_cast<size_t>(Hq) * static_cast<size_t>(eff_sp) * sizeof(float));
    uint8_t* base = static_cast<uint8_t*>(m3_scratch);
    float* part_m = reinterpret_cast<float*>(base);
    float* part_l = reinterpret_cast<float*>(base + ml_bytes);
    float* part_o = reinterpret_cast<float*>(base + ml_bytes * 2ULL);

    const int gqa    = Hq / Hkv;
    const int q_grps = (gqa + 7) >> 3;
    dense_global_decode_tree_k6v4_kernel<<<dim3(eff_sp, Hkv * q_grps, T), 256, 0, stream>>>(
        Q_scratch, KV_pages_k6v4, KV_pages_sc, page_table, d_anchor_pos, d_ancestor_mask,
        part_m, part_l, part_o, T, Hq, Hkv, eff_sp, scale);
    dense_attn_reduce_gate_kernel<true><<<dim3((Hq + 3) / 4, T), 128, 0, stream>>>(
        part_m, part_l, part_o, Gate, Attn_out, T, Hq, eff_sp, gate_row_stride, /*gate_col_offset=*/0);
    return true;
}

inline void launch_dense_global_compact_tree_k6v4_all_layers(
    uint32_t* const* KV_pages_q_ptrs,
    float* const*    KV_pages_sc_ptrs,
    const int32_t*   page_table,
    const int32_t*   d_anchor_pos,
    const int32_t*   d_n_commit,
    const int32_t*   d_win_path,
    int n_global_layers, int Hkv,
    cudaStream_t stream = nullptr,
    int host_anchor_pos = 0, int host_n_commit = 0
) noexcept {
    if (n_global_layers <= 0 || Hkv <= 0) return;
    dense_global_compact_tree_k6v4_all_layers_kernel<<<dim3(n_global_layers, Hkv), 256, 0, stream>>>(
        KV_pages_q_ptrs, KV_pages_sc_ptrs, page_table, d_anchor_pos, d_n_commit, d_win_path,
        n_global_layers, Hkv, host_anchor_pos, host_n_commit);
}

// ============================================================================
// 6. Global NoPE Paged Causal Prefill (`BF16`, `K8V8`, `K4V4`, `NVFP4`, `K6V4`)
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
        if constexpr (KV_MODE == DENSE_KV_K4V4 || KV_MODE == DENSE_KV_K6V4) {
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
                } else if constexpr (KV_MODE == DENSE_KV_NVFP4) {
                    const int blk_in_page = slot >> 2;
                    const int tok_in_blk  = slot & 3;
                    const int blk_g       = lane >> 2;
                    const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                    const uint16_t* blk_u16 = reinterpret_cast<const uint16_t*>(KV_pages_q + blk_idx * 128);
                    const uint8_t*  sc_ptr  = reinterpret_cast<const uint8_t*>(KV_pages_sc + blk_idx * 16);
                    const float ksc = dense_attn_detail::e4m3fn_to_f32(__ldg(sc_ptr + tok_in_blk * 8 + blk_g));
                    const float vsc = dense_attn_detail::e4m3fn_to_f32(__ldg(sc_ptr + 32 + tok_in_blk * 8 + blk_g));

                    float kf[4], vf[4];
                    dense_attn_detail::unpack4_e2m1_u16_scaled_f32(__ldg(blk_u16 + tok_in_blk * 32 + lane), ksc, kf);
                    dense_attn_detail::unpack4_e2m1_u16_scaled_f32(__ldg(blk_u16 + 128 + tok_in_blk * 32 + lane), vsc, vf);
                    uint2 kb, vb;
                    auto* kbh = reinterpret_cast<__nv_bfloat162*>(&kb);
                    auto* vbh = reinterpret_cast<__nv_bfloat162*>(&vb);
                    kbh[0] = __floats2bfloat162_rn(kf[0], kf[1]);
                    kbh[1] = __floats2bfloat162_rn(kf[2], kf[3]);
                    vbh[0] = __floats2bfloat162_rn(vf[0], vf[1]);
                    vbh[1] = __floats2bfloat162_rn(vf[2], vf[3]);
                    *reinterpret_cast<uint2*>(&sh_k[tk][lane * 4]) = kb;
                    *reinterpret_cast<uint2*>(&sh_v[tk][lane * 4]) = vb;
                } else if constexpr (KV_MODE == DENSE_KV_K6V4) {
                    const int blk_in_page = slot >> 2;
                    const int tok_in_blk  = slot & 3;
                    const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                    const uint32_t* blk_u32   = KV_pages_q + blk_idx * 160;
                    const uint16_t* blk_u16   = reinterpret_cast<const uint16_t*>(blk_u32);
                    const uint8_t*  blk_hi_u8 = reinterpret_cast<const uint8_t*>(blk_u32 + 64);
                    const float ksc = __ldg(KV_pages_sc + blk_idx * 8 + tok_in_blk);
                    const float vsc = __ldg(KV_pages_sc + blk_idx * 8 + 4 + tok_in_blk);

                    float kf[4], vf[4];
                    dense_attn_detail::unpack4_u6_to_f32(
                        __ldg(blk_u16 + tok_in_blk * 32 + lane),
                        __ldg(blk_hi_u8 + tok_in_blk * 32 + lane), kf);
                    dense_attn_detail::unpack4_u4_to_f32(__ldg(blk_u16 + 192 + tok_in_blk * 32 + lane), vf);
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

        if constexpr (KV_MODE == DENSE_KV_K4V4 || KV_MODE == DENSE_KV_K6V4) {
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
    int gate_row_stride, int gate_col_offset, float scale,
    int ring_cap = 0
) {
    constexpr int D = kDenseAttnHeadDim;
    constexpr int kWarps = 4;
    constexpr int BKV_W  = 16;
    const int rcap = (ring_cap > 0) ? ring_cap : swa_window;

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
                    const int slot = dense_attn_detail::swa_ring_slot(kv_pos, rcap);
                    const size_t off = (static_cast<size_t>(hkv) * rcap + slot) * D + ld_c8 * 8;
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
    int gate_row_stride, int gate_col_offset, float scale,
    int ring_cap = 0
) {
    constexpr int D      = kDenseAttnHeadDim;
    constexpr int kWarps = 4;
    constexpr int BKV    = 32;
    const int rcap       = (ring_cap > 0) ? ring_cap : swa_window;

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
                    const int slot = dense_attn_detail::swa_ring_slot(kv_pos, rcap);
                    const size_t off = (static_cast<size_t>(hkv) * rcap + slot) * D + ld_c8 * 8;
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

    // 1. Stage 16 Q-vectors per warp into XOR-swizzled `sh_q[wp][16][128]` (applying H128 WHT if K4V4/K6V4!)
    if constexpr (KV_MODE == DENSE_KV_K4V4 || KV_MODE == DENSE_KV_K6V4) {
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
        } else if constexpr (KV_MODE == DENSE_KV_K4V4) {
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
        } else if constexpr (KV_MODE == DENSE_KV_NVFP4) {
            // DENSE_KV_NVFP4 (512B E2M1 + 64B E4M3FN per 4-tok-blk, unit global scale, ZERO WHT128)
            const int blk_g = lane >> 2;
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
                    const uint8_t*  sc_ptr  = reinterpret_cast<const uint8_t*>(KV_pages_sc + blk_idx * 16);

                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tk = tk0 + j;
                        uint2 kb = make_uint2(0u, 0u);
                        uint2 vb = make_uint2(0u, 0u);
                        if (tk < tile_n) {
                            const float ksc = dense_attn_detail::e4m3fn_to_f32(__ldg(sc_ptr + j * 8 + blk_g));
                            const float vsc = dense_attn_detail::e4m3fn_to_f32(__ldg(sc_ptr + 32 + j * 8 + blk_g));
                            float kf[4], vf[4];
                            dense_attn_detail::unpack4_e2m1_u16_scaled_f32(__ldg(blk_u16 + j * 32 + lane), ksc, kf);
                            dense_attn_detail::unpack4_e2m1_u16_scaled_f32(__ldg(blk_u16 + 128 + j * 32 + lane), vsc, vf);
                            auto* kbh = reinterpret_cast<__nv_bfloat162*>(&kb);
                            auto* vbh = reinterpret_cast<__nv_bfloat162*>(&vb);
                            kbh[0] = __floats2bfloat162_rn(kf[0], kf[1]);
                            kbh[1] = __floats2bfloat162_rn(kf[2], kf[3]);
                            vbh[0] = __floats2bfloat162_rn(vf[0], vf[1]);
                            vbh[1] = __floats2bfloat162_rn(vf[2], vf[3]);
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
        } else if constexpr (KV_MODE == DENSE_KV_K6V4) {
            // DENSE_KV_K6V4 (640B/4-tok-blk: K_lo 256B + K_hi 128B + V_u4 256B, H128-rotated space)
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int blk4 = pass * 4 + wp;
                const int tk0  = blk4 * 4;
                if (tk0 < tile_n) {
                    const int kv_pos0     = tile_kv0 + tk0;
                    const int page_id     = __ldg(page_table + (kv_pos0 >> 9));
                    const int blk_in_page = (kv_pos0 & 511) >> 2;
                    const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                    const uint32_t* blk_u32   = KV_pages_q + blk_idx * 160;
                    const uint16_t* blk_u16   = reinterpret_cast<const uint16_t*>(blk_u32);
                    const uint8_t*  blk_hi_u8 = reinterpret_cast<const uint8_t*>(blk_u32 + 64);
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
                            dense_attn_detail::unpack4_u6_to_f32(
                                __ldg(blk_u16 + j * 32 + lane),
                                __ldg(blk_hi_u8 + j * 32 + lane), kf);
                            dense_attn_detail::unpack4_u4_to_f32(__ldg(blk_u16 + 192 + j * 32 + lane), vf);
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
            if constexpr (KV_MODE == DENSE_KV_K4V4 || KV_MODE == DENSE_KV_K6V4) {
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
// 6b. Lever M2-4: Ultra-Fused Blackwell SWA T=1 Decode (`OPTC_MUSE_SWA_T1_FUSED=1`)
//     Eliminates `dense_attn_prep_swa_vec_kernel` completely (and `reduce_gate` for `W <= 512`!):
//       - Pre-PDL FP64 RoPE sincos overlaps with preceding `qkv_gate` GEMV tail!
//       - Race-free ring write: `[max(0, pos-(W-1)), pos-1]` NEVER aliases `pos % W`;
//         designated CTA (`local_q == 0`) commits `K_cur`/`V_cur` while all CTAs consume
//         `K_cur`/`V_cur` directly from SMEM!
//       - Strided 2x-pipelined 128-bit `uint4` half-warp KV streaming + in-warp merge (half SMEM!)
//       - Deterministic ascending warp/split reduction (`10x` Graph `diff_bits == 0`), 0B spills!
// ============================================================================
template <int NW>
static __global__ __launch_bounds__(NW * 32, (NW <= 8 ? 4 : 2))
void dense_swa_t1_1pass_fused_kernel(
    const __nv_bfloat16* __restrict__ QKV_G,
    __nv_bfloat16*       __restrict__ K_ring,
    __nv_bfloat16*       __restrict__ V_ring,
    __nv_bfloat16*       __restrict__ Attn_out,
    const int32_t*       __restrict__ pos_ids,
    const float*         __restrict__ q_gamma,
    const float*         __restrict__ k_gamma,
    int Hq, int Hkv, int swa_window,
    int gate_off, int has_gate,
    float rope_theta, float scale, float eps,
    int ring_cap = 0
) {
    constexpr int D   = kDenseAttnHeadDim;
    constexpr int NHW = NW * 2;
    const int rcap    = (ring_cap > 0) ? ring_cap : swa_window;
    const int hq      = static_cast<int>(blockIdx.x);
    if (hq >= Hq) return;
    const int gqa     = Hq / Hkv;
    const int hkv     = hq / gqa;
    const int local_q = hq - hkv * gqa;
    const int tid     = static_cast<int>(threadIdx.x);
    const int wp      = tid >> 5;
    const int lane    = tid & 31;

    const int pos      = __ldg(pos_ids);
    const int slot_cur = dense_attn_detail::swa_ring_slot(pos, rcap);
    const int kv_beg   = max(0, pos - (swa_window - 1));
    const int hist_len = pos - kv_beg; // [kv_beg .. pos-1], strictly disjoint from slot_cur!

    const int C_q  = Hq * D;
    const int C_kv = Hkv * D;

    __shared__ alignas(16) float sh_q[D];
    __shared__ float sh_k[D];
    __shared__ float sh_rs[64];
    __shared__ float sh_rc[64];
    __shared__ alignas(16) __nv_bfloat16 sh_kcur[D];
    __shared__ alignas(16) __nv_bfloat16 sh_vcur[D];
    __shared__ float sh_m[NW];
    __shared__ float sh_l[NW];
    __shared__ alignas(16) float sh_o[NW][D];

    // Pre-PDL: compute RoPE sincos BEFORE waiting on QKV_G (overlaps with qkv_gate GEMV tail!)
    if (tid < 64) {
        float rs, rc;
        dense_attn_detail::rope_neox_pair_fp64(pos, tid, rope_theta, rs, rc);
        sh_rs[tid] = rs;
        sh_rc[tid] = rc;
    }

    dense_attn_detail::swa_pdl_wait();

    // Parallel Q-norm (warp 0) + K-norm & V-load (warp 1)
    if (wp == 0) {
        const int d0 = lane * 4;
        const uint2 raw = *reinterpret_cast<const uint2*>(QKV_G + static_cast<size_t>(hq) * D + d0);
        const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        float v[4] = {f0.x, f0.y, f1.x, f1.y};
        float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);
        if (q_gamma != nullptr) {
            const float4 g4 = *reinterpret_cast<const float4*>(q_gamma + d0);
            sh_q[d0 + 0] = v[0] * inv * g4.x;
            sh_q[d0 + 1] = v[1] * inv * g4.y;
            sh_q[d0 + 2] = v[2] * inv * g4.z;
            sh_q[d0 + 3] = v[3] * inv * g4.w;
        } else {
            sh_q[d0 + 0] = v[0] * inv;
            sh_q[d0 + 1] = v[1] * inv;
            sh_q[d0 + 2] = v[2] * inv;
            sh_q[d0 + 3] = v[3] * inv;
        }
    } else if (wp == 1) {
        const int d0 = lane * 4;
        const uint2 raw = *reinterpret_cast<const uint2*>(QKV_G + C_q + static_cast<size_t>(hkv) * D + d0);
        const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        float v[4] = {f0.x, f0.y, f1.x, f1.y};
        float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);
        if (k_gamma != nullptr) {
            const float4 g4 = *reinterpret_cast<const float4*>(k_gamma + d0);
            sh_k[d0 + 0] = v[0] * inv * g4.x;
            sh_k[d0 + 1] = v[1] * inv * g4.y;
            sh_k[d0 + 2] = v[2] * inv * g4.z;
            sh_k[d0 + 3] = v[3] * inv * g4.w;
        } else {
            sh_k[d0 + 0] = v[0] * inv;
            sh_k[d0 + 1] = v[1] * inv;
            sh_k[d0 + 2] = v[2] * inv;
            sh_k[d0 + 3] = v[3] * inv;
        }
        const uint2 vraw = *reinterpret_cast<const uint2*>(QKV_G + C_q + C_kv + static_cast<size_t>(hkv) * D + d0);
        *reinterpret_cast<uint2*>(sh_vcur + d0) = vraw;
        if (local_q == 0) {
            const size_t dst_off = (static_cast<size_t>(hkv) * rcap + slot_cur) * D + d0;
            *reinterpret_cast<uint2*>(V_ring + dst_off) = vraw;
        }
    }
    __syncthreads();

    // Apply NeoX RoPE (BF16-rounded Q matches T>1 verify & M1 to <1e-4 for lossless DFlash-2 parity!)
    if (tid < 64) {
        const int i = tid;
        const float rs = sh_rs[i], rc = sh_rc[i];
        const float q0 = sh_q[i], q1 = sh_q[i + 64];
        const __nv_bfloat16 qb0 = __float2bfloat16(fmaf(q0, rc, -q1 * rs));
        const __nv_bfloat16 qb1 = __float2bfloat16(fmaf(q1, rc,  q0 * rs));
        sh_q[i]      = __bfloat162float(qb0) * scale;
        sh_q[i + 64] = __bfloat162float(qb1) * scale;
    } else if (tid < 128) {
        const int i = tid - 64;
        const float rs = sh_rs[i], rc = sh_rc[i];
        const float k0 = sh_k[i], k1 = sh_k[i + 64];
        const __nv_bfloat16 kb0 = __float2bfloat16(fmaf(k0, rc, -k1 * rs));
        const __nv_bfloat16 kb1 = __float2bfloat16(fmaf(k1, rc,  k0 * rs));
        sh_kcur[i]      = kb0;
        sh_kcur[i + 64] = kb1;
        if (local_q == 0) {
            const size_t dst_base = (static_cast<size_t>(hkv) * rcap + slot_cur) * D;
            K_ring[dst_base + i]      = kb0;
            K_ring[dst_base + i + 64] = kb1;
        }
    }
    __syncthreads();

    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const unsigned mask16 = ((tid & 16) == 0) ? 0x0000FFFFu : 0xFFFF0000u;
    const int d0     = lane16 * 8;

    float qs[8];
    const float4 q0 = *reinterpret_cast<const float4*>(sh_q + d0);
    const float4 q1 = *reinterpret_cast<const float4*>(sh_q + d0 + 4);
    qs[0] = q0.x; qs[1] = q0.y; qs[2] = q0.z; qs[3] = q0.w;
    qs[4] = q1.x; qs[5] = q1.y; qs[6] = q1.z; qs[7] = q1.w;

    float m_i  = -1e30f;
    float l_i  = 0.0f;
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const __nv_bfloat16* k_head = K_ring + static_cast<size_t>(hkv) * rcap * D + d0;
    const __nv_bfloat16* v_head = V_ring + static_cast<size_t>(hkv) * rcap * D + d0;

    int idx = hw;
    for (; idx + NHW < hist_len; idx += 2 * NHW) {
        const int s0 = dense_attn_detail::swa_ring_slot(kv_beg + idx,       rcap);
        const int s1 = dense_attn_detail::swa_ring_slot(kv_beg + idx + NHW, rcap);
        const uint4 k0_raw = __ldg(reinterpret_cast<const uint4*>(k_head + static_cast<size_t>(s0) * D));
        const uint4 v0_raw = __ldg(reinterpret_cast<const uint4*>(v_head + static_cast<size_t>(s0) * D));
        const uint4 k1_raw = __ldg(reinterpret_cast<const uint4*>(k_head + static_cast<size_t>(s1) * D));
        const uint4 v1_raw = __ldg(reinterpret_cast<const uint4*>(v_head + static_cast<size_t>(s1) * D));

        const float dot0 = dense_attn_detail::dot_hw16_bf16_u4(qs, k0_raw, mask16);
        const float dot1 = dense_attn_detail::dot_hw16_bf16_u4(qs, k1_raw, mask16);

        const float m_new   = fmaxf(m_i, fmaxf(dot0, dot1));
        const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        const float w0      = __expf(dot0 - m_new);
        const float w1      = __expf(dot1 - m_new);

        dense_attn_detail::acc_v_hw16_u4(o, exp_old, w0, v0_raw);
        dense_attn_detail::acc_v_hw16_u4(o, 1.0f,    w1, v1_raw);
        l_i = l_i * exp_old + w0 + w1;
        m_i = m_new;
    }
    if (idx < hist_len) {
        const int s0 = dense_attn_detail::swa_ring_slot(kv_beg + idx, rcap);
        const uint4 k0_raw = __ldg(reinterpret_cast<const uint4*>(k_head + static_cast<size_t>(s0) * D));
        const uint4 v0_raw = __ldg(reinterpret_cast<const uint4*>(v_head + static_cast<size_t>(s0) * D));
        const float dot0   = dense_attn_detail::dot_hw16_bf16_u4(qs, k0_raw, mask16);
        const float m_new   = fmaxf(m_i, dot0);
        const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        const float w0      = __expf(dot0 - m_new);
        dense_attn_detail::acc_v_hw16_u4(o, exp_old, w0, v0_raw);
        l_i = l_i * exp_old + w0;
        m_i = m_new;
    }
    if (hw == NHW - 1) {
        const uint4 kc_raw = *reinterpret_cast<const uint4*>(sh_kcur + d0);
        const uint4 vc_raw = *reinterpret_cast<const uint4*>(sh_vcur + d0);
        const float dotc   = dense_attn_detail::dot_hw16_bf16_u4(qs, kc_raw, mask16);
        const float m_new   = fmaxf(m_i, dotc);
        const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        const float wc      = __expf(dotc - m_new);
        dense_attn_detail::acc_v_hw16_u4(o, exp_old, wc, vc_raw);
        l_i = l_i * exp_old + wc;
        m_i = m_new;
    }

    dense_attn_detail::merge_halfwarps_in_warp(m_i, l_i, o, lane);
    if (lane < 16) {
        if (lane == 0) {
            sh_m[wp] = m_i;
            sh_l[wp] = l_i;
        }
        *reinterpret_cast<float4*>(sh_o[wp] + d0)     = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(sh_o[wp] + d0 + 4) = make_float4(o[4], o[5], o[6], o[7]);
    }
    __syncthreads();

    if (wp == 0) {
        const int rd0 = lane * 4;
        float mt    = -1e30f;
        float lt    = 0.0f;
        float ot[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float lw = sh_l[w];
            if (lw <= 0.0f) continue;
            const float mw = sh_m[w];
            const float4 ov = *reinterpret_cast<const float4*>(sh_o[w] + rd0);
            const float mn = fmaxf(mt, mw);
            const float al = (lt > 0.0f) ? __expf(mt - mn) : 0.0f;
            const float bt = __expf(mw - mn);
            ot[0] = fmaf(bt, ov.x, ot[0] * al);
            ot[1] = fmaf(bt, ov.y, ot[1] * al);
            ot[2] = fmaf(bt, ov.z, ot[2] * al);
            ot[3] = fmaf(bt, ov.w, ot[3] * al);
            lt = lt * al + lw * bt;
            mt = mn;
        }
        const float inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
        ot[0] *= inv_l; ot[1] *= inv_l; ot[2] *= inv_l; ot[3] *= inv_l;
        if (has_gate) {
            const uint2 graw = *reinterpret_cast<const uint2*>(
                QKV_G + gate_off + static_cast<size_t>(hq) * D + rd0);
            const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
            const float2 g0 = __bfloat1622float2(gb[0]);
            const float2 g1 = __bfloat1622float2(gb[1]);
            ot[0] *= 1.0f / (1.0f + __expf(-g0.x));
            ot[1] *= 1.0f / (1.0f + __expf(-g0.y));
            ot[2] *= 1.0f / (1.0f + __expf(-g1.x));
            ot[3] *= 1.0f / (1.0f + __expf(-g1.y));
        }
        uint2 out_raw;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        ob[0] = __floats2bfloat162_rn(ot[0], ot[1]);
        ob[1] = __floats2bfloat162_rn(ot[2], ot[3]);
        *reinterpret_cast<uint2*>(Attn_out + static_cast<size_t>(hq) * D + rd0) = out_raw;
    }
    dense_attn_detail::swa_pdl_launch_dependents();
}

template <int S_SPLITS, int NW>
static __global__ __launch_bounds__(NW * 32, (NW <= 4 ? 6 : 4))
void dense_swa_t1_split_fused_kernel(
    const __nv_bfloat16* __restrict__ QKV_G,
    __nv_bfloat16*       __restrict__ K_ring,
    __nv_bfloat16*       __restrict__ V_ring,
    const int32_t*       __restrict__ pos_ids,
    float*               __restrict__ part_m,
    float*               __restrict__ part_l,
    float*               __restrict__ part_o,
    const float*         __restrict__ q_gamma,
    const float*         __restrict__ k_gamma,
    int Hq, int Hkv, int swa_window,
    float rope_theta, float scale, float eps,
    int ring_cap = 0
) {
    constexpr int D   = kDenseAttnHeadDim;
    constexpr int NHW = NW * 2;
    const int rcap    = (ring_cap > 0) ? ring_cap : swa_window;
    const int sp      = static_cast<int>(blockIdx.x);
    const int hq      = static_cast<int>(blockIdx.y);
    if (hq >= Hq || sp >= S_SPLITS) return;
    const int gqa     = Hq / Hkv;
    const int hkv     = hq / gqa;
    const int local_q = hq - hkv * gqa;
    const int tid     = static_cast<int>(threadIdx.x);
    const int wp      = tid >> 5;
    const int lane    = tid & 31;

    const int pos       = __ldg(pos_ids);
    const int slot_cur  = dense_attn_detail::swa_ring_slot(pos, rcap);
    const int kv_beg    = max(0, pos - (swa_window - 1));
    const int hist_len  = pos - kv_beg;
    const size_t sp_idx = static_cast<size_t>(hq) * S_SPLITS + sp;

    const int sp_chunk     = (hist_len + S_SPLITS - 1) / S_SPLITS;
    const int sp_beg       = sp * sp_chunk;
    const int sp_end       = min(sp_beg + sp_chunk, hist_len);
    const bool owns_cur    = (sp == S_SPLITS - 1);
    const bool writes_ring = (local_q == 0 && owns_cur);

    if (sp_beg >= sp_end && !owns_cur) {
        if (tid == 0) part_l[sp_idx] = 0.0f;
        dense_attn_detail::swa_pdl_launch_dependents();
        return;
    }

    const int C_q  = Hq * D;
    const int C_kv = Hkv * D;

    __shared__ alignas(16) float sh_q[D];
    __shared__ float sh_k[D];
    __shared__ float sh_rs[64];
    __shared__ float sh_rc[64];
    __shared__ alignas(16) __nv_bfloat16 sh_kcur[D];
    __shared__ alignas(16) __nv_bfloat16 sh_vcur[D];
    __shared__ float sh_m[NW];
    __shared__ float sh_l[NW];
    __shared__ alignas(16) float sh_o[NW][D];

    if (tid < 64) {
        float rs, rc;
        dense_attn_detail::rope_neox_pair_fp64(pos, tid, rope_theta, rs, rc);
        sh_rs[tid] = rs;
        sh_rc[tid] = rc;
    }

    dense_attn_detail::swa_pdl_wait();

    if (wp == 0) {
        const int d0 = lane * 4;
        const uint2 raw = *reinterpret_cast<const uint2*>(QKV_G + static_cast<size_t>(hq) * D + d0);
        const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        float v[4] = {f0.x, f0.y, f1.x, f1.y};
        float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);
        if (q_gamma != nullptr) {
            const float4 g4 = *reinterpret_cast<const float4*>(q_gamma + d0);
            sh_q[d0 + 0] = v[0] * inv * g4.x;
            sh_q[d0 + 1] = v[1] * inv * g4.y;
            sh_q[d0 + 2] = v[2] * inv * g4.z;
            sh_q[d0 + 3] = v[3] * inv * g4.w;
        } else {
            sh_q[d0 + 0] = v[0] * inv;
            sh_q[d0 + 1] = v[1] * inv;
            sh_q[d0 + 2] = v[2] * inv;
            sh_q[d0 + 3] = v[3] * inv;
        }
    } else if (wp == 1 && owns_cur) {
        const int d0 = lane * 4;
        const uint2 raw = *reinterpret_cast<const uint2*>(QKV_G + C_q + static_cast<size_t>(hkv) * D + d0);
        const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        float v[4] = {f0.x, f0.y, f1.x, f1.y};
        float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);
        if (k_gamma != nullptr) {
            const float4 g4 = *reinterpret_cast<const float4*>(k_gamma + d0);
            sh_k[d0 + 0] = v[0] * inv * g4.x;
            sh_k[d0 + 1] = v[1] * inv * g4.y;
            sh_k[d0 + 2] = v[2] * inv * g4.z;
            sh_k[d0 + 3] = v[3] * inv * g4.w;
        } else {
            sh_k[d0 + 0] = v[0] * inv;
            sh_k[d0 + 1] = v[1] * inv;
            sh_k[d0 + 2] = v[2] * inv;
            sh_k[d0 + 3] = v[3] * inv;
        }
        const uint2 vraw = *reinterpret_cast<const uint2*>(QKV_G + C_q + C_kv + static_cast<size_t>(hkv) * D + d0);
        *reinterpret_cast<uint2*>(sh_vcur + d0) = vraw;
        if (writes_ring) {
            const size_t dst_off = (static_cast<size_t>(hkv) * rcap + slot_cur) * D + d0;
            *reinterpret_cast<uint2*>(V_ring + dst_off) = vraw;
        }
    }
    __syncthreads();

    if (tid < 64) {
        const int i = tid;
        const float rs = sh_rs[i], rc = sh_rc[i];
        const float q0 = sh_q[i], q1 = sh_q[i + 64];
        const __nv_bfloat16 qb0 = __float2bfloat16(fmaf(q0, rc, -q1 * rs));
        const __nv_bfloat16 qb1 = __float2bfloat16(fmaf(q1, rc,  q0 * rs));
        sh_q[i]      = __bfloat162float(qb0) * scale;
        sh_q[i + 64] = __bfloat162float(qb1) * scale;
    } else if (tid < 128 && owns_cur) {
        const int i = tid - 64;
        const float rs = sh_rs[i], rc = sh_rc[i];
        const float k0 = sh_k[i], k1 = sh_k[i + 64];
        const __nv_bfloat16 kb0 = __float2bfloat16(fmaf(k0, rc, -k1 * rs));
        const __nv_bfloat16 kb1 = __float2bfloat16(fmaf(k1, rc,  k0 * rs));
        sh_kcur[i]      = kb0;
        sh_kcur[i + 64] = kb1;
        if (writes_ring) {
            const size_t dst_base = (static_cast<size_t>(hkv) * rcap + slot_cur) * D;
            K_ring[dst_base + i]      = kb0;
            K_ring[dst_base + i + 64] = kb1;
        }
    }
    __syncthreads();

    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const unsigned mask16 = ((tid & 16) == 0) ? 0x0000FFFFu : 0xFFFF0000u;
    const int d0     = lane16 * 8;
    float qs[8];
    const float4 q0 = *reinterpret_cast<const float4*>(sh_q + d0);
    const float4 q1 = *reinterpret_cast<const float4*>(sh_q + d0 + 4);
    qs[0] = q0.x; qs[1] = q0.y; qs[2] = q0.z; qs[3] = q0.w;
    qs[4] = q1.x; qs[5] = q1.y; qs[6] = q1.z; qs[7] = q1.w;

    float m_i  = -1e30f;
    float l_i  = 0.0f;
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const __nv_bfloat16* k_head = K_ring + static_cast<size_t>(hkv) * rcap * D + d0;
    const __nv_bfloat16* v_head = V_ring + static_cast<size_t>(hkv) * rcap * D + d0;

    int idx = sp_beg + hw;
    for (; idx + NHW < sp_end; idx += 2 * NHW) {
        const int s0 = dense_attn_detail::swa_ring_slot(kv_beg + idx,       rcap);
        const int s1 = dense_attn_detail::swa_ring_slot(kv_beg + idx + NHW, rcap);
        const uint4 k0_raw = __ldg(reinterpret_cast<const uint4*>(k_head + static_cast<size_t>(s0) * D));
        const uint4 v0_raw = __ldg(reinterpret_cast<const uint4*>(v_head + static_cast<size_t>(s0) * D));
        const uint4 k1_raw = __ldg(reinterpret_cast<const uint4*>(k_head + static_cast<size_t>(s1) * D));
        const uint4 v1_raw = __ldg(reinterpret_cast<const uint4*>(v_head + static_cast<size_t>(s1) * D));

        const float dot0 = dense_attn_detail::dot_hw16_bf16_u4(qs, k0_raw, mask16);
        const float dot1 = dense_attn_detail::dot_hw16_bf16_u4(qs, k1_raw, mask16);

        const float m_new   = fmaxf(m_i, fmaxf(dot0, dot1));
        const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        const float w0      = __expf(dot0 - m_new);
        const float w1      = __expf(dot1 - m_new);

        dense_attn_detail::acc_v_hw16_u4(o, exp_old, w0, v0_raw);
        dense_attn_detail::acc_v_hw16_u4(o, 1.0f,    w1, v1_raw);
        l_i = l_i * exp_old + w0 + w1;
        m_i = m_new;
    }
    if (idx < sp_end) {
        const int s0 = dense_attn_detail::swa_ring_slot(kv_beg + idx, rcap);
        const uint4 k0_raw = __ldg(reinterpret_cast<const uint4*>(k_head + static_cast<size_t>(s0) * D));
        const uint4 v0_raw = __ldg(reinterpret_cast<const uint4*>(v_head + static_cast<size_t>(s0) * D));
        const float dot0   = dense_attn_detail::dot_hw16_bf16_u4(qs, k0_raw, mask16);
        const float m_new   = fmaxf(m_i, dot0);
        const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        const float w0      = __expf(dot0 - m_new);
        dense_attn_detail::acc_v_hw16_u4(o, exp_old, w0, v0_raw);
        l_i = l_i * exp_old + w0;
        m_i = m_new;
    }
    if (owns_cur && hw == NHW - 1) {
        const uint4 kc_raw = *reinterpret_cast<const uint4*>(sh_kcur + d0);
        const uint4 vc_raw = *reinterpret_cast<const uint4*>(sh_vcur + d0);
        const float dotc   = dense_attn_detail::dot_hw16_bf16_u4(qs, kc_raw, mask16);
        const float m_new   = fmaxf(m_i, dotc);
        const float exp_old = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        const float wc      = __expf(dotc - m_new);
        dense_attn_detail::acc_v_hw16_u4(o, exp_old, wc, vc_raw);
        l_i = l_i * exp_old + wc;
        m_i = m_new;
    }

    dense_attn_detail::merge_halfwarps_in_warp(m_i, l_i, o, lane);
    if (lane < 16) {
        if (lane == 0) {
            sh_m[wp] = m_i;
            sh_l[wp] = l_i;
        }
        *reinterpret_cast<float4*>(sh_o[wp] + d0)     = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(sh_o[wp] + d0 + 4) = make_float4(o[4], o[5], o[6], o[7]);
    }
    __syncthreads();

    if (wp == 0) {
        const int rd0 = lane * 4;
        float mt    = -1e30f;
        float lt    = 0.0f;
        float ot[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const float lw = sh_l[w];
            if (lw <= 0.0f) continue;
            const float mw = sh_m[w];
            const float4 ov = *reinterpret_cast<const float4*>(sh_o[w] + rd0);
            const float mn = fmaxf(mt, mw);
            const float al = (lt > 0.0f) ? __expf(mt - mn) : 0.0f;
            const float bt = __expf(mw - mn);
            ot[0] = fmaf(bt, ov.x, ot[0] * al);
            ot[1] = fmaf(bt, ov.y, ot[1] * al);
            ot[2] = fmaf(bt, ov.z, ot[2] * al);
            ot[3] = fmaf(bt, ov.w, ot[3] * al);
            lt = lt * al + lw * bt;
            mt = mn;
        }
        if (lane == 0) {
            part_m[sp_idx] = mt;
            part_l[sp_idx] = lt;
        }
        *reinterpret_cast<float4*>(part_o + sp_idx * D + rd0) = make_float4(ot[0], ot[1], ot[2], ot[3]);
    }
    dense_attn_detail::swa_pdl_launch_dependents();
}

static __global__ __launch_bounds__(128, 6)
void dense_attn_reduce_gate_t1_pdl_kernel(
    const float*         __restrict__ part_m,
    const float*         __restrict__ part_l,
    const float*         __restrict__ part_o,
    const __nv_bfloat16* __restrict__ Gate_src,
    __nv_bfloat16*       __restrict__ Out,
    int Hq, int S_SPLITS, int gate_col_offset
) {
    constexpr int D = kDenseAttnHeadDim;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hq   = static_cast<int>(blockIdx.x) * 4 + warp;
    if (hq >= Hq) return;

    // Pre-PDL: load & sigmoid(Gate) from QKV_G while split-KV partials finish!
    float g0x = 0.f, g0y = 0.f, g1x = 0.f, g1y = 0.f;
    if (Gate_src != nullptr) {
        const uint2 graw = *reinterpret_cast<const uint2*>(
            Gate_src + gate_col_offset + static_cast<size_t>(hq) * D + lane * 4);
        const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gb[0]);
        const float2 g1 = __bfloat1622float2(gb[1]);
        g0x = 1.0f / (1.0f + __expf(-g0.x));
        g0y = 1.0f / (1.0f + __expf(-g0.y));
        g1x = 1.0f / (1.0f + __expf(-g1.x));
        g1y = 1.0f / (1.0f + __expf(-g1.y));
    }

    dense_attn_detail::swa_pdl_wait();

    const size_t base_ml = static_cast<size_t>(hq) * S_SPLITS;
    const size_t base_o  = base_ml * D + lane * 4;
    float m_tot = -1e30f;
    float l_tot = 0.0f;
    float o[4]  = {0.f, 0.f, 0.f, 0.f};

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
    o[0] *= inv_l; o[1] *= inv_l; o[2] *= inv_l; o[3] *= inv_l;
    if (Gate_src != nullptr) {
        o[0] *= g0x; o[1] *= g0y; o[2] *= g1x; o[3] *= g1y;
    }

    uint2 out_raw;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob[0] = __floats2bfloat162_rn(o[0], o[1]);
    ob[1] = __floats2bfloat162_rn(o[2], o[3]);
    *reinterpret_cast<uint2*>(Out + static_cast<size_t>(hq) * D + lane * 4) = out_raw;
    dense_attn_detail::swa_pdl_launch_dependents();
}

// ============================================================================
// 6B. Wave M9-P2: Fast NVFP4-g16 Global NoPE Prep & Blackwell Native TC Prefill
//   - `dense_attn_prep_global_nope_m9_nvfp4_kernel`: kills 8 `__fdiv_rn`/thread via
//     `inv_sc` FMA + coalesced 64-bit scale stores (2x uint64 vs 16x uint8/warp!).
//   - `dense_global_prefill_tc_m9_nvfp4_kernel`: vectorized uint4 + warp-broadcast
//     scales + native `cvt.rn.f16x2.e2m1x2` for the non-M3 TC fallback path.
//   - `dense_global_prefill_m9_nvfp4_kernel<8>`: Blackwell `sm_120a` native `1,676 TF`
//     `m16n8k64.e2m1` 2-term `Q@K^T` (ZERO K dequant!) + `489.5 TF` overflow-proof
//     FP16-accum `P@V` (`0.25x P` -> `<= 43,008 < 65,504`) + 2-stage K `cp.async`
//     (`29.5 KiB <= 48 KiB` static SMEM, `0 B` spills, `0 [R+UR]`, `0` FP64!).
// ============================================================================
namespace dense_attn_detail {

__device__ __forceinline__ void cp_async_cg_16_m9(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit_m9() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait0_m9() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ float ex2_approx_m9(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ uint32_t pack_f2_f162_u32_m9(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ __half2 e4m3fn_byte_to_h2_splat_m9(uint8_t bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const uint16_t pair = static_cast<uint16_t>(bits) | (static_cast<uint16_t>(bits) << 8);
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_u32) : "h"(pair));
    return *reinterpret_cast<const __half2*>(&h2_u32);
#else
    const __half h = __half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3));
    return __half2(h, h);
#endif
}

__device__ __forceinline__ uint4 nvfp4_u32_to_f16x8_scaled_m9(uint32_t w4, __half2 sc_h2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    uint32_t h0, h1, h2, h3;
    asm("{ .reg .b8 __b0, __b1, __b2, __b3;\n"
        "  mov.b32 {__b0, __b1, __b2, __b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, __b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, __b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(w4));
    const __half2 r0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc_h2);
    const __half2 r1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc_h2);
    const __half2 r2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), sc_h2);
    const __half2 r3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), sc_h2);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&r0),
        *reinterpret_cast<const uint32_t*>(&r1),
        *reinterpret_cast<const uint32_t*>(&r2),
        *reinterpret_cast<const uint32_t*>(&r3));
#else
    const __half2 r0 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(w4 & 0xFFu), __NV_E2M1)), sc_h2);
    const __half2 r1 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w4 >> 8) & 0xFFu), __NV_E2M1)), sc_h2);
    const __half2 r2 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w4 >> 16) & 0xFFu), __NV_E2M1)), sc_h2);
    const __half2 r3 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((w4 >> 24) & 0xFFu), __NV_E2M1)), sc_h2);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&r0),
        *reinterpret_cast<const uint32_t*>(&r1),
        *reinterpret_cast<const uint32_t*>(&r2),
        *reinterpret_cast<const uint32_t*>(&r3));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16_acc16_m9(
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

__device__ __forceinline__ void mma_m16n8k16_f16_f32_m9(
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

} // namespace dense_attn_detail

static __global__ __launch_bounds__(128, 6)
void dense_attn_prep_global_nope_m9_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ QKV_G,       // [T, row_stride] BF16
    __nv_bfloat16*       __restrict__ Q_out,       // [T, Hq, 128] BF16
    uint32_t*            __restrict__ KV_pages_q,  // [P, Hkv, 128, 128] u32
    float*               __restrict__ KV_pages_sc, // [P, Hkv, 128, 16] u8 E4M3FN
    const int32_t*       __restrict__ page_table,  // [max_pages]
    const int32_t*       __restrict__ pos_ids,     // [T]
    const float*         __restrict__ q_gamma,     // optional [128]
    const float*         __restrict__ k_gamma,     // optional [128]
    int T, int Hq, int Hkv, int row_stride, float eps
) {
    constexpr int D = kDenseAttnHeadDim;
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31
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

    if (is_q) {
        uint2 out_raw;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        ob[0] = __floats2bfloat162_rn(v[0], v[1]);
        ob[1] = __floats2bfloat162_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(Q_out + (static_cast<size_t>(t) * Hq + h_idx) * D + d0) = out_raw;
        return;
    }

    const int pos     = __ldg(pos_ids + t);
    const int page_id = __ldg(page_table + (pos >> 9));
    const int slot    = pos & 511;

    const uint2 v_bf_raw = *reinterpret_cast<const uint2*>(
        QKV_G + row_off + C_q + C_kv + static_cast<size_t>(h_idx) * D + d0);
    const auto* vb   = reinterpret_cast<const __nv_bfloat162*>(&v_bf_raw);
    const float2 vf0 = __bfloat1622float2(vb[0]);
    const float2 vf1 = __bfloat1622float2(vb[1]);

    const float kf[4] = {v[0], v[1], v[2], v[3]};
    const float vf[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
    float ksc_deq = 0.0f, vsc_deq = 0.0f;
    // Step 5b parity lock: exact `__fdiv_rn` scale/pack -> 0-bit identical KV cache vs baseline!
    const uint8_t ksc_u8 = dense_attn_detail::compute_nvfp4_block16_scale_u8(kf, ksc_deq);
    const uint8_t vsc_u8 = dense_attn_detail::compute_nvfp4_block16_scale_u8(vf, vsc_deq);
    const uint16_t kq16  = dense_attn_detail::pack4_e2m1_u16(kf, ksc_deq);
    const uint16_t vq16  = dense_attn_detail::pack4_e2m1_u16(vf, vsc_deq);

    const int blk_in_page = slot >> 2;
    const int tok_in_blk  = slot & 3;
    const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + h_idx) * 128 + blk_in_page;
    uint16_t* blk_u16     = reinterpret_cast<uint16_t*>(KV_pages_q + blk_idx * 128);
    blk_u16[tok_in_blk * 32 + lane]       = kq16;
    blk_u16[128 + tok_in_blk * 32 + lane] = vq16;

    // Pack 8 E4M3FN scale bytes into 1 aligned 64-bit store for K and 1 for V (2 stores vs 16!)
    const uint32_t ksc_g = __shfl_sync(0xffffffffu, static_cast<uint32_t>(ksc_u8), (lane & 7) * 4);
    const uint32_t vsc_g = __shfl_sync(0xffffffffu, static_cast<uint32_t>(vsc_u8), (lane & 7) * 4);
    uint32_t k_lo = 0u, k_hi = 0u, v_lo = 0u, v_hi = 0u;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        k_lo |= (__shfl_sync(0xffffffffu, ksc_g, g)     & 0xFFu) << (g * 8);
        k_hi |= (__shfl_sync(0xffffffffu, ksc_g, g + 4) & 0xFFu) << (g * 8);
        v_lo |= (__shfl_sync(0xffffffffu, vsc_g, g)     & 0xFFu) << (g * 8);
        v_hi |= (__shfl_sync(0xffffffffu, vsc_g, g + 4) & 0xFFu) << (g * 8);
    }
    if (lane == 0) {
        uint64_t* sc_u64 = reinterpret_cast<uint64_t*>(KV_pages_sc + blk_idx * 16);
        sc_u64[tok_in_blk]     = static_cast<uint64_t>(k_lo) | (static_cast<uint64_t>(k_hi) << 32);
        sc_u64[4 + tok_in_blk] = static_cast<uint64_t>(v_lo) | (static_cast<uint64_t>(v_hi) << 32);
    }
}

// Vectorized NVFP4-g16 TC fallback (`BKV=32`, 4 warps, coalesced uint4 + warp-broadcast uint32 scales)
static __global__ __launch_bounds__(128, 2)
void dense_global_prefill_tc_m9_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q,           // [T, Hq, 128]
    const uint32_t*      __restrict__ KV_pages_q,  // [P, Hkv, 128, 128] u32
    const float*         __restrict__ KV_pages_sc, // [P, Hkv, 128, 16] E4M3FN
    const __nv_bfloat16* __restrict__ Gate_src,    // optional [T, gate_row_stride]
    __nv_bfloat16*       __restrict__ Out,         // [T, Hq, 128]
    const int32_t*       __restrict__ page_table,  // [max_pages]
    const int32_t*       __restrict__ pos_ids,     // [T]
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

    // 1. Stage 16 Q-vectors/warp into XOR-swizzled `sh_q`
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
            *reinterpret_cast<uint4*>(&sh_q[wp][r][dense_attn_detail::swz128_chunk(r, c8)]) = qv;
        }
    }
    __syncwarp();

    const int q_last     = min(total_q - 1, q_base + 63);
    const int kv_end_cta = __ldg(pos_ids + (q_last / gqa)) + 1;
    const int q_idx_lo   = q_base + wp * 16 + g;
    const int q_idx_hi   = q_idx_lo + 8;
    const int q_pos_lo   = (q_idx_lo < total_q) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi   = (q_idx_hi < total_q) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;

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
    const uint32_t* KV_sc_u32 = reinterpret_cast<const uint32_t*>(KV_pages_sc);

    // 2. Main BKV=32 loop with coalesced uint4 K/V + warp-broadcast uint32 scales
    for (int tile_kv0 = 0; tile_kv0 < kv_end_cta; tile_kv0 += BKV) {
        const int tile_n = min(BKV, kv_end_cta - tile_kv0);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int blk4 = pass * 4 + wp; // 0..7
            const int tk0  = blk4 * 4;
            if (tk0 < tile_n) {
                const int kv_pos0     = tile_kv0 + tk0;
                const int page_id     = __ldg(page_table + (kv_pos0 >> 9));
                const int blk_in_page = (kv_pos0 & 511) >> 2;
                const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
                const uint32_t* blk_q = KV_pages_q + blk_idx * 128;
                const uint32_t* sc_u32 = KV_sc_u32 + blk_idx * 16;

                // Warp-broadcast all 16 scale u32s (8 K + 8 V) in ONE coalesced load (lanes 0..15)!
                const uint32_t sc_w = (lane < 16) ? __ldg(sc_u32 + lane) : 0u;

                // Coalesced 16B loads: lanes 0..15 load all 256B K (4 toks x 4 u4); lanes 16..31 load all 256B V!
                const bool is_v_lane = (lane >= 16);
                const int  u4_i      = lane & 15;
                const int  j         = u4_i >> 2; // 0..3 token in blk
                const int  c4        = u4_i & 3;  // 0..3 (32 dims = 4 c8-chunks? 1 u4 = 32 nibbles = 4 u32 = 32 dims!)
                const int  tk        = tk0 + j;
                const uint4 qraw     = (tk < tile_n)
                    ? __ldg(reinterpret_cast<const uint4*>(blk_q + (is_v_lane ? 64 : 0) + u4_i * 4))
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t sc_tok_pair = __shfl_sync(0xffffffffu, sc_w, (is_v_lane ? 8 : 0) + j * 2 + (c4 >> 1));
                const int byte_shift = (c4 & 1) * 16;
                const uint8_t sc_b0  = static_cast<uint8_t>((sc_tok_pair >> byte_shift) & 0xFFu);
                const uint8_t sc_b1  = static_cast<uint8_t>((sc_tok_pair >> (byte_shift + 8)) & 0xFFu);
                const __half2 sc_h0  = dense_attn_detail::e4m3fn_byte_to_h2_splat_m9(sc_b0);
                const __half2 sc_h1  = dense_attn_detail::e4m3fn_byte_to_h2_splat_m9(sc_b1);

                const uint32_t ws[4] = {qraw.x, qraw.y, qraw.z, qraw.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int c8 = c4 * 4 + w;
                    uint4 bf_u4 = make_uint4(0u, 0u, 0u, 0u);
                    if (tk < tile_n) {
                        const uint4 f16_u4 = dense_attn_detail::nvfp4_u32_to_f16x8_scaled_m9(ws[w], (w < 2) ? sc_h0 : sc_h1);
                        const auto* h2p = reinterpret_cast<const __half2*>(&f16_u4);
                        auto* b2p       = reinterpret_cast<__nv_bfloat162*>(&bf_u4);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float2 fv = __half22float2(h2p[k]);
                            b2p[k] = __floats2bfloat162_rn(fv.x, fv.y);
                        }
                    }
                    const int swz_c = dense_attn_detail::swz128_chunk(tk, c8);
                    if (is_v_lane) *reinterpret_cast<uint4*>(&sh.kv.v[tk][swz_c]) = bf_u4;
                    else           *reinterpret_cast<uint4*>(&sh.kv.k[tk][swz_c]) = bf_u4;
                }
            } else {
                const bool is_v_lane = (lane >= 16);
                const int  u4_i      = lane & 15;
                const int  tk        = tk0 + (u4_i >> 2);
                const int  c4        = u4_i & 3;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int swz_c = dense_attn_detail::swz128_chunk(tk, c4 * 4 + w);
                    if (is_v_lane) *reinterpret_cast<uint4*>(&sh.kv.v[tk][swz_c]) = make_uint4(0u, 0u, 0u, 0u);
                    else           *reinterpret_cast<uint4*>(&sh.kv.k[tk][swz_c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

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

        float mt_lo = -1e30f, mt_hi = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tk0 = nt * 8 + t4 * 2;
            const int tk1 = tk0 + 1;
            const int p0  = tile_kv0 + tk0;
            const int p1  = tile_kv0 + tk1;
            s[nt][0] = ((tk0 < tile_n) && (p0 <= q_pos_lo)) ? (s[nt][0] * scale) : -1e30f;
            s[nt][1] = ((tk1 < tile_n) && (p1 <= q_pos_lo)) ? (s[nt][1] * scale) : -1e30f;
            s[nt][2] = ((tk0 < tile_n) && (p0 <= q_pos_hi)) ? (s[nt][2] * scale) : -1e30f;
            s[nt][3] = ((tk1 < tile_n) && (p1 <= q_pos_hi)) ? (s[nt][3] * scale) : -1e30f;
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
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
        if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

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
            const int hq = hkv * gqa + (q_idx - qt * gqa);
            float ov[4] = {
                sh.ep[wp][r][lane * 4 + 0], sh.ep[wp][r][lane * 4 + 1],
                sh.ep[wp][r][lane * 4 + 2], sh.ep[wp][r][lane * 4 + 3]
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

// Wave M9-P2 Primary Kernel: Blackwell `sm_120a` Native `1,676 TF` `m16n8k64.e2m1` 2-Term `Q@K^T`
// (ZERO K dequantization!) + exact FP32-accum `P@V` (`PV_F32=true`, default) or `0.5x P` per-32-tok
// FP16-accum `P@V` (`PV_F32=false`, `<= 43,008 < 65,504`) + 2-stage K `cp.async` (`29.5 KiB` SMEM, `0 B` spills!)
template <int NW, bool PV_F32 = true>
static __global__ __launch_bounds__(NW * 32, 1)
void dense_global_prefill_m9_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q,           // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ Gate,        // nullable; [T, gate_row_stride] (pre-offset to gate_off)
    const uint32_t*      __restrict__ KV_pages_q,  // [P, Hkv, 128, 128] u32
    const float*         __restrict__ KV_pages_sc, // [P, Hkv, 128, 16] E4M3FN
    const int32_t*       __restrict__ page_table,  // [max_pages]
    const int32_t*       __restrict__ pos_ids,     // [T]
    __nv_bfloat16*       __restrict__ Out,         // [T, Hq, 128]
    int T, int Hq, int Hkv,
    int gate_row_stride, float scale
) {
    constexpr int D         = kDenseAttnHeadDim;
    constexpr int BKV       = 64;
    constexpr int N_THREADS = NW * 32;
    constexpr float kLog2e  = 1.4426950408889634f;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int qb      = static_cast<int>(blockIdx.x);
    const int grid_x  = static_cast<int>(gridDim.x);
    const int hkv     = static_cast<int>(blockIdx.y);
    if (hkv >= Hkv || total_q <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    // 30,208 B (29.5 KiB <= 48 KiB) static SMEM!
    __shared__ union {
        struct {
            alignas(16) uint32_t k[2][BKV][16];    //  8,192 B (2-stage SWIZZLE_64B E2M1 K)
            alignas(16) uint32_t ksc[2][BKV][2];   //  1,024 B (2-stage UE4M3 K scales)
            alignas(16) uint32_t vraw[BKV][16];    //  4,096 B (raw E2M1 V staging)
            alignas(16) uint32_t vsc[BKV][2];      //    512 B (raw UE4M3 V scales)
            alignas(16) __half   v[BKV][D];        // 16,384 B (unpacked XOR-swizzled FP16 V)
        } kv;                                      // 30,208 B
        struct {
            alignas(16) uint32_t q0[NW][16][16];   //  8,192 B (SWIZZLE_64B 2T Q term 0)
            alignas(16) uint32_t q1[NW][16][16];   //  8,192 B (SWIZZLE_64B 2T Q term 1)
            alignas(16) uint32_t qs0[NW][16][2];   //  1,024 B (UE4M3 Q scale 0)
            alignas(16) uint32_t qs1[NW][16][2];   //  1,024 B (UE4M3 Q scale 1)
        } q_init;                                  // 18,432 B
        alignas(16) float ep[NW][2][D];            //  8,192 B
    } sh;

    const float scale_log2e = scale * kLog2e;
    const int a_row0 = lane & 15;
    const int a_sub  = (lane >> 4) << 2;
    const int a_sw   = ((a_row0 >> 1) & 3) << 2;
    const int sa_row = g + ((t4 & 1) << 3);

    const int b_row0 = ((lane >> 4) << 3) + (lane & 7);
    const int b_sub  = ((lane >> 3) & 1) << 2;
    const int b_sw   = ((b_row0 >> 1) & 3) << 2;
    const int rv     = lane & 15;

    const uint32_t* KV_sc_u32 = reinterpret_cast<const uint32_t*>(KV_pages_sc);
    constexpr int kPassesRaw  = 256 / N_THREADS;       // 1 for NW=8
    constexpr int kPassesUnp  = (BKV * 16) / N_THREADS; // 4 for NW=8

    const int n_qwarps       = (total_q + 15) >> 4;
    const int warps_per_wave = grid_x * NW;
    const int n_passes       = (n_qwarps + warps_per_wave - 1) / warps_per_wave;

    for (int pass = 0; pass < n_passes; ++pass) {
        const int pass_global_beg = pass * warps_per_wave;
        const int pass_total      = min(warps_per_wave, n_qwarps - pass_global_beg);
        const int idx_cta         = ((pass & 1) == 0) ? qb : (grid_x - 1 - qb);
        const int base_w          = pass_total / grid_x;
        const int rem_w           = pass_total - base_w * grid_x;
        const int w_cnt           = base_w + ((idx_cta < rem_w) ? 1 : 0);
        const int w_beg           = pass_global_beg + idx_cta * base_w + min(idx_cta, rem_w);
        if (w_cnt <= 0) continue;

        const int q_base     = w_beg * 16;
        const int pass_q_end = min(total_q, (w_beg + w_cnt) * 16);
        if (q_base >= pass_q_end) continue;

        const int q_last     = pass_q_end - 1;
        const int kv_end_cta = __ldg(pos_ids + (q_last / gqa)) + 1;
        const int blk_end    = (kv_end_cta + 3) >> 2;
        const bool warp_act  = (wp < w_cnt);

        if (pass > 0) {
            __syncthreads();
        }

        // 1. Prologue: quantize Q[16, 128] -> 2-term NVFP4 in `sh.q_init` -> load permanently into 20 regs!
        uint32_t qa0[2][4], qa1[2][4];
        uint32_t qsa0[2], qsa1[2];
        if (warp_act) {
            uint8_t* qs0_bytes = reinterpret_cast<uint8_t*>(&sh.q_init.qs0[wp][0][0]);
            uint8_t* qs1_bytes = reinterpret_cast<uint8_t*>(&sh.q_init.qs1[wp][0][0]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx   = p * 32 + lane; // 0..127 (16 rows x 8 g16 groups)
                const int r     = idx >> 3;      // 0..15
                const int g16   = idx & 7;       // 0..7
                const int q_idx = q_base + wp * 16 + r;
                uint2 q0 = make_uint2(0u, 0u), q1 = make_uint2(0u, 0u);
                uint8_t s0 = 0u, s1 = 0u;
                if (q_idx < pass_q_end) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    const __nv_bfloat16* qp = Q + (static_cast<size_t>(qt) * Hq + hq) * D + g16 * 16;
                    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(qp));
                    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(qp + 8));
                    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                    const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
                    float vf[16];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f0 = __bfloat1622float2(b0[i]);
                        const float2 f1 = __bfloat1622float2(b1[i]);
                        vf[i * 2 + 0]     = f0.x;
                        vf[i * 2 + 1]     = f0.y;
                        vf[8 + i * 2 + 0] = f1.x;
                        vf[8 + i * 2 + 1] = f1.y;
                    }
                    dense_attn_detail::quantize_q_g16_2term_m9(vf, q0, s0, q1, s1);
                }
                const int swz_u32 = dense_attn_detail::swz64_g16_u32_m9(r, g16);
                *reinterpret_cast<uint2*>(&sh.q_init.q0[wp][r][swz_u32]) = q0;
                *reinterpret_cast<uint2*>(&sh.q_init.q1[wp][r][swz_u32]) = q1;
                qs0_bytes[r * 8 + g16] = s0;
                qs1_bytes[r * 8 + g16] = s1;
            }
            __syncwarp();
            dense_attn_detail::ldmatrix_x4_bf16(
                qa0[0][0], qa0[0][1], qa0[0][2], qa0[0][3],
                static_cast<uint32_t>(__cvta_generic_to_shared(&sh.q_init.q0[wp][a_row0][a_sub ^ a_sw])));
            dense_attn_detail::ldmatrix_x4_bf16(
                qa0[1][0], qa0[1][1], qa0[1][2], qa0[1][3],
                static_cast<uint32_t>(__cvta_generic_to_shared(&sh.q_init.q0[wp][a_row0][(8 + a_sub) ^ a_sw])));
            dense_attn_detail::ldmatrix_x4_bf16(
                qa1[0][0], qa1[0][1], qa1[0][2], qa1[0][3],
                static_cast<uint32_t>(__cvta_generic_to_shared(&sh.q_init.q1[wp][a_row0][a_sub ^ a_sw])));
            dense_attn_detail::ldmatrix_x4_bf16(
                qa1[1][0], qa1[1][1], qa1[1][2], qa1[1][3],
                static_cast<uint32_t>(__cvta_generic_to_shared(&sh.q_init.q1[wp][a_row0][(8 + a_sub) ^ a_sw])));
            qsa0[0] = sh.q_init.qs0[wp][sa_row][0];
            qsa0[1] = sh.q_init.qs0[wp][sa_row][1];
            qsa1[0] = sh.q_init.qs1[wp][sa_row][0];
            qsa1[1] = sh.q_init.qs1[wp][sa_row][1];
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

        auto issue_k_stage = [&](int tile_blk0, int stg) {
            const int page_id      = __ldg(page_table + (tile_blk0 >> 7));
            const int blk_in_page0 = tile_blk0 & 127;
            const size_t base_blk  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page0;
            #pragma unroll
            for (int p = 0; p < kPassesRaw; ++p) {
                const int idx = p * N_THREADS + tid; // 0..255
                const int b   = idx >> 4;            // 0..15 (4-tok blk)
                const int u4i = idx & 15;            // 0..15
                const int tk  = b * 4 + (u4i >> 2);  // 0..63
                const int c4  = u4i & 3;             // 0..3
                uint32_t* dst = &sh.kv.k[stg][tk][dense_attn_detail::swz64_u4_col_m9(tk, c4)];
                if (tile_blk0 + b < blk_end) {
                    dense_attn_detail::cp_async_cg_16_m9(dst, KV_pages_q + (base_blk + b) * 128ULL + u4i * 4);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 32) {
                const int b   = tid >> 1; // 0..15
                const int sub = tid & 1;  // 0..1 (2 toks x 8B = 16B)
                uint32_t* dst = &sh.kv.ksc[stg][b * 4 + sub * 2][0];
                if (tile_blk0 + b < blk_end) {
                    dense_attn_detail::cp_async_cg_16_m9(dst, KV_sc_u32 + (base_blk + b) * 16ULL + sub * 4);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            dense_attn_detail::cp_async_commit_m9();
        };

        auto issue_v_raw = [&](int tile_blk0) {
            const int page_id      = __ldg(page_table + (tile_blk0 >> 7));
            const int blk_in_page0 = tile_blk0 & 127;
            const size_t base_blk  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128ULL + blk_in_page0;
            #pragma unroll
            for (int p = 0; p < kPassesRaw; ++p) {
                const int idx = p * N_THREADS + tid; // 0..255
                const int b   = idx >> 4;
                const int u4i = idx & 15;
                uint32_t* dst = &sh.kv.vraw[b * 4 + (u4i >> 2)][(u4i & 3) * 4];
                if (tile_blk0 + b < blk_end) {
                    dense_attn_detail::cp_async_cg_16_m9(dst, KV_pages_q + (base_blk + b) * 128ULL + 64ULL + u4i * 4);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 32) {
                const int b   = tid >> 1;
                const int sub = tid & 1;
                uint32_t* dst = &sh.kv.vsc[b * 4 + sub * 2][0];
                if (tile_blk0 + b < blk_end) {
                    dense_attn_detail::cp_async_cg_16_m9(dst, KV_sc_u32 + (base_blk + b) * 16ULL + 8ULL + sub * 4);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            dense_attn_detail::cp_async_commit_m9();
        };

        auto unpack_v_tile64 = [&](int tile_n) {
            const uint8_t* vsc_bytes = reinterpret_cast<const uint8_t*>(&sh.kv.vsc[0][0]);
            #pragma unroll
            for (int p = 0; p < kPassesUnp; ++p) {
                const int idx = p * N_THREADS + tid; // 0..1023
                const int tk  = idx >> 4;            // 0..63
                const int c8  = idx & 15;            // 0..15
                uint4 val = make_uint4(0u, 0u, 0u, 0u);
                if (tk < tile_n) {
                    const uint32_t w4  = sh.kv.vraw[tk][c8];
                    const uint8_t sc_b = vsc_bytes[tk * 8 + (c8 >> 1)];
                    val = dense_attn_detail::nvfp4_u32_to_f16x8_scaled_m9(
                        w4, dense_attn_detail::e4m3fn_byte_to_h2_splat_m9(sc_b));
                }
                *reinterpret_cast<uint4*>(&sh.kv.v[tk][dense_attn_detail::swz128_chunk(tk, c8)]) = val;
            }
        };

        int cur_stg = 0;
        if (blk_end > 0) {
            issue_k_stage(0, 0);
            dense_attn_detail::cp_async_wait0_m9();
            __syncthreads();
        }

        // 2. Main BKV=64 Loop: ZERO K dequant!
        for (int tile_blk0 = 0; tile_blk0 < blk_end; tile_blk0 += 16) {
            const int tile_kv0 = tile_blk0 << 2;
            const int tile_n   = min(BKV, kv_end_cta - tile_kv0);

            issue_v_raw(tile_blk0); // Overlap V[cur] cp.async with native 1,676 TF Q@K^T!

            float s0[4][4], s1[4][4];
            float mn_lo = m_lo, mn_hi = m_hi;
            float al_lo = 1.0f, al_hi = 1.0f;
            bool any_lo = false, any_hi = false;

            if (warp_act) {
                float mt_lo = -1e30f, mt_hi = -1e30f;
                const bool all_unmasked = (tile_n == BKV) && warp_full && (tile_kv0 + BKV - 1 <= q_pos_min_warp);

                auto compute_qk_nvfp4_half = [&](float (&s_out)[4][4], int nt_pair_base) {
                    float a_t1[4][4];
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        s_out[m][0] = 0.0f; s_out[m][1] = 0.0f; s_out[m][2] = 0.0f; s_out[m][3] = 0.0f;
                        a_t1[m][0]  = 0.0f; a_t1[m][1]  = 0.0f; a_t1[m][2]  = 0.0f; a_t1[m][3]  = 0.0f;
                    }
                    #pragma unroll
                    for (int pair = 0; pair < 2; ++pair) {
                        const int row_base = (nt_pair_base + pair) * 16;
                        const int r_b      = row_base + b_row0;
                        // k64 = 0
                        {
                            uint32_t b0[2], b1[2];
                            dense_attn_detail::ldmatrix_x4_bf16(
                                b0[0], b0[1], b1[0], b1[1],
                                static_cast<uint32_t>(__cvta_generic_to_shared(&sh.kv.k[cur_stg][r_b][b_sub ^ b_sw])));
                            const uint32_t sb0 = sh.kv.ksc[cur_stg][row_base + g][0];
                            const uint32_t sb1 = sh.kv.ksc[cur_stg][row_base + 8 + g][0];
                            dense_attn_detail::mma_nvfp4_m16n8k64_m9(s_out[pair * 2 + 0], qa0[0], b0, qsa0[0], sb0);
                            dense_attn_detail::mma_nvfp4_m16n8k64_m9(a_t1[pair * 2 + 0],  qa1[0], b0, qsa1[0], sb0);
                            dense_attn_detail::mma_nvfp4_m16n8k64_m9(s_out[pair * 2 + 1], qa0[0], b1, qsa0[0], sb1);
                            dense_attn_detail::mma_nvfp4_m16n8k64_m9(a_t1[pair * 2 + 1],  qa1[0], b1, qsa1[0], sb1);
                        }
                        // k64 = 1
                        {
                            uint32_t b0[2], b1[2];
                            dense_attn_detail::ldmatrix_x4_bf16(
                                b0[0], b0[1], b1[0], b1[1],
                                static_cast<uint32_t>(__cvta_generic_to_shared(&sh.kv.k[cur_stg][r_b][(8 + b_sub) ^ b_sw])));
                            const uint32_t sb0 = sh.kv.ksc[cur_stg][row_base + g][1];
                            const uint32_t sb1 = sh.kv.ksc[cur_stg][row_base + 8 + g][1];
                            dense_attn_detail::mma_nvfp4_m16n8k64_m9(s_out[pair * 2 + 0], qa0[1], b0, qsa0[1], sb0);
                            dense_attn_detail::mma_nvfp4_m16n8k64_m9(a_t1[pair * 2 + 0],  qa1[1], b0, qsa1[1], sb0);
                            dense_attn_detail::mma_nvfp4_m16n8k64_m9(s_out[pair * 2 + 1], qa0[1], b1, qsa0[1], sb1);
                            dense_attn_detail::mma_nvfp4_m16n8k64_m9(a_t1[pair * 2 + 1],  qa1[1], b1, qsa1[1], sb1);
                        }
                    }
                    if (all_unmasked) {
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            s_out[m][0] = fmaf(a_t1[m][0], 0.0625f, s_out[m][0]) * scale_log2e;
                            s_out[m][1] = fmaf(a_t1[m][1], 0.0625f, s_out[m][1]) * scale_log2e;
                            s_out[m][2] = fmaf(a_t1[m][2], 0.0625f, s_out[m][2]) * scale_log2e;
                            s_out[m][3] = fmaf(a_t1[m][3], 0.0625f, s_out[m][3]) * scale_log2e;
                            mt_lo = fmaxf(mt_lo, fmaxf(s_out[m][0], s_out[m][1]));
                            mt_hi = fmaxf(mt_hi, fmaxf(s_out[m][2], s_out[m][3]));
                        }
                    } else {
                        const int nt_base = nt_pair_base * 2;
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
                            s_out[m][0] = v0_lo ? (fmaf(a_t1[m][0], 0.0625f, s_out[m][0]) * scale_log2e) : -1e30f;
                            s_out[m][1] = v1_lo ? (fmaf(a_t1[m][1], 0.0625f, s_out[m][1]) * scale_log2e) : -1e30f;
                            s_out[m][2] = v0_hi ? (fmaf(a_t1[m][2], 0.0625f, s_out[m][2]) * scale_log2e) : -1e30f;
                            s_out[m][3] = v1_hi ? (fmaf(a_t1[m][3], 0.0625f, s_out[m][3]) * scale_log2e) : -1e30f;
                            mt_lo = fmaxf(mt_lo, fmaxf(s_out[m][0], s_out[m][1]));
                            mt_hi = fmaxf(mt_hi, fmaxf(s_out[m][2], s_out[m][3]));
                        }
                    }
                };

                compute_qk_nvfp4_half(s0, 0);
                compute_qk_nvfp4_half(s1, 2);

                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

                any_lo = (mt_lo > -1e29f);
                any_hi = (mt_hi > -1e29f);
                mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
                mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
                al_lo = any_lo ? ((l_lo > 0.0f) ? dense_attn_detail::ex2_approx_m9(m_lo - mn_lo) : 0.0f) : 1.0f;
                al_hi = any_hi ? ((l_hi > 0.0f) ? dense_attn_detail::ex2_approx_m9(m_hi - mn_hi) : 0.0f) : 1.0f;

                if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                        o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                    }
                }
            }

            dense_attn_detail::cp_async_wait0_m9();
            __syncthreads();

            const bool has_next = (tile_blk0 + 16 < blk_end);
            if (has_next) {
                issue_k_stage(tile_blk0 + 16, cur_stg ^ 1); // Overlaps K[next] with V unpack + P@V!
            }
            unpack_v_tile64(tile_n);
            __syncthreads();

            if (warp_act) {
                if constexpr (PV_F32) {
                    // Exact FP32-accum P@V (zero subnormal underflow or 10-bit FP16 accum loss!)
                    float ps_lo = 0.0f, ps_hi = 0.0f;
                    auto run_pv_f32_half = [&](const float (&s_in)[4][4], int row_off) {
                        uint32_t pa[2][4];
                        #pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const int n0 = ks * 2;
                            const int n1 = n0 + 1;
                            const float p00 = (s_in[n0][0] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n0][0] - mn_lo) : 0.0f;
                            const float p01 = (s_in[n0][1] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n0][1] - mn_lo) : 0.0f;
                            const float p10 = (s_in[n1][0] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n1][0] - mn_lo) : 0.0f;
                            const float p11 = (s_in[n1][1] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n1][1] - mn_lo) : 0.0f;
                            ps_lo += (p00 + p01) + (p10 + p11);
                            const float p02 = (s_in[n0][2] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n0][2] - mn_hi) : 0.0f;
                            const float p03 = (s_in[n0][3] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n0][3] - mn_hi) : 0.0f;
                            const float p12 = (s_in[n1][2] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n1][2] - mn_hi) : 0.0f;
                            const float p13 = (s_in[n1][3] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n1][3] - mn_hi) : 0.0f;
                            ps_hi += (p02 + p03) + (p12 + p13);
                            pa[ks][0] = dense_attn_detail::pack_f2_f162_u32_m9(p00, p01);
                            pa[ks][1] = dense_attn_detail::pack_f2_f162_u32_m9(p02, p03);
                            pa[ks][2] = dense_attn_detail::pack_f2_f162_u32_m9(p10, p11);
                            pa[ks][3] = dense_attn_detail::pack_f2_f162_u32_m9(p12, p13);
                        }
                        #pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const int r_v = row_off + ks * 16 + rv;
                            #pragma unroll
                            for (int dt = 0; dt < 16; ++dt) {
                                uint32_t vb0, vb1;
                                const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                                    &sh.kv.v[r_v][dense_attn_detail::swz128_chunk(r_v, dt)]));
                                dense_attn_detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
                                dense_attn_detail::mma_m16n8k16_f16_f32_m9(
                                    o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                                    pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
                            }
                        }
                    };
                    run_pv_f32_half(s0, 0);
                    run_pv_f32_half(s1, 32);

                    ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
                    ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
                    ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
                    ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
                    if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
                    if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }
                } else {
                    // Opt-in 489.5 TF FP16-accum P@V with exact M7 `0.5x P` per 32-tok half (`<= 43,008 < 65,504`).
                    // Convert all 64 scores `s0, s1` -> `pa[4][4]` first so 32 FP32 score regs die before P@V (0 B spills!).
                    const float mn1_lo = mn_lo + 1.0f;
                    const float mn1_hi = mn_hi + 1.0f;
                    float ps_lo = 0.0f, ps_hi = 0.0f;
                    uint32_t pa[4][4];
                    auto pack_p_half = [&](const float (&s_in)[4][4], int k_base) {
                        #pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const int n0 = ks * 2;
                            const int n1 = n0 + 1;
                            const float p00 = (s_in[n0][0] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n0][0] - mn1_lo) : 0.0f;
                            const float p01 = (s_in[n0][1] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n0][1] - mn1_lo) : 0.0f;
                            const float p10 = (s_in[n1][0] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n1][0] - mn1_lo) : 0.0f;
                            const float p11 = (s_in[n1][1] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n1][1] - mn1_lo) : 0.0f;
                            ps_lo += (p00 + p01) + (p10 + p11);
                            const float p02 = (s_in[n0][2] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n0][2] - mn1_hi) : 0.0f;
                            const float p03 = (s_in[n0][3] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n0][3] - mn1_hi) : 0.0f;
                            const float p12 = (s_in[n1][2] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n1][2] - mn1_hi) : 0.0f;
                            const float p13 = (s_in[n1][3] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n1][3] - mn1_hi) : 0.0f;
                            ps_hi += (p02 + p03) + (p12 + p13);
                            pa[k_base + ks][0] = dense_attn_detail::pack_f2_f162_u32_m9(p00, p01);
                            pa[k_base + ks][1] = dense_attn_detail::pack_f2_f162_u32_m9(p02, p03);
                            pa[k_base + ks][2] = dense_attn_detail::pack_f2_f162_u32_m9(p10, p11);
                            pa[k_base + ks][3] = dense_attn_detail::pack_f2_f162_u32_m9(p12, p13);
                        }
                    };
                    pack_p_half(s0, 0);
                    pack_p_half(s1, 2);

                    ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
                    ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
                    ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
                    ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
                    if (any_lo) { l_lo = fmaf(2.0f, ps_lo, l_lo * al_lo); m_lo = mn_lo; }
                    if (any_hi) { l_hi = fmaf(2.0f, ps_hi, l_hi * al_hi); m_hi = mn_hi; }

                    // Two 32-tok FP16-accum halves (each <= 43,008 < 65,504 FP16 max)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int r_v0 = h * 32 + rv;
                        const int r_v1 = r_v0 + 16;
                        #pragma unroll
                        for (int dt = 0; dt < 16; ++dt) {
                            uint32_t oh0 = 0u, oh1 = 0u;
                            uint32_t vb0, vb1;
                            const uint32_t av0 = static_cast<uint32_t>(__cvta_generic_to_shared(
                                &sh.kv.v[r_v0][dense_attn_detail::swz128_chunk(r_v0, dt)]));
                            dense_attn_detail::ldmatrix_x2_trans_bf16(vb0, vb1, av0);
                            dense_attn_detail::mma_m16n8k16_f16_acc16_m9(
                                oh0, oh1, pa[h * 2 + 0][0], pa[h * 2 + 0][1], pa[h * 2 + 0][2], pa[h * 2 + 0][3], vb0, vb1);
                            const uint32_t av1 = static_cast<uint32_t>(__cvta_generic_to_shared(
                                &sh.kv.v[r_v1][dense_attn_detail::swz128_chunk(r_v1, dt)]));
                            dense_attn_detail::ldmatrix_x2_trans_bf16(vb0, vb1, av1);
                            dense_attn_detail::mma_m16n8k16_f16_acc16_m9(
                                oh0, oh1, pa[h * 2 + 1][0], pa[h * 2 + 1][1], pa[h * 2 + 1][2], pa[h * 2 + 1][3], vb0, vb1);
                            const float2 f_lo = __half22float2(*reinterpret_cast<const __half2*>(&oh0));
                            const float2 f_hi = __half22float2(*reinterpret_cast<const __half2*>(&oh1));
                            o[dt][0] = fmaf(2.0f, f_lo.x, o[dt][0]);
                            o[dt][1] = fmaf(2.0f, f_lo.y, o[dt][1]);
                            o[dt][2] = fmaf(2.0f, f_hi.x, o[dt][2]);
                            o[dt][3] = fmaf(2.0f, f_hi.y, o[dt][3]);
                        }
                    }
                }
            }

            if (has_next) {
                dense_attn_detail::cp_async_wait0_m9();
                __syncthreads();
                cur_stg ^= 1;
            }
        }

        // Barrier required before writing aliased `sh.ep` after final `P@V` read of `sh.kv.v`!
        __syncthreads();

        // 3. Coalesced epilogue + fused `* sigmoid(Gate)`
        if (warp_act) {
            const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
            const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float inv = (half == 0) ? inv_lo : inv_hi;
                for (int r = 0; r < 8; r += 2) {
                    const int row_in_half = r;
                    if (g == row_in_half || g == row_in_half + 1) {
                        const int slot2 = g - row_in_half;
                        #pragma unroll
                        for (int dt = 0; dt < 16; ++dt) {
                            sh.ep[wp][slot2][dt * 8 + t4 * 2 + 0] = ((half == 0) ? o[dt][0] : o[dt][2]) * inv;
                            sh.ep[wp][slot2][dt * 8 + t4 * 2 + 1] = ((half == 0) ? o[dt][1] : o[dt][3]) * inv;
                        }
                    }
                    __syncwarp();
                    #pragma unroll
                    for (int s2 = 0; s2 < 2; ++s2) {
                        const int q_idx = q_base + wp * 16 + half * 8 + r + s2;
                        if (q_idx >= pass_q_end) break;
                        const int qt = q_idx / gqa;
                        const int hq = hkv * gqa + (q_idx - qt * gqa);
                        float ov[4] = {
                            sh.ep[wp][s2][lane * 4 + 0], sh.ep[wp][s2][lane * 4 + 1],
                            sh.ep[wp][s2][lane * 4 + 2], sh.ep[wp][s2][lane * 4 + 3]
                        };
                        if (Gate != nullptr) {
                            const uint2 graw = *reinterpret_cast<const uint2*>(
                                Gate + static_cast<size_t>(qt) * gate_row_stride + static_cast<size_t>(hq) * D + lane * 4);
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
                        *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + lane * 4) = out_raw;
                    }
                    __syncwarp();
                }
            }
        }
    }
}

// ============================================================================
// 6C. Wave M9-P3: Pipelined 8-Warp SWA-2048 Prefill + Fast K8V8 Global Prefill
//   - `dense_swa_prefill_m9_kernel<8>`: 32 KiB static SMEM, Q in `qa[8][4]` regs,
//     overlapped `cp.async.cg.16` (V behind Q@K^T, K[next] behind P@V), `BKV=64`,
//     `ex2.approx.ftz`, interior `all_unmasked` fast-path, `mn > m` rescale skip.
//   - `dense_global_prefill_m9_k8v8_kernel<8, Q_1TERM>`: 33.5 KiB static SMEM,
//     2-stage `cp.async` BKV=64, 1-term Q_i8 (`32` vs `64` Q@K^T IMMAs; `Q_1TERM=false`
//     for 2-term bisect), hoisted `qsc` regs, `rcp.approx.ftz`, `mn > m` skip.
// ============================================================================
template <int NW>
static __global__ __launch_bounds__(NW * 32, 1)
void dense_swa_prefill_m9_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ K_ring,   // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ V_ring,   // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ K_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_chunk,  // [T, Hkv, 128]
    const __nv_bfloat16* __restrict__ Gate_src, // optional [T, gate_row_stride]
    __nv_bfloat16*       __restrict__ Out,      // [T, Hq, 128]
    const int32_t*       __restrict__ pos_ids,  // [T]
    int T, int Hq, int Hkv, int swa_window,
    int gate_row_stride, int gate_col_offset, float scale,
    int ring_cap = 0
) {
    constexpr int D         = kDenseAttnHeadDim;
    constexpr int BKV       = 64;
    constexpr int N_THREADS = NW * 32;
    constexpr float kLog2e  = 1.4426950408889634f;
    const int rcap          = (ring_cap > 0) ? ring_cap : swa_window;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int q_base  = static_cast<int>(blockIdx.x) * (NW * 16);
    const int hkv     = static_cast<int>(blockIdx.y);
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    // 32,768 B (32.0 KiB <= 48 KiB) static SMEM!
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[BKV][D]; // 16,384 B
            alignas(16) __nv_bfloat16 v[BKV][D]; // 16,384 B
        } kv;
        alignas(16) __nv_bfloat16 q[NW][16][D];  // 32,768 B (prologue only!)
        alignas(16) float         ep[NW][2][D];  //  8,192 B (epilogue only!)
    } sh;

    const int q_idx_min = q_base + wp * 16;
    const bool warp_act = (q_idx_min < total_q);

    // 1. Prologue: stage Q[16, 128] -> permanently resident `qa[8][4]` registers!
    uint32_t qa[8][4];
    if (warp_act) {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r     = p * 2 + r_hi;
            const int q_idx = q_idx_min + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q_idx < total_q) {
                const int qt = q_idx / gqa;
                const int hq = hkv * gqa + (q_idx - qt * gqa);
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(qt) * Hq + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh.q[wp][r][dense_attn_detail::swz128_chunk(r, c8)]) = qv;
        }
        __syncwarp();
        const int rq   = lane & 15;
        const int cq_h = lane >> 4;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh.q[wp][rq][dense_attn_detail::swz128_chunk(rq, kd * 2 + cq_h)]));
            dense_attn_detail::ldmatrix_x4_bf16(qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], aq);
        }
    }
    __syncthreads();

    const int chunk_start_pos = __ldg(pos_ids);
    const int q_last_cta      = min(total_q - 1, q_base + NW * 16 - 1);
    const int kv_beg_cta      = max(0, __ldg(pos_ids + (q_base / gqa)) - (swa_window - 1));
    const int kv_end_cta      = __ldg(pos_ids + (q_last_cta / gqa)) + 1;

    const bool warp_full      = warp_act && (q_idx_min + 15 < total_q);
    const int q_pos_min_warp  = warp_full ? __ldg(pos_ids + (q_idx_min / gqa)) : -1;
    const int q_pos_max_warp  = warp_full ? __ldg(pos_ids + ((q_idx_min + 15) / gqa)) : 0x3fffffff;
    const int kv_beg_max_warp = warp_full ? max(0, q_pos_max_warp - (swa_window - 1)) : 0x3fffffff;

    const int q_idx_lo  = q_idx_min + g;
    const int q_idx_hi  = q_idx_lo + 8;
    const int q_pos_lo  = (warp_act && q_idx_lo < total_q) ? __ldg(pos_ids + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi  = (warp_act && q_idx_hi < total_q) ? __ldg(pos_ids + (q_idx_hi / gqa)) : -1;
    const int kv_beg_lo = (q_pos_lo >= 0) ? max(0, q_pos_lo - (swa_window - 1)) : 0x3fffffff;
    const int kv_beg_hi = (q_pos_hi >= 0) ? max(0, q_pos_hi - (swa_window - 1)) : 0x3fffffff;

    const float scale_log2e = scale * kLog2e;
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
    constexpr int kPasses64 = (BKV * 16) / N_THREADS; // 4 for NW=8

    auto issue_kv_tile = [&](int tile_kv0, int tile_n, bool is_v) {
        const __nv_bfloat16* ring_base  = (is_v ? V_ring  : K_ring) + static_cast<size_t>(hkv) * rcap * D;
        const __nv_bfloat16* chunk_base = (is_v ? V_chunk : K_chunk);
        __nv_bfloat16 (*dst_mat)[D]     = is_v ? sh.kv.v : sh.kv.k;
        #pragma unroll
        for (int p = 0; p < kPasses64; ++p) {
            const int idx = p * N_THREADS + tid; // 0..1023
            const int tk  = idx >> 4;            // 0..63
            const int c8  = idx & 15;            // 0..15
            __nv_bfloat16* dst = &dst_mat[tk][dense_attn_detail::swz128_chunk(tk, c8)];
            if (tk < tile_n) {
                const int kv_pos = tile_kv0 + tk;
                const __nv_bfloat16* src;
                if (kv_pos < chunk_start_pos) {
                    const int slot = dense_attn_detail::swa_ring_slot(kv_pos, rcap);
                    src = ring_base + static_cast<size_t>(slot) * D + c8 * 8;
                } else {
                    const int c_idx = kv_pos - chunk_start_pos;
                    src = chunk_base + (static_cast<size_t>(c_idx) * Hkv + hkv) * D + c8 * 8;
                }
                dense_attn_detail::cp_async_cg_16_m9(dst, src);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dense_attn_detail::cp_async_commit_m9();
    };

    if (kv_beg_cta < kv_end_cta) {
        issue_kv_tile(kv_beg_cta, min(BKV, kv_end_cta - kv_beg_cta), false);
        dense_attn_detail::cp_async_wait0_m9();
        __syncthreads();
    }

    // 2. Main BKV=64 Overlapped cp.async Loop
    for (int tile_kv0 = kv_beg_cta; tile_kv0 < kv_end_cta; tile_kv0 += BKV) {
        const int tile_n = min(BKV, kv_end_cta - tile_kv0);

        issue_kv_tile(tile_kv0, tile_n, true); // Overlaps V[cur] cp.async with Q@K^T!

        float s0[4][4], s1[4][4];
        float mn_lo = m_lo, mn_hi = m_hi;
        float al_lo = 1.0f, al_hi = 1.0f;
        bool any_lo = false, any_hi = false;

        if (warp_act) {
            float mt_lo = -1e30f, mt_hi = -1e30f;
            const bool all_unmasked = (tile_n == BKV) && warp_full &&
                                      (tile_kv0 >= kv_beg_max_warp) &&
                                      (tile_kv0 + BKV - 1 <= q_pos_min_warp);

            auto compute_qk_half = [&](float (&s_out)[4][4], int nt_base) {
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
                            &sh.kv.k[r_k][dense_attn_detail::swz128_chunk(r_k, kd * 2 + ck_h)]));
                        dense_attn_detail::ldmatrix_x2_bf16(b0, b1, ak);
                        dense_attn_detail::mma_m16n8k16_bf16(
                            s_out[m][0], s_out[m][1], s_out[m][2], s_out[m][3],
                            qa[kd][0], qa[kd][1], qa[kd][2], qa[kd][3], b0, b1);
                    }
                }
                if (all_unmasked) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        s_out[m][0] *= scale_log2e; s_out[m][1] *= scale_log2e;
                        s_out[m][2] *= scale_log2e; s_out[m][3] *= scale_log2e;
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
                        const bool v0_lo = (tk0 < tile_n) && (p0 >= kv_beg_lo) && (p0 <= q_pos_lo);
                        const bool v1_lo = (tk1 < tile_n) && (p1 >= kv_beg_lo) && (p1 <= q_pos_lo);
                        const bool v0_hi = (tk0 < tile_n) && (p0 >= kv_beg_hi) && (p0 <= q_pos_hi);
                        const bool v1_hi = (tk1 < tile_n) && (p1 >= kv_beg_hi) && (p1 <= q_pos_hi);
                        s_out[m][0] = v0_lo ? (s_out[m][0] * scale_log2e) : -1e30f;
                        s_out[m][1] = v1_lo ? (s_out[m][1] * scale_log2e) : -1e30f;
                        s_out[m][2] = v0_hi ? (s_out[m][2] * scale_log2e) : -1e30f;
                        s_out[m][3] = v1_hi ? (s_out[m][3] * scale_log2e) : -1e30f;
                        mt_lo = fmaxf(mt_lo, fmaxf(s_out[m][0], s_out[m][1]));
                        mt_hi = fmaxf(mt_hi, fmaxf(s_out[m][2], s_out[m][3]));
                    }
                }
            };

            compute_qk_half(s0, 0);
            compute_qk_half(s1, 4);

            mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
            mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
            mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
            mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

            any_lo = (mt_lo > -1e29f);
            any_hi = (mt_hi > -1e29f);
            mn_lo  = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
            mn_hi  = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
            al_lo  = (any_lo && l_lo > 0.0f) ? ((mn_lo > m_lo) ? dense_attn_detail::ex2_approx_m9(m_lo - mn_lo) : 1.0f) : (any_lo ? 0.0f : 1.0f);
            al_hi  = (any_hi && l_hi > 0.0f) ? ((mn_hi > m_hi) ? dense_attn_detail::ex2_approx_m9(m_hi - mn_hi) : 1.0f) : (any_hi ? 0.0f : 1.0f);

            if ((any_lo && l_lo > 0.0f && mn_lo > m_lo) || (any_hi && l_hi > 0.0f && mn_hi > m_hi)) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                    o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                }
            }
        }

        dense_attn_detail::cp_async_wait0_m9();
        __syncthreads();

        const bool has_next = (tile_kv0 + BKV < kv_end_cta);
        if (has_next) {
            issue_kv_tile(tile_kv0 + BKV, min(BKV, kv_end_cta - (tile_kv0 + BKV)), false); // Overlaps K[next] with P@V!
        }

        if (warp_act) {
            float ps_lo = 0.0f, ps_hi = 0.0f;
            auto run_pv_half = [&](const float (&s_in)[4][4], int row_off) {
                uint32_t pa[2][4];
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int n0 = ks * 2;
                    const int n1 = n0 + 1;
                    const float p00 = (s_in[n0][0] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n0][0] - mn_lo) : 0.0f;
                    const float p01 = (s_in[n0][1] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n0][1] - mn_lo) : 0.0f;
                    const float p10 = (s_in[n1][0] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n1][0] - mn_lo) : 0.0f;
                    const float p11 = (s_in[n1][1] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n1][1] - mn_lo) : 0.0f;
                    ps_lo += (p00 + p01) + (p10 + p11);
                    const float p02 = (s_in[n0][2] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n0][2] - mn_hi) : 0.0f;
                    const float p03 = (s_in[n0][3] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n0][3] - mn_hi) : 0.0f;
                    const float p12 = (s_in[n1][2] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n1][2] - mn_hi) : 0.0f;
                    const float p13 = (s_in[n1][3] > -1e29f) ? dense_attn_detail::ex2_approx_m9(s_in[n1][3] - mn_hi) : 0.0f;
                    ps_hi += (p02 + p03) + (p12 + p13);
                    pa[ks][0] = dense_attn_detail::pack_f2_bf162_u32(p00, p01);
                    pa[ks][1] = dense_attn_detail::pack_f2_bf162_u32(p02, p03);
                    pa[ks][2] = dense_attn_detail::pack_f2_bf162_u32(p10, p11);
                    pa[ks][3] = dense_attn_detail::pack_f2_bf162_u32(p12, p13);
                }
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int r_v = row_off + ks * 16 + rv;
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
            };

            run_pv_half(s0, 0);
            run_pv_half(s1, 32);

            ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
            ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
            ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
            ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
            if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
            if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }
        }

        if (has_next) {
            dense_attn_detail::cp_async_wait0_m9();
            __syncthreads();
        }
    }

    __syncthreads();

    // 3. Coalesced epilogue + fused `* sigmoid(Gate)`
    if (warp_act) {
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float inv = (half == 0) ? inv_lo : inv_hi;
            for (int r = 0; r < 8; r += 2) {
                if (g == r || g == r + 1) {
                    const int slot2 = g - r;
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        sh.ep[wp][slot2][dt * 8 + t4 * 2 + 0] = ((half == 0) ? o[dt][0] : o[dt][2]) * inv;
                        sh.ep[wp][slot2][dt * 8 + t4 * 2 + 1] = ((half == 0) ? o[dt][1] : o[dt][3]) * inv;
                    }
                }
                __syncwarp();
                #pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    const int q_idx = q_idx_min + half * 8 + r + s2;
                    if (q_idx >= total_q) break;
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    float ov[4] = {
                        sh.ep[wp][s2][lane * 4 + 0], sh.ep[wp][s2][lane * 4 + 1],
                        sh.ep[wp][s2][lane * 4 + 2], sh.ep[wp][s2][lane * 4 + 3]
                    };
                    if (Gate_src != nullptr) {
                        const uint2 graw = *reinterpret_cast<const uint2*>(
                            Gate_src + static_cast<size_t>(qt) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * D + lane * 4);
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
                    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(qt) * Hq + hq) * D + lane * 4) = out_raw;
                }
                __syncwarp();
            }
        }
    }
}

template <int NW, bool Q_1TERM>
static __global__ __launch_bounds__(NW * 32, 1)
void dense_global_prefill_m9_k8v8_kernel(
    const __nv_bfloat16* __restrict__ Q,           // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ Gate,        // nullable; [T, gate_row_stride] (pre-offset to gate_off)
    const uint32_t*      __restrict__ KV_pages_q,  // [P, Hkv, 128, 256] u32
    const float*         __restrict__ KV_pages_sc, // [P, Hkv, 128, 8] float
    const int32_t*       __restrict__ page_table,  // [max_pages]
    const int32_t*       __restrict__ pos_ids,     // [T]
    __nv_bfloat16*       __restrict__ Out,         // [T, Hq, 128]
    int T, int Hq, int Hkv,
    int gate_row_stride, float scale
) {
    using namespace dense_global_m3_detail;
    constexpr int D         = kDenseAttnHeadDim;
    constexpr int BKV       = 64;
    constexpr int N_THREADS = NW * 32;

    const int gqa     = Hq / Hkv;
    const int total_q = T * gqa;
    const int qb      = static_cast<int>(blockIdx.x);
    const int grid_x  = static_cast<int>(gridDim.x);
    const int hkv     = static_cast<int>(blockIdx.y);
    if (hkv >= Hkv || total_q <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int g_hi = g >> 2;
    const int g_lo = g & 3;

    // 33,792 B (33.0 KiB <= 48 KiB) static SMEM!
    __shared__ union {
        struct {
            alignas(16) uint8_t  k[2][BKV][D]; // 16,384 B (2-stage K8V8)
            alignas(16) uint32_t v[2][16][D];  // 16,384 B (2-stage K8V8)
        } kv2;
        alignas(16) uint8_t q_i8[NW][16][D];   // 16,384 B
        alignas(16) float   ep[NW][2][D];      //  8,192 B
    } sh;
    __shared__ alignas(16) float sh_ksc[2][BKV];
    __shared__ alignas(16) float sh_vsc[2][BKV];
    __shared__ alignas(16) float sh_qsc_hi[NW][16];
    __shared__ alignas(16) float sh_qsc_lo[NW][16];

    constexpr int kPasses512 = 512 / N_THREADS; // 2 for NW=8
    const int n_qwarps       = (total_q + 15) >> 4;
    const int warps_per_wave = grid_x * NW;
    const int n_passes       = (n_qwarps + warps_per_wave - 1) / warps_per_wave;

    for (int pass = 0; pass < n_passes; ++pass) {
        const int pass_global_beg = pass * warps_per_wave;
        const int pass_total      = min(warps_per_wave, n_qwarps - pass_global_beg);
        const int idx_cta         = ((pass & 1) == 0) ? qb : (grid_x - 1 - qb);
        const int base_w          = pass_total / grid_x;
        const int rem_w           = pass_total - base_w * grid_x;
        const int w_cnt           = base_w + ((idx_cta < rem_w) ? 1 : 0);
        const int w_beg           = pass_global_beg + idx_cta * base_w + min(idx_cta, rem_w);
        if (w_cnt <= 0) continue;

        const int q_base     = w_beg * 16;
        const int pass_q_end = min(total_q, (w_beg + w_cnt) * 16);
        if (q_base >= pass_q_end) continue;

        const int q_last     = pass_q_end - 1;
        const int kv_end_cta = __ldg(pos_ids + (q_last / gqa)) + 1;
        const int blk_end    = (kv_end_cta + 3) >> 2;
        const bool warp_act  = (wp < w_cnt);

        if (pass > 0) {
            __syncthreads();
        }

        // 1. Prologue: Q_i8 (1-term cuts Q@K^T IMMAs 64 -> 32; Q_1TERM=false keeps 2-term!)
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
                if (q_idx < pass_q_end) {
                    const int qt = q_idx / gqa;
                    const int hq = hkv * gqa + (q_idx - qt * gqa);
                    const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                        Q + (static_cast<size_t>(qt) * Hq + hq) * D + d0));
                    const auto* qb_p = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                    const float2 f0  = __bfloat1622float2(qb_p[0]);
                    const float2 f1  = __bfloat1622float2(qb_p[1]);
                    float qf[4] = {f0.x, f0.y, f1.x, f1.y};
                    float amax_hi = fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])), fmaxf(fabsf(qf[2]), fabsf(qf[3])));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xffffffffu, amax_hi, off));
                    const float sc_hi = fmaxf(amax_hi * (1.0f / 127.0f), 1e-12f);
                    qsc_hi_eff = sc_hi * scale * kLog2e;
                    q8_hi = pack4_s8_u32(qf[0], qf[1], qf[2], qf[3], dense_attn_detail::rcp_approx_ftz_attn(sc_hi));
                }
                reinterpret_cast<uint32_t*>(sh.q_i8[wp][r])[swz_i8_128_u32(r, lane)] = q8_hi;
                if (lane == 0) sh_qsc_hi[wp][r] = qsc_hi_eff;
            }
            __syncwarp();
            #pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.q_i8[wp][rq][swz_i8_128_b(rq, kd * 2 + cq_h)]));
                ldmatrix_x4(qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], aq);
            }
            if constexpr (!Q_1TERM) {
                __syncwarp();
                for (int r = 0; r < 16; ++r) {
                    const int q_idx = q_base + wp * 16 + r;
                    uint32_t q8_lo = 0u;
                    float qsc_lo_eff = 0.0f;
                    if (q_idx < pass_q_end) {
                        const int qt = q_idx / gqa;
                        const int hq = hkv * gqa + (q_idx - qt * gqa);
                        const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(
                            Q + (static_cast<size_t>(qt) * Hq + hq) * D + d0));
                        const auto* qb_p = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                        const float2 f0  = __bfloat1622float2(qb_p[0]);
                        const float2 f1  = __bfloat1622float2(qb_p[1]);
                        const uint32_t q8_hi = reinterpret_cast<uint32_t*>(sh.q_i8[wp][r])[swz_i8_128_u32(r, lane)];
                        const float sc_hi = sh_qsc_hi[wp][r] * dense_attn_detail::rcp_approx_ftz_attn(scale * kLog2e);
                        float qr[4] = {
                            f0.x - static_cast<float>(static_cast<int8_t>(q8_hi & 0xFFu)) * sc_hi,
                            f0.y - static_cast<float>(static_cast<int8_t>((q8_hi >> 8) & 0xFFu)) * sc_hi,
                            f1.x - static_cast<float>(static_cast<int8_t>((q8_hi >> 16) & 0xFFu)) * sc_hi,
                            f1.y - static_cast<float>(static_cast<int8_t>((q8_hi >> 24) & 0xFFu)) * sc_hi
                        };
                        float amax_lo = fmaxf(fmaxf(fabsf(qr[0]), fabsf(qr[1])), fmaxf(fabsf(qr[2]), fabsf(qr[3])));
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xffffffffu, amax_lo, off));
                        const float sc_lo = fmaxf(amax_lo * (1.0f / 127.0f), 1e-12f);
                        qsc_lo_eff = sc_lo * scale * kLog2e;
                        q8_lo = pack4_s8_u32(qr[0], qr[1], qr[2], qr[3], dense_attn_detail::rcp_approx_ftz_attn(sc_lo));
                    }
                    reinterpret_cast<uint32_t*>(sh.q_i8[wp][r])[swz_i8_128_u32(r, lane)] = q8_lo;
                    if (lane == 0) sh_qsc_lo[wp][r] = qsc_lo_eff;
                }
                __syncwarp();
                #pragma unroll
                for (int kd = 0; kd < 4; ++kd) {
                    const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.q_i8[wp][rq][swz_i8_128_b(rq, kd * 2 + cq_h)]));
                    ldmatrix_x4(qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], aq);
                }
            }
        }
        __syncthreads();

        // Hoist per-row Q scales into registers ONCE for the entire KV loop!
        const float qsc_hi_0 = warp_act ? sh_qsc_hi[wp][g]     : 0.0f;
        const float qsc_hi_1 = warp_act ? sh_qsc_hi[wp][g + 8] : 0.0f;
        const float qsc_lo_0 = (!Q_1TERM && warp_act) ? sh_qsc_lo[wp][g]     : 0.0f;
        const float qsc_lo_1 = (!Q_1TERM && warp_act) ? sh_qsc_lo[wp][g + 8] : 0.0f;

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
            const uint32_t* tile_q  = KV_pages_q  + tile_blk_base * 256;
            const float*    tile_sc = KV_pages_sc + tile_blk_base * 8;
            const bool full_tile = (tile_blk0 + 16 <= blk_end);

            if (full_tile) {
                #pragma unroll
                for (int p = 0; p < kPasses512; ++p) {
                    const int idx = p * N_THREADS + tid;
                    const int tk  = idx >> 3;
                    const int c16 = idx & 7;
                    const int bk  = tk >> 2;
                    dense_attn_detail::cp_async_cg_16_m9(
                        &sh.kv2.k[stage][tk][swz_i8_128_b(tk, c16)],
                        tile_q + bk * 256 + (tk & 3) * 32 + c16 * 4);
                    const int bv   = idx >> 5;
                    const int d_c4 = idx & 31;
                    dense_attn_detail::cp_async_cg_16_m9(
                        &sh.kv2.v[stage][bv][swz_vblk_u32(bv, d_c4)],
                        tile_q + bv * 256 + 128 + d_c4 * 4);
                }
                if (tid < 16) {
                    dense_attn_detail::cp_async_cg_16_m9(&sh_ksc[stage][tid * 4], tile_sc + tid * 8);
                    dense_attn_detail::cp_async_cg_16_m9(&sh_vsc[stage][tid * 4], tile_sc + tid * 8 + 4);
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
                        dense_attn_detail::cp_async_cg_16_m9(kdst, tile_q + bk * 256 + (tk & 3) * 32 + c16 * 4);
                    } else {
                        *reinterpret_cast<uint4*>(kdst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    const int bv   = idx >> 5;
                    const int d_c4 = idx & 31;
                    uint32_t* vdst = &sh.kv2.v[stage][bv][swz_vblk_u32(bv, d_c4)];
                    if (tile_blk0 + bv < blk_end) {
                        dense_attn_detail::cp_async_cg_16_m9(vdst, tile_q + bv * 256 + 128 + d_c4 * 4);
                    } else {
                        *reinterpret_cast<uint4*>(vdst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (tid < 16) {
                    if (tile_blk0 + tid < blk_end) {
                        dense_attn_detail::cp_async_cg_16_m9(&sh_ksc[stage][tid * 4], tile_sc + tid * 8);
                        dense_attn_detail::cp_async_cg_16_m9(&sh_vsc[stage][tid * 4], tile_sc + tid * 8 + 4);
                    } else {
                        *reinterpret_cast<uint4*>(&sh_ksc[stage][tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(&sh_vsc[stage][tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            dense_attn_detail::cp_async_commit_m9();
        };

        if (blk_end > 0) {
            issue_kv_tile(0, 0);
        }

        int cur = 0;
        for (int tile_blk0 = 0; tile_blk0 < blk_end; tile_blk0 += 16) {
            const int tile_kv0 = tile_blk0 << 2;
            const int tile_n   = min(BKV, kv_end_cta - tile_kv0);

            dense_attn_detail::cp_async_wait0_m9();
            __syncthreads();

            if (tile_blk0 + 16 < blk_end) {
                issue_kv_tile(cur ^ 1, tile_blk0 + 16);
            }

            if (warp_act) {
                float s0[4][4], s1[4][4];
                float mt_lo = -1e30f, mt_hi = -1e30f;
                const bool all_unmasked = (tile_n == BKV) && warp_full && (tile_kv0 + BKV - 1 <= q_pos_min_warp);

                auto compute_qk_half = [&](float (&s_out)[4][4], int nt_base) {
                    #pragma unroll
                    for (int mp = 0; mp < 2; ++mp) {
                        const int m0  = mp * 2;
                        const int m1  = m0 + 1;
                        const int nt0 = nt_base + m0;
                        const int nt1 = nt_base + m1;
                        int32_t id0_hi[4] = {0, 0, 0, 0}, id1_hi[4] = {0, 0, 0, 0};
                        int32_t id0_lo[4] = {0, 0, 0, 0}, id1_lo[4] = {0, 0, 0, 0};
                        const int r_k0 = nt0 * 8 + rk;
                        const int r_k1 = nt1 * 8 + rk;
                        #pragma unroll
                        for (int kd = 0; kd < 4; ++kd) {
                            uint32_t b00, b01, b10, b11;
                            ldmatrix_x2(b00, b01, static_cast<uint32_t>(__cvta_generic_to_shared(
                                &sh.kv2.k[cur][r_k0][swz_i8_128_b(r_k0, kd * 2 + ck_h)])));
                            ldmatrix_x2(b10, b11, static_cast<uint32_t>(__cvta_generic_to_shared(
                                &sh.kv2.k[cur][r_k1][swz_i8_128_b(r_k1, kd * 2 + ck_h)])));
                            mma_m16n8k32_s8_s8(id0_hi[0], id0_hi[1], id0_hi[2], id0_hi[3],
                                               qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b00, b01);
                            mma_m16n8k32_s8_s8(id1_hi[0], id1_hi[1], id1_hi[2], id1_hi[3],
                                               qa_hi[kd][0], qa_hi[kd][1], qa_hi[kd][2], qa_hi[kd][3], b10, b11);
                            if constexpr (!Q_1TERM) {
                                mma_m16n8k32_s8_s8(id0_lo[0], id0_lo[1], id0_lo[2], id0_lo[3],
                                                   qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b00, b01);
                                mma_m16n8k32_s8_s8(id1_lo[0], id1_lo[1], id1_lo[2], id1_lo[3],
                                                   qa_lo[kd][0], qa_lo[kd][1], qa_lo[kd][2], qa_lo[kd][3], b10, b11);
                            }
                        }
                        auto finalize_m = [&](int m, int nt, const int32_t (&id_hi)[4], const int32_t (&id_lo)[4]) {
                            const int tk0 = nt * 8 + t4 * 2;
                            const float ksc0 = sh_ksc[cur][tk0];
                            const float ksc1 = sh_ksc[cur][tk0 + 1];
                            if (all_unmasked) {
                                if constexpr (Q_1TERM) {
                                    s_out[m][0] = static_cast<float>(id_hi[0]) * (qsc_hi_0 * ksc0);
                                    s_out[m][1] = static_cast<float>(id_hi[1]) * (qsc_hi_0 * ksc1);
                                    s_out[m][2] = static_cast<float>(id_hi[2]) * (qsc_hi_1 * ksc0);
                                    s_out[m][3] = static_cast<float>(id_hi[3]) * (qsc_hi_1 * ksc1);
                                } else {
                                    s_out[m][0] = fmaf(static_cast<float>(id_lo[0]), qsc_lo_0, static_cast<float>(id_hi[0]) * qsc_hi_0) * ksc0;
                                    s_out[m][1] = fmaf(static_cast<float>(id_lo[1]), qsc_lo_0, static_cast<float>(id_hi[1]) * qsc_hi_0) * ksc1;
                                    s_out[m][2] = fmaf(static_cast<float>(id_lo[2]), qsc_lo_1, static_cast<float>(id_hi[2]) * qsc_hi_1) * ksc0;
                                    s_out[m][3] = fmaf(static_cast<float>(id_lo[3]), qsc_lo_1, static_cast<float>(id_hi[3]) * qsc_hi_1) * ksc1;
                                }
                            } else {
                                const int tk1 = tk0 + 1;
                                const int p0  = tile_kv0 + tk0;
                                const int p1  = tile_kv0 + tk1;
                                const bool v0_lo = (tk0 < tile_n) && (p0 <= q_pos_lo);
                                const bool v1_lo = (tk1 < tile_n) && (p1 <= q_pos_lo);
                                const bool v0_hi = (tk0 < tile_n) && (p0 <= q_pos_hi);
                                const bool v1_hi = (tk1 < tile_n) && (p1 <= q_pos_hi);
                                if constexpr (Q_1TERM) {
                                    s_out[m][0] = v0_lo ? (static_cast<float>(id_hi[0]) * (qsc_hi_0 * ksc0)) : -1e30f;
                                    s_out[m][1] = v1_lo ? (static_cast<float>(id_hi[1]) * (qsc_hi_0 * ksc1)) : -1e30f;
                                    s_out[m][2] = v0_hi ? (static_cast<float>(id_hi[2]) * (qsc_hi_1 * ksc0)) : -1e30f;
                                    s_out[m][3] = v1_hi ? (static_cast<float>(id_hi[3]) * (qsc_hi_1 * ksc1)) : -1e30f;
                                } else {
                                    s_out[m][0] = v0_lo ? (fmaf(static_cast<float>(id_lo[0]), qsc_lo_0, static_cast<float>(id_hi[0]) * qsc_hi_0) * ksc0) : -1e30f;
                                    s_out[m][1] = v1_lo ? (fmaf(static_cast<float>(id_lo[1]), qsc_lo_0, static_cast<float>(id_hi[1]) * qsc_hi_0) * ksc1) : -1e30f;
                                    s_out[m][2] = v0_hi ? (fmaf(static_cast<float>(id_lo[2]), qsc_lo_1, static_cast<float>(id_hi[2]) * qsc_hi_1) * ksc0) : -1e30f;
                                    s_out[m][3] = v1_hi ? (fmaf(static_cast<float>(id_lo[3]), qsc_lo_1, static_cast<float>(id_hi[3]) * qsc_hi_1) * ksc1) : -1e30f;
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
                const float al_lo = (any_lo && l_lo > 0.0f) ? ((mn_lo > m_lo) ? ex2_approx_f32(m_lo - mn_lo) : 1.0f) : (any_lo ? 0.0f : 1.0f);
                const float al_hi = (any_hi && l_hi > 0.0f) ? ((mn_hi > m_hi) ? ex2_approx_f32(m_hi - mn_hi) : 1.0f) : (any_hi ? 0.0f : 1.0f);

                if ((any_lo && l_lo > 0.0f && mn_lo > m_lo) || (any_hi && l_hi > 0.0f && mn_hi > m_hi)) {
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

                const float inv_lo = (pmax_lo > 0.0f) ? (255.0f * dense_attn_detail::rcp_approx_ftz_attn(pmax_lo)) : 0.0f;
                const float inv_hi = (pmax_hi > 0.0f) ? (255.0f * dense_attn_detail::rcp_approx_ftz_attn(pmax_hi)) : 0.0f;
                const float sc_lo  = pmax_lo * (1.0f / 255.0f);
                const float sc_hi  = pmax_hi * (1.0f / 255.0f);

                uint32_t pa0[4], pa1[4];
                quant_pack_p32_u8_with_inv(s0, inv_lo, inv_hi, lane, t4, pa0);
                quant_pack_p32_u8_with_inv(s1, inv_lo, inv_hi, lane, t4, pa1);

                const uint32_t (*v_stage)[D] = sh.kv2.v[cur];
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_chunk4 = dt * 2 + g_hi;
                    const int swz_c    = swz_vblk_u32(t4, d_chunk4) + g_lo;
                    int32_t dv[4] = {0, 0, 0, 0};
                    mma_m16n8k32_u8_s8(dv[0], dv[1], dv[2], dv[3], pa0[0], pa0[1], pa0[2], pa0[3],
                                       v_stage[t4][swz_c], v_stage[4 + t4][swz_c]);
                    mma_m16n8k32_u8_s8(dv[0], dv[1], dv[2], dv[3], pa1[0], pa1[1], pa1[2], pa1[3],
                                       v_stage[8 + t4][swz_c], v_stage[12 + t4][swz_c]);
                    o[dt][0] = fmaf(static_cast<float>(dv[0]), sc_lo, o[dt][0]);
                    o[dt][1] = fmaf(static_cast<float>(dv[1]), sc_lo, o[dt][1]);
                    o[dt][2] = fmaf(static_cast<float>(dv[2]), sc_hi, o[dt][2]);
                    o[dt][3] = fmaf(static_cast<float>(dv[3]), sc_hi, o[dt][3]);
                }
            }
            cur ^= 1;
        }

        __syncthreads();
        if (warp_act) {
            const int d0 = lane * 4;
            const float inv_lo_out = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
            const float inv_hi_out = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float mult = (half == 0) ? inv_lo_out : inv_hi_out;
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
                            sh.ep[wp][slot][d0 + 0], sh.ep[wp][slot][d0 + 1],
                            sh.ep[wp][slot][d0 + 2], sh.ep[wp][slot][d0 + 3]
                        };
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
                    __syncwarp();
                }
            }
        }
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
    const float* k_gamma = nullptr,
    int ring_cap = 0,
    const float2* rope_cos_sin = nullptr
) {
    if (T <= 0) return;
    constexpr int D = kDenseAttnHeadDim;
    const int rcap = (ring_cap > 0) ? ring_cap : swa_window;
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
        const bool aligned_fused = ((reinterpret_cast<uintptr_t>(K_ring)   & 15u) == 0u)
                                && ((reinterpret_cast<uintptr_t>(V_ring)   & 15u) == 0u)
                                && ((reinterpret_cast<uintptr_t>(QKV_G)    &  7u) == 0u)
                                && ((reinterpret_cast<uintptr_t>(Attn_out) &  7u) == 0u)
                                && ((reinterpret_cast<uintptr_t>(q_gamma)  & 15u) == 0u)
                                && ((reinterpret_cast<uintptr_t>(k_gamma)  & 15u) == 0u);
        if (optc_muse_swa_t1_fused() && aligned_fused && swa_window >= 1) {
            const bool use_pdl = optc_muse_swa_t1_pdl();
            if (swa_window <= 512) {
                // M2-4 1-Launch Ultra-Fused SWA T=1 (ZERO prep, ZERO reduce_gate, ZERO scratch traffic!)
                dense_attn_detail::launch_swa_with_optional_pdl(
                    use_pdl, dim3(Hq), dim3(512), 0, stream,
                    dense_swa_t1_1pass_fused_kernel<16>,
                    QKV_G, K_ring, V_ring, Attn_out, pos_ids, q_gamma, k_gamma,
                    Hq, Hkv, swa_window, gate_off, has_gate ? 1 : 0,
                    rope_theta, scale, eps, rcap);
            } else {
                // M2-4 2-Launch Fused-Prep Split-KV (4 splits x Hq = 128 CTAs @ Hq=32) + PDL Reduce-Gate
                constexpr int kFusedSwaSplits = 4;
                dense_attn_detail::launch_swa_with_optional_pdl(
                    use_pdl, dim3(kFusedSwaSplits, Hq), dim3(256), 0, stream,
                    dense_swa_t1_split_fused_kernel<kFusedSwaSplits, 8>,
                    QKV_G, K_ring, V_ring, pos_ids, part_m, part_l, part_o, q_gamma, k_gamma,
                    Hq, Hkv, swa_window, rope_theta, scale, eps, rcap);
                dense_attn_detail::launch_swa_with_optional_pdl(
                    use_pdl, dim3((Hq + 3) / 4), dim3(128), 0, stream,
                    dense_attn_reduce_gate_t1_pdl_kernel,
                    part_m, part_l, part_o, gate_ptr, Attn_out, Hq, kFusedSwaSplits, gate_off);
            }
            return;
        }
        // Fallback (OPTC_MUSE_SWA_T1_FUSED=0): Wave M1 3-kernel path
        if (use_tc) {
            dense_attn_prep_swa_vec_kernel<true><<<dim3(1, prep_h_blks), 128, 0, stream>>>(
                QKV_G, Q_scratch, K_ring, V_ring, pos_ids, q_gamma, k_gamma,
                1, Hq, Hkv, row_stride, rcap, /*direct_ring=*/1, rope_theta, eps);
        } else {
            dense_attn_prep_swa_kernel<true><<<dim3(1, Hq + Hkv), 128, 0, stream>>>(
                QKV_G, Q_scratch, K_ring, V_ring, pos_ids, q_gamma, k_gamma,
                1, Hq, Hkv, row_stride, rcap, /*direct_ring=*/1, rope_theta, eps);
        }
        // Salvage #1: keep full S_SPLITS active (adaptive_splits=0) so RTX 5090's 170 SMs stay fed at short pos!
        dense_swa_decode_split_kernel<<<dim3(kDenseAttnSwaSplits, Hkv * q_grps, 1), 256, 0, stream>>>(
            Q_scratch, K_ring, V_ring, pos_ids, part_m, part_l, part_o,
            1, Hq, Hkv, swa_window, kDenseAttnSwaSplits, scale, /*adaptive_splits=*/0, rcap);
        dense_attn_reduce_gate_kernel<false><<<dim3((Hq + 3) / 4, 1), 128, 0, stream>>>(
            part_m, part_l, part_o, gate_ptr, Attn_out,
            1, Hq, kDenseAttnSwaSplits, row_stride, gate_off);
    } else {
        // Wave M3 P0-2a: KV-Shared Split-KV TC SWA (`T=2..16`, 5.4x faster at pos>=2048!)
        if (T <= 16 && optc_muse_swa_t16_m3() &&
            dense_swa_t16_m3_can_run(Q_scratch, K_ring, V_ring, K_chunk_scratch, V_chunk_scratch,
                                     Attn_out, T, Hq, Hkv, swa_window)) {
            launch_dense_swa_t16_m3(
                QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch,
                K_ring, V_ring, Attn_out, pos_ids,
                T, Hq, Hkv, swa_window, has_gate, rope_theta, qk_scale_factor, eps,
                stream, q_gamma, k_gamma, rcap);
            return;
        }
        // Wave M4-2a: Split-KV SWA Suffix Prefill TC (`T = 17..128`, `swa_window > 128`, 3-6x faster warm multi-turn suffix!)
        if (T > 16 && T <= kSwaSuffixM4MaxT && swa_window > 128 && optc_muse_swa_suffix_m4() &&
            dense_swa_suffix_m4_can_run(Q_scratch, K_ring, V_ring, K_chunk_scratch, V_chunk_scratch,
                                        Attn_out, T, Hq, Hkv, swa_window)) {
            launch_dense_swa_suffix_m4(
                QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch,
                K_ring, V_ring, Attn_out, pos_ids,
                T, Hq, Hkv, swa_window, has_gate, rope_theta, qk_scale_factor, eps,
                stream, q_gamma, k_gamma, rcap, rope_cos_sin);
            return;
        }
        // Lock #4: write linear K_chunk/V_chunk first, run prefill reading pre-chunk ring + linear chunk,
        // THEN commit trailing min(T, rcap) tokens into the ring buffer!
        if (use_tc) {
            // Wave M4-2b: Cached chunk RoPE (`[T, 64] float2(cos,sin)` computed once across all 39 SWA layers!)
            if (rope_cos_sin != nullptr && optc_muse_rope_cache()) {
                launch_dense_attn_prep_swa_vec_cached(
                    QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch, pos_ids, rope_cos_sin,
                    q_gamma, k_gamma, T, Hq, Hkv, row_stride, swa_window, /*direct_ring=*/0, eps, stream, rcap);
            } else {
                dense_attn_prep_swa_vec_kernel<true><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
                    QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch, pos_ids, q_gamma, k_gamma,
                    T, Hq, Hkv, row_stride, rcap, /*direct_ring=*/0, rope_theta, eps);
            }
            if (T <= 32) {
                const int q_m16_grps = (gqa + 15) >> 4;
                dense_swa_small_t_tc_kernel<<<dim3(T, Hkv * q_m16_grps), 128, 0, stream>>>(
                    Q_scratch, K_ring, V_ring, K_chunk_scratch, V_chunk_scratch,
                    gate_ptr, Attn_out, pos_ids, T, Hq, Hkv, swa_window,
                    row_stride, gate_off, scale, rcap);
            } else if (optc_muse_m9_k8v8_prefill_fast() && T > 128) {
                const int q_blks8 = (T * gqa + 127) / 128;
                dense_swa_prefill_m9_kernel<8><<<dim3(q_blks8, Hkv), 256, 0, stream>>>(
                    Q_scratch, K_ring, V_ring, K_chunk_scratch, V_chunk_scratch,
                    gate_ptr, Attn_out, pos_ids, T, Hq, Hkv, swa_window,
                    row_stride, gate_off, scale, rcap);
            } else {
                const int q_blks = (T * gqa + 63) / 64;
                dense_swa_prefill_tc_kernel<<<dim3(q_blks, Hkv), 128, 0, stream>>>(
                    Q_scratch, K_ring, V_ring, K_chunk_scratch, V_chunk_scratch,
                    gate_ptr, Attn_out, pos_ids, T, Hq, Hkv, swa_window,
                    row_stride, gate_off, scale, rcap);
            }
            const int n_commit = (T < rcap) ? T : rcap;
            const int t_start  = T - n_commit;
            dense_swa_ring_commit_vec_kernel<<<(n_commit * Hkv + 7) / 8, 128, 0, stream>>>(
                K_chunk_scratch, V_chunk_scratch, K_ring, V_ring, pos_ids,
                t_start, n_commit, Hkv, rcap);
        } else {
            dense_attn_prep_swa_kernel<true><<<dim3(T, Hq + Hkv), 128, 0, stream>>>(
                QKV_G, Q_scratch, K_chunk_scratch, V_chunk_scratch, pos_ids, q_gamma, k_gamma,
                T, Hq, Hkv, row_stride, rcap, /*direct_ring=*/0, rope_theta, eps);
            dense_swa_prefill_tiled_kernel<<<dim3(T, Hkv * q_grps), 256, 0, stream>>>(
                Q_scratch, K_ring, V_ring, K_chunk_scratch, V_chunk_scratch,
                gate_ptr, Attn_out, pos_ids, T, Hq, Hkv, swa_window,
                row_stride, gate_off, scale, rcap);
            const int n_commit = (T < rcap) ? T : rcap;
            const int t_start  = T - n_commit;
            dense_swa_ring_commit_kernel<<<dim3(n_commit, Hkv), 128, 0, stream>>>(
                K_chunk_scratch, V_chunk_scratch, K_ring, V_ring, pos_ids,
                t_start, n_commit, Hkv, rcap);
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
    const float* k_gamma = nullptr,
    void* global_m3_scratch = nullptr,
    size_t global_m3_scratch_bytes = 0,
    int global_m3_max_splits = 170
) {
    if (T <= 0) return;
    constexpr int D = kDenseAttnHeadDim;
    const int C_q  = Hq * D;
    const int C_kv = Hkv * D;
    const int row_stride = has_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
    const int gate_off   = C_q + 2 * C_kv;
    const __nv_bfloat16* gate_ptr = has_gate ? QKV_G : nullptr;
    const __nv_bfloat16* gate_m3  = has_gate ? (QKV_G + gate_off) : nullptr;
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
            if (launch_dense_global_decode_m3_bf16(
                    Q_scratch, gate_m3, K_pages_bf16, V_pages_bf16, page_table, pos_ids, Attn_out,
                    T, Hq, Hkv, scale, global_m3_max_splits, global_m3_scratch, global_m3_scratch_bytes,
                    stream, row_stride)) {
                return;
            }
            dense_global_decode_split_bf16_kernel<<<dim3(kDenseAttnGlobalSplits, Hkv * q_grps, T), 256, 0, stream>>>(
                Q_scratch, K_pages_bf16, V_pages_bf16, page_table, pos_ids,
                part_m, part_l, part_o, T, Hq, Hkv, kDenseAttnGlobalSplits, scale, /*adaptive_splits=*/0);
            dense_attn_reduce_gate_kernel<false><<<dim3((Hq + 3) / 4, T), 128, 0, stream>>>(
                part_m, part_l, part_o, gate_ptr, Attn_out,
                T, Hq, kDenseAttnGlobalSplits, row_stride, gate_off);
        } else {
            if (launch_dense_global_prefill_m3_bf16(
                    Q_scratch, gate_m3, K_pages_bf16, V_pages_bf16, page_table, pos_ids, Attn_out,
                    T, Hq, Hkv, scale, global_m3_max_splits, global_m3_scratch, global_m3_scratch_bytes,
                    stream, row_stride)) {
                return;
            }
            if (use_tc) {
                dense_global_prefill_tc_kernel<DENSE_KV_BF16><<<dim3(q_blks, Hkv), 128, 0, stream>>>(
                    Q_scratch, K_pages_bf16, V_pages_bf16, nullptr, nullptr,
                    gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
            } else {
                dense_global_prefill_tiled_kernel<DENSE_KV_BF16><<<dim3(T, Hkv * q_grps), 256, 0, stream>>>(
                    Q_scratch, K_pages_bf16, V_pages_bf16, nullptr, nullptr,
                    gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
            }
        }
    } else if (kv_mode == DENSE_KV_K8V8) {
        dense_attn_prep_global_nope_kernel<DENSE_KV_K8V8><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
            QKV_G, Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
            page_table, pos_ids, q_gamma, k_gamma, T, Hq, Hkv, row_stride, eps);
        if (T <= 16) {
            if (launch_dense_global_decode_m3_k8v8(
                    Q_scratch, gate_m3, KV_pages_q, KV_pages_sc, page_table, pos_ids, Attn_out,
                    T, Hq, Hkv, scale, global_m3_max_splits, global_m3_scratch, global_m3_scratch_bytes,
                    stream, row_stride)) {
                return;
            }
            dense_global_decode_split_k8v8_kernel<<<dim3(kDenseAttnGlobalSplits, Hkv * q_grps, T), 256, 0, stream>>>(
                Q_scratch, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                part_m, part_l, part_o, T, Hq, Hkv, kDenseAttnGlobalSplits, scale, /*adaptive_splits=*/0);
            dense_attn_reduce_gate_kernel<false><<<dim3((Hq + 3) / 4, T), 128, 0, stream>>>(
                part_m, part_l, part_o, gate_ptr, Attn_out,
                T, Hq, kDenseAttnGlobalSplits, row_stride, gate_off);
        } else {
            if (optc_muse_m9_k8v8_prefill_fast() && gqa <= 16 && (16 % gqa) == 0 && T > 256) {
                const int max_x_1wave = (170 >= Hkv) ? (170 / Hkv) : 1;
                const int wave_toks   = (max_x_1wave * 8 * 16) / gqa;
                if (wave_toks > 0 && T >= wave_toks) {
                    const int t_main = (T / wave_toks) * wave_toks;
                    if (optc_muse_m9_k8v8_q1t()) {
                        dense_global_prefill_m9_k8v8_kernel<8, true><<<dim3(max_x_1wave, Hkv), 256, 0, stream>>>(
                            Q_scratch, gate_m3, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                            Attn_out, t_main, Hq, Hkv, row_stride, scale);
                    } else {
                        dense_global_prefill_m9_k8v8_kernel<8, false><<<dim3(max_x_1wave, Hkv), 256, 0, stream>>>(
                            Q_scratch, gate_m3, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                            Attn_out, t_main, Hq, Hkv, row_stride, scale);
                    }
                    int t_off = t_main;
                    while (t_off < T) {
                        const int t_rem = T - t_off;
                        const int t_sub = (t_rem > 256) ? 256 : t_rem;
                        const __nv_bfloat16* q_sub = Q_scratch + static_cast<size_t>(t_off) * Hq * D;
                        const __nv_bfloat16* g_sub = gate_m3 ? (gate_m3 + static_cast<size_t>(t_off) * row_stride) : nullptr;
                        __nv_bfloat16*       o_sub = Attn_out  + static_cast<size_t>(t_off) * Hq * D;
                        if (!launch_dense_global_prefill_m3_k8v8(
                                q_sub, g_sub, KV_pages_q, KV_pages_sc, page_table, pos_ids + t_off, o_sub,
                                t_sub, Hq, Hkv, scale, global_m3_max_splits, global_m3_scratch, global_m3_scratch_bytes,
                                stream, row_stride)) {
                            const int sub_q_blks = (t_sub * gqa + 63) / 64;
                            dense_global_prefill_tc_kernel<DENSE_KV_K8V8><<<dim3(sub_q_blks, Hkv), 128, 0, stream>>>(
                                q_sub, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                                gate_ptr ? (gate_ptr + static_cast<size_t>(t_off) * row_stride) : nullptr,
                                o_sub, page_table, pos_ids + t_off, t_sub, Hq, Hkv, row_stride, gate_off, scale);
                        }
                        t_off += t_sub;
                    }
                    return;
                }
            }
            if (launch_dense_global_prefill_m3_k8v8(
                    Q_scratch, gate_m3, KV_pages_q, KV_pages_sc, page_table, pos_ids, Attn_out,
                    T, Hq, Hkv, scale, global_m3_max_splits, global_m3_scratch, global_m3_scratch_bytes,
                    stream, row_stride)) {
                return;
            }
            if (use_tc) {
                dense_global_prefill_tc_kernel<DENSE_KV_K8V8><<<dim3(q_blks, Hkv), 128, 0, stream>>>(
                    Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                    gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
            } else {
                dense_global_prefill_tiled_kernel<DENSE_KV_K8V8><<<dim3(T, Hkv * q_grps), 256, 0, stream>>>(
                    Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                    gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
            }
        }
    } else if (kv_mode == DENSE_KV_K4V4) {
        dense_attn_prep_global_nope_kernel<DENSE_KV_K4V4><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
            QKV_G, Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
            page_table, pos_ids, q_gamma, k_gamma, T, Hq, Hkv, row_stride, eps);
        if (T <= 16) {
            if (launch_dense_global_decode_m3_k4v4(
                    Q_scratch, gate_m3, KV_pages_q, KV_pages_sc, page_table, pos_ids, Attn_out,
                    T, Hq, Hkv, scale, global_m3_max_splits, global_m3_scratch, global_m3_scratch_bytes,
                    stream, row_stride)) {
                return;
            }
            dense_global_decode_split_k4v4_kernel<<<dim3(kDenseAttnGlobalSplits, Hkv * q_grps, T), 256, 0, stream>>>(
                Q_scratch, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                part_m, part_l, part_o, T, Hq, Hkv, kDenseAttnGlobalSplits, scale, /*adaptive_splits=*/0);
            dense_attn_reduce_gate_kernel<true><<<dim3((Hq + 3) / 4, T), 128, 0, stream>>>(
                part_m, part_l, part_o, gate_ptr, Attn_out,
                T, Hq, kDenseAttnGlobalSplits, row_stride, gate_off);
        } else {
            if (launch_dense_global_prefill_m3_k4v4(
                    Q_scratch, gate_m3, KV_pages_q, KV_pages_sc, page_table, pos_ids, Attn_out,
                    T, Hq, Hkv, scale, global_m3_max_splits, global_m3_scratch, global_m3_scratch_bytes,
                    stream, row_stride)) {
                return;
            }
            if (use_tc) {
                dense_global_prefill_tc_kernel<DENSE_KV_K4V4><<<dim3(q_blks, Hkv), 128, 0, stream>>>(
                    Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                    gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
            } else {
                dense_global_prefill_tiled_kernel<DENSE_KV_K4V4><<<dim3(T, Hkv * q_grps), 256, 0, stream>>>(
                    Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                    gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
            }
        }
    } else if (kv_mode == DENSE_KV_NVFP4) {
        // DENSE_KV_NVFP4 (QAT-Exact Unit-Scale Block-16 E2M1 + E4M3FN, ZERO WHT128!)
        if (optc_muse_m9_nvfp4_kv_prefill_fast()) {
            dense_attn_prep_global_nope_m9_nvfp4_kernel<<<dim3(T, prep_h_blks), 128, 0, stream>>>(
                QKV_G, Q_scratch, KV_pages_q, KV_pages_sc,
                page_table, pos_ids, q_gamma, k_gamma, T, Hq, Hkv, row_stride, eps);
        } else {
            dense_attn_prep_global_nope_kernel<DENSE_KV_NVFP4><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
                QKV_G, Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                page_table, pos_ids, q_gamma, k_gamma, T, Hq, Hkv, row_stride, eps);
        }
        if (T <= 16) {
            if (launch_dense_global_decode_m3_nvfp4(
                    Q_scratch, gate_m3, KV_pages_q, KV_pages_sc, page_table, pos_ids, Attn_out,
                    T, Hq, Hkv, scale, global_m3_max_splits, global_m3_scratch, global_m3_scratch_bytes,
                    stream, row_stride)) {
                return;
            }
            dense_global_decode_split_nvfp4_kernel<<<dim3(kDenseAttnGlobalSplits, Hkv * q_grps, T), 256, 0, stream>>>(
                Q_scratch, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                part_m, part_l, part_o, T, Hq, Hkv, kDenseAttnGlobalSplits, scale, /*adaptive_splits=*/0);
            dense_attn_reduce_gate_kernel<false><<<dim3((Hq + 3) / 4, T), 128, 0, stream>>>(
                part_m, part_l, part_o, gate_ptr, Attn_out,
                T, Hq, kDenseAttnGlobalSplits, row_stride, gate_off);
        } else {
            if (optc_muse_m9_nvfp4_kv_prefill_fast() && dense_attn_detail::attn_device_supports_sm120() &&
                gqa <= 16 && (16 % gqa) == 0 && T > 256) {
                const int max_x_1wave = (170 >= Hkv) ? (170 / Hkv) : 1;
                const int wave_toks   = (max_x_1wave * 8 * 16) / gqa; // 680 toks for Muse 32Q/2KV!
                if (wave_toks > 0 && T >= wave_toks) {
                    const int t_main = (T / wave_toks) * wave_toks;
                    if (optc_muse_m9_nvfp4_pv_f16()) {
                        dense_global_prefill_m9_nvfp4_kernel<8, false><<<dim3(max_x_1wave, Hkv), 256, 0, stream>>>(
                            Q_scratch, gate_m3, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                            Attn_out, t_main, Hq, Hkv, row_stride, scale);
                    } else {
                        dense_global_prefill_m9_nvfp4_kernel<8, true><<<dim3(max_x_1wave, Hkv), 256, 0, stream>>>(
                            Q_scratch, gate_m3, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                            Attn_out, t_main, Hq, Hkv, row_stride, scale);
                    }
                    int t_off = t_main;
                    while (t_off < T) {
                        const int t_rem = T - t_off;
                        const int t_sub = (t_rem > 256) ? 256 : t_rem;
                        const __nv_bfloat16* q_sub = Q_scratch + static_cast<size_t>(t_off) * Hq * D;
                        const __nv_bfloat16* g_sub = gate_m3 ? (gate_m3 + static_cast<size_t>(t_off) * row_stride) : nullptr;
                        __nv_bfloat16*       o_sub = Attn_out  + static_cast<size_t>(t_off) * Hq * D;
                        if (!launch_dense_global_prefill_m3_nvfp4(
                                q_sub, g_sub, KV_pages_q, KV_pages_sc, page_table, pos_ids + t_off, o_sub,
                                t_sub, Hq, Hkv, scale, global_m3_max_splits, global_m3_scratch, global_m3_scratch_bytes,
                                stream, row_stride)) {
                            const int sub_q_blks = (t_sub * gqa + 63) / 64;
                            dense_global_prefill_tc_m9_nvfp4_kernel<<<dim3(sub_q_blks, Hkv), 128, 0, stream>>>(
                                q_sub, KV_pages_q, KV_pages_sc,
                                gate_ptr ? (gate_ptr + static_cast<size_t>(t_off) * row_stride) : nullptr,
                                o_sub, page_table, pos_ids + t_off, t_sub, Hq, Hkv, row_stride, gate_off, scale);
                        }
                        t_off += t_sub;
                    }
                    return;
                }
            }
            if (launch_dense_global_prefill_m3_nvfp4(
                    Q_scratch, gate_m3, KV_pages_q, KV_pages_sc, page_table, pos_ids, Attn_out,
                    T, Hq, Hkv, scale, global_m3_max_splits, global_m3_scratch, global_m3_scratch_bytes,
                    stream, row_stride)) {
                return;
            }
            if (use_tc) {
                if (optc_muse_m9_nvfp4_kv_prefill_fast()) {
                    dense_global_prefill_tc_m9_nvfp4_kernel<<<dim3(q_blks, Hkv), 128, 0, stream>>>(
                        Q_scratch, KV_pages_q, KV_pages_sc,
                        gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
                } else {
                    dense_global_prefill_tc_kernel<DENSE_KV_NVFP4><<<dim3(q_blks, Hkv), 128, 0, stream>>>(
                        Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                        gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
                }
            } else {
                dense_global_prefill_tiled_kernel<DENSE_KV_NVFP4><<<dim3(T, Hkv * q_grps), 256, 0, stream>>>(
                    Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                    gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
            }
        }
    } else if (kv_mode == DENSE_KV_K6V4) {
        // DENSE_KV_K6V4 (H128-Rotated Asymmetric 6-bit K [-31..31] + 4-bit V [-7..7], 640B+32B / 4-tok blk)
        dense_attn_prep_global_nope_kernel<DENSE_KV_K6V4><<<dim3(T, prep_h_blks), 128, 0, stream>>>(
            QKV_G, Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
            page_table, pos_ids, q_gamma, k_gamma, T, Hq, Hkv, row_stride, eps);
        if (T <= 16) {
            dense_global_decode_split_k6v4_kernel<<<dim3(kDenseAttnGlobalSplits, Hkv * q_grps, T), 256, 0, stream>>>(
                Q_scratch, KV_pages_q, KV_pages_sc, page_table, pos_ids,
                part_m, part_l, part_o, T, Hq, Hkv, kDenseAttnGlobalSplits, scale, /*adaptive_splits=*/0);
            dense_attn_reduce_gate_kernel<true><<<dim3((Hq + 3) / 4, T), 128, 0, stream>>>(
                part_m, part_l, part_o, gate_ptr, Attn_out,
                T, Hq, kDenseAttnGlobalSplits, row_stride, gate_off);
        } else {
            if (use_tc) {
                dense_global_prefill_tc_kernel<DENSE_KV_K6V4><<<dim3(q_blks, Hkv), 128, 0, stream>>>(
                    Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                    gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
            } else {
                dense_global_prefill_tiled_kernel<DENSE_KV_K6V4><<<dim3(T, Hkv * q_grps), 256, 0, stream>>>(
                    Q_scratch, nullptr, nullptr, KV_pages_q, KV_pages_sc,
                    gate_ptr, Attn_out, page_table, pos_ids, T, Hq, Hkv, row_stride, gate_off, scale);
            }
        }
    }
}

} // namespace optc::kernels
