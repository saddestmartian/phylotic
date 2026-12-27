#pragma once
// Track E (E8-3) — H256-Rotated Asymmetric 6-bit K / 4-bit V (`k6v4`) QSA KV Cache Kernels (`kernels/qsa_k6v4.cuh`)
// Target: RTX 5090 (sm_120a Blackwell), CUDA 13.2
//
// Contiguous 1,280-Byte per-4-token-block Asymmetric K6V4 PagedKV Layout (`T=4, H_kv=2, D=256`):
//   KV_pages_k6v4 : [max_pages, Hkv, 128_blks, 320] uint32_t  (1,280 B / 4-tok block = 320 B / tok / hkv = 5.00 BPE)
//     - u32 [  0 .. 127] (512 B) : K_lo4[4_toks][32_u32]     (128 B / tok, low  4 bits of offset-32 K in [1..63])
//     - u32 [128 .. 191] (256 B) : K_hi2[4_toks][16_u32]     ( 64 B / tok, high 2 bits of offset-32 K in [1..63])
//     - u32 [192 .. 319] (512 B) : V_u4[4_toks][32_u32]      (128 B / tok, offset-8 V in [1..15])
//   KV_pages_sc   : [max_pages, Hkv, 128_blks, 8] float      ( 32 B / 4-tok block = 8 B / tok / hkv, identical to K4V4/K8V8!)
//     - f32 [0 .. 3] : K_sc[0..3]
//     - f32 [4 .. 7] : V_sc[0..3]
//
// Properties:
//   - Orthogonal Sylvester H256 rotation on both K and V (zero channel-outlier degradation!).
//   - 6-bit signed K (`[-31..+31]`, split into coalesced 4-bit lo + 2-bit hi bitplanes) gives near-K8V8
//     attention score fidelity while 4-bit V (`[-7..+7]`) cuts KV memory footprint vs K8V8 by 37.5%.
//   - Reuses `qsa_k4v4::RollingTailView<TailT>` & `RollingTailConstView<TailT>` seamlessly.
//   - All kernels are 0 B register spills, 0 B stack frame, 0 [R+UR] traps, and 100% CUDA-Graph capturable!

#include "qsa_k4v4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace optc::kernels::qsa_k6v4 {

static constexpr int kPageTokens       = 512;
static constexpr int kBlockTokens      = 4;
static constexpr int kBlocksPerPage    = 128;
static constexpr int kK6V4BlockBytes   = 1280;
static constexpr int kK6V4BlockU32     = 320; // 128 (K_lo4) + 64 (K_hi2) + 128 (V_u4)
static constexpr int kK6V4KLoOffU32    = 0;
static constexpr int kK6V4KHiOffU32    = 128;
static constexpr int kK6V4VOffU32      = 192;
static constexpr int kK6V4PageBytesPerHkv = kBlocksPerPage * kK6V4BlockBytes; // 163,840 B
static constexpr int kK6V4FlashSplits  = 42;
static constexpr int kMaxDecodeSplits  = 128;

namespace detail {

// MSE-optimal Gaussian-clipped scale for H256-rotated 6-bit K (`[-31..+31]`)
__device__ __forceinline__ float compute_k6_scale_warp_8(const float (&v)[8]) {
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
    const float rms = sqrtf(sum2 * (1.0f / 256.0f));
    const float eff_max = (amax <= 4.5f * rms) ? fminf(amax, 3.40f * rms) : amax;
    return fmaxf(eff_max * (1.0f / 31.0f), 1e-12f);
}

// Pack 8 consecutive dims of K into 4-bit lo bitplane (`uint32_t`) + 2-bit hi bitplane (`uint16_t`),
// using offset-32 encoding `u_i = clamp(round(v_i * inv_sc), -31, +31) + 32` in `[1..63]`.
__device__ __forceinline__ void pack8_s6_split(
    const float (&v)[8], float inv_sc, uint32_t& out_lo4, uint16_t& out_hi2
) {
    uint32_t lo = 0u;
    uint32_t hi = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t u = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(v[i] * inv_sc))) + 32);
        lo |= ((u & 0xFu) << (4 * i));
        hi |= (((u >> 4) & 0x3u) << (2 * i));
    }
    out_lo4 = lo;
    out_hi2 = static_cast<uint16_t>(hi);
}

// Pack 8 consecutive dims of V into offset-8 sequential 4-bit nibbles (`u_i = q_i + 8` in `[1..15]`)
__device__ __forceinline__ uint32_t pack8_s4_seq(const float (&v)[8], float inv_sc) {
    uint32_t w = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t u = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v[i] * inv_sc))) + 8);
        w |= (u << (4 * i));
    }
    return w;
}

// Pack 32 uint16_t hi2 planes across warp lanes into 16 contiguous uint32_t (64 B coalesced store)
__device__ __forceinline__ void store_warp_u16_as_u32x16(uint32_t* dst_u32, uint16_t val, int lane) {
    const uint32_t lo = static_cast<uint32_t>(val);
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, lo, 1);
    if ((lane & 1) == 0) {
        dst_u32[lane >> 1] = lo | (hi << 16);
    }
}

__device__ __forceinline__ uint32_t load_warp_u16_from_u32x16(const uint32_t* src_u32, int lane) {
    const uint32_t w = __ldg(src_u32 + (lane >> 1));
    return (lane & 1) ? (w >> 16) : (w & 0xFFFFu);
}

__device__ __forceinline__ void unpack8_s6_f32(uint32_t lo4, uint32_t hi2_u16, float sc, float (&out)[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t u = ((lo4 >> (4 * i)) & 0xFu) | (((hi2_u16 >> (2 * i)) & 0x3u) << 4);
        out[i] = static_cast<float>(static_cast<int>(u) - 32) * sc;
    }
}

__device__ __forceinline__ void unpack8_s4_f32(uint32_t v4, float sc, float (&out)[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t u = (v4 >> (4 * i)) & 0xFu;
        out[i] = static_cast<float>(static_cast<int>(u) - 8) * sc;
    }
}

// Core 1,280-Byte H256-Rotated Token Quantize & Store (`D = 256`, 1 warp = 32 lanes x 8 dims/lane)
__device__ __forceinline__ void quantize_store_k6v4_token_d256(
    float (&kf)[8],
    float (&vf)[8],
    int lane,
    uint32_t* __restrict__ KV_pages_k6v4,
    float*    __restrict__ KV_pages_sc,
    int phys_page, int hkv, int Hkv, int blk_in_page, int tok_in_blk
) {
    qsa_k4v4_detail::wht256_warp_8(kf, lane);
    qsa_k4v4_detail::wht256_warp_8(vf, lane);

    const float k_sc = compute_k6_scale_warp_8(kf);
    const float v_sc = qsa_k4v4_detail::compute_k4v4_scale_warp_8(vf);

    uint32_t k_lo4 = 0u;
    uint16_t k_hi2 = 0u;
    pack8_s6_split(kf, 1.0f / k_sc, k_lo4, k_hi2);
    const uint32_t v_u4 = pack8_s4_seq(vf, 1.0f / v_sc);

    const size_t blk_idx = (static_cast<size_t>(phys_page) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
    uint32_t* blk_u32 = KV_pages_k6v4 + blk_idx * kK6V4BlockU32;
    float*    blk_sc  = KV_pages_sc   + blk_idx * 8;

    blk_u32[kK6V4KLoOffU32 + tok_in_blk * 32 + lane] = k_lo4;
    store_warp_u16_as_u32x16(blk_u32 + kK6V4KHiOffU32 + tok_in_blk * 16, k_hi2, lane);
    blk_u32[kK6V4VOffU32   + tok_in_blk * 32 + lane] = v_u4;

    if (lane == 0) {
        blk_sc[tok_in_blk]     = k_sc;
        blk_sc[4 + tok_in_blk] = v_sc;
    }
}

// Block-4 Attention Step for Decode (H256-rotated space)
__device__ __forceinline__ void k6v4_block_step_d256(
    const uint32_t* __restrict__ KV_pages_k6v4,
    const float*    __restrict__ KV_pages_sc,
    int page_id, int blk_in_page, int hkv, int Hkv,
    int kv_base_pos, int causal_len,
    int lane,
    const float (&q_rot)[8], // H256(Q) * scale * log2e
    float (&o8)[8], float& m_i, float& l_i
) {
    const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
    const uint32_t* blk_u32 = KV_pages_k6v4 + blk_idx * kK6V4BlockU32;
    const float*    blk_sc  = KV_pages_sc   + blk_idx * 8;

    const float sc_my = (lane < 8) ? __ldg(blk_sc + lane) : 0.0f;
    const float ksc0 = __shfl_sync(0xffffffffu, sc_my, 0);
    const float ksc1 = __shfl_sync(0xffffffffu, sc_my, 1);
    const float ksc2 = __shfl_sync(0xffffffffu, sc_my, 2);
    const float ksc3 = __shfl_sync(0xffffffffu, sc_my, 3);
    const float vsc0 = __shfl_sync(0xffffffffu, sc_my, 4);
    const float vsc1 = __shfl_sync(0xffffffffu, sc_my, 5);
    const float vsc2 = __shfl_sync(0xffffffffu, sc_my, 6);
    const float vsc3 = __shfl_sync(0xffffffffu, sc_my, 7);

    const uint32_t klo0 = __ldg(blk_u32 + kK6V4KLoOffU32 +  0 + lane);
    const uint32_t klo1 = __ldg(blk_u32 + kK6V4KLoOffU32 + 32 + lane);
    const uint32_t klo2 = __ldg(blk_u32 + kK6V4KLoOffU32 + 64 + lane);
    const uint32_t klo3 = __ldg(blk_u32 + kK6V4KLoOffU32 + 96 + lane);

    const uint32_t khi0 = load_warp_u16_from_u32x16(blk_u32 + kK6V4KHiOffU32 +  0, lane);
    const uint32_t khi1 = load_warp_u16_from_u32x16(blk_u32 + kK6V4KHiOffU32 + 16, lane);
    const uint32_t khi2 = load_warp_u16_from_u32x16(blk_u32 + kK6V4KHiOffU32 + 32, lane);
    const uint32_t khi3 = load_warp_u16_from_u32x16(blk_u32 + kK6V4KHiOffU32 + 48, lane);

    // Pre-issue V loads
    const uint32_t vw0 = __ldg(blk_u32 + kK6V4VOffU32 +  0 + lane);
    const uint32_t vw1 = __ldg(blk_u32 + kK6V4VOffU32 + 32 + lane);
    const uint32_t vw2 = __ldg(blk_u32 + kK6V4VOffU32 + 64 + lane);
    const uint32_t vw3 = __ldg(blk_u32 + kK6V4VOffU32 + 96 + lane);

    auto dot_k6 = [&](uint32_t lo, uint32_t hi, float ksc) -> float {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = ((lo >> (4 * i)) & 0xFu) | (((hi >> (2 * i)) & 0x3u) << 4);
            acc = fmaf(q_rot[i], static_cast<float>(static_cast<int>(u) - 32), acc);
        }
        return acc * ksc;
    };

    float d0 = dot_k6(klo0, khi0, ksc0);
    float d1 = dot_k6(klo1, khi1, ksc1);
    float d2 = dot_k6(klo2, khi2, ksc2);
    float d3 = dot_k6(klo3, khi3, ksc3);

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
        acc = fmaf(we0, static_cast<float>(static_cast<int>((vw0 >> (4 * i)) & 0xFu) - 8), acc);
        acc = fmaf(we1, static_cast<float>(static_cast<int>((vw1 >> (4 * i)) & 0xFu) - 8), acc);
        acc = fmaf(we2, static_cast<float>(static_cast<int>((vw2 >> (4 * i)) & 0xFu) - 8), acc);
        o8[i] = fmaf(we3, static_cast<float>(static_cast<int>((vw3 >> (4 * i)) & 0xFu) - 8), acc);
    }

    l_i = l_i * exp_old + ((w0 + w1) + (w2 + w3));
    m_i = m_new;
}

} // namespace detail

// ============================================================================
// 1) Rolling Tail Flush Kernels (FP16/BF16 Tail Page -> 1,280 B/blk K6V4 History)
// ============================================================================
template <int D = 256, typename TailT = __half>
static __global__ void __launch_bounds__(256, 4)
qsa_k6v4_flush_tail_page_if_needed_kernel(
    const TailT*   __restrict__ K_tail,
    const TailT*   __restrict__ V_tail,
    int32_t*       __restrict__ tail_page_ids,
    uint32_t*      __restrict__ KV_pages_k6v4,
    float*         __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages,
    int target_slot_mode
) {
    static_assert(D == 256, "qsa_k6v4_flush_tail_page_if_needed_kernel requires D == 256");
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

    detail::quantize_store_k6v4_token_d256(
        kf, vf, lane, KV_pages_k6v4, KV_pages_sc, phys_page, hkv, Hkv, blk_in_page, tok_in_blk);
}

template <int D = 256, typename TailT = __half>
static __global__ void __launch_bounds__(256, 4)
qsa_k6v4_flush_aged_tail_slots_kernel(
    const TailT*   __restrict__ K_tail,
    const TailT*   __restrict__ V_tail,
    const int32_t* __restrict__ tail_page_ids,
    uint32_t*      __restrict__ KV_pages_k6v4,
    float*         __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages
) {
    static_assert(D == 256, "qsa_k6v4_flush_aged_tail_slots_kernel requires D == 256");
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

    detail::quantize_store_k6v4_token_d256(
        kf, vf, lane, KV_pages_k6v4, KV_pages_sc, phys_page, hkv, Hkv, blk_in_page, tok_in_blk);
}

// ============================================================================
// 2) Scatter / Write Kernels (Qwen4 Fused Norm+RoPE & Post-RoPE K,V)
// ============================================================================
template <int D = 256, int N_ROT = 64, typename TailT = __half>
static __global__ void __launch_bounds__(128, 6)
qsa_k6v4_tail_fused_norm_rope_prefill_scatter_kernel(
    const __nv_bfloat16* __restrict__ QG_in,
    const __nv_bfloat16* __restrict__ KV_in,
    __nv_bfloat16*       __restrict__ Q_out,
    const float*         __restrict__ q_gamma,
    const float*         __restrict__ k_gamma,
    TailT*               __restrict__ K_tail,
    TailT*               __restrict__ V_tail,
    int32_t*             __restrict__ tail_page_ids,
    uint32_t*            __restrict__ KV_pages_k6v4,
    float*               __restrict__ KV_pages_sc,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    int T, int Hq, int Hkv, int tail_pages,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    __nv_bfloat16*       __restrict__ Gate_out = nullptr
) {
    static_assert(D == 256, "qsa_k6v4_tail_fused_norm_rope_prefill_scatter_kernel requires D == 256");
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid >> 5;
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
        qsa_k4v4::detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(qv, q_gamma, tid, lane, d0, pos, rope_theta, eps);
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
    qsa_k4v4::detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(kf, k_gamma, tid, lane, d0, pos, rope_theta, eps);

    if (lp >= tail_start_page && tail_pages > 0) {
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
        float vf[8];
        qsa_k4v4::detail::load_vec8_f32(KV_in + kv_in_off + C_kv, vf);
        const int phys_page   = __ldg(page_table + lp);
        const int blk_in_page = (pos & 511) >> 2;
        const int tok_in_blk  = pos & 3;
        detail::quantize_store_k6v4_token_d256(
            kf, vf, lane, KV_pages_k6v4, KV_pages_sc, phys_page, h_idx, Hkv, blk_in_page, tok_in_blk);
    }
}

template <int D = 256, int N_ROT = 64>
static __global__ void __launch_bounds__(128, 6)
qsa_kv_only_norm_rope_scatter_k6v4_kernel(
    const __nv_bfloat16* __restrict__ KV_in,
    const float*         __restrict__ k_gamma,
    uint32_t*            __restrict__ KV_pages_k6v4,
    float*               __restrict__ KV_pages_sc,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    int n_commit, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f
) {
    static_assert(D == 256, "qsa_kv_only_norm_rope_scatter_k6v4_kernel requires D == 256");
    const int tid        = threadIdx.x;
    const int tok_in_cta = tid >> 5;
    const int lane       = tid & 31;
    const int t          = static_cast<int>(blockIdx.x) * 4 + tok_in_cta;
    const int h_idx      = static_cast<int>(blockIdx.y);
    if (t >= n_commit || h_idx >= Hkv || KV_pages_k6v4 == nullptr) return;
    const int pos = __ldg(pos_ids + t);
    if (pos < 0) return;

    const int C_kv = Hkv * D;
    const int d0   = lane * 8;
    const size_t kv_in_off = static_cast<size_t>(t) * (2 * C_kv) + h_idx * D + d0;
    float kf[8], vf[8];
    qsa_k4v4::detail::load_vec8_f32(KV_in + kv_in_off, kf);
    qsa_k4v4::detail::load_vec8_f32(KV_in + kv_in_off + C_kv, vf);
    qsa_k4v4::detail::apply_qsa_rmsnorm_rope_vec8<D, N_ROT>(kf, k_gamma, tid, lane, d0, pos, rope_theta, eps);

    const int phys_page   = __ldg(page_table + (pos >> 9));
    const int blk_in_page = (pos & 511) >> 2;
    const int tok_in_blk  = pos & 3;
    detail::quantize_store_k6v4_token_d256(
        kf, vf, lane, KV_pages_k6v4, KV_pages_sc, phys_page, h_idx, Hkv, blk_in_page, tok_in_blk);
}

template <int D = 256, typename TailT = __half, typename SrcT = __nv_bfloat16>
static __global__ void __launch_bounds__(128, 6)
qsa_k6v4_tail_prefill_write_kv_kernel(
    const SrcT*    __restrict__ K_in,
    const SrcT*    __restrict__ V_in,
    TailT*         __restrict__ K_tail,
    TailT*         __restrict__ V_tail,
    int32_t*       __restrict__ tail_page_ids,
    uint32_t*      __restrict__ KV_pages_k6v4,
    float*         __restrict__ KV_pages_sc,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_ids,
    int T, int Hkv, int tail_pages
) {
    static_assert(D == 256, "qsa_k6v4_tail_prefill_write_kv_kernel requires D == 256");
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
        const int phys_page   = __ldg(page_table + lp);
        const int blk_in_page = (pos & 511) >> 2;
        const int tok_in_blk  = pos & 3;
        detail::quantize_store_k6v4_token_d256(
            kf, vf, lane, KV_pages_k6v4, KV_pages_sc, phys_page, hkv, Hkv, blk_in_page, tok_in_blk);
    }
}

// Public Launcher: Fused Q/K RMSNorm + Partial IMRoPE + K6V4 History / Rolling FP16 Tail Write
template <int D = 256, int N_ROT = 64, typename TailT = __half>
inline void launch_qsa_k6v4_tail_fused_norm_rope_write_kv(
    const __nv_bfloat16* QG_in,
    const __nv_bfloat16* KV_in,
    __nv_bfloat16* Q_out,
    const float* q_gamma,
    const float* k_gamma,
    const qsa_k4v4::RollingTailView<TailT>& tail,
    uint32_t* KV_pages_k6v4,
    float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    int T, int Hq, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    cudaStream_t stream = nullptr,
    __nv_bfloat16* Gate_out = nullptr
) {
    if (T <= 0 || (Hq + Hkv) <= 0) return;
    const dim3 grid_all((T + 3) / 4, Hq + Hkv);

    if (tail.tail_pages <= 0) {
        qsa_k6v4_tail_fused_norm_rope_prefill_scatter_kernel<D, N_ROT, TailT><<<grid_all, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma,
            nullptr, nullptr, nullptr, KV_pages_k6v4, KV_pages_sc,
            page_table, pos_ids, T, Hq, Hkv, 0, rope_theta, eps, Gate_out);
        return;
    }

    if (T > kPageTokens) {
        if (Hkv > 0) {
            qsa_k6v4_flush_aged_tail_slots_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv, tail.tail_pages), 256, 0, stream>>>(
                tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k6v4, KV_pages_sc,
                page_table, pos_ids, T, Hkv, tail.tail_pages);
        }
        qsa_k6v4_tail_fused_norm_rope_prefill_scatter_kernel<D, N_ROT, TailT><<<grid_all, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma,
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k6v4, KV_pages_sc,
            page_table, pos_ids, T, Hq, Hkv, tail.tail_pages, rope_theta, eps, Gate_out);
        return;
    }

    if (Hkv > 0) {
        qsa_k6v4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), 256, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k6v4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages, /*target_slot_mode=*/0);
    }
    if (T > 1 && Hkv > 0) {
        qsa_k4v4::qsa_k4v4_tail_fused_norm_rope_scatter_kernel<D, N_ROT, TailT, 1><<<dim3((T + 3) / 4, Hkv), 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hq, Hkv, tail.tail_pages, rope_theta, eps, Gate_out);
        qsa_k6v4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), 256, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k6v4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages, /*target_slot_mode=*/1);
        qsa_k4v4::qsa_k4v4_tail_fused_norm_rope_scatter_kernel<D, N_ROT, TailT, 2><<<grid_all, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hq, Hkv, tail.tail_pages, rope_theta, eps, Gate_out);
    } else {
        qsa_k4v4::qsa_k4v4_tail_fused_norm_rope_scatter_kernel<D, N_ROT, TailT, 0><<<grid_all, 128, 0, stream>>>(
            QG_in, KV_in, Q_out, q_gamma, k_gamma, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hq, Hkv, tail.tail_pages, rope_theta, eps, Gate_out);
    }
}

// Public Launcher: Post-RoPE K,V Write (K6V4 History + Rolling FP16 Tail)
template <int D = 256, typename TailT = __half, typename SrcT = __nv_bfloat16>
inline void launch_qsa_k6v4_tail_write_kv(
    const SrcT* K_in,
    const SrcT* V_in,
    const qsa_k4v4::RollingTailView<TailT>& tail,
    uint32_t* KV_pages_k6v4,
    float* KV_pages_sc,
    const int32_t* page_table,
    const int32_t* pos_ids,
    int T, int Hkv,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || Hkv <= 0) return;
    const dim3 grid_kv((T + 3) / 4, Hkv);

    if (tail.tail_pages <= 0) {
        qsa_k6v4_tail_prefill_write_kv_kernel<D, TailT, SrcT><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, nullptr, nullptr, nullptr, KV_pages_k6v4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, 0);
        return;
    }

    if (T > kPageTokens) {
        qsa_k6v4_flush_aged_tail_slots_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv, tail.tail_pages), 256, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k6v4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages);
        qsa_k6v4_tail_prefill_write_kv_kernel<D, TailT, SrcT><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k6v4, KV_pages_sc,
            page_table, pos_ids, T, Hkv, tail.tail_pages);
        return;
    }

    qsa_k6v4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), 256, 0, stream>>>(
        tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k6v4, KV_pages_sc,
        page_table, pos_ids, T, Hkv, tail.tail_pages, /*target_slot_mode=*/0);
    if (T > 1) {
        qsa_k4v4::qsa_k4v4_tail_scatter_kv_kernel<D, TailT, SrcT, 1><<<grid_kv, 128, 0, stream>>>(
            K_in, V_in, tail.K_tail, tail.V_tail, tail.tail_page_ids,
            pos_ids, T, Hkv, tail.tail_pages, 0);
        qsa_k6v4_flush_tail_page_if_needed_kernel<D, TailT><<<dim3(kBlocksPerPage / 2, Hkv), 256, 0, stream>>>(
            tail.K_tail, tail.V_tail, tail.tail_page_ids, KV_pages_k6v4, KV_pages_sc,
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
// 3) Split-K FlashDecode + Reduce-Gate (H256 K6V4 + Rolling FP16 Tail)
//    - 100% CUDA-Graph capturable, 0 B spills, 0 B stack!
// ============================================================================
template <int D = 256, typename TailT = __half>
static __global__ void __launch_bounds__(256, 2)
qsa_k6v4_tail_decode_split_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t*      __restrict__ KV_pages_k6v4,
    const float*         __restrict__ KV_pages_sc,
    qsa_k4v4::RollingTailConstView<TailT> tail,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    const int32_t*       __restrict__ sparse_blocks, int n_sparse_blocks,
    float*               __restrict__ part_m,
    float*               __restrict__ part_l,
    float*               __restrict__ part_o,
    int T, int Hq, int Hkv,
    float scale,
    int S_splits
) {
    static_assert(D == 256, "qsa_k6v4_tail_decode_split_kernel requires D == 256");
    constexpr float kLog2e = 1.4426950408889634f;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 8) ? 1 : ((gqa + 7) >> 3);
    const int split_id = static_cast<int>(blockIdx.x) / n_hq_grp;
    const int hq_grp   = static_cast<int>(blockIdx.x) % n_hq_grp;
    const int hkv      = static_cast<int>(blockIdx.y);
    const int t        = static_cast<int>(blockIdx.z);
    if (t >= T || hkv >= Hkv || split_id >= S_splits) return;

    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int hq_local = hq_grp * 8 + warp;
    const int hq       = hkv * gqa + hq_local;

    __shared__ int32_t sh_tail_ids[qsa_k4v4::kMaxTailPages];
    if (threadIdx.x < qsa_k4v4::kMaxTailPages) {
        sh_tail_ids[threadIdx.x] = (threadIdx.x < tail.tail_pages && tail.tail_page_ids != nullptr)
            ? __ldg(tail.tail_page_ids + threadIdx.x) : -1;
    }
    __syncthreads();

    if (hq_local >= gqa || hq >= Hq) return;

    const int pos         = __ldg(pos_ids + t);
    const int causal_len  = pos + 1;
    const int total_blks  = (causal_len + 3) >> 2;
    const bool use_sparse = (sparse_blocks != nullptr && n_sparse_blocks > 0 && total_blks > n_sparse_blocks);
    const int n_work      = use_sparse ? n_sparse_blocks : total_blks;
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

    const size_t q_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
    const float sc_log2 = scale * kLog2e;
    float q_rot[8];
    qsa_k4v4::detail::load_vec8_f32(Q + q_off, q_rot);
    qsa_k4v4_detail::wht256_warp_8(q_rot, lane, sc_log2);

    const qsa_k4v4::detail::PackedTailQ4<TailT> pq_tail =
        qsa_k4v4::detail::load_packed_tail_q4<TailT>(Q + q_off, sc_log2);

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
            detail::k6v4_block_step_d256(
                KV_pages_k6v4, KV_pages_sc, phys_page, blk_in_page, hkv, Hkv,
                kv_base_pos, causal_len, lane, q_rot, o_hist, m_hist, l_hist);
        }
    }

    // Rotate `o_tail` ONCE into H256 space and merge with `o_hist` into single-buffer `part_o`!
    if (l_tail > 0.0f) {
        qsa_k4v4_detail::wht256_warp_8(o_tail, lane);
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

// Reduce-Gate-Unrotate Epilogue (exact inverse H256 = (H4 (x) H64))
template <int D = 256, bool FUSE_H64_ROT = false>
static __global__ void __launch_bounds__(128, 6)
qsa_k6v4_tail_decode_reduce_kernel(
    const float*         __restrict__ part_m,
    const float*         __restrict__ part_l,
    const float*         __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16*       __restrict__ Y,
    int T, int Hq, int gate_row_stride,
    int S_splits
) {
    static_assert(D == 256, "qsa_k6v4_tail_decode_reduce_kernel requires D == 256");
    const int hq   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    if (t >= T || hq >= Hq) return;

    const int tid  = threadIdx.x; // 0..127 (2 dims/thread -> 256 dims)
    const int warp = tid >> 5;    // 0..3 (quarter 0..3)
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
        for (int s = lane; s < S_splits; s += 32) m_max = fmaxf(m_max, sh_m[s]);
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

    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + tid * 2;
    const int j = lane * 2;

    if constexpr (FUSE_H64_ROT) {
        if (gate == nullptr) {
            // Exact algebraic identity: H64(H256(O_rot)) == (H4 x I_64)(O_rot)
            sh_o[tid * 2 + 0] = o0 * (inv_l * 0.5f);
            sh_o[tid * 2 + 1] = o1 * (inv_l * 0.5f);
            __syncthreads();
            const float2 q0 = *reinterpret_cast<const float2*>(&sh_o[  0 + j]);
            const float2 q1 = *reinterpret_cast<const float2*>(&sh_o[ 64 + j]);
            const float2 q2 = *reinterpret_cast<const float2*>(&sh_o[128 + j]);
            const float2 q3 = *reinterpret_cast<const float2*>(&sh_o[192 + j]);
            const float s1 = (warp & 1) ? -1.0f : 1.0f;
            const float s2 = (warp & 2) ? -1.0f : 1.0f;
            const float y0 = (q0.x + s1 * q1.x) + s2 * (q2.x + s1 * q3.x);
            const float y1 = (q0.y + s1 * q1.y) + s2 * (q2.y + s1 * q3.y);
            __half* Yh = reinterpret_cast<__half*>(Y) + y_off;
            *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(y0, y1);
            return;
        }
    }

    // Full inverse H256 = (H4 (x) H64) with scale 1/16
    qsa_k4v4_detail::wht64_warp_2_unscaled(o0, o1, lane);
    const float sc256 = inv_l * 0.0625f;
    sh_o[tid * 2 + 0] = o0 * sc256;
    sh_o[tid * 2 + 1] = o1 * sc256;
    __syncthreads();

    const float2 q0 = *reinterpret_cast<const float2*>(&sh_o[  0 + j]);
    const float2 q1 = *reinterpret_cast<const float2*>(&sh_o[ 64 + j]);
    const float2 q2 = *reinterpret_cast<const float2*>(&sh_o[128 + j]);
    const float2 q3 = *reinterpret_cast<const float2*>(&sh_o[192 + j]);
    const float s1 = (warp & 1) ? -1.0f : 1.0f;
    const float s2 = (warp & 2) ? -1.0f : 1.0f;
    float y0 = (q0.x + s1 * q1.x) + s2 * (q2.x + s1 * q3.x);
    float y1 = (q0.y + s1 * q1.y) + s2 * (q2.y + s1 * q3.y);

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

template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_k6v4_tail_decode(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k6v4,
    const float* KV_pages_sc,
    const qsa_k4v4::RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* pos_ids,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    int S_splits = kK6V4FlashSplits,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || S_splits <= 0) return;
    if (S_splits > kMaxDecodeSplits) S_splits = kMaxDecodeSplits;
    const float scale  = 1.0f / std::sqrt(static_cast<float>(D));
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 8) ? 1 : ((gqa + 7) >> 3);
    const int threads  = (n_hq_grp == 1) ? (gqa * 32) : 256;
    qsa_k6v4_tail_decode_split_kernel<D, TailT><<<dim3(S_splits * n_hq_grp, Hkv, T), threads, 0, stream>>>(
        Q, KV_pages_k6v4, KV_pages_sc, tail, page_table, pos_ids,
        sparse_blocks, n_sparse_blocks, part_m, part_l, part_o,
        T, Hq, Hkv, scale, S_splits);
    qsa_k6v4_tail_decode_reduce_kernel<D, FUSE_H64_ROT><<<dim3(Hq, T), 128, 0, stream>>>(
        part_m, part_l, part_o, gate, Y, T, Hq, gate_row_stride, S_splits);
}

// Tree-Verify Reduce-Gate Kernel (unrotates committed H256 Split-K once, then merges transient tree KV)
template <int D = 256, bool FUSE_H64_ROT = false>
static __global__ void __launch_bounds__(128, 4)
qsa_k6v4_tail_decode_tree_reduce_kernel(
    const float*         __restrict__ part_m,
    const float*         __restrict__ part_l,
    const float*         __restrict__ part_o,
    const __nv_bfloat16* __restrict__ Q_tree,
    const __nv_bfloat16* __restrict__ K_tree,
    const __nv_bfloat16* __restrict__ V_tree,
    const uint32_t*      __restrict__ ancestor_mask,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16*       __restrict__ Y,
    int T, int Hq, int Hkv,
    int base_pos_arg,
    float scale,
    int gate_row_stride,
    int S_splits,
    const int32_t*       __restrict__ d_base_pos = nullptr
) {
    static_assert(D == 256, "qsa_k6v4_tail_decode_tree_reduce_kernel requires D == 256");
    const int hq   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (hq >= Hq || t >= T) return;

    const int hkv = hq / (Hq / Hkv);
    const int base_pos = (d_base_pos != nullptr) ? __ldg(d_base_pos) : base_pos_arg;
    const uint32_t anc_mask = __ldg(ancestor_mask + t);

    __shared__ float sh_m[kMaxDecodeSplits];
    __shared__ float sh_w[kMaxDecodeSplits];
    __shared__ __align__(16) float sh_o[D];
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
            sh_o[tid * 2 + 0] = o0 * 0.0625f;
            sh_o[tid * 2 + 1] = o1 * 0.0625f;
            __syncthreads();
            const int j = lane * 2;
            const float2 q0 = *reinterpret_cast<const float2*>(&sh_o[  0 + j]);
            const float2 q1 = *reinterpret_cast<const float2*>(&sh_o[ 64 + j]);
            const float2 q2 = *reinterpret_cast<const float2*>(&sh_o[128 + j]);
            const float2 q3 = *reinterpret_cast<const float2*>(&sh_o[192 + j]);
            const float s1 = (warp & 1) ? -1.0f : 1.0f;
            const float s2 = (warp & 2) ? -1.0f : 1.0f;
            oc0 = (q0.x + s1 * q1.x) + s2 * (q2.x + s1 * q3.x);
            oc1 = (q0.y + s1 * q1.y) + s2 * (q2.y + s1 * q3.y);
            __syncthreads();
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

template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_k6v4_tail_decode_tree(
    const __nv_bfloat16* Q_tree,
    const __nv_bfloat16* K_tree,
    const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_k6v4,
    const float* KV_pages_sc,
    const qsa_k4v4::RollingTailConstView<TailT>& tail,
    const int32_t* page_table,
    const int32_t* committed_pos_ids,
    const int32_t* d_base_pos,
    const uint32_t* ancestor_mask,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    int S_splits = kK6V4FlashSplits,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0
) {
    if (T <= 0 || T > 32 || Hq <= 0 || Hkv <= 0 || S_splits <= 0) return;
    if (S_splits > kMaxDecodeSplits) S_splits = kMaxDecodeSplits;
    const float scale  = 1.0f / std::sqrt(static_cast<float>(D));
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa <= 8) ? 1 : ((gqa + 7) >> 3);
    const int threads  = (n_hq_grp == 1) ? (gqa * 32) : 256;
    qsa_k6v4_tail_decode_split_kernel<D, TailT><<<dim3(S_splits * n_hq_grp, Hkv, T), threads, 0, stream>>>(
        Q_tree, KV_pages_k6v4, KV_pages_sc, tail, page_table, committed_pos_ids,
        sparse_blocks, n_sparse_blocks, part_m, part_l, part_o,
        T, Hq, Hkv, scale, S_splits);
    qsa_k6v4_tail_decode_tree_reduce_kernel<D, FUSE_H64_ROT><<<dim3(Hq, T), 128, 0, stream>>>(
        part_m, part_l, part_o, Q_tree, K_tree, V_tree, ancestor_mask, gate, Y,
        T, Hq, Hkv, 0, scale, gate_row_stride, S_splits, d_base_pos);
}

// ============================================================================
// 4) BF16-TC (mma.sync.m16n8k16) Dense & Sparse Prefill Kernel
//    - Pass 1: H256-rotated K6V4 history blocks -> unrotate O ONCE via H256
//    - Pass 2: Rolling FP16 Tail blocks directly into original-space O!
//    - <= 30 KB SMEM, 0 B dynamic SMEM, 0 B spills, 0 B stack!
// ============================================================================
template <int D = 256, int BMQ = 2, int HQT = 8, typename TailT = __half, bool FUSE_H64_ROT = false>
static __global__ void __launch_bounds__(128, 2)
qsa_k6v4_tail_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t*      __restrict__ KV_pages_k6v4,
    const float*         __restrict__ KV_pages_sc,
    qsa_k4v4::RollingTailConstView<TailT> tail,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    const int32_t*       __restrict__ sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate, int gate_row_stride,
    __nv_bfloat16*       __restrict__ Y,
    int T, int Hq, int Hkv,
    float scale,
    int idx_group
) {
    static_assert(D == 256, "qsa_k6v4_tail_prefill_tc_kernel requires D == 256");
    static_assert(BMQ * HQT <= 16, "BMQ * HQT must fit 1 m16n8k16 M-tile (<= 16)");
    constexpr int kRows = BMQ * HQT;
    constexpr int kStr  = 264;
    constexpr float kLog2e = 1.4426950408889634f;
    (void)idx_group;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + HQT - 1) / HQT;
    const int t_tile   = static_cast<int>(blockIdx.x) / n_hq_grp;
    const int hq_grp   = static_cast<int>(blockIdx.x) % n_hq_grp;
    const int hkv      = static_cast<int>(blockIdx.y);
    const int t0       = t_tile * BMQ;
    const int hq_base  = hkv * gqa + hq_grp * HQT;
    if (t0 >= T || hkv >= Hkv) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 sh_Q[16][kStr];
    __shared__ __align__(16) __nv_bfloat16 sh_K[16][kStr];
    __shared__ __align__(16) __nv_bfloat16 sh_V[16][kStr];
    __shared__ __align__(16) float         sh_S[4][16][16];
    __shared__ __align__(16) __nv_bfloat16 sh_P[16][16];
    __shared__ float                       sh_m[16];
    __shared__ float                       sh_l[16];
    __shared__ float                       sh_exp_old[16];
    __shared__ int32_t                     sh_kv_pos[16];
    __shared__ int32_t                     sh_q_pos[BMQ];
    __shared__ int32_t                     sh_tail_ids[qsa_k4v4::kMaxTailPages];
    __shared__ int32_t                     sh_buf_blks[4];
    __shared__ int32_t                     sh_buf_slots[4];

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
        const int lp    = (blk_id << 2) >> 9;
        const int rslot = qsa_k4v4::detail::ring_slot_of(lp, tail.tail_pages);
        return (sh_tail_ids[rslot] == lp) ? rslot : -1;
    };

    // Load H256-rotated Q into sh_Q for History pass
    for (int r = warp; r < 16; r += 4) {
        const int bt = r / HQT;
        const int hl = r % HQT;
        const int ti = t0 + bt;
        const int hq = hq_base + hl;
        if (r < kRows && ti < T && hq < (hkv + 1) * gqa && hq < Hq) {
            float qv[8];
            qsa_k4v4::detail::load_vec8_f32(Q + (static_cast<size_t>(ti) * Hq + hq) * D + lane * 8, qv);
            qsa_k4v4_detail::wht256_warp_8(qv, lane);
            qsa_k4v4::detail::store_vec8_f32(&sh_Q[r][lane * 8], qv);
        } else {
            *reinterpret_cast<uint4*>(&sh_Q[r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 16) {
        sh_m[tid]       = -1e30f;
        sh_l[tid]       = 0.0f;
        sh_exp_old[tid] = 1.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
    }

    const int max_total_blks = (max_q_pos + 4) >> 2;
    const bool use_sparse    = (sparse_blocks != nullptr && n_sparse_blocks > 0 && max_total_blks > n_sparse_blocks);
    const int32_t* sb_row    = use_sparse ? (sparse_blocks + static_cast<size_t>(t0) * n_sparse_blocks) : nullptr;
    const int n_work         = use_sparse ? n_sparse_blocks : max_total_blks;

    const float sc_log2 = scale * kLog2e;
    const int row0_mma  = lane >> 2;
    const int col0_mma  = (lane & 3) * 2;

    auto run_tc_tile = [&](int n_kv_valid) {
        if (n_kv_valid <= 0) return;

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

        sh_S[warp][row0_mma + 0][col0_mma + 0]     = s0[0];
        sh_S[warp][row0_mma + 0][col0_mma + 1]     = s0[1];
        sh_S[warp][row0_mma + 8][col0_mma + 0]     = s0[2];
        sh_S[warp][row0_mma + 8][col0_mma + 1]     = s0[3];
        sh_S[warp][row0_mma + 0][8 + col0_mma + 0] = s1[0];
        sh_S[warp][row0_mma + 0][8 + col0_mma + 1] = s1[1];
        sh_S[warp][row0_mma + 8][8 + col0_mma + 0] = s1[2];
        sh_S[warp][row0_mma + 8][8 + col0_mma + 1] = s1[3];
        __syncthreads();

        const int r_s    = tid >> 3;
        const int c_sub  = (tid & 7) * 2;
        const int bt_r   = (r_s < kRows) ? (r_s / HQT) : 0;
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

    // Pass 1: Process ALL K6V4 history blocks
    int n_buf = 0;
    int tail_count = 0;

    auto flush_hist_buf = [&]() {
        if (n_buf <= 0) return;
        __syncthreads();
        const int n_kv = n_buf * 4;
        if (warp < n_buf) {
            const int blk_id      = sh_buf_blks[warp];
            const int kv_base_pos = blk_id << 2;
            const int lp          = kv_base_pos >> 9;
            const int blk_in_page = blk_id & 127;
            const int phys_page   = __ldg(page_table + lp);
            const size_t blk_idx  = (static_cast<size_t>(phys_page) * Hkv + hkv) * kBlocksPerPage + blk_in_page;
            const uint32_t* blk_u32 = KV_pages_k6v4 + blk_idx * kK6V4BlockU32;
            const float*    blk_sc  = KV_pages_sc   + blk_idx * 8;

            if (lane < 4) sh_kv_pos[warp * 4 + lane] = kv_base_pos + lane;
            const float sc_my = (lane < 8) ? __ldg(blk_sc + lane) : 0.0f;

            #pragma unroll
            for (int tk = 0; tk < 4; ++tk) {
                const float ksc = __shfl_sync(0xffffffffu, sc_my, tk);
                const float vsc = __shfl_sync(0xffffffffu, sc_my, 4 + tk);
                const uint32_t klo = __ldg(blk_u32 + kK6V4KLoOffU32 + tk * 32 + lane);
                const uint32_t khi = detail::load_warp_u16_from_u32x16(blk_u32 + kK6V4KHiOffU32 + tk * 16, lane);
                const uint32_t vw  = __ldg(blk_u32 + kK6V4VOffU32   + tk * 32 + lane);
                float kv8[8], vv8[8];
                detail::unpack8_s6_f32(klo, khi, ksc, kv8);
                detail::unpack8_s4_f32(vw, vsc, vv8);
                const int row_kv = warp * 4 + tk;
                qsa_k4v4::detail::store_vec8_f32(&sh_K[row_kv][lane * 8], kv8);
                qsa_k4v4::detail::store_vec8_f32(&sh_V[row_kv][lane * 8], vv8);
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

    // Unrotate accumulated history O ONCE by inverse H256
    float* sh_O4 = &sh_S[0][0][0];
    auto unrotate_o_in_place = [&]() {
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
                float ov[8];
                float* rowp = sh_O4 + warp * 256 + lane * 8;
                const float4 v0 = *reinterpret_cast<const float4*>(rowp + 0);
                const float4 v1 = *reinterpret_cast<const float4*>(rowp + 4);
                ov[0] = v0.x; ov[1] = v0.y; ov[2] = v0.z; ov[3] = v0.w;
                ov[4] = v1.x; ov[5] = v1.y; ov[6] = v1.z; ov[7] = v1.w;
                qsa_k4v4_detail::wht256_warp_8(ov, lane);
                *reinterpret_cast<float4*>(rowp + 0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
                *reinterpret_cast<float4*>(rowp + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
            }
            __syncthreads();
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

    unrotate_o_in_place();

    // Pass 2: Rolling FP16 Tail blocks in original space
    if (tail_count > 0) {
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
    }

    // Final Epilogue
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
                    for (int i = 0; i < 8; ++i) o8[i] *= (1.0f / (1.0f + __expf(-gv[i])));
                }
                if constexpr (!FUSE_H64_ROT) {
                    qsa_k4v4::detail::store_vec8_f32(Y + y_off, o8);
                } else {
                    qsa_k4v4_detail::wht64_warp_8(o8, lane);
                    __half* Yh = reinterpret_cast<__half*>(Y) + y_off;
                    qsa_k4v4::detail::store_vec8_f32(Yh, o8);
                }
            }
        }
        __syncthreads();
    }
}

template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_k6v4_tail_prefill_tc(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k6v4,
    const float* KV_pages_sc,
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
        qsa_k6v4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(T, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_k6v4, KV_pages_sc, tail, page_table, pos_ids, nullptr, 0,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
    } else if (gqa >= 8) {
        constexpr int kBMQ = 2, kHQT = 8;
        const int n_t  = (T + kBMQ - 1) / kBMQ;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        qsa_k6v4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(n_t * n_hg, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_k6v4, KV_pages_sc, tail, page_table, pos_ids, nullptr, 0,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
    } else {
        constexpr int kBMQ = 4, kHQT = 4;
        const int n_t  = (T + kBMQ - 1) / kBMQ;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        qsa_k6v4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(n_t * n_hg, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_k6v4, KV_pages_sc, tail, page_table, pos_ids, nullptr, 0,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
    }
}

template <int D = 256, typename TailT = __half, bool FUSE_H64_ROT = false>
inline void launch_qsa_k6v4_tail_sparse_prefill_tc(
    const __nv_bfloat16* Q,
    const uint32_t* KV_pages_k6v4,
    const float* KV_pages_sc,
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
        launch_qsa_k6v4_tail_prefill_tc<D, TailT, FUSE_H64_ROT>(
            Q, KV_pages_k6v4, KV_pages_sc, tail, page_table, pos_ids,
            gate, gate_row_stride, Y, T, Hq, Hkv, stream, scale_override);
        return;
    }
    const float scale = (scale_override > 0.0f) ? scale_override : (1.0f / std::sqrt(static_cast<float>(D)));
    const int gqa = Hq / Hkv;
    if (gqa == 12) {
        constexpr int kBMQ = 1, kHQT = 12;
        qsa_k6v4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(T, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_k6v4, KV_pages_sc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, idx_group);
    } else if (gqa >= 8 && idx_group >= 2) {
        constexpr int kBMQ = 2, kHQT = 8;
        const int n_t  = (T + kBMQ - 1) / kBMQ;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        qsa_k6v4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(n_t * n_hg, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_k6v4, KV_pages_sc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, idx_group);
    } else if (gqa >= 8) {
        constexpr int kBMQ = 1, kHQT = 8;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        qsa_k6v4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(T * n_hg, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_k6v4, KV_pages_sc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
    } else {
        constexpr int kBMQ = 1, kHQT = 4;
        const int n_hg = (gqa + kHQT - 1) / kHQT;
        qsa_k6v4_tail_prefill_tc_kernel<D, kBMQ, kHQT, TailT, FUSE_H64_ROT><<<dim3(T * n_hg, Hkv, 1), 128, 0, stream>>>(
            Q, KV_pages_k6v4, KV_pages_sc, tail, page_table, pos_ids, sparse_blocks, n_sparse_blocks,
            gate, gate_row_stride, Y, T, Hq, Hkv, scale, 1);
    }
}

} // namespace optc::kernels::qsa_k6v4
