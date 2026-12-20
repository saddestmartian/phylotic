// Wave M3 — Standalone L1 Parity, 10x Graph Determinism & Cold-L2 64K/120K A/B Benchmark
// (`tests/test_m3_global_attn.cu`)
//
// Verifies `kernels/dense_global_attn_m3.cuh` (`OPTC_MUSE_GLOBAL_M3=1` & `OPTC_MUSE_GLOBAL_PREFILL_M3=1`):
//   1. API & fallback guards (env switches, null/small scratch, bad T/Hq/Hkv, ungated & strided Gate)
//   2. Exactness vs Wave M2 & exact FP32 GPU reference across K8V8, K4V4, BF16 at:
//        pos = {17, 255, 2048, 16384, 64092} x T = {1, 4, 16, 46, 256, 1024}
//        + `muse_mini` Hq=4/Hkv=2 (gqa=2) guard
//      Criteria: rel_L2 < 0.005, cos > 0.99998, 0 NaN/Inf.
//   3. 10x CUDA Graph replay `diff_bits == 0` across K8V8/K4V4/BF16 (T=1, 16, 46, 1024).
//   4. Cold-L2 A/B benchmark vs Wave M2 at 64K (T=1, T=16, T=46 suffix, T=256 suffix, T=1024 chunk)
//      and 120K (T=1, T=16) with explicit 192 MiB L2 thrash before every timed iteration.

#include "dense_global_attn_m3.cuh"
#include "dense_hybrid_attn.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        std::exit(1); \
    } \
} while (0)

namespace {

using namespace optc::kernels;

// ============================================================================
// Deterministic Synthetic Data Generators (GPU-side for fast 120K population!)
// ============================================================================
__device__ __forceinline__ float hash_sym(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (static_cast<float>(x & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f);
}

// Fill Q [T, Hq, 128] (unit-RMS post-QK-norm) & Gate [T, gate_stride]
static __global__ void fill_q_gate_kernel(
    __nv_bfloat16* Q, __nv_bfloat16* Gate,
    int T, int Hq, int gate_stride, uint32_t seed
) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..127
    if (t >= T || h >= Hq) return;

    const uint32_t key = seed ^ (static_cast<uint32_t>(t) * 2654435761u)
                              ^ (static_cast<uint32_t>(h) * 2246822519u)
                              ^ (static_cast<uint32_t>(d) * 3266489917u);
    float qv = hash_sym(key) * 1.35f;
    // Slight low-freq structure so attention softmax has realistic peaks (not flat uniform!)
    qv += 0.35f * sinf(static_cast<float>((t + h * 3 + d) & 63) * 0.2f);
    // Normalize per-head to unit RMS (matching scaleless QK-norm!)
    __shared__ float sh_ss[4];
    float ss = qv * qv;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_ss[d >> 5] = ss;
    __syncthreads();
    const float tot_ss = sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3];
    qv *= rsqrtf(tot_ss * (1.0f / 128.0f) + 1e-5f);

    Q[(static_cast<size_t>(t) * Hq + h) * 128 + d] = __float2bfloat16(qv);
    if (Gate != nullptr) {
        const float gv = hash_sym(key ^ 0x9E3779B9u) * 2.0f;
        Gate[static_cast<size_t>(t) * gate_stride + static_cast<size_t>(h) * 128 + d] = __float2bfloat16(gv);
    }
}

// Fill Global Paged KV pools (BF16, K8V8, K4V4 simultaneously from the exact same underlying K/V!)
// Grid: (n_tokens, Hkv), Block: 32 (1 warp per token x KV-head)
static __global__ void fill_paged_kv_all_modes_kernel(
    __nv_bfloat16* K_bf16, __nv_bfloat16* V_bf16,
    uint32_t* KV_k8v8, float* KV_k8v8_sc,
    uint32_t* KV_k4v4, float* KV_k4v4_sc,
    const int32_t* page_table,
    int n_tokens, int Hkv, uint32_t seed
) {
    const int pos  = static_cast<int>(blockIdx.x);
    const int hkv  = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 (4 dims/lane)
    if (pos >= n_tokens || hkv >= Hkv) return;

    const int d0 = lane * 4;
    float kf[4], vf[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = d0 + i;
        const uint32_t kk = seed ^ (static_cast<uint32_t>(pos) * 73856093u)
                                 ^ (static_cast<uint32_t>(hkv) * 19349663u)
                                 ^ (static_cast<uint32_t>(d)   * 83492791u);
        kf[i] = hash_sym(kk) + 0.35f * sinf(static_cast<float>((pos + hkv * 5 + d) & 63) * 0.2f);
        // Periodic strong anchor tokens so softmax has sharp peaks across 64K/120K!
        if ((pos & 1023) == 17) kf[i] += 0.8f * cosf(static_cast<float>(d) * 0.15f);
        vf[i] = hash_sym(kk ^ 0x517CC1B7u) * (0.5f + 1.5f * fabsf(hash_sym(static_cast<uint32_t>(pos) * 1664525u + hkv)));
    }
    // Unit-RMS normalize K (matches post-QK-norm)
    float ss = fmaf(kf[0], kf[0], fmaf(kf[1], kf[1], fmaf(kf[2], kf[2], kf[3] * kf[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) kf[i] *= inv_rms;

    const int page_id = page_table[pos >> 9];
    const int slot    = pos & 511;

    // 1. BF16
    if (K_bf16 && V_bf16) {
        uint2 kr, vr;
        auto* kb = reinterpret_cast<__nv_bfloat162*>(&kr);
        auto* vb = reinterpret_cast<__nv_bfloat162*>(&vr);
        kb[0] = __floats2bfloat162_rn(kf[0], kf[1]);
        kb[1] = __floats2bfloat162_rn(kf[2], kf[3]);
        vb[0] = __floats2bfloat162_rn(vf[0], vf[1]);
        vb[1] = __floats2bfloat162_rn(vf[2], vf[3]);
        const size_t off = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + slot) * 128 + d0;
        *reinterpret_cast<uint2*>(K_bf16 + off) = kr;
        *reinterpret_cast<uint2*>(V_bf16 + off) = vr;
    }

    const int blk_in_page = slot >> 2;
    const int tok_in_blk  = slot & 3;
    const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;

    // 2. K8V8
    if (KV_k8v8 && KV_k8v8_sc) {
        float kamax = fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3])));
        float vamax = fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3])));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, o));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, o));
        }
        const float ksc = fmaxf(kamax * (1.0f / 127.0f), 1e-12f);
        const float vsc = fmaxf(vamax * (1.0f / 127.0f), 1e-12f);
        uint32_t* blk_u32 = KV_k8v8 + blk_idx * 256;
        blk_u32[tok_in_blk * 32 + lane] = static_cast<uint32_t>(
            dense_attn_detail::pack4_s8_i32(kf[0], kf[1], kf[2], kf[3], 1.0f / ksc));
        uint8_t* v_bytes = reinterpret_cast<uint8_t*>(blk_u32 + 128);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int8_t vq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf[i] * (1.0f / vsc)))));
            v_bytes[(d0 + i) * 4 + tok_in_blk] = static_cast<uint8_t>(vq);
        }
        if (lane == 0) {
            KV_k8v8_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_k8v8_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
    }

    // 3. K4V4 (H128-rotated!)
    if (KV_k4v4 && KV_k4v4_sc) {
        float kr[4] = {kf[0], kf[1], kf[2], kf[3]};
        float vr[4] = {vf[0], vf[1], vf[2], vf[3]};
        dense_attn_detail::wht128_warp_4(kr, lane);
        dense_attn_detail::wht128_warp_4(vr, lane);
        const float ksc = dense_attn_detail::compute_k4v4_scale_128_warp_4(kr);
        const float vsc = dense_attn_detail::compute_k4v4_scale_128_warp_4(vr);
        uint16_t* blk_u16 = reinterpret_cast<uint16_t*>(KV_k4v4 + blk_idx * 128);
        blk_u16[tok_in_blk * 32 + lane]       = dense_attn_detail::pack4_s4_u16(kr, 1.0f / ksc);
        blk_u16[128 + tok_in_blk * 32 + lane] = dense_attn_detail::pack4_s4_u16(vr, 1.0f / vsc);
        if (lane == 0) {
            KV_k4v4_sc[blk_idx * 8 + tok_in_blk]     = ksc;
            KV_k4v4_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
        }
    }
}

// ============================================================================
// Exact FP32 GPU Reference Kernel (reads exact paged KV for BF16/K8V8/K4V4)
// 1 warp per (t, hq) — fast enough to run up to 64K x T=1024 in milliseconds!
// ============================================================================
template <int KV_MODE>
static __global__ void exact_fp32_global_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ Gate,
    const __nv_bfloat16* __restrict__ K_bf16,
    const __nv_bfloat16* __restrict__ V_bf16,
    const uint32_t*      __restrict__ KV_q,
    const float*         __restrict__ KV_sc,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    float*               __restrict__ Out_f32, // [T, Hq, 128]
    int T, int Hq, int Hkv, int gate_stride, float scale
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int hq   = static_cast<int>(blockIdx.y) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T || hq >= Hq) return;

    const int gqa = Hq / Hkv;
    const int hkv = hq / gqa;
    const int d0  = lane * 4;
    const int causal_len = pos_ids[t] + 1;

    const uint2 qraw = *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t) * Hq + hq) * 128 + d0);
    const auto* qv   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    const float2 q0  = __bfloat1622float2(qv[0]);
    const float2 q1  = __bfloat1622float2(qv[1]);
    float qf[4] = {q0.x, q0.y, q1.x, q1.y};
    if constexpr (KV_MODE == DENSE_KV_K4V4) {
        dense_attn_detail::wht128_warp_4(qf, lane);
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int p = 0; p < causal_len; ++p) {
        const int page_id = page_table[p >> 9];
        const int slot    = p & 511;
        float kf[4], vf[4];
        if constexpr (KV_MODE == DENSE_KV_BF16) {
            const size_t off = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + slot) * 128 + d0;
            const uint2 kr = *reinterpret_cast<const uint2*>(K_bf16 + off);
            const uint2 vr = *reinterpret_cast<const uint2*>(V_bf16 + off);
            const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&kr);
            const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&vr);
            const float2 k0 = __bfloat1622float2(kb[0]), k1 = __bfloat1622float2(kb[1]);
            const float2 v0 = __bfloat1622float2(vb[0]), v1 = __bfloat1622float2(vb[1]);
            kf[0] = k0.x; kf[1] = k0.y; kf[2] = k1.x; kf[3] = k1.y;
            vf[0] = v0.x; vf[1] = v0.y; vf[2] = v1.x; vf[3] = v1.y;
        } else if constexpr (KV_MODE == DENSE_KV_K8V8) {
            const int blk_in_page = slot >> 2;
            const int tok_in_blk  = slot & 3;
            const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
            const uint32_t* blk_u32 = KV_q + blk_idx * 256;
            const float ksc = KV_sc[blk_idx * 8 + tok_in_blk];
            const float vsc = KV_sc[blk_idx * 8 + 4 + tok_in_blk];
            const uint32_t kp = blk_u32[tok_in_blk * 32 + lane];
            kf[0] = static_cast<float>(static_cast<int8_t>(kp & 0xFFu)) * ksc;
            kf[1] = static_cast<float>(static_cast<int8_t>((kp >> 8) & 0xFFu)) * ksc;
            kf[2] = static_cast<float>(static_cast<int8_t>((kp >> 16) & 0xFFu)) * ksc;
            kf[3] = static_cast<float>(static_cast<int8_t>((kp >> 24) & 0xFFu)) * ksc;
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(blk_u32 + 128);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                vf[i] = static_cast<float>(static_cast<int8_t>(vb[(d0 + i) * 4 + tok_in_blk])) * vsc;
            }
        } else {
            const int blk_in_page = slot >> 2;
            const int tok_in_blk  = slot & 3;
            const size_t blk_idx  = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
            const uint16_t* blk_u16 = reinterpret_cast<const uint16_t*>(KV_q + blk_idx * 128);
            const float ksc = KV_sc[blk_idx * 8 + tok_in_blk];
            const float vsc = KV_sc[blk_idx * 8 + 4 + tok_in_blk];
            dense_attn_detail::unpack4_u4_to_f32(blk_u16[tok_in_blk * 32 + lane], kf);
            dense_attn_detail::unpack4_u4_to_f32(blk_u16[128 + tok_in_blk * 32 + lane], vf);
            #pragma unroll
            for (int i = 0; i < 4; ++i) { kf[i] *= ksc; vf[i] *= vsc; }
        }
        float dot = fmaf(qf[0], kf[0], fmaf(qf[1], kf[1], fmaf(qf[2], kf[2], qf[3] * kf[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= scale;
        const float m_new = fmaxf(m_i, dot);
        const float al    = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float w     = expf(dot - m_new);
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = fmaf(w, vf[i], o[i] * al);
        l_i = l_i * al + w;
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o[i] *= inv_l;
    if constexpr (KV_MODE == DENSE_KV_K4V4) {
        dense_attn_detail::wht128_warp_4(o, lane);
    }
    if (Gate != nullptr) {
        const uint2 graw = *reinterpret_cast<const uint2*>(
            Gate + static_cast<size_t>(t) * gate_stride + static_cast<size_t>(hq) * 128 + d0);
        const auto* gb  = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gb[0]);
        const float2 g1 = __bfloat1622float2(gb[1]);
        o[0] *= 1.0f / (1.0f + expf(-g0.x));
        o[1] *= 1.0f / (1.0f + expf(-g0.y));
        o[2] *= 1.0f / (1.0f + expf(-g1.x));
        o[3] *= 1.0f / (1.0f + expf(-g1.y));
    }
    *reinterpret_cast<float4*>(Out_f32 + (static_cast<size_t>(t) * Hq + hq) * 128 + d0) =
        make_float4(o[0], o[1], o[2], o[3]);
}

// Cold-L2 flush kernel (writes 192 MiB > 2x RTX 5090 96 MiB L2!)
static __global__ void flush_l2_kernel(uint4* buf, size_t n_u4, uint32_t tag) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        buf[i] = make_uint4(tag, tag + 1u, tag + 2u, tag + 3u);
    }
}

// Fill SWA ring [Hkv, rcap, 128] or linear chunk [T, Hkv, 128] deterministically
static __global__ void fill_swa_kv_kernel(
    __nv_bfloat16* K_dst, __nv_bfloat16* V_dst,
    int n_rows, int Hkv, uint32_t seed, bool ring_layout
) {
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..127
    if (r >= n_rows || h >= Hkv) return;

    const uint32_t key = seed ^ (static_cast<uint32_t>(r) * 73856093u)
                              ^ (static_cast<uint32_t>(h) * 19349663u)
                              ^ (static_cast<uint32_t>(d) * 83492791u);
    float kv = hash_sym(key) + 0.30f * sinf(static_cast<float>((r + h * 7 + d) & 63) * 0.2f);
    if ((r & 127) == 13) kv += 0.7f * cosf(static_cast<float>(d) * 0.15f);
    float vv = hash_sym(key ^ 0x517CC1B7u) * (0.5f + 1.2f * fabsf(hash_sym(static_cast<uint32_t>(r) * 1664525u + h)));

    __shared__ float sh_ss[4];
    float ss = kv * kv;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_ss[d >> 5] = ss;
    __syncthreads();
    kv *= rsqrtf((sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3]) * (1.0f / 128.0f) + 1e-5f);

    const size_t off = ring_layout
        ? ((static_cast<size_t>(h) * n_rows + r) * 128 + d)
        : ((static_cast<size_t>(r) * Hkv + h) * 128 + d);
    K_dst[off] = __float2bfloat16(kv);
    V_dst[off] = __float2bfloat16(vv);
}

// Fill QKV_G [T, row_stride] deterministically for M4-2b cached RoPE prep testing
static __global__ void fill_qkvg_kernel(__nv_bfloat16* QKV_G, int T, int row_stride, uint32_t seed) {
    const int t = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (t >= T || c >= row_stride) return;
    const uint32_t key = seed ^ (static_cast<uint32_t>(t) * 2654435761u) ^ (static_cast<uint32_t>(c) * 2246822519u);
    const float v = hash_sym(key) * 1.4f + 0.25f * sinf(static_cast<float>((t + c) & 63) * 0.17f);
    QKV_G[static_cast<size_t>(t) * row_stride + c] = __float2bfloat16(v);
}

// Exact FP32 GPU Reference Kernel for SWA (ring + chunk, arbitrary ring_cap, causal + inclusive window)
static __global__ void exact_fp32_swa_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_ring,
    const __nv_bfloat16* __restrict__ V_ring,
    const __nv_bfloat16* __restrict__ K_chunk,
    const __nv_bfloat16* __restrict__ V_chunk,
    const __nv_bfloat16* __restrict__ Gate_src,
    const int32_t*       __restrict__ pos_ids,
    float*               __restrict__ Out_f32,
    int T, int Hq, int Hkv, int swa_window, int rcap,
    int gate_row_stride, int gate_col_offset, float scale
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int hq   = static_cast<int>(blockIdx.y) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T || hq >= Hq) return;

    const int gqa = Hq / Hkv;
    const int hkv = hq / gqa;
    const int d0  = lane * 4;
    const int chunk_start_pos = pos_ids[0];
    const int q_pos           = pos_ids[t];
    const int kv_beg          = max(0, q_pos - (swa_window - 1));

    const uint2 qraw = *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t) * Hq + hq) * 128 + d0);
    const auto* qv   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    const float2 q0  = __bfloat1622float2(qv[0]);
    const float2 q1  = __bfloat1622float2(qv[1]);
    const float qf[4] = {q0.x, q0.y, q1.x, q1.y};

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int p = kv_beg; p <= q_pos; ++p) {
        uint2 kr, vr;
        if (p < chunk_start_pos) {
            const int slot = ((rcap & (rcap - 1)) == 0) ? (p & (rcap - 1)) : (p % rcap);
            const size_t off = (static_cast<size_t>(hkv) * rcap + slot) * 128 + d0;
            kr = *reinterpret_cast<const uint2*>(K_ring + off);
            vr = *reinterpret_cast<const uint2*>(V_ring + off);
        } else {
            const int c_idx = p - chunk_start_pos;
            const size_t off = (static_cast<size_t>(c_idx) * Hkv + hkv) * 128 + d0;
            kr = *reinterpret_cast<const uint2*>(K_chunk + off);
            vr = *reinterpret_cast<const uint2*>(V_chunk + off);
        }
        const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&kr);
        const auto* vb = reinterpret_cast<const __nv_bfloat162*>(&vr);
        const float2 k0 = __bfloat1622float2(kb[0]), k1 = __bfloat1622float2(kb[1]);
        const float2 v0 = __bfloat1622float2(vb[0]), v1 = __bfloat1622float2(vb[1]);
        float dot = fmaf(qf[0], k0.x, fmaf(qf[1], k0.y, fmaf(qf[2], k1.x, qf[3] * k1.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= scale;
        const float m_new = fmaxf(m_i, dot);
        const float al    = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float w     = expf(dot - m_new);
        o[0] = fmaf(w, v0.x, o[0] * al);
        o[1] = fmaf(w, v0.y, o[1] * al);
        o[2] = fmaf(w, v1.x, o[2] * al);
        o[3] = fmaf(w, v1.y, o[3] * al);
        l_i = l_i * al + w;
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o[i] *= inv_l;
    if (Gate_src != nullptr) {
        const uint2 graw = *reinterpret_cast<const uint2*>(
            Gate_src + static_cast<size_t>(t) * gate_row_stride + gate_col_offset + static_cast<size_t>(hq) * 128 + d0);
        const auto* gb  = reinterpret_cast<const __nv_bfloat162*>(&graw);
        const float2 g0 = __bfloat1622float2(gb[0]);
        const float2 g1 = __bfloat1622float2(gb[1]);
        o[0] *= 1.0f / (1.0f + expf(-g0.x));
        o[1] *= 1.0f / (1.0f + expf(-g0.y));
        o[2] *= 1.0f / (1.0f + expf(-g1.x));
        o[3] *= 1.0f / (1.0f + expf(-g1.y));
    }
    *reinterpret_cast<float4*>(Out_f32 + (static_cast<size_t>(t) * Hq + hq) * 128 + d0) =
        make_float4(o[0], o[1], o[2], o[3]);
}

struct ParityStats {
    double rel_l2 = 0.0;
    double cos    = 0.0;
    int    n_bad  = 0;
};

ParityStats compare_bf16_vs_f32(const std::vector<__nv_bfloat16>& got, const std::vector<float>& ref) {
    ParityStats st;
    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = __bfloat162float(got[i]);
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) { ++st.n_bad; continue; }
        const double dg = g, dr = r;
        num += (dg - dr) * (dg - dr);
        den += dr * dr;
        dot += dg * dr;
        n1  += dg * dg;
        n2  += dr * dr;
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    st.cos    = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    return st;
}

ParityStats compare_bf16_vs_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    ParityStats st;
    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) { ++st.n_bad; continue; }
        const double da = fa, db = fb;
        num += (da - db) * (da - db);
        den += db * db;
        dot += da * db;
        n1  += da * da;
        n2  += db * db;
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    st.cos    = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    return st;
}

void launch_wave_m2_baseline(
    DenseKvMode mode,
    const __nv_bfloat16* d_Q, const __nv_bfloat16* d_Gate,
    const __nv_bfloat16* d_K_bf16, const __nv_bfloat16* d_V_bf16,
    const uint32_t* d_KV_q, const float* d_KV_sc,
    const int32_t* d_page_table, const int32_t* d_pos_ids,
    __nv_bfloat16* d_Out,
    float* d_pm, float* d_pl, float* d_po,
    int T, int Hq, int Hkv, int gate_stride, float scale, cudaStream_t st
) {
    const int gqa    = Hq / Hkv;
    const int q_grps = (gqa + 7) >> 3;
    const int q_blks = (T * gqa + 63) / 64;
    if (T <= 16) {
        if (mode == DENSE_KV_BF16) {
            dense_global_decode_split_bf16_kernel<<<dim3(kDenseAttnGlobalSplits, Hkv * q_grps, T), 256, 0, st>>>(
                d_Q, d_K_bf16, d_V_bf16, d_page_table, d_pos_ids,
                d_pm, d_pl, d_po, T, Hq, Hkv, kDenseAttnGlobalSplits, scale, 0);
            dense_attn_reduce_gate_kernel<false><<<dim3((Hq + 3) / 4, T), 128, 0, st>>>(
                d_pm, d_pl, d_po, d_Gate, d_Out, T, Hq, kDenseAttnGlobalSplits, gate_stride, 0);
        } else if (mode == DENSE_KV_K8V8) {
            dense_global_decode_split_k8v8_kernel<<<dim3(kDenseAttnGlobalSplits, Hkv * q_grps, T), 256, 0, st>>>(
                d_Q, d_KV_q, d_KV_sc, d_page_table, d_pos_ids,
                d_pm, d_pl, d_po, T, Hq, Hkv, kDenseAttnGlobalSplits, scale, 0);
            dense_attn_reduce_gate_kernel<false><<<dim3((Hq + 3) / 4, T), 128, 0, st>>>(
                d_pm, d_pl, d_po, d_Gate, d_Out, T, Hq, kDenseAttnGlobalSplits, gate_stride, 0);
        } else {
            dense_global_decode_split_k4v4_kernel<<<dim3(kDenseAttnGlobalSplits, Hkv * q_grps, T), 256, 0, st>>>(
                d_Q, d_KV_q, d_KV_sc, d_page_table, d_pos_ids,
                d_pm, d_pl, d_po, T, Hq, Hkv, kDenseAttnGlobalSplits, scale, 0);
            dense_attn_reduce_gate_kernel<true><<<dim3((Hq + 3) / 4, T), 128, 0, st>>>(
                d_pm, d_pl, d_po, d_Gate, d_Out, T, Hq, kDenseAttnGlobalSplits, gate_stride, 0);
        }
    } else {
        if (mode == DENSE_KV_BF16) {
            dense_global_prefill_tc_kernel<DENSE_KV_BF16><<<dim3(q_blks, Hkv), 128, 0, st>>>(
                d_Q, d_K_bf16, d_V_bf16, nullptr, nullptr, d_Gate, d_Out,
                d_page_table, d_pos_ids, T, Hq, Hkv, gate_stride, 0, scale);
        } else if (mode == DENSE_KV_K8V8) {
            dense_global_prefill_tc_kernel<DENSE_KV_K8V8><<<dim3(q_blks, Hkv), 128, 0, st>>>(
                d_Q, nullptr, nullptr, d_KV_q, d_KV_sc, d_Gate, d_Out,
                d_page_table, d_pos_ids, T, Hq, Hkv, gate_stride, 0, scale);
        } else {
            dense_global_prefill_tc_kernel<DENSE_KV_K4V4><<<dim3(q_blks, Hkv), 128, 0, st>>>(
                d_Q, nullptr, nullptr, d_KV_q, d_KV_sc, d_Gate, d_Out,
                d_page_table, d_pos_ids, T, Hq, Hkv, gate_stride, 0, scale);
        }
    }
}

bool launch_wave_m3(
    DenseKvMode mode,
    const __nv_bfloat16* d_Q, const __nv_bfloat16* d_Gate,
    const __nv_bfloat16* d_K_bf16, const __nv_bfloat16* d_V_bf16,
    const uint32_t* d_KV_q, const float* d_KV_sc,
    const int32_t* d_page_table, const int32_t* d_pos_ids,
    __nv_bfloat16* d_Out,
    int T, int Hq, int Hkv, float scale, int max_splits,
    void* d_scratch, size_t scratch_bytes, cudaStream_t st, int gate_stride
) {
    if (T <= 16) {
        if (mode == DENSE_KV_BF16)
            return launch_dense_global_decode_m3_bf16(d_Q, d_Gate, d_K_bf16, d_V_bf16, d_page_table, d_pos_ids, d_Out,
                                                      T, Hq, Hkv, scale, max_splits, d_scratch, scratch_bytes, st, gate_stride);
        if (mode == DENSE_KV_K8V8)
            return launch_dense_global_decode_m3_k8v8(d_Q, d_Gate, d_KV_q, d_KV_sc, d_page_table, d_pos_ids, d_Out,
                                                      T, Hq, Hkv, scale, max_splits, d_scratch, scratch_bytes, st, gate_stride);
        return launch_dense_global_decode_m3_k4v4(d_Q, d_Gate, d_KV_q, d_KV_sc, d_page_table, d_pos_ids, d_Out,
                                                  T, Hq, Hkv, scale, max_splits, d_scratch, scratch_bytes, st, gate_stride);
    } else {
        if (mode == DENSE_KV_BF16)
            return launch_dense_global_prefill_m3_bf16(d_Q, d_Gate, d_K_bf16, d_V_bf16, d_page_table, d_pos_ids, d_Out,
                                                       T, Hq, Hkv, scale, max_splits, d_scratch, scratch_bytes, st, gate_stride);
        if (mode == DENSE_KV_K8V8)
            return launch_dense_global_prefill_m3_k8v8(d_Q, d_Gate, d_KV_q, d_KV_sc, d_page_table, d_pos_ids, d_Out,
                                                       T, Hq, Hkv, scale, max_splits, d_scratch, scratch_bytes, st, gate_stride);
        return launch_dense_global_prefill_m3_k4v4(d_Q, d_Gate, d_KV_q, d_KV_sc, d_page_table, d_pos_ids, d_Out,
                                                   T, Hq, Hkv, scale, max_splits, d_scratch, scratch_bytes, st, gate_stride);
    }
}

const char* mode_name(DenseKvMode m) {
    return (m == DENSE_KV_BF16) ? "BF16" : ((m == DENSE_KV_K8V8) ? "K8V8" : "K4V4");
}

} // namespace

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("========================================================================\n");
    printf("Wave M3 Global Attention Verification & Cold-L2 Benchmark\n");
    printf("GPU 0: %s (%d SMs, L2=%.1f MiB, VRAM=%.1f GiB)\n",
           prop.name, prop.multiProcessorCount,
           static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
           static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    printf("========================================================================\n");

    const float scale = 3.87f / std::sqrt(128.0f);
    const int Hq_main = 32, Hkv_main = 2;
    const int max_ctx = 122880; // 120K tokens (240 pages of 512)
    const int n_pages = max_ctx / 512;
    const int max_T   = 1024;
    const int max_sp  = 170;

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));

    // Allocate Global KV pages (BF16 + K8V8 + K4V4 for 120K tokens, Hkv=2)
    const size_t bf16_elems  = static_cast<size_t>(n_pages) * Hkv_main * 512ULL * 128ULL;
    const size_t k8_u32      = static_cast<size_t>(n_pages) * Hkv_main * 128ULL * 256ULL;
    const size_t k4_u32      = static_cast<size_t>(n_pages) * Hkv_main * 128ULL * 128ULL;
    const size_t sc_floats   = static_cast<size_t>(n_pages) * Hkv_main * 128ULL * 8ULL;

    __nv_bfloat16 *d_K_bf16 = nullptr, *d_V_bf16 = nullptr;
    uint32_t *d_KV_k8 = nullptr, *d_KV_k4 = nullptr;
    float *d_sc_k8 = nullptr, *d_sc_k4 = nullptr;
    int32_t *d_page_table = nullptr, *d_pos_ids = nullptr;

    CHECK_CUDA(cudaMalloc(&d_K_bf16, bf16_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_V_bf16, bf16_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_KV_k8,  k8_u32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sc_k8,  sc_floats * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_KV_k4,  k4_u32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sc_k4,  sc_floats * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_page_table, n_pages * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos_ids,    max_T * sizeof(int32_t)));

    // Non-trivial shuffled page table to catch any linear page_id assumptions!
    std::vector<int32_t> h_pt(n_pages);
    for (int i = 0; i < n_pages; ++i) h_pt[i] = (i * 73 + 19) % n_pages;
    CHECK_CUDA(cudaMemcpy(d_page_table, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Populate 120K paged KV across all 3 modes
    fill_paged_kv_all_modes_kernel<<<dim3(max_ctx, Hkv_main), 32, 0, st>>>(
        d_K_bf16, d_V_bf16, d_KV_k8, d_sc_k8, d_KV_k4, d_sc_k4,
        d_page_table, max_ctx, Hkv_main, 0x13572468u);
    CHECK_CUDA(cudaStreamSynchronize(st));

    // Query, Gate (strided layout simulating QKV_G + gate_off!), Outputs, Refs, Scratches
    const int gate_stride_main = 2 * Hq_main * 128 + 2 * Hkv_main * 128; // matches QKV_G row_stride!
    __nv_bfloat16 *d_Q = nullptr, *d_Gate = nullptr, *d_Out_m3 = nullptr, *d_Out_m2 = nullptr;
    float *d_Ref_f32 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_Q,      static_cast<size_t>(max_T) * Hq_main * 128 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Gate,   static_cast<size_t>(max_T) * gate_stride_main * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Out_m3, static_cast<size_t>(max_T) * Hq_main * 128 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Out_m2, static_cast<size_t>(max_T) * Hq_main * 128 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Ref_f32,static_cast<size_t>(max_T) * Hq_main * 128 * sizeof(float)));

    fill_q_gate_kernel<<<dim3(max_T, Hq_main), 128, 0, st>>>(
        d_Q, d_Gate, max_T, Hq_main, gate_stride_main, 0xCAFEBABEu);
    CHECK_CUDA(cudaStreamSynchronize(st));

    // Wave M2 scratch (16 x 32 x 32)
    float *d_m2_pm = nullptr, *d_m2_pl = nullptr, *d_m2_po = nullptr;
    CHECK_CUDA(cudaMalloc(&d_m2_pm, 16ULL * Hq_main * kDenseAttnGlobalSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_m2_pl, 16ULL * Hq_main * kDenseAttnGlobalSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_m2_po, 16ULL * Hq_main * kDenseAttnGlobalSplits * 128ULL * sizeof(float)));

    // Wave M3 scratch
    const size_t m3_scratch_bytes = dense_global_m3_scratch_bytes(256, Hq_main, max_sp);
    void* d_m3_scratch = nullptr;
    CHECK_CUDA(cudaMalloc(&d_m3_scratch, m3_scratch_bytes));
    printf("[INFO] dense_global_m3_scratch_bytes(256, 32, %d) = %.2f MiB\n",
           max_sp, static_cast<double>(m3_scratch_bytes) / (1024.0 * 1024.0));

    // ------------------------------------------------------------------------
    // 1. API & Fallback Guards
    // ------------------------------------------------------------------------
    printf("\n[1/4] Testing API & fallback guards...\n");
    CHECK(dense_global_m3_scratch_bytes(0, 32, 128) == 0ULL, "zero max_T");
    CHECK(dense_global_m3_scratch_bytes(16, 0, 128) == 0ULL, "zero Hq");
    CHECK(dense_global_m3_scratch_bytes(16, 32, 0)  == 0ULL, "zero max_splits");
    CHECK(!launch_dense_global_decode_m3_k8v8(d_Q, d_Gate, d_KV_k8, d_sc_k8, d_page_table, d_pos_ids, d_Out_m3,
                                              1, 32, 2, scale, max_sp, nullptr, m3_scratch_bytes, st),
          "null scratch must return false");
    CHECK(!launch_dense_global_decode_m3_k8v8(d_Q, d_Gate, d_KV_k8, d_sc_k8, d_page_table, d_pos_ids, d_Out_m3,
                                              1, 32, 2, scale, max_sp, d_m3_scratch, 128ULL, st),
          "undersized scratch must return false");
    CHECK(!launch_dense_global_decode_m3_k8v8(d_Q, d_Gate, d_KV_k8, d_sc_k8, d_page_table, d_pos_ids, d_Out_m3,
                                              17, 32, 2, scale, max_sp, d_m3_scratch, m3_scratch_bytes, st),
          "T>16 decode must return false");
    CHECK(!launch_dense_global_decode_m3_k8v8(d_Q, d_Gate, d_KV_k8, d_sc_k8, d_page_table, d_pos_ids, d_Out_m3,
                                              1, 31, 2, scale, max_sp, d_m3_scratch, m3_scratch_bytes, st),
          "Hq%Hkv!=0 must return false");
    optc_set_muse_global_m3(false);
    CHECK(!launch_dense_global_decode_m3_k8v8(d_Q, d_Gate, d_KV_k8, d_sc_k8, d_page_table, d_pos_ids, d_Out_m3,
                                              1, 32, 2, scale, max_sp, d_m3_scratch, m3_scratch_bytes, st),
          "OPTC_MUSE_GLOBAL_M3=0 must return false");
    optc_set_muse_global_m3(true);
    optc_set_muse_global_prefill_m3(false);
    CHECK(!launch_dense_global_prefill_m3_k8v8(d_Q, d_Gate, d_KV_k8, d_sc_k8, d_page_table, d_pos_ids, d_Out_m3,
                                               46, 32, 2, scale, max_sp, d_m3_scratch, m3_scratch_bytes, st),
          "OPTC_MUSE_GLOBAL_PREFILL_M3=0 must return false");
    optc_set_muse_global_prefill_m3(true);
    printf("  [PASS] All API & fallback guards passed.\n");

    // ------------------------------------------------------------------------
    // 2. Exactness Matrix vs FP32 Ref & Wave M2
    //    pos = {17, 255, 2048, 16384, 64092} x T = {1, 4, 16, 46, 256, 1024}
    //    across K8V8, K4V4, BF16 + ungated check + muse_mini (Hq=4, Hkv=2)!
    // ------------------------------------------------------------------------
    printf("\n[2/4] Exactness sweep (K8V8 / K4V4 / BF16 x pos={17,255,2048,16384,64092} x T={1,4,16,46,256,1024})...\n");
    const int test_pos[] = {17, 255, 2048, 16384, 64092};
    const int test_T[]   = {1, 4, 16, 46, 256, 1024};
    const DenseKvMode modes[] = {DENSE_KV_K8V8, DENSE_KV_K4V4, DENSE_KV_BF16};

    double worst_rel_ref = 0.0, worst_cos_ref = 1.0;
    double worst_rel_m2  = 0.0, worst_cos_m2  = 1.0;
    int total_cases = 0;

    for (DenseKvMode mode : modes) {
        const uint32_t* kv_q = (mode == DENSE_KV_K8V8) ? d_KV_k8 : d_KV_k4;
        const float*    kv_s = (mode == DENSE_KV_K8V8) ? d_sc_k8 : d_sc_k4;
        for (int p_end : test_pos) {
            for (int T : test_T) {
                // Ensure valid non-negative pos_ids ending at max(p_end, T-1)
                const int eff_end = std::max(p_end, T - 1);
                const int start_p = eff_end - T + 1;
                std::vector<int32_t> h_pos(T);
                for (int i = 0; i < T; ++i) h_pos[i] = start_p + i;
                CHECK_CUDA(cudaMemcpyAsync(d_pos_ids, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, st));

                // Run M3
                const bool ok = launch_wave_m3(
                    mode, d_Q, d_Gate, d_K_bf16, d_V_bf16, kv_q, kv_s,
                    d_page_table, d_pos_ids, d_Out_m3,
                    T, Hq_main, Hkv_main, scale, max_sp,
                    d_m3_scratch, m3_scratch_bytes, st, gate_stride_main);
                CHECK(ok, "M3 launch failed for mode=%s pos=%d T=%d", mode_name(mode), eff_end, T);

                // Run M2 baseline
                launch_wave_m2_baseline(
                    mode, d_Q, d_Gate, d_K_bf16, d_V_bf16, kv_q, kv_s,
                    d_page_table, d_pos_ids, d_Out_m2,
                    d_m2_pm, d_m2_pl, d_m2_po,
                    T, Hq_main, Hkv_main, gate_stride_main, scale, st);

                // Run FP32 GPU reference (all cases except skip redundant T=1024 at 64092? No, 1024x32=32768 warps takes ~40ms!)
                if (mode == DENSE_KV_BF16) {
                    exact_fp32_global_ref_kernel<DENSE_KV_BF16><<<dim3(T, (Hq_main + 3) / 4), 128, 0, st>>>(
                        d_Q, d_Gate, d_K_bf16, d_V_bf16, nullptr, nullptr,
                        d_page_table, d_pos_ids, d_Ref_f32, T, Hq_main, Hkv_main, gate_stride_main, scale);
                } else if (mode == DENSE_KV_K8V8) {
                    exact_fp32_global_ref_kernel<DENSE_KV_K8V8><<<dim3(T, (Hq_main + 3) / 4), 128, 0, st>>>(
                        d_Q, d_Gate, nullptr, nullptr, kv_q, kv_s,
                        d_page_table, d_pos_ids, d_Ref_f32, T, Hq_main, Hkv_main, gate_stride_main, scale);
                } else {
                    exact_fp32_global_ref_kernel<DENSE_KV_K4V4><<<dim3(T, (Hq_main + 3) / 4), 128, 0, st>>>(
                        d_Q, d_Gate, nullptr, nullptr, kv_q, kv_s,
                        d_page_table, d_pos_ids, d_Ref_f32, T, Hq_main, Hkv_main, gate_stride_main, scale);
                }
                CHECK_CUDA(cudaStreamSynchronize(st));

                const size_t n_out = static_cast<size_t>(T) * Hq_main * 128;
                std::vector<__nv_bfloat16> h_m3(n_out), h_m2(n_out);
                std::vector<float> h_ref(n_out);
                CHECK_CUDA(cudaMemcpy(h_m3.data(),  d_Out_m3,  n_out * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_m2.data(),  d_Out_m2,  n_out * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Ref_f32, n_out * sizeof(float),         cudaMemcpyDeviceToHost));

                const ParityStats st_ref = compare_bf16_vs_f32(h_m3, h_ref);
                const ParityStats st_m2r = compare_bf16_vs_f32(h_m2, h_ref);
                const ParityStats st_m2  = compare_bf16_vs_bf16(h_m3, h_m2);
                worst_rel_ref = std::max(worst_rel_ref, st_ref.rel_l2);
                worst_cos_ref = std::min(worst_cos_ref, st_ref.cos);
                worst_rel_m2  = std::max(worst_rel_m2,  st_m2.rel_l2);
                worst_cos_m2  = std::min(worst_cos_m2,  st_m2.cos);
                ++total_cases;

                // Enforce strict rel_L2 < 0.005 & cos > 0.99998 & 0 NaN/Inf vs exact FP32 ref on ALL 90 cases,
                // plus strict M3-vs-M2 parity on BF16 (where M2 itself has <0.005 error vs FP32; on K8V8/K4V4
                // M3's 14-bit 2-term Q_i8 is 5x-10x more accurate than M2's 1-term Q_i8 / BF16-WHT!).
                const bool ref_ok = (st_ref.n_bad == 0 && st_ref.rel_l2 < 0.005 && st_ref.cos > 0.99998);
                const bool m2_ok  = (mode != DENSE_KV_BF16)
                                    ? (st_ref.rel_l2 <= st_m2r.rel_l2 + 0.002)
                                    : (st_m2.n_bad == 0 && st_m2.rel_l2 < 0.005 && st_m2.cos > 0.99998);
                if (!ref_ok || !m2_ok) {
                    fprintf(stderr, "[FAIL] mode=%-4s pos=%5d T=%4d: M3vsFP32(rel=%.6f cos=%.7f bad=%d) M2vsFP32(rel=%.6f) M3vsM2(rel=%.6f cos=%.7f)\n",
                            mode_name(mode), eff_end, T,
                            st_ref.rel_l2, st_ref.cos, st_ref.n_bad, st_m2r.rel_l2, st_m2.rel_l2, st_m2.cos);
                    return 1;
                }
            }
        }
        printf("  [PASS] %-4s 30 cases (pos={17..64092} x T={1..1024}) passed!\n", mode_name(mode));
    }
    printf("  [SUMMARY] %d cases: worst vsFP32 rel_L2=%.6f cos=%.7f | worst vsM2 rel_L2=%.6f cos=%.7f\n",
           total_cases, worst_rel_ref, worst_cos_ref, worst_rel_m2, worst_cos_m2);

    // Also test ungated (Gate == nullptr) & scratch-free direct prefill (m3_scratch == nullptr)
    {
        const int T = 46;
        std::vector<int32_t> h_pos(T);
        for (int i = 0; i < T; ++i) h_pos[i] = 2048 - T + 1 + i;
        CHECK_CUDA(cudaMemcpy(d_pos_ids, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        for (DenseKvMode mode : modes) {
            const uint32_t* kv_q = (mode == DENSE_KV_K8V8) ? d_KV_k8 : d_KV_k4;
            const float*    kv_s = (mode == DENSE_KV_K8V8) ? d_sc_k8 : d_sc_k4;
            // Ungated with scratch (Split-KV)
            CHECK(launch_wave_m3(mode, d_Q, nullptr, d_K_bf16, d_V_bf16, kv_q, kv_s,
                                 d_page_table, d_pos_ids, d_Out_m3, T, Hq_main, Hkv_main, scale, max_sp,
                                 d_m3_scratch, m3_scratch_bytes, st, 0), "ungated split failed");
            // Ungated without scratch (Direct prefill fallback!)
            CHECK(launch_wave_m3(mode, d_Q, nullptr, d_K_bf16, d_V_bf16, kv_q, kv_s,
                                 d_page_table, d_pos_ids, d_Out_m2, T, Hq_main, Hkv_main, scale, max_sp,
                                 nullptr, 0, st, 0), "ungated direct failed");
            if (mode == DENSE_KV_BF16)
                exact_fp32_global_ref_kernel<DENSE_KV_BF16><<<dim3(T, (Hq_main + 3) / 4), 128, 0, st>>>(
                    d_Q, nullptr, d_K_bf16, d_V_bf16, nullptr, nullptr,
                    d_page_table, d_pos_ids, d_Ref_f32, T, Hq_main, Hkv_main, 0, scale);
            else if (mode == DENSE_KV_K8V8)
                exact_fp32_global_ref_kernel<DENSE_KV_K8V8><<<dim3(T, (Hq_main + 3) / 4), 128, 0, st>>>(
                    d_Q, nullptr, nullptr, nullptr, kv_q, kv_s,
                    d_page_table, d_pos_ids, d_Ref_f32, T, Hq_main, Hkv_main, 0, scale);
            else
                exact_fp32_global_ref_kernel<DENSE_KV_K4V4><<<dim3(T, (Hq_main + 3) / 4), 128, 0, st>>>(
                    d_Q, nullptr, nullptr, nullptr, kv_q, kv_s,
                    d_page_table, d_pos_ids, d_Ref_f32, T, Hq_main, Hkv_main, 0, scale);
            CHECK_CUDA(cudaStreamSynchronize(st));
            const size_t n_out = static_cast<size_t>(T) * Hq_main * 128;
            std::vector<__nv_bfloat16> hm3(n_out), hm3d(n_out);
            std::vector<float> href(n_out);
            CHECK_CUDA(cudaMemcpy(hm3.data(),  d_Out_m3,  n_out * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hm3d.data(), d_Out_m2,  n_out * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(href.data(), d_Ref_f32, n_out * sizeof(float),         cudaMemcpyDeviceToHost));
            const ParityStats s1 = compare_bf16_vs_f32(hm3, href);
            const ParityStats s2 = compare_bf16_vs_f32(hm3d, href);
            CHECK(s1.n_bad == 0 && s1.rel_l2 < 0.005 && s1.cos > 0.99998, "ungated split %s rel=%.6f", mode_name(mode), s1.rel_l2);
            CHECK(s2.n_bad == 0 && s2.rel_l2 < 0.005 && s2.cos > 0.99998, "ungated direct %s rel=%.6f", mode_name(mode), s2.rel_l2);
        }
        printf("  [PASS] Ungated (Gate==nullptr) & scratch-free direct prefill verified.\n");
    }

    // muse_mini guard: Hq = 4, Hkv = 2 (gqa = 2!)
    {
        const int Hq_mini = 4, Hkv_mini = 2;
        const int g_stride_mini = Hq_mini * 128;
        fill_q_gate_kernel<<<dim3(64, Hq_mini), 128, 0, st>>>(d_Q, d_Gate, 64, Hq_mini, g_stride_mini, 0xABCDEF01u);
        const int mini_Ts[] = {1, 4, 16, 46};
        for (DenseKvMode mode : modes) {
            const uint32_t* kv_q = (mode == DENSE_KV_K8V8) ? d_KV_k8 : d_KV_k4;
            const float*    kv_s = (mode == DENSE_KV_K8V8) ? d_sc_k8 : d_sc_k4;
            for (int T : mini_Ts) {
                std::vector<int32_t> h_pos(T);
                for (int i = 0; i < T; ++i) h_pos[i] = 2048 - T + 1 + i;
                CHECK_CUDA(cudaMemcpyAsync(d_pos_ids, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                CHECK(launch_wave_m3(mode, d_Q, d_Gate, d_K_bf16, d_V_bf16, kv_q, kv_s,
                                     d_page_table, d_pos_ids, d_Out_m3, T, Hq_mini, Hkv_mini, scale, max_sp,
                                     d_m3_scratch, m3_scratch_bytes, st, g_stride_mini), "muse_mini M3 failed");
                if (mode == DENSE_KV_BF16)
                    exact_fp32_global_ref_kernel<DENSE_KV_BF16><<<dim3(T, 1), 128, 0, st>>>(
                        d_Q, d_Gate, d_K_bf16, d_V_bf16, nullptr, nullptr,
                        d_page_table, d_pos_ids, d_Ref_f32, T, Hq_mini, Hkv_mini, g_stride_mini, scale);
                else if (mode == DENSE_KV_K8V8)
                    exact_fp32_global_ref_kernel<DENSE_KV_K8V8><<<dim3(T, 1), 128, 0, st>>>(
                        d_Q, d_Gate, nullptr, nullptr, kv_q, kv_s,
                        d_page_table, d_pos_ids, d_Ref_f32, T, Hq_mini, Hkv_mini, g_stride_mini, scale);
                else
                    exact_fp32_global_ref_kernel<DENSE_KV_K4V4><<<dim3(T, 1), 128, 0, st>>>(
                        d_Q, d_Gate, nullptr, nullptr, kv_q, kv_s,
                        d_page_table, d_pos_ids, d_Ref_f32, T, Hq_mini, Hkv_mini, g_stride_mini, scale);
                CHECK_CUDA(cudaStreamSynchronize(st));
                const size_t n_out = static_cast<size_t>(T) * Hq_mini * 128;
                std::vector<__nv_bfloat16> hm3(n_out);
                std::vector<float> href(n_out);
                CHECK_CUDA(cudaMemcpy(hm3.data(),  d_Out_m3,  n_out * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(href.data(), d_Ref_f32, n_out * sizeof(float),         cudaMemcpyDeviceToHost));
                const ParityStats sr = compare_bf16_vs_f32(hm3, href);
                CHECK(sr.n_bad == 0 && sr.rel_l2 < 0.005 && sr.cos > 0.99998,
                      "muse_mini %s T=%d rel=%.6f cos=%.7f", mode_name(mode), T, sr.rel_l2, sr.cos);
            }
        }
        // Regression guard for muse_mini DFlash-2 Check 11 (greedy T=1 vs T=16 exactness):
        // BF16 T=1 and T=16 MUST be bit-identical (`diff_bits == 0`) across short contexts (pos=0..111,
        // crossing BKV=16/32/64 boundaries where 1-ULP drift can flip near-tie random-weight argmax!).
        {
            const int starts[] = {0, 12, 24, 48, 96};
            const size_t row_elems = static_cast<size_t>(Hq_mini) * 128;
            std::vector<__nv_bfloat16> h_t16(16 * row_elems), h_t1(row_elems);
            int total_diff_bits = 0;
            for (int start_p : starts) {
                std::vector<int32_t> h_pos16(16);
                for (int i = 0; i < 16; ++i) h_pos16[i] = start_p + i;
                CHECK_CUDA(cudaMemcpy(d_pos_ids, h_pos16.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK(launch_dense_global_decode_m3_bf16(
                          d_Q, d_Gate, d_K_bf16, d_V_bf16, d_page_table, d_pos_ids, d_Out_m3,
                          16, Hq_mini, Hkv_mini, scale, max_sp,
                          d_m3_scratch, m3_scratch_bytes, st, g_stride_mini),
                      "muse_mini BF16 T=16 failed");
                CHECK_CUDA(cudaStreamSynchronize(st));
                CHECK_CUDA(cudaMemcpy(h_t16.data(), d_Out_m3, 16 * row_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                for (int t = 0; t < 16; ++t) {
                    const int32_t p = start_p + t;
                    CHECK_CUDA(cudaMemcpy(d_pos_ids, &p, sizeof(int32_t), cudaMemcpyHostToDevice));
                    CHECK(launch_dense_global_decode_m3_bf16(
                              d_Q + t * row_elems, d_Gate + static_cast<size_t>(t) * g_stride_mini,
                              d_K_bf16, d_V_bf16, d_page_table, d_pos_ids, d_Out_m2,
                              1, Hq_mini, Hkv_mini, scale, max_sp,
                              d_m3_scratch, m3_scratch_bytes, st, g_stride_mini),
                          "muse_mini BF16 T=1 failed");
                    CHECK_CUDA(cudaStreamSynchronize(st));
                    CHECK_CUDA(cudaMemcpy(h_t1.data(), d_Out_m2, row_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                    for (size_t k = 0; k < row_elems; ++k) {
                        uint16_t a = 0, b = 0;
                        std::memcpy(&a, &h_t1[k], 2);
                        std::memcpy(&b, &h_t16[t * row_elems + k], 2);
                        if (a != b) ++total_diff_bits;
                    }
                }
            }
            CHECK(total_diff_bits == 0,
                  "muse_mini BF16 T=1 vs T=16 bit-exact parity failed: diff_bits=%d", total_diff_bits);
            printf("  [PASS] muse_mini BF16 T=1 vs T=16 bit-exact parity (pos=0..111): diff_bits == 0!\n");
        }
        // Restore main Q/Gate
        fill_q_gate_kernel<<<dim3(max_T, Hq_main), 128, 0, st>>>(
            d_Q, d_Gate, max_T, Hq_main, gate_stride_main, 0xCAFEBABEu);
        CHECK_CUDA(cudaStreamSynchronize(st));
        printf("  [PASS] muse_mini (Hq=4, Hkv=2, gqa=2) guard passed across all 3 modes x T={1,4,16,46}.\n");
    }

    // ------------------------------------------------------------------------
    // 3. 10x CUDA Graph Replay Determinism (`diff_bits == 0`)
    // ------------------------------------------------------------------------
    printf("\n[3/4] 10x CUDA Graph replay determinism (diff_bits == 0)...\n");
    const int graph_Ts[] = {1, 16, 46, 1024};
    for (DenseKvMode mode : modes) {
        const uint32_t* kv_q = (mode == DENSE_KV_K8V8) ? d_KV_k8 : d_KV_k4;
        const float*    kv_s = (mode == DENSE_KV_K8V8) ? d_sc_k8 : d_sc_k4;
        for (int T : graph_Ts) {
            std::vector<int32_t> h_pos(T);
            for (int i = 0; i < T; ++i) h_pos[i] = 16384 - T + 1 + i;
            CHECK_CUDA(cudaMemcpy(d_pos_ids, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            CHECK(launch_wave_m3(mode, d_Q, d_Gate, d_K_bf16, d_V_bf16, kv_q, kv_s,
                                 d_page_table, d_pos_ids, d_Out_m3, T, Hq_main, Hkv_main, scale, max_sp,
                                 d_m3_scratch, m3_scratch_bytes, st, gate_stride_main), "graph capture failed");
            CHECK_CUDA(cudaStreamEndCapture(st, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            const size_t n_bytes = static_cast<size_t>(T) * Hq_main * 128 * sizeof(__nv_bfloat16);
            std::vector<uint8_t> ref_bits(n_bytes), cur_bits(n_bytes);
            for (int rep = 0; rep < 10; ++rep) {
                CHECK_CUDA(cudaMemsetAsync(d_Out_m3, 0, n_bytes, st));
                CHECK_CUDA(cudaGraphLaunch(exec, st));
                CHECK_CUDA(cudaStreamSynchronize(st));
                CHECK_CUDA(cudaMemcpy(cur_bits.data(), d_Out_m3, n_bytes, cudaMemcpyDeviceToHost));
                if (rep == 0) {
                    ref_bits = cur_bits;
                } else {
                    size_t diff_bits = 0;
                    for (size_t b = 0; b < n_bytes; ++b) {
                        uint8_t d = ref_bits[b] ^ cur_bits[b];
                        while (d) { diff_bits += (d & 1u); d >>= 1; }
                    }
                    CHECK(diff_bits == 0, "Graph determinism failed: %s T=%d rep=%d diff_bits=%zu",
                          mode_name(mode), T, rep, diff_bits);
                }
            }
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
        }
        printf("  [PASS] %-4s 10x CUDA Graph diff_bits == 0 (T={1,16,46,1024})\n", mode_name(mode));
    }

    // ------------------------------------------------------------------------
    // 4. Cold-L2 A/B Benchmark vs Wave M2 at 64K & 120K
    // ------------------------------------------------------------------------
    printf("\n[4/4] Cold-L2 A/B Benchmark (192 MiB L2 flush before every timed iter, CUDA-Graph timed)...\n");
    const size_t flush_bytes = 192ULL << 20;
    const size_t flush_u4    = flush_bytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    auto bench_cold_l2 = [&](auto launch_fn, int warmup, int iters) -> double {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_fn();
        CHECK_CUDA(cudaStreamEndCapture(st, &g));
        CHECK_CUDA(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

        const int f_blks = static_cast<int>((flush_u4 + 255) / 256);
        for (int i = 0; i < warmup; ++i) {
            flush_l2_kernel<<<f_blks, 256, 0, st>>>(d_flush, flush_u4, static_cast<uint32_t>(i));
            CHECK_CUDA(cudaGraphLaunch(ge, st));
        }
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<double> samples_us;
        samples_us.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            flush_l2_kernel<<<f_blks, 256, 0, st>>>(d_flush, flush_u4, static_cast<uint32_t>(i + 100));
            CHECK_CUDA(cudaEventRecord(ev0, st));
            CHECK_CUDA(cudaGraphLaunch(ge, st));
            CHECK_CUDA(cudaEventRecord(ev1, st));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            samples_us.push_back(static_cast<double>(ms) * 1000.0);
        }
        CHECK_CUDA(cudaGraphExecDestroy(ge));
        CHECK_CUDA(cudaGraphDestroy(g));
        std::sort(samples_us.begin(), samples_us.end());
        return samples_us[samples_us.size() / 2]; // median us
    };

    struct BenchCase {
        const char* label;
        int ctx_end;
        int T;
        int iters;
    };
    const BenchCase bcases[] = {
        {"64K  T=1   (Plain)",      65535,    1, 25},
        {"64K  T=16  (DFlash-2)",   65535,   16, 25},
        {"64K  T=46  (Warm Turn2)", 65535,   46, 15},
        {"64K  T=256 (Suffix)",     65535,  256, 11},
        {"64K  T=1024(Cold Chunk)", 65535, 1024,  7},
        {"120K T=1   (Plain)",     122879,    1, 21},
        {"120K T=16  (DFlash-2)",  122879,   16, 21},
    };

    printf("\n%-25s | %-4s | %10s | %10s | %10s | %8s | %8s\n",
           "Workload", "Mode", "M2 (us/L)", "M3 (us/L)", "M4 (us/L)", "M4/M2", "M4/M3");
    printf("--------------------------+------+------------+------------+------------+----------+---------\n");

    for (const auto& bc : bcases) {
        std::vector<int32_t> h_pos(bc.T);
        for (int i = 0; i < bc.T; ++i) h_pos[i] = bc.ctx_end - bc.T + 1 + i;
        CHECK_CUDA(cudaMemcpy(d_pos_ids, h_pos.data(), bc.T * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (DenseKvMode mode : modes) {
            const uint32_t* kv_q = (mode == DENSE_KV_K8V8) ? d_KV_k8 : d_KV_k4;
            const float*    kv_s = (mode == DENSE_KV_K8V8) ? d_sc_k8 : d_sc_k4;

            const double m2_us = bench_cold_l2([&]() {
                launch_wave_m2_baseline(
                    mode, d_Q, d_Gate, d_K_bf16, d_V_bf16, kv_q, kv_s,
                    d_page_table, d_pos_ids, d_Out_m2,
                    d_m2_pm, d_m2_pl, d_m2_po,
                    bc.T, Hq_main, Hkv_main, gate_stride_main, scale, st);
            }, 3, bc.iters);

            optc_set_muse_global_prefill_m4(false);
            const double m3_us = bench_cold_l2([&]() {
                launch_wave_m3(
                    mode, d_Q, d_Gate, d_K_bf16, d_V_bf16, kv_q, kv_s,
                    d_page_table, d_pos_ids, d_Out_m3,
                    bc.T, Hq_main, Hkv_main, scale, max_sp,
                    d_m3_scratch, m3_scratch_bytes, st, gate_stride_main);
            }, 3, bc.iters);

            optc_set_muse_global_prefill_m4(true);
            const double m4_us = bench_cold_l2([&]() {
                launch_wave_m3(
                    mode, d_Q, d_Gate, d_K_bf16, d_V_bf16, kv_q, kv_s,
                    d_page_table, d_pos_ids, d_Out_m3,
                    bc.T, Hq_main, Hkv_main, scale, max_sp,
                    d_m3_scratch, m3_scratch_bytes, st, gate_stride_main);
            }, 3, bc.iters);

            printf("%-25s | %-4s | %10.1f | %10.1f | %10.1f | %7.2fx | %7.2fx\n",
                   bc.label, mode_name(mode), m2_us, m3_us, m4_us, m2_us / m4_us, m3_us / m4_us);
        }
    }

    // ------------------------------------------------------------------------
    // 5. Wave M4-2a (`OPTC_MUSE_SWA_SUFFIX_M4=1`): Split-KV SWA Suffix (`T=17..128`)
    //    Exactness vs FP32 ref (W=2048, ring_cap=W & W+16, muse_mini 4Q/2KV W=16 & 32, ungated),
    //    10x CUDA Graph diff_bits == 0, and Cold-L2 A/B vs Wave M3 SWA prefill!
    // ------------------------------------------------------------------------
    printf("\n[5/6] Wave M4-2a Split-KV SWA Suffix (T=17..128) Verification & Cold-L2 A/B...\n");
    {
        const int W_main = 2048;
        const int rcap_max = W_main + 16; // 2064
        __nv_bfloat16 *d_K_ring = nullptr, *d_V_ring = nullptr;
        __nv_bfloat16 *d_K_chunk = nullptr, *d_V_chunk = nullptr;
        CHECK_CUDA(cudaMalloc(&d_K_ring,  static_cast<size_t>(Hkv_main) * rcap_max * 128 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_V_ring,  static_cast<size_t>(Hkv_main) * rcap_max * 128 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_K_chunk, static_cast<size_t>(max_T)    * Hkv_main * 128 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_V_chunk, static_cast<size_t>(max_T)    * Hkv_main * 128 * sizeof(__nv_bfloat16)));

        fill_swa_kv_kernel<<<dim3(rcap_max, Hkv_main), 128, 0, st>>>(d_K_ring, d_V_ring, rcap_max, Hkv_main, 0x24681357u, true);
        fill_swa_kv_kernel<<<dim3(max_T, Hkv_main), 128, 0, st>>>(d_K_chunk, d_V_chunk, max_T, Hkv_main, 0x97531864u, false);
        CHECK_CUDA(cudaStreamSynchronize(st));

        const int swa_Ts[]    = {17, 27, 46, 96, 128};
        const int swa_pos[]   = {45, 511, 2048, 64092};
        const int swa_rcaps[] = {W_main, W_main + 16};
        double worst_swa_rel = 0.0, worst_swa_cos = 1.0;
        int swa_cases = 0;

        for (int rcap : swa_rcaps) {
            for (int p_end : swa_pos) {
                for (int T : swa_Ts) {
                    const int eff_end = std::max(p_end, T - 1);
                    const int start_p = eff_end - T + 1;
                    std::vector<int32_t> h_pos(T);
                    for (int i = 0; i < T; ++i) h_pos[i] = start_p + i;
                    CHECK_CUDA(cudaMemcpyAsync(d_pos_ids, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, st));

                    CHECK(dense_swa_suffix_m4_can_run(d_Q, d_K_ring, d_V_ring, d_K_chunk, d_V_chunk, d_Out_m3,
                                                      T, Hq_main, Hkv_main, W_main), "M4-2a can_run failed");
                    launch_dense_swa_suffix_m4_attn(
                        d_Q, d_K_ring, d_V_ring, d_K_chunk, d_V_chunk, d_Gate, d_Out_m3, d_pos_ids,
                        T, Hq_main, Hkv_main, W_main, gate_stride_main, 0, scale, st, rcap);
                    exact_fp32_swa_ref_kernel<<<dim3(T, (Hq_main + 3) / 4), 128, 0, st>>>(
                        d_Q, d_K_ring, d_V_ring, d_K_chunk, d_V_chunk, d_Gate, d_pos_ids, d_Ref_f32,
                        T, Hq_main, Hkv_main, W_main, rcap, gate_stride_main, 0, scale);
                    CHECK_CUDA(cudaStreamSynchronize(st));

                    const size_t n_out = static_cast<size_t>(T) * Hq_main * 128;
                    std::vector<__nv_bfloat16> h_m4(n_out);
                    std::vector<float> h_ref(n_out);
                    CHECK_CUDA(cudaMemcpy(h_m4.data(),  d_Out_m3,  n_out * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Ref_f32, n_out * sizeof(float),         cudaMemcpyDeviceToHost));
                    const ParityStats sr = compare_bf16_vs_f32(h_m4, h_ref);
                    worst_swa_rel = std::max(worst_swa_rel, sr.rel_l2);
                    worst_swa_cos = std::min(worst_swa_cos, sr.cos);
                    ++swa_cases;
                    CHECK(sr.n_bad == 0 && sr.rel_l2 < 0.005 && sr.cos > 0.99998,
                          "M4-2a SWA suffix failed rcap=%d pos=%d T=%d: rel=%.6f cos=%.7f bad=%d",
                          rcap, eff_end, T, sr.rel_l2, sr.cos, sr.n_bad);
                }
            }
        }
        printf("  [PASS] M4-2a SWA suffix %d cases (rcap={2048,2064} x pos={45..64092} x T={17..128}): worst rel_L2=%.6f cos=%.7f\n",
               swa_cases, worst_swa_rel, worst_swa_cos);

        // Ungated check (Gate == nullptr) at T=46, pos=64092, rcap=2064
        {
            const int T = 46;
            std::vector<int32_t> h_pos(T);
            for (int i = 0; i < T; ++i) h_pos[i] = 64092 - T + 1 + i;
            CHECK_CUDA(cudaMemcpy(d_pos_ids, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
            launch_dense_swa_suffix_m4_attn(
                d_Q, d_K_ring, d_V_ring, d_K_chunk, d_V_chunk, nullptr, d_Out_m3, d_pos_ids,
                T, Hq_main, Hkv_main, W_main, 0, 0, scale, st, W_main + 16);
            exact_fp32_swa_ref_kernel<<<dim3(T, (Hq_main + 3) / 4), 128, 0, st>>>(
                d_Q, d_K_ring, d_V_ring, d_K_chunk, d_V_chunk, nullptr, d_pos_ids, d_Ref_f32,
                T, Hq_main, Hkv_main, W_main, W_main + 16, 0, 0, scale);
            CHECK_CUDA(cudaStreamSynchronize(st));
            const size_t n_out = static_cast<size_t>(T) * Hq_main * 128;
            std::vector<__nv_bfloat16> h_m4(n_out);
            std::vector<float> h_ref(n_out);
            CHECK_CUDA(cudaMemcpy(h_m4.data(),  d_Out_m3,  n_out * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Ref_f32, n_out * sizeof(float),         cudaMemcpyDeviceToHost));
            const ParityStats sr = compare_bf16_vs_f32(h_m4, h_ref);
            CHECK(sr.n_bad == 0 && sr.rel_l2 < 0.005 && sr.cos > 0.99998, "M4-2a ungated failed rel=%.6f", sr.rel_l2);
        }

        // muse_mini guard (4Q/2KV gqa=2, W=16, rcap={16, 32} AND W=256, rcap={256, 272})
        {
            const int Hq_m = 4, Hkv_m = 2, g_str_m = Hq_m * 128;
            fill_q_gate_kernel<<<dim3(128, Hq_m), 128, 0, st>>>(d_Q, d_Gate, 128, Hq_m, g_str_m, 0x55AA1234u);
            const int mini_Ws[] = {16, 256};
            for (int Wm : mini_Ws) {
                const int rcaps_m[] = {Wm, Wm + 16};
                for (int rcap : rcaps_m) {
                    for (int T : swa_Ts) {
                        std::vector<int32_t> h_pos(T);
                        for (int i = 0; i < T; ++i) h_pos[i] = 1024 - T + 1 + i;
                        CHECK_CUDA(cudaMemcpyAsync(d_pos_ids, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                        launch_dense_swa_suffix_m4_attn(
                            d_Q, d_K_ring, d_V_ring, d_K_chunk, d_V_chunk, d_Gate, d_Out_m3, d_pos_ids,
                            T, Hq_m, Hkv_m, Wm, g_str_m, 0, scale, st, rcap);
                        exact_fp32_swa_ref_kernel<<<dim3(T, 1), 128, 0, st>>>(
                            d_Q, d_K_ring, d_V_ring, d_K_chunk, d_V_chunk, d_Gate, d_pos_ids, d_Ref_f32,
                            T, Hq_m, Hkv_m, Wm, rcap, g_str_m, 0, scale);
                        CHECK_CUDA(cudaStreamSynchronize(st));
                        const size_t n_out = static_cast<size_t>(T) * Hq_m * 128;
                        std::vector<__nv_bfloat16> h_m4(n_out);
                        std::vector<float> h_ref(n_out);
                        CHECK_CUDA(cudaMemcpy(h_m4.data(),  d_Out_m3,  n_out * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Ref_f32, n_out * sizeof(float),         cudaMemcpyDeviceToHost));
                        const ParityStats sr = compare_bf16_vs_f32(h_m4, h_ref);
                        CHECK(sr.n_bad == 0 && sr.rel_l2 < 0.005 && sr.cos > 0.99998,
                              "muse_mini M4-2a W=%d rcap=%d T=%d failed: rel=%.6f cos=%.7f", Wm, rcap, T, sr.rel_l2, sr.cos);
                    }
                }
            }
            fill_q_gate_kernel<<<dim3(max_T, Hq_main), 128, 0, st>>>(d_Q, d_Gate, max_T, Hq_main, gate_stride_main, 0xCAFEBABEu);
            CHECK_CUDA(cudaStreamSynchronize(st));
            printf("  [PASS] M4-2a muse_mini (4Q/2KV, W={16,256}, rcap={W,W+16}, T={17..128}) & ungated passed!\n");
        }

        // 10x CUDA Graph determinism for M4-2a
        {
            const int gTs[] = {17, 46, 128};
            for (int rcap : swa_rcaps) {
                for (int T : gTs) {
                    std::vector<int32_t> h_pos(T);
                    for (int i = 0; i < T; ++i) h_pos[i] = 64092 - T + 1 + i;
                    CHECK_CUDA(cudaMemcpy(d_pos_ids, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                    launch_dense_swa_suffix_m4_attn(
                        d_Q, d_K_ring, d_V_ring, d_K_chunk, d_V_chunk, d_Gate, d_Out_m3, d_pos_ids,
                        T, Hq_main, Hkv_main, W_main, gate_stride_main, 0, scale, st, rcap);
                    CHECK_CUDA(cudaStreamEndCapture(st, &graph));
                    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                    const size_t n_bytes = static_cast<size_t>(T) * Hq_main * 128 * sizeof(__nv_bfloat16);
                    std::vector<uint8_t> ref_b(n_bytes), cur_b(n_bytes);
                    for (int rep = 0; rep < 10; ++rep) {
                        CHECK_CUDA(cudaMemsetAsync(d_Out_m3, 0, n_bytes, st));
                        CHECK_CUDA(cudaGraphLaunch(exec, st));
                        CHECK_CUDA(cudaStreamSynchronize(st));
                        CHECK_CUDA(cudaMemcpy(cur_b.data(), d_Out_m3, n_bytes, cudaMemcpyDeviceToHost));
                        if (rep == 0) ref_b = cur_b;
                        else CHECK(std::memcmp(ref_b.data(), cur_b.data(), n_bytes) == 0,
                                   "M4-2a 10x Graph diff_bits != 0 for T=%d rcap=%d rep=%d", T, rcap, rep);
                    }
                    CHECK_CUDA(cudaGraphExecDestroy(exec));
                    CHECK_CUDA(cudaGraphDestroy(graph));
                }
            }
            printf("  [PASS] M4-2a 10x CUDA Graph diff_bits == 0 (T={17,46,128} x rcap={2048,2064})\n");
        }

        // Cold-L2 A/B Benchmark: M3 SWA prefill vs M4-2a Split-KV SWA Suffix (W=2048, rcap=2064, pos=64092)
        printf("\n  %-20s | %10s | %10s | %8s | %10s | %10s\n",
               "SWA Suffix Workload", "M3 (us/L)", "M4 (us/L)", "Speedup", "M3 39L ms", "M4 39L ms");
        printf("  ---------------------+------------+------------+----------+------------+-----------\n");
        const int gqa_main = Hq_main / Hkv_main;
        for (int T : swa_Ts) {
            std::vector<int32_t> h_pos(T);
            for (int i = 0; i < T; ++i) h_pos[i] = 64092 - T + 1 + i;
            CHECK_CUDA(cudaMemcpy(d_pos_ids, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
            const int rcap = W_main + 16;

            const double m3_swa_us = bench_cold_l2([&]() {
                if (T <= 32) {
                    const int q_m16_grps = (gqa_main + 15) >> 4;
                    dense_swa_small_t_tc_kernel<<<dim3(T, Hkv_main * q_m16_grps), 128, 0, st>>>(
                        d_Q, d_K_ring, d_V_ring, d_K_chunk, d_V_chunk, d_Gate, d_Out_m2, d_pos_ids,
                        T, Hq_main, Hkv_main, W_main, gate_stride_main, 0, scale, rcap);
                } else {
                    const int q_blks = (T * gqa_main + 63) / 64;
                    dense_swa_prefill_tc_kernel<<<dim3(q_blks, Hkv_main), 128, 0, st>>>(
                        d_Q, d_K_ring, d_V_ring, d_K_chunk, d_V_chunk, d_Gate, d_Out_m2, d_pos_ids,
                        T, Hq_main, Hkv_main, W_main, gate_stride_main, 0, scale, rcap);
                }
            }, 5, 25);

            const double m4_swa_us = bench_cold_l2([&]() {
                launch_dense_swa_suffix_m4_attn(
                    d_Q, d_K_ring, d_V_ring, d_K_chunk, d_V_chunk, d_Gate, d_Out_m3, d_pos_ids,
                    T, Hq_main, Hkv_main, W_main, gate_stride_main, 0, scale, st, rcap);
            }, 5, 25);

            printf("  64K T=%-3d (W=2048)   | %10.1f | %10.1f | %7.2fx | %10.2f | %10.2f\n",
                   T, m3_swa_us, m4_swa_us, m3_swa_us / m4_swa_us,
                   m3_swa_us * 39.0 / 1000.0, m4_swa_us * 39.0 / 1000.0);
        }

        // ------------------------------------------------------------------------
        // 6. Wave M4-2b (`OPTC_MUSE_ROPE_CACHE=1`): Per-Chunk Cached NeoX RoPE
        //    Exactness (`rel_L2 < 1e-6`), 10x Graph `diff_bits == 0`, & Cold-L2 A/B (T=1024 x 39L)!
        // ------------------------------------------------------------------------
        printf("\n[6/6] Wave M4-2b Cached RoPE Verification & Cold-L2 A/B...\n");
        const float rope_theta = 500000.0f;
        const float eps = 1e-5f;
        const int row_stride_qkvg = 2 * Hq_main * 128 + 2 * Hkv_main * 128;
        __nv_bfloat16* d_QKV_G = nullptr;
        __nv_bfloat16 *d_Q_ref = nullptr, *d_K_ref = nullptr, *d_V_ref = nullptr;
        __nv_bfloat16 *d_Q_cch = nullptr, *d_K_cch = nullptr, *d_V_cch = nullptr;
        float2* d_rope_cs = nullptr;
        float *d_qg = nullptr, *d_kg = nullptr;
        CHECK_CUDA(cudaMalloc(&d_QKV_G,   static_cast<size_t>(max_T) * row_stride_qkvg * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Q_ref,   static_cast<size_t>(max_T) * Hq_main * 128 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_K_ref,   static_cast<size_t>(max_T) * Hkv_main * 128 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_V_ref,   static_cast<size_t>(max_T) * Hkv_main * 128 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Q_cch,   static_cast<size_t>(max_T) * Hq_main * 128 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_K_cch,   static_cast<size_t>(max_T) * Hkv_main * 128 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_V_cch,   static_cast<size_t>(max_T) * Hkv_main * 128 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_rope_cs, dense_rope_cache_bytes(max_T)));
        CHECK_CUDA(cudaMalloc(&d_qg,      128 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_kg,      128 * sizeof(float)));

        fill_qkvg_kernel<<<dim3((row_stride_qkvg + 255) / 256, max_T), 256, 0, st>>>(d_QKV_G, max_T, row_stride_qkvg, 0x778899AAu);
        std::vector<float> h_qg(128), h_kg(128);
        for (int i = 0; i < 128; ++i) {
            h_qg[i] = 0.8f + 0.4f * std::sin(i * 0.13f);
            h_kg[i] = 0.9f + 0.3f * std::cos(i * 0.11f);
        }
        CHECK_CUDA(cudaMemcpy(d_qg, h_qg.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_kg, h_kg.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaStreamSynchronize(st));

        // 6a. Exactness of precomputed rope_cos_sin vs host FP64 pow() reference across pos up to 120K
        {
            const int T_chk = 1024;
            std::vector<int32_t> h_pos(T_chk);
            for (int i = 0; i < T_chk; ++i) h_pos[i] = (i < 512) ? i : (120000 + i);
            CHECK_CUDA(cudaMemcpy(d_pos_ids, h_pos.data(), T_chk * sizeof(int32_t), cudaMemcpyHostToDevice));
            launch_dense_precompute_rope_chunk(d_pos_ids, d_rope_cs, T_chk, rope_theta, st);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<float2> h_cs(static_cast<size_t>(T_chk) * 64);
            CHECK_CUDA(cudaMemcpy(h_cs.data(), d_rope_cs, h_cs.size() * sizeof(float2), cudaMemcpyDeviceToHost));
            double num = 0.0, den = 0.0;
            constexpr double kTwoPi    = 6.283185307179586476925286766559;
            constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
            for (int t = 0; t < T_chk; ++t) {
                for (int p = 0; p < 64; ++p) {
                    const double freq = std::pow(static_cast<double>(rope_theta), -static_cast<double>(2 * p) / 128.0);
                    double ang = static_cast<double>(h_pos[t]) * freq;
                    ang -= std::floor(ang * kInvTwoPi) * kTwoPi;
                    const double rc = std::cos(ang);
                    const double rs = std::sin(ang);
                    const float2 got = h_cs[static_cast<size_t>(t) * 64 + p];
                    num += (got.x - rc) * (got.x - rc) + (got.y - rs) * (got.y - rs);
                    den += rc * rc + rs * rs;
                }
            }
            const double rel_cs = std::sqrt(num / den);
            CHECK(rel_cs < 1e-6, "M4-2b rope_cos_sin FP64 parity failed: rel_L2=%.9e", rel_cs);
            printf("  [PASS] M4-2b rope_cos_sin vs host FP64 pow() (pos=0..121023): rel_L2=%.3e (< 1e-6)\n", rel_cs);

            // 6b. Exactness of launch_dense_attn_prep_swa_vec_cached vs dense_attn_prep_swa_vec_kernel<true>
            //     across direct_ring={0,1}, rcap={2048,2064}, scaleless & weighted!
            const int prep_h_blks = (Hq_main + Hkv_main + 3) / 4;
            for (int weighted = 0; weighted <= 1; ++weighted) {
                const float* qg = weighted ? d_qg : nullptr;
                const float* kg = weighted ? d_kg : nullptr;
                // Linear chunk (direct_ring = 0)
                dense_attn_prep_swa_vec_kernel<true><<<dim3(T_chk, prep_h_blks), 128, 0, st>>>(
                    d_QKV_G, d_Q_ref, d_K_ref, d_V_ref, d_pos_ids, qg, kg,
                    T_chk, Hq_main, Hkv_main, row_stride_qkvg, W_main, /*direct_ring=*/0, rope_theta, eps);
                launch_dense_attn_prep_swa_vec_cached(
                    d_QKV_G, d_Q_cch, d_K_cch, d_V_cch, d_pos_ids, d_rope_cs, qg, kg,
                    T_chk, Hq_main, Hkv_main, row_stride_qkvg, W_main, /*direct_ring=*/0, eps, st, W_main);
                CHECK_CUDA(cudaStreamSynchronize(st));

                const size_t nq = static_cast<size_t>(T_chk) * Hq_main * 128;
                const size_t nk = static_cast<size_t>(T_chk) * Hkv_main * 128;
                std::vector<__nv_bfloat16> hqr(nq), hqc(nq), hkr(nk), hkc(nk), hvr(nk), hvc(nk);
                CHECK_CUDA(cudaMemcpy(hqr.data(), d_Q_ref, nq * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hqc.data(), d_Q_cch, nq * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hkr.data(), d_K_ref, nk * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hkc.data(), d_K_cch, nk * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hvr.data(), d_V_ref, nk * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hvc.data(), d_V_cch, nk * 2, cudaMemcpyDeviceToHost));
                const ParityStats sq = compare_bf16_vs_bf16(hqc, hqr);
                const ParityStats sk = compare_bf16_vs_bf16(hkc, hkr);
                const ParityStats sv = compare_bf16_vs_bf16(hvc, hvr);
                CHECK(sq.n_bad == 0 && sq.rel_l2 < 1e-4 && sk.n_bad == 0 && sk.rel_l2 < 1e-4 && sv.rel_l2 == 0.0,
                      "M4-2b prep linear weighted=%d failed: Q=%.6e K=%.6e V=%.6e", weighted, sq.rel_l2, sk.rel_l2, sv.rel_l2);
            }
            // Direct ring (direct_ring = 1) with ring_cap = W + 16 (2064)
            {
                const int T_dr = 46;
                const int rcap = W_main + 16;
                std::vector<int32_t> h_pdr(T_dr);
                for (int i = 0; i < T_dr; ++i) h_pdr[i] = 64092 + i;
                CHECK_CUDA(cudaMemcpy(d_pos_ids, h_pdr.data(), T_dr * sizeof(int32_t), cudaMemcpyHostToDevice));
                launch_dense_precompute_rope_chunk(d_pos_ids, d_rope_cs, T_dr, rope_theta, st);

                __nv_bfloat16 *d_Kr2 = nullptr, *d_Vr2 = nullptr;
                CHECK_CUDA(cudaMalloc(&d_Kr2, static_cast<size_t>(Hkv_main) * rcap * 128 * 2));
                CHECK_CUDA(cudaMalloc(&d_Vr2, static_cast<size_t>(Hkv_main) * rcap * 128 * 2));
                CHECK_CUDA(cudaMemsetAsync(d_K_ring, 0, static_cast<size_t>(Hkv_main) * rcap * 128 * 2, st));
                CHECK_CUDA(cudaMemsetAsync(d_V_ring, 0, static_cast<size_t>(Hkv_main) * rcap * 128 * 2, st));
                CHECK_CUDA(cudaMemsetAsync(d_Kr2,    0, static_cast<size_t>(Hkv_main) * rcap * 128 * 2, st));
                CHECK_CUDA(cudaMemsetAsync(d_Vr2,    0, static_cast<size_t>(Hkv_main) * rcap * 128 * 2, st));

                dense_attn_prep_swa_vec_kernel<true><<<dim3(T_dr, prep_h_blks), 128, 0, st>>>(
                    d_QKV_G, d_Q_ref, d_K_ring, d_V_ring, d_pos_ids, nullptr, nullptr,
                    T_dr, Hq_main, Hkv_main, row_stride_qkvg, rcap, /*direct_ring=*/1, rope_theta, eps);
                launch_dense_attn_prep_swa_vec_cached(
                    d_QKV_G, d_Q_cch, d_Kr2, d_Vr2, d_pos_ids, d_rope_cs, nullptr, nullptr,
                    T_dr, Hq_main, Hkv_main, row_stride_qkvg, W_main, /*direct_ring=*/1, eps, st, rcap);
                CHECK_CUDA(cudaStreamSynchronize(st));

                const size_t nr = static_cast<size_t>(Hkv_main) * rcap * 128;
                std::vector<__nv_bfloat16> hk1(nr), hk2(nr), hv1(nr), hv2(nr);
                CHECK_CUDA(cudaMemcpy(hk1.data(), d_K_ring, nr * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hk2.data(), d_Kr2,    nr * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hv1.data(), d_V_ring, nr * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hv2.data(), d_Vr2,    nr * 2, cudaMemcpyDeviceToHost));
                const ParityStats sk = compare_bf16_vs_bf16(hk2, hk1);
                const ParityStats sv = compare_bf16_vs_bf16(hv2, hv1);
                CHECK(sk.n_bad == 0 && sk.rel_l2 < 1e-4 && sv.rel_l2 == 0.0,
                      "M4-2b direct_ring rcap=2064 failed: K=%.6e V=%.6e", sk.rel_l2, sv.rel_l2);
                CHECK_CUDA(cudaFree(d_Kr2));
                CHECK_CUDA(cudaFree(d_Vr2));
            }
            printf("  [PASS] M4-2b cached SWA prep exact parity (linear, direct_ring rcap=2064, scaleless & weighted) passed!\n");

            // 6c. 10x CUDA Graph determinism
            {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                launch_dense_precompute_rope_chunk(d_pos_ids, d_rope_cs, T_chk, rope_theta, st);
                launch_dense_attn_prep_swa_vec_cached(
                    d_QKV_G, d_Q_cch, d_K_cch, d_V_cch, d_pos_ids, d_rope_cs, nullptr, nullptr,
                    T_chk, Hq_main, Hkv_main, row_stride_qkvg, W_main, /*direct_ring=*/0, eps, st, W_main);
                CHECK_CUDA(cudaStreamEndCapture(st, &graph));
                CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                const size_t n_bytes = static_cast<size_t>(T_chk) * Hq_main * 128 * 2;
                std::vector<uint8_t> ref_b(n_bytes), cur_b(n_bytes);
                for (int rep = 0; rep < 10; ++rep) {
                    CHECK_CUDA(cudaMemsetAsync(d_Q_cch, 0, n_bytes, st));
                    CHECK_CUDA(cudaGraphLaunch(exec, st));
                    CHECK_CUDA(cudaStreamSynchronize(st));
                    CHECK_CUDA(cudaMemcpy(cur_b.data(), d_Q_cch, n_bytes, cudaMemcpyDeviceToHost));
                    if (rep == 0) ref_b = cur_b;
                    else CHECK(std::memcmp(ref_b.data(), cur_b.data(), n_bytes) == 0,
                               "M4-2b 10x Graph diff_bits != 0 at rep=%d", rep);
                }
                CHECK_CUDA(cudaGraphExecDestroy(exec));
                CHECK_CUDA(cudaGraphDestroy(graph));
                printf("  [PASS] M4-2b 10x CUDA Graph diff_bits == 0 (T=1024)\n");
            }

            // 6d. Cold-L2 A/B Benchmark at T=1024 (1 chunk = 39 SWA layers; 64 chunks = 64K prefill!)
            {
                const int prep_h_blks = (Hq_main + Hkv_main + 3) / 4;
                const double precomp_us = bench_cold_l2([&]() {
                    launch_dense_precompute_rope_chunk(d_pos_ids, d_rope_cs, 1024, rope_theta, st);
                }, 5, 25);

                const double m3_39l_us = bench_cold_l2([&]() {
                    for (int l = 0; l < 39; ++l) {
                        dense_attn_prep_swa_vec_kernel<true><<<dim3(1024, prep_h_blks), 128, 0, st>>>(
                            d_QKV_G, d_Q_ref, d_K_ref, d_V_ref, d_pos_ids, nullptr, nullptr,
                            1024, Hq_main, Hkv_main, row_stride_qkvg, W_main, /*direct_ring=*/0, rope_theta, eps);
                    }
                }, 3, 15);

                const double m4_39l_us = bench_cold_l2([&]() {
                    launch_dense_precompute_rope_chunk(d_pos_ids, d_rope_cs, 1024, rope_theta, st);
                    for (int l = 0; l < 39; ++l) {
                        launch_dense_attn_prep_swa_vec_cached(
                            d_QKV_G, d_Q_cch, d_K_cch, d_V_cch, d_pos_ids, d_rope_cs, nullptr, nullptr,
                            1024, Hq_main, Hkv_main, row_stride_qkvg, W_main, /*direct_ring=*/0, eps, st, W_main);
                    }
                }, 3, 15);

                printf("\n  M4-2b Cached RoPE A/B (T=1024, 39 SWA layers, Cold-L2):\n");
                printf("    precompute_rope_chunk(T=1024): %.2f us\n", precomp_us);
                printf("    39L SWA prep: M3 = %.1f us (%.1f ms @ 64K) -> M4 = %.1f us (%.1f ms @ 64K) | Speedup = %.2fx\n",
                       m3_39l_us, m3_39l_us * 64.0 / 1000.0,
                       m4_39l_us, m4_39l_us * 64.0 / 1000.0,
                       m3_39l_us / m4_39l_us);
            }
        }

        CHECK_CUDA(cudaFree(d_kg));
        CHECK_CUDA(cudaFree(d_qg));
        CHECK_CUDA(cudaFree(d_rope_cs));
        CHECK_CUDA(cudaFree(d_V_cch));
        CHECK_CUDA(cudaFree(d_K_cch));
        CHECK_CUDA(cudaFree(d_Q_cch));
        CHECK_CUDA(cudaFree(d_V_ref));
        CHECK_CUDA(cudaFree(d_K_ref));
        CHECK_CUDA(cudaFree(d_Q_ref));
        CHECK_CUDA(cudaFree(d_QKV_G));
        CHECK_CUDA(cudaFree(d_V_chunk));
        CHECK_CUDA(cudaFree(d_K_chunk));
        CHECK_CUDA(cudaFree(d_V_ring));
        CHECK_CUDA(cudaFree(d_K_ring));
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaFree(d_flush));
    CHECK_CUDA(cudaFree(d_m3_scratch));
    CHECK_CUDA(cudaFree(d_m2_pm));
    CHECK_CUDA(cudaFree(d_m2_pl));
    CHECK_CUDA(cudaFree(d_m2_po));
    CHECK_CUDA(cudaFree(d_Ref_f32));
    CHECK_CUDA(cudaFree(d_Out_m2));
    CHECK_CUDA(cudaFree(d_Out_m3));
    CHECK_CUDA(cudaFree(d_Gate));
    CHECK_CUDA(cudaFree(d_Q));
    CHECK_CUDA(cudaFree(d_pos_ids));
    CHECK_CUDA(cudaFree(d_page_table));
    CHECK_CUDA(cudaFree(d_sc_k4));
    CHECK_CUDA(cudaFree(d_KV_k4));
    CHECK_CUDA(cudaFree(d_sc_k8));
    CHECK_CUDA(cudaFree(d_KV_k8));
    CHECK_CUDA(cudaFree(d_V_bf16));
    CHECK_CUDA(cudaFree(d_K_bf16));
    CHECK_CUDA(cudaStreamDestroy(st));

    printf("\nALL WAVE M3 GLOBAL ATTENTION GATES PASSED!\n");
    return 0;
}
