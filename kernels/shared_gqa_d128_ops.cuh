#pragma once
// Shared Blackwell `sm_120a` D=128 GQA Attention Kernels (`kernels/shared_gqa_d128_ops.cuh`)
// Serves Runner #7 (`minimax_m2`: 48Q/8KV D=128 Full GQA) & Runner #6 (`afmoe`: 32Q/8KV or 48Q/8KV D=128 SWA + Global).
//
// Wave M2-1 (`TVD=0` Pure Speed):
//   1. GQA-Grouped Split-KV FlashDecoding (`T=1`, `K8V8` FP8-E4M3 & `BF16`, full & SWA ring/linear):
//      - 1 CTA per `(kv_head, split)` (1 warp per Q-head in 32-token L1-lockstep + 4-token unrolled prefetch)
//        shares K/V loads across ALL `gqa = n_q / n_kv` Q-heads (`6x` KV BW cut on MiniMax-M2.7/Trinity, `4x` on Neo-Lite).
//      - Dynamic on-GPU `eff_splits` (up to 64 splits -> 512 CTAs = 3.01 CTAs/SM on RTX 5090; CUDA-Graph safe).
//      - Deterministic ascending split reduction, `0 B` static SMEM, `0` epilogue barriers, `0 B` spills, `0 B` stack.
//      - Gated by `OPTC_GQA_GROUPED_DECODE` (default ON; `=0` bit-exact rollback to legacy per-Q-head split-KV).
//   2. `256T ldmatrix` Tensor-Core FlashAttention Prefill (`K8V8` FP8-E4M3 & `BF16`, causal + optional `swa_window` & ring):
//      - 256 threads (8 warps x 16 Q-vectors = `BQ=128`, `BKV=32`) sharing XOR-swizzled K/V tiles across GQA heads
//        and consecutive tokens (`m16n8k16` BF16 TC with FP32 accumulators, `ldmatrix.x4` / `x2` / `x2.trans`).
//      - Unmasked interior fast-path + exact causal/SWA boundary mask + NaN-safe padding zero-fill.
//      - `49,152 B` (48.0 KiB) static SMEM (2 CTAs/SM = 16 warps/SM on sm_120a), `0 B` spills, `0 B` stack.
//      - Gated by `OPTC_GQA_TC_PREFILL` (default ON; `=0` bit-exact rollback to legacy scalar prefill).
//
// Self-contained header (`-rdc=false` safe: all `__global__` kernels are `static __global__`).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace optc::shared_gqa_d128 {

static constexpr int   kHeadDim            = 128;
static constexpr int   kGqaDecodeMaxSplits = 64;
static constexpr int   kGqaVerifyMaxSplits = 32;
static constexpr int   kGqaVerifyMaxTokens = 16;
static constexpr float kAttnScaleD128      = 0.08838834764831845f; // 1 / sqrt(128)
static constexpr float kLog2e              = 1.44269504088896340736f;
static constexpr float kScaleLog2eD128     = kAttnScaleD128 * kLog2e;

// ============================================================================
// Runtime Feature Switches (whitespace-trimmed exact whole-token match, CUDA-Graph safe)
// ============================================================================
namespace detail {

inline bool parse_env_bool_flag(const char* name, bool default_val) noexcept {
    const char* raw = std::getenv(name);
    if (!raw) return default_val;
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
    const char* end = raw + std::strlen(raw);
    while (end > raw && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    const size_t len = static_cast<size_t>(end - raw);
    if (len == 0) return default_val;

    auto eq_ci = [&](const char* lit) noexcept -> bool {
        const size_t n = std::strlen(lit);
        if (len != n) return false;
        for (size_t i = 0; i < n; ++i) {
            char c = raw[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != lit[i]) return false;
        }
        return true;
    };
    if (eq_ci("0") || eq_ci("false") || eq_ci("off") || eq_ci("no") || eq_ci("f") || eq_ci("n")) return false;
    if (eq_ci("1") || eq_ci("true")  || eq_ci("on")  || eq_ci("yes") || eq_ci("t") || eq_ci("y")) return true;
    return default_val;
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float2 cvt_e4m3x2_f32(uint16_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out_h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_h2) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&out_h2));
#else
    __nv_fp8_e4m3 a, b;
    *reinterpret_cast<uint8_t*>(&a) = static_cast<uint8_t>(packed & 0xFFu);
    *reinterpret_cast<uint8_t*>(&b) = static_cast<uint8_t>(packed >> 8);
    return make_float2(static_cast<float>(a), static_cast<float>(b));
#endif
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_scaled_bf16x2_u32(uint16_t packed, float sc) {
    const float2 f = cvt_e4m3x2_f32(packed);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ float ex2_approx_f32(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// XOR-swizzled SMEM offset for D=128 BF16 (16 chunks of 16B per row -> 0 bank conflicts on ldmatrix!)
__device__ __forceinline__ int swz128_chunk(int row, int c8) {
    return (c8 ^ (row & 7)) << 3;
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

// Deterministic dynamic split count shared identically by split & reduce kernels (100% CUDA-Graph safe!)
// Ensures >= 64 KV tokens per split when possible: S<=64 -> 1 split, SWA-128 -> 2 splits, S>=4096 -> 64 splits.
__device__ __forceinline__ int compute_eff_splits(int total_kv, int max_splits) {
    const int want = (total_kv + 63) >> 6;
    return max(1, min(max_splits, want));
}

} // namespace detail

inline bool& optc_gqa_grouped_decode_state() noexcept {
    static bool enabled = detail::parse_env_bool_flag("OPTC_GQA_GROUPED_DECODE", true);
    return enabled;
}
inline bool optc_gqa_grouped_decode_enabled() noexcept { return optc_gqa_grouped_decode_state(); }
inline void optc_set_gqa_grouped_decode(bool en) noexcept { optc_gqa_grouped_decode_state() = en; }

inline bool& optc_gqa_tc_prefill_state() noexcept {
    static bool enabled = detail::parse_env_bool_flag("OPTC_GQA_TC_PREFILL", true);
    return enabled;
}
inline bool optc_gqa_tc_prefill_enabled() noexcept { return optc_gqa_tc_prefill_state(); }
inline void optc_set_gqa_tc_prefill(bool en) noexcept { optc_gqa_tc_prefill_state() = en; }

inline bool& optc_gqa_verify_split_state() noexcept {
    static bool enabled = detail::parse_env_bool_flag("OPTC_GQA_VERIFY_SPLIT", true);
    return enabled;
}
inline bool optc_gqa_verify_split_enabled() noexcept { return optc_gqa_verify_split_state(); }
inline void optc_set_gqa_verify_split(bool en) noexcept { optc_gqa_verify_split_state() = en; }

inline int& optc_gqa_verify_split_min_ctx_state() noexcept {
    static int min_ctx = []() -> int {
        const char* raw = std::getenv("OPTC_GQA_VERIFY_SPLIT_MIN_CTX");
        if (!raw || !*raw) return 0;
        char* endp = nullptr;
        const long long v = std::strtoll(raw, &endp, 10);
        if (endp == raw || v < 0 || v > 1048576LL) return 0;
        return static_cast<int>(v);
    }();
    return min_ctx;
}
inline int  optc_gqa_verify_split_min_ctx() noexcept { return optc_gqa_verify_split_min_ctx_state(); }
inline void optc_set_gqa_verify_split_min_ctx(int v) noexcept { optc_gqa_verify_split_min_ctx_state() = v; }

// ============================================================================
// 1. GQA-Grouped Split-KV FlashDecoding (`T=1`, `D=128`, `K8V8` & `BF16`)
//    Grid:  dim3(N_SPLITS, n_kv, gqa_groups)  (gqa_groups == 1 for all gqa <= 16!)
//    Block: gqa_tile * 32 threads (1 warp per Q-head sharing 1 SM L1 cache in 32-tok lockstep!)
//    - 4-token unrolled prefetch inside each 32-token L1-resident window (4x MLP, 1 rescale/4 toks)
//    - 0 B static SMEM, ~40 regs/thread, 0 B spills, 0 B stack, 512 CTAs = 3.01 CTAs/SM on RTX 5090!
//    - Zero epilogue SMEM/barriers: each warp writes its own `(part_m, part_l, part_o)` directly.
// ============================================================================
template <bool USE_FP8_KV, int N_SPLITS = kGqaDecodeMaxSplits>
static __global__ __launch_bounds__(512, 2)
void gqa_d128_decode_split_t1_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [n_q, 128]
    const void*          __restrict__ K_cache, // [cap, n_kv, 128] (uint8 or bf16)
    const float*         __restrict__ K_sc,    // [cap, n_kv] (FP8 only; nullptr for BF16)
    const void*          __restrict__ V_cache, // [cap, n_kv, 128] (uint8 or bf16)
    const float*         __restrict__ V_sc,    // [cap, n_kv] (FP8 only; nullptr for BF16)
    float*               __restrict__ part_m,  // [n_q, N_SPLITS] (log2 domain)
    float*               __restrict__ part_l,  // [n_q, N_SPLITS]
    float*               __restrict__ part_o,  // [n_q, N_SPLITS, 128]
    const int32_t*       __restrict__ d_pos,   // optional [1] device pos ptr (nullptr => pos_offset)
    int pos_offset, int n_q, int n_kv, int cap, int window_size, bool is_ring
) {
    constexpr int   D       = kHeadDim;
    constexpr float kNegInf = -3.402823466e+38f;

    const int sp   = static_cast<int>(blockIdx.x);
    const int kvh  = static_cast<int>(blockIdx.y);
    const int qgrp = static_cast<int>(blockIdx.z);
    const int gqa  = n_q / n_kv;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lq   = qgrp * 16 + wid;
    const bool active_q = (lq < gqa) && (kvh < n_kv);
    const int qh   = active_q ? (kvh * gqa + lq) : 0;

    const int q_pos    = (d_pos != nullptr) ? d_pos[0] : pos_offset;
    const int kv_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int kv_end   = q_pos + 1;
    const int total_kv = kv_end - kv_start;
    if (total_kv <= 0) {
        if (sp == 0 && active_q && lane == 0) {
            part_m[qh * N_SPLITS] = kNegInf;
            part_l[qh * N_SPLITS] = 0.0f;
        }
        return;
    }

    const int eff_sp = detail::compute_eff_splits(total_kv, N_SPLITS);
    if (sp >= eff_sp) return;

    const int chunk    = (total_kv + eff_sp - 1) / eff_sp;
    const int my_start = kv_start + sp * chunk;
    const int my_end   = min(kv_end, my_start + chunk);

    if (my_start >= my_end) {
        if (active_q && lane == 0) {
            part_m[qh * N_SPLITS + sp] = kNegInf;
            part_l[qh * N_SPLITS + sp] = 0.0f;
        }
        return;
    }

    // Load this warp's Q-head ONCE into registers, pre-scaled by `log2(e) / sqrt(128)`
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (active_q) {
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(Q + static_cast<size_t>(qh) * D + lane * 4));
        const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
        const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
        q0 = q01.x * kScaleLog2eD128;
        q1 = q01.y * kScaleLog2eD128;
        q2 = q23.x * kScaleLog2eD128;
        q3 = q23.y * kScaleLog2eD128;
    }

    float m_i = kNegInf;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const __nv_bfloat16* K_bf = reinterpret_cast<const __nv_bfloat16*>(K_cache);
    const __nv_bfloat16* V_bf = reinterpret_cast<const __nv_bfloat16*>(V_cache);
    const uint8_t*       K_u8 = reinterpret_cast<const uint8_t*>(K_cache);
    const uint8_t*       V_u8 = reinterpret_cast<const uint8_t*>(V_cache);

    // Process KV in 32-token L1-lockstep windows (4-token unrolled prefetch inside each window!).
    // All `gqa` warps stay locked inside the exact same 8 KiB (K8V8) / 16 KiB (BF16) SM L1 cache footprint -> 1x HBM read!
    for (int win_start = my_start; win_start < my_end; win_start += 32) {
        const int win_end = min(my_end, win_start + 32);
        if (active_q) {
            int kv_pos = win_start;
            // 4-token unrolled fast-path (4x MLP + 1 o-rescale per 4 tokens!)
            for (; kv_pos + 3 < win_end; kv_pos += 4) {
                const int s0 = is_ring ? ((kv_pos + 0) % cap) : (kv_pos + 0);
                const int s1 = is_ring ? ((kv_pos + 1) % cap) : (kv_pos + 1);
                const int s2 = is_ring ? ((kv_pos + 2) % cap) : (kv_pos + 2);
                const int s3 = is_ring ? ((kv_pos + 3) % cap) : (kv_pos + 3);

                const size_t idx0 = static_cast<size_t>(s0) * n_kv + kvh;
                const size_t idx1 = static_cast<size_t>(s1) * n_kv + kvh;
                const size_t idx2 = static_cast<size_t>(s2) * n_kv + kvh;
                const size_t idx3 = static_cast<size_t>(s3) * n_kv + kvh;

                const size_t b0 = idx0 * D + lane * 4;
                const size_t b1 = idx1 * D + lane * 4;
                const size_t b2 = idx2 * D + lane * 4;
                const size_t b3 = idx3 * D + lane * 4;

                float d0, d1, d2, d3;
                if constexpr (USE_FP8_KV) {
                    // Issue all 4 K loads + scales together for full HBM/L1 latency hiding
                    const float    ks0 = __ldg(K_sc + idx0);
                    const float    ks1 = __ldg(K_sc + idx1);
                    const float    ks2 = __ldg(K_sc + idx2);
                    const float    ks3 = __ldg(K_sc + idx3);
                    const uint32_t kp0 = __ldg(reinterpret_cast<const uint32_t*>(K_u8 + b0));
                    const uint32_t kp1 = __ldg(reinterpret_cast<const uint32_t*>(K_u8 + b1));
                    const uint32_t kp2 = __ldg(reinterpret_cast<const uint32_t*>(K_u8 + b2));
                    const uint32_t kp3 = __ldg(reinterpret_cast<const uint32_t*>(K_u8 + b3));

                    // Pre-issue all 4 V loads + scales before K warp reductions!
                    const float    vs0 = __ldg(V_sc + idx0);
                    const float    vs1 = __ldg(V_sc + idx1);
                    const float    vs2 = __ldg(V_sc + idx2);
                    const float    vs3 = __ldg(V_sc + idx3);
                    const uint32_t vp0 = __ldg(reinterpret_cast<const uint32_t*>(V_u8 + b0));
                    const uint32_t vp1 = __ldg(reinterpret_cast<const uint32_t*>(V_u8 + b1));
                    const uint32_t vp2 = __ldg(reinterpret_cast<const uint32_t*>(V_u8 + b2));
                    const uint32_t vp3 = __ldg(reinterpret_cast<const uint32_t*>(V_u8 + b3));

                    auto dot_fp8 = [&](uint32_t kp, float ks) -> float {
                        const float2 f0 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(kp & 0xFFFFu));
                        const float2 f1 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(kp >> 16));
                        const float acc = fmaf(q0, f0.x, fmaf(q1, f0.y, fmaf(q2, f1.x, q3 * f1.y)));
                        return detail::warp_sum(acc) * ks;
                    };
                    d0 = dot_fp8(kp0, ks0);
                    d1 = dot_fp8(kp1, ks1);
                    d2 = dot_fp8(kp2, ks2);
                    d3 = dot_fp8(kp3, ks3);

                    const float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                    float m_new = m_i;
                    if (m_blk > m_i) {
                        m_new = m_blk;
                        if (l_i > 0.0f) {
                            const float alpha = detail::ex2_approx_f32(m_i - m_new);
                            l_i *= alpha;
                            o0  *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                        }
                        m_i = m_new;
                    }
                    const float p0 = detail::ex2_approx_f32(d0 - m_new);
                    const float p1 = detail::ex2_approx_f32(d1 - m_new);
                    const float p2 = detail::ex2_approx_f32(d2 - m_new);
                    const float p3 = detail::ex2_approx_f32(d3 - m_new);
                    l_i += (p0 + p1) + (p2 + p3);

                    auto acc_v_fp8 = [&](uint32_t vp, float w) {
                        const float2 f0 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(vp & 0xFFFFu));
                        const float2 f1 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(vp >> 16));
                        o0 = fmaf(w, f0.x, o0);
                        o1 = fmaf(w, f0.y, o1);
                        o2 = fmaf(w, f1.x, o2);
                        o3 = fmaf(w, f1.y, o3);
                    };
                    acc_v_fp8(vp0, p0 * vs0);
                    acc_v_fp8(vp1, p1 * vs1);
                    acc_v_fp8(vp2, p2 * vs2);
                    acc_v_fp8(vp3, p3 * vs3);
                } else {
                    const uint2 kv0 = __ldg(reinterpret_cast<const uint2*>(K_bf + b0));
                    const uint2 kv1 = __ldg(reinterpret_cast<const uint2*>(K_bf + b1));
                    const uint2 kv2 = __ldg(reinterpret_cast<const uint2*>(K_bf + b2));
                    const uint2 kv3 = __ldg(reinterpret_cast<const uint2*>(K_bf + b3));

                    const uint2 vv0 = __ldg(reinterpret_cast<const uint2*>(V_bf + b0));
                    const uint2 vv1 = __ldg(reinterpret_cast<const uint2*>(V_bf + b1));
                    const uint2 vv2 = __ldg(reinterpret_cast<const uint2*>(V_bf + b2));
                    const uint2 vv3 = __ldg(reinterpret_cast<const uint2*>(V_bf + b3));

                    auto dot_bf16 = [&](uint2 kv) -> float {
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
                        const float acc = fmaf(q0, f0.x, fmaf(q1, f0.y, fmaf(q2, f1.x, q3 * f1.y)));
                        return detail::warp_sum(acc);
                    };
                    d0 = dot_bf16(kv0);
                    d1 = dot_bf16(kv1);
                    d2 = dot_bf16(kv2);
                    d3 = dot_bf16(kv3);

                    const float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                    float m_new = m_i;
                    if (m_blk > m_i) {
                        m_new = m_blk;
                        if (l_i > 0.0f) {
                            const float alpha = detail::ex2_approx_f32(m_i - m_new);
                            l_i *= alpha;
                            o0  *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                        }
                        m_i = m_new;
                    }
                    const float p0 = detail::ex2_approx_f32(d0 - m_new);
                    const float p1 = detail::ex2_approx_f32(d1 - m_new);
                    const float p2 = detail::ex2_approx_f32(d2 - m_new);
                    const float p3 = detail::ex2_approx_f32(d3 - m_new);
                    l_i += (p0 + p1) + (p2 + p3);

                    auto acc_v_bf16 = [&](uint2 vv, float w) {
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
                        o0 = fmaf(w, f0.x, o0);
                        o1 = fmaf(w, f0.y, o1);
                        o2 = fmaf(w, f1.x, o2);
                        o3 = fmaf(w, f1.y, o3);
                    };
                    acc_v_bf16(vv0, p0);
                    acc_v_bf16(vv1, p1);
                    acc_v_bf16(vv2, p2);
                    acc_v_bf16(vv3, p3);
                }
            }

            // Remainder 0..3 tokens in this window
            for (; kv_pos < win_end; ++kv_pos) {
                const int slot = is_ring ? (kv_pos % cap) : kv_pos;
                const size_t kv_idx = static_cast<size_t>(slot) * n_kv + kvh;
                const size_t base   = kv_idx * D + lane * 4;
                float dot, v0, v1, v2, v3;
                if constexpr (USE_FP8_KV) {
                    const float    ks = __ldg(K_sc + kv_idx);
                    const float    vs = __ldg(V_sc + kv_idx);
                    const uint32_t kp = __ldg(reinterpret_cast<const uint32_t*>(K_u8 + base));
                    const uint32_t vp = __ldg(reinterpret_cast<const uint32_t*>(V_u8 + base));
                    const float2 kf0 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(kp & 0xFFFFu));
                    const float2 kf1 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(kp >> 16));
                    dot = detail::warp_sum(fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)))) * ks;
                    const float2 vf0 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(vp & 0xFFFFu));
                    const float2 vf1 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(vp >> 16));
                    v0 = vf0.x * vs; v1 = vf0.y * vs; v2 = vf1.x * vs; v3 = vf1.y * vs;
                } else {
                    const uint2 kv2 = __ldg(reinterpret_cast<const uint2*>(K_bf + base));
                    const uint2 vv2 = __ldg(reinterpret_cast<const uint2*>(V_bf + base));
                    const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.x));
                    const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.y));
                    dot = detail::warp_sum(fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y))));
                    const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.x));
                    const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.y));
                    v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y;
                }
                if (dot > m_i) {
                    if (l_i > 0.0f) {
                        const float alpha = detail::ex2_approx_f32(m_i - dot);
                        l_i = fmaf(l_i, alpha, 1.0f);
                        o0  = fmaf(o0, alpha, v0);
                        o1  = fmaf(o1, alpha, v1);
                        o2  = fmaf(o2, alpha, v2);
                        o3  = fmaf(o3, alpha, v3);
                    } else {
                        l_i = 1.0f;
                        o0 = v0; o1 = v1; o2 = v2; o3 = v3;
                    }
                    m_i = dot;
                } else {
                    const float p = detail::ex2_approx_f32(dot - m_i);
                    l_i += p;
                    o0 = fmaf(p, v0, o0);
                    o1 = fmaf(p, v1, o1);
                    o2 = fmaf(p, v2, o2);
                    o3 = fmaf(p, v3, o3);
                }
            }
        }
        // Keep all `gqa` warps synchronized inside the same 32-token L1 hot window (0 B SMEM!)
        __syncthreads();
    }

    // Zero-SMEM, zero-barrier direct warp output write!
    if (active_q) {
        if (lane == 0) {
            part_m[qh * N_SPLITS + sp] = m_i;
            part_l[qh * N_SPLITS + sp] = l_i;
        }
        float* po = part_o + (static_cast<size_t>(qh) * N_SPLITS + sp) * D + lane * 4;
        *reinterpret_cast<float4*>(po) = make_float4(o0, o1, o2, o3);
    }
}

template <int N_SPLITS = kGqaDecodeMaxSplits>
static __global__ __launch_bounds__(128, 8)
void gqa_d128_decode_reduce_t1_kernel(
    const float*   __restrict__ part_m, // [n_q, N_SPLITS] (log2 domain)
    const float*   __restrict__ part_l, // [n_q, N_SPLITS]
    const float*   __restrict__ part_o, // [n_q, N_SPLITS, 128]
    __nv_bfloat16* __restrict__ out,    // [n_q, 128]
    const int32_t* __restrict__ d_pos,  // optional [1] (nullptr => pos_offset)
    int pos_offset, int window_size
) {
    constexpr int   D       = kHeadDim;
    constexpr float kNegInf = -3.402823466e+38f;

    const int qh = static_cast<int>(blockIdx.x);
    const int d  = threadIdx.x; // 0..127

    const int q_pos    = (d_pos != nullptr) ? d_pos[0] : pos_offset;
    const int kv_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int total_kv = (q_pos + 1) - kv_start;
    if (total_kv <= 0) {
        out[static_cast<size_t>(qh) * D + d] = __float2bfloat16(0.0f);
        return;
    }

    const int eff_sp = detail::compute_eff_splits(total_kv, N_SPLITS);
    const float* pm = part_m + static_cast<size_t>(qh) * N_SPLITS;
    const float* pl = part_l + static_cast<size_t>(qh) * N_SPLITS;

    float m_all = kNegInf;
    for (int s = 0; s < eff_sp; ++s) {
        if (pl[s] > 0.0f) m_all = fmaxf(m_all, pm[s]);
    }
    float l_all = 0.0f;
    float acc   = 0.0f;
    for (int s = 0; s < eff_sp; ++s) {
        const float ls = pl[s];
        if (ls > 0.0f) {
            const float sc = detail::ex2_approx_f32(pm[s] - m_all);
            l_all = fmaf(ls, sc, l_all);
            acc   = fmaf(part_o[(static_cast<size_t>(qh) * N_SPLITS + s) * D + d], sc, acc);
        }
    }
    out[static_cast<size_t>(qh) * D + d] = __float2bfloat16((l_all > 0.0f) ? (acc / l_all) : 0.0f);
}

// Host dispatcher for GQA-Grouped Split-KV T=1 Decode
template <bool USE_FP8_KV, int N_SPLITS = kGqaDecodeMaxSplits>
inline void launch_gqa_d128_decode_t1(
    const __nv_bfloat16* Q,
    const void* K_cache, const float* K_sc,
    const void* V_cache, const float* V_sc,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* out,
    const int32_t* d_pos, int pos_offset,
    int n_q, int n_kv, int cap, int window_size, bool is_ring,
    cudaStream_t stream = nullptr
) {
    if (n_q <= 0 || n_kv <= 0 || (n_q % n_kv) != 0) return;
    const int gqa        = n_q / n_kv;
    const int gqa_groups = (gqa + 15) / 16;
    const int block_w    = min(16, gqa);
    gqa_d128_decode_split_t1_kernel<USE_FP8_KV, N_SPLITS><<<dim3(N_SPLITS, n_kv, gqa_groups), block_w * 32, 0, stream>>>(
        Q, K_cache, K_sc, V_cache, V_sc, part_m, part_l, part_o,
        d_pos, pos_offset, n_q, n_kv, cap, window_size, is_ring);
    gqa_d128_decode_reduce_t1_kernel<N_SPLITS><<<n_q, 128, 0, stream>>>(
        part_m, part_l, part_o, out, d_pos, pos_offset, window_size);
}

// ============================================================================
// 2. `256T ldmatrix` Tensor-Core FlashAttention Prefill (`D=128`, `K8V8` & `BF16`)
//    - 256 threads (8 warps x 16 Q-vectors = `BQ=128`) sharing XOR-swizzled `BKV=32` K/V tiles
//      across GQA heads & consecutive tokens (`q_idx = t * gqa + local_q`).
//    - `m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Core `Q@K^T` and `P@V` (FP32 accumulators!).
//    - Exact causal + optional `swa_window > 0` + optional ring indexing (`slot = kv_pos % cap`).
//    - `49,152 B` (48.0 KiB) static SMEM (2 CTAs/SM = 16 warps/SM on sm_120a), 0 B spills, 0 B stack!
// ============================================================================
template <bool USE_FP8_KV>
static __global__ __launch_bounds__(256, 2)
void gqa_d128_prefill_tc_256t_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [T, n_q, 128]
    const void*          __restrict__ K_cache, // [cap, n_kv, 128] (uint8 or bf16)
    const float*         __restrict__ K_sc,    // [cap, n_kv] (FP8 only; nullptr for BF16)
    const void*          __restrict__ V_cache, // [cap, n_kv, 128] (uint8 or bf16)
    const float*         __restrict__ V_sc,    // [cap, n_kv] (FP8 only; nullptr for BF16)
    __nv_bfloat16*       __restrict__ out,     // [T, n_q, 128]
    int T, int pos_offset, int n_q, int n_kv, int cap, int window_size, bool is_ring
) {
    constexpr int kWarps = 8;
    constexpr int BQ     = kWarps * 16; // 128 Q-vectors per CTA
    constexpr int BKV    = 32;          // 32 KV tokens per tile
    constexpr int D      = kHeadDim;

    const int gqa     = n_q / n_kv;
    const int total_q = T * gqa;
    const int q_base  = static_cast<int>(blockIdx.x) * BQ;
    const int kvh     = static_cast<int>(blockIdx.y);
    if (q_base >= total_q || kvh >= n_kv) return;

    const int tid  = threadIdx.x; // 0..255
    const int wp   = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    // Exact 49,152 B (48.0 KiB) static SMEM: 32 KiB Q/epilogue union + 8 KiB K + 8 KiB V!
    __shared__ union {
        alignas(16) __nv_bfloat16 q[kWarps][16][D]; // 32,768 B
        alignas(16) float         ep[kWarps][8][D]; // 32,768 B (aliased for coalesced epilogue!)
    } sh_qe;
    __shared__ alignas(16) __nv_bfloat16 sh_k[BKV][D]; // 8,192 B
    __shared__ alignas(16) __nv_bfloat16 sh_v[BKV][D]; // 8,192 B

    // 1. Each warp stages its own 16 Q-vectors into XOR-swizzled `sh_qe.q[wp][16][128]`
    {
        const int c8   = lane & 15; // 0..15 (16B chunk = 8 BF16)
        const int r_hi = lane >> 4; // 0..1
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r     = p * 2 + r_hi;
            const int q_idx = q_base + wp * 16 + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q_idx < total_q) {
                const int qt = q_idx / gqa;
                const int lq = q_idx - qt * gqa;
                const int hq = kvh * gqa + lq;
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q + (static_cast<size_t>(qt) * n_q + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_qe.q[wp][r][detail::swz128_chunk(r, c8)]) = qv;
        }
    }
    __syncwarp();

    // 2. CTA-level, warp-level, and per-lane row causal + SWA bounds
    const int q_first       = q_base;
    const int q_last        = min(total_q - 1, q_base + BQ - 1);
    const int q_pos_cta_min = pos_offset + (q_first / gqa);
    const int q_pos_cta_max = pos_offset + (q_last / gqa);
    const int kv_beg_cta    = (window_size > 0 && q_pos_cta_min >= window_size)
                            ? (q_pos_cta_min - window_size + 1) : 0;
    const int kv_end_cta    = q_pos_cta_max + 1;

    const int w_first      = q_base + wp * 16;
    const bool w_valid     = (w_first < total_q);
    const bool w_full      = (w_first + 15 < total_q);
    const int w_last       = w_valid ? min(total_q - 1, w_first + 15) : 0;
    const int w_q_pos_min  = w_valid ? (pos_offset + (w_first / gqa)) : 0;
    const int w_q_pos_max  = w_valid ? (pos_offset + (w_last / gqa)) : -1;
    const int w_kv_beg_min = (w_valid && window_size > 0 && w_q_pos_min >= window_size)
                           ? (w_q_pos_min - window_size + 1) : 0;
    const int w_kv_beg_max = (w_valid && window_size > 0 && w_q_pos_max >= window_size)
                           ? (w_q_pos_max - window_size + 1) : 0;

    const int q_idx_lo  = w_first + g;
    const int q_idx_hi  = q_idx_lo + 8;
    const int q_pos_lo  = (q_idx_lo < total_q) ? (pos_offset + (q_idx_lo / gqa)) : -1;
    const int q_pos_hi  = (q_idx_hi < total_q) ? (pos_offset + (q_idx_hi / gqa)) : -1;
    const int kv_beg_lo = (q_pos_lo >= 0)
                        ? ((window_size > 0 && q_pos_lo >= window_size) ? (q_pos_lo - window_size + 1) : 0)
                        : 0x3fffffff;
    const int kv_beg_hi = (q_pos_hi >= 0)
                        ? ((window_size > 0 && q_pos_hi >= window_size) ? (q_pos_hi - window_size + 1) : 0)
                        : 0x3fffffff;

    // Online softmax state (in log2 domain -> 1-instruction MUFU.EX2!) & FP32 output accumulators
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const __nv_bfloat16* K_bf = reinterpret_cast<const __nv_bfloat16*>(K_cache);
    const __nv_bfloat16* V_bf = reinterpret_cast<const __nv_bfloat16*>(V_cache);
    const uint8_t*       K_u8 = reinterpret_cast<const uint8_t*>(K_cache);
    const uint8_t*       V_u8 = reinterpret_cast<const uint8_t*>(V_cache);

    const int ld_c8 = tid & 15; // 0..15
    const int ld_r0 = tid >> 4; // 0..15
    const int rq    = lane & 15;
    const int cq_h  = lane >> 4;
    const int rk    = lane & 7;
    const int ck_h  = (lane >> 3) & 1;
    const int rv    = lane & 15;

    // 3. Main BKV=32 KV tile loop
    for (int tile_kv0 = kv_beg_cta; tile_kv0 < kv_end_cta; tile_kv0 += BKV) {
        const int tile_n = min(BKV, kv_end_cta - tile_kv0);

        // 3a) 256 threads cooperatively load K & V (2 iterations x 16B per thread = 512 chunks = 32x128!)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tk = p * 16 + ld_r0;
            uint4 kv_val = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv_val = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tile_n) {
                const int kv_pos   = tile_kv0 + tk;
                const int slot     = is_ring ? (kv_pos % cap) : kv_pos;
                const size_t kv_id = static_cast<size_t>(slot) * n_kv + kvh;
                const size_t base  = kv_id * D + ld_c8 * 8;
                if constexpr (USE_FP8_KV) {
                    const float ks = __ldg(K_sc + kv_id);
                    const float vs = __ldg(V_sc + kv_id);
                    const uint2 kp = __ldg(reinterpret_cast<const uint2*>(K_u8 + base));
                    const uint2 vp = __ldg(reinterpret_cast<const uint2*>(V_u8 + base));
                    kv_val.x = detail::cvt_e4m3x2_scaled_bf16x2_u32(static_cast<uint16_t>(kp.x & 0xFFFFu), ks);
                    kv_val.y = detail::cvt_e4m3x2_scaled_bf16x2_u32(static_cast<uint16_t>(kp.x >> 16),      ks);
                    kv_val.z = detail::cvt_e4m3x2_scaled_bf16x2_u32(static_cast<uint16_t>(kp.y & 0xFFFFu), ks);
                    kv_val.w = detail::cvt_e4m3x2_scaled_bf16x2_u32(static_cast<uint16_t>(kp.y >> 16),      ks);

                    vv_val.x = detail::cvt_e4m3x2_scaled_bf16x2_u32(static_cast<uint16_t>(vp.x & 0xFFFFu), vs);
                    vv_val.y = detail::cvt_e4m3x2_scaled_bf16x2_u32(static_cast<uint16_t>(vp.x >> 16),      vs);
                    vv_val.z = detail::cvt_e4m3x2_scaled_bf16x2_u32(static_cast<uint16_t>(vp.y & 0xFFFFu), vs);
                    vv_val.w = detail::cvt_e4m3x2_scaled_bf16x2_u32(static_cast<uint16_t>(vp.y >> 16),      vs);
                } else {
                    kv_val = __ldg(reinterpret_cast<const uint4*>(K_bf + base));
                    vv_val = __ldg(reinterpret_cast<const uint4*>(V_bf + base));
                }
            }
            const int swz_c = detail::swz128_chunk(tk, ld_c8);
            *reinterpret_cast<uint4*>(&sh_k[tk][swz_c]) = kv_val;
            *reinterpret_cast<uint4*>(&sh_v[tk][swz_c]) = vv_val;
        }
        __syncthreads();

        // 3b) Warp-uniform tile overlap skip: skip Q@K^T + softmax + P@V if tile is completely outside warp's window
        const bool warp_active = w_valid && (tile_kv0 <= w_q_pos_max) && ((tile_kv0 + tile_n - 1) >= w_kv_beg_min);
        if (warp_active) {
            // S[16, 32] = Q[16, 128] @ K[32, 128]^T via ldmatrix + m16n8k16 FP32-accum TC
            float s[4][4] = {};
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                uint32_t a0, a1, a2, a3;
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh_qe.q[wp][rq][detail::swz128_chunk(rq, kd * 2 + cq_h)]));
                detail::ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    const int r_k = nt * 8 + rk;
                    const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh_k[r_k][detail::swz128_chunk(r_k, kd * 2 + ck_h)]));
                    detail::ldmatrix_x2_bf16(b0, b1, ak);
                    detail::mma_m16n8k16_bf16(
                        s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }

            // Online softmax (unmasked interior fast-path vs exact causal/SWA boundary path)
            uint32_t pa[2][4];
            const bool fully_unmasked = w_full && (tile_n == BKV) &&
                                        (tile_kv0 >= w_kv_beg_max) &&
                                        ((tile_kv0 + BKV - 1) <= w_q_pos_min);
            if (fully_unmasked) {
                float mt_lo = -1e30f;
                float mt_hi = -1e30f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] *= kScaleLog2eD128;
                    s[nt][1] *= kScaleLog2eD128;
                    s[nt][2] *= kScaleLog2eD128;
                    s[nt][3] *= kScaleLog2eD128;
                    mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                    mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
                }
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 1));
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 2));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 1));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 2));

                const float mn_lo = fmaxf(m_lo, mt_lo);
                const float mn_hi = fmaxf(m_hi, mt_hi);
                const float al_lo = (l_lo > 0.0f) ? detail::ex2_approx_f32(m_lo - mn_lo) : 0.0f;
                const float al_hi = (l_hi > 0.0f) ? detail::ex2_approx_f32(m_hi - mn_hi) : 0.0f;

                if (l_lo > 0.0f || l_hi > 0.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                        o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                    }
                }

                float ps_lo = 0.0f, ps_hi = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int n0 = ks * 2;
                    const int n1 = n0 + 1;
                    const float p00 = detail::ex2_approx_f32(s[n0][0] - mn_lo);
                    const float p01 = detail::ex2_approx_f32(s[n0][1] - mn_lo);
                    const float p10 = detail::ex2_approx_f32(s[n1][0] - mn_lo);
                    const float p11 = detail::ex2_approx_f32(s[n1][1] - mn_lo);
                    ps_lo += (p00 + p01) + (p10 + p11);

                    const float p02 = detail::ex2_approx_f32(s[n0][2] - mn_hi);
                    const float p03 = detail::ex2_approx_f32(s[n0][3] - mn_hi);
                    const float p12 = detail::ex2_approx_f32(s[n1][2] - mn_hi);
                    const float p13 = detail::ex2_approx_f32(s[n1][3] - mn_hi);
                    ps_hi += (p02 + p03) + (p12 + p13);

                    pa[ks][0] = detail::pack_f2_bf162_u32(p00, p01);
                    pa[ks][1] = detail::pack_f2_bf162_u32(p02, p03);
                    pa[ks][2] = detail::pack_f2_bf162_u32(p10, p11);
                    pa[ks][3] = detail::pack_f2_bf162_u32(p12, p13);
                }
                ps_lo += __shfl_xor_sync(0xFFFFFFFFu, ps_lo, 1);
                ps_lo += __shfl_xor_sync(0xFFFFFFFFu, ps_lo, 2);
                ps_hi += __shfl_xor_sync(0xFFFFFFFFu, ps_hi, 1);
                ps_hi += __shfl_xor_sync(0xFFFFFFFFu, ps_hi, 2);
                l_lo = fmaf(l_lo, al_lo, ps_lo);
                m_lo = mn_lo;
                l_hi = fmaf(l_hi, al_hi, ps_hi);
                m_hi = mn_hi;
            } else {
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
                    s[nt][0] = v0_lo ? (s[nt][0] * kScaleLog2eD128) : -1e30f;
                    s[nt][1] = v1_lo ? (s[nt][1] * kScaleLog2eD128) : -1e30f;
                    s[nt][2] = v0_hi ? (s[nt][2] * kScaleLog2eD128) : -1e30f;
                    s[nt][3] = v1_hi ? (s[nt][3] * kScaleLog2eD128) : -1e30f;
                    mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                    mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
                }
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 1));
                mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 2));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 1));
                mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 2));

                const bool  any_lo = (mt_lo > -1e29f);
                const bool  any_hi = (mt_hi > -1e29f);
                const float mn_lo  = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
                const float mn_hi  = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
                const float al_lo  = any_lo ? ((l_lo > 0.0f) ? detail::ex2_approx_f32(m_lo - mn_lo) : 0.0f) : 1.0f;
                const float al_hi  = any_hi ? ((l_hi > 0.0f) ? detail::ex2_approx_f32(m_hi - mn_hi) : 0.0f) : 1.0f;

                if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                        o[dt][2] *= al_hi; o[dt][3] *= al_hi;
                    }
                }

                float ps_lo = 0.0f, ps_hi = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int n0 = ks * 2;
                    const int n1 = n0 + 1;
                    const float p00 = (s[n0][0] > -1e29f) ? detail::ex2_approx_f32(s[n0][0] - mn_lo) : 0.0f;
                    const float p01 = (s[n0][1] > -1e29f) ? detail::ex2_approx_f32(s[n0][1] - mn_lo) : 0.0f;
                    const float p10 = (s[n1][0] > -1e29f) ? detail::ex2_approx_f32(s[n1][0] - mn_lo) : 0.0f;
                    const float p11 = (s[n1][1] > -1e29f) ? detail::ex2_approx_f32(s[n1][1] - mn_lo) : 0.0f;
                    ps_lo += (p00 + p01) + (p10 + p11);

                    const float p02 = (s[n0][2] > -1e29f) ? detail::ex2_approx_f32(s[n0][2] - mn_hi) : 0.0f;
                    const float p03 = (s[n0][3] > -1e29f) ? detail::ex2_approx_f32(s[n0][3] - mn_hi) : 0.0f;
                    const float p12 = (s[n1][2] > -1e29f) ? detail::ex2_approx_f32(s[n1][2] - mn_hi) : 0.0f;
                    const float p13 = (s[n1][3] > -1e29f) ? detail::ex2_approx_f32(s[n1][3] - mn_hi) : 0.0f;
                    ps_hi += (p02 + p03) + (p12 + p13);

                    pa[ks][0] = detail::pack_f2_bf162_u32(p00, p01);
                    pa[ks][1] = detail::pack_f2_bf162_u32(p02, p03);
                    pa[ks][2] = detail::pack_f2_bf162_u32(p10, p11);
                    pa[ks][3] = detail::pack_f2_bf162_u32(p12, p13);
                }
                // Unconditional warp shuffles (safe under row-level divergence!)
                ps_lo += __shfl_xor_sync(0xFFFFFFFFu, ps_lo, 1);
                ps_lo += __shfl_xor_sync(0xFFFFFFFFu, ps_lo, 2);
                ps_hi += __shfl_xor_sync(0xFFFFFFFFu, ps_hi, 1);
                ps_hi += __shfl_xor_sync(0xFFFFFFFFu, ps_hi, 2);
                if (any_lo) {
                    l_lo = fmaf(l_lo, al_lo, ps_lo);
                    m_lo = mn_lo;
                }
                if (any_hi) {
                    l_hi = fmaf(l_hi, al_hi, ps_hi);
                    m_hi = mn_hi;
                }
            }

            // O[16, 128] += P[16, 32] @ V[32, 128] via ldmatrix.x2.trans + m16n8k16 FP32-accum TC
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int r_v = ks * 16 + rv;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    uint32_t vb0, vb1;
                    const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh_v[r_v][detail::swz128_chunk(r_v, dt)]));
                    detail::ldmatrix_x2_trans_bf16(vb0, vb1, av);
                    detail::mma_m16n8k16_bf16(
                        o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                        pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
                }
            }
        }
        __syncthreads();
    }

    // Ensure all warps finished reading sh_qe.q before aliasing sh_qe.ep (covers empty-loop corner case too)
    __syncthreads();

    if (!w_valid) return;

    // 4. Coalesced BF16 epilogue via aliased `sh_qe.ep[wp][8][128]` (2 halves of 8 rows)
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float inv = (half == 0) ? inv_lo : inv_hi;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            sh_qe.ep[wp][g][dt * 8 + t4 * 2 + 0] = ((half == 0) ? o[dt][0] : o[dt][2]) * inv;
            sh_qe.ep[wp][g][dt * 8 + t4 * 2 + 1] = ((half == 0) ? o[dt][1] : o[dt][3]) * inv;
        }
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            const int q_idx = w_first + half * 8 + r;
            if (q_idx >= total_q) break;
            const int qt = q_idx / gqa;
            const int lq = q_idx - qt * gqa;
            const int hq = kvh * gqa + lq;

            const float o0 = sh_qe.ep[wp][r][lane * 4 + 0];
            const float o1 = sh_qe.ep[wp][r][lane * 4 + 1];
            const float o2 = sh_qe.ep[wp][r][lane * 4 + 2];
            const float o3 = sh_qe.ep[wp][r][lane * 4 + 3];
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
            __nv_bfloat16* dst = out + (static_cast<size_t>(qt) * n_q + hq) * D + lane * 4;
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&b0),
                *reinterpret_cast<const uint32_t*>(&b1));
        }
        __syncwarp();
    }
}

// Host dispatcher for `256T ldmatrix` TC FlashAttention Prefill
template <bool USE_FP8_KV>
inline void launch_gqa_d128_prefill_tc(
    const __nv_bfloat16* Q,
    const void* K_cache, const float* K_sc,
    const void* V_cache, const float* V_sc,
    __nv_bfloat16* out,
    int T, int pos_offset, int n_q, int n_kv, int cap, int window_size, bool is_ring,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || n_q <= 0 || n_kv <= 0 || (n_q % n_kv) != 0) return;
    const int gqa     = n_q / n_kv;
    const int total_q = T * gqa;
    const dim3 grid((total_q + 127) / 128, n_kv);
    gqa_d128_prefill_tc_256t_kernel<USE_FP8_KV><<<grid, 256, 0, stream>>>(
        Q, K_cache, K_sc, V_cache, V_sc, out,
        T, pos_offset, n_q, n_kv, cap, window_size, is_ring);
}

// ============================================================================
// 3. Multi-Token Split-KV Verify Attention (`T in [2..16]`, `D=128`, `K8V8` & `BF16`)
//    Solves the `BQ=128` TC Prefill SM starvation cliff when `T <= 16` (`total_q <= 96` => only 8 CTAs!).
//    - Grid:  dim3(N_SPLITS, n_kv, (T * gqa + 15) / 16)
//    - Block: min(16, T * gqa) * 32 threads (1 warp per `(qt, lq)` Q-vector; up to 16 Q-vectors = ~2.67 tokens
//      share the EXACT SAME 32-token L1 KV window -> 2.67x fewer HBM KV reads than `T` sequential `T=1` launches
//      AND 256..2048 CTAs saturating all 170 SMs on RTX 5090!).
//    - Exact causal + optional SWA window + ring support.
//    - 0 B static SMEM, 0 B spills, 0 B stack, deterministic ascending split reduction!
// ============================================================================
template <bool USE_FP8_KV, int N_SPLITS = kGqaVerifyMaxSplits>
static __global__ __launch_bounds__(512, 2)
void gqa_d128_verify_split_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [T, n_q, 128]
    const void*          __restrict__ K_cache, // [cap, n_kv, 128]
    const float*         __restrict__ K_sc,    // [cap, n_kv] (FP8 only)
    const void*          __restrict__ V_cache, // [cap, n_kv, 128]
    const float*         __restrict__ V_sc,    // [cap, n_kv] (FP8 only)
    float*               __restrict__ part_m,  // [T, n_q, N_SPLITS] (log2 domain)
    float*               __restrict__ part_l,  // [T, n_q, N_SPLITS]
    float*               __restrict__ part_o,  // [T, n_q, N_SPLITS, 128]
    int T, int pos_offset, int n_q, int n_kv, int cap, int window_size, bool is_ring
) {
    constexpr int   D       = kHeadDim;
    constexpr float kNegInf = -3.402823466e+38f;

    const int sp      = static_cast<int>(blockIdx.x);
    const int kvh     = static_cast<int>(blockIdx.y);
    const int qgrp    = static_cast<int>(blockIdx.z);
    const int gqa     = n_q / n_kv;
    const int total_q = T * gqa;
    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int q_idx   = qgrp * 16 + wid;
    const bool active_q = (q_idx < total_q) && (kvh < n_kv);

    const int qt   = active_q ? (q_idx / gqa) : 0;
    const int lq   = active_q ? (q_idx - qt * gqa) : 0;
    const int qh   = active_q ? (kvh * gqa + lq) : 0;
    const int qrow_id = qt * n_q + qh;

    const int q_pos_min   = pos_offset;
    const int q_pos_max   = pos_offset + T - 1;
    const int kv_beg_cta  = (window_size > 0 && q_pos_min >= window_size) ? (q_pos_min - window_size + 1) : 0;
    const int kv_end_cta  = q_pos_max + 1;
    const int total_kv    = kv_end_cta - kv_beg_cta;
    if (total_kv <= 0) {
        if (sp == 0 && active_q && lane == 0) {
            part_m[static_cast<size_t>(qrow_id) * N_SPLITS] = kNegInf;
            part_l[static_cast<size_t>(qrow_id) * N_SPLITS] = 0.0f;
        }
        return;
    }

    const int eff_sp = detail::compute_eff_splits(total_kv, N_SPLITS);
    if (sp >= eff_sp) return;

    const int chunk    = (total_kv + eff_sp - 1) / eff_sp;
    const int my_start = kv_beg_cta + sp * chunk;
    const int my_end   = min(kv_end_cta, my_start + chunk);

    if (my_start >= my_end) {
        if (active_q && lane == 0) {
            part_m[static_cast<size_t>(qrow_id) * N_SPLITS + sp] = kNegInf;
            part_l[static_cast<size_t>(qrow_id) * N_SPLITS + sp] = 0.0f;
        }
        return;
    }

    const int my_q_pos   = pos_offset + qt;
    const int my_kv_beg  = (window_size > 0 && my_q_pos >= window_size) ? (my_q_pos - window_size + 1) : 0;
    const int my_kv_end  = my_q_pos + 1;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (active_q) {
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(
            Q + static_cast<size_t>(qrow_id) * D + lane * 4));
        const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
        const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
        q0 = q01.x * kScaleLog2eD128;
        q1 = q01.y * kScaleLog2eD128;
        q2 = q23.x * kScaleLog2eD128;
        q3 = q23.y * kScaleLog2eD128;
    }

    float m_i = kNegInf;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const __nv_bfloat16* K_bf = reinterpret_cast<const __nv_bfloat16*>(K_cache);
    const __nv_bfloat16* V_bf = reinterpret_cast<const __nv_bfloat16*>(V_cache);
    const uint8_t*       K_u8 = reinterpret_cast<const uint8_t*>(K_cache);
    const uint8_t*       V_u8 = reinterpret_cast<const uint8_t*>(V_cache);

    for (int win_start = my_start; win_start < my_end; win_start += 32) {
        const int win_end = min(my_end, win_start + 32);
        if (active_q) {
            const int w_lo = max(win_start, my_kv_beg);
            const int w_hi = min(win_end, my_kv_end);
            int kv_pos = w_lo;
            for (; kv_pos + 3 < w_hi; kv_pos += 4) {
                const int s0 = is_ring ? ((kv_pos + 0) % cap) : (kv_pos + 0);
                const int s1 = is_ring ? ((kv_pos + 1) % cap) : (kv_pos + 1);
                const int s2 = is_ring ? ((kv_pos + 2) % cap) : (kv_pos + 2);
                const int s3 = is_ring ? ((kv_pos + 3) % cap) : (kv_pos + 3);

                const size_t idx0 = static_cast<size_t>(s0) * n_kv + kvh;
                const size_t idx1 = static_cast<size_t>(s1) * n_kv + kvh;
                const size_t idx2 = static_cast<size_t>(s2) * n_kv + kvh;
                const size_t idx3 = static_cast<size_t>(s3) * n_kv + kvh;

                const size_t b0 = idx0 * D + lane * 4;
                const size_t b1 = idx1 * D + lane * 4;
                const size_t b2 = idx2 * D + lane * 4;
                const size_t b3 = idx3 * D + lane * 4;

                if constexpr (USE_FP8_KV) {
                    const float    ks0 = __ldg(K_sc + idx0);
                    const float    ks1 = __ldg(K_sc + idx1);
                    const float    ks2 = __ldg(K_sc + idx2);
                    const float    ks3 = __ldg(K_sc + idx3);
                    const uint32_t kp0 = __ldg(reinterpret_cast<const uint32_t*>(K_u8 + b0));
                    const uint32_t kp1 = __ldg(reinterpret_cast<const uint32_t*>(K_u8 + b1));
                    const uint32_t kp2 = __ldg(reinterpret_cast<const uint32_t*>(K_u8 + b2));
                    const uint32_t kp3 = __ldg(reinterpret_cast<const uint32_t*>(K_u8 + b3));

                    const float    vs0 = __ldg(V_sc + idx0);
                    const float    vs1 = __ldg(V_sc + idx1);
                    const float    vs2 = __ldg(V_sc + idx2);
                    const float    vs3 = __ldg(V_sc + idx3);
                    const uint32_t vp0 = __ldg(reinterpret_cast<const uint32_t*>(V_u8 + b0));
                    const uint32_t vp1 = __ldg(reinterpret_cast<const uint32_t*>(V_u8 + b1));
                    const uint32_t vp2 = __ldg(reinterpret_cast<const uint32_t*>(V_u8 + b2));
                    const uint32_t vp3 = __ldg(reinterpret_cast<const uint32_t*>(V_u8 + b3));

                    auto dot_fp8 = [&](uint32_t kp, float ks) -> float {
                        const float2 f0 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(kp & 0xFFFFu));
                        const float2 f1 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(kp >> 16));
                        return detail::warp_sum(fmaf(q0, f0.x, fmaf(q1, f0.y, fmaf(q2, f1.x, q3 * f1.y)))) * ks;
                    };
                    const float d0 = dot_fp8(kp0, ks0);
                    const float d1 = dot_fp8(kp1, ks1);
                    const float d2 = dot_fp8(kp2, ks2);
                    const float d3 = dot_fp8(kp3, ks3);

                    const float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                    float m_new = m_i;
                    if (m_blk > m_i) {
                        m_new = m_blk;
                        if (l_i > 0.0f) {
                            const float alpha = detail::ex2_approx_f32(m_i - m_new);
                            l_i *= alpha;
                            o0  *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                        }
                        m_i = m_new;
                    }
                    const float p0 = detail::ex2_approx_f32(d0 - m_new);
                    const float p1 = detail::ex2_approx_f32(d1 - m_new);
                    const float p2 = detail::ex2_approx_f32(d2 - m_new);
                    const float p3 = detail::ex2_approx_f32(d3 - m_new);
                    l_i += (p0 + p1) + (p2 + p3);

                    auto acc_v_fp8 = [&](uint32_t vp, float w) {
                        const float2 f0 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(vp & 0xFFFFu));
                        const float2 f1 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(vp >> 16));
                        o0 = fmaf(w, f0.x, o0);
                        o1 = fmaf(w, f0.y, o1);
                        o2 = fmaf(w, f1.x, o2);
                        o3 = fmaf(w, f1.y, o3);
                    };
                    acc_v_fp8(vp0, p0 * vs0);
                    acc_v_fp8(vp1, p1 * vs1);
                    acc_v_fp8(vp2, p2 * vs2);
                    acc_v_fp8(vp3, p3 * vs3);
                } else {
                    const uint2 kv0 = __ldg(reinterpret_cast<const uint2*>(K_bf + b0));
                    const uint2 kv1 = __ldg(reinterpret_cast<const uint2*>(K_bf + b1));
                    const uint2 kv2 = __ldg(reinterpret_cast<const uint2*>(K_bf + b2));
                    const uint2 kv3 = __ldg(reinterpret_cast<const uint2*>(K_bf + b3));

                    const uint2 vv0 = __ldg(reinterpret_cast<const uint2*>(V_bf + b0));
                    const uint2 vv1 = __ldg(reinterpret_cast<const uint2*>(V_bf + b1));
                    const uint2 vv2 = __ldg(reinterpret_cast<const uint2*>(V_bf + b2));
                    const uint2 vv3 = __ldg(reinterpret_cast<const uint2*>(V_bf + b3));

                    auto dot_bf16 = [&](uint2 kv) -> float {
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
                        return detail::warp_sum(fmaf(q0, f0.x, fmaf(q1, f0.y, fmaf(q2, f1.x, q3 * f1.y))));
                    };
                    const float d0 = dot_bf16(kv0);
                    const float d1 = dot_bf16(kv1);
                    const float d2 = dot_bf16(kv2);
                    const float d3 = dot_bf16(kv3);

                    const float m_blk = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                    float m_new = m_i;
                    if (m_blk > m_i) {
                        m_new = m_blk;
                        if (l_i > 0.0f) {
                            const float alpha = detail::ex2_approx_f32(m_i - m_new);
                            l_i *= alpha;
                            o0  *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                        }
                        m_i = m_new;
                    }
                    const float p0 = detail::ex2_approx_f32(d0 - m_new);
                    const float p1 = detail::ex2_approx_f32(d1 - m_new);
                    const float p2 = detail::ex2_approx_f32(d2 - m_new);
                    const float p3 = detail::ex2_approx_f32(d3 - m_new);
                    l_i += (p0 + p1) + (p2 + p3);

                    auto acc_v_bf16 = [&](uint2 vv, float w) {
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
                        o0 = fmaf(w, f0.x, o0);
                        o1 = fmaf(w, f0.y, o1);
                        o2 = fmaf(w, f1.x, o2);
                        o3 = fmaf(w, f1.y, o3);
                    };
                    acc_v_bf16(vv0, p0);
                    acc_v_bf16(vv1, p1);
                    acc_v_bf16(vv2, p2);
                    acc_v_bf16(vv3, p3);
                }
            }
            for (; kv_pos < w_hi; ++kv_pos) {
                const int slot = is_ring ? (kv_pos % cap) : kv_pos;
                const size_t kv_idx = static_cast<size_t>(slot) * n_kv + kvh;
                const size_t base   = kv_idx * D + lane * 4;
                float dot, v0, v1, v2, v3;
                if constexpr (USE_FP8_KV) {
                    const float    ks = __ldg(K_sc + kv_idx);
                    const float    vs = __ldg(V_sc + kv_idx);
                    const uint32_t kp = __ldg(reinterpret_cast<const uint32_t*>(K_u8 + base));
                    const uint32_t vp = __ldg(reinterpret_cast<const uint32_t*>(V_u8 + base));
                    const float2 kf0 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(kp & 0xFFFFu));
                    const float2 kf1 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(kp >> 16));
                    dot = detail::warp_sum(fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)))) * ks;
                    const float2 vf0 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(vp & 0xFFFFu));
                    const float2 vf1 = detail::cvt_e4m3x2_f32(static_cast<uint16_t>(vp >> 16));
                    v0 = vf0.x * vs; v1 = vf0.y * vs; v2 = vf1.x * vs; v3 = vf1.y * vs;
                } else {
                    const uint2 kv2 = __ldg(reinterpret_cast<const uint2*>(K_bf + base));
                    const uint2 vv2 = __ldg(reinterpret_cast<const uint2*>(V_bf + base));
                    const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.x));
                    const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.y));
                    dot = detail::warp_sum(fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y))));
                    const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.x));
                    const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.y));
                    v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y;
                }
                if (dot > m_i) {
                    if (l_i > 0.0f) {
                        const float alpha = detail::ex2_approx_f32(m_i - dot);
                        l_i = fmaf(l_i, alpha, 1.0f);
                        o0  = fmaf(o0, alpha, v0);
                        o1  = fmaf(o1, alpha, v1);
                        o2  = fmaf(o2, alpha, v2);
                        o3  = fmaf(o3, alpha, v3);
                    } else {
                        l_i = 1.0f;
                        o0 = v0; o1 = v1; o2 = v2; o3 = v3;
                    }
                    m_i = dot;
                } else {
                    const float p = detail::ex2_approx_f32(dot - m_i);
                    l_i += p;
                    o0 = fmaf(p, v0, o0);
                    o1 = fmaf(p, v1, o1);
                    o2 = fmaf(p, v2, o2);
                    o3 = fmaf(p, v3, o3);
                }
            }
        }
        __syncthreads();
    }

    if (active_q) {
        if (lane == 0) {
            part_m[static_cast<size_t>(qrow_id) * N_SPLITS + sp] = m_i;
            part_l[static_cast<size_t>(qrow_id) * N_SPLITS + sp] = l_i;
        }
        float* po = part_o + (static_cast<size_t>(qrow_id) * N_SPLITS + sp) * D + lane * 4;
        *reinterpret_cast<float4*>(po) = make_float4(o0, o1, o2, o3);
    }
}

template <int N_SPLITS = kGqaVerifyMaxSplits>
static __global__ __launch_bounds__(128, 8)
void gqa_d128_verify_reduce_kernel(
    const float*   __restrict__ part_m, // [T, n_q, N_SPLITS] (log2 domain)
    const float*   __restrict__ part_l, // [T, n_q, N_SPLITS]
    const float*   __restrict__ part_o, // [T, n_q, N_SPLITS, 128]
    __nv_bfloat16* __restrict__ out,    // [T, n_q, 128]
    int T, int pos_offset, int n_q, int window_size
) {
    constexpr int   D       = kHeadDim;
    constexpr float kNegInf = -3.402823466e+38f;

    const int qh = static_cast<int>(blockIdx.x);
    const int qt = static_cast<int>(blockIdx.y);
    const int d  = threadIdx.x;
    const int qrow_id = qt * n_q + qh;

    const int kv_beg_cta = (window_size > 0 && pos_offset >= window_size) ? (pos_offset - window_size + 1) : 0;
    const int total_kv   = (pos_offset + T) - kv_beg_cta;
    if (total_kv <= 0) {
        out[static_cast<size_t>(qrow_id) * D + d] = __float2bfloat16(0.0f);
        return;
    }

    const int eff_sp = detail::compute_eff_splits(total_kv, N_SPLITS);
    const float* pm = part_m + static_cast<size_t>(qrow_id) * N_SPLITS;
    const float* pl = part_l + static_cast<size_t>(qrow_id) * N_SPLITS;

    float m_all = kNegInf;
    for (int s = 0; s < eff_sp; ++s) {
        if (pl[s] > 0.0f) m_all = fmaxf(m_all, pm[s]);
    }
    float l_all = 0.0f;
    float acc   = 0.0f;
    for (int s = 0; s < eff_sp; ++s) {
        const float ls = pl[s];
        if (ls > 0.0f) {
            const float sc = detail::ex2_approx_f32(pm[s] - m_all);
            l_all = fmaf(ls, sc, l_all);
            acc   = fmaf(part_o[(static_cast<size_t>(qrow_id) * N_SPLITS + s) * D + d], sc, acc);
        }
    }
    out[static_cast<size_t>(qrow_id) * D + d] = __float2bfloat16((l_all > 0.0f) ? (acc / l_all) : 0.0f);
}

template <bool USE_FP8_KV, int N_SPLITS = kGqaVerifyMaxSplits>
inline void launch_gqa_d128_verify_split(
    const __nv_bfloat16* Q,
    const void* K_cache, const float* K_sc,
    const void* V_cache, const float* V_sc,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* out,
    int T, int pos_offset, int n_q, int n_kv, int cap, int window_size, bool is_ring,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || n_q <= 0 || n_kv <= 0 || (n_q % n_kv) != 0) return;
    const int gqa      = n_q / n_kv;
    const int total_q  = T * gqa;
    const int q_groups = (total_q + 15) / 16;
    const int block_w  = min(16, total_q);
    gqa_d128_verify_split_kernel<USE_FP8_KV, N_SPLITS>
        <<<dim3(N_SPLITS, n_kv, q_groups), block_w * 32, 0, stream>>>(
            Q, K_cache, K_sc, V_cache, V_sc, part_m, part_l, part_o,
            T, pos_offset, n_q, n_kv, cap, window_size, is_ring);
    gqa_d128_verify_reduce_kernel<N_SPLITS><<<dim3(n_q, T), 128, 0, stream>>>(
        part_m, part_l, part_o, out, T, pos_offset, n_q, window_size);
}

} // namespace optc::shared_gqa_d128
