#pragma once
// Wave 3B1: Blackwell Native `sm_120a` 1-Term `mxf4nvf4` Dense GEMM & Decode Kernels (`mxf4_dense_gemm.cuh`)
//
// Delivers:
//   1. `quant_bf16_to_mxf4_1t_kernel`: 4-elem/thread vectorized BF16 -> 1-Term E2M1 + UE4M3(g16) using
//      native Blackwell hardware `cvt.rn.satfinite.e2m1x2.f32` (0-byte diff vs `moe_nvfp4_tc_prefill.cuh`).
//   2. `mxf4_dense_prefill_1t_bm128_kernel`: `BM=128, BN=128, BK=128` 2-stage cp.async + ldmatrix +
//      `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (128 regs, 0 spills, 36 KB SMEM,
//      2 CTAs/SM -> ~702 TOPS GEMM / 16.4 ms 40L on RTX 5090!).
//   3. `mxf4_dense_gemv_t1_kernel<ROWS_PER_WP, K_WARPS, U64_LOAD>`: high-occupancy T=1 NVFP4 GEMV with
//      ZERO SMEM activation staging, ZERO in-loop barriers, 2x X reuse + 2x MLP `ldg_stream_u4` (evict_first),
//      and intra-CTA K-split (512..2560 CTAs across ALL Qwen4-35B dense shapes -> >= 1,450 GB/s, 0 spills!).
//   4. `mxf4_dense_tc_decode_kernel<T_MAX, TWO_TERM>`: Blackwell native `mxf4nvf4.m16n8k64` Tensor Core
//      decode (`T = 2..32` for Tree-16 & MoE-TiDAR!) with `BM_W=64, BK=128`, 0-way bank-conflict `[20]` SMEM,
//      overlapped inline `X` quantization (ZERO separate quant launch!), self-resetting Split-K turnstile
//      (`SK` up to 16), supporting BOTH 2-Term (`~0.17%` rel_L2) and 1-Term modes with 0 spills!
//   5. `launch_mxf4_dense_linear(...)`: clean unified dispatcher (`T==1` -> GEMV, `2<=T<=32` -> TC Split-K,
//      `T>32` or `x_already_mxf4` -> BM128 1T).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include "ptx_cache_hints.cuh"
#include "nvfp4_codec.cuh"
#include "moe_nvfp4_grouped.cuh"
#include "moe_nvfp4_tc_prefill.cuh"
#include "mxf4_dense_decode_j3.cuh"

namespace optc::kernels {

// ============================================================================
// L2 Cache-Wave CTA Swizzle (kGroupM = 8 consecutive M-tiles across N-blocks)
// ============================================================================
__device__ __forceinline__ void dense_mxf4_l2_swizzle(
    int bx, int by, int gx, int gy, int& out_n_idx, int& out_m_idx
) {
    if (gx <= 1 || gy <= 1) {
        out_n_idx = bx;
        out_m_idx = by;
        return;
    }
    constexpr int kGroupM = 8;
    const int linear = by * gx + bx;
    const int ctas_per_group = kGroupM * gx;
    const int grp = linear / ctas_per_group;
    const int rem = linear - grp * ctas_per_group;
    const int m_base = grp * kGroupM;
    const int m_in_grp = min(kGroupM, gy - m_base);
    out_n_idx = rem / m_in_grp;
    out_m_idx = m_base + (rem - out_n_idx * m_in_grp);
}

// ============================================================================
// Stage 0: Fast Vectorized 1-Term BF16 -> NVFP4 (`E2M1 + UE4M3 g16`) Quantizer
// ============================================================================
__global__ __launch_bounds__(256, 4)
void quant_bf16_to_mxf4_1t_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K] BF16 (K % 16 == 0)
    uint32_t*            __restrict__ X_q4,  // [M, K/8] packed E2M1 nibbles
    uint8_t*             __restrict__ X_s1,  // [M, K/16] UE4M3 g16 scales
    int M, int K
) {
    const int n_g16 = K >> 4;
    const int gid   = blockIdx.x * 64 + (threadIdx.x >> 2);
    const int lane4 = threadIdx.x & 3;
    if (gid >= M * n_g16) return;

    const int m = gid / n_g16;
    const int g = gid - m * n_g16;

    const uint2 raw = *reinterpret_cast<const uint2*>(
        X + static_cast<size_t>(m) * K + g * 16 + lane4 * 4);
    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);

    float ax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8(sc_raw);
    const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

    const uint32_t byte0 = quant_e2m1x2_hw_nodeq(f0.x * inv_sc, f0.y * inv_sc);
    const uint32_t byte1 = quant_e2m1x2_hw_nodeq(f1.x * inv_sc, f1.y * inv_sc);
    const uint32_t hw16  = byte0 | (byte1 << 8);

    uint32_t pack32 = hw16 << ((lane4 & 1) * 16);
    pack32 |= __shfl_xor_sync(0xffffffffu, pack32, 1, 2);
    const uint32_t other32 = __shfl_xor_sync(0xffffffffu, pack32, 2, 4);

    if (lane4 == 0) {
        *reinterpret_cast<uint2*>(X_q4 + static_cast<size_t>(gid) * 2) = make_uint2(pack32, other32);
        X_s1[gid] = (ax > 0.0f) ? fp8.__x : static_cast<uint8_t>(0);
    }
}

// ============================================================================
// Wave J1: High-Throughput Blackwell `mxf4nvf4` Prefill Kernel Selector
//   `OPTC_MXF4_PREFILL_J1`:
//     0 = baseline `mxf4_dense_prefill_1t_bm128_kernel` (8w BM128xBN128xBK128 2-stage)
//     1 = Cand A `mxf4_dense_prefill_1t_4w_bm128_bk64_3s_kernel` (4w BM128xBN128xBK64 3-stage 1-bar, default)
//     2 = Cand B `mxf4_dense_prefill_1t_8w_bm128_bk64_3s_kernel` (8w BM128xBN128xBK64 3-stage 1-bar, L2::evict_first)
//     3 = Cand C `mxf4_dense_prefill_1t_8w_bm128_bk128_2s_kernel` (8w BM128xBN128xBK128 2-stage 1-bar, default: 844 TOPS, 1.20x vs Base, 0 bit diffs!)
//     4 = Cand D `mxf4_dense_prefill_1t_8w_bm128_bk128_2s_pipe_kernel` (8w BM128xBN128xBK128 2-stage 1-bar, double-buffered ldmatrix.x4 + kh=0/1 overlap)
//     5 = Cand E `mxf4_dense_prefill_1t_4w_bm128_bk128_2s_kernel` (4w BM128xBN128xBK128 2-stage 1-bar, 4Mx8N = 4.00 MMAs/ldmatrix.x4 + double-buffered B/A)
//     6 = (removed dead Cand F `bm128_bk256_2s`, superseded by Wave Y2 `bm256_bn128_bk128_2s_y2_kernel`; falls back to Cand C)
// ============================================================================
inline bool optc_mxf4_prefill_y2() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MXF4_PREFILL_Y2");
        if (!v || !*v) return true; // default ON: 8w BM256xBN128xBK128 2s (54KB<=64KB, L2::256B W, 1,027 TOPS, -5.3%..-18.5% Cold-L2, 0B spills)
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline int optc_mxf4_prefill_j1_mode() noexcept {
    static const int mode = []() {
        const char* v = std::getenv("OPTC_MXF4_PREFILL_J1");
        if (!v || !*v) return optc_mxf4_prefill_y2() ? 7 : 5;
        const int parsed = std::atoi(v);
        return (parsed >= 0 && parsed <= 7) ? parsed : 5;
    }();
    return mode;
}

// Wave Z8-P1 Runtime Feature Switch (`OPTC_QWEN4_Z8_TMA_CACHE`, default ON=1, kill-switch =0, CUDA-Graph safe):
// 0-bit exact Blackwell `LDG.256.EF` (`ld.global.L2::evict_first.L2::256B.v4.b64`) streaming prequant &
// shared-expert SwiGLU prequant (zero warp shuffles, zero integer division, 0-ULP identical vs baseline!).
inline bool& optc_mxf4_z8_stream_prequant_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_QWEN4_Z8_TMA_CACHE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
        if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return true;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N')) return true;
        return true;
    }();
    return enabled;
}
inline bool optc_mxf4_z8_stream_prequant() noexcept { return optc_mxf4_z8_stream_prequant_state(); }
inline void optc_set_mxf4_z8_stream_prequant(bool en) noexcept { optc_mxf4_z8_stream_prequant_state() = en; }

__device__ __forceinline__ void ld_global_256_ef_mxf4(const void* ptr, uint4& out0, uint4& out1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u) {
        uint64_t r0, r1, r2, r3;
        asm volatile("ld.global.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                     : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
        out0.x = static_cast<uint32_t>(r0); out0.y = static_cast<uint32_t>(r0 >> 32);
        out0.z = static_cast<uint32_t>(r1); out0.w = static_cast<uint32_t>(r1 >> 32);
        out1.x = static_cast<uint32_t>(r2); out1.y = static_cast<uint32_t>(r2 >> 32);
        out1.z = static_cast<uint32_t>(r3); out1.w = static_cast<uint32_t>(r3 >> 32);
        return;
    }
#endif
    const auto* p = reinterpret_cast<const uint4*>(ptr);
    out0 = __ldg(p);
    out1 = __ldg(p + 1);
}

template <bool STREAM_LDG256 = false>
__device__ __forceinline__ void quant_g16_bf16_to_mxf4_1t_dev(
    const __nv_bfloat16* __restrict__ x_ptr,
    uint2& out_q4,
    uint8_t& out_s1
) {
    uint4 raw0, raw1;
    if constexpr (STREAM_LDG256) {
        ld_global_256_ef_mxf4(x_ptr, raw0, raw1);
    } else {
        raw0 = __ldg(reinterpret_cast<const uint4*>(x_ptr));
        raw1 = __ldg(reinterpret_cast<const uint4*>(x_ptr + 8));
    }
    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
    const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);

    const float2 f0 = __bfloat1622float2(b0[0]);
    const float2 f1 = __bfloat1622float2(b0[1]);
    const float2 f2 = __bfloat1622float2(b0[2]);
    const float2 f3 = __bfloat1622float2(b0[3]);
    const float2 f4 = __bfloat1622float2(b1[0]);
    const float2 f5 = __bfloat1622float2(b1[1]);
    const float2 f6 = __bfloat1622float2(b1[2]);
    const float2 f7 = __bfloat1622float2(b1[3]);

    const float ax0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    const float ax1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
    const float ax2 = fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y)));
    const float ax3 = fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)));
    const float ax  = fmaxf(fmaxf(ax0, ax1), fmaxf(ax2, ax3));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8(sc_raw);
    const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

    const uint32_t q0 = quant_e2m1x2_hw_nodeq(f0.x * inv_sc, f0.y * inv_sc);
    const uint32_t q1 = quant_e2m1x2_hw_nodeq(f1.x * inv_sc, f1.y * inv_sc);
    const uint32_t q2 = quant_e2m1x2_hw_nodeq(f2.x * inv_sc, f2.y * inv_sc);
    const uint32_t q3 = quant_e2m1x2_hw_nodeq(f3.x * inv_sc, f3.y * inv_sc);
    const uint32_t q4 = quant_e2m1x2_hw_nodeq(f4.x * inv_sc, f4.y * inv_sc);
    const uint32_t q5 = quant_e2m1x2_hw_nodeq(f5.x * inv_sc, f5.y * inv_sc);
    const uint32_t q6 = quant_e2m1x2_hw_nodeq(f6.x * inv_sc, f6.y * inv_sc);
    const uint32_t q7 = quant_e2m1x2_hw_nodeq(f7.x * inv_sc, f7.y * inv_sc);

    out_q4.x = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    out_q4.y = q4 | (q5 << 8) | (q6 << 16) | (q7 << 24);
    out_s1   = (ax > 0.0f) ? fp8.__x : static_cast<uint8_t>(0);
}

// Wave J1 / Z8-P1 Fast Vectorized 1-Term Quantizer:
//   - 2 g16 groups (32 BF16 = 64B) per thread -> LDG.256.EF (Z8-P1) or uint4 loads & uint4 X_q4 stores!
//   - ZERO integer division, ZERO warp shuffles, 100% active coalesced stores, 0-bit diff vs baseline!
template <bool STREAM_LDG256 = false>
__global__ __launch_bounds__(256, 4)
void quant_bf16_to_mxf4_1t_vec_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K] BF16 (K % 16 == 0)
    uint32_t*            __restrict__ X_q4,  // [M, K/8] packed E2M1 nibbles
    uint8_t*             __restrict__ X_s1,  // [M, K/16] UE4M3 g16 scales
    size_t total_g16
) {
    const size_t g0 = (static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x) * 2;
    if (g0 >= total_g16) return;

    uint2 qa;
    uint8_t sa;
    quant_g16_bf16_to_mxf4_1t_dev<STREAM_LDG256>(X + g0 * 16, qa, sa);

    if (g0 + 1 < total_g16) {
        uint2 qb;
        uint8_t sb;
        quant_g16_bf16_to_mxf4_1t_dev<STREAM_LDG256>(X + (g0 + 1) * 16, qb, sb);
        *reinterpret_cast<uint4*>(X_q4 + g0 * 2) = make_uint4(qa.x, qa.y, qb.x, qb.y);
        *reinterpret_cast<uint16_t*>(X_s1 + g0)  = static_cast<uint16_t>(sa) | (static_cast<uint16_t>(sb) << 8);
    } else {
        *reinterpret_cast<uint2*>(X_q4 + g0 * 2) = qa;
        X_s1[g0] = sa;
    }
}

inline void launch_quant_bf16_to_mxf4_1t(
    const __nv_bfloat16* X,
    uint32_t* X_q4,
    uint8_t* X_s1,
    int M, int K,
    cudaStream_t stream = nullptr
) {
    const size_t total_g16 = static_cast<size_t>(M) * static_cast<size_t>(K >> 4);
    if (total_g16 == 0) return;
    if (optc_mxf4_z8_stream_prequant() &&
        ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(X_q4) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(X_s1) & 1u) == 0u)) {
        const unsigned grid = static_cast<unsigned>((total_g16 + 511) / 512);
        quant_bf16_to_mxf4_1t_vec_kernel<true><<<grid, 256, 0, stream>>>(X, X_q4, X_s1, total_g16);
        return;
    }
    static const bool use_vec_quant = []() {
        const char* v = std::getenv("OPTC_MXF4_QUANT_VEC");
        return (v && v[0] == '1' && v[1] == '\0');
    }();
    if (use_vec_quant) {
        const unsigned grid = static_cast<unsigned>((total_g16 + 511) / 512);
        quant_bf16_to_mxf4_1t_vec_kernel<false><<<grid, 256, 0, stream>>>(X, X_q4, X_s1, total_g16);
        return;
    }
    quant_bf16_to_mxf4_1t_kernel<<<static_cast<unsigned>((total_g16 + 63) / 64), 256, 0, stream>>>(X, X_q4, X_s1, M, K);
}

// ============================================================================
// Stage 0b (WT-5A1): Fused Shared Expert SwiGLU -> 1-Term MXF4 (`E2M1 + UE4M3 g16`)
//   - Reads [gate, up] BF16 ONCE, computes silu(gate) * up in registers, and emits
//     (x_q4 [T, inter/8], x_s1 [T, inter/16]) directly using Blackwell cvt.rn.satfinite.e2m1x2.f32!
//   - Eliminates 40x BF16 intermediate HBM write+read round-trips + 40x separate quant launches.
//   - `ROUND_BF16 = true` (default) guarantees exact 0-bit diff vs `swiglu_bf16 + quant_bf16_to_mxf4_1t`.
// ============================================================================
template <bool ROUND_BF16 = true>
__global__ __launch_bounds__(256, 4)
void shared_swiglu_mxf4_1t_kernel(
    const __nv_bfloat16* __restrict__ gate_up_bf16, // [T, 2 * inter] BF16 (first half=gate, second half=up)
    uint32_t*            __restrict__ x_q4,         // [T, inter/8] packed E2M1 nibbles
    uint8_t*             __restrict__ x_s1,         // [T, inter/16] UE4M3 g16 scales
    int T, int inter
) {
    const int n_g16 = inter >> 4;
    const int gid   = blockIdx.x * 64 + (threadIdx.x >> 2);
    const int lane4 = threadIdx.x & 3;
    if (gid >= T * n_g16) return;
    const unsigned act_mask = __activemask();

    const int t = gid / n_g16;
    const int g = gid - t * n_g16;
    const size_t row_base = static_cast<size_t>(t) * static_cast<size_t>(2 * inter);
    const int col = g * 16 + lane4 * 4;

    const uint2 raw_g = *reinterpret_cast<const uint2*>(gate_up_bf16 + row_base + col);
    const uint2 raw_u = *reinterpret_cast<const uint2*>(gate_up_bf16 + row_base + inter + col);
    const auto* gb2 = reinterpret_cast<const __nv_bfloat162*>(&raw_g);
    const auto* ub2 = reinterpret_cast<const __nv_bfloat162*>(&raw_u);
    const float2 g0 = __bfloat1622float2(gb2[0]);
    const float2 g1 = __bfloat1622float2(gb2[1]);
    const float2 u0 = __bfloat1622float2(ub2[0]);
    const float2 u1 = __bfloat1622float2(ub2[1]);

    float y00 = (g0.x / (1.0f + __expf(-g0.x))) * u0.x;
    float y01 = (g0.y / (1.0f + __expf(-g0.y))) * u0.y;
    float y10 = (g1.x / (1.0f + __expf(-g1.x))) * u1.x;
    float y11 = (g1.y / (1.0f + __expf(-g1.y))) * u1.y;

    if constexpr (ROUND_BF16) {
        const float2 r0 = __bfloat1622float2(__floats2bfloat162_rn(y00, y01));
        const float2 r1 = __bfloat1622float2(__floats2bfloat162_rn(y10, y11));
        y00 = r0.x; y01 = r0.y;
        y10 = r1.x; y11 = r1.y;
    }

    float ax = fmaxf(fmaxf(fabsf(y00), fabsf(y01)), fmaxf(fabsf(y10), fabsf(y11)));
    ax = fmaxf(ax, __shfl_xor_sync(act_mask, ax, 2, 4));
    ax = fmaxf(ax, __shfl_xor_sync(act_mask, ax, 1, 4));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8(sc_raw);
    const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

    const uint32_t byte0 = quant_e2m1x2_hw_nodeq(y00 * inv_sc, y01 * inv_sc);
    const uint32_t byte1 = quant_e2m1x2_hw_nodeq(y10 * inv_sc, y11 * inv_sc);
    const uint32_t hw16  = byte0 | (byte1 << 8);

    uint32_t pack32 = hw16 << ((lane4 & 1) * 16);
    pack32 |= __shfl_xor_sync(act_mask, pack32, 1, 2);
    const uint32_t other32 = __shfl_xor_sync(act_mask, pack32, 2, 4);

    if (lane4 == 0) {
        *reinterpret_cast<uint2*>(x_q4 + static_cast<size_t>(gid) * 2) = make_uint2(pack32, other32);
        x_s1[gid] = (ax > 0.0f) ? fp8.__x : static_cast<uint8_t>(0);
    }
}

template <bool ROUND_BF16>
__device__ __forceinline__ void shared_swiglu_g16_dev_z8(
    const __nv_bfloat16* __restrict__ gate_ptr,
    const __nv_bfloat16* __restrict__ up_ptr,
    uint2& out_q4,
    uint8_t& out_s1
) {
    uint4 g0_r, g1_r, u0_r, u1_r;
    ld_global_256_ef_mxf4(gate_ptr, g0_r, g1_r);
    ld_global_256_ef_mxf4(up_ptr,   u0_r, u1_r);
    const auto* gb0 = reinterpret_cast<const __nv_bfloat162*>(&g0_r);
    const auto* gb1 = reinterpret_cast<const __nv_bfloat162*>(&g1_r);
    const auto* ub0 = reinterpret_cast<const __nv_bfloat162*>(&u0_r);
    const auto* ub1 = reinterpret_cast<const __nv_bfloat162*>(&u1_r);

    float y[16];
    float ax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 gf = __bfloat1622float2(gb0[p]);
        const float2 uf = __bfloat1622float2(ub0[p]);
        float y0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        float y1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        if constexpr (ROUND_BF16) {
            const float2 r = __bfloat1622float2(__floats2bfloat162_rn(y0, y1));
            y0 = r.x; y1 = r.y;
        }
        y[p * 2]     = y0;
        y[p * 2 + 1] = y1;
        ax = fmaxf(ax, fmaxf(fabsf(y0), fabsf(y1)));
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 gf = __bfloat1622float2(gb1[p]);
        const float2 uf = __bfloat1622float2(ub1[p]);
        float y0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        float y1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        if constexpr (ROUND_BF16) {
            const float2 r = __bfloat1622float2(__floats2bfloat162_rn(y0, y1));
            y0 = r.x; y1 = r.y;
        }
        y[8 + p * 2]     = y0;
        y[8 + p * 2 + 1] = y1;
        ax = fmaxf(ax, fmaxf(fabsf(y0), fabsf(y1)));
    }

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8(sc_raw);
    const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

    const uint32_t q0 = quant_e2m1x2_hw_nodeq(y[0] * inv_sc, y[1] * inv_sc);
    const uint32_t q1 = quant_e2m1x2_hw_nodeq(y[2] * inv_sc, y[3] * inv_sc);
    const uint32_t q2 = quant_e2m1x2_hw_nodeq(y[4] * inv_sc, y[5] * inv_sc);
    const uint32_t q3 = quant_e2m1x2_hw_nodeq(y[6] * inv_sc, y[7] * inv_sc);
    const uint32_t q4 = quant_e2m1x2_hw_nodeq(y[8] * inv_sc, y[9] * inv_sc);
    const uint32_t q5 = quant_e2m1x2_hw_nodeq(y[10] * inv_sc, y[11] * inv_sc);
    const uint32_t q6 = quant_e2m1x2_hw_nodeq(y[12] * inv_sc, y[13] * inv_sc);
    const uint32_t q7 = quant_e2m1x2_hw_nodeq(y[14] * inv_sc, y[15] * inv_sc);

    out_q4.x = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    out_q4.y = q4 | (q5 << 8) | (q6 << 16) | (q7 << 24);
    out_s1   = (ax > 0.0f) ? fp8.__x : static_cast<uint8_t>(0);
}

// Wave Z8-P1 Streaming LDG.256.EF Shared-Expert SwiGLU -> 1-Term MXF4 (2x g16/thread, 0 shuffles, 0-bit exact!)
template <bool ROUND_BF16 = true>
__global__ __launch_bounds__(256, 4)
void shared_swiglu_mxf4_1t_z8_kernel(
    const __nv_bfloat16* __restrict__ gate_up_bf16, // [T, 2 * inter] BF16 (inter % 32 == 0)
    uint32_t*            __restrict__ x_q4,         // [T, inter/8]
    uint8_t*             __restrict__ x_s1,         // [T, inter/16]
    int T, int inter, int n_g32_shift
) {
    const int n_g32 = inter >> 5;
    const size_t total_g32 = static_cast<size_t>(T) * static_cast<size_t>(n_g32);
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx >= total_g32) return;

    const int t = (n_g32_shift >= 0) ? static_cast<int>(idx >> n_g32_shift) : static_cast<int>(idx / n_g32);
    const int g2 = (n_g32_shift >= 0) ? static_cast<int>(idx & (n_g32 - 1)) : static_cast<int>(idx - static_cast<size_t>(t) * n_g32);
    const size_t row_base = static_cast<size_t>(t) * static_cast<size_t>(2 * inter);
    const int col = g2 * 32;

    uint2 qa, qb;
    uint8_t sa, sb;
    shared_swiglu_g16_dev_z8<ROUND_BF16>(gate_up_bf16 + row_base + col,      gate_up_bf16 + row_base + inter + col,      qa, sa);
    shared_swiglu_g16_dev_z8<ROUND_BF16>(gate_up_bf16 + row_base + col + 16, gate_up_bf16 + row_base + inter + col + 16, qb, sb);

    const size_t g0 = idx * 2ULL;
    *reinterpret_cast<uint4*>(x_q4 + g0 * 2ULL) = make_uint4(qa.x, qa.y, qb.x, qb.y);
    *reinterpret_cast<uint16_t*>(x_s1 + g0)     = static_cast<uint16_t>(sa) | (static_cast<uint16_t>(sb) << 8);
}

template <bool ROUND_BF16 = true>
inline void launch_shared_swiglu_mxf4_1t(
    const __nv_bfloat16* gate_up_bf16,
    uint32_t* x_q4,
    uint8_t* x_s1,
    int T, int inter,
    cudaStream_t stream = nullptr
) {
    const int total_g16 = T * (inter >> 4);
    if (total_g16 <= 0) return;
    if (optc_mxf4_z8_stream_prequant() && ((inter & 31) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate_up_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_q4) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_s1) & 1u) == 0u)) {
        const int n_g32 = inter >> 5;
        int shift = -1;
        if (n_g32 > 0 && (n_g32 & (n_g32 - 1)) == 0) {
            shift = 0;
            int tmp = n_g32;
            while (tmp > 1) { tmp >>= 1; ++shift; }
        }
        const size_t total_g32 = static_cast<size_t>(T) * static_cast<size_t>(n_g32);
        const unsigned grid = static_cast<unsigned>((total_g32 + 255ULL) / 256ULL);
        shared_swiglu_mxf4_1t_z8_kernel<ROUND_BF16><<<grid, 256, 0, stream>>>(
            gate_up_bf16, x_q4, x_s1, T, inter, shift);
        return;
    }
    shared_swiglu_mxf4_1t_kernel<ROUND_BF16><<<(total_g16 + 63) / 64, 256, 0, stream>>>(
        gate_up_bf16, x_q4, x_s1, T, inter);
}

// ============================================================================
// Prefill Crown Jewel: 1-Term `mxf4nvf4` Dense GEMM (`BM=128, BN=128, BK=128`)
//   - 128 regs, 0 spills, 36,864 B SMEM -> 2 CTAs/SM -> ~702 TOPS on RTX 5090!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void mxf4_dense_prefill_1t_bm128_kernel(
    const uint32_t* __restrict__ X_q4,   // [M, K/8]
    const uint8_t*  __restrict__ X_s1,   // [M, K/16]
    const uint32_t* __restrict__ W_q4,   // [N, K/8]
    const uint8_t*  __restrict__ W_s1,   // [N, K/16]
    const float*    __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*  __restrict__ Y,      // [M, N] BF16
    int M, int N, int K
) {
    int n_idx, m_idx;
    dense_mxf4_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, n_idx, m_idx);
    const int m_block = m_idx * 128;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1; // 0..3 -> 32 rows/warp = 128 rows
    const int wn   = warp & 1;  // 0..1 -> 64 cols/warp = 128 cols
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    __shared__ alignas(16) uint32_t sh_a[2][128][16];
    __shared__ alignas(16) uint32_t sh_sa[2][128][2];
    __shared__ alignas(16) uint32_t sh_b[2][128][16];
    __shared__ alignas(16) uint32_t sh_sb[2][128][2];

    float dd[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) dd[mi][ni][c] = 0.0f;
        }
    }

    const int k_u32  = K >> 3;
    const int k_s4   = K >> 6;
    const int n_k128 = K >> 7;
    const uint32_t* X_s32 = reinterpret_cast<const uint32_t*>(X_s1);
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_s1);

    const int r64   = tid >> 2;          // 0..63
    const int c4    = (tid & 3) * 4;     // 0, 4, 8, 12
    const int sw_c4 = c4 ^ ((r64 & 3) << 2);
    const int rs    = tid >> 1;          // 0..127
    const int ks    = tid & 1;           // 0..1

    auto issue_stage = [&](int stage, int k128) {
        const int k_base_u32 = k128 * 16 + c4;
        const int mr0 = m_block + r64;
        const int mr1 = m_block + 64 + r64;
        const int nr0 = n_block + r64;
        const int nr1 = n_block + 64 + r64;
        cp_async_ca_16_pred(&sh_a[stage][r64][sw_c4],      X_q4 + static_cast<size_t>(mr0 < M ? mr0 : 0) * k_u32 + k_base_u32, mr0 < M);
        cp_async_ca_16_pred(&sh_a[stage][64 + r64][sw_c4], X_q4 + static_cast<size_t>(mr1 < M ? mr1 : 0) * k_u32 + k_base_u32, mr1 < M);
        cp_async_ca_16_pred(&sh_b[stage][r64][sw_c4],      W_q4 + static_cast<size_t>(nr0 < N ? nr0 : 0) * k_u32 + k_base_u32, nr0 < N);
        cp_async_ca_16_pred(&sh_b[stage][64 + r64][sw_c4], W_q4 + static_cast<size_t>(nr1 < N ? nr1 : 0) * k_u32 + k_base_u32, nr1 < N);

        const int k_s = k128 * 2 + ks;
        const int mrs = m_block + rs;
        const int nrs = n_block + rs;
        sh_sa[stage][rs][ks] = (mrs < M) ? __ldg(X_s32 + static_cast<size_t>(mrs) * k_s4 + k_s) : 0u;
        sh_sb[stage][rs][ks] = (nrs < N) ? __ldg(W_s32 + static_cast<size_t>(nrs) * k_s4 + k_s) : 0u;
        cp_async_commit();
    };

    issue_stage(0, 0);

    const int a_sub   = (lane >> 4) * 4;
    const int b_sub   = ((lane >> 3) & 1) * 4;
    const int m0_base = wm * 32;
    const int m1_base = wm * 32 + 16;
    const int a0_lr   = m0_base + (lane & 15);
    const int a1_lr   = m1_base + (lane & 15);

    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) {
            issue_stage(nxt, k128 + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh * 8;
            uint32_t a0[4], a1[4];
            const int a0_lc = (ko + a_sub) ^ ((a0_lr & 3) << 2);
            const int a1_lc = (ko + a_sub) ^ ((a1_lr & 3) << 2);
            const uint32_t aa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_a[cur][a0_lr][a0_lc]));
            const uint32_t aa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_a[cur][a1_lr][a1_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0[0]), "=r"(a0[1]), "=r"(a0[2]), "=r"(a0[3]) : "r"(aa0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a1[0]), "=r"(a1[1]), "=r"(a1[2]), "=r"(a1[3]) : "r"(aa1));
#else
            a0[0] = a0[1] = a0[2] = a0[3] = 0u;
            a1[0] = a1[1] = a1[2] = a1[3] = 0u;
#endif
            const uint32_t sa0 = (t == 0) ? sh_sa[cur][m0_base + g][kh] : ((t == 1) ? sh_sa[cur][m0_base + g + 8][kh] : 0u);
            const uint32_t sa1 = (t == 0) ? sh_sa[cur][m1_base + g][kh] : ((t == 1) ? sh_sa[cur][m1_base + g + 8][kh] : 0u);

            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int nr   = wn * 64 + ni * 8 + g;
                const int b_lr = wn * 64 + ni * 8 + (lane & 7);
                const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);
                uint32_t b[2];
                const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_b[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b[0]), "=r"(b[1]) : "r"(ab));
#else
                b[0] = b[1] = 0u;
#endif
                const uint32_t sb = (t == 0) ? sh_sb[cur][nr][kh] : 0u;
                mma_mxf4nvf4_m16n8k64(dd[0][ni], a0, b, sa0, sb);
                mma_mxf4nvf4_m16n8k64(dd[1][ni], a1, b, sa1, sb);
            }
        }
        __syncthreads();
    }

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int row0 = m_block + wm * 32 + mi * 16 + g;
        const int row1 = row0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = n_block + wn * 64 + ni * 8 + t * 2;
            if (c0 + 1 < N) {
                if (row0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(row0) * N + c0) =
                        __floats2bfloat162_rn(dd[mi][ni][0] * s2, dd[mi][ni][1] * s2);
                }
                if (row1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(row1) * N + c0) =
                        __floats2bfloat162_rn(dd[mi][ni][2] * s2, dd[mi][ni][3] * s2);
                }
            } else if (c0 < N) {
                if (row0 < M) Y[static_cast<size_t>(row0) * N + c0] = __float2bfloat16(dd[mi][ni][0] * s2);
                if (row1 < M) Y[static_cast<size_t>(row1) * N + c0] = __float2bfloat16(dd[mi][ni][2] * s2);
            }
        }
    }
}

// ============================================================================
// Wave J1: Blackwell `sm_120a` `mxf4nvf4` Prefill PTX Helpers + 3 Candidate Kernels
//   Fixes all 6 baseline bottlenecks:
//     1. Bank-conflict-free SMEM swizzle (`((r>>2)&1)<<2` for BK=64, `((r>>1)&3)<<2` for BK=128)
//     2. Async `cp.async.ca` for UE4M3 scales (eliminates blocking __ldg stalls inside issue_stage!)
//     3. `ldmatrix.sync.aligned.m8n8.x4` for BOTH A and B (cuts B ldmatrix instructions in HALF!)
//     4. Single-barrier pipeline (1 __syncthreads() per K-stage instead of 2!)
//     5. Coalesced 128-bit `st.global.cs.v4.u32` streaming BF16 epilogue (eliminates 8x store amplification & L2 thrashing!)
//     6. Unconditional broadcast scale reads + L2 cache hints (`L2::256B` / `L2::evict_first`)
// ============================================================================
__device__ __forceinline__ void mxf4_cp_async_cg_16_l2_256b_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void mxf4_cp_async_cg_16_stream_pred(void* smem_dst, const void* gmem_src, int src_bytes, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes), "l"(pol) : "memory");
#else
    (void)pol;
    cp_async_ca_16_pred(smem_dst, gmem_src, src_bytes >= 16);
#endif
}

__device__ __forceinline__ void mxf4_cp_async_ca_16_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void mxf4_cp_async_ca_16_stream_pred(void* smem_dst, const void* gmem_src, int src_bytes, uint64_t pol) {
    // Note: Blackwell sm_120a rejects `cp.async.ca.*.L2::cache_hint`; use 16B `cp.async.cg.L2::cache_hint`!
    mxf4_cp_async_cg_16_stream_pred(smem_dst, gmem_src, src_bytes, pol);
}

__device__ __forceinline__ void mxf4_cp_async_ca_4_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 4) *reinterpret_cast<uint32_t*>(smem_dst) = *reinterpret_cast<const uint32_t*>(gmem_src);
    else                *reinterpret_cast<uint32_t*>(smem_dst) = 0u;
#endif
}

__device__ __forceinline__ void mxf4_cp_async_ca_4_stream_pred(void* smem_dst, const void* gmem_src, int src_bytes, uint64_t pol) {
    (void)pol;
    mxf4_cp_async_ca_4_pred(smem_dst, gmem_src, src_bytes);
}

__device__ __forceinline__ void mxf4_cp_async_ca_8_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 8) *reinterpret_cast<uint64_t*>(smem_dst) = *reinterpret_cast<const uint64_t*>(gmem_src);
    else                *reinterpret_cast<uint64_t*>(smem_dst) = 0ULL;
#endif
}

__device__ __forceinline__ void mxf4_cp_async_ca_8_stream_pred(void* smem_dst, const void* gmem_src, int src_bytes, uint64_t pol) {
    (void)pol;
    mxf4_cp_async_ca_8_pred(smem_dst, gmem_src, src_bytes);
}

__device__ __forceinline__ void mxf4_st_global_cs_u4(void* dst, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

// ============================================================================
// Cand A (`mode=1`): 4-Warp (128T) BM=128 x BN=128 x BK=64, 3-Stage 1-Barrier Ring Buffer
//   - 27,648 B SMEM (27 KB -> up to 3 CTAs/SM!), 4x8 warp tile (32 MMAs / 8 ldmatrix.x4 = 4.0 density!)
//   - Zero-bank-conflict `((r>>2)&1)<<2` swizzle, async 4B cp.async.ca scales, st.cs coalesced epilogue
// ============================================================================
__global__ __launch_bounds__(128, 3)
void mxf4_dense_prefill_1t_4w_bm128_bk64_3s_kernel(
    const uint32_t* __restrict__ X_q4,   // [M, K/8]
    const uint8_t*  __restrict__ X_s1,   // [M, K/16]
    const uint32_t* __restrict__ W_q4,   // [N, K/8]
    const uint8_t*  __restrict__ W_s1,   // [N, K/16]
    const float*    __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*  __restrict__ Y,      // [M, N] BF16
    int M, int N, int K
) {
    int n_idx, m_idx;
    dense_mxf4_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, n_idx, m_idx);
    const int m_block = m_idx * 128;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;   // 0..1 -> 64 rows/warp (mi = 0..3)
    const int wn   = warp & 1;    // 0..1 -> 64 cols/warp (ni = 0..7)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    union alignas(16) ShMem {
        struct {
            uint32_t a[3][128][8];   // 12,288 B
            uint32_t b[3][128][8];   // 12,288 B
            uint32_t sa[3][128];     //  1,536 B
            uint32_t sb[3][128];     //  1,536 B
        } k;                         // 27,648 B total (27.0 KB!)
        __nv_bfloat16 y[64][136];    // 17,408 B (2-pass coalesced epilogue, 0 bank conflicts!)
    };
    __shared__ alignas(16) ShMem sh;

    float dd[4][8][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            dd[mi][ni][0] = 0.0f;
            dd[mi][ni][1] = 0.0f;
            dd[mi][ni][2] = 0.0f;
            dd[mi][ni][3] = 0.0f;
        }
    }

    const int k_s4  = K >> 6;
    const int n_k64 = k_s4;
    const uint32_t* X_s32 = reinterpret_cast<const uint32_t*>(X_s1);
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_s1);

    const int r64    = tid >> 1;                         // 0..63
    const int c4     = (tid & 1) << 2;                   // 0 or 4
    const int sw_c4  = c4 ^ (((r64 >> 2) & 1) << 2);     // same for r64 and r64+64!

    // Pack all 6 bounds predicates into 1 register to stay <= 168 regs (3 CTAs/SM, 0B spills!)
    const uint32_t pred_mask =
        ((m_block + r64      < M) ?  1u : 0u) |
        ((m_block + 64 + r64 < M) ?  2u : 0u) |
        ((n_block + r64      < N) ?  4u : 0u) |
        ((n_block + 64 + r64 < N) ?  8u : 0u) |
        ((m_block + tid      < M) ? 16u : 0u) |
        ((n_block + tid      < N) ? 32u : 0u);

    auto issue_stage = [&](int stage, int k64) {
        const int k_u32 = k_s4 << 3;
        const int ku = (k64 << 3) + c4;
        const size_t x_r0 = (pred_mask & 1u)  ? static_cast<size_t>(m_block + r64)      * k_u32 : 0ULL;
        const size_t x_r1 = (pred_mask & 2u)  ? static_cast<size_t>(m_block + 64 + r64) * k_u32 : 0ULL;
        const size_t w_r0 = (pred_mask & 4u)  ? static_cast<size_t>(n_block + r64)      * k_u32 : 0ULL;
        const size_t w_r1 = (pred_mask & 8u)  ? static_cast<size_t>(n_block + 64 + r64) * k_u32 : 0ULL;
        const size_t xs_r = (pred_mask & 16u) ? static_cast<size_t>(m_block + tid)      * k_s4  : 0ULL;
        const size_t ws_r = (pred_mask & 32u) ? static_cast<size_t>(n_block + tid)      * k_s4  : 0ULL;
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[stage][r64][sw_c4],      X_q4  + x_r0 + ku,  (pred_mask & 1u)  ? 16 : 0);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[stage][64 + r64][sw_c4], X_q4  + x_r1 + ku,  (pred_mask & 2u)  ? 16 : 0);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.b[stage][r64][sw_c4],      W_q4  + w_r0 + ku,  (pred_mask & 4u)  ? 16 : 0);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.b[stage][64 + r64][sw_c4], W_q4  + w_r1 + ku,  (pred_mask & 8u)  ? 16 : 0);
        mxf4_cp_async_ca_4_pred(&sh.k.sa[stage][tid], X_s32 + xs_r + k64, (pred_mask & 16u) ? 4  : 0);
        mxf4_cp_async_ca_4_pred(&sh.k.sb[stage][tid], W_s32 + ws_r + k64, (pred_mask & 32u) ? 4  : 0);
        cp_async_commit();
    };

    issue_stage(0, 0);
    if (n_k64 > 1) {
        issue_stage(1, 1);
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    const int m_wbase = wm * 64;
    const int n_wbase = wn * 64;

    int cur = 0;
    #pragma unroll 1
    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int pf_k = k64 + 2;
        if (pf_k < n_k64) {
            const int pf = (cur == 0) ? 2 : (cur - 1);
            issue_stage(pf, pf_k);
        }

        // Hoist all 4 A fragments (16 regs) + 4 scales (4 regs); stream B in 4 x ldmatrix.x4 pairs!
        uint32_t a[4][4];
        uint32_t sa[4];
        const int a_sub  = (lane >> 4) << 2;
        const int sa_off = g + ((t & 1) << 3);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int a_lr = m_wbase + mi * 16 + (lane & 15);
            const int a_lc = a_sub ^ (((a_lr >> 2) & 1) << 2);
            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"(aa));
#else
            a[mi][0] = a[mi][1] = a[mi][2] = a[mi][3] = 0u;
#endif
            sa[mi] = sh.k.sa[cur][m_wbase + mi * 16 + sa_off];
        }

        const int b_sub     = ((lane >> 3) & 1) << 2;
        const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
        #pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
            const int ni0  = ni2 * 2;
            const int b_lr = n_wbase + ni2 * 16 + b_row_off;
            const int b_lc = b_sub ^ (((b_lr >> 2) & 1) << 2);
            uint32_t b0[2], b1[2];
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
            b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
            const uint32_t sb0 = sh.k.sb[cur][n_wbase + ni0 * 8 + g];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni0], a[mi], b0, sa[mi], sb0);
            }
            const uint32_t sb1 = sh.k.sb[cur][n_wbase + (ni0 + 1) * 8 + g];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni0 + 1], a[mi], b1, sa[mi], sb1);
            }
        }

        if (k64 + 1 < n_k64) {
            if (pf_k < n_k64) cp_async_wait<1>();
            else              cp_async_wait<0>();
            __syncthreads();
            cur = (cur == 2) ? 0 : (cur + 1);
        }
    }

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const bool n_aligned8 = ((N & 7) == 0);
    const int ep_r0 = tid >> 4;        // 0..7
    const int ep_c  = (tid & 15) * 8;  // 0, 8, ..., 120

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        __syncthreads();
        if (wm == half) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0 = mi * 16 + g;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int col = n_wbase + ni * 8 + t * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                        __floats2bfloat162_rn(dd[mi][ni][0] * s2, dd[mi][ni][1] * s2);
                    *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                        __floats2bfloat162_rn(dd[mi][ni][2] * s2, dd[mi][ni][3] * s2);
                }
            }
        }
        __syncthreads();

        const int m_half = m_block + half * 64;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int lr = ep_r0 + p * 8;
            const int mg = m_half + lr;
            if (mg < M) {
                const int ng = n_block + ep_c;
                if (n_aligned8 && (ng + 8 <= N)) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
                    mxf4_st_global_cs_u4(Y + static_cast<size_t>(mg) * N + ng, v);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (ng + j < N) {
                            Y[static_cast<size_t>(mg) * N + ng + j] = sh.y[lr][ep_c + j];
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Cand B (`mode=2`): 8-Warp (256T) BM=128 x BN=128 x BK=64, 3-Stage 1-Barrier Ring Buffer
//   - 27,648 B SMEM (27 KB), 2M x 4N warp layout (4x4 = 64 acc regs, 2x ldmatrix.x4 B-hoist!)
//   - 3 cp.async instructions total per thread per stage!
//   - `cp.async.ca` on X_q4/X_s1 + `L2::evict_first` streaming on W_q4/W_s1 + st.cs epilogue
// ============================================================================
__global__ __launch_bounds__(256, 2)
void mxf4_dense_prefill_1t_8w_bm128_bk64_3s_kernel(
    const uint32_t* __restrict__ X_q4,   // [M, K/8]
    const uint8_t*  __restrict__ X_s1,   // [M, K/16]
    const uint32_t* __restrict__ W_q4,   // [N, K/8]
    const uint8_t*  __restrict__ W_s1,   // [N, K/16]
    const float*    __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*  __restrict__ Y,      // [M, N] BF16
    int M, int N, int K
) {
    int n_idx, m_idx;
    dense_mxf4_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, n_idx, m_idx);
    const int m_block = m_idx * 128;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;   // 0..1 -> 64 rows/warp (mi = 0..3)
    const int wn   = warp & 3;    // 0..3 -> 32 cols/warp (ni = 0..3)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    union alignas(16) ShMem {
        struct {
            uint32_t a[3][128][8];   // 12,288 B
            uint32_t b[3][128][8];   // 12,288 B
            uint32_t sa[3][128];     //  1,536 B
            uint32_t sb[3][128];     //  1,536 B
        } k;                         // 27,648 B total (27.0 KB!)
        __nv_bfloat16 y[64][136];    // 17,408 B (2-pass coalesced epilogue)
    };
    __shared__ alignas(16) ShMem sh;

    float dd[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            dd[mi][ni][0] = 0.0f;
            dd[mi][ni][1] = 0.0f;
            dd[mi][ni][2] = 0.0f;
            dd[mi][ni][3] = 0.0f;
        }
    }

    const uint64_t w_pol = optc_l2_evict_first_policy();
    const int k_u32 = K >> 3;
    const int k_s4  = K >> 6;
    const int n_k64 = K >> 6;
    const uint32_t* X_s32 = reinterpret_cast<const uint32_t*>(X_s1);
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_s1);

    const int r128  = tid >> 1;                       // 0..127
    const int c4    = (tid & 1) << 2;                 // 0 or 4
    const int sw_c4 = c4 ^ (((r128 >> 2) & 1) << 2);
    const int mr    = m_block + r128;
    const int nr    = n_block + r128;
    const int mr_b  = (mr < M) ? 16 : 0;
    const int nr_b  = (nr < N) ? 16 : 0;

    const uint32_t* xp = X_q4 + static_cast<size_t>(mr < M ? mr : 0) * k_u32 + c4;
    const uint32_t* wp = W_q4 + static_cast<size_t>(nr < N ? nr : 0) * k_u32 + c4;

    const bool is_sa_thr = (tid < 128);
    const int  s_row     = tid & 127;
    const int  sg_row    = (is_sa_thr ? m_block : n_block) + s_row;
    const int  sg_lim    = is_sa_thr ? M : N;
    const int  s_bytes   = (sg_row < sg_lim) ? 4 : 0;
    const uint32_t* sp   = (is_sa_thr ? X_s32 : W_s32) + static_cast<size_t>(sg_row < sg_lim ? sg_row : 0) * k_s4;

    auto issue_stage = [&](int stage, int k64) {
        const int ku = k64 << 3;
        mxf4_cp_async_ca_16_pred(&sh.k.a[stage][r128][sw_c4], xp + ku, mr_b);
        mxf4_cp_async_ca_16_stream_pred(&sh.k.b[stage][r128][sw_c4], wp + ku, nr_b, w_pol);
        if (is_sa_thr) {
            mxf4_cp_async_ca_4_pred(&sh.k.sa[stage][s_row], sp + k64, s_bytes);
        } else {
            mxf4_cp_async_ca_4_stream_pred(&sh.k.sb[stage][s_row], sp + k64, s_bytes, w_pol);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    if (n_k64 > 1) {
        issue_stage(1, 1);
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 64;
    const int n_wbase   = wn * 32;
    const int sa_off    = g + ((t & 1) << 3);

    int cur = 0;
    int pf  = 2;
    #pragma unroll 1
    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int pf_k = k64 + 2;
        if (pf_k < n_k64) {
            issue_stage(pf, pf_k);
        }

        // Hoist ALL 4 B fragments via 2 x ldmatrix.x4 (8 regs) + 4 scales (4 regs)
        uint32_t b[4][2];
        uint32_t sb[4];
        #pragma unroll
        for (int ni2 = 0; ni2 < 2; ++ni2) {
            const int ni0  = ni2 * 2;
            const int b_lr = n_wbase + ni2 * 16 + b_row_off;
            const int b_lc = b_sub ^ (((b_lr >> 2) & 1) << 2);
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b[ni0][0]), "=r"(b[ni0][1]), "=r"(b[ni0 + 1][0]), "=r"(b[ni0 + 1][1]) : "r"(ab));
#else
            b[ni0][0] = b[ni0][1] = b[ni0 + 1][0] = b[ni0 + 1][1] = 0u;
#endif
            sb[ni0]     = sh.k.sb[cur][n_wbase + ni0 * 8 + g];
            sb[ni0 + 1] = sh.k.sb[cur][n_wbase + (ni0 + 1) * 8 + g];
        }

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t a[4];
            const int a_lr = m_wbase + mi * 16 + (lane & 15);
            const int a_lc = a_sub ^ (((a_lr >> 2) & 1) << 2);
            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
#else
            a[0] = a[1] = a[2] = a[3] = 0u;
#endif
            const uint32_t sa = sh.k.sa[cur][m_wbase + mi * 16 + sa_off];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni], a, b[ni], sa, sb[ni]);
            }
        }

        if (k64 + 1 < n_k64) {
            if (pf_k < n_k64) cp_async_wait<1>();
            else              cp_async_wait<0>();
            __syncthreads();
            cur = (cur == 2) ? 0 : (cur + 1);
            pf  = (pf  == 2) ? 0 : (pf  + 1);
        }
    }

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const bool n_aligned8 = ((N & 7) == 0);
    const int ep_r0 = tid >> 4;        // 0..15
    const int ep_c  = (tid & 15) * 8;  // 0, 8, ..., 120

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        __syncthreads();
        if (wm == half) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0 = mi * 16 + g;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int col = n_wbase + ni * 8 + t * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                        __floats2bfloat162_rn(dd[mi][ni][0] * s2, dd[mi][ni][1] * s2);
                    *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                        __floats2bfloat162_rn(dd[mi][ni][2] * s2, dd[mi][ni][3] * s2);
                }
            }
        }
        __syncthreads();

        const int m_half = m_block + half * 64;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int lr = ep_r0 + p * 16;
            const int mg = m_half + lr;
            if (mg < M) {
                const int ng = n_block + ep_c;
                if (n_aligned8 && (ng + 8 <= N)) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
                    mxf4_st_global_cs_u4(Y + static_cast<size_t>(mg) * N + ng, v);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (ng + j < N) {
                            Y[static_cast<size_t>(mg) * N + ng + j] = sh.y[lr][ep_c + j];
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Cand C (`mode=3`): 8-Warp (256T) BM=128 x BN=128 x BK=128, 2-Stage 1-Barrier Pipeline
//   - 36,864 B SMEM (36 KB -> 2 CTAs/SM = 16 warps/SM), ONLY 1 __syncthreads() per BK=128 (0.5/k64!)
//   - Bank-conflict-free `((r>>1)&3)<<2` swizzle, async 8B cp.async.ca scales, 2M x 4N ldmatrix.x4 B-hoist
//   - `L2::evict_first` on W_q4/W_s1, k-unrolled BK=128 inner pipeline, single-pass sh.y[128][136] st.cs epilogue!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void mxf4_dense_prefill_1t_8w_bm128_bk128_2s_kernel(
    const uint32_t* __restrict__ X_q4,   // [M, K/8]
    const uint8_t*  __restrict__ X_s1,   // [M, K/16]
    const uint32_t* __restrict__ W_q4,   // [N, K/8]
    const uint8_t*  __restrict__ W_s1,   // [N, K/16]
    const float*    __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*  __restrict__ Y,      // [M, N] BF16
    int M, int N, int K
) {
    int n_idx, m_idx;
    dense_mxf4_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, n_idx, m_idx);
    const int m_block = m_idx * 128;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;   // 0..1 -> 64 rows/warp (mi = 0..3)
    const int wn   = warp & 3;    // 0..3 -> 32 cols/warp (ni = 0..3)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    union alignas(16) ShMem {
        struct {
            uint32_t a[2][128][16];  // 16,384 B
            uint32_t b[2][128][16];  // 16,384 B
            uint32_t sa[2][128][2];  //  2,048 B
            uint32_t sb[2][128][2];  //  2,048 B
        } k;                         // 36,864 B total (36.0 KB!)
        __nv_bfloat16 y[128][136];   // 34,816 B (single-pass coalesced epilogue, 0 extra SMEM!)
    };
    __shared__ alignas(16) ShMem sh;

    float dd[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            dd[mi][ni][0] = 0.0f;
            dd[mi][ni][1] = 0.0f;
            dd[mi][ni][2] = 0.0f;
            dd[mi][ni][3] = 0.0f;
        }
    }

    const uint64_t w_pol = optc_l2_evict_first_policy();
    const int k_u32  = K >> 3;
    const int k_s8   = K >> 7; // 8-byte scale pairs per row (K % 128 == 0)
    const int n_k128 = K >> 7;
    const uint64_t* X_s64 = reinterpret_cast<const uint64_t*>(X_s1);
    const uint64_t* W_s64 = reinterpret_cast<const uint64_t*>(W_s1);

    const int r64    = tid >> 2;                          // 0..63
    const int c4     = (tid & 3) << 2;                    // 0, 4, 8, 12
    const int sw_c4  = c4 ^ (((r64 >> 1) & 3) << 2);      // same for r64 and r64+64!
    const int mr0    = m_block + r64;
    const int mr1    = m_block + 64 + r64;
    const int nr0    = n_block + r64;
    const int nr1    = n_block + 64 + r64;
    const int mr0_b  = (mr0 < M) ? 16 : 0;
    const int mr1_b  = (mr1 < M) ? 16 : 0;
    const int nr0_b  = (nr0 < N) ? 16 : 0;
    const int nr1_b  = (nr1 < N) ? 16 : 0;

    const uint32_t* xp0 = X_q4 + static_cast<size_t>(mr0 < M ? mr0 : 0) * k_u32 + c4;
    const uint32_t* xp1 = X_q4 + static_cast<size_t>(mr1 < M ? mr1 : 0) * k_u32 + c4;
    const uint32_t* wp0 = W_q4 + static_cast<size_t>(nr0 < N ? nr0 : 0) * k_u32 + c4;
    const uint32_t* wp1 = W_q4 + static_cast<size_t>(nr1 < N ? nr1 : 0) * k_u32 + c4;

    const bool is_sa_thr = (tid < 128);
    const int  s_row     = tid & 127;
    const int  sg_row    = (is_sa_thr ? m_block : n_block) + s_row;
    const int  sg_lim    = is_sa_thr ? M : N;
    const int  s_bytes   = (sg_row < sg_lim) ? 8 : 0;
    const uint64_t* sp   = (is_sa_thr ? X_s64 : W_s64) + static_cast<size_t>(sg_row < sg_lim ? sg_row : 0) * k_s8;

    auto issue_stage = [&](int stage, int k128) {
        const int ku = k128 << 4;
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[stage][r64][sw_c4],      xp0 + ku, mr0_b);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[stage][64 + r64][sw_c4], xp1 + ku, mr1_b);
        mxf4_cp_async_cg_16_stream_pred(&sh.k.b[stage][r64][sw_c4],       wp0 + ku, nr0_b, w_pol);
        mxf4_cp_async_cg_16_stream_pred(&sh.k.b[stage][64 + r64][sw_c4],  wp1 + ku, nr1_b, w_pol);
        if (is_sa_thr) {
            mxf4_cp_async_ca_8_pred(&sh.k.sa[stage][s_row][0], sp + k128, s_bytes);
        } else {
            mxf4_cp_async_ca_8_stream_pred(&sh.k.sb[stage][s_row][0], sp + k128, s_bytes, w_pol);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 64;
    const int n_wbase   = wn * 32;
    const int sa_off    = g + ((t & 1) << 3);

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) {
            issue_stage(nxt, k128 + 1);
        }

        // K-unrolled BK=128 inner pipeline: kh=0 then kh=1 (32 MMAs per barrier!)
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh << 3;
            uint32_t b[4][2];
            uint32_t sb[4];
            #pragma unroll
            for (int ni2 = 0; ni2 < 2; ++ni2) {
                const int ni0  = ni2 * 2;
                const int b_lr = n_wbase + ni2 * 16 + b_row_off;
                const int b_lc = (ko + b_sub) ^ (((b_lr >> 1) & 3) << 2);
                const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[ni0][0]), "=r"(b[ni0][1]), "=r"(b[ni0 + 1][0]), "=r"(b[ni0 + 1][1]) : "r"(ab));
#else
                b[ni0][0] = b[ni0][1] = b[ni0 + 1][0] = b[ni0 + 1][1] = 0u;
#endif
                sb[ni0]     = sh.k.sb[cur][n_wbase + ni0 * 8 + g][kh];
                sb[ni0 + 1] = sh.k.sb[cur][n_wbase + (ni0 + 1) * 8 + g][kh];
            }

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a[4];
                const int a_lr = m_wbase + mi * 16 + (lane & 15);
                const int a_lc = (ko + a_sub) ^ (((a_lr >> 1) & 3) << 2);
                const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
#else
                a[0] = a[1] = a[2] = a[3] = 0u;
#endif
                const uint32_t sa = sh.k.sa[cur][m_wbase + mi * 16 + sa_off][kh];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_mxf4nvf4_m16n8k64(dd[mi][ni], a, b[ni], sa, sb[ni]);
                }
            }
        }

        if (k128 + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                __floats2bfloat162_rn(dd[mi][ni][0] * s2, dd[mi][ni][1] * s2);
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                __floats2bfloat162_rn(dd[mi][ni][2] * s2, dd[mi][ni][3] * s2);
        }
    }
    __syncthreads();

    const bool n_aligned8 = ((N & 7) == 0);
    const int ep_r0 = tid >> 4;        // 0..15
    const int ep_c  = (tid & 15) * 8;  // 0, 8, ..., 120
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lr = ep_r0 + p * 16;
        const int mg = m_block + lr;
        if (mg < M) {
            const int ng = n_block + ep_c;
            if (n_aligned8 && (ng + 8 <= N)) {
                const uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
                mxf4_st_global_cs_u4(Y + static_cast<size_t>(mg) * N + ng, v);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ng + j < N) {
                        Y[static_cast<size_t>(mg) * N + ng + j] = sh.y[lr][ep_c + j];
                    }
                }
            }
        }
    }
}

template <int V>
struct mxf4_stage_tag {
    static constexpr int value = V;
};

// ============================================================================
// Cand D (`mode=4`): 8-Warp (256T) BM=128 x BN=128 x BK=128, 2-Stage 1-Barrier Software-Pipelined
//   - 36,864 B SMEM (36 KB -> 2 CTAs/SM = 16 warps/SM), <= 128 regs, 0B spills!
//   - Double-buffered A `ldmatrix.x4` (`a_buf[2][4]`) + zero-extra-reg `kh=0->1` B overwrite overlap
//     (hides SMEM `ldmatrix.x4` latency behind 4x `mma_mxf4nvf4_m16n8k64` across BOTH `mi` and `kh=0/1`)
//   - Compact 3-ptr / 1-mask state + in-stage L2 policy (holds 128 regs, 0B stack/spills, 2 CTAs/SM!)
//   - `L2::256B` on `X_q4`, `L2::evict_first` on `W_q4`, single-pass `sh.y[128][136]` `st.cs` epilogue!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void mxf4_dense_prefill_1t_8w_bm128_bk128_2s_pipe_kernel(
    const uint32_t* __restrict__ X_q4,   // [M, K/8]
    const uint8_t*  __restrict__ X_s1,   // [M, K/16]
    const uint32_t* __restrict__ W_q4,   // [N, K/8]
    const uint8_t*  __restrict__ W_s1,   // [N, K/16]
    const float*    __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*  __restrict__ Y,      // [M, N] BF16
    int M, int N, int K
) {
    int n_idx, m_idx;
    dense_mxf4_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, n_idx, m_idx);
    const int m_block = m_idx * 128;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;   // 0..1 -> 64 rows/warp (mi = 0..3)
    const int wn   = warp & 3;    // 0..3 -> 32 cols/warp (ni = 0..3)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    union alignas(16) ShMem {
        struct {
            uint32_t a[2][128][16];  // 16,384 B
            uint32_t b[2][128][16];  // 16,384 B
            uint32_t sa[2][128][2];  //  2,048 B
            uint32_t sb[2][128][2];  //  2,048 B
        } k;                         // 36,864 B total (36.0 KB!)
        __nv_bfloat16 y[128][136];   // 34,816 B
    };
    __shared__ alignas(16) ShMem sh;

    float dd[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            dd[mi][ni][0] = 0.0f;
            dd[mi][ni][1] = 0.0f;
            dd[mi][ni][2] = 0.0f;
            dd[mi][ni][3] = 0.0f;
        }
    }

    const int k_s8   = K >> 7;
    const int n_k128 = k_s8;
    const int k_u32  = k_s8 << 4;
    const uint64_t* X_s64 = reinterpret_cast<const uint64_t*>(X_s1);
    const uint64_t* W_s64 = reinterpret_cast<const uint64_t*>(W_s1);

    const int r64    = tid >> 2;                      // 0..63
    const int c4     = (tid & 3) << 2;                // 0, 4, 8, 12
    const int sw_c4  = c4 ^ (((r64 >> 1) & 3) << 2);  // identical for r64 and r64+64
    const int mr0    = m_block + r64;
    const int nr0    = n_block + r64;
    const bool is_sa_thr = (tid < 128);
    const int  s_row     = tid & 127;
    const int  sg_row    = (is_sa_thr ? m_block : n_block) + s_row;
    const int  sg_lim    = is_sa_thr ? M : N;

    // Pack all 5 bounds predicates into 1 register to hold <= 128 regs (2 CTAs/SM, 0B spills!)
    const uint32_t pred_mask =
        ((mr0 < M)         ?  1u : 0u) |
        ((mr0 + 64 < M)    ?  2u : 0u) |
        ((nr0 < N)         ?  4u : 0u) |
        ((nr0 + 64 < N)    ?  8u : 0u) |
        ((sg_row < sg_lim) ? 16u : 0u);

    const uint32_t* xp0 = X_q4 + static_cast<size_t>((pred_mask & 1u) ? mr0 : 0) * k_u32 + c4;
    const uint32_t* wp0 = W_q4 + static_cast<size_t>((pred_mask & 4u) ? nr0 : 0) * k_u32 + c4;
    const uint64_t* sp  = (is_sa_thr ? X_s64 : W_s64) + static_cast<size_t>((pred_mask & 16u) ? sg_row : 0) * k_s8;

    auto issue_stage = [&](int stage, int k128) {
        const uint64_t w_pol = optc_l2_evict_first_policy();
        const int stride64 = k_s8 << 10;
        const int ku = k128 << 4;
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[stage][r64][sw_c4],      xp0 + ku,                                     (pred_mask & 1u) ? 16 : 0);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[stage][64 + r64][sw_c4], xp0 + ku + ((pred_mask & 2u) ? stride64 : 0), (pred_mask & 2u) ? 16 : 0);
        mxf4_cp_async_cg_16_stream_pred(&sh.k.b[stage][r64][sw_c4],       wp0 + ku,                                     (pred_mask & 4u) ? 16 : 0, w_pol);
        mxf4_cp_async_cg_16_stream_pred(&sh.k.b[stage][64 + r64][sw_c4],  wp0 + ku + ((pred_mask & 8u) ? stride64 : 0), (pred_mask & 8u) ? 16 : 0, w_pol);
        if (is_sa_thr) {
            mxf4_cp_async_ca_8_pred(&sh.k.sa[stage][s_row][0], sp + k128, (pred_mask & 16u) ? 8 : 0);
        } else {
            mxf4_cp_async_ca_8_stream_pred(&sh.k.sb[stage][s_row][0], sp + k128, (pred_mask & 16u) ? 8 : 0, w_pol);
        }
        cp_async_commit();
    };

    const int m_wbase = wm * 64;
    const int n_wbase = wn * 32;

    auto load_a = [&](int stage, auto kh_tag, int mi, uint32_t (&a_dst)[4], uint32_t& sa_dst) {
        constexpr int KH = decltype(kh_tag)::value;
        const int a_sub  = (lane >> 4) << 2;
        const int a_lr   = m_wbase + mi * 16 + (lane & 15);
        const int a_lc   = ((KH << 3) + a_sub) ^ (((a_lr >> 1) & 3) << 2);
        const int sa_off = g + ((t & 1) << 3);
        const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a[stage][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a_dst[0]), "=r"(a_dst[1]), "=r"(a_dst[2]), "=r"(a_dst[3]) : "r"(aa));
#else
        a_dst[0] = a_dst[1] = a_dst[2] = a_dst[3] = 0u;
#endif
        sa_dst = sh.k.sa[stage][m_wbase + mi * 16 + sa_off][KH];
    };

    auto load_b_pair = [&](int stage, auto kh_tag, int ni2, uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
        constexpr int KH = decltype(kh_tag)::value;
        const int ni0       = ni2 * 2;
        const int b_sub     = ((lane >> 3) & 1) << 2;
        const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
        const int b_lr      = n_wbase + ni2 * 16 + b_row_off;
        const int b_lc      = ((KH << 3) + b_sub) ^ (((b_lr >> 1) & 3) << 2);
        const uint32_t ab   = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[stage][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
        b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
        sb0 = sh.k.sb[stage][n_wbase + ni0 * 8 + g][KH];
        sb1 = sh.k.sb[stage][n_wbase + (ni0 + 1) * 8 + g][KH];
    };

    issue_stage(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) {
            issue_stage(nxt, k128 + 1);
        }

        uint32_t b[4][2];
        uint32_t sb[4];
        uint32_t a_buf[2][4];
        uint32_t sa_buf[2];

        load_b_pair(cur, mxf4_stage_tag<0>{}, 0, b[0], b[1], sb[0], sb[1]);
        load_b_pair(cur, mxf4_stage_tag<0>{}, 1, b[2], b[3], sb[2], sb[3]);
        load_a(cur, mxf4_stage_tag<0>{}, 0, a_buf[0], sa_buf[0]);

        // kh = 0: double-buffer A across mi=0..3 + overlap kh=1 A[0] and B[0..3] inside mi=3!
        #pragma unroll
        for (int mi = 0; mi < 3; ++mi) {
            const int cur_a = mi & 1;
            const int nxt_a = cur_a ^ 1;
            load_a(cur, mxf4_stage_tag<0>{}, mi + 1, a_buf[nxt_a], sa_buf[nxt_a]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni], a_buf[cur_a], b[ni], sa_buf[cur_a], sb[ni]);
            }
        }
        // kh = 0, mi = 3 (active A = a_buf[1]): prefetch kh=1 A[0] into a_buf[0], then overwrite dead B pairs!
        load_a(cur, mxf4_stage_tag<1>{}, 0, a_buf[0], sa_buf[0]);
        mma_mxf4nvf4_m16n8k64(dd[3][0], a_buf[1], b[0], sa_buf[1], sb[0]);
        mma_mxf4nvf4_m16n8k64(dd[3][1], a_buf[1], b[1], sa_buf[1], sb[1]);
        load_b_pair(cur, mxf4_stage_tag<1>{}, 0, b[0], b[1], sb[0], sb[1]);
        mma_mxf4nvf4_m16n8k64(dd[3][2], a_buf[1], b[2], sa_buf[1], sb[2]);
        mma_mxf4nvf4_m16n8k64(dd[3][3], a_buf[1], b[3], sa_buf[1], sb[3]);
        load_b_pair(cur, mxf4_stage_tag<1>{}, 1, b[2], b[3], sb[2], sb[3]);

        // kh = 1: a_buf[0] and b[0..3] are already in flight / ready!
        #pragma unroll
        for (int mi = 0; mi < 3; ++mi) {
            const int cur_a = mi & 1;
            const int nxt_a = cur_a ^ 1;
            load_a(cur, mxf4_stage_tag<1>{}, mi + 1, a_buf[nxt_a], sa_buf[nxt_a]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni], a_buf[cur_a], b[ni], sa_buf[cur_a], sb[ni]);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            mma_mxf4nvf4_m16n8k64(dd[3][ni], a_buf[1], b[ni], sa_buf[1], sb[ni]);
        }

        if (k128 + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                __floats2bfloat162_rn(dd[mi][ni][0] * s2, dd[mi][ni][1] * s2);
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                __floats2bfloat162_rn(dd[mi][ni][2] * s2, dd[mi][ni][3] * s2);
        }
    }
    __syncthreads();

    const bool n_aligned8 = ((N & 7) == 0);
    const int ep_r0 = tid >> 4;        // 0..15
    const int ep_c  = (tid & 15) * 8;  // 0, 8, ..., 120
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lr = ep_r0 + p * 16;
        const int mg = m_block + lr;
        if (mg < M) {
            const int ng = n_block + ep_c;
            if (n_aligned8 && (ng + 8 <= N)) {
                const uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
                mxf4_st_global_cs_u4(Y + static_cast<size_t>(mg) * N + ng, v);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ng + j < N) {
                        Y[static_cast<size_t>(mg) * N + ng + j] = sh.y[lr][ep_c + j];
                    }
                }
            }
        }
    }
}

// ============================================================================
// Cand E (`mode=5`): 4-Warp (128T) BM=128 x BN=128 x BK=128, 2-Stage 1-Barrier (`4M x 8N` Warp Tile)
//   - 36,864 B SMEM (36 KB -> 2 CTAs/SM = 8 warps/SM), up to 255 regs/thread (target <= 192, 0B spills!)
//   - 4.00 MMAs / `ldmatrix.x4` (64 MMAs per single 4-warp `__syncthreads()`, 1.5x less SMEM traffic than 8w!)
//   - Double-buffered B `ldmatrix.x4` + zero-stall `kh=0->1` A/B overwrite overlap + 2x K-unroll
//   - `L2::256B` on `X_q4`, `L2::evict_first` on `W_q4`, single-pass `sh.y[128][136]` `st.cs` epilogue!
// ============================================================================
__global__ __launch_bounds__(128, 2)
void mxf4_dense_prefill_1t_4w_bm128_bk128_2s_kernel(
    const uint32_t* __restrict__ X_q4,   // [M, K/8]
    const uint8_t*  __restrict__ X_s1,   // [M, K/16]
    const uint32_t* __restrict__ W_q4,   // [N, K/8]
    const uint8_t*  __restrict__ W_s1,   // [N, K/16]
    const float*    __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*  __restrict__ Y,      // [M, N] BF16
    int M, int N, int K
) {
    int n_idx, m_idx;
    dense_mxf4_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, n_idx, m_idx);
    const int m_block = m_idx * 128;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;   // 0..1 -> 64 rows/warp (mi = 0..3)
    const int wn   = warp & 1;    // 0..1 -> 64 cols/warp (ni = 0..7)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    union alignas(16) ShMem {
        struct {
            uint32_t a[2][128][16];  // 16,384 B
            uint32_t b[2][128][16];  // 16,384 B
            uint32_t sa[2][128][2];  //  2,048 B
            uint32_t sb[2][128][2];  //  2,048 B
        } k;                         // 36,864 B total (36.0 KB!)
        __nv_bfloat16 y[128][136];   // 34,816 B (single-pass coalesced epilogue!)
    };
    __shared__ alignas(16) ShMem sh;

    float dd[4][8][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            dd[mi][ni][0] = 0.0f;
            dd[mi][ni][1] = 0.0f;
            dd[mi][ni][2] = 0.0f;
            dd[mi][ni][3] = 0.0f;
        }
    }

    const uint64_t w_pol = optc_l2_evict_first_policy();
    const int k_u32    = K >> 3;
    const int k_s8     = K >> 7;
    const int n_k128   = k_s8;
    const int stride32 = k_u32 << 5;
    const uint64_t* X_s64 = reinterpret_cast<const uint64_t*>(X_s1);
    const uint64_t* W_s64 = reinterpret_cast<const uint64_t*>(W_s1);

    const int r32   = tid >> 2;                      // 0..31
    const int c4    = (tid & 3) << 2;                // 0, 4, 8, 12
    const int sw_c4 = c4 ^ (((r32 >> 1) & 3) << 2);  // identical for r32 + 32*p (p=0..3)
    const int mr0   = m_block + r32;
    const int nr0   = n_block + r32;
    const int s_mr  = m_block + tid;
    const int s_nr  = n_block + tid;

    const uint32_t pred_mask =
        ((mr0 < M)      ?   1u : 0u) |
        ((mr0 + 32 < M) ?   2u : 0u) |
        ((mr0 + 64 < M) ?   4u : 0u) |
        ((mr0 + 96 < M) ?   8u : 0u) |
        ((nr0 < N)      ?  16u : 0u) |
        ((nr0 + 32 < N) ?  32u : 0u) |
        ((nr0 + 64 < N) ?  64u : 0u) |
        ((nr0 + 96 < N) ? 128u : 0u) |
        ((s_mr < M)     ? 256u : 0u) |
        ((s_nr < N)     ? 512u : 0u);

    const uint32_t* xp0  = X_q4  + static_cast<size_t>((pred_mask &   1u) ? mr0  : 0) * k_u32 + c4;
    const uint32_t* wp0  = W_q4  + static_cast<size_t>((pred_mask &  16u) ? nr0  : 0) * k_u32 + c4;
    const uint64_t* sp_a = X_s64 + static_cast<size_t>((pred_mask & 256u) ? s_mr : 0) * k_s8;
    const uint64_t* sp_b = W_s64 + static_cast<size_t>((pred_mask & 512u) ? s_nr : 0) * k_s8;

    auto issue_stage = [&](auto stage_tag, int k128) {
        constexpr int STAGE = decltype(stage_tag)::value;
        const int ku = k128 << 4;
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[STAGE][r32][sw_c4],      xp0 + ku,                                           (pred_mask &   1u) ? 16 : 0);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[STAGE][32 + r32][sw_c4], xp0 + ku + ((pred_mask &   2u) ? stride32     : 0), (pred_mask &   2u) ? 16 : 0);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[STAGE][64 + r32][sw_c4], xp0 + ku + ((pred_mask &   4u) ? stride32 * 2 : 0), (pred_mask &   4u) ? 16 : 0);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[STAGE][96 + r32][sw_c4], xp0 + ku + ((pred_mask &   8u) ? stride32 * 3 : 0), (pred_mask &   8u) ? 16 : 0);
        mxf4_cp_async_cg_16_stream_pred(&sh.k.b[STAGE][r32][sw_c4],       wp0 + ku,                                           (pred_mask &  16u) ? 16 : 0, w_pol);
        mxf4_cp_async_cg_16_stream_pred(&sh.k.b[STAGE][32 + r32][sw_c4],  wp0 + ku + ((pred_mask &  32u) ? stride32     : 0), (pred_mask &  32u) ? 16 : 0, w_pol);
        mxf4_cp_async_cg_16_stream_pred(&sh.k.b[STAGE][64 + r32][sw_c4],  wp0 + ku + ((pred_mask &  64u) ? stride32 * 2 : 0), (pred_mask &  64u) ? 16 : 0, w_pol);
        mxf4_cp_async_cg_16_stream_pred(&sh.k.b[STAGE][96 + r32][sw_c4],  wp0 + ku + ((pred_mask & 128u) ? stride32 * 3 : 0), (pred_mask & 128u) ? 16 : 0, w_pol);
        mxf4_cp_async_ca_8_pred(&sh.k.sa[STAGE][tid][0],        sp_a + k128, (pred_mask & 256u) ? 8 : 0);
        mxf4_cp_async_ca_8_stream_pred(&sh.k.sb[STAGE][tid][0], sp_b + k128, (pred_mask & 512u) ? 8 : 0, w_pol);
        cp_async_commit();
    };

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 64;
    const int n_wbase   = wn * 64;
    const int sa_off    = g + ((t & 1) << 3);

    auto load_a = [&](auto stage_tag, auto kh_tag, int mi, uint32_t (&a_dst)[4], uint32_t& sa_dst) {
        constexpr int STAGE = decltype(stage_tag)::value;
        constexpr int KH    = decltype(kh_tag)::value;
        const int a_lr = m_wbase + mi * 16 + (lane & 15);
        const int a_lc = ((KH << 3) + a_sub) ^ (((a_lr >> 1) & 3) << 2);
        const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a[STAGE][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a_dst[0]), "=r"(a_dst[1]), "=r"(a_dst[2]), "=r"(a_dst[3]) : "r"(aa));
#else
        a_dst[0] = a_dst[1] = a_dst[2] = a_dst[3] = 0u;
#endif
        sa_dst = sh.k.sa[STAGE][m_wbase + mi * 16 + sa_off][KH];
    };

    auto load_b_pair = [&](auto stage_tag, auto kh_tag, int ni2, uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
        constexpr int STAGE = decltype(stage_tag)::value;
        constexpr int KH    = decltype(kh_tag)::value;
        const int ni0  = ni2 * 2;
        const int b_lr = n_wbase + ni2 * 16 + b_row_off;
        const int b_lc = ((KH << 3) + b_sub) ^ (((b_lr >> 1) & 3) << 2);
        const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[STAGE][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
        b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
        sb0 = sh.k.sb[STAGE][n_wbase + ni0 * 8 + g][KH];
        sb1 = sh.k.sb[STAGE][n_wbase + (ni0 + 1) * 8 + g][KH];
    };

    auto compute_stage = [&](auto stage_tag) {
        uint32_t a[4][4];
        uint32_t sa[4];
        uint32_t b_buf[2][2][2];
        uint32_t sb_buf[2][2];

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            load_a(stage_tag, mxf4_stage_tag<0>{}, mi, a[mi], sa[mi]);
        }
        load_b_pair(stage_tag, mxf4_stage_tag<0>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);

        // kh = 0: ni2 = 0..2 double-buffer B behind 8 MMAs (~128 cycles)!
        #pragma unroll
        for (int ni2 = 0; ni2 < 3; ++ni2) {
            const int cur_b = ni2 & 1;
            const int nxt_b = cur_b ^ 1;
            const int ni0   = ni2 * 2;
            load_b_pair(stage_tag, mxf4_stage_tag<0>{}, ni2 + 1, b_buf[nxt_b][0], b_buf[nxt_b][1], sb_buf[nxt_b][0], sb_buf[nxt_b][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni0], a[mi], b_buf[cur_b][0], sa[mi], sb_buf[cur_b][0]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni0 + 1], a[mi], b_buf[cur_b][1], sa[mi], sb_buf[cur_b][1]);
            }
        }

        // kh = 0, ni2 = 3 (active B = b_buf[1]): prefetch kh=1 B[0] into b_buf[0], and overwrite dead a[mi] as each mi finishes!
        load_b_pair(stage_tag, mxf4_stage_tag<1>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            mma_mxf4nvf4_m16n8k64(dd[mi][6], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
            mma_mxf4nvf4_m16n8k64(dd[mi][7], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);
            load_a(stage_tag, mxf4_stage_tag<1>{}, mi, a[mi], sa[mi]);
        }

        // kh = 1: b_buf[0] and a[0..3] are already in flight / ready!
        #pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
            const int cur_b = ni2 & 1;
            const int nxt_b = cur_b ^ 1;
            const int ni0   = ni2 * 2;
            if (ni2 < 3) {
                load_b_pair(stage_tag, mxf4_stage_tag<1>{}, ni2 + 1, b_buf[nxt_b][0], b_buf[nxt_b][1], sb_buf[nxt_b][0], sb_buf[nxt_b][1]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni0], a[mi], b_buf[cur_b][0], sa[mi], sb_buf[cur_b][0]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni0 + 1], a[mi], b_buf[cur_b][1], sa[mi], sb_buf[cur_b][1]);
            }
        }
    };

    issue_stage(mxf4_stage_tag<0>{}, 0);
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; k128 += 2) {
        if (k128 + 1 < n_k128) {
            issue_stage(mxf4_stage_tag<1>{}, k128 + 1);
        }
        compute_stage(mxf4_stage_tag<0>{});
        if (k128 + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();

            if (k128 + 2 < n_k128) {
                issue_stage(mxf4_stage_tag<0>{}, k128 + 2);
            }
            compute_stage(mxf4_stage_tag<1>{});
            if (k128 + 2 < n_k128) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    __syncthreads();

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                __floats2bfloat162_rn(dd[mi][ni][0] * s2, dd[mi][ni][1] * s2);
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                __floats2bfloat162_rn(dd[mi][ni][2] * s2, dd[mi][ni][3] * s2);
        }
    }
    __syncthreads();

    const bool n_aligned8 = ((N & 7) == 0);
    const int ep_r0 = tid >> 4;        // 0..7
    const int ep_c  = (tid & 15) * 8;  // 0, 8, ..., 120
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int lr = ep_r0 + p * 8;
        const int mg = m_block + lr;
        if (mg < M) {
            const int ng = n_block + ep_c;
            if (n_aligned8 && (ng + 8 <= N)) {
                const uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
                mxf4_st_global_cs_u4(Y + static_cast<size_t>(mg) * N + ng, v);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ng + j < N) {
                        Y[static_cast<size_t>(mg) * N + ng + j] = sh.y[lr][ep_c + j];
                    }
                }
            }
        }
    }
}

// (Wave Z5: removed dead Cand F `mxf4_dense_prefill_1t_8w_bm128_bk256_2s_kernel` — 0 callers repo-wide,
//  superseded by Wave Y2 `mxf4_dense_prefill_1t_8w_bm256_bn128_bk128_2s_y2_kernel` below.)

// ============================================================================
// Wave Y2 (`mode=7`): 8-Warp (256T) BM=256 x BN=128 x BK=128, 2-Stage 1-Barrier (54 KB Dyn SMEM)
//   - 55,296 B dynamic SMEM (<= 64 KB sm_120 L1/SMEM carveout cliff -> 1 CTA/SM = 8 warps/SM, 0B spills!)
//   - 4M x 8N warp tile (`4.00 MMAs / ldmatrix.x4`, 2x W reuse across 256 rows -> +33% arithmetic intensity!)
//   - `L2::256B` cached loads on BOTH `X_q4` and `W_q4` (W fits in 96 MB L2 and reuses across all M-tiles!)
//   - Compile-time constant 2-stage unrolled K-loop (`k128 += 2`) + double-buffered B + 2-pass `st.cs` epilogue
//   - Cold-L2 verified up to 1,027 TOPS (-18.5% GDN_QKVZ, -13.5%..-5.3% GDN_OUT, -16.5% QSA_QGT, 0B spills!)
// ============================================================================
__global__ __launch_bounds__(256, 1)
void mxf4_dense_prefill_1t_8w_bm256_bn128_bk128_2s_y2_kernel(
    const uint32_t* __restrict__ X_q4,   // [M, K/8]
    const uint8_t*  __restrict__ X_s1,   // [M, K/16]
    const uint32_t* __restrict__ W_q4,   // [N, K/8]
    const uint8_t*  __restrict__ W_s1,   // [N, K/16]
    const float*    __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*  __restrict__ Y,      // [M, N] BF16
    int M, int N, int K
) {
    int n_idx, m_idx;
    dense_mxf4_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, n_idx, m_idx);
    const int m_block = m_idx * 256;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;   // 0..3 -> 64 rows/warp (mi = 0..3)
    const int wn   = warp & 1;    // 0..1 -> 64 cols/warp (ni = 0..7)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    union alignas(16) ShMem {
        struct {
            uint32_t a[2][256][16];  // 32,768 B
            uint32_t b[2][128][16];  // 16,384 B
            uint32_t sa[2][256][2];  //  4,096 B
            uint32_t sb[2][128][2];  //  2,048 B
        } k;                         // 55,296 B total (54.0 KB <= 64 KB carveout!)
        __nv_bfloat16 y[128][136];   // 34,816 B (2-pass coalesced epilogue)
    };
    extern __shared__ __align__(16) uint8_t smem_raw[];
    ShMem& sh = *reinterpret_cast<ShMem*>(smem_raw);

    float dd[4][8][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            dd[mi][ni][0] = 0.0f;
            dd[mi][ni][1] = 0.0f;
            dd[mi][ni][2] = 0.0f;
            dd[mi][ni][3] = 0.0f;
        }
    }

    const int k_u32    = K >> 3;
    const int k_s8     = K >> 7;
    const int n_k128   = k_s8;
    const int stride64 = k_u32 << 6;
    const uint64_t* X_s64 = reinterpret_cast<const uint64_t*>(X_s1);
    const uint64_t* W_s64 = reinterpret_cast<const uint64_t*>(W_s1);

    const int r64   = tid >> 2;                      // 0..63
    const int c4    = (tid & 3) << 2;                // 0, 4, 8, 12
    const int sw_c4 = c4 ^ (((r64 >> 1) & 3) << 2);  // identical for r64 + 64*p
    const int mr0   = m_block + r64;
    const int nr0   = n_block + r64;

    const uint32_t pred_mask =
        ((mr0 < M)         ?   1u : 0u) |
        ((mr0 + 64 < M)    ?   2u : 0u) |
        ((mr0 + 128 < M)   ?   4u : 0u) |
        ((mr0 + 192 < M)   ?   8u : 0u) |
        ((nr0 < N)         ?  16u : 0u) |
        ((nr0 + 64 < N)    ?  32u : 0u) |
        ((m_block + tid < M) ? 64u : 0u) |
        ((tid < 128 && n_block + tid < N) ? 128u : 0u);

    const uint32_t* xp0  = X_q4  + static_cast<size_t>((pred_mask &   1u) ? mr0 : 0) * k_u32 + c4;
    const uint32_t* wp0  = W_q4  + static_cast<size_t>((pred_mask &  16u) ? nr0 : 0) * k_u32 + c4;
    const uint64_t* sp_a = X_s64 + static_cast<size_t>((pred_mask &  64u) ? (m_block + tid) : 0) * k_s8;
    const uint64_t* sp_b = W_s64 + static_cast<size_t>((pred_mask & 128u) ? (n_block + tid) : 0) * k_s8;

    auto issue_stage = [&](auto stage_tag, int k128) {
        constexpr int STAGE = decltype(stage_tag)::value;
        const int ku = k128 << 4;
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[STAGE][r64][sw_c4],       xp0 + ku,                                          (pred_mask &  1u) ? 16 : 0);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[STAGE][64 + r64][sw_c4],  xp0 + ku + ((pred_mask &  2u) ? stride64     : 0), (pred_mask &  2u) ? 16 : 0);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[STAGE][128 + r64][sw_c4], xp0 + ku + ((pred_mask &  4u) ? stride64 * 2 : 0), (pred_mask &  4u) ? 16 : 0);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.a[STAGE][192 + r64][sw_c4], xp0 + ku + ((pred_mask &  8u) ? stride64 * 3 : 0), (pred_mask &  8u) ? 16 : 0);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.b[STAGE][r64][sw_c4],       wp0 + ku,                                          (pred_mask & 16u) ? 16 : 0);
        mxf4_cp_async_cg_16_l2_256b_pred(&sh.k.b[STAGE][64 + r64][sw_c4],  wp0 + ku + ((pred_mask & 32u) ? stride64     : 0), (pred_mask & 32u) ? 16 : 0);
        mxf4_cp_async_ca_8_pred(&sh.k.sa[STAGE][tid][0], sp_a + k128, (pred_mask & 64u) ? 8 : 0);
        if (tid < 128) {
            mxf4_cp_async_ca_8_pred(&sh.k.sb[STAGE][tid][0], sp_b + k128, (pred_mask & 128u) ? 8 : 0);
        }
        cp_async_commit();
    };

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 64;
    const int n_wbase   = wn * 64;
    const int sa_off    = g + ((t & 1) << 3);

    auto load_a = [&](auto stage_tag, auto kh_tag, int mi, uint32_t (&a_dst)[4], uint32_t& sa_dst) {
        constexpr int STAGE = decltype(stage_tag)::value;
        constexpr int KH    = decltype(kh_tag)::value;
        const int a_lr = m_wbase + mi * 16 + (lane & 15);
        const int a_lc = ((KH << 3) + a_sub) ^ (((a_lr >> 1) & 3) << 2);
        const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.a[STAGE][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a_dst[0]), "=r"(a_dst[1]), "=r"(a_dst[2]), "=r"(a_dst[3]) : "r"(aa));
#else
        a_dst[0] = a_dst[1] = a_dst[2] = a_dst[3] = 0u;
#endif
        sa_dst = sh.k.sa[STAGE][m_wbase + mi * 16 + sa_off][KH];
    };

    auto load_b_pair = [&](auto stage_tag, auto kh_tag, int ni2,
                           uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
        constexpr int STAGE = decltype(stage_tag)::value;
        constexpr int KH    = decltype(kh_tag)::value;
        const int ni0  = ni2 * 2;
        const int b_lr = n_wbase + ni2 * 16 + b_row_off;
        const int b_lc = ((KH << 3) + b_sub) ^ (((b_lr >> 1) & 3) << 2);
        const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.b[STAGE][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
        b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
        sb0 = sh.k.sb[STAGE][n_wbase + ni0 * 8 + g][KH];
        sb1 = sh.k.sb[STAGE][n_wbase + (ni0 + 1) * 8 + g][KH];
    };

    auto compute_stage = [&](auto stage_tag) {
        uint32_t a[4][4];
        uint32_t sa[4];
        uint32_t b_buf[2][2][2];
        uint32_t sb_buf[2][2];

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            load_a(stage_tag, mxf4_stage_tag<0>{}, mi, a[mi], sa[mi]);
        }
        load_b_pair(stage_tag, mxf4_stage_tag<0>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);

        #pragma unroll
        for (int ni2 = 0; ni2 < 3; ++ni2) {
            const int cur_b = ni2 & 1;
            const int nxt_b = cur_b ^ 1;
            const int ni0   = ni2 * 2;
            load_b_pair(stage_tag, mxf4_stage_tag<0>{}, ni2 + 1, b_buf[nxt_b][0], b_buf[nxt_b][1], sb_buf[nxt_b][0], sb_buf[nxt_b][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni0], a[mi], b_buf[cur_b][0], sa[mi], sb_buf[cur_b][0]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni0 + 1], a[mi], b_buf[cur_b][1], sa[mi], sb_buf[cur_b][1]);
            }
        }

        load_b_pair(stage_tag, mxf4_stage_tag<1>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            mma_mxf4nvf4_m16n8k64(dd[mi][6], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
            mma_mxf4nvf4_m16n8k64(dd[mi][7], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);
            load_a(stage_tag, mxf4_stage_tag<1>{}, mi, a[mi], sa[mi]);
        }

        #pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
            const int cur_b = ni2 & 1;
            const int nxt_b = cur_b ^ 1;
            const int ni0   = ni2 * 2;
            if (ni2 < 3) {
                load_b_pair(stage_tag, mxf4_stage_tag<1>{}, ni2 + 1, b_buf[nxt_b][0], b_buf[nxt_b][1], sb_buf[nxt_b][0], sb_buf[nxt_b][1]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni0], a[mi], b_buf[cur_b][0], sa[mi], sb_buf[cur_b][0]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(dd[mi][ni0 + 1], a[mi], b_buf[cur_b][1], sa[mi], sb_buf[cur_b][1]);
            }
        }
    };

    issue_stage(mxf4_stage_tag<0>{}, 0);
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; k128 += 2) {
        if (k128 + 1 < n_k128) {
            issue_stage(mxf4_stage_tag<1>{}, k128 + 1);
        }
        compute_stage(mxf4_stage_tag<0>{});
        if (k128 + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();

            if (k128 + 2 < n_k128) {
                issue_stage(mxf4_stage_tag<0>{}, k128 + 2);
            }
            compute_stage(mxf4_stage_tag<1>{});
            if (k128 + 2 < n_k128) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const bool n_aligned8 = ((N & 7) == 0);
    const int ep_r0 = tid >> 4;        // 0..15
    const int ep_c  = (tid & 15) * 8;  // 0, 8, ..., 120

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        __syncthreads();
        if ((wm >> 1) == half) {
            const int local_wm = wm & 1;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0 = local_wm * 64 + mi * 16 + g;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int col = n_wbase + ni * 8 + t * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                        __floats2bfloat162_rn(dd[mi][ni][0] * s2, dd[mi][ni][1] * s2);
                    *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                        __floats2bfloat162_rn(dd[mi][ni][2] * s2, dd[mi][ni][3] * s2);
                }
            }
        }
        __syncthreads();

        const int m_half = m_block + half * 128;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int lr = ep_r0 + p * 16;
            const int mg = m_half + lr;
            if (mg < M) {
                const int ng = n_block + ep_c;
                if (n_aligned8 && (ng + 8 <= N)) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
                    mxf4_st_global_cs_u4(Y + static_cast<size_t>(mg) * N + ng, v);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (ng + j < N) {
                            Y[static_cast<size_t>(mg) * N + ng + j] = sh.y[lr][ep_c + j];
                        }
                    }
                }
            }
        }
    }
}

using Mxf4DenseTmaRaw1tFn = bool (*)(
    const uint32_t*, const uint8_t*, const uint32_t*, const uint8_t*, const float*,
    __nv_bfloat16*, int, int, int, cudaStream_t);

inline std::atomic<Mxf4DenseTmaRaw1tFn>& mxf4_dense_tma_raw_1t_hook() noexcept {
    static std::atomic<Mxf4DenseTmaRaw1tFn> fn{nullptr};
    return fn;
}

inline bool optc_qwen4_z6_dense_tma() noexcept {
    static const bool enabled = []() -> bool {
        const char* e = std::getenv("OPTC_QWEN4_Z6_DENSE_TMA");
        if (!e || !*e) return true;
        return std::atoi(e) != 0;
    }();
    return enabled;
}

inline void launch_mxf4_dense_prefill_1t_mode(
    const uint32_t* X_q4,
    const uint8_t*  X_s1,
    const uint32_t* W_q4,
    const uint8_t*  W_s1,
    const float*    W_s2,
    __nv_bfloat16*  Y,
    int M, int N, int K,
    int mode,
    cudaStream_t stream = nullptr
) {
    if (optc_qwen4_z6_dense_tma() && M >= 256 && K >= 512 && (K & 255) == 0) {
        if (auto* tma_fn = mxf4_dense_tma_raw_1t_hook().load(std::memory_order_acquire);
            tma_fn != nullptr && tma_fn(X_q4, X_s1, W_q4, W_s1, W_s2, Y, M, N, K, stream)) {
            return;
        }
    }
    if (mode == 7 && M >= 256) {
        constexpr size_t kY2SmemBytes = 55296;
        static const bool s_y2_attr_ok = []() -> bool {
            return cudaFuncSetAttribute(
                       mxf4_dense_prefill_1t_8w_bm256_bn128_bk128_2s_y2_kernel,
                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                       static_cast<int>(kY2SmemBytes)) == cudaSuccess;
        }();
        if (s_y2_attr_ok) {
            const dim3 grid_y2((N + 127) / 128, (M + 255) / 256);
            mxf4_dense_prefill_1t_8w_bm256_bn128_bk128_2s_y2_kernel<<<grid_y2, 256, kY2SmemBytes, stream>>>(
                X_q4, X_s1, W_q4, W_s1, W_s2, Y, M, N, K);
            return;
        }
    }
    const dim3 grid((N + 127) / 128, (M + 127) / 128);
    switch (mode) {
        case 1:
            mxf4_dense_prefill_1t_4w_bm128_bk64_3s_kernel<<<grid, 128, 0, stream>>>(
                X_q4, X_s1, W_q4, W_s1, W_s2, Y, M, N, K);
            break;
        case 2:
            mxf4_dense_prefill_1t_8w_bm128_bk64_3s_kernel<<<grid, 256, 0, stream>>>(
                X_q4, X_s1, W_q4, W_s1, W_s2, Y, M, N, K);
            break;
        case 3:
            mxf4_dense_prefill_1t_8w_bm128_bk128_2s_kernel<<<grid, 256, 0, stream>>>(
                X_q4, X_s1, W_q4, W_s1, W_s2, Y, M, N, K);
            break;
        case 4:
            mxf4_dense_prefill_1t_8w_bm128_bk128_2s_pipe_kernel<<<grid, 256, 0, stream>>>(
                X_q4, X_s1, W_q4, W_s1, W_s2, Y, M, N, K);
            break;
        case 5:
        case 7:
            mxf4_dense_prefill_1t_4w_bm128_bk128_2s_kernel<<<grid, 128, 0, stream>>>(
                X_q4, X_s1, W_q4, W_s1, W_s2, Y, M, N, K);
            break;
        case 6:
            // Note: BK=256 2-stage BM128xBN128 requires 139 KB SMEM (> 100 KB sm_120 limit); fall back to Cand C.
            mxf4_dense_prefill_1t_8w_bm128_bk128_2s_kernel<<<grid, 256, 0, stream>>>(
                X_q4, X_s1, W_q4, W_s1, W_s2, Y, M, N, K);
            break;
        case 0:
        default:
            mxf4_dense_prefill_1t_bm128_kernel<<<grid, 256, 0, stream>>>(
                X_q4, X_s1, W_q4, W_s1, W_s2, Y, M, N, K);
            break;
    }
}

// ============================================================================
// High-Occupancy T=1 NVFP4 Dense GEMV (`mxf4_dense_gemv_t1_kernel`)
//   - ZERO SMEM activation staging, ZERO in-loop __syncthreads()!
//   - Direct L1-cached BF16->FP16 activation load reused across `ROWS_PER_WP` (1 or 2) rows!
//   - Coalesced 128-bit `ldg_stream_u4` (evict_first) weight streams (2 rows in flight = 2x MLP!)
//   - Intra-CTA `K_WARPS` ({1, 2, 4}) splits K across warps so ALL Qwen4-35B shapes get 512..2560 CTAs!
// ============================================================================
__device__ __forceinline__ void load_bf16x16_to_h2(const __nv_bfloat16* ptr, __half2 (&out)[8]) {
    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(ptr));
    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(ptr + 8));
    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    out[0] = __float22half2_rn(__bfloat1622float2(b0[0]));
    out[1] = __float22half2_rn(__bfloat1622float2(b0[1]));
    out[2] = __float22half2_rn(__bfloat1622float2(b0[2]));
    out[3] = __float22half2_rn(__bfloat1622float2(b0[3]));
    out[4] = __float22half2_rn(__bfloat1622float2(b1[0]));
    out[5] = __float22half2_rn(__bfloat1622float2(b1[1]));
    out[6] = __float22half2_rn(__bfloat1622float2(b1[2]));
    out[7] = __float22half2_rn(__bfloat1622float2(b1[3]));
}

// ============================================================================
// Wave 5B3 Helpers: L1::no_allocate + L2::evict_first Streaming Loads,
// Coalesced float4 L2-cached CG Load, and Fused 4-Elem Blackwell E2M1 Quant
// ============================================================================
__device__ __forceinline__ uint4 ldg_stream_na_u4(const uint4* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint32_t ldg_stream_na_u32(const uint32_t* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint64_t ldg_stream_na_u64(const uint64_t* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u64 %0, [%1], %2;"
                 : "=l"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint16_t ldg_stream_na_u16(const uint16_t* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint8_t ldg_stream_na_u8(const uint8_t* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u8 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return static_cast<uint8_t>(v);
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float4 ldg_cg_f4(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ void stg_cg_f4(float* ptr, const float4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *reinterpret_cast<float4*>(ptr) = v;
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1x4_hw_nodeq(float v0, float v1, float v2, float v3) {
#if OPTC_HAS_HW_E2M1_CVT
    unsigned short packed_u16;
    asm("{ .reg .b8 __b0, __b1;                             \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1;        \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3;        \n"
        "  mov.b16 %0, {__b0, __b1};                       }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return static_cast<uint32_t>(packed_u16);
#else
    return quant_e2m1x2_hw_nodeq(v0, v1) | (quant_e2m1x2_hw_nodeq(v2, v3) << 8);
#endif
}

inline bool optc_use_w5b3_dense_v2() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W5B3_DENSE_V2");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

// Milestone 1: Exact BF16-Activation x NVFP4-Weight Decode TC Toggle (default true when decode_two_term==true;
// set OPTC_MXF4_DENSE_BF16_ACT=0 to fall back to 2-Term MXF4 activation quant decode for A/B!)
inline bool optc_use_mxf4_dense_bf16_act() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MXF4_DENSE_BF16_ACT");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

// Wave H2B: 1-Launch 2D-Grid Batched Exact BF16-Act x NVFP4 TC Prefill Toggle (default true;
// set OPTC_MXF4_BF16ACT_BATCHED=0 to fall back to serialized <=32-token decode chunks for A/B!)
inline bool optc_use_mxf4_bf16act_batched() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MXF4_BF16ACT_BATCHED");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

#ifndef OPTC_USE_W8A2_T32_HELPER_DEFINED
#define OPTC_USE_W8A2_T32_HELPER_DEFINED
inline bool optc_use_w8a2_t32() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W8A2_T32");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w8a2_dense() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w8a2_t32()) return false;
        const char* v = std::getenv("OPTC_W8A2_DENSE");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w8a2_hc() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w8a2_t32()) return false;
        const char* v = std::getenv("OPTC_W8A2_HC");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w8a2_moe() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w8a2_t32()) return false;
        const char* v = std::getenv("OPTC_W8A2_MOE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
#endif

#ifndef OPTC_USE_W10C_HELPERS_DEFINED
#define OPTC_USE_W10C_HELPERS_DEFINED
inline bool optc_use_w10c_shared_swiglu() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_W10C_SHARED_SWIGLU");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w10c_dense_preq() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_W10C_DENSE_PREQ");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w10c_hc_moe_fuse() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_W10C_HC_MOE_FUSE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w10c_qsa_s1() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_W10C_QSA_S1");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
#endif

template <int ROWS_PER_WP, int K_WARPS, bool U64_SINGLE_G16 = false, bool L1_NO_ALLOC = false>
__global__ __launch_bounds__(128, 6)
void mxf4_dense_gemv_t1_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [1, K] L1/L2-hot BF16
    const uint64_t*      __restrict__ W_q4,   // [N, K/16] NVFP4 E2M1
    const uint8_t*       __restrict__ W_s1,   // [N, K/16] UE4M3 g16
    const float*         __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y,      // [1, N] BF16
    int N, int K
) {
    static_assert(ROWS_PER_WP == 1 || ROWS_PER_WP == 2, "ROWS_PER_WP must be 1 or 2");
    static_assert(K_WARPS == 1 || K_WARPS == 2 || K_WARPS == 4, "K_WARPS must be 1, 2, or 4");
    constexpr int N_WP = 4 / K_WARPS;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int wp   = warp / K_WARPS; // 0 .. N_WP-1
    const int kw   = warp % K_WARPS; // 0 .. K_WARPS-1

    const int row0 = (blockIdx.x * N_WP + wp) * ROWS_PER_WP;
    const bool r0_ok = (row0 < N);
    const bool r1_ok = (ROWS_PER_WP == 2) && ((row0 + 1) < N);

    const int n_g16 = K >> 4;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (r0_ok) {
        const uint64_t* wr0 = W_q4 + static_cast<size_t>(row0) * n_g16;
        const uint8_t*  sr0 = W_s1 + static_cast<size_t>(row0) * n_g16;
        const uint64_t* wr1 = W_q4 + static_cast<size_t>(r1_ok ? (row0 + 1) : row0) * n_g16;
        const uint8_t*  sr1 = W_s1 + static_cast<size_t>(r1_ok ? (row0 + 1) : row0) * n_g16;

        if constexpr (U64_SINGLE_G16) {
            // 1 g16 group/lane (512 K-elems per warp iter -> 100% lane utilization on K=512!)
            const int stride_g = 32 * K_WARPS;
            for (int g = kw * 32 + lane; g < n_g16; g += stride_g) {
                const uint64_t q0 = L1_NO_ALLOC ? ldg_stream_na_u64(wr0 + g, l2_pol) : ldg_stream_u64(wr0 + g, l2_pol);
                const float s0    = decode_ue4m3(L1_NO_ALLOC ? ldg_stream_na_u8(sr0 + g, l2_pol) : ldg_stream_u8(sr0 + g, l2_pol));
                uint64_t q1 = 0ULL;
                float s1 = 0.0f;
                if constexpr (ROWS_PER_WP == 2) {
                    if (r1_ok) {
                        q1 = L1_NO_ALLOC ? ldg_stream_na_u64(wr1 + g, l2_pol) : ldg_stream_u64(wr1 + g, l2_pol);
                        s1 = decode_ue4m3(L1_NO_ALLOC ? ldg_stream_na_u8(sr1 + g, l2_pol) : ldg_stream_u8(sr1 + g, l2_pol));
                    }
                }
                __half2 xh[8], wh[8];
                load_bf16x16_to_h2(X_bf16 + g * 16, xh);
                decode_e2m1x16_to_h2(q0, wh);
                acc0 = fmaf(dot8_h2(wh, xh), s0, acc0);
                if constexpr (ROWS_PER_WP == 2) {
                    if (r1_ok) {
                        decode_e2m1x16_to_h2(q1, wh);
                        acc1 = fmaf(dot8_h2(wh, xh), s1, acc1);
                    }
                }
            }
        } else {
            // 2 g16 groups/lane via 128-bit `ldg_stream_u4` (1024 K-elems per warp iter!)
            const int stride_g = 64 * K_WARPS;
            for (int g0 = kw * 64 + lane * 2; g0 < n_g16; g0 += stride_g) {
                // Issue BOTH rows' 128-bit weight streams upfront for 2x memory-level parallelism!
                const uint4 w4_0     = L1_NO_ALLOC
                    ? ldg_stream_na_u4(reinterpret_cast<const uint4*>(wr0 + g0), l2_pol)
                    : ldg_stream_u4(reinterpret_cast<const uint4*>(wr0 + g0), l2_pol);
                const uint16_t s16_0 = L1_NO_ALLOC
                    ? ldg_stream_na_u16(reinterpret_cast<const uint16_t*>(sr0 + g0), l2_pol)
                    : ldg_stream_u16(reinterpret_cast<const uint16_t*>(sr0 + g0), l2_pol);
                uint4 w4_1{};
                uint16_t s16_1 = 0u;
                if constexpr (ROWS_PER_WP == 2) {
                    if (r1_ok) {
                        w4_1  = L1_NO_ALLOC
                            ? ldg_stream_na_u4(reinterpret_cast<const uint4*>(wr1 + g0), l2_pol)
                            : ldg_stream_u4(reinterpret_cast<const uint4*>(wr1 + g0), l2_pol);
                        s16_1 = L1_NO_ALLOC
                            ? ldg_stream_na_u16(reinterpret_cast<const uint16_t*>(sr1 + g0), l2_pol)
                            : ldg_stream_u16(reinterpret_cast<const uint16_t*>(sr1 + g0), l2_pol);
                    }
                }

                // Group 0: reuse X across both rows!
                __half2 xh[8], wh[8];
                load_bf16x16_to_h2(X_bf16 + g0 * 16, xh);
                decode_e2m1x16_u32pair_to_h2(w4_0.x, w4_0.y, wh);
                acc0 = fmaf(dot8_h2(wh, xh), decode_ue4m3(static_cast<uint8_t>(s16_0 & 0xFFu)), acc0);
                if constexpr (ROWS_PER_WP == 2) {
                    if (r1_ok) {
                        decode_e2m1x16_u32pair_to_h2(w4_1.x, w4_1.y, wh);
                        acc1 = fmaf(dot8_h2(wh, xh), decode_ue4m3(static_cast<uint8_t>(s16_1 & 0xFFu)), acc1);
                    }
                }

                // Group 1: reuse X across both rows!
                load_bf16x16_to_h2(X_bf16 + (g0 + 1) * 16, xh);
                decode_e2m1x16_u32pair_to_h2(w4_0.z, w4_0.w, wh);
                acc0 = fmaf(dot8_h2(wh, xh), decode_ue4m3(static_cast<uint8_t>(s16_0 >> 8)), acc0);
                if constexpr (ROWS_PER_WP == 2) {
                    if (r1_ok) {
                        decode_e2m1x16_u32pair_to_h2(w4_1.z, w4_1.w, wh);
                        acc1 = fmaf(dot8_h2(wh, xh), decode_ue4m3(static_cast<uint8_t>(s16_1 >> 8)), acc1);
                    }
                }
            }
        }
    }

    // Warp reduction
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        if constexpr (ROWS_PER_WP == 2) acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
    }

    if constexpr (K_WARPS == 1) {
        if (lane == 0 && r0_ok) {
            const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
            Y[row0] = __float2bfloat16(acc0 * s2);
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) Y[row0 + 1] = __float2bfloat16(acc1 * s2);
            }
        }
    } else {
        __shared__ float sh_kred[N_WP][ROWS_PER_WP][K_WARPS];
        if (lane == 0) {
            sh_kred[wp][0][kw] = acc0;
            if constexpr (ROWS_PER_WP == 2) sh_kred[wp][1][kw] = acc1;
        }
        __syncthreads();
        if (kw == 0 && lane == 0 && r0_ok) {
            const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
            float sum0 = sh_kred[wp][0][0];
            #pragma unroll
            for (int k = 1; k < K_WARPS; ++k) sum0 += sh_kred[wp][0][k];
            Y[row0] = __float2bfloat16(sum0 * s2);
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    float sum1 = sh_kred[wp][1][0];
                    #pragma unroll
                    for (int k = 1; k < K_WARPS; ++k) sum1 += sh_kred[wp][1][k];
                    Y[row0 + 1] = __float2bfloat16(sum1 * s2);
                }
            }
        }
    }
}

// ============================================================================
// Wave T2: Blackwell sm_120a Roofline T=1 NVFP4 Dense GEMV (`LDG.256` + L1-cached `s1` + 0B spills)
//   - 32B/lane `LDG.256` (`L1::no_allocate.L2::evict_first.L2::256B.v4.b64`) loads 64 K-elems/lane
//     = 2048 K-elems/warp in ONE single instruction!
//   - 4B/lane L1-cached `__ldg` (`L2::256B.u32`) loads 4 UE4M3 scales at once, decoded 2-at-a-time
//     via native `cvt.rn.f16x2.e4m3x2` (`F2FP`)!
//   - Toggle `OPTC_MXF4_T1_T2=0` for exact baseline fallback.
// ============================================================================
inline bool optc_use_mxf4_t1_t2() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MXF4_T1_T2");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

namespace mxf4_t2_io {

struct alignas(32) u32x8 {
    uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
};

__device__ __forceinline__ u32x8 ldg256_evict(const void* ptr) {
    u32x8 r;
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    r.x0 = static_cast<uint32_t>(q0);       r.x1 = static_cast<uint32_t>(q0 >> 32);
    r.x2 = static_cast<uint32_t>(q1);       r.x3 = static_cast<uint32_t>(q1 >> 32);
    r.x4 = static_cast<uint32_t>(q2);       r.x5 = static_cast<uint32_t>(q2 >> 32);
    r.x6 = static_cast<uint32_t>(q3);       r.x7 = static_cast<uint32_t>(q3 >> 32);
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p);
    const uint4 b = __ldg(p + 1);
    r.x0 = a.x; r.x1 = a.y; r.x2 = a.z; r.x3 = a.w;
    r.x4 = b.x; r.x5 = b.y; r.x6 = b.z; r.x7 = b.w;
#endif
    return r;
}

__device__ __forceinline__ u32x8 ldg256_l2(const void* ptr) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.nc.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    r.x0 = static_cast<uint32_t>(q0);       r.x1 = static_cast<uint32_t>(q0 >> 32);
    r.x2 = static_cast<uint32_t>(q1);       r.x3 = static_cast<uint32_t>(q1 >> 32);
    r.x4 = static_cast<uint32_t>(q2);       r.x5 = static_cast<uint32_t>(q2 >> 32);
    r.x6 = static_cast<uint32_t>(q3);       r.x7 = static_cast<uint32_t>(q3 >> 32);
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p);
    const uint4 b = __ldg(p + 1);
    r.x0 = a.x; r.x1 = a.y; r.x2 = a.z; r.x3 = a.w;
    r.x4 = b.x; r.x5 = b.y; r.x6 = b.z; r.x7 = b.w;
#endif
    return r;
}

__device__ __forceinline__ uint32_t ldg_s1_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float2 decode_ue4m3x2_f2(uint16_t raw2) {
    return optc::kernels::e4m3fnx2_to_f32x2(raw2);
}

__device__ __forceinline__ void load_bf16x16_ldg256_to_h2(const __nv_bfloat16* ptr, __half2 (&out)[8]) {
    const u32x8 xv = ldg256_l2(ptr);
    out[0] = __floats2half2_rn(__uint_as_float(xv.x0 << 16), __uint_as_float(xv.x0 & 0xFFFF0000u));
    out[1] = __floats2half2_rn(__uint_as_float(xv.x1 << 16), __uint_as_float(xv.x1 & 0xFFFF0000u));
    out[2] = __floats2half2_rn(__uint_as_float(xv.x2 << 16), __uint_as_float(xv.x2 & 0xFFFF0000u));
    out[3] = __floats2half2_rn(__uint_as_float(xv.x3 << 16), __uint_as_float(xv.x3 & 0xFFFF0000u));
    out[4] = __floats2half2_rn(__uint_as_float(xv.x4 << 16), __uint_as_float(xv.x4 & 0xFFFF0000u));
    out[5] = __floats2half2_rn(__uint_as_float(xv.x5 << 16), __uint_as_float(xv.x5 & 0xFFFF0000u));
    out[6] = __floats2half2_rn(__uint_as_float(xv.x6 << 16), __uint_as_float(xv.x6 & 0xFFFF0000u));
    out[7] = __floats2half2_rn(__uint_as_float(xv.x7 << 16), __uint_as_float(xv.x7 & 0xFFFF0000u));
}

} // namespace mxf4_t2_io

// T2 Reg-Reuse LDG.256 NVFP4 GEMV (ZERO SMEM for X, ZERO in-loop sync, 0B spills)
template <int WARPS, int ROWS_PER_WP, int K_WARPS>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 2 ? 12 : 6))
void mxf4_dense_gemv_t1_t2_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [1, K] BF16 (32B aligned)
    const uint64_t*      __restrict__ W_q4,   // [N, K/16] NVFP4 (32B aligned)
    const uint8_t*       __restrict__ W_s1,   // [N, K/16] UE4M3 g16 (4B aligned)
    const float*         __restrict__ W_s2,   // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y,      // [1, N] BF16
    int N, int K
) {
    static_assert(ROWS_PER_WP == 1 || ROWS_PER_WP == 2, "ROWS_PER_WP must be 1 or 2");
    static_assert((WARPS % K_WARPS) == 0, "WARPS must be divisible by K_WARPS");
    constexpr int N_WP = WARPS / K_WARPS;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wp   = warp / K_WARPS;
    const int kw   = warp % K_WARPS;

    const int row0   = (blockIdx.x * N_WP + wp) * ROWS_PER_WP;
    const bool r0_ok = (row0 < N);
    const bool r1_ok = (ROWS_PER_WP == 2) && ((row0 + 1) < N);

    const int n_g16 = K >> 4;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (r0_ok) {
        const uint64_t* wr0 = W_q4 + static_cast<size_t>(row0) * n_g16;
        const uint8_t*  sr0 = W_s1 + static_cast<size_t>(row0) * n_g16;
        const uint64_t* wr1 = W_q4 + static_cast<size_t>(r1_ok ? (row0 + 1) : row0) * n_g16;
        const uint8_t*  sr1 = W_s1 + static_cast<size_t>(r1_ok ? (row0 + 1) : row0) * n_g16;

        const int stride_g = 128 * K_WARPS;
        for (int g0 = kw * 128 + lane * 4; g0 < n_g16; g0 += stride_g) {
            const mxf4_t2_io::u32x8 w0 = mxf4_t2_io::ldg256_evict(wr0 + g0);
            const uint32_t s4_0        = mxf4_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(sr0 + g0));
            mxf4_t2_io::u32x8 w1{};
            uint32_t s4_1 = 0u;
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    w1   = mxf4_t2_io::ldg256_evict(wr1 + g0);
                    s4_1 = mxf4_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(sr1 + g0));
                }
            }

            const float2 sc0_lo = mxf4_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_0 & 0xFFFFu));
            const float2 sc0_hi = mxf4_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_0 >> 16));
            float2 sc1_lo = make_float2(0.0f, 0.0f), sc1_hi = make_float2(0.0f, 0.0f);
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    sc1_lo = mxf4_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_1 & 0xFFFFu));
                    sc1_hi = mxf4_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(s4_1 >> 16));
                }
            }

            __half2 xh[8], wh[8];
            // Group 0
            mxf4_t2_io::load_bf16x16_ldg256_to_h2(X_bf16 + g0 * 16, xh);
            decode_e2m1x16_u32pair_to_h2(w0.x0, w0.x1, wh);
            acc0 = fmaf(dot8_h2(wh, xh), sc0_lo.x, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                decode_e2m1x16_u32pair_to_h2(w1.x0, w1.x1, wh);
                acc1 = fmaf(dot8_h2(wh, xh), sc1_lo.x, acc1);
            }
            // Group 1
            mxf4_t2_io::load_bf16x16_ldg256_to_h2(X_bf16 + (g0 + 1) * 16, xh);
            decode_e2m1x16_u32pair_to_h2(w0.x2, w0.x3, wh);
            acc0 = fmaf(dot8_h2(wh, xh), sc0_lo.y, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                decode_e2m1x16_u32pair_to_h2(w1.x2, w1.x3, wh);
                acc1 = fmaf(dot8_h2(wh, xh), sc1_lo.y, acc1);
            }
            // Group 2
            mxf4_t2_io::load_bf16x16_ldg256_to_h2(X_bf16 + (g0 + 2) * 16, xh);
            decode_e2m1x16_u32pair_to_h2(w0.x4, w0.x5, wh);
            acc0 = fmaf(dot8_h2(wh, xh), sc0_hi.x, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                decode_e2m1x16_u32pair_to_h2(w1.x4, w1.x5, wh);
                acc1 = fmaf(dot8_h2(wh, xh), sc1_hi.x, acc1);
            }
            // Group 3
            mxf4_t2_io::load_bf16x16_ldg256_to_h2(X_bf16 + (g0 + 3) * 16, xh);
            decode_e2m1x16_u32pair_to_h2(w0.x6, w0.x7, wh);
            acc0 = fmaf(dot8_h2(wh, xh), sc0_hi.y, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                decode_e2m1x16_u32pair_to_h2(w1.x6, w1.x7, wh);
                acc1 = fmaf(dot8_h2(wh, xh), sc1_hi.y, acc1);
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        if constexpr (ROWS_PER_WP == 2) acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
    }

    if constexpr (K_WARPS == 1) {
        if (lane == 0 && r0_ok) {
            const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    *reinterpret_cast<__nv_bfloat162*>(Y + row0) = __floats2bfloat162_rn(acc0 * s2, acc1 * s2);
                } else {
                    Y[row0] = __float2bfloat16(acc0 * s2);
                }
            } else {
                Y[row0] = __float2bfloat16(acc0 * s2);
            }
        }
    } else {
        __shared__ float sh_kred[N_WP][ROWS_PER_WP][K_WARPS];
        if (lane == 0) {
            sh_kred[wp][0][kw] = acc0;
            if constexpr (ROWS_PER_WP == 2) sh_kred[wp][1][kw] = acc1;
        }
        __syncthreads();
        if (kw == 0 && lane == 0 && r0_ok) {
            const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
            float sum0 = sh_kred[wp][0][0];
            #pragma unroll
            for (int k = 1; k < K_WARPS; ++k) sum0 += sh_kred[wp][0][k];
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    float sum1 = sh_kred[wp][1][0];
                    #pragma unroll
                    for (int k = 1; k < K_WARPS; ++k) sum1 += sh_kred[wp][1][k];
                    *reinterpret_cast<__nv_bfloat162*>(Y + row0) = __floats2bfloat162_rn(sum0 * s2, sum1 * s2);
                } else {
                    Y[row0] = __float2bfloat16(sum0 * s2);
                }
            } else {
                Y[row0] = __float2bfloat16(sum0 * s2);
            }
        }
    }
}

// T2 Overlapped SMEM-X + LDG.256 NVFP4 GEMV (K == 2048 or K == 4096):
//   - Fires chunk-0 LDG.256 weights at cycle 0 BEFORE cooperative X BF16->FP16 staging!
//   - Converts X ONCE per CTA across WARPS * ROWS_PER_WP rows (4..16x fewer BF16->FP16 converts!)
//   - 0-bank-conflict LDS.128 layout `sh_x[chunk][g4][half][lane]` (4 KB for K=2048, 8 KB for K=4096!)
// Wave Z4b HC-1-PDL: default MoE-only (`OPTC_Z4B_PRODUCER_OUT_PDL=1`, -7.1 us, 0-bit exact);
// set `OPTC_Z4B_PRODUCER_OUT_PDL=2` to also enable opt-in MXF4/FP8 o_proj outgoing PDL.
inline bool optc_mxf4_z4b_producer_out_pdl() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_Z4B_PRODUCER_OUT_PDL");
        if (!v || !*v) return false;
        return std::atoi(v) >= 2;
    }();
    return enabled;
}

template <int K_FIXED, int WARPS, int ROWS_PER_WP, bool OUT_PDL = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 2 ? 10 : 6))
void mxf4_dense_gemv_t1_t2_smemx_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint64_t*      __restrict__ W_q4,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y,
    int N
) {
    static_assert(K_FIXED == 2048 || K_FIXED == 4096, "K_FIXED must be 2048 or 4096");
    static_assert(ROWS_PER_WP == 1 || ROWS_PER_WP == 2 || ROWS_PER_WP == 4, "ROWS_PER_WP in {1,2,4}");
    constexpr int K_CHUNKS = K_FIXED / 2048;
    constexpr int BLOCK_T  = WARPS * 32;
    constexpr int N_G16    = K_FIXED >> 4;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * WARPS + warp) * ROWS_PER_WP;

    // 1) Fire chunk-0 LDG.256 weight + L1-cached s1 loads FIRST at cycle 0 to hide HBM latency behind sh_x!
    mxf4_t2_io::u32x8 w0[ROWS_PER_WP];
    uint32_t s0[ROWS_PER_WP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) {
        const int row = row0 + r;
        if (row < N) {
            const size_t base = static_cast<size_t>(row) * N_G16 + lane * 4;
            w0[r] = mxf4_t2_io::ldg256_evict(W_q4 + base);
            s0[r] = mxf4_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(W_s1 + base));
        } else {
            w0[r] = {};
            s0[r] = 0u;
        }
    }

    // 2) Cooperatively convert X[0..K_FIXED-1] BF16->FP16 ONCE into bank-conflict-free SMEM!
    __shared__ uint4 sh_x[K_CHUNKS][4][2][32];
    constexpr int N_VEC16 = K_FIXED >> 4; // 128 for K=2048, 256 for K=4096
    for (int v16 = tid; v16 < N_VEC16; v16 += BLOCK_T) {
        __half2 xh[8];
        mxf4_t2_io::load_bf16x16_ldg256_to_h2(X_bf16 + v16 * 16, xh);
        const int chk  = v16 >> 7;
        const int loc  = v16 & 127;
        const int ln   = loc >> 2;
        const int g4   = loc & 3;
        sh_x[chk][g4][0][ln] = *reinterpret_cast<const uint4*>(&xh[0]);
        sh_x[chk][g4][1][ln] = *reinterpret_cast<const uint4*>(&xh[4]);
    }
    __syncthreads();

    float acc[ROWS_PER_WP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) acc[r] = 0.0f;

    auto consume_chunk = [&](int chk, const mxf4_t2_io::u32x8 (&wc)[ROWS_PER_WP], const uint32_t (&sc)[ROWS_PER_WP]) {
        float2 sc_lo[ROWS_PER_WP], sc_hi[ROWS_PER_WP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WP; ++r) {
            sc_lo[r] = mxf4_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sc[r] & 0xFFFFu));
            sc_hi[r] = mxf4_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sc[r] >> 16));
        }
        __half2 xh[8], wh[8];
        // g=0
        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[chk][0][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[chk][0][1][lane];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WP; ++r) {
            decode_e2m1x16_u32pair_to_h2(wc[r].x0, wc[r].x1, wh);
            acc[r] = fmaf(dot8_h2(wh, xh), sc_lo[r].x, acc[r]);
        }
        // g=1
        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[chk][1][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[chk][1][1][lane];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WP; ++r) {
            decode_e2m1x16_u32pair_to_h2(wc[r].x2, wc[r].x3, wh);
            acc[r] = fmaf(dot8_h2(wh, xh), sc_lo[r].y, acc[r]);
        }
        // g=2
        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[chk][2][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[chk][2][1][lane];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WP; ++r) {
            decode_e2m1x16_u32pair_to_h2(wc[r].x4, wc[r].x5, wh);
            acc[r] = fmaf(dot8_h2(wh, xh), sc_hi[r].x, acc[r]);
        }
        // g=3
        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[chk][3][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[chk][3][1][lane];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WP; ++r) {
            decode_e2m1x16_u32pair_to_h2(wc[r].x6, wc[r].x7, wh);
            acc[r] = fmaf(dot8_h2(wh, xh), sc_hi[r].y, acc[r]);
        }
    };

    if constexpr (K_CHUNKS == 2) {
        // Prefetch chunk 1 BEFORE consuming chunk 0 for 2x HBM overlap!
        mxf4_t2_io::u32x8 w1[ROWS_PER_WP];
        uint32_t s1[ROWS_PER_WP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WP; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const size_t base = static_cast<size_t>(row) * N_G16 + 128 + lane * 4;
                w1[r] = mxf4_t2_io::ldg256_evict(W_q4 + base);
                s1[r] = mxf4_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(W_s1 + base));
            } else {
                w1[r] = {};
                s1[r] = 0u;
            }
        }
        consume_chunk(0, w0, s0);
        consume_chunk(1, w1, s1);
    } else {
        consume_chunk(0, w0, s0);
    }

    // Wave Z4b HC-1-PDL: all W_q4/W_s1 HBM loads consumed -> overlap next ST0_WB_RMS launch + cold gamma!
    if constexpr (OUT_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], o);
        }
    }
    if (lane == 0 && row0 < N) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        if constexpr (ROWS_PER_WP == 1) {
            Y[row0] = __float2bfloat16(acc[0] * s2);
        } else {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WP; r += 2) {
                if (row0 + r + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(Y + row0 + r) =
                        __floats2bfloat162_rn(acc[r] * s2, acc[r + 1] * s2);
                } else if (row0 + r < N) {
                    Y[row0 + r] = __float2bfloat16(acc[r] * s2);
                }
            }
        }
    }
}

// T2 Round-5: 170-SM Wave-Balanced `LDG.256` + `sh_x` MXF4 GEMV (K == 4096 or 2048)
//   - Eliminates `512 = 3*170 + 2` (+33% 2-CTA tail wave) on `[2048, 4096]` (`gdn_out_proj`)!
//   - Supports `N_CTAS` in {340, 510, 680, 1020} with `K_WARPS` in {1, 2} (`WARPS` divisible by `K_WARPS`)!
template <int K_FIXED, int WARPS, int K_WARPS, int N_CTAS>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 4 ? 6 : 4))
void mxf4_dense_gemv_t1_t2_wb_smemx_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint64_t*      __restrict__ W_q4,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y,
    int N
) {
    static_assert(K_FIXED == 2048 || K_FIXED == 4096, "K_FIXED must be 2048 or 4096");
    static_assert(K_WARPS == 1 || (K_WARPS == 2 && K_FIXED == 4096), "K_WARPS=2 requires K_FIXED=4096");
    static_assert((WARPS % K_WARPS) == 0, "WARPS divisible by K_WARPS");
    constexpr int K_CHUNKS = K_FIXED / 2048;
    constexpr int BLOCK_T  = WARPS * 32;
    constexpr int N_G16    = K_FIXED >> 4;
    constexpr int ROWS_STEP = WARPS / K_WARPS;

    const int b = blockIdx.x;
    if (b >= N_CTAS) return;

    const int base_r  = N / N_CTAS;
    const int rem_r   = N - base_r * N_CTAS;
    const int r_start = (b < rem_r) ? (b * (base_r + 1)) : (rem_r * (base_r + 1) + (b - rem_r) * base_r);
    const int n_rows  = (b < rem_r) ? (base_r + 1) : base_r;
    if (n_rows <= 0) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wp   = warp / K_WARPS; // 0 .. ROWS_STEP - 1
    const int kw   = warp % K_WARPS; // 0 or 0..1

    // 1) Fire first-row chunk-0 (or kw) LDG.256 BEFORE staging sh_x!
    mxf4_t2_io::u32x8 w_cur{};
    uint32_t s_cur = 0u;
    const int row0 = r_start + wp;
    if (wp < n_rows) {
        const int g_off = (K_WARPS == 2 ? (kw * 128) : 0) + lane * 4;
        const size_t base = static_cast<size_t>(row0) * N_G16 + g_off;
        w_cur = mxf4_t2_io::ldg256_evict(W_q4 + base);
        s_cur = mxf4_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(W_s1 + base));
    }

    // 2) Cooperatively convert X[0..K_FIXED-1] BF16->FP16 ONCE per CTA!
    __shared__ uint4 sh_x[K_CHUNKS][4][2][32];
    __shared__ float sh_sk[ROWS_STEP][K_WARPS > 1 ? 2 : 1];
    constexpr int N_VEC16 = K_FIXED >> 4;
    for (int v16 = tid; v16 < N_VEC16; v16 += BLOCK_T) {
        __half2 xh[8];
        mxf4_t2_io::load_bf16x16_ldg256_to_h2(X_bf16 + v16 * 16, xh);
        const int chk = v16 >> 7;
        const int loc = v16 & 127;
        const int ln  = loc >> 2;
        const int g4  = loc & 3;
        sh_x[chk][g4][0][ln] = *reinterpret_cast<const uint4*>(&xh[0]);
        sh_x[chk][g4][1][ln] = *reinterpret_cast<const uint4*>(&xh[4]);
    }
    __syncthreads();

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;

    auto dot_chunk = [&](int chk, const mxf4_t2_io::u32x8& wc, uint32_t sc) -> float {
        const float2 sc_lo = mxf4_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sc & 0xFFFFu));
        const float2 sc_hi = mxf4_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sc >> 16));
        __half2 xh[8], wh[8];
        float a = 0.0f;
        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[chk][0][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[chk][0][1][lane];
        decode_e2m1x16_u32pair_to_h2(wc.x0, wc.x1, wh); a = dot8_h2(wh, xh) * sc_lo.x;
        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[chk][1][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[chk][1][1][lane];
        decode_e2m1x16_u32pair_to_h2(wc.x2, wc.x3, wh); a = fmaf(dot8_h2(wh, xh), sc_lo.y, a);
        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[chk][2][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[chk][2][1][lane];
        decode_e2m1x16_u32pair_to_h2(wc.x4, wc.x5, wh); a = fmaf(dot8_h2(wh, xh), sc_hi.x, a);
        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[chk][3][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[chk][3][1][lane];
        decode_e2m1x16_u32pair_to_h2(wc.x6, wc.x7, wh); a = fmaf(dot8_h2(wh, xh), sc_hi.y, a);
        return a;
    };

    for (int off = 0; off < n_rows; off += ROWS_STEP) {
        const int rl  = off + wp;
        const int row = r_start + rl;
        float acc = 0.0f;

        if constexpr (K_WARPS == 2) {
            mxf4_t2_io::u32x8 w_nxt{};
            uint32_t s_nxt = 0u;
            const int rl_n = off + ROWS_STEP + wp;
            if (rl_n < n_rows) {
                const size_t base_n = static_cast<size_t>(r_start + rl_n) * N_G16 + kw * 128 + lane * 4;
                w_nxt = mxf4_t2_io::ldg256_evict(W_q4 + base_n);
                s_nxt = mxf4_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(W_s1 + base_n));
            }
            if (rl < n_rows) acc = dot_chunk(kw, w_cur, s_cur);
            w_cur = w_nxt;
            s_cur = s_nxt;

            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
            if (lane == 0) sh_sk[wp][kw] = acc;
            __syncthreads();
            if (kw == 0 && lane == 0 && rl < n_rows) {
                Y[row] = __float2bfloat16((sh_sk[wp][0] + sh_sk[wp][1]) * s2);
            }
            if (off + ROWS_STEP < n_rows) __syncthreads();
        } else if constexpr (K_CHUNKS == 2) {
            mxf4_t2_io::u32x8 w1{};
            uint32_t s1 = 0u;
            if (rl < n_rows) {
                const size_t base1 = static_cast<size_t>(row) * N_G16 + 128 + lane * 4;
                w1 = mxf4_t2_io::ldg256_evict(W_q4 + base1);
                s1 = mxf4_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(W_s1 + base1));
            }
            if (rl < n_rows) acc = dot_chunk(0, w_cur, s_cur);
            // Prefetch next row chunk-0 BEFORE consuming chunk-1!
            const int rl_n = off + ROWS_STEP + wp;
            if (rl_n < n_rows) {
                const size_t base_n = static_cast<size_t>(r_start + rl_n) * N_G16 + lane * 4;
                w_cur = mxf4_t2_io::ldg256_evict(W_q4 + base_n);
                s_cur = mxf4_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(W_s1 + base_n));
            }
            if (rl < n_rows) acc += dot_chunk(1, w1, s1);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
            if (lane == 0 && rl < n_rows) Y[row] = __float2bfloat16(acc * s2);
        } else {
            mxf4_t2_io::u32x8 w_nxt{};
            uint32_t s_nxt = 0u;
            const int rl_n = off + ROWS_STEP + wp;
            if (rl_n < n_rows) {
                const size_t base_n = static_cast<size_t>(r_start + rl_n) * N_G16 + lane * 4;
                w_nxt = mxf4_t2_io::ldg256_evict(W_q4 + base_n);
                s_nxt = mxf4_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(W_s1 + base_n));
            }
            if (rl < n_rows) acc = dot_chunk(0, w_cur, s_cur);
            w_cur = w_nxt;
            s_cur = s_nxt;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
            if (lane == 0 && rl < n_rows) Y[row] = __float2bfloat16(acc * s2);
        }
    }
}

// T2 Round-3: K=4096 Split-K-Warp SMEM-X + LDG.256 (`K_WARPS=2`: 1x LDG.256/warp -> <=56 regs, 1024/2048 CTAs!)
template <int WARPS, int K_WARPS>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 2 ? 8 : 6))
void mxf4_dense_gemv_t1_t2_smemx_k4096_sk_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint64_t*      __restrict__ W_q4,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y,
    int N
) {
    static_assert(K_WARPS == 2 && (WARPS == 2 || WARPS == 4), "WARPS in {2,4}, K_WARPS == 2");
    constexpr int N_WP    = WARPS / 2;
    constexpr int BLOCK_T = WARPS * 32;
    constexpr int N_G16   = 256; // K == 4096

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wp   = warp >> 1;
    const int kw   = warp & 1;
    const int row  = blockIdx.x * N_WP + wp;

    // 1) Fire SINGLE LDG.256 + L1-cached s1 at cycle 0 BEFORE sh_x staging!
    mxf4_t2_io::u32x8 w{};
    uint32_t s = 0u;
    if (row < N) {
        const size_t base = static_cast<size_t>(row) * N_G16 + kw * 128 + lane * 4;
        w = mxf4_t2_io::ldg256_evict(W_q4 + base);
        s = mxf4_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(W_s1 + base));
    }

    // 2) Stage X[0..4095] BF16->FP16 into 8 KB SMEM (0 bank conflicts!)
    __shared__ uint4 sh_x[2][4][2][32];
    __shared__ float sh_kred[N_WP][2];
    for (int v16 = tid; v16 < 256; v16 += BLOCK_T) {
        __half2 xh[8];
        mxf4_t2_io::load_bf16x16_ldg256_to_h2(X_bf16 + v16 * 16, xh);
        const int chk = v16 >> 7;
        const int loc = v16 & 127;
        const int ln  = loc >> 2;
        const int g4  = loc & 3;
        sh_x[chk][g4][0][ln] = *reinterpret_cast<const uint4*>(&xh[0]);
        sh_x[chk][g4][1][ln] = *reinterpret_cast<const uint4*>(&xh[4]);
    }
    __syncthreads();

    float acc = 0.0f;
    if (row < N) {
        const float2 sc_lo = mxf4_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(s & 0xFFFFu));
        const float2 sc_hi = mxf4_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(s >> 16));
        __half2 xh[8], wh[8];

        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[kw][0][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[kw][0][1][lane];
        decode_e2m1x16_u32pair_to_h2(w.x0, w.x1, wh); acc = fmaf(dot8_h2(wh, xh), sc_lo.x, acc);

        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[kw][1][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[kw][1][1][lane];
        decode_e2m1x16_u32pair_to_h2(w.x2, w.x3, wh); acc = fmaf(dot8_h2(wh, xh), sc_lo.y, acc);

        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[kw][2][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[kw][2][1][lane];
        decode_e2m1x16_u32pair_to_h2(w.x4, w.x5, wh); acc = fmaf(dot8_h2(wh, xh), sc_hi.x, acc);

        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[kw][3][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[kw][3][1][lane];
        decode_e2m1x16_u32pair_to_h2(w.x6, w.x7, wh); acc = fmaf(dot8_h2(wh, xh), sc_hi.y, acc);
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) sh_kred[wp][kw] = acc;
    __syncthreads();
    if (kw == 0 && lane == 0 && row < N) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        Y[row] = __float2bfloat16((sh_kred[wp][0] + sh_kred[wp][1]) * s2);
    }
}

// T2 Round-2 Ultra-Low-Register Single-Shot `LDG.128` (`L1::no_allocate.L2::evict_first.L2::256B`)
// + L1-Cached `W_s1` (`uint16_t` -> `cvt.rn.f16x2.e4m3x2`) NVFP4 GEMV:
//   - Cuts register count to ~36-44 regs -> 100% Blackwell occupancy (48 warps/SM!)
//   - `K_WARPS=2` on K=2048 or `K_WARPS=4` on K=4096: 1 single `LDG.128` per warp, ZERO K-loop!
namespace mxf4_t2_io {
__device__ __forceinline__ uint4 ldg128_evict_256b(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}
} // namespace mxf4_t2_io

template <int WARPS, int ROWS_PER_WP, int K_WARPS>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 2 ? 16 : 8))
void mxf4_dense_gemv_t1_t2_ldg128_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint64_t*      __restrict__ W_q4,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y,
    int N, int K
) {
    static_assert(ROWS_PER_WP == 1 || ROWS_PER_WP == 2, "ROWS_PER_WP must be 1 or 2");
    static_assert((WARPS % K_WARPS) == 0, "WARPS divisible by K_WARPS");
    constexpr int N_WP = WARPS / K_WARPS;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wp   = warp / K_WARPS;
    const int kw   = warp % K_WARPS;

    const int row0   = (blockIdx.x * N_WP + wp) * ROWS_PER_WP;
    const bool r0_ok = (row0 < N);
    const bool r1_ok = (ROWS_PER_WP == 2) && ((row0 + 1) < N);

    const int n_g16 = K >> 4;
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (r0_ok) {
        const uint64_t* wr0 = W_q4 + static_cast<size_t>(row0) * n_g16;
        const uint8_t*  sr0 = W_s1 + static_cast<size_t>(row0) * n_g16;
        const uint64_t* wr1 = W_q4 + static_cast<size_t>(r1_ok ? (row0 + 1) : row0) * n_g16;
        const uint8_t*  sr1 = W_s1 + static_cast<size_t>(r1_ok ? (row0 + 1) : row0) * n_g16;

        const int stride_g = 64 * K_WARPS;
        for (int g0 = kw * 64 + lane * 2; g0 < n_g16; g0 += stride_g) {
            const uint4 w0    = mxf4_t2_io::ldg128_evict_256b(wr0 + g0, l2_pol);
            const uint16_t s0 = __ldg(reinterpret_cast<const uint16_t*>(sr0 + g0));
            uint4 w1{};
            uint16_t s1 = 0u;
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    w1 = mxf4_t2_io::ldg128_evict_256b(wr1 + g0, l2_pol);
                    s1 = __ldg(reinterpret_cast<const uint16_t*>(sr1 + g0));
                }
            }
            const float2 sc0 = mxf4_t2_io::decode_ue4m3x2_f2(s0);
            float2 sc1 = make_float2(0.0f, 0.0f);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) sc1 = mxf4_t2_io::decode_ue4m3x2_f2(s1);

            __half2 xh[8], wh[8];
            mxf4_t2_io::load_bf16x16_ldg256_to_h2(X_bf16 + g0 * 16, xh);
            decode_e2m1x16_u32pair_to_h2(w0.x, w0.y, wh);
            acc0 = fmaf(dot8_h2(wh, xh), sc0.x, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                decode_e2m1x16_u32pair_to_h2(w1.x, w1.y, wh);
                acc1 = fmaf(dot8_h2(wh, xh), sc1.x, acc1);
            }
            mxf4_t2_io::load_bf16x16_ldg256_to_h2(X_bf16 + (g0 + 1) * 16, xh);
            decode_e2m1x16_u32pair_to_h2(w0.z, w0.w, wh);
            acc0 = fmaf(dot8_h2(wh, xh), sc0.y, acc0);
            if constexpr (ROWS_PER_WP == 2) if (r1_ok) {
                decode_e2m1x16_u32pair_to_h2(w1.z, w1.w, wh);
                acc1 = fmaf(dot8_h2(wh, xh), sc1.y, acc1);
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        if constexpr (ROWS_PER_WP == 2) acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
    }

    if constexpr (K_WARPS == 1) {
        if (lane == 0 && r0_ok) {
            const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) *reinterpret_cast<__nv_bfloat162*>(Y + row0) = __floats2bfloat162_rn(acc0 * s2, acc1 * s2);
                else       Y[row0] = __float2bfloat16(acc0 * s2);
            } else {
                Y[row0] = __float2bfloat16(acc0 * s2);
            }
        }
    } else {
        __shared__ float sh_kred[N_WP][ROWS_PER_WP][K_WARPS];
        if (lane == 0) {
            sh_kred[wp][0][kw] = acc0;
            if constexpr (ROWS_PER_WP == 2) sh_kred[wp][1][kw] = acc1;
        }
        __syncthreads();
        if (kw == 0 && lane == 0 && r0_ok) {
            const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
            float sum0 = sh_kred[wp][0][0];
            #pragma unroll
            for (int k = 1; k < K_WARPS; ++k) sum0 += sh_kred[wp][0][k];
            if constexpr (ROWS_PER_WP == 2) {
                if (r1_ok) {
                    float sum1 = sh_kred[wp][1][0];
                    #pragma unroll
                    for (int k = 1; k < K_WARPS; ++k) sum1 += sh_kred[wp][1][k];
                    *reinterpret_cast<__nv_bfloat162*>(Y + row0) = __floats2bfloat162_rn(sum0 * s2, sum1 * s2);
                } else {
                    Y[row0] = __float2bfloat16(sum0 * s2);
                }
            } else {
                Y[row0] = __float2bfloat16(sum0 * s2);
            }
        }
    }
}

// ============================================================================
// Blackwell Native `mxf4nvf4.m16n8k64` Tensor Core + Split-K Decode Kernel (`T = 2..32`)
//   - Replaces slow SIMT decode for Tree-16 (`T=8/16`) & MoE-TiDAR (`T=32`)!
//   - `BM_W = 64` rows/CTA (4 warps x 16 rows/warp -> 4x X reuse, ZERO intra-CTA K-reduce SMEM!)
//   - `BK = 128` (2x `k64` per stage -> 2..16 MMAs per `__syncthreads()`!)
//   - Overlapped inline BF16 -> NVFP4 activation quantization directly into SMEM while `W` streams
//     via `cp.async.cg.16_stream` (L2 evict-first) -> ZERO separate quant launch!
//   - 0-way bank-conflict `[20]` SMEM stride!
//   - Self-resetting Split-K turnstile (`SK = gridDim.y`) -> 512..640 CTAs across 170 SMs!
//   - Supports BOTH `TWO_TERM = true` (~0.17% rel_L2 exact parity) and `TWO_TERM = false` (1-Term QAT)!
// ============================================================================
inline int mxf4_dense_pick_splitk(int N, int K) {
    const int n_tiles = (N + 63) / 64;
    const int n_k128  = K >> 7;
    if (n_tiles <= 0 || n_k128 <= 1) return 1;
    int sk = 1;
    while ((sk * 2) <= 16 && (sk * 2) <= n_k128 && (n_tiles * sk) < 512) {
        sk *= 2;
    }
    return sk;
}

inline size_t mxf4_dense_splitk_scratch_floats(int T, int N, int K) {
    const int n_tiles = (N + 63) / 64;
    const int sk = mxf4_dense_pick_splitk(N, K);
    return static_cast<size_t>(n_tiles) * static_cast<size_t>(sk) * static_cast<size_t>(T) * 64ULL;
}

template <int T_MAX, bool TWO_TERM = true>
__global__ __launch_bounds__(128, (T_MAX <= 16 ? 4 : 2))
void mxf4_dense_tc_decode_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,   // [T, K] BF16 (L2-hot!)
    const uint32_t*      __restrict__ W_q4,     // [N, K/8] NVFP4 E2M1
    const uint8_t*       __restrict__ W_s1,     // [N, K/16] UE4M3 g16
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y,        // [T, N] BF16
    float*               __restrict__ Y_part,   // [N/64, SK, T, 64] FP32 (nullable iff SK==1)
    uint32_t*            __restrict__ done_ctr, // [N/64] zero-init, self-resetting (nullable iff SK==1)
    int T, int N, int K
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int N_TILES = T_MAX / 8;

    const int n_tile  = blockIdx.x;
    const int n_block = n_tile * 64;
    if (n_block >= N) return;

    const int sk_id = blockIdx.y;
    const int SK    = gridDim.y;
    const int n_k128_total = K >> 7;
    const int k128_per_sk  = (n_k128_total + SK - 1) / SK;
    const int k128_start   = sk_id * k128_per_sk;
    const int k128_end     = min(n_k128_total, k128_start + k128_per_sk);

    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;    // 0..3 -> 16 rows each = 64 rows/CTA
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // `[20]` stride (80 B = 16 B aligned) gives exact 0-way bank conflict across all 32 lanes!
    __shared__ alignas(16) uint32_t sh_w[2][64][20];
    __shared__ alignas(16) uint32_t sh_sw[2][64][2];
    __shared__ alignas(16) uint32_t sh_x_hi[2][T_MAX][20];
    __shared__ alignas(16) uint32_t sh_sx_hi[2][T_MAX][2];
    __shared__ alignas(16) uint32_t sh_x_lo[TWO_TERM ? 2 : 1][TWO_TERM ? T_MAX : 1][TWO_TERM ? 20 : 1];
    __shared__ alignas(16) uint32_t sh_sx_lo[TWO_TERM ? 2 : 1][TWO_TERM ? T_MAX : 1][TWO_TERM ? 2 : 1];
    __shared__ int sh_is_last;

    float d_hi[N_TILES][4];
    float d_lo[TWO_TERM ? N_TILES : 1][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d_hi[nt][0] = d_hi[nt][1] = d_hi[nt][2] = d_hi[nt][3] = 0.0f;
        if constexpr (TWO_TERM) {
            d_lo[nt][0] = d_lo[nt][1] = d_lo[nt][2] = d_lo[nt][3] = 0.0f;
        }
    }

    const int k_u32 = K >> 3;
    const int k_s4  = K >> 6;
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_s1);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    const int r32   = tid >> 2;      // 0..31
    const int c4    = (tid & 3) * 4; // 0, 4, 8, 12
    const int rs    = tid >> 1;      // 0..63
    const int ks    = tid & 1;       // 0..1
    const int lane4 = tid & 3;
    const int grp_t = tid >> 2;      // 0..31 (32 g16 groups/pass across 128 threads)

    auto issue_w_and_quant_x = [&](int stage, int k128) {
        // 1) Fire async streaming DRAM loads for W[64, 128] FIRST so DRAM fetch hides inline X quant!
        const int k_base_u32 = k128 * 16 + c4;
        const int nr0 = n_block + r32;
        const int nr1 = n_block + 32 + r32;
        if (nr0 < N) cp_async_cg_16_stream(&sh_w[stage][r32][c4],      W_q4 + static_cast<size_t>(nr0) * k_u32 + k_base_u32, l2_pol);
        else         *reinterpret_cast<uint4*>(&sh_w[stage][r32][c4]) = make_uint4(0u, 0u, 0u, 0u);
        if (nr1 < N) cp_async_cg_16_stream(&sh_w[stage][32 + r32][c4], W_q4 + static_cast<size_t>(nr1) * k_u32 + k_base_u32, l2_pol);
        else         *reinterpret_cast<uint4*>(&sh_w[stage][32 + r32][c4]) = make_uint4(0u, 0u, 0u, 0u);
        cp_async_commit();

        const int nrs = n_block + rs;
        const int k_s = k128 * 2 + ks;
        sh_sw[stage][rs][ks] = (nrs < N) ? ldg_stream_u32(W_s32 + static_cast<size_t>(nrs) * k_s4 + k_s, l2_pol) : 0u;

        // 2) Inline BF16 -> 1-Term or 2-Term NVFP4 quantization of L2-hot X[T, 128] into SMEM!
        const int k_elem_base = k128 * 128;
        #pragma unroll
        for (int g_off = 0; g_off < T_MAX * 8; g_off += 32) {
            const int grp = g_off + grp_t;
            const int tok = grp >> 3; // warp-uniform!
            const int g8  = grp & 7;  // 0..7
            if (tok < T) {
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                    X_bf16 + static_cast<size_t>(tok) * K + k_elem_base + g8 * 16 + lane4 * 4));
                const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 f0 = __bfloat1622float2(b2[0]);
                const float2 f1 = __bfloat1622float2(b2[1]);

                float ax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
                ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));

                const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                const __nv_fp8_e4m3 fp8_hi(sc_raw);
                const float sc_hi  = static_cast<float>(fp8_hi);
                const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

                float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
                uint32_t b0_hi, b1_hi;
                if constexpr (TWO_TERM) {
                    b0_hi = quant_e2m1x2_hw(f0.x * inv_hi, f0.y * inv_hi, d00, d01);
                    b1_hi = quant_e2m1x2_hw(f1.x * inv_hi, f1.y * inv_hi, d10, d11);
                } else {
                    b0_hi = quant_e2m1x2_hw_nodeq(f0.x * inv_hi, f0.y * inv_hi);
                    b1_hi = quant_e2m1x2_hw_nodeq(f1.x * inv_hi, f1.y * inv_hi);
                }
                uint32_t p_hi = (b0_hi | (b1_hi << 8)) << ((lane4 & 1) * 16);
                p_hi |= __shfl_xor_sync(0xffffffffu, p_hi, 1, 2);
                const uint32_t o_hi = __shfl_xor_sync(0xffffffffu, p_hi, 2, 4);
                if (lane4 == 0) {
                    sh_x_hi[stage][tok][g8 * 2 + 0] = p_hi;
                    sh_x_hi[stage][tok][g8 * 2 + 1] = o_hi;
                    reinterpret_cast<uint8_t*>(&sh_sx_hi[stage][tok][0])[g8] =
                        (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
                }

                if constexpr (TWO_TERM) {
                    constexpr float kResScale = 16.0f;
                    const float r00 = (f0.x - d00 * sc_hi) * kResScale;
                    const float r01 = (f0.y - d01 * sc_hi) * kResScale;
                    const float r10 = (f1.x - d10 * sc_hi) * kResScale;
                    const float r11 = (f1.y - d11 * sc_hi) * kResScale;
                    float ar = fmaxf(fmaxf(fabsf(r00), fabsf(r01)), fmaxf(fabsf(r10), fabsf(r11)));
                    ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 2, 4));
                    ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 1, 4));

                    const float sc_lo_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                    const __nv_fp8_e4m3 fp8_lo(sc_lo_raw);
                    const float inv_lo = (ar > 0.0f) ? (1.0f / static_cast<float>(fp8_lo)) : 0.0f;

                    const uint32_t b0_lo = quant_e2m1x2_hw_nodeq(r00 * inv_lo, r01 * inv_lo);
                    const uint32_t b1_lo = quant_e2m1x2_hw_nodeq(r10 * inv_lo, r11 * inv_lo);
                    uint32_t p_lo = (b0_lo | (b1_lo << 8)) << ((lane4 & 1) * 16);
                    p_lo |= __shfl_xor_sync(0xffffffffu, p_lo, 1, 2);
                    const uint32_t o_lo = __shfl_xor_sync(0xffffffffu, p_lo, 2, 4);
                    if (lane4 == 0) {
                        sh_x_lo[stage][tok][g8 * 2 + 0] = p_lo;
                        sh_x_lo[stage][tok][g8 * 2 + 1] = o_lo;
                        reinterpret_cast<uint8_t*>(&sh_sx_lo[stage][tok][0])[g8] =
                            (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);
                    }
                }
            } else if (lane4 == 0) {
                sh_x_hi[stage][tok][g8 * 2 + 0] = 0u;
                sh_x_hi[stage][tok][g8 * 2 + 1] = 0u;
                reinterpret_cast<uint8_t*>(&sh_sx_hi[stage][tok][0])[g8] = 0u;
                if constexpr (TWO_TERM) {
                    sh_x_lo[stage][tok][g8 * 2 + 0] = 0u;
                    sh_x_lo[stage][tok][g8 * 2 + 1] = 0u;
                    reinterpret_cast<uint8_t*>(&sh_sx_lo[stage][tok][0])[g8] = 0u;
                }
            }
        }
    };

    if (k128_start < k128_end) {
        issue_w_and_quant_x(0, k128_start);

        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;

        for (int k128 = k128_start; k128 < k128_end; ++k128) {
            const int cur = (k128 - k128_start) & 1;
            const int nxt = cur ^ 1;
            if (k128 + 1 < k128_end) {
                issue_w_and_quant_x(nxt, k128 + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ko = kh * 8;
                const uint32_t a[4] = {
                    sh_w[cur][wr0][ko + t],     sh_w[cur][wr1][ko + t],
                    sh_w[cur][wr0][ko + 4 + t], sh_w[cur][wr1][ko + 4 + t]
                };
                const uint32_t sa = (t == 0) ? sh_sw[cur][wr0][kh] : ((t == 1) ? sh_sw[cur][wr1][kh] : 0u);

                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int tok = nt * 8 + g;
                    const uint32_t b_hi[2] = { sh_x_hi[cur][tok][ko + t], sh_x_hi[cur][tok][ko + 4 + t] };
                    const uint32_t sb_hi   = (t == 0) ? sh_sx_hi[cur][tok][kh] : 0u;
                    mma_mxf4nvf4_m16n8k64(d_hi[nt], a, b_hi, sa, sb_hi);
                    if constexpr (TWO_TERM) {
                        const uint32_t b_lo[2] = { sh_x_lo[cur][tok][ko + t], sh_x_lo[cur][tok][ko + 4 + t] };
                        const uint32_t sb_lo   = (t == 0) ? sh_sx_lo[cur][tok][kh] : 0u;
                        mma_mxf4nvf4_m16n8k64(d_lo[nt], a, b_lo, sa, sb_lo);
                    }
                }
            }
            __syncthreads();
        }
    }

    auto comb = [](float h, float l) -> float {
        if constexpr (TWO_TERM) return fmaf(l, 0.0625f, h);
        else return h;
    };

    const int r0_loc = warp * 16 + g;
    const int r1_loc = r0_loc + 8;

    if (SK == 1) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        const int row0 = n_block + r0_loc;
        const int row1 = n_block + r1_loc;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            if (row0 < N) {
                if (tk0 < T) Y[static_cast<size_t>(tk0) * N + row0] = __float2bfloat16(comb(d_hi[nt][0], d_lo[TWO_TERM ? nt : 0][0]) * s2);
                if (tk1 < T) Y[static_cast<size_t>(tk1) * N + row0] = __float2bfloat16(comb(d_hi[nt][1], d_lo[TWO_TERM ? nt : 0][1]) * s2);
            }
            if (row1 < N) {
                if (tk0 < T) Y[static_cast<size_t>(tk0) * N + row1] = __float2bfloat16(comb(d_hi[nt][2], d_lo[TWO_TERM ? nt : 0][2]) * s2);
                if (tk1 < T) Y[static_cast<size_t>(tk1) * N + row1] = __float2bfloat16(comb(d_hi[nt][3], d_lo[TWO_TERM ? nt : 0][3]) * s2);
            }
        }
        return;
    }

    // Split-K self-resetting turnstile (100% deterministic s=0..SK-1 reduction, CUDA-Graph safe!)
    const size_t part_base = (static_cast<size_t>(n_tile) * SK + sk_id) * static_cast<size_t>(T) * 64ULL;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int tk0 = nt * 8 + t * 2;
        const int tk1 = tk0 + 1;
        if (tk0 < T) {
            Y_part[part_base + static_cast<size_t>(tk0) * 64 + r0_loc] = comb(d_hi[nt][0], d_lo[TWO_TERM ? nt : 0][0]);
            Y_part[part_base + static_cast<size_t>(tk0) * 64 + r1_loc] = comb(d_hi[nt][2], d_lo[TWO_TERM ? nt : 0][2]);
        }
        if (tk1 < T) {
            Y_part[part_base + static_cast<size_t>(tk1) * 64 + r0_loc] = comb(d_hi[nt][1], d_lo[TWO_TERM ? nt : 0][1]);
            Y_part[part_base + static_cast<size_t>(tk1) * 64 + r1_loc] = comb(d_hi[nt][3], d_lo[TWO_TERM ? nt : 0][3]);
        }
    }
    __syncthreads();
    __threadfence();

    if (tid == 0) {
        const uint32_t prev = atomicAdd(&done_ctr[n_tile], 1u);
        if (prev == static_cast<uint32_t>(SK - 1)) {
            done_ctr[n_tile] = 0u;
            sh_is_last = 1;
        } else {
            sh_is_last = 0;
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const size_t tile_base = static_cast<size_t>(n_tile) * SK * static_cast<size_t>(T) * 64ULL;
    const size_t sk_stride = static_cast<size_t>(T) * 64ULL;
    const int total_out = T * 64;
    for (int idx = tid; idx < total_out; idx += 128) {
        const int r64 = idx & 63;
        const int tok = idx >> 6;
        const int row = n_block + r64;
        if (row < N) {
            float sum = 0.0f;
            const size_t off0 = tile_base + static_cast<size_t>(tok) * 64 + r64;
            for (int s = 0; s < SK; ++s) {
                sum += __ldcg(Y_part + off0 + static_cast<size_t>(s) * sk_stride);
            }
            Y[static_cast<size_t>(tok) * N + row] = __float2bfloat16(sum * s2);
        }
    }
}

// ============================================================================
// Wave 5B3: Optimized Blackwell `sm_120a` `mxf4nvf4.m16n8k64` Decode V2 Kernel (`T = 2..32`)
//   - Fixes ALL 6 baseline bottlenecks identified via `ptxas -v` + `cuobjdump -sass`:
//     1. 256T (`4 row-warps x 2 kh-warps`, `BM_W=64, BK=128`): HALVES inline X-quant passes
//        (`1 / 2 / 4` at `T=8 / 16 / 32`) AND doubles intra-CTA K-parallelism!
//     2. 100% branchless inline X-quant with single advancing pointer (`xp += 8*K`) + fused
//        `quant_e2m1x4_hw_nodeq`: eliminates ALL `BRA.DIV`/`BSYNC` stalls AND 24+ hoisted
//        `tok*K` address registers (T=32 1T drops from 116 regs -> ~64-72 regs!).
//     3. Eliminates `cp_async_cg_16_stream` (`L2::cache_hint` + runtime stage `sm_120a` bug):
//        uses register-pipelined 128-bit `L1::no_allocate + L2::evict_first` streaming loads
//        (`ldg_stream_na_u4`) so streaming `W` NEVER evicts L1-hot `X_bf16`!
//     4. Per-warp 1-stage XOR-swizzled `sh_w[8][16][8]` (4 KB, 0-way conflict, `__syncwarp()`)
//        + `ldmatrix.x4` for `W` + `ldmatrix.x2` for `X` + direct `ldg_stream_na_u32` for `W_s1`
//        -> ONLY ONE `__syncthreads()` per K128 iteration!
//     5. SMEM-unioned `sh_red[T_MAX][68]` (0-way conflict, 16B aligned) for intra-CTA `kh=0+1`
//        reduction + coalesced `float4` (`STG.128` / `ld.global.cg.v4.f32`) Split-K turnstile
//        + coalesced `uint2` (`4x BF16`, `STG.64`) output epilogue!
//     6. `mxf4_dense_pick_splitk_v2` targets `>= 320` CTAs (always `<=` baseline `SK` -> 100%
//        scratch-safe!), cutting `gdn_qkvz [10240,2048]` Split-K from 4 -> 2 (`2x` less `Y_part`)!
// ============================================================================
inline int mxf4_dense_pick_splitk_v2(int N, int K) {
    const int n_tiles = (N + 63) / 64;
    const int n_k128  = K >> 7;
    if (n_tiles <= 0 || n_k128 <= 1) return 1;
    int sk = 1;
    while ((sk * 2) <= 16 && (sk * 2) <= n_k128 && (n_tiles * sk) < 320) {
        sk *= 2;
    }
    return sk;
}

template <int T_MAX, bool TWO_TERM = false>
__global__ __launch_bounds__(256, (T_MAX <= 16 && !TWO_TERM) ? 4 : ((T_MAX == 32 && TWO_TERM) ? 2 : 3))
void mxf4_dense_tc_decode_v2_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,   // [T, K] BF16 (L1/L2-hot!)
    const uint32_t*      __restrict__ W_q4,     // [N, K/8] NVFP4 E2M1
    const uint8_t*       __restrict__ W_s1,     // [N, K/16] UE4M3 g16
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y,        // [T, N] BF16
    float*               __restrict__ Y_part,   // [N/64, SK, T, 64] FP32 (nullable iff SK==1)
    uint32_t*            __restrict__ done_ctr, // [N/64] zero-init, self-resetting (nullable iff SK==1)
    int T, int N, int K
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int N_TILES = T_MAX / 8;

    const int n_tile  = blockIdx.x;
    const int n_block = n_tile * 64;
    if (n_block >= N) return;

    const int sk_id        = blockIdx.y;
    const int SK           = gridDim.y;
    const int n_k128_total = K >> 7;
    const int k128_start   = (sk_id * n_k128_total) / SK;
    const int k128_end     = ((sk_id + 1) * n_k128_total) / SK;

    const int tid      = threadIdx.x; // 0..255 (8 warps)
    const int warp     = tid >> 5;    // 0..7
    const int lane     = tid & 31;    // 0..31
    const int row_warp = warp >> 1;   // 0..3 -> 16 rows each = 64 rows/CTA
    const int kh_warp  = warp & 1;    // 0..1 -> k=0..63 or k=64..127
    const int g        = lane >> 2;   // 0..7
    const int t        = lane & 3;    // 0..3

    union ShUnion {
        struct {
            alignas(16) uint32_t w[8][16][8]; // 4,096 B (per-warp 1-stage, XOR-swizzled, 0-way conflict!)
            alignas(16) uint32_t x_hi[2][T_MAX][16];
            alignas(16) uint32_t sx_hi[2][T_MAX][2];
            alignas(16) uint32_t x_lo[TWO_TERM ? 2 : 1][TWO_TERM ? T_MAX : 1][TWO_TERM ? 16 : 1];
            alignas(16) uint32_t sx_lo[TWO_TERM ? 2 : 1][TWO_TERM ? T_MAX : 1][TWO_TERM ? 2 : 1];
        } k;
        alignas(16) float red[T_MAX][68]; // 0-way bank conflict & 16B-aligned float4!
    };
    __shared__ ShUnion sh;
    __shared__ int sh_is_last;

    float d_hi[N_TILES][4];
    float d_lo[TWO_TERM ? N_TILES : 1][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d_hi[nt][0] = d_hi[nt][1] = d_hi[nt][2] = d_hi[nt][3] = 0.0f;
        if constexpr (TWO_TERM) {
            d_lo[nt][0] = d_lo[nt][1] = d_lo[nt][2] = d_lo[nt][3] = 0.0f;
        }
    }

    const int k_u32 = K >> 3;
    const int k_s4  = K >> 6;
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_s1);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    // Per-warp W streaming indices (1x ldg_stream_na_u4 + 1x predicated ldg_stream_na_u32 per K128!)
    const int row_warp_base = n_block + row_warp * 16;
    const int w_r16   = lane >> 1;        // 0..15
    const int w_c4    = (lane & 1) * 4;   // 0 or 4
    const int w_sw_c4 = w_c4 ^ (((w_r16 >> 2) & 1) << 2);
    const int w_row   = row_warp_base + w_r16;
    const bool w_ok   = (w_row < N);
    const uint32_t* w_row_ptr = W_q4 + static_cast<size_t>(w_ok ? w_row : 0) * k_u32 + kh_warp * 8 + w_c4;

    const int s_row = row_warp_base + g + (t & 1) * 8;
    const bool s_ok = (t < 2) && (s_row < N);
    const uint32_t* s_row_ptr = W_s32 + static_cast<size_t>(s_ok ? s_row : 0) * k_s4 + kh_warp;

    // ldmatrix.x4 address for W (constant across all K128 iterations!)
    const int w_lr = lane & 15;
    const int w_lc = ((lane >> 4) * 4) ^ (((w_lr >> 2) & 1) << 2);
    const uint32_t w_ldm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[warp][w_lr][w_lc]));

    // Inline X quant constants: 1 warp = 1 token per pass (8 tokens/pass across 256T!)
    const int g8           = g; // lane >> 2 (0..7)
    const int lane4        = t; // lane & 3  (0..3)
    const int x_col_base   = g8 * 16 + lane4 * 4;
    const int x_sw_col     = (g8 * 2) ^ ((warp & 3) << 2); // invariant across all p*8 + warp!
    const size_t x_stride8 = static_cast<size_t>(8) * static_cast<size_t>(K);

    // ldmatrix.x2 invariants for X (kh_warp * 8 + b_sub)
    const int b_sub  = ((lane >> 3) & 1) * 4;
    const int b_lr0  = lane & 7;
    const int b_lc   = (kh_warp * 8 + b_sub) ^ ((b_lr0 & 3) << 2);

    auto load_w_and_sa = [&](int k128, uint4& out_w, uint32_t& out_sa) {
        out_w  = w_ok ? ldg_stream_na_u4(reinterpret_cast<const uint4*>(w_row_ptr + k128 * 16), l2_pol)
                      : make_uint4(0u, 0u, 0u, 0u);
        out_sa = s_ok ? ldg_stream_na_u32(s_row_ptr + k128 * 2, l2_pol) : 0u;
    };

    auto transpose_w_to_a = [&](const uint4& w_vec, uint32_t (&a)[4]) {
        *reinterpret_cast<uint4*>(&sh.k.w[warp][w_r16][w_sw_c4]) = w_vec;
        __syncwarp();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(w_ldm_addr));
#else
        a[0] = a[1] = a[2] = a[3] = 0u;
#endif
    };

    auto quant_x_stage = [&](int stage, int k128) {
        const __nv_bfloat16* xp = X_bf16 + static_cast<size_t>(warp) * K + k128 * 128 + x_col_base;
        #pragma unroll
        for (int p = 0; p < N_TILES; ++p) {
            const int tok = p * 8 + warp;
            const uint2 raw = (tok < T)
                ? __ldg(reinterpret_cast<const uint2*>(xp))
                : make_uint2(0u, 0u);
            xp += x_stride8;

            // Bit-exact BF16 -> FP32 unpack (2 ops/pair instead of 3!)
            const float f00 = __uint_as_float(raw.x << 16);
            const float f01 = __uint_as_float(raw.x & 0xFFFF0000u);
            const float f10 = __uint_as_float(raw.y << 16);
            const float f11 = __uint_as_float(raw.y & 0xFFFF0000u);

            float ax = fmaxf(fmaxf(fabsf(f00), fabsf(f01)), fmaxf(fabsf(f10), fabsf(f11)));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));

            const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            const __nv_fp8_e4m3 fp8_hi(sc_raw);
            const float sc_hi  = static_cast<float>(fp8_hi);
            const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

            float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
            uint32_t hw16_hi;
            if constexpr (TWO_TERM) {
                const uint32_t b0_hi = quant_e2m1x2_hw(f00 * inv_hi, f01 * inv_hi, d00, d01);
                const uint32_t b1_hi = quant_e2m1x2_hw(f10 * inv_hi, f11 * inv_hi, d10, d11);
                hw16_hi = b0_hi | (b1_hi << 8);
            } else {
                hw16_hi = quant_e2m1x4_hw_nodeq(f00 * inv_hi, f01 * inv_hi, f10 * inv_hi, f11 * inv_hi);
            }

            uint32_t p_hi = hw16_hi << ((lane4 & 1) * 16);
            p_hi |= __shfl_xor_sync(0xffffffffu, p_hi, 1, 2);
            const uint32_t o_hi = __shfl_xor_sync(0xffffffffu, p_hi, 2, 4);
            if (lane4 == 0) {
                *reinterpret_cast<uint2*>(&sh.k.x_hi[stage][tok][x_sw_col]) = make_uint2(p_hi, o_hi);
                reinterpret_cast<uint8_t*>(&sh.k.sx_hi[stage][tok][0])[g8] =
                    (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
            }

            if constexpr (TWO_TERM) {
                constexpr float kResScale = 16.0f;
                const float r00 = (f00 - d00 * sc_hi) * kResScale;
                const float r01 = (f01 - d01 * sc_hi) * kResScale;
                const float r10 = (f10 - d10 * sc_hi) * kResScale;
                const float r11 = (f11 - d11 * sc_hi) * kResScale;
                float ar = fmaxf(fmaxf(fabsf(r00), fabsf(r01)), fmaxf(fabsf(r10), fabsf(r11)));
                ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 2, 4));
                ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 1, 4));

                const float sc_lo_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                const __nv_fp8_e4m3 fp8_lo(sc_lo_raw);
                const float inv_lo = (ar > 0.0f) ? (1.0f / static_cast<float>(fp8_lo)) : 0.0f;

                const uint32_t hw16_lo = quant_e2m1x4_hw_nodeq(r00 * inv_lo, r01 * inv_lo, r10 * inv_lo, r11 * inv_lo);
                uint32_t p_lo = hw16_lo << ((lane4 & 1) * 16);
                p_lo |= __shfl_xor_sync(0xffffffffu, p_lo, 1, 2);
                const uint32_t o_lo = __shfl_xor_sync(0xffffffffu, p_lo, 2, 4);
                if (lane4 == 0) {
                    *reinterpret_cast<uint2*>(&sh.k.x_lo[stage][tok][x_sw_col]) = make_uint2(p_lo, o_lo);
                    reinterpret_cast<uint8_t*>(&sh.k.sx_lo[stage][tok][0])[g8] =
                        (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);
                }
            }
        }
    };

    if (k128_start < k128_end) {
        // Prologue: fire W HBM fetch FIRST so DRAM latency hides initial X quant!
        uint4 w_reg;
        uint32_t sa_cur;
        load_w_and_sa(k128_start, w_reg, sa_cur);
        quant_x_stage(0, k128_start);
        uint32_t a_cur[4];
        transpose_w_to_a(w_reg, a_cur);
        __syncthreads();

        for (int k128 = k128_start; k128 < k128_end; ++k128) {
            const int cur = (k128 - k128_start) & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (k128 + 1 < k128_end);

            uint4 w_nxt{};
            uint32_t sa_nxt = 0u;
            if (has_next) {
                load_w_and_sa(k128 + 1, w_nxt, sa_nxt);
            }

            // Compute MMAs for `cur` while `w_nxt` streams from HBM!
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tok_s = nt * 8 + g;
                uint32_t b_hi[2];
                const uint32_t xb_hi = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.x_hi[cur][nt * 8 + b_lr0][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b_hi[0]), "=r"(b_hi[1]) : "r"(xb_hi));
#else
                b_hi[0] = b_hi[1] = 0u;
#endif
                const uint32_t sb_hi = (t == 0) ? sh.k.sx_hi[cur][tok_s][kh_warp] : 0u;
                mma_mxf4nvf4_m16n8k64(d_hi[nt], a_cur, b_hi, sa_cur, sb_hi);

                if constexpr (TWO_TERM) {
                    uint32_t b_lo[2];
                    const uint32_t xb_lo = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.k.x_lo[cur][nt * 8 + b_lr0][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b_lo[0]), "=r"(b_lo[1]) : "r"(xb_lo));
#else
                    b_lo[0] = b_lo[1] = 0u;
#endif
                    const uint32_t sb_lo = (t == 0) ? sh.k.sx_lo[cur][tok_s][kh_warp] : 0u;
                    mma_mxf4nvf4_m16n8k64(d_lo[nt], a_cur, b_lo, sa_cur, sb_lo);
                }
            }

            if (has_next) {
                quant_x_stage(nxt, k128 + 1);
                transpose_w_to_a(w_nxt, a_cur);
                sa_cur = sa_nxt;
                __syncthreads();
            }
        }
    }

    // Intra-CTA kh=0 + kh=1 reduction in unioned SMEM `sh.red[T_MAX][68]` (0-way bank conflict!)
    auto comb = [](float h, float l) -> float {
        if constexpr (TWO_TERM) return fmaf(l, 0.0625f, h);
        else return h;
    };

    const int r0_loc = row_warp * 16 + g;
    const int r1_loc = r0_loc + 8;

    __syncthreads();
    if (kh_warp == 0) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            sh.red[tk0][r0_loc] = comb(d_hi[nt][0], d_lo[TWO_TERM ? nt : 0][0]);
            sh.red[tk1][r0_loc] = comb(d_hi[nt][1], d_lo[TWO_TERM ? nt : 0][1]);
            sh.red[tk0][r1_loc] = comb(d_hi[nt][2], d_lo[TWO_TERM ? nt : 0][2]);
            sh.red[tk1][r1_loc] = comb(d_hi[nt][3], d_lo[TWO_TERM ? nt : 0][3]);
        }
    }
    __syncthreads();
    if (kh_warp == 1) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            sh.red[tk0][r0_loc] += comb(d_hi[nt][0], d_lo[TWO_TERM ? nt : 0][0]);
            sh.red[tk1][r0_loc] += comb(d_hi[nt][1], d_lo[TWO_TERM ? nt : 0][1]);
            sh.red[tk0][r1_loc] += comb(d_hi[nt][2], d_lo[TWO_TERM ? nt : 0][2]);
            sh.red[tk1][r1_loc] += comb(d_hi[nt][3], d_lo[TWO_TERM ? nt : 0][3]);
        }
    }
    __syncthreads();

    // Coalesced Epilogue: 256T = 16 tokens x 16 float4s (64 cols) per pass!
    const int c4_idx       = tid & 15; // 0..15 -> col = c4_idx * 4 (0..60)
    const int t_lane       = tid >> 4; // 0..15
    const int row_base_out = n_block + c4_idx * 4;
    const bool aligned_n4  = ((N & 3) == 0) && (row_base_out + 3 < N);

    if (SK == 1) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        #pragma unroll
        for (int t_off = 0; t_off < T_MAX; t_off += 16) {
            const int tok = t_off + t_lane;
            if (tok < T && row_base_out < N) {
                const float4 v = *reinterpret_cast<const float4*>(&sh.red[tok][c4_idx * 4]);
                if (aligned_n4) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x * s2, v.y * s2);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z * s2, v.w * s2);
                    uint2 pack;
                    pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                    pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                    *reinterpret_cast<uint2*>(Y + static_cast<size_t>(tok) * N + row_base_out) = pack;
                } else {
                    const float vals[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (row_base_out + j < N)
                            Y[static_cast<size_t>(tok) * N + row_base_out + j] = __float2bfloat16(vals[j] * s2);
                    }
                }
            }
        }
        return;
    }

    // Coalesced L2-bypass-L1 float4 Split-K write -> threadfence -> turnstile -> coalesced float4 reduction!
    const size_t part_base = (static_cast<size_t>(n_tile) * SK + sk_id) * static_cast<size_t>(T) * 64ULL;
    #pragma unroll
    for (int t_off = 0; t_off < T_MAX; t_off += 16) {
        const int tok = t_off + t_lane;
        if (tok < T) {
            const float4 v = *reinterpret_cast<const float4*>(&sh.red[tok][c4_idx * 4]);
            stg_cg_f4(Y_part + part_base + static_cast<size_t>(tok) * 64 + c4_idx * 4, v);
        }
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = atomicAdd(&done_ctr[n_tile], 1u);
        if (prev == static_cast<uint32_t>(SK - 1)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&done_ctr[n_tile]), "r"(0u) : "memory");
#else
            done_ctr[n_tile] = 0u;
#endif
            sh_is_last = 1;
        } else {
            sh_is_last = 0;
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const size_t tile_base = static_cast<size_t>(n_tile) * SK * static_cast<size_t>(T) * 64ULL;
    const size_t sk_stride = static_cast<size_t>(T) * 64ULL;
    #pragma unroll
    for (int t_off = 0; t_off < T_MAX; t_off += 16) {
        const int tok = t_off + t_lane;
        if (tok < T && row_base_out < N) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const size_t off0 = tile_base + static_cast<size_t>(tok) * 64 + c4_idx * 4;
            for (int s = 0; s < SK; ++s) {
                const float4 p = ldg_cg_f4(Y_part + off0 + static_cast<size_t>(s) * sk_stride);
                acc.x += p.x;
                acc.y += p.y;
                acc.z += p.z;
                acc.w += p.w;
            }
            if (aligned_n4) {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x * s2, acc.y * s2);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z * s2, acc.w * s2);
                uint2 pack;
                pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                *reinterpret_cast<uint2*>(Y + static_cast<size_t>(tok) * N + row_base_out) = pack;
            } else {
                const float vals[4] = {acc.x, acc.y, acc.z, acc.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row_base_out + j < N)
                        Y[static_cast<size_t>(tok) * N + row_base_out + j] = __float2bfloat16(vals[j] * s2);
                }
            }
        }
    }
}

// ============================================================================
// Wave 10C (WT-10C): Shape-Adaptive `BM_W=64` Pre-Quantized 1-Term `mxf4nvf4` Dense Decode
//   - Fixes BOTH Wave 8A2/9A bottlenecks:
//     1. Full `BM_W=64` weight reuse (256T = 4 row_warps x 2 kh_warps), 0 extra PreQ launches
//        (ONLY routed when `x_already_mxf4 == true` from HC Stage 3 or `shared_swiglu_mxf4_1t`!).
//     2. Shape-adaptive Split-K: `SK=1` for `N >= 8192` (`gdn_qkvz [10240]` = 160 CTAs,
//        `fused qsa_qkv [9216]` = 144 CTAs, `qsa_q_gate [8192]` = 128 CTAs — ZERO `Y_part`,
//        ZERO turnstile, ZERO reload!) and `SK=2..8` for `N <= 4096` (`>= 128..256` CTAs with
//        `>= 2` K128 iters/CTA for double-buffered W streaming!).
//   - Compile-time `SPLIT_K` dead-code-eliminates the entire Split-K epilogue when `SK == 1`.
//   - Parallel `X_q4` (threads 0..4*T_MAX-1) + `X_s1` (threads 128..128+2*T_MAX-1) L2 loads.
// ============================================================================
inline int mxf4_dense_pick_splitk_w10c_preq(int N, int K) {
    const int n_tiles = (N + 63) / 64;
    const int n_k128  = K >> 7;
    if (n_tiles <= 0 || n_k128 <= 1 || N >= 8192) return 1;
    int sk = 1;
    while ((sk * 2) <= 8 && (n_k128 / (sk * 2)) >= 2 && (n_tiles * sk) < 256) {
        sk *= 2;
    }
    return sk;
}

template <int T_MAX, bool SPLIT_K>
__global__ __launch_bounds__(256, (T_MAX <= 16) ? 4 : 3)
void mxf4_dense_tc_decode_v2_preq_kernel(
    const uint32_t* __restrict__ X_q4,     // [T, K/8] pre-quantized 1T E2M1 (L2-hot!)
    const uint8_t*  __restrict__ X_s1,     // [T, K/16] pre-quantized 1T UE4M3 g16
    const uint32_t* __restrict__ W_q4,     // [N, K/8] NVFP4 E2M1
    const uint8_t*  __restrict__ W_s1,     // [N, K/16] UE4M3 g16
    const float*    __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*  __restrict__ Y,        // [T, N] BF16
    float*          __restrict__ Y_part,   // [N/64, SK, T, 64] FP32 (unused if !SPLIT_K)
    uint32_t*       __restrict__ done_ctr, // [N/64] zero-init, self-resetting (unused if !SPLIT_K)
    int T, int N, int K
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int N_TILES = T_MAX / 8;

    const int n_tile  = static_cast<int>(blockIdx.x);
    const int n_block = n_tile * 64;
    if (n_block >= N) return;

    const int n_k128_total = K >> 7;
    const int sk_id        = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int SK           = SPLIT_K ? static_cast<int>(gridDim.y)  : 1;
    const int k128_start   = SPLIT_K ? ((sk_id * n_k128_total) / SK) : 0;
    const int k128_end     = SPLIT_K ? (((sk_id + 1) * n_k128_total) / SK) : n_k128_total;

    const int tid      = threadIdx.x; // 0..255 (8 warps)
    const int warp     = tid >> 5;    // 0..7
    const int lane     = tid & 31;    // 0..31
    const int row_warp = warp >> 1;   // 0..3 -> 16 rows each = 64 rows/CTA
    const int kh_warp  = warp & 1;    // 0..1 -> k=0..63 or k=64..127
    const int g        = lane >> 2;   // 0..7
    const int t        = lane & 3;    // 0..3

    union ShUnion {
        struct {
            alignas(16) uint32_t w[8][16][8];      // 4,096 B (per-warp 1-stage, XOR-swizzled, 0-way conflict!)
            alignas(16) uint32_t x[2][T_MAX][16];  // 4,096 B @ T_MAX=32
            alignas(16) uint32_t sx[2][T_MAX][2];  //   512 B @ T_MAX=32
        } k;
        alignas(16) float red[T_MAX][68];          // 8,704 B @ T_MAX=32 (0-way bank conflict, 16B aligned!)
    };
    __shared__ ShUnion sh;
    __shared__ int sh_is_last;

    float d_acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d_acc[nt][0] = d_acc[nt][1] = d_acc[nt][2] = d_acc[nt][3] = 0.0f;
    }

    const int k_u32 = K >> 3;
    const int k_s4  = K >> 6;
    const uint32_t* X_s32 = reinterpret_cast<const uint32_t*>(X_s1);
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_s1);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    // Per-warp W streaming indices (1x ldg_stream_na_u4 + 1x predicated ldg_stream_na_u32 per K128!)
    const int row_warp_base = n_block + row_warp * 16;
    const int w_r16   = lane >> 1;
    const int w_c4    = (lane & 1) * 4;
    const int w_sw_c4 = w_c4 ^ (((w_r16 >> 2) & 1) << 2);
    const int w_row   = row_warp_base + w_r16;
    const bool w_ok   = (w_row < N);
    const uint32_t* w_row_ptr = W_q4 + static_cast<size_t>(w_ok ? w_row : 0) * k_u32 + kh_warp * 8 + w_c4;

    const int s_row = row_warp_base + g + (t & 1) * 8;
    const bool s_ok = (t < 2) && (s_row < N);
    const uint32_t* s_row_ptr = W_s32 + static_cast<size_t>(s_ok ? s_row : 0) * k_s4 + kh_warp;

    const int w_lr = lane & 15;
    const int w_lc = ((lane >> 4) * 4) ^ (((w_lr >> 2) & 1) << 2);
    const uint32_t w_ldm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[warp][w_lr][w_lc]));

    // Parallel pre-quantized X L2 loads:
    //   - Warps 0..3 (tid < 4*T_MAX): X_q4 (1 uint4 per thread, XOR-swizzled)
    //   - Warps 4..5 (tid in [128, 128+2*T_MAX)): X_s1 (1 uint32 per thread)
    const int x_tok   = tid >> 2;
    const int x_c4    = (tid & 3) * 4;
    const int x_sw_c4 = x_c4 ^ ((x_tok & 3) << 2);
    const bool x_ok   = (x_tok < T);
    const uint32_t* x_row_ptr = X_q4 + static_cast<size_t>(x_ok ? x_tok : 0) * k_u32 + x_c4;

    const int tid_s  = tid - 128;
    const int xs_tok = tid_s >> 1;
    const int xs_kh  = tid_s & 1;
    const bool xs_active = (tid >= 128) && (xs_tok < T_MAX);
    const bool xs_ok     = xs_active && (xs_tok < T);
    const uint32_t* xs_row_ptr = X_s32 + static_cast<size_t>(xs_ok ? xs_tok : 0) * k_s4 + xs_kh;

    // ldmatrix.x2 invariants for X
    const int b_sub = ((lane >> 3) & 1) * 4;
    const int b_lr0 = lane & 7;
    const int b_lc  = (kh_warp * 8 + b_sub) ^ ((b_lr0 & 3) << 2);

    auto load_w_and_sa = [&](int k128, uint4& out_w, uint32_t& out_sa) {
        out_w  = w_ok ? ldg_stream_na_u4(reinterpret_cast<const uint4*>(w_row_ptr + k128 * 16), l2_pol)
                      : make_uint4(0u, 0u, 0u, 0u);
        out_sa = s_ok ? ldg_stream_na_u32(s_row_ptr + k128 * 2, l2_pol) : 0u;
    };

    auto transpose_w_to_a = [&](const uint4& w_vec, uint32_t (&a)[4]) {
        *reinterpret_cast<uint4*>(&sh.k.w[warp][w_r16][w_sw_c4]) = w_vec;
        __syncwarp();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(w_ldm_addr));
#else
        a[0] = a[1] = a[2] = a[3] = 0u;
#endif
    };

    auto load_x_stage = [&](int stage, int k128) {
        if (x_tok < T_MAX) {
            const uint4 xv = x_ok
                ? __ldg(reinterpret_cast<const uint4*>(x_row_ptr + k128 * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.k.x[stage][x_tok][x_sw_c4]) = xv;
        }
        if (xs_active) {
            sh.k.sx[stage][xs_tok][xs_kh] = xs_ok
                ? __ldg(xs_row_ptr + k128 * 2)
                : 0u;
        }
    };

    if (k128_start < k128_end) {
        uint4 w_reg;
        uint32_t sa_cur;
        load_w_and_sa(k128_start, w_reg, sa_cur);
        load_x_stage(0, k128_start);
        uint32_t a_cur[4];
        transpose_w_to_a(w_reg, a_cur);
        __syncthreads();

        for (int k128 = k128_start; k128 < k128_end; ++k128) {
            const int cur = (k128 - k128_start) & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (k128 + 1 < k128_end);

            uint4 w_nxt{};
            uint32_t sa_nxt = 0u;
            if (has_next) {
                load_w_and_sa(k128 + 1, w_nxt, sa_nxt);
            }

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tok_s = nt * 8 + g;
                uint32_t b_hi[2];
                const uint32_t xb_hi = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.x[cur][nt * 8 + b_lr0][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b_hi[0]), "=r"(b_hi[1]) : "r"(xb_hi));
#else
                b_hi[0] = b_hi[1] = 0u;
#endif
                const uint32_t sb_hi = (t == 0) ? sh.k.sx[cur][tok_s][kh_warp] : 0u;
                mma_mxf4nvf4_m16n8k64(d_acc[nt], a_cur, b_hi, sa_cur, sb_hi);
            }

            if (has_next) {
                load_x_stage(nxt, k128 + 1);
                transpose_w_to_a(w_nxt, a_cur);
                sa_cur = sa_nxt;
                __syncthreads();
            }
        }
    }

    // Intra-CTA kh=0 + kh=1 reduction in unioned SMEM `sh.red[T_MAX][68]`
    const int r0_loc = row_warp * 16 + g;
    const int r1_loc = r0_loc + 8;

    __syncthreads();
    if (kh_warp == 0) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            sh.red[tk0][r0_loc] = d_acc[nt][0];
            sh.red[tk1][r0_loc] = d_acc[nt][1];
            sh.red[tk0][r1_loc] = d_acc[nt][2];
            sh.red[tk1][r1_loc] = d_acc[nt][3];
        }
    }
    __syncthreads();
    if (kh_warp == 1) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            sh.red[tk0][r0_loc] += d_acc[nt][0];
            sh.red[tk1][r0_loc] += d_acc[nt][1];
            sh.red[tk0][r1_loc] += d_acc[nt][2];
            sh.red[tk1][r1_loc] += d_acc[nt][3];
        }
    }
    __syncthreads();

    // Coalesced Epilogue: 256T = 16 tokens x 16 float4s (64 cols) per pass!
    const int c4_idx       = tid & 15;
    const int t_lane       = tid >> 4;
    const int row_base_out = n_block + c4_idx * 4;
    const bool aligned_n4  = ((N & 3) == 0) && (row_base_out + 3 < N);

    if constexpr (!SPLIT_K) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        #pragma unroll
        for (int t_off = 0; t_off < T_MAX; t_off += 16) {
            const int tok = t_off + t_lane;
            if (tok < T && row_base_out < N) {
                const float4 v = *reinterpret_cast<const float4*>(&sh.red[tok][c4_idx * 4]);
                if (aligned_n4) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x * s2, v.y * s2);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z * s2, v.w * s2);
                    uint2 pack;
                    pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                    pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                    *reinterpret_cast<uint2*>(Y + static_cast<size_t>(tok) * N + row_base_out) = pack;
                } else {
                    const float vals[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (row_base_out + j < N)
                            Y[static_cast<size_t>(tok) * N + row_base_out + j] = __float2bfloat16(vals[j] * s2);
                    }
                }
            }
        }
    } else {
        const size_t part_base = (static_cast<size_t>(n_tile) * SK + sk_id) * static_cast<size_t>(T) * 64ULL;
        #pragma unroll
        for (int t_off = 0; t_off < T_MAX; t_off += 16) {
            const int tok = t_off + t_lane;
            if (tok < T) {
                const float4 v = *reinterpret_cast<const float4*>(&sh.red[tok][c4_idx * 4]);
                stg_cg_f4(Y_part + part_base + static_cast<size_t>(tok) * 64 + c4_idx * 4, v);
            }
        }
        __threadfence();
        __syncthreads();

        if (tid == 0) {
            const uint32_t prev = atomicAdd(&done_ctr[n_tile], 1u);
            if (prev == static_cast<uint32_t>(SK - 1)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&done_ctr[n_tile]), "r"(0u) : "memory");
#else
                done_ctr[n_tile] = 0u;
#endif
                sh_is_last = 1;
            } else {
                sh_is_last = 0;
            }
        }
        __syncthreads();
        if (!sh_is_last) return;

        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        const size_t tile_base = static_cast<size_t>(n_tile) * SK * static_cast<size_t>(T) * 64ULL;
        const size_t sk_stride = static_cast<size_t>(T) * 64ULL;
        #pragma unroll
        for (int t_off = 0; t_off < T_MAX; t_off += 16) {
            const int tok = t_off + t_lane;
            if (tok < T && row_base_out < N) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const size_t off0 = tile_base + static_cast<size_t>(tok) * 64 + c4_idx * 4;
                for (int s = 0; s < SK; ++s) {
                    const float4 p = ldg_cg_f4(Y_part + off0 + static_cast<size_t>(s) * sk_stride);
                    acc.x += p.x;
                    acc.y += p.y;
                    acc.z += p.z;
                    acc.w += p.w;
                }
                if (aligned_n4) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x * s2, acc.y * s2);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z * s2, acc.w * s2);
                    uint2 pack;
                    pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                    pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                    *reinterpret_cast<uint2*>(Y + static_cast<size_t>(tok) * N + row_base_out) = pack;
                } else {
                    const float vals[4] = {acc.x, acc.y, acc.z, acc.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (row_base_out + j < N)
                            Y[static_cast<size_t>(tok) * N + row_base_out + j] = __float2bfloat16(vals[j] * s2);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Wave 8A2 (WT-8A2): Pre-Quantized `T = 2..32` 1-Term `mxf4nvf4` Dense Decode
//   - Eliminates 160-512x redundant inline X-quantization per dense GEMM!
//   - `mxf4_quant_x_1t_small_t_kernel`: tiny 32-64 CTA zero-division 1T quantizer
//     (skipped completely when `x_already_mxf4 == true` from HC-Up emit_mxf4!).
//   - `mxf4_dense_tc_t32_preq_kernel<T_MAX>`: `BM_W=32, BK=128`, 128 threads (4 warps),
//     <= 56 regs (6-8 CTAs/SM, 0 B spills), 6.5 KB SMEM, `SK <= 4` (`SK=1` on N>=5120 ->
//     0 B `Y_part` on `gdn_qkvz`/`qsa_q_gate`, 4x less `Y_part` on `gdn_out`/`qsa_o`/`qsa_kv`!).
//   - Packs two 16-bit turnstile counters per `done_ctr[n_tile >> 1]` word so existing
//     `(max_N + 63) / 64` `done_ctr` buffers are 100% safe without extra allocations!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void mxf4_quant_x_1t_small_t_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, K] BF16 (K % 16 == 0)
    uint32_t*            __restrict__ X_q4,  // [T, K/8] packed E2M1 nibbles
    uint8_t*             __restrict__ X_s1,  // [T, K/16] UE4M3 g16 scales
    int T, int K
) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= T) return;

    const int n_g16     = K >> 4;
    const int chunk_id  = static_cast<int>(blockIdx.y);
    const int n_chunks  = static_cast<int>(gridDim.y);
    const int g_beg     = (chunk_id * n_g16) / n_chunks;
    const int g_end     = ((chunk_id + 1) * n_g16) / n_chunks;
    const int g_local   = threadIdx.x >> 2; // 0..63
    const int lane4     = threadIdx.x & 3;  // 0..3

    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * K;
    uint32_t*            q_row = X_q4 + static_cast<size_t>(tok) * (K >> 3);
    uint8_t*             s_row = X_s1 + static_cast<size_t>(tok) * n_g16;

    for (int g = g_beg + g_local; g < g_end; g += 64) {
        const unsigned act_mask = __activemask();
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x_row + g * 16 + lane4 * 4));
        const float f00 = __uint_as_float(raw.x << 16);
        const float f01 = __uint_as_float(raw.x & 0xFFFF0000u);
        const float f10 = __uint_as_float(raw.y << 16);
        const float f11 = __uint_as_float(raw.y & 0xFFFF0000u);

        float ax = fmaxf(fmaxf(fabsf(f00), fabsf(f01)), fmaxf(fabsf(f10), fabsf(f11)));
        ax = fmaxf(ax, __shfl_xor_sync(act_mask, ax, 2, 4));
        ax = fmaxf(ax, __shfl_xor_sync(act_mask, ax, 1, 4));

        const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        const __nv_fp8_e4m3 fp8(sc_raw);
        const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

        const uint32_t hw16 = quant_e2m1x4_hw_nodeq(f00 * inv_sc, f01 * inv_sc, f10 * inv_sc, f11 * inv_sc);
        uint32_t pack32 = hw16 << ((lane4 & 1) * 16);
        pack32 |= __shfl_xor_sync(act_mask, pack32, 1, 2);
        const uint32_t other32 = __shfl_xor_sync(act_mask, pack32, 2, 4);

        if (lane4 == 0) {
            *reinterpret_cast<uint2*>(q_row + g * 2) = make_uint2(pack32, other32);
            s_row[g] = (ax > 0.0f) ? fp8.__x : static_cast<uint8_t>(0);
        }
    }
}

inline int mxf4_dense_pick_splitk_preq(int N, int K) {
    const int n_tiles = (N + 31) / 32;
    const int n_k128  = K >> 7;
    if (n_tiles <= 0 || n_k128 <= 1) return 1;
    int sk = 1;
    while ((sk * 2) <= 4 && (n_k128 / (sk * 2)) >= 2 && (n_tiles * sk) < 170) {
        sk *= 2;
    }
    return sk;
}

template <int T_MAX>
__global__ __launch_bounds__(128, 6)
void mxf4_dense_tc_t32_preq_kernel(
    const uint32_t* __restrict__ X_q4,     // [T, K/8] pre-quantized E2M1 (L2-hot!)
    const uint8_t*  __restrict__ X_s1,     // [T, K/16] pre-quantized UE4M3 g16
    const uint32_t* __restrict__ W_q4,     // [N, K/8] NVFP4 E2M1
    const uint8_t*  __restrict__ W_s1,     // [N, K/16] UE4M3 g16
    const float*    __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*  __restrict__ Y,        // [T, N] BF16
    float*          __restrict__ Y_part,   // [N/32, SK, T, 32] FP32 (nullable iff SK==1)
    uint32_t*       __restrict__ done_ctr, // [(N+63)/64] zero-init, packed 2x16-bit self-resetting
    int T, int N, int K
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int N_TILES = T_MAX / 8;

    const int n_tile  = static_cast<int>(blockIdx.x);
    const int n_block = n_tile * 32;
    if (n_block >= N) return;

    const int sk_id        = static_cast<int>(blockIdx.y);
    const int SK           = static_cast<int>(gridDim.y);
    const int n_k128_total = K >> 7;
    const int k128_start   = (sk_id * n_k128_total) / SK;
    const int k128_end     = ((sk_id + 1) * n_k128_total) / SK;

    const int tid      = threadIdx.x; // 0..127 (4 warps)
    const int warp     = tid >> 5;    // 0..3
    const int lane     = tid & 31;    // 0..31
    const int row_warp = warp >> 1;   // 0..1 -> 16 rows each = 32 rows/CTA
    const int kh_warp  = warp & 1;    // 0..1 -> k=0..63 or k=64..127
    const int g        = lane >> 2;   // 0..7
    const int t        = lane & 3;    // 0..3

    union ShUnion {
        struct {
            alignas(16) uint32_t w[4][16][8];      // 2,048 B (per-warp XOR-swizzled, 0-way conflict)
            alignas(16) uint32_t x[2][T_MAX][16];  // 4,096 B @ T_MAX=32
            alignas(16) uint32_t sx[2][T_MAX][2];  //   512 B @ T_MAX=32
        } k;
        alignas(16) float red[T_MAX][36];          // 4,608 B @ T_MAX=32 (16B aligned, 0-way conflict)
    };
    __shared__ ShUnion sh;
    __shared__ int sh_is_last;

    float d_acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d_acc[nt][0] = d_acc[nt][1] = d_acc[nt][2] = d_acc[nt][3] = 0.0f;
    }

    const int k_u32 = K >> 3;
    const int k_s4  = K >> 6;
    const uint32_t* X_s32 = reinterpret_cast<const uint32_t*>(X_s1);
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_s1);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    // Per-warp W streaming pointers (1x ldg_stream_na_u4 + 1x predicated ldg_stream_na_u32 per K128)
    const int row_warp_base = n_block + row_warp * 16;
    const int w_r16   = lane >> 1;
    const int w_c4    = (lane & 1) * 4;
    const int w_sw_c4 = w_c4 ^ (((w_r16 >> 2) & 1) << 2);
    const int w_row   = row_warp_base + w_r16;
    const bool w_ok   = (w_row < N);
    const uint32_t* w_row_ptr = W_q4 + static_cast<size_t>(w_ok ? w_row : 0) * k_u32 + kh_warp * 8 + w_c4;

    const int s_row = row_warp_base + g + (t & 1) * 8;
    const bool s_ok = (t < 2) && (s_row < N);
    const uint32_t* s_row_ptr = W_s32 + static_cast<size_t>(s_ok ? s_row : 0) * k_s4 + kh_warp;

    const int w_lr = lane & 15;
    const int w_lc = ((lane >> 4) * 4) ^ (((w_lr >> 2) & 1) << 2);
    const uint32_t w_ldm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[warp][w_lr][w_lc]));

    // Pre-quantized X L2-cached loader indices (128 threads = 32 tokens x 4 uint4s!)
    const int x_tok   = tid >> 2;
    const int x_c4    = (tid & 3) * 4;
    const int x_sw_c4 = x_c4 ^ ((x_tok & 3) << 2);
    const bool x_ok   = (x_tok < T);
    const uint32_t* x_row_ptr = X_q4 + static_cast<size_t>(x_ok ? x_tok : 0) * k_u32 + x_c4;

    const int xs_tok = tid >> 1;
    const int xs_kh  = tid & 1;
    const bool xs_ok = (xs_tok < T);
    const uint32_t* xs_row_ptr = X_s32 + static_cast<size_t>(xs_ok ? xs_tok : 0) * k_s4 + xs_kh;

    // ldmatrix.x2 invariants for X
    const int b_sub = ((lane >> 3) & 1) * 4;
    const int b_lr0 = lane & 7;
    const int b_lc  = (kh_warp * 8 + b_sub) ^ ((b_lr0 & 3) << 2);

    auto load_w_and_sa = [&](int k128, uint4& out_w, uint32_t& out_sa) {
        out_w  = w_ok ? ldg_stream_na_u4(reinterpret_cast<const uint4*>(w_row_ptr + k128 * 16), l2_pol)
                      : make_uint4(0u, 0u, 0u, 0u);
        out_sa = s_ok ? ldg_stream_na_u32(s_row_ptr + k128 * 2, l2_pol) : 0u;
    };

    auto transpose_w_to_a = [&](const uint4& w_vec, uint32_t (&a)[4]) {
        *reinterpret_cast<uint4*>(&sh.k.w[warp][w_r16][w_sw_c4]) = w_vec;
        __syncwarp();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(w_ldm_addr));
#else
        a[0] = a[1] = a[2] = a[3] = 0u;
#endif
    };

    auto load_x_stage = [&](int stage, int k128) {
        if (x_tok < T_MAX) {
            const uint4 xv = x_ok
                ? __ldg(reinterpret_cast<const uint4*>(x_row_ptr + k128 * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.k.x[stage][x_tok][x_sw_c4]) = xv;
        }
        if (xs_tok < T_MAX) {
            sh.k.sx[stage][xs_tok][xs_kh] = xs_ok
                ? __ldg(xs_row_ptr + k128 * 2)
                : 0u;
        }
    };

    if (k128_start < k128_end) {
        uint4 w_reg;
        uint32_t sa_cur;
        load_w_and_sa(k128_start, w_reg, sa_cur);
        load_x_stage(0, k128_start);
        uint32_t a_cur[4];
        transpose_w_to_a(w_reg, a_cur);
        __syncthreads();

        for (int k128 = k128_start; k128 < k128_end; ++k128) {
            const int cur = (k128 - k128_start) & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (k128 + 1 < k128_end);

            uint4 w_nxt{};
            uint32_t sa_nxt = 0u;
            if (has_next) {
                load_w_and_sa(k128 + 1, w_nxt, sa_nxt);
            }

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tok_s = nt * 8 + g;
                uint32_t b_hi[2];
                const uint32_t xb_hi = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.k.x[cur][nt * 8 + b_lr0][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b_hi[0]), "=r"(b_hi[1]) : "r"(xb_hi));
#else
                b_hi[0] = b_hi[1] = 0u;
#endif
                const uint32_t sb_hi = (t == 0) ? sh.k.sx[cur][tok_s][kh_warp] : 0u;
                mma_mxf4nvf4_m16n8k64(d_acc[nt], a_cur, b_hi, sa_cur, sb_hi);
            }

            if (has_next) {
                load_x_stage(nxt, k128 + 1);
                transpose_w_to_a(w_nxt, a_cur);
                sa_cur = sa_nxt;
                __syncthreads();
            }
        }
    }

    // Intra-CTA kh=0 + kh=1 reduction in unioned SMEM `sh.red[T_MAX][36]`
    const int r0_loc = row_warp * 16 + g;
    const int r1_loc = r0_loc + 8;

    __syncthreads();
    if (kh_warp == 0) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            sh.red[tk0][r0_loc] = d_acc[nt][0];
            sh.red[tk1][r0_loc] = d_acc[nt][1];
            sh.red[tk0][r1_loc] = d_acc[nt][2];
            sh.red[tk1][r1_loc] = d_acc[nt][3];
        }
    }
    __syncthreads();
    if (kh_warp == 1) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            sh.red[tk0][r0_loc] += d_acc[nt][0];
            sh.red[tk1][r0_loc] += d_acc[nt][1];
            sh.red[tk0][r1_loc] += d_acc[nt][2];
            sh.red[tk1][r1_loc] += d_acc[nt][3];
        }
    }
    __syncthreads();

    // Coalesced Epilogue: 128T = 16 tokens x 8 float4s (32 cols) per pass!
    const int c4_idx       = tid & 7;  // 0..7 -> cols c4_idx*4 .. +3
    const int t_lane       = tid >> 3; // 0..15
    const int row_base_out = n_block + c4_idx * 4;
    const bool aligned_n4  = ((N & 3) == 0) && (row_base_out + 3 < N);

    if (SK == 1) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        #pragma unroll
        for (int t_off = 0; t_off < T_MAX; t_off += 16) {
            const int tok = t_off + t_lane;
            if (tok < T && row_base_out < N) {
                const float4 v = *reinterpret_cast<const float4*>(&sh.red[tok][c4_idx * 4]);
                if (aligned_n4) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x * s2, v.y * s2);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z * s2, v.w * s2);
                    uint2 pack;
                    pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                    pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                    *reinterpret_cast<uint2*>(Y + static_cast<size_t>(tok) * N + row_base_out) = pack;
                } else {
                    const float vals[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (row_base_out + j < N)
                            Y[static_cast<size_t>(tok) * N + row_base_out + j] = __float2bfloat16(vals[j] * s2);
                    }
                }
            }
        }
        return;
    }

    // Coalesced L2-bypass-L1 float4 Split-K write -> threadfence -> packed 16-bit turnstile -> coalesced reduction!
    const size_t part_base = (static_cast<size_t>(n_tile) * SK + sk_id) * static_cast<size_t>(T) * 32ULL;
    #pragma unroll
    for (int t_off = 0; t_off < T_MAX; t_off += 16) {
        const int tok = t_off + t_lane;
        if (tok < T) {
            const float4 v = *reinterpret_cast<const float4*>(&sh.red[tok][c4_idx * 4]);
            stg_cg_f4(Y_part + part_base + static_cast<size_t>(tok) * 32 + c4_idx * 4, v);
        }
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const uint32_t shift    = (n_tile & 1) ? 16u : 0u;
        const uint32_t prev     = atomicAdd(&done_ctr[n_tile >> 1], 1u << shift);
        const uint32_t prev_cnt = (prev >> shift) & 0xFFFFu;
        if (prev_cnt == static_cast<uint32_t>(SK - 1)) {
            atomicSub(&done_ctr[n_tile >> 1], static_cast<uint32_t>(SK) << shift);
            sh_is_last = 1;
        } else {
            sh_is_last = 0;
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const size_t tile_base = static_cast<size_t>(n_tile) * SK * static_cast<size_t>(T) * 32ULL;
    const size_t sk_stride = static_cast<size_t>(T) * 32ULL;
    #pragma unroll
    for (int t_off = 0; t_off < T_MAX; t_off += 16) {
        const int tok = t_off + t_lane;
        if (tok < T && row_base_out < N) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const size_t off0 = tile_base + static_cast<size_t>(tok) * 32 + c4_idx * 4;
            for (int s = 0; s < SK; ++s) {
                const float4 p = ldg_cg_f4(Y_part + off0 + static_cast<size_t>(s) * sk_stride);
                acc.x += p.x;
                acc.y += p.y;
                acc.z += p.z;
                acc.w += p.w;
            }
            if (aligned_n4) {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x * s2, acc.y * s2);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z * s2, acc.w * s2);
                uint2 pack;
                pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                *reinterpret_cast<uint2*>(Y + static_cast<size_t>(tok) * N + row_base_out) = pack;
            } else {
                const float vals[4] = {acc.x, acc.y, acc.z, acc.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row_base_out + j < N)
                        Y[static_cast<size_t>(tok) * N + row_base_out + j] = __float2bfloat16(vals[j] * s2);
                }
            }
        }
    }
}

// ============================================================================
// Milestone 1: Exact BF16-Activation x NVFP4-Weight Blackwell TC Decode Kernel (`T = 2..32`, chunked <=64)
//   - Reads exact unquantized `X_bf16` directly (ZERO activation quantization -> 0.0000 activation TVD vs T=1 GEMV!)
//   - Streams packed NVFP4 weights (`W_q4`, `W_s1` UE4M3 g16) ONCE from HBM (4.5 bpw, L1::no_allocate + L2::evict_first)
//   - Dequantizes each g16 block on-the-fly in registers (`E2M1 * UE4M3 -> BF16x2`, mathematically BIT-EXACT since
//     2-bit E2M1 x 4-bit UE4M3 has <= 6 sig bits and [2^-10, 2688] fits both FP16 and BF16 with 0 rounding loss!)
//   - Feeds Blackwell `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` with FP32 accumulator!
//   - 0 B SMEM for weights (direct warp-shuffle dispatch from `w_cur`), 4/8/16 KB XOR-swizzled `sh.x` (0-way conflict),
//     Split-K turnstile identical to `mxf4_dense_tc_decode_v2_kernel` (100% CUDA-Graph & scratch-safe!).
// ============================================================================
__device__ __forceinline__ __half2 decode_ue4m3_to_h2(uint8_t bits) {
    return e4m3fn_to_fp16x2_broadcast(bits);
}

__device__ __forceinline__ uint32_t decode_e2m1x2_h2scale_to_bf16x2_u32(uint32_t byte8, __half2 s_h2) {
    const __half2 p = __hmul2(e2m1x2_to_fp16x2(static_cast<uint8_t>(byte8 & 0xFFu)), s_h2);
    const float2 f2 = __half22float2(p);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

inline int optc_d1c_dense_nvfp4_mode() noexcept {
    static const int v = []() -> int {
        const char* e = std::getenv("OPTC_QWEN4_D1C_DENSE_NVFP4");
        if (!e) return 1;
        while (*e == ' ' || *e == '\t' || *e == '\r' || *e == '\n') ++e;
        const char* end = e;
        while (*end && *end != ' ' && *end != '\t' && *end != '\r' && *end != '\n') ++end;
        const char* tail = end;
        while (*tail == ' ' || *tail == '\t' || *tail == '\r' || *tail == '\n') ++tail;
        if (end == e || *tail != '\0') return 1;
        const size_t len = static_cast<size_t>(end - e);
        auto eq_ci = [&](const char* lit, size_t n) noexcept -> bool {
            if (len != n) return false;
            for (size_t i = 0; i < n; ++i) {
                char c = e[i];
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                if (c != lit[i]) return false;
            }
            return true;
        };
        if (eq_ci("false", 5) || eq_ci("off", 3) || eq_ci("no", 2) || eq_ci("f", 1) || eq_ci("n", 1)) return 0;
        if (eq_ci("true", 4)  || eq_ci("on", 2)  || eq_ci("yes", 3) || eq_ci("t", 1) || eq_ci("y", 1)) return 1;
        char* num_end = nullptr;
        const long val = std::strtol(e, &num_end, 10);
        if (num_end == end && (val >= 0L && val <= 2L)) return static_cast<int>(val);
        return 1;
    }();
    return v;
}

// Phase 2 D1c Iter-3: Vectorized 1-Pass BF16 -> 2-Term NVFP4 Quantizer (ZERO warp shuffles, ~1.0 us!)
//   - Quantizes [T, K] BF16 ONCE into L2-hot X_q4_hi/lo + X_s1_hi/lo so all N/SK GEMM CTAs
//     read pre-quantized 4-bit activations instead of repeating 2T quantization 192x!
__global__ __launch_bounds__(128, 8)
void quant_bf16_to_mxf4_2t_vec_kernel(
    const __nv_bfloat16* __restrict__ X,       // [T, K] BF16 (K % 16 == 0)
    uint32_t*            __restrict__ X_q4_hi, // [T, K/8]
    uint8_t*             __restrict__ X_s1_hi, // [T, K/16]
    uint32_t*            __restrict__ X_q4_lo, // [T, K/8]
    uint8_t*             __restrict__ X_s1_lo, // [T, K/16]
    size_t total_g16
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * 128 + threadIdx.x;
    if (gid >= total_g16) return;

    const __nv_bfloat16* xp = X + gid * 16;
    const uint4 raw0 = __ldg(reinterpret_cast<const uint4*>(xp));
    const uint4 raw1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
    const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);

    const float2 f0 = __bfloat1622float2(b0[0]);
    const float2 f1 = __bfloat1622float2(b0[1]);
    const float2 f2 = __bfloat1622float2(b0[2]);
    const float2 f3 = __bfloat1622float2(b0[3]);
    const float2 f4 = __bfloat1622float2(b1[0]);
    const float2 f5 = __bfloat1622float2(b1[1]);
    const float2 f6 = __bfloat1622float2(b1[2]);
    const float2 f7 = __bfloat1622float2(b1[3]);

    const float ax0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    const float ax1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
    const float ax2 = fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y)));
    const float ax3 = fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)));
    const float ax  = fmaxf(fmaxf(ax0, ax1), fmaxf(ax2, ax3));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_hi(sc_raw);
    const float sc_hi  = static_cast<float>(fp8_hi);
    const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

    float d0x, d0y, d1x, d1y, d2x, d2y, d3x, d3y;
    float d4x, d4y, d5x, d5y, d6x, d6y, d7x, d7y;
    const uint32_t q0 = quant_e2m1x2_hw(f0.x * inv_hi, f0.y * inv_hi, d0x, d0y);
    const uint32_t q1 = quant_e2m1x2_hw(f1.x * inv_hi, f1.y * inv_hi, d1x, d1y);
    const uint32_t q2 = quant_e2m1x2_hw(f2.x * inv_hi, f2.y * inv_hi, d2x, d2y);
    const uint32_t q3 = quant_e2m1x2_hw(f3.x * inv_hi, f3.y * inv_hi, d3x, d3y);
    const uint32_t q4 = quant_e2m1x2_hw(f4.x * inv_hi, f4.y * inv_hi, d4x, d4y);
    const uint32_t q5 = quant_e2m1x2_hw(f5.x * inv_hi, f5.y * inv_hi, d5x, d5y);
    const uint32_t q6 = quant_e2m1x2_hw(f6.x * inv_hi, f6.y * inv_hi, d6x, d6y);
    const uint32_t q7 = quant_e2m1x2_hw(f7.x * inv_hi, f7.y * inv_hi, d7x, d7y);

    *reinterpret_cast<uint2*>(X_q4_hi + gid * 2) = make_uint2(
        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24),
        q4 | (q5 << 8) | (q6 << 16) | (q7 << 24));
    X_s1_hi[gid] = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);

    constexpr float kResScale = 16.0f;
    const float r0x = (f0.x - d0x * sc_hi) * kResScale, r0y = (f0.y - d0y * sc_hi) * kResScale;
    const float r1x = (f1.x - d1x * sc_hi) * kResScale, r1y = (f1.y - d1y * sc_hi) * kResScale;
    const float r2x = (f2.x - d2x * sc_hi) * kResScale, r2y = (f2.y - d2y * sc_hi) * kResScale;
    const float r3x = (f3.x - d3x * sc_hi) * kResScale, r3y = (f3.y - d3y * sc_hi) * kResScale;
    const float r4x = (f4.x - d4x * sc_hi) * kResScale, r4y = (f4.y - d4y * sc_hi) * kResScale;
    const float r5x = (f5.x - d5x * sc_hi) * kResScale, r5y = (f5.y - d5y * sc_hi) * kResScale;
    const float r6x = (f6.x - d6x * sc_hi) * kResScale, r6y = (f6.y - d6y * sc_hi) * kResScale;
    const float r7x = (f7.x - d7x * sc_hi) * kResScale, r7y = (f7.y - d7y * sc_hi) * kResScale;

    const float ar0 = fmaxf(fmaxf(fabsf(r0x), fabsf(r0y)), fmaxf(fabsf(r1x), fabsf(r1y)));
    const float ar1 = fmaxf(fmaxf(fabsf(r2x), fabsf(r2y)), fmaxf(fabsf(r3x), fabsf(r3y)));
    const float ar2 = fmaxf(fmaxf(fabsf(r4x), fabsf(r4y)), fmaxf(fabsf(r5x), fabsf(r5y)));
    const float ar3 = fmaxf(fmaxf(fabsf(r6x), fabsf(r6y)), fmaxf(fabsf(r7x), fabsf(r7y)));
    const float ar  = fmaxf(fmaxf(ar0, ar1), fmaxf(ar2, ar3));

    const float sc_lo_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_lo(sc_lo_raw);
    const float inv_lo = (ar > 0.0f) ? (1.0f / static_cast<float>(fp8_lo)) : 0.0f;

    const uint32_t l0 = quant_e2m1x2_hw_nodeq(r0x * inv_lo, r0y * inv_lo);
    const uint32_t l1 = quant_e2m1x2_hw_nodeq(r1x * inv_lo, r1y * inv_lo);
    const uint32_t l2 = quant_e2m1x2_hw_nodeq(r2x * inv_lo, r2y * inv_lo);
    const uint32_t l3 = quant_e2m1x2_hw_nodeq(r3x * inv_lo, r3y * inv_lo);
    const uint32_t l4 = quant_e2m1x2_hw_nodeq(r4x * inv_lo, r4y * inv_lo);
    const uint32_t l5 = quant_e2m1x2_hw_nodeq(r5x * inv_lo, r5y * inv_lo);
    const uint32_t l6 = quant_e2m1x2_hw_nodeq(r6x * inv_lo, r6y * inv_lo);
    const uint32_t l7 = quant_e2m1x2_hw_nodeq(r7x * inv_lo, r7y * inv_lo);

    *reinterpret_cast<uint2*>(X_q4_lo + gid * 2) = make_uint2(
        l0 | (l1 << 8) | (l2 << 16) | (l3 << 24),
        l4 | (l5 << 8) | (l6 << 16) | (l7 << 24));
    X_s1_lo[gid] = (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);
}

// Phase 2 D1c Iter-4/6: Coalesced BK=256 2-Stage cp.async Pre-Quantized 2-Term MXF4 TC (`m16n8k64`)
//   - 8 threads/row x 16B = FULL 128-BYTE COALESCED HBM cache-line loads on W_q4 (0x HBM amplification!)
//   - 16B uint4 streaming loads on W_s1 (4x wider scale fetches!)
//   - 2-stage double-buffered W (`cp.async.cg.16.stream` L2::evict_first) + full-BK256 L2-hot X_q4 load!
//   - 36.0 KiB SMEM @ T=64 (2 CTAs/SM = 340 CTAs/wave) / 27.0 KiB @ T=32 (3 CTAs/SM = 510 CTAs/wave), 0 B spills!
// Blackwell sm_120a safe cp.async.cg.16 with L2::256B.L2::cache_hint:
// Materializes `saddr` into a regular GPR (`+r`) so CUDA 13.2 ptxas never folds `[R+UR]` into `LDGSTS`!
__device__ __forceinline__ void mxf4_bk256_cp_async_cg_16_stream(void* smem_dst, const void* gmem_src, uint64_t l2_pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("" : "+r"(saddr));
    asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "l"(l2_pol) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)l2_pol;
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("" : "+r"(saddr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    (void)l2_pol;
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

template <int T_MAX>
__global__ __launch_bounds__(256, (T_MAX <= 32) ? 3 : 2)
void mxf4_dense_preq_2t_bk256_kernel(
    const uint32_t*      __restrict__ X_q4_hi,  // [T, K/8] NVFP4 E2M1
    const uint8_t*       __restrict__ X_s1_hi,  // [T, K/16] UE4M3 g16
    const uint32_t*      __restrict__ X_q4_lo,  // [T, K/8] NVFP4 E2M1
    const uint8_t*       __restrict__ X_s1_lo,  // [T, K/16] UE4M3 g16
    const uint32_t*      __restrict__ W_q4,     // [N, K/8] NVFP4 E2M1
    const uint8_t*       __restrict__ W_s1,     // [N, K/16] UE4M3 g16
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y,        // [T, N] BF16
    float*               __restrict__ Y_part,   // [N/64, SK, T, 64] FP32 (nullable iff SK==1)
    uint32_t*            __restrict__ done_ctr, // [N/64] zero-init, self-resetting (nullable iff SK==1)
    int T, int N, int K
) {
    static_assert(T_MAX == 32 || T_MAX == 64, "T_MAX must be 32 or 64");
    constexpr int N_TILES = T_MAX / 8;

    const int n_tile  = static_cast<int>(blockIdx.x);
    const int n_block = n_tile * 64;
    if (n_block >= N) return;

    const int sk_id        = static_cast<int>(blockIdx.y);
    const int SK           = static_cast<int>(gridDim.y);
    const int n_k256_total = K >> 8;
    const int k256_start   = (sk_id * n_k256_total) / SK;
    const int k256_end     = ((sk_id + 1) * n_k256_total) / SK;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int row_warp = warp >> 1;
    const int kh_warp  = warp & 1;
    const int g        = lane >> 2;
    const int t        = lane & 3;

    union ShUnion {
        struct {
            alignas(16) uint32_t w[2][64][32];     // 16,384 B (BK=256 coalesced 128B/row!)
            alignas(16) uint32_t sw[2][64][4];     //  2,048 B (16B uint4/row!)
            alignas(16) uint32_t x_hi[T_MAX][32];  //  8,192 B @ 64 / 4,096 B @ 32 (full BK=256!)
            alignas(16) uint32_t x_lo[T_MAX][32];  //  8,192 B @ 64 / 4,096 B @ 32 (full BK=256!)
            alignas(16) uint32_t sx_hi[T_MAX][4];  //  1,024 B @ 64 /   512 B @ 32
            alignas(16) uint32_t sx_lo[T_MAX][4];  //  1,024 B @ 64 /   512 B @ 32
        } k;
        alignas(16) float red[T_MAX][68];
    };
    __shared__ ShUnion sh;
    __shared__ int sh_is_last;

    float d_acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d_acc[nt][0] = d_acc[nt][1] = d_acc[nt][2] = d_acc[nt][3] = 0.0f;
    }

    const int k_u32 = K >> 3;
    const int k_s4  = K >> 6;
    const uint32_t* W_s32    = reinterpret_cast<const uint32_t*>(W_s1);
    const uint32_t* X_s32_hi = reinterpret_cast<const uint32_t*>(X_s1_hi);
    const uint32_t* X_s32_lo = reinterpret_cast<const uint32_t*>(X_s1_lo);
    const uint64_t  l2_pol   = optc_l2_evict_first_policy();

    // W_q4 128-byte coalesced cp.async: 256T = 32 rows x 8 threads/row (16B each = 128B/row!), 2 passes = 64 rows
    const int w_r0    = tid >> 3;       // 0..31
    const int w_c4    = (tid & 7) * 4;  // 0, 4, ..., 28
    const int w_sw0   = w_c4 ^ ((w_r0 & 7) << 2);
    const int w_row0  = n_block + w_r0;
    const int w_row1  = n_block + w_r0 + 32;
    const bool w_ok0  = (w_row0 < N);
    const bool w_ok1  = (w_row1 < N);
    const uint32_t* w_ptr0 = W_q4 + static_cast<size_t>(w_ok0 ? w_row0 : 0) * k_u32 + w_c4;
    const uint32_t* w_ptr1 = W_q4 + static_cast<size_t>(w_ok1 ? w_row1 : 0) * k_u32 + w_c4;

    const int ws_row = n_block + tid;
    const bool ws_ok = (tid < 64) && (ws_row < N);
    const uint32_t* ws_ptr = W_s32 + static_cast<size_t>(ws_ok ? ws_row : 0) * k_s4;

    // L2-hot X_q4_hi/lo full BK=256 loader: 256T = 32 rows x 8 uint4s (128B/row!), 1 pass @ 32 / 2 passes @ 64
    const bool x_ok0 = (w_r0 < T);
    const bool x_ok1 = (T_MAX == 64) && ((w_r0 + 32) < T);
    const uint32_t* xhi_ptr0 = X_q4_hi + static_cast<size_t>(x_ok0 ? w_r0 : 0) * k_u32 + w_c4;
    const uint32_t* xlo_ptr0 = X_q4_lo + static_cast<size_t>(x_ok0 ? w_r0 : 0) * k_u32 + w_c4;
    const uint32_t* xhi_ptr1 = X_q4_hi + static_cast<size_t>(x_ok1 ? (w_r0 + 32) : 0) * k_u32 + w_c4;
    const uint32_t* xlo_ptr1 = X_q4_lo + static_cast<size_t>(x_ok1 ? (w_r0 + 32) : 0) * k_u32 + w_c4;
    const bool xs_ok = (tid < T) && (tid < T_MAX);
    const uint32_t* xshi_ptr = X_s32_hi + static_cast<size_t>(xs_ok ? tid : 0) * k_s4;
    const uint32_t* xslo_ptr = X_s32_lo + static_cast<size_t>(xs_ok ? tid : 0) * k_s4;

    const int w_lr   = row_warp * 16 + (lane & 15);
    const int w_xor  = (w_lr & 7) << 2;
    const int w_sub  = (lane >> 4) * 4;
    const int b_sub  = ((lane >> 3) & 1) * 4;
    const int b_lr0  = lane & 7;
    const int b_xor  = b_lr0 << 2;

    auto issue_w_const = [&](auto stage_tag, int k256) {
        constexpr int ST = decltype(stage_tag)::value;
        const size_t koff = static_cast<size_t>(k256) * 32;
        if (w_ok0) mxf4_bk256_cp_async_cg_16_stream(&sh.k.w[ST][w_r0][w_sw0], w_ptr0 + koff, l2_pol);
        else       *reinterpret_cast<uint4*>(&sh.k.w[ST][w_r0][w_sw0]) = make_uint4(0u, 0u, 0u, 0u);
        if (w_ok1) mxf4_bk256_cp_async_cg_16_stream(&sh.k.w[ST][w_r0 + 32][w_sw0], w_ptr1 + koff, l2_pol);
        else       *reinterpret_cast<uint4*>(&sh.k.w[ST][w_r0 + 32][w_sw0]) = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 64) {
            const uint4 sv = ws_ok
                ? ldg_stream_na_u4(reinterpret_cast<const uint4*>(ws_ptr + k256 * 4), l2_pol)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.k.sw[ST][tid][0]) = sv;
        }
        moe_dec_detail::cp_async_commit();
    };
    auto issue_w = [&](int stage, int k256) {
        if (stage == 0) issue_w_const(std::integral_constant<int, 0>{}, k256);
        else            issue_w_const(std::integral_constant<int, 1>{}, k256);
    };

    auto load_x_k256 = [&](int k256) {
        const size_t koff = static_cast<size_t>(k256) * 32;
        {
            const uint4 vh = x_ok0
                ? __ldg(reinterpret_cast<const uint4*>(xhi_ptr0 + koff))
                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 vl = x_ok0
                ? __ldg(reinterpret_cast<const uint4*>(xlo_ptr0 + koff))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.k.x_hi[w_r0][w_sw0]) = vh;
            *reinterpret_cast<uint4*>(&sh.k.x_lo[w_r0][w_sw0]) = vl;
        }
        if constexpr (T_MAX == 64) {
            const uint4 vh = x_ok1
                ? __ldg(reinterpret_cast<const uint4*>(xhi_ptr1 + koff))
                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 vl = x_ok1
                ? __ldg(reinterpret_cast<const uint4*>(xlo_ptr1 + koff))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.k.x_hi[w_r0 + 32][w_sw0]) = vh;
            *reinterpret_cast<uint4*>(&sh.k.x_lo[w_r0 + 32][w_sw0]) = vl;
        }
        if (tid < T_MAX) {
            const uint4 sh_v = xs_ok
                ? __ldg(reinterpret_cast<const uint4*>(xshi_ptr + k256 * 4))
                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 sl_v = xs_ok
                ? __ldg(reinterpret_cast<const uint4*>(xslo_ptr + k256 * 4))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.k.sx_hi[tid][0]) = sh_v;
            *reinterpret_cast<uint4*>(&sh.k.sx_lo[tid][0]) = sl_v;
        }
    };

    auto run_half_mmas = [&](int stage, int h) {
        uint32_t a_cur[4];
        const int w_lc = (h * 16 + kh_warp * 8 + w_sub) ^ w_xor;
        const uint32_t wa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[stage][w_lr][w_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a_cur[0]), "=r"(a_cur[1]), "=r"(a_cur[2]), "=r"(a_cur[3]) : "r"(wa));
#else
        a_cur[0] = a_cur[1] = a_cur[2] = a_cur[3] = 0u;
#endif
        const int sc_col = h * 2 + kh_warp;
        const uint32_t sa_cur = (t == 0)
            ? sh.k.sw[stage][row_warp * 16 + g][sc_col]
            : ((t == 1) ? sh.k.sw[stage][row_warp * 16 + g + 8][sc_col] : 0u);
        const int b_lc = (h * 16 + kh_warp * 8 + b_sub) ^ b_xor;

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tok_s = nt * 8 + g;
            uint32_t b_hi[2], b_lo[2];
            const uint32_t xb_hi = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.k.x_hi[nt * 8 + b_lr0][b_lc]));
            const uint32_t xb_lo = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.k.x_lo[nt * 8 + b_lr0][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b_hi[0]), "=r"(b_hi[1]) : "r"(xb_hi));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b_lo[0]), "=r"(b_lo[1]) : "r"(xb_lo));
#else
            b_hi[0] = b_hi[1] = b_lo[0] = b_lo[1] = 0u;
#endif
            const uint32_t sb_hi = (t == 0) ? sh.k.sx_hi[tok_s][sc_col] : 0u;
            const uint32_t sb_lo = (t == 0) ? sh.k.sx_lo[tok_s][sc_col] : 0u;
            mma_mxf4nvf4_m16n8k64(d_acc[nt], a_cur, b_hi, sa_cur, sb_hi);
            float t_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_mxf4nvf4_m16n8k64(t_lo, a_cur, b_lo, sa_cur, sb_lo);
            d_acc[nt][0] = fmaf(t_lo[0], 0.0625f, d_acc[nt][0]);
            d_acc[nt][1] = fmaf(t_lo[1], 0.0625f, d_acc[nt][1]);
            d_acc[nt][2] = fmaf(t_lo[2], 0.0625f, d_acc[nt][2]);
            d_acc[nt][3] = fmaf(t_lo[3], 0.0625f, d_acc[nt][3]);
        }
    };

    if (k256_start < k256_end) {
        issue_w(0, k256_start);
        load_x_k256(k256_start);
        moe_dec_detail::cp_async_wait<0>();
        __syncthreads();

        for (int k256 = k256_start; k256 < k256_end; ++k256) {
            const int cur = (k256 - k256_start) & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (k256 + 1 < k256_end);
            if (has_next) {
                issue_w(nxt, k256 + 1);
            }

            run_half_mmas(cur, 0);
            run_half_mmas(cur, 1);

            if (has_next) {
                __syncthreads();
                load_x_k256(k256 + 1);
                moe_dec_detail::cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    const int r0_loc = row_warp * 16 + g;
    const int r1_loc = r0_loc + 8;

    __syncthreads();
    if (kh_warp == 0) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            sh.red[tk0][r0_loc] = d_acc[nt][0];
            sh.red[tk1][r0_loc] = d_acc[nt][1];
            sh.red[tk0][r1_loc] = d_acc[nt][2];
            sh.red[tk1][r1_loc] = d_acc[nt][3];
        }
    }
    __syncthreads();
    if (kh_warp == 1) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            sh.red[tk0][r0_loc] += d_acc[nt][0];
            sh.red[tk1][r0_loc] += d_acc[nt][1];
            sh.red[tk0][r1_loc] += d_acc[nt][2];
            sh.red[tk1][r1_loc] += d_acc[nt][3];
        }
    }
    __syncthreads();

    const int c4_idx       = tid & 15;
    const int t_lane       = tid >> 4;
    const int row_base_out = n_block + c4_idx * 4;
    const bool aligned_n4  = ((N & 3) == 0) && (row_base_out + 3 < N);

    if (SK == 1) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        #pragma unroll
        for (int t_off = 0; t_off < T_MAX; t_off += 16) {
            const int tok = t_off + t_lane;
            if (tok < T && row_base_out < N) {
                const float4 v = *reinterpret_cast<const float4*>(&sh.red[tok][c4_idx * 4]);
                if (aligned_n4) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x * s2, v.y * s2);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z * s2, v.w * s2);
                    uint2 pack;
                    pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                    pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                    *reinterpret_cast<uint2*>(Y + static_cast<size_t>(tok) * N + row_base_out) = pack;
                } else {
                    const float vals[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (row_base_out + j < N)
                            Y[static_cast<size_t>(tok) * N + row_base_out + j] = __float2bfloat16(vals[j] * s2);
                    }
                }
            }
        }
        return;
    }

    const size_t part_base = (static_cast<size_t>(n_tile) * SK + sk_id) * static_cast<size_t>(T) * 64ULL;
    #pragma unroll
    for (int t_off = 0; t_off < T_MAX; t_off += 16) {
        const int tok = t_off + t_lane;
        if (tok < T) {
            const float4 v = *reinterpret_cast<const float4*>(&sh.red[tok][c4_idx * 4]);
            stg_cg_f4(Y_part + part_base + static_cast<size_t>(tok) * 64 + c4_idx * 4, v);
        }
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = atomicAdd(&done_ctr[n_tile], 1u);
        if (prev == static_cast<uint32_t>(SK - 1)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&done_ctr[n_tile]), "r"(0u) : "memory");
#else
            done_ctr[n_tile] = 0u;
#endif
            sh_is_last = 1;
        } else {
            sh_is_last = 0;
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const size_t tile_base = static_cast<size_t>(n_tile) * SK * static_cast<size_t>(T) * 64ULL;
    const size_t sk_stride = static_cast<size_t>(T) * 64ULL;
    #pragma unroll
    for (int t_off = 0; t_off < T_MAX; t_off += 16) {
        const int tok = t_off + t_lane;
        if (tok < T && row_base_out < N) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const size_t off0 = tile_base + static_cast<size_t>(tok) * 64 + c4_idx * 4;
            for (int s = 0; s < SK; ++s) {
                const float4 p = ldg_cg_f4(Y_part + off0 + static_cast<size_t>(s) * sk_stride);
                acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
            }
            if (aligned_n4) {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x * s2, acc.y * s2);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z * s2, acc.w * s2);
                uint2 pack;
                pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                *reinterpret_cast<uint2*>(Y + static_cast<size_t>(tok) * N + row_base_out) = pack;
            } else {
                const float vals[4] = {acc.x, acc.y, acc.z, acc.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row_base_out + j < N)
                        Y[static_cast<size_t>(tok) * N + row_base_out + j] = __float2bfloat16(vals[j] * s2);
                }
            }
        }
    }
}

template <int T_MAX>
__global__ __launch_bounds__(256, (T_MAX <= 16) ? 4 : ((T_MAX <= 32) ? 3 : 2))
void mxf4_dense_bf16act_tc_decode_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,   // [T, K] exact BF16 activations (L1/L2-hot!)
    const uint32_t*      __restrict__ W_q4,     // [N, K/8] NVFP4 E2M1
    const uint8_t*       __restrict__ W_s1,     // [N, K/16] UE4M3 g16
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y,        // [T, N] BF16
    float*               __restrict__ Y_part,   // [N/64, SK, T, 64] FP32 (nullable iff SK==1)
    uint32_t*            __restrict__ done_ctr, // [N/64] zero-init, self-resetting (nullable iff SK==1)
    int T, int N, int K
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32 || T_MAX == 64, "T_MAX must be 8, 16, 32, or 64");
    constexpr int N_TILES = T_MAX / 8;

    const int n_tile  = static_cast<int>(blockIdx.x);
    const int n_block = n_tile * 64;
    if (n_block >= N) return;

    const int sk_id        = static_cast<int>(blockIdx.y);
    const int SK           = static_cast<int>(gridDim.y);
    const int n_k128_total = K >> 7;
    const int k128_start   = (sk_id * n_k128_total) / SK;
    const int k128_end     = ((sk_id + 1) * n_k128_total) / SK;

    const int tid      = threadIdx.x; // 0..255 (8 warps)
    const int warp     = tid >> 5;    // 0..7
    const int lane     = tid & 31;    // 0..31
    const int row_warp = warp >> 1;   // 0..3 -> 16 rows each = 64 rows/CTA
    const int kh_warp  = warp & 1;    // 0..1 -> k=0..63 or k=64..127
    const int g        = lane >> 2;   // 0..7
    const int t        = lane & 3;    // 0..3

    union ShUnion {
        alignas(16) uint32_t x[2][T_MAX][64]; // 4/8/16 KB @ T_MAX=8/16/32 (128 BF16/tok, XOR-swizzled)
        alignas(16) float    red[T_MAX][68];  // 2.2/4.4/8.7 KB (0-way bank conflict, 16B-aligned float4!)
    };
    __shared__ ShUnion sh;
    __shared__ int sh_is_last;

    float d_acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d_acc[nt][0] = d_acc[nt][1] = d_acc[nt][2] = d_acc[nt][3] = 0.0f;
    }

    const int k_u32 = K >> 3;
    const int k_s4  = K >> 6;
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_s1);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    // Per-warp NVFP4 weight streaming indices (1x ldg_stream_na_u4 + 1x predicated ldg_stream_na_u32 per K128)
    const int row_warp_base = n_block + row_warp * 16;
    const int w_r16 = lane >> 1;      // 0..15
    const int w_c4  = (lane & 1) * 4; // 0 or 4
    const int w_row = row_warp_base + w_r16;
    const bool w_ok = (w_row < N);
    const uint32_t* w_row_ptr = W_q4 + static_cast<size_t>(w_ok ? w_row : 0) * k_u32 + kh_warp * 8 + w_c4;

    const int s_row = row_warp_base + g + (t & 1) * 8;
    const bool s_ok = (t < 2) && (s_row < N);
    const uint32_t* s_row_ptr = W_s32 + static_cast<size_t>(s_ok ? s_row : 0) * k_s4 + kh_warp;

    // Exact BF16 activation loader: 256T = 16 tokens x 16 uint4s (128 BF16/tok) per pass, 0-way conflict XOR swizzle!
    const int x_t_lane = tid >> 4;       // 0..15
    const int x_c4     = (tid & 15) * 4; // 0, 4, 8, ..., 60 (uint32_t units)
    const int x_elem   = x_c4 * 2;       // 0, 8, 16, ..., 120 (BF16 elems)
    const int x_sw_c4  = x_c4 ^ ((x_t_lane & 7) << 2);

    // ldmatrix.m8n8.x2 invariants for X_bf16 B-fragment
    const int b_lr0   = lane & 7;
    const int b_sub   = ((lane >> 3) & 1) * 4;
    const int w_shift = t * 8;

    auto load_w_and_sa = [&](int k128, uint4& out_w, uint32_t& out_sa) {
        out_w  = w_ok ? ldg_stream_na_u4(reinterpret_cast<const uint4*>(w_row_ptr + k128 * 16), l2_pol)
                      : make_uint4(0u, 0u, 0u, 0u);
        out_sa = s_ok ? ldg_stream_na_u32(s_row_ptr + k128 * 2, l2_pol) : 0u;
    };

    auto load_x_stage = [&](int stage, int k128) {
        const int k_base = k128 * 128 + x_elem;
        #pragma unroll
        for (int t_off = 0; t_off < T_MAX; t_off += 16) {
            const int tok = t_off + x_t_lane;
            if (tok < T_MAX) {
                const uint4 xv = (tok < T)
                    ? __ldg(reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(tok) * K + k_base))
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh.x[stage][tok][x_sw_c4]) = xv;
            }
        }
    };

    if (k128_start < k128_end) {
        uint4 w_cur;
        uint32_t sa_cur;
        load_w_and_sa(k128_start, w_cur, sa_cur);
        load_x_stage(0, k128_start);
        __syncthreads();

        for (int k128 = k128_start; k128 < k128_end; ++k128) {
            const int cur = (k128 - k128_start) & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (k128 + 1 < k128_end);

            uint4 w_nxt{};
            uint32_t sa_nxt = 0u;
            if (has_next) {
                load_w_and_sa(k128 + 1, w_nxt, sa_nxt);
            }

            // Broadcast 4-byte UE4M3 scales for rows `g` and `g+8` to all 4 `t` lanes ONCE per K128!
            const uint32_t sa0_all = __shfl_sync(0xffffffffu, sa_cur, g * 4);
            const uint32_t sa1_all = __shfl_sync(0xffffffffu, sa_cur, g * 4 + 1);

            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int src0 = 2 * g + (b >> 1);
                const int src1 = 16 + src0;
                const uint32_t w_lo_src = (b & 1) ? w_cur.z : w_cur.x;
                const uint32_t w_hi_src = (b & 1) ? w_cur.w : w_cur.y;
                const uint32_t q0_lo = __shfl_sync(0xffffffffu, w_lo_src, src0);
                const uint32_t q0_hi = __shfl_sync(0xffffffffu, w_hi_src, src0);
                const uint32_t q1_lo = __shfl_sync(0xffffffffu, w_lo_src, src1);
                const uint32_t q1_hi = __shfl_sync(0xffffffffu, w_hi_src, src1);

                const __half2 s0_h2 = decode_ue4m3_to_h2(static_cast<uint8_t>((sa0_all >> (b * 8)) & 0xFFu));
                const __half2 s1_h2 = decode_ue4m3_to_h2(static_cast<uint8_t>((sa1_all >> (b * 8)) & 0xFFu));

                const uint32_t a0 = decode_e2m1x2_h2scale_to_bf16x2_u32(q0_lo >> w_shift, s0_h2);
                const uint32_t a1 = decode_e2m1x2_h2scale_to_bf16x2_u32(q1_lo >> w_shift, s1_h2);
                const uint32_t a2 = decode_e2m1x2_h2scale_to_bf16x2_u32(q0_hi >> w_shift, s0_h2);
                const uint32_t a3 = decode_e2m1x2_h2scale_to_bf16x2_u32(q1_hi >> w_shift, s1_h2);

                const int b_lc = (kh_warp * 32 + b * 8 + b_sub) ^ (b_lr0 << 2);

                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    uint32_t b0, b1;
                    const uint32_t xb = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.x[cur][nt * 8 + b_lr0][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(xb));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d_acc[nt][0]), "+f"(d_acc[nt][1]), "+f"(d_acc[nt][2]), "+f"(d_acc[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
                    (void)a0; (void)a1; (void)a2; (void)a3; (void)xb;
#endif
                }
            }

            if (has_next) {
                load_x_stage(nxt, k128 + 1);
                w_cur  = w_nxt;
                sa_cur = sa_nxt;
                __syncthreads();
            }
        }
    }

    // Intra-CTA kh=0 + kh=1 reduction in unioned SMEM `sh.red[T_MAX][68]` (0-way bank conflict!)
    const int r0_loc = row_warp * 16 + g;
    const int r1_loc = r0_loc + 8;

    __syncthreads();
    if (kh_warp == 0) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            sh.red[tk0][r0_loc] = d_acc[nt][0];
            sh.red[tk1][r0_loc] = d_acc[nt][1];
            sh.red[tk0][r1_loc] = d_acc[nt][2];
            sh.red[tk1][r1_loc] = d_acc[nt][3];
        }
    }
    __syncthreads();
    if (kh_warp == 1) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            sh.red[tk0][r0_loc] += d_acc[nt][0];
            sh.red[tk1][r0_loc] += d_acc[nt][1];
            sh.red[tk0][r1_loc] += d_acc[nt][2];
            sh.red[tk1][r1_loc] += d_acc[nt][3];
        }
    }
    __syncthreads();

    // Coalesced Epilogue: 256T = 16 tokens x 16 float4s (64 cols) per pass!
    const int c4_idx       = tid & 15; // 0..15 -> col = c4_idx * 4 (0..60)
    const int t_lane       = tid >> 4; // 0..15
    const int row_base_out = n_block + c4_idx * 4;
    const bool aligned_n4  = ((N & 3) == 0) && (row_base_out + 3 < N);

    if (SK == 1) {
        const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
        #pragma unroll
        for (int t_off = 0; t_off < T_MAX; t_off += 16) {
            const int tok = t_off + t_lane;
            if (tok < T && row_base_out < N) {
                const float4 v = *reinterpret_cast<const float4*>(&sh.red[tok][c4_idx * 4]);
                if (aligned_n4) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x * s2, v.y * s2);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z * s2, v.w * s2);
                    uint2 pack;
                    pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                    pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                    *reinterpret_cast<uint2*>(Y + static_cast<size_t>(tok) * N + row_base_out) = pack;
                } else {
                    const float vals[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (row_base_out + j < N)
                            Y[static_cast<size_t>(tok) * N + row_base_out + j] = __float2bfloat16(vals[j] * s2);
                    }
                }
            }
        }
        return;
    }

    // Coalesced L2-bypass-L1 float4 Split-K write -> threadfence -> turnstile -> coalesced float4 reduction!
    const size_t part_base = (static_cast<size_t>(n_tile) * SK + sk_id) * static_cast<size_t>(T) * 64ULL;
    #pragma unroll
    for (int t_off = 0; t_off < T_MAX; t_off += 16) {
        const int tok = t_off + t_lane;
        if (tok < T) {
            const float4 v = *reinterpret_cast<const float4*>(&sh.red[tok][c4_idx * 4]);
            stg_cg_f4(Y_part + part_base + static_cast<size_t>(tok) * 64 + c4_idx * 4, v);
        }
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = atomicAdd(&done_ctr[n_tile], 1u);
        if (prev == static_cast<uint32_t>(SK - 1)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&done_ctr[n_tile]), "r"(0u) : "memory");
#else
            done_ctr[n_tile] = 0u;
#endif
            sh_is_last = 1;
        } else {
            sh_is_last = 0;
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    const size_t tile_base = static_cast<size_t>(n_tile) * SK * static_cast<size_t>(T) * 64ULL;
    const size_t sk_stride = static_cast<size_t>(T) * 64ULL;
    #pragma unroll
    for (int t_off = 0; t_off < T_MAX; t_off += 16) {
        const int tok = t_off + t_lane;
        if (tok < T && row_base_out < N) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const size_t off0 = tile_base + static_cast<size_t>(tok) * 64 + c4_idx * 4;
            for (int s = 0; s < SK; ++s) {
                const float4 p = ldg_cg_f4(Y_part + off0 + static_cast<size_t>(s) * sk_stride);
                acc.x += p.x;
                acc.y += p.y;
                acc.z += p.z;
                acc.w += p.w;
            }
            if (aligned_n4) {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x * s2, acc.y * s2);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z * s2, acc.w * s2);
                uint2 pack;
                pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                *reinterpret_cast<uint2*>(Y + static_cast<size_t>(tok) * N + row_base_out) = pack;
            } else {
                const float vals[4] = {acc.x, acc.y, acc.z, acc.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row_base_out + j < N)
                        Y[static_cast<size_t>(tok) * N + row_base_out + j] = __float2bfloat16(vals[j] * s2);
                }
            }
        }
    }
}

// ============================================================================
// Wave H2B: 1-Launch 2D-Grid Batched Exact BF16-Act x NVFP4 TC Kernel (`T > 16`)
//   - Processes arbitrary `T` (e.g. DMTP `T = 64, 256, 1024`) in ONE kernel launch!
//   - Bit-exact (`0-ULP` vs `SK=1` `mxf4_dense_bf16act_tc_decode_kernel<16>`): exact BF16-act x
//     on-the-fly E2M1*UE4M3->BF16 dequant feeding `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
//   - Uses L2 CTA swizzle (`dense_mxf4_l2_swizzle`) + L2-cached `__ldg` for `W_q4`/`W_s1` so
//     multiple T-tiles reuse the same 64 weight rows in RTX 5090's 96 MB L2 cache!
//   - Eliminates ALL WDDM inter-kernel launch gaps AND all Split-K `Y_part`/turnstile traffic.
// ============================================================================
template <int T_TILE>
__global__ __launch_bounds__(256, (T_TILE <= 16) ? 4 : ((T_TILE <= 32) ? 3 : 2))
void mxf4_dense_bf16act_tc_batched_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,   // [T, K] exact BF16 activations
    const uint32_t*      __restrict__ W_q4,     // [N, K/8] NVFP4 E2M1
    const uint8_t*       __restrict__ W_s1,     // [N, K/16] UE4M3 g16
    const float*         __restrict__ W_s2,     // [1] FP32 global scale (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y,        // [T, N] BF16
    int T, int N, int K
) {
    static_assert(T_TILE == 16 || T_TILE == 32 || T_TILE == 64, "T_TILE must be 16, 32, or 64");
    constexpr int N_TILES = T_TILE / 8;

    int n_tile, t_tile;
    dense_mxf4_l2_swizzle(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
        static_cast<int>(gridDim.x),  static_cast<int>(gridDim.y),
        n_tile, t_tile);

    const int n_block = n_tile * 64;
    const int t_block = t_tile * T_TILE;
    if (n_block >= N || t_block >= T) return;
    const int t_valid = min(T_TILE, T - t_block);

    const int tid      = threadIdx.x; // 0..255 (8 warps)
    const int warp     = tid >> 5;    // 0..7
    const int lane     = tid & 31;    // 0..31
    const int row_warp = warp >> 1;   // 0..3 -> 16 rows each = 64 rows/CTA
    const int kh_warp  = warp & 1;    // 0..1 -> k=0..63 or k=64..127
    const int g        = lane >> 2;   // 0..7
    const int t        = lane & 3;    // 0..3

    union ShUnion {
        alignas(16) uint32_t x[2][T_TILE][64]; // 8/16/32 KB @ T_TILE=16/32/64 (128 BF16/tok, XOR-swizzled)
        alignas(16) float    red[T_TILE][68];  // 4.4/8.7/17.4 KB (0-way bank conflict, 16B-aligned float4!)
    };
    __shared__ ShUnion sh;

    float d_acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d_acc[nt][0] = d_acc[nt][1] = d_acc[nt][2] = d_acc[nt][3] = 0.0f;
    }

    const int n_k128_total = K >> 7;
    const int k_u32 = K >> 3;
    const int k_s4  = K >> 6;
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_s1);
    const __nv_bfloat16* X_base = X_bf16 + static_cast<size_t>(t_block) * K;
    __nv_bfloat16*       Y_base = Y + static_cast<size_t>(t_block) * N;

    // Per-warp NVFP4 weight pointers (L2-cached `__ldg` so multiple T-tiles reuse W in 96 MB L2!)
    const int row_warp_base = n_block + row_warp * 16;
    const int w_r16 = lane >> 1;      // 0..15
    const int w_c4  = (lane & 1) * 4; // 0 or 4
    const int w_row = row_warp_base + w_r16;
    const bool w_ok = (w_row < N);
    const uint32_t* w_row_ptr = W_q4 + static_cast<size_t>(w_ok ? w_row : 0) * k_u32 + kh_warp * 8 + w_c4;

    const int s_row = row_warp_base + g + (t & 1) * 8;
    const bool s_ok = (t < 2) && (s_row < N);
    const uint32_t* s_row_ptr = W_s32 + static_cast<size_t>(s_ok ? s_row : 0) * k_s4 + kh_warp;

    // Exact BF16 activation loader: 256T = 16 tokens x 16 uint4s (128 BF16/tok) per pass, 0-way conflict XOR swizzle!
    const int x_t_lane = tid >> 4;       // 0..15
    const int x_c4     = (tid & 15) * 4; // 0, 4, 8, ..., 60 (uint32_t units)
    const int x_elem   = x_c4 * 2;       // 0, 8, 16, ..., 120 (BF16 elems)
    const int x_sw_c4  = x_c4 ^ ((x_t_lane & 7) << 2);

    const int b_lr0   = lane & 7;
    const int b_sub   = ((lane >> 3) & 1) * 4;
    const int w_shift = t * 8;

    auto load_w_and_sa = [&](int k128, uint4& out_w, uint32_t& out_sa) {
        out_w  = w_ok ? __ldg(reinterpret_cast<const uint4*>(w_row_ptr + k128 * 16))
                      : make_uint4(0u, 0u, 0u, 0u);
        out_sa = s_ok ? __ldg(s_row_ptr + k128 * 2) : 0u;
    };

    auto load_x_stage = [&](int stage, int k128) {
        const int k_base = k128 * 128 + x_elem;
        #pragma unroll
        for (int t_off = 0; t_off < T_TILE; t_off += 16) {
            const int tok = t_off + x_t_lane;
            const uint4 xv = (tok < t_valid)
                ? __ldg(reinterpret_cast<const uint4*>(X_base + static_cast<size_t>(tok) * K + k_base))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.x[stage][tok][x_sw_c4]) = xv;
        }
    };

    if (n_k128_total > 0) {
        uint4 w_cur;
        uint32_t sa_cur;
        load_w_and_sa(0, w_cur, sa_cur);
        load_x_stage(0, 0);
        __syncthreads();

        for (int k128 = 0; k128 < n_k128_total; ++k128) {
            const int cur = k128 & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (k128 + 1 < n_k128_total);

            uint4 w_nxt{};
            uint32_t sa_nxt = 0u;
            if (has_next) {
                load_w_and_sa(k128 + 1, w_nxt, sa_nxt);
            }

            const uint32_t sa0_all = __shfl_sync(0xffffffffu, sa_cur, g * 4);
            const uint32_t sa1_all = __shfl_sync(0xffffffffu, sa_cur, g * 4 + 1);

            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int src0 = 2 * g + (b >> 1);
                const int src1 = 16 + src0;
                const uint32_t w_lo_src = (b & 1) ? w_cur.z : w_cur.x;
                const uint32_t w_hi_src = (b & 1) ? w_cur.w : w_cur.y;
                const uint32_t q0_lo = __shfl_sync(0xffffffffu, w_lo_src, src0);
                const uint32_t q0_hi = __shfl_sync(0xffffffffu, w_hi_src, src0);
                const uint32_t q1_lo = __shfl_sync(0xffffffffu, w_lo_src, src1);
                const uint32_t q1_hi = __shfl_sync(0xffffffffu, w_hi_src, src1);

                const __half2 s0_h2 = decode_ue4m3_to_h2(static_cast<uint8_t>((sa0_all >> (b * 8)) & 0xFFu));
                const __half2 s1_h2 = decode_ue4m3_to_h2(static_cast<uint8_t>((sa1_all >> (b * 8)) & 0xFFu));

                const uint32_t a0 = decode_e2m1x2_h2scale_to_bf16x2_u32(q0_lo >> w_shift, s0_h2);
                const uint32_t a1 = decode_e2m1x2_h2scale_to_bf16x2_u32(q1_lo >> w_shift, s1_h2);
                const uint32_t a2 = decode_e2m1x2_h2scale_to_bf16x2_u32(q0_hi >> w_shift, s0_h2);
                const uint32_t a3 = decode_e2m1x2_h2scale_to_bf16x2_u32(q1_hi >> w_shift, s1_h2);

                const int b_lc = (kh_warp * 32 + b * 8 + b_sub) ^ (b_lr0 << 2);

                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    uint32_t b0, b1;
                    const uint32_t xb = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.x[cur][nt * 8 + b_lr0][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(xb));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d_acc[nt][0]), "+f"(d_acc[nt][1]), "+f"(d_acc[nt][2]), "+f"(d_acc[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
                    (void)a0; (void)a1; (void)a2; (void)a3; (void)xb;
#endif
                }
            }

            if (has_next) {
                load_x_stage(nxt, k128 + 1);
                w_cur  = w_nxt;
                sa_cur = sa_nxt;
                __syncthreads();
            }
        }
    }

    // Intra-CTA kh=0 + kh=1 reduction in unioned SMEM `sh.red[T_TILE][68]` (0-way bank conflict!)
    const int r0_loc = row_warp * 16 + g;
    const int r1_loc = r0_loc + 8;

    __syncthreads();
    if (kh_warp == 0) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            sh.red[tk0][r0_loc] = d_acc[nt][0];
            sh.red[tk1][r0_loc] = d_acc[nt][1];
            sh.red[tk0][r1_loc] = d_acc[nt][2];
            sh.red[tk1][r1_loc] = d_acc[nt][3];
        }
    }
    __syncthreads();
    if (kh_warp == 1) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk0 = nt * 8 + t * 2;
            const int tk1 = tk0 + 1;
            sh.red[tk0][r0_loc] += d_acc[nt][0];
            sh.red[tk1][r0_loc] += d_acc[nt][1];
            sh.red[tk0][r1_loc] += d_acc[nt][2];
            sh.red[tk1][r1_loc] += d_acc[nt][3];
        }
    }
    __syncthreads();

    // Coalesced Epilogue: 256T = 16 tokens x 16 float4s (64 cols) per pass!
    const int c4_idx       = tid & 15; // 0..15 -> col = c4_idx * 4 (0..60)
    const int t_lane       = tid >> 4; // 0..15
    const int row_base_out = n_block + c4_idx * 4;
    const bool aligned_n4  = ((N & 3) == 0) && (row_base_out + 3 < N);
    const float s2         = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;

    #pragma unroll
    for (int t_off = 0; t_off < T_TILE; t_off += 16) {
        const int tok = t_off + t_lane;
        if (tok < t_valid && row_base_out < N) {
            const float4 v = *reinterpret_cast<const float4*>(&sh.red[tok][c4_idx * 4]);
            if (aligned_n4) {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x * s2, v.y * s2);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z * s2, v.w * s2);
                uint2 pack;
                pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                *reinterpret_cast<uint2*>(Y_base + static_cast<size_t>(tok) * N + row_base_out) = pack;
            } else {
                const float vals[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row_base_out + j < N)
                        Y_base[static_cast<size_t>(tok) * N + row_base_out + j] = __float2bfloat16(vals[j] * s2);
                }
            }
        }
    }
}

inline void launch_mxf4_dense_bf16act_batched(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    const auto* W_u32 = reinterpret_cast<const uint32_t*>(W_q4);
    const int n_tiles = (N + 63) / 64;
    const int t64     = (T + 63) / 64;
    const int t32     = (T + 31) / 32;
    const int t16     = (T + 15) / 16;
    if (T >= 64 && n_tiles * t64 >= 340) {
        mxf4_dense_bf16act_tc_batched_kernel<64><<<dim3(n_tiles, t64), 256, 0, stream>>>(
            X_bf16, W_u32, W_s1, W_s2, Y_bf16, T, N, K);
    } else if (T > 16 && n_tiles * t32 >= 170) {
        mxf4_dense_bf16act_tc_batched_kernel<32><<<dim3(n_tiles, t32), 256, 0, stream>>>(
            X_bf16, W_u32, W_s1, W_s2, Y_bf16, T, N, K);
    } else {
        mxf4_dense_bf16act_tc_batched_kernel<16><<<dim3(n_tiles, t16), 256, 0, stream>>>(
            X_bf16, W_u32, W_s1, W_s2, Y_bf16, T, N, K);
    }
}

inline void launch_mxf4_dense_bf16act_decode(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    cudaStream_t stream = nullptr,
    float*    splitk_y_part = nullptr,
    uint32_t* splitk_done_ctr = nullptr
) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    if (can_use_mxf4_dense_bf16act_decode_j3(T, N, K)) {
        launch_mxf4_dense_bf16act_decode_j3(
            X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream, splitk_y_part, splitk_done_ctr);
        return;
    }
    if (T > 32) {
        if (optc_use_mxf4_bf16act_batched() && (K % 128 == 0)) {
            launch_mxf4_dense_bf16act_batched(X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream);
            return;
        }
        for (int off = 0; off < T; off += 32) {
            const int chunk = (T - off < 32) ? (T - off) : 32;
            launch_mxf4_dense_bf16act_decode(
                X_bf16 + static_cast<size_t>(off) * K, W_q4, W_s1, W_s2,
                Y_bf16 + static_cast<size_t>(off) * N, chunk, N, K, stream,
                splitk_y_part, splitk_done_ctr);
        }
        return;
    }
    const auto* W_u32 = reinterpret_cast<const uint32_t*>(W_q4);
    const int n_tiles = (N + 63) / 64;
    const int sk = (splitk_y_part != nullptr && splitk_done_ctr != nullptr)
        ? mxf4_dense_pick_splitk_v2(N, K) : 1;
    const dim3 grid(n_tiles, sk);
    if (T <= 8) {
        mxf4_dense_bf16act_tc_decode_kernel<8><<<grid, 256, 0, stream>>>(
            X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
    } else if (T <= 16) {
        mxf4_dense_bf16act_tc_decode_kernel<16><<<grid, 256, 0, stream>>>(
            X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
    } else {
        mxf4_dense_bf16act_tc_decode_kernel<32><<<grid, 256, 0, stream>>>(
            X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
    }
}

// Legacy SIMT fallback for non-multiple-of-128 K (if ever encountered)
template <int TILE_T>
__global__ __launch_bounds__(128, 4)
void mxf4_dense_decode_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint64_t*      __restrict__ W_q4,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    __nv_bfloat16*       __restrict__ Y,
    int T, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int t_block = blockIdx.y * TILE_T;
    if (row >= N || t_block >= T) return;
    const int nt = min(TILE_T, T - t_block);
    const int n_g16 = K >> 4;
    const uint64_t* wr = W_q4 + static_cast<size_t>(row) * n_g16;
    const uint8_t*  sr = W_s1 + static_cast<size_t>(row) * n_g16;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float acc[TILE_T];
    #pragma unroll
    for (int t = 0; t < TILE_T; ++t) acc[t] = 0.0f;

    for (int g = lane; g < n_g16; g += 32) {
        const uint64_t q16 = ldg_stream_u64(wr + g, l2_pol);
        const float s1 = decode_ue4m3(ldg_stream_u8(sr + g, l2_pol));
        __half2 wh[8];
        decode_e2m1x16_to_h2(q16, wh);
        #pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < nt) {
                __half2 xh[8];
                load_bf16x16_to_h2(X_bf16 + static_cast<size_t>(t_block + t) * K + g * 16, xh);
                acc[t] = fmaf(dot8_h2(wh, xh), s1, acc[t]);
            }
        }
    }
    const float s2 = (W_s2 != nullptr) ? __ldg(W_s2) : 1.0f;
    #pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t < nt) {
            float v = acc[t];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) Y[static_cast<size_t>(t_block + t) * N + row] = __float2bfloat16(v * s2);
        }
    }
}

// ============================================================================
// Unified Production Launcher:
//   - `T == 1`: high-occupancy `mxf4_dense_gemv_t1_kernel` (512..2560 CTAs, >= 1,450 GB/s)
//   - `2 <= T <= 32` (and `!x_already_mxf4`, `K % 128 == 0`): Blackwell `mxf4nvf4` Tensor Core
//     + Split-K turnstile (`mxf4_dense_tc_decode_kernel<8|16|32, TWO_TERM>`, ZERO quant launch!)
//   - `T > 32` (or `T >= 32 && x_already_mxf4`): 1-Term `mxf4_dense_prefill_1t_bm128_kernel` (~702 TOPS)
// ============================================================================
inline void launch_mxf4_dense_linear_impl(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    cudaStream_t stream,
    uint32_t* scratch_x_q4,
    uint8_t*  scratch_x_s1,
    bool x_already_mxf4,
    float*    splitk_y_part,
    uint32_t* splitk_done_ctr,
    bool decode_two_term,
    bool use_v2,
    bool canonical = false,
    bool allow_d1c_b64 = false
) {
    if (T <= 0 || N <= 0 || K <= 0) return;

    // 0) Canonical 0-ULP Prefix-Invariant Mode: execute exact T=1 BF16-activation GEMV per token
    //    (ZERO impact on FAST mode where canonical==false!)
    if (canonical && T > 1) {
        for (int t = 0; t < T; ++t) {
            launch_mxf4_dense_linear_impl(
                X_bf16 + static_cast<size_t>(t) * K, W_q4, W_s1, W_s2,
                Y_bf16 + static_cast<size_t>(t) * N, 1, N, K, stream,
                nullptr, nullptr, false, nullptr, nullptr, decode_two_term, use_v2, false);
        }
        return;
    }

    // 0b) Wave H2B: Lossless Exact BF16-Act x NVFP4 TC for `T > 32` (and `T > 16` without Split-K scratch):
    //     - Always active for `33 <= T <= 64` when `decode_two_term == true` (e.g. SAM K=63 spec-verify).
    //     - Also active for ANY `T > 64` when `decode_two_term == true` and 1-Term MXF4 scratch is NOT
    //       provided (`scratch_x_q4 == nullptr || scratch_x_s1 == nullptr`, e.g. DMTP/MTP prefill `T=256..1024`),
    //       executing in ONE 2D-grid launch without falling into lossy 1-Term E2M1 prefill while preserving
    //       702 TOPS 1-Term `mxf4_dense_prefill_1t_bm128_kernel` when target prefill passes MXF4 scratch!
    if (decode_two_term && (K % 128 == 0) && X_bf16 != nullptr &&
        ((T > 32 && T <= 64) ||
         (T > 64 && (scratch_x_q4 == nullptr || scratch_x_s1 == nullptr)) ||
         (T > 16 && T <= 32 && (splitk_y_part == nullptr || splitk_done_ctr == nullptr) &&
          optc_use_mxf4_dense_bf16_act() && optc_use_mxf4_bf16act_batched()))) {
        const int d1c_dense_mode = optc_d1c_dense_nvfp4_mode();
        // Scratch contract: `splitk_y_part` holds Split-K partials `[n_tiles, sk, T, 64]` FP32 (<= 1,048,576 floats
        // at T<=64, n_tiles*sk<=256) followed by 256B-aligned PreQ-2T X buffers (`2*(T*K/8) + 2*(T*K/16)` u32/u8,
        // <= 81,920 floats at T<=64, K<=4096) — fits inside `dDenseSplitK_main/aux` (`>= 1,179,648` floats).
        if (allow_d1c_b64 && d1c_dense_mode == 1 && X_bf16 != nullptr && T > 32 && T <= 64 && (K % 256 == 0) && splitk_y_part != nullptr) {
            const auto* W_u32 = reinterpret_cast<const uint32_t*>(W_q4);
            const int n_tiles = (N + 63) / 64;
            int sk = 1;
            if (n_tiles < 128 && splitk_done_ctr != nullptr) {
                const int n_k256 = K >> 8;
                const int sk_cap = (256 / n_tiles < n_k256) ? (256 / n_tiles) : n_k256;
                sk = sk_cap;
                if (sk < 1) sk = 1;
            }
            const size_t sk_floats = (sk > 1) ? (static_cast<size_t>(n_tiles) * sk * T * 64ULL) : 0ULL;
            const size_t q_off_f   = (sk_floats + 63ULL) & ~63ULL;
            const size_t q_u32_n   = (static_cast<size_t>(T) * (K >> 3) + 63ULL) & ~63ULL;
            const size_t s_u32_n   = (((static_cast<size_t>(T) * (K >> 4) + 3ULL) >> 2) + 63ULL) & ~63ULL;
            uint32_t* xq_hi = reinterpret_cast<uint32_t*>(splitk_y_part + q_off_f);
            uint32_t* xq_lo = xq_hi + q_u32_n;
            uint8_t*  xs_hi = reinterpret_cast<uint8_t*>(xq_lo + q_u32_n);
            uint8_t*  xs_lo = reinterpret_cast<uint8_t*>(xq_lo + q_u32_n + s_u32_n);
            const size_t total_g16 = static_cast<size_t>(T) * (K >> 4);
            quant_bf16_to_mxf4_2t_vec_kernel<<<static_cast<unsigned int>((total_g16 + 127ULL) / 128ULL), 128, 0, stream>>>(
                X_bf16, xq_hi, xs_hi, xq_lo, xs_lo, total_g16);
            mxf4_dense_preq_2t_bk256_kernel<64><<<dim3(n_tiles, sk), 256, 0, stream>>>(
                xq_hi, xs_hi, xq_lo, xs_lo, W_u32, W_s1, W_s2, Y_bf16,
                (sk > 1) ? splitk_y_part : nullptr, (sk > 1) ? splitk_done_ctr : nullptr, T, N, K);
            return;
        }
        if (allow_d1c_b64 && d1c_dense_mode == 2 && X_bf16 != nullptr && optc_use_mxf4_dense_bf16_act() && T > 32 && T <= 64) {
            const auto* W_u32 = reinterpret_cast<const uint32_t*>(W_q4);
            const int n_tiles = (N + 63) / 64;
            if (n_tiles >= 128) {
                mxf4_dense_bf16act_tc_batched_kernel<64><<<dim3(n_tiles, 1), 256, 0, stream>>>(
                    X_bf16, W_u32, W_s1, W_s2, Y_bf16, T, N, K);
                return;
            }
            if (splitk_y_part != nullptr && splitk_done_ctr != nullptr) {
                const int n_k128 = K >> 7;
                const int sk_cap = (512 / n_tiles < n_k128) ? (512 / n_tiles) : n_k128;
                int sk = (170 / n_tiles > 1) ? (170 / n_tiles) : 1;
                if (sk > sk_cap) sk = sk_cap;
                if (sk < 1) sk = 1;
                mxf4_dense_bf16act_tc_decode_kernel<64><<<dim3(n_tiles, sk), 256, 0, stream>>>(
                    X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
                return;
            }
        }
        if (optc_use_mxf4_dense_bf16_act() && optc_use_mxf4_bf16act_batched()) {
            launch_mxf4_dense_bf16act_batched(X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream);
            return;
        }
        for (int off = 0; off < T; off += 32) {
            const int chunk = (T - off < 32) ? (T - off) : 32;
            launch_mxf4_dense_linear_impl(
                X_bf16 + static_cast<size_t>(off) * K, W_q4, W_s1, W_s2,
                Y_bf16 + static_cast<size_t>(off) * N, chunk, N, K, stream,
                scratch_x_q4, scratch_x_s1, /*x_already_mxf4=*/false,
                splitk_y_part, splitk_done_ctr, /*decode_two_term=*/true, use_v2, false);
        }
        return;
    }

    // 1) Prefill BM=128xBN=128xBK=128 1-Term (~702 TOPS)
    const bool want_w10c_preq = (T >= 2) && (T <= 32) && !decode_two_term && x_already_mxf4
                             && (K % 128 == 0) && (scratch_x_q4 != nullptr) && (scratch_x_s1 != nullptr)
                             && (optc_use_w10c_dense_preq() || optc_use_w10c_shared_swiglu());
    if ((T > 32 || (!decode_two_term && T >= 32 && x_already_mxf4 && !optc_use_w8a2_dense() && !want_w10c_preq)) && (K % 128 == 0) &&
        scratch_x_q4 != nullptr && scratch_x_s1 != nullptr) {
        if (!x_already_mxf4) {
            launch_quant_bf16_to_mxf4_1t(X_bf16, scratch_x_q4, scratch_x_s1, T, K, stream);
        }
        launch_mxf4_dense_prefill_1t_mode(
            scratch_x_q4, scratch_x_s1,
            reinterpret_cast<const uint32_t*>(W_q4), W_s1, W_s2,
            Y_bf16, T, N, K, optc_mxf4_prefill_j1_mode(), stream
        );
        return;
    }

    // 2) T == 1 High-Occupancy Streaming GEMV (ZERO SMEM for X, ZERO in-loop sync, 512..2560 CTAs)
    if (T == 1) {
        // Wave T2: Blackwell sm_120a LDG.256 + L1-cached s1 roofline path (OPTC_MXF4_T1_T2=0 disables!)
        const bool t2_aligned = ((K & 63) == 0)
                             && ((reinterpret_cast<uintptr_t>(W_q4) & 31u) == 0u)
                             && ((reinterpret_cast<uintptr_t>(W_s1) & 3u) == 0u)
                             && ((reinterpret_cast<uintptr_t>(X_bf16) & 31u) == 0u);
        if (use_v2 && optc_use_mxf4_t1_t2() && t2_aligned && K >= 2048) {
            const bool use_v3 = optc_use_mxf4_dense_v3();
            if (K == 4096) {
                const bool out_pdl = optc_mxf4_z4b_producer_out_pdl();
                if (use_v3 && N >= 1024) {
                    // Wave V3: 4-warp SMEM-X (512 CTAs on gdn_out_proj [2048,4096], 2x fewer sh_x fills, 57 regs, 0B spills!)
                    if (out_pdl) {
                        mxf4_dense_gemv_t1_t2_smemx_kernel<4096, 4, 1, true><<<(N + 3) / 4, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N);
                    } else {
                        mxf4_dense_gemv_t1_t2_smemx_kernel<4096, 4, 1, false><<<(N + 3) / 4, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N);
                    }
                } else {
                    if (out_pdl) {
                        mxf4_dense_gemv_t1_t2_smemx_kernel<4096, 2, 1, true><<<(N + 1) / 2, 64, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N);
                    } else {
                        mxf4_dense_gemv_t1_t2_smemx_kernel<4096, 2, 1, false><<<(N + 1) / 2, 64, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N);
                    }
                }
            } else if (K == 2048) {
                if (use_v3 && N >= 4096) {
                    // Wave V3: 8-warp SMEM-X (1536/1280 CTAs on gdn_qkvz [12288/10240,2048], 2x fewer sh_x fills, 35 regs, 0B spills!)
                    mxf4_dense_gemv_t1_t2_smemx_kernel<2048, 8, 1><<<(N + 7) / 8, 256, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N);
                } else {
                    mxf4_dense_gemv_t1_t2_smemx_kernel<2048, 4, 1><<<(N + 3) / 4, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N);
                }
            } else {
                mxf4_dense_gemv_t1_t2_ldg128_kernel<4, 1, 2><<<(N + 1) / 2, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
            }
            return;
        }
        if (use_v2) {
            if (K <= 512 || (K & 31) != 0) {
                mxf4_dense_gemv_t1_kernel<1, 1, true, true><<<(N + 3) / 4, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
            } else if (K <= 1024) {
                // 100% warp utilization on K=1024 (`shared_down [2048,1024]` -> 512 CTAs, 0 barriers, 0 SMEM!)
                mxf4_dense_gemv_t1_kernel<1, 1, false, true><<<(N + 3) / 4, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
            } else if (K >= 4096 && N <= 4096) {
                mxf4_dense_gemv_t1_kernel<2, 4, false, true><<<(N + 1) / 2, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
            } else if (K >= 2048 && N <= 1024) {
                // 512 CTAs on qsa_kv [1024, 2048]
                mxf4_dense_gemv_t1_kernel<1, 2, false, true><<<(N + 1) / 2, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
            } else {
                // 2x X reuse + 2x MLP (512 CTAs on shared_gu [2048,2048], 2048 on qsa_q_gate, 2560 on gdn_qkvz!)
                mxf4_dense_gemv_t1_kernel<2, 2, false, true><<<(N + 3) / 4, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
            }
            return;
        }
        if (K <= 512) {
            // 1 g16/lane -> 32 lanes = 512 K-elems, 4 rows/CTA (512 CTAs on shared_dn [2048,512])
            mxf4_dense_gemv_t1_kernel<1, 1, true><<<(N + 3) / 4, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
        } else if ((K & 31) != 0) {
            mxf4_dense_gemv_t1_kernel<1, 1, true><<<(N + 3) / 4, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
        } else if (K >= 4096 && N <= 4096) {
            // 4 warps cooperate on 2 rows (1024 CTAs on gdn_out/qsa_o [2048,4096], 1 uint4 iter/warp, 2x X reuse!)
            mxf4_dense_gemv_t1_kernel<2, 4, false><<<(N + 1) / 2, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
        } else if (K >= 2048 && N <= 2048) {
            // 2 warp-pairs x 1 row/wp = 2 rows/CTA (512 CTAs on qsa_kv/shared_gu [1024,2048], 1 uint4 iter/warp!)
            mxf4_dense_gemv_t1_kernel<1, 2, false><<<(N + 1) / 2, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
        } else {
            // 2 warp-pairs x 2 rows/wp = 4 rows/CTA (2560/2048 CTAs on gdn_qkvz/qsa_q_gate, 2x X reuse + 2x MLP!)
            mxf4_dense_gemv_t1_kernel<2, 2, false><<<(N + 3) / 4, 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, N, K);
        }
        return;
    }

    // 3) T = 2..32 Blackwell Native Tensor Core + Split-K Turnstile (Tree-16/32 & SoloSpec!)
    if (T <= 32 && (K % 128 == 0)) {
        const auto* W_u32 = reinterpret_cast<const uint32_t*>(W_q4);
        // Phase 2 D1c: Coalesced BK=256 PreQ-2T MXF4 TC for batched decode T=17..32 (`c=32`)
        if (allow_d1c_b64 && decode_two_term && optc_d1c_dense_nvfp4_mode() == 1 && T > 16 && T <= 32 && (K % 256 == 0) && X_bf16 != nullptr && splitk_y_part != nullptr) {
            const int n_tiles = (N + 63) / 64;
            int sk = 1;
            if (n_tiles < 128 && splitk_done_ctr != nullptr) {
                const int n_k256 = K >> 8;
                const int sk_cap = (256 / n_tiles < n_k256) ? (256 / n_tiles) : n_k256;
                sk = sk_cap;
                if (sk < 1) sk = 1;
            }
            const size_t sk_floats = (sk > 1) ? (static_cast<size_t>(n_tiles) * sk * T * 64ULL) : 0ULL;
            const size_t q_off_f   = (sk_floats + 63ULL) & ~63ULL;
            const size_t q_u32_n   = (static_cast<size_t>(T) * (K >> 3) + 63ULL) & ~63ULL;
            const size_t s_u32_n   = (((static_cast<size_t>(T) * (K >> 4) + 3ULL) >> 2) + 63ULL) & ~63ULL;
            uint32_t* xq_hi = reinterpret_cast<uint32_t*>(splitk_y_part + q_off_f);
            uint32_t* xq_lo = xq_hi + q_u32_n;
            uint8_t*  xs_hi = reinterpret_cast<uint8_t*>(xq_lo + q_u32_n);
            uint8_t*  xs_lo = reinterpret_cast<uint8_t*>(xq_lo + q_u32_n + s_u32_n);
            const size_t total_g16 = static_cast<size_t>(T) * (K >> 4);
            quant_bf16_to_mxf4_2t_vec_kernel<<<static_cast<unsigned int>((total_g16 + 127ULL) / 128ULL), 128, 0, stream>>>(
                X_bf16, xq_hi, xs_hi, xq_lo, xs_lo, total_g16);
            mxf4_dense_preq_2t_bk256_kernel<32><<<dim3(n_tiles, sk), 256, 0, stream>>>(
                xq_hi, xs_hi, xq_lo, xs_lo, W_u32, W_s1, W_s2, Y_bf16,
                (sk > 1) ? splitk_y_part : nullptr, (sk > 1) ? splitk_done_ctr : nullptr, T, N, K);
            return;
        }
        // Milestone 1: Exact BF16-Activation x NVFP4-Weight TC decode (ZERO activation quant -> 0.0000 activation TVD vs T=1!)
        // Active by default when `decode_two_term == true`; set `OPTC_MXF4_DENSE_BF16_ACT=0` for 2-Term MXF4 A/B fallback!
        if (decode_two_term && optc_use_mxf4_dense_bf16_act() && X_bf16 != nullptr) {
            launch_mxf4_dense_bf16act_decode(
                X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream,
                splitk_y_part, splitk_done_ctr);
            return;
        }
        // Wave 10C (WT-10C): Shape-adaptive `BM_W=64` PreQ 1T decode when X was pre-quantized FREE by HC Stage 3 or shared_swiglu_mxf4_1t!
        if (want_w10c_preq) {
            const int n_tiles = (N + 63) / 64;
            const int sk = (splitk_y_part != nullptr && splitk_done_ctr != nullptr)
                ? mxf4_dense_pick_splitk_w10c_preq(N, K) : 1;
            const dim3 grid(n_tiles, sk);
            auto launch_w10c_preq = [&]<int TM>() {
                if (sk == 1) {
                    mxf4_dense_tc_decode_v2_preq_kernel<TM, false><<<grid, 256, 0, stream>>>(
                        scratch_x_q4, scratch_x_s1, W_u32, W_s1, W_s2, Y_bf16, nullptr, nullptr, T, N, K);
                } else {
                    mxf4_dense_tc_decode_v2_preq_kernel<TM, true><<<grid, 256, 0, stream>>>(
                        scratch_x_q4, scratch_x_s1, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
                }
            };
            if (T <= 8)       launch_w10c_preq.template operator()<8>();
            else if (T <= 16) launch_w10c_preq.template operator()<16>();
            else              launch_w10c_preq.template operator()<32>();
            return;
        }
        // Wave 8A2 (WT-8A2): Pre-quantized 1-Term `BM_W=32` decode for T=28..32 (ZERO redundant inline X-quant, SK<=4!)
        if (T >= 28 && !decode_two_term && optc_use_w8a2_dense() && scratch_x_q4 != nullptr && scratch_x_s1 != nullptr) {
            if (!x_already_mxf4) {
                const int k_chunks = (K >= 2048) ? 2 : 1;
                mxf4_quant_x_1t_small_t_kernel<<<dim3(T, k_chunks), 256, 0, stream>>>(
                    X_bf16, scratch_x_q4, scratch_x_s1, T, K);
            }
            const int n_tiles_32 = (N + 31) / 32;
            const int sk = (splitk_y_part != nullptr && splitk_done_ctr != nullptr)
                ? mxf4_dense_pick_splitk_preq(N, K) : 1;
            const dim3 grid(n_tiles_32, sk);
            if (T <= 8) {
                mxf4_dense_tc_t32_preq_kernel<8><<<grid, 128, 0, stream>>>(
                    scratch_x_q4, scratch_x_s1, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            } else if (T <= 16) {
                mxf4_dense_tc_t32_preq_kernel<16><<<grid, 128, 0, stream>>>(
                    scratch_x_q4, scratch_x_s1, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            } else {
                mxf4_dense_tc_t32_preq_kernel<32><<<grid, 128, 0, stream>>>(
                    scratch_x_q4, scratch_x_s1, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            }
            return;
        }
        const int n_tiles = (N + 63) / 64;
        if (use_v2) {
            const int sk = (splitk_y_part != nullptr && splitk_done_ctr != nullptr)
                ? mxf4_dense_pick_splitk_v2(N, K) : 1;
            const dim3 grid(n_tiles, sk);
            if (T <= 8) {
                if (decode_two_term)
                    mxf4_dense_tc_decode_v2_kernel<8, true><<<grid, 256, 0, stream>>>(X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
                else
                    mxf4_dense_tc_decode_v2_kernel<8, false><<<grid, 256, 0, stream>>>(X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            } else if (T <= 16) {
                if (decode_two_term)
                    mxf4_dense_tc_decode_v2_kernel<16, true><<<grid, 256, 0, stream>>>(X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
                else
                    mxf4_dense_tc_decode_v2_kernel<16, false><<<grid, 256, 0, stream>>>(X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            } else {
                if (decode_two_term)
                    mxf4_dense_tc_decode_v2_kernel<32, true><<<grid, 256, 0, stream>>>(X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
                else
                    mxf4_dense_tc_decode_v2_kernel<32, false><<<grid, 256, 0, stream>>>(X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            }
            return;
        }
        const int sk = (splitk_y_part != nullptr && splitk_done_ctr != nullptr)
            ? mxf4_dense_pick_splitk(N, K) : 1;
        const dim3 grid(n_tiles, sk);
        if (T <= 8) {
            if (decode_two_term)
                mxf4_dense_tc_decode_kernel<8, true><<<grid, 128, 0, stream>>>(X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            else
                mxf4_dense_tc_decode_kernel<8, false><<<grid, 128, 0, stream>>>(X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
        } else if (T <= 16) {
            if (decode_two_term)
                mxf4_dense_tc_decode_kernel<16, true><<<grid, 128, 0, stream>>>(X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            else
                mxf4_dense_tc_decode_kernel<16, false><<<grid, 128, 0, stream>>>(X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
        } else {
            if (decode_two_term)
                mxf4_dense_tc_decode_kernel<32, true><<<grid, 128, 0, stream>>>(X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
            else
                mxf4_dense_tc_decode_kernel<32, false><<<grid, 128, 0, stream>>>(X_bf16, W_u32, W_s1, W_s2, Y_bf16, splitk_y_part, splitk_done_ctr, T, N, K);
        }
        return;
    }

    // 4) General fallback (e.g. non-128 K or T>32 without scratch)
    const int n_blocks = (N + 3) / 4;
    if (T <= 4) {
        mxf4_dense_decode_kernel<4><<<dim3(n_blocks, 1), 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K);
    } else if (T <= 8) {
        mxf4_dense_decode_kernel<8><<<dim3(n_blocks, 1), 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K);
    } else {
        mxf4_dense_decode_kernel<16><<<dim3(n_blocks, (T + 15) / 16), 128, 0, stream>>>(X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K);
    }
}

inline void launch_mxf4_dense_linear(
    const __nv_bfloat16* X_bf16,
    const uint64_t*      W_q4,
    const uint8_t*       W_s1,
    const float*         W_s2,
    __nv_bfloat16*       Y_bf16,
    int T, int N, int K,
    cudaStream_t stream = nullptr,
    uint32_t* scratch_x_q4 = nullptr,
    uint8_t*  scratch_x_s1 = nullptr,
    bool x_already_mxf4 = false,
    float*    splitk_y_part = nullptr,
    uint32_t* splitk_done_ctr = nullptr,
    bool decode_two_term = true,
    bool canonical = false,
    bool allow_d1c_b64 = false
) {
    launch_mxf4_dense_linear_impl(
        X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream,
        scratch_x_q4, scratch_x_s1, x_already_mxf4,
        splitk_y_part, splitk_done_ctr, decode_two_term,
        optc_use_w5b3_dense_v2(), canonical, allow_d1c_b64
    );
}

} // namespace optc::kernels
