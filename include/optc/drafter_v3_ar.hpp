#pragma once
// Option C Stage 3 v3 — Production Autoregressive Rolling-KV EAGLE-3 Tree Drafter (`drafter_v3_ar.hpp`)
// Target: NVIDIA RTX 5090 (Blackwell sm_120a, 170 SMs, CUDA 13.2) — Header-Only, 100% CUDA-Graphable!
//
// Implements `optc::RollingKvArDrafterV3` matching `tools/optc-train/drafter_v3_ar.py` & `tree_verify_plan.hpp`:
//   - 1L..2L Autoregressive Rolling-KV EAGLE-3 Recurrent Decoder (`GQA 16Q/2KV, HD=128`, QK-RMSNorm, NeoX RoPE)
//   - Shared target `embed_tokens` binding (0 extra VRAM for embeddings!)
//   - Rolling-KV ring (`W=2048`) + `tap_ctx` ring + Last-Layer deterministic Ward-16 evicted KV centroids
//   - Zero-copy `rollback_to(pos)` + `min_pos` prefix-cache floor + CUDA-graphed `ingest_taps` (`1..16`)
//   - Fast Blackwell NVFP4 AR Kernels (`B_frontier = 1..4`):
//       * Vectorized `uint4` (128-bit = 2 g16 groups) `ldg_stream` + `cvt.rn.f16x2.e2m1x2` FP16x2 FMA (`B = 1..3`)
//       * Blackwell Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` NVFP4 (`B = 4..16`)
//         with 32B-sector coalesced loads, warp-shuffle broadcast, exact per-g16 FP32 scales, and 0 register spills!
//   - Fused `32K` H64-INT6 Draft Head + Online LogSumExp + Per-Session `DynamicCopyHead` (`<= 512` OOV tokens)
//     -> Unified Top-8 + exact `log_softmax` over `32K + N_oov` with zero 32K FP32 logit write on the hot path!
//   - CUDA-Graphed `step_ar(B)` (`B in {1, 2, 3, 4}`) + Adaptive `Tree-16` Expansion with Causal Confidence Width
//     emitting a ready-to-verify `optc::TreeVerifyPlan` (`T in {4, 8, 12, 16}`).

#include "optc/engine.hpp"
#include "optc/tree_verify_plan.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace optc {

namespace v3 {

static constexpr int kMaxFrontier      = 4;    // Graphed AR frontier batch sizes B in {1, 2, 3, 4}
static constexpr int kMaxBatchLinear   = 16;   // Max batch size for linear helpers (ingest / TC)
static constexpr int kMaxTreeKvSlots   = 64;   // 1 root + up to 4*15=60 frontier nodes <= 64 (supports max_depth <= 15!)
static constexpr int kAttnSplits       = 8;    // Split-K attention partitions
static constexpr int kMaxIngestChunk   = 64;
static constexpr int kMaxGraphedIngest = 32;   // Supports uncapped SAM n_commit <= 32!
static constexpr int kMaxOovTokens     = 512;  // DynamicCopyHead per-session OOV capacity
static constexpr int kTopKOut          = 8;    // Top-K candidates returned per frontier node
static constexpr int kNvfp4SplitKMaxBlks = 170;
static constexpr int kNvfp4SplitKMaxSK   = 4;

enum class LinearFmt : uint8_t {
    BF16     = 0,
    H64_INT6 = 1,
    NVFP4    = 2,
};

inline const char* linear_fmt_name(LinearFmt f) {
    switch (f) {
        case LinearFmt::BF16:     return "BF16";
        case LinearFmt::H64_INT6: return "H64-INT6";
        case LinearFmt::NVFP4:    return "NVFP4";
    }
    return "UNKNOWN";
}

struct LinearView {
    LinearFmt fmt = LinearFmt::BF16;
    H64Int6WeightView h64{};
    const uint64_t* nvfp4_q4 = nullptr;
    const uint8_t*  nvfp4_s1 = nullptr;
    const float*    nvfp4_s2 = nullptr;
    const __nv_bfloat16* bf16 = nullptr;
    int N = 0;
    int K = 0;
};

struct BlockWeights {
    const float* attn_norm = nullptr; // FP32 [H]
    const float* q_norm    = nullptr; // FP32 [HD]
    const float* k_norm    = nullptr; // FP32 [HD]
    const float* mlp_norm  = nullptr; // FP32 [H]
    LinearView q_proj, k_proj, v_proj, o_proj;
    LinearView gate_proj, up_proj, down_proj;
};

struct CopyHeadWeights {
    bool enabled = false;
    int rank = 0;
    const __nv_bfloat16* w_down = nullptr;     // BF16 [R, H]
    const __nv_bfloat16* w_up   = nullptr;     // BF16 [H, R]
    const float*         copy_scale = nullptr; // FP32 [1]
    const float*         copy_bias  = nullptr; // FP32 [1]
};

// Device-side dynamic parameters uploaded via 128B pinned H2D before each CUDA-graphed `step_ar(B)`!
struct ArStepStateDevice {
    int32_t anchor_pos;
    int32_t ring_start_swa;
    int32_t ring_start_l4;
    int32_t n_active_ward_cent;
    int32_t n_tree_kv_prev;
    int32_t n_oov;
    int32_t use_ext_h_prev;
    int32_t active_b_mode;                 // 0 = legacy (use B_launch), <0 = skip step (early-stopped), >0 = active B
    int32_t  token_ids[kMaxFrontier];
    int32_t  positions[kMaxFrontier];
    int32_t  parent_kv_slot[kMaxFrontier]; // < 0 -> depth 0 (read RingTapCtx[(anchor_pos-1)%ring] or ext_h_prev)
    int32_t  dst_kv_slot[kMaxFrontier];    // slot in dTreeK/dTreeV/dTreeHOut [0..63]
    uint64_t anc_kv_mask[kMaxFrontier];    // bit s set iff tree KV slot s (< n_tree_kv_prev) is an ancestor
};

static constexpr int kMaxGpuTreePool = 512; // 1 root + 8 d1 + 14*(4*8) = 457 <= 512

struct GpuTreeInitParams {
    int32_t anchor_id;
    int32_t anchor_pos;
    int32_t ring_start_swa;
    int32_t ring_start_l4;
    int32_t n_active_ward_cent;
    int32_t n_oov;
    int32_t use_ext_h_prev;
    int32_t max_nodes;
    int32_t max_depth;
    int32_t beam_w;
    int32_t k_branch;
    int32_t min_k;
    float   conf_thresh;
    float   branch_ratio;
    int32_t preserve_greedy_spine;
    int32_t pack_bucket_4;
};

struct GpuTree16State {
    int32_t  pool_size;
    int32_t  n_kv_used;
    int32_t  stopped_depth;
    int32_t  greedy_pid;
    int32_t  frontier_size;
    int32_t  done;
    int32_t  frontier_pids[kMaxFrontier];

    int32_t  pool_tok[kMaxGpuTreePool];
    int32_t  pool_parent[kMaxGpuTreePool];
    int32_t  pool_depth[kMaxGpuTreePool];
    float    pool_cum_logp[kMaxGpuTreePool];
    int32_t  pool_kv_slot[kMaxGpuTreePool];
    uint64_t pool_anc_kv_mask[kMaxGpuTreePool];
    uint8_t  pool_is_greedy[kMaxGpuTreePool];
};

struct GpuTreePlanMapped {
    int32_t  size;
    int32_t  stopped_depth;
    int32_t  _pad0;
    int32_t  _pad1;
    int32_t  token_ids[kTreeVerifyMaxNodes];
    int32_t  parent_idx[kTreeVerifyMaxNodes];
    int32_t  depth[kTreeVerifyMaxNodes];
    float    cum_logp[kTreeVerifyMaxNodes];
    uint32_t ancestor_mask[kTreeVerifyMaxNodes];
    int32_t  gdn_conv_tap[kTreeVerifyMaxNodes][3];
    int32_t  ple_conv_tap[kTreeVerifyMaxNodes][3];
};

__device__ __forceinline__ int v3_eff_batch(const ArStepStateDevice* st, int B_launch) {
    if (st == nullptr) return B_launch;
    const int ab = st->active_b_mode;
    if (ab == 0) return B_launch;
    if (ab < 0)  return 0;
    return (ab < B_launch) ? ab : B_launch;
}

__device__ __forceinline__ float v3_exact_expf(float x) {
    return static_cast<float>(exp(static_cast<double>(x)));
}

struct IngestStateDevice {
    int32_t base_pos;
    int32_t tap_T;
    int32_t n_take;
    int32_t row_offset;
};

// ============================================================================
// JSON metadata helper
// ============================================================================
inline bool parse_json_int_or_bool(const std::string& json, const std::string& key, int& out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
    if (pos >= json.size()) return false;
    if (json.compare(pos, 4, "true") == 0) { out = 1; return true; }
    if (json.compare(pos, 5, "false") == 0) { out = 0; return true; }
    char* endp = nullptr;
    double v = std::strtod(json.c_str() + pos, &endp);
    if (endp == json.c_str() + pos) return false;
    out = static_cast<int>(std::llround(v));
    return true;
}

// ============================================================================
// 1) RMSNorm, Conversions & Ingest Tap Scatter Kernels
// ============================================================================
__global__ void v3_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float*         __restrict__ w,
    __nv_bfloat16*       __restrict__ Y,
    int N_rows, int D, float eps,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_N = v3_eff_batch(st_batch, N_rows);
    const int r = blockIdx.x;
    if (r >= eff_N) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = X + static_cast<size_t>(r) * D;
    __nv_bfloat16* yr = Y + static_cast<size_t>(r) * D;

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float v = __bfloat162float(xr[i]);
        ss = fmaf(v, v, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        const int nw = (blockDim.x + 31) >> 5;
        float v = (tid < nw) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(v, static_cast<float>(D)) + eps));
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < D; i += blockDim.x) {
        yr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * w[i]);
    }
}

// Fused RMSNorm -> FP16 (rounded through BF16 for bit-exact parity with PyTorch BF16!)
__global__ void v3_rmsnorm_fp16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float*         __restrict__ w,
    __half*              __restrict__ Y_h,
    int N_rows, int D, float eps,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_N = v3_eff_batch(st_batch, N_rows);
    const int r = blockIdx.x;
    if (r >= eff_N) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = X + static_cast<size_t>(r) * D;
    __half* yr = Y_h + static_cast<size_t>(r) * D;

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float v = __bfloat162float(xr[i]);
        ss = fmaf(v, v, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        const int nw = (blockDim.x + 31) >> 5;
        float v = (tid < nw) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(v, static_cast<float>(D)) + eps));
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < D; i += blockDim.x) {
        const __nv_bfloat16 y_bf = __float2bfloat16(__bfloat162float(xr[i]) * inv * w[i]);
        yr[i] = __float2half(__bfloat162float(y_bf));
    }
}

// Fused RMSNorm + scatter into RingTapCtx[(base_pos + t) % ring_size] (during ingest_taps!)
__global__ void v3_tap_norm_scatter_ring_kernel(
    __nv_bfloat16*       __restrict__ X_ctx,      // [tc, H] in-place normalized
    const float*         __restrict__ tap_norm_w, // [H]
    __nv_bfloat16*       __restrict__ RingTapCtx, // [ring_size, H]
    const IngestStateDevice* __restrict__ st,     // optional device state (nullptr -> use base_pos_arg)
    int base_pos_arg, int tc, int H, int ring_size, float eps
) {
    const int r = blockIdx.x;
    if (r >= tc) return;
    const int tid = threadIdx.x;
    const int base_pos = (st != nullptr) ? st->base_pos : base_pos_arg;
    const int slot = (base_pos + r) % ring_size;

    __nv_bfloat16* xr = X_ctx + static_cast<size_t>(r) * H;
    __nv_bfloat16* dst = RingTapCtx + static_cast<size_t>(slot) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const float v = __bfloat162float(xr[i]);
        ss = fmaf(v, v, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        const int nw = (blockDim.x + 31) >> 5;
        float v = (tid < nw) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(v, static_cast<float>(H)) + eps));
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < H; i += blockDim.x) {
        const __nv_bfloat16 y = __float2bfloat16(__bfloat162float(xr[i]) * inv * tap_norm_w[i]);
        xr[i]  = y;
        dst[i] = y;
    }
}

__global__ void v3_gather_engine_taps_kernel(
    const __nv_bfloat16* __restrict__ dTapBuf,
    __nv_bfloat16*       __restrict__ out_taps,
    const IngestStateDevice* __restrict__ st,
    int tap_T_arg, int n_take, int n_taps, int H
) {
    const int tot = n_take * n_taps * H;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    const int flat_row = idx / (n_taps * H);
    const int rem = idx - flat_row * (n_taps * H);
    const int tp = rem / H;
    const int h  = rem - tp * H;
    const int tap_T = (st != nullptr) ? st->tap_T : tap_T_arg;
    const int row_off = (st != nullptr) ? st->row_offset : 0;
    out_taps[idx] = dTapBuf[(static_cast<size_t>(tp) * tap_T + row_off + flat_row) * H + h];
}

__global__ void v3_bf16_to_fp16_kernel(
    const __nv_bfloat16* __restrict__ X,
    __half*              __restrict__ X_h,
    int N,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    if (st_batch != nullptr && v3_eff_batch(st_batch, 1) <= 0) return;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < N) {
        const uint2 raw = *reinterpret_cast<const uint2*>(X + i);
        const auto* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
        __half2 h0 = __float22half2_rn(__bfloat1622float2(b[0]));
        __half2 h1 = __float22half2_rn(__bfloat1622float2(b[1]));
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(X_h + i) = out;
    } else {
        for (int j = i; j < N && j < i + 4; ++j) X_h[j] = __float2half(__bfloat162float(X[j]));
    }
}

// ============================================================================
// 2) Fused EAGLE-3 Step Input Builder:
//    `[RMSNorm(h_prev) || RMSNorm(embed_tokens[tok_id])]` -> `[B, 2*H]` (FP16 or BF16)
//    Grid: `(B, 2)`, Block: `256`. Zero extra HBM copies!
// ============================================================================
template <bool OUT_FP16>
__global__ void v3_eagle3_fuse_input_kernel(
    const __nv_bfloat16*     __restrict__ RingTapCtx,     // [ring_size, H]
    const __nv_bfloat16*     __restrict__ TreeHOut,       // [kMaxTreeKvSlots, H]
    const __nv_bfloat16*     __restrict__ ExtHPrev,       // optional [B, H] when st->use_ext_h_prev != 0
    const __nv_bfloat16*     __restrict__ embed_table,    // [V_target, H]
    const float*             __restrict__ fusion_h_norm,  // [H]
    const float*             __restrict__ fusion_e_norm,  // [H]
    const ArStepStateDevice* __restrict__ st,
    void*                    __restrict__ Out_2H,         // [B, 2*H] __half (OUT_FP16) or __nv_bfloat16
    int B, int H, int ring_size, float eps
) {
    const int eff_B = v3_eff_batch(st, B);
    const int b = blockIdx.x;
    const int half_sel = blockIdx.y; // 0 = h_prev, 1 = tok_embed
    if (b >= eff_B || half_sel >= 2) return;
    const int tid = threadIdx.x;

    const __nv_bfloat16* src = nullptr;
    const float* nw = nullptr;
    if (half_sel == 0) {
        const int p_slot = st->parent_kv_slot[b];
        if (st->use_ext_h_prev != 0 && ExtHPrev != nullptr) {
            src = ExtHPrev + static_cast<size_t>(b) * H;
        } else if (p_slot >= 0) {
            src = TreeHOut + static_cast<size_t>(p_slot) * H;
        } else {
            const int tap_slot = (st->anchor_pos > 0) ? ((st->anchor_pos - 1) % ring_size) : 0;
            src = RingTapCtx + static_cast<size_t>(tap_slot) * H;
        }
        nw = fusion_h_norm;
    } else {
        const int32_t tok = st->token_ids[b];
        src = embed_table + static_cast<size_t>(tok) * H;
        nw = fusion_e_norm;
    }

    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const float v = __bfloat162float(__ldg(src + i));
        ss = fmaf(v, v, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        const int nw_cnt = (blockDim.x + 31) >> 5;
        float v = (tid < nw_cnt) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(v, static_cast<float>(H)) + eps));
    }
    __syncthreads();
    const float inv = sm[0];

    const size_t dst_off = static_cast<size_t>(b) * (2 * H) + static_cast<size_t>(half_sel) * H;
    if constexpr (OUT_FP16) {
        __half* dst = static_cast<__half*>(Out_2H) + dst_off;
        for (int i = tid; i < H; i += blockDim.x) {
            const __nv_bfloat16 y_bf = __float2bfloat16(__bfloat162float(__ldg(src + i)) * inv * nw[i]);
            dst[i] = __float2half(__bfloat162float(y_bf));
        }
    } else {
        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(Out_2H) + dst_off;
        for (int i = tid; i < H; i += blockDim.x) {
            dst[i] = __float2bfloat16(__bfloat162float(__ldg(src + i)) * inv * nw[i]);
        }
    }
}

// ============================================================================
// 3) Blackwell Fast NVFP4 Kernels — Path A: Vectorized `uint4` (32 E2M1 / load)
//    `ldg_stream_u4` + `cvt.rn.f16x2.e2m1x2` FP16x2 FMA (B = 1..3, 0 spills, 170-SM saturated!)
// ============================================================================

// Helper: accumulate one g16 group (uint64_t q16 + UE4M3 s1) across TILE_M activations into acc[TILE_M]
template <int TILE_M>
__device__ __forceinline__ void nvfp4_accum_g16(
    uint64_t q16, uint8_t s1_bits, float s2,
    const __half* __restrict__ X_h, int m_base, int nm, int K, int k_off,
    float (&acc)[TILE_M]
) {
    const float sc = fmaxf(kernels::decode_ue4m3(s1_bits) * s2, 1e-12f);
    __half2 w[8];
    kernels::decode_e2m1x16_to_h2(q16, w);
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < nm) {
            const __half* xm = X_h + static_cast<size_t>(m_base + t) * K + k_off;
            const uint4 r0 = *reinterpret_cast<const uint4*>(xm);
            const uint4 r1 = *reinterpret_cast<const uint4*>(xm + 8);
            __half2 xh[8];
            const auto* h0 = reinterpret_cast<const __half2*>(&r0);
            const auto* h1 = reinterpret_cast<const __half2*>(&r1);
            xh[0] = h0[0]; xh[1] = h0[1]; xh[2] = h0[2]; xh[3] = h0[3];
            xh[4] = h1[0]; xh[5] = h1[1]; xh[6] = h1[2]; xh[7] = h1[3];
            acc[t] = fmaf(kernels::dot8_h2(w, xh), sc, acc[t]);
        }
    }
}

// (3a) Vectorized uint4 NVFP4 Linear (+ optional residual add): 2 warps/row (64 threads/CTA, 1 row/CTA -> 2048 CTAs!)
template <int TILE_M, bool ADD_RESIDUAL>
__global__ void __launch_bounds__(64, (TILE_M <= 2) ? 16 : ((TILE_M <= 4) ? 12 : 8)) v3_nvfp4_linear_u4_kernel(
    const __half*   __restrict__ X_h,
    const uint64_t* __restrict__ W_q4,
    const uint8_t*  __restrict__ W_s1,
    const float*    __restrict__ W_s2,
    __nv_bfloat16*  __restrict__ Y, // [M, N] (written or += residual)
    int M, int N, int K,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_M = v3_eff_batch(st_batch, M);
    if (eff_M <= 0) return;
    const int row = blockIdx.x;
    if (row >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int n_g16 = K >> 4;
    const int n_pairs = n_g16 >> 1; // pairs of consecutive g16 groups = 16B uint4 load!
    const size_t off0 = static_cast<size_t>(row) * n_g16;
    const float s2 = __ldg(W_s2);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    __shared__ float sm_red[TILE_M];

    for (int m_base = 0; m_base < eff_M; m_base += TILE_M) {
        const int nm = min(TILE_M, eff_M - m_base);
        float acc[TILE_M];
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

        for (int gp = warp * 32 + lane; gp < n_pairs; gp += 64) {
            const int g0 = gp << 1;
            const uint4 rq = kernels::ldg_stream_u4(
                reinterpret_cast<const uint4*>(W_q4 + off0 + g0), l2_pol);
            const uint16_t rs = kernels::ldg_stream_u16(
                reinterpret_cast<const uint16_t*>(W_s1 + off0 + g0), l2_pol);
            const uint64_t q_lo = static_cast<uint64_t>(rq.x) | (static_cast<uint64_t>(rq.y) << 32);
            const uint64_t q_hi = static_cast<uint64_t>(rq.z) | (static_cast<uint64_t>(rq.w) << 32);
            nvfp4_accum_g16<TILE_M>(q_lo, static_cast<uint8_t>(rs & 0xFFu), s2, X_h, m_base, nm, K, g0 * 16, acc);
            nvfp4_accum_g16<TILE_M>(q_hi, static_cast<uint8_t>(rs >> 8),   s2, X_h, m_base, nm, K, (g0 + 1) * 16, acc);
        }
        // Tail if n_g16 is odd (K % 32 == 16)
        if ((n_g16 & 1) && warp == 0 && lane == 0) {
            const int g_last = n_g16 - 1;
            nvfp4_accum_g16<TILE_M>(
                kernels::ldg_stream_u64(W_q4 + off0 + g_last, l2_pol),
                kernels::ldg_stream_u8(W_s1 + off0 + g_last, l2_pol),
                s2, X_h, m_base, nm, K, g_last * 16, acc);
        }

        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < nm) {
                float v = acc[t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                acc[t] = v;
                if (warp == 1 && lane == 0) sm_red[t] = v;
            }
        }
        __syncthreads();
        if (warp == 0 && lane == 0) {
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < nm) {
                    const size_t off = static_cast<size_t>(m_base + t) * N + row;
                    const float val = acc[t] + sm_red[t];
                    if constexpr (ADD_RESIDUAL) {
                        const float proj_bf = __bfloat162float(__float2bfloat16(val));
                        Y[off] = __float2bfloat16(__bfloat162float(Y[off]) + proj_bf);
                    } else {
                        Y[off] = __float2bfloat16(val);
                    }
                }
            }
        }
        if (m_base + TILE_M < eff_M) __syncthreads();
    }
}

// (3b) Vectorized uint4 Fused Q + K + V NVFP4 GEMV (1 row/CTA, 2 warps/CTA -> 2560 CTAs on RTX 5090!)
template <int TILE_M>
__global__ void __launch_bounds__(64, (TILE_M <= 2) ? 16 : ((TILE_M <= 4) ? 12 : 8)) v3_nvfp4_qkv_u4_kernel(
    const __half*   __restrict__ X_h,
    const uint64_t* __restrict__ q_q4, const uint8_t* __restrict__ q_s1, const float* __restrict__ q_s2,
    const uint64_t* __restrict__ k_q4, const uint8_t* __restrict__ k_s1, const float* __restrict__ k_s2,
    const uint64_t* __restrict__ v_q4, const uint8_t* __restrict__ v_s1, const float* __restrict__ v_s2,
    __nv_bfloat16*  __restrict__ Y_q,
    __nv_bfloat16*  __restrict__ Y_k,
    __nv_bfloat16*  __restrict__ Y_v,
    int M, int N_q, int N_k, int N_v, int K,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_M = v3_eff_batch(st_batch, M);
    if (eff_M <= 0) return;
    const int g_row = blockIdx.x;
    const int N_tot = N_q + N_k + N_v;
    if (g_row >= N_tot) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const uint64_t* W_q4;
    const uint8_t*  W_s1;
    const float*    W_s2;
    __nv_bfloat16*  Y_out;
    int local_row, N_out;
    if (g_row < N_q) {
        W_q4 = q_q4; W_s1 = q_s1; W_s2 = q_s2; Y_out = Y_q; local_row = g_row; N_out = N_q;
    } else if (g_row < N_q + N_k) {
        W_q4 = k_q4; W_s1 = k_s1; W_s2 = k_s2; Y_out = Y_k; local_row = g_row - N_q; N_out = N_k;
    } else {
        W_q4 = v_q4; W_s1 = v_s1; W_s2 = v_s2; Y_out = Y_v; local_row = g_row - N_q - N_k; N_out = N_v;
    }

    const int n_g16 = K >> 4;
    const int n_pairs = n_g16 >> 1;
    const size_t off0 = static_cast<size_t>(local_row) * n_g16;
    const float s2 = __ldg(W_s2);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    __shared__ float sm_red[TILE_M];

    for (int m_base = 0; m_base < eff_M; m_base += TILE_M) {
        const int nm = min(TILE_M, eff_M - m_base);
        float acc[TILE_M];
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

        for (int gp = warp * 32 + lane; gp < n_pairs; gp += 64) {
            const int g0 = gp << 1;
            const uint4 rq = kernels::ldg_stream_u4(
                reinterpret_cast<const uint4*>(W_q4 + off0 + g0), l2_pol);
            const uint16_t rs = kernels::ldg_stream_u16(
                reinterpret_cast<const uint16_t*>(W_s1 + off0 + g0), l2_pol);
            const uint64_t q_lo = static_cast<uint64_t>(rq.x) | (static_cast<uint64_t>(rq.y) << 32);
            const uint64_t q_hi = static_cast<uint64_t>(rq.z) | (static_cast<uint64_t>(rq.w) << 32);
            nvfp4_accum_g16<TILE_M>(q_lo, static_cast<uint8_t>(rs & 0xFFu), s2, X_h, m_base, nm, K, g0 * 16, acc);
            nvfp4_accum_g16<TILE_M>(q_hi, static_cast<uint8_t>(rs >> 8),   s2, X_h, m_base, nm, K, (g0 + 1) * 16, acc);
        }

        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < nm) {
                float v = acc[t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                acc[t] = v;
                if (warp == 1 && lane == 0) sm_red[t] = v;
            }
        }
        __syncthreads();
        if (warp == 0 && lane == 0) {
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < nm) {
                    Y_out[static_cast<size_t>(m_base + t) * N_out + local_row] = __float2bfloat16(acc[t] + sm_red[t]);
                }
            }
        }
        if (m_base + TILE_M < eff_M) __syncthreads();
    }
}

// (3c) Vectorized uint4 Fused Gate + Up + SwiGLU NVFP4 GEMV (1 row/warp, 2 warps/CTA -> 2048 CTAs!)
template <int TILE_M, bool OUT_FP16>
__global__ void __launch_bounds__(64, (TILE_M <= 4) ? 16 : 8) v3_nvfp4_gate_up_swiglu_u4_kernel(
    const __half*   __restrict__ X_h,
    const uint64_t* __restrict__ Wg_q4, const uint8_t* __restrict__ Wg_s1, const float* __restrict__ Wg_s2,
    const uint64_t* __restrict__ Wu_q4, const uint8_t* __restrict__ Wu_s1, const float* __restrict__ Wu_s2,
    void*           __restrict__ Y_void,
    int M, int N, int K,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_M = v3_eff_batch(st_batch, M);
    if (eff_M <= 0) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 2 + warp;
    if (row >= N) return;

    const int n_g16 = K >> 4;
    const int n_pairs = n_g16 >> 1;
    const size_t off0 = static_cast<size_t>(row) * n_g16;
    const float s2g = __ldg(Wg_s2);
    const float s2u = __ldg(Wu_s2);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    for (int m_base = 0; m_base < eff_M; m_base += TILE_M) {
        const int nm = min(TILE_M, eff_M - m_base);
        float ag[TILE_M], au[TILE_M];
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

        for (int gp = lane; gp < n_pairs; gp += 32) {
            const int g0 = gp << 1;
            const uint4 rqg = kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(Wg_q4 + off0 + g0), l2_pol);
            const uint4 rqu = kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(Wu_q4 + off0 + g0), l2_pol);
            const uint16_t rsg = kernels::ldg_stream_u16(reinterpret_cast<const uint16_t*>(Wg_s1 + off0 + g0), l2_pol);
            const uint16_t rsu = kernels::ldg_stream_u16(reinterpret_cast<const uint16_t*>(Wu_s1 + off0 + g0), l2_pol);

            // Process group g0, then group g0+1 (reusing the same 8 __half2 decode registers -> 0 spills!)
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const uint64_t qg = (half_i == 0)
                    ? (static_cast<uint64_t>(rqg.x) | (static_cast<uint64_t>(rqg.y) << 32))
                    : (static_cast<uint64_t>(rqg.z) | (static_cast<uint64_t>(rqg.w) << 32));
                const uint64_t qu = (half_i == 0)
                    ? (static_cast<uint64_t>(rqu.x) | (static_cast<uint64_t>(rqu.y) << 32))
                    : (static_cast<uint64_t>(rqu.z) | (static_cast<uint64_t>(rqu.w) << 32));
                const float scg = fmaxf(kernels::decode_ue4m3(static_cast<uint8_t>((rsg >> (half_i * 8)) & 0xFFu)) * s2g, 1e-12f);
                const float scu = fmaxf(kernels::decode_ue4m3(static_cast<uint8_t>((rsu >> (half_i * 8)) & 0xFFu)) * s2u, 1e-12f);
                __half2 wg[8], wu[8];
                kernels::decode_e2m1x16_to_h2(qg, wg);
                kernels::decode_e2m1x16_to_h2(qu, wu);
                const int k_off = (g0 + half_i) * 16;

                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (t < nm) {
                        const __half* xm = X_h + static_cast<size_t>(m_base + t) * K + k_off;
                        const uint4 r0 = *reinterpret_cast<const uint4*>(xm);
                        const uint4 r1 = *reinterpret_cast<const uint4*>(xm + 8);
                        __half2 xh[8];
                        const auto* h0 = reinterpret_cast<const __half2*>(&r0);
                        const auto* h1 = reinterpret_cast<const __half2*>(&r1);
                        xh[0] = h0[0]; xh[1] = h0[1]; xh[2] = h0[2]; xh[3] = h0[3];
                        xh[4] = h1[0]; xh[5] = h1[1]; xh[6] = h1[2]; xh[7] = h1[3];
                        ag[t] = fmaf(kernels::dot8_h2(wg, xh), scg, ag[t]);
                        au[t] = fmaf(kernels::dot8_h2(wu, xh), scu, au[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < nm) {
                float vg = ag[t], vu = au[t];
                for (int o = 16; o > 0; o >>= 1) {
                    vg += __shfl_down_sync(0xffffffffu, vg, o);
                    vu += __shfl_down_sync(0xffffffffu, vu, o);
                }
                if (lane == 0) {
                    const float gv = __bfloat162float(__float2bfloat16(vg));
                    const float uv = __bfloat162float(__float2bfloat16(vu));
                    const __nv_bfloat16 mid_bf = __float2bfloat16(__fdiv_rn(gv, 1.0f + expf(-gv)) * uv);
                    const size_t off = static_cast<size_t>(m_base + t) * N + row;
                    if constexpr (OUT_FP16) {
                        static_cast<__half*>(Y_void)[off] = __float2half(__bfloat162float(mid_bf));
                    } else {
                        static_cast<__nv_bfloat16*>(Y_void)[off] = mid_bf;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4) Blackwell Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
//    NVFP4 Kernels for B = 4..16 (32B-sector coalesced loads, 0 SMEM for A/B, 0 spills!)
//    Computes W_tile[16, 16] x X_tile[16, 8] -> D_tile[16, 8] per exact NVFP4 g16 group!
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t decode_e2m1x2_bits(uint32_t byte8) {
    const __half2 h2 = kernels::decode_e2m1x2_h2(byte8);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// (4a) Tensor-Core NVFP4 Linear (+ optional residual add): 16 output rows/CTA, 4 split-K warps/CTA (128 threads)
template <bool ADD_RESIDUAL>
__global__ void __launch_bounds__(128, 8) v3_nvfp4_tc_m16n8k16_kernel(
    const __half*   __restrict__ X_h,  // [M, K] (K % 64 == 0, N % 16 == 0)
    const uint64_t* __restrict__ W_q4, // [N, K/16]
    const uint8_t*  __restrict__ W_s1, // [N, K/16]
    const float*    __restrict__ W_s2, // [1]
    __nv_bfloat16*  __restrict__ Y,    // [M, N]
    int M, int N, int K,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_M = v3_eff_batch(st_batch, M);
    if (eff_M <= 0) return;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N) return;

    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;        // 0..7
    const int t    = lane & 3;         // 0..3

    const int r0 = row_base + grp;
    const int r1 = row_base + grp + 8;
    const int n_g16 = K >> 4;
    const size_t off_r0 = static_cast<size_t>(r0) * n_g16;
    const size_t off_r1 = static_cast<size_t>(r1) * n_g16;
    const float s2 = __ldg(W_s2);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    __shared__ float sm_acc[4][16][8];

    for (int m_base = 0; m_base < eff_M; m_base += 8) {
        const int nm = min(8, eff_M - m_base);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        // Each warp walks 4 consecutive g16 groups (32B sector per row across t=0..3!) per iteration
        for (int g_base = warp * 4; g_base < n_g16; g_base += 16) {
            const int g_load = g_base + t;
            const unsigned long long q0_mine = kernels::ldg_stream_u64(W_q4 + off_r0 + g_load, l2_pol);
            const unsigned long long q1_mine = kernels::ldg_stream_u64(W_q4 + off_r1 + g_load, l2_pol);
            const uint32_t s0_mine = static_cast<uint32_t>(kernels::ldg_stream_u8(W_s1 + off_r0 + g_load, l2_pol));
            const uint32_t s1_mine = static_cast<uint32_t>(kernels::ldg_stream_u8(W_s1 + off_r1 + g_load, l2_pol));

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int src_lane = (grp << 2) | ks;
                const uint64_t q0 = static_cast<uint64_t>(__shfl_sync(0xffffffffu, q0_mine, src_lane));
                const uint64_t q1 = static_cast<uint64_t>(__shfl_sync(0xffffffffu, q1_mine, src_lane));
                const uint8_t sb0 = static_cast<uint8_t>(__shfl_sync(0xffffffffu, s0_mine, src_lane));
                const uint8_t sb1 = static_cast<uint8_t>(__shfl_sync(0xffffffffu, s1_mine, src_lane));
                const float sc0 = fmaxf(kernels::decode_ue4m3(sb0) * s2, 1e-12f);
                const float sc1 = fmaxf(kernels::decode_ue4m3(sb1) * s2, 1e-12f);

                const uint32_t a0 = decode_e2m1x2_bits(static_cast<uint32_t>(q0 >> (t * 8)));
                const uint32_t a1 = decode_e2m1x2_bits(static_cast<uint32_t>(q1 >> (t * 8)));
                const uint32_t a2 = decode_e2m1x2_bits(static_cast<uint32_t>(q0 >> ((t + 4) * 8)));
                const uint32_t a3 = decode_e2m1x2_bits(static_cast<uint32_t>(q1 >> ((t + 4) * 8)));

                uint32_t b0 = 0u, b1 = 0u;
                if (grp < nm) {
                    const int k_off = (g_base + ks) * 16;
                    const __half* xm = X_h + static_cast<size_t>(m_base + grp) * K + k_off;
                    b0 = *reinterpret_cast<const uint32_t*>(xm + t * 2);
                    b1 = *reinterpret_cast<const uint32_t*>(xm + 8 + t * 2);
                }

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                acc0 = fmaf(d0, sc0, acc0);
                acc1 = fmaf(d1, sc0, acc1);
                acc2 = fmaf(d2, sc1, acc2);
                acc3 = fmaf(d3, sc1, acc3);
            }
        }

        sm_acc[warp][grp][t * 2 + 0]     = acc0;
        sm_acc[warp][grp][t * 2 + 1]     = acc1;
        sm_acc[warp][grp + 8][t * 2 + 0] = acc2;
        sm_acc[warp][grp + 8][t * 2 + 1] = acc3;
        __syncthreads();

        if (warp == 0) {
            const int c0 = t * 2;
            const int c1 = t * 2 + 1;
            const float v0 = sm_acc[0][grp][c0]     + sm_acc[1][grp][c0]     + sm_acc[2][grp][c0]     + sm_acc[3][grp][c0];
            const float v1 = sm_acc[0][grp][c1]     + sm_acc[1][grp][c1]     + sm_acc[2][grp][c1]     + sm_acc[3][grp][c1];
            const float v2 = sm_acc[0][grp + 8][c0] + sm_acc[1][grp + 8][c0] + sm_acc[2][grp + 8][c0] + sm_acc[3][grp + 8][c0];
            const float v3 = sm_acc[0][grp + 8][c1] + sm_acc[1][grp + 8][c1] + sm_acc[2][grp + 8][c1] + sm_acc[3][grp + 8][c1];

            auto store_elem = [&](int c, int r, float val) {
                if (c < nm) {
                    const size_t off = static_cast<size_t>(m_base + c) * N + r;
                    if constexpr (ADD_RESIDUAL) {
                        const float pbf = __bfloat162float(__float2bfloat16(val));
                        Y[off] = __float2bfloat16(__bfloat162float(Y[off]) + pbf);
                    } else {
                        Y[off] = __float2bfloat16(val);
                    }
                }
            };
            store_elem(c0, r0, v0);
            store_elem(c1, r0, v1);
            store_elem(c0, r1, v2);
            store_elem(c1, r1, v3);
        }
        if (m_base + 8 < eff_M) __syncthreads();
    }
}

// (4a-sk) 170-SM Split-K Turnstile Tensor-Core NVFP4 Linear (`M <= 8`, `N/16 < 170`, `SK in {2, 4}`)
// Deterministic fixed-order reduction in the last arriving CTA + self-resetting turnstile (100% CUDA-Graph safe, 0 spills!)
template <bool ADD_RESIDUAL>
__global__ void __launch_bounds__(128, 8) v3_nvfp4_tc_m16n8k16_splitk_kernel(
    const __half*   __restrict__ X_h,      // [M, K] (M <= 8, K % 64 == 0, N % 16 == 0)
    const uint64_t* __restrict__ W_q4,     // [N, K/16]
    const uint8_t*  __restrict__ W_s1,     // [N, K/16]
    const float*    __restrict__ W_s2,     // [1]
    __nv_bfloat16*  __restrict__ Y,        // [M, N]
    float*          __restrict__ d_part,   // [N/16, SK, 16, 8]
    uint32_t*       __restrict__ d_done,   // [N/16] self-resetting turnstile
    int M, int N, int K, int SK,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_M = v3_eff_batch(st_batch, M);
    if (eff_M <= 0) return;
    const int row_blk  = blockIdx.x;
    const int sk       = blockIdx.y;
    const int row_base = row_blk * 16;
    if (row_base >= N || sk >= SK) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t    = lane & 3;

    const int r0 = row_base + grp;
    const int r1 = row_base + grp + 8;
    const int n_g16 = K >> 4;
    const int n_k4  = n_g16 >> 2;
    const int k4_per_split = (n_k4 + SK - 1) / SK;
    const int g_begin = (sk * k4_per_split) << 2;
    const int g_end   = min(n_g16, ((sk + 1) * k4_per_split) << 2);

    const size_t off_r0 = static_cast<size_t>(r0) * n_g16;
    const size_t off_r1 = static_cast<size_t>(r1) * n_g16;
    const float s2 = __ldg(W_s2);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    __shared__ float sm_acc[4][16][8];
    __shared__ int   sh_is_last;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int g_base = g_begin + warp * 4; g_base < g_end; g_base += 16) {
        const int g_load = g_base + t;
        const unsigned long long q0_mine = kernels::ldg_stream_u64(W_q4 + off_r0 + g_load, l2_pol);
        const unsigned long long q1_mine = kernels::ldg_stream_u64(W_q4 + off_r1 + g_load, l2_pol);
        const uint32_t s0_mine = static_cast<uint32_t>(kernels::ldg_stream_u8(W_s1 + off_r0 + g_load, l2_pol));
        const uint32_t s1_mine = static_cast<uint32_t>(kernels::ldg_stream_u8(W_s1 + off_r1 + g_load, l2_pol));

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int src_lane = (grp << 2) | ks;
            const uint64_t q0 = static_cast<uint64_t>(__shfl_sync(0xffffffffu, q0_mine, src_lane));
            const uint64_t q1 = static_cast<uint64_t>(__shfl_sync(0xffffffffu, q1_mine, src_lane));
            const uint8_t sb0 = static_cast<uint8_t>(__shfl_sync(0xffffffffu, s0_mine, src_lane));
            const uint8_t sb1 = static_cast<uint8_t>(__shfl_sync(0xffffffffu, s1_mine, src_lane));
            const float sc0 = fmaxf(kernels::decode_ue4m3(sb0) * s2, 1e-12f);
            const float sc1 = fmaxf(kernels::decode_ue4m3(sb1) * s2, 1e-12f);

            const uint32_t a0 = decode_e2m1x2_bits(static_cast<uint32_t>(q0 >> (t * 8)));
            const uint32_t a1 = decode_e2m1x2_bits(static_cast<uint32_t>(q1 >> (t * 8)));
            const uint32_t a2 = decode_e2m1x2_bits(static_cast<uint32_t>(q0 >> ((t + 4) * 8)));
            const uint32_t a3 = decode_e2m1x2_bits(static_cast<uint32_t>(q1 >> ((t + 4) * 8)));

            uint32_t b0 = 0u, b1 = 0u;
            if (grp < eff_M) {
                const int k_off = (g_base + ks) * 16;
                const __half* xm = X_h + static_cast<size_t>(grp) * K + k_off;
                b0 = *reinterpret_cast<const uint32_t*>(xm + t * 2);
                b1 = *reinterpret_cast<const uint32_t*>(xm + 8 + t * 2);
            }

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            acc0 = fmaf(d0, sc0, acc0);
            acc1 = fmaf(d1, sc0, acc1);
            acc2 = fmaf(d2, sc1, acc2);
            acc3 = fmaf(d3, sc1, acc3);
        }
    }

    sm_acc[warp][grp][t * 2 + 0]     = acc0;
    sm_acc[warp][grp][t * 2 + 1]     = acc1;
    sm_acc[warp][grp + 8][t * 2 + 0] = acc2;
    sm_acc[warp][grp + 8][t * 2 + 1] = acc3;
    __syncthreads();

    if (warp == 0) {
        const int c0 = t * 2;
        const int c1 = t * 2 + 1;
        const float v0 = sm_acc[0][grp][c0]     + sm_acc[1][grp][c0]     + sm_acc[2][grp][c0]     + sm_acc[3][grp][c0];
        const float v1 = sm_acc[0][grp][c1]     + sm_acc[1][grp][c1]     + sm_acc[2][grp][c1]     + sm_acc[3][grp][c1];
        const float v2 = sm_acc[0][grp + 8][c0] + sm_acc[1][grp + 8][c0] + sm_acc[2][grp + 8][c0] + sm_acc[3][grp + 8][c0];
        const float v3 = sm_acc[0][grp + 8][c1] + sm_acc[1][grp + 8][c1] + sm_acc[2][grp + 8][c1] + sm_acc[3][grp + 8][c1];
        float* p_dst = d_part + (static_cast<size_t>(row_blk) * SK + sk) * 128;
        p_dst[grp * 8 + c0]       = v0;
        p_dst[grp * 8 + c1]       = v1;
        p_dst[(grp + 8) * 8 + c0] = v2;
        p_dst[(grp + 8) * 8 + c1] = v3;
        __threadfence();
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = atomicAdd(&d_done[row_blk], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
    }
    __syncthreads();

    if (sh_is_last) {
        const int rr = tid >> 3;
        const int c  = tid & 7;
        if (c < eff_M) {
            float sum = 0.0f;
            const size_t base_p = static_cast<size_t>(row_blk) * SK * 128 + rr * 8 + c;
            for (int s = 0; s < SK; ++s) {
                float pv;
                const float* ptr = d_part + base_p + static_cast<size_t>(s) * 128;
                asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(pv) : "l"(ptr));
                sum += pv;
            }
            const size_t off = static_cast<size_t>(c) * N + (row_base + rr);
            if constexpr (ADD_RESIDUAL) {
                const float pbf = __bfloat162float(__float2bfloat16(sum));
                Y[off] = __float2bfloat16(__bfloat162float(Y[off]) + pbf);
            } else {
                Y[off] = __float2bfloat16(sum);
            }
        }
        __syncthreads();
        if (tid == 0) d_done[row_blk] = 0u;
    }
}

// (4b) Tensor-Core Fused Q + K + V NVFP4 (16 rows/CTA -> 160 CTAs for N_tot=2560!)
__global__ void __launch_bounds__(128, 8) v3_nvfp4_tc_qkv_kernel(
    const __half*   __restrict__ X_h,
    const uint64_t* __restrict__ q_q4, const uint8_t* __restrict__ q_s1, const float* __restrict__ q_s2,
    const uint64_t* __restrict__ k_q4, const uint8_t* __restrict__ k_s1, const float* __restrict__ k_s2,
    const uint64_t* __restrict__ v_q4, const uint8_t* __restrict__ v_s1, const float* __restrict__ v_s2,
    __nv_bfloat16*  __restrict__ Y_q,
    __nv_bfloat16*  __restrict__ Y_k,
    __nv_bfloat16*  __restrict__ Y_v,
    int M, int N_q, int N_k, int N_v, int K,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_M = v3_eff_batch(st_batch, M);
    if (eff_M <= 0) return;
    const int g_base_row = blockIdx.x * 16;
    const int N_tot = N_q + N_k + N_v;
    if (g_base_row >= N_tot) return;

    const uint64_t* W_q4;
    const uint8_t*  W_s1;
    const float*    W_s2;
    __nv_bfloat16*  Y_out;
    int local_base, N_out;
    if (g_base_row < N_q) {
        W_q4 = q_q4; W_s1 = q_s1; W_s2 = q_s2; Y_out = Y_q; local_base = g_base_row; N_out = N_q;
    } else if (g_base_row < N_q + N_k) {
        W_q4 = k_q4; W_s1 = k_s1; W_s2 = k_s2; Y_out = Y_k; local_base = g_base_row - N_q; N_out = N_k;
    } else {
        W_q4 = v_q4; W_s1 = v_s1; W_s2 = v_s2; Y_out = Y_v; local_base = g_base_row - N_q - N_k; N_out = N_v;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int t    = lane & 3;

    const int r0 = local_base + grp;
    const int r1 = local_base + grp + 8;
    const int n_g16 = K >> 4;
    const size_t off_r0 = static_cast<size_t>(r0) * n_g16;
    const size_t off_r1 = static_cast<size_t>(r1) * n_g16;
    const float s2 = __ldg(W_s2);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    __shared__ float sm_acc[4][16][8];

    for (int m_base = 0; m_base < eff_M; m_base += 8) {
        const int nm = min(8, eff_M - m_base);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (int g_base = warp * 4; g_base < n_g16; g_base += 16) {
            const int g_load = g_base + t;
            const unsigned long long q0_mine = kernels::ldg_stream_u64(W_q4 + off_r0 + g_load, l2_pol);
            const unsigned long long q1_mine = kernels::ldg_stream_u64(W_q4 + off_r1 + g_load, l2_pol);
            const uint32_t s0_mine = static_cast<uint32_t>(kernels::ldg_stream_u8(W_s1 + off_r0 + g_load, l2_pol));
            const uint32_t s1_mine = static_cast<uint32_t>(kernels::ldg_stream_u8(W_s1 + off_r1 + g_load, l2_pol));

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int src_lane = (grp << 2) | ks;
                const uint64_t q0 = static_cast<uint64_t>(__shfl_sync(0xffffffffu, q0_mine, src_lane));
                const uint64_t q1 = static_cast<uint64_t>(__shfl_sync(0xffffffffu, q1_mine, src_lane));
                const uint8_t sb0 = static_cast<uint8_t>(__shfl_sync(0xffffffffu, s0_mine, src_lane));
                const uint8_t sb1 = static_cast<uint8_t>(__shfl_sync(0xffffffffu, s1_mine, src_lane));
                const float sc0 = fmaxf(kernels::decode_ue4m3(sb0) * s2, 1e-12f);
                const float sc1 = fmaxf(kernels::decode_ue4m3(sb1) * s2, 1e-12f);

                const uint32_t a0 = decode_e2m1x2_bits(static_cast<uint32_t>(q0 >> (t * 8)));
                const uint32_t a1 = decode_e2m1x2_bits(static_cast<uint32_t>(q1 >> (t * 8)));
                const uint32_t a2 = decode_e2m1x2_bits(static_cast<uint32_t>(q0 >> ((t + 4) * 8)));
                const uint32_t a3 = decode_e2m1x2_bits(static_cast<uint32_t>(q1 >> ((t + 4) * 8)));

                uint32_t b0 = 0u, b1 = 0u;
                if (grp < nm) {
                    const int k_off = (g_base + ks) * 16;
                    const __half* xm = X_h + static_cast<size_t>(m_base + grp) * K + k_off;
                    b0 = *reinterpret_cast<const uint32_t*>(xm + t * 2);
                    b1 = *reinterpret_cast<const uint32_t*>(xm + 8 + t * 2);
                }

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                acc0 = fmaf(d0, sc0, acc0);
                acc1 = fmaf(d1, sc0, acc1);
                acc2 = fmaf(d2, sc1, acc2);
                acc3 = fmaf(d3, sc1, acc3);
            }
        }

        sm_acc[warp][grp][t * 2 + 0]     = acc0;
        sm_acc[warp][grp][t * 2 + 1]     = acc1;
        sm_acc[warp][grp + 8][t * 2 + 0] = acc2;
        sm_acc[warp][grp + 8][t * 2 + 1] = acc3;
        __syncthreads();

        if (warp == 0) {
            const int c0 = t * 2;
            const int c1 = t * 2 + 1;
            const float v0 = sm_acc[0][grp][c0]     + sm_acc[1][grp][c0]     + sm_acc[2][grp][c0]     + sm_acc[3][grp][c0];
            const float v1 = sm_acc[0][grp][c1]     + sm_acc[1][grp][c1]     + sm_acc[2][grp][c1]     + sm_acc[3][grp][c1];
            const float v2 = sm_acc[0][grp + 8][c0] + sm_acc[1][grp + 8][c0] + sm_acc[2][grp + 8][c0] + sm_acc[3][grp + 8][c0];
            const float v3 = sm_acc[0][grp + 8][c1] + sm_acc[1][grp + 8][c1] + sm_acc[2][grp + 8][c1] + sm_acc[3][grp + 8][c1];

            if (c0 < nm) {
                Y_out[static_cast<size_t>(m_base + c0) * N_out + r0] = __float2bfloat16(v0);
                Y_out[static_cast<size_t>(m_base + c0) * N_out + r1] = __float2bfloat16(v2);
            }
            if (c1 < nm) {
                Y_out[static_cast<size_t>(m_base + c1) * N_out + r0] = __float2bfloat16(v1);
                Y_out[static_cast<size_t>(m_base + c1) * N_out + r1] = __float2bfloat16(v3);
            }
        }
        if (m_base + 8 < eff_M) __syncthreads();
    }
}

// (4c) Tensor-Core Fused Gate + Up + SwiGLU NVFP4 (16 rows/CTA -> 256 CTAs for inter=4096, 384 CTAs for inter=6144!)
template <bool OUT_FP16>
__global__ void __launch_bounds__(128, 4) v3_nvfp4_tc_gate_up_swiglu_kernel(
    const __half*   __restrict__ X_h,
    const uint64_t* __restrict__ Wg_q4, const uint8_t* __restrict__ Wg_s1, const float* __restrict__ Wg_s2,
    const uint64_t* __restrict__ Wu_q4, const uint8_t* __restrict__ Wu_s1, const float* __restrict__ Wu_s2,
    void*           __restrict__ Y_void,
    int M, int N, int K,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_M = v3_eff_batch(st_batch, M);
    if (eff_M <= 0) return;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int t    = lane & 3;

    const int r0 = row_base + grp;
    const int r1 = row_base + grp + 8;
    const int n_g16 = K >> 4;
    const size_t off_r0 = static_cast<size_t>(r0) * n_g16;
    const size_t off_r1 = static_cast<size_t>(r1) * n_g16;
    const float s2g = __ldg(Wg_s2);
    const float s2u = __ldg(Wu_s2);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    __shared__ float sm_g[4][16][8];
    __shared__ float sm_u[4][16][8];

    for (int m_base = 0; m_base < eff_M; m_base += 8) {
        const int nm = min(8, eff_M - m_base);
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

        for (int g_base = warp * 4; g_base < n_g16; g_base += 16) {
            const int g_load = g_base + t;
            const unsigned long long qg0_m = kernels::ldg_stream_u64(Wg_q4 + off_r0 + g_load, l2_pol);
            const unsigned long long qg1_m = kernels::ldg_stream_u64(Wg_q4 + off_r1 + g_load, l2_pol);
            const uint32_t sg0_m = static_cast<uint32_t>(kernels::ldg_stream_u8(Wg_s1 + off_r0 + g_load, l2_pol));
            const uint32_t sg1_m = static_cast<uint32_t>(kernels::ldg_stream_u8(Wg_s1 + off_r1 + g_load, l2_pol));

            const unsigned long long qu0_m = kernels::ldg_stream_u64(Wu_q4 + off_r0 + g_load, l2_pol);
            const unsigned long long qu1_m = kernels::ldg_stream_u64(Wu_q4 + off_r1 + g_load, l2_pol);
            const uint32_t su0_m = static_cast<uint32_t>(kernels::ldg_stream_u8(Wu_s1 + off_r0 + g_load, l2_pol));
            const uint32_t su1_m = static_cast<uint32_t>(kernels::ldg_stream_u8(Wu_s1 + off_r1 + g_load, l2_pol));

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int src_lane = (grp << 2) | ks;
                uint32_t b0 = 0u, b1 = 0u;
                if (grp < nm) {
                    const int k_off = (g_base + ks) * 16;
                    const __half* xm = X_h + static_cast<size_t>(m_base + grp) * K + k_off;
                    b0 = *reinterpret_cast<const uint32_t*>(xm + t * 2);
                    b1 = *reinterpret_cast<const uint32_t*>(xm + 8 + t * 2);
                }

                // Gate MMA
                {
                    const uint64_t q0 = static_cast<uint64_t>(__shfl_sync(0xffffffffu, qg0_m, src_lane));
                    const uint64_t q1 = static_cast<uint64_t>(__shfl_sync(0xffffffffu, qg1_m, src_lane));
                    const float sc0 = fmaxf(kernels::decode_ue4m3(static_cast<uint8_t>(__shfl_sync(0xffffffffu, sg0_m, src_lane))) * s2g, 1e-12f);
                    const float sc1 = fmaxf(kernels::decode_ue4m3(static_cast<uint8_t>(__shfl_sync(0xffffffffu, sg1_m, src_lane))) * s2g, 1e-12f);
                    const uint32_t a0 = decode_e2m1x2_bits(static_cast<uint32_t>(q0 >> (t * 8)));
                    const uint32_t a1 = decode_e2m1x2_bits(static_cast<uint32_t>(q1 >> (t * 8)));
                    const uint32_t a2 = decode_e2m1x2_bits(static_cast<uint32_t>(q0 >> ((t + 4) * 8)));
                    const uint32_t a3 = decode_e2m1x2_bits(static_cast<uint32_t>(q1 >> ((t + 4) * 8)));
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    ag0 = fmaf(d0, sc0, ag0); ag1 = fmaf(d1, sc0, ag1);
                    ag2 = fmaf(d2, sc1, ag2); ag3 = fmaf(d3, sc1, ag3);
                }
                // Up MMA (reuses b0, b1 in registers!)
                {
                    const uint64_t q0 = static_cast<uint64_t>(__shfl_sync(0xffffffffu, qu0_m, src_lane));
                    const uint64_t q1 = static_cast<uint64_t>(__shfl_sync(0xffffffffu, qu1_m, src_lane));
                    const float sc0 = fmaxf(kernels::decode_ue4m3(static_cast<uint8_t>(__shfl_sync(0xffffffffu, su0_m, src_lane))) * s2u, 1e-12f);
                    const float sc1 = fmaxf(kernels::decode_ue4m3(static_cast<uint8_t>(__shfl_sync(0xffffffffu, su1_m, src_lane))) * s2u, 1e-12f);
                    const uint32_t a0 = decode_e2m1x2_bits(static_cast<uint32_t>(q0 >> (t * 8)));
                    const uint32_t a1 = decode_e2m1x2_bits(static_cast<uint32_t>(q1 >> (t * 8)));
                    const uint32_t a2 = decode_e2m1x2_bits(static_cast<uint32_t>(q0 >> ((t + 4) * 8)));
                    const uint32_t a3 = decode_e2m1x2_bits(static_cast<uint32_t>(q1 >> ((t + 4) * 8)));
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    au0 = fmaf(d0, sc0, au0); au1 = fmaf(d1, sc0, au1);
                    au2 = fmaf(d2, sc1, au2); au3 = fmaf(d3, sc1, au3);
                }
            }
        }

        sm_g[warp][grp][t * 2 + 0]     = ag0; sm_u[warp][grp][t * 2 + 0]     = au0;
        sm_g[warp][grp][t * 2 + 1]     = ag1; sm_u[warp][grp][t * 2 + 1]     = au1;
        sm_g[warp][grp + 8][t * 2 + 0] = ag2; sm_u[warp][grp + 8][t * 2 + 0] = au2;
        sm_g[warp][grp + 8][t * 2 + 1] = ag3; sm_u[warp][grp + 8][t * 2 + 1] = au3;
        __syncthreads();

        if (warp == 0) {
            auto emit_swiglu = [&](int c, int r, int sr) {
                if (c < nm) {
                    const float vg = sm_g[0][sr][c] + sm_g[1][sr][c] + sm_g[2][sr][c] + sm_g[3][sr][c];
                    const float vu = sm_u[0][sr][c] + sm_u[1][sr][c] + sm_u[2][sr][c] + sm_u[3][sr][c];
                    const float gv = __bfloat162float(__float2bfloat16(vg));
                    const float uv = __bfloat162float(__float2bfloat16(vu));
                    const __nv_bfloat16 mid_bf = __float2bfloat16(__fdiv_rn(gv, 1.0f + expf(-gv)) * uv);
                    const size_t off = static_cast<size_t>(m_base + c) * N + r;
                    if constexpr (OUT_FP16) static_cast<__half*>(Y_void)[off] = __float2half(__bfloat162float(mid_bf));
                    else                    static_cast<__nv_bfloat16*>(Y_void)[off] = mid_bf;
                }
            };
            emit_swiglu(t * 2,     r0, grp);
            emit_swiglu(t * 2 + 1, r0, grp);
            emit_swiglu(t * 2,     r1, grp + 8);
            emit_swiglu(t * 2 + 1, r1, grp + 8);
        }
        if (m_base + 8 < eff_M) __syncthreads();
    }
}

// ============================================================================
// 5) Fast Vectorized BF16 Linear (+ Residual, Fused QKV, Fused SwiGLU)
//    Used for `tap_fuse`, `DynamicCopyHead` (`w_down`/`w_up`), and BF16 ablation!
// ============================================================================
template <int TILE_M, bool ADD_RESIDUAL>
__global__ void v3_bf16_linear_u4_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16*       __restrict__ Y,
    int M, int N, int K,
    const ArStepStateDevice* __restrict__ st_oov_guard = nullptr,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    if (st_oov_guard != nullptr && st_oov_guard->n_oov == 0) return;
    const ArStepStateDevice* b_st = (st_batch != nullptr) ? st_batch : st_oov_guard;
    const int eff_M = v3_eff_batch(b_st, M);
    if (eff_M <= 0) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row = blockIdx.x * nwarps + warp;
    if (row >= N) return;

    const __nv_bfloat16* w0 = W + static_cast<size_t>(row) * K;
    const int k_vec = K >> 3;

    for (int m_base = 0; m_base < eff_M; m_base += TILE_M) {
        const int nm = min(TILE_M, eff_M - m_base);
        float acc[TILE_M];
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

        for (int kv = lane; kv < k_vec; kv += 32) {
            const int k_off = kv << 3;
            const uint4 rw = __ldg(reinterpret_cast<const uint4*>(w0 + k_off));
            const auto* bw = reinterpret_cast<const __nv_bfloat162*>(&rw);
            float2 fw[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) fw[p] = __bfloat1622float2(bw[p]);

            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < nm) {
                    const uint4 rx = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m_base + t) * K + k_off);
                    const auto* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 fx = __bfloat1622float2(bx[p]);
                        acc[t] = fmaf(fx.x, fw[p].x, fmaf(fx.y, fw[p].y, acc[t]));
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < nm) {
                float v = acc[t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) {
                    const size_t off = static_cast<size_t>(m_base + t) * N + row;
                    if constexpr (ADD_RESIDUAL) {
                        const float pbf = __bfloat162float(__float2bfloat16(v));
                        Y[off] = __float2bfloat16(__bfloat162float(Y[off]) + pbf);
                    } else {
                        Y[off] = __float2bfloat16(v);
                    }
                }
            }
        }
    }
}

template <int TILE_M>
__global__ void v3_bf16_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Wg,
    const __nv_bfloat16* __restrict__ Wu,
    __nv_bfloat16*       __restrict__ Y_mid,
    int M, int N, int K,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_M = v3_eff_batch(st_batch, M);
    if (eff_M <= 0) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row = blockIdx.x * nwarps + warp;
    if (row >= N) return;

    const __nv_bfloat16* wg0 = Wg + static_cast<size_t>(row) * K;
    const __nv_bfloat16* wu0 = Wu + static_cast<size_t>(row) * K;
    const int k_vec = K >> 3;

    for (int m_base = 0; m_base < eff_M; m_base += TILE_M) {
        const int nm = min(TILE_M, eff_M - m_base);
        float ag[TILE_M], au[TILE_M];
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

        for (int kv = lane; kv < k_vec; kv += 32) {
            const int k_off = kv << 3;
            const uint4 rwg = __ldg(reinterpret_cast<const uint4*>(wg0 + k_off));
            const uint4 rwu = __ldg(reinterpret_cast<const uint4*>(wu0 + k_off));
            const auto* bwg = reinterpret_cast<const __nv_bfloat162*>(&rwg);
            const auto* bwu = reinterpret_cast<const __nv_bfloat162*>(&rwu);
            float2 fg[4], fu[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                fg[p] = __bfloat1622float2(bwg[p]);
                fu[p] = __bfloat1622float2(bwu[p]);
            }
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < nm) {
                    const uint4 rx = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m_base + t) * K + k_off);
                    const auto* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 fx = __bfloat1622float2(bx[p]);
                        ag[t] = fmaf(fx.x, fg[p].x, fmaf(fx.y, fg[p].y, ag[t]));
                        au[t] = fmaf(fx.x, fu[p].x, fmaf(fx.y, fu[p].y, au[t]));
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < nm) {
                float vg = ag[t], vu = au[t];
                for (int o = 16; o > 0; o >>= 1) {
                    vg += __shfl_down_sync(0xffffffffu, vg, o);
                    vu += __shfl_down_sync(0xffffffffu, vu, o);
                }
                if (lane == 0) {
                    const float gv = __bfloat162float(__float2bfloat16(vg));
                    const float uv = __bfloat162float(__float2bfloat16(vu));
                    Y_mid[static_cast<size_t>(m_base + t) * N + row] = __float2bfloat16(__fdiv_rn(gv, 1.0f + expf(-gv)) * uv);
                }
            }
        }
    }
}

// ============================================================================
// 6) QK-RMSNorm + NeoX 1D RoPE (Ingest Ring Scatter & AR Tree KV Scatter!)
// ============================================================================
__global__ void v3_knorm_rope_scatter_ring_kernel(
    const __nv_bfloat16*     __restrict__ K_raw,
    const __nv_bfloat16*     __restrict__ V_raw,
    const float*             __restrict__ k_norm_w,
    const double*            __restrict__ inv_freq,
    __nv_bfloat16*           __restrict__ RingK,
    __nv_bfloat16*           __restrict__ RingV,
    const IngestStateDevice* __restrict__ st,
    int base_pos_arg, int T, int n_kv, int HD, int ring_size, float rms_eps
) {
    const int kvh = blockIdx.x;
    const int t   = blockIdx.y;
    if (kvh >= n_kv || t >= T) return;
    const int tid = threadIdx.x;
    const int base_pos = (st != nullptr) ? st->base_pos : base_pos_arg;
    const int pos  = base_pos + t;
    const int slot = pos % ring_size;

    const __nv_bfloat16* k_src = K_raw + (static_cast<size_t>(t) * n_kv + kvh) * HD;
    const __nv_bfloat16* v_src = V_raw + (static_cast<size_t>(t) * n_kv + kvh) * HD;
    __nv_bfloat16* k_dst = RingK + (static_cast<size_t>(slot) * n_kv + kvh) * HD;
    __nv_bfloat16* v_dst = RingV + (static_cast<size_t>(slot) * n_kv + kvh) * HD;

    __shared__ float sh_k[256];
    __shared__ float sm[8];

    float ss = 0.0f;
    for (int d = tid; d < HD; d += blockDim.x) {
        const float v = __bfloat162float(k_src[d]);
        sh_k[d] = v;
        ss = fmaf(v, v, ss);
        v_dst[d] = v_src[d];
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        const int nw = (blockDim.x + 31) >> 5;
        float v = (tid < nw) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(v, static_cast<float>(HD)) + rms_eps));
    }
    __syncthreads();
    const float inv = sm[0];
    for (int d = tid; d < HD; d += blockDim.x) {
        sh_k[d] = __bfloat162float(__float2bfloat16(sh_k[d] * inv * k_norm_w[d]));
    }
    __syncthreads();

    const int half = HD >> 1;
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    for (int d = tid; d < half; d += blockDim.x) {
        const double angle = static_cast<double>(pos) * inv_freq[d];
        const float red = static_cast<float>(angle - rint(angle * kInvTwoPi) * kTwoPi);
        float s, c;
        sincosf(red, &s, &c);
        const float x0 = sh_k[d];
        const float x1 = sh_k[d + half];
        k_dst[d]        = __float2bfloat16(x0 * c - x1 * s);
        k_dst[d + half] = __float2bfloat16(x0 * s + x1 * c);
    }
}

// AR Step QK-RMSNorm + NeoX RoPE + Direct Scatter of (K_new, V_new) into `TreeK/TreeV[dst_kv_slot[b]]`!
__global__ void v3_qknorm_rope_scatter_tree_kernel(
    __nv_bfloat16*           __restrict__ Q,       // [B, n_q, HD] in-place
    const __nv_bfloat16*     __restrict__ K_raw,   // [B, n_kv, HD]
    const __nv_bfloat16*     __restrict__ V_raw,   // [B, n_kv, HD]
    const float*             __restrict__ q_norm_w,
    const float*             __restrict__ k_norm_w,
    const double*            __restrict__ inv_freq,
    __nv_bfloat16*           __restrict__ TreeK,   // [kMaxTreeKvSlots, n_kv, HD]
    __nv_bfloat16*           __restrict__ TreeV,   // [kMaxTreeKvSlots, n_kv, HD]
    const ArStepStateDevice* __restrict__ st,
    int B, int n_q, int n_kv, int HD, float rms_eps
) {
    const int eff_B = v3_eff_batch(st, B);
    const int h_all = blockIdx.x; // 0 .. n_q + n_kv - 1
    const int b     = blockIdx.y; // 0 .. B - 1
    if (h_all >= n_q + n_kv || b >= eff_B) return;

    const bool is_q = (h_all < n_q);
    const int h = is_q ? h_all : (h_all - n_q);
    const int tid = threadIdx.x;
    const int pos = st->positions[b];
    const int dst_slot = st->dst_kv_slot[b];

    const __nv_bfloat16* src = is_q
        ? (Q     + (static_cast<size_t>(b) * n_q  + h) * HD)
        : (K_raw + (static_cast<size_t>(b) * n_kv + h) * HD);
    __nv_bfloat16* dst = is_q
        ? (Q     + (static_cast<size_t>(b) * n_q  + h) * HD)
        : (TreeK + (static_cast<size_t>(dst_slot) * n_kv + h) * HD);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    __shared__ float sh_x[256];
    __shared__ float sm[8];

    float ss = 0.0f;
    for (int d = tid; d < HD; d += blockDim.x) {
        const float v = __bfloat162float(src[d]);
        sh_x[d] = v;
        ss = fmaf(v, v, ss);
    }
    if (!is_q) {
        const __nv_bfloat16* v_src = V_raw + (static_cast<size_t>(b) * n_kv + h) * HD;
        __nv_bfloat16* v_dst = TreeV + (static_cast<size_t>(dst_slot) * n_kv + h) * HD;
        for (int d = tid; d < HD; d += blockDim.x) v_dst[d] = v_src[d];
    }

    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        const int nw_cnt = (blockDim.x + 31) >> 5;
        float v = (tid < nw_cnt) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(v, static_cast<float>(HD)) + rms_eps));
    }
    __syncthreads();
    const float inv = sm[0];
    for (int d = tid; d < HD; d += blockDim.x) {
        sh_x[d] = __bfloat162float(__float2bfloat16(sh_x[d] * inv * nw[d]));
    }
    __syncthreads();

    const int half = HD >> 1;
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    for (int d = tid; d < half; d += blockDim.x) {
        const double angle = static_cast<double>(pos) * inv_freq[d];
        const float red = static_cast<float>(angle - rint(angle * kInvTwoPi) * kTwoPi);
        float s, c;
        sincosf(red, &s, &c);
        const float x0 = sh_x[d];
        const float x1 = sh_x[d + half];
        dst[d]        = __float2bfloat16(x0 * c - x1 * s);
        dst[d + half] = __float2bfloat16(x0 * s + x1 * c);
    }
}

// ============================================================================
// 7) Split-K AR Tree Attention: Ward-16 + Rolling-KV Ring + Tree Ancestors + Self
//    Strictly attends ONLY to node `b`'s ancestors (`anc_kv_mask[b]`) + self (`dst_kv_slot[b]`)!
// ============================================================================
__global__ void v3_ar_attn_splitk_kernel(
    const __nv_bfloat16*     __restrict__ Q,       // [B, n_q, HD]
    const __nv_bfloat16*     __restrict__ K_ring,  // [ring_size, n_kv, HD]
    const __nv_bfloat16*     __restrict__ V_ring,  // [ring_size, n_kv, HD]
    const __nv_bfloat16*     __restrict__ K_tree,  // [kMaxTreeKvSlots, n_kv, HD]
    const __nv_bfloat16*     __restrict__ V_tree,  // [kMaxTreeKvSlots, n_kv, HD]
    const __nv_bfloat16*     __restrict__ K_cent,  // [max_cent, n_kv, HD] or nullptr
    const __nv_bfloat16*     __restrict__ V_cent,  // [max_cent, n_kv, HD] or nullptr
    const float*             __restrict__ LogCnt,  // [max_cent, n_kv] or nullptr
    const ArStepStateDevice* __restrict__ st,
    float* __restrict__ Pm,                        // [B, n_q, n_splits]
    float* __restrict__ Pl,                        // [B, n_q, n_splits]
    float* __restrict__ Po,                        // [B, n_q, n_splits, HD]
    int B, int n_q, int n_kv, int HD, int ring_size, int n_splits, int use_ward
) {
    const int eff_B = v3_eff_batch(st, B);
    const int hq = blockIdx.x;
    const int b  = blockIdx.y;
    const int sp = blockIdx.z;
    if (hq >= n_q || b >= eff_B || sp >= n_splits) return;

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hkv  = hq / (n_q / n_kv);

    const int anchor_pos = st->anchor_pos;
    const int n_ward     = use_ward ? st->n_active_ward_cent : 0;
    const int ring_start = use_ward ? st->ring_start_l4 : st->ring_start_swa;
    const int n_ring     = max(0, anchor_pos - ring_start);
    const int n_prev     = st->n_tree_kv_prev;
    const int total_k    = n_ward + n_ring + n_prev + 1;

    const int chunk   = (total_k + n_splits - 1) / n_splits;
    const int k_begin = sp * chunk;
    const int k_end   = min(total_k, k_begin + chunk);

    const size_t pm_idx = (static_cast<size_t>(b) * n_q + hq) * n_splits + sp;
    if (k_begin >= k_end) {
        if (tid == 0) { Pm[pm_idx] = -1e30f; Pl[pm_idx] = 0.0f; }
        return;
    }

    const uint64_t anc_mask = st->anc_kv_mask[b];
    const int self_slot     = st->dst_kv_slot[b];
    const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(b) * n_q + hq) * HD;
    const float inv_sqrt_d = __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(HD)));

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4 * 256];

    if (HD == 128) {
        const uint2 rq = *reinterpret_cast<const uint2*>(q_ptr + lane * 4);
        const auto* bq = reinterpret_cast<const __nv_bfloat162*>(&rq);
        const float2 fq0 = __bfloat1622float2(bq[0]);
        const float2 fq1 = __bfloat1622float2(bq[1]);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float m = -1e30f;
        float l = 0.0f;

        for (int k = k_begin + warp; k < k_end; k += 4) {
            const __nv_bfloat16* k_ptr;
            const __nv_bfloat16* v_ptr;
            float bias = 0.0f;
            if (k < n_ward) {
                const size_t c_idx = static_cast<size_t>(k) * n_kv + hkv;
                k_ptr = K_cent + c_idx * 128;
                v_ptr = V_cent + c_idx * 128;
                bias  = __ldg(LogCnt + c_idx);
            } else if (k < n_ward + n_ring) {
                const int pos  = ring_start + (k - n_ward);
                const int slot = pos % ring_size;
                const size_t r_idx = static_cast<size_t>(slot) * n_kv + hkv;
                k_ptr = K_ring + r_idx * 128;
                v_ptr = V_ring + r_idx * 128;
            } else if (k < n_ward + n_ring + n_prev) {
                const int s = k - n_ward - n_ring;
                if (((anc_mask >> s) & 1ULL) == 0ULL) continue;
                const size_t t_idx = static_cast<size_t>(s) * n_kv + hkv;
                k_ptr = K_tree + t_idx * 128;
                v_ptr = V_tree + t_idx * 128;
            } else {
                const size_t t_idx = static_cast<size_t>(self_slot) * n_kv + hkv;
                k_ptr = K_tree + t_idx * 128;
                v_ptr = V_tree + t_idx * 128;
            }

            const uint2 rk = __ldg(reinterpret_cast<const uint2*>(k_ptr + lane * 4));
            const auto* bk = reinterpret_cast<const __nv_bfloat162*>(&rk);
            const float2 fk0 = __bfloat1622float2(bk[0]);
            const float2 fk1 = __bfloat1622float2(bk[1]);
            float dot = fmaf(fq0.x, fk0.x, fmaf(fq0.y, fk0.y, fmaf(fq1.x, fk1.x, fq1.y * fk1.y)));
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

            const float sc    = fmaf(dot, inv_sqrt_d, bias);
            const float m_new = fmaxf(m, sc);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float p     = expf(sc - m_new);
            l = fmaf(l, alpha, p);

            const uint2 rv = __ldg(reinterpret_cast<const uint2*>(v_ptr + lane * 4));
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&rv);
            const float2 fv0 = __bfloat1622float2(bv[0]);
            const float2 fv1 = __bfloat1622float2(bv[1]);
            a0 = fmaf(p, fv0.x, a0 * alpha);
            a1 = fmaf(p, fv0.y, a1 * alpha);
            a2 = fmaf(p, fv1.x, a2 * alpha);
            a3 = fmaf(p, fv1.y, a3 * alpha);
            m = m_new;
        }
        if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
        sm_o[warp * 128 + lane * 4 + 0] = a0;
        sm_o[warp * 128 + lane * 4 + 1] = a1;
        sm_o[warp * 128 + lane * 4 + 2] = a2;
        sm_o[warp * 128 + lane * 4 + 3] = a3;
    } else {
        float q_reg[8], acc[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + r * 32;
            q_reg[r] = (d < HD) ? __bfloat162float(q_ptr[d]) : 0.0f;
            acc[r] = 0.0f;
        }
        float m = -1e30f, l = 0.0f;
        for (int k = k_begin + warp; k < k_end; k += 4) {
            const __nv_bfloat16* k_ptr;
            const __nv_bfloat16* v_ptr;
            float bias = 0.0f;
            if (k < n_ward) {
                const size_t c_idx = static_cast<size_t>(k) * n_kv + hkv;
                k_ptr = K_cent + c_idx * HD; v_ptr = V_cent + c_idx * HD; bias = __ldg(LogCnt + c_idx);
            } else if (k < n_ward + n_ring) {
                const int slot = (ring_start + (k - n_ward)) % ring_size;
                const size_t r_idx = static_cast<size_t>(slot) * n_kv + hkv;
                k_ptr = K_ring + r_idx * HD; v_ptr = V_ring + r_idx * HD;
            } else if (k < n_ward + n_ring + n_prev) {
                const int s = k - n_ward - n_ring;
                if (((anc_mask >> s) & 1ULL) == 0ULL) continue;
                const size_t t_idx = static_cast<size_t>(s) * n_kv + hkv;
                k_ptr = K_tree + t_idx * HD; v_ptr = V_tree + t_idx * HD;
            } else {
                const size_t t_idx = static_cast<size_t>(self_slot) * n_kv + hkv;
                k_ptr = K_tree + t_idx * HD; v_ptr = V_tree + t_idx * HD;
            }
            float dot = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = lane + r * 32;
                if (d < HD) dot = fmaf(q_reg[r], __bfloat162float(__ldg(k_ptr + d)), dot);
            }
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float sc = fmaf(dot, inv_sqrt_d, bias);
            const float m_new = fmaxf(m, sc);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float p = expf(sc - m_new);
            l = fmaf(l, alpha, p);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = lane + r * 32;
                if (d < HD) acc[r] = fmaf(p, __bfloat162float(__ldg(v_ptr + d)), acc[r] * alpha);
            }
            m = m_new;
        }
        if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + r * 32;
            if (d < HD) sm_o[warp * HD + d] = acc[r];
        }
    }
    __syncthreads();

    float m_tot = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
    }
    float w_sc[4];
    float l_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        w_sc[w] = (sm_l[w] > 0.0f) ? expf(sm_m[w] - m_tot) : 0.0f;
        l_tot += sm_l[w] * w_sc[w];
    }
    if (tid == 0) { Pm[pm_idx] = m_tot; Pl[pm_idx] = l_tot; }
    float* po_dst = Po + pm_idx * HD;
    for (int d = tid; d < HD; d += blockDim.x) {
        float o = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) o = fmaf(sm_o[w * HD + d], w_sc[w], o);
        po_dst[d] = o;
    }
}

template <bool OUT_FP16>
__global__ void v3_ar_attn_combine_kernel(
    const float* __restrict__ Pm,
    const float* __restrict__ Pl,
    const float* __restrict__ Po,
    void*        __restrict__ Out_void, // [B, n_q, HD] __half or __nv_bfloat16
    int B, int n_q, int HD, int n_splits,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_B = v3_eff_batch(st_batch, B);
    const int hq = blockIdx.x;
    const int b  = blockIdx.y;
    if (hq >= n_q || b >= eff_B) return;
    const int tid = threadIdx.x;

    const size_t base_s = (static_cast<size_t>(b) * n_q + hq) * n_splits;
    __shared__ float sh_sp_sc[kAttnSplits];
    __shared__ float sh_inv_l;
    if (tid == 0) {
        float m_tot = -1e30f;
        for (int sp = 0; sp < n_splits; ++sp) {
            if (Pl[base_s + sp] > 0.0f) m_tot = fmaxf(m_tot, Pm[base_s + sp]);
        }
        float l_tot = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float ls = Pl[base_s + sp];
            const float sc = (ls > 0.0f) ? expf(Pm[base_s + sp] - m_tot) : 0.0f;
            sh_sp_sc[sp] = sc;
            l_tot += ls * sc;
        }
        sh_inv_l = __fdiv_rn(1.0f, fmaxf(l_tot, 1e-30f));
    }
    __syncthreads();
    const float inv_l = sh_inv_l;
    const size_t out_off = (static_cast<size_t>(b) * n_q + hq) * HD;
    for (int d = tid; d < HD; d += blockDim.x) {
        float acc = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float sc = sh_sp_sc[sp];
            if (sc > 0.0f) acc = fmaf(Po[(base_s + sp) * HD + d], sc, acc);
        }
        const __nv_bfloat16 bf = __float2bfloat16(acc * inv_l);
        if constexpr (OUT_FP16) static_cast<__half*>(Out_void)[out_off + d] = __float2half(__bfloat162float(bf));
        else                    static_cast<__nv_bfloat16*>(Out_void)[out_off + d] = bf;
    }
}

// ============================================================================
// 8) Fused Save Recurrent `h_out -> TreeHOut[dst_kv_slot[b]]` + Final RMSNorm
//    + Optional WHT-64 Rotation -> `X_rot[B, H]` FP16!
// ============================================================================
template <bool DO_WHT64>
__global__ void v3_save_hout_final_norm_kernel(
    const __nv_bfloat16*     __restrict__ dX,         // [B, H] pre-final_norm recurrent state
    const float*             __restrict__ final_nw,   // [H]
    const ArStepStateDevice* __restrict__ st,
    __nv_bfloat16*           __restrict__ TreeHOut,   // [kMaxTreeKvSlots, H]
    __nv_bfloat16*           __restrict__ dGOut,      // [B, H] post-final_norm BF16
    __half*                  __restrict__ X_rot,      // [B, H] FP16 (used iff DO_WHT64)
    int B, int H, float eps
) {
    const int eff_B = v3_eff_batch(st, B);
    const int b = blockIdx.x;
    if (b >= eff_B) return;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int nwarps = blockDim.x >> 5;

    const __nv_bfloat16* xr = dX + static_cast<size_t>(b) * H;
    __nv_bfloat16* h_dst    = TreeHOut + static_cast<size_t>(st->dst_kv_slot[b]) * H;
    __nv_bfloat16* g_dst    = dGOut + static_cast<size_t>(b) * H;

    float ss = 0.0f;
    if constexpr (DO_WHT64) {
        const int n_kb = H >> 6;
        for (int kb = warp; kb < n_kb; kb += nwarps) {
            const int i = kb * 64 + lane * 2;
            const __nv_bfloat16 x0 = xr[i];
            const __nv_bfloat16 x1 = xr[i + 1];
            h_dst[i]     = x0;
            h_dst[i + 1] = x1;
            const float v0 = __bfloat162float(x0);
            const float v1 = __bfloat162float(x1);
            ss = fmaf(v0, v0, fmaf(v1, v1, ss));
        }
    } else {
        for (int i = tid; i < H; i += blockDim.x) {
            const __nv_bfloat16 x = xr[i];
            h_dst[i] = x;
            const float v = __bfloat162float(x);
            ss = fmaf(v, v, ss);
        }
    }

    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < nwarps) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(v, static_cast<float>(H)) + eps));
    }
    __syncthreads();
    const float inv = sm[0];

    if constexpr (DO_WHT64) {
        const int n_kb = H >> 6;
        __half* rot_r = X_rot + static_cast<size_t>(b) * H;
        for (int kb = warp; kb < n_kb; kb += nwarps) {
            const int i = kb * 64 + lane * 2;
            const __nv_bfloat16 y0 = __float2bfloat16(__bfloat162float(xr[i])     * inv * final_nw[i]);
            const __nv_bfloat16 y1 = __float2bfloat16(__bfloat162float(xr[i + 1]) * inv * final_nw[i + 1]);
            g_dst[i]     = y0;
            g_dst[i + 1] = y1;
            float a = __bfloat162float(y0);
            float b_v = __bfloat162float(y1);
            kernels::wht64_warp(a, b_v);
            rot_r[i]     = __float2half(a);
            rot_r[i + 1] = __float2half(b_v);
        }
    } else {
        for (int i = tid; i < H; i += blockDim.x) {
            g_dst[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * final_nw[i]);
        }
    }
}

// ============================================================================
// 9) Fused 32K H64-INT6 / BF16 Head + Per-CTA Top-8 + Online LogSumExp
//    + DynamicCopyHead Scoring (`<= 512` OOV) + Unified Top-8 & Exact log_softmax!
// ============================================================================
__device__ __forceinline__ bool v3_top_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void v3_top8_insert(float* vals, int32_t* idxs, float v, int32_t idx) {
    if (!v3_top_better(v, idx, vals[kTopKOut - 1], idxs[kTopKOut - 1])) return;
    int pos = kTopKOut - 1;
    while (pos > 0 && v3_top_better(v, idx, vals[pos - 1], idxs[pos - 1])) {
        vals[pos] = vals[pos - 1];
        idxs[pos] = idxs[pos - 1];
        --pos;
    }
    vals[pos] = v;
    idxs[pos] = idx;
}

__device__ __forceinline__ void v3_lse_add(float& m, float& l, float v) {
    if (v > m) {
        l = (l > 0.0f) ? fmaf(l, expf(m - v), 1.0f) : 1.0f;
        m = v;
    } else {
        l += expf(v - m);
    }
}

__device__ __forceinline__ void v3_lse_merge(float& m, float& l, float m2, float l2) {
    if (l2 <= 0.0f) return;
    if (l <= 0.0f) { m = m2; l = l2; return; }
    if (m2 > m) {
        l = fmaf(l, expf(m - m2), l2);
        m = m2;
    } else {
        l = fmaf(l2, expf(m2 - m), l);
    }
}

// (9a-fast) Blackwell Fast 32K H64-INT6 Draft Head + Per-CTA Top-8 + Exact Online LogSumExp:
//   - Path 1 (`B == 1`, `H <= 2048`, `H % 1024 == 0`): `t1_v4`-style padded-SMEM `ldg_stream_u4` + `ldg_stream_u2` (0 bank conflicts, 0 spills!)
//   - Path 2 (`B in 2..4`, `H % 128 == 0`): Blackwell Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
//     with double-buffered padded SMEM `X_rot`, 128-bit `ldg_stream_u4` + 64-bit `ldg_stream_u2`, exact per-64 FP32 scales,
//     128 rows/CTA (256 CTAs for V=32768 -> 1 pass/CTA, zero SMEM Top-8 insertion sort, 0 spills!)
__device__ __forceinline__ uint32_t v3_h64_unpack2_int6_bits(uint32_t lo, uint16_t hi, int pair_idx, __half2 bias) {
    const int i0 = pair_idx * 2;
    const int i1 = i0 + 1;
    const uint32_t q0 = ((lo >> (i0 * 4)) & 0xFu) | (((hi >> (i0 * 2)) & 0x3u) << 4);
    const uint32_t q1 = ((lo >> (i1 * 4)) & 0xFu) | (((hi >> (i1 * 2)) & 0x3u) << 4);
    const uint32_t b  = 0x64006400u | q0 | (q1 << 16);
    const __half2  v  = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ __half2 v3_h64_dot8_h2(uint32_t lo, uint16_t hi, const uint4& xraw, __half2 bias) {
    const __half2* xv = reinterpret_cast<const __half2*>(&xraw);
    const uint32_t w0 = v3_h64_unpack2_int6_bits(lo, hi, 0, bias);
    const uint32_t w1 = v3_h64_unpack2_int6_bits(lo, hi, 1, bias);
    const uint32_t w2 = v3_h64_unpack2_int6_bits(lo, hi, 2, bias);
    const uint32_t w3 = v3_h64_unpack2_int6_bits(lo, hi, 3, bias);
    __half2 ha = __hmul2(xv[0], *reinterpret_cast<const __half2*>(&w0));
    ha = __hfma2(xv[1], *reinterpret_cast<const __half2*>(&w1), ha);
    ha = __hfma2(xv[2], *reinterpret_cast<const __half2*>(&w2), ha);
    ha = __hfma2(xv[3], *reinterpret_cast<const __half2*>(&w3), ha);
    return ha;
}

__device__ __forceinline__ void v3_pair_cmp_swap(float& va, int32_t& ia, float& vb, int32_t& ib) {
    if (v3_top_better(vb, ib, va, ia)) {
        const float tf = va; va = vb; vb = tf;
        const int32_t ti = ia; ia = ib; ib = ti;
    }
}

__device__ __forceinline__ void v3_warp_top8_lse_from_sh128(
    const float* sh_row128,
    int row_base, int V,
    float* blk_val, int32_t* blk_idx, float* blk_m, float* blk_l,
    int b_idx, int n_blocks, int blk_id, int lane
) {
    const int g0 = row_base + lane;
    const int g1 = row_base + lane + 32;
    const int g2 = row_base + lane + 64;
    const int g3 = row_base + lane + 96;

    float   v0 = (g0 < V) ? sh_row128[lane]      : -FLT_MAX;
    int32_t i0 = (g0 < V) ? g0                   : -1;
    float   v1 = (g1 < V) ? sh_row128[lane + 32] : -FLT_MAX;
    int32_t i1 = (g1 < V) ? g1                   : -1;
    float   v2 = (g2 < V) ? sh_row128[lane + 64] : -FLT_MAX;
    int32_t i2 = (g2 < V) ? g2                   : -1;
    float   v3 = (g3 < V) ? sh_row128[lane + 96] : -FLT_MAX;
    int32_t i3 = (g3 < V) ? g3                   : -1;

    float lm = -1e30f, ll = 0.0f;
    if (i0 >= 0) v3_lse_add(lm, ll, v0);
    if (i1 >= 0) v3_lse_add(lm, ll, v1);
    if (i2 >= 0) v3_lse_add(lm, ll, v2);
    if (i3 >= 0) v3_lse_add(lm, ll, v3);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_down_sync(0xffffffffu, lm, o);
        const float ol = __shfl_down_sync(0xffffffffu, ll, o);
        v3_lse_merge(lm, ll, om, ol);
    }
    if (lane == 0) {
        const size_t mb_idx = static_cast<size_t>(b_idx) * n_blocks + blk_id;
        blk_m[mb_idx] = lm;
        blk_l[mb_idx] = ll;
    }

    // 5-compare register-only sorting network: (v0,i0) >= (v1,i1) >= (v2,i2) >= (v3,i3)
    v3_pair_cmp_swap(v0, i0, v1, i1);
    v3_pair_cmp_swap(v2, i2, v3, i3);
    v3_pair_cmp_swap(v0, i0, v2, i2);
    v3_pair_cmp_swap(v1, i1, v3, i3);
    v3_pair_cmp_swap(v1, i1, v2, i2);

    const size_t out_base = (static_cast<size_t>(b_idx) * n_blocks + blk_id) * kTopKOut;
    #pragma unroll
    for (int m = 0; m < kTopKOut; ++m) {
        float   wv = v0;
        int32_t wi = i0;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, wv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, o);
            if (v3_top_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        wv = __shfl_sync(0xffffffffu, wv, 0);
        wi = __shfl_sync(0xffffffffu, wi, 0);
        if (lane == 0) {
            blk_val[out_base + m] = wv;
            blk_idx[out_base + m] = wi;
        }
        if (wi >= 0 && i0 == wi) {
            v0 = v1; i0 = i1;
            v1 = v2; i1 = i2;
            v2 = v3; i2 = i3;
            v3 = -FLT_MAX; i3 = -1;
        }
    }
}

template <bool WRITE_LOGITS>
__global__ void __launch_bounds__(256, 4) v3_h64_int6_head_b1_u4_top8_lse_kernel(
    const __half*   __restrict__ X_rot,    // [1, H] (H <= 2048, H % 1024 == 0)
    const uint32_t* __restrict__ W_qlo,    // [V, H/8]
    const uint16_t* __restrict__ W_qhi,    // [V, H/8]
    const __half*   __restrict__ W_sc,     // [V, H/64]
    float*          __restrict__ blk_val,  // [1, n_blocks, 8]
    int32_t*        __restrict__ blk_idx,  // [1, n_blocks, 8]
    float*          __restrict__ blk_m,    // [1, n_blocks]
    float*          __restrict__ blk_l,    // [1, n_blocks]
    float*          __restrict__ Y_logits, // optional [1, V_stride]
    int V, int H, int V_stride,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    if (v3_eff_batch(st_batch, 1) <= 0) return;
    (void)Y_logits;
    (void)V_stride;
    __shared__ __align__(16) __half sh_x[2560]; // (2048/32) * 40 halfs = 5120 B, 0 bank conflicts on uint4!
    __shared__ float sh_out[128];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_u4 = H >> 3;
    for (int idx = tid; idx < n_u4; idx += 256) {
        const int b32 = idx >> 2;
        const int sub = idx & 3;
        *reinterpret_cast<uint4*>(&sh_x[b32 * 40 + sub * 8]) =
            *reinterpret_cast<const uint4*>(X_rot + idx * 8);
    }
    __syncthreads();

    const int row_base = blockIdx.x * 128;
    const int n_k1024  = H >> 10;
    const int n_kb64   = H >> 6;
    const size_t stride_w = static_cast<size_t>(H >> 3);
    const int sub_blk = lane >> 1;
    const __half2 bias = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    for (int r_loc = 0; r_loc < 16; ++r_loc) {
        const int row = row_base + warp * 16 + r_loc;
        if (row >= V) {
            if (lane == 0) sh_out[warp * 16 + r_loc] = -FLT_MAX;
            continue;
        }
        const uint32_t* wlo = W_qlo + static_cast<size_t>(row) * stride_w;
        const uint16_t* whi = W_qhi + static_cast<size_t>(row) * stride_w;
        const __half*   sc  = W_sc  + static_cast<size_t>(row) * n_kb64;
        float acc = 0.0f;

        for (int k1024 = 0; k1024 < n_k1024; ++k1024) {
            const uint4 lo4 = kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(wlo + k1024 * 128 + lane * 4), l2_pol);
            const uint2 hi2 = kernels::ldg_stream_u2(reinterpret_cast<const uint2*>(whi + k1024 * 128 + lane * 4), l2_pol);
            const float s   = __half2float(__ldg(sc + k1024 * 16 + sub_blk));
            const int xb    = (k1024 * 32 + lane) * 40;
            const uint4 x0  = *reinterpret_cast<const uint4*>(&sh_x[xb + 0]);
            const uint4 x1  = *reinterpret_cast<const uint4*>(&sh_x[xb + 8]);
            const uint4 x2  = *reinterpret_cast<const uint4*>(&sh_x[xb + 16]);
            const uint4 x3  = *reinterpret_cast<const uint4*>(&sh_x[xb + 24]);

            const float2 f0 = __half22float2(v3_h64_dot8_h2(lo4.x, static_cast<uint16_t>(hi2.x & 0xFFFFu), x0, bias));
            const float2 f1 = __half22float2(v3_h64_dot8_h2(lo4.y, static_cast<uint16_t>(hi2.x >> 16),     x1, bias));
            const float2 f2 = __half22float2(v3_h64_dot8_h2(lo4.z, static_cast<uint16_t>(hi2.y & 0xFFFFu), x2, bias));
            const float2 f3 = __half22float2(v3_h64_dot8_h2(lo4.w, static_cast<uint16_t>(hi2.y >> 16),     x3, bias));
            const float d   = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
            acc = fmaf(d, s, acc);
        }

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) {
            if constexpr (WRITE_LOGITS) {
                (void)V_stride;
                Y_logits[row] = acc;
            }
            sh_out[warp * 16 + r_loc] = acc;
        }
    }
    __syncthreads();

    if (warp == 0) {
        v3_warp_top8_lse_from_sh128(sh_out, row_base, V, blk_val, blk_idx, blk_m, blk_l, 0, gridDim.x, blockIdx.x, lane);
    }
}

template <bool WRITE_LOGITS>
__global__ void __launch_bounds__(256, 4) v3_h64_int6_head_tc_top8_lse_kernel(
    const __half*   __restrict__ X_rot,    // [B, H] (B in 1..4, H % 128 == 0)
    const uint32_t* __restrict__ W_qlo,    // [V, H/8]
    const uint16_t* __restrict__ W_qhi,    // [V, H/8]
    const __half*   __restrict__ W_sc,     // [V, H/64]
    float*          __restrict__ blk_val,  // [B, n_blocks, 8]
    int32_t*        __restrict__ blk_idx,  // [B, n_blocks, 8]
    float*          __restrict__ blk_m,    // [B, n_blocks]
    float*          __restrict__ blk_l,    // [B, n_blocks]
    float*          __restrict__ Y_logits, // optional [B, V_stride]
    int B, int V, int H, int V_stride,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_B = v3_eff_batch(st_batch, B);
    if (eff_B <= 0) return;
    (void)Y_logits;
    (void)V_stride;
    __shared__ __align__(16) __half sh_x[2][4][136]; // +8 half padding per row -> 0 bank conflicts!
    __shared__ float sh_out[4][128];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int row_base = blockIdx.x * 128;
    const int row0     = row_base + warp * 16 + g;
    const int row1     = row0 + 8;
    const bool valid0  = (row0 < V);
    const bool valid1  = (row1 < V);

    const int n_k128   = H >> 7;
    const int n_kb64   = H >> 6;
    const size_t stride_w = static_cast<size_t>(H >> 3);

    const uint32_t* wlo0 = W_qlo + static_cast<size_t>(valid0 ? row0 : 0) * stride_w;
    const uint16_t* whi0 = W_qhi + static_cast<size_t>(valid0 ? row0 : 0) * stride_w;
    const __half*   sc0  = W_sc  + static_cast<size_t>(valid0 ? row0 : 0) * n_kb64;
    const uint32_t* wlo1 = W_qlo + static_cast<size_t>(valid1 ? row1 : 0) * stride_w;
    const uint16_t* whi1 = W_qhi + static_cast<size_t>(valid1 ? row1 : 0) * stride_w;
    const __half*   sc1  = W_sc  + static_cast<size_t>(valid1 ? row1 : 0) * n_kb64;

    const __half2  bias   = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    auto load_x128 = [&](int buf, int k128_idx) {
        if (tid < 64) {
            const int xb = tid >> 4;        // 0..3
            const int xc = (tid & 15) * 8;  // 0..120
            if (xb < eff_B) {
                *reinterpret_cast<uint4*>(&sh_x[buf][xb][xc]) =
                    *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(xb) * H + k128_idx * 128 + xc);
            } else {
                *reinterpret_cast<uint4*>(&sh_x[buf][xb][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    load_x128(0, 0);
    __syncthreads();

    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur_buf  = k128 & 1;
        const int next_buf = cur_buf ^ 1;
        if (k128 + 1 < n_k128) load_x128(next_buf, k128 + 1);

        const uint4 lo0 = kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(wlo0 + k128 * 16) + t, l2_pol);
        const uint2 hi0 = kernels::ldg_stream_u2(reinterpret_cast<const uint2*>(whi0 + k128 * 16) + t, l2_pol);
        const uint4 lo1 = kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(wlo1 + k128 * 16) + t, l2_pol);
        const uint2 hi1 = kernels::ldg_stream_u2(reinterpret_cast<const uint2*>(whi1 + k128 * 16) + t, l2_pol);

        const uint32_t sc0_raw = __ldg(reinterpret_cast<const uint32_t*>(sc0 + k128 * 2));
        const uint32_t sc1_raw = __ldg(reinterpret_cast<const uint32_t*>(sc1 + k128 * 2));
        const float2 fs0 = __half22float2(*reinterpret_cast<const __half2*>(&sc0_raw));
        const float2 fs1 = __half22float2(*reinterpret_cast<const __half2*>(&sc1_raw));

        #pragma unroll
        for (int half64 = 0; half64 < 2; ++half64) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int src_t    = half64 * 2 + (s >> 1);
                const int src_lane = (g << 2) | src_t;
                const uint32_t wlo0_a  = __shfl_sync(0xffffffffu, (s & 1) ? lo0.z : lo0.x, src_lane);
                const uint32_t wlo0_b  = __shfl_sync(0xffffffffu, (s & 1) ? lo0.w : lo0.y, src_lane);
                const uint32_t whi0_ab = __shfl_sync(0xffffffffu, (s & 1) ? hi0.y : hi0.x, src_lane);
                const uint32_t wlo1_a  = __shfl_sync(0xffffffffu, (s & 1) ? lo1.z : lo1.x, src_lane);
                const uint32_t wlo1_b  = __shfl_sync(0xffffffffu, (s & 1) ? lo1.w : lo1.y, src_lane);
                const uint32_t whi1_ab = __shfl_sync(0xffffffffu, (s & 1) ? hi1.y : hi1.x, src_lane);

                const uint32_t a0 = v3_h64_unpack2_int6_bits(wlo0_a, static_cast<uint16_t>(whi0_ab & 0xFFFFu), t, bias);
                const uint32_t a1 = v3_h64_unpack2_int6_bits(wlo1_a, static_cast<uint16_t>(whi1_ab & 0xFFFFu), t, bias);
                const uint32_t a2 = v3_h64_unpack2_int6_bits(wlo0_b, static_cast<uint16_t>(whi0_ab >> 16),     t, bias);
                const uint32_t a3 = v3_h64_unpack2_int6_bits(wlo1_b, static_cast<uint16_t>(whi1_ab >> 16),     t, bias);

                uint32_t b0 = 0u, b1 = 0u;
                if (g < eff_B) {
                    const int kc = half64 * 64 + s * 16;
                    b0 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][g][kc + t * 2]);
                    b1 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][g][kc + 8 + t * 2]);
                }
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const float s0 = (half64 == 0) ? fs0.x : fs0.y;
            const float s1 = (half64 == 0) ? fs1.x : fs1.y;
            acc0 = fmaf(d0, s0, acc0);
            acc1 = fmaf(d1, s0, acc1);
            acc2 = fmaf(d2, s1, acc2);
            acc3 = fmaf(d3, s1, acc3);
        }
        if (k128 + 1 < n_k128) __syncthreads();
    }

    if (t < 2) {
        const int b0 = t * 2;
        const int b1 = b0 + 1;
        if (b0 < eff_B) {
            sh_out[b0][warp * 16 + g]     = valid0 ? acc0 : -FLT_MAX;
            sh_out[b0][warp * 16 + g + 8] = valid1 ? acc2 : -FLT_MAX;
            if constexpr (WRITE_LOGITS) {
                const size_t ybase = static_cast<size_t>(b0) * V_stride;
                if (valid0) Y_logits[ybase + row0] = acc0;
                if (valid1) Y_logits[ybase + row1] = acc2;
            }
        }
        if (b1 < eff_B) {
            sh_out[b1][warp * 16 + g]     = valid0 ? acc1 : -FLT_MAX;
            sh_out[b1][warp * 16 + g + 8] = valid1 ? acc3 : -FLT_MAX;
            if constexpr (WRITE_LOGITS) {
                const size_t ybase = static_cast<size_t>(b1) * V_stride;
                if (valid0) Y_logits[ybase + row0] = acc1;
                if (valid1) Y_logits[ybase + row1] = acc3;
            }
        }
    }
    __syncthreads();

    if (warp < eff_B) {
        v3_warp_top8_lse_from_sh128(sh_out[warp], row_base, V, blk_val, blk_idx, blk_m, blk_l, warp, gridDim.x, blockIdx.x, lane);
    }
}

// (9a) Fused 32K H64-INT6 Draft Head + Per-CTA Top-8 + Exact Online LogSumExp (`B in 1..4`)
template <int TILE_B, bool WRITE_LOGITS>
__global__ void v3_h64_int6_head_top8_lse_kernel(
    const __half*   __restrict__ X_rot,    // [B, H]
    const uint32_t* __restrict__ W_qlo,    // [V, H/8]
    const uint16_t* __restrict__ W_qhi,    // [V, H/8]
    const __half*   __restrict__ W_sc,     // [V, H/64]
    float*          __restrict__ blk_val,  // [B, n_blocks, 8]
    int32_t*        __restrict__ blk_idx,  // [B, n_blocks, 8]
    float*          __restrict__ blk_m,    // [B, n_blocks]
    float*          __restrict__ blk_l,    // [B, n_blocks]
    float*          __restrict__ Y_logits, // optional [B, V_stride] FP32
    int B, int V, int H, int V_stride,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    B = v3_eff_batch(st_batch, B);
    if (B <= 0) return;
    constexpr int kWarps = 8; // blockDim.x == 256
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int n_kb64 = H >> 6;
    const int n_k256 = H >> 8;
    const int k_rem  = H & 255;
    const size_t stride_w = static_cast<size_t>(H >> 3);

    const int sub_blk = lane >> 3;
    const int sub_off = lane * 8;
    const __half2 bias = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = kernels::optc_l2_evict_first_policy();

    __shared__ float   sh_v0[kWarps][kMaxFrontier];
    __shared__ float   sh_v1[kWarps][kMaxFrontier];
    __shared__ float   sh_wv[kMaxFrontier][kWarps * kTopKOut];
    __shared__ int32_t sh_wi[kMaxFrontier][kWarps * kTopKOut];
    __shared__ float   sh_wm[kMaxFrontier][kWarps];
    __shared__ float   sh_wl[kMaxFrontier][kWarps];

    if (lane < B) {
        float*   tv = &sh_wv[lane][warp * kTopKOut];
        int32_t* ti = &sh_wi[lane][warp * kTopKOut];
        #pragma unroll
        for (int m = 0; m < kTopKOut; ++m) { tv[m] = -FLT_MAX; ti[m] = -1; }
        sh_wm[lane][warp] = -1e30f;
        sh_wl[lane][warp] = 0.0f;
    }

    const int row_stride = gridDim.x * kWarps * 2;
    for (int row0 = (blockIdx.x * kWarps + warp) * 2; row0 < V; row0 += row_stride) {
        const bool has_r1 = (row0 + 1) < V;
        const int row1 = has_r1 ? (row0 + 1) : row0;

        const uint32_t* wlo0 = W_qlo + static_cast<size_t>(row0) * stride_w;
        const uint16_t* whi0 = W_qhi + static_cast<size_t>(row0) * stride_w;
        const __half*   sc0  = W_sc  + static_cast<size_t>(row0) * n_kb64;
        const uint32_t* wlo1 = W_qlo + static_cast<size_t>(row1) * stride_w;
        const uint16_t* whi1 = W_qhi + static_cast<size_t>(row1) * stride_w;
        const __half*   sc1  = W_sc  + static_cast<size_t>(row1) * n_kb64;

        float acc0[TILE_B], acc1[TILE_B];
        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

        for (int k256 = 0; k256 < n_k256; ++k256) {
            const uint32_t lo0 = kernels::ldg_stream_u32(wlo0 + k256 * 32 + lane, l2_pol);
            const uint16_t hi0 = kernels::ldg_stream_u16(whi0 + k256 * 32 + lane, l2_pol);
            const float s0     = __half2float(__ldg(sc0 + k256 * 4 + sub_blk));
            const uint32_t lo1 = kernels::ldg_stream_u32(wlo1 + k256 * 32 + lane, l2_pol);
            const uint16_t hi1 = kernels::ldg_stream_u16(whi1 + k256 * 32 + lane, l2_pol);
            const float s1     = __half2float(__ldg(sc1 + k256 * 4 + sub_blk));

            __half2 q0[4], q1[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int i0 = p * 2, i1 = p * 2 + 1;
                uint32_t a0 = ((lo0 >> (i0 * 4)) & 0xFu) | (((hi0 >> (i0 * 2)) & 0x3u) << 4);
                uint32_t a1 = ((lo0 >> (i1 * 4)) & 0xFu) | (((hi0 >> (i1 * 2)) & 0x3u) << 4);
                uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
                q0[p] = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);

                uint32_t c0 = ((lo1 >> (i0 * 4)) & 0xFu) | (((hi1 >> (i0 * 2)) & 0x3u) << 4);
                uint32_t c1 = ((lo1 >> (i1 * 4)) & 0xFu) | (((hi1 >> (i1 * 2)) & 0x3u) << 4);
                uint32_t b1 = 0x64006400u | c0 | (c1 << 16);
                q1[p] = __hadd2(*reinterpret_cast<const __half2*>(&b1), bias);
            }
            const int k_base = k256 * 256 + sub_off;
            #pragma unroll
            for (int b = 0; b < TILE_B; ++b) {
                if (b < B) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(b) * H + k_base);
                    const __half2* xv = reinterpret_cast<const __half2*>(&raw);
                    __half2 ha0 = __hmul2(xv[0], q0[0]);
                    ha0 = __hfma2(xv[1], q0[1], ha0);
                    ha0 = __hfma2(xv[2], q0[2], ha0);
                    ha0 = __hfma2(xv[3], q0[3], ha0);
                    float2 hf0 = __half22float2(ha0);
                    acc0[b] = fmaf(hf0.x + hf0.y, s0, acc0[b]);

                    __half2 ha1 = __hmul2(xv[0], q1[0]);
                    ha1 = __hfma2(xv[1], q1[1], ha1);
                    ha1 = __hfma2(xv[2], q1[2], ha1);
                    ha1 = __hfma2(xv[3], q1[3], ha1);
                    float2 hf1 = __half22float2(ha1);
                    acc1[b] = fmaf(hf1.x + hf1.y, s1, acc1[b]);
                }
            }
        }

        if (k_rem > 0 && sub_off < k_rem) {
            const uint32_t lo0 = kernels::ldg_stream_u32(wlo0 + n_k256 * 32 + lane, l2_pol);
            const uint16_t hi0 = kernels::ldg_stream_u16(whi0 + n_k256 * 32 + lane, l2_pol);
            const float s0     = __half2float(__ldg(sc0 + n_k256 * 4 + sub_blk));
            const uint32_t lo1 = kernels::ldg_stream_u32(wlo1 + n_k256 * 32 + lane, l2_pol);
            const uint16_t hi1 = kernels::ldg_stream_u16(whi1 + n_k256 * 32 + lane, l2_pol);
            const float s1     = __half2float(__ldg(sc1 + n_k256 * 4 + sub_blk));
            __half2 q0[4], q1[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int i0 = p * 2, i1 = p * 2 + 1;
                uint32_t a0 = ((lo0 >> (i0 * 4)) & 0xFu) | (((hi0 >> (i0 * 2)) & 0x3u) << 4);
                uint32_t a1 = ((lo0 >> (i1 * 4)) & 0xFu) | (((hi0 >> (i1 * 2)) & 0x3u) << 4);
                uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
                q0[p] = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);
                uint32_t c0 = ((lo1 >> (i0 * 4)) & 0xFu) | (((hi1 >> (i0 * 2)) & 0x3u) << 4);
                uint32_t c1 = ((lo1 >> (i1 * 4)) & 0xFu) | (((hi1 >> (i1 * 2)) & 0x3u) << 4);
                uint32_t b1 = 0x64006400u | c0 | (c1 << 16);
                q1[p] = __hadd2(*reinterpret_cast<const __half2*>(&b1), bias);
            }
            const int k_base = n_k256 * 256 + sub_off;
            #pragma unroll
            for (int b = 0; b < TILE_B; ++b) {
                if (b < B) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(b) * H + k_base);
                    const __half2* xv = reinterpret_cast<const __half2*>(&raw);
                    __half2 ha0 = __hmul2(xv[0], q0[0]);
                    ha0 = __hfma2(xv[1], q0[1], ha0);
                    ha0 = __hfma2(xv[2], q0[2], ha0);
                    ha0 = __hfma2(xv[3], q0[3], ha0);
                    float2 hf0 = __half22float2(ha0);
                    acc0[b] = fmaf(hf0.x + hf0.y, s0, acc0[b]);
                    __half2 ha1 = __hmul2(xv[0], q1[0]);
                    ha1 = __hfma2(xv[1], q1[1], ha1);
                    ha1 = __hfma2(xv[2], q1[2], ha1);
                    ha1 = __hfma2(xv[3], q1[3], ha1);
                    float2 hf1 = __half22float2(ha1);
                    acc1[b] = fmaf(hf1.x + hf1.y, s1, acc1[b]);
                }
            }
        }

        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) {
            if (b < B) {
                float v0 = acc0[b], v1 = acc1[b];
                for (int o = 16; o > 0; o >>= 1) {
                    v0 += __shfl_down_sync(0xffffffffu, v0, o);
                    v1 += __shfl_down_sync(0xffffffffu, v1, o);
                }
                if (lane == 0) {
                    if constexpr (WRITE_LOGITS) {
                        const size_t ybase = static_cast<size_t>(b) * V_stride;
                        Y_logits[ybase + row0] = v0;
                        if (has_r1) Y_logits[ybase + row1] = v1;
                    }
                    sh_v0[warp][b] = v0;
                    sh_v1[warp][b] = v1;
                }
            }
        }
        __syncwarp();
        if (lane < B) {
            float*   tv = &sh_wv[lane][warp * kTopKOut];
            int32_t* ti = &sh_wi[lane][warp * kTopKOut];
            const float v0 = sh_v0[warp][lane];
            v3_top8_insert(tv, ti, v0, row0);
            float wm = sh_wm[lane][warp];
            float wl = sh_wl[lane][warp];
            v3_lse_add(wm, wl, v0);
            if (has_r1) {
                const float v1 = sh_v1[warp][lane];
                v3_top8_insert(tv, ti, v1, row1);
                v3_lse_add(wm, wl, v1);
            }
            sh_wm[lane][warp] = wm;
            sh_wl[lane][warp] = wl;
        }
    }

    __syncthreads();

    // Reduce 8 warps -> 1 CTA Top-8 and 1 CTA (m, l) per batch item b in 0..B-1
    for (int b = warp; b < B; b += kWarps) {
        if (lane == 0) {
            float cm = -1e30f, cl = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) v3_lse_merge(cm, cl, sh_wm[b][w], sh_wl[b][w]);
            blk_m[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = cm;
            blk_l[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = cl;
        }
        float   vA = sh_wv[b][lane];
        int32_t iA = sh_wi[b][lane];
        float   vB = sh_wv[b][lane + 32];
        int32_t iB = sh_wi[b][lane + 32];
        if (v3_top_better(vB, iB, vA, iA)) {
            float tf = vA; vA = vB; vB = tf;
            int32_t ti_ = iA; iA = iB; iB = ti_;
        }
        const size_t out_base = (static_cast<size_t>(b) * gridDim.x + blockIdx.x) * kTopKOut;
        #pragma unroll
        for (int m = 0; m < kTopKOut; ++m) {
            float   wv = vA;
            int32_t wi = iA;
            for (int o = 16; o > 0; o >>= 1) {
                float   ov = __shfl_down_sync(0xffffffffu, wv, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, wi, o);
                if (v3_top_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
            }
            wv = __shfl_sync(0xffffffffu, wv, 0);
            wi = __shfl_sync(0xffffffffu, wi, 0);
            if (lane == 0) {
                blk_val[out_base + m] = wv;
                blk_idx[out_base + m] = wi;
            }
            if (wi >= 0 && iA == wi) {
                vA = vB; iA = iB;
                vB = -FLT_MAX; iB = -1;
            }
        }
    }
}

// (9b) Fused BF16 Draft Head + Per-CTA Top-8 + Exact Online LogSumExp (for BF16 ablation!)
template <int TILE_B, bool WRITE_LOGITS>
__global__ void v3_bf16_head_top8_lse_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float*               __restrict__ blk_val,
    int32_t*             __restrict__ blk_idx,
    float*               __restrict__ blk_m,
    float*               __restrict__ blk_l,
    float*               __restrict__ Y_logits,
    int B, int V, int H, int V_stride,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    B = v3_eff_batch(st_batch, B);
    if (B <= 0) return;
    constexpr int kWarps = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_vec = H >> 3;

    __shared__ float   sh_v0[kWarps][kMaxFrontier];
    __shared__ float   sh_v1[kWarps][kMaxFrontier];
    __shared__ float   sh_wv[kMaxFrontier][kWarps * kTopKOut];
    __shared__ int32_t sh_wi[kMaxFrontier][kWarps * kTopKOut];
    __shared__ float   sh_wm[kMaxFrontier][kWarps];
    __shared__ float   sh_wl[kMaxFrontier][kWarps];

    if (lane < B) {
        float*   tv = &sh_wv[lane][warp * kTopKOut];
        int32_t* ti = &sh_wi[lane][warp * kTopKOut];
        #pragma unroll
        for (int m = 0; m < kTopKOut; ++m) { tv[m] = -FLT_MAX; ti[m] = -1; }
        sh_wm[lane][warp] = -1e30f;
        sh_wl[lane][warp] = 0.0f;
    }

    const int row_stride = gridDim.x * kWarps * 2;
    for (int row0 = (blockIdx.x * kWarps + warp) * 2; row0 < V; row0 += row_stride) {
        const bool has_r1 = (row0 + 1) < V;
        const int row1 = has_r1 ? (row0 + 1) : row0;
        const __nv_bfloat16* w0 = W + static_cast<size_t>(row0) * H;
        const __nv_bfloat16* w1 = W + static_cast<size_t>(row1) * H;

        float acc0[TILE_B], acc1[TILE_B];
        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

        for (int kv = lane; kv < k_vec; kv += 32) {
            const int k_off = kv << 3;
            const uint4 rw0 = __ldg(reinterpret_cast<const uint4*>(w0 + k_off));
            const uint4 rw1 = __ldg(reinterpret_cast<const uint4*>(w1 + k_off));
            const auto* bw0 = reinterpret_cast<const __nv_bfloat162*>(&rw0);
            const auto* bw1 = reinterpret_cast<const __nv_bfloat162*>(&rw1);
            float2 fw0[4], fw1[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                fw0[p] = __bfloat1622float2(bw0[p]);
                fw1[p] = __bfloat1622float2(bw1[p]);
            }
            #pragma unroll
            for (int b = 0; b < TILE_B; ++b) {
                if (b < B) {
                    const uint4 rx = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(b) * H + k_off);
                    const auto* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 fx = __bfloat1622float2(bx[p]);
                        acc0[b] = fmaf(fx.x, fw0[p].x, fmaf(fx.y, fw0[p].y, acc0[b]));
                        acc1[b] = fmaf(fx.x, fw1[p].x, fmaf(fx.y, fw1[p].y, acc1[b]));
                    }
                }
            }
        }

        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) {
            if (b < B) {
                float v0 = acc0[b], v1 = acc1[b];
                for (int o = 16; o > 0; o >>= 1) {
                    v0 += __shfl_down_sync(0xffffffffu, v0, o);
                    v1 += __shfl_down_sync(0xffffffffu, v1, o);
                }
                if (lane == 0) {
                    if constexpr (WRITE_LOGITS) {
                        const size_t ybase = static_cast<size_t>(b) * V_stride;
                        Y_logits[ybase + row0] = v0;
                        if (has_r1) Y_logits[ybase + row1] = v1;
                    }
                    sh_v0[warp][b] = v0;
                    sh_v1[warp][b] = v1;
                }
            }
        }
        __syncwarp();
        if (lane < B) {
            float*   tv = &sh_wv[lane][warp * kTopKOut];
            int32_t* ti = &sh_wi[lane][warp * kTopKOut];
            const float v0 = sh_v0[warp][lane];
            v3_top8_insert(tv, ti, v0, row0);
            float wm = sh_wm[lane][warp], wl = sh_wl[lane][warp];
            v3_lse_add(wm, wl, v0);
            if (has_r1) {
                const float v1 = sh_v1[warp][lane];
                v3_top8_insert(tv, ti, v1, row1);
                v3_lse_add(wm, wl, v1);
            }
            sh_wm[lane][warp] = wm;
            sh_wl[lane][warp] = wl;
        }
    }

    __syncthreads();

    for (int b = warp; b < B; b += kWarps) {
        if (lane == 0) {
            float cm = -1e30f, cl = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) v3_lse_merge(cm, cl, sh_wm[b][w], sh_wl[b][w]);
            blk_m[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = cm;
            blk_l[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = cl;
        }
        float   vA = sh_wv[b][lane];
        int32_t iA = sh_wi[b][lane];
        float   vB = sh_wv[b][lane + 32];
        int32_t iB = sh_wi[b][lane + 32];
        if (v3_top_better(vB, iB, vA, iA)) {
            float tf = vA; vA = vB; vB = tf;
            int32_t ti_ = iA; iA = iB; iB = ti_;
        }
        const size_t out_base = (static_cast<size_t>(b) * gridDim.x + blockIdx.x) * kTopKOut;
        #pragma unroll
        for (int m = 0; m < kTopKOut; ++m) {
            float   wv = vA;
            int32_t wi = iA;
            for (int o = 16; o > 0; o >>= 1) {
                float   ov = __shfl_down_sync(0xffffffffu, wv, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, wi, o);
                if (v3_top_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
            }
            wv = __shfl_sync(0xffffffffu, wv, 0);
            wi = __shfl_sync(0xffffffffu, wi, 0);
            if (lane == 0) { blk_val[out_base + m] = wv; blk_idx[out_base + m] = wi; }
            if (wi >= 0 && iA == wi) { vA = vB; iA = iB; vB = -FLT_MAX; iB = -1; }
        }
    }
}

// (9c) DynamicCopyHead OOV Dot-Product Scoring:
//      `copy_logits[b, u] = (dot(q_copy[b], embed[oov_ids[u]]) / sqrt(H)) * copy_scale + copy_bias`
//      100% CUDA-Graph safe: early-exits when `u >= st->n_oov`!
template <int TILE_B, bool WRITE_LOGITS>
__global__ void v3_copy_head_score_kernel(
    const __nv_bfloat16*     __restrict__ Q_copy,      // [B, H] BF16 (w_up(w_down(g_out)))
    const __nv_bfloat16*     __restrict__ embed_table, // [V_target, H] BF16
    const int32_t*           __restrict__ oov_ids,     // [<= 512]
    const float*             __restrict__ copy_scale,  // [1]
    const float*             __restrict__ copy_bias,   // [1]
    const ArStepStateDevice* __restrict__ st,
    float*                   __restrict__ CopyLogits,  // [B, kMaxOovTokens]
    float*                   __restrict__ Y_logits,    // optional [B, V_stride] FP32
    int B, int H, int V_draft, int V_stride
) {
    B = v3_eff_batch(st, B);
    if (B <= 0) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int u = blockIdx.x * nwarps + warp;
    const int n_oov = st->n_oov;
    if (u >= n_oov) return;

    const int32_t tid_oov = oov_ids[u];
    const __nv_bfloat16* er = embed_table + static_cast<size_t>(tid_oov) * H;
    const int k_vec = H >> 3;

    float acc[TILE_B];
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) acc[b] = 0.0f;

    for (int kv = lane; kv < k_vec; kv += 32) {
        const int k_off = kv << 3;
        const uint4 re = __ldg(reinterpret_cast<const uint4*>(er + k_off));
        const auto* be = reinterpret_cast<const __nv_bfloat162*>(&re);
        float2 fe[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) fe[p] = __bfloat1622float2(be[p]);
        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) {
            if (b < B) {
                const uint4 rq = *reinterpret_cast<const uint4*>(Q_copy + static_cast<size_t>(b) * H + k_off);
                const auto* bq = reinterpret_cast<const __nv_bfloat162*>(&rq);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fq = __bfloat1622float2(bq[p]);
                    acc[b] = fmaf(fq.x, fe[p].x, fmaf(fq.y, fe[p].y, acc[b]));
                }
            }
        }
    }

    const float scale_eff = __fdiv_rn(__ldg(copy_scale), __fsqrt_rn(static_cast<float>(H)));
    const float bias_v = __ldg(copy_bias);
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < B) {
            float v = acc[b];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) {
                const float lg = fmaf(v, scale_eff, bias_v);
                CopyLogits[static_cast<size_t>(b) * kMaxOovTokens + u] = lg;
                if constexpr (WRITE_LOGITS) {
                    if (Y_logits != nullptr && (V_draft + u) < V_stride) {
                        Y_logits[static_cast<size_t>(b) * V_stride + V_draft + u] = lg;
                    }
                }
            }
        }
    }
}

// (9d) Stage-2 Unified Merge: combines `32K` static per-CTA (Top-8 + LSE) AND `<= 512` DynamicCopyHead OOV logits
//      into exact global `log_softmax` + Top-8 target-vocab `(tid, logp, raw_logit)` per batch item `b in 0..B-1`!
__global__ void v3_head_copy_merge_top8_kernel(
    const float*             __restrict__ blk_val,         // [B, n_blocks, 8]
    const int32_t*           __restrict__ blk_idx,         // [B, n_blocks, 8]
    const float*             __restrict__ blk_m,           // [B, n_blocks]
    const float*             __restrict__ blk_l,           // [B, n_blocks]
    const float*             __restrict__ CopyLogits,      // [B, kMaxOovTokens] (optional if n_oov==0)
    const int32_t*           __restrict__ draft_vocab_ids, // [V_draft]
    const int32_t*           __restrict__ active_oov_ids,  // [<= 512]
    const ArStepStateDevice* __restrict__ st,
    int32_t*                 __restrict__ out_top8_tids,   // [B, 8] target vocab IDs
    float*                   __restrict__ out_top8_logp,   // [B, 8] exact log_softmax
    float*                   __restrict__ out_top8_logits, // [B, 8] raw FP32 logits
    int B, int n_blocks, int V_draft
) {
    const int eff_B = v3_eff_batch(st, B);
    const int b = blockIdx.x;
    if (b >= eff_B) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nw   = blockDim.x >> 5;
    const int n_oov = st->n_oov;

    // 1) Exact global LogSumExp across all static CTA blocks AND all active OOV tokens
    float lm = -1e30f, ll = 0.0f;
    const float* bm_row = blk_m + static_cast<size_t>(b) * n_blocks;
    const float* bl_row = blk_l + static_cast<size_t>(b) * n_blocks;
    for (int i = tid; i < n_blocks; i += blockDim.x) {
        v3_lse_merge(lm, ll, bm_row[i], bl_row[i]);
    }
    const float* copy_row = (CopyLogits != nullptr) ? (CopyLogits + static_cast<size_t>(b) * kMaxOovTokens) : nullptr;
    if (copy_row != nullptr) {
        for (int u = tid; u < n_oov; u += blockDim.x) {
            v3_lse_add(lm, ll, copy_row[u]);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_down_sync(0xffffffffu, lm, o);
        const float ol = __shfl_down_sync(0xffffffffu, ll, o);
        v3_lse_merge(lm, ll, om, ol);
    }
    __shared__ float sm_m[8], sm_l[8];
    if (lane == 0) { sm_m[warp] = lm; sm_l[warp] = ll; }
    __syncthreads();
    if (tid < 32) {
        float fm = (tid < nw) ? sm_m[tid] : -1e30f;
        float fl = (tid < nw) ? sm_l[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) {
            const float om = __shfl_down_sync(0xffffffffu, fm, o);
            const float ol = __shfl_down_sync(0xffffffffu, fl, o);
            v3_lse_merge(fm, fl, om, ol);
        }
        if (tid == 0) sm_m[0] = fm + logf(fmaxf(fl, 1e-30f)); // exact global log_Z!
    }
    __syncthreads();
    const float log_z = sm_m[0];

    // 2) Zero-stack-frame 8-pass exact Top-8 over static CTA candidates + OOV copy candidates (100% L1-resident!)
    const int n_cand = n_blocks * kTopKOut;
    const float*   sv = blk_val + static_cast<size_t>(b) * n_cand;
    const int32_t* si = blk_idx + static_cast<size_t>(b) * n_cand;

    __shared__ float   sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t sm_picked[kTopKOut];
    const size_t out_base = static_cast<size_t>(b) * kTopKOut;

    for (int m = 0; m < kTopKOut; ++m) {
        float   wv = -FLT_MAX;
        int32_t wi = -1;
        for (int i = tid; i < n_cand; i += blockDim.x) {
            const int32_t id = si[i];
            if (id < 0) continue;
            bool skip = false;
            for (int p = 0; p < m; ++p) {
                if (sm_picked[p] == id) { skip = true; break; }
            }
            if (!skip) {
                const float val = sv[i];
                if (v3_top_better(val, id, wv, wi)) { wv = val; wi = id; }
            }
        }
        if (copy_row != nullptr) {
            for (int u = tid; u < n_oov; u += blockDim.x) {
                const int32_t id = V_draft + u;
                bool skip = false;
                for (int p = 0; p < m; ++p) {
                    if (sm_picked[p] == id) { skip = true; break; }
                }
                if (!skip) {
                    const float val = copy_row[u];
                    if (v3_top_better(val, id, wv, wi)) { wv = val; wi = id; }
                }
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, wv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, o);
            if (v3_top_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { sm_v[warp] = wv; sm_i[warp] = wi; }
        __syncthreads();
        if (tid < 32) {
            float   bv = (tid < nw) ? sm_v[tid] : -FLT_MAX;
            int32_t bi = (tid < nw) ? sm_i[tid] : -1;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
                if (v3_top_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (tid == 0) {
                sm_picked[m] = bi;
                int32_t target_tid = -1;
                if (bi >= 0) {
                    target_tid = (bi < V_draft) ? draft_vocab_ids[bi] : active_oov_ids[bi - V_draft];
                }
                out_top8_tids[out_base + m]   = target_tid;
                out_top8_logp[out_base + m]   = (bi >= 0) ? fminf(0.0f, bv - log_z) : -1e30f;
                out_top8_logits[out_base + m] = bv;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 10) Exact Deterministic Ward-16 Agglomerative Clustering (CPU FP32, per KV head)
// ============================================================================
inline void ward_cluster_kv_head(
    const __nv_bfloat16* k_win,
    const __nv_bfloat16* v_win,
    int N, int M, int HD,
    __nv_bfloat16* out_k,
    __nv_bfloat16* out_v,
    float* out_log_cnt
) {
    std::vector<float> sum_k(static_cast<size_t>(N) * HD);
    std::vector<float> sum_v(static_cast<size_t>(N) * HD);
    std::vector<float> mu(static_cast<size_t>(N) * HD);
    std::vector<int> cnt(N, 1);
    std::vector<uint8_t> alive(N, 1);

    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < HD; ++d) {
            const float kv = __bfloat162float(k_win[static_cast<size_t>(i) * HD + d]);
            const float vv = __bfloat162float(v_win[static_cast<size_t>(i) * HD + d]);
            sum_k[static_cast<size_t>(i) * HD + d] = kv;
            sum_v[static_cast<size_t>(i) * HD + d] = vv;
            mu[static_cast<size_t>(i) * HD + d]    = kv;
        }
    }

    auto ward_cost = [&](int a, int b) -> float {
        const float ca = static_cast<float>(cnt[a]);
        const float cb = static_cast<float>(cnt[b]);
        const float coeff = (ca * cb) / (ca + cb);
        const float* ma = mu.data() + static_cast<size_t>(a) * HD;
        const float* mb = mu.data() + static_cast<size_t>(b) * HD;
        float sq = 0.0f;
        for (int d = 0; d < HD; ++d) {
            const float diff = ma[d] - mb[d];
            sq += diff * diff;
        }
        return coeff * sq;
    };

    std::vector<float> dist(static_cast<size_t>(N) * N, FLT_MAX);
    for (int a = 0; a < N; ++a) {
        for (int b = a + 1; b < N; ++b) {
            const float c = ward_cost(a, b);
            dist[static_cast<size_t>(a) * N + b] = c;
            dist[static_cast<size_t>(b) * N + a] = c;
        }
    }

    int n_alive = N;
    while (n_alive > M) {
        float best_c = FLT_MAX;
        int best_a = -1, best_b = -1;
        for (int a = 0; a < N; ++a) {
            if (!alive[a]) continue;
            const float* da = dist.data() + static_cast<size_t>(a) * N;
            for (int b = a + 1; b < N; ++b) {
                if (!alive[b]) continue;
                const float c = da[b];
                if (c < best_c) { best_c = c; best_a = a; best_b = b; }
            }
        }
        if (best_a < 0 || best_b < 0) break;

        cnt[best_a] += cnt[best_b];
        const float inv_c = 1.0f / static_cast<float>(cnt[best_a]);
        float* ska = sum_k.data() + static_cast<size_t>(best_a) * HD;
        const float* skb = sum_k.data() + static_cast<size_t>(best_b) * HD;
        float* sva = sum_v.data() + static_cast<size_t>(best_a) * HD;
        const float* svb = sum_v.data() + static_cast<size_t>(best_b) * HD;
        float* ma = mu.data() + static_cast<size_t>(best_a) * HD;
        for (int d = 0; d < HD; ++d) {
            ska[d] += skb[d];
            sva[d] += svb[d];
            ma[d] = ska[d] * inv_c;
        }
        alive[best_b] = 0;
        --n_alive;

        for (int c = 0; c < N; ++c) {
            if (!alive[c] || c == best_a) continue;
            const float w = ward_cost(best_a, c);
            dist[static_cast<size_t>(best_a) * N + c] = w;
            dist[static_cast<size_t>(c) * N + best_a] = w;
        }
    }

    int m = 0;
    for (int a = 0; a < N && m < M; ++a) {
        if (!alive[a]) continue;
        const float inv_c = 1.0f / static_cast<float>(cnt[a]);
        const float* ska = sum_k.data() + static_cast<size_t>(a) * HD;
        const float* sva = sum_v.data() + static_cast<size_t>(a) * HD;
        for (int d = 0; d < HD; ++d) {
            out_k[static_cast<size_t>(m) * HD + d] = __float2bfloat16(ska[d] * inv_c);
            out_v[static_cast<size_t>(m) * HD + d] = __float2bfloat16(sva[d] * inv_c);
        }
        out_log_cnt[m] = std::log(static_cast<float>(cnt[a]));
        ++m;
    }
}

// ============================================================================
// 11) Unified Linear Launch Dispatchers (Auto-routes B=1..3 u4 vs B>=4 TC!)
// ============================================================================
template <bool ADD_RESIDUAL>
inline void launch_v3_nvfp4_linear(
    const __half* X_h,
    const LinearView& w,
    __nv_bfloat16* Y,
    int M, bool use_tc, cudaStream_t st,
    float* d_sk_part = nullptr,
    uint32_t* d_sk_done = nullptr,
    const ArStepStateDevice* st_batch = nullptr
) {
    if (use_tc && M >= 4 && (w.N % 16) == 0 && (w.K % 64) == 0) {
        const int n_row_blks = w.N / 16;
        if (M <= 8 && d_sk_part != nullptr && d_sk_done != nullptr &&
            n_row_blks < kNvfp4SplitKMaxBlks) {
            const int n_k4 = w.K >> 6;
            int sk = 1;
            if (n_k4 >= 16 && n_row_blks * 4 <= 512) sk = 4;
            else if (n_k4 >= 8)                      sk = 2;
            if (sk > 1) {
                v3_nvfp4_tc_m16n8k16_splitk_kernel<ADD_RESIDUAL><<<dim3(n_row_blks, sk), 128, 0, st>>>(
                    X_h, w.nvfp4_q4, w.nvfp4_s1, w.nvfp4_s2, Y, d_sk_part, d_sk_done, M, w.N, w.K, sk, st_batch);
                return;
            }
        }
        v3_nvfp4_tc_m16n8k16_kernel<ADD_RESIDUAL><<<n_row_blks, 128, 0, st>>>(
            X_h, w.nvfp4_q4, w.nvfp4_s1, w.nvfp4_s2, Y, M, w.N, w.K, st_batch);
        return;
    }
    const int blocks = w.N;
    if (M <= 1)      v3_nvfp4_linear_u4_kernel<1,  ADD_RESIDUAL><<<blocks, 64, 0, st>>>(X_h, w.nvfp4_q4, w.nvfp4_s1, w.nvfp4_s2, Y, M, w.N, w.K, st_batch);
    else if (M <= 2) v3_nvfp4_linear_u4_kernel<2,  ADD_RESIDUAL><<<blocks, 64, 0, st>>>(X_h, w.nvfp4_q4, w.nvfp4_s1, w.nvfp4_s2, Y, M, w.N, w.K, st_batch);
    else             v3_nvfp4_linear_u4_kernel<4,  ADD_RESIDUAL><<<blocks, 64, 0, st>>>(X_h, w.nvfp4_q4, w.nvfp4_s1, w.nvfp4_s2, Y, M, w.N, w.K, st_batch);
}

inline void launch_v3_nvfp4_qkv(
    const __half* X_h,
    const LinearView& wq, const LinearView& wk, const LinearView& wv,
    __nv_bfloat16* Y_q, __nv_bfloat16* Y_k, __nv_bfloat16* Y_v,
    int M, bool use_tc, cudaStream_t st,
    const ArStepStateDevice* st_batch = nullptr
) {
    const int N_tot = wq.N + wk.N + wv.N;
    if (use_tc && M >= 4 && (wq.N % 16) == 0 && (wk.N % 16) == 0 && (wv.N % 16) == 0 && (wq.K % 64) == 0) {
        v3_nvfp4_tc_qkv_kernel<<<N_tot / 16, 128, 0, st>>>(
            X_h, wq.nvfp4_q4, wq.nvfp4_s1, wq.nvfp4_s2,
            wk.nvfp4_q4, wk.nvfp4_s1, wk.nvfp4_s2,
            wv.nvfp4_q4, wv.nvfp4_s1, wv.nvfp4_s2,
            Y_q, Y_k, Y_v, M, wq.N, wk.N, wv.N, wq.K, st_batch);
        return;
    }
    if (M <= 1)      v3_nvfp4_qkv_u4_kernel<1><<<N_tot, 64, 0, st>>>(X_h, wq.nvfp4_q4, wq.nvfp4_s1, wq.nvfp4_s2, wk.nvfp4_q4, wk.nvfp4_s1, wk.nvfp4_s2, wv.nvfp4_q4, wv.nvfp4_s1, wv.nvfp4_s2, Y_q, Y_k, Y_v, M, wq.N, wk.N, wv.N, wq.K, st_batch);
    else if (M <= 2) v3_nvfp4_qkv_u4_kernel<2><<<N_tot, 64, 0, st>>>(X_h, wq.nvfp4_q4, wq.nvfp4_s1, wq.nvfp4_s2, wk.nvfp4_q4, wk.nvfp4_s1, wk.nvfp4_s2, wv.nvfp4_q4, wv.nvfp4_s1, wv.nvfp4_s2, Y_q, Y_k, Y_v, M, wq.N, wk.N, wv.N, wq.K, st_batch);
    else             v3_nvfp4_qkv_u4_kernel<4><<<N_tot, 64, 0, st>>>(X_h, wq.nvfp4_q4, wq.nvfp4_s1, wq.nvfp4_s2, wk.nvfp4_q4, wk.nvfp4_s1, wk.nvfp4_s2, wv.nvfp4_q4, wv.nvfp4_s1, wv.nvfp4_s2, Y_q, Y_k, Y_v, M, wq.N, wk.N, wv.N, wq.K, st_batch);
}

template <bool OUT_FP16>
inline void launch_v3_nvfp4_gate_up_swiglu(
    const __half* X_h,
    const LinearView& wg, const LinearView& wu,
    void* Y_void,
    int M, bool use_tc, cudaStream_t st,
    const ArStepStateDevice* st_batch = nullptr
) {
    if (use_tc && M >= 4 && (wg.N % 16) == 0 && (wg.K % 64) == 0) {
        v3_nvfp4_tc_gate_up_swiglu_kernel<OUT_FP16><<<wg.N / 16, 128, 0, st>>>(
            X_h, wg.nvfp4_q4, wg.nvfp4_s1, wg.nvfp4_s2,
            wu.nvfp4_q4, wu.nvfp4_s1, wu.nvfp4_s2,
            Y_void, M, wg.N, wg.K, st_batch);
        return;
    }
    const int blocks = (wg.N + 1) / 2;
    if (M <= 1)      v3_nvfp4_gate_up_swiglu_u4_kernel<1, OUT_FP16><<<blocks, 64, 0, st>>>(X_h, wg.nvfp4_q4, wg.nvfp4_s1, wg.nvfp4_s2, wu.nvfp4_q4, wu.nvfp4_s1, wu.nvfp4_s2, Y_void, M, wg.N, wg.K, st_batch);
    else if (M <= 2) v3_nvfp4_gate_up_swiglu_u4_kernel<2, OUT_FP16><<<blocks, 64, 0, st>>>(X_h, wg.nvfp4_q4, wg.nvfp4_s1, wg.nvfp4_s2, wu.nvfp4_q4, wu.nvfp4_s1, wu.nvfp4_s2, Y_void, M, wg.N, wg.K, st_batch);
    else             v3_nvfp4_gate_up_swiglu_u4_kernel<4, OUT_FP16><<<blocks, 64, 0, st>>>(X_h, wg.nvfp4_q4, wg.nvfp4_s1, wg.nvfp4_s2, wu.nvfp4_q4, wu.nvfp4_s1, wu.nvfp4_s2, Y_void, M, wg.N, wg.K, st_batch);
}

template <bool ADD_RESIDUAL>
inline void launch_v3_bf16_linear(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    int M, int N, int K, cudaStream_t st,
    const ArStepStateDevice* st_oov_guard = nullptr,
    const ArStepStateDevice* st_batch = nullptr
) {
    const int threads = (N <= 512) ? 64 : 128;
    const int nw = threads >> 5;
    const int blocks = (N + nw - 1) / nw;
    if (M <= 1)      v3_bf16_linear_u4_kernel<1,  ADD_RESIDUAL><<<blocks, threads, 0, st>>>(X, W, Y, M, N, K, st_oov_guard, st_batch);
    else if (M <= 2) v3_bf16_linear_u4_kernel<2,  ADD_RESIDUAL><<<blocks, threads, 0, st>>>(X, W, Y, M, N, K, st_oov_guard, st_batch);
    else if (M <= 4) v3_bf16_linear_u4_kernel<4,  ADD_RESIDUAL><<<blocks, threads, 0, st>>>(X, W, Y, M, N, K, st_oov_guard, st_batch);
    else if (M <= 8) v3_bf16_linear_u4_kernel<8,  ADD_RESIDUAL><<<blocks, threads, 0, st>>>(X, W, Y, M, N, K, st_oov_guard, st_batch);
    else             v3_bf16_linear_u4_kernel<16, ADD_RESIDUAL><<<blocks, threads, 0, st>>>(X, W, Y, M, N, K, st_oov_guard, st_batch);
}

inline void launch_v3_linear_general(
    const LinearView& w,
    const __nv_bfloat16* X,
    __nv_bfloat16* dRot,
    __nv_bfloat16* Y,
    int M, bool use_tc, cudaStream_t st,
    bool skip_fp16_convert = false,
    const ArStepStateDevice* st_batch = nullptr
) {
    if (M <= 0) return;
    if (w.fmt == LinearFmt::NVFP4) {
        __half* X_h = reinterpret_cast<__half*>(dRot);
        if (!skip_fp16_convert) {
            const int tot = M * w.K;
            v3_bf16_to_fp16_kernel<<<((tot + 3) / 4 + 255) / 256, 256, 0, st>>>(X, X_h, tot, st_batch);
        }
        launch_v3_nvfp4_linear<false>(X_h, w, Y, M, use_tc, st, nullptr, nullptr, st_batch);
    } else if (w.fmt == LinearFmt::H64_INT6) {
        launch_h64_linear_v3(X, dRot, w.h64, Y, M, st);
    } else {
        launch_v3_bf16_linear<false>(X, w.bf16, Y, M, w.N, w.K, st, nullptr, st_batch);
    }
}

// ============================================================================
// 12) Zero-Sync GPU-Resident Adaptive Tree-16 Kernels (`OPTC_V3_GPU_TREE=1`)
//     Matches CPU `draft_tree_16` + `TreeVerifyPlan::build_from_pool` bit-for-bit!
// ============================================================================
__global__ void v3_gpu_tree_init_kernel(
    const GpuTreeInitParams* __restrict__ p_src,
    GpuTreeInitParams*       __restrict__ p_dev,
    GpuTree16State*          __restrict__ ts,
    ArStepStateDevice*       __restrict__ st
) {
    if (threadIdx.x != 0) return;

    const GpuTreeInitParams p_val = *p_src;
    if (p_dev != nullptr && p_dev != p_src) {
        *p_dev = p_val;
    }
    const GpuTreeInitParams* p = &p_val;

    ts->pool_size     = 1;
    ts->n_kv_used     = 1;
    ts->stopped_depth = 1;
    ts->greedy_pid    = -1;
    ts->frontier_size = 0;
    ts->done          = 0;

    ts->pool_tok[0]         = p->anchor_id;
    ts->pool_parent[0]      = -1;
    ts->pool_depth[0]       = 0;
    ts->pool_cum_logp[0]    = 0.0f;
    ts->pool_kv_slot[0]     = 0;
    ts->pool_anc_kv_mask[0] = 1ULL;
    ts->pool_is_greedy[0]   = 1;

    st->anchor_pos         = p->anchor_pos;
    st->ring_start_swa     = p->ring_start_swa;
    st->ring_start_l4      = p->ring_start_l4;
    st->n_active_ward_cent = p->n_active_ward_cent;
    st->n_tree_kv_prev     = 0;
    st->n_oov              = p->n_oov;
    st->use_ext_h_prev     = p->use_ext_h_prev;
    st->active_b_mode      = 1;
    st->token_ids[0]       = p->anchor_id;
    st->positions[0]       = p->anchor_pos;
    st->parent_kv_slot[0]  = -1;
    st->dst_kv_slot[0]     = 0;
    st->anc_kv_mask[0]     = 0ULL;
}

__global__ void v3_gpu_tree_expand_kernel(
    const GpuTreeInitParams* __restrict__ p,
    GpuTree16State*          __restrict__ ts,
    ArStepStateDevice*       __restrict__ st,
    const int32_t*           __restrict__ top8_tids,
    const float*             __restrict__ top8_logp,
    int depth_done
) {
    __shared__ int32_t sh_next_pids[kMaxFrontier * kTopKOut];
    if (threadIdx.x != 0) return;

    if (depth_done == 0) {
        const int beam_w    = p->beam_w;
        const int k_branch  = p->k_branch;
        const int d1_take   = min(max(beam_w, k_branch), kTopKOut);
        const float p0_top1 = v3_exact_expf(top8_logp[0]);
        int f_sz = 0;
        int32_t greedy_pid = -1;

        for (int r = 0; r < d1_take; ++r) {
            const int32_t tid = top8_tids[r];
            if (tid < 0) break;
            const float lp = fminf(0.0f, top8_logp[r]);
            const int32_t pid = ts->pool_size;
            if (pid >= kMaxGpuTreePool) break;
            ts->pool_size = pid + 1;

            const uint8_t is_g = (r == 0) ? 1 : 0;
            if (is_g) greedy_pid = pid;
            ts->pool_tok[pid]         = tid;
            ts->pool_parent[pid]      = 0;
            ts->pool_depth[pid]       = 1;
            ts->pool_cum_logp[pid]    = lp;
            ts->pool_kv_slot[pid]     = -1;
            ts->pool_anc_kv_mask[pid] = 1ULL;
            ts->pool_is_greedy[pid]   = is_g;

            const bool allow_frontier = (r == 0) || (p->branch_ratio <= 0.0f) ||
                                        (v3_exact_expf(lp) >= p->branch_ratio * p0_top1);
            if (allow_frontier && f_sz < beam_w) {
                ts->frontier_pids[f_sz++] = pid;
            }
        }
        ts->greedy_pid    = greedy_pid;
        ts->frontier_size = f_sz;
        ts->stopped_depth = 1;

        const int next_d = 1;
        bool stop = (next_d >= p->max_depth) || (f_sz == 0);
        if (!stop && p->conf_thresh > 0.0f && next_d >= p->min_k) {
            float max_fp = 0.0f;
            for (int i = 0; i < f_sz; ++i) {
                const float pr = v3_exact_expf(ts->pool_cum_logp[ts->frontier_pids[i]]);
                if (pr > max_fp) max_fp = pr;
            }
            if (max_fp < p->conf_thresh) stop = true;
        }
        if (!stop && ts->n_kv_used + f_sz > kMaxTreeKvSlots) stop = true;

        if (stop) {
            ts->done          = 1;
            st->active_b_mode = -1;
            return;
        }

        st->n_tree_kv_prev = ts->n_kv_used;
        st->use_ext_h_prev = 0;
        st->active_b_mode  = f_sz;
        for (int bi = 0; bi < f_sz; ++bi) {
            const int32_t pid  = ts->frontier_pids[bi];
            const int32_t p_kv = ts->pool_kv_slot[ts->pool_parent[pid]];
            st->token_ids[bi]      = ts->pool_tok[pid];
            st->positions[bi]      = p->anchor_pos + next_d;
            st->parent_kv_slot[bi] = p_kv;
            st->dst_kv_slot[bi]    = ts->n_kv_used + bi;
            st->anc_kv_mask[bi]    = ts->pool_anc_kv_mask[pid];
        }
        return;
    }

    if (ts->done != 0) {
        st->active_b_mode = -1;
        return;
    }

    const int B_f       = ts->frontier_size;
    const int n_kv_used = ts->n_kv_used;
    const int k_branch  = p->k_branch;
    const int beam_w    = p->beam_w;
    int next_cnt        = 0;
    int32_t next_greedy_pid = -1;

    for (int bi = 0; bi < B_f; ++bi) {
        const int32_t pid     = ts->frontier_pids[bi];
        const int32_t kv_slot = n_kv_used + bi;
        ts->pool_kv_slot[pid] = kv_slot;
        const uint64_t anc_with_self = ts->pool_anc_kv_mask[pid] | (1ULL << kv_slot);
        const float parent_lp = ts->pool_cum_logp[pid];
        const int base_top    = bi * kTopKOut;
        const float p_top1    = v3_exact_expf(top8_logp[base_top]);

        for (int r = 0; r < k_branch; ++r) {
            const int32_t tid = top8_tids[base_top + r];
            if (tid < 0) break;
            const float step_lp  = fminf(0.0f, top8_logp[base_top + r]);
            const float child_lp = __fadd_rn(parent_lp, step_lp);
            const int32_t cid    = ts->pool_size;
            if (cid >= kMaxGpuTreePool) break;
            ts->pool_size = cid + 1;

            const uint8_t is_g = (pid == ts->greedy_pid && r == 0) ? 1 : 0;
            if (is_g) next_greedy_pid = cid;

            ts->pool_tok[cid]         = tid;
            ts->pool_parent[cid]      = pid;
            ts->pool_depth[cid]       = depth_done + 1;
            ts->pool_cum_logp[cid]    = child_lp;
            ts->pool_kv_slot[cid]     = -1;
            ts->pool_anc_kv_mask[cid] = anc_with_self;
            ts->pool_is_greedy[cid]   = is_g;

            const bool allow_beam = (r == 0) || (p->branch_ratio <= 0.0f) ||
                                    (v3_exact_expf(step_lp) >= p->branch_ratio * p_top1);
            if (allow_beam && next_cnt < kMaxFrontier * kTopKOut) {
                sh_next_pids[next_cnt++] = cid;
            }
        }
    }

    ts->n_kv_used     = n_kv_used + B_f;
    ts->stopped_depth = depth_done + 1;
    ts->greedy_pid    = next_greedy_pid;

    for (int i = 1; i < next_cnt; ++i) {
        const int32_t key    = sh_next_pids[i];
        const float   key_lp = ts->pool_cum_logp[key];
        const int32_t key_tk = ts->pool_tok[key];
        int j = i - 1;
        while (j >= 0) {
            const int32_t cur    = sh_next_pids[j];
            const float   cur_lp = ts->pool_cum_logp[cur];
            const int32_t cur_tk = ts->pool_tok[cur];
            const bool key_better = (key_lp != cur_lp) ? (key_lp > cur_lp)
                                  : ((key_tk != cur_tk) ? (key_tk < cur_tk) : (key < cur));
            if (!key_better) break;
            sh_next_pids[j + 1] = cur;
            --j;
        }
        sh_next_pids[j + 1] = key;
    }

    int f_sz = min(beam_w, next_cnt);
    for (int i = 0; i < f_sz; ++i) ts->frontier_pids[i] = sh_next_pids[i];
    if (p->preserve_greedy_spine && next_greedy_pid >= 0) {
        bool found = false;
        for (int i = 0; i < f_sz; ++i) {
            if (ts->frontier_pids[i] == next_greedy_pid) { found = true; break; }
        }
        if (!found) {
            if (f_sz > 0) ts->frontier_pids[f_sz - 1] = next_greedy_pid;
            else ts->frontier_pids[f_sz++] = next_greedy_pid;
        }
    }
    ts->frontier_size = f_sz;

    const int next_d = depth_done + 1;
    bool stop = (next_d >= p->max_depth) || (f_sz == 0);
    if (!stop && p->conf_thresh > 0.0f && next_d >= p->min_k) {
        float max_fp = 0.0f;
        for (int i = 0; i < f_sz; ++i) {
            const float pr = v3_exact_expf(ts->pool_cum_logp[ts->frontier_pids[i]]);
            if (pr > max_fp) max_fp = pr;
        }
        if (max_fp < p->conf_thresh) stop = true;
    }
    if (!stop && ts->n_kv_used + f_sz > kMaxTreeKvSlots) stop = true;

    if (stop) {
        ts->done          = 1;
        st->active_b_mode = -1;
        return;
    }

    st->n_tree_kv_prev = ts->n_kv_used;
    st->use_ext_h_prev = 0;
    st->active_b_mode  = f_sz;
    for (int bi = 0; bi < f_sz; ++bi) {
        const int32_t pid  = ts->frontier_pids[bi];
        const int32_t p_kv = ts->pool_kv_slot[ts->pool_parent[pid]];
        st->token_ids[bi]      = ts->pool_tok[pid];
        st->positions[bi]      = p->anchor_pos + next_d;
        st->parent_kv_slot[bi] = p_kv;
        st->dst_kv_slot[bi]    = ts->n_kv_used + bi;
        st->anc_kv_mask[bi]    = ts->pool_anc_kv_mask[pid];
    }
}

__device__ __forceinline__ bool v3_cand_better(
    float la, int32_t da, int32_t ia,
    float lb, int32_t db, int32_t ib
) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    if (la != lb) return la > lb;
    if (da != db) return da < db;
    return ia < ib;
}

__global__ void v3_gpu_tree_finalize_kernel(
    const GpuTreeInitParams* __restrict__ p,
    const GpuTree16State*    __restrict__ ts,
    GpuTreePlanMapped*       __restrict__ out
) {
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    __shared__ uint8_t  sh_in_sel[kMaxGpuTreePool];
    __shared__ int32_t  sh_sel[kTreeVerifyMaxNodes];
    __shared__ int32_t  sh_greedy[kTreeVerifyMaxNodes];
    __shared__ int32_t  sh_parent[kTreeVerifyMaxNodes];
    __shared__ int32_t  sh_depth[kTreeVerifyMaxNodes];
    __shared__ uint32_t sh_anc[kTreeVerifyMaxNodes];
    __shared__ float    sh_rv[4];
    __shared__ int32_t  sh_rd[4];
    __shared__ int32_t  sh_ri[4];
    __shared__ int32_t  sh_useful_w[4];
    __shared__ int32_t  sh_target_nodes;
    __shared__ int32_t  sh_sel_cnt;
    __shared__ int32_t  sh_found;

    const int32_t n_pool = ts->pool_size;
    for (int i = tid; i < n_pool; i += 128) sh_in_sel[i] = 0;

    int32_t local_useful = 0;
    if (p->pack_bucket_4 && p->conf_thresh > 0.0f) {
        const float ct = p->conf_thresh;
        for (int i = 1 + tid; i < n_pool; i += 128) {
            if (ts->pool_is_greedy[i] || v3_exact_expf(ts->pool_cum_logp[i]) >= ct) {
                ++local_useful;
            }
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) local_useful += __shfl_down_sync(0xffffffffu, local_useful, o);
    if (lane == 0) sh_useful_w[warp] = local_useful;
    __syncthreads();

    if (tid == 0) {
        const int32_t max_nodes = p->max_nodes;
        int32_t target_nodes = min(max_nodes, n_pool);
        if (p->pack_bucket_4) {
            int32_t useful = target_nodes;
            if (p->conf_thresh > 0.0f) {
                useful = 1 + sh_useful_w[0] + sh_useful_w[1] + sh_useful_w[2] + sh_useful_w[3];
            }
            const int32_t hi      = max(1, min(max_nodes, kTreeVerifyMaxNodes));
            const int32_t clamped = max(1, min(useful, hi));
            const int32_t rounded = ((clamped + 3) / 4) * 4;
            int32_t bucket;
            if (rounded <= hi) {
                bucket = rounded;
            } else {
                const int32_t floored = (hi / 4) * 4;
                bucket = (floored >= 1) ? floored : hi;
            }
            if (bucket <= n_pool) {
                target_nodes = bucket;
            } else {
                const int32_t fl = (n_pool / 4) * 4;
                target_nodes = (fl >= 4) ? fl : n_pool;
            }
        }
        sh_target_nodes = target_nodes;

        sh_in_sel[0] = 1;
        sh_sel[0]    = 0;
        int32_t sel_cnt = 1;

        if (p->preserve_greedy_spine && sel_cnt < target_nodes) {
            int32_t g_cnt = 0;
            for (int32_t idx = 1; idx < n_pool; ++idx) {
                if (ts->pool_is_greedy[idx] && g_cnt < kTreeVerifyMaxNodes) {
                    sh_greedy[g_cnt++] = idx;
                }
            }
            for (int32_t i = 1; i < g_cnt; ++i) {
                const int32_t key   = sh_greedy[i];
                const int32_t key_d = ts->pool_depth[key];
                int32_t j = i - 1;
                while (j >= 0) {
                    const int32_t cur   = sh_greedy[j];
                    const int32_t cur_d = ts->pool_depth[cur];
                    if (!(key_d < cur_d || (key_d == cur_d && key < cur))) break;
                    sh_greedy[j + 1] = cur;
                    --j;
                }
                sh_greedy[j + 1] = key;
            }
            for (int32_t i = 0; i < g_cnt && sel_cnt < target_nodes; ++i) {
                const int32_t idx = sh_greedy[i];
                if (sh_in_sel[ts->pool_parent[idx]]) {
                    sh_in_sel[idx] = 1;
                    sh_sel[sel_cnt++] = idx;
                }
            }
        }
        sh_sel_cnt = sel_cnt;
    }
    __syncthreads();

    const int32_t target_nodes = sh_target_nodes;
    const int32_t skip_greedy  = p->preserve_greedy_spine;
    while (sh_sel_cnt < target_nodes) {
        float   bl = -FLT_MAX;
        int32_t bd = 0x7fffffff;
        int32_t bi = -1;
        for (int32_t i = 1 + tid; i < n_pool; i += 128) {
            if (sh_in_sel[i]) continue;
            if (skip_greedy && ts->pool_is_greedy[i]) continue;
            if (!sh_in_sel[ts->pool_parent[i]]) continue;
            const float   li = ts->pool_cum_logp[i];
            const int32_t di = ts->pool_depth[i];
            if (v3_cand_better(li, di, i, bl, bd, bi)) {
                bl = li; bd = di; bi = i;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ol = __shfl_down_sync(0xffffffffu, bl, o);
            const int32_t od = __shfl_down_sync(0xffffffffu, bd, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (v3_cand_better(ol, od, oi, bl, bd, bi)) {
                bl = ol; bd = od; bi = oi;
            }
        }
        if (lane == 0) {
            sh_rv[warp] = bl;
            sh_rd[warp] = bd;
            sh_ri[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float   fl = sh_rv[0];
            int32_t fd = sh_rd[0];
            int32_t fi = sh_ri[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (v3_cand_better(sh_rv[w], sh_rd[w], sh_ri[w], fl, fd, fi)) {
                    fl = sh_rv[w]; fd = sh_rd[w]; fi = sh_ri[w];
                }
            }
            if (fi >= 0) {
                sh_in_sel[fi] = 1;
                sh_sel[sh_sel_cnt++] = fi;
                sh_found = 1;
            } else {
                sh_found = 0;
            }
        }
        __syncthreads();
        if (sh_found == 0) break;
    }

    if (tid == 0) {
        const int32_t sel_cnt = sh_sel_cnt;
        for (int32_t i = 1; i < sel_cnt; ++i) {
            const int32_t key    = sh_sel[i];
            const int32_t key_d  = ts->pool_depth[key];
            const float   key_lp = ts->pool_cum_logp[key];
            int32_t j = i - 1;
            while (j >= 0) {
                const int32_t cur    = sh_sel[j];
                const int32_t cur_d  = ts->pool_depth[cur];
                const float   cur_lp = ts->pool_cum_logp[cur];
                const bool key_before = (key_d != cur_d) ? (key_d < cur_d)
                                      : ((key_lp != cur_lp) ? (key_lp > cur_lp) : (key < cur));
                if (!key_before) break;
                sh_sel[j + 1] = cur;
                --j;
            }
            sh_sel[j + 1] = key;
        }

        out->size          = sel_cnt;
        out->stopped_depth = ts->stopped_depth;

        for (int32_t ti = 0; ti < sel_cnt; ++ti) {
            const int32_t pid = sh_sel[ti];
            int32_t par_ti = -1;
            if (ti > 0) {
                const int32_t par_pid = ts->pool_parent[pid];
                for (int32_t j = 0; j < ti; ++j) {
                    if (sh_sel[j] == par_pid) { par_ti = j; break; }
                }
            }
            sh_parent[ti] = par_ti;
            sh_depth[ti]  = (ti == 0) ? 0 : (sh_depth[par_ti] + 1);
            sh_anc[ti]    = (ti == 0) ? 1u
                                      : (sh_anc[par_ti] | (static_cast<uint32_t>(1u) << ti));

            out->token_ids[ti]     = ts->pool_tok[pid];
            out->parent_idx[ti]    = par_ti;
            out->depth[ti]         = sh_depth[ti];
            out->cum_logp[ti]      = ts->pool_cum_logp[pid];
            out->ancestor_mask[ti] = sh_anc[ti];
        }
        for (int32_t ti = sel_cnt; ti < kTreeVerifyMaxNodes; ++ti) {
            out->token_ids[ti]       = 0;
            out->parent_idx[ti]      = 0;
            out->depth[ti]           = 0;
            out->cum_logp[ti]        = 0.0f;
            out->ancestor_mask[ti]   = 0;
            out->gdn_conv_tap[ti][0] = 0; out->gdn_conv_tap[ti][1] = 0; out->gdn_conv_tap[ti][2] = 0;
            out->ple_conv_tap[ti][0] = 0; out->ple_conv_tap[ti][1] = 0; out->ple_conv_tap[ti][2] = 0;
        }
    }
    __syncthreads();

    const int32_t sel_cnt = sh_sel_cnt;
    if (tid < sel_cnt) {
        auto walk_anc = [&](int32_t node, int32_t steps) -> int32_t {
            int32_t cur = node;
            for (int32_t s = 0; s < steps; ++s) {
                const int32_t par = sh_parent[cur];
                if (par < 0) return -(steps - s);
                cur = par;
            }
            return cur;
        };
        out->gdn_conv_tap[tid][0] = walk_anc(tid, 1);
        out->gdn_conv_tap[tid][1] = walk_anc(tid, 2);
        out->gdn_conv_tap[tid][2] = walk_anc(tid, 3);
        out->ple_conv_tap[tid][0] = walk_anc(tid, 3);
        out->ple_conv_tap[tid][1] = walk_anc(tid, 6);
        out->ple_conv_tap[tid][2] = walk_anc(tid, 9);
    }
    __syncthreads();
    if (tid == 0) __threadfence_system();
}

// ============================================================================
// 13) Architecture B: Blackwell sm_120a Ultra-Slim 1L AR + 8K/12K Head Kernels
//     - 32B/lane `LDG.256` (`v4.b64`), L1-cached `LDG.32` `s1` + `cvt.rn.f16x2.e4m3x2`
//     - Fused RMSNorm + Linear (`fuse+fc`, `attn_norm+qkv`, `mlp_norm+gu_swiglu`, `save+norm+wht64+head`)
//     - Fused `qknorm + RoPE + Tree-KV scatter + Linear-Ring 1-Launch Attention` (0 `%`, 0 combine!)
//     - 170-SM saturated 32-row/CTA `8K/12K` H64-INT6 Head (1x `LDG.256` qlo + 1x `LDG.128` qhi / row!)
//     - 1-read SMEM exact Top-8 + LSE + in-kernel `FastChain` step advance (ZERO mid-chain syncs!)
// ============================================================================
static constexpr int kMaxFastChainDepth = 16;

struct FastChainInitParams {
    int32_t  anchor_id;
    int32_t  anchor_pos;
    int32_t  ring_start_swa;
    int32_t  ring_start_l4;
    int32_t  n_active_ward_cent;
    int32_t  n_oov;
    int32_t  use_ext_h_prev;
    int32_t  depth;
    int32_t  min_k;
    float    conf_thresh;
    int32_t  stochastic_top8; // 0 = bit-identical greedy argmax; 1 = stochastic Top-8 sampling
    float    draft_temp;      // > 0.0f (default 1.0f) softmax temperature over Top-8 logits
    uint64_t rng_seed;        // deterministic per-round 64-bit seed (CUDA-Graph capturable)
    uint64_t _pad_u64;
};

struct FastChainDeviceState {
    float   cum_logp;
    int32_t stopped;
    int32_t completed_steps;
    int32_t _pad0;
};

struct FastChainOutputMapped {
    int32_t completed_steps;
    int32_t stochastic_top8;
    int32_t _pad1;
    int32_t _pad2;
    int32_t chosen_tokens[kMaxFastChainDepth];
    int32_t tids[kMaxFastChainDepth][kTopKOut];
    float   logp[kMaxFastChainDepth][kTopKOut];
    float   logits[kMaxFastChainDepth][kTopKOut];
    float   probs[kMaxFastChainDepth][kTopKOut];
    float   cum_logp[kMaxFastChainDepth];
};

namespace archb {

struct alignas(32) u32x8 {
    uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
};

template <bool L2_EVICT>
__device__ __forceinline__ u32x8 ldg256(const void* ptr) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    if constexpr (L2_EVICT) {
        asm volatile(
            "ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
            : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    } else {
        asm volatile(
            "ld.global.nc.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
            : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    }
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

template <bool L2_EVICT>
__device__ __forceinline__ uint4 ldg128(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 r;
    if constexpr (L2_EVICT) {
        const uint64_t pol = kernels::optc_l2_evict_first_policy();
        asm volatile(
            "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
            : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr), "l"(pol));
    } else {
        asm volatile(
            "ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    }
    return r;
#else
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(raw2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(
        kernels::decode_ue4m3(static_cast<uint8_t>(raw2 & 0xFFu)),
        kernels::decode_ue4m3(static_cast<uint8_t>(raw2 >> 8)));
#endif
}

__device__ __forceinline__ u32x8 ld_coh256(const void* ptr) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    r.x0 = static_cast<uint32_t>(q0);       r.x1 = static_cast<uint32_t>(q0 >> 32);
    r.x2 = static_cast<uint32_t>(q1);       r.x3 = static_cast<uint32_t>(q1 >> 32);
    r.x4 = static_cast<uint32_t>(q2);       r.x5 = static_cast<uint32_t>(q2 >> 32);
    r.x6 = static_cast<uint32_t>(q3);       r.x7 = static_cast<uint32_t>(q3 >> 32);
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = p[0];
    const uint4 b = p[1];
    r.x0 = a.x; r.x1 = a.y; r.x2 = a.z; r.x3 = a.w;
    r.x4 = b.x; r.x5 = b.y; r.x6 = b.z; r.x7 = b.w;
#endif
    return r;
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void load_h2x8_smem(const __half* ptr, __half2 (&xh)[8]) {
    const uint4 r0 = *reinterpret_cast<const uint4*>(ptr);
    const uint4 r1 = *reinterpret_cast<const uint4*>(ptr + 8);
    const auto* h0 = reinterpret_cast<const __half2*>(&r0);
    const auto* h1 = reinterpret_cast<const __half2*>(&r1);
    xh[0] = h0[0]; xh[1] = h0[1]; xh[2] = h0[2]; xh[3] = h0[3];
    xh[4] = h1[0]; xh[5] = h1[1]; xh[6] = h1[2]; xh[7] = h1[3];
}

__device__ __forceinline__ void load_h2x8_ldg256(const __half* ptr, __half2 (&xh)[8]) {
    const u32x8 r = ld_coh256(ptr);
    xh[0] = *reinterpret_cast<const __half2*>(&r.x0);
    xh[1] = *reinterpret_cast<const __half2*>(&r.x1);
    xh[2] = *reinterpret_cast<const __half2*>(&r.x2);
    xh[3] = *reinterpret_cast<const __half2*>(&r.x3);
    xh[4] = *reinterpret_cast<const __half2*>(&r.x4);
    xh[5] = *reinterpret_cast<const __half2*>(&r.x5);
    xh[6] = *reinterpret_cast<const __half2*>(&r.x6);
    xh[7] = *reinterpret_cast<const __half2*>(&r.x7);
}

// Accumulate 4 consecutive g16 groups (1 LDG.256 = 64 weights) against padded SMEM sh_x[TILE_B][...]:
// `sh_row_stride` is in __halfs; `base_off` is lane's starting offset in `sh_x[b]` (`chunk * 72`).
template <int TILE_B>
__device__ __forceinline__ void nvfp4_accum_4g16_smem(
    const u32x8& w, uint32_t s4, float s2,
    const __half* sh_x_base, int sh_row_stride, int base_off, int eff_B,
    float (&acc)[TILE_B]
) {
    const float2 sc_lo = decode_ue4m3x2_f2(static_cast<uint16_t>(s4 & 0xFFFFu));
    const float2 sc_hi = decode_ue4m3x2_f2(static_cast<uint16_t>(s4 >> 16));
    const float sc0 = fmaxf(sc_lo.x * s2, 1e-12f);
    const float sc1 = fmaxf(sc_lo.y * s2, 1e-12f);
    const float sc2 = fmaxf(sc_hi.x * s2, 1e-12f);
    const float sc3 = fmaxf(sc_hi.y * s2, 1e-12f);

    __half2 wh[8], xh[8];
    // Group 0
    kernels::decode_e2m1x16_u32pair_to_h2(w.x0, w.x1, wh);
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
        load_h2x8_smem(sh_x_base + b * sh_row_stride + base_off + 0, xh);
        acc[b] = fmaf(kernels::dot8_h2(wh, xh), sc0, acc[b]);
    }
    // Group 1
    kernels::decode_e2m1x16_u32pair_to_h2(w.x2, w.x3, wh);
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
        load_h2x8_smem(sh_x_base + b * sh_row_stride + base_off + 16, xh);
        acc[b] = fmaf(kernels::dot8_h2(wh, xh), sc1, acc[b]);
    }
    // Group 2
    kernels::decode_e2m1x16_u32pair_to_h2(w.x4, w.x5, wh);
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
        load_h2x8_smem(sh_x_base + b * sh_row_stride + base_off + 32, xh);
        acc[b] = fmaf(kernels::dot8_h2(wh, xh), sc2, acc[b]);
    }
    // Group 3
    kernels::decode_e2m1x16_u32pair_to_h2(w.x6, w.x7, wh);
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
        load_h2x8_smem(sh_x_base + b * sh_row_stride + base_off + 48, xh);
        acc[b] = fmaf(kernels::dot8_h2(wh, xh), sc3, acc[b]);
    }
}

// Compute RMSNorm of a 2048-BF16 vector using all 256 threads (8 elems/thread via uint4!) -> padded SMEM (32 * 72 halfs)
__device__ __forceinline__ void rmsnorm_2048_to_padded_smem(
    const __nv_bfloat16* __restrict__ src,
    const float*         __restrict__ nw,
    __half*              __restrict__ dst_padded, // [32 * 72]
    float*               __restrict__ sm_red,     // [8]
    int tid, float eps
) {
    // 256 threads x 8 elems = 2048 elems -> 1 coherent uint4 load per thread!
    const int i0 = tid * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(src + i0);
    const auto* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float fv[8];
    float ss = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f2 = __bfloat1622float2(bf2[p]);
        fv[p * 2 + 0] = f2.x;
        fv[p * 2 + 1] = f2.y;
        ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, ss));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sm_red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm_red[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(v, 2048.0f) + eps));
    }
    __syncthreads();
    const float inv = sm_red[0];

    const int chunk = tid >> 3;         // 0..31 (each chunk = 64 elems = 8 threads)
    const int sub   = (tid & 7) * 8;    // 0, 8, ..., 56
    __half2 out_h2[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const __nv_bfloat16 y0 = __float2bfloat16(fv[p * 2 + 0] * inv * __ldg(nw + i0 + p * 2 + 0));
        const __nv_bfloat16 y1 = __float2bfloat16(fv[p * 2 + 1] * inv * __ldg(nw + i0 + p * 2 + 1));
        out_h2[p] = __floats2half2_rn(__bfloat162float(y0), __bfloat162float(y1));
    }
    *reinterpret_cast<uint4*>(dst_padded + chunk * 72 + sub) = *reinterpret_cast<const uint4*>(out_h2);
}

// (13a) Fused EAGLE-3 Input Norm [h_prev || embed[tok]] + NVFP4 `fc_fusion` (`H=2048, K=4096, N=2048`)
// Grid: 256 CTAs (8 rows/CTA = 2048 rows), Block: 256 threads (8 warps, 1 row/warp). 0B spills!
template <int TILE_B, bool L2_EVICT>
__global__ void __launch_bounds__(256, 4) v3_archb_fuse_fc_ldg256_kernel(
    const __nv_bfloat16*     __restrict__ RingTapCtx,
    const __nv_bfloat16*     __restrict__ TreeHOut,
    const __nv_bfloat16*     __restrict__ ExtHPrev,
    const __nv_bfloat16*     __restrict__ embed_table,
    const float*             __restrict__ fusion_h_norm,
    const float*             __restrict__ fusion_e_norm,
    const uint64_t*          __restrict__ W_q4, // [2048, 256]
    const uint8_t*           __restrict__ W_s1, // [2048, 256]
    const float*             __restrict__ W_s2, // [1]
    const ArStepStateDevice* __restrict__ st,
    __nv_bfloat16*           __restrict__ Y_dX, // [B, 2048]
    int B, int ring_size, float eps
) {
    const int eff_B = v3_eff_batch(st, B);
    if (eff_B <= 0) return;

    constexpr int kHalfRow = 32 * 72; // 2304 halfs (4608 B), 0-way bank conflict on LDS.128!
    constexpr int kFullRow = 64 * 72; // 4608 halfs (9216 B)
    __shared__ __align__(16) __half sh_x[TILE_B * kFullRow];
    __shared__ float sm_red[8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < eff_B) {
            const int p_slot = st->parent_kv_slot[b];
            const __nv_bfloat16* h_src = nullptr;
            if (st->use_ext_h_prev != 0 && ExtHPrev != nullptr) {
                h_src = ExtHPrev + static_cast<size_t>(b) * 2048;
            } else if (p_slot >= 0) {
                h_src = TreeHOut + static_cast<size_t>(p_slot) * 2048;
            } else {
                const int tap_slot = (st->anchor_pos > 0) ? ((st->anchor_pos - 1) % ring_size) : 0;
                h_src = RingTapCtx + static_cast<size_t>(tap_slot) * 2048;
            }
            rmsnorm_2048_to_padded_smem(h_src, fusion_h_norm, sh_x + b * kFullRow, sm_red, tid, eps);
            __syncthreads();
            const __nv_bfloat16* e_src = embed_table + static_cast<size_t>(st->token_ids[b]) * 2048;
            rmsnorm_2048_to_padded_smem(e_src, fusion_e_norm, sh_x + b * kFullRow + kHalfRow, sm_red, tid, eps);
            __syncthreads();
        }
    }

    const int row = blockIdx.x * 8 + warp;
    const size_t off0 = static_cast<size_t>(row) * 256; // K=4096 -> 256 g16
    const float s2 = __ldg(W_s2);
    float acc[TILE_B];
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) acc[b] = 0.0f;

    // 2 LDG.256 iterations cover K=4096 (128 g16/iter = 2048 elems/iter)
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g0 = it * 128 + lane * 4;
        const u32x8 w     = ldg256<L2_EVICT>(W_q4 + off0 + g0);
        const uint32_t s4 = ldg_s1_u32(reinterpret_cast<const uint32_t*>(W_s1 + off0 + g0));
        nvfp4_accum_4g16_smem<TILE_B>(w, s4, s2, sh_x, kFullRow, (it * 32 + lane) * 72, eff_B, acc);
    }

    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < eff_B) {
            float v = acc[b];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) Y_dX[static_cast<size_t>(b) * 2048 + row] = __float2bfloat16(v);
        }
    }
}

// (13b) Fused Attn RMSNorm + QKV NVFP4 GEMV (`H=2048`, 1 single LDG.256/warp, ZERO K-loop!)
// Grid: (N_q + N_k + N_v) / 8 = 320 CTAs, Block: 256 threads (8 warps, 1 row/warp). 0B spills!
template <int TILE_B, bool L2_EVICT>
__global__ void __launch_bounds__(256, 4) v3_archb_norm_qkv_ldg256_kernel(
    const __nv_bfloat16*     __restrict__ X,
    const float*             __restrict__ attn_norm,
    const uint64_t*          __restrict__ q_q4, const uint8_t* __restrict__ q_s1, const float* __restrict__ q_s2,
    const uint64_t*          __restrict__ k_q4, const uint8_t* __restrict__ k_s1, const float* __restrict__ k_s2,
    const uint64_t*          __restrict__ v_q4, const uint8_t* __restrict__ v_s1, const float* __restrict__ v_s2,
    __nv_bfloat16*           __restrict__ Y_q,
    __nv_bfloat16*           __restrict__ Y_k,
    __nv_bfloat16*           __restrict__ Y_v,
    const ArStepStateDevice* __restrict__ st,
    int B, int N_q, int N_k, int N_v, float eps
) {
    const int eff_B = v3_eff_batch(st, B);
    if (eff_B <= 0) return;

    constexpr int kRowS = 32 * 72;
    __shared__ __align__(16) __half sh_x[TILE_B * kRowS];
    __shared__ float sm_red[8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < eff_B) {
            rmsnorm_2048_to_padded_smem(X + static_cast<size_t>(b) * 2048, attn_norm, sh_x + b * kRowS, sm_red, tid, eps);
            __syncthreads();
        }
    }

    const int g_row = blockIdx.x * 8 + warp;
    const int N_tot = N_q + N_k + N_v;
    if (g_row >= N_tot) return;

    const uint64_t* W_q4;
    const uint8_t*  W_s1;
    const float*    W_s2;
    __nv_bfloat16*  Y_out;
    int local_row, N_out;
    if (g_row < N_q) {
        W_q4 = q_q4; W_s1 = q_s1; W_s2 = q_s2; Y_out = Y_q; local_row = g_row; N_out = N_q;
    } else if (g_row < N_q + N_k) {
        W_q4 = k_q4; W_s1 = k_s1; W_s2 = k_s2; Y_out = Y_k; local_row = g_row - N_q; N_out = N_k;
    } else {
        W_q4 = v_q4; W_s1 = v_s1; W_s2 = v_s2; Y_out = Y_v; local_row = g_row - N_q - N_k; N_out = N_v;
    }

    const size_t off0 = static_cast<size_t>(local_row) * 128; // K=2048 -> 128 g16
    const int g0      = lane * 4;
    const u32x8 w     = ldg256<L2_EVICT>(W_q4 + off0 + g0);
    const uint32_t s4 = ldg_s1_u32(reinterpret_cast<const uint32_t*>(W_s1 + off0 + g0));
    const float s2    = __ldg(W_s2);

    float acc[TILE_B];
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) acc[b] = 0.0f;
    nvfp4_accum_4g16_smem<TILE_B>(w, s4, s2, sh_x, kRowS, lane * 72, eff_B, acc);

    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < eff_B) {
            float v = acc[b];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) Y_out[static_cast<size_t>(b) * N_out + local_row] = __float2bfloat16(v);
        }
    }
}

// (13c) Fused QK-RMSNorm + NeoX RoPE + Tree-KV Scatter + 1-Launch Self-Resetting Turnstile Split-8 Attention!
//       128 CTAs (B=1) / 256 CTAs (B=2) saturate RTX 5090's 170 SMs (`64` half-warps per Q head!).
//       Eliminates `qknorm_rope` & `attn_combine` launches, ALL inner-loop `% ring_size`, and uses 16-lane `uint4`!
//       Last arriving split combines `sp = 0..7` in fixed deterministic order via `ld.global.cg.f32` and resets `AttnDone`!
// Grid: dim3(n_q, B, 8), Block: 128 threads (8 half-warps of 16 lanes, HD == 128). 0B spills!
__global__ void __launch_bounds__(128, 8) v3_archb_qknorm_rope_attn_hd128_kernel(
    const __nv_bfloat16*     __restrict__ Q_raw,    // [B, n_q, 128]
    const __nv_bfloat16*     __restrict__ K_raw,    // [B, n_kv, 128]
    const __nv_bfloat16*     __restrict__ V_raw,    // [B, n_kv, 128]
    const float*             __restrict__ q_norm_w,
    const float*             __restrict__ k_norm_w,
    const double*            __restrict__ inv_freq,
    const __nv_bfloat16*     __restrict__ K_ring,   // [ring_size, n_kv, 128]
    const __nv_bfloat16*     __restrict__ V_ring,   // [ring_size, n_kv, 128]
    __nv_bfloat16*           __restrict__ K_tree,   // [kMaxTreeKvSlots, n_kv, 128]
    __nv_bfloat16*           __restrict__ V_tree,   // [kMaxTreeKvSlots, n_kv, 128]
    const __nv_bfloat16*     __restrict__ K_cent,   // optional
    const __nv_bfloat16*     __restrict__ V_cent,   // optional
    const float*             __restrict__ LogCnt,   // optional
    const ArStepStateDevice* __restrict__ st,
    float*                   __restrict__ Pm,       // [B, n_q, 8]
    float*                   __restrict__ Pl,       // [B, n_q, 8]
    float*                   __restrict__ Po,       // [B, n_q, 8, 128]
    uint32_t*                __restrict__ AttnDone, // [B, n_q] (self-resetting turnstile)
    __half*                  __restrict__ Out_h,    // [B, n_q, 128] FP16 (dRot)
    int B, int n_q, int n_kv, int ring_size, int use_ward, float rms_eps
) {
    const int eff_B = v3_eff_batch(st, B);
    const int hq = blockIdx.x;
    const int b  = blockIdx.y;
    const int sp = blockIdx.z; // 0..7
    if (hq >= n_q || b >= eff_B || sp >= 8) return;

    const int tid   = threadIdx.x; // 0..127
    const int warp  = tid >> 5;    // 0..3
    const int lane  = tid & 31;    // 0..31
    const int gqa   = n_q / n_kv;
    const int hkv   = hq / gqa;
    const bool write_tree_kv = (sp == 0) && ((hq - hkv * gqa) == 0);

    const int pos       = st->positions[b];
    const int self_slot = st->dst_kv_slot[b];

    __shared__ float sh_q[128];
    __shared__ float sh_k_self[128];
    __shared__ float sh_v_self[128];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][128]; // 4 KB
    __shared__ int   sh_is_last;

    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;

    // Warp 0 (all splits): Q-RMSNorm + NeoX RoPE
    // Warp 1 (sp == 0 only): K-RMSNorm + NeoX RoPE + write TreeK (iff first head of hkv group)
    // Warp 2 (sp == 0 only): load V_raw -> sh_v_self + write TreeV (iff first head of hkv group)
    if (warp == 0 || (sp == 0 && warp == 1)) {
        const bool is_q = (warp == 0);
        const __nv_bfloat16* src = is_q
            ? (Q_raw + (static_cast<size_t>(b) * n_q  + hq)  * 128)
            : (K_raw + (static_cast<size_t>(b) * n_kv + hkv) * 128);
        const float* nw = is_q ? q_norm_w : k_norm_w;

        const int d4 = lane * 4;
        const uint2 rs = *reinterpret_cast<const uint2*>(src + d4);
        const auto* bs = reinterpret_cast<const __nv_bfloat162*>(&rs);
        const float2 f0 = __bfloat1622float2(bs[0]);
        const float2 f1 = __bfloat1622float2(bs[1]);
        float ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(ss, 128.0f) + rms_eps));

        float* sh_buf = is_q ? sh_q : sh_k_self;
        sh_buf[d4 + 0] = __bfloat162float(__float2bfloat16(f0.x * inv * __ldg(nw + d4 + 0)));
        sh_buf[d4 + 1] = __bfloat162float(__float2bfloat16(f0.y * inv * __ldg(nw + d4 + 1)));
        sh_buf[d4 + 2] = __bfloat162float(__float2bfloat16(f1.x * inv * __ldg(nw + d4 + 2)));
        sh_buf[d4 + 3] = __bfloat162float(__float2bfloat16(f1.y * inv * __ldg(nw + d4 + 3)));
        __syncwarp();

        __nv_bfloat16* k_tree_dst = (!is_q && write_tree_kv)
            ? (K_tree + (static_cast<size_t>(self_slot) * n_kv + hkv) * 128)
            : nullptr;

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int d = lane + p * 32;
            const double angle = static_cast<double>(pos) * __ldg(inv_freq + d);
            const float red = static_cast<float>(angle - rint(angle * kInvTwoPi) * kTwoPi);
            float s, c;
            sincosf(red, &s, &c);
            const float x0 = sh_buf[d];
            const float x1 = sh_buf[d + 64];
            const __nv_bfloat16 r0 = __float2bfloat16(x0 * c - x1 * s);
            const __nv_bfloat16 r1 = __float2bfloat16(x0 * s + x1 * c);
            sh_buf[d]      = __bfloat162float(r0);
            sh_buf[d + 64] = __bfloat162float(r1);
            if (k_tree_dst != nullptr) {
                k_tree_dst[d]      = r0;
                k_tree_dst[d + 64] = r1;
            }
        }
    } else if (sp == 0 && warp == 2) {
        const __nv_bfloat16* v_src = V_raw + (static_cast<size_t>(b) * n_kv + hkv) * 128;
        const int d4 = lane * 4;
        const uint2 rv = *reinterpret_cast<const uint2*>(v_src + d4);
        if (write_tree_kv) {
            __nv_bfloat16* v_dst = V_tree + (static_cast<size_t>(self_slot) * n_kv + hkv) * 128;
            *reinterpret_cast<uint2*>(v_dst + d4) = rv;
        }
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const float2 fv0 = __bfloat1622float2(bv[0]);
        const float2 fv1 = __bfloat1622float2(bv[1]);
        sh_v_self[d4 + 0] = fv0.x; sh_v_self[d4 + 1] = fv0.y;
        sh_v_self[d4 + 2] = fv1.x; sh_v_self[d4 + 3] = fv1.y;
    }
    __syncthreads();

    // 8 half-warps per CTA x 8 splits = 64 half-warps per Q-head!
    const int hw    = tid >> 4; // 0..7
    const int hlane = tid & 15; // 0..15
    const int ghw   = sp * 8 + hw; // 0..63
    const uint32_t hw_mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    const int d0    = hlane * 8;
    const float inv_sqrt_d = 0.08838834764831844f; // 1 / sqrt(128)

    const float q0 = sh_q[d0 + 0], q1 = sh_q[d0 + 1], q2 = sh_q[d0 + 2], q3 = sh_q[d0 + 3];
    const float q4 = sh_q[d0 + 4], q5 = sh_q[d0 + 5], q6 = sh_q[d0 + 6], q7 = sh_q[d0 + 7];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m = -1e30f;
    float l = 0.0f;

    auto attend_kv_u4 = [&](const uint4& rk, const uint4& rv, float bias) {
        const auto* bk = reinterpret_cast<const __nv_bfloat162*>(&rk);
        const float2 fk0 = __bfloat1622float2(bk[0]);
        const float2 fk1 = __bfloat1622float2(bk[1]);
        const float2 fk2 = __bfloat1622float2(bk[2]);
        const float2 fk3 = __bfloat1622float2(bk[3]);
        float dot = fmaf(q0, fk0.x, fmaf(q1, fk0.y, fmaf(q2, fk1.x, fmaf(q3, fk1.y,
                    fmaf(q4, fk2.x, fmaf(q5, fk2.y, fmaf(q6, fk3.x, q7 * fk3.y)))))));
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) dot += __shfl_xor_sync(hw_mask, dot, o, 16);

        const float sc    = fmaf(dot, inv_sqrt_d, bias);
        const float m_new = fmaxf(m, sc);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p     = expf(sc - m_new);
        l = fmaf(l, alpha, p);

        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const float2 fv0 = __bfloat1622float2(bv[0]);
        const float2 fv1 = __bfloat1622float2(bv[1]);
        const float2 fv2 = __bfloat1622float2(bv[2]);
        const float2 fv3 = __bfloat1622float2(bv[3]);
        a0 = fmaf(p, fv0.x, a0 * alpha); a1 = fmaf(p, fv0.y, a1 * alpha);
        a2 = fmaf(p, fv1.x, a2 * alpha); a3 = fmaf(p, fv1.y, a3 * alpha);
        a4 = fmaf(p, fv2.x, a4 * alpha); a5 = fmaf(p, fv2.y, a5 * alpha);
        a6 = fmaf(p, fv3.x, a6 * alpha); a7 = fmaf(p, fv3.y, a7 * alpha);
        m = m_new;
    };

    const int anchor_pos = st->anchor_pos;
    const int n_ward     = use_ward ? st->n_active_ward_cent : 0;
    const int ring_start = use_ward ? st->ring_start_l4 : st->ring_start_swa;
    const int n_ring     = max(0, anchor_pos - ring_start);
    const size_t kv_step = static_cast<size_t>(n_kv) * 128;

    // 1) Optional Ward centroids (stride 64 across all 8 splits!)
    if (n_ward > 0 && K_cent != nullptr) {
        for (int k = ghw; k < n_ward; k += 64) {
            const size_t c_idx = static_cast<size_t>(k) * n_kv + hkv;
            const uint4 rk = __ldg(reinterpret_cast<const uint4*>(K_cent + c_idx * 128 + d0));
            const uint4 rv = __ldg(reinterpret_cast<const uint4*>(V_cent + c_idx * 128 + d0));
            attend_kv_u4(rk, rv, __ldg(LogCnt + c_idx));
        }
    }

    // 2) Rolling-KV Ring: <= 2 linear segments, stride 64 across all 8 splits -> ZERO `% ring_size`!
    if (n_ring > 0) {
        const int s0   = ring_start % ring_size;
        const int seg1 = min(n_ring, ring_size - s0);
        const int seg2 = n_ring - seg1;
        const __nv_bfloat16* kr_base = K_ring + static_cast<size_t>(hkv) * 128 + d0;
        const __nv_bfloat16* vr_base = V_ring + static_cast<size_t>(hkv) * 128 + d0;

        for (int i = ghw; i < seg1; i += 64) {
            const size_t off = static_cast<size_t>(s0 + i) * kv_step;
            attend_kv_u4(__ldg(reinterpret_cast<const uint4*>(kr_base + off)),
                         __ldg(reinterpret_cast<const uint4*>(vr_base + off)), 0.0f);
        }
        for (int i = ghw; i < seg2; i += 64) {
            const size_t off = static_cast<size_t>(i) * kv_step;
            attend_kv_u4(__ldg(reinterpret_cast<const uint4*>(kr_base + off)),
                         __ldg(reinterpret_cast<const uint4*>(vr_base + off)), 0.0f);
        }
    }

    // 3) Split 0 handles Tree ancestors (coherent loads!) + Self token (in SMEM!)
    if (sp == 0) {
        const int n_prev = st->n_tree_kv_prev;
        if (n_prev > 0) {
            const uint64_t valid_mask = (n_prev >= 64) ? ~0ULL : ((1ULL << n_prev) - 1ULL);
            uint64_t anc = st->anc_kv_mask[b] & valid_mask;
            const __nv_bfloat16* kt_base = K_tree + static_cast<size_t>(hkv) * 128 + d0;
            const __nv_bfloat16* vt_base = V_tree + static_cast<size_t>(hkv) * 128 + d0;
            int idx_seen = 0;
            while (anc != 0ULL) {
                const int s = __ffsll(static_cast<long long>(anc)) - 1;
                anc &= (anc - 1ULL);
                if ((idx_seen & 7) == hw) {
                    const size_t off = static_cast<size_t>(s) * kv_step;
                    attend_kv_u4(*reinterpret_cast<const uint4*>(kt_base + off),
                                 *reinterpret_cast<const uint4*>(vt_base + off), 0.0f);
                }
                ++idx_seen;
            }
        }
        if (hw == 0) {
            float dot = fmaf(q0, sh_k_self[d0 + 0], fmaf(q1, sh_k_self[d0 + 1], fmaf(q2, sh_k_self[d0 + 2], fmaf(q3, sh_k_self[d0 + 3],
                        fmaf(q4, sh_k_self[d0 + 4], fmaf(q5, sh_k_self[d0 + 5], fmaf(q6, sh_k_self[d0 + 6], q7 * sh_k_self[d0 + 7])))))));
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) dot += __shfl_xor_sync(hw_mask, dot, o, 16);
            const float sc    = dot * inv_sqrt_d;
            const float m_new = fmaxf(m, sc);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float p     = expf(sc - m_new);
            l = fmaf(l, alpha, p);
            a0 = fmaf(p, sh_v_self[d0 + 0], a0 * alpha); a1 = fmaf(p, sh_v_self[d0 + 1], a1 * alpha);
            a2 = fmaf(p, sh_v_self[d0 + 2], a2 * alpha); a3 = fmaf(p, sh_v_self[d0 + 3], a3 * alpha);
            a4 = fmaf(p, sh_v_self[d0 + 4], a4 * alpha); a5 = fmaf(p, sh_v_self[d0 + 5], a5 * alpha);
            a6 = fmaf(p, sh_v_self[d0 + 6], a6 * alpha); a7 = fmaf(p, sh_v_self[d0 + 7], a7 * alpha);
            m = m_new;
        }
    }

    if (hlane == 0) { sh_m[hw] = m; sh_l[hw] = l; }
    sh_o[hw][d0 + 0] = a0; sh_o[hw][d0 + 1] = a1; sh_o[hw][d0 + 2] = a2; sh_o[hw][d0 + 3] = a3;
    sh_o[hw][d0 + 4] = a4; sh_o[hw][d0 + 5] = a5; sh_o[hw][d0 + 6] = a6; sh_o[hw][d0 + 7] = a7;
    __syncthreads();

    // Intra-CTA 8-half-warp reduction -> write split partial (Pm, Pl, Po)
    const size_t base_s = (static_cast<size_t>(b) * n_q + hq) * 8;
    {
        float m_sp = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sh_l[w] > 0.0f) m_sp = fmaxf(m_sp, sh_m[w]);
        }
        float l_sp = 0.0f;
        float o_sp = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float lw = sh_l[w];
            if (lw > 0.0f) {
                const float sc = expf(sh_m[w] - m_sp);
                l_sp = fmaf(lw, sc, l_sp);
                o_sp = fmaf(sh_o[w][tid], sc, o_sp);
            }
        }
        if (tid == 0) {
            Pm[base_s + sp] = m_sp;
            Pl[base_s + sp] = l_sp;
        }
        Po[(base_s + sp) * 128 + tid] = o_sp;
    }
    __syncthreads();

    // Self-resetting turnstile: last arriving split combines sp=0..7 in fixed deterministic order!
    const int done_idx = b * n_q + hq;
    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&AttnDone[done_idx], 1u);
        sh_is_last = (prev == 7u) ? 1 : 0;
    }
    __syncthreads();

    if (sh_is_last) {
        float pm_v[8], pl_v[8];
        float m_tot = -1e30f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            pm_v[s] = ld_cg_f32(Pm + base_s + s);
            pl_v[s] = ld_cg_f32(Pl + base_s + s);
            if (pl_v[s] > 0.0f) m_tot = fmaxf(m_tot, pm_v[s]);
        }
        float l_tot = 0.0f;
        float acc_d = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (pl_v[s] > 0.0f) {
                const float sc = expf(pm_v[s] - m_tot);
                l_tot = fmaf(pl_v[s], sc, l_tot);
                acc_d = fmaf(ld_cg_f32(Po + (base_s + s) * 128 + tid), sc, acc_d);
            }
        }
        const __nv_bfloat16 bf = __float2bfloat16(acc_d * __fdiv_rn(1.0f, fmaxf(l_tot, 1e-30f)));
        Out_h[(static_cast<size_t>(b) * n_q + hq) * 128 + tid] = __float2half(__bfloat162float(bf));
        __syncthreads();
        if (tid == 0) AttnDone[done_idx] = 0u;
    }
}

// (13d) Zero-SMEM, Zero-Barrier Blackwell `LDG.256` NVFP4 Linear (+ Residual) for `o_proj` (K=2048) & `down_proj` (K=4096/6144)
//       Reads FP16 `X_h` directly from Blackwell's 128 KB L1 cache via 1x `LDG.256` (16 halfs = 8 half2)!
// Grid: N / 4 (512 CTAs for N=2048 -> 3.01 x 170 SMs wave-balanced!), Block: 128 threads (4 warps, 1 row/warp). 0B spills!
template <int TILE_B, bool ADD_RESIDUAL, bool L2_EVICT>
__global__ void __launch_bounds__(128, 8) v3_archb_nvfp4_linear_ldg256_kernel(
    const __half*            __restrict__ X_h,  // [B, K] (K % 2048 == 0, 32B aligned)
    const uint64_t*          __restrict__ W_q4, // [N, K/16]
    const uint8_t*           __restrict__ W_s1, // [N, K/16]
    const float*             __restrict__ W_s2, // [1]
    __nv_bfloat16*           __restrict__ Y,    // [B, N]
    int B, int N, int K,
    const ArStepStateDevice* __restrict__ st_batch = nullptr
) {
    const int eff_B = v3_eff_batch(st_batch, B);
    if (eff_B <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int n_g16   = K >> 4;
    const size_t off0 = static_cast<size_t>(row) * n_g16;
    const float s2    = __ldg(W_s2);

    float acc[TILE_B];
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) acc[b] = 0.0f;

    for (int g0 = lane * 4; g0 < n_g16; g0 += 128) {
        const u32x8 w     = ldg256<L2_EVICT>(W_q4 + off0 + g0);
        const uint32_t s4 = ldg_s1_u32(reinterpret_cast<const uint32_t*>(W_s1 + off0 + g0));
        const float2 sc_lo = decode_ue4m3x2_f2(static_cast<uint16_t>(s4 & 0xFFFFu));
        const float2 sc_hi = decode_ue4m3x2_f2(static_cast<uint16_t>(s4 >> 16));
        const float sc0 = fmaxf(sc_lo.x * s2, 1e-12f);
        const float sc1 = fmaxf(sc_lo.y * s2, 1e-12f);
        const float sc2 = fmaxf(sc_hi.x * s2, 1e-12f);
        const float sc3 = fmaxf(sc_hi.y * s2, 1e-12f);
        const int k0 = g0 * 16;

        __half2 wh[8], xh[8];
        kernels::decode_e2m1x16_u32pair_to_h2(w.x0, w.x1, wh);
        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
            load_h2x8_ldg256(X_h + static_cast<size_t>(b) * K + k0 + 0, xh);
            acc[b] = fmaf(kernels::dot8_h2(wh, xh), sc0, acc[b]);
        }
        kernels::decode_e2m1x16_u32pair_to_h2(w.x2, w.x3, wh);
        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
            load_h2x8_ldg256(X_h + static_cast<size_t>(b) * K + k0 + 16, xh);
            acc[b] = fmaf(kernels::dot8_h2(wh, xh), sc1, acc[b]);
        }
        kernels::decode_e2m1x16_u32pair_to_h2(w.x4, w.x5, wh);
        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
            load_h2x8_ldg256(X_h + static_cast<size_t>(b) * K + k0 + 32, xh);
            acc[b] = fmaf(kernels::dot8_h2(wh, xh), sc2, acc[b]);
        }
        kernels::decode_e2m1x16_u32pair_to_h2(w.x6, w.x7, wh);
        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
            load_h2x8_ldg256(X_h + static_cast<size_t>(b) * K + k0 + 48, xh);
            acc[b] = fmaf(kernels::dot8_h2(wh, xh), sc3, acc[b]);
        }
    }

    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < eff_B) {
            float v = acc[b];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) {
                const size_t off = static_cast<size_t>(b) * N + row;
                if constexpr (ADD_RESIDUAL) {
                    const float pbf = __bfloat162float(__float2bfloat16(v));
                    Y[off] = __float2bfloat16(__bfloat162float(Y[off]) + pbf);
                } else {
                    Y[off] = __float2bfloat16(v);
                }
            }
        }
    }
}

// (13e) Fused MLP RMSNorm + Gate + Up + SwiGLU (`H=2048`, 1 LDG.256 Gate + 1 LDG.256 Up in flight!)
// Grid: inter_size / 8 (512 CTAs for 4096, 768 CTAs for 6144), Block: 256 threads (8 warps, 1 row/warp). 0B spills!
template <int TILE_B, bool L2_EVICT>
__global__ void __launch_bounds__(256, 3) v3_archb_norm_gu_swiglu_ldg256_kernel(
    const __nv_bfloat16*     __restrict__ X,
    const float*             __restrict__ mlp_norm,
    const uint64_t*          __restrict__ Wg_q4, const uint8_t* __restrict__ Wg_s1, const float* __restrict__ Wg_s2,
    const uint64_t*          __restrict__ Wu_q4, const uint8_t* __restrict__ Wu_s1, const float* __restrict__ Wu_s2,
    __half*                  __restrict__ Y_mid_h, // [B, N] FP16
    const ArStepStateDevice* __restrict__ st,
    int B, int N, float eps
) {
    const int eff_B = v3_eff_batch(st, B);
    if (eff_B <= 0) return;

    constexpr int kRowS = 32 * 72;
    __shared__ __align__(16) __half sh_x[TILE_B * kRowS];
    __shared__ float sm_red[8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < eff_B) {
            rmsnorm_2048_to_padded_smem(X + static_cast<size_t>(b) * 2048, mlp_norm, sh_x + b * kRowS, sm_red, tid, eps);
            __syncthreads();
        }
    }

    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const size_t off0 = static_cast<size_t>(row) * 128; // K=2048 -> 128 g16
    const int g0      = lane * 4;
    const u32x8 wg    = ldg256<L2_EVICT>(Wg_q4 + off0 + g0);
    const u32x8 wu    = ldg256<L2_EVICT>(Wu_q4 + off0 + g0);
    const uint32_t sg = ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wg_s1 + off0 + g0));
    const uint32_t su = ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wu_s1 + off0 + g0));
    const float s2g   = __ldg(Wg_s2);
    const float s2u   = __ldg(Wu_s2);

    float ag[TILE_B], au[TILE_B];
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) { ag[b] = 0.0f; au[b] = 0.0f; }

    // Accumulate gate & up reusing the same 8 __half2 decode registers -> 0B spills!
    nvfp4_accum_4g16_smem<TILE_B>(wg, sg, s2g, sh_x, kRowS, lane * 72, eff_B, ag);
    nvfp4_accum_4g16_smem<TILE_B>(wu, su, s2u, sh_x, kRowS, lane * 72, eff_B, au);

    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < eff_B) {
            float vg = ag[b], vu = au[b];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                vg += __shfl_down_sync(0xffffffffu, vg, o);
                vu += __shfl_down_sync(0xffffffffu, vu, o);
            }
            if (lane == 0) {
                const float gv = __bfloat162float(__float2bfloat16(vg));
                const float uv = __bfloat162float(__float2bfloat16(vu));
                const __nv_bfloat16 mid_bf = __float2bfloat16(__fdiv_rn(gv, 1.0f + expf(-gv)) * uv);
                Y_mid_h[static_cast<size_t>(b) * N + row] = __float2half(__bfloat162float(mid_bf));
            }
        }
    }
}

__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint16_t ld_cg_u16(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];\n" : "=h"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint2 ld_cg_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

// L2-coherent RMSNorm of a 2048-BF16 vector (bypasses L1 via ld.global.cg.v4.u32 for persistent megakernels!)
__device__ __forceinline__ void rmsnorm_2048_cg_to_padded_smem(
    const __nv_bfloat16* __restrict__ src,
    const float*         __restrict__ nw,
    __half*              __restrict__ dst_padded, // [32 * 72]
    float*               __restrict__ sm_red,     // [8]
    int tid, float eps
) {
    const int i0 = tid * 8;
    const uint4 raw = ld_cg_u4(src + i0);
    const auto* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float fv[8];
    float ss = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f2 = __bfloat1622float2(bf2[p]);
        fv[p * 2 + 0] = f2.x;
        fv[p * 2 + 1] = f2.y;
        ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, ss));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sm_red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm_red[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(v, 2048.0f) + eps));
    }
    __syncthreads();
    const float inv = sm_red[0];

    const int chunk = tid >> 3;
    const int sub   = (tid & 7) * 8;
    __half2 out_h2[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const __nv_bfloat16 y0 = __float2bfloat16(fv[p * 2 + 0] * inv * __ldg(nw + i0 + p * 2 + 0));
        const __nv_bfloat16 y1 = __float2bfloat16(fv[p * 2 + 1] * inv * __ldg(nw + i0 + p * 2 + 1));
        out_h2[p] = __floats2half2_rn(__bfloat162float(y0), __bfloat162float(y1));
    }
    *reinterpret_cast<uint4*>(dst_padded + chunk * 72 + sub) = *reinterpret_cast<const uint4*>(out_h2);
}

__device__ __forceinline__ void st_cg_u16(void* p, uint16_t v) {
    asm volatile("st.global.cg.u16 [%0], %1;\n" :: "l"(p), "h"(v) : "memory");
}

__device__ __forceinline__ void st_cg_bf16(__nv_bfloat16* p, __nv_bfloat16 v) {
    uint16_t bits;
    memcpy(&bits, &v, sizeof(bits));
    st_cg_u16(p, bits);
}

__device__ __forceinline__ void st_cg_h16(__half* p, __half v) {
    uint16_t bits;
    memcpy(&bits, &v, sizeof(bits));
    st_cg_u16(p, bits);
}

__device__ __forceinline__ void st_cg_f32(float* p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(p), "f"(v) : "memory");
}

// CUDA-Graph-safe sense-reversing PTX 7.0+ `.gpu` release/acquire grid barrier!
// Even # of barriers (6) resets bar[0..1] == {0, 0} for lossless CUDA-Graph replay.
__device__ __forceinline__ void v3_persist_grid_sync(uint32_t* bar, uint32_t& sense, int tid) {
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    __syncthreads();
    sense ^= 1u;
    if (tid == 0) {
        uint32_t prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(&bar[0]) : "memory");
        if (prev + 1u == static_cast<uint32_t>(gridDim.x)) {
            asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(&bar[0]) : "memory");
            asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(&bar[1]), "r"(sense) : "memory");
        } else {
            uint32_t s_val;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(s_val) : "l"(&bar[1]) : "memory");
            } while (s_val != sense);
        }
    }
    __syncthreads();
}

// ============================================================================
// Track B Rank 3 (B1.1): 1-Launch Blackwell Persistent Megakernel for 1L EAGLE-3 AR Block
//   Fuses ALL 6 block stages (`fuse_fc -> norm_qkv -> qknorm_rope_attn -> o_proj ->
//   norm_gu_swiglu -> down_proj`) into ONE co-resident grid launch (<= 170 CTAs x 256T):
//     - Eliminates 5 launches + 5 grid drains per AR step (-30 launches / 6-step AR chain!)
//     - Computes each RMSNorm ONCE per SM instead of 256..768x redundantly
//     - 100% L2-coherent (`ld.global.cg` + `__threadfence()`), 100% CUDA-Graph safe, 0 MiB VRAM!
// ============================================================================
template <int TILE_B, bool L2_EVICT>
__global__ void __launch_bounds__(256, 1) v3_archb_1l_persistent_block_kernel(
    const __nv_bfloat16*     __restrict__ RingTapCtx,
    const __nv_bfloat16*     __restrict__ TreeHOut,
    const __nv_bfloat16*     __restrict__ ExtHPrev,
    const __nv_bfloat16*     __restrict__ embed_table,
    const float*             __restrict__ fusion_h_norm,
    const float*             __restrict__ fusion_e_norm,
    const uint64_t*          __restrict__ fc_q4, const uint8_t* __restrict__ fc_s1, const float* __restrict__ fc_s2,
    const float*             __restrict__ attn_norm,
    const uint64_t*          __restrict__ q_q4,  const uint8_t* __restrict__ q_s1,  const float* __restrict__ q_s2,
    const uint64_t*          __restrict__ k_q4,  const uint8_t* __restrict__ k_s1,  const float* __restrict__ k_s2,
    const uint64_t*          __restrict__ v_q4,  const uint8_t* __restrict__ v_s1,  const float* __restrict__ v_s2,
    const float*             __restrict__ q_norm_w,
    const float*             __restrict__ k_norm_w,
    const double*            __restrict__ inv_freq,
    const __nv_bfloat16*     __restrict__ K_ring,
    const __nv_bfloat16*     __restrict__ V_ring,
    __nv_bfloat16*           __restrict__ K_tree,
    __nv_bfloat16*           __restrict__ V_tree,
    const __nv_bfloat16*     __restrict__ K_cent,
    const __nv_bfloat16*     __restrict__ V_cent,
    const float*             __restrict__ LogCnt,
    const uint64_t*          __restrict__ o_q4,  const uint8_t* __restrict__ o_s1,  const float* __restrict__ o_s2,
    const float*             __restrict__ mlp_norm,
    const uint64_t*          __restrict__ wg_q4, const uint8_t* __restrict__ wg_s1, const float* __restrict__ wg_s2,
    const uint64_t*          __restrict__ wu_q4, const uint8_t* __restrict__ wu_s1, const float* __restrict__ wu_s2,
    const uint64_t*          __restrict__ wd_q4, const uint8_t* __restrict__ wd_s1, const float* __restrict__ wd_s2,
    const ArStepStateDevice* __restrict__ st,
    __nv_bfloat16*           __restrict__ dX,
    __nv_bfloat16*           __restrict__ dQ,
    __nv_bfloat16*           __restrict__ dKStep,
    __nv_bfloat16*           __restrict__ dVStep,
    float*                   __restrict__ Pm,
    float*                   __restrict__ Pl,
    float*                   __restrict__ Po,
    uint32_t*                __restrict__ AttnDone,
    __half*                  __restrict__ dRot_h,
    __half*                  __restrict__ dMid_h,
    uint32_t*                __restrict__ PersistBar,
    int B, int n_q, int n_kv, int inter_size, int ring_size, int use_ward, float eps
) {
    const int eff_B = v3_eff_batch(st, B);
    if (eff_B <= 0) return;

    constexpr int kHalfRow = 32 * 72; // 2304 halfs (4608 B)
    constexpr int kFullRow = 64 * 72; // 4608 halfs (9216 B)

    union PersistSmem {
        __half x[TILE_B * kFullRow];
        struct {
            float q[128];
            float k_self[128];
            float v_self[128];
            float m[8];
            float l[8];
            float o[8][128];
            int   is_last;
        } attn;
    };
    __shared__ __align__(16) PersistSmem sm;
    __shared__ float sm_red[8];

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    uint32_t bar_sense = 0u;

    // ------------------------------------------------------------------------
    // PHASE 1: Fused EAGLE-3 Input Norm [h_prev || embed[tok]] + NVFP4 fc_fusion
    // ------------------------------------------------------------------------
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < eff_B) {
            const int p_slot = st->parent_kv_slot[b];
            const __nv_bfloat16* h_src = nullptr;
            if (st->use_ext_h_prev != 0 && ExtHPrev != nullptr) {
                h_src = ExtHPrev + static_cast<size_t>(b) * 2048;
            } else if (p_slot >= 0) {
                h_src = TreeHOut + static_cast<size_t>(p_slot) * 2048;
            } else {
                const int tap_slot = (st->anchor_pos > 0) ? ((st->anchor_pos - 1) % ring_size) : 0;
                h_src = RingTapCtx + static_cast<size_t>(tap_slot) * 2048;
            }
            rmsnorm_2048_cg_to_padded_smem(h_src, fusion_h_norm, sm.x + b * kFullRow, sm_red, tid, eps);
            __syncthreads();
            const __nv_bfloat16* e_src = embed_table + static_cast<size_t>(st->token_ids[b]) * 2048;
            rmsnorm_2048_to_padded_smem(e_src, fusion_e_norm, sm.x + b * kFullRow + kHalfRow, sm_red, tid, eps);
            __syncthreads();
        }
    }
    const float fc_s2_v = __ldg(fc_s2);
    for (int tile = blockIdx.x; tile < 256; tile += gridDim.x) {
        const int row = tile * 8 + warp;
        const size_t off0 = static_cast<size_t>(row) * 256;
        float acc[TILE_B];
        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) acc[b] = 0.0f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int g0 = it * 128 + lane * 4;
            const u32x8 w     = ldg256<L2_EVICT>(fc_q4 + off0 + g0);
            const uint32_t s4 = ldg_s1_u32(reinterpret_cast<const uint32_t*>(fc_s1 + off0 + g0));
            nvfp4_accum_4g16_smem<TILE_B>(w, s4, fc_s2_v, sm.x, kFullRow, (it * 32 + lane) * 72, eff_B, acc);
        }
        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) {
            if (b < eff_B) {
                float v = acc[b];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) st_cg_bf16(dX + static_cast<size_t>(b) * 2048 + row, __float2bfloat16(v));
            }
        }
    }
    v3_persist_grid_sync(PersistBar, bar_sense, tid); // Barrier 1 (sense=1)

    // ------------------------------------------------------------------------
    // PHASE 2: Fused Attn RMSNorm + QKV NVFP4 GEMV (H=2048)
    // ------------------------------------------------------------------------
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < eff_B) {
            rmsnorm_2048_cg_to_padded_smem(dX + static_cast<size_t>(b) * 2048, attn_norm, sm.x + b * kHalfRow, sm_red, tid, eps);
            __syncthreads();
        }
    }
    const int N_q   = n_q * 128;
    const int N_kv  = n_kv * 128;
    const int N_tot = N_q + 2 * N_kv;
    const int n_qkv_tiles = (N_tot + 7) >> 3;
    const float q_s2_v = __ldg(q_s2);
    const float k_s2_v = __ldg(k_s2);
    const float v_s2_v = __ldg(v_s2);
    for (int tile = blockIdx.x; tile < n_qkv_tiles; tile += gridDim.x) {
        const int g_row = tile * 8 + warp;
        if (g_row < N_tot) {
            const uint64_t* W_q4;
            const uint8_t*  W_s1;
            float s2;
            __nv_bfloat16* Y_out;
            int local_row, N_out;
            if (g_row < N_q) {
                W_q4 = q_q4; W_s1 = q_s1; s2 = q_s2_v; Y_out = dQ; local_row = g_row; N_out = N_q;
            } else if (g_row < N_q + N_kv) {
                W_q4 = k_q4; W_s1 = k_s1; s2 = k_s2_v; Y_out = dKStep; local_row = g_row - N_q; N_out = N_kv;
            } else {
                W_q4 = v_q4; W_s1 = v_s1; s2 = v_s2_v; Y_out = dVStep; local_row = g_row - N_q - N_kv; N_out = N_kv;
            }
            const size_t off0 = static_cast<size_t>(local_row) * 128;
            const int g0      = lane * 4;
            const u32x8 w     = ldg256<L2_EVICT>(W_q4 + off0 + g0);
            const uint32_t s4 = ldg_s1_u32(reinterpret_cast<const uint32_t*>(W_s1 + off0 + g0));
            float acc[TILE_B];
            #pragma unroll
            for (int b = 0; b < TILE_B; ++b) acc[b] = 0.0f;
            nvfp4_accum_4g16_smem<TILE_B>(w, s4, s2, sm.x, kHalfRow, lane * 72, eff_B, acc);
            #pragma unroll
            for (int b = 0; b < TILE_B; ++b) {
                if (b < eff_B) {
                    float v = acc[b];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                    if (lane == 0) st_cg_bf16(Y_out + static_cast<size_t>(b) * N_out + local_row, __float2bfloat16(v));
                }
            }
        }
    }
    v3_persist_grid_sync(PersistBar, bar_sense, tid); // Barrier 2 (sense=0)

    // ------------------------------------------------------------------------
    // PHASE 3: Fused QK-RMSNorm + NeoX RoPE + Tree-KV Scatter + Split-8 Turnstile Attn
    // ------------------------------------------------------------------------
    {
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        const int gqa = n_q / n_kv;
        const int n_attn_tiles = n_q * eff_B * 8;
        const int anchor_pos = st->anchor_pos;
        const int n_ward     = use_ward ? st->n_active_ward_cent : 0;
        const int ring_start = use_ward ? st->ring_start_l4 : st->ring_start_swa;
        const int n_ring     = max(0, anchor_pos - ring_start);
        const size_t kv_step = static_cast<size_t>(n_kv) * 128;
        const float inv_sqrt_d = 0.08838834764831844f;

        for (int vtile = blockIdx.x; vtile < n_attn_tiles; vtile += gridDim.x) {
            const int hq  = vtile % n_q;
            const int rem = vtile / n_q;
            const int b   = rem % eff_B;
            const int sp  = rem / eff_B; // 0..7
            const int hkv = hq / gqa;
            const bool write_tree_kv = (sp == 0) && ((hq - hkv * gqa) == 0);
            const int pos       = st->positions[b];
            const int self_slot = st->dst_kv_slot[b];

            if (tid < 128) {
                if (warp == 0 || (sp == 0 && warp == 1)) {
                    const bool is_q = (warp == 0);
                    const __nv_bfloat16* src = is_q
                        ? (dQ     + (static_cast<size_t>(b) * n_q  + hq)  * 128)
                        : (dKStep + (static_cast<size_t>(b) * n_kv + hkv) * 128);
                    const float* nw = is_q ? q_norm_w : k_norm_w;
                    const int d4 = lane * 4;
                    const uint2 rs = ld_cg_u2(src + d4);
                    const auto* bs = reinterpret_cast<const __nv_bfloat162*>(&rs);
                    const float2 f0 = __bfloat1622float2(bs[0]);
                    const float2 f1 = __bfloat1622float2(bs[1]);
                    float ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)));
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(ss, 128.0f) + eps));
                    float* sh_buf = is_q ? sm.attn.q : sm.attn.k_self;
                    sh_buf[d4 + 0] = __bfloat162float(__float2bfloat16(f0.x * inv * __ldg(nw + d4 + 0)));
                    sh_buf[d4 + 1] = __bfloat162float(__float2bfloat16(f0.y * inv * __ldg(nw + d4 + 1)));
                    sh_buf[d4 + 2] = __bfloat162float(__float2bfloat16(f1.x * inv * __ldg(nw + d4 + 2)));
                    sh_buf[d4 + 3] = __bfloat162float(__float2bfloat16(f1.y * inv * __ldg(nw + d4 + 3)));
                    __syncwarp();
                    __nv_bfloat16* k_tree_dst = (!is_q && write_tree_kv)
                        ? (K_tree + (static_cast<size_t>(self_slot) * n_kv + hkv) * 128)
                        : nullptr;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int d = lane + p * 32;
                        const double angle = static_cast<double>(pos) * __ldg(inv_freq + d);
                        const float red = static_cast<float>(angle - rint(angle * kInvTwoPi) * kTwoPi);
                        float s, c;
                        sincosf(red, &s, &c);
                        const float x0 = sh_buf[d];
                        const float x1 = sh_buf[d + 64];
                        const __nv_bfloat16 r0 = __float2bfloat16(x0 * c - x1 * s);
                        const __nv_bfloat16 r1 = __float2bfloat16(x0 * s + x1 * c);
                        sh_buf[d]      = __bfloat162float(r0);
                        sh_buf[d + 64] = __bfloat162float(r1);
                        if (k_tree_dst != nullptr) {
                            k_tree_dst[d]      = r0;
                            k_tree_dst[d + 64] = r1;
                        }
                    }
                } else if (sp == 0 && warp == 2) {
                    const __nv_bfloat16* v_src = dVStep + (static_cast<size_t>(b) * n_kv + hkv) * 128;
                    const int d4 = lane * 4;
                    const uint2 rv = ld_cg_u2(v_src + d4);
                    if (write_tree_kv) {
                        __nv_bfloat16* v_dst = V_tree + (static_cast<size_t>(self_slot) * n_kv + hkv) * 128;
                        *reinterpret_cast<uint2*>(v_dst + d4) = rv;
                    }
                    const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&rv);
                    const float2 fv0 = __bfloat1622float2(bv[0]);
                    const float2 fv1 = __bfloat1622float2(bv[1]);
                    sm.attn.v_self[d4 + 0] = fv0.x; sm.attn.v_self[d4 + 1] = fv0.y;
                    sm.attn.v_self[d4 + 2] = fv1.x; sm.attn.v_self[d4 + 3] = fv1.y;
                }
            }
            __syncthreads();

            if (tid < 128) {
                const int hw    = tid >> 4;
                const int hlane = tid & 15;
                const int ghw   = sp * 8 + hw;
                const uint32_t hw_mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
                const int d0    = hlane * 8;

                const float q0 = sm.attn.q[d0 + 0], q1 = sm.attn.q[d0 + 1], q2 = sm.attn.q[d0 + 2], q3 = sm.attn.q[d0 + 3];
                const float q4 = sm.attn.q[d0 + 4], q5 = sm.attn.q[d0 + 5], q6 = sm.attn.q[d0 + 6], q7 = sm.attn.q[d0 + 7];
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                float m = -1e30f;
                float l = 0.0f;

                auto attend_kv_u4 = [&](const uint4& rk, const uint4& rv, float bias) {
                    const auto* bk = reinterpret_cast<const __nv_bfloat162*>(&rk);
                    const float2 fk0 = __bfloat1622float2(bk[0]);
                    const float2 fk1 = __bfloat1622float2(bk[1]);
                    const float2 fk2 = __bfloat1622float2(bk[2]);
                    const float2 fk3 = __bfloat1622float2(bk[3]);
                    float dot = fmaf(q0, fk0.x, fmaf(q1, fk0.y, fmaf(q2, fk1.x, fmaf(q3, fk1.y,
                                fmaf(q4, fk2.x, fmaf(q5, fk2.y, fmaf(q6, fk3.x, q7 * fk3.y)))))));
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) dot += __shfl_xor_sync(hw_mask, dot, o, 16);
                    const float sc    = fmaf(dot, inv_sqrt_d, bias);
                    const float m_new = fmaxf(m, sc);
                    const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    const float p     = expf(sc - m_new);
                    l = fmaf(l, alpha, p);
                    const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&rv);
                    const float2 fv0 = __bfloat1622float2(bv[0]);
                    const float2 fv1 = __bfloat1622float2(bv[1]);
                    const float2 fv2 = __bfloat1622float2(bv[2]);
                    const float2 fv3 = __bfloat1622float2(bv[3]);
                    a0 = fmaf(p, fv0.x, a0 * alpha); a1 = fmaf(p, fv0.y, a1 * alpha);
                    a2 = fmaf(p, fv1.x, a2 * alpha); a3 = fmaf(p, fv1.y, a3 * alpha);
                    a4 = fmaf(p, fv2.x, a4 * alpha); a5 = fmaf(p, fv2.y, a5 * alpha);
                    a6 = fmaf(p, fv3.x, a6 * alpha); a7 = fmaf(p, fv3.y, a7 * alpha);
                    m = m_new;
                };

                if (n_ward > 0 && K_cent != nullptr) {
                    for (int k = ghw; k < n_ward; k += 64) {
                        const size_t c_idx = static_cast<size_t>(k) * n_kv + hkv;
                        attend_kv_u4(__ldg(reinterpret_cast<const uint4*>(K_cent + c_idx * 128 + d0)),
                                     __ldg(reinterpret_cast<const uint4*>(V_cent + c_idx * 128 + d0)),
                                     __ldg(LogCnt + c_idx));
                    }
                }
                if (n_ring > 0) {
                    const int s0   = ring_start % ring_size;
                    const int seg1 = min(n_ring, ring_size - s0);
                    const int seg2 = n_ring - seg1;
                    const __nv_bfloat16* kr_base = K_ring + static_cast<size_t>(hkv) * 128 + d0;
                    const __nv_bfloat16* vr_base = V_ring + static_cast<size_t>(hkv) * 128 + d0;
                    for (int i = ghw; i < seg1; i += 64) {
                        const size_t off = static_cast<size_t>(s0 + i) * kv_step;
                        attend_kv_u4(__ldg(reinterpret_cast<const uint4*>(kr_base + off)),
                                     __ldg(reinterpret_cast<const uint4*>(vr_base + off)), 0.0f);
                    }
                    for (int i = ghw; i < seg2; i += 64) {
                        const size_t off = static_cast<size_t>(i) * kv_step;
                        attend_kv_u4(__ldg(reinterpret_cast<const uint4*>(kr_base + off)),
                                     __ldg(reinterpret_cast<const uint4*>(vr_base + off)), 0.0f);
                    }
                }
                if (sp == 0) {
                    const int n_prev = st->n_tree_kv_prev;
                    if (n_prev > 0) {
                        const uint64_t valid_mask = (n_prev >= 64) ? ~0ULL : ((1ULL << n_prev) - 1ULL);
                        uint64_t anc = st->anc_kv_mask[b] & valid_mask;
                        const __nv_bfloat16* kt_base = K_tree + static_cast<size_t>(hkv) * 128 + d0;
                        const __nv_bfloat16* vt_base = V_tree + static_cast<size_t>(hkv) * 128 + d0;
                        int idx_seen = 0;
                        while (anc != 0ULL) {
                            const int s = __ffsll(static_cast<long long>(anc)) - 1;
                            anc &= (anc - 1ULL);
                            if ((idx_seen & 7) == hw) {
                                const size_t off = static_cast<size_t>(s) * kv_step;
                                attend_kv_u4(ld_cg_u4(kt_base + off), ld_cg_u4(vt_base + off), 0.0f);
                            }
                            ++idx_seen;
                        }
                    }
                    if (hw == 0) {
                        float dot = fmaf(q0, sm.attn.k_self[d0 + 0], fmaf(q1, sm.attn.k_self[d0 + 1], fmaf(q2, sm.attn.k_self[d0 + 2], fmaf(q3, sm.attn.k_self[d0 + 3],
                                    fmaf(q4, sm.attn.k_self[d0 + 4], fmaf(q5, sm.attn.k_self[d0 + 5], fmaf(q6, sm.attn.k_self[d0 + 6], q7 * sm.attn.k_self[d0 + 7])))))));
                        #pragma unroll
                        for (int o = 8; o > 0; o >>= 1) dot += __shfl_xor_sync(hw_mask, dot, o, 16);
                        const float sc    = dot * inv_sqrt_d;
                        const float m_new = fmaxf(m, sc);
                        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                        const float p     = expf(sc - m_new);
                        l = fmaf(l, alpha, p);
                        a0 = fmaf(p, sm.attn.v_self[d0 + 0], a0 * alpha); a1 = fmaf(p, sm.attn.v_self[d0 + 1], a1 * alpha);
                        a2 = fmaf(p, sm.attn.v_self[d0 + 2], a2 * alpha); a3 = fmaf(p, sm.attn.v_self[d0 + 3], a3 * alpha);
                        a4 = fmaf(p, sm.attn.v_self[d0 + 4], a4 * alpha); a5 = fmaf(p, sm.attn.v_self[d0 + 5], a5 * alpha);
                        a6 = fmaf(p, sm.attn.v_self[d0 + 6], a6 * alpha); a7 = fmaf(p, sm.attn.v_self[d0 + 7], a7 * alpha);
                        m = m_new;
                    }
                }
                if (hlane == 0) { sm.attn.m[hw] = m; sm.attn.l[hw] = l; }
                sm.attn.o[hw][d0 + 0] = a0; sm.attn.o[hw][d0 + 1] = a1; sm.attn.o[hw][d0 + 2] = a2; sm.attn.o[hw][d0 + 3] = a3;
                sm.attn.o[hw][d0 + 4] = a4; sm.attn.o[hw][d0 + 5] = a5; sm.attn.o[hw][d0 + 6] = a6; sm.attn.o[hw][d0 + 7] = a7;
            }
            __syncthreads();

            const size_t base_s = (static_cast<size_t>(b) * n_q + hq) * 8;
            if (tid < 128) {
                float m_sp = -1e30f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) if (sm.attn.l[w] > 0.0f) m_sp = fmaxf(m_sp, sm.attn.m[w]);
                float l_sp = 0.0f, o_sp = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const float lw = sm.attn.l[w];
                    if (lw > 0.0f) {
                        const float sc = expf(sm.attn.m[w] - m_sp);
                        l_sp = fmaf(lw, sc, l_sp);
                        o_sp = fmaf(sm.attn.o[w][tid], sc, o_sp);
                    }
                }
                if (tid == 0) { st_cg_f32(Pm + base_s + sp, m_sp); st_cg_f32(Pl + base_s + sp, l_sp); }
                st_cg_f32(Po + (base_s + sp) * 128 + tid, o_sp);
                asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
            }
            __syncthreads();

            const int done_idx = b * n_q + hq;
            if (tid == 0) {
                uint32_t prev;
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(&AttnDone[done_idx]) : "memory");
                sm.attn.is_last = (prev == 7u) ? 1 : 0;
            }
            __syncthreads();

            if (sm.attn.is_last && tid < 128) {
                float pm_v[8], pl_v[8];
                float m_tot = -1e30f;
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    pm_v[s] = ld_cg_f32(Pm + base_s + s);
                    pl_v[s] = ld_cg_f32(Pl + base_s + s);
                    if (pl_v[s] > 0.0f) m_tot = fmaxf(m_tot, pm_v[s]);
                }
                float l_tot = 0.0f, acc_d = 0.0f;
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    if (pl_v[s] > 0.0f) {
                        const float sc = expf(pm_v[s] - m_tot);
                        l_tot = fmaf(pl_v[s], sc, l_tot);
                        acc_d = fmaf(ld_cg_f32(Po + (base_s + s) * 128 + tid), sc, acc_d);
                    }
                }
                const __nv_bfloat16 bf = __float2bfloat16(acc_d * __fdiv_rn(1.0f, fmaxf(l_tot, 1e-30f)));
                st_cg_h16(dRot_h + (static_cast<size_t>(b) * n_q + hq) * 128 + tid, __float2half(__bfloat162float(bf)));
            }
            __syncthreads();
            if (sm.attn.is_last && tid == 0) atomicExch(&AttnDone[done_idx], 0u);
            __syncthreads();
        }
    }
    v3_persist_grid_sync(PersistBar, bar_sense, tid); // Barrier 3 (sense=1)

    // ------------------------------------------------------------------------
    // PHASE 4: L2-coherent NVFP4 o_proj + residual (K=2048, N=2048 -> 256 tiles x 8 rows)
    // ------------------------------------------------------------------------
    {
        const float o_s2_v = __ldg(o_s2);
        for (int tile = blockIdx.x; tile < 256; tile += gridDim.x) {
            const int row = tile * 8 + warp;
            const size_t off0 = static_cast<size_t>(row) * 128;
            const int g0 = lane * 4;
            const u32x8 w     = ldg256<L2_EVICT>(o_q4 + off0 + g0);
            const uint32_t s4 = ldg_s1_u32(reinterpret_cast<const uint32_t*>(o_s1 + off0 + g0));
            const float2 sc_lo = decode_ue4m3x2_f2(static_cast<uint16_t>(s4 & 0xFFFFu));
            const float2 sc_hi = decode_ue4m3x2_f2(static_cast<uint16_t>(s4 >> 16));
            const float sc[4] = {
                fmaxf(sc_lo.x * o_s2_v, 1e-12f), fmaxf(sc_lo.y * o_s2_v, 1e-12f),
                fmaxf(sc_hi.x * o_s2_v, 1e-12f), fmaxf(sc_hi.y * o_s2_v, 1e-12f)
            };
            const uint32_t wp[4][2] = {{w.x0, w.x1}, {w.x2, w.x3}, {w.x4, w.x5}, {w.x6, w.x7}};
            float acc[TILE_B];
            #pragma unroll
            for (int b = 0; b < TILE_B; ++b) acc[b] = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                __half2 wh[8], xh[8];
                kernels::decode_e2m1x16_u32pair_to_h2(wp[q][0], wp[q][1], wh);
                const int k0 = g0 * 16 + q * 16;
                #pragma unroll
                for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
                    const uint4 a0 = ld_cg_u4(dRot_h + static_cast<size_t>(b) * 2048 + k0);
                    const uint4 a1 = ld_cg_u4(dRot_h + static_cast<size_t>(b) * 2048 + k0 + 8);
                    *reinterpret_cast<uint4*>(&xh[0]) = a0;
                    *reinterpret_cast<uint4*>(&xh[4]) = a1;
                    acc[b] = fmaf(kernels::dot8_h2(wh, xh), sc[q], acc[b]);
                }
            }
            #pragma unroll
            for (int b = 0; b < TILE_B; ++b) {
                if (b < eff_B) {
                    float v = acc[b];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                    if (lane == 0) {
                        const size_t off = static_cast<size_t>(b) * 2048 + row;
                        const uint16_t old_bits = ld_cg_u16(reinterpret_cast<const uint16_t*>(dX + off));
                        __nv_bfloat16 old_bf;
                        memcpy(&old_bf, &old_bits, sizeof(old_bf));
                        const float pbf = __bfloat162float(__float2bfloat16(v));
                        st_cg_bf16(dX + off, __float2bfloat16(__bfloat162float(old_bf) + pbf));
                    }
                }
            }
        }
    }
    v3_persist_grid_sync(PersistBar, bar_sense, tid); // Barrier 4 (sense=0)

    // ------------------------------------------------------------------------
    // PHASE 5: Fused MLP RMSNorm + Gate + Up + SwiGLU (H=2048)
    // ------------------------------------------------------------------------
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < eff_B) {
            rmsnorm_2048_cg_to_padded_smem(dX + static_cast<size_t>(b) * 2048, mlp_norm, sm.x + b * kHalfRow, sm_red, tid, eps);
            __syncthreads();
        }
    }
    {
        const int n_gu_tiles = inter_size >> 3;
        const float s2g = __ldg(wg_s2);
        const float s2u = __ldg(wu_s2);
        for (int tile = blockIdx.x; tile < n_gu_tiles; tile += gridDim.x) {
            const int row = tile * 8 + warp;
            const size_t off0 = static_cast<size_t>(row) * 128;
            const int g0 = lane * 4;
            const u32x8 wg    = ldg256<L2_EVICT>(wg_q4 + off0 + g0);
            const u32x8 wu    = ldg256<L2_EVICT>(wu_q4 + off0 + g0);
            const uint32_t sg = ldg_s1_u32(reinterpret_cast<const uint32_t*>(wg_s1 + off0 + g0));
            const uint32_t su = ldg_s1_u32(reinterpret_cast<const uint32_t*>(wu_s1 + off0 + g0));
            float ag[TILE_B], au[TILE_B];
            #pragma unroll
            for (int b = 0; b < TILE_B; ++b) { ag[b] = 0.0f; au[b] = 0.0f; }
            nvfp4_accum_4g16_smem<TILE_B>(wg, sg, s2g, sm.x, kHalfRow, lane * 72, eff_B, ag);
            nvfp4_accum_4g16_smem<TILE_B>(wu, su, s2u, sm.x, kHalfRow, lane * 72, eff_B, au);
            #pragma unroll
            for (int b = 0; b < TILE_B; ++b) {
                if (b < eff_B) {
                    float vg = ag[b], vu = au[b];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        vg += __shfl_down_sync(0xffffffffu, vg, o);
                        vu += __shfl_down_sync(0xffffffffu, vu, o);
                    }
                    if (lane == 0) {
                        const float gv = __bfloat162float(__float2bfloat16(vg));
                        const float uv = __bfloat162float(__float2bfloat16(vu));
                        const __nv_bfloat16 mid_bf = __float2bfloat16(__fdiv_rn(gv, 1.0f + expf(-gv)) * uv);
                        st_cg_h16(dMid_h + static_cast<size_t>(b) * inter_size + row, __float2half(__bfloat162float(mid_bf)));
                    }
                }
            }
        }
    }
    v3_persist_grid_sync(PersistBar, bar_sense, tid); // Barrier 5 (sense=1)

    // ------------------------------------------------------------------------
    // PHASE 6: L2-coherent NVFP4 down_proj + residual (K=inter_size, N=2048 -> 256 tiles x 8 rows)
    // ------------------------------------------------------------------------
    {
        const int n_g16 = inter_size >> 4;
        const float wd_s2_v = __ldg(wd_s2);
        for (int tile = blockIdx.x; tile < 256; tile += gridDim.x) {
            const int row = tile * 8 + warp;
            const size_t off0 = static_cast<size_t>(row) * n_g16;
            float acc[TILE_B];
            #pragma unroll
            for (int b = 0; b < TILE_B; ++b) acc[b] = 0.0f;
            for (int g0 = lane * 4; g0 < n_g16; g0 += 128) {
                const u32x8 w     = ldg256<L2_EVICT>(wd_q4 + off0 + g0);
                const uint32_t s4 = ldg_s1_u32(reinterpret_cast<const uint32_t*>(wd_s1 + off0 + g0));
                const float2 sc_lo = decode_ue4m3x2_f2(static_cast<uint16_t>(s4 & 0xFFFFu));
                const float2 sc_hi = decode_ue4m3x2_f2(static_cast<uint16_t>(s4 >> 16));
                const float sc[4] = {
                    fmaxf(sc_lo.x * wd_s2_v, 1e-12f), fmaxf(sc_lo.y * wd_s2_v, 1e-12f),
                    fmaxf(sc_hi.x * wd_s2_v, 1e-12f), fmaxf(sc_hi.y * wd_s2_v, 1e-12f)
                };
                const uint32_t wp[4][2] = {{w.x0, w.x1}, {w.x2, w.x3}, {w.x4, w.x5}, {w.x6, w.x7}};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    __half2 wh[8], xh[8];
                    kernels::decode_e2m1x16_u32pair_to_h2(wp[q][0], wp[q][1], wh);
                    const int k0 = g0 * 16 + q * 16;
                    #pragma unroll
                    for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
                        const uint4 a0 = ld_cg_u4(dMid_h + static_cast<size_t>(b) * inter_size + k0);
                        const uint4 a1 = ld_cg_u4(dMid_h + static_cast<size_t>(b) * inter_size + k0 + 8);
                        *reinterpret_cast<uint4*>(&xh[0]) = a0;
                        *reinterpret_cast<uint4*>(&xh[4]) = a1;
                        acc[b] = fmaf(kernels::dot8_h2(wh, xh), sc[q], acc[b]);
                    }
                }
            }
            #pragma unroll
            for (int b = 0; b < TILE_B; ++b) {
                if (b < eff_B) {
                    float v = acc[b];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                    if (lane == 0) {
                        const size_t off = static_cast<size_t>(b) * 2048 + row;
                        const uint16_t old_bits = ld_cg_u16(reinterpret_cast<const uint16_t*>(dX + off));
                        __nv_bfloat16 old_bf;
                        memcpy(&old_bf, &old_bits, sizeof(old_bf));
                        const float pbf = __bfloat162float(__float2bfloat16(v));
                        st_cg_bf16(dX + off, __float2bfloat16(__bfloat162float(old_bf) + pbf));
                    }
                }
            }
        }
    }
    // Barrier 6 (sense=0): resets PersistBar[0..1] back to {0, 0} for lossless CUDA-Graph replay!
    v3_persist_grid_sync(PersistBar, bar_sense, tid);
}

// (13f) Fused Save `TreeHOut` + Final RMSNorm + WHT-64 + 170-SM Saturated `LDG.256`+`LDG.128` 8K/12K H64-INT6 Head!
//       32 rows/CTA (256 CTAs @ 8K, 384 CTAs @ 12K), 8 warps/CTA (4 rows/warp).
//       Each lane owns 1 exact H64 block (64 elems): 1x LDG.256 `qlo` + 1x LDG.128 `qhi` + 1x `__ldg` `sc`!
//       ZERO separate `save_hout_final_norm_wht64` kernel launch, ZERO 128-row sort network, 0B spills!
template <int TILE_B, bool WRITE_LOGITS, bool L2_EVICT>
__global__ void __launch_bounds__(256, (TILE_B == 1) ? 4 : 3) v3_archb_h64_int6_head_ldg256_kernel(
    const __nv_bfloat16*     __restrict__ dX,       // [B, 2048] pre-final_norm recurrent state
    const float*             __restrict__ final_nw, // [2048]
    __nv_bfloat16*           __restrict__ TreeHOut, // [kMaxTreeKvSlots, 2048]
    __nv_bfloat16*           __restrict__ dGOut,    // [B, 2048] (written by blockIdx.x == 0)
    const uint32_t*          __restrict__ W_qlo,    // [V, 256]
    const uint16_t*          __restrict__ W_qhi,    // [V, 256]
    const __half*            __restrict__ W_sc,     // [V, 32]
    float*                   __restrict__ blk_val,  // [B, n_blocks, 8]
    int32_t*                 __restrict__ blk_idx,  // [B, n_blocks, 8]
    float*                   __restrict__ blk_m,    // [B, n_blocks]
    float*                   __restrict__ blk_l,    // [B, n_blocks]
    float*                   __restrict__ Y_logits, // optional [B, V_stride]
    const ArStepStateDevice* __restrict__ st,
    int B, int V, int V_stride, float eps
) {
    const int eff_B = v3_eff_batch(st, B);
    if (eff_B <= 0) return;

    constexpr int kRowS = 32 * 72; // 2304 halfs (4608 B), 0-way bank conflict on LDS.128!
    __shared__ __align__(16) __half sh_x[TILE_B * kRowS];
    __shared__ float sm_red[8];
    __shared__ float sh_out[TILE_B][32];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Phase 1: Fused Save TreeHOut (blk 0) + Final RMSNorm + WHT-64 directly into padded SMEM!
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < eff_B) {
            const __nv_bfloat16* xr = dX + static_cast<size_t>(b) * 2048;
            __nv_bfloat16* h_dst    = (blockIdx.x == 0) ? (TreeHOut + static_cast<size_t>(st->dst_kv_slot[b]) * 2048) : nullptr;
            __nv_bfloat16* g_dst    = (blockIdx.x == 0 && dGOut != nullptr) ? (dGOut + static_cast<size_t>(b) * 2048) : nullptr;

            float x0_r[4], x1_r[4];
            float ss = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int kb = warp + p * 8;
                const int i  = kb * 64 + lane * 2;
                const uint32_t raw2 = *reinterpret_cast<const uint32_t*>(xr + i);
                if (h_dst != nullptr) *reinterpret_cast<uint32_t*>(h_dst + i) = raw2;
                const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw2));
                x0_r[p] = fv.x;
                x1_r[p] = fv.y;
                ss = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, ss));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            if (lane == 0) sm_red[warp] = ss;
            __syncthreads();
            if (tid < 32) {
                float v = (tid < 8) ? sm_red[tid] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (tid == 0) sm_red[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(v, 2048.0f) + eps));
            }
            __syncthreads();
            const float inv = sm_red[0];

            __half* sh_b = sh_x + b * kRowS;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int kb = warp + p * 8;
                const int i  = kb * 64 + lane * 2;
                const __nv_bfloat16 y0 = __float2bfloat16(x0_r[p] * inv * __ldg(final_nw + i));
                const __nv_bfloat16 y1 = __float2bfloat16(x1_r[p] * inv * __ldg(final_nw + i + 1));
                if (g_dst != nullptr) { g_dst[i] = y0; g_dst[i + 1] = y1; }
                float a = __bfloat162float(y0);
                float bv = __bfloat162float(y1);
                kernels::wht64_warp(a, bv);
                const __half2 h2 = __floats2half2_rn(a, bv);
                *reinterpret_cast<uint32_t*>(&sh_b[kb * 72 + lane * 2]) = *reinterpret_cast<const uint32_t*>(&h2);
            }
            __syncthreads();
        }
    }

    // Phase 2: Single-shot LDG.256 `qlo` + LDG.128 `qhi` + L1 `__ldg` `sc` (4 rows/warp -> 32 rows/CTA!)
    const int row_base = blockIdx.x * 32;
    const __half2 bias = __float2half2_rn(-1055.0f);
    const int x_lane_off = lane * 72;

    #pragma unroll
    for (int r_loc = 0; r_loc < 4; ++r_loc) {
        const int r_in_cta = warp * 4 + r_loc;
        const int row      = row_base + r_in_cta;
        if (row >= V) {
            if (lane == 0) {
                #pragma unroll
                for (int b = 0; b < TILE_B; ++b) if (b < eff_B) sh_out[b][r_in_cta] = -FLT_MAX;
            }
            continue;
        }
        const u32x8 lo8 = ldg256<L2_EVICT>(W_qlo + static_cast<size_t>(row) * 256 + lane * 8);
        const uint4 hi4 = ldg128<L2_EVICT>(W_qhi + static_cast<size_t>(row) * 256 + lane * 8);
        const float sc  = __half2float(__ldg(W_sc + static_cast<size_t>(row) * 32 + lane));

        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) {
            if (b < eff_B) {
                const __half* xp = sh_x + b * kRowS + x_lane_off;
                const float2 f0 = __half22float2(v3_h64_dot8_h2(lo8.x0, static_cast<uint16_t>(hi4.x & 0xFFFFu), *reinterpret_cast<const uint4*>(xp +  0), bias));
                const float2 f1 = __half22float2(v3_h64_dot8_h2(lo8.x1, static_cast<uint16_t>(hi4.x >> 16),     *reinterpret_cast<const uint4*>(xp +  8), bias));
                const float2 f2 = __half22float2(v3_h64_dot8_h2(lo8.x2, static_cast<uint16_t>(hi4.y & 0xFFFFu), *reinterpret_cast<const uint4*>(xp + 16), bias));
                const float2 f3 = __half22float2(v3_h64_dot8_h2(lo8.x3, static_cast<uint16_t>(hi4.y >> 16),     *reinterpret_cast<const uint4*>(xp + 24), bias));
                const float2 f4 = __half22float2(v3_h64_dot8_h2(lo8.x4, static_cast<uint16_t>(hi4.z & 0xFFFFu), *reinterpret_cast<const uint4*>(xp + 32), bias));
                const float2 f5 = __half22float2(v3_h64_dot8_h2(lo8.x5, static_cast<uint16_t>(hi4.z >> 16),     *reinterpret_cast<const uint4*>(xp + 40), bias));
                const float2 f6 = __half22float2(v3_h64_dot8_h2(lo8.x6, static_cast<uint16_t>(hi4.w & 0xFFFFu), *reinterpret_cast<const uint4*>(xp + 48), bias));
                const float2 f7 = __half22float2(v3_h64_dot8_h2(lo8.x7, static_cast<uint16_t>(hi4.w >> 16),     *reinterpret_cast<const uint4*>(xp + 56), bias));

                const float d = ((f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y)) +
                                ((f4.x + f4.y) + (f5.x + f5.y) + (f6.x + f6.y) + (f7.x + f7.y));
                float acc = d * sc;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
                if (lane == 0) {
                    if constexpr (WRITE_LOGITS) {
                        Y_logits[static_cast<size_t>(b) * V_stride + row] = acc;
                    }
                    sh_out[b][r_in_cta] = acc;
                }
            }
        }
    }
    __syncthreads();

    // Phase 3: Ultra-fast 32-lane warp Top-8 + Exact Online LSE (1 row per lane!)
    if (warp < eff_B) {
        const int g = row_base + lane;
        float   v0 = (g < V) ? sh_out[warp][lane] : -FLT_MAX;
        int32_t i0 = (g < V) ? g                  : -1;

        float lm = (i0 >= 0) ? v0   : -1e30f;
        float ll = (i0 >= 0) ? 1.0f : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float om = __shfl_down_sync(0xffffffffu, lm, o);
            const float ol = __shfl_down_sync(0xffffffffu, ll, o);
            v3_lse_merge(lm, ll, om, ol);
        }
        if (lane == 0) {
            const size_t mb_idx = static_cast<size_t>(warp) * gridDim.x + blockIdx.x;
            blk_m[mb_idx] = lm;
            blk_l[mb_idx] = ll;
        }

        const size_t out_base = (static_cast<size_t>(warp) * gridDim.x + blockIdx.x) * kTopKOut;
        #pragma unroll
        for (int m = 0; m < kTopKOut; ++m) {
            float   wv = v0;
            int32_t wi = i0;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, wv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, wi, o);
                if (v3_top_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
            }
            wv = __shfl_sync(0xffffffffu, wv, 0);
            wi = __shfl_sync(0xffffffffu, wi, 0);
            if (lane == 0) {
                blk_val[out_base + m] = wv;
                blk_idx[out_base + m] = wi;
            }
            if (wi >= 0 && i0 == wi) { v0 = -FLT_MAX; i0 = -1; }
        }
    }
}

// (13g) Fast LDG.256 DynamicCopyHead kernels (`w_down` fused with `final_norm`, `w_up`, `oov_score`)
//       Reads `dX` directly so `CopyHead` has ZERO dependency on `draft_lm_head` and can fork-join in parallel!
template <int TILE_B, bool L2_EVICT>
__global__ void __launch_bounds__(256, 4) v3_archb_copy_wdown_ldg256_kernel(
    const __nv_bfloat16*     __restrict__ dX,       // [B, 2048]
    const float*             __restrict__ final_nw, // [2048]
    const __nv_bfloat16*     __restrict__ W_down,   // [R, 2048]
    __nv_bfloat16*           __restrict__ Y_mid,    // [B, R]
    const ArStepStateDevice* __restrict__ st,
    int B, int R, float eps
) {
    if (st != nullptr && st->n_oov <= 0) return;
    const int eff_B = v3_eff_batch(st, B);
    if (eff_B <= 0) return;

    __shared__ __align__(16) __nv_bfloat16 sh_g[TILE_B * 2048];
    __shared__ float sm_red[8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 256 threads compute exact RMSNorm(dX) -> BF16 sh_g[b][0..2047]
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) {
        if (b < eff_B) {
            const int i0 = tid * 8;
            const uint4 raw = *reinterpret_cast<const uint4*>(dX + static_cast<size_t>(b) * 2048 + i0);
            const auto* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float fv[8];
            float ss = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f2 = __bfloat1622float2(bf2[p]);
                fv[p * 2 + 0] = f2.x;
                fv[p * 2 + 1] = f2.y;
                ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, ss));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            if (lane == 0) sm_red[warp] = ss;
            __syncthreads();
            if (tid < 32) {
                float v = (tid < 8) ? sm_red[tid] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (tid == 0) sm_red[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(v, 2048.0f) + eps));
            }
            __syncthreads();
            const float inv = sm_red[0];
            __nv_bfloat162 out_bf2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                out_bf2[p] = __floats2bfloat162_rn(
                    fv[p * 2 + 0] * inv * __ldg(final_nw + i0 + p * 2 + 0),
                    fv[p * 2 + 1] * inv * __ldg(final_nw + i0 + p * 2 + 1));
            }
            *reinterpret_cast<uint4*>(sh_g + b * 2048 + i0) = *reinterpret_cast<const uint4*>(out_bf2);
            __syncthreads();
        }
    }

    const int row = blockIdx.x * 8 + warp;
    if (row >= R) return;
    const __nv_bfloat16* w0 = W_down + static_cast<size_t>(row) * 2048;

    float acc[TILE_B];
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) acc[b] = 0.0f;

    // 4 LDG.256 iterations x 32 lanes x 16 BF16s = 2048
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int k_off = it * 512 + lane * 16;
        const u32x8 rw  = ldg256<L2_EVICT>(w0 + k_off);
        const auto* bw  = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 fw[8];
        #pragma unroll
        for (int p = 0; p < 8; ++p) fw[p] = __bfloat1622float2(bw[p]);

        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
            const uint4 rx0 = *reinterpret_cast<const uint4*>(sh_g + b * 2048 + k_off + 0);
            const uint4 rx1 = *reinterpret_cast<const uint4*>(sh_g + b * 2048 + k_off + 8);
            const auto* bx0 = reinterpret_cast<const __nv_bfloat162*>(&rx0);
            const auto* bx1 = reinterpret_cast<const __nv_bfloat162*>(&rx1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fx0 = __bfloat1622float2(bx0[p]);
                const float2 fx1 = __bfloat1622float2(bx1[p]);
                acc[b] = fmaf(fx0.x, fw[p].x, fmaf(fx0.y, fw[p].y, acc[b]));
                acc[b] = fmaf(fx1.x, fw[p + 4].x, fmaf(fx1.y, fw[p + 4].y, acc[b]));
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
        float v = acc[b];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) Y_mid[static_cast<size_t>(b) * R + row] = __float2bfloat16(v);
    }
}

template <int TILE_B, bool L2_EVICT>
__global__ void __launch_bounds__(256, 4) v3_archb_copy_wup_ldg256_kernel(
    const __nv_bfloat16*     __restrict__ X_mid, // [B, R] (R % 512 == 0)
    const __nv_bfloat16*     __restrict__ W_up,  // [2048, R]
    __nv_bfloat16*           __restrict__ Y_q,   // [B, 2048]
    const ArStepStateDevice* __restrict__ st,
    int B, int R
) {
    if (st != nullptr && st->n_oov <= 0) return;
    const int eff_B = v3_eff_batch(st, B);
    if (eff_B <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= 2048) return;

    const __nv_bfloat16* w0 = W_up + static_cast<size_t>(row) * R;
    float acc[TILE_B];
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) acc[b] = 0.0f;

    for (int k_base = 0; k_base < R; k_base += 512) {
        const int k_off = k_base + lane * 16;
        const u32x8 rw  = ldg256<L2_EVICT>(w0 + k_off);
        const auto* bw  = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 fw[8];
        #pragma unroll
        for (int p = 0; p < 8; ++p) fw[p] = __bfloat1622float2(bw[p]);

        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
            const u32x8 rx = ld_coh256(X_mid + static_cast<size_t>(b) * R + k_off);
            const auto* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float2 fx = __bfloat1622float2(bx[p]);
                acc[b] = fmaf(fx.x, fw[p].x, fmaf(fx.y, fw[p].y, acc[b]));
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
        float v = acc[b];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) Y_q[static_cast<size_t>(b) * 2048 + row] = __float2bfloat16(v);
    }
}

template <int TILE_B, bool WRITE_LOGITS, bool L2_EVICT>
__global__ void __launch_bounds__(128, 8) v3_archb_copy_score_ldg256_kernel(
    const __nv_bfloat16*     __restrict__ Q_copy,      // [B, 2048]
    const __nv_bfloat16*     __restrict__ embed_table, // [V_target, 2048]
    const int32_t*           __restrict__ oov_ids,     // [<= 512]
    const float*             __restrict__ copy_scale,
    const float*             __restrict__ copy_bias,
    const ArStepStateDevice* __restrict__ st,
    float*                   __restrict__ CopyLogits,  // [B, kMaxOovTokens]
    float*                   __restrict__ Y_logits,
    int B, int V_draft, int V_stride
) {
    const int n_oov = st->n_oov;
    if (n_oov <= 0) return;
    const int eff_B = v3_eff_batch(st, B);
    if (eff_B <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int u    = blockIdx.x * 4 + warp;
    if (u >= n_oov) return;

    const int32_t tid_oov = __ldg(oov_ids + u);
    const __nv_bfloat16* er = embed_table + static_cast<size_t>(tid_oov) * 2048;

    float acc[TILE_B];
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) acc[b] = 0.0f;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int k_off = it * 512 + lane * 16;
        const u32x8 re  = ldg256<L2_EVICT>(er + k_off);
        const auto* be  = reinterpret_cast<const __nv_bfloat162*>(&re);
        float2 fe[8];
        #pragma unroll
        for (int p = 0; p < 8; ++p) fe[p] = __bfloat1622float2(be[p]);

        #pragma unroll
        for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
            const u32x8 rq = ld_coh256(Q_copy + static_cast<size_t>(b) * 2048 + k_off);
            const auto* bq = reinterpret_cast<const __nv_bfloat162*>(&rq);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float2 fq = __bfloat1622float2(bq[p]);
                acc[b] = fmaf(fq.x, fe[p].x, fmaf(fq.y, fe[p].y, acc[b]));
            }
        }
    }

    const float scale_eff = __fdiv_rn(__ldg(copy_scale), 45.254833995939045f); // sqrt(2048)
    const float bias_v    = __ldg(copy_bias);
    #pragma unroll
    for (int b = 0; b < TILE_B; ++b) if (b < eff_B) {
        float v = acc[b];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) {
            const float lg = fmaf(v, scale_eff, bias_v);
            CopyLogits[static_cast<size_t>(b) * kMaxOovTokens + u] = lg;
            if constexpr (WRITE_LOGITS) {
                if (Y_logits != nullptr && (V_draft + u) < V_stride) {
                    Y_logits[static_cast<size_t>(b) * V_stride + V_draft + u] = lg;
                }
            }
        }
    }
}

// Deterministic SplitMix64 uniform u in (0, 1) keyed by (rng_seed, step) — 0 spills, 100% CUDA-Graph safe!
__device__ __forceinline__ double v3_splitmix64_uniform_open01(uint64_t seed, uint32_t step) {
    uint64_t z = seed + (static_cast<uint64_t>(step) + 1ULL) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    const uint64_t bits53 = z >> 11;
    return (static_cast<double>(bits53) + 0.5) * (1.0 / 9007199254740992.0);
}

// (13h) FastChain Init Kernel (1 warp, copies mapped host init -> device VRAM + initializes dStepState!)
__global__ void v3_fast_chain_init_kernel(
    const FastChainInitParams* __restrict__ p_src,
    FastChainInitParams*       __restrict__ p_dev,
    FastChainDeviceState*      __restrict__ cs,
    FastChainOutputMapped*     __restrict__ out,
    ArStepStateDevice*         __restrict__ st
) {
    if (threadIdx.x != 0) return;
    const FastChainInitParams p_val = *p_src;
    if (p_dev != nullptr && p_dev != p_src) {
        *p_dev = p_val;
    }
    const FastChainInitParams* p = &p_val;

    cs->cum_logp         = 0.0f;
    cs->stopped          = 0;
    cs->completed_steps  = 0;
    out->completed_steps = 0;
    out->stochastic_top8 = (p->stochastic_top8 != 0 && p->draft_temp > 0.0f) ? 1 : 0;

    st->anchor_pos         = p->anchor_pos;
    st->ring_start_swa     = p->ring_start_swa;
    st->ring_start_l4      = p->ring_start_l4;
    st->n_active_ward_cent = p->n_active_ward_cent;
    st->n_tree_kv_prev     = 0;
    st->n_oov              = p->n_oov;
    st->use_ext_h_prev     = p->use_ext_h_prev;
    st->active_b_mode      = 1;
    st->token_ids[0]       = p->anchor_id;
    st->positions[0]       = p->anchor_pos;
    st->parent_kv_slot[0]  = -1;
    st->dst_kv_slot[0]     = 0;
    st->anc_kv_mask[0]     = 0ULL;
}

// (13i) 256-Thread Sorted-Block-Cursor Exact Top-8 + LSE Merge (+ in-kernel `FastChain` advance!)
//       Exploits strict descending sort of each head block's Top-8 (`blk_val[blk][0..7]`):
//       reads ONLY `blk[0]` up front (87.5% fewer global loads!), advances cursor `++p` ONLY on the 1 winning block!
//       8 warps (256 threads), 256 B SMEM, 0B stack/spills, handles `n_blocks <= 256 * MAX_HEAD_SLOTS`
//       (`<= 512` for MAX_HEAD_SLOTS=2, `<= 1024` for MAX_HEAD_SLOTS=4 i.e. V_draft <= 32768) and `n_oov <= 512`!
template <bool IS_CHAIN, int MAX_HEAD_SLOTS = 2>
__global__ void __launch_bounds__(256, 4) v3_archb_merge_top8_kernel(
    const float*               __restrict__ blk_val,         // [B, n_blocks, 8] (sorted descending per block)
    const int32_t*             __restrict__ blk_idx,         // [B, n_blocks, 8]
    const float*               __restrict__ blk_m,           // [B, n_blocks]
    const float*               __restrict__ blk_l,           // [B, n_blocks]
    const float*               __restrict__ CopyLogits,      // [B, kMaxOovTokens] or nullptr
    const int32_t*             __restrict__ draft_vocab_ids, // [V_draft]
    const int32_t*             __restrict__ active_oov_ids,  // [<= 512]
    ArStepStateDevice*         __restrict__ st,
    int32_t*                   __restrict__ out_top8_tids,   // [B, 8] (used when !IS_CHAIN)
    float*                     __restrict__ out_top8_logp,   // [B, 8]
    float*                     __restrict__ out_top8_logits, // [B, 8]
    const FastChainInitParams* __restrict__ chain_p,         // used when IS_CHAIN
    FastChainDeviceState*      __restrict__ chain_s,         // used when IS_CHAIN
    FastChainOutputMapped*     __restrict__ chain_out,       // used when IS_CHAIN
    int B, int n_blocks, int V_draft, int chain_step_idx
) {
    static_assert(MAX_HEAD_SLOTS == 2 || MAX_HEAD_SLOTS == 4,
                  "v3_archb_merge_top8_kernel: MAX_HEAD_SLOTS must be 2 (<=512 blocks) or 4 (<=1024 blocks)");
    const int eff_B = v3_eff_batch(st, B);
    const int b = blockIdx.x;
    if (b >= eff_B) {
        if constexpr (IS_CHAIN) {
            if (b == 0 && threadIdx.x == 0 && chain_p != nullptr && chain_step_idx == chain_p->depth - 1) {
                __threadfence_system();
            }
        }
        return;
    }

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int n_oov  = (CopyLogits != nullptr) ? st->n_oov : 0;
    const int n_cand = n_blocks * kTopKOut;

    __shared__ float   sm_m[8];
    __shared__ float   sm_l[8];
    __shared__ float   sm_v[2][8];
    __shared__ int32_t sm_i[2][8];
    __shared__ int32_t sm_top_tids[kTopKOut];
    __shared__ float   sm_top_logits[kTopKOut];
    __shared__ float   sm_top_logp[kTopKOut];
    __shared__ float   sm_top_probs[kTopKOut];

    const float*   bm_row   = blk_m + static_cast<size_t>(b) * n_blocks;
    const float*   bl_row   = blk_l + static_cast<size_t>(b) * n_blocks;
    const float*   sv0      = blk_val + static_cast<size_t>(b) * n_cand + tid * kTopKOut;
    const int32_t* si0      = blk_idx + static_cast<size_t>(b) * n_cand + tid * kTopKOut;
    const float*   copy_row = (n_oov > 0) ? (CopyLogits + static_cast<size_t>(b) * kMaxOovTokens) : nullptr;

    float lm = -1e30f, ll = 0.0f;
    // Pack up to 4 per-slot cursors (each in 0..8) into 4-bit nibbles of one u32 register -> 0B spills!
    uint32_t cursors = 0u;

    // Head slot 0: block `tid` (reads ONLY index 0 up front!)
    float   v0 = -FLT_MAX;
    int32_t i0 = -1;
    if (tid < n_blocks) {
        v3_lse_merge(lm, ll, bm_row[tid], bl_row[tid]);
        v0 = sv0[0];
        i0 = si0[0];
    }

    // Head slot 1: block `tid + 256` (for V_draft > 8192, e.g. 12K -> 384 blocks, 16K -> 512 blocks)
    float   v1 = -FLT_MAX;
    int32_t i1 = -1;
    if (tid + 256 < n_blocks) {
        v3_lse_merge(lm, ll, bm_row[tid + 256], bl_row[tid + 256]);
        v1 = sv0[256 * kTopKOut];
        i1 = si0[256 * kTopKOut];
    }

    // Head slots 2 & 3: blocks `tid + 512`, `tid + 768` (for V_draft > 16384 up to 32768 -> <= 1024 blocks)
    float   v2 = -FLT_MAX;
    int32_t i2 = -1;
    if constexpr (MAX_HEAD_SLOTS > 2) {
        if (tid + 512 < n_blocks) {
            v3_lse_merge(lm, ll, bm_row[tid + 512], bl_row[tid + 512]);
            v2 = sv0[512 * kTopKOut];
            i2 = si0[512 * kTopKOut];
        }
    }

    float   v3 = -FLT_MAX;
    int32_t i3 = -1;
    if constexpr (MAX_HEAD_SLOTS > 3) {
        if (tid + 768 < n_blocks) {
            v3_lse_merge(lm, ll, bm_row[tid + 768], bl_row[tid + 768]);
            v3 = sv0[768 * kTopKOut];
            i3 = si0[768 * kTopKOut];
        }
    }

    // OOV slots (best_s = 4, 5): up to 2 OOV copy tokens (`u0 = tid * 2`, `u1 = tid * 2 + 1`)
    float   vo0 = -FLT_MAX, vo1 = -FLT_MAX;
    int32_t io0 = -1,       io1 = -1;
    if (n_oov > 0) {
        const int u0 = tid * 2;
        if (u0 + 1 < n_oov) {
            const float2 cv = *reinterpret_cast<const float2*>(copy_row + u0);
            vo0 = cv.x; io0 = V_draft + u0;
            vo1 = cv.y; io1 = V_draft + u0 + 1;
            v3_lse_add(lm, ll, vo0);
            v3_lse_add(lm, ll, vo1);
        } else if (u0 < n_oov) {
            vo0 = copy_row[u0]; io0 = V_draft + u0;
            v3_lse_add(lm, ll, vo0);
        }
    }

    // Warp-reduce LSE (overlapped with m == 0 warp reduction before Barrier #1!)
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_down_sync(0xffffffffu, lm, o);
        const float ol = __shfl_down_sync(0xffffffffu, ll, o);
        v3_lse_merge(lm, ll, om, ol);
    }
    if (lane == 0) { sm_m[warp] = lm; sm_l[warp] = ll; }

    float   best_v = v0;
    int32_t best_i = i0;
    int     best_s = 0;
    if (i1 >= 0 && v3_top_better(v1, i1, best_v, best_i)) { best_v = v1; best_i = i1; best_s = 1; }
    if constexpr (MAX_HEAD_SLOTS > 2) {
        if (i2 >= 0 && v3_top_better(v2, i2, best_v, best_i)) { best_v = v2; best_i = i2; best_s = 2; }
    }
    if constexpr (MAX_HEAD_SLOTS > 3) {
        if (i3 >= 0 && v3_top_better(v3, i3, best_v, best_i)) { best_v = v3; best_i = i3; best_s = 3; }
    }
    if (io0 >= 0 && v3_top_better(vo0, io0, best_v, best_i)) { best_v = vo0; best_i = io0; best_s = 4; }
    if (io1 >= 0 && v3_top_better(vo1, io1, best_v, best_i)) { best_v = vo1; best_i = io1; best_s = 5; }

    float   log_z    = 0.0f;
    int32_t top1_tid = -1;
    float   top1_lp  = -1e30f;
    const size_t out_base = static_cast<size_t>(b) * kTopKOut;

    #pragma unroll
    for (int m = 0; m < kTopKOut; ++m) {
        float   wv = best_v;
        int32_t wi = best_i;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, wv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, o);
            if (v3_top_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        const int buf = m & 1;
        if (lane == 0) { sm_v[buf][warp] = wv; sm_i[buf][warp] = wi; }
        __syncthreads();

        if (m == 0 && warp == 0) {
            float fm = (lane < 8) ? sm_m[lane] : -1e30f;
            float fl = (lane < 8) ? sm_l[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float om = __shfl_down_sync(0xffffffffu, fm, o);
                const float ol = __shfl_down_sync(0xffffffffu, fl, o);
                v3_lse_merge(fm, fl, om, ol);
            }
            if (lane == 0) log_z = fm + logf(fmaxf(fl, 1e-30f));
        }

        float   bv = (lane < 8) ? sm_v[buf][lane] : -FLT_MAX;
        int32_t bi = (lane < 8) ? sm_i[buf][lane] : -1;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (v3_top_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        bv = __shfl_sync(0xffffffffu, bv, 0);
        bi = __shfl_sync(0xffffffffu, bi, 0);

        if (tid == 0) {
            int32_t target_tid = -1;
            if (bi >= 0) {
                target_tid = (bi < V_draft) ? __ldg(draft_vocab_ids + bi) : active_oov_ids[bi - V_draft];
            }
            const float lp = (bi >= 0) ? fminf(0.0f, bv - log_z) : -1e30f;
            if constexpr (IS_CHAIN) {
                chain_out->tids[chain_step_idx][m]   = target_tid;
                chain_out->logp[chain_step_idx][m]   = lp;
                chain_out->logits[chain_step_idx][m] = bv;
                sm_top_tids[m]   = target_tid;
                sm_top_logp[m]   = lp;
                sm_top_logits[m] = bv;
                if (m == 0) { top1_tid = target_tid; top1_lp = lp; }
            } else {
                out_top8_tids[out_base + m]   = target_tid;
                out_top8_logp[out_base + m]   = lp;
                out_top8_logits[out_base + m] = bv;
            }
        }

        if (m + 1 < kTopKOut && bi >= 0 && best_i == bi) {
            if (best_s == 0) {
                cursors += 1u;
                const int p = static_cast<int>(cursors & 0xFu);
                if (p < kTopKOut) { v0 = sv0[p]; i0 = si0[p]; }
                else              { v0 = -FLT_MAX; i0 = -1; }
            } else if (best_s == 1) {
                cursors += 0x10u;
                const int p = static_cast<int>((cursors >> 4) & 0xFu);
                if (p < kTopKOut) { v1 = sv0[256 * kTopKOut + p]; i1 = si0[256 * kTopKOut + p]; }
                else              { v1 = -FLT_MAX; i1 = -1; }
            } else if (best_s == 4) {
                vo0 = -FLT_MAX; io0 = -1;
            } else if (best_s == 5) {
                vo1 = -FLT_MAX; io1 = -1;
            } else if constexpr (MAX_HEAD_SLOTS > 2) {
                if (best_s == 2) {
                    cursors += 0x100u;
                    const int p = static_cast<int>((cursors >> 8) & 0xFu);
                    if (p < kTopKOut) { v2 = sv0[512 * kTopKOut + p]; i2 = si0[512 * kTopKOut + p]; }
                    else              { v2 = -FLT_MAX; i2 = -1; }
                } else if constexpr (MAX_HEAD_SLOTS > 3) {
                    if (best_s == 3) {
                        cursors += 0x1000u;
                        const int p = static_cast<int>((cursors >> 12) & 0xFu);
                        if (p < kTopKOut) { v3 = sv0[768 * kTopKOut + p]; i3 = si0[768 * kTopKOut + p]; }
                        else              { v3 = -FLT_MAX; i3 = -1; }
                    }
                }
            }
            best_v = v0; best_i = i0; best_s = 0;
            if (i1 >= 0 && v3_top_better(v1, i1, best_v, best_i)) { best_v = v1; best_i = i1; best_s = 1; }
            if constexpr (MAX_HEAD_SLOTS > 2) {
                if (i2 >= 0 && v3_top_better(v2, i2, best_v, best_i)) { best_v = v2; best_i = i2; best_s = 2; }
            }
            if constexpr (MAX_HEAD_SLOTS > 3) {
                if (i3 >= 0 && v3_top_better(v3, i3, best_v, best_i)) { best_v = v3; best_i = i3; best_s = 3; }
            }
            if (io0 >= 0 && v3_top_better(vo0, io0, best_v, best_i)) { best_v = vo0; best_i = io0; best_s = 4; }
            if (io1 >= 0 && v3_top_better(vo1, io1, best_v, best_i)) { best_v = vo1; best_i = io1; best_s = 5; }
        }
    }

    if constexpr (IS_CHAIN) {
        if (tid == 0) {
            int32_t chosen_tid = top1_tid;
            float   chosen_lp  = top1_lp;
            const bool do_stoch = (chain_p->stochastic_top8 != 0 && chain_p->draft_temp > 0.0f && top1_tid >= 0);

            if (do_stoch) {
                const float inv_t = __fdiv_rn(1.0f, fmaxf(chain_p->draft_temp, 1e-6f));
                const float max_l = sm_top_logits[0];
                double sum_w = 0.0;
                #pragma unroll
                for (int m = 0; m < kTopKOut; ++m) {
                    if (sm_top_tids[m] >= 0) {
                        const double w = exp(static_cast<double>((sm_top_logits[m] - max_l) * inv_t));
                        sm_top_probs[m] = static_cast<float>(w);
                        sum_w += w;
                    } else {
                        sm_top_probs[m] = 0.0f;
                    }
                }
                double p_sum = 0.0;
                int last_valid = 0;
                if (sum_w > 0.0) {
                    const double inv_z = 1.0 / sum_w;
                    #pragma unroll
                    for (int m = 0; m < kTopKOut; ++m) {
                        const float pm = (sm_top_tids[m] >= 0) ? static_cast<float>(static_cast<double>(sm_top_probs[m]) * inv_z) : 0.0f;
                        sm_top_probs[m] = pm;
                        chain_out->probs[chain_step_idx][m] = pm;
                        if (sm_top_tids[m] >= 0 && pm > 0.0f) {
                            p_sum += static_cast<double>(pm);
                            last_valid = m;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < kTopKOut; ++m) {
                        const float pm = (m == 0) ? 1.0f : 0.0f;
                        sm_top_probs[m] = pm;
                        chain_out->probs[chain_step_idx][m] = pm;
                    }
                    p_sum = 1.0;
                    last_valid = 0;
                }
                const double u = v3_splitmix64_uniform_open01(chain_p->rng_seed, static_cast<uint32_t>(chain_step_idx)) * p_sum;
                double acc = 0.0;
                int chosen_idx = last_valid;
                #pragma unroll
                for (int m = 0; m < kTopKOut; ++m) {
                    const float pm = sm_top_probs[m];
                    if (sm_top_tids[m] >= 0 && pm > 0.0f) {
                        acc += static_cast<double>(pm);
                        if (u < acc) {
                            chosen_idx = m;
                            break;
                        }
                    }
                }
                chosen_tid = sm_top_tids[chosen_idx];
                chosen_lp  = sm_top_logp[chosen_idx];
            } else {
                #pragma unroll
                for (int m = 0; m < kTopKOut; ++m) {
                    chain_out->probs[chain_step_idx][m] = (m == 0 && top1_tid >= 0) ? 1.0f : 0.0f;
                }
            }

            chain_out->chosen_tokens[chain_step_idx] = chosen_tid;
            const float new_cum = __fadd_rn(chain_s->cum_logp, chosen_lp);
            chain_s->cum_logp = new_cum;
            chain_out->cum_logp[chain_step_idx] = new_cum;
            const int done_steps = chain_step_idx + 1;
            chain_s->completed_steps = done_steps;
            chain_out->completed_steps = done_steps;

            bool stop = (done_steps >= chain_p->depth) || (chosen_tid < 0);
            if (!stop && chain_p->conf_thresh > 0.0f && done_steps >= chain_p->min_k) {
                if (v3_exact_expf(new_cum) < chain_p->conf_thresh) stop = true;
            }
            if (!stop && done_steps >= kMaxTreeKvSlots) stop = true;

            if (stop) {
                chain_s->stopped  = 1;
                st->active_b_mode = -1;
            } else {
                st->n_tree_kv_prev    = done_steps;
                st->use_ext_h_prev    = 0;
                st->active_b_mode     = 1;
                st->token_ids[0]      = chosen_tid;
                st->positions[0]      = chain_p->anchor_pos + done_steps;
                st->parent_kv_slot[0] = chain_step_idx;
                st->dst_kv_slot[0]    = done_steps;
                st->anc_kv_mask[0]    = (1ULL << done_steps) - 1ULL;
            }
            if (done_steps == chain_p->depth) __threadfence_system();
        }
    }
}

} // namespace archb

} // namespace v3

// ============================================================================
// Configuration & Result Structs for Adaptive Tree-16 + Causal Confidence Width
// ============================================================================
struct FastChainResult {
    int32_t completed_steps = 0;
    bool    stochastic_top8 = false;
    std::array<int32_t, v3::kMaxFastChainDepth> tokens{};
    std::array<float,   v3::kMaxFastChainDepth> cum_logp{};
    std::array<std::array<int32_t, v3::kTopKOut>, v3::kMaxFastChainDepth> top8_tids{};
    std::array<std::array<float,   v3::kTopKOut>, v3::kMaxFastChainDepth> top8_logp{};
    std::array<std::array<float,   v3::kTopKOut>, v3::kMaxFastChainDepth> top8_logits{};
    std::array<std::array<float,   v3::kTopKOut>, v3::kMaxFastChainDepth> top8_probs{};
};

struct FastChainVerifyResult {
    int     n_accept    = 0;
    int32_t bonus_token = 0;
};

// Exact lossless TVD=0 Leviathan rejection sampler for Arch B FastChain (stochastic Top-8 or deterministic delta).
// Accepts draft token x_i with probability min(1, P_i(x_i) / Q_i(x_i)) where Q_i is the step's normalized
// top8_tids[8] / top8_probs[8] distribution (or delta_{x_i} when !chain.stochastic_top8).
// On first rejection, resamples from exact normalized residual norm(max(0, P_i - Q_i)) over TargetTopKDist support.
// Mathematically identical to 5L DMTP's lossless TVD=0 verifier (`verify_dmtp_chain_sampled`).
template <typename UniformFn>
inline FastChainVerifyResult verify_fast_chain_leviathan_top8(
    const kernels::TargetTopKDist* dists,
    const FastChainResult& chain,
    int K,
    UniformFn&& next_uniform_fn
) noexcept {
    auto sample_target_cat = [&](const kernels::TargetTopKDist& dist) noexcept -> int32_t {
        if (dist.count <= 1) return dist.tok_ids[0];
        double sum = 0.0;
        for (int k = 0; k < dist.count; ++k) sum += static_cast<double>(dist.probs[k]);
        if (sum <= 0.0) return dist.tok_ids[0];
        const double u = next_uniform_fn() * sum;
        double acc = 0.0;
        for (int k = 0; k < dist.count; ++k) {
            acc += static_cast<double>(dist.probs[k]);
            if (u < acc) return dist.tok_ids[k];
        }
        return dist.tok_ids[dist.count - 1];
    };

    FastChainVerifyResult res;
    int n_acc = 0;
    for (int i = 0; i < K; ++i) {
        const kernels::TargetTopKDist& dist = dists[i];
        const int32_t x = chain.tokens[static_cast<size_t>(i)];

        double p_sum = 0.0;
        for (int k = 0; k < dist.count; ++k) p_sum += static_cast<double>(dist.probs[k]);
        const double inv_p = (p_sum > 0.0) ? (1.0 / p_sum) : 0.0;

        double p_x = 0.0;
        for (int k = 0; k < dist.count; ++k) {
            if (dist.tok_ids[k] == x) {
                p_x += static_cast<double>(dist.probs[k]) * inv_p;
            }
        }

        double q_sum = 0.0;
        if (chain.stochastic_top8) {
            for (int c = 0; c < v3::kTopKOut; ++c) {
                const int32_t qid = chain.top8_tids[static_cast<size_t>(i)][static_cast<size_t>(c)];
                const float   qp  = chain.top8_probs[static_cast<size_t>(i)][static_cast<size_t>(c)];
                if (qid >= 0 && qp > 0.0f) q_sum += static_cast<double>(qp);
            }
        }
        const bool has_q = (chain.stochastic_top8 && q_sum > 0.0);
        const double inv_q = has_q ? (1.0 / q_sum) : 0.0;

        double q_x = 0.0;
        if (!has_q) {
            q_x = 1.0;
        } else {
            for (int c = 0; c < v3::kTopKOut; ++c) {
                const int32_t qid = chain.top8_tids[static_cast<size_t>(i)][static_cast<size_t>(c)];
                const float   qp  = chain.top8_probs[static_cast<size_t>(i)][static_cast<size_t>(c)];
                if (qid == x && qp > 0.0f) q_x += static_cast<double>(qp) * inv_q;
            }
        }

        const double alpha = (q_x > 0.0) ? std::min(1.0, p_x / q_x) : ((p_x > 0.0) ? 1.0 : 0.0);
        const double u = next_uniform_fn();
        if (alpha >= 1.0 - 1e-7 || (alpha > 0.0 && u < alpha)) {
            ++n_acc;
            continue;
        }

        // Reject at step i: sample exact normalized residual norm(max(0, P_i - Q_i))
        double res_w[kernels::kMaxGumbelTopK];
        double res_sum = 0.0;
        for (int k = 0; k < dist.count; ++k) {
            const int32_t tok = dist.tok_ids[k];
            const double pv = static_cast<double>(dist.probs[k]) * inv_p;
            double qv = 0.0;
            if (!has_q) {
                qv = (tok == x) ? 1.0 : 0.0;
            } else {
                for (int c = 0; c < v3::kTopKOut; ++c) {
                    const int32_t qid = chain.top8_tids[static_cast<size_t>(i)][static_cast<size_t>(c)];
                    const float   qp  = chain.top8_probs[static_cast<size_t>(i)][static_cast<size_t>(c)];
                    if (qid == tok && qp > 0.0f) qv += static_cast<double>(qp) * inv_q;
                }
            }
            const double diff = (pv > qv) ? (pv - qv) : 0.0;
            res_w[k] = diff;
            res_sum += diff;
        }

        int32_t chosen = -1;
        if (res_sum <= 1e-12) {
            chosen = sample_target_cat(dist);
        } else {
            const double u_rep = next_uniform_fn() * res_sum;
            double acc = 0.0;
            int32_t last_valid = dist.tok_ids[0];
            for (int k = 0; k < dist.count; ++k) {
                if (!(res_w[k] > 0.0)) continue;
                last_valid = dist.tok_ids[k];
                acc += res_w[k];
                if (u_rep < acc) {
                    chosen = dist.tok_ids[k];
                    break;
                }
            }
            if (chosen < 0) chosen = last_valid;
        }
        res.n_accept = n_acc;
        res.bonus_token = chosen;
        return res;
    }

    res.n_accept = K;
    res.bonus_token = sample_target_cat(dists[K]);
    return res;
}
struct DraftTree16Config {
    int32_t max_nodes             = 16;   // <= kTreeVerifyMaxNodes (32)
    int32_t max_depth             = 7;    // 1..15 (supports deep chains D=8..15 when drafter is high-confidence!)
    int32_t beam_width            = 4;    // 1..4 frontier nodes per AR step
    int32_t topk_per_node         = 4;    // 1..8 children proposed per frontier node
    float   conf_thresh           = 0.0f; // Strictly causal early-stop on max_frontier_prob (e.g. 0.35f; 0.0f disables)
    int32_t min_k                 = 2;    // Minimum depth before Causal Confidence Width may early-stop
    float   branch_ratio          = 0.0f; // Optional adaptive beam pruning (split if p_r >= branch_ratio * p_1; 0.0f disables)
    bool    preserve_greedy_spine = true; // Guarantees Tree-16 dominates Greedy AR on every token
    bool    pack_bucket_4         = false;// If true, packs verify batch size into T in {4, 8, 12, 16}
};

struct ArStepOutput {
    int32_t B = 0;
    std::array<std::array<int32_t, v3::kTopKOut>, v3::kMaxFrontier> top8_tids{};
    std::array<std::array<float,   v3::kTopKOut>, v3::kMaxFrontier> top8_logp{};
    std::array<std::array<float,   v3::kTopKOut>, v3::kMaxFrontier> top8_logits{};
};

// ============================================================================
// RollingKvArDrafterV3 — Full Stage 3 v3 Autoregressive Tree Drafter Runtime
// ============================================================================
class RollingKvArDrafterV3 {
public:
    // Metadata / geometry (100% metadata-driven)
    std::string arch = "rolling_kv_ar_v3";
    int version = 3;
    v3::LinearFmt weight_fmt = v3::LinearFmt::NVFP4;
    int H = 0;
    int n_taps = 5;
    std::array<int, 5> tap_layers = {19, 24, 29, 34, 39};
    std::string tap_mode = "attn_gr";
    int n_layers = 1;
    int inter_size = 0;
    int n_q = 0;
    int n_kv = 0;
    int head_dim = 0;
    double rope_theta = 10000000.0;
    int swa_window = 2048;
    int l4_ward_centroids = 1;
    int ward_window = 256;
    int ward_k = 16;
    int ring_size = 2368;
    int k_draft = 7;
    int draft_vocab_size = 32768;
    int use_copy_head = 0;
    int copy_rank = 512;
    float rms_norm_eps = 1e-6f;

    // Bound shared target embedding table (ZERO extra VRAM!)
    const __nv_bfloat16* bound_embed_tokens = nullptr;

    // Weights
    v3::LinearView tap_fuse;
    const float* tap_norm_w      = nullptr; // FP32 [H]
    const float* fusion_h_norm_w = nullptr; // FP32 [H]
    const float* fusion_e_norm_w = nullptr; // FP32 [H]
    v3::LinearView fc_fusion;               // [H, 2*H]
    const float* final_norm_w    = nullptr; // FP32 [H]
    std::vector<v3::BlockWeights> blocks;
    const int32_t* draft_vocab_ids = nullptr; // Device INT32 [V_draft]
    v3::LinearView draft_lm_head;             // [V_draft, H]
    v3::CopyHeadWeights copy_head;

    // Host copy of sorted static vocab IDs for O(log V) OOV filtering
    std::vector<int32_t> h_draft_vocab_ids;
    std::vector<int32_t> h_active_oov_ids;
    std::unordered_set<int32_t> h_active_oov_set;

    // Rolling-KV state
    int cur_pos = 0;
    int min_pos = 0;
    int n_evict_win = 0;
    int next_ward_pos = 0;
    int ward_base_win = 0;
    int max_evict_win = 0;

    // GPU Ring + Ward-16 + Tree-KV buffers
    __nv_bfloat16* dRingTapCtx   = nullptr; // [ring_size, H]
    __nv_bfloat16* dRingK        = nullptr; // [n_layers, ring_size, n_kv, HD]
    __nv_bfloat16* dRingV        = nullptr; // [n_layers, ring_size, n_kv, HD]
    __nv_bfloat16* dL4CentK      = nullptr; // [max_evict_win * ward_k, n_kv, HD]
    __nv_bfloat16* dL4CentV      = nullptr; // [max_evict_win * ward_k, n_kv, HD]
    float*         dL4CentLogCnt = nullptr; // [max_evict_win * ward_k, n_kv]

    __nv_bfloat16* dTreeK        = nullptr; // [n_layers, kMaxTreeKvSlots, n_kv, HD]
    __nv_bfloat16* dTreeV        = nullptr; // [n_layers, kMaxTreeKvSlots, n_kv, HD]
    __nv_bfloat16* dTreeHOut     = nullptr; // [kMaxTreeKvSlots, H]

    // GPU Scratch & Output buffers
    __nv_bfloat16 *dIngestTapFlat = nullptr, *dIngestCtx = nullptr, *dIngestNorm = nullptr;
    __nv_bfloat16 *dIngestK = nullptr, *dIngestV = nullptr;
    __nv_bfloat16 *dFusionIn = nullptr; // [kMaxFrontier, 2*H] (BF16 or __half)
    __nv_bfloat16 *dX = nullptr, *dNorm = nullptr, *dGOut = nullptr;
    __nv_bfloat16 *dQ = nullptr, *dKStep = nullptr, *dVStep = nullptr;
    __nv_bfloat16 *dAttnOut = nullptr, *dMid = nullptr, *dRot = nullptr;
    __nv_bfloat16 *dCopyMid = nullptr, *dCopyQ = nullptr;
    float *dAttnPm = nullptr, *dAttnPl = nullptr, *dAttnPo = nullptr;
    float *dCopyLogits = nullptr;         // [kMaxFrontier, kMaxOovTokens]
    float *dStepLogits = nullptr;         // [kMaxFrontier, V_draft + kMaxOovTokens] (for golden/debug)
    float *dHeadBlkVal = nullptr, *dHeadBlkM = nullptr, *dHeadBlkL = nullptr;
    int32_t *dHeadBlkIdx = nullptr;
    int32_t *dStepTop8Tids   = nullptr;   // [kMaxFrontier, 8]
    float   *dStepTop8Logp   = nullptr;   // [kMaxFrontier, 8]
    float   *dStepTop8Logits = nullptr;   // [kMaxFrontier, 8]
    int32_t *dActiveOovIds   = nullptr;   // [kMaxOovTokens]
    double  *dInvFreq        = nullptr;   // [HD/2]
    v3::ArStepStateDevice*  dStepState   = nullptr;
    v3::IngestStateDevice*  dIngestState = nullptr;
    v3::GpuTreeInitParams*    dGpuTreeInit    = nullptr;
    v3::GpuTree16State*       dGpuTreeState   = nullptr;
    v3::GpuTreePlanMapped*    dGpuTreePlan    = nullptr;
    v3::FastChainInitParams*  dFastChainInit  = nullptr;
    v3::FastChainDeviceState* dFastChainState = nullptr;
    v3::FastChainOutputMapped* dFastChainOut  = nullptr;
    float*                    dNvfp4SplitK    = nullptr; // [kNvfp4SplitKMaxBlks * kNvfp4SplitKMaxSK * 128]
    uint32_t*                 dNvfp4Done      = nullptr; // [256] self-resetting Split-K turnstile
    uint32_t*                 dAttnDone       = nullptr; // [kMaxFrontier * 32] self-resetting Split-8 Attn turnstile
    uint32_t*                 dPersistBar     = nullptr; // [2] CUDA-Graph-safe sense-reversing grid barrier (B1.1)
    int archb_persist_ctas = 0;                          // Max verified co-resident CTAs for 1L persistent megakernel
    int head_n_blocks = 0;

    // Zero-copy mapped host output & input structs (eliminates WDDM CE<->Compute handoff fence!)
    struct StepTop8Mapped {
        int32_t tids[v3::kMaxFrontier * v3::kTopKOut];
        float   logp[v3::kMaxFrontier * v3::kTopKOut];
        float   logits[v3::kMaxFrontier * v3::kTopKOut];
    };
    mutable StepTop8Mapped*            h_top8_mapped       = nullptr;
    mutable StepTop8Mapped*            d_top8_mapped       = nullptr;
    mutable v3::GpuTreePlanMapped*     h_tree_plan_mapped  = nullptr;
    mutable v3::GpuTreePlanMapped*     d_tree_plan_mapped  = nullptr;
    mutable v3::FastChainOutputMapped* h_chain_mapped      = nullptr;
    mutable v3::FastChainOutputMapped* d_chain_mapped      = nullptr;
    mutable v3::FastChainInitParams*   h_chain_init_mapped = nullptr;
    mutable v3::FastChainInitParams*   d_chain_init_mapped = nullptr;
    mutable v3::GpuTreeInitParams*     h_tree_init_mapped  = nullptr;
    mutable v3::GpuTreeInitParams*     d_tree_init_mapped  = nullptr;

    // Pinned host staging (zero pageable WDDM stalls!)
    struct HostIoPinned {
        v3::ArStepStateDevice step_state[8];
        v3::IngestStateDevice ingest_state[8];
        v3::GpuTreeInitParams gpu_tree_init[8];
        v3::FastChainInitParams fast_chain_init[8];
        v3::GpuTreePlanMapped tree_plan;
        v3::FastChainOutputMapped fast_chain_out;
        int32_t oov_ids[v3::kMaxOovTokens];
        int32_t top8_tids[v3::kMaxFrontier * v3::kTopKOut];
        float   top8_logp[v3::kMaxFrontier * v3::kTopKOut];
        float   top8_logits[v3::kMaxFrontier * v3::kTopKOut];
    };
    mutable HostIoPinned* h_io_pinned = nullptr;
    mutable int step_state_slot      = 0;
    mutable int ingest_state_slot    = 0;
    mutable int gpu_tree_init_slot   = 0;
    mutable int fast_chain_init_slot = 0;

    // Execution knobs & CUDA Graph caches
    bool use_cuda_graph        = true;
    bool use_tc_nvfp4          = true; // Enables Blackwell m16n8k16 Tensor Core NVFP4 for B >= 4 + TC H64-INT6 head!
    bool use_mapped_top8_d2h   = true; // Enables zero-copy mapped host Top-8 output (zero D2H cudaMemcpyAsync per step!)
    bool use_gpu_tree          = true; // Enables zero-sync GPU-resident `draft_tree_16` (`OPTC_V3_GPU_TREE=0/1`)!
    bool use_archb_fast        = true; // Enables Arch B sm_120a LDG.256 fused 1L AR + 8K/12K Head kernels (`OPTC_V3_ARCHB_FAST=0/1`)!
    bool use_archb_l2_cache    = true; // Keep 37-51 MB 1L AR weights in RTX 5090 96 MB L2 across Steps 0..7 (`OPTC_V3_ARCHB_L2_CACHE=0/1`)!
    bool use_archb_copy_fork   = true;  // Fork-join DynamicCopyHead in parallel with H64-INT6 Draft Head inside single CUDA Graph!
    bool use_archb_persistent  = false; // Track B B1.1 opt-in (`OPTC_V3_ARCHB_PERSISTENT=1`): default OFF — 6-launch CUDA Graph (0.154 ms) beats 1-CTA/SM persistent (0.639 ms) on sm_120a!
    bool use_fresh_kv          = false; // Opt-in (`OPTC_V3_FRESH_KV=1`): ctx_len=0 fresh-KV mode — keep only latest 1 anchor tap at slot 0, blocks[0] attends strictly to [0..k]!
    mutable std::array<std::array<cudaGraphExec_t, v3::kMaxFrontier + 1>, 2> step_graphs{};
    mutable std::array<std::array<cudaGraphExec_t, v3::kMaxFrontier + 1>, 2> step_graphs_logits{};
    mutable const __nv_bfloat16* step_graph_embed = nullptr;
    mutable const __nv_bfloat16* step_graph_ext_h = nullptr;
    mutable bool step_graph_tc_mode      = true;
    mutable bool step_graph_mapped_mode  = true;
    mutable bool step_graph_archb_mode   = true;
    mutable bool step_graph_l2_mode      = true;
    mutable bool step_graph_fork_mode    = true;
    mutable std::array<std::array<std::array<cudaGraphExec_t, v3::kMaxFrontier + 1>, kTreeVerifyMaxNodes>, 2> gpu_tree_graphs{};
    mutable const __nv_bfloat16* gpu_tree_graph_embed       = nullptr;
    mutable const __nv_bfloat16* gpu_tree_graph_ext_h       = nullptr;
    mutable bool                 gpu_tree_graph_tc_mode     = true;
    mutable bool                 gpu_tree_graph_mapped_plan = true;
    mutable bool                 gpu_tree_graph_archb_mode  = true;
    mutable bool                 gpu_tree_graph_l2_mode     = true;
    mutable bool                 gpu_tree_graph_fork_mode   = true;
    mutable std::array<std::array<cudaGraphExec_t, v3::kMaxFastChainDepth + 1>, 2> fast_chain_graphs{};
    mutable const __nv_bfloat16* fast_chain_graph_embed       = nullptr;
    mutable const __nv_bfloat16* fast_chain_graph_ext_h       = nullptr;
    mutable bool                 fast_chain_graph_mapped_out  = true;
    mutable bool                 fast_chain_graph_archb_mode  = true;
    mutable bool                 fast_chain_graph_l2_mode     = true;
    mutable bool                 fast_chain_graph_fork_mode   = true;
    mutable std::array<cudaGraphExec_t, v3::kMaxGraphedIngest + 1> ingest_body_graphs{};
    mutable std::array<cudaGraphExec_t, v3::kMaxGraphedIngest + 1> ingest_engine_graphs{};
    mutable const __nv_bfloat16* ingest_engine_graph_tapbuf = nullptr;

    // Aux stream & events for CUDA-Graph fork-join parallel DynamicCopyHead
    mutable cudaStream_t aux_copy_stream = nullptr;
    mutable cudaEvent_t  ev_copy_fork    = nullptr;
    mutable cudaEvent_t  ev_copy_join    = nullptr;

    std::unique_ptr<StaticVramArena> owned_arena;

    RollingKvArDrafterV3() {
        if (const char* env_gt = std::getenv("OPTC_V3_GPU_TREE")) {
            if (env_gt[0] != '\0') use_gpu_tree = (std::atoi(env_gt) != 0);
        }
        if (const char* env_ab = std::getenv("OPTC_V3_ARCHB_FAST")) {
            if (env_ab[0] != '\0') use_archb_fast = (std::atoi(env_ab) != 0);
        }
        if (const char* env_l2 = std::getenv("OPTC_V3_ARCHB_L2_CACHE")) {
            if (env_l2[0] != '\0') use_archb_l2_cache = (std::atoi(env_l2) != 0);
        }
        if (const char* env_fk = std::getenv("OPTC_V3_ARCHB_COPY_FORK")) {
            if (env_fk[0] != '\0') use_archb_copy_fork = (std::atoi(env_fk) != 0);
        }
        if (const char* env_ps = std::getenv("OPTC_V3_ARCHB_PERSISTENT")) {
            if (env_ps[0] != '\0') use_archb_persistent = (std::atoi(env_ps) != 0);
        }
        if (const char* env_fkv = std::getenv("OPTC_V3_FRESH_KV")) {
            if (env_fkv[0] != '\0') use_fresh_kv = (std::atoi(env_fkv) != 0);
        }
    }
    RollingKvArDrafterV3(const RollingKvArDrafterV3&) = delete;
    RollingKvArDrafterV3& operator=(const RollingKvArDrafterV3&) = delete;
    ~RollingKvArDrafterV3() {
        destroy_graphs();
        if (ev_copy_fork)       { cudaEventDestroy(ev_copy_fork);     ev_copy_fork = nullptr; }
        if (ev_copy_join)       { cudaEventDestroy(ev_copy_join);     ev_copy_join = nullptr; }
        if (aux_copy_stream)    { cudaStreamDestroy(aux_copy_stream); aux_copy_stream = nullptr; }
        if (h_tree_init_mapped)  { cudaFreeHost(h_tree_init_mapped);  h_tree_init_mapped = nullptr;  d_tree_init_mapped = nullptr; }
        if (h_chain_init_mapped) { cudaFreeHost(h_chain_init_mapped); h_chain_init_mapped = nullptr; d_chain_init_mapped = nullptr; }
        if (h_chain_mapped)      { cudaFreeHost(h_chain_mapped);      h_chain_mapped = nullptr;      d_chain_mapped = nullptr; }
        if (h_tree_plan_mapped)  { cudaFreeHost(h_tree_plan_mapped);  h_tree_plan_mapped = nullptr;  d_tree_plan_mapped = nullptr; }
        if (h_top8_mapped)       { cudaFreeHost(h_top8_mapped);       h_top8_mapped = nullptr;       d_top8_mapped = nullptr; }
        if (h_io_pinned)         { cudaFreeHost(h_io_pinned);         h_io_pinned = nullptr; }
    }

    void ensure_copy_fork_primitives() const {
        if (!aux_copy_stream) OPTC_CK(cudaStreamCreateWithFlags(&aux_copy_stream, cudaStreamNonBlocking));
        if (!ev_copy_fork)    OPTC_CK(cudaEventCreateWithFlags(&ev_copy_fork, cudaEventDisableTiming));
        if (!ev_copy_join)    OPTC_CK(cudaEventCreateWithFlags(&ev_copy_join, cudaEventDisableTiming));
    }

    void destroy_step_graphs() const {
        for (auto& arr : step_graphs)        for (auto& g : arr) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } }
        for (auto& arr : step_graphs_logits) for (auto& g : arr) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } }
        step_graph_embed = nullptr;
        step_graph_ext_h = nullptr;
    }

    void destroy_gpu_tree_graphs() const {
        for (auto& oov_arr : gpu_tree_graphs) {
            for (auto& row : oov_arr) {
                for (auto& g : row) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } }
            }
        }
        gpu_tree_graph_embed = nullptr;
        gpu_tree_graph_ext_h = nullptr;
    }

    void destroy_fast_chain_graphs() const {
        for (auto& oov_arr : fast_chain_graphs) {
            for (auto& g : oov_arr) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } }
        }
        fast_chain_graph_embed = nullptr;
        fast_chain_graph_ext_h = nullptr;
    }

    void destroy_ingest_graphs() const {
        for (auto& g : ingest_body_graphs)   { if (g) { cudaGraphExecDestroy(g); g = nullptr; } }
        for (auto& g : ingest_engine_graphs) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } }
        ingest_engine_graph_tapbuf = nullptr;
    }

    void destroy_graphs() const {
        destroy_step_graphs();
        destroy_gpu_tree_graphs();
        destroy_fast_chain_graphs();
        destroy_ingest_graphs();
    }

    // ---- Static `.optc` upload helpers ----
    template <typename T>
    static const T* upload_tensor(StaticVramArena& arena, OptcReader& rd, const std::string& name, bool verify) {
        auto raw = rd.read_tensor(name, verify);
        T* d_ptr = reinterpret_cast<T*>(arena.alloc_typed<uint8_t>(raw.size()));
        OPTC_CK(cudaMemcpy(d_ptr, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        return d_ptr;
    }

    static std::string resolve_linear_stem(const OptcReader& rd, const std::string& name, const char* suffix) {
        if (rd.has(name + suffix)) return name;
        const std::string ws = ".weight";
        if (name.size() > ws.size() && name.compare(name.size() - ws.size(), ws.size(), ws) == 0) {
            std::string stem = name.substr(0, name.size() - ws.size());
            if (rd.has(stem + suffix)) return stem;
        }
        return "";
    }

    static int infer_linear_out_dim(const OptcReader& rd, const std::string& name) {
        if (auto s = resolve_linear_stem(rd, name, ".q4"); !s.empty()) {
            const auto& e = rd.entry(s + ".q4");
            return static_cast<int>(e.ndim >= 3 ? e.shape[1] : e.shape[0]);
        }
        if (auto s = resolve_linear_stem(rd, name, ".qlo"); !s.empty())
            return static_cast<int>(rd.entry(s + ".qlo").shape[0]);
        if (rd.has(name))
            return static_cast<int>(rd.entry(name).shape[0]);
        throw std::runtime_error("RollingKvArDrafterV3: missing linear weight tensor: " + name);
    }

    static v3::LinearView load_linear(StaticVramArena& arena, OptcReader& rd, const std::string& name, int N, int K, bool verify) {
        v3::LinearView v;
        v.N = N; v.K = K;
        if (auto s = resolve_linear_stem(rd, name, ".q4"); !s.empty()) {
            if ((K % 16) != 0)
                throw std::runtime_error("RollingKvArDrafterV3: NVFP4 linear requires K%16==0 for " + name);
            v.fmt = v3::LinearFmt::NVFP4;
            v.nvfp4_q4 = upload_tensor<uint64_t>(arena, rd, s + ".q4", verify);
            v.nvfp4_s1 = upload_tensor<uint8_t>(arena, rd, s + ".s1", verify);
            v.nvfp4_s2 = upload_tensor<float>(arena, rd, s + ".s2", verify);
        } else if (auto s = resolve_linear_stem(rd, name, ".qlo"); !s.empty()) {
            v.fmt = v3::LinearFmt::H64_INT6;
            v.h64.N = N; v.h64.K = K;
            v.h64.qlo = upload_tensor<uint32_t>(arena, rd, s + ".qlo", verify);
            v.h64.qhi = upload_tensor<uint16_t>(arena, rd, s + ".qhi", verify);
            v.h64.sc  = upload_tensor<__half>(arena, rd, s + ".sc", verify);
        } else if (rd.has(name)) {
            v.fmt = v3::LinearFmt::BF16;
            v.bf16 = upload_tensor<__nv_bfloat16>(arena, rd, name, verify);
        } else {
            throw std::runtime_error("RollingKvArDrafterV3: missing linear weight tensor: " + name);
        }
        return v;
    }

    void allocate_runtime_buffers(StaticVramArena& arena, int max_evict_windows = 1024) {
        destroy_graphs();
        max_evict_win = (l4_ward_centroids ? std::max(1, max_evict_windows) : 0);

        dRingTapCtx = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(ring_size) * H);
        OPTC_CK(cudaMemset(dRingTapCtx, 0, static_cast<size_t>(ring_size) * H * sizeof(__nv_bfloat16)));

        const size_t ring_elems = static_cast<size_t>(n_layers) * ring_size * n_kv * head_dim;
        dRingK = arena.alloc_typed<__nv_bfloat16>(ring_elems);
        dRingV = arena.alloc_typed<__nv_bfloat16>(ring_elems);
        OPTC_CK(cudaMemset(dRingK, 0, ring_elems * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(dRingV, 0, ring_elems * sizeof(__nv_bfloat16)));

        dL4CentK = nullptr; dL4CentV = nullptr; dL4CentLogCnt = nullptr;
        if (l4_ward_centroids && max_evict_win > 0) {
            const size_t cent_slots = static_cast<size_t>(max_evict_win) * ward_k;
            dL4CentK      = arena.alloc_typed<__nv_bfloat16>(cent_slots * n_kv * head_dim);
            dL4CentV      = arena.alloc_typed<__nv_bfloat16>(cent_slots * n_kv * head_dim);
            dL4CentLogCnt = arena.alloc_typed<float>(cent_slots * n_kv);
            OPTC_CK(cudaMemset(dL4CentK,      0, cent_slots * n_kv * head_dim * sizeof(__nv_bfloat16)));
            OPTC_CK(cudaMemset(dL4CentV,      0, cent_slots * n_kv * head_dim * sizeof(__nv_bfloat16)));
            OPTC_CK(cudaMemset(dL4CentLogCnt, 0, cent_slots * n_kv * sizeof(float)));
        }

        const size_t tree_kv_elems = static_cast<size_t>(n_layers) * v3::kMaxTreeKvSlots * n_kv * head_dim;
        dTreeK    = arena.alloc_typed<__nv_bfloat16>(tree_kv_elems);
        dTreeV    = arena.alloc_typed<__nv_bfloat16>(tree_kv_elems);
        dTreeHOut = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxTreeKvSlots) * H);
        OPTC_CK(cudaMemset(dTreeK,    0, tree_kv_elems * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(dTreeV,    0, tree_kv_elems * sizeof(__nv_bfloat16)));
        OPTC_CK(cudaMemset(dTreeHOut, 0, static_cast<size_t>(v3::kMaxTreeKvSlots) * H * sizeof(__nv_bfloat16)));

        dIngestTapFlat = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxIngestChunk) * n_taps * H);
        dIngestCtx     = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxIngestChunk) * H);
        dIngestNorm    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxIngestChunk) * H);
        dIngestK       = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxIngestChunk) * n_kv * head_dim);
        dIngestV       = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxIngestChunk) * n_kv * head_dim);

        const size_t max_k = static_cast<size_t>(std::max({2 * H, inter_size, n_q * head_dim}));
        const size_t rot_elems = std::max(
            static_cast<size_t>(v3::kMaxIngestChunk) * n_taps * H,
            static_cast<size_t>(v3::kMaxFrontier) * max_k);

        dFusionIn = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxFrontier) * 2 * H);
        dX        = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxFrontier) * H);
        dNorm     = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxFrontier) * H);
        dGOut     = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxFrontier) * H);
        dQ        = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxFrontier) * n_q * head_dim);
        dKStep    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxFrontier) * n_kv * head_dim);
        dVStep    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxFrontier) * n_kv * head_dim);
        dAttnOut  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxFrontier) * n_q * head_dim);
        dMid      = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxFrontier) * inter_size);
        dRot      = arena.alloc_typed<__nv_bfloat16>(rot_elems);

        dCopyMid  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxFrontier) * std::max(1, copy_rank));
        dCopyQ    = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(v3::kMaxFrontier) * H);

        dAttnPm = arena.alloc_typed<float>(static_cast<size_t>(v3::kMaxFrontier) * n_q * v3::kAttnSplits);
        dAttnPl = arena.alloc_typed<float>(static_cast<size_t>(v3::kMaxFrontier) * n_q * v3::kAttnSplits);
        dAttnPo = arena.alloc_typed<float>(static_cast<size_t>(v3::kMaxFrontier) * n_q * v3::kAttnSplits * head_dim);

        int dev = 0, sm_count = 170;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        }
        const int head_blks_128 = std::max(1, (draft_vocab_size + 127) / 128);
        const int head_blks_32  = (draft_vocab_size <= 32768) ? std::max(1, (draft_vocab_size + 31) / 32) : 0;
        head_n_blocks = std::max({head_blks_128, head_blks_32, std::min(sm_count * 3, (draft_vocab_size + 15) / 16)});
        dHeadBlkVal = arena.alloc_typed<float>(static_cast<size_t>(v3::kMaxFrontier) * head_n_blocks * v3::kTopKOut);
        dHeadBlkIdx = arena.alloc_typed<int32_t>(static_cast<size_t>(v3::kMaxFrontier) * head_n_blocks * v3::kTopKOut);
        dHeadBlkM   = arena.alloc_typed<float>(static_cast<size_t>(v3::kMaxFrontier) * head_n_blocks);
        dHeadBlkL   = arena.alloc_typed<float>(static_cast<size_t>(v3::kMaxFrontier) * head_n_blocks);

        dCopyLogits     = arena.alloc_typed<float>(static_cast<size_t>(v3::kMaxFrontier) * v3::kMaxOovTokens);
        dStepLogits     = arena.alloc_typed<float>(static_cast<size_t>(v3::kMaxFrontier) * (draft_vocab_size + v3::kMaxOovTokens));
        dStepTop8Tids   = arena.alloc_typed<int32_t>(static_cast<size_t>(v3::kMaxFrontier) * v3::kTopKOut);
        dStepTop8Logp   = arena.alloc_typed<float>(static_cast<size_t>(v3::kMaxFrontier) * v3::kTopKOut);
        dStepTop8Logits = arena.alloc_typed<float>(static_cast<size_t>(v3::kMaxFrontier) * v3::kTopKOut);
        dActiveOovIds   = arena.alloc_typed<int32_t>(v3::kMaxOovTokens);
        OPTC_CK(cudaMemset(dActiveOovIds, 0, v3::kMaxOovTokens * sizeof(int32_t)));

        dInvFreq = arena.alloc_typed<double>(head_dim / 2);
        {
            std::vector<double> h_inv(head_dim / 2);
            for (int d = 0; d < head_dim / 2; ++d) {
                h_inv[d] = std::pow(rope_theta, -2.0 * static_cast<double>(d) / static_cast<double>(head_dim));
            }
            OPTC_CK(cudaMemcpy(dInvFreq, h_inv.data(), h_inv.size() * sizeof(double), cudaMemcpyHostToDevice));
        }
        dStepState      = arena.alloc_typed<v3::ArStepStateDevice>(1);
        dIngestState    = arena.alloc_typed<v3::IngestStateDevice>(1);
        dGpuTreeInit    = arena.alloc_typed<v3::GpuTreeInitParams>(1);
        dGpuTreeState   = arena.alloc_typed<v3::GpuTree16State>(1);
        dGpuTreePlan    = arena.alloc_typed<v3::GpuTreePlanMapped>(1);
        dFastChainInit  = arena.alloc_typed<v3::FastChainInitParams>(1);
        dFastChainState = arena.alloc_typed<v3::FastChainDeviceState>(1);
        dFastChainOut   = arena.alloc_typed<v3::FastChainOutputMapped>(1);
        OPTC_CK(cudaMemset(dStepState,      0, sizeof(v3::ArStepStateDevice)));
        OPTC_CK(cudaMemset(dIngestState,    0, sizeof(v3::IngestStateDevice)));
        OPTC_CK(cudaMemset(dGpuTreeInit,    0, sizeof(v3::GpuTreeInitParams)));
        OPTC_CK(cudaMemset(dGpuTreeState,   0, sizeof(v3::GpuTree16State)));
        OPTC_CK(cudaMemset(dGpuTreePlan,    0, sizeof(v3::GpuTreePlanMapped)));
        OPTC_CK(cudaMemset(dFastChainInit,  0, sizeof(v3::FastChainInitParams)));
        OPTC_CK(cudaMemset(dFastChainState, 0, sizeof(v3::FastChainDeviceState)));
        OPTC_CK(cudaMemset(dFastChainOut,   0, sizeof(v3::FastChainOutputMapped)));

        dNvfp4SplitK = arena.alloc_typed<float>(static_cast<size_t>(v3::kNvfp4SplitKMaxBlks) * v3::kNvfp4SplitKMaxSK * 128);
        dNvfp4Done   = arena.alloc_typed<uint32_t>(256);
        dAttnDone    = arena.alloc_typed<uint32_t>(static_cast<size_t>(v3::kMaxFrontier) * 32);
        dPersistBar  = arena.alloc_typed<uint32_t>(2);
        OPTC_CK(cudaMemset(dNvfp4Done,  0, 256 * sizeof(uint32_t)));
        OPTC_CK(cudaMemset(dAttnDone,   0, static_cast<size_t>(v3::kMaxFrontier) * 32 * sizeof(uint32_t)));
        OPTC_CK(cudaMemset(dPersistBar, 0, 2 * sizeof(uint32_t)));
        {
            int coop_supported = 0;
            if (cudaDeviceGetAttribute(&coop_supported, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess) {
                coop_supported = 0;
            }
            int max_b10 = 0, max_b20 = 0, max_b11 = 0, max_b21 = 0;
            const bool occ_ok =
                (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_b10, v3::archb::v3_archb_1l_persistent_block_kernel<1, false>, 256, 0) == cudaSuccess) &&
                (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_b20, v3::archb::v3_archb_1l_persistent_block_kernel<2, false>, 256, 0) == cudaSuccess) &&
                (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_b11, v3::archb::v3_archb_1l_persistent_block_kernel<1, true>, 256, 0) == cudaSuccess) &&
                (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_b21, v3::archb::v3_archb_1l_persistent_block_kernel<2, true>, 256, 0) == cudaSuccess);
            const int min_b = std::min({max_b10, max_b20, max_b11, max_b21});
            archb_persist_ctas = (coop_supported != 0 && occ_ok && min_b >= 1 && sm_count > 0) ? sm_count : 0;
        }

        if (!h_top8_mapped) {
            if (cudaHostAlloc(&h_top8_mapped, sizeof(StepTop8Mapped), cudaHostAllocMapped) == cudaSuccess) {
                std::memset(h_top8_mapped, 0, sizeof(StepTop8Mapped));
                if (cudaHostGetDevicePointer(&d_top8_mapped, h_top8_mapped, 0) != cudaSuccess) {
                    cudaFreeHost(h_top8_mapped);
                    h_top8_mapped = nullptr;
                    d_top8_mapped = nullptr;
                }
            }
        }
        if (!h_tree_plan_mapped) {
            if (cudaHostAlloc(&h_tree_plan_mapped, sizeof(v3::GpuTreePlanMapped), cudaHostAllocMapped) == cudaSuccess) {
                std::memset(h_tree_plan_mapped, 0, sizeof(v3::GpuTreePlanMapped));
                if (cudaHostGetDevicePointer(&d_tree_plan_mapped, h_tree_plan_mapped, 0) != cudaSuccess) {
                    cudaFreeHost(h_tree_plan_mapped);
                    h_tree_plan_mapped = nullptr;
                    d_tree_plan_mapped = nullptr;
                }
            }
        }
        if (!h_chain_mapped) {
            if (cudaHostAlloc(&h_chain_mapped, sizeof(v3::FastChainOutputMapped), cudaHostAllocMapped) == cudaSuccess) {
                std::memset(h_chain_mapped, 0, sizeof(v3::FastChainOutputMapped));
                if (cudaHostGetDevicePointer(&d_chain_mapped, h_chain_mapped, 0) != cudaSuccess) {
                    cudaFreeHost(h_chain_mapped);
                    h_chain_mapped = nullptr;
                    d_chain_mapped = nullptr;
                }
            }
        }
        if (!h_chain_init_mapped) {
            if (cudaHostAlloc(&h_chain_init_mapped, sizeof(v3::FastChainInitParams), cudaHostAllocMapped) == cudaSuccess) {
                std::memset(h_chain_init_mapped, 0, sizeof(v3::FastChainInitParams));
                if (cudaHostGetDevicePointer(&d_chain_init_mapped, h_chain_init_mapped, 0) != cudaSuccess) {
                    cudaFreeHost(h_chain_init_mapped);
                    h_chain_init_mapped = nullptr;
                    d_chain_init_mapped = nullptr;
                }
            }
        }
        if (!h_tree_init_mapped) {
            if (cudaHostAlloc(&h_tree_init_mapped, sizeof(v3::GpuTreeInitParams), cudaHostAllocMapped) == cudaSuccess) {
                std::memset(h_tree_init_mapped, 0, sizeof(v3::GpuTreeInitParams));
                if (cudaHostGetDevicePointer(&d_tree_init_mapped, h_tree_init_mapped, 0) != cudaSuccess) {
                    cudaFreeHost(h_tree_init_mapped);
                    h_tree_init_mapped = nullptr;
                    d_tree_init_mapped = nullptr;
                }
            }
        }
        if (!h_io_pinned) {
            OPTC_CK(cudaHostAlloc(&h_io_pinned, sizeof(HostIoPinned), cudaHostAllocDefault));
            std::memset(h_io_pinned, 0, sizeof(HostIoPinned));
        }
        ensure_copy_fork_primitives();
        reset(0);
    }

    // ---- Core `.optc` Loader ----
    void load_optc(StaticVramArena& arena, const std::string& path, bool verify = true, int max_evict_windows = 1024) {
        OptcReader rd(path);
        const std::string& meta = rd.metadata_json();

        auto meta_int = [&](const char* key, int fallback) -> int {
            int v = fallback;
            v3::parse_json_int_or_bool(meta, key, v);
            return v;
        };
        auto meta_double = [&](const char* key, double fallback) -> double {
            double v = fallback;
            if (detail::parse_json_double(meta, key, v)) return v;
            return fallback;
        };

        arch = "rolling_kv_ar_v3";
        detail::parse_json_string(meta, "arch", arch);
        if (arch != "rolling_kv_ar_v3") {
            throw std::runtime_error("RollingKvArDrafterV3: expected arch=='rolling_kv_ar_v3', got '" + arch + "'");
        }
        version = meta_int("version", 3);
        if (version != 3) {
            throw std::runtime_error("RollingKvArDrafterV3: expected version==3, got " + std::to_string(version));
        }

        H = meta_int("hidden_size", static_cast<int>(rd.entry("drafter.final_norm.weight").shape[0]));
        n_taps = meta_int("n_taps", 5);
        if (n_taps < 1 || n_taps > 5) {
            throw std::runtime_error("RollingKvArDrafterV3: unsupported n_taps=" + std::to_string(n_taps));
        }
        int64_t parsed_tl[5] = {19, 24, 29, 34, 39};
        if (detail::parse_json_int64_array(meta, "tap_layers", parsed_tl, static_cast<size_t>(n_taps))) {
            for (int i = 0; i < n_taps; ++i) tap_layers[i] = static_cast<int>(parsed_tl[i]);
        }
        tap_mode = "attn_gr";
        detail::parse_json_string(meta, "tap_mode", tap_mode);

        int counted_layers = 0;
        while (rd.has("drafter.blocks." + std::to_string(counted_layers) + ".attn_norm.weight")) {
            ++counted_layers;
        }
        n_layers = meta_int("n_layers", counted_layers);
        if (n_layers < 1 || n_layers > counted_layers) {
            throw std::runtime_error("RollingKvArDrafterV3: invalid n_layers=" + std::to_string(n_layers));
        }

        head_dim = meta_int("head_dim", static_cast<int>(rd.entry("drafter.blocks.0.q_norm.weight").shape[0]));
        const int q_out = infer_linear_out_dim(rd, "drafter.blocks.0.q_proj.weight");
        const int k_out = infer_linear_out_dim(rd, "drafter.blocks.0.k_proj.weight");
        const int g_out = infer_linear_out_dim(rd, "drafter.blocks.0.gate_proj.weight");
        n_q        = meta_int("n_q_heads",  q_out / head_dim);
        n_kv       = meta_int("n_kv_heads", k_out / head_dim);
        inter_size = meta_int("inter_size", g_out);
        if (n_q <= 0 || n_kv <= 0 || (n_q % n_kv) != 0 || n_q * head_dim != q_out || n_kv * head_dim != k_out) {
            throw std::runtime_error("RollingKvArDrafterV3: inconsistent head/MLP geometry in " + path);
        }

        rope_theta        = meta_double("rope_theta", 10000000.0);
        swa_window        = meta_int("swa_window", 2048);
        l4_ward_centroids = meta_int("l4_ward_centroids", 1) ? 1 : 0;
        ward_window       = meta_int("ward_window", 256);
        ward_k            = meta_int("ward_k", 16);
        const int def_ring = swa_window + (l4_ward_centroids ? ward_window : 0) + 64;
        ring_size         = meta_int("ring_size", def_ring);
        k_draft           = meta_int("k_draft", 7);
        draft_vocab_size  = meta_int("draft_vocab_size", static_cast<int>(rd.entry("drafter.draft_vocab_ids").shape[0]));
        rms_norm_eps      = static_cast<float>(meta_double("rms_norm_eps", 1e-6));

        // Upload weights
        tap_fuse        = load_linear(arena, rd, "drafter.tap_fuse.weight", H, n_taps * H, verify);
        tap_norm_w      = upload_tensor<float>(arena, rd, "drafter.tap_norm.weight", verify);
        fusion_h_norm_w = upload_tensor<float>(arena, rd, "drafter.fusion_h_norm.weight", verify);
        fusion_e_norm_w = upload_tensor<float>(arena, rd, "drafter.fusion_e_norm.weight", verify);
        fc_fusion       = load_linear(arena, rd, "drafter.fc_fusion.weight", H, 2 * H, verify);
        final_norm_w    = upload_tensor<float>(arena, rd, "drafter.final_norm.weight", verify);

        blocks.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            const std::string p = "drafter.blocks." + std::to_string(i);
            auto& b = blocks[i];
            b.attn_norm = upload_tensor<float>(arena, rd, p + ".attn_norm.weight", verify);
            b.q_norm    = upload_tensor<float>(arena, rd, p + ".q_norm.weight", verify);
            b.k_norm    = upload_tensor<float>(arena, rd, p + ".k_norm.weight", verify);
            b.mlp_norm  = upload_tensor<float>(arena, rd, p + ".mlp_norm.weight", verify);
            b.q_proj    = load_linear(arena, rd, p + ".q_proj.weight", n_q * head_dim, H, verify);
            b.k_proj    = load_linear(arena, rd, p + ".k_proj.weight", n_kv * head_dim, H, verify);
            b.v_proj    = load_linear(arena, rd, p + ".v_proj.weight", n_kv * head_dim, H, verify);
            b.o_proj    = load_linear(arena, rd, p + ".o_proj.weight", H, n_q * head_dim, verify);
            b.gate_proj = load_linear(arena, rd, p + ".gate_proj.weight", inter_size, H, verify);
            b.up_proj   = load_linear(arena, rd, p + ".up_proj.weight", inter_size, H, verify);
            b.down_proj = load_linear(arena, rd, p + ".down_proj.weight", H, inter_size, verify);
        }
        weight_fmt = blocks[0].q_proj.fmt;

        // Upload draft_vocab_ids AND keep sorted host copy for fast OOV lookup
        {
            auto raw_vids = rd.read_tensor("drafter.draft_vocab_ids", verify);
            int32_t* d_vids = reinterpret_cast<int32_t*>(arena.alloc_typed<uint8_t>(raw_vids.size()));
            OPTC_CK(cudaMemcpy(d_vids, raw_vids.data(), raw_vids.size(), cudaMemcpyHostToDevice));
            draft_vocab_ids = d_vids;
            h_draft_vocab_ids.resize(draft_vocab_size);
            std::memcpy(h_draft_vocab_ids.data(), raw_vids.data(), static_cast<size_t>(draft_vocab_size) * sizeof(int32_t));
        }
        draft_lm_head = load_linear(arena, rd, "drafter.draft_lm_head.weight", draft_vocab_size, H, verify);

        // Optional DynamicCopyHead
        copy_head = v3::CopyHeadWeights{};
        const bool has_copy = rd.has("drafter.copy_head.w_down.weight");
        use_copy_head = meta_int("use_copy_head", has_copy ? 1 : 0) && has_copy ? 1 : 0;
        if (use_copy_head) {
            copy_rank = meta_int("copy_rank", static_cast<int>(rd.entry("drafter.copy_head.w_down.weight").shape[0]));
            copy_head.enabled    = true;
            copy_head.rank       = copy_rank;
            copy_head.w_down     = upload_tensor<__nv_bfloat16>(arena, rd, "drafter.copy_head.w_down.weight", verify);
            copy_head.w_up       = upload_tensor<__nv_bfloat16>(arena, rd, "drafter.copy_head.w_up.weight", verify);
            copy_head.copy_scale = upload_tensor<float>(arena, rd, "drafter.copy_head.copy_scale", verify);
            copy_head.copy_bias  = upload_tensor<float>(arena, rd, "drafter.copy_head.copy_bias", verify);
        } else {
            copy_rank = 0;
        }

        allocate_runtime_buffers(arena, max_evict_windows);
    }

    // Ergonomic standalone loader binding target's shared `embed_tokens_gpu` (zero extra VRAM for embeddings!)
    void load(const std::string& path, const __nv_bfloat16* embed_tokens_gpu, int max_ctx = 8192, bool verify = true) {
        OptcReader rd(path);
        const size_t file_bytes = static_cast<size_t>(rd.header().total_file_bytes);
        const int max_evict_windows = std::max(16, (max_ctx + 255) / 256);
        const size_t extra = (64ULL << 20) + static_cast<size_t>(max_evict_windows) * 65536ULL;
        owned_arena = std::make_unique<StaticVramArena>(file_bytes + extra);
        load_optc(*owned_arena, path, verify, max_evict_windows);
        bound_embed_tokens = embed_tokens_gpu;
    }

    // Engine-attached loader mirroring `RollingKvDrafterV2::load_optc(OptcEngine&, ...)`
    void load_optc(OptcEngine& eng, const std::string& path, bool verify = true, int max_evict_windows = 1024) {
        load_optc(eng.rt.arena, path, verify, max_evict_windows);
        if (H != eng.rt.shape.hidden_size) {
            throw std::runtime_error("RollingKvArDrafterV3: hidden_size mismatch with OptcEngine");
        }
        bound_embed_tokens = eng.embed_tokens;
        eng.tap_capture_all_prefill = true;
        eng.set_tap_config(tap_layers, tap_mode == "attn_gr");
        eng.enable_drafter_taps(512);
    }

    // ---- State & Per-Session OOV Table Management ----
    void reset(int min_pos_ = 0) {
        min_pos = std::max(0, min_pos_);
        cur_pos = min_pos;
        n_evict_win = 0;
        next_ward_pos = ((min_pos + ward_window - 1) / ward_window) * ward_window;
        ward_base_win = (ward_window > 0) ? (next_ward_pos / ward_window) : 0;
        clear_oov();
    }

    void rollback_to(int pos) {
        cur_pos = std::max(min_pos, pos);
        if (l4_ward_centroids && ward_window > 0) {
            const int evict_end = (cur_pos > swa_window)
                ? ((cur_pos - swa_window) / ward_window) * ward_window
                : 0;
            const int base_pos = ward_base_win * ward_window;
            const int keep_win = (evict_end > base_pos) ? ((evict_end - base_pos) / ward_window) : 0;
            if (keep_win < n_evict_win) {
                n_evict_win = keep_win;
                next_ward_pos = base_pos + n_evict_win * ward_window;
            }
        }
    }

    void clear_oov() {
        h_active_oov_ids.clear();
        h_active_oov_set.clear();
    }

    int active_oov_count() const {
        return copy_head.enabled ? static_cast<int>(h_active_oov_ids.size()) : 0;
    }

    bool is_static_vocab_token(int32_t token_id) const {
        return std::binary_search(h_draft_vocab_ids.begin(), h_draft_vocab_ids.end(), token_id);
    }

    void upload_active_oov_async(cudaStream_t stream) const {
        if (!copy_head.enabled || h_active_oov_ids.empty()) return;
        const size_t n = h_active_oov_ids.size();
        std::memcpy(h_io_pinned->oov_ids, h_active_oov_ids.data(), n * sizeof(int32_t));
        OPTC_CK(cudaMemcpyAsync(dActiveOovIds, h_io_pinned->oov_ids, n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    // Populates per-session `active_oov_ids[<= 512]` from prompt / generated tokens not in the 32K base vocab!
    void observe_tokens(const int32_t* token_ids, int count, cudaStream_t stream) {
        if (!copy_head.enabled || token_ids == nullptr || count <= 0) return;
        bool changed = false;
        for (int i = 0; i < count; ++i) {
            const int32_t tid = token_ids[i];
            if (tid < 0 || is_static_vocab_token(tid)) continue;
            if (h_active_oov_set.find(tid) != h_active_oov_set.end()) continue;
            if (static_cast<int>(h_active_oov_ids.size()) >= v3::kMaxOovTokens) {
                // Evict oldest OOV token to keep most-recent 512 OOV tokens
                h_active_oov_set.erase(h_active_oov_ids.front());
                h_active_oov_ids.erase(h_active_oov_ids.begin());
            }
            h_active_oov_ids.push_back(tid);
            h_active_oov_set.insert(tid);
            changed = true;
        }
        if (changed) upload_active_oov_async(stream);
    }

    void set_active_oov_ids(const std::vector<int32_t>& oov_ids, cudaStream_t stream) {
        clear_oov();
        if (!copy_head.enabled || oov_ids.empty()) return;
        const int lim = std::min(static_cast<int>(oov_ids.size()), v3::kMaxOovTokens);
        for (int i = 0; i < lim; ++i) {
            const int32_t tid = oov_ids[i];
            if (tid >= 0 && h_active_oov_set.insert(tid).second) {
                h_active_oov_ids.push_back(tid);
            }
        }
        upload_active_oov_async(stream);
    }

    // ---- Context Tap Ingestion (Updates BOTH `dRingTapCtx` AND per-layer `dRingK/dRingV` + Ward-16!) ----
    void enqueue_ingest_body(const __nv_bfloat16* chunk_taps, int tc, const v3::IngestStateDevice* dev_st, int base_pos_arg, cudaStream_t stream) const {
        const int norm_h_threads = std::min(256, std::max(32, ((H + 31) / 32) * 32));
        const int hd_threads = std::min(256, std::max(32, ((head_dim + 31) / 32) * 32));
        const size_t layer_ring_stride = static_cast<size_t>(ring_size) * n_kv * head_dim;

        v3::launch_v3_linear_general(tap_fuse, chunk_taps, dRot, dIngestCtx, tc, use_tc_nvfp4, stream, false);
        v3::v3_tap_norm_scatter_ring_kernel<<<tc, norm_h_threads, 0, stream>>>(
            dIngestCtx, tap_norm_w, dRingTapCtx, dev_st, base_pos_arg, tc, H, ring_size, rms_norm_eps);

        for (int l = 0; l < n_layers; ++l) {
            const auto& b = blocks[l];
            const bool kv_nvfp4 = (b.k_proj.fmt == v3::LinearFmt::NVFP4 && b.v_proj.fmt == v3::LinearFmt::NVFP4);
            if (kv_nvfp4) {
                v3::v3_rmsnorm_fp16_kernel<<<tc, norm_h_threads, 0, stream>>>(
                    dIngestCtx, b.attn_norm, reinterpret_cast<__half*>(dRot), tc, H, rms_norm_eps);
                v3::launch_v3_nvfp4_linear<false>(reinterpret_cast<const __half*>(dRot), b.k_proj, dIngestK, tc, use_tc_nvfp4, stream, dNvfp4SplitK, dNvfp4Done);
                v3::launch_v3_nvfp4_linear<false>(reinterpret_cast<const __half*>(dRot), b.v_proj, dIngestV, tc, use_tc_nvfp4, stream, dNvfp4SplitK, dNvfp4Done);
            } else {
                v3::v3_rmsnorm_bf16_kernel<<<tc, norm_h_threads, 0, stream>>>(
                    dIngestCtx, b.attn_norm, dIngestNorm, tc, H, rms_norm_eps);
                v3::launch_v3_linear_general(b.k_proj, dIngestNorm, dRot, dIngestK, tc, use_tc_nvfp4, stream, false);
                v3::launch_v3_linear_general(b.v_proj, dIngestNorm, dRot, dIngestV, tc, use_tc_nvfp4, stream, false);
            }
            __nv_bfloat16* lRingK = dRingK + static_cast<size_t>(l) * layer_ring_stride;
            __nv_bfloat16* lRingV = dRingV + static_cast<size_t>(l) * layer_ring_stride;
            v3::v3_knorm_rope_scatter_ring_kernel<<<dim3(n_kv, tc), hd_threads, 0, stream>>>(
                dIngestK, dIngestV, b.k_norm, dInvFreq, lRingK, lRingV,
                dev_st, base_pos_arg, tc, n_kv, head_dim, ring_size, rms_norm_eps);
        }
    }

    void upload_ingest_state_async(int base_pos, int tap_T, int n_take, int row_offset, cudaStream_t stream) const {
        auto& ist = h_io_pinned->ingest_state[ingest_state_slot];
        ingest_state_slot = (ingest_state_slot + 1) & 7;
        ist.base_pos = base_pos;
        ist.tap_T = tap_T;
        ist.n_take = n_take;
        ist.row_offset = row_offset;
        OPTC_CK(cudaMemcpyAsync(dIngestState, &ist, sizeof(v3::IngestStateDevice), cudaMemcpyHostToDevice, stream));
    }

    void capture_ingest_body_graph(int tc, cudaStream_t stream) const {
        if (tc < 1 || tc > v3::kMaxGraphedIngest) return;
        if (ingest_body_graphs[tc]) { cudaGraphExecDestroy(ingest_body_graphs[tc]); ingest_body_graphs[tc] = nullptr; }
        OPTC_CK(cudaStreamSynchronize(stream));
        cudaGraph_t graph = nullptr;
        OPTC_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        enqueue_ingest_body(dIngestTapFlat, tc, dIngestState, 0, stream);
        OPTC_CK(cudaStreamEndCapture(stream, &graph));
        OPTC_CK(cudaGraphInstantiate(&ingest_body_graphs[tc], graph, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(graph));
        OPTC_CK(cudaStreamSynchronize(stream));
    }

    void ingest_taps(const __nv_bfloat16* d_taps, int T, cudaStream_t stream) {
        if (T <= 0) return;
        if (use_fresh_kv) {
            // Fresh-KV (`ctx_len=0`) mode: reset rolling KV to position 0 (preserving session OOV table)
            // and ingest ONLY the latest 1 anchor tap into dRingTapCtx[0].
            const __nv_bfloat16* last_tap = d_taps + static_cast<size_t>(T - 1) * n_taps * H;
            min_pos = 0;
            cur_pos = 0;
            n_evict_win = 0;
            next_ward_pos = 0;
            ward_base_win = 0;
            if (use_cuda_graph && v3::kMaxGraphedIngest >= 1) {
                if (last_tap != dIngestTapFlat) {
                    OPTC_CK(cudaMemcpyAsync(
                        dIngestTapFlat, last_tap,
                        static_cast<size_t>(n_taps) * H * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream));
                }
                upload_ingest_state_async(0, 1, 1, 0, stream);
                if (!ingest_body_graphs[1]) capture_ingest_body_graph(1, stream);
                OPTC_CK(cudaGraphLaunch(ingest_body_graphs[1], stream));
            } else {
                enqueue_ingest_body(last_tap, 1, nullptr, 0, stream);
            }
            cur_pos = 1;
            return;
        }
        int off = 0;
        while (off < T) {
            int tc = std::min({v3::kMaxIngestChunk, ring_size, T - off});
            if (l4_ward_centroids && ward_window > 0) {
                const int next_trigger = next_ward_pos + ward_window + swa_window;
                if (cur_pos < next_trigger && cur_pos + tc > next_trigger) tc = next_trigger - cur_pos;
            }
            const __nv_bfloat16* chunk_taps = d_taps + static_cast<size_t>(off) * n_taps * H;
            if (use_cuda_graph && tc <= v3::kMaxGraphedIngest) {
                if (chunk_taps != dIngestTapFlat) {
                    OPTC_CK(cudaMemcpyAsync(
                        dIngestTapFlat, chunk_taps,
                        static_cast<size_t>(tc) * n_taps * H * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream));
                }
                upload_ingest_state_async(cur_pos, tc, tc, 0, stream);
                if (!ingest_body_graphs[tc]) capture_ingest_body_graph(tc, stream);
                OPTC_CK(cudaGraphLaunch(ingest_body_graphs[tc], stream));
            } else {
                enqueue_ingest_body(chunk_taps, tc, nullptr, cur_pos, stream);
            }
            cur_pos += tc;
            off += tc;
            if (l4_ward_centroids && ward_window > 0) {
                while (cur_pos - swa_window >= next_ward_pos + ward_window) {
                    evict_next_l4_ward_window(stream);
                }
            }
        }
    }

    // Gather contiguous engine taps [row_offset .. row_offset + n_take - 1] from `dTapBuf[n_taps, tap_T, H]`
    // into `dIngestTapFlat[n_take, n_taps, H]` on `stream` (e.g. st_main BEFORE commit overwrites dTapBuf!).
    void gather_engine_taps_flat(const __nv_bfloat16* dTapBuf, int tap_T, int n_take, cudaStream_t stream, int row_offset = 0) const {
        if (n_take <= 0) return;
        if (n_take > v3::kMaxIngestChunk) {
            throw std::invalid_argument("RollingKvArDrafterV3::gather_engine_taps_flat: n_take exceeds kMaxIngestChunk");
        }
        const int tot = n_take * n_taps * H;
        v3::v3_gather_engine_taps_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            dTapBuf + static_cast<size_t>(row_offset) * H, dIngestTapFlat, nullptr, tap_T, n_take, n_taps, H);
    }

    void ingest_taps_from_engine(const __nv_bfloat16* dTapBuf, int tap_T, int n_take, cudaStream_t stream) {
        if (n_take <= 0) return;
        if (use_fresh_kv) {
            gather_engine_taps_flat(dTapBuf, tap_T, 1, stream, n_take - 1);
            ingest_taps(dIngestTapFlat, 1, stream);
            return;
        }
        int done = 0;
        while (done < n_take) {
            const int c = std::min(v3::kMaxIngestChunk, n_take - done);
            gather_engine_taps_flat(dTapBuf, tap_T, c, stream, done);
            ingest_taps(dIngestTapFlat, c, stream);
            done += c;
        }
    }

    // ---- Arch B Fast-Path Eligibility Check (100% backward-compatible with 2L 32K checkpoints!) ----
    static bool ptr_aligned_32(const void* p) noexcept {
        return (reinterpret_cast<uintptr_t>(p) & 31u) == 0u;
    }

    bool can_use_archb_fast(int B) const {
        if (!use_archb_fast) return false;
        if (B != 1 && B != 2) return false;
        if (H != 2048 || head_dim != 128) return false;
        if (n_q <= 0 || n_kv <= 0 || (n_q % n_kv) != 0 || (n_q * head_dim) != 2048) return false;
        if (((n_q + 2 * n_kv) * head_dim) % 8 != 0) return false;
        if (inter_size <= 0 || (inter_size % 2048) != 0) return false;
        if (fc_fusion.fmt != v3::LinearFmt::NVFP4 || fc_fusion.N != 2048 || fc_fusion.K != 4096) return false;
        if (!ptr_aligned_32(fc_fusion.nvfp4_q4) || !ptr_aligned_32(dX) || !ptr_aligned_32(dRot) || !ptr_aligned_32(dMid)) return false;
        for (int l = 0; l < n_layers; ++l) {
            const auto& bk = blocks[l];
            if (bk.q_proj.fmt != v3::LinearFmt::NVFP4 || bk.k_proj.fmt != v3::LinearFmt::NVFP4 ||
                bk.v_proj.fmt != v3::LinearFmt::NVFP4 || bk.o_proj.fmt != v3::LinearFmt::NVFP4 ||
                bk.gate_proj.fmt != v3::LinearFmt::NVFP4 || bk.up_proj.fmt != v3::LinearFmt::NVFP4 ||
                bk.down_proj.fmt != v3::LinearFmt::NVFP4) {
                return false;
            }
            if (!ptr_aligned_32(bk.q_proj.nvfp4_q4) || !ptr_aligned_32(bk.k_proj.nvfp4_q4) ||
                !ptr_aligned_32(bk.v_proj.nvfp4_q4) || !ptr_aligned_32(bk.o_proj.nvfp4_q4) ||
                !ptr_aligned_32(bk.gate_proj.nvfp4_q4) || !ptr_aligned_32(bk.up_proj.nvfp4_q4) ||
                !ptr_aligned_32(bk.down_proj.nvfp4_q4)) {
                return false;
            }
        }
        return true;
    }

    bool can_use_archb_head() const {
        return (draft_lm_head.fmt == v3::LinearFmt::H64_INT6) &&
               (H == 2048) &&
               (draft_vocab_size > 0 && draft_vocab_size <= 32768) &&
               ptr_aligned_32(draft_lm_head.h64.qlo) &&
               ((reinterpret_cast<uintptr_t>(draft_lm_head.h64.qhi) & 15u) == 0u);
    }

    bool can_use_archb_1l_persistent() const {
        return use_archb_persistent &&
               (n_layers == 1) &&
               (archb_persist_ctas > 0) &&
               (dPersistBar != nullptr) &&
               ((inter_size % 8) == 0) &&
               ((inter_size % 2048) == 0);
    }

    // ---- Arch B Blackwell sm_120a Fused 1L/2L AR Step Body (`B in {1, 2}`) ----
    template <int TILE_B, bool L2_EVICT, bool WRITE_LOGITS, bool IS_CHAIN>
    void enqueue_step_ar_archb_impl(
        int B,
        const __nv_bfloat16* d_embed_table,
        const __nv_bfloat16* d_ext_h_prev,
        cudaStream_t stream,
        bool force_vram_top8,
        bool run_copy_head,
        int chain_step_idx,
        v3::FastChainOutputMapped* chain_out_dst
    ) const {
        const size_t layer_ring_stride = static_cast<size_t>(ring_size) * n_kv * head_dim;
        const size_t layer_tree_stride = static_cast<size_t>(v3::kMaxTreeKvSlots) * n_kv * head_dim;

        if (can_use_archb_1l_persistent()) {
            // Track B Rank 3 (B1.1): Single-Launch 1L Persistent Megakernel (cooperative launch guarantees forward progress!)
            const auto& bk = blocks[0];
            int use_ward = (l4_ward_centroids != 0) ? 1 : 0;
            const __nv_bfloat16* cent_k = use_ward ? dL4CentK : nullptr;
            const __nv_bfloat16* cent_v = use_ward ? dL4CentV : nullptr;
            const float* cent_lc        = use_ward ? dL4CentLogCnt : nullptr;
            __half* rot_h = reinterpret_cast<__half*>(dRot);
            __half* mid_h = reinterpret_cast<__half*>(dMid);
            int b_arg = B, nq_arg = n_q, nkv_arg = n_kv, inter_arg = inter_size, ring_arg = ring_size;
            float eps_arg = rms_norm_eps;
            void* k_args[] = {
                (void*)&dRingTapCtx, (void*)&dTreeHOut, (void*)&d_ext_h_prev, (void*)&d_embed_table,
                (void*)&fusion_h_norm_w, (void*)&fusion_e_norm_w,
                (void*)&fc_fusion.nvfp4_q4, (void*)&fc_fusion.nvfp4_s1, (void*)&fc_fusion.nvfp4_s2,
                (void*)&bk.attn_norm,
                (void*)&bk.q_proj.nvfp4_q4, (void*)&bk.q_proj.nvfp4_s1, (void*)&bk.q_proj.nvfp4_s2,
                (void*)&bk.k_proj.nvfp4_q4, (void*)&bk.k_proj.nvfp4_s1, (void*)&bk.k_proj.nvfp4_s2,
                (void*)&bk.v_proj.nvfp4_q4, (void*)&bk.v_proj.nvfp4_s1, (void*)&bk.v_proj.nvfp4_s2,
                (void*)&bk.q_norm, (void*)&bk.k_norm, (void*)&dInvFreq,
                (void*)&dRingK, (void*)&dRingV, (void*)&dTreeK, (void*)&dTreeV,
                (void*)&cent_k, (void*)&cent_v, (void*)&cent_lc,
                (void*)&bk.o_proj.nvfp4_q4, (void*)&bk.o_proj.nvfp4_s1, (void*)&bk.o_proj.nvfp4_s2,
                (void*)&bk.mlp_norm,
                (void*)&bk.gate_proj.nvfp4_q4, (void*)&bk.gate_proj.nvfp4_s1, (void*)&bk.gate_proj.nvfp4_s2,
                (void*)&bk.up_proj.nvfp4_q4,   (void*)&bk.up_proj.nvfp4_s1,   (void*)&bk.up_proj.nvfp4_s2,
                (void*)&bk.down_proj.nvfp4_q4, (void*)&bk.down_proj.nvfp4_s1, (void*)&bk.down_proj.nvfp4_s2,
                (void*)&dStepState, (void*)&dX, (void*)&dQ, (void*)&dKStep, (void*)&dVStep,
                (void*)&dAttnPm, (void*)&dAttnPl, (void*)&dAttnPo, (void*)&dAttnDone,
                (void*)&rot_h, (void*)&mid_h, (void*)&dPersistBar,
                (void*)&b_arg, (void*)&nq_arg, (void*)&nkv_arg, (void*)&inter_arg, (void*)&ring_arg,
                (void*)&use_ward, (void*)&eps_arg
            };
            OPTC_CK(cudaLaunchCooperativeKernel(
                (void*)v3::archb::v3_archb_1l_persistent_block_kernel<TILE_B, L2_EVICT>,
                dim3(static_cast<unsigned>(archb_persist_ctas)), dim3(256), k_args, 0, stream));
        } else {
        // 1) Fused EAGLE-3 Input Norm [h_prev || embed[tok]] + NVFP4 `fc_fusion` (256 CTAs x 256T)
        v3::archb::v3_archb_fuse_fc_ldg256_kernel<TILE_B, L2_EVICT><<<256, 256, 0, stream>>>(
            dRingTapCtx, dTreeHOut, d_ext_h_prev, d_embed_table,
            fusion_h_norm_w, fusion_e_norm_w,
            fc_fusion.nvfp4_q4, fc_fusion.nvfp4_s1, fc_fusion.nvfp4_s2,
            dStepState, dX, B, ring_size, rms_norm_eps);

        // 2) AR Transformer blocks 0 .. n_layers - 1 (5 kernels/layer instead of 9!)
        const int N_q   = n_q * head_dim;
        const int N_kv  = n_kv * head_dim;
        const int N_qkv = N_q + 2 * N_kv;
        for (int l = 0; l < n_layers; ++l) {
            const auto& bk = blocks[l];
            __nv_bfloat16* lTreeK       = dTreeK + static_cast<size_t>(l) * layer_tree_stride;
            __nv_bfloat16* lTreeV       = dTreeV + static_cast<size_t>(l) * layer_tree_stride;
            const __nv_bfloat16* lRingK = dRingK + static_cast<size_t>(l) * layer_ring_stride;
            const __nv_bfloat16* lRingV = dRingV + static_cast<size_t>(l) * layer_ring_stride;
            const int use_ward          = (l == n_layers - 1 && l4_ward_centroids != 0) ? 1 : 0;

            // 2a) Fused Attn RMSNorm + QKV NVFP4 LDG.256
            v3::archb::v3_archb_norm_qkv_ldg256_kernel<TILE_B, L2_EVICT><<<N_qkv / 8, 256, 0, stream>>>(
                dX, bk.attn_norm,
                bk.q_proj.nvfp4_q4, bk.q_proj.nvfp4_s1, bk.q_proj.nvfp4_s2,
                bk.k_proj.nvfp4_q4, bk.k_proj.nvfp4_s1, bk.k_proj.nvfp4_s2,
                bk.v_proj.nvfp4_q4, bk.v_proj.nvfp4_s1, bk.v_proj.nvfp4_s2,
                dQ, dKStep, dVStep, dStepState, B, N_q, N_kv, N_kv, rms_norm_eps);

            // 2b) Fused QK-RMSNorm + NeoX RoPE + TreeK/TreeV Scatter + 1-Launch Split-8 Turnstile Attention -> FP16 dRot
            v3::archb::v3_archb_qknorm_rope_attn_hd128_kernel<<<dim3(n_q, B, 8), 128, 0, stream>>>(
                dQ, dKStep, dVStep, bk.q_norm, bk.k_norm, dInvFreq,
                lRingK, lRingV, lTreeK, lTreeV,
                use_ward ? dL4CentK : nullptr,
                use_ward ? dL4CentV : nullptr,
                use_ward ? dL4CentLogCnt : nullptr,
                dStepState, dAttnPm, dAttnPl, dAttnPo, dAttnDone,
                reinterpret_cast<__half*>(dRot),
                B, n_q, n_kv, ring_size, use_ward, rms_norm_eps);

            // 2c) Zero-SMEM L1-cached LDG.256 o_proj + residual (512 CTAs x 128T)
            v3::archb::v3_archb_nvfp4_linear_ldg256_kernel<TILE_B, true, L2_EVICT><<<512, 128, 0, stream>>>(
                reinterpret_cast<const __half*>(dRot),
                bk.o_proj.nvfp4_q4, bk.o_proj.nvfp4_s1, bk.o_proj.nvfp4_s2,
                dX, B, 2048, 2048, dStepState);

            // 2d) Fused MLP RMSNorm + Gate + Up + SwiGLU LDG.256
            v3::archb::v3_archb_norm_gu_swiglu_ldg256_kernel<TILE_B, L2_EVICT><<<inter_size / 8, 256, 0, stream>>>(
                dX, bk.mlp_norm,
                bk.gate_proj.nvfp4_q4, bk.gate_proj.nvfp4_s1, bk.gate_proj.nvfp4_s2,
                bk.up_proj.nvfp4_q4,   bk.up_proj.nvfp4_s1,   bk.up_proj.nvfp4_s2,
                reinterpret_cast<__half*>(dMid), dStepState, B, inter_size, rms_norm_eps);

            // 2e) Zero-SMEM L1-cached LDG.256 down_proj + residual (512 CTAs x 128T)
            v3::archb::v3_archb_nvfp4_linear_ldg256_kernel<TILE_B, true, L2_EVICT><<<512, 128, 0, stream>>>(
                reinterpret_cast<const __half*>(dMid),
                bk.down_proj.nvfp4_q4, bk.down_proj.nvfp4_s1, bk.down_proj.nvfp4_s2,
                dX, B, 2048, inter_size, dStepState);
        }
        }

        // 3) Draft Head + Optional DynamicCopyHead (parallel CUDA-Graph fork-join when enabled & n_oov > 0!)
        //    SS-3 / NEW#4 fix: `v3_archb_merge_top8_kernel<IS_CHAIN, 4>` supports up to 1024 blocks (V_draft <= 32768),
        //    enabling `fast_head` + `fork_copy` for `v32k` checkpoints under BOTH Tree and FastChain!
        const int V_stride = draft_vocab_size + v3::kMaxOovTokens;
        const bool fast_head = can_use_archb_head();
        const bool fast_copy = run_copy_head && copy_head.enabled &&
                               ((copy_head.rank % 512) == 0) &&
                               ptr_aligned_32(copy_head.w_down) &&
                               ptr_aligned_32(copy_head.w_up) &&
                               ptr_aligned_32(d_embed_table);
        const bool fork_copy = fast_head && fast_copy && use_archb_copy_fork;

        if (fork_copy) {
            ensure_copy_fork_primitives();
            OPTC_CK(cudaEventRecord(ev_copy_fork, stream));
            OPTC_CK(cudaStreamWaitEvent(aux_copy_stream, ev_copy_fork, 0));
        }

        int eff_head_n_blocks = 0;
        float* y_ptr = WRITE_LOGITS ? dStepLogits : nullptr;
        if (fast_head) {
            eff_head_n_blocks = (draft_vocab_size + 31) / 32;
            v3::archb::v3_archb_h64_int6_head_ldg256_kernel<TILE_B, WRITE_LOGITS, L2_EVICT><<<eff_head_n_blocks, 256, 0, stream>>>(
                dX, final_norm_w, dTreeHOut, dGOut,
                draft_lm_head.h64.qlo, draft_lm_head.h64.qhi, draft_lm_head.h64.sc,
                dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL, y_ptr,
                dStepState, B, draft_vocab_size, V_stride, rms_norm_eps);
        } else {
            const bool is_h64_head = (draft_lm_head.fmt == v3::LinearFmt::H64_INT6 && (H & 63) == 0);
            if (is_h64_head) {
                v3::v3_save_hout_final_norm_kernel<true><<<B, 256, 0, stream>>>(
                    dX, final_norm_w, dStepState, dTreeHOut, dGOut, reinterpret_cast<__half*>(dRot), B, H, rms_norm_eps);
                const int head_blks_128 = std::max(1, (draft_vocab_size + 127) / 128);
                eff_head_n_blocks = head_blks_128;
                if constexpr (TILE_B == 1) {
                    v3::v3_h64_int6_head_b1_u4_top8_lse_kernel<WRITE_LOGITS><<<head_blks_128, 256, 0, stream>>>(
                        reinterpret_cast<const __half*>(dRot),
                        draft_lm_head.h64.qlo, draft_lm_head.h64.qhi, draft_lm_head.h64.sc,
                        dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL, y_ptr, draft_vocab_size, H, V_stride, dStepState);
                } else {
                    v3::v3_h64_int6_head_tc_top8_lse_kernel<WRITE_LOGITS><<<head_blks_128, 256, 0, stream>>>(
                        reinterpret_cast<const __half*>(dRot),
                        draft_lm_head.h64.qlo, draft_lm_head.h64.qhi, draft_lm_head.h64.sc,
                        dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL, y_ptr, B, draft_vocab_size, H, V_stride, dStepState);
                }
            } else {
                v3::v3_save_hout_final_norm_kernel<false><<<B, 256, 0, stream>>>(
                    dX, final_norm_w, dStepState, dTreeHOut, dGOut, nullptr, B, H, rms_norm_eps);
                eff_head_n_blocks = head_n_blocks;
                v3::v3_bf16_head_top8_lse_kernel<TILE_B, WRITE_LOGITS><<<head_n_blocks, 256, 0, stream>>>(
                    dGOut, draft_lm_head.bf16, dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL, y_ptr,
                    B, draft_vocab_size, H, V_stride, dStepState);
            }
        }

        if (run_copy_head && copy_head.enabled) {
            cudaStream_t copy_st = fork_copy ? aux_copy_stream : stream;
            if (fast_copy) {
                v3::archb::v3_archb_copy_wdown_ldg256_kernel<TILE_B, L2_EVICT><<<(copy_head.rank + 7) / 8, 256, 0, copy_st>>>(
                    dX, final_norm_w, copy_head.w_down, dCopyMid, dStepState, B, copy_head.rank, rms_norm_eps);
                v3::archb::v3_archb_copy_wup_ldg256_kernel<TILE_B, L2_EVICT><<<256, 256, 0, copy_st>>>(
                    dCopyMid, copy_head.w_up, dCopyQ, dStepState, B, copy_head.rank);
                v3::archb::v3_archb_copy_score_ldg256_kernel<TILE_B, WRITE_LOGITS, L2_EVICT><<<(v3::kMaxOovTokens + 3) / 4, 128, 0, copy_st>>>(
                    dCopyQ, d_embed_table, dActiveOovIds, copy_head.copy_scale, copy_head.copy_bias,
                    dStepState, dCopyLogits, y_ptr, B, draft_vocab_size, V_stride);
            } else {
                v3::launch_v3_bf16_linear<false>(dGOut, copy_head.w_down, dCopyMid, B, copy_head.rank, H, copy_st, dStepState);
                v3::launch_v3_bf16_linear<false>(dCopyMid, copy_head.w_up, dCopyQ, B, H, copy_head.rank, copy_st, dStepState);
                const int oov_blks = (v3::kMaxOovTokens + 3) / 4;
                v3::v3_copy_head_score_kernel<TILE_B, WRITE_LOGITS><<<oov_blks, 128, 0, copy_st>>>(
                    dCopyQ, d_embed_table, dActiveOovIds, copy_head.copy_scale, copy_head.copy_bias,
                    dStepState, dCopyLogits, y_ptr, B, H, draft_vocab_size, V_stride);
            }
            if (fork_copy) {
                OPTC_CK(cudaEventRecord(ev_copy_join, aux_copy_stream));
                OPTC_CK(cudaStreamWaitEvent(stream, ev_copy_join, 0));
            }
        }

        // 4) 256-Thread Sorted-Block-Cursor Exact Top-8 + LSE Merge (+ optional in-kernel FastChain advance!)
        const bool mapped_out = (!IS_CHAIN && !force_vram_top8 && use_mapped_top8_d2h && d_top8_mapped != nullptr);
        int32_t* out_tids_ptr   = mapped_out ? d_top8_mapped->tids   : dStepTop8Tids;
        float*   out_logp_ptr   = mapped_out ? d_top8_mapped->logp   : dStepTop8Logp;
        float*   out_logits_ptr = mapped_out ? d_top8_mapped->logits : dStepTop8Logits;
        const float* copy_logits_ptr = (run_copy_head && copy_head.enabled) ? dCopyLogits : nullptr;

        if (eff_head_n_blocks <= 512) {
            v3::archb::v3_archb_merge_top8_kernel<IS_CHAIN, 2><<<B, 256, 0, stream>>>(
                dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL,
                copy_logits_ptr, draft_vocab_ids, dActiveOovIds, dStepState,
                out_tids_ptr, out_logp_ptr, out_logits_ptr,
                IS_CHAIN ? dFastChainInit : nullptr,
                IS_CHAIN ? dFastChainState : nullptr,
                IS_CHAIN ? chain_out_dst : nullptr,
                B, eff_head_n_blocks, draft_vocab_size, chain_step_idx);
        } else if (eff_head_n_blocks <= 1024) {
            v3::archb::v3_archb_merge_top8_kernel<IS_CHAIN, 4><<<B, 256, 0, stream>>>(
                dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL,
                copy_logits_ptr, draft_vocab_ids, dActiveOovIds, dStepState,
                out_tids_ptr, out_logp_ptr, out_logits_ptr,
                IS_CHAIN ? dFastChainInit : nullptr,
                IS_CHAIN ? dFastChainState : nullptr,
                IS_CHAIN ? chain_out_dst : nullptr,
                B, eff_head_n_blocks, draft_vocab_size, chain_step_idx);
        } else {
            v3::v3_head_copy_merge_top8_kernel<<<B, 256, 0, stream>>>(
                dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL,
                copy_logits_ptr, draft_vocab_ids, dActiveOovIds, dStepState,
                out_tids_ptr, out_logp_ptr, out_logits_ptr,
                B, eff_head_n_blocks, draft_vocab_size);
        }
    }

    template <bool IS_CHAIN>
    void dispatch_step_ar_archb(
        int B,
        const __nv_bfloat16* d_embed_table,
        const __nv_bfloat16* d_ext_h_prev,
        bool write_logits,
        cudaStream_t stream,
        bool force_vram_top8,
        bool run_copy_head,
        int chain_step_idx = -1,
        v3::FastChainOutputMapped* chain_out_dst = nullptr
    ) const {
        const bool l2_evict = !(use_archb_l2_cache && n_layers == 1 && draft_vocab_size <= 16384);
        auto run_wl = [&]<int TB, bool EV>() {
            if (write_logits) enqueue_step_ar_archb_impl<TB, EV, true,  IS_CHAIN>(B, d_embed_table, d_ext_h_prev, stream, force_vram_top8, run_copy_head, chain_step_idx, chain_out_dst);
            else              enqueue_step_ar_archb_impl<TB, EV, false, IS_CHAIN>(B, d_embed_table, d_ext_h_prev, stream, force_vram_top8, run_copy_head, chain_step_idx, chain_out_dst);
        };
        if (B <= 1) {
            if (l2_evict) run_wl.template operator()<1, true>();
            else          run_wl.template operator()<1, false>();
        } else {
            if (l2_evict) run_wl.template operator()<2, true>();
            else          run_wl.template operator()<2, false>();
        }
    }

    // ---- AR Step Execution Body (100% CUDA-Graphable for B in {1, 2, 3, 4}!) ----
    void enqueue_step_ar_body(
        int B,
        const __nv_bfloat16* d_embed_table,
        const __nv_bfloat16* d_ext_h_prev,
        bool write_logits,
        cudaStream_t stream,
        bool force_vram_top8 = false,
        bool run_copy_head = true
    ) const {
        if (can_use_archb_fast(B)) {
            dispatch_step_ar_archb<false>(B, d_embed_table, d_ext_h_prev, write_logits, stream, force_vram_top8, run_copy_head);
            return;
        }
        const int norm_h_threads = std::min(256, std::max(32, ((H + 31) / 32) * 32));
        const int hd_threads = std::min(256, std::max(32, ((head_dim + 31) / 32) * 32));
        const size_t layer_ring_stride = static_cast<size_t>(ring_size) * n_kv * head_dim;
        const size_t layer_tree_stride = static_cast<size_t>(v3::kMaxTreeKvSlots) * n_kv * head_dim;

        // 1) EAGLE-3 normalized input fusion -> fc_fusion -> dX[B, H]
        if (fc_fusion.fmt == v3::LinearFmt::NVFP4) {
            v3::v3_eagle3_fuse_input_kernel<true><<<dim3(B, 2), norm_h_threads, 0, stream>>>(
                dRingTapCtx, dTreeHOut, d_ext_h_prev, d_embed_table,
                fusion_h_norm_w, fusion_e_norm_w, dStepState,
                dFusionIn, B, H, ring_size, rms_norm_eps);
            v3::launch_v3_nvfp4_linear<false>(
                reinterpret_cast<const __half*>(dFusionIn), fc_fusion, dX, B, use_tc_nvfp4, stream, dNvfp4SplitK, dNvfp4Done, dStepState);
        } else {
            v3::v3_eagle3_fuse_input_kernel<false><<<dim3(B, 2), norm_h_threads, 0, stream>>>(
                dRingTapCtx, dTreeHOut, d_ext_h_prev, d_embed_table,
                fusion_h_norm_w, fusion_e_norm_w, dStepState,
                dFusionIn, B, H, ring_size, rms_norm_eps);
            v3::launch_v3_linear_general(fc_fusion, dFusionIn, dRot, dX, B, use_tc_nvfp4, stream, false, dStepState);
        }

        // 2) AR Transformer blocks 0 .. n_layers - 1
        for (int l = 0; l < n_layers; ++l) {
            const auto& b = blocks[l];
            __nv_bfloat16* lTreeK = dTreeK + static_cast<size_t>(l) * layer_tree_stride;
            __nv_bfloat16* lTreeV = dTreeV + static_cast<size_t>(l) * layer_tree_stride;

            // 2a) Attn RMSNorm + Fused QKV
            const bool qkv_nvfp4 = (b.q_proj.fmt == v3::LinearFmt::NVFP4 &&
                                    b.k_proj.fmt == v3::LinearFmt::NVFP4 &&
                                    b.v_proj.fmt == v3::LinearFmt::NVFP4);
            if (qkv_nvfp4) {
                v3::v3_rmsnorm_fp16_kernel<<<B, norm_h_threads, 0, stream>>>(
                    dX, b.attn_norm, reinterpret_cast<__half*>(dRot), B, H, rms_norm_eps, dStepState);
                v3::launch_v3_nvfp4_qkv(
                    reinterpret_cast<const __half*>(dRot), b.q_proj, b.k_proj, b.v_proj,
                    dQ, dKStep, dVStep, B, use_tc_nvfp4, stream, dStepState);
            } else {
                v3::v3_rmsnorm_bf16_kernel<<<B, norm_h_threads, 0, stream>>>(
                    dX, b.attn_norm, dNorm, B, H, rms_norm_eps, dStepState);
                v3::launch_v3_linear_general(b.q_proj, dNorm, dRot, dQ,     B, use_tc_nvfp4, stream, false, dStepState);
                v3::launch_v3_linear_general(b.k_proj, dNorm, dRot, dKStep, B, use_tc_nvfp4, stream, false, dStepState);
                v3::launch_v3_linear_general(b.v_proj, dNorm, dRot, dVStep, B, use_tc_nvfp4, stream, false, dStepState);
            }

            // 2b) QK-RMSNorm + NeoX RoPE + Scatter (K_new, V_new) -> TreeK/TreeV[dst_kv_slot[b]]
            v3::v3_qknorm_rope_scatter_tree_kernel<<<dim3(n_q + n_kv, B), hd_threads, 0, stream>>>(
                dQ, dKStep, dVStep, b.q_norm, b.k_norm, dInvFreq, lTreeK, lTreeV,
                dStepState, B, n_q, n_kv, head_dim, rms_norm_eps);

            // 2c) Split-K AR Tree Attention (Ward-16 + Rolling-KV Ring + Tree Ancestors + Self)
            const __nv_bfloat16* lRingK = dRingK + static_cast<size_t>(l) * layer_ring_stride;
            const __nv_bfloat16* lRingV = dRingV + static_cast<size_t>(l) * layer_ring_stride;
            const int use_ward = (l == n_layers - 1 && l4_ward_centroids != 0) ? 1 : 0;

            v3::v3_ar_attn_splitk_kernel<<<dim3(n_q, B, v3::kAttnSplits), 128, 0, stream>>>(
                dQ, lRingK, lRingV, lTreeK, lTreeV,
                use_ward ? dL4CentK : nullptr,
                use_ward ? dL4CentV : nullptr,
                use_ward ? dL4CentLogCnt : nullptr,
                dStepState, dAttnPm, dAttnPl, dAttnPo,
                B, n_q, n_kv, head_dim, ring_size, v3::kAttnSplits, use_ward);

            // 2d) Fused Attn Combine + Fused o_proj + Residual Add
            if (b.o_proj.fmt == v3::LinearFmt::NVFP4) {
                v3::v3_ar_attn_combine_kernel<true><<<dim3(n_q, B), hd_threads, 0, stream>>>(
                    dAttnPm, dAttnPl, dAttnPo, dRot, B, n_q, head_dim, v3::kAttnSplits, dStepState);
                v3::launch_v3_nvfp4_linear<true>(
                    reinterpret_cast<const __half*>(dRot), b.o_proj, dX, B, use_tc_nvfp4, stream, dNvfp4SplitK, dNvfp4Done, dStepState);
            } else {
                v3::v3_ar_attn_combine_kernel<false><<<dim3(n_q, B), hd_threads, 0, stream>>>(
                    dAttnPm, dAttnPl, dAttnPo, dAttnOut, B, n_q, head_dim, v3::kAttnSplits, dStepState);
                v3::launch_v3_bf16_linear<true>(dAttnOut, b.o_proj.bf16, dX, B, H, n_q * head_dim, stream, nullptr, dStepState);
            }

            // 2e) Fused MLP Norm + Fused Gate+Up+SwiGLU + Fused Down+Residual Add
            const bool gu_nvfp4   = (b.gate_proj.fmt == v3::LinearFmt::NVFP4 && b.up_proj.fmt == v3::LinearFmt::NVFP4);
            const bool down_nvfp4 = (b.down_proj.fmt == v3::LinearFmt::NVFP4);
            if (gu_nvfp4 && down_nvfp4) {
                v3::v3_rmsnorm_fp16_kernel<<<B, norm_h_threads, 0, stream>>>(
                    dX, b.mlp_norm, reinterpret_cast<__half*>(dRot), B, H, rms_norm_eps, dStepState);
                v3::launch_v3_nvfp4_gate_up_swiglu<true>(
                    reinterpret_cast<const __half*>(dRot), b.gate_proj, b.up_proj, dMid, B, use_tc_nvfp4, stream, dStepState);
                v3::launch_v3_nvfp4_linear<true>(
                    reinterpret_cast<const __half*>(dMid), b.down_proj, dX, B, use_tc_nvfp4, stream, dNvfp4SplitK, dNvfp4Done, dStepState);
            } else {
                v3::v3_rmsnorm_bf16_kernel<<<B, norm_h_threads, 0, stream>>>(
                    dX, b.mlp_norm, dNorm, B, H, rms_norm_eps, dStepState);
                const int blocks_gu = (inter_size + 3) / 4;
                if (B <= 1)      v3::v3_bf16_gate_up_swiglu_kernel<1><<<blocks_gu, 128, 0, stream>>>(dNorm, b.gate_proj.bf16, b.up_proj.bf16, dMid, B, inter_size, H, dStepState);
                else if (B <= 2) v3::v3_bf16_gate_up_swiglu_kernel<2><<<blocks_gu, 128, 0, stream>>>(dNorm, b.gate_proj.bf16, b.up_proj.bf16, dMid, B, inter_size, H, dStepState);
                else             v3::v3_bf16_gate_up_swiglu_kernel<4><<<blocks_gu, 128, 0, stream>>>(dNorm, b.gate_proj.bf16, b.up_proj.bf16, dMid, B, inter_size, H, dStepState);
                v3::launch_v3_bf16_linear<true>(dMid, b.down_proj.bf16, dX, B, H, inter_size, stream, nullptr, dStepState);
            }
        }

        // 3) Save pre-final_norm `h_out -> TreeHOut[dst_kv_slot[b]]` + Final RMSNorm (+ WHT-64 rot for H64-INT6!)
        const bool is_h64_head = (draft_lm_head.fmt == v3::LinearFmt::H64_INT6 && (H & 63) == 0);
        if (is_h64_head) {
            v3::v3_save_hout_final_norm_kernel<true><<<B, 256, 0, stream>>>(
                dX, final_norm_w, dStepState, dTreeHOut, dGOut, reinterpret_cast<__half*>(dRot), B, H, rms_norm_eps);
        } else {
            v3::v3_save_hout_final_norm_kernel<false><<<B, norm_h_threads, 0, stream>>>(
                dX, final_norm_w, dStepState, dTreeHOut, dGOut, nullptr, B, H, rms_norm_eps);
        }

        // 4) Static 32K/64K Draft Head + Per-CTA Top-8 + Exact Online LogSumExp
        const int V_stride = draft_vocab_size + v3::kMaxOovTokens;
        const int head_blks_128 = std::max(1, (draft_vocab_size + 127) / 128);
        const bool use_fast_b1_head = is_h64_head && (B == 1) && (H <= 2048) && ((H % 1024) == 0);
        const bool use_fast_tc_head = is_h64_head && !use_fast_b1_head && use_tc_nvfp4 && (B <= 4) && ((H % 128) == 0);
        const int eff_head_n_blocks = (use_fast_b1_head || use_fast_tc_head) ? head_blks_128 : head_n_blocks;
        auto dispatch_head = [&]<bool WL>() {
            float* y_ptr = WL ? dStepLogits : nullptr;
            if (use_fast_b1_head) {
                v3::v3_h64_int6_head_b1_u4_top8_lse_kernel<WL><<<head_blks_128, 256, 0, stream>>>(
                    reinterpret_cast<const __half*>(dRot),
                    draft_lm_head.h64.qlo, draft_lm_head.h64.qhi, draft_lm_head.h64.sc,
                    dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL, y_ptr, draft_vocab_size, H, V_stride, dStepState);
            } else if (use_fast_tc_head) {
                v3::v3_h64_int6_head_tc_top8_lse_kernel<WL><<<head_blks_128, 256, 0, stream>>>(
                    reinterpret_cast<const __half*>(dRot),
                    draft_lm_head.h64.qlo, draft_lm_head.h64.qhi, draft_lm_head.h64.sc,
                    dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL, y_ptr, B, draft_vocab_size, H, V_stride, dStepState);
            } else if (is_h64_head) {
                if (B <= 1)      v3::v3_h64_int6_head_top8_lse_kernel<1, WL><<<head_n_blocks, 256, 0, stream>>>(reinterpret_cast<const __half*>(dRot), draft_lm_head.h64.qlo, draft_lm_head.h64.qhi, draft_lm_head.h64.sc, dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL, y_ptr, B, draft_vocab_size, H, V_stride, dStepState);
                else if (B <= 2) v3::v3_h64_int6_head_top8_lse_kernel<2, WL><<<head_n_blocks, 256, 0, stream>>>(reinterpret_cast<const __half*>(dRot), draft_lm_head.h64.qlo, draft_lm_head.h64.qhi, draft_lm_head.h64.sc, dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL, y_ptr, B, draft_vocab_size, H, V_stride, dStepState);
                else             v3::v3_h64_int6_head_top8_lse_kernel<4, WL><<<head_n_blocks, 256, 0, stream>>>(reinterpret_cast<const __half*>(dRot), draft_lm_head.h64.qlo, draft_lm_head.h64.qhi, draft_lm_head.h64.sc, dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL, y_ptr, B, draft_vocab_size, H, V_stride, dStepState);
            } else {
                if (B <= 1)      v3::v3_bf16_head_top8_lse_kernel<1, WL><<<head_n_blocks, 256, 0, stream>>>(dGOut, draft_lm_head.bf16, dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL, y_ptr, B, draft_vocab_size, H, V_stride, dStepState);
                else if (B <= 2) v3::v3_bf16_head_top8_lse_kernel<2, WL><<<head_n_blocks, 256, 0, stream>>>(dGOut, draft_lm_head.bf16, dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL, y_ptr, B, draft_vocab_size, H, V_stride, dStepState);
                else             v3::v3_bf16_head_top8_lse_kernel<4, WL><<<head_n_blocks, 256, 0, stream>>>(dGOut, draft_lm_head.bf16, dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL, y_ptr, B, draft_vocab_size, H, V_stride, dStepState);
            }
        };
        if (write_logits) dispatch_head.template operator()<true>();
        else              dispatch_head.template operator()<false>();

        // 5) Optional DynamicCopyHead (`g_out -> w_down -> w_up -> dot(embed[active_oov_ids]) * scale + bias`)
        if (run_copy_head && copy_head.enabled) {
            v3::launch_v3_bf16_linear<false>(dGOut, copy_head.w_down, dCopyMid, B, copy_head.rank, H, stream, dStepState);
            v3::launch_v3_bf16_linear<false>(dCopyMid, copy_head.w_up, dCopyQ, B, H, copy_head.rank, stream, dStepState);
            const int oov_blks = (v3::kMaxOovTokens + 3) / 4;
            auto dispatch_copy = [&]<bool WL>() {
                float* y_ptr = WL ? dStepLogits : nullptr;
                if (B <= 1)      v3::v3_copy_head_score_kernel<1, WL><<<oov_blks, 128, 0, stream>>>(dCopyQ, d_embed_table, dActiveOovIds, copy_head.copy_scale, copy_head.copy_bias, dStepState, dCopyLogits, y_ptr, B, H, draft_vocab_size, V_stride);
                else if (B <= 2) v3::v3_copy_head_score_kernel<2, WL><<<oov_blks, 128, 0, stream>>>(dCopyQ, d_embed_table, dActiveOovIds, copy_head.copy_scale, copy_head.copy_bias, dStepState, dCopyLogits, y_ptr, B, H, draft_vocab_size, V_stride);
                else             v3::v3_copy_head_score_kernel<4, WL><<<oov_blks, 128, 0, stream>>>(dCopyQ, d_embed_table, dActiveOovIds, copy_head.copy_scale, copy_head.copy_bias, dStepState, dCopyLogits, y_ptr, B, H, draft_vocab_size, V_stride);
            };
            if (write_logits) dispatch_copy.template operator()<true>();
            else              dispatch_copy.template operator()<false>();
        }

        // 6) Unified Stage-2 Merge: exact `log_softmax` + Top-8 over `32K + N_oov`!
        const bool mapped_out = (!force_vram_top8 && use_mapped_top8_d2h && d_top8_mapped != nullptr);
        int32_t* out_tids_ptr   = mapped_out ? d_top8_mapped->tids   : dStepTop8Tids;
        float*   out_logp_ptr   = mapped_out ? d_top8_mapped->logp   : dStepTop8Logp;
        float*   out_logits_ptr = mapped_out ? d_top8_mapped->logits : dStepTop8Logits;
        v3::v3_head_copy_merge_top8_kernel<<<B, 256, 0, stream>>>(
            dHeadBlkVal, dHeadBlkIdx, dHeadBlkM, dHeadBlkL,
            (run_copy_head && copy_head.enabled) ? dCopyLogits : nullptr,
            draft_vocab_ids, dActiveOovIds, dStepState,
            out_tids_ptr, out_logp_ptr, out_logits_ptr,
            B, eff_head_n_blocks, draft_vocab_size);
    }

    void capture_step_graph(
        int B,
        const __nv_bfloat16* d_embed_table,
        const __nv_bfloat16* d_ext_h_prev,
        bool write_logits,
        cudaStream_t stream,
        bool has_oov = true
    ) const {
        if (B < 1 || B > v3::kMaxFrontier) return;
        const bool want_mapped = (use_mapped_top8_d2h && d_top8_mapped != nullptr);
        if (step_graph_embed != d_embed_table ||
            step_graph_ext_h != d_ext_h_prev ||
            step_graph_tc_mode != use_tc_nvfp4 ||
            step_graph_mapped_mode != want_mapped ||
            step_graph_archb_mode != use_archb_fast ||
            step_graph_l2_mode != use_archb_l2_cache ||
            step_graph_fork_mode != use_archb_copy_fork) {
            destroy_step_graphs();
            step_graph_embed       = d_embed_table;
            step_graph_ext_h       = d_ext_h_prev;
            step_graph_tc_mode     = use_tc_nvfp4;
            step_graph_mapped_mode = want_mapped;
            step_graph_archb_mode  = use_archb_fast;
            step_graph_l2_mode     = use_archb_l2_cache;
            step_graph_fork_mode   = use_archb_copy_fork;
        }
        const int oov_idx = (copy_head.enabled && has_oov) ? 1 : 0;
        auto& gexec = write_logits ? step_graphs_logits[oov_idx][B] : step_graphs[oov_idx][B];
        if (gexec) { cudaGraphExecDestroy(gexec); gexec = nullptr; }

        OPTC_CK(cudaStreamSynchronize(stream));
        cudaGraph_t graph = nullptr;
        OPTC_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        enqueue_step_ar_body(B, d_embed_table, d_ext_h_prev, write_logits, stream, /*force_vram_top8=*/false, /*run_copy_head=*/(oov_idx != 0));
        OPTC_CK(cudaStreamEndCapture(stream, &graph));
        OPTC_CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(graph));
        OPTC_CK(cudaStreamSynchronize(stream));
    }

    // Pre-capture all `step_ar(B)` CUDA Graphs (`B = 1..4`) before timed loops!
    void capture_step_graphs(const __nv_bfloat16* d_embed_table, cudaStream_t stream, const __nv_bfloat16* d_ext_h_prev = nullptr) const {
        const __nv_bfloat16* emb = (d_embed_table != nullptr) ? d_embed_table : bound_embed_tokens;
        const bool has_oov = (active_oov_count() > 0);
        for (int B = 1; B <= v3::kMaxFrontier; ++B) {
            capture_step_graph(B, emb, d_ext_h_prev, false, stream, has_oov);
        }
    }

    // Helper: fill rolling-KV / Ward-16 window bounds for `anchor_pos` into `ArStepStateDevice`
    void fill_ctx_bounds(v3::ArStepStateDevice& st, int anchor_pos) const {
        if (use_fresh_kv) {
            // Fresh-KV (`ctx_len=0`) mode: attend strictly to draft tree/chain slots [0..k]
            // at RoPE positions [0..k] while reading the latest 1 anchor tap from RingTapCtx[0].
            st.anchor_pos         = 0;
            st.ring_start_swa     = 0;
            st.ring_start_l4      = 0;
            st.n_active_ward_cent = 0;
            st.n_oov              = active_oov_count();
            return;
        }
        st.anchor_pos = anchor_pos;
        st.ring_start_swa = std::max(min_pos, anchor_pos - swa_window);
        if (l4_ward_centroids && ward_window > 0) {
            const int evict_end = (anchor_pos > swa_window)
                ? ((anchor_pos - swa_window) / ward_window) * ward_window
                : 0;
            const int base_pos = ward_base_win * ward_window;
            const int active_wins = std::min(
                n_evict_win,
                (evict_end > base_pos) ? ((evict_end - base_pos) / ward_window) : 0);
            st.n_active_ward_cent = active_wins * ward_k;
            st.ring_start_l4 = std::max(min_pos, evict_end);
        } else {
            st.n_active_ward_cent = 0;
            st.ring_start_l4 = st.ring_start_swa;
        }
        st.n_oov = active_oov_count();
    }

    // Async CUDA-Graphed `step_ar(B)` launch (zero host sync — ideal for micro-benchmarking!)
    void step_ar_async(
        int B,
        const v3::ArStepStateDevice& state_host,
        cudaStream_t stream,
        const __nv_bfloat16* d_embed_table = nullptr,
        const __nv_bfloat16* d_ext_h_prev = nullptr,
        bool write_logits = false
    ) const {
        if (B < 1 || B > v3::kMaxFrontier) {
            throw std::invalid_argument("RollingKvArDrafterV3::step_ar: B must be in [1, 4]");
        }
        const __nv_bfloat16* emb = (d_embed_table != nullptr) ? d_embed_table : bound_embed_tokens;
        if (emb == nullptr) {
            throw std::runtime_error("RollingKvArDrafterV3::step_ar: no embed_tokens_gpu bound or passed");
        }
        auto& slot = h_io_pinned->step_state[step_state_slot];
        step_state_slot = (step_state_slot + 1) & 7;
        slot = state_host;
        OPTC_CK(cudaMemcpyAsync(dStepState, &slot, sizeof(v3::ArStepStateDevice), cudaMemcpyHostToDevice, stream));

        const int oov_idx = (copy_head.enabled && state_host.n_oov > 0) ? 1 : 0;
        if (use_cuda_graph) {
            const bool want_mapped = (use_mapped_top8_d2h && d_top8_mapped != nullptr);
            if (step_graph_embed != emb ||
                step_graph_ext_h != d_ext_h_prev ||
                step_graph_tc_mode != use_tc_nvfp4 ||
                step_graph_mapped_mode != want_mapped ||
                step_graph_archb_mode != use_archb_fast ||
                step_graph_l2_mode != use_archb_l2_cache ||
                step_graph_fork_mode != use_archb_copy_fork) {
                destroy_step_graphs();
                step_graph_embed       = emb;
                step_graph_ext_h       = d_ext_h_prev;
                step_graph_tc_mode     = use_tc_nvfp4;
                step_graph_mapped_mode = want_mapped;
                step_graph_archb_mode  = use_archb_fast;
                step_graph_l2_mode     = use_archb_l2_cache;
                step_graph_fork_mode   = use_archb_copy_fork;
            }
            auto& gexec = write_logits ? step_graphs_logits[oov_idx][B] : step_graphs[oov_idx][B];
            if (gexec == nullptr) capture_step_graph(B, emb, d_ext_h_prev, write_logits, stream, (oov_idx != 0));
            OPTC_CK(cudaGraphLaunch(gexec, stream));
        } else {
            enqueue_step_ar_body(B, emb, d_ext_h_prev, write_logits, stream, /*force_vram_top8=*/false, /*run_copy_head=*/(oov_idx != 0));
        }
    }

    // Synchronous `step_ar(B)` returning Top-8 `(tids, logp, logits)` and optional full `g_out` / `logits`
    ArStepOutput step_ar(
        int B,
        const v3::ArStepStateDevice& state_host,
        cudaStream_t stream,
        const __nv_bfloat16* d_embed_table = nullptr,
        const __nv_bfloat16* d_ext_h_prev = nullptr,
        std::vector<float>* out_g_f32 = nullptr,
        std::vector<float>* out_logits_f32 = nullptr
    ) const {
        const bool want_logits = (out_logits_f32 != nullptr);
        step_ar_async(B, state_host, stream, d_embed_table, d_ext_h_prev, want_logits);

        ArStepOutput out;
        out.B = B;
        if (use_mapped_top8_d2h && h_top8_mapped != nullptr && d_top8_mapped != nullptr) {
            OPTC_CK(cudaStreamSynchronize(stream));
            std::atomic_thread_fence(std::memory_order_acquire);
            for (int b = 0; b < B; ++b) {
                for (int m = 0; m < v3::kTopKOut; ++m) {
                    out.top8_tids[b][m]   = h_top8_mapped->tids[b * v3::kTopKOut + m];
                    out.top8_logp[b][m]   = h_top8_mapped->logp[b * v3::kTopKOut + m];
                    out.top8_logits[b][m] = h_top8_mapped->logits[b * v3::kTopKOut + m];
                }
            }
        } else {
            const size_t n_top = static_cast<size_t>(B) * v3::kTopKOut;
            OPTC_CK(cudaMemcpyAsync(h_io_pinned->top8_tids,   dStepTop8Tids,   n_top * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            OPTC_CK(cudaMemcpyAsync(h_io_pinned->top8_logp,   dStepTop8Logp,   n_top * sizeof(float),   cudaMemcpyDeviceToHost, stream));
            OPTC_CK(cudaMemcpyAsync(h_io_pinned->top8_logits, dStepTop8Logits, n_top * sizeof(float),   cudaMemcpyDeviceToHost, stream));
            OPTC_CK(cudaStreamSynchronize(stream));

            for (int b = 0; b < B; ++b) {
                for (int m = 0; m < v3::kTopKOut; ++m) {
                    out.top8_tids[b][m]   = h_io_pinned->top8_tids[b * v3::kTopKOut + m];
                    out.top8_logp[b][m]   = h_io_pinned->top8_logp[b * v3::kTopKOut + m];
                    out.top8_logits[b][m] = h_io_pinned->top8_logits[b * v3::kTopKOut + m];
                }
            }
        }
        if (out_g_f32 != nullptr) {
            std::vector<__nv_bfloat16> h_g(static_cast<size_t>(B) * H);
            OPTC_CK(cudaMemcpy(h_g.data(), dGOut, h_g.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            out_g_f32->resize(h_g.size());
            for (size_t i = 0; i < h_g.size(); ++i) (*out_g_f32)[i] = __bfloat162float(h_g[i]);
        }
        if (out_logits_f32 != nullptr) {
            const int V_eff    = draft_vocab_size + state_host.n_oov;
            const int V_stride = draft_vocab_size + v3::kMaxOovTokens;
            std::vector<float> tmp(static_cast<size_t>(B) * V_stride);
            OPTC_CK(cudaMemcpy(tmp.data(), dStepLogits, tmp.size() * sizeof(float), cudaMemcpyDeviceToHost));
            out_logits_f32->resize(static_cast<size_t>(B) * V_eff);
            for (int b = 0; b < B; ++b) {
                std::memcpy(
                    out_logits_f32->data() + static_cast<size_t>(b) * V_eff,
                    tmp.data() + static_cast<size_t>(b) * V_stride,
                    static_cast<size_t>(V_eff) * sizeof(float));
            }
        }
        return out;
    }

    // ---- 7-Step Greedy Autoregressive Drafting (matches `drafter_v3_ar.py::draft_greedy_cached`) ----
    std::vector<int32_t> draft_greedy(
        int32_t anchor_id,
        int k_steps,
        cudaStream_t stream,
        const __nv_bfloat16* d_embed_table = nullptr,
        const __nv_bfloat16* d_anchor_h_tap = nullptr,
        std::vector<float>* out_g_all = nullptr,
        std::vector<float>* out_logits_all = nullptr,
        const int32_t* forced_tokens = nullptr // optional teacher-forced tokens [k_steps] for step-by-step parity!
    ) const {
        const int pos0 = use_fresh_kv ? 0 : cur_pos;
        if (cur_pos < 1 && d_anchor_h_tap == nullptr) {
            throw std::runtime_error("RollingKvArDrafterV3::draft_greedy: cur_pos must be >= 1 or provide d_anchor_h_tap");
        }
        const int V_eff = draft_vocab_size + active_oov_count();
        if (out_g_all)      { out_g_all->clear();      out_g_all->reserve(static_cast<size_t>(k_steps) * H); }
        if (out_logits_all) { out_logits_all->clear(); out_logits_all->reserve(static_cast<size_t>(k_steps) * V_eff); }

        std::vector<int32_t> picked;
        picked.reserve(k_steps);

        int32_t cur_tok = anchor_id;
        for (int s = 0; s < k_steps; ++s) {
            v3::ArStepStateDevice st{};
            fill_ctx_bounds(st, pos0);
            st.n_tree_kv_prev    = s;
            st.use_ext_h_prev    = (s == 0 && d_anchor_h_tap != nullptr) ? 1 : 0;
            st.token_ids[0]      = cur_tok;
            st.positions[0]      = pos0 + s;
            st.parent_kv_slot[0] = (s == 0) ? -1 : (s - 1);
            st.dst_kv_slot[0]    = s;
            st.anc_kv_mask[0]    = (s > 0) ? ((1ULL << s) - 1ULL) : 0ULL;

            std::vector<float> step_g, step_lg;
            auto res = step_ar(
                1, st, stream, d_embed_table,
                (s == 0) ? d_anchor_h_tap : nullptr,
                out_g_all ? &step_g : nullptr,
                out_logits_all ? &step_lg : nullptr);

            if (out_g_all)      out_g_all->insert(out_g_all->end(), step_g.begin(), step_g.end());
            if (out_logits_all) out_logits_all->insert(out_logits_all->end(), step_lg.begin(), step_lg.end());

            const int32_t next_tid = res.top8_tids[0][0];
            picked.push_back(next_tid);
            cur_tok = (forced_tokens != nullptr) ? forced_tokens[s] : next_tid;
        }
        return picked;
    }

    // ---- Single-Graph Unrolled `B=1` Fast AR Chain (`capture_fast_chain_graph` / `draft_chain_fast`) ----
    //      Unrolls ALL `depth` steps (`depth in 1..16`, e.g. 6 or 8) into ONE single CUDA Graph with
    //      in-kernel argmax feedback (`dStepState` updated inside `v3_archb_merge_top8_kernel<true>`),
    //      optional device-side early confidence-stop, and zero-copy mapped host output -> ZERO mid-chain syncs!
    bool can_use_fast_chain() const {
        if (dFastChainInit == nullptr || dFastChainState == nullptr) return false;
        if (d_chain_mapped == nullptr && dFastChainOut == nullptr) return false;
        return can_use_archb_fast(1);
    }

    void enqueue_fast_chain_body(
        int depth,
        const __nv_bfloat16* d_embed_table,
        const __nv_bfloat16* d_ext_h_prev,
        bool run_copy_head,
        cudaStream_t stream
    ) const {
        v3::FastChainOutputMapped* out_dst = (d_chain_mapped != nullptr) ? d_chain_mapped : dFastChainOut;
        const v3::FastChainInitParams* in_src = (d_chain_init_mapped != nullptr) ? d_chain_init_mapped : dFastChainInit;
        v3::archb::v3_fast_chain_init_kernel<<<1, 32, 0, stream>>>(
            in_src, dFastChainInit, dFastChainState, out_dst, dStepState);
        for (int s = 0; s < depth; ++s) {
            dispatch_step_ar_archb<true>(
                1, d_embed_table, (s == 0) ? d_ext_h_prev : nullptr,
                /*write_logits=*/false, stream, /*force_vram_top8=*/true,
                run_copy_head, s, out_dst);
        }
    }

    void capture_fast_chain_graph(
        int depth,
        const __nv_bfloat16* d_embed_table,
        cudaStream_t stream,
        bool has_oov = false,
        const __nv_bfloat16* d_ext_h_prev = nullptr
    ) const {
        if (!can_use_fast_chain()) return;
        const int cap_d = std::max(1, std::min(depth, v3::kMaxFastChainDepth));
        const __nv_bfloat16* emb = (d_embed_table != nullptr) ? d_embed_table : bound_embed_tokens;
        if (emb == nullptr) {
            throw std::runtime_error("RollingKvArDrafterV3::capture_fast_chain_graph: no embed_tokens_gpu bound or passed");
        }
        const bool want_mapped = (d_chain_mapped != nullptr);
        if (fast_chain_graph_embed != emb ||
            fast_chain_graph_ext_h != d_ext_h_prev ||
            fast_chain_graph_mapped_out != want_mapped ||
            fast_chain_graph_archb_mode != use_archb_fast ||
            fast_chain_graph_l2_mode != use_archb_l2_cache ||
            fast_chain_graph_fork_mode != use_archb_copy_fork) {
            destroy_fast_chain_graphs();
            fast_chain_graph_embed      = emb;
            fast_chain_graph_ext_h      = d_ext_h_prev;
            fast_chain_graph_mapped_out = want_mapped;
            fast_chain_graph_archb_mode = use_archb_fast;
            fast_chain_graph_l2_mode    = use_archb_l2_cache;
            fast_chain_graph_fork_mode  = use_archb_copy_fork;
        }
        const int oov_idx = (copy_head.enabled && has_oov) ? 1 : 0;
        auto& gexec = fast_chain_graphs[oov_idx][cap_d];
        if (gexec) { cudaGraphExecDestroy(gexec); gexec = nullptr; }

        OPTC_CK(cudaStreamSynchronize(stream));
        cudaGraph_t graph = nullptr;
        OPTC_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        enqueue_fast_chain_body(cap_d, emb, d_ext_h_prev, (oov_idx != 0), stream);
        OPTC_CK(cudaStreamEndCapture(stream, &graph));
        OPTC_CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(graph));
        OPTC_CK(cudaStreamSynchronize(stream));
    }

    void draft_chain_fast_async(
        int32_t anchor_id,
        int depth,
        cudaStream_t stream,
        const __nv_bfloat16* d_embed_table = nullptr,
        const __nv_bfloat16* d_anchor_h_tap = nullptr,
        float conf_thresh = 0.0f,
        int min_k = 2,
        bool stochastic_top8 = false,
        float draft_temp = 1.0f,
        uint64_t rng_seed = 0ULL
    ) const {
        const int pos0 = use_fresh_kv ? 0 : cur_pos;
        const int cap_d = std::max(1, std::min(depth, v3::kMaxFastChainDepth));
        const __nv_bfloat16* emb = (d_embed_table != nullptr) ? d_embed_table : bound_embed_tokens;
        if (emb == nullptr) {
            throw std::runtime_error("RollingKvArDrafterV3::draft_chain_fast_async: no embed_tokens_gpu bound or passed");
        }
        v3::ArStepStateDevice bounds{};
        fill_ctx_bounds(bounds, pos0);
        const bool eff_stoch = (stochastic_top8 && draft_temp > 0.0f);

        if (h_chain_init_mapped != nullptr && d_chain_init_mapped != nullptr) {
            h_chain_init_mapped->anchor_id          = anchor_id;
            h_chain_init_mapped->anchor_pos         = pos0;
            h_chain_init_mapped->ring_start_swa     = bounds.ring_start_swa;
            h_chain_init_mapped->ring_start_l4      = bounds.ring_start_l4;
            h_chain_init_mapped->n_active_ward_cent = bounds.n_active_ward_cent;
            h_chain_init_mapped->n_oov              = bounds.n_oov;
            h_chain_init_mapped->use_ext_h_prev     = (d_anchor_h_tap != nullptr) ? 1 : 0;
            h_chain_init_mapped->depth              = cap_d;
            h_chain_init_mapped->min_k              = std::max(1, std::min(min_k, cap_d));
            h_chain_init_mapped->conf_thresh        = conf_thresh;
            h_chain_init_mapped->stochastic_top8    = eff_stoch ? 1 : 0;
            h_chain_init_mapped->draft_temp         = eff_stoch ? draft_temp : 0.0f;
            h_chain_init_mapped->rng_seed           = eff_stoch ? rng_seed : 0ULL;
            std::atomic_thread_fence(std::memory_order_release);
        } else {
            auto& ip = h_io_pinned->fast_chain_init[fast_chain_init_slot];
            fast_chain_init_slot = (fast_chain_init_slot + 1) & 7;
            ip.anchor_id          = anchor_id;
            ip.anchor_pos         = pos0;
            ip.ring_start_swa     = bounds.ring_start_swa;
            ip.ring_start_l4      = bounds.ring_start_l4;
            ip.n_active_ward_cent = bounds.n_active_ward_cent;
            ip.n_oov              = bounds.n_oov;
            ip.use_ext_h_prev     = (d_anchor_h_tap != nullptr) ? 1 : 0;
            ip.depth              = cap_d;
            ip.min_k              = std::max(1, std::min(min_k, cap_d));
            ip.conf_thresh        = conf_thresh;
            ip.stochastic_top8    = eff_stoch ? 1 : 0;
            ip.draft_temp         = eff_stoch ? draft_temp : 0.0f;
            ip.rng_seed           = eff_stoch ? rng_seed : 0ULL;
            OPTC_CK(cudaMemcpyAsync(dFastChainInit, &ip, sizeof(v3::FastChainInitParams), cudaMemcpyHostToDevice, stream));
        }

        const int oov_idx = (copy_head.enabled && bounds.n_oov > 0) ? 1 : 0;
        if (use_cuda_graph && can_use_fast_chain()) {
            const bool want_mapped = (d_chain_mapped != nullptr);
            if (fast_chain_graph_embed != emb ||
                fast_chain_graph_ext_h != d_anchor_h_tap ||
                fast_chain_graph_mapped_out != want_mapped ||
                fast_chain_graph_archb_mode != use_archb_fast ||
                fast_chain_graph_l2_mode != use_archb_l2_cache ||
                fast_chain_graph_fork_mode != use_archb_copy_fork) {
                destroy_fast_chain_graphs();
                fast_chain_graph_embed      = emb;
                fast_chain_graph_ext_h      = d_anchor_h_tap;
                fast_chain_graph_mapped_out = want_mapped;
                fast_chain_graph_archb_mode = use_archb_fast;
                fast_chain_graph_l2_mode    = use_archb_l2_cache;
                fast_chain_graph_fork_mode  = use_archb_copy_fork;
            }
            cudaGraphExec_t gexec = fast_chain_graphs[oov_idx][cap_d];
            if (gexec == nullptr) {
                capture_fast_chain_graph(cap_d, emb, stream, (oov_idx != 0), d_anchor_h_tap);
                gexec = fast_chain_graphs[oov_idx][cap_d];
            }
            OPTC_CK(cudaGraphLaunch(gexec, stream));
        } else {
            enqueue_fast_chain_body(cap_d, emb, d_anchor_h_tap, (oov_idx != 0), stream);
        }

        if (!(h_chain_mapped != nullptr && d_chain_mapped != nullptr)) {
            OPTC_CK(cudaMemcpyAsync(&h_io_pinned->fast_chain_out, dFastChainOut, sizeof(v3::FastChainOutputMapped), cudaMemcpyDeviceToHost, stream));
        }
    }

    FastChainResult sync_and_read_fast_chain(cudaStream_t stream) const {
        OPTC_CK(cudaStreamSynchronize(stream));
        const v3::FastChainOutputMapped* src = nullptr;
        if (h_chain_mapped != nullptr && d_chain_mapped != nullptr) {
            std::atomic_thread_fence(std::memory_order_acquire);
            src = h_chain_mapped;
        } else {
            src = &h_io_pinned->fast_chain_out;
        }
        FastChainResult res;
        res.completed_steps = std::max(0, std::min(src->completed_steps, v3::kMaxFastChainDepth));
        res.stochastic_top8 = (src->stochastic_top8 != 0);
        for (int s = 0; s < res.completed_steps; ++s) {
            res.tokens[static_cast<size_t>(s)]   = src->chosen_tokens[s];
            res.cum_logp[static_cast<size_t>(s)] = src->cum_logp[s];
            for (int m = 0; m < v3::kTopKOut; ++m) {
                res.top8_tids[static_cast<size_t>(s)][static_cast<size_t>(m)]   = src->tids[s][m];
                res.top8_logp[static_cast<size_t>(s)][static_cast<size_t>(m)]   = src->logp[s][m];
                res.top8_logits[static_cast<size_t>(s)][static_cast<size_t>(m)] = src->logits[s][m];
                res.top8_probs[static_cast<size_t>(s)][static_cast<size_t>(m)]  = src->probs[s][m];
            }
        }
        return res;
    }

    FastChainResult draft_chain_fast(
        int32_t anchor_id,
        int depth,
        cudaStream_t stream,
        const __nv_bfloat16* d_embed_table = nullptr,
        const __nv_bfloat16* d_anchor_h_tap = nullptr,
        float conf_thresh = 0.0f,
        int min_k = 2,
        bool stochastic_top8 = false,
        float draft_temp = 1.0f,
        uint64_t rng_seed = 0ULL
    ) const {
        draft_chain_fast_async(anchor_id, depth, stream, d_embed_table, d_anchor_h_tap, conf_thresh, min_k,
                               stochastic_top8, draft_temp, rng_seed);
        return sync_and_read_fast_chain(stream);
    }

    // ---- Zero-Sync GPU-Resident `draft_tree_16` Helpers (`OPTC_V3_GPU_TREE=1`) ----
    bool can_use_gpu_tree() const {
        if (dGpuTreeInit == nullptr || dGpuTreeState == nullptr) return false;
        if (d_tree_plan_mapped == nullptr && dGpuTreePlan == nullptr) return false;
        if (fc_fusion.fmt == v3::LinearFmt::H64_INT6) return false;
        for (const auto& b : blocks) {
            if (b.q_proj.fmt == v3::LinearFmt::H64_INT6 ||
                b.k_proj.fmt == v3::LinearFmt::H64_INT6 ||
                b.v_proj.fmt == v3::LinearFmt::H64_INT6 ||
                b.o_proj.fmt == v3::LinearFmt::H64_INT6 ||
                b.gate_proj.fmt == v3::LinearFmt::H64_INT6 ||
                b.up_proj.fmt == v3::LinearFmt::H64_INT6 ||
                b.down_proj.fmt == v3::LinearFmt::H64_INT6) {
                return false;
            }
        }
        return true;
    }

    void enqueue_gpu_tree_body(
        int cap_depth,
        int beam_w,
        const __nv_bfloat16* d_embed_table,
        const __nv_bfloat16* d_ext_h_prev,
        cudaStream_t stream,
        bool run_copy_head = true
    ) const {
        v3::GpuTreePlanMapped* plan_dst = (d_tree_plan_mapped != nullptr) ? d_tree_plan_mapped : dGpuTreePlan;
        const v3::GpuTreeInitParams* in_src = (d_tree_init_mapped != nullptr) ? d_tree_init_mapped : dGpuTreeInit;
        v3::v3_gpu_tree_init_kernel<<<1, 32, 0, stream>>>(in_src, dGpuTreeInit, dGpuTreeState, dStepState);
        enqueue_step_ar_body(1, d_embed_table, d_ext_h_prev, /*write_logits=*/false, stream, /*force_vram_top8=*/true, run_copy_head);
        v3::v3_gpu_tree_expand_kernel<<<1, 32, 0, stream>>>(
            dGpuTreeInit, dGpuTreeState, dStepState, dStepTop8Tids, dStepTop8Logp, 0);

        for (int d = 1; d < cap_depth; ++d) {
            enqueue_step_ar_body(beam_w, d_embed_table, nullptr, /*write_logits=*/false, stream, /*force_vram_top8=*/true, run_copy_head);
            v3::v3_gpu_tree_expand_kernel<<<1, 32, 0, stream>>>(
                dGpuTreeInit, dGpuTreeState, dStepState, dStepTop8Tids, dStepTop8Logp, d);
        }

        v3::v3_gpu_tree_finalize_kernel<<<1, 128, 0, stream>>>(dGpuTreeInit, dGpuTreeState, plan_dst);
    }

    void capture_gpu_tree_graph(
        int max_depth,
        int beam_w,
        const __nv_bfloat16* d_embed_table,
        cudaStream_t stream,
        const __nv_bfloat16* d_ext_h_prev = nullptr,
        int oov_mode = -1 // -1 -> capture for current active_oov_count() > 0; 0 -> no_oov; 1 -> has_oov
    ) const {
        if (!can_use_gpu_tree()) return;
        const int cap_d = std::max(1, std::min(max_depth, kTreeVerifyMaxNodes - 1));
        const int bw    = std::max(1, std::min(beam_w, v3::kMaxFrontier));
        const __nv_bfloat16* emb = (d_embed_table != nullptr) ? d_embed_table : bound_embed_tokens;
        if (emb == nullptr) {
            throw std::runtime_error("RollingKvArDrafterV3::capture_gpu_tree_graph: no embed_tokens_gpu bound or passed");
        }
        const bool want_mapped = (d_tree_plan_mapped != nullptr);
        if (gpu_tree_graph_embed != emb ||
            gpu_tree_graph_ext_h != d_ext_h_prev ||
            gpu_tree_graph_tc_mode != use_tc_nvfp4 ||
            gpu_tree_graph_mapped_plan != want_mapped ||
            gpu_tree_graph_archb_mode != use_archb_fast ||
            gpu_tree_graph_l2_mode != use_archb_l2_cache ||
            gpu_tree_graph_fork_mode != use_archb_copy_fork) {
            destroy_gpu_tree_graphs();
            gpu_tree_graph_embed       = emb;
            gpu_tree_graph_ext_h       = d_ext_h_prev;
            gpu_tree_graph_tc_mode     = use_tc_nvfp4;
            gpu_tree_graph_mapped_plan = want_mapped;
            gpu_tree_graph_archb_mode  = use_archb_fast;
            gpu_tree_graph_l2_mode     = use_archb_l2_cache;
            gpu_tree_graph_fork_mode   = use_archb_copy_fork;
        }
        const bool has_oov = (oov_mode >= 0) ? (oov_mode != 0) : (active_oov_count() > 0);
        const int oov_idx  = (copy_head.enabled && has_oov) ? 1 : 0;
        auto& gexec = gpu_tree_graphs[oov_idx][cap_d][bw];
        if (gexec) { cudaGraphExecDestroy(gexec); gexec = nullptr; }

        OPTC_CK(cudaStreamSynchronize(stream));
        cudaGraph_t graph = nullptr;
        OPTC_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        enqueue_gpu_tree_body(cap_d, bw, emb, d_ext_h_prev, stream, (oov_idx != 0));
        OPTC_CK(cudaStreamEndCapture(stream, &graph));
        OPTC_CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(graph));
        OPTC_CK(cudaStreamSynchronize(stream));
    }

    void draft_tree_16_gpu_async(
        int32_t anchor_id,
        const __nv_bfloat16* d_anchor_h_tap,
        const DraftTree16Config& tcfg,
        cudaStream_t stream,
        const __nv_bfloat16* d_embed_table = nullptr
    ) const {
        const int pos0 = use_fresh_kv ? 0 : cur_pos;
        const int max_nodes = std::max(2, std::min(tcfg.max_nodes, kTreeVerifyMaxNodes));
        const int max_depth = std::max(1, std::min(tcfg.max_depth, kTreeVerifyMaxNodes - 1));
        const int beam_w    = std::max(1, std::min(tcfg.beam_width, v3::kMaxFrontier));
        const int k_branch  = std::max(1, std::min(tcfg.topk_per_node, v3::kTopKOut));
        const int min_k     = std::max(1, std::min(tcfg.min_k, max_depth));

        const __nv_bfloat16* emb = (d_embed_table != nullptr) ? d_embed_table : bound_embed_tokens;
        if (emb == nullptr) {
            throw std::runtime_error("RollingKvArDrafterV3::draft_tree_16_gpu_async: no embed_tokens_gpu bound or passed");
        }

        v3::ArStepStateDevice bounds{};
        fill_ctx_bounds(bounds, pos0);

        if (h_tree_init_mapped != nullptr && d_tree_init_mapped != nullptr) {
            h_tree_init_mapped->anchor_id             = anchor_id;
            h_tree_init_mapped->anchor_pos            = pos0;
            h_tree_init_mapped->ring_start_swa        = bounds.ring_start_swa;
            h_tree_init_mapped->ring_start_l4         = bounds.ring_start_l4;
            h_tree_init_mapped->n_active_ward_cent    = bounds.n_active_ward_cent;
            h_tree_init_mapped->n_oov                 = bounds.n_oov;
            h_tree_init_mapped->use_ext_h_prev        = (d_anchor_h_tap != nullptr) ? 1 : 0;
            h_tree_init_mapped->max_nodes             = max_nodes;
            h_tree_init_mapped->max_depth             = max_depth;
            h_tree_init_mapped->beam_w                = beam_w;
            h_tree_init_mapped->k_branch              = k_branch;
            h_tree_init_mapped->min_k                 = min_k;
            h_tree_init_mapped->conf_thresh           = tcfg.conf_thresh;
            h_tree_init_mapped->branch_ratio          = tcfg.branch_ratio;
            h_tree_init_mapped->preserve_greedy_spine = tcfg.preserve_greedy_spine ? 1 : 0;
            h_tree_init_mapped->pack_bucket_4         = tcfg.pack_bucket_4 ? 1 : 0;
            std::atomic_thread_fence(std::memory_order_release);
        } else {
            auto& ip = h_io_pinned->gpu_tree_init[gpu_tree_init_slot];
            gpu_tree_init_slot = (gpu_tree_init_slot + 1) & 7;
            ip.anchor_id             = anchor_id;
            ip.anchor_pos            = pos0;
            ip.ring_start_swa        = bounds.ring_start_swa;
            ip.ring_start_l4         = bounds.ring_start_l4;
            ip.n_active_ward_cent    = bounds.n_active_ward_cent;
            ip.n_oov                 = bounds.n_oov;
            ip.use_ext_h_prev        = (d_anchor_h_tap != nullptr) ? 1 : 0;
            ip.max_nodes             = max_nodes;
            ip.max_depth             = max_depth;
            ip.beam_w                = beam_w;
            ip.k_branch              = k_branch;
            ip.min_k                 = min_k;
            ip.conf_thresh           = tcfg.conf_thresh;
            ip.branch_ratio          = tcfg.branch_ratio;
            ip.preserve_greedy_spine = tcfg.preserve_greedy_spine ? 1 : 0;
            ip.pack_bucket_4         = tcfg.pack_bucket_4 ? 1 : 0;

            OPTC_CK(cudaMemcpyAsync(dGpuTreeInit, &ip, sizeof(v3::GpuTreeInitParams), cudaMemcpyHostToDevice, stream));
        }

        const int oov_idx = (copy_head.enabled && bounds.n_oov > 0) ? 1 : 0;
        if (use_cuda_graph) {
            const bool want_mapped = (d_tree_plan_mapped != nullptr);
            if (gpu_tree_graph_embed != emb ||
                gpu_tree_graph_ext_h != d_anchor_h_tap ||
                gpu_tree_graph_tc_mode != use_tc_nvfp4 ||
                gpu_tree_graph_mapped_plan != want_mapped ||
                gpu_tree_graph_archb_mode != use_archb_fast ||
                gpu_tree_graph_l2_mode != use_archb_l2_cache ||
                gpu_tree_graph_fork_mode != use_archb_copy_fork) {
                destroy_gpu_tree_graphs();
                gpu_tree_graph_embed       = emb;
                gpu_tree_graph_ext_h       = d_anchor_h_tap;
                gpu_tree_graph_tc_mode     = use_tc_nvfp4;
                gpu_tree_graph_mapped_plan = want_mapped;
                gpu_tree_graph_archb_mode  = use_archb_fast;
                gpu_tree_graph_l2_mode     = use_archb_l2_cache;
                gpu_tree_graph_fork_mode   = use_archb_copy_fork;
            }
            cudaGraphExec_t gexec = gpu_tree_graphs[oov_idx][max_depth][beam_w];
            if (gexec == nullptr) {
                // Reuse any larger captured depth graph for the same beam_w (avoids mid-decode capture on final rem < max_depth rounds!)
                for (int cd = max_depth + 1; cd < kTreeVerifyMaxNodes; ++cd) {
                    if (gpu_tree_graphs[oov_idx][cd][beam_w] != nullptr) {
                        gexec = gpu_tree_graphs[oov_idx][cd][beam_w];
                        break;
                    }
                }
            }
            if (gexec == nullptr) {
                capture_gpu_tree_graph(max_depth, beam_w, emb, stream, d_anchor_h_tap, oov_idx);
                gexec = gpu_tree_graphs[oov_idx][max_depth][beam_w];
            }
            OPTC_CK(cudaGraphLaunch(gexec, stream));
        } else {
            enqueue_gpu_tree_body(max_depth, beam_w, emb, d_anchor_h_tap, stream, (oov_idx != 0));
        }

        if (!(h_tree_plan_mapped != nullptr && d_tree_plan_mapped != nullptr)) {
            OPTC_CK(cudaMemcpyAsync(&h_io_pinned->tree_plan, dGpuTreePlan, sizeof(v3::GpuTreePlanMapped), cudaMemcpyDeviceToHost, stream));
        }
    }

    TreeVerifyPlan sync_and_read_gpu_tree_plan(
        cudaStream_t stream,
        int* out_stopped_depth = nullptr
    ) const {
        const v3::GpuTreePlanMapped* src_plan = nullptr;
        OPTC_CK(cudaStreamSynchronize(stream));
        if (h_tree_plan_mapped != nullptr && d_tree_plan_mapped != nullptr) {
            std::atomic_thread_fence(std::memory_order_acquire);
            src_plan = h_tree_plan_mapped;
        } else {
            src_plan = &h_io_pinned->tree_plan;
        }

        if (out_stopped_depth != nullptr) *out_stopped_depth = src_plan->stopped_depth;

        TreeVerifyPlan plan;
        plan.size = src_plan->size;
        for (int32_t i = 0; i < plan.size; ++i) {
            const size_t idx = static_cast<size_t>(i);
            plan.token_ids[idx]     = src_plan->token_ids[i];
            plan.parent_idx[idx]    = src_plan->parent_idx[i];
            plan.depth[idx]         = src_plan->depth[i];
            plan.cum_logp[idx]      = src_plan->cum_logp[i];
            plan.ancestor_mask[idx] = src_plan->ancestor_mask[i];
            plan.gdn_conv_tap[idx]  = {src_plan->gdn_conv_tap[i][0], src_plan->gdn_conv_tap[i][1], src_plan->gdn_conv_tap[i][2]};
            plan.ple_conv_tap[idx]  = {src_plan->ple_conv_tap[i][0], src_plan->ple_conv_tap[i][1], src_plan->ple_conv_tap[i][2]};
        }
        return plan;
    }

    TreeVerifyPlan draft_tree_16_gpu(
        int32_t anchor_id,
        const __nv_bfloat16* d_anchor_h_tap,
        const DraftTree16Config& tcfg,
        cudaStream_t stream,
        const __nv_bfloat16* d_embed_table,
        int* out_stopped_depth
    ) const {
        draft_tree_16_gpu_async(anchor_id, d_anchor_h_tap, tcfg, stream, d_embed_table);
        return sync_and_read_gpu_tree_plan(stream, out_stopped_depth);
    }

    // ---- Causal Confidence Width + Adaptive `Tree-16` Expansion (`draft_tree_16`) ----
    // Emits a ready-to-verify `TreeVerifyPlan` (`token_ids[T]`, `parent_idx[T]`, `depth[T]`,
    // `ancestor_mask[T]`, `gdn_conv_tap[T][3]`, `ple_conv_tap[T][3]`, optionally packed to `T in {4, 8, 12, 16}`).
    TreeVerifyPlan draft_tree_16(
        int32_t anchor_id,
        const __nv_bfloat16* d_anchor_h_tap, // optional fused 5-layer tap (nullptr -> RingTapCtx[cur_pos-1])
        const DraftTree16Config& tcfg,
        cudaStream_t stream,
        const __nv_bfloat16* d_embed_table = nullptr,
        int* out_stopped_depth = nullptr
    ) const {
        const int pos0 = use_fresh_kv ? 0 : cur_pos;
        if (cur_pos < 1 && d_anchor_h_tap == nullptr) {
            throw std::runtime_error("RollingKvArDrafterV3::draft_tree_16: cur_pos must be >= 1 or provide d_anchor_h_tap");
        }
        if (use_gpu_tree && can_use_gpu_tree()) {
            return draft_tree_16_gpu(anchor_id, d_anchor_h_tap, tcfg, stream, d_embed_table, out_stopped_depth);
        }
        const int max_nodes = std::max(2, std::min(tcfg.max_nodes, kTreeVerifyMaxNodes));
        const int max_depth = std::max(1, std::min(tcfg.max_depth, kTreeVerifyMaxNodes - 1));
        const int beam_w    = std::max(1, std::min(tcfg.beam_width, v3::kMaxFrontier));
        const int k_branch  = std::max(1, std::min(tcfg.topk_per_node, v3::kTopKOut));
        const int min_k     = std::max(1, std::min(tcfg.min_k, max_depth));

        struct PoolNode {
            DraftTreeCandidate cand;
            int32_t  kv_slot = -1;
            uint64_t anc_kv_mask = 0ULL;
        };

        std::vector<PoolNode> pool;
        pool.reserve(64);
        {
            PoolNode root;
            root.cand.token_id        = anchor_id;
            root.cand.parent_pool_idx = -1;
            root.cand.depth           = 0;
            root.cand.cum_logp        = 0.0f;
            root.cand.is_greedy_spine = true;
            root.kv_slot              = 0;
            root.anc_kv_mask          = 1u; // bit 0 = root slot
            pool.push_back(root);
        }

        // Depth 0: evaluate root anchor (node 0) at slot 0
        v3::ArStepStateDevice st0{};
        fill_ctx_bounds(st0, pos0);
        st0.n_tree_kv_prev    = 0;
        st0.use_ext_h_prev    = (d_anchor_h_tap != nullptr) ? 1 : 0;
        st0.token_ids[0]      = anchor_id;
        st0.positions[0]      = pos0;
        st0.parent_kv_slot[0] = -1;
        st0.dst_kv_slot[0]    = 0;
        st0.anc_kv_mask[0]    = 0u;
        auto out0 = step_ar(1, st0, stream, d_embed_table, d_anchor_h_tap);
        int n_kv_used = 1;

        // Expand depth 1 children from root logits
        std::vector<int32_t> frontier_pids;
        frontier_pids.reserve(beam_w);
        int32_t greedy_pid = -1;
        const int d1_take = std::min(std::max(beam_w, k_branch), v3::kTopKOut);
        const float p0_top1 = std::exp(out0.top8_logp[0][0]);
        for (int r = 0; r < d1_take; ++r) {
            const int32_t tid = out0.top8_tids[0][r];
            if (tid < 0) break;
            const float lp = std::min(0.0f, out0.top8_logp[0][r]);
            const int32_t pid = static_cast<int32_t>(pool.size());
            const bool is_g = (r == 0);
            if (is_g) greedy_pid = pid;
            PoolNode nd;
            nd.cand.token_id        = tid;
            nd.cand.parent_pool_idx = 0;
            nd.cand.depth           = 1;
            nd.cand.cum_logp        = lp;
            nd.cand.is_greedy_spine = is_g;
            nd.kv_slot              = -1;
            nd.anc_kv_mask          = 1u; // root slot 0
            pool.push_back(nd);

            const bool allow_frontier = (r == 0) || (tcfg.branch_ratio <= 0.0f) || (std::exp(lp) >= tcfg.branch_ratio * p0_top1);
            if (allow_frontier && static_cast<int>(frontier_pids.size()) < beam_w) {
                frontier_pids.push_back(pid);
            }
        }

        int stopped_depth = 1;

        // Depths d = 1 .. max_depth - 1: batch-evaluate frontier and propose depth (d + 1) children
        for (int d = 1; d < max_depth; ++d) {
            if (frontier_pids.empty()) break;

            // Strictly causal Confidence Width check BEFORE running depth `d` step!
            if (tcfg.conf_thresh > 0.0f && d >= min_k) {
                float max_frontier_prob = 0.0f;
                for (int32_t pid : frontier_pids) {
                    const float pr = std::exp(pool[static_cast<size_t>(pid)].cand.cum_logp);
                    if (pr > max_frontier_prob) max_frontier_prob = pr;
                }
                if (max_frontier_prob < tcfg.conf_thresh) break;
            }

            const int B_f = static_cast<int>(frontier_pids.size());
            if (n_kv_used + B_f > v3::kMaxTreeKvSlots) break;

            v3::ArStepStateDevice st{};
            fill_ctx_bounds(st, pos0);
            st.n_tree_kv_prev = n_kv_used;
            st.use_ext_h_prev = 0;
            for (int bi = 0; bi < B_f; ++bi) {
                const auto& nd = pool[static_cast<size_t>(frontier_pids[bi])];
                const int p_kv = pool[static_cast<size_t>(nd.cand.parent_pool_idx)].kv_slot;
                st.token_ids[bi]      = nd.cand.token_id;
                st.positions[bi]      = pos0 + d;
                st.parent_kv_slot[bi] = p_kv;
                st.dst_kv_slot[bi]    = n_kv_used + bi;
                st.anc_kv_mask[bi]    = nd.anc_kv_mask;
            }
            auto out_d = step_ar(B_f, st, stream, d_embed_table, nullptr);

            std::vector<int32_t> next_level_pids;
            next_level_pids.reserve(static_cast<size_t>(B_f) * k_branch);
            int32_t next_greedy_pid = -1;

            for (int bi = 0; bi < B_f; ++bi) {
                const int32_t pid = frontier_pids[bi];
                const int kv_slot = n_kv_used + bi;
                pool[static_cast<size_t>(pid)].kv_slot = kv_slot;
                const uint64_t anc_with_self = pool[static_cast<size_t>(pid)].anc_kv_mask | (1ULL << kv_slot);
                const float parent_lp = pool[static_cast<size_t>(pid)].cand.cum_logp;
                const float p_top1 = std::exp(out_d.top8_logp[bi][0]);

                for (int r = 0; r < k_branch; ++r) {
                    const int32_t tid = out_d.top8_tids[bi][r];
                    if (tid < 0) break;
                    const float step_lp = std::min(0.0f, out_d.top8_logp[bi][r]);
                    const float child_lp = parent_lp + step_lp;
                    const int32_t cid = static_cast<int32_t>(pool.size());
                    const bool is_g = (pid == greedy_pid && r == 0);
                    if (is_g) next_greedy_pid = cid;

                    PoolNode cnd;
                    cnd.cand.token_id        = tid;
                    cnd.cand.parent_pool_idx = pid;
                    cnd.cand.depth           = d + 1;
                    cnd.cand.cum_logp        = child_lp;
                    cnd.cand.is_greedy_spine = is_g;
                    cnd.kv_slot              = -1;
                    cnd.anc_kv_mask          = anc_with_self;
                    pool.push_back(cnd);

                    const bool allow_beam = (r == 0) || (tcfg.branch_ratio <= 0.0f) || (std::exp(step_lp) >= tcfg.branch_ratio * p_top1);
                    if (allow_beam) next_level_pids.push_back(cid);
                }
            }
            n_kv_used += B_f;
            stopped_depth = d + 1;
            greedy_pid = next_greedy_pid;

            std::sort(next_level_pids.begin(), next_level_pids.end(), [&](int32_t a, int32_t b) {
                const auto& ca = pool[static_cast<size_t>(a)].cand;
                const auto& cb = pool[static_cast<size_t>(b)].cand;
                if (ca.cum_logp != cb.cum_logp) return ca.cum_logp > cb.cum_logp;
                if (ca.token_id != cb.token_id) return ca.token_id < cb.token_id;
                return a < b;
            });
            frontier_pids.clear();
            const int take_f = std::min(beam_w, static_cast<int>(next_level_pids.size()));
            for (int i = 0; i < take_f; ++i) frontier_pids.push_back(next_level_pids[i]);
            if (tcfg.preserve_greedy_spine && greedy_pid >= 0 &&
                std::find(frontier_pids.begin(), frontier_pids.end(), greedy_pid) == frontier_pids.end()) {
                if (!frontier_pids.empty()) frontier_pids.back() = greedy_pid;
                else frontier_pids.push_back(greedy_pid);
            }
        }

        if (out_stopped_depth != nullptr) *out_stopped_depth = stopped_depth;

        std::vector<DraftTreeCandidate> cands;
        cands.reserve(pool.size());
        for (const auto& pn : pool) cands.push_back(pn.cand);

        int32_t target_nodes = std::min(max_nodes, static_cast<int32_t>(cands.size()));
        if (tcfg.pack_bucket_4) {
            int32_t useful = 1; // root
            if (tcfg.conf_thresh > 0.0f) {
                for (size_t i = 1; i < cands.size(); ++i) {
                    if (cands[i].is_greedy_spine || std::exp(cands[i].cum_logp) >= tcfg.conf_thresh) {
                        ++useful;
                    }
                }
            } else {
                useful = target_nodes;
            }
            const int32_t bucket = TreeVerifyPlan::pack_bucket_4(useful, max_nodes);
            if (bucket <= static_cast<int32_t>(cands.size())) {
                target_nodes = bucket;
            } else {
                const int32_t fl = (static_cast<int32_t>(cands.size()) / 4) * 4;
                target_nodes = (fl >= 4) ? fl : static_cast<int32_t>(cands.size());
            }
        }

        return TreeVerifyPlan::build_from_pool(cands, target_nodes, tcfg.preserve_greedy_spine);
    }

    // Convenience overload matching direct parameter call style:
    // `draft_tree_16(anchor_id, anchor_h_tap, max_depth, beam_width, conf_thresh, min_k, max_nodes, stream)`
    TreeVerifyPlan draft_tree_16(
        int32_t anchor_id,
        const __nv_bfloat16* d_anchor_h_tap,
        int32_t max_depth,
        int32_t beam_width,
        float conf_thresh,
        int32_t min_k,
        int32_t max_nodes,
        cudaStream_t stream,
        const __nv_bfloat16* d_embed_table = nullptr,
        bool pack_bucket_4 = true,
        int* out_stopped_depth = nullptr
    ) const {
        DraftTree16Config cfg;
        cfg.max_depth     = max_depth;
        cfg.beam_width    = beam_width;
        cfg.conf_thresh   = conf_thresh;
        cfg.min_k         = min_k;
        cfg.max_nodes     = max_nodes;
        cfg.pack_bucket_4 = pack_bucket_4;
        return draft_tree_16(anchor_id, d_anchor_h_tap, cfg, stream, d_embed_table, out_stopped_depth);
    }

private:
    void evict_next_l4_ward_window(cudaStream_t stream) {
        if (n_evict_win >= max_evict_win) {
            throw std::runtime_error("RollingKvArDrafterV3: exceeded max_evict_win=" + std::to_string(max_evict_win));
        }
        const int l_last = n_layers - 1;
        const size_t layer_ring_stride = static_cast<size_t>(ring_size) * n_kv * head_dim;
        const __nv_bfloat16* lK = dRingK + static_cast<size_t>(l_last) * layer_ring_stride;
        const __nv_bfloat16* lV = dRingV + static_cast<size_t>(l_last) * layer_ring_stride;

        const int N = ward_window;
        const size_t row_elems = static_cast<size_t>(n_kv) * head_dim;
        std::vector<__nv_bfloat16> h_win_k(static_cast<size_t>(N) * row_elems);
        std::vector<__nv_bfloat16> h_win_v(static_cast<size_t>(N) * row_elems);

        const int s0 = next_ward_pos % ring_size;
        const int seg1 = std::min(N, ring_size - s0);
        const int seg2 = N - seg1;
        OPTC_CK(cudaMemcpyAsync(h_win_k.data(), lK + static_cast<size_t>(s0) * row_elems, static_cast<size_t>(seg1) * row_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        OPTC_CK(cudaMemcpyAsync(h_win_v.data(), lV + static_cast<size_t>(s0) * row_elems, static_cast<size_t>(seg1) * row_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        if (seg2 > 0) {
            OPTC_CK(cudaMemcpyAsync(h_win_k.data() + static_cast<size_t>(seg1) * row_elems, lK, static_cast<size_t>(seg2) * row_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            OPTC_CK(cudaMemcpyAsync(h_win_v.data() + static_cast<size_t>(seg1) * row_elems, lV, static_cast<size_t>(seg2) * row_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        }
        OPTC_CK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> head_k(static_cast<size_t>(N) * head_dim), head_v(static_cast<size_t>(N) * head_dim);
        std::vector<__nv_bfloat16> cent_k_h(static_cast<size_t>(ward_k) * head_dim), cent_v_h(static_cast<size_t>(ward_k) * head_dim);
        std::vector<float> cent_lc_h(ward_k);
        std::vector<__nv_bfloat16> packed_k(static_cast<size_t>(ward_k) * row_elems), packed_v(static_cast<size_t>(ward_k) * row_elems);
        std::vector<float> packed_lc(static_cast<size_t>(ward_k) * n_kv);

        for (int kvh = 0; kvh < n_kv; ++kvh) {
            for (int t = 0; t < N; ++t) {
                std::memcpy(head_k.data() + static_cast<size_t>(t) * head_dim, h_win_k.data() + (static_cast<size_t>(t) * n_kv + kvh) * head_dim, static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
                std::memcpy(head_v.data() + static_cast<size_t>(t) * head_dim, h_win_v.data() + (static_cast<size_t>(t) * n_kv + kvh) * head_dim, static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
            }
            v3::ward_cluster_kv_head(head_k.data(), head_v.data(), N, ward_k, head_dim, cent_k_h.data(), cent_v_h.data(), cent_lc_h.data());
            for (int m = 0; m < ward_k; ++m) {
                std::memcpy(packed_k.data() + (static_cast<size_t>(m) * n_kv + kvh) * head_dim, cent_k_h.data() + static_cast<size_t>(m) * head_dim, static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
                std::memcpy(packed_v.data() + (static_cast<size_t>(m) * n_kv + kvh) * head_dim, cent_v_h.data() + static_cast<size_t>(m) * head_dim, static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));
                packed_lc[static_cast<size_t>(m) * n_kv + kvh] = cent_lc_h[m];
            }
        }

        const size_t dst_slot_base = static_cast<size_t>(n_evict_win) * ward_k;
        OPTC_CK(cudaMemcpyAsync(dL4CentK + dst_slot_base * row_elems, packed_k.data(), packed_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        OPTC_CK(cudaMemcpyAsync(dL4CentV + dst_slot_base * row_elems, packed_v.data(), packed_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        OPTC_CK(cudaMemcpyAsync(dL4CentLogCnt + dst_slot_base * n_kv, packed_lc.data(), packed_lc.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        OPTC_CK(cudaStreamSynchronize(stream));

        ++n_evict_win;
        next_ward_pos += ward_window;
    }
};

// ============================================================================
// Wave 10 #2: Zero-Training Hybrid `Super-Tree-16` Fusion
// Combines exact `shift=0` 1L V3-AR depth `1..D` tree (`v3_plan`) with 40-layer
// long-context 1P DualLane SoloSpec shifted predictions (`ss_plan`, `ss_topk_ids/lp`).
//   - Zero heap allocations on the hot path (fixed stack candidate trie <= 192 nodes)
//   - Guarantees strict topological ordering (`parent_idx[c] < c`), `token_ids[0] == anchor`,
//     `size == max_nodes` (16), `depth <= max_depth` (10), and ZERO duplicate sibling tokens
//     -> exact `0.000` Verifier KLD at BOTH `t = 0.0` AND `t > 0`!
// ============================================================================
struct V3TreeNodeInfo {
    int32_t token_id   = 0;
    int32_t parent_idx = -1;
    int32_t depth      = 0;
    float   cum_logp   = 0.0f;
    float   step_logp  = 0.0f;
};

inline int extract_v3_tree_nodes(
    const TreeVerifyPlan& plan,
    V3TreeNodeInfo* out_nodes,
    int max_out = kTreeVerifyMaxNodes
) {
    if (out_nodes == nullptr || max_out <= 0) return 0;
    const int n = std::max(0, std::min({plan.size, max_out, kTreeVerifyMaxNodes}));
    for (int i = 0; i < n; ++i) {
        const size_t ui = static_cast<size_t>(i);
        const int32_t par = plan.parent_idx[ui];
        const float clp = plan.cum_logp[ui];
        const float plp = (par >= 0 && par < i) ? plan.cum_logp[static_cast<size_t>(par)] : 0.0f;
        out_nodes[i].token_id   = plan.token_ids[ui];
        out_nodes[i].parent_idx = par;
        out_nodes[i].depth      = plan.depth[ui];
        out_nodes[i].cum_logp   = clp;
        out_nodes[i].step_logp  = (i == 0) ? 0.0f : std::min(0.0f, clp - plp);
    }
    return n;
}

inline bool validate_tree_unique_siblings(const TreeVerifyPlan& plan) {
    if (!plan.validate_invariants()) return false;
    for (int32_t i = 1; i < plan.size; ++i) {
        const int32_t pi = plan.parent_idx[static_cast<size_t>(i)];
        const int32_t ti = plan.token_ids[static_cast<size_t>(i)];
        for (int32_t j = i + 1; j < plan.size; ++j) {
            if (plan.parent_idx[static_cast<size_t>(j)] == pi &&
                plan.token_ids[static_cast<size_t>(j)] == ti) {
                return false;
            }
        }
    }
    return true;
}

inline TreeVerifyPlan fuse_supertree16_v3_and_solospec(
    int32_t anchor,
    const TreeVerifyPlan& v3_plan,
    const TreeVerifyPlan* ss_plan,
    const int32_t* ss_topk_ids,
    const float*   ss_topk_lp,
    int ss_B_d,
    int ss_K,
    int committed,
    float alpha_v3_d1 = 0.70f,
    float alpha_v3_d2 = 0.55f,
    float alpha_v3_d3 = 0.40f,
    int max_nodes = 16,
    int max_depth = 10,
    int32_t fallback_pad_tok = 248063
) {
    static constexpr int kMaxSuperPool = 192;
    const int cap_nodes = std::max(1, std::min(max_nodes, static_cast<int>(kTreeVerifyMaxNodes)));
    const int cap_depth = std::max(1, std::min(max_depth, static_cast<int>(kTreeVerifyMaxNodes - 1)));
    const float a1 = std::max(0.0f, std::min(1.0f, alpha_v3_d1));
    const float a2 = std::max(0.0f, std::min(1.0f, alpha_v3_d2));
    const float a3 = std::max(0.0f, std::min(1.0f, alpha_v3_d3));

    auto alpha_for_depth = [&](int d) -> float {
        if (d <= 1) return a1;
        if (d == 2) return a2;
        if (d == 3) return a3;
        return std::max(0.15f, a3 * 0.75f);
    };

    const bool has_ss_topk = (ss_topk_ids != nullptr && ss_topk_lp != nullptr && ss_B_d > 0 && ss_K > 0);
    auto ss_row_valid = [&](int d) -> bool {
        if (!has_ss_topk || d < 1) return false;
        const int r = committed + (d - 1);
        return (r >= 0 && r < ss_B_d);
    };
    auto lookup_ss_lp = [&](int d, int32_t tid, float& out_lp) -> bool {
        if (!ss_row_valid(d)) return false;
        const int r = committed + (d - 1);
        const int32_t* row_ids = ss_topk_ids + static_cast<size_t>(r) * ss_K;
        const float*   row_lp  = ss_topk_lp  + static_cast<size_t>(r) * ss_K;
        for (int k = 0; k < ss_K; ++k) {
            if (row_ids[k] == tid) {
                out_lp = std::min(0.0f, row_lp[k]);
                return true;
            }
        }
        return false;
    };

    struct SuperPoolNode {
        int32_t token_id    = 0;
        int32_t parent_idx  = -1;
        int32_t depth       = 0;
        float   step_logp   = 0.0f;
        float   cum_logp    = 0.0f;
        uint8_t from_v3     = 0;
        uint8_t from_ss     = 0;
        uint8_t has_v3_kids = 0;
    };

    std::array<SuperPoolNode, kMaxSuperPool> pool{};
    int pool_sz = 1;
    pool[0].token_id    = anchor;
    pool[0].parent_idx  = -1;
    pool[0].depth       = 0;
    pool[0].step_logp   = 0.0f;
    pool[0].cum_logp    = 0.0f;
    pool[0].from_v3     = 1;
    pool[0].from_ss     = 1;
    pool[0].has_v3_kids = 0;

    auto find_child = [&](int p_idx, int32_t tid) -> int {
        for (int i = p_idx + 1; i < pool_sz; ++i) {
            if (pool[static_cast<size_t>(i)].parent_idx == p_idx &&
                pool[static_cast<size_t>(i)].token_id == tid) {
                return i;
            }
        }
        return -1;
    };

    auto add_child = [&](int p_idx, int32_t tid, float step_lp, uint8_t f_v3, uint8_t f_ss) -> int {
        if (p_idx < 0 || p_idx >= pool_sz || tid < 0) return -1;
        const int d = pool[static_cast<size_t>(p_idx)].depth + 1;
        if (d > cap_depth) return -1;
        const int ex = find_child(p_idx, tid);
        if (ex >= 0) {
            pool[static_cast<size_t>(ex)].from_v3 |= f_v3;
            pool[static_cast<size_t>(ex)].from_ss |= f_ss;
            return ex;
        }
        if (pool_sz >= kMaxSuperPool) return -1;
        const float clp_step = std::min(0.0f, step_lp);
        const int cid = pool_sz++;
        auto& nd = pool[static_cast<size_t>(cid)];
        nd.token_id    = tid;
        nd.parent_idx  = p_idx;
        nd.depth       = d;
        nd.step_logp   = clp_step;
        nd.cum_logp    = pool[static_cast<size_t>(p_idx)].cum_logp + clp_step;
        nd.from_v3     = f_v3;
        nd.from_ss     = f_ss;
        nd.has_v3_kids = 0;
        return cid;
    };

    // 1) Ingest exact shift=0 V3-AR nodes (d = 1..D_v3), fusing with SoloSpec 40L shifted prior
    //    via exact calibrated mixture P_fused = alpha_d * P_v3 + (1 - alpha_d) * P_ss!
    //    (Boosts agreement tokens strongly while keeping confident V3-AR shift=0 tokens intact.)
    int v3_max_d = 0;
    std::array<int, kTreeVerifyMaxNodes> v3_to_pool{};
    v3_to_pool.fill(-1);
    if (v3_plan.size >= 2 && v3_plan.token_ids[0] == anchor) {
        std::array<V3TreeNodeInfo, kTreeVerifyMaxNodes> v3_nodes{};
        const int n_v3 = extract_v3_tree_nodes(v3_plan, v3_nodes.data(), kTreeVerifyMaxNodes);
        v3_to_pool[0] = 0;
        for (int i = 1; i < n_v3; ++i) {
            const auto& vn = v3_nodes[static_cast<size_t>(i)];
            if (vn.depth <= 0 || vn.depth > cap_depth || vn.parent_idx < 0 || vn.parent_idx >= i) continue;
            const int p_pool = v3_to_pool[static_cast<size_t>(vn.parent_idx)];
            if (p_pool < 0) continue;

            const float alpha_d = alpha_for_depth(vn.depth);
            float ss_lp = -60.0f;
            const bool in_ss = lookup_ss_lp(vn.depth, vn.token_id, ss_lp);
            float step_lp = vn.step_logp;
            if (ss_row_valid(vn.depth)) {
                const float p_v3 = std::exp(vn.step_logp);
                const float p_ss = in_ss ? std::exp(ss_lp) : 0.0f;
                const float p_mix = alpha_d * p_v3 + (1.0f - alpha_d) * p_ss;
                step_lp = std::min(0.0f, std::log(std::max(1e-12f, p_mix)));
            }
            const int cid = add_child(p_pool, vn.token_id, step_lp, /*f_v3=*/1, in_ss ? 1 : 0);
            if (cid >= 0) {
                v3_to_pool[static_cast<size_t>(i)] = cid;
                pool[static_cast<size_t>(p_pool)].has_v3_kids = 1;
                if (vn.depth > v3_max_d) v3_max_d = vn.depth;
            }
        }
    }

    // 2) Ingest SoloSpec 40L shifted tree (`ss_plan`) preserving long-context rare entities at d=1..3
    //    AND deep SoloSpec LiteTree spine continuations at d >= 4!
    std::array<int, kTreeVerifyMaxNodes> ss_to_pool{};
    ss_to_pool.fill(-1);
    if (ss_plan != nullptr && ss_plan->size >= 2 && ss_plan->token_ids[0] == anchor) {
        ss_to_pool[0] = 0;
        for (int i = 1; i < ss_plan->size; ++i) {
            const int32_t d = ss_plan->depth[static_cast<size_t>(i)];
            const int32_t sp = ss_plan->parent_idx[static_cast<size_t>(i)];
            const int32_t tid = ss_plan->token_ids[static_cast<size_t>(i)];
            if (d <= 0 || d > cap_depth || sp < 0 || sp >= i || tid < 0) continue;
            const int p_pool = ss_to_pool[static_cast<size_t>(sp)];
            if (p_pool < 0) continue;

            const int existing = find_child(p_pool, tid);
            if (existing >= 0) {
                pool[static_cast<size_t>(existing)].from_ss = 1;
                ss_to_pool[static_cast<size_t>(i)] = existing;
                continue;
            }

            float ss_lp = -2.5f;
            (void)lookup_ss_lp(d, tid, ss_lp);
            float step_lp = ss_lp;
            if (pool[static_cast<size_t>(p_pool)].has_v3_kids) {
                const float alpha_d = alpha_for_depth(d);
                const float p_mix = (1.0f - alpha_d) * std::exp(ss_lp);
                step_lp = std::min(0.0f, std::log(std::max(1e-12f, p_mix)));
            }
            const int cid = add_child(p_pool, tid, step_lp, /*f_v3=*/0, /*f_ss=*/1);
            if (cid >= 0) ss_to_pool[static_cast<size_t>(i)] = cid;
        }
    }

    // Also inject top-4 shifted SoloSpec d=1 candidates under root (protects 40L rare entities even if ss_plan was narrow)
    if (ss_row_valid(1)) {
        const int r0 = committed;
        const int n_add = std::min(ss_K, 4);
        const float alpha_1 = alpha_for_depth(1);
        for (int k = 0; k < n_add; ++k) {
            const int32_t tid = ss_topk_ids[static_cast<size_t>(r0) * ss_K + k];
            if (tid < 0 || tid == fallback_pad_tok) continue;
            if (find_child(0, tid) >= 0) continue;
            const float ss_lp = std::min(0.0f, ss_topk_lp[static_cast<size_t>(r0) * ss_K + k]);
            const float step_lp = pool[0].has_v3_kids
                ? std::min(0.0f, std::log(std::max(1e-12f, (1.0f - alpha_1) * std::exp(ss_lp))))
                : ss_lp;
            (void)add_child(0, tid, step_lp, /*f_v3=*/0, /*f_ss=*/1);
        }
    }

    // 3) Extend the top-3 highest-scoring V3-AR depth-D leaves (e.g. d=3) with SoloSpec 40L shifted
    //    continuations at d = D+1 .. min(cap_depth, ss_B_d - committed)!
    if (v3_max_d > 0 && has_ss_topk && committed + v3_max_d < ss_B_d) {
        std::array<int, kTreeVerifyMaxNodes> v3_leaves{};
        int n_leaves = 0;
        const int pool_before_ext = pool_sz;
        for (int i = 1; i < pool_before_ext; ++i) {
            const auto& nd = pool[static_cast<size_t>(i)];
            if (nd.from_v3 && nd.depth == v3_max_d && n_leaves < kTreeVerifyMaxNodes) {
                v3_leaves[static_cast<size_t>(n_leaves++)] = i;
            }
        }
        std::sort(v3_leaves.begin(), v3_leaves.begin() + n_leaves, [&](int a, int b) {
            const float la = pool[static_cast<size_t>(a)].cum_logp;
            const float lb = pool[static_cast<size_t>(b)].cum_logp;
            if (la != lb) return la > lb;
            return a < b;
        });
        const int n_ext_roots = std::min(n_leaves, 3);
        const int max_ext_d = std::min(cap_depth, ss_B_d - committed);
        for (int li = 0; li < n_ext_roots; ++li) {
            const int leaf_idx = v3_leaves[static_cast<size_t>(li)];
            int cur_spine = leaf_idx;
            for (int ext_d = v3_max_d + 1; ext_d <= max_ext_d; ++ext_d) {
                const int r = committed + (ext_d - 1);
                const int32_t* row_ids = ss_topk_ids + static_cast<size_t>(r) * ss_K;
                const float*   row_lp  = ss_topk_lp  + static_cast<size_t>(r) * ss_K;
                const int branch_k = (ext_d == v3_max_d + 1 && li < 2) ? std::min(ss_K, 2) : 1;
                int next_spine = -1;
                for (int k = 0; k < branch_k; ++k) {
                    const int32_t tid = row_ids[k];
                    if (tid < 0 || tid == fallback_pad_tok) continue;
                    const float step_lp = std::min(0.0f, row_lp[k]);
                    const int cid = add_child(cur_spine, tid, step_lp, /*f_v3=*/0, /*f_ss=*/1);
                    if (cid >= 0 && next_spine < 0) next_spine = cid;
                }
                if (next_spine < 0) break;
                cur_spine = next_spine;
            }
        }
    }

    // 4) Exact Bayes-optimal Top-`cap_nodes` rooted subtree selection (since step_logp <= 0,
    //    greedy parent-ready selection is mathematically identical to global Top-K subtree!).
    std::array<uint8_t, kMaxSuperPool> in_sel{};
    std::array<int, kTreeVerifyMaxNodes> sel{};
    in_sel[0] = 1;
    sel[0] = 0;
    int sel_cnt = 1;

    while (sel_cnt < cap_nodes) {
        int best_i = -1;
        float best_lp = -FLT_MAX;
        int best_d = 0x7fffffff;
        for (int i = 1; i < pool_sz; ++i) {
            if (in_sel[static_cast<size_t>(i)]) continue;
            const auto& nd = pool[static_cast<size_t>(i)];
            if (!in_sel[static_cast<size_t>(nd.parent_idx)]) continue;
            if (best_i < 0 || nd.cum_logp > best_lp ||
                (nd.cum_logp == best_lp && (nd.depth < best_d || (nd.depth == best_d && i < best_i)))) {
                best_i  = i;
                best_lp = nd.cum_logp;
                best_d  = nd.depth;
            }
        }
        if (best_i < 0) break;
        in_sel[static_cast<size_t>(best_i)] = 1;
        sel[static_cast<size_t>(sel_cnt++)] = best_i;
    }

    // Pad under root 0 with distinct token IDs if fewer than `cap_nodes` candidates existed
    // (guarantees exact `size == cap_nodes` for 1P DualLane T_ver=16 graph AND 0 duplicate siblings!).
    int32_t pad_cand = std::max<int32_t>(0, fallback_pad_tok);
    while (sel_cnt < cap_nodes && pool_sz < kMaxSuperPool) {
        while (find_child(0, pad_cand) >= 0) {
            pad_cand = (pad_cand > 0) ? (pad_cand - 1) : (fallback_pad_tok + 1);
        }
        const int cid = add_child(0, pad_cand, -30.0f, /*f_v3=*/0, /*f_ss=*/0);
        if (cid < 0) break;
        in_sel[static_cast<size_t>(cid)] = 1;
        sel[static_cast<size_t>(sel_cnt++)] = cid;
        pad_cand = (pad_cand > 0) ? (pad_cand - 1) : 0;
    }

    // Topological sort: ascending depth, descending cum_logp, ascending pool_idx (node 0 stays root!)
    std::sort(sel.begin(), sel.begin() + sel_cnt, [&](int a, int b) {
        const auto& na = pool[static_cast<size_t>(a)];
        const auto& nb = pool[static_cast<size_t>(b)];
        if (na.depth != nb.depth) return na.depth < nb.depth;
        if (na.cum_logp != nb.cum_logp) return na.cum_logp > nb.cum_logp;
        return a < b;
    });

    std::array<int, kMaxSuperPool> pool_to_tree{};
    pool_to_tree.fill(-1);
    for (int ti = 0; ti < sel_cnt; ++ti) {
        pool_to_tree[static_cast<size_t>(sel[static_cast<size_t>(ti)])] = ti;
    }

    TreeVerifyPlan plan;
    plan.size = static_cast<int32_t>(sel_cnt);
    for (int ti = 0; ti < sel_cnt; ++ti) {
        const auto& nd = pool[static_cast<size_t>(sel[static_cast<size_t>(ti)])];
        plan.token_ids[static_cast<size_t>(ti)]  = nd.token_id;
        plan.parent_idx[static_cast<size_t>(ti)] = (ti == 0) ? -1 : pool_to_tree[static_cast<size_t>(nd.parent_idx)];
        plan.cum_logp[static_cast<size_t>(ti)]   = nd.cum_logp;
    }
    plan.compute_derived_tables();
    return plan;
}

} // namespace optc
