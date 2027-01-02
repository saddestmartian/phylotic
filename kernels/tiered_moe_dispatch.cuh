#pragma once
// Heterogeneous 3-Tier Mega-MoE Dispatch Kernels (`kernels/tiered_moe_dispatch.cuh`)
//
// Blackwell `sm_120a` (`-rdc=false` safe, zero ODR conflicts) MXFP4 (`E2M1` group-32 `UE8M0`)
// decode & shared-routing micro-batch MoE kernels operating on contiguous per-expert VRAM slabs
// (Tier 0 hot-expert cache pool OR Tier 1 PCIe-streamed cold-expert scratch ring).
//
// Key Invariants:
//   - Contiguous per-expert slab addressing: each expert (gate + up + down q4 & UE8M0 scales)
//     lives in a single 4 KiB-aligned slab so one `cudaMemcpyAsync` transfers an entire expert.
//   - Exact Parity Contract:
//       * `PCIE_ASYNC_STREAM` & verify-time async swap: strict `0-ULP` FP32 & BF16 invariance
//         vs All-VRAM GPU reference (every active expert writes its canonical router-slot buffer
//         `Y_slots[t, orig_k, H]`, reduced in exact `k = 0..K-1` order with ZERO `atomicAdd`).
//       * `CPU_SIMULTANEOUS_AVX2`: `<= 5e-5` FP32 / `cos >= 0.9999999` / `TVD=0` parity vs
//         GPU (tiny FP32 delta comes strictly from `--use_fast_math` `__expf` & SIMD tree order).
//   - Hardware Cleanliness (`sm_120a`):
//       * 0 B register spills, 0 B stack frame, 0 B local memory
//       * 0 B static/dynamic SMEM (high occupancy across all SMs)
//       * 0 `(LDG|STG|LDGSTS) [R+UR]` SASS traps

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "nvfp4_codec.cuh"
#include "optc/tiered_moe_cache.hpp"

namespace optc::kernels::tiered_moe {

struct ExpertSlabOffsets {
    uint64_t gate_q4_off   = 0;
    uint64_t gate_sc_off   = 0;
    uint64_t up_q4_off     = 0;
    uint64_t up_sc_off     = 0;
    uint64_t down_q4_off   = 0;
    uint64_t down_sc_off   = 0;
    uint64_t slab_bytes    = 0;
};

__device__ __forceinline__ float ue8m0_to_f32_dev(uint8_t e) {
    if (e == 0xFFu) return 0.0f;
    if (e == 0x00u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float mxfp4_row_dot_bf16_lane(
    const uint8_t*       __restrict__ w_q4_row,
    const uint8_t*       __restrict__ w_sc_row,
    const __nv_bfloat16* __restrict__ x_row,
    int K,
    int lane
) {
    const int n_g32 = K >> 5;
    float acc = 0.0f;
    for (int g32 = lane; g32 < n_g32; g32 += 32) {
        const size_t q4_byte_off = static_cast<size_t>(g32) << 4;
        const uint4 wq = *reinterpret_cast<const uint4*>(w_q4_row + q4_byte_off);
        const float sc = ue8m0_to_f32_dev(w_sc_row[g32]);
        const __nv_bfloat16* xb = x_row + (static_cast<size_t>(g32) << 5);

        float blk_dot = 0.0f;
        const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            __half2 wh[4];
            optc::kernels::e2m1x8_to_fp16x8(words[u], wh);
            const uint4 xv = *reinterpret_cast<const uint4*>(xb + (u << 3));
            const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __half22float2(wh[j]);
                const float2 xf = __bfloat1622float2(b2[j]);
                blk_dot = fmaf(wf.x, xf.x, blk_dot);
                blk_dot = fmaf(wf.y, xf.y, blk_dot);
            }
        }
        acc = fmaf(blk_dot, sc, acc);
    }
    return acc;
}

__device__ __forceinline__ float mxfp4_row_dot_f32_lane(
    const uint8_t* __restrict__ w_q4_row,
    const uint8_t* __restrict__ w_sc_row,
    const float*   __restrict__ x_row,
    int K,
    int lane
) {
    const int n_g32 = K >> 5;
    float acc = 0.0f;
    for (int g32 = lane; g32 < n_g32; g32 += 32) {
        const size_t q4_byte_off = static_cast<size_t>(g32) << 4;
        const uint4 wq = *reinterpret_cast<const uint4*>(w_q4_row + q4_byte_off);
        const float sc = ue8m0_to_f32_dev(w_sc_row[g32]);
        const float* xb = x_row + (static_cast<size_t>(g32) << 5);

        float blk_dot = 0.0f;
        const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            __half2 wh[4];
            optc::kernels::e2m1x8_to_fp16x8(words[u], wh);
            const float4 x0 = *reinterpret_cast<const float4*>(xb + (u << 3));
            const float4 x1 = *reinterpret_cast<const float4*>(xb + (u << 3) + 4);
            const float2 w0 = __half22float2(wh[0]);
            const float2 w1 = __half22float2(wh[1]);
            const float2 w2 = __half22float2(wh[2]);
            const float2 w3 = __half22float2(wh[3]);
            blk_dot = fmaf(w0.x, x0.x, blk_dot);
            blk_dot = fmaf(w0.y, x0.y, blk_dot);
            blk_dot = fmaf(w1.x, x0.z, blk_dot);
            blk_dot = fmaf(w1.y, x0.w, blk_dot);
            blk_dot = fmaf(w2.x, x1.x, blk_dot);
            blk_dot = fmaf(w2.y, x1.y, blk_dot);
            blk_dot = fmaf(w3.x, x1.z, blk_dot);
            blk_dot = fmaf(w3.y, x1.w, blk_dot);
        }
        acc = fmaf(blk_dot, sc, acc);
    }
    return acc;
}

template <int ACT_MODE = 0>
static __global__ __launch_bounds__(128, 6)
void tiered_moe_mxfp4_gate_up_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t*       __restrict__ pool_base,
    ExpertSlabOffsets                 off,
    const int32_t*       __restrict__ slot_ids,
    const int32_t*       __restrict__ orig_k_ids,
    float*               __restrict__ mid_slots,
    int num_active, int T, int K, int H, int I,
    float clamp_scale
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int aidx = static_cast<int>(blockIdx.y);
    const int tok  = static_cast<int>(blockIdx.z);
    if (row >= I || aidx >= num_active || tok >= T) return;

    const int slot = slot_ids[aidx];
    const int ok   = orig_k_ids[aidx];
    if (slot < 0 || ok < 0 || ok >= K) return;

    const uint8_t* slab = pool_base + static_cast<size_t>(slot) * static_cast<size_t>(off.slab_bytes);
    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * static_cast<size_t>(H);

    const size_t q4_row_stride = static_cast<size_t>(H >> 1);
    const size_t sc_row_stride = static_cast<size_t>(H >> 5);

    const uint8_t* up_q4 = slab + static_cast<size_t>(off.up_q4_off) + static_cast<size_t>(row) * q4_row_stride;
    const uint8_t* up_sc = slab + static_cast<size_t>(off.up_sc_off) + static_cast<size_t>(row) * sc_row_stride;
    float up_acc = mxfp4_row_dot_bf16_lane(up_q4, up_sc, x_row, H, lane);

    float gate_acc = 0.0f;
    if constexpr (ACT_MODE == 0) {
        const uint8_t* g_q4 = slab + static_cast<size_t>(off.gate_q4_off) + static_cast<size_t>(row) * q4_row_stride;
        const uint8_t* g_sc = slab + static_cast<size_t>(off.gate_sc_off) + static_cast<size_t>(row) * sc_row_stride;
        gate_acc = mxfp4_row_dot_bf16_lane(g_q4, g_sc, x_row, H, lane);
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        up_acc += __shfl_down_sync(0xffffffffu, up_acc, o);
        if constexpr (ACT_MODE == 0) {
            gate_acc += __shfl_down_sync(0xffffffffu, gate_acc, o);
        }
    }

    if (lane == 0) {
        float val = 0.0f;
        if constexpr (ACT_MODE == 0) {
            const float sig = 1.0f / (1.0f + __expf(-gate_acc));
            val = (gate_acc * sig) * up_acc;
        } else {
            const float r = fmaxf(up_acc, 0.0f);
            const float sq = r * r;
            val = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(sq / clamp_scale)) : sq;
        }
        const size_t dst_idx = (static_cast<size_t>(tok) * static_cast<size_t>(K) + static_cast<size_t>(ok)) *
                               static_cast<size_t>(I) + static_cast<size_t>(row);
        mid_slots[dst_idx] = val;
    }
}

static __global__ __launch_bounds__(128, 6)
void tiered_moe_mxfp4_down_proj_kernel(
    const float*   __restrict__ mid_slots,
    const uint8_t* __restrict__ pool_base,
    ExpertSlabOffsets           off,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ orig_k_ids,
    float*         __restrict__ Y_slots,
    int num_active, int T, int K, int H, int I
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int aidx = static_cast<int>(blockIdx.y);
    const int tok  = static_cast<int>(blockIdx.z);
    if (row >= H || aidx >= num_active || tok >= T) return;

    const int slot = slot_ids[aidx];
    const int ok   = orig_k_ids[aidx];
    if (slot < 0 || ok < 0 || ok >= K) return;

    const uint8_t* slab = pool_base + static_cast<size_t>(slot) * static_cast<size_t>(off.slab_bytes);
    const size_t q4_row_stride = static_cast<size_t>(I >> 1);
    const size_t sc_row_stride = static_cast<size_t>(I >> 5);
    const uint8_t* d_q4 = slab + static_cast<size_t>(off.down_q4_off) + static_cast<size_t>(row) * q4_row_stride;
    const uint8_t* d_sc = slab + static_cast<size_t>(off.down_sc_off) + static_cast<size_t>(row) * sc_row_stride;

    const float* mid_row = mid_slots +
        (static_cast<size_t>(tok) * static_cast<size_t>(K) + static_cast<size_t>(ok)) * static_cast<size_t>(I);

    float acc = mxfp4_row_dot_f32_lane(d_q4, d_sc, mid_row, I, lane);

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, o);
    }

    if (lane == 0) {
        const size_t dst_idx = (static_cast<size_t>(tok) * static_cast<size_t>(K) + static_cast<size_t>(ok)) *
                               static_cast<size_t>(H) + static_cast<size_t>(row);
        Y_slots[dst_idx] = acc;
    }
}

static __global__ __launch_bounds__(256, 4)
void tiered_moe_weighted_reduce_kernel(
    const float*   __restrict__ Y_slots,
    const float*   __restrict__ topk_wts,
    const uint8_t* __restrict__ active_mask,
    float*         __restrict__ Y_out_f32,
    __nv_bfloat16* __restrict__ Y_out_bf16,
    int T, int K, int H,
    bool per_tok_wts
) {
    const int h   = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    if (h >= H || tok >= T) return;

    const float* w_ptr = per_tok_wts ? (topk_wts + static_cast<size_t>(tok) * static_cast<size_t>(K)) : topk_wts;
    const size_t base = static_cast<size_t>(tok) * static_cast<size_t>(K) * static_cast<size_t>(H) +
                        static_cast<size_t>(h);

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        if (active_mask == nullptr || active_mask[k] != 0u) {
            const float v = Y_slots[base + static_cast<size_t>(k) * static_cast<size_t>(H)];
            sum = fmaf(w_ptr[k], v, sum);
        }
    }

    const size_t out_idx = static_cast<size_t>(tok) * static_cast<size_t>(H) + static_cast<size_t>(h);
    if (Y_out_f32 != nullptr) {
        Y_out_f32[out_idx] = sum;
    }
    if (Y_out_bf16 != nullptr) {
        Y_out_bf16[out_idx] = __float2bfloat16(sum);
    }
}

template <int ACT_MODE = 0>
static __global__ __launch_bounds__(128, 6)
void tiered_moe_mxfp4_single_gate_up_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t*       __restrict__ slab_ptr,
    ExpertSlabOffsets                 off,
    float*               __restrict__ mid_slots,
    int orig_k, int T, int K, int H, int I,
    float clamp_scale
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int tok  = static_cast<int>(blockIdx.y);
    if (row >= I || tok >= T || orig_k < 0 || orig_k >= K) return;

    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * static_cast<size_t>(H);
    const size_t q4_row_stride = static_cast<size_t>(H >> 1);
    const size_t sc_row_stride = static_cast<size_t>(H >> 5);

    const uint8_t* up_q4 = slab_ptr + static_cast<size_t>(off.up_q4_off) + static_cast<size_t>(row) * q4_row_stride;
    const uint8_t* up_sc = slab_ptr + static_cast<size_t>(off.up_sc_off) + static_cast<size_t>(row) * sc_row_stride;
    float up_acc = mxfp4_row_dot_bf16_lane(up_q4, up_sc, x_row, H, lane);

    float gate_acc = 0.0f;
    if constexpr (ACT_MODE == 0) {
        const uint8_t* g_q4 = slab_ptr + static_cast<size_t>(off.gate_q4_off) + static_cast<size_t>(row) * q4_row_stride;
        const uint8_t* g_sc = slab_ptr + static_cast<size_t>(off.gate_sc_off) + static_cast<size_t>(row) * sc_row_stride;
        gate_acc = mxfp4_row_dot_bf16_lane(g_q4, g_sc, x_row, H, lane);
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        up_acc += __shfl_down_sync(0xffffffffu, up_acc, o);
        if constexpr (ACT_MODE == 0) {
            gate_acc += __shfl_down_sync(0xffffffffu, gate_acc, o);
        }
    }

    if (lane == 0) {
        float val = 0.0f;
        if constexpr (ACT_MODE == 0) {
            const float sig = 1.0f / (1.0f + __expf(-gate_acc));
            val = (gate_acc * sig) * up_acc;
        } else {
            const float r = fmaxf(up_acc, 0.0f);
            const float sq = r * r;
            val = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(sq / clamp_scale)) : sq;
        }
        const size_t dst_idx = (static_cast<size_t>(tok) * static_cast<size_t>(K) + static_cast<size_t>(orig_k)) *
                               static_cast<size_t>(I) + static_cast<size_t>(row);
        mid_slots[dst_idx] = val;
    }
}

static __global__ __launch_bounds__(128, 6)
void tiered_moe_mxfp4_single_down_proj_kernel(
    const float*   __restrict__ mid_slots,
    const uint8_t* __restrict__ slab_ptr,
    ExpertSlabOffsets           off,
    float*         __restrict__ Y_slots,
    int orig_k, int T, int K, int H, int I
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int tok  = static_cast<int>(blockIdx.y);
    if (row >= H || tok >= T || orig_k < 0 || orig_k >= K) return;

    const size_t q4_row_stride = static_cast<size_t>(I >> 1);
    const size_t sc_row_stride = static_cast<size_t>(I >> 5);
    const uint8_t* d_q4 = slab_ptr + static_cast<size_t>(off.down_q4_off) + static_cast<size_t>(row) * q4_row_stride;
    const uint8_t* d_sc = slab_ptr + static_cast<size_t>(off.down_sc_off) + static_cast<size_t>(row) * sc_row_stride;

    const float* mid_row = mid_slots +
        (static_cast<size_t>(tok) * static_cast<size_t>(K) + static_cast<size_t>(orig_k)) * static_cast<size_t>(I);

    float acc = mxfp4_row_dot_f32_lane(d_q4, d_sc, mid_row, I, lane);

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, o);
    }

    if (lane == 0) {
        const size_t dst_idx = (static_cast<size_t>(tok) * static_cast<size_t>(K) + static_cast<size_t>(orig_k)) *
                               static_cast<size_t>(H) + static_cast<size_t>(row);
        Y_slots[dst_idx] = acc;
    }
}

// ============================================================================
// Host Launch Wrappers
// ============================================================================
template <int ACT_MODE = 0>
inline void launch_tiered_moe_gate_up(
    const __nv_bfloat16* X,
    const uint8_t* pool_base,
    const ExpertSlabOffsets& off,
    const int32_t* slot_ids,
    const int32_t* orig_k_ids,
    float* mid_slots,
    int num_active, int T, int K, int H, int I,
    float clamp_scale = 16.0f,
    cudaStream_t stream = nullptr
) {
    if (num_active <= 0 || T <= 0 || H <= 0 || I <= 0) return;
    dim3 grid(static_cast<unsigned>((I + 3) / 4),
              static_cast<unsigned>(num_active),
              static_cast<unsigned>(T));
    tiered_moe_mxfp4_gate_up_kernel<ACT_MODE><<<grid, 128, 0, stream>>>(
        X, pool_base, off, slot_ids, orig_k_ids, mid_slots, num_active, T, K, H, I, clamp_scale);
}

inline void launch_tiered_moe_down_proj(
    const float* mid_slots,
    const uint8_t* pool_base,
    const ExpertSlabOffsets& off,
    const int32_t* slot_ids,
    const int32_t* orig_k_ids,
    float* Y_slots,
    int num_active, int T, int K, int H, int I,
    cudaStream_t stream = nullptr
) {
    if (num_active <= 0 || T <= 0 || H <= 0 || I <= 0) return;
    dim3 grid(static_cast<unsigned>((H + 3) / 4),
              static_cast<unsigned>(num_active),
              static_cast<unsigned>(T));
    tiered_moe_mxfp4_down_proj_kernel<<<grid, 128, 0, stream>>>(
        mid_slots, pool_base, off, slot_ids, orig_k_ids, Y_slots, num_active, T, K, H, I);
}

template <int ACT_MODE = 0>
inline void launch_tiered_moe_single_expert(
    const __nv_bfloat16* X,
    const uint8_t* slab_ptr,
    const ExpertSlabOffsets& off,
    float* mid_slots,
    float* Y_slots,
    int orig_k, int T, int K, int H, int I,
    float clamp_scale = 16.0f,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || H <= 0 || I <= 0 || orig_k < 0 || orig_k >= K) return;
    dim3 grid_gu(static_cast<unsigned>((I + 3) / 4), static_cast<unsigned>(T));
    tiered_moe_mxfp4_single_gate_up_kernel<ACT_MODE><<<grid_gu, 128, 0, stream>>>(
        X, slab_ptr, off, mid_slots, orig_k, T, K, H, I, clamp_scale);
    dim3 grid_dn(static_cast<unsigned>((H + 3) / 4), static_cast<unsigned>(T));
    tiered_moe_mxfp4_single_down_proj_kernel<<<grid_dn, 128, 0, stream>>>(
        mid_slots, slab_ptr, off, Y_slots, orig_k, T, K, H, I);
}

inline void launch_tiered_moe_weighted_reduce(
    const float* Y_slots,
    const float* topk_wts,
    const uint8_t* active_mask,
    float* Y_out_f32,
    __nv_bfloat16* Y_out_bf16,
    int T, int K, int H,
    bool per_tok_wts = false,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || K <= 0 || H <= 0) return;
    dim3 grid(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(T));
    tiered_moe_weighted_reduce_kernel<<<grid, 256, 0, stream>>>(
        Y_slots, topk_wts, active_mask, Y_out_f32, Y_out_bf16, T, K, H, per_tok_wts);
}

inline ExpertSlabOffsets to_kernel_slab_offsets(const optc::tiered_moe::ExpertSlotLayout& l) noexcept {
    ExpertSlabOffsets o{};
    o.gate_q4_off = l.gate_q4_off;
    o.gate_sc_off = l.gate_sc_off;
    o.up_q4_off   = l.up_q4_off;
    o.up_sc_off   = l.up_sc_off;
    o.down_q4_off = l.down_q4_off;
    o.down_sc_off = l.down_sc_off;
    o.slab_bytes  = l.slab_bytes;
    return o;
}

// ============================================================================
// Structured Dispatch Parameter Block (`TieredMoeDispatchParams`)
//   Note on `T`: `T == 1` is standard decode. `T > 1` applies `topk_ids[K]`
//   and `topk_wts[K]` as **shared routing across all `T` tokens** (e.g.,
//   same-expert micro-batch / speculative verify amortization upper bound).
// ============================================================================
struct TieredMoeDispatchParams {
    int                                      layer               = 0;
    const __nv_bfloat16*                     d_X                 = nullptr; // [T, H] BF16 on GPU
    const float*                             h_x_f32_opt         = nullptr; // Optional host [T, H] FP32 (nullptr -> real D2H!)
    int                                      T                   = 1;       // Shared-routing token count (1..max_T)
    const int32_t*                           topk_ids            = nullptr; // [K]
    const float*                             topk_wts            = nullptr; // [K]
    optc::tiered_moe::ColdExecutionStrategy  strategy            = optc::tiered_moe::ColdExecutionStrategy::CPU_SIMULTANEOUS_AVX2;
    float*                                   d_Y_out_f32         = nullptr; // [T, H] FP32 (nullable)
    __nv_bfloat16*                           d_Y_out_bf16        = nullptr; // [T, H] BF16 (nullable)
    cudaStream_t                             st_compute          = nullptr;
    optc::tiered_moe::Tier2NvmeExpertStore*  tier2_opt           = nullptr;
    const optc::tiered_moe::MicroSkipPolicy* skip_policy_opt     = nullptr;
    bool                                     enable_async_swap   = false;
    int                                      max_swaps_per_step  = 1;
    float                                    hybrid_cpu_fraction = 0.5f;
    bool                                     sync_end            = true;
    optc::tiered_moe::TieredMoeStepStats*    out_stats           = nullptr;
};

// ============================================================================
// Production Reusable 3-Tier Heterogeneous MoE Layer Runner
//   - Refcount-pins every Tier-1 cold slab for the full lifetime of its DMA / CPU compute
//     (and rolls back unmapped Tier-1 slots cleanly if a Tier-2 NVMe read fails).
//   - Orders `st_compute -> st_cold_h2d_` via `ev_x_ready_` before D2H of `d_X`.
//   - Synchronizes single-buffered pinned host staging before reuse under `sync_end == false`.
//   - Strict 0 B VRAM leak on `release()` (unconditionally drains streams & frees all handles).
// ============================================================================
class TieredMoeLayerRunner {
public:
    static constexpr int kMaxTopK    = 32;
    static constexpr int kMaxScratch = 32;

    TieredMoeLayerRunner() = default;
    ~TieredMoeLayerRunner() { release(); }

    TieredMoeLayerRunner(const TieredMoeLayerRunner&) = delete;
    TieredMoeLayerRunner& operator=(const TieredMoeLayerRunner&) = delete;

    bool allocate(const optc::tiered_moe::TieredMoeShape& shape, int max_T = 16) {
        release();
        if (!shape.valid() || shape.quant_kind != optc::tiered_moe::SlabQuantKind::MXFP4_G32 ||
            shape.top_k > kMaxTopK || max_T <= 0) return false;
        shape_  = shape;
        layout_ = optc::tiered_moe::ExpertSlotLayout::compute(shape);
        koff_   = to_kernel_slab_offsets(layout_);
        max_T_  = max_T;

        size_t tk = 0, mid_elems = 0, mid_bytes = 0, yslot_elems = 0, yslot_bytes = 0, x_elems = 0, x_bytes = 0;
        if (!optc::tiered_moe::checked_mul_size(static_cast<size_t>(max_T_), static_cast<size_t>(shape_.top_k), tk) ||
            !optc::tiered_moe::checked_mul_size(tk, static_cast<size_t>(shape_.inter_dim), mid_elems) ||
            !optc::tiered_moe::checked_mul_size(mid_elems, sizeof(float), mid_bytes) ||
            !optc::tiered_moe::checked_mul_size(tk, static_cast<size_t>(shape_.hidden_dim), yslot_elems) ||
            !optc::tiered_moe::checked_mul_size(yslot_elems, sizeof(float), yslot_bytes) ||
            !optc::tiered_moe::checked_mul_size(static_cast<size_t>(max_T_), static_cast<size_t>(shape_.hidden_dim), x_elems) ||
            !optc::tiered_moe::checked_mul_size(x_elems, sizeof(__nv_bfloat16), x_bytes)) {
            release();
            return false;
        }

        if (cudaMalloc(&d_mid_slots_, mid_bytes) != cudaSuccess ||
            cudaMalloc(&d_y_slots_, yslot_bytes) != cudaSuccess ||
            cudaMalloc(&d_slot_ids_, kMaxTopK * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_orig_k_ids_, kMaxTopK * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_topk_wts_, kMaxTopK * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_active_mask_, kMaxTopK * sizeof(uint8_t)) != cudaSuccess) {
            release();
            return false;
        }

        if (cudaHostAlloc(&h_slot_ids_, kMaxTopK * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_orig_k_ids_, kMaxTopK * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_topk_wts_, kMaxTopK * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_active_mask_, kMaxTopK * sizeof(uint8_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_x_bf16_, x_bytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_y_cold_pinned_, yslot_bytes, cudaHostAllocDefault) != cudaSuccess) {
            release();
            return false;
        }

        if (cudaStreamCreateWithFlags(&st_cold_h2d_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_x_ready_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_host_staging_done_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_pcie_t1_done_, cudaEventDisableTiming) != cudaSuccess) {
            release();
            return false;
        }
        for (int i = 0; i < kMaxTopK; ++i) {
            if (cudaEventCreateWithFlags(&ev_cold_h2d_done_[i], cudaEventDisableTiming) != cudaSuccess) {
                release();
                return false;
            }
        }
        for (int i = 0; i < kMaxScratch; ++i) {
            if (cudaEventCreateWithFlags(&ev_scratch_done_[i], cudaEventDisableTiming) != cudaSuccess) {
                release();
                return false;
            }
        }

        cpu_x_f32_.resize(x_elems);
        cpu_mid_buf_.resize(mid_elems);
        pending_pcie_t1_slots_.reserve(kMaxTopK);
        for (int i = 0; i < kMaxScratch; ++i) scratch_used_[i] = false;
        host_staging_pending_ = false;
        allocated_ = true;
        return true;
    }

    void release() noexcept {
        if (st_cold_h2d_ != nullptr) {
            (void)cudaStreamSynchronize(st_cold_h2d_);
        }
        if (host_staging_pending_ && ev_host_staging_done_ != nullptr) {
            (void)cudaEventSynchronize(ev_host_staging_done_);
            host_staging_pending_ = false;
        }
        release_pending_pcie_pins(/*sync_first=*/true);

        for (int i = 0; i < kMaxTopK; ++i) {
            if (ev_cold_h2d_done_[i] != nullptr) { (void)cudaEventDestroy(ev_cold_h2d_done_[i]); ev_cold_h2d_done_[i] = nullptr; }
        }
        for (int i = 0; i < kMaxScratch; ++i) {
            if (ev_scratch_done_[i] != nullptr) { (void)cudaEventDestroy(ev_scratch_done_[i]); ev_scratch_done_[i] = nullptr; }
        }
        if (ev_pcie_t1_done_ != nullptr)      { (void)cudaEventDestroy(ev_pcie_t1_done_); ev_pcie_t1_done_ = nullptr; }
        if (ev_host_staging_done_ != nullptr) { (void)cudaEventDestroy(ev_host_staging_done_); ev_host_staging_done_ = nullptr; }
        if (ev_x_ready_ != nullptr)           { (void)cudaEventDestroy(ev_x_ready_); ev_x_ready_ = nullptr; }
        if (st_cold_h2d_ != nullptr)          { (void)cudaStreamDestroy(st_cold_h2d_); st_cold_h2d_ = nullptr; }
        if (h_y_cold_pinned_ != nullptr)      { (void)cudaFreeHost(h_y_cold_pinned_); h_y_cold_pinned_ = nullptr; }
        if (h_x_bf16_ != nullptr)             { (void)cudaFreeHost(h_x_bf16_); h_x_bf16_ = nullptr; }
        if (h_active_mask_ != nullptr)        { (void)cudaFreeHost(h_active_mask_); h_active_mask_ = nullptr; }
        if (h_topk_wts_ != nullptr)           { (void)cudaFreeHost(h_topk_wts_); h_topk_wts_ = nullptr; }
        if (h_orig_k_ids_ != nullptr)         { (void)cudaFreeHost(h_orig_k_ids_); h_orig_k_ids_ = nullptr; }
        if (h_slot_ids_ != nullptr)           { (void)cudaFreeHost(h_slot_ids_); h_slot_ids_ = nullptr; }
        if (d_active_mask_ != nullptr)        { (void)cudaFree(d_active_mask_); d_active_mask_ = nullptr; }
        if (d_topk_wts_ != nullptr)           { (void)cudaFree(d_topk_wts_); d_topk_wts_ = nullptr; }
        if (d_orig_k_ids_ != nullptr)         { (void)cudaFree(d_orig_k_ids_); d_orig_k_ids_ = nullptr; }
        if (d_slot_ids_ != nullptr)           { (void)cudaFree(d_slot_ids_); d_slot_ids_ = nullptr; }
        if (d_y_slots_ != nullptr)            { (void)cudaFree(d_y_slots_); d_y_slots_ = nullptr; }
        if (d_mid_slots_ != nullptr)          { (void)cudaFree(d_mid_slots_); d_mid_slots_ = nullptr; }
        cpu_x_f32_.clear();
        cpu_mid_buf_.clear();
        allocated_ = false;
    }

    bool is_allocated() const noexcept { return allocated_; }

    bool dispatch_layer(
        const TieredMoeDispatchParams& p,
        optc::tiered_moe::Tier0VramExpertPool& tier0,
        optc::tiered_moe::Tier1HostExpertStore& tier1,
        optc::tiered_moe::CpuColdMxfp4Executor& cpu_exec
    ) {
        if (!allocated_ || p.T <= 0 || p.T > max_T_ || p.d_X == nullptr ||
            p.topk_ids == nullptr || p.topk_wts == nullptr ||
            p.layer < 0 || p.layer >= shape_.num_layers) {
            return false;
        }
        if (p.tier2_opt != nullptr && p.tier2_opt->is_open() && !p.tier2_opt->matches_shape(shape_, layout_)) {
            return false;
        }

        // Wait for any previous async (`sync_end == false`) step's pinned staging & PCIe Tier-1 DMA!
        if (host_staging_pending_) {
            if (cudaEventSynchronize(ev_host_staging_done_) != cudaSuccess) return false;
            host_staging_pending_ = false;
        }
        release_pending_pcie_pins(/*sync_first=*/true);

        const auto t_start = std::chrono::steady_clock::now();
        const int K = shape_.top_k;
        const int H = shape_.hidden_dim;
        const int I = shape_.inter_dim;

        // 1. Safe boundary commit of completed verify-time async swaps (and drain any in-flight
        //    lossless bidirectional swap on THIS exact layer so neither E_in nor E_out misses RAM)
        int swaps_done = tier0.poll_and_commit_swaps();
        if (tier0.has_inflight_bidir_swap(p.layer)) {
            swaps_done += tier0.flush_layer_swaps(p.layer);
        }

        // 2. Record Zipf accesses & classify each routed expert as Tier-0 Hot vs Cold
        tier0.tracker().record_access(p.layer, p.topk_ids, K, p.topk_wts);
        uint8_t is_hot[kMaxTopK]{};
        int32_t hot_slots[kMaxTopK]{};
        for (int k = 0; k < K; ++k) {
            const int s = tier0.lookup_hot_slot(p.layer, p.topk_ids[k]);
            hot_slots[k] = s;
            is_hot[k]    = (s >= 0) ? 1u : 0u;
        }

        // 3. Opt-in MICRO predictive skip (STRICT DEFAULT OFF -> all 1s -> TVD=0)
        int skipped = 0;
        if (p.skip_policy_opt != nullptr) {
            skipped = p.skip_policy_opt->evaluate(p.layer, p.topk_ids, p.topk_wts, is_hot, K, h_active_mask_);
        } else {
            for (int k = 0; k < K; ++k) h_active_mask_[k] = 1u;
        }

        // RAII guard ensures all pinned Tier-1 slots acquired during this step are cleanly unpinned on error!
        struct StepPinGuard {
            optc::tiered_moe::Tier1HostExpertStore& t1;
            std::vector<int> slots;
            ~StepPinGuard() noexcept {
                for (int s : slots) t1.unpin_slot(s);
            }
            void release_all_now() noexcept {
                for (int s : slots) t1.unpin_slot(s);
                slots.clear();
            }
        } step_pins{tier1, {}};
        step_pins.slots.reserve(static_cast<size_t>(K));

        // Declared AFTER `step_pins` so it destroys BEFORE `~StepPinGuard()`:
        // on any error return after GPU/DMA submission, synchronizes enqueued streams BEFORE
        // unpinning Tier-1 slots or exposing pinned staging buffers to reuse!
        struct ErrorStreamSyncGuard {
            cudaStream_t st_comp = nullptr;
            cudaStream_t st_cold = nullptr;
            bool comp_enqueued   = false;
            bool cold_enqueued   = false;
            bool committed       = false;
            ~ErrorStreamSyncGuard() noexcept {
                if (!committed) {
                    if (cold_enqueued && st_cold != nullptr) (void)cudaStreamSynchronize(st_cold);
                    if (comp_enqueued) (void)cudaStreamSynchronize(st_comp);
                }
            }
        } err_sync{p.st_compute, st_cold_h2d_, false, false, false};

        int n_hot = 0;
        struct ColdItem { int orig_k; int expert_id; int t1_slot; const uint8_t* hptr; };
        ColdItem cold_all[kMaxTopK];
        int n_cold = 0;
        int nvme_faults = 0;

        for (int k = 0; k < K; ++k) {
            h_topk_wts_[k] = p.topk_wts[k];
            if (h_active_mask_[k] == 0u) continue;
            if (hot_slots[k] >= 0) {
                h_slot_ids_[n_hot]   = hot_slots[k];
                h_orig_k_ids_[n_hot] = k;
                ++n_hot;
            } else {
                int t1_slot = tier1.find_slot(p.layer, p.topk_ids[k]);
                if (t1_slot >= 0) {
                    if (!tier1.pin_slot(t1_slot)) return false;
                    step_pins.slots.push_back(t1_slot);
                } else {
                    if (p.tier2_opt == nullptr || !p.tier2_opt->is_open()) return false;
                    int reserved = tier1.reserve_unmapped_slot();
                    if (reserved < 0) {
                        // Drain background verify-time Zipf swaps holding Tier-1 source pins and retry once
                        const int flushed = tier0.flush_swaps();
                        swaps_done += flushed;
                        reserved = tier1.reserve_unmapped_slot();
                    }
                    if (reserved < 0) return false; // All Tier-1 slots pinned!
                    uint8_t* dst = tier1.slot_ptr(reserved);
                    if (dst == nullptr || !p.tier2_opt->read_expert_sync(p.layer, p.topk_ids[k], dst)) {
                        tier1.abort_reserved_slot(reserved);
                        return false;
                    }
                    // Commit mapping ONLY AFTER Tier-2 NVMe read succeeded (slot stays pinned!)
                    tier1.commit_reserved_slot(reserved, p.layer, p.topk_ids[k]);
                    t1_slot = reserved;
                    step_pins.slots.push_back(t1_slot);
                    ++nvme_faults;
                }
                cold_all[n_cold++] = ColdItem{k, p.topk_ids[k], t1_slot, tier1.slot_ptr(t1_slot)};
            }
        }

        // 4. Partition cold experts between CPU-AVX2 and PCIe-Async-Stream
        int n_cpu_cold  = 0;
        int n_pcie_cold = 0;
        ColdItem cpu_cold[kMaxTopK];
        ColdItem pcie_cold[kMaxTopK];

        if (n_cold > 0) {
            if (p.strategy == optc::tiered_moe::ColdExecutionStrategy::CPU_SIMULTANEOUS_AVX2) {
                n_cpu_cold = n_cold;
                for (int i = 0; i < n_cold; ++i) cpu_cold[i] = cold_all[i];
            } else if (p.strategy == optc::tiered_moe::ColdExecutionStrategy::PCIE_ASYNC_STREAM ||
                       tier0.cold_scratch_slots() <= 0) {
                if (tier0.cold_scratch_slots() <= 0) {
                    n_cpu_cold = n_cold;
                    for (int i = 0; i < n_cold; ++i) cpu_cold[i] = cold_all[i];
                } else {
                    n_pcie_cold = n_cold;
                    for (int i = 0; i < n_cold; ++i) pcie_cold[i] = cold_all[i];
                }
            } else {
                const int target_cpu = (std::max)(0, (std::min)(
                    n_cold, static_cast<int>(std::lround(static_cast<double>(n_cold) * p.hybrid_cpu_fraction))));
                for (int i = 0; i < target_cpu; ++i) cpu_cold[n_cpu_cold++] = cold_all[i];
                for (int i = target_cpu; i < n_cold; ++i) pcie_cold[n_pcie_cold++] = cold_all[i];
            }
        }

        // 4b. Pre-launch PCIe cold slab H2Ds on `st_cold_h2d_` BEFORE GPU-Hot compute when not competing
        //     with CPU-Cold `d_X` D2H, maximizing PCIe H2D / GPU-Hot overlap!
        const int n_scratch = (std::min)(tier0.cold_scratch_slots(), kMaxScratch);
        int pre_h2d = 0;
        if (n_pcie_cold > 0 && n_cpu_cold == 0) {
            if (n_scratch <= 0) return false;
            pre_h2d = (std::min)(n_pcie_cold, n_scratch);
            for (int c = 0; c < pre_h2d; ++c) {
                if (scratch_used_[c]) {
                    if (cudaStreamWaitEvent(st_cold_h2d_, ev_scratch_done_[c], 0) != cudaSuccess) return false;
                }
                uint8_t* d_sc = tier0.cold_scratch_slot_ptr(c);
                if (cudaMemcpyAsync(d_sc, pcie_cold[c].hptr, static_cast<size_t>(layout_.slab_bytes),
                                    cudaMemcpyHostToDevice, st_cold_h2d_) != cudaSuccess) {
                    return false;
                }
                err_sync.cold_enqueued = true;
                if (cudaEventRecord(ev_cold_h2d_done_[c], st_cold_h2d_) != cudaSuccess) return false;
            }
        }

        // Order `st_cold_h2d_` AFTER producer work on `p.st_compute` before reading `p.d_X`!
        if (n_cpu_cold > 0 && p.h_x_f32_opt == nullptr) {
            if (cudaEventRecord(ev_x_ready_, p.st_compute) != cudaSuccess ||
                cudaStreamWaitEvent(st_cold_h2d_, ev_x_ready_, 0) != cudaSuccess) {
                return false;
            }
        }

        // Upload small router metadata (pinned async H2D, <= 256 B)
        if (cudaMemcpyAsync(d_topk_wts_, h_topk_wts_, static_cast<size_t>(K) * sizeof(float),
                            cudaMemcpyHostToDevice, p.st_compute) != cudaSuccess) {
            return false;
        }
        err_sync.comp_enqueued = true;
        if (cudaMemcpyAsync(d_active_mask_, h_active_mask_, static_cast<size_t>(K) * sizeof(uint8_t),
                            cudaMemcpyHostToDevice, p.st_compute) != cudaSuccess) {
            return false;
        }

        // 5. Launch GPU-Hot experts asynchronously on `p.st_compute`
        if (n_hot > 0) {
            if (cudaMemcpyAsync(d_slot_ids_, h_slot_ids_, static_cast<size_t>(n_hot) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, p.st_compute) != cudaSuccess ||
                cudaMemcpyAsync(d_orig_k_ids_, h_orig_k_ids_, static_cast<size_t>(n_hot) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, p.st_compute) != cudaSuccess) {
                return false;
            }
            const uint8_t* pool_ptr = tier0.layer_pool_ptr(p.layer);
            if (shape_.act == optc::tiered_moe::MoeActivationKind::SWIGLU) {
                launch_tiered_moe_gate_up<0>(p.d_X, pool_ptr, koff_, d_slot_ids_, d_orig_k_ids_,
                                             d_mid_slots_, n_hot, p.T, K, H, I, shape_.clamp_scale, p.st_compute);
            } else {
                launch_tiered_moe_gate_up<1>(p.d_X, pool_ptr, koff_, d_slot_ids_, d_orig_k_ids_,
                                             d_mid_slots_, n_hot, p.T, K, H, I, shape_.clamp_scale, p.st_compute);
            }
            launch_tiered_moe_down_proj(d_mid_slots_, pool_ptr, koff_, d_slot_ids_, d_orig_k_ids_,
                                        d_y_slots_, n_hot, p.T, K, H, I, p.st_compute);
        }

        // 5b. Fetch tiny `d_X` D2H (already stream-ordered after `ev_x_ready_`) BEFORE big PCIe H2Ds
        const float* x_host_ptr = p.h_x_f32_opt;
        if (n_cpu_cold > 0 && x_host_ptr == nullptr) {
            const size_t x_elems = static_cast<size_t>(p.T) * static_cast<size_t>(H);
            if (cudaMemcpyAsync(h_x_bf16_, p.d_X, x_elems * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToHost, st_cold_h2d_) != cudaSuccess) {
                return false;
            }
            err_sync.cold_enqueued = true;
            if (cudaStreamSynchronize(st_cold_h2d_) != cudaSuccess) {
                return false;
            }
            err_sync.cold_enqueued = false;
            for (size_t i = 0; i < x_elems; ++i) {
                cpu_x_f32_[i] = __bfloat162float(h_x_bf16_[i]);
            }
            x_host_ptr = cpu_x_f32_.data();
        }

        // 6. Launch PCIe-Streamed Cold experts (pipelined per-expert H2D -> event -> GPU GEMV!)
        if (n_pcie_cold > 0) {
            if (n_scratch <= 0) return false;
            for (int c = 0; c < n_pcie_cold; ++c) {
                const int sc_idx = c % n_scratch;
                uint8_t* d_sc = tier0.cold_scratch_slot_ptr(sc_idx);
                if (c >= pre_h2d) {
                    if (scratch_used_[sc_idx]) {
                        if (cudaStreamWaitEvent(st_cold_h2d_, ev_scratch_done_[sc_idx], 0) != cudaSuccess) return false;
                    }
                    if (cudaMemcpyAsync(d_sc, pcie_cold[c].hptr, static_cast<size_t>(layout_.slab_bytes),
                                        cudaMemcpyHostToDevice, st_cold_h2d_) != cudaSuccess) {
                        return false;
                    }
                    err_sync.cold_enqueued = true;
                    if (cudaEventRecord(ev_cold_h2d_done_[c], st_cold_h2d_) != cudaSuccess) return false;
                }
                if (cudaStreamWaitEvent(p.st_compute, ev_cold_h2d_done_[c], 0) != cudaSuccess) {
                    return false;
                }
                if (shape_.act == optc::tiered_moe::MoeActivationKind::SWIGLU) {
                    launch_tiered_moe_single_expert<0>(
                        p.d_X, d_sc, koff_, d_mid_slots_, d_y_slots_,
                        pcie_cold[c].orig_k, p.T, K, H, I, shape_.clamp_scale, p.st_compute);
                } else {
                    launch_tiered_moe_single_expert<1>(
                        p.d_X, d_sc, koff_, d_mid_slots_, d_y_slots_,
                        pcie_cold[c].orig_k, p.T, K, H, I, shape_.clamp_scale, p.st_compute);
                }
                if (cudaEventRecord(ev_scratch_done_[sc_idx], p.st_compute) != cudaSuccess) return false;
                scratch_used_[sc_idx] = true;
            }
            if (!p.sync_end) {
                if (cudaEventRecord(ev_pcie_t1_done_, st_cold_h2d_) != cudaSuccess) return false;
            }
        }

        // 7. SIMULTANEOUS CPU-Cold AVX2+FMA execution (overlapped with GPU-Hot & PCIe-Cold!)
        double cpu_cold_ms = 0.0;
        if (n_cpu_cold > 0) {
            const auto tc0 = std::chrono::steady_clock::now();
            const uint8_t* slabs[kMaxTopK];
            for (int c = 0; c < n_cpu_cold; ++c) slabs[c] = cpu_cold[c].hptr;

            cpu_exec.run_experts_batch(
                shape_, layout_, slabs, n_cpu_cold, x_host_ptr, p.T,
                cpu_mid_buf_.data(), h_y_cold_pinned_);

            for (int c = 0; c < n_cpu_cold; ++c) {
                const int ok = cpu_cold[c].orig_k;
                for (int t = 0; t < p.T; ++t) {
                    const float* src = h_y_cold_pinned_ +
                        (static_cast<size_t>(c) * static_cast<size_t>(p.T) + static_cast<size_t>(t)) * static_cast<size_t>(H);
                    float* dst = d_y_slots_ +
                        (static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(ok)) * static_cast<size_t>(H);
                    if (cudaMemcpyAsync(dst, src, static_cast<size_t>(H) * sizeof(float),
                                        cudaMemcpyHostToDevice, p.st_compute) != cudaSuccess) {
                        return false;
                    }
                }
            }
            const auto tc1 = std::chrono::steady_clock::now();
            cpu_cold_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
        }

        // 8. Deterministic canonical-order weighted reduction (`0-ULP` hot/cold invariant!)
        launch_tiered_moe_weighted_reduce(
            d_y_slots_, d_topk_wts_, d_active_mask_, p.d_Y_out_f32, p.d_Y_out_bf16,
            p.T, K, H, false, p.st_compute);

        // 9. Optional Verify-Time Async Hot-Expert Swap (lossless 2-Tier bidirectional + Zero-Extra-H2D!)
        int swaps_started = 0;
        if (p.sync_end) {
            if (cudaStreamSynchronize(p.st_compute) != cudaSuccess) return false;
            err_sync.committed = true;
            step_pins.release_all_now();
            if (p.enable_async_swap && p.max_swaps_per_step > 0) {
                optc::tiered_moe::ColdScratchHint hints[kMaxTopK]{};
                int n_hints = 0;
                if (n_pcie_cold > 0 && n_pcie_cold <= n_scratch) {
                    for (int c = 0; c < n_pcie_cold; ++c) {
                        hints[n_hints].expert_id  = pcie_cold[c].expert_id;
                        hints[n_hints].d_slab_ptr = tier0.cold_scratch_slot_ptr(c);
                        ++n_hints;
                    }
                }
                swaps_started = tier0.schedule_zipf_verify_swaps(
                    p.layer, tier1, p.topk_ids, K, p.st_compute, p.max_swaps_per_step,
                    1.25f, 1.5f, (n_hints > 0) ? hints : nullptr, n_hints);
                // Re-record `ev_scratch_done_[c]` after any D2D reads from `d_cold_scratch_[c]` on `p.st_compute`
                // so the next step's `st_cold_h2d_` cannot overwrite `d_cold_scratch_` before D2D finishes!
                if (swaps_started > 0 && n_hints > 0) {
                    for (int c = 0; c < n_hints; ++c) {
                        if (cudaEventRecord(ev_scratch_done_[c], p.st_compute) != cudaSuccess) return false;
                    }
                }
            }
        } else {
            // Keep pinned staging & PCIe Tier-1 source slots safe until GPU DMA completes!
            if (cudaEventRecord(ev_host_staging_done_, p.st_compute) != cudaSuccess) return false;
            host_staging_pending_ = true;
            if (n_pcie_cold > 0) {
                // Transfer PCIe cold slot pins to runner until `ev_pcie_t1_done_` completes
                pending_pcie_t1_store_ = &tier1;
                pending_pcie_t1_slots_.clear();
                for (int c = 0; c < n_pcie_cold; ++c) {
                    tier1.pin_slot(pcie_cold[c].t1_slot);
                    pending_pcie_t1_slots_.push_back(pcie_cold[c].t1_slot);
                }
            }
            err_sync.committed = true;
            step_pins.release_all_now();
            if (p.enable_async_swap && p.max_swaps_per_step > 0) {
                swaps_started = tier0.schedule_zipf_verify_swaps(
                    p.layer, tier1, p.topk_ids, K, p.st_compute, p.max_swaps_per_step);
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        if (p.out_stats != nullptr) {
            p.out_stats->hot_count     = n_hot;
            p.out_stats->cold_cpu      = n_cpu_cold;
            p.out_stats->cold_pcie     = n_pcie_cold;
            p.out_stats->nvme_faults   = nvme_faults;
            p.out_stats->skipped_micro = skipped;
            p.out_stats->swaps_started = swaps_started;
            p.out_stats->swaps_done    = swaps_done;
            p.out_stats->wall_ms       = std::chrono::duration<double, std::milli>(t_end - t_start).count();
            p.out_stats->cpu_cold_ms   = cpu_cold_ms;
        }
        return true;
    }

private:
    void release_pending_pcie_pins(bool sync_first) noexcept {
        if (pending_pcie_t1_slots_.empty()) return;
        if (sync_first && ev_pcie_t1_done_ != nullptr) {
            (void)cudaEventSynchronize(ev_pcie_t1_done_);
        }
        if (pending_pcie_t1_store_ != nullptr) {
            for (int s : pending_pcie_t1_slots_) pending_pcie_t1_store_->unpin_slot(s);
        }
        pending_pcie_t1_slots_.clear();
        pending_pcie_t1_store_ = nullptr;
    }

    optc::tiered_moe::TieredMoeShape   shape_{};
    optc::tiered_moe::ExpertSlotLayout layout_{};
    ExpertSlabOffsets                  koff_{};
    int                                max_T_     = 0;
    bool                               allocated_ = false;

    float*         d_mid_slots_          = nullptr;
    float*         d_y_slots_            = nullptr;
    int32_t*       d_slot_ids_           = nullptr;
    int32_t*       d_orig_k_ids_         = nullptr;
    float*         d_topk_wts_           = nullptr;
    uint8_t*       d_active_mask_        = nullptr;

    int32_t*       h_slot_ids_           = nullptr;
    int32_t*       h_orig_k_ids_         = nullptr;
    float*         h_topk_wts_           = nullptr;
    uint8_t*       h_active_mask_        = nullptr;
    __nv_bfloat16* h_x_bf16_             = nullptr;
    float*         h_y_cold_pinned_      = nullptr;

    cudaStream_t   st_cold_h2d_          = nullptr;
    cudaEvent_t    ev_x_ready_           = nullptr;
    cudaEvent_t    ev_host_staging_done_ = nullptr;
    cudaEvent_t    ev_pcie_t1_done_      = nullptr;
    cudaEvent_t    ev_cold_h2d_done_[kMaxTopK]{};
    cudaEvent_t    ev_scratch_done_[kMaxScratch]{};
    bool           scratch_used_[kMaxScratch]{};
    bool           host_staging_pending_ = false;

    optc::tiered_moe::Tier1HostExpertStore* pending_pcie_t1_store_ = nullptr;
    std::vector<int>                        pending_pcie_t1_slots_;

    std::vector<float> cpu_x_f32_;
    std::vector<float> cpu_mid_buf_;
};

} // namespace optc::kernels::tiered_moe
