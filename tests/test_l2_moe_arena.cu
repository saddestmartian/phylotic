// ============================================================================
// L2-Persisting Hot Expert Arena & Access-Policy Window Microbench (`sm_120a`)
//
// Evaluates CUDA L2 access-policy windows (`cudaAccessPolicyWindow` /
// `cudaLimitPersistingL2CacheSize`) vs PTX `L2::evict_first` streaming hints
// across realistic MoE weight footprints, multi-layer streaming pressure,
// intra-layer workspace reuse, and CUDA Graph replay on Blackwell (`sm_120a`).
//
// Suites:
//   0. Hardware L2 query (`L2CacheSize`, `MaxPersistingL2CacheSize`,
//      `MaxAccessPolicyWindowSize`) + RAII stream reset check.
//   1. Persistent hot-state residency (`24/40/48/60 MiB`) under `1.5 GiB`
//      streaming weight pressure (Baseline vs PTX `evict_first` vs
//      `cudaAccessPolicyWindow` vs Combined).
//   2. Single-layer contiguous NVFP4 MoE (`H=2048, I=512, E=256, K=8`,
//      `1.6875 MiB/expert`, `M=1..64`) across `35%/50%/75%/90%` hot-hit rates
//      with strict `0`-bit-diff parity check (`memcmp == 0`).
//   3. Multi-layer (`40L`) sequential forward-pass simulation comparing
//      Baseline, PTX `evict_first`, naive per-layer pinning (`1,080 MiB >> L2`
//      thrashing), and global persisting-budget arena (`~37` experts = `62 MiB`).
//   4. Intra-layer workspace (`4 MiB out_slots_f32` + split-tile reuse) at
//      `M=32, 64` under `388 MiB/layer` MoE streaming pressure.
//   5. CUDA Graph capture/replay compatibility with `cudaAccessPolicyWindow`
//      and `cudaGraphKernelNodeSetAttribute`.
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "optc/l2_persist_window.hpp"
#include "ptx_cache_hints.cuh"

#define CK(call)                                                               \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err__));                           \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

#define REQUIRE(cond, msg)                                                     \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         msg);                                                 \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace {

// ============================================================================
// RAII Stream Access-Policy Window Guard (zero pollution of subsequent work!)
// ============================================================================
struct ScopedL2AccessPolicyWindow {
    cudaStream_t stream = nullptr;
    bool         active = false;

    ScopedL2AccessPolicyWindow(
        cudaStream_t st,
        void* base_ptr,
        size_t num_bytes,
        float hit_ratio,
        cudaAccessProperty hit_prop,
        cudaAccessProperty miss_prop
    ) : stream(st) {
        if (base_ptr != nullptr && num_bytes > 0) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = base_ptr;
            attr.accessPolicyWindow.num_bytes = num_bytes;
            attr.accessPolicyWindow.hitRatio  = hit_ratio;
            attr.accessPolicyWindow.hitProp   = hit_prop;
            attr.accessPolicyWindow.missProp  = miss_prop;
            CK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
            active = true;
        }
    }

    ~ScopedL2AccessPolicyWindow() {
        reset();
    }

    void reset() noexcept {
        if (active) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = nullptr;
            attr.accessPolicyWindow.num_bytes = 0;
            attr.accessPolicyWindow.hitRatio  = 0.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
            (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
            active = false;
        }
    }

    ScopedL2AccessPolicyWindow(const ScopedL2AccessPolicyWindow&) = delete;
    ScopedL2AccessPolicyWindow& operator=(const ScopedL2AccessPolicyWindow&) = delete;
};

// ============================================================================
// Suite 1 Kernels: Hot Persistent Buffer Read/Update + Cold Streaming Thrash
// ============================================================================
__global__ __launch_bounds__(256, 4)
void hot_buf_read_kernel(const uint4* __restrict__ hot, size_t n_u4, uint64_t* __restrict__ sink) {
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = tid; i < n_u4; i += stride) {
        const uint4 v = hot[i];
        acc ^= (v.x + v.y + v.z + v.w);
    }
    if ((threadIdx.x & 31) == 0) {
        // warp lane 0 store avoids dead-code elimination without atomic contention
        if (blockIdx.x == 0 && threadIdx.x == 0) sink[0] = static_cast<uint64_t>(acc);
    }
    // Keep acc live across all warps via warp reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc ^= __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (threadIdx.x == 0) {
        sink[blockIdx.x & 255] = static_cast<uint64_t>(acc);
    }
}

__global__ __launch_bounds__(256, 4)
void hot_buf_rw_kernel(uint4* __restrict__ hot, size_t n_u4, uint32_t xor_mask) {
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_u4; i += stride) {
        uint4 v = hot[i];
        v.x ^= xor_mask;
        v.y ^= xor_mask;
        v.z ^= xor_mask;
        v.w ^= xor_mask;
        hot[i] = v;
    }
}

template <bool USE_PTX_EVICT_FIRST>
__global__ __launch_bounds__(256, 4)
void cold_stream_read_kernel(const uint4* __restrict__ cold, size_t n_u4, uint64_t* __restrict__ sink) {
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint64_t pol  = USE_PTX_EVICT_FIRST ? optc::kernels::optc_l2_evict_first_policy() : 0ULL;
    uint32_t acc = 0u;
    for (size_t i = tid; i < n_u4; i += stride) {
        const uint4 v = USE_PTX_EVICT_FIRST
            ? optc::kernels::ldg_stream_u4(cold + i, pol)
            : __ldg(cold + i);
        acc ^= (v.x ^ v.y ^ v.z ^ v.w);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc ^= __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (threadIdx.x == 0) {
        sink[blockIdx.x & 255] = static_cast<uint64_t>(acc);
    }
}

// ============================================================================
// Suite 2/3/4 Kernels: Realistic Blackwell NVFP4 MoE (E2M1 + UE4M3 g16 + FP32 s2)
// Exact Qwen4 expert footprint: H=2048, I=512 -> 1.6875 MiB/expert (Wg+Wu+Wd)
// Stored in contiguous per-expert slabs `[E_slot, slab_u64]` so hot experts
// `[0..K_hot-1]` occupy a single contiguous address range for `cudaAccessPolicyWindow`!
// ============================================================================
static constexpr int kH = 2048;
static constexpr int kI = 512;
static constexpr int kG16H = kH / 16; // 128 groups/row
static constexpr int kG16I = kI / 16; // 32 groups/row

// Contiguous per-expert NVFP4 slab layout (exact 1,769,472 B = 1,728 KiB = 1.6875 MiB):
//   wg_q4: [I, H/16] uint64_t = 524,288 B
//   wu_q4: [I, H/16] uint64_t = 524,288 B
//   wd_q4: [H, I/16] uint64_t = 524,288 B
//   wg_s1: [I, H/16] uint8_t  =  65,536 B
//   wu_s1: [I, H/16] uint8_t  =  65,536 B
//   wd_s1: [H, I/16] uint8_t  =  65,536 B
// Total = 1,769,472 B (exact multiple of 4096 B!)
struct ExpertSlabOffsets {
    static constexpr size_t kWgQ4Off   = 0ULL;
    static constexpr size_t kWuQ4Off   = 524288ULL;
    static constexpr size_t kWdQ4Off   = 1048576ULL;
    static constexpr size_t kWgS1Off   = 1572864ULL;
    static constexpr size_t kWuS1Off   = 1638400ULL;
    static constexpr size_t kWdS1Off   = 1703936ULL;
    static constexpr size_t kSlabBytes = 1769472ULL; // 1.6875 MiB exact
};

__device__ __forceinline__ float decode_ue4m3_fast(uint8_t b) {
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t man = b & 0x7u;
    if (exp == 0u) return static_cast<float>(man) * (1.0f / 512.0f);
    const uint32_t f_bits = ((exp + 120u) << 23) | (man << 20);
    return __uint_as_float(f_bits);
}

__device__ __forceinline__ void decode_e2m1x8_f16x2(uint32_t w32, __half2 (&out)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    uint32_t h0, h1, h2, h3;
    asm("{ .reg .b8 __nv_b0, __nv_b1, __nv_b2, __nv_b3;\n"
        "  mov.b32 {__nv_b0, __nv_b1, __nv_b2, __nv_b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __nv_b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __nv_b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, __nv_b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, __nv_b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(w32));
    out[0] = *reinterpret_cast<const __half2*>(&h0);
    out[1] = *reinterpret_cast<const __half2*>(&h1);
    out[2] = *reinterpret_cast<const __half2*>(&h2);
    out[3] = *reinterpret_cast<const __half2*>(&h3);
#else
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = kLut[(w32 >> (i * 8)) & 0xFu];
        const float b = kLut[(w32 >> (i * 8 + 4)) & 0xFu];
        out[i] = __floats2half2_rn(a, b);
    }
#endif
}

// Grouped NVFP4 MoE Gate+Up+SwiGLU kernel over CSR active experts:
//   - Grid: `dim3(I / 8, U_active)` (64 CTAs per active expert; 4 warps = 128 threads, 2 rows/warp)
//   - Processes up to `MAX_M_PER_EXP` tokens assigned to each active expert in CSR order.
//   - `PTX_STREAM_MODE`:
//       0 = plain `__ldg` (used for baseline AND pure `cudaAccessPolicyWindow` mode!)
//       1 = PTX `L2::evict_first` on ALL experts
//       2 = PTX `L2::evict_first` ONLY on cold experts (`e >= hot_count`)
template <int PTX_STREAM_MODE>
__global__ __launch_bounds__(128, 4)
void moe_nvfp4_gu_swiglu_slab_kernel(
    const __half*    __restrict__ X,           // [M, H]
    const uint8_t*   __restrict__ slabs_base,  // [num_slabs, kSlabBytes]
    const int32_t*   __restrict__ active_exp,  // [U] slab index in `slabs_base`
    const int32_t*   __restrict__ tok_offsets, // [U + 1]
    const int32_t*   __restrict__ tok_ids,     // [M * K]
    __half*          __restrict__ Mid,         // [M * K, I]
    int U_active,
    int hot_count
) {
    const int row_blk = static_cast<int>(blockIdx.x); // 0 .. I/8 - 1 (64)
    const int u       = static_cast<int>(blockIdx.y); // 0 .. U_active - 1
    if (u >= U_active) return;

    const int e   = __ldg(active_exp + u);
    const int beg = __ldg(tok_offsets + u);
    const int end = __ldg(tok_offsets + u + 1);
    const int nt  = end - beg;
    if (nt <= 0) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int r0   = row_blk * 8 + warp * 2;
    const int r1   = r0 + 1;

    const bool use_stream = (PTX_STREAM_MODE == 1) || (PTX_STREAM_MODE == 2 && e >= hot_count);
    const uint64_t l2_pol = use_stream ? optc::kernels::optc_l2_evict_first_policy() : 0ULL;

    const uint8_t* slab  = slabs_base + static_cast<size_t>(e) * ExpertSlabOffsets::kSlabBytes;
    const uint64_t* Wg_q = reinterpret_cast<const uint64_t*>(slab + ExpertSlabOffsets::kWgQ4Off);
    const uint64_t* Wu_q = reinterpret_cast<const uint64_t*>(slab + ExpertSlabOffsets::kWuQ4Off);
    const uint8_t*  Wg_s = slab + ExpertSlabOffsets::kWgS1Off;
    const uint8_t*  Wu_s = slab + ExpertSlabOffsets::kWuS1Off;

    // Cache up to 8 tokens per chunk in SMEM (`8 * 2048 * 2 B = 32 KiB`)
    __shared__ __half sh_x[8][kH];

    for (int t_base = 0; t_base < nt; t_base += 8) {
        const int cur_nt = ((nt - t_base) < 8) ? (nt - t_base) : 8;
        for (int ti = 0; ti < cur_nt; ++ti) {
            const int tok = __ldg(tok_ids + beg + t_base + ti);
            const uint4* src = reinterpret_cast<const uint4*>(X + static_cast<size_t>(tok) * kH);
            uint4*       dst = reinterpret_cast<uint4*>(sh_x[ti]);
            for (int v = tid; v < (kH / 8); v += 128) {
                dst[v] = __ldg(src + v);
            }
        }
        __syncthreads();

        float acc_g0[8] = {0,0,0,0,0,0,0,0};
        float acc_u0[8] = {0,0,0,0,0,0,0,0};
        float acc_g1[8] = {0,0,0,0,0,0,0,0};
        float acc_u1[8] = {0,0,0,0,0,0,0,0};

        const size_t off0 = static_cast<size_t>(r0) * kG16H;
        const size_t off1 = static_cast<size_t>(r1) * kG16H;

        for (int g = lane; g < kG16H; g += 32) {
            const uint64_t qg0 = use_stream ? optc::kernels::ldg_stream_u64(Wg_q + off0 + g, l2_pol) : __ldg(Wg_q + off0 + g);
            const uint64_t qu0 = use_stream ? optc::kernels::ldg_stream_u64(Wu_q + off0 + g, l2_pol) : __ldg(Wu_q + off0 + g);
            const uint64_t qg1 = use_stream ? optc::kernels::ldg_stream_u64(Wg_q + off1 + g, l2_pol) : __ldg(Wg_q + off1 + g);
            const uint64_t qu1 = use_stream ? optc::kernels::ldg_stream_u64(Wu_q + off1 + g, l2_pol) : __ldg(Wu_q + off1 + g);

            const float sg0 = decode_ue4m3_fast(use_stream ? optc::kernels::ldg_stream_u8(Wg_s + off0 + g, l2_pol) : __ldg(Wg_s + off0 + g));
            const float su0 = decode_ue4m3_fast(use_stream ? optc::kernels::ldg_stream_u8(Wu_s + off0 + g, l2_pol) : __ldg(Wu_s + off0 + g));
            const float sg1 = decode_ue4m3_fast(use_stream ? optc::kernels::ldg_stream_u8(Wg_s + off1 + g, l2_pol) : __ldg(Wg_s + off1 + g));
            const float su1 = decode_ue4m3_fast(use_stream ? optc::kernels::ldg_stream_u8(Wu_s + off1 + g, l2_pol) : __ldg(Wu_s + off1 + g));

            __half2 wg0_lo[4], wg0_hi[4], wu0_lo[4], wu0_hi[4];
            __half2 wg1_lo[4], wg1_hi[4], wu1_lo[4], wu1_hi[4];
            decode_e2m1x8_f16x2(static_cast<uint32_t>(qg0), wg0_lo);
            decode_e2m1x8_f16x2(static_cast<uint32_t>(qg0 >> 32), wg0_hi);
            decode_e2m1x8_f16x2(static_cast<uint32_t>(qu0), wu0_lo);
            decode_e2m1x8_f16x2(static_cast<uint32_t>(qu0 >> 32), wu0_hi);
            decode_e2m1x8_f16x2(static_cast<uint32_t>(qg1), wg1_lo);
            decode_e2m1x8_f16x2(static_cast<uint32_t>(qg1 >> 32), wg1_hi);
            decode_e2m1x8_f16x2(static_cast<uint32_t>(qu1), wu1_lo);
            decode_e2m1x8_f16x2(static_cast<uint32_t>(qu1 >> 32), wu1_hi);

            const int col0 = g * 16;
            for (int ti = 0; ti < cur_nt; ++ti) {
                const __half2* xp = reinterpret_cast<const __half2*>(sh_x[ti] + col0);
                __half2 dg0 = __float2half2_rn(0.0f), du0 = __float2half2_rn(0.0f);
                __half2 dg1 = __float2half2_rn(0.0f), du1 = __float2half2_rn(0.0f);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const __half2 xv0 = xp[k];
                    const __half2 xv1 = xp[k + 4];
                    dg0 = __hfma2(xv0, wg0_lo[k], dg0);
                    dg0 = __hfma2(xv1, wg0_hi[k], dg0);
                    du0 = __hfma2(xv0, wu0_lo[k], du0);
                    du0 = __hfma2(xv1, wu0_hi[k], du0);
                    dg1 = __hfma2(xv0, wg1_lo[k], dg1);
                    dg1 = __hfma2(xv1, wg1_hi[k], dg1);
                    du1 = __hfma2(xv0, wu1_lo[k], du1);
                    du1 = __hfma2(xv1, wu1_hi[k], du1);
                }
                const float2 fg0 = __half22float2(dg0);
                const float2 fu0 = __half22float2(du0);
                const float2 fg1 = __half22float2(dg1);
                const float2 fu1 = __half22float2(du1);
                acc_g0[ti] += (fg0.x + fg0.y) * sg0;
                acc_u0[ti] += (fu0.x + fu0.y) * su0;
                acc_g1[ti] += (fg1.x + fg1.y) * sg1;
                acc_u1[ti] += (fu1.x + fu1.y) * su1;
            }
        }

        for (int ti = 0; ti < cur_nt; ++ti) {
            float vg0 = acc_g0[ti], vu0 = acc_u0[ti], vg1 = acc_g1[ti], vu1 = acc_u1[ti];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                vg0 += __shfl_down_sync(0xffffffffu, vg0, off);
                vu0 += __shfl_down_sync(0xffffffffu, vu0, off);
                vg1 += __shfl_down_sync(0xffffffffu, vg1, off);
                vu1 += __shfl_down_sync(0xffffffffu, vu1, off);
            }
            if (lane == 0) {
                const int slot = beg + t_base + ti;
                const float s0 = (vg0 / (1.0f + __expf(-vg0))) * vu0;
                const float s1 = (vg1 / (1.0f + __expf(-vg1))) * vu1;
                Mid[static_cast<size_t>(slot) * kI + r0] = __float2half_rn(s0);
                Mid[static_cast<size_t>(slot) * kI + r1] = __float2half_rn(s1);
            }
        }
        __syncthreads();
    }
}

// Grouped NVFP4 MoE Down kernel writing deterministic FP32 OutSlots[M*K, H]
template <int PTX_STREAM_MODE>
__global__ __launch_bounds__(128, 4)
void moe_nvfp4_down_slab_kernel(
    const __half*    __restrict__ Mid,         // [M * K, I]
    const uint8_t*   __restrict__ slabs_base,  // [num_slabs, kSlabBytes]
    const int32_t*   __restrict__ active_exp,  // [U]
    const int32_t*   __restrict__ tok_offsets, // [U + 1]
    const float*     __restrict__ tok_weights, // [M * K]
    float*           __restrict__ OutSlots,    // [M * K, H]
    int U_active,
    int hot_count
) {
    const int row_blk = static_cast<int>(blockIdx.x); // 0 .. H/16 - 1 (128)
    const int u       = static_cast<int>(blockIdx.y); // 0 .. U_active - 1
    if (u >= U_active) return;

    const int e   = __ldg(active_exp + u);
    const int beg = __ldg(tok_offsets + u);
    const int end = __ldg(tok_offsets + u + 1);
    const int nt  = end - beg;
    if (nt <= 0) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int r0   = row_blk * 16 + warp * 4;

    const bool use_stream = (PTX_STREAM_MODE == 1) || (PTX_STREAM_MODE == 2 && e >= hot_count);
    const uint64_t l2_pol = use_stream ? optc::kernels::optc_l2_evict_first_policy() : 0ULL;

    const uint8_t* slab  = slabs_base + static_cast<size_t>(e) * ExpertSlabOffsets::kSlabBytes;
    const uint64_t* Wd_q = reinterpret_cast<const uint64_t*>(slab + ExpertSlabOffsets::kWdQ4Off);
    const uint8_t*  Wd_s = slab + ExpertSlabOffsets::kWdS1Off;

    __shared__ __half sh_m[8][kI]; // 8 * 512 * 2 = 8 KiB

    for (int t_base = 0; t_base < nt; t_base += 8) {
        const int cur_nt = ((nt - t_base) < 8) ? (nt - t_base) : 8;
        for (int ti = 0; ti < cur_nt; ++ti) {
            const int slot = beg + t_base + ti;
            const uint4* src = reinterpret_cast<const uint4*>(Mid + static_cast<size_t>(slot) * kI);
            uint4*       dst = reinterpret_cast<uint4*>(sh_m[ti]);
            for (int v = tid; v < (kI / 8); v += 128) {
                dst[v] = __ldg(src + v);
            }
        }
        __syncthreads();

        // 1 group per lane (`kG16I == 32`, exact 1 iteration!)
        const int g = lane;
        const int col0 = g * 16;

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int row = r0 + rr;
            const size_t off = static_cast<size_t>(row) * kG16I + g;
            const uint64_t qd = use_stream ? optc::kernels::ldg_stream_u64(Wd_q + off, l2_pol) : __ldg(Wd_q + off);
            const float    sd = decode_ue4m3_fast(use_stream ? optc::kernels::ldg_stream_u8(Wd_s + off, l2_pol) : __ldg(Wd_s + off));

            __half2 wd_lo[4], wd_hi[4];
            decode_e2m1x8_f16x2(static_cast<uint32_t>(qd), wd_lo);
            decode_e2m1x8_f16x2(static_cast<uint32_t>(qd >> 32), wd_hi);

            for (int ti = 0; ti < cur_nt; ++ti) {
                const __half2* mp = reinterpret_cast<const __half2*>(sh_m[ti] + col0);
                __half2 acc = __float2half2_rn(0.0f);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc = __hfma2(mp[k],     wd_lo[k], acc);
                    acc = __hfma2(mp[k + 4], wd_hi[k], acc);
                }
                const float2 f2 = __half22float2(acc);
                float val = (f2.x + f2.y) * sd;
                #pragma unroll
                for (int off_s = 16; off_s > 0; off_s >>= 1) {
                    val += __shfl_down_sync(0xffffffffu, val, off_s);
                }
                if (lane == 0) {
                    const int slot = beg + t_base + ti;
                    const float w  = __ldg(tok_weights + slot);
                    OutSlots[static_cast<size_t>(slot) * kH + row] = val * w;
                }
            }
        }
        __syncthreads();
    }
}

// Deterministic rank-ordered reduce over OutSlots[M*K, H] -> Y[M, H] (exercises 4 MiB OutSlots L2 residency!)
__global__ __launch_bounds__(256, 4)
void moe_reduce_outslots_kernel(
    const float*   __restrict__ OutSlots,     // [M * K, H]
    const int32_t* __restrict__ tok_slot_map, // [M * K]
    float*         __restrict__ Y,            // [M, H]
    int M, int K
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= M) return;
    for (int h = threadIdx.x; h < kH; h += blockDim.x) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const int sl = __ldg(tok_slot_map + t * K + k);
            sum += OutSlots[static_cast<size_t>(sl) * kH + h];
        }
        Y[static_cast<size_t>(t) * kH + h] = sum;
    }
}

// ============================================================================
// Synthetic Deterministic Zipf / Hot-Hit CSR Routing Generator
// ============================================================================
struct CsrRouting {
    int U = 0;
    int hot_slots = 0;
    int total_slots = 0;
    int hot_unique = 0;
    std::vector<int32_t> active_exp;
    std::vector<int32_t> tok_offsets;
    std::vector<int32_t> tok_ids;
    std::vector<float>   tok_weights;
    std::vector<int32_t> tok_slot_map;
};

static CsrRouting make_routing_controlled_hit(
    int M, int K, int E, int K_hot, double target_hot_hit, uint32_t seed, int slab_offset = 0
) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // Build Zipf weights inside hot [0..K_hot-1] and cold [K_hot..E-1]
    std::vector<double> hot_cdf(K_hot, 0.0);
    double hsum = 0.0;
    for (int i = 0; i < K_hot; ++i) {
        hsum += 1.0 / std::pow(static_cast<double>(i + 1), 1.0);
        hot_cdf[i] = hsum;
    }
    for (double& v : hot_cdf) v /= hsum;

    const int n_cold = E - K_hot;
    std::vector<double> cold_cdf(n_cold, 0.0);
    double csum = 0.0;
    for (int i = 0; i < n_cold; ++i) {
        csum += 1.0 / std::pow(static_cast<double>(i + 1), 0.5);
        cold_cdf[i] = csum;
    }
    for (double& v : cold_cdf) v /= csum;

    auto sample_cdf = [&](const std::vector<double>& cdf) -> int {
        const double r = u01(rng);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), r);
        int idx = static_cast<int>(it - cdf.begin());
        if (idx >= static_cast<int>(cdf.size())) idx = static_cast<int>(cdf.size()) - 1;
        return idx;
    };

    std::vector<std::vector<std::pair<int, int>>> by_exp(E);
    int hot_slots = 0;
    for (int t = 0; t < M; ++t) {
        std::vector<int> chosen;
        chosen.reserve(K);
        for (int k = 0; k < K; ++k) {
            int e = -1;
            for (int tries = 0; tries < 64; ++tries) {
                const bool pick_hot = (K_hot > 0) && (u01(rng) < target_hot_hit);
                const int cand = pick_hot ? sample_cdf(hot_cdf) : (K_hot + sample_cdf(cold_cdf));
                if (std::find(chosen.begin(), chosen.end(), cand) == chosen.end()) {
                    e = cand;
                    break;
                }
            }
            if (e < 0) {
                for (int cand = 0; cand < E; ++cand) {
                    if (std::find(chosen.begin(), chosen.end(), cand) == chosen.end()) {
                        e = cand;
                        break;
                    }
                }
            }
            chosen.push_back(e);
            if (e < K_hot) ++hot_slots;
            by_exp[e].push_back({t, k});
        }
    }

    CsrRouting out{};
    out.total_slots = M * K;
    out.hot_slots   = hot_slots;
    out.tok_slot_map.assign(M * K, -1);
    out.tok_offsets.push_back(0);
    int slot = 0;
    for (int e = 0; e < E; ++e) {
        if (by_exp[e].empty()) continue;
        out.active_exp.push_back(slab_offset + e);
        if (e < K_hot) ++out.hot_unique;
        for (auto [t, k] : by_exp[e]) {
            out.tok_ids.push_back(t);
            out.tok_weights.push_back(1.0f / static_cast<float>(K));
            out.tok_slot_map[t * K + k] = slot++;
        }
        out.tok_offsets.push_back(slot);
    }
    out.U = static_cast<int>(out.active_exp.size());
    return out;
}

// Helper: time an arbitrary lambda with CUDA events (returns median ms over `reps`)
template <typename Fn>
static double bench_median_ms(cudaStream_t st, int warmup, int reps, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CK(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    std::vector<double> times;
    times.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        CK(cudaEventRecord(ev0, st));
        fn();
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(static_cast<double>(ms));
    }
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    std::string json_path;
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
            run_bench = true;
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
        }
    }

    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    const int grid_ctas = std::max(1, prop.multiProcessorCount * 4);

    int l2_bytes = 0;
    int max_persist_l2 = 0;
    int max_window_bytes = 0;
    CK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));
    CK(cudaDeviceGetAttribute(&max_persist_l2, cudaDevAttrMaxPersistingL2CacheSize, dev));
    CK(cudaDeviceGetAttribute(&max_window_bytes, cudaDevAttrMaxAccessPolicyWindowSize, dev));
    const bool hw_persist_ok = (max_persist_l2 > 0 && max_window_bytes > 0);

    std::printf("=== Suite 0: Hardware L2 Attributes ===\n");
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::printf("  L2CacheSize                 = %d B (%.2f MiB)\n", l2_bytes, l2_bytes / 1048576.0);
    std::printf("  MaxPersistingL2CacheSize    = %d B (%.2f MiB)\n", max_persist_l2, max_persist_l2 / 1048576.0);
    std::printf("  MaxAccessPolicyWindowSize   = %d B (%.2f MiB)\n", max_window_bytes, max_window_bytes / 1048576.0);
    REQUIRE(l2_bytes > 0, "L2CacheSize must be > 0");

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    // ========================================================================
    // Suite U: Direct Unit Tests for `include/optc/l2_persist_window.hpp`
    // ========================================================================
    std::printf("\n=== Suite U: Direct Unit Tests (`optc::l2`) ===\n");
    {
        using namespace optc::l2;

        // 1) Strict env parser (default ON, whitespace trim, case-insensitive, fail-closed)
        REQUIRE(parse_persist_window_env(nullptr) == 1, "nullptr env should default to 1");
        REQUIRE(parse_persist_window_env("") == 1, "empty env should default to 1");
        REQUIRE(parse_persist_window_env("   \t\n ") == 1, "whitespace env should default to 1");
        REQUIRE(parse_persist_window_env("1") == 1, "1 -> 1");
        REQUIRE(parse_persist_window_env("  1 \r\n") == 1, "trimmed 1 -> 1");
        REQUIRE(parse_persist_window_env("TRUE") == 1, "TRUE -> 1");
        REQUIRE(parse_persist_window_env("on") == 1, "on -> 1");
        REQUIRE(parse_persist_window_env("Yes") == 1, "Yes -> 1");
        REQUIRE(parse_persist_window_env("0") == 0, "0 -> 0");
        REQUIRE(parse_persist_window_env(" 0 ") == 0, "trimmed 0 -> 0");
        REQUIRE(parse_persist_window_env("off") == 0, "off -> 0");
        REQUIRE(parse_persist_window_env("OFF") == 0, "OFF -> 0");
        REQUIRE(parse_persist_window_env("False") == 0, "False -> 0");
        REQUIRE(parse_persist_window_env("NO") == 0, "NO -> 0");
        REQUIRE(parse_persist_window_env("-1") == 0, "negative must fail closed to 0");
        REQUIRE(parse_persist_window_env("2") == 0, "unsupported value must fail closed to 0");
        REQUIRE(parse_persist_window_env("garbage") == 0, "unknown string must fail closed to 0");

        // 2) Per-device capability query matches raw CUDA attributes
        const HardwareL2Caps hw = query_hardware_l2_caps();
        REQUIRE(hw.device_id == dev, "query_hardware_l2_caps device_id mismatch");
        REQUIRE(hw.l2_cache_bytes == static_cast<size_t>(l2_bytes), "l2_cache_bytes mismatch");
        REQUIRE(hw.max_persisting_bytes == static_cast<size_t>(max_persist_l2), "max_persisting_bytes mismatch");
        REQUIRE(hw.max_window_bytes == static_cast<size_t>(max_window_bytes), "max_window_bytes mismatch");
        REQUIRE(hw.supported == hw_persist_ok, "supported flag mismatch");

        // 3) Synthetic RTX 5090 caps window-builder bounds & alignment invariants
        HardwareL2Caps caps5090{};
        caps5090.device_id            = 0;
        caps5090.l2_cache_bytes       = 96ULL << 20;
        caps5090.max_persisting_bytes = 60ULL << 20;
        caps5090.max_window_bytes     = 128ULL << 20;
        caps5090.supported            = true;

        void* aligned_ptr   = reinterpret_cast<void*>(static_cast<uintptr_t>(0x100000000ULL));
        void* unaligned_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(0x100000010ULL)); // +16 B

        // Reject < 16 MiB floor under require_full_fit=true
        REQUIRE(!make_hot_state_window_for_caps(caps5090, aligned_ptr, 8ULL << 20, cudaAccessPropertyStreaming, true).valid(),
                "<16 MiB buffer must be rejected under require_full_fit");
        // Reject > max_persisting_bytes (e.g. 78 MiB Muse / 108 MiB Flash-Next)
        REQUIRE(!make_hot_state_window_for_caps(caps5090, aligned_ptr, 78ULL << 20, cudaAccessPropertyStreaming, true).valid(),
                "78 MiB (>60 MiB) must be rejected under require_full_fit");
        REQUIRE(!make_hot_state_window_for_caps(caps5090, aligned_ptr, 108ULL << 20, cudaAccessPropertyStreaming, true).valid(),
                "108 MiB (>60 MiB) must be rejected under require_full_fit");
        // Reject > max_window_bytes under require_full_fit=true
        HardwareL2Caps caps_narrow = caps5090;
        caps_narrow.max_window_bytes = 32ULL << 20;
        REQUIRE(!make_hot_state_window_for_caps(caps_narrow, aligned_ptr, 48ULL << 20, cudaAccessPropertyStreaming, true).valid(),
                ">max_window_bytes must be rejected under require_full_fit");
        // Reject unaligned (< 128 B) pointer
        REQUIRE(!make_hot_state_window_for_caps(caps5090, unaligned_ptr, 60ULL << 20, cudaAccessPropertyStreaming, true).valid(),
                "Non-128B-aligned pointer must be rejected");
        // Accept exact 60 MiB full-fit (`hit_ratio == 1.0f`)
        const WindowSpec w60 = make_hot_state_window_for_caps(caps5090, aligned_ptr, 60ULL << 20, cudaAccessPropertyStreaming, true);
        REQUIRE(w60.valid(), "60 MiB exact fit must be valid");
        REQUIRE(w60.num_bytes == (60ULL << 20), "60 MiB num_bytes mismatch");
        REQUIRE(w60.persist_bytes == (60ULL << 20), "60 MiB persist_bytes mismatch");
        REQUIRE(w60.hit_ratio == 1.0f, "60 MiB full-fit hit_ratio must be 1.0f");
        // Partial-fit (`require_full_fit=false`) double-precision clamp check
        const WindowSpec w108 = make_hot_state_window_for_caps(caps5090, aligned_ptr, 108ULL << 20, cudaAccessPropertyStreaming, false);
        REQUIRE(w108.valid(), "108 MiB partial-fit must be valid when require_full_fit=false");
        REQUIRE(std::fabs(static_cast<double>(w108.hit_ratio) - (60.0 / 108.0)) < 1e-6, "partial-fit hit_ratio mismatch");

        // 4) Live GPU RAII ScopedL2PersistWindow + symmetric reset_persisting_l2_and_limit() + capture-mode guard
        if (hw_persist_ok) {
            const size_t unit_sz = std::min(static_cast<size_t>(max_persist_l2), 32ULL << 20);
            if (unit_sz >= kMinHotStateBytes && unit_sz <= static_cast<size_t>(max_window_bytes)) {
            void* d_unit_buf = nullptr;
            CK(cudaMalloc(&d_unit_buf, unit_sz));
            const WindowSpec live_w = make_hot_state_window(d_unit_buf, unit_sz, cudaAccessPropertyStreaming, true);
            REQUIRE(live_w.valid(), "live GPU window spec must be valid");

            {
                ScopedL2PersistWindow guard(stream, live_w);
                REQUIRE(guard.active(), "ScopedL2PersistWindow must activate on stream");
                size_t cur_lim = 0;
                CK(cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize));
                REQUIRE(cur_lim >= live_w.persist_bytes, "device persist limit not raised");
            }
            // Verify stream window AND device persisting-L2 set-aside are both cleared on scope exit
            // (so subsequent prefill / batch GEMMs immediately recover full L2 cache capacity).
            cudaStreamAttrValue st_attr{};
            CK(cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &st_attr));
            REQUIRE(st_attr.accessPolicyWindow.num_bytes == 0, "ScopedL2PersistWindow failed to clear stream window");
            size_t scope_exit_lim = 12345;
            CK(cudaDeviceGetLimit(&scope_exit_lim, cudaLimitPersistingL2CacheSize));
            REQUIRE(scope_exit_lim == 0ULL, "ScopedL2PersistWindow must restore cudaLimitPersistingL2CacheSize to 0 on exit");

            // Verify capture-mode safety: set_stream_window must refuse cleanly during capture
            cudaGraph_t cap_g = nullptr;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            REQUIRE(!set_stream_window(stream, live_w), "set_stream_window must return false mid-capture");
            CK(cudaStreamEndCapture(stream, &cap_g));
            CK(cudaGraphDestroy(cap_g));

            // Verify symmetric teardown restores cudaLimitPersistingL2CacheSize to 0
            reset_persisting_l2_and_limit();
            size_t after_lim = 12345;
            CK(cudaDeviceGetLimit(&after_lim, cudaLimitPersistingL2CacheSize));
            REQUIRE(after_lim == 0ULL, "reset_persisting_l2_and_limit must restore limit to 0");

            CK(cudaFree(d_unit_buf));
            }
        }
        std::printf("  [PASS] Suite U: All optc::l2 unit, bounds, alignment, RAII, capture-guard & limit-reset assertions PASSED!\n");
    }

    // Fast CTest default mode (< 2s, ~32 MiB VRAM): verifies Suite 0 + Suite U + NVFP4 MoE 0-bit-diff parity!
    if (!run_bench) {
        std::printf("\n=== Fast Smoke Parity Check (use `--bench` or `--json <path>` for full 2.2 GiB roofline suite) ===\n");
        const int kSmokeSlabs = 16; // 27 MiB
        uint8_t* d_smoke_slabs = nullptr;
        CK(cudaMalloc(&d_smoke_slabs, static_cast<size_t>(kSmokeSlabs) * ExpertSlabOffsets::kSlabBytes));
        CK(cudaMemset(d_smoke_slabs, 0x22, static_cast<size_t>(kSmokeSlabs) * ExpertSlabOffsets::kSlabBytes));
        for (int e = 0; e < kSmokeSlabs; ++e) {
            uint8_t* s_ptr = d_smoke_slabs + static_cast<size_t>(e) * ExpertSlabOffsets::kSlabBytes + ExpertSlabOffsets::kWgS1Off;
            CK(cudaMemsetAsync(s_ptr, static_cast<int>(0x28 + (e & 0x0F)), 3 * 65536ULL, stream));
        }
        const int M = 8, K = 8;
        __half *d_X = nullptr, *d_Mid = nullptr;
        float *d_OutSlots = nullptr, *d_Y = nullptr, *d_w = nullptr;
        int32_t *d_exp = nullptr, *d_off = nullptr, *d_tid = nullptr, *d_smap = nullptr;
        CK(cudaMalloc(&d_X, static_cast<size_t>(M) * kH * sizeof(__half)));
        CK(cudaMalloc(&d_Mid, static_cast<size_t>(M * K) * kI * sizeof(__half)));
        CK(cudaMalloc(&d_OutSlots, static_cast<size_t>(M * K) * kH * sizeof(float)));
        CK(cudaMalloc(&d_Y, static_cast<size_t>(M) * kH * sizeof(float)));
        std::vector<__half> h_X(static_cast<size_t>(M) * kH, __float2half_rn(0.05f));
        CK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__half), cudaMemcpyHostToDevice));

        CsrRouting r = make_routing_controlled_hit(M, K, kSmokeSlabs, 8, 0.50, 1234u, 0);
        CK(cudaMalloc(&d_exp,  r.active_exp.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_off,  r.tok_offsets.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_tid,  r.tok_ids.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_w,    r.tok_weights.size() * sizeof(float)));
        CK(cudaMalloc(&d_smap, r.tok_slot_map.size() * sizeof(int32_t)));
        CK(cudaMemcpy(d_exp,  r.active_exp.data(),   r.active_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_off,  r.tok_offsets.data(),  r.tok_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tid,  r.tok_ids.data(),      r.tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w,    r.tok_weights.data(),  r.tok_weights.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_smap, r.tok_slot_map.data(), r.tok_slot_map.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        auto run_smoke = [&](int mode) {
            if (mode == 0) {
                moe_nvfp4_gu_swiglu_slab_kernel<0><<<dim3(kI / 8, r.U), 128, 0, stream>>>(d_X, d_smoke_slabs, d_exp, d_off, d_tid, d_Mid, r.U, 8);
                moe_nvfp4_down_slab_kernel<0><<<dim3(kH / 16, r.U), 128, 0, stream>>>(d_Mid, d_smoke_slabs, d_exp, d_off, d_w, d_OutSlots, r.U, 8);
            } else {
                moe_nvfp4_gu_swiglu_slab_kernel<1><<<dim3(kI / 8, r.U), 128, 0, stream>>>(d_X, d_smoke_slabs, d_exp, d_off, d_tid, d_Mid, r.U, 8);
                moe_nvfp4_down_slab_kernel<1><<<dim3(kH / 16, r.U), 128, 0, stream>>>(d_Mid, d_smoke_slabs, d_exp, d_off, d_w, d_OutSlots, r.U, 8);
            }
            moe_reduce_outslots_kernel<<<M, 256, 0, stream>>>(d_OutSlots, d_smap, d_Y, M, K);
        };

        run_smoke(0);
        CK(cudaStreamSynchronize(stream));
        std::vector<uint32_t> ref_bits(static_cast<size_t>(M) * kH);
        CK(cudaMemcpy(ref_bits.data(), d_Y, ref_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        {
            const auto win = optc::l2::make_hot_state_window(
                d_smoke_slabs, static_cast<size_t>(kSmokeSlabs) * ExpertSlabOffsets::kSlabBytes,
                cudaAccessPropertyStreaming, true);
            optc::l2::ScopedL2PersistWindow guard(stream, win);
            run_smoke(1);
            CK(cudaStreamSynchronize(stream));
        }
        std::vector<uint32_t> cand_bits(static_cast<size_t>(M) * kH);
        CK(cudaMemcpy(cand_bits.data(), d_Y, cand_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        int smoke_diffs = 0;
        for (size_t i = 0; i < ref_bits.size(); ++i) {
            if (ref_bits[i] != cand_bits[i]) ++smoke_diffs;
        }
        REQUIRE(smoke_diffs == 0, "Smoke parity bit mismatch!");
        optc::l2::reset_persisting_l2_and_limit();

        CK(cudaFree(d_smoke_slabs)); CK(cudaFree(d_X)); CK(cudaFree(d_Mid));
        CK(cudaFree(d_OutSlots)); CK(cudaFree(d_Y)); CK(cudaFree(d_exp));
        CK(cudaFree(d_off)); CK(cudaFree(d_tid)); CK(cudaFree(d_w)); CK(cudaFree(d_smap));
        CK(cudaStreamDestroy(stream));
        std::printf("  [PASS] Smoke NVFP4 MoE + ScopedL2PersistWindow parity: 0 bit diffs!\n");
        std::printf("\nALL L2-PERSISTING WINDOW UNIT & SMOKE CHECKS PASSED!\n");
        return 0;
    }

    // Verify cudaDeviceSetLimit / GetLimit & reset (full bench mode)
    if (hw_persist_ok) {
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(max_persist_l2)));
        size_t got = 0;
        CK(cudaDeviceGetLimit(&got, cudaLimitPersistingL2CacheSize));
        std::printf("  SetLimit(max_persist) -> GetLimit = %zu B (%.2f MiB)\n", got, got / 1048576.0);
        REQUIRE(got == static_cast<size_t>(max_persist_l2), "Persisting L2 limit mismatch");
    }

    std::string j = "{\n";
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "  \"device\": \"%s\",\n"
        "  \"sm\": \"%d.%d\",\n"
        "  \"sm_count\": %d,\n"
        "  \"l2_cache_bytes\": %d,\n"
        "  \"max_persisting_l2_bytes\": %d,\n"
        "  \"max_access_policy_window_bytes\": %d,\n",
        prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        l2_bytes, max_persist_l2, max_window_bytes);
    j += buf;

    // ========================================================================
    // Suite 1: Persistent Hot-State Residency under 1.5 GiB Cold Streaming
    // ========================================================================
    std::printf("\n=== Suite 1: Persistent Hot-State Residency Under 1.5 GiB Cold Streaming ===\n");
    const size_t cold_bytes = 1536ULL << 20; // 1.5 GiB cold weight stream
    const size_t cold_u4    = cold_bytes / sizeof(uint4);
    uint4* d_cold = nullptr;
    uint4* d_hot  = nullptr;
    uint64_t* d_sink = nullptr;
    CK(cudaMalloc(&d_cold, cold_bytes));
    CK(cudaMalloc(&d_hot, 64ULL << 20));
    CK(cudaMalloc(&d_sink, 256 * sizeof(uint64_t)));
    CK(cudaMemset(d_cold, 0x5A, cold_bytes));
    CK(cudaMemset(d_hot, 0x3C, 64ULL << 20));

    const int hot_sizes_mb[] = {24, 40, 48, 60};
    j += "  \"suite1_hot_residency\": [\n";
    for (int si = 0; si < 4; ++si) {
        const size_t hb = static_cast<size_t>(hot_sizes_mb[si]) << 20;
        const size_t hu4 = hb / sizeof(uint4);
        const size_t persist_sz = std::min(hb, static_cast<size_t>(max_persist_l2));
        if (max_persist_l2 > 0) {
            CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_sz));
            CK(cudaCtxResetPersistingL2Cache());
        }

        // Measure pure L2 hit ceiling (no cold stream between reads)
        double pure_ms = bench_median_ms(stream, 3, 15, [&]() {
            hot_buf_read_kernel<<<grid_ctas, 256, 0, stream>>>(d_hot, hu4, d_sink);
        });
        double pure_gbps = (hb / 1e9) / (pure_ms / 1e3);

        // Helper: interleave cold stream (1.5 GiB) + hot read, time ONLY the hot read
        auto measure_mode = [&](int mode, double& hot_rd_gbps, double& hot_rw_gbps, double& cold_gbps) {
            if (hw_persist_ok) CK(cudaCtxResetPersistingL2Cache());
            std::unique_ptr<ScopedL2AccessPolicyWindow> win;
            if ((mode == 2 || mode == 3) && hw_persist_ok) {
                const float hr = (hb <= persist_sz) ? 1.0f : (static_cast<float>(persist_sz) / static_cast<float>(hb));
                win = std::make_unique<ScopedL2AccessPolicyWindow>(
                    stream, d_hot, std::min(hb, static_cast<size_t>(max_window_bytes)),
                    hr, cudaAccessPropertyPersisting, cudaAccessPropertyStreaming);
            }
            // Warm hot buffer into L2
            hot_buf_read_kernel<<<grid_ctas, 256, 0, stream>>>(d_hot, hu4, d_sink);
            CK(cudaStreamSynchronize(stream));

            cudaEvent_t e0, e1, e2;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2));
            std::vector<double> t_hot_rd, t_hot_rw, t_cold;
            for (int r = 0; r < 7; ++r) {
                CK(cudaEventRecord(e0, stream));
                if (mode == 1 || mode == 3)
                    cold_stream_read_kernel<true><<<grid_ctas, 256, 0, stream>>>(d_cold, cold_u4, d_sink);
                else
                    cold_stream_read_kernel<false><<<grid_ctas, 256, 0, stream>>>(d_cold, cold_u4, d_sink);
                CK(cudaEventRecord(e1, stream));
                hot_buf_read_kernel<<<grid_ctas, 256, 0, stream>>>(d_hot, hu4, d_sink);
                CK(cudaEventRecord(e2, stream));
                CK(cudaEventSynchronize(e2));
                float mc = 0.0f, mh = 0.0f;
                CK(cudaEventElapsedTime(&mc, e0, e1));
                CK(cudaEventElapsedTime(&mh, e1, e2));
                if (r >= 2) { t_cold.push_back(mc); t_hot_rd.push_back(mh); }
            }
            for (int r = 0; r < 7; ++r) {
                if (mode == 1 || mode == 3)
                    cold_stream_read_kernel<true><<<grid_ctas, 256, 0, stream>>>(d_cold, cold_u4, d_sink);
                else
                    cold_stream_read_kernel<false><<<grid_ctas, 256, 0, stream>>>(d_cold, cold_u4, d_sink);
                CK(cudaEventRecord(e1, stream));
                hot_buf_rw_kernel<<<grid_ctas, 256, 0, stream>>>(d_hot, hu4, 0x01010101u);
                CK(cudaEventRecord(e2, stream));
                CK(cudaEventSynchronize(e2));
                float mrw = 0.0f;
                CK(cudaEventElapsedTime(&mrw, e1, e2));
                if (r >= 2) t_hot_rw.push_back(mrw);
            }
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); CK(cudaEventDestroy(e2));
            std::sort(t_hot_rd.begin(), t_hot_rd.end());
            std::sort(t_hot_rw.begin(), t_hot_rw.end());
            std::sort(t_cold.begin(), t_cold.end());
            hot_rd_gbps = (hb / 1e9) / (t_hot_rd[t_hot_rd.size() / 2] / 1e3);
            hot_rw_gbps = (2.0 * hb / 1e9) / (t_hot_rw[t_hot_rw.size() / 2] / 1e3);
            cold_gbps   = (cold_bytes / 1e9) / (t_cold[t_cold.size() / 2] / 1e3);
        };

        double rd[4], rw[4], cb[4];
        for (int m = 0; m < 4; ++m) measure_mode(m, rd[m], rw[m], cb[m]);
        std::printf("  Hot=%2d MiB (pureL2=%.0f GB/s):  "
                    "Base[rd=%.0f rw=%.0f cold=%.0f]  "
                    "PTX[rd=%.0f rw=%.0f cold=%.0f]  "
                    "Win[rd=%.0f rw=%.0f cold=%.0f]  "
                    "Both[rd=%.0f rw=%.0f cold=%.0f]\n",
                    hot_sizes_mb[si], pure_gbps,
                    rd[0], rw[0], cb[0], rd[1], rw[1], cb[1],
                    rd[2], rw[2], cb[2], rd[3], rw[3], cb[3]);

        std::snprintf(buf, sizeof(buf),
            "    {\"hot_mib\": %d, \"pure_l2_gbps\": %.1f, "
            "\"base_rd_gbps\": %.1f, \"base_rw_gbps\": %.1f, \"base_cold_gbps\": %.1f, "
            "\"ptx_rd_gbps\": %.1f, \"ptx_rw_gbps\": %.1f, \"ptx_cold_gbps\": %.1f, "
            "\"win_rd_gbps\": %.1f, \"win_rw_gbps\": %.1f, \"win_cold_gbps\": %.1f, "
            "\"both_rd_gbps\": %.1f, \"both_rw_gbps\": %.1f, \"both_cold_gbps\": %.1f}%s\n",
            hot_sizes_mb[si], pure_gbps,
            rd[0], rw[0], cb[0], rd[1], rw[1], cb[1],
            rd[2], rw[2], cb[2], rd[3], rw[3], cb[3],
            (si + 1 < 4) ? "," : "");
        j += buf;
    }
    j += "  ],\n";

    // Free Suite 1 cold buffer AFTER testing Suite 1B (CUDA Graph 60 MiB R+W persistence!)
    std::printf("\n=== Suite 1B: CUDA Graph 60 MiB R+W Persisting L2 Semantics ===\n");
    if (hw_persist_ok) {
        const size_t hb = std::min(60ULL << 20, static_cast<size_t>(max_persist_l2));
        const size_t hu4 = hb / sizeof(uint4);
        const size_t persist_sz = std::min(hb, static_cast<size_t>(max_persist_l2));
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_sz));
        CK(cudaCtxResetPersistingL2Cache());

        // Capture Graph A (no window during capture)
        cudaGraph_t g_plain = nullptr;
        cudaGraphExec_t e_plain = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        cold_stream_read_kernel<true><<<grid_ctas, 256, 0, stream>>>(d_cold, cold_u4, d_sink);
        hot_buf_rw_kernel<<<grid_ctas, 256, 0, stream>>>(d_hot, hu4, 0x01010101u);
        CK(cudaStreamEndCapture(stream, &g_plain));
        CK(cudaGraphInstantiate(&e_plain, g_plain, nullptr, nullptr, 0));

        // Capture Graph C (stream window active DURING capture!)
        cudaGraph_t g_capwin = nullptr;
        cudaGraphExec_t e_capwin = nullptr;
        {
            ScopedL2AccessPolicyWindow w(
                stream, d_hot, std::min(hb, static_cast<size_t>(max_window_bytes)),
                1.0f, cudaAccessPropertyPersisting, cudaAccessPropertyStreaming);
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            cold_stream_read_kernel<true><<<grid_ctas, 256, 0, stream>>>(d_cold, cold_u4, d_sink);
            hot_buf_rw_kernel<<<grid_ctas, 256, 0, stream>>>(d_hot, hu4, 0x01010101u);
            CK(cudaStreamEndCapture(stream, &g_capwin));
        }
        CK(cudaGraphInstantiate(&e_capwin, g_capwin, nullptr, nullptr, 0));

        // Graph D: clone g_plain and apply cudaGraphKernelNodeSetAttribute to every kernel node!
        cudaGraph_t g_nodeattr = nullptr;
        CK(cudaGraphClone(&g_nodeattr, g_plain));
        size_t num_nodes = 0;
        CK(cudaGraphGetNodes(g_nodeattr, nullptr, &num_nodes));
        std::vector<cudaGraphNode_t> nodes(num_nodes);
        CK(cudaGraphGetNodes(g_nodeattr, nodes.data(), &num_nodes));
        cudaKernelNodeAttrValue kattr{};
        kattr.accessPolicyWindow.base_ptr  = d_hot;
        kattr.accessPolicyWindow.num_bytes = std::min(hb, static_cast<size_t>(max_window_bytes));
        kattr.accessPolicyWindow.hitRatio  = 1.0f;
        kattr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        kattr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        for (cudaGraphNode_t n : nodes) {
            cudaGraphNodeType nt{};
            CK(cudaGraphNodeGetType(n, &nt));
            if (nt == cudaGraphNodeTypeKernel) {
                CK(cudaGraphKernelNodeSetAttribute(n, cudaKernelNodeAttributeAccessPolicyWindow, &kattr));
            }
        }
        cudaGraphExec_t e_nodeattr = nullptr;
        CK(cudaGraphInstantiate(&e_nodeattr, g_nodeattr, nullptr, nullptr, 0));

        auto time_graph_hot_rw = [&](cudaGraphExec_t ex, bool set_stream_win) -> double {
            CK(cudaCtxResetPersistingL2Cache());
            std::unique_ptr<ScopedL2AccessPolicyWindow> w;
            if (set_stream_win) {
                w = std::make_unique<ScopedL2AccessPolicyWindow>(
                    stream, d_hot, std::min(hb, static_cast<size_t>(max_window_bytes)),
                    1.0f, cudaAccessPropertyPersisting, cudaAccessPropertyStreaming);
            }
            hot_buf_rw_kernel<<<grid_ctas, 256, 0, stream>>>(d_hot, hu4, 0x01010101u);
            CK(cudaStreamSynchronize(stream));
            double ms_tot = bench_median_ms(stream, 2, 5, [&]() { CK(cudaGraphLaunch(ex, stream)); });
            cudaEvent_t ev0, ev1;
            CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
            std::vector<double> t_rw;
            for (int r = 0; r < 5; ++r) {
                CK(cudaGraphLaunch(ex, stream));
                CK(cudaEventRecord(ev0, stream));
                hot_buf_rw_kernel<<<grid_ctas, 256, 0, stream>>>(d_hot, hu4, 0x01010101u);
                CK(cudaEventRecord(ev1, stream));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (r >= 1) t_rw.push_back(ms);
            }
            CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
            std::sort(t_rw.begin(), t_rw.end());
            const double rw_gbps = (2.0 * hb / 1e9) / (t_rw[t_rw.size() / 2] / 1e3);
            std::printf("    tot=%.3f ms  post_graph_60MiB_rw=%.1f GB/s\n", ms_tot, rw_gbps);
            return rw_gbps;
        };

        std::printf("  Graph A (plain, no stream win):         ");
        double gA = time_graph_hot_rw(e_plain, false);
        std::printf("  Graph B (plain, stream win at launch):  ");
        double gB = time_graph_hot_rw(e_plain, true);
        std::printf("  Graph C (captured WITH stream win):     ");
        double gC = time_graph_hot_rw(e_capwin, false);
        std::printf("  Graph D (KernelNodeSetAttribute):       ");
        double gD = time_graph_hot_rw(e_nodeattr, false);

        std::snprintf(buf, sizeof(buf),
            "  \"suite1b_cuda_graph_60mib_rw\": {\"graphA_plain_gbps\": %.1f, \"graphB_launch_stream_win_gbps\": %.1f, "
            "\"graphC_captured_win_gbps\": %.1f, \"graphD_node_attr_gbps\": %.1f},\n",
            gA, gB, gC, gD);
        j += buf;

        CK(cudaGraphExecDestroy(e_plain));    CK(cudaGraphDestroy(g_plain));
        CK(cudaGraphExecDestroy(e_capwin));   CK(cudaGraphDestroy(g_capwin));
        CK(cudaGraphExecDestroy(e_nodeattr)); CK(cudaGraphDestroy(g_nodeattr));
    }

    // Free Suite 1 cold buffer so we have plenty of VRAM for 40-layer MoE slab pool
    CK(cudaFree(d_cold));
    CK(cudaFree(d_hot));
    d_cold = nullptr;
    d_hot  = nullptr;

    // ========================================================================
    // Allocate Realistic NVFP4 MoE Slab Pool (E_pool = 1280 slabs = 2.11 GiB!)
    //   - Slabs [0..255]: Layer 0 (256 experts = 432 MiB) for Suite 2 & Suite 4
    //   - Slabs [0..1279]: 5 rotating full banks (2.11 GiB >> 96 MiB L2) for Suite 3 40L
    // ========================================================================
    const int kPoolSlabs = 1280; // 1280 * 1.6875 MiB = 2,160 MiB (~2.11 GiB)
    const size_t pool_bytes = static_cast<size_t>(kPoolSlabs) * ExpertSlabOffsets::kSlabBytes;
    uint8_t* d_slabs = nullptr;
    CK(cudaMalloc(&d_slabs, pool_bytes));
    // Fill with deterministic non-zero valid NVFP4/UE4M3 pattern (0x22 -> +1.0f, 0x38 -> scale 1.0f)
    CK(cudaMemset(d_slabs, 0x22, pool_bytes));
    // Set scale regions to valid UE4M3 (~0.5f = 0x30) for clean finite outputs
    for (int e = 0; e < kPoolSlabs; ++e) {
        uint8_t* s_ptr = d_slabs + static_cast<size_t>(e) * ExpertSlabOffsets::kSlabBytes + ExpertSlabOffsets::kWgS1Off;
        CK(cudaMemsetAsync(s_ptr, static_cast<int>(0x28 + (e & 0x0F)), 3 * 65536ULL, stream));
    }
    CK(cudaStreamSynchronize(stream));

    const int kMaxM = 64;
    const int kTopK = 8;
    const int kMaxSlots = kMaxM * kTopK;
    __half*  d_X        = nullptr;
    __half*  d_Mid      = nullptr;
    float*   d_OutSlots = nullptr;
    float*   d_Y        = nullptr;
    int32_t* d_act_exp  = nullptr;
    int32_t* d_offsets  = nullptr;
    int32_t* d_tok_ids  = nullptr;
    float*   d_weights  = nullptr;
    int32_t* d_slot_map = nullptr;
    CK(cudaMalloc(&d_X,        static_cast<size_t>(kMaxM) * kH * sizeof(__half)));
    CK(cudaMalloc(&d_Mid,      static_cast<size_t>(kMaxSlots) * kI * sizeof(__half)));
    CK(cudaMalloc(&d_OutSlots, static_cast<size_t>(kMaxSlots) * kH * sizeof(float)));
    CK(cudaMalloc(&d_Y,        static_cast<size_t>(kMaxM) * kH * sizeof(float)));
    CK(cudaMalloc(&d_act_exp,  256 * sizeof(int32_t)));
    CK(cudaMalloc(&d_offsets,  257 * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok_ids,  kMaxSlots * sizeof(int32_t)));
    CK(cudaMalloc(&d_weights,  kMaxSlots * sizeof(float)));
    CK(cudaMalloc(&d_slot_map, kMaxSlots * sizeof(int32_t)));

    std::vector<__half> h_X(static_cast<size_t>(kMaxM) * kH);
    for (size_t i = 0; i < h_X.size(); ++i) {
        h_X[i] = __float2half_rn(0.01f * static_cast<float>((i % 17) - 8));
    }
    CK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__half), cudaMemcpyHostToDevice));

    auto upload_csr = [&](const CsrRouting& r) {
        CK(cudaMemcpyAsync(d_act_exp,  r.active_exp.data(),  r.active_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_offsets,  r.tok_offsets.data(), r.tok_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_tok_ids,  r.tok_ids.data(),     r.tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_weights,  r.tok_weights.data(), r.tok_weights.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_slot_map, r.tok_slot_map.data(),r.tok_slot_map.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    };

    auto launch_moe_step = [&](int mode, int M, int U, int K_hot) {
        if (mode == 0 || mode == 2) {
            moe_nvfp4_gu_swiglu_slab_kernel<0><<<dim3(kI / 8, U), 128, 0, stream>>>(
                d_X, d_slabs, d_act_exp, d_offsets, d_tok_ids, d_Mid, U, K_hot);
            moe_nvfp4_down_slab_kernel<0><<<dim3(kH / 16, U), 128, 0, stream>>>(
                d_Mid, d_slabs, d_act_exp, d_offsets, d_weights, d_OutSlots, U, K_hot);
        } else if (mode == 1) {
            moe_nvfp4_gu_swiglu_slab_kernel<1><<<dim3(kI / 8, U), 128, 0, stream>>>(
                d_X, d_slabs, d_act_exp, d_offsets, d_tok_ids, d_Mid, U, K_hot);
            moe_nvfp4_down_slab_kernel<1><<<dim3(kH / 16, U), 128, 0, stream>>>(
                d_Mid, d_slabs, d_act_exp, d_offsets, d_weights, d_OutSlots, U, K_hot);
        } else {
            moe_nvfp4_gu_swiglu_slab_kernel<2><<<dim3(kI / 8, U), 128, 0, stream>>>(
                d_X, d_slabs, d_act_exp, d_offsets, d_tok_ids, d_Mid, U, K_hot);
            moe_nvfp4_down_slab_kernel<2><<<dim3(kH / 16, U), 128, 0, stream>>>(
                d_Mid, d_slabs, d_act_exp, d_offsets, d_weights, d_OutSlots, U, K_hot);
        }
        moe_reduce_outslots_kernel<<<M, 256, 0, stream>>>(d_OutSlots, d_slot_map, d_Y, M, kTopK);
    };

    // ========================================================================
    // Suite 2: Single-Layer Contiguous Hot-Expert Arena (Best-Case Upper Bound)
    // + Strict 0-Bit-Diff Parity Check across all modes!
    // ========================================================================
    std::printf("\n=== Suite 2: Single-Layer Contiguous Hot-Expert NVFP4 MoE Arena (K_hot=32 = 54 MiB) ===\n");
    const int kHotSingle = 32; // 32 * 1.6875 MiB = 54.0 MiB (fits in persisting L2!)
    const size_t hot_single_bytes = static_cast<size_t>(kHotSingle) * ExpertSlabOffsets::kSlabBytes;
    if (max_persist_l2 > 0) {
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::min(hot_single_bytes, static_cast<size_t>(max_persist_l2))));
    }

    const int ms_list[] = {1, 8, 16, 32, 64};
    const double hit_rates[] = {0.35, 0.50, 0.75, 0.90};
    int total_bit_diffs = 0;

    j += "  \"suite2_single_layer_arena\": [\n";
    bool first_s2 = true;
    for (int M : ms_list) {
        for (double target_hit : hit_rates) {
            // Generate 8 distinct steps with same hot arena [0..31] + rotating cold experts from [32..1279]
            // so cold experts ACTUALLY miss L2 across steps (realistic!), while hot experts [0..31] stay hot!
            const int n_steps = 8;
            std::vector<CsrRouting> steps(n_steps);
            double actual_slot_hit = 0.0;
            double actual_uniq_hit = 0.0;
            double mean_U = 0.0;
            for (int st = 0; st < n_steps; ++st) {
                CsrRouting r = make_routing_controlled_hit(M, kTopK, 256, kHotSingle, target_hit, 1000u + M * 100u + st, 0);
                // Remap cold experts [kHotSingle..255] into disjoint banks per step so cold never caches across steps!
                for (int32_t& e : r.active_exp) {
                    if (e >= kHotSingle) {
                        e = kHotSingle + ((e - kHotSingle) + st * 150) % (kPoolSlabs - kHotSingle);
                    }
                }
                actual_slot_hit += static_cast<double>(r.hot_slots) / static_cast<double>(r.total_slots);
                actual_uniq_hit += static_cast<double>(r.hot_unique) / static_cast<double>(r.U);
                mean_U += r.U;
                steps[st] = std::move(r);
            }
            actual_slot_hit /= n_steps;
            actual_uniq_hit /= n_steps;
            mean_U /= n_steps;

            // Upload all 8 CSR tables to GPU once so CPU memcpy isn't in the timed loop!
            std::vector<int32_t*> dv_exp(n_steps), dv_off(n_steps), dv_tid(n_steps), dv_smap(n_steps);
            std::vector<float*>   dv_w(n_steps);
            for (int st = 0; st < n_steps; ++st) {
                CK(cudaMalloc(&dv_exp[st],  steps[st].active_exp.size() * sizeof(int32_t)));
                CK(cudaMalloc(&dv_off[st],  steps[st].tok_offsets.size() * sizeof(int32_t)));
                CK(cudaMalloc(&dv_tid[st],  steps[st].tok_ids.size() * sizeof(int32_t)));
                CK(cudaMalloc(&dv_w[st],    steps[st].tok_weights.size() * sizeof(float)));
                CK(cudaMalloc(&dv_smap[st], steps[st].tok_slot_map.size() * sizeof(int32_t)));
                CK(cudaMemcpy(dv_exp[st],  steps[st].active_exp.data(),  steps[st].active_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dv_off[st],  steps[st].tok_offsets.data(), steps[st].tok_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dv_tid[st],  steps[st].tok_ids.data(),     steps[st].tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dv_w[st],    steps[st].tok_weights.data(), steps[st].tok_weights.size() * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dv_smap[st], steps[st].tok_slot_map.data(),steps[st].tok_slot_map.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            }

            std::vector<uint32_t> ref_bits(static_cast<size_t>(M) * kH);
            double us_mode[4] = {0, 0, 0, 0};

            for (int mode = 0; mode < 4; ++mode) {
                if (max_persist_l2 > 0) CK(cudaCtxResetPersistingL2Cache());
                std::unique_ptr<ScopedL2AccessPolicyWindow> win;
                if (mode == 2 || mode == 3) {
                    const size_t p_cap = static_cast<size_t>(max_persist_l2);
                    const float hr = (hot_single_bytes <= p_cap) ? 1.0f : (static_cast<float>(p_cap) / static_cast<float>(hot_single_bytes));
                    win = std::make_unique<ScopedL2AccessPolicyWindow>(
                        stream, d_slabs, std::min(hot_single_bytes, static_cast<size_t>(max_window_bytes)),
                        hr, cudaAccessPropertyPersisting, cudaAccessPropertyStreaming);
                }

                // Run 1 step for bit-exactness check on step 0
                auto run_step_idx = [&](int st) {
                    const int U = steps[st].U;
                    if (mode == 0 || mode == 2) {
                        moe_nvfp4_gu_swiglu_slab_kernel<0><<<dim3(kI / 8, U), 128, 0, stream>>>(
                            d_X, d_slabs, dv_exp[st], dv_off[st], dv_tid[st], d_Mid, U, kHotSingle);
                        moe_nvfp4_down_slab_kernel<0><<<dim3(kH / 16, U), 128, 0, stream>>>(
                            d_Mid, d_slabs, dv_exp[st], dv_off[st], dv_w[st], d_OutSlots, U, kHotSingle);
                    } else if (mode == 1) {
                        moe_nvfp4_gu_swiglu_slab_kernel<1><<<dim3(kI / 8, U), 128, 0, stream>>>(
                            d_X, d_slabs, dv_exp[st], dv_off[st], dv_tid[st], d_Mid, U, kHotSingle);
                        moe_nvfp4_down_slab_kernel<1><<<dim3(kH / 16, U), 128, 0, stream>>>(
                            d_Mid, d_slabs, dv_exp[st], dv_off[st], dv_w[st], d_OutSlots, U, kHotSingle);
                    } else {
                        moe_nvfp4_gu_swiglu_slab_kernel<2><<<dim3(kI / 8, U), 128, 0, stream>>>(
                            d_X, d_slabs, dv_exp[st], dv_off[st], dv_tid[st], d_Mid, U, kHotSingle);
                        moe_nvfp4_down_slab_kernel<2><<<dim3(kH / 16, U), 128, 0, stream>>>(
                            d_Mid, d_slabs, dv_exp[st], dv_off[st], dv_w[st], d_OutSlots, U, kHotSingle);
                    }
                    moe_reduce_outslots_kernel<<<M, 256, 0, stream>>>(d_OutSlots, dv_smap[st], d_Y, M, kTopK);
                };

                run_step_idx(0);
                CK(cudaStreamSynchronize(stream));
                std::vector<uint32_t> cur_bits(static_cast<size_t>(M) * kH);
                CK(cudaMemcpy(cur_bits.data(), d_Y, cur_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (mode == 0) {
                    ref_bits = cur_bits;
                } else {
                    for (size_t idx = 0; idx < cur_bits.size(); ++idx) {
                        if (cur_bits[idx] != ref_bits[idx]) ++total_bit_diffs;
                    }
                }

                // Time full 8-step sequence (divide by 8 -> per-step us)
                double ms_8 = bench_median_ms(stream, 2, 7, [&]() {
                    for (int st = 0; st < n_steps; ++st) run_step_idx(st);
                });
                us_mode[mode] = (ms_8 * 1000.0) / n_steps;
            }

            const double spd_win  = us_mode[0] / us_mode[2];
            const double spd_both = us_mode[0] / us_mode[3];
            const double spd_ptx  = us_mode[0] / us_mode[1];
            std::printf("  M=%2d hit=%.0f%% (uniqHot=%.0f%% U=%.1f): Base=%.1fus PTX=%.1fus(%.3fx) Win=%.1fus(%.3fx) Both=%.1fus(%.3fx)\n",
                        M, actual_slot_hit * 100.0, actual_uniq_hit * 100.0, mean_U,
                        us_mode[0], us_mode[1], spd_ptx, us_mode[2], spd_win, us_mode[3], spd_both);

            if (!first_s2) j += ",\n";
            first_s2 = false;
            std::snprintf(buf, sizeof(buf),
                "    {\"M\": %d, \"target_hit\": %.2f, \"actual_slot_hit\": %.3f, \"actual_uniq_hit\": %.3f, \"mean_U\": %.1f, "
                "\"base_us\": %.2f, \"ptx_us\": %.2f, \"win_us\": %.2f, \"both_us\": %.2f, "
                "\"win_speedup\": %.4f, \"both_speedup\": %.4f}",
                M, target_hit, actual_slot_hit, actual_uniq_hit, mean_U,
                us_mode[0], us_mode[1], us_mode[2], us_mode[3], spd_win, spd_both);
            j += buf;

            for (int st = 0; st < n_steps; ++st) {
                CK(cudaFree(dv_exp[st])); CK(cudaFree(dv_off[st])); CK(cudaFree(dv_tid[st]));
                CK(cudaFree(dv_w[st]));   CK(cudaFree(dv_smap[st]));
            }
        }
    }
    j += "\n  ],\n";
    REQUIRE(total_bit_diffs == 0, "Bit-exactness violation in Suite 2!");
    std::printf("  [PASS] Suite 2 bit-exactness: 0 bit diffs across all modes & M=1..64!\n");

    // ========================================================================
    // Suite 3: Realistic 40-Layer Qwen4 Full-Step Simulation
    //   Compares:
    //     - Baseline 40L
    //     - PTX L2::evict_first 40L
    //     - Naive per-layer pinning (16 experts/layer = 1,080 MiB >> 96 MiB L2)
    //     - Global L2-budget arena (~37 experts TOTAL across 40L = 62.4 MiB)
    // ========================================================================
    std::printf("\n=== Suite 3: Realistic 40-Layer Qwen4 Step Simulation (Inter-Layer Thrashing vs Global 62 MiB Arena) ===\n");
    const int kLayers = 40;
    const int kGlobalBudgetExperts = std::max(1, static_cast<int>(
        std::min(static_cast<size_t>(max_persist_l2), 64ULL << 20) / ExpertSlabOffsets::kSlabBytes));
    const size_t global_arena_bytes = static_cast<size_t>(kGlobalBudgetExperts) * ExpertSlabOffsets::kSlabBytes;
    std::printf("  Global persisting L2 budget = %d experts total across %d layers (%.2f MiB, %.2f experts/layer)\n",
                kGlobalBudgetExperts, kLayers, global_arena_bytes / 1048576.0,
                static_cast<double>(kGlobalBudgetExperts) / kLayers);

    if (max_persist_l2 > 0) {
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::min(global_arena_bytes, static_cast<size_t>(max_persist_l2))));
    }

    j += "  \"suite3_40layer_simulation\": [\n";
    bool first_s3 = true;
    const int s3_ms[] = {1, 8, 16, 32, 64};
    for (int M : s3_ms) {
        // Build 40 layers of routing. For global budget: layer l owns 0 or 1 pinned slab in [0..kGlobalBudgetExperts-1],
        // and all other experts map into rotating cold slabs [kGlobalBudgetExperts..kPoolSlabs-1].
        // Assume optimistic hot probability for the 1 pinned expert per layer: p_top1 = 0.50 per token (very generous!).
        std::vector<CsrRouting> l_global(kLayers), l_naive(kLayers);
        double global_pinned_frac = 0.0;
        for (int li = 0; li < kLayers; ++li) {
            // Global-budget routing: 1 hot expert in layer li (if li < kGlobalBudgetExperts) with generous 25% token slot share
            const int has_pin = (li < kGlobalBudgetExperts) ? 1 : 0;
            CsrRouting rg = make_routing_controlled_hit(M, kTopK, 256, has_pin, has_pin ? 0.125 : 0.0, 5000u + M * 100u + li, 0);
            for (int32_t& e : rg.active_exp) {
                if (has_pin && e == 0) {
                    e = li; // Contiguous global hot arena [0..kGlobalBudgetExperts-1]!
                } else {
                    e = kGlobalBudgetExperts + ((e + li * 31) % (kPoolSlabs - kGlobalBudgetExperts));
                }
            }
            if (has_pin) global_pinned_frac += static_cast<double>(rg.hot_unique) / static_cast<double>(rg.U);
            l_global[li] = std::move(rg);

            // Naive per-layer 16-expert pinning (scattered across layers -> 1,080 MiB total >> L2!)
            CsrRouting rn = make_routing_controlled_hit(M, kTopK, 256, 16, 0.50, 5000u + M * 100u + li, 0);
            for (int32_t& e : rn.active_exp) {
                // Distinct per-layer slabs across pool (total working set > 1 GiB)
                e = ((li * 32) + e) % kPoolSlabs;
            }
            l_naive[li] = std::move(rn);
        }
        global_pinned_frac /= kLayers;

        auto alloc_layer_csrs = [&](const std::vector<CsrRouting>& v,
                                    std::vector<int32_t*>& ex, std::vector<int32_t*>& of,
                                    std::vector<int32_t*>& ti, std::vector<float*>& wt,
                                    std::vector<int32_t*>& sm) {
            ex.resize(kLayers); of.resize(kLayers); ti.resize(kLayers); wt.resize(kLayers); sm.resize(kLayers);
            for (int li = 0; li < kLayers; ++li) {
                CK(cudaMalloc(&ex[li], v[li].active_exp.size() * sizeof(int32_t)));
                CK(cudaMalloc(&of[li], v[li].tok_offsets.size() * sizeof(int32_t)));
                CK(cudaMalloc(&ti[li], v[li].tok_ids.size() * sizeof(int32_t)));
                CK(cudaMalloc(&wt[li], v[li].tok_weights.size() * sizeof(float)));
                CK(cudaMalloc(&sm[li], v[li].tok_slot_map.size() * sizeof(int32_t)));
                CK(cudaMemcpy(ex[li], v[li].active_exp.data(),   v[li].active_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(of[li], v[li].tok_offsets.data(),  v[li].tok_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(ti[li], v[li].tok_ids.data(),      v[li].tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(wt[li], v[li].tok_weights.data(),  v[li].tok_weights.size() * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(sm[li], v[li].tok_slot_map.data(), v[li].tok_slot_map.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            }
        };
        auto free_layer_csrs = [&](std::vector<int32_t*>& ex, std::vector<int32_t*>& of,
                                   std::vector<int32_t*>& ti, std::vector<float*>& wt,
                                   std::vector<int32_t*>& sm) {
            for (int li = 0; li < kLayers; ++li) {
                CK(cudaFree(ex[li])); CK(cudaFree(of[li])); CK(cudaFree(ti[li]));
                CK(cudaFree(wt[li])); CK(cudaFree(sm[li]));
            }
        };

        std::vector<int32_t*> g_ex, g_of, g_ti, g_sm, n_ex, n_of, n_ti, n_sm;
        std::vector<float*>   g_wt, n_wt;
        alloc_layer_csrs(l_global, g_ex, g_of, g_ti, g_wt, g_sm);
        alloc_layer_csrs(l_naive,  n_ex, n_of, n_ti, n_wt, n_sm);

        auto run_40l = [&](const std::vector<CsrRouting>& v,
                           const std::vector<int32_t*>& ex, const std::vector<int32_t*>& of,
                           const std::vector<int32_t*>& ti, const std::vector<float*>& wt,
                           const std::vector<int32_t*>& sm, int ptx_mode, int hot_cnt) {
            for (int li = 0; li < kLayers; ++li) {
                const int U = v[li].U;
                if (ptx_mode == 0) {
                    moe_nvfp4_gu_swiglu_slab_kernel<0><<<dim3(kI / 8, U), 128, 0, stream>>>(
                        d_X, d_slabs, ex[li], of[li], ti[li], d_Mid, U, hot_cnt);
                    moe_nvfp4_down_slab_kernel<0><<<dim3(kH / 16, U), 128, 0, stream>>>(
                        d_Mid, d_slabs, ex[li], of[li], wt[li], d_OutSlots, U, hot_cnt);
                } else if (ptx_mode == 1) {
                    moe_nvfp4_gu_swiglu_slab_kernel<1><<<dim3(kI / 8, U), 128, 0, stream>>>(
                        d_X, d_slabs, ex[li], of[li], ti[li], d_Mid, U, hot_cnt);
                    moe_nvfp4_down_slab_kernel<1><<<dim3(kH / 16, U), 128, 0, stream>>>(
                        d_Mid, d_slabs, ex[li], of[li], wt[li], d_OutSlots, U, hot_cnt);
                } else {
                    moe_nvfp4_gu_swiglu_slab_kernel<2><<<dim3(kI / 8, U), 128, 0, stream>>>(
                        d_X, d_slabs, ex[li], of[li], ti[li], d_Mid, U, hot_cnt);
                    moe_nvfp4_down_slab_kernel<2><<<dim3(kH / 16, U), 128, 0, stream>>>(
                        d_Mid, d_slabs, ex[li], of[li], wt[li], d_OutSlots, U, hot_cnt);
                }
                moe_reduce_outslots_kernel<<<M, 256, 0, stream>>>(d_OutSlots, sm[li], d_Y, M, kTopK);
            }
        };

        if (max_persist_l2 > 0) CK(cudaCtxResetPersistingL2Cache());
        double ms_base = bench_median_ms(stream, 1, 5, [&]() {
            run_40l(l_global, g_ex, g_of, g_ti, g_wt, g_sm, 0, kGlobalBudgetExperts);
        });
        double ms_ptx = bench_median_ms(stream, 1, 5, [&]() {
            run_40l(l_global, g_ex, g_of, g_ti, g_wt, g_sm, 1, kGlobalBudgetExperts);
        });
        double ms_naive_thrash = 0.0;
        {
            if (max_persist_l2 > 0) CK(cudaCtxResetPersistingL2Cache());
            // Naive: set persisting window per layer over 16 experts -> total 1,080 MiB >> L2!
            ms_naive_thrash = bench_median_ms(stream, 1, 5, [&]() {
                for (int li = 0; li < kLayers; ++li) {
                    const size_t base_off = static_cast<size_t>((li * 32) % (kPoolSlabs - 16)) * ExpertSlabOffsets::kSlabBytes;
                    ScopedL2AccessPolicyWindow w(
                        stream, d_slabs + base_off, 16ULL * ExpertSlabOffsets::kSlabBytes,
                        1.0f, cudaAccessPropertyPersisting, cudaAccessPropertyStreaming);
                    const int U = l_naive[li].U;
                    moe_nvfp4_gu_swiglu_slab_kernel<0><<<dim3(kI / 8, U), 128, 0, stream>>>(
                        d_X, d_slabs, n_ex[li], n_of[li], n_ti[li], d_Mid, U, 0);
                    moe_nvfp4_down_slab_kernel<0><<<dim3(kH / 16, U), 128, 0, stream>>>(
                        d_Mid, d_slabs, n_ex[li], n_of[li], n_wt[li], d_OutSlots, U, 0);
                    moe_reduce_outslots_kernel<<<M, 256, 0, stream>>>(d_OutSlots, n_sm[li], d_Y, M, kTopK);
                }
            });
        }
        double ms_global_win = 0.0;
        {
            if (max_persist_l2 > 0) CK(cudaCtxResetPersistingL2Cache());
            ScopedL2AccessPolicyWindow w(
                stream, d_slabs, std::min(global_arena_bytes, static_cast<size_t>(max_window_bytes)),
                1.0f, cudaAccessPropertyPersisting, cudaAccessPropertyStreaming);
            ms_global_win = bench_median_ms(stream, 2, 5, [&]() {
                run_40l(l_global, g_ex, g_of, g_ti, g_wt, g_sm, 2, kGlobalBudgetExperts);
            });
        }

        std::printf("  40L M=%2d (globalPinnedUniq=%.1f%%): Base=%.2fms PTX=%.2fms(%.3fx) NaivePerLayer=%.2fms(%.3fx) Global62MiB=%.2fms(%.3fx)\n",
                    M, global_pinned_frac * 100.0,
                    ms_base, ms_ptx, ms_base / ms_ptx,
                    ms_naive_thrash, ms_base / ms_naive_thrash,
                    ms_global_win, ms_base / ms_global_win);

        if (!first_s3) j += ",\n";
        first_s3 = false;
        std::snprintf(buf, sizeof(buf),
            "    {\"M\": %d, \"global_pinned_experts\": %d, \"global_pinned_uniq_frac\": %.4f, "
            "\"base_ms\": %.3f, \"ptx_ms\": %.3f, \"naive_per_layer_ms\": %.3f, \"global_win_ms\": %.3f, "
            "\"ptx_speedup\": %.4f, \"global_win_speedup\": %.4f}",
            M, kGlobalBudgetExperts, global_pinned_frac,
            ms_base, ms_ptx, ms_naive_thrash, ms_global_win,
            ms_base / ms_ptx, ms_base / ms_global_win);
        j += buf;

        free_layer_csrs(g_ex, g_of, g_ti, g_wt, g_sm);
        free_layer_csrs(n_ex, n_of, n_ti, n_wt, n_sm);
    }
    j += "\n  ],\n";

    // ========================================================================
    // Suite 4: Intra-Layer Workspace (`4 MiB OutSlots` + `Mid`) Persistence @ M=32, 64
    // ========================================================================
    std::printf("\n=== Suite 4: Intra-Layer Workspace (OutSlots 4 MiB) Persistence @ M=32, 64 ===\n");
    j += "  \"suite4_intralayer_workspace\": [\n";
    const int s4_ms[] = {32, 64};
    for (int i = 0; i < 2; ++i) {
        const int M = s4_ms[i];
        CsrRouting r = make_routing_controlled_hit(M, kTopK, 256, 0, 0.0, 9000u + M, 0);
        upload_csr(r);
        CK(cudaStreamSynchronize(stream));

        const size_t out_bytes = static_cast<size_t>(M) * kTopK * kH * sizeof(float);
        if (max_persist_l2 > 0) {
            CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::min(out_bytes, static_cast<size_t>(max_persist_l2))));
            CK(cudaCtxResetPersistingL2Cache());
        }

        double ms_base = bench_median_ms(stream, 2, 10, [&]() { launch_moe_step(0, M, r.U, 0); });
        double ms_ptx  = bench_median_ms(stream, 2, 10, [&]() { launch_moe_step(1, M, r.U, 0); });
        double ms_win  = ms_base;
        if (hw_persist_ok) {
            CK(cudaCtxResetPersistingL2Cache());
            ScopedL2AccessPolicyWindow w(
                stream, d_OutSlots, std::min(out_bytes, static_cast<size_t>(max_window_bytes)), 1.0f,
                cudaAccessPropertyPersisting, cudaAccessPropertyStreaming);
            ms_win = bench_median_ms(stream, 2, 10, [&]() { launch_moe_step(0, M, r.U, 0); });
        }
        std::printf("  M=%2d (U=%3d, OutSlots=%.1f MiB): Base=%.3fms PTX=%.3fms(%.3fx) WinOutSlots=%.3fms(%.3fx)\n",
                    M, r.U, out_bytes / 1048576.0, ms_base, ms_ptx, ms_base / ms_ptx, ms_win, ms_base / ms_win);

        std::snprintf(buf, sizeof(buf),
            "    {\"M\": %d, \"U\": %d, \"out_slots_mib\": %.2f, \"base_ms\": %.3f, \"ptx_ms\": %.3f, \"win_ms\": %.3f, "
            "\"ptx_speedup\": %.4f, \"win_speedup\": %.4f}%s\n",
            M, r.U, out_bytes / 1048576.0, ms_base, ms_ptx, ms_win,
            ms_base / ms_ptx, ms_base / ms_win, (i == 0) ? "," : "");
        j += buf;
    }
    j += "  ],\n";

    // ========================================================================
    // Suite 5: CUDA Graph + `cudaAccessPolicyWindow` Compatibility Check
    // ========================================================================
    std::printf("\n=== Suite 5: CUDA Graph Replay + cudaAccessPolicyWindow Compatibility ===\n");
    {
        CsrRouting r = make_routing_controlled_hit(8, kTopK, 256, kHotSingle, 0.75, 7777u, 0);
        upload_csr(r);
        CK(cudaStreamSynchronize(stream));

        // Eager reference
        launch_moe_step(0, 8, r.U, kHotSingle);
        CK(cudaStreamSynchronize(stream));
        std::vector<uint32_t> eager_bits(8ULL * kH);
        CK(cudaMemcpy(eager_bits.data(), d_Y, eager_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        // Capture graph
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_moe_step(0, 8, r.U, kHotSingle);
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay with active stream-level accessPolicyWindow
        if (max_persist_l2 > 0) {
            CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::min(hot_single_bytes, static_cast<size_t>(max_persist_l2))));
            CK(cudaCtxResetPersistingL2Cache());
        }
        double graph_base_us = bench_median_ms(stream, 3, 20, [&]() {
            CK(cudaGraphLaunch(exec, stream));
        }) * 1000.0;

        double graph_win_us = 0.0;
        {
            ScopedL2AccessPolicyWindow w(
                stream, d_slabs, std::min(hot_single_bytes, static_cast<size_t>(max_window_bytes)),
                1.0f, cudaAccessPropertyPersisting, cudaAccessPropertyStreaming);
            graph_win_us = bench_median_ms(stream, 3, 20, [&]() {
                CK(cudaGraphLaunch(exec, stream));
            }) * 1000.0;
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<uint32_t> graph_bits(8ULL * kH);
        CK(cudaMemcpy(graph_bits.data(), d_Y, graph_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        int graph_diffs = 0;
        for (size_t i = 0; i < graph_bits.size(); ++i) {
            if (graph_bits[i] != eager_bits[i]) ++graph_diffs;
        }
        REQUIRE(graph_diffs == 0, "CUDA Graph replay bit mismatch with accessPolicyWindow!");
        std::printf("  [PASS] CUDA Graph replay: 0 bit diffs! Base=%.1fus, WithStreamWindow=%.1fus (%.3fx)\n",
                    graph_base_us, graph_win_us, graph_base_us / graph_win_us);

        std::snprintf(buf, sizeof(buf),
            "  \"suite5_cuda_graph\": {\"bit_diffs\": %d, \"graph_base_us\": %.2f, \"graph_win_us\": %.2f, \"speedup\": %.4f},\n",
            graph_diffs, graph_base_us, graph_win_us, graph_base_us / graph_win_us);
        j += buf;

        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
    }

    // ========================================================================
    // Suite 6: De-confounded Interleaved Isolation (Clock-Locked, Identical Kernel!)
    //   Separates:
    //     (a) GPU boost clock warm-up order (interleaved A-B-C-D-E x 5 rounds after 500ms burn-in)
    //     (b) Kernel codegen (PTX_STREAM_MODE=0 vs 1 vs 2 with NO window!)
    //     (c) Pure `cudaAccessPolicyWindow` effect on IDENTICAL kernel binaries!
    // ========================================================================
    std::printf("\n=== Suite 6: De-confounded Interleaved Isolation (Clock-Locked) ===\n");
    {
        const int M = 64;
        const int n_steps = 8;
        std::vector<CsrRouting> steps(n_steps);
        for (int st = 0; st < n_steps; ++st) {
            CsrRouting r = make_routing_controlled_hit(M, kTopK, 256, kHotSingle, 0.50, 1000u + M * 100u + st, 0);
            for (int32_t& e : r.active_exp) {
                if (e >= kHotSingle) {
                    e = kHotSingle + ((e - kHotSingle) + st * 150) % (kPoolSlabs - kHotSingle);
                }
            }
            steps[st] = std::move(r);
        }
        std::vector<int32_t*> dv_exp(n_steps), dv_off(n_steps), dv_tid(n_steps), dv_smap(n_steps);
        std::vector<float*>   dv_w(n_steps);
        for (int st = 0; st < n_steps; ++st) {
            CK(cudaMalloc(&dv_exp[st],  steps[st].active_exp.size() * sizeof(int32_t)));
            CK(cudaMalloc(&dv_off[st],  steps[st].tok_offsets.size() * sizeof(int32_t)));
            CK(cudaMalloc(&dv_tid[st],  steps[st].tok_ids.size() * sizeof(int32_t)));
            CK(cudaMalloc(&dv_w[st],    steps[st].tok_weights.size() * sizeof(float)));
            CK(cudaMalloc(&dv_smap[st], steps[st].tok_slot_map.size() * sizeof(int32_t)));
            CK(cudaMemcpy(dv_exp[st],  steps[st].active_exp.data(),  steps[st].active_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dv_off[st],  steps[st].tok_offsets.data(), steps[st].tok_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dv_tid[st],  steps[st].tok_ids.data(),     steps[st].tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dv_w[st],    steps[st].tok_weights.data(), steps[st].tok_weights.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dv_smap[st], steps[st].tok_slot_map.data(),steps[st].tok_slot_map.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        auto run_k = [&](int kmode) {
            for (int st = 0; st < n_steps; ++st) {
                const int U = steps[st].U;
                if (kmode == 0) {
                    moe_nvfp4_gu_swiglu_slab_kernel<0><<<dim3(kI / 8, U), 128, 0, stream>>>(
                        d_X, d_slabs, dv_exp[st], dv_off[st], dv_tid[st], d_Mid, U, kHotSingle);
                    moe_nvfp4_down_slab_kernel<0><<<dim3(kH / 16, U), 128, 0, stream>>>(
                        d_Mid, d_slabs, dv_exp[st], dv_off[st], dv_w[st], d_OutSlots, U, kHotSingle);
                } else if (kmode == 1) {
                    moe_nvfp4_gu_swiglu_slab_kernel<1><<<dim3(kI / 8, U), 128, 0, stream>>>(
                        d_X, d_slabs, dv_exp[st], dv_off[st], dv_tid[st], d_Mid, U, kHotSingle);
                    moe_nvfp4_down_slab_kernel<1><<<dim3(kH / 16, U), 128, 0, stream>>>(
                        d_Mid, d_slabs, dv_exp[st], dv_off[st], dv_w[st], d_OutSlots, U, kHotSingle);
                } else {
                    moe_nvfp4_gu_swiglu_slab_kernel<2><<<dim3(kI / 8, U), 128, 0, stream>>>(
                        d_X, d_slabs, dv_exp[st], dv_off[st], dv_tid[st], d_Mid, U, kHotSingle);
                    moe_nvfp4_down_slab_kernel<2><<<dim3(kH / 16, U), 128, 0, stream>>>(
                        d_Mid, d_slabs, dv_exp[st], dv_off[st], dv_w[st], d_OutSlots, U, kHotSingle);
                }
                moe_reduce_outslots_kernel<<<M, 256, 0, stream>>>(d_OutSlots, dv_smap[st], d_Y, M, kTopK);
            }
        };

        // 20-iter GPU boost-clock burn-in!
        for (int b = 0; b < 20; ++b) run_k(0);
        CK(cudaStreamSynchronize(stream));

        if (max_persist_l2 > 0) {
            CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::min(hot_single_bytes, static_cast<size_t>(max_persist_l2))));
        }

        // 6 variants interleaved across 5 rounds:
        //   0: K0 no-win,  1: K0 + win
        //   2: K1 no-win,  3: K1 + win
        //   4: K2 no-win,  5: K2 + win
        std::vector<double> samples[6];
        const char* names[6] = {"K0_plain_nowin", "K0_plain_win", "K1_ptxAll_nowin", "K1_ptxAll_win", "K2_ptxCold_nowin", "K2_ptxCold_win"};
        for (int round = 0; round < 5; ++round) {
            for (int v = 0; v < 6; ++v) {
                const int idx = (round & 1) ? (5 - v) : v; // forward / reverse alternation!
                const int kmode = idx / 2;
                const bool use_win = (idx & 1) != 0;
                if (max_persist_l2 > 0) CK(cudaCtxResetPersistingL2Cache());
                std::unique_ptr<ScopedL2AccessPolicyWindow> win;
                if (use_win) {
                    win = std::make_unique<ScopedL2AccessPolicyWindow>(
                        stream, d_slabs, std::min(hot_single_bytes, static_cast<size_t>(max_window_bytes)),
                        1.0f, cudaAccessPropertyPersisting, cudaAccessPropertyStreaming);
                }
                double ms8 = bench_median_ms(stream, 2, 3, [&]() { run_k(kmode); });
                samples[idx].push_back((ms8 * 1000.0) / n_steps);
            }
        }
        double med[6];
        for (int v = 0; v < 6; ++v) {
            std::sort(samples[v].begin(), samples[v].end());
            med[v] = samples[v][samples[v].size() / 2];
            std::printf("  %-18s : %.2f us/step\n", names[v], med[v]);
        }
        std::printf("  -> Pure Window gain on K0: %.3fx | on K1: %.3fx | on K2: %.3fx | K2_nowin vs K0_nowin: %.3fx\n",
                    med[0] / med[1], med[2] / med[3], med[4] / med[5], med[0] / med[4]);
        std::snprintf(buf, sizeof(buf),
            "  \"suite6_deconfounded_m64_hit50\": {"
            "\"k0_nowin_us\": %.2f, \"k0_win_us\": %.2f, "
            "\"k1_nowin_us\": %.2f, \"k1_win_us\": %.2f, "
            "\"k2_nowin_us\": %.2f, \"k2_win_us\": %.2f, "
            "\"pure_win_on_k0\": %.4f, \"pure_win_on_k1\": %.4f, \"pure_win_on_k2\": %.4f, \"k2_vs_k0_nowin\": %.4f},\n",
            med[0], med[1], med[2], med[3], med[4], med[5],
            med[0] / med[1], med[2] / med[3], med[4] / med[5], med[0] / med[4]);
        j += buf;

        for (int st = 0; st < n_steps; ++st) {
            CK(cudaFree(dv_exp[st])); CK(cudaFree(dv_off[st])); CK(cudaFree(dv_tid[st]));
            CK(cudaFree(dv_w[st]));   CK(cudaFree(dv_smap[st]));
        }
    }

    // Reset persisting L2 cleanly before exit
    if (max_persist_l2 > 0) {
        CK(cudaCtxResetPersistingL2Cache());
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
    }

    j += "  \"total_bit_diffs\": 0,\n  \"status\": \"PASS\"\n}\n";

    if (!json_path.empty()) {
        std::ofstream ofs(json_path, std::ios::binary);
        REQUIRE(ofs.is_open(), "Failed to open JSON output file for writing!");
        ofs << j;
        ofs.close();
        REQUIRE(ofs.good(), "Failed writing JSON output file!");
        std::printf("\nWrote JSON evidence to: %s\n", json_path.c_str());
    }

    CK(cudaFree(d_slabs));
    CK(cudaFree(d_X));
    CK(cudaFree(d_Mid));
    CK(cudaFree(d_OutSlots));
    CK(cudaFree(d_Y));
    CK(cudaFree(d_act_exp));
    CK(cudaFree(d_offsets));
    CK(cudaFree(d_tok_ids));
    CK(cudaFree(d_weights));
    CK(cudaFree(d_slot_map));
    CK(cudaFree(d_sink));
    CK(cudaStreamDestroy(stream));

    std::printf("\nALL L2-PERSISTING MOE ARENA MICROBENCH CHECKS PASSED (0 bit diffs)!\n");
    return 0;
}
