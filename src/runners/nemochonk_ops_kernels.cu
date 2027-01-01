// NemoChonk-Nano-95B-A7B Ops + Local Sampler/While/DSA/GDP/Pad/Unpad Kernel TU (`sm_120a`, `-rdc=false`)
// Disjoint from `nemochonk_gemm_kernels.cu` — includes ONLY `nemochonk_launchers.hpp` +
// `nemochonk_ops.cuh` (ZERO `exl3_mul1_gemm.cuh`, ZERO `dflash2_drafter.cuh`, ZERO `nvfp4_dense_gemm.cuh`).

#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif

#include "nemochonk_launchers.hpp"

#include "optc/container.hpp"
#include "optc/nemochonk_fast_loader.hpp"
#include "optc/tier_c_codesign.hpp"

#include "nemochonk_ops.cuh"
#include "vocab_block_v1.cuh"
#include "cold_kv_deepselect.cuh"
#include "gpu_top_logprobs.cuh"
#include "token_mask.cuh"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>
#ifdef _WIN32
#include <winioctl.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace optc::nemo_launch {

// ============================================================================
// Compile-time ABI verification against nemochonk_ops.cuh definitions
// ============================================================================
static_assert(kKvPageSize          == kernels::nemochonk::kKvPageSize,          "kKvPageSize mismatch");
static_assert(kNopeMqaDecodeSplits == kernels::nemochonk::kNopeMqaDecodeSplits, "kNopeMqaDecodeSplits mismatch");
static_assert(kTreeDFlashMaxNodes  == kernels::nemochonk::kTreeDFlashMaxNodes,  "kTreeDFlashMaxNodes mismatch");

static_assert(static_cast<int>(RouterMode::DS3_SIGMOID_SCORE_BIAS) ==
              static_cast<int>(kernels::nemochonk::RouterMode::DS3_SIGMOID_SCORE_BIAS));
static_assert(static_cast<int>(RouterMode::SOFTMAX_TOPK) ==
              static_cast<int>(kernels::nemochonk::RouterMode::SOFTMAX_TOPK));

// B8-0 ABI parity: verify MoeRouterPrunePod & Exl3StickyRouterAccumPod match tier_c_codesign.hpp
static_assert(sizeof(MoeRouterPrunePod) == sizeof(optc::tier_c::MoeRouterPruneConfig),
              "nemo_launch::MoeRouterPrunePod size mismatch vs tier_c::MoeRouterPruneConfig");
static_assert(offsetof(MoeRouterPrunePod, topp)      == offsetof(optc::tier_c::MoeRouterPruneConfig, topp));
static_assert(offsetof(MoeRouterPrunePod, min_rel_w) == offsetof(optc::tier_c::MoeRouterPruneConfig, min_rel_w));
static_assert(offsetof(MoeRouterPrunePod, min_k)     == offsetof(optc::tier_c::MoeRouterPruneConfig, min_k));
static_assert(offsetof(MoeRouterPrunePod, min_t)     == offsetof(optc::tier_c::MoeRouterPruneConfig, min_t));

static_assert(sizeof(kernels::nemochonk::MoeRouterPrunePod) == sizeof(optc::tier_c::MoeRouterPruneConfig),
              "kernels::nemochonk::MoeRouterPrunePod size mismatch vs tier_c::MoeRouterPruneConfig");
static_assert(offsetof(kernels::nemochonk::MoeRouterPrunePod, topp)      == offsetof(optc::tier_c::MoeRouterPruneConfig, topp));
static_assert(offsetof(kernels::nemochonk::MoeRouterPrunePod, min_rel_w) == offsetof(optc::tier_c::MoeRouterPruneConfig, min_rel_w));
static_assert(offsetof(kernels::nemochonk::MoeRouterPrunePod, min_k)     == offsetof(optc::tier_c::MoeRouterPruneConfig, min_k));
static_assert(offsetof(kernels::nemochonk::MoeRouterPrunePod, min_t)     == offsetof(optc::tier_c::MoeRouterPruneConfig, min_t));

static_assert(sizeof(Exl3StickyRouterAccumPod) == sizeof(optc::tier_c::StickyRouterAccum),
              "nemo_launch::Exl3StickyRouterAccumPod size mismatch vs tier_c::StickyRouterAccum");
static_assert(offsetof(Exl3StickyRouterAccumPod, sample_count)       == offsetof(optc::tier_c::StickyRouterAccum, sample_count));
static_assert(offsetof(Exl3StickyRouterAccumPod, sum_tokens)         == offsetof(optc::tier_c::StickyRouterAccum, sum_tokens));
static_assert(offsetof(Exl3StickyRouterAccumPod, sum_unique_experts) == offsetof(optc::tier_c::StickyRouterAccum, sum_unique_experts));
static_assert(offsetof(Exl3StickyRouterAccumPod, sum_active_slots)   == offsetof(optc::tier_c::StickyRouterAccum, sum_active_slots));
static_assert(offsetof(Exl3StickyRouterAccumPod, sum_nominal_slots)  == offsetof(optc::tier_c::StickyRouterAccum, sum_nominal_slots));
static_assert(offsetof(Exl3StickyRouterAccumPod, sum_jaccard)        == offsetof(optc::tier_c::StickyRouterAccum, sum_jaccard));
static_assert(offsetof(Exl3StickyRouterAccumPod, sum_hbm_ratio)      == offsetof(optc::tier_c::StickyRouterAccum, sum_hbm_ratio));

static_assert(sizeof(kernels::nemochonk::Exl3StickyRouterAccum) == sizeof(optc::tier_c::StickyRouterAccum),
              "kernels::nemochonk::Exl3StickyRouterAccum size mismatch vs tier_c::StickyRouterAccum");
static_assert(offsetof(kernels::nemochonk::Exl3StickyRouterAccum, sample_count)       == offsetof(optc::tier_c::StickyRouterAccum, sample_count));
static_assert(offsetof(kernels::nemochonk::Exl3StickyRouterAccum, sum_tokens)         == offsetof(optc::tier_c::StickyRouterAccum, sum_tokens));
static_assert(offsetof(kernels::nemochonk::Exl3StickyRouterAccum, sum_unique_experts) == offsetof(optc::tier_c::StickyRouterAccum, sum_unique_experts));
static_assert(offsetof(kernels::nemochonk::Exl3StickyRouterAccum, sum_active_slots)   == offsetof(optc::tier_c::StickyRouterAccum, sum_active_slots));
static_assert(offsetof(kernels::nemochonk::Exl3StickyRouterAccum, sum_nominal_slots)  == offsetof(optc::tier_c::StickyRouterAccum, sum_nominal_slots));
static_assert(offsetof(kernels::nemochonk::Exl3StickyRouterAccum, sum_jaccard)        == offsetof(optc::tier_c::StickyRouterAccum, sum_jaccard));
static_assert(offsetof(kernels::nemochonk::Exl3StickyRouterAccum, sum_hbm_ratio)      == offsetof(optc::tier_c::StickyRouterAccum, sum_hbm_ratio));

using KernelGdpCommitCache = kernels::nemochonk::GdpTreeCommitCache<float, __nv_bfloat16>;
static_assert(sizeof(GdpTreeCommitCache)  == sizeof(KernelGdpCommitCache),  "GdpTreeCommitCache size mismatch");
static_assert(alignof(GdpTreeCommitCache) == alignof(KernelGdpCommitCache), "GdpTreeCommitCache align mismatch");
static_assert(offsetof(GdpTreeCommitCache, k_norm_all)        == offsetof(KernelGdpCommitCache, k_norm_all));
static_assert(offsetof(GdpTreeCommitCache, v_tilde_all)       == offsetof(KernelGdpCommitCache, v_tilde_all));
static_assert(offsetof(GdpTreeCommitCache, beta_decay_all)    == offsetof(KernelGdpCommitCache, beta_decay_all));
static_assert(offsetof(GdpTreeCommitCache, conv_in_all)       == offsetof(KernelGdpCommitCache, conv_in_all));
static_assert(offsetof(GdpTreeCommitCache, k_layer_stride)    == offsetof(KernelGdpCommitCache, k_layer_stride));
static_assert(offsetof(GdpTreeCommitCache, v_layer_stride)    == offsetof(KernelGdpCommitCache, v_layer_stride));
static_assert(offsetof(GdpTreeCommitCache, bd_layer_stride)   == offsetof(KernelGdpCommitCache, bd_layer_stride));
static_assert(offsetof(GdpTreeCommitCache, conv_layer_stride) == offsetof(KernelGdpCommitCache, conv_layer_stride));
static_assert(offsetof(GdpTreeCommitCache, n_layers)          == offsetof(KernelGdpCommitCache, n_layers));
static_assert(offsetof(GdpTreeCommitCache, T_cap)             == offsetof(KernelGdpCommitCache, T_cap));
static_assert(offsetof(GdpTreeCommitCache, H)                 == offsetof(KernelGdpCommitCache, H));
static_assert(offsetof(GdpTreeCommitCache, d_tot)             == offsetof(KernelGdpCommitCache, d_tot));

namespace {

inline KernelGdpCommitCache to_kernel_commit_cache(const GdpTreeCommitCache& c) noexcept {
    KernelGdpCommitCache out{};
    std::memcpy(&out, &c, sizeof(out));
    return out;
}

inline GdpTreeCommitCache from_kernel_commit_cache(const KernelGdpCommitCache& c) noexcept {
    GdpTreeCommitCache out{};
    std::memcpy(&out, &c, sizeof(out));
    return out;
}

inline kernels::nemochonk::RouterMode to_router_mode(RouterMode m) noexcept {
    return static_cast<kernels::nemochonk::RouterMode>(static_cast<int>(m));
}

// ============================================================================
// Local static __global__ Sampler, CUDA-Graph Control, GDP Rollback, DSA & Pad Kernels
// (Preserved verbatim from monolithic nemochonk_runner.cu: 0B spills, 0B stack/lmem)
// ============================================================================
__device__ __forceinline__ void store_release_sys_s32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile int32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ int32_t load_acquire_sys_s32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t v = 0;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    int32_t v = *reinterpret_cast<const volatile int32_t*>(ptr);
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ float philox4x32_10_u01(uint64_t seed, uint32_t pos, uint32_t salt) {
    uint32_t c0 = pos;
    uint32_t c1 = salt;
    uint32_t c2 = 0x9E3779B9u;
    uint32_t c3 = 0xBB67AE85u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    const float u = static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

__device__ __forceinline__ float penalized_logit(
    float v, int32_t id,
    const int32_t* __restrict__ token_counts,
    int32_t use_pen, float pres_pen, float freq_pen
) {
    if (use_pen != 0 && token_counts != nullptr) {
        const int32_t c = token_counts[id];
        if (c > 0) {
            v -= pres_pen + freq_pen * static_cast<float>(c);
        }
    }
    return v;
}

__device__ __forceinline__ uint32_t samp_f32_to_sortable(float v) {
    v += 0.0f; // canonicalize -0.0f -> +0.0f so sortable key matches float == tie-breaking
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Warp-accelerated 256-element descending bitonic sort on shared arrays (key desc, idx asc tie-break).
// Only 9 __syncthreads() across the entire 256-element sort (0B spills, 0B stack)!
__device__ __forceinline__ void samp_bitonic_sort_256_desc(
    uint32_t* sh_k, float* sh_v, int32_t* sh_i, int tid
) {
    uint32_t my_k = sh_k[tid];
    float    my_v = sh_v[tid];
    int32_t  my_i = sh_i[tid];

    auto warp_bitonic = [&](int size, int start_step) {
        const bool dir_desc = ((tid & size) == 0);
        #pragma unroll
        for (int step = 16; step >= 1; step >>= 1) {
            if (step <= start_step) {
                const uint32_t pk = __shfl_xor_sync(0xffffffffu, my_k, step);
                const float    pv = __shfl_xor_sync(0xffffffffu, my_v, step);
                const int32_t  pi = __shfl_xor_sync(0xffffffffu, my_i, step);
                const int partner = tid ^ step;
                const bool keep_better = (tid < partner) ? dir_desc : !dir_desc;
                const bool my_better   = (my_k > pk) || (my_k == pk && my_i < pi);
                if (my_better != keep_better) {
                    my_k = pk;
                    my_v = pv;
                    my_i = pi;
                }
            }
        }
    };

    // Stages size = 2, 4, 8, 16, 32: pure warp shuffle (0 __syncthreads()!)
    warp_bitonic(2,  1);
    warp_bitonic(4,  2);
    warp_bitonic(8,  4);
    warp_bitonic(16, 8);
    warp_bitonic(32, 16);

    // Stages size = 64, 128, 256: SMEM for step >= 32, then warp shuffle for step <= 16
    #pragma unroll
    for (int stage = 0; stage < 3; ++stage) {
        const int size = 64 << stage;
        const bool dir_desc = ((tid & size) == 0);
        sh_k[tid] = my_k;
        sh_v[tid] = my_v;
        sh_i[tid] = my_i;
        __syncthreads();
        for (int step = size >> 1; step >= 32; step >>= 1) {
            const int partner = tid ^ step;
            if (partner > tid) {
                const uint32_t ka = sh_k[tid], kb = sh_k[partner];
                const int32_t  ia = sh_i[tid], ib = sh_i[partner];
                const bool a_gt_b = (ka > kb) || (ka == kb && ia < ib);
                if (dir_desc ? (!a_gt_b) : a_gt_b) {
                    const float va = sh_v[tid], vb = sh_v[partner];
                    sh_k[tid] = kb; sh_k[partner] = ka;
                    sh_v[tid] = vb; sh_v[partner] = va;
                    sh_i[tid] = ib; sh_i[partner] = ia;
                }
            }
            __syncthreads();
        }
        my_k = sh_k[tid];
        my_v = sh_v[tid];
        my_i = sh_i[tid];
        warp_bitonic(size, 16);
    }

    sh_k[tid] = my_k;
    sh_v[tid] = my_v;
    sh_i[tid] = my_i;
    __syncthreads();
}

// Find exact cutoff bin in reverse over 2048-bin SMEM histogram where count(bin > cut) < target <= count(bin >= cut).
__device__ __forceinline__ void samp_find_hist_cutoff(
    const uint32_t* sh_hist, uint32_t* sh_warp_sum,
    uint32_t& sh_cut_bin, uint32_t& sh_gt_cnt, uint32_t& sh_eq_cnt,
    int n_bins, int target, int tid
) {
    const int wp = tid >> 5;
    const int ln = tid & 31;
    const int bins_per_warp = n_bins >> 3; // 256 for 2048, 128 for 1024
    const int w_hi = n_bins - 1 - wp * bins_per_warp;
    const int w_lo = w_hi - bins_per_warp + 1;

    uint32_t s = 0u;
    for (int b = w_lo + ln; b <= w_hi; b += 32) s += sh_hist[b];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (ln == 0) sh_warp_sum[wp] = s;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int hit_w = 7;
        for (int w = 0; w < 8; ++w) {
            if (acc + sh_warp_sum[w] >= static_cast<uint32_t>(target)) {
                hit_w = w;
                break;
            }
            acc += sh_warp_sum[w];
        }
        const int hi = n_bins - 1 - hit_w * bins_per_warp;
        const int lo = hi - bins_per_warp + 1;
        uint32_t cut = static_cast<uint32_t>(lo);
        uint32_t eq  = 0u;
        for (int b = hi; b >= lo; --b) {
            const uint32_t c = sh_hist[b];
            if (acc + c >= static_cast<uint32_t>(target)) {
                cut = static_cast<uint32_t>(b);
                eq  = c;
                break;
            }
            acc += c;
        }
        sh_cut_bin = cut;
        sh_gt_cnt  = acc;
        sh_eq_cnt  = eq;
    }
    __syncthreads();
}

template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256, 4)
void nemo_argmax_stage1_kernel(
    const float* __restrict__ logits,     // [T, V]
    const int32_t* __restrict__ counts,   // optional [V]
    const SampleParamsDevice* __restrict__ d_sp,
    const int32_t* __restrict__ d_use_pen,
    float* __restrict__ blk_val,          // [T, 256]
    int32_t* __restrict__ blk_idx,        // [T, 256]
    int V,
    int T_cap = 0,
    const int32_t* d_active_T = nullptr
) {
    const int t = static_cast<int>(blockIdx.y);
    if constexpr (HAS_ACTIVE_T) {
        if (d_active_T != nullptr && t >= kernels::nemochonk::nemo_load_active_T(d_active_T, T_cap)) return;
    }
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int ln = tid & 31;

    const int32_t use_pen = (d_use_pen != nullptr) ? *d_use_pen : 0;
    const float pres_pen = (d_sp != nullptr) ? d_sp->presence_penalty : 0.0f;
    const float freq_pen = (d_sp != nullptr) ? d_sp->frequency_penalty : 0.0f;

    const float* row = logits + static_cast<size_t>(t) * V;
    float bv = -1e30f;
    int32_t bi = 0x7fffffff;

    const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    if (vec4_ok) {
        const int v4 = V >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        auto check_one = [&](float v, int32_t idx) {
            if (!isfinite(v)) v = -1e30f;
            else v = penalized_logit(v, idx, counts, use_pen, pres_pen, freq_pen);
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        };
        for (int i4 = b * 256 + tid; i4 < v4; i4 += kStage1Blocks * 256) {
            const float4 f = row4[i4];
            const int32_t base = i4 << 2;
            check_one(f.x, base + 0);
            check_one(f.y, base + 1);
            check_one(f.z, base + 2);
            check_one(f.w, base + 3);
        }
    } else {
        for (int i = b * 256 + tid; i < V; i += kStage1Blocks * 256) {
            float v = row[i];
            if (!isfinite(v)) v = -1e30f;
            else v = penalized_logit(v, i, counts, use_pen, pres_pen, freq_pen);
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (ln == 0) { sh_v[wp] = bv; sh_i[wp] = bi; }
    __syncthreads();

    if (tid < 32) {
        float vv = (tid < 8) ? sh_v[tid] : -1e30f;
        int32_t ii = (tid < 8) ? sh_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, vv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (tid == 0) {
            blk_val[static_cast<size_t>(t) * kStage1Blocks + b] = vv;
            blk_idx[static_cast<size_t>(t) * kStage1Blocks + b] = (ii == 0x7fffffff) ? 0 : ii;
        }
    }
}

template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256, 4)
void nemo_argmax_stage2_kernel(
    const float* __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    int32_t* __restrict__ out_tok,
    int32_t* __restrict__ out_tok_mapped,
    int T_cap = 0,
    const int32_t* d_active_T = nullptr
) {
    const int t = static_cast<int>(blockIdx.x);
    if constexpr (HAS_ACTIVE_T) {
        if (d_active_T != nullptr && t >= kernels::nemochonk::nemo_load_active_T(d_active_T, T_cap)) return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int ln = tid & 31;

    float bv = blk_val[static_cast<size_t>(t) * kStage1Blocks + tid];
    int32_t bi = blk_idx[static_cast<size_t>(t) * kStage1Blocks + tid];

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (ln == 0) { sh_v[wp] = bv; sh_i[wp] = bi; }
    __syncthreads();

    if (tid < 32) {
        float vv = (tid < 8) ? sh_v[tid] : -1e30f;
        int32_t ii = (tid < 8) ? sh_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, vv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (tid == 0) {
            const int32_t tok = (ii == 0x7fffffff) ? 0 : ii;
            if (out_tok != nullptr) out_tok[t] = tok;
            if (out_tok_mapped != nullptr) store_release_sys_s32(out_tok_mapped + t, tok);
        }
    }
}

// Wave N5 Vectorized `float4` + 11-bit SMEM Radix + 256-Elem Warp-Bitonic Top-K Sampler (0B spills, 0B stack!)
// Replaces 128-barrier K=64 scalar loop (~121 us @ B=8) with ~12-16 us exact 1-pass float4 scan!
template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256, 2)
void nemo_sample_topk_stage1_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ counts,
    const SampleParamsDevice* __restrict__ d_sp,
    const int32_t* __restrict__ d_use_pen,
    float* __restrict__ blk_val,          // [T, kTopkStage1Blocks, kMaxTopK]
    int32_t* __restrict__ blk_idx,        // [T, kTopkStage1Blocks, kMaxTopK]
    int V,
    int T_cap = 0,
    const int32_t* d_active_T = nullptr
) {
    const int t = static_cast<int>(blockIdx.y);
    if constexpr (HAS_ACTIVE_T) {
        if (d_active_T != nullptr && t >= kernels::nemochonk::nemo_load_active_T(d_active_T, T_cap)) return;
    }
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int ln = tid & 31;

    const SampleParamsDevice sp = *d_sp;
    const int K = (sp.temperature <= 0.0f) ? 1 : max(1, min(sp.top_k, kMaxTopK));
    const int32_t use_pen = (d_use_pen != nullptr) ? *d_use_pen : 0;

    const float* row = logits + static_cast<size_t>(t) * V;
    const size_t out_base = (static_cast<size_t>(t) * kTopkStage1Blocks + b) * kMaxTopK;

    // Partition [0, V) into kTopkStage1Blocks (64) contiguous 4-aligned slices (~4,096 elems @ V=262,144)
    const int chunk = (((V + kTopkStage1Blocks - 1) / kTopkStage1Blocks) + 3) & ~3;
    const int s_beg = b * chunk;
    const int s_end = min(V, s_beg + chunk);
    const int s_len = max(0, s_end - s_beg);

    if (s_len == 0) {
        if (tid < K) {
            blk_val[out_base + tid] = -1e30f;
            blk_idx[out_base + tid] = 0x7fffffff;
        }
        return;
    }

    __shared__ uint32_t sh_hist[2048];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ int32_t  sh_cand_cnt;
    __shared__ uint32_t sh_cut_bin;
    __shared__ uint32_t sh_gt_cnt;
    __shared__ uint32_t sh_eq_cnt;

    auto clean_val = [&](float v, int32_t idx) -> float {
        if (!isfinite(v)) return -1e30f;
        v = penalized_logit(v, idx, counts, use_pen, sp.presence_penalty, sp.frequency_penalty);
        return (v < -1e30f) ? -1e30f : v;
    };

    const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int  eff_k   = min(K, s_len);

    // Fast path for V <= 262,144 (chunk <= 4096): load all <= 4 float4s per thread into registers ONCE!
    if (chunk <= 4096) {
        float4 fv0 = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        float4 fv1 = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        float4 fv2 = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        float4 fv3 = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        const int32_t i0 = s_beg + (tid << 2);
        const int32_t i1 = i0 + 1024;
        const int32_t i2 = i0 + 2048;
        const int32_t i3 = i0 + 3072;

        auto load4 = [&](int32_t base_i) -> float4 {
            if (base_i >= s_end) return make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
            float4 f;
            if (vec4_ok && base_i + 4 <= s_end) {
                f = *reinterpret_cast<const float4*>(row + base_i);
            } else {
                f.x = (base_i + 0 < s_end) ? row[base_i + 0] : -1e30f;
                f.y = (base_i + 1 < s_end) ? row[base_i + 1] : -1e30f;
                f.z = (base_i + 2 < s_end) ? row[base_i + 2] : -1e30f;
                f.w = (base_i + 3 < s_end) ? row[base_i + 3] : -1e30f;
            }
            if (base_i + 0 < s_end) f.x = clean_val(f.x, base_i + 0);
            if (base_i + 1 < s_end) f.y = clean_val(f.y, base_i + 1);
            if (base_i + 2 < s_end) f.z = clean_val(f.z, base_i + 2);
            if (base_i + 3 < s_end) f.w = clean_val(f.w, base_i + 3);
            return f;
        };

        fv0 = load4(i0);
        fv1 = load4(i1);
        fv2 = load4(i2);
        fv3 = load4(i3);

        if (K == 1) {
            float bv = -1e30f;
            int32_t bi = 0x7fffffff;
            auto upd4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end && (f.x > bv || (f.x == bv && base_i + 0 < bi))) { bv = f.x; bi = base_i + 0; }
                if (base_i + 1 < s_end && (f.y > bv || (f.y == bv && base_i + 1 < bi))) { bv = f.y; bi = base_i + 1; }
                if (base_i + 2 < s_end && (f.z > bv || (f.z == bv && base_i + 2 < bi))) { bv = f.z; bi = base_i + 2; }
                if (base_i + 3 < s_end && (f.w > bv || (f.w == bv && base_i + 3 < bi))) { bv = f.w; bi = base_i + 3; }
            };
            upd4(fv0, i0); upd4(fv1, i1); upd4(fv2, i2); upd4(fv3, i3);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
            __syncthreads();
            if (tid < 32) {
                float vv = (tid < 8) ? sh_cand_v[tid] : -1e30f;
                int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, vv, o);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                    if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
                }
                if (tid == 0) {
                    blk_val[out_base] = vv;
                    blk_idx[out_base] = (ii == 0x7fffffff) ? 0 : ii;
                }
            }
            return;
        }

        // Pass 1: 11-bit top-of-sortable-float SMEM histogram (2048 bins)
        for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
        if (tid == 0) sh_cand_cnt = 0;
        __syncthreads();

        auto hist_one = [&](float v, int32_t idx) {
            if (idx < s_end) atomicAdd(&sh_hist[samp_f32_to_sortable(v) >> 21], 1u);
        };
        auto hist4 = [&](float4 f, int32_t base_i) {
            hist_one(f.x, base_i + 0); hist_one(f.y, base_i + 1);
            hist_one(f.z, base_i + 2); hist_one(f.w, base_i + 3);
        };
        hist4(fv0, i0); hist4(fv1, i1); hist4(fv2, i2); hist4(fv3, i3);
        __syncthreads();

        samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, eff_k, tid);
        const uint32_t cut1 = sh_cut_bin;
        const uint32_t tot1 = sh_gt_cnt + sh_eq_cnt;

        auto push_cand = [&](float v, int32_t idx, uint32_t key) {
            const int pos = atomicAdd(&sh_cand_cnt, 1);
            if (pos < 256) {
                sh_cand_k[pos] = key;
                sh_cand_v[pos] = v;
                sh_cand_i[pos] = idx;
            }
        };

        if (tot1 <= 256u) {
            // 99.999% fast path: compact all elements with (key >> 21) >= cut1 and bitonic-sort!
            auto emit4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) >= cut1) push_cand(f.x, base_i + 0, k); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) >= cut1) push_cand(f.y, base_i + 1, k); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) >= cut1) push_cand(f.z, base_i + 2, k); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) >= cut1) push_cand(f.w, base_i + 3, k); }
            };
            emit4(fv0, i0); emit4(fv1, i1); emit4(fv2, i2); emit4(fv3, i3);
            __syncthreads();
        } else {
            // Exact multi-pass refinement for heavy ties in cut1 (e.g. uniform/zero logits)
            auto emit_gt1 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) > cut1) push_cand(f.x, base_i + 0, k); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) > cut1) push_cand(f.y, base_i + 1, k); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) > cut1) push_cand(f.z, base_i + 2, k); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) > cut1) push_cand(f.w, base_i + 3, k); }
            };
            emit_gt1(fv0, i0); emit_gt1(fv1, i1); emit_gt1(fv2, i2); emit_gt1(fv3, i3);
            for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
            __syncthreads();

            const int rem1 = eff_k - sh_cand_cnt;
            auto hist2_4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
            };
            hist2_4(fv0, i0); hist2_4(fv1, i1); hist2_4(fv2, i2); hist2_4(fv3, i3);
            __syncthreads();
            samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, rem1, tid);
            const uint32_t pfx2 = (cut1 << 11) | sh_cut_bin;

            if (static_cast<uint32_t>(sh_cand_cnt) + sh_gt_cnt + sh_eq_cnt <= 256u) {
                auto emit_ge2 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.w, base_i + 3, k); }
                };
                emit_ge2(fv0, i0); emit_ge2(fv1, i1); emit_ge2(fv2, i2); emit_ge2(fv3, i3);
                __syncthreads();
            } else {
                auto emit_gt2 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.w, base_i + 3, k); }
                };
                emit_gt2(fv0, i0); emit_gt2(fv1, i1); emit_gt2(fv2, i2); emit_gt2(fv3, i3);
                for (int u = tid; u < 1024; u += 256) sh_hist[u] = 0u;
                __syncthreads();

                const int rem2 = eff_k - sh_cand_cnt;
                auto hist3_4 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                };
                hist3_4(fv0, i0); hist3_4(fv1, i1); hist3_4(fv2, i2); hist3_4(fv3, i3);
                __syncthreads();
                samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 1024, rem2, tid);
                const uint32_t cut_key = (pfx2 << 10) | sh_cut_bin;

                auto emit_gt3 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.w, base_i + 3, k); }
                };
                emit_gt3(fv0, i0); emit_gt3(fv1, i1); emit_gt3(fv2, i2); emit_gt3(fv3, i3);
                __syncthreads();

                // Exact lowest-index tie break for `key == cut_key` in ascending index order!
                auto emit_eq_slice = [&](float4 f, int32_t base_i) {
                    const int need = eff_k - sh_cand_cnt;
                    if (need <= 0) return;
                    const bool m0 = (base_i + 0 < s_end) && (samp_f32_to_sortable(f.x) == cut_key);
                    const bool m1 = (base_i + 1 < s_end) && (samp_f32_to_sortable(f.y) == cut_key);
                    const bool m2 = (base_i + 2 < s_end) && (samp_f32_to_sortable(f.z) == cut_key);
                    const bool m3 = (base_i + 3 < s_end) && (samp_f32_to_sortable(f.w) == cut_key);
                    int tc = (m0 ? 1 : 0) + (m1 ? 1 : 0) + (m2 ? 1 : 0) + (m3 ? 1 : 0);
                    int wp_exc = tc;
                    #pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int up = __shfl_up_sync(0xffffffffu, wp_exc, o);
                        if (ln >= o) wp_exc += up;
                    }
                    if (ln == 31) sh_warp_sum[wp] = static_cast<uint32_t>(wp_exc);
                    wp_exc -= tc;
                    __syncthreads();
                    int blk_off = 0;
                    for (int w = 0; w < wp; ++w) blk_off += static_cast<int>(sh_warp_sum[w]);
                    int cur_base = sh_cand_cnt;
                    int pos = cur_base + blk_off + wp_exc;
                    if (m0 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.x; sh_cand_i[pos] = base_i + 0; ++pos; }
                    if (m1 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.y; sh_cand_i[pos] = base_i + 1; ++pos; }
                    if (m2 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.z; sh_cand_i[pos] = base_i + 2; ++pos; }
                    if (m3 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.w; sh_cand_i[pos] = base_i + 3; ++pos; }
                    __syncthreads();
                    if (tid == 0) {
                        int tot_eq = 0;
                        for (int w = 0; w < 8; ++w) tot_eq += static_cast<int>(sh_warp_sum[w]);
                        sh_cand_cnt = min(eff_k, cur_base + tot_eq);
                    }
                    __syncthreads();
                };
                emit_eq_slice(fv0, i0);
                emit_eq_slice(fv1, i1);
                emit_eq_slice(fv2, i2);
                emit_eq_slice(fv3, i3);
            }
        }

        const int cnt = min(sh_cand_cnt, 256);
        if (tid >= cnt) {
            sh_cand_k[tid] = 0u;
            sh_cand_v[tid] = -1e30f;
            sh_cand_i[tid] = 0x7fffffff;
        }
        __syncthreads();
        samp_bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

        if (tid < K) {
            blk_val[out_base + tid] = sh_cand_v[tid];
            blk_idx[out_base + tid] = (sh_cand_i[tid] == 0x7fffffff) ? 0x7fffffff : sh_cand_i[tid];
        }
        return;
    }

    // General fallback for V > 262,144
    __shared__ int32_t sh_win[kMaxTopK];
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int32_t bi = 0x7fffffff;
        for (int i = s_beg + tid; i < s_end; i += 256) {
            bool taken = false;
            for (int p = 0; p < k; ++p) {
                if (sh_win[p] == i) { taken = true; break; }
            }
            if (taken) continue;
            const float v = clean_val(row[i], i);
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
        __syncthreads();
        if (tid < 32) {
            float vv = (tid < 8) ? sh_cand_v[tid] : -1e30f;
            int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, vv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
            }
            if (tid == 0) {
                blk_val[out_base + k] = vv;
                blk_idx[out_base + k] = ii;
                sh_win[k] = ii;
            }
        }
        __syncthreads();
    }
}

template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256, 2)
void nemo_sample_topk_stage2_kernel(
    const float* __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    const SampleParamsDevice* __restrict__ d_sp,
    const int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ out_tok,
    int32_t* __restrict__ out_tok_mapped,
    int T_cap = 0,
    const int32_t* d_active_T = nullptr
) {
    const int t = static_cast<int>(blockIdx.x);
    if constexpr (HAS_ACTIVE_T) {
        if (d_active_T != nullptr && t >= kernels::nemochonk::nemo_load_active_T(d_active_T, T_cap)) return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int ln = tid & 31;

    const SampleParamsDevice sp = *d_sp;
    const int K = (sp.temperature <= 0.0f) ? 1 : max(1, min(sp.top_k, kMaxTopK));

    __shared__ uint32_t sh_hist[2048];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ int32_t  sh_cand_cnt;
    __shared__ uint32_t sh_cut_bin;
    __shared__ uint32_t sh_gt_cnt;
    __shared__ uint32_t sh_eq_cnt;
    __shared__ float    sh_probs[kMaxTopK];

    // Fast path for K == 1: 64-element reduction
    if (K == 1) {
        float bv = -1e30f;
        int32_t bi = 0x7fffffff;
        if (tid < kTopkStage1Blocks) {
            const size_t base = (static_cast<size_t>(t) * kTopkStage1Blocks + tid) * kMaxTopK;
            bv = blk_val[base];
            bi = blk_idx[base];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float vv = sh_cand_v[0];
            int32_t ii = sh_cand_i[0];
            for (int w = 1; w < 2; ++w) {
                if (sh_cand_v[w] > vv || (sh_cand_v[w] == vv && sh_cand_i[w] < ii)) {
                    vv = sh_cand_v[w];
                    ii = sh_cand_i[w];
                }
            }
            const int32_t chosen = (ii == 0x7fffffff) ? 0 : ii;
            if (out_tok != nullptr) out_tok[t] = chosen;
            if (out_tok_mapped != nullptr) store_release_sys_s32(out_tok_mapped + t, chosen);
        }
        return;
    }

    // Load up to 64 * K (<= 4096) stage-1 outputs into registers (16 slots/thread across 256 threads)
    // Each thread `tid` owns block `blk = tid >> 2` (0..63), offsets `lane4 + 4*j` (`j=0..3`, <= 16 elems)
    const int blk   = tid >> 2;
    const int lane4 = tid & 3;
    const size_t blk_base = (static_cast<size_t>(t) * kTopkStage1Blocks + blk) * kMaxTopK;

    float   rv[16];
    int32_t ri[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int kk = (j << 2) + lane4;
        if (kk < K) {
            rv[j] = blk_val[blk_base + kk];
            ri[j] = blk_idx[blk_base + kk];
        } else {
            rv[j] = -1e30f;
            ri[j] = 0x7fffffff;
        }
    }

    // 11-bit SMEM histogram across all 64 * K valid entries
    for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
    if (tid == 0) sh_cand_cnt = 0;
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (ri[j] != 0x7fffffff) {
            atomicAdd(&sh_hist[samp_f32_to_sortable(rv[j]) >> 21], 1u);
        }
    }
    __syncthreads();

    samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, K, tid);
    const uint32_t cut1 = sh_cut_bin;
    const uint32_t tot1 = sh_gt_cnt + sh_eq_cnt;

    auto push_cand = [&](float v, int32_t idx, uint32_t key) {
        const int pos = atomicAdd(&sh_cand_cnt, 1);
        if (pos < 256) {
            sh_cand_k[pos] = key;
            sh_cand_v[pos] = v;
            sh_cand_i[pos] = idx;
        }
    };

    if (tot1 <= 256u) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = samp_f32_to_sortable(rv[j]);
                if ((k >> 21) >= cut1) push_cand(rv[j], ri[j], k);
            }
        }
        __syncthreads();
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = samp_f32_to_sortable(rv[j]);
                if ((k >> 21) > cut1) push_cand(rv[j], ri[j], k);
            }
        }
        for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
        __syncthreads();
        const int rem1 = K - sh_cand_cnt;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = samp_f32_to_sortable(rv[j]);
                if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u);
            }
        }
        __syncthreads();
        samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, rem1, tid);
        const uint32_t pfx2 = (cut1 << 11) | sh_cut_bin;

        if (static_cast<uint32_t>(sh_cand_cnt) + sh_gt_cnt + sh_eq_cnt <= 256u) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(rv[j], ri[j], k);
                }
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(rv[j], ri[j], k);
                }
            }
            for (int u = tid; u < 1024; u += 256) sh_hist[u] = 0u;
            __syncthreads();
            const int rem2 = K - sh_cand_cnt;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u);
                }
            }
            __syncthreads();
            samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 1024, rem2, tid);
            const uint32_t cut_key = (pfx2 << 10) | sh_cut_bin;

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 10) == pfx2 && k > cut_key) push_cand(rv[j], ri[j], k);
                }
            }
            __syncthreads();

            // Exact lowest-index tie-break across blocks (blocks are monotonically ordered in token index!)
            const int need_eq = K - sh_cand_cnt;
            if (need_eq > 0) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const bool m = (ri[j] != 0x7fffffff) && (samp_f32_to_sortable(rv[j]) == cut_key);
                    const uint32_t mask = __ballot_sync(0xffffffffu, m);
                    const int lc = __popc(mask & ((1u << ln) - 1u));
                    if (ln == 0) sh_warp_sum[wp] = static_cast<uint32_t>(__popc(mask));
                    __syncthreads();
                    int boff = 0;
                    for (int w = 0; w < wp; ++w) boff += static_cast<int>(sh_warp_sum[w]);
                    const int cur_base = sh_cand_cnt;
                    if (m) {
                        const int pos = cur_base + boff + lc;
                        if (pos < K) {
                            sh_cand_k[pos] = cut_key;
                            sh_cand_v[pos] = rv[j];
                            sh_cand_i[pos] = ri[j];
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        int tot_eq = 0;
                        for (int w = 0; w < 8; ++w) tot_eq += static_cast<int>(sh_warp_sum[w]);
                        sh_cand_cnt = min(K, cur_base + tot_eq);
                    }
                    __syncthreads();
                }
            }
        }
    }

    const int cnt = min(sh_cand_cnt, 256);
    if (tid >= cnt) {
        sh_cand_k[tid] = 0u;
        sh_cand_v[tid] = -1e30f;
        sh_cand_i[tid] = 0x7fffffff;
    }
    __syncthreads();
    samp_bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

    if (tid == 0) {
        int32_t chosen = (sh_cand_i[0] == 0x7fffffff) ? 0 : sh_cand_i[0];
        if (sp.temperature > 0.0f && K > 1) {
            const float inv_t = 1.0f / fmaxf(sp.temperature, 1e-5f);
            const float m0 = sh_cand_v[0] * inv_t;
            float sum_p = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float p = expf(sh_cand_v[k] * inv_t - m0);
                sh_probs[k] = p;
                sum_p += p;
            }
            const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
            int eff_k = K;
            if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
                const float thresh = sp.min_p * sh_probs[0];
                int mk = 1;
                for (int k = 1; k < eff_k; ++k) {
                    if (sh_probs[k] >= thresh) mk = k + 1;
                    else break;
                }
                eff_k = mk;
            }
            if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
                float cum = 0.0f;
                int pk = 1;
                for (int k = 0; k < eff_k; ++k) {
                    cum += sh_probs[k] * inv_sum;
                    pk = k + 1;
                    if (cum >= sp.top_p) break;
                }
                eff_k = pk;
            }
            const uint32_t pos_u = (pos_ids != nullptr) ? static_cast<uint32_t>(pos_ids[t]) : static_cast<uint32_t>(t);
            float u = philox4x32_10_u01(sp.seed, pos_u, 0xA511E9B3u);
            float norm_p = 0.0f;
            for (int k = 0; k < eff_k; ++k) norm_p += sh_probs[k];
            float target = u * norm_p;
            float run = 0.0f;
            chosen = (sh_cand_i[eff_k - 1] == 0x7fffffff) ? 0 : sh_cand_i[eff_k - 1];
            for (int k = 0; k < eff_k; ++k) {
                run += sh_probs[k];
                if (run >= target) {
                    chosen = (sh_cand_i[k] == 0x7fffffff) ? 0 : sh_cand_i[k];
                    break;
                }
            }
        }
        if (out_tok != nullptr) out_tok[t] = chosen;
        if (out_tok_mapped != nullptr) store_release_sys_s32(out_tok_mapped + t, chosen);
    }
}


static __global__ __launch_bounds__(32, 1)
void nemo_while_init_kernel(
    WhileControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice* __restrict__ d_sp,
    int32_t* __restrict__ d_tok_in,
    int32_t* __restrict__ d_pos_ids,
    int32_t* __restrict__ d_token_counts,
    SampleParamsDevice sp_val,
    WhileControlDevice ctrl_init,
    int32_t first_tok,
    int32_t first_pos
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *d_ctrl = ctrl_init;
    *d_sp = sp_val;
    d_tok_in[0] = first_tok;
    d_pos_ids[0] = first_pos;
    if (ctrl_init.use_pen != 0 && d_token_counts != nullptr &&
        first_tok >= 0 && first_tok < ctrl_init.vocab_size) {
        d_token_counts[first_tok] += 1;
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
static __global__ __launch_bounds__(32, 1)
void nemo_while_epilogue_kernel(
    const int32_t* __restrict__ d_out_tok,
    int32_t* __restrict__ d_tok_in,
    int32_t* __restrict__ d_pos_ids,
    int32_t* __restrict__ d_token_counts,
    WhileControlDevice* __restrict__ d_ctrl,
    int32_t* __restrict__ d_out_ring_mapped,
    const int32_t* __restrict__ d_host_cancel_mapped,
    cudaGraphConditionalHandle while_handle
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int32_t tok = d_out_tok[0];
    const uint32_t step = d_ctrl->steps_executed;
    const uint32_t nexts = step + 1u;
    const int32_t V = d_ctrl->vocab_size;
    bool is_eos = (tok < 0 || tok >= V);
    const int32_t n_eos = d_ctrl->num_eos;
    for (int i = 0; i < n_eos; ++i) {
        if (d_ctrl->eos_ids[i] == tok) is_eos = true;
    }
    if (d_ctrl->use_pen != 0 && d_token_counts != nullptr && tok >= 0 && tok < V) {
        d_token_counts[tok] += 1;
    }
    d_tok_in[0] = tok;
    d_pos_ids[0] += 1;
    d_ctrl->steps_executed = nexts;

    const int32_t cancel = (d_host_cancel_mapped != nullptr) ? load_acquire_sys_s32(d_host_cancel_mapped) : 0;
    const uint32_t keep = (!is_eos && cancel == 0 && nexts < d_ctrl->max_steps) ? 1u : 0u;
    cudaGraphSetConditional(while_handle, keep);
    store_release_sys_s32(d_out_ring_mapped + step, tok);
}

static __global__ __launch_bounds__(32, 1)
void nemo_spec_while_init_kernel(
    SpecWhileControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice* __restrict__ d_sp,
    int32_t* __restrict__ d_anchor_tok,
    int32_t* __restrict__ d_anchor_pos,
    int32_t* __restrict__ d_use_pen,
    float* __restrict__ d_draft_temp,
    uint64_t* __restrict__ d_draft_seed,
    float* __restrict__ d_tree_tau,
    int32_t* __restrict__ d_token_counts,
    SampleParamsDevice sp_val,
    SpecWhileControlDevice ctrl_init,
    float draft_temp,
    uint64_t draft_seed,
    float tree_tau
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *d_ctrl = ctrl_init;
    *d_sp = sp_val;
    *d_anchor_tok = ctrl_init.next_anchor_tok;
    *d_anchor_pos = ctrl_init.next_anchor_pos;
    *d_use_pen = ctrl_init.use_pen;
    *d_draft_temp = draft_temp;
    *d_draft_seed = draft_seed;
    if (d_tree_tau != nullptr) *d_tree_tau = tree_tau;
    if (ctrl_init.use_pen != 0 && d_token_counts != nullptr &&
        ctrl_init.next_anchor_tok >= 0 && ctrl_init.next_anchor_tok < ctrl_init.vocab_size) {
        d_token_counts[ctrl_init.next_anchor_tok] += 1;
    }
}


static __global__ __launch_bounds__(32, 1)
void nemo_set_dsa_cond_handles_kernel(
    const int32_t* __restrict__ d_pos_ptr, // d_pos_ids_ or d_tree_plan_->abs_pos
    const int32_t* __restrict__ d_tree_sz, // nullptr for non-tree
    int T_cap,
    int idx_budget,
    DsaCondHandleArray handles,
    int stride_s,
    const int32_t* __restrict__ d_stride_step,
    int32_t* __restrict__ d_stride_prev_pos,
    int32_t* __restrict__ d_xfer_counts_to_zero
) {
    if (blockIdx.x != 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    int n_eff = (d_tree_sz != nullptr) ? __ldg(d_tree_sz) : T_cap;
    if (n_eff > T_cap) n_eff = T_cap;
    bool over = false;
    for (int i = tid; i < n_eff; i += 32) {
        if (__ldg(d_pos_ptr + i) + 1 > idx_budget) over = true;
    }
    const bool any_over = (__any_sync(0xffffffffu, over) != 0);
    const int32_t step_idx = (d_stride_step != nullptr) ? __ldg(d_stride_step) : 0;
    const bool stride_run = (stride_s <= 1) || ((step_idx % stride_s) == 0);
    const uint32_t need = (any_over && stride_run) ? 1u : 0u;
    if (tid < handles.count) {
        cudaGraphSetConditional(handles.h[tid], need);
    }
    if (tid == 0) {
        if (need != 0u && d_stride_prev_pos != nullptr && n_eff > 0) {
            *d_stride_prev_pos = __ldg(d_pos_ptr + 0);
        }
        if (d_xfer_counts_to_zero != nullptr) {
            d_xfer_counts_to_zero[0] = 0;
            d_xfer_counts_to_zero[1] = 0;
            d_xfer_counts_to_zero[2] = 0;
        }
    }
}

static __global__ __launch_bounds__(32, 1)
void nemo_stride_step_advance_kernel(
    int32_t* __restrict__ d_stride_step,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_tree_sz,
    int T_cap,
    int idx_budget
) {
    if (blockIdx.x != 0 || d_stride_step == nullptr) return;
    const int tid = static_cast<int>(threadIdx.x);
    int n_eff = (d_tree_sz != nullptr) ? __ldg(d_tree_sz) : T_cap;
    if (n_eff > T_cap) n_eff = T_cap;
    bool over = false;
    for (int i = tid; i < n_eff; i += 32) {
        if (__ldg(d_pos_ptr + i) + 1 > idx_budget) over = true;
    }
    const bool any_over = (__any_sync(0xffffffffu, over) != 0);
    if (tid == 0) {
        *d_stride_step = any_over ? (*d_stride_step + 1) : 0;
    }
}

static __global__ __launch_bounds__(32, 4)
void nemo_zero_xfer_counts_kernel(int32_t* __restrict__ d_xfer_counts) {
    if (threadIdx.x < 3 && d_xfer_counts != nullptr) {
        d_xfer_counts[threadIdx.x] = 0;
    }
}

static __global__ __launch_bounds__(64, 4)
void nemo_fill_row_lens_kernel(
    const int32_t* __restrict__ d_pos_ids,
    const int32_t* __restrict__ d_tree_size,
    int32_t* __restrict__ d_row_lens,
    int bs
) {
    const int b = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (b >= bs || d_row_lens == nullptr || d_pos_ids == nullptr) return;
    if (d_tree_size != nullptr) {
        int T_eff = __ldg(d_tree_size);
        if (T_eff > kernels::nemochonk::kTreeDFlashMaxNodes) T_eff = kernels::nemochonk::kTreeDFlashMaxNodes;
        if (T_eff < 1) T_eff = 1;
        d_row_lens[b] = (b < T_eff) ? (__ldg(d_pos_ids) + T_eff) : 0;
    } else {
        d_row_lens[b] = __ldg(d_pos_ids + b) + 1;
    }
}

static __global__ __launch_bounds__(256, 4)
void nemo_fill_dense_blk_toks_kernel(int32_t* __restrict__ d_ids, int n_blks) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n_blks) d_ids[i] = i << 3;
}

static __global__ __launch_bounds__(32, 1)
void nemo_spec_while_epilogue_kernel(
    const int32_t* __restrict__ d_draft_tok,   // [B]
    const int32_t* __restrict__ d_pred_tok,    // [B]
    int32_t* __restrict__ d_anchor_tok,        // [1]
    int32_t* __restrict__ d_anchor_pos,        // [1]
    int32_t* __restrict__ d_token_counts,      // [V]
    SpecWhileControlDevice* __restrict__ d_ctrl,
    SpecWhileIoMapped* __restrict__ d_io_mapped,
    cudaGraphConditionalHandle while_handle
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const uint32_t r = d_ctrl->rounds_executed;
    const int32_t B = d_ctrl->B;
    const int32_t V = d_ctrl->vocab_size;
    const int32_t start_pos = *d_anchor_pos;
    const int32_t rem_emit = d_ctrl->max_emit_tokens - d_ctrl->emitted_tokens;
    const int32_t rem_ctx  = d_ctrl->max_ctx - start_pos - 2;
    int32_t max_take = B;
    if (rem_emit < max_take) max_take = rem_emit;
    if (rem_ctx  < max_take) max_take = rem_ctx;
    if (max_take < 1) max_take = 1;

    int32_t accepted = 0;
    for (int k = 0; k < B - 1 && (k + 1) < max_take; ++k) {
        const int32_t pt = d_pred_tok[k];
        bool is_eos = (pt < 0 || pt >= V);
        for (int e = 0; e < d_ctrl->num_eos; ++e) {
            if (d_ctrl->eos_ids[e] == pt) is_eos = true;
        }
        if (is_eos) break;
        if (pt == d_draft_tok[k + 1]) {
            accepted += 1;
        } else {
            break;
        }
    }

    const int32_t n_commit = accepted + 1;
    const int32_t bonus_tok = d_pred_tok[accepted];
    bool hit_eos = (bonus_tok < 0 || bonus_tok >= V);
    for (int e = 0; e < d_ctrl->num_eos; ++e) {
        if (d_ctrl->eos_ids[e] == bonus_tok) hit_eos = true;
    }

    if (d_ctrl->use_pen != 0 && d_token_counts != nullptr) {
        for (int i = 0; i < n_commit; ++i) {
            const int32_t tk = d_pred_tok[i];
            if (tk >= 0 && tk < V) d_token_counts[tk] += 1;
        }
    }

    d_ctrl->last_accepted = accepted;
    d_ctrl->last_n_commit = n_commit;
    d_ctrl->emitted_tokens += n_commit;
    const int32_t next_pos = start_pos + n_commit;
    d_ctrl->next_anchor_tok = bonus_tok;
    d_ctrl->next_anchor_pos = next_pos;
    *d_anchor_tok = bonus_tok;
    *d_anchor_pos = next_pos;
    if (hit_eos) d_ctrl->hit_eos_or_stop = 1;

    const uint32_t next_r = r + 1u;
    d_ctrl->rounds_executed = next_r;

    if (d_io_mapped != nullptr && r < kSpecWhileMaxRounds) {
        SpecWhileRoundRecord& rec = d_io_mapped->rounds[r];
        for (int i = 0; i < B; ++i) {
            rec.draft_tok[i] = d_draft_tok[i];
            rec.pred_tok[i]  = d_pred_tok[i];
        }
        rec.start_pos = start_pos;
        rec.accepted_draft = accepted;
        d_io_mapped->rounds_executed = next_r;
        d_io_mapped->next_anchor_tok = bonus_tok;
        d_io_mapped->next_anchor_pos = next_pos;
        store_release_sys_s32(&rec.n_commit_ready, n_commit);
    }

    const int32_t cancel = (d_io_mapped != nullptr) ? load_acquire_sys_s32(&d_io_mapped->host_cancel) : 0;
    const bool keep = !hit_eos && (cancel == 0) &&
                      (next_r < d_ctrl->max_rounds) &&
                      (d_ctrl->emitted_tokens < d_ctrl->max_emit_tokens) &&
                      (next_pos + B + 2 <= d_ctrl->max_ctx);
    cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
}

// Wave N5 Fused 1-Launch Tree Verify + EOS/Emit/Ctx Clamp + Mapped Publish + Conditional Gate (PDL, 0B spills!):
// Combines `nemochonk_tree_verify_commit_and_clamp_plan` + `nemo_tree_spec_while_clamp_publish_kernel` into ONE
// 1-CTA PDL kernel, and optionally drives `if_draft_handle` for Async #1 phase-rotated SPEC_WHILE!
template <bool USE_WHILE_HANDLE, bool USE_IF_DRAFT_HANDLE = false>
static __global__ __launch_bounds__(32, 1)
void nemo_tree_spec_while_verify_clamp_publish_kernel(
    const int32_t* __restrict__ d_out_tok,
    const DFlash2TreePlanDevice* __restrict__ d_plan,
    int32_t* __restrict__ d_win_path,
    int32_t* __restrict__ d_emit_tokens,
    int32_t* __restrict__ d_n_commit,
    int32_t* __restrict__ d_pre_anchor_pos,
    int32_t* __restrict__ d_anchor_tok,
    int32_t* __restrict__ d_anchor_pos,
    int32_t* __restrict__ d_token_counts,
    SpecWhileControlDevice* __restrict__ d_ctrl,
    SpecWhileIoMapped* __restrict__ d_io_mapped,
    cudaGraphConditionalHandle while_handle,
    cudaGraphConditionalHandle if_draft_handle
) {
    kernels::nemochonk::nemo_pdl_wait();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int sz = __ldg(&d_plan->size);
        if (sz < 1) sz = 1;
        if (sz > kernels::nemochonk::kTreeDFlashMaxNodes) sz = kernels::nemochonk::kTreeDFlashMaxNodes;

        // 1) CSR tree walk matching `nemochonk_tree_verify_commit_and_clamp_kernel` bit-for-bit
        int u = 0;
        int raw_nc = 0;
        for (int step = 0; step < kernels::nemochonk::kTreeDFlashMaxNodes; ++step) {
            d_win_path[raw_nc] = u;
            const int32_t sampled = d_out_tok[u];
            if (d_emit_tokens != nullptr) d_emit_tokens[raw_nc] = sampled;
            ++raw_nc;

            const int cbeg = __ldg(&d_plan->child_offsets[u]);
            const int cend = __ldg(&d_plan->child_offsets[u + 1]);
            int next_u = -1;
            for (int ci = cbeg; ci < cend; ++ci) {
                const int c = __ldg(&d_plan->children[ci]);
                if (c > u && c < sz && __ldg(&d_plan->token_ids[c]) == sampled) {
                    next_u = c;
                    break;
                }
            }
            if (next_u < 0) break;
            u = next_u;
        }

        const uint32_t r         = d_ctrl->rounds_executed;
        const int32_t  B         = d_ctrl->B;
        const int32_t  V         = d_ctrl->vocab_size;
        const int32_t  start_pos = *d_anchor_pos;
        if (d_pre_anchor_pos != nullptr) *d_pre_anchor_pos = start_pos;

        const int32_t rem_emit = d_ctrl->max_emit_tokens - d_ctrl->emitted_tokens;
        const int32_t rem_ctx  = d_ctrl->max_ctx - start_pos - 2;
        int32_t max_take = raw_nc;
        if (rem_emit < max_take) max_take = rem_emit;
        if (rem_ctx  < max_take) max_take = rem_ctx;
        if (max_take < 1) max_take = 1;

        int32_t n_commit = max_take;
        bool hit_eos = false;
        for (int k = 0; k < max_take; ++k) {
            const int32_t pt = d_emit_tokens[k];
            bool is_eos = (pt < 0 || pt >= V);
            for (int e = 0; e < d_ctrl->num_eos; ++e) {
                if (d_ctrl->eos_ids[e] == pt) is_eos = true;
            }
            if (is_eos) {
                n_commit = k + 1;
                hit_eos = true;
                break;
            }
        }

        const int32_t accepted  = n_commit - 1;
        const int32_t bonus_tok = d_emit_tokens[accepted];
        const int32_t next_pos  = start_pos + n_commit;

        *d_n_commit   = n_commit;
        *d_anchor_tok = bonus_tok;
        *d_anchor_pos = next_pos;

        if (d_ctrl->use_pen != 0 && d_token_counts != nullptr) {
            for (int i = 0; i < n_commit; ++i) {
                const int32_t tk = d_emit_tokens[i];
                if (tk >= 0 && tk < V) d_token_counts[tk] += 1;
            }
        }

        d_ctrl->last_accepted   = accepted;
        d_ctrl->last_n_commit   = n_commit;
        d_ctrl->emitted_tokens += n_commit;
        d_ctrl->next_anchor_tok = bonus_tok;
        d_ctrl->next_anchor_pos = next_pos;
        if (hit_eos) d_ctrl->hit_eos_or_stop = 1;

        const uint32_t next_r   = r + 1u;
        d_ctrl->rounds_executed = next_r;

        if (d_io_mapped != nullptr && r < kSpecWhileMaxRounds) {
            SpecWhileRoundRecord& rec = d_io_mapped->rounds[r];
            for (int k = 0; k < n_commit; ++k) {
                const int32_t node = d_win_path[k];
                rec.draft_tok[k] = __ldg(&d_plan->token_ids[node]);
                rec.pred_tok[k]  = d_emit_tokens[k];
            }
            rec.start_pos      = start_pos;
            rec.accepted_draft = accepted;
            d_io_mapped->rounds_executed = next_r;
            d_io_mapped->next_anchor_tok = bonus_tok;
            d_io_mapped->next_anchor_pos = next_pos;
            store_release_sys_s32(&rec.n_commit_ready, n_commit);
        }

        if constexpr (USE_WHILE_HANDLE || USE_IF_DRAFT_HANDLE) {
            const int32_t cancel = (d_io_mapped != nullptr) ? load_acquire_sys_s32(&d_io_mapped->host_cancel) : 0;
            const bool keep = !hit_eos && (cancel == 0) &&
                              (next_r < d_ctrl->max_rounds) &&
                              (d_ctrl->emitted_tokens < d_ctrl->max_emit_tokens) &&
                              (next_pos + B + 2 <= d_ctrl->max_ctx);
            if constexpr (USE_WHILE_HANDLE) {
                cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
            }
            if constexpr (USE_IF_DRAFT_HANDLE) {
                cudaGraphSetConditional(if_draft_handle, keep ? 1u : 0u);
            }
        }
    }
    kernels::nemochonk::nemo_pdl_trigger();
}
#endif

static __global__ __launch_bounds__(32, 1)
void nemo_set_verify_pos_kernel(
    const int32_t* __restrict__ d_anchor_pos,
    int32_t* __restrict__ d_pos_ids,
    int B
) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < B) {
        d_pos_ids[i] = d_anchor_pos[0] + i;
    }
}

static __global__ __launch_bounds__(32, 1)
void nemo_record_tokens_kernel(
    const int32_t* __restrict__ toks,
    int32_t* __restrict__ counts,
    int n, int V
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 0; i < n; ++i) {
        const int32_t tk = toks[i];
        if (tk >= 0 && tk < V) counts[tk] += 1;
    }
}

// Single-launch O(1) GDP P=3 rollback across ALL GDP layers from post-token-`acc` snapshots!
// Grid: (num_blocks_per_layer, num_gdp_layers), Block: 256. 0B spills, 0B SMEM!
static __global__ __launch_bounds__(256, 4)
void nemo_gdp_rollback_all_layers_kernel(
    float* const* __restrict__ S_live_ptrs,
    const float* const* __restrict__ S_snap_ptrs,
    __nv_bfloat16* const* __restrict__ conv_live_ptrs,
    const __nv_bfloat16* const* __restrict__ conv_snap_ptrs,
    const int32_t* __restrict__ d_acc_idx, // index in [0..B-1]
    size_t S_elems_per_layer,              // H * 64 * 128
    size_t conv_elems_per_layer,           // 3 * d_tot
    int num_gdp_layers
) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= num_gdp_layers) return;
    const int acc = *d_acc_idx;
    if (acc < 0) return;

    const size_t tid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256;

    // 1) Copy S_snap[acc] -> S_live (vectorized float4)
    float* s_dst = S_live_ptrs[g];
    const float* s_src = S_snap_ptrs[g] + static_cast<size_t>(acc) * S_elems_per_layer;
    const size_t s_vec4 = S_elems_per_layer >> 2;
    for (size_t i = tid; i < s_vec4; i += stride) {
        reinterpret_cast<float4*>(s_dst)[i] = reinterpret_cast<const float4*>(s_src)[i];
    }

    // 2) Copy conv_snap[acc] -> conv_live (vectorized uint4 = 8 BF16)
    __nv_bfloat16* c_dst = conv_live_ptrs[g];
    const __nv_bfloat16* c_src = conv_snap_ptrs[g] + static_cast<size_t>(acc) * conv_elems_per_layer;
    const size_t c_vec8 = conv_elems_per_layer >> 3;
    for (size_t i = tid; i < c_vec8; i += stride) {
        reinterpret_cast<uint4*>(c_dst)[i] = reinterpret_cast<const uint4*>(c_src)[i];
    }
    const size_t c_tail = c_vec8 << 3;
    if (tid + c_tail < conv_elems_per_layer) {
        c_dst[c_tail + tid] = c_src[c_tail + tid];
    }
}


static __global__ __launch_bounds__(256, 4)
void nemo_fill_iota_kernel(int32_t* __restrict__ dst, int n) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) dst[i] = i;
}

// Fused BF16 token embedding lookup + 3-stream Wide Residual FP32 broadcast (`[T, 3, H]`)
static __global__ __launch_bounds__(256, 4)
void nemo_embed_expand_3stream_kernel(
    const __nv_bfloat16* __restrict__ embed_w, // [V, H] BF16
    const int32_t* __restrict__ tok_ids,       // [T]
    float* __restrict__ streams,               // [T, 3, H] FP32
    int T, int H, int V
) {
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (t >= T || d >= H) return;
    int32_t tid = tok_ids[t];
    if (tid < 0 || tid >= V) tid = 0;
    const float v = __bfloat162float(embed_w[static_cast<size_t>(tid) * H + d]);
    const size_t base = static_cast<size_t>(t) * 3ULL * H;
    streams[base + static_cast<size_t>(0) * H + d] = v;
    streams[base + static_cast<size_t>(1) * H + d] = v;
    streams[base + static_cast<size_t>(2) * H + d] = v;
}

// Persistent Graph-Safe DSA Lightning Indexer Scorer reading `pos_ids[t]` directly on device!
// Grid: (num_k_ctas, T), Block: 256. Immediately returns if `pos_ids[t] + 1 <= topk`!
static __global__ __launch_bounds__(256, 4)
void nemo_dsa_score_dev_pos_kernel(
    const __half* __restrict__ q_idx,       // [T, 4, 128]
    const __half* __restrict__ w_idx,       // [T, 4]
    const __half* __restrict__ K_idx_pages, // [num_pages, 512, 128]
    const int32_t* __restrict__ page_table, // [max_pages]
    const int32_t* __restrict__ pos_ids,    // [T]
    float* __restrict__ scores,             // [T, score_stride]
    int T, int score_stride, int topk, float weight_scale
) {
    constexpr int HI = 4;
    constexpr int DI = 128;

    const int t = static_cast<int>(blockIdx.y);
    if (t >= T) return;
    const int pos_q = pos_ids[t];
    const int causal_len = pos_q + 1;
    if (causal_len <= topk) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    __shared__ float sh_q[HI][DI]; // 2,048 B
    __shared__ float sh_w[HI];     // 16 B

    const __half* qbase = q_idx + static_cast<size_t>(t) * HI * DI;
    sh_q[tid >> 7][tid & 127]                 = __half2float(qbase[tid]);
    sh_q[(tid + 256) >> 7][(tid + 256) & 127] = __half2float(qbase[tid + 256]);
    if (tid < HI) {
        sh_w[tid] = __half2float(w_idx[static_cast<size_t>(t) * HI + tid]) * weight_scale;
    }
    __syncthreads();

    const int k_local = tid >> 2; // 0..63
    const int grp     = tid & 3;  // 0..3 (32 dims/thread)
    const int step_k  = static_cast<int>(gridDim.x) * 64;
    float* srow = scores + static_cast<size_t>(t) * score_stride;

    for (int k_beg = static_cast<int>(blockIdx.x) * 64; k_beg < causal_len; k_beg += step_k) {
        const int s = k_beg + k_local;
        if (s >= causal_len) continue;

        const int page_id = __ldg(page_table + (s >> 9));
        const int slot    = s & 511;
        const __half* kptr = K_idx_pages + (static_cast<size_t>(page_id) * 512 + slot) * DI + grp * 32;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i += 8) {
            const uint4 kraw = *reinterpret_cast<const uint4*>(kptr + i);
            const __half2* kv = reinterpret_cast<const __half2*>(&kraw);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 kf = __half22float2(kv[u]);
                const int c = grp * 32 + i + u * 2;
                d0 = fmaf(kf.x, sh_q[0][c], fmaf(kf.y, sh_q[0][c + 1], d0));
                d1 = fmaf(kf.x, sh_q[1][c], fmaf(kf.y, sh_q[1][c + 1], d1));
                d2 = fmaf(kf.x, sh_q[2][c], fmaf(kf.y, sh_q[2][c + 1], d2));
                d3 = fmaf(kf.x, sh_q[3][c], fmaf(kf.y, sh_q[3][c + 1], d3));
            }
        }

        d0 += __shfl_xor_sync(0xffffffffu, d0, 2); d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 2); d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
        d2 += __shfl_xor_sync(0xffffffffu, d2, 2); d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
        d3 += __shfl_xor_sync(0xffffffffu, d3, 2); d3 += __shfl_xor_sync(0xffffffffu, d3, 1);

        if (grp == 0) {
            srow[s] = fmaf(sh_w[0], fmaxf(d0, 0.0f),
                      fmaf(sh_w[1], fmaxf(d1, 0.0f),
                      fmaf(sh_w[2], fmaxf(d2, 0.0f),
                           sh_w[3] * fmaxf(d3, 0.0f))));
        }
    }
}

__device__ __forceinline__ uint32_t f32_to_sortable(float v) {
    if (isnan(v)) return 0u;
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Persistent Graph-Safe DSA Radix Top-K reading `pos_ids[t]` directly on device!
static __global__ __launch_bounds__(256)
void nemo_dsa_topk_dev_pos_kernel(
    const float* __restrict__ scores,    // [T, score_stride]
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t* __restrict__ topk_indices,  // [T, topk]
    int T, int score_stride, int topk
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int causal_len = pos_ids[t] + 1;
    if (causal_len <= topk) return; // nope_mqa_decode/prefill takes exact dense causal path!

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t* out_row = topk_indices + static_cast<size_t>(t) * topk;
    const float* srow = scores + static_cast<size_t>(t) * score_stride;

    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ int32_t  sh_rem;
    __shared__ int32_t  sh_gt_base;
    __shared__ int32_t  sh_eq_base;
    __shared__ int32_t  sh_warp_gt[8];
    __shared__ int32_t  sh_warp_eq[8];

    if (tid == 0) { sh_prefix = 0u; sh_rem = topk; }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        sh_hist[tid] = 0u;
        __syncthreads();
        const uint32_t cur_prefix = sh_prefix;
        for (int s = tid; s < causal_len; s += 256) {
            const uint32_t key = f32_to_sortable(srow[s]);
            if (pass == 0 || (key >> (shift + 8)) == cur_prefix) {
                atomicAdd(&sh_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int32_t rem = sh_rem;
            uint32_t chosen_bin = 0u;
            for (int b = 255; b >= 0; --b) {
                const int32_t c = static_cast<int32_t>(sh_hist[b]);
                if (c >= rem) { chosen_bin = static_cast<uint32_t>(b); break; }
                rem -= c;
            }
            sh_prefix = (cur_prefix << 8) | chosen_bin;
            sh_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = sh_prefix;
    const int32_t  rem_eq = sh_rem;
    const int32_t  gt_cnt = topk - rem_eq;
    if (tid == 0) { sh_gt_base = 0; sh_eq_base = 0; }
    __syncthreads();

    for (int s0 = 0; s0 < causal_len; s0 += 256) {
        const int s = s0 + tid;
        bool is_gt = false, is_eq = false;
        if (s < causal_len) {
            const uint32_t key = f32_to_sortable(srow[s]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }
        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
        const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
        if (lane == 0) { sh_warp_gt[warp] = __popc(m_gt); sh_warp_eq[warp] = __popc(m_eq); }
        __syncthreads();

        if (warp == 0) {
            const int32_t wg = (lane < 8) ? sh_warp_gt[lane] : 0;
            const int32_t we = (lane < 8) ? sh_warp_eq[lane] : 0;
            int32_t sg = wg, se = we;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                if (lane >= o) { sg += ug; se += ue; }
            }
            if (lane < 8) { sh_warp_gt[lane] = sg - wg; sh_warp_eq[lane] = se - we; }
        }
        __syncthreads();

        const int32_t base_gt = sh_gt_base;
        const int32_t base_eq = sh_eq_base;
        if (is_gt) {
            const int32_t dst = base_gt + sh_warp_gt[warp] + l_gt;
            if (dst < gt_cnt) out_row[dst] = s;
        } else if (is_eq) {
            const int32_t eq_pos = base_eq + sh_warp_eq[warp] + l_eq;
            if (eq_pos < rem_eq) out_row[gt_cnt + eq_pos] = s;
        }
        __syncthreads();
        if (tid == 255) {
            sh_gt_base = base_gt + sh_warp_gt[7] + __popc(m_gt);
            sh_eq_base = base_eq + sh_warp_eq[7] + __popc(m_eq);
        }
        __syncthreads();
    }
}

// Adapter for mini models with `qsa_q_heads < 16` (e.g., `nemochonk_mini` has `Hq=2`).
static __global__ __launch_bounds__(256, 4)
void nemo_pad_q_to16_kernel(
    const __half* __restrict__ Q_in, // [T, Hq, 256]
    __half* __restrict__ Q_pad,      // [T, 16, 256]
    int T, int Hq
) {
    const int t = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x); // 0..15
    const int d = static_cast<int>(threadIdx.x); // 0..255
    if (t >= T || h >= 16) return;
    Q_pad[(static_cast<size_t>(t) * 16 + h) * 256 + d] =
        (h < Hq) ? Q_in[(static_cast<size_t>(t) * Hq + h) * 256 + d] : __float2half_rn(0.0f);
}

static __global__ __launch_bounds__(256, 4)
void nemo_unpad_o_from16_kernel(
    const __half* __restrict__ O_pad, // [T, 16, 256]
    __half* __restrict__ O_out,       // [T, Hq, 256]
    int T, int Hq
) {
    const int t = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x); // 0..Hq-1
    const int d = static_cast<int>(threadIdx.x); // 0..255
    if (t >= T || h >= Hq) return;
    O_out[(static_cast<size_t>(t) * Hq + h) * 256 + d] =
        O_pad[(static_cast<size_t>(t) * 16 + h) * 256 + d];
}


} // namespace

// ============================================================================
// Sizing & Binding Helpers (Single Source of Truth from nemochonk_ops.cuh)
// ============================================================================
size_t gdp_tree_fork_stack_bytes(int B_max, int H, int Dv, int Dk) noexcept {
    return kernels::nemochonk::gdp_tree_fork_stack_bytes(B_max, H, Dv, Dk);
}

size_t gdp_tree_commit_cache_bytes(
    int n_layers, int T_cap, int H, int d_tot, int P_hh, int Dk, int Dv
) noexcept {
    return kernels::nemochonk::gdp_tree_commit_cache_bytes<float, __nv_bfloat16>(
        n_layers, T_cap, H, d_tot, P_hh, Dk, Dv);
}

GdpTreeCommitCache gdp_tree_bind_commit_cache(
    void* ptr, int n_layers, int T_cap, int H, int d_tot, int P_hh, int Dk, int Dv
) noexcept {
    return from_kernel_commit_cache(
        kernels::nemochonk::gdp_tree_bind_commit_cache<float, __nv_bfloat16>(
            ptr, n_layers, T_cap, H, d_tot, P_hh, Dk, Dv));
}

size_t gdp_prefill_workspace_bytes(int T, int H, int Dk, int Dv, int P) noexcept {
    return kernels::nemochonk::gdp_prefill_workspace_bytes(T, H, Dk, Dv, P);
}

size_t nope_mqa_decode_scratch_bytes(int T, int Hq, int D, int n_splits) noexcept {
    return kernels::nemochonk::nope_mqa_decode_scratch_bytes(T, Hq, D, n_splits);
}

size_t nemochonk_router_workspace_bytes(int T, int E) noexcept {
    return kernels::nemochonk::nemochonk_router_workspace_bytes(T, E);
}

// ============================================================================
// Nemochonk-Ops Kernel Launchers
// ============================================================================
void nemochonk_router_topk_csr(
    const __half* X, const __half* W_gate, const float* router_biases, void* workspace,
    int32_t* raw_exp, float* raw_w, int32_t* d_U_active, int32_t* active_exp,
    int32_t* tok_offsets, int32_t* tok_ids, float* tok_weights, int32_t* tok_slot_map,
    int T, int H, int E, int K, RouterMode mode, float routed_scale, cudaStream_t stream,
    const int32_t* d_active_T, MoeRouterPrunePod prune
) {
    kernels::nemochonk::MoeRouterPrunePod kp{prune.topp, prune.min_rel_w, prune.min_k, prune.min_t};
    kernels::nemochonk::nemochonk_router_topk_csr<__half, __half>(
        X, W_gate, router_biases, workspace,
        raw_exp, raw_w, d_U_active, active_exp,
        tok_offsets, tok_ids, tok_weights, tok_slot_map,
        T, H, E, K, to_router_mode(mode), routed_scale, stream, d_active_T, kp);
}

void exl3_sticky_router_accum(
    const int32_t* topk_ids, int32_t T, int32_t top_k, int32_t n_experts,
    const int32_t* d_active_T, Exl3StickyRouterAccumPod* accum, cudaStream_t stream
) {
    static_assert(sizeof(Exl3StickyRouterAccumPod) == sizeof(kernels::nemochonk::Exl3StickyRouterAccum),
                  "Exl3StickyRouterAccumPod ABI mismatch");
    kernels::nemochonk::exl3_sticky_router_accum(
        topk_ids, T, top_k, n_experts, d_active_T,
        reinterpret_cast<kernels::nemochonk::Exl3StickyRouterAccum*>(accum), stream);
}

void latent_moe_reduce_rmsnorm(
    const __half* expert_out, const float* raw_w, const int32_t* tok_slot_map,
    const float* norm_weight, __half* y_out,
    int T, int K, int D, float eps, cudaStream_t stream,
    const int32_t* d_active_T
) {
    kernels::nemochonk::latent_moe_reduce_rmsnorm<__half, __half>(
        expert_out, raw_w, tok_slot_map, norm_weight, y_out, T, K, D, eps, stream, d_active_T);
}

void wide_residual_read_rmsnorm(
    const float* streams, const float* read_logit, const float* rmsnorm_weight,
    __half* out, int T, int H, float eps, cudaStream_t stream
) {
    kernels::nemochonk::wide_residual_read_rmsnorm<__half>(
        streams, read_logit, rmsnorm_weight, out, T, H, eps, stream);
}

void wide_residual_dual_read_rmsnorm(
    const float* streams,
    const float* read_logit_a, const float* rmsnorm_w_a, __half* out_a,
    const float* read_logit_b, const float* rmsnorm_w_b, __half* out_b,
    int T, int H, float eps, cudaStream_t stream
) {
    kernels::nemochonk::wide_residual_dual_read_rmsnorm<__half>(
        streams, read_logit_a, rmsnorm_w_a, out_a,
        read_logit_b, rmsnorm_w_b, out_b, T, H, eps, stream);
}

void wide_residual_write_then_read_rmsnorm(
    const float* streams_in, float* streams_out, const __half* update,
    const float* write_logit, const float* retention_logit,
    const float* read_logit, const float* rmsnorm_weight, __half* out,
    int T, int H, float max_forget, float eps, const __half* update_add,
    cudaStream_t stream,
    __nv_bfloat16* tap_out, const float* tap_read_logit, int tap_slot, int tap_n_taps,
    const int32_t* d_active_T
) {
    kernels::nemochonk::wide_residual_write_then_read_rmsnorm<__half, __half, __half>(
        streams_in, streams_out, update, write_logit, retention_logit,
        read_logit, rmsnorm_weight, out, T, H, max_forget, eps, update_add,
        stream, tap_out, tap_read_logit, tap_slot, tap_n_taps, nullptr, nullptr, d_active_T);
}

// PR #64 Lever N-4: Optional fused H128 (`suh` + warp H128) epilogue mode (`OPTC_NANO_FUSE_WR_HAD=1`)
void wide_residual_write_then_read_rmsnorm_had(
    const float* streams_in, float* streams_out, const __half* update,
    const float* write_logit, const float* retention_logit,
    const float* read_logit, const float* rmsnorm_weight, __half* out,
    const __half* had_suh_a, __half* out_a_had,
    int T, int H, float max_forget, float eps, const __half* update_add,
    cudaStream_t stream,
    __nv_bfloat16* tap_out, const float* tap_read_logit, int tap_slot, int tap_n_taps
) {
    kernels::nemochonk::wide_residual_write_then_read_rmsnorm<__half, __half, __half>(
        streams_in, streams_out, update, write_logit, retention_logit,
        read_logit, rmsnorm_weight, out, T, H, max_forget, eps, update_add,
        stream, tap_out, tap_read_logit, tap_slot, tap_n_taps, had_suh_a, out_a_had);
}

void wide_residual_write_then_dual_read_rmsnorm(
    const float* streams_in, float* streams_out, const __half* update,
    const float* write_logit, const float* retention_logit,
    const float* read_logit_a, const float* rmsnorm_w_a, __half* out_a,
    const float* read_logit_b, const float* rmsnorm_w_b, __half* out_b,
    int T, int H, float max_forget, float eps, const __half* update_add,
    cudaStream_t stream,
    __nv_bfloat16* tap_out, const float* tap_read_logit, int tap_slot, int tap_n_taps,
    const int32_t* d_active_T
) {
    kernels::nemochonk::wide_residual_write_then_dual_read_rmsnorm<__half, __half, __half>(
        streams_in, streams_out, update, write_logit, retention_logit,
        read_logit_a, rmsnorm_w_a, out_a, read_logit_b, rmsnorm_w_b, out_b,
        T, H, max_forget, eps, update_add,
        stream, tap_out, tap_read_logit, tap_slot, tap_n_taps, d_active_T);
}

void wide_residual_write(
    const float* streams_in, float* streams_out, const __half* update,
    const float* write_logit, const float* retention_logit,
    int T, int H, float max_forget, const __half* update_add,
    cudaStream_t stream,
    __nv_bfloat16* tap_out, const float* tap_read_logit, int tap_slot, int tap_n_taps
) {
    kernels::nemochonk::wide_residual_write<__half, __half>(
        streams_in, streams_out, update, write_logit, retention_logit,
        T, H, max_forget, update_add,
        stream, tap_out, tap_read_logit, tap_slot, tap_n_taps);
}

void small_fp16_proj_dual(
    const __half* X,
    const __half* W0, __half* Y0, int N0,
    const __half* W1, __half* Y1, int N1,
    int T, int H, cudaStream_t stream,
    const int32_t* d_active_T
) {
    kernels::nemochonk::small_fp16_proj_dual<__half, __half, __half>(
        X, W0, Y0, N0, W1, Y1, N1, T, H, stream, d_active_T);
}

void small_fp16_proj_triple(
    const __half* X,
    const __half* W0, __half* Y0, int N0,
    const __half* W1, __half* Y1, int N1,
    const __half* W2, __half* Y2, int N2,
    int T, int H, cudaStream_t stream,
    const int32_t* d_active_T
) {
    kernels::nemochonk::small_fp16_proj_triple<__half, __half, __half>(
        X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H, stream, d_active_T);
}

void gdp_causal_conv1d_silu_tree_plan(
    const __half* q_raw, const __half* k_raw, const __half* v_raw,
    const __nv_bfloat16* conv_w, const float* conv_bias,
    const __nv_bfloat16* conv_state_in, __nv_bfloat16* conv_in_cache,
    const DFlash2TreePlanDevice* d_plan,
    float* q_out, float* k_out, float* v_out,
    int T_cap, int d_q, int d_k, int d_v, cudaStream_t stream
) {
    kernels::nemochonk::gdp_causal_conv1d_silu_tree_plan<DFlash2TreePlanDevice, __half, __nv_bfloat16, __nv_bfloat16, float>(
        q_raw, k_raw, v_raw, conv_w, conv_bias, conv_state_in, conv_in_cache,
        d_plan, q_out, k_out, v_out, T_cap, d_q, d_k, d_v, stream);
}

void gdp_decode_fused_tree_plan(
    const float* q_tilde, const float* k_tilde, const float* v_tilde,
    const __half* z_gate, const __half* b_raw, const __half* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in, float* S_fork_stack,
    float* k_norm_cache, float* v_tilde_cache, float* beta_decay_cache,
    const DFlash2TreePlanDevice* d_plan,
    __half* out, int T_cap, int H, float rms_norm_eps,
    bool has_decay_lower_bound, float decay_lower_bound,
    cudaStream_t stream, bool use_cluster
) {
    kernels::nemochonk::gdp_decode_fused_tree_plan<DFlash2TreePlanDevice, float, __half, __half, float>(
        q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw, A_log, dt_bias, o_norm_w,
        S_in, S_fork_stack, k_norm_cache, v_tilde_cache, beta_decay_cache,
        d_plan, out, T_cap, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound,
        stream, use_cluster);
}

void gdp_causal_conv1d_silu_sam_ro(
    const __half* q_raw, const __half* k_raw, const __half* v_raw,
    const __nv_bfloat16* conv_w, const float* conv_bias,
    const __nv_bfloat16* conv_state_in, __nv_bfloat16* conv_in_cache,
    float* q_out, float* k_out, float* v_out,
    int T, int d_q, int d_k, int d_v, cudaStream_t stream
) {
    kernels::nemochonk::gdp_causal_conv1d_silu_sam_ro<__half, __nv_bfloat16, __nv_bfloat16, float>(
        q_raw, k_raw, v_raw, conv_w, conv_bias, conv_state_in, conv_in_cache,
        q_out, k_out, v_out, T, d_q, d_k, d_v, stream);
}

void gdp_decode_fused_sam_ro(
    const float* q_tilde, const float* k_tilde, const float* v_tilde,
    const __half* z_gate, const __half* b_raw, const __half* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in,
    float* k_norm_cache, float* v_tilde_cache, float* beta_decay_cache,
    __half* out, int T, int H, float rms_norm_eps,
    bool has_decay_lower_bound, float decay_lower_bound, cudaStream_t stream
) {
    kernels::nemochonk::gdp_decode_fused_sam_ro<float, __half, __half, float>(
        q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw, A_log, dt_bias, o_norm_w,
        S_in, k_norm_cache, v_tilde_cache, beta_decay_cache,
        out, T, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound, stream);
}

void gdp_causal_conv1d_silu(
    const __half* q_raw, const __half* k_raw, const __half* v_raw,
    const __nv_bfloat16* conv_w, const float* conv_bias,
    const __nv_bfloat16* conv_state_in, __nv_bfloat16* conv_state_out, __nv_bfloat16* conv_state_snap,
    float* q_out, float* k_out, float* v_out,
    int T, int d_q, int d_k, int d_v, cudaStream_t stream
) {
    kernels::nemochonk::gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
        q_raw, k_raw, v_raw, conv_w, conv_bias,
        conv_state_in, conv_state_out, conv_state_snap,
        q_out, k_out, v_out, T, d_q, d_k, d_v, stream);
}

void gdp_decode_fused(
    const float* q_tilde, const float* k_tilde, const float* v_tilde,
    const __half* z_gate, const __half* b_raw, const __half* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in, float* S_out, float* S_snap,
    __half* out, int T, int H, float rms_norm_eps,
    bool has_decay_lower_bound, float decay_lower_bound, cudaStream_t stream
) {
    kernels::nemochonk::gdp_decode_fused<float, __half, __half>(
        q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw, A_log, dt_bias, o_norm_w,
        S_in, S_out, S_snap, out, T, H, rms_norm_eps,
        has_decay_lower_bound, decay_lower_bound, stream);
}

void gdp_prefill_chunked(
    const float* q_tilde, const float* k_tilde, const float* v_tilde,
    const __half* z_gate, const __half* b_raw, const __half* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in, float* S_out, __half* out, void* workspace,
    int T, int H, float rms_norm_eps,
    bool has_decay_lower_bound, float decay_lower_bound, cudaStream_t stream
) {
    kernels::nemochonk::gdp_prefill_chunked<float, __half, __half>(
        q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw, A_log, dt_bias, o_norm_w,
        S_in, S_out, out, workspace, T, H, rms_norm_eps,
        has_decay_lower_bound, decay_lower_bound, stream);
}

void gdp_commit_tree_path_all_layers(
    float* const* S_live_ptrs, __nv_bfloat16* const* conv_live_ptrs,
    const GdpTreeCommitCache& cache,
    const int32_t* d_win_path, const int32_t* d_n_commit,
    int host_n_commit, cudaStream_t stream
) {
    const auto kc = to_kernel_commit_cache(cache);
    kernels::nemochonk::gdp_commit_tree_path_all_layers<float, __nv_bfloat16>(
        S_live_ptrs, conv_live_ptrs, kc, d_win_path, d_n_commit, host_n_commit, stream);
}

void gdp_commit_linear_all_layers(
    float* const* S_live_ptrs, __nv_bfloat16* const* conv_live_ptrs,
    const GdpTreeCommitCache& cache,
    const int32_t* d_n_commit, int host_n_commit, cudaStream_t stream
) {
    const auto kc = to_kernel_commit_cache(cache);
    kernels::nemochonk::gdp_commit_linear_all_layers<float, __nv_bfloat16>(
        S_live_ptrs, conv_live_ptrs, kc, d_n_commit, host_n_commit, stream);
}

void dsa_layernorm(
    const __half* x_in, const float* weight, const float* bias, __half* y_out,
    int T, int D, float eps, cudaStream_t stream
) {
    kernels::nemochonk::dsa_layernorm<__half, __half>(x_in, weight, bias, y_out, T, D, eps, stream);
}

void dsa_k_ln_quant_scatter_fp8(
    const __half* k_raw, const float* weight, const float* bias,
    uint8_t* K_idx_pages_fp8, uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, float eps, cudaStream_t stream,
    const int32_t* d_active_T
) {
    kernels::nemochonk::dsa_k_ln_quant_scatter_fp8<__half>(
        k_raw, weight, bias, K_idx_pages_fp8, K_idx_scales_ue8m0,
        page_table, pos_ids, T, eps, stream, d_active_T);
}

void dsa_knorm_scatter(
    const __half* k_raw, const float* weight, const float* bias,
    __half* K_idx_pages, const int32_t* page_table, const int32_t* pos_ids,
    int T, float eps, cudaStream_t stream,
    const int32_t* d_active_T
) {
    kernels::nemochonk::dsa_knorm_scatter<__half>(
        k_raw, weight, bias, K_idx_pages, page_table, pos_ids, T, eps, stream, d_active_T);
}

void dsa_indexer_score_and_topk_fp8(
    const __half* q_idx, const __half* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const int32_t* pos_ids,
    float* scores, int32_t* topk_indices,
    int T, int kv_len, int score_stride, int topk, float weight_scale, cudaStream_t stream
) {
    kernels::nemochonk::dsa_indexer_score_and_topk_fp8<__half, __half>(
        q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0,
        page_table, pos_ids, scores, topk_indices,
        T, kv_len, score_stride, topk, weight_scale, stream);
}

void dsa_indexer_score_fp8_tree_plan(
    const __half* q_idx, const __half* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const DFlash2TreePlanDevice* d_plan,
    float* scores, int T_cap, int max_ctx, int score_stride,
    int topk_bypass, float weight_scale, cudaStream_t stream
) {
    kernels::nemochonk::dsa_indexer_score_fp8_tree_plan<DFlash2TreePlanDevice, __half, __half>(
        q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0,
        page_table, d_plan, scores, T_cap, max_ctx, score_stride,
        topk_bypass, weight_scale, stream);
}

void dsa_topk_select_tree_plan(
    const float* scores, const DFlash2TreePlanDevice* d_plan, int32_t* topk_indices,
    int T_cap, int score_stride, int topk, bool emit_short_identity, cudaStream_t stream
) {
    kernels::nemochonk::dsa_topk_select_tree_plan<DFlash2TreePlanDevice>(
        scores, d_plan, topk_indices, T_cap, score_stride, topk, emit_short_identity, stream);
}

void dsa_indexer_score_fp8_dev_pos(
    const __half* q_idx, const __half* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const int32_t* pos_ids, float* scores,
    int T, int max_ctx, int score_stride, int topk, float weight_scale, cudaStream_t stream
) {
    kernels::nemochonk::dsa_indexer_score_fp8_dev_pos<__half, __half>(
        q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0,
        page_table, pos_ids, scores, T, max_ctx, score_stride, topk, weight_scale, stream);
}

void dsa_topk_select_dev_pos(
    const float* scores, const int32_t* pos_ids, int32_t* topk_indices,
    int T, int score_stride, int topk, cudaStream_t stream
) {
    kernels::nemochonk::dsa_topk_select_dev_pos(
        scores, pos_ids, topk_indices, T, score_stride, topk, stream);
}

void nope_mqa_kv_scatter(
    const __half* K_in, const __half* V_in,
    __half* K_pages_f16, __half* V_pages_f16,
    int8_t* K_pages_i8, int8_t* V_pages_i8,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream,
    const int32_t* d_active_T
) {
    kernels::nemochonk::nope_mqa_kv_scatter<__half>(
        K_in, V_in, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8,
        K_scales, V_scales, page_table, pos_ids, T, stream, d_active_T);
}

void nope_mqa_kv_scatter_k4v4(
    const __half* K_in, const __half* V_in,
    uint8_t* K_pages_u4, uint8_t* V_pages_u4,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream,
    const int32_t* d_active_T
) {
    kernels::nemochonk::nope_mqa_kv_scatter_k4v4<__half>(
        K_in, V_in, K_pages_u4, V_pages_u4, K_scales, V_scales,
        page_table, pos_ids, T, stream, d_active_T);
}

void nope_mqa_decode_k4v4_tree_plan(
    const __half* Q, const uint8_t* K_pages_u4, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const DFlash2TreePlanDevice* d_plan,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T_cap, int Hq, int n_splits, float scale, cudaStream_t stream
) {
    kernels::nemochonk::nope_mqa_decode_k4v4_tree_plan<DFlash2TreePlanDevice, __half, __half>(
        Q, K_pages_u4, V_pages_u4, K_scales, V_scales,
        page_table, d_plan, sparse_idx, topk, scratch, out,
        T_cap, Hq, n_splits, scale, stream);
}

void nope_mqa_decode_k4v4(
    const __half* Q, const uint8_t* K_pages_u4, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T, int Hq, int n_splits, float scale, cudaStream_t stream
) {
    kernels::nemochonk::nope_mqa_decode_k4v4<__half, __half>(
        Q, K_pages_u4, V_pages_u4, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, scratch, out,
        T, Hq, n_splits, scale, stream);
}

void nope_mqa_prefill_k4v4(
    const __half* Q, const uint8_t* K_pages_u4, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, cudaStream_t stream
) {
    kernels::nemochonk::nope_mqa_prefill_k4v4<__half, __half>(
        Q, K_pages_u4, V_pages_u4, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, out,
        T, Hq, scale, stream);
}

void nope_mqa_kv_scatter_defect(
    const __half* K_in, const __half* V_in,
    uint8_t* K_pages_u2, uint8_t* V_pages_u2,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream,
    const __half2* cb_k,
    const int32_t* d_active_T
) {
    kernels::nemochonk::nope_mqa_kv_scatter_defect<__half>(
        K_in, V_in, K_pages_u2, V_pages_u2, K_scales, V_scales,
        page_table, pos_ids, T, stream, cb_k, d_active_T);
}

void nope_mqa_decode_defect_tree_plan(
    const __half* Q, const uint8_t* K_pages_u2, const uint8_t* V_pages_u2,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const DFlash2TreePlanDevice* d_plan,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T_cap, int Hq, int n_splits, float scale, cudaStream_t stream,
    const __half2* cb_k
) {
    kernels::nemochonk::nope_mqa_decode_defect_tree_plan<DFlash2TreePlanDevice, __half, __half>(
        Q, K_pages_u2, V_pages_u2, K_scales, V_scales,
        page_table, d_plan, sparse_idx, topk, scratch, out,
        T_cap, Hq, n_splits, scale, stream, cb_k);
}

void nope_mqa_decode_defect(
    const __half* Q, const uint8_t* K_pages_u2, const uint8_t* V_pages_u2,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T, int Hq, int n_splits, float scale, cudaStream_t stream,
    const __half2* cb_k
) {
    kernels::nemochonk::nope_mqa_decode_defect<__half, __half>(
        Q, K_pages_u2, V_pages_u2, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, scratch, out,
        T, Hq, n_splits, scale, stream, cb_k);
}

void nope_mqa_prefill_defect(
    const __half* Q, const uint8_t* K_pages_u2, const uint8_t* V_pages_u2,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, cudaStream_t stream,
    const __half2* cb_k
) {
    kernels::nemochonk::nope_mqa_prefill_defect<__half, __half>(
        Q, K_pages_u2, V_pages_u2, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, out,
        T, Hq, scale, stream, cb_k);
}

void nope_mqa_kv_scatter_nvfp4(
    const __half* K_in, const __half* V_in,
    uint8_t* K_pages_nvfp4, uint8_t* V_pages_nvfp4,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream,
    const int32_t* d_active_T
) {
    kernels::nemochonk::nope_mqa_kv_scatter_nvfp4<__half>(
        K_in, V_in, K_pages_nvfp4, V_pages_nvfp4, K_scales, V_scales,
        page_table, pos_ids, T, stream, d_active_T);
}

void nope_mqa_decode_nvfp4_tree_plan(
    const __half* Q, const uint8_t* K_pages_nvfp4, const uint8_t* V_pages_nvfp4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const DFlash2TreePlanDevice* d_plan,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T_cap, int Hq, int n_splits, float scale, cudaStream_t stream
) {
    kernels::nemochonk::nope_mqa_decode_nvfp4_tree_plan<DFlash2TreePlanDevice, __half, __half>(
        Q, K_pages_nvfp4, V_pages_nvfp4, K_scales, V_scales,
        page_table, d_plan, sparse_idx, topk, scratch, out,
        T_cap, Hq, n_splits, scale, stream);
}

void nope_mqa_decode_nvfp4(
    const __half* Q, const uint8_t* K_pages_nvfp4, const uint8_t* V_pages_nvfp4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T, int Hq, int n_splits, float scale, cudaStream_t stream
) {
    kernels::nemochonk::nope_mqa_decode_nvfp4<__half, __half>(
        Q, K_pages_nvfp4, V_pages_nvfp4, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, scratch, out,
        T, Hq, n_splits, scale, stream);
}

void nope_mqa_prefill_nvfp4(
    const __half* Q, const uint8_t* K_pages_nvfp4, const uint8_t* V_pages_nvfp4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, cudaStream_t stream
) {
    kernels::nemochonk::nope_mqa_prefill_nvfp4<__half, __half>(
        Q, K_pages_nvfp4, V_pages_nvfp4, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, out,
        T, Hq, scale, stream);
}

void nope_mqa_kv_scatter_k6v4(
    const __half* K_in, const __half* V_in,
    uint8_t* K_pages_k6, uint8_t* V_pages_u4,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream,
    const int32_t* d_active_T
) {
    kernels::nemochonk::nope_mqa_kv_scatter_k6v4<__half>(
        K_in, V_in, K_pages_k6, V_pages_u4, K_scales, V_scales,
        page_table, pos_ids, T, stream, d_active_T);
}

void nope_mqa_decode_k6v4_tree_plan(
    const __half* Q, const uint8_t* K_pages_k6, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const DFlash2TreePlanDevice* d_plan,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T_cap, int Hq, int n_splits, float scale, cudaStream_t stream
) {
    kernels::nemochonk::nope_mqa_decode_k6v4_tree_plan<DFlash2TreePlanDevice, __half, __half>(
        Q, K_pages_k6, V_pages_u4, K_scales, V_scales,
        page_table, d_plan, sparse_idx, topk, scratch, out,
        T_cap, Hq, n_splits, scale, stream);
}

void nope_mqa_decode_k6v4(
    const __half* Q, const uint8_t* K_pages_k6, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T, int Hq, int n_splits, float scale, cudaStream_t stream
) {
    kernels::nemochonk::nope_mqa_decode_k6v4<__half, __half>(
        Q, K_pages_k6, V_pages_u4, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, scratch, out,
        T, Hq, n_splits, scale, stream);
}

void nope_mqa_prefill_k6v4(
    const __half* Q, const uint8_t* K_pages_k6, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, cudaStream_t stream
) {
    kernels::nemochonk::nope_mqa_prefill_k6v4<__half, __half>(
        Q, K_pages_k6, V_pages_u4, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, out,
        T, Hq, scale, stream);
}

void nope_mqa_decode_tree_plan(
    bool use_k8v8,
    const __half* Q,
    const __half* K_pages_f16, const __half* V_pages_f16,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const DFlash2TreePlanDevice* d_plan,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T_cap, int n_splits, float scale, cudaStream_t stream
) {
    if (use_k8v8) {
        kernels::nemochonk::nope_mqa_decode_tree_plan<DFlash2TreePlanDevice, true, __half, __half>(
            Q, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8,
            K_scales, V_scales, page_table, d_plan, sparse_idx, topk,
            scratch, out, T_cap, n_splits, scale, stream);
    } else {
        kernels::nemochonk::nope_mqa_decode_tree_plan<DFlash2TreePlanDevice, false, __half, __half>(
            Q, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8,
            K_scales, V_scales, page_table, d_plan, sparse_idx, topk,
            scratch, out, T_cap, n_splits, scale, stream);
    }
}

void nope_mqa_decode(
    bool use_k8v8,
    const __half* Q,
    const __half* K_pages_f16, const __half* V_pages_f16,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T, int n_splits, float scale, cudaStream_t stream
) {
    if (use_k8v8) {
        kernels::nemochonk::nope_mqa_decode<true, __half, __half>(
            Q, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8,
            K_scales, V_scales, page_table, pos_ids, sparse_idx, topk,
            scratch, out, T, n_splits, scale, stream);
    } else {
        kernels::nemochonk::nope_mqa_decode<false, __half, __half>(
            Q, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8,
            K_scales, V_scales, page_table, pos_ids, sparse_idx, topk,
            scratch, out, T, n_splits, scale, stream);
    }
}

void nope_mqa_prefill(
    bool use_k8v8,
    const __half* Q,
    const __half* K_pages_f16, const __half* V_pages_f16,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, float scale, cudaStream_t stream
) {
    if (use_k8v8) {
        kernels::nemochonk::nope_mqa_prefill<true, __half, __half>(
            Q, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8,
            K_scales, V_scales, page_table, pos_ids, sparse_idx, topk,
            out, T, scale, stream);
    } else {
        kernels::nemochonk::nope_mqa_prefill<false, __half, __half>(
            Q, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8,
            K_scales, V_scales, page_table, pos_ids, sparse_idx, topk,
            out, T, scale, stream);
    }
}

void nope_mqa_compact_tree_kv_all_layers(
    __half* const* K_pages_f16_ptrs, __half* const* V_pages_f16_ptrs,
    int8_t* const* K_pages_i8_ptrs, int8_t* const* V_pages_i8_ptrs,
    uint8_t* const* K_pages_u4_ptrs, uint8_t* const* V_pages_u4_ptrs,
    float* const* K_scales_ptrs, float* const* V_scales_ptrs,
    uint8_t* const* K_idx_pages_fp8_ptrs, uint8_t* const* K_idx_scales_ue8_ptrs,
    __half* const* K_idx_pages_f16_ptrs,
    const int32_t* page_table,
    const int32_t* d_win_path, const int32_t* d_n_commit, const int32_t* d_anchor_pos,
    int n_qsa_layers, int host_n_commit, int host_anchor_pos, cudaStream_t stream,
    int kv_u4_bytes, int kv_v_u4_bytes
) {
    kernels::nemochonk::nope_mqa_compact_tree_kv_all_layers(
        K_pages_f16_ptrs, V_pages_f16_ptrs,
        K_pages_i8_ptrs, V_pages_i8_ptrs,
        K_pages_u4_ptrs, V_pages_u4_ptrs,
        K_scales_ptrs, V_scales_ptrs,
        K_idx_pages_fp8_ptrs, K_idx_scales_ue8_ptrs, K_idx_pages_f16_ptrs,
        page_table, d_win_path, d_n_commit, d_anchor_pos,
        n_qsa_layers, host_n_commit, host_anchor_pos, stream, kv_u4_bytes, kv_v_u4_bytes);
}

void nemochonk_tree_verify_commit_and_clamp_plan(
    const int32_t* d_out_tok, const DFlash2TreePlanDevice* d_plan,
    int32_t* d_win_path, int32_t* d_emit_tokens, int32_t* d_n_commit,
    int32_t* d_next_anchor_tok, int32_t* d_pos, int32_t* d_pre_anchor_pos,
    int32_t* d_hit_eos, const int32_t* d_emitted_so_far, const int32_t* d_eos_ids,
    int num_eos, int max_emit_tokens, int max_ctx, int vocab_size, cudaStream_t stream
) {
    kernels::nemochonk::nemochonk_tree_verify_commit_and_clamp_plan<DFlash2TreePlanDevice>(
        d_out_tok, d_plan, d_win_path, d_emit_tokens, d_n_commit,
        d_next_anchor_tok, d_pos, d_pre_anchor_pos, d_hit_eos,
        d_emitted_so_far, d_eos_ids, num_eos, max_emit_tokens, max_ctx, vocab_size, stream);
}

// ============================================================================
// Local Sampler / While / Spec-While / DSA / GDP / Pad / Unpad Launchers
// ============================================================================
void launch_sample_logits(
    const float* logits, const int32_t* counts,
    const SampleParamsDevice* d_sp, const int32_t* d_use_pen,
    const int32_t* pos_ids,
    float* blk_val, int32_t* blk_idx,
    int32_t* out_tok, int32_t* out_tok_mapped,
    int T, int V, bool greedy_only, cudaStream_t stream,
    const int32_t* d_active_T
) {
    const bool has_act = (d_active_T != nullptr) && (T > 1);
    if (greedy_only) {
        if (has_act) {
            nemo_argmax_stage1_kernel<true><<<dim3(kStage1Blocks, T), 256, 0, stream>>>(
                logits, counts, d_sp, d_use_pen, blk_val, blk_idx, V, T, d_active_T);
            nemo_argmax_stage2_kernel<true><<<T, 256, 0, stream>>>(
                blk_val, blk_idx, out_tok, out_tok_mapped, T, d_active_T);
        } else {
            nemo_argmax_stage1_kernel<false><<<dim3(kStage1Blocks, T), 256, 0, stream>>>(
                logits, counts, d_sp, d_use_pen, blk_val, blk_idx, V, T, nullptr);
            nemo_argmax_stage2_kernel<false><<<T, 256, 0, stream>>>(
                blk_val, blk_idx, out_tok, out_tok_mapped, T, nullptr);
        }
    } else {
        if (has_act) {
            nemo_sample_topk_stage1_kernel<true><<<dim3(kTopkStage1Blocks, T), 256, 0, stream>>>(
                logits, counts, d_sp, d_use_pen, blk_val, blk_idx, V, T, d_active_T);
            nemo_sample_topk_stage2_kernel<true><<<T, 256, 0, stream>>>(
                blk_val, blk_idx, d_sp, pos_ids, out_tok, out_tok_mapped, T, d_active_T);
        } else {
            nemo_sample_topk_stage1_kernel<false><<<dim3(kTopkStage1Blocks, T), 256, 0, stream>>>(
                logits, counts, d_sp, d_use_pen, blk_val, blk_idx, V, T, nullptr);
            nemo_sample_topk_stage2_kernel<false><<<T, 256, 0, stream>>>(
                blk_val, blk_idx, d_sp, pos_ids, out_tok, out_tok_mapped, T, nullptr);
        }
    }
}

void launch_nemo_gpu_top_logprobs(
    const float* d_logits,
    const int32_t* d_row_indices,
    const int32_t* d_chosen_ids,
    const int32_t* d_top_ks,
    optc::GpuTokenLogprobPod* d_out,
    int n_rows,
    int vocab_size,
    size_t row_stride,
    int uniform_top_k,
    cudaStream_t stream
) {
    optc::kernels::launch_gpu_top_logprobs(
        d_logits, d_row_indices, d_chosen_ids, d_top_ks, d_out,
        n_rows, vocab_size, row_stride, uniform_top_k, stream);
}

void launch_nemo_apply_token_bitmask(
    float* d_logits,
    const uint32_t* d_bitmask,
    int vocab_size,
    cudaStream_t stream
) {
    optc::kernels::launch_apply_token_bitmask(d_logits, d_bitmask, vocab_size, stream);
}

void launch_nemo_apply_token_bitmask_batch(
    float* d_logits,
    const uint32_t* d_bitmasks,
    int n_rows,
    int vocab_size,
    size_t logit_row_stride,
    size_t mask_row_stride_words,
    const uint8_t* d_row_active,
    cudaStream_t stream
) {
    optc::kernels::launch_apply_token_bitmask_batch(
        d_logits, d_bitmasks, n_rows, vocab_size,
        logit_row_stride, mask_row_stride_words, d_row_active, stream);
}

void launch_while_init(
    WhileControlDevice* d_ctrl, SampleParamsDevice* d_sp,
    int32_t* d_tok_in, int32_t* d_pos_ids, int32_t* d_token_counts,
    SampleParamsDevice sp_val, WhileControlDevice ctrl_init,
    int32_t first_tok, int32_t first_pos, cudaStream_t stream
) {
    nemo_while_init_kernel<<<1, 32, 0, stream>>>(
        d_ctrl, d_sp, d_tok_in, d_pos_ids, d_token_counts,
        sp_val, ctrl_init, first_tok, first_pos);
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
void launch_while_epilogue(
    const int32_t* d_out_tok, int32_t* d_tok_in, int32_t* d_pos_ids,
    int32_t* d_token_counts, WhileControlDevice* d_ctrl,
    int32_t* d_out_ring_mapped, const int32_t* d_host_cancel_mapped,
    cudaGraphConditionalHandle while_handle, cudaStream_t stream
) {
    nemo_while_epilogue_kernel<<<1, 32, 0, stream>>>(
        d_out_tok, d_tok_in, d_pos_ids, d_token_counts,
        d_ctrl, d_out_ring_mapped, d_host_cancel_mapped, while_handle);
}

void launch_spec_while_init(
    SpecWhileControlDevice* d_ctrl, SampleParamsDevice* d_sp,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos, int32_t* d_use_pen,
    float* d_draft_temp, uint64_t* d_draft_seed, float* d_tree_tau,
    int32_t* d_token_counts, SampleParamsDevice sp_val, SpecWhileControlDevice ctrl_init,
    float draft_temp, uint64_t draft_seed, float tree_tau, cudaStream_t stream
) {
    nemo_spec_while_init_kernel<<<1, 32, 0, stream>>>(
        d_ctrl, d_sp, d_anchor_tok, d_anchor_pos, d_use_pen,
        d_draft_temp, d_draft_seed, d_tree_tau, d_token_counts,
        sp_val, ctrl_init, draft_temp, draft_seed, tree_tau);
}

void launch_set_dsa_cond_handles(
    const int32_t* d_pos_ptr, const int32_t* d_tree_sz,
    int T_cap, int idx_budget, DsaCondHandleArray handles, cudaStream_t stream,
    int stride_s, const int32_t* d_stride_step,
    int32_t* d_stride_prev_pos, int32_t* d_xfer_counts_to_zero
) {
    nemo_set_dsa_cond_handles_kernel<<<1, 32, 0, stream>>>(
        d_pos_ptr, d_tree_sz, T_cap, idx_budget, handles,
        stride_s, d_stride_step, d_stride_prev_pos, d_xfer_counts_to_zero);
}

void launch_stride_step_advance(
    int32_t* d_stride_step, const int32_t* d_pos_ptr, const int32_t* d_tree_sz,
    int T_cap, int idx_budget, cudaStream_t stream
) {
    if (d_stride_step == nullptr) return;
    nemo_stride_step_advance_kernel<<<1, 32, 0, stream>>>(
        d_stride_step, d_pos_ptr, d_tree_sz, T_cap, idx_budget);
}

void launch_spec_while_epilogue(
    const int32_t* d_draft_tok, const int32_t* d_pred_tok,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos, int32_t* d_token_counts,
    SpecWhileControlDevice* d_ctrl, SpecWhileIoMapped* d_io_mapped,
    cudaGraphConditionalHandle while_handle, cudaStream_t stream
) {
    nemo_spec_while_epilogue_kernel<<<1, 32, 0, stream>>>(
        d_draft_tok, d_pred_tok, d_anchor_tok, d_anchor_pos, d_token_counts,
        d_ctrl, d_io_mapped, while_handle);
}

void launch_tree_spec_while_verify_clamp_publish(
    bool use_while_handle, bool use_if_draft_handle,
    const int32_t* d_out_tok, const DFlash2TreePlanDevice* d_plan,
    int32_t* d_win_path, int32_t* d_emit_tokens, int32_t* d_n_commit,
    int32_t* d_pre_anchor_pos, int32_t* d_anchor_tok, int32_t* d_anchor_pos,
    int32_t* d_token_counts, SpecWhileControlDevice* d_ctrl, SpecWhileIoMapped* d_io_mapped,
    cudaGraphConditionalHandle while_handle, cudaGraphConditionalHandle if_draft_handle,
    cudaStream_t stream
) {
    if (use_while_handle && use_if_draft_handle) {
        kernels::nemochonk::nemo_launch_pdl(
            dim3(1), dim3(32), 0, stream,
            nemo_tree_spec_while_verify_clamp_publish_kernel<true, true>,
            d_out_tok, d_plan, d_win_path, d_emit_tokens, d_n_commit,
            d_pre_anchor_pos, d_anchor_tok, d_anchor_pos,
            d_token_counts, d_ctrl, d_io_mapped, while_handle, if_draft_handle);
    } else if (use_while_handle) {
        kernels::nemochonk::nemo_launch_pdl(
            dim3(1), dim3(32), 0, stream,
            nemo_tree_spec_while_verify_clamp_publish_kernel<true, false>,
            d_out_tok, d_plan, d_win_path, d_emit_tokens, d_n_commit,
            d_pre_anchor_pos, d_anchor_tok, d_anchor_pos,
            d_token_counts, d_ctrl, d_io_mapped, while_handle, if_draft_handle);
    } else {
        kernels::nemochonk::nemo_launch_pdl(
            dim3(1), dim3(32), 0, stream,
            nemo_tree_spec_while_verify_clamp_publish_kernel<false, false>,
            d_out_tok, d_plan, d_win_path, d_emit_tokens, d_n_commit,
            d_pre_anchor_pos, d_anchor_tok, d_anchor_pos,
            d_token_counts, d_ctrl, d_io_mapped, while_handle, if_draft_handle);
    }
}
#endif

void launch_set_verify_pos(
    const int32_t* d_anchor_pos, int32_t* d_pos_ids, int B, cudaStream_t stream
) {
    nemo_set_verify_pos_kernel<<<1, 32, 0, stream>>>(d_anchor_pos, d_pos_ids, B);
}

void launch_record_tokens(
    const int32_t* toks, int32_t* counts, int n, int V, cudaStream_t stream
) {
    nemo_record_tokens_kernel<<<1, 32, 0, stream>>>(toks, counts, n, V);
}

void launch_gdp_rollback_all_layers(
    float* const* S_live_ptrs, const float* const* S_snap_ptrs,
    __nv_bfloat16* const* conv_live_ptrs, const __nv_bfloat16* const* conv_snap_ptrs,
    const int32_t* d_acc_idx, size_t S_elems_per_layer, size_t conv_elems_per_layer,
    int num_gdp_layers, int blocks_x, cudaStream_t stream
) {
    nemo_gdp_rollback_all_layers_kernel<<<dim3(blocks_x, num_gdp_layers), 256, 0, stream>>>(
        S_live_ptrs, S_snap_ptrs, conv_live_ptrs, conv_snap_ptrs,
        d_acc_idx, S_elems_per_layer, conv_elems_per_layer, num_gdp_layers);
}

void launch_fill_iota(int32_t* dst, int n, cudaStream_t stream) {
    nemo_fill_iota_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, n);
}

void launch_embed_expand_3stream(
    const __nv_bfloat16* embed_w, const int32_t* tok_ids, float* streams,
    int T, int H, int V, cudaStream_t stream
) {
    nemo_embed_expand_3stream_kernel<<<dim3((H + 255) / 256, T), 256, 0, stream>>>(
        embed_w, tok_ids, streams, T, H, V);
}

void launch_dsa_score_dev_pos(
    const __half* q_idx, const __half* w_idx, const __half* K_idx_pages,
    const int32_t* page_table, const int32_t* pos_ids, float* scores,
    int T, int score_stride, int topk, float weight_scale, int score_ctas,
    cudaStream_t stream
) {
    nemo_dsa_score_dev_pos_kernel<<<dim3(score_ctas, T), 256, 0, stream>>>(
        q_idx, w_idx, K_idx_pages, page_table, pos_ids, scores,
        T, score_stride, topk, weight_scale);
}

void launch_dsa_topk_dev_pos(
    const float* scores, const int32_t* pos_ids, int32_t* topk_indices,
    int T, int score_stride, int topk, cudaStream_t stream
) {
    nemo_dsa_topk_dev_pos_kernel<<<T, 256, 0, stream>>>(
        scores, pos_ids, topk_indices, T, score_stride, topk);
}

void launch_pad_q_to16(
    const __half* Q_in, __half* Q_pad, int T, int Hq, cudaStream_t stream
) {
    nemo_pad_q_to16_kernel<<<dim3(16, T), 256, 0, stream>>>(Q_in, Q_pad, T, Hq);
}

void launch_unpad_o_from16(
    const __half* O_pad, __half* O_out, int T, int Hq, cudaStream_t stream
) {
    nemo_unpad_o_from16_kernel<<<dim3(Hq, T), 256, 0, stream>>>(O_pad, O_out, T, Hq);
}

// ============================================================================
// Track D3b (`A7-v2`): DeepSelect v2 8-Token Micro-Page Cold-KV + StrideKV
// ============================================================================
void launch_nemo_lerp_q_idx_fp16(
    __half* d_idx_q, const __half* d_idx_q_prev, const uint8_t* d_valid,
    int n_elems, cudaStream_t stream
) {
    kernels::nemochonk::nemo_lerp_q_idx_fp16(d_idx_q, d_idx_q_prev, d_valid, n_elems, stream);
}

void launch_nemo_save_q_idx_prev(
    const __half* d_idx_q, __half* d_idx_q_prev, uint8_t* d_valid,
    int n_elems, cudaStream_t stream
) {
    kernels::nemochonk::nemo_save_q_idx_prev(d_idx_q, d_idx_q_prev, d_valid, n_elems, stream);
}

void launch_nemo_stride_patch_self_tokens(
    int32_t* d_topk, const int32_t* d_pos_ids,
    const int32_t* d_stride_step, const int32_t* d_stride_prev_pos,
    int T_cap, int topk, int stride_s, bool force_patch, cudaStream_t stream
) {
    kernels::nemochonk::nemo_stride_patch_self_tokens(
        d_topk, d_pos_ids, nullptr, nullptr, nullptr,
        d_stride_step, d_stride_prev_pos, T_cap, topk, stride_s, /*is_tree=*/false, force_patch, stream);
}

void launch_nemo_stride_patch_self_tokens_tree_plan(
    int32_t* d_topk, const DFlash2TreePlanDevice* d_plan,
    const int32_t* d_stride_step, const int32_t* d_stride_prev_pos,
    int T_cap, int topk, int stride_s, bool force_patch, cudaStream_t stream
) {
    if (d_plan == nullptr) return;
    kernels::nemochonk::nemo_stride_patch_self_tokens(
        d_topk,
        d_plan->kv_slot, d_plan->depth, d_plan->ancestor_mask, &d_plan->size,
        d_stride_step, d_stride_prev_pos, T_cap, topk, stride_s, /*is_tree=*/true, force_patch, stream);
}

struct ColdKvV2Handle {
    struct LayerBufs {
        uint8_t*  h_kv           = nullptr;
        float*    h_sc           = nullptr;
        uint8_t*  d_host_kv_uva  = nullptr;
        float*    d_host_sc_uva  = nullptr;
        uint8_t*  d_hot_kv       = nullptr;
        float*    d_hot_sc       = nullptr;
        int32_t*  d_blk_to_slot  = nullptr;
        int32_t*  d_slot_to_blk  = nullptr;
        uint8_t*  d_slot_dirty   = nullptr;
        uint8_t*  d_slot_ref     = nullptr;
        uint32_t* d_slot_pin_gen = nullptr;
        int32_t*  d_clock_hand   = nullptr;
        uint32_t* d_cur_pin_gen  = nullptr;
        // Track D3a-3: Opt-in Tier-3 NVMe Spill per-layer CLOCK directory (nullptr/empty when disabled -> 0 B!)
        int32_t*              d_blk_to_ram_slot = nullptr;
        std::vector<int32_t>  blk_to_ram_slot;
        std::vector<int32_t>  ram_slot_to_blk;
        std::vector<uint8_t>  ram_dirty;
        std::vector<uint8_t>  ram_ref;
        std::vector<uint32_t> ram_pin_gen;
        std::vector<uint8_t>  blk_on_nvme;
        std::vector<uint64_t> ram_clean_hash_lo;
        std::vector<uint64_t> ram_clean_hash_hi;
        int32_t               ram_clock_hand  = 0;
        uint32_t              ram_cur_pin_gen = 1;
    };

    struct T3IoItem { int32_t blk; int32_t ram_slot; };
    struct T3Extent { int32_t start_blk; int32_t count; size_t item_begin; };
    static constexpr size_t kT3SectorBytes  = 4096ULL;
    static constexpr int    kT3MaxOpsPerBuf = 32;

    int  n_qsa         = 0;
    bool is_k4v4       = false;
    int  max_blocks    = 0;
    int  hot_cap       = 0;
    int  max_bs        = 1;
    int  max_topk      = 2048;
    int  io_depth      = 256;
    int  stride_s      = 1;
    int  max_scatter_T        = 64;
    int  raw_miss_cap         = 0;
    int  prefix_mirror_blocks = 0; // Solo-only GPU Prefix Mirror (`OPTC_COLD_KV_PREFIX_MIRROR=1|0`)
    kernels::deepselect::ColdKvCodecSpec codec{};

    std::vector<LayerBufs> layers;

    // Contiguous GPU Hot-LRU pools (`0` extra VRAM; enables 100% pool sharing in Row-Major `layer_prefill`!)
    uint8_t*  d_hot_kv_pool    = nullptr; // [n_qsa * hot_cap * codec.kv_blk_bytes]
    float*    d_hot_sc_pool    = nullptr; // [n_qsa * hot_cap * codec.sc_floats]

    // Shared GPU queues & v2 state
    int32_t*  d_evict_slot     = nullptr;
    int32_t*  d_evict_blk      = nullptr;
    int32_t*  d_miss_slot      = nullptr;
    int32_t*  d_miss_blk       = nullptr;
    int32_t*  d_raw_miss_idx   = nullptr;
    int32_t*  d_raw_miss_blk   = nullptr;
    int32_t*  d_xfer_counts    = nullptr; // [3]
    int32_t*  d_hot_slots      = nullptr; // [max_bs * max_topk]
    int32_t*  d_prev_hot_slots = nullptr; // [n_qsa * max_bs * max_topk]
    int32_t*  d_scatter_phys   = nullptr; // [max_scatter_T]
    float*    d_price          = nullptr; // [n_qsa]
    float*    d_delta          = nullptr; // [max_bs]
    int32_t*  d_req_bases      = nullptr; // [max_bs]
    int32_t*  d_step_idx       = nullptr; // [1]
    // Quantized Q_idx & row_lens scratch for `score_resident_fp8` & `residency_bonus`
    uint8_t*  d_q_fp8          = nullptr; // [max_bs * 4 * 128]
    float*    d_q_weff         = nullptr; // [max_bs * 4]
    int32_t*  d_row_lens       = nullptr; // [max_bs]
    int32_t*  d_dense_ids      = nullptr; // [256] for dense prefill resident check
    // Device pointer tables for Tree-DFlash2 all-layer cold8 compaction
    uint8_t** d_hot_kv_ptrs    = nullptr; // [n_qsa]
    float**   d_hot_sc_ptrs    = nullptr; // [n_qsa]
    int32_t** d_b2s_ptrs       = nullptr; // [n_qsa]
    uint8_t** d_dirty_ptrs     = nullptr; // [n_qsa]

    cudaStream_t             st_io = nullptr;
    std::vector<cudaEvent_t> ev_reqs_ready;
    std::vector<cudaEvent_t> ev_io_done;

    // Track D3a-3: Tier-3 NVMe Spill backing state (0 B when tier3_enabled == false)
    bool                  tier3_enabled         = false;
    bool                  tier3_direct_iocp     = false;
    int                   tier3_ram_blocks      = 0;
    size_t                tier3_nvme_blk_stride = kT3SectorBytes;
    uint64_t              tier3_nvme_file_bytes = 0;
    std::string           tier3_spill_file_path;
    uint8_t*              h_t3_stage[2]         = {nullptr, nullptr};
    size_t                t3_stage_buf_bytes    = 0;
    size_t                t3_stage_max_blks     = 0;
    std::vector<int32_t>  t3_vram_slot_to_blk;
    std::vector<uint8_t>  t3_vram_slot_dirty;
    std::vector<int32_t>  t3_unique_needed;
    std::vector<int32_t>  t3_dev_scratch;
    std::vector<int32_t>  t3_req_id_scratch;
    std::vector<int32_t>  t3_req_base_scratch;
    std::vector<T3IoItem> t3_evict_items;
    std::vector<T3IoItem> t3_fill_items;
    std::vector<T3Extent> t3_extents;
#ifdef _WIN32
    HANDLE                t3_file = INVALID_HANDLE_VALUE;
    HANDLE                t3_iocp = nullptr;
#else
    int                   t3_fd   = -1;
#endif

    ~ColdKvV2Handle() { destroy(); }

    static inline void hash_kv_block_128(
        const uint8_t* data, size_t bytes, uint64_t& out_lo, uint64_t& out_hi
    ) noexcept {
        uint64_t h0 = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(bytes);
        uint64_t h1 = 0xBF58476D1CE4E5B9ULL ^ (static_cast<uint64_t>(bytes) * 0x94D049BB133111EBULL);
        size_t i = 0;
        for (; i + 16 <= bytes; i += 16) {
            uint64_t w0 = 0, w1 = 0;
            std::memcpy(&w0, data + i, 8);
            std::memcpy(&w1, data + i + 8, 8);
            h0 ^= w0; h0 = (h0 ^ (h0 >> 30)) * 0xBF58476D1CE4E5B9ULL;
            h1 ^= w1; h1 = (h1 ^ (h1 >> 27)) * 0x94D049BB133111EBULL;
            h0 += h1;
        }
        for (; i < bytes; ++i) {
            h0 ^= static_cast<uint64_t>(data[i]) << ((i & 7) * 8);
            h0 *= 0x9E3779B97F4A7C15ULL;
        }
        out_lo = h0 ^ (h0 >> 31);
        out_hi = h1 ^ (h1 >> 31);
    }

    bool open_t3_backing_file(const std::filesystem::path& dir_path, uint64_t required_bytes) {
        close_t3_backing_file();
        if (required_bytes == 0 ||
            required_bytes > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) {
            return false;
        }
        static std::atomic<uint64_t> s_next_t3_id{1};
        const uint64_t id = s_next_t3_id.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
        const uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
#else
        const uint64_t pid = static_cast<uint64_t>(::getpid());
#endif
        const std::filesystem::path full_path =
            dir_path / ("nano_cold_kv_t3_" + std::to_string(pid) + "_" + std::to_string(id) + ".bin");
        tier3_spill_file_path = full_path.string();
#ifdef _WIN32
        auto try_open_win32 = [&](bool unbuffered) -> bool {
            const DWORD flags = FILE_ATTRIBUTE_TEMPORARY
                | FILE_FLAG_OVERLAPPED
                | FILE_FLAG_DELETE_ON_CLOSE
                | (unbuffered ? FILE_FLAG_NO_BUFFERING : 0u);
            HANDLE fh = CreateFileW(
                full_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr, CREATE_ALWAYS, flags, nullptr);
            if (fh == INVALID_HANDLE_VALUE) return false;
            if (unbuffered) {
                FILE_STORAGE_INFO storage_info{};
                if (GetFileInformationByHandleEx(fh, FileStorageInfo, &storage_info, sizeof(storage_info))) {
                    if (storage_info.LogicalBytesPerSector > kT3SectorBytes) {
                        CloseHandle(fh);
                        return false;
                    }
                }
            }
            DWORD bytes_ret = 0;
            (void)DeviceIoControl(fh, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &bytes_ret, nullptr);
            LARGE_INTEGER eof_li{};
            eof_li.QuadPart = static_cast<LONGLONG>(required_bytes);
            if (!SetFilePointerEx(fh, eof_li, nullptr, FILE_BEGIN) || !SetEndOfFile(fh)) {
                CloseHandle(fh);
                return false;
            }
            (void)SetFileCompletionNotificationModes(fh, FILE_SKIP_SET_EVENT_ON_HANDLE);
            HANDLE iocp = CreateIoCompletionPort(fh, nullptr, 1, 0);
            if (!iocp) {
                CloseHandle(fh);
                return false;
            }
            t3_file = fh;
            t3_iocp = iocp;
            tier3_direct_iocp = unbuffered;
            return true;
        };
        if (try_open_win32(true)) return true;
        if (try_open_win32(false)) return true;
        std::error_code ec;
        std::filesystem::remove(full_path, ec);
        tier3_spill_file_path.clear();
        return false;
#else
        int fd = ::open(tier3_spill_file_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) { tier3_spill_file_path.clear(); return false; }
        if (::ftruncate(fd, static_cast<off_t>(required_bytes)) != 0) {
            ::close(fd); ::unlink(tier3_spill_file_path.c_str());
            tier3_spill_file_path.clear();
            return false;
        }
        ::unlink(tier3_spill_file_path.c_str());
        tier3_spill_file_path.clear();
        t3_fd = fd;
        tier3_direct_iocp = false;
        return true;
#endif
    }

    void close_t3_backing_file() noexcept {
#ifdef _WIN32
        if (t3_iocp) { CloseHandle(t3_iocp); t3_iocp = nullptr; }
        if (t3_file != INVALID_HANDLE_VALUE) { CloseHandle(t3_file); t3_file = INVALID_HANDLE_VALUE; }
#else
        if (t3_fd >= 0) { ::close(t3_fd); t3_fd = -1; }
#endif
        if (!tier3_spill_file_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(std::filesystem::path(tier3_spill_file_path), ec);
            tier3_spill_file_path.clear();
        }
    }

    inline uint64_t t3_block_file_offset(int layer, int32_t blk) const noexcept {
        return (static_cast<uint64_t>(layer) * static_cast<uint64_t>(max_blocks) + static_cast<uint64_t>(blk))
            * static_cast<uint64_t>(tier3_nvme_blk_stride);
    }

    void build_t3_extents(const std::vector<T3IoItem>& sorted_items) {
        t3_extents.clear();
        const size_t n = sorted_items.size();
        const size_t max_ext_blks = std::max<size_t>(1ULL, t3_stage_max_blks);
        size_t i = 0;
        while (i < n) {
            const int32_t start_blk = sorted_items[i].blk;
            size_t j = i + 1;
            while (j < n && (j - i) < max_ext_blks &&
                   sorted_items[j].blk == start_blk + static_cast<int32_t>(j - i)) {
                ++j;
            }
            t3_extents.push_back(T3Extent{start_blk, static_cast<int32_t>(j - i), i});
            i = j;
        }
    }

    bool t3_nvme_write_batch(int layer, const std::vector<T3IoItem>& sorted_items) {
        if (sorted_items.empty()) return true;
        build_t3_extents(sorted_items);
        const auto& ls = layers[static_cast<size_t>(layer)];
        const size_t blk_kv_b = static_cast<size_t>(codec.kv_blk_bytes);
        const size_t stride = tier3_nvme_blk_stride;
#ifdef _WIN32
        if (t3_file == INVALID_HANDLE_VALUE || t3_iocp == nullptr) return false;
        struct T3Op { OVERLAPPED ov{}; int buf_idx = 0; DWORD expected_bytes = 0; };
        T3Op ops[2][kT3MaxOpsPerBuf];
        int in_flight[2] = {0, 0};
        bool had_err = false;
        auto drain_until = [&](int target_buf, bool drain_all) {
            OVERLAPPED_ENTRY ents[kT3MaxOpsPerBuf * 2];
            while ((drain_all ? (in_flight[0] + in_flight[1]) : in_flight[target_buf]) > 0) {
                ULONG removed = 0;
                if (!GetQueuedCompletionStatusEx(t3_iocp, ents, static_cast<ULONG>(kT3MaxOpsPerBuf * 2), &removed, 5000, FALSE)) {
                    const DWORD err = GetLastError();
                    if (err == WAIT_TIMEOUT) continue;
                    had_err = true;
                    break;
                }
                for (ULONG c = 0; c < removed; ++c) {
                    auto* op = reinterpret_cast<T3Op*>(ents[c].lpOverlapped);
                    if (op && (op->buf_idx == 0 || op->buf_idx == 1)) --in_flight[op->buf_idx];
                    if (static_cast<uint32_t>(ents[c].Internal) != 0u || !op ||
                        ents[c].dwNumberOfBytesTransferred != op->expected_bytes) {
                        had_err = true;
                    }
                }
            }
        };
        size_t ext_cursor = 0;
        int cur_buf = 0;
        while (ext_cursor < t3_extents.size() && !had_err) {
            drain_until(cur_buf, false);
            if (had_err) break;
            uint8_t* stage_base = h_t3_stage[cur_buf];
            size_t used_blks = 0;
            int n_ops = 0;
            while (ext_cursor < t3_extents.size() && n_ops < kT3MaxOpsPerBuf) {
                const auto& ext = t3_extents[ext_cursor];
                if (used_blks > 0 && (used_blks + static_cast<size_t>(ext.count)) > t3_stage_max_blks) break;
                uint8_t* dst = stage_base + used_blks * stride;
                for (int k = 0; k < ext.count; ++k) {
                    const auto& it = sorted_items[ext.item_begin + static_cast<size_t>(k)];
                    uint8_t* slot_dst = dst + static_cast<size_t>(k) * stride;
                    std::memcpy(slot_dst, ls.h_kv + static_cast<size_t>(it.ram_slot) * blk_kv_b, blk_kv_b);
                    if (stride > blk_kv_b) std::memset(slot_dst + blk_kv_b, 0, stride - blk_kv_b);
                }
                const uint64_t foff = t3_block_file_offset(layer, ext.start_blk);
                const DWORD io_bytes = static_cast<DWORD>(static_cast<size_t>(ext.count) * stride);
                auto& op = ops[cur_buf][n_ops];
                std::memset(&op.ov, 0, sizeof(OVERLAPPED));
                op.ov.Offset = static_cast<DWORD>(foff & 0xFFFFFFFFULL);
                op.ov.OffsetHigh = static_cast<DWORD>(foff >> 32);
                op.buf_idx = cur_buf;
                op.expected_bytes = io_bytes;
                DWORD written = 0;
                if (!WriteFile(t3_file, dst, io_bytes, &written, &op.ov) && GetLastError() != ERROR_IO_PENDING) {
                    had_err = true; break;
                }
                ++in_flight[cur_buf]; ++n_ops; used_blks += static_cast<size_t>(ext.count); ++ext_cursor;
            }
            cur_buf ^= 1;
        }
        if (had_err && (in_flight[0] + in_flight[1]) > 0) CancelIoEx(t3_file, nullptr);
        drain_until(0, true);
        return !had_err;
#else
        if (t3_fd < 0) return false;
        uint8_t* stage_base = h_t3_stage[0];
        for (const auto& ext : t3_extents) {
            for (int k = 0; k < ext.count; ++k) {
                const auto& it = sorted_items[ext.item_begin + static_cast<size_t>(k)];
                uint8_t* slot_dst = stage_base + static_cast<size_t>(k) * stride;
                std::memcpy(slot_dst, ls.h_kv + static_cast<size_t>(it.ram_slot) * blk_kv_b, blk_kv_b);
                if (stride > blk_kv_b) std::memset(slot_dst + blk_kv_b, 0, stride - blk_kv_b);
            }
            const uint64_t foff = t3_block_file_offset(layer, ext.start_blk);
            const size_t total_bytes = static_cast<size_t>(ext.count) * stride;
            size_t done = 0;
            while (done < total_bytes) {
                const ssize_t w = ::pwrite(t3_fd, stage_base + done, total_bytes - done, static_cast<off_t>(foff + done));
                if (w < 0) { if (errno == EINTR) continue; return false; }
                if (w == 0) return false;
                done += static_cast<size_t>(w);
            }
        }
        return true;
#endif
    }

    bool t3_nvme_read_batch(int layer, const std::vector<T3IoItem>& sorted_items) {
        if (sorted_items.empty()) return true;
        build_t3_extents(sorted_items);
        auto& ls = layers[static_cast<size_t>(layer)];
        const size_t blk_kv_b = static_cast<size_t>(codec.kv_blk_bytes);
        const size_t stride = tier3_nvme_blk_stride;
#ifdef _WIN32
        if (t3_file == INVALID_HANDLE_VALUE || t3_iocp == nullptr) return false;
        struct T3Op { OVERLAPPED ov{}; int buf_idx = 0; DWORD expected_bytes = 0; size_t ext_idx = 0; size_t stage_off = 0; };
        T3Op ops[2][kT3MaxOpsPerBuf];
        int in_flight[2] = {0, 0};
        bool had_err = false;
        auto unpack_ext = [&](const T3Op& op) {
            const auto& ext = t3_extents[op.ext_idx];
            const uint8_t* src_base = h_t3_stage[op.buf_idx] + op.stage_off;
            for (int k = 0; k < ext.count; ++k) {
                const auto& it = sorted_items[ext.item_begin + static_cast<size_t>(k)];
                std::memcpy(ls.h_kv + static_cast<size_t>(it.ram_slot) * blk_kv_b,
                            src_base + static_cast<size_t>(k) * stride, blk_kv_b);
            }
        };
        auto drain_until = [&](int target_buf, bool drain_all) {
            OVERLAPPED_ENTRY ents[kT3MaxOpsPerBuf * 2];
            while ((drain_all ? (in_flight[0] + in_flight[1]) : in_flight[target_buf]) > 0) {
                ULONG removed = 0;
                if (!GetQueuedCompletionStatusEx(t3_iocp, ents, static_cast<ULONG>(kT3MaxOpsPerBuf * 2), &removed, 5000, FALSE)) {
                    const DWORD err = GetLastError();
                    if (err == WAIT_TIMEOUT) continue;
                    had_err = true;
                    break;
                }
                for (ULONG c = 0; c < removed; ++c) {
                    auto* op = reinterpret_cast<T3Op*>(ents[c].lpOverlapped);
                    if (op && (op->buf_idx == 0 || op->buf_idx == 1)) --in_flight[op->buf_idx];
                    if (static_cast<uint32_t>(ents[c].Internal) != 0u || !op ||
                        ents[c].dwNumberOfBytesTransferred != op->expected_bytes) {
                        had_err = true;
                    } else if (!had_err) {
                        unpack_ext(*op);
                    }
                }
            }
        };
        size_t ext_cursor = 0;
        int cur_buf = 0;
        while (ext_cursor < t3_extents.size() && !had_err) {
            drain_until(cur_buf, false);
            if (had_err) break;
            uint8_t* stage_base = h_t3_stage[cur_buf];
            size_t used_blks = 0;
            int n_ops = 0;
            while (ext_cursor < t3_extents.size() && n_ops < kT3MaxOpsPerBuf) {
                const auto& ext = t3_extents[ext_cursor];
                if (used_blks > 0 && (used_blks + static_cast<size_t>(ext.count)) > t3_stage_max_blks) break;
                const size_t stage_off = used_blks * stride;
                const uint64_t foff = t3_block_file_offset(layer, ext.start_blk);
                const DWORD io_bytes = static_cast<DWORD>(static_cast<size_t>(ext.count) * stride);
                auto& op = ops[cur_buf][n_ops];
                std::memset(&op.ov, 0, sizeof(OVERLAPPED));
                op.ov.Offset = static_cast<DWORD>(foff & 0xFFFFFFFFULL);
                op.ov.OffsetHigh = static_cast<DWORD>(foff >> 32);
                op.buf_idx = cur_buf; op.expected_bytes = io_bytes;
                op.ext_idx = ext_cursor; op.stage_off = stage_off;
                DWORD got = 0;
                if (!ReadFile(t3_file, stage_base + stage_off, io_bytes, &got, &op.ov) && GetLastError() != ERROR_IO_PENDING) {
                    had_err = true; break;
                }
                ++in_flight[cur_buf]; ++n_ops; used_blks += static_cast<size_t>(ext.count); ++ext_cursor;
            }
            cur_buf ^= 1;
        }
        if (had_err && (in_flight[0] + in_flight[1]) > 0) CancelIoEx(t3_file, nullptr);
        drain_until(0, true);
        return !had_err;
#else
        if (t3_fd < 0) return false;
        uint8_t* stage_base = h_t3_stage[0];
        for (const auto& ext : t3_extents) {
            const uint64_t foff = t3_block_file_offset(layer, ext.start_blk);
            const size_t total_bytes = static_cast<size_t>(ext.count) * stride;
            size_t done = 0;
            while (done < total_bytes) {
                const ssize_t r = ::pread(t3_fd, stage_base + done, total_bytes - done, static_cast<off_t>(foff + done));
                if (r < 0) { if (errno == EINTR) continue; return false; }
                if (r == 0) return false;
                done += static_cast<size_t>(r);
            }
            for (int k = 0; k < ext.count; ++k) {
                const auto& it = sorted_items[ext.item_begin + static_cast<size_t>(k)];
                std::memcpy(ls.h_kv + static_cast<size_t>(it.ram_slot) * blk_kv_b,
                            stage_base + static_cast<size_t>(k) * stride, blk_kv_b);
            }
        }
        return true;
#endif
    }

    bool stage_tier3_blocks(int layer, const int32_t* host_needed_blks, int count, cudaStream_t stream) {
        if (!tier3_enabled || count <= 0 || host_needed_blks == nullptr) return true;
        if (layer < 0 || layer >= n_qsa) return false;
        auto& ls = layers[static_cast<size_t>(layer)];
        const size_t blk_kv_b = static_cast<size_t>(codec.kv_blk_bytes);
        uint32_t pin_gen = ls.ram_cur_pin_gen + 1u;
        if (pin_gen == 0u) {
            std::fill(ls.ram_pin_gen.begin(), ls.ram_pin_gen.end(), 0u);
            pin_gen = 1u;
        }
        ls.ram_cur_pin_gen = pin_gen;

        t3_unique_needed.clear();
        for (int i = 0; i < count; ++i) {
            const int32_t b = host_needed_blks[i];
            if (b < 0 || b >= max_blocks) continue;
            const int32_t rs = ls.blk_to_ram_slot[static_cast<size_t>(b)];
            if (rs >= 0) {
                if (ls.ram_pin_gen[static_cast<size_t>(rs)] != pin_gen) {
                    ls.ram_pin_gen[static_cast<size_t>(rs)] = pin_gen;
                    ls.ram_ref[static_cast<size_t>(rs)] = 1;
                }
            } else {
                t3_unique_needed.push_back(b);
            }
        }
        if (t3_unique_needed.empty()) return true;

        std::sort(t3_unique_needed.begin(), t3_unique_needed.end());
        t3_unique_needed.erase(std::unique(t3_unique_needed.begin(), t3_unique_needed.end()), t3_unique_needed.end());

        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (st_io != nullptr && st_io != stream && cudaStreamSynchronize(st_io) != cudaSuccess) return false;

        if (cudaMemcpy(t3_vram_slot_to_blk.data(), ls.d_slot_to_blk,
                       static_cast<size_t>(hot_cap) * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(t3_vram_slot_dirty.data(), ls.d_slot_dirty,
                       static_cast<size_t>(hot_cap) * sizeof(uint8_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        for (int s = 0; s < hot_cap; ++s) {
            const int32_t vblk = t3_vram_slot_to_blk[static_cast<size_t>(s)];
            if (vblk >= 0 && vblk < max_blocks) {
                const int32_t rs = ls.blk_to_ram_slot[static_cast<size_t>(vblk)];
                if (rs >= 0) {
                    ls.ram_pin_gen[static_cast<size_t>(rs)] = pin_gen;
                    ls.ram_ref[static_cast<size_t>(rs)] = 1;
                    if (t3_vram_slot_dirty[static_cast<size_t>(s)] != 0) ls.ram_dirty[static_cast<size_t>(rs)] = 1;
                }
            }
        }

        size_t unpinned = 0;
        for (int s = 0; s < tier3_ram_blocks; ++s) {
            if (ls.ram_pin_gen[static_cast<size_t>(s)] != pin_gen) ++unpinned;
        }
        if (unpinned < t3_unique_needed.size()) return false;

        auto pick_victim = [&]() -> int32_t {
            int hand = (ls.ram_clock_hand >= 0 && ls.ram_clock_hand < tier3_ram_blocks) ? ls.ram_clock_hand : 0;
            for (int step = 0; step < tier3_ram_blocks; ++step) {
                const int s = (hand + step) % tier3_ram_blocks;
                if (ls.ram_pin_gen[static_cast<size_t>(s)] != pin_gen && ls.ram_slot_to_blk[static_cast<size_t>(s)] < 0) {
                    ls.ram_clock_hand = (s + 1 < tier3_ram_blocks) ? (s + 1) : 0;
                    return s;
                }
            }
            for (int pass = 0; pass < 2; ++pass) {
                for (int step = 0; step < tier3_ram_blocks; ++step) {
                    const int s = hand;
                    hand = (hand + 1 < tier3_ram_blocks) ? (hand + 1) : 0;
                    if (ls.ram_pin_gen[static_cast<size_t>(s)] == pin_gen) continue;
                    if (pass == 0 && ls.ram_ref[static_cast<size_t>(s)] != 0) { ls.ram_ref[static_cast<size_t>(s)] = 0; continue; }
                    ls.ram_clock_hand = hand;
                    return s;
                }
            }
            ls.ram_clock_hand = hand;
            return -1;
        };

        t3_evict_items.clear();
        t3_fill_items.clear();
        struct Undo { int32_t vic, old_blk, new_blk; uint8_t old_dirty, old_ref; uint32_t old_pin; bool is_fill; };
        const int saved_hand = ls.ram_clock_hand;
        std::vector<Undo> undo_log;
        undo_log.reserve(t3_unique_needed.size());

        auto rollback = [&](bool clobbered) {
            for (auto it = undo_log.rbegin(); it != undo_log.rend(); ++it) {
                ls.blk_to_ram_slot[static_cast<size_t>(it->new_blk)] = -1;
                if (clobbered && it->is_fill) {
                    ls.ram_slot_to_blk[static_cast<size_t>(it->vic)] = -1;
                    ls.ram_dirty[static_cast<size_t>(it->vic)] = 0;
                    ls.ram_ref[static_cast<size_t>(it->vic)] = 0;
                    ls.ram_pin_gen[static_cast<size_t>(it->vic)] = 0;
                } else {
                    ls.ram_slot_to_blk[static_cast<size_t>(it->vic)] = it->old_blk;
                    if (it->old_blk >= 0) ls.blk_to_ram_slot[static_cast<size_t>(it->old_blk)] = it->vic;
                    ls.ram_dirty[static_cast<size_t>(it->vic)] = it->old_dirty;
                    ls.ram_ref[static_cast<size_t>(it->vic)] = it->old_ref;
                    ls.ram_pin_gen[static_cast<size_t>(it->vic)] = it->old_pin;
                }
            }
            ls.ram_clock_hand = saved_hand;
        };

        for (const int32_t blk : t3_unique_needed) {
            const int32_t vic = pick_victim();
            if (vic < 0) { rollback(false); return false; }
            const int32_t old_blk = ls.ram_slot_to_blk[static_cast<size_t>(vic)];
            const bool is_fill = (ls.blk_on_nvme[static_cast<size_t>(blk)] != 0);
            undo_log.push_back(Undo{vic, old_blk, blk, ls.ram_dirty[static_cast<size_t>(vic)],
                                    ls.ram_ref[static_cast<size_t>(vic)], ls.ram_pin_gen[static_cast<size_t>(vic)], is_fill});
            ls.ram_pin_gen[static_cast<size_t>(vic)] = pin_gen;
            if (old_blk >= 0) {
                bool need_wb = (ls.ram_dirty[static_cast<size_t>(vic)] != 0) || (ls.blk_on_nvme[static_cast<size_t>(old_blk)] == 0);
                if (!need_wb) {
                    uint64_t hlo = 0, hhi = 0;
                    hash_kv_block_128(ls.h_kv + static_cast<size_t>(vic) * blk_kv_b, blk_kv_b, hlo, hhi);
                    if (hlo != ls.ram_clean_hash_lo[static_cast<size_t>(vic)] ||
                        hhi != ls.ram_clean_hash_hi[static_cast<size_t>(vic)]) {
                        need_wb = true;
                    }
                }
                if (need_wb) t3_evict_items.push_back(T3IoItem{old_blk, vic});
                ls.blk_to_ram_slot[static_cast<size_t>(old_blk)] = -1;
            }
            ls.ram_slot_to_blk[static_cast<size_t>(vic)] = blk;
            ls.blk_to_ram_slot[static_cast<size_t>(blk)] = vic;
            ls.ram_ref[static_cast<size_t>(vic)] = 1;
            if (is_fill) {
                t3_fill_items.push_back(T3IoItem{blk, vic});
                ls.ram_dirty[static_cast<size_t>(vic)] = 0;
            } else {
                ls.ram_dirty[static_cast<size_t>(vic)] = 1;
            }
        }

        if (!t3_evict_items.empty()) {
            std::sort(t3_evict_items.begin(), t3_evict_items.end(),
                      [](const T3IoItem& a, const T3IoItem& b) { return a.blk < b.blk; });
            if (!t3_nvme_write_batch(layer, t3_evict_items)) { rollback(false); return false; }
            for (const auto& it : t3_evict_items) ls.blk_on_nvme[static_cast<size_t>(it.blk)] = 1;
        }
        if (!t3_fill_items.empty()) {
            std::sort(t3_fill_items.begin(), t3_fill_items.end(),
                      [](const T3IoItem& a, const T3IoItem& b) { return a.blk < b.blk; });
            if (!t3_nvme_read_batch(layer, t3_fill_items)) {
                rollback(true);
                (void)cudaMemcpyAsync(ls.d_blk_to_ram_slot, ls.blk_to_ram_slot.data(),
                                      static_cast<size_t>(max_blocks) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream);
                return false;
            }
            for (const auto& it : t3_fill_items) {
                uint64_t hlo = 0, hhi = 0;
                hash_kv_block_128(ls.h_kv + static_cast<size_t>(it.ram_slot) * blk_kv_b, blk_kv_b, hlo, hhi);
                ls.ram_clean_hash_lo[static_cast<size_t>(it.ram_slot)] = hlo;
                ls.ram_clean_hash_hi[static_cast<size_t>(it.ram_slot)] = hhi;
            }
        }
        if (cudaMemcpyAsync(ls.d_blk_to_ram_slot, ls.blk_to_ram_slot.data(),
                            static_cast<size_t>(max_blocks) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            rollback(!t3_fill_items.empty());
            (void)cudaMemcpyAsync(ls.d_blk_to_ram_slot, ls.blk_to_ram_slot.data(),
                                  static_cast<size_t>(max_blocks) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream);
            return false;
        }
        return true;
    }

    void destroy() noexcept {
        if (st_io) (void)cudaStreamSynchronize(st_io);
        for (auto& ls : layers) {
            if (ls.h_kv)           { cudaFreeHost(ls.h_kv);       ls.h_kv = nullptr; }
            if (ls.h_sc)           { cudaFreeHost(ls.h_sc);       ls.h_sc = nullptr; }
            ls.d_hot_kv = nullptr; // Owned by d_hot_kv_pool
            ls.d_hot_sc = nullptr; // Owned by d_hot_sc_pool
            if (ls.d_blk_to_slot)     { cudaFree(ls.d_blk_to_slot);     ls.d_blk_to_slot = nullptr; }
            if (ls.d_slot_to_blk)     { cudaFree(ls.d_slot_to_blk);     ls.d_slot_to_blk = nullptr; }
            if (ls.d_slot_dirty)      { cudaFree(ls.d_slot_dirty);      ls.d_slot_dirty = nullptr; }
            if (ls.d_slot_ref)        { cudaFree(ls.d_slot_ref);        ls.d_slot_ref = nullptr; }
            if (ls.d_slot_pin_gen)    { cudaFree(ls.d_slot_pin_gen);    ls.d_slot_pin_gen = nullptr; }
            if (ls.d_clock_hand)      { cudaFree(ls.d_clock_hand);      ls.d_clock_hand = nullptr; }
            if (ls.d_cur_pin_gen)     { cudaFree(ls.d_cur_pin_gen);     ls.d_cur_pin_gen = nullptr; }
            if (ls.d_blk_to_ram_slot) { cudaFree(ls.d_blk_to_ram_slot); ls.d_blk_to_ram_slot = nullptr; }
        }
        layers.clear();
        if (h_t3_stage[0]) { cudaFreeHost(h_t3_stage[0]); h_t3_stage[0] = nullptr; }
        if (h_t3_stage[1]) { cudaFreeHost(h_t3_stage[1]); h_t3_stage[1] = nullptr; }
        t3_stage_buf_bytes = 0;
        t3_stage_max_blks  = 0;
        close_t3_backing_file();
        tier3_enabled = false;
        tier3_direct_iocp = false;
        tier3_ram_blocks = 0;
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_hot_kv_pool); cf(d_hot_sc_pool);
        cf(d_evict_slot); cf(d_evict_blk); cf(d_miss_slot); cf(d_miss_blk);
        cf(d_raw_miss_idx); cf(d_raw_miss_blk); cf(d_xfer_counts);
        cf(d_hot_slots); cf(d_prev_hot_slots); cf(d_scatter_phys);
        cf(d_price); cf(d_delta); cf(d_req_bases); cf(d_step_idx);
        cf(d_q_fp8); cf(d_q_weff); cf(d_row_lens); cf(d_dense_ids);
        cf(d_hot_kv_ptrs); cf(d_hot_sc_ptrs); cf(d_b2s_ptrs); cf(d_dirty_ptrs);
        for (auto& e : ev_reqs_ready) if (e) { cudaEventDestroy(e); e = nullptr; }
        for (auto& e : ev_io_done)    if (e) { cudaEventDestroy(e); e = nullptr; }
        ev_reqs_ready.clear();
        ev_io_done.clear();
        if (st_io) { cudaStreamDestroy(st_io); st_io = nullptr; }
        prefix_mirror_blocks = 0;
    }

    kernels::deepselect::DeepSelectV2LayerDesc make_desc(int qi) const noexcept {
        const auto& ls = layers[static_cast<size_t>(qi)];
        int32_t* prev_layer_slots = (d_prev_hot_slots != nullptr)
            ? (d_prev_hot_slots + static_cast<size_t>(qi) * static_cast<size_t>(max_bs) * static_cast<size_t>(max_topk))
            : nullptr;
        return kernels::deepselect::DeepSelectV2LayerDesc{
            ls.d_hot_kv, ls.d_hot_sc, ls.d_host_kv_uva, ls.d_host_sc_uva,
            ls.d_blk_to_slot, ls.d_slot_to_blk, ls.d_slot_dirty, ls.d_slot_ref,
            ls.d_slot_pin_gen, ls.d_clock_hand, ls.d_cur_pin_gen,
            d_evict_slot, d_evict_blk, d_miss_slot, d_miss_blk,
            d_raw_miss_idx, d_raw_miss_blk, d_xfer_counts,
            d_req_bases, d_price, prev_layer_slots, d_step_idx,
            max_blocks, hot_cap, codec.Hkv, raw_miss_cap,
            codec.kv_blk_bytes, codec.sc_floats, codec.blk_shift, codec.tok_shift, codec.page_shift,
            qi, io_depth, stride_s,
            ls.d_blk_to_ram_slot,
            (max_bs <= 1) ? prefix_mirror_blocks : 0
        };
    }
};

ColdKvV2Handle* create_cold_kv_v2(
    int n_qsa_layers, bool is_k4v4, int total_logical_blocks, int hot_blocks_per_layer,
    int max_bs, int max_topk, int io_depth, int stride_s, int max_scatter_T,
    size_t* out_vram_bytes, size_t* out_host_bytes,
    const ColdKvTier3Params* tier3
) {
    using namespace kernels::deepselect;
    if (n_qsa_layers <= 0 || total_logical_blocks <= 0) return nullptr;
    auto* h = new ColdKvV2Handle{};
    try {
        h->codec = get_cold_kv_codec_spec(
            is_k4v4 ? ColdKvCodec::NANO_K4V4_8TOK_H1 : ColdKvCodec::NANO_K8V8_8TOK_H1);
        const int page_blks = 1 << h->codec.page_shift; // 64
        h->n_qsa         = n_qsa_layers;
        h->is_k4v4       = is_k4v4;
        h->max_blocks    = total_logical_blocks;
        h->hot_cap       = std::max(page_blks, ((hot_blocks_per_layer + page_blks - 1) / page_blks) * page_blks);
        h->max_bs        = std::max(1, std::min(max_bs, kMaxBatchV2));
        h->max_topk      = std::max(1, max_topk);
        h->io_depth      = std::max(2, io_depth);
        h->stride_s      = std::max(1, stride_s);
        h->max_scatter_T        = std::max(64, max_scatter_T);
        h->raw_miss_cap         = std::max(h->hot_cap, h->max_bs * h->max_topk);
        h->prefix_mirror_blocks = resolve_prefix_mirror_blocks_from_env(
            h->max_bs, h->hot_cap, h->max_blocks, h->codec.tok_shift);

        const size_t blk_kv_b       = static_cast<size_t>(h->codec.kv_blk_bytes);
        const size_t blk_sc_f       = static_cast<size_t>(h->codec.sc_floats);
        int kv_ram_blocks = h->max_blocks;

        // Track D3a-3: Optional Tier-3 NVMe Spill initialization (0 B extra when disabled!)
        if (tier3 != nullptr && tier3->enabled && tier3->spill_dir != nullptr && tier3->spill_dir[0] != '\0') {
            const size_t per_ram_blk_all = static_cast<size_t>(n_qsa_layers) * blk_kv_b;
            const size_t budget_ram_blks = (per_ram_blk_all > 0 && tier3->ram_budget_bytes >= per_ram_blk_all)
                ? (tier3->ram_budget_bytes / per_ram_blk_all) : 0ULL;
            const int capped_ram_blks = static_cast<int>(
                std::min<size_t>(static_cast<size_t>(h->max_blocks), budget_ram_blks));
            const size_t nvme_stride = ((blk_kv_b + ColdKvV2Handle::kT3SectorBytes - 1ULL) /
                                        ColdKvV2Handle::kT3SectorBytes) * ColdKvV2Handle::kT3SectorBytes;
            const uint64_t req_nvme_bytes = static_cast<uint64_t>(n_qsa_layers) *
                                            static_cast<uint64_t>(h->max_blocks) *
                                            static_cast<uint64_t>(nvme_stride);
            std::error_code ec;
            std::filesystem::path dir_path(tier3->spill_dir);
            const bool dir_ok = std::filesystem::exists(dir_path, ec)
                ? std::filesystem::is_directory(dir_path, ec)
                : (std::filesystem::create_directories(dir_path, ec) && !ec);
            if (dir_ok && capped_ram_blks >= h->hot_cap + 16 &&
                tier3->nvme_budget_bytes >= req_nvme_bytes && req_nvme_bytes > 0) {
                h->tier3_enabled         = true;
                h->tier3_ram_blocks      = capped_ram_blks;
                h->tier3_nvme_blk_stride = nvme_stride;
                h->tier3_nvme_file_bytes = req_nvme_bytes;
                kv_ram_blocks            = capped_ram_blks;
                if (!h->open_t3_backing_file(dir_path, req_nvme_bytes)) {
                    throw std::runtime_error("create_cold_kv_v2: failed to open Tier-3 NVMe spill file");
                }
                const size_t clamped_mb = std::min<size_t>(tier3->staging_mb > 0 ? tier3->staging_mb : 16ULL, 128ULL);
                size_t per_buf = std::max<size_t>(nvme_stride, (((clamped_mb << 20) / 2ULL) / nvme_stride) * nvme_stride);
                per_buf = std::min<size_t>(per_buf, 64ULL << 20);
                per_buf = std::max<size_t>(nvme_stride, (per_buf / nvme_stride) * nvme_stride);
                h->t3_stage_buf_bytes = per_buf;
                h->t3_stage_max_blks  = per_buf / nvme_stride;
                if (cudaHostAlloc(&h->h_t3_stage[0], per_buf, cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc(&h->h_t3_stage[1], per_buf, cudaHostAllocDefault) != cudaSuccess) {
                    throw std::runtime_error("create_cold_kv_v2: cudaHostAlloc failed for Tier-3 staging");
                }
                h->t3_vram_slot_to_blk.resize(static_cast<size_t>(h->hot_cap), -1);
                h->t3_vram_slot_dirty.resize(static_cast<size_t>(h->hot_cap), 0);
                h->t3_unique_needed.reserve(static_cast<size_t>(capped_ram_blks));
                h->t3_evict_items.reserve(static_cast<size_t>(capped_ram_blks));
                h->t3_fill_items.reserve(static_cast<size_t>(capped_ram_blks));
                h->t3_extents.reserve(static_cast<size_t>(capped_ram_blks));
            } else {
                std::fprintf(stderr,
                    "[nemochonk] Warning: Cold-KV Tier-3 config invalid/insufficient (ram_blks=%d, hot=%d, nvme_req=%.2f GiB, nvme_cap=%.2f GiB); falling back to Tier-2 RAM.\n",
                    capped_ram_blks, h->hot_cap,
                    static_cast<double>(req_nvme_bytes) / 1073741824.0,
                    static_cast<double>(tier3->nvme_budget_bytes) / 1073741824.0);
            }
        }

        size_t vram_b = 0ULL;
        size_t host_b = h->tier3_enabled ? (2ULL * h->t3_stage_buf_bytes) : 0ULL;
        auto alloc_dev = [&]<typename T>(T*& ptr, size_t count) {
            const size_t bytes = count * sizeof(T);
            if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
                throw std::runtime_error("create_cold_kv_v2: cudaMalloc failed");
            }
            vram_b += bytes;
        };

        h->layers.resize(static_cast<size_t>(n_qsa_layers));
        std::vector<uint8_t*> h_kv_ptrs(static_cast<size_t>(n_qsa_layers));
        std::vector<float*>   h_sc_ptrs(static_cast<size_t>(n_qsa_layers));
        std::vector<int32_t*> h_b2s_ptrs(static_cast<size_t>(n_qsa_layers));
        std::vector<uint8_t*> h_dirty_ptrs(static_cast<size_t>(n_qsa_layers));

        const size_t layer_kv_bytes = static_cast<size_t>(h->hot_cap) * blk_kv_b;
        const size_t layer_sc_elems = static_cast<size_t>(h->hot_cap) * blk_sc_f;

        // Allocate all QSA layers' Hot-LRU KV & scale slabs as single contiguous GPU pools (0 extra VRAM!)
        alloc_dev(h->d_hot_kv_pool, static_cast<size_t>(n_qsa_layers) * layer_kv_bytes);
        alloc_dev(h->d_hot_sc_pool, static_cast<size_t>(n_qsa_layers) * layer_sc_elems);

        for (int qi = 0; qi < n_qsa_layers; ++qi) {
            auto& ls = h->layers[static_cast<size_t>(qi)];
            const size_t host_kv_bytes = static_cast<size_t>(kv_ram_blocks) * blk_kv_b;
            const size_t host_sc_bytes = static_cast<size_t>(h->max_blocks) * blk_sc_f * sizeof(float);
            if (cudaHostAlloc(&ls.h_kv, host_kv_bytes, cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&ls.d_host_kv_uva, ls.h_kv, 0) != cudaSuccess ||
                cudaHostAlloc(&ls.h_sc, host_sc_bytes, cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&ls.d_host_sc_uva, ls.h_sc, 0) != cudaSuccess) {
                throw std::runtime_error("create_cold_kv_v2: cudaHostAllocMapped failed for Nano 8-tok UVA slab");
            }
            host_b += host_kv_bytes + host_sc_bytes;

            ls.d_hot_kv = h->d_hot_kv_pool + static_cast<size_t>(qi) * layer_kv_bytes;
            ls.d_hot_sc = h->d_hot_sc_pool + static_cast<size_t>(qi) * layer_sc_elems;
            alloc_dev(ls.d_blk_to_slot,  static_cast<size_t>(h->max_blocks));
            alloc_dev(ls.d_slot_to_blk,  static_cast<size_t>(h->hot_cap));
            alloc_dev(ls.d_slot_dirty,   static_cast<size_t>(h->hot_cap));
            alloc_dev(ls.d_slot_ref,     static_cast<size_t>(h->hot_cap));
            alloc_dev(ls.d_slot_pin_gen, static_cast<size_t>(h->hot_cap));
            alloc_dev(ls.d_clock_hand,   1ULL);
            alloc_dev(ls.d_cur_pin_gen,  1ULL);

            if (h->tier3_enabled) {
                alloc_dev(ls.d_blk_to_ram_slot, static_cast<size_t>(h->max_blocks));
                ls.blk_to_ram_slot.assign(static_cast<size_t>(h->max_blocks), -1);
                ls.ram_slot_to_blk.assign(static_cast<size_t>(h->tier3_ram_blocks), -1);
                ls.ram_dirty.assign(static_cast<size_t>(h->tier3_ram_blocks), 0);
                ls.ram_ref.assign(static_cast<size_t>(h->tier3_ram_blocks), 0);
                ls.ram_pin_gen.assign(static_cast<size_t>(h->tier3_ram_blocks), 0u);
                ls.blk_on_nvme.assign(static_cast<size_t>(h->max_blocks), 0);
                ls.ram_clean_hash_lo.assign(static_cast<size_t>(h->tier3_ram_blocks), 0ULL);
                ls.ram_clean_hash_hi.assign(static_cast<size_t>(h->tier3_ram_blocks), 0ULL);
                ls.ram_clock_hand  = 0;
                ls.ram_cur_pin_gen = 1u;
            }

            h_kv_ptrs[static_cast<size_t>(qi)]    = ls.d_hot_kv;
            h_sc_ptrs[static_cast<size_t>(qi)]    = ls.d_hot_sc;
            h_b2s_ptrs[static_cast<size_t>(qi)]   = ls.d_blk_to_slot;
            h_dirty_ptrs[static_cast<size_t>(qi)] = ls.d_slot_dirty;
        }

        const size_t bs_topk = static_cast<size_t>(h->max_bs) * static_cast<size_t>(h->max_topk);
        alloc_dev(h->d_evict_slot,     static_cast<size_t>(h->hot_cap));
        alloc_dev(h->d_evict_blk,      static_cast<size_t>(h->hot_cap));
        alloc_dev(h->d_miss_slot,      static_cast<size_t>(h->hot_cap));
        alloc_dev(h->d_miss_blk,       static_cast<size_t>(h->hot_cap));
        alloc_dev(h->d_raw_miss_idx,   static_cast<size_t>(h->raw_miss_cap));
        alloc_dev(h->d_raw_miss_blk,   static_cast<size_t>(h->raw_miss_cap));
        alloc_dev(h->d_xfer_counts,    3ULL);
        alloc_dev(h->d_hot_slots,      bs_topk);
        alloc_dev(h->d_prev_hot_slots, static_cast<size_t>(n_qsa_layers) * bs_topk);
        alloc_dev(h->d_scatter_phys,   static_cast<size_t>(h->max_scatter_T));
        alloc_dev(h->d_price,          static_cast<size_t>(n_qsa_layers));
        alloc_dev(h->d_delta,          static_cast<size_t>(h->max_bs));
        alloc_dev(h->d_req_bases,      static_cast<size_t>(h->max_bs));
        alloc_dev(h->d_step_idx,       1ULL);
        alloc_dev(h->d_q_fp8,          static_cast<size_t>(h->max_bs) * 4ULL * 128ULL);
        alloc_dev(h->d_q_weff,         static_cast<size_t>(h->max_bs) * 4ULL);
        alloc_dev(h->d_row_lens,       static_cast<size_t>(h->max_bs));
        alloc_dev(h->d_dense_ids,      256ULL);
        alloc_dev(h->d_hot_kv_ptrs,    static_cast<size_t>(n_qsa_layers));
        alloc_dev(h->d_hot_sc_ptrs,    static_cast<size_t>(n_qsa_layers));
        alloc_dev(h->d_b2s_ptrs,       static_cast<size_t>(n_qsa_layers));
        alloc_dev(h->d_dirty_ptrs,     static_cast<size_t>(n_qsa_layers));

        if (cudaMemset(h->d_req_bases, 0, static_cast<size_t>(h->max_bs) * sizeof(int32_t)) != cudaSuccess ||
            cudaMemset(h->d_prev_hot_slots, 0, static_cast<size_t>(n_qsa_layers) * bs_topk * sizeof(int32_t)) != cudaSuccess ||
            cudaMemcpy(h->d_hot_kv_ptrs, h_kv_ptrs.data(), h_kv_ptrs.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(h->d_hot_sc_ptrs, h_sc_ptrs.data(), h_sc_ptrs.size() * sizeof(float*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(h->d_b2s_ptrs, h_b2s_ptrs.data(), h_b2s_ptrs.size() * sizeof(int32_t*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(h->d_dirty_ptrs, h_dirty_ptrs.data(), h_dirty_ptrs.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamCreateWithFlags(&h->st_io, cudaStreamNonBlocking) != cudaSuccess) {
            throw std::runtime_error("create_cold_kv_v2: initialization failed");
        }
        nemo_fill_dense_blk_toks_kernel<<<1, 256>>>(h->d_dense_ids, 256);

        h->ev_reqs_ready.assign(static_cast<size_t>(n_qsa_layers), nullptr);
        h->ev_io_done.assign(static_cast<size_t>(n_qsa_layers), nullptr);
        for (int qi = 0; qi < n_qsa_layers; ++qi) {
            if (cudaEventCreateWithFlags(&h->ev_reqs_ready[static_cast<size_t>(qi)], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&h->ev_io_done[static_cast<size_t>(qi)],    cudaEventDisableTiming) != cudaSuccess) {
                throw std::runtime_error("create_cold_kv_v2: cudaEventCreateWithFlags failed");
            }
        }
        reset_cold_kv_v2(h, nullptr, /*reset_step_idx=*/true);
        cudaDeviceSynchronize();
        if (out_vram_bytes) *out_vram_bytes = vram_b;
        if (out_host_bytes) *out_host_bytes = host_b;
        return h;
    } catch (...) {
        delete h;
        throw;
    }
}

void destroy_cold_kv_v2(ColdKvV2Handle* handle) noexcept {
    delete handle;
}

bool cold_kv_v2_tier3_enabled(const ColdKvV2Handle* handle) noexcept {
    return (handle != nullptr) && handle->tier3_enabled;
}

int cold_kv_v2_tier3_ram_blocks(const ColdKvV2Handle* handle) noexcept {
    return (handle != nullptr && handle->tier3_enabled) ? handle->tier3_ram_blocks : 0;
}

bool cold_kv_v2_stage_tier3_blocks(
    ColdKvV2Handle* handle, int qi, const int32_t* host_needed_blks, int count, cudaStream_t stream
) {
    if (!handle || !handle->tier3_enabled) return true;
    return handle->stage_tier3_blocks(qi, host_needed_blks, count, stream);
}

bool cold_kv_v2_stage_tier3_device_blocks(
    ColdKvV2Handle* handle, int qi,
    const int32_t* d_pos_or_ids, const int32_t* d_req_ids, const int32_t* d_req_bases,
    int count, bool is_positions, cudaStream_t stream
) {
    if (!handle || !handle->tier3_enabled || count <= 0 || d_pos_or_ids == nullptr) return true;
    if (qi < 0 || qi >= handle->n_qsa) return false;
    handle->t3_dev_scratch.resize(static_cast<size_t>(count));
    if (cudaMemcpyAsync(handle->t3_dev_scratch.data(), d_pos_or_ids,
                        static_cast<size_t>(count) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    if (d_req_ids != nullptr) {
        handle->t3_req_id_scratch.resize(static_cast<size_t>(count));
        if (cudaMemcpyAsync(handle->t3_req_id_scratch.data(), d_req_ids,
                            static_cast<size_t>(count) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }
    }
    if (d_req_bases != nullptr) {
        handle->t3_req_base_scratch.resize(static_cast<size_t>(handle->max_bs));
        if (cudaMemcpyAsync(handle->t3_req_base_scratch.data(), d_req_bases,
                            static_cast<size_t>(handle->max_bs) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

    const int shift = is_positions ? handle->codec.tok_shift : handle->codec.blk_shift;
    for (int i = 0; i < count; ++i) {
        int32_t raw = handle->t3_dev_scratch[static_cast<size_t>(i)];
        if (raw < 0) { handle->t3_dev_scratch[static_cast<size_t>(i)] = -1; continue; }
        int32_t blk = raw >> shift;
        if (d_req_bases != nullptr) {
            int32_t r = (d_req_ids != nullptr) ? handle->t3_req_id_scratch[static_cast<size_t>(i)] : 0;
            if (r >= 0 && r < handle->max_bs) blk += handle->t3_req_base_scratch[static_cast<size_t>(r)];
        }
        handle->t3_dev_scratch[static_cast<size_t>(i)] = blk;
    }
    return handle->stage_tier3_blocks(qi, handle->t3_dev_scratch.data(), count, stream);
}

void reset_cold_kv_v2(ColdKvV2Handle* handle, cudaStream_t stream, bool reset_step_idx) {
    if (!handle) return;
    for (int qi = 0; qi < handle->n_qsa; ++qi) {
        kernels::deepselect::launch_deepselect_v2_reset(
            handle->make_desc(qi), stream, reset_step_idx && (qi == 0));
        if (handle->tier3_enabled) {
            auto& ls = handle->layers[static_cast<size_t>(qi)];
            std::fill(ls.blk_to_ram_slot.begin(), ls.blk_to_ram_slot.end(), -1);
            std::fill(ls.ram_slot_to_blk.begin(), ls.ram_slot_to_blk.end(), -1);
            std::fill(ls.ram_dirty.begin(), ls.ram_dirty.end(), 0);
            std::fill(ls.ram_ref.begin(), ls.ram_ref.end(), 0);
            std::fill(ls.ram_pin_gen.begin(), ls.ram_pin_gen.end(), 0u);
            std::fill(ls.blk_on_nvme.begin(), ls.blk_on_nvme.end(), 0);
            std::fill(ls.ram_clean_hash_lo.begin(), ls.ram_clean_hash_lo.end(), 0ULL);
            std::fill(ls.ram_clean_hash_hi.begin(), ls.ram_clean_hash_hi.end(), 0ULL);
            ls.ram_clock_hand  = 0;
            ls.ram_cur_pin_gen = 1u;
            if (ls.d_blk_to_ram_slot != nullptr) {
                cudaMemsetAsync(ls.d_blk_to_ram_slot, 0xFF,
                                static_cast<size_t>(handle->max_blocks) * sizeof(int32_t), stream);
            }
        }
    }
}

void reset_cold_kv_v2_layer(ColdKvV2Handle* handle, int qi, cudaStream_t stream, bool reset_step_idx) {
    if (!handle || qi < 0 || qi >= handle->n_qsa) return;
    kernels::deepselect::launch_deepselect_v2_reset(handle->make_desc(qi), stream, reset_step_idx);
    if (handle->tier3_enabled) {
        auto& ls = handle->layers[static_cast<size_t>(qi)];
        std::fill(ls.blk_to_ram_slot.begin(), ls.blk_to_ram_slot.end(), -1);
        std::fill(ls.ram_slot_to_blk.begin(), ls.ram_slot_to_blk.end(), -1);
        std::fill(ls.ram_dirty.begin(), ls.ram_dirty.end(), 0);
        std::fill(ls.ram_ref.begin(), ls.ram_ref.end(), 0);
        std::fill(ls.ram_pin_gen.begin(), ls.ram_pin_gen.end(), 0u);
        std::fill(ls.blk_on_nvme.begin(), ls.blk_on_nvme.end(), 0);
        std::fill(ls.ram_clean_hash_lo.begin(), ls.ram_clean_hash_lo.end(), 0ULL);
        std::fill(ls.ram_clean_hash_hi.begin(), ls.ram_clean_hash_hi.end(), 0ULL);
        ls.ram_clock_hand  = 0;
        ls.ram_cur_pin_gen = 1u;
        if (ls.d_blk_to_ram_slot != nullptr) {
            cudaMemsetAsync(ls.d_blk_to_ram_slot, 0xFF,
                            static_cast<size_t>(handle->max_blocks) * sizeof(int32_t), stream);
        }
    }
}

int cold_kv_v2_n_qsa(const ColdKvV2Handle* handle) noexcept {
    return handle ? handle->n_qsa : 0;
}

int cold_kv_v2_hot_cap(const ColdKvV2Handle* handle) noexcept {
    return handle ? handle->hot_cap : 0;
}

int cold_kv_v2_max_blocks(const ColdKvV2Handle* handle) noexcept {
    return handle ? handle->max_blocks : 0;
}

int cold_kv_v2_max_bs(const ColdKvV2Handle* handle) noexcept {
    return handle ? handle->max_bs : 0;
}

int cold_kv_v2_max_scatter_T(const ColdKvV2Handle* handle) noexcept {
    return handle ? handle->max_scatter_T : 0;
}

bool cold_kv_v2_is_k4v4(const ColdKvV2Handle* handle) noexcept {
    return handle ? handle->is_k4v4 : false;
}

cudaStream_t cold_kv_v2_io_stream(const ColdKvV2Handle* handle) noexcept {
    return handle ? handle->st_io : nullptr;
}

void cold_kv_v2_bind_pool_slice(ColdKvV2Handle* handle, int qi, int local_q, int group_blks) noexcept {
    if (!handle || qi < 0 || qi >= handle->n_qsa || local_q < 0 || group_blks <= 0) return;
    const size_t blk_kv_b  = static_cast<size_t>(handle->codec.kv_blk_bytes);
    const size_t blk_sc_f  = static_cast<size_t>(handle->codec.sc_floats);
    const size_t slice_off = static_cast<size_t>(local_q) * static_cast<size_t>(group_blks);
    auto& ls = handle->layers[static_cast<size_t>(qi)];
    ls.d_hot_kv = handle->d_hot_kv_pool + slice_off * blk_kv_b;
    ls.d_hot_sc = handle->d_hot_sc_pool + slice_off * blk_sc_f;
}

void cold_kv_v2_restore_default_slices(ColdKvV2Handle* handle) noexcept {
    if (!handle) return;
    const size_t blk_kv_b       = static_cast<size_t>(handle->codec.kv_blk_bytes);
    const size_t blk_sc_f       = static_cast<size_t>(handle->codec.sc_floats);
    const size_t layer_kv_bytes = static_cast<size_t>(handle->hot_cap) * blk_kv_b;
    const size_t layer_sc_elems = static_cast<size_t>(handle->hot_cap) * blk_sc_f;
    for (int qi = 0; qi < handle->n_qsa; ++qi) {
        auto& ls = handle->layers[static_cast<size_t>(qi)];
        ls.d_hot_kv = handle->d_hot_kv_pool + static_cast<size_t>(qi) * layer_kv_bytes;
        ls.d_hot_sc = handle->d_hot_sc_pool + static_cast<size_t>(qi) * layer_sc_elems;
    }
}

void launch_cold_kv_v2_scatter_linear(
    ColdKvV2Handle* handle, int qi,
    const __half* K_in, const __half* V_in,
    const int32_t* d_pos_ids, int T, cudaStream_t stream,
    const int32_t* d_active_T
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || T <= 0) return;
    const auto& ls = handle->layers[static_cast<size_t>(qi)];
    if (handle->is_k4v4) {
        kernels::nemochonk::nope_mqa_kv_scatter_cold8<true, __half>(
            K_in, V_in, ls.d_hot_kv, ls.d_hot_sc, /*d_scatter_phys_blk=*/nullptr, d_pos_ids, T, stream, d_active_T);
    } else {
        kernels::nemochonk::nope_mqa_kv_scatter_cold8<false, __half>(
            K_in, V_in, ls.d_hot_kv, ls.d_hot_sc, /*d_scatter_phys_blk=*/nullptr, d_pos_ids, T, stream, d_active_T);
    }
}

void launch_cold_kv_v2_prefill_linear(
    ColdKvV2Handle* handle, int qi,
    const __half* Q, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, int group_blks, float scale, cudaStream_t stream
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || T <= 0 || group_blks <= 0) return;
    const auto& ls = handle->layers[static_cast<size_t>(qi)];
    const int max_blks = (group_blks < handle->max_blocks) ? group_blks : handle->max_blocks;
    if (handle->is_k4v4) {
        kernels::nemochonk::nope_mqa_prefill_cold8<true, __half, __half>(
            Q, ls.d_hot_kv, ls.d_hot_sc, /*d_blk_to_slot=*/nullptr, max_blks,
            pos_ids, sparse_idx, topk, out, T, Hq, scale, stream,
            /*d_host_kv_uva=*/nullptr, /*d_host_sc_uva=*/nullptr);
    } else {
        kernels::nemochonk::nope_mqa_prefill_cold8<false, __half, __half>(
            Q, ls.d_hot_kv, ls.d_hot_sc, /*d_blk_to_slot=*/nullptr, max_blks,
            pos_ids, sparse_idx, topk, out, T, Hq, scale, stream,
            /*d_host_kv_uva=*/nullptr, /*d_host_sc_uva=*/nullptr);
    }
}

void launch_cold_kv_v2_flush_linear_to_uva(
    ColdKvV2Handle* handle, int qi,
    int blk_beg, int blk_end, cudaStream_t stream
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || blk_end <= blk_beg) return;
    if (blk_beg < 0) blk_beg = 0;
    if (blk_end > handle->max_blocks) blk_end = handle->max_blocks;
    if (blk_end <= blk_beg) return;
    const auto& ls = handle->layers[static_cast<size_t>(qi)];
    cudaStream_t st = (stream != nullptr) ? stream : handle->st_io;
    kernels::nemochonk::nemo_flush_linear_kv_to_uva_kernel<<<kernels::deepselect::kUvaCopyCtas, 128, 0, st>>>(
        ls.d_hot_kv, ls.d_hot_sc, ls.d_host_kv_uva, ls.d_host_sc_uva,
        blk_beg, blk_end, handle->codec.kv_blk_bytes, handle->codec.sc_floats);
}

int32_t* cold_kv_v2_xfer_counts(ColdKvV2Handle* handle) noexcept {
    return handle ? handle->d_xfer_counts : nullptr;
}

int32_t* cold_kv_v2_req_bases(ColdKvV2Handle* handle) noexcept {
    return handle ? handle->d_req_bases : nullptr;
}

uint8_t* cold_kv_v2_layer_hot_kv(ColdKvV2Handle* handle, int qi) noexcept {
    if (!handle || qi < 0 || qi >= handle->n_qsa) return nullptr;
    return handle->layers[static_cast<size_t>(qi)].d_hot_kv;
}

float* cold_kv_v2_layer_hot_sc(ColdKvV2Handle* handle, int qi) noexcept {
    if (!handle || qi < 0 || qi >= handle->n_qsa) return nullptr;
    return handle->layers[static_cast<size_t>(qi)].d_hot_sc;
}

const int32_t* cold_kv_v2_layer_blk_to_slot(const ColdKvV2Handle* handle, int qi) noexcept {
    if (!handle || qi < 0 || qi >= handle->n_qsa) return nullptr;
    return handle->layers[static_cast<size_t>(qi)].d_blk_to_slot;
}

void launch_cold_kv_v2_zero_xfer_counts(ColdKvV2Handle* handle, cudaStream_t stream) {
    if (!handle) return;
    nemo_zero_xfer_counts_kernel<<<1, 32, 0, stream>>>(handle->d_xfer_counts);
}

void launch_cold_kv_v2_residency_bonus(
    ColdKvV2Handle* handle, int qi,
    float* d_logits, const int32_t* d_pos_ids, const DFlash2TreePlanDevice* d_tree_plan,
    const int32_t* d_req_bases, int bs, int n_cols, int score_stride, float base_scale,
    cudaStream_t stream
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || bs <= 0 || n_cols <= 0) return;
    const int eff_bs = (bs <= handle->max_bs) ? bs : handle->max_bs;
    int32_t* row_lens_ptr = nullptr;
    if (d_tree_plan != nullptr) {
        nemo_fill_row_lens_kernel<<<(eff_bs + 63) / 64, 64, 0, stream>>>(
            d_tree_plan->kv_slot, &d_tree_plan->size, handle->d_row_lens, eff_bs);
        row_lens_ptr = handle->d_row_lens;
    } else if (d_pos_ids != nullptr) {
        nemo_fill_row_lens_kernel<<<(eff_bs + 63) / 64, 64, 0, stream>>>(
            d_pos_ids, nullptr, handle->d_row_lens, eff_bs);
        row_lens_ptr = handle->d_row_lens;
    }
    const auto& ls = handle->layers[static_cast<size_t>(qi)];
    kernels::deepselect::launch_deepselect_v2_residency_bonus(
        d_logits, ls.d_blk_to_slot, d_req_bases, row_lens_ptr,
        handle->d_price, handle->d_delta,
        qi, eff_bs, n_cols, score_stride, handle->max_blocks,
        /*blk_shift=*/3, base_scale, stream);
}

void launch_cold_kv_v2_prefetch_plan(
    ColdKvV2Handle* handle, int qi,
    const int32_t* d_selected_ids, const int32_t* d_row_valid_k, const int32_t* d_req_bases,
    int bs, int topk, cudaStream_t st_prod,
    int stride_s_override, const int32_t* d_step_idx_override, bool run_update_price,
    bool record_event,
    const int32_t* d_row_req_ids
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || bs <= 0 || topk <= 0) return;
    const auto desc = handle->make_desc(qi);
    kernels::deepselect::launch_deepselect_v2_prefetch_plan(
        desc, d_selected_ids, d_row_valid_k, d_req_bases, handle->d_hot_slots,
        bs, topk, st_prod,
        record_event ? handle->ev_reqs_ready[static_cast<size_t>(qi)] : nullptr,
        stride_s_override, d_step_idx_override, /*step_idx=*/0, nullptr, run_update_price,
        d_row_req_ids);
}

void launch_cold_kv_v2_record_reqs_ready(ColdKvV2Handle* handle, int qi, cudaStream_t st_prod) {
    if (!handle || qi < 0 || qi >= handle->n_qsa) return;
    cudaEventRecord(handle->ev_reqs_ready[static_cast<size_t>(qi)], st_prod);
}

void launch_cold_kv_v2_io_async(ColdKvV2Handle* handle, int qi) {
    if (!handle || qi < 0 || qi >= handle->n_qsa) return;
    const auto desc = handle->make_desc(qi);
    kernels::deepselect::launch_deepselect_v2_io_async(
        desc, handle->st_io,
        handle->ev_reqs_ready[static_cast<size_t>(qi)],
        handle->ev_io_done[static_cast<size_t>(qi)]);
}

void launch_cold_kv_v2_io_on_stream(ColdKvV2Handle* handle, int qi, cudaStream_t stream) {
    if (!handle || qi < 0 || qi >= handle->n_qsa) return;
    const auto desc = handle->make_desc(qi);
    kernels::deepselect::launch_deepselect_v2_io_async(desc, stream, nullptr, nullptr);
}

void launch_cold_kv_v2_wait_io(ColdKvV2Handle* handle, int qi, cudaStream_t st_cons) {
    if (!handle || qi < 0 || qi >= handle->n_qsa) return;
    kernels::deepselect::launch_deepselect_v2_wait_io(
        st_cons, handle->ev_io_done[static_cast<size_t>(qi)]);
}

void launch_cold_kv_v2_prepare_scatter(
    ColdKvV2Handle* handle, int qi,
    const int32_t* d_pos_ids, const int32_t* d_req_ids, const int32_t* d_req_bases,
    int T, cudaStream_t stream,
    const int32_t* d_active_T
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || T <= 0) return;
    const auto desc = handle->make_desc(qi);
    kernels::deepselect::launch_deepselect_v2_prepare_scatter(
        desc, d_pos_ids, d_req_ids, d_req_bases, handle->d_scatter_phys, T, stream, d_active_T);
}

void launch_cold_kv_v2_scatter_prepared(
    ColdKvV2Handle* handle, int qi,
    const __half* K_in, const __half* V_in,
    const int32_t* d_pos_ids, int T, cudaStream_t stream,
    const int32_t* d_active_T
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || T <= 0) return;
    const auto desc = handle->make_desc(qi);
    if (handle->is_k4v4) {
        kernels::nemochonk::nope_mqa_kv_scatter_cold8<true, __half>(
            K_in, V_in, desc.d_hot_kv, desc.d_hot_sc, handle->d_scatter_phys, d_pos_ids, T, stream, d_active_T);
    } else {
        kernels::nemochonk::nope_mqa_kv_scatter_cold8<false, __half>(
            K_in, V_in, desc.d_hot_kv, desc.d_hot_sc, handle->d_scatter_phys, d_pos_ids, T, stream, d_active_T);
    }
}

void launch_cold_kv_v2_scatter(
    ColdKvV2Handle* handle, int qi,
    const __half* K_in, const __half* V_in,
    const int32_t* d_pos_ids, const int32_t* d_req_ids, const int32_t* d_req_bases,
    int T, cudaStream_t stream,
    const int32_t* d_active_T
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || T <= 0) return;
    const auto desc = handle->make_desc(qi);
    const int chunk_cap = std::max(1, std::min(handle->max_scatter_T, std::max(64, handle->hot_cap * 4)));
    for (int t0 = 0; t0 < T; t0 += chunk_cap) {
        const int nt = (t0 + chunk_cap <= T) ? chunk_cap : (T - t0);
        const int32_t* chunk_active_T = (t0 == 0 && nt == T) ? d_active_T : nullptr;
        kernels::deepselect::launch_deepselect_v2_prepare_scatter(
            desc, d_pos_ids + t0,
            (d_req_ids != nullptr) ? (d_req_ids + t0) : nullptr,
            d_req_bases, handle->d_scatter_phys, nt, stream, chunk_active_T);
        if (handle->is_k4v4) {
            kernels::nemochonk::nope_mqa_kv_scatter_cold8<true, __half>(
                K_in + static_cast<size_t>(t0) * 256ULL,
                V_in + static_cast<size_t>(t0) * 256ULL,
                desc.d_hot_kv, desc.d_hot_sc, handle->d_scatter_phys, d_pos_ids + t0, nt, stream, chunk_active_T);
        } else {
            kernels::nemochonk::nope_mqa_kv_scatter_cold8<false, __half>(
                K_in + static_cast<size_t>(t0) * 256ULL,
                V_in + static_cast<size_t>(t0) * 256ULL,
                desc.d_hot_kv, desc.d_hot_sc, handle->d_scatter_phys, d_pos_ids + t0, nt, stream, chunk_active_T);
        }
    }
}

void launch_cold_kv_v2_score_resident_fp8(
    ColdKvV2Handle* handle, int qi,
    const __half* q_idx, const __half* w_idx,
    const uint8_t* k_fp8, const uint8_t* k_sc_ue8,
    const int32_t* page_table, int page_table_stride,
    const int32_t* d_pos_ids, const DFlash2TreePlanDevice* d_tree_plan,
    const int32_t* d_req_bases, float* scores_out,
    int bs, int n_cols, int score_stride, float weight_scale, cudaStream_t stream
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || bs <= 0 || n_cols <= 0) return;
    const int eff_bs = (bs <= handle->max_bs) ? bs : handle->max_bs;
    const int32_t* pos_src  = (d_tree_plan != nullptr) ? d_tree_plan->kv_slot : d_pos_ids;
    const int32_t* tree_sz  = (d_tree_plan != nullptr) ? &d_tree_plan->size   : nullptr;
    int32_t* row_lens_ptr   = (pos_src != nullptr) ? handle->d_row_lens : nullptr;

    kernels::nemochonk::nemo_quant_q_idx_fp8(
        q_idx, w_idx, handle->d_q_fp8, handle->d_q_weff,
        pos_src, tree_sz, row_lens_ptr, eff_bs, weight_scale, stream);

    const auto& ls = handle->layers[static_cast<size_t>(qi)];
    kernels::deepselect::launch_deepselect_v2_score_resident_fp8(
        handle->d_q_fp8, handle->d_q_weff, k_fp8, k_sc_ue8,
        page_table, page_table_stride,
        ls.d_blk_to_slot, d_req_bases, /*d_k_bases=*/nullptr, row_lens_ptr,
        scores_out, eff_bs, n_cols, score_stride, handle->max_blocks, /*blk_shift=*/3, stream);

    if (d_tree_plan != nullptr) {
        kernels::nemochonk::nemo_mask_tree_scores_plan<DFlash2TreePlanDevice>(
            scores_out, d_tree_plan, eff_bs, score_stride, stream);
    }
}

void launch_cold_kv_v2_decode(
    ColdKvV2Handle* handle, int qi,
    const __half* Q, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T, int Hq, int n_splits, float scale, cudaStream_t stream
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || T <= 0) return;
    const auto& ls = handle->layers[static_cast<size_t>(qi)];
    if (handle->is_k4v4) {
        kernels::nemochonk::nope_mqa_decode_cold8<true, __half, __half>(
            Q, ls.d_hot_kv, ls.d_hot_sc, ls.d_blk_to_slot, handle->max_blocks,
            pos_ids, sparse_idx, topk, scratch, out, T, Hq, n_splits, scale, stream);
    } else {
        kernels::nemochonk::nope_mqa_decode_cold8<false, __half, __half>(
            Q, ls.d_hot_kv, ls.d_hot_sc, ls.d_blk_to_slot, handle->max_blocks,
            pos_ids, sparse_idx, topk, scratch, out, T, Hq, n_splits, scale, stream);
    }
}

void launch_cold_kv_v2_decode_tree_plan(
    ColdKvV2Handle* handle, int qi,
    const __half* Q, const DFlash2TreePlanDevice* d_plan,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T_cap, int Hq, int n_splits, float scale, cudaStream_t stream
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || T_cap <= 0 || !d_plan) return;
    const auto& ls = handle->layers[static_cast<size_t>(qi)];
    if (handle->is_k4v4) {
        kernels::nemochonk::nope_mqa_decode_cold8_tree_plan<DFlash2TreePlanDevice, true, __half, __half>(
            Q, ls.d_hot_kv, ls.d_hot_sc, ls.d_blk_to_slot, handle->max_blocks,
            d_plan, sparse_idx, topk, scratch, out, T_cap, Hq, n_splits, scale, stream);
    } else {
        kernels::nemochonk::nope_mqa_decode_cold8_tree_plan<DFlash2TreePlanDevice, false, __half, __half>(
            Q, ls.d_hot_kv, ls.d_hot_sc, ls.d_blk_to_slot, handle->max_blocks,
            d_plan, sparse_idx, topk, scratch, out, T_cap, Hq, n_splits, scale, stream);
    }
}

void launch_cold_kv_v2_prefill(
    ColdKvV2Handle* handle, int qi,
    const __half* Q, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, cudaStream_t stream
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || T <= 0) return;
    const auto& ls = handle->layers[static_cast<size_t>(qi)];
    if (handle->is_k4v4) {
        kernels::nemochonk::nope_mqa_prefill_cold8<true, __half, __half>(
            Q, ls.d_hot_kv, ls.d_hot_sc, ls.d_blk_to_slot, handle->max_blocks,
            pos_ids, sparse_idx, topk, out, T, Hq, scale, stream,
            ls.d_host_kv_uva, ls.d_host_sc_uva, ls.d_blk_to_ram_slot);
    } else {
        kernels::nemochonk::nope_mqa_prefill_cold8<false, __half, __half>(
            Q, ls.d_hot_kv, ls.d_hot_sc, ls.d_blk_to_slot, handle->max_blocks,
            pos_ids, sparse_idx, topk, out, T, Hq, scale, stream,
            ls.d_host_kv_uva, ls.d_host_sc_uva, ls.d_blk_to_ram_slot);
    }
}

void launch_cold_kv_v2_compact_tree_all_layers(
    ColdKvV2Handle* handle,
    uint8_t* const* K_idx_pages_fp8_ptrs, uint8_t* const* K_idx_scales_ue8_ptrs,
    __half* const* K_idx_pages_f16_ptrs,
    const int32_t* page_table,
    const int32_t* d_win_path, const int32_t* d_n_commit, const int32_t* d_anchor_pos,
    int host_n_commit, int host_anchor_pos, cudaStream_t stream
) {
    if (!handle || handle->n_qsa <= 0) return;
    if (handle->is_k4v4) {
        kernels::nemochonk::nope_mqa_compact_tree_kv_cold8_all_layers<true>(
            handle->d_hot_kv_ptrs, handle->d_hot_sc_ptrs,
            handle->d_b2s_ptrs, handle->d_dirty_ptrs,
            K_idx_pages_fp8_ptrs, K_idx_scales_ue8_ptrs, K_idx_pages_f16_ptrs,
            page_table, d_win_path, d_n_commit, d_anchor_pos,
            handle->n_qsa, handle->max_blocks, host_n_commit, host_anchor_pos, stream);
    } else {
        kernels::nemochonk::nope_mqa_compact_tree_kv_cold8_all_layers<false>(
            handle->d_hot_kv_ptrs, handle->d_hot_sc_ptrs,
            handle->d_b2s_ptrs, handle->d_dirty_ptrs,
            K_idx_pages_fp8_ptrs, K_idx_scales_ue8_ptrs, K_idx_pages_f16_ptrs,
            page_table, d_win_path, d_n_commit, d_anchor_pos,
            handle->n_qsa, handle->max_blocks, host_n_commit, host_anchor_pos, stream);
    }
}

void launch_cold_kv_v2_ensure_dense_resident(
    ColdKvV2Handle* handle, int qi, int n_tokens, cudaStream_t stream
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || n_tokens <= 0) return;
    int n_blks = (n_tokens + 7) >> 3;
    if (n_blks > 256) n_blks = 256;
    if (n_blks > handle->max_blocks) n_blks = handle->max_blocks;
    const auto desc = handle->make_desc(qi);
    kernels::deepselect::launch_deepselect_v2_prefetch_plan(
        desc, handle->d_dense_ids, /*d_row_valid_k=*/nullptr, /*d_req_bases=*/nullptr,
        handle->d_hot_slots, /*bs=*/1, /*topk=*/n_blks, stream,
        handle->ev_reqs_ready[static_cast<size_t>(qi)],
        /*stride_s_override=*/1, /*d_step_idx_override=*/nullptr, /*step_idx=*/0,
        nullptr, /*run_update_price=*/false);
    kernels::deepselect::launch_deepselect_v2_io_async(
        desc, handle->st_io,
        handle->ev_reqs_ready[static_cast<size_t>(qi)],
        handle->ev_io_done[static_cast<size_t>(qi)]);
    kernels::deepselect::launch_deepselect_v2_wait_io(
        stream, handle->ev_io_done[static_cast<size_t>(qi)]);
}

// ============================================================================
// Track A A7: `vocab-block-v1` Nano Embed Wrappers (0-bit exact, ~449 MiB saved!)
// ============================================================================
struct VocabBlockV1Handle {
    optc::kernels::vocab_block::VocabBlockV1Owner owner;
};

static __global__ __launch_bounds__(64, 4)
void nemo_vb1_dflash2_embed_norm0_kernel(
    optc::kernels::vocab_block::VocabBlockV1View vb1,
    const float* __restrict__ norm0_w,
    const int32_t* __restrict__ d_tok_ids, // if is_prepare: scalar anchor_tok; else [T]
    __nv_bfloat16* __restrict__ d_draft_h,
    __nv_bfloat16* __restrict__ d_draft_norm,
    int T, int mask_token_id, float rms_eps, bool is_prepare
) {
    using namespace optc::kernels::vocab_block;
    __shared__ __align__(16) uint16_t sh_lut[kLutSize];
    __shared__ float sh_ss[64];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    vb1_load_lut_smem(sh_lut, vb1.dec_lut, tid, static_cast<int>(blockDim.x));
    __syncthreads();
    if (row >= T) return;

    int tok = is_prepare ? ((row == 0) ? __ldg(d_tok_ids) : mask_token_id) : __ldg(d_tok_ids + row);
    if (tok < 0) tok = 0;
    if (tok >= vb1.V) tok = vb1.V - 1;

    __nv_bfloat16* h_dst = d_draft_h + static_cast<size_t>(row) * vb1.H;
    float ss = 0.0f;
    for (int c = tid; c < vb1.n_chunks; c += static_cast<int>(blockDim.x)) {
        vb1_decode_chunk64_apply(vb1, sh_lut, tok, c, [&](int d0, const uint16_t (&u16)[8]) {
            uint4 packed;
            uint16_t* p16 = reinterpret_cast<uint16_t*>(&packed);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                p16[i] = u16[i];
                const float f = __bfloat162float(__ushort_as_bfloat16(u16[i]));
                ss = fmaf(f, f, ss);
            }
            *reinterpret_cast<uint4*>(h_dst + d0) = packed;
        });
    }
    sh_ss[tid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < static_cast<int>(blockDim.x); ++i) tot += sh_ss[i];
        sh_ss[0] = rsqrtf(tot / static_cast<float>(vb1.H) + rms_eps);
    }
    __syncthreads();

    if (d_draft_norm != nullptr && norm0_w != nullptr) {
        const float inv = sh_ss[0];
        __nv_bfloat16* n_dst = d_draft_norm + static_cast<size_t>(row) * vb1.H;
        const int n4 = vb1.H >> 2;
        for (int i4 = tid; i4 < n4; i4 += static_cast<int>(blockDim.x)) {
            const int d = i4 << 2;
            const uint2 raw = *reinterpret_cast<const uint2*>(h_dst + d);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(b2[0]);
            const float2 f1 = __bfloat1622float2(b2[1]);
            const float4 gw = *reinterpret_cast<const float4*>(norm0_w + d);
            uint2 out2;
            auto* ob = reinterpret_cast<__nv_bfloat162*>(&out2);
            ob[0] = __floats2bfloat162_rn(f0.x * inv * gw.x, f0.y * inv * gw.y);
            ob[1] = __floats2bfloat162_rn(f1.x * inv * gw.z, f1.y * inv * gw.w);
            *reinterpret_cast<uint2*>(n_dst + d) = out2;
        }
    }
}

VocabBlockV1Handle* create_vocab_block_v1_from_bf16(
    const __nv_bfloat16* d_bf16, int V, int H, cudaStream_t stream, size_t* out_vram_bytes
) {
    auto* h = new VocabBlockV1Handle{};
    try {
        h->owner.compress_from_device_bf16(d_bf16, V, H, stream);
        if (out_vram_bytes) *out_vram_bytes = h->owner.total_vram_bytes;
        return h;
    } catch (...) {
        delete h;
        throw;
    }
}

void destroy_vocab_block_v1(VocabBlockV1Handle* handle) noexcept {
    delete handle;
}

void launch_vb1_embed_expand_3stream(
    const VocabBlockV1Handle* vb1, const int32_t* tok_ids, float* streams,
    int T, cudaStream_t stream
) {
    if (!vb1 || T <= 0) return;
    optc::kernels::vocab_block::launch_vb1_embed_to_wide_f32(tok_ids, vb1->owner.view(), streams, T, 3, stream);
}

// PR #64 Lever SS-4: 0-bit exact BF16 row decode from `vocab-block-v1` (enables Nano Hydra without dense BF16 embed copy!)
void launch_vb1_embed_to_bf16(
    const VocabBlockV1Handle* vb1, const int32_t* tok_ids, __nv_bfloat16* y_out,
    int T, cudaStream_t stream
) {
    if (!vb1 || T <= 0) return;
    optc::kernels::vocab_block::launch_vb1_embed_to_bf16(tok_ids, vb1->owner.view(), y_out, T, stream);
}

// PR #64 Lever N-5: Zero-WDDM-DMA-bubble by-value / zero-copy mapped input staging kernels
namespace {
__global__ __launch_bounds__(32)
void nemo_set_t1_inputs_kernel(
    int32_t* __restrict__ d_tok_in,
    int32_t* __restrict__ d_pos_ids,
    SampleParamsDevice* __restrict__ d_sp,
    int32_t* __restrict__ d_use_pen,
    int32_t in_tok,
    int32_t pos,
    SampleParamsDevice sp_val,
    int32_t use_pen
) {
    if (threadIdx.x == 0) {
        *d_tok_in  = in_tok;
        *d_pos_ids = pos;
        *d_sp      = sp_val;
        *d_use_pen = use_pen;
    }
}

__global__ __launch_bounds__(64)
void nemo_unpack_sam_inputs_kernel(
    const int32_t* __restrict__ mapped_toks,
    const int32_t* __restrict__ mapped_poss,
    int32_t* __restrict__ d_tok_in,
    int32_t* __restrict__ d_pos_ids,
    SampleParamsDevice* __restrict__ d_sp,
    int32_t* __restrict__ d_use_pen,
    SampleParamsDevice sp_val,
    int32_t use_pen,
    int count
) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < count; i += 64) {
        d_tok_in[i]  = mapped_toks[i];
        d_pos_ids[i] = mapped_poss[i];
    }
    if (tid == 0) {
        *d_sp      = sp_val;
        *d_use_pen = use_pen;
    }
}
} // namespace

void launch_set_t1_inputs(
    int32_t* d_tok_in, int32_t* d_pos_ids,
    SampleParamsDevice* d_sp, int32_t* d_use_pen,
    int32_t in_tok, int32_t pos,
    SampleParamsDevice sp_val, int32_t use_pen,
    cudaStream_t stream
) {
    nemo_set_t1_inputs_kernel<<<1, 32, 0, stream>>>(
        d_tok_in, d_pos_ids, d_sp, d_use_pen, in_tok, pos, sp_val, use_pen);
}

void launch_unpack_sam_inputs(
    const int32_t* mapped_toks, const int32_t* mapped_poss,
    int32_t* d_tok_in, int32_t* d_pos_ids,
    SampleParamsDevice* d_sp, int32_t* d_use_pen,
    SampleParamsDevice sp_val, int32_t use_pen,
    int count, cudaStream_t stream
) {
    if (count <= 0) return;
    nemo_unpack_sam_inputs_kernel<<<1, 64, 0, stream>>>(
        mapped_toks, mapped_poss, d_tok_in, d_pos_ids, d_sp, d_use_pen, sp_val, use_pen, count);
}

void launch_vb1_dflash2_prepare_embed_norm0(
    const VocabBlockV1Handle* vb1, const float* norm0_w, const int32_t* d_anchor_tok,
    __nv_bfloat16* d_draft_h, __nv_bfloat16* d_draft_norm,
    int B, int mask_token_id, float rms_eps, cudaStream_t stream
) {
    if (!vb1 || B <= 0) return;
    const auto v = vb1->owner.view();
    const int threads = (v.n_chunks <= 32) ? 32 : 64;
    nemo_vb1_dflash2_embed_norm0_kernel<<<B, threads, 0, stream>>>(
        v, norm0_w, d_anchor_tok, d_draft_h, d_draft_norm, B, mask_token_id, rms_eps, true);
}

void launch_vb1_batch_dflash2_embed_norm0(
    const VocabBlockV1Handle* vb1, const float* norm0_w, const int32_t* tok_ids,
    __nv_bfloat16* d_draft_h, __nv_bfloat16* d_draft_norm,
    int T, float rms_eps, cudaStream_t stream
) {
    if (!vb1 || T <= 0) return;
    const auto v = vb1->owner.view();
    const int threads = (v.n_chunks <= 32) ? 32 : 64;
    nemo_vb1_dflash2_embed_norm0_kernel<<<T, threads, 0, stream>>>(
        v, norm0_w, tok_ids, d_draft_h, d_draft_norm, T, 0, rms_eps, false);
}

// ============================================================================
// Wave N7: High-Throughput Cold Prefill + Cold-KV Row-Major `layer_prefill` Kernels
//   (sm_120a, <= 45 KB static SMEM, 0 B spills/stack, 0 [R+UR] traps)
// ============================================================================
namespace {

__device__ __forceinline__ uint32_t n7_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void n7_cp_async_cg_16_u32(uint32_t dst_smem, const void* src_gmem, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_smem), "l"(src_gmem) : "memory");
    } else {
        asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};\n" :: "r"(dst_smem) : "memory");
    }
#else
    if (pred) {
        *reinterpret_cast<uint4*>(static_cast<uintptr_t>(dst_smem)) = *reinterpret_cast<const uint4*>(src_gmem);
    } else {
        *reinterpret_cast<uint4*>(static_cast<uintptr_t>(dst_smem)) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void n7_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void n7_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void n7_ldmatrix_x4(uint32_t (&r)[4], uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr));
#else
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ uint32_t n7_i8x2_to_f16x2_u32(int8_t a, int8_t b) {
    const __half2 h = __floats2half2_rn(static_cast<float>(a), static_cast<float>(b));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t n7_f32x2_to_f16x2_u32(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Exact bit-for-bit int8x2 -> half2 via IEEE-754 FP16 1024-bias trick (0 ULP for all [-128..127]):
//   0x6400 | ((uint8_t)s ^ 0x80) = FP16(1152 + s); subtracting FP16(1152) (0x6480) yields exact FP16(s).
__device__ __forceinline__ uint32_t n8_u16_i8x2_to_f16x2_u32(uint16_t raw2) {
    uint32_t pk;
    asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(pk) : "r"(static_cast<uint32_t>(raw2)));
    pk ^= 0x64806480u;
    const uint32_t kBias = 0x64806480u;
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&pk), *reinterpret_cast<const __half2*>(&kBias));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint16_t n7_half_to_sortable_u16(__half h) {
    float f = __half2float(h);
    if (!isfinite(f)) {
        if (isnan(f)) return 0u;
    }
    const uint16_t bits = __half_as_ushort(h);
    if (bits == 0x8000u) return 0x8000u; // -0.0 -> +0.0
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
}

// ----------------------------------------------------------------------------
// Wave N7-2: 2-Stage cp.async BK=32 K8V8 Flash-MQA Prefill (VRAM + Cold-KV!)
//   - 44.0 KB static SMEM (<= 48 KB), 128 threads (4 warps), 2 CTAs/SM w/ MaxShared
//   - XOR-swizzled sh_K / sh_V (0 bank conflicts, 0 B padding)
//   - Zero Split-K SMEM sync on Q@K^T; all-128-thread parallel warp-shuffle softmax
// ----------------------------------------------------------------------------
template <bool IS_COLD8>
static __global__ __launch_bounds__(128, 2)
void nemo_n7_nope_mqa_prefill_k8v8_kernel(
    const __half*  __restrict__ Q,             // [T, Hq, 256]
    // VRAM paged pointers (used when !IS_COLD8)
    const int8_t*  __restrict__ K_pages_i8,    // [P, 512, 256]
    const int8_t*  __restrict__ V_pages_i8,    // [P, 512, 256]
    const float*   __restrict__ K_scales,      // [P, 512]
    const float*   __restrict__ V_scales,      // [P, 512]
    const int32_t* __restrict__ page_table,    // [max_pages]
    // Cold-KV 8-tok micro-page pointers (used when IS_COLD8)
    const uint8_t* __restrict__ d_hot_kv,      // [cap, 4096]
    const float*   __restrict__ d_hot_sc,      // [cap, 16]
    const int32_t* __restrict__ d_blk_to_slot, // nullptr = Row-Major linear pool
    int max_blocks,
    const uint8_t* __restrict__ d_host_kv_uva,
    const float*   __restrict__ d_host_sc_uva,
    const int32_t* __restrict__ d_blk_to_ram_slot,
    // Common
    const int32_t* __restrict__ pos_ids,       // [T]
    const int32_t* __restrict__ sparse_idx,    // optional [T, topk]
    int topk,
    __half*        __restrict__ out,           // [T, Hq, 256]
    int T, int Hq, float scale
) {
    constexpr int HQ_MAX = 16;
    constexpr int D      = 256;
    constexpr int BK     = 32;
    constexpr int D_PAD  = 264;

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tr   = lane & 3;                      // 0..3

    const int causal_len  = __ldg(pos_ids + t) + 1;
    const bool use_sparse = (sparse_idx != nullptr) && (causal_len > topk);
    const int total_items = use_sparse ? topk : causal_len;
    const int32_t* srow   = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;

    __shared__ __align__(16) __half  sh_Q[HQ_MAX][D_PAD];   //  8,448 B
    __shared__ __align__(16) int8_t  sh_K[2][BK][D];        // 16,384 B
    __shared__ __align__(16) int8_t  sh_V[2][BK][D];        // 16,384 B
    __shared__ __align__(16) float   sh_S[HQ_MAX][BK];      //  2,048 B
    __shared__ __align__(16) __half  sh_P[HQ_MAX][BK];      //  1,024 B
    __shared__ float   sh_ksc[2][BK];                       //    256 B
    __shared__ float   sh_vsc[2][BK];                       //    256 B
    __shared__ uint8_t sh_val[2][BK];                       //     64 B
    __shared__ float   sh_m[HQ_MAX];                        //     64 B
    __shared__ float   sh_l[HQ_MAX];                        //     64 B
    __shared__ float   sh_alpha[HQ_MAX];                    //     64 B  (Total = 45,056 B <= 48 KB!)

    const __half* q_tok = Q + static_cast<size_t>(t) * Hq * D;
    for (int idx = tid; idx < HQ_MAX * D; idx += 128) {
        const int r = idx >> 8;
        const int c = idx & 255;
        sh_Q[r][c] = (r < Hq) ? __float2half_rn(__half2float(q_tok[static_cast<size_t>(r) * D + c]) * scale)
                              : __float2half_rn(0.0f);
    }
    if (tid < HQ_MAX) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    const uint32_t sK_base = n7_smem_u32(&sh_K[0][0][0]);
    const uint32_t sV_base = n7_smem_u32(&sh_V[0][0][0]);

    auto issue_kv_tile = [&](int st, int base) {
        const int n_cur = min(BK, total_items - base);
        const int c_chunk = tid & 15; // 0..15 (16B chunk in D=256)
        const int j_local = tid >> 4; // 0..7
        const uint32_t st_off = static_cast<uint32_t>(st * (BK * D));

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int j = pass * 8 + j_local;
            const int sw_c = c_chunk ^ (j & 7);
            const uint32_t dst_k = sK_base + st_off + static_cast<uint32_t>(j * D + sw_c * 16);
            const uint32_t dst_v = sV_base + st_off + static_cast<uint32_t>(j * D + sw_c * 16);

            int32_t pos = -1;
            if (j < n_cur) {
                pos = use_sparse ? __ldg(srow + base + j) : (base + j);
                if (pos < 0 || pos >= causal_len) pos = -1;
            }

            if constexpr (!IS_COLD8) {
                if (pos >= 0) {
                    const int page_id = __ldg(page_table + (pos >> 9));
                    const int slot    = pos & 511;
                    const size_t tok_idx = static_cast<size_t>(page_id) * 512ULL + slot;
                    const size_t byte_off = tok_idx * D + static_cast<size_t>(c_chunk) * 16ULL;
                    n7_cp_async_cg_16_u32(dst_k, K_pages_i8 + byte_off, true);
                    n7_cp_async_cg_16_u32(dst_v, V_pages_i8 + byte_off, true);
                    if (c_chunk == 0) {
                        sh_ksc[st][j] = __ldg(K_scales + tok_idx);
                        sh_vsc[st][j] = __ldg(V_scales + tok_idx);
                        sh_val[st][j] = 1u;
                    }
                } else {
                    n7_cp_async_cg_16_u32(dst_k, nullptr, false);
                    n7_cp_async_cg_16_u32(dst_v, nullptr, false);
                    if (c_chunk == 0) {
                        sh_ksc[st][j] = 0.0f;
                        sh_vsc[st][j] = 0.0f;
                        sh_val[st][j] = 0u;
                    }
                }
            } else {
                bool valid_tok = false;
                bool use_uva   = false;
                int32_t blk_idx = -1;
                int32_t kv_idx  = -1;
                int32_t sub     = 0;
                if (pos >= 0) {
                    const int32_t blk = pos >> 3;
                    if (blk < max_blocks) {
                        sub = pos & 7;
                        if (d_blk_to_slot != nullptr) {
                            const int32_t slot = __ldg(d_blk_to_slot + blk);
                            if (slot >= 0) {
                                blk_idx = slot;
                                kv_idx  = slot;
                                valid_tok = true;
                            } else if (d_host_kv_uva != nullptr) {
                                use_uva = true;
                                blk_idx = blk;
                                kv_idx  = (d_blk_to_ram_slot != nullptr) ? __ldg(d_blk_to_ram_slot + blk) : blk;
                                valid_tok = (kv_idx >= 0);
                            }
                        } else if (d_host_kv_uva == nullptr) {
                            // Row-Major layer_prefill direct linear GPU pool (`slot == blk`)
                            blk_idx = blk;
                            kv_idx  = blk;
                            valid_tok = true;
                        }
                    }
                }

                if (valid_tok) {
                    const uint8_t* kv_base = use_uva ? d_host_kv_uva : d_hot_kv;
                    const float*   sc_base = use_uva ? d_host_sc_uva : d_hot_sc;
                    const uint8_t* blk_p   = kv_base + static_cast<size_t>(kv_idx) * 4096ULL;
                    const uint8_t* k_src   = blk_p + static_cast<size_t>(sub) * 256ULL + static_cast<size_t>(c_chunk) * 16ULL;
                    const uint8_t* v_src   = blk_p + 2048ULL + static_cast<size_t>(sub) * 256ULL + static_cast<size_t>(c_chunk) * 16ULL;
                    if (!use_uva) {
                        n7_cp_async_cg_16_u32(dst_k, k_src, true);
                        n7_cp_async_cg_16_u32(dst_v, v_src, true);
                    } else {
                        // UVA pinned host memory: direct uint4 copy (safe on all WDDM/UVA setups)
                        *reinterpret_cast<uint4*>(&sh_K[st][j][sw_c * 16]) = *reinterpret_cast<const uint4*>(k_src);
                        *reinterpret_cast<uint4*>(&sh_V[st][j][sw_c * 16]) = *reinterpret_cast<const uint4*>(v_src);
                    }
                    if (c_chunk == 0) {
                        const size_t sc_off = static_cast<size_t>(blk_idx) * 16ULL;
                        sh_ksc[st][j] = __ldg(sc_base + sc_off + sub);
                        sh_vsc[st][j] = __ldg(sc_base + sc_off + 8 + sub);
                        sh_val[st][j] = 1u;
                    }
                } else {
                    n7_cp_async_cg_16_u32(dst_k, nullptr, false);
                    n7_cp_async_cg_16_u32(dst_v, nullptr, false);
                    if (c_chunk == 0) {
                        sh_ksc[st][j] = 0.0f;
                        sh_vsc[st][j] = 0.0f;
                        sh_val[st][j] = 0u;
                    }
                }
            }
        }
        n7_cp_async_commit();
    };

    float o[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    if (total_items > 0) {
        issue_kv_tile(0, 0);
        n7_cp_async_wait<0>();
        __syncthreads();
    }

    int tile_idx = 0;
    for (int base = 0; base < total_items; base += BK, ++tile_idx) {
        const int cur = tile_idx & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (base + BK < total_items);

        // Pipeline next BK=32 tile from HBM while computing Q@K^T + Softmax + P@V on `cur`!
        if (has_nxt) {
            issue_kv_tile(nxt, base + BK);
        }

        // 1) Q[16, 256] @ K[cur][32, 256]^T: 4 warps split N=32 (8 keys/warp), full K=256 (0 Split-K sync!)
        {
            const int n_off = warp * 8;
            const int k_row = n_off + g;
            const int sw_row = k_row & 7;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < D; ks += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_Q[g][ks + tr * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_Q[g + 8][ks + tr * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_Q[g][ks + 8 + tr * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_Q[g + 8][ks + 8 + tr * 2]);

                const int c_sw = ((ks >> 4) ^ sw_row) * 16;
                const int8_t* kp = &sh_K[cur][k_row][c_sw];
                const uint32_t b0 = n7_i8x2_to_f16x2_u32(kp[tr * 2],     kp[tr * 2 + 1]);
                const uint32_t b1 = n7_i8x2_to_f16x2_u32(kp[8 + tr * 2], kp[8 + tr * 2 + 1]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const int col0 = n_off + tr * 2;
            const float ksc0 = sh_ksc[cur][col0];
            const float ksc1 = sh_ksc[cur][col0 + 1];
            sh_S[g][col0]         = s0 * ksc0;
            sh_S[g][col0 + 1]     = s1 * ksc1;
            sh_S[g + 8][col0]     = s2 * ksc0;
            sh_S[g + 8][col0 + 1] = s3 * ksc1;
        }
        __syncthreads();

        // 2) All-128-thread parallel warp-shuffle Online Softmax (4 warps x 4 rows = 16 heads, 32 lanes = 32 keys!)
        {
            const bool v_lane = (sh_val[cur][lane] != 0u);
            #pragma unroll
            for (int rp = 0; rp < 4; ++rp) {
                const int r = warp + rp * 4;
                const float sv = v_lane ? sh_S[r][lane] : -1e30f;
                float m_tile = sv;
                #pragma unroll
                for (int o_sh = 16; o_sh > 0; o_sh >>= 1) {
                    m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, o_sh));
                }
                const float m_old = sh_m[r];
                const float m_new = fmaxf(m_old, m_tile);
                const float alpha = (m_new > -1e29f) ? expf(m_old - m_new) : 1.0f;
                const float p = v_lane ? expf(sv - m_new) : 0.0f;
                float l_tile = p;
                #pragma unroll
                for (int o_sh = 16; o_sh > 0; o_sh >>= 1) {
                    l_tile += __shfl_xor_sync(0xffffffffu, l_tile, o_sh);
                }
                sh_P[r][lane] = __float2half_rn(p);
                if (lane == 0) {
                    sh_m[r]     = m_new;
                    sh_l[r]     = sh_l[r] * alpha + l_tile;
                    sh_alpha[r] = alpha;
                }
            }
        }
        __syncthreads();

        // 3) Rescale O accumulator ONCE per BK=32 tile & compute P[16, 32] @ V[cur][32, 256]!
        {
            const float ag0 = sh_alpha[g];
            const float ag1 = sh_alpha[g + 8];
            const int w_d0  = warp * 64;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= ag0; o[nt][1] *= ag0;
                o[nt][2] *= ag1; o[nt][3] *= ag1;
            }
            #pragma unroll
            for (int ks = 0; ks < BK; ks += 16) {
                const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_P[g][ks + tr * 2]);
                const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_P[g + 8][ks + tr * 2]);
                const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_P[g][ks + 8 + tr * 2]);
                const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_P[g + 8][ks + 8 + tr * 2]);

                const int r0 = ks + tr * 2;
                const int r1 = r0 + 1;
                const int r2 = r0 + 8;
                const int r3 = r2 + 1;
                const float vs0 = sh_vsc[cur][r0];
                const float vs1 = sh_vsc[cur][r1];
                const float vs2 = sh_vsc[cur][r2];
                const float vs3 = sh_vsc[cur][r3];
                const int sw0 = r0 & 7;
                const int sw1 = r1 & 7;
                const int sw2 = r2 & 7;
                const int sw3 = r3 & 7;

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d_col = w_d0 + nt * 8 + g;
                    const int dc    = d_col >> 4;
                    const int ds    = d_col & 15;
                    const float v0 = static_cast<float>(sh_V[cur][r0][(dc ^ sw0) * 16 + ds]) * vs0;
                    const float v1 = static_cast<float>(sh_V[cur][r1][(dc ^ sw1) * 16 + ds]) * vs1;
                    const float v2 = static_cast<float>(sh_V[cur][r2][(dc ^ sw2) * 16 + ds]) * vs2;
                    const float v3 = static_cast<float>(sh_V[cur][r3][(dc ^ sw3) * 16 + ds]) * vs3;
                    const uint32_t vb0 = n7_f32x2_to_f16x2_u32(v0, v1);
                    const uint32_t vb1 = n7_f32x2_to_f16x2_u32(v2, v3);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                        : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1));
                }
            }
        }

        if (has_nxt) {
            n7_cp_async_wait<0>();
            __syncthreads();
        }
    }

    // 4) Final normalize by 1/l and store Out[t, Hq, 256]
    const float inv_l0 = (sh_l[g] > 0.0f)     ? (1.0f / sh_l[g])     : 0.0f;
    const float inv_l1 = (sh_l[g + 8] > 0.0f) ? (1.0f / sh_l[g + 8]) : 0.0f;
    __half* o_tok = out + static_cast<size_t>(t) * Hq * D;
    const int w_d0 = warp * 64;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = w_d0 + nt * 8 + tr * 2;
        if (g < Hq) {
            *reinterpret_cast<__half2*>(o_tok + static_cast<size_t>(g) * D + c0) =
                __floats2half2_rn(o[nt][0] * inv_l0, o[nt][1] * inv_l0);
        }
        if (g + 8 < Hq) {
            *reinterpret_cast<__half2*>(o_tok + static_cast<size_t>(g + 8) * D + c0) =
                __floats2half2_rn(o[nt][2] * inv_l1, o[nt][3] * inv_l1);
        }
    }
}

// ----------------------------------------------------------------------------
// 256-Thread (8-Warp, 2x Occupancy) 0-ULP Exact K8V8 Flash-MQA Prefill
//   - 44.0 KiB static SMEM (<= 48 KiB), 2 CTAs/SM w/ MaxShared = 512 thr/SM (16 warps/SM vs 8 baseline)
//   - Vectorized uint4 XOR-swizzled `sh_Q`, half-warp `__shfl_sync` broadcast (16x fewer metadata loads)
//   - `ldmatrix.x4` on XOR-swizzled `sh_Q` & bank-free `sh_P[16][40]` + exact `PRMT+XOR+HSUB2` K dequant
//   - Exact sequential `K=0..256` `Q@K^T` (no Split-K2 reordering) + 8-warp FP32 `P@V` (`o[4][4]`) ->
//     strict 0-ULP bit-exact parity with `nemo_n7_nope_mqa_prefill_k8v8_kernel`
// ----------------------------------------------------------------------------
template <bool IS_COLD8>
static __global__ __launch_bounds__(256, 2)
void nemo_n8_nope_mqa_prefill_k8v8_fast_kernel(
    const __half*  __restrict__ Q,             // [T, Hq, 256] (16B aligned)
    const int8_t*  __restrict__ K_pages_i8,    // [P, 512, 256]
    const int8_t*  __restrict__ V_pages_i8,    // [P, 512, 256]
    const float*   __restrict__ K_scales,      // [P, 512]
    const float*   __restrict__ V_scales,      // [P, 512]
    const int32_t* __restrict__ page_table,    // [max_pages]
    const uint8_t* __restrict__ d_hot_kv,      // [cap, 4096]
    const float*   __restrict__ d_hot_sc,      // [cap, 16]
    const int32_t* __restrict__ d_blk_to_slot, // nullptr = Row-Major linear pool
    int max_blocks,
    const uint8_t* __restrict__ d_host_kv_uva,
    const float*   __restrict__ d_host_sc_uva,
    const int32_t* __restrict__ d_blk_to_ram_slot,
    const int32_t* __restrict__ pos_ids,       // [T]
    const int32_t* __restrict__ sparse_idx,    // optional [T, topk]
    int topk,
    __half*        __restrict__ out,           // [T, Hq, 256]
    int T, int Hq, float scale
) {
    constexpr int HQ_MAX = 16;
    constexpr int D      = 256;
    constexpr int BK     = 32;
    constexpr int P_PAD  = 40; // 80 B = 20 banks -> 0 bank conflicts for ldmatrix.x4!

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tr   = lane & 3;                      // 0..3

    __shared__ __align__(16) __half  sh_Q[HQ_MAX][D];     //  8,192 B (XOR-swizzled 16B chunks: c ^ (r & 7))
    __shared__ __align__(16) int8_t  sh_K[2][BK][D];      // 16,384 B
    __shared__ __align__(16) int8_t  sh_V[2][BK][D];      // 16,384 B
    __shared__ __align__(16) float   sh_S[HQ_MAX][BK];    //  2,048 B (single copy, 0 Split-K2 drift!)
    __shared__ __align__(16) __half  sh_P[HQ_MAX][P_PAD]; //  1,280 B
    __shared__ float   sh_ksc[2][BK];                     //    256 B
    __shared__ float   sh_vsc[2][BK];                     //    256 B
    __shared__ uint8_t sh_val[2][BK];                     //     64 B
    __shared__ float   sh_m[HQ_MAX];                      //     64 B
    __shared__ float   sh_l[HQ_MAX];                      //     64 B
    __shared__ float   sh_alpha[HQ_MAX];                  //     64 B (Total = 45,056 B = 44.0 KiB <= 48 KiB!)

    const int causal_len  = __ldg(pos_ids + t) + 1;
    const bool use_sparse = (sparse_idx != nullptr) && (causal_len > topk);
    const int total_items = use_sparse ? topk : causal_len;
    const int32_t* srow   = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;

    const __half* q_tok = Q + static_cast<size_t>(t) * Hq * D;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int vec_idx = p * 256 + tid; // 0..511 (each = 8 halfs = 16 B)
        const int r = vec_idx >> 5;        // 0..15
        const int c = vec_idx & 31;        // 0..31 (16B chunk in D=256)
        const int c_sw = c ^ (r & 7);
        uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
        if (r < Hq) {
            const uint4 raw = *reinterpret_cast<const uint4*>(q_tok + static_cast<size_t>(r) * D + c * 8);
            const __half2* ih2 = reinterpret_cast<const __half2*>(&raw);
            __half2* oh2 = reinterpret_cast<__half2*>(&out_v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __half22float2(ih2[k]);
                oh2[k] = __floats2half2_rn(f.x * scale, f.y * scale);
            }
        }
        *reinterpret_cast<uint4*>(&sh_Q[r][c_sw * 8]) = out_v;
    }
    if (tid < HQ_MAX) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }

    const uint32_t sQ_base = n7_smem_u32(&sh_Q[0][0]);
    const uint32_t sP_base = n7_smem_u32(&sh_P[0][0]);
    const uint32_t sK_base = n7_smem_u32(&sh_K[0][0][0]);
    const uint32_t sV_base = n7_smem_u32(&sh_V[0][0][0]);

    auto issue_kv_tile = [&](int st, int base) {
        const int n_cur    = min(BK, total_items - base);
        const int c_chunk  = tid & 15; // 0..15 (16B chunk in D=256)
        const int j_local  = tid >> 4; // 0..15 (16 keys/pass -> 2 passes!)
        const int src_lane = lane & 16;
        const uint32_t st_off = static_cast<uint32_t>(st * (BK * D));

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int j = pass * 16 + j_local;
            const int sw_c = c_chunk ^ (j & 7);
            const uint32_t dst_k = sK_base + st_off + static_cast<uint32_t>(j * D + sw_c * 16);
            const uint32_t dst_v = sV_base + st_off + static_cast<uint32_t>(j * D + sw_c * 16);

            if constexpr (!IS_COLD8) {
                uint32_t tok_idx_u32 = 0xFFFFFFFFu;
                if (c_chunk == 0) {
                    int32_t pos = -1;
                    if (j < n_cur) {
                        pos = use_sparse ? __ldg(srow + base + j) : (base + j);
                        if (pos < 0 || pos >= causal_len) pos = -1;
                    }
                    if (pos >= 0) {
                        const uint32_t page_id = static_cast<uint32_t>(__ldg(page_table + (pos >> 9)));
                        const uint32_t slot    = static_cast<uint32_t>(pos & 511);
                        tok_idx_u32 = (page_id << 9) | slot;
                        const size_t ti = static_cast<size_t>(tok_idx_u32);
                        sh_ksc[st][j] = __ldg(K_scales + ti);
                        sh_vsc[st][j] = __ldg(V_scales + ti);
                        sh_val[st][j] = 1u;
                    } else {
                        sh_ksc[st][j] = 0.0f;
                        sh_vsc[st][j] = 0.0f;
                        sh_val[st][j] = 0u;
                    }
                }
                tok_idx_u32 = __shfl_sync(0xffffffffu, tok_idx_u32, src_lane);
                if (tok_idx_u32 != 0xFFFFFFFFu) {
                    const size_t byte_off = static_cast<size_t>(tok_idx_u32) * D + static_cast<size_t>(c_chunk) * 16ULL;
                    n7_cp_async_cg_16_u32(dst_k, K_pages_i8 + byte_off, true);
                    n7_cp_async_cg_16_u32(dst_v, V_pages_i8 + byte_off, true);
                } else {
                    n7_cp_async_cg_16_u32(dst_k, nullptr, false);
                    n7_cp_async_cg_16_u32(dst_v, nullptr, false);
                }
            } else {
                uint32_t meta = 0xFFFFFFFFu;
                if (c_chunk == 0) {
                    int32_t pos = -1;
                    if (j < n_cur) {
                        pos = use_sparse ? __ldg(srow + base + j) : (base + j);
                        if (pos < 0 || pos >= causal_len) pos = -1;
                    }
                    bool valid_tok = false;
                    bool use_uva   = false;
                    int32_t blk_idx = -1;
                    int32_t kv_idx  = -1;
                    int32_t sub     = 0;
                    if (pos >= 0) {
                        const int32_t blk = pos >> 3;
                        if (blk < max_blocks) {
                            sub = pos & 7;
                            if (d_blk_to_slot != nullptr) {
                                const int32_t slot = __ldg(d_blk_to_slot + blk);
                                if (slot >= 0) {
                                    blk_idx = slot;
                                    kv_idx  = slot;
                                    valid_tok = true;
                                } else if (d_host_kv_uva != nullptr) {
                                    use_uva = true;
                                    blk_idx = blk;
                                    kv_idx  = (d_blk_to_ram_slot != nullptr) ? __ldg(d_blk_to_ram_slot + blk) : blk;
                                    valid_tok = (kv_idx >= 0);
                                }
                            } else if (d_host_kv_uva == nullptr) {
                                blk_idx = blk;
                                kv_idx  = blk;
                                valid_tok = true;
                            }
                        }
                    }
                    if (valid_tok) {
                        const float* sc_base = use_uva ? d_host_sc_uva : d_hot_sc;
                        const size_t sc_off  = static_cast<size_t>(blk_idx) * 16ULL;
                        sh_ksc[st][j] = __ldg(sc_base + sc_off + sub);
                        sh_vsc[st][j] = __ldg(sc_base + sc_off + 8 + sub);
                        sh_val[st][j] = 1u;
                        meta = (static_cast<uint32_t>(kv_idx) << 4) |
                               (static_cast<uint32_t>(sub) << 1) |
                               (use_uva ? 1u : 0u);
                    } else {
                        sh_ksc[st][j] = 0.0f;
                        sh_vsc[st][j] = 0.0f;
                        sh_val[st][j] = 0u;
                    }
                }
                meta = __shfl_sync(0xffffffffu, meta, src_lane);
                if (meta != 0xFFFFFFFFu) {
                    const bool     use_uva = (meta & 1u) != 0u;
                    const uint32_t sub     = (meta >> 1) & 7u;
                    const uint32_t kv_idx  = meta >> 4;
                    const uint8_t* kv_base = use_uva ? d_host_kv_uva : d_hot_kv;
                    const uint8_t* blk_p   = kv_base + static_cast<size_t>(kv_idx) * 4096ULL;
                    const uint8_t* k_src   = blk_p + static_cast<size_t>(sub) * 256ULL + static_cast<size_t>(c_chunk) * 16ULL;
                    const uint8_t* v_src   = blk_p + 2048ULL + static_cast<size_t>(sub) * 256ULL + static_cast<size_t>(c_chunk) * 16ULL;
                    if (!use_uva) {
                        n7_cp_async_cg_16_u32(dst_k, k_src, true);
                        n7_cp_async_cg_16_u32(dst_v, v_src, true);
                    } else {
                        *reinterpret_cast<uint4*>(&sh_K[st][j][sw_c * 16]) = *reinterpret_cast<const uint4*>(k_src);
                        *reinterpret_cast<uint4*>(&sh_V[st][j][sw_c * 16]) = *reinterpret_cast<const uint4*>(v_src);
                    }
                } else {
                    n7_cp_async_cg_16_u32(dst_k, nullptr, false);
                    n7_cp_async_cg_16_u32(dst_v, nullptr, false);
                }
            }
        }
        n7_cp_async_commit();
    };

    float o[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    if (total_items > 0) {
        issue_kv_tile(0, 0);
        n7_cp_async_wait<0>();
    }
    __syncthreads();

    const int q_r    = lane & 15;
    const int q_c_hi = lane >> 4;
    const int p_r    = lane & 15;
    const int p_c_hi = (lane >> 4) * 8;

    int tile_idx = 0;
    for (int base = 0; base < total_items; base += BK, ++tile_idx) {
        const int cur = tile_idx & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (base + BK < total_items);

        if (has_nxt) {
            issue_kv_tile(nxt, base + BK);
        }

        // 1) Q[16, 256] @ K[cur][32, 256]^T: warps 0..3 run exact sequential K=0..256 (0-ULP parity w/ nemo_n7!)
        //    with `ldmatrix.x4` on XOR-swizzled `sh_Q` and 0-ULP `PRMT+XOR+HSUB2` K conversion.
        if (warp < 4) {
            const int n_off  = warp * 8;
            const int k_row  = n_off + g;
            const int sw_row = k_row & 7;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll 4
            for (int ks = 0; ks < D; ks += 16) {
                const int q_chunk = ((ks >> 3) + q_c_hi) ^ (q_r & 7);
                uint32_t a[4];
                n7_ldmatrix_x4(a, sQ_base + static_cast<uint32_t>((q_r * D + q_chunk * 8) * 2));

                const int c_sw = ((ks >> 4) ^ sw_row) * 16;
                const int8_t* kp = &sh_K[cur][k_row][c_sw];
                const uint32_t b0 = n8_u16_i8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(kp + tr * 2));
                const uint32_t b1 = n8_u16_i8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(kp + 8 + tr * 2));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            }
            const int col0 = n_off + tr * 2;
            const float ksc0 = sh_ksc[cur][col0];
            const float ksc1 = sh_ksc[cur][col0 + 1];
            sh_S[g][col0]         = s0 * ksc0;
            sh_S[g][col0 + 1]     = s1 * ksc1;
            sh_S[g + 8][col0]     = s2 * ksc0;
            sh_S[g + 8][col0 + 1] = s3 * ksc1;
        }
        __syncthreads();

        // 2) All-256-thread parallel Online Softmax (8 warps x 2 rows = 16 heads; 0-ULP parity w/ nemo_n7!)
        {
            const bool v_lane = (sh_val[cur][lane] != 0u);
            #pragma unroll
            for (int rp = 0; rp < 2; ++rp) {
                const int r = warp + rp * 8;
                const float sv = v_lane ? sh_S[r][lane] : -1e30f;
                float m_tile = sv;
                #pragma unroll
                for (int o_sh = 16; o_sh > 0; o_sh >>= 1) {
                    m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, o_sh));
                }
                const float m_old = sh_m[r];
                const float m_new = fmaxf(m_old, m_tile);
                const float alpha = (m_new > -1e29f) ? expf(m_old - m_new) : 1.0f;
                const float p = v_lane ? expf(sv - m_new) : 0.0f;
                float l_tile = p;
                #pragma unroll
                for (int o_sh = 16; o_sh > 0; o_sh >>= 1) {
                    l_tile += __shfl_xor_sync(0xffffffffu, l_tile, o_sh);
                }
                sh_P[r][lane] = __float2half_rn(p);
                if (lane == 0) {
                    sh_m[r]     = m_new;
                    sh_l[r]     = sh_l[r] * alpha + l_tile;
                    sh_alpha[r] = alpha;
                }
            }
        }
        __syncthreads();

        // 3) Rescale O[4][4] & compute P[16, 32] @ (V_i8 * vsc)[cur][32, 256] in FP32 accum (0-ULP parity w/ nemo_n7!)
        {
            const float ag0 = sh_alpha[g];
            const float ag1 = sh_alpha[g + 8];
            const int w_d0  = warp * 32; // 8 warps x 32 cols = 256!
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                o[nt][0] *= ag0; o[nt][1] *= ag0;
                o[nt][2] *= ag1; o[nt][3] *= ag1;
            }
            #pragma unroll
            for (int ks = 0; ks < BK; ks += 16) {
                uint32_t pa[4];
                n7_ldmatrix_x4(pa, sP_base + static_cast<uint32_t>((p_r * P_PAD + ks + p_c_hi) * 2));

                const int r0 = ks + tr * 2;
                const int r1 = r0 + 1;
                const int r2 = r0 + 8;
                const int r3 = r2 + 1;
                const float vs0 = sh_vsc[cur][r0];
                const float vs1 = sh_vsc[cur][r1];
                const float vs2 = sh_vsc[cur][r2];
                const float vs3 = sh_vsc[cur][r3];
                const int sw0 = r0 & 7;
                const int sw1 = r1 & 7;
                const int sw2 = r2 & 7;
                const int sw3 = r3 & 7;

                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int d_col = w_d0 + nt * 8 + g;
                    const int dc    = d_col >> 4;
                    const int ds    = d_col & 15;
                    const float v0 = static_cast<float>(sh_V[cur][r0][(dc ^ sw0) * 16 + ds]) * vs0;
                    const float v1 = static_cast<float>(sh_V[cur][r1][(dc ^ sw1) * 16 + ds]) * vs1;
                    const float v2 = static_cast<float>(sh_V[cur][r2][(dc ^ sw2) * 16 + ds]) * vs2;
                    const float v3 = static_cast<float>(sh_V[cur][r3][(dc ^ sw3) * 16 + ds]) * vs3;
                    const uint32_t vb0 = n7_f32x2_to_f16x2_u32(v0, v1);
                    const uint32_t vb1 = n7_f32x2_to_f16x2_u32(v2, v3);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                        : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]), "r"(vb0), "r"(vb1));
                }
            }
        }

        if (has_nxt) {
            n7_cp_async_wait<0>();
            __syncthreads();
        }
    }

    // 4) Final normalize by 1/l and store Out[t, Hq, 256]
    const float inv_l0 = (sh_l[g] > 0.0f)     ? (1.0f / sh_l[g])     : 0.0f;
    const float inv_l1 = (sh_l[g + 8] > 0.0f) ? (1.0f / sh_l[g + 8]) : 0.0f;
    __half* o_tok = out + static_cast<size_t>(t) * Hq * D;
    const int w_d0 = warp * 32;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c0 = w_d0 + nt * 8 + tr * 2;
        if (g < Hq) {
            *reinterpret_cast<__half2*>(o_tok + static_cast<size_t>(g) * D + c0) =
                __floats2half2_rn(o[nt][0] * inv_l0, o[nt][1] * inv_l0);
        }
        if (g + 8 < Hq) {
            *reinterpret_cast<__half2*>(o_tok + static_cast<size_t>(g + 8) * D + c0) =
                __floats2half2_rn(o[nt][2] * inv_l1, o[nt][3] * inv_l1);
        }
    }
}

// ----------------------------------------------------------------------------
// Wave N7-3a: BQ=64, BK=32 2-Stage cp.async FP8 DSA Scorer (41.5 KB SMEM, 2 CTAs/SM!)
//   - 2x higher K_idx_pages_fp8 reuse vs legacy BQ=32, BK=64
//   - XOR-swizzled 128-byte rows (0 bank conflicts, 0 padding waste)
//   - Supports exact FP32 output (0-bit parity, default ON) AND optional FP16 output (2x less score HBM)
// ----------------------------------------------------------------------------
template <typename OutScoreT>
static __global__ __launch_bounds__(256, 2)
void nemo_n7_dsa_score_fp8_bq64_kernel(
    const __half*  __restrict__ q_idx,              // [T, 4, 128]
    const __half*  __restrict__ w_idx,              // [T, 4]
    const uint8_t* __restrict__ K_idx_pages_fp8,    // [num_pages, 512, 128] E4M3
    const uint8_t* __restrict__ K_idx_scales_ue8,   // [num_pages, 512] UE8M0
    const int32_t* __restrict__ page_table,         // [max_pages]
    const int32_t* __restrict__ pos_ids,            // [T]
    OutScoreT*     __restrict__ scores,             // [T, score_stride]
    int T, int kv_len, int score_stride, float weight_scale
) {
    using namespace kernels::nemochonk;
    constexpr int BQ     = 64;
    constexpr int BK     = 32;
    constexpr int HI     = 4;
    constexpr int DI     = 128;
    constexpr int Q_ROWS = BQ * HI; // 256

    const int q_beg = static_cast<int>(blockIdx.y) * BQ;
    if (q_beg >= T) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tr   = lane & 3;                      // 0..3

    __shared__ __align__(16) uint8_t sh_q_fp8[Q_ROWS][DI]; // 32,768 B (XOR swizzled)
    __shared__ __align__(16) uint8_t sh_k_fp8[2][BK][DI];  //  8,192 B (2-stage cp.async, XOR swizzled)
    __shared__ float   sh_eff_w[Q_ROWS];                   //  1,024 B
    __shared__ float   sh_k_scale[2][BK];                  //    256 B
    __shared__ int32_t sh_pos_q[BQ];                       //    256 B
    __shared__ int32_t sh_q_max_pos;                       //      4 B (Total = 42,500 B <= 48 KB!)

    if (tid == 0) sh_q_max_pos = -1;
    __syncthreads();

    if (warp < 2) {
        const int qi = warp * 32 + lane;
        const int t  = q_beg + qi;
        const int32_t p = (t < T) ? __ldg(pos_ids + t) : -1;
        sh_pos_q[qi] = p;
        int32_t mx = p;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) {
            atomicMax(&sh_q_max_pos, mx);
        }
    }
    __syncthreads();

    const int q_max_pos = sh_q_max_pos;
    if (q_max_pos < 0) return;
    const int k_limit = min(kv_len, q_max_pos + 1);
    const int k_start = static_cast<int>(blockIdx.x) * BK;
    if (k_start >= k_limit) return;

    // Cooperatively load & quantize Q[64, 4, 128] -> XOR-swizzled sh_q_fp8 + sh_eff_w!
    for (int row = warp; row < Q_ROWS; row += 8) {
        const int t_local = row >> 2;
        const int hi      = row & 3;
        const int t       = q_beg + t_local;
        const int c16     = lane >> 2; // 0..7 (16-byte chunk)
        const int sub4    = (lane & 3) * 4;
        const int sw_c    = c16 ^ (row & 7);
        if (t < T) {
            const __half* qptr = q_idx + (static_cast<size_t>(t) * HI + hi) * DI + lane * 4;
            const float v0 = __half2float(qptr[0]);
            const float v1 = __half2float(qptr[1]);
            const float v2 = __half2float(qptr[2]);
            const float v3 = __half2float(qptr[3]);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const uint8_t exp_u8 = ue8m0_ceil_exp_from_amax_e4m3(amax);
            const float inv_sc   = ue8m0_inv_to_f32(exp_u8);
            const uint32_t q4    = f32x4_to_e4m3x4_u32(v0 * inv_sc, v1 * inv_sc, v2 * inv_sc, v3 * inv_sc);
            *reinterpret_cast<uint32_t*>(&sh_q_fp8[row][sw_c * 16 + sub4]) = q4;
            if (lane == 0) {
                sh_eff_w[row] = __half2float(w_idx[static_cast<size_t>(t) * HI + hi]) * weight_scale * ue8m0_to_f32(exp_u8);
            }
        } else {
            *reinterpret_cast<uint32_t*>(&sh_q_fp8[row][sw_c * 16 + sub4]) = 0u;
            if (lane == 0) sh_eff_w[row] = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t sK_base = n7_smem_u32(&sh_k_fp8[0][0][0]);
    const int k_kj   = tid >> 3; // 0..31
    const int k_c16  = tid & 7;  // 0..7
    const int k_sw_c = k_c16 ^ (k_kj & 7);
    const uint32_t sK_wr0 = sK_base + static_cast<uint32_t>(k_kj * DI + k_sw_c * 16);

    auto issue_k_stage = [&](int st, int k_beg) {
        const int s = k_beg + k_kj;
        const uint32_t dst = sK_wr0 + static_cast<uint32_t>(st * (BK * DI));
        if (s < k_limit) {
            const int page_id = __ldg(page_table + (s >> 9));
            const int slot    = s & 511;
            const size_t tok_idx = static_cast<size_t>(page_id) * 512ULL + slot;
            n7_cp_async_cg_16_u32(dst, K_idx_pages_fp8 + tok_idx * DI + k_c16 * 16, true);
            if (k_c16 == 0) {
                sh_k_scale[st][k_kj] = ue8m0_to_f32(__ldg(K_idx_scales_ue8 + tok_idx));
            }
        } else {
            n7_cp_async_cg_16_u32(dst, nullptr, false);
            if (k_c16 == 0) sh_k_scale[st][k_kj] = 0.0f;
        }
        n7_cp_async_commit();
    };

    const int step_k = static_cast<int>(gridDim.x) * BK;
    issue_k_stage(0, k_start);
    n7_cp_async_wait<0>();
    __syncthreads();

    // Each warp owns 8 Q tokens = 32 Q rows = 2 M16 tiles (`mt = 0..1`)!
    const int base_m = warp * 32;
    const bool aligned_stride = ((score_stride & 1) == 0);

    int iter = 0;
    for (int k_beg = k_start; k_beg < k_limit; k_beg += step_k, ++iter) {
        const int cur = iter & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (k_beg + step_k < k_limit);
        if (has_nxt) {
            issue_k_stage(nxt, k_beg + step_k);
        }

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m0     = base_m + mt * 16;
            const int ql_lo  = warp * 8 + mt * 4 + (g >> 2);
            const int ql_hi  = ql_lo + 2;
            const int t_lo   = q_beg + ql_lo;
            const int t_hi   = q_beg + ql_hi;
            const int pos_lo = sh_pos_q[ql_lo];
            const int pos_hi = sh_pos_q[ql_hi];
            const float ew_lo = sh_eff_w[m0 + g];
            const float ew_hi = sh_eff_w[m0 + g + 8];
            const int sw_q0  = (m0 + g) & 7;
            const int sw_q1  = (m0 + g + 8) & 7;

            float d[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                d[nt][0] = 0.0f; d[nt][1] = 0.0f; d[nt][2] = 0.0f; d[nt][3] = 0.0f;
            }

            #pragma unroll
            for (int ks = 0; ks < DI; ks += 32) {
                const int c0 = ks >> 4;
                const int c1 = c0 + 1;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q_fp8[m0 + g][(c0 ^ sw_q0) * 16 + tr * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q_fp8[m0 + g + 8][(c0 ^ sw_q1) * 16 + tr * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q_fp8[m0 + g][(c1 ^ sw_q0) * 16 + tr * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q_fp8[m0 + g + 8][(c1 ^ sw_q1) * 16 + tr * 4]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int kn   = nt * 8 + g;
                    const int sw_k = kn & 7;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_k_fp8[cur][kn][(c0 ^ sw_k) * 16 + tr * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_k_fp8[cur][kn][(c1 ^ sw_k) * 16 + tr * 4]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }

            const bool full_lo = (t_lo < T) && (k_beg + 31 <= pos_lo) && (k_beg + 32 <= k_limit);
            const bool full_hi = (t_hi < T) && (k_beg + 31 <= pos_hi) && (k_beg + 32 <= k_limit);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float v0 = ew_lo * fmaxf(d[nt][0], 0.0f);
                float v1 = ew_lo * fmaxf(d[nt][1], 0.0f);
                float v2 = ew_hi * fmaxf(d[nt][2], 0.0f);
                float v3 = ew_hi * fmaxf(d[nt][3], 0.0f);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 4); v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 4); v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
                if ((g & 3) == 0) {
                    const int kj0 = nt * 8 + tr * 2;
                    const int s0  = k_beg + kj0;
                    const float ks0 = sh_k_scale[cur][kj0];
                    const float ks1 = sh_k_scale[cur][kj0 + 1];
                    const float r0 = v0 * ks0, r1 = v1 * ks1;
                    const float r2 = v2 * ks0, r3 = v3 * ks1;
                    if constexpr (std::is_same_v<OutScoreT, float>) {
                        if (full_lo && aligned_stride) {
                            *reinterpret_cast<float2*>(scores + static_cast<size_t>(t_lo) * score_stride + s0) = make_float2(r0, r1);
                        } else if (t_lo < T) {
                            const int s1 = s0 + 1;
                            float* row_lo = scores + static_cast<size_t>(t_lo) * score_stride;
                            if (s0 <= pos_lo && s0 < k_limit) row_lo[s0] = r0;
                            else if (s0 < kv_len) row_lo[s0] = __uint_as_float(0xFF800000u);
                            if (s1 <= pos_lo && s1 < k_limit) row_lo[s1] = r1;
                            else if (s1 < kv_len) row_lo[s1] = __uint_as_float(0xFF800000u);
                        }
                        if (full_hi && aligned_stride) {
                            *reinterpret_cast<float2*>(scores + static_cast<size_t>(t_hi) * score_stride + s0) = make_float2(r2, r3);
                        } else if (t_hi < T) {
                            const int s1 = s0 + 1;
                            float* row_hi = scores + static_cast<size_t>(t_hi) * score_stride;
                            if (s0 <= pos_hi && s0 < k_limit) row_hi[s0] = r2;
                            else if (s0 < kv_len) row_hi[s0] = __uint_as_float(0xFF800000u);
                            if (s1 <= pos_hi && s1 < k_limit) row_hi[s1] = r3;
                            else if (s1 < kv_len) row_hi[s1] = __uint_as_float(0xFF800000u);
                        }
                    } else {
                        const __half neg_inf = __ushort_as_half(0xFC00u);
                        if (full_lo && aligned_stride) {
                            *reinterpret_cast<__half2*>(scores + static_cast<size_t>(t_lo) * score_stride + s0) = __floats2half2_rn(r0, r1);
                        } else if (t_lo < T) {
                            const int s1 = s0 + 1;
                            __half* row_lo = scores + static_cast<size_t>(t_lo) * score_stride;
                            if (s0 <= pos_lo && s0 < k_limit) row_lo[s0] = __float2half_rn(r0);
                            else if (s0 < kv_len) row_lo[s0] = neg_inf;
                            if (s1 <= pos_lo && s1 < k_limit) row_lo[s1] = __float2half_rn(r1);
                            else if (s1 < kv_len) row_lo[s1] = neg_inf;
                        }
                        if (full_hi && aligned_stride) {
                            *reinterpret_cast<__half2*>(scores + static_cast<size_t>(t_hi) * score_stride + s0) = __floats2half2_rn(r2, r3);
                        } else if (t_hi < T) {
                            const int s1 = s0 + 1;
                            __half* row_hi = scores + static_cast<size_t>(t_hi) * score_stride;
                            if (s0 <= pos_hi && s0 < k_limit) row_hi[s0] = __float2half_rn(r2);
                            else if (s0 < kv_len) row_hi[s0] = neg_inf;
                            if (s1 <= pos_hi && s1 < k_limit) row_hi[s1] = __float2half_rn(r3);
                            else if (s1 < kv_len) row_hi[s1] = neg_inf;
                        }
                    }
                }
            }
        }

        if (has_nxt) {
            n7_cp_async_wait<0>();
            __syncthreads();
        }
    }
}

// ----------------------------------------------------------------------------
// Wave N7-3b: Fast 16-bit (11-bit MSB + 5-bit LSB) FP16 DSA Radix Top-K (28.5 KB SMEM, 3 CTAs/SM!)
// ----------------------------------------------------------------------------
static __global__ __launch_bounds__(256, 2)
void nemo_n7_dsa_topk_fp16_kernel(
    const __half*  __restrict__ scores,    // [T, score_stride] FP16
    const int32_t* __restrict__ pos_ids,   // [T]
    int32_t*       __restrict__ topk_indices, // [T, topk]
    int T, int kv_len, int score_stride, int topk
) {
    using namespace kernels::nemochonk;
    constexpr int kMaxCand = 4096;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int causal_len = min(kv_len, __ldg(pos_ids + t) + 1);
    int32_t* out_row = topk_indices + static_cast<size_t>(t) * topk;
    if (causal_len <= topk) {
        for (int i = tid; i < topk; i += 256) out_row[i] = (i < causal_len) ? i : -1;
        return;
    }

    const __half* srow = scores + static_cast<size_t>(t) * score_stride;

    __shared__ uint32_t sh_hist[2048];      //  8,192 B (11-bit MSB)
    __shared__ uint8_t  sh_cand_lsb[kMaxCand]; // 4,096 B (5-bit LSB)
    __shared__ int32_t  sh_cand_idx[kMaxCand]; // 16,384 B
    __shared__ uint32_t sh_lsb_hist[32];    //    128 B
    __shared__ uint32_t sh_bin;
    __shared__ int32_t  sh_gt, sh_cnt, sh_rem, sh_gt_base, sh_eq_base;
    __shared__ int32_t  sh_warp_gt[2][8];
    __shared__ int32_t  sh_warp_eq[2][8];   // Total = 28,960 B (~28.3 KB -> 3 CTAs/SM!)

    #pragma unroll
    for (int i = 0; i < 8; ++i) sh_hist[tid + i * 256] = 0u;
    __syncthreads();

    const int n8 = causal_len >> 3;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    if (aligned16) {
        const uint4* srow8 = reinterpret_cast<const uint4*>(srow);
        for (int i8 = tid; i8 < n8; i8 += 256) {
            const uint4 raw = srow8[i8];
            const __half* h = reinterpret_cast<const __half*>(&raw);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                atomicAdd(&sh_hist[n7_half_to_sortable_u16(h[u]) >> 5], 1u);
            }
        }
        for (int s = (n8 << 3) + tid; s < causal_len; s += 256) {
            atomicAdd(&sh_hist[n7_half_to_sortable_u16(srow[s]) >> 5], 1u);
        }
    } else {
        for (int s = tid; s < causal_len; s += 256) {
            atomicAdd(&sh_hist[n7_half_to_sortable_u16(srow[s]) >> 5], 1u);
        }
    }
    __syncthreads();

    dsa_radix_find_bin_desc<2048>(sh_hist, topk, tid, warp, lane, sh_warp_gt[0], sh_bin, sh_gt, sh_cnt, sh_rem);
    const uint32_t bin0 = sh_bin;
    const int32_t  gt0  = sh_gt;
    const int32_t  c0   = sh_cnt;
    const int32_t  rem0 = sh_rem;

    if (tid == 0) { sh_gt_base = 0; sh_eq_base = 0; }
    if (tid < 32) sh_lsb_hist[tid] = 0u;
    __syncthreads();

    if (c0 <= kMaxCand) {
        int iter = 0;
        for (int s0 = 0; s0 < causal_len; s0 += 1024, ++iter) {
            const int buf = iter & 1;
            const int sb  = s0 + tid * 4;
            uint16_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            uint32_t m_gt = 0u, m_eq = 0u;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (sb + u < causal_len) {
                    const uint16_t ku = n7_half_to_sortable_u16(srow[sb + u]);
                    if (u == 0) k0 = ku; else if (u == 1) k1 = ku; else if (u == 2) k2 = ku; else k3 = ku;
                    const uint32_t bu = ku >> 5;
                    if (bu > bin0) m_gt |= (1u << u);
                    else if (bu == bin0) m_eq |= (1u << u);
                }
            }
            if (m_eq) {
                if (m_eq & 1u) atomicAdd(&sh_lsb_hist[k0 & 31u], 1u);
                if (m_eq & 2u) atomicAdd(&sh_lsb_hist[k1 & 31u], 1u);
                if (m_eq & 4u) atomicAdd(&sh_lsb_hist[k2 & 31u], 1u);
                if (m_eq & 8u) atomicAdd(&sh_lsb_hist[k3 & 31u], 1u);
            }
            const int32_t my_gt = __popc(m_gt);
            const int32_t my_eq = __popc(m_eq);
            int32_t w_gt = my_gt, w_eq = my_eq;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int32_t ug = __shfl_up_sync(0xffffffffu, w_gt, o);
                const int32_t ue = __shfl_up_sync(0xffffffffu, w_eq, o);
                if (lane >= o) { w_gt += ug; w_eq += ue; }
            }
            const int32_t base_gt = sh_gt_base;
            const int32_t base_eq = sh_eq_base;
            if (lane == 31) {
                sh_warp_gt[buf][warp] = w_gt;
                sh_warp_eq[buf][warp] = w_eq;
            }
            __syncthreads();
            if (warp == 0) {
                const int32_t wg = (lane < 8) ? sh_warp_gt[buf][lane] : 0;
                const int32_t we = (lane < 8) ? sh_warp_eq[buf][lane] : 0;
                int32_t sg = wg, se = we;
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                    const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                    if (lane >= o) { sg += ug; se += ue; }
                }
                if (lane < 8) {
                    sh_warp_gt[buf][lane] = sg - wg;
                    sh_warp_eq[buf][lane] = se - we;
                }
                if (lane == 7) {
                    sh_gt_base = base_gt + sg;
                    sh_eq_base = base_eq + se;
                }
            }
            __syncthreads();
            if (m_gt | m_eq) {
                int32_t dst_gt = base_gt + sh_warp_gt[buf][warp] + (w_gt - my_gt);
                int32_t dst_eq = base_eq + sh_warp_eq[buf][warp] + (w_eq - my_eq);
                auto emit = [&](int u, uint16_t ku) {
                    if (m_gt & (1u << u)) {
                        if (dst_gt < gt0) out_row[dst_gt] = sb + u;
                        ++dst_gt;
                    } else if (m_eq & (1u << u)) {
                        if (dst_eq < c0) {
                            sh_cand_lsb[dst_eq] = static_cast<uint8_t>(ku & 31u);
                            sh_cand_idx[dst_eq] = sb + u;
                        }
                        ++dst_eq;
                    }
                };
                emit(0, k0); emit(1, k1); emit(2, k2); emit(3, k3);
            }
        }
        __syncthreads();

        if (rem0 == c0) {
            for (int i = tid; i < c0; i += 256) out_row[gt0 + i] = sh_cand_idx[i];
            return;
        }

        // Single-warp 32-bin descending cutoff (0 extra global reads!)
        if (tid == 0) {
            int32_t run = 0;
            uint32_t cut_lsb = 0u;
            int32_t  rem_eq_v = rem0;
            for (int b = 31; b >= 0; --b) {
                const int32_t cb = static_cast<int32_t>(sh_lsb_hist[b]);
                if (run + cb >= rem0) {
                    cut_lsb  = static_cast<uint32_t>(b);
                    rem_eq_v = rem0 - run;
                    break;
                }
                run += cb;
            }
            sh_bin     = cut_lsb;
            sh_gt      = run;
            sh_rem     = rem_eq_v;
            sh_gt_base = 0;
            sh_eq_base = 0;
        }
        __syncthreads();

        const uint8_t cut_lsb = static_cast<uint8_t>(sh_bin);
        const int32_t gt1     = sh_gt;
        const int32_t rem_eq  = sh_rem;

        int c_iter = 0;
        for (int i0 = 0; i0 < c0; i0 += 256, ++c_iter) {
            const int buf = c_iter & 1;
            const int i = i0 + tid;
            bool is_gt = false, is_eq = false;
            int32_t orig_s = 0;
            if (i < c0) {
                const uint8_t lb = sh_cand_lsb[i];
                orig_s = sh_cand_idx[i];
                is_gt  = (lb > cut_lsb);
                is_eq  = (lb == cut_lsb);
            }
            const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
            const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
            const int32_t base_gt = sh_gt_base;
            const int32_t base_eq = sh_eq_base;
            if (lane == 0) {
                sh_warp_gt[buf][warp] = __popc(m_gt);
                sh_warp_eq[buf][warp] = __popc(m_eq);
            }
            __syncthreads();
            if (warp == 0) {
                const int32_t wg = (lane < 8) ? sh_warp_gt[buf][lane] : 0;
                const int32_t we = (lane < 8) ? sh_warp_eq[buf][lane] : 0;
                int32_t sg = wg, se = we;
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                    const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                    if (lane >= o) { sg += ug; se += ue; }
                }
                if (lane < 8) {
                    sh_warp_gt[buf][lane] = sg - wg;
                    sh_warp_eq[buf][lane] = se - we;
                }
                if (lane == 7) {
                    sh_gt_base = base_gt + sg;
                    sh_eq_base = base_eq + se;
                }
            }
            __syncthreads();
            if (is_gt) {
                const int32_t dst = base_gt + sh_warp_gt[buf][warp] + l_gt;
                if (dst < gt1) out_row[gt0 + dst] = orig_s;
            } else if (is_eq) {
                const int32_t epos = base_eq + sh_warp_eq[buf][warp] + l_eq;
                if (epos < rem_eq) out_row[gt0 + gt1 + epos] = orig_s;
            }
        }
        return;
    }

    // Fallback when c0 > 4096 (e.g. heavily tied scores): 1 extra scan for 5-bit LSB hist + gather
    for (int s = tid; s < causal_len; s += 256) {
        const uint16_t k = n7_half_to_sortable_u16(srow[s]);
        if ((k >> 5) == bin0) atomicAdd(&sh_lsb_hist[k & 31u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int32_t run = 0;
        uint32_t cut_lsb = 0u;
        int32_t  rem_eq_v = rem0;
        for (int b = 31; b >= 0; --b) {
            const int32_t cb = static_cast<int32_t>(sh_lsb_hist[b]);
            if (run + cb >= rem0) {
                cut_lsb  = static_cast<uint32_t>(b);
                rem_eq_v = rem0 - run;
                break;
            }
            run += cb;
        }
        sh_bin = (bin0 << 5) | cut_lsb;
        sh_gt  = topk - rem_eq_v;
        sh_rem = rem_eq_v;
        sh_gt_base = 0;
        sh_eq_base = 0;
    }
    __syncthreads();
    const uint16_t thresh = static_cast<uint16_t>(sh_bin);
    const int32_t  gt_cnt = sh_gt;
    const int32_t  rem_eq = sh_rem;
    int f_iter = 0;
    for (int s0 = 0; s0 < causal_len; s0 += 256, ++f_iter) {
        const int buf = f_iter & 1;
        const int s = s0 + tid;
        bool is_gt = false, is_eq = false;
        if (s < causal_len) {
            const uint16_t k = n7_half_to_sortable_u16(srow[s]);
            is_gt = (k > thresh);
            is_eq = (k == thresh);
        }
        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
        const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
        const int32_t base_gt = sh_gt_base;
        const int32_t base_eq = sh_eq_base;
        if (lane == 0) {
            sh_warp_gt[buf][warp] = __popc(m_gt);
            sh_warp_eq[buf][warp] = __popc(m_eq);
        }
        __syncthreads();
        if (warp == 0) {
            const int32_t wg = (lane < 8) ? sh_warp_gt[buf][lane] : 0;
            const int32_t we = (lane < 8) ? sh_warp_eq[buf][lane] : 0;
            int32_t sg = wg, se = we;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                if (lane >= o) { sg += ug; se += ue; }
            }
            if (lane < 8) {
                sh_warp_gt[buf][lane] = sg - wg;
                sh_warp_eq[buf][lane] = se - we;
            }
            if (lane == 7) {
                sh_gt_base = base_gt + sg;
                sh_eq_base = base_eq + se;
            }
        }
        __syncthreads();
        if (is_gt) {
            const int32_t dst = base_gt + sh_warp_gt[buf][warp] + l_gt;
            if (dst < gt_cnt) out_row[dst] = s;
        } else if (is_eq) {
            const int32_t eq_pos = base_eq + sh_warp_eq[buf][warp] + l_eq;
            if (eq_pos < rem_eq) out_row[gt_cnt + eq_pos] = s;
        }
    }
}

// ----------------------------------------------------------------------------
// Wave N7-4a: 3-Stage cp.async BM=64, BN=64, BK=32 FP16-TC Small-Proj GEMM
//   (24.0 KB SMEM, 0 bank conflicts, 4 CTAs/SM, ldmatrix.x4, exact FP32 accum!)
//   Used for MoE Router (P=1, float) & DSA Triple (P=3, __half) at T > 16, H % 32 == 0.
// ----------------------------------------------------------------------------
template <int P_OUT, typename OutT>
static __global__ __launch_bounds__(256, 2)
void nemo_n7_small_proj_cpasync_64x64_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W0, OutT* __restrict__ Y0, int N0,
    const __half* __restrict__ W1, OutT* __restrict__ Y1, int N1,
    const __half* __restrict__ W2, OutT* __restrict__ Y2, int N2,
    int T, int H
) {
    constexpr int BM     = 64;
    constexpr int BN     = 64;
    constexpr int BK     = 32;
    constexpr int STAGES = 3;
    constexpr int A_ST   = BM * BK * 2; // 4,096 B
    constexpr int B_ST   = BN * BK * 2; // 4,096 B
    constexpr int ST_B   = A_ST + B_ST; // 8,192 B (Total = 24,576 B = 24.0 KB!)

    const int nt0 = (N0 + BN - 1) / BN;
    const int nt1 = (P_OUT >= 2) ? ((N1 + BN - 1) / BN) : 0;
    const int tile_n = static_cast<int>(blockIdx.x);
    const int m0     = static_cast<int>(blockIdx.y) * BM;
    if (m0 >= T) return;

    const __half* W = W0;
    OutT*         Y = Y0;
    int           N = N0;
    int          n0 = tile_n * BN;
    if constexpr (P_OUT >= 2) {
        if (tile_n >= nt0) {
            if constexpr (P_OUT == 3) {
                if (tile_n >= nt0 + nt1) {
                    W = W2; Y = Y2; N = N2; n0 = (tile_n - nt0 - nt1) * BN;
                } else {
                    W = W1; Y = Y1; N = N1; n0 = (tile_n - nt0) * BN;
                }
            } else {
                W = W1; Y = Y1; N = N1; n0 = (tile_n - nt0) * BN;
            }
        }
    }
    if (n0 >= N) return;

    __shared__ __align__(16) uint8_t smem[STAGES * ST_B];
    const uint32_t smem_base = n7_smem_u32(smem);

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int wm   = warp >> 2;                     // 0..1 (WM = 32 -> MT = 2)
    const int wn   = warp & 3;                      // 0..3 (WN = 16 -> NT = 2)

    const int r_ld   = tid >> 2; // 0..63
    const int c_ld   = tid & 3;  // 0..3 (8 halves = 16B)
    const int sw_ld  = c_ld ^ ((r_ld >> 1) & 3);
    const bool predA = (m0 + r_ld) < T;
    const bool predB = (n0 + r_ld) < N;

    const __half* gA = X + static_cast<size_t>(predA ? (m0 + r_ld) : 0) * H + c_ld * 8;
    const __half* gB = W + static_cast<size_t>(predB ? (n0 + r_ld) : 0) * H + c_ld * 8;
    const uint32_t sA_wr = smem_base + static_cast<uint32_t>(r_ld * (BK * 2) + sw_ld * 16);
    const uint32_t sB_wr = smem_base + A_ST + static_cast<uint32_t>(r_ld * (BK * 2) + sw_ld * 16);

    const int lrow   = lane & 15;
    const int lchunk = lane >> 4;
    const int ra0 = wm * 32 + lrow;
    const int ra1 = wm * 32 + 16 + lrow;
    const int rb0 = wn * 16 + lrow;
    const int sw_a0 = (ra0 >> 1) & 3;
    const int sw_a1 = (ra1 >> 1) & 3;
    const int sw_b0 = (rb0 >> 1) & 3;

    const uint32_t sA_rd0_k0 = smem_base + static_cast<uint32_t>(ra0 * (BK * 2) + (lchunk ^ sw_a0) * 16);
    const uint32_t sA_rd0_k1 = smem_base + static_cast<uint32_t>(ra0 * (BK * 2) + ((2 + lchunk) ^ sw_a0) * 16);
    const uint32_t sA_rd1_k0 = smem_base + static_cast<uint32_t>(ra1 * (BK * 2) + (lchunk ^ sw_a1) * 16);
    const uint32_t sA_rd1_k1 = smem_base + static_cast<uint32_t>(ra1 * (BK * 2) + ((2 + lchunk) ^ sw_a1) * 16);
    const uint32_t sB_rd_k0  = smem_base + A_ST + static_cast<uint32_t>(rb0 * (BK * 2) + (lchunk ^ sw_b0) * 16);
    const uint32_t sB_rd_k1  = smem_base + A_ST + static_cast<uint32_t>(rb0 * (BK * 2) + ((2 + lchunk) ^ sw_b0) * 16);

    float acc[2][2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    const int KT = H / BK;
    auto issue = [&](uint32_t st_off) {
        n7_cp_async_cg_16_u32(sA_wr + st_off, gA, predA);
        n7_cp_async_cg_16_u32(sB_wr + st_off, gB, predB);
        gA += BK;
        gB += BK;
    };

    if (0 < KT) issue(0u);
    n7_cp_async_commit();
    if (1 < KT) issue(ST_B);
    n7_cp_async_commit();

    uint32_t rd_off = 0u;
    uint32_t wr_off = 2u * ST_B;
    n7_cp_async_wait<1>();
    __syncthreads();

    for (int kt = 0; kt < KT; ++kt) {
        uint32_t af0[4], af1[4], bf[4];
        n7_ldmatrix_x4(af0, sA_rd0_k0 + rd_off);
        n7_ldmatrix_x4(af1, sA_rd1_k0 + rd_off);
        n7_ldmatrix_x4(bf,  sB_rd_k0  + rd_off);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(acc[0][0][0]), "+f"(acc[0][0][1]), "+f"(acc[0][0][2]), "+f"(acc[0][0][3])
            : "r"(af0[0]), "r"(af0[1]), "r"(af0[2]), "r"(af0[3]), "r"(bf[0]), "r"(bf[2]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(acc[0][1][0]), "+f"(acc[0][1][1]), "+f"(acc[0][1][2]), "+f"(acc[0][1][3])
            : "r"(af0[0]), "r"(af0[1]), "r"(af0[2]), "r"(af0[3]), "r"(bf[1]), "r"(bf[3]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(acc[1][0][0]), "+f"(acc[1][0][1]), "+f"(acc[1][0][2]), "+f"(acc[1][0][3])
            : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(bf[0]), "r"(bf[2]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(acc[1][1][0]), "+f"(acc[1][1][1]), "+f"(acc[1][1][2]), "+f"(acc[1][1][3])
            : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(bf[1]), "r"(bf[3]));

        if (kt + 2 < KT) issue(wr_off);
        n7_cp_async_commit();

        n7_ldmatrix_x4(af0, sA_rd0_k1 + rd_off);
        n7_ldmatrix_x4(af1, sA_rd1_k1 + rd_off);
        n7_ldmatrix_x4(bf,  sB_rd_k1  + rd_off);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(acc[0][0][0]), "+f"(acc[0][0][1]), "+f"(acc[0][0][2]), "+f"(acc[0][0][3])
            : "r"(af0[0]), "r"(af0[1]), "r"(af0[2]), "r"(af0[3]), "r"(bf[0]), "r"(bf[2]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(acc[0][1][0]), "+f"(acc[0][1][1]), "+f"(acc[0][1][2]), "+f"(acc[0][1][3])
            : "r"(af0[0]), "r"(af0[1]), "r"(af0[2]), "r"(af0[3]), "r"(bf[1]), "r"(bf[3]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(acc[1][0][0]), "+f"(acc[1][0][1]), "+f"(acc[1][0][2]), "+f"(acc[1][0][3])
            : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(bf[0]), "r"(bf[2]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(acc[1][1][0]), "+f"(acc[1][1][1]), "+f"(acc[1][1][2]), "+f"(acc[1][1][3])
            : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(bf[1]), "r"(bf[3]));

        rd_off = (rd_off == 2u * ST_B) ? 0u : (rd_off + ST_B);
        wr_off = (wr_off == 2u * ST_B) ? 0u : (wr_off + ST_B);
        if (kt + 1 < KT) {
            n7_cp_async_wait<1>();
            __syncthreads();
        }
    }
    n7_cp_async_wait<0>();

    const int g  = lane >> 2;
    const int tr = lane & 3;
    const bool even_n = ((N & 1) == 0);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int gr0 = m0 + wm * 32 + i * 16 + g;
        const int gr1 = gr0 + 8;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int gc = n0 + wn * 16 + j * 8 + tr * 2;
            if (gc + 1 < N && even_n) {
                if constexpr (std::is_same_v<OutT, float>) {
                    if (gr0 < T) *reinterpret_cast<float2*>(Y + static_cast<size_t>(gr0) * N + gc) = make_float2(acc[i][j][0], acc[i][j][1]);
                    if (gr1 < T) *reinterpret_cast<float2*>(Y + static_cast<size_t>(gr1) * N + gc) = make_float2(acc[i][j][2], acc[i][j][3]);
                } else {
                    if (gr0 < T) *reinterpret_cast<__half2*>(Y + static_cast<size_t>(gr0) * N + gc) = __floats2half2_rn(acc[i][j][0], acc[i][j][1]);
                    if (gr1 < T) *reinterpret_cast<__half2*>(Y + static_cast<size_t>(gr1) * N + gc) = __floats2half2_rn(acc[i][j][2], acc[i][j][3]);
                }
            } else {
                auto st_el = [&](int r, int c, float v) {
                    if (r < T && c < N) {
                        if constexpr (std::is_same_v<OutT, float>) Y[static_cast<size_t>(r) * N + c] = v;
                        else Y[static_cast<size_t>(r) * N + c] = __float2half_rn(v);
                    }
                };
                st_el(gr0, gc,     acc[i][j][0]);
                st_el(gr0, gc + 1, acc[i][j][1]);
                st_el(gr1, gc,     acc[i][j][2]);
                st_el(gr1, gc + 1, acc[i][j][3]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Wave N7-4b: 3-Stage cp.async BM=16, BN=96, BK=32 Dual-Output FP16-TC GEMM
//   - Tailored for GDP `beta_proj (N0=72) + decay_proj (N1=24)` -> N0+N1 <= 96 in 1 CTA!
//   - Reads X ONLY ONCE (12x less X traffic vs legacy m16_n8_sk1!), 21.0 KB SMEM, 4 CTAs/SM!
// ----------------------------------------------------------------------------
static __global__ __launch_bounds__(256, 2)
void nemo_n7_small_proj_dual_16x96_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W0, __half* __restrict__ Y0, int N0,
    const __half* __restrict__ W1, __half* __restrict__ Y1, int N1,
    int T, int H
) {
    constexpr int BM     = 16;
    constexpr int BN     = 96;
    constexpr int BK     = 32;
    constexpr int STAGES = 3;
    constexpr int A_ST   = BM * BK * 2; // 1,024 B
    constexpr int B_ST   = BN * BK * 2; // 6,144 B
    constexpr int ST_B   = A_ST + B_ST; // 7,168 B (Total = 21,504 B = 21.0 KB!)

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= T) return;
    const int N_tot = N0 + N1;

    union alignas(16) ShMem {
        uint8_t kbuf[STAGES * ST_B]; // 21,504 B
        float   c[BM][BN];           //  6,144 B
    };
    __shared__ ShMem sh;
    const uint32_t smem_base = n7_smem_u32(sh.kbuf);

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int wn   = warp >> 1;                     // 0..3 (each owns 24 cols = 3 N8 tiles!)
    const int wk   = warp & 1;                      // 0..1 (each owns 16 K-elems of BK=32)
    const int g    = lane >> 2;
    const int tr   = lane & 3;

    // A loader (threads 0..63 load 16 rows x 4 chunks of 8 halves = 64 x 16B)
    const int ra_ld  = tid >> 2;
    const int ca_ld  = tid & 3;
    const int sw_a   = ca_ld ^ ((ra_ld >> 1) & 3);
    const bool predA = (tid < 64) && ((m0 + ra_ld) < T);
    const __half* gA = X + static_cast<size_t>(predA ? (m0 + ra_ld) : 0) * H + ca_ld * 8;
    const uint32_t sA_wr = smem_base + static_cast<uint32_t>(ra_ld * (BK * 2) + sw_a * 16);

    // B loader: 96 rows x 4 chunks = 384 x 16B -> pass 0 (rows 0..63, 256 thr), pass 1 (rows 64..95, thr 0..127)
    const int rb0 = tid >> 2;
    const int cb0 = tid & 3;
    const int sw_b0 = cb0 ^ ((rb0 >> 1) & 3);
    const bool predB0 = (rb0 < N_tot);
    const __half* gB0 = predB0
        ? ((rb0 < N0 ? (W0 + static_cast<size_t>(rb0) * H) : (W1 + static_cast<size_t>(rb0 - N0) * H)) + cb0 * 8)
        : nullptr;
    const uint32_t sB_wr0 = smem_base + A_ST + static_cast<uint32_t>(rb0 * (BK * 2) + sw_b0 * 16);

    const int rb1 = 64 + (tid >> 2);
    const int sw_b1 = cb0 ^ ((rb1 >> 1) & 3);
    const bool predB1 = (tid < 128) && (rb1 < N_tot);
    const __half* gB1 = predB1
        ? ((rb1 < N0 ? (W0 + static_cast<size_t>(rb1) * H) : (W1 + static_cast<size_t>(rb1 - N0) * H)) + cb0 * 8)
        : nullptr;
    const uint32_t sB_wr1 = smem_base + A_ST + static_cast<uint32_t>(rb1 * (BK * 2) + sw_b1 * 16);

    const int lrow   = lane & 15;
    const int lchunk = lane >> 4;
    const int sw_ar  = (lrow >> 1) & 3;
    const uint32_t sA_rd = smem_base + static_cast<uint32_t>(lrow * (BK * 2) + ((wk * 2 + lchunk) ^ sw_ar) * 16);

    float acc[3][4];
    #pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int KT = H / BK;
    auto issue = [&](uint32_t st_off) {
        if (tid < 64) n7_cp_async_cg_16_u32(sA_wr + st_off, gA, predA);
        n7_cp_async_cg_16_u32(sB_wr0 + st_off, gB0, predB0);
        if (tid < 128) n7_cp_async_cg_16_u32(sB_wr1 + st_off, gB1, predB1);
        gA += BK; gB0 += BK; gB1 += BK;
    };

    if (0 < KT) issue(0u);
    n7_cp_async_commit();
    if (1 < KT) issue(ST_B);
    n7_cp_async_commit();

    uint32_t rd_off = 0u;
    uint32_t wr_off = 2u * ST_B;
    n7_cp_async_wait<1>();
    __syncthreads();

    const int b_base_n = wn * 24;
    const int k_c0 = wk * 2;
    const int k_c1 = wk * 2 + 1;

    for (int kt = 0; kt < KT; ++kt) {
        uint32_t af[4];
        n7_ldmatrix_x4(af, sA_rd + rd_off);

        const __half* sB_cur = reinterpret_cast<const __half*>(sh.kbuf + rd_off + A_ST);
        #pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            const int br   = b_base_n + nt * 8 + g;
            const int sw_b = (br >> 1) & 3;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB_cur[br * BK + (k_c0 ^ sw_b) * 8 + tr * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB_cur[br * BK + (k_c1 ^ sw_b) * 8 + tr * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(b0), "r"(b1));
        }

        if (kt + 2 < KT) issue(wr_off);
        n7_cp_async_commit();

        rd_off = (rd_off == 2u * ST_B) ? 0u : (rd_off + ST_B);
        wr_off = (wr_off == 2u * ST_B) ? 0u : (wr_off + ST_B);
        if (kt + 1 < KT) {
            n7_cp_async_wait<1>();
            __syncthreads();
        }
    }
    n7_cp_async_wait<0>();
    __syncthreads();

    if (wk == 0) {
        #pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            const int c0 = b_base_n + nt * 8 + tr * 2;
            sh.c[g][c0]         = acc[nt][0];
            sh.c[g][c0 + 1]     = acc[nt][1];
            sh.c[g + 8][c0]     = acc[nt][2];
            sh.c[g + 8][c0 + 1] = acc[nt][3];
        }
    }
    __syncthreads();

    if (wk == 1) {
        const int gr0 = m0 + g;
        const int gr1 = gr0 + 8;
        auto emit_col = [&](int gr, int c, float v) {
            if (gr >= T || c >= N_tot) return;
            if (c < N0) Y0[static_cast<size_t>(gr) * N0 + c]      = __float2half_rn(v);
            else        Y1[static_cast<size_t>(gr) * N1 + (c - N0)] = __float2half_rn(v);
        };
        #pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            const int c0 = b_base_n + nt * 8 + tr * 2;
            emit_col(gr0, c0,     sh.c[g][c0]         + acc[nt][0]);
            emit_col(gr0, c0 + 1, sh.c[g][c0 + 1]     + acc[nt][1]);
            emit_col(gr1, c0,     sh.c[g + 8][c0]     + acc[nt][2]);
            emit_col(gr1, c0 + 1, sh.c[g + 8][c0 + 1] + acc[nt][3]);
        }
    }
}

// ----------------------------------------------------------------------------
// Wave N7-6: Fast Vectorized FP32 <-> BF16 Cast Kernels for 1M Cold-KV `layer_prefill`
// ----------------------------------------------------------------------------
static __global__ __launch_bounds__(256, 4)
void nemo_n7_cast_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n_elems
) {
    const size_t idx4 = (static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x);
    const size_t i = idx4 << 2;
    if (i + 3ULL < n_elems) {
        const float4 f = *reinterpret_cast<const float4*>(src + i);
        uint2 out2;
        auto* b2 = reinterpret_cast<__nv_bfloat162*>(&out2);
        b2[0] = __floats2bfloat162_rn(f.x, f.y);
        b2[1] = __floats2bfloat162_rn(f.z, f.w);
        *reinterpret_cast<uint2*>(dst + i) = out2;
    } else {
        for (size_t k = i; k < n_elems; ++k) dst[k] = __float2bfloat16_rn(src[k]);
    }
}

static __global__ __launch_bounds__(256, 4)
void nemo_n7_cast_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    size_t n_elems
) {
    const size_t idx4 = (static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x);
    const size_t i = idx4 << 2;
    if (i + 3ULL < n_elems) {
        const uint2 raw = *reinterpret_cast<const uint2*>(src + i);
        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        *reinterpret_cast<float4*>(dst + i) = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        for (size_t k = i; k < n_elems; ++k) dst[k] = __bfloat162float(src[k]);
    }
}

} // anonymous namespace

void launch_n7_warmup_prefill_maxshared() {
    static bool warmed = false;
    if (warmed) return;
    warmed = true;
    // Unlock 2 CTAs/SM on Blackwell (100 KB SMEM) for 36-48 KB prefill kernels!
    (void)cudaFuncSetAttribute(nemo_n7_nope_mqa_prefill_k8v8_kernel<false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(nemo_n7_nope_mqa_prefill_k8v8_kernel<true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(nemo_n8_nope_mqa_prefill_k8v8_fast_kernel<false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(nemo_n8_nope_mqa_prefill_k8v8_fast_kernel<true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(nemo_n7_dsa_score_fp8_bq64_kernel<float>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(nemo_n7_dsa_score_fp8_bq64_kernel<__half>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(kernels::nemochonk::dsa_topk_select_fast_vec_kernel<false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(kernels::nemochonk::gdp_prefill_wy_ct32_stage1_kernel<float, __half>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(kernels::nemochonk::gdp_prefill_wy_ct32_stage2_dv4_cluster_kernel<__half, __half, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(kernels::nemochonk::gdp_prefill_wy_ct32_stage2_dv4_cluster_kernel<__half, __half, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(kernels::nemochonk::gdp_prefill_wy_ct32_stage1_fast_kernel<float, __half>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(kernels::nemochonk::gdp_prefill_wy_ct32_stage2_dv4_cluster_fast_kernel<__half, __half, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(kernels::nemochonk::gdp_prefill_wy_ct32_stage2_dv4_cluster_fast_kernel<__half, __half, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaGetLastError();
}

void launch_n7_nope_mqa_prefill_k8v8(
    const __half* Q,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, cudaStream_t stream
) {
    if (T <= 0 || Hq <= 0 || Hq > 16) return;
    if (kernels::nemochonk::optc_nano_nope_mqa_fast() && ((reinterpret_cast<uintptr_t>(Q) & 15u) == 0u)) {
        static const bool maxshared_ok = []() -> bool {
            (void)cudaFuncSetAttribute(nemo_n8_nope_mqa_prefill_k8v8_fast_kernel<false>,
                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            (void)cudaGetLastError();
            return true;
        }();
        (void)maxshared_ok;
        nemo_n8_nope_mqa_prefill_k8v8_fast_kernel<false><<<T, 256, 0, stream>>>(
            Q, K_pages_i8, V_pages_i8, K_scales, V_scales, page_table,
            nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
            pos_ids, sparse_idx, topk, out, T, Hq, scale);
        return;
    }
    nemo_n7_nope_mqa_prefill_k8v8_kernel<false><<<T, 128, 0, stream>>>(
        Q, K_pages_i8, V_pages_i8, K_scales, V_scales, page_table,
        nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
        pos_ids, sparse_idx, topk, out, T, Hq, scale);
}

void launch_n7_cold_kv_v2_prefill_k8v8(
    ColdKvV2Handle* handle, int qi,
    const __half* Q, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, int linear_group_blks, float scale, cudaStream_t stream
) {
    if (!handle || qi < 0 || qi >= handle->n_qsa || T <= 0 || Hq <= 0 || Hq > 16) return;
    if (handle->is_k4v4) {
        if (linear_group_blks > 0) {
            launch_cold_kv_v2_prefill_linear(handle, qi, Q, pos_ids, sparse_idx, topk, out, T, Hq, linear_group_blks, scale, stream);
        } else {
            launch_cold_kv_v2_prefill(handle, qi, Q, pos_ids, sparse_idx, topk, out, T, Hq, scale, stream);
        }
        return;
    }
    const auto& ls = handle->layers[static_cast<size_t>(qi)];
    if (kernels::nemochonk::optc_nano_nope_mqa_fast() && ((reinterpret_cast<uintptr_t>(Q) & 15u) == 0u)) {
        static const bool maxshared_ok = []() -> bool {
            (void)cudaFuncSetAttribute(nemo_n8_nope_mqa_prefill_k8v8_fast_kernel<true>,
                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            (void)cudaGetLastError();
            return true;
        }();
        (void)maxshared_ok;
        if (linear_group_blks > 0) {
            const int max_blks = (linear_group_blks < handle->max_blocks) ? linear_group_blks : handle->max_blocks;
            nemo_n8_nope_mqa_prefill_k8v8_fast_kernel<true><<<T, 256, 0, stream>>>(
                Q, nullptr, nullptr, nullptr, nullptr, nullptr,
                ls.d_hot_kv, ls.d_hot_sc, /*d_blk_to_slot=*/nullptr, max_blks,
                /*d_host_kv_uva=*/nullptr, /*d_host_sc_uva=*/nullptr, /*d_blk_to_ram_slot=*/nullptr,
                pos_ids, sparse_idx, topk, out, T, Hq, scale);
        } else {
            nemo_n8_nope_mqa_prefill_k8v8_fast_kernel<true><<<T, 256, 0, stream>>>(
                Q, nullptr, nullptr, nullptr, nullptr, nullptr,
                ls.d_hot_kv, ls.d_hot_sc, ls.d_blk_to_slot, handle->max_blocks,
                ls.d_host_kv_uva, ls.d_host_sc_uva, ls.d_blk_to_ram_slot,
                pos_ids, sparse_idx, topk, out, T, Hq, scale);
        }
        return;
    }
    if (linear_group_blks > 0) {
        const int max_blks = (linear_group_blks < handle->max_blocks) ? linear_group_blks : handle->max_blocks;
        nemo_n7_nope_mqa_prefill_k8v8_kernel<true><<<T, 128, 0, stream>>>(
            Q, nullptr, nullptr, nullptr, nullptr, nullptr,
            ls.d_hot_kv, ls.d_hot_sc, /*d_blk_to_slot=*/nullptr, max_blks,
            /*d_host_kv_uva=*/nullptr, /*d_host_sc_uva=*/nullptr, /*d_blk_to_ram_slot=*/nullptr,
            pos_ids, sparse_idx, topk, out, T, Hq, scale);
    } else {
        nemo_n7_nope_mqa_prefill_k8v8_kernel<true><<<T, 128, 0, stream>>>(
            Q, nullptr, nullptr, nullptr, nullptr, nullptr,
            ls.d_hot_kv, ls.d_hot_sc, ls.d_blk_to_slot, handle->max_blocks,
            ls.d_host_kv_uva, ls.d_host_sc_uva, ls.d_blk_to_ram_slot,
            pos_ids, sparse_idx, topk, out, T, Hq, scale);
    }
}

void launch_n8_nope_mqa_prefill_k8v8_parity_ab(
    const __half* Q,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, bool use_fast, cudaStream_t stream
) {
    if (T <= 0 || Hq <= 0 || Hq > 16) return;
    if (use_fast) {
        (void)cudaFuncSetAttribute(nemo_n8_nope_mqa_prefill_k8v8_fast_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        nemo_n8_nope_mqa_prefill_k8v8_fast_kernel<false><<<T, 256, 0, stream>>>(
            Q, K_pages_i8, V_pages_i8, K_scales, V_scales, page_table,
            nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
            pos_ids, sparse_idx, topk, out, T, Hq, scale);
    } else {
        (void)cudaFuncSetAttribute(nemo_n7_nope_mqa_prefill_k8v8_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        nemo_n7_nope_mqa_prefill_k8v8_kernel<false><<<T, 128, 0, stream>>>(
            Q, K_pages_i8, V_pages_i8, K_scales, V_scales, page_table,
            nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
            pos_ids, sparse_idx, topk, out, T, Hq, scale);
    }
}

void launch_n8_cold_kv_v2_prefill_k8v8_parity_ab(
    const __half* Q,
    const uint8_t* d_hot_kv, const float* d_hot_sc,
    const int32_t* d_blk_to_slot, int max_blocks,
    const int32_t* pos_ids, const int32_t* sparse_idx,
    int topk, __half* out,
    int T, int Hq, float scale, bool use_fast, cudaStream_t stream
) {
    if (T <= 0 || Hq <= 0 || Hq > 16) return;
    if (use_fast) {
        (void)cudaFuncSetAttribute(nemo_n8_nope_mqa_prefill_k8v8_fast_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        nemo_n8_nope_mqa_prefill_k8v8_fast_kernel<true><<<T, 256, 0, stream>>>(
            Q, nullptr, nullptr, nullptr, nullptr, nullptr,
            d_hot_kv, d_hot_sc, d_blk_to_slot, max_blocks,
            nullptr, nullptr, nullptr,
            pos_ids, sparse_idx, topk, out, T, Hq, scale);
    } else {
        (void)cudaFuncSetAttribute(nemo_n7_nope_mqa_prefill_k8v8_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        nemo_n7_nope_mqa_prefill_k8v8_kernel<true><<<T, 128, 0, stream>>>(
            Q, nullptr, nullptr, nullptr, nullptr, nullptr,
            d_hot_kv, d_hot_sc, d_blk_to_slot, max_blocks,
            nullptr, nullptr, nullptr,
            pos_ids, sparse_idx, topk, out, T, Hq, scale);
    }
}

void launch_n7_dsa_score_and_topk_fp8(
    const __half* q_idx, const __half* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const int32_t* pos_ids,
    void* scores_buf, int32_t* topk_indices,
    int T, int kv_len, int score_stride, int topk, float weight_scale,
    bool use_fp16_scores, cudaStream_t stream
) {
    if (T <= 0) return;
    if (kv_len <= topk) {
        kernels::nemochonk::dsa_identity_topk_kernel<<<T, 256, 0, stream>>>(pos_ids, topk_indices, T, kv_len, topk);
        return;
    }
    const int q_blocks = (T + 63) / 64;
    const int k_tiles  = (kv_len + 31) / 32;
    int k_blocks = (680 + q_blocks - 1) / q_blocks;
    if (k_blocks < 8)       k_blocks = 8;
    if (k_blocks > 170)     k_blocks = 170;
    if (k_blocks > k_tiles) k_blocks = k_tiles;

    if (use_fp16_scores) {
        __half* scores_f16 = reinterpret_cast<__half*>(scores_buf);
        nemo_n7_dsa_score_fp8_bq64_kernel<__half><<<dim3(k_blocks, q_blocks), 256, 0, stream>>>(
            q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table, pos_ids,
            scores_f16, T, kv_len, score_stride, weight_scale);
        nemo_n7_dsa_topk_fp16_kernel<<<T, 256, 0, stream>>>(
            scores_f16, pos_ids, topk_indices, T, kv_len, score_stride, topk);
    } else {
        float* scores_f32 = reinterpret_cast<float*>(scores_buf);
        nemo_n7_dsa_score_fp8_bq64_kernel<float><<<dim3(k_blocks, q_blocks), 256, 0, stream>>>(
            q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table, pos_ids,
            scores_f32, T, kv_len, score_stride, weight_scale);
        kernels::nemochonk::dsa_topk_select(
            scores_f32, pos_ids, topk_indices, T, kv_len, score_stride, topk, stream);
    }
}

void launch_n7_small_fp16_proj_dual_pf(
    const __half* X,
    const __half* W0, __half* Y0, int N0,
    const __half* W1, __half* Y1, int N1,
    int T, int H, cudaStream_t stream
) {
    if (T <= 0 || (N0 <= 0 && N1 <= 0)) return;
    if (T > 16 && (H & 31) == 0 && N0 > 0 && N1 > 0 && (N0 + N1) <= 96) {
        nemo_n7_small_proj_dual_16x96_kernel<<<(T + 15) / 16, 256, 0, stream>>>(
            X, W0, Y0, N0, W1, Y1, N1, T, H);
        return;
    }
    small_fp16_proj_dual(X, W0, Y0, N0, W1, Y1, N1, T, H, stream);
}

void launch_n7_small_fp16_proj_triple_pf(
    const __half* X,
    const __half* W0, __half* Y0, int N0,
    const __half* W1, __half* Y1, int N1,
    const __half* W2, __half* Y2, int N2,
    int T, int H, cudaStream_t stream
) {
    if (T <= 0) return;
    if (T > 16 && (H & 31) == 0 && N0 > 0 && N1 > 0 && N2 > 0) {
        const int nt = (N0 + 63) / 64 + (N1 + 63) / 64 + (N2 + 63) / 64;
        nemo_n7_small_proj_cpasync_64x64_kernel<3, __half><<<dim3(nt, (T + 63) / 64), 256, 0, stream>>>(
            X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H);
        return;
    }
    small_fp16_proj_triple(X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H, stream);
}

void launch_n7_nemochonk_router_topk_csr_pf(
    const __half* X, const __half* W_gate, const float* router_biases, void* workspace,
    int32_t* raw_exp, float* raw_w, int32_t* d_U_active, int32_t* active_exp,
    int32_t* tok_offsets, int32_t* tok_ids, float* tok_weights, int32_t* tok_slot_map,
    int T, int H, int E, int K, RouterMode mode, float routed_scale, cudaStream_t stream,
    const int32_t* d_active_T, MoeRouterPrunePod prune
) {
    if (T <= 16 || (H & 31) != 0) {
        nemochonk_router_topk_csr(
            X, W_gate, router_biases, workspace,
            raw_exp, raw_w, d_U_active, active_exp,
            tok_offsets, tok_ids, tok_weights, tok_slot_map,
            T, H, E, K, mode, routed_scale, stream, d_active_T, prune);
        return;
    }
    using namespace kernels::nemochonk;
    float* logits   = reinterpret_cast<float*>(workspace);
    int32_t* counts = reinterpret_cast<int32_t*>(logits + static_cast<size_t>(T) * E);
    int32_t* cursor = counts + E;

    const dim3 g_gemm((E + 63) / 64, (T + 63) / 64);
    nemo_n7_small_proj_cpasync_64x64_kernel<1, float><<<g_gemm, 256, 0, stream>>>(
        X, W_gate, logits, E, nullptr, nullptr, 0, nullptr, nullptr, 0, T, H);

    const int g_topk = (T + 7) / 8;
    const int total  = T * K;
    const auto kmode = to_router_mode(mode);
    const kernels::nemochonk::MoeRouterPrunePod kp{prune.topp, prune.min_rel_w, prune.min_k, prune.min_t};
    const bool prune_on = kp.active_for(T, K);
    if (kmode == kernels::nemochonk::RouterMode::DS3_SIGMOID_SCORE_BIAS) {
        if (prune_on) {
            nemo_launch_pdl(
                dim3(g_topk), dim3(256), 0, stream,
                nemochonk_router_topk_prefill_kernel<kernels::nemochonk::RouterMode::DS3_SIGMOID_SCORE_BIAS, true>,
                logits, router_biases, raw_exp, raw_w, static_cast<int32_t*>(nullptr), T, E, K, routed_scale, d_active_T, kp);
        } else {
            nemo_launch_pdl(
                dim3(g_topk), dim3(256), 0, stream,
                nemochonk_router_topk_prefill_kernel<kernels::nemochonk::RouterMode::DS3_SIGMOID_SCORE_BIAS, false>,
                logits, router_biases, raw_exp, raw_w, static_cast<int32_t*>(nullptr), T, E, K, routed_scale, d_active_T, kp);
        }
    } else {
        if (prune_on) {
            nemo_launch_pdl(
                dim3(g_topk), dim3(256), 0, stream,
                nemochonk_router_topk_prefill_kernel<kernels::nemochonk::RouterMode::SOFTMAX_TOPK, true>,
                logits, nullptr, raw_exp, raw_w, static_cast<int32_t*>(nullptr), T, E, K, routed_scale, d_active_T, kp);
        } else {
            nemo_launch_pdl(
                dim3(g_topk), dim3(256), 0, stream,
                nemochonk_router_topk_prefill_kernel<kernels::nemochonk::RouterMode::SOFTMAX_TOPK, false>,
                logits, nullptr, raw_exp, raw_w, static_cast<int32_t*>(nullptr), T, E, K, routed_scale, d_active_T, kp);
        }
    }
    nemo_launch_pdl(
        dim3(1), dim3(512), 0, stream,
        nemochonk_router_csr_hist_scan_kernel,
        raw_exp, d_U_active, active_exp, tok_offsets, cursor, total, E);
    nemo_launch_pdl(
        dim3((total + 255) / 256), dim3(256), 0, stream,
        nemochonk_router_csr_scatter_kernel,
        raw_exp, raw_w, cursor, tok_ids, tok_weights, tok_slot_map, total, K);
}

void launch_n7_cast_f32_to_bf16(
    const float* src, __nv_bfloat16* dst, size_t n_elems, cudaStream_t stream
) {
    if (n_elems == 0) return;
    const size_t n4 = (n_elems + 3ULL) >> 2;
    const unsigned int blocks = static_cast<unsigned int>((n4 + 255ULL) >> 8);
    nemo_n7_cast_f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(src, dst, n_elems);
}

void launch_n7_cast_bf16_to_f32(
    const __nv_bfloat16* src, float* dst, size_t n_elems, cudaStream_t stream
) {
    if (n_elems == 0) return;
    const size_t n4 = (n_elems + 3ULL) >> 2;
    const unsigned int blocks = static_cast<unsigned int>((n4 + 255ULL) >> 8);
    nemo_n7_cast_bf16_to_f32_kernel<<<blocks, 256, 0, stream>>>(src, dst, n_elems);
}

// ============================================================================
// Bulk Tensor Upload & Windows Overlapped Boot Wrappers (__CUDACC__ guarded)
// ============================================================================
void bulk_upload_tensors(
    const optc::OptcReader& rd,
    const TensorUploadJobPod* jobs,
    size_t num_jobs,
    bool verify_checksum,
    cudaStream_t stream
) {
    std::vector<optc::OptcTensorUploadJob> v;
    v.reserve(num_jobs);
    for (size_t i = 0; i < num_jobs; ++i) {
        v.push_back(optc::OptcTensorUploadJob{
            jobs[i].file_offset,
            jobs[i].nbytes,
            jobs[i].device_dst,
            jobs[i].expected_fnv1a,
            jobs[i].name ? std::string(jobs[i].name) : std::string{}
        });
    }
    optc::OptcCudaBulkUploader::upload_all(rd, std::move(v), verify_checksum, stream);
}

size_t dflash2_l4_sparse_attn_scratch_bytes(int B, int Hq, int splits) noexcept {
    return kernels::nemochonk::nemo_dflash2_l4_sparse_attn_scratch_bytes(B, Hq, splits);
}

void launch_nemo_copy_dsa_topk_win_row(
    const int32_t* src_topk,
    const int32_t* d_win_path,
    const int32_t* d_n_commit,
    const int32_t* d_last_acc,
    int32_t* dst_topk,
    int topk, int T_cap, int fixed_row,
    cudaStream_t stream
) {
    kernels::nemochonk::nemo_copy_dsa_topk_win_row(
        src_topk, d_win_path, d_n_commit, d_last_acc, dst_topk, topk, T_cap, fixed_row, stream);
}

void launch_dflash2_l4_sparse_attn(
    const __nv_bfloat16* Q_block,
    const __nv_bfloat16* K_ctx_ring,
    const __nv_bfloat16* V_ctx_ring,
    const __nv_bfloat16* K_block,
    const __nv_bfloat16* V_block,
    const int32_t*       d_qsa_topk,
    __nv_bfloat16*       Out,
    const int32_t*       d_anchor_pos,
    void*                scratch,
    int B, int Hq, int Hkv, int full_window, int ring_cap,
    int local_swa, int topk_len,
    cudaStream_t stream
) {
    kernels::nemochonk::nemo_dflash2_l4_sparse_attn(
        Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, d_qsa_topk,
        Out, d_anchor_pos, scratch, B, Hq, Hkv, full_window, ring_cap, local_swa, topk_len, stream);
}

#if defined(_WIN32)
struct OverlappedBootLoaderHandle {
    optc::fast_boot::OverlappedJaneBootLoader impl;
};

OverlappedBootLoaderHandle* create_overlapped_boot_loader() {
    return new OverlappedBootLoaderHandle{};
}

void destroy_overlapped_boot_loader(OverlappedBootLoaderHandle* handle) noexcept {
    delete handle;
}

void overlapped_boot_start_preread(
    OverlappedBootLoaderHandle* handle,
    const optc::fast_boot::FastLoadSegment* segments,
    size_t num_segments
) {
    std::vector<optc::fast_boot::FastLoadSegment> segs(segments, segments + num_segments);
    handle->impl.start_preread(std::move(segs));
}

void overlapped_boot_start_streaming(
    OverlappedBootLoaderHandle* handle,
    uint8_t* const* d_dsts,
    size_t num_dsts
) {
    std::vector<uint8_t*> dsts(d_dsts, d_dsts + num_dsts);
    handle->impl.start_streaming_async(dsts);
}

optc::fast_boot::FastBootStats overlapped_boot_wait_streaming(
    OverlappedBootLoaderHandle* handle
) {
    return handle->impl.wait_streaming();
}
#endif

} // namespace optc::nemo_launch
