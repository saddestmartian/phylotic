// Flash-Next 125B Ops / QSA / GDN / Router / Sampler Kernel TU (`flash_next_ops_kernels.cu`)
// Disjoint CUDA TU (`sm_120a`, `-rdc=false`, Windows `/MT`): includes ONLY
// `flash_next_launchers.hpp`, `flash_next_ops.cuh`, `nemochonk_ops.cuh`, `qsa_k4v4.cuh`, and `gdn_tc_prefill.cuh`.

#include "flash_next_launchers.hpp"

#include "optc/container.hpp"
#include "optc/nemochonk_fast_loader.hpp"
#include "optc/ple_store.hpp"
#include "optc/tier_c_codesign.hpp"

#include "flash_next_ops.cuh"
#include "nemochonk_ops.cuh"
#include "qsa_k4v4.cuh"
#include "qsa_defect_kv.cuh"
#include "gdn_tc_prefill.cuh"
#include "cold_kv_deepselect.cuh"
#include "gpu_top_logprobs.cuh"
#include "token_mask.cuh"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace optc::fn_launch {

// ============================================================================
// Compile-Time ABI Parity Checks for Mirrored Ops/QSA POD Structs
// ============================================================================
static_assert(sizeof(HcWeightViewPod) == sizeof(kernels::flash_next::HcWeightView),
              "HcWeightViewPod size mismatch");
static_assert(alignof(HcWeightViewPod) == alignof(kernels::flash_next::HcWeightView),
              "HcWeightViewPod align mismatch");
static_assert(offsetof(HcWeightViewPod, q8) == offsetof(kernels::flash_next::HcWeightView, q8));

// B8-0 ABI parity: verify fn_launch & kernels::flash_next pods match tier_c_codesign.hpp
static_assert(sizeof(MoeRouterPrunePod) == sizeof(optc::tier_c::MoeRouterPruneConfig),
              "fn_launch::MoeRouterPrunePod size mismatch vs tier_c::MoeRouterPruneConfig");
static_assert(offsetof(MoeRouterPrunePod, topp)      == offsetof(optc::tier_c::MoeRouterPruneConfig, topp));
static_assert(offsetof(MoeRouterPrunePod, min_rel_w) == offsetof(optc::tier_c::MoeRouterPruneConfig, min_rel_w));
static_assert(offsetof(MoeRouterPrunePod, min_k)     == offsetof(optc::tier_c::MoeRouterPruneConfig, min_k));
static_assert(offsetof(MoeRouterPrunePod, min_t)     == offsetof(optc::tier_c::MoeRouterPruneConfig, min_t));

static_assert(sizeof(kernels::flash_next::MoeRouterPrunePod) == sizeof(optc::tier_c::MoeRouterPruneConfig),
              "kernels::flash_next::MoeRouterPrunePod size mismatch vs tier_c::MoeRouterPruneConfig");
static_assert(offsetof(kernels::flash_next::MoeRouterPrunePod, topp)      == offsetof(optc::tier_c::MoeRouterPruneConfig, topp));
static_assert(offsetof(kernels::flash_next::MoeRouterPrunePod, min_rel_w) == offsetof(optc::tier_c::MoeRouterPruneConfig, min_rel_w));
static_assert(offsetof(kernels::flash_next::MoeRouterPrunePod, min_k)     == offsetof(optc::tier_c::MoeRouterPruneConfig, min_k));
static_assert(offsetof(kernels::flash_next::MoeRouterPrunePod, min_t)     == offsetof(optc::tier_c::MoeRouterPruneConfig, min_t));

static_assert(std::is_standard_layout_v<SparsePrefillMoePod>);
static_assert(std::is_standard_layout_v<optc::tier_c::SparsePrefillMoePod>);
static_assert(std::is_standard_layout_v<kernels::nemochonk::SparsePrefillMoePod>);
static_assert(sizeof(SparsePrefillMoePod) == sizeof(optc::tier_c::SparsePrefillMoePod),
              "fn_launch::SparsePrefillMoePod size mismatch vs tier_c::SparsePrefillMoePod");
static_assert(alignof(SparsePrefillMoePod) == alignof(optc::tier_c::SparsePrefillMoePod),
              "fn_launch::SparsePrefillMoePod align mismatch vs tier_c::SparsePrefillMoePod");
static_assert(offsetof(SparsePrefillMoePod, mode)         == offsetof(optc::tier_c::SparsePrefillMoePod, mode));
static_assert(offsetof(SparsePrefillMoePod, k_low)        == offsetof(optc::tier_c::SparsePrefillMoePod, k_low));
static_assert(offsetof(SparsePrefillMoePod, tau)          == offsetof(optc::tier_c::SparsePrefillMoePod, tau));
static_assert(offsetof(SparsePrefillMoePod, beta_tau)     == offsetof(optc::tier_c::SparsePrefillMoePod, beta_tau));
static_assert(offsetof(SparsePrefillMoePod, bulk_beg)     == offsetof(optc::tier_c::SparsePrefillMoePod, bulk_beg));
static_assert(offsetof(SparsePrefillMoePod, bulk_end)     == offsetof(optc::tier_c::SparsePrefillMoePod, bulk_end));
static_assert(offsetof(SparsePrefillMoePod, inv_bulk_len) == offsetof(optc::tier_c::SparsePrefillMoePod, inv_bulk_len));
static_assert(offsetof(SparsePrefillMoePod, beta_score)   == offsetof(optc::tier_c::SparsePrefillMoePod, beta_score));
static_assert(offsetof(SparsePrefillMoePod, beta_sum)     == offsetof(optc::tier_c::SparsePrefillMoePod, beta_sum));

static_assert(sizeof(SparsePrefillMoePod) == sizeof(kernels::nemochonk::SparsePrefillMoePod),
              "fn_launch::SparsePrefillMoePod size mismatch vs nemochonk::SparsePrefillMoePod");
static_assert(alignof(SparsePrefillMoePod) == alignof(kernels::nemochonk::SparsePrefillMoePod),
              "fn_launch::SparsePrefillMoePod align mismatch vs nemochonk::SparsePrefillMoePod");
static_assert(offsetof(SparsePrefillMoePod, mode)         == offsetof(kernels::nemochonk::SparsePrefillMoePod, mode));
static_assert(offsetof(SparsePrefillMoePod, k_low)        == offsetof(kernels::nemochonk::SparsePrefillMoePod, k_low));
static_assert(offsetof(SparsePrefillMoePod, tau)          == offsetof(kernels::nemochonk::SparsePrefillMoePod, tau));
static_assert(offsetof(SparsePrefillMoePod, beta_tau)     == offsetof(kernels::nemochonk::SparsePrefillMoePod, beta_tau));
static_assert(offsetof(SparsePrefillMoePod, bulk_beg)     == offsetof(kernels::nemochonk::SparsePrefillMoePod, bulk_beg));
static_assert(offsetof(SparsePrefillMoePod, bulk_end)     == offsetof(kernels::nemochonk::SparsePrefillMoePod, bulk_end));
static_assert(offsetof(SparsePrefillMoePod, inv_bulk_len) == offsetof(kernels::nemochonk::SparsePrefillMoePod, inv_bulk_len));
static_assert(offsetof(SparsePrefillMoePod, beta_score)   == offsetof(kernels::nemochonk::SparsePrefillMoePod, beta_score));
static_assert(offsetof(SparsePrefillMoePod, beta_sum)     == offsetof(kernels::nemochonk::SparsePrefillMoePod, beta_sum));

static_assert(std::is_standard_layout_v<SparsePrefillStatsAccumPod>);
static_assert(std::is_standard_layout_v<optc::tier_c::SparsePrefillStatsAccum>);
static_assert(sizeof(SparsePrefillStatsAccumPod) == sizeof(optc::tier_c::SparsePrefillStatsAccum),
              "fn_launch::SparsePrefillStatsAccumPod size mismatch vs tier_c::SparsePrefillStatsAccum");
static_assert(alignof(SparsePrefillStatsAccumPod) == alignof(optc::tier_c::SparsePrefillStatsAccum),
              "fn_launch::SparsePrefillStatsAccumPod align mismatch vs tier_c::SparsePrefillStatsAccum");
static_assert(offsetof(SparsePrefillStatsAccumPod, invocations)       == offsetof(optc::tier_c::SparsePrefillStatsAccum, invocations));
static_assert(offsetof(SparsePrefillStatsAccumPod, sum_active_slots)  == offsetof(optc::tier_c::SparsePrefillStatsAccum, sum_active_slots));
static_assert(offsetof(SparsePrefillStatsAccumPod, sum_nominal_slots) == offsetof(optc::tier_c::SparsePrefillStatsAccum, sum_nominal_slots));
static_assert(offsetof(SparsePrefillStatsAccumPod, sum_bulk_tokens)   == offsetof(optc::tier_c::SparsePrefillStatsAccum, sum_bulk_tokens));
static_assert(offsetof(SparsePrefillStatsAccumPod, sum_total_tokens)  == offsetof(optc::tier_c::SparsePrefillStatsAccum, sum_total_tokens));

static_assert(sizeof(Exl3StickyRouterAccumPod) == sizeof(optc::tier_c::StickyRouterAccum),
              "fn_launch::Exl3StickyRouterAccumPod size mismatch vs tier_c::StickyRouterAccum");
static_assert(offsetof(Exl3StickyRouterAccumPod, sample_count)       == offsetof(optc::tier_c::StickyRouterAccum, sample_count));
static_assert(offsetof(Exl3StickyRouterAccumPod, sum_tokens)         == offsetof(optc::tier_c::StickyRouterAccum, sum_tokens));
static_assert(offsetof(Exl3StickyRouterAccumPod, sum_unique_experts) == offsetof(optc::tier_c::StickyRouterAccum, sum_unique_experts));
static_assert(offsetof(Exl3StickyRouterAccumPod, sum_active_slots)   == offsetof(optc::tier_c::StickyRouterAccum, sum_active_slots));
static_assert(offsetof(Exl3StickyRouterAccumPod, sum_nominal_slots)  == offsetof(optc::tier_c::StickyRouterAccum, sum_nominal_slots));
static_assert(offsetof(Exl3StickyRouterAccumPod, sum_jaccard)        == offsetof(optc::tier_c::StickyRouterAccum, sum_jaccard));
static_assert(offsetof(Exl3StickyRouterAccumPod, sum_hbm_ratio)      == offsetof(optc::tier_c::StickyRouterAccum, sum_hbm_ratio));
static_assert(offsetof(HcWeightViewPod, sc) == offsetof(kernels::flash_next::HcWeightView, sc));
static_assert(offsetof(HcWeightViewPod, f16) == offsetof(kernels::flash_next::HcWeightView, f16));
static_assert(offsetof(HcWeightViewPod, bf16) == offsetof(kernels::flash_next::HcWeightView, bf16));

static_assert(sizeof(QsaTreeLayerDescPod) == sizeof(kernels::flash_next::QsaTreeLayerDesc),
              "QsaTreeLayerDescPod size mismatch");
static_assert(alignof(QsaTreeLayerDescPod) == alignof(kernels::flash_next::QsaTreeLayerDesc),
              "QsaTreeLayerDescPod align mismatch");
static_assert(offsetof(QsaTreeLayerDescPod, KV_pages_k4v4) == offsetof(kernels::flash_next::QsaTreeLayerDesc, KV_pages_k4v4));
static_assert(offsetof(QsaTreeLayerDescPod, KV_pages_sc) == offsetof(kernels::flash_next::QsaTreeLayerDesc, KV_pages_sc));
static_assert(offsetof(QsaTreeLayerDescPod, K_tail) == offsetof(kernels::flash_next::QsaTreeLayerDesc, K_tail));
static_assert(offsetof(QsaTreeLayerDescPod, V_tail) == offsetof(kernels::flash_next::QsaTreeLayerDesc, V_tail));
static_assert(offsetof(QsaTreeLayerDescPod, tail_page_ids) == offsetof(kernels::flash_next::QsaTreeLayerDesc, tail_page_ids));
static_assert(offsetof(QsaTreeLayerDescPod, k_raw_cache) == offsetof(kernels::flash_next::QsaTreeLayerDesc, k_raw_cache));
static_assert(offsetof(QsaTreeLayerDescPod, k_blk_i8x4) == offsetof(kernels::flash_next::QsaTreeLayerDesc, k_blk_i8x4));
static_assert(offsetof(QsaTreeLayerDescPod, k_blk_sc) == offsetof(kernels::flash_next::QsaTreeLayerDesc, k_blk_sc));
static_assert(offsetof(QsaTreeLayerDescPod, idx_k_norm_w) == offsetof(kernels::flash_next::QsaTreeLayerDesc, idx_k_norm_w));
static_assert(offsetof(QsaTreeLayerDescPod, K_tree_spec) == offsetof(kernels::flash_next::QsaTreeLayerDesc, K_tree_spec));
static_assert(offsetof(QsaTreeLayerDescPod, V_tree_spec) == offsetof(kernels::flash_next::QsaTreeLayerDesc, V_tree_spec));
static_assert(offsetof(QsaTreeLayerDescPod, idx_raw_tree) == offsetof(kernels::flash_next::QsaTreeLayerDesc, idx_raw_tree));
static_assert(offsetof(QsaTreeLayerDescPod, d_host_kv_uva) == offsetof(kernels::flash_next::QsaTreeLayerDesc, d_host_kv_uva));
static_assert(offsetof(QsaTreeLayerDescPod, d_host_sc_uva) == offsetof(kernels::flash_next::QsaTreeLayerDesc, d_host_sc_uva));
static_assert(offsetof(QsaTreeLayerDescPod, d_blk_to_slot) == offsetof(kernels::flash_next::QsaTreeLayerDesc, d_blk_to_slot));
static_assert(offsetof(QsaTreeLayerDescPod, defect_cb_k) == offsetof(kernels::flash_next::QsaTreeLayerDesc, defect_cb_k));

static_assert(sizeof(RollingTailViewPod) == sizeof(kernels::qsa_k4v4::RollingTailView<__half>),
              "RollingTailViewPod size mismatch");
static_assert(sizeof(RollingTailConstViewPod) == sizeof(kernels::qsa_k4v4::RollingTailConstView<__half>),
              "RollingTailConstViewPod size mismatch");

namespace {

static inline size_t fn_align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

static inline bool fn_ops_env_bool(const char* name, bool def) noexcept {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def;
    return std::atoi(v) != 0;
}

static inline int fn_ops_env_int(const char* name, int def) noexcept {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def;
    return std::atoi(v);
}

static inline bool fn_ops_fast_router_enabled() noexcept {
    static const bool enabled = fn_ops_env_bool("OPTC_FN_FAST_ROUTER", false);
    return enabled;
}

static inline bool fn_ops_ple_hot_cache_enabled() noexcept {
    static const bool enabled = fn_ops_env_bool("OPTC_FN_PLE_HOT_CACHE", true);
    return enabled;
}

static inline bool fn_ops_ple_split_overlap_enabled() noexcept {
    static const bool enabled = fn_ops_env_bool("OPTC_FN_PLE_SPLIT_OVERLAP", true);
    return enabled;
}

static inline bool fn_ops_dedc_propagate_ops_enabled() noexcept {
    static const bool enabled = fn_ops_env_bool("OPTC_FN_DEDC_PROPAGATE_OPS", true);
    return enabled;
}

static inline int fn_ops_ple_hot_cache_mb() noexcept {
    static const int mb = (std::max)(0, (std::min)(1024, fn_ops_env_int("OPTC_FN_PLE_HOT_CACHE_MB", 256)));
    return mb;
}

static inline bool fn_ops_moe_reduce_vec8_enabled() noexcept {
    static const bool enabled = fn_ops_env_bool("OPTC_FN_MOE_REDUCE_VEC8", true);
    return enabled;
}

static inline void fn_cpu_pause() noexcept {
#if defined(_WIN32)
    YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#endif
}

static inline kernels::flash_next::HcWeightView to_hc_view(HcWeightViewPod v) noexcept {
    kernels::flash_next::HcWeightView out{};
    out.q8   = v.q8;
    out.sc   = v.sc;
    out.f16  = v.f16;
    out.bf16 = v.bf16;
    return out;
}

static inline kernels::qsa_k4v4::RollingTailView<__half> to_tail_rw(RollingTailViewPod v) noexcept {
    return kernels::qsa_k4v4::RollingTailView<__half>{v.K_tail, v.V_tail, v.tail_page_ids, v.tail_pages};
}

static inline kernels::qsa_k4v4::RollingTailConstView<__half> to_tail_ro(RollingTailConstViewPod v) noexcept {
    return kernels::qsa_k4v4::RollingTailConstView<__half>{v.K_tail, v.V_tail, v.tail_page_ids, v.tail_pages};
}

// ============================================================================
// Section 1: Zero-Spill Blackwell sm_120a Local Kernels (`static __global__`)
// ============================================================================
using optc::kernels::flash_next::HcWeightView;
using optc::kernels::qsa_k4v4::RollingTailConstView;
using optc::kernels::qsa_k4v4::RollingTailView;

// 1a) Generic-(H, R) Mini-Model Fallback Kernels
template <typename XType>
static __global__ __launch_bounds__(256)
void fn_ple_generic_gate_norm_kernel(
    const XType*  __restrict__ X_hc4,        // [T, 4, H]
    const __half* __restrict__ key_buf,      // [T, 4*H]
    const __half* __restrict__ val_buf,      // [T, H]
    const float*  __restrict__ norm_key_w,   // [4*H] (pre-folded 1+w)
    const float*  __restrict__ norm_query_w, // [4*H] (pre-folded 1+w)
    const float*  __restrict__ norm_conv_w,  // [4*H] (pre-folded 1+w)
    float*        __restrict__ gated_out,    // [T, 4*H]
    __half*       __restrict__ normed_out,   // [T, 4*H]
    int T, int H, float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    if (t >= T || s >= 4) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_k[8];
    __shared__ float sh_q[8];
    __shared__ float sh_dot[8];
    __shared__ float sh_g[8];

    const size_t x_base = (static_cast<size_t>(t) * 4 + s) * H;
    const size_t w_base = static_cast<size_t>(s) * H;
    const size_t v_base = static_cast<size_t>(t) * H;

    float ssk = 0.0f, ssq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float kv = __half2float(key_buf[x_base + d]);
        const float qv = std::is_same_v<XType, __half>
            ? __half2float(*reinterpret_cast<const __half*>(X_hc4 + x_base + d))
            : __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(X_hc4 + x_base + d));
        ssk = fmaf(kv, kv, ssk);
        ssq = fmaf(qv, qv, ssq);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ssk += __shfl_down_sync(0xffffffffu, ssk, o);
        ssq += __shfl_down_sync(0xffffffffu, ssq, o);
    }
    if (lane == 0) { sh_k[warp] = ssk; sh_q[warp] = ssq; }
    __syncthreads();
    if (warp == 0) {
        float sk = (lane < 8) ? sh_k[lane] : 0.0f;
        float sq = (lane < 8) ? sh_q[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            sk += __shfl_down_sync(0xffffffffu, sk, o);
            sq += __shfl_down_sync(0xffffffffu, sq, o);
        }
        if (lane == 0) {
            sh_k[0] = rsqrtf(sk / static_cast<float>(H) + eps);
            sh_q[0] = rsqrtf(sq / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();
    const float inv_k = sh_k[0];
    const float inv_q = sh_q[0];

    float dot = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float kv = __half2float(key_buf[x_base + d]) * inv_k * norm_key_w[w_base + d];
        const float qv = (std::is_same_v<XType, __half>
            ? __half2float(*reinterpret_cast<const __half*>(X_hc4 + x_base + d))
            : __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(X_hc4 + x_base + d)))
            * inv_q * norm_query_w[w_base + d];
        dot = fmaf(kv, qv, dot);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
    if (lane == 0) sh_dot[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float sd = (lane < 8) ? sh_dot[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sd += __shfl_down_sync(0xffffffffu, sd, o);
        if (lane == 0) {
            const float inv_sqrt_h = rsqrtf(static_cast<float>(H));
            const float x_dot = sd * inv_sqrt_h;
            const float sgn = (x_dot >= 0.0f) ? 1.0f : -1.0f;
            const float ss = (x_dot == 0.0f) ? 0.0f : (sgn * sqrtf(fmaxf(fabsf(x_dot), 1e-6f)));
            sh_dot[0] = 1.0f / (1.0f + expf(-ss));
        }
    }
    __syncthreads();
    const float gate = sh_dot[0];

    float ssg = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float gv = __half2float(val_buf[v_base + d]) * gate;
        gated_out[x_base + d] = gv;
        ssg = fmaf(gv, gv, ssg);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ssg += __shfl_down_sync(0xffffffffu, ssg, o);
    if (lane == 0) sh_g[warp] = ssg;
    __syncthreads();
    if (warp == 0) {
        float sg = (lane < 8) ? sh_g[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sg += __shfl_down_sync(0xffffffffu, sg, o);
        if (lane == 0) sh_g[0] = rsqrtf(sg / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_g = sh_g[0];

    for (int d = tid; d < H; d += 256) {
        const float nv = gated_out[x_base + d] * inv_g * norm_conv_w[w_base + d];
        normed_out[x_base + d] = __float2half_rn(nv);
    }
}

template <typename XType>
static __global__ __launch_bounds__(256)
void fn_ple_generic_conv_inject_kernel(
    XType*         __restrict__ X_hc4,           // [T, 4*H]
    const float*   __restrict__ gated_in,        // [T, 4*H]
    const __half*  __restrict__ normed_in,       // [T, 4*H]
    const __half*  __restrict__ conv_w,          // [4*H, 4]
    __half*        __restrict__ conv_state,      // [4*H, 9]
    __half*        __restrict__ conv_state_snap, // optional [4*H, 9]
    const int32_t* __restrict__ parent_idx,      // optional [T]
    bool write_state,
    int T, int C
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= C) return;

    const float w0 = __half2float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __half2float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __half2float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __half2float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    __half* st = conv_state + static_cast<size_t>(c) * 9;
    float hist0 = __half2float(st[0]), hist1 = __half2float(st[1]), hist2 = __half2float(st[2]);
    float hist3 = __half2float(st[3]), hist4 = __half2float(st[4]), hist5 = __half2float(st[5]);
    float hist6 = __half2float(st[6]), hist7 = __half2float(st[7]), hist8 = __half2float(st[8]);

    if (conv_state_snap != nullptr) {
        __half* sn = conv_state_snap + static_cast<size_t>(c) * 9;
        #pragma unroll
        for (int i = 0; i < 9; ++i) sn[i] = st[i];
    }

    if (parent_idx != nullptr) {
        for (int t = 0; t < T; ++t) {
            const float x_cur = __half2float(normed_in[static_cast<size_t>(t) * C + c]);
            auto get_back = [&](int k_back) -> float {
                int cur = t;
                int rem = k_back;
                while (rem > 0 && cur >= 0) {
                    const int p = parent_idx[cur];
                    if (p < 0) {
                        const int idx = 9 - rem;
                        if (idx < 0) return 0.0f;
                        return __half2float(st[idx]);
                    }
                    cur = p;
                    rem -= 1;
                }
                return (cur >= 0) ? __half2float(normed_in[static_cast<size_t>(cur) * C + c]) : 0.0f;
            };
            const float t9 = get_back(9);
            const float t6 = get_back(6);
            const float t3 = get_back(3);
            const float cv = fmaf(w0, t9, fmaf(w1, t6, fmaf(w2, t3, w3 * x_cur)));
            const float silu_cv = cv / (1.0f + expf(-cv));
            const float add_v = gated_in[static_cast<size_t>(t) * C + c] + silu_cv;
            const size_t xoff = static_cast<size_t>(t) * C + c;
            if constexpr (std::is_same_v<XType, __half>) {
                X_hc4[xoff] = __float2half_rn(__half2float(X_hc4[xoff]) + add_v);
            } else {
                X_hc4[xoff] = __float2bfloat16_rn(__bfloat162float(X_hc4[xoff]) + add_v);
            }
        }
        return;
    }

    for (int t = 0; t < T; ++t) {
        const float x_cur = __half2float(normed_in[static_cast<size_t>(t) * C + c]);
        const float cv = fmaf(w0, hist0, fmaf(w1, hist3, fmaf(w2, hist6, w3 * x_cur)));
        const float silu_cv = cv / (1.0f + expf(-cv));
        const float add_v = gated_in[static_cast<size_t>(t) * C + c] + silu_cv;
        const size_t xoff = static_cast<size_t>(t) * C + c;
        if constexpr (std::is_same_v<XType, __half>) {
            X_hc4[xoff] = __float2half_rn(__half2float(X_hc4[xoff]) + add_v);
        } else {
            X_hc4[xoff] = __float2bfloat16_rn(__bfloat162float(X_hc4[xoff]) + add_v);
        }
        hist0 = hist1; hist1 = hist2; hist2 = hist3;
        hist3 = hist4; hist4 = hist5; hist5 = hist6;
        hist6 = hist7; hist7 = hist8; hist8 = x_cur;
    }
    if (write_state) {
        st[0] = __float2half_rn(hist0); st[1] = __float2half_rn(hist1); st[2] = __float2half_rn(hist2);
        st[3] = __float2half_rn(hist3); st[4] = __float2half_rn(hist4); st[5] = __float2half_rn(hist5);
        st[6] = __float2half_rn(hist6); st[7] = __float2half_rn(hist7); st[8] = __float2half_rn(hist8);
    }
}

static __global__ __launch_bounds__(256)
void fn_ple_conv_commit_kernel(
    __half*        __restrict__ conv_state,      // [4*H, 9]
    const __half*  __restrict__ conv_state_snap, // [4*H, 9] pre-round snapshot
    const __half*  __restrict__ normed_spec,     // [T_spec, 4*H]
    const int32_t* __restrict__ win_path,        // optional [n_commit]; nullptr => linear [0..n_commit-1]
    const int32_t* __restrict__ d_n_commit,      // device scalar >= 0 (if host_n_commit < 0)
    int host_n_commit,
    int C
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= C) return;
    const int n_commit = (host_n_commit >= 0) ? host_n_commit : *d_n_commit;
    __half* dst = conv_state + static_cast<size_t>(c) * 9;
    const __half* src = conv_state_snap + static_cast<size_t>(c) * 9;
    if (n_commit <= 0) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) dst[i] = src[i];
        return;
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int offset_from_start = n_commit - (9 - i);
        if (offset_from_start < 0) {
            dst[i] = src[9 + offset_from_start];
        } else {
            const int tok_idx = (win_path != nullptr) ? win_path[offset_from_start] : offset_from_start;
            dst[i] = normed_spec[static_cast<size_t>(tok_idx) * C + c];
        }
    }
}

template <typename XType>
static __global__ __launch_bounds__(256)
void fn_hc_generic_rmsnorm_kernel(
    const XType* __restrict__ X_hc4,   // [T, 4, H]
    const float* __restrict__ gamma,   // [4, H] (pre-folded 1+w)
    float*       __restrict__ x_norm,  // [T, 4*H]
    int T, int H, float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    if (t >= T || s >= 4) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh[8];

    const size_t base = (static_cast<size_t>(t) * 4 + s) * H;
    const size_t gbase = static_cast<size_t>(s) * H;
    float ss = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = std::is_same_v<XType, __half>
            ? __half2float(*reinterpret_cast<const __half*>(X_hc4 + base + d))
            : __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(X_hc4 + base + d));
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 8) ? sh[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) sh[0] = rsqrtf(sum / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = sh[0];
    for (int d = tid; d < H; d += 256) {
        const float v = std::is_same_v<XType, __half>
            ? __half2float(*reinterpret_cast<const __half*>(X_hc4 + base + d))
            : __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(X_hc4 + base + d));
        x_norm[base + d] = v * inv * gamma[gbase + d];
    }
}

static __global__ __launch_bounds__(256)
void fn_hc_generic_down_inj_kernel(
    const float* __restrict__ x_norm, // [T, 4*H]
    HcWeightView W_down,              // [R, 4*H]
    HcWeightView W_inj,               // [4, 4*H] (may be invalid)
    float*       __restrict__ z_out,  // [T, R]
    float*       __restrict__ post,   // [T, 4] (may be nullptr)
    int T, int C, int R
) {
    const int row = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const bool is_inj = (row >= R);
    if (t >= T || (!is_inj && row >= R) || (is_inj && (post == nullptr || !W_inj.valid() || (row - R) >= 4))) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh[8];

    const float* xr = x_norm + static_cast<size_t>(t) * C;
    const int r = is_inj ? (row - R) : row;
    const int8_t*        w_q8   = is_inj ? W_inj.q8   : W_down.q8;
    const float*         w_sc   = is_inj ? W_inj.sc   : W_down.sc;
    const __half*        w_f16  = is_inj ? W_inj.f16  : W_down.f16;
    const __nv_bfloat16* w_bf16 = is_inj ? W_inj.bf16 : W_down.bf16;
    const float sc = (w_q8 != nullptr && w_sc != nullptr) ? w_sc[r] : 1.0f;

    float acc = 0.0f;
    for (int c = tid; c < C; c += 256) {
        float wv = 0.0f;
        if (w_q8 != nullptr && w_sc != nullptr) wv = static_cast<float>(w_q8[static_cast<size_t>(r) * C + c]) * sc;
        else if (w_f16 != nullptr)              wv = __half2float(w_f16[static_cast<size_t>(r) * C + c]);
        else if (w_bf16 != nullptr)             wv = __bfloat162float(w_bf16[static_cast<size_t>(r) * C + c]);
        acc = fmaf(xr[c], wv, acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) sh[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 8) ? sh[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) {
            const float s = sum * 0.25f;
            if (is_inj) {
                post[static_cast<size_t>(t) * 4 + r] = 2.0f / (1.0f + expf(-s));
            } else {
                z_out[static_cast<size_t>(t) * R + r] = s / (1.0f + expf(-s));
            }
        }
    }
}

template <typename OutT>
static __global__ __launch_bounds__(256)
void fn_hc_generic_up_mix_kernel(
    const float* __restrict__ z_in,   // [T, R]
    HcWeightView W_up,                // [4*H, R]
    const float* __restrict__ x_norm, // [T, 4*H]
    OutT*        __restrict__ h_out,  // [T, H]
    int T, int H, int R
) {
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || d >= H) return;

    const float* zr = z_in + static_cast<size_t>(t) * R;
    const float* xr = x_norm + static_cast<size_t>(t) * (4 * H);

    float mix = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int r = s * H + d;
        const float sc = W_up.is_int8() ? W_up.sc[r] : 1.0f;
        float dot = 0.0f;
        for (int k = 0; k < R; ++k) {
            float wv = 0.0f;
            if (W_up.is_int8())      wv = static_cast<float>(W_up.q8[static_cast<size_t>(r) * R + k]) * sc;
            else if (W_up.is_f16())  wv = __half2float(W_up.f16[static_cast<size_t>(r) * R + k]);
            else if (W_up.is_bf16()) wv = __bfloat162float(W_up.bf16[static_cast<size_t>(r) * R + k]);
            dot = fmaf(zr[k], wv, dot);
        }
        const float g = 1.0f / (1.0f + expf(-dot));
        mix = fmaf(g, xr[r], mix);
    }
    const float out_v = 0.25f * mix;
    if constexpr (std::is_same_v<OutT, __half>) {
        h_out[static_cast<size_t>(t) * H + d] = __float2half_rn(out_v);
    } else {
        h_out[static_cast<size_t>(t) * H + d] = __float2bfloat16_rn(out_v);
    }
}

template <typename XType, typename UpdT>
static __global__ __launch_bounds__(256)
void fn_hc_generic_write_kernel(
    XType*         __restrict__ X_hc4,   // [T, 4, H]
    const UpdT*    __restrict__ y_out,   // [T, H]
    const UpdT*    __restrict__ y_add,   // optional [T, H]
    const float*   __restrict__ post_w,  // [T, 4]
    __nv_bfloat16* __restrict__ tap_out, // optional [T, n_taps, H]
    int tap_slot, int tap_n_taps,
    int T, int H
) {
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || d >= H) return;

    float u = std::is_same_v<UpdT, __half>
        ? __half2float(*reinterpret_cast<const __half*>(y_out + static_cast<size_t>(t) * H + d))
        : __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(y_out + static_cast<size_t>(t) * H + d));
    if (y_add != nullptr) {
        u += std::is_same_v<UpdT, __half>
            ? __half2float(*reinterpret_cast<const __half*>(y_add + static_cast<size_t>(t) * H + d))
            : __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(y_add + static_cast<size_t>(t) * H + d));
    }
    float mean = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t off = (static_cast<size_t>(t) * 4 + s) * H + d;
        const float x0 = std::is_same_v<XType, __half>
            ? __half2float(*reinterpret_cast<const __half*>(X_hc4 + off))
            : __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(X_hc4 + off));
        const float x1 = fmaf(post_w[static_cast<size_t>(t) * 4 + s], u, x0);
        if constexpr (std::is_same_v<XType, __half>) X_hc4[off] = __float2half_rn(x1);
        else                                         X_hc4[off] = __float2bfloat16_rn(x1);
        mean += x1;
    }
    if (tap_out != nullptr) {
        const size_t toff = (static_cast<size_t>(t) * tap_n_taps + tap_slot) * H + d;
        tap_out[toff] = __float2bfloat16_rn(0.25f * mean);
    }
}

// 1b) GDN Kernels
static __global__ __launch_bounds__(256)
void fn_gdn_conv1d_silu_kernel(
    const __half*        __restrict__ qkv_raw,    // [T, C_qkv]
    const __nv_bfloat16* __restrict__ conv_w,     // [C_qkv, 4]
    __nv_bfloat16*       __restrict__ conv_state, // [3, C_qkv]
    __nv_bfloat16*       __restrict__ qkv_silu,   // [T, C_qkv]
    __nv_bfloat16*       __restrict__ raw_save,   // optional [T, C_qkv]
    const int32_t*       __restrict__ parent_idx, // optional [T]
    bool write_state,
    int T, int C_qkv
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= C_qkv) return;

    const float w0 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    float h0 = __bfloat162float(conv_state[static_cast<size_t>(0) * C_qkv + c]);
    float h1 = __bfloat162float(conv_state[static_cast<size_t>(1) * C_qkv + c]);
    float h2 = __bfloat162float(conv_state[static_cast<size_t>(2) * C_qkv + c]);

    if (parent_idx != nullptr) {
        for (int t = 0; t < T; ++t) {
            const float x0 = __half2float(qkv_raw[static_cast<size_t>(t) * C_qkv + c]);
            if (raw_save != nullptr) {
                raw_save[static_cast<size_t>(t) * C_qkv + c] = __float2bfloat16_rn(x0);
            }
            const int p1 = parent_idx[t];
            float x1 = (p1 < 0) ? h2 : __half2float(qkv_raw[static_cast<size_t>(p1) * C_qkv + c]);
            int p2 = (p1 < 0) ? -2 : parent_idx[p1];
            float x2 = (p1 < 0) ? h1 : ((p2 < 0) ? h2 : __half2float(qkv_raw[static_cast<size_t>(p2) * C_qkv + c]));
            float x3 = 0.0f;
            if (p1 < 0) {
                x3 = h0;
            } else if (p2 < 0) {
                x3 = h1;
            } else {
                const int p3 = parent_idx[p2];
                x3 = (p3 < 0) ? h2 : __half2float(qkv_raw[static_cast<size_t>(p3) * C_qkv + c]);
            }
            const float cv = fmaf(w0, x3, fmaf(w1, x2, fmaf(w2, x1, w3 * x0)));
            const float sv = cv / (1.0f + expf(-cv));
            qkv_silu[static_cast<size_t>(t) * C_qkv + c] = __float2bfloat16_rn(sv);
        }
        return;
    }

    for (int t = 0; t < T; ++t) {
        const float x0 = __half2float(qkv_raw[static_cast<size_t>(t) * C_qkv + c]);
        if (raw_save != nullptr) {
            raw_save[static_cast<size_t>(t) * C_qkv + c] = __float2bfloat16_rn(x0);
        }
        const float cv = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x0)));
        const float sv = cv / (1.0f + expf(-cv));
        qkv_silu[static_cast<size_t>(t) * C_qkv + c] = __float2bfloat16_rn(sv);
        h0 = h1;
        h1 = h2;
        h2 = x0;
    }

    if (write_state) {
        conv_state[static_cast<size_t>(0) * C_qkv + c] = __float2bfloat16_rn(h0);
        conv_state[static_cast<size_t>(1) * C_qkv + c] = __float2bfloat16_rn(h1);
        conv_state[static_cast<size_t>(2) * C_qkv + c] = __float2bfloat16_rn(h2);
    }
}

static __global__ __launch_bounds__(128)
void fn_qsa_k_raw_tail_xfer_kernel(
    float*       __restrict__ k_raw_ring, // [raw_ring_cap, 128]
    float*       __restrict__ packed_rem, // [3, 128]
    int start_pos, int rem_cnt, int raw_ring_mask, bool to_ring
) {
    const int j = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (j >= rem_cnt || d >= 128) return;
    const int slot = (start_pos + j) & raw_ring_mask;
    if (to_ring) {
        k_raw_ring[static_cast<size_t>(slot) * 128 + d] = packed_rem[static_cast<size_t>(j) * 128 + d];
    } else {
        packed_rem[static_cast<size_t>(j) * 128 + d] = k_raw_ring[static_cast<size_t>(slot) * 128 + d];
    }
}

static __global__ __launch_bounds__(128)
void fn_gdn_split_l2norm_kernel(
    const __nv_bfloat16* __restrict__ qkv_silu, // [T, (2*Hk + Hv) * 128]
    __nv_bfloat16*       __restrict__ Q_out,    // [T, Hk, 128]
    __nv_bfloat16*       __restrict__ K_out,    // [T, Hk, 128]
    __nv_bfloat16*       __restrict__ V_out,    // [T, Hv, 128]
    int T, int Hk, int Hv, float q_scale
) {
    const int tot_h = 2 * Hk + Hv;
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lin_h = static_cast<int>(blockIdx.x) * 4 + warp_in_blk;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || lin_h >= tot_h) return;

    const __nv_bfloat16* src = qkv_silu + (static_cast<size_t>(t) * tot_h + lin_h) * kGdnD + lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    if (lin_h >= 2 * Hk) {
        const int hv = lin_h - 2 * Hk;
        __nv_bfloat16* dst = V_out + (static_cast<size_t>(t) * Hv + hv) * kGdnD + lane * 4;
        *reinterpret_cast<uint2*>(dst) = raw;
        return;
    }

    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);
    float ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float sc = rsqrtf(ss + 1e-6f) * ((lin_h < Hk) ? q_scale : 1.0f);

    uint2 out_raw;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob2[0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
    ob2[1] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);

    __nv_bfloat16* dst = (lin_h < Hk)
        ? (Q_out + (static_cast<size_t>(t) * Hk + lin_h) * kGdnD + lane * 4)
        : (K_out + (static_cast<size_t>(t) * Hk + (lin_h - Hk)) * kGdnD + lane * 4);
    *reinterpret_cast<uint2*>(dst) = out_raw;
}

static __global__ __launch_bounds__(256)
void fn_gdn_ab_gate_kernel(
    const __half* __restrict__ a_raw,   // [T, Hv]
    const __half* __restrict__ b_raw,   // [T, Hv]
    const float*  __restrict__ A_log,   // [Hv]
    const float*  __restrict__ dt_bias, // [Hv]
    float*        __restrict__ decay,   // [T, Hv]
    float*        __restrict__ beta,    // [T, Hv]
    int T, int Hv
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= T * Hv) return;
    const int hv = idx % Hv;
    const float a  = __half2float(a_raw[idx]) + dt_bias[hv];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    decay[idx] = -expf(A_log[hv]) * sp;
    const float b = __half2float(b_raw[idx]);
    beta[idx]  = 1.0f / (1.0f + expf(-b));
}

template <bool WRITE_STATE>
static __global__ __launch_bounds__(256, 2)
void fn_gdn_step_splitdv_kernel(
    float*               __restrict__ S,      // [Hv, 128, 128]
    const __nv_bfloat16* __restrict__ Q,      // [T, Hk, 128]
    const __nv_bfloat16* __restrict__ K,      // [T, Hk, 128]
    const __nv_bfloat16* __restrict__ V,      // [T, Hv, 128]
    const float*         __restrict__ decay,  // [T, Hv]
    const float*         __restrict__ beta,   // [T, Hv]
    float*               __restrict__ Y_raw,  // [T, Hv, 128]
    int T, int Hk, int Hv
) {
    constexpr int DV = 32;
    const int hv    = static_cast<int>(blockIdx.x);
    const int vblk  = static_cast<int>(blockIdx.y); // 0..3
    if (hv >= Hv || T <= 0) return;
    const int hk    = hv / (Hv / Hk);
    const int v0    = vblk * DV;
    const int tid   = static_cast<int>(threadIdx.x); // 0..255
    const int r_loc = tid >> 3;                      // 0..31
    const int seg   = tid & 7;                       // 0..7
    const int r     = v0 + r_loc;

    __shared__ alignas(16) float sh_q[kGdnD];
    __shared__ alignas(16) float sh_k[kGdnD];
    __shared__ alignas(16) float sh_y[DV];

    float4* s_row4 = reinterpret_cast<float4*>(S + (static_cast<size_t>(hv) * kGdnD + r) * kGdnD);
    float4 s4[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s4[i] = s_row4[i * 8 + seg];

    for (int t = 0; t < T; ++t) {
        if (tid < kGdnD) {
            sh_q[tid] = __bfloat162float(Q[(static_cast<size_t>(t) * Hk + hk) * kGdnD + tid]);
        } else {
            const int c = tid - kGdnD;
            sh_k[c] = __bfloat162float(K[(static_cast<size_t>(t) * Hk + hk) * kGdnD + c]);
        }
        const float alpha = __expf(decay[static_cast<size_t>(t) * Hv + hv]);
        const float bt    = beta[static_cast<size_t>(t) * Hv + hv];
        const float v_r   = __bfloat162float(V[(static_cast<size_t>(t) * Hv + hv) * kGdnD + r]);
        __syncthreads();

        float pred = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = (i * 8 + seg) * 4;
            const float4 kv = *reinterpret_cast<const float4*>(&sh_k[c]);
            s4[i].x *= alpha; s4[i].y *= alpha; s4[i].z *= alpha; s4[i].w *= alpha;
            pred = fmaf(s4[i].x, kv.x, fmaf(s4[i].y, kv.y, fmaf(s4[i].z, kv.z, fmaf(s4[i].w, kv.w, pred))));
        }
        pred += __shfl_xor_sync(0xffffffffu, pred, 4);
        pred += __shfl_xor_sync(0xffffffffu, pred, 2);
        pred += __shfl_xor_sync(0xffffffffu, pred, 1);

        const float delta_r = bt * (v_r - pred);
        float yp = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = (i * 8 + seg) * 4;
            const float4 kv = *reinterpret_cast<const float4*>(&sh_k[c]);
            const float4 qv = *reinterpret_cast<const float4*>(&sh_q[c]);
            s4[i].x = fmaf(delta_r, kv.x, s4[i].x);
            s4[i].y = fmaf(delta_r, kv.y, s4[i].y);
            s4[i].z = fmaf(delta_r, kv.z, s4[i].z);
            s4[i].w = fmaf(delta_r, kv.w, s4[i].w);
            yp = fmaf(s4[i].x, qv.x, fmaf(s4[i].y, qv.y, fmaf(s4[i].z, qv.z, fmaf(s4[i].w, qv.w, yp))));
        }
        yp += __shfl_xor_sync(0xffffffffu, yp, 4);
        yp += __shfl_xor_sync(0xffffffffu, yp, 2);
        yp += __shfl_xor_sync(0xffffffffu, yp, 1);

        if (seg == 0) sh_y[r_loc] = yp;
        __syncthreads();
        if (tid < DV) {
            Y_raw[(static_cast<size_t>(t) * Hv + hv) * kGdnD + v0 + tid] = sh_y[tid];
        }
        __syncthreads();
    }

    if constexpr (WRITE_STATE) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_row4[i * 8 + seg] = s4[i];
    }
}

static __global__ __launch_bounds__(128)
void fn_gdn_norm_sigmoid_gate_kernel(
    const float*  __restrict__ Y_raw,  // [T, Hv, 128]
    const __half* __restrict__ Z_in,   // [T, Hv, 128]
    const float*  __restrict__ norm_w, // [128]
    __half*       __restrict__ Y_out,  // [T, Hv, 128]
    int T, int Hv, float eps
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx_th = static_cast<int>(blockIdx.x) * 4 + warp;
    if (idx_th >= T * Hv) return;

    const size_t base = static_cast<size_t>(idx_th) * kGdnD + lane * 4;
    const float4 yv = *reinterpret_cast<const float4*>(Y_raw + base);
    float ss = fmaf(yv.x, yv.x, fmaf(yv.y, yv.y, fmaf(yv.z, yv.z, yv.w * yv.w)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float4 gw = *reinterpret_cast<const float4*>(norm_w + lane * 4);
    const uint2 zraw = *reinterpret_cast<const uint2*>(Z_in + base);
    const __half2* zh2 = reinterpret_cast<const __half2*>(&zraw);
    const float2 z0 = __half22float2(zh2[0]);
    const float2 z1 = __half22float2(zh2[1]);

    auto sig = [](float z) -> float { return 1.0f / (1.0f + __expf(-z)); };
    const float r0 = (yv.x * inv * gw.x) * sig(z0.x);
    const float r1 = (yv.y * inv * gw.y) * sig(z0.y);
    const float r2 = (yv.z * inv * gw.z) * sig(z1.x);
    const float r3 = (yv.w * inv * gw.w) * sig(z1.y);

    uint2 oraw;
    __half2* oh2 = reinterpret_cast<__half2*>(&oraw);
    oh2[0] = __floats2half2_rn(r0, r1);
    oh2[1] = __floats2half2_rn(r2, r3);
    *reinterpret_cast<uint2*>(Y_out + base) = oraw;
}

// 1c) QSA + Indexer Helpers
static __global__ __launch_bounds__(256)
void fn_f16_to_bf16_kernel(
    const __half*  __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int N
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < N) dst[i] = __float2bfloat16_rn(__half2float(src[i]));
}

static __global__ __launch_bounds__(128)
void fn_idx_pool_dev_pos_kernel(
    const float*   __restrict__ k_raw_cache, // [raw_ring_mask + 1, 128]
    const float*   __restrict__ k_norm_w,    // [128]
    int32_t*       __restrict__ k_blk_i8x4,  // [max_blocks, 32]
    float*         __restrict__ k_blk_sc,    // [max_blocks]
    const int32_t* __restrict__ pos_ids,     // [T]
    int T, int max_blocks, float rope_theta, float eps, int raw_ring_mask
) {
    if (T <= 0) return;
    int min_p = 0x7fffffff;
    int max_p = -1;
    if (T <= 64) {
        for (int i = 0; i < T; ++i) {
            const int pi = pos_ids[i];
            if (pi >= 0) {
                if (pi < min_p) min_p = pi;
                if (pi > max_p) max_p = pi;
            }
        }
    } else {
        const int p0 = pos_ids[0];
        const int pN = pos_ids[T - 1];
        min_p = (p0 < pN) ? p0 : pN;
        max_p = (p0 > pN) ? p0 : pN;
    }
    if (max_p < 0 || min_p > max_p) return;
    const int blk_beg = min_p >> 2;
    const int blk_end = (max_p + 1) >> 2;
    const int n_blks  = blk_end - blk_beg;
    if (n_blks <= 0) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int local_b = static_cast<int>(blockIdx.x) * 4 + warp;
    if (local_b >= n_blks) return;
    const int b = blk_beg + local_b;
    if (b < 0 || b >= max_blocks) return;

    const int start_pos = b * 4;
    const int d0 = lane * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int slot = (start_pos + j) & raw_ring_mask;
        const float4 v = *reinterpret_cast<const float4*>(k_raw_cache + static_cast<size_t>(slot) * 128 + d0);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    float v0 = acc.x * 0.25f, v1 = acc.y * 0.25f, v2 = acc.z * 0.25f, v3 = acc.w * 0.25f;

    v0 = __half2float(__float2half_rn(v0));
    v1 = __half2float(__float2half_rn(v1));
    v2 = __half2float(__float2half_rn(v2));
    v3 = __half2float(__float2half_rn(v3));

    float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    const float4 gw = *reinterpret_cast<const float4*>(k_norm_w + d0);
    v0 *= inv * gw.x; v1 *= inv * gw.y; v2 *= inv * gw.z; v3 *= inv * gw.w;

    if (lane < 16) {
        const bool is_lo = (lane < 8);
        const int pair_base = (lane & 7) * 4;
        const float neg_log2_theta = -log2f(rope_theta);
        const float inv_nrot = 2.0f / 64.0f;
        const float pos_f = static_cast<float>(start_pos);
        const double pos_d = static_cast<double>(start_pos);
        const bool yarn_on = (optc::kernels::yarn_rope::c_yarn_rope.active != 0);
        auto rot1 = [&](float val, int k) -> float {
            const float partner = __shfl_xor_sync(0x0000FFFFu, val, 8);
            float s, c;
            if (yarn_on) {
                const double inv_f = optc::kernels::yarn_rope::c_yarn_rope.inv_freq[pair_base + k];
                optc::kernels::flash_next::detail::rope_sincos_f32(pos_d, inv_f, s, c);
            } else {
                const float freq = exp2f(neg_log2_theta * (static_cast<float>(pair_base + k) * inv_nrot));
                __sincosf(pos_f * freq, &s, &c);
            }
            const float x0 = is_lo ? val : partner;
            const float x1 = is_lo ? partner : val;
            return is_lo ? fmaf(x0, c, -x1 * s) : fmaf(x1, c, x0 * s);
        };
        v0 = rot1(v0, 0); v1 = rot1(v1, 1); v2 = rot1(v2, 2); v3 = rot1(v3, 3);
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = fmaxf(amax / 127.0f, 1e-8f);
    const float inv_sc = 1.0f / sc;

    auto q_i8 = [&](float x) -> uint32_t {
        const int q = max(-127, min(127, __float2int_rn(x * inv_sc)));
        return static_cast<uint32_t>(static_cast<int8_t>(q)) & 0xFFu;
    };
    const uint32_t packed = q_i8(v0) | (q_i8(v1) << 8) | (q_i8(v2) << 16) | (q_i8(v3) << 24);
    k_blk_i8x4[static_cast<size_t>(b) * 32 + lane] = static_cast<int32_t>(packed);
    if (lane == 0) k_blk_sc[b] = sc;
}

static __global__ __launch_bounds__(256)
void fn_idx_score_dev_pos_kernel(
    const int32_t* __restrict__ q_i8x4,     // [T, 4, 32]
    const float*   __restrict__ q_sc,       // [T, 4]
    const int32_t* __restrict__ k_blk_i8x4, // [max_blocks, 32]
    const float*   __restrict__ k_blk_sc,   // [max_blocks]
    const int32_t* __restrict__ pos_ids,    // [T]
    float*         __restrict__ scores_out, // [T, score_stride]
    int T, int score_stride,
    const int32_t* __restrict__ d_prefix_len = nullptr
) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T) return;
    const int causal_len = (d_prefix_len != nullptr) ? (*d_prefix_len) : (pos_ids[t] + 1);
    const int nb = causal_len >> 2;
    if (nb <= kIdxTopKBlk) return;
    if (static_cast<int>(blockIdx.x) * 8 >= nb) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t sh_q[4][32];
    __shared__ float   sh_qs[4];
    if (tid < 128) {
        sh_q[tid >> 5][tid & 31] = q_i8x4[(static_cast<size_t>(t) * 4 + (tid >> 5)) * 32 + (tid & 31)];
    }
    if (tid < 4) sh_qs[tid] = q_sc[static_cast<size_t>(t) * 4 + tid];
    __syncthreads();

    float* srow = scores_out + static_cast<size_t>(t) * score_stride;
    const int b_stride = static_cast<int>(gridDim.x) * 8;
    for (int b = static_cast<int>(blockIdx.x) * 8 + warp; b < nb; b += b_stride) {
        const int32_t kv = k_blk_i8x4[static_cast<size_t>(b) * 32 + lane];
        const float ksc  = k_blk_sc[b];
        int32_t d0 = __dp4a(sh_q[0][lane], kv, 0);
        int32_t d1 = __dp4a(sh_q[1][lane], kv, 0);
        int32_t d2 = __dp4a(sh_q[2][lane], kv, 0);
        int32_t d3 = __dp4a(sh_q[3][lane], kv, 0);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o);
            d2 += __shfl_xor_sync(0xffffffffu, d2, o);
            d3 += __shfl_xor_sync(0xffffffffu, d3, o);
        }
        if (lane == 0) {
            const float sum = fmaxf(static_cast<float>(d0) * sh_qs[0] * ksc, 0.0f)
                            + fmaxf(static_cast<float>(d1) * sh_qs[1] * ksc, 0.0f)
                            + fmaxf(static_cast<float>(d2) * sh_qs[2] * ksc, 0.0f)
                            + fmaxf(static_cast<float>(d3) * sh_qs[3] * ksc, 0.0f);
            srow[b] = sum;
        }
    }
}

static __global__ __launch_bounds__(256, 2)
void fn_qsa_k4v4_tail_sparse_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint32_t*      __restrict__ KV_pages_k4v4,
    const float*         __restrict__ KV_pages_sc,
    RollingTailConstView<__half> tail,
    const int32_t*       __restrict__ page_table,
    const int32_t*       __restrict__ pos_ids,
    const int32_t*       __restrict__ sparse_blocks, // [T, 513]
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16*       __restrict__ Y,
    int T, int Hq, int Hkv, float scale,
    const int32_t*       __restrict__ blk_phys_slots = nullptr
) {
    namespace qd = optc::kernels::qsa_k4v4::detail;
    constexpr int D = 256;
    constexpr float kLog2e = 1.44269504088896340736f;

    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const int lin_x    = static_cast<int>(blockIdx.x);
    const int t        = (n_hq_grp == 1) ? lin_x : (lin_x / n_hq_grp);
    const int hq_grp   = (n_hq_grp == 1) ? 0     : (lin_x - t * n_hq_grp);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int hq_sub0  = hq_grp * 8;
    const int hq_cnt   = min(8, gqa - hq_sub0);
    if (t >= T || hkv >= Hkv || warp >= hq_cnt) return;

    const int hq         = hkv * gqa + hq_sub0 + warp;
    const int causal_len = __ldg(pos_ids + t) + 1;
    if (causal_len <= 0) return;

    const int tp_cnt  = (tail.K_tail != nullptr && tail.V_tail != nullptr && tail.tail_page_ids != nullptr)
                        ? tail.tail_pages : 0;
    const int32_t tp0 = (tp_cnt > 0) ? __ldg(tail.tail_page_ids + 0) : -1;
    const int32_t tp1 = (tp_cnt > 1) ? __ldg(tail.tail_page_ids + 1) : -1;
    const int32_t tp2 = (tp_cnt > 2) ? __ldg(tail.tail_page_ids + 2) : -1;
    const int32_t tp3 = (tp_cnt > 3) ? __ldg(tail.tail_page_ids + 3) : -1;

    const int32_t* sblk = sparse_blocks + static_cast<size_t>(t) * kIdxSlotCap;
    const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
    const float scale_log2e = scale * kLog2e;

    float o_h[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_h = -1e30f, l_h = 0.0f;

    {
        int32_t q8_a, q8_b, q_bias;
        float q_sc_scaled2;
        qd::prepare_q_k4v4<D>(q_ptr, lane, scale_log2e, q8_a, q8_b, q_bias, q_sc_scaled2);

        for (int bi = 0; bi < kIdxSlotCap; ++bi) {
            const int blk_id = __ldg(sblk + bi);
            if (blk_id < 0 || (blk_id << 2) >= causal_len) continue;
            if (tp_cnt > 0) {
                const int lp   = blk_id >> 7;
                const int slot = qd::ring_slot_of(lp, tp_cnt);
                if (qd::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) continue;
            }
            const int phys_blk = (blk_phys_slots != nullptr)
                ? __ldg(blk_phys_slots + static_cast<size_t>(t) * kIdxSlotCap + bi)
                : blk_id;
            const int page_id = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
            qd::k4v4_block_step_d256(
                KV_pages_k4v4, KV_pages_sc, page_id, phys_blk & 127, hkv, Hkv,
                blk_id << 2, causal_len, lane, q8_a, q8_b, q_bias, q_sc_scaled2, o_h, m_h, l_h);
        }
        if (l_h > 0.0f) {
            qd::wht_dim_8<D>(o_h, lane);
        }
    }

    if (tp_cnt > 0) {
        const qd::PackedTailQ4<__half> pq = qd::load_packed_tail_q4<__half>(q_ptr, scale_log2e);
        for (int bi = 0; bi < kIdxSlotCap; ++bi) {
            const int blk_id = __ldg(sblk + bi);
            if (blk_id < 0 || (blk_id << 2) >= causal_len) continue;
            const int lp   = blk_id >> 7;
            const int slot = qd::ring_slot_of(lp, tp_cnt);
            if (qd::select_tail_pid(slot, tp0, tp1, tp2, tp3) != lp) continue;
            qd::tail_block_step_d256(
                tail.K_tail, tail.V_tail, slot, blk_id & 127, hkv, Hkv,
                blk_id << 2, causal_len, lane, pq, o_h, m_h, l_h);
        }
    }

    const float inv_l = (l_h > 0.0f) ? (1.0f / l_h) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o_h[i] *= inv_l;

    const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
    if (gate != nullptr) {
        float gf[8];
        qd::load_vec8_f32(gate + y_off, gf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_h[i] *= (1.0f / (1.0f + __expf(-gf[i])));
    }
    qd::store_vec8_f32(Y + y_off, o_h);
}

// 1d) MoE + Shared Expert Kernels
static __global__ __launch_bounds__(256)
void fn_swiglu_half_kernel(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half*       __restrict__ out,
    int N_elems
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int i2  = idx * 2;
    if (i2 + 1 < N_elems) {
        const float2 g = __half22float2(*reinterpret_cast<const __half2*>(gate + i2));
        const float2 u = __half22float2(*reinterpret_cast<const __half2*>(up + i2));
        const float r0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
        const float r1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
        *reinterpret_cast<__half2*>(out + i2) = __floats2half2_rn(r0, r1);
    } else if (i2 < N_elems) {
        const float g = __half2float(gate[i2]);
        const float u = __half2float(up[i2]);
        out[i2] = __float2half_rn((g / (1.0f + __expf(-g))) * u);
    }
}

template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256)
void fn_moe_csr_reduce_kernel(
    const __half*  __restrict__ Y_down,
    const int32_t* __restrict__ tok_slot_map,
    const float*   __restrict__ raw_w,
    __half*        __restrict__ Y_moe,
    int T, int H, int K,
    const int32_t*              d_active_T = nullptr
) {
    const int d2 = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 2;
    if (d2 >= H) return;
    int eff_T = T;
    if constexpr (HAS_ACTIVE_T) {
        if (d_active_T != nullptr) {
            int32_t raw_t = T;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(raw_t) : "l"(d_active_T));
            eff_T = raw_t;
            if (eff_T < 1) eff_T = 1;
            if (eff_T > T) eff_T = T;
        }
    }

    for (int t = static_cast<int>(blockIdx.y); t < eff_T; t += static_cast<int>(gridDim.y)) {
        float a0 = 0.0f, a1 = 0.0f;
        const int32_t* sm = tok_slot_map + static_cast<size_t>(t) * K;
        const float*   rw = raw_w        + static_cast<size_t>(t) * K;
        for (int k = 0; k < K; ++k) {
            const int slot = sm[k];
            const float w  = rw[k];
            if (slot < 0 || w == 0.0f) continue;
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(Y_down + static_cast<size_t>(slot) * H + d2));
            a0 = fmaf(w, v.x, a0);
            a1 = fmaf(w, v.y, a1);
        }
        *reinterpret_cast<__half2*>(Y_moe + static_cast<size_t>(t) * H + d2) = __floats2half2_rn(a0, a1);
    }
}

// Wave F4: 128-bit `uint4` (8 halves/thread) + SMEM-cached `slot[k]/w[k]` MoE CSR Reduce (0-bit exact!)
template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256)
void fn_moe_csr_reduce_vec8_kernel(
    const __half*  __restrict__ Y_down,
    const int32_t* __restrict__ tok_slot_map,
    const float*   __restrict__ raw_w,
    __half*        __restrict__ Y_moe,
    int T, int H, int K,
    const int32_t*              d_active_T = nullptr
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int d8  = (static_cast<int>(blockIdx.x) * 256 + tid) * 8;
    int eff_T = T;
    if constexpr (HAS_ACTIVE_T) {
        if (d_active_T != nullptr) {
            int32_t raw_t = T;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(raw_t) : "l"(d_active_T));
            eff_T = raw_t;
            if (eff_T < 1) eff_T = 1;
            if (eff_T > T) eff_T = T;
        }
    }

    __shared__ int32_t sh_slot[16];
    __shared__ float   sh_w[16];

    for (int t = static_cast<int>(blockIdx.y); t < eff_T; t += static_cast<int>(gridDim.y)) {
        if (tid < K) {
            sh_slot[tid] = __ldg(tok_slot_map + static_cast<size_t>(t) * K + tid);
            sh_w[tid]    = __ldg(raw_w        + static_cast<size_t>(t) * K + tid);
        }
        __syncthreads();

        if (d8 < H) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            #pragma unroll 1
            for (int k = 0; k < K; ++k) {
                const int slot = sh_slot[k];
                const float w  = sh_w[k];
                if (slot < 0 || w == 0.0f) continue;
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                    Y_down + static_cast<size_t>(slot) * H + d8));
                const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
                const float2 f0 = __half22float2(h2[0]);
                const float2 f1 = __half22float2(h2[1]);
                const float2 f2 = __half22float2(h2[2]);
                const float2 f3 = __half22float2(h2[3]);
                a0 = fmaf(w, f0.x, a0); a1 = fmaf(w, f0.y, a1);
                a2 = fmaf(w, f1.x, a2); a3 = fmaf(w, f1.y, a3);
                a4 = fmaf(w, f2.x, a4); a5 = fmaf(w, f2.y, a5);
                a6 = fmaf(w, f3.x, a6); a7 = fmaf(w, f3.y, a7);
            }
            uint4 out_v;
            __half2* oh = reinterpret_cast<__half2*>(&out_v);
            oh[0] = __floats2half2_rn(a0, a1);
            oh[1] = __floats2half2_rn(a2, a3);
            oh[2] = __floats2half2_rn(a4, a5);
            oh[3] = __floats2half2_rn(a6, a7);
            *reinterpret_cast<uint4*>(Y_moe + static_cast<size_t>(t) * H + d8) = out_v;
        }
        __syncthreads();
    }
}

static __global__ __launch_bounds__(256)
void fn_shared_expert_gate_scale_kernel(
    const __half* __restrict__ X_in,
    const __half* __restrict__ W_gate,
    __half*       __restrict__ Y_sh,
    int T, int H
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh[8];

    const __half* xr = X_in + static_cast<size_t>(t) * H;
    float dot = 0.0f;
    if ((H & 7) == 0) {
        for (int d = tid * 8; d < H; d += 2048) {
            const uint4 xv = *reinterpret_cast<const uint4*>(xr + d);
            const uint4 wv = *reinterpret_cast<const uint4*>(W_gate + d);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
            const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 xf = __half22float2(x2[k]);
                const float2 wf = __half22float2(w2[k]);
                dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
            }
        }
    } else {
        for (int d = tid * 2; d < H; d += 512) {
            const float2 xv = __half22float2(*reinterpret_cast<const __half2*>(xr + d));
            const float2 wv = __half22float2(*reinterpret_cast<const __half2*>(W_gate + d));
            dot = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, dot));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
    if (lane == 0) sh[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sh[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh[0] = 1.0f / (1.0f + expf(-s));
    }
    __syncthreads();
    const float g = sh[0];

    __half* yr = Y_sh + static_cast<size_t>(t) * H;
    if ((H & 7) == 0) {
        for (int d = tid * 8; d < H; d += 2048) {
            uint4 yv = *reinterpret_cast<const uint4*>(yr + d);
            __half2* y2 = reinterpret_cast<__half2*>(&yv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 yf = __half22float2(y2[k]);
                y2[k] = __floats2half2_rn(yf.x * g, yf.y * g);
            }
            *reinterpret_cast<uint4*>(yr + d) = yv;
        }
    } else {
        for (int d = tid * 2; d < H; d += 512) {
            const float2 yv = __half22float2(*reinterpret_cast<const __half2*>(yr + d));
            *reinterpret_cast<__half2*>(yr + d) = __floats2half2_rn(yv.x * g, yv.y * g);
        }
    }
}

static __global__ __launch_bounds__(128)
void fn_extract_tree_idx_raw_k_kernel(
    const __half* __restrict__ qk_raw,
    float*        __restrict__ raw_out,
    int T
) {
    const int t = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (t < T && d < 128) {
        raw_out[static_cast<size_t>(t) * 128 + d] = __half2float(qk_raw[static_cast<size_t>(t) * 640 + 512 + d]);
    }
}

// ============================================================================
// Section 2: Zero-Spill Sampler, Mapped PLE Service, & WHILE / SPEC_WHILE
// ============================================================================
__device__ __forceinline__ float fn_philox4x32_10_gumbel(
    uint64_t seed, uint32_t abs_pos, uint32_t token_id
) {
    uint32_t c0 = token_id;
    uint32_t c1 = abs_pos;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0  = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1  = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const float u = (static_cast<float>(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

__device__ __forceinline__ uint32_t fn_f32_to_sortable(float v) {
    v += 0.0f; // canonicalize -0.0f -> +0.0f
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void fn_bitonic_sort_256_desc(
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
                    my_k = pk; my_v = pv; my_i = pi;
                }
            }
        }
    };

    warp_bitonic(2,  1);
    warp_bitonic(4,  2);
    warp_bitonic(8,  4);
    warp_bitonic(16, 8);
    warp_bitonic(32, 16);

    #pragma unroll
    for (int stage = 0; stage < 3; ++stage) {
        const int size = 64 << stage;
        const bool dir_desc = ((tid & size) == 0);
        sh_k[tid] = my_k; sh_v[tid] = my_v; sh_i[tid] = my_i;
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
        my_k = sh_k[tid]; my_v = sh_v[tid]; my_i = sh_i[tid];
        warp_bitonic(size, 16);
    }

    sh_k[tid] = my_k; sh_v[tid] = my_v; sh_i[tid] = my_i;
    __syncthreads();
}

__device__ __forceinline__ float fn_apply_pen(
    float val, int32_t cnt, float pres, float freq
) {
    if (cnt <= 0) return val;
    return val - pres - freq * static_cast<float>(cnt);
}

static __global__ __launch_bounds__(256)
void fn_argmax_stage1_kernel(
    const float*              __restrict__ logits,
    const int32_t*            __restrict__ token_counts,
    const SampleParamsDevice* __restrict__ sp,
    const int32_t*            __restrict__ d_use_pen,
    float*                    __restrict__ blk_val,
    int32_t*                  __restrict__ blk_idx,
    int T, int V, int n_blks_per_row
) {
    const int t = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.x);
    if (t >= T || b >= n_blks_per_row) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool use_pen = (d_use_pen != nullptr && *d_use_pen != 0 && token_counts != nullptr);
    const float pres = use_pen ? sp->presence_penalty : 0.0f;
    const float freq = use_pen ? sp->frequency_penalty : 0.0f;

    const float* row = logits + static_cast<size_t>(t) * V;
    float best_v = -1e38f;
    int32_t best_i = 0;

    const int stride = n_blks_per_row * 256;
    for (int i = b * 256 + tid; i < V; i += stride) {
        float v = row[i];
        if (use_pen) v = fn_apply_pen(v, token_counts[i], pres, freq);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (lane == 0) { sh_v[warp] = best_v; sh_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float vv = (lane < 8) ? sh_v[lane] : -1e38f;
        int32_t ii = (lane < 8) ? sh_i[lane] : 0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, vv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (lane == 0) {
            blk_val[static_cast<size_t>(t) * n_blks_per_row + b] = vv;
            blk_idx[static_cast<size_t>(t) * n_blks_per_row + b] = ii;
        }
    }
}

static __global__ __launch_bounds__(256)
void fn_argmax_stage2_kernel(
    const float*   __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    int32_t*       __restrict__ out_tok,
    volatile int32_t*           mapped_out_tok,
    int T, int n_blks_per_row
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float*   bv = blk_val + static_cast<size_t>(t) * n_blks_per_row;
    const int32_t* bi = blk_idx + static_cast<size_t>(t) * n_blks_per_row;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int k = tid; k < n_blks_per_row; k += 256) {
        const float v = bv[k];
        const int32_t i = bi[k];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (lane == 0) { sh_v[warp] = best_v; sh_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float vv = (lane < 8) ? sh_v[lane] : -1e38f;
        int32_t ii = (lane < 8) ? sh_i[lane] : 0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, vv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (lane == 0) {
            out_tok[t] = ii;
            if (mapped_out_tok != nullptr) {
                __threadfence_system();
                mapped_out_tok[t] = ii;
            }
        }
    }
}

static __global__ __launch_bounds__(256)
void fn_sample_topk_kernel(
    const float*              __restrict__ logits,
    const int32_t*            __restrict__ token_counts,
    const SampleParamsDevice* __restrict__ sp,
    const int32_t*            __restrict__ d_use_pen,
    const int32_t*            __restrict__ pos_ids,
    int32_t*                  __restrict__ out_tok,
    volatile int32_t*                      mapped_out_tok,
    int T, int V
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    auto emit_out = [&](int32_t tok) {
        out_tok[t] = tok;
        if (mapped_out_tok != nullptr) {
            __threadfence_system();
            mapped_out_tok[t] = tok;
        }
    };

    if (V <= 0) {
        if (tid == 0) emit_out(0);
        return;
    }

    const SampleParamsDevice p = *sp;
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int  K      = greedy ? 1 : min(max(p.top_k, 1), kMaxTopK);
    const int  eff_k  = min(K, V);

    const bool  use_pen = (!greedy) && (d_use_pen != nullptr && *d_use_pen != 0 && token_counts != nullptr);
    const float pres    = use_pen ? p.presence_penalty : 0.0f;
    const float freq    = use_pen ? p.frequency_penalty : 0.0f;
    const float rep     = use_pen ? p.repetition_penalty : 1.0f;
    const bool  has_rep = use_pen && (rep > 0.0f && rep != 1.0f);
    const bool  any_pen = use_pen && (has_rep || pres != 0.0f || freq != 0.0f);

    const float* row = logits + static_cast<size_t>(t) * V;

    auto eval_logit = [&](int32_t idx) -> float {
        float v = __ldg(row + idx);
        if (isnan(v)) return -3.402823466e+38f;
        if (any_pen) {
            const int32_t cnt = __ldg(token_counts + idx);
            if (cnt > 0) {
                if (has_rep) v = (v > 0.0f) ? (v / rep) : (v * rep);
                v -= (pres + freq * static_cast<float>(cnt));
            }
        }
        return (v < -3.402823466e+38f) ? -3.402823466e+38f : v;
    };

    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ float    sh_probs[kMaxTopK];
    __shared__ float    sh_gumbel_sc[kMaxTopK];
    __shared__ int32_t  sh_cand_cnt;

    // Pass 1: per-thread max across vocab (canonical tie-break: sortable key DESC, tok_id ASC)
    float    bv = -3.402823466e+38f;
    uint32_t bk = 0u;
    int32_t  bi = 0x7fffffff;
    for (int i = tid; i < V; i += 256) {
        const float    v = eval_logit(i);
        const uint32_t k = fn_f32_to_sortable(v);
        if (bi == 0x7fffffff || k > bk || (k == bk && i < bi)) {
            bv = v;
            bk = k;
            bi = i;
        }
    }

    if (K == 1) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint32_t ok = __shfl_down_sync(0xffffffffu, bk, o);
            const float    ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t  oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (oi != 0x7fffffff && (bi == 0x7fffffff || ok > bk || (ok == bk && oi < bi))) {
                bk = ok; bv = ov; bi = oi;
            }
        }
        if (lane == 0) { sh_cand_k[warp] = bk; sh_cand_v[warp] = bv; sh_cand_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            uint32_t wk = (lane < 8) ? sh_cand_k[lane] : 0u;
            int32_t  wi = (lane < 8) ? sh_cand_i[lane] : 0x7fffffff;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const uint32_t ok = __shfl_down_sync(0xffffffffu, wk, o);
                const int32_t  oi = __shfl_down_sync(0xffffffffu, wi, o);
                if (oi != 0x7fffffff && (wi == 0x7fffffff || ok > wk || (ok == wk && oi < wi))) {
                    wk = ok; wi = oi;
                }
            }
            if (lane == 0) emit_out((wi >= 0 && wi < V) ? wi : 0);
        }
        return;
    }

    // Sort 256 per-thread maxima descending to establish exact lower-bound threshold (tk, ti)
    sh_cand_k[tid] = (bi != 0x7fffffff) ? bk : 0u;
    sh_cand_v[tid] = bv;
    sh_cand_i[tid] = bi;
    __syncthreads();
    fn_bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

    if (V > 256) {
        uint32_t tk = sh_cand_k[eff_k - 1];
        int32_t  ti = sh_cand_i[eff_k - 1];
        if (tid == 0) sh_cand_cnt = 0;
        __syncthreads();

        // Streaming exact Top-K refinement (chunk 192 + retained <= 64 -> always <= 256, 0 overflow!)
        for (int b0 = 0; b0 < V; b0 += 192) {
            if (tid < 192) {
                const int32_t idx = b0 + tid;
                if (idx < V) {
                    const float    v = eval_logit(idx);
                    const uint32_t k = fn_f32_to_sortable(v);
                    if ((k > tk) || (k == tk && idx <= ti)) {
                        const int pos = atomicAdd(&sh_cand_cnt, 1);
                        sh_cand_k[pos] = k; sh_cand_v[pos] = v; sh_cand_i[pos] = idx;
                    }
                }
            }
            __syncthreads();
            const int cur = sh_cand_cnt;
            if (cur > 64 || (b0 + 192 >= V && cur > 0)) {
                if (tid >= cur) {
                    sh_cand_k[tid] = 0u;
                    sh_cand_v[tid] = -3.402823466e+38f;
                    sh_cand_i[tid] = 0x7fffffff;
                }
                __syncthreads();
                fn_bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);
                if (cur >= eff_k) {
                    tk = sh_cand_k[eff_k - 1];
                    ti = sh_cand_i[eff_k - 1];
                }
                if (tid == 0) sh_cand_cnt = min(cur, eff_k);
                __syncthreads();
            }
        }
    }

    // Parallel softmax weights + Philox4x32-10 Gumbel-max scores (exact parity with fn_batch_sample_stage2)
    if (tid < K) {
        const int32_t tok_id = sh_cand_i[tid];
        if (tok_id >= 0 && tok_id < V) {
            const float inv_t  = 1.0f / fmaxf(p.temperature, 1e-5f);
            const float scaled = (sh_cand_v[tid] - sh_cand_v[0]) * inv_t;
            sh_probs[tid] = expf(scaled);
            const uint32_t abs_pos = (pos_ids != nullptr)
                ? static_cast<uint32_t>(__ldg(pos_ids + t))
                : static_cast<uint32_t>(t);
            sh_gumbel_sc[tid] = scaled + fn_philox4x32_10_gumbel(p.seed, abs_pos, static_cast<uint32_t>(tok_id));
        } else {
            sh_probs[tid]     = 0.0f;
            sh_gumbel_sc[tid] = -3.402823466e+38f;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int n_valid = 0;
        while (n_valid < K && sh_cand_i[n_valid] >= 0 && sh_cand_i[n_valid] < V) {
            ++n_valid;
        }
        if (n_valid <= 0) {
            emit_out(0);
        } else if (n_valid == 1) {
            emit_out(sh_cand_i[0]);
        } else {
            float sum_p = 0.0f;
            for (int k = 0; k < n_valid; ++k) sum_p += sh_probs[k];

            int keep = n_valid;
            if (p.min_p > 0.0f) {
                const float min_thresh = p.min_p * sh_probs[0];
                int mk = 1;
                for (int k = 1; k < keep; ++k) {
                    if (sh_probs[k] >= min_thresh) mk = k + 1;
                    else break;
                }
                keep = mk;
            }
            if (p.top_p > 0.0f && p.top_p < 1.0f) {
                const float p_thresh = p.top_p * sum_p;
                float cum = 0.0f;
                int pk = 1;
                for (int k = 0; k < keep; ++k) {
                    if (k > 0 && cum >= p_thresh) break;
                    cum += sh_probs[k];
                    pk = k + 1;
                }
                keep = pk;
            }

            float   best_sc  = -3.402823466e+38f;
            int32_t best_tok = sh_cand_i[0];
            for (int k = 0; k < keep; ++k) {
                const float sc = sh_gumbel_sc[k];
                if (sc > best_sc || (sc == best_sc && sh_cand_i[k] < best_tok)) {
                    best_sc  = sc;
                    best_tok = sh_cand_i[k];
                }
            }
            emit_out(best_tok);
        }
    }
}

static __global__ __launch_bounds__(32)
void fn_record_tokens_kernel(
    const int32_t* __restrict__ toks,
    int32_t*       __restrict__ counts,
    int T, int V
) {
    if (threadIdx.x == 0) {
        for (int i = 0; i < T; ++i) {
            const int32_t id = toks[i];
            if (id >= 0 && id < V) counts[id] += 1;
        }
    }
}

static __global__ __launch_bounds__(32)
void fn_set_verify_pos_kernel(
    const int32_t* __restrict__ d_anchor_pos,
    int32_t*       __restrict__ d_pos_ids,
    int B
) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < B) d_pos_ids[i] = *d_anchor_pos + i;
}

static __device__ __forceinline__ void fn_st_release_sys_u32(volatile uint32_t* addr, uint32_t val) {
    uint32_t* raw = const_cast<uint32_t*>(addr);
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(raw), "r"(val) : "memory");
}

template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(32)
void fn_ple_req_publish_kernel(
    const int32_t*      __restrict__ d_toks,
    const int32_t*      __restrict__ d_parent_idx,
    PleHistDevice*      __restrict__ d_ple_hist,
    PleServiceMappedIO* __restrict__ d_ple_io,
    int T,
    const int32_t*      d_active_T = nullptr
) {
    const int tid = static_cast<int>(threadIdx.x);
    int eff_T = T;
    if constexpr (HAS_ACTIVE_T) {
        if (d_active_T != nullptr) {
            int32_t raw_t = T;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(raw_t) : "l"(d_active_T));
            eff_T = raw_t;
            if (eff_T < 1) eff_T = 1;
            if (eff_T > T) eff_T = T;
        }
    }
    for (int i = tid; i < eff_T && i < kMaxSpecCap; i += static_cast<int>(blockDim.x)) {
        d_ple_io->tok_ids[i] = d_toks[i];
        if (i < kPleTreeMaxT) {
            d_ple_io->parent_idx[i] = (d_parent_idx != nullptr) ? d_parent_idx[i] : -1;
        }
    }
    __syncwarp();
    if (tid == 0) {
        const uint32_t next_seq = d_ple_hist->req_seq + 1u;
        d_ple_hist->req_seq   = next_seq;
        d_ple_io->req_T       = eff_T;
        d_ple_io->req_is_tree = (d_parent_idx != nullptr) ? 1 : 0;
        d_ple_io->hist_prev1  = d_ple_hist->prev1;
        d_ple_io->hist_prev2  = d_ple_hist->prev2;
        __threadfence_system();
        fn_st_release_sys_u32(&d_ple_io->req_seq, next_seq);
    }
}

template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256)
void fn_ple_wait_copy_kernel(
    const PleHistDevice*      __restrict__ d_ple_hist,
    const PleServiceMappedIO* __restrict__ d_ple_io,
    uint16_t*                 __restrict__ d_ple_raw_u16,
    int T,
    const uint32_t*           __restrict__ d_direct_seq = nullptr,
    const int32_t*            d_active_T = nullptr
) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const uint32_t want = (d_direct_seq != nullptr) ? *d_direct_seq : d_ple_hist->req_seq;
        uint32_t cur = 0u;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(cur)
                         : "l"(const_cast<uint32_t*>(reinterpret_cast<const volatile uint32_t*>(&d_ple_io->ack_seq)))
                         : "memory");
        } while (cur < want);
    }
    __syncthreads();
    int eff_T = T;
    if constexpr (HAS_ACTIVE_T) {
        if (d_active_T != nullptr) {
            int32_t raw_t = T;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(raw_t) : "l"(d_active_T));
            eff_T = raw_t;
            if (eff_T < 1) eff_T = 1;
            if (eff_T > T) eff_T = T;
        }
    }
    const int n_u16 = eff_T * 16 * 31;
    const uint16_t* src = const_cast<const uint16_t*>(reinterpret_cast<const volatile uint16_t*>(d_ple_io->raw_u16));
    for (int i = tid; i < n_u16; i += 256) {
        d_ple_raw_u16[i] = src[i];
    }
}

// Wave F3-0 (Iter 2 Salvage): System-coherent fast PLE wait + coalesced `uint4` (16B) PCIe copy!
//   - Loads `want` via coherent `ld.global.u32` BEFORE polling (eliminates `LDG.E.CONSTANT` stale RO-cache
//     hazard across `WHILE` / `SPEC_WHILE` CUDA Graph iterations!).
//   - Polls isolated `ack_seq` cache line with `ld.acquire.sys.global.u32` + 128 ns `__nanosleep` backoff.
//   - Copies `T * 992 B = T * 62` exact `uint4`s via `ld.relaxed.sys.global.v4.u32` (`LDG.E.128.STRONG.SYS`),
//     architecturally bypassing L1/L2 so multi-lane host NVMe writes to mapped PCIe memory are 100% coherent!
template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256)
void fn_ple_wait_copy_fast_kernel(
    const PleHistDevice*      d_ple_hist,
    const PleServiceMappedIO* d_ple_io,
    uint16_t*                 __restrict__ d_ple_raw_u16,
    int T,
    const uint32_t*           d_direct_seq = nullptr,
    const int32_t*            d_active_T = nullptr
) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const uint32_t* want_addr = (d_direct_seq != nullptr) ? d_direct_seq : &d_ple_hist->req_seq;
        uint32_t want = 0u;
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(want) : "l"(want_addr) : "memory");
        uint32_t* ack_addr = const_cast<uint32_t*>(reinterpret_cast<const volatile uint32_t*>(&d_ple_io->ack_seq));
        uint32_t cur = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(ack_addr) : "memory");
        while (cur < want) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(128u);
#endif
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(ack_addr) : "memory");
        }
    }
    __syncthreads();
    int eff_T = T;
    if constexpr (HAS_ACTIVE_T) {
        if (d_active_T != nullptr) {
            int32_t raw_t = T;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(raw_t) : "l"(d_active_T));
            eff_T = raw_t;
            if (eff_T < 1) eff_T = 1;
            if (eff_T > T) eff_T = T;
        }
    }
    // 16 heads * 31 uint16 = 496 uint16 = 992 bytes = 62 exact uint4 per token!
    const int n_u4 = eff_T * 62;
    const uint4* src4 = reinterpret_cast<const uint4*>(
        const_cast<const uint16_t*>(reinterpret_cast<const volatile uint16_t*>(d_ple_io->raw_u16)));
    uint4* dst4 = reinterpret_cast<uint4*>(d_ple_raw_u16);
    for (int i = tid; i < n_u4; i += 256) {
        uint4 v;
        asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(src4 + i)
                     : "memory");
        dst4[i] = v;
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
static __global__ __launch_bounds__(32)
void fn_set_idx_cond_handles_kernel(
    const int32_t*     __restrict__ d_pos_ids,
    int T,
    int idx_budget,
    IdxCondHandleArray handles,
    int stride_s,
    const int32_t*     __restrict__ d_step_idx
) {
    if (threadIdx.x == 0) {
        int max_p = d_pos_ids[0];
        for (int i = 1; i < T; ++i) {
            const int p = d_pos_ids[i];
            if (p > max_p) max_p = p;
        }
        const bool stride_skip = (stride_s > 1 && d_step_idx != nullptr && ((*d_step_idx % stride_s) != 0));
        const unsigned int need_sparse = (!stride_skip && ((max_p + 1) > (idx_budget + 3))) ? 1u : 0u;
        for (int q = 0; q < handles.count; ++q) {
            cudaGraphSetConditional(handles.h[q], need_sparse);
        }
    }
}

static __global__ __launch_bounds__(32)
void fn_while_init_kernel(
    WhileControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice* __restrict__ d_sp,
    int32_t*            __restrict__ d_tok_in,
    int32_t*            __restrict__ d_pos_ids,
    int32_t*            __restrict__ d_token_counts,
    PleHistDevice*      __restrict__ d_ple_hist,
    PleServiceMappedIO* __restrict__ d_ple_io_early,
    SampleParamsDevice               sp_val,
    WhileControlDevice               ctrl_val,
    int32_t                          init_tok,
    int32_t                          init_pos,
    int32_t                          hist_prev1,
    int32_t                          hist_prev2,
    uint32_t                         init_req_seq
) {
    if (threadIdx.x == 0) {
        *d_ctrl             = ctrl_val;
        *d_sp               = sp_val;
        d_tok_in[0]         = init_tok;
        d_pos_ids[0]        = init_pos;
        d_ple_hist->prev1   = hist_prev1;
        d_ple_hist->prev2   = hist_prev2;
        d_ple_hist->req_seq = init_req_seq;
        if (ctrl_val.use_pen != 0 && init_tok >= 0 && init_tok < ctrl_val.vocab_size) {
            d_token_counts[init_tok] += 1;
        }
        // Wave F3-0: Early PLE publish for step 0 BEFORE WHILE loop starts!
        if (d_ple_io_early != nullptr) {
            const uint32_t next_seq       = init_req_seq + 1u;
            d_ple_hist->req_seq           = next_seq;
            d_ple_io_early->tok_ids[0]    = init_tok;
            d_ple_io_early->parent_idx[0] = -1;
            d_ple_io_early->req_T         = 1;
            d_ple_io_early->req_is_tree   = 0;
            d_ple_io_early->hist_prev1    = hist_prev1;
            d_ple_io_early->hist_prev2    = hist_prev2;
            __threadfence_system();
            fn_st_release_sys_u32(&d_ple_io_early->req_seq, next_seq);
        }
    }
}

static __global__ __launch_bounds__(32)
void fn_while_epilogue_kernel(
    const int32_t*      __restrict__ d_out_tok,
    int32_t*            __restrict__ d_tok_in,
    int32_t*            __restrict__ d_pos_ids,
    int32_t*            __restrict__ d_token_counts,
    PleHistDevice*      __restrict__ d_ple_hist,
    PleServiceMappedIO* __restrict__ d_ple_io_early,
    WhileControlDevice* __restrict__ d_ctrl,
    volatile int32_t*                mapped_ring,
    const volatile int32_t*          host_cancel,
    cudaGraphConditionalHandle       while_handle
) {
    if (threadIdx.x == 0) {
        const int32_t fed_tok = d_tok_in[0];
        const int32_t tok = d_out_tok[0];
        const uint32_t step = d_ctrl->steps_executed;

        d_ple_hist->prev2 = d_ple_hist->prev1;
        d_ple_hist->prev1 = fed_tok;

        d_ctrl->steps_executed = step + 1u;
        d_tok_in[0]  = tok;
        d_pos_ids[0] = d_pos_ids[0] + 1;
        if (d_ctrl->use_pen != 0 && tok >= 0 && tok < d_ctrl->vocab_size) {
            d_token_counts[tok] += 1;
        }

        bool stop = (step + 1u >= d_ctrl->max_steps);
        if (!stop) {
            for (int e = 0; e < d_ctrl->num_eos; ++e) {
                if (tok == d_ctrl->eos_ids[e]) { stop = true; break; }
            }
        }
        if (!stop) {
            int32_t cancel = 0;
            asm volatile("ld.acquire.sys.global.s32 %0, [%1];"
                         : "=r"(cancel) : "l"(const_cast<int32_t*>(host_cancel)) : "memory");
            if (cancel != 0) stop = true;
        }

        // Wave F3-0: Publish NEXT step's PLE request BEFORE `mapped_ring[step] = tok` so host services
        // NVMe fetch ahead of tokenizer/HTTP and overlapped with WHILE back-edge + embed + Layer 0!
        if (!stop && d_ple_io_early != nullptr) {
            const uint32_t next_seq       = d_ple_hist->req_seq + 1u;
            d_ple_hist->req_seq           = next_seq;
            d_ple_io_early->tok_ids[0]    = tok;
            d_ple_io_early->parent_idx[0] = -1;
            d_ple_io_early->req_T         = 1;
            d_ple_io_early->req_is_tree   = 0;
            d_ple_io_early->hist_prev1    = d_ple_hist->prev1;
            d_ple_io_early->hist_prev2    = d_ple_hist->prev2;
            __threadfence_system();
            fn_st_release_sys_u32(&d_ple_io_early->req_seq, next_seq);
        }

        __threadfence_system();
        mapped_ring[step] = tok;
        __threadfence_system();

        cudaGraphSetConditional(while_handle, stop ? 0u : 1u);
    }
}

static __global__ __launch_bounds__(32)
void fn_spec_while_init_kernel(
    SpecWhileControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice*     __restrict__ d_sp,
    int32_t*                __restrict__ d_anchor_tok,
    int32_t*                __restrict__ d_anchor_pos,
    int32_t*                __restrict__ d_use_pen,
    float*                  __restrict__ d_draft_temp,
    uint64_t*               __restrict__ d_draft_seed,
    float*                  __restrict__ d_tree_tau,
    PleHistDevice*          __restrict__ d_ple_hist,
    PleServiceMappedIO*     __restrict__ d_ple_io_split_root,
    SampleParamsDevice                   sp_val,
    SpecWhileControlDevice               ctrl_val,
    float                                draft_temp,
    uint64_t                             draft_seed,
    float                                tree_tau,
    int32_t                              hist_prev1,
    int32_t                              hist_prev2,
    uint32_t                             init_req_seq,
    uint32_t                             init_root_req_seq
) {
    if (threadIdx.x == 0) {
        *d_ctrl                  = ctrl_val;
        *d_sp                    = sp_val;
        *d_anchor_tok            = ctrl_val.next_anchor_tok;
        *d_anchor_pos            = ctrl_val.next_anchor_pos;
        *d_use_pen               = ctrl_val.use_pen;
        *d_draft_temp            = draft_temp;
        *d_draft_seed            = draft_seed;
        *d_tree_tau              = tree_tau;
        d_ple_hist->prev1        = hist_prev1;
        d_ple_hist->prev2        = hist_prev2;
        d_ple_hist->req_seq      = init_req_seq;
        d_ple_hist->root_req_seq = init_root_req_seq;
        if (d_ple_io_split_root != nullptr) {
            const uint32_t next_rseq = init_root_req_seq + 1u;
            d_ple_hist->root_req_seq = next_rseq;
            d_ple_io_split_root->root_tok        = ctrl_val.next_anchor_tok;
            d_ple_io_split_root->root_hist_prev1 = hist_prev1;
            d_ple_io_split_root->root_hist_prev2 = hist_prev2;
            __threadfence_system();
            fn_st_release_sys_u32(&d_ple_io_split_root->root_req_seq, next_rseq);
        }
    }
}

static __global__ __launch_bounds__(32)
void fn_linear_spec_while_epilogue_kernel(
    const int32_t*          __restrict__ d_draft_tok,
    const int32_t*          __restrict__ d_out_tok,
    int32_t*                __restrict__ d_anchor_tok,
    int32_t*                __restrict__ d_anchor_pos,
    PleHistDevice*          __restrict__ d_ple_hist,
    PleServiceMappedIO*     __restrict__ d_ple_io_split_root,
    SpecWhileControlDevice* __restrict__ d_ctrl,
    SpecWhileMappedIO*      __restrict__ d_io,
    cudaGraphConditionalHandle           while_handle,
    bool                                 is_while
) {
    if (threadIdx.x != 0) return;
    const int B = d_ctrl->B;
    const int rem_emit = max(1, d_ctrl->max_emit_tokens - d_ctrl->emitted_tokens);
    const int max_take = min(B, rem_emit);
    const int pre_pos  = *d_anchor_pos;

    int accepted = 0;
    bool hit_eos = false;
    for (int k = 0; k < max_take; ++k) {
        const int32_t pt = d_out_tok[k];
        bool is_e = false;
        for (int e = 0; e < d_ctrl->num_eos; ++e) {
            if (pt == d_ctrl->eos_ids[e]) { is_e = true; break; }
        }
        if (is_e) { hit_eos = true; break; }
        if (k + 1 < max_take && pt == d_draft_tok[k + 1]) {
            accepted += 1;
        } else {
            break;
        }
    }
    const int n_commit = accepted + 1;
    const int32_t next_anchor = d_out_tok[accepted];
    const int next_pos = pre_pos + n_commit;

    for (int k = 0; k < n_commit; ++k) {
        d_ple_hist->prev2 = d_ple_hist->prev1;
        d_ple_hist->prev1 = d_draft_tok[k];
    }

    d_ctrl->last_accepted   = accepted;
    d_ctrl->last_n_commit   = n_commit;
    d_ctrl->emitted_tokens += n_commit;
    d_ctrl->next_anchor_tok = next_anchor;
    d_ctrl->next_anchor_pos = next_pos;
    *d_anchor_tok           = next_anchor;
    *d_anchor_pos           = next_pos;

    const uint32_t rnd = d_ctrl->rounds_executed;
    d_ctrl->rounds_executed = rnd + 1u;

    if (rnd < kSpecWhileMaxRnd) {
        SpecWhileRoundRecord& rec = d_io->rounds[rnd];
        rec.accepted_draft = accepted;
        for (int k = 0; k < n_commit; ++k) {
            rec.draft_tok[k] = d_draft_tok[k];
            rec.pred_tok[k]  = d_out_tok[k];
        }
        d_io->rounds_executed = rnd + 1u;
        d_io->next_anchor_tok = next_anchor;
        d_io->next_anchor_pos = next_pos;
        __threadfence_system();
        rec.n_commit_ready    = n_commit;
    }

    if (is_while) {
        bool stop = hit_eos ||
                    (rnd + 1u >= d_ctrl->max_rounds) ||
                    (d_ctrl->emitted_tokens >= d_ctrl->max_emit_tokens) ||
                    (next_pos + B + 2 > d_ctrl->max_ctx);
        if (!stop) {
            int32_t cancel = 0;
            asm volatile("ld.acquire.sys.global.s32 %0, [%1];"
                         : "=r"(cancel)
                         : "l"(const_cast<int32_t*>(reinterpret_cast<volatile int32_t*>(&d_io->host_cancel)))
                         : "memory");
            if (cancel != 0) stop = true;
        }
        if (!stop && d_ple_io_split_root != nullptr) {
            const uint32_t next_rseq = d_ple_hist->root_req_seq + 1u;
            d_ple_hist->root_req_seq = next_rseq;
            d_ple_io_split_root->root_tok        = next_anchor;
            d_ple_io_split_root->root_hist_prev1 = d_ple_hist->prev1;
            d_ple_io_split_root->root_hist_prev2 = d_ple_hist->prev2;
            __threadfence_system();
            fn_st_release_sys_u32(&d_ple_io_split_root->root_req_seq, next_rseq);
        }
        cudaGraphSetConditional(while_handle, stop ? 0u : 1u);
    }
}
#endif

} // namespace

// ============================================================================
// Workspace Size Helpers
// ============================================================================
size_t hc_workspace_bytes(int max_T, int H, int R) noexcept {
    return kernels::flash_next::hc_workspace_bytes(max_T, H, R);
}

size_t ple_workspace_bytes(int max_T, int H) noexcept {
    return kernels::flash_next::ple_workspace_bytes(max_T, H);
}

size_t gdn_tree_fork_stack_bytes(int B_max, int Hv, int D) noexcept {
    return kernels::flash_next::gdn_tree_fork_stack_bytes(B_max, Hv, D);
}

size_t gdn_t1_workspace_bytes(int Hk, int Hv, int D) noexcept {
    return kernels::flash_next::gdn_t1_workspace_bytes(Hk, Hv, D);
}

size_t qsa_tree_decode_workspace_bytes(int max_T, int Hq, int S_splits, int D) noexcept {
    return kernels::flash_next::qsa_tree_decode_workspace_bytes(max_T, Hq, S_splits, D);
}

size_t gdn_tc_prefill_workspace_bytes(int T, int Hv) noexcept {
    return kernels::gdn_tc_prefill_workspace_bytes(T, Hv);
}

size_t nemochonk_router_workspace_bytes(int T, int E) noexcept {
    return kernels::nemochonk::nemochonk_router_workspace_bytes(T, E);
}

// ============================================================================
// Embedding & HC Launchers
// ============================================================================
cudaError_t embed_exl3_k4_bf16(
    const int32_t* tok_ids, const uint16_t* trellis, const __half* signs,
    __nv_bfloat16* out, int T, int V, int H, bool expand_hc4, cudaStream_t stream
) {
    return kernels::flash_next::flash_next_embed_exl3_k4<__nv_bfloat16>(
        tok_ids, trellis, signs, out, T, V, H, expand_hc4, stream);
}

cudaError_t hc_read_fast(
    const __nv_bfloat16* X_hc4, const float* gamma,
    HcWeightViewPod w_down, HcWeightViewPod w_up, HcWeightViewPod w_inj,
    __half* h_out, float* post_out, void* ws, int T, float eps, cudaStream_t stream
) {
    return kernels::flash_next::flash_next_hc_read<__nv_bfloat16, __half, float, false>(
        X_hc4, gamma, to_hc_view(w_down), to_hc_view(w_up), to_hc_view(w_inj),
        h_out, post_out, ws, T, eps, stream);
}

cudaError_t hc_read_fast_active(
    const __nv_bfloat16* X_hc4, const float* gamma,
    HcWeightViewPod w_down, HcWeightViewPod w_up, HcWeightViewPod w_inj,
    __half* h_out, float* post_out, void* ws, int T, float eps, cudaStream_t stream,
    const int32_t* d_active_T
) {
    return kernels::flash_next::flash_next_hc_read<__nv_bfloat16, __half, float, false>(
        X_hc4, gamma, to_hc_view(w_down), to_hc_view(w_up), to_hc_view(w_inj),
        h_out, post_out, ws, T, eps, stream, -1, d_active_T);
}

void hc_read_generic(
    const __nv_bfloat16* X_hc4, const float* gamma,
    HcWeightViewPod w_down, HcWeightViewPod w_up, HcWeightViewPod w_inj,
    __half* h_out, float* post_out, void* ws, int T, int H, int R, float eps, cudaStream_t stream
) {
    const int C = 4 * H;
    float* x_norm = reinterpret_cast<float*>(ws);
    float* z_buf  = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(ws) + fn_align256(static_cast<size_t>(T) * C * sizeof(float)));
    fn_hc_generic_rmsnorm_kernel<__nv_bfloat16><<<dim3(T, 4), 256, 0, stream>>>(
        X_hc4, gamma, x_norm, T, H, eps);
    const int n_rows = R + ((post_out != nullptr && w_inj.valid()) ? 4 : 0);
    fn_hc_generic_down_inj_kernel<<<dim3(n_rows, T), 256, 0, stream>>>(
        x_norm, to_hc_view(w_down), to_hc_view(w_inj), z_buf, post_out, T, C, R);
    fn_hc_generic_up_mix_kernel<__half><<<dim3((H + 255) / 256, T), 256, 0, stream>>>(
        z_buf, to_hc_view(w_up), x_norm, h_out, T, H, R);
}

cudaError_t hc_write_fast(
    __nv_bfloat16* X_hc4, const __half* y_out, const float* post_w, int T,
    const __half* y_add, __nv_bfloat16* tap_out, int tap_slot, int tap_n_taps, cudaStream_t stream,
    const __half* y_add_gate_x, const __half* y_add_gate_w
) {
    return kernels::flash_next::flash_next_hc_write<__nv_bfloat16, __half, __half>(
        X_hc4, y_out, post_w, T, y_add, tap_out, tap_slot, tap_n_taps, stream,
        y_add_gate_x, y_add_gate_w);
}

cudaError_t hc_write_fast_active(
    __nv_bfloat16* X_hc4, const __half* y_out, const float* post_w, int T,
    const __half* y_add, __nv_bfloat16* tap_out, int tap_slot, int tap_n_taps, cudaStream_t stream,
    const __half* y_add_gate_x, const __half* y_add_gate_w, const int32_t* d_active_T
) {
    return kernels::flash_next::flash_next_hc_write<__nv_bfloat16, __half, __half>(
        X_hc4, y_out, post_w, T, y_add, tap_out, tap_slot, tap_n_taps, stream,
        y_add_gate_x, y_add_gate_w, d_active_T);
}

void hc_write_generic(
    __nv_bfloat16* X_hc4, const __half* y_out, const __half* y_add, const float* post_w,
    __nv_bfloat16* tap_out, int tap_slot, int tap_n_taps, int T, int H, cudaStream_t stream
) {
    fn_hc_generic_write_kernel<__nv_bfloat16, __half><<<dim3((H + 255) / 256, T), 256, 0, stream>>>(
        X_hc4, y_out, y_add, post_w, tap_out, tap_slot, tap_n_taps, T, H);
}

cudaError_t hc_write_and_read_fast(
    __nv_bfloat16* X_hc4, const __half* y_out, const float* post_w,
    const float* next_gamma, HcWeightViewPod next_w_down, HcWeightViewPod next_w_up, HcWeightViewPod next_w_inj,
    __half* next_h_out, float* next_post_out, void* ws, int T,
    const __half* y_add, __nv_bfloat16* tap_out, int tap_slot, int tap_n_taps,
    float eps, cudaStream_t stream,
    const __half* y_add_gate_x, const __half* y_add_gate_w
) {
    return kernels::flash_next::flash_next_hc_write_and_read<__nv_bfloat16, __half, float, false, __half, __half>(
        X_hc4, y_out, post_w, next_gamma,
        to_hc_view(next_w_down), to_hc_view(next_w_up), to_hc_view(next_w_inj),
        next_h_out, next_post_out, ws, T, y_add, tap_out, tap_slot, tap_n_taps, eps, stream,
        -1, y_add_gate_x, y_add_gate_w);
}

cudaError_t hc_write_and_read_fast_active(
    __nv_bfloat16* X_hc4, const __half* y_out, const float* post_w,
    const float* next_gamma, HcWeightViewPod next_w_down, HcWeightViewPod next_w_up, HcWeightViewPod next_w_inj,
    __half* next_h_out, float* next_post_out, void* ws, int T,
    const __half* y_add, __nv_bfloat16* tap_out, int tap_slot, int tap_n_taps,
    float eps, cudaStream_t stream,
    const __half* y_add_gate_x, const __half* y_add_gate_w, const int32_t* d_active_T
) {
    return kernels::flash_next::flash_next_hc_write_and_read<__nv_bfloat16, __half, float, false, __half, __half>(
        X_hc4, y_out, post_w, next_gamma,
        to_hc_view(next_w_down), to_hc_view(next_w_up), to_hc_view(next_w_inj),
        next_h_out, next_post_out, ws, T, y_add, tap_out, tap_slot, tap_n_taps, eps, stream,
        -1, y_add_gate_x, y_add_gate_w, d_active_T);
}

cudaError_t hc_final_collapse_fast(
    const __nv_bfloat16* x_src, const float* gamma, HcWeightViewPod w_down, HcWeightViewPod w_up,
    __half* lm_in_out, void* ws, int T_lm, float eps, cudaStream_t stream
) {
    return kernels::flash_next::flash_next_hc_final_collapse<__nv_bfloat16, __half, float, false>(
        x_src, gamma, to_hc_view(w_down), to_hc_view(w_up), lm_in_out, ws, T_lm, eps, stream);
}

cudaError_t hc_final_collapse_fast_active(
    const __nv_bfloat16* x_src, const float* gamma, HcWeightViewPod w_down, HcWeightViewPod w_up,
    __half* lm_in_out, void* ws, int T_lm, float eps, cudaStream_t stream,
    const int32_t* d_active_T
) {
    return kernels::flash_next::flash_next_hc_final_collapse<__nv_bfloat16, __half, float, false>(
        x_src, gamma, to_hc_view(w_down), to_hc_view(w_up), lm_in_out, ws, T_lm, eps, stream, -1, d_active_T);
}

void hc_final_collapse_generic(
    const __nv_bfloat16* x_src, const float* gamma, HcWeightViewPod w_down, HcWeightViewPod w_up,
    __half* lm_in_out, void* ws, int T_lm, int H, int R, float eps, cudaStream_t stream
) {
    const int C = 4 * H;
    float* x_norm = reinterpret_cast<float*>(ws);
    float* z_buf  = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(ws) + fn_align256(static_cast<size_t>(T_lm) * C * sizeof(float)));
    fn_hc_generic_rmsnorm_kernel<__nv_bfloat16><<<dim3(T_lm, 4), 256, 0, stream>>>(
        x_src, gamma, x_norm, T_lm, H, eps);
    fn_hc_generic_down_inj_kernel<<<dim3(R, T_lm), 256, 0, stream>>>(
        x_norm, to_hc_view(w_down), HcWeightView{}, z_buf, nullptr, T_lm, C, R);
    fn_hc_generic_up_mix_kernel<__half><<<dim3((H + 255) / 256, T_lm), 256, 0, stream>>>(
        z_buf, to_hc_view(w_up), x_norm, lm_in_out, T_lm, H, R);
}

// ============================================================================
// PLE Launchers
// ============================================================================
cudaError_t ple_ng3_decode_conv_fast(
    const uint16_t* raw_u16, const __half* head_bias, const __half* key_proj, const __half* value_proj,
    const float* norm_key, const float* norm_query, const float* norm_conv, const __half* conv_w,
    __half* conv_state, __nv_bfloat16* X_hc4, void* ws, int T, float eps,
    bool write_state, __half* conv_snap, const int32_t* parent_idx, cudaStream_t stream,
    __half* normed_out_override
) {
    return kernels::flash_next::flash_next_ple_ng3_decode_conv<__nv_bfloat16, float, false>(
        raw_u16, head_bias, key_proj, value_proj, norm_key, norm_query, norm_conv, conv_w,
        conv_state, X_hc4, ws, T, eps, write_state, conv_snap, parent_idx, nullptr, stream,
        normed_out_override);
}

cudaError_t ple_ng3_generic(
    const uint16_t* raw_u16, const __half* head_bias, const __half* key_proj, const __half* value_proj,
    const float* norm_key, const float* norm_query, const float* norm_conv, const __half* conv_w,
    __half* conv_state, __nv_bfloat16* X_hc4, void* ws_void, int T, int H, float eps,
    bool write_state, __half* conv_snap, const int32_t* parent_idx, cudaStream_t stream,
    __half* normed_out_override
) {
    uint8_t* ws = reinterpret_cast<uint8_t*>(ws_void);
    const size_t emb_b  = fn_align256(static_cast<size_t>(T) * 2560 * sizeof(__half));
    const size_t key_b  = fn_align256(static_cast<size_t>(T) * 4 * H * sizeof(__half));
    const size_t val_b  = fn_align256(static_cast<size_t>(T) * H * sizeof(__half));
    const size_t gate_b = fn_align256(static_cast<size_t>(T) * 4 * H * sizeof(float));
    __half* emb_buf    = reinterpret_cast<__half*>(ws);
    __half* key_buf    = reinterpret_cast<__half*>(ws + emb_b);
    __half* val_buf    = reinterpret_cast<__half*>(ws + emb_b + key_b);
    float*  gated_buf  = reinterpret_cast<float*>(ws + emb_b + key_b + val_b);
    __half* normed_buf = (normed_out_override != nullptr)
        ? normed_out_override
        : reinterpret_cast<__half*>(ws + emb_b + key_b + val_b + gate_b);

    cudaError_t err = kernels::flash_next::flash_next_ple_ng3_dequant<__half>(
        raw_u16, head_bias, emb_buf, T, nullptr, stream);
    if (err != cudaSuccess) return err;
    err = kernels::flash_next::flash_next_ple_fp16_proj(emb_buf, key_proj, key_buf, T, 4 * H, stream);
    if (err != cudaSuccess) return err;
    err = kernels::flash_next::flash_next_ple_fp16_proj(emb_buf, value_proj, val_buf, T, H, stream);
    if (err != cudaSuccess) return err;
    fn_ple_generic_gate_norm_kernel<__nv_bfloat16><<<dim3(T, 4), 256, 0, stream>>>(
        X_hc4, key_buf, val_buf, norm_key, norm_query, norm_conv, gated_buf, normed_buf, T, H, eps);
    fn_ple_generic_conv_inject_kernel<__nv_bfloat16><<<(4 * H + 255) / 256, 256, 0, stream>>>(
        X_hc4, gated_buf, normed_buf, conv_w, conv_state, conv_snap, parent_idx, write_state, T, 4 * H);
    return cudaSuccess;
}

cudaError_t ple_ng3_pre_conv(
    const uint16_t* raw_u16, const __half* head_bias, const __half* key_proj, const __half* value_proj,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const __nv_bfloat16* X_hc4, void* ws_void, float** out_gated_ptr, __half** out_normed_ptr,
    int T, int H, float eps, cudaStream_t stream
) {
    uint8_t* ws = reinterpret_cast<uint8_t*>(ws_void);
    const size_t emb_b  = fn_align256(static_cast<size_t>(T) * kernels::flash_next::kHiddenSize * sizeof(__half));
    const size_t key_b  = fn_align256(static_cast<size_t>(T) * 4 * H * sizeof(__half));
    const size_t val_b  = fn_align256(static_cast<size_t>(T) * H * sizeof(__half));
    const size_t gate_b = fn_align256(static_cast<size_t>(T) * 4 * H * sizeof(float));
    __half* emb_buf    = reinterpret_cast<__half*>(ws);
    __half* key_buf    = reinterpret_cast<__half*>(ws + emb_b);
    __half* val_buf    = reinterpret_cast<__half*>(ws + emb_b + key_b);
    float*  gated_buf  = reinterpret_cast<float*>(ws + emb_b + key_b + val_b);
    __half* normed_buf = reinterpret_cast<__half*>(ws + emb_b + key_b + val_b + gate_b);
    if (out_gated_ptr != nullptr)  *out_gated_ptr  = gated_buf;
    if (out_normed_ptr != nullptr) *out_normed_ptr = normed_buf;
    if (T <= 0) return cudaSuccess;

    cudaError_t err = kernels::flash_next::flash_next_ple_ng3_dequant<__half>(
        raw_u16, head_bias, emb_buf, T, nullptr, stream);
    if (err != cudaSuccess) return err;
    err = kernels::flash_next::flash_next_ple_fp16_proj(emb_buf, key_proj, key_buf, T, 4 * H, stream);
    if (err != cudaSuccess) return err;
    err = kernels::flash_next::flash_next_ple_fp16_proj(emb_buf, value_proj, val_buf, T, H, stream);
    if (err != cudaSuccess) return err;
    if (H == kernels::flash_next::kHiddenSize) {
        return kernels::flash_next::detail::launch_pdl(
            dim3(static_cast<unsigned int>(T), kernels::flash_next::kHcStreams), dim3(320), 0, stream,
            kernels::flash_next::detail::ple_gate_norm_kernel<__nv_bfloat16, float, false, false>,
            const_cast<__nv_bfloat16*>(X_hc4), key_buf, val_buf,
            norm_key, norm_query, norm_conv, gated_buf, normed_buf,
            static_cast<const __half*>(nullptr), static_cast<__half*>(nullptr),
            static_cast<__half*>(nullptr), false, T, eps);
    }
    fn_ple_generic_gate_norm_kernel<__nv_bfloat16><<<dim3(T, 4), 256, 0, stream>>>(
        X_hc4, key_buf, val_buf, norm_key, norm_query, norm_conv, gated_buf, normed_buf, T, H, eps);
    return cudaPeekAtLastError();
}

void ple_conv_commit(
    __half* conv_state, const __half* conv_state_snap, const __half* normed_spec,
    const int32_t* win_path, const int32_t* d_n_commit, int host_n_commit, int C, cudaStream_t stream
) {
    fn_ple_conv_commit_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
        conv_state, conv_state_snap, normed_spec, win_path, d_n_commit, host_n_commit, C);
}

void ple_req_publish(
    const int32_t* d_toks, const int32_t* d_parent_idx,
    PleHistDevice* d_ple_hist, PleServiceMappedIO* d_ple_io, int T, cudaStream_t stream
) {
    fn_ple_req_publish_kernel<false><<<1, 32, 0, stream>>>(d_toks, d_parent_idx, d_ple_hist, d_ple_io, T, nullptr);
}

void ple_req_publish_active(
    const int32_t* d_toks, const int32_t* d_parent_idx,
    PleHistDevice* d_ple_hist, PleServiceMappedIO* d_ple_io, int T,
    const int32_t* d_active_T, cudaStream_t stream
) {
    if (d_active_T != nullptr) {
        fn_ple_req_publish_kernel<true><<<1, 32, 0, stream>>>(d_toks, d_parent_idx, d_ple_hist, d_ple_io, T, d_active_T);
    } else {
        fn_ple_req_publish_kernel<false><<<1, 32, 0, stream>>>(d_toks, d_parent_idx, d_ple_hist, d_ple_io, T, nullptr);
    }
}

void ple_wait_copy(
    const PleHistDevice* d_ple_hist, const PleServiceMappedIO* d_ple_io,
    uint16_t* d_ple_raw_u16, int T, const uint32_t* d_direct_seq, cudaStream_t stream,
    bool fast_mode
) {
    if (fast_mode) {
        fn_ple_wait_copy_fast_kernel<false><<<1, 256, 0, stream>>>(d_ple_hist, d_ple_io, d_ple_raw_u16, T, d_direct_seq, nullptr);
        return;
    }
    fn_ple_wait_copy_kernel<false><<<1, 256, 0, stream>>>(d_ple_hist, d_ple_io, d_ple_raw_u16, T, d_direct_seq, nullptr);
}

void ple_wait_copy_active(
    const PleHistDevice* d_ple_hist, const PleServiceMappedIO* d_ple_io,
    uint16_t* d_ple_raw_u16, int T, const uint32_t* d_direct_seq,
    const int32_t* d_active_T, cudaStream_t stream, bool fast_mode
) {
    if (d_active_T != nullptr) {
        if (fast_mode) {
            fn_ple_wait_copy_fast_kernel<true><<<1, 256, 0, stream>>>(d_ple_hist, d_ple_io, d_ple_raw_u16, T, d_direct_seq, d_active_T);
            return;
        }
        fn_ple_wait_copy_kernel<true><<<1, 256, 0, stream>>>(d_ple_hist, d_ple_io, d_ple_raw_u16, T, d_direct_seq, d_active_T);
        return;
    }
    ple_wait_copy(d_ple_hist, d_ple_io, d_ple_raw_u16, T, d_direct_seq, stream, fast_mode);
}

// ============================================================================
// Router Top-K CSR Launcher
// ============================================================================
cudaError_t router_topk_csr(
    const __half* X, const __half* W_gate, void* d_router_ws,
    int32_t* d_raw_exp, float* d_raw_w, int32_t* d_U_active, int32_t* d_active_exp,
    int32_t* d_tok_offsets, int32_t* d_tok_ids, float* d_tok_weights, int32_t* d_slot_map,
    int T, int H, int E, int top_k, cudaStream_t stream,
    const int32_t* d_active_T, MoeRouterPrunePod prune, SparsePrefillMoePod sparse_pp
) {
    using namespace kernels::flash_next;
    using namespace kernels::nemochonk;

    float*   logits = reinterpret_cast<float*>(d_router_ws);
    int32_t* counts = reinterpret_cast<int32_t*>(logits + static_cast<size_t>(T) * E);
    int32_t* cursor = counts + E;

    const int32_t* proj_active_T = fn_ops_dedc_propagate_ops_enabled() ? d_active_T : nullptr;
    cudaError_t err = flash_next_router_proj<__half, __half, float>(X, W_gate, logits, T, E, H, stream, proj_active_T);
    if (err != cudaSuccess) return err;

    const kernels::flash_next::MoeRouterPrunePod fn_p{prune.topp, prune.min_rel_w, prune.min_k, prune.min_t};
    const kernels::nemochonk::MoeRouterPrunePod  nm_p{prune.topp, prune.min_rel_w, prune.min_k, prune.min_t};
    const bool prune_on = nm_p.active_for(T, top_k);

    // PR #64 FN-5: Fixed PDL-safe 128T float4 warp-argmax router for T==1 AND non-cluster 1-CTA/tok B=2..16!
    if (fn_ops_fast_router_enabled() && E <= 512 && top_k <= 16) {
        if (T == 1) {
            return flash_next_router_topk_csr_t1(
                logits, d_raw_exp, d_raw_w, d_U_active, d_active_exp,
                d_tok_offsets, d_tok_ids, d_tok_weights, d_slot_map,
                E, top_k, 1.0f, stream, fn_p);
        }
        if (T >= 2 && T <= 16 && d_raw_exp != nullptr && d_raw_w != nullptr) {
            return flash_next_router_topk_csr_decode_fast(
                logits, d_raw_exp, d_raw_w, d_U_active, d_active_exp,
                d_tok_offsets, d_tok_ids, d_tok_weights, d_slot_map,
                T, E, top_k, 1.0f, stream, d_active_T, fn_p);
        }
    }

    if (T == 1) {
        if (prune_on) {
            nemo_launch_pdl(
                dim3(1), dim3(512), 0, stream,
                nemochonk_router_topk_csr_t1_kernel<RouterMode::SOFTMAX_TOPK, true>,
                logits, nullptr, d_raw_exp, d_raw_w, d_U_active, d_active_exp,
                d_tok_offsets, d_tok_ids, d_tok_weights, d_slot_map,
                E, top_k, 1.0f, nm_p);
        } else {
            nemo_launch_pdl(
                dim3(1), dim3(512), 0, stream,
                nemochonk_router_topk_csr_t1_kernel<RouterMode::SOFTMAX_TOPK, false>,
                logits, nullptr, d_raw_exp, d_raw_w, d_U_active, d_active_exp,
                d_tok_offsets, d_tok_ids, d_tok_weights, d_slot_map,
                E, top_k, 1.0f, nm_p);
        }
    } else if (T <= 4 && E <= 512 && top_k <= 16 && nemo_pdl_supported()) {
        if (prune_on) {
            nemo_launch_pdl(
                dim3(4), dim3(512), 0, stream,
                nemochonk_router_topk_csr_cluster_kernel<RouterMode::SOFTMAX_TOPK, 4, true>,
                logits, nullptr, d_raw_exp, d_raw_w, d_U_active, d_active_exp,
                d_tok_offsets, d_tok_ids, d_tok_weights, d_slot_map,
                T, E, top_k, 1.0f, d_active_T, nm_p);
        } else {
            nemo_launch_pdl(
                dim3(4), dim3(512), 0, stream,
                nemochonk_router_topk_csr_cluster_kernel<RouterMode::SOFTMAX_TOPK, 4, false>,
                logits, nullptr, d_raw_exp, d_raw_w, d_U_active, d_active_exp,
                d_tok_offsets, d_tok_ids, d_tok_weights, d_slot_map,
                T, E, top_k, 1.0f, d_active_T, nm_p);
        }
    } else if (T <= 16 && E <= 512 && top_k <= 16 && nemo_pdl_supported()) {
        if (prune_on) {
            nemo_launch_pdl(
                dim3(8), dim3(512), 0, stream,
                nemochonk_router_topk_csr_cluster_kernel<RouterMode::SOFTMAX_TOPK, 8, true>,
                logits, nullptr, d_raw_exp, d_raw_w, d_U_active, d_active_exp,
                d_tok_offsets, d_tok_ids, d_tok_weights, d_slot_map,
                T, E, top_k, 1.0f, d_active_T, nm_p);
        } else {
            nemo_launch_pdl(
                dim3(8), dim3(512), 0, stream,
                nemochonk_router_topk_csr_cluster_kernel<RouterMode::SOFTMAX_TOPK, 8, false>,
                logits, nullptr, d_raw_exp, d_raw_w, d_U_active, d_active_exp,
                d_tok_offsets, d_tok_ids, d_tok_weights, d_slot_map,
                T, E, top_k, 1.0f, d_active_T, nm_p);
        }
    } else if (T <= 16) {
        if (prune_on) {
            nemochonk_router_topk_csr_decode_kernel<RouterMode::SOFTMAX_TOPK, true><<<1, 512, 0, stream>>>(
                logits, nullptr, d_raw_exp, d_raw_w, d_U_active, d_active_exp,
                d_tok_offsets, d_tok_ids, d_tok_weights, d_slot_map,
                T, E, top_k, 1.0f, d_active_T, nm_p);
        } else {
            nemochonk_router_topk_csr_decode_kernel<RouterMode::SOFTMAX_TOPK, false><<<1, 512, 0, stream>>>(
                logits, nullptr, d_raw_exp, d_raw_w, d_U_active, d_active_exp,
                d_tok_offsets, d_tok_ids, d_tok_weights, d_slot_map,
                T, E, top_k, 1.0f, d_active_T, nm_p);
        }
    } else {
        const int g_topk = (T + 7) / 8;
        const int total  = T * top_k;
        const kernels::nemochonk::SparsePrefillMoePod nm_sp{
            sparse_pp.mode, sparse_pp.k_low, sparse_pp.tau, sparse_pp.beta_tau,
            sparse_pp.bulk_beg, sparse_pp.bulk_end, sparse_pp.inv_bulk_len,
            sparse_pp.beta_score, sparse_pp.beta_sum
        };
        const bool sparse_on = nm_sp.active(top_k);
        if (sparse_on) {
            nemo_launch_pdl(
                dim3(g_topk), dim3(256), 0, stream,
                nemochonk_router_topk_prefill_sparse_kernel<RouterMode::SOFTMAX_TOPK>,
                logits, nullptr, d_raw_exp, d_raw_w, static_cast<int32_t*>(nullptr),
                T, E, top_k, 1.0f, d_active_T, nm_p, nm_sp);
        } else if (prune_on) {
            nemo_launch_pdl(
                dim3(g_topk), dim3(256), 0, stream,
                nemochonk_router_topk_prefill_kernel<RouterMode::SOFTMAX_TOPK, true>,
                logits, nullptr, d_raw_exp, d_raw_w, static_cast<int32_t*>(nullptr),
                T, E, top_k, 1.0f, d_active_T, nm_p);
        } else {
            nemo_launch_pdl(
                dim3(g_topk), dim3(256), 0, stream,
                nemochonk_router_topk_prefill_kernel<RouterMode::SOFTMAX_TOPK, false>,
                logits, nullptr, d_raw_exp, d_raw_w, static_cast<int32_t*>(nullptr),
                T, E, top_k, 1.0f, d_active_T, nm_p);
        }
        nemo_launch_pdl(
            dim3(1), dim3(512), 0, stream,
            nemochonk_router_csr_hist_scan_kernel,
            d_raw_exp, d_U_active, d_active_exp, d_tok_offsets, cursor, total, E);
        nemo_launch_pdl(
            dim3((total + 255) / 256), dim3(256), 0, stream,
            nemochonk_router_csr_scatter_kernel,
            d_raw_exp, d_raw_w, cursor, d_tok_ids, d_tok_weights, d_slot_map,
            total, top_k);
    }
    return cudaSuccess;
}

void sparse_pp_reduce_gdn_beta(
    const float* beta, float* beta_score, float* beta_sum,
    int tc, int Hv, int t_off, int bulk_beg, int bulk_end,
    bool reset_sum, cudaStream_t stream
) {
    optc::tier_c::launch_sparse_pp_reduce_gdn_beta(
        beta, beta_score, beta_sum, tc, Hv, t_off, bulk_beg, bulk_end, reset_sum, stream);
}

void sparse_pp_stats_accum(
    const int32_t* d_U_active, const int32_t* tok_offsets,
    int32_t T, int32_t K, int32_t bulk_tokens,
    SparsePrefillStatsAccumPod* accum, cudaStream_t stream
) {
    static_assert(sizeof(SparsePrefillStatsAccumPod) == sizeof(optc::tier_c::SparsePrefillStatsAccum),
                  "SparsePrefillStatsAccumPod ABI mismatch");
    optc::tier_c::launch_sparse_pp_stats_accum(
        d_U_active, tok_offsets, T, K, bulk_tokens,
        reinterpret_cast<optc::tier_c::SparsePrefillStatsAccum*>(accum), stream);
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

cudaError_t router_topk_csr_t1_fast_from_logits(
    const float* logits, int32_t* d_raw_exp, float* d_raw_w, int32_t* d_U_active,
    int32_t* d_active_exp, int32_t* d_tok_offsets, int32_t* d_tok_ids,
    float* d_tok_weights, int32_t* d_slot_map,
    int E, int top_k, float routed_scale, cudaStream_t stream,
    MoeRouterPrunePod prune
) {
    const kernels::flash_next::MoeRouterPrunePod fn_p{prune.topp, prune.min_rel_w, prune.min_k, prune.min_t};
    return kernels::flash_next::flash_next_router_topk_csr_t1(
        logits, d_raw_exp, d_raw_w, d_U_active, d_active_exp,
        d_tok_offsets, d_tok_ids, d_tok_weights, d_slot_map,
        E, top_k, routed_scale, stream, fn_p);
}

cudaError_t router_topk_csr_decode_fast_from_logits(
    const float* logits, int32_t* d_raw_exp, float* d_raw_w, int32_t* d_U_active,
    int32_t* d_active_exp, int32_t* d_tok_offsets, int32_t* d_tok_ids,
    float* d_tok_weights, int32_t* d_slot_map,
    int T, int E, int top_k, float routed_scale, cudaStream_t stream,
    const int32_t* d_active_T, MoeRouterPrunePod prune
) {
    const kernels::flash_next::MoeRouterPrunePod fn_p{prune.topp, prune.min_rel_w, prune.min_k, prune.min_t};
    return kernels::flash_next::flash_next_router_topk_csr_decode_fast(
        logits, d_raw_exp, d_raw_w, d_U_active, d_active_exp,
        d_tok_offsets, d_tok_ids, d_tok_weights, d_slot_map,
        T, E, top_k, routed_scale, stream, d_active_T, fn_p);
}

// ============================================================================
// GDN Launchers
// ============================================================================
cudaError_t gdn_ab_proj(
    const __half* h_in, const __half* w_a, __half* a_raw, int hv_a,
    const __half* w_b, __half* b_raw, int hv_b, int T, int H, cudaStream_t stream
) {
    return kernels::flash_next::flash_next_gdn_ab_proj<__half, __half, __half>(
        h_in, w_a, a_raw, hv_a, w_b, b_raw, hv_b, T, H, stream);
}

cudaError_t gdn_ab_proj_active(
    const __half* h_in, const __half* w_a, __half* a_raw, int hv_a,
    const __half* w_b, __half* b_raw, int hv_b, int T, int H, cudaStream_t stream,
    const int32_t* d_active_T
) {
    return kernels::flash_next::flash_next_gdn_ab_proj<__half, __half, __half>(
        h_in, w_a, a_raw, hv_a, w_b, b_raw, hv_b, T, H, stream, d_active_T);
}

cudaError_t gdn_conv1d_silu_tree_plan(
    const __half* qkv_raw, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_live,
    __nv_bfloat16* raw_save, const DFlash2TreePlanPod* plan,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
    int T, int Hk, int Hv, float q_scale, cudaStream_t stream
) {
    return kernels::flash_next::flash_next_gdn_conv1d_silu_tree_plan<DFlash2TreePlanPod, __half, __nv_bfloat16, __nv_bfloat16>(
        qkv_raw, conv_w, conv_live, raw_save, plan, Q, K, V, T, Hk, Hv, q_scale, nullptr, stream);
}

cudaError_t gdn_step_tree_dfs_plan(
    float* S_live, float* S_fork_stack,
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const DFlash2TreePlanPod* plan, const __half* z_in, const float* norm_w,
    __half* Y_out, int T, int Hk, int Hv, float eps,
    const __half* a_raw, const __half* b_raw, const float* A_log, const float* dt_bias,
    float* dec_dst, float* beta_dst, cudaStream_t stream
) {
    return kernels::flash_next::flash_next_gdn_step_tree_dfs_plan<DFlash2TreePlanPod, __half, __half>(
        S_live, S_fork_stack, Q, K, V, nullptr, nullptr, plan, z_in, norm_w, Y_out,
        T, Hk, Hv, eps, a_raw, b_raw, A_log, dt_bias, dec_dst, beta_dst, nullptr, stream);
}

cudaError_t gdn_decode_fused_t1(
    const __half* qkv_raw, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_live,
    const __half* a_raw, const __half* b_raw, const float* A_log, const float* dt_bias,
    const __half* z_in, const float* norm_w, float* S_live, __half* Y_out,
    void* t1_ws, bool write_state, int Hk, int Hv, float q_scale, float eps, cudaStream_t stream
) {
    return kernels::flash_next::flash_next_gdn_decode_fused_t1<__half, __nv_bfloat16, __nv_bfloat16, __half, __half>(
        qkv_raw, conv_w, conv_live, a_raw, b_raw, A_log, dt_bias, z_in, norm_w, S_live, Y_out,
        t1_ws, write_state, Hk, Hv, q_scale, eps, stream);
}

cudaError_t gdn_conv1d_silu_qkv_l2norm(
    const __half* qkv_raw, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_live,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
    int T, bool write_state, int Hk, int Hv, float q_scale,
    __nv_bfloat16* raw_save, cudaStream_t stream
) {
    return kernels::flash_next::flash_next_gdn_conv1d_silu_qkv_l2norm<__half, __nv_bfloat16, __nv_bfloat16>(
        qkv_raw, conv_w, conv_live, Q, K, V, T, write_state, Hk, Hv, q_scale, raw_save, stream);
}

void gdn_conv1d_silu_split_l2norm_generic(
    const __half* qkv_raw, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_live,
    __nv_bfloat16* qkv_silu, __nv_bfloat16* raw_save,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
    bool write_state, int T, int C_qkv, int Hk, int Hv, float q_scale, cudaStream_t stream
) {
    const int tot_h = 2 * Hk + Hv;
    fn_gdn_conv1d_silu_kernel<<<(C_qkv + 255) / 256, 256, 0, stream>>>(
        qkv_raw, conv_w, conv_live, qkv_silu, raw_save, nullptr, write_state, T, C_qkv);
    fn_gdn_split_l2norm_kernel<<<dim3((tot_h + 3) / 4, T), 128, 0, stream>>>(
        qkv_silu, Q, K, V, T, Hk, Hv, q_scale);
}

void gdn_ab_gate(
    const __half* a_raw, const __half* b_raw, const float* A_log, const float* dt_bias,
    float* decay, float* beta, int T, int Hv, cudaStream_t stream
) {
    fn_gdn_ab_gate_kernel<<<(T * Hv + 255) / 256, 256, 0, stream>>>(
        a_raw, b_raw, A_log, dt_bias, decay, beta, T, Hv);
}

void gdn_step_splitdv(
    float* S, const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const float* decay, const float* beta, float* Y_raw,
    int T, int Hk, int Hv, bool write_state, cudaStream_t stream
) {
    if (write_state) {
        fn_gdn_step_splitdv_kernel<true><<<dim3(Hv, 4), 256, 0, stream>>>(
            S, Q, K, V, decay, beta, Y_raw, T, Hk, Hv);
    } else {
        fn_gdn_step_splitdv_kernel<false><<<dim3(Hv, 4), 256, 0, stream>>>(
            S, Q, K, V, decay, beta, Y_raw, T, Hk, Hv);
    }
}

// Wave F3-1c: 0-Bit Exact Read-Only `ck16` Stage-2 Scan for Flash-Next SAM K<=63 (`T <= 64`)!
//   - Bit-for-bit identical FP32/Split-FP16 math to `kernels::gdn_ck16_stage2_scan_kernel` -> 0-ULP GREEDY_EQ!
//   - Eliminates ALL 36 `cudaMemcpyAsync(S_fork_stack, S_live)` D2D copies (`113.2 MB` R + `113.2 MB` W = `226.4 MB/burst`),
//     eliminates ALL 36 final `S` HBM writebacks (`113.2 MB/burst`), AND skips the last chunk's (`ch == nc - 1`)
//     redundant `S` update MMA (`-25%` stage-2 TC compute) -> `-339.6 MB/burst` HBM + `-36` D2D launches/burst!
//   - `48,192 B <= 49,152 B` static SMEM (2 CTAs/SM on sm_120a), `0 B` spills!
static __global__ __launch_bounds__(256, 2)
void fn_gdn_ck16_stage2_scan_ro_kernel(
    const float*         __restrict__ S_live, // [Hv, 128, 128] READ-ONLY!
    const __nv_bfloat16* __restrict__ Q,      // [T, Hk, 128]
    const kernels::GdnCk16PrefillWorkspace ws,
    float*               __restrict__ Y_raw,  // [T, Hv, 128]
    int T, int Hk, int Hv, int nc
) {
    namespace wmma = nvcuda::wmma;
    constexpr int C = 16, D = 128, DV = 32;
    const int hv   = static_cast<int>(blockIdx.x);
    const int vblk = static_cast<int>(blockIdx.y); // 0..3 -> DV=32 rows of S
    const int hk   = hv / (Hv / Hk);
    const int v0   = vblk * DV;
    const int tid  = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int warp = tid >> 5;

    const float* S_tile = S_live + (static_cast<size_t>(hv) * D + v0) * D;

    __shared__ float sh_S[DV * D];   // 16 KB persistent FP32 state across chunks (never written back to HBM!)
    __shared__ half  sh_Shi[DV * D]; //  8 KB
    __shared__ half  sh_Slo[DV * D]; //  8 KB
    __shared__ half  sh_A[C * D];    //  4 KB
    __shared__ half  sh_B[C * D];    //  4 KB
    __shared__ float sh_Y[C * DV];   //  2 KB
    __shared__ float sh_U[C * DV];   //  2 KB
    __shared__ float sh_WS[C * DV];  //  2 KB
    __shared__ float sh_P[C * C];    //  1 KB
    __shared__ float sh_G[C];

    const float4* s_ptr4 = reinterpret_cast<const float4*>(S_tile);
    float4* sh_s4        = reinterpret_cast<float4*>(sh_S);
    for (int i4 = tid; i4 < (DV * D) / 4; i4 += 256) sh_s4[i4] = __ldg(s_ptr4 + i4);
    __syncthreads();

    for (int ch = 0; ch < nc; ++ch) {
        const int t0 = ch * C;
        const int len = min(C, T - t0);
        const size_t cidx = static_cast<size_t>(hv) * nc + ch;

        for (int i4 = tid; i4 < (DV * D) / 4; i4 += 256) {
            const float4 v = sh_s4[i4];
            const half h0 = __float2half(v.x), h1 = __float2half(v.y), h2 = __float2half(v.z), h3 = __float2half(v.w);
            const int base = i4 * 4;
            sh_Shi[base + 0] = h0; sh_Shi[base + 1] = h1; sh_Shi[base + 2] = h2; sh_Shi[base + 3] = h3;
            sh_Slo[base + 0] = __float2half(v.x - __half2float(h0));
            sh_Slo[base + 1] = __float2half(v.y - __half2float(h1));
            sh_Slo[base + 2] = __float2half(v.z - __half2float(h2));
            sh_Slo[base + 3] = __float2half(v.w - __half2float(h3));
        }
        if (tid < C) sh_G[tid] = ws.G_all[cidx * C + tid];
        sh_P[tid] = ws.P_all[cidx * (C * C) + tid];
        {
            const int r = tid >> 4;
            const int c = (tid & 15) * 8;
            if (r < len) {
                const uint4 rq = *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(t0 + r) * Hk + hk) * D + c);
                const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&rq);
                half2 hq[4];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 qf = __bfloat1622float2(qb[p]);
                    hq[p] = __floats2half2_rn(qf.x, qf.y);
                }
                *reinterpret_cast<uint4*>(sh_A + r * D + c) = *reinterpret_cast<const uint4*>(hq);
            } else {
                *reinterpret_cast<uint4*>(sh_A + r * D + c) = make_uint4(0, 0, 0, 0);
            }
        }
        const float* U_ch = ws.U_all + cidx * (C * D);
        for (int idx = tid; idx < C * DV; idx += 256) {
            const int r = idx / DV, dv = idx % DV;
            sh_U[idx] = U_ch[r * D + v0 + dv];
        }
        __syncthreads();

        // 2) Y_inter[16, 32] = Q @ (S_hi + S_lo)^T
        {
            const int lane = tid & 31;
            const int g = lane >> 2, t = lane & 3;
            const int wn = warp & 3;
            const int wk = warp >> 2;
            const int col0 = wn * 8;
            float d[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int k = wk * 64; k < wk * 64 + 64; k += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_A[g * D + k + t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_A[(g + 8) * D + k + t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_A[g * D + k + 8 + t * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_A[(g + 8) * D + k + 8 + t * 2]);
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_Shi[(col0 + g) * D + k + t * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_Shi[(col0 + g) * D + k + 8 + t * 2]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bh0), "r"(bh1));
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_Slo[(col0 + g) * D + k + t * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_Slo[(col0 + g) * D + k + 8 + t * 2]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bl0), "r"(bl1));
            }
            if (wk == 0) {
                sh_Y[g * DV + col0 + t * 2 + 0]       = d[0];
                sh_Y[g * DV + col0 + t * 2 + 1]       = d[1];
                sh_Y[(g + 8) * DV + col0 + t * 2 + 0] = d[2];
                sh_Y[(g + 8) * DV + col0 + t * 2 + 1] = d[3];
            }
            __syncthreads();
            if (wk == 1) {
                sh_Y[g * DV + col0 + t * 2 + 0]       += d[0];
                sh_Y[g * DV + col0 + t * 2 + 1]       += d[1];
                sh_Y[(g + 8) * DV + col0 + t * 2 + 0] += d[2];
                sh_Y[(g + 8) * DV + col0 + t * 2 + 1] += d[3];
            }
        }
        __syncthreads();

        // 3) WS = (Whi + Wlo) @ (Shi + Slo)^T
        const uint4* whi4 = reinterpret_cast<const uint4*>(ws.Whi_all + cidx * (C * D));
        const uint4* wlo4 = reinterpret_cast<const uint4*>(ws.Wlo_all + cidx * (C * D));
        reinterpret_cast<uint4*>(sh_A)[tid] = whi4[tid];
        reinterpret_cast<uint4*>(sh_B)[tid] = wlo4[tid];
        __syncthreads();

        {
            const int lane = tid & 31;
            const int g = lane >> 2, t = lane & 3;
            const int wn = warp & 3;
            const int wk = warp >> 2;
            const int col0 = wn * 8;
            float d[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int k = wk * 64; k < wk * 64 + 64; k += 16) {
                const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_A[g * D + k + t * 2]);
                const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_A[(g + 8) * D + k + t * 2]);
                const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_A[g * D + k + 8 + t * 2]);
                const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_A[(g + 8) * D + k + 8 + t * 2]);
                const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_B[g * D + k + t * 2]);
                const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_B[(g + 8) * D + k + t * 2]);
                const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_B[g * D + k + 8 + t * 2]);
                const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_B[(g + 8) * D + k + 8 + t * 2]);
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_Shi[(col0 + g) * D + k + t * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_Shi[(col0 + g) * D + k + 8 + t * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_Slo[(col0 + g) * D + k + t * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_Slo[(col0 + g) * D + k + 8 + t * 2]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(ah0), "r"(ah1), "r"(ah2), "r"(ah3), "r"(bh0), "r"(bh1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(ah0), "r"(ah1), "r"(ah2), "r"(ah3), "r"(bl0), "r"(bl1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(al0), "r"(al1), "r"(al2), "r"(al3), "r"(bh0), "r"(bh1));
            }
            if (wk == 0) {
                sh_WS[g * DV + col0 + t * 2 + 0]       = d[0];
                sh_WS[g * DV + col0 + t * 2 + 1]       = d[1];
                sh_WS[(g + 8) * DV + col0 + t * 2 + 0] = d[2];
                sh_WS[(g + 8) * DV + col0 + t * 2 + 1] = d[3];
            }
            __syncthreads();
            if (wk == 1) {
                sh_WS[g * DV + col0 + t * 2 + 0]       += d[0];
                sh_WS[g * DV + col0 + t * 2 + 1]       += d[1];
                sh_WS[(g + 8) * DV + col0 + t * 2 + 0] += d[2];
                sh_WS[(g + 8) * DV + col0 + t * 2 + 1] += d[3];
            }
        }
        __syncthreads();

        // 4) U_new = U - WS; emit Y_raw!
        for (int idx = tid; idx < C * DV; idx += 256) {
            const int r = idx / DV;
            sh_U[idx] = (r < len) ? (sh_U[idx] - sh_WS[idx]) : 0.0f;
        }
        __syncthreads();

        for (int idx = tid; idx < len * DV; idx += 256) {
            const int r = idx / DV, dv = idx % DV;
            float acc = __expf(sh_G[r]) * sh_Y[idx];
            for (int m = 0; m <= r; ++m) acc = fmaf(sh_P[r * C + m], sh_U[m * DV + dv], acc);
            Y_raw[(static_cast<size_t>(t0 + r) * Hv + hv) * D + v0 + dv] = acc;
        }

        // Read-only verify: skip last-chunk state update & skip global S writeback completely!
        if (ch + 1 == nc) break;

        for (int idx = tid; idx < C * DV; idx += 256) {
            const int r = idx / DV, dv = idx % DV;
            const float u = sh_U[idx];
            const half uhi = __float2half(u);
            const half ulo = __float2half(u - __half2float(uhi));
            sh_A[dv * C + r]   = uhi;
            sh_Shi[dv * C + r] = ulo;
        }
        const uint4* kd4 = reinterpret_cast<const uint4*>(ws.Kdec_all + cidx * (C * D));
        reinterpret_cast<uint4*>(sh_B)[tid] = kd4[tid];
        __syncthreads();

        const float alpha_end = __expf(sh_G[len - 1]);
        float* sh_ds_half = reinterpret_cast<float*>(sh_Slo);
        const int n_tile = warp;
        #pragma unroll
        for (int m_tile = 0; m_tile < 2; ++m_tile) {
            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
                wmma::fill_fragment(cf, 0.0f);
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> ahi, alo;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bk;
                wmma::load_matrix_sync(ahi, sh_A + (m_tile * 16) * C, C);
                wmma::load_matrix_sync(alo, sh_Shi + (m_tile * 16) * C, C);
                wmma::load_matrix_sync(bk,  sh_B + n_tile * 16, D);
                wmma::mma_sync(cf, ahi, bk, cf);
                wmma::mma_sync(cf, alo, bk, cf);
                wmma::store_matrix_sync(sh_ds_half + n_tile * 16, cf, D, wmma::mem_row_major);
            }
            __syncthreads();
            const float4* ds4 = reinterpret_cast<const float4*>(sh_ds_half);
            float4* s_half4 = sh_s4 + m_tile * ((16 * D) / 4);
            for (int i4 = tid; i4 < (16 * D) / 4; i4 += 256) {
                const float4 s = s_half4[i4];
                const float4 d = ds4[i4];
                s_half4[i4] = make_float4(
                    fmaf(s.x, alpha_end, d.x),
                    fmaf(s.y, alpha_end, d.y),
                    fmaf(s.z, alpha_end, d.z),
                    fmaf(s.w, alpha_end, d.w));
            }
            __syncthreads();
        }
    }
}

void gdn_tc_prefill_ck16(
    float* S, void* ws, const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const float* decay, const float* beta, float* Y_raw,
    int T, int Hk, int Hv, cudaStream_t stream
) {
    kernels::launch_gdn_tc_prefill_ck16(S, ws, Q, K, V, decay, beta, Y_raw, T, Hk, Hv, stream);
}

void gdn_tc_prefill_ck16_ro(
    const float* S_live, void* ws_raw, const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const float* decay, const float* beta, float* Y_raw,
    int T, int Hk, int Hv, cudaStream_t stream
) {
    if (T <= 0 || Hk <= 0 || Hv <= 0) return;
    const int nc = (T + 15) / 16;
    const auto ws = kernels::bind_gdn_ck16_workspace(ws_raw, T, Hv);
    kernels::gdn_ck16_stage1_wy_kernel<<<dim3(nc, Hv), 256, 0, stream>>>(Q, K, V, decay, beta, ws, T, Hk, Hv, nc);
    fn_gdn_ck16_stage2_scan_ro_kernel<<<dim3(Hv, 4), 256, 0, stream>>>(S_live, Q, ws, Y_raw, T, Hk, Hv, nc);
}

void gdn_norm_sigmoid_gate(
    const float* Y_raw, const __half* Z_in, const float* norm_w, __half* Y_out,
    int T, int Hv, float eps, cudaStream_t stream
) {
    fn_gdn_norm_sigmoid_gate_kernel<<<(T * Hv + 3) / 4, 128, 0, stream>>>(
        Y_raw, Z_in, norm_w, Y_out, T, Hv, eps);
}

cudaError_t gdn_commit_tree_all_layers(
    float* S_all, __nv_bfloat16* conv_all,
    const __nv_bfloat16* K_spec, const __nv_bfloat16* V_spec,
    const float* dec_spec, const float* beta_spec, const __nv_bfloat16* raw_spec,
    const int32_t* win_path, const int32_t* d_n_commit, int host_n_commit,
    int max_spec_cap, int n_gdn_layers, int Hk, int Hv, cudaStream_t stream, int max_ctas
) {
    return kernels::flash_next::flash_next_gdn_commit_tree_all_layers<__nv_bfloat16>(
        S_all, conv_all, K_spec, V_spec, dec_spec, beta_spec, raw_spec,
        win_path, d_n_commit, host_n_commit, max_spec_cap, n_gdn_layers, Hk, Hv, stream, max_ctas);
}

// ============================================================================
// QSA + Indexer Launchers
// ============================================================================
void qsa_k4v4_tail_reset(RollingTailViewPod tv, cudaStream_t stream) {
    kernels::qsa_k4v4::launch_qsa_k4v4_tail_reset(to_tail_rw(tv), stream);
}

void qsa_k4v4_tail_rollback(
    RollingTailViewPod tv, int host_valid_len, cudaStream_t stream, const int32_t* d_valid_len
) {
    kernels::qsa_k4v4::launch_qsa_k4v4_tail_rollback(to_tail_rw(tv), host_valid_len, stream, d_valid_len);
}

cudaError_t qsa_qk_norm_rope(
    const __half* qg_raw, const __half* k_raw, const float* q_norm, const float* k_norm,
    const int32_t* pos_ids, __nv_bfloat16* Q_out, __nv_bfloat16* gate_out, __nv_bfloat16* K_out,
    int T, int Hq, int Hkv, float rope_theta, float eps, cudaStream_t stream,
    const __half* v_raw, __nv_bfloat16* V_out
) {
    return kernels::flash_next::flash_next_qsa_qk_norm_rope<__half, __nv_bfloat16, float, false>(
        qg_raw, k_raw, q_norm, k_norm, pos_ids, Q_out, gate_out, K_out,
        T, Hq, Hkv, rope_theta, eps, stream, v_raw, V_out);
}

void f16_to_bf16(const __half* src, __nv_bfloat16* dst, int N, cudaStream_t stream) {
    if (N <= 0) return;
    fn_f16_to_bf16_kernel<<<(N + 255) / 256, 256, 0, stream>>>(src, dst, N);
}

cudaError_t indexer_q_norm_rope_quant(
    const __half* qk_raw, const float* q_norm, const int32_t* pos_ids,
    int32_t* q_i8x4, float* q_sc, float* k_raw_ring,
    int T, float rope_theta, float eps, int raw_ring_mask, bool fold_scale, cudaStream_t stream
) {
    return kernels::flash_next::flash_next_indexer_q_norm_rope_quant<__half, float, false>(
        qk_raw, q_norm, pos_ids, q_i8x4, q_sc, k_raw_ring,
        T, rope_theta, eps, raw_ring_mask, fold_scale, stream);
}

void extract_tree_idx_raw_k(
    const __half* qk_raw, float* raw_out, int T, cudaStream_t stream
) {
    if (T <= 0) return;
    fn_extract_tree_idx_raw_k_kernel<<<T, 128, 0, stream>>>(qk_raw, raw_out, T);
}

void idx_pool_dev_pos(
    const float* k_raw_cache, const float* k_norm_w, int32_t* k_blk_i8x4, float* k_blk_sc,
    const int32_t* pos_ids, int T, int max_blocks, float rope_theta, float eps,
    int raw_ring_mask, cudaStream_t stream
) {
    const int max_new_blks = (T + 7) / 4;
    fn_idx_pool_dev_pos_kernel<<<(max_new_blks + 3) / 4, 128, 0, stream>>>(
        k_raw_cache, k_norm_w, k_blk_i8x4, k_blk_sc, pos_ids, T, max_blocks, rope_theta, eps, raw_ring_mask);
}

void idx_score_dev_pos(
    const int32_t* q_i8x4, const float* q_sc, const int32_t* k_blk_i8x4, const float* k_blk_sc,
    const int32_t* pos_ids, float* scores_out, int T, int score_stride, int idx_gx,
    const int32_t* d_prefix_len, cudaStream_t stream
) {
    fn_idx_score_dev_pos_kernel<<<dim3(idx_gx, T), 256, 0, stream>>>(
        q_i8x4, q_sc, k_blk_i8x4, k_blk_sc, pos_ids, scores_out, T, score_stride, d_prefix_len);
}

cudaError_t indexer_score_blocks(
    const int32_t* q_i8x4, const float* q_sc, const int32_t* k_blk_i8x4, const float* k_blk_sc,
    const int32_t* pos_ids, float* scores_out, int T, int nb,
    bool scale_already_folded, cudaStream_t stream
) {
    return kernels::flash_next::flash_next_indexer_score_blocks(
        q_i8x4, q_sc, k_blk_i8x4, k_blk_sc, pos_ids, scores_out,
        T, nb, nullptr, 0, scale_already_folded, stream);
}

cudaError_t indexer_topk_or_identity(
    const float* scores, const int32_t* pos_ids, int32_t* sparse_blks,
    int T, int score_stride, int topk_blk, const int32_t* d_prefix_len, cudaStream_t stream
) {
    return kernels::flash_next::flash_next_indexer_topk_or_identity(
        scores, pos_ids, sparse_blks, T, score_stride, topk_blk, d_prefix_len, stream);
}

cudaError_t qsa_tree_decode_plan(
    const __nv_bfloat16* Q, const __nv_bfloat16* K_tree, const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_k4v4, const float* KV_pages_sc,
    const __half* K_tail, const __half* V_tail, const int32_t* tail_page_ids, int tail_pages,
    const int32_t* page_table, const int32_t* d_anchor_pos, const DFlash2TreePlanPod* plan,
    const int32_t* sblk_ptr, int sblk_stride, const __nv_bfloat16* gate,
    void* ws, __nv_bfloat16* Y, int T, int Hq, int Hkv, int splits, cudaStream_t stream,
    const int32_t* blk_phys_slots,
    const __half2* defect_cb_k, float rope_theta
) {
    return kernels::flash_next::flash_next_qsa_tree_decode_plan<DFlash2TreePlanPod, __half>(
        Q, K_tree, V_tree, KV_pages_k4v4, KV_pages_sc,
        K_tail, V_tail, tail_page_ids, tail_pages, page_table, d_anchor_pos, plan,
        sblk_ptr, sblk_stride, gate, ws, Y, T, Hq, Hkv, splits, stream, blk_phys_slots,
        defect_cb_k, rope_theta);
}

void qsa_k4v4_tail_write_kv(
    const __nv_bfloat16* K, const __nv_bfloat16* V, RollingTailViewPod tail_rw,
    uint8_t* KV_pages_k4v4, float* KV_pages_sc, const int32_t* page_table,
    const int32_t* pos_ids, int T, int Hkv, cudaStream_t stream,
    const __half2* defect_cb_k, float rope_theta
) {
    if (KV_pages_sc == nullptr) {
        kernels::qsa_defect::DefectMainKvLayerDesc desc{defect_cb_k, rope_theta};
        kernels::qsa_defect::launch_qsa_defect_tail_write_kv<256, 64, __half, __nv_bfloat16>(
            K, V, to_tail_rw(tail_rw), reinterpret_cast<uint32_t*>(KV_pages_k4v4), desc,
            page_table, pos_ids, T, Hkv, stream);
        return;
    }
    kernels::qsa_k4v4::launch_qsa_k4v4_tail_write_kv<256, __half, __nv_bfloat16>(
        K, V, to_tail_rw(tail_rw), KV_pages_k4v4, KV_pages_sc, page_table, pos_ids, T, Hkv, stream);
}

void qsa_k4v4_tail_write_kv_uva(
    const __nv_bfloat16* K, const __nv_bfloat16* V, RollingTailViewPod tail_rw,
    uint8_t* d_host_kv_uva, float* d_host_sc_uva,
    const int32_t* pos_ids, int T, int Hkv, cudaStream_t stream,
    const int32_t* d_blk_to_slot, uint8_t* d_hot_kv, float* d_hot_sc
) {
    kernels::qsa_k4v4::launch_qsa_k4v4_tail_write_kv_uva<256, __half, __nv_bfloat16>(
        K, V, to_tail_rw(tail_rw), d_host_kv_uva, d_host_sc_uva,
        pos_ids, T, Hkv, stream, 0, d_blk_to_slot, d_hot_kv, d_hot_sc);
}

void qsa_k4v4_tail_sparse_prefill_tc(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k4v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, int sblk_stride, const __nv_bfloat16* gate,
    __nv_bfloat16* Y, int T, int Hq, int Hkv, cudaStream_t stream,
    const int32_t* blk_phys_slots,
    const __half2* defect_cb_k, float rope_theta
) {
    if (KV_pages_sc == nullptr) {
        kernels::qsa_defect::DefectMainKvLayerDesc desc{defect_cb_k, rope_theta};
        kernels::qsa_defect::launch_qsa_defect_tail_sparse_prefill_tc<256, 64, __half, false>(
            Q, KV_pages_k4v4, desc, to_tail_ro(tail_ro), page_table, pos_ids,
            sparse_blks, sblk_stride, gate, 0, Y, T, Hq, Hkv, stream, 1);
        return;
    }
    kernels::qsa_k4v4::launch_qsa_k4v4_tail_sparse_prefill_tc<256, __half, false>(
        Q, KV_pages_k4v4, KV_pages_sc, to_tail_ro(tail_ro), page_table, pos_ids,
        sparse_blks, sblk_stride, gate, 0, Y, T, Hq, Hkv, stream, 1, blk_phys_slots);
}

void qsa_k4v4_tail_prefill_tc(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k4v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const __nv_bfloat16* gate, __nv_bfloat16* Y, int T, int Hq, int Hkv, cudaStream_t stream,
    const int32_t* blk_phys_slots,
    const __half2* defect_cb_k, float rope_theta
) {
    if (KV_pages_sc == nullptr) {
        kernels::qsa_defect::DefectMainKvLayerDesc desc{defect_cb_k, rope_theta};
        kernels::qsa_defect::launch_qsa_defect_tail_prefill_tc<256, 64, __half, false>(
            Q, KV_pages_k4v4, desc, to_tail_ro(tail_ro), page_table, pos_ids,
            gate, 0, Y, T, Hq, Hkv, stream);
        return;
    }
    kernels::qsa_k4v4::launch_qsa_k4v4_tail_prefill_tc<256, __half, false>(
        Q, KV_pages_k4v4, KV_pages_sc, to_tail_ro(tail_ro), page_table, pos_ids,
        gate, 0, Y, T, Hq, Hkv, stream, blk_phys_slots);
}

void qsa_k4v4_tail_prefill(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k4v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const __nv_bfloat16* gate, __nv_bfloat16* Y, int T, int Hq, int Hkv, cudaStream_t stream,
    const __half2* defect_cb_k, float rope_theta
) {
    if (KV_pages_sc == nullptr) {
        kernels::qsa_defect::DefectMainKvLayerDesc desc{defect_cb_k, rope_theta};
        kernels::qsa_defect::launch_qsa_defect_tail_prefill_tc<256, 64, __half, false>(
            Q, KV_pages_k4v4, desc, to_tail_ro(tail_ro), page_table, pos_ids,
            gate, 0, Y, T, Hq, Hkv, stream);
        return;
    }
    kernels::qsa_k4v4::launch_qsa_k4v4_tail_prefill<256, __half, false>(
        Q, KV_pages_k4v4, KV_pages_sc, to_tail_ro(tail_ro), page_table, pos_ids,
        gate, 0, Y, T, Hq, Hkv, stream);
}

void qsa_k4v4_tail_decode(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k4v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, int sblk_stride, const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o, __nv_bfloat16* Y,
    int T, int Hq, int Hkv, int splits, cudaStream_t stream,
    const int32_t* blk_phys_slots,
    const __half2* defect_cb_k, float rope_theta
) {
    if (KV_pages_sc == nullptr) {
        kernels::qsa_defect::DefectMainKvLayerDesc desc{defect_cb_k, rope_theta};
        kernels::qsa_defect::launch_qsa_defect_tail_decode<256, 64, __half, false>(
            Q, KV_pages_k4v4, desc, to_tail_ro(tail_ro), page_table, pos_ids,
            sparse_blks, sblk_stride, gate, part_m, part_l, part_o, Y, T, Hq, Hkv, splits, stream);
        return;
    }
    kernels::qsa_k4v4::launch_qsa_k4v4_tail_decode<256, __half, false>(
        Q, KV_pages_k4v4, KV_pages_sc, to_tail_ro(tail_ro), page_table, pos_ids,
        sparse_blks, sblk_stride, gate, part_m, part_l, part_o, Y, T, Hq, Hkv, splits, stream,
        /*gate_row_stride=*/0, blk_phys_slots);
}

void qsa_k4v4_tail_sparse_prefill_generic(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k4v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, const __nv_bfloat16* gate, __nv_bfloat16* Y,
    int T, int Hq, int Hkv, float scale, cudaStream_t stream,
    const int32_t* blk_phys_slots,
    const __half2* defect_cb_k, float rope_theta
) {
    if (KV_pages_sc == nullptr) {
        kernels::qsa_defect::DefectMainKvLayerDesc desc{defect_cb_k, rope_theta};
        kernels::qsa_defect::launch_qsa_defect_tail_sparse_prefill_tc<256, 64, __half, false>(
            Q, KV_pages_k4v4, desc, to_tail_ro(tail_ro), page_table, pos_ids,
            sparse_blks, fn_launch::kIdxSlotCap, gate, 0, Y, T, Hq, Hkv, stream, 1, scale);
        return;
    }
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const int threads  = (std::min)(gqa, 8) * 32;
    fn_qsa_k4v4_tail_sparse_prefill_kernel<<<dim3(T * n_hq_grp, Hkv), threads, 0, stream>>>(
        Q, KV_pages_k4v4, KV_pages_sc, to_tail_ro(tail_ro), page_table, pos_ids,
        sparse_blks, gate, Y, T, Hq, Hkv, scale, blk_phys_slots);
}

cudaError_t qsa_compact_tree_all_layers(
    const QsaTreeLayerDescPod* d_descs, const int32_t* page_table,
    const int32_t* win_path, const int32_t* d_n_commit, const int32_t* d_pre_anchor,
    int n_qsa_layers, int Hkv, int tail_pages, int max_idx_blocks, int raw_ring_mask,
    float rope_theta, float eps, int host_n_commit, int host_pre_anchor, cudaStream_t stream
) {
    return kernels::flash_next::flash_next_qsa_compact_tree_all_layers<false, true>(
        reinterpret_cast<const kernels::flash_next::QsaTreeLayerDesc*>(d_descs),
        page_table, win_path, d_n_commit, d_pre_anchor,
        n_qsa_layers, Hkv, tail_pages, max_idx_blocks, raw_ring_mask,
        rope_theta, eps, host_n_commit, host_pre_anchor, stream);
}

// ============================================================================
// E8-2 (`nvfp4` Block-16) & E8-3 (`k6v4` Asymmetric 6b K / 4b V) QSA Launchers
// ============================================================================
void qsa_nvfp4_tail_write_kv(
    const __nv_bfloat16* K, const __nv_bfloat16* V, RollingTailViewPod tail_rw,
    uint8_t* KV_pages_nvfp4, float* KV_pages_sc, const int32_t* page_table,
    const int32_t* pos_ids, int T, int Hkv, cudaStream_t stream
) {
    kernels::flash_next::fn_qsa_scatter_nvfp4<__half, __nv_bfloat16>(
        K, V, tail_rw.K_tail, tail_rw.V_tail, tail_rw.tail_page_ids, tail_rw.tail_pages,
        KV_pages_nvfp4, KV_pages_sc, page_table, pos_ids, T, Hkv, stream);
}

cudaError_t qsa_nvfp4_tail_decode(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_nvfp4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, int sblk_stride, const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o, __nv_bfloat16* Y,
    int T, int Hq, int Hkv, int splits, cudaStream_t stream
) {
    return kernels::flash_next::fn_qsa_decode_nvfp4<__half>(
        Q, KV_pages_nvfp4, KV_pages_sc, tail_ro.K_tail, tail_ro.V_tail, tail_ro.tail_page_ids, tail_ro.tail_pages,
        page_table, pos_ids, sparse_blks, sblk_stride, gate, part_m, part_l, part_o, Y, T, Hq, Hkv, splits, stream);
}

cudaError_t qsa_nvfp4_tail_sparse_prefill(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_nvfp4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, int sblk_stride, const __nv_bfloat16* gate,
    __nv_bfloat16* Y, int T, int Hq, int Hkv, cudaStream_t stream
) {
    return kernels::flash_next::fn_qsa_sparse_prefill_nvfp4<__half>(
        Q, KV_pages_nvfp4, KV_pages_sc, tail_ro.K_tail, tail_ro.V_tail, tail_ro.tail_page_ids, tail_ro.tail_pages,
        page_table, pos_ids, sparse_blks, sblk_stride, gate, Y, T, Hq, Hkv, stream);
}

cudaError_t qsa_nvfp4_tree_decode_plan(
    const __nv_bfloat16* Q, const __nv_bfloat16* K_tree, const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_nvfp4, const float* KV_pages_sc,
    const __half* K_tail, const __half* V_tail, const int32_t* tail_page_ids, int tail_pages,
    const int32_t* page_table, const int32_t* d_anchor_pos, const DFlash2TreePlanPod* plan,
    const int32_t* sblk_ptr, int sblk_stride, const __nv_bfloat16* gate,
    void* ws, __nv_bfloat16* Y, int T, int Hq, int Hkv, int splits, cudaStream_t stream
) {
    return kernels::flash_next::fn_qsa_tree_verify_nvfp4<DFlash2TreePlanPod, __half>(
        Q, K_tree, V_tree, KV_pages_nvfp4, KV_pages_sc, K_tail, V_tail, tail_page_ids, tail_pages,
        page_table, d_anchor_pos, plan, sblk_ptr, sblk_stride, gate, ws, Y, T, Hq, Hkv, splits, stream);
}

cudaError_t qsa_nvfp4_compact_tree_all_layers(
    const QsaTreeLayerDescPod* d_descs, const int32_t* page_table,
    const int32_t* win_path, const int32_t* d_n_commit, const int32_t* d_pre_anchor,
    int n_qsa_layers, int Hkv, int tail_pages, int max_idx_blocks, int raw_ring_mask,
    float rope_theta, float eps, int host_n_commit, int host_pre_anchor, cudaStream_t stream
) {
    return kernels::flash_next::fn_qsa_compact_tree_all_layers_nvfp4<false, true>(
        reinterpret_cast<const kernels::flash_next::QsaTreeLayerDesc*>(d_descs),
        page_table, win_path, d_n_commit, d_pre_anchor,
        n_qsa_layers, Hkv, tail_pages, max_idx_blocks, raw_ring_mask,
        rope_theta, eps, host_n_commit, host_pre_anchor, stream);
}

void qsa_k6v4_tail_write_kv(
    const __nv_bfloat16* K, const __nv_bfloat16* V, RollingTailViewPod tail_rw,
    uint8_t* KV_pages_k6v4, float* KV_pages_sc, const int32_t* page_table,
    const int32_t* pos_ids, int T, int Hkv, cudaStream_t stream
) {
    kernels::flash_next::fn_qsa_scatter_k6v4<__half, __nv_bfloat16>(
        K, V, tail_rw.K_tail, tail_rw.V_tail, tail_rw.tail_page_ids, tail_rw.tail_pages,
        KV_pages_k6v4, KV_pages_sc, page_table, pos_ids, T, Hkv, stream);
}

cudaError_t qsa_k6v4_tail_decode(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k6v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, int sblk_stride, const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o, __nv_bfloat16* Y,
    int T, int Hq, int Hkv, int splits, cudaStream_t stream
) {
    return kernels::flash_next::fn_qsa_decode_k6v4<__half>(
        Q, KV_pages_k6v4, KV_pages_sc, tail_ro.K_tail, tail_ro.V_tail, tail_ro.tail_page_ids, tail_ro.tail_pages,
        page_table, pos_ids, sparse_blks, sblk_stride, gate, part_m, part_l, part_o, Y, T, Hq, Hkv, splits, stream);
}

cudaError_t qsa_k6v4_tail_sparse_prefill(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k6v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, int sblk_stride, const __nv_bfloat16* gate,
    __nv_bfloat16* Y, int T, int Hq, int Hkv, cudaStream_t stream
) {
    return kernels::flash_next::fn_qsa_sparse_prefill_k6v4<__half>(
        Q, KV_pages_k6v4, KV_pages_sc, tail_ro.K_tail, tail_ro.V_tail, tail_ro.tail_page_ids, tail_ro.tail_pages,
        page_table, pos_ids, sparse_blks, sblk_stride, gate, Y, T, Hq, Hkv, stream);
}

cudaError_t qsa_k6v4_tree_decode_plan(
    const __nv_bfloat16* Q, const __nv_bfloat16* K_tree, const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_k6v4, const float* KV_pages_sc,
    const __half* K_tail, const __half* V_tail, const int32_t* tail_page_ids, int tail_pages,
    const int32_t* page_table, const int32_t* d_anchor_pos, const DFlash2TreePlanPod* plan,
    const int32_t* sblk_ptr, int sblk_stride, const __nv_bfloat16* gate,
    void* ws, __nv_bfloat16* Y, int T, int Hq, int Hkv, int splits, cudaStream_t stream
) {
    return kernels::flash_next::fn_qsa_tree_verify_k6v4<DFlash2TreePlanPod, __half>(
        Q, K_tree, V_tree, KV_pages_k6v4, KV_pages_sc, K_tail, V_tail, tail_page_ids, tail_pages,
        page_table, d_anchor_pos, plan, sblk_ptr, sblk_stride, gate, ws, Y, T, Hq, Hkv, splits, stream);
}

cudaError_t qsa_k6v4_compact_tree_all_layers(
    const QsaTreeLayerDescPod* d_descs, const int32_t* page_table,
    const int32_t* win_path, const int32_t* d_n_commit, const int32_t* d_pre_anchor,
    int n_qsa_layers, int Hkv, int tail_pages, int max_idx_blocks, int raw_ring_mask,
    float rope_theta, float eps, int host_n_commit, int host_pre_anchor, cudaStream_t stream
) {
    return kernels::flash_next::fn_qsa_compact_tree_all_layers_k6v4<false, true>(
        reinterpret_cast<const kernels::flash_next::QsaTreeLayerDesc*>(d_descs),
        page_table, win_path, d_n_commit, d_pre_anchor,
        n_qsa_layers, Hkv, tail_pages, max_idx_blocks, raw_ring_mask,
        rope_theta, eps, host_n_commit, host_pre_anchor, stream);
}

void qsa_k_raw_tail_xfer(
    float* k_raw_ring, float* packed_rem, int start_pos, int rem_cnt,
    int raw_ring_mask, bool to_ring, cudaStream_t stream
) {
    if (rem_cnt <= 0) return;
    fn_qsa_k_raw_tail_xfer_kernel<<<rem_cnt, 128, 0, stream>>>(
        k_raw_ring, packed_rem, start_pos, rem_cnt, raw_ring_mask, to_ring);
}

// ============================================================================
// MoE & Shared Expert Helpers
// ============================================================================
void swiglu_half(
    const __half* gate, const __half* up, __half* out, int N_elems, cudaStream_t stream
) {
    fn_swiglu_half_kernel<<<((N_elems + 1) / 2 + 255) / 256, 256, 0, stream>>>(
        gate, up, out, N_elems);
}

void shared_expert_gate_scale(
    const __half* X_in, const __half* W_gate, __half* Y_sh, int T, int H, cudaStream_t stream
) {
    fn_shared_expert_gate_scale_kernel<<<T, 256, 0, stream>>>(X_in, W_gate, Y_sh, T, H);
}

void moe_csr_reduce(
    const __half* Y_down, const int32_t* tok_slot_map, const float* raw_w,
    __half* Y_moe, int T, int H, int K, cudaStream_t stream
) {
    if (T <= 0 || H <= 0 || K <= 0) return;
    const int grid_y = (T < 65535) ? T : 65535;
    if (fn_ops_moe_reduce_vec8_enabled() && (H & 7) == 0 && K <= 16 &&
        ((reinterpret_cast<uintptr_t>(Y_down) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(Y_moe) & 15u) == 0u)) {
        fn_moe_csr_reduce_vec8_kernel<false><<<dim3((H / 8 + 255) / 256, grid_y), 256, 0, stream>>>(
            Y_down, tok_slot_map, raw_w, Y_moe, T, H, K, nullptr);
        return;
    }
    fn_moe_csr_reduce_kernel<false><<<dim3((H / 2 + 255) / 256, grid_y), 256, 0, stream>>>(
        Y_down, tok_slot_map, raw_w, Y_moe, T, H, K, nullptr);
}

void moe_csr_reduce_active(
    const __half* Y_down, const int32_t* tok_slot_map, const float* raw_w,
    __half* Y_moe, int T, int H, int K, const int32_t* d_active_T, cudaStream_t stream
) {
    if (d_active_T == nullptr) {
        moe_csr_reduce(Y_down, tok_slot_map, raw_w, Y_moe, T, H, K, stream);
        return;
    }
    if (T <= 0 || H <= 0 || K <= 0) return;
    const int grid_y = (T < 65535) ? T : 65535;
    if (fn_ops_moe_reduce_vec8_enabled() && (H & 7) == 0 && K <= 16 &&
        ((reinterpret_cast<uintptr_t>(Y_down) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(Y_moe) & 15u) == 0u)) {
        fn_moe_csr_reduce_vec8_kernel<true><<<dim3((H / 8 + 255) / 256, grid_y), 256, 0, stream>>>(
            Y_down, tok_slot_map, raw_w, Y_moe, T, H, K, d_active_T);
        return;
    }
    fn_moe_csr_reduce_kernel<true><<<dim3((H / 2 + 255) / 256, grid_y), 256, 0, stream>>>(
        Y_down, tok_slot_map, raw_w, Y_moe, T, H, K, d_active_T);
}

// ============================================================================
// Sampler & WHILE / SPEC_WHILE Launchers
// ============================================================================
void sample_logits(
    const float* logits, const int32_t* token_counts, const SampleParamsDevice* d_sp,
    const int32_t* d_use_pen, const int32_t* d_pos_ids,
    float* d_blk_val, int32_t* d_blk_idx, int32_t* d_out_tok,
    volatile int32_t* d_mapped_out_tok, int T, int V, bool greedy, cudaStream_t stream
) {
    if (T <= 0) return;
    if (greedy) {
        const int n_blks = (std::min)(256, (V + 255) / 256);
        fn_argmax_stage1_kernel<<<dim3(n_blks, T), 256, 0, stream>>>(
            logits, token_counts, d_sp, d_use_pen, d_blk_val, d_blk_idx, T, V, n_blks);
        fn_argmax_stage2_kernel<<<T, 256, 0, stream>>>(
            d_blk_val, d_blk_idx, d_out_tok, d_mapped_out_tok, T, n_blks);
    } else {
        fn_sample_topk_kernel<<<T, 256, 0, stream>>>(
            logits, token_counts, d_sp, d_use_pen, d_pos_ids, d_out_tok, d_mapped_out_tok, T, V);
    }
}

void gpu_top_logprobs(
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
    kernels::launch_gpu_top_logprobs(
        d_logits, d_row_indices, d_chosen_ids, d_top_ks, d_out,
        n_rows, vocab_size, row_stride, uniform_top_k, stream);
}

void apply_token_bitmask(
    float* d_logits,
    const uint32_t* d_bitmask,
    int vocab_size,
    cudaStream_t stream
) {
    kernels::launch_apply_token_bitmask(d_logits, d_bitmask, vocab_size, stream);
}

void apply_token_bitmask_batch(
    float* d_logits,
    const uint32_t* d_bitmasks,
    int n_rows,
    int vocab_size,
    size_t logit_row_stride,
    size_t mask_row_stride_words,
    const uint8_t* d_row_active,
    cudaStream_t stream
) {
    kernels::launch_apply_token_bitmask_batch(
        d_logits, d_bitmasks, n_rows, vocab_size,
        logit_row_stride, mask_row_stride_words, d_row_active, stream);
}

void record_tokens(
    const int32_t* toks, int32_t* counts, int T, int V, cudaStream_t stream
) {
    fn_record_tokens_kernel<<<1, 32, 0, stream>>>(toks, counts, T, V);
}

void set_verify_pos(
    const int32_t* d_anchor_pos, int32_t* d_pos_ids, int B, cudaStream_t stream
) {
    fn_set_verify_pos_kernel<<<1, 32, 0, stream>>>(d_anchor_pos, d_pos_ids, B);
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
void set_idx_cond_handles(
    const int32_t* d_pos_ids, int T, int idx_budget, IdxCondHandleArray handles, cudaStream_t stream,
    int stride_s, const int32_t* d_step_idx
) {
    fn_set_idx_cond_handles_kernel<<<1, 32, 0, stream>>>(d_pos_ids, T, idx_budget, handles, stride_s, d_step_idx);
}

void while_init(
    WhileControlDevice* d_ctrl, SampleParamsDevice* d_sp,
    int32_t* d_tok_in, int32_t* d_pos_ids, int32_t* d_token_counts, PleHistDevice* d_ple_hist,
    SampleParamsDevice sp_val, WhileControlDevice ctrl_val,
    int32_t init_tok, int32_t init_pos, int32_t hist_prev1, int32_t hist_prev2,
    uint32_t init_req_seq, cudaStream_t stream,
    PleServiceMappedIO* d_ple_io_early
) {
    fn_while_init_kernel<<<1, 32, 0, stream>>>(
        d_ctrl, d_sp, d_tok_in, d_pos_ids, d_token_counts, d_ple_hist, d_ple_io_early,
        sp_val, ctrl_val, init_tok, init_pos, hist_prev1, hist_prev2, init_req_seq);
}

void while_epilogue(
    const int32_t* d_out_tok, int32_t* d_tok_in, int32_t* d_pos_ids,
    int32_t* d_token_counts, PleHistDevice* d_ple_hist, WhileControlDevice* d_ctrl,
    volatile int32_t* mapped_ring, const volatile int32_t* host_cancel,
    cudaGraphConditionalHandle while_handle, cudaStream_t stream,
    PleServiceMappedIO* d_ple_io_early
) {
    fn_while_epilogue_kernel<<<1, 32, 0, stream>>>(
        d_out_tok, d_tok_in, d_pos_ids, d_token_counts, d_ple_hist, d_ple_io_early,
        d_ctrl, mapped_ring, host_cancel, while_handle);
}

void spec_while_init(
    SpecWhileControlDevice* d_ctrl, SampleParamsDevice* d_sp,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos, int32_t* d_use_pen,
    float* d_draft_temp, uint64_t* d_draft_seed, float* d_tree_tau,
    PleHistDevice* d_ple_hist, PleServiceMappedIO* d_ple_io_split_root,
    SampleParamsDevice sp_val, SpecWhileControlDevice ctrl_val,
    float draft_temp, uint64_t draft_seed, float tree_tau,
    int32_t hist_prev1, int32_t hist_prev2, uint32_t init_req_seq, uint32_t init_root_req_seq,
    cudaStream_t stream
) {
    fn_spec_while_init_kernel<<<1, 32, 0, stream>>>(
        d_ctrl, d_sp, d_anchor_tok, d_anchor_pos, d_use_pen,
        d_draft_temp, d_draft_seed, d_tree_tau, d_ple_hist, d_ple_io_split_root,
        sp_val, ctrl_val, draft_temp, draft_seed, tree_tau,
        hist_prev1, hist_prev2, init_req_seq, init_root_req_seq);
}

void linear_spec_while_epilogue(
    const int32_t* d_draft_tok, const int32_t* d_out_tok,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos,
    PleHistDevice* d_ple_hist, PleServiceMappedIO* d_ple_io_split_root,
    SpecWhileControlDevice* d_ctrl, SpecWhileMappedIO* d_io,
    cudaGraphConditionalHandle while_handle, bool is_while, cudaStream_t stream
) {
    fn_linear_spec_while_epilogue_kernel<<<1, 32, 0, stream>>>(
        d_draft_tok, d_out_tok, d_anchor_tok, d_anchor_pos,
        d_ple_hist, d_ple_io_split_root, d_ctrl, d_io, while_handle, is_while);
}
#endif

// ============================================================================
// __CUDACC__-Guarded Loader & PLE Store Bridge
// ============================================================================
void bulk_upload_optc_tensors(
    const void* optc_reader_ptr,
    const BulkUploadJobPod* jobs,
    size_t n_jobs,
    bool verify_checksum,
    cudaStream_t stream
) {
    if (!optc_reader_ptr || !jobs || n_jobs == 0) return;
    const auto& rd = *reinterpret_cast<const OptcReader*>(optc_reader_ptr);
    std::vector<OptcTensorUploadJob> v;
    v.reserve(n_jobs);
    for (size_t i = 0; i < n_jobs; ++i) {
        v.push_back(OptcTensorUploadJob{
            jobs[i].data_offset, jobs[i].nbytes, jobs[i].dst,
            jobs[i].fnv1a_64, jobs[i].name ? std::string(jobs[i].name) : std::string()});
    }
    OptcCudaBulkUploader::upload_all(rd, std::move(v), verify_checksum, stream);
}

struct FastBootHandle {
#if defined(_WIN32)
    fast_boot::OverlappedJaneBootLoader loader;
#endif
};

FastBootHandle* fast_boot_create() {
    return new FastBootHandle();
}

void fast_boot_destroy(FastBootHandle* h) noexcept {
    delete h;
}

void fast_boot_start_preread(FastBootHandle* h, const FastBootSegPod* segs, size_t n_segs) {
#if defined(_WIN32)
    if (!h || !segs || n_segs == 0) return;
    std::vector<fast_boot::FastLoadSegment> v;
    v.reserve(n_segs);
    for (size_t i = 0; i < n_segs; ++i) {
        v.push_back(fast_boot::FastLoadSegment{
            segs[i].path ? std::string(segs[i].path) : std::string(),
            segs[i].file_start, segs[i].file_end, nullptr});
    }
    h->loader.start_preread(std::move(v));
#else
    (void)h; (void)segs; (void)n_segs;
#endif
}

void fast_boot_start_streaming_async(FastBootHandle* h, uint8_t* const* d_dsts, size_t n_dsts) {
#if defined(_WIN32)
    if (!h || !d_dsts || n_dsts == 0) return;
    std::vector<uint8_t*> v(d_dsts, d_dsts + n_dsts);
    h->loader.start_streaming_async(v);
#else
    (void)h; (void)d_dsts; (void)n_dsts;
#endif
}

void fast_boot_wait_streaming(FastBootHandle* h) {
#if defined(_WIN32)
    if (!h) return;
    (void)h->loader.wait_streaming();
#else
    (void)h;
#endif
}

fast_boot::FastBootStats fast_boot_wait_streaming_stats(FastBootHandle* h, bool defer_cleanup_async) {
    fast_boot::FastBootStats st{};
#if defined(_WIN32)
    if (!h) return st;
    return h->loader.wait_streaming(defer_cleanup_async);
#else
    (void)h; (void)defer_cleanup_async;
    return st;
#endif
}

// PR #64 FN-2: Lightweight lock-free/seqlock 256 MB 6-way CLOCK/LRU RAM hot-cache for `ng3` PLE rows (62 B/row).
//   - Wait-free optimistic seqlock reads (zero mutex contention -> <5 us for 128 rows B=8 / <1 us for 16 rows T=1!).
//   - Strictly honors Dead-End #33 (zero changes to 6-thread NVMe io_spin_us=2000 / prefetcher spin_us=2000).
class FnNg3RamHotCache {
public:
    static constexpr size_t   kWays      = 6;
    static constexpr size_t   kRowBytes  = kOpNg3RowBytes; // 62 B
    static constexpr uint64_t kEmptyTag  = ~uint64_t{0};

    struct alignas(64) SetMeta {
        std::atomic<uint32_t> seq{0u};
        std::atomic<uint8_t>  ref_bits{0u};
        uint8_t               hand = 0u;
        uint16_t              pad  = 0u;
        std::atomic<uint64_t> tags[kWays];
        SetMeta() noexcept {
            for (size_t w = 0; w < kWays; ++w) tags[w].store(kEmptyTag, std::memory_order_relaxed);
        }
    };
    struct alignas(64) SetData {
        std::atomic<uint64_t> rows[kWays][8];
    };
    static_assert(sizeof(SetMeta) == 64, "SetMeta must fit in 1 cache line");
    static_assert(sizeof(SetData) == 384, "SetData must be 6 cache lines");

    void init(size_t budget_bytes) {
        reset();
        constexpr size_t kSetBytes = sizeof(SetMeta) + sizeof(SetData); // 448 B
        if (budget_bytes < (16ULL << 20)) return;
        const size_t max_sets = budget_bytes / kSetBytes;
        size_t n_sets = 1ULL;
        while ((n_sets << 1) <= max_sets) n_sets <<= 1;
        if (n_sets < 1024ULL) return;
        try {
            meta_ = std::make_unique<SetMeta[]>(n_sets);
            data_ = std::make_unique<SetData[]>(n_sets);
            set_mask_ = n_sets - 1ULL;
            enabled_  = true;
        } catch (...) {
            reset();
        }
    }

    void reset() noexcept {
        enabled_  = false;
        set_mask_ = 0ULL;
        meta_.reset();
        data_.reset();
    }

    bool enabled() const noexcept { return enabled_; }

    inline bool lookup(uint64_t rid, uint8_t* dst62) const noexcept {
        if (!enabled_ || rid == kEmptyTag) return false;
        const size_t si = set_index(rid);
        SetMeta& m = meta_[si];
        const SetData& d = data_[si];
        for (;;) {
            const uint32_t s0 = m.seq.load(std::memory_order_acquire);
            if ((s0 & 1u) != 0u) {
                fn_cpu_pause();
                continue;
            }
            int hit_w = -1;
            for (size_t w = 0; w < kWays; ++w) {
                if (m.tags[w].load(std::memory_order_relaxed) == rid) {
                    hit_w = static_cast<int>(w);
                    break;
                }
            }
            if (hit_w >= 0) {
                uint64_t tmp[8];
                for (size_t i = 0; i < 8; ++i) {
                    tmp[i] = d.rows[hit_w][i].load(std::memory_order_relaxed);
                }
                std::memcpy(dst62, tmp, kRowBytes);
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (m.seq.load(std::memory_order_relaxed) == s0) {
                if (hit_w >= 0) {
                    const uint8_t bit = static_cast<uint8_t>(1u << hit_w);
                    if ((m.ref_bits.load(std::memory_order_relaxed) & bit) == 0u) {
                        m.ref_bits.fetch_or(bit, std::memory_order_relaxed);
                    }
                    return true;
                }
                return false;
            }
        }
    }

    inline void insert(uint64_t rid, const uint8_t* src62) noexcept {
        if (!enabled_ || rid == kEmptyTag) return;
        const size_t si = set_index(rid);
        SetMeta& m = meta_[si];
        SetData& d = data_[si];

        // Acquire per-set seqlock (even -> odd)
        uint32_t s = m.seq.load(std::memory_order_relaxed);
        for (;;) {
            if ((s & 1u) != 0u) {
                fn_cpu_pause();
                s = m.seq.load(std::memory_order_relaxed);
                continue;
            }
            if (m.seq.compare_exchange_weak(s, s + 1u, std::memory_order_acquire, std::memory_order_relaxed)) {
                break;
            }
        }

        // Check duplicate or empty way first
        int target = -1;
        for (size_t w = 0; w < kWays; ++w) {
            const uint64_t tw = m.tags[w].load(std::memory_order_relaxed);
            if (tw == rid) {
                const uint8_t bit = static_cast<uint8_t>(1u << w);
                m.ref_bits.fetch_or(bit, std::memory_order_relaxed);
                m.seq.store(s + 2u, std::memory_order_release);
                return;
            }
            if (target < 0 && tw == kEmptyTag) {
                target = static_cast<int>(w);
            }
        }

        // CLOCK eviction across 6 ways
        if (target < 0) {
            uint8_t refs = m.ref_bits.load(std::memory_order_relaxed);
            uint8_t h = m.hand;
            for (int iter = 0; iter < static_cast<int>(kWays * 2); ++iter) {
                const uint8_t bit = static_cast<uint8_t>(1u << h);
                if ((refs & bit) == 0u) {
                    target = static_cast<int>(h);
                    m.hand = static_cast<uint8_t>((h + 1u < kWays) ? (h + 1u) : 0u);
                    break;
                }
                refs = static_cast<uint8_t>(refs & ~bit);
                h = static_cast<uint8_t>((h + 1u < kWays) ? (h + 1u) : 0u);
            }
            if (target < 0) {
                target = static_cast<int>(m.hand);
                m.hand = static_cast<uint8_t>((m.hand + 1u < kWays) ? (m.hand + 1u) : 0u);
            }
            m.ref_bits.store(refs, std::memory_order_relaxed);
        }

        m.tags[target].store(rid, std::memory_order_relaxed);
        uint64_t tmp[8] = {};
        std::memcpy(tmp, src62, kRowBytes);
        for (size_t i = 0; i < 8; ++i) {
            d.rows[target][i].store(tmp[i], std::memory_order_relaxed);
        }
        m.ref_bits.fetch_or(static_cast<uint8_t>(1u << target), std::memory_order_relaxed);
        m.seq.store(s + 2u, std::memory_order_release);
    }

private:
    static inline uint64_t mix64(uint64_t x) noexcept {
        x *= 0x9E3779B97F4A7C15ULL;
        x ^= (x >> 30);
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= (x >> 27);
        x *= 0x94D049BB133111EBULL;
        x ^= (x >> 31);
        return x;
    }
    inline size_t set_index(uint64_t rid) const noexcept {
        return static_cast<size_t>(mix64(rid) & set_mask_);
    }

    bool                       enabled_  = false;
    size_t                     set_mask_ = 0ULL;
    std::unique_ptr<SetMeta[]> meta_;
    std::unique_ptr<SetData[]> data_;
};

struct PleStoreHandle {
    HostPleStore              store;
    DirectNvmeAsyncPrefetcher prefetcher;
    bool                      prefetcher_running = false;
    FnNg3RamHotCache          hot_cache;
    uint64_t                  last_async_ticket  = 0ULL;
    bool                      has_pending_root   = false;
    uint64_t                  pending_root_rids[16] = {};
    const uint16_t*           pending_root_dst   = nullptr;
    std::vector<uint64_t>     row_ids_host;
    std::vector<uint8_t>      fallback_staging;
};

static inline void ple_hot_drain_and_warm_pending(PleStoreHandle* h) {
    if (!h) return;
    if (h->last_async_ticket != 0ULL && h->prefetcher_running) {
        h->prefetcher.wait_ticket(h->last_async_ticket);
        h->last_async_ticket = 0ULL;
    }
    if (h->has_pending_root) {
        if (h->hot_cache.enabled() && h->pending_root_dst != nullptr) {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(h->pending_root_dst);
            for (int i = 0; i < 16; ++i) {
                h->hot_cache.insert(h->pending_root_rids[i], src + static_cast<size_t>(i) * kOpNg3RowBytes);
            }
        }
        h->has_pending_root = false;
        h->pending_root_dst = nullptr;
    }
}

static inline void ple_hot_fetch_rows(
    PleStoreHandle* h, const uint64_t* row_ids, int n_rows, uint8_t* dst_bytes
) {
    uint64_t miss_rids[kMaxSpecCap * 16];
    int      miss_pos[kMaxSpecCap * 16];
    int      n_miss = 0;
    const bool has_zipf_tier = h->store.nvme_store().has_zipf_hot_tier();
    const auto& zipf_tier    = h->store.nvme_store().zipf_hot_tier();
    uint64_t zipf_hits = 0;
    for (int i = 0; i < n_rows; ++i) {
        uint8_t* dst_i = dst_bytes + static_cast<size_t>(i) * kOpNg3RowBytes;
        if (has_zipf_tier && zipf_tier.lookup_and_copy(row_ids[i], dst_i)) {
            ++zipf_hits;
            continue;
        }
        if (!h->hot_cache.lookup(row_ids[i], dst_i)) {
            miss_rids[n_miss] = row_ids[i];
            miss_pos[n_miss]  = i;
            ++n_miss;
        }
    }
    if (has_zipf_tier) {
        if (zipf_hits > 0) h->store.nvme_store().note_hot_tier_hits(zipf_hits);
        const uint64_t zipf_misses = static_cast<uint64_t>(n_rows) - zipf_hits;
        if (zipf_misses > 0) h->store.nvme_store().note_hot_tier_misses(zipf_misses);
    }
    if (n_miss == 0) return;

    uint8_t miss_buf[kMaxSpecCap * 16 * kOpNg3RowBytes];
    if (has_zipf_tier) {
        h->store.fetch_rows_skip_hot_tier(miss_rids, n_miss, miss_buf);
    } else {
        h->store.fetch_rows(miss_rids, n_miss, miss_buf);
    }
    for (int m = 0; m < n_miss; ++m) {
        const uint8_t* row_src = miss_buf + static_cast<size_t>(m) * kOpNg3RowBytes;
        std::memcpy(dst_bytes + static_cast<size_t>(miss_pos[m]) * kOpNg3RowBytes, row_src, kOpNg3RowBytes);
        h->hot_cache.insert(miss_rids[m], row_src);
    }
}

static inline int ple_build_tree_row_ids(
    const PleHashParams& hp, const int32_t* toks, const int32_t* parent_idx,
    int T, int start_idx, const PleNgramHistory& ph, uint64_t* row_ids
) {
    int out_r = 0;
    for (int u = start_idx; u < T; ++u) {
        const int p1 = (parent_idx != nullptr) ? parent_idx[u] : (u - 1);
        if (p1 < -1 || p1 >= u) {
            throw std::invalid_argument("ple_build_tree_row_ids: invalid parent_idx topology");
        }
        const int p2 = (p1 < 0) ? -1 : ((parent_idx != nullptr) ? parent_idx[p1] : (p1 - 1));
        if (p1 >= 0 && (p2 < -1 || p2 >= p1)) {
            throw std::invalid_argument("ple_build_tree_row_ids: invalid grandparent topology");
        }
        const int32_t prev1 = (p1 < 0) ? ph.prev1 : toks[p1];
        const int32_t prev2 = (p1 < 0) ? ph.prev2 : ((p2 < 0) ? ph.prev1 : toks[p2]);
        const PleNgramHistory nh{prev1, prev2};
        ple_ngram_row_ids_euclid(hp, &toks[u], 1, nh, row_ids + static_cast<size_t>(out_r));
        out_r += 16;
    }
    return out_r;
}

PleStoreHandle* ple_store_create() {
    return new PleStoreHandle();
}

void ple_store_destroy(PleStoreHandle* h) noexcept {
    if (!h) return;
    h->store.stop_background_warm();
    if (h->prefetcher_running) {
        h->prefetcher.stop();
        h->prefetcher_running = false;
    }
    h->hot_cache.reset();
    delete h;
}

bool ple_store_open_ng3(
    PleStoreHandle* h, const char* ple_path, size_t max_cache_bytes,
    size_t staging_max_rows, bool start_async_prefetcher,
    const char* ple_hot_path, bool ple_hot_explicit
) {
    size_t probed_hot_bytes = 0;
    bool use_hot_file = (ple_hot_path != nullptr && ple_hot_path[0] != '\0');
    if (use_hot_file) {
        try {
            // Read backing NG3 header unbuffered (zero NTFS CcCache!) & verify CRC before shrinking dyn_cache_bytes!
            PleHashParams backing_p{};
            bool have_backing_p = false;
            {
                uint8_t rh[512] = {};
                bool got_hdr = PleZipfHotTable::read_raw_512_unbuffered(std::string(ple_path), rh, nullptr);
                if (!got_hdr) {
                    std::ifstream bf(ple_path, std::ios::binary);
                    got_hdr = static_cast<bool>(bf && bf.read(reinterpret_cast<char*>(rh), sizeof(rh)));
                }
                if (got_hdr) {
                    if (std::memcmp(rh, kOpNg3Magic, 8) == 0) {
                        OpNg3Header nh{};
                        std::memcpy(&nh, rh, sizeof(nh));
                        const uint64_t crc = ple_fnv1a_64(&nh, offsetof(OpNg3Header, header_crc_fnv1a));
                        if (nh.version == kOpNg3Version && nh.header_crc_fnv1a == crc) {
                            backing_p.eos = nh.eos_token_id;
                            backing_p.total_rows = nh.total_rows;
                            for (int i = 0; i < 3; ++i) backing_p.multipliers[i] = nh.multipliers[i];
                            for (int k = 0; k < kPleNgramHeads; ++k) {
                                backing_p.head_sizes[k] = nh.head_sizes[k];
                                backing_p.head_offsets[k] = nh.head_offsets[k];
                            }
                            backing_p.valid = true;
                            have_backing_p = true;
                        }
                    } else if (std::memcmp(rh, kOpPleNg3MagicV1, 8) == 0) {
                        OpPleNg3HeaderV1 nh{};
                        std::memcpy(&nh, rh, sizeof(nh));
                        const uint64_t crc = ple_fnv1a_64(&nh, offsetof(OpPleNg3HeaderV1, header_crc_fnv1a));
                        if (nh.version == kOpNg3Version && nh.header_crc_fnv1a == crc) {
                            backing_p.eos = nh.eos_token_id;
                            backing_p.total_rows = nh.total_rows;
                            for (int i = 0; i < 3; ++i) backing_p.multipliers[i] = nh.multipliers[i];
                            for (int k = 0; k < kPleNgramHeads; ++k) {
                                backing_p.head_sizes[k] = nh.head_sizes[k];
                                backing_p.head_offsets[k] = nh.head_offsets[k];
                            }
                            backing_p.valid = true;
                            have_backing_p = true;
                        }
                    }
                }
            }
            (void)PleZipfHotTable::probe_header(
                std::string(ple_hot_path),
                &probed_hot_bytes,
                have_backing_p ? &backing_p : nullptr,
                kOpNg3RowBytes,
                /*expected_euclid=*/1);
            // Skip auto-discovered sidecar if it would exceed total max_cache_bytes budget (unless explicit!)
            if (!ple_hot_explicit && max_cache_bytes > 0 && max_cache_bytes < (19500ULL << 20) &&
                probed_hot_bytes > max_cache_bytes) {
                std::fprintf(stderr,
                    "[FlashNext] Skipping auto-discovered PLE hot tier '%s' (%.1f MiB > budget %.1f MiB; pass --ple-hot-file to force)\n",
                    ple_hot_path,
                    static_cast<double>(probed_hot_bytes) / 1048576.0,
                    static_cast<double>(max_cache_bytes) / 1048576.0);
                use_hot_file = false;
                probed_hot_bytes = 0;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[FlashNext] Warning: ignoring PLE hot tier '%s' (probe failed): %s\n",
                         ple_hot_path, ex.what());
            use_hot_file = false;
            probed_hot_bytes = 0;
        }
    }

    // Reserve RAM for the contiguous Zipf-Hot Tier inside max_cache_bytes (keeping >= 64 MiB for dynamic CLOCK)
    size_t dyn_cache_bytes = max_cache_bytes;
    if (use_hot_file && probed_hot_bytes > 0 && max_cache_bytes < (19500ULL << 20)) {
        const size_t min_dyn = std::min<size_t>(max_cache_bytes, 64ULL << 20);
        dyn_cache_bytes = (max_cache_bytes > probed_hot_bytes + min_dyn)
            ? (max_cache_bytes - probed_hot_bytes)
            : min_dyn;
    }

    DirectNvmeCacheConfig dcfg{};
    dcfg.max_cache_bytes        = dyn_cache_bytes;
    dcfg.row_bytes              = kOpNg3RowBytes; // 62 B/row
    dcfg.io_queue_depth         = 128;
    dcfg.io_submit_threads      = 6;
    dcfg.io_min_parallel_reads  = 16;
    dcfg.io_spin_us             = 2000;
    dcfg.use_compact_32bit_keys = true;
    dcfg.staging_max_rows       = staging_max_rows;
    dcfg.use_direct_io          = true;
    dcfg.strict_direct_io       = false;

    h->store.open_ng3_direct_nvme(std::string(ple_path), dcfg, nullptr);
    if (use_hot_file && !h->store.is_ram_resident()) {
        try {
            h->store.load_zipf_hot_tier(std::string(ple_hot_path));
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[FlashNext] Warning: ignoring PLE hot tier '%s': %s\n", ple_hot_path, ex.what());
            if (dyn_cache_bytes < max_cache_bytes) {
                dcfg.max_cache_bytes = max_cache_bytes;
                dyn_cache_bytes = max_cache_bytes;
                h->store.open_ng3_direct_nvme(std::string(ple_path), dcfg, nullptr);
            }
        }
    }
    if (start_async_prefetcher) {
        DirectNvmeAsyncPrefetcher::Config pcfg{};
        pcfg.spin_us          = 2000;
        pcfg.elevate_priority = true;
        pcfg.use_euclid_mod   = true;
        h->store.start_async_prefetcher(h->prefetcher, pcfg);
        h->prefetcher_running = h->prefetcher.is_running();
    }
    // PR #64 FN-2: Initialize lightweight 256 MB RAM LRU/CLOCK hot-cache when in Direct NVMe mode!
    h->hot_cache.reset();
    if (fn_ops_ple_hot_cache_enabled() && !h->store.is_ram_resident()) {
        const size_t cfg_bytes = static_cast<size_t>(fn_ops_ple_hot_cache_mb()) << 20;
        size_t budget = cfg_bytes;
        if (dyn_cache_bytes > 0 && dyn_cache_bytes < (32ULL << 20)) {
            budget = 0ULL;
        } else if (dyn_cache_bytes > 0 && budget > dyn_cache_bytes) {
            budget = dyn_cache_bytes;
        }
        if (budget >= (16ULL << 20)) {
            h->hot_cache.init(budget);
        }
    }
    h->last_async_ticket = 0ULL;
    h->has_pending_root  = false;
    h->pending_root_dst  = nullptr;
    h->row_ids_host.resize(staging_max_rows);
    return h->prefetcher_running;
}

bool ple_store_has_hot_tier(const PleStoreHandle* h) noexcept {
    return h != nullptr && h->store.nvme_store().has_zipf_hot_tier();
}

void ple_store_stop(PleStoreHandle* h) noexcept {
    if (!h) return;
    h->store.stop_background_warm();
    if (h->prefetcher_running) {
        h->prefetcher.stop();
        h->prefetcher_running = false;
    }
    h->last_async_ticket = 0ULL;
    h->has_pending_root  = false;
    h->pending_root_dst  = nullptr;
}

bool ple_store_is_ram_resident(const PleStoreHandle* h) noexcept {
    return h != nullptr && h->store.is_ram_resident();
}

int32_t ple_store_eos(const PleStoreHandle* h) noexcept {
    return h ? h->store.params().eos : 0;
}

PleCacheStatsPod ple_store_stats(const PleStoreHandle* h) noexcept {
    PleCacheStatsPod out{};
    if (!h) return out;
    const auto st = h->store.nvme_cache_stats();
    out.hit_rate              = st.hit_rate();
    out.cache_allocated_bytes = st.cache_allocated_bytes + st.hot_tier_bytes;
    out.hot_tier_active       = st.hot_tier_active;
    out.hot_tier_rows         = st.hot_tier_rows;
    out.hot_tier_bytes        = st.hot_tier_bytes;
    out.hot_tier_load_ms      = st.hot_tier_load_ms;
    out.hot_tier_hit_rate     = st.hot_tier_hit_rate();
    out.nvme_read_ops         = st.nvme_read_ops;
    out.nvme_bytes_read       = st.nvme_bytes_read;
    out.lookups               = st.lookups;
    return out;
}

size_t ple_store_cache_capacity_rows(const PleStoreHandle* h) noexcept {
    return h ? h->store.nvme_store().cache_capacity_rows() : 0ULL;
}

void ple_store_start_bg_warm(
    PleStoreHandle* h, const int32_t* hot_toks, size_t n_toks,
    const int32_t* hot_prev, size_t n_prev, uint64_t max_rows, bool pin_hot
) {
    if (!h) return;
    std::vector<int32_t> vt;
    if (hot_toks != nullptr && n_toks > 0) vt.assign(hot_toks, hot_toks + n_toks);
    std::vector<int32_t> vp;
    if (hot_prev != nullptr && n_prev > 0) vp.assign(hot_prev, hot_prev + n_prev);
    const uint8_t init_ref = pin_hot ? DirectNvmePleStore::kPinnedClockRef : uint8_t{2};
    h->store.start_background_warm_vocab_unigrams(
        std::move(vt), std::move(vp),
        /*use_euclid_mod=*/true, init_ref, max_rows);
}

uint64_t ple_store_submit_ng3_root(
    PleStoreHandle* h, int32_t root_tok, PleNgramHistoryPod hist, uint16_t* dst_u16
) {
    const PleNgramHistory ph{hist.prev1, hist.prev2};
    const bool has_zipf_tier = (h != nullptr) && h->store.nvme_store().has_zipf_hot_tier();
    if (h && (has_zipf_tier || h->hot_cache.enabled()) && dst_u16 != nullptr) {
        ple_hot_drain_and_warm_pending(h);
        uint64_t rids[16];
        ple_ngram_row_ids_euclid(h->store.params(), &root_tok, 1, ph, rids);
        uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst_u16);
        const auto& zipf_tier = h->store.nvme_store().zipf_hot_tier();
        bool all_hit = true;
        uint64_t zipf_hits = 0;
        for (int i = 0; i < 16; ++i) {
            uint8_t* dst_i = dst_b + static_cast<size_t>(i) * kOpNg3RowBytes;
            if (has_zipf_tier && zipf_tier.lookup_and_copy(rids[i], dst_i)) {
                ++zipf_hits;
                continue;
            }
            if (!h->hot_cache.enabled() || !h->hot_cache.lookup(rids[i], dst_i)) {
                all_hit = false;
                break;
            }
        }
        if (all_hit) {
            if (has_zipf_tier) {
                if (zipf_hits > 0) h->store.nvme_store().note_hot_tier_hits(zipf_hits);
                if (zipf_hits < 16ULL) h->store.nvme_store().note_hot_tier_misses(16ULL - zipf_hits);
            }
            h->has_pending_root = false;
            h->pending_root_dst = nullptr;
            return 0ULL;
        }
        const uint64_t tk = h->prefetcher.submit_ng3_root(root_tok, ph, dst_u16, nullptr, 0u, nullptr);
        h->last_async_ticket = tk;
        h->has_pending_root  = h->hot_cache.enabled();
        std::memcpy(h->pending_root_rids, rids, sizeof(rids));
        h->pending_root_dst  = dst_u16;
        return tk;
    }
    const uint64_t tk = h->prefetcher.submit_ng3_root(root_tok, ph, dst_u16, nullptr, 0u, nullptr);
    if (h) h->last_async_ticket = tk;
    return tk;
}

void ple_store_fetch_ng3_inline(
    PleStoreHandle* h, const int32_t* toks, int T, PleNgramHistoryPod hist,
    uint16_t* dst_u16, uint32_t seq, volatile uint32_t* ack_ptr
) {
    const PleNgramHistory ph{hist.prev1, hist.prev2};
    if (h && h->hot_cache.enabled() && toks != nullptr && dst_u16 != nullptr && T > 0 && T <= kMaxSpecCap) {
        ple_hot_drain_and_warm_pending(h);
        uint64_t row_ids[kMaxSpecCap * 16];
        ple_ngram_row_ids_euclid(h->store.params(), toks, T, ph, row_ids);
        ple_hot_fetch_rows(h, row_ids, T * 16, reinterpret_cast<uint8_t*>(dst_u16));
        if (ack_ptr != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            *ack_ptr = seq;
        }
        return;
    }
    h->prefetcher.fetch_ng3_tokens_inline(toks, T, ph, dst_u16, nullptr, seq, ack_ptr);
}

void ple_store_fetch_ng3_tree_tokens_inline(
    PleStoreHandle* h, const int32_t* toks, const int32_t* parent_idx, int T,
    PleNgramHistoryPod hist, uint16_t* dst_u16, uint32_t seq, int start_idx, volatile uint32_t* ack_ptr
) {
    const PleNgramHistory ph{hist.prev1, hist.prev2};
    if (h && h->hot_cache.enabled() && toks != nullptr && dst_u16 != nullptr &&
        T > 0 && T <= kMaxSpecCap && start_idx >= 0 && start_idx < T) {
        const bool overlap_root = (start_idx > 0) && fn_ops_ple_split_overlap_enabled();
        if (!overlap_root) {
            ple_hot_drain_and_warm_pending(h);
        }
        struct PendingRootDrainGuard {
            PleStoreHandle* handle = nullptr;
            bool active = false;
            ~PendingRootDrainGuard() noexcept {
                if (active && handle != nullptr) {
                    try {
                        ple_hot_drain_and_warm_pending(handle);
                    } catch (...) {}
                }
            }
        } drain_guard{h, overlap_root};
        uint64_t row_ids[kMaxSpecCap * 16];
        const int out_r = ple_build_tree_row_ids(h->store.params(), toks, parent_idx, T, start_idx, ph, row_ids);
        uint8_t* dst_off = reinterpret_cast<uint8_t*>(dst_u16) +
            static_cast<size_t>(start_idx) * 16ULL * kOpNg3RowBytes;
        ple_hot_fetch_rows(h, row_ids, out_r, dst_off);
        if (overlap_root) {
            drain_guard.active = false;
            ple_hot_drain_and_warm_pending(h);
        }
        if (ack_ptr != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            *ack_ptr = seq;
        }
        return;
    }
    h->prefetcher.fetch_ng3_tree_tokens_inline(toks, parent_idx, T, ph, dst_u16, nullptr, seq, start_idx, ack_ptr);
}

void ple_store_submit_ng3_tree_tokens(
    PleStoreHandle* h, const int32_t* toks, const int32_t* parent_idx, int T,
    PleNgramHistoryPod hist, uint16_t* dst_u16, uint32_t seq, int start_idx, volatile uint32_t* ack_ptr
) {
    const PleNgramHistory ph{hist.prev1, hist.prev2};
    const bool has_zipf_tier = (h != nullptr) && h->store.nvme_store().has_zipf_hot_tier();
    if (h && (has_zipf_tier || h->hot_cache.enabled()) && toks != nullptr && dst_u16 != nullptr &&
        T > 0 && T <= kMaxSpecCap && start_idx >= 0 && start_idx < T) {
        if (start_idx == 0) {
            ple_hot_drain_and_warm_pending(h);
        }
        uint64_t row_ids[kMaxSpecCap * 16];
        const int out_r = ple_build_tree_row_ids(h->store.params(), toks, parent_idx, T, start_idx, ph, row_ids);
        uint8_t* dst_off = reinterpret_cast<uint8_t*>(dst_u16) +
            static_cast<size_t>(start_idx) * 16ULL * kOpNg3RowBytes;
        const auto& zipf_tier = h->store.nvme_store().zipf_hot_tier();
        bool all_hit = true;
        uint64_t zipf_hits = 0;
        for (int i = 0; i < out_r; ++i) {
            uint8_t* dst_i = dst_off + static_cast<size_t>(i) * kOpNg3RowBytes;
            if (has_zipf_tier && zipf_tier.lookup_and_copy(row_ids[i], dst_i)) {
                ++zipf_hits;
                continue;
            }
            if (!h->hot_cache.enabled() || !h->hot_cache.lookup(row_ids[i], dst_i)) {
                all_hit = false;
                break;
            }
        }
        if (all_hit) {
            if (has_zipf_tier) {
                if (zipf_hits > 0) h->store.nvme_store().note_hot_tier_hits(zipf_hits);
                const uint64_t total_r = static_cast<uint64_t>(out_r);
                if (zipf_hits < total_r) h->store.nvme_store().note_hot_tier_misses(total_r - zipf_hits);
            }
            ple_hot_drain_and_warm_pending(h);
            if (ack_ptr != nullptr) {
                std::atomic_thread_fence(std::memory_order_release);
                *ack_ptr = seq;
            }
            return;
        }
    }
    if (h) {
        ple_hot_drain_and_warm_pending(h);
        h->has_pending_root = false;
        h->pending_root_dst = nullptr;
    }
    const uint64_t tk = h->prefetcher.submit_ng3_tree_tokens(toks, parent_idx, T, ph, dst_u16, nullptr, seq, start_idx, ack_ptr);
    if (h) h->last_async_ticket = tk;
}

void ple_store_submit_ng3_tokens(
    PleStoreHandle* h, const int32_t* toks, int T, PleNgramHistoryPod hist,
    uint16_t* dst_u16, uint32_t seq, volatile uint32_t* ack_ptr
) {
    const PleNgramHistory ph{hist.prev1, hist.prev2};
    const bool has_zipf_tier = (h != nullptr) && h->store.nvme_store().has_zipf_hot_tier();
    if (h && (has_zipf_tier || h->hot_cache.enabled()) && toks != nullptr && dst_u16 != nullptr && T > 0 && T <= kMaxSpecCap) {
        ple_hot_drain_and_warm_pending(h);
        uint64_t row_ids[kMaxSpecCap * 16];
        ple_ngram_row_ids_euclid(h->store.params(), toks, T, ph, row_ids);
        uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst_u16);
        const auto& zipf_tier = h->store.nvme_store().zipf_hot_tier();
        bool all_hit = true;
        uint64_t zipf_hits = 0;
        for (int i = 0; i < T * 16; ++i) {
            uint8_t* dst_i = dst_b + static_cast<size_t>(i) * kOpNg3RowBytes;
            if (has_zipf_tier && zipf_tier.lookup_and_copy(row_ids[i], dst_i)) {
                ++zipf_hits;
                continue;
            }
            if (!h->hot_cache.enabled() || !h->hot_cache.lookup(row_ids[i], dst_i)) {
                all_hit = false;
                break;
            }
        }
        if (all_hit) {
            if (has_zipf_tier) {
                if (zipf_hits > 0) h->store.nvme_store().note_hot_tier_hits(zipf_hits);
                const uint64_t total_r = static_cast<uint64_t>(T) * 16ULL;
                if (zipf_hits < total_r) h->store.nvme_store().note_hot_tier_misses(total_r - zipf_hits);
            }
            if (ack_ptr != nullptr) {
                std::atomic_thread_fence(std::memory_order_release);
                *ack_ptr = seq;
            }
            return;
        }
    }
    if (h) {
        ple_hot_drain_and_warm_pending(h);
        h->has_pending_root = false;
        h->pending_root_dst = nullptr;
    }
    const uint64_t tk = h->prefetcher.submit_ng3_tokens(toks, T, ph, dst_u16, nullptr, seq, ack_ptr);
    if (h) h->last_async_ticket = tk;
}

void ple_store_fetch_sync_batch(
    PleStoreHandle* h, const int32_t* toks, const int32_t* parent_idx, int T,
    bool is_tree, PleNgramHistoryPod hist, uint16_t* dst_u16
) {
    if (!h || !toks || !dst_u16 || T <= 0) return;
    const int max_T = is_tree ? kPleTreeMaxT : kMaxSpecCap;
    if (T > max_T) {
        throw std::invalid_argument("ple_store_fetch_sync_batch: T exceeds capacity");
    }
    if (is_tree && parent_idx == nullptr) {
        throw std::invalid_argument("ple_store_fetch_sync_batch: null parent_idx for tree batch");
    }
    const PleHashParams& hp = h->store.params();
    uint64_t row_ids[kMaxSpecCap * 16];
    const PleNgramHistory ph{hist.prev1, hist.prev2};
    if (!is_tree) {
        ple_ngram_row_ids_euclid(hp, toks, T, ph, row_ids);
    } else {
        (void)ple_build_tree_row_ids(hp, toks, parent_idx, T, 0, ph, row_ids);
    }
    if (h->hot_cache.enabled()) {
        ple_hot_drain_and_warm_pending(h);
        ple_hot_fetch_rows(h, row_ids, T * 16, reinterpret_cast<uint8_t*>(dst_u16));
        return;
    }
    h->store.fetch_rows(row_ids, T * 16, dst_u16);
}

void ple_store_prefetch_host_async_h2d(
    PleStoreHandle* h, const int32_t* toks, int T, PleNgramHistoryPod hist,
    uint16_t* d_dst_u16, cudaStream_t stream
) {
    if (!h || T <= 0) return;
    const size_t need = static_cast<size_t>(T) * 16ULL;
    if (h->row_ids_host.size() < need) h->row_ids_host.resize(need);
    const PleNgramHistory ph{hist.prev1, hist.prev2};
    ple_ngram_row_ids_euclid(h->store.params(), toks, T, ph, h->row_ids_host.data());
    h->store.fetch_rows_async_h2d(h->row_ids_host.data(), T * 16, d_dst_u16, stream);
}

void ple_store_compute_euclid_row_ids(
    const PleStoreHandle* h, const int32_t* tok_ids, int n_toks,
    PleNgramHistoryPod hist, uint64_t* out_row_ids_16x
) {
    if (!h || !tok_ids || !out_row_ids_16x || n_toks <= 0) return;
    const PleNgramHistory ph{hist.prev1, hist.prev2};
    ple_ngram_row_ids_euclid(h->store.params(), tok_ids, n_toks, ph, out_row_ids_16x);
}

void ple_store_fetch_row_ids_async_h2d(
    PleStoreHandle* h, const uint64_t* row_ids, int n_rows,
    uint16_t* d_dst_u16, cudaStream_t stream
) {
    if (!h || !row_ids || !d_dst_u16 || n_rows <= 0) return;
    if (h->store.uses_nvme_store()) {
        h->store.fetch_rows_async_h2d(row_ids, n_rows, d_dst_u16, stream);
        return;
    }
    const size_t total_bytes = static_cast<size_t>(n_rows) * h->store.row_bytes();
    if (h->fallback_staging.size() < total_bytes) {
        h->fallback_staging.resize(total_bytes);
    }
    h->store.fetch_rows(row_ids, n_rows, h->fallback_staging.data());
    cudaMemcpyAsync(d_dst_u16, h->fallback_staging.data(), total_bytes, cudaMemcpyHostToDevice, stream);
}

// ============================================================================
// Group D: Track D3b (`A7-v2`) DeepSelect v2 + StrideKV Kernels & Bridge
// ============================================================================
namespace {

static __global__ __launch_bounds__(32)
void fn_idx_q_norm_rope_lerp_quant_kernel(
    const __half*  __restrict__ qk_raw,         // [T, 5 * 128]
    const float*   __restrict__ q_norm_w,       // [128] pre-folded 1+w
    const int32_t* __restrict__ pos_ids,        // [T]
    int32_t*       __restrict__ q_i8x4,         // [T, 4, 32]
    float*         __restrict__ q_sc,           // [T, 4]
    float*         __restrict__ k_raw_cache,    // optional [raw_ring_mask + 1, 128]
    __half*        __restrict__ d_q_prev,       // optional [4, 128] rotated FP16 q_prev
    int32_t*       __restrict__ d_q_prev_valid, // optional [1]
    int T, float rope_theta, float eps, int raw_ring_mask,
    bool fold_inv_sqrt_d, bool lerp_prev, bool save_prev
) {
    namespace fd = optc::kernels::flash_next::detail;
    const int t    = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(blockIdx.y); // 0..3 = Q, 4 = K (only when k_raw_cache != nullptr)
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    if (t >= T) return;

    const int d0  = lane * 4;
    const int pos = __ldg(pos_ids + t);
    const __half* src = qk_raw + static_cast<size_t>(t) * (5ULL * 128ULL) + static_cast<size_t>(h) * 128ULL + d0;

    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __half2float(src[i]);

    if (h == 4) {
        if (k_raw_cache != nullptr && pos >= 0) {
            *reinterpret_cast<float4*>(k_raw_cache + static_cast<size_t>(pos & raw_ring_mask) * 128ULL + d0) =
                make_float4(v[0], v[1], v[2], v[3]);
        }
        return;
    }

    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float4 gw = __ldg(reinterpret_cast<const float4*>(q_norm_w + d0));
    v[0] *= inv_rms * gw.x;
    v[1] *= inv_rms * gw.y;
    v[2] *= inv_rms * gw.z;
    v[3] *= inv_rms * gw.w;

    const bool   is_lo     = (lane < 8);
    const int    pair_base = (lane & 7) * 4;
    const double pos_d     = static_cast<double>(pos);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float partner = __shfl_xor_sync(0xffffffffu, v[i], 8);
        if (lane < 16) {
            const double inv_freq = fd::inv_freq_nrot64_f64(pair_base + i, rope_theta);
            float sv, cv;
            fd::rope_sincos_f32(pos_d, inv_freq, sv, cv);
            v[i] = is_lo ? fmaf(v[i], cv, -partner * sv) : fmaf(v[i], cv, partner * sv);
        }
    }

    if (save_prev && t == 0 && d_q_prev != nullptr) {
        __half* dst_p = d_q_prev + static_cast<size_t>(h) * 128ULL + d0;
        *reinterpret_cast<__half2*>(dst_p + 0) = __floats2half2_rn(v[0], v[1]);
        *reinterpret_cast<__half2*>(dst_p + 2) = __floats2half2_rn(v[2], v[3]);
        if (h == 0 && lane == 0 && d_q_prev_valid != nullptr) {
            *d_q_prev_valid = 1;
        }
    } else if (lerp_prev && d_q_prev != nullptr) {
        const bool valid = (d_q_prev_valid == nullptr) || (__ldg(d_q_prev_valid) != 0);
        if (valid) {
            const __half* src_p = d_q_prev + static_cast<size_t>(h) * 128ULL + d0;
            const float2 p01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(src_p + 0)));
            const float2 p23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(src_p + 2)));
            v[0] = fmaf(0.5f, v[0], 0.5f * p01.x);
            v[1] = fmaf(0.5f, v[1], 0.5f * p01.y);
            v[2] = fmaf(0.5f, v[2], 0.5f * p23.x);
            v[3] = fmaf(0.5f, v[3], 0.5f * p23.y);
        }
    }

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc     = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    const float inv_sc = 1.0f / sc;

    const int32_t packed = fd::pack_i8x4(
        fd::f32_to_i8_sat(v[0] * inv_sc), fd::f32_to_i8_sat(v[1] * inv_sc),
        fd::f32_to_i8_sat(v[2] * inv_sc), fd::f32_to_i8_sat(v[3] * inv_sc));

    if (lane == 0) {
        constexpr float kInvSqrt128 = 0.08838834764831845f;
        q_sc[static_cast<size_t>(t) * 4ULL + h] = fold_inv_sqrt_d ? (sc * kInvSqrt128) : sc;
    }
    q_i8x4[(static_cast<size_t>(t) * 4ULL + h) * 32ULL + lane] = packed;
}

static __global__ __launch_bounds__(256)
void fn_idx_score_dev_pos_mask_tail_kernel(
    const int32_t* __restrict__ q_i8x4,        // [T, 4, 32]
    const float*   __restrict__ q_sc,          // [T, 4]
    const int32_t* __restrict__ k_blk_i8x4,    // [max_blocks, 32]
    const float*   __restrict__ k_blk_sc,      // [max_blocks]
    const int32_t* __restrict__ pos_ids,       // [T]
    const int32_t* __restrict__ tail_page_ids, // [tail_pages]
    int tail_pages,
    float*         __restrict__ scores_out,    // [T, score_stride]
    int32_t*       __restrict__ d_row_lens,    // optional [T]
    int T, int score_stride,
    const int32_t* __restrict__ d_prefix_len
) {
    namespace qd = optc::kernels::qsa_k4v4::detail;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T) return;
    const int causal_len = (d_prefix_len != nullptr) ? __ldg(d_prefix_len) : (__ldg(pos_ids + t) + 1);
    const int nb = (causal_len > 0) ? (causal_len >> 2) : 0;
    const int tid = static_cast<int>(threadIdx.x);
    if (blockIdx.x == 0 && tid == 0 && d_row_lens != nullptr) {
        d_row_lens[t] = (nb > kIdxTopKBlk) ? nb : 0;
    }
    if (nb <= kIdxTopKBlk) return;
    if (static_cast<int>(blockIdx.x) * 8 >= nb) return;

    const int tp_cnt = (tail_page_ids != nullptr && tail_pages > 0) ? tail_pages : 0;
    const int32_t tp0 = (tp_cnt > 0) ? __ldg(tail_page_ids + 0) : -1;
    const int32_t tp1 = (tp_cnt > 1) ? __ldg(tail_page_ids + 1) : -1;
    const int32_t tp2 = (tp_cnt > 2) ? __ldg(tail_page_ids + 2) : -1;
    const int32_t tp3 = (tp_cnt > 3) ? __ldg(tail_page_ids + 3) : -1;

    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t sh_q[4][32];
    __shared__ float   sh_qs[4];
    if (tid < 128) {
        sh_q[tid >> 5][tid & 31] = q_i8x4[(static_cast<size_t>(t) * 4 + (tid >> 5)) * 32 + (tid & 31)];
    }
    if (tid < 4) sh_qs[tid] = q_sc[static_cast<size_t>(t) * 4 + tid];
    __syncthreads();

    float* srow = scores_out + static_cast<size_t>(t) * score_stride;
    const float neg_inf = __uint_as_float(0xFF800000u);
    const int b_stride = static_cast<int>(gridDim.x) * 8;
    for (int b = static_cast<int>(blockIdx.x) * 8 + warp; b < nb; b += b_stride) {
        if (tp_cnt > 0) {
            const int lp   = b >> 7;
            const int slot = qd::ring_slot_of(lp, tp_cnt);
            if (qd::select_tail_pid(slot, tp0, tp1, tp2, tp3) == lp) {
                if (lane == 0) srow[b] = neg_inf;
                continue;
            }
        }
        const int32_t kv = __ldg(k_blk_i8x4 + static_cast<size_t>(b) * 32 + lane);
        const float ksc  = __ldg(k_blk_sc + b);
        int32_t d0 = __dp4a(sh_q[0][lane], kv, 0);
        int32_t d1 = __dp4a(sh_q[1][lane], kv, 0);
        int32_t d2 = __dp4a(sh_q[2][lane], kv, 0);
        int32_t d3 = __dp4a(sh_q[3][lane], kv, 0);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o);
            d2 += __shfl_xor_sync(0xffffffffu, d2, o);
            d3 += __shfl_xor_sync(0xffffffffu, d3, o);
        }
        if (lane == 0) {
            const float h0 = static_cast<float>(d0 > 0 ? d0 : 0) * sh_qs[0];
            const float h1 = static_cast<float>(d1 > 0 ? d1 : 0) * sh_qs[1];
            const float h2 = static_cast<float>(d2 > 0 ? d2 : 0) * sh_qs[2];
            const float h3 = static_cast<float>(d3 > 0 ? d3 : 0) * sh_qs[3];
            srow[b] = ((h0 + h1) + (h2 + h3)) * ksc;
        }
    }
}

static __global__ __launch_bounds__(256)
void fn_idx_score_tail_blocks_kernel(
    const int32_t* __restrict__ q_i8x4,        // [T, 4, 32]
    const float*   __restrict__ q_sc,          // [T, 4]
    const int32_t* __restrict__ k_blk_i8x4,    // [max_blocks, 32]
    const float*   __restrict__ k_blk_sc,      // [max_blocks]
    const int32_t* __restrict__ pos_ids,       // [T]
    const int32_t* __restrict__ d_prefix_len,  // optional [1]
    const int32_t* __restrict__ tail_page_ids, // [tail_pages]
    int tail_pages,
    float*         __restrict__ scores_out,    // [T, score_stride]
    int T, int score_stride
) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || tail_page_ids == nullptr || tail_pages <= 0) return;
    const int causal_len = (d_prefix_len != nullptr) ? __ldg(d_prefix_len) : (__ldg(pos_ids + t) + 1);
    const int nb = (causal_len > 0) ? (causal_len >> 2) : 0;
    if (nb <= kIdxTopKBlk) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int lin_w = static_cast<int>(blockIdx.x) * 8 + warp;
    const int s     = lin_w >> 7;
    const int bip   = lin_w & 127;
    if (s >= tail_pages) return;

    __shared__ int32_t sh_q[4][32];
    __shared__ float   sh_qs[4];
    if (tid < 128) {
        sh_q[tid >> 5][tid & 31] = q_i8x4[(static_cast<size_t>(t) * 4 + (tid >> 5)) * 32 + (tid & 31)];
    }
    if (tid < 4) sh_qs[tid] = q_sc[static_cast<size_t>(t) * 4 + tid];
    __syncthreads();

    const int32_t lp = __ldg(tail_page_ids + s);
    if (lp < 0) return;
    const int b = (lp << 7) + bip;
    if (b < 0 || b >= nb || b >= score_stride) return;

    const int32_t kv = __ldg(k_blk_i8x4 + static_cast<size_t>(b) * 32 + lane);
    const float ksc  = __ldg(k_blk_sc + b);
    int32_t d0 = __dp4a(sh_q[0][lane], kv, 0);
    int32_t d1 = __dp4a(sh_q[1][lane], kv, 0);
    int32_t d2 = __dp4a(sh_q[2][lane], kv, 0);
    int32_t d3 = __dp4a(sh_q[3][lane], kv, 0);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, o);
        d1 += __shfl_xor_sync(0xffffffffu, d1, o);
        d2 += __shfl_xor_sync(0xffffffffu, d2, o);
        d3 += __shfl_xor_sync(0xffffffffu, d3, o);
    }
    if (lane == 0) {
        const float h0 = static_cast<float>(d0 > 0 ? d0 : 0) * sh_qs[0];
        const float h1 = static_cast<float>(d1 > 0 ? d1 : 0) * sh_qs[1];
        const float h2 = static_cast<float>(d2 > 0 ? d2 : 0) * sh_qs[2];
        const float h3 = static_cast<float>(d3 > 0 ? d3 : 0) * sh_qs[3];
        scores_out[static_cast<size_t>(t) * score_stride + b] = ((h0 + h1) + (h2 + h3)) * ksc;
    }
}

static __global__ __launch_bounds__(64)
void fn_compute_row_lens_kernel(
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ d_prefix_len,
    int32_t*       __restrict__ d_row_lens,
    int T
) {
    const int t = static_cast<int>(threadIdx.x);
    if (t >= T) return;
    const int causal_len = (d_prefix_len != nullptr) ? __ldg(d_prefix_len) : (__ldg(pos_ids + t) + 1);
    const int nb = (causal_len > 0) ? (causal_len >> 2) : 0;
    d_row_lens[t] = (nb > kIdxTopKBlk) ? nb : 0;
}

static __global__ __launch_bounds__(64)
void fn_compute_valid_k_kernel(
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ d_prefix_len,
    int32_t*       __restrict__ d_valid_k,
    int T, int tail_pages, int topk_cap
) {
    const int t = static_cast<int>(threadIdx.x);
    if (t >= T) return;
    const int causal_len = (d_prefix_len != nullptr) ? __ldg(d_prefix_len) : (__ldg(pos_ids + t) + 1);
    const int nb = (causal_len > 0) ? (causal_len >> 2) : 0;
    if (causal_len <= tail_pages * 512 || nb <= kIdxTopKBlk) {
        d_valid_k[t] = 0;
    } else {
        d_valid_k[t] = (kIdxTopKBlk < topk_cap) ? kIdxTopKBlk : topk_cap;
    }
}

static __global__ __launch_bounds__(32)
void fn_zero_xfer_counts_kernel(int32_t* __restrict__ d_xfer_counts) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 3 && d_xfer_counts != nullptr) {
        d_xfer_counts[tid] = 0;
    }
}

static __global__ __launch_bounds__(128)
void fn_ensure_dense_history_prep_kernel(
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ d_prefix_len,
    int32_t*       __restrict__ d_dense_ids,
    int32_t*       __restrict__ d_dense_valid_k,
    int T, int tail_pages, int idx_budget
) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int sh_hist_blks;
    if (tid == 0) {
        int max_causal = 0;
        if (d_prefix_len != nullptr) {
            max_causal = __ldg(d_prefix_len);
        } else {
            for (int i = 0; i < T; ++i) {
                const int c = __ldg(pos_ids + i) + 1;
                if (c > max_causal) max_causal = c;
            }
        }
        int hist_blks = 0;
        if (max_causal > tail_pages * 512 && max_causal <= idx_budget + 3) {
            const int max_lp = (max_causal - 1) >> 9;
            const int hist_pages = max(0, max_lp - tail_pages + 1);
            hist_blks = min(hist_pages * 128, kIdxTopKBlk);
        }
        sh_hist_blks = hist_blks;
        d_dense_valid_k[0] = hist_blks;
    }
    __syncthreads();
    const int hb = sh_hist_blks;
    for (int i = tid; i < hb; i += 128) {
        d_dense_ids[i] = i;
    }
}

static __global__ __launch_bounds__(128)
void fn_copy_dense_slots_if_needed_kernel(
    const int32_t* __restrict__ d_dense_valid_k,
    const int32_t* __restrict__ d_src_slots,
    int32_t*       __restrict__ d_dst_slots
) {
    const int hb = __ldg(d_dense_valid_k);
    if (hb <= 0) return;
    for (int i = static_cast<int>(threadIdx.x); i < hb; i += 128) {
        d_dst_slots[i] = __ldg(d_src_slots + i);
    }
}

static __global__ __launch_bounds__(128, 4)
void fn_flush_linear_k4v4_to_uva_kernel(
    const uint8_t* __restrict__ d_linear_kv,   // [pages, Hkv, 128, 1024 B]
    const float*   __restrict__ d_linear_sc,   // [pages, Hkv, 128, 8 f32]
    uint8_t*       __restrict__ d_host_kv_uva, // [max_blocks, Hkv, 1024 B]
    float*         __restrict__ d_host_sc_uva, // [max_blocks, Hkv, 8 f32]
    int blk_beg, int blk_end, int Hkv
) {
    const int tid      = static_cast<int>(threadIdx.x);
    const int total_u4 = Hkv * 64;
    const int total_sc = Hkv * 8;
    for (int blk = blk_beg + static_cast<int>(blockIdx.x); blk < blk_end; blk += static_cast<int>(gridDim.x)) {
        const int page_id  = blk >> 7;
        const int blk_in_p = blk & 127;
        for (int idx = tid; idx < total_u4; idx += 128) {
            const int h  = idx >> 6;
            const int u4 = idx & 63;
            const size_t src_bidx =
                (static_cast<size_t>(page_id) * static_cast<size_t>(Hkv) + static_cast<size_t>(h)) * 128ULL +
                static_cast<size_t>(blk_in_p);
            const size_t dst_bidx = static_cast<size_t>(blk) * static_cast<size_t>(Hkv) + static_cast<size_t>(h);
            const uint4* src4 = reinterpret_cast<const uint4*>(d_linear_kv + src_bidx * 1024ULL);
            uint4*       dst4 = reinterpret_cast<uint4*>(d_host_kv_uva + dst_bidx * 1024ULL);
            dst4[u4] = src4[u4];
        }
        if (d_linear_sc != nullptr && d_host_sc_uva != nullptr) {
            for (int sidx = tid; sidx < total_sc; sidx += 128) {
                const int h = sidx >> 3;
                const int s = sidx & 7;
                const size_t src_bidx =
                    (static_cast<size_t>(page_id) * static_cast<size_t>(Hkv) + static_cast<size_t>(h)) * 128ULL +
                    static_cast<size_t>(blk_in_p);
                const size_t dst_bidx = static_cast<size_t>(blk) * static_cast<size_t>(Hkv) + static_cast<size_t>(h);
                d_host_sc_uva[dst_bidx * 8ULL + static_cast<size_t>(s)] =
                    d_linear_sc[src_bidx * 8ULL + static_cast<size_t>(s)];
            }
        }
    }
}

static __global__ __launch_bounds__(64)
void fn_stride_patch_tail_blk_kernel(
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ d_prefix_len,
    int32_t*       __restrict__ d_sparse_blks,
    int32_t*       __restrict__ d_hot_slots,
    int T, int sblk_stride, int topk_blk,
    int stride_s, const int32_t* __restrict__ d_step_idx
) {
    if (stride_s <= 1 || d_step_idx == nullptr) return;
    if ((__ldg(d_step_idx) % stride_s) == 0) return;
    const int t = static_cast<int>(threadIdx.x);
    if (t >= T) return;
    const int causal_len = (d_prefix_len != nullptr) ? __ldg(d_prefix_len) : (__ldg(pos_ids + t) + 1);
    if ((causal_len >> 2) > topk_blk) {
        const size_t off = static_cast<size_t>(t) * static_cast<size_t>(sblk_stride) + static_cast<size_t>(topk_blk);
        d_sparse_blks[off] = (causal_len - 1) >> 2;
        if (d_hot_slots != nullptr) {
            d_hot_slots[off] = 0;
        }
    }
}

} // anonymous namespace

struct ColdKvV2Handle {
    struct LayerDir {
        uint8_t*  h_kv               = nullptr;
        float*    h_sc               = nullptr;
        uint8_t*  d_host_kv_uva      = nullptr;
        float*    d_host_sc_uva      = nullptr;
        int32_t*  d_blk_to_slot      = nullptr;
        int32_t*  d_slot_to_blk      = nullptr;
        uint8_t*  d_slot_dirty       = nullptr;
        uint8_t*  d_slot_ref         = nullptr;
        uint32_t* d_slot_pin_gen     = nullptr;
        int32_t*  d_clock_hand       = nullptr;
        uint32_t* d_cur_pin_gen      = nullptr;
        // Track D3a-3 opt-in Tier-3 NVMe Spill (0 B idle when disabled!)
        int32_t*              d_blk_to_ram_slot = nullptr;
        std::vector<int32_t>  blk_to_ram_slot;
        std::vector<int32_t>  ram_slot_to_blk;
        std::vector<uint8_t>  ram_ref;
        std::vector<uint8_t>  blk_on_nvme;
        std::vector<uint32_t> ram_pin_gen;
        uint32_t              ram_cur_pin_gen = 0;
        int                   ram_clock_hand  = 0;
    };

    int n_layers        = 0;
    int Hkv             = 2;
    int max_blocks      = 0;
    int hot_cap         = 0;
    int max_bs          = 1;
    int max_topk        = 513;
    int io_depth        = 256;
    int stride_s        = 1;
    int kv_blk_bytes    = 1024;
    int sc_floats       = 8;
    int blk_shift       = 0;
    int tok_shift       = 2;
    int page_shift           = 7;
    int raw_miss_cap         = 0;
    int prefix_mirror_blocks = 0; // Solo-only GPU Prefix Mirror (`OPTC_COLD_KV_PREFIX_MIRROR=1|0`)

    // Track D3a-3 opt-in Tier-3 NVMe Spill state (0 B overhead when disabled)
    bool                  tier3_enabled        = false;
    int                   tier3_ram_blocks     = 0;
    size_t                tier3_blk_kv_bytes   = 0;
    size_t                tier3_blk_sc_bytes   = 0;
    size_t                tier3_record_bytes   = 0;
    std::filesystem::path tier3_spill_path;
    std::fstream          tier3_file;
    std::vector<int32_t>  t3_vram_slot_to_blk;
    std::vector<int32_t>  t3_unique_needed;

    std::vector<LayerDir> layers;
    int32_t* d_evict_slot     = nullptr;
    int32_t* d_evict_blk      = nullptr;
    int32_t* d_miss_slot      = nullptr;
    int32_t* d_miss_blk       = nullptr;
    int32_t* d_raw_miss_idx   = nullptr;
    int32_t* d_raw_miss_blk   = nullptr;
    int32_t* d_xfer_counts    = nullptr;
    int32_t* d_sparse_slots   = nullptr;
    int32_t* d_prev_hot_slots = nullptr;
    float*   d_price          = nullptr;
    float*   d_delta          = nullptr;
    cudaStream_t st_io        = nullptr;
    std::vector<cudaEvent_t> ev_reqs_ready;
    std::vector<cudaEvent_t> ev_io_done;

    ~ColdKvV2Handle() { destroy(); }

    void destroy() noexcept {
        if (st_io) { (void)cudaStreamSynchronize(st_io); }
        if (tier3_file.is_open()) {
            tier3_file.close();
        }
        if (!tier3_spill_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(tier3_spill_path, ec);
            tier3_spill_path.clear();
        }
        tier3_enabled      = false;
        tier3_ram_blocks   = 0;
        tier3_blk_kv_bytes = 0;
        tier3_blk_sc_bytes = 0;
        tier3_record_bytes = 0;
        t3_vram_slot_to_blk.clear();
        t3_unique_needed.clear();
        for (auto& ld : layers) {
            if (ld.h_kv)              { cudaFreeHost(ld.h_kv);          ld.h_kv = nullptr; }
            if (ld.h_sc)              { cudaFreeHost(ld.h_sc);          ld.h_sc = nullptr; }
            if (ld.d_blk_to_slot)     { cudaFree(ld.d_blk_to_slot);     ld.d_blk_to_slot = nullptr; }
            if (ld.d_slot_to_blk)     { cudaFree(ld.d_slot_to_blk);     ld.d_slot_to_blk = nullptr; }
            if (ld.d_slot_dirty)      { cudaFree(ld.d_slot_dirty);      ld.d_slot_dirty = nullptr; }
            if (ld.d_slot_ref)        { cudaFree(ld.d_slot_ref);        ld.d_slot_ref = nullptr; }
            if (ld.d_slot_pin_gen)    { cudaFree(ld.d_slot_pin_gen);    ld.d_slot_pin_gen = nullptr; }
            if (ld.d_clock_hand)      { cudaFree(ld.d_clock_hand);      ld.d_clock_hand = nullptr; }
            if (ld.d_cur_pin_gen)     { cudaFree(ld.d_cur_pin_gen);     ld.d_cur_pin_gen = nullptr; }
            if (ld.d_blk_to_ram_slot) { cudaFree(ld.d_blk_to_ram_slot); ld.d_blk_to_ram_slot = nullptr; }
            ld.d_host_kv_uva = nullptr;
            ld.d_host_sc_uva = nullptr;
        }
        layers.clear();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_evict_slot); cf(d_evict_blk); cf(d_miss_slot); cf(d_miss_blk);
        cf(d_raw_miss_idx); cf(d_raw_miss_blk); cf(d_xfer_counts);
        cf(d_sparse_slots); cf(d_prev_hot_slots); cf(d_price); cf(d_delta);
        for (auto& e : ev_reqs_ready) { if (e) cudaEventDestroy(e); }
        ev_reqs_ready.clear();
        for (auto& e : ev_io_done) { if (e) cudaEventDestroy(e); }
        ev_io_done.clear();
        if (st_io) { cudaStreamDestroy(st_io); st_io = nullptr; }
        n_layers = 0;
        prefix_mirror_blocks = 0;
    }

    kernels::deepselect::DeepSelectV2LayerDesc make_desc(int qi, uint8_t* d_hot_kv, float* d_hot_sc) const noexcept {
        const auto& ld = layers[static_cast<size_t>(qi)];
        int32_t* prev_layer = (d_prev_hot_slots != nullptr)
            ? (d_prev_hot_slots + static_cast<size_t>(qi) * static_cast<size_t>(max_bs) * static_cast<size_t>(max_topk))
            : nullptr;
        kernels::deepselect::DeepSelectV2LayerDesc desc{};
        desc.d_hot_kv          = d_hot_kv;
        desc.d_hot_sc          = d_hot_sc;
        desc.d_host_kv_uva     = ld.d_host_kv_uva;
        desc.d_host_sc_uva     = ld.d_host_sc_uva;
        desc.d_blk_to_slot     = ld.d_blk_to_slot;
        desc.d_slot_to_blk     = ld.d_slot_to_blk;
        desc.d_slot_dirty      = ld.d_slot_dirty;
        desc.d_slot_ref        = ld.d_slot_ref;
        desc.d_slot_pin_gen    = ld.d_slot_pin_gen;
        desc.d_clock_hand      = ld.d_clock_hand;
        desc.d_cur_pin_gen     = ld.d_cur_pin_gen;
        desc.d_evict_slot      = d_evict_slot;
        desc.d_evict_blk       = d_evict_blk;
        desc.d_miss_slot       = d_miss_slot;
        desc.d_miss_blk        = d_miss_blk;
        desc.d_raw_miss_idx    = d_raw_miss_idx;
        desc.d_raw_miss_blk    = d_raw_miss_blk;
        desc.d_xfer_counts     = d_xfer_counts;
        desc.d_req_bases       = nullptr;
        desc.d_price           = d_price;
        desc.d_prev_hot_slots  = prev_layer;
        desc.d_step_idx        = nullptr;
        desc.max_blocks        = max_blocks;
        desc.hot_cap           = hot_cap;
        desc.Hkv               = Hkv;
        desc.raw_miss_cap      = raw_miss_cap;
        desc.kv_blk_bytes      = kv_blk_bytes;
        desc.sc_floats         = sc_floats;
        desc.blk_shift         = blk_shift;
        desc.tok_shift         = tok_shift;
        desc.page_shift        = page_shift;
        desc.layer_q           = qi;
        desc.io_depth          = io_depth;
        desc.stride_s             = stride_s;
        desc.d_blk_to_ram_slot    = tier3_enabled ? ld.d_blk_to_ram_slot : nullptr;
        desc.prefix_mirror_blocks = (max_bs <= 1) ? prefix_mirror_blocks : 0;
        return desc;
    }

    uint64_t tier3_file_offset(int qi, int blk) const noexcept {
        return (static_cast<uint64_t>(qi) * static_cast<uint64_t>(max_blocks) + static_cast<uint64_t>(blk)) *
               static_cast<uint64_t>(tier3_record_bytes);
    }

    bool tier3_write_block(int qi, int blk, int ram_slot) {
        if (!tier3_file.is_open()) return false;
        const auto& ld = layers[static_cast<size_t>(qi)];
        const uint64_t off = tier3_file_offset(qi, blk);
        tier3_file.seekp(static_cast<std::streamoff>(off), std::ios::beg);
        tier3_file.write(reinterpret_cast<const char*>(ld.h_kv + static_cast<size_t>(ram_slot) * tier3_blk_kv_bytes),
                         static_cast<std::streamsize>(tier3_blk_kv_bytes));
        if (!tier3_file.good()) {
            tier3_file.clear();
            return false;
        }
        return true;
    }

    bool tier3_read_block(int qi, int blk, int ram_slot) {
        if (!tier3_file.is_open()) return false;
        auto& ld = layers[static_cast<size_t>(qi)];
        const uint64_t off = tier3_file_offset(qi, blk);
        tier3_file.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        tier3_file.read(reinterpret_cast<char*>(ld.h_kv + static_cast<size_t>(ram_slot) * tier3_blk_kv_bytes),
                        static_cast<std::streamsize>(tier3_blk_kv_bytes));
        if (!tier3_file.good()) {
            tier3_file.clear();
            return false;
        }
        return true;
    }

    bool stage_tier3_blocks(int qi, const int32_t* host_needed_blks, int count, cudaStream_t stream) {
        if (!tier3_enabled || count <= 0 || host_needed_blks == nullptr) return true;
        if (qi < 0 || qi >= n_layers) return false;
        auto& ld = layers[static_cast<size_t>(qi)];
        uint32_t pgen = ld.ram_cur_pin_gen + 1u;
        if (pgen == 0u) {
            std::fill(ld.ram_pin_gen.begin(), ld.ram_pin_gen.end(), 0u);
            pgen = 1u;
        }
        ld.ram_cur_pin_gen = pgen;

        t3_unique_needed.clear();
        for (int i = 0; i < count; ++i) {
            const int32_t b = host_needed_blks[i];
            if (b < 0 || b >= max_blocks) continue;
            const int32_t rs = ld.blk_to_ram_slot[static_cast<size_t>(b)];
            if (rs >= 0) {
                ld.ram_pin_gen[static_cast<size_t>(rs)] = pgen;
                ld.ram_ref[static_cast<size_t>(rs)]     = 1;
            } else {
                t3_unique_needed.push_back(b);
            }
        }
        if (t3_unique_needed.empty()) return true;

        std::sort(t3_unique_needed.begin(), t3_unique_needed.end());
        t3_unique_needed.erase(std::unique(t3_unique_needed.begin(), t3_unique_needed.end()), t3_unique_needed.end());

        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (st_io != nullptr && st_io != stream && cudaStreamSynchronize(st_io) != cudaSuccess) return false;

        // Pin every block currently resident in Tier-1 VRAM so GPU UVA evictions always have a valid RAM slot
        if (cudaMemcpy(t3_vram_slot_to_blk.data(), ld.d_slot_to_blk,
                       static_cast<size_t>(hot_cap) * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        for (int s = 0; s < hot_cap; ++s) {
            const int32_t vb = t3_vram_slot_to_blk[static_cast<size_t>(s)];
            if (vb >= 0 && vb < max_blocks) {
                const int32_t rs = ld.blk_to_ram_slot[static_cast<size_t>(vb)];
                if (rs >= 0) {
                    ld.ram_pin_gen[static_cast<size_t>(rs)] = pgen;
                    ld.ram_ref[static_cast<size_t>(rs)]     = 1;
                }
            }
        }

        // Upfront atomic capacity check before mutating host directory
        size_t unpinned = 0;
        for (int s = 0; s < tier3_ram_blocks; ++s) {
            if (ld.ram_pin_gen[static_cast<size_t>(s)] != pgen) ++unpinned;
        }
        if (unpinned < t3_unique_needed.size()) return false;

        auto pick_victim = [&]() -> int32_t {
            int hand = ld.ram_clock_hand;
            if (hand < 0 || hand >= tier3_ram_blocks) hand = 0;
            for (int step = 0; step < tier3_ram_blocks; ++step) {
                const int s = (hand + step) % tier3_ram_blocks;
                if (ld.ram_pin_gen[static_cast<size_t>(s)] != pgen && ld.ram_slot_to_blk[static_cast<size_t>(s)] < 0) {
                    ld.ram_clock_hand = (s + 1 < tier3_ram_blocks) ? (s + 1) : 0;
                    return s;
                }
            }
            for (int pass = 0; pass < 2; ++pass) {
                for (int step = 0; step < tier3_ram_blocks; ++step) {
                    const int s = hand;
                    hand = (hand + 1 < tier3_ram_blocks) ? (hand + 1) : 0;
                    if (ld.ram_pin_gen[static_cast<size_t>(s)] == pgen) continue;
                    if (pass == 0 && ld.ram_ref[static_cast<size_t>(s)] != 0) {
                        ld.ram_ref[static_cast<size_t>(s)] = 0;
                        continue;
                    }
                    ld.ram_clock_hand = hand;
                    return s;
                }
            }
            ld.ram_clock_hand = hand;
            return -1;
        };

        struct Undo { int32_t vic, old_blk, new_blk; uint8_t old_ref; uint32_t old_pin; bool clobbered; };
        const int saved_hand = ld.ram_clock_hand;
        std::vector<Undo> undo_log;
        undo_log.reserve(t3_unique_needed.size());

        auto rollback = [&]() {
            for (auto it = undo_log.rbegin(); it != undo_log.rend(); ++it) {
                if (it->new_blk >= 0) ld.blk_to_ram_slot[static_cast<size_t>(it->new_blk)] = -1;
                if (it->clobbered) {
                    ld.ram_slot_to_blk[static_cast<size_t>(it->vic)] = -1;
                    ld.ram_ref[static_cast<size_t>(it->vic)]         = 0;
                    ld.ram_pin_gen[static_cast<size_t>(it->vic)]     = 0;
                } else {
                    ld.ram_slot_to_blk[static_cast<size_t>(it->vic)] = it->old_blk;
                    if (it->old_blk >= 0) ld.blk_to_ram_slot[static_cast<size_t>(it->old_blk)] = it->vic;
                    ld.ram_ref[static_cast<size_t>(it->vic)]     = it->old_ref;
                    ld.ram_pin_gen[static_cast<size_t>(it->vic)] = it->old_pin;
                }
            }
            ld.ram_clock_hand = saved_hand;
            (void)cudaMemcpyAsync(ld.d_blk_to_ram_slot, ld.blk_to_ram_slot.data(),
                                  static_cast<size_t>(max_blocks) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream);
        };

        for (const int32_t blk : t3_unique_needed) {
            const int32_t vic = pick_victim();
            if (vic < 0) { rollback(); return false; }
            const int32_t old_blk = ld.ram_slot_to_blk[static_cast<size_t>(vic)];
            undo_log.push_back(Undo{vic, old_blk, blk, ld.ram_ref[static_cast<size_t>(vic)],
                                    ld.ram_pin_gen[static_cast<size_t>(vic)], false});
            if (old_blk >= 0) {
                if (!tier3_write_block(qi, old_blk, vic)) { rollback(); return false; }
                ld.blk_on_nvme[static_cast<size_t>(old_blk)]     = 1;
                ld.blk_to_ram_slot[static_cast<size_t>(old_blk)] = -1;
            }
            if (ld.blk_on_nvme[static_cast<size_t>(blk)] != 0) {
                undo_log.back().clobbered = true;
                if (!tier3_read_block(qi, blk, vic)) { rollback(); return false; }
            }
            ld.ram_slot_to_blk[static_cast<size_t>(vic)] = blk;
            ld.blk_to_ram_slot[static_cast<size_t>(blk)] = vic;
            ld.ram_pin_gen[static_cast<size_t>(vic)]     = pgen;
            ld.ram_ref[static_cast<size_t>(vic)]         = 1;
        }
        tier3_file.flush();
        if (!tier3_file.good()) {
            tier3_file.clear();
            rollback();
            return false;
        }
        if (cudaMemcpyAsync(ld.d_blk_to_ram_slot, ld.blk_to_ram_slot.data(),
                            static_cast<size_t>(max_blocks) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            rollback();
            return false;
        }
        return true;
    }

    void reset_tier3_layer_dir(int qi, cudaStream_t stream = nullptr) {
        if (!tier3_enabled || qi < 0 || qi >= n_layers) return;
        auto& ld = layers[static_cast<size_t>(qi)];
        std::fill(ld.blk_to_ram_slot.begin(), ld.blk_to_ram_slot.end(), -1);
        std::fill(ld.ram_slot_to_blk.begin(), ld.ram_slot_to_blk.end(), -1);
        std::fill(ld.ram_ref.begin(), ld.ram_ref.end(), static_cast<uint8_t>(0));
        std::fill(ld.blk_on_nvme.begin(), ld.blk_on_nvme.end(), static_cast<uint8_t>(0));
        std::fill(ld.ram_pin_gen.begin(), ld.ram_pin_gen.end(), 0u);
        ld.ram_cur_pin_gen = 0;
        ld.ram_clock_hand  = 0;
        const int init_map = (std::min)(tier3_ram_blocks, max_blocks);
        for (int b = 0; b < init_map; ++b) {
            ld.blk_to_ram_slot[static_cast<size_t>(b)] = b;
            ld.ram_slot_to_blk[static_cast<size_t>(b)] = b;
        }
        if (stream != nullptr) {
            (void)cudaMemcpyAsync(ld.d_blk_to_ram_slot, ld.blk_to_ram_slot.data(),
                                  static_cast<size_t>(max_blocks) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream);
        } else {
            (void)cudaMemcpy(ld.d_blk_to_ram_slot, ld.blk_to_ram_slot.data(),
                             static_cast<size_t>(max_blocks) * sizeof(int32_t), cudaMemcpyHostToDevice);
        }
    }

    void reset_tier3_dirs() {
        if (!tier3_enabled) return;
        for (int qi = 0; qi < n_layers; ++qi) {
            reset_tier3_layer_dir(qi, nullptr);
        }
    }
};

ColdKvV2Handle* cold_kv_v2_create() { return new ColdKvV2Handle(); }
void cold_kv_v2_destroy(ColdKvV2Handle* h) noexcept { delete h; }

void cold_kv_v2_init_k4v4(
    ColdKvV2Handle* h,
    int n_sparse_layers,
    int Hkv,
    int total_logical_blocks,
    int hot_blocks_per_layer,
    int max_bs,
    int max_topk,
    int io_depth,
    int stride_s,
    const ColdKvTier3ConfigPod* tier3
) {
    if (!h) return;
    h->destroy();
    const auto spec = kernels::deepselect::get_cold_kv_codec_spec(kernels::deepselect::ColdKvCodec::K4V4_4TOK_H2);
    const int page_blks = 1 << spec.page_shift;
    h->n_layers     = n_sparse_layers;
    h->Hkv          = Hkv;
    h->max_blocks   = (std::max)(1, total_logical_blocks);
    h->hot_cap      = (std::max)(page_blks, ((hot_blocks_per_layer + page_blks - 1) / page_blks) * page_blks);
    h->max_bs       = (std::max)(1, (std::min)(max_bs, kernels::deepselect::kMaxBatchV2));
    h->max_topk     = (std::max)(1, max_topk);
    h->io_depth     = (std::max)(2, io_depth);
    h->stride_s     = (std::max)(1, stride_s);
    h->kv_blk_bytes = spec.kv_blk_bytes;
    h->sc_floats    = spec.sc_floats;
    h->blk_shift    = spec.blk_shift;
    h->tok_shift    = spec.tok_shift;
    h->page_shift           = spec.page_shift;
    h->raw_miss_cap         = (std::max)(h->hot_cap, h->max_bs * h->max_topk);
    h->prefix_mirror_blocks = kernels::deepselect::resolve_prefix_mirror_blocks_from_env(
        h->max_bs, h->hot_cap, h->max_blocks, h->tok_shift);

    const size_t blk_kv_b = static_cast<size_t>(Hkv) * static_cast<size_t>(h->kv_blk_bytes);
    const size_t blk_sc_f = static_cast<size_t>(Hkv) * static_cast<size_t>(h->sc_floats);
    const size_t blk_sc_b = blk_sc_f * sizeof(float);

    int ram_blocks_per_layer = h->max_blocks;
    const bool want_t3 = (tier3 != nullptr) && tier3->enabled && (tier3->spill_dir != nullptr) && (tier3->spill_dir[0] != '\0');
    if (want_t3) {
        const size_t rec_b = blk_kv_b; // h_sc stays resident across all max_blocks (logical blk indexing on GPU!)
        const uint64_t required_nvme_b = static_cast<uint64_t>(n_sparse_layers) * static_cast<uint64_t>(h->max_blocks) * static_cast<uint64_t>(rec_b);
        const bool nvme_ok = (tier3->nvme_budget_bytes == 0ULL) || (required_nvme_b <= tier3->nvme_budget_bytes);
        const size_t per_layer_ram_b = (tier3->ram_budget_bytes > 0ULL && n_sparse_layers > 0)
            ? (tier3->ram_budget_bytes / static_cast<size_t>(n_sparse_layers)) : 0ULL;
        if (nvme_ok && per_layer_ram_b > 0ULL && rec_b > 0ULL) {
            const int cap_blks = static_cast<int>(per_layer_ram_b / rec_b);
            ram_blocks_per_layer = (std::max)(h->hot_cap + h->max_bs * h->max_topk, (std::min)(h->max_blocks, cap_blks));
        }
        if (nvme_ok && ram_blocks_per_layer < h->max_blocks) {
            static std::atomic<uint64_t> s_t3_seq{0};
            std::filesystem::path dir(tier3->spill_dir);
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            if (!ec) {
                const uint64_t seq = s_t3_seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
                const uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
#else
                const uint64_t pid = static_cast<uint64_t>(::getpid());
#endif
                h->tier3_spill_path = dir / ("fn_cold_kv_tier3_" + std::to_string(pid) + "_" + std::to_string(seq) + ".spill");
                h->tier3_file.open(h->tier3_spill_path, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
                if (h->tier3_file.is_open()) {
                    h->tier3_enabled      = true;
                    h->tier3_ram_blocks   = ram_blocks_per_layer;
                    h->tier3_blk_kv_bytes = blk_kv_b;
                    h->tier3_blk_sc_bytes = 0ULL;
                    h->tier3_record_bytes = rec_b;
                    h->t3_vram_slot_to_blk.resize(static_cast<size_t>(h->hot_cap), -1);
                } else {
                    h->tier3_spill_path.clear();
                    ram_blocks_per_layer = h->max_blocks;
                }
            } else {
                ram_blocks_per_layer = h->max_blocks;
            }
        }
    }

    const int alloc_ram_blks = h->tier3_enabled ? h->tier3_ram_blocks : h->max_blocks;
    h->layers.resize(static_cast<size_t>(n_sparse_layers));
    for (int qi = 0; qi < n_sparse_layers; ++qi) {
        auto& ld = h->layers[static_cast<size_t>(qi)];
        if (cudaHostAlloc(&ld.h_kv, static_cast<size_t>(alloc_ram_blks) * blk_kv_b, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&ld.d_host_kv_uva, ld.h_kv, 0) != cudaSuccess ||
            cudaHostAlloc(&ld.h_sc, static_cast<size_t>(h->max_blocks) * blk_sc_f * sizeof(float), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&ld.d_host_sc_uva, ld.h_sc, 0) != cudaSuccess ||
            cudaMalloc(&ld.d_blk_to_slot,  static_cast<size_t>(h->max_blocks) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&ld.d_slot_to_blk,  static_cast<size_t>(h->hot_cap) * sizeof(int32_t))    != cudaSuccess ||
            cudaMalloc(&ld.d_slot_dirty,   static_cast<size_t>(h->hot_cap) * sizeof(uint8_t))    != cudaSuccess ||
            cudaMalloc(&ld.d_slot_ref,     static_cast<size_t>(h->hot_cap) * sizeof(uint8_t))    != cudaSuccess ||
            cudaMalloc(&ld.d_slot_pin_gen, static_cast<size_t>(h->hot_cap) * sizeof(uint32_t))   != cudaSuccess ||
            cudaMalloc(&ld.d_clock_hand,   sizeof(int32_t))                                      != cudaSuccess ||
            cudaMalloc(&ld.d_cur_pin_gen,  sizeof(uint32_t))                                     != cudaSuccess) {
            h->destroy();
            throw std::runtime_error("ColdKvV2Handle: allocation failed for Host-RAM UVA slab or layer directory");
        }
        if (h->tier3_enabled) {
            if (cudaMalloc(&ld.d_blk_to_ram_slot, static_cast<size_t>(h->max_blocks) * sizeof(int32_t)) != cudaSuccess) {
                h->destroy();
                throw std::runtime_error("ColdKvV2Handle: allocation failed for Tier-3 d_blk_to_ram_slot");
            }
            ld.blk_to_ram_slot.assign(static_cast<size_t>(h->max_blocks), -1);
            ld.ram_slot_to_blk.assign(static_cast<size_t>(h->tier3_ram_blocks), -1);
            ld.ram_ref.assign(static_cast<size_t>(h->tier3_ram_blocks), static_cast<uint8_t>(0));
            ld.blk_on_nvme.assign(static_cast<size_t>(h->max_blocks), static_cast<uint8_t>(0));
            ld.ram_pin_gen.assign(static_cast<size_t>(h->tier3_ram_blocks), 0u);
        }
    }

    const size_t prev_elems = static_cast<size_t>(n_sparse_layers) * static_cast<size_t>(h->max_bs) * static_cast<size_t>(h->max_topk);
    const bool ok =
        cudaMalloc(&h->d_evict_slot,     static_cast<size_t>(h->hot_cap) * sizeof(int32_t))      == cudaSuccess &&
        cudaMalloc(&h->d_evict_blk,      static_cast<size_t>(h->hot_cap) * sizeof(int32_t))      == cudaSuccess &&
        cudaMalloc(&h->d_miss_slot,      static_cast<size_t>(h->hot_cap) * sizeof(int32_t))      == cudaSuccess &&
        cudaMalloc(&h->d_miss_blk,       static_cast<size_t>(h->hot_cap) * sizeof(int32_t))      == cudaSuccess &&
        cudaMalloc(&h->d_raw_miss_idx,   static_cast<size_t>(h->raw_miss_cap) * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&h->d_raw_miss_blk,   static_cast<size_t>(h->raw_miss_cap) * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&h->d_xfer_counts,    3 * sizeof(int32_t))                                    == cudaSuccess &&
        cudaMalloc(&h->d_sparse_slots,   static_cast<size_t>(h->max_bs) * h->max_topk * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&h->d_prev_hot_slots, prev_elems * sizeof(int32_t))                           == cudaSuccess &&
        cudaMalloc(&h->d_price,          static_cast<size_t>(n_sparse_layers) * sizeof(float))   == cudaSuccess &&
        cudaMalloc(&h->d_delta,          static_cast<size_t>(h->max_bs) * sizeof(float))         == cudaSuccess &&
        cudaMemset(h->d_prev_hot_slots,  0, prev_elems * sizeof(int32_t))                        == cudaSuccess &&
        cudaStreamCreateWithFlags(&h->st_io, cudaStreamNonBlocking)                              == cudaSuccess;
    if (!ok) {
        h->destroy();
        throw std::runtime_error("ColdKvV2Handle: allocation failed for shared DeepSelect v2 state");
    }
    h->ev_reqs_ready.assign(static_cast<size_t>(n_sparse_layers), nullptr);
    h->ev_io_done.assign(static_cast<size_t>(n_sparse_layers), nullptr);
    for (int qi = 0; qi < n_sparse_layers; ++qi) {
        if (cudaEventCreateWithFlags(&h->ev_reqs_ready[static_cast<size_t>(qi)], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&h->ev_io_done[static_cast<size_t>(qi)],    cudaEventDisableTiming) != cudaSuccess) {
            h->destroy();
            throw std::runtime_error("ColdKvV2Handle: cudaEventCreateWithFlags failed");
        }
    }
    cold_kv_v2_reset(h);
}

bool cold_kv_v2_tier3_enabled(const ColdKvV2Handle* h) noexcept {
    return (h != nullptr) && h->tier3_enabled;
}

bool cold_kv_v2_stage_tier3_blocks(
    ColdKvV2Handle* h, int qi, const int32_t* host_needed_blks, int count, cudaStream_t stream
) {
    if (!h || !h->tier3_enabled) return true;
    return h->stage_tier3_blocks(qi, host_needed_blks, count, stream);
}

int32_t* cold_kv_v2_d_blk_to_ram_slot(const ColdKvV2Handle* h, int qi) noexcept {
    if (!h || !h->tier3_enabled || qi < 0 || qi >= h->n_layers) return nullptr;
    return h->layers[static_cast<size_t>(qi)].d_blk_to_ram_slot;
}

void cold_kv_v2_reset(ColdKvV2Handle* h) {
    if (!h) return;
    h->reset_tier3_dirs();
    for (int qi = 0; qi < h->n_layers; ++qi) {
        kernels::deepselect::launch_deepselect_v2_reset(h->make_desc(qi, nullptr, nullptr), nullptr, false);
    }
    cudaDeviceSynchronize();
}

void cold_kv_v2_reset_layer(ColdKvV2Handle* h, int qi, cudaStream_t stream) {
    if (!h || qi < 0 || qi >= h->n_layers) return;
    h->reset_tier3_layer_dir(qi, stream);
    kernels::deepselect::launch_deepselect_v2_reset(h->make_desc(qi, nullptr, nullptr), stream, false);
}

void cold_kv_v2_flush_linear_k4v4_to_uva(
    const uint8_t* d_linear_kv,
    const float* d_linear_sc,
    uint8_t* d_host_kv_uva,
    float* d_host_sc_uva,
    int blk_beg,
    int blk_end,
    int Hkv,
    cudaStream_t stream
) {
    if (d_linear_kv == nullptr || d_host_kv_uva == nullptr || blk_end <= blk_beg || Hkv <= 0) return;
    const int n_blks = blk_end - blk_beg;
    const int ctas   = (n_blks < kernels::deepselect::kUvaCopyCtas) ? n_blks : kernels::deepselect::kUvaCopyCtas;
    fn_flush_linear_k4v4_to_uva_kernel<<<ctas, 128, 0, stream>>>(
        d_linear_kv, d_linear_sc, d_host_kv_uva, d_host_sc_uva, blk_beg, blk_end, Hkv);
}

cudaStream_t cold_kv_v2_io_stream(const ColdKvV2Handle* h) noexcept { return h ? h->st_io : nullptr; }
int cold_kv_v2_hot_cap(const ColdKvV2Handle* h) noexcept { return h ? h->hot_cap : 0; }
int cold_kv_v2_max_blocks(const ColdKvV2Handle* h) noexcept { return h ? h->max_blocks : 0; }
uint8_t* cold_kv_v2_host_kv_ptr(const ColdKvV2Handle* h, int qi) noexcept {
    return (h && qi >= 0 && qi < h->n_layers) ? h->layers[static_cast<size_t>(qi)].h_kv : nullptr;
}
float* cold_kv_v2_host_sc_ptr(const ColdKvV2Handle* h, int qi) noexcept {
    return (h && qi >= 0 && qi < h->n_layers) ? h->layers[static_cast<size_t>(qi)].h_sc : nullptr;
}
uint8_t* cold_kv_v2_d_host_kv_uva(const ColdKvV2Handle* h, int qi) noexcept {
    return (h && qi >= 0 && qi < h->n_layers) ? h->layers[static_cast<size_t>(qi)].d_host_kv_uva : nullptr;
}
float* cold_kv_v2_d_host_sc_uva(const ColdKvV2Handle* h, int qi) noexcept {
    return (h && qi >= 0 && qi < h->n_layers) ? h->layers[static_cast<size_t>(qi)].d_host_sc_uva : nullptr;
}
int32_t* cold_kv_v2_d_blk_to_slot(const ColdKvV2Handle* h, int qi) noexcept {
    return (h && qi >= 0 && qi < h->n_layers) ? h->layers[static_cast<size_t>(qi)].d_blk_to_slot : nullptr;
}
int32_t* cold_kv_v2_d_sparse_hot_slots(const ColdKvV2Handle* h) noexcept { return h ? h->d_sparse_slots : nullptr; }
int32_t* cold_kv_v2_d_prev_hot_slots(const ColdKvV2Handle* h, int qi) noexcept {
    if (!h || !h->d_prev_hot_slots || qi < 0 || qi >= h->n_layers) return nullptr;
    return h->d_prev_hot_slots + static_cast<size_t>(qi) * static_cast<size_t>(h->max_bs) * static_cast<size_t>(h->max_topk);
}
float* cold_kv_v2_d_price(const ColdKvV2Handle* h) noexcept { return h ? h->d_price : nullptr; }
int32_t* cold_kv_v2_d_xfer_counts(const ColdKvV2Handle* h) noexcept { return h ? h->d_xfer_counts : nullptr; }

void indexer_q_norm_rope_lerp_quant(
    const __half* qk_raw, const float* q_norm, const int32_t* pos_ids,
    int32_t* q_i8x4, float* q_sc, float* k_raw_ring,
    __half* d_q_prev, int32_t* d_q_prev_valid,
    int T, float rope_theta, float eps, int raw_ring_mask,
    bool fold_scale, bool lerp_prev, bool save_prev, cudaStream_t stream
) {
    if (T <= 0) return;
    const unsigned int gy = (k_raw_ring != nullptr) ? 5u : 4u;
    fn_idx_q_norm_rope_lerp_quant_kernel<<<dim3(static_cast<unsigned int>(T), gy), 32, 0, stream>>>(
        qk_raw, q_norm, pos_ids, q_i8x4, q_sc, k_raw_ring, d_q_prev, d_q_prev_valid,
        T, rope_theta, eps, raw_ring_mask, fold_scale, lerp_prev, save_prev);
}

void idx_score_dev_pos_mask_tail(
    const int32_t* q_i8x4, const float* q_sc, const int32_t* k_blk_i8x4, const float* k_blk_sc,
    const int32_t* pos_ids, const int32_t* tail_page_ids, int tail_pages,
    float* scores_out, int32_t* d_row_lens_out,
    int T, int score_stride, int idx_gx, const int32_t* d_prefix_len, cudaStream_t stream
) {
    if (T <= 0 || idx_gx <= 0) return;
    fn_idx_score_dev_pos_mask_tail_kernel<<<dim3(static_cast<unsigned int>(idx_gx), static_cast<unsigned int>(T)), 256, 0, stream>>>(
        q_i8x4, q_sc, k_blk_i8x4, k_blk_sc, pos_ids, tail_page_ids, tail_pages,
        scores_out, d_row_lens_out, T, score_stride, d_prefix_len);
}

void deepselect_v2_residency_bonus(
    ColdKvV2Handle* h, int qi,
    float* d_logits, const int32_t* d_row_lens,
    int T, int n_cols, int score_stride, float base_scale, cudaStream_t stream
) {
    if (!h || qi < 0 || qi >= h->n_layers || T <= 0 || n_cols <= 0) return;
    kernels::deepselect::launch_deepselect_v2_residency_bonus(
        d_logits, h->layers[static_cast<size_t>(qi)].d_blk_to_slot, nullptr,
        d_row_lens, h->d_price, h->d_delta, qi, T, n_cols, score_stride, h->max_blocks,
        h->blk_shift, base_scale, stream);
}

void deepselect_v2_zero_xfer_counts(ColdKvV2Handle* h, cudaStream_t stream) {
    if (!h || !h->d_xfer_counts) return;
    fn_zero_xfer_counts_kernel<<<1, 32, 0, stream>>>(h->d_xfer_counts);
}

void deepselect_v2_prefetch_plan_solo(
    ColdKvV2Handle* h, int qi,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_selected_ids, const int32_t* d_pos_ids, const int32_t* d_prefix_len,
    int32_t* d_row_valid_k_scratch, int tail_pages,
    int T, int sblk_stride,
    int stride_s, const int32_t* d_step_idx,
    bool record_reqs_ready_ev, cudaStream_t st_prod
) {
    if (!h || qi < 0 || qi >= h->n_layers || T <= 0 || sblk_stride <= 0) return;
    fn_compute_valid_k_kernel<<<1, 64, 0, st_prod>>>(
        d_pos_ids, d_prefix_len, d_row_valid_k_scratch, T, tail_pages, sblk_stride);
    auto desc = h->make_desc(qi, d_hot_kv, d_hot_sc);
    desc.d_prev_hot_slots = nullptr; // L-3 never overwrites Layer-L persistent d_prev_hot_slots!
    cudaEvent_t ev = record_reqs_ready_ev ? h->ev_reqs_ready[static_cast<size_t>(qi)] : nullptr;
    kernels::deepselect::launch_deepselect_v2_prefetch_plan(
        desc, d_selected_ids, d_row_valid_k_scratch, nullptr, h->d_sparse_slots,
        T, sblk_stride, st_prod, ev, stride_s, d_step_idx, 0, nullptr, /*run_update_price=*/true);
}

void deepselect_v2_record_reqs_ready(ColdKvV2Handle* h, int qi, cudaStream_t st_prod) {
    if (!h || qi < 0 || qi >= h->n_layers) return;
    cudaEventRecord(h->ev_reqs_ready[static_cast<size_t>(qi)], st_prod);
}

void deepselect_v2_io_async(ColdKvV2Handle* h, int qi, uint8_t* d_hot_kv, float* d_hot_sc) {
    if (!h || qi < 0 || qi >= h->n_layers) return;
    const auto desc = h->make_desc(qi, d_hot_kv, d_hot_sc);
    kernels::deepselect::launch_deepselect_v2_io_async(
        desc, h->st_io, h->ev_reqs_ready[static_cast<size_t>(qi)], h->ev_io_done[static_cast<size_t>(qi)]);
}

void deepselect_v2_wait_io(ColdKvV2Handle* h, int qi, cudaStream_t st_cons) {
    if (!h || qi < 0 || qi >= h->n_layers) return;
    kernels::deepselect::launch_deepselect_v2_wait_io(st_cons, h->ev_io_done[static_cast<size_t>(qi)]);
}

void deepselect_v2_score_resident_and_tail(
    ColdKvV2Handle* h, int qi,
    const int32_t* q_i8x4, const float* q_sc,
    const int32_t* k_blk_i8x4, const float* k_blk_sc,
    const int32_t* pos_ids, const int32_t* d_prefix_len,
    const int32_t* tail_page_ids, int tail_pages,
    float* scores_out, int32_t* d_row_lens_scratch,
    int T, int n_cols, int score_stride, cudaStream_t stream
) {
    if (!h || qi < 0 || qi >= h->n_layers || T <= 0 || n_cols <= 0) return;
    fn_compute_row_lens_kernel<<<1, 64, 0, stream>>>(pos_ids, d_prefix_len, d_row_lens_scratch, T);
    kernels::deepselect::launch_deepselect_v2_score_resident_i8(
        q_i8x4, q_sc, k_blk_i8x4, k_blk_sc,
        h->layers[static_cast<size_t>(qi)].d_blk_to_slot,
        nullptr, nullptr, d_row_lens_scratch,
        scores_out, T, n_cols, score_stride, h->max_blocks, h->blk_shift, 1.0f, stream);
    if (tail_page_ids != nullptr && tail_pages > 0) {
        const int gx_tail = (tail_pages * 128 + 7) / 8;
        fn_idx_score_tail_blocks_kernel<<<dim3(static_cast<unsigned int>(gx_tail), static_cast<unsigned int>(T)), 256, 0, stream>>>(
            q_i8x4, q_sc, k_blk_i8x4, k_blk_sc, pos_ids, d_prefix_len, tail_page_ids, tail_pages,
            scores_out, T, score_stride);
    }
}

void deepselect_v2_lookup_resident_slots_solo(
    ColdKvV2Handle* h, int qi,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_selected_ids, const int32_t* d_pos_ids, const int32_t* d_prefix_len,
    int32_t* d_row_valid_k_scratch, int tail_pages,
    int32_t* d_hot_slots_out, int T, int sblk_stride,
    int stride_s, const int32_t* d_step_idx, cudaStream_t stream
) {
    if (!h || qi < 0 || qi >= h->n_layers || T <= 0 || sblk_stride <= 0) return;
    fn_compute_valid_k_kernel<<<1, 64, 0, stream>>>(
        d_pos_ids, d_prefix_len, d_row_valid_k_scratch, T, tail_pages, sblk_stride);
    const auto desc = h->make_desc(qi, d_hot_kv, d_hot_sc);
    int32_t* dst = (d_hot_slots_out != nullptr) ? d_hot_slots_out : desc.d_prev_hot_slots;
    kernels::deepselect::launch_deepselect_v2_lookup_resident_slots(
        desc, d_selected_ids, d_row_valid_k_scratch, nullptr, dst,
        T, sblk_stride, stream, stride_s, d_step_idx, 0, desc.d_prev_hot_slots, /*touch_ref=*/true);
}

void deepselect_v2_ensure_dense_history(
    ColdKvV2Handle* h, int qi,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_pos_ids, const int32_t* d_prefix_len,
    int32_t* d_dense_ids_scratch, int32_t* d_dense_valid_k_scratch,
    int32_t* d_hot_slots_out, int T, int tail_pages, int idx_budget, cudaStream_t stream
) {
    if (!h || qi < 0 || qi >= h->n_layers || T <= 0) return;
    fn_ensure_dense_history_prep_kernel<<<1, 128, 0, stream>>>(
        d_pos_ids, d_prefix_len, d_dense_ids_scratch, d_dense_valid_k_scratch, T, tail_pages, idx_budget);
    auto desc = h->make_desc(qi, d_hot_kv, d_hot_sc);
    int32_t* dst = (d_hot_slots_out != nullptr) ? d_hot_slots_out : desc.d_prev_hot_slots;
    desc.d_prev_hot_slots = nullptr; // Never zero dst in sparse mode (when valid_k == 0)!
    kernels::deepselect::launch_deepselect_v2_prefetch_plan(
        desc, d_dense_ids_scratch, d_dense_valid_k_scratch, nullptr, h->d_sparse_slots,
        /*bs=*/1, /*topk=*/kIdxTopKBlk, stream, nullptr,
        /*stride_s_override=*/1, nullptr, 0, nullptr, /*run_update_price=*/false);
    kernels::deepselect::launch_deepselect_v2_io_async(desc, stream, nullptr, nullptr);
    fn_copy_dense_slots_if_needed_kernel<<<1, 128, 0, stream>>>(
        d_dense_valid_k_scratch, h->d_sparse_slots, dst);
}

void deepselect_v2_resolve_sync(
    ColdKvV2Handle* h, int qi,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_selected_ids, const int32_t* d_row_valid_k,
    int32_t* d_hot_slots_out, int bs, int topk, cudaStream_t stream
) {
    if (!h || qi < 0 || qi >= h->n_layers || bs <= 0 || topk <= 0) return;
    const auto desc = h->make_desc(qi, d_hot_kv, d_hot_sc);
    int32_t* dst = (d_hot_slots_out != nullptr) ? d_hot_slots_out : h->d_sparse_slots;
    kernels::deepselect::launch_deepselect_v2_prefetch_plan(
        desc, d_selected_ids, d_row_valid_k, nullptr, dst,
        bs, topk, stream, nullptr, /*stride_s_override=*/1, nullptr, 0, /*d_prev=*/dst, /*run_update_price=*/false);
    kernels::deepselect::launch_deepselect_v2_io_async(desc, stream, nullptr, nullptr);
}

void deepselect_v2_prefetch_plan_batch(
    ColdKvV2Handle* h, int qi,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_global_blks, const int32_t* d_row_valid_k,
    int32_t* d_hot_slots_out, int bs, int topk,
    int stride_s, const int32_t* d_step_idx,
    bool record_reqs_ready_ev, cudaStream_t st_prod
) {
    if (!h || qi < 0 || qi >= h->n_layers || bs <= 0 || topk <= 0) return;
    auto desc = h->make_desc(qi, d_hot_kv, d_hot_sc);
    desc.d_prev_hot_slots = nullptr;
    cudaEvent_t ev = record_reqs_ready_ev ? h->ev_reqs_ready[static_cast<size_t>(qi)] : nullptr;
    int32_t* dst = (d_hot_slots_out != nullptr) ? d_hot_slots_out : h->d_sparse_slots;
    kernels::deepselect::launch_deepselect_v2_prefetch_plan(
        desc, d_global_blks, d_row_valid_k, nullptr, dst,
        bs, topk, st_prod, ev, stride_s, d_step_idx, 0, nullptr, /*run_update_price=*/true);
}

void deepselect_v2_lookup_resident_slots_batch(
    ColdKvV2Handle* h, int qi,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_global_blks, const int32_t* d_row_valid_k,
    int32_t* d_hot_slots_out, int bs, int topk,
    int stride_s, const int32_t* d_step_idx, cudaStream_t stream
) {
    if (!h || qi < 0 || qi >= h->n_layers || bs <= 0 || topk <= 0) return;
    const auto desc = h->make_desc(qi, d_hot_kv, d_hot_sc);
    int32_t* dst = (d_hot_slots_out != nullptr) ? d_hot_slots_out : desc.d_prev_hot_slots;
    kernels::deepselect::launch_deepselect_v2_lookup_resident_slots(
        desc, d_global_blks, d_row_valid_k, nullptr, dst,
        bs, topk, stream, stride_s, d_step_idx, 0, desc.d_prev_hot_slots, /*touch_ref=*/true,
        /*miss_sentinel=*/-1);
}

void deepselect_v2_advance_step(int32_t* d_step_idx, cudaStream_t stream, int32_t delta) {
    kernels::deepselect::launch_deepselect_v2_advance_step(d_step_idx, stream, delta);
}

void stride_patch_tail_blk(
    const int32_t* d_pos_ids, const int32_t* d_prefix_len,
    int32_t* d_sparse_blks, int32_t* d_hot_slots,
    int T, int sblk_stride, int topk_blk,
    int stride_s, const int32_t* d_step_idx, cudaStream_t stream
) {
    if (T <= 0 || stride_s <= 1 || d_step_idx == nullptr || d_sparse_blks == nullptr) return;
    fn_stride_patch_tail_blk_kernel<<<1, 64, 0, stream>>>(
        d_pos_ids, d_prefix_len, d_sparse_blks, d_hot_slots, T, sblk_stride, topk_blk, stride_s, d_step_idx);
}

cudaError_t set_yarn_rope_params(float rope_theta, float factor, int orig_max_pos) {
    return optc::kernels::yarn_rope::upload_yarn_rope_params_this_tu(rope_theta, factor, orig_max_pos);
}

} // namespace optc::fn_launch
