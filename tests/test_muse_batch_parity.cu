// Phylotic v3 D1 Phase 2 — Standalone L1/L2 GPU Parity & Stress Test
// (`tests/test_muse_batch_parity.cu`)
//
// Compiles standalone via `phylotic_add_cuda_test` by including:
//   - `optc/paged_kv_pool.hpp`
//   - `dense_hybrid_attn.cuh`
//   - `dense_hybrid_batch_attn.cuh`
//
// Verifies all 6 mandatory Phase 2 Muse-Glimmer-1.5-30B Continuous Batching suites:
//   Suite 1: Batched SWA-2048 Decode & Varlen Parity vs Solo (`LazySlotStateSlab`,
//            `c=8` & `c=64`, mixed positions `1..2500` wrapping `W=2048`, Lock #4 no-overwrite,
//            non-pow2 `ring_cap=2112`, `Slot[0]` alias exact parity).
//   Suite 2: Batched Global NoPE Paged KV Parity across ALL 4 KV modes (`BF16`, `K8V8`,
//            `K4V4`, `NVFP4`) on real `VmmPagedBlockPool` (`13L x 2` packed in 1 VMM arena),
//            `c=16` multi-page decode + varlen + `gather_emit_rows`.
//   Suite 3: Dummy Bucket Padding (`slot_id = -1`) 0-Bit Invariance across all 11 buckets
//            `{1,2,4,8,16,24,32,40,48,56,64}` + `10x` Captured CUDA Graph Replay Determinism.
//   Suite 4: Batched Sampler Parity (exact greedy tie-breaking, Philox4x32-10 sampled parity
//            across heterogeneous temp/top_k/top_p/min_p/seeds, sparse CSR penalties,
//            `d_emit_slot[r] < 0 -> -1`, mapped host output, `V=202048` & odd `V=10003`).
//   Suite 5: Solo -> Paged Global KV D2D Migration (`launch_dense_copy_solo_global_to_paged`)
//            byte-exact `13L` multi-page verification across `K8V8`/`K4V4`/`BF16`/`NVFP4`
//            + post-migration attention parity + 0 leaked pages.
//   Suite 6: 64-Slot Interleaved Pool Stress & Mid-Prefill Cancel Leak Check (cancel 32/64
//            mid-prefill, churn freed slots, verify 32 survivors bit-identical `diff_bits == 0`
//            vs uninterrupted run, 0 leaked pages, `active_slots == 0`, 0 CUDA errors).

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "optc/paged_kv_pool.hpp"
#include "dense_hybrid_attn.cuh"
#include "dense_hybrid_batch_attn.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

namespace solo = optc::kernels;
namespace db   = optc::kernels::dense_batch;

// ============================================================================
// Compile-Time ABI Verification (`PagedKvDeviceView` == `DenseBatchGlobalKvDesc`)
// ============================================================================
static_assert(sizeof(optc::PagedKvDeviceView) == sizeof(db::DenseBatchGlobalKvDesc),
              "PagedKvDeviceView and DenseBatchGlobalKvDesc must be ABI-identical");
static_assert(offsetof(optc::PagedKvDeviceView, pool_base) == offsetof(db::DenseBatchGlobalKvDesc, pool_base),
              "pool_base offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, d_block_tables) == offsetof(db::DenseBatchGlobalKvDesc, d_block_tables),
              "d_block_tables offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, bt_stride) == offsetof(db::DenseBatchGlobalKvDesc, bt_stride),
              "bt_stride offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, max_slots) == offsetof(db::DenseBatchGlobalKvDesc, max_slots),
              "max_slots offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, num_layers) == offsetof(db::DenseBatchGlobalKvDesc, num_layers),
              "num_layers offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, page_tokens) == offsetof(db::DenseBatchGlobalKvDesc, page_tokens),
              "page_tokens offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, num_sub_tensors) == offsetof(db::DenseBatchGlobalKvDesc, num_sub_tensors),
              "num_sub_tensors offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, page_stride_bytes) == offsetof(db::DenseBatchGlobalKvDesc, page_stride_bytes),
              "page_stride_bytes offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, layer_stride_bytes) == offsetof(db::DenseBatchGlobalKvDesc, layer_stride_bytes),
              "layer_stride_bytes offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, sub_offsets) == offsetof(db::DenseBatchGlobalKvDesc, sub_offsets),
              "sub_offsets offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, sub_bytes) == offsetof(db::DenseBatchGlobalKvDesc, sub_bytes),
              "sub_bytes offset mismatch");

#define CHECK_CUDA(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n",                                \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_err));                   \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK(cond, msg, ...)                                                                    \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);  \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

constexpr int   kHq             = 32;
constexpr int   kHkv            = 2;
constexpr int   kHeadDim        = 128;
constexpr int   kSwaWindow      = 2048;
constexpr int   kGlobalLayers   = 13;
constexpr int   kPageTokens     = 512;
constexpr float kRopeTheta      = 500000.0f;
constexpr float kQkScaleFactor  = 3.87f;
constexpr float kEps            = 1e-5f;
constexpr int   kCq             = kHq * kHeadDim;                 // 4096
constexpr int   kCkv            = kHkv * kHeadDim;                // 256
constexpr int   kRowStrideGated = 2 * kCq + 2 * kCkv;             // 8704
constexpr int   kGraphBuckets[db::kDenseBatchNumGraphBuckets] = {
    1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64
};

inline db::DenseBatchGlobalKvDesc to_batch_kv_desc(const optc::PagedKvDeviceView& v) noexcept {
    db::DenseBatchGlobalKvDesc d{};
    d.pool_base          = v.pool_base;
    d.d_block_tables     = v.d_block_tables;
    d.bt_stride          = v.bt_stride;
    d.max_slots          = v.max_slots;
    d.num_layers         = v.num_layers;
    d.page_tokens        = v.page_tokens;
    d.num_sub_tensors    = v.num_sub_tensors;
    d.page_stride_bytes  = v.page_stride_bytes;
    d.layer_stride_bytes = v.layer_stride_bytes;
    for (int s = 0; s < db::kDenseBatchMaxSubTensors; ++s) {
        d.sub_offsets[s] = v.sub_offsets[s];
        d.sub_bytes[s]   = v.sub_bytes[s];
    }
    return d;
}

inline solo::DenseKvMode to_solo_kv_mode(db::DenseKvMode m) noexcept {
    switch (m) {
        case db::DENSE_KV_BF16:  return solo::DENSE_KV_BF16;
        case db::DENSE_KV_K8V8:  return solo::DENSE_KV_K8V8;
        case db::DENSE_KV_K4V4:  return solo::DENSE_KV_K4V4;
        case db::DENSE_KV_NVFP4: return solo::DENSE_KV_NVFP4;
    }
    return solo::DENSE_KV_BF16;
}

inline const char* kv_mode_name(db::DenseKvMode m) noexcept {
    switch (m) {
        case db::DENSE_KV_BF16:  return "BF16";
        case db::DENSE_KV_K8V8:  return "K8V8";
        case db::DENSE_KV_K4V4:  return "K4V4";
        case db::DENSE_KV_NVFP4: return "NVFP4";
    }
    return "UNKNOWN";
}

inline std::pair<size_t, size_t> global_page_sub_bytes(db::DenseKvMode mode, int Hkv = kHkv) noexcept {
    if (mode == db::DENSE_KV_BF16) {
        const size_t b = static_cast<size_t>(Hkv) * 512ULL * kHeadDim * sizeof(__nv_bfloat16); // 262,144 B
        return {b, b};
    }
    if (mode == db::DENSE_KV_K8V8) {
        const size_t q  = static_cast<size_t>(Hkv) * 128ULL * 256ULL * sizeof(uint32_t); // 262,144 B
        const size_t sc = static_cast<size_t>(Hkv) * 128ULL * 8ULL   * sizeof(float);    //   8,192 B
        return {q, sc};
    }
    if (mode == db::DENSE_KV_K4V4) {
        const size_t q  = static_cast<size_t>(Hkv) * 128ULL * 128ULL * sizeof(uint32_t); // 131,072 B
        const size_t sc = static_cast<size_t>(Hkv) * 128ULL * 8ULL   * sizeof(float);    //   8,192 B
        return {q, sc};
    }
    // DENSE_KV_NVFP4 (72 B/head = 64 B E2M1 + 8 B E4M3FN)
    const size_t q  = static_cast<size_t>(Hkv) * 128ULL * 128ULL * sizeof(uint32_t); // 131,072 B
    const size_t sc = static_cast<size_t>(Hkv) * 128ULL * 16ULL  * sizeof(float);    //  16,384 B
    return {q, sc};
}

// ============================================================================
// Comparison & Numeric Utilities
// ============================================================================
struct DiffMetrics {
    float  max_abs   = 0.0f;
    double rel_l2    = 0.0;
    double cos_sim   = 1.0;
    int    n_nan_inf = 0;
    size_t diff_bits = 0;
};

inline uint16_t bf16_to_u16(__nv_bfloat16 b) noexcept {
    uint16_t u = 0;
    std::memcpy(&u, &b, sizeof(u));
    return u;
}

inline DiffMetrics compare_bf16(const __nv_bfloat16* got, const __nv_bfloat16* ref, size_t n) {
    DiffMetrics m{};
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t ua = bf16_to_u16(got[i]);
        const uint16_t ub = bf16_to_u16(ref[i]);
        if (ua != ub) ++m.diff_bits;
        const float fa = __bfloat162float(got[i]);
        const float fb = __bfloat162float(ref[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            ++m.n_nan_inf;
            continue;
        }
        const float ad = std::fabs(fa - fb);
        if (ad > m.max_abs) m.max_abs = ad;
        const double da = static_cast<double>(fa);
        const double dbv = static_cast<double>(fb);
        num += (da - dbv) * (da - dbv);
        den += dbv * dbv;
        dot += da * dbv;
        na  += da * da;
        nb  += dbv * dbv;
    }
    m.rel_l2  = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return m;
}

// ============================================================================
// Deterministic Synthetic Data Generators (GPU-side for fast multi-slot fill)
// ============================================================================
__device__ __forceinline__ float hash_sym_f32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (static_cast<float>(x & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f);
}

// Generates deterministic BF16 QKV_G rows keyed strictly by (slot_tag, pos_tag, seed).
// Uses realistic V magnitude (~0.20) so attention outputs sit in realistic normalized range
// (|y| <= 0.12 where BF16 1-ULP <= 5e-4), while Q/K are unit-RMS normalized by the prep kernels.
static __global__ void fill_qkvg_rows_kernel(
    __nv_bfloat16*       QKV_G,
    const int32_t*       d_slot_tags,
    const int32_t*       d_pos_tags,
    int n_rows, int Hq, int Hkv, int row_stride, uint32_t seed
) {
    const int r = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    if (r >= n_rows || c >= row_stride) return;

    const int slot_tag = d_slot_tags[r];
    const int pos_tag  = d_pos_tags[r];
    const int C_q  = Hq * 128;
    const int C_kv = Hkv * 128;

    const uint32_t k = seed
                     ^ (static_cast<uint32_t>(slot_tag + 17) * 2654435761u)
                     ^ (static_cast<uint32_t>(pos_tag + 31)  * 2246822519u)
                     ^ (static_cast<uint32_t>(c)             * 3266489917u);
    float val = 0.0f;
    if (c < C_q) {
        const int h = c >> 7;
        const int d = c & 127;
        const float ph = static_cast<float>(d) * 0.17f + static_cast<float>(h + slot_tag * 3) * 0.29f;
        val = 1.15f * cosf(ph) + 0.55f * sinf(ph * 0.5f + static_cast<float>(pos_tag & 15) * 0.23f)
            + 0.35f * hash_sym_f32(k);
    } else if (c < C_q + C_kv) {
        const int h = (c - C_q) >> 7;
        const int d = (c - C_q) & 127;
        const float ph = static_cast<float>(d) * 0.17f + static_cast<float>(h * 5 + slot_tag * 3) * 0.29f;
        val = 1.15f * cosf(ph + static_cast<float>(pos_tag & 7) * 0.19f)
            + 0.50f * sinf(ph * 0.5f)
            + 0.35f * hash_sym_f32(k);
    } else if (c < C_q + 2 * C_kv) {
        const int h = (c - C_q - C_kv) >> 7;
        const int d = (c - C_q - C_kv) & 127;
        const float base = 0.12f * sinf(static_cast<float>(d) * 0.19f + static_cast<float>(slot_tag + h * 7) * 0.41f)
                         + 0.09f * hash_sym_f32(k ^ 0x517CC1B7u);
        val = base;
    } else {
        // Gate
        val = hash_sym_f32(k ^ 0x9E3779B9u) * 1.6f;
    }
    QKV_G[static_cast<size_t>(r) * row_stride + c] = __float2bfloat16(val);
}

// Fill an SWA ring [Hkv, ring_cap, 128] for positions [beg_pos .. end_pos - 1] deterministically.
static __global__ void fill_swa_ring_history_kernel(
    __nv_bfloat16* K_ring,
    __nv_bfloat16* V_ring,
    int beg_pos, int end_pos, int Hkv, int ring_cap,
    int slot_tag, uint32_t seed
) {
    const int idx = static_cast<int>(blockIdx.x);
    const int hkv = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(threadIdx.x); // 0..127
    const int pos = beg_pos + idx;
    if (pos >= end_pos || hkv >= Hkv) return;

    const uint32_t key = seed
                       ^ (static_cast<uint32_t>(slot_tag + 13) * 73856093u)
                       ^ (static_cast<uint32_t>(pos + 7)       * 19349663u)
                       ^ (static_cast<uint32_t>(hkv + 3)       * 83492791u)
                       ^ (static_cast<uint32_t>(d)             * 2654435761u);
    float kv = 0.9f * cosf(static_cast<float>(d) * 0.17f + static_cast<float>((pos + slot_tag * 5) & 31) * 0.21f)
             + 0.45f * hash_sym_f32(key);
    float vv = 0.12f * sinf(static_cast<float>(d) * 0.23f + static_cast<float>(slot_tag + hkv * 11) * 0.37f)
             + 0.09f * hash_sym_f32(key ^ 0x517CC1B7u);

    __shared__ float sh_ss[4];
    float ss = kv * kv;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_ss[d >> 5] = ss;
    __syncthreads();
    kv *= rsqrtf((sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3]) * (1.0f / 128.0f) + 1e-5f);

    const int rslot = ((ring_cap & (ring_cap - 1)) == 0) ? (pos & (ring_cap - 1)) : (pos % ring_cap);
    const size_t off = (static_cast<size_t>(hkv) * ring_cap + rslot) * 128 + d;
    K_ring[off] = __float2bfloat16(kv);
    V_ring[off] = __float2bfloat16(vv);
}

// Fill bytes with deterministic pattern keyed by salt.
static __global__ void fill_pattern_bytes_kernel(uint8_t* dst, size_t nbytes, uint64_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < nbytes; idx += stride) {
        uint64_t x = salt ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        dst[idx] = static_cast<uint8_t>(x & 0xFFu);
    }
}

static __global__ void compare_bytes_kernel(
    const uint8_t* a, const uint8_t* b, size_t nbytes, unsigned long long* err_count
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_err = 0;
    for (size_t idx = i; idx < nbytes; idx += stride) {
        if (a[idx] != b[idx]) ++local_err;
    }
    if (local_err > 0) atomicAdd(err_count, local_err);
}

static __global__ void check_byte_value_kernel(
    const uint8_t* buf, size_t nbytes, uint8_t expected, unsigned long long* err_count
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_err = 0;
    for (size_t idx = i; idx < nbytes; idx += stride) {
        if (buf[idx] != expected) ++local_err;
    }
    if (local_err > 0) atomicAdd(err_count, local_err);
}

// Exact FP32 GPU reference for batched Global NoPE K4V4 reading `DenseBatchGlobalKvDesc` directly.
// Used in Suite 2B to verify batched FP16-TC K4V4 varlen (`<= 1e-3f`) against exact FP32 math,
// independent of solo M3's 8-bit `P_u8` prefill quantization (`dense_global_attn_m3.cuh:2078-2129`).
static __global__ void exact_fp32_batch_k4v4_ref_kernel(
    const __nv_bfloat16*          __restrict__ Q_scratch,
    const __nv_bfloat16*          __restrict__ QKV_G,
    db::DenseBatchGlobalKvDesc                 kv_desc,
    int                                        global_layer_idx,
    const int32_t*                __restrict__ d_row_to_slot,
    const int32_t*                __restrict__ d_row_pos,
    __nv_bfloat16*                __restrict__ Out_ref,
    int n_rows, int Hq, int Hkv, int row_stride, int gate_off, float scale
) {
    const int r    = static_cast<int>(blockIdx.x);
    const int hq   = static_cast<int>(blockIdx.y) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (r >= n_rows || hq >= Hq) return;
    const int slot_id = d_row_to_slot[r];
    if (slot_id < 0) return;

    const int gqa        = Hq / Hkv;
    const int hkv        = hq / gqa;
    const int d0         = lane * 4;
    const int causal_len = d_row_pos[r] + 1;

    const uint2 qraw = *reinterpret_cast<const uint2*>(Q_scratch + (static_cast<size_t>(r) * Hq + hq) * 128 + d0);
    const auto* qv   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    const float2 q0  = __bfloat1622float2(qv[0]);
    const float2 q1  = __bfloat1622float2(qv[1]);
    float qf[4] = {q0.x, q0.y, q1.x, q1.y};
    solo::dense_attn_detail::wht128_warp_4(qf, lane);

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int p = 0; p < causal_len; ++p) {
        const int phys_pg     = kv_desc.lookup_page(slot_id, p >> 9);
        const int tok_in_pg   = p & 511;
        const int blk_in_page = tok_in_pg >> 2;
        const int tok_in_blk  = tok_in_pg & 3;
        const auto* kv_q      = reinterpret_cast<const uint32_t*>(kv_desc.page_sub_ptr(phys_pg, global_layer_idx, 0));
        const auto* kv_sc     = reinterpret_cast<const float*>(kv_desc.page_sub_ptr(phys_pg, global_layer_idx, 1));
        const size_t blk_idx  = static_cast<size_t>(hkv) * 128ULL + blk_in_page;
        const auto* blk_u16   = reinterpret_cast<const uint16_t*>(kv_q + blk_idx * 128ULL);
        const float ksc       = kv_sc[blk_idx * 8ULL + tok_in_blk];
        const float vsc       = kv_sc[blk_idx * 8ULL + 4ULL + tok_in_blk];
        float kf[4], vf[4];
        solo::dense_attn_detail::unpack4_u4_to_f32(blk_u16[tok_in_blk * 32 + lane], kf);
        solo::dense_attn_detail::unpack4_u4_to_f32(blk_u16[128 + tok_in_blk * 32 + lane], vf);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { kf[i] *= ksc; vf[i] *= vsc; }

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
    solo::dense_attn_detail::wht128_warp_4(o, lane);

    const uint2 graw = *reinterpret_cast<const uint2*>(
        QKV_G + static_cast<size_t>(r) * row_stride + gate_off + static_cast<size_t>(hq) * 128 + d0);
    const auto* gb  = reinterpret_cast<const __nv_bfloat162*>(&graw);
    const float2 g0 = __bfloat1622float2(gb[0]);
    const float2 g1 = __bfloat1622float2(gb[1]);
    o[0] *= 1.0f / (1.0f + expf(-g0.x));
    o[1] *= 1.0f / (1.0f + expf(-g0.y));
    o[2] *= 1.0f / (1.0f + expf(-g1.x));
    o[3] *= 1.0f / (1.0f + expf(-g1.y));

    uint2 out_raw;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob[0] = __floats2bfloat162_rn(o[0], o[1]);
    ob[1] = __floats2bfloat162_rn(o[2], o[3]);
    *reinterpret_cast<uint2*>(Out_ref + (static_cast<size_t>(r) * Hq + hq) * 128 + d0) = out_raw;
}

// ============================================================================
// Suite 1: Batched SWA-2048 Decode & Varlen Parity vs Solo (`LazySlotStateSlab`)
// ============================================================================
static void run_suite1_swa_parity() {
    std::printf("\n[Suite 1] Batched SWA-2048 Decode & Varlen Parity vs Solo (LazySlotStateSlab)...\n");

    const size_t swa_ring_bytes = optc::paged_kv_align_up(
        static_cast<size_t>(kHkv) * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16));
    constexpr int kSwaLayers = 2;
    const size_t slot_bytes = static_cast<size_t>(2 * kSwaLayers) * swa_ring_bytes;

    // Verify scratch sizing helper contract
    const size_t scratch_req = db::dense_batch_swa_decode_scratch_bytes(64, kHq, 8);
    CHECK(scratch_req >= 64ULL * kHq * 8ULL * (2ULL + kHeadDim) * sizeof(float),
          "dense_batch_swa_decode_scratch_bytes too small: %zu", scratch_req);

    // Allocate solo Slot[0] backing buffer (2 layers x K/V contiguous -> Slot[0] alias!)
    void* d_solo_slot0 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_solo_slot0, slot_bytes));
    CHECK_CUDA(cudaMemset(d_solo_slot0, 0, slot_bytes));

    optc::SlotStateSlabConfig scfg;
    scfg.max_slots        = 64;
    scfg.slot_bytes       = slot_bytes;
    scfg.solo_slot0_alias = d_solo_slot0;
    scfg.device           = 0;

    optc::LazySlotStateSlab slab;
    CHECK(slab.init(scfg), "LazySlotStateSlab init failed: %s", slab.last_error().c_str());
    CHECK(slab.stats().committed_bytes == 0ULL, "Slab must commit 0 bytes at init");

    // Shared scratch buffers
    constexpr int kMaxRows = 512;
    __nv_bfloat16 *d_qkvg = nullptr, *d_q = nullptr, *d_kchunk = nullptr, *d_vchunk = nullptr;
    __nv_bfloat16 *d_out_batch = nullptr, *d_out_solo = nullptr;
    __nv_bfloat16 *d_solo_k = nullptr, *d_solo_v = nullptr;
    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
    float *d_solo_pm = nullptr, *d_solo_pl = nullptr, *d_solo_po = nullptr;
    float2 *d_rope = nullptr;
    int32_t *d_row_slot = nullptr, *d_row_pos = nullptr;
    int32_t *d_seq_slots = nullptr, *d_seq_cu = nullptr, *d_seq_start = nullptr;

    CHECK_CUDA(cudaMalloc(&d_qkvg,      static_cast<size_t>(kMaxRows) * kRowStrideGated * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q,         static_cast<size_t>(kMaxRows) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kchunk,    static_cast<size_t>(kMaxRows) * kCkv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vchunk,    static_cast<size_t>(kMaxRows) * kCkv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out_batch, static_cast<size_t>(kMaxRows) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out_solo,  static_cast<size_t>(kMaxRows) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_solo_k,    swa_ring_bytes));
    CHECK_CUDA(cudaMalloc(&d_solo_v,    swa_ring_bytes));
    CHECK_CUDA(cudaMalloc(&d_pm,        64ULL * kHq * 8ULL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pl,        64ULL * kHq * 8ULL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_po,        64ULL * kHq * 8ULL * kHeadDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_solo_pm,   static_cast<size_t>(kHq) * solo::kDenseAttnSwaSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_solo_pl,   static_cast<size_t>(kHq) * solo::kDenseAttnSwaSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_solo_po,   static_cast<size_t>(kHq) * solo::kDenseAttnSwaSplits * kHeadDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rope,      static_cast<size_t>(kMaxRows) * 64ULL * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&d_row_slot,  kMaxRows * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_row_pos,   kMaxRows * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_seq_slots, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_seq_cu,    65 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_seq_start, 64 * sizeof(int32_t)));

    // ---- 1A: c=8 Decode Parity (layer 0 & layer 1, Slot[0] alias, cached & uncached RoPE, 3 steps) ----
    {
        constexpr int C = 8;
        const int32_t init_pos[C] = {1, 17, 511, 1024, 2047, 2048, 2049, 2500};
        for (int s = 0; s < C; ++s) {
            void* p = nullptr;
            CHECK(slab.acquire_slot(s, p), "acquire_slot(%d) failed", s);
            if (s == 0) CHECK(p == d_solo_slot0, "Slot[0] must alias d_solo_slot0");
        }
        CHECK(slab.sync_slot_ptrs_to_device(), "sync_slot_ptrs_to_device failed");

        db::DenseBatchSwaSlabDesc sdesc{};
        sdesc.d_slot_ptrs    = slab.d_slot_ptrs();
        sdesc.swa_ring_bytes = swa_ring_bytes;
        sdesc.n_swa_layers   = kSwaLayers;
        sdesc.ring_cap       = kSwaWindow;
        sdesc.swa_window     = kSwaWindow;
        sdesc.max_slots      = 64;

        float worst_abs_1a = 0.0f;
        for (int layer = 0; layer < kSwaLayers; ++layer) {
            const bool use_rope_cache = (layer == 0);
            std::vector<__nv_bfloat16*> solo_k_rings(C, nullptr), solo_v_rings(C, nullptr);
            for (int s = 0; s < C; ++s) {
                CHECK_CUDA(cudaMalloc(&solo_k_rings[s], swa_ring_bytes));
                CHECK_CUDA(cudaMalloc(&solo_v_rings[s], swa_ring_bytes));
                CHECK_CUDA(cudaMemset(solo_k_rings[s], 0, swa_ring_bytes));
                CHECK_CUDA(cudaMemset(solo_v_rings[s], 0, swa_ring_bytes));
                auto* dst_k = reinterpret_cast<__nv_bfloat16*>(
                    reinterpret_cast<uint8_t*>(slab.slot_ptr(s)) + static_cast<size_t>(2 * layer + 0) * swa_ring_bytes);
                auto* dst_v = reinterpret_cast<__nv_bfloat16*>(
                    reinterpret_cast<uint8_t*>(slab.slot_ptr(s)) + static_cast<size_t>(2 * layer + 1) * swa_ring_bytes);
                CHECK_CUDA(cudaMemset(dst_k, 0, swa_ring_bytes));
                CHECK_CUDA(cudaMemset(dst_v, 0, swa_ring_bytes));

                const int beg = (std::max)(0, init_pos[s] - kSwaWindow);
                const int cnt = init_pos[s] - beg;
                if (cnt > 0) {
                    fill_swa_ring_history_kernel<<<dim3(cnt, kHkv), 128>>>(
                        dst_k, dst_v, beg, init_pos[s], kHkv, kSwaWindow, s, 0x10101u + layer * 97u);
                    CHECK_CUDA(cudaMemcpy(solo_k_rings[s], dst_k, swa_ring_bytes, cudaMemcpyDeviceToDevice));
                    CHECK_CUDA(cudaMemcpy(solo_v_rings[s], dst_v, swa_ring_bytes, cudaMemcpyDeviceToDevice));
                }
            }

            // Run 3 consecutive decode steps so ring writes feed into subsequent reads!
            for (int step = 0; step < 3; ++step) {
                std::vector<int32_t> h_slots(C), h_pos(C);
                for (int s = 0; s < C; ++s) {
                    h_slots[s] = s;
                    h_pos[s]   = init_pos[s] + step;
                }
                CHECK_CUDA(cudaMemcpy(d_row_slot, h_slots.data(), C * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_row_pos,  h_pos.data(),   C * sizeof(int32_t), cudaMemcpyHostToDevice));
                fill_qkvg_rows_kernel<<<dim3(C, (kRowStrideGated + 127) / 128), 128>>>(
                    d_qkvg, d_row_slot, d_row_pos, C, kHq, kHkv, kRowStrideGated, 0xA001u + step * 31u + layer * 7u);

                if (use_rope_cache) {
                    db::launch_dense_batch_precompute_rope(d_row_pos, d_row_slot, d_rope, C, kRopeTheta);
                }
                db::launch_dense_batch_swa_decode(
                    d_qkvg, d_q, sdesc, layer, d_out_batch,
                    d_pm, d_pl, d_po, d_row_slot, d_row_pos,
                    C, kHq, kHkv, /*has_gate=*/true, kRopeTheta, kQkScaleFactor, kEps, 8,
                    use_rope_cache ? d_rope : nullptr);

                // Solo reference for each slot
                for (int s = 0; s < C; ++s) {
                    solo::launch_dense_swa_attn(
                        d_qkvg + static_cast<size_t>(s) * kRowStrideGated,
                        d_q, d_kchunk, d_vchunk,
                        solo_k_rings[s], solo_v_rings[s],
                        d_out_solo + static_cast<size_t>(s) * kCq,
                        d_solo_pm, d_solo_pl, d_solo_po,
                        d_row_pos + s, /*T=*/1, kHq, kHkv, kSwaWindow,
                        /*has_gate=*/true, kRopeTheta, kQkScaleFactor, kEps);
                }
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> h_bat(static_cast<size_t>(C) * kCq);
                std::vector<__nv_bfloat16> h_sol(static_cast<size_t>(C) * kCq);
                CHECK_CUDA(cudaMemcpy(h_bat.data(), d_out_batch, h_bat.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_sol.data(), d_out_solo,  h_sol.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                for (int s = 0; s < C; ++s) {
                    const DiffMetrics dm = compare_bf16(&h_bat[static_cast<size_t>(s) * kCq],
                                                        &h_sol[static_cast<size_t>(s) * kCq], kCq);
                    worst_abs_1a = (std::max)(worst_abs_1a, dm.max_abs);
                    CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 1e-3f && dm.rel_l2 <= 5e-3 && dm.cos_sim >= 0.9999,
                          "1A SWA decode mismatch layer=%d step=%d slot=%d pos=%d: max_abs=%.6f rel_l2=%.6f cos=%.7f nan=%d",
                          layer, step, s, h_pos[s], dm.max_abs, dm.rel_l2, dm.cos_sim, dm.n_nan_inf);
                }
            }

            // Verify Slot[0] aliased ring contents match solo Slot[0] ring!
            {
                std::vector<__nv_bfloat16> h_alias_k(swa_ring_bytes / sizeof(__nv_bfloat16));
                std::vector<__nv_bfloat16> h_solo_k_buf(swa_ring_bytes / sizeof(__nv_bfloat16));
                const auto* alias_k = reinterpret_cast<const __nv_bfloat16*>(
                    reinterpret_cast<const uint8_t*>(d_solo_slot0) + static_cast<size_t>(2 * layer + 0) * swa_ring_bytes);
                CHECK_CUDA(cudaMemcpy(h_alias_k.data(), alias_k, swa_ring_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_solo_k_buf.data(), solo_k_rings[0], swa_ring_bytes, cudaMemcpyDeviceToHost));
                const DiffMetrics dm_ring = compare_bf16(h_alias_k.data(), h_solo_k_buf.data(), h_alias_k.size());
                CHECK(dm_ring.n_nan_inf == 0 && dm_ring.max_abs <= 1e-3f,
                      "Slot[0] aliased SWA K_ring mismatch layer=%d: max_abs=%.6f", layer, dm_ring.max_abs);
            }

            for (int s = 0; s < C; ++s) {
                CHECK_CUDA(cudaFree(solo_k_rings[s]));
                CHECK_CUDA(cudaFree(solo_v_rings[s]));
            }
        }
        std::printf("  [PASS] 1A c=8 SWA-2048 decode (2L, pos 1..2502, 3 steps, Slot[0] alias) worst_max_abs=%.6f <= 1e-3\n",
                    worst_abs_1a);
    }

    // ---- 1B: c=64 Full-Capacity SWA-2048 Decode Parity (mixed positions 1..2500) ----
    {
        constexpr int C = 64;
        for (int s = 0; s < C; ++s) {
            void* p = nullptr;
            CHECK(slab.acquire_slot(s, p), "acquire_slot(%d) failed", s);
        }
        CHECK(slab.sync_slot_ptrs_to_device(), "sync_slot_ptrs_to_device(64) failed");

        std::vector<int32_t> h_slots(C), h_pos(C);
        for (int s = 0; s < C; ++s) {
            h_slots[s] = s;
            h_pos[s]   = 1 + ((s * 41) % 2500);
        }
        h_pos[0]  = 1;
        h_pos[1]  = 2047;
        h_pos[2]  = 2048;
        h_pos[3]  = 2049;
        h_pos[63] = 2500;

        CHECK_CUDA(cudaMemcpy(d_row_slot, h_slots.data(), C * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_row_pos,  h_pos.data(),   C * sizeof(int32_t), cudaMemcpyHostToDevice));
        fill_qkvg_rows_kernel<<<dim3(C, (kRowStrideGated + 127) / 128), 128>>>(
            d_qkvg, d_row_slot, d_row_pos, C, kHq, kHkv, kRowStrideGated, 0xB064u);

        // Populate pre-step ring for all 64 slots AND run solo reference per slot
        for (int s = 0; s < C; ++s) {
            auto* dst_k = reinterpret_cast<__nv_bfloat16*>(slab.slot_ptr(s));
            auto* dst_v = reinterpret_cast<__nv_bfloat16*>(
                reinterpret_cast<uint8_t*>(slab.slot_ptr(s)) + swa_ring_bytes);
            CHECK_CUDA(cudaMemset(dst_k, 0, swa_ring_bytes));
            CHECK_CUDA(cudaMemset(dst_v, 0, swa_ring_bytes));
            const int beg = (std::max)(0, h_pos[s] - kSwaWindow);
            const int cnt = h_pos[s] - beg;
            if (cnt > 0) {
                fill_swa_ring_history_kernel<<<dim3(cnt, kHkv), 128>>>(
                    dst_k, dst_v, beg, h_pos[s], kHkv, kSwaWindow, s, 0x64001u);
            }
            CHECK_CUDA(cudaMemcpy(d_solo_k, dst_k, swa_ring_bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(d_solo_v, dst_v, swa_ring_bytes, cudaMemcpyDeviceToDevice));
            solo::launch_dense_swa_attn(
                d_qkvg + static_cast<size_t>(s) * kRowStrideGated,
                d_q, d_kchunk, d_vchunk, d_solo_k, d_solo_v,
                d_out_solo + static_cast<size_t>(s) * kCq,
                d_solo_pm, d_solo_pl, d_solo_po,
                d_row_pos + s, /*T=*/1, kHq, kHkv, kSwaWindow,
                /*has_gate=*/true, kRopeTheta, kQkScaleFactor, kEps);
        }

        db::DenseBatchSwaSlabDesc sdesc{};
        sdesc.d_slot_ptrs    = slab.d_slot_ptrs();
        sdesc.swa_ring_bytes = swa_ring_bytes;
        sdesc.n_swa_layers   = kSwaLayers;
        sdesc.ring_cap       = kSwaWindow;
        sdesc.swa_window     = kSwaWindow;
        sdesc.max_slots      = 64;

        db::launch_dense_batch_precompute_rope(d_row_pos, d_row_slot, d_rope, C, kRopeTheta);
        db::launch_dense_batch_swa_decode(
            d_qkvg, d_q, sdesc, /*swa_layer_idx=*/0, d_out_batch,
            d_pm, d_pl, d_po, d_row_slot, d_row_pos,
            C, kHq, kHkv, /*has_gate=*/true, kRopeTheta, kQkScaleFactor, kEps, 8, d_rope);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_bat(static_cast<size_t>(C) * kCq);
        std::vector<__nv_bfloat16> h_sol(static_cast<size_t>(C) * kCq);
        CHECK_CUDA(cudaMemcpy(h_bat.data(), d_out_batch, h_bat.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sol.data(), d_out_solo,  h_sol.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        float worst_abs_1b = 0.0f;
        for (int s = 0; s < C; ++s) {
            const DiffMetrics dm = compare_bf16(&h_bat[static_cast<size_t>(s) * kCq],
                                                &h_sol[static_cast<size_t>(s) * kCq], kCq);
            worst_abs_1b = (std::max)(worst_abs_1b, dm.max_abs);
            CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 1e-3f && dm.rel_l2 <= 5e-3 && dm.cos_sim >= 0.9999,
                  "1B c=64 SWA decode mismatch slot=%d pos=%d: max_abs=%.6f rel_l2=%.6f cos=%.7f",
                  s, h_pos[s], dm.max_abs, dm.rel_l2, dm.cos_sim);
        }
        std::printf("  [PASS] 1B c=64 SWA-2048 decode (pos 1..2500) worst_max_abs=%.6f <= 1e-3\n", worst_abs_1b);
    }

    // ---- 1C: Batched Varlen Sarathi SWA-2048 + Lock #4 No-Overwrite + Follow-up Decode ----
    {
        constexpr int n_seqs = 8;
        const int32_t seq_slots[n_seqs]  = {0, 3, 7, 12, 19, 27, 45, 63};
        const int32_t seq_starts[n_seqs] = {0, 2020, 2400, 15, 50, 512, 2048, 2499};
        const int32_t seq_lens[n_seqs]   = {64, 64, 48, 19, 1, 1, 1, 1}; // seq 1 wraps 2020..2083 across W=2048 (Lock #4!)

        std::vector<int32_t> h_cu(n_seqs + 1, 0);
        std::vector<int32_t> h_row_slot, h_row_pos;
        for (int i = 0; i < n_seqs; ++i) {
            h_cu[i + 1] = h_cu[i] + seq_lens[i];
            for (int j = 0; j < seq_lens[i]; ++j) {
                h_row_slot.push_back(seq_slots[i]);
                h_row_pos.push_back(seq_starts[i] + j);
            }
        }
        const int n_rows = h_cu[n_seqs];

        CHECK_CUDA(cudaMemcpy(d_row_slot,  h_row_slot.data(), n_rows * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_row_pos,   h_row_pos.data(),  n_rows * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_seq_slots, seq_slots,         n_seqs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_seq_cu,    h_cu.data(),       (n_seqs + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_seq_start, seq_starts,        n_seqs * sizeof(int32_t), cudaMemcpyHostToDevice));

        fill_qkvg_rows_kernel<<<dim3(n_rows, (kRowStrideGated + 127) / 128), 128>>>(
            d_qkvg, d_row_slot, d_row_pos, n_rows, kHq, kHkv, kRowStrideGated, 0xC11Cu);

        // Save per-seq solo rings so we can also verify follow-up decode parity after varlen commit!
        std::vector<__nv_bfloat16*> solo_k_arr(n_seqs, nullptr), solo_v_arr(n_seqs, nullptr);
        for (int i = 0; i < n_seqs; ++i) {
            const int s = seq_slots[i];
            CHECK_CUDA(cudaMalloc(&solo_k_arr[i], swa_ring_bytes));
            CHECK_CUDA(cudaMalloc(&solo_v_arr[i], swa_ring_bytes));
            auto* dst_k = reinterpret_cast<__nv_bfloat16*>(slab.slot_ptr(s));
            auto* dst_v = reinterpret_cast<__nv_bfloat16*>(
                reinterpret_cast<uint8_t*>(slab.slot_ptr(s)) + swa_ring_bytes);
            CHECK_CUDA(cudaMemset(dst_k, 0, swa_ring_bytes));
            CHECK_CUDA(cudaMemset(dst_v, 0, swa_ring_bytes));
            const int beg = (std::max)(0, seq_starts[i] - kSwaWindow);
            const int cnt = seq_starts[i] - beg;
            if (cnt > 0) {
                fill_swa_ring_history_kernel<<<dim3(cnt, kHkv), 128>>>(
                    dst_k, dst_v, beg, seq_starts[i], kHkv, kSwaWindow, s, 0x7711u);
            }
            CHECK_CUDA(cudaMemcpy(solo_k_arr[i], dst_k, swa_ring_bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(solo_v_arr[i], dst_v, swa_ring_bytes, cudaMemcpyDeviceToDevice));

            // Solo varlen chunk reference
            solo::launch_dense_swa_attn(
                d_qkvg + static_cast<size_t>(h_cu[i]) * kRowStrideGated,
                d_q, d_kchunk, d_vchunk,
                solo_k_arr[i], solo_v_arr[i],
                d_out_solo + static_cast<size_t>(h_cu[i]) * kCq,
                d_solo_pm, d_solo_pl, d_solo_po,
                d_row_pos + h_cu[i], seq_lens[i], kHq, kHkv, kSwaWindow,
                /*has_gate=*/true, kRopeTheta, kQkScaleFactor, kEps);
        }

        db::DenseBatchSwaSlabDesc sdesc{};
        sdesc.d_slot_ptrs    = slab.d_slot_ptrs();
        sdesc.swa_ring_bytes = swa_ring_bytes;
        sdesc.n_swa_layers   = kSwaLayers;
        sdesc.ring_cap       = kSwaWindow;
        sdesc.swa_window     = kSwaWindow;
        sdesc.max_slots      = 64;

        db::launch_dense_batch_precompute_rope(d_row_pos, d_row_slot, d_rope, n_rows, kRopeTheta);
        db::launch_dense_batch_swa_varlen(
            d_qkvg, d_q, d_kchunk, d_vchunk, sdesc, /*swa_layer_idx=*/0,
            d_out_batch, d_row_slot, d_row_pos, d_seq_slots, d_seq_cu, d_seq_start,
            n_rows, n_seqs, kHq, kHkv, /*has_gate=*/true, kRopeTheta, kQkScaleFactor, kEps, d_rope);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_bat(static_cast<size_t>(n_rows) * kCq);
        std::vector<__nv_bfloat16> h_sol(static_cast<size_t>(n_rows) * kCq);
        CHECK_CUDA(cudaMemcpy(h_bat.data(), d_out_batch, h_bat.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sol.data(), d_out_solo,  h_sol.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        float worst_abs_varlen = 0.0f;
        for (int r = 0; r < n_rows; ++r) {
            const DiffMetrics dm = compare_bf16(&h_bat[static_cast<size_t>(r) * kCq],
                                                &h_sol[static_cast<size_t>(r) * kCq], kCq);
            worst_abs_varlen = (std::max)(worst_abs_varlen, dm.max_abs);
            CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 1e-3f && dm.rel_l2 <= 5e-3 && dm.cos_sim >= 0.9999,
                  "1C SWA varlen mismatch row=%d slot=%d pos=%d: max_abs=%.6f rel_l2=%.6f cos=%.7f",
                  r, h_row_slot[r], h_row_pos[r], dm.max_abs, dm.rel_l2, dm.cos_sim);
        }

        // Follow-up batched decode step on all 8 sequences to verify ring commits were Lock #4 exact!
        std::vector<int32_t> h_next_slots(n_seqs), h_next_pos(n_seqs);
        for (int i = 0; i < n_seqs; ++i) {
            h_next_slots[i] = seq_slots[i];
            h_next_pos[i]   = seq_starts[i] + seq_lens[i];
        }
        CHECK_CUDA(cudaMemcpy(d_row_slot, h_next_slots.data(), n_seqs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_row_pos,  h_next_pos.data(),   n_seqs * sizeof(int32_t), cudaMemcpyHostToDevice));
        fill_qkvg_rows_kernel<<<dim3(n_seqs, (kRowStrideGated + 127) / 128), 128>>>(
            d_qkvg, d_row_slot, d_row_pos, n_seqs, kHq, kHkv, kRowStrideGated, 0xC22Cu);

        db::launch_dense_batch_swa_decode(
            d_qkvg, d_q, sdesc, 0, d_out_batch,
            d_pm, d_pl, d_po, d_row_slot, d_row_pos,
            n_seqs, kHq, kHkv, true, kRopeTheta, kQkScaleFactor, kEps, 8);
        for (int i = 0; i < n_seqs; ++i) {
            solo::launch_dense_swa_attn(
                d_qkvg + static_cast<size_t>(i) * kRowStrideGated,
                d_q, d_kchunk, d_vchunk, solo_k_arr[i], solo_v_arr[i],
                d_out_solo + static_cast<size_t>(i) * kCq,
                d_solo_pm, d_solo_pl, d_solo_po,
                d_row_pos + i, 1, kHq, kHkv, kSwaWindow,
                true, kRopeTheta, kQkScaleFactor, kEps);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        h_bat.resize(static_cast<size_t>(n_seqs) * kCq);
        h_sol.resize(static_cast<size_t>(n_seqs) * kCq);
        CHECK_CUDA(cudaMemcpy(h_bat.data(), d_out_batch, h_bat.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sol.data(), d_out_solo,  h_sol.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        float worst_abs_follow = 0.0f;
        for (int i = 0; i < n_seqs; ++i) {
            const DiffMetrics dm = compare_bf16(&h_bat[static_cast<size_t>(i) * kCq],
                                                &h_sol[static_cast<size_t>(i) * kCq], kCq);
            worst_abs_follow = (std::max)(worst_abs_follow, dm.max_abs);
            CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 1e-3f && dm.rel_l2 <= 5e-3 && dm.cos_sim >= 0.9999,
                  "1C post-varlen decode mismatch seq=%d pos=%d: max_abs=%.6f", i, h_next_pos[i], dm.max_abs);
            CHECK_CUDA(cudaFree(solo_k_arr[i]));
            CHECK_CUDA(cudaFree(solo_v_arr[i]));
        }
        std::printf("  [PASS] 1C SWA-2048 varlen (n_rows=%d, Lock #4 wrap 2020..2083) max_abs=%.6f, follow-up decode=%.6f <= 1e-3\n",
                    n_rows, worst_abs_varlen, worst_abs_follow);
    }

    // ---- 1D: Non-power-of-2 ring_cap=2112 & Lock #4 seq_len > W (W=64, len=96) ----
    {
        constexpr int kCapNP2 = 2112;
        const size_t ring_np2_bytes = optc::paged_kv_align_up(
            static_cast<size_t>(kHkv) * kCapNP2 * kHeadDim * sizeof(__nv_bfloat16));
        optc::SlotStateSlabConfig cfg2;
        cfg2.max_slots  = 4;
        cfg2.slot_bytes = 2 * ring_np2_bytes;
        cfg2.device     = 0;
        optc::LazySlotStateSlab slab2;
        CHECK(slab2.init(cfg2), "slab2 init failed");
        for (int s = 0; s < 4; ++s) {
            void* p = nullptr;
            CHECK(slab2.acquire_slot(s, p), "slab2 acquire failed");
        }
        CHECK(slab2.sync_slot_ptrs_to_device(), "slab2 sync failed");

        const int32_t s_slots[2]  = {0, 1};
        const int32_t s_starts[2] = {2100, 48};
        const int32_t s_lens[2]   = {32, 96}; // seq 0 wraps 2112; seq 1 tested with W=64 (len=96 > W!)
        // Test non-pow2 ring_cap=2112, W=2048 on seq 0 + 1
        {
            const int32_t cu[3] = {0, 32, 32 + 96};
            std::vector<int32_t> rs, rp;
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < s_lens[i]; ++j) {
                    rs.push_back(s_slots[i]);
                    rp.push_back(s_starts[i] + j);
                }
            }
            const int nr = cu[2];
            CHECK_CUDA(cudaMemcpy(d_row_slot,  rs.data(), nr * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_row_pos,   rp.data(), nr * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_seq_slots, s_slots,   2 * sizeof(int32_t),  cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_seq_cu,    cu,        3 * sizeof(int32_t),  cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_seq_start, s_starts,  2 * sizeof(int32_t),  cudaMemcpyHostToDevice));
            fill_qkvg_rows_kernel<<<dim3(nr, (kRowStrideGated + 127) / 128), 128>>>(
                d_qkvg, d_row_slot, d_row_pos, nr, kHq, kHkv, kRowStrideGated, 0xD2112u);

            __nv_bfloat16 *sk0 = nullptr, *sv0 = nullptr;
            CHECK_CUDA(cudaMalloc(&sk0, ring_np2_bytes));
            CHECK_CUDA(cudaMalloc(&sv0, ring_np2_bytes));

            for (int i = 0; i < 2; ++i) {
                auto* dk = reinterpret_cast<__nv_bfloat16*>(slab2.slot_ptr(s_slots[i]));
                auto* dv = reinterpret_cast<__nv_bfloat16*>(
                    reinterpret_cast<uint8_t*>(slab2.slot_ptr(s_slots[i])) + ring_np2_bytes);
                CHECK_CUDA(cudaMemset(dk, 0, ring_np2_bytes));
                CHECK_CUDA(cudaMemset(dv, 0, ring_np2_bytes));
                const int beg = (std::max)(0, s_starts[i] - kSwaWindow);
                const int cnt = s_starts[i] - beg;
                fill_swa_ring_history_kernel<<<dim3(cnt, kHkv), 128>>>(
                    dk, dv, beg, s_starts[i], kHkv, kCapNP2, s_slots[i], 0x2112u);
                CHECK_CUDA(cudaMemcpy(sk0, dk, ring_np2_bytes, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(sv0, dv, ring_np2_bytes, cudaMemcpyDeviceToDevice));
                solo::launch_dense_swa_attn(
                    d_qkvg + static_cast<size_t>(cu[i]) * kRowStrideGated,
                    d_q, d_kchunk, d_vchunk, sk0, sv0,
                    d_out_solo + static_cast<size_t>(cu[i]) * kCq,
                    d_solo_pm, d_solo_pl, d_solo_po,
                    d_row_pos + cu[i], s_lens[i], kHq, kHkv, kSwaWindow,
                    true, kRopeTheta, kQkScaleFactor, kEps, nullptr, nullptr, nullptr, kCapNP2);
            }

            db::DenseBatchSwaSlabDesc sd2{};
            sd2.d_slot_ptrs    = slab2.d_slot_ptrs();
            sd2.swa_ring_bytes = ring_np2_bytes;
            sd2.n_swa_layers   = 1;
            sd2.ring_cap       = kCapNP2;
            sd2.swa_window     = kSwaWindow;
            sd2.max_slots      = 4;
            db::launch_dense_batch_swa_varlen(
                d_qkvg, d_q, d_kchunk, d_vchunk, sd2, 0, d_out_batch,
                d_row_slot, d_row_pos, d_seq_slots, d_seq_cu, d_seq_start,
                nr, 2, kHq, kHkv, true, kRopeTheta, kQkScaleFactor, kEps);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hb(static_cast<size_t>(nr) * kCq), hs(static_cast<size_t>(nr) * kCq);
            CHECK_CUDA(cudaMemcpy(hb.data(), d_out_batch, hb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs.data(), d_out_solo,  hs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const DiffMetrics dm = compare_bf16(hb.data(), hs.data(), hb.size());
            CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 1e-3f && dm.rel_l2 <= 5e-3,
                  "1D non-pow2 ring_cap=2112 mismatch: max_abs=%.6f rel_l2=%.6f", dm.max_abs, dm.rel_l2);

            CHECK_CUDA(cudaFree(sk0));
            CHECK_CUDA(cudaFree(sv0));
            std::printf("  [PASS] 1D non-pow2 ring_cap=2112 wraparound parity max_abs=%.6f <= 1e-3\n", dm.max_abs);
        }

        // Lock #4 extreme check: seq_len (96) > swa_window (64) -> trailing min(len, W) commit + follow-up decode!
        {
            constexpr int kSmallW = 64;
            const size_t small_ring_bytes = optc::paged_kv_align_up(
                static_cast<size_t>(kHkv) * kSmallW * kHeadDim * sizeof(__nv_bfloat16));
            optc::SlotStateSlabConfig cfg3;
            cfg3.max_slots  = 2;
            cfg3.slot_bytes = 2 * small_ring_bytes;
            cfg3.device     = 0;
            optc::LazySlotStateSlab slab3;
            CHECK(slab3.init(cfg3), "slab3 init failed");
            void* p0 = nullptr;
            CHECK(slab3.acquire_slot(0, p0) && slab3.sync_slot_ptrs_to_device(), "slab3 acquire failed");

            constexpr int kStart = 48;
            constexpr int kLen   = 96; // > kSmallW (64)!
            const int32_t cu[2]  = {0, kLen};
            const int32_t sl[1]  = {0};
            const int32_t stp[1] = {kStart};
            std::vector<int32_t> rs(kLen, 0), rp(kLen);
            for (int j = 0; j < kLen; ++j) rp[j] = kStart + j;
            CHECK_CUDA(cudaMemcpy(d_row_slot,  rs.data(), kLen * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_row_pos,   rp.data(), kLen * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_seq_slots, sl,        sizeof(int32_t),        cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_seq_cu,    cu,        2 * sizeof(int32_t),    cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_seq_start, stp,       sizeof(int32_t),        cudaMemcpyHostToDevice));
            fill_qkvg_rows_kernel<<<dim3(kLen, (kRowStrideGated + 127) / 128), 128>>>(
                d_qkvg, d_row_slot, d_row_pos, kLen, kHq, kHkv, kRowStrideGated, 0x1D64u);

            __nv_bfloat16 *sk_s = nullptr, *sv_s = nullptr;
            CHECK_CUDA(cudaMalloc(&sk_s, small_ring_bytes));
            CHECK_CUDA(cudaMalloc(&sv_s, small_ring_bytes));
            auto* dk = reinterpret_cast<__nv_bfloat16*>(slab3.slot_ptr(0));
            auto* dv = reinterpret_cast<__nv_bfloat16*>(
                reinterpret_cast<uint8_t*>(slab3.slot_ptr(0)) + small_ring_bytes);
            CHECK_CUDA(cudaMemset(dk, 0, small_ring_bytes));
            CHECK_CUDA(cudaMemset(dv, 0, small_ring_bytes));
            fill_swa_ring_history_kernel<<<dim3(kStart, kHkv), 128>>>(
                dk, dv, 0, kStart, kHkv, kSmallW, 0, 0x1D640u);
            CHECK_CUDA(cudaMemcpy(sk_s, dk, small_ring_bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(sv_s, dv, small_ring_bytes, cudaMemcpyDeviceToDevice));

            solo::launch_dense_swa_attn(
                d_qkvg, d_q, d_kchunk, d_vchunk, sk_s, sv_s, d_out_solo,
                d_solo_pm, d_solo_pl, d_solo_po, d_row_pos, kLen, kHq, kHkv, kSmallW,
                true, kRopeTheta, kQkScaleFactor, kEps);

            db::DenseBatchSwaSlabDesc sd3{};
            sd3.d_slot_ptrs    = slab3.d_slot_ptrs();
            sd3.swa_ring_bytes = small_ring_bytes;
            sd3.n_swa_layers   = 1;
            sd3.ring_cap       = kSmallW;
            sd3.swa_window     = kSmallW;
            sd3.max_slots      = 2;
            db::launch_dense_batch_swa_varlen(
                d_qkvg, d_q, d_kchunk, d_vchunk, sd3, 0, d_out_batch,
                d_row_slot, d_row_pos, d_seq_slots, d_seq_cu, d_seq_start,
                kLen, 1, kHq, kHkv, true, kRopeTheta, kQkScaleFactor, kEps);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hb(static_cast<size_t>(kLen) * kCq), hs(static_cast<size_t>(kLen) * kCq);
            CHECK_CUDA(cudaMemcpy(hb.data(), d_out_batch, hb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs.data(), d_out_solo,  hs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const DiffMetrics dm_v = compare_bf16(hb.data(), hs.data(), hb.size());
            CHECK(dm_v.n_nan_inf == 0 && dm_v.max_abs <= 1e-3f && dm_v.rel_l2 <= 5e-3,
                  "1E Lock #4 len>W varlen mismatch: max_abs=%.6f", dm_v.max_abs);

            // Follow-up decode at pos = kStart + kLen (verifies trailing W commit!)
            const int32_t next_p = kStart + kLen;
            const int32_t next_s = 0;
            CHECK_CUDA(cudaMemcpy(d_row_slot, &next_s, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_row_pos,  &next_p, sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_qkvg_rows_kernel<<<dim3(1, (kRowStrideGated + 127) / 128), 128>>>(
                d_qkvg, d_row_slot, d_row_pos, 1, kHq, kHkv, kRowStrideGated, 0x1E64u);
            solo::launch_dense_swa_attn(
                d_qkvg, d_q, d_kchunk, d_vchunk, sk_s, sv_s, d_out_solo,
                d_solo_pm, d_solo_pl, d_solo_po, d_row_pos, 1, kHq, kHkv, kSmallW,
                true, kRopeTheta, kQkScaleFactor, kEps);
            db::launch_dense_batch_swa_decode(
                d_qkvg, d_q, sd3, 0, d_out_batch,
                d_pm, d_pl, d_po, d_row_slot, d_row_pos,
                1, kHq, kHkv, true, kRopeTheta, kQkScaleFactor, kEps, 8);
            CHECK_CUDA(cudaDeviceSynchronize());

            hb.resize(kCq);
            hs.resize(kCq);
            CHECK_CUDA(cudaMemcpy(hb.data(), d_out_batch, kCq * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs.data(), d_out_solo,  kCq * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const DiffMetrics dm_d = compare_bf16(hb.data(), hs.data(), kCq);
            CHECK(dm_d.n_nan_inf == 0 && dm_d.max_abs <= 1e-3f && dm_d.rel_l2 <= 5e-3,
                  "1E Lock #4 len>W follow-up decode mismatch: max_abs=%.6f", dm_d.max_abs);

            CHECK_CUDA(cudaFree(sk_s));
            CHECK_CUDA(cudaFree(sv_s));
            std::printf("  [PASS] 1E Lock #4 seq_len(96)>W(64) varlen max_abs=%.6f, follow-up decode=%.6f <= 1e-3\n",
                        dm_v.max_abs, dm_d.max_abs);
        }
    }

    for (int s = 0; s < 64; ++s) slab.release_slot(s);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK(slab.trim_unused_tail(), "slab trim failed");
    CHECK(slab.stats().active_slots == 0 && slab.stats().committed_bytes == 0ULL,
          "Suite 1 slab leak: active=%d committed=%zu", slab.stats().active_slots, slab.stats().committed_bytes);

    CHECK_CUDA(cudaFree(d_solo_slot0));
    CHECK_CUDA(cudaFree(d_qkvg));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_kchunk));
    CHECK_CUDA(cudaFree(d_vchunk));
    CHECK_CUDA(cudaFree(d_out_batch));
    CHECK_CUDA(cudaFree(d_out_solo));
    CHECK_CUDA(cudaFree(d_solo_k));
    CHECK_CUDA(cudaFree(d_solo_v));
    CHECK_CUDA(cudaFree(d_pm));
    CHECK_CUDA(cudaFree(d_pl));
    CHECK_CUDA(cudaFree(d_po));
    CHECK_CUDA(cudaFree(d_solo_pm));
    CHECK_CUDA(cudaFree(d_solo_pl));
    CHECK_CUDA(cudaFree(d_solo_po));
    CHECK_CUDA(cudaFree(d_rope));
    CHECK_CUDA(cudaFree(d_row_slot));
    CHECK_CUDA(cudaFree(d_row_pos));
    CHECK_CUDA(cudaFree(d_seq_slots));
    CHECK_CUDA(cudaFree(d_seq_cu));
    CHECK_CUDA(cudaFree(d_seq_start));
}

// ============================================================================
// Suite 2: Batched Global NoPE Paged KV Parity across ALL 4 KV Modes
//          (`BF16`, `K8V8`, `K4V4`, `NVFP4`) on Real `VmmPagedBlockPool` (`13L x 2`)
// ============================================================================
static void run_suite2_global_all_kv_modes() {
    std::printf("\n[Suite 2] Batched Global NoPE Paged KV Parity across BF16 / K8V8 / K4V4 / NVFP4 (c=16, 13L VMM)...\n");

    constexpr int C = 16;
    constexpr int kTestLayer = 7; // Non-zero layer inside [0..12]
    const int32_t hist_lens[C] = {
        15, 64, 255, 511, 512, 513, 600, 777,
        1023, 1024, 1025, 1100, 1200, 1300, 33, 520
    };
    const int32_t varlen_lens[C] = {
        64, 48, 37, 29, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1
    }; // sum = 190 <= 512

    constexpr int kMaxRows = 512;
    const size_t m3_bytes = 34ULL * 1024ULL * 1024ULL;
    void* d_m3_scratch = nullptr;
    __nv_bfloat16 *d_qkvg = nullptr, *d_q = nullptr, *d_out_batch = nullptr, *d_out_solo = nullptr;
    __nv_bfloat16 *d_emit_out = nullptr;
    float *d_solo_pm = nullptr, *d_solo_pl = nullptr, *d_solo_po = nullptr;
    int32_t *d_row_slot = nullptr, *d_row_pos = nullptr;
    int32_t *d_emit_idx = nullptr, *d_emit_slot = nullptr;

    CHECK_CUDA(cudaMalloc(&d_m3_scratch, m3_bytes));
    CHECK_CUDA(cudaMalloc(&d_qkvg,       static_cast<size_t>(kMaxRows) * kRowStrideGated * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q,          static_cast<size_t>(kMaxRows) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out_batch,  static_cast<size_t>(kMaxRows) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out_solo,   static_cast<size_t>(kMaxRows) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_emit_out,   static_cast<size_t>(C + 4) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_solo_pm,    16ULL * kHq * solo::kDenseAttnGlobalSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_solo_pl,    16ULL * kHq * solo::kDenseAttnGlobalSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_solo_po,    16ULL * kHq * solo::kDenseAttnGlobalSplits * kHeadDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_row_slot,   kMaxRows * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_row_pos,    kMaxRows * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_emit_idx,   (C + 4) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_emit_slot,  (C + 4) * sizeof(int32_t)));

    const db::DenseKvMode modes[4] = {
        db::DENSE_KV_BF16, db::DENSE_KV_K8V8, db::DENSE_KV_K4V4, db::DENSE_KV_NVFP4
    };

    for (db::DenseKvMode mode : modes) {
        const auto [sub0_b, sub1_b] = global_page_sub_bytes(mode, kHkv);
        optc::PagedKvPoolConfig pcfg;
        pcfg.max_slots          = C;
        pcfg.max_pages_per_slot = 8;
        pcfg.total_pages        = 64;
        pcfg.page_tokens        = kPageTokens;
        pcfg.num_layers         = kGlobalLayers;
        pcfg.num_sub_tensors    = 2;
        pcfg.sub_tensor_bytes   = {sub0_b, sub1_b, 0ULL, 0ULL};
        pcfg.device             = 0;

        optc::VmmPagedBlockPool pool;
        CHECK(pool.init(pcfg), "VmmPagedBlockPool init failed for %s: %s", kv_mode_name(mode), pool.last_error().c_str());
        CHECK(pool.stats().committed_bytes == 0ULL, "%s pool committed non-zero bytes at init", kv_mode_name(mode));

        // Interleave page allocation across slots so physical page IDs are scrambled/non-contiguous!
        std::vector<int> pages_needed(C, 0);
        int max_p = 0;
        for (int s = 0; s < C; ++s) {
            const int total_toks = hist_lens[s] + 1 + varlen_lens[s];
            pages_needed[s] = (total_toks + kPageTokens - 1) / kPageTokens;
            max_p = (std::max)(max_p, pages_needed[s]);
        }
        for (int round = 0; round < max_p; ++round) {
            for (int s = 0; s < C; ++s) {
                const int slot = (s * 7 + round) % C;
                if (static_cast<int>(pool.slot_block_table_copy(slot).size()) < pages_needed[slot]) {
                    std::vector<int32_t> got;
                    CHECK(pool.alloc_pages_for_slot(slot, 1, got), "alloc_pages_for_slot failed");
                }
            }
        }
        CHECK(pool.sync_all_block_tables_to_device(), "sync_all_block_tables_to_device failed");
        const db::DenseBatchGlobalKvDesc kv_desc = to_batch_kv_desc(pool.device_view());

        // Allocate per-slot solo KV buffers (separate linear pools) for exact solo parity reference
        std::vector<uint8_t*> solo_sub0(C, nullptr), solo_sub1(C, nullptr);
        std::vector<int32_t*> solo_pt(C, nullptr);
        for (int s = 0; s < C; ++s) {
            const int np = pages_needed[s];
            CHECK_CUDA(cudaMalloc(&solo_sub0[s], static_cast<size_t>(np) * sub0_b));
            CHECK_CUDA(cudaMalloc(&solo_sub1[s], static_cast<size_t>(np) * sub1_b));
            CHECK_CUDA(cudaMalloc(&solo_pt[s],   static_cast<size_t>(np) * sizeof(int32_t)));
            // Non-identity solo page table to exercise solo page lookup too
            std::vector<int32_t> h_pt(np);
            for (int p = 0; p < np; ++p) h_pt[p] = (np - 1) - p;
            CHECK_CUDA(cudaMemcpy(solo_pt[s], h_pt.data(), np * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        // Populate pre-step KV history [0 .. hist_lens[s] - 1] identically into BOTH batched pool & solo pools
        const solo::DenseKvMode smode = to_solo_kv_mode(mode);
        for (int s = 0; s < C; ++s) {
            for (int off = 0; off < hist_lens[s]; off += kMaxRows) {
                const int chunk = (std::min)(kMaxRows, hist_lens[s] - off);
                std::vector<int32_t> h_sl(chunk, s), h_ps(chunk);
                for (int j = 0; j < chunk; ++j) h_ps[j] = off + j;
                CHECK_CUDA(cudaMemcpy(d_row_slot, h_sl.data(), chunk * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_row_pos,  h_ps.data(), chunk * sizeof(int32_t), cudaMemcpyHostToDevice));
                fill_qkvg_rows_kernel<<<dim3(chunk, (kRowStrideGated + 127) / 128), 128>>>(
                    d_qkvg, d_row_slot, d_row_pos, chunk, kHq, kHkv, kRowStrideGated, 0x2000u + static_cast<uint32_t>(mode) * 101u);

                // Batched prep+scatter into VmmPagedBlockPool (layer kTestLayer)
                db::launch_dense_batch_global_prep_scatter(
                    d_qkvg, d_q, kv_desc, kTestLayer, d_row_slot, d_row_pos,
                    chunk, kHq, kHkv, mode, /*has_gate=*/true, kEps);

                // Solo prep+scatter into slot s's solo KV pool
                const int prep_h_blks = (kHq + kHkv + 3) / 4;
                if (mode == db::DENSE_KV_BF16) {
                    solo::dense_attn_prep_global_nope_kernel<solo::DENSE_KV_BF16><<<dim3(chunk, prep_h_blks), 128>>>(
                        d_qkvg, d_q,
                        reinterpret_cast<__nv_bfloat16*>(solo_sub0[s]),
                        reinterpret_cast<__nv_bfloat16*>(solo_sub1[s]),
                        nullptr, nullptr, solo_pt[s], d_row_pos, nullptr, nullptr,
                        chunk, kHq, kHkv, kRowStrideGated, kEps);
                } else if (mode == db::DENSE_KV_K8V8) {
                    solo::dense_attn_prep_global_nope_kernel<solo::DENSE_KV_K8V8><<<dim3(chunk, prep_h_blks), 128>>>(
                        d_qkvg, d_q, nullptr, nullptr,
                        reinterpret_cast<uint32_t*>(solo_sub0[s]),
                        reinterpret_cast<float*>(solo_sub1[s]),
                        solo_pt[s], d_row_pos, nullptr, nullptr,
                        chunk, kHq, kHkv, kRowStrideGated, kEps);
                } else if (mode == db::DENSE_KV_K4V4) {
                    solo::dense_attn_prep_global_nope_kernel<solo::DENSE_KV_K4V4><<<dim3(chunk, prep_h_blks), 128>>>(
                        d_qkvg, d_q, nullptr, nullptr,
                        reinterpret_cast<uint32_t*>(solo_sub0[s]),
                        reinterpret_cast<float*>(solo_sub1[s]),
                        solo_pt[s], d_row_pos, nullptr, nullptr,
                        chunk, kHq, kHkv, kRowStrideGated, kEps);
                } else {
                    solo::dense_attn_prep_global_nope_kernel<solo::DENSE_KV_NVFP4><<<dim3(chunk, prep_h_blks), 128>>>(
                        d_qkvg, d_q, nullptr, nullptr,
                        reinterpret_cast<uint32_t*>(solo_sub0[s]),
                        reinterpret_cast<float*>(solo_sub1[s]),
                        solo_pt[s], d_row_pos, nullptr, nullptr,
                        chunk, kHq, kHkv, kRowStrideGated, kEps);
                }
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // ---- 2A: c=16 Batched Global Decode (`prep_scatter` + `global_decode`) vs Solo ----
        float worst_dec_abs = 0.0f;
        {
            std::vector<int32_t> h_sl(C), h_ps(C);
            for (int s = 0; s < C; ++s) {
                h_sl[s] = s;
                h_ps[s] = hist_lens[s];
            }
            CHECK_CUDA(cudaMemcpy(d_row_slot, h_sl.data(), C * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_row_pos,  h_ps.data(), C * sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_qkvg_rows_kernel<<<dim3(C, (kRowStrideGated + 127) / 128), 128>>>(
                d_qkvg, d_row_slot, d_row_pos, C, kHq, kHkv, kRowStrideGated, 0x2A00u + static_cast<uint32_t>(mode));

            db::launch_dense_batch_global_prep_scatter(
                d_qkvg, d_q, kv_desc, kTestLayer, d_row_slot, d_row_pos,
                C, kHq, kHkv, mode, true, kEps);
            db::launch_dense_batch_global_decode(
                d_q, d_qkvg, kv_desc, kTestLayer, d_out_batch,
                d_m3_scratch, m3_bytes, d_row_slot, d_row_pos,
                C, kHq, kHkv, mode, true, kQkScaleFactor, /*max_splits=*/32);

            for (int s = 0; s < C; ++s) {
                solo::launch_dense_global_nope_attn(
                    d_qkvg + static_cast<size_t>(s) * kRowStrideGated, d_q,
                    (mode == db::DENSE_KV_BF16) ? reinterpret_cast<__nv_bfloat16*>(solo_sub0[s]) : nullptr,
                    (mode == db::DENSE_KV_BF16) ? reinterpret_cast<__nv_bfloat16*>(solo_sub1[s]) : nullptr,
                    (mode != db::DENSE_KV_BF16) ? reinterpret_cast<uint32_t*>(solo_sub0[s]) : nullptr,
                    (mode != db::DENSE_KV_BF16) ? reinterpret_cast<float*>(solo_sub1[s]) : nullptr,
                    d_out_solo + static_cast<size_t>(s) * kCq,
                    d_solo_pm, d_solo_pl, d_solo_po,
                    solo_pt[s], d_row_pos + s, /*T=*/1, kHq, kHkv, smode,
                    true, kQkScaleFactor, kEps, nullptr, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hb(static_cast<size_t>(C) * kCq), hs(static_cast<size_t>(C) * kCq);
            CHECK_CUDA(cudaMemcpy(hb.data(), d_out_batch, hb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs.data(), d_out_solo,  hs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            for (int s = 0; s < C; ++s) {
                const DiffMetrics dm = compare_bf16(&hb[static_cast<size_t>(s) * kCq],
                                                    &hs[static_cast<size_t>(s) * kCq], kCq);
                worst_dec_abs = (std::max)(worst_dec_abs, dm.max_abs);
                CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 1e-3f && dm.rel_l2 <= 5e-3 && dm.cos_sim >= 0.9999,
                      "2A Global %s decode mismatch slot=%d pos=%d: max_abs=%.6f rel_l2=%.6f cos=%.7f",
                      kv_mode_name(mode), s, h_ps[s], dm.max_abs, dm.rel_l2, dm.cos_sim);
            }
        }

        // ---- 2B: Mixed Varlen Sarathi Global (`prep_scatter` + `global_varlen`) vs Solo ----
        float worst_var_abs = 0.0f;
        {
            std::vector<int32_t> h_sl, h_ps, h_cu(C + 1, 0);
            for (int s = 0; s < C; ++s) {
                h_cu[s + 1] = h_cu[s] + varlen_lens[s];
                for (int j = 0; j < varlen_lens[s]; ++j) {
                    h_sl.push_back(s);
                    h_ps.push_back(hist_lens[s] + 1 + j);
                }
            }
            const int n_rows = h_cu[C];
            CHECK_CUDA(cudaMemcpy(d_row_slot, h_sl.data(), n_rows * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_row_pos,  h_ps.data(), n_rows * sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_qkvg_rows_kernel<<<dim3(n_rows, (kRowStrideGated + 127) / 128), 128>>>(
                d_qkvg, d_row_slot, d_row_pos, n_rows, kHq, kHkv, kRowStrideGated, 0x2B00u + static_cast<uint32_t>(mode));

            db::launch_dense_batch_global_prep_scatter(
                d_qkvg, d_q, kv_desc, kTestLayer, d_row_slot, d_row_pos,
                n_rows, kHq, kHkv, mode, true, kEps);
            db::launch_dense_batch_global_varlen(
                d_q, d_qkvg, kv_desc, kTestLayer, d_out_batch,
                d_row_slot, d_row_pos, n_rows, kHq, kHkv, mode, true, kQkScaleFactor);

            // For K4V4 varlen, launch exact FP32 GPU ref BEFORE solo overwrites d_q!
            // Solo's M3 K4V4 prefill (`dense_global_attn_m3.cuh:2078-2129`) uses 8-bit `P_u8`
            // quantization (~0.003 rel_l2, matching `test_m3_global_attn.cu:761`), whereas our
            // batched kernel uses higher-precision 10-bit FP16-TC (`P_f16 @ V_f16`).
            __nv_bfloat16* d_k4_fp32_ref = nullptr;
            if (mode == db::DENSE_KV_K4V4) {
                CHECK_CUDA(cudaMalloc(&d_k4_fp32_ref, static_cast<size_t>(n_rows) * kCq * sizeof(__nv_bfloat16)));
                const float scale = kQkScaleFactor / std::sqrt(static_cast<float>(kHeadDim));
                const int gate_off = kCq + 2 * kCkv;
                exact_fp32_batch_k4v4_ref_kernel<<<dim3(n_rows, (kHq + 3) / 4), 128>>>(
                    d_q, d_qkvg, kv_desc, kTestLayer, d_row_slot, d_row_pos,
                    d_k4_fp32_ref, n_rows, kHq, kHkv, kRowStrideGated, gate_off, scale);
            }

            for (int s = 0; s < C; ++s) {
                solo::launch_dense_global_nope_attn(
                    d_qkvg + static_cast<size_t>(h_cu[s]) * kRowStrideGated, d_q,
                    (mode == db::DENSE_KV_BF16) ? reinterpret_cast<__nv_bfloat16*>(solo_sub0[s]) : nullptr,
                    (mode == db::DENSE_KV_BF16) ? reinterpret_cast<__nv_bfloat16*>(solo_sub1[s]) : nullptr,
                    (mode != db::DENSE_KV_BF16) ? reinterpret_cast<uint32_t*>(solo_sub0[s]) : nullptr,
                    (mode != db::DENSE_KV_BF16) ? reinterpret_cast<float*>(solo_sub1[s]) : nullptr,
                    d_out_solo + static_cast<size_t>(h_cu[s]) * kCq,
                    d_solo_pm, d_solo_pl, d_solo_po,
                    solo_pt[s], d_row_pos + h_cu[s], varlen_lens[s], kHq, kHkv, smode,
                    true, kQkScaleFactor, kEps, nullptr, nullptr, nullptr, d_m3_scratch, m3_bytes, 170);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hb(static_cast<size_t>(n_rows) * kCq), hs(static_cast<size_t>(n_rows) * kCq);
            std::vector<__nv_bfloat16> href_k4;
            CHECK_CUDA(cudaMemcpy(hb.data(), d_out_batch, hb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs.data(), d_out_solo,  hs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            if (d_k4_fp32_ref != nullptr) {
                href_k4.resize(static_cast<size_t>(n_rows) * kCq);
                CHECK_CUDA(cudaMemcpy(href_k4.data(), d_k4_fp32_ref, href_k4.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaFree(d_k4_fp32_ref));
                d_k4_fp32_ref = nullptr;
            }
            for (int r = 0; r < n_rows; ++r) {
                const DiffMetrics dm = compare_bf16(&hb[static_cast<size_t>(r) * kCq],
                                                    &hs[static_cast<size_t>(r) * kCq], kCq);
                if (mode == db::DENSE_KV_K4V4) {
                    // 1) Strict <= 1e-3f check against exact FP32 K4V4 math:
                    const DiffMetrics dm_fp32 = compare_bf16(&hb[static_cast<size_t>(r) * kCq],
                                                             &href_k4[static_cast<size_t>(r) * kCq], kCq);
                    worst_var_abs = (std::max)(worst_var_abs, dm_fp32.max_abs);
                    CHECK(dm_fp32.n_nan_inf == 0 && dm_fp32.max_abs <= 1e-3f &&
                          dm_fp32.rel_l2 < 0.005 && dm_fp32.cos_sim >= 0.99998,
                          "2B Global K4V4 varlen vs exact FP32 mismatch row=%d slot=%d pos=%d: max_abs=%.6f rel_l2=%.6f cos=%.7f",
                          r, h_sl[r], h_ps[r], dm_fp32.max_abs, dm_fp32.rel_l2, dm_fp32.cos_sim);
                    // 2) Cross-check vs solo M3-INT8 prefill (`dense_global_attn_m3.cuh:2078-2129`,
                    //    `P_u8` quant; matches `tests/test_m3_global_attn.cu:761` envelope):
                    CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 2.5e-3f &&
                          dm.rel_l2 < 0.005 && dm.cos_sim >= 0.99998,
                          "2B Global K4V4 varlen vs solo M3-INT8 mismatch row=%d slot=%d pos=%d: max_abs=%.6f rel_l2=%.6f cos=%.7f",
                          r, h_sl[r], h_ps[r], dm.max_abs, dm.rel_l2, dm.cos_sim);
                } else {
                    worst_var_abs = (std::max)(worst_var_abs, dm.max_abs);
                    CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 1e-3f && dm.rel_l2 <= 5e-3 && dm.cos_sim >= 0.9999,
                          "2B Global %s varlen mismatch row=%d slot=%d pos=%d: max_abs=%.6f rel_l2=%.6f cos=%.7f",
                          kv_mode_name(mode), r, h_sl[r], h_ps[r], dm.max_abs, dm.rel_l2, dm.cos_sim);
                }
            }

            // ---- 2C: Verify `launch_dense_batch_gather_emit_rows` (bit-exact + dummy zeroing) ----
            if (mode == db::DENSE_KV_BF16) {
                const int n_emit = C + 4;
                std::vector<int32_t> h_eidx(n_emit), h_eslot(n_emit);
                for (int s = 0; s < C; ++s) {
                    h_eidx[s]  = h_cu[s + 1] - 1;
                    h_eslot[s] = s;
                }
                for (int s = C; s < n_emit; ++s) {
                    h_eidx[s]  = 0;
                    h_eslot[s] = -1; // Dummy -> MUST zero row!
                }
                CHECK_CUDA(cudaMemcpy(d_emit_idx,  h_eidx.data(),  n_emit * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_emit_slot, h_eslot.data(), n_emit * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_emit_out, 0x5A, static_cast<size_t>(n_emit) * kCq * sizeof(__nv_bfloat16)));

                db::launch_dense_batch_gather_emit_rows(d_out_batch, d_emit_idx, d_emit_slot, d_emit_out, n_emit, kCq);
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> h_em(static_cast<size_t>(n_emit) * kCq);
                CHECK_CUDA(cudaMemcpy(h_em.data(), d_emit_out, h_em.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                for (int s = 0; s < C; ++s) {
                    const DiffMetrics dm = compare_bf16(&h_em[static_cast<size_t>(s) * kCq],
                                                        &hb[static_cast<size_t>(h_eidx[s]) * kCq], kCq);
                    CHECK(dm.diff_bits == 0, "gather_emit_rows bit mismatch on real slot %d: %zu", s, dm.diff_bits);
                }
                for (int s = C; s < n_emit; ++s) {
                    for (int c = 0; c < kCq; ++c) {
                        CHECK(bf16_to_u16(h_em[static_cast<size_t>(s) * kCq + c]) == 0u,
                              "gather_emit_rows failed to zero dummy row %d col %d", s, c);
                    }
                }
            }
        }

        for (int s = 0; s < C; ++s) {
            CHECK_CUDA(cudaFree(solo_sub0[s]));
            CHECK_CUDA(cudaFree(solo_sub1[s]));
            CHECK_CUDA(cudaFree(solo_pt[s]));
            pool.release_slot_pages(s, 0, /*keep_cow_prefix=*/false);
        }
        pool.evict_all_prefix_cache();
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK(pool.trim_unused_vmm_tail(), "pool trim failed");
        const auto pst = pool.stats();
        CHECK(pst.free_pages == pst.total_pages && pst.active_pages == 0 && pst.committed_bytes == 0ULL,
              "Suite 2 %s page leak: free=%d total=%d active=%d",
              kv_mode_name(mode), pst.free_pages, pst.total_pages, pst.active_pages);

        std::printf("  [PASS] %-5s c=16 13L VMM decode max_abs=%.6f, varlen max_abs=%.6f <= 1e-3 (0 leaked pages)\n",
                    kv_mode_name(mode), worst_dec_abs, worst_var_abs);
    }

    CHECK_CUDA(cudaFree(d_m3_scratch));
    CHECK_CUDA(cudaFree(d_qkvg));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_out_batch));
    CHECK_CUDA(cudaFree(d_out_solo));
    CHECK_CUDA(cudaFree(d_emit_out));
    CHECK_CUDA(cudaFree(d_solo_pm));
    CHECK_CUDA(cudaFree(d_solo_pl));
    CHECK_CUDA(cudaFree(d_solo_po));
    CHECK_CUDA(cudaFree(d_row_slot));
    CHECK_CUDA(cudaFree(d_row_pos));
    CHECK_CUDA(cudaFree(d_emit_idx));
    CHECK_CUDA(cudaFree(d_emit_slot));
}

// ============================================================================
// Suite 3: Dummy Bucket Padding (`slot_id = -1`) 0-Bit Invariance & 10x Graph Determinism
// ============================================================================
static void run_suite3_bucket_padding_and_graph_determinism() {
    std::printf("\n[Suite 3] Dummy Bucket Padding (slot_id=-1) 0-Bit Invariance & 10x CUDA Graph Determinism...\n");

    const size_t swa_ring_bytes = optc::paged_kv_align_up(
        static_cast<size_t>(kHkv) * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16));
    const auto [sub0_b, sub1_b] = global_page_sub_bytes(db::DENSE_KV_K4V4, kHkv);

    optc::SlotStateSlabConfig scfg;
    scfg.max_slots  = 64;
    scfg.slot_bytes = 2 * swa_ring_bytes;
    scfg.device     = 0;
    optc::LazySlotStateSlab slab;
    CHECK(slab.init(scfg), "Suite 3 slab init failed");

    optc::PagedKvPoolConfig pcfg;
    pcfg.max_slots          = 64;
    pcfg.max_pages_per_slot = 4;
    pcfg.total_pages        = 192;
    pcfg.page_tokens        = kPageTokens;
    pcfg.num_layers         = kGlobalLayers;
    pcfg.num_sub_tensors    = 2;
    pcfg.sub_tensor_bytes   = {sub0_b, sub1_b, 0ULL, 0ULL};
    pcfg.device             = 0;
    optc::VmmPagedBlockPool pool;
    CHECK(pool.init(pcfg), "Suite 3 pool init failed");

    // Acquire 64 slots: slots 0..61 are active candidates, slot 62 & 63 remain canary idle slots (poisoned 0xA5)
    constexpr int kMaxReal = 62;
    std::vector<int32_t> slot_hist(64, 0);
    for (int s = 0; s < 64; ++s) {
        void* p = nullptr;
        CHECK(slab.acquire_slot(s, p), "acquire_slot(%d) failed", s);
        std::vector<int32_t> pgs;
        CHECK(pool.alloc_pages_for_slot(s, 2, pgs), "alloc_pages_for_slot(%d) failed", s);
        slot_hist[s] = 16 + ((s * 29) % 700); // spans 1..2 pages
    }
    CHECK(slab.sync_slot_ptrs_to_device(), "slab sync failed");
    CHECK(pool.sync_all_block_tables_to_device(), "pool sync failed");

    const db::DenseBatchGlobalKvDesc kv_desc = to_batch_kv_desc(pool.device_view());
    db::DenseBatchSwaSlabDesc sdesc{};
    sdesc.d_slot_ptrs    = slab.d_slot_ptrs();
    sdesc.swa_ring_bytes = swa_ring_bytes;
    sdesc.n_swa_layers   = 1;
    sdesc.ring_cap       = kSwaWindow;
    sdesc.swa_window     = kSwaWindow;
    sdesc.max_slots      = 64;

    // Populate SWA rings & Global K4V4 history for slots 0..61, and poison canary slots 62..63 with 0xA5!
    const size_t m3_bytes = 32ULL * 1024ULL * 1024ULL;
    void* d_m3_scratch = nullptr;
    __nv_bfloat16 *d_qkvg = nullptr, *d_q = nullptr;
    __nv_bfloat16 *d_swa_out_unpad = nullptr, *d_swa_out_pad = nullptr;
    __nv_bfloat16 *d_glb_out_unpad = nullptr, *d_glb_out_pad = nullptr;
    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
    float2 *d_rope = nullptr;
    int32_t *d_row_slot = nullptr, *d_row_pos = nullptr;
    unsigned long long *d_err = nullptr;

    CHECK_CUDA(cudaMalloc(&d_m3_scratch,    m3_bytes));
    CHECK_CUDA(cudaMalloc(&d_qkvg,          64ULL * kRowStrideGated * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q,             64ULL * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_swa_out_unpad, 64ULL * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_swa_out_pad,   64ULL * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_glb_out_unpad, 64ULL * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_glb_out_pad,   64ULL * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_pm,            64ULL * kHq * 8ULL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pl,            64ULL * kHq * 8ULL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_po,            64ULL * kHq * 8ULL * kHeadDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rope,          64ULL * 64ULL * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&d_row_slot,      64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_row_pos,       64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_err,           sizeof(unsigned long long)));

    // Populate history for slots 0..61
    {
        __nv_bfloat16* d_tmp_qkvg = nullptr;
        __nv_bfloat16* d_tmp_q    = nullptr;
        int32_t *d_ts = nullptr, *d_tp = nullptr;
        CHECK_CUDA(cudaMalloc(&d_tmp_qkvg, 512ULL * kRowStrideGated * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_tmp_q,    512ULL * kCq * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ts,       512 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tp,       512 * sizeof(int32_t)));
        for (int s = 0; s < kMaxReal; ++s) {
            auto* dk = reinterpret_cast<__nv_bfloat16*>(slab.slot_ptr(s));
            auto* dv = reinterpret_cast<__nv_bfloat16*>(
                reinterpret_cast<uint8_t*>(slab.slot_ptr(s)) + swa_ring_bytes);
            CHECK_CUDA(cudaMemset(dk, 0, swa_ring_bytes));
            CHECK_CUDA(cudaMemset(dv, 0, swa_ring_bytes));
            fill_swa_ring_history_kernel<<<dim3(slot_hist[s], kHkv), 128>>>(
                dk, dv, 0, slot_hist[s], kHkv, kSwaWindow, s, 0x30001u);

            for (int off = 0; off < slot_hist[s]; off += 512) {
                const int ch = (std::min)(512, slot_hist[s] - off);
                std::vector<int32_t> hs(ch, s), hp(ch);
                for (int j = 0; j < ch; ++j) hp[j] = off + j;
                CHECK_CUDA(cudaMemcpy(d_ts, hs.data(), ch * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_tp, hp.data(), ch * sizeof(int32_t), cudaMemcpyHostToDevice));
                fill_qkvg_rows_kernel<<<dim3(ch, (kRowStrideGated + 127) / 128), 128>>>(
                    d_tmp_qkvg, d_ts, d_tp, ch, kHq, kHkv, kRowStrideGated, 0x31001u);
                db::launch_dense_batch_global_prep_scatter(
                    d_tmp_qkvg, d_tmp_q, kv_desc, /*global_layer_idx=*/3,
                    d_ts, d_tp, ch, kHq, kHkv, db::DENSE_KV_K4V4, true, kEps);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaFree(d_tmp_qkvg));
        CHECK_CUDA(cudaFree(d_tmp_q));
        CHECK_CUDA(cudaFree(d_ts));
        CHECK_CUDA(cudaFree(d_tp));
    }

    // Poison canary slots 62 and 63 with 0xA5 (must remain untouched by all dummy bucket runs!)
    for (int cs = 62; cs < 64; ++cs) {
        CHECK_CUDA(cudaMemset(slab.slot_ptr(cs), 0xA5, 2 * swa_ring_bytes));
        const auto bt = pool.slot_block_table_copy(cs);
        for (int32_t pid : bt) {
            CHECK_CUDA(cudaMemset(pool.host_page_sub_ptr(pid, 3, 0), 0xA5, sub0_b));
            CHECK_CUDA(cudaMemset(pool.host_page_sub_ptr(pid, 3, 1), 0xA5, sub1_b));
        }
    }

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    // Test ALL 11 graph buckets {1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64}!
    const int real_counts[db::kDenseBatchNumGraphBuckets] = {
        1, 1, 3, 5, 11, 17, 25, 33, 41, 49, 55
    };

    for (int bi = 0; bi < db::kDenseBatchNumGraphBuckets; ++bi) {
        const int B      = kGraphBuckets[bi];
        const int n_real = real_counts[bi];

        // Prepare real rows [0..n_real-1] + dummy rows [n_real..B-1]
        std::vector<int32_t> h_slots_real(n_real), h_pos_real(n_real);
        for (int i = 0; i < n_real; ++i) {
            h_slots_real[i] = i;
            h_pos_real[i]   = slot_hist[i];
        }
        std::vector<int32_t> h_slots_pad(B, -1), h_pos_pad(B, 0);
        for (int i = 0; i < n_real; ++i) {
            h_slots_pad[i] = h_slots_real[i];
            h_pos_pad[i]   = h_pos_real[i];
        }

        // Fill QKV_G for [0..B-1]; poison dummy QKV_G rows with BF16 NaN (0x7FC0) to prove dummy rows are cleanly skipped!
        CHECK_CUDA(cudaMemcpy(d_row_slot, h_slots_real.data(), n_real * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_row_pos,  h_pos_real.data(),   n_real * sizeof(int32_t), cudaMemcpyHostToDevice));
        fill_qkvg_rows_kernel<<<dim3(n_real, (kRowStrideGated + 127) / 128), 128>>>(
            d_qkvg, d_row_slot, d_row_pos, n_real, kHq, kHkv, kRowStrideGated, 0x3B00u + bi);
        if (B > n_real) {
            std::vector<uint16_t> h_nan(static_cast<size_t>(B - n_real) * kRowStrideGated, 0x7FC0u);
            CHECK_CUDA(cudaMemcpy(d_qkvg + static_cast<size_t>(n_real) * kRowStrideGated,
                                  h_nan.data(), h_nan.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }

        // 1. Unpadded execution (`bucket_seqs = n_real`, fixed `max_splits = 8` for both SWA and Global)
        db::launch_dense_batch_precompute_rope(d_row_pos, d_row_slot, d_rope, n_real, kRopeTheta);
        db::launch_dense_batch_swa_decode(
            d_qkvg, d_q, sdesc, 0, d_swa_out_unpad,
            d_pm, d_pl, d_po, d_row_slot, d_row_pos,
            n_real, kHq, kHkv, true, kRopeTheta, kQkScaleFactor, kEps, 8, d_rope);
        db::launch_dense_batch_global_prep_scatter(
            d_qkvg, d_q, kv_desc, 3, d_row_slot, d_row_pos,
            n_real, kHq, kHkv, db::DENSE_KV_K4V4, true, kEps);
        db::launch_dense_batch_global_decode(
            d_q, d_qkvg, kv_desc, 3, d_glb_out_unpad,
            d_m3_scratch, m3_bytes, d_row_slot, d_row_pos,
            n_real, kHq, kHkv, db::DENSE_KV_K4V4, true, kQkScaleFactor, 8);
        CHECK_CUDA(cudaDeviceSynchronize());

        // 2. Capture CUDA Graph for bucket B with ALL-DUMMY metadata (matches production warmup!)
        std::vector<int32_t> h_all_dummy_slots(B, -1), h_all_dummy_pos(B, 0);
        CHECK_CUDA(cudaMemcpyAsync(d_row_slot, h_all_dummy_slots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_row_pos,  h_all_dummy_pos.data(),   B * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        db::launch_dense_batch_precompute_rope(d_row_pos, d_row_slot, d_rope, B, kRopeTheta, st);
        db::launch_dense_batch_swa_decode(
            d_qkvg, d_q, sdesc, 0, d_swa_out_pad,
            d_pm, d_pl, d_po, d_row_slot, d_row_pos,
            B, kHq, kHkv, true, kRopeTheta, kQkScaleFactor, kEps, 8, d_rope, st);
        db::launch_dense_batch_global_prep_scatter(
            d_qkvg, d_q, kv_desc, 3, d_row_slot, d_row_pos,
            B, kHq, kHkv, db::DENSE_KV_K4V4, true, kEps, st);
        db::launch_dense_batch_global_decode(
            d_q, d_qkvg, kv_desc, 3, d_glb_out_pad,
            d_m3_scratch, m3_bytes, d_row_slot, d_row_pos,
            B, kHq, kHkv, db::DENSE_KV_K4V4, true, kQkScaleFactor, 8, st);
        CHECK_CUDA(cudaStreamEndCapture(st, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));

        // Upload real+padded metadata and replay captured graph 10x!
        CHECK_CUDA(cudaMemcpyAsync(d_row_slot, h_slots_pad.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_row_pos,  h_pos_pad.data(),   B * sizeof(int32_t), cudaMemcpyHostToDevice, st));

        const size_t real_elems = static_cast<size_t>(n_real) * kCq;
        std::vector<__nv_bfloat16> h_swa_unpad(real_elems), h_glb_unpad(real_elems);
        CHECK_CUDA(cudaMemcpy(h_swa_unpad.data(), d_swa_out_unpad, real_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_glb_unpad.data(), d_glb_out_unpad, real_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        std::vector<__nv_bfloat16> h_swa_r0, h_glb_r0;
        std::vector<__nv_bfloat16> h_swa_cur(static_cast<size_t>(B) * kCq), h_glb_cur(static_cast<size_t>(B) * kCq);

        for (int rep = 0; rep < 10; ++rep) {
            // Sentinel fill before every replay to prove every output is freshly written!
            CHECK_CUDA(cudaMemsetAsync(d_swa_out_pad, 0x3C, static_cast<size_t>(B) * kCq * sizeof(__nv_bfloat16), st));
            CHECK_CUDA(cudaMemsetAsync(d_glb_out_pad, 0x3C, static_cast<size_t>(B) * kCq * sizeof(__nv_bfloat16), st));
            CHECK_CUDA(cudaGraphLaunch(exec, st));
            CHECK_CUDA(cudaStreamSynchronize(st));

            CHECK_CUDA(cudaMemcpy(h_swa_cur.data(), d_swa_out_pad, h_swa_cur.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_glb_cur.data(), d_glb_out_pad, h_glb_cur.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            // 0-bit invariance vs unpadded on real rows
            const DiffMetrics dm_swa_inv = compare_bf16(h_swa_cur.data(), h_swa_unpad.data(), real_elems);
            const DiffMetrics dm_glb_inv = compare_bf16(h_glb_cur.data(), h_glb_unpad.data(), real_elems);
            CHECK(dm_swa_inv.n_nan_inf == 0 && dm_swa_inv.diff_bits == 0,
                  "Bucket B=%d (real=%d) rep=%d SWA padding invariance failed: diff_bits=%zu max_abs=%.6f",
                  B, n_real, rep, dm_swa_inv.diff_bits, dm_swa_inv.max_abs);
            CHECK(dm_glb_inv.n_nan_inf == 0 && dm_glb_inv.diff_bits == 0,
                  "Bucket B=%d (real=%d) rep=%d Global padding invariance failed: diff_bits=%zu max_abs=%.6f",
                  B, n_real, rep, dm_glb_inv.diff_bits, dm_glb_inv.max_abs);

            // Check dummy rows produced zero NaN/Inf
            for (size_t idx = real_elems; idx < static_cast<size_t>(B) * kCq; ++idx) {
                CHECK(std::isfinite(__bfloat162float(h_swa_cur[idx])), "NaN/Inf in SWA dummy row B=%d", B);
                CHECK(std::isfinite(__bfloat162float(h_glb_cur[idx])), "NaN/Inf in Global dummy row B=%d", B);
            }

            // 10x replay determinism
            if (rep == 0) {
                h_swa_r0 = h_swa_cur;
                h_glb_r0 = h_glb_cur;
            } else {
                const DiffMetrics dm_s10 = compare_bf16(h_swa_cur.data(), h_swa_r0.data(), h_swa_cur.size());
                const DiffMetrics dm_g10 = compare_bf16(h_glb_cur.data(), h_glb_r0.data(), h_glb_cur.size());
                CHECK(dm_s10.diff_bits == 0 && dm_g10.diff_bits == 0,
                      "Bucket B=%d 10x Graph replay %d non-deterministic: swa_bits=%zu glb_bits=%zu",
                      B, rep, dm_s10.diff_bits, dm_g10.diff_bits);
            }
        }

        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
    }

    // Verify canary slots 62 & 63 were 100% untouched (0 corrupted bytes!)
    for (int cs = 62; cs < 64; ++cs) {
        unsigned long long h_err = 0;
        CHECK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
        check_byte_value_kernel<<<128, 256>>>(
            reinterpret_cast<const uint8_t*>(slab.slot_ptr(cs)), 2 * swa_ring_bytes, 0xA5, d_err);
        const auto bt = pool.slot_block_table_copy(cs);
        for (int32_t pid : bt) {
            check_byte_value_kernel<<<64, 256>>>(pool.host_page_sub_ptr(pid, 3, 0), sub0_b, 0xA5, d_err);
            check_byte_value_kernel<<<32, 256>>>(pool.host_page_sub_ptr(pid, 3, 1), sub1_b, 0xA5, d_err);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0ULL, "Canary idle slot %d was corrupted (%llu bytes)!", cs, h_err);
    }

    CHECK_CUDA(cudaStreamDestroy(st));
    for (int s = 0; s < 64; ++s) {
        slab.release_slot(s);
        pool.release_slot_pages(s, 0, false);
    }
    pool.evict_all_prefix_cache();
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK(slab.trim_unused_tail() && pool.trim_unused_vmm_tail(), "Suite 3 trim failed");

    CHECK_CUDA(cudaFree(d_m3_scratch));
    CHECK_CUDA(cudaFree(d_qkvg));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_swa_out_unpad));
    CHECK_CUDA(cudaFree(d_swa_out_pad));
    CHECK_CUDA(cudaFree(d_glb_out_unpad));
    CHECK_CUDA(cudaFree(d_glb_out_pad));
    CHECK_CUDA(cudaFree(d_pm));
    CHECK_CUDA(cudaFree(d_pl));
    CHECK_CUDA(cudaFree(d_po));
    CHECK_CUDA(cudaFree(d_rope));
    CHECK_CUDA(cudaFree(d_row_slot));
    CHECK_CUDA(cudaFree(d_row_pos));
    CHECK_CUDA(cudaFree(d_err));

    std::printf("  [PASS] All 11 buckets {1,2,4,8,16,24,32,40,48,56,64}: 0-bit padding invariance + 10x Graph diff_bits==0 + 0 canary corruption\n");
}

// ============================================================================
// Suite 4: Batched Sampler Parity (Greedy + Philox4x32-10 Sampled + Sparse CSR Penalties)
// ============================================================================
static inline float philox4x32_10_u01_ref(uint64_t seed, uint32_t pos, uint32_t salt) noexcept {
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
    return (std::min)((std::max)(u, 1e-7f), 1.0f - 1e-7f);
}

// Exact solo CPU sampler oracle matching `dense_hybrid_gemm_kernels.cu:567-1484`
static int32_t cpu_ref_sample_row(
    const float* row_logits,
    int V,
    const db::SampleParamsDevice& sp,
    int32_t pos_id,
    int32_t slot_id,
    const db::SparsePenaltyEntry* pen_entries,
    int32_t pen_beg,
    int32_t pen_end,
    int32_t use_pen
) {
    if (slot_id < 0) return -1;

    const int K = (sp.temperature <= 0.0f) ? 1 : (std::max)(1, (std::min)(sp.top_k, db::kMaxTopK));
    const bool has_rep    = (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f);
    const bool pen_active = (use_pen != 0) && (pen_entries != nullptr) && (pen_end > pen_beg) &&
                            (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f || has_rep);

    // Collect top-K using exact (value desc, token_id asc) tie-breaking
    struct Cand { float v; int32_t id; };
    auto better = [](const Cand& a, const Cand& b) noexcept -> bool {
        return (a.v > b.v) || (a.v == b.v && a.id < b.id);
    };

    std::vector<Cand> top;
    top.reserve(static_cast<size_t>(K + 1));
    for (int32_t i = 0; i < V; ++i) {
        float v = row_logits[i];
        if (!std::isfinite(v)) {
            v = -1e30f;
        } else {
            if (pen_active) {
                int32_t c = 0;
                for (int32_t p = pen_beg; p < pen_end; ++p) {
                    if (pen_entries[p].token_id == i) c += pen_entries[p].count;
                }
                if (c > 0) {
                    if (has_rep) {
                        v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                    }
                    v -= sp.presence_penalty + sp.frequency_penalty * static_cast<float>(c);
                }
            }
            if (v < -1e30f) v = -1e30f;
        }
        v += 0.0f; // canonicalize -0.0f -> +0.0f
        Cand cand{v, i};
        if (static_cast<int>(top.size()) < K) {
            top.push_back(cand);
            std::push_heap(top.begin(), top.end(), better); // worst element on top of heap
        } else if (better(cand, top.front())) {
            std::pop_heap(top.begin(), top.end(), better);
            top.back() = cand;
            std::push_heap(top.begin(), top.end(), better);
        }
    }
    std::sort(top.begin(), top.end(), better);

    if (top.empty()) return 0;
    if (sp.temperature <= 0.0f || K <= 1) return top[0].id;

    const int avail = static_cast<int>(top.size());
    const float inv_t = 1.0f / (std::max)(sp.temperature, 1e-5f);
    const float m0 = top[0].v * inv_t;
    std::vector<float> probs(avail, 0.0f);
    float sum_p = 0.0f;
    for (int k = 0; k < avail; ++k) {
        probs[k] = std::exp(top[k].v * inv_t - m0);
        sum_p += probs[k];
    }
    const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
    int eff_k = avail;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        const float thresh = sp.min_p * probs[0];
        int mk = 1;
        for (int k = 1; k < eff_k; ++k) {
            if (probs[k] >= thresh) mk = k + 1;
            else break;
        }
        eff_k = mk;
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        float cum = 0.0f;
        int pk = 1;
        for (int k = 0; k < eff_k; ++k) {
            cum += probs[k] * inv_sum;
            pk = k + 1;
            if (cum >= sp.top_p) break;
        }
        eff_k = pk;
    }
    const float u = philox4x32_10_u01_ref(sp.seed, static_cast<uint32_t>(pos_id), 0xA511E9B3u);
    float norm_p = 0.0f;
    for (int k = 0; k < eff_k; ++k) norm_p += probs[k];
    const float target = u * norm_p;
    float run = 0.0f;
    int32_t chosen = top[eff_k - 1].id;
    for (int k = 0; k < eff_k; ++k) {
        run += probs[k];
        if (run >= target) {
            chosen = top[k].id;
            break;
        }
    }
    return chosen;
}

static void run_suite4_sampler_for_vocab(int V, const char* tag) {
    constexpr int n_emit = 64;
    const size_t logits_elems = static_cast<size_t>(n_emit) * static_cast<size_t>(V);

    std::vector<float> h_logits(logits_elems);
    // Deterministic background logits in [-6.0, -1.0] so planted peaks & ties are clean and unmistakable
    uint32_t rng = 0x5A170001u ^ static_cast<uint32_t>(V);
    auto next_u32 = [&]() noexcept -> uint32_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    for (size_t i = 0; i < logits_elems; ++i) {
        h_logits[i] = -6.0f + 4.5f * (static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f);
    }

    std::vector<db::SampleParamsDevice> h_params(n_emit);
    std::vector<int32_t> h_pos(n_emit), h_slot(n_emit), h_use_pen(n_emit, 0);
    std::vector<db::SparsePenaltyEntry> h_pen_entries;
    std::vector<int32_t> h_pen_offsets(n_emit + 1, 0);

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    for (int r = 0; r < n_emit; ++r) {
        h_pen_offsets[r] = static_cast<int32_t>(h_pen_entries.size());
        float* row = &h_logits[static_cast<size_t>(r) * V];
        h_pos[r]   = (r * 137) % 8192;
        h_slot[r]  = (r < 48) ? r : -1; // Rows 48..63 are dummy slots!

        db::SampleParamsDevice sp{};
        sp.top_k             = 20;
        sp.temperature       = 0.0f;
        sp.top_p             = 0.95f;
        sp.min_p             = 0.0f;
        sp.seed              = 0x123456789ABCDEF0ULL ^ (static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL);
        sp.presence_penalty   = 0.0f;
        sp.frequency_penalty  = 0.0f;
        sp.repetition_penalty = 1.0f;

        if (r == 0) {
            // Exact float tie across distant blocks -> lower token_id MUST win!
            row[513 % V]       = 7.5f;
            row[(V - 73) % V]  = 7.5f;
            row[(V / 2) % V]   = 7.5f;
        } else if (r == 1) {
            // Exact -0.0f vs +0.0f tie -> lower token_id MUST win!
            row[100 % V] = -0.0f;
            row[200 % V] = +0.0f;
        } else if (r == 2) {
            // NaN / +Inf / -Inf sanitization -> finite winner MUST win!
            row[17 % V]       = qnan;
            row[33 % V]       = pinf;
            row[(V - 5) % V]  = ninf;
            row[(V / 3) % V]  = 2.25f;
        } else if (r == 3) {
            // Sparse CSR presence penalty flips greedy winner!
            const int t_top = 42 % V;
            const int t_sec = (V - 19) % V;
            row[t_top] = 5.0f;
            row[t_sec] = 4.2f;
            sp.presence_penalty = 1.5f;
            h_use_pen[r] = 1;
            h_pen_entries.push_back(db::SparsePenaltyEntry{t_top, 1});
        } else if (r == 4) {
            // Sparse CSR frequency penalty (count=4) flips greedy winner!
            const int t_top = 88 % V;
            const int t_sec = 999 % V;
            row[t_top] = 6.0f;
            row[t_sec] = 4.5f;
            sp.presence_penalty  = 0.25f;
            sp.frequency_penalty = 0.50f; // total penalty = 0.25 + 4*0.50 = 2.25 -> 3.75 < 4.5!
            h_use_pen[r] = 1;
            h_pen_entries.push_back(db::SparsePenaltyEntry{t_top, 4});
            h_pen_entries.push_back(db::SparsePenaltyEntry{12 % V, 2});
        } else if (r == 5) {
            // use_pen == 0 MUST ignore non-empty CSR entries!
            const int t_top = 123 % V;
            const int t_sec = 456 % V;
            row[t_top] = 5.0f;
            row[t_sec] = 4.5f;
            sp.presence_penalty  = 3.0f;
            sp.frequency_penalty = 2.0f;
            h_use_pen[r] = 0;
            h_pen_entries.push_back(db::SparsePenaltyEntry{t_top, 5});
        } else if (r == 6) {
            // use_pen == 1 with EMPTY CSR slice!
            row[777 % V] = 8.0f;
            sp.presence_penalty  = 1.0f;
            sp.frequency_penalty = 1.0f;
            h_use_pen[r] = 1;
        } else if (r == 7) {
            // Greedy via top_k = 1 even with temperature > 0!
            row[(V - 1) % V] = 9.0f;
            sp.temperature = 0.85f;
            sp.top_k       = 1;
        } else if (r < 48) {
            // Heterogeneous Philox4x32-10 sampled rows (temp, top_k, top_p, min_p, sparse CSR penalties)
            const float temps[4] = {0.35f, 0.70f, 1.00f, 1.35f};
            const int   topks[6] = {4, 8, 16, 20, 40, 64};
            const float topps[4] = {0.55f, 0.85f, 0.95f, 1.00f};
            const float minps[4] = {0.0f, 0.05f, 0.15f, 0.25f};
            sp.temperature = temps[r % 4];
            sp.top_k       = topks[r % 6];
            sp.top_p       = topps[(r / 4) % 4];
            sp.min_p       = minps[(r / 8) % 4];
            // Plant 64 distinct top candidates spread across the vocabulary with crisp logit spacing
            // (all >= -0.30f > max background -1.50f, so top_k up to 64 is 100% covered!)
            for (int k = 0; k < 64; ++k) {
                const int tid = static_cast<int>((static_cast<size_t>(k) * 4099ULL + static_cast<size_t>(r) * 131ULL) % static_cast<size_t>(V));
                row[tid] = 6.0f - static_cast<float>(k) * 0.10f;
            }
            if ((r & 1) == 1) {
                h_use_pen[r]          = 1;
                sp.presence_penalty   = 0.40f;
                sp.frequency_penalty  = 0.25f;
                sp.repetition_penalty = ((r & 3) == 3) ? 1.35f : 1.0f;
                for (int j = 0; j < 6; ++j) {
                    const int tid = static_cast<int>((static_cast<size_t>(j) * 4099ULL + static_cast<size_t>(r) * 131ULL) % static_cast<size_t>(V));
                    h_pen_entries.push_back(db::SparsePenaltyEntry{tid, 1 + (j % 4)});
                }
            }
            // Ensure deterministic clean margin around CDF draw boundary so host std::exp and
            // device --use_fast_math expf cannot diverge by 1 ULP on any boundary sample.
            const int32_t pen_beg_r = h_pen_offsets[r];
            const int32_t pen_end_r = static_cast<int32_t>(h_pen_entries.size());
            const bool has_rep_r    = (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f);
            for (int tries = 0; tries < 64; ++tries) {
                const float u = philox4x32_10_u01_ref(sp.seed, static_cast<uint32_t>(h_pos[r]), 0xA511E9B3u);
                std::vector<float> topv;
                topv.reserve(64);
                for (int k = 0; k < 64; ++k) {
                    const int tid = static_cast<int>((static_cast<size_t>(k) * 4099ULL + static_cast<size_t>(r) * 131ULL) % static_cast<size_t>(V));
                    float lv = row[tid];
                    if (h_use_pen[r] != 0) {
                        for (int32_t p = pen_beg_r; p < pen_end_r; ++p) {
                            if (h_pen_entries[p].token_id == tid) {
                                if (has_rep_r) {
                                    lv = (lv > 0.0f) ? (lv / sp.repetition_penalty) : (lv * sp.repetition_penalty);
                                }
                                lv -= sp.presence_penalty + sp.frequency_penalty * static_cast<float>(h_pen_entries[p].count);
                            }
                        }
                    }
                    topv.push_back(lv);
                }
                std::sort(topv.begin(), topv.end(), std::greater<float>());
                const int eff_lim = (std::min)(64, sp.top_k);
                const float inv_t = 1.0f / sp.temperature;
                const float m0 = topv[0] * inv_t;
                float sum_p = 0.0f;
                std::vector<float> pr(eff_lim);
                for (int k = 0; k < eff_lim; ++k) { pr[k] = std::exp(topv[k] * inv_t - m0); sum_p += pr[k]; }
                int ek = eff_lim;
                bool clean = true;
                if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
                    const float th = sp.min_p * pr[0];
                    int mk = 1;
                    for (int k = 1; k < ek; ++k) {
                        if (std::fabs(pr[k] - th) < 1e-3f * pr[0]) clean = false;
                        if (pr[k] >= th) mk = k + 1;
                        else break;
                    }
                    ek = mk;
                }
                if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
                    float cum = 0.0f;
                    int pk = 1;
                    for (int k = 0; k < ek; ++k) {
                        cum += pr[k] / sum_p;
                        if (std::fabs(cum - sp.top_p) < 1e-3f) clean = false;
                        pk = k + 1;
                        if (cum >= sp.top_p) break;
                    }
                    ek = pk;
                }
                float norm_p = 0.0f;
                for (int k = 0; k < ek; ++k) norm_p += pr[k];
                const float tgt = u * norm_p;
                float run = 0.0f;
                for (int k = 0; k < ek; ++k) {
                    run += pr[k];
                    if (std::fabs(run - tgt) < 1e-3f * norm_p) clean = false;
                }
                if (clean) break;
                sp.seed += 1ULL;
            }
        } else {
            // Dummy row (slot == -1): poison logits with NaN to ensure zero NaN leak & exact -1 output
            row[0] = qnan;
            row[V - 1] = pinf;
            sp.temperature = 0.8f;
            sp.top_k = 32;
        }
        h_params[r] = sp;
    }
    h_pen_offsets[n_emit] = static_cast<int32_t>(h_pen_entries.size());

    // Allocate device buffers + mapped host output buffer
    float *d_logits = nullptr, *d_blk_val = nullptr;
    int32_t *d_blk_idx = nullptr, *d_pos = nullptr, *d_slot = nullptr, *d_out_tok = nullptr;
    db::SampleParamsDevice* d_params = nullptr;
    db::SparsePenaltyEntry* d_pen_entries = nullptr;
    int32_t *d_pen_offsets = nullptr, *d_use_pen = nullptr;
    int32_t *h_out_mapped = nullptr, *d_out_mapped = nullptr;

    const size_t scratch_elems = static_cast<size_t>(n_emit) * db::kTopkStage1Blocks * db::kMaxTopK;
    CHECK_CUDA(cudaMalloc(&d_logits,      logits_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_blk_val,     scratch_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_blk_idx,     scratch_elems * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_params,      n_emit * sizeof(db::SampleParamsDevice)));
    CHECK_CUDA(cudaMalloc(&d_pos,         n_emit * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_slot,        n_emit * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_tok,     n_emit * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pen_entries, (std::max)(size_t{1}, h_pen_entries.size()) * sizeof(db::SparsePenaltyEntry)));
    CHECK_CUDA(cudaMalloc(&d_pen_offsets, (n_emit + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_use_pen,     n_emit * sizeof(int32_t)));
    CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_out_mapped), n_emit * sizeof(int32_t), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_out_mapped), h_out_mapped, 0));

    CHECK_CUDA(cudaMemcpy(d_logits,      h_logits.data(),      logits_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_params,      h_params.data(),      n_emit * sizeof(db::SampleParamsDevice), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pos,         h_pos.data(),         n_emit * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_slot,        h_slot.data(),        n_emit * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (!h_pen_entries.empty()) {
        CHECK_CUDA(cudaMemcpy(d_pen_entries, h_pen_entries.data(),
                              h_pen_entries.size() * sizeof(db::SparsePenaltyEntry), cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaMemcpy(d_pen_offsets, h_pen_offsets.data(), (n_emit + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_use_pen,     h_use_pen.data(),     n_emit * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Sentinel init outputs
    std::fill_n(h_out_mapped, n_emit, -777);
    CHECK_CUDA(cudaMemset(d_out_tok, 0x55, n_emit * sizeof(int32_t)));

    db::DenseBatchSparsePenalties pen_view{};
    pen_view.entries     = d_pen_entries;
    pen_view.row_offsets = d_pen_offsets;
    pen_view.use_pen     = d_use_pen;

    db::launch_dense_batch_sample_logits(
        d_logits, d_blk_val, d_blk_idx, d_params, d_pos, d_slot,
        pen_view, d_out_tok, d_out_mapped, n_emit, V);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> h_got(n_emit);
    CHECK_CUDA(cudaMemcpy(h_got.data(), d_out_tok, n_emit * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int r = 0; r < n_emit; ++r) {
        const int32_t expected = cpu_ref_sample_row(
            &h_logits[static_cast<size_t>(r) * V], V, h_params[r], h_pos[r], h_slot[r],
            h_pen_entries.data(), h_pen_offsets[r], h_pen_offsets[r + 1], h_use_pen[r]);
        CHECK(h_got[r] == expected,
              "Sampler %s row=%d (slot=%d temp=%.2f top_k=%d use_pen=%d): got=%d expected=%d",
              tag, r, h_slot[r], h_params[r].temperature, h_params[r].top_k, h_use_pen[r], h_got[r], expected);
        CHECK(h_out_mapped[r] == expected,
              "Sampler %s mapped host output mismatch row=%d: mapped=%d expected=%d",
              tag, r, h_out_mapped[r], expected);
    }

    // Also test null penalties struct + null out_tok_mapped fast path
    db::DenseBatchSparsePenalties null_pen{};
    db::launch_dense_batch_sample_logits(
        d_logits, d_blk_val, d_blk_idx, d_params, d_pos, d_slot,
        null_pen, d_out_tok, nullptr, n_emit, V);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_got.data(), d_out_tok, n_emit * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int r = 0; r < n_emit; ++r) {
        const int32_t expected = cpu_ref_sample_row(
            &h_logits[static_cast<size_t>(r) * V], V, h_params[r], h_pos[r], h_slot[r],
            nullptr, 0, 0, 0);
        CHECK(h_got[r] == expected,
              "Sampler %s (null pen) row=%d: got=%d expected=%d", tag, r, h_got[r], expected);
    }

    CHECK_CUDA(cudaFree(d_logits));
    CHECK_CUDA(cudaFree(d_blk_val));
    CHECK_CUDA(cudaFree(d_blk_idx));
    CHECK_CUDA(cudaFree(d_params));
    CHECK_CUDA(cudaFree(d_pos));
    CHECK_CUDA(cudaFree(d_slot));
    CHECK_CUDA(cudaFree(d_out_tok));
    CHECK_CUDA(cudaFree(d_pen_entries));
    CHECK_CUDA(cudaFree(d_pen_offsets));
    CHECK_CUDA(cudaFree(d_use_pen));
    CHECK_CUDA(cudaFreeHost(h_out_mapped));

    std::printf("  [PASS] %s (V=%d): 64/64 rows exact (greedy ties, NaN/Inf, Philox4x32-10, sparse CSR, dummy->-1, mapped)\n",
                tag, V);
}

static void run_suite4_edge_cases() {
    // Helper: pick deterministic seed with clean CDF margin (> 1e-3) around min_p/top_p/draw boundaries
    auto tune_seed_margin = [](
        const float* row, int V, db::SampleParamsDevice& sp, int32_t pos_id,
        const std::vector<db::SparsePenaltyEntry>& entries, int32_t pen_beg, int32_t pen_end, int32_t use_pen
    ) {
        if (sp.temperature <= 0.0f || sp.top_k <= 1) return;
        const int K = (std::max)(1, (std::min)(sp.top_k, db::kMaxTopK));
        const bool pen_active = (use_pen != 0) && (pen_end > pen_beg) &&
                                (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f ||
                                 (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f));
        const bool has_rep_t = (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f);
        struct Cand { float v; int32_t id; };
        auto better = [](const Cand& a, const Cand& b) noexcept -> bool {
            return (a.v > b.v) || (a.v == b.v && a.id < b.id);
        };
        std::vector<Cand> top;
        top.reserve(static_cast<size_t>(K + 1));
        for (int32_t i = 0; i < V; ++i) {
            float v = row[i];
            if (!std::isfinite(v)) v = -1e30f;
            else {
                if (pen_active) {
                    int32_t c = 0;
                    for (int32_t p = pen_beg; p < pen_end; ++p) {
                        if (entries[p].token_id == i) c += entries[p].count;
                    }
                    if (c > 0) {
                        if (has_rep_t) {
                            v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                        }
                        v -= sp.presence_penalty + sp.frequency_penalty * static_cast<float>(c);
                    }
                }
                if (v < -1e30f) v = -1e30f;
            }
            v += 0.0f;
            Cand cand{v, i};
            if (static_cast<int>(top.size()) < K) {
                top.push_back(cand);
                std::push_heap(top.begin(), top.end(), better);
            } else if (better(cand, top.front())) {
                std::pop_heap(top.begin(), top.end(), better);
                top.back() = cand;
                std::push_heap(top.begin(), top.end(), better);
            }
        }
        std::sort(top.begin(), top.end(), better);
        const int avail = static_cast<int>(top.size());
        const float inv_t = 1.0f / (std::max)(sp.temperature, 1e-5f);
        const float m0 = top[0].v * inv_t;
        std::vector<float> pr(avail);
        float sum_p = 0.0f;
        for (int k = 0; k < avail; ++k) { pr[k] = std::exp(top[k].v * inv_t - m0); sum_p += pr[k]; }
        int ek = avail;
        if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
            const float th = sp.min_p * pr[0];
            int mk = 1;
            for (int k = 1; k < ek; ++k) { if (pr[k] >= th) mk = k + 1; else break; }
            ek = mk;
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            float cum = 0.0f;
            int pk = 1;
            for (int k = 0; k < ek; ++k) { cum += pr[k] / sum_p; pk = k + 1; if (cum >= sp.top_p) break; }
            ek = pk;
        }
        float norm_p = 0.0f;
        for (int k = 0; k < ek; ++k) norm_p += pr[k];
        for (int tries = 0; tries < 64; ++tries) {
            const float u = philox4x32_10_u01_ref(sp.seed, static_cast<uint32_t>(pos_id), 0xA511E9B3u);
            const float tgt = u * norm_p;
            float run = 0.0f;
            bool clean = true;
            for (int k = 0; k < ek; ++k) {
                run += pr[k];
                if (std::fabs(run - tgt) < 1e-3f * norm_p) clean = false;
            }
            if (clean) break;
            sp.seed += 1ULL;
        }
    };

    auto run_case = [&](int V, bool large_v_mode, const char* label) {
        constexpr int n_emit = 8;
        const size_t logits_elems = static_cast<size_t>(n_emit) * static_cast<size_t>(V);
        std::vector<float> h_logits(logits_elems, -4.0f);
        std::vector<db::SampleParamsDevice> h_params(n_emit);
        std::vector<int32_t> h_pos(n_emit), h_slot(n_emit), h_use_pen(n_emit, 0);
        std::vector<db::SparsePenaltyEntry> h_pen_entries;
        std::vector<int32_t> h_pen_offsets(n_emit + 1, 0);

        uint32_t rng = 0xE4CE0001u ^ static_cast<uint32_t>(V);
        auto next_u32 = [&]() noexcept -> uint32_t {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
        };

        for (int r = 0; r < n_emit; ++r) {
            h_pen_offsets[r] = static_cast<int32_t>(h_pen_entries.size());
            float* row = &h_logits[static_cast<size_t>(r) * V];
            h_pos[r]   = 100 + r * 53;
            h_slot[r]  = (r < 7) ? r : -1;

            db::SampleParamsDevice sp{};
            sp.top_k             = 20;
            sp.temperature       = 0.0f;
            sp.top_p             = 0.95f;
            sp.min_p             = 0.0f;
            sp.seed              = 0xF00DCAFE12340000ULL + static_cast<uint64_t>(r) * 997ULL;
            sp.presence_penalty  = 0.0f;
            sp.frequency_penalty = 0.0f;

            if (!large_v_mode) {
                // Edge cases at V = 202048: tot1 > 256 (Pass 2 & Pass 3 radix + exact ties) and pen_overflow > 256!
                if (r == 0 || r == 1) {
                    // ALL logits in [4.0f, 4.99f) -> identical top-11-bit radix bin (0x604) -> tot1 == chunk (~3160) > 256!
                    for (int i = 0; i < V; ++i) {
                        row[i] = 4.0f + 0.90f * (static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f);
                    }
                    for (int k = 0; k < 32; ++k) {
                        const int tid = (k * 4099 + r * 97 + 13) % V;
                        row[tid] = 4.995f - static_cast<float>(k) * 0.002f;
                    }
                    sp.temperature = (r == 0) ? 0.0f : 0.70f;
                    sp.top_k       = (r == 0) ? 20   : 32;
                    sp.top_p       = 0.90f;
                    sp.min_p       = (r == 0) ? 0.0f : 0.05f;
                } else if (r == 2) {
                    // ALL logits in [4.0f, 4.0009f) -> identical top-22-bit prefix -> triggers Pass 3 radix (tot2 > 256)!
                    for (int i = 0; i < V; ++i) {
                        row[i] = 4.0f + 0.0004f * (static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f);
                    }
                    for (int k = 0; k < 24; ++k) {
                        const int tid = (k * 3571 + 41) % V;
                        row[tid] = 4.00085f - static_cast<float>(k) * 0.000015f;
                    }
                    sp.temperature = 0.50f;
                    sp.top_k       = 24;
                    sp.top_p       = 0.95f;
                } else if (r == 3) {
                    // Exact massive tie at 4.0f across entire vocab + 10 higher tokens -> exercises emit_eq_slice!
                    std::fill_n(row, V, 4.0f);
                    for (int k = 0; k < 10; ++k) {
                        row[(k * 5003 + 77) % V] = 4.0005f + static_cast<float>(10 - k) * 0.00002f;
                    }
                    sp.temperature = 0.80f;
                    sp.top_k       = 32;
                    sp.top_p       = 0.95f;
                } else if (r == 4) {
                    // Sparse CSR penalty overflow (> 256 entries: 320 unique sorted entries!), greedy!
                    // Plant winning token at CSR entry index 300 (strictly > 256!) so overflow path MUST fire!
                    for (int i = 0; i < V; ++i) {
                        row[i] = -5.0f + 3.0f * (static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f);
                    }
                    const int t_pen_lo = 42;
                    const int t_runner = 99123;
                    const int t_pen_hi = 180011;
                    row[t_pen_hi] = 7.0f;
                    row[t_pen_lo] = 6.8f;
                    row[t_runner] = 5.5f;
                    sp.temperature       = 0.0f;
                    sp.presence_penalty  = 1.0f;
                    sp.frequency_penalty = 0.5f;
                    h_use_pen[r]         = 1;
                    h_pen_entries.push_back(db::SparsePenaltyEntry{t_pen_lo, 2}); // idx 0
                    for (int j = 1; j < 300; ++j) {
                        h_pen_entries.push_back(db::SparsePenaltyEntry{500 + j, 2}); // idx 1..299 (501..799)
                    }
                    h_pen_entries.push_back(db::SparsePenaltyEntry{t_pen_hi, 4}); // idx 300 (> 256!): pen=3.0 -> 4.0 < 5.5!
                    for (int j = 301; j < 320; ++j) {
                        h_pen_entries.push_back(db::SparsePenaltyEntry{181000 + j, 1}); // idx 301..319
                    }
                } else if (r == 5) {
                    // Sparse CSR penalty overflow (384 unique sorted entries > 256!), sampled T=0.75, top_k=20!
                    for (int i = 0; i < V; ++i) {
                        row[i] = -5.0f + 3.0f * (static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f);
                    }
                    for (int k = 0; k < 32; ++k) {
                        row[100000 + k * 500] = 6.0f - static_cast<float>(k) * 0.12f;
                    }
                    sp.temperature       = 0.75f;
                    sp.top_k             = 20;
                    sp.top_p             = 0.95f;
                    sp.presence_penalty  = 0.50f;
                    sp.frequency_penalty = 0.30f;
                    h_use_pen[r]         = 1;
                    for (int j = 0; j < 270; ++j) {
                        h_pen_entries.push_back(db::SparsePenaltyEntry{1000 + j, 1 + (j % 4)}); // idx 0..269
                    }
                    for (int k = 0; k < 8; ++k) {
                        h_pen_entries.push_back(db::SparsePenaltyEntry{100000 + k * 500, 1 + (k % 5)}); // idx 270..277 (> 256!)
                    }
                    for (int j = 278; j < 384; ++j) {
                        h_pen_entries.push_back(db::SparsePenaltyEntry{150000 + j, 2}); // idx 278..383
                    }
                } else if (r == 6) {
                    // Sparse CSR overflow (300 unique sorted entries > 256) with use_pen == 0 -> MUST ignore all 300!
                    row[12345] = 7.0f;
                    row[54321] = 6.0f;
                    sp.presence_penalty  = 3.0f;
                    sp.frequency_penalty = 2.0f;
                    h_use_pen[r]         = 0;
                    for (int j = 0; j < 280; ++j) {
                        h_pen_entries.push_back(db::SparsePenaltyEntry{2000 + j, 5});
                    }
                    h_pen_entries.push_back(db::SparsePenaltyEntry{12345, 5}); // idx 280 (> 256!)
                    for (int j = 281; j < 300; ++j) {
                        h_pen_entries.push_back(db::SparsePenaltyEntry{20000 + j, 5});
                    }
                }
            } else {
                // V = 270,000 > 262,144 fallback path!
                for (int i = 0; i < V; ++i) {
                    row[i] = -6.0f + 4.0f * (static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f);
                }
                if (r == 0) {
                    // Greedy distant tie across V > 262,144 -> 513 must win
                    row[513]    = 8.0f;
                    row[135000] = 8.0f;
                    row[269990] = 8.0f;
                } else if (r == 1) {
                    // Greedy peak strictly > 262,144 (last token!)
                    row[V - 1] = 9.25f;
                } else if (r == 2) {
                    // Greedy with sparse penalty flipping peak > 262,144
                    row[268500] = 7.0f;
                    row[265000] = 6.0f;
                    sp.presence_penalty  = 1.5f;
                    sp.frequency_penalty = 0.5f;
                    h_use_pen[r]         = 1;
                    h_pen_entries.push_back(db::SparsePenaltyEntry{268500, 2});
                } else if (r == 3 || r == 4) {
                    for (int k = 0; k < 64; ++k) {
                        const int tid = static_cast<int>((static_cast<size_t>(k) * 4211ULL + static_cast<size_t>(r) * 197ULL) % static_cast<size_t>(V));
                        row[tid] = 6.0f - static_cast<float>(k) * 0.10f;
                    }
                    sp.temperature = (r == 3) ? 0.70f : 1.10f;
                    sp.top_k       = (r == 3) ? 20    : 64;
                    sp.top_p       = (r == 3) ? 0.95f : 0.85f;
                    sp.min_p       = (r == 3) ? 0.0f  : 0.05f;
                    if (r == 4) {
                        h_use_pen[r]         = 1;
                        sp.presence_penalty  = 0.45f;
                        sp.frequency_penalty = 0.20f;
                        for (int j = 0; j < 8; ++j) {
                            const int tid = static_cast<int>((static_cast<size_t>(j) * 4211ULL + static_cast<size_t>(r) * 197ULL) % static_cast<size_t>(V));
                            h_pen_entries.push_back(db::SparsePenaltyEntry{tid, 1 + (j % 4)});
                        }
                    }
                } else if (r == 5) {
                    // V > 262,144 + pen_overflow (300 unique sorted entries > 256) combined!
                    for (int k = 0; k < 24; ++k) {
                        row[262000 + k * 250] = 6.0f - static_cast<float>(k) * 0.12f;
                    }
                    sp.temperature       = 0.60f;
                    sp.top_k             = 16;
                    sp.top_p             = 0.95f;
                    sp.presence_penalty  = 0.60f;
                    sp.frequency_penalty = 0.25f;
                    h_use_pen[r]         = 1;
                    for (int j = 0; j < 270; ++j) {
                        h_pen_entries.push_back(db::SparsePenaltyEntry{100 + j, 2}); // idx 0..269
                    }
                    for (int k = 0; k < 6; ++k) {
                        h_pen_entries.push_back(db::SparsePenaltyEntry{262000 + k * 250, 2}); // idx 270..275 (> 256!)
                    }
                    for (int j = 276; j < 300; ++j) {
                        h_pen_entries.push_back(db::SparsePenaltyEntry{268000 + j, 2}); // idx 276..299
                    }
                } else if (r == 6) {
                    // V > 262,144 tight cluster
                    for (int i = 0; i < V; ++i) {
                        row[i] = 4.0f + 0.50f * (static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f);
                    }
                    for (int k = 0; k < 20; ++k) {
                        row[263000 + k * 300] = 4.95f - static_cast<float>(k) * 0.005f;
                    }
                    sp.temperature = 0.80f;
                    sp.top_k       = 20;
                    sp.top_p       = 0.95f;
                }
            }

            if (h_slot[r] >= 0) {
                tune_seed_margin(row, V, sp, h_pos[r], h_pen_entries,
                                 h_pen_offsets[r], static_cast<int32_t>(h_pen_entries.size()), h_use_pen[r]);
            }
            h_params[r] = sp;
        }
        h_pen_offsets[n_emit] = static_cast<int32_t>(h_pen_entries.size());

        float *d_logits = nullptr, *d_blk_val = nullptr;
        int32_t *d_blk_idx = nullptr, *d_pos = nullptr, *d_slot = nullptr, *d_out_tok = nullptr;
        db::SampleParamsDevice* d_params = nullptr;
        db::SparsePenaltyEntry* d_pen_entries = nullptr;
        int32_t *d_pen_offsets = nullptr, *d_use_pen = nullptr;

        const size_t scratch_elems = static_cast<size_t>(n_emit) * db::kTopkStage1Blocks * db::kMaxTopK;
        CHECK_CUDA(cudaMalloc(&d_logits,      logits_elems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_blk_val,     scratch_elems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_blk_idx,     scratch_elems * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_params,      n_emit * sizeof(db::SampleParamsDevice)));
        CHECK_CUDA(cudaMalloc(&d_pos,         n_emit * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_slot,        n_emit * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_out_tok,     n_emit * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pen_entries, (std::max)(size_t{1}, h_pen_entries.size()) * sizeof(db::SparsePenaltyEntry)));
        CHECK_CUDA(cudaMalloc(&d_pen_offsets, (n_emit + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_use_pen,     n_emit * sizeof(int32_t)));

        CHECK_CUDA(cudaMemcpy(d_logits,      h_logits.data(),      logits_elems * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_params,      h_params.data(),      n_emit * sizeof(db::SampleParamsDevice), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos,         h_pos.data(),         n_emit * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_slot,        h_slot.data(),        n_emit * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (!h_pen_entries.empty()) {
            CHECK_CUDA(cudaMemcpy(d_pen_entries, h_pen_entries.data(),
                                  h_pen_entries.size() * sizeof(db::SparsePenaltyEntry), cudaMemcpyHostToDevice));
        }
        CHECK_CUDA(cudaMemcpy(d_pen_offsets, h_pen_offsets.data(), (n_emit + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_use_pen,     h_use_pen.data(),     n_emit * sizeof(int32_t), cudaMemcpyHostToDevice));

        db::DenseBatchSparsePenalties pen_view{d_pen_entries, d_pen_offsets, d_use_pen};
        db::launch_dense_batch_sample_logits(
            d_logits, d_blk_val, d_blk_idx, d_params, d_pos, d_slot,
            pen_view, d_out_tok, nullptr, n_emit, V);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t> h_got(n_emit);
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_out_tok, n_emit * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int r = 0; r < n_emit; ++r) {
            const int32_t expected = cpu_ref_sample_row(
                &h_logits[static_cast<size_t>(r) * V], V, h_params[r], h_pos[r], h_slot[r],
                h_pen_entries.data(), h_pen_offsets[r], h_pen_offsets[r + 1], h_use_pen[r]);
            CHECK(h_got[r] == expected,
                  "Sampler edge case %s row=%d (V=%d temp=%.2f top_k=%d pen_len=%d): got=%d expected=%d",
                  label, r, V, h_params[r].temperature, h_params[r].top_k,
                  h_pen_offsets[r + 1] - h_pen_offsets[r], h_got[r], expected);
        }

        CHECK_CUDA(cudaFree(d_logits));
        CHECK_CUDA(cudaFree(d_blk_val));
        CHECK_CUDA(cudaFree(d_blk_idx));
        CHECK_CUDA(cudaFree(d_params));
        CHECK_CUDA(cudaFree(d_pos));
        CHECK_CUDA(cudaFree(d_slot));
        CHECK_CUDA(cudaFree(d_out_tok));
        CHECK_CUDA(cudaFree(d_pen_entries));
        CHECK_CUDA(cudaFree(d_pen_offsets));
        CHECK_CUDA(cudaFree(d_use_pen));
        std::printf("  [PASS] %s (V=%d): 8/8 edge-case rows exact\n", label, V);
    };

    run_case(202048, /*large_v_mode=*/false, "Radix tot1>256 (Pass2/Pass3/ties) + CSR pen_overflow>256");
    run_case(270000, /*large_v_mode=*/true,  "Large-vocab V>262,144 fallback + CSR overflow");
}

static void run_suite4_sampler_parity() {
    std::printf("\n[Suite 4] Batched Sampler Parity (Greedy + Philox4x32-10 + Sparse CSR Penalties)...\n");
    run_suite4_sampler_for_vocab(202048, "Muse-30B full vocab");
    run_suite4_sampler_for_vocab(10003,  "Odd non-vec4 vocab");
    run_suite4_edge_cases();
}

// ============================================================================
// Suite 5: Solo -> Paged Global KV D2D Migration (`launch_dense_copy_solo_global_to_paged`)
// ============================================================================
static void run_suite5_solo_to_paged_migration() {
    std::printf("\n[Suite 5] Solo -> Paged Global KV D2D Migration (13L multi-page, 0 byte diffs, 0 leaks)...\n");

    constexpr int kNumPages = 8; // 4096 tokens across 8 non-contiguous physical pages
    const db::DenseKvMode modes[4] = {
        db::DENSE_KV_K8V8, db::DENSE_KV_K4V4, db::DENSE_KV_BF16, db::DENSE_KV_NVFP4
    };

    unsigned long long* d_err = nullptr;
    CHECK_CUDA(cudaMalloc(&d_err, sizeof(unsigned long long)));

    for (db::DenseKvMode mode : modes) {
        const auto [sub0_b, sub1_b] = global_page_sub_bytes(mode, kHkv);
        optc::PagedKvPoolConfig pcfg;
        pcfg.max_slots          = 4;
        pcfg.max_pages_per_slot = 16;
        pcfg.total_pages        = 24;
        pcfg.page_tokens        = kPageTokens;
        pcfg.num_layers         = kGlobalLayers;
        pcfg.num_sub_tensors    = 2;
        pcfg.sub_tensor_bytes   = {sub0_b, sub1_b, 0ULL, 0ULL};
        pcfg.device             = 0;

        optc::VmmPagedBlockPool pool;
        CHECK(pool.init(pcfg), "Suite 5 pool init failed (%s)", kv_mode_name(mode));

        // Interleave allocations between Slot 0 and Slot 1 so Slot 0 gets non-contiguous physical pages!
        for (int p = 0; p < kNumPages; ++p) {
            std::vector<int32_t> g0, g1;
            CHECK(pool.alloc_pages_for_slot(0, 1, g0), "alloc slot 0 failed");
            CHECK(pool.alloc_pages_for_slot(1, 1, g1), "alloc slot 1 failed");
        }
        CHECK(pool.sync_all_block_tables_to_device(), "sync_all_block_tables_to_device failed");
        const db::DenseBatchGlobalKvDesc kv_desc = to_batch_kv_desc(pool.device_view());
        const auto s0_pages = pool.slot_block_table_copy(0);
        const auto s1_pages = pool.slot_block_table_copy(1);
        CHECK(static_cast<int>(s0_pages.size()) == kNumPages, "slot 0 page count mismatch");

        // Poison Slot 0 destination pages with 0xCC and Slot 1 neighbor pages with 0x55
        for (int p = 0; p < kNumPages; ++p) {
            for (int l = 0; l < kGlobalLayers; ++l) {
                CHECK_CUDA(cudaMemset(pool.host_page_sub_ptr(s0_pages[p], l, 0), 0xCC, sub0_b));
                CHECK_CUDA(cudaMemset(pool.host_page_sub_ptr(s0_pages[p], l, 1), 0xCC, sub1_b));
                CHECK_CUDA(cudaMemset(pool.host_page_sub_ptr(s1_pages[p], l, 0), 0x55, sub0_b));
                CHECK_CUDA(cudaMemset(pool.host_page_sub_ptr(s1_pages[p], l, 1), 0x55, sub1_b));
            }
        }

        // Allocate 13L solo buffers & fill with unique deterministic byte patterns
        std::vector<uint8_t*> h_solo_a(kGlobalLayers, nullptr), h_solo_b(kGlobalLayers, nullptr);
        for (int l = 0; l < kGlobalLayers; ++l) {
            CHECK_CUDA(cudaMalloc(&h_solo_a[l], static_cast<size_t>(kNumPages) * sub0_b));
            CHECK_CUDA(cudaMalloc(&h_solo_b[l], static_cast<size_t>(kNumPages) * sub1_b));
            fill_pattern_bytes_kernel<<<256, 256>>>(
                h_solo_a[l], static_cast<size_t>(kNumPages) * sub0_b,
                0x5010A000ULL ^ (static_cast<uint64_t>(mode) << 32) ^ static_cast<uint64_t>(l * 131));
            fill_pattern_bytes_kernel<<<128, 256>>>(
                h_solo_b[l], static_cast<size_t>(kNumPages) * sub1_b,
                0x5010B000ULL ^ (static_cast<uint64_t>(mode) << 32) ^ static_cast<uint64_t>(l * 257));
        }

        const uint8_t** d_solo_a_ptrs = nullptr;
        const uint8_t** d_solo_b_ptrs = nullptr;
        CHECK_CUDA(cudaMalloc(&d_solo_a_ptrs, kGlobalLayers * sizeof(const uint8_t*)));
        CHECK_CUDA(cudaMalloc(&d_solo_b_ptrs, kGlobalLayers * sizeof(const uint8_t*)));
        CHECK_CUDA(cudaMemcpy(d_solo_a_ptrs, h_solo_a.data(), kGlobalLayers * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_solo_b_ptrs, h_solo_b.data(), kGlobalLayers * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

        // Execute migration kernel
        db::launch_dense_copy_solo_global_to_paged(
            d_solo_a_ptrs, d_solo_b_ptrs, kv_desc, /*slot_id=*/0, kNumPages, sub0_b, sub1_b);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Byte-exact verification across all 13 layers x 8 pages x 2 sub-tensors + Slot 1 untouched!
        CHECK_CUDA(cudaMemset(d_err, 0, sizeof(unsigned long long)));
        for (int l = 0; l < kGlobalLayers; ++l) {
            for (int p = 0; p < kNumPages; ++p) {
                compare_bytes_kernel<<<128, 256>>>(
                    h_solo_a[l] + static_cast<size_t>(p) * sub0_b,
                    pool.host_page_sub_ptr(s0_pages[p], l, 0), sub0_b, d_err);
                compare_bytes_kernel<<<64, 256>>>(
                    h_solo_b[l] + static_cast<size_t>(p) * sub1_b,
                    pool.host_page_sub_ptr(s0_pages[p], l, 1), sub1_b, d_err);
                check_byte_value_kernel<<<128, 256>>>(
                    pool.host_page_sub_ptr(s1_pages[p], l, 0), sub0_b, 0x55, d_err);
                check_byte_value_kernel<<<64, 256>>>(
                    pool.host_page_sub_ptr(s1_pages[p], l, 1), sub1_b, 0x55, d_err);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        unsigned long long h_err = 9999;
        CHECK_CUDA(cudaMemcpy(&h_err, d_err, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CHECK(h_err == 0ULL, "Suite 5 %s migration byte mismatch: %llu diffs!", kv_mode_name(mode), h_err);

        // Cleanup & 0-leak verification
        CHECK_CUDA(cudaFree(d_solo_a_ptrs));
        CHECK_CUDA(cudaFree(d_solo_b_ptrs));
        for (int l = 0; l < kGlobalLayers; ++l) {
            CHECK_CUDA(cudaFree(h_solo_a[l]));
            CHECK_CUDA(cudaFree(h_solo_b[l]));
        }
        pool.release_slot_pages(0, 0, /*keep_cow_prefix=*/true);
        pool.release_slot_pages(1, 0, /*keep_cow_prefix=*/false);
        pool.evict_all_prefix_cache();
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK(pool.trim_unused_vmm_tail(), "Suite 5 pool trim failed");
        const auto pst = pool.stats();
        CHECK(pst.free_pages == pst.total_pages && pst.active_pages == 0 && pst.committed_bytes == 0ULL,
              "Suite 5 %s leaked pages: free=%d total=%d active=%d",
              kv_mode_name(mode), pst.free_pages, pst.total_pages, pst.active_pages);

        std::printf("  [PASS] %-5s 13L x %d pages D2D migration: 0 byte diffs, Slot 1 untouched, 0 leaked pages\n",
                    kv_mode_name(mode), kNumPages);
    }

    // Functional end-to-end post-migration attention parity (K8V8 & K4V4, 2 pages = 1024 tokens -> decode at pos=1024)
    {
        const db::DenseKvMode func_modes[2] = {db::DENSE_KV_K8V8, db::DENSE_KV_K4V4};
        constexpr int kFuncPages = 2;
        constexpr int kHistLen   = 1024;
        const size_t m3_bytes = 34ULL * 1024ULL * 1024ULL;
        void* d_m3 = nullptr;
        __nv_bfloat16 *d_qkvg = nullptr, *d_q = nullptr, *d_out_bat = nullptr, *d_out_sol = nullptr;
        float *d_spm = nullptr, *d_spl = nullptr, *d_spo = nullptr;
        int32_t *d_sl = nullptr, *d_ps = nullptr, *d_pt = nullptr;
        CHECK_CUDA(cudaMalloc(&d_m3,      m3_bytes));
        CHECK_CUDA(cudaMalloc(&d_qkvg,    512ULL * kRowStrideGated * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_q,       512ULL * kCq * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out_bat, kCq * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out_sol, kCq * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_spm,     static_cast<size_t>(kHq) * solo::kDenseAttnGlobalSplits * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_spl,     static_cast<size_t>(kHq) * solo::kDenseAttnGlobalSplits * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_spo,     static_cast<size_t>(kHq) * solo::kDenseAttnGlobalSplits * kHeadDim * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sl,      512 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ps,      512 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pt,      (kFuncPages + 1) * sizeof(int32_t)));

        const int32_t h_pt[kFuncPages + 1] = {0, 1, 2};
        CHECK_CUDA(cudaMemcpy(d_pt, h_pt, (kFuncPages + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (db::DenseKvMode mode : func_modes) {
            const auto [sub0_b, sub1_b] = global_page_sub_bytes(mode, kHkv);
            optc::PagedKvPoolConfig pcfg;
            pcfg.max_slots          = 2;
            pcfg.max_pages_per_slot = 8;
            pcfg.total_pages        = 8;
            pcfg.page_tokens        = kPageTokens;
            pcfg.num_layers         = kGlobalLayers;
            pcfg.num_sub_tensors    = 2;
            pcfg.sub_tensor_bytes   = {sub0_b, sub1_b, 0ULL, 0ULL};
            pcfg.device             = 0;
            optc::VmmPagedBlockPool pool;
            CHECK(pool.init(pcfg), "Suite 5 func pool init failed");
            std::vector<int32_t> s0p;
            CHECK(pool.alloc_pages_for_slot(0, kFuncPages + 1, s0p), "Suite 5 func alloc failed");
            CHECK(pool.sync_slot_block_table_to_device(0), "Suite 5 func sync failed");
            const db::DenseBatchGlobalKvDesc kv_desc = to_batch_kv_desc(pool.device_view());

            std::vector<uint8_t*> h_sa(kGlobalLayers, nullptr), h_sb(kGlobalLayers, nullptr);
            for (int l = 0; l < kGlobalLayers; ++l) {
                CHECK_CUDA(cudaMalloc(&h_sa[l], static_cast<size_t>(kFuncPages + 1) * sub0_b));
                CHECK_CUDA(cudaMalloc(&h_sb[l], static_cast<size_t>(kFuncPages + 1) * sub1_b));
                CHECK_CUDA(cudaMemset(h_sa[l], 0, static_cast<size_t>(kFuncPages + 1) * sub0_b));
                CHECK_CUDA(cudaMemset(h_sb[l], 0, static_cast<size_t>(kFuncPages + 1) * sub1_b));
            }
            constexpr int kLayer = 6;
            const int prep_h_blks = (kHq + kHkv + 3) / 4;
            for (int off = 0; off < kHistLen; off += 512) {
                std::vector<int32_t> hs(512, 0), hp(512);
                for (int j = 0; j < 512; ++j) hp[j] = off + j;
                CHECK_CUDA(cudaMemcpy(d_sl, hs.data(), 512 * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_ps, hp.data(), 512 * sizeof(int32_t), cudaMemcpyHostToDevice));
                fill_qkvg_rows_kernel<<<dim3(512, (kRowStrideGated + 127) / 128), 128>>>(
                    d_qkvg, d_sl, d_ps, 512, kHq, kHkv, kRowStrideGated, 0x55F0u + static_cast<uint32_t>(mode));
                if (mode == db::DENSE_KV_K8V8) {
                    solo::dense_attn_prep_global_nope_kernel<solo::DENSE_KV_K8V8><<<dim3(512, prep_h_blks), 128>>>(
                        d_qkvg, d_q, nullptr, nullptr,
                        reinterpret_cast<uint32_t*>(h_sa[kLayer]), reinterpret_cast<float*>(h_sb[kLayer]),
                        d_pt, d_ps, nullptr, nullptr, 512, kHq, kHkv, kRowStrideGated, kEps);
                } else {
                    solo::dense_attn_prep_global_nope_kernel<solo::DENSE_KV_K4V4><<<dim3(512, prep_h_blks), 128>>>(
                        d_qkvg, d_q, nullptr, nullptr,
                        reinterpret_cast<uint32_t*>(h_sa[kLayer]), reinterpret_cast<float*>(h_sb[kLayer]),
                        d_pt, d_ps, nullptr, nullptr, 512, kHq, kHkv, kRowStrideGated, kEps);
                }
            }

            const uint8_t **d_sa_ptrs = nullptr, **d_sb_ptrs = nullptr;
            CHECK_CUDA(cudaMalloc(&d_sa_ptrs, kGlobalLayers * sizeof(const uint8_t*)));
            CHECK_CUDA(cudaMalloc(&d_sb_ptrs, kGlobalLayers * sizeof(const uint8_t*)));
            CHECK_CUDA(cudaMemcpy(d_sa_ptrs, h_sa.data(), kGlobalLayers * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sb_ptrs, h_sb.data(), kGlobalLayers * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
            db::launch_dense_copy_solo_global_to_paged(d_sa_ptrs, d_sb_ptrs, kv_desc, 0, kFuncPages, sub0_b, sub1_b);

            const int32_t dec_s = 0, dec_p = kHistLen;
            CHECK_CUDA(cudaMemcpy(d_sl, &dec_s, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ps, &dec_p, sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_qkvg_rows_kernel<<<dim3(1, (kRowStrideGated + 127) / 128), 128>>>(
                d_qkvg, d_sl, d_ps, 1, kHq, kHkv, kRowStrideGated, 0x55F9u + static_cast<uint32_t>(mode));

            db::launch_dense_batch_global_prep_scatter(d_qkvg, d_q, kv_desc, kLayer, d_sl, d_ps, 1, kHq, kHkv, mode, true, kEps);
            db::launch_dense_batch_global_decode(d_q, d_qkvg, kv_desc, kLayer, d_out_bat, d_m3, m3_bytes, d_sl, d_ps,
                                                 1, kHq, kHkv, mode, true, kQkScaleFactor, 16);
            solo::launch_dense_global_nope_attn(
                d_qkvg, d_q, nullptr, nullptr,
                reinterpret_cast<uint32_t*>(h_sa[kLayer]), reinterpret_cast<float*>(h_sb[kLayer]),
                d_out_sol, d_spm, d_spl, d_spo, d_pt, d_ps, 1, kHq, kHkv, to_solo_kv_mode(mode),
                true, kQkScaleFactor, kEps, nullptr, nullptr, nullptr, d_m3, m3_bytes, 170);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hb(kCq), hs(kCq);
            CHECK_CUDA(cudaMemcpy(hb.data(), d_out_bat, kCq * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs.data(), d_out_sol, kCq * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const DiffMetrics dm = compare_bf16(hb.data(), hs.data(), kCq);
            CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 1e-3f && dm.rel_l2 <= 5e-3,
                  "Suite 5 post-migration %s decode parity failed: max_abs=%.6f", kv_mode_name(mode), dm.max_abs);

            CHECK_CUDA(cudaFree(d_sa_ptrs));
            CHECK_CUDA(cudaFree(d_sb_ptrs));
            for (int l = 0; l < kGlobalLayers; ++l) {
                CHECK_CUDA(cudaFree(h_sa[l]));
                CHECK_CUDA(cudaFree(h_sb[l]));
            }
            pool.release_slot_pages(0, 0, false);
            pool.evict_all_prefix_cache();
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK(pool.trim_unused_vmm_tail(), "Suite 5 func trim failed");
            CHECK(pool.stats().free_pages == pool.stats().total_pages, "Suite 5 func leak");
            std::printf("  [PASS] %-5s post-migration decode parity (pos=1024, layer=%d) max_abs=%.6f <= 1e-3\n",
                        kv_mode_name(mode), kLayer, dm.max_abs);
        }

        CHECK_CUDA(cudaFree(d_m3));
        CHECK_CUDA(cudaFree(d_qkvg));
        CHECK_CUDA(cudaFree(d_q));
        CHECK_CUDA(cudaFree(d_out_bat));
        CHECK_CUDA(cudaFree(d_out_sol));
        CHECK_CUDA(cudaFree(d_spm));
        CHECK_CUDA(cudaFree(d_spl));
        CHECK_CUDA(cudaFree(d_spo));
        CHECK_CUDA(cudaFree(d_sl));
        CHECK_CUDA(cudaFree(d_ps));
        CHECK_CUDA(cudaFree(d_pt));
    }

    CHECK_CUDA(cudaFree(d_err));
}

// ============================================================================
// Suite 6: 64-Slot Interleaved Pool Stress & Mid-Prefill Cancel Leak Check
// ============================================================================
static void run_suite6_64slot_stress_and_cancel() {
    std::printf("\n[Suite 6] 64-Slot Interleaved Pool Stress & Mid-Prefill Cancel Leak Check...\n");

    constexpr int kSlots      = 64;
    constexpr int kSurvivors  = 32; // Even slots 0, 2, ..., 62 survive; odd slots 1, 3, ..., 63 cancelled mid-prefill!
    constexpr int kChunkCap   = 64; // Deterministic per-slot prefill chunk size (8 slots x 64 = 512 B_tok!)
    constexpr int kDecodeSteps = 4;

    const size_t swa_ring_bytes = optc::paged_kv_align_up(
        static_cast<size_t>(kHkv) * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16));
    const auto [sub0_b, sub1_b] = global_page_sub_bytes(db::DENSE_KV_K4V4, kHkv);

    std::vector<int32_t> prompt_lens(kSlots);
    for (int s = 0; s < kSlots; ++s) {
        // Mixed lengths across [16 .. 1024] (crossing 1 and 2 pages!)
        prompt_lens[s] = 16 + ((s * 37 + 19) % 1009);
    }
    prompt_lens[0]  = 16;
    prompt_lens[2]  = 512;
    prompt_lens[4]  = 513;
    prompt_lens[62] = 1024;
    // Ensure odd cancelled slots have >= 96 tokens so they are genuinely cancelled MID-prefill (after chunk 1)!
    for (int s = 1; s < kSlots; s += 2) {
        if (prompt_lens[s] < 96) prompt_lens[s] = 96 + (s * 13);
    }

    // Shared scratch buffers
    constexpr int kMaxRows = 512;
    const size_t m3_bytes = 34ULL * 1024ULL * 1024ULL;
    void* d_m3_scratch = nullptr;
    __nv_bfloat16 *d_qkvg = nullptr, *d_q = nullptr, *d_kchunk = nullptr, *d_vchunk = nullptr;
    __nv_bfloat16 *d_swa_out = nullptr, *d_glb_out = nullptr;
    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
    float2 *d_rope = nullptr;
    int32_t *d_row_slot = nullptr, *d_row_pos = nullptr;
    int32_t *d_seq_slots = nullptr, *d_seq_cu = nullptr, *d_seq_start = nullptr;

    CHECK_CUDA(cudaMalloc(&d_m3_scratch, m3_bytes));
    CHECK_CUDA(cudaMalloc(&d_qkvg,       static_cast<size_t>(kMaxRows) * kRowStrideGated * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q,          static_cast<size_t>(kMaxRows) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kchunk,     static_cast<size_t>(kMaxRows) * kCkv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vchunk,     static_cast<size_t>(kMaxRows) * kCkv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_swa_out,    static_cast<size_t>(kMaxRows) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_glb_out,    static_cast<size_t>(kMaxRows) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_pm,         64ULL * kHq * 8ULL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pl,         64ULL * kHq * 8ULL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_po,         64ULL * kHq * 8ULL * kHeadDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rope,       static_cast<size_t>(kMaxRows) * 64ULL * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&d_row_slot,   kMaxRows * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_row_pos,    kMaxRows * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_seq_slots,  64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_seq_cu,     65 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_seq_start,  64 * sizeof(int32_t)));

    // Helper that runs either:
    //   interleaved_with_cancel == false: uninterrupted reference on the 32 surviving even slots only
    //   interleaved_with_cancel == true : all 64 slots interleaved, cancelling all 32 odd slots mid-prefill
    //                                     + churning freed odd slots + full leak audit!
    auto run_scenario = [&](bool interleaved_with_cancel,
                            std::vector<__nv_bfloat16>& out_surv_swa,
                            std::vector<__nv_bfloat16>& out_surv_glb) {
        void* d_solo_slot0 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_solo_slot0, 2 * swa_ring_bytes));
        CHECK_CUDA(cudaMemset(d_solo_slot0, 0, 2 * swa_ring_bytes));

        optc::SlotStateSlabConfig scfg;
        scfg.max_slots        = kSlots;
        scfg.slot_bytes       = 2 * swa_ring_bytes;
        scfg.solo_slot0_alias = d_solo_slot0;
        scfg.device           = 0;
        optc::LazySlotStateSlab slab;
        CHECK(slab.init(scfg), "Suite 6 slab init failed");

        optc::PagedKvPoolConfig pcfg;
        pcfg.max_slots               = kSlots;
        pcfg.max_pages_per_slot      = 8;
        pcfg.total_pages             = 256;
        pcfg.page_tokens             = kPageTokens;
        pcfg.num_layers              = kGlobalLayers;
        pcfg.num_sub_tensors         = 2;
        pcfg.sub_tensor_bytes        = {sub0_b, sub1_b, 0ULL, 0ULL};
        pcfg.enable_cow_prefix_cache = true;
        pcfg.device                  = 0;
        optc::VmmPagedBlockPool pool;
        CHECK(pool.init(pcfg), "Suite 6 pool init failed");

        std::vector<bool>     active(kSlots, false);
        std::vector<int32_t>  cursor(kSlots, 0);
        std::vector<uint64_t> lease_ids(kSlots, 0ULL);

        auto admit_slot = [&](int s, int target_len) {
            void* p = nullptr;
            CHECK(slab.acquire_slot(s, p), "Suite 6 acquire_slot(%d) failed", s);
            const int need_pages = (target_len + kDecodeSteps + kPageTokens - 1) / kPageTokens;
            CHECK(pool.try_reserve_lease(s, need_pages, lease_ids[s]), "Suite 6 lease(%d) failed", s);
            active[s] = true;
            cursor[s] = 0;
        };

        auto ensure_pages_for = [&](int s, int end_pos) {
            const int need = (end_pos + kPageTokens - 1) / kPageTokens;
            const int have = static_cast<int>(pool.slot_block_table_copy(s).size());
            if (need > have) {
                std::vector<int32_t> got;
                CHECK(pool.alloc_pages_for_slot(s, need - have, got, lease_ids[s]),
                      "Suite 6 alloc_pages_for_slot(%d) failed", s);
            }
        };

        for (int s = 0; s < kSlots; ++s) {
            if (!interleaved_with_cancel && (s & 1) != 0) continue;
            admit_slot(s, prompt_lens[s]);
        }
        CHECK(slab.sync_slot_ptrs_to_device(), "Suite 6 sync_slot_ptrs failed");

        const db::DenseBatchGlobalKvDesc kv_desc = to_batch_kv_desc(pool.device_view());
        db::DenseBatchSwaSlabDesc sdesc{};
        sdesc.d_slot_ptrs    = slab.d_slot_ptrs();
        sdesc.swa_ring_bytes = swa_ring_bytes;
        sdesc.n_swa_layers   = 1;
        sdesc.ring_cap       = kSwaWindow;
        sdesc.swa_window     = kSwaWindow;
        sdesc.max_slots      = kSlots;

        bool churn_done = false;
        // Interleaved chunked prefill loop until all surviving slots finish their prompts
        while (true) {
            std::vector<int32_t> step_slots, step_starts, step_lens;
            int rows_used = 0;
            for (int s = 0; s < kSlots; ++s) {
                if (!active[s] || cursor[s] >= prompt_lens[s]) continue;
                const int rem = prompt_lens[s] - cursor[s];
                const int len = (std::min)(kChunkCap, rem);
                if (rows_used + len > kMaxRows) break;
                ensure_pages_for(s, cursor[s] + len);
                step_slots.push_back(s);
                step_starts.push_back(cursor[s]);
                step_lens.push_back(len);
                rows_used += len;
            }
            if (step_slots.empty()) break;

            CHECK(pool.sync_all_block_tables_to_device(), "Suite 6 sync bt failed");

            const int n_seqs = static_cast<int>(step_slots.size());
            std::vector<int32_t> h_cu(n_seqs + 1, 0), h_rslot, h_rpos;
            for (int i = 0; i < n_seqs; ++i) {
                h_cu[i + 1] = h_cu[i] + step_lens[i];
                for (int j = 0; j < step_lens[i]; ++j) {
                    h_rslot.push_back(step_slots[i]);
                    h_rpos.push_back(step_starts[i] + j);
                }
            }
            const int n_rows = h_cu[n_seqs];
            CHECK_CUDA(cudaMemcpy(d_row_slot,  h_rslot.data(),     n_rows * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_row_pos,   h_rpos.data(),      n_rows * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_seq_slots, step_slots.data(),  n_seqs * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_seq_cu,    h_cu.data(),        (n_seqs + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_seq_start, step_starts.data(), n_seqs * sizeof(int32_t), cudaMemcpyHostToDevice));

            fill_qkvg_rows_kernel<<<dim3(n_rows, (kRowStrideGated + 127) / 128), 128>>>(
                d_qkvg, d_row_slot, d_row_pos, n_rows, kHq, kHkv, kRowStrideGated, 0x60001u);

            db::launch_dense_batch_precompute_rope(d_row_pos, d_row_slot, d_rope, n_rows, kRopeTheta);
            db::launch_dense_batch_swa_varlen(
                d_qkvg, d_q, d_kchunk, d_vchunk, sdesc, 0, d_swa_out,
                d_row_slot, d_row_pos, d_seq_slots, d_seq_cu, d_seq_start,
                n_rows, n_seqs, kHq, kHkv, true, kRopeTheta, kQkScaleFactor, kEps, d_rope);
            db::launch_dense_batch_global_prep_scatter(
                d_qkvg, d_q, kv_desc, /*global_layer_idx=*/5, d_row_slot, d_row_pos,
                n_rows, kHq, kHkv, db::DENSE_KV_K4V4, true, kEps);
            db::launch_dense_batch_global_varlen(
                d_q, d_qkvg, kv_desc, 5, d_glb_out,
                d_row_slot, d_row_pos, n_rows, kHq, kHkv, db::DENSE_KV_K4V4, true, kQkScaleFactor);
            CHECK_CUDA(cudaDeviceSynchronize());

            bool cancelled_any = false;
            for (int i = 0; i < n_seqs; ++i) {
                const int s = step_slots[i];
                const int prev_cur = cursor[s];
                cursor[s] += step_lens[i];
                // Register completed 512-token prefix block on surviving slots to exercise CoW LRU & eviction!
                if (prev_cur < 512 && cursor[s] >= 512) {
                    const auto bt = pool.slot_block_table_copy(s);
                    if (!bt.empty()) {
                        pool.register_prefix_block(bt[0], 0xCAFE0000ULL + static_cast<uint64_t>(s));
                    }
                }
                if (interleaved_with_cancel && (s & 1) != 0) {
                    // Cancel odd slot MID-prefill immediately after its first chunk!
                    pool.release_slot_pages(s, lease_ids[s], /*keep_cow_prefix=*/true);
                    slab.release_slot(s);
                    lease_ids[s] = 0ULL;
                    active[s] = false;
                    cancelled_any = true;
                }
            }
            if (cancelled_any) {
                // Churn 4 freed odd slots once to verify page & slab reuse never corrupts surviving even slots!
                if (!churn_done) {
                    churn_done = true;
                    const int churn_slots[4] = {1, 3, 5, 7};
                    for (int cs : churn_slots) {
                        if (!active[cs]) {
                            admit_slot(cs, 128);
                            ensure_pages_for(cs, 128);
                        }
                    }
                    CHECK(slab.sync_slot_ptrs_to_device(), "Suite 6 churn sync slab failed");
                    CHECK(pool.sync_all_block_tables_to_device(), "Suite 6 churn sync bt failed");
                    // Cancel churned slots right after a 32-token partial chunk
                    for (int cs : churn_slots) {
                        if (active[cs]) {
                            const int32_t c_slot = static_cast<int32_t>(cs);
                            std::vector<int32_t> rs(32, c_slot), rp(32);
                            for (int j = 0; j < 32; ++j) rp[j] = j;
                            const int32_t c_cu[2] = {0, 32};
                            const int32_t c_st[1] = {0};
                            CHECK_CUDA(cudaMemcpy(d_row_slot,  rs.data(), 32 * sizeof(int32_t), cudaMemcpyHostToDevice));
                            CHECK_CUDA(cudaMemcpy(d_row_pos,   rp.data(), 32 * sizeof(int32_t), cudaMemcpyHostToDevice));
                            CHECK_CUDA(cudaMemcpy(d_seq_slots, &c_slot,   sizeof(int32_t),      cudaMemcpyHostToDevice));
                            CHECK_CUDA(cudaMemcpy(d_seq_cu,    c_cu,      2 * sizeof(int32_t),  cudaMemcpyHostToDevice));
                            CHECK_CUDA(cudaMemcpy(d_seq_start, c_st,      sizeof(int32_t),      cudaMemcpyHostToDevice));
                            fill_qkvg_rows_kernel<<<dim3(32, (kRowStrideGated + 127) / 128), 128>>>(
                                d_qkvg, d_row_slot, d_row_pos, 32, kHq, kHkv, kRowStrideGated, 0x6F001u);
                            db::launch_dense_batch_swa_varlen(
                                d_qkvg, d_q, d_kchunk, d_vchunk, sdesc, 0, d_swa_out,
                                d_row_slot, d_row_pos, d_seq_slots, d_seq_cu, d_seq_start,
                                32, 1, kHq, kHkv, true, kRopeTheta, kQkScaleFactor, kEps);
                            db::launch_dense_batch_global_prep_scatter(
                                d_qkvg, d_q, kv_desc, 5, d_row_slot, d_row_pos,
                                32, kHq, kHkv, db::DENSE_KV_K4V4, true, kEps);
                            CHECK_CUDA(cudaDeviceSynchronize());
                            pool.release_slot_pages(cs, lease_ids[cs], false);
                            slab.release_slot(cs);
                            lease_ids[cs] = 0ULL;
                            active[cs] = false;
                        }
                    }
                }
                CHECK(slab.sync_slot_ptrs_to_device(), "Suite 6 post-cancel sync slab failed");
                CHECK(pool.sync_all_block_tables_to_device(), "Suite 6 post-cancel sync bt failed");
            }
        }

        // Run kDecodeSteps decode steps on the 32 surviving even slots (bucket = 32, max_splits = 8)
        out_surv_swa.resize(static_cast<size_t>(kDecodeSteps) * kSurvivors * kCq);
        out_surv_glb.resize(static_cast<size_t>(kDecodeSteps) * kSurvivors * kCq);

        for (int step = 0; step < kDecodeSteps; ++step) {
            std::vector<int32_t> h_sl(kSurvivors), h_ps(kSurvivors);
            for (int i = 0; i < kSurvivors; ++i) {
                const int s = i * 2;
                CHECK(active[s] && cursor[s] == prompt_lens[s] + step, "Survivor %d state corrupt", s);
                ensure_pages_for(s, cursor[s] + 1);
                h_sl[i] = s;
                h_ps[i] = cursor[s];
            }
            CHECK(pool.sync_all_block_tables_to_device(), "Suite 6 decode sync bt failed");
            CHECK_CUDA(cudaMemcpy(d_row_slot, h_sl.data(), kSurvivors * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_row_pos,  h_ps.data(), kSurvivors * sizeof(int32_t), cudaMemcpyHostToDevice));

            fill_qkvg_rows_kernel<<<dim3(kSurvivors, (kRowStrideGated + 127) / 128), 128>>>(
                d_qkvg, d_row_slot, d_row_pos, kSurvivors, kHq, kHkv, kRowStrideGated, 0x6D001u + step * 17u);

            db::launch_dense_batch_precompute_rope(d_row_pos, d_row_slot, d_rope, kSurvivors, kRopeTheta);
            db::launch_dense_batch_swa_decode(
                d_qkvg, d_q, sdesc, 0, d_swa_out,
                d_pm, d_pl, d_po, d_row_slot, d_row_pos,
                kSurvivors, kHq, kHkv, true, kRopeTheta, kQkScaleFactor, kEps, 8, d_rope);
            db::launch_dense_batch_global_prep_scatter(
                d_qkvg, d_q, kv_desc, 5, d_row_slot, d_row_pos,
                kSurvivors, kHq, kHkv, db::DENSE_KV_K4V4, true, kEps);
            db::launch_dense_batch_global_decode(
                d_q, d_qkvg, kv_desc, 5, d_glb_out,
                d_m3_scratch, m3_bytes, d_row_slot, d_row_pos,
                kSurvivors, kHq, kHkv, db::DENSE_KV_K4V4, true, kQkScaleFactor, 8);
            CHECK_CUDA(cudaDeviceSynchronize());

            const size_t step_off = static_cast<size_t>(step) * kSurvivors * kCq;
            CHECK_CUDA(cudaMemcpy(&out_surv_swa[step_off], d_swa_out,
                                  static_cast<size_t>(kSurvivors) * kCq * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&out_surv_glb[step_off], d_glb_out,
                                  static_cast<size_t>(kSurvivors) * kCq * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            for (int i = 0; i < kSurvivors; ++i) cursor[i * 2] += 1;
        }

        // Release all surviving slots & verify ZERO leaks!
        for (int s = 0; s < kSlots; ++s) {
            if (active[s]) {
                pool.release_slot_pages(s, lease_ids[s], /*keep_cow_prefix=*/true);
                slab.release_slot(s);
                lease_ids[s] = 0ULL;
                active[s] = false;
            }
        }
        pool.evict_all_prefix_cache();
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK(pool.trim_unused_vmm_tail(), "Suite 6 pool trim failed");
        CHECK(slab.trim_unused_tail(),     "Suite 6 slab trim failed");

        const auto pst = pool.stats();
        const auto sst = slab.stats();
        CHECK(pst.free_pages == pst.total_pages && pst.active_pages == 0 &&
              pst.leased_pages == 0 && pst.cached_evictable_pages == 0 && pst.committed_bytes == 0ULL,
              "Suite 6 pool leak (cancel=%d): free=%d/%d active=%d leased=%d cached=%d committed=%zu",
              interleaved_with_cancel ? 1 : 0, pst.free_pages, pst.total_pages,
              pst.active_pages, pst.leased_pages, pst.cached_evictable_pages, pst.committed_bytes);
        CHECK(sst.active_slots == 0 && sst.committed_bytes == 0ULL,
              "Suite 6 slab leak (cancel=%d): active=%d committed=%zu",
              interleaved_with_cancel ? 1 : 0, sst.active_slots, sst.committed_bytes);

        CHECK_CUDA(cudaFree(d_solo_slot0));
    };

    std::vector<__nv_bfloat16> ref_swa, ref_glb, stress_swa, stress_glb;
    run_scenario(/*interleaved_with_cancel=*/false, ref_swa, ref_glb);
    run_scenario(/*interleaved_with_cancel=*/true,  stress_swa, stress_glb);

    const DiffMetrics dm_swa = compare_bf16(stress_swa.data(), ref_swa.data(), ref_swa.size());
    const DiffMetrics dm_glb = compare_bf16(stress_glb.data(), ref_glb.data(), ref_glb.size());
    CHECK(dm_swa.n_nan_inf == 0 && dm_swa.diff_bits == 0,
          "Suite 6 surviving SWA outputs diverged after mid-prefill cancel: diff_bits=%zu max_abs=%.6f",
          dm_swa.diff_bits, dm_swa.max_abs);
    CHECK(dm_glb.n_nan_inf == 0 && dm_glb.diff_bits == 0,
          "Suite 6 surviving Global outputs diverged after mid-prefill cancel: diff_bits=%zu max_abs=%.6f",
          dm_glb.diff_bits, dm_glb.max_abs);

    CHECK_CUDA(cudaFree(d_m3_scratch));
    CHECK_CUDA(cudaFree(d_qkvg));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_kchunk));
    CHECK_CUDA(cudaFree(d_vchunk));
    CHECK_CUDA(cudaFree(d_swa_out));
    CHECK_CUDA(cudaFree(d_glb_out));
    CHECK_CUDA(cudaFree(d_pm));
    CHECK_CUDA(cudaFree(d_pl));
    CHECK_CUDA(cudaFree(d_po));
    CHECK_CUDA(cudaFree(d_rope));
    CHECK_CUDA(cudaFree(d_row_slot));
    CHECK_CUDA(cudaFree(d_row_pos));
    CHECK_CUDA(cudaFree(d_seq_slots));
    CHECK_CUDA(cudaFree(d_seq_cu));
    CHECK_CUDA(cudaFree(d_seq_start));
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::printf("  [PASS] 64-slot interleaved stress (32 cancelled mid-prefill + 4 churned): 32 survivors bit-identical (diff_bits==0), 0 leaks, 0 CUDA errors\n");
}

} // namespace

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("========================================================================\n");
    std::printf("Phylotic v3 D1 Phase 2 — Muse-Glimmer-30B Continuous Batching Parity\n");
    std::printf("GPU 0: %s (%d SMs, VRAM=%.1f GiB)\n",
                prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("========================================================================\n");

    run_suite1_swa_parity();
    run_suite2_global_all_kv_modes();
    run_suite3_bucket_padding_and_graph_determinism();
    run_suite4_sampler_parity();
    run_suite5_solo_to_paged_migration();
    run_suite6_64slot_stress_and_cancel();

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    std::printf("\n[ALL 6 SUITES PASSED] test_muse_batch_parity 100%% GREEN!\n");
    return 0;
}
