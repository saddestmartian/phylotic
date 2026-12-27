// Phylotic v3 D1 Phase 4b — Flash-Next-125B Continuous Batching L1 GPU Parity Suite
// (`tests/test_flash_next_batch_parity.cu`)
//
// Links directly against `src/runners/flash_next_batch_kernels.cu` and
// `src/runners/flash_next_ops_kernels.cu` via pure-C++20 launcher ABIs
// (`src/runners/flash_next_batch_launchers.hpp` & `src/runners/flash_next_launchers.hpp`),
// verifying all 7 Flash-Next continuous-batching parity suites:
//
//   Suite 1: Batched Layer-1 PLE Dilated Conv1d (`dilation=3, k=4`, `__half [4*H, 9]`,
//            FP32 `gated`, FP16 `normed`/`conv_w`, BF16 `X_hc4`) across both mini (`H=256`)
//            and 125B (`H=2560`), decode `B in {1,2,8,16,32,64}` + dummy `-1` + canary `0 B`
//            + ragged varlen `T=512`.
//   Suite 2: Batched GDN Time-Major Conv1d (`__nv_bfloat16 [3, C_qkv]`, separate FP16 `qkv_raw`)
//            + Delta-Rule Recurrence (sigmoid gate, plain FP32 `norm_w`, FP16 `Z`/`Y`, NO WHT-64)
//            across BOTH 125B (`Hk=16, Hv=48, q_scale=1/sqrt(128)`) AND mini
//            (`Hk=2, Hv=6, q_scale=1.0f`), `Slot[0]` zero-copy alias, decode + ragged varlen,
//            dummy `-1` zeroing, canary `0 B`, parity vs solo `fn_launch::gdn_*`.
//   Suite 3: Batched QSA K4V4 Paged Scatter + Indexer Q/K/Score/Top-K + Paged K4V4 Attention
//            (`Hq=24, Hkv=2 [GQA=12]` & mini `Hq=4, Hkv=2 [GQA=2]`, interleaved FP16 `qg_raw`
//            and contiguous BF16 `gate`, dense & sparse, shuffled block tables, `gather_emit_hc4`)
//            + Varlen Indexer Self-Block Causal Fixup past `2048` (single `T=36` & mid-block
//            split `10+26`, catching unfixed incomplete-block leaks!).
//   Suite 4: Solo -> Paged K4V4 QSA KV + Indexer + 3-row Partial `idx_k_raw` Migration
//            (`tail_pages=0` AND rolling FP16 `tail_pages=2`, `committed_pos=1026`, neighbor
//            canary `0 B`, follow-up decode across block 256 boundary, `0` leaked pages).
//   Suite 5: Coalesced Multi-Slot `DirectNvmePleStore` + `ple_ngram_row_ids_euclid` (signed
//            Euclidean modulo!) byte-exact parity across decode, dummy `-1` rows, ragged varlen,
//            CoW `512`-tok history restore, and `c=1 -> c=2` handoff, verifying `batch_dedup_saved > 0`.
//   Suite 6: Sparse CSR Penalties + Overflow (`70,000 > 65,536`) + Greedy `temp<=0 || top_k<=1`
//            skip + Philox4x32-10 `top_k<=64` + `min_p`/`top_p` Sampler exact parity vs solo
//            `fn_launch::sample_logits` AND CPU FP32 reference (`V=248320` & odd `V=10003`).
//   Suite 7: 2-Segment Bucketed Decode CUDA Graph Capture & 10x Replay Determinism across
//            `B in {2,8,16,32,64}` (`g_pre_ple` + async PLE H2D event sync + `g_post_ple`)
//            with rotating slots, `row_pos`, and dummy `-1` -> `0` bit diffs & `0 B` canary.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "optc/paged_kv_pool.hpp"
#include "optc/ple_store.hpp"
#include "src/runners/flash_next_batch_launchers.hpp"
#include "src/runners/flash_next_launchers.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace fl = optc::fn_launch;
namespace fb = optc::fn_batch;

// ============================================================================
// Compile-Time ABI Verification (`PagedKvDeviceView` == `FlashNextBatchQsaKvDesc`)
// ============================================================================
static_assert(sizeof(optc::PagedKvDeviceView) == sizeof(fb::FlashNextBatchQsaKvDesc),
              "PagedKvDeviceView and FlashNextBatchQsaKvDesc must be ABI-identical");
static_assert(alignof(optc::PagedKvDeviceView) == alignof(fb::FlashNextBatchQsaKvDesc),
              "PagedKvDeviceView and FlashNextBatchQsaKvDesc alignment mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, pool_base) == offsetof(fb::FlashNextBatchQsaKvDesc, pool_base));
static_assert(offsetof(optc::PagedKvDeviceView, d_block_tables) == offsetof(fb::FlashNextBatchQsaKvDesc, d_block_tables));
static_assert(offsetof(optc::PagedKvDeviceView, bt_stride) == offsetof(fb::FlashNextBatchQsaKvDesc, bt_stride));
static_assert(offsetof(optc::PagedKvDeviceView, max_slots) == offsetof(fb::FlashNextBatchQsaKvDesc, max_slots));
static_assert(offsetof(optc::PagedKvDeviceView, num_layers) == offsetof(fb::FlashNextBatchQsaKvDesc, num_layers));
static_assert(offsetof(optc::PagedKvDeviceView, page_tokens) == offsetof(fb::FlashNextBatchQsaKvDesc, page_tokens));
static_assert(offsetof(optc::PagedKvDeviceView, num_sub_tensors) == offsetof(fb::FlashNextBatchQsaKvDesc, num_sub_tensors));
static_assert(offsetof(optc::PagedKvDeviceView, page_stride_bytes) == offsetof(fb::FlashNextBatchQsaKvDesc, page_stride_bytes));
static_assert(offsetof(optc::PagedKvDeviceView, layer_stride_bytes) == offsetof(fb::FlashNextBatchQsaKvDesc, layer_stride_bytes));
static_assert(offsetof(optc::PagedKvDeviceView, sub_offsets) == offsetof(fb::FlashNextBatchQsaKvDesc, sub_offsets));
static_assert(offsetof(optc::PagedKvDeviceView, sub_bytes) == offsetof(fb::FlashNextBatchQsaKvDesc, sub_bytes));
static_assert(fb::kFnBatchPleConvStateLen == 9, "PLE conv state length must be 9 (dilation=3, k=4)");
static_assert(fb::kFnBatchIdxKRawRows == 3, "Partial idx_k_raw remainder must be 3 rows");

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

constexpr int   kQsaD       = 256;
constexpr int   kIdxH       = 4;
constexpr int   kIdxD       = 128;
constexpr int   kPageTokens = 512;
constexpr float kRopeTheta  = 10000000.0f;
constexpr float kEps        = 1e-6f;

inline std::array<size_t, 4> fn_qsa_k4v4_sub_bytes(int Hkv) noexcept {
    std::array<size_t, 4> sb{};
    sb[0] = static_cast<size_t>(Hkv) * 128ULL * 256ULL * sizeof(uint32_t); // 256 KiB @ Hkv=2
    sb[1] = static_cast<size_t>(Hkv) * 128ULL * 8ULL   * sizeof(float);    //   8 KiB @ Hkv=2
    sb[2] = 128ULL * static_cast<size_t>(kIdxD / 4) * sizeof(int32_t);     //  16 KiB
    sb[3] = 128ULL * sizeof(float);                                        // 512 B
    return sb;
}

// ============================================================================
// Comparison & Deterministic PRNG Helpers
// ============================================================================
struct DiffMetrics {
    float  max_abs   = 0.0f;
    double rel_l2    = 0.0;
    double cos_sim   = 1.0;
    int    n_nan_inf = 0;
    size_t diff_bits = 0;
    int    gt_1ulp   = 0;
};

inline uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float rand_uniform(uint32_t& s) noexcept {
    return static_cast<float>(xorshift32(s) >> 8) * (1.0f / 16777216.0f);
}

inline float rand_sym(uint32_t& s, float scale = 1.0f) noexcept {
    return (rand_uniform(s) * 2.0f - 1.0f) * scale;
}

inline uint16_t bf16_bits(__nv_bfloat16 b) noexcept {
    uint16_t u = 0;
    std::memcpy(&u, &b, sizeof(u));
    return u;
}

inline uint16_t fp16_bits(__half h) noexcept {
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline int u16_float_ulp_diff(uint16_t a, uint16_t b) noexcept {
    if (a == b) return 0;
    const int32_t oa = (a & 0x8000u) ? -static_cast<int32_t>(a & 0x7FFFu) : static_cast<int32_t>(a & 0x7FFFu);
    const int32_t ob = (b & 0x8000u) ? -static_cast<int32_t>(b & 0x7FFFu) : static_cast<int32_t>(b & 0x7FFFu);
    return std::abs(oa - ob);
}

inline DiffMetrics compare_bf16(const __nv_bfloat16* got, const __nv_bfloat16* ref, size_t n) {
    DiffMetrics m{};
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t ga = bf16_bits(got[i]);
        const uint16_t rb = bf16_bits(ref[i]);
        if (ga != rb) {
            ++m.diff_bits;
            if (u16_float_ulp_diff(ga, rb) > 1) ++m.gt_1ulp;
        }
        const float fa = __bfloat162float(got[i]);
        const float fb_v = __bfloat162float(ref[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb_v)) {
            ++m.n_nan_inf;
            continue;
        }
        const float ad = std::fabs(fa - fb_v);
        if (ad > m.max_abs) m.max_abs = ad;
        const double da = static_cast<double>(fa);
        const double db = static_cast<double>(fb_v);
        num += (da - db) * (da - db);
        den += db * db;
        dot += da * db;
        na  += da * da;
        nb  += db * db;
    }
    m.rel_l2  = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return m;
}

inline DiffMetrics compare_fp16(const __half* got, const __half* ref, size_t n) {
    DiffMetrics m{};
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t ga = fp16_bits(got[i]);
        const uint16_t rb = fp16_bits(ref[i]);
        if (ga != rb) {
            ++m.diff_bits;
            if (u16_float_ulp_diff(ga, rb) > 1) ++m.gt_1ulp;
        }
        const float fa = __half2float(got[i]);
        const float fb_v = __half2float(ref[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb_v)) {
            ++m.n_nan_inf;
            continue;
        }
        const float ad = std::fabs(fa - fb_v);
        if (ad > m.max_abs) m.max_abs = ad;
        const double da = static_cast<double>(fa);
        const double db = static_cast<double>(fb_v);
        num += (da - db) * (da - db);
        den += db * db;
        dot += da * db;
        na  += da * da;
        nb  += db * db;
    }
    m.rel_l2  = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return m;
}

inline DiffMetrics compare_f32(const float* got, const float* ref, size_t n) {
    DiffMetrics m{};
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (f32_bits(got[i]) != f32_bits(ref[i])) ++m.diff_bits;
        const float fa = got[i];
        const float fb_v = ref[i];
        if (!std::isfinite(fa) || !std::isfinite(fb_v)) {
            ++m.n_nan_inf;
            continue;
        }
        const float ad = std::fabs(fa - fb_v);
        if (ad > m.max_abs) m.max_abs = ad;
        const double da = static_cast<double>(fa);
        const double db = static_cast<double>(fb_v);
        num += (da - db) * (da - db);
        den += db * db;
        dot += da * db;
        na  += da * da;
        nb  += db * db;
    }
    m.rel_l2  = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return m;
}

inline DiffMetrics compare_bf16_vs_f32(const __nv_bfloat16* got, const float* ref, size_t n) {
    DiffMetrics m{};
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float fa = __bfloat162float(got[i]);
        const float fb_v = ref[i];
        if (!std::isfinite(fa) || !std::isfinite(fb_v)) {
            ++m.n_nan_inf;
            continue;
        }
        const float ad = std::fabs(fa - fb_v);
        if (ad > m.max_abs) m.max_abs = ad;
        const double da = static_cast<double>(fa);
        const double db = static_cast<double>(fb_v);
        num += (da - db) * (da - db);
        den += db * db;
        dot += da * db;
        na  += da * da;
        nb  += db * db;
    }
    m.rel_l2  = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return m;
}

inline size_t count_byte_diffs(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    CHECK(a.size() == b.size(), "count_byte_diffs size mismatch: %zu vs %zu", a.size(), b.size());
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++diffs;
    }
    return diffs;
}

// ============================================================================
// Self-Contained Reference Device Kernels (ZERO .cuh includes -> ZERO LNK2005)
// ============================================================================
__device__ __forceinline__ float hash_sym_f32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (static_cast<float>(x & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f);
}

__device__ __forceinline__ void wht256_warp_8_local(float (&v)[8], int lane, float extra_scale = 1.0f) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i],     b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    const float sc = 0.0625f * extra_scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
}

// Exact solo Flash-Next Layer-1 PLE dilated conv1d (dilation=3, k=4, __half [C, 9]) reference kernel
static __global__ void solo_ple_dilated_conv_ref_kernel(
    __nv_bfloat16* __restrict__ X_hc4,      // [T, C]
    const float*   __restrict__ gated_in,   // [T, C]
    const __half*  __restrict__ normed_in,  // [T, C]
    const __half*  __restrict__ conv_w,     // [C, 4]
    __half*        __restrict__ conv_state, // [C, 9]
    int T, int C
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= C) return;

    const float w0 = __half2float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __half2float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __half2float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __half2float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    __half* st = conv_state + static_cast<size_t>(c) * 9;
    float h0 = __half2float(st[0]), h1 = __half2float(st[1]), h2 = __half2float(st[2]);
    float h3 = __half2float(st[3]), h4 = __half2float(st[4]), h5 = __half2float(st[5]);
    float h6 = __half2float(st[6]), h7 = __half2float(st[7]), h8 = __half2float(st[8]);

    for (int t = 0; t < T; ++t) {
        const size_t idx = static_cast<size_t>(t) * C + c;
        const float x_cur = __half2float(normed_in[idx]);
        const float cv = fmaf(w0, h0, fmaf(w1, h3, fmaf(w2, h6, w3 * x_cur)));
        const float silu_cv = cv / (1.0f + expf(-cv));
        X_hc4[idx] = __float2bfloat16_rn(__bfloat162float(X_hc4[idx]) + gated_in[idx] + silu_cv);
        h0 = h1; h1 = h2; h2 = h3;
        h3 = h4; h4 = h5; h5 = h6;
        h6 = h7; h7 = h8; h8 = x_cur;
    }
    st[0] = __float2half_rn(h0); st[1] = __float2half_rn(h1); st[2] = __float2half_rn(h2);
    st[3] = __float2half_rn(h3); st[4] = __float2half_rn(h4); st[5] = __float2half_rn(h5);
    st[6] = __float2half_rn(h6); st[7] = __float2half_rn(h7); st[8] = __float2half_rn(h8);
}

// Deterministic FP16 Flash-Next QSA input generator:
//   qg_raw  : [n_rows, Hq, 2, 256] FP16 interleaved [Q_h, Gate_h]
//   k_raw   : [n_rows, Hkv, 256] FP16
//   v_raw   : [n_rows, Hkv, 256] FP16
//   idx_qk  : [n_rows, (H_idx + 1) * 128] FP16
static __global__ void fill_fn_qsa_inputs_kernel(
    __half*        qg_raw,
    __half*        k_raw,
    __half*        v_raw,
    __half*        idx_qk,
    const int32_t* d_slot_tags,
    const int32_t* d_pos_tags,
    int n_rows, int Hq, int Hkv, uint32_t seed
) {
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= n_rows) return;

    const int slot_tag = d_slot_tags[r];
    const int pos_tag  = d_pos_tags[r];
    const int C_qg = Hq * 2 * kQsaD;
    const int C_kv = Hkv * kQsaD;
    const int C_ix = (kIdxH + 1) * kIdxD;

    const uint32_t base_k = seed
        ^ (static_cast<uint32_t>(slot_tag + 17) * 2654435761u)
        ^ (static_cast<uint32_t>(pos_tag + 31)  * 2246822519u);

    __half* qg_row = qg_raw + static_cast<size_t>(r) * C_qg;
    for (int c = tid; c < C_qg; c += blockDim.x) {
        const int h     = c / (2 * kQsaD);
        const int sub   = (c / kQsaD) & 1; // 0 = Q, 1 = Gate
        const int d     = c % kQsaD;
        const uint32_t k = base_k ^ (static_cast<uint32_t>(c) * 3266489917u);
        float val = 0.0f;
        if (sub == 0) {
            const float ph = static_cast<float>(d) * 0.13f + static_cast<float>(h * 3 + slot_tag) * 0.27f;
            val = 0.90f * cosf(ph) + 0.45f * sinf(ph * 0.5f + static_cast<float>(pos_tag & 31) * 0.19f)
                + 0.30f * hash_sym_f32(k);
        } else {
            val = hash_sym_f32(k ^ 0x9E3779B9u) * 1.4f;
        }
        qg_row[c] = __float2half_rn(val);
    }

    __half* k_row = k_raw + static_cast<size_t>(r) * C_kv;
    __half* v_row = v_raw + static_cast<size_t>(r) * C_kv;
    for (int c = tid; c < C_kv; c += blockDim.x) {
        const int h = c / kQsaD;
        const int d = c % kQsaD;
        const uint32_t kk = base_k ^ (static_cast<uint32_t>(c + 65537) * 3266489917u);
        const float ph = static_cast<float>(d) * 0.13f + static_cast<float>(h * 5 + slot_tag) * 0.27f;
        const float kv = 0.90f * cosf(ph + static_cast<float>(pos_tag & 15) * 0.17f)
                       + 0.40f * sinf(ph * 0.5f) + 0.30f * hash_sym_f32(kk);
        const float vv = 0.045f * sinf(static_cast<float>(d) * 0.17f + static_cast<float>(slot_tag + h * 7) * 0.37f)
                       + 0.035f * hash_sym_f32(kk ^ 0x517CC1B7u);
        k_row[c] = __float2half_rn(kv);
        v_row[c] = __float2half_rn(vv);
    }

    if (idx_qk != nullptr) {
        __half* ix_row = idx_qk + static_cast<size_t>(r) * C_ix;
        for (int c = tid; c < C_ix; c += blockDim.x) {
            const uint32_t k = base_k ^ (static_cast<uint32_t>(c + 131071) * 1597334677u);
            const int d = c % kIdxD;
            const float blk_mod = cosf(static_cast<float>((pos_tag >> 2) * 3 + slot_tag * 7) * 0.11f
                                     + static_cast<float>(d) * 0.07f);
            ix_row[c] = __float2half_rn(0.75f * blk_mod + 0.50f * hash_sym_f32(k));
        }
    }
}

// Exact FP32 reference reading H256-rotated K4V4 solo pages directly (dense or sparse, stride = n_sparse_slots).
static __global__ void exact_fp32_k4v4_attn_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,              // [T, Hq, 256]
    const uint32_t*      __restrict__ KV_pages_k4v4,  // [P, Hkv, 128, 256] u32
    const float*         __restrict__ KV_pages_sc,    // [P, Hkv, 128, 8] FP32
    const int32_t*       __restrict__ page_table,     // [max_pages]
    const int32_t*       __restrict__ pos_ids,        // [T]
    const int32_t*       __restrict__ sparse_blocks,  // [T, sblk_stride] or nullptr
    int sblk_stride,                                  // B_budget + 1 (513 on 125B, 5 on mini)
    int idx_budget_blocks,                            // 512 on 125B, 4 on mini
    const __nv_bfloat16* __restrict__ gate,           // [T, Hq, 256] BF16 or nullptr
    const __half*        __restrict__ qg_interleaved, // [T, Hq, 2, 256] FP16 (used when gate==nullptr)
    float*               __restrict__ Y_f32,          // [T, Hq, 256]
    int T, int Hq, int Hkv, float scale
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int hq   = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= T || hq >= Hq) return;

    const int gqa = Hq / Hkv;
    const int hkv = hq / gqa;
    const int causal_len = pos_ids[t] + 1;
    const int nb_complete = causal_len >> 2;
    const bool use_sparse = (sparse_blocks != nullptr) && (nb_complete > idx_budget_blocks);
    const int total_blks  = use_sparse ? sblk_stride : ((causal_len + 3) >> 2);
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * sblk_stride) : nullptr;

    float qf[8];
    const size_t q_off = (static_cast<size_t>(t) * Hq + hq) * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qf[i] = __bfloat162float(Q[q_off + i]);
    wht256_warp_8_local(qf, lane, scale);

    auto unpack8_s4 = [](uint32_t w, float sc, float (&dst)[8]) {
        dst[0] = static_cast<float>(static_cast<int>((w >>  0) & 0xFu) - 8) * sc;
        dst[2] = static_cast<float>(static_cast<int>((w >>  4) & 0xFu) - 8) * sc;
        dst[4] = static_cast<float>(static_cast<int>((w >>  8) & 0xFu) - 8) * sc;
        dst[6] = static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8) * sc;
        dst[1] = static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8) * sc;
        dst[3] = static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8) * sc;
        dst[5] = static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8) * sc;
        dst[7] = static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8) * sc;
    };

    float o8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int bi = 0; bi < total_blks; ++bi) {
        const int blk_id = use_sparse ? sblk_row[bi] : bi;
        if (blk_id < 0) continue;
        const int base_pos = blk_id << 2;
        if (base_pos >= causal_len) continue;
        const int page_id = page_table[blk_id >> 7];
        const int blk_in_page = blk_id & 127;
        const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + blk_in_page;
        const uint32_t* blk_u32 = KV_pages_k4v4 + blk_idx * 256;
        const float* sc_ptr     = KV_pages_sc + blk_idx * 8;

        for (int j = 0; j < 4; ++j) {
            const int kp = base_pos + j;
            if (kp >= causal_len) break;
            float kf[8], vf[8];
            unpack8_s4(blk_u32[j * 32 + lane], sc_ptr[j], kf);
            unpack8_s4(blk_u32[128 + j * 32 + lane], sc_ptr[4 + j], vf);

            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot += qf[i] * kf[i];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

            const float m_new   = fmaxf(m_i, dot);
            const float exp_old = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float w       = expf(dot - m_new);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o8[i] = o8[i] * exp_old + w * vf[i];
            l_i = l_i * exp_old + w;
            m_i = m_new;
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    wht256_warp_8_local(o8, lane, inv_l);

    if (gate != nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float gf = __bfloat162float(gate[q_off + i]);
            o8[i] *= (1.0f / (1.0f + expf(-gf)));
        }
    } else if (qg_interleaved != nullptr) {
        const size_t g_off = ((static_cast<size_t>(t) * Hq + hq) * 2 + 1) * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float gf = __half2float(qg_interleaved[g_off + i]);
            o8[i] *= (1.0f / (1.0f + expf(-gf)));
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) Y_f32[q_off + i] = o8[i];
}

// Reference WHT-256 + MSE-optimal Gaussian-clipped INT4 K4V4 quantizer matching
// `fn_migrate_solo_qsa_kv_to_paged_kernel` bit-for-bit (including uncommitted-token zeroing)
static __global__ void quantize_fp16_tail_to_k4v4_ref_kernel(
    const __half* __restrict__ K_tail,        // [tail_pages, Hkv, 512, 256]
    const __half* __restrict__ V_tail,        // [tail_pages, Hkv, 512, 256]
    const int32_t* __restrict__ tail_pids,    // [tail_pages]
    uint32_t*     __restrict__ KV_pages_k4v4, // [max_pages, Hkv, 128, 256]
    float*        __restrict__ KV_pages_sc,   // [max_pages, Hkv, 128, 8]
    int tail_pages, int Hkv, int committed_pos
) {
    const int s    = static_cast<int>(blockIdx.x);
    const int hkv  = static_cast<int>(blockIdx.y);
    const int blk  = static_cast<int>(blockIdx.z); // 0..127
    const int tok  = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31; // 0..31
    if (s >= tail_pages || hkv >= Hkv || blk >= 128 || tok >= 4) return;

    const int lp = tail_pids[s];
    if (lp < 0) return;

    const int slot_tok = blk * 4 + tok;
    const int page_tok_base = lp << 9;
    float kf[8], vf[8];
    if (page_tok_base + slot_tok < committed_pos) {
        const size_t src_off = (((static_cast<size_t>(s) * Hkv + hkv) * 512) + slot_tok) * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            kf[i] = __half2float(K_tail[src_off + i]);
            vf[i] = __half2float(V_tail[src_off + i]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) { kf[i] = 0.0f; vf[i] = 0.0f; }
    }
    wht256_warp_8_local(kf, lane, 1.0f);
    wht256_warp_8_local(vf, lane, 1.0f);

    float kamax = 0.0f, ksum2 = 0.0f;
    float vamax = 0.0f, vsum2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        kamax = fmaxf(kamax, fabsf(kf[i]));
        ksum2 = fmaf(kf[i], kf[i], ksum2);
        vamax = fmaxf(vamax, fabsf(vf[i]));
        vsum2 = fmaf(vf[i], vf[i], vsum2);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, o));
        ksum2 += __shfl_xor_sync(0xffffffffu, ksum2, o);
        vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, o));
        vsum2 += __shfl_xor_sync(0xffffffffu, vsum2, o);
    }
    const float krms     = sqrtf(ksum2 * (1.0f / 256.0f));
    const float vrms     = sqrtf(vsum2 * (1.0f / 256.0f));
    const float keff_max = (kamax <= 4.0f * krms) ? fminf(kamax, 2.55f * krms) : kamax;
    const float veff_max = (vamax <= 4.0f * vrms) ? fminf(vamax, 2.55f * vrms) : vamax;
    const float ksc  = fmaxf(keff_max * (1.0f / 7.0f), 1e-12f);
    const float vsc  = fmaxf(veff_max * (1.0f / 7.0f), 1e-12f);
    const float kinv = 1.0f / ksc;
    const float vinv = 1.0f / vsc;

    auto pack8 = [](const float (&x)[8], float inv) -> uint32_t {
        uint32_t w = 0u;
        const int q0 = max(-7, min(7, __float2int_rn(x[0] * inv))) + 8;
        const int q1 = max(-7, min(7, __float2int_rn(x[1] * inv))) + 8;
        const int q2 = max(-7, min(7, __float2int_rn(x[2] * inv))) + 8;
        const int q3 = max(-7, min(7, __float2int_rn(x[3] * inv))) + 8;
        const int q4 = max(-7, min(7, __float2int_rn(x[4] * inv))) + 8;
        const int q5 = max(-7, min(7, __float2int_rn(x[5] * inv))) + 8;
        const int q6 = max(-7, min(7, __float2int_rn(x[6] * inv))) + 8;
        const int q7 = max(-7, min(7, __float2int_rn(x[7] * inv))) + 8;
        w |= static_cast<uint32_t>(q0) <<  0;
        w |= static_cast<uint32_t>(q2) <<  4;
        w |= static_cast<uint32_t>(q4) <<  8;
        w |= static_cast<uint32_t>(q6) << 12;
        w |= static_cast<uint32_t>(q1) << 16;
        w |= static_cast<uint32_t>(q3) << 20;
        w |= static_cast<uint32_t>(q5) << 24;
        w |= static_cast<uint32_t>(q7) << 28;
        return w;
    };

    const size_t blk_idx = (static_cast<size_t>(lp) * Hkv + hkv) * 128 + blk;
    uint32_t* dst_u32 = KV_pages_k4v4 + blk_idx * 256;
    float*    dst_sc  = KV_pages_sc + blk_idx * 8;
    dst_u32[tok * 32 + lane]       = pack8(kf, kinv);
    dst_u32[128 + tok * 32 + lane] = pack8(vf, vinv);
    if (lane == 0) {
        dst_sc[tok]     = ksc;
        dst_sc[4 + tok] = vsc;
    }
}

// ============================================================================
// SUITE 1 — Batched Layer-1 PLE Dilated Conv1d (`dilation=3, k=4`, `__half [4*H, 9]`)
// ============================================================================
static void run_suite1_ple_dilated_conv() {
    std::printf("\n=== [SUITE 1] Batched Layer-1 PLE Dilated Conv1d Parity (dilation=3, FP16 [4*H, 9]) ===\n");
    constexpr int kMaxSlots = 64;
    struct PleCfg { int C; const char* tag; };
    const PleCfg configs[] = {
        {1024,  "mini H=256"},
        {10240, "125B H=2560"},
    };

    for (const auto& cfg : configs) {
        const int C = cfg.C;
        const size_t ple_bytes  = static_cast<size_t>(C) * fb::kFnBatchPleConvStateLen * sizeof(__half);
        const size_t slot_bytes = optc::paged_kv_align_up(ple_bytes);

        uint8_t* d_slot0_alias = nullptr;
        CHECK_CUDA(cudaMalloc(&d_slot0_alias, slot_bytes));

        optc::LazySlotStateSlab slab;
        optc::SlotStateSlabConfig scfg{};
        scfg.max_slots        = kMaxSlots;
        scfg.slot_bytes       = slot_bytes;
        scfg.solo_slot0_alias = d_slot0_alias;
        CHECK(slab.init(scfg), "PLE slab init failed: %s", slab.last_error().c_str());

        std::vector<void*> slot_ptrs(kMaxSlots, nullptr);
        for (int s = 0; s < kMaxSlots; ++s) {
            CHECK(slab.acquire_slot(s, slot_ptrs[s], false), "PLE acquire_slot(%d) failed", s);
        }
        CHECK(slot_ptrs[0] == d_slot0_alias, "PLE Slot[0] zero-copy alias mismatch");
        CHECK(slab.sync_slot_ptrs_to_device(), "PLE sync_slot_ptrs_to_device failed");

        fb::FlashNextBatchStateSlabDesc sdesc{};
        sdesc.d_slot_ptrs  = slab.d_slot_ptrs();
        sdesc.off_ple_conv = 0;
        sdesc.max_slots    = kMaxSlots;

        uint32_t rng = 0x11112222u ^ static_cast<uint32_t>(C * 17);
        std::vector<__half> h_w(static_cast<size_t>(C) * 4);
        for (auto& v : h_w) v = __float2half_rn(rand_sym(rng, 0.35f));

        __half* d_w = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__half), cudaMemcpyHostToDevice));

        // --- 1A. Batched Decode across B in {1, 2, 8, 16, 32, 64} + dummy -1 + canary 0 B ---
        const int buckets[] = {1, 2, 8, 16, 32, 64};
        for (int B : buckets) {
            const int n_steps = 4;
            const int n_real = (B == 1) ? 1 : ((B == 2) ? 1 : (B - (B / 4)));
            std::vector<int32_t> h_r2s(static_cast<size_t>(B), -1);
            std::vector<bool> used(kMaxSlots, false);
            for (int r = 0; r < n_real; ++r) {
                const int s = (r == 0) ? 0 : ((r * 5 + 3) % (kMaxSlots - 4)) + 1;
                if (!used[s]) { h_r2s[r] = s; used[s] = true; }
            }
            int canary_slot = -1;
            for (int s = kMaxSlots - 1; s >= 1; --s) {
                if (!used[s]) { canary_slot = s; break; }
            }
            CHECK(canary_slot >= 0, "No PLE canary slot");

            std::vector<std::vector<__half>> h_init_st(kMaxSlots);
            for (int s = 0; s < kMaxSlots; ++s) {
                h_init_st[s].resize(static_cast<size_t>(C) * 9);
                for (auto& v : h_init_st[s]) v = __float2half_rn(rand_sym(rng, 0.5f));
                CHECK_CUDA(cudaMemcpy(slot_ptrs[s], h_init_st[s].data(), ple_bytes, cudaMemcpyHostToDevice));
            }
            std::vector<uint8_t> canary_before(ple_bytes);
            CHECK_CUDA(cudaMemcpy(canary_before.data(), slot_ptrs[canary_slot], ple_bytes, cudaMemcpyDeviceToHost));

            const size_t row_elems = static_cast<size_t>(B) * C;
            int32_t* d_r2s = nullptr;
            float* d_gated = nullptr;
            __half *d_normed = nullptr, *d_solo_st = nullptr, *d_solo_norm = nullptr;
            __nv_bfloat16 *d_x = nullptr, *d_solo_x = nullptr;
            float* d_solo_gated = nullptr;
            CHECK_CUDA(cudaMalloc(&d_r2s, static_cast<size_t>(B) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_gated, row_elems * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_normed, row_elems * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_x, row_elems * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_st, ple_bytes));
            CHECK_CUDA(cudaMalloc(&d_solo_gated, static_cast<size_t>(n_steps) * C * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_solo_norm, static_cast<size_t>(n_steps) * C * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_solo_x, static_cast<size_t>(n_steps) * C * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(d_r2s, h_r2s.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice));

            std::vector<std::vector<float>> step_gated(n_steps);
            std::vector<std::vector<__half>> step_norm(n_steps);
            std::vector<std::vector<__nv_bfloat16>> step_x0(n_steps), step_x_got(n_steps);

            for (int st = 0; st < n_steps; ++st) {
                step_gated[st].resize(row_elems);
                step_norm[st].resize(row_elems);
                step_x0[st].resize(row_elems);
                step_x_got[st].resize(row_elems);
                for (size_t i = 0; i < row_elems; ++i) {
                    step_gated[st][i] = rand_sym(rng, 0.4f);
                    step_norm[st][i]  = __float2half_rn(rand_sym(rng, 0.5f));
                    step_x0[st][i]    = __float2bfloat16_rn(rand_sym(rng, 0.6f));
                }
                CHECK_CUDA(cudaMemcpy(d_gated, step_gated[st].data(), row_elems * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_normed, step_norm[st].data(), row_elems * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_x, step_x0[st].data(), row_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

                fb::launch_fn_batch_ple_dilated_conv_decode(d_gated, d_normed, sdesc, d_w, d_x, d_r2s, B, C);
                CHECK_CUDA(cudaMemcpy(step_x_got[st].data(), d_x, row_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            // Verify canary untouched and dummy rows' X_hc4 untouched
            std::vector<uint8_t> canary_after(ple_bytes);
            CHECK_CUDA(cudaMemcpy(canary_after.data(), slot_ptrs[canary_slot], ple_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(canary_before, canary_after) == 0,
                  "PLE decode (%s B=%d) mutated canary slot %d", cfg.tag, B, canary_slot);

            int checked = 0;
            size_t total_st_bits = 0;
            int total_x_gt1 = 0;
            float worst_x = 0.0f;
            for (int r = 0; r < B; ++r) {
                const int s = h_r2s[r];
                if (s < 0) {
                    const DiffMetrics dd = compare_bf16(
                        step_x_got[n_steps - 1].data() + static_cast<size_t>(r) * C,
                        step_x0[n_steps - 1].data() + static_cast<size_t>(r) * C, C);
                    CHECK(dd.diff_bits == 0, "PLE decode dummy row %d X_hc4 mutated!", r);
                    continue;
                }
                if (checked >= 4 && r != B - 1) continue;
                ++checked;

                std::vector<float> sg(static_cast<size_t>(n_steps) * C);
                std::vector<__half> sn(static_cast<size_t>(n_steps) * C);
                std::vector<__nv_bfloat16> sx(static_cast<size_t>(n_steps) * C);
                for (int st = 0; st < n_steps; ++st) {
                    std::memcpy(sg.data() + static_cast<size_t>(st) * C, step_gated[st].data() + static_cast<size_t>(r) * C, C * sizeof(float));
                    std::memcpy(sn.data() + static_cast<size_t>(st) * C, step_norm[st].data() + static_cast<size_t>(r) * C, C * sizeof(__half));
                    std::memcpy(sx.data() + static_cast<size_t>(st) * C, step_x0[st].data() + static_cast<size_t>(r) * C, C * sizeof(__nv_bfloat16));
                }
                CHECK_CUDA(cudaMemcpy(d_solo_st, h_init_st[s].data(), ple_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_gated, sg.data(), sg.size() * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_norm, sn.data(), sn.size() * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_x, sx.data(), sx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

                solo_ple_dilated_conv_ref_kernel<<<(C + 255) / 256, 256>>>(
                    d_solo_x, d_solo_gated, d_solo_norm, d_w, d_solo_st, n_steps, C);
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> ref_x(sx.size());
                std::vector<__half> ref_st(static_cast<size_t>(C) * 9), got_st(static_cast<size_t>(C) * 9);
                CHECK_CUDA(cudaMemcpy(ref_x.data(), d_solo_x, ref_x.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_st.data(), d_solo_st, ple_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_st.data(), slot_ptrs[s], ple_bytes, cudaMemcpyDeviceToHost));

                for (int st = 0; st < n_steps; ++st) {
                    const DiffMetrics dx = compare_bf16(
                        step_x_got[st].data() + static_cast<size_t>(r) * C,
                        ref_x.data() + static_cast<size_t>(st) * C, C);
                    worst_x = std::max(worst_x, dx.max_abs);
                    total_x_gt1 += dx.gt_1ulp;
                    CHECK(dx.n_nan_inf == 0 && dx.gt_1ulp == 0,
                          "PLE decode X mismatch (%s B=%d r=%d st=%d): gt_1ulp=%d max_abs=%.3e",
                          cfg.tag, B, r, st, dx.gt_1ulp, dx.max_abs);
                }
                const DiffMetrics ds = compare_fp16(got_st.data(), ref_st.data(), ref_st.size());
                total_st_bits += ds.diff_bits;
                CHECK(ds.n_nan_inf == 0 && ds.diff_bits == 0,
                      "PLE decode state mismatch (%s B=%d slot=%d): diff_bits=%zu", cfg.tag, B, s, ds.diff_bits);
            }

            CHECK_CUDA(cudaFree(d_r2s));
            CHECK_CUDA(cudaFree(d_gated));
            CHECK_CUDA(cudaFree(d_normed));
            CHECK_CUDA(cudaFree(d_x));
            CHECK_CUDA(cudaFree(d_solo_st));
            CHECK_CUDA(cudaFree(d_solo_gated));
            CHECK_CUDA(cudaFree(d_solo_norm));
            CHECK_CUDA(cudaFree(d_solo_x));
            std::printf("  [PASS] PLE decode (%-11s B=%2d real=%2d dummy=%2d): max_abs_X=%.3e gt1ulp=%d state_diff=%zu canary=0B\n",
                        cfg.tag, B, n_real, B - n_real, worst_x, total_x_gt1, total_st_bits);
        }

        // --- 1B. Varlen Prefill (ragged lengths summing to T=512 + dummy sequence slot=-1) ---
        {
            const int seq_lens[] = {1, 4, 13, 37, 64, 96, 128, 169}; // sum = 512
            const int n_real = 8;
            const int n_seqs = n_real + 1;
            const int dummy_len = 7;
            std::vector<int32_t> h_ss = {0, 2, 5, 11, 19, 27, 41, 55, -1};
            std::vector<int32_t> h_rs(n_seqs + 1, 0);
            for (int q = 0; q < n_real; ++q) h_rs[q + 1] = h_rs[q] + seq_lens[q];
            h_rs[n_seqs] = h_rs[n_real] + dummy_len;
            const int total_rows = h_rs[n_seqs];
            const int canary_slot = 63;

            std::vector<std::vector<__half>> h_init(kMaxSlots);
            for (int s : h_ss) {
                if (s < 0) continue;
                h_init[s].resize(static_cast<size_t>(C) * 9);
                for (auto& v : h_init[s]) v = __float2half_rn(rand_sym(rng, 0.5f));
                CHECK_CUDA(cudaMemcpy(slot_ptrs[s], h_init[s].data(), ple_bytes, cudaMemcpyHostToDevice));
            }
            std::vector<uint8_t> canary_before(ple_bytes);
            CHECK_CUDA(cudaMemcpy(canary_before.data(), slot_ptrs[canary_slot], ple_bytes, cudaMemcpyDeviceToHost));

            const size_t tot_elems = static_cast<size_t>(total_rows) * C;
            std::vector<float> h_gated(tot_elems);
            std::vector<__half> h_norm(tot_elems);
            std::vector<__nv_bfloat16> h_x0(tot_elems);
            for (size_t i = 0; i < tot_elems; ++i) {
                h_gated[i] = rand_sym(rng, 0.4f);
                h_norm[i]  = __float2half_rn(rand_sym(rng, 0.5f));
                h_x0[i]    = __float2bfloat16_rn(rand_sym(rng, 0.6f));
            }

            int32_t *d_ss = nullptr, *d_rs = nullptr;
            float* d_gated = nullptr;
            __half *d_norm = nullptr, *d_solo_st = nullptr;
            __nv_bfloat16 *d_x = nullptr, *d_solo_x = nullptr;
            CHECK_CUDA(cudaMalloc(&d_ss, static_cast<size_t>(n_seqs) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_rs, static_cast<size_t>(n_seqs + 1) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_gated, tot_elems * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_norm, tot_elems * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_x, tot_elems * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_st, ple_bytes));
            CHECK_CUDA(cudaMalloc(&d_solo_x, tot_elems * sizeof(__nv_bfloat16)));

            CHECK_CUDA(cudaMemcpy(d_ss, h_ss.data(), static_cast<size_t>(n_seqs) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rs, h_rs.data(), static_cast<size_t>(n_seqs + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_gated, h_gated.data(), tot_elems * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_norm, h_norm.data(), tot_elems * sizeof(__half), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_x, h_x0.data(), tot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_solo_x, h_x0.data(), tot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            fb::launch_fn_batch_ple_dilated_conv_varlen(d_gated, d_norm, sdesc, d_w, d_x, d_ss, d_rs, n_seqs, C);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> got_x(tot_elems);
            CHECK_CUDA(cudaMemcpy(got_x.data(), d_x, tot_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            std::vector<uint8_t> canary_after(ple_bytes);
            CHECK_CUDA(cudaMemcpy(canary_after.data(), slot_ptrs[canary_slot], ple_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(canary_before, canary_after) == 0, "PLE varlen (%s) mutated canary slot", cfg.tag);

            // Dummy sequence rows untouched
            const DiffMetrics ddum = compare_bf16(
                got_x.data() + static_cast<size_t>(h_rs[n_real]) * C,
                h_x0.data() + static_cast<size_t>(h_rs[n_real]) * C,
                static_cast<size_t>(dummy_len) * C);
            CHECK(ddum.diff_bits == 0, "PLE varlen (%s) dummy seq rows mutated!", cfg.tag);

            for (int q = 0; q < n_real; ++q) {
                const int s  = h_ss[q];
                const int t0 = h_rs[q];
                const int L  = h_rs[q + 1] - t0;
                CHECK_CUDA(cudaMemcpy(d_solo_st, h_init[s].data(), ple_bytes, cudaMemcpyHostToDevice));
                solo_ple_dilated_conv_ref_kernel<<<(C + 255) / 256, 256>>>(
                    d_solo_x + static_cast<size_t>(t0) * C,
                    d_gated  + static_cast<size_t>(t0) * C,
                    d_norm   + static_cast<size_t>(t0) * C,
                    d_w, d_solo_st, L, C);
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> ref_x(static_cast<size_t>(L) * C);
                std::vector<__half> ref_st(static_cast<size_t>(C) * 9), got_st(static_cast<size_t>(C) * 9);
                CHECK_CUDA(cudaMemcpy(ref_x.data(), d_solo_x + static_cast<size_t>(t0) * C, ref_x.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_st.data(), d_solo_st, ple_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_st.data(), slot_ptrs[s], ple_bytes, cudaMemcpyDeviceToHost));

                const DiffMetrics dx = compare_bf16(got_x.data() + static_cast<size_t>(t0) * C, ref_x.data(), ref_x.size());
                const DiffMetrics ds = compare_fp16(got_st.data(), ref_st.data(), ref_st.size());
                CHECK(dx.n_nan_inf == 0 && dx.gt_1ulp == 0 && ds.diff_bits == 0,
                      "PLE varlen mismatch (%s q=%d L=%d): gt1ulp=%d st_bits=%zu",
                      cfg.tag, q, L, dx.gt_1ulp, ds.diff_bits);
            }

            CHECK_CUDA(cudaFree(d_ss));
            CHECK_CUDA(cudaFree(d_rs));
            CHECK_CUDA(cudaFree(d_gated));
            CHECK_CUDA(cudaFree(d_norm));
            CHECK_CUDA(cudaFree(d_x));
            CHECK_CUDA(cudaFree(d_solo_st));
            CHECK_CUDA(cudaFree(d_solo_x));
            std::printf("  [PASS] PLE varlen (%-11s T=512 ragged + dummy): <=1-ULP X, 0-bit state, canary=0B\n", cfg.tag);
        }

        for (int s = 0; s < kMaxSlots; ++s) slab.release_slot(s);
        CHECK(slab.trim_unused_tail(), "PLE slab.trim_unused_tail failed");
        CHECK_CUDA(cudaFree(d_w));
        CHECK_CUDA(cudaFree(d_slot0_alias));
    }
}

// ============================================================================
// SUITE 2 — Batched GDN Conv (Time-Major `[3, C_qkv]`) + Recurrence (125B & Mini)
// ============================================================================
static void run_suite2_gdn_parity() {
    std::printf("\n=== [SUITE 2] Batched GDN Time-Major Conv + Recurrence Parity (125B & Mini) ===\n");
    constexpr int kD         = 128;
    constexpr int kGdnLayers = 2;
    constexpr int kTestLayer = 1; // verify non-zero layer stride

    struct GdnCfg {
        int Hk;
        int Hv;
        float q_scale;
        int max_slots;
        const char* tag;
    };
    const GdnCfg cfgs[] = {
        {2,  6,  1.0f,                      64, "mini Hk=2,Hv=6,qs=1.0"},
        {16, 48, fb::kFnBatchGdnDefaultQScale, 32, "125B Hk=16,Hv=48,qs=1/sqrt(128)"},
    };

    for (const auto& gc : cfgs) {
        const int Hk    = gc.Hk;
        const int Hv    = gc.Hv;
        const int Ck    = Hk * kD;
        const int Cv    = Hv * kD;
        const int Cqkv  = 2 * Ck + Cv;
        const int max_s = gc.max_slots;

        const size_t gdn_s_layer_bytes    = static_cast<size_t>(Hv) * kD * kD * sizeof(float);
        const size_t gdn_conv_layer_bytes = 3ULL * static_cast<size_t>(Cqkv) * sizeof(__nv_bfloat16); // TIME-MAJOR [3, C_qkv]!
        const size_t off_gdn_S            = 0;
        const size_t off_gdn_conv         = static_cast<size_t>(kGdnLayers) * gdn_s_layer_bytes;
        const size_t slot_bytes           = optc::paged_kv_align_up(off_gdn_conv + static_cast<size_t>(kGdnLayers) * gdn_conv_layer_bytes);

        uint8_t* d_slot0_alias = nullptr;
        CHECK_CUDA(cudaMalloc(&d_slot0_alias, slot_bytes));

        optc::LazySlotStateSlab slab;
        optc::SlotStateSlabConfig scfg{};
        scfg.max_slots        = max_s;
        scfg.slot_bytes       = slot_bytes;
        scfg.solo_slot0_alias = d_slot0_alias;
        CHECK(slab.init(scfg), "GDN slab init(%s) failed: %s", gc.tag, slab.last_error().c_str());

        std::vector<void*> slot_ptrs(max_s, nullptr);
        for (int s = 0; s < max_s; ++s) {
            CHECK(slab.acquire_slot(s, slot_ptrs[s], false), "GDN acquire_slot(%d) failed", s);
        }
        CHECK(slot_ptrs[0] == d_slot0_alias, "GDN Slot[0] zero-copy alias mismatch");
        CHECK(slab.sync_slot_ptrs_to_device(), "GDN sync_slot_ptrs_to_device failed");

        fb::FlashNextBatchStateSlabDesc sdesc{};
        sdesc.d_slot_ptrs          = slab.d_slot_ptrs();
        sdesc.off_gdn_S            = off_gdn_S;
        sdesc.gdn_s_layer_bytes    = gdn_s_layer_bytes;
        sdesc.off_gdn_conv         = off_gdn_conv;
        sdesc.gdn_conv_layer_bytes = gdn_conv_layer_bytes;
        sdesc.n_gdn_layers         = kGdnLayers;
        sdesc.max_slots            = max_s;

        uint32_t rng = 0x20261225u ^ static_cast<uint32_t>(Hv * 97);
        std::vector<__nv_bfloat16> h_conv_w(static_cast<size_t>(Cqkv) * 4);
        for (auto& v : h_conv_w) v = __float2bfloat16_rn(rand_sym(rng, 0.30f));
        std::vector<float> h_norm_w(kD), h_A_log(Hv), h_dt_bias(Hv);
        for (int d = 0; d < kD; ++d) h_norm_w[d] = 0.85f + 0.30f * std::sin(static_cast<float>(d) * 0.13f);
        for (int h = 0; h < Hv; ++h) {
            h_A_log[h]   = -1.2f + 0.8f * rand_uniform(rng);
            h_dt_bias[h] = -0.3f + 0.6f * rand_uniform(rng);
        }

        __nv_bfloat16* d_conv_w = nullptr;
        float *d_norm_w = nullptr, *d_A_log = nullptr, *d_dt_bias = nullptr;
        CHECK_CUDA(cudaMalloc(&d_conv_w, h_conv_w.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_norm_w, kD * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_A_log, Hv * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dt_bias, Hv * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_conv_w, h_conv_w.data(), h_conv_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_norm_w, h_norm_w.data(), kD * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_A_log, h_A_log.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dt_bias, h_dt_bias.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));

        // --- 2A. Batched Decode across buckets + dummy -1 + canary 0 B ---
        const std::vector<int> buckets = (max_s >= 64)
            ? std::vector<int>{1, 2, 8, 16, 32, 64}
            : std::vector<int>{1, 2, 8, 16, 32};

        for (int B : buckets) {
            const int n_steps = 3;
            const int n_real = (B == 1) ? 1 : ((B == 2) ? 1 : (B - (B / 4)));
            std::vector<int32_t> h_r2s(static_cast<size_t>(B), -1);
            std::vector<bool> used(max_s, false);
            for (int r = 0; r < n_real; ++r) {
                const int s = (r == 0) ? 0 : ((r * 3 + 2) % (max_s - 2)) + 1;
                if (!used[s]) { h_r2s[r] = s; used[s] = true; }
            }
            int canary_slot = -1;
            for (int s = max_s - 1; s >= 1; --s) {
                if (!used[s]) { canary_slot = s; break; }
            }
            CHECK(canary_slot >= 0, "No GDN canary slot");

            std::vector<std::vector<float>> h_init_S(max_s);
            std::vector<std::vector<__nv_bfloat16>> h_init_conv(max_s);
            auto init_slot = [&](int s) {
                h_init_S[s].resize(static_cast<size_t>(Hv) * kD * kD);
                h_init_conv[s].resize(3ULL * static_cast<size_t>(Cqkv));
                for (auto& v : h_init_S[s]) v = rand_sym(rng, 0.04f);
                for (auto& v : h_init_conv[s]) v = __float2bfloat16_rn(rand_sym(rng, 0.25f));
                uint8_t* base = static_cast<uint8_t*>(slot_ptrs[s]);
                CHECK_CUDA(cudaMemset(base, 0x5A, slot_bytes));
                CHECK_CUDA(cudaMemcpy(base + off_gdn_S + kTestLayer * gdn_s_layer_bytes,
                                      h_init_S[s].data(), gdn_s_layer_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(base + off_gdn_conv + kTestLayer * gdn_conv_layer_bytes,
                                      h_init_conv[s].data(), gdn_conv_layer_bytes, cudaMemcpyHostToDevice));
            };
            for (int r = 0; r < B; ++r) if (h_r2s[r] >= 0) init_slot(h_r2s[r]);
            init_slot(canary_slot);

            std::vector<uint8_t> canary_before(slot_bytes);
            CHECK_CUDA(cudaMemcpy(canary_before.data(), slot_ptrs[canary_slot], slot_bytes, cudaMemcpyDeviceToHost));
            std::vector<uint8_t> slot0_l0_before(gdn_s_layer_bytes);
            CHECK_CUDA(cudaMemcpy(slot0_l0_before.data(), slot_ptrs[0], gdn_s_layer_bytes, cudaMemcpyDeviceToHost));

            int32_t* d_r2s = nullptr;
            __half *d_qkv_raw = nullptr, *d_Z = nullptr, *d_Y = nullptr, *d_a_raw = nullptr, *d_b_raw = nullptr;
            __nv_bfloat16 *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
            float *d_decay = nullptr, *d_beta = nullptr;
            CHECK_CUDA(cudaMalloc(&d_r2s, static_cast<size_t>(B) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_qkv_raw, static_cast<size_t>(B) * Cqkv * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_Z, static_cast<size_t>(B) * Cv * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_Y, static_cast<size_t>(B) * Cv * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_a_raw, static_cast<size_t>(B) * Hv * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_b_raw, static_cast<size_t>(B) * Hv * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_Q, static_cast<size_t>(B) * Ck * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_K, static_cast<size_t>(B) * Ck * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_V, static_cast<size_t>(B) * Cv * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_decay, static_cast<size_t>(B) * Hv * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_beta, static_cast<size_t>(B) * Hv * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_r2s, h_r2s.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice));

            std::vector<std::vector<__half>> h_qkv(n_steps), h_Z(n_steps), h_a(n_steps), h_b(n_steps), h_Y_got(n_steps);
            for (int st = 0; st < n_steps; ++st) {
                h_qkv[st].resize(static_cast<size_t>(B) * Cqkv);
                h_Z[st].resize(static_cast<size_t>(B) * Cv);
                h_a[st].resize(static_cast<size_t>(B) * Hv);
                h_b[st].resize(static_cast<size_t>(B) * Hv);
                h_Y_got[st].resize(static_cast<size_t>(B) * Cv);
                for (auto& v : h_qkv[st]) v = __float2half_rn(rand_sym(rng, 0.25f));
                for (auto& v : h_Z[st])   v = __float2half_rn(rand_sym(rng, 0.60f));
                for (auto& v : h_a[st])   v = __float2half_rn(rand_sym(rng, 0.50f));
                for (auto& v : h_b[st])   v = __float2half_rn(rand_sym(rng, 0.50f));

                CHECK_CUDA(cudaMemcpy(d_qkv_raw, h_qkv[st].data(), h_qkv[st].size() * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_Z, h_Z[st].data(), h_Z[st].size() * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_a_raw, h_a[st].data(), h_a[st].size() * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_b_raw, h_b[st].data(), h_b[st].size() * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_Y, 0x3C, static_cast<size_t>(B) * Cv * sizeof(__half)));

                fl::gdn_ab_gate(d_a_raw, d_b_raw, d_A_log, d_dt_bias, d_decay, d_beta, B, Hv, nullptr);
                fb::launch_fn_batch_gdn_conv_silu_l2norm_decode(
                    d_qkv_raw, sdesc, kTestLayer, d_conv_w, d_Q, d_K, d_V, d_r2s, B, Hk, Hv, gc.q_scale, kEps);
                fb::launch_fn_batch_gdn_decode_step(
                    sdesc, kTestLayer, d_Q, d_K, d_V, d_Z, d_decay, d_beta, d_norm_w, d_Y, d_r2s, B, Hk, Hv, kEps);
                CHECK_CUDA(cudaMemcpy(h_Y_got[st].data(), d_Y, h_Y_got[st].size() * sizeof(__half), cudaMemcpyDeviceToHost));
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint8_t> canary_after(slot_bytes), slot0_l0_after(gdn_s_layer_bytes);
            CHECK_CUDA(cudaMemcpy(canary_after.data(), slot_ptrs[canary_slot], slot_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(slot0_l0_after.data(), slot_ptrs[0], gdn_s_layer_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(canary_before, canary_after) == 0,
                  "GDN decode (%s B=%d) mutated canary slot %d", gc.tag, B, canary_slot);
            CHECK(count_byte_diffs(slot0_l0_before, slot0_l0_after) == 0,
                  "GDN decode (%s B=%d) mutated Slot[0] layer 0", gc.tag, B);

            // Dummy rows must be zeroed
            for (int r = 0; r < B; ++r) {
                if (h_r2s[r] >= 0) continue;
                for (int c = 0; c < Cv; ++c) {
                    CHECK(fp16_bits(h_Y_got[n_steps - 1][static_cast<size_t>(r) * Cv + c]) == 0u,
                          "GDN decode (%s B=%d) dummy row %d not zeroed!", gc.tag, B, r);
                }
            }

            // Cross-check active rows (always including Slot[0]) against solo `fn_launch::gdn_*`
            float *d_solo_S = nullptr, *d_solo_dec = nullptr, *d_solo_bet = nullptr, *d_solo_Yraw = nullptr;
            __nv_bfloat16 *d_solo_cs = nullptr, *d_solo_Q = nullptr, *d_solo_K = nullptr, *d_solo_V = nullptr;
            __half *d_solo_qkv = nullptr, *d_solo_Z = nullptr, *d_solo_Y = nullptr, *d_solo_a = nullptr, *d_solo_b = nullptr;
            void* d_t1_ws = nullptr;
            CHECK_CUDA(cudaMalloc(&d_solo_S, gdn_s_layer_bytes));
            CHECK_CUDA(cudaMalloc(&d_solo_cs, gdn_conv_layer_bytes));
            CHECK_CUDA(cudaMalloc(&d_solo_qkv, static_cast<size_t>(n_steps) * Cqkv * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_solo_Z, static_cast<size_t>(n_steps) * Cv * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_solo_a, static_cast<size_t>(n_steps) * Hv * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_solo_b, static_cast<size_t>(n_steps) * Hv * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_solo_Q, static_cast<size_t>(n_steps) * Ck * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_K, static_cast<size_t>(n_steps) * Ck * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_V, static_cast<size_t>(n_steps) * Cv * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_dec, static_cast<size_t>(n_steps) * Hv * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_solo_bet, static_cast<size_t>(n_steps) * Hv * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_solo_Yraw, static_cast<size_t>(n_steps) * Cv * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_solo_Y, static_cast<size_t>(n_steps) * Cv * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_t1_ws, std::max<size_t>(256, fl::gdn_t1_workspace_bytes(Hk, Hv, kD))));

            float worst_y = 0.0f, worst_s = 0.0f;
            size_t total_cs_diffs = 0;
            int checked = 0;
            for (int r = 0; r < B; ++r) {
                const int s = h_r2s[r];
                if (s < 0) continue;
                if (checked >= 3 && r != B - 1) continue;
                ++checked;

                std::vector<__half> sq(static_cast<size_t>(n_steps) * Cqkv), sz(static_cast<size_t>(n_steps) * Cv);
                std::vector<__half> sa(static_cast<size_t>(n_steps) * Hv),   sb(static_cast<size_t>(n_steps) * Hv);
                for (int st = 0; st < n_steps; ++st) {
                    std::memcpy(sq.data() + static_cast<size_t>(st) * Cqkv, h_qkv[st].data() + static_cast<size_t>(r) * Cqkv, Cqkv * sizeof(__half));
                    std::memcpy(sz.data() + static_cast<size_t>(st) * Cv,   h_Z[st].data()   + static_cast<size_t>(r) * Cv,   Cv   * sizeof(__half));
                    std::memcpy(sa.data() + static_cast<size_t>(st) * Hv,   h_a[st].data()   + static_cast<size_t>(r) * Hv,   Hv   * sizeof(__half));
                    std::memcpy(sb.data() + static_cast<size_t>(st) * Hv,   h_b[st].data()   + static_cast<size_t>(r) * Hv,   Hv   * sizeof(__half));
                }
                CHECK_CUDA(cudaMemcpy(d_solo_S, h_init_S[s].data(), gdn_s_layer_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_cs, h_init_conv[s].data(), gdn_conv_layer_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_qkv, sq.data(), sq.size() * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_Z, sz.data(), sz.size() * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_a, sa.data(), sa.size() * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_b, sb.data(), sb.size() * sizeof(__half), cudaMemcpyHostToDevice));

                if (r == 0 && Hk == 16 && Hv == 48) {
                    // Cross-check Slot[0] against solo fused T=1 kernel on 125B!
                    for (int st = 0; st < n_steps; ++st) {
                        CHECK_CUDA(fl::gdn_decode_fused_t1(
                            d_solo_qkv + static_cast<size_t>(st) * Cqkv, d_conv_w, d_solo_cs,
                            d_solo_a + static_cast<size_t>(st) * Hv, d_solo_b + static_cast<size_t>(st) * Hv,
                            d_A_log, d_dt_bias, d_solo_Z + static_cast<size_t>(st) * Cv,
                            d_norm_w, d_solo_S, d_solo_Y + static_cast<size_t>(st) * Cv,
                            d_t1_ws, true, Hk, Hv, gc.q_scale, kEps, nullptr));
                    }
                } else {
                    for (int st = 0; st < n_steps; ++st) {
                        fl::gdn_ab_gate(
                            d_solo_a + static_cast<size_t>(st) * Hv,
                            d_solo_b + static_cast<size_t>(st) * Hv,
                            d_A_log, d_dt_bias,
                            d_solo_dec + static_cast<size_t>(st) * Hv,
                            d_solo_bet + static_cast<size_t>(st) * Hv,
                            1, Hv, nullptr);
                        CHECK_CUDA(fl::gdn_conv1d_silu_qkv_l2norm(
                            d_solo_qkv + static_cast<size_t>(st) * Cqkv,
                            d_conv_w, d_solo_cs,
                            d_solo_Q + static_cast<size_t>(st) * Ck,
                            d_solo_K + static_cast<size_t>(st) * Ck,
                            d_solo_V + static_cast<size_t>(st) * Cv,
                            1, true, Hk, Hv, gc.q_scale, nullptr, nullptr));
                        fl::gdn_step_splitdv(
                            d_solo_S,
                            d_solo_Q + static_cast<size_t>(st) * Ck,
                            d_solo_K + static_cast<size_t>(st) * Ck,
                            d_solo_V + static_cast<size_t>(st) * Cv,
                            d_solo_dec + static_cast<size_t>(st) * Hv,
                            d_solo_bet + static_cast<size_t>(st) * Hv,
                            d_solo_Yraw + static_cast<size_t>(st) * Cv,
                            1, Hk, Hv, true, nullptr);
                        fl::gdn_norm_sigmoid_gate(
                            d_solo_Yraw + static_cast<size_t>(st) * Cv,
                            d_solo_Z + static_cast<size_t>(st) * Cv,
                            d_norm_w,
                            d_solo_Y + static_cast<size_t>(st) * Cv,
                            1, Hv, kEps, nullptr);
                    }
                }
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__half> ref_Y(static_cast<size_t>(n_steps) * Cv);
                std::vector<float> ref_S(static_cast<size_t>(Hv) * kD * kD), got_S(static_cast<size_t>(Hv) * kD * kD);
                std::vector<__nv_bfloat16> ref_cs(3ULL * Cqkv), got_cs(3ULL * Cqkv);
                CHECK_CUDA(cudaMemcpy(ref_Y.data(), d_solo_Y, ref_Y.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_S.data(), d_solo_S, gdn_s_layer_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_cs.data(), d_solo_cs, gdn_conv_layer_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_S.data(),
                                      static_cast<const uint8_t*>(slot_ptrs[s]) + off_gdn_S + kTestLayer * gdn_s_layer_bytes,
                                      gdn_s_layer_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_cs.data(),
                                      static_cast<const uint8_t*>(slot_ptrs[s]) + off_gdn_conv + kTestLayer * gdn_conv_layer_bytes,
                                      gdn_conv_layer_bytes, cudaMemcpyDeviceToHost));

                for (int st = 0; st < n_steps; ++st) {
                    const DiffMetrics dy = compare_fp16(
                        h_Y_got[st].data() + static_cast<size_t>(r) * Cv,
                        ref_Y.data() + static_cast<size_t>(st) * Cv, Cv);
                    worst_y = std::max(worst_y, dy.max_abs);
                    CHECK(dy.n_nan_inf == 0 && dy.max_abs < 2e-3f && dy.cos_sim > 0.9999,
                          "GDN decode Y mismatch (%s B=%d r=%d st=%d): max_abs=%.3e cos=%.7f",
                          gc.tag, B, r, st, dy.max_abs, dy.cos_sim);
                }
                const DiffMetrics ds = compare_f32(got_S.data(), ref_S.data(), ref_S.size());
                worst_s = std::max(worst_s, ds.max_abs);
                CHECK(ds.n_nan_inf == 0 && ds.max_abs < 5e-4f,
                      "GDN decode S mismatch (%s B=%d slot=%d): max_abs=%.3e", gc.tag, B, s, ds.max_abs);
                const DiffMetrics dcs = compare_bf16(got_cs.data(), ref_cs.data(), ref_cs.size());
                total_cs_diffs += dcs.diff_bits;
                CHECK(dcs.diff_bits == 0,
                      "GDN decode time-major conv_state diff (%s B=%d slot=%d): diff_bits=%zu",
                      gc.tag, B, s, dcs.diff_bits);
            }

            CHECK_CUDA(cudaFree(d_r2s));
            CHECK_CUDA(cudaFree(d_qkv_raw));
            CHECK_CUDA(cudaFree(d_Z));
            CHECK_CUDA(cudaFree(d_Y));
            CHECK_CUDA(cudaFree(d_a_raw));
            CHECK_CUDA(cudaFree(d_b_raw));
            CHECK_CUDA(cudaFree(d_Q));
            CHECK_CUDA(cudaFree(d_K));
            CHECK_CUDA(cudaFree(d_V));
            CHECK_CUDA(cudaFree(d_decay));
            CHECK_CUDA(cudaFree(d_beta));
            CHECK_CUDA(cudaFree(d_solo_S));
            CHECK_CUDA(cudaFree(d_solo_cs));
            CHECK_CUDA(cudaFree(d_solo_qkv));
            CHECK_CUDA(cudaFree(d_solo_Z));
            CHECK_CUDA(cudaFree(d_solo_a));
            CHECK_CUDA(cudaFree(d_solo_b));
            CHECK_CUDA(cudaFree(d_solo_Q));
            CHECK_CUDA(cudaFree(d_solo_K));
            CHECK_CUDA(cudaFree(d_solo_V));
            CHECK_CUDA(cudaFree(d_solo_dec));
            CHECK_CUDA(cudaFree(d_solo_bet));
            CHECK_CUDA(cudaFree(d_solo_Yraw));
            CHECK_CUDA(cudaFree(d_solo_Y));
            CHECK_CUDA(cudaFree(d_t1_ws));

            std::printf("  [PASS] GDN decode (%-31s B=%2d): max_Y=%.3e max_S=%.3e cs_bits=%zu canary=0B\n",
                        gc.tag, B, worst_y, worst_s, total_cs_diffs);
        }

        // --- 2B. Batched Varlen Prefill (ragged lengths summing to 512 + dummy sequence -1) ---
        {
            const std::vector<int> seq_lens = (max_s >= 64)
                ? std::vector<int>{1, 5, 17, 33, 64, 80, 128, 184}
                : std::vector<int>{1, 7, 32, 64, 128, 280};
            const int n_real = static_cast<int>(seq_lens.size());
            const int n_seqs = n_real + 1;
            const int dummy_len = 9;
            std::vector<int32_t> h_ss(n_seqs, -1);
            for (int q = 0; q < n_real; ++q) h_ss[q] = (q == 0) ? 0 : (q * 3 + 1);
            std::vector<int32_t> h_rs(n_seqs + 1, 0);
            for (int q = 0; q < n_real; ++q) h_rs[q + 1] = h_rs[q] + seq_lens[q];
            h_rs[n_seqs] = h_rs[n_real] + dummy_len;
            const int total_rows = h_rs[n_seqs];
            const int canary_slot = max_s - 1;

            std::vector<std::vector<float>> h_init_S(max_s);
            std::vector<std::vector<__nv_bfloat16>> h_init_cs(max_s);
            auto init_slot = [&](int s) {
                h_init_S[s].resize(static_cast<size_t>(Hv) * kD * kD);
                h_init_cs[s].resize(3ULL * Cqkv);
                for (auto& v : h_init_S[s]) v = rand_sym(rng, 0.04f);
                for (auto& v : h_init_cs[s]) v = __float2bfloat16_rn(rand_sym(rng, 0.25f));
                uint8_t* base = static_cast<uint8_t*>(slot_ptrs[s]);
                CHECK_CUDA(cudaMemcpy(base + off_gdn_S + kTestLayer * gdn_s_layer_bytes,
                                      h_init_S[s].data(), gdn_s_layer_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(base + off_gdn_conv + kTestLayer * gdn_conv_layer_bytes,
                                      h_init_cs[s].data(), gdn_conv_layer_bytes, cudaMemcpyHostToDevice));
            };
            for (int s : h_ss) if (s >= 0) init_slot(s);
            init_slot(canary_slot);

            std::vector<uint8_t> canary_before(slot_bytes);
            CHECK_CUDA(cudaMemcpy(canary_before.data(), slot_ptrs[canary_slot], slot_bytes, cudaMemcpyDeviceToHost));

            std::vector<__half> h_qkv(static_cast<size_t>(total_rows) * Cqkv);
            std::vector<__half> h_Z(static_cast<size_t>(total_rows) * Cv);
            std::vector<__half> h_a(static_cast<size_t>(total_rows) * Hv);
            std::vector<__half> h_b(static_cast<size_t>(total_rows) * Hv);
            for (auto& v : h_qkv) v = __float2half_rn(rand_sym(rng, 0.22f));
            for (auto& v : h_Z)   v = __float2half_rn(rand_sym(rng, 0.60f));
            for (auto& v : h_a)   v = __float2half_rn(rand_sym(rng, 0.45f));
            for (auto& v : h_b)   v = __float2half_rn(rand_sym(rng, 0.45f));

            int32_t *d_ss = nullptr, *d_rs = nullptr;
            __half *d_qkv = nullptr, *d_Z = nullptr, *d_Y = nullptr, *d_a = nullptr, *d_b = nullptr;
            __nv_bfloat16 *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
            float *d_dec = nullptr, *d_bet = nullptr;
            CHECK_CUDA(cudaMalloc(&d_ss, static_cast<size_t>(n_seqs) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_rs, static_cast<size_t>(n_seqs + 1) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_Z, h_Z.size() * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_Y, h_Z.size() * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_b, h_b.size() * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_Q, static_cast<size_t>(total_rows) * Ck * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_K, static_cast<size_t>(total_rows) * Ck * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_V, static_cast<size_t>(total_rows) * Cv * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_dec, static_cast<size_t>(total_rows) * Hv * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_bet, static_cast<size_t>(total_rows) * Hv * sizeof(float)));

            CHECK_CUDA(cudaMemcpy(d_ss, h_ss.data(), static_cast<size_t>(n_seqs) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rs, h_rs.data(), static_cast<size_t>(n_seqs + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_Z, h_Z.data(), h_Z.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(d_Y, 0x3C, h_Z.size() * sizeof(__half)));

            fl::gdn_ab_gate(d_a, d_b, d_A_log, d_dt_bias, d_dec, d_bet, total_rows, Hv, nullptr);
            fb::launch_fn_batch_gdn_conv_silu_l2norm_varlen(
                d_qkv, sdesc, kTestLayer, d_conv_w, d_Q, d_K, d_V, d_ss, d_rs, n_seqs, Hk, Hv, gc.q_scale, kEps);
            fb::launch_fn_batch_gdn_varlen_prefill(
                sdesc, kTestLayer, d_Q, d_K, d_V, d_Z, d_dec, d_bet, d_norm_w, d_Y, d_ss, d_rs, n_seqs, Hk, Hv, kEps);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__half> got_Y(h_Z.size());
            CHECK_CUDA(cudaMemcpy(got_Y.data(), d_Y, got_Y.size() * sizeof(__half), cudaMemcpyDeviceToHost));

            std::vector<uint8_t> canary_after(slot_bytes);
            CHECK_CUDA(cudaMemcpy(canary_after.data(), slot_ptrs[canary_slot], slot_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(canary_before, canary_after) == 0, "GDN varlen (%s) mutated canary slot", gc.tag);
            for (int r = h_rs[n_real]; r < h_rs[n_seqs]; ++r) {
                for (int c = 0; c < Cv; ++c) {
                    CHECK(fp16_bits(got_Y[static_cast<size_t>(r) * Cv + c]) == 0u,
                          "GDN varlen (%s) dummy row %d not zeroed!", gc.tag, r);
                }
            }

            float *d_solo_S = nullptr, *d_sYraw = nullptr;
            __nv_bfloat16 *d_solo_cs = nullptr, *d_sQ = nullptr, *d_sK = nullptr, *d_sV = nullptr;
            __half* d_sY = nullptr;
            CHECK_CUDA(cudaMalloc(&d_solo_S, gdn_s_layer_bytes));
            CHECK_CUDA(cudaMalloc(&d_solo_cs, gdn_conv_layer_bytes));
            CHECK_CUDA(cudaMalloc(&d_sQ, 300ULL * Ck * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_sK, 300ULL * Ck * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_sV, 300ULL * Cv * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_sYraw, 300ULL * Cv * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_sY, 300ULL * Cv * sizeof(__half)));

            float worst_y = 0.0f, worst_s = 0.0f;
            for (int q = 0; q < n_real; ++q) {
                const int s  = h_ss[q];
                const int t0 = h_rs[q];
                const int L  = h_rs[q + 1] - t0;
                CHECK_CUDA(cudaMemcpy(d_solo_S, h_init_S[s].data(), gdn_s_layer_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_cs, h_init_cs[s].data(), gdn_conv_layer_bytes, cudaMemcpyHostToDevice));

                CHECK_CUDA(fl::gdn_conv1d_silu_qkv_l2norm(
                    d_qkv + static_cast<size_t>(t0) * Cqkv, d_conv_w, d_solo_cs,
                    d_sQ, d_sK, d_sV, L, true, Hk, Hv, gc.q_scale, nullptr, nullptr));
                fl::gdn_step_splitdv(d_solo_S, d_sQ, d_sK, d_sV,
                                     d_dec + static_cast<size_t>(t0) * Hv,
                                     d_bet + static_cast<size_t>(t0) * Hv,
                                     d_sYraw, L, Hk, Hv, true, nullptr);
                fl::gdn_norm_sigmoid_gate(d_sYraw, d_Z + static_cast<size_t>(t0) * Cv, d_norm_w, d_sY, L, Hv, kEps, nullptr);
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__half> ref_Y(static_cast<size_t>(L) * Cv);
                std::vector<float> ref_S(static_cast<size_t>(Hv) * kD * kD), got_S(static_cast<size_t>(Hv) * kD * kD);
                std::vector<__nv_bfloat16> ref_cs(3ULL * Cqkv), got_cs(3ULL * Cqkv);
                CHECK_CUDA(cudaMemcpy(ref_Y.data(), d_sY, ref_Y.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_S.data(), d_solo_S, gdn_s_layer_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_cs.data(), d_solo_cs, gdn_conv_layer_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_S.data(),
                                      static_cast<const uint8_t*>(slot_ptrs[s]) + off_gdn_S + kTestLayer * gdn_s_layer_bytes,
                                      gdn_s_layer_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_cs.data(),
                                      static_cast<const uint8_t*>(slot_ptrs[s]) + off_gdn_conv + kTestLayer * gdn_conv_layer_bytes,
                                      gdn_conv_layer_bytes, cudaMemcpyDeviceToHost));

                const DiffMetrics dy = compare_fp16(got_Y.data() + static_cast<size_t>(t0) * Cv, ref_Y.data(), ref_Y.size());
                const DiffMetrics ds = compare_f32(got_S.data(), ref_S.data(), ref_S.size());
                const DiffMetrics dcs = compare_bf16(got_cs.data(), ref_cs.data(), ref_cs.size());
                worst_y = std::max(worst_y, dy.max_abs);
                worst_s = std::max(worst_s, ds.max_abs);
                CHECK(dy.n_nan_inf == 0 && dy.max_abs <= 5e-3f && dy.rel_l2 < 1e-3 && dy.cos_sim > 0.9999,
                      "GDN varlen Y mismatch (%s q=%d L=%d): max_abs=%.3e rel_l2=%.3e cos=%.7f",
                      gc.tag, q, L, dy.max_abs, dy.rel_l2, dy.cos_sim);
                CHECK(ds.n_nan_inf == 0 && ds.max_abs < 5e-4f,
                      "GDN varlen S mismatch (%s q=%d L=%d): max_abs=%.3e", gc.tag, q, L, ds.max_abs);
                CHECK(dcs.diff_bits == 0,
                      "GDN varlen conv_state diff (%s q=%d L=%d): diff_bits=%zu", gc.tag, q, L, dcs.diff_bits);
            }

            CHECK_CUDA(cudaFree(d_ss));
            CHECK_CUDA(cudaFree(d_rs));
            CHECK_CUDA(cudaFree(d_qkv));
            CHECK_CUDA(cudaFree(d_Z));
            CHECK_CUDA(cudaFree(d_Y));
            CHECK_CUDA(cudaFree(d_a));
            CHECK_CUDA(cudaFree(d_b));
            CHECK_CUDA(cudaFree(d_Q));
            CHECK_CUDA(cudaFree(d_K));
            CHECK_CUDA(cudaFree(d_V));
            CHECK_CUDA(cudaFree(d_dec));
            CHECK_CUDA(cudaFree(d_bet));
            CHECK_CUDA(cudaFree(d_solo_S));
            CHECK_CUDA(cudaFree(d_solo_cs));
            CHECK_CUDA(cudaFree(d_sQ));
            CHECK_CUDA(cudaFree(d_sK));
            CHECK_CUDA(cudaFree(d_sV));
            CHECK_CUDA(cudaFree(d_sYraw));
            CHECK_CUDA(cudaFree(d_sY));
            std::printf("  [PASS] GDN varlen (%-31s T=512 + dummy): max_Y=%.3e max_S=%.3e canary=0B\n",
                        gc.tag, worst_y, worst_s);
        }

        for (int s = 0; s < max_s; ++s) slab.release_slot(s);
        CHECK(slab.trim_unused_tail(), "GDN slab trim failed");
        CHECK_CUDA(cudaFree(d_conv_w));
        CHECK_CUDA(cudaFree(d_norm_w));
        CHECK_CUDA(cudaFree(d_A_log));
        CHECK_CUDA(cudaFree(d_dt_bias));
        CHECK_CUDA(cudaFree(d_slot0_alias));
    }
}

// ============================================================================
// SUITE 3 — QSA K4V4 Paged + Indexer + Self-Block Fixup (>2048 Single & 10+26) + gather_emit_hc4
// ============================================================================
static void run_suite3_qsa_k4v4_and_fixup() {
    std::printf("\n=== [SUITE 3] Batched QSA K4V4 Paged + Indexer + Self-Block Fixup + gather_emit_hc4 ===\n");
    constexpr int kNumQsaLayers = 2;
    constexpr int kTestQi       = 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kQsaD));
    uint32_t rng = 0x30304040u;

    std::vector<float> h_qn(kQsaD), h_kn(kQsaD), h_iqn(kIdxD), h_ikn(kIdxD);
    for (int d = 0; d < kQsaD; ++d) {
        h_qn[d] = 0.85f + 0.30f * std::sin(static_cast<float>(d) * 0.11f);
        h_kn[d] = 0.90f + 0.25f * std::cos(static_cast<float>(d) * 0.17f);
    }
    for (int d = 0; d < kIdxD; ++d) {
        h_iqn[d] = 0.90f + 0.25f * std::sin(static_cast<float>(d) * 0.19f);
        h_ikn[d] = 0.95f + 0.20f * std::cos(static_cast<float>(d) * 0.23f);
    }
    float *d_qn = nullptr, *d_kn = nullptr, *d_iqn = nullptr, *d_ikn = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qn, kQsaD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kn, kQsaD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_iqn, kIdxD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ikn, kIdxD * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_qn, h_qn.data(), kQsaD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kn, h_kn.data(), kQsaD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_iqn, h_iqn.data(), kIdxD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ikn, h_ikn.data(), kIdxD * sizeof(float), cudaMemcpyHostToDevice));

    // --- 3A. Paged K4V4 + Indexer across BOTH 125B (Hq=24,Hkv=2,GQA=12) AND Mini (Hq=4,Hkv=2,GQA=2) ---
    struct QsaGeom {
        int Hq, Hkv, idx_budget, sparse_len, dense_len, scores_stride;
        const char* tag;
    };
    const QsaGeom geoms[] = {
        {24, 2, 2048, 3072, 1029, 1024, "125B Hq=24,Hkv=2(GQA=12)"},
        {4,  2, 16,   64,   13,   64,   "mini Hq=4,Hkv=2(GQA=2)"},
    };

    for (const auto& gm : geoms) {
        constexpr int kMaxSlots     = 8;
        constexpr int kMaxPagesSlot = 8;
        constexpr int kTotalPages   = 32;
        constexpr int kChunk        = 512;
        const int Hq         = gm.Hq;
        const int Hkv        = gm.Hkv;
        const int B_budget   = gm.idx_budget / 4;
        const int sblk_str   = B_budget + 1;
        const int C_q        = Hq * kQsaD;
        const int C_kv       = Hkv * kQsaD;
        const int C_ix       = (kIdxH + 1) * kIdxD;
        const auto sb        = fn_qsa_k4v4_sub_bytes(Hkv);

        optc::VmmPagedBlockPool pool;
        optc::PagedKvPoolConfig pcfg{};
        pcfg.max_slots          = kMaxSlots;
        pcfg.max_pages_per_slot = kMaxPagesSlot;
        pcfg.total_pages        = kTotalPages;
        pcfg.page_tokens        = kPageTokens;
        pcfg.num_layers         = kNumQsaLayers;
        pcfg.num_sub_tensors    = 4;
        pcfg.sub_tensor_bytes   = sb;
        CHECK(pool.init(pcfg), "QSA pool init(%s) failed: %s", gm.tag, pool.last_error().c_str());

        const size_t idx_k_raw_layer_bytes = static_cast<size_t>(fb::kFnBatchIdxKRawRows) * kIdxD * sizeof(float); // 1536 B
        const size_t slab_slot_bytes = optc::paged_kv_align_up(static_cast<size_t>(kNumQsaLayers) * idx_k_raw_layer_bytes);
        optc::LazySlotStateSlab slab;
        optc::SlotStateSlabConfig scfg{};
        scfg.max_slots  = kMaxSlots;
        scfg.slot_bytes = slab_slot_bytes;
        CHECK(slab.init(scfg), "QSA slab init(%s) failed", gm.tag);
        for (int s = 0; s < kMaxSlots; ++s) {
            void* p = nullptr;
            CHECK(slab.acquire_slot(s, p, true), "QSA acquire_slot(%d) failed", s);
        }
        CHECK(slab.sync_slot_ptrs_to_device(), "QSA sync_slot_ptrs failed");

        // Shuffled non-identity pages across slots 0, 1, 2 + canary slot 5
        const int need_sp_pages = (gm.sparse_len + 1 + kPageTokens - 1) / kPageTokens;
        const int need_dn_pages = (gm.dense_len + 1 + kPageTokens - 1) / kPageTokens;
        std::vector<int32_t> tmp_p, p0, p1, p2, p5;
        CHECK(pool.alloc_pages_for_slot(7, 3, tmp_p), "alloc tmp pages failed");
        for (int rnd = 0; rnd < need_sp_pages; ++rnd) {
            if (rnd < 2) CHECK(pool.alloc_pages_for_slot(5, 1, p5), "alloc canary slot 5 failed");
            CHECK(pool.alloc_pages_for_slot(2, 1, p2), "alloc slot 2 failed");
            if (rnd == 0) pool.release_slot_pages(7, 0, false);
            if (rnd < need_dn_pages) CHECK(pool.alloc_pages_for_slot(1, 1, p1), "alloc slot 1 failed");
            CHECK(pool.alloc_pages_for_slot(0, 1, p0), "alloc slot 0 failed");
        }
        CHECK(pool.sync_all_block_tables_to_device(), "sync_all_block_tables failed");

        const fb::FlashNextBatchQsaKvDesc kv_desc = fb::to_fn_batch_qsa_kv_desc(pool.device_view());
        fb::FlashNextBatchStateSlabDesc sdesc{};
        sdesc.d_slot_ptrs           = slab.d_slot_ptrs();
        sdesc.off_idx_k_raw         = 0;
        sdesc.idx_k_raw_layer_bytes = idx_k_raw_layer_bytes;
        sdesc.n_qsa_layers          = kNumQsaLayers;
        sdesc.max_slots             = kMaxSlots;

        const size_t page_bytes = pool.stats().page_stride_bytes;
        CHECK_CUDA(cudaMemset(kv_desc.pool_base + static_cast<size_t>(p5[0]) * page_bytes, 0xA5, page_bytes));
        std::vector<uint8_t> canary_before(page_bytes);
        CHECK_CUDA(cudaMemcpy(canary_before.data(),
                              kv_desc.pool_base + static_cast<size_t>(p5[0]) * page_bytes,
                              page_bytes, cudaMemcpyDeviceToHost));

        // Buffers
        __half *d_QG = nullptr, *d_K = nullptr, *d_V = nullptr, *d_IX = nullptr;
        __nv_bfloat16 *d_Q = nullptr, *d_gate = nullptr, *d_Y_dec = nullptr, *d_Y_var = nullptr, *d_Y_intlv = nullptr;
        int32_t *d_stags = nullptr, *d_ptags = nullptr, *d_r2s = nullptr, *d_rpos = nullptr;
        int32_t *d_ss = nullptr, *d_rs = nullptr, *d_Qi8 = nullptr, *d_sblks = nullptr;
        float *d_Qsc = nullptr;
        __half* d_scores = nullptr;
        CHECK_CUDA(cudaMalloc(&d_QG, static_cast<size_t>(kChunk) * 2 * C_q * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_K, static_cast<size_t>(kChunk) * C_kv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_V, static_cast<size_t>(kChunk) * C_kv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_IX, static_cast<size_t>(kChunk) * C_ix * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_Q, static_cast<size_t>(kChunk) * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_gate, static_cast<size_t>(kChunk) * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y_dec, 8ULL * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y_var, 8ULL * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y_intlv, 8ULL * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_stags, kChunk * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ptags, kChunk * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_r2s, kChunk * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_rpos, kChunk * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ss, 16 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_rs, 17 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Qi8, static_cast<size_t>(kChunk) * kIdxH * (kIdxD / 4) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Qsc, static_cast<size_t>(kChunk) * kIdxH * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_scores, 8ULL * gm.scores_stride * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_sblks, 8ULL * sblk_str * sizeof(int32_t)));

        const size_t split_bytes = fb::fn_batch_qsa_split_scratch_bytes(8, Hq, 8);
        void* d_split = nullptr;
        CHECK_CUDA(cudaMalloc(&d_split, std::max<size_t>(256, split_bytes)));

        // Solo reference storage for slot 0 (sparse) and slot 1 (dense)
        constexpr int kRawRingCap  = 4096;
        constexpr int kRawRingMask = kRawRingCap - 1;
        uint8_t* d_solo_kvq[2]{};
        float*   d_solo_sc[2]{};
        int32_t* d_solo_iki8[2]{};
        float*   d_solo_iksc[2]{};
        float*   d_solo_ikraw[2]{};
        __nv_bfloat16 *d_solo_Kbf = nullptr, *d_solo_Vbf = nullptr, *d_solo_Qtmp = nullptr, *d_solo_Gtmp = nullptr;
        CHECK_CUDA(cudaMalloc(&d_solo_Kbf, static_cast<size_t>(kChunk) * C_kv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_solo_Vbf, static_cast<size_t>(kChunk) * C_kv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_solo_Qtmp, static_cast<size_t>(kChunk) * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_solo_Gtmp, static_cast<size_t>(kChunk) * C_q * sizeof(__nv_bfloat16)));

        int32_t* d_solo_pt = nullptr;
        std::vector<int32_t> h_id_pt(kMaxPagesSlot);
        std::iota(h_id_pt.begin(), h_id_pt.end(), 0);
        CHECK_CUDA(cudaMalloc(&d_solo_pt, kMaxPagesSlot * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_solo_pt, h_id_pt.data(), kMaxPagesSlot * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int si = 0; si < 2; ++si) {
            CHECK_CUDA(cudaMalloc(&d_solo_kvq[si], static_cast<size_t>(kMaxPagesSlot) * sb[0]));
            CHECK_CUDA(cudaMalloc(&d_solo_sc[si], static_cast<size_t>(kMaxPagesSlot) * sb[1]));
            CHECK_CUDA(cudaMalloc(&d_solo_iki8[si], static_cast<size_t>(kMaxPagesSlot) * sb[2]));
            CHECK_CUDA(cudaMalloc(&d_solo_iksc[si], static_cast<size_t>(kMaxPagesSlot) * sb[3]));
            CHECK_CUDA(cudaMalloc(&d_solo_ikraw[si], static_cast<size_t>(kRawRingCap) * kIdxD * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_solo_kvq[si], 0, static_cast<size_t>(kMaxPagesSlot) * sb[0]));
            CHECK_CUDA(cudaMemset(d_solo_sc[si], 0, static_cast<size_t>(kMaxPagesSlot) * sb[1]));
            CHECK_CUDA(cudaMemset(d_solo_iki8[si], 0, static_cast<size_t>(kMaxPagesSlot) * sb[2]));
            CHECK_CUDA(cudaMemset(d_solo_iksc[si], 0, static_cast<size_t>(kMaxPagesSlot) * sb[3]));
            CHECK_CUDA(cudaMemset(d_solo_ikraw[si], 0, static_cast<size_t>(kRawRingCap) * kIdxD * sizeof(float)));
        }

        const uint32_t data_seed = 0x3A3A5566u ^ static_cast<uint32_t>(Hq * 13);
        const int slot_hist[3] = {gm.sparse_len, gm.dense_len, gm.sparse_len};
        const fl::RollingTailViewPod no_tail{nullptr, nullptr, nullptr, 0};

        // Populate history in chunks of <= 512 tokens into both batched pool AND solo buffers
        for (int s = 0; s < 3; ++s) {
            const int L = slot_hist[s];
            for (int p0 = 0; p0 < L; p0 += kChunk) {
                const int n = std::min(kChunk, L - p0);
                std::vector<int32_t> h_st(n, s), h_pt(n), h_rs(2);
                for (int i = 0; i < n; ++i) h_pt[i] = p0 + i;
                int32_t h_ss1[1] = {s};
                h_rs[0] = 0; h_rs[1] = n;
                CHECK_CUDA(cudaMemcpy(d_stags, h_st.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_ptags, h_pt.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_r2s, h_st.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_rpos, h_pt.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_ss, h_ss1, sizeof(h_ss1), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_rs, h_rs.data(), 2 * sizeof(int32_t), cudaMemcpyHostToDevice));

                fill_fn_qsa_inputs_kernel<<<n, 256>>>(d_QG, d_K, d_V, d_IX, d_stags, d_ptags, n, Hq, Hkv, data_seed);

                fb::launch_fn_batch_qsa_norm_rope_scatter_k4v4(
                    d_QG, d_K, d_V, d_Q, d_gate, d_qn, d_kn, kv_desc, kTestQi,
                    d_r2s, d_rpos, n, Hq, Hkv, kRopeTheta, kEps);
                fb::launch_fn_batch_qsa_idx_k_pack_varlen(
                    d_IX, d_ikn, sdesc, kv_desc, kTestQi,
                    d_ss, d_rs, d_rpos, 1, kIdxH, kIdxD, kRopeTheta, kEps, nullptr, true);

                if (s < 2) {
                    CHECK_CUDA(fl::qsa_qk_norm_rope(
                        d_QG, d_K, d_qn, d_kn, d_rpos, d_solo_Qtmp, d_solo_Gtmp, d_solo_Kbf,
                        n, Hq, Hkv, kRopeTheta, kEps, nullptr));
                    fl::f16_to_bf16(d_V, d_solo_Vbf, n * C_kv, nullptr);
                    fl::qsa_k4v4_tail_write_kv(
                        d_solo_Kbf, d_solo_Vbf, no_tail, d_solo_kvq[s], d_solo_sc[s],
                        d_solo_pt, d_rpos, n, Hkv, nullptr);
                    CHECK_CUDA(fl::indexer_q_norm_rope_quant(
                        d_IX, d_iqn, d_rpos, d_Qi8, d_Qsc, d_solo_ikraw[s],
                        n, kRopeTheta, kEps, kRawRingMask, true, nullptr));
                    fl::idx_pool_dev_pos(
                        d_solo_ikraw[s], d_ikn, d_solo_iki8[s], d_solo_iksc[s],
                        d_rpos, n, kMaxPagesSlot * 128, kRopeTheta, kEps, kRawRingMask, nullptr);
                }
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Decode step B=4: row 0 = slot 0 (sparse), row 1 = slot 1 (dense), row 2 = slot 2 (sparse), row 3 = dummy -1
        const int B = 4;
        const int32_t h_dec_r2s[4]  = {0, 1, 2, -1};
        const int32_t h_dec_rpos[4] = {gm.sparse_len, gm.dense_len, gm.sparse_len, 0};
        const int32_t h_dec_tags[4] = {0, 1, 2, 99};
        CHECK_CUDA(cudaMemcpy(d_stags, h_dec_tags, B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ptags, h_dec_rpos, B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_r2s, h_dec_r2s, B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rpos, h_dec_rpos, B * sizeof(int32_t), cudaMemcpyHostToDevice));

        fill_fn_qsa_inputs_kernel<<<B, 256>>>(d_QG, d_K, d_V, d_IX, d_stags, d_ptags, B, Hq, Hkv, data_seed);

        fb::launch_fn_batch_qsa_norm_rope_scatter_k4v4(
            d_QG, d_K, d_V, d_Q, d_gate, d_qn, d_kn, kv_desc, kTestQi,
            d_r2s, d_rpos, B, Hq, Hkv, kRopeTheta, kEps);
        fb::launch_fn_batch_qsa_idx_q_norm_rope(
            d_IX, d_iqn, d_r2s, d_rpos, d_Qi8, d_Qsc, B, kIdxH, kIdxD, kRopeTheta, kEps);
        fb::launch_fn_batch_qsa_idx_k_pack_decode(
            d_IX, d_ikn, sdesc, kv_desc, kTestQi, d_r2s, d_rpos, B, kIdxH, kIdxD, kRopeTheta, kEps);

        CHECK_CUDA(cudaMemset(d_scores, 0, static_cast<size_t>(B) * gm.scores_stride * sizeof(__half)));
        CHECK_CUDA(cudaMemset(d_sblks, 0x55, static_cast<size_t>(B) * sblk_str * sizeof(int32_t)));

        fb::launch_fn_batch_qsa_idx_score_paged(
            d_Qi8, d_Qsc, kv_desc, kTestQi, d_r2s, d_rpos, d_scores,
            B, gm.scores_stride, gm.idx_budget, kIdxH, kIdxD);
        fb::launch_fn_batch_qsa_idx_topk(
            d_scores, d_r2s, d_rpos, d_sblks, B, gm.scores_stride, B_budget, gm.idx_budget);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Dummy row 3 must fill all B_budget + 1 sparse block entries with -1
        std::vector<int32_t> dummy_sblks(sblk_str);
        CHECK_CUDA(cudaMemcpy(dummy_sblks.data(), d_sblks + 3ULL * sblk_str, sblk_str * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < sblk_str; ++i) {
            CHECK(dummy_sblks[i] == -1, "QSA(%s) dummy row sparse_blocks[%d]=%d != -1", gm.tag, i, dummy_sblks[i]);
        }

        // Solo reference decode scatter + indexer on row 0 (sparse) and row 1 (dense)
        __nv_bfloat16 *d_solo_Q[2]{}, *d_solo_G[2]{};
        int32_t* d_solo_Qi8[2]{};
        float*   d_solo_Qsc[2]{};
        float*   d_solo_scores_f32 = nullptr;
        int32_t* d_solo_sblks = nullptr;
        CHECK_CUDA(cudaMalloc(&d_solo_scores_f32, gm.scores_stride * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_solo_sblks, sblk_str * sizeof(int32_t)));

        for (int si = 0; si < 2; ++si) {
            CHECK_CUDA(cudaMalloc(&d_solo_Q[si], C_q * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_G[si], C_q * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_Qi8[si], kIdxH * (kIdxD / 4) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_solo_Qsc[si], kIdxH * sizeof(float)));

            const __half* qg_r = d_QG + static_cast<size_t>(si) * 2 * C_q;
            const __half* k_r  = d_K  + static_cast<size_t>(si) * C_kv;
            const __half* v_r  = d_V  + static_cast<size_t>(si) * C_kv;
            const __half* ix_r = d_IX + static_cast<size_t>(si) * C_ix;

            CHECK_CUDA(fl::qsa_qk_norm_rope(
                qg_r, k_r, d_qn, d_kn, d_rpos + si, d_solo_Q[si], d_solo_G[si], d_solo_Kbf,
                1, Hq, Hkv, kRopeTheta, kEps, nullptr));
            fl::f16_to_bf16(v_r, d_solo_Vbf, C_kv, nullptr);
            fl::qsa_k4v4_tail_write_kv(
                d_solo_Kbf, d_solo_Vbf, no_tail, d_solo_kvq[si], d_solo_sc[si],
                d_solo_pt, d_rpos + si, 1, Hkv, nullptr);
            CHECK_CUDA(fl::indexer_q_norm_rope_quant(
                ix_r, d_iqn, d_rpos + si, d_solo_Qi8[si], d_solo_Qsc[si], d_solo_ikraw[si],
                1, kRopeTheta, kEps, kRawRingMask, true, nullptr));
            fl::idx_pool_dev_pos(
                d_solo_ikraw[si], d_ikn, d_solo_iki8[si], d_solo_iksc[si],
                d_rpos + si, 1, kMaxPagesSlot * 128, kRopeTheta, kEps, kRawRingMask, nullptr);
        }

        const int nb_sparse_complete = (gm.sparse_len + 1) >> 2;
        CHECK_CUDA(fl::indexer_score_blocks(
            d_solo_Qi8[0], d_solo_Qsc[0], d_solo_iki8[0], d_solo_iksc[0],
            d_rpos, d_solo_scores_f32, 1, nb_sparse_complete, true, nullptr));
        CHECK_CUDA(fl::indexer_topk_or_identity(
            d_solo_scores_f32, d_rpos, d_solo_sblks, 1, nb_sparse_complete, B_budget, nullptr, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());

        // Compare paged FP16 scores vs solo FP32 scores on complete blocks [0 .. nb_sparse_complete - 1]
        std::vector<__half> got_sc(nb_sparse_complete);
        std::vector<float>  ref_sc(nb_sparse_complete);
        CHECK_CUDA(cudaMemcpy(got_sc.data(), d_scores, nb_sparse_complete * sizeof(__half), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref_sc.data(), d_solo_scores_f32, nb_sparse_complete * sizeof(float), cudaMemcpyDeviceToHost));
        float max_idx_sc_diff = 0.0f;
        for (int b = 0; b < nb_sparse_complete; ++b) {
            const float d = std::fabs(__half2float(got_sc[b]) - ref_sc[b]);
            if (d > max_idx_sc_diff) max_idx_sc_diff = d;
        }
        CHECK(max_idx_sc_diff <= 2e-2f, "QSA(%s) indexer score diff=%.4e", gm.tag, max_idx_sc_diff);

        std::vector<int32_t> got_blks(sblk_str), ref_blks(sblk_str);
        CHECK_CUDA(cudaMemcpy(got_blks.data(), d_sblks, sblk_str * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref_blks.data(), d_solo_sblks, sblk_str * sizeof(int32_t), cudaMemcpyDeviceToHost));
        // Trailing partial slot [B_budget] must match exact (gm.sparse_len >> 2 since sparse_len % 4 == 0!)
        CHECK(got_blks[B_budget] == ref_blks[B_budget],
              "QSA(%s) trailing partial block slot mismatch: got=%d ref=%d",
              gm.tag, got_blks[B_budget], ref_blks[B_budget]);
        std::sort(got_blks.begin(), got_blks.begin() + B_budget);
        std::sort(ref_blks.begin(), ref_blks.begin() + B_budget);
        int exact_topk = 0;
        for (int i = 0; i < B_budget; ++i) if (got_blks[i] == ref_blks[i]) ++exact_topk;
        CHECK(exact_topk >= B_budget - 1,
              "QSA(%s) Top-%d block set mismatch: %d/%d", gm.tag, B_budget, exact_topk, B_budget);

        // Attention parity: decode (gate BF16), decode (qg_raw interleaved FP16, gate=nullptr), and varlen prefill!
        CHECK_CUDA(cudaMemset(d_Y_dec,   0x3C, static_cast<size_t>(B) * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_Y_var,   0x3C, static_cast<size_t>(B) * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_Y_intlv, 0x3C, static_cast<size_t>(B) * C_q * sizeof(__nv_bfloat16)));

        fb::launch_fn_batch_qsa_k4v4_decode(
            d_Q, d_gate, nullptr, kv_desc, kTestQi, d_r2s, d_rpos, d_sblks, B_budget,
            d_split, split_bytes, 8, d_Y_dec, B, Hq, Hkv);
        fb::launch_fn_batch_qsa_k4v4_decode(
            d_Q, nullptr, d_QG, kv_desc, kTestQi, d_r2s, d_rpos, d_sblks, B_budget,
            d_split, split_bytes, 8, d_Y_intlv, B, Hq, Hkv);
        fb::launch_fn_batch_qsa_k4v4_varlen_prefill(
            d_Q, d_gate, nullptr, kv_desc, kTestQi, d_r2s, d_rpos, d_sblks, B_budget,
            d_split, split_bytes, 4, d_Y_var, B, Hq, Hkv);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got_dec(static_cast<size_t>(B) * C_q), got_var(static_cast<size_t>(B) * C_q), got_intlv(static_cast<size_t>(B) * C_q);
        CHECK_CUDA(cudaMemcpy(got_dec.data(), d_Y_dec, got_dec.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_var.data(), d_Y_var, got_var.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_intlv.data(), d_Y_intlv, got_intlv.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        // Dummy row 3 must be zeroed
        for (int c = 0; c < C_q; ++c) {
            CHECK(bf16_bits(got_dec[3ULL * C_q + c]) == 0u, "QSA(%s) decode dummy row not zeroed", gm.tag);
            CHECK(bf16_bits(got_var[3ULL * C_q + c]) == 0u, "QSA(%s) varlen dummy row not zeroed", gm.tag);
            CHECK(bf16_bits(got_intlv[3ULL * C_q + c]) == 0u, "QSA(%s) interleaved dummy row not zeroed", gm.tag);
        }

        float* d_ref_Y_f32 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ref_Y_f32, C_q * sizeof(float)));
        for (int si = 0; si < 2; ++si) {
            const bool is_sparse = (si == 0);
            const __nv_bfloat16* row_dec   = got_dec.data()   + static_cast<size_t>(si) * C_q;
            const __nv_bfloat16* row_var   = got_var.data()   + static_cast<size_t>(si) * C_q;
            const __nv_bfloat16* row_intlv = got_intlv.data() + static_cast<size_t>(si) * C_q;

            const DiffMetrics d_dv = compare_bf16(row_dec, row_var, C_q);
            const DiffMetrics d_di = compare_bf16(row_dec, row_intlv, C_q);
            CHECK(d_dv.n_nan_inf == 0 && d_dv.max_abs < 5e-4f,
                  "QSA(%s %s) decode vs varlen mismatch: max_abs=%.3e", gm.tag, is_sparse ? "sparse" : "dense", d_dv.max_abs);
            CHECK(d_di.n_nan_inf == 0 && d_di.max_abs < 5e-4f,
                  "QSA(%s %s) gate vs qg_interleaved mismatch: max_abs=%.3e", gm.tag, is_sparse ? "sparse" : "dense", d_di.max_abs);

            exact_fp32_k4v4_attn_ref_kernel<<<dim3(1, Hq), 32>>>(
                d_solo_Q[si], reinterpret_cast<const uint32_t*>(d_solo_kvq[si]), d_solo_sc[si],
                d_solo_pt, d_rpos + si, is_sparse ? d_sblks : nullptr, sblk_str, B_budget,
                d_solo_G[si], nullptr, d_ref_Y_f32, 1, Hq, Hkv, scale);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> ref_f32(C_q);
            CHECK_CUDA(cudaMemcpy(ref_f32.data(), d_ref_Y_f32, C_q * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffMetrics dref = compare_bf16_vs_f32(row_dec, ref_f32.data(), C_q);
            CHECK(dref.n_nan_inf == 0 && dref.max_abs < 1.5e-3f && dref.cos_sim > 0.9995,
                  "QSA(%s %s) vs FP32 K4V4 ref FAIL: max_abs=%.3e cos=%.7f",
                  gm.tag, is_sparse ? "sparse" : "dense", dref.max_abs, dref.cos_sim);

            std::printf("  [PASS] QSA(%-25s %-6s): ref_max=%.3e cos=%.7f dec_vs_var=%.3e intlv=%.3e\n",
                        gm.tag, is_sparse ? "sparse" : "dense", dref.max_abs, dref.cos_sim, d_dv.max_abs, d_di.max_abs);
        }

        // Regression test: poison unused k_sc4 / v_sc4 lanes in the trailing partial 4-token KV block
        // with qNaN / +Inf / -Inf and verify 0-bit identical output (guards against `0.0f * NaN = NaN`).
        {
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            const float pinf = std::numeric_limits<float>::infinity();
            const float ninf = -std::numeric_limits<float>::infinity();
            const int   slot_lens[2] = {gm.sparse_len, gm.dense_len};
            const std::vector<int32_t>* slot_pages[2] = {&p0, &p1};
            for (int si = 0; si < 2; ++si) {
                const int causal_len  = slot_lens[si] + 1;
                const int blk_id      = slot_lens[si] >> 2;
                const int kv_base     = blk_id << 2;
                const int phys_page   = (*slot_pages[si])[static_cast<size_t>(blk_id >> 7)];
                const int blk_in_page = blk_id & 127;
                for (int hkv = 0; hkv < Hkv; ++hkv) {
                    const size_t blk_idx = static_cast<size_t>(hkv) * 128 + static_cast<size_t>(blk_in_page);
                    float* d_sc = reinterpret_cast<float*>(
                        kv_desc.pool_base
                        + static_cast<size_t>(phys_page) * static_cast<size_t>(kv_desc.page_stride_bytes)
                        + static_cast<size_t>(kTestQi) * static_cast<size_t>(kv_desc.layer_stride_bytes)
                        + static_cast<size_t>(kv_desc.sub_offsets[1])) + blk_idx * 8;
                    float h_sc[8];
                    CHECK_CUDA(cudaMemcpy(h_sc, d_sc, sizeof(h_sc), cudaMemcpyDeviceToHost));
                    for (int j = 0; j < 4; ++j) {
                        if (kv_base + j >= causal_len) {
                            h_sc[j]     = (j == 1) ? qnan : ((j == 2) ? pinf : ninf);
                            h_sc[4 + j] = (j == 1) ? qnan : ((j == 2) ? pinf : ninf);
                        }
                    }
                    CHECK_CUDA(cudaMemcpy(d_sc, h_sc, sizeof(h_sc), cudaMemcpyHostToDevice));
                }
            }
            CHECK_CUDA(cudaMemset(d_Y_dec, 0x3C, static_cast<size_t>(B) * C_q * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemset(d_Y_var, 0x3C, static_cast<size_t>(B) * C_q * sizeof(__nv_bfloat16)));
            fb::launch_fn_batch_qsa_k4v4_decode(
                d_Q, d_gate, nullptr, kv_desc, kTestQi, d_r2s, d_rpos, d_sblks, B_budget,
                d_split, split_bytes, 8, d_Y_dec, B, Hq, Hkv);
            fb::launch_fn_batch_qsa_k4v4_varlen_prefill(
                d_Q, d_gate, nullptr, kv_desc, kTestQi, d_r2s, d_rpos, d_sblks, B_budget,
                d_split, split_bytes, 4, d_Y_var, B, Hq, Hkv);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> got_dec_p(static_cast<size_t>(B) * C_q), got_var_p(static_cast<size_t>(B) * C_q);
            CHECK_CUDA(cudaMemcpy(got_dec_p.data(), d_Y_dec, got_dec_p.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_var_p.data(), d_Y_var, got_var_p.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            for (int si = 0; si < 2; ++si) {
                const DiffMetrics dpd = compare_bf16(
                    got_dec_p.data() + static_cast<size_t>(si) * C_q,
                    got_dec.data()   + static_cast<size_t>(si) * C_q, C_q);
                const DiffMetrics dpv = compare_bf16(
                    got_var_p.data() + static_cast<size_t>(si) * C_q,
                    got_var.data()   + static_cast<size_t>(si) * C_q, C_q);
                CHECK(dpd.n_nan_inf == 0 && dpd.diff_bits == 0,
                      "QSA(%s si=%d) NaN-poisoned partial block leaked in decode: nan=%d diff_bits=%zu",
                      gm.tag, si, dpd.n_nan_inf, dpd.diff_bits);
                CHECK(dpv.n_nan_inf == 0 && dpv.diff_bits == 0,
                      "QSA(%s si=%d) NaN-poisoned partial block leaked in varlen: nan=%d diff_bits=%zu",
                      gm.tag, si, dpv.n_nan_inf, dpv.diff_bits);
            }
            std::printf("  [PASS] QSA(%-25s) NaN/Inf partial-block v_sc4/k_sc4 mask: 0-bit diff\n", gm.tag);
        }

        // Verify canary page untouched
        std::vector<uint8_t> canary_after(page_bytes);
        CHECK_CUDA(cudaMemcpy(canary_after.data(),
                              kv_desc.pool_base + static_cast<size_t>(p5[0]) * page_bytes,
                              page_bytes, cudaMemcpyDeviceToHost));
        CHECK(count_byte_diffs(canary_before, canary_after) == 0, "QSA(%s) mutated canary page!", gm.tag);
        std::printf("  [PASS] QSA(%-25s) Top-%d=%d/%d idx_sc_diff=%.3e canary=0B\n",
                    gm.tag, B_budget, exact_topk, B_budget, max_idx_sc_diff);

        // Cleanup
        CHECK_CUDA(cudaFree(d_ref_Y_f32));
        CHECK_CUDA(cudaFree(d_solo_scores_f32));
        CHECK_CUDA(cudaFree(d_solo_sblks));
        CHECK_CUDA(cudaFree(d_solo_pt));
        CHECK_CUDA(cudaFree(d_solo_Kbf));
        CHECK_CUDA(cudaFree(d_solo_Vbf));
        CHECK_CUDA(cudaFree(d_solo_Qtmp));
        CHECK_CUDA(cudaFree(d_solo_Gtmp));
        for (int si = 0; si < 2; ++si) {
            CHECK_CUDA(cudaFree(d_solo_kvq[si]));
            CHECK_CUDA(cudaFree(d_solo_sc[si]));
            CHECK_CUDA(cudaFree(d_solo_iki8[si]));
            CHECK_CUDA(cudaFree(d_solo_iksc[si]));
            CHECK_CUDA(cudaFree(d_solo_ikraw[si]));
            CHECK_CUDA(cudaFree(d_solo_Q[si]));
            CHECK_CUDA(cudaFree(d_solo_G[si]));
            CHECK_CUDA(cudaFree(d_solo_Qi8[si]));
            CHECK_CUDA(cudaFree(d_solo_Qsc[si]));
        }
        CHECK_CUDA(cudaFree(d_QG));
        CHECK_CUDA(cudaFree(d_K));
        CHECK_CUDA(cudaFree(d_V));
        CHECK_CUDA(cudaFree(d_IX));
        CHECK_CUDA(cudaFree(d_Q));
        CHECK_CUDA(cudaFree(d_gate));
        CHECK_CUDA(cudaFree(d_Y_dec));
        CHECK_CUDA(cudaFree(d_Y_var));
        CHECK_CUDA(cudaFree(d_Y_intlv));
        CHECK_CUDA(cudaFree(d_stags));
        CHECK_CUDA(cudaFree(d_ptags));
        CHECK_CUDA(cudaFree(d_r2s));
        CHECK_CUDA(cudaFree(d_rpos));
        CHECK_CUDA(cudaFree(d_ss));
        CHECK_CUDA(cudaFree(d_rs));
        CHECK_CUDA(cudaFree(d_Qi8));
        CHECK_CUDA(cudaFree(d_Qsc));
        CHECK_CUDA(cudaFree(d_scores));
        CHECK_CUDA(cudaFree(d_sblks));
        CHECK_CUDA(cudaFree(d_split));

        for (int s = 0; s < kMaxSlots; ++s) {
            pool.release_slot_pages(s, 0, false);
            slab.release_slot(s);
        }
        pool.evict_all_prefix_cache();
        CHECK(pool.trim_unused_vmm_tail() && slab.trim_unused_tail(), "QSA(%s) trim failed", gm.tag);
        CHECK(pool.stats().active_pages == 0 && pool.stats().leased_pages == 0, "QSA(%s) pool leak!", gm.tag);
    }

    // --- 3B. `launch_fn_batch_gather_emit_hc4` exact copy & dummy-row zeroing (H=256 & H=2560) ---
    for (int H : {256, 2560}) {
        const int n_rows = 64, n_emit = 8;
        const size_t row_elems = 4ULL * static_cast<size_t>(H);
        std::vector<__nv_bfloat16> h_X(static_cast<size_t>(n_rows) * row_elems);
        for (auto& v : h_X) v = __float2bfloat16_rn(rand_sym(rng, 2.0f));
        const int32_t h_er[8] = {0, 7, 15, 29, 44, 63, 12, 50};
        const int32_t h_es[8] = {0, 1, -1, 3, 4, -1, 6, 7};

        __nv_bfloat16 *d_X = nullptr, *d_E = nullptr;
        int32_t *d_er = nullptr, *d_es = nullptr;
        CHECK_CUDA(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_E, static_cast<size_t>(n_emit) * row_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_er, n_emit * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_es, n_emit * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_er, h_er, n_emit * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_es, h_es, n_emit * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_E, 0x5A, static_cast<size_t>(n_emit) * row_elems * sizeof(__nv_bfloat16)));

        fb::launch_fn_batch_gather_emit_hc4(d_X, d_er, d_es, d_E, n_emit, H);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got_E(static_cast<size_t>(n_emit) * row_elems);
        CHECK_CUDA(cudaMemcpy(got_E.data(), d_E, got_E.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int e = 0; e < n_emit; ++e) {
            const __nv_bfloat16* row_got = got_E.data() + static_cast<size_t>(e) * row_elems;
            if (h_es[e] < 0) {
                for (size_t i = 0; i < row_elems; ++i) {
                    CHECK(bf16_bits(row_got[i]) == 0u, "gather_emit_hc4 H=%d dummy row %d not zeroed", H, e);
                }
            } else {
                const DiffMetrics dm = compare_bf16(row_got, h_X.data() + static_cast<size_t>(h_er[e]) * row_elems, row_elems);
                CHECK(dm.diff_bits == 0, "gather_emit_hc4 H=%d row %d diff_bits=%zu", H, e, dm.diff_bits);
            }
        }
        CHECK_CUDA(cudaFree(d_X));
        CHECK_CUDA(cudaFree(d_E));
        CHECK_CUDA(cudaFree(d_er));
        CHECK_CUDA(cudaFree(d_es));
        std::printf("  [PASS] gather_emit_hc4 (H=%4d, n_emit=8, 2 dummy -1 rows): 0-ULP copy & exact dummy zero\n", H);
    }

    // --- 3C. Varlen Indexer Self-Block Causal Fixup past 2048 (Single T=36 & Mid-Block Split 10+26!) ---
    {
        constexpr int kIdxBudget = 2048;
        constexpr int kBbudget   = 512;
        constexpr int kSblkStr   = kBbudget + 1; // 513
        constexpr int kHistLen   = 2052;         // 513 complete blocks (> 512 -> ALL 36 test rows are sparse!)
        constexpr int kTestLen   = 36;           // 9 full 4-tok blocks (pos 2052..2087)
        constexpr int kSplitA    = 10;           // ends mid-block at pos=2061 ((pos & 3) == 1)
        constexpr int kSplitB    = kTestLen - kSplitA; // starts mid-block at pos=2062 ((pos & 3) == 2)
        constexpr int kStride3C  = 640;          // > (2087 >> 2) + 1 = 522
        constexpr int kHq3C      = 24;
        constexpr int kHkv3C     = 2;
        constexpr int C_q3C      = kHq3C * kQsaD;
        constexpr int C_kv3C     = kHkv3C * kQsaD;
        constexpr int C_ix       = (kIdxH + 1) * kIdxD;
        const uint32_t seed3c    = 0x3C3C4D4Du;

        optc::VmmPagedBlockPool pool;
        optc::PagedKvPoolConfig pcfg{};
        pcfg.max_slots          = 4;
        pcfg.max_pages_per_slot = 6;
        pcfg.total_pages        = 24;
        pcfg.page_tokens        = kPageTokens;
        pcfg.num_layers         = kNumQsaLayers;
        pcfg.num_sub_tensors    = 4;
        pcfg.sub_tensor_bytes   = fn_qsa_k4v4_sub_bytes(kHkv3C);
        CHECK(pool.init(pcfg), "3C pool init failed");

        const size_t idx_k_raw_layer_bytes = static_cast<size_t>(fb::kFnBatchIdxKRawRows) * kIdxD * sizeof(float);
        const size_t slab_slot_bytes = optc::paged_kv_align_up(static_cast<size_t>(kNumQsaLayers) * idx_k_raw_layer_bytes);
        optc::LazySlotStateSlab slab;
        optc::SlotStateSlabConfig scfg{};
        scfg.max_slots  = 4;
        scfg.slot_bytes = slab_slot_bytes;
        CHECK(slab.init(scfg), "3C slab init failed");
        for (int s = 0; s < 4; ++s) {
            void* p = nullptr;
            CHECK(slab.acquire_slot(s, p, true), "3C acquire_slot(%d) failed", s);
        }
        CHECK(slab.sync_slot_ptrs_to_device(), "3C sync_slot_ptrs failed");

        for (int s = 0; s < 3; ++s) {
            std::vector<int32_t> pgs;
            CHECK(pool.alloc_pages_for_slot(s, 5, pgs), "3C alloc_pages slot %d failed", s);
        }
        CHECK(pool.sync_all_block_tables_to_device(), "3C sync block tables failed");

        const fb::FlashNextBatchQsaKvDesc kv_desc = fb::to_fn_batch_qsa_kv_desc(pool.device_view());
        fb::FlashNextBatchStateSlabDesc sdesc{};
        sdesc.d_slot_ptrs           = slab.d_slot_ptrs();
        sdesc.off_idx_k_raw         = 0;
        sdesc.idx_k_raw_layer_bytes = idx_k_raw_layer_bytes;
        sdesc.n_qsa_layers          = kNumQsaLayers;
        sdesc.max_slots             = 4;

        constexpr int kChunk = 512;
        __half *d_QG = nullptr, *d_K = nullptr, *d_V = nullptr, *d_IX = nullptr, *d_IX_test = nullptr;
        int32_t *d_stags = nullptr, *d_ptags = nullptr, *d_r2s = nullptr, *d_rpos = nullptr;
        int32_t *d_ss = nullptr, *d_rs = nullptr, *d_Qi8 = nullptr, *d_sblks = nullptr;
        float *d_Qsc = nullptr;
        __half* d_scores = nullptr;
        CHECK_CUDA(cudaMalloc(&d_QG, static_cast<size_t>(kChunk) * 2 * C_q3C * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_K, static_cast<size_t>(kChunk) * C_kv3C * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_V, static_cast<size_t>(kChunk) * C_kv3C * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_IX, static_cast<size_t>(kChunk) * C_ix * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_IX_test, static_cast<size_t>(kTestLen) * C_ix * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_stags, kChunk * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ptags, kChunk * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_r2s, kChunk * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_rpos, kChunk * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ss, 4 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_rs, 5 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Qi8, static_cast<size_t>(kTestLen) * kIdxH * (kIdxD / 4) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Qsc, static_cast<size_t>(kTestLen) * kIdxH * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_scores, static_cast<size_t>(kTestLen) * kStride3C * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_sblks, static_cast<size_t>(kTestLen) * kSblkStr * sizeof(int32_t)));

        // Populate identical 2052-token prefix into slots 0, 1, 2
        for (int p0 = 0; p0 < kHistLen; p0 += kChunk) {
            const int n = std::min(kChunk, kHistLen - p0);
            std::vector<int32_t> h_tag(n, 0), h_pt(n);
            for (int i = 0; i < n; ++i) h_pt[i] = p0 + i;
            CHECK_CUDA(cudaMemcpy(d_stags, h_tag.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ptags, h_pt.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rpos, h_pt.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_fn_qsa_inputs_kernel<<<n, 256>>>(d_QG, d_K, d_V, d_IX, d_stags, d_ptags, n, kHq3C, kHkv3C, seed3c);
            for (int s = 0; s < 3; ++s) {
                int32_t h_ss1[1] = {s};
                int32_t h_rs1[2] = {0, n};
                CHECK_CUDA(cudaMemcpy(d_ss, h_ss1, sizeof(h_ss1), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_rs, h_rs1, sizeof(h_rs1), cudaMemcpyHostToDevice));
                fb::launch_fn_batch_qsa_idx_k_pack_varlen(
                    d_IX, d_ikn, sdesc, kv_desc, kTestQi,
                    d_ss, d_rs, d_rpos, 1, kIdxH, kIdxD, kRopeTheta, kEps, nullptr, /*save_trailing_raw=*/true);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Generate 36-token test slice (pos 2052..2087)
        {
            std::vector<int32_t> h_tag(kTestLen, 0), h_pt(kTestLen);
            for (int t = 0; t < kTestLen; ++t) h_pt[t] = kHistLen + t;
            CHECK_CUDA(cudaMemcpy(d_stags, h_tag.data(), kTestLen * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ptags, h_pt.data(), kTestLen * sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_fn_qsa_inputs_kernel<<<kTestLen, 256>>>(d_QG, d_K, d_V, d_IX_test, d_stags, d_ptags, kTestLen, kHq3C, kHkv3C, seed3c);
            CHECK_CUDA(cudaDeviceSynchronize());
        }

        // Reference (Slot 0): 36 sequential T=1 decode steps (strictly causal!)
        std::vector<float> ref_self_sc_complete(kTestLen, 0.0f);
        std::vector<std::vector<int32_t>> ref_top(kTestLen, std::vector<int32_t>(kBbudget));
        std::vector<int32_t> ref_tail_blk(kTestLen, -1);
        for (int t = 0; t < kTestLen; ++t) {
            const int32_t s0 = 0;
            const int32_t p0 = kHistLen + t;
            CHECK_CUDA(cudaMemcpy(d_r2s, &s0, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rpos, &p0, sizeof(int32_t), cudaMemcpyHostToDevice));
            const __half* row_ix = d_IX_test + static_cast<size_t>(t) * C_ix;

            fb::launch_fn_batch_qsa_idx_q_norm_rope(
                row_ix, d_iqn, d_r2s, d_rpos, d_Qi8, d_Qsc, 1, kIdxH, kIdxD, kRopeTheta, kEps);
            fb::launch_fn_batch_qsa_idx_k_pack_decode(
                row_ix, d_ikn, sdesc, kv_desc, kTestQi, d_r2s, d_rpos, 1, kIdxH, kIdxD, kRopeTheta, kEps);
            fb::launch_fn_batch_qsa_idx_score_paged(
                d_Qi8, d_Qsc, kv_desc, kTestQi, d_r2s, d_rpos, d_scores,
                1, kStride3C, kIdxBudget, kIdxH, kIdxD);
            fb::launch_fn_batch_qsa_idx_topk(
                d_scores, d_r2s, d_rpos, d_sblks, 1, kStride3C, kBbudget, kIdxBudget);
            CHECK_CUDA(cudaDeviceSynchronize());

            __half h_sc{};
            CHECK_CUDA(cudaMemcpy(&h_sc, d_scores + (p0 >> 2), sizeof(__half), cudaMemcpyDeviceToHost));
            ref_self_sc_complete[t] = __half2float(h_sc);
            std::vector<int32_t> h_row_blks(kSblkStr);
            CHECK_CUDA(cudaMemcpy(h_row_blks.data(), d_sblks, kSblkStr * sizeof(int32_t), cudaMemcpyDeviceToHost));
            ref_top[t].assign(h_row_blks.begin(), h_row_blks.begin() + kBbudget);
            std::sort(ref_top[t].begin(), ref_top[t].end());
            ref_tail_blk[t] = h_row_blks[kBbudget];
        }

        // Helper to run varlen slice [off .. off + len) with pre-seeded positive stale scores to catch leaks!
        std::vector<__half> h_stale_scores(static_cast<size_t>(kTestLen) * kStride3C, __float2half_rn(123.0f));
        auto run_varlen_slice = [&](int slot, int off, int len,
                                    std::vector<float>& out_unfixed,
                                    std::vector<float>& out_fixed,
                                    std::vector<std::vector<int32_t>>& out_top,
                                    std::vector<int32_t>& out_tail) {
            std::vector<int32_t> h_r2s_v(static_cast<size_t>(len), slot);
            std::vector<int32_t> h_rpos_v(static_cast<size_t>(len));
            for (int i = 0; i < len; ++i) h_rpos_v[i] = kHistLen + off + i;
            int32_t h_ss1[1] = {slot};
            int32_t h_rs1[2] = {0, len};
            CHECK_CUDA(cudaMemcpy(d_r2s, h_r2s_v.data(), len * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rpos, h_rpos_v.data(), len * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ss, h_ss1, sizeof(h_ss1), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rs, h_rs1, sizeof(h_rs1), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_scores, h_stale_scores.data(),
                                  static_cast<size_t>(len) * kStride3C * sizeof(__half), cudaMemcpyHostToDevice));
            const __half* sub_ix = d_IX_test + static_cast<size_t>(off) * C_ix;

            fb::launch_fn_batch_qsa_idx_q_norm_rope(
                sub_ix, d_iqn, d_r2s, d_rpos, d_Qi8, d_Qsc, len, kIdxH, kIdxD, kRopeTheta, kEps);
            fb::launch_fn_batch_qsa_idx_k_pack_varlen(
                sub_ix, d_ikn, sdesc, kv_desc, kTestQi,
                d_ss, d_rs, d_rpos, 1, kIdxH, kIdxD, kRopeTheta, kEps, nullptr, /*save_trailing_raw=*/false);
            fb::launch_fn_batch_qsa_idx_score_paged(
                d_Qi8, d_Qsc, kv_desc, kTestQi, d_r2s, d_rpos, d_scores,
                len, kStride3C, kIdxBudget, kIdxH, kIdxD);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__half> h_sc_unfixed(static_cast<size_t>(len) * kStride3C);
            CHECK_CUDA(cudaMemcpy(h_sc_unfixed.data(), d_scores, h_sc_unfixed.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            for (int i = 0; i < len; ++i) {
                const int p = kHistLen + off + i;
                out_unfixed[off + i] = __half2float(h_sc_unfixed[static_cast<size_t>(i) * kStride3C + (p >> 2)]);
            }

            fb::launch_fn_batch_qsa_idx_fix_self_block_score(
                sub_ix, d_ikn, sdesc, kTestQi, d_r2s, d_rpos, d_Qi8, d_Qsc, d_scores,
                /*row_offset=*/0, len, kStride3C, kIdxBudget, kIdxH, kIdxD, kRopeTheta, kEps);
            fb::launch_fn_batch_qsa_idx_topk(
                d_scores, d_r2s, d_rpos, d_sblks, len, kStride3C, kBbudget, kIdxBudget);
            fb::launch_fn_batch_qsa_idx_k_save_tail_varlen(
                sub_ix, sdesc, kTestQi, d_ss, d_rs, d_rpos, 1, kIdxH, kIdxD);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__half> h_sc_fixed(static_cast<size_t>(len) * kStride3C);
            std::vector<int32_t> h_blks(static_cast<size_t>(len) * kSblkStr);
            CHECK_CUDA(cudaMemcpy(h_sc_fixed.data(), d_scores, h_sc_fixed.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_blks.data(), d_sblks, h_blks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int i = 0; i < len; ++i) {
                const int p = kHistLen + off + i;
                out_fixed[off + i] = __half2float(h_sc_fixed[static_cast<size_t>(i) * kStride3C + (p >> 2)]);
                out_top[off + i].assign(h_blks.begin() + static_cast<size_t>(i) * kSblkStr,
                                        h_blks.begin() + static_cast<size_t>(i) * kSblkStr + kBbudget);
                std::sort(out_top[off + i].begin(), out_top[off + i].end());
                out_tail[off + i] = h_blks[static_cast<size_t>(i) * kSblkStr + kBbudget];
            }
        };

        std::vector<float> s1_unfixed(kTestLen), s1_fixed(kTestLen), s2_unfixed(kTestLen), s2_fixed(kTestLen);
        std::vector<std::vector<int32_t>> s1_top(kTestLen), s2_top(kTestLen);
        std::vector<int32_t> s1_tail(kTestLen), s2_tail(kTestLen);

        // Slot 1: Single T=36 varlen prefill
        run_varlen_slice(1, 0, kTestLen, s1_unfixed, s1_fixed, s1_top, s1_tail);
        // Slot 2: Mid-block split T=10 + T=26 varlen prefill
        run_varlen_slice(2, 0, kSplitA, s2_unfixed, s2_fixed, s2_top, s2_tail);
        run_varlen_slice(2, kSplitA, kSplitB, s2_unfixed, s2_fixed, s2_top, s2_tail);

        int unfixed_leaks = 0;
        for (int t = 0; t < kTestLen; ++t) {
            const int p = kHistLen + t;
            const int self_blk = p >> 2;
            const int rem = p & 3;
            if (rem < 3) {
                if (!(s1_unfixed[t] <= -60000.0f || (std::isinf(s1_unfixed[t]) && s1_unfixed[t] < 0.0f))) {
                    ++unfixed_leaks;
                }
                const bool s1_masked = (s1_fixed[t] <= -60000.0f) || (std::isinf(s1_fixed[t]) && s1_fixed[t] < 0.0f);
                const bool s2_masked = (s2_fixed[t] <= -60000.0f) || (std::isinf(s2_fixed[t]) && s2_fixed[t] < 0.0f);
                CHECK(s1_masked, "3C single varlen failed to mask incomplete self-block @ pos=%d (val=%.3f)", p, s1_fixed[t]);
                CHECK(s2_masked, "3C split 10+26 varlen failed to mask incomplete self-block @ pos=%d (val=%.3f)", p, s2_fixed[t]);
                CHECK(!std::binary_search(s1_top[t].begin(), s1_top[t].end(), self_blk),
                      "3C single varlen leaked incomplete self_blk=%d into Top-512 @ pos=%d", self_blk, p);
                CHECK(!std::binary_search(s2_top[t].begin(), s2_top[t].end(), self_blk),
                      "3C split varlen leaked incomplete self_blk=%d into Top-512 @ pos=%d", self_blk, p);
                CHECK(s1_tail[t] == self_blk && s2_tail[t] == self_blk && ref_tail_blk[t] == self_blk,
                      "3C trailing partial block mismatch @ pos=%d: s1=%d s2=%d ref=%d exp=%d",
                      p, s1_tail[t], s2_tail[t], ref_tail_blk[t], self_blk);
            } else {
                CHECK(std::fabs(s1_fixed[t] - ref_self_sc_complete[t]) <= 1e-2f,
                      "3C single varlen completed self-block score mismatch @ pos=%d: got=%.4f ref=%.4f",
                      p, s1_fixed[t], ref_self_sc_complete[t]);
                CHECK(std::fabs(s2_fixed[t] - ref_self_sc_complete[t]) <= 1e-2f,
                      "3C split 10+26 varlen completed self-block score mismatch @ pos=%d: got=%.4f ref=%.4f",
                      p, s2_fixed[t], ref_self_sc_complete[t]);
                CHECK(s1_tail[t] == -1 && s2_tail[t] == -1 && ref_tail_blk[t] == -1,
                      "3C completed block expected trailing=-1 @ pos=%d: s1=%d s2=%d ref=%d",
                      p, s1_tail[t], s2_tail[t], ref_tail_blk[t]);
            }
            CHECK(s1_top[t] == ref_top[t], "3C single varlen Top-512 mismatch @ pos=%d", p);
            CHECK(s2_top[t] == ref_top[t], "3C split 10+26 varlen Top-512 mismatch @ pos=%d", p);
        }
        CHECK(unfixed_leaks > 0, "3C sanity check failed: expected unfixed stale/leaked self-block scores on rem<3 rows");

        CHECK_CUDA(cudaFree(d_QG));
        CHECK_CUDA(cudaFree(d_K));
        CHECK_CUDA(cudaFree(d_V));
        CHECK_CUDA(cudaFree(d_IX));
        CHECK_CUDA(cudaFree(d_IX_test));
        CHECK_CUDA(cudaFree(d_stags));
        CHECK_CUDA(cudaFree(d_ptags));
        CHECK_CUDA(cudaFree(d_r2s));
        CHECK_CUDA(cudaFree(d_rpos));
        CHECK_CUDA(cudaFree(d_ss));
        CHECK_CUDA(cudaFree(d_rs));
        CHECK_CUDA(cudaFree(d_Qi8));
        CHECK_CUDA(cudaFree(d_Qsc));
        CHECK_CUDA(cudaFree(d_scores));
        CHECK_CUDA(cudaFree(d_sblks));
        for (int s = 0; s < 4; ++s) {
            pool.release_slot_pages(s, 0, false);
            slab.release_slot(s);
        }
        pool.evict_all_prefix_cache();
        CHECK(pool.trim_unused_vmm_tail() && slab.trim_unused_tail(), "3C trim failed");
        std::printf("  [PASS] Varlen Indexer Self-Block Causal Fixup (>2048 tok, T=36 single & split 10+26): "
                    "36/36 Top-512 + tail exact (caught %d/27 unfixed leaks)\n",
                    unfixed_leaks);
    }

    CHECK_CUDA(cudaFree(d_qn));
    CHECK_CUDA(cudaFree(d_kn));
    CHECK_CUDA(cudaFree(d_iqn));
    CHECK_CUDA(cudaFree(d_ikn));
}

// ============================================================================
// SUITE 4 — Solo -> Paged K4V4 Migration (`tail_pages=0` & `tail_pages=2` + `idx_k_raw`)
// ============================================================================
static void run_suite4_solo_migration() {
    std::printf("\n=== [SUITE 4] Solo -> Paged K4V4 Migration (tail_pages=0 & FP16 tail_pages=2 + idx_k_raw) ===\n");
    constexpr int kNumLayers    = 2;
    constexpr int kMaxSlots     = 4;
    constexpr int kMaxPagesSlot = 6;
    constexpr int kTotalPages   = 16;
    constexpr int kHq           = 24;
    constexpr int kHkv          = 2;
    constexpr int kCommittedPos = 1026; // 2 full pages + 2 tokens on page 2 -> rem = 2 partial idx_k_raw!
    constexpr int kNPgs         = (kCommittedPos + kPageTokens - 1) / kPageTokens; // 3
    constexpr int kRawRingCap   = 2048;
    constexpr int kRawRingMask  = kRawRingCap - 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kQsaD));
    const int C_q  = kHq * kQsaD;
    const int C_kv = kHkv * kQsaD;
    const int C_ix = (kIdxH + 1) * kIdxD;
    const auto sb  = fn_qsa_k4v4_sub_bytes(kHkv);

    std::vector<float> h_qn(kQsaD), h_kn(kQsaD), h_iqn(kIdxD), h_ikn(kIdxD);
    for (int d = 0; d < kQsaD; ++d) {
        h_qn[d] = 0.9f + 0.2f * std::sin(static_cast<float>(d) * 0.13f);
        h_kn[d] = 0.9f + 0.2f * std::cos(static_cast<float>(d) * 0.17f);
    }
    for (int d = 0; d < kIdxD; ++d) {
        h_iqn[d] = 0.95f + 0.15f * std::sin(static_cast<float>(d) * 0.19f);
        h_ikn[d] = 0.95f + 0.15f * std::cos(static_cast<float>(d) * 0.23f);
    }
    float *d_qn = nullptr, *d_kn = nullptr, *d_iqn = nullptr, *d_ikn = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qn, kQsaD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kn, kQsaD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_iqn, kIdxD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ikn, kIdxD * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_qn, h_qn.data(), kQsaD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kn, h_kn.data(), kQsaD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_iqn, h_iqn.data(), kIdxD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ikn, h_ikn.data(), kIdxD * sizeof(float), cudaMemcpyHostToDevice));

    struct MigCase { int tail_pages; const char* tag; };
    const MigCase cases[] = {
        {0, "K4V4(tail_pages=0)"},
        {2, "K4V4(fp16-tail=2)"},
    };

    for (const auto& mc : cases) {
        optc::VmmPagedBlockPool pool;
        optc::PagedKvPoolConfig pcfg{};
        pcfg.max_slots          = kMaxSlots;
        pcfg.max_pages_per_slot = kMaxPagesSlot;
        pcfg.total_pages        = kTotalPages;
        pcfg.page_tokens        = kPageTokens;
        pcfg.num_layers         = kNumLayers;
        pcfg.num_sub_tensors    = 4;
        pcfg.sub_tensor_bytes   = sb;
        CHECK(pool.init(pcfg), "Migration pool init(%s) failed", mc.tag);

        const size_t idx_k_raw_layer_bytes = static_cast<size_t>(fb::kFnBatchIdxKRawRows) * kIdxD * sizeof(float);
        const size_t slab_slot_bytes = optc::paged_kv_align_up(static_cast<size_t>(kNumLayers) * idx_k_raw_layer_bytes);
        optc::LazySlotStateSlab slab;
        optc::SlotStateSlabConfig scfg{};
        scfg.max_slots  = kMaxSlots;
        scfg.slot_bytes = slab_slot_bytes;
        CHECK(slab.init(scfg), "Migration slab init(%s) failed", mc.tag);
        for (int s = 0; s < kMaxSlots; ++s) {
            void* p = nullptr;
            CHECK(slab.acquire_slot(s, p, true), "Migration acquire_slot(%d) failed", s);
        }
        CHECK(slab.sync_slot_ptrs_to_device(), "Migration sync_slot_ptrs failed");

        // Allocate canary Slot 1 pages FIRST so Slot 0 gets non-zero physical pages
        std::vector<int32_t> p_canary, p_slot0;
        CHECK(pool.alloc_pages_for_slot(1, 2, p_canary), "alloc canary slot 1 failed");
        CHECK(pool.alloc_pages_for_slot(0, kNPgs, p_slot0), "alloc slot 0 failed");
        CHECK(pool.sync_all_block_tables_to_device(), "sync block tables failed");

        const fb::FlashNextBatchQsaKvDesc kv_desc = fb::to_fn_batch_qsa_kv_desc(pool.device_view());
        fb::FlashNextBatchStateSlabDesc sdesc{};
        sdesc.d_slot_ptrs           = slab.d_slot_ptrs();
        sdesc.off_idx_k_raw         = 0;
        sdesc.idx_k_raw_layer_bytes = idx_k_raw_layer_bytes;
        sdesc.n_qsa_layers          = kNumLayers;
        sdesc.max_slots             = kMaxSlots;

        const size_t page_bytes = pool.stats().page_stride_bytes;
        CHECK_CUDA(cudaMemset(kv_desc.pool_base + static_cast<size_t>(p_canary[0]) * page_bytes, 0xA5, page_bytes));
        std::vector<uint8_t> canary_before(page_bytes);
        CHECK_CUDA(cudaMemcpy(canary_before.data(),
                              kv_desc.pool_base + static_cast<size_t>(p_canary[0]) * page_bytes,
                              page_bytes, cudaMemcpyDeviceToHost));

        std::array<uint8_t*, kNumLayers> solo_kvq{};
        std::array<float*,   kNumLayers> solo_sc{}, solo_iksc{}, solo_ikraw{};
        std::array<int32_t*, kNumLayers> solo_iki8{}, solo_tpids{};
        std::array<__half*,  kNumLayers> solo_ktail{}, solo_vtail{};

        int32_t* d_solo_id_pt = nullptr;
        const int32_t h_id_pt[6] = {0, 1, 2, 3, 4, 5};
        CHECK_CUDA(cudaMalloc(&d_solo_id_pt, 6 * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_solo_id_pt, h_id_pt, 6 * sizeof(int32_t), cudaMemcpyHostToDevice));

        __half *d_QG = nullptr, *d_K = nullptr, *d_V = nullptr, *d_IX = nullptr;
        __nv_bfloat16 *d_Qtmp = nullptr, *d_Gtmp = nullptr, *d_Kbf = nullptr, *d_Vbf = nullptr;
        int32_t *d_stags = nullptr, *d_ptags = nullptr, *d_Qi8tmp = nullptr;
        float* d_Qsctmp = nullptr;
        CHECK_CUDA(cudaMalloc(&d_QG, 512ULL * 2 * C_q * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_K, 512ULL * C_kv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_V, 512ULL * C_kv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_IX, 512ULL * C_ix * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_Qtmp, 512ULL * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Gtmp, 512ULL * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Kbf, 512ULL * C_kv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Vbf, 512ULL * C_kv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_stags, 512 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ptags, 512 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Qi8tmp, 512ULL * kIdxH * (kIdxD / 4) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Qsctmp, 512ULL * kIdxH * sizeof(float)));

        std::vector<fb::FlashNextSoloQsaLayerSrc> h_srcs(kNumLayers);
        for (int qi = 0; qi < kNumLayers; ++qi) {
            CHECK_CUDA(cudaMalloc(&solo_kvq[qi], static_cast<size_t>(kNPgs + 1) * sb[0]));
            CHECK_CUDA(cudaMalloc(&solo_sc[qi], static_cast<size_t>(kNPgs + 1) * sb[1]));
            CHECK_CUDA(cudaMalloc(&solo_iki8[qi], static_cast<size_t>(kNPgs + 1) * sb[2]));
            CHECK_CUDA(cudaMalloc(&solo_iksc[qi], static_cast<size_t>(kNPgs + 1) * sb[3]));
            CHECK_CUDA(cudaMalloc(&solo_ikraw[qi], static_cast<size_t>(kRawRingCap) * kIdxD * sizeof(float)));
            CHECK_CUDA(cudaMemset(solo_kvq[qi], 0, static_cast<size_t>(kNPgs + 1) * sb[0]));
            CHECK_CUDA(cudaMemset(solo_sc[qi], 0, static_cast<size_t>(kNPgs + 1) * sb[1]));
            CHECK_CUDA(cudaMemset(solo_iki8[qi], 0, static_cast<size_t>(kNPgs + 1) * sb[2]));
            CHECK_CUDA(cudaMemset(solo_iksc[qi], 0, static_cast<size_t>(kNPgs + 1) * sb[3]));
            CHECK_CUDA(cudaMemset(solo_ikraw[qi], 0, static_cast<size_t>(kRawRingCap) * kIdxD * sizeof(float)));

            fl::RollingTailViewPod tv{nullptr, nullptr, nullptr, 0};
            if (mc.tail_pages > 0) {
                CHECK_CUDA(cudaMalloc(&solo_ktail[qi], static_cast<size_t>(mc.tail_pages) * kHkv * 512 * kQsaD * sizeof(__half)));
                CHECK_CUDA(cudaMalloc(&solo_vtail[qi], static_cast<size_t>(mc.tail_pages) * kHkv * 512 * kQsaD * sizeof(__half)));
                CHECK_CUDA(cudaMalloc(&solo_tpids[qi], static_cast<size_t>(mc.tail_pages) * sizeof(int32_t)));
                CHECK_CUDA(cudaMemset(solo_ktail[qi], 0, static_cast<size_t>(mc.tail_pages) * kHkv * 512 * kQsaD * sizeof(__half)));
                CHECK_CUDA(cudaMemset(solo_vtail[qi], 0, static_cast<size_t>(mc.tail_pages) * kHkv * 512 * kQsaD * sizeof(__half)));
                tv = fl::RollingTailViewPod{solo_ktail[qi], solo_vtail[qi], solo_tpids[qi], mc.tail_pages};
                fl::qsa_k4v4_tail_reset(tv, nullptr);
            }

            // Populate solo KV up to committed_pos = 1026 in chunks
            const uint32_t seed_qi = 0x44556677u ^ static_cast<uint32_t>(qi * 997 + mc.tail_pages * 17);
            for (int p0 = 0; p0 < kCommittedPos; p0 += 512) {
                const int n = std::min(512, kCommittedPos - p0);
                std::vector<int32_t> h_st(n, qi), h_pt(n);
                for (int i = 0; i < n; ++i) h_pt[i] = p0 + i;
                CHECK_CUDA(cudaMemcpy(d_stags, h_st.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_ptags, h_pt.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
                fill_fn_qsa_inputs_kernel<<<n, 256>>>(d_QG, d_K, d_V, d_IX, d_stags, d_ptags, n, kHq, kHkv, seed_qi);

                CHECK_CUDA(fl::qsa_qk_norm_rope(
                    d_QG, d_K, d_qn, d_kn, d_ptags, d_Qtmp, d_Gtmp, d_Kbf,
                    n, kHq, kHkv, kRopeTheta, kEps, nullptr));
                fl::f16_to_bf16(d_V, d_Vbf, n * C_kv, nullptr);
                fl::qsa_k4v4_tail_write_kv(
                    d_Kbf, d_Vbf, tv, solo_kvq[qi], solo_sc[qi], d_solo_id_pt, d_ptags, n, kHkv, nullptr);
                CHECK_CUDA(fl::indexer_q_norm_rope_quant(
                    d_IX, d_iqn, d_ptags, d_Qi8tmp, d_Qsctmp, solo_ikraw[qi],
                    n, kRopeTheta, kEps, kRawRingMask, true, nullptr));
                fl::idx_pool_dev_pos(
                    solo_ikraw[qi], d_ikn, solo_iki8[qi], solo_iksc[qi],
                    d_ptags, n, (kNPgs + 1) * 128, kRopeTheta, kEps, kRawRingMask, nullptr);
            }

            h_srcs[qi].kv_k4v4      = solo_kvq[qi];
            h_srcs[qi].kv_sc        = solo_sc[qi];
            h_srcs[qi].idx_k_i8     = solo_iki8[qi];
            h_srcs[qi].idx_k_sc     = solo_iksc[qi];
            h_srcs[qi].idx_k_raw    = solo_ikraw[qi];
            h_srcs[qi].k4_k_tail    = solo_ktail[qi];
            h_srcs[qi].k4_v_tail    = solo_vtail[qi];
            h_srcs[qi].k4_tail_pids = solo_tpids[qi];
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        fb::FlashNextSoloQsaLayerSrc* d_srcs = nullptr;
        CHECK_CUDA(cudaMalloc(&d_srcs, kNumLayers * sizeof(fb::FlashNextSoloQsaLayerSrc)));
        CHECK_CUDA(cudaMemcpy(d_srcs, h_srcs.data(), kNumLayers * sizeof(fb::FlashNextSoloQsaLayerSrc), cudaMemcpyHostToDevice));

        // Execute migration into Slot 0!
        fb::launch_fn_migrate_solo_qsa_kv_to_paged(
            d_srcs, kv_desc, sdesc, /*slot_id=*/0, kCommittedPos,
            kHkv, kIdxD, kRawRingMask, mc.tail_pages);
        CHECK_CUDA(cudaDeviceSynchronize());

        // 1) Neighbor canary Slot 1 untouched
        std::vector<uint8_t> canary_after(page_bytes);
        CHECK_CUDA(cudaMemcpy(canary_after.data(),
                              kv_desc.pool_base + static_cast<size_t>(p_canary[0]) * page_bytes,
                              page_bytes, cudaMemcpyDeviceToHost));
        CHECK(count_byte_diffs(canary_before, canary_after) == 0, "Migration(%s) mutated canary slot 1!", mc.tag);

        // 2) Byte-exact checks on cold KV pages, quantized live FP16 tail pages, all indexer pages, and partial idx_k_raw[0..1]
        for (int qi = 0; qi < kNumLayers; ++qi) {
            if (mc.tail_pages > 0) {
                quantize_fp16_tail_to_k4v4_ref_kernel<<<dim3(mc.tail_pages, kHkv, 128), 128>>>(
                    solo_ktail[qi], solo_vtail[qi], solo_tpids[qi],
                    reinterpret_cast<uint32_t*>(solo_kvq[qi]), solo_sc[qi], mc.tail_pages, kHkv, kCommittedPos);
                CHECK_CUDA(cudaDeviceSynchronize());
            }
            for (int lp = 0; lp < kNPgs; ++lp) {
                const int phys = p_slot0[lp];
                const uint8_t* dst_layer = kv_desc.pool_base
                    + static_cast<size_t>(phys) * kv_desc.page_stride_bytes
                    + static_cast<size_t>(qi) * kv_desc.layer_stride_bytes;

                std::vector<uint8_t> g0(sb[0]), r0(sb[0]), g1(sb[1]), r1(sb[1]);
                CHECK_CUDA(cudaMemcpy(g0.data(), dst_layer + kv_desc.sub_offsets[0], sb[0], cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(r0.data(), solo_kvq[qi] + static_cast<size_t>(lp) * sb[0], sb[0], cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(g1.data(), dst_layer + kv_desc.sub_offsets[1], sb[1], cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(r1.data(), reinterpret_cast<const uint8_t*>(solo_sc[qi]) + static_cast<size_t>(lp) * sb[1], sb[1], cudaMemcpyDeviceToHost));
                CHECK(count_byte_diffs(g0, r0) == 0 && count_byte_diffs(g1, r1) == 0,
                      "Migration(%s) K4V4 byte diff on qi=%d lp=%d", mc.tag, qi, lp);

                std::vector<uint8_t> g2(sb[2]), r2(sb[2]), g3(sb[3]), r3(sb[3]);
                CHECK_CUDA(cudaMemcpy(g2.data(), dst_layer + kv_desc.sub_offsets[2], sb[2], cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(r2.data(), reinterpret_cast<const uint8_t*>(solo_iki8[qi]) + static_cast<size_t>(lp) * sb[2], sb[2], cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(g3.data(), dst_layer + kv_desc.sub_offsets[3], sb[3], cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(r3.data(), reinterpret_cast<const uint8_t*>(solo_iksc[qi]) + static_cast<size_t>(lp) * sb[3], sb[3], cudaMemcpyDeviceToHost));
                CHECK(count_byte_diffs(g2, r2) == 0 && count_byte_diffs(g3, r3) == 0,
                      "Migration(%s) indexer byte diff on qi=%d lp=%d", mc.tag, qi, lp);
            }

            std::vector<float> got_raw(2 * kIdxD), ref_raw(2 * kIdxD);
            const uint8_t* dst_raw = static_cast<const uint8_t*>(slab.slot_ptr(0)) + qi * idx_k_raw_layer_bytes;
            CHECK_CUDA(cudaMemcpy(got_raw.data(), dst_raw, 2 * kIdxD * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ref_raw.data(), solo_ikraw[qi] + 1024ULL * kIdxD, 2 * kIdxD * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffMetrics dr = compare_f32(got_raw.data(), ref_raw.data(), 2 * kIdxD);
            CHECK(dr.diff_bits == 0, "Migration(%s) partial idx_k_raw diff_bits=%zu on qi=%d", mc.tag, dr.diff_bits, qi);
        }

        // 3) Follow-up 4-token decode crossing block 256 boundary (pos 1026..1029) on qi=1
        const int qi = 1;
        const uint32_t seed_qi = 0x44556677u ^ static_cast<uint32_t>(qi * 997 + mc.tail_pages * 17);

        int32_t *d_r2s1 = nullptr, *d_rpos1 = nullptr;
        __nv_bfloat16* d_Y_got = nullptr;
        float* d_Y_ref_f32 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_r2s1, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_rpos1, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Y_got, C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y_ref_f32, C_q * sizeof(float)));

        const int32_t zero_slot = 0;
        CHECK_CUDA(cudaMemcpy(d_r2s1, &zero_slot, sizeof(int32_t), cudaMemcpyHostToDevice));
        const fl::RollingTailViewPod no_tail{nullptr, nullptr, nullptr, 0};

        for (int pos = kCommittedPos; pos < kCommittedPos + 4; ++pos) {
            CHECK_CUDA(cudaMemcpy(d_stags, &qi, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ptags, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rpos1, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_fn_qsa_inputs_kernel<<<1, 256>>>(d_QG, d_K, d_V, d_IX, d_stags, d_ptags, 1, kHq, kHkv, seed_qi);

            fb::launch_fn_batch_qsa_norm_rope_scatter_k4v4(
                d_QG, d_K, d_V, d_Qtmp, d_Gtmp, d_qn, d_kn, kv_desc, qi,
                d_r2s1, d_rpos1, 1, kHq, kHkv, kRopeTheta, kEps);
            fb::launch_fn_batch_qsa_idx_k_pack_decode(
                d_IX, d_ikn, sdesc, kv_desc, qi, d_r2s1, d_rpos1, 1, kIdxH, kIdxD, kRopeTheta, kEps);

            // Solo step (tail_pages=0 on already-quantized solo K4V4 buffers)
            CHECK_CUDA(fl::qsa_qk_norm_rope(
                d_QG, d_K, d_qn, d_kn, d_rpos1, d_Qtmp, d_Gtmp, d_Kbf, 1, kHq, kHkv, kRopeTheta, kEps, nullptr));
            fl::f16_to_bf16(d_V, d_Vbf, C_kv, nullptr);
            fl::qsa_k4v4_tail_write_kv(
                d_Kbf, d_Vbf, no_tail, solo_kvq[qi], solo_sc[qi], d_solo_id_pt, d_rpos1, 1, kHkv, nullptr);
            CHECK_CUDA(fl::indexer_q_norm_rope_quant(
                d_IX, d_iqn, d_rpos1, d_Qi8tmp, d_Qsctmp, solo_ikraw[qi], 1, kRopeTheta, kEps, kRawRingMask, true, nullptr));
            fl::idx_pool_dev_pos(
                solo_ikraw[qi], d_ikn, solo_iki8[qi], solo_iksc[qi],
                d_rpos1, 1, (kNPgs + 1) * 128, kRopeTheta, kEps, kRawRingMask, nullptr);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Verify boundary indexer block 256 (tokens 1024..1027 -> lp=2, blk=0) matches solo exact
        const int phys2 = p_slot0[2];
        const uint8_t* p2_layer = kv_desc.pool_base
            + static_cast<size_t>(phys2) * kv_desc.page_stride_bytes
            + static_cast<size_t>(qi) * kv_desc.layer_stride_bytes;
        std::vector<int32_t> got_b256(kIdxD / 4), ref_b256(kIdxD / 4);
        float got_sc256 = 0.0f, ref_sc256 = 0.0f;
        CHECK_CUDA(cudaMemcpy(got_b256.data(), p2_layer + kv_desc.sub_offsets[2], (kIdxD / 4) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref_b256.data(), solo_iki8[qi] + 256ULL * (kIdxD / 4), (kIdxD / 4) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&got_sc256, p2_layer + kv_desc.sub_offsets[3], sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&ref_sc256, solo_iksc[qi] + 256, sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(std::fabs(got_sc256 - ref_sc256) < 1e-6f && got_b256 == ref_b256,
              "Migration(%s) boundary indexer block 256 mismatch (sc %.6f vs %.6f)", mc.tag, got_sc256, ref_sc256);

        // Verify follow-up batched K4V4 decode attention at pos=1029
        fb::launch_fn_batch_qsa_k4v4_decode(
            d_Qtmp, d_Gtmp, nullptr, kv_desc, qi, d_r2s1, d_rpos1, nullptr, 512, nullptr, 0, 1, d_Y_got, 1, kHq, kHkv);
        exact_fp32_k4v4_attn_ref_kernel<<<dim3(1, kHq), 32>>>(
            d_Qtmp, reinterpret_cast<const uint32_t*>(solo_kvq[qi]), solo_sc[qi],
            d_solo_id_pt, d_rpos1, nullptr, 513, 512, d_Gtmp, nullptr, d_Y_ref_f32, 1, kHq, kHkv, scale);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> gy(C_q);
        std::vector<float> ry(C_q);
        CHECK_CUDA(cudaMemcpy(gy.data(), d_Y_got, C_q * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ry.data(), d_Y_ref_f32, C_q * sizeof(float), cudaMemcpyDeviceToHost));
        const DiffMetrics dm = compare_bf16_vs_f32(gy.data(), ry.data(), C_q);
        const float tol = (mc.tail_pages > 0) ? 2e-3f : 1.5e-3f;
        CHECK(dm.n_nan_inf == 0 && dm.max_abs < tol && dm.cos_sim > 0.9995,
              "Migration(%s) follow-up attn FAIL: max_abs=%.3e cos=%.7f", mc.tag, dm.max_abs, dm.cos_sim);

        std::printf("  [PASS] Migration(%-18s): idx_b256=EXACT follow_up_attn_max=%.3e cos=%.7f canary=0B\n",
                    mc.tag, dm.max_abs, dm.cos_sim);

        // Cleanup
        CHECK_CUDA(cudaFree(d_srcs));
        CHECK_CUDA(cudaFree(d_solo_id_pt));
        CHECK_CUDA(cudaFree(d_QG));
        CHECK_CUDA(cudaFree(d_K));
        CHECK_CUDA(cudaFree(d_V));
        CHECK_CUDA(cudaFree(d_IX));
        CHECK_CUDA(cudaFree(d_Qtmp));
        CHECK_CUDA(cudaFree(d_Gtmp));
        CHECK_CUDA(cudaFree(d_Kbf));
        CHECK_CUDA(cudaFree(d_Vbf));
        CHECK_CUDA(cudaFree(d_stags));
        CHECK_CUDA(cudaFree(d_ptags));
        CHECK_CUDA(cudaFree(d_Qi8tmp));
        CHECK_CUDA(cudaFree(d_Qsctmp));
        CHECK_CUDA(cudaFree(d_r2s1));
        CHECK_CUDA(cudaFree(d_rpos1));
        CHECK_CUDA(cudaFree(d_Y_got));
        CHECK_CUDA(cudaFree(d_Y_ref_f32));
        for (int q2 = 0; q2 < kNumLayers; ++q2) {
            CHECK_CUDA(cudaFree(solo_kvq[q2]));
            CHECK_CUDA(cudaFree(solo_sc[q2]));
            CHECK_CUDA(cudaFree(solo_iki8[q2]));
            CHECK_CUDA(cudaFree(solo_iksc[q2]));
            CHECK_CUDA(cudaFree(solo_ikraw[q2]));
            if (solo_ktail[q2]) CHECK_CUDA(cudaFree(solo_ktail[q2]));
            if (solo_vtail[q2]) CHECK_CUDA(cudaFree(solo_vtail[q2]));
            if (solo_tpids[q2]) CHECK_CUDA(cudaFree(solo_tpids[q2]));
        }
        for (int s = 0; s < kMaxSlots; ++s) {
            pool.release_slot_pages(s, 0, false);
            slab.release_slot(s);
        }
        pool.evict_all_prefix_cache();
        CHECK(pool.trim_unused_vmm_tail() && slab.trim_unused_tail(), "Migration trim failed");
        CHECK(pool.stats().active_pages == 0 && pool.stats().leased_pages == 0, "Migration pool leak!");
    }

    CHECK_CUDA(cudaFree(d_qn));
    CHECK_CUDA(cudaFree(d_kn));
    CHECK_CUDA(cudaFree(d_iqn));
    CHECK_CUDA(cudaFree(d_ikn));
}

// ============================================================================
// SUITE 5 — Coalesced Multi-Slot `DirectNvmePleStore` + `ple_ngram_row_ids_euclid`
// ============================================================================
static std::string make_temp_ple_path() {
#ifdef _WIN32
    char buf[MAX_PATH] = {};
    DWORD n = GetTempPathA(MAX_PATH, buf);
    std::string dir = (n > 0 && n < MAX_PATH) ? std::string(buf) : std::string(".\\");
    return dir + "phylotic_fn_batch_ple_" + std::to_string(GetCurrentProcessId()) + ".ple";
#else
    return "/tmp/phylotic_fn_batch_ple_" + std::to_string(static_cast<long>(getpid())) + ".ple";
#endif
}

struct TempPleFileGuard {
    std::string path;
    explicit TempPleFileGuard(std::string p) : path(std::move(p)) {}
    ~TempPleFileGuard() noexcept {
        if (!path.empty()) std::remove(path.c_str());
    }
    TempPleFileGuard(const TempPleFileGuard&) = delete;
    TempPleFileGuard& operator=(const TempPleFileGuard&) = delete;
};

static uint64_t splitmix64_word(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static void run_suite5_coalesced_nvme_ple() {
    std::printf("\n=== [SUITE 5] Coalesced Multi-Slot DirectNvmePleStore + ple_ngram_row_ids_euclid ===\n");
    constexpr int      kHeads      = 16;
    constexpr int      kRowBytes   = 62; // 31 x uint16
    constexpr int      kRowWords   = 31;
    constexpr uint64_t kTotalRows  = 8192;
    constexpr uint64_t kDataOffset = 8192;
    constexpr int32_t  kEosId      = 504;
    const int64_t head_sizes[kHeads] = {
        449, 457, 461, 463, 467, 479, 487, 491,
        499, 503, 509, 521, 523, 541, 547, 557
    };
    const int64_t multipliers[3] = {23703573157769LL, 20109073645365LL, 8052911324071LL};

    optc::PleHashParams hp{};
    hp.eos        = kEosId;
    hp.total_rows = kTotalRows;
    hp.shard_rows = 64;
    hp.valid      = true;
    int64_t acc_off = 0;
    for (int i = 0; i < 3; ++i) hp.multipliers[i] = multipliers[i];
    for (int h = 0; h < kHeads; ++h) {
        hp.head_sizes[h]   = head_sizes[h];
        hp.head_offsets[h] = acc_off;
        acc_off += head_sizes[h];
    }

    // Build deterministic synthetic `OPNG3v01` `.ple` payload + 4 KiB aligned EOF
    const size_t data_bytes = static_cast<size_t>(kTotalRows) * kRowBytes;
    std::vector<uint8_t> table_bytes(data_bytes);
    for (size_t i = 0; i < data_bytes; ++i) {
        const uint64_t w = splitmix64_word((i >> 3) ^ 0x517CC1B727220A95ULL);
        table_bytes[i] = static_cast<uint8_t>((w >> ((i & 7ULL) * 8ULL)) & 0xFFULL);
    }

    optc::OpNg3Header hdr{};
    std::memcpy(hdr.magic, optc::kOpNg3Magic, 8);
    hdr.version          = optc::kOpNg3Version;
    hdr.flags            = 0;
    hdr.trellis_k        = 3;
    hdr.head_dim         = optc::kOpNg3HeadDim;
    hdr.row_bytes        = kRowBytes;
    hdr.num_heads        = kHeads;
    hdr.n_shards         = 128;
    hdr.mul1_magic       = optc::kOpNg3Mul1Magic;
    hdr.eos_token_id     = kEosId;
    hdr.ngram_size       = 3;
    hdr.shard_rows       = 64;
    hdr.total_rows       = kTotalRows;
    hdr.data_offset      = kDataOffset;
    hdr.data_bytes       = data_bytes;
    hdr.head_bias_offset = 512;
    hdr.head_bias_bytes  = 16ULL * 160ULL * sizeof(uint16_t);
    for (int i = 0; i < 3; ++i) hdr.multipliers[i] = multipliers[i];
    for (int h = 0; h < kHeads; ++h) {
        hdr.head_sizes[h]   = hp.head_sizes[h];
        hdr.head_offsets[h] = hp.head_offsets[h];
    }
    hdr.header_crc_fnv1a = optc::ple_fnv1a_64(&hdr, offsetof(optc::OpNg3Header, header_crc_fnv1a));

    TempPleFileGuard guard(make_temp_ple_path());
    {
        std::ofstream out(guard.path, std::ios::binary | std::ios::trunc);
        CHECK(static_cast<bool>(out), "Cannot create synthetic ng3 .ple file");
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        std::vector<uint8_t> pad(static_cast<size_t>(kDataOffset) - sizeof(hdr), 0u);
        out.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
        out.write(reinterpret_cast<const char*>(table_bytes.data()), static_cast<std::streamsize>(table_bytes.size()));
        const size_t cur_sz = static_cast<size_t>(kDataOffset) + table_bytes.size();
        const size_t aligned_eof = (cur_sz + 4095ULL) & ~4095ULL;
        if (aligned_eof > cur_sz) {
            std::vector<uint8_t> z(aligned_eof - cur_sz, 0u);
            out.write(reinterpret_cast<const char*>(z.data()), static_cast<std::streamsize>(z.size()));
        }
        out.flush();
        CHECK(static_cast<bool>(out), "Failed writing synthetic ng3 .ple file");
    }

    // 5A. Verify signed Euclidean mod differs from unsigned `%` on negative mixed hashes
    //     and that `fl::ple_store_compute_euclid_row_ids` matches `optc::ple_ngram_row_ids_euclid` bit-for-bit!
    fl::PleStoreHandle* h_ple = fl::ple_store_create();
    CHECK(h_ple != nullptr, "ple_store_create failed");
    (void)fl::ple_store_open_ng3(h_ple, guard.path.c_str(), /*max_cache_bytes=*/128ULL << 10, /*staging_max_rows=*/4096, false);
    CHECK(fl::ple_store_eos(h_ple) == kEosId, "ple_store_eos mismatch: %d != %d", fl::ple_store_eos(h_ple), kEosId);

    int signed_vs_unsigned_diffs = 0;
    {
        const int32_t probe_toks[8] = {1000001, 2000003, 123456, 248319, 77777, 199999, 42, 248000};
        uint64_t rids_euclid[8 * kHeads]{}, rids_bridge[8 * kHeads]{}, rids_unsigned[8 * kHeads]{};
        const optc::PleNgramHistory h0 = optc::PleNgramHistory::start(kEosId);
        optc::ple_ngram_row_ids_euclid(hp, probe_toks, 8, h0, rids_euclid);
        fl::ple_store_compute_euclid_row_ids(h_ple, probe_toks, 8, fl::PleNgramHistoryPod{h0.prev1, h0.prev2}, rids_bridge);
        optc::ple_ngram_row_ids(hp, probe_toks, 8, h0, rids_unsigned);
        for (int i = 0; i < 8 * kHeads; ++i) {
            CHECK(rids_euclid[i] == rids_bridge[i], "ple_store_compute_euclid_row_ids mismatch @ %d", i);
            CHECK(rids_euclid[i] < kTotalRows, "Euclidean row_id OOB @ %d", i);
            if (rids_euclid[i] != rids_unsigned[i]) ++signed_vs_unsigned_diffs;
        }
        CHECK(signed_vs_unsigned_diffs > 0, "Expected signed Euclidean mod to differ from unsigned %% on high-bit hashes");
    }

    // Open a direct `DirectNvmePleStore` with bounded 128 KiB CLOCK cache to assert `batch_dedup_saved > 0`
    optc::DirectNvmePleStore nvme;
    optc::DirectNvmeCacheConfig dcfg{};
    dcfg.max_cache_bytes        = 128ULL << 10;
    dcfg.row_bytes              = kRowBytes;
    dcfg.io_queue_depth         = 64;
    dcfg.io_submit_threads      = 4;
    dcfg.io_min_parallel_reads  = 8;
    dcfg.staging_max_rows       = 4096;
    dcfg.use_direct_io          = true;
    dcfg.strict_direct_io       = false;
    nvme.open_flat(guard.path, kDataOffset, kTotalRows, dcfg);

    cudaStream_t st_ple = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st_ple));
    uint16_t* d_ple_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ple_dst, 4096ULL * kRowWords * sizeof(uint16_t)));

    // 5B. Multi-Slot Bucketed Decode (`B = 16`, 4 dummy `-1` rows copying row 0 + duplicate slots -> dedup!)
    {
        constexpr int B = 16;
        const int32_t r2s[B] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, -1, -1, -1, -1};
        std::vector<optc::PleNgramHistory> slot_hist(12, optc::PleNgramHistory::start(kEosId));
        std::vector<optc::PleNgramHistory> solo_hist = slot_hist;

        uint32_t rng = 0x55551234u;
        for (int step = 0; step < 3; ++step) {
            std::vector<int32_t> flat_toks(B, 0);
            for (int r = 0; r < B; ++r) {
                if (r2s[r] >= 0) {
                    // Make slots 0, 1, 2 share identical tokens so intra-batch dedup fires alongside dummy rows!
                    flat_toks[r] = (r < 3) ? (100 + step * 7) : static_cast<int32_t>(33 + (xorshift32(rng) % 450));
                }
            }
            std::vector<uint64_t> batch_rids(B * kHeads, 0ULL);
            for (int r = 0; r < B; ++r) {
                const int sid = r2s[r];
                if (sid >= 0) {
                    fl::ple_store_compute_euclid_row_ids(
                        h_ple, &flat_toks[r], 1,
                        fl::PleNgramHistoryPod{slot_hist[sid].prev1, slot_hist[sid].prev2},
                        batch_rids.data() + static_cast<size_t>(r) * kHeads);
                    slot_hist[sid] = slot_hist[sid].advanced(&flat_toks[r], 1, kEosId);
                } else {
                    std::memcpy(batch_rids.data() + static_cast<size_t>(r) * kHeads, batch_rids.data(), kHeads * sizeof(uint64_t));
                }
            }

            // Coalesced fetch via BOTH `DirectNvmePleStore::fetch_rows_async_h2d` AND `fl::ple_store_fetch_row_ids_async_h2d`
            nvme.fetch_rows_async_h2d(batch_rids.data(), B * kHeads, d_ple_dst, st_ple);
            CHECK_CUDA(cudaStreamSynchronize(st_ple));
            std::vector<uint8_t> got_nvme(B * kHeads * kRowBytes);
            CHECK_CUDA(cudaMemcpy(got_nvme.data(), d_ple_dst, got_nvme.size(), cudaMemcpyDeviceToHost));

            fl::ple_store_fetch_row_ids_async_h2d(h_ple, batch_rids.data(), B * kHeads, d_ple_dst, st_ple);
            CHECK_CUDA(cudaStreamSynchronize(st_ple));
            std::vector<uint8_t> got_bridge(B * kHeads * kRowBytes);
            CHECK_CUDA(cudaMemcpy(got_bridge.data(), d_ple_dst, got_bridge.size(), cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(got_nvme, got_bridge) == 0, "Decode step %d nvme vs bridge byte diff!", step);

            // Byte-exact verify against per-slot solo `ple_ngram_row_ids_euclid` + raw file bytes!
            for (int r = 0; r < B; ++r) {
                const int sid = r2s[r];
                if (sid < 0) continue;
                uint64_t solo_rids[kHeads]{};
                optc::ple_ngram_row_ids_euclid(hp, &flat_toks[r], 1, solo_hist[sid], solo_rids);
                solo_hist[sid] = solo_hist[sid].advanced(&flat_toks[r], 1, kEosId);
                for (int h = 0; h < kHeads; ++h) {
                    const uint8_t* got_ptr = got_bridge.data() + (static_cast<size_t>(r) * kHeads + h) * kRowBytes;
                    const uint8_t* exp_ptr = table_bytes.data() + solo_rids[h] * kRowBytes;
                    CHECK(std::memcmp(got_ptr, exp_ptr, kRowBytes) == 0,
                          "Decode PLE byte mismatch step=%d r=%d h=%d", step, r, h);
                }
            }
        }
    }

    // 5C. Ragged Varlen Prefill (8 seqs, total T=128, shared prefix across seqs 0..3 -> dedup!)
    {
        nvme.clear_cache();
        nvme.reset_stats();
        const int lens[8] = {1, 3, 8, 12, 16, 20, 28, 40}; // sum = 128
        int total_T = 0;
        std::vector<int> row_start(9, 0);
        for (int s = 0; s < 8; ++s) { total_T += lens[s]; row_start[s + 1] = total_T; }

        uint32_t rng = 0x55559999u;
        std::vector<int32_t> flat_toks(total_T);
        std::vector<int32_t> shared_pref(40);
        for (int i = 0; i < 40; ++i) shared_pref[i] = 40 + (i * 11) % 400;
        for (int s = 0; s < 8; ++s) {
            for (int i = 0; i < lens[s]; ++i) {
                flat_toks[row_start[s] + i] = (s < 4 && i < 8)
                    ? shared_pref[i]
                    : static_cast<int32_t>(33 + (xorshift32(rng) % 450));
            }
        }

        std::vector<uint64_t> var_rids(static_cast<size_t>(total_T) * kHeads, 0ULL);
        for (int s = 0; s < 8; ++s) {
            const int beg = row_start[s];
            const int len = lens[s];
            const fl::PleNgramHistoryPod h0{kEosId, kEosId};
            fl::ple_store_compute_euclid_row_ids(
                h_ple, flat_toks.data() + beg, len, h0, var_rids.data() + static_cast<size_t>(beg) * kHeads);
        }

        nvme.fetch_rows_async_h2d(var_rids.data(), total_T * kHeads, d_ple_dst, st_ple);
        CHECK_CUDA(cudaStreamSynchronize(st_ple));
        std::vector<uint8_t> got_var(static_cast<size_t>(total_T) * kHeads * kRowBytes);
        CHECK_CUDA(cudaMemcpy(got_var.data(), d_ple_dst, got_var.size(), cudaMemcpyDeviceToHost));

        const auto st_nvme = nvme.stats();
        CHECK(st_nvme.batch_dedup_saved > 0, "Expected DirectNvmePleStore batch_dedup_saved > 0, got 0!");

        for (int s = 0; s < 8; ++s) {
            const int beg = row_start[s];
            const int len = lens[s];
            std::vector<uint64_t> solo_rids(static_cast<size_t>(len) * kHeads);
            optc::ple_ngram_row_ids_euclid(
                hp, flat_toks.data() + beg, len, optc::PleNgramHistory::start(kEosId), solo_rids.data());
            for (int i = 0; i < len * kHeads; ++i) {
                const uint8_t* got_ptr = got_var.data() + (static_cast<size_t>(beg) * kHeads + i) * kRowBytes;
                const uint8_t* exp_ptr = table_bytes.data() + solo_rids[i] * kRowBytes;
                CHECK(std::memcmp(got_ptr, exp_ptr, kRowBytes) == 0,
                      "Varlen PLE byte mismatch seq=%d idx=%d", s, i);
            }
        }

        // 5D. CoW 512-tok boundary restore & c=1 -> c=2 handoff `PleNgramHistory` exact parity
        std::vector<int32_t> seq520(520);
        for (int i = 0; i < 520; ++i) seq520[i] = 35 + ((i * 29 + 7) % 450);
        std::vector<uint64_t> full_rids(520ULL * kHeads);
        optc::ple_ngram_row_ids_euclid(hp, seq520.data(), 520, optc::PleNgramHistory::start(kEosId), full_rids.data());

        const optc::PleNgramHistory cow_hist   = optc::PleNgramHistory::start(kEosId).advanced(seq520.data(), 512, kEosId);
        const optc::PleNgramHistory promo_hist = optc::PleNgramHistory::start(kEosId).advanced(seq520.data(), 516, kEosId);
        std::vector<uint64_t> cow_tail_rids(8ULL * kHeads), promo_tail_rids(4ULL * kHeads);
        fl::ple_store_compute_euclid_row_ids(
            h_ple, seq520.data() + 512, 8, fl::PleNgramHistoryPod{cow_hist.prev1, cow_hist.prev2}, cow_tail_rids.data());
        fl::ple_store_compute_euclid_row_ids(
            h_ple, seq520.data() + 516, 4, fl::PleNgramHistoryPod{promo_hist.prev1, promo_hist.prev2}, promo_tail_rids.data());
        for (size_t i = 0; i < cow_tail_rids.size(); ++i) {
            CHECK(cow_tail_rids[i] == full_rids[512ULL * kHeads + i], "CoW 512-tok PleNgramHistory restore mismatch @ %zu", i);
        }
        for (size_t i = 0; i < promo_tail_rids.size(); ++i) {
            CHECK(promo_tail_rids[i] == full_rids[516ULL * kHeads + i], "Promotion c=1->c=2 PleNgramHistory handoff mismatch @ %zu", i);
        }

        std::printf("  [PASS] Coalesced Multi-Slot DirectNvmePleStore (decode+dummy, varlen T=128, CoW-512, promo): "
                    "0 byte diffs, batch_dedup_saved=%llu, euclid_vs_unsigned_diffs=%d\n",
                    static_cast<unsigned long long>(st_nvme.batch_dedup_saved), signed_vs_unsigned_diffs);
    }

    CHECK_CUDA(cudaFree(d_ple_dst));
    CHECK_CUDA(cudaStreamDestroy(st_ple));
    nvme.close();
    fl::ple_store_destroy(h_ple);
}

// ============================================================================
// SUITE 6 — Sparse CSR Penalties + Overflow (>65536) + Greedy Skip + Philox4x32-10 Sampler
// ============================================================================
static inline float philox4x32_10_gumbel_cpu(uint64_t seed, uint32_t abs_pos, uint32_t token_id) noexcept {
    uint32_t c0 = token_id;
    uint32_t c1 = abs_pos;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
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
    return -std::log(-std::log(u));
}

static int32_t cpu_exact_sample_row(
    const float* logits_in,
    int V,
    const fb::FlashNextBatchSampleParamsDevice& p,
    int32_t abs_pos,
    const fb::FlashNextSparsePenaltyEntry* pen_entries,
    int n_pen,
    bool use_pen
) {
    std::vector<float> row(logits_in, logits_in + V);
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    if (use_pen && !greedy && pen_entries != nullptr) {
        const bool has_rep = (p.repetition_penalty > 0.0f && p.repetition_penalty != 1.0f);
        for (int i = 0; i < n_pen; ++i) {
            const int tok = pen_entries[i].token_id;
            const int cnt = pen_entries[i].count;
            if (tok < 0 || tok >= V || cnt <= 0) continue;
            float v = row[tok];
            if (has_rep) {
                v = (v > 0.0f) ? (v / p.repetition_penalty) : (v * p.repetition_penalty);
            }
            v -= (p.presence_penalty + p.frequency_penalty * static_cast<float>(cnt));
            row[tok] = v;
        }
    }

    const int K = greedy ? 1 : std::min(std::max(p.top_k, 1), std::min(fb::kFnBatchSamplerMaxTopK, V));
    std::vector<std::pair<float, int32_t>> items(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        float v = row[i];
        if (std::isnan(v)) v = -3.402823466e+38f;
        else if (v == 0.0f) v = 0.0f;
        if (v < -3.402823466e+38f) v = -3.402823466e+38f;
        items[static_cast<size_t>(i)] = {v, i};
    }
    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    std::partial_sort(items.begin(), items.begin() + K, items.end(), cmp);

    if (greedy || K == 1) return items[0].second;

    const float inv_t = 1.0f / std::max(p.temperature, 1e-5f);
    const float v0 = items[0].first;
    float w[fb::kFnBatchSamplerMaxTopK]{};
    float sum_p = 0.0f;
    for (int k = 0; k < K; ++k) {
        w[k] = std::exp((items[static_cast<size_t>(k)].first - v0) * inv_t);
        sum_p += w[k];
    }

    int eff_k = K;
    if (p.min_p > 0.0f) {
        const float min_thresh = p.min_p * w[0];
        int mk = 1;
        for (int k = 1; k < eff_k; ++k) {
            if (w[k] >= min_thresh) mk = k + 1;
            else break;
        }
        eff_k = mk;
    }
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        const float p_thresh = p.top_p * sum_p;
        float cum = 0.0f;
        int pk = 1;
        for (int k = 0; k < eff_k; ++k) {
            if (k > 0 && cum >= p_thresh) break;
            cum += w[k];
            pk = k + 1;
        }
        eff_k = pk;
    }

    float best_sc = -3.402823466e+38f;
    int32_t best_tok = items[0].second;
    for (int k = 0; k < eff_k; ++k) {
        const int32_t tid = items[static_cast<size_t>(k)].second;
        const float sc = (items[static_cast<size_t>(k)].first - v0) * inv_t
                       + philox4x32_10_gumbel_cpu(p.seed, static_cast<uint32_t>(abs_pos), static_cast<uint32_t>(tid));
        if (sc > best_sc || (sc == best_sc && tid < best_tok)) {
            best_sc = sc;
            best_tok = tid;
        }
    }
    return best_tok;
}

static void run_suite6_penalties_and_sampler() {
    std::printf("\n=== [SUITE 6] Sparse CSR Penalties + Overflow (>65536) + Greedy Skip + Philox4x32-10 Sampler ===\n");
    uint32_t rng = 0x60607070u;

    // --- 6A. Heterogeneous Per-Row Sampler Parity vs CPU Exact Ref & Solo `fl::sample_logits` ---
    for (int V : {248320, 10003}) {
        const int n_emit = 16;
        std::vector<float> h_logits(static_cast<size_t>(n_emit) * V);
        for (int e = 0; e < n_emit; ++e) {
            float* row = h_logits.data() + static_cast<size_t>(e) * V;
            if (e == 1) {
                std::fill(row, row + V, 1.25f);
            } else if (e == 2) {
                for (int i = 0; i < V; ++i) row[i] = -6.0f - rand_uniform(rng) * 2.0f;
                row[0] = -0.0f;
                row[1] = +0.0f;
                row[4123] = 7.25f;
                row[8888] = 7.25f;
                row[9999] = 7.25f;
            } else if (e == 11) {
                // Adversarial `tot > 256 && sh_cand_k[0] != tk` stress row (K=64, 1 peak + >256 ties in chunk 0):
                // Exercises `fn_batch_sample_stage1_kernel` 4-wave `step_one` compaction without SMEM overflow!
                std::fill(row, row + V, -2.0f);
                const int tie_end = std::min(V, 4096);
                std::fill(row, row + tie_end, 2.0f);
                row[7] = 5.0f;
            } else {
                for (int i = 0; i < V; ++i) row[i] = (rand_uniform(rng) - 0.5f) * 8.0f;
                for (int k = 0; k < 72; ++k) {
                    const int idx = (k * 137 + e * 53 + 11) % V;
                    row[idx] = 11.5f - 0.16f * static_cast<float>(k);
                }
            }
        }

        std::vector<fb::FlashNextBatchSampleParamsDevice> h_params(n_emit);
        std::vector<int32_t> h_es(n_emit), h_ep(n_emit), h_up(n_emit, 0), h_off(n_emit + 1, 0);
        std::vector<fb::FlashNextSparsePenaltyEntry> h_ent;

        for (int e = 0; e < n_emit; ++e) {
            h_es[e] = (e == 5 || e == 13) ? -1 : e;
            h_ep[e] = 17 + e * 31;
            auto& p = h_params[e];
            p.pos   = 999 + e;
            p.seed  = 0xCAFE0000ULL + static_cast<uint64_t>(e) * 7919ULL;

            if (e <= 3) {
                p.temperature = 0.0f; p.top_k = 1; p.top_p = 1.0f; p.min_p = 0.0f;
            } else if (e < 8) {
                p.temperature        = 0.65f + 0.15f * static_cast<float>(e - 4);
                p.top_k              = (e == 4) ? 8 : 20;
                p.top_p              = (e == 6) ? 0.85f : 0.95f;
                p.min_p              = 0.0f;
                p.repetition_penalty = (e == 7) ? 1.25f : 1.0f;
                p.presence_penalty   = (e == 7) ? 0.35f : 0.0f;
                p.frequency_penalty  = (e == 7) ? 0.20f : 0.0f;
                h_up[e]              = (e == 7) ? 1 : 0;
            } else {
                p.temperature        = 0.45f + 0.10f * static_cast<float>(e - 8);
                p.top_k              = (e % 2 == 0) ? 40 : 64;
                p.top_p              = (e % 3 == 0) ? 0.90f : 1.0f;
                p.min_p              = 0.02f + 0.04f * static_cast<float>(e - 8);
                p.repetition_penalty = (e % 2 == 0) ? 1.30f : 1.15f;
                p.presence_penalty   = (e % 3 == 0) ? 0.50f : 0.20f;
                p.frequency_penalty  = 0.15f * static_cast<float>((e % 4) + 1);
                h_up[e]              = 1;
            }

            h_off[e] = static_cast<int32_t>(h_ent.size());
            if (h_up[e] || h_es[e] < 0) {
                for (int k = 0; k < 20; ++k) {
                    const int tok = (k * 137 + e * 53 + 11) % V;
                    h_ent.push_back({tok, (k % 5) + 1});
                }
                h_ent.push_back({(e * 97 + 3) % V, 3});
            }
        }
        h_off[n_emit] = static_cast<int32_t>(h_ent.size());

        float *d_logits = nullptr, *d_logits_orig = nullptr, *d_bv = nullptr;
        int32_t *d_bi = nullptr, *d_es = nullptr, *d_ep = nullptr, *d_out = nullptr, *d_off = nullptr, *d_up = nullptr;
        fb::FlashNextBatchSampleParamsDevice* d_sp = nullptr;
        fb::FlashNextSparsePenaltyEntry* d_ent = nullptr;
        int32_t *h_mapped = nullptr, *d_mapped = nullptr;

        CHECK_CUDA(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_logits_orig, h_logits.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bv, static_cast<size_t>(n_emit) * 64ULL * 64ULL * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bi, static_cast<size_t>(n_emit) * 64ULL * 64ULL * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_sp, static_cast<size_t>(n_emit) * sizeof(fb::FlashNextBatchSampleParamsDevice)));
        CHECK_CUDA(cudaMalloc(&d_es, static_cast<size_t>(n_emit) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ep, static_cast<size_t>(n_emit) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(n_emit) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_off, static_cast<size_t>(n_emit + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_up, static_cast<size_t>(n_emit) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ent, std::max<size_t>(1, h_ent.size()) * sizeof(fb::FlashNextSparsePenaltyEntry)));
        CHECK_CUDA(cudaHostAlloc(&h_mapped, static_cast<size_t>(n_emit) * sizeof(int32_t), cudaHostAllocMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&d_mapped, h_mapped, 0));

        CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_logits_orig, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sp, h_params.data(), h_params.size() * sizeof(fb::FlashNextBatchSampleParamsDevice), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_es, h_es.data(), h_es.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ep, h_ep.data(), h_ep.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (!h_ent.empty()) {
            CHECK_CUDA(cudaMemcpy(d_ent, h_ent.data(), h_ent.size() * sizeof(fb::FlashNextSparsePenaltyEntry), cudaMemcpyHostToDevice));
        }
        std::fill(h_mapped, h_mapped + n_emit, -999);

        fb::FlashNextBatchSparsePenalties pen{d_ent, d_off, d_up};
        fb::launch_fn_batch_apply_sparse_penalties(d_logits, d_sp, d_es, pen, n_emit, V);
        fb::launch_fn_batch_sample(d_logits, d_bv, d_bi, d_sp, d_ep, d_es, d_out, d_mapped, n_emit, V);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t> got_tok(n_emit);
        CHECK_CUDA(cudaMemcpy(got_tok.data(), d_out, n_emit * sizeof(int32_t), cudaMemcpyDeviceToHost));

        // Verify dummy emit rows left logits untouched and wrote -1 to BOTH device & mapped host
        for (int e : {5, 13}) {
            CHECK(got_tok[e] == -1 && h_mapped[e] == -1,
                  "Dummy emit row %d expected -1, got dev=%d mapped=%d", e, got_tok[e], h_mapped[e]);
            std::vector<float> got_row(V);
            CHECK_CUDA(cudaMemcpy(got_row.data(), d_logits + static_cast<size_t>(e) * V, V * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(compare_f32(got_row.data(), h_logits.data() + static_cast<size_t>(e) * V, V).diff_bits == 0,
                  "Dummy emit row %d logits mutated!", e);
        }

        // Cross-check EVERY active row against BOTH CPU exact ref AND solo `fl::sample_logits`!
        int32_t *d_solo_counts = nullptr, *d_solo_up = nullptr, *d_solo_out = nullptr, *d_solo_bi = nullptr;
        float* d_solo_bv = nullptr;
        fl::SampleParamsDevice* d_solo_sp = nullptr;
        CHECK_CUDA(cudaMalloc(&d_solo_counts, static_cast<size_t>(V) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_solo_up, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_solo_out, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_solo_bv, 64ULL * 64ULL * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_solo_bi, 64ULL * 64ULL * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_solo_sp, sizeof(fl::SampleParamsDevice)));

        for (int e = 0; e < n_emit; ++e) {
            if (h_es[e] < 0) continue;
            CHECK(got_tok[e] == h_mapped[e], "Mapped host out mismatch row %d: dev=%d mapped=%d",
                  e, got_tok[e], h_mapped[e]);
            const int32_t exp_tok = cpu_exact_sample_row(
                h_logits.data() + static_cast<size_t>(e) * V, V, h_params[e], h_ep[e],
                h_ent.data() + h_off[e], h_off[e + 1] - h_off[e], h_up[e] != 0);
            CHECK(got_tok[e] == exp_tok,
                  "Sampler CPU parity FAIL V=%d row=%d: got=%d exp=%d (temp=%.2f k=%d min_p=%.2f top_p=%.2f)",
                  V, e, got_tok[e], exp_tok, h_params[e].temperature, h_params[e].top_k, h_params[e].min_p, h_params[e].top_p);

            // Solo `fl::sample_logits` parity check (on unpenalized original logits + dense token_counts!)
            const bool is_greedy = (h_params[e].temperature <= 0.0f || h_params[e].top_k <= 1);
            fl::SampleParamsDevice ssp{};
            ssp.top_k              = h_params[e].top_k;
            ssp.temperature        = h_params[e].temperature;
            ssp.top_p              = h_params[e].top_p;
            ssp.min_p              = h_params[e].min_p;
            ssp.seed               = h_params[e].seed;
            ssp.presence_penalty   = h_params[e].presence_penalty;
            ssp.frequency_penalty  = h_params[e].frequency_penalty;
            ssp.repetition_penalty = h_params[e].repetition_penalty;
            CHECK_CUDA(cudaMemcpy(d_solo_sp, &ssp, sizeof(ssp), cudaMemcpyHostToDevice));

            const int32_t up_val = is_greedy ? 0 : h_up[e];
            CHECK_CUDA(cudaMemcpy(d_solo_up, &up_val, sizeof(int32_t), cudaMemcpyHostToDevice));
            if (up_val != 0) {
                std::vector<int32_t> h_cnt(V, 0);
                for (int idx = h_off[e]; idx < h_off[e + 1]; ++idx) {
                    if (h_ent[idx].token_id >= 0 && h_ent[idx].token_id < V) {
                        h_cnt[h_ent[idx].token_id] = h_ent[idx].count;
                    }
                }
                CHECK_CUDA(cudaMemcpy(d_solo_counts, h_cnt.data(), static_cast<size_t>(V) * sizeof(int32_t), cudaMemcpyHostToDevice));
            }
            fl::sample_logits(
                d_logits_orig + static_cast<size_t>(e) * V,
                up_val ? d_solo_counts : nullptr,
                d_solo_sp,
                up_val ? d_solo_up : nullptr,
                d_ep + e,
                d_solo_bv, d_solo_bi, d_solo_out, nullptr,
                1, V, is_greedy, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            int32_t solo_tok = -1;
            CHECK_CUDA(cudaMemcpy(&solo_tok, d_solo_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK(got_tok[e] == solo_tok,
                  "Sampler SOLO parity FAIL V=%d row=%d (greedy=%d k=%d min_p=%.2f): batch=%d solo=%d",
                  V, e, int(is_greedy), h_params[e].top_k, h_params[e].min_p, got_tok[e], solo_tok);
        }

        // Also test `d_emit_pos == nullptr` fallback (uses `d_params[e].pos`)
        fb::launch_fn_batch_sample(d_logits, d_bv, d_bi, d_sp, nullptr, d_es, d_out, nullptr, n_emit, V);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(got_tok.data(), d_out, n_emit * sizeof(int32_t), cudaMemcpyDeviceToHost));
        const int32_t exp_fb = cpu_exact_sample_row(
            h_logits.data() + 4ULL * V, V, h_params[4], h_params[4].pos, nullptr, 0, false);
        CHECK(got_tok[4] == exp_fb, "d_emit_pos==nullptr fallback mismatch: got=%d exp=%d", got_tok[4], exp_fb);

        CHECK_CUDA(cudaFree(d_logits));
        CHECK_CUDA(cudaFree(d_logits_orig));
        CHECK_CUDA(cudaFree(d_bv));
        CHECK_CUDA(cudaFree(d_bi));
        CHECK_CUDA(cudaFree(d_sp));
        CHECK_CUDA(cudaFree(d_es));
        CHECK_CUDA(cudaFree(d_ep));
        CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaFree(d_off));
        CHECK_CUDA(cudaFree(d_up));
        CHECK_CUDA(cudaFree(d_ent));
        CHECK_CUDA(cudaFreeHost(h_mapped));
        CHECK_CUDA(cudaFree(d_solo_counts));
        CHECK_CUDA(cudaFree(d_solo_up));
        CHECK_CUDA(cudaFree(d_solo_out));
        CHECK_CUDA(cudaFree(d_solo_bv));
        CHECK_CUDA(cudaFree(d_solo_bi));
        CHECK_CUDA(cudaFree(d_solo_sp));
        std::printf("  [PASS] Sampler + Sparse Penalties V=%6d (16 rows vs CPU & solo sample_logits): 16/16 EXACT\n", V);
    }

    // --- 6B. CSR Overflow Test: 70,000 > kFnBatchGraphPenEntriesCap (65,536) ---
    {
        const int V = 248320;
        const int n_emit = 8;
        const int per_row = 8750; // 70,000 entries > 65,536!
        std::vector<float> h_logits(static_cast<size_t>(n_emit) * V, -2.0f);
        std::vector<fb::FlashNextBatchSampleParamsDevice> h_sp(n_emit);
        std::vector<int32_t> h_es(n_emit), h_up(n_emit, 1), h_off(n_emit + 1, 0);
        std::vector<fb::FlashNextSparsePenaltyEntry> h_ent;
        h_ent.reserve(static_cast<size_t>(n_emit) * per_row);

        for (int e = 0; e < n_emit; ++e) {
            h_es[e] = e;
            h_sp[e].temperature        = 0.01f;
            h_sp[e].top_k              = 2;
            h_sp[e].top_p              = 1.0f;
            h_sp[e].min_p              = 0.0f;
            h_sp[e].seed               = 12345ULL + static_cast<uint64_t>(e);
            h_sp[e].repetition_penalty = 2.0f;
            h_sp[e].presence_penalty   = 5.0f;
            h_sp[e].frequency_penalty  = 1.0f;
            h_off[e] = static_cast<int32_t>(h_ent.size());

            const int base_tok  = e * 25000;
            const int peak_tok  = base_tok + per_row - 1;
            const int runner_up = base_tok + per_row + 5;
            h_logits[static_cast<size_t>(e) * V + peak_tok]  = 10.0f; // 10/2 - 5 - 3 = -3 < 4
            h_logits[static_cast<size_t>(e) * V + runner_up] = 4.0f;
            for (int k = 0; k < per_row; ++k) {
                h_ent.push_back({base_tok + k, (k == per_row - 1) ? 3 : 1});
            }
        }
        h_off[n_emit] = static_cast<int32_t>(h_ent.size());
        CHECK(static_cast<int>(h_ent.size()) == 70000 && static_cast<int>(h_ent.size()) > fb::kFnBatchGraphPenEntriesCap,
              "Overflow count check failed");

        float *d_logits = nullptr, *d_bv = nullptr;
        int32_t *d_bi = nullptr, *d_es = nullptr, *d_out = nullptr, *d_off = nullptr, *d_up = nullptr;
        fb::FlashNextBatchSampleParamsDevice* d_sp = nullptr;
        fb::FlashNextSparsePenaltyEntry* d_ent = nullptr;
        CHECK_CUDA(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bv, static_cast<size_t>(n_emit) * 64ULL * 64ULL * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bi, static_cast<size_t>(n_emit) * 64ULL * 64ULL * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_sp, h_sp.size() * sizeof(fb::FlashNextBatchSampleParamsDevice)));
        CHECK_CUDA(cudaMalloc(&d_es, h_es.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_out, h_es.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_off, h_off.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_up, h_up.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ent, h_ent.size() * sizeof(fb::FlashNextSparsePenaltyEntry)));

        CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(fb::FlashNextBatchSampleParamsDevice), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_es, h_es.data(), h_es.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ent, h_ent.data(), h_ent.size() * sizeof(fb::FlashNextSparsePenaltyEntry), cudaMemcpyHostToDevice));

        fb::FlashNextBatchSparsePenalties pen{d_ent, d_off, d_up};
        fb::launch_fn_batch_apply_sparse_penalties(d_logits, d_sp, d_es, pen, n_emit, V);
        fb::launch_fn_batch_sample(d_logits, d_bv, d_bi, d_sp, nullptr, d_es, d_out, nullptr, n_emit, V);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t> got_tok(n_emit);
        CHECK_CUDA(cudaMemcpy(got_tok.data(), d_out, n_emit * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int e = 0; e < n_emit; ++e) {
            const int exp_tok = e * 25000 + per_row + 5;
            CHECK(got_tok[e] == exp_tok, "Penalty overflow row %d failed: got=%d exp=%d", e, got_tok[e], exp_tok);
        }

        CHECK_CUDA(cudaFree(d_logits));
        CHECK_CUDA(cudaFree(d_bv));
        CHECK_CUDA(cudaFree(d_bi));
        CHECK_CUDA(cudaFree(d_sp));
        CHECK_CUDA(cudaFree(d_es));
        CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaFree(d_off));
        CHECK_CUDA(cudaFree(d_up));
        CHECK_CUDA(cudaFree(d_ent));
        std::printf("  [PASS] Sparse Penalty Overflow (70,000 > 65,536 entries): 8/8 rows exact, 0 truncation\n");
    }

    // --- 6C. Greedy Penalty Skip Parity (`temp <= 0 || top_k <= 1` MUST skip penalties!) ---
    {
        const int V = 10003;
        const int n_emit = 3;
        std::vector<float> h_logits(static_cast<size_t>(n_emit) * V, -2.0f);
        std::vector<fb::FlashNextBatchSampleParamsDevice> h_sp(n_emit);
        const std::vector<int32_t> h_es  = {0, 1, 2};
        const std::vector<int32_t> h_up  = {1, 1, 1};
        const std::vector<int32_t> h_off = {0, 1, 2, 3};
        const std::vector<fb::FlashNextSparsePenaltyEntry> h_ent = {{42, 5}, {42, 5}, {42, 5}};

        for (int e = 0; e < n_emit; ++e) {
            h_logits[static_cast<size_t>(e) * V + 42] = 10.0f;
            h_logits[static_cast<size_t>(e) * V + 99] = 4.0f;
            h_sp[e].repetition_penalty = 2.5f;
            h_sp[e].presence_penalty   = 6.0f;
            h_sp[e].frequency_penalty  = 2.0f;
            h_sp[e].top_p              = 1.0f;
            h_sp[e].min_p              = 0.0f;
            h_sp[e].seed               = 777ULL;
        }
        h_sp[0].temperature = 0.0f;  h_sp[0].top_k = 40; // greedy -> skip
        h_sp[1].temperature = 0.8f;  h_sp[1].top_k = 1;  // greedy -> skip
        h_sp[2].temperature = 0.01f; h_sp[2].top_k = 2;  // stochastic -> apply

        float *d_logits = nullptr, *d_bv = nullptr;
        int32_t *d_bi = nullptr, *d_es = nullptr, *d_out = nullptr, *d_off = nullptr, *d_up = nullptr;
        fb::FlashNextBatchSampleParamsDevice* d_sp = nullptr;
        fb::FlashNextSparsePenaltyEntry* d_ent = nullptr;
        CHECK_CUDA(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bv, static_cast<size_t>(n_emit) * 64ULL * 64ULL * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bi, static_cast<size_t>(n_emit) * 64ULL * 64ULL * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_sp, h_sp.size() * sizeof(fb::FlashNextBatchSampleParamsDevice)));
        CHECK_CUDA(cudaMalloc(&d_es, h_es.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_out, h_es.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_off, h_off.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_up, h_up.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ent, h_ent.size() * sizeof(fb::FlashNextSparsePenaltyEntry)));

        CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(fb::FlashNextBatchSampleParamsDevice), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_es, h_es.data(), h_es.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ent, h_ent.data(), h_ent.size() * sizeof(fb::FlashNextSparsePenaltyEntry), cudaMemcpyHostToDevice));

        fb::FlashNextBatchSparsePenalties pen{d_ent, d_off, d_up};
        fb::launch_fn_batch_apply_sparse_penalties(d_logits, d_sp, d_es, pen, n_emit, V);
        fb::launch_fn_batch_sample(d_logits, d_bv, d_bi, d_sp, nullptr, d_es, d_out, nullptr, n_emit, V);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t> got_tok(n_emit);
        std::vector<float> got_logits(h_logits.size());
        CHECK_CUDA(cudaMemcpy(got_tok.data(), d_out, n_emit * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_logits.data(), d_logits, got_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(got_tok[0] == 42 && got_logits[42] == 10.0f, "6C temp=0 must skip penalties");
        CHECK(got_tok[1] == 42 && got_logits[V + 42] == 10.0f, "6C temp>0 top_k=1 must skip penalties");
        CHECK(got_tok[2] == 99 && got_logits[2 * V + 42] < 0.0f, "6C temp>0 top_k=2 must apply penalties");

        CHECK_CUDA(cudaFree(d_logits));
        CHECK_CUDA(cudaFree(d_bv));
        CHECK_CUDA(cudaFree(d_bi));
        CHECK_CUDA(cudaFree(d_sp));
        CHECK_CUDA(cudaFree(d_es));
        CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaFree(d_off));
        CHECK_CUDA(cudaFree(d_up));
        CHECK_CUDA(cudaFree(d_ent));
        std::printf("  [PASS] Greedy Penalty Skip Parity (temp=0 & temp>0 top_k=1 untouched; top_k=2 penalized): 3/3 EXACT\n");
    }
}

// ============================================================================
// SUITE 7 — 2-Segment Bucketed Decode CUDA Graph Capture & 10x Replay Determinism
// ============================================================================
static void run_suite7_2seg_cuda_graph_determinism() {
    std::printf("\n=== [SUITE 7] 2-Segment Bucketed Decode CUDA Graph Capture & 10x Replay Determinism ===\n");
    constexpr int kMaxSlots  = 64;
    constexpr int kPleC      = 1024;
    constexpr int kHk        = 2;
    constexpr int kHv        = 6;
    constexpr int kD         = 128;
    constexpr int kCk        = kHk * kD;
    constexpr int kCv        = kHv * kD;
    constexpr int kCqkv      = 2 * kCk + kCv;
    constexpr int kQsaHq     = 24;
    constexpr int kQsaHkv    = 2;
    constexpr int kCq        = kQsaHq * kQsaD;
    constexpr int kCkv       = kQsaHkv * kQsaD;
    constexpr int kCix       = (kIdxH + 1) * kIdxD;
    constexpr int kVocab     = 4096;
    constexpr int kScoresSt  = 256;
    constexpr int kBbudget   = 512;
    constexpr int kSblkStr   = kBbudget + 1;
    constexpr int kReplays   = 10;

    // Unified per-slot recurrent slab (2 GDN layers: L0 in pre_ple, L1 in post_ple!)
    const size_t gdn_s_bytes  = static_cast<size_t>(kHv) * kD * kD * sizeof(float);
    const size_t gdn_c_bytes  = 3ULL * static_cast<size_t>(kCqkv) * sizeof(__nv_bfloat16);
    const size_t ple_c_bytes  = static_cast<size_t>(kPleC) * fb::kFnBatchPleConvStateLen * sizeof(__half);
    const size_t idx_r_bytes  = static_cast<size_t>(fb::kFnBatchIdxKRawRows) * kIdxD * sizeof(float);
    const size_t off_gdn_S    = 0;
    const size_t off_gdn_conv = optc::paged_kv_align_up(2ULL * gdn_s_bytes);
    const size_t off_ple_conv = optc::paged_kv_align_up(off_gdn_conv + 2ULL * gdn_c_bytes);
    const size_t off_idx_raw  = optc::paged_kv_align_up(off_ple_conv + ple_c_bytes);
    const size_t slot_bytes   = optc::paged_kv_align_up(off_idx_raw + idx_r_bytes);

    optc::LazySlotStateSlab slab;
    optc::SlotStateSlabConfig scfg{};
    scfg.max_slots  = kMaxSlots;
    scfg.slot_bytes = slot_bytes;
    CHECK(slab.init(scfg), "Graph slab init failed");
    std::vector<void*> slot_ptrs(kMaxSlots, nullptr);
    for (int s = 0; s < kMaxSlots; ++s) {
        CHECK(slab.acquire_slot(s, slot_ptrs[s], true), "Graph acquire_slot(%d) failed", s);
    }
    CHECK(slab.sync_slot_ptrs_to_device(), "Graph sync_slot_ptrs failed");

    optc::VmmPagedBlockPool pool;
    optc::PagedKvPoolConfig pcfg{};
    pcfg.max_slots          = kMaxSlots;
    pcfg.max_pages_per_slot = 2;
    pcfg.total_pages        = kMaxSlots;
    pcfg.page_tokens        = kPageTokens;
    pcfg.num_layers         = 1;
    pcfg.num_sub_tensors    = 4;
    pcfg.sub_tensor_bytes   = fn_qsa_k4v4_sub_bytes(kQsaHkv);
    CHECK(pool.init(pcfg), "Graph pool init failed");
    for (int s = 0; s < kMaxSlots; ++s) {
        std::vector<int32_t> pages;
        CHECK(pool.alloc_pages_for_slot(s, 1, pages), "Graph alloc page slot %d failed", s);
    }
    CHECK(pool.sync_all_block_tables_to_device(), "Graph sync block tables failed");

    const fb::FlashNextBatchQsaKvDesc kv_desc = fb::to_fn_batch_qsa_kv_desc(pool.device_view());
    fb::FlashNextBatchStateSlabDesc sdesc{};
    sdesc.d_slot_ptrs           = slab.d_slot_ptrs();
    sdesc.off_gdn_S             = off_gdn_S;
    sdesc.gdn_s_layer_bytes     = gdn_s_bytes;
    sdesc.off_gdn_conv          = off_gdn_conv;
    sdesc.gdn_conv_layer_bytes  = gdn_c_bytes;
    sdesc.off_ple_conv          = off_ple_conv;
    sdesc.off_idx_k_raw         = off_idx_raw;
    sdesc.idx_k_raw_layer_bytes = idx_r_bytes;
    sdesc.n_gdn_layers          = 2;
    sdesc.n_qsa_layers          = 1;
    sdesc.max_slots             = kMaxSlots;

    // Fixed-address device buffers (shared across buckets up to B=64)
    fb::FlashNextBatchStepMetaDevice* d_meta = nullptr;
    fb::FlashNextBatchSampleParamsDevice* d_sp = nullptr;
    fb::FlashNextSparsePenaltyEntry* d_pen_ent = nullptr;
    int32_t *d_pen_off = nullptr, *d_pen_up = nullptr, *d_out_tok = nullptr;
    int32_t *d_Qi8 = nullptr, *d_sblks = nullptr, *d_bi = nullptr;
    float *d_Qsc = nullptr, *d_logits = nullptr, *d_logits_init = nullptr, *d_bv = nullptr;
    float *d_ple_gated = nullptr, *d_decay = nullptr, *d_beta = nullptr, *d_norm_w = nullptr;
    float *d_qgam = nullptr, *d_kgam = nullptr, *d_iqn = nullptr, *d_ikn = nullptr;
    __half *d_ple_w = nullptr, *d_ple_norm = nullptr, *h_ple_norm_pinned = nullptr;
    __half *d_qkv_raw = nullptr, *d_gZ = nullptr, *d_gY0 = nullptr, *d_gY1 = nullptr;
    __half *d_QG = nullptr, *d_qK = nullptr, *d_qV = nullptr, *d_IX = nullptr, *d_scores = nullptr;
    __nv_bfloat16 *d_X_hc4 = nullptr, *d_gdn_w = nullptr, *d_gQ = nullptr, *d_gK = nullptr, *d_gV = nullptr;
    __nv_bfloat16 *d_qQ = nullptr, *d_qG = nullptr, *d_qY = nullptr;
    void* d_split = nullptr;

    const size_t split_bytes = fb::fn_batch_qsa_split_scratch_bytes(kMaxSlots, kQsaHq, 4);
    CHECK_CUDA(cudaMalloc(&d_meta, sizeof(fb::FlashNextBatchStepMetaDevice)));
    CHECK_CUDA(cudaMalloc(&d_sp, kMaxSlots * sizeof(fb::FlashNextBatchSampleParamsDevice)));
    CHECK_CUDA(cudaMalloc(&d_pen_ent, kMaxSlots * 4 * sizeof(fb::FlashNextSparsePenaltyEntry)));
    CHECK_CUDA(cudaMalloc(&d_pen_off, (kMaxSlots + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pen_up, kMaxSlots * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_tok, kMaxSlots * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_Qi8, static_cast<size_t>(kMaxSlots) * kIdxH * (kIdxD / 4) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sblks, static_cast<size_t>(kMaxSlots) * kSblkStr * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_bi, static_cast<size_t>(kMaxSlots) * 64ULL * 64ULL * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_Qsc, static_cast<size_t>(kMaxSlots) * kIdxH * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_logits, static_cast<size_t>(kMaxSlots) * kVocab * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_logits_init, static_cast<size_t>(kMaxSlots) * kVocab * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bv, static_cast<size_t>(kMaxSlots) * 64ULL * 64ULL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ple_gated, static_cast<size_t>(kMaxSlots) * kPleC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_decay, static_cast<size_t>(kMaxSlots) * kHv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_beta, static_cast<size_t>(kMaxSlots) * kHv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_norm_w, kD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_qgam, kQsaD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kgam, kQsaD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_iqn, kIdxD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ikn, kIdxD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ple_w, static_cast<size_t>(kPleC) * 4 * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_ple_norm, static_cast<size_t>(kMaxSlots) * kPleC * sizeof(__half)));
    CHECK_CUDA(cudaHostAlloc(&h_ple_norm_pinned, static_cast<size_t>(kMaxSlots) * kPleC * sizeof(__half), cudaHostAllocDefault));
    CHECK_CUDA(cudaMalloc(&d_qkv_raw, static_cast<size_t>(kMaxSlots) * kCqkv * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_gZ, static_cast<size_t>(kMaxSlots) * kCv * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_gY0, static_cast<size_t>(kMaxSlots) * kCv * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_gY1, static_cast<size_t>(kMaxSlots) * kCv * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_QG, static_cast<size_t>(kMaxSlots) * 2 * kCq * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_qK, static_cast<size_t>(kMaxSlots) * kCkv * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_qV, static_cast<size_t>(kMaxSlots) * kCkv * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_IX, static_cast<size_t>(kMaxSlots) * kCix * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_scores, static_cast<size_t>(kMaxSlots) * kScoresSt * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_X_hc4, static_cast<size_t>(kMaxSlots) * kPleC * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gdn_w, static_cast<size_t>(kCqkv) * 4 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gQ, static_cast<size_t>(kMaxSlots) * kCk * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gK, static_cast<size_t>(kMaxSlots) * kCk * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gV, static_cast<size_t>(kMaxSlots) * kCv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qQ, static_cast<size_t>(kMaxSlots) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qG, static_cast<size_t>(kMaxSlots) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qY, static_cast<size_t>(kMaxSlots) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_split, split_bytes));

    uint32_t rng = 0x70708080u;
    auto upload_rand_bf16 = [&](__nv_bfloat16* dst, size_t n, float scale_v) {
        std::vector<__nv_bfloat16> h(n);
        for (auto& v : h) v = __float2bfloat16_rn(rand_sym(rng, scale_v));
        CHECK_CUDA(cudaMemcpy(dst, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    };
    auto upload_rand_fp16 = [&](__half* dst, size_t n, float scale_v) {
        std::vector<__half> h(n);
        for (auto& v : h) v = __float2half_rn(rand_sym(rng, scale_v));
        CHECK_CUDA(cudaMemcpy(dst, h.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
    };
    auto upload_rand_f32 = [&](float* dst, size_t n, float lo, float hi) {
        std::vector<float> h(n);
        for (auto& v : h) v = lo + (hi - lo) * rand_uniform(rng);
        CHECK_CUDA(cudaMemcpy(dst, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    };

    upload_rand_fp16(d_ple_w, static_cast<size_t>(kPleC) * 4, 0.3f);
    for (size_t i = 0; i < static_cast<size_t>(kMaxSlots) * kPleC; ++i) {
        h_ple_norm_pinned[i] = __float2half_rn(rand_sym(rng, 0.3f));
    }
    upload_rand_f32(d_ple_gated, static_cast<size_t>(kMaxSlots) * kPleC, -0.3f, 0.3f);
    upload_rand_bf16(d_gdn_w, static_cast<size_t>(kCqkv) * 4, 0.3f);
    upload_rand_fp16(d_qkv_raw, static_cast<size_t>(kMaxSlots) * kCqkv, 0.25f);
    upload_rand_fp16(d_gZ, static_cast<size_t>(kMaxSlots) * kCv, 0.5f);
    upload_rand_fp16(d_QG, static_cast<size_t>(kMaxSlots) * 2 * kCq, 0.5f);
    upload_rand_fp16(d_qK, static_cast<size_t>(kMaxSlots) * kCkv, 0.25f);
    upload_rand_fp16(d_qV, static_cast<size_t>(kMaxSlots) * kCkv, 0.10f);
    upload_rand_fp16(d_IX, static_cast<size_t>(kMaxSlots) * kCix, 0.5f);
    upload_rand_f32(d_decay, static_cast<size_t>(kMaxSlots) * kHv, -0.40f, -0.05f);
    upload_rand_f32(d_beta, static_cast<size_t>(kMaxSlots) * kHv, 0.05f, 0.35f);
    upload_rand_f32(d_norm_w, kD, 0.8f, 1.2f);
    upload_rand_f32(d_qgam, kQsaD, 0.8f, 1.2f);
    upload_rand_f32(d_kgam, kQsaD, 0.8f, 1.2f);
    upload_rand_f32(d_iqn, kIdxD, 0.8f, 1.2f);
    upload_rand_f32(d_ikn, kIdxD, 0.8f, 1.2f);
    upload_rand_f32(d_logits_init, static_cast<size_t>(kMaxSlots) * kVocab, -4.0f, 4.0f);

    std::vector<fb::FlashNextBatchSampleParamsDevice> h_sp(kMaxSlots);
    std::vector<fb::FlashNextSparsePenaltyEntry> h_pent(kMaxSlots * 4);
    std::vector<int32_t> h_poff(kMaxSlots + 1, 0), h_pup(kMaxSlots, 1);
    for (int i = 0; i < kMaxSlots; ++i) {
        h_sp[i].temperature        = (i % 3 == 0) ? 0.0f : 0.7f;
        h_sp[i].top_k              = (i % 3 == 0) ? 1 : 32;
        h_sp[i].top_p              = 0.9f;
        h_sp[i].min_p              = 0.05f;
        h_sp[i].repetition_penalty = 1.2f;
        h_sp[i].presence_penalty   = 0.25f;
        h_sp[i].frequency_penalty  = 0.10f;
        h_sp[i].seed               = 0xBEEF0000ULL + static_cast<uint64_t>(i);
        h_poff[i] = i * 4;
        for (int k = 0; k < 4; ++k) h_pent[i * 4 + k] = {(i * 29 + k * 7) % kVocab, k + 1};
    }
    h_poff[kMaxSlots] = kMaxSlots * 4;
    CHECK_CUDA(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(fb::FlashNextBatchSampleParamsDevice), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pen_ent, h_pent.data(), h_pent.size() * sizeof(fb::FlashNextSparsePenaltyEntry), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pen_off, h_poff.data(), h_poff.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pen_up, h_pup.data(), h_pup.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t st_main = nullptr, st_ple = nullptr;
    cudaEvent_t ev_ple_ready = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st_main));
    CHECK_CUDA(cudaStreamCreate(&st_ple));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_ple_ready, cudaEventDisableTiming));

    const int buckets[] = {2, 8, 16, 32, 64};
    const int canary_slot = kMaxSlots - 1;
    const size_t page_bytes = pool.stats().page_stride_bytes;

    for (int B : buckets) {
        fb::FlashNextBatchStepMetaDevice init_meta{};
        for (int r = 0; r < B; ++r) {
            init_meta.row_to_slot[r]  = -1;
            init_meta.row_pos[r]      = 0;
            init_meta.emit_slot_id[r] = -1;
            init_meta.emit_pos[r]     = 0;
        }
        init_meta.n_rows = B;
        init_meta.n_emit = B;
        CHECK_CUDA(cudaMemcpyAsync(d_meta, &init_meta, sizeof(init_meta), cudaMemcpyHostToDevice, st_main));
        CHECK_CUDA(cudaStreamSynchronize(st_main));

        // Segment 1: `g_pre_ple` (Layer 0 GDN conv + step -> overlaps with coalesced NVMe PLE H2D!)
        cudaGraph_t g_pre = nullptr, g_post = nullptr;
        cudaGraphExec_t e_pre = nullptr, e_post = nullptr;

        CHECK_CUDA(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeRelaxed));
        fb::launch_fn_batch_gdn_conv_silu_l2norm_decode(
            d_qkv_raw, sdesc, 0, d_gdn_w, d_gQ, d_gK, d_gV, d_meta->row_to_slot, B, kHk, kHv, 1.0f, kEps, st_main);
        fb::launch_fn_batch_gdn_decode_step(
            sdesc, 0, d_gQ, d_gK, d_gV, d_gZ, d_decay, d_beta, d_norm_w, d_gY0, d_meta->row_to_slot, B, kHk, kHv, kEps, st_main);
        CHECK_CUDA(cudaStreamEndCapture(st_main, &g_pre));
        CHECK_CUDA(cudaGraphInstantiate(&e_pre, g_pre, nullptr, nullptr, 0));

        // Segment 2: `g_post_ple` (Layer 1 PLE dilated conv + Layer 1 GDN + QSA K4V4 + Indexer + Penalties + Sampler)
        fb::FlashNextBatchSparsePenalties pen{d_pen_ent, d_pen_off, d_pen_up};
        CHECK_CUDA(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeRelaxed));
        fb::launch_fn_batch_ple_dilated_conv_decode(
            d_ple_gated, d_ple_norm, sdesc, d_ple_w, d_X_hc4, d_meta->row_to_slot, B, kPleC, st_main);
        fb::launch_fn_batch_gdn_conv_silu_l2norm_decode(
            d_qkv_raw, sdesc, 1, d_gdn_w, d_gQ, d_gK, d_gV, d_meta->row_to_slot, B, kHk, kHv, 1.0f, kEps, st_main);
        fb::launch_fn_batch_gdn_decode_step(
            sdesc, 1, d_gQ, d_gK, d_gV, d_gZ, d_decay, d_beta, d_norm_w, d_gY1, d_meta->row_to_slot, B, kHk, kHv, kEps, st_main);
        fb::launch_fn_batch_qsa_norm_rope_scatter_k4v4(
            d_QG, d_qK, d_qV, d_qQ, d_qG, d_qgam, d_kgam, kv_desc, 0,
            d_meta->row_to_slot, d_meta->row_pos, B, kQsaHq, kQsaHkv, kRopeTheta, kEps, st_main);
        fb::launch_fn_batch_qsa_idx_q_norm_rope(
            d_IX, d_iqn, d_meta->row_to_slot, d_meta->row_pos, d_Qi8, d_Qsc, B, kIdxH, kIdxD, kRopeTheta, kEps, st_main);
        fb::launch_fn_batch_qsa_idx_k_pack_decode(
            d_IX, d_ikn, sdesc, kv_desc, 0, d_meta->row_to_slot, d_meta->row_pos, B, kIdxH, kIdxD, kRopeTheta, kEps, st_main);
        fb::launch_fn_batch_qsa_idx_score_paged(
            d_Qi8, d_Qsc, kv_desc, 0, d_meta->row_to_slot, d_meta->row_pos, d_scores, B, kScoresSt, 2048, kIdxH, kIdxD, st_main);
        fb::launch_fn_batch_qsa_idx_topk(
            d_scores, d_meta->row_to_slot, d_meta->row_pos, d_sblks, B, kScoresSt, kBbudget, 2048, st_main);
        fb::launch_fn_batch_qsa_k4v4_decode(
            d_qQ, d_qG, nullptr, kv_desc, 0, d_meta->row_to_slot, d_meta->row_pos, d_sblks, kBbudget,
            d_split, split_bytes, 4, d_qY, B, kQsaHq, kQsaHkv, st_main);
        fb::launch_fn_batch_apply_sparse_penalties(d_logits, d_sp, d_meta->emit_slot_id, pen, B, kVocab, st_main);
        fb::launch_fn_batch_sample(
            d_logits, d_bv, d_bi, d_sp, d_meta->emit_pos, d_meta->emit_slot_id, d_out_tok, nullptr, B, kVocab, st_main);
        CHECK_CUDA(cudaStreamEndCapture(st_main, &g_post));
        CHECK_CUDA(cudaGraphInstantiate(&e_post, g_post, nullptr, nullptr, 0));

        // Run TWO identical 10-replay passes with rotating slots, row_pos & dummy -1 rows!
        std::vector<uint16_t> pass_x[2], pass_gy[2], pass_qy[2];
        std::vector<int32_t>  pass_tok[2];
        std::vector<uint8_t>  canary_slab_before(slot_bytes), canary_kv_before(page_bytes);

        for (int pass = 0; pass < 2; ++pass) {
            for (int s = 0; s < kMaxSlots; ++s) {
                CHECK_CUDA(cudaMemsetAsync(slot_ptrs[s], (s == canary_slot) ? 0x6B : 0x00, slot_bytes, st_main));
            }
            const auto canary_bt = pool.slot_block_table_copy(canary_slot);
            CHECK_CUDA(cudaMemsetAsync(kv_desc.pool_base + static_cast<size_t>(canary_bt[0]) * page_bytes, 0x6B, page_bytes, st_main));
            CHECK_CUDA(cudaStreamSynchronize(st_main));
            if (pass == 0) {
                CHECK_CUDA(cudaMemcpy(canary_slab_before.data(), slot_ptrs[canary_slot], slot_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(canary_kv_before.data(),
                                      kv_desc.pool_base + static_cast<size_t>(canary_bt[0]) * page_bytes,
                                      page_bytes, cudaMemcpyDeviceToHost));
            }

            pass_x[pass].resize(static_cast<size_t>(kReplays) * B * kPleC);
            pass_gy[pass].resize(static_cast<size_t>(kReplays) * B * kCv);
            pass_qy[pass].resize(static_cast<size_t>(kReplays) * B * kCq);
            pass_tok[pass].resize(static_cast<size_t>(kReplays) * B);

            for (int rep = 0; rep < kReplays; ++rep) {
                fb::FlashNextBatchStepMetaDevice m{};
                const int active_cnt = std::min(canary_slot, std::max(1, B - (rep % std::max(2, B / 2))));
                for (int r = 0; r < B; ++r) {
                    if (r < active_cnt) {
                        const int s = (r + rep * 3) % canary_slot;
                        m.row_to_slot[r]  = s;
                        m.row_pos[r]      = rep;
                        m.emit_slot_id[r] = s;
                        m.emit_pos[r]     = rep;
                    } else {
                        m.row_to_slot[r]  = -1;
                        m.row_pos[r]      = 0;
                        m.emit_slot_id[r] = -1;
                        m.emit_pos[r]     = 0;
                    }
                }
                m.n_rows = B;
                m.n_emit = B;

                CHECK_CUDA(cudaMemcpyAsync(d_meta, &m, sizeof(m), cudaMemcpyHostToDevice, st_main));
                CHECK_CUDA(cudaMemsetAsync(d_X_hc4, 0, static_cast<size_t>(B) * kPleC * sizeof(__nv_bfloat16), st_main));
                CHECK_CUDA(cudaMemcpyAsync(d_logits, d_logits_init, static_cast<size_t>(B) * kVocab * sizeof(float),
                                           cudaMemcpyDeviceToDevice, st_main));

                // 2-Segment execution with overlapped PLE H2D + stream event wait!
                CHECK_CUDA(cudaGraphLaunch(e_pre, st_main));
                CHECK_CUDA(cudaMemcpyAsync(d_ple_norm, h_ple_norm_pinned,
                                           static_cast<size_t>(B) * kPleC * sizeof(__half),
                                           cudaMemcpyHostToDevice, st_ple));
                CHECK_CUDA(cudaEventRecord(ev_ple_ready, st_ple));
                CHECK_CUDA(cudaStreamWaitEvent(st_main, ev_ple_ready, 0));
                CHECK_CUDA(cudaGraphLaunch(e_post, st_main));

                CHECK_CUDA(cudaMemcpyAsync(pass_x[pass].data() + static_cast<size_t>(rep) * B * kPleC,
                                           d_X_hc4, static_cast<size_t>(B) * kPleC * sizeof(uint16_t), cudaMemcpyDeviceToHost, st_main));
                CHECK_CUDA(cudaMemcpyAsync(pass_gy[pass].data() + static_cast<size_t>(rep) * B * kCv,
                                           d_gY1, static_cast<size_t>(B) * kCv * sizeof(uint16_t), cudaMemcpyDeviceToHost, st_main));
                CHECK_CUDA(cudaMemcpyAsync(pass_qy[pass].data() + static_cast<size_t>(rep) * B * kCq,
                                           d_qY, static_cast<size_t>(B) * kCq * sizeof(uint16_t), cudaMemcpyDeviceToHost, st_main));
                CHECK_CUDA(cudaMemcpyAsync(pass_tok[pass].data() + static_cast<size_t>(rep) * B,
                                           d_out_tok, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, st_main));
            }
            CHECK_CUDA(cudaStreamSynchronize(st_main));
            CHECK_CUDA(cudaStreamSynchronize(st_ple));

            std::vector<uint8_t> canary_slab_after(slot_bytes), canary_kv_after(page_bytes);
            CHECK_CUDA(cudaMemcpy(canary_slab_after.data(), slot_ptrs[canary_slot], slot_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(canary_kv_after.data(),
                                  kv_desc.pool_base + static_cast<size_t>(canary_bt[0]) * page_bytes,
                                  page_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(canary_slab_before, canary_slab_after) == 0,
                  "2-Seg Graph B=%d pass=%d mutated canary slab!", B, pass);
            CHECK(count_byte_diffs(canary_kv_before, canary_kv_after) == 0,
                  "2-Seg Graph B=%d pass=%d mutated canary KV page!", B, pass);
        }

        CHECK(pass_x[0] == pass_x[1],     "2-Seg Graph B=%d PLE X_hc4 non-deterministic!", B);
        CHECK(pass_gy[0] == pass_gy[1],   "2-Seg Graph B=%d GDN Y non-deterministic!", B);
        CHECK(pass_qy[0] == pass_qy[1],   "2-Seg Graph B=%d QSA Y non-deterministic!", B);
        CHECK(pass_tok[0] == pass_tok[1], "2-Seg Graph B=%d sampled tokens non-deterministic!", B);

        for (int rep = 0; rep < kReplays; ++rep) {
            const int active_cnt = std::min(canary_slot, std::max(1, B - (rep % std::max(2, B / 2))));
            for (int r = active_cnt; r < B; ++r) {
                CHECK(pass_tok[0][static_cast<size_t>(rep) * B + r] == -1,
                      "2-Seg Graph B=%d rep=%d dummy row %d did not emit -1", B, rep, r);
            }
        }

        CHECK_CUDA(cudaGraphExecDestroy(e_pre));
        CHECK_CUDA(cudaGraphDestroy(g_pre));
        CHECK_CUDA(cudaGraphExecDestroy(e_post));
        CHECK_CUDA(cudaGraphDestroy(g_post));
        std::printf("  [PASS] 2-Segment CUDA Graph bucket B=%2d (10x replays x 2 passes, rotating slots & dummy -1): diff_bits=0 canary=0B\n", B);
    }

    CHECK_CUDA(cudaEventDestroy(ev_ple_ready));
    CHECK_CUDA(cudaStreamDestroy(st_main));
    CHECK_CUDA(cudaStreamDestroy(st_ple));
    CHECK_CUDA(cudaFree(d_meta));
    CHECK_CUDA(cudaFree(d_sp));
    CHECK_CUDA(cudaFree(d_pen_ent));
    CHECK_CUDA(cudaFree(d_pen_off));
    CHECK_CUDA(cudaFree(d_pen_up));
    CHECK_CUDA(cudaFree(d_out_tok));
    CHECK_CUDA(cudaFree(d_Qi8));
    CHECK_CUDA(cudaFree(d_sblks));
    CHECK_CUDA(cudaFree(d_bi));
    CHECK_CUDA(cudaFree(d_Qsc));
    CHECK_CUDA(cudaFree(d_logits));
    CHECK_CUDA(cudaFree(d_logits_init));
    CHECK_CUDA(cudaFree(d_bv));
    CHECK_CUDA(cudaFree(d_ple_gated));
    CHECK_CUDA(cudaFree(d_decay));
    CHECK_CUDA(cudaFree(d_beta));
    CHECK_CUDA(cudaFree(d_norm_w));
    CHECK_CUDA(cudaFree(d_qgam));
    CHECK_CUDA(cudaFree(d_kgam));
    CHECK_CUDA(cudaFree(d_iqn));
    CHECK_CUDA(cudaFree(d_ikn));
    CHECK_CUDA(cudaFree(d_ple_w));
    CHECK_CUDA(cudaFree(d_ple_norm));
    CHECK_CUDA(cudaFreeHost(h_ple_norm_pinned));
    CHECK_CUDA(cudaFree(d_qkv_raw));
    CHECK_CUDA(cudaFree(d_gZ));
    CHECK_CUDA(cudaFree(d_gY0));
    CHECK_CUDA(cudaFree(d_gY1));
    CHECK_CUDA(cudaFree(d_QG));
    CHECK_CUDA(cudaFree(d_qK));
    CHECK_CUDA(cudaFree(d_qV));
    CHECK_CUDA(cudaFree(d_IX));
    CHECK_CUDA(cudaFree(d_scores));
    CHECK_CUDA(cudaFree(d_X_hc4));
    CHECK_CUDA(cudaFree(d_gdn_w));
    CHECK_CUDA(cudaFree(d_gQ));
    CHECK_CUDA(cudaFree(d_gK));
    CHECK_CUDA(cudaFree(d_gV));
    CHECK_CUDA(cudaFree(d_qQ));
    CHECK_CUDA(cudaFree(d_qG));
    CHECK_CUDA(cudaFree(d_qY));
    CHECK_CUDA(cudaFree(d_split));

    for (int s = 0; s < kMaxSlots; ++s) {
        pool.release_slot_pages(s, 0, false);
        slab.release_slot(s);
    }
    pool.evict_all_prefix_cache();
    CHECK(pool.trim_unused_vmm_tail() && slab.trim_unused_tail(), "Graph teardown trim failed");
    CHECK(pool.stats().active_pages == 0 && slab.stats().active_slots == 0,
          "Graph teardown leak: active_pages=%d active_slots=%d",
          pool.stats().active_pages, slab.stats().active_slots);
}

static __global__ void f3_ple_verify_pattern_kernel(
    const uint16_t* __restrict__ d_ple_raw_u16,
    const optc::fn_launch::PleHistDevice* d_ple_hist,
    const uint32_t* d_direct_seq,
    int T,
    int32_t* d_err_cnt
) {
    const uint32_t seq = (d_direct_seq != nullptr) ? *d_direct_seq : d_ple_hist->req_seq;
    const int n = T * 16 * 31;
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        const uint16_t exp = static_cast<uint16_t>(((seq * 2654435761u) ^ static_cast<uint32_t>(i * 40503u + 17u)) & 0xFFFFu);
        if (d_ple_raw_u16[i] != exp) {
            atomicAdd(d_err_cnt, 1);
        }
    }
}

static __global__ void f3_ple_dummy_step_tok_kernel(
    const optc::fn_launch::WhileControlDevice* d_ctrl,
    int32_t* d_out_tok
) {
    if (threadIdx.x == 0) {
        d_out_tok[0] = static_cast<int32_t>(100u + d_ctrl->steps_executed);
    }
}

// ============================================================================
// Suite 8 (Wave F3-0 Iter 2): System-Coherent `ple_wait_copy` Fast `uint4`
//   + Concurrent Host-GPU Repeated Prefill/SAM -> Multi-Chunk WHILE Handoff Stress!
// ============================================================================
void run_suite8_f3_ple_wait_copy_fast() {
    std::printf("\n--- Suite 8 (Wave F3-0): ple_wait_copy fast uint4 + repeated prefill/SAM/WHILE coherence ---\n");
    namespace fl = optc::fn_launch;
    fl::PleServiceMappedIO* h_io = nullptr;
    fl::PleServiceMappedIO* d_io = nullptr;
    fl::WhileMappedIO* h_wio = nullptr;
    fl::WhileMappedIO* d_wio = nullptr;
    fl::PleHistDevice* d_hist = nullptr;
    fl::WhileControlDevice* d_wctrl = nullptr;
    fl::SampleParamsDevice* d_sp = nullptr;
    int32_t* d_tok_in = nullptr;
    int32_t* d_out_tok = nullptr;
    int32_t* d_pos_ids = nullptr;
    int32_t* d_counts = nullptr;
    uint32_t* d_direct_seq = nullptr;
    int32_t* d_err_cnt = nullptr;
    uint16_t* d_dst_slow = nullptr;
    uint16_t* d_dst_fast = nullptr;

    CHECK_CUDA(cudaHostAlloc(&h_io, sizeof(fl::PleServiceMappedIO), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&h_wio, sizeof(fl::WhileMappedIO), cudaHostAllocMapped));
    std::memset(h_io, 0, sizeof(fl::PleServiceMappedIO));
    std::memset(h_wio, 0, sizeof(fl::WhileMappedIO));
    CHECK_CUDA(cudaHostGetDevicePointer(&d_io, h_io, 0));
    CHECK_CUDA(cudaHostGetDevicePointer(&d_wio, h_wio, 0));
    CHECK_CUDA(cudaMalloc(&d_hist, sizeof(fl::PleHistDevice)));
    CHECK_CUDA(cudaMalloc(&d_wctrl, sizeof(fl::WhileControlDevice)));
    CHECK_CUDA(cudaMalloc(&d_sp, sizeof(fl::SampleParamsDevice)));
    CHECK_CUDA(cudaMalloc(&d_tok_in, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_tok, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos_ids, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_counts, 1024 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_direct_seq, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_err_cnt, sizeof(int32_t)));
    const size_t max_u16 = static_cast<size_t>(fl::kMaxSpecCap) * 16ULL * 31ULL;
    CHECK_CUDA(cudaMalloc(&d_dst_slow, max_u16 * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_dst_fast, max_u16 * sizeof(uint16_t)));

    // 1) Static bit-exact parity vs legacy scalar across T={1,8,16,64}
    uint32_t rng = 0xF3005123u;
    for (size_t i = 0; i < max_u16; ++i) {
        h_io->raw_u16[i] = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
    }
    for (int T : {1, 8, 16, 64}) {
        fl::PleHistDevice hh{0, 0, 7u, 0u};
        CHECK_CUDA(cudaMemcpy(d_hist, &hh, sizeof(hh), cudaMemcpyHostToDevice));
        h_io->ack_seq = 7u;
        CHECK_CUDA(cudaMemset(d_dst_slow, 0, max_u16 * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemset(d_dst_fast, 0, max_u16 * sizeof(uint16_t)));

        fl::ple_wait_copy(d_hist, d_io, d_dst_slow, T, nullptr, nullptr, /*fast_mode=*/false);
        fl::ple_wait_copy(d_hist, d_io, d_dst_fast, T, nullptr, nullptr, /*fast_mode=*/true);
        CHECK_CUDA(cudaDeviceSynchronize());

        const size_t n = static_cast<size_t>(T) * 16ULL * 31ULL;
        std::vector<uint16_t> h_slow(n), h_fast(n);
        CHECK_CUDA(cudaMemcpy(h_slow.data(), d_dst_slow, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_fast.data(), d_dst_fast, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(h_slow.data(), h_fast.data(), n * sizeof(uint16_t)) == 0,
              "ple_wait_copy fast_mode mismatch at T=%d", T);
        CHECK(std::memcmp(h_io->raw_u16, h_fast.data(), n * sizeof(uint16_t)) == 0,
              "ple_wait_copy fast_mode source mismatch at T=%d", T);
    }

    // 2) Live concurrent host-GPU stress: repeated SAM (`direct_seq`, T=64) -> multi-chunk WHILE CUDA Graph
    //    (`T=1`, early publish in `while_init`/`while_epilogue`) -> Tree (`T=8`, `ple_req_publish`)!
    //    Every byte of `d_dst_fast` is verified on GPU against the fresh host-mutated pattern keyed by `seq`.
    cudaStream_t st = nullptr;
    cudaEvent_t ev = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    CHECK_CUDA(cudaMemset(d_err_cnt, 0, sizeof(int32_t)));

    auto fill_host_pattern = [](uint16_t* dst, uint32_t seq, int T) {
        const int n = T * 16 * 31;
        for (int i = 0; i < n; ++i) {
            dst[i] = static_cast<uint16_t>(((seq * 2654435761u) ^ static_cast<uint32_t>(i * 40503u + 17u)) & 0xFFFFu);
        }
    };

    uint32_t ple_seq = 10u;
    h_io->req_seq = ple_seq;
    h_io->ack_seq = ple_seq;
    uint32_t last_serviced = ple_seq;
    auto poll_host = [&]() {
        const uint32_t rseq = std::atomic_ref<uint32_t>(
            *const_cast<uint32_t*>(&h_io->req_seq)).load(std::memory_order_acquire);
        if (rseq != last_serviced) {
            const int T_req = (std::max)(1, (std::min)(static_cast<int>(h_io->req_T), fl::kMaxSpecCap));
            fill_host_pattern(const_cast<uint16_t*>(h_io->raw_u16), rseq, T_req);
            std::atomic_thread_fence(std::memory_order_release);
            h_io->ack_seq = rseq;
            last_serviced = rseq;
            if (rseq > ple_seq) ple_seq = rseq;
        }
    };

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    // Capture a real CUDA Graph WHILE loop with early PLE publish (`while_init` + `while_epilogue`)!
    cudaGraph_t wgr = nullptr;
    cudaGraphExec_t wexec = nullptr;
    CHECK_CUDA(cudaGraphCreate(&wgr, 0));
    cudaGraphConditionalHandle wh{};
    CHECK_CUDA(cudaGraphConditionalHandleCreate(&wh, wgr, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = wh;
    np.conditional.type = cudaGraphCondTypeWhile;
    np.conditional.size = 1;
    cudaGraphNode_t wn = nullptr;
    CHECK_CUDA(cudaGraphAddNode(&wn, wgr, nullptr, nullptr, 0, &np));
    cudaGraph_t cap_out = nullptr;
    CHECK_CUDA(cudaStreamBeginCaptureToGraph(st, np.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    fl::ple_wait_copy(d_hist, d_io, d_dst_fast, /*T=*/1, nullptr, st, /*fast_mode=*/true);
    f3_ple_verify_pattern_kernel<<<2, 256, 0, st>>>(d_dst_fast, d_hist, nullptr, /*T=*/1, d_err_cnt);
    f3_ple_dummy_step_tok_kernel<<<1, 32, 0, st>>>(d_wctrl, d_out_tok);
    fl::while_epilogue(d_out_tok, d_tok_in, d_pos_ids, d_counts, d_hist, d_wctrl,
                       &d_wio->out_ring[0], &d_wio->host_cancel, wh, st, d_io);
    CHECK_CUDA(cudaStreamEndCapture(st, &cap_out));
    CHECK_CUDA(cudaGraphInstantiate(&wexec, wgr, nullptr, nullptr, 0));

    for (int cycle = 0; cycle < 3; ++cycle) {
        // Phase A: SAM direct_seq burst (`T=64`)
        const uint32_t sam_seq = ++ple_seq;
        CHECK_CUDA(cudaMemcpyAsync(d_direct_seq, &sam_seq, sizeof(uint32_t), cudaMemcpyHostToDevice, st));
        fl::ple_wait_copy(d_hist, d_io, d_dst_fast, /*T=*/64, d_direct_seq, st, /*fast_mode=*/true);
        f3_ple_verify_pattern_kernel<<<16, 256, 0, st>>>(d_dst_fast, d_hist, d_direct_seq, /*T=*/64, d_err_cnt);
        CHECK_CUDA(cudaEventRecord(ev, st));
        fill_host_pattern(const_cast<uint16_t*>(h_io->raw_u16), sam_seq, 64);
        std::atomic_thread_fence(std::memory_order_release);
        h_io->ack_seq = sam_seq;
        CHECK_CUDA(cudaEventSynchronize(ev));

        // Phase B: Two consecutive 32-step WHILE chunks (64 steps total, simulating deep decode chunk handoff!)
        for (int chunk = 0; chunk < 2; ++chunk) {
            fl::SampleParamsDevice sp{};
            fl::WhileControlDevice ctrl{};
            ctrl.steps_executed = 0;
            ctrl.max_steps      = 32u;
            ctrl.vocab_size     = 1024;
            ctrl.use_pen        = 0;
            ctrl.num_eos        = 0;
            h_wio->host_cancel  = 0;
            for (int s = 0; s < 32; ++s) h_wio->out_ring[s] = -1;
            h_io->req_seq = ple_seq;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            last_serviced = ple_seq;

            fl::while_init(d_wctrl, d_sp, d_tok_in, d_pos_ids, d_counts, d_hist,
                           sp, ctrl, /*init_tok=*/50 + cycle * 10 + chunk, /*init_pos=*/10000 + chunk * 32,
                           /*prev1=*/1, /*prev2=*/2, ple_seq, st, d_io);
            CHECK_CUDA(cudaGraphLaunch(wexec, st));
            CHECK_CUDA(cudaEventRecord(ev, st));
            while (cudaEventQuery(ev) == cudaErrorNotReady) {
                poll_host();
            }
            CHECK_CUDA(cudaEventSynchronize(ev));
        }

        // Phase C: Tree-verify `T=8` (`ple_req_publish` + `ple_wait_copy(fast=true)`) x 16 rounds
        for (int r = 0; r < 16; ++r) {
            h_io->req_seq = ple_seq;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            last_serviced = ple_seq;
            fl::PleHistDevice hh{1, 2, ple_seq, 0u};
            CHECK_CUDA(cudaMemcpyAsync(d_hist, &hh, sizeof(hh), cudaMemcpyHostToDevice, st));
            fl::ple_req_publish(d_tok_in, nullptr, d_hist, d_io, /*T=*/8, st);
            fl::ple_wait_copy(d_hist, d_io, d_dst_fast, /*T=*/8, nullptr, st, /*fast_mode=*/true);
            f3_ple_verify_pattern_kernel<<<8, 256, 0, st>>>(d_dst_fast, d_hist, nullptr, /*T=*/8, d_err_cnt);
            CHECK_CUDA(cudaEventRecord(ev, st));
            while (cudaEventQuery(ev) == cudaErrorNotReady) {
                poll_host();
            }
            CHECK_CUDA(cudaEventSynchronize(ev));
        }
    }

    int32_t h_err = -1;
    CHECK_CUDA(cudaMemcpy(&h_err, d_err_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK(h_err == 0, "Suite 8 live SAM+WHILE+Tree PLE fast coherence failed with %d mismatched u16s!", h_err);
    CHECK_CUDA(cudaGraphExecDestroy(wexec));
    CHECK_CUDA(cudaGraphDestroy(wgr));
#endif

    CHECK_CUDA(cudaEventDestroy(ev));
    CHECK_CUDA(cudaStreamDestroy(st));
    CHECK_CUDA(cudaFree(d_dst_fast));
    CHECK_CUDA(cudaFree(d_dst_slow));
    CHECK_CUDA(cudaFree(d_err_cnt));
    CHECK_CUDA(cudaFree(d_direct_seq));
    CHECK_CUDA(cudaFree(d_counts));
    CHECK_CUDA(cudaFree(d_pos_ids));
    CHECK_CUDA(cudaFree(d_out_tok));
    CHECK_CUDA(cudaFree(d_tok_in));
    CHECK_CUDA(cudaFree(d_sp));
    CHECK_CUDA(cudaFree(d_wctrl));
    CHECK_CUDA(cudaFree(d_hist));
    CHECK_CUDA(cudaFreeHost(h_wio));
    CHECK_CUDA(cudaFreeHost(h_io));
    std::printf("[PASS] Suite 8: ple_wait_copy fast uint4 bit-exact + 3x(SAM64 + 64-step WHILE + 16xTree8) 0 mismatches!\n");
}

// ============================================================================
// Suite 9 (Wave F3-1c): 0-Bit Exact Read-Only `ck16` SAM GDN (`gdn_tc_prefill_ck16_ro`)
//   - Bit-exact `Y_raw` parity vs `cudaMemcpyAsync(S_fork, S_live) + gdn_tc_prefill_ck16`
//   - Zero mutation (`0 B`) of `S_live` across `T = {16, 24, 32, 48, 64}` (`Hk=16, Hv=48, D=128`)
//   - Paired `CTL1 -> CAND -> CTL2` 36-layer SAM `T=64` burst latency microbench
// ============================================================================
void run_suite9_f3_sam_gdn_ck16_ro() {
    std::printf("\n--- Suite 9 (Wave F3-1c): SAM Read-Only ck16 GDN (`gdn_tc_prefill_ck16_ro`) 0-Bit Parity & Microbench ---\n");
    namespace fl = optc::fn_launch;
    constexpr int kHk   = 16;
    constexpr int kHv   = 48;
    constexpr int kD    = 128;
    constexpr int kMaxT = 64;

    const size_t s_elems  = static_cast<size_t>(kHv) * kD * kD;
    const size_t s_bytes  = s_elems * sizeof(float);
    const size_t qk_elems = static_cast<size_t>(kMaxT) * kHk * kD;
    const size_t v_elems  = static_cast<size_t>(kMaxT) * kHv * kD;
    const size_t g_elems  = static_cast<size_t>(kMaxT) * kHv;
    const size_t ws_bytes = fl::gdn_tc_prefill_workspace_bytes(kMaxT, kHv);

    uint32_t rng = 0xF31C6400u;
    std::vector<float> h_S(s_elems);
    for (auto& v : h_S) v = rand_sym(rng, 0.05f);
    std::vector<__nv_bfloat16> h_Q(qk_elems), h_K(qk_elems), h_V(v_elems);
    for (int t = 0; t < kMaxT; ++t) {
        for (int h = 0; h < kHk; ++h) {
            float qf[kD], kf[kD], qn = 0.0f, kn = 0.0f;
            for (int d = 0; d < kD; ++d) {
                qf[d] = rand_sym(rng, 1.0f); qn += qf[d] * qf[d];
                kf[d] = rand_sym(rng, 1.0f); kn += kf[d] * kf[d];
            }
            const float iq = fl::kGdnQScale / std::sqrt(qn + 1e-6f);
            const float ik = 1.0f / std::sqrt(kn + 1e-6f);
            const size_t base = (static_cast<size_t>(t) * kHk + h) * kD;
            for (int d = 0; d < kD; ++d) {
                h_Q[base + d] = __float2bfloat16_rn(qf[d] * iq);
                h_K[base + d] = __float2bfloat16_rn(kf[d] * ik);
            }
        }
    }
    for (auto& v : h_V) v = __float2bfloat16_rn(rand_sym(rng, 0.25f));
    std::vector<float> h_decay(g_elems), h_beta(g_elems);
    for (size_t i = 0; i < g_elems; ++i) {
        h_decay[i] = -0.01f - 0.30f * rand_uniform(rng); // log-decay <= 0
        h_beta[i]  = 0.05f + 0.90f * rand_uniform(rng);
    }

    float *d_S_live = nullptr, *d_S_copy = nullptr, *d_decay = nullptr, *d_beta = nullptr;
    float *d_Y_ref = nullptr, *d_Y_ro = nullptr;
    __nv_bfloat16 *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
    void* d_ws = nullptr;
    CHECK_CUDA(cudaMalloc(&d_S_live, s_bytes));
    CHECK_CUDA(cudaMalloc(&d_S_copy, s_bytes));
    CHECK_CUDA(cudaMalloc(&d_Q, qk_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_K, qk_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_V, v_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_decay, g_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_beta, g_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y_ref, v_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y_ro, v_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ws, ws_bytes));

    CHECK_CUDA(cudaMemcpy(d_S_live, h_S.data(), s_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Q, h_Q.data(), qk_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K, h_K.data(), qk_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V, h_V.data(), v_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_decay, h_decay.data(), g_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_beta, h_beta.data(), g_elems * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<uint8_t> s_before(s_bytes), s_after(s_bytes);
    std::memcpy(s_before.data(), h_S.data(), s_bytes);

    for (int T : {16, 17, 24, 31, 32, 33, 48, 63, 64}) {
        const size_t y_elems = static_cast<size_t>(T) * kHv * kD;
        CHECK_CUDA(cudaMemset(d_Y_ref, 0x5A, y_elems * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_Y_ro,  0xA5, y_elems * sizeof(float)));

        // Reference: D2D S_live -> S_copy + standard ck16
        CHECK_CUDA(cudaMemcpyAsync(d_S_copy, d_S_live, s_bytes, cudaMemcpyDeviceToDevice, nullptr));
        fl::gdn_tc_prefill_ck16(d_S_copy, d_ws, d_Q, d_K, d_V, d_decay, d_beta, d_Y_ref, T, kHk, kHv, nullptr);

        // Candidate: Read-Only ck16 directly on S_live (0 D2D copy, 0 S writeback!)
        fl::gdn_tc_prefill_ck16_ro(d_S_live, d_ws, d_Q, d_K, d_V, d_decay, d_beta, d_Y_ro, T, kHk, kHv, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> h_Y_ref(y_elems), h_Y_ro(y_elems);
        CHECK_CUDA(cudaMemcpy(h_Y_ref.data(), d_Y_ref, y_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_Y_ro.data(),  d_Y_ro,  y_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(s_after.data(), d_S_live, s_bytes, cudaMemcpyDeviceToHost));

        const DiffMetrics dy = compare_f32(h_Y_ro.data(), h_Y_ref.data(), y_elems);
        const size_t s_diffs = count_byte_diffs(s_before, s_after);
        CHECK(dy.n_nan_inf == 0 && dy.diff_bits == 0,
              "Suite 9 gdn_tc_prefill_ck16_ro mismatch at T=%d: diff_bits=%zu max_abs=%.3e",
              T, dy.diff_bits, dy.max_abs);
        CHECK(s_diffs == 0,
              "Suite 9 gdn_tc_prefill_ck16_ro mutated S_live at T=%d (%zu bytes)!", T, s_diffs);
        std::printf("  [PASS] T=%2d (Hk=16,Hv=48,D=128): Y_raw diff_bits=0 (0-bit exact!), S_live diffs=0B\n", T);
    }

    // Paired CTL1 -> CAND -> CTL2 microbench for 36 GDN layers (1 full 125B SAM K=63 burst, T=64)
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    auto bench_36L = [&](bool ro) -> float {
        constexpr int kWarm = 5, kIters = 20, kLayers = 36;
        for (int w = 0; w < kWarm; ++w) {
            if (ro) {
                fl::gdn_tc_prefill_ck16_ro(d_S_live, d_ws, d_Q, d_K, d_V, d_decay, d_beta, d_Y_ro, 64, kHk, kHv, nullptr);
            } else {
                CHECK_CUDA(cudaMemcpyAsync(d_S_copy, d_S_live, s_bytes, cudaMemcpyDeviceToDevice, nullptr));
                fl::gdn_tc_prefill_ck16(d_S_copy, d_ws, d_Q, d_K, d_V, d_decay, d_beta, d_Y_ref, 64, kHk, kHv, nullptr);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int it = 0; it < kIters; ++it) {
            for (int l = 0; l < kLayers; ++l) {
                if (ro) {
                    fl::gdn_tc_prefill_ck16_ro(d_S_live, d_ws, d_Q, d_K, d_V, d_decay, d_beta, d_Y_ro, 64, kHk, kHv, nullptr);
                } else {
                    CHECK_CUDA(cudaMemcpyAsync(d_S_copy, d_S_live, s_bytes, cudaMemcpyDeviceToDevice, nullptr));
                    fl::gdn_tc_prefill_ck16(d_S_copy, d_ws, d_Q, d_K, d_V, d_decay, d_beta, d_Y_ref, 64, kHk, kHv, nullptr);
                }
            }
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms / static_cast<float>(kIters);
    };
    const float ctl1_ms = bench_36L(false);
    const float cand_ms = bench_36L(true);
    const float ctl2_ms = bench_36L(false);
    const float ctl_avg = 0.5f * (ctl1_ms + ctl2_ms);
    std::printf("  [BENCH 36L SAM T=64] CTL1=%.3f ms | CAND(RO)=%.3f ms | CTL2=%.3f ms (delta=%.3f ms / %.1f%%)\n",
                ctl1_ms, cand_ms, ctl2_ms, cand_ms - ctl_avg, 100.0f * (ctl_avg - cand_ms) / ctl_avg);

    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaFree(d_ws));
    CHECK_CUDA(cudaFree(d_Y_ro));
    CHECK_CUDA(cudaFree(d_Y_ref));
    CHECK_CUDA(cudaFree(d_beta));
    CHECK_CUDA(cudaFree(d_decay));
    CHECK_CUDA(cudaFree(d_V));
    CHECK_CUDA(cudaFree(d_K));
    CHECK_CUDA(cudaFree(d_Q));
    CHECK_CUDA(cudaFree(d_S_copy));
    CHECK_CUDA(cudaFree(d_S_live));
    std::printf("[PASS] Suite 9: gdn_tc_prefill_ck16_ro 0-bit exact + 0B S_live mutation across T={16,17,24,31,32,33,48,63,64}!\n");
}

// ============================================================================
// Suite 10 (Track E8-1 + Track D3b A1):
//   10A) Flash-Next DEFECT Track 2 Mode 1 DKM1 Codebook + Custom `rope_theta`
//        (`write_kv` -> `decode` / `prefill_tc` / `sparse_prefill_tc` / `tree_decode_plan`
//         + `qsa_compact_tree_all_layers`, 0-bit determinism, custom theta != 1e7 check)
//   10B) Graphed Batched-Spec 2-Segment Verify Determinism (`g_spec_pre` + async PLE H2D
//        + `g_spec_post`, dummy `slot=-1` capture before upload, `spec_read_only=true`,
//        dense + sparse static `scores_stride`, 0-bit parity vs eager + 0B live mutation)
// ============================================================================
static void cpu_apply_partial_imrope_d256(
    std::vector<float>& vec, int pos, float rope_theta, float dir
) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647692;
    for (int p = 0; p < 32; ++p) {
        const double inv_f = std::pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(p) / 64.0);
        const double ang   = static_cast<double>(pos) * inv_f;
        const double red   = ang - kTwoPi * std::floor(ang * kInvTwoPi);
        const float  cs    = std::cos(static_cast<float>(red));
        const float  sn    = dir * std::sin(static_cast<float>(red));
        const float  x     = vec[static_cast<size_t>(p)];
        const float  y     = vec[static_cast<size_t>(p + 32)];
        vec[static_cast<size_t>(p)]      = x * cs - y * sn;
        vec[static_cast<size_t>(p + 32)] = x * sn + y * cs;
    }
}

static void cpu_qsa_attention_ref(
    const std::vector<__nv_bfloat16>& h_Q,
    const std::vector<__nv_bfloat16>& h_K_all,
    const std::vector<__nv_bfloat16>& h_V_all,
    const std::vector<__nv_bfloat16>& h_gate,
    const std::vector<int32_t>& q_pos,
    int T_q, int Hq, int Hkv,
    const std::vector<int32_t>* sparse_blks_per_q,
    int sblk_stride,
    std::vector<float>& out_f32
) {
    constexpr int D = 256;
    const int gqa = Hq / Hkv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    out_f32.assign(static_cast<size_t>(T_q) * Hq * D, 0.0f);
    for (int t = 0; t < T_q; ++t) {
        const int pos = q_pos[static_cast<size_t>(t)];
        const int clen = pos + 1;
        std::vector<int> kv_positions;
        if (sparse_blks_per_q != nullptr && sblk_stride > 0) {
            for (int bi = 0; bi < sblk_stride; ++bi) {
                const int blk = (*sparse_blks_per_q)[static_cast<size_t>(t) * sblk_stride + bi];
                if (blk < 0) continue;
                for (int k = 0; k < 4; ++k) {
                    const int p = blk * 4 + k;
                    if (p < clen) kv_positions.push_back(p);
                }
            }
        } else {
            kv_positions.resize(static_cast<size_t>(clen));
            std::iota(kv_positions.begin(), kv_positions.end(), 0);
        }

        for (int hq = 0; hq < Hq; ++hq) {
            const int hkv = hq / gqa;
            const __nv_bfloat16* qp = &h_Q[(static_cast<size_t>(t) * Hq + hq) * D];
            const __nv_bfloat16* gp = &h_gate[(static_cast<size_t>(t) * Hq + hq) * D];
            float m_val = -1e30f;
            std::vector<float> scores(kv_positions.size(), 0.0f);
            for (size_t idx = 0; idx < kv_positions.size(); ++idx) {
                const int p = kv_positions[idx];
                const __nv_bfloat16* kp = &h_K_all[(static_cast<size_t>(p) * Hkv + hkv) * D];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += static_cast<double>(__bfloat162float(qp[d])) *
                           static_cast<double>(__bfloat162float(kp[d]));
                }
                const float s = static_cast<float>(dot) * scale;
                scores[idx] = s;
                if (s > m_val) m_val = s;
            }
            double l_sum = 0.0;
            std::vector<double> acc(D, 0.0);
            for (size_t idx = 0; idx < kv_positions.size(); ++idx) {
                const double w = std::exp(static_cast<double>(scores[idx] - m_val));
                l_sum += w;
                const int p = kv_positions[idx];
                const __nv_bfloat16* vp = &h_V_all[(static_cast<size_t>(p) * Hkv + hkv) * D];
                for (int d = 0; d < D; ++d) {
                    acc[static_cast<size_t>(d)] += w * static_cast<double>(__bfloat162float(vp[d]));
                }
            }
            const double inv_l = (l_sum > 0.0) ? (1.0 / l_sum) : 0.0;
            float* op = &out_f32[(static_cast<size_t>(t) * Hq + hq) * D];
            for (int d = 0; d < D; ++d) {
                const float gv = __bfloat162float(gp[d]);
                const float sig = 1.0f / (1.0f + std::exp(-gv));
                op[d] = static_cast<float>(acc[static_cast<size_t>(d)] * inv_l) * sig;
            }
        }
    }
}

void run_suite10_defect_dkm1_and_graphed_batch_spec() {
    std::printf("\n--- Suite 10 (E8-1 + A1): DEFECT DKM1 Mode 1 + Custom rope_theta & Graphed 2-Seg Batch-Spec Verify ---\n");

    // ========================================================================
    // 10A: DEFECT Track 2 Mode 1 DKM1 Codebook + Custom `rope_theta`
    // ========================================================================
    {
        constexpr int kHq        = 24;
        constexpr int kHkv       = 2;
        constexpr int kD         = 256;
        constexpr int kTailPages = 2;
        constexpr int kNumPages  = 4;
        constexpr int kHistToks  = 1152; // Page 0 [0..511] flushed to DKM1 history; Pages 1..2 [512..1151] in FP16 tail!
        constexpr int kDecT      = 4;
        constexpr int kTotToks   = kHistToks + kDecT;
        constexpr int kSplits    = 8;
        constexpr size_t kCbElemsPerHkv = 128ULL * 16ULL;

        // Build deterministic DKM1 codebook `[Hkv, 128, 16]` __half2
        uint32_t rng = 0xD1E80001u;
        std::vector<__half2> h_cb(static_cast<size_t>(kHkv) * kCbElemsPerHkv);
        for (int h = 0; h < kHkv; ++h) {
            for (int p = 0; p < 128; ++p) {
                for (int c = 0; c < 16; ++c) {
                    const float ang = static_cast<float>(c) * (6.2831853f / 16.0f) + static_cast<float>((p + h * 7) & 15) * 0.11f;
                    const float rad = (c & 1) ? 0.95f : 0.45f;
                    const float cx  = rad * std::cos(ang) + rand_sym(rng, 0.03f);
                    const float cy  = rad * std::sin(ang) + rand_sym(rng, 0.03f);
                    h_cb[(static_cast<size_t>(h) * 128 + p) * 16 + c] = __floats2half2_rn(cx, cy);
                }
            }
        }

        __half2* d_cb = nullptr;
        uint8_t* d_kv_defect = nullptr;
        __half *d_K_tail = nullptr, *d_V_tail = nullptr;
        int32_t *d_tpid = nullptr, *d_pt = nullptr, *d_pos = nullptr, *d_sblks = nullptr;
        __nv_bfloat16 *d_K_all = nullptr, *d_V_all = nullptr, *d_Q = nullptr, *d_gate = nullptr;
        __nv_bfloat16 *d_Y0 = nullptr, *d_Y1 = nullptr, *d_Y_wrong_theta = nullptr;
        float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;

        const size_t def_bytes  = static_cast<size_t>(kNumPages) * kHkv * 128ULL * 544ULL;
        const size_t tail_elems = static_cast<size_t>(kTailPages) * kHkv * 512ULL * kD;
        CHECK_CUDA(cudaMalloc(&d_cb, h_cb.size() * sizeof(__half2)));
        CHECK_CUDA(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(__half2), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_kv_defect, def_bytes));
        CHECK_CUDA(cudaMalloc(&d_K_tail, tail_elems * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_V_tail, tail_elems * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_tpid, kTailPages * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pt, kNumPages * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pos, kTotToks * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_sblks, static_cast<size_t>(kDecT) * fl::kIdxSlotCap * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_K_all, static_cast<size_t>(kTotToks) * kHkv * kD * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_V_all, static_cast<size_t>(kTotToks) * kHkv * kD * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Q, static_cast<size_t>(64) * kHq * kD * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_gate, static_cast<size_t>(64) * kHq * kD * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y0, static_cast<size_t>(64) * kHq * kD * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y1, static_cast<size_t>(64) * kHq * kD * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y_wrong_theta, static_cast<size_t>(64) * kHq * kD * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_pm, static_cast<size_t>(64) * kHq * kSplits * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pl, static_cast<size_t>(64) * kHq * kSplits * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_po, static_cast<size_t>(64) * kHq * kSplits * kD * sizeof(float)));

        std::array<int32_t, kNumPages> h_pt{0, 1, 2, 3};
        CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), sizeof(h_pt), cudaMemcpyHostToDevice));

        const float test_thetas[2] = {10000000.0f, 500000.0f};
        for (float rope_theta : test_thetas) {
            CHECK_CUDA(cudaMemset(d_kv_defect, 0, def_bytes));
            fl::RollingTailViewPod tv_rw{d_K_tail, d_V_tail, d_tpid, kTailPages};
            fl::RollingTailConstViewPod tv_ro{d_K_tail, d_V_tail, d_tpid, kTailPages};
            fl::qsa_k4v4_tail_reset(tv_rw, nullptr);

            // Generate pre-RoPE K near DKM1 centroids so DKM1 quantization error is tiny,
            // then apply exact Partial-IMRoPE(64, rope_theta) to get post-RoPE K!
            std::vector<__nv_bfloat16> h_K_all(static_cast<size_t>(kTotToks) * kHkv * kD);
            std::vector<__nv_bfloat16> h_V_all(static_cast<size_t>(kTotToks) * kHkv * kD);
            std::vector<int32_t> h_pos_all(kTotToks);
            for (int p = 0; p < kTotToks; ++p) {
                h_pos_all[static_cast<size_t>(p)] = p;
                for (int h = 0; h < kHkv; ++h) {
                    std::vector<float> kv(kD, 0.0f);
                    for (int pair = 0; pair < 128; ++pair) {
                        const int cid = static_cast<int>((xorshift32(rng)) & 15u);
                        const float2 cv = __half22float2(h_cb[(static_cast<size_t>(h) * 128 + pair) * 16 + cid]);
                        if (pair < 32) {
                            kv[static_cast<size_t>(pair)]      = cv.x;
                            kv[static_cast<size_t>(pair + 32)] = cv.y;
                        } else {
                            const int d0 = 64 + 2 * (pair - 32);
                            kv[static_cast<size_t>(d0)]     = cv.x;
                            kv[static_cast<size_t>(d0 + 1)] = cv.y;
                        }
                    }
                    cpu_apply_partial_imrope_d256(kv, p, rope_theta, +1.0f);
                    __nv_bfloat16* kdst = &h_K_all[(static_cast<size_t>(p) * kHkv + h) * kD];
                    __nv_bfloat16* vdst = &h_V_all[(static_cast<size_t>(p) * kHkv + h) * kD];
                    for (int d = 0; d < kD; ++d) {
                        kdst[d] = __float2bfloat16_rn(kv[static_cast<size_t>(d)]);
                        // Realistic V: i.i.d. per-token signal + DC bias (matches test_track_a_a3_defect_kv)
                        const float v_amp = (p < 512) ? 0.50f : 0.25f;
                        const float v_val = 0.15f + v_amp * rand_sym(rng, 1.0f);
                        vdst[d] = __float2bfloat16_rn(v_val);
                    }
                }
            }
            CHECK_CUDA(cudaMemcpy(d_K_all, h_K_all.data(), h_K_all.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_V_all, h_V_all.data(), h_V_all.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pos, h_pos_all.data(), h_pos_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            // Bulk write `kHistToks = 1152` tokens -> flushes Page 0 [0..511] into DKM1 Mode 1 history!
            fl::qsa_k4v4_tail_write_kv(
                d_K_all, d_V_all, tv_rw, d_kv_defect, /*KV_pages_sc=*/nullptr, d_pt,
                d_pos, kHistToks, kHkv, nullptr, d_cb, rope_theta);

            // Incremental decode write for `pos = 1152..1155`
            fl::qsa_k4v4_tail_write_kv(
                d_K_all + static_cast<size_t>(kHistToks) * kHkv * kD,
                d_V_all + static_cast<size_t>(kHistToks) * kHkv * kD,
                tv_rw, d_kv_defect, nullptr, d_pt,
                d_pos + kHistToks, kDecT, kHkv, nullptr, d_cb, rope_theta);

            // Prepare `kDecT` decode queries attending across Page 0 RoPE keys (high SNR + exposes any rope_theta bug!)
            std::vector<__nv_bfloat16> h_Q_dec(static_cast<size_t>(kDecT) * kHq * kD);
            std::vector<__nv_bfloat16> h_G_dec(static_cast<size_t>(kDecT) * kHq * kD);
            std::vector<int32_t> h_qpos_dec(kDecT);
            for (int t = 0; t < kDecT; ++t) {
                h_qpos_dec[static_cast<size_t>(t)] = kHistToks + t;
                const int target_hist_pos = 37 + t * 91; // Inside flushed Page 0!
                for (int hq = 0; hq < kHq; ++hq) {
                    const int hkv = hq / (kHq / kHkv);
                    const __nv_bfloat16* kt = &h_K_all[(static_cast<size_t>(target_hist_pos) * kHkv + hkv) * kD];
                    __nv_bfloat16* qp = &h_Q_dec[(static_cast<size_t>(t) * kHq + hq) * kD];
                    __nv_bfloat16* gp = &h_G_dec[(static_cast<size_t>(t) * kHq + hq) * kD];
                    for (int d = 0; d < kD; ++d) {
                        const float qv = (d < 64 ? 1.4f : 0.6f) * __bfloat162float(kt[d]) + rand_sym(rng, 0.35f);
                        qp[d] = __float2bfloat16_rn(qv);
                        gp[d] = __float2bfloat16_rn(rand_sym(rng, 1.2f));
                    }
                }
            }
            CHECK_CUDA(cudaMemcpy(d_Q, h_Q_dec.data(), h_Q_dec.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_gate, h_G_dec.data(), h_G_dec.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            // 1) Decode parity + 0-bit determinism
            fl::qsa_k4v4_tail_decode(
                d_Q, reinterpret_cast<const uint32_t*>(d_kv_defect), nullptr, tv_ro, d_pt,
                d_pos + kHistToks, nullptr, 0, d_gate, d_pm, d_pl, d_po, d_Y0,
                kDecT, kHq, kHkv, kSplits, nullptr, nullptr, d_cb, rope_theta);
            fl::qsa_k4v4_tail_decode(
                d_Q, reinterpret_cast<const uint32_t*>(d_kv_defect), nullptr, tv_ro, d_pt,
                d_pos + kHistToks, nullptr, 0, d_gate, d_pm, d_pl, d_po, d_Y1,
                kDecT, kHq, kHkv, kSplits, nullptr, nullptr, d_cb, rope_theta);
            CHECK_CUDA(cudaDeviceSynchronize());

            const size_t y_dec_n = static_cast<size_t>(kDecT) * kHq * kD;
            std::vector<__nv_bfloat16> h_Y0(y_dec_n), h_Y1(y_dec_n), h_Y_dec_saved(y_dec_n);
            CHECK_CUDA(cudaMemcpy(h_Y0.data(), d_Y0, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_Y1.data(), d_Y1, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            h_Y_dec_saved = h_Y0;
            const DiffMetrics d_det = compare_bf16(h_Y0.data(), h_Y1.data(), y_dec_n);
            CHECK(d_det.n_nan_inf == 0 && d_det.diff_bits == 0,
                  "Suite 10A DKM1 decode non-deterministic at theta=%.1f: diff_bits=%zu", rope_theta, d_det.diff_bits);

            std::vector<float> ref_dec;
            cpu_qsa_attention_ref(h_Q_dec, h_K_all, h_V_all, h_G_dec, h_qpos_dec, kDecT, kHq, kHkv, nullptr, 0, ref_dec);
            const DiffMetrics d_ref = compare_bf16_vs_f32(h_Y0.data(), ref_dec.data(), y_dec_n);
            CHECK(d_ref.n_nan_inf == 0 && d_ref.cos_sim > 0.960,
                  "Suite 10A DKM1 decode accuracy fail at theta=%.1f: cos=%.6f rel_l2=%.4f max_abs=%.4f",
                  rope_theta, d_ref.cos_sim, d_ref.rel_l2, d_ref.max_abs);

            // 2) Dense prefill_tc parity + 0-bit determinism + decode<->prefill cross-parity
            fl::qsa_k4v4_tail_prefill_tc(
                d_Q, reinterpret_cast<const uint32_t*>(d_kv_defect), nullptr, tv_ro, d_pt,
                d_pos + kHistToks, d_gate, d_Y0, kDecT, kHq, kHkv, nullptr, nullptr, d_cb, rope_theta);
            fl::qsa_k4v4_tail_prefill_tc(
                d_Q, reinterpret_cast<const uint32_t*>(d_kv_defect), nullptr, tv_ro, d_pt,
                d_pos + kHistToks, d_gate, d_Y1, kDecT, kHq, kHkv, nullptr, nullptr, d_cb, rope_theta);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(h_Y0.data(), d_Y0, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_Y1.data(), d_Y1, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const DiffMetrics dp_det = compare_bf16(h_Y0.data(), h_Y1.data(), y_dec_n);
            const DiffMetrics dp_ref = compare_bf16_vs_f32(h_Y0.data(), ref_dec.data(), y_dec_n);
            const DiffMetrics dp_x   = compare_bf16(h_Y0.data(), h_Y_dec_saved.data(), y_dec_n);
            CHECK(dp_det.n_nan_inf == 0 && dp_det.diff_bits == 0 && dp_ref.cos_sim > 0.960 && dp_x.cos_sim > 0.999,
                  "Suite 10A DKM1 prefill_tc fail at theta=%.1f: det_bits=%zu cos=%.6f x_cos=%.6f",
                  rope_theta, dp_det.diff_bits, dp_ref.cos_sim, dp_x.cos_sim);

            // 3) Sparse prefill_tc (mixing DKM1 history blocks + FP16 tail blocks)
            std::vector<int32_t> h_sblks(static_cast<size_t>(kDecT) * fl::kIdxSlotCap, -1);
            for (int t = 0; t < kDecT; ++t) {
                int c = 0;
                for (int b = 0; b < 64; ++b) h_sblks[static_cast<size_t>(t) * fl::kIdxSlotCap + (c++)] = b * 2; // Page 0 DKM1
                for (int b = 128; b < 144; ++b) h_sblks[static_cast<size_t>(t) * fl::kIdxSlotCap + (c++)] = b;  // Page 1 Tail
                h_sblks[static_cast<size_t>(t) * fl::kIdxSlotCap + (c++)] = (kHistToks + t) >> 2;               // Self block
            }
            CHECK_CUDA(cudaMemcpy(d_sblks, h_sblks.data(), h_sblks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            fl::qsa_k4v4_tail_sparse_prefill_tc(
                d_Q, reinterpret_cast<const uint32_t*>(d_kv_defect), nullptr, tv_ro, d_pt,
                d_pos + kHistToks, d_sblks, fl::kIdxSlotCap, d_gate, d_Y0,
                kDecT, kHq, kHkv, nullptr, nullptr, d_cb, rope_theta);
            fl::qsa_k4v4_tail_sparse_prefill_tc(
                d_Q, reinterpret_cast<const uint32_t*>(d_kv_defect), nullptr, tv_ro, d_pt,
                d_pos + kHistToks, d_sblks, fl::kIdxSlotCap, d_gate, d_Y1,
                kDecT, kHq, kHkv, nullptr, nullptr, d_cb, rope_theta);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(h_Y0.data(), d_Y0, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_Y1.data(), d_Y1, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            std::vector<float> ref_sp;
            cpu_qsa_attention_ref(h_Q_dec, h_K_all, h_V_all, h_G_dec, h_qpos_dec, kDecT, kHq, kHkv, &h_sblks, fl::kIdxSlotCap, ref_sp);
            const DiffMetrics dsp_det = compare_bf16(h_Y0.data(), h_Y1.data(), y_dec_n);
            const DiffMetrics dsp_ref = compare_bf16_vs_f32(h_Y0.data(), ref_sp.data(), y_dec_n);
            CHECK(dsp_det.n_nan_inf == 0 && dsp_det.diff_bits == 0 && dsp_ref.cos_sim > 0.960,
                  "Suite 10A DKM1 sparse_prefill_tc fail at theta=%.1f: det_bits=%zu cos=%.6f",
                  rope_theta, dsp_det.diff_bits, dsp_ref.cos_sim);

            // 4) Tree decode plan under DKM1 Mode 1 (checks `flash_next_ops.cuh` DKM1 tree kernel!)
            fl::DFlash2TreePlanPod h_plan{};
            h_plan.size = kDecT;
            for (int u = 0; u < kDecT; ++u) {
                h_plan.ancestor_mask[u] = (1u << (u + 1)) - 1u; // linear chain 0->1->2->3
            }
            fl::DFlash2TreePlanPod* d_plan = nullptr;
            int32_t* d_anchor_pos = nullptr;
            void* d_tree_ws = nullptr;
            const size_t tree_ws_b = fl::qsa_tree_decode_workspace_bytes(kDecT, kHq, kSplits, kD);
            CHECK_CUDA(cudaMalloc(&d_plan, sizeof(h_plan)));
            CHECK_CUDA(cudaMalloc(&d_anchor_pos, sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_tree_ws, tree_ws_b));
            const int32_t past_len_h = kHistToks;
            CHECK_CUDA(cudaMemcpy(d_plan, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_anchor_pos, &past_len_h, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(fl::qsa_tree_decode_plan(
                d_Q,
                d_K_all + static_cast<size_t>(kHistToks) * kHkv * kD,
                d_V_all + static_cast<size_t>(kHistToks) * kHkv * kD,
                reinterpret_cast<const uint32_t*>(d_kv_defect), nullptr,
                d_K_tail, d_V_tail, d_tpid, kTailPages, d_pt, d_anchor_pos, d_plan,
                nullptr, 0, d_gate, d_tree_ws, d_Y0, kDecT, kHq, kHkv, kSplits, nullptr,
                nullptr, d_cb, rope_theta));
            CHECK_CUDA(fl::qsa_tree_decode_plan(
                d_Q,
                d_K_all + static_cast<size_t>(kHistToks) * kHkv * kD,
                d_V_all + static_cast<size_t>(kHistToks) * kHkv * kD,
                reinterpret_cast<const uint32_t*>(d_kv_defect), nullptr,
                d_K_tail, d_V_tail, d_tpid, kTailPages, d_pt, d_anchor_pos, d_plan,
                nullptr, 0, d_gate, d_tree_ws, d_Y1, kDecT, kHq, kHkv, kSplits, nullptr,
                nullptr, d_cb, rope_theta));
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(h_Y0.data(), d_Y0, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_Y1.data(), d_Y1, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const DiffMetrics dtr_det = compare_bf16(h_Y0.data(), h_Y1.data(), y_dec_n);
            const DiffMetrics dtr_ref = compare_bf16_vs_f32(h_Y0.data(), ref_dec.data(), y_dec_n);
            const DiffMetrics dtr_x   = compare_bf16(h_Y0.data(), h_Y_dec_saved.data(), y_dec_n);
            CHECK(dtr_det.n_nan_inf == 0 && dtr_det.diff_bits == 0 && dtr_ref.cos_sim > 0.960 && dtr_x.cos_sim > 0.999,
                  "Suite 10A DKM1 tree_decode_plan fail at theta=%.1f: det_bits=%zu cos=%.6f x_cos=%.6f",
                  rope_theta, dtr_det.diff_bits, dtr_ref.cos_sim, dtr_x.cos_sim);
            CHECK_CUDA(cudaFree(d_tree_ws));
            CHECK_CUDA(cudaFree(d_anchor_pos));
            CHECK_CUDA(cudaFree(d_plan));

            // 5) Custom rope_theta verification: decode with WRONG theta (10000000.0f) when data was written at 500000.0f!
            if (rope_theta != 10000000.0f) {
                fl::qsa_k4v4_tail_decode(
                    d_Q, reinterpret_cast<const uint32_t*>(d_kv_defect), nullptr, tv_ro, d_pt,
                    d_pos + kHistToks, nullptr, 0, d_gate, d_pm, d_pl, d_po, d_Y_wrong_theta,
                    kDecT, kHq, kHkv, kSplits, nullptr, nullptr, d_cb, 10000000.0f);
                CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> h_Yw(y_dec_n);
                CHECK_CUDA(cudaMemcpy(h_Yw.data(), d_Y_wrong_theta, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                const DiffMetrics dw = compare_bf16(h_Yw.data(), h_Y_dec_saved.data(), y_dec_n);
                CHECK(dw.diff_bits > 0 && dw.max_abs > 1e-3f,
                      "Suite 10A rope_theta sanity check failed: custom theta=%.1f produced identical output to 1e7 (max_abs=%.3e)!",
                      rope_theta, dw.max_abs);
                std::printf("  [PASS] 10A custom rope_theta=%.0f vs 1e7: max_abs=%.4f (diff_bits=%zu) confirms live theta plumbing!\n",
                            rope_theta, dw.max_abs, dw.diff_bits);
            }
            std::printf("  [PASS] 10A DEFECT DKM1 Mode 1 (theta=%.0f): decode=%.5f prefill=%.5f sparse=%.5f tree=%.5f (dec<->pf=%.5f dec<->tree=%.5f, 0-bit det)\n",
                        rope_theta, d_ref.cos_sim, dp_ref.cos_sim, dsp_ref.cos_sim, dtr_ref.cos_sim, dp_x.cos_sim, dtr_x.cos_sim);
        }

        CHECK_CUDA(cudaFree(d_po));
        CHECK_CUDA(cudaFree(d_pl));
        CHECK_CUDA(cudaFree(d_pm));
        CHECK_CUDA(cudaFree(d_Y_wrong_theta));
        CHECK_CUDA(cudaFree(d_Y1));
        CHECK_CUDA(cudaFree(d_Y0));
        CHECK_CUDA(cudaFree(d_gate));
        CHECK_CUDA(cudaFree(d_Q));
        CHECK_CUDA(cudaFree(d_V_all));
        CHECK_CUDA(cudaFree(d_K_all));
        CHECK_CUDA(cudaFree(d_sblks));
        CHECK_CUDA(cudaFree(d_pos));
        CHECK_CUDA(cudaFree(d_pt));
        CHECK_CUDA(cudaFree(d_tpid));
        CHECK_CUDA(cudaFree(d_V_tail));
        CHECK_CUDA(cudaFree(d_K_tail));
        CHECK_CUDA(cudaFree(d_kv_defect));
        CHECK_CUDA(cudaFree(d_cb));
    }

    // ========================================================================
    // 10B: Graphed Batched-Spec 2-Segment Verify Determinism (`spec_read_only=true`)
    // ========================================================================
    {
        constexpr int kMaxSlots = 8;
        constexpr int kNSeqs    = 3;
        constexpr int kTVerify  = 12; // Ragged B_i = {4, 5, 3}
        constexpr int kPleC     = 1024;
        constexpr int kHk       = 2;
        constexpr int kHv       = 6;
        constexpr int kD        = 128;
        constexpr int kCqkv     = (2 * kHk + kHv) * kD;
        constexpr int kCk       = kHk * kD;
        constexpr int kCv       = kHv * kD;
        constexpr int kQsaHq    = 4;
        constexpr int kQsaHkv   = 2;
        constexpr int kCq       = kQsaHq * kQsaD;
        constexpr int kCkv      = kQsaHkv * kQsaD;
        constexpr int kCix      = (kIdxH + 1) * kIdxD;
        constexpr int kBbudget  = 512;
        constexpr int kSblkStr  = kBbudget + 1;
        constexpr int kVocab    = 4096;
        constexpr int kMaxPagesPerSlot = 6; // 3072 toks (> 2048 so both dense & sparse regimes are exercised!)
        constexpr int kScoresSt = kMaxPagesPerSlot * 128; // 768 blocks (static stride!)

        optc::PagedKvPoolConfig pcfg{};
        pcfg.max_slots                  = kMaxSlots;
        pcfg.max_pages_per_slot         = kMaxPagesPerSlot;
        pcfg.total_pages                = kMaxSlots * kMaxPagesPerSlot;
        pcfg.page_tokens                = kPageTokens;
        pcfg.num_layers                 = 1;
        pcfg.num_sub_tensors            = 4;
        pcfg.sub_tensor_bytes           = fn_qsa_k4v4_sub_bytes(kQsaHkv);
        pcfg.force_cuda_malloc_fallback = true;
        optc::VmmPagedBlockPool pool;
        CHECK(pool.init(pcfg), "Suite 10B pool.init failed");
        for (int s = 0; s < kMaxSlots; ++s) {
            std::vector<int32_t> pages;
            CHECK(pool.alloc_pages_for_slot(s, kMaxPagesPerSlot, pages), "Suite 10B alloc pages s=%d failed", s);
            CHECK(pool.sync_slot_block_table_to_device(s, nullptr), "Suite 10B sync bt s=%d failed", s);
        }
        fb::FlashNextBatchQsaKvDesc kv_desc{};
        auto v = pool.device_view();
        std::memcpy(&kv_desc, &v, sizeof(kv_desc));

        const size_t gdn_s_bytes  = static_cast<size_t>(kHv) * kD * kD * sizeof(float);
        const size_t gdn_c_bytes  = 3ULL * kCqkv * sizeof(__nv_bfloat16);
        const size_t ple_c_bytes  = static_cast<size_t>(kPleC) * fb::kFnBatchPleConvStateLen * sizeof(__half);
        const size_t idx_r_bytes  = static_cast<size_t>(fb::kFnBatchIdxKRawRows) * kIdxD * sizeof(float);
        const size_t off_gdn_s    = 0ULL;
        const size_t off_gdn_c    = optc::paged_kv_align_up_any(off_gdn_s + 2ULL * gdn_s_bytes, 256ULL);
        const size_t off_ple_c    = optc::paged_kv_align_up_any(off_gdn_c + 2ULL * gdn_c_bytes, 256ULL);
        const size_t off_idx_raw  = optc::paged_kv_align_up_any(off_ple_c + ple_c_bytes, 256ULL);
        const size_t slot_stride  = optc::paged_kv_align_up_any(off_idx_raw + idx_r_bytes, 256ULL);

        optc::SlotStateSlabConfig scfg{};
        scfg.max_slots                  = kMaxSlots;
        scfg.slot_bytes                 = slot_stride;
        scfg.force_cuda_malloc_fallback = true;
        optc::LazySlotStateSlab slab;
        CHECK(slab.init(scfg), "Suite 10B slab.init failed");
        for (int s = 0; s < kMaxSlots; ++s) {
            void* ptr = nullptr;
            CHECK(slab.acquire_slot(s, ptr, true), "Suite 10B acquire_slot %d failed", s);
        }
        CHECK(slab.sync_slot_ptrs_to_device(nullptr), "Suite 10B sync_slot_ptrs failed");

        fb::FlashNextBatchStateSlabDesc sdesc{};
        sdesc.d_slot_ptrs           = slab.d_slot_ptrs();
        sdesc.off_gdn_S             = off_gdn_s;
        sdesc.gdn_s_layer_bytes     = gdn_s_bytes;
        sdesc.off_gdn_conv          = off_gdn_c;
        sdesc.gdn_conv_layer_bytes  = gdn_c_bytes;
        sdesc.off_ple_conv          = off_ple_c;
        sdesc.off_idx_k_raw         = off_idx_raw;
        sdesc.idx_k_raw_layer_bytes = idx_r_bytes;
        sdesc.n_gdn_layers          = 2;
        sdesc.n_qsa_layers          = 1;
        sdesc.max_slots             = kMaxSlots;

        fb::FlashNextBatchStepMetaDevice* d_meta = nullptr;
        fb::FlashNextBatchSampleParamsDevice* d_sp = nullptr;
        fb::FlashNextSparsePenaltyEntry* d_pen_ent = nullptr;
        int32_t *d_pen_off = nullptr, *d_pen_up = nullptr, *d_out_tok = nullptr;
        int32_t *d_Qi8 = nullptr, *d_sblks = nullptr, *d_bi = nullptr;
        float *d_Qsc = nullptr, *d_logits = nullptr, *d_logits_init = nullptr, *d_bv = nullptr;
        float *d_ple_gated = nullptr, *d_decay = nullptr, *d_beta = nullptr, *d_norm_w = nullptr;
        float *d_qgam = nullptr, *d_kgam = nullptr, *d_iqn = nullptr, *d_ikn = nullptr, *d_idx_raw_spec = nullptr;
        __half *d_ple_w = nullptr, *d_ple_norm = nullptr, *h_ple_norm_pinned = nullptr, *d_ple_norm_spec = nullptr;
        __half *d_qkv_raw = nullptr, *d_gZ = nullptr, *d_gY0 = nullptr, *d_gY1 = nullptr;
        __half *d_QG = nullptr, *d_qK = nullptr, *d_qV = nullptr, *d_IX = nullptr, *d_scores = nullptr;
        __nv_bfloat16 *d_X_hc4 = nullptr, *d_X_hc4_init = nullptr, *d_gdn_w = nullptr;
        __nv_bfloat16 *d_gQ = nullptr, *d_gK = nullptr, *d_gV = nullptr, *d_gRawSpec = nullptr;
        __nv_bfloat16 *d_qQ = nullptr, *d_qG = nullptr, *d_qY = nullptr;
        void* d_split = nullptr;

        const size_t split_bytes = fb::fn_batch_qsa_split_scratch_bytes(kTVerify, kQsaHq, 4);
        CHECK_CUDA(cudaMalloc(&d_meta, sizeof(fb::FlashNextBatchStepMetaDevice)));
        CHECK_CUDA(cudaMalloc(&d_sp, kTVerify * sizeof(fb::FlashNextBatchSampleParamsDevice)));
        CHECK_CUDA(cudaMalloc(&d_pen_ent, kTVerify * 4 * sizeof(fb::FlashNextSparsePenaltyEntry)));
        CHECK_CUDA(cudaMalloc(&d_pen_off, (fb::kFnBatchMaxSlots + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pen_up, fb::kFnBatchMaxSlots * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_out_tok, kTVerify * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Qi8, static_cast<size_t>(kTVerify) * kIdxH * (kIdxD / 4) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_sblks, static_cast<size_t>(kTVerify) * kSblkStr * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_bi, static_cast<size_t>(kTVerify) * 64ULL * 64ULL * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Qsc, static_cast<size_t>(kTVerify) * kIdxH * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_logits, static_cast<size_t>(kTVerify) * kVocab * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_logits_init, static_cast<size_t>(kTVerify) * kVocab * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bv, static_cast<size_t>(kTVerify) * 64ULL * 64ULL * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ple_gated, static_cast<size_t>(kTVerify) * kPleC * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_decay, static_cast<size_t>(kTVerify) * kHv * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_beta, static_cast<size_t>(kTVerify) * kHv * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_norm_w, kD * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_qgam, kQsaD * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_kgam, kQsaD * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_iqn, kIdxD * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ikn, kIdxD * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_idx_raw_spec, static_cast<size_t>(kTVerify) * kIdxD * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ple_w, static_cast<size_t>(kPleC) * 4 * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_ple_norm, static_cast<size_t>(kTVerify) * kPleC * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_ple_norm_spec, static_cast<size_t>(kTVerify) * kPleC * sizeof(__half)));
        CHECK_CUDA(cudaHostAlloc(&h_ple_norm_pinned, static_cast<size_t>(kTVerify) * kPleC * sizeof(__half), cudaHostAllocDefault));
        CHECK_CUDA(cudaMalloc(&d_qkv_raw, static_cast<size_t>(kTVerify) * kCqkv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_gZ, static_cast<size_t>(kTVerify) * kCv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_gY0, static_cast<size_t>(kTVerify) * kCv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_gY1, static_cast<size_t>(kTVerify) * kCv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_QG, static_cast<size_t>(kTVerify) * 2 * kCq * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_qK, static_cast<size_t>(kTVerify) * kCkv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_qV, static_cast<size_t>(kTVerify) * kCkv * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_IX, static_cast<size_t>(kTVerify) * kCix * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_scores, static_cast<size_t>(kTVerify) * kScoresSt * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_X_hc4, static_cast<size_t>(kTVerify) * kPleC * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_X_hc4_init, static_cast<size_t>(kTVerify) * kPleC * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_gdn_w, static_cast<size_t>(kCqkv) * 4 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_gQ, static_cast<size_t>(kTVerify) * kCk * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_gK, static_cast<size_t>(kTVerify) * kCk * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_gV, static_cast<size_t>(kTVerify) * kCv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_gRawSpec, static_cast<size_t>(kTVerify) * kCqkv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_qQ, static_cast<size_t>(kTVerify) * kCq * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_qG, static_cast<size_t>(kTVerify) * kCq * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_qY, static_cast<size_t>(kTVerify) * kCq * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_split, split_bytes));

        uint32_t rng = 0xA15EC200u;
        auto upload_bf16 = [&](__nv_bfloat16* dst, size_t n, float sc) {
            std::vector<__nv_bfloat16> h(n);
            for (auto& x : h) x = __float2bfloat16_rn(rand_sym(rng, sc));
            CHECK_CUDA(cudaMemcpy(dst, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        };
        auto upload_fp16 = [&](__half* dst, size_t n, float sc) {
            std::vector<__half> h(n);
            for (auto& x : h) x = __float2half_rn(rand_sym(rng, sc));
            CHECK_CUDA(cudaMemcpy(dst, h.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
        };
        auto upload_f32 = [&](float* dst, size_t n, float lo, float hi) {
            std::vector<float> h(n);
            for (auto& x : h) x = lo + (hi - lo) * rand_uniform(rng);
            CHECK_CUDA(cudaMemcpy(dst, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        };

        upload_bf16(d_X_hc4_init, static_cast<size_t>(kTVerify) * kPleC, 0.4f);
        upload_fp16(d_ple_w, static_cast<size_t>(kPleC) * 4, 0.3f);
        for (size_t i = 0; i < static_cast<size_t>(kTVerify) * kPleC; ++i) {
            h_ple_norm_pinned[i] = __float2half_rn(rand_sym(rng, 0.3f));
        }
        upload_f32(d_ple_gated, static_cast<size_t>(kTVerify) * kPleC, -0.3f, 0.3f);
        upload_bf16(d_gdn_w, static_cast<size_t>(kCqkv) * 4, 0.3f);
        upload_fp16(d_qkv_raw, static_cast<size_t>(kTVerify) * kCqkv, 0.25f);
        upload_fp16(d_gZ, static_cast<size_t>(kTVerify) * kCv, 0.5f);
        upload_fp16(d_QG, static_cast<size_t>(kTVerify) * 2 * kCq, 0.5f);
        upload_fp16(d_qK, static_cast<size_t>(kTVerify) * kCkv, 0.25f);
        upload_fp16(d_qV, static_cast<size_t>(kTVerify) * kCkv, 0.10f);
        upload_fp16(d_IX, static_cast<size_t>(kTVerify) * kCix, 0.5f);
        upload_f32(d_decay, static_cast<size_t>(kTVerify) * kHv, -0.35f, -0.05f);
        upload_f32(d_beta, static_cast<size_t>(kTVerify) * kHv, 0.05f, 0.35f);
        upload_f32(d_norm_w, kD, 0.8f, 1.2f);
        upload_f32(d_qgam, kQsaD, 0.8f, 1.2f);
        upload_f32(d_kgam, kQsaD, 0.8f, 1.2f);
        upload_f32(d_iqn, kIdxD, 0.8f, 1.2f);
        upload_f32(d_ikn, kIdxD, 0.8f, 1.2f);
        upload_f32(d_logits_init, static_cast<size_t>(kTVerify) * kVocab, -4.0f, 4.0f);
        CHECK_CUDA(cudaMemset(d_pen_off, 0, (fb::kFnBatchMaxSlots + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(d_pen_up, 0, fb::kFnBatchMaxSlots * sizeof(int32_t)));

        std::vector<fb::FlashNextBatchSampleParamsDevice> h_sp(kTVerify);
        for (int r = 0; r < kTVerify; ++r) {
            h_sp[static_cast<size_t>(r)].temperature = (r % 2 == 0) ? 0.0f : 0.7f;
            h_sp[static_cast<size_t>(r)].top_k       = (r % 2 == 0) ? 1 : 32;
            h_sp[static_cast<size_t>(r)].top_p       = 0.9f;
            h_sp[static_cast<size_t>(r)].min_p       = 0.05f;
            h_sp[static_cast<size_t>(r)].seed        = 0xCA5EC0DEULL + static_cast<uint64_t>(r);
        }
        CHECK_CUDA(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(fb::FlashNextBatchSampleParamsDevice), cudaMemcpyHostToDevice));

        cudaStream_t st_main = nullptr, st_ple = nullptr;
        cudaEvent_t ev_ple_ready = nullptr;
        CHECK_CUDA(cudaStreamCreate(&st_main));
        CHECK_CUDA(cudaStreamCreate(&st_ple));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_ple_ready, cudaEventDisableTiming));

        fb::FlashNextBatchSparsePenalties pen{d_pen_ent, d_pen_off, d_pen_up};
        const int canary_slot = kMaxSlots - 1;
        std::vector<uint8_t> canary_slab_before(slot_stride);
        CHECK_CUDA(cudaMemcpy(canary_slab_before.data(), slab.slot_ptr(canary_slot), slot_stride, cudaMemcpyDeviceToHost));

        for (int sparse_mode = 0; sparse_mode <= 1; ++sparse_mode) {
            // Dummy-capture 2-segment spec verify graphs BEFORE uploading real metadata!
            fb::FlashNextBatchStepMetaDevice dummy_meta{};
            for (int r = 0; r < fb::kFnBatchMaxTokBudget; ++r) dummy_meta.row_to_slot[r] = -1;
            for (int s = 0; s < fb::kFnBatchMaxSlots; ++s) {
                dummy_meta.seq_slot_id[s]  = -1;
                dummy_meta.emit_slot_id[s] = -1;
            }
            dummy_meta.n_rows = kTVerify;
            dummy_meta.n_seqs = kNSeqs;
            dummy_meta.n_emit = kTVerify;
            CHECK_CUDA(cudaMemcpyAsync(d_meta, &dummy_meta, sizeof(dummy_meta), cudaMemcpyHostToDevice, st_main));
            CHECK_CUDA(cudaStreamSynchronize(st_main));

            auto enqueue_pre = [&](cudaStream_t st) {
                CHECK_CUDA(cudaMemcpyAsync(d_X_hc4, d_X_hc4_init, static_cast<size_t>(kTVerify) * kPleC * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, st));
                fb::launch_fn_batch_gdn_conv_silu_l2norm_varlen(
                    d_qkv_raw, sdesc, 0, d_gdn_w, d_gQ, d_gK, d_gV,
                    d_meta->seq_slot_id, d_meta->seq_row_start, kNSeqs, kHk, kHv, 1.0f, kEps, st,
                    /*spec_read_only=*/true, d_gRawSpec);
                fb::launch_fn_batch_gdn_varlen_prefill(
                    sdesc, 0, d_gQ, d_gK, d_gV, d_gZ, d_decay, d_beta, d_norm_w, d_gY0,
                    d_meta->seq_slot_id, d_meta->seq_row_start, kNSeqs, kHk, kHv, kEps, st,
                    /*spec_read_only=*/true);
            };
            auto enqueue_post = [&](cudaStream_t st) {
                fb::launch_fn_batch_ple_dilated_conv_varlen(
                    d_ple_gated, d_ple_norm, sdesc, d_ple_w, d_X_hc4,
                    d_meta->seq_slot_id, d_meta->seq_row_start, kNSeqs, kPleC, st,
                    /*spec_read_only=*/true, d_ple_norm_spec);
                fb::launch_fn_batch_gdn_conv_silu_l2norm_varlen(
                    d_qkv_raw, sdesc, 1, d_gdn_w, d_gQ, d_gK, d_gV,
                    d_meta->seq_slot_id, d_meta->seq_row_start, kNSeqs, kHk, kHv, 1.0f, kEps, st,
                    /*spec_read_only=*/true, d_gRawSpec);
                fb::launch_fn_batch_gdn_varlen_prefill(
                    sdesc, 1, d_gQ, d_gK, d_gV, d_gZ, d_decay, d_beta, d_norm_w, d_gY1,
                    d_meta->seq_slot_id, d_meta->seq_row_start, kNSeqs, kHk, kHv, kEps, st,
                    /*spec_read_only=*/true);
                fb::launch_fn_batch_qsa_norm_rope_scatter_k4v4(
                    d_QG, d_qK, d_qV, d_qQ, d_qG, d_qgam, d_kgam, kv_desc, 0,
                    d_meta->row_to_slot, d_meta->row_pos, kTVerify, kQsaHq, kQsaHkv, kRopeTheta, kEps, st);
                fb::launch_fn_batch_qsa_idx_q_norm_rope(
                    d_IX, d_iqn, d_meta->row_to_slot, d_meta->row_pos, d_Qi8, d_Qsc,
                    kTVerify, kIdxH, kIdxD, kRopeTheta, kEps, st);
                fb::launch_fn_batch_qsa_idx_k_pack_varlen(
                    d_IX, d_ikn, sdesc, kv_desc, 0,
                    d_meta->seq_slot_id, d_meta->seq_row_start, d_meta->row_pos,
                    kNSeqs, kIdxH, kIdxD, kRopeTheta, kEps, st,
                    /*save_trailing_raw=*/false, d_idx_raw_spec);
                fb::launch_fn_batch_qsa_idx_score_paged(
                    d_Qi8, d_Qsc, kv_desc, 0, d_meta->row_to_slot, d_meta->row_pos,
                    d_scores, kTVerify, kScoresSt, 2048, kIdxH, kIdxD, st);
                if (sparse_mode != 0) {
                    fb::launch_fn_batch_qsa_idx_fix_self_block_score(
                        d_IX, d_ikn, sdesc, 0, d_meta->row_to_slot, d_meta->row_pos,
                        d_Qi8, d_Qsc, d_scores, 0, kTVerify, kScoresSt,
                        2048, kIdxH, kIdxD, kRopeTheta, kEps, st);
                }
                fb::launch_fn_batch_qsa_idx_topk(
                    d_scores, d_meta->row_to_slot, d_meta->row_pos, d_sblks,
                    kTVerify, kScoresSt, kBbudget, 2048, st);
                fb::launch_fn_batch_qsa_k4v4_varlen_prefill(
                    d_qQ, d_qG, nullptr, kv_desc, 0,
                    d_meta->row_to_slot, d_meta->row_pos, d_sblks, kBbudget,
                    d_split, split_bytes, 4, d_qY, kTVerify, kQsaHq, kQsaHkv, st);
                CHECK_CUDA(cudaMemcpyAsync(d_logits, d_logits_init, static_cast<size_t>(kTVerify) * kVocab * sizeof(float),
                                           cudaMemcpyDeviceToDevice, st));
                fb::launch_fn_batch_apply_sparse_penalties(d_logits, d_sp, d_meta->emit_slot_id, pen, kTVerify, kVocab, st);
                fb::launch_fn_batch_sample(
                    d_logits, d_bv, d_bi, d_sp, d_meta->emit_pos, d_meta->emit_slot_id,
                    d_out_tok, nullptr, kTVerify, kVocab, st);
            };

            cudaGraph_t g_pre = nullptr, g_post = nullptr;
            cudaGraphExec_t e_pre = nullptr, e_post = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeThreadLocal));
            enqueue_pre(st_main);
            CHECK_CUDA(cudaStreamEndCapture(st_main, &g_pre));
            CHECK_CUDA(cudaGraphInstantiate(&e_pre, g_pre, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphDestroy(g_pre));

            CHECK_CUDA(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeThreadLocal));
            enqueue_post(st_main);
            CHECK_CUDA(cudaStreamEndCapture(st_main, &g_post));
            CHECK_CUDA(cudaGraphInstantiate(&e_post, g_post, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphDestroy(g_post));

            // Replay 5x with rotating real slots/positions and compare 0-bit exact against eager!
            const int b_lens[kNSeqs] = {4, 5, 3};
            for (int iter = 0; iter < 5; ++iter) {
                fb::FlashNextBatchStepMetaDevice real_meta{};
                for (int r = 0; r < fb::kFnBatchMaxTokBudget; ++r) real_meta.row_to_slot[r] = -1;
                for (int s = 0; s < fb::kFnBatchMaxSlots; ++s) {
                    real_meta.seq_slot_id[s]  = -1;
                    real_meta.emit_slot_id[s] = -1;
                }
                int rcur = 0;
                const int base_pos = sparse_mode ? (2200 + iter * 7) : (120 + iter * 7);
                for (int q = 0; q < kNSeqs; ++q) {
                    const int sid = (iter + q) % (kMaxSlots - 1); // never touch canary_slot
                    real_meta.seq_slot_id[q]   = sid;
                    real_meta.seq_row_start[q] = rcur;
                    for (int j = 0; j < b_lens[q]; ++j) {
                        real_meta.row_to_slot[rcur]  = sid;
                        real_meta.row_pos[rcur]      = base_pos + q * 13 + j;
                        real_meta.emit_row_idx[rcur] = rcur;
                        real_meta.emit_slot_id[rcur] = sid;
                        real_meta.emit_pos[rcur]     = real_meta.row_pos[rcur];
                        ++rcur;
                    }
                }
                real_meta.seq_row_start[kNSeqs] = rcur;
                real_meta.n_rows = rcur;
                real_meta.n_seqs = kNSeqs;
                real_meta.n_emit = rcur;

                // Snapshot active slot 0 recurrent slab BEFORE verify to prove `spec_read_only=true` does 0B live mutation!
                const int chk_slot = real_meta.seq_slot_id[0];
                std::vector<uint8_t> slab_before(slot_stride), slab_after(slot_stride);
                CHECK_CUDA(cudaMemcpy(slab_before.data(), slab.slot_ptr(chk_slot), slot_stride, cudaMemcpyDeviceToHost));

                // Eager reference run
                CHECK_CUDA(cudaMemcpyAsync(d_meta, &real_meta, sizeof(real_meta), cudaMemcpyHostToDevice, st_main));
                enqueue_pre(st_main);
                CHECK_CUDA(cudaMemcpyAsync(d_ple_norm, h_ple_norm_pinned, static_cast<size_t>(kTVerify) * kPleC * sizeof(__half),
                                           cudaMemcpyHostToDevice, st_ple));
                CHECK_CUDA(cudaEventRecord(ev_ple_ready, st_ple));
                CHECK_CUDA(cudaStreamWaitEvent(st_main, ev_ple_ready, 0));
                enqueue_post(st_main);
                CHECK_CUDA(cudaStreamSynchronize(st_main));

                std::vector<__nv_bfloat16> ref_qY(static_cast<size_t>(kTVerify) * kCq);
                std::vector<__nv_bfloat16> ref_X(static_cast<size_t>(kTVerify) * kPleC);
                std::vector<int32_t> ref_tok(kTVerify);
                CHECK_CUDA(cudaMemcpy(ref_qY.data(), d_qY, ref_qY.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_X.data(), d_X_hc4, ref_X.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_tok.data(), d_out_tok, ref_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

                // 2-Segment Graphed run
                CHECK_CUDA(cudaMemsetAsync(d_qY, 0, ref_qY.size() * sizeof(__nv_bfloat16), st_main));
                CHECK_CUDA(cudaMemsetAsync(d_out_tok, 0xFF, ref_tok.size() * sizeof(int32_t), st_main));
                CHECK_CUDA(cudaGraphLaunch(e_pre, st_main));
                CHECK_CUDA(cudaMemcpyAsync(d_ple_norm, h_ple_norm_pinned, static_cast<size_t>(kTVerify) * kPleC * sizeof(__half),
                                           cudaMemcpyHostToDevice, st_ple));
                CHECK_CUDA(cudaEventRecord(ev_ple_ready, st_ple));
                CHECK_CUDA(cudaStreamWaitEvent(st_main, ev_ple_ready, 0));
                CHECK_CUDA(cudaGraphLaunch(e_post, st_main));
                CHECK_CUDA(cudaStreamSynchronize(st_main));

                std::vector<__nv_bfloat16> got_qY(static_cast<size_t>(kTVerify) * kCq);
                std::vector<__nv_bfloat16> got_X(static_cast<size_t>(kTVerify) * kPleC);
                std::vector<int32_t> got_tok(kTVerify);
                CHECK_CUDA(cudaMemcpy(got_qY.data(), d_qY, got_qY.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_X.data(), d_X_hc4, got_X.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_tok.data(), d_out_tok, got_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(slab_after.data(), slab.slot_ptr(chk_slot), slot_stride, cudaMemcpyDeviceToHost));

                const DiffMetrics dq = compare_bf16(got_qY.data(), ref_qY.data(), got_qY.size());
                const DiffMetrics dx = compare_bf16(got_X.data(), ref_X.data(), got_X.size());
                CHECK(dq.diff_bits == 0 && dx.diff_bits == 0 && got_tok == ref_tok,
                      "Suite 10B graphed 2-seg verify mismatch (sparse=%d iter=%d): qY_bits=%zu X_bits=%zu",
                      sparse_mode, iter, dq.diff_bits, dx.diff_bits);
                CHECK(count_byte_diffs(slab_before, slab_after) == 0,
                      "Suite 10B spec_read_only mutated live recurrent slab (sparse=%d iter=%d)!", sparse_mode, iter);
            }

            CHECK_CUDA(cudaGraphExecDestroy(e_post));
            CHECK_CUDA(cudaGraphExecDestroy(e_pre));
            std::printf("  [PASS] 10B Graphed 2-Seg Verify (sparse=%d, T=%d, n_seqs=%d): 5x replay 0-bit exact vs eager + 0B live mutation!\n",
                        sparse_mode, kTVerify, kNSeqs);
        }

        std::vector<uint8_t> canary_slab_after(slot_stride);
        CHECK_CUDA(cudaMemcpy(canary_slab_after.data(), slab.slot_ptr(canary_slot), slot_stride, cudaMemcpyDeviceToHost));
        CHECK(count_byte_diffs(canary_slab_before, canary_slab_after) == 0,
              "Suite 10B canary slot slab corrupted!");

        CHECK_CUDA(cudaEventDestroy(ev_ple_ready));
        CHECK_CUDA(cudaStreamDestroy(st_ple));
        CHECK_CUDA(cudaStreamDestroy(st_main));
        CHECK_CUDA(cudaFree(d_split));
        CHECK_CUDA(cudaFree(d_qY));
        CHECK_CUDA(cudaFree(d_qG));
        CHECK_CUDA(cudaFree(d_qQ));
        CHECK_CUDA(cudaFree(d_gRawSpec));
        CHECK_CUDA(cudaFree(d_gV));
        CHECK_CUDA(cudaFree(d_gK));
        CHECK_CUDA(cudaFree(d_gQ));
        CHECK_CUDA(cudaFree(d_gdn_w));
        CHECK_CUDA(cudaFree(d_X_hc4_init));
        CHECK_CUDA(cudaFree(d_X_hc4));
        CHECK_CUDA(cudaFree(d_scores));
        CHECK_CUDA(cudaFree(d_IX));
        CHECK_CUDA(cudaFree(d_qV));
        CHECK_CUDA(cudaFree(d_qK));
        CHECK_CUDA(cudaFree(d_QG));
        CHECK_CUDA(cudaFree(d_gY1));
        CHECK_CUDA(cudaFree(d_gY0));
        CHECK_CUDA(cudaFree(d_gZ));
        CHECK_CUDA(cudaFree(d_qkv_raw));
        CHECK_CUDA(cudaFreeHost(h_ple_norm_pinned));
        CHECK_CUDA(cudaFree(d_ple_norm_spec));
        CHECK_CUDA(cudaFree(d_ple_norm));
        CHECK_CUDA(cudaFree(d_ple_w));
        CHECK_CUDA(cudaFree(d_idx_raw_spec));
        CHECK_CUDA(cudaFree(d_ikn));
        CHECK_CUDA(cudaFree(d_iqn));
        CHECK_CUDA(cudaFree(d_kgam));
        CHECK_CUDA(cudaFree(d_qgam));
        CHECK_CUDA(cudaFree(d_norm_w));
        CHECK_CUDA(cudaFree(d_beta));
        CHECK_CUDA(cudaFree(d_decay));
        CHECK_CUDA(cudaFree(d_ple_gated));
        CHECK_CUDA(cudaFree(d_bv));
        CHECK_CUDA(cudaFree(d_logits_init));
        CHECK_CUDA(cudaFree(d_logits));
        CHECK_CUDA(cudaFree(d_Qsc));
        CHECK_CUDA(cudaFree(d_bi));
        CHECK_CUDA(cudaFree(d_sblks));
        CHECK_CUDA(cudaFree(d_Qi8));
        CHECK_CUDA(cudaFree(d_out_tok));
        CHECK_CUDA(cudaFree(d_pen_up));
        CHECK_CUDA(cudaFree(d_pen_off));
        CHECK_CUDA(cudaFree(d_pen_ent));
        CHECK_CUDA(cudaFree(d_sp));
        CHECK_CUDA(cudaFree(d_meta));
        for (int s = 0; s < kMaxSlots; ++s) {
            pool.release_slot_pages(s, 0, false);
            slab.release_slot(s);
        }
        pool.evict_all_prefix_cache();
    }
    std::printf("[PASS] Suite 10: DEFECT DKM1 Mode 1 + custom rope_theta + Graphed 2-Segment Batch-Spec Verify ALL PASS!\n");
}

// ============================================================================
// Suite 11 (Track E8-2 NVFP4 Block-16 & Track E8-3 K6V4 Asymmetric 6b K / 4b V):
//   - Full 125B geometry (`Hq=24, Hkv=2, D=256`), custom `rope_theta=500000.0f`
//   - Both `tail_pages=0` (100% quantized!) AND `tail_pages=2` (rolling FP16 tail + flushed Page 0)
//   - Scatter + Decode (dense & sparse), Sparse & Dense Prefill (`T=32`), Branching Tree-Verify
//     (`V_tree=8`) + `compact_tree_all_layers` commit + post-commit decode verification
//   - Exact FP32 unquantized reference: `cos > 0.995` (nvfp4), `cos > 0.999` (k6v4), 0 NaNs/Infs
//   - CUDA Graph capture + 5x replay 0-bit determinism for decode AND tree-verify!
// ============================================================================
static void cpu_qsa_tree_attention_ref(
    const std::vector<__nv_bfloat16>& h_Q,
    const std::vector<__nv_bfloat16>& h_K_hist,
    const std::vector<__nv_bfloat16>& h_V_hist,
    const std::vector<__nv_bfloat16>& h_K_tree,
    const std::vector<__nv_bfloat16>& h_V_tree,
    const std::vector<__nv_bfloat16>& h_gate,
    int past_len,
    const fl::DFlash2TreePlanPod& plan,
    int Hq, int Hkv,
    const std::vector<int32_t>* sparse_blks_per_q,
    int sblk_stride,
    std::vector<float>& out_f32
) {
    constexpr int D = 256;
    const int V_tree = plan.size;
    const int gqa = Hq / Hkv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    out_f32.assign(static_cast<size_t>(V_tree) * Hq * D, 0.0f);

    for (int u = 0; u < V_tree; ++u) {
        std::vector<int> hist_positions;
        if (sparse_blks_per_q != nullptr && sblk_stride > 0) {
            for (int bi = 0; bi < sblk_stride; ++bi) {
                const int blk = (*sparse_blks_per_q)[static_cast<size_t>(u) * sblk_stride + bi];
                if (blk < 0) continue;
                for (int k = 0; k < 4; ++k) {
                    const int p = blk * 4 + k;
                    if (p < past_len) hist_positions.push_back(p);
                }
            }
        } else {
            hist_positions.resize(static_cast<size_t>(past_len));
            std::iota(hist_positions.begin(), hist_positions.end(), 0);
        }
        const uint32_t amask = plan.ancestor_mask[u];
        std::vector<int> anc_nodes;
        for (int v = 0; v < V_tree; ++v) {
            if ((amask >> v) & 1u) anc_nodes.push_back(v);
        }

        for (int hq = 0; hq < Hq; ++hq) {
            const int hkv = hq / gqa;
            const __nv_bfloat16* qp = &h_Q[(static_cast<size_t>(u) * Hq + hq) * D];
            const __nv_bfloat16* gp = &h_gate[(static_cast<size_t>(u) * Hq + hq) * D];

            float m_val = -1e30f;
            std::vector<float> h_scores(hist_positions.size(), 0.0f);
            for (size_t i = 0; i < hist_positions.size(); ++i) {
                const __nv_bfloat16* kp = &h_K_hist[(static_cast<size_t>(hist_positions[i]) * Hkv + hkv) * D];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += static_cast<double>(__bfloat162float(qp[d])) * static_cast<double>(__bfloat162float(kp[d]));
                const float s = static_cast<float>(dot) * scale;
                h_scores[i] = s;
                if (s > m_val) m_val = s;
            }
            std::vector<float> t_scores(anc_nodes.size(), 0.0f);
            for (size_t i = 0; i < anc_nodes.size(); ++i) {
                const __nv_bfloat16* kp = &h_K_tree[(static_cast<size_t>(anc_nodes[i]) * Hkv + hkv) * D];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += static_cast<double>(__bfloat162float(qp[d])) * static_cast<double>(__bfloat162float(kp[d]));
                const float s = static_cast<float>(dot) * scale;
                t_scores[i] = s;
                if (s > m_val) m_val = s;
            }

            double l_sum = 0.0;
            std::vector<double> acc(D, 0.0);
            for (size_t i = 0; i < hist_positions.size(); ++i) {
                const double w = std::exp(static_cast<double>(h_scores[i] - m_val));
                l_sum += w;
                const __nv_bfloat16* vp = &h_V_hist[(static_cast<size_t>(hist_positions[i]) * Hkv + hkv) * D];
                for (int d = 0; d < D; ++d) acc[static_cast<size_t>(d)] += w * static_cast<double>(__bfloat162float(vp[d]));
            }
            for (size_t i = 0; i < anc_nodes.size(); ++i) {
                const double w = std::exp(static_cast<double>(t_scores[i] - m_val));
                l_sum += w;
                const __nv_bfloat16* vp = &h_V_tree[(static_cast<size_t>(anc_nodes[i]) * Hkv + hkv) * D];
                for (int d = 0; d < D; ++d) acc[static_cast<size_t>(d)] += w * static_cast<double>(__bfloat162float(vp[d]));
            }

            const double inv_l = (l_sum > 0.0) ? (1.0 / l_sum) : 0.0;
            float* op = &out_f32[(static_cast<size_t>(u) * Hq + hq) * D];
            for (int d = 0; d < D; ++d) {
                const float gv = __bfloat162float(gp[d]);
                const float sig = 1.0f / (1.0f + std::exp(-gv));
                op[d] = static_cast<float>(acc[static_cast<size_t>(d)] * inv_l) * sig;
            }
        }
    }
}

void run_suite11_e8_nvfp4_and_k6v4_parity() {
    std::printf("\n=== [SUITE 11] Track E8-2 (NVFP4 Block-16) & E8-3 (K6V4 6b K / 4b V) GPU Parity + CUDA Graph ===\n");

    constexpr int   kHq        = 24;
    constexpr int   kHkv       = 2;
    constexpr int   kD         = 256;
    constexpr int   kNumPages  = 4;
    constexpr int   kHistToks  = 1152; // Page 0 [0..511] flushed even when tail_pages=2; Pages 1..2 in tail!
    constexpr int   kPrefT     = 32;
    constexpr int   kTreeV     = 8;
    constexpr int   kTotToks   = kHistToks + kPrefT + kTreeV;
    constexpr int   kSplits    = 8;
    constexpr int   kTestSparseCap = 81; // < (kHistToks >> 2) = 288 so true sparse mode engages!
    constexpr float kCustomTheta = 500000.0f;

    struct E8ModeCfg {
        bool        is_k6v4;
        const char* name;
        double      cos_thresh;
        size_t      blk_bytes;
        size_t      sc_bytes;
    };
    const E8ModeCfg modes[2] = {
        {false, "nvfp4", 0.995, 1152ULL, 8ULL * sizeof(float)},
        {true,  "k6v4",  0.999, 1344ULL, 8ULL * sizeof(float)},
    };
    const int tail_cfgs[2] = {0, 2};

    uint32_t rng = 0xE8020311u;

    // Shared normalized RoPE test weights (`q_norm`, `k_norm`) for custom `rope_theta=500000.0f`
    std::vector<float> h_qn(kD), h_kn(kD);
    for (int d = 0; d < kD; ++d) {
        h_qn[static_cast<size_t>(d)] = 0.90f + 0.20f * std::sin(static_cast<float>(d) * 0.13f);
        h_kn[static_cast<size_t>(d)] = 0.92f + 0.18f * std::cos(static_cast<float>(d) * 0.17f);
    }
    float *d_qn = nullptr, *d_kn = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qn, kD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kn, kD * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_qn, h_qn.data(), kD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kn, h_kn.data(), kD * sizeof(float), cudaMemcpyHostToDevice));

    // Generate raw pre-RoPE QG, K, V and transform via `fl::qsa_qk_norm_rope(..., kCustomTheta, kEps)`!
    std::vector<__half> h_qg_raw(static_cast<size_t>(kTotToks) * kHq * 2 * kD);
    std::vector<__half> h_k_raw(static_cast<size_t>(kTotToks) * kHkv * kD);
    std::vector<__half> h_v_raw(static_cast<size_t>(kTotToks) * kHkv * kD);
    std::vector<int32_t> h_pos_all(kTotToks);
    for (int p = 0; p < kTotToks; ++p) h_pos_all[static_cast<size_t>(p)] = p;
    // Realistic structured LLM Q/K/V subspace + per-token dither (matches test_muse_nvfp4_kv.cu):
    // constructive multi-key matches across Page 0 (quantized) + Page 1 (tail when tail_pages=2)
    for (int p = 0; p < kTotToks; ++p) {
        for (int hq = 0; hq < kHq; ++hq) {
            const int hkv = hq / (kHq / kHkv);
            for (int d = 0; d < kD; ++d) {
                const float ph = static_cast<float>(d) * 0.13f + static_cast<float>(hkv * 3 + (hq % 3)) * 0.27f;
                const float qv = 1.2f * std::cos(ph) + 0.6f * std::sin(ph * 0.5f) + 0.25f * rand_sym(rng, 1.0f);
                const float gv = rand_sym(rng, 1.5f);
                h_qg_raw[(static_cast<size_t>(p) * kHq + hq) * (2 * kD) + d]      = __float2half_rn(qv);
                h_qg_raw[(static_cast<size_t>(p) * kHq + hq) * (2 * kD) + kD + d] = __float2half_rn(gv);
            }
        }
        for (int hkv = 0; hkv < kHkv; ++hkv) {
            for (int d = 0; d < kD; ++d) {
                const float ph = static_cast<float>(d) * 0.13f + static_cast<float>(hkv * 3) * 0.27f;
                const float kv = ((p & 3) == 0)
                    ? (1.3f * std::cos(ph) + 0.5f * std::sin(ph * 0.5f) + 0.20f * rand_sym(rng, 1.0f))
                    : (0.9f * std::cos(ph + static_cast<float>(p & 7) * 0.35f) +
                       0.6f * std::sin(static_cast<float>(d) * 0.09f + static_cast<float>(p & 15) * 0.20f) +
                       0.20f * rand_sym(rng, 1.0f));
                const float blk_amp = ((d >> 4) == 5) ? 2.0f : (0.75f + 0.45f * std::fabs(std::sin(static_cast<float>(d >> 4) * 0.9f + static_cast<float>(hkv))));
                const float dither  = 0.20f * std::sin(static_cast<float>(d) * 1.31f + static_cast<float>(p) * 0.73f)
                                    + 0.18f * rand_sym(rng, 1.0f);
                const float vv = (1.1f * std::sin(static_cast<float>(d) * 0.19f + static_cast<float>(hkv) * 0.5f)
                                + 0.45f * std::cos(static_cast<float>(d) * 0.11f + static_cast<float>(hkv) * 0.3f)
                                + dither) * blk_amp;
                h_k_raw[(static_cast<size_t>(p) * kHkv + hkv) * kD + d] = __float2half_rn(kv);
                h_v_raw[(static_cast<size_t>(p) * kHkv + hkv) * kD + d] = __float2half_rn(vv);
            }
        }
    }

    __half *d_qg_raw = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr;
    __nv_bfloat16 *d_Q_all = nullptr, *d_G_all = nullptr, *d_K_all = nullptr, *d_V_all = nullptr;
    int32_t* d_pos_all = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qg_raw, h_qg_raw.size() * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_k_raw,  h_k_raw.size()  * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_v_raw,  h_v_raw.size()  * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_Q_all,  static_cast<size_t>(kTotToks) * kHq  * kD * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_G_all,  static_cast<size_t>(kTotToks) * kHq  * kD * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_K_all,  static_cast<size_t>(kTotToks) * kHkv * kD * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_V_all,  static_cast<size_t>(kTotToks) * kHkv * kD * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_pos_all, kTotToks * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_qg_raw,  h_qg_raw.data(),  h_qg_raw.size() * sizeof(__half),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k_raw,   h_k_raw.data(),   h_k_raw.size()  * sizeof(__half),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v_raw,   h_v_raw.data(),   h_v_raw.size()  * sizeof(__half),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pos_all, h_pos_all.data(), kTotToks * sizeof(int32_t),        cudaMemcpyHostToDevice));

    fl::qsa_qk_norm_rope(
        d_qg_raw, d_k_raw, d_qn, d_kn, d_pos_all,
        d_Q_all, d_G_all, d_K_all,
        kTotToks, kHq, kHkv, kCustomTheta, kEps, nullptr);
    fl::f16_to_bf16(d_v_raw, d_V_all, kTotToks * kHkv * kD, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_Q_all(static_cast<size_t>(kTotToks) * kHq * kD);
    std::vector<__nv_bfloat16> h_G_all(static_cast<size_t>(kTotToks) * kHq * kD);
    std::vector<__nv_bfloat16> h_K_all(static_cast<size_t>(kTotToks) * kHkv * kD);
    std::vector<__nv_bfloat16> h_V_all(static_cast<size_t>(kTotToks) * kHkv * kD);
    CHECK_CUDA(cudaMemcpy(h_Q_all.data(), d_Q_all, h_Q_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_G_all.data(), d_G_all, h_G_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_K_all.data(), d_K_all, h_K_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_V_all.data(), d_V_all, h_V_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // Shared scratch buffers
    __half *d_K_tail = nullptr, *d_V_tail = nullptr;
    int32_t *d_tpid = nullptr, *d_pt = nullptr, *d_sblks = nullptr;
    __nv_bfloat16 *d_Y0 = nullptr, *d_Y1 = nullptr;
    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
    const size_t max_tail_elems = 2ULL * kHkv * 512ULL * kD;
    CHECK_CUDA(cudaMalloc(&d_K_tail, max_tail_elems * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_V_tail, max_tail_elems * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_tpid,   2 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pt,     kNumPages * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sblks,  static_cast<size_t>(kPrefT) * kTestSparseCap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_Y0,     static_cast<size_t>(kPrefT) * kHq * kD * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y1,     static_cast<size_t>(kPrefT) * kHq * kD * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_pm,     static_cast<size_t>(kPrefT) * kHq * kSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pl,     static_cast<size_t>(kPrefT) * kHq * kSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_po,     static_cast<size_t>(kPrefT) * kHq * kSplits * kD * sizeof(float)));
    std::array<int32_t, kNumPages> h_pt{0, 1, 2, 3};
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), sizeof(h_pt), cudaMemcpyHostToDevice));

    // Branching V_tree=8 plan:
    //   0 (root, depth 0) -> 1 (d1) -> 3 (d2) -> 6 (d3)
    //                     -> 1 (d1) -> 4 (d2)
    //                     -> 2 (d1) -> 5 (d2) -> 7 (d3)
    fl::DFlash2TreePlanPod h_plan{};
    h_plan.size = kTreeV;
    const int parents[kTreeV] = {-1, 0, 0, 1, 1, 2, 3, 5};
    const int depths[kTreeV]  = { 0, 1, 1, 2, 2, 2, 3, 3};
    for (int u = 0; u < kTreeV; ++u) {
        h_plan.parent_idx[u] = parents[u];
        h_plan.depth[u]      = depths[u];
        uint32_t mask = 0u;
        int cur = u;
        while (cur >= 0) {
            mask |= (1u << cur);
            cur = parents[cur];
        }
        h_plan.ancestor_mask[u] = mask;
    }
    fl::DFlash2TreePlanPod* d_plan = nullptr;
    int32_t* d_anchor_pos = nullptr;
    int32_t* d_win_path   = nullptr;
    int32_t* d_n_commit   = nullptr;
    void*    d_tree_ws    = nullptr;
    fl::QsaTreeLayerDescPod* d_layer_desc = nullptr;
    const size_t tree_ws_b = fl::qsa_tree_decode_workspace_bytes(kTreeV, kHq, kSplits, kD);
    CHECK_CUDA(cudaMalloc(&d_plan, sizeof(h_plan)));
    CHECK_CUDA(cudaMalloc(&d_anchor_pos, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_win_path, 4 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_n_commit, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tree_ws, tree_ws_b));
    CHECK_CUDA(cudaMalloc(&d_layer_desc, sizeof(fl::QsaTreeLayerDescPod)));
    CHECK_CUDA(cudaMemcpy(d_plan, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));

    // Precompute FP32 exact reference outputs (independent of KV quantization mode!)
    const int dec_T = 4;
    std::vector<__nv_bfloat16> h_Q_dec(h_Q_all.begin() + static_cast<size_t>(kHistToks) * kHq * kD,
                                       h_Q_all.begin() + static_cast<size_t>(kHistToks + dec_T) * kHq * kD);
    std::vector<__nv_bfloat16> h_G_dec(h_G_all.begin() + static_cast<size_t>(kHistToks) * kHq * kD,
                                       h_G_all.begin() + static_cast<size_t>(kHistToks + dec_T) * kHq * kD);
    std::vector<int32_t> h_qpos_dec(dec_T);
    for (int t = 0; t < dec_T; ++t) h_qpos_dec[static_cast<size_t>(t)] = kHistToks + t;

    std::vector<__nv_bfloat16> h_Q_pref(h_Q_all.begin() + static_cast<size_t>(kHistToks) * kHq * kD,
                                        h_Q_all.begin() + static_cast<size_t>(kHistToks + kPrefT) * kHq * kD);
    std::vector<__nv_bfloat16> h_G_pref(h_G_all.begin() + static_cast<size_t>(kHistToks) * kHq * kD,
                                        h_G_all.begin() + static_cast<size_t>(kHistToks + kPrefT) * kHq * kD);
    std::vector<int32_t> h_qpos_pref(kPrefT);
    for (int t = 0; t < kPrefT; ++t) h_qpos_pref[static_cast<size_t>(t)] = kHistToks + t;

    std::vector<int32_t> h_sblks_pref(static_cast<size_t>(kPrefT) * kTestSparseCap, -1);
    for (int t = 0; t < kPrefT; ++t) {
        int c = 0;
        for (int b = 0; b < 64; ++b) h_sblks_pref[static_cast<size_t>(t) * kTestSparseCap + (c++)] = b * 2; // Page 0 quantized
        for (int b = 128; b < 144; ++b) h_sblks_pref[static_cast<size_t>(t) * kTestSparseCap + (c++)] = b;  // Page 1
        h_sblks_pref[static_cast<size_t>(t) * kTestSparseCap + (c++)] = (kHistToks + t) >> 2;               // Self block
    }
    CHECK_CUDA(cudaMemcpy(d_sblks, h_sblks_pref.data(), h_sblks_pref.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<float> ref_dec_dense, ref_dec_sparse, ref_pref_dense, ref_pref_sparse;
    cpu_qsa_attention_ref(h_Q_dec,  h_K_all, h_V_all, h_G_dec,  h_qpos_dec,  dec_T,  kHq, kHkv, nullptr, 0, ref_dec_dense);
    cpu_qsa_attention_ref(h_Q_dec,  h_K_all, h_V_all, h_G_dec,  h_qpos_dec,  dec_T,  kHq, kHkv, &h_sblks_pref, kTestSparseCap, ref_dec_sparse);
    cpu_qsa_attention_ref(h_Q_pref, h_K_all, h_V_all, h_G_pref, h_qpos_pref, kPrefT, kHq, kHkv, nullptr, 0, ref_pref_dense);
    cpu_qsa_attention_ref(h_Q_pref, h_K_all, h_V_all, h_G_pref, h_qpos_pref, kPrefT, kHq, kHkv, &h_sblks_pref, kTestSparseCap, ref_pref_sparse);

    const int tree_base = kHistToks + kPrefT;
    std::vector<__nv_bfloat16> h_Q_tree(h_Q_all.begin() + static_cast<size_t>(tree_base) * kHq * kD,
                                        h_Q_all.begin() + static_cast<size_t>(tree_base + kTreeV) * kHq * kD);
    std::vector<__nv_bfloat16> h_G_tree(h_G_all.begin() + static_cast<size_t>(tree_base) * kHq * kD,
                                        h_G_all.begin() + static_cast<size_t>(tree_base + kTreeV) * kHq * kD);
    std::vector<__nv_bfloat16> h_K_tree(h_K_all.begin() + static_cast<size_t>(tree_base) * kHkv * kD,
                                        h_K_all.begin() + static_cast<size_t>(tree_base + kTreeV) * kHkv * kD);
    std::vector<__nv_bfloat16> h_V_tree(h_V_all.begin() + static_cast<size_t>(tree_base) * kHkv * kD,
                                        h_V_all.begin() + static_cast<size_t>(tree_base + kTreeV) * kHkv * kD);
    std::vector<float> ref_tree_dense, ref_tree_sparse;
    cpu_qsa_tree_attention_ref(
        h_Q_tree, h_K_all, h_V_all, h_K_tree, h_V_tree, h_G_tree,
        kHistToks + kPrefT, h_plan, kHq, kHkv, nullptr, 0, ref_tree_dense);
    cpu_qsa_tree_attention_ref(
        h_Q_tree, h_K_all, h_V_all, h_K_tree, h_V_tree, h_G_tree,
        kHistToks + kPrefT, h_plan, kHq, kHkv, &h_sblks_pref, kTestSparseCap, ref_tree_sparse);

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    for (const auto& mc : modes) {
        const size_t kv_bytes = static_cast<size_t>(kNumPages) * kHkv * 128ULL * mc.blk_bytes;
        const size_t sc_bytes = static_cast<size_t>(kNumPages) * kHkv * 128ULL * mc.sc_bytes;
        uint8_t* d_kv_pages = nullptr;
        float*   d_kv_sc    = nullptr;
        CHECK_CUDA(cudaMalloc(&d_kv_pages, kv_bytes));
        if (sc_bytes > 0) CHECK_CUDA(cudaMalloc(&d_kv_sc, sc_bytes));

        for (int tail_pages : tail_cfgs) {
            CHECK_CUDA(cudaMemset(d_kv_pages, 0, kv_bytes));
            if (d_kv_sc) CHECK_CUDA(cudaMemset(d_kv_sc, 0, sc_bytes));
            fl::RollingTailViewPod tv_rw{
                tail_pages > 0 ? d_K_tail : nullptr,
                tail_pages > 0 ? d_V_tail : nullptr,
                tail_pages > 0 ? d_tpid   : nullptr,
                tail_pages};
            fl::RollingTailConstViewPod tv_ro{tv_rw.K_tail, tv_rw.V_tail, tv_rw.tail_page_ids, tail_pages};
            if (tail_pages > 0) fl::qsa_k4v4_tail_reset(tv_rw, st);

            auto write_kv = [&](int start_p, int count) {
                if (mc.is_k6v4) {
                    fl::qsa_k6v4_tail_write_kv(
                        d_K_all + static_cast<size_t>(start_p) * kHkv * kD,
                        d_V_all + static_cast<size_t>(start_p) * kHkv * kD,
                        tv_rw, d_kv_pages, d_kv_sc, d_pt, d_pos_all + start_p, count, kHkv, st);
                } else {
                    fl::qsa_nvfp4_tail_write_kv(
                        d_K_all + static_cast<size_t>(start_p) * kHkv * kD,
                        d_V_all + static_cast<size_t>(start_p) * kHkv * kD,
                        tv_rw, d_kv_pages, d_kv_sc, d_pt, d_pos_all + start_p, count, kHkv, st);
                }
            };

            // 1) Scatter history [0..kHistToks) + incremental decode [kHistToks..kHistToks+dec_T)
            write_kv(0, kHistToks);
            write_kv(kHistToks, dec_T);

            auto run_decode = [&](const int32_t* sblks_ptr, int sblk_str, __nv_bfloat16* d_out, cudaStream_t s) {
                if (mc.is_k6v4) {
                    CHECK_CUDA(fl::qsa_k6v4_tail_decode(
                        d_Q_all + static_cast<size_t>(kHistToks) * kHq * kD,
                        reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc, tv_ro, d_pt,
                        d_pos_all + kHistToks, sblks_ptr, sblk_str,
                        d_G_all + static_cast<size_t>(kHistToks) * kHq * kD,
                        d_pm, d_pl, d_po, d_out, dec_T, kHq, kHkv, kSplits, s));
                } else {
                    CHECK_CUDA(fl::qsa_nvfp4_tail_decode(
                        d_Q_all + static_cast<size_t>(kHistToks) * kHq * kD,
                        reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc, tv_ro, d_pt,
                        d_pos_all + kHistToks, sblks_ptr, sblk_str,
                        d_G_all + static_cast<size_t>(kHistToks) * kHq * kD,
                        d_pm, d_pl, d_po, d_out, dec_T, kHq, kHkv, kSplits, s));
                }
            };

            const size_t y_dec_n = static_cast<size_t>(dec_T) * kHq * kD;
            std::vector<__nv_bfloat16> h_Y0(y_dec_n), h_Y1(y_dec_n);
            run_decode(nullptr, 0, d_Y0, st);
            run_decode(nullptr, 0, d_Y1, st);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(h_Y0.data(), d_Y0, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_Y1.data(), d_Y1, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const DiffMetrics m_dec_det = compare_bf16(h_Y0.data(), h_Y1.data(), y_dec_n);
            const DiffMetrics m_dec_dn  = compare_bf16_vs_f32(h_Y0.data(), ref_dec_dense.data(), y_dec_n);
            CHECK(m_dec_det.n_nan_inf == 0 && m_dec_det.diff_bits == 0,
                  "Suite 11 %s (tail=%d) dense decode non-deterministic: diff_bits=%zu", mc.name, tail_pages, m_dec_det.diff_bits);
            CHECK(m_dec_dn.n_nan_inf == 0 && m_dec_dn.cos_sim > mc.cos_thresh,
                  "Suite 11 %s (tail=%d) dense decode parity fail: cos=%.6f (need >%.3f) max_abs=%.4f",
                  mc.name, tail_pages, m_dec_dn.cos_sim, mc.cos_thresh, m_dec_dn.max_abs);

            // Sparse decode
            run_decode(d_sblks, kTestSparseCap, d_Y0, st);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(h_Y0.data(), d_Y0, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const DiffMetrics m_dec_sp = compare_bf16_vs_f32(h_Y0.data(), ref_dec_sparse.data(), y_dec_n);
            CHECK(m_dec_sp.n_nan_inf == 0 && m_dec_sp.cos_sim > mc.cos_thresh,
                  "Suite 11 %s (tail=%d) sparse decode parity fail: cos=%.6f (need >%.3f)",
                  mc.name, tail_pages, m_dec_sp.cos_sim, mc.cos_thresh);

            // 2) Scatter remaining prefill tokens [kHistToks+dec_T .. kHistToks+kPrefT) + Dense & Sparse Prefill (T=32)
            write_kv(kHistToks + dec_T, kPrefT - dec_T);
            auto run_prefill = [&](const int32_t* sblks_ptr, int sblk_str, __nv_bfloat16* d_out) {
                if (mc.is_k6v4) {
                    CHECK_CUDA(fl::qsa_k6v4_tail_sparse_prefill(
                        d_Q_all + static_cast<size_t>(kHistToks) * kHq * kD,
                        reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc, tv_ro, d_pt,
                        d_pos_all + kHistToks, sblks_ptr, sblk_str,
                        d_G_all + static_cast<size_t>(kHistToks) * kHq * kD,
                        d_out, kPrefT, kHq, kHkv, st));
                } else {
                    CHECK_CUDA(fl::qsa_nvfp4_tail_sparse_prefill(
                        d_Q_all + static_cast<size_t>(kHistToks) * kHq * kD,
                        reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc, tv_ro, d_pt,
                        d_pos_all + kHistToks, sblks_ptr, sblk_str,
                        d_G_all + static_cast<size_t>(kHistToks) * kHq * kD,
                        d_out, kPrefT, kHq, kHkv, st));
                }
            };
            const size_t y_pref_n = static_cast<size_t>(kPrefT) * kHq * kD;
            std::vector<__nv_bfloat16> h_Yp0(y_pref_n), h_Yp1(y_pref_n);
            run_prefill(nullptr, 0, d_Y0);
            run_prefill(nullptr, 0, d_Y1);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(h_Yp0.data(), d_Y0, y_pref_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_Yp1.data(), d_Y1, y_pref_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const DiffMetrics m_pf_det = compare_bf16(h_Yp0.data(), h_Yp1.data(), y_pref_n);
            const DiffMetrics m_pf_dn  = compare_bf16_vs_f32(h_Yp0.data(), ref_pref_dense.data(), y_pref_n);
            CHECK(m_pf_det.n_nan_inf == 0 && m_pf_det.diff_bits == 0 && m_pf_dn.n_nan_inf == 0 && m_pf_dn.cos_sim > mc.cos_thresh,
                  "Suite 11 %s (tail=%d) dense prefill fail: det=%zu cos=%.6f", mc.name, tail_pages, m_pf_det.diff_bits, m_pf_dn.cos_sim);

            run_prefill(d_sblks, kTestSparseCap, d_Y0);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(h_Yp0.data(), d_Y0, y_pref_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const DiffMetrics m_pf_sp = compare_bf16_vs_f32(h_Yp0.data(), ref_pref_sparse.data(), y_pref_n);
            CHECK(m_pf_sp.n_nan_inf == 0 && m_pf_sp.cos_sim > mc.cos_thresh,
                  "Suite 11 %s (tail=%d) sparse prefill fail: cos=%.6f", mc.name, tail_pages, m_pf_sp.cos_sim);

            // 3) Branching Tree-Verify (`V_tree=8`, dense & sparse)
            const int32_t past_len_h = kHistToks + kPrefT;
            CHECK_CUDA(cudaMemcpyAsync(d_anchor_pos, &past_len_h, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            auto run_tree = [&](const int32_t* sblks_ptr, int sblk_str, __nv_bfloat16* d_out, cudaStream_t s) {
                if (mc.is_k6v4) {
                    CHECK_CUDA(fl::qsa_k6v4_tree_decode_plan(
                        d_Q_all + static_cast<size_t>(tree_base) * kHq * kD,
                        d_K_all + static_cast<size_t>(tree_base) * kHkv * kD,
                        d_V_all + static_cast<size_t>(tree_base) * kHkv * kD,
                        reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc,
                        tv_ro.K_tail, tv_ro.V_tail, tv_ro.tail_page_ids, tail_pages, d_pt,
                        d_anchor_pos, d_plan, sblks_ptr, sblk_str,
                        d_G_all + static_cast<size_t>(tree_base) * kHq * kD,
                        d_tree_ws, d_out, kTreeV, kHq, kHkv, kSplits, s));
                } else {
                    CHECK_CUDA(fl::qsa_nvfp4_tree_decode_plan(
                        d_Q_all + static_cast<size_t>(tree_base) * kHq * kD,
                        d_K_all + static_cast<size_t>(tree_base) * kHkv * kD,
                        d_V_all + static_cast<size_t>(tree_base) * kHkv * kD,
                        reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc,
                        tv_ro.K_tail, tv_ro.V_tail, tv_ro.tail_page_ids, tail_pages, d_pt,
                        d_anchor_pos, d_plan, sblks_ptr, sblk_str,
                        d_G_all + static_cast<size_t>(tree_base) * kHq * kD,
                        d_tree_ws, d_out, kTreeV, kHq, kHkv, kSplits, s));
                }
            };
            const size_t y_tree_n = static_cast<size_t>(kTreeV) * kHq * kD;
            std::vector<__nv_bfloat16> h_Yt_eager(y_tree_n), h_Yt_sp(y_tree_n);
            run_tree(nullptr, 0, d_Y0, st);
            run_tree(d_sblks, kTestSparseCap, d_Y1, st);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(h_Yt_eager.data(), d_Y0, y_tree_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_Yt_sp.data(),    d_Y1, y_tree_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const DiffMetrics m_tr_dn = compare_bf16_vs_f32(h_Yt_eager.data(), ref_tree_dense.data(), y_tree_n);
            const DiffMetrics m_tr_sp = compare_bf16_vs_f32(h_Yt_sp.data(),    ref_tree_sparse.data(), y_tree_n);
            CHECK(m_tr_dn.n_nan_inf == 0 && m_tr_dn.cos_sim > mc.cos_thresh,
                  "Suite 11 %s (tail=%d) dense tree-verify fail: cos=%.6f", mc.name, tail_pages, m_tr_dn.cos_sim);
            CHECK(m_tr_sp.n_nan_inf == 0 && m_tr_sp.cos_sim > mc.cos_thresh,
                  "Suite 11 %s (tail=%d) sparse tree-verify fail: cos=%.6f", mc.name, tail_pages, m_tr_sp.cos_sim);

            // 4) CUDA Graph Capture + 5x Replay Determinism for BOTH Decode AND Tree-Verify!
            cudaGraph_t gr_dec = nullptr, gr_tree = nullptr;
            cudaGraphExec_t ex_dec = nullptr, ex_tree = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            run_decode(nullptr, 0, d_Y1, st);
            CHECK_CUDA(cudaStreamEndCapture(st, &gr_dec));
            CHECK_CUDA(cudaGraphInstantiate(&ex_dec, gr_dec, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphDestroy(gr_dec));

            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            run_tree(nullptr, 0, d_Y1, st);
            CHECK_CUDA(cudaStreamEndCapture(st, &gr_tree));
            CHECK_CUDA(cudaGraphInstantiate(&ex_tree, gr_tree, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphDestroy(gr_tree));

            // Eager decode reference at current state
            run_decode(nullptr, 0, d_Y0, st);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(h_Y0.data(), d_Y0, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            for (int it = 0; it < 5; ++it) {
                CHECK_CUDA(cudaMemsetAsync(d_Y1, 0, y_dec_n * sizeof(__nv_bfloat16), st));
                CHECK_CUDA(cudaGraphLaunch(ex_dec, st));
                CHECK_CUDA(cudaStreamSynchronize(st));
                CHECK_CUDA(cudaMemcpy(h_Y1.data(), d_Y1, y_dec_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                const DiffMetrics mg = compare_bf16(h_Y1.data(), h_Y0.data(), y_dec_n);
                CHECK(mg.diff_bits == 0, "Suite 11 %s (tail=%d) graphed decode drift iter=%d: diff_bits=%zu",
                      mc.name, tail_pages, it, mg.diff_bits);
            }
            for (int it = 0; it < 5; ++it) {
                CHECK_CUDA(cudaMemsetAsync(d_Y1, 0, y_tree_n * sizeof(__nv_bfloat16), st));
                CHECK_CUDA(cudaGraphLaunch(ex_tree, st));
                CHECK_CUDA(cudaStreamSynchronize(st));
                CHECK_CUDA(cudaMemcpy(h_Yt_sp.data(), d_Y1, y_tree_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                const DiffMetrics mgt = compare_bf16(h_Yt_sp.data(), h_Yt_eager.data(), y_tree_n);
                CHECK(mgt.diff_bits == 0, "Suite 11 %s (tail=%d) graphed tree-verify drift iter=%d: diff_bits=%zu",
                      mc.name, tail_pages, it, mgt.diff_bits);
            }
            CHECK_CUDA(cudaGraphExecDestroy(ex_tree));
            CHECK_CUDA(cudaGraphExecDestroy(ex_dec));

            // 5) Commit winning path {0, 1, 3, 6} via `compact_tree_all_layers` & verify post-commit decode!
            const int32_t h_win[4] = {0, 1, 3, 6};
            const int32_t h_nc = 4;
            CHECK_CUDA(cudaMemcpyAsync(d_win_path, h_win, sizeof(h_win), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_n_commit, &h_nc, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            fl::QsaTreeLayerDescPod h_ld{};
            h_ld.K_tree_spec   = d_K_all + static_cast<size_t>(tree_base) * kHkv * kD;
            h_ld.V_tree_spec   = d_V_all + static_cast<size_t>(tree_base) * kHkv * kD;
            h_ld.K_tail        = tv_rw.K_tail;
            h_ld.V_tail        = tv_rw.V_tail;
            h_ld.tail_page_ids = tv_rw.tail_page_ids;
            h_ld.KV_pages_k4v4 = d_kv_pages;
            h_ld.KV_pages_sc   = d_kv_sc;
            CHECK_CUDA(cudaMemcpyAsync(d_layer_desc, &h_ld, sizeof(h_ld), cudaMemcpyHostToDevice, st));

            if (mc.is_k6v4) {
                CHECK_CUDA(fl::qsa_k6v4_compact_tree_all_layers(
                    d_layer_desc, d_pt, d_win_path, d_n_commit, d_anchor_pos,
                    /*n_qsa_layers=*/1, kHkv, tail_pages, /*max_idx_blocks=*/512, /*raw_ring_mask=*/0,
                    kCustomTheta, kEps, /*host_n_commit=*/4, /*host_pre_anchor=*/past_len_h, st));
            } else {
                CHECK_CUDA(fl::qsa_nvfp4_compact_tree_all_layers(
                    d_layer_desc, d_pt, d_win_path, d_n_commit, d_anchor_pos,
                    /*n_qsa_layers=*/1, kHkv, tail_pages, /*max_idx_blocks=*/512, /*raw_ring_mask=*/0,
                    kCustomTheta, kEps, /*host_n_commit=*/4, /*host_pre_anchor=*/past_len_h, st));
            }

            // Decode at the committed leaf position `past_len_h + 3` (`win[3] == 6`)!
            const int32_t post_pos = past_len_h + 3;
            int32_t* d_post_pos = d_anchor_pos;
            CHECK_CUDA(cudaMemcpyAsync(d_post_pos, &post_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            if (mc.is_k6v4) {
                CHECK_CUDA(fl::qsa_k6v4_tail_decode(
                    d_Q_all + static_cast<size_t>(tree_base + 6) * kHq * kD,
                    reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc, tv_ro, d_pt,
                    d_post_pos, nullptr, 0,
                    d_G_all + static_cast<size_t>(tree_base + 6) * kHq * kD,
                    d_pm, d_pl, d_po, d_Y0, 1, kHq, kHkv, kSplits, st));
            } else {
                CHECK_CUDA(fl::qsa_nvfp4_tail_decode(
                    d_Q_all + static_cast<size_t>(tree_base + 6) * kHq * kD,
                    reinterpret_cast<const uint32_t*>(d_kv_pages), d_kv_sc, tv_ro, d_pt,
                    d_post_pos, nullptr, 0,
                    d_G_all + static_cast<size_t>(tree_base + 6) * kHq * kD,
                    d_pm, d_pl, d_po, d_Y0, 1, kHq, kHkv, kSplits, st));
            }
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> h_Y_post(static_cast<size_t>(kHq) * kD);
            CHECK_CUDA(cudaMemcpy(h_Y_post.data(), d_Y0, h_Y_post.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            // Exact FP32 reference for node 6 in the tree equals exact decode over `hist + winning path {0,1,3,6}`!
            const DiffMetrics m_commit = compare_bf16_vs_f32(
                h_Y_post.data(), ref_tree_dense.data() + static_cast<size_t>(6) * kHq * kD, h_Y_post.size());
            CHECK(m_commit.n_nan_inf == 0 && m_commit.cos_sim > mc.cos_thresh,
                  "Suite 11 %s (tail=%d) post-compact_tree decode fail: cos=%.6f", mc.name, tail_pages, m_commit.cos_sim);

            std::printf("  [PASS] %-5s tail=%d (theta=5e5): dec_dn=%.6f dec_sp=%.6f pref_dn=%.6f pref_sp=%.6f tree_dn=%.6f tree_sp=%.6f commit=%.6f | Graph 5x=0-bit\n",
                        mc.name, tail_pages, m_dec_dn.cos_sim, m_dec_sp.cos_sim, m_pf_dn.cos_sim, m_pf_sp.cos_sim,
                        m_tr_dn.cos_sim, m_tr_sp.cos_sim, m_commit.cos_sim);
        }

        if (d_kv_sc) CHECK_CUDA(cudaFree(d_kv_sc));
        CHECK_CUDA(cudaFree(d_kv_pages));
    }

    CHECK_CUDA(cudaStreamDestroy(st));
    CHECK_CUDA(cudaFree(d_layer_desc));
    CHECK_CUDA(cudaFree(d_tree_ws));
    CHECK_CUDA(cudaFree(d_n_commit));
    CHECK_CUDA(cudaFree(d_win_path));
    CHECK_CUDA(cudaFree(d_anchor_pos));
    CHECK_CUDA(cudaFree(d_plan));
    CHECK_CUDA(cudaFree(d_po));
    CHECK_CUDA(cudaFree(d_pl));
    CHECK_CUDA(cudaFree(d_pm));
    CHECK_CUDA(cudaFree(d_Y1));
    CHECK_CUDA(cudaFree(d_Y0));
    CHECK_CUDA(cudaFree(d_sblks));
    CHECK_CUDA(cudaFree(d_pt));
    CHECK_CUDA(cudaFree(d_tpid));
    CHECK_CUDA(cudaFree(d_V_tail));
    CHECK_CUDA(cudaFree(d_K_tail));
    CHECK_CUDA(cudaFree(d_pos_all));
    CHECK_CUDA(cudaFree(d_V_all));
    CHECK_CUDA(cudaFree(d_K_all));
    CHECK_CUDA(cudaFree(d_G_all));
    CHECK_CUDA(cudaFree(d_Q_all));
    CHECK_CUDA(cudaFree(d_v_raw));
    CHECK_CUDA(cudaFree(d_k_raw));
    CHECK_CUDA(cudaFree(d_qg_raw));
    CHECK_CUDA(cudaFree(d_kn));
    CHECK_CUDA(cudaFree(d_qn));
    std::printf("[PASS] Suite 11: E8-2 NVFP4 (cos>0.995) & E8-3 K6V4 (cos>0.999) + custom rope_theta + CUDA Graph ALL PASS!\n");
}

} // namespace

int main() {
    int dev_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev_count));
    CHECK(dev_count > 0, "No CUDA device available");
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Flash-Next Continuous Batching L1 GPU Parity Suite on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    run_suite1_ple_dilated_conv();
    run_suite2_gdn_parity();
    run_suite3_qsa_k4v4_and_fixup();
    run_suite4_solo_migration();
    run_suite5_coalesced_nvme_ple();
    run_suite6_penalties_and_sampler();
    run_suite7_2seg_cuda_graph_determinism();
    run_suite8_f3_ple_wait_copy_fast();
    run_suite9_f3_sam_gdn_ck16_ro();
    run_suite10_defect_dkm1_and_graphed_batch_spec();
    run_suite11_e8_nvfp4_and_k6v4_parity();

    CHECK_CUDA(cudaDeviceSynchronize());
    std::printf("\nALL 11 FLASH-NEXT BATCH L1 PARITY SUITES PASSED!\n");
    return 0;
}
