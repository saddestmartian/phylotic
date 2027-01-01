// Phylotic v3 D1 Phase 3 — Qwen4 Continuous Batching L1 GPU Kernel Parity & Stress Suite
// (`tests/test_qwen4_batch_parity.cu`)
//
// Links directly against `src/runners/qwen4_batch_kernels.cu` via the pure-C++20
// `src/runners/qwen4_batch_launchers.hpp` ABI and cross-checks all 16+ batched kernels
// against the existing solo Qwen4 reference kernels (`kernels/*.cuh`) and exact FP32 refs:
//
//   Suite 1: Batched Layer-1 PLE Dilated Conv1d Parity (`dilation=3` [35B] & `dilation=4` [M8],
//            decode `B in {1,2,8,16,32,64}` + dummy `slot=-1` & canary slot invariance +
//            ragged varlen prefill `T=512`, 0-ULP vs solo `ple_dilated_conv_add_kernel<true>`).
//   Suite 2: Batched GDN Conv1d + SiLU + L2-Norm & Delta-Rule Recurrence Parity
//            (`B in {1,2,8,16,32,64}` decode + ragged varlen prefill `T=512`, `Slot[0]` alias,
//            `do_wht64={false,true}`, `use_sigmoid={true,false}`, dummy `slot=-1` + canary
//            invariance vs solo `gdn_split_conv1d_silu_l2norm_decode_q2_kernel` +
//            `fused_gdn_step_norm_kernel`).
//   Suite 3: Batched QSA Paged Scatter + Indexer Q/K Pack + Paged Indexer Score + Top-512 +
//            Paged Attention (`BF16`, `K8V8`, `K4V4`) on real 4-sub-tensor `VmmPagedBlockPool`
//            with shuffled non-identity block tables, BOTH dense (`seq_len <= 2048`) AND sparse
//            (`seq_len = 3072 > 2048`, 6 x 512-tok pages), BOTH `fuse_h64_rot={false,true}`,
//            decode + varlen prefill + `gather_emit_hc4` dummy-slot zeroing.
//   Suite 4: Solo -> Paged QSA KV Migration (`launch_qwen4_migrate_solo_qsa_kv_to_paged`) across
//            `BF16`, `K8V8`, `K4V4` (both `k4v4_tail_pages=0` and rolling FP16 `k4v4_tail_pages=2`),
//            partial 4-tok `idx_k_raw` boundary (`committed_pos=1026`), neighbor slot invariance,
//            post-migration indexer + attention parity, and 0 leaked pages.
//   Suite 5: Sparse CSR Batch Penalties + Overflow (`70,000 > 65,536` entries) + Per-Row Sampler
//            Parity (`V=248320` & odd `V=10003`, greedy ties & `-0.0/+0.0`, heterogeneous `top_k`,
//            `top_p`, `min_p`, `temperature`, `repetition/presence/frequency` penalties, exact
//            Philox4x32-10 `(seed, pos, tok)` match vs solo `kernels/sampler.cuh` + CPU ref,
//            dummy `emit_slot_id < 0 -> -1`, zero-copy mapped host output).
//   Suite 6: Bucketed CUDA Graph Capture & 10x Replay Determinism (`B in {2,8,16,32,64}`)
//            running the full batched decode kernel chain with changing `row_to_slot`, `row_pos`,
//            and dummy `-1` rows -> `0` bit diffs across replays & `0` canary mutations.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "optc/paged_kv_pool.hpp"
#include "src/runners/qwen4_batch_launchers.hpp"

#include "qsa_flash_decode.cuh"
#include "qsa_prefill_k8v8.cuh"
#include "qsa_k4v4.cuh"
#include "ple_embed_conv.cuh"
#include "gdn_step_fused.cuh"
#include "qwen4_exact_ops.cuh"
#include "sampler.cuh"
#include "router_topk_sort.cuh"
#include "moe_nvfp4_grouped.cuh"
#include "moe_nvfp4_tc_prefill.cuh"
#include "moe_nvfp4_bf16tc_decode.cuh"
#include "mxf4_dense_gemm.cuh"
#include "fp8_e4m3_gemm.cuh"
#include "lm_head_int6_g32.cuh"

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
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace solo = optc::kernels;
namespace qb   = optc::q4_batch;

// ============================================================================
// Compile-Time ABI Verification (`PagedKvDeviceView` == `Qwen4BatchQsaKvDesc`)
// ============================================================================
static_assert(sizeof(optc::PagedKvDeviceView) == sizeof(qb::Qwen4BatchQsaKvDesc),
              "PagedKvDeviceView and Qwen4BatchQsaKvDesc must be ABI-identical");
static_assert(alignof(optc::PagedKvDeviceView) == alignof(qb::Qwen4BatchQsaKvDesc),
              "PagedKvDeviceView and Qwen4BatchQsaKvDesc alignment mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, pool_base) == offsetof(qb::Qwen4BatchQsaKvDesc, pool_base),
              "pool_base offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, d_block_tables) == offsetof(qb::Qwen4BatchQsaKvDesc, d_block_tables),
              "d_block_tables offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, bt_stride) == offsetof(qb::Qwen4BatchQsaKvDesc, bt_stride),
              "bt_stride offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, max_slots) == offsetof(qb::Qwen4BatchQsaKvDesc, max_slots),
              "max_slots offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, num_layers) == offsetof(qb::Qwen4BatchQsaKvDesc, num_layers),
              "num_layers offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, page_tokens) == offsetof(qb::Qwen4BatchQsaKvDesc, page_tokens),
              "page_tokens offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, num_sub_tensors) == offsetof(qb::Qwen4BatchQsaKvDesc, num_sub_tensors),
              "num_sub_tensors offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, page_stride_bytes) == offsetof(qb::Qwen4BatchQsaKvDesc, page_stride_bytes),
              "page_stride_bytes offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, layer_stride_bytes) == offsetof(qb::Qwen4BatchQsaKvDesc, layer_stride_bytes),
              "layer_stride_bytes offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, sub_offsets) == offsetof(qb::Qwen4BatchQsaKvDesc, sub_offsets),
              "sub_offsets offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, sub_bytes) == offsetof(qb::Qwen4BatchQsaKvDesc, sub_bytes),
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

constexpr int   kQsaHq       = 16;
constexpr int   kQsaHkv      = 2;
constexpr int   kQsaD        = 256;
constexpr int   kIdxH        = 4;
constexpr int   kIdxD        = 128;
constexpr int   kIdxBudget   = 2048;
constexpr int   kIdxBlocks   = 512;
constexpr int   kPageTokens  = 512;
constexpr float kRopeTheta   = 10000000.0f;
constexpr float kEps         = 1e-6f;

inline qb::Qwen4BatchQsaKvDesc to_qsa_kv_desc(const optc::PagedKvDeviceView& v) noexcept {
    qb::Qwen4BatchQsaKvDesc d{};
    std::memcpy(&d, &v, sizeof(d));
    return d;
}

inline const char* kv_mode_name(qb::Qwen4BatchKvMode m) noexcept {
    switch (m) {
        case qb::QWEN4_KV_BF16: return "BF16";
        case qb::QWEN4_KV_K8V8: return "K8V8";
        case qb::QWEN4_KV_K4V4: return "K4V4";
    }
    return "UNKNOWN";
}

inline std::array<size_t, 4> qsa_page_sub_bytes(qb::Qwen4BatchKvMode mode, int Hkv, bool with_idx) noexcept {
    std::array<size_t, 4> sb{0, 0, 0, 0};
    if (mode == qb::QWEN4_KV_BF16) {
        const size_t b = static_cast<size_t>(Hkv) * 512ULL * kQsaD * sizeof(__nv_bfloat16);
        sb[0] = b;
        sb[1] = b;
    } else if (mode == qb::QWEN4_KV_K8V8) {
        sb[0] = static_cast<size_t>(Hkv) * 128ULL * 512ULL * sizeof(uint32_t);
        sb[1] = static_cast<size_t>(Hkv) * 128ULL * 8ULL   * sizeof(float);
    } else {
        sb[0] = static_cast<size_t>(Hkv) * 128ULL * 256ULL * sizeof(uint32_t);
        sb[1] = static_cast<size_t>(Hkv) * 128ULL * 8ULL   * sizeof(float);
    }
    if (with_idx) {
        sb[2] = 128ULL * static_cast<size_t>(kIdxD / 4) * sizeof(int32_t); // 16,384 B
        sb[3] = 128ULL * sizeof(float);                                    //    512 B
    }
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

inline DiffMetrics compare_bf16(const __nv_bfloat16* got, const __nv_bfloat16* ref, size_t n) {
    DiffMetrics m{};
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (bf16_bits(got[i]) != bf16_bits(ref[i])) ++m.diff_bits;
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

inline DiffMetrics compare_fp16(const __half* got, const __half* ref, size_t n) {
    DiffMetrics m{};
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (fp16_bits(got[i]) != fp16_bits(ref[i])) ++m.diff_bits;
        const float fa = __half2float(got[i]);
        const float fb = __half2float(ref[i]);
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

inline DiffMetrics compare_f32(const float* got, const float* ref, size_t n) {
    DiffMetrics m{};
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (f32_bits(got[i]) != f32_bits(ref[i])) ++m.diff_bits;
        const float fa = got[i];
        const float fb = ref[i];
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

inline DiffMetrics compare_bf16_vs_f32(const __nv_bfloat16* got, const float* ref, size_t n) {
    DiffMetrics m{};
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float fa = __bfloat162float(got[i]);
        const float fb = ref[i];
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

inline DiffMetrics compare_fp16_vs_f32(const __half* got, const float* ref, size_t n) {
    DiffMetrics m{};
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float fa = __half2float(got[i]);
        const float fb = ref[i];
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

inline size_t count_byte_diffs(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    CHECK(a.size() == b.size(), "count_byte_diffs size mismatch: %zu vs %zu", a.size(), b.size());
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++diffs;
    }
    return diffs;
}

// ============================================================================
// Exact FP32 Reference Kernels for QSA BF16 and K4V4 (Dense & Sparse)
// ============================================================================
__device__ __forceinline__ float hash_sym_f32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (static_cast<float>(x & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f);
}

// Deterministic QG / KV / IdxQK generator keyed strictly by (slot_tag, pos_tag, seed).
static __global__ void fill_qsa_inputs_kernel(
    __nv_bfloat16* QG_in,        // [n_rows, 2*Hq*256]
    __nv_bfloat16* KV_in,        // [n_rows, 2*Hkv*256]
    __nv_bfloat16* IdxQK_in,     // [n_rows, (H_idx+1)*128]
    const int32_t* d_slot_tags,  // [n_rows]
    const int32_t* d_pos_tags,   // [n_rows]
    int n_rows, int Hq, int Hkv, uint32_t seed
) {
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= n_rows) return;

    const int slot_tag = d_slot_tags[r];
    const int pos_tag  = d_pos_tags[r];
    const int C_q  = Hq * kQsaD;
    const int C_kv = Hkv * kQsaD;
    const int C_ix = (kIdxH + 1) * kIdxD;

    const uint32_t base_k = seed
        ^ (static_cast<uint32_t>(slot_tag + 17) * 2654435761u)
        ^ (static_cast<uint32_t>(pos_tag + 31)  * 2246822519u);

    __nv_bfloat16* qg_row = QG_in + static_cast<size_t>(r) * (2 * C_q);
    for (int c = tid; c < 2 * C_q; c += blockDim.x) {
        const uint32_t k = base_k ^ (static_cast<uint32_t>(c) * 3266489917u);
        float val = 0.0f;
        if (c < C_q) {
            const int h = c / kQsaD;
            const int d = c % kQsaD;
            const float ph = static_cast<float>(d) * 0.13f + static_cast<float>(h * 3 + slot_tag) * 0.27f;
            val = 0.90f * cosf(ph) + 0.45f * sinf(ph * 0.5f + static_cast<float>(pos_tag & 31) * 0.19f)
                + 0.30f * hash_sym_f32(k);
        } else {
            val = hash_sym_f32(k ^ 0x9E3779B9u) * 1.4f;
        }
        qg_row[c] = __float2bfloat16(val);
    }

    __nv_bfloat16* kv_row = KV_in + static_cast<size_t>(r) * (2 * C_kv);
    for (int c = tid; c < 2 * C_kv; c += blockDim.x) {
        const uint32_t k = base_k ^ (static_cast<uint32_t>(c + 65537) * 3266489917u);
        float val = 0.0f;
        if (c < C_kv) {
            const int h = c / kQsaD;
            const int d = c % kQsaD;
            const float ph = static_cast<float>(d) * 0.13f + static_cast<float>(h * 5 + slot_tag) * 0.27f;
            val = 0.90f * cosf(ph + static_cast<float>(pos_tag & 15) * 0.17f)
                + 0.40f * sinf(ph * 0.5f)
                + 0.30f * hash_sym_f32(k);
        } else {
            const int h = (c - C_kv) / kQsaD;
            const int d = (c - C_kv) % kQsaD;
            val = 0.045f * sinf(static_cast<float>(d) * 0.17f + static_cast<float>(slot_tag + h * 7) * 0.37f)
                + 0.035f * hash_sym_f32(k ^ 0x517CC1B7u);
        }
        kv_row[c] = __float2bfloat16(val);
    }

    if (IdxQK_in != nullptr) {
        __nv_bfloat16* ix_row = IdxQK_in + static_cast<size_t>(r) * C_ix;
        for (int c = tid; c < C_ix; c += blockDim.x) {
            const uint32_t k = base_k ^ (static_cast<uint32_t>(c + 131071) * 1597334677u);
            const int d = c % kIdxD;
            // Create distinct peaks across 4-token blocks so Top-512 selection has clean margin
            const float blk_mod = cosf(static_cast<float>((pos_tag >> 2) * 3 + slot_tag * 7) * 0.11f + static_cast<float>(d) * 0.07f);
            const float val = 0.75f * blk_mod + 0.50f * hash_sym_f32(k);
            ix_row[c] = __float2bfloat16(val);
        }
    }
}

template <bool FUSE_H64_ROT>
static __global__ void exact_fp32_bf16_attn_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [T, Hq, 256]
    const __nv_bfloat16* __restrict__ K_pages_bf16,  // [P, Hkv, 512, 256]
    const __nv_bfloat16* __restrict__ V_pages_bf16,  // [P, Hkv, 512, 256]
    const int32_t* __restrict__ page_table,          // [max_pages]
    const int32_t* __restrict__ pos_ids,             // [T]
    const int32_t* __restrict__ sparse_blocks,       // [T, n_sparse_blocks] or nullptr
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,          // [T, gate_row_stride] or nullptr
    int gate_row_stride,
    float* __restrict__ Y_f32,                       // [T, Hq, 256]
    int T, int Hq, int Hkv, float scale
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int hq   = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 (8 dims/lane)
    if (t >= T || hq >= Hq) return;

    const int gqa = Hq / Hkv;
    const int hkv = hq / gqa;
    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks  = use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2);
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;

    float qf[8];
    const size_t q_off = (static_cast<size_t>(t) * Hq + hq) * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qf[i] = __bfloat162float(Q[q_off + i]) * scale;

    float o8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int bi = 0; bi < total_blks; ++bi) {
        const int blk_id = use_sparse ? sblk_row[bi] : bi;
        if (blk_id < 0) continue;
        const int base_pos = blk_id << 2;
        if (base_pos >= causal_len) continue;
        const int page_id = page_table[blk_id >> 7];
        const int slot0   = (blk_id & 127) << 2;

        for (int j = 0; j < 4; ++j) {
            const int kp = base_pos + j;
            if (kp >= causal_len) break;
            const size_t kv_off = (((static_cast<size_t>(page_id) * Hkv + hkv) * 512) + (slot0 + j)) * 256 + lane * 8;
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot += qf[i] * __bfloat162float(K_pages_bf16[kv_off + i]);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

            const float m_new   = fmaxf(m_i, dot);
            const float exp_old = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float w       = expf(dot - m_new);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o8[i] = o8[i] * exp_old + w * __bfloat162float(V_pages_bf16[kv_off + i]);
            }
            l_i = l_i * exp_old + w;
            m_i = m_new;
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] *= inv_l;

    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * 256 + lane * 8)
            : q_off;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float gf = __bfloat162float(gate[g_off + i]);
            o8[i] *= (1.0f / (1.0f + expf(-gf)));
        }
    }

    if constexpr (FUSE_H64_ROT) {
        solo::qsa_k4v4_detail::wht64_warp_8(o8, lane, 1.0f);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) Y_f32[q_off + i] = o8[i];
}

// Exact FP32 reference reading quantized H256-rotated K4V4 solo pages directly (dense or sparse).
template <bool FUSE_H64_ROT>
static __global__ void exact_fp32_k4v4_attn_ref_kernel(
    const __nv_bfloat16* __restrict__ Q,             // [T, Hq, 256]
    const uint32_t* __restrict__ KV_pages_k4v4,      // [P, Hkv, 128, 256] u32
    const float* __restrict__ KV_pages_sc,           // [P, Hkv, 128, 8] FP32
    const int32_t* __restrict__ page_table,          // [max_pages]
    const int32_t* __restrict__ pos_ids,             // [T]
    const int32_t* __restrict__ sparse_blocks,       // [T, n_sparse_blocks] or nullptr
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,          // [T, gate_row_stride] or nullptr
    int gate_row_stride,
    float* __restrict__ Y_f32,                       // [T, Hq, 256]
    int T, int Hq, int Hkv, float scale
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int hq   = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 (8 dims/lane)
    if (t >= T || hq >= Hq) return;

    const int gqa = Hq / Hkv;
    const int hkv = hq / gqa;
    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_blocks != nullptr) && (causal_len > n_sparse_blocks * 4);
    const int total_blks  = use_sparse ? n_sparse_blocks : ((causal_len + 3) >> 2);
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;

    float qf[8];
    const size_t q_off = (static_cast<size_t>(t) * Hq + hq) * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qf[i] = __bfloat162float(Q[q_off + i]);
    // Rotate Q by H256 so dot(H256(Q), H256(K_q)) == dot(Q, K_q)
    solo::qsa_k4v4_detail::wht256_warp_8(qf, lane, scale);

    auto unpack8_s4 = [](uint32_t w, float sc, float (&dst)[8]) {
        // Interleaved offset-8 layout: bits 0..15 -> {u0,u2,u4,u6}, bits 16..31 -> {u1,u3,u5,u7}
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
    // Unrotate V from H256 domain back to standard domain
    solo::qsa_k4v4_detail::wht256_warp_8(o8, lane, inv_l);

    if (gate != nullptr) {
        const size_t g_off = (gate_row_stride > 0)
            ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * 256 + lane * 8)
            : q_off;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float gf = __bfloat162float(gate[g_off + i]);
            o8[i] *= (1.0f / (1.0f + expf(-gf)));
        }
    }

    if constexpr (FUSE_H64_ROT) {
        solo::qsa_k4v4_detail::wht64_warp_8(o8, lane, 1.0f);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) Y_f32[q_off + i] = o8[i];
}

// ============================================================================
// SUITE 1 — Batched Layer-1 PLE Dilated Conv1d Parity (d=3 & d=4, Decode & Varlen)
// ============================================================================
static void run_suite1_ple_dilated_conv() {
    std::printf("\n=== [SUITE 1] Batched Layer-1 PLE Dilated Conv1d Parity (d=3 & d=4) ===\n");
    constexpr int kMaxSlots = 64;
    const int configs[][2] = {
        {1024, 4}, // mini_m8: H=256, C=1024, dilation=4
        {2048, 3}, // 35B-style dilation=3
    };

    for (const auto& cfg : configs) {
        const int C        = cfg[0];
        const int dilation = cfg[1];
        const size_t ple_bytes = static_cast<size_t>(C) * 12ULL * sizeof(__nv_bfloat16);
        const size_t slot_bytes = optc::paged_kv_align_up(ple_bytes);

        // Allocate standalone solo buffer for Slot[0] zero-copy aliasing
        uint8_t* d_slot0_alias = nullptr;
        CHECK_CUDA(cudaMalloc(&d_slot0_alias, slot_bytes));

        optc::LazySlotStateSlab slab;
        optc::SlotStateSlabConfig scfg{};
        scfg.max_slots        = kMaxSlots;
        scfg.slot_bytes       = slot_bytes;
        scfg.solo_slot0_alias = d_slot0_alias;
        CHECK(slab.init(scfg), "LazySlotStateSlab::init failed: %s", slab.last_error().c_str());

        std::vector<void*> slot_ptrs(kMaxSlots, nullptr);
        for (int s = 0; s < kMaxSlots; ++s) {
            CHECK(slab.acquire_slot(s, slot_ptrs[s], false), "acquire_slot(%d) failed", s);
        }
        CHECK(slot_ptrs[0] == d_slot0_alias, "Slot[0] alias mismatch");
        CHECK(slab.sync_slot_ptrs_to_device(), "sync_slot_ptrs_to_device failed");

        qb::Qwen4BatchStateSlabDesc sdesc{};
        sdesc.d_slot_ptrs  = slab.d_slot_ptrs();
        sdesc.off_ple_conv = 0;
        sdesc.max_slots    = kMaxSlots;

        uint32_t rng = 0x1010101u ^ static_cast<uint32_t>(dilation * 997);
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(C) * 4);
        for (auto& v : h_w) v = __float2bfloat16(rand_sym(rng, 0.35f));

        __nv_bfloat16* d_w = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // --- 1A. Batched Decode across B in {1, 2, 8, 16, 32, 64} with dummy -1 & canary slots ---
        const int buckets[] = {1, 2, 8, 16, 32, 64};
        for (int B : buckets) {
            const int n_steps = 4;
            const int n_real = (B == 1) ? 1 : ((B == 2) ? 1 : (B - (B / 4)));
            // Keep canary slots outside row_to_slot
            std::vector<int32_t> h_row_to_slot(static_cast<size_t>(B), -1);
            std::vector<bool> slot_used(kMaxSlots, false);
            for (int r = 0; r < n_real; ++r) {
                const int s = (r == 0) ? 0 : ((r * 5 + 3) % (kMaxSlots - 4)) + 1;
                if (!slot_used[s]) {
                    h_row_to_slot[r] = s;
                    slot_used[s] = true;
                }
            }
            // Choose a guaranteed untouched canary slot
            int canary_slot = -1;
            for (int s = kMaxSlots - 1; s >= 1; --s) {
                if (!slot_used[s]) { canary_slot = s; break; }
            }
            CHECK(canary_slot >= 0, "No canary slot available");

            // Initialize per-slot PLE conv history
            std::vector<std::vector<__nv_bfloat16>> h_init_state(kMaxSlots);
            for (int s = 0; s < kMaxSlots; ++s) {
                h_init_state[s].resize(static_cast<size_t>(C) * 12);
                for (auto& v : h_init_state[s]) v = __float2bfloat16(rand_sym(rng, 0.5f));
                CHECK_CUDA(cudaMemcpy(slot_ptrs[s], h_init_state[s].data(), ple_bytes, cudaMemcpyHostToDevice));
            }
            std::vector<uint8_t> canary_before(ple_bytes);
            CHECK_CUDA(cudaMemcpy(canary_before.data(), slot_ptrs[canary_slot], ple_bytes, cudaMemcpyDeviceToHost));

            int32_t* d_r2s = nullptr;
            __nv_bfloat16 *d_gv_raw = nullptr, *d_gv_norm = nullptr, *d_x_batch = nullptr;
            __nv_bfloat16 *d_solo_st = nullptr, *d_solo_raw = nullptr, *d_solo_norm = nullptr, *d_solo_x = nullptr;
            const size_t row_elems = static_cast<size_t>(B) * C;
            CHECK_CUDA(cudaMalloc(&d_r2s, static_cast<size_t>(B) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_gv_raw, row_elems * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_gv_norm, row_elems * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_x_batch, row_elems * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_st, ple_bytes));
            CHECK_CUDA(cudaMalloc(&d_solo_raw, static_cast<size_t>(n_steps) * C * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_norm, static_cast<size_t>(n_steps) * C * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_x, static_cast<size_t>(n_steps) * C * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(d_r2s, h_row_to_slot.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice));

            std::vector<std::vector<__nv_bfloat16>> step_raw(n_steps), step_norm(n_steps), step_x0(n_steps), step_x_got(n_steps);
            for (int st = 0; st < n_steps; ++st) {
                step_raw[st].resize(row_elems);
                step_norm[st].resize(row_elems);
                step_x0[st].resize(row_elems);
                step_x_got[st].resize(row_elems);
                for (size_t i = 0; i < row_elems; ++i) {
                    step_raw[st][i]  = __float2bfloat16(rand_sym(rng, 0.4f));
                    step_norm[st][i] = __float2bfloat16(rand_sym(rng, 0.5f));
                    step_x0[st][i]   = __float2bfloat16(rand_sym(rng, 0.6f));
                }
                CHECK_CUDA(cudaMemcpy(d_gv_raw, step_raw[st].data(), row_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_gv_norm, step_norm[st].data(), row_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_x_batch, step_x0[st].data(), row_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                qb::launch_qwen4_batch_ple_dilated_conv_decode(
                    d_gv_raw, d_gv_norm, sdesc, d_w, d_x_batch, d_r2s, B, C, dilation);
                CHECK_CUDA(cudaMemcpy(step_x_got[st].data(), d_x_batch, row_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            // Verify canary untouched
            std::vector<uint8_t> canary_after(ple_bytes);
            CHECK_CUDA(cudaMemcpy(canary_after.data(), slot_ptrs[canary_slot], ple_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(canary_before, canary_after) == 0,
                  "PLE decode B=%d d=%d mutated canary slot %d", B, dilation, canary_slot);

            // Cross-check active rows against solo ple_dilated_conv_add_kernel<true>
            size_t total_x_bit_diffs = 0;
            size_t total_st_bit_diffs = 0;
            for (int r = 0; r < B; ++r) {
                const int s = h_row_to_slot[r];
                if (s < 0) continue;
                std::vector<__nv_bfloat16> sr(static_cast<size_t>(n_steps) * C);
                std::vector<__nv_bfloat16> sn(static_cast<size_t>(n_steps) * C);
                std::vector<__nv_bfloat16> sx(static_cast<size_t>(n_steps) * C);
                for (int st = 0; st < n_steps; ++st) {
                    std::memcpy(sr.data() + static_cast<size_t>(st) * C, step_raw[st].data() + static_cast<size_t>(r) * C, C * sizeof(__nv_bfloat16));
                    std::memcpy(sn.data() + static_cast<size_t>(st) * C, step_norm[st].data() + static_cast<size_t>(r) * C, C * sizeof(__nv_bfloat16));
                    std::memcpy(sx.data() + static_cast<size_t>(st) * C, step_x0[st].data() + static_cast<size_t>(r) * C, C * sizeof(__nv_bfloat16));
                }
                CHECK_CUDA(cudaMemcpy(d_solo_st, h_init_state[s].data(), ple_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_raw, sr.data(), sr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_norm, sn.data(), sn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_x, sx.data(), sx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

                solo::ple_dilated_conv_add_kernel<true><<<(C + 255) / 256, 256>>>(
                    d_solo_raw, d_solo_norm, d_solo_st, d_w, d_solo_x, n_steps, C, dilation);
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> ref_x(sx.size()), ref_st(static_cast<size_t>(C) * 12), got_st(static_cast<size_t>(C) * 12);
                CHECK_CUDA(cudaMemcpy(ref_x.data(), d_solo_x, sx.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_st.data(), d_solo_st, ple_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_st.data(), slot_ptrs[s], ple_bytes, cudaMemcpyDeviceToHost));

                for (int st = 0; st < n_steps; ++st) {
                    const DiffMetrics dm = compare_bf16(
                        step_x_got[st].data() + static_cast<size_t>(r) * C,
                        ref_x.data() + static_cast<size_t>(st) * C,
                        C);
                    total_x_bit_diffs += dm.diff_bits;
                    CHECK(dm.n_nan_inf == 0 && dm.diff_bits == 0,
                          "PLE decode X mismatch B=%d d=%d r=%d st=%d diff_bits=%zu max_abs=%.3e",
                          B, dilation, r, st, dm.diff_bits, dm.max_abs);
                }
                const DiffMetrics ds = compare_bf16(got_st.data(), ref_st.data(), static_cast<size_t>(C) * 12);
                total_st_bit_diffs += ds.diff_bits;
                CHECK(ds.n_nan_inf == 0 && ds.diff_bits == 0,
                      "PLE decode state mismatch B=%d d=%d slot=%d diff_bits=%zu max_abs=%.3e",
                      B, dilation, s, ds.diff_bits, ds.max_abs);
            }

            CHECK_CUDA(cudaFree(d_r2s));
            CHECK_CUDA(cudaFree(d_gv_raw));
            CHECK_CUDA(cudaFree(d_gv_norm));
            CHECK_CUDA(cudaFree(d_x_batch));
            CHECK_CUDA(cudaFree(d_solo_st));
            CHECK_CUDA(cudaFree(d_solo_raw));
            CHECK_CUDA(cudaFree(d_solo_norm));
            CHECK_CUDA(cudaFree(d_solo_x));

            std::printf("  [PASS] PLE decode d=%d C=%d B=%2d (real=%2d, dummy=%2d): X_diff_bits=%zu state_diff_bits=%zu canary=0B\n",
                        dilation, C, B, n_real, B - n_real, total_x_bit_diffs, total_st_bit_diffs);
        }

        // --- 1B. Varlen Prefill (ragged lengths summing to T=512 + dummy sequence slot=-1) ---
        {
            const int seq_lens[] = {1, 4, 13, 37, 64, 96, 128, 169}; // sum = 512
            const int n_real_seqs = 8;
            const int n_seqs = n_real_seqs + 1; // +1 dummy sequence (-1)
            const int dummy_len = 7;
            std::vector<int32_t> h_seq_slot = {0, 2, 5, 11, 19, 27, 41, 55, -1};
            std::vector<int32_t> h_seq_start(n_seqs + 1, 0);
            for (int q = 0; q < n_real_seqs; ++q) h_seq_start[q + 1] = h_seq_start[q] + seq_lens[q];
            h_seq_start[n_seqs] = h_seq_start[n_real_seqs] + dummy_len;
            const int total_rows = h_seq_start[n_seqs];
            const int canary_slot = 63;

            std::vector<std::vector<__nv_bfloat16>> h_init(kMaxSlots);
            for (int s : h_seq_slot) {
                if (s < 0) continue;
                h_init[s].resize(static_cast<size_t>(C) * 12);
                for (auto& v : h_init[s]) v = __float2bfloat16(rand_sym(rng, 0.5f));
                CHECK_CUDA(cudaMemcpy(slot_ptrs[s], h_init[s].data(), ple_bytes, cudaMemcpyHostToDevice));
            }
            std::vector<uint8_t> canary_before(ple_bytes);
            CHECK_CUDA(cudaMemcpy(canary_before.data(), slot_ptrs[canary_slot], ple_bytes, cudaMemcpyDeviceToHost));

            const size_t tot_elems = static_cast<size_t>(total_rows) * C;
            std::vector<__nv_bfloat16> h_raw(tot_elems), h_norm(tot_elems), h_x0(tot_elems);
            for (size_t i = 0; i < tot_elems; ++i) {
                h_raw[i]  = __float2bfloat16(rand_sym(rng, 0.4f));
                h_norm[i] = __float2bfloat16(rand_sym(rng, 0.5f));
                h_x0[i]   = __float2bfloat16(rand_sym(rng, 0.6f));
            }

            int32_t *d_ss = nullptr, *d_rs = nullptr;
            __nv_bfloat16 *d_raw = nullptr, *d_norm = nullptr, *d_x = nullptr;
            __nv_bfloat16 *d_solo_st = nullptr, *d_solo_x = nullptr;
            CHECK_CUDA(cudaMalloc(&d_ss, static_cast<size_t>(n_seqs) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_rs, static_cast<size_t>(n_seqs + 1) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_raw, tot_elems * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_norm, tot_elems * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_x, tot_elems * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_st, ple_bytes));
            CHECK_CUDA(cudaMalloc(&d_solo_x, tot_elems * sizeof(__nv_bfloat16)));

            CHECK_CUDA(cudaMemcpy(d_ss, h_seq_slot.data(), static_cast<size_t>(n_seqs) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rs, h_seq_start.data(), static_cast<size_t>(n_seqs + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_raw, h_raw.data(), tot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_norm, h_norm.data(), tot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_x, h_x0.data(), tot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_solo_x, h_x0.data(), tot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            qb::launch_qwen4_batch_ple_dilated_conv_varlen(
                d_raw, d_norm, sdesc, d_w, d_x, d_ss, d_rs, n_seqs, C, dilation);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> got_x(tot_elems);
            CHECK_CUDA(cudaMemcpy(got_x.data(), d_x, tot_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            std::vector<uint8_t> canary_after(ple_bytes);
            CHECK_CUDA(cudaMemcpy(canary_after.data(), slot_ptrs[canary_slot], ple_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(canary_before, canary_after) == 0, "PLE varlen mutated canary slot");

            for (int q = 0; q < n_real_seqs; ++q) {
                const int s  = h_seq_slot[q];
                const int t0 = h_seq_start[q];
                const int L  = h_seq_start[q + 1] - t0;
                CHECK_CUDA(cudaMemcpy(d_solo_st, h_init[s].data(), ple_bytes, cudaMemcpyHostToDevice));
                solo::ple_dilated_conv_add_kernel<true><<<(C + 255) / 256, 256>>>(
                    d_raw + static_cast<size_t>(t0) * C,
                    d_norm + static_cast<size_t>(t0) * C,
                    d_solo_st, d_w,
                    d_solo_x + static_cast<size_t>(t0) * C,
                    L, C, dilation);
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> ref_x(static_cast<size_t>(L) * C);
                std::vector<__nv_bfloat16> ref_st(static_cast<size_t>(C) * 12), got_st(static_cast<size_t>(C) * 12);
                CHECK_CUDA(cudaMemcpy(ref_x.data(), d_solo_x + static_cast<size_t>(t0) * C, ref_x.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_st.data(), d_solo_st, ple_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_st.data(), slot_ptrs[s], ple_bytes, cudaMemcpyDeviceToHost));

                const DiffMetrics dx = compare_bf16(got_x.data() + static_cast<size_t>(t0) * C, ref_x.data(), ref_x.size());
                const DiffMetrics ds = compare_bf16(got_st.data(), ref_st.data(), ref_st.size());
                CHECK(dx.diff_bits == 0 && ds.diff_bits == 0,
                      "PLE varlen mismatch d=%d q=%d L=%d X_bits=%zu st_bits=%zu",
                      dilation, q, L, dx.diff_bits, ds.diff_bits);
            }

            CHECK_CUDA(cudaFree(d_ss));
            CHECK_CUDA(cudaFree(d_rs));
            CHECK_CUDA(cudaFree(d_raw));
            CHECK_CUDA(cudaFree(d_norm));
            CHECK_CUDA(cudaFree(d_x));
            CHECK_CUDA(cudaFree(d_solo_st));
            CHECK_CUDA(cudaFree(d_solo_x));
            std::printf("  [PASS] PLE varlen d=%d C=%d n_seqs=%d (T=512 ragged + dummy): 0-ULP X & state, canary=0B\n",
                        dilation, C, n_seqs);
        }

        for (int s = 0; s < kMaxSlots; ++s) slab.release_slot(s);
        CHECK(slab.trim_unused_tail(), "slab.trim_unused_tail failed");
        CHECK_CUDA(cudaFree(d_w));
        CHECK_CUDA(cudaFree(d_slot0_alias));
    }
}

// ============================================================================
// SUITE 2 — Batched GDN Conv1d + SiLU + L2-Norm & Recurrence Parity
// ============================================================================
static void run_suite2_gdn_parity() {
    std::printf("\n=== [SUITE 2] Batched GDN Conv1d + SiLU + L2-Norm & Recurrence Parity ===\n");
    constexpr int kMaxSlots  = 64;
    constexpr int kHk        = 4;
    constexpr int kHv        = 8;
    constexpr int kD         = 128;
    constexpr int kCk        = kHk * kD;              // 512
    constexpr int kCv        = kHv * kD;              // 1024
    constexpr int kCqkv      = 2 * kCk + kCv;         // 2048
    constexpr int kTot       = kCqkv + kCv;           // 3072
    constexpr int kGdnLayers = 3;
    constexpr int kTestLayer = 1; // non-zero layer index to verify stride math

    const size_t gdn_s_layer_bytes    = static_cast<size_t>(kHv) * kD * kD * sizeof(float);       // 512 KiB
    const size_t gdn_conv_layer_bytes = static_cast<size_t>(kCqkv) * 3ULL * sizeof(__nv_bfloat16); // 12 KiB
    const size_t off_gdn_S            = 0;
    const size_t off_gdn_conv         = static_cast<size_t>(kGdnLayers) * gdn_s_layer_bytes;
    const size_t slot_bytes           = optc::paged_kv_align_up(off_gdn_conv + static_cast<size_t>(kGdnLayers) * gdn_conv_layer_bytes);

    uint8_t* d_slot0_alias = nullptr;
    CHECK_CUDA(cudaMalloc(&d_slot0_alias, slot_bytes));

    optc::LazySlotStateSlab slab;
    optc::SlotStateSlabConfig scfg{};
    scfg.max_slots        = kMaxSlots;
    scfg.slot_bytes       = slot_bytes;
    scfg.solo_slot0_alias = d_slot0_alias;
    CHECK(slab.init(scfg), "LazySlotStateSlab::init failed: %s", slab.last_error().c_str());

    std::vector<void*> slot_ptrs(kMaxSlots, nullptr);
    for (int s = 0; s < kMaxSlots; ++s) {
        CHECK(slab.acquire_slot(s, slot_ptrs[s], false), "acquire_slot(%d) failed", s);
    }
    CHECK(slot_ptrs[0] == d_slot0_alias, "GDN Slot[0] alias mismatch");
    CHECK(slab.sync_slot_ptrs_to_device(), "sync_slot_ptrs_to_device failed");

    qb::Qwen4BatchStateSlabDesc sdesc{};
    sdesc.d_slot_ptrs          = slab.d_slot_ptrs();
    sdesc.off_gdn_S            = off_gdn_S;
    sdesc.gdn_s_layer_bytes    = gdn_s_layer_bytes;
    sdesc.off_gdn_conv         = off_gdn_conv;
    sdesc.gdn_conv_layer_bytes = gdn_conv_layer_bytes;
    sdesc.n_gdn_layers         = kGdnLayers;
    sdesc.max_slots            = kMaxSlots;

    uint32_t rng = 0x20260402u;
    std::vector<__nv_bfloat16> h_conv_w(static_cast<size_t>(kCqkv) * 4);
    for (auto& v : h_conv_w) v = __float2bfloat16(rand_sym(rng, 0.30f));
    std::vector<float> h_gamma(kD);
    for (int d = 0; d < kD; ++d) h_gamma[d] = 0.85f + 0.30f * std::sin(static_cast<float>(d) * 0.13f);

    __nv_bfloat16* d_conv_w = nullptr;
    float* d_gamma = nullptr;
    CHECK_CUDA(cudaMalloc(&d_conv_w, h_conv_w.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gamma, kD * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_conv_w, h_conv_w.data(), h_conv_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gamma, h_gamma.data(), kD * sizeof(float), cudaMemcpyHostToDevice));

    // --- 2A. Batched Decode across B in {1, 2, 8, 16, 32, 64} ---
    struct ModeCfg { bool use_sig; bool do_wht; const char* tag; };
    const ModeCfg modes[] = {
        {true,  false, "sigmoid+BF16"},
        {true,  true,  "sigmoid+WHT64-FP16"},
        {false, false, "silu+BF16"},
    };
    const int buckets[] = {1, 2, 8, 16, 32, 64};

    for (const auto& mc : modes) {
        for (int B : buckets) {
            if (!mc.use_sig && B != 8) continue; // SiLU checked on B=8; both sigmoid modes checked on all buckets
            const int n_steps = 3;
            const int n_real = (B == 1) ? 1 : ((B == 2) ? 1 : (B - (B / 4)));
            std::vector<int32_t> h_r2s(static_cast<size_t>(B), -1);
            std::vector<bool> used(kMaxSlots, false);
            for (int r = 0; r < n_real; ++r) {
                const int s = (r == 0) ? 0 : ((r * 3 + 2) % (kMaxSlots - 2)) + 1;
                if (!used[s]) { h_r2s[r] = s; used[s] = true; }
            }
            int canary_slot = -1;
            for (int s = kMaxSlots - 1; s >= 1; --s) {
                if (!used[s]) { canary_slot = s; break; }
            }
            CHECK(canary_slot >= 0, "No canary slot");

            // Initialize active + canary slabs deterministically
            std::vector<std::vector<float>> h_init_S(kMaxSlots);
            std::vector<std::vector<__nv_bfloat16>> h_init_conv(kMaxSlots);
            auto init_slot = [&](int s) {
                h_init_S[s].resize(static_cast<size_t>(kHv) * kD * kD);
                h_init_conv[s].resize(static_cast<size_t>(kCqkv) * 3);
                for (auto& v : h_init_S[s]) v = rand_sym(rng, 0.04f);
                for (auto& v : h_init_conv[s]) v = __float2bfloat16(rand_sym(rng, 0.25f));
                uint8_t* base = static_cast<uint8_t*>(slot_ptrs[s]);
                CHECK_CUDA(cudaMemset(base, 0x5A, slot_bytes)); // canary pattern in non-tested layers!
                CHECK_CUDA(cudaMemcpy(base + off_gdn_S + kTestLayer * gdn_s_layer_bytes,
                                      h_init_S[s].data(), gdn_s_layer_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(base + off_gdn_conv + kTestLayer * gdn_conv_layer_bytes,
                                      h_init_conv[s].data(), gdn_conv_layer_bytes, cudaMemcpyHostToDevice));
            };
            for (int r = 0; r < B; ++r) if (h_r2s[r] >= 0) init_slot(h_r2s[r]);
            init_slot(canary_slot);

            std::vector<uint8_t> canary_before(slot_bytes);
            CHECK_CUDA(cudaMemcpy(canary_before.data(), slot_ptrs[canary_slot], slot_bytes, cudaMemcpyDeviceToHost));
            // Also snapshot non-tested layer 0 of Slot[0]
            std::vector<uint8_t> slot0_layer0_before(gdn_s_layer_bytes);
            CHECK_CUDA(cudaMemcpy(slot0_layer0_before.data(), slot_ptrs[0], gdn_s_layer_bytes, cudaMemcpyDeviceToHost));

            int32_t* d_r2s = nullptr;
            __nv_bfloat16 *d_qkvz = nullptr, *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_Z = nullptr, *d_Y = nullptr;
            float *d_decay = nullptr, *d_beta = nullptr;
            CHECK_CUDA(cudaMalloc(&d_r2s, static_cast<size_t>(B) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_qkvz, static_cast<size_t>(B) * kTot * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Q, static_cast<size_t>(B) * kCk * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_K, static_cast<size_t>(B) * kCk * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_V, static_cast<size_t>(B) * kCv * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Z, static_cast<size_t>(B) * kCv * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Y, static_cast<size_t>(B) * kCv * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_decay, static_cast<size_t>(B) * kHv * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_beta, static_cast<size_t>(B) * kHv * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_r2s, h_r2s.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice));

            std::vector<std::vector<__nv_bfloat16>> h_qkvz(n_steps);
            std::vector<std::vector<float>> h_decay(n_steps), h_beta(n_steps);
            std::vector<std::vector<uint16_t>> h_Y_got(n_steps);

            for (int st = 0; st < n_steps; ++st) {
                h_qkvz[st].resize(static_cast<size_t>(B) * kTot);
                h_decay[st].resize(static_cast<size_t>(B) * kHv);
                h_beta[st].resize(static_cast<size_t>(B) * kHv);
                h_Y_got[st].resize(static_cast<size_t>(B) * kCv);
                for (auto& v : h_qkvz[st]) v = __float2bfloat16(rand_sym(rng, 0.25f));
                for (auto& v : h_decay[st]) v = -0.05f - 0.35f * rand_uniform(rng);
                for (auto& v : h_beta[st])  v =  0.05f + 0.30f * rand_uniform(rng);

                CHECK_CUDA(cudaMemcpy(d_qkvz, h_qkvz[st].data(), h_qkvz[st].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_decay, h_decay[st].data(), h_decay[st].size() * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_beta, h_beta[st].data(), h_beta[st].size() * sizeof(float), cudaMemcpyHostToDevice));
                // Poison Y before launch to confirm dummy rows get explicitly zeroed
                CHECK_CUDA(cudaMemset(d_Y, 0x3C, static_cast<size_t>(B) * kCv * sizeof(uint16_t)));

                qb::launch_qwen4_batch_gdn_conv_silu_l2norm_decode(
                    d_qkvz, sdesc, kTestLayer, d_conv_w, d_Q, d_K, d_V, d_Z, d_r2s, B, kHk, kHv, kEps);
                qb::launch_qwen4_batch_gdn_decode_step(
                    sdesc, kTestLayer, d_Q, d_K, d_V, d_Z, d_decay, d_beta, d_gamma, d_Y,
                    d_r2s, B, kHk, kHv, mc.use_sig, mc.do_wht, kEps);
                CHECK_CUDA(cudaMemcpy(h_Y_got[st].data(), d_Y, h_Y_got[st].size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            // Verify canary slot & Slot[0] layer 0 untouched
            std::vector<uint8_t> canary_after(slot_bytes);
            CHECK_CUDA(cudaMemcpy(canary_after.data(), slot_ptrs[canary_slot], slot_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(canary_before, canary_after) == 0,
                  "GDN decode (%s B=%d) mutated canary slot %d", mc.tag, B, canary_slot);

            std::vector<uint8_t> slot0_layer0_after(gdn_s_layer_bytes);
            CHECK_CUDA(cudaMemcpy(slot0_layer0_after.data(), slot_ptrs[0], gdn_s_layer_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(slot0_layer0_before, slot0_layer0_after) == 0,
                  "GDN decode (%s B=%d) mutated Slot[0] layer 0", mc.tag, B);

            // Verify dummy rows produced all-zero Y
            for (int r = 0; r < B; ++r) {
                if (h_r2s[r] >= 0) continue;
                for (int c = 0; c < kCv; ++c) {
                    CHECK(h_Y_got[n_steps - 1][static_cast<size_t>(r) * kCv + c] == 0u,
                          "GDN decode dummy row %d was not zeroed (val=0x%04x)",
                          r, h_Y_got[n_steps - 1][static_cast<size_t>(r) * kCv + c]);
                }
            }

            // Cross-check up to 4 active rows (always including Slot[0]!) against solo kernels
            float* d_solo_S = nullptr;
            __nv_bfloat16 *d_solo_cs = nullptr, *d_solo_qkvz = nullptr;
            __nv_bfloat16 *d_solo_Q = nullptr, *d_solo_K = nullptr, *d_solo_V = nullptr, *d_solo_Z = nullptr, *d_solo_Y = nullptr;
            float *d_solo_dec = nullptr, *d_solo_bet = nullptr;
            CHECK_CUDA(cudaMalloc(&d_solo_S, gdn_s_layer_bytes));
            CHECK_CUDA(cudaMalloc(&d_solo_cs, gdn_conv_layer_bytes));
            CHECK_CUDA(cudaMalloc(&d_solo_qkvz, static_cast<size_t>(n_steps) * kTot * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_Q, static_cast<size_t>(n_steps) * kCk * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_K, static_cast<size_t>(n_steps) * kCk * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_V, static_cast<size_t>(n_steps) * kCv * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_Z, static_cast<size_t>(n_steps) * kCv * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_Y, static_cast<size_t>(n_steps) * kCv * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_dec, static_cast<size_t>(n_steps) * kHv * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_solo_bet, static_cast<size_t>(n_steps) * kHv * sizeof(float)));

            float worst_y = 0.0f, worst_s = 0.0f;
            int checked_rows = 0;
            for (int r = 0; r < B; ++r) {
                const int s = h_r2s[r];
                if (s < 0) continue;
                if (checked_rows >= 4 && r != B - 1) continue;
                ++checked_rows;

                std::vector<__nv_bfloat16> sq(static_cast<size_t>(n_steps) * kTot);
                std::vector<float> sd(static_cast<size_t>(n_steps) * kHv), sb(static_cast<size_t>(n_steps) * kHv);
                for (int st = 0; st < n_steps; ++st) {
                    std::memcpy(sq.data() + static_cast<size_t>(st) * kTot, h_qkvz[st].data() + static_cast<size_t>(r) * kTot, kTot * sizeof(__nv_bfloat16));
                    std::memcpy(sd.data() + static_cast<size_t>(st) * kHv, h_decay[st].data() + static_cast<size_t>(r) * kHv, kHv * sizeof(float));
                    std::memcpy(sb.data() + static_cast<size_t>(st) * kHv, h_beta[st].data() + static_cast<size_t>(r) * kHv, kHv * sizeof(float));
                }
                CHECK_CUDA(cudaMemcpy(d_solo_S, h_init_S[s].data(), gdn_s_layer_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_cs, h_init_conv[s].data(), gdn_conv_layer_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_qkvz, sq.data(), sq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_dec, sd.data(), sd.size() * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_solo_bet, sb.data(), sb.size() * sizeof(float), cudaMemcpyHostToDevice));

                solo::gdn_split_conv1d_silu_l2norm_decode_q2_kernel<true><<<2 * kHk + 2 * kHv, 128>>>(
                    d_solo_qkvz, d_solo_cs, d_conv_w, d_solo_Q, d_solo_K, d_solo_V, d_solo_Z,
                    n_steps, kHk, kHv, nullptr, kEps);
                if (mc.use_sig && !mc.do_wht) {
                    solo::fused_gdn_step_norm_kernel<128, false, true, true><<<kHv, 256>>>(
                        d_solo_S, d_solo_Q, d_solo_K, d_solo_V, d_solo_Z, d_solo_dec, d_solo_bet, d_gamma,
                        d_solo_Y, n_steps, kHk, kHv, kEps);
                } else if (mc.use_sig && mc.do_wht) {
                    solo::fused_gdn_step_norm_kernel<128, true, true, true><<<kHv, 256>>>(
                        d_solo_S, d_solo_Q, d_solo_K, d_solo_V, d_solo_Z, d_solo_dec, d_solo_bet, d_gamma,
                        d_solo_Y, n_steps, kHk, kHv, kEps);
                } else {
                    solo::fused_gdn_step_norm_kernel<128, false, false, true><<<kHv, 256>>>(
                        d_solo_S, d_solo_Q, d_solo_K, d_solo_V, d_solo_Z, d_solo_dec, d_solo_bet, d_gamma,
                        d_solo_Y, n_steps, kHk, kHv, kEps);
                }
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<uint16_t> ref_Y(static_cast<size_t>(n_steps) * kCv);
                std::vector<float> ref_S(static_cast<size_t>(kHv) * kD * kD), got_S(static_cast<size_t>(kHv) * kD * kD);
                CHECK_CUDA(cudaMemcpy(ref_Y.data(), d_solo_Y, ref_Y.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_S.data(), d_solo_S, gdn_s_layer_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_S.data(),
                                      static_cast<const uint8_t*>(slot_ptrs[s]) + off_gdn_S + kTestLayer * gdn_s_layer_bytes,
                                      gdn_s_layer_bytes, cudaMemcpyDeviceToHost));

                for (int st = 0; st < n_steps; ++st) {
                    const uint16_t* got_ptr = h_Y_got[st].data() + static_cast<size_t>(r) * kCv;
                    const uint16_t* ref_ptr = ref_Y.data() + static_cast<size_t>(st) * kCv;
                    DiffMetrics dy = mc.do_wht
                        ? compare_fp16(reinterpret_cast<const __half*>(got_ptr), reinterpret_cast<const __half*>(ref_ptr), kCv)
                        : compare_bf16(reinterpret_cast<const __nv_bfloat16*>(got_ptr), reinterpret_cast<const __nv_bfloat16*>(ref_ptr), kCv);
                    worst_y = std::max(worst_y, dy.max_abs);
                    CHECK(dy.n_nan_inf == 0 && dy.max_abs < 1e-4f,
                          "GDN decode Y mismatch (%s B=%d r=%d st=%d): max_abs=%.3e cos=%.7f",
                          mc.tag, B, r, st, dy.max_abs, dy.cos_sim);
                }
                const DiffMetrics ds = compare_f32(got_S.data(), ref_S.data(), ref_S.size());
                worst_s = std::max(worst_s, ds.max_abs);
                CHECK(ds.n_nan_inf == 0 && ds.max_abs < 1e-4f,
                      "GDN decode S mismatch (%s B=%d slot=%d): max_abs=%.3e",
                      mc.tag, B, s, ds.max_abs);
            }

            CHECK_CUDA(cudaFree(d_r2s));
            CHECK_CUDA(cudaFree(d_qkvz));
            CHECK_CUDA(cudaFree(d_Q));
            CHECK_CUDA(cudaFree(d_K));
            CHECK_CUDA(cudaFree(d_V));
            CHECK_CUDA(cudaFree(d_Z));
            CHECK_CUDA(cudaFree(d_Y));
            CHECK_CUDA(cudaFree(d_decay));
            CHECK_CUDA(cudaFree(d_beta));
            CHECK_CUDA(cudaFree(d_solo_S));
            CHECK_CUDA(cudaFree(d_solo_cs));
            CHECK_CUDA(cudaFree(d_solo_qkvz));
            CHECK_CUDA(cudaFree(d_solo_Q));
            CHECK_CUDA(cudaFree(d_solo_K));
            CHECK_CUDA(cudaFree(d_solo_V));
            CHECK_CUDA(cudaFree(d_solo_Z));
            CHECK_CUDA(cudaFree(d_solo_Y));
            CHECK_CUDA(cudaFree(d_solo_dec));
            CHECK_CUDA(cudaFree(d_solo_bet));

            std::printf("  [PASS] GDN decode (%-18s B=%2d): max_abs_Y=%.3e max_abs_S=%.3e dummy_zero=OK canary=0B\n",
                        mc.tag, B, worst_y, worst_s);
        }
    }

    // --- 2B. Batched Varlen Prefill (ragged lengths 1..184 summing to 512 across 8 slots + dummy seq) ---
    for (bool do_wht : {false, true}) {
        const int seq_lens[] = {1, 5, 17, 33, 64, 80, 128, 184}; // sum = 512
        const int n_real = 8;
        const int n_seqs = n_real + 1;
        const int dummy_len = 9;
        std::vector<int32_t> h_ss = {0, 3, 7, 14, 22, 35, 48, 59, -1};
        std::vector<int32_t> h_rs(n_seqs + 1, 0);
        for (int q = 0; q < n_real; ++q) h_rs[q + 1] = h_rs[q] + seq_lens[q];
        h_rs[n_seqs] = h_rs[n_real] + dummy_len;
        const int total_rows = h_rs[n_seqs];
        const int canary_slot = 62;

        std::vector<std::vector<float>> h_init_S(kMaxSlots);
        std::vector<std::vector<__nv_bfloat16>> h_init_cs(kMaxSlots);
        auto init_slot = [&](int s) {
            h_init_S[s].resize(static_cast<size_t>(kHv) * kD * kD);
            h_init_cs[s].resize(static_cast<size_t>(kCqkv) * 3);
            for (auto& v : h_init_S[s]) v = rand_sym(rng, 0.04f);
            for (auto& v : h_init_cs[s]) v = __float2bfloat16(rand_sym(rng, 0.25f));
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

        std::vector<__nv_bfloat16> h_qkvz(static_cast<size_t>(total_rows) * kTot);
        std::vector<float> h_dec(static_cast<size_t>(total_rows) * kHv), h_bet(static_cast<size_t>(total_rows) * kHv);
        for (auto& v : h_qkvz) v = __float2bfloat16(rand_sym(rng, 0.22f));
        for (auto& v : h_dec)  v = -0.08f - 0.30f * rand_uniform(rng);
        for (auto& v : h_bet)  v =  0.05f + 0.25f * rand_uniform(rng);

        int32_t *d_ss = nullptr, *d_rs = nullptr;
        __nv_bfloat16 *d_qkvz = nullptr, *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_Z = nullptr, *d_Y = nullptr;
        float *d_dec = nullptr, *d_bet = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ss, static_cast<size_t>(n_seqs) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_rs, static_cast<size_t>(n_seqs + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_qkvz, h_qkvz.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Q, static_cast<size_t>(total_rows) * kCk * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_K, static_cast<size_t>(total_rows) * kCk * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_V, static_cast<size_t>(total_rows) * kCv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Z, static_cast<size_t>(total_rows) * kCv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y, static_cast<size_t>(total_rows) * kCv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_dec, h_dec.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bet, h_bet.size() * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(d_ss, h_ss.data(), static_cast<size_t>(n_seqs) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rs, h_rs.data(), static_cast<size_t>(n_seqs + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dec, h_dec.data(), h_dec.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bet, h_bet.data(), h_bet.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_Y, 0x3C, static_cast<size_t>(total_rows) * kCv * sizeof(uint16_t)));

        qb::launch_qwen4_batch_gdn_conv_silu_l2norm_varlen(
            d_qkvz, sdesc, kTestLayer, d_conv_w, d_Q, d_K, d_V, d_Z, d_ss, d_rs, n_seqs, kHk, kHv, kEps);
        qb::launch_qwen4_batch_gdn_varlen_prefill(
            sdesc, kTestLayer, d_Q, d_K, d_V, d_Z, d_dec, d_bet, d_gamma, d_Y,
            d_ss, d_rs, n_seqs, kHk, kHv, true, do_wht, kEps);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> got_Y(static_cast<size_t>(total_rows) * kCv);
        CHECK_CUDA(cudaMemcpy(got_Y.data(), d_Y, got_Y.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        // Canary untouched & dummy sequence zeroed
        std::vector<uint8_t> canary_after(slot_bytes);
        CHECK_CUDA(cudaMemcpy(canary_after.data(), slot_ptrs[canary_slot], slot_bytes, cudaMemcpyDeviceToHost));
        CHECK(count_byte_diffs(canary_before, canary_after) == 0, "GDN varlen mutated canary slot");
        for (int r = h_rs[n_real]; r < h_rs[n_seqs]; ++r) {
            for (int c = 0; c < kCv; ++c) {
                CHECK(got_Y[static_cast<size_t>(r) * kCv + c] == 0u,
                      "GDN varlen dummy seq row %d not zeroed", r);
            }
        }

        // Cross-check every real sequence against solo
        float* d_solo_S = nullptr;
        __nv_bfloat16 *d_solo_cs = nullptr, *d_sQ = nullptr, *d_sK = nullptr, *d_sV = nullptr, *d_sZ = nullptr, *d_sY = nullptr;
        CHECK_CUDA(cudaMalloc(&d_solo_S, gdn_s_layer_bytes));
        CHECK_CUDA(cudaMalloc(&d_solo_cs, gdn_conv_layer_bytes));
        CHECK_CUDA(cudaMalloc(&d_sQ, 256ULL * kCk * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_sK, 256ULL * kCk * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_sV, 256ULL * kCv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_sZ, 256ULL * kCv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_sY, 256ULL * kCv * sizeof(__nv_bfloat16)));

        float worst_y = 0.0f, worst_s = 0.0f;
        for (int q = 0; q < n_real; ++q) {
            const int s  = h_ss[q];
            const int t0 = h_rs[q];
            const int L  = h_rs[q + 1] - t0;
            CHECK_CUDA(cudaMemcpy(d_solo_S, h_init_S[s].data(), gdn_s_layer_bytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_solo_cs, h_init_cs[s].data(), gdn_conv_layer_bytes, cudaMemcpyHostToDevice));

            solo::gdn_split_conv1d_silu_l2norm_decode_q2_kernel<true><<<2 * kHk + 2 * kHv, 128>>>(
                d_qkvz + static_cast<size_t>(t0) * kTot, d_solo_cs, d_conv_w,
                d_sQ, d_sK, d_sV, d_sZ, L, kHk, kHv, nullptr, kEps);
            if (!do_wht) {
                solo::fused_gdn_step_norm_kernel<128, false, true, true><<<kHv, 256>>>(
                    d_solo_S, d_sQ, d_sK, d_sV, d_sZ,
                    d_dec + static_cast<size_t>(t0) * kHv,
                    d_bet + static_cast<size_t>(t0) * kHv,
                    d_gamma, d_sY, L, kHk, kHv, kEps);
            } else {
                solo::fused_gdn_step_norm_kernel<128, true, true, true><<<kHv, 256>>>(
                    d_solo_S, d_sQ, d_sK, d_sV, d_sZ,
                    d_dec + static_cast<size_t>(t0) * kHv,
                    d_bet + static_cast<size_t>(t0) * kHv,
                    d_gamma, d_sY, L, kHk, kHv, kEps);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint16_t> ref_Y(static_cast<size_t>(L) * kCv);
            std::vector<float> ref_S(static_cast<size_t>(kHv) * kD * kD), got_S(static_cast<size_t>(kHv) * kD * kD);
            CHECK_CUDA(cudaMemcpy(ref_Y.data(), d_sY, ref_Y.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ref_S.data(), d_solo_S, gdn_s_layer_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_S.data(),
                                  static_cast<const uint8_t*>(slot_ptrs[s]) + off_gdn_S + kTestLayer * gdn_s_layer_bytes,
                                  gdn_s_layer_bytes, cudaMemcpyDeviceToHost));

            const uint16_t* got_ptr = got_Y.data() + static_cast<size_t>(t0) * kCv;
            DiffMetrics dy = do_wht
                ? compare_fp16(reinterpret_cast<const __half*>(got_ptr), reinterpret_cast<const __half*>(ref_Y.data()), ref_Y.size())
                : compare_bf16(reinterpret_cast<const __nv_bfloat16*>(got_ptr), reinterpret_cast<const __nv_bfloat16*>(ref_Y.data()), ref_Y.size());
            DiffMetrics ds = compare_f32(got_S.data(), ref_S.data(), ref_S.size());
            worst_y = std::max(worst_y, dy.max_abs);
            worst_s = std::max(worst_s, ds.max_abs);
            CHECK(dy.n_nan_inf == 0 && dy.max_abs < 1e-4f,
                  "GDN varlen Y mismatch do_wht=%d q=%d L=%d max_abs=%.3e", int(do_wht), q, L, dy.max_abs);
            CHECK(ds.n_nan_inf == 0 && ds.max_abs < 1e-4f,
                  "GDN varlen S mismatch do_wht=%d q=%d L=%d max_abs=%.3e", int(do_wht), q, L, ds.max_abs);
        }

        CHECK_CUDA(cudaFree(d_ss));
        CHECK_CUDA(cudaFree(d_rs));
        CHECK_CUDA(cudaFree(d_qkvz));
        CHECK_CUDA(cudaFree(d_Q));
        CHECK_CUDA(cudaFree(d_K));
        CHECK_CUDA(cudaFree(d_V));
        CHECK_CUDA(cudaFree(d_Z));
        CHECK_CUDA(cudaFree(d_Y));
        CHECK_CUDA(cudaFree(d_dec));
        CHECK_CUDA(cudaFree(d_bet));
        CHECK_CUDA(cudaFree(d_solo_S));
        CHECK_CUDA(cudaFree(d_solo_cs));
        CHECK_CUDA(cudaFree(d_sQ));
        CHECK_CUDA(cudaFree(d_sK));
        CHECK_CUDA(cudaFree(d_sV));
        CHECK_CUDA(cudaFree(d_sZ));
        CHECK_CUDA(cudaFree(d_sY));

        std::printf("  [PASS] GDN varlen (do_wht64=%d, 8 ragged seqs T=512 + dummy): max_abs_Y=%.3e max_abs_S=%.3e canary=0B\n",
                    int(do_wht), worst_y, worst_s);
    }

    for (int s = 0; s < kMaxSlots; ++s) slab.release_slot(s);
    CHECK(slab.trim_unused_tail(), "GDN slab.trim_unused_tail failed");
    CHECK_CUDA(cudaFree(d_conv_w));
    CHECK_CUDA(cudaFree(d_gamma));
    CHECK_CUDA(cudaFree(d_slot0_alias));
}

// ============================================================================
// SUITE 3 — Batched QSA Paged Scatter, Indexer, Top-512, Attention (Dense + Sparse)
//           & `gather_emit_hc4` across BF16 / K8V8 / K4V4
// ============================================================================
static void run_suite3_qsa_paged_parity() {
    std::printf("\n=== [SUITE 3] Batched QSA Paged Scatter + Indexer + Top-512 + Attention (BF16/K8V8/K4V4) ===\n");
    constexpr int kNumQsaLayers = 2;
    constexpr int kTestQi       = 1; // test non-zero layer stride
    constexpr int kMaxSlots     = 8;
    constexpr int kMaxPagesSlot = 8; // up to 4096 tokens/slot
    constexpr int kTotalPages   = 32;
    constexpr int kSparseLen    = 3072; // 6 pages = 768 4-tok blocks > 512 budget!
    constexpr int kDenseLen     = 1029; // crosses 2 pages + partial 5-tok block, <= 2048 dense bypass!
    constexpr int kChunk        = 512;
    constexpr int kScoresStride = 1024; // >= (3072 >> 2) + 1 = 769

    const float scale = 1.0f / std::sqrt(static_cast<float>(kQsaD));
    uint32_t rng = 0x3030303u;

    std::vector<float> h_qgam(kQsaD), h_kgam(kQsaD), h_idx_qn(kIdxD), h_idx_kn(kIdxD);
    for (int d = 0; d < kQsaD; ++d) {
        h_qgam[d] = 0.85f + 0.30f * std::sin(static_cast<float>(d) * 0.11f);
        h_kgam[d] = 0.90f + 0.25f * std::cos(static_cast<float>(d) * 0.17f);
    }
    for (int d = 0; d < kIdxD; ++d) {
        h_idx_qn[d] = 0.90f + 0.25f * std::sin(static_cast<float>(d) * 0.19f);
        h_idx_kn[d] = 0.95f + 0.20f * std::cos(static_cast<float>(d) * 0.23f);
    }

    float *d_qgam = nullptr, *d_kgam = nullptr, *d_idx_qn = nullptr, *d_idx_kn = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qgam, kQsaD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kgam, kQsaD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_idx_qn, kIdxD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_idx_kn, kIdxD * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_qgam, h_qgam.data(), kQsaD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kgam, h_kgam.data(), kQsaD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_idx_qn, h_idx_qn.data(), kIdxD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_idx_kn, h_idx_kn.data(), kIdxD * sizeof(float), cudaMemcpyHostToDevice));

    // Shared batch/solo input staging buffers (up to 512 rows per prefill chunk)
    const int C_q  = kQsaHq * kQsaD;
    const int C_kv = kQsaHkv * kQsaD;
    const int C_ix = (kIdxH + 1) * kIdxD;
    __nv_bfloat16 *d_QG = nullptr, *d_KV = nullptr, *d_IdxQK = nullptr, *d_Q_out = nullptr, *d_Y_dec = nullptr, *d_Y_var = nullptr;
    int32_t *d_slot_tags = nullptr, *d_pos_tags = nullptr;
    int32_t *d_r2s = nullptr, *d_rpos = nullptr, *d_ss = nullptr, *d_rs = nullptr;
    int32_t *d_Qi8 = nullptr, *d_sblks = nullptr;
    float   *d_Qsc = nullptr;
    __half  *d_scores = nullptr;

    CHECK_CUDA(cudaMalloc(&d_QG, static_cast<size_t>(kChunk) * 2 * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_KV, static_cast<size_t>(kChunk) * 2 * C_kv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_IdxQK, static_cast<size_t>(kChunk) * C_ix * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Q_out, static_cast<size_t>(kChunk) * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y_dec, 8ULL * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y_var, 8ULL * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_slot_tags, kChunk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos_tags, kChunk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_r2s, kChunk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_rpos, kChunk * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ss, 16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_rs, 17 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_Qi8, static_cast<size_t>(kChunk) * kIdxH * (kIdxD / 4) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_Qsc, static_cast<size_t>(kChunk) * kIdxH * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scores, 8ULL * kScoresStride * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_sblks, 8ULL * kIdxBlocks * sizeof(int32_t)));

    const size_t split_bytes = qb::qwen4_batch_qsa_split_scratch_bytes(8, kQsaHq, 8);
    void* d_split_scratch = nullptr;
    CHECK_CUDA(cudaMalloc(&d_split_scratch, split_bytes));

    const qb::Qwen4BatchKvMode kv_modes[] = {qb::QWEN4_KV_BF16, qb::QWEN4_KV_K8V8, qb::QWEN4_KV_K4V4};
    for (qb::Qwen4BatchKvMode mode : kv_modes) {
        // Real 4-sub-tensor VmmPagedBlockPool
        optc::VmmPagedBlockPool pool;
        optc::PagedKvPoolConfig pcfg{};
        pcfg.max_slots          = kMaxSlots;
        pcfg.max_pages_per_slot = kMaxPagesSlot;
        pcfg.total_pages        = kTotalPages;
        pcfg.page_tokens        = kPageTokens;
        pcfg.num_layers         = kNumQsaLayers;
        pcfg.num_sub_tensors    = 4;
        pcfg.sub_tensor_bytes   = qsa_page_sub_bytes(mode, kQsaHkv, true);
        CHECK(pool.init(pcfg), "VmmPagedBlockPool::init(%s) failed: %s", kv_mode_name(mode), pool.last_error().c_str());

        // Real LazySlotStateSlab for idx_k_raw (2 layers x 4 x 128 x 4 B = 4 KiB/slot)
        const size_t idx_k_raw_layer_bytes = 4ULL * kIdxD * sizeof(float);
        const size_t slab_slot_bytes = optc::paged_kv_align_up(static_cast<size_t>(kNumQsaLayers) * idx_k_raw_layer_bytes);
        optc::LazySlotStateSlab slab;
        optc::SlotStateSlabConfig scfg{};
        scfg.max_slots  = kMaxSlots;
        scfg.slot_bytes = slab_slot_bytes;
        CHECK(slab.init(scfg), "QSA idx_k_raw slab init failed: %s", slab.last_error().c_str());
        for (int s = 0; s < kMaxSlots; ++s) {
            void* p = nullptr;
            CHECK(slab.acquire_slot(s, p, true), "acquire_slot(%d) failed", s);
        }
        CHECK(slab.sync_slot_ptrs_to_device(), "sync_slot_ptrs_to_device failed");

        qb::Qwen4BatchStateSlabDesc sdesc{};
        sdesc.d_slot_ptrs           = slab.d_slot_ptrs();
        sdesc.off_idx_k_raw         = 0;
        sdesc.idx_k_raw_layer_bytes = idx_k_raw_layer_bytes;
        sdesc.n_qsa_layers          = kNumQsaLayers;
        sdesc.max_slots             = kMaxSlots;

        // Allocate shuffled non-identity physical pages across 3 active slots + 1 canary slot!
        //   slot 0: sparse (3072 history + 1 decode = 3073 -> 7 pages needed!)
        //   slot 1: dense  (1029 history + 1 decode = 1030 -> 3 pages needed!)
        //   slot 2: sparse (3072 history + 1 decode = 3073 -> 7 pages needed!)
        //   slot 5: canary (2 pages, never touched!)
        // Interleave with temporary slot 7 to force non-identity shuffled page IDs!
        std::vector<int32_t> tmp_pages;
        CHECK(pool.alloc_pages_for_slot(7, 3, tmp_pages), "alloc tmp pages failed");
        std::vector<int32_t> p0, p1, p2, p5;
        for (int round = 0; round < 7; ++round) {
            if (round < 2) CHECK(pool.alloc_pages_for_slot(5, 1, p5), "alloc slot 5 failed");
            CHECK(pool.alloc_pages_for_slot(2, 1, p2), "alloc slot 2 failed");
            if (round == 1) pool.release_slot_pages(7, 0, false); // recycle low pages mid-stream!
            if (round < 3) CHECK(pool.alloc_pages_for_slot(1, 1, p1), "alloc slot 1 failed");
            CHECK(pool.alloc_pages_for_slot(0, 1, p0), "alloc slot 0 failed");
        }
        CHECK(pool.sync_all_block_tables_to_device(), "sync_all_block_tables_to_device failed");
        // Verify non-identity page mapping on slot 0 and slot 2
        bool non_identity = false;
        for (size_t i = 0; i < p0.size(); ++i) if (p0[i] != static_cast<int32_t>(i)) non_identity = true;
        CHECK(non_identity, "Expected shuffled non-identity block table on slot 0");

        const qb::Qwen4BatchQsaKvDesc kv_desc = to_qsa_kv_desc(pool.device_view());

        // Snapshot canary slot 5 physical pages
        const size_t page_bytes = pool.stats().page_stride_bytes;
        std::vector<uint8_t> canary_p0_before(page_bytes);
        CHECK_CUDA(cudaMemcpy(canary_p0_before.data(),
                              kv_desc.pool_base + static_cast<size_t>(p5[0]) * page_bytes,
                              page_bytes, cudaMemcpyDeviceToHost));

        // Populate history for slots 0 (3072), 1 (1029), 2 (3072) using batched varlen scatter + idx_k_pack!
        const int active_slots[3] = {0, 1, 2};
        const int hist_lens[3]    = {kSparseLen, kDenseLen, kSparseLen};
        const uint32_t data_seed  = 0x77112233u ^ static_cast<uint32_t>(mode) * 131u;

        // Also populate independent solo contiguous reference pages for slot 0 (sparse) and slot 1 (dense)
        constexpr int kSoloMaxPages = 7;
        __nv_bfloat16 *d_solo_Kbf[2]{nullptr, nullptr}, *d_solo_Vbf[2]{nullptr, nullptr};
        uint8_t *d_solo_kvq[2]{nullptr, nullptr};
        float   *d_solo_sc[2]{nullptr, nullptr};
        int32_t *d_solo_pt = nullptr;
        int32_t *d_solo_idx_Ki8[2]{nullptr, nullptr};
        float   *d_solo_idx_Ksc[2]{nullptr, nullptr}, *d_solo_idx_Kraw[2]{nullptr, nullptr};

        std::vector<int32_t> h_solo_pt(kSoloMaxPages);
        for (int p = 0; p < kSoloMaxPages; ++p) h_solo_pt[p] = (p * 3 + 2) % kSoloMaxPages; // permuted solo table too!
        CHECK_CUDA(cudaMalloc(&d_solo_pt, kSoloMaxPages * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_solo_pt, h_solo_pt.data(), kSoloMaxPages * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int si = 0; si < 2; ++si) {
            if (mode == qb::QWEN4_KV_BF16) {
                CHECK_CUDA(cudaMalloc(&d_solo_Kbf[si], static_cast<size_t>(kSoloMaxPages) * kQsaHkv * 512 * kQsaD * sizeof(__nv_bfloat16)));
                CHECK_CUDA(cudaMalloc(&d_solo_Vbf[si], static_cast<size_t>(kSoloMaxPages) * kQsaHkv * 512 * kQsaD * sizeof(__nv_bfloat16)));
            } else if (mode == qb::QWEN4_KV_K8V8) {
                CHECK_CUDA(cudaMalloc(&d_solo_kvq[si], static_cast<size_t>(kSoloMaxPages) * kQsaHkv * 128 * 2048));
                CHECK_CUDA(cudaMalloc(&d_solo_sc[si], static_cast<size_t>(kSoloMaxPages) * kQsaHkv * 128 * 8 * sizeof(float)));
            } else {
                CHECK_CUDA(cudaMalloc(&d_solo_kvq[si], static_cast<size_t>(kSoloMaxPages) * kQsaHkv * 128 * 1024));
                CHECK_CUDA(cudaMalloc(&d_solo_sc[si], static_cast<size_t>(kSoloMaxPages) * kQsaHkv * 128 * 8 * sizeof(float)));
            }
            CHECK_CUDA(cudaMalloc(&d_solo_idx_Ki8[si], static_cast<size_t>(kScoresStride) * (kIdxD / 4) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_solo_idx_Ksc[si], static_cast<size_t>(kScoresStride) * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_solo_idx_Kraw[si], 4096ULL * kIdxD * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_solo_idx_Ki8[si], 0, static_cast<size_t>(kScoresStride) * (kIdxD / 4) * sizeof(int32_t)));
            CHECK_CUDA(cudaMemset(d_solo_idx_Ksc[si], 0, static_cast<size_t>(kScoresStride) * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_solo_idx_Kraw[si], 0, 4096ULL * kIdxD * sizeof(float)));
        }

        // Prefill history in <= 512-tok chunks into BOTH batched pool and solo ref
        for (int si = 0; si < 3; ++si) {
            const int slot = active_slots[si];
            const int len  = hist_lens[si];
            for (int p0_tok = 0; p0_tok < len; p0_tok += kChunk) {
                const int n = std::min(kChunk, len - p0_tok);
                std::vector<int32_t> h_st(static_cast<size_t>(n), slot);
                std::vector<int32_t> h_pt(static_cast<size_t>(n));
                for (int i = 0; i < n; ++i) h_pt[i] = p0_tok + i;
                int32_t h_ss1[1] = {slot};
                int32_t h_rs1[2] = {0, n};

                CHECK_CUDA(cudaMemcpy(d_slot_tags, h_st.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_pos_tags, h_pt.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_r2s, h_st.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_rpos, h_pt.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_ss, h_ss1, sizeof(h_ss1), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_rs, h_rs1, sizeof(h_rs1), cudaMemcpyHostToDevice));

                fill_qsa_inputs_kernel<<<n, 256>>>(d_QG, d_KV, d_IdxQK, d_slot_tags, d_pos_tags, n, kQsaHq, kQsaHkv, data_seed);

                // Batched scatter + indexer K pack
                qb::launch_qwen4_batch_qsa_norm_rope_scatter(
                    d_QG, d_KV, d_Q_out, d_qgam, d_kgam, kv_desc, kTestQi,
                    d_r2s, d_rpos, n, kQsaHq, kQsaHkv, mode, kRopeTheta, kEps);
                qb::launch_qwen4_batch_qsa_idx_k_pack_varlen(
                    d_IdxQK, d_idx_kn, sdesc, kv_desc, kTestQi,
                    d_ss, d_rs, d_rpos, 1, kIdxH, kIdxD, kRopeTheta, kEps);

                // Solo ref for slots 0 & 1
                if (si < 2) {
                    if (mode == qb::QWEN4_KV_BF16) {
                        solo::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<dim3(n, kQsaHq + kQsaHkv), 256>>>(
                            d_QG, d_KV, d_Q_out, d_qgam, d_kgam,
                            d_solo_Kbf[si], d_solo_Vbf[si], nullptr, nullptr,
                            d_solo_pt, d_rpos, n, kQsaHq, kQsaHkv, kRopeTheta, kEps);
                    } else if (mode == qb::QWEN4_KV_K8V8) {
                        solo::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<dim3(n, kQsaHq + kQsaHkv), 256>>>(
                            d_QG, d_KV, d_Q_out, d_qgam, d_kgam,
                            nullptr, nullptr, d_solo_kvq[si], d_solo_sc[si],
                            d_solo_pt, d_rpos, n, kQsaHq, kQsaHkv, kRopeTheta, kEps);
                    } else {
                        solo::launch_qsa_fused_norm_rope_scatter_k4v4<256, 64>(
                            d_QG, d_KV, d_Q_out, d_qgam, d_kgam,
                            nullptr, nullptr, d_solo_kvq[si], d_solo_sc[si],
                            d_solo_pt, d_rpos, n, kQsaHq, kQsaHkv, kRopeTheta, kEps);
                    }
                    solo::qsa_indexer_norm_rope_compress_kernel<128, 64><<<dim3(n, kIdxH + 1), 128>>>(
                        d_IdxQK, d_idx_qn, d_rpos, d_Qi8, d_Qsc, d_solo_idx_Kraw[si],
                        n, kIdxH, kRopeTheta, kEps, 4095);
                    const int blk_cnt = ((p0_tok + n - 1) >> 2) - (p0_tok >> 2) + 1;
                    solo::qsa_indexer_pack_blocks_kernel<128, 64><<<blk_cnt, 128>>>(
                        d_solo_idx_Kraw[si], d_idx_kn, d_rpos,
                        d_solo_idx_Ki8[si], d_solo_idx_Ksc[si], n, kRopeTheta, kEps, 4095);
                }
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Now run a mixed batched decode step (B=4):
        //   row 0: slot 0 at pos=3072 (SPARSE! causal_len=3073 > 2048)
        //   row 1: slot 1 at pos=1029 (DENSE!  causal_len=1030 <= 2048 -> bypass!)
        //   row 2: slot 2 at pos=3072 (SPARSE!)
        //   row 3: slot -1 (DUMMY padded row!)
        const int B = 4;
        const int32_t h_dec_r2s[4]  = {0, 1, 2, -1};
        const int32_t h_dec_rpos[4] = {kSparseLen, kDenseLen, kSparseLen, 0};
        const int32_t h_dec_tags[4] = {0, 1, 2, 99};

        CHECK_CUDA(cudaMemcpy(d_slot_tags, h_dec_tags, B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos_tags, h_dec_rpos, B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_r2s, h_dec_r2s, B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rpos, h_dec_rpos, B * sizeof(int32_t), cudaMemcpyHostToDevice));

        fill_qsa_inputs_kernel<<<B, 256>>>(d_QG, d_KV, d_IdxQK, d_slot_tags, d_pos_tags, B, kQsaHq, kQsaHkv, data_seed);

        // Batched scatter + indexer Q/K + paged score + topk
        qb::launch_qwen4_batch_qsa_norm_rope_scatter(
            d_QG, d_KV, d_Q_out, d_qgam, d_kgam, kv_desc, kTestQi,
            d_r2s, d_rpos, B, kQsaHq, kQsaHkv, mode, kRopeTheta, kEps);
        qb::launch_qwen4_batch_qsa_idx_q_norm_rope(
            d_IdxQK, d_idx_qn, d_r2s, d_rpos, d_Qi8, d_Qsc, B, kIdxH, kIdxD, kRopeTheta, kEps);
        qb::launch_qwen4_batch_qsa_idx_k_pack_decode(
            d_IdxQK, d_idx_kn, sdesc, kv_desc, kTestQi, d_r2s, d_rpos, B, kIdxH, kIdxD, kRopeTheta, kEps);

        // Sentinel-fill d_scores and d_sblks to verify dense bypass & dummy row leave them cleanly handled
        CHECK_CUDA(cudaMemset(d_scores, 0, static_cast<size_t>(B) * kScoresStride * sizeof(__half)));
        CHECK_CUDA(cudaMemset(d_sblks, 0xFF, static_cast<size_t>(B) * kIdxBlocks * sizeof(int32_t)));

        qb::launch_qwen4_batch_qsa_idx_score_paged(
            d_Qi8, d_Qsc, kv_desc, kTestQi, d_r2s, d_rpos, d_scores,
            B, kScoresStride, kIdxBudget, kIdxH, kIdxD);
        qb::launch_qwen4_batch_qsa_idx_topk(
            d_scores, d_r2s, d_rpos, d_sblks, B, kScoresStride, kIdxBlocks, kIdxBudget);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Solo reference scatter + indexer score + topk for row 0 (sparse) and row 1 (dense)
        __nv_bfloat16* d_solo_Q[2]{nullptr, nullptr};
        int32_t* d_solo_Qi8[2]{nullptr, nullptr};
        float*   d_solo_Qsc[2]{nullptr, nullptr};
        __half*  d_solo_scores = nullptr;
        int32_t* d_solo_sblks  = nullptr;
        CHECK_CUDA(cudaMalloc(&d_solo_scores, kScoresStride * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_solo_sblks, kIdxBlocks * sizeof(int32_t)));

        for (int si = 0; si < 2; ++si) {
            CHECK_CUDA(cudaMalloc(&d_solo_Q[si], C_q * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_solo_Qi8[si], kIdxH * (kIdxD / 4) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_solo_Qsc[si], kIdxH * sizeof(float)));
            const __nv_bfloat16* qg_r = d_QG + static_cast<size_t>(si) * 2 * C_q;
            const __nv_bfloat16* kv_r = d_KV + static_cast<size_t>(si) * 2 * C_kv;
            const __nv_bfloat16* ix_r = d_IdxQK + static_cast<size_t>(si) * C_ix;

            if (mode == qb::QWEN4_KV_BF16) {
                solo::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<dim3(1, kQsaHq + kQsaHkv), 256>>>(
                    qg_r, kv_r, d_solo_Q[si], d_qgam, d_kgam,
                    d_solo_Kbf[si], d_solo_Vbf[si], nullptr, nullptr,
                    d_solo_pt, d_rpos + si, 1, kQsaHq, kQsaHkv, kRopeTheta, kEps);
            } else if (mode == qb::QWEN4_KV_K8V8) {
                solo::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<dim3(1, kQsaHq + kQsaHkv), 256>>>(
                    qg_r, kv_r, d_solo_Q[si], d_qgam, d_kgam,
                    nullptr, nullptr, d_solo_kvq[si], d_solo_sc[si],
                    d_solo_pt, d_rpos + si, 1, kQsaHq, kQsaHkv, kRopeTheta, kEps);
            } else {
                solo::launch_qsa_fused_norm_rope_scatter_k4v4<256, 64>(
                    qg_r, kv_r, d_solo_Q[si], d_qgam, d_kgam,
                    nullptr, nullptr, d_solo_kvq[si], d_solo_sc[si],
                    d_solo_pt, d_rpos + si, 1, kQsaHq, kQsaHkv, kRopeTheta, kEps);
            }
            solo::qsa_indexer_norm_rope_compress_kernel<128, 64><<<dim3(1, kIdxH + 1), 128>>>(
                ix_r, d_idx_qn, d_rpos + si, d_solo_Qi8[si], d_solo_Qsc[si], d_solo_idx_Kraw[si],
                1, kIdxH, kRopeTheta, kEps, 4095);
            solo::qsa_indexer_pack_blocks_kernel<128, 64><<<1, 128>>>(
                d_solo_idx_Kraw[si], d_idx_kn, d_rpos + si,
                d_solo_idx_Ki8[si], d_solo_idx_Ksc[si], 1, kRopeTheta, kEps, 4095);
        }

        // Verify Top-512 exact block set agreement on sparse row 0!
        const int nb_sparse = (kSparseLen >> 2) + 1; // 769
        solo::qsa_rows_int8_dec_t1_x2_kernel<true><<<(nb_sparse + 63) / 64, 256>>>(
            d_solo_Qi8[0], d_solo_Qsc[0], d_solo_idx_Ki8[0], d_solo_idx_Ksc[0],
            d_solo_scores, nb_sparse, d_rpos);
        solo::qsa_topk_z2_single_reg_kernel<<<1, 256>>>(
            d_solo_scores, d_rpos, d_solo_sblks, 1, nb_sparse, kIdxBlocks);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__half> got_sc0(nb_sparse), ref_sc0(nb_sparse);
        CHECK_CUDA(cudaMemcpy(got_sc0.data(), d_scores, nb_sparse * sizeof(__half), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref_sc0.data(), d_solo_scores, nb_sparse * sizeof(__half), cudaMemcpyDeviceToHost));
        const DiffMetrics dsc = compare_fp16(got_sc0.data(), ref_sc0.data(), nb_sparse);
        CHECK(dsc.n_nan_inf == 0 && dsc.max_abs <= 1e-2f,
              "QSA(%s) paged indexer score mismatch: max_abs=%.3e diff_bits=%zu",
              kv_mode_name(mode), dsc.max_abs, dsc.diff_bits);

        std::vector<int32_t> got_blks(kIdxBlocks), ref_blks(kIdxBlocks);
        CHECK_CUDA(cudaMemcpy(got_blks.data(), d_sblks, kIdxBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref_blks.data(), d_solo_sblks, kIdxBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::sort(got_blks.begin(), got_blks.end());
        std::sort(ref_blks.begin(), ref_blks.end());
        int exact_top512 = 0;
        for (int i = 0; i < kIdxBlocks; ++i) if (got_blks[i] == ref_blks[i]) ++exact_top512;
        CHECK(exact_top512 == kIdxBlocks,
              "QSA(%s) Top-512 block set mismatch: %d/%d exact", kv_mode_name(mode), exact_top512, kIdxBlocks);

        // Verify attention parity for BOTH fuse_h64_rot=false and fuse_h64_rot=true,
        // and BOTH launch_qwen4_batch_qsa_decode (Split-KV) AND launch_qwen4_batch_qsa_varlen_prefill!
        float* d_ref_Y_f32 = nullptr;
        __nv_bfloat16* d_solo_Y_k8 = nullptr;
        float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ref_Y_f32, C_q * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_solo_Y_k8, C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_pm, static_cast<size_t>(kQsaHq) * 64 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pl, static_cast<size_t>(kQsaHq) * 64 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_po, static_cast<size_t>(kQsaHq) * 64 * kQsaD * sizeof(float)));

        for (bool fuse_h64 : {false, true}) {
            CHECK_CUDA(cudaMemset(d_Y_dec, 0x3C, static_cast<size_t>(B) * C_q * sizeof(uint16_t)));
            CHECK_CUDA(cudaMemset(d_Y_var, 0x3C, static_cast<size_t>(B) * C_q * sizeof(uint16_t)));

            qb::launch_qwen4_batch_qsa_decode(
                d_Q_out, d_QG + C_q, 2 * C_q, kv_desc, kTestQi,
                d_r2s, d_rpos, d_sblks, kIdxBlocks,
                d_split_scratch, split_bytes, 8,
                d_Y_dec, B, kQsaHq, kQsaHkv, mode, fuse_h64);
            qb::launch_qwen4_batch_qsa_varlen_prefill(
                d_Q_out, d_QG + C_q, 2 * C_q, kv_desc, kTestQi,
                d_r2s, d_rpos, d_sblks, kIdxBlocks,
                d_split_scratch, split_bytes, 4,
                d_Y_var, B, kQsaHq, kQsaHkv, mode, fuse_h64);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint16_t> got_dec(static_cast<size_t>(B) * C_q), got_var(static_cast<size_t>(B) * C_q);
            CHECK_CUDA(cudaMemcpy(got_dec.data(), d_Y_dec, got_dec.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_var.data(), d_Y_var, got_var.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            // Dummy row 3 must be zeroed
            for (int c = 0; c < C_q; ++c) {
                CHECK(got_dec[static_cast<size_t>(3) * C_q + c] == 0u, "QSA decode dummy row not zeroed");
                CHECK(got_var[static_cast<size_t>(3) * C_q + c] == 0u, "QSA varlen dummy row not zeroed");
            }

            // Compare row 0 (SPARSE 3073) and row 1 (DENSE 1030) against solo/exact ref AND decode vs varlen!
            for (int si = 0; si < 2; ++si) {
                const bool is_sparse = (si == 0);
                const uint16_t* row_dec = got_dec.data() + static_cast<size_t>(si) * C_q;
                const uint16_t* row_var = got_var.data() + static_cast<size_t>(si) * C_q;

                const DiffMetrics dv_dec_var = fuse_h64
                    ? compare_fp16(reinterpret_cast<const __half*>(row_dec), reinterpret_cast<const __half*>(row_var), C_q)
                    : compare_bf16(reinterpret_cast<const __nv_bfloat16*>(row_dec), reinterpret_cast<const __nv_bfloat16*>(row_var), C_q);
                CHECK(dv_dec_var.n_nan_inf == 0 && dv_dec_var.max_abs < 5e-4f,
                      "QSA(%s h64=%d %s) decode vs varlen mismatch: max_abs=%.3e",
                      kv_mode_name(mode), int(fuse_h64), is_sparse ? "sparse" : "dense", dv_dec_var.max_abs);

                const __nv_bfloat16* gate_r = d_QG + static_cast<size_t>(si) * 2 * C_q + C_q;
                DiffMetrics dref{};
                if (mode == qb::QWEN4_KV_BF16) {
                    if (!fuse_h64) {
                        exact_fp32_bf16_attn_ref_kernel<false><<<dim3(1, kQsaHq), 32>>>(
                            d_solo_Q[si], d_solo_Kbf[si], d_solo_Vbf[si], d_solo_pt, d_rpos + si,
                            is_sparse ? d_solo_sblks : nullptr, kIdxBlocks,
                            gate_r, 2 * C_q, d_ref_Y_f32, 1, kQsaHq, kQsaHkv, scale);
                    } else {
                        exact_fp32_bf16_attn_ref_kernel<true><<<dim3(1, kQsaHq), 32>>>(
                            d_solo_Q[si], d_solo_Kbf[si], d_solo_Vbf[si], d_solo_pt, d_rpos + si,
                            is_sparse ? d_solo_sblks : nullptr, kIdxBlocks,
                            gate_r, 2 * C_q, d_ref_Y_f32, 1, kQsaHq, kQsaHkv, scale);
                    }
                    CHECK_CUDA(cudaDeviceSynchronize());
                    std::vector<float> ref_f32(C_q);
                    CHECK_CUDA(cudaMemcpy(ref_f32.data(), d_ref_Y_f32, C_q * sizeof(float), cudaMemcpyDeviceToHost));
                    dref = fuse_h64
                        ? compare_fp16_vs_f32(reinterpret_cast<const __half*>(row_dec), ref_f32.data(), C_q)
                        : compare_bf16_vs_f32(reinterpret_cast<const __nv_bfloat16*>(row_dec), ref_f32.data(), C_q);
                    CHECK(dref.n_nan_inf == 0 && dref.max_abs < 2e-4f,
                          "QSA(BF16 h64=%d %s) vs FP32 ref FAIL: max_abs=%.3e cos=%.7f",
                          int(fuse_h64), is_sparse ? "sparse" : "dense", dref.max_abs, dref.cos_sim);
                } else if (mode == qb::QWEN4_KV_K8V8) {
                    const int gqa = kQsaHq / kQsaHkv;
                    if (!fuse_h64) {
                        solo::qsa_flash_k8v8_r2_fused_kernel<256, false, false><<<dim3(8, kQsaHkv, 1), gqa * 32>>>(
                            d_solo_Q[si], reinterpret_cast<const uint32_t*>(d_solo_kvq[si]), d_solo_sc[si],
                            d_solo_pt, d_rpos + si, is_sparse ? d_solo_sblks : nullptr, kIdxBlocks,
                            gate_r, d_pm, d_pl, d_po, d_solo_Y_k8,
                            1, kQsaHq, kQsaHkv, scale, 2 * C_q, nullptr, 8, 64, 32);
                    } else {
                        solo::qsa_flash_k8v8_r2_fused_kernel<256, true, false><<<dim3(8, kQsaHkv, 1), gqa * 32>>>(
                            d_solo_Q[si], reinterpret_cast<const uint32_t*>(d_solo_kvq[si]), d_solo_sc[si],
                            d_solo_pt, d_rpos + si, is_sparse ? d_solo_sblks : nullptr, kIdxBlocks,
                            gate_r, d_pm, d_pl, d_po, d_solo_Y_k8,
                            1, kQsaHq, kQsaHkv, scale, 2 * C_q, nullptr, 8, 64, 32);
                    }
                    CHECK_CUDA(cudaDeviceSynchronize());
                    std::vector<uint16_t> ref_k8(C_q);
                    CHECK_CUDA(cudaMemcpy(ref_k8.data(), d_solo_Y_k8, C_q * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    dref = fuse_h64
                        ? compare_fp16(reinterpret_cast<const __half*>(row_dec), reinterpret_cast<const __half*>(ref_k8.data()), C_q)
                        : compare_bf16(reinterpret_cast<const __nv_bfloat16*>(row_dec), reinterpret_cast<const __nv_bfloat16*>(ref_k8.data()), C_q);
                    CHECK(dref.n_nan_inf == 0 && dref.max_abs < 1e-3f,
                          "QSA(K8V8 h64=%d %s) vs solo K8V8 FAIL: max_abs=%.3e cos=%.7f",
                          int(fuse_h64), is_sparse ? "sparse" : "dense", dref.max_abs, dref.cos_sim);
                } else {
                    if (!fuse_h64) {
                        exact_fp32_k4v4_attn_ref_kernel<false><<<dim3(1, kQsaHq), 32>>>(
                            d_solo_Q[si], reinterpret_cast<const uint32_t*>(d_solo_kvq[si]), d_solo_sc[si],
                            d_solo_pt, d_rpos + si, is_sparse ? d_solo_sblks : nullptr, kIdxBlocks,
                            gate_r, 2 * C_q, d_ref_Y_f32, 1, kQsaHq, kQsaHkv, scale);
                    } else {
                        exact_fp32_k4v4_attn_ref_kernel<true><<<dim3(1, kQsaHq), 32>>>(
                            d_solo_Q[si], reinterpret_cast<const uint32_t*>(d_solo_kvq[si]), d_solo_sc[si],
                            d_solo_pt, d_rpos + si, is_sparse ? d_solo_sblks : nullptr, kIdxBlocks,
                            gate_r, 2 * C_q, d_ref_Y_f32, 1, kQsaHq, kQsaHkv, scale);
                    }
                    CHECK_CUDA(cudaDeviceSynchronize());
                    std::vector<float> ref_f32(C_q);
                    CHECK_CUDA(cudaMemcpy(ref_f32.data(), d_ref_Y_f32, C_q * sizeof(float), cudaMemcpyDeviceToHost));
                    dref = fuse_h64
                        ? compare_fp16_vs_f32(reinterpret_cast<const __half*>(row_dec), ref_f32.data(), C_q)
                        : compare_bf16_vs_f32(reinterpret_cast<const __nv_bfloat16*>(row_dec), ref_f32.data(), C_q);
                    CHECK(dref.n_nan_inf == 0 && dref.max_abs < 1e-3f,
                          "QSA(K4V4 h64=%d %s) vs K4V4 FP32 ref FAIL: max_abs=%.3e cos=%.7f",
                          int(fuse_h64), is_sparse ? "sparse" : "dense", dref.max_abs, dref.cos_sim);
                }
                std::printf("  [PASS] QSA(%4s h64=%d %-6s) vs ref: max_abs=%.3e cos=%.7f dec_vs_var=%.3e\n",
                            kv_mode_name(mode), int(fuse_h64), is_sparse ? "sparse" : "dense",
                            dref.max_abs, dref.cos_sim, dv_dec_var.max_abs);
            }
        }

        // Verify canary slot 5 physical page untouched
        std::vector<uint8_t> canary_p0_after(page_bytes);
        CHECK_CUDA(cudaMemcpy(canary_p0_after.data(),
                              kv_desc.pool_base + static_cast<size_t>(p5[0]) * page_bytes,
                              page_bytes, cudaMemcpyDeviceToHost));
        CHECK(count_byte_diffs(canary_p0_before, canary_p0_after) == 0,
              "QSA(%s) mutated canary slot 5 page!", kv_mode_name(mode));
        std::printf("  [PASS] QSA(%4s) Top-512 exact=%d/%d idx_score_max_abs=%.3e canary=0B\n",
                    kv_mode_name(mode), exact_top512, kIdxBlocks, dsc.max_abs);

        // Cleanup mode resources & assert 0 leaked pool/slab pages
        CHECK_CUDA(cudaFree(d_ref_Y_f32));
        CHECK_CUDA(cudaFree(d_solo_Y_k8));
        CHECK_CUDA(cudaFree(d_pm));
        CHECK_CUDA(cudaFree(d_pl));
        CHECK_CUDA(cudaFree(d_po));
        CHECK_CUDA(cudaFree(d_solo_scores));
        CHECK_CUDA(cudaFree(d_solo_sblks));
        CHECK_CUDA(cudaFree(d_solo_pt));
        for (int si = 0; si < 2; ++si) {
            if (d_solo_Kbf[si]) CHECK_CUDA(cudaFree(d_solo_Kbf[si]));
            if (d_solo_Vbf[si]) CHECK_CUDA(cudaFree(d_solo_Vbf[si]));
            if (d_solo_kvq[si]) CHECK_CUDA(cudaFree(d_solo_kvq[si]));
            if (d_solo_sc[si])  CHECK_CUDA(cudaFree(d_solo_sc[si]));
            CHECK_CUDA(cudaFree(d_solo_idx_Ki8[si]));
            CHECK_CUDA(cudaFree(d_solo_idx_Ksc[si]));
            CHECK_CUDA(cudaFree(d_solo_idx_Kraw[si]));
            CHECK_CUDA(cudaFree(d_solo_Q[si]));
            CHECK_CUDA(cudaFree(d_solo_Qi8[si]));
            CHECK_CUDA(cudaFree(d_solo_Qsc[si]));
        }
        for (int s = 0; s < kMaxSlots; ++s) {
            pool.release_slot_pages(s, 0, false);
            slab.release_slot(s);
        }
        pool.evict_all_prefix_cache();
        CHECK(pool.trim_unused_vmm_tail(), "QSA pool trim failed");
        CHECK(slab.trim_unused_tail(), "QSA slab trim failed");
        const auto pst = pool.stats();
        CHECK(pst.active_pages == 0 && pst.leased_pages == 0 && pst.cached_evictable_pages == 0,
              "QSA(%s) pool leak: active=%d leased=%d cached=%d",
              kv_mode_name(mode), pst.active_pages, pst.leased_pages, pst.cached_evictable_pages);
    }

    // --- 3B. `launch_qwen4_batch_gather_emit_hc4` exact copy & dummy-row zeroing ---
    {
        const int n_rows = 64, n_emit = 8, H = 256;
        const size_t row_elems = 4ULL * H;
        std::vector<__nv_bfloat16> h_X(static_cast<size_t>(n_rows) * row_elems);
        for (auto& v : h_X) v = __float2bfloat16(rand_sym(rng, 2.0f));
        const int32_t h_emit_row[8]  = {0, 7, 15, 29, 44, 63, 12, 50};
        const int32_t h_emit_slot[8] = {0, 1, -1, 3, 4, -1, 6, 7};

        __nv_bfloat16 *d_X = nullptr, *d_E = nullptr;
        int32_t *d_er = nullptr, *d_es = nullptr;
        CHECK_CUDA(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_E, static_cast<size_t>(n_emit) * row_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_er, n_emit * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_es, n_emit * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_er, h_emit_row, n_emit * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_es, h_emit_slot, n_emit * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_E, 0x5A, static_cast<size_t>(n_emit) * row_elems * sizeof(__nv_bfloat16)));

        qb::launch_qwen4_batch_gather_emit_hc4(d_X, d_er, d_es, d_E, n_emit, H);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got_E(static_cast<size_t>(n_emit) * row_elems);
        CHECK_CUDA(cudaMemcpy(got_E.data(), d_E, got_E.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int e = 0; e < n_emit; ++e) {
            const __nv_bfloat16* row_got = got_E.data() + static_cast<size_t>(e) * row_elems;
            if (h_emit_slot[e] < 0) {
                for (size_t i = 0; i < row_elems; ++i) {
                    CHECK(bf16_bits(row_got[i]) == 0u, "gather_emit_hc4 dummy row %d not zeroed", e);
                }
            } else {
                const __nv_bfloat16* row_ref = h_X.data() + static_cast<size_t>(h_emit_row[e]) * row_elems;
                const DiffMetrics dm = compare_bf16(row_got, row_ref, row_elems);
                CHECK(dm.diff_bits == 0, "gather_emit_hc4 row %d diff_bits=%zu", e, dm.diff_bits);
            }
        }
        CHECK_CUDA(cudaFree(d_X));
        CHECK_CUDA(cudaFree(d_E));
        CHECK_CUDA(cudaFree(d_er));
        CHECK_CUDA(cudaFree(d_es));
        std::printf("  [PASS] gather_emit_hc4 (n_emit=8, 2 dummy -1 rows): 0-ULP copy & exact dummy zero\n");
    }

    // --- 3C. Varlen Indexer Self-Block Causal Fixup & Mid-Block Chunk-Split Invariance (>2048 tok) ---
    {
        constexpr int kHistLen  = 2048; // == idx_budget: pos >= 2048 enters sparse Top-512 scoring!
        constexpr int kTestLen  = 36;   // 9 full 4-token blocks (pos 2048..2083)
        constexpr int kSplitA   = 10;   // ends mid-block at pos=2057 ((pos & 3) == 1)
        constexpr int kSplitB   = kTestLen - kSplitA; // starts mid-block at pos=2058 ((pos & 3) == 2)
        constexpr int kStride3C = 640;  // > (2083 >> 2) + 1 = 521
        const uint32_t seed3c   = 0x3C3C4D4Du;

        optc::VmmPagedBlockPool pool;
        optc::PagedKvPoolConfig pcfg{};
        pcfg.max_slots          = 4;
        pcfg.max_pages_per_slot = 6;
        pcfg.total_pages        = 24;
        pcfg.page_tokens        = kPageTokens;
        pcfg.num_layers         = kNumQsaLayers;
        pcfg.num_sub_tensors    = 4;
        pcfg.sub_tensor_bytes   = qsa_page_sub_bytes(qb::QWEN4_KV_K8V8, kQsaHkv, true);
        CHECK(pool.init(pcfg), "3C pool init failed");

        const size_t idx_k_raw_layer_bytes = 4ULL * kIdxD * sizeof(float);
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

        const qb::Qwen4BatchQsaKvDesc kv_desc = to_qsa_kv_desc(pool.device_view());
        qb::Qwen4BatchStateSlabDesc sdesc{};
        sdesc.d_slot_ptrs           = slab.d_slot_ptrs();
        sdesc.off_idx_k_raw         = 0;
        sdesc.idx_k_raw_layer_bytes = idx_k_raw_layer_bytes;
        sdesc.n_qsa_layers          = kNumQsaLayers;
        sdesc.max_slots             = 4;

        // Populate identical 2048-token prefix into slots 0, 1, 2
        for (int p0 = 0; p0 < kHistLen; p0 += kChunk) {
            const int n = std::min(kChunk, kHistLen - p0);
            std::vector<int32_t> h_tag(static_cast<size_t>(n), 0), h_pt(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) h_pt[i] = p0 + i;
            CHECK_CUDA(cudaMemcpy(d_slot_tags, h_tag.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pos_tags, h_pt.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rpos, h_pt.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_qsa_inputs_kernel<<<n, 256>>>(d_QG, d_KV, d_IdxQK, d_slot_tags, d_pos_tags, n, kQsaHq, kQsaHkv, seed3c);
            for (int s = 0; s < 3; ++s) {
                int32_t h_ss1[1] = {s};
                int32_t h_rs1[2] = {0, n};
                CHECK_CUDA(cudaMemcpy(d_ss, h_ss1, sizeof(h_ss1), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_rs, h_rs1, sizeof(h_rs1), cudaMemcpyHostToDevice));
                qb::launch_qwen4_batch_qsa_idx_k_pack_varlen(
                    d_IdxQK, d_idx_kn, sdesc, kv_desc, kTestQi,
                    d_ss, d_rs, d_rpos, 1, kIdxH, kIdxD, kRopeTheta, kEps, nullptr, /*save_trailing_raw=*/true);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Generate the exact 36-token test slice (pos 2048..2083) once in d_IdxQK_test
        __nv_bfloat16* d_IdxQK_test = nullptr;
        int32_t *d_Qi8_t = nullptr, *d_sblks_t = nullptr;
        float   *d_Qsc_t = nullptr;
        __half  *d_scores_t = nullptr;
        CHECK_CUDA(cudaMalloc(&d_IdxQK_test, static_cast<size_t>(kTestLen) * C_ix * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Qi8_t, static_cast<size_t>(kTestLen) * kIdxH * (kIdxD / 4) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Qsc_t, static_cast<size_t>(kTestLen) * kIdxH * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_scores_t, static_cast<size_t>(kTestLen) * kStride3C * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_sblks_t, static_cast<size_t>(kTestLen) * kIdxBlocks * sizeof(int32_t)));

        {
            std::vector<int32_t> h_tag(kTestLen, 0), h_pt(kTestLen);
            for (int t = 0; t < kTestLen; ++t) h_pt[t] = kHistLen + t;
            CHECK_CUDA(cudaMemcpy(d_slot_tags, h_tag.data(), kTestLen * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pos_tags, h_pt.data(), kTestLen * sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_qsa_inputs_kernel<<<kTestLen, 256>>>(d_QG, d_KV, d_IdxQK_test, d_slot_tags, d_pos_tags, kTestLen, kQsaHq, kQsaHkv, seed3c);
            CHECK_CUDA(cudaDeviceSynchronize());
        }

        // Reference (Slot 0): 36 sequential T=1 decode steps (strictly causal by construction!)
        std::vector<uint16_t> ref_self_sc(kTestLen, 0);
        std::vector<std::vector<int32_t>> ref_top(kTestLen, std::vector<int32_t>(kIdxBlocks));
        for (int t = 0; t < kTestLen; ++t) {
            const int32_t s0 = 0;
            const int32_t p0 = kHistLen + t;
            CHECK_CUDA(cudaMemcpy(d_r2s, &s0, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rpos, &p0, sizeof(int32_t), cudaMemcpyHostToDevice));
            const __nv_bfloat16* row_ix = d_IdxQK_test + static_cast<size_t>(t) * C_ix;
            qb::launch_qwen4_batch_qsa_idx_q_norm_rope(
                row_ix, d_idx_qn, d_r2s, d_rpos, d_Qi8_t, d_Qsc_t, 1, kIdxH, kIdxD, kRopeTheta, kEps);
            qb::launch_qwen4_batch_qsa_idx_k_pack_decode(
                row_ix, d_idx_kn, sdesc, kv_desc, kTestQi, d_r2s, d_rpos, 1, kIdxH, kIdxD, kRopeTheta, kEps);
            qb::launch_qwen4_batch_qsa_idx_score_paged(
                d_Qi8_t, d_Qsc_t, kv_desc, kTestQi, d_r2s, d_rpos, d_scores_t,
                1, kStride3C, kIdxBudget, kIdxH, kIdxD);
            qb::launch_qwen4_batch_qsa_idx_topk(
                d_scores_t, d_r2s, d_rpos, d_sblks_t, 1, kStride3C, kIdxBlocks, kIdxBudget);
            CHECK_CUDA(cudaDeviceSynchronize());
            __half h_sc{};
            CHECK_CUDA(cudaMemcpy(&h_sc, d_scores_t + (p0 >> 2), sizeof(__half), cudaMemcpyDeviceToHost));
            ref_self_sc[t] = fp16_bits(h_sc);
            CHECK_CUDA(cudaMemcpy(ref_top[t].data(), d_sblks_t, kIdxBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost));
            std::sort(ref_top[t].begin(), ref_top[t].end());
        }

        // Helper to run varlen prefill range [off .. off + len - 1] on `slot` and record unfixed vs fixed self-scores + topk
        auto run_varlen_slice = [&](int slot, int off, int len,
                                    std::vector<uint16_t>& out_unfixed,
                                    std::vector<uint16_t>& out_fixed,
                                    std::vector<std::vector<int32_t>>& out_top) {
            std::vector<int32_t> h_r2s_v(static_cast<size_t>(len), slot);
            std::vector<int32_t> h_rpos_v(static_cast<size_t>(len));
            for (int i = 0; i < len; ++i) h_rpos_v[i] = kHistLen + off + i;
            int32_t h_ss1[1] = {slot};
            int32_t h_rs1[2] = {0, len};
            CHECK_CUDA(cudaMemcpy(d_r2s, h_r2s_v.data(), len * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rpos, h_rpos_v.data(), len * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ss, h_ss1, sizeof(h_ss1), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rs, h_rs1, sizeof(h_rs1), cudaMemcpyHostToDevice));
            const __nv_bfloat16* sub_ix = d_IdxQK_test + static_cast<size_t>(off) * C_ix;

            qb::launch_qwen4_batch_qsa_idx_q_norm_rope(
                sub_ix, d_idx_qn, d_r2s, d_rpos, d_Qi8_t, d_Qsc_t, len, kIdxH, kIdxD, kRopeTheta, kEps);
            qb::launch_qwen4_batch_qsa_idx_k_pack_varlen(
                sub_ix, d_idx_kn, sdesc, kv_desc, kTestQi,
                d_ss, d_rs, d_rpos, 1, kIdxH, kIdxD, kRopeTheta, kEps, nullptr, /*save_trailing_raw=*/false);
            qb::launch_qwen4_batch_qsa_idx_score_paged(
                d_Qi8_t, d_Qsc_t, kv_desc, kTestQi, d_r2s, d_rpos, d_scores_t,
                len, kStride3C, kIdxBudget, kIdxH, kIdxD);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__half> h_sc_unfixed(static_cast<size_t>(len) * kStride3C);
            CHECK_CUDA(cudaMemcpy(h_sc_unfixed.data(), d_scores_t, h_sc_unfixed.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            for (int i = 0; i < len; ++i) {
                const int p = kHistLen + off + i;
                out_unfixed[off + i] = fp16_bits(h_sc_unfixed[static_cast<size_t>(i) * kStride3C + (p >> 2)]);
            }

            qb::launch_qwen4_batch_qsa_idx_fix_self_block_score(
                sub_ix, d_idx_kn, sdesc, kTestQi,
                d_r2s, d_rpos, d_Qi8_t, d_Qsc_t, d_scores_t,
                /*row_offset=*/0, len, kStride3C, kIdxBudget, kIdxH, kIdxD, kRopeTheta, kEps);
            qb::launch_qwen4_batch_qsa_idx_topk(
                d_scores_t, d_r2s, d_rpos, d_sblks_t, len, kStride3C, kIdxBlocks, kIdxBudget);
            qb::launch_qwen4_batch_qsa_idx_k_save_tail_varlen(
                sub_ix, sdesc, kTestQi, d_ss, d_rs, d_rpos, 1, kIdxH, kIdxD);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__half> h_sc_fixed(static_cast<size_t>(len) * kStride3C);
            std::vector<int32_t> h_blks(static_cast<size_t>(len) * kIdxBlocks);
            CHECK_CUDA(cudaMemcpy(h_sc_fixed.data(), d_scores_t, h_sc_fixed.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_blks.data(), d_sblks_t, h_blks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int i = 0; i < len; ++i) {
                const int p = kHistLen + off + i;
                out_fixed[off + i] = fp16_bits(h_sc_fixed[static_cast<size_t>(i) * kStride3C + (p >> 2)]);
                out_top[off + i].assign(h_blks.begin() + static_cast<size_t>(i) * kIdxBlocks,
                                        h_blks.begin() + static_cast<size_t>(i + 1) * kIdxBlocks);
                std::sort(out_top[off + i].begin(), out_top[off + i].end());
            }
        };

        // Slot 1: Single varlen prefill step (T=36)
        std::vector<uint16_t> s1_unfixed(kTestLen), s1_fixed(kTestLen);
        std::vector<std::vector<int32_t>> s1_top(kTestLen);
        run_varlen_slice(1, 0, kTestLen, s1_unfixed, s1_fixed, s1_top);

        // Slot 2: Split varlen prefill (T=10 ending at pos&3==1, then T=26 starting at pos&3==2!)
        std::vector<uint16_t> s2_unfixed(kTestLen), s2_fixed(kTestLen);
        std::vector<std::vector<int32_t>> s2_top(kTestLen);
        run_varlen_slice(2, 0, kSplitA, s2_unfixed, s2_fixed, s2_top);
        run_varlen_slice(2, kSplitA, kSplitB, s2_unfixed, s2_fixed, s2_top);

        int unfixed_leaks = 0;
        for (int t = 0; t < kTestLen; ++t) {
            if (((kHistLen + t) & 3) < 3 && s1_unfixed[t] != ref_self_sc[t]) {
                ++unfixed_leaks;
            }
            CHECK(s1_fixed[t] == ref_self_sc[t],
                  "3C single-step varlen self-block score mismatch @ pos=%d: got=0x%04x ref=0x%04x",
                  kHistLen + t, s1_fixed[t], ref_self_sc[t]);
            CHECK(s1_top[t] == ref_top[t],
                  "3C single-step varlen Top-512 mismatch @ pos=%d", kHistLen + t);
            CHECK(s2_fixed[t] == ref_self_sc[t],
                  "3C mid-block-split varlen self-block score mismatch @ pos=%d: got=0x%04x ref=0x%04x",
                  kHistLen + t, s2_fixed[t], ref_self_sc[t]);
            CHECK(s2_top[t] == ref_top[t],
                  "3C mid-block-split varlen Top-512 mismatch @ pos=%d", kHistLen + t);
        }
        CHECK(unfixed_leaks > 0, "3C sanity check failed: expected unfixed varlen self-block scores to leak on rem<3 rows");

        CHECK_CUDA(cudaFree(d_IdxQK_test));
        CHECK_CUDA(cudaFree(d_Qi8_t));
        CHECK_CUDA(cudaFree(d_Qsc_t));
        CHECK_CUDA(cudaFree(d_scores_t));
        CHECK_CUDA(cudaFree(d_sblks_t));
        for (int s = 0; s < 4; ++s) {
            pool.release_slot_pages(s, 0, false);
            slab.release_slot(s);
        }
        pool.evict_all_prefix_cache();
        CHECK(pool.trim_unused_vmm_tail() && slab.trim_unused_tail(), "3C trim failed");
        std::printf("  [PASS] Varlen Indexer Self-Block Causal Fixup (>2048 tok, T=36 single & mid-block split 10+26): "
                    "36/36 0-bit score + 512/512 Top-512 exact (caught %d/27 unfixed leaks)\n",
                    unfixed_leaks);
    }

    CHECK_CUDA(cudaFree(d_qgam));
    CHECK_CUDA(cudaFree(d_kgam));
    CHECK_CUDA(cudaFree(d_idx_qn));
    CHECK_CUDA(cudaFree(d_idx_kn));
    CHECK_CUDA(cudaFree(d_QG));
    CHECK_CUDA(cudaFree(d_KV));
    CHECK_CUDA(cudaFree(d_IdxQK));
    CHECK_CUDA(cudaFree(d_Q_out));
    CHECK_CUDA(cudaFree(d_Y_dec));
    CHECK_CUDA(cudaFree(d_Y_var));
    CHECK_CUDA(cudaFree(d_slot_tags));
    CHECK_CUDA(cudaFree(d_pos_tags));
    CHECK_CUDA(cudaFree(d_r2s));
    CHECK_CUDA(cudaFree(d_rpos));
    CHECK_CUDA(cudaFree(d_ss));
    CHECK_CUDA(cudaFree(d_rs));
    CHECK_CUDA(cudaFree(d_Qi8));
    CHECK_CUDA(cudaFree(d_Qsc));
    CHECK_CUDA(cudaFree(d_scores));
    CHECK_CUDA(cudaFree(d_sblks));
    CHECK_CUDA(cudaFree(d_split_scratch));
}

// ============================================================================
// SUITE 4 — Solo -> Paged QSA KV + Indexer + Partial `idx_k_raw` Migration Parity
// ============================================================================
static void run_suite4_solo_migration() {
    std::printf("\n=== [SUITE 4] Solo -> Paged QSA KV Migration (BF16/K8V8/K4V4 + Rolling FP16 Tail + idx_k_raw) ===\n");
    constexpr int kNumLayers    = 2;
    constexpr int kMaxSlots     = 4;
    constexpr int kMaxPagesSlot = 6;
    constexpr int kTotalPages   = 16;
    constexpr int kCommittedPos = 1026; // 2 full pages + 2 tokens on page 2 -> (committed_pos & 3) == 2 partial idx_k_raw!
    constexpr int kNPgs         = (kCommittedPos + kPageTokens - 1) / kPageTokens; // 3
    constexpr int kRawRingCap   = 2048;
    constexpr int kRawRingMask  = kRawRingCap - 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kQsaD));

    struct MigCase { qb::Qwen4BatchKvMode mode; int tail_pages; const char* tag; };
    const MigCase cases[] = {
        {qb::QWEN4_KV_BF16, 0, "BF16"},
        {qb::QWEN4_KV_K8V8, 0, "K8V8"},
        {qb::QWEN4_KV_K4V4, 0, "K4V4(no-tail)"},
        {qb::QWEN4_KV_K4V4, 2, "K4V4(fp16-tail=2)"},
    };

    const int C_q  = kQsaHq * kQsaD;
    const int C_kv = kQsaHkv * kQsaD;
    const int C_ix = (kIdxH + 1) * kIdxD;

    std::vector<float> h_qgam(kQsaD, 1.0f), h_kgam(kQsaD, 1.0f), h_iqn(kIdxD, 1.0f), h_ikn(kIdxD, 1.0f);
    for (int d = 0; d < kQsaD; ++d) {
        h_qgam[d] = 0.9f + 0.2f * std::sin(static_cast<float>(d) * 0.13f);
        h_kgam[d] = 0.9f + 0.2f * std::cos(static_cast<float>(d) * 0.17f);
    }
    for (int d = 0; d < kIdxD; ++d) {
        h_iqn[d] = 0.95f + 0.15f * std::sin(static_cast<float>(d) * 0.19f);
        h_ikn[d] = 0.95f + 0.15f * std::cos(static_cast<float>(d) * 0.23f);
    }

    float *d_qgam = nullptr, *d_kgam = nullptr, *d_iqn = nullptr, *d_ikn = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qgam, kQsaD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kgam, kQsaD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_iqn, kIdxD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ikn, kIdxD * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_qgam, h_qgam.data(), kQsaD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kgam, h_kgam.data(), kQsaD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_iqn, h_iqn.data(), kIdxD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ikn, h_ikn.data(), kIdxD * sizeof(float), cudaMemcpyHostToDevice));

    for (const auto& mc : cases) {
        optc::VmmPagedBlockPool pool;
        optc::PagedKvPoolConfig pcfg{};
        pcfg.max_slots          = kMaxSlots;
        pcfg.max_pages_per_slot = kMaxPagesSlot;
        pcfg.total_pages        = kTotalPages;
        pcfg.page_tokens        = kPageTokens;
        pcfg.num_layers         = kNumLayers;
        pcfg.num_sub_tensors    = 4;
        pcfg.sub_tensor_bytes   = qsa_page_sub_bytes(mc.mode, kQsaHkv, true);
        CHECK(pool.init(pcfg), "Migration pool init(%s) failed", mc.tag);

        const size_t idx_k_raw_layer_bytes = 4ULL * kIdxD * sizeof(float);
        const size_t slab_slot_bytes = optc::paged_kv_align_up(static_cast<size_t>(kNumLayers) * idx_k_raw_layer_bytes);
        optc::LazySlotStateSlab slab;
        optc::SlotStateSlabConfig scfg{};
        scfg.max_slots  = kMaxSlots;
        scfg.slot_bytes = slab_slot_bytes;
        CHECK(slab.init(scfg), "Migration slab init(%s) failed", mc.tag);
        for (int s = 0; s < kMaxSlots; ++s) {
            void* p = nullptr;
            CHECK(slab.acquire_slot(s, p, true), "acquire_slot(%d) failed", s);
        }
        CHECK(slab.sync_slot_ptrs_to_device(), "sync_slot_ptrs_to_device failed");

        // Allocate canary Slot 1 pages FIRST so Slot 0 gets non-zero shuffled pages
        std::vector<int32_t> p_canary, p_slot0;
        CHECK(pool.alloc_pages_for_slot(1, 2, p_canary), "alloc canary slot 1 failed");
        CHECK(pool.alloc_pages_for_slot(0, kNPgs, p_slot0), "alloc slot 0 failed");
        CHECK(pool.sync_all_block_tables_to_device(), "sync block tables failed");

        const qb::Qwen4BatchQsaKvDesc kv_desc = to_qsa_kv_desc(pool.device_view());
        qb::Qwen4BatchStateSlabDesc sdesc{};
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

        // Allocate per-layer solo buffers
        const auto sb = qsa_page_sub_bytes(mc.mode, kQsaHkv, true);
        std::array<uint8_t*, kNumLayers> solo_a{}, solo_b{};
        std::array<int32_t*, kNumLayers> solo_i8{};
        std::array<float*, kNumLayers>   solo_isc{}, solo_iraw{};
        std::array<__half*, kNumLayers>  solo_ktail{}, solo_vtail{};
        std::array<int32_t*, kNumLayers> solo_tpids{};
        std::array<__nv_bfloat16*, kNumLayers> solo_bf_k_ref{}, solo_bf_v_ref{};

        int32_t* d_solo_id_pt = nullptr;
        std::vector<int32_t> h_id_pt = {0, 1, 2, 3, 4, 5};
        CHECK_CUDA(cudaMalloc(&d_solo_id_pt, 6 * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_solo_id_pt, h_id_pt.data(), 6 * sizeof(int32_t), cudaMemcpyHostToDevice));

        __nv_bfloat16 *d_QG = nullptr, *d_KV = nullptr, *d_IX = nullptr, *d_Qtmp = nullptr;
        int32_t *d_stags = nullptr, *d_ptags = nullptr, *d_Qi8tmp = nullptr;
        float   *d_Qsctmp = nullptr;
        CHECK_CUDA(cudaMalloc(&d_QG, 512ULL * 2 * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_KV, 512ULL * 2 * C_kv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_IX, 512ULL * C_ix * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Qtmp, 512ULL * C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_stags, 512 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ptags, 512 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Qi8tmp, 512ULL * kIdxH * (kIdxD / 4) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Qsctmp, 512ULL * kIdxH * sizeof(float)));

        std::vector<qb::Qwen4SoloQsaLayerSrc> h_srcs(kNumLayers);
        for (int qi = 0; qi < kNumLayers; ++qi) {
            CHECK_CUDA(cudaMalloc(&solo_a[qi], static_cast<size_t>(kNPgs + 1) * sb[0]));
            CHECK_CUDA(cudaMalloc(&solo_b[qi], static_cast<size_t>(kNPgs + 1) * sb[1]));
            CHECK_CUDA(cudaMalloc(&solo_i8[qi], static_cast<size_t>(kNPgs + 1) * sb[2]));
            CHECK_CUDA(cudaMalloc(&solo_isc[qi], static_cast<size_t>(kNPgs + 1) * sb[3]));
            CHECK_CUDA(cudaMalloc(&solo_iraw[qi], static_cast<size_t>(kRawRingCap) * kIdxD * sizeof(float)));
            CHECK_CUDA(cudaMemset(solo_a[qi], 0, static_cast<size_t>(kNPgs + 1) * sb[0]));
            CHECK_CUDA(cudaMemset(solo_b[qi], 0, static_cast<size_t>(kNPgs + 1) * sb[1]));
            CHECK_CUDA(cudaMemset(solo_i8[qi], 0, static_cast<size_t>(kNPgs + 1) * sb[2]));
            CHECK_CUDA(cudaMemset(solo_isc[qi], 0, static_cast<size_t>(kNPgs + 1) * sb[3]));
            CHECK_CUDA(cudaMemset(solo_iraw[qi], 0, static_cast<size_t>(kRawRingCap) * kIdxD * sizeof(float)));

            if (mc.tail_pages > 0) {
                const size_t bf_ref_bytes = static_cast<size_t>(kNPgs + 1) * kQsaHkv * 512 * kQsaD * sizeof(__nv_bfloat16);
                CHECK_CUDA(cudaMalloc(&solo_bf_k_ref[qi], bf_ref_bytes));
                CHECK_CUDA(cudaMalloc(&solo_bf_v_ref[qi], bf_ref_bytes));
                CHECK_CUDA(cudaMemset(solo_bf_k_ref[qi], 0, bf_ref_bytes));
                CHECK_CUDA(cudaMemset(solo_bf_v_ref[qi], 0, bf_ref_bytes));
                CHECK_CUDA(cudaMalloc(&solo_ktail[qi], static_cast<size_t>(mc.tail_pages) * kQsaHkv * 512 * kQsaD * sizeof(__half)));
                CHECK_CUDA(cudaMalloc(&solo_vtail[qi], static_cast<size_t>(mc.tail_pages) * kQsaHkv * 512 * kQsaD * sizeof(__half)));
                CHECK_CUDA(cudaMalloc(&solo_tpids[qi], static_cast<size_t>(mc.tail_pages) * sizeof(int32_t)));
                CHECK_CUDA(cudaMemset(solo_ktail[qi], 0, static_cast<size_t>(mc.tail_pages) * kQsaHkv * 512 * kQsaD * sizeof(__half)));
                CHECK_CUDA(cudaMemset(solo_vtail[qi], 0, static_cast<size_t>(mc.tail_pages) * kQsaHkv * 512 * kQsaD * sizeof(__half)));
                // Pages 1 and 2 live in the rolling FP16 tail; page 0 is in compressed K4V4!
                const int32_t tp[2] = {2, 1}; // ring_slot = lp % 2 -> slot 0 holds lp=2, slot 1 holds lp=1
                CHECK_CUDA(cudaMemcpy(solo_tpids[qi], tp, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
            }

            // Populate solo positions [0 .. kCommittedPos - 1]
            const uint32_t seed_qi = 0x44556677u ^ static_cast<uint32_t>(qi * 997 + static_cast<int>(mc.mode) * 17);
            for (int p0 = 0; p0 < kCommittedPos; p0 += 512) {
                const int n = std::min(512, kCommittedPos - p0);
                std::vector<int32_t> hst(n, qi), hpt(n);
                for (int i = 0; i < n; ++i) hpt[i] = p0 + i;
                CHECK_CUDA(cudaMemcpy(d_stags, hst.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_ptags, hpt.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
                fill_qsa_inputs_kernel<<<n, 256>>>(d_QG, d_KV, d_IX, d_stags, d_ptags, n, kQsaHq, kQsaHkv, seed_qi);

                if (mc.mode == qb::QWEN4_KV_BF16) {
                    solo::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<dim3(n, kQsaHq + kQsaHkv), 256>>>(
                        d_QG, d_KV, d_Qtmp, d_qgam, d_kgam,
                        reinterpret_cast<__nv_bfloat16*>(solo_a[qi]),
                        reinterpret_cast<__nv_bfloat16*>(solo_b[qi]),
                        nullptr, nullptr, d_solo_id_pt, d_ptags, n, kQsaHq, kQsaHkv, kRopeTheta, kEps);
                } else if (mc.mode == qb::QWEN4_KV_K8V8) {
                    solo::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<dim3(n, kQsaHq + kQsaHkv), 256>>>(
                        d_QG, d_KV, d_Qtmp, d_qgam, d_kgam,
                        nullptr, nullptr, solo_a[qi], reinterpret_cast<float*>(solo_b[qi]),
                        d_solo_id_pt, d_ptags, n, kQsaHq, kQsaHkv, kRopeTheta, kEps);
                } else {
                    solo::launch_qsa_fused_norm_rope_scatter_k4v4<256, 64>(
                        d_QG, d_KV, d_Qtmp, d_qgam, d_kgam,
                        solo_bf_k_ref[qi], solo_bf_v_ref[qi],
                        solo_a[qi], reinterpret_cast<float*>(solo_b[qi]),
                        d_solo_id_pt, d_ptags, n, kQsaHq, kQsaHkv, kRopeTheta, kEps);
                }
                solo::qsa_indexer_norm_rope_compress_kernel<128, 64><<<dim3(n, kIdxH + 1), 128>>>(
                    d_IX, d_iqn, d_ptags, d_Qi8tmp, d_Qsctmp, solo_iraw[qi],
                    n, kIdxH, kRopeTheta, kEps, kRawRingMask);
                const int blk_cnt = ((p0 + n - 1) >> 2) - (p0 >> 2) + 1;
                solo::qsa_indexer_pack_blocks_kernel<128, 64><<<blk_cnt, 128>>>(
                    solo_iraw[qi], d_ikn, d_ptags, solo_i8[qi], solo_isc[qi],
                    n, kRopeTheta, kEps, kRawRingMask);
            }

            // If testing K4V4 rolling FP16 tail, copy pages 1 & 2 BF16 -> FP16 tail ring slots and poison solo_a/b pages 1 & 2!
            if (mc.tail_pages > 0) {
                const size_t bf_page_elems = static_cast<size_t>(kQsaHkv) * 512ULL * kQsaD;
                std::vector<__nv_bfloat16> hk_bf(bf_page_elems), hv_bf(bf_page_elems);
                std::vector<__half> hk_h(bf_page_elems), hv_h(bf_page_elems);
                for (int lp : {1, 2}) {
                    const int rslot = lp % mc.tail_pages;
                    CHECK_CUDA(cudaMemcpy(hk_bf.data(), solo_bf_k_ref[qi] + static_cast<size_t>(lp) * bf_page_elems,
                                          bf_page_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(hv_bf.data(), solo_bf_v_ref[qi] + static_cast<size_t>(lp) * bf_page_elems,
                                          bf_page_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < bf_page_elems; ++i) {
                        hk_h[i] = __float2half(__bfloat162float(hk_bf[i]));
                        hv_h[i] = __float2half(__bfloat162float(hv_bf[i]));
                    }
                    CHECK_CUDA(cudaMemcpy(solo_ktail[qi] + static_cast<size_t>(rslot) * bf_page_elems,
                                          hk_h.data(), bf_page_elems * sizeof(__half), cudaMemcpyHostToDevice));
                    CHECK_CUDA(cudaMemcpy(solo_vtail[qi] + static_cast<size_t>(rslot) * bf_page_elems,
                                          hv_h.data(), bf_page_elems * sizeof(__half), cudaMemcpyHostToDevice));
                    // Zero out solo K4V4 compressed pages 1 & 2 so migration MUST quantize from the FP16 tail!
                    CHECK_CUDA(cudaMemset(solo_a[qi] + static_cast<size_t>(lp) * sb[0], 0, sb[0]));
                    CHECK_CUDA(cudaMemset(solo_b[qi] + static_cast<size_t>(lp) * sb[1], 0, sb[1]));
                }
            }

            h_srcs[qi].kv_a         = solo_a[qi];
            h_srcs[qi].kv_b         = solo_b[qi];
            h_srcs[qi].idx_k_i8     = solo_i8[qi];
            h_srcs[qi].idx_k_sc     = solo_isc[qi];
            h_srcs[qi].idx_k_raw    = solo_iraw[qi];
            h_srcs[qi].k4_k_tail    = solo_ktail[qi];
            h_srcs[qi].k4_v_tail    = solo_vtail[qi];
            h_srcs[qi].k4_tail_pids = solo_tpids[qi];
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        qb::Qwen4SoloQsaLayerSrc* d_srcs = nullptr;
        CHECK_CUDA(cudaMalloc(&d_srcs, kNumLayers * sizeof(qb::Qwen4SoloQsaLayerSrc)));
        CHECK_CUDA(cudaMemcpy(d_srcs, h_srcs.data(), kNumLayers * sizeof(qb::Qwen4SoloQsaLayerSrc), cudaMemcpyHostToDevice));

        // Execute migration!
        qb::launch_qwen4_migrate_solo_qsa_kv_to_paged(
            d_srcs, kv_desc, sdesc, 0, kCommittedPos, kQsaHkv, mc.mode,
            true, kIdxD, kRawRingMask, mc.tail_pages);
        CHECK_CUDA(cudaDeviceSynchronize());

        // 1) Verify canary Slot 1 untouched
        std::vector<uint8_t> canary_after(page_bytes);
        CHECK_CUDA(cudaMemcpy(canary_after.data(),
                              kv_desc.pool_base + static_cast<size_t>(p_canary[0]) * page_bytes,
                              page_bytes, cudaMemcpyDeviceToHost));
        CHECK(count_byte_diffs(canary_before, canary_after) == 0,
              "Migration(%s) mutated canary slot 1!", mc.tag);

        // 2) Verify byte-exact copy on non-tail pages + sub[2..3] indexer K + partial idx_k_raw[0..1]
        for (int qi = 0; qi < kNumLayers; ++qi) {
            for (int lp = 0; lp < kNPgs; ++lp) {
                const int phys = p_slot0[lp];
                const uint8_t* dst_layer = kv_desc.pool_base
                    + static_cast<size_t>(phys) * kv_desc.page_stride_bytes
                    + static_cast<size_t>(qi) * kv_desc.layer_stride_bytes;

                if (mc.tail_pages == 0 || lp == 0) {
                    std::vector<uint8_t> ga(sb[0]), ra(sb[0]), gb(sb[1]), rb(sb[1]);
                    CHECK_CUDA(cudaMemcpy(ga.data(), dst_layer + kv_desc.sub_offsets[0], sb[0], cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(ra.data(), solo_a[qi] + static_cast<size_t>(lp) * sb[0], sb[0], cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(gb.data(), dst_layer + kv_desc.sub_offsets[1], sb[1], cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(rb.data(), solo_b[qi] + static_cast<size_t>(lp) * sb[1], sb[1], cudaMemcpyDeviceToHost));
                    CHECK(count_byte_diffs(ga, ra) == 0 && count_byte_diffs(gb, rb) == 0,
                          "Migration(%s) KV byte diff on qi=%d lp=%d", mc.tag, qi, lp);
                }

                // Indexer sub[2..3] always byte-exact across all pages
                std::vector<uint8_t> g2(sb[2]), r2(sb[2]), g3(sb[3]), r3(sb[3]);
                CHECK_CUDA(cudaMemcpy(g2.data(), dst_layer + kv_desc.sub_offsets[2], sb[2], cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(r2.data(), reinterpret_cast<const uint8_t*>(solo_i8[qi]) + static_cast<size_t>(lp) * sb[2], sb[2], cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(g3.data(), dst_layer + kv_desc.sub_offsets[3], sb[3], cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(r3.data(), reinterpret_cast<const uint8_t*>(solo_isc[qi]) + static_cast<size_t>(lp) * sb[3], sb[3], cudaMemcpyDeviceToHost));
                CHECK(count_byte_diffs(g2, r2) == 0 && count_byte_diffs(g3, r3) == 0,
                      "Migration(%s) indexer byte diff on qi=%d lp=%d", mc.tag, qi, lp);
            }

            // Partial boundary idx_k_raw[0..1] (positions 1024, 1025) exact check
            std::vector<float> got_raw(2 * kIdxD), ref_raw(2 * kIdxD);
            const uint8_t* dst_raw = static_cast<const uint8_t*>(slab.slot_ptr(0)) + qi * idx_k_raw_layer_bytes;
            CHECK_CUDA(cudaMemcpy(got_raw.data(), dst_raw, 2 * kIdxD * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ref_raw.data(), solo_iraw[qi] + static_cast<size_t>(1024) * kIdxD,
                                  2 * kIdxD * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffMetrics dr = compare_f32(got_raw.data(), ref_raw.data(), 2 * kIdxD);
            CHECK(dr.diff_bits == 0, "Migration(%s) partial idx_k_raw diff_bits=%zu on qi=%d", mc.tag, dr.diff_bits, qi);
        }

        // 3) Follow-up 4-token decode crossing boundary 1026..1029 on qi=1 -> verify block 256 repack & attention parity!
        const int qi = 1;
        const uint32_t seed_qi = 0x44556677u ^ static_cast<uint32_t>(qi * 997 + static_cast<int>(mc.mode) * 17);
        int32_t *d_r2s1 = nullptr, *d_rpos1 = nullptr;
        __nv_bfloat16 *d_Y_got = nullptr, *d_Y_solo_k8 = nullptr;
        float *d_Y_ref_f32 = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
        CHECK_CUDA(cudaMalloc(&d_r2s1, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_rpos1, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_Y_got, C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y_solo_k8, C_q * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y_ref_f32, C_q * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pm, static_cast<size_t>(kQsaHq) * 64 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pl, static_cast<size_t>(kQsaHq) * 64 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_po, static_cast<size_t>(kQsaHq) * 64 * kQsaD * sizeof(float)));

        // Re-quantize solo K4V4 tail pages 1 & 2 into solo_a/b if tail_pages>0 so solo ref has identical K4V4 pages
        if (mc.tail_pages > 0) {
            solo::qsa_quantize_bf16_pages_to_k4v4_kernel<256><<<dim3(kNPgs, kQsaHkv, 128), 128>>>(
                solo_bf_k_ref[qi], solo_bf_v_ref[qi], solo_a[qi], reinterpret_cast<float*>(solo_b[qi]), kNPgs, kQsaHkv);
        }

        const int32_t zero_slot = 0;
        CHECK_CUDA(cudaMemcpy(d_r2s1, &zero_slot, sizeof(int32_t), cudaMemcpyHostToDevice));
        for (int pos = kCommittedPos; pos < kCommittedPos + 4; ++pos) {
            CHECK_CUDA(cudaMemcpy(d_stags, &qi, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ptags, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rpos1, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
            fill_qsa_inputs_kernel<<<1, 256>>>(d_QG, d_KV, d_IX, d_stags, d_ptags, 1, kQsaHq, kQsaHkv, seed_qi);

            // Batched Slot 0 step
            qb::launch_qwen4_batch_qsa_norm_rope_scatter(
                d_QG, d_KV, d_Qtmp, d_qgam, d_kgam, kv_desc, qi,
                d_r2s1, d_rpos1, 1, kQsaHq, kQsaHkv, mc.mode, kRopeTheta, kEps);
            qb::launch_qwen4_batch_qsa_idx_k_pack_decode(
                d_IX, d_ikn, sdesc, kv_desc, qi, d_r2s1, d_rpos1, 1, kIdxH, kIdxD, kRopeTheta, kEps);

            // Solo step
            if (mc.mode == qb::QWEN4_KV_BF16) {
                solo::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<dim3(1, kQsaHq + kQsaHkv), 256>>>(
                    d_QG, d_KV, d_Qtmp, d_qgam, d_kgam,
                    reinterpret_cast<__nv_bfloat16*>(solo_a[qi]),
                    reinterpret_cast<__nv_bfloat16*>(solo_b[qi]),
                    nullptr, nullptr, d_solo_id_pt, d_rpos1, 1, kQsaHq, kQsaHkv, kRopeTheta, kEps);
            } else if (mc.mode == qb::QWEN4_KV_K8V8) {
                solo::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<dim3(1, kQsaHq + kQsaHkv), 256>>>(
                    d_QG, d_KV, d_Qtmp, d_qgam, d_kgam,
                    nullptr, nullptr, solo_a[qi], reinterpret_cast<float*>(solo_b[qi]),
                    d_solo_id_pt, d_rpos1, 1, kQsaHq, kQsaHkv, kRopeTheta, kEps);
            } else {
                solo::launch_qsa_fused_norm_rope_scatter_k4v4<256, 64>(
                    d_QG, d_KV, d_Qtmp, d_qgam, d_kgam,
                    nullptr, nullptr, solo_a[qi], reinterpret_cast<float*>(solo_b[qi]),
                    d_solo_id_pt, d_rpos1, 1, kQsaHq, kQsaHkv, kRopeTheta, kEps);
            }
            solo::qsa_indexer_norm_rope_compress_kernel<128, 64><<<dim3(1, kIdxH + 1), 128>>>(
                d_IX, d_iqn, d_rpos1, d_Qi8tmp, d_Qsctmp, solo_iraw[qi],
                1, kIdxH, kRopeTheta, kEps, kRawRingMask);
            solo::qsa_indexer_pack_blocks_kernel<128, 64><<<1, 128>>>(
                solo_iraw[qi], d_ikn, d_rpos1, solo_i8[qi], solo_isc[qi],
                1, kRopeTheta, kEps, kRawRingMask);
        }

        // Verify boundary indexer block 256 (tokens 1024..1027 -> lp=2, blk_in_page=0) matches solo!
        const int phys2 = p_slot0[2];
        const uint8_t* p2_layer = kv_desc.pool_base
            + static_cast<size_t>(phys2) * kv_desc.page_stride_bytes
            + static_cast<size_t>(qi) * kv_desc.layer_stride_bytes;
        std::vector<int32_t> got_b256(kIdxD / 4), ref_b256(kIdxD / 4);
        float got_sc256 = 0.0f, ref_sc256 = 0.0f;
        CHECK_CUDA(cudaMemcpy(got_b256.data(), p2_layer + kv_desc.sub_offsets[2], (kIdxD / 4) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref_b256.data(), solo_i8[qi] + 256ULL * (kIdxD / 4), (kIdxD / 4) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&got_sc256, p2_layer + kv_desc.sub_offsets[3], sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&ref_sc256, solo_isc[qi] + 256, sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(std::fabs(got_sc256 - ref_sc256) < 1e-6f && got_b256 == ref_b256,
              "Migration(%s) post-decode boundary block 256 mismatch (sc %.6f vs %.6f)",
              mc.tag, got_sc256, ref_sc256);

        // Verify follow-up batched decode attention at pos=1029
        qb::launch_qwen4_batch_qsa_decode(
            d_Qtmp, d_QG + C_q, 2 * C_q, kv_desc, qi,
            d_r2s1, d_rpos1, nullptr, kIdxBlocks, nullptr, 0, 1,
            d_Y_got, 1, kQsaHq, kQsaHkv, mc.mode, false);

        DiffMetrics dm{};
        if (mc.mode == qb::QWEN4_KV_BF16) {
            exact_fp32_bf16_attn_ref_kernel<false><<<dim3(1, kQsaHq), 32>>>(
                d_Qtmp, reinterpret_cast<const __nv_bfloat16*>(solo_a[qi]),
                reinterpret_cast<const __nv_bfloat16*>(solo_b[qi]),
                d_solo_id_pt, d_rpos1, nullptr, kIdxBlocks,
                d_QG + C_q, 2 * C_q, d_Y_ref_f32, 1, kQsaHq, kQsaHkv, scale);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> gy(C_q);
            std::vector<float> ry(C_q);
            CHECK_CUDA(cudaMemcpy(gy.data(), d_Y_got, C_q * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ry.data(), d_Y_ref_f32, C_q * sizeof(float), cudaMemcpyDeviceToHost));
            dm = compare_bf16_vs_f32(gy.data(), ry.data(), C_q);
            CHECK(dm.n_nan_inf == 0 && dm.max_abs < 2e-4f, "Migration(BF16) follow-up attn max_abs=%.3e", dm.max_abs);
        } else if (mc.mode == qb::QWEN4_KV_K8V8) {
            const int gqa = kQsaHq / kQsaHkv;
            solo::qsa_flash_k8v8_r2_fused_kernel<256, false, false><<<dim3(8, kQsaHkv, 1), gqa * 32>>>(
                d_Qtmp, reinterpret_cast<const uint32_t*>(solo_a[qi]), reinterpret_cast<const float*>(solo_b[qi]),
                d_solo_id_pt, d_rpos1, nullptr, kIdxBlocks,
                d_QG + C_q, d_pm, d_pl, d_po, d_Y_solo_k8,
                1, kQsaHq, kQsaHkv, scale, 2 * C_q, nullptr, 8, 64, 32);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> gy(C_q), ry(C_q);
            CHECK_CUDA(cudaMemcpy(gy.data(), d_Y_got, C_q * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ry.data(), d_Y_solo_k8, C_q * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            dm = compare_bf16(gy.data(), ry.data(), C_q);
            CHECK(dm.n_nan_inf == 0 && dm.max_abs < 1e-3f, "Migration(K8V8) follow-up attn max_abs=%.3e", dm.max_abs);
        } else {
            exact_fp32_k4v4_attn_ref_kernel<false><<<dim3(1, kQsaHq), 32>>>(
                d_Qtmp, reinterpret_cast<const uint32_t*>(solo_a[qi]), reinterpret_cast<const float*>(solo_b[qi]),
                d_solo_id_pt, d_rpos1, nullptr, kIdxBlocks,
                d_QG + C_q, 2 * C_q, d_Y_ref_f32, 1, kQsaHq, kQsaHkv, scale);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> gy(C_q);
            std::vector<float> ry(C_q);
            CHECK_CUDA(cudaMemcpy(gy.data(), d_Y_got, C_q * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ry.data(), d_Y_ref_f32, C_q * sizeof(float), cudaMemcpyDeviceToHost));
            dm = compare_bf16_vs_f32(gy.data(), ry.data(), C_q);
            // Note: FP16 tail vs BF16 ref has minor FP16->BF16 rounding before WHT-256, still well below 2e-3
            const float tol = (mc.tail_pages > 0) ? 2e-3f : 1e-3f;
            CHECK(dm.n_nan_inf == 0 && dm.max_abs < tol, "Migration(%s) follow-up attn max_abs=%.3e", mc.tag, dm.max_abs);
        }

        std::printf("  [PASS] Migration(%-17s): idx_b256=EXACT follow_up_attn_max_abs=%.3e cos=%.7f canary=0B\n",
                    mc.tag, dm.max_abs, dm.cos_sim);

        // Cleanup
        CHECK_CUDA(cudaFree(d_srcs));
        CHECK_CUDA(cudaFree(d_solo_id_pt));
        CHECK_CUDA(cudaFree(d_QG));
        CHECK_CUDA(cudaFree(d_KV));
        CHECK_CUDA(cudaFree(d_IX));
        CHECK_CUDA(cudaFree(d_Qtmp));
        CHECK_CUDA(cudaFree(d_stags));
        CHECK_CUDA(cudaFree(d_ptags));
        CHECK_CUDA(cudaFree(d_Qi8tmp));
        CHECK_CUDA(cudaFree(d_Qsctmp));
        CHECK_CUDA(cudaFree(d_r2s1));
        CHECK_CUDA(cudaFree(d_rpos1));
        CHECK_CUDA(cudaFree(d_Y_got));
        CHECK_CUDA(cudaFree(d_Y_solo_k8));
        CHECK_CUDA(cudaFree(d_Y_ref_f32));
        CHECK_CUDA(cudaFree(d_pm));
        CHECK_CUDA(cudaFree(d_pl));
        CHECK_CUDA(cudaFree(d_po));
        for (int qi2 = 0; qi2 < kNumLayers; ++qi2) {
            CHECK_CUDA(cudaFree(solo_a[qi2]));
            CHECK_CUDA(cudaFree(solo_b[qi2]));
            CHECK_CUDA(cudaFree(solo_i8[qi2]));
            CHECK_CUDA(cudaFree(solo_isc[qi2]));
            CHECK_CUDA(cudaFree(solo_iraw[qi2]));
            if (solo_ktail[qi2])    CHECK_CUDA(cudaFree(solo_ktail[qi2]));
            if (solo_vtail[qi2])    CHECK_CUDA(cudaFree(solo_vtail[qi2]));
            if (solo_tpids[qi2])    CHECK_CUDA(cudaFree(solo_tpids[qi2]));
            if (solo_bf_k_ref[qi2]) CHECK_CUDA(cudaFree(solo_bf_k_ref[qi2]));
            if (solo_bf_v_ref[qi2]) CHECK_CUDA(cudaFree(solo_bf_v_ref[qi2]));
        }
        for (int s = 0; s < kMaxSlots; ++s) {
            pool.release_slot_pages(s, 0, false);
            slab.release_slot(s);
        }
        pool.evict_all_prefix_cache();
        CHECK(pool.trim_unused_vmm_tail(), "Migration pool trim failed");
        CHECK(slab.trim_unused_tail(), "Migration slab trim failed");
        CHECK(pool.stats().active_pages == 0 && pool.stats().leased_pages == 0, "Migration pool page leak!");
    }

    CHECK_CUDA(cudaFree(d_qgam));
    CHECK_CUDA(cudaFree(d_kgam));
    CHECK_CUDA(cudaFree(d_iqn));
    CHECK_CUDA(cudaFree(d_ikn));
}

// ============================================================================
// SUITE 5 — Sparse CSR Batch Penalties + Overflow (>65536) + Per-Row Sampler Parity
// ============================================================================
static int32_t cpu_exact_sample_row(
    const float* logits_in,
    int V,
    const qb::Qwen4BatchSampleParamsDevice& p,
    int32_t abs_pos,
    const qb::Qwen4SparsePenaltyEntry* pen_entries,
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

    const int K = greedy ? 1 : std::min(std::max(p.top_k, 1), std::min(qb::kQwen4BatchSamplerMaxTopK, V));
    std::vector<std::pair<float, int32_t>> items(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        float v = row[i];
        if (std::isnan(v)) v = -3.402823466e+38f;
        else if (v == 0.0f) v = 0.0f; // canonicalize -0.0f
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
    float w[qb::kQwen4BatchSamplerMaxTopK]{};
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
                       + solo::philox4x32_10_gumbel(p.seed, static_cast<uint32_t>(abs_pos), static_cast<uint32_t>(tid));
        if (sc > best_sc || (sc == best_sc && tid < best_tok)) {
            best_sc = sc;
            best_tok = tid;
        }
    }
    return best_tok;
}

static void run_suite5_penalties_and_sampler() {
    std::printf("\n=== [SUITE 5] Sparse CSR Penalties + Overflow (>65536) + Per-Row Sampler Parity ===\n");
    uint32_t rng = 0x5050505u;

    const int vocabs[] = {248320, 10003};
    for (int V : vocabs) {
        const int n_emit = 16;
        std::vector<float> h_logits(static_cast<size_t>(n_emit) * V);
        for (int e = 0; e < n_emit; ++e) {
            float* row = h_logits.data() + static_cast<size_t>(e) * V;
            if (e == 1) {
                // All-equal constant row -> must pick token 0
                std::fill(row, row + V, 1.25f);
            } else if (e == 2) {
                // Multi-way exact tie across distant blocks + -0.0f / +0.0f
                for (int i = 0; i < V; ++i) row[i] = -6.0f - rand_uniform(rng) * 2.0f;
                row[0] = -0.0f;
                row[1] = +0.0f;
                row[4123] = 7.25f;
                row[8888] = 7.25f;
                row[9999] = 7.25f;
            } else {
                for (int i = 0; i < V; ++i) row[i] = (rand_uniform(rng) - 0.5f) * 8.0f;
                // Plant distinct structured peaks so min_p / top_p / top_k exercise real cutoffs
                for (int k = 0; k < 72; ++k) {
                    const int idx = (k * 137 + e * 53 + 11) % V;
                    row[idx] = 11.5f - 0.16f * static_cast<float>(k);
                }
            }
        }

        // Heterogeneous per-row parameters + dummy emit slots (rows 5 & 13)
        std::vector<qb::Qwen4BatchSampleParamsDevice> h_params(n_emit);
        std::vector<int32_t> h_emit_slot(n_emit);
        std::vector<int32_t> h_emit_pos(n_emit);
        std::vector<int32_t> h_use_pen(n_emit, 0);
        std::vector<qb::Qwen4SparsePenaltyEntry> h_entries;
        std::vector<int32_t> h_offsets(n_emit + 1, 0);

        for (int e = 0; e < n_emit; ++e) {
            h_emit_slot[e] = (e == 5 || e == 13) ? -1 : e;
            h_emit_pos[e]  = 17 + e * 31;
            auto& p = h_params[e];
            p.pos  = 999 + e; // intentionally different to test d_emit_pos override!
            p.seed = 0xCAFE0000ULL + static_cast<uint64_t>(e) * 7919ULL;

            if (e <= 3) {
                // Greedy rows (all-equal, exact ties, normal)
                p.temperature = 0.0f;
                p.top_k       = 1;
                p.top_p       = 1.0f;
                p.min_p       = 0.0f;
            } else if (e < 8) {
                // Solo top_k <= 20 without min_p (cross-checked against BOTH solo GPU & CPU!)
                p.temperature = 0.65f + 0.15f * static_cast<float>(e - 4);
                p.top_k       = (e == 4) ? 8 : 20;
                p.top_p       = (e == 6) ? 0.85f : 0.95f;
                p.min_p       = 0.0f;
                p.repetition_penalty = (e == 7) ? 1.25f : 1.0f;
                p.presence_penalty   = (e == 7) ? 0.35f : 0.0f;
                p.frequency_penalty  = (e == 7) ? 0.20f : 0.0f;
                h_use_pen[e]         = (e == 7) ? 1 : 0;
            } else {
                // Full Z5 min_p + top_k up to 64 + penalties
                p.temperature        = 0.45f + 0.10f * static_cast<float>(e - 8);
                p.top_k              = (e % 2 == 0) ? 40 : 64;
                p.top_p              = (e % 3 == 0) ? 0.90f : 1.0f;
                p.min_p              = 0.02f + 0.04f * static_cast<float>(e - 8);
                p.repetition_penalty = (e % 2 == 0) ? 1.30f : 1.15f;
                p.presence_penalty   = (e % 3 == 0) ? 0.50f : 0.20f;
                p.frequency_penalty  = 0.15f * static_cast<float>((e % 4) + 1);
                h_use_pen[e]         = 1;
            }

            h_offsets[e] = static_cast<int32_t>(h_entries.size());
            if (h_use_pen[e] || h_emit_slot[e] < 0) {
                // Penalize top-12 planted peak tokens (plus some negative-logit tokens to test rep_pen sign!)
                for (int k = 0; k < 20; ++k) {
                    const int tok = (k * 137 + e * 53 + 11) % V;
                    h_entries.push_back({tok, (k % 5) + 1});
                }
                h_entries.push_back({(e * 97 + 3) % V, 3});
            }
        }
        h_offsets[n_emit] = static_cast<int32_t>(h_entries.size());

        float *d_logits = nullptr, *d_bv = nullptr;
        int32_t *d_bi = nullptr, *d_es = nullptr, *d_ep = nullptr, *d_out = nullptr;
        int32_t *d_off = nullptr, *d_up = nullptr;
        qb::Qwen4BatchSampleParamsDevice* d_sp = nullptr;
        qb::Qwen4SparsePenaltyEntry* d_ent = nullptr;
        int32_t* h_mapped_out = nullptr;
        int32_t* d_mapped_out = nullptr;

        CHECK_CUDA(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bv, static_cast<size_t>(n_emit) * 64ULL * 64ULL * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bi, static_cast<size_t>(n_emit) * 64ULL * 64ULL * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_sp, static_cast<size_t>(n_emit) * sizeof(qb::Qwen4BatchSampleParamsDevice)));
        CHECK_CUDA(cudaMalloc(&d_es, static_cast<size_t>(n_emit) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ep, static_cast<size_t>(n_emit) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(n_emit) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_off, static_cast<size_t>(n_emit + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_up, static_cast<size_t>(n_emit) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ent, std::max<size_t>(1, h_entries.size()) * sizeof(qb::Qwen4SparsePenaltyEntry)));
        CHECK_CUDA(cudaHostAlloc(&h_mapped_out, static_cast<size_t>(n_emit) * sizeof(int32_t), cudaHostAllocMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&d_mapped_out, h_mapped_out, 0));

        CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sp, h_params.data(), h_params.size() * sizeof(qb::Qwen4BatchSampleParamsDevice), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_es, h_emit_slot.data(), h_emit_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ep, h_emit_pos.data(), h_emit_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_off, h_offsets.data(), h_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_up, h_use_pen.data(), h_use_pen.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (!h_entries.empty()) {
            CHECK_CUDA(cudaMemcpy(d_ent, h_entries.data(), h_entries.size() * sizeof(qb::Qwen4SparsePenaltyEntry), cudaMemcpyHostToDevice));
        }
        std::fill(h_mapped_out, h_mapped_out + n_emit, -999);

        qb::Qwen4BatchSparsePenalties pen{d_ent, d_off, d_up};
        qb::launch_qwen4_batch_apply_sparse_penalties(d_logits, d_sp, d_es, pen, n_emit, V);
        qb::launch_qwen4_batch_sample(d_logits, d_bv, d_bi, d_sp, d_ep, d_es, d_out, d_mapped_out, n_emit, V);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t> got_tok(n_emit);
        CHECK_CUDA(cudaMemcpy(got_tok.data(), d_out, n_emit * sizeof(int32_t), cudaMemcpyDeviceToHost));

        // Verify dummy emit rows left logits untouched and output -1 on BOTH device & mapped host!
        for (int e : {5, 13}) {
            CHECK(got_tok[e] == -1 && h_mapped_out[e] == -1,
                  "Dummy emit row %d expected -1, got dev=%d mapped=%d", e, got_tok[e], h_mapped_out[e]);
            std::vector<float> got_row(V);
            CHECK_CUDA(cudaMemcpy(got_row.data(), d_logits + static_cast<size_t>(e) * V, V * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffMetrics dr = compare_f32(got_row.data(), h_logits.data() + static_cast<size_t>(e) * V, V);
            CHECK(dr.diff_bits == 0, "Dummy emit row %d logits were mutated by sparse penalties!", e);
        }

        // Verify every active row matches CPU exact ref + mapped output matches device output!
        for (int e = 0; e < n_emit; ++e) {
            if (h_emit_slot[e] < 0) continue;
            CHECK(got_tok[e] == h_mapped_out[e], "Mapped host out mismatch on row %d: dev=%d mapped=%d",
                  e, got_tok[e], h_mapped_out[e]);
            const int32_t exp_tok = cpu_exact_sample_row(
                h_logits.data() + static_cast<size_t>(e) * V, V, h_params[e], h_emit_pos[e],
                h_entries.data() + h_offsets[e], h_offsets[e + 1] - h_offsets[e], h_use_pen[e] != 0);
            CHECK(got_tok[e] == exp_tok,
                  "Sampler parity FAIL V=%d row=%d: got=%d exp=%d (temp=%.2f k=%d min_p=%.2f top_p=%.2f)",
                  V, e, got_tok[e], exp_tok, h_params[e].temperature, h_params[e].top_k, h_params[e].min_p, h_params[e].top_p);
        }

        // Cross-check greedy rows 0..3 against solo launch_argmax_248k AND row 4 against solo launch_sample_top20_gumbel_248k_dev
        float* d_solo_bv = nullptr;
        int32_t *d_solo_bi = nullptr, *d_solo_out = nullptr;
        solo::SampleParamsDevice* d_solo_sp = nullptr;
        CHECK_CUDA(cudaMalloc(&d_solo_bv, 4ULL * 256ULL * solo::kMaxGumbelTopK * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_solo_bi, 4ULL * 256ULL * solo::kMaxGumbelTopK * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_solo_out, 4 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_solo_sp, sizeof(solo::SampleParamsDevice)));

        solo::launch_argmax_248k(d_logits, d_solo_bv, d_solo_bi, d_solo_out, 4, V);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<int32_t> solo_greedy(4);
        CHECK_CUDA(cudaMemcpy(solo_greedy.data(), d_solo_out, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int e = 0; e < 4; ++e) {
            CHECK(got_tok[e] == solo_greedy[e], "Greedy row %d vs solo argmax mismatch: %d vs %d",
                  e, got_tok[e], solo_greedy[e]);
        }

        solo::SampleParamsDevice sp4{};
        sp4.top_k       = h_params[4].top_k;
        sp4.temperature = h_params[4].temperature;
        sp4.top_p       = h_params[4].top_p;
        sp4.seed        = h_params[4].seed;
        CHECK_CUDA(cudaMemcpy(d_solo_sp, &sp4, sizeof(sp4), cudaMemcpyHostToDevice));
        solo::launch_sample_top20_gumbel_248k_dev(
            d_logits + static_cast<size_t>(4) * V, d_solo_bv, d_solo_bi,
            d_ep + 4, d_solo_out, 1, V, d_solo_sp, nullptr, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        int32_t solo_tok4 = -1;
        CHECK_CUDA(cudaMemcpy(&solo_tok4, d_solo_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(got_tok[4] == solo_tok4, "Row 4 vs solo Philox Gumbel mismatch: %d vs %d", got_tok[4], solo_tok4);

        // Also test d_emit_pos == nullptr fallback (uses d_params[e].pos!)
        qb::launch_qwen4_batch_sample(d_logits, d_bv, d_bi, d_sp, nullptr, d_es, d_out, nullptr, n_emit, V);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(got_tok.data(), d_out, n_emit * sizeof(int32_t), cudaMemcpyDeviceToHost));
        const int32_t exp_fallback = cpu_exact_sample_row(
            h_logits.data() + static_cast<size_t>(4) * V, V, h_params[4], h_params[4].pos, nullptr, 0, false);
        CHECK(got_tok[4] == exp_fallback, "d_emit_pos==nullptr fallback mismatch: got=%d exp=%d",
              got_tok[4], exp_fallback);

        CHECK_CUDA(cudaFree(d_logits));
        CHECK_CUDA(cudaFree(d_bv));
        CHECK_CUDA(cudaFree(d_bi));
        CHECK_CUDA(cudaFree(d_sp));
        CHECK_CUDA(cudaFree(d_es));
        CHECK_CUDA(cudaFree(d_ep));
        CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaFree(d_off));
        CHECK_CUDA(cudaFree(d_up));
        CHECK_CUDA(cudaFree(d_ent));
        CHECK_CUDA(cudaFreeHost(h_mapped_out));
        CHECK_CUDA(cudaFree(d_solo_bv));
        CHECK_CUDA(cudaFree(d_solo_bi));
        CHECK_CUDA(cudaFree(d_solo_out));
        CHECK_CUDA(cudaFree(d_solo_sp));
        std::printf("  [PASS] Sampler + Sparse Penalties V=%6d (16 rows: greedy/ties/min_p/top_p/penalties/Philox/dummy): 16/16 EXACT\n", V);
    }

    // --- 5C. Overflow test: total_entries = 70,000 > kQwen4BatchGraphPenEntriesCap (65,536) ---
    {
        const int V = 248320;
        const int n_emit = 8;
        const int per_row = 8750; // 8 * 8750 = 70,000 > 65,536!
        std::vector<float> h_logits(static_cast<size_t>(n_emit) * V, -2.0f);
        std::vector<qb::Qwen4BatchSampleParamsDevice> h_sp(n_emit);
        std::vector<int32_t> h_es(n_emit), h_up(n_emit, 1), h_off(n_emit + 1, 0);
        std::vector<qb::Qwen4SparsePenaltyEntry> h_ent;
        h_ent.reserve(static_cast<size_t>(n_emit) * per_row);

        for (int e = 0; e < n_emit; ++e) {
            h_es[e] = e;
            // Stochastic low-temperature top_k=2 so penalties are active (greedy temperature<=0 or top_k<=1 skips penalties!)
            h_sp[e].temperature        = 0.01f;
            h_sp[e].top_k              = 2;
            h_sp[e].top_p              = 1.0f;
            h_sp[e].min_p              = 0.0f;
            h_sp[e].seed               = 12345ULL + static_cast<uint64_t>(e);
            h_sp[e].repetition_penalty = 2.0f;
            h_sp[e].presence_penalty   = 5.0f;
            h_sp[e].frequency_penalty  = 1.0f;
            h_off[e] = static_cast<int32_t>(h_ent.size());

            const int base_tok = e * 25000;
            const int peak_tok = base_tok + per_row - 1; // placed at VERY END of CSR slice (row 7 is at idx 69,999!)
            const int runner_up = base_tok + per_row + 5;
            h_logits[static_cast<size_t>(e) * V + peak_tok]  = 10.0f; // penalized: 10/2 - 5 - 3 = -3.0 < runner_up (4.0)!
            h_logits[static_cast<size_t>(e) * V + runner_up] = 4.0f;

            for (int k = 0; k < per_row; ++k) {
                h_ent.push_back({base_tok + k, (k == per_row - 1) ? 3 : 1});
            }
        }
        h_off[n_emit] = static_cast<int32_t>(h_ent.size());
        CHECK(static_cast<int>(h_ent.size()) == 70000 && static_cast<int>(h_ent.size()) > qb::kQwen4BatchGraphPenEntriesCap,
              "Overflow entry count check");

        float *d_logits = nullptr, *d_bv = nullptr;
        int32_t *d_bi = nullptr, *d_es = nullptr, *d_out = nullptr, *d_off = nullptr, *d_up = nullptr;
        qb::Qwen4BatchSampleParamsDevice* d_sp = nullptr;
        qb::Qwen4SparsePenaltyEntry* d_ent = nullptr;
        CHECK_CUDA(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bv, static_cast<size_t>(n_emit) * 64ULL * 64ULL * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bi, static_cast<size_t>(n_emit) * 64ULL * 64ULL * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_sp, h_sp.size() * sizeof(qb::Qwen4BatchSampleParamsDevice)));
        CHECK_CUDA(cudaMalloc(&d_es, h_es.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_out, h_es.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_off, h_off.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_up, h_up.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ent, h_ent.size() * sizeof(qb::Qwen4SparsePenaltyEntry)));

        CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(qb::Qwen4BatchSampleParamsDevice), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_es, h_es.data(), h_es.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ent, h_ent.data(), h_ent.size() * sizeof(qb::Qwen4SparsePenaltyEntry), cudaMemcpyHostToDevice));

        qb::Qwen4BatchSparsePenalties pen{d_ent, d_off, d_up};
        qb::launch_qwen4_batch_apply_sparse_penalties(d_logits, d_sp, d_es, pen, n_emit, V);
        qb::launch_qwen4_batch_sample(d_logits, d_bv, d_bi, d_sp, nullptr, d_es, d_out, nullptr, n_emit, V);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t> got_tok(n_emit);
        CHECK_CUDA(cudaMemcpy(got_tok.data(), d_out, n_emit * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int e = 0; e < n_emit; ++e) {
            const int exp_runner_up = e * 25000 + per_row + 5;
            CHECK(got_tok[e] == exp_runner_up,
                  "Penalty overflow row %d failed (entry past 65536 truncated?): got=%d exp=%d",
                  e, got_tok[e], exp_runner_up);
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

    // --- 5D. Greedy Parity: `temperature <= 0` OR (`temperature > 0 && top_k <= 1`) MUST skip penalties! ---
    {
        const int V = 10003;
        const int n_emit = 3;
        std::vector<float> h_logits(static_cast<size_t>(n_emit) * V, -2.0f);
        std::vector<qb::Qwen4BatchSampleParamsDevice> h_sp(n_emit);
        std::vector<int32_t> h_es = {0, 1, 2};
        std::vector<int32_t> h_up = {1, 1, 1};
        std::vector<int32_t> h_off = {0, 1, 2, 3};
        std::vector<qb::Qwen4SparsePenaltyEntry> h_ent = {{42, 5}, {42, 5}, {42, 5}};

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
        // Row 0: temp == 0.0, top_k == 40 -> greedy -> skip penalties -> pick 42
        h_sp[0].temperature = 0.0f; h_sp[0].top_k = 40;
        // Row 1: temp == 0.8, top_k == 1  -> greedy -> skip penalties -> pick 42 (Finding #8!)
        h_sp[1].temperature = 0.8f; h_sp[1].top_k = 1;
        // Row 2: temp == 0.01, top_k == 2 -> non-greedy -> apply penalties -> 10/2.5 - 6 - 10 = -12 < 4 -> pick 99
        h_sp[2].temperature = 0.01f; h_sp[2].top_k = 2;

        float *d_logits = nullptr, *d_bv = nullptr;
        int32_t *d_bi = nullptr, *d_es = nullptr, *d_out = nullptr, *d_off = nullptr, *d_up = nullptr;
        qb::Qwen4BatchSampleParamsDevice* d_sp = nullptr;
        qb::Qwen4SparsePenaltyEntry* d_ent = nullptr;
        CHECK_CUDA(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bv, static_cast<size_t>(n_emit) * 64ULL * 64ULL * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bi, static_cast<size_t>(n_emit) * 64ULL * 64ULL * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_sp, h_sp.size() * sizeof(qb::Qwen4BatchSampleParamsDevice)));
        CHECK_CUDA(cudaMalloc(&d_es, h_es.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_out, h_es.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_off, h_off.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_up, h_up.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ent, h_ent.size() * sizeof(qb::Qwen4SparsePenaltyEntry)));

        CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(qb::Qwen4BatchSampleParamsDevice), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_es, h_es.data(), h_es.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ent, h_ent.data(), h_ent.size() * sizeof(qb::Qwen4SparsePenaltyEntry), cudaMemcpyHostToDevice));

        qb::Qwen4BatchSparsePenalties pen{d_ent, d_off, d_up};
        qb::launch_qwen4_batch_apply_sparse_penalties(d_logits, d_sp, d_es, pen, n_emit, V);
        qb::launch_qwen4_batch_sample(d_logits, d_bv, d_bi, d_sp, nullptr, d_es, d_out, nullptr, n_emit, V);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t> got_tok(n_emit);
        std::vector<float> got_logits(h_logits.size());
        CHECK_CUDA(cudaMemcpy(got_tok.data(), d_out, n_emit * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_logits.data(), d_logits, got_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(got_tok[0] == 42 && got_logits[42] == 10.0f,
              "5D temp=0 must skip penalties: tok=%d logit=%.3f", got_tok[0], got_logits[42]);
        CHECK(got_tok[1] == 42 && got_logits[V + 42] == 10.0f,
              "5D temp>0 top_k=1 must skip penalties: tok=%d logit=%.3f", got_tok[1], got_logits[V + 42]);
        CHECK(got_tok[2] == 99 && got_logits[2 * V + 42] < 0.0f,
              "5D temp>0 top_k=2 must apply penalties: tok=%d logit=%.3f", got_tok[2], got_logits[2 * V + 42]);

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
// SUITE 6 — Bucketed CUDA Graph Capture & 10x Replay Determinism (B in {2,8,16,32,64})
// ============================================================================
static void run_suite6_cuda_graph_determinism() {
    std::printf("\n=== [SUITE 6] Bucketed CUDA Graph Capture & 10x Replay Determinism ===\n");
    constexpr int kMaxSlots = 64;
    constexpr int kPleC     = 1024;
    constexpr int kHk       = 2;
    constexpr int kHv       = 4;
    constexpr int kD        = 128;
    constexpr int kCk       = kHk * kD;
    constexpr int kCv       = kHv * kD;
    constexpr int kCqkv     = 2 * kCk + kCv;
    constexpr int kTotGdn   = kCqkv + kCv;
    constexpr int kQsaHqG   = 16;
    constexpr int kQsaHkvG  = 2;
    constexpr int kCq       = kQsaHqG * kQsaD;
    constexpr int kCkv      = kQsaHkvG * kQsaD;
    constexpr int kCix      = (kIdxH + 1) * kIdxD;
    constexpr int kVocab    = 4096;
    constexpr int kScoresSt = 256;
    constexpr int kReplays  = 10;

    // Unified per-slot recurrent slab matching contract layout
    const size_t gdn_s_bytes  = static_cast<size_t>(kHv) * kD * kD * sizeof(float);
    const size_t gdn_c_bytes  = static_cast<size_t>(kCqkv) * 3ULL * sizeof(__nv_bfloat16);
    const size_t ple_c_bytes  = static_cast<size_t>(kPleC) * 12ULL * sizeof(__nv_bfloat16);
    const size_t idx_r_bytes  = 4ULL * kIdxD * sizeof(float);
    const size_t off_gdn_S    = 0;
    const size_t off_gdn_conv = optc::paged_kv_align_up(gdn_s_bytes);
    const size_t off_ple_conv = optc::paged_kv_align_up(off_gdn_conv + gdn_c_bytes);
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
    pcfg.sub_tensor_bytes   = qsa_page_sub_bytes(qb::QWEN4_KV_K8V8, kQsaHkvG, true);
    CHECK(pool.init(pcfg), "Graph pool init failed");
    for (int s = 0; s < kMaxSlots; ++s) {
        std::vector<int32_t> pages;
        CHECK(pool.alloc_pages_for_slot(s, 1, pages), "Graph alloc page slot %d failed", s);
    }
    CHECK(pool.sync_all_block_tables_to_device(), "Graph sync block tables failed");

    const qb::Qwen4BatchQsaKvDesc kv_desc = to_qsa_kv_desc(pool.device_view());
    qb::Qwen4BatchStateSlabDesc sdesc{};
    sdesc.d_slot_ptrs           = slab.d_slot_ptrs();
    sdesc.off_gdn_S             = off_gdn_S;
    sdesc.gdn_s_layer_bytes     = gdn_s_bytes;
    sdesc.off_gdn_conv          = off_gdn_conv;
    sdesc.gdn_conv_layer_bytes  = gdn_c_bytes;
    sdesc.off_ple_conv          = off_ple_conv;
    sdesc.off_idx_k_raw         = off_idx_raw;
    sdesc.idx_k_raw_layer_bytes = idx_r_bytes;
    sdesc.n_gdn_layers          = 1;
    sdesc.n_qsa_layers          = 1;
    sdesc.max_slots             = kMaxSlots;

    // Fixed-address device buffers (shared across buckets up to B=64)
    qb::Qwen4BatchStepMetaDevice* d_meta = nullptr;
    qb::Qwen4BatchSampleParamsDevice* d_sp = nullptr;
    qb::Qwen4SparsePenaltyEntry* d_pen_ent = nullptr;
    int32_t *d_pen_off = nullptr, *d_pen_up = nullptr, *d_out_tok = nullptr;
    int32_t *d_Qi8 = nullptr, *d_sblks = nullptr, *d_bi = nullptr;
    float *d_Qsc = nullptr, *d_logits = nullptr, *d_logits_init = nullptr, *d_bv = nullptr;
    float *d_decay = nullptr, *d_beta = nullptr, *d_gamma = nullptr;
    float *d_qgam = nullptr, *d_kgam = nullptr, *d_iqn = nullptr, *d_ikn = nullptr;
    __half* d_scores = nullptr;
    __nv_bfloat16 *d_ple_w = nullptr, *d_ple_raw = nullptr, *d_ple_norm = nullptr, *d_X_hc4 = nullptr;
    __nv_bfloat16 *d_gdn_w = nullptr, *d_qkvz = nullptr, *d_gQ = nullptr, *d_gK = nullptr, *d_gV = nullptr, *d_gZ = nullptr, *d_gY = nullptr;
    __nv_bfloat16 *d_QG = nullptr, *d_KV = nullptr, *d_IX = nullptr, *d_qQ = nullptr, *d_qY = nullptr;

    CHECK_CUDA(cudaMalloc(&d_meta, sizeof(qb::Qwen4BatchStepMetaDevice)));
    CHECK_CUDA(cudaMalloc(&d_sp, kMaxSlots * sizeof(qb::Qwen4BatchSampleParamsDevice)));
    CHECK_CUDA(cudaMalloc(&d_pen_ent, kMaxSlots * 4 * sizeof(qb::Qwen4SparsePenaltyEntry)));
    CHECK_CUDA(cudaMalloc(&d_pen_off, (kMaxSlots + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pen_up, kMaxSlots * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_tok, kMaxSlots * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_Qi8, static_cast<size_t>(kMaxSlots) * kIdxH * (kIdxD / 4) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_Qsc, static_cast<size_t>(kMaxSlots) * kIdxH * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scores, static_cast<size_t>(kMaxSlots) * kScoresSt * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_sblks, static_cast<size_t>(kMaxSlots) * kIdxBlocks * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_logits, static_cast<size_t>(kMaxSlots) * kVocab * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_logits_init, static_cast<size_t>(kMaxSlots) * kVocab * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bv, static_cast<size_t>(kMaxSlots) * 64ULL * 64ULL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bi, static_cast<size_t>(kMaxSlots) * 64ULL * 64ULL * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_decay, static_cast<size_t>(kMaxSlots) * kHv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_beta, static_cast<size_t>(kMaxSlots) * kHv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gamma, kD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_qgam, kQsaD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kgam, kQsaD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_iqn, kIdxD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ikn, kIdxD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ple_w, static_cast<size_t>(kPleC) * 4 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ple_raw, static_cast<size_t>(kMaxSlots) * kPleC * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ple_norm, static_cast<size_t>(kMaxSlots) * kPleC * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_X_hc4, static_cast<size_t>(kMaxSlots) * kPleC * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gdn_w, static_cast<size_t>(kCqkv) * 4 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qkvz, static_cast<size_t>(kMaxSlots) * kTotGdn * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gQ, static_cast<size_t>(kMaxSlots) * kCk * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gK, static_cast<size_t>(kMaxSlots) * kCk * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gV, static_cast<size_t>(kMaxSlots) * kCv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gZ, static_cast<size_t>(kMaxSlots) * kCv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gY, static_cast<size_t>(kMaxSlots) * kCv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_QG, static_cast<size_t>(kMaxSlots) * 2 * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_KV, static_cast<size_t>(kMaxSlots) * 2 * kCkv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_IX, static_cast<size_t>(kMaxSlots) * kCix * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qQ, static_cast<size_t>(kMaxSlots) * kCq * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qY, static_cast<size_t>(kMaxSlots) * kCq * sizeof(__nv_bfloat16)));

    const size_t split_bytes = qb::qwen4_batch_qsa_split_scratch_bytes(kMaxSlots, kQsaHqG, 4);
    void* d_split = nullptr;
    CHECK_CUDA(cudaMalloc(&d_split, split_bytes));

    uint32_t rng = 0x6060606u;
    auto upload_rand_bf16 = [&](__nv_bfloat16* dst, size_t n, float sc) {
        std::vector<__nv_bfloat16> h(n);
        for (auto& v : h) v = __float2bfloat16(rand_sym(rng, sc));
        CHECK_CUDA(cudaMemcpy(dst, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    };
    auto upload_rand_f32 = [&](float* dst, size_t n, float lo, float hi) {
        std::vector<float> h(n);
        for (auto& v : h) v = lo + (hi - lo) * rand_uniform(rng);
        CHECK_CUDA(cudaMemcpy(dst, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    };

    upload_rand_bf16(d_ple_w, static_cast<size_t>(kPleC) * 4, 0.3f);
    upload_rand_bf16(d_ple_raw, static_cast<size_t>(kMaxSlots) * kPleC, 0.3f);
    upload_rand_bf16(d_ple_norm, static_cast<size_t>(kMaxSlots) * kPleC, 0.3f);
    upload_rand_bf16(d_gdn_w, static_cast<size_t>(kCqkv) * 4, 0.3f);
    upload_rand_bf16(d_qkvz, static_cast<size_t>(kMaxSlots) * kTotGdn, 0.25f);
    upload_rand_bf16(d_QG, static_cast<size_t>(kMaxSlots) * 2 * kCq, 0.5f);
    upload_rand_bf16(d_KV, static_cast<size_t>(kMaxSlots) * 2 * kCkv, 0.1f);
    upload_rand_bf16(d_IX, static_cast<size_t>(kMaxSlots) * kCix, 0.5f);
    upload_rand_f32(d_decay, static_cast<size_t>(kMaxSlots) * kHv, -0.35f, -0.05f);
    upload_rand_f32(d_beta, static_cast<size_t>(kMaxSlots) * kHv, 0.05f, 0.35f);
    upload_rand_f32(d_gamma, kD, 0.8f, 1.2f);
    upload_rand_f32(d_qgam, kQsaD, 0.8f, 1.2f);
    upload_rand_f32(d_kgam, kQsaD, 0.8f, 1.2f);
    upload_rand_f32(d_iqn, kIdxD, 0.8f, 1.2f);
    upload_rand_f32(d_ikn, kIdxD, 0.8f, 1.2f);
    upload_rand_f32(d_logits_init, static_cast<size_t>(kMaxSlots) * kVocab, -4.0f, 4.0f);

    std::vector<qb::Qwen4BatchSampleParamsDevice> h_sp(kMaxSlots);
    std::vector<qb::Qwen4SparsePenaltyEntry> h_pent(kMaxSlots * 4);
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
    CHECK_CUDA(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(qb::Qwen4BatchSampleParamsDevice), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pen_ent, h_pent.data(), h_pent.size() * sizeof(qb::Qwen4SparsePenaltyEntry), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pen_off, h_poff.data(), h_poff.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pen_up, h_pup.data(), h_pup.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    const int buckets[] = {2, 8, 16, 32, 64};
    const int canary_slot = kMaxSlots - 1;
    const size_t page_bytes = pool.stats().page_stride_bytes;

    for (int B : buckets) {
        // Capture ONE bucketed CUDA Graph for size B (never includes canary_slot!)
        qb::Qwen4BatchStepMetaDevice init_meta{};
        for (int r = 0; r < B; ++r) {
            init_meta.row_to_slot[r]  = -1;
            init_meta.row_pos[r]      = 0;
            init_meta.emit_slot_id[r] = -1;
            init_meta.emit_pos[r]     = 0;
        }
        init_meta.n_rows = B;
        init_meta.n_emit = B;
        CHECK_CUDA(cudaMemcpyAsync(d_meta, &init_meta, sizeof(init_meta), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        qb::Qwen4BatchSparsePenalties pen{d_pen_ent, d_pen_off, d_pen_up};

        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        qb::launch_qwen4_batch_ple_dilated_conv_decode(
            d_ple_raw, d_ple_norm, sdesc, d_ple_w, d_X_hc4, d_meta->row_to_slot, B, kPleC, 3, stream);
        qb::launch_qwen4_batch_gdn_conv_silu_l2norm_decode(
            d_qkvz, sdesc, 0, d_gdn_w, d_gQ, d_gK, d_gV, d_gZ, d_meta->row_to_slot, B, kHk, kHv, kEps, stream);
        qb::launch_qwen4_batch_gdn_decode_step(
            sdesc, 0, d_gQ, d_gK, d_gV, d_gZ, d_decay, d_beta, d_gamma, d_gY,
            d_meta->row_to_slot, B, kHk, kHv, true, false, kEps, stream);
        qb::launch_qwen4_batch_qsa_norm_rope_scatter(
            d_QG, d_KV, d_qQ, d_qgam, d_kgam, kv_desc, 0,
            d_meta->row_to_slot, d_meta->row_pos, B, kQsaHqG, kQsaHkvG, qb::QWEN4_KV_K8V8, kRopeTheta, kEps, stream);
        qb::launch_qwen4_batch_qsa_idx_q_norm_rope(
            d_IX, d_iqn, d_meta->row_to_slot, d_meta->row_pos, d_Qi8, d_Qsc, B, kIdxH, kIdxD, kRopeTheta, kEps, stream);
        qb::launch_qwen4_batch_qsa_idx_k_pack_decode(
            d_IX, d_ikn, sdesc, kv_desc, 0, d_meta->row_to_slot, d_meta->row_pos, B, kIdxH, kIdxD, kRopeTheta, kEps, stream);
        qb::launch_qwen4_batch_qsa_idx_score_paged(
            d_Qi8, d_Qsc, kv_desc, 0, d_meta->row_to_slot, d_meta->row_pos, d_scores,
            B, kScoresSt, kIdxBudget, kIdxH, kIdxD, stream);
        qb::launch_qwen4_batch_qsa_idx_topk(
            d_scores, d_meta->row_to_slot, d_meta->row_pos, d_sblks, B, kScoresSt, kIdxBlocks, kIdxBudget, stream);
        qb::launch_qwen4_batch_qsa_decode(
            d_qQ, d_QG + kCq, 2 * kCq, kv_desc, 0,
            d_meta->row_to_slot, d_meta->row_pos, d_sblks, kIdxBlocks,
            d_split, split_bytes, 4, d_qY, B, kQsaHqG, kQsaHkvG, qb::QWEN4_KV_K8V8, false, stream);
        qb::launch_qwen4_batch_apply_sparse_penalties(d_logits, d_sp, d_meta->emit_slot_id, pen, B, kVocab, stream);
        qb::launch_qwen4_batch_sample(
            d_logits, d_bv, d_bi, d_sp, d_meta->emit_pos, d_meta->emit_slot_id, d_out_tok, nullptr, B, kVocab, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Run TWO identical 10-step replay passes with changing row_to_slot, row_pos & dummy -1 rows!
        std::vector<uint16_t> pass_x[2], pass_gy[2], pass_qy[2];
        std::vector<int32_t>  pass_tok[2];
        std::vector<uint8_t>  canary_slab_before(slot_bytes), canary_kv_before(page_bytes);

        for (int pass = 0; pass < 2; ++pass) {
            // Reset all slots to deterministic initial zero state + canary pattern on canary_slot
            for (int s = 0; s < kMaxSlots; ++s) {
                CHECK_CUDA(cudaMemsetAsync(slot_ptrs[s], (s == canary_slot) ? 0x6B : 0x00, slot_bytes, stream));
            }
            const auto canary_bt = pool.slot_block_table_copy(canary_slot);
            CHECK_CUDA(cudaMemsetAsync(kv_desc.pool_base + static_cast<size_t>(canary_bt[0]) * page_bytes,
                                       0x6B, page_bytes, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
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
                qb::Qwen4BatchStepMetaDevice m{};
                const int active_cnt = std::min(canary_slot, std::max(1, B - (rep % std::max(2, B / 2))));
                for (int r = 0; r < B; ++r) {
                    if (r < active_cnt) {
                        // Rotate slot assignments within [0 .. canary_slot-1] cleanly (unique per step!)
                        const int s = (r + rep * 3) % (canary_slot);
                        m.row_to_slot[r]  = s;
                        m.row_pos[r]      = rep; // 0..9 within page 0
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

                CHECK_CUDA(cudaMemcpyAsync(d_meta, &m, sizeof(m), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_X_hc4, 0, static_cast<size_t>(B) * kPleC * sizeof(__nv_bfloat16), stream));
                CHECK_CUDA(cudaMemcpyAsync(d_logits, d_logits_init, static_cast<size_t>(B) * kVocab * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                CHECK_CUDA(cudaGraphLaunch(exec, stream));

                CHECK_CUDA(cudaMemcpyAsync(pass_x[pass].data() + static_cast<size_t>(rep) * B * kPleC,
                                           d_X_hc4, static_cast<size_t>(B) * kPleC * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(pass_gy[pass].data() + static_cast<size_t>(rep) * B * kCv,
                                           d_gY, static_cast<size_t>(B) * kCv * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(pass_qy[pass].data() + static_cast<size_t>(rep) * B * kCq,
                                           d_qY, static_cast<size_t>(B) * kCq * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(pass_tok[pass].data() + static_cast<size_t>(rep) * B,
                                           d_out_tok, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));

            // Canary slot must remain 100% untouched after all 10 graph replays!
            std::vector<uint8_t> canary_slab_after(slot_bytes), canary_kv_after(page_bytes);
            CHECK_CUDA(cudaMemcpy(canary_slab_after.data(), slot_ptrs[canary_slot], slot_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(canary_kv_after.data(),
                                  kv_desc.pool_base + static_cast<size_t>(canary_bt[0]) * page_bytes,
                                  page_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(canary_slab_before, canary_slab_after) == 0,
                  "Graph B=%d pass=%d mutated canary slab!", B, pass);
            CHECK(count_byte_diffs(canary_kv_before, canary_kv_after) == 0,
                  "Graph B=%d pass=%d mutated canary KV page!", B, pass);
        }

        // Assert 0 bit diffs across ALL 10 replays between Pass 0 and Pass 1!
        CHECK(pass_x[0] == pass_x[1],   "Graph B=%d PLE X_hc4 non-deterministic across 10x replays!", B);
        CHECK(pass_gy[0] == pass_gy[1], "Graph B=%d GDN Y non-deterministic across 10x replays!", B);
        CHECK(pass_qy[0] == pass_qy[1], "Graph B=%d QSA Y non-deterministic across 10x replays!", B);
        CHECK(pass_tok[0] == pass_tok[1], "Graph B=%d sampled tokens non-deterministic across 10x replays!", B);

        // Verify dummy rows always emitted -1
        for (int rep = 0; rep < kReplays; ++rep) {
            const int active_cnt = std::min(canary_slot, std::max(1, B - (rep % std::max(2, B / 2))));
            for (int r = active_cnt; r < B; ++r) {
                CHECK(pass_tok[0][static_cast<size_t>(rep) * B + r] == -1,
                      "Graph B=%d rep=%d dummy row %d did not emit -1", B, rep, r);
            }
        }

        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        std::printf("  [PASS] CUDA Graph bucket B=%2d (10x replays x 2 passes, rotating slots & dummy -1): diff_bits=0 canary=0B\n", B);
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaFree(d_meta));
    CHECK_CUDA(cudaFree(d_sp));
    CHECK_CUDA(cudaFree(d_pen_ent));
    CHECK_CUDA(cudaFree(d_pen_off));
    CHECK_CUDA(cudaFree(d_pen_up));
    CHECK_CUDA(cudaFree(d_out_tok));
    CHECK_CUDA(cudaFree(d_Qi8));
    CHECK_CUDA(cudaFree(d_Qsc));
    CHECK_CUDA(cudaFree(d_scores));
    CHECK_CUDA(cudaFree(d_sblks));
    CHECK_CUDA(cudaFree(d_logits));
    CHECK_CUDA(cudaFree(d_logits_init));
    CHECK_CUDA(cudaFree(d_bv));
    CHECK_CUDA(cudaFree(d_bi));
    CHECK_CUDA(cudaFree(d_decay));
    CHECK_CUDA(cudaFree(d_beta));
    CHECK_CUDA(cudaFree(d_gamma));
    CHECK_CUDA(cudaFree(d_qgam));
    CHECK_CUDA(cudaFree(d_kgam));
    CHECK_CUDA(cudaFree(d_iqn));
    CHECK_CUDA(cudaFree(d_ikn));
    CHECK_CUDA(cudaFree(d_ple_w));
    CHECK_CUDA(cudaFree(d_ple_raw));
    CHECK_CUDA(cudaFree(d_ple_norm));
    CHECK_CUDA(cudaFree(d_X_hc4));
    CHECK_CUDA(cudaFree(d_gdn_w));
    CHECK_CUDA(cudaFree(d_qkvz));
    CHECK_CUDA(cudaFree(d_gQ));
    CHECK_CUDA(cudaFree(d_gK));
    CHECK_CUDA(cudaFree(d_gV));
    CHECK_CUDA(cudaFree(d_gZ));
    CHECK_CUDA(cudaFree(d_gY));
    CHECK_CUDA(cudaFree(d_QG));
    CHECK_CUDA(cudaFree(d_KV));
    CHECK_CUDA(cudaFree(d_IX));
    CHECK_CUDA(cudaFree(d_qQ));
    CHECK_CUDA(cudaFree(d_qY));
    CHECK_CUDA(cudaFree(d_split));

    for (int s = 0; s < kMaxSlots; ++s) {
        pool.release_slot_pages(s, 0, false);
        slab.release_slot(s);
    }
    pool.evict_all_prefix_cache();
    CHECK(pool.trim_unused_vmm_tail(), "Graph pool trim failed");
    CHECK(slab.trim_unused_tail(), "Graph slab trim failed");
    CHECK(pool.stats().active_pages == 0 && slab.stats().active_slots == 0,
          "Graph teardown leak: active_pages=%d active_slots=%d",
          pool.stats().active_pages, slab.stats().active_slots);
}

// ============================================================================
// SUITE 7 — Qwen4 MoE Bit-Exact Determinism & Slot-Permutation Invariance
//   Covers all 3 PR #38 root causes at real Qwen4-35B geometry (H=2048, I=512, E=256, K in {4,6,8}):
//     7A (RC-3): BF16-TC MoE decode (T=4, 8, 16) — 5x replays + row permutation + cross-batch invariance
//     7B (RC-2): MXF4-N16 MoE decode/short-prefill (T=24, 60; w5b5 cpasync/splitm AND direct persist170) —
//                FP32 OutSlots 0-ULP exact accumulation vs CPU FP32 ref + 5x replays + row permutation
//     7C (RC-1): TC Prefill MoE (T=104 BM64, T=512 BM128 1T, T=1152 H-striped BM128 1T for K=4,6,8) —
//                5x replays + row permutation + 0-ULP parity between H-striped & non-striped reduce
// ============================================================================
static void run_suite7_moe_determinism() {
    std::printf("\n=== [SUITE 7] Qwen4 MoE Determinism & Slot-Permutation Invariance (RC-1/2/3) ===\n");
    constexpr int H = 2048;
    constexpr int I = 512;
    constexpr int E = 256;
    constexpr int K = 8;
    constexpr int kMaxT = 1152;
    constexpr int kReplays = 5;

    uint32_t rng = 0x517A9E3Du;

    // Allocate & initialize synthetic Qwen4-35B NVFP4 MoE expert weights + router + shared gate
    const size_t gu_q4_n = static_cast<size_t>(E) * I * (H / 16);
    const size_t gu_s1_n = static_cast<size_t>(E) * I * (H / 16);
    const size_t dn_q4_n = static_cast<size_t>(E) * H * (I / 16);
    const size_t dn_s1_n = static_cast<size_t>(E) * H * (I / 16);

    std::vector<uint64_t> h_wg_q4(gu_q4_n), h_wu_q4(gu_q4_n), h_wd_q4(dn_q4_n);
    std::vector<uint8_t>  h_wg_s1(gu_s1_n), h_wu_s1(gu_s1_n), h_wd_s1(dn_s1_n);
    std::vector<float>    h_wg_s2(E), h_wu_s2(E), h_wd_s2(E);
    std::vector<__nv_bfloat16> h_w_gate(static_cast<size_t>(E) * H), h_w_sh_gate(H);

    // Valid FP8 E4M3 scale byte in [0.0625..0.5] (0x20..0x38) and random NVFP4 nibbles
    auto gen_q4 = [&](std::vector<uint64_t>& dst) {
        for (auto& v : dst) {
            uint64_t lo = static_cast<uint64_t>(xorshift32(rng));
            uint64_t hi = static_cast<uint64_t>(xorshift32(rng));
            v = lo | (hi << 32);
        }
    };
    auto gen_s1 = [&](std::vector<uint8_t>& dst) {
        for (auto& v : dst) v = static_cast<uint8_t>(0x24u + (xorshift32(rng) & 0x0Fu));
    };
    gen_q4(h_wg_q4); gen_q4(h_wu_q4); gen_q4(h_wd_q4);
    gen_s1(h_wg_s1); gen_s1(h_wu_s1); gen_s1(h_wd_s1);
    for (int e = 0; e < E; ++e) {
        h_wg_s2[e] = 0.015f + 0.01f * rand_uniform(rng);
        h_wu_s2[e] = 0.015f + 0.01f * rand_uniform(rng);
        h_wd_s2[e] = 0.015f + 0.01f * rand_uniform(rng);
    }
    for (auto& v : h_w_gate)    v = __float2bfloat16(rand_sym(rng, 0.25f));
    for (auto& v : h_w_sh_gate) v = __float2bfloat16(rand_sym(rng, 0.15f));

    uint64_t *d_wg_q4 = nullptr, *d_wu_q4 = nullptr, *d_wd_q4 = nullptr;
    uint8_t  *d_wg_s1 = nullptr, *d_wu_s1 = nullptr, *d_wd_s1 = nullptr;
    float    *d_wg_s2 = nullptr, *d_wu_s2 = nullptr, *d_wd_s2 = nullptr;
    __nv_bfloat16 *d_w_gate = nullptr, *d_w_sh_gate = nullptr;
    CHECK_CUDA(cudaMalloc(&d_wg_q4, gu_q4_n * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_wu_q4, gu_q4_n * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_wd_q4, dn_q4_n * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_wg_s1, gu_s1_n * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_wu_s1, gu_s1_n * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_wd_s1, dn_s1_n * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_wg_s2, E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wu_s2, E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wd_s2, E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_w_gate, h_w_gate.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_w_sh_gate, H * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMemcpy(d_wg_q4, h_wg_q4.data(), gu_q4_n * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wu_q4, h_wu_q4.data(), gu_q4_n * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wd_q4, h_wd_q4.data(), dn_q4_n * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wg_s1, h_wg_s1.data(), gu_s1_n * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wu_s1, h_wu_s1.data(), gu_s1_n * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wd_s1, h_wd_s1.data(), dn_s1_n * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wg_s2, h_wg_s2.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wu_s2, h_wu_s2.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wd_s2, h_wd_s2.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w_gate, h_w_gate.data(), h_w_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w_sh_gate, h_w_sh_gate.data(), H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Master inputs for up to kMaxT tokens
    std::vector<__nv_bfloat16> h_X_master(static_cast<size_t>(kMaxT) * H);
    std::vector<__nv_bfloat16> h_Sh_master(static_cast<size_t>(kMaxT) * H);
    std::vector<float>         h_Inj_master(static_cast<size_t>(kMaxT) * 4);
    std::vector<__nv_bfloat16> h_Xhc_master(static_cast<size_t>(kMaxT) * 4 * H);
    for (auto& v : h_X_master)   v = __float2bfloat16(rand_sym(rng, 0.55f));
    for (auto& v : h_Sh_master)  v = __float2bfloat16(rand_sym(rng, 0.30f));
    for (auto& v : h_Inj_master) v = rand_sym(rng, 1.0f);
    for (auto& v : h_Xhc_master) v = __float2bfloat16(rand_sym(rng, 0.40f));

    __nv_bfloat16 *d_X = nullptr, *d_Sh = nullptr, *d_Xhc = nullptr, *d_OutSlots = nullptr, *d_Ybf16 = nullptr;
    float *d_Inj = nullptr;
    CHECK_CUDA(cudaMalloc(&d_X,        static_cast<size_t>(kMaxT) * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Sh,       static_cast<size_t>(kMaxT) * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Xhc,      static_cast<size_t>(kMaxT) * 4 * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_OutSlots, static_cast<size_t>(kMaxT) * K * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Ybf16,    static_cast<size_t>(kMaxT) * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Inj,      static_cast<size_t>(kMaxT) * 4 * sizeof(float)));

    auto make_perm = [](int T, int stride, int shift) {
        std::vector<int> p(T);
        for (int i = 0; i < T; ++i) p[i] = (i * stride + shift) % T;
        return p;
    };
    auto upload_permuted = [&](const std::vector<int>& perm, int src_base) {
        const int T = static_cast<int>(perm.size());
        std::vector<__nv_bfloat16> x(static_cast<size_t>(T) * H), sh(static_cast<size_t>(T) * H);
        std::vector<float> inj(static_cast<size_t>(T) * 4);
        std::vector<__nv_bfloat16> xhc(static_cast<size_t>(T) * 4 * H);
        for (int i = 0; i < T; ++i) {
            const int s = src_base + perm[i];
            std::memcpy(x.data()   + static_cast<size_t>(i) * H,     h_X_master.data()   + static_cast<size_t>(s) * H,     H * sizeof(__nv_bfloat16));
            std::memcpy(sh.data()  + static_cast<size_t>(i) * H,     h_Sh_master.data()  + static_cast<size_t>(s) * H,     H * sizeof(__nv_bfloat16));
            std::memcpy(inj.data() + static_cast<size_t>(i) * 4,     h_Inj_master.data() + static_cast<size_t>(s) * 4,     4 * sizeof(float));
            std::memcpy(xhc.data() + static_cast<size_t>(i) * 4 * H, h_Xhc_master.data() + static_cast<size_t>(s) * 4 * H, 4 * H * sizeof(__nv_bfloat16));
        }
        CHECK_CUDA(cudaMemcpy(d_X,   x.data(),   x.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Sh,  sh.data(),  sh.size()  * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Inj, inj.data(), inj.size() * sizeof(float),         cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Xhc, xhc.data(), xhc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    };

    // --- 7A (RC-3): BF16-TC MoE Decode (T in {4, 8, 16}) ---
    {
        const size_t ws_bytes = solo::moe_bf16tc_workspace_bytes(E, I);
        uint8_t* d_ws_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ws_buf, ws_bytes));
        solo::MoeBf16TcWorkspace ws = solo::make_moe_bf16tc_workspace(d_ws_buf, E, I);
        CHECK_CUDA(solo::init_moe_bf16tc_workspace(ws));

        const int ts[] = {4, 8, 16};
        std::vector<__nv_bfloat16> tok0_t4_out(4 * H), tok0_t8_out(4 * H);

        for (int T : ts) {
            std::vector<int> id_perm(T);
            std::iota(id_perm.begin(), id_perm.end(), 0);
            std::vector<int> shuf_perm = make_perm(T, 5, 3); // gcd(5, 4/8/16) == 1

            std::vector<__nv_bfloat16> ref_out(static_cast<size_t>(T) * 4 * H);
            for (int rep = 0; rep < kReplays; ++rep) {
                upload_permuted(id_perm, 0);
                solo::launch_moe_nvfp4_bf16tc_decode(
                    d_X, d_w_gate, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                    d_wd_q4, d_wd_s1, d_wd_s2, d_Sh, d_w_sh_gate, d_Inj, d_Xhc, ws, T, K, H, I, E);
                CHECK_CUDA(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> got(static_cast<size_t>(T) * 4 * H);
                CHECK_CUDA(cudaMemcpy(got.data(), d_Xhc, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                if (rep == 0) {
                    ref_out = got;
                } else {
                    const DiffMetrics dm = compare_bf16(got.data(), ref_out.data(), got.size());
                    CHECK(dm.diff_bits == 0 && dm.n_nan_inf == 0,
                          "RC-3 BF16-TC T=%d replay %d non-deterministic: diff_bits=%zu max_abs=%.3e",
                          T, rep, dm.diff_bits, dm.max_abs);
                }
            }

            // Permuted slot order MUST produce bit-identical output per token!
            upload_permuted(shuf_perm, 0);
            solo::launch_moe_nvfp4_bf16tc_decode(
                d_X, d_w_gate, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                d_wd_q4, d_wd_s1, d_wd_s2, d_Sh, d_w_sh_gate, d_Inj, d_Xhc, ws, T, K, H, I, E);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> shuf_out(static_cast<size_t>(T) * 4 * H);
            CHECK_CUDA(cudaMemcpy(shuf_out.data(), d_Xhc, shuf_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            for (int i = 0; i < T; ++i) {
                const int orig_idx = shuf_perm[i];
                const DiffMetrics dm = compare_bf16(
                    shuf_out.data() + static_cast<size_t>(i) * 4 * H,
                    ref_out.data()  + static_cast<size_t>(orig_idx) * 4 * H,
                    4 * H);
                CHECK(dm.diff_bits == 0 && dm.n_nan_inf == 0,
                      "RC-3 BF16-TC T=%d slot-permutation mismatch row %d (orig %d): diff_bits=%zu max_abs=%.3e",
                      T, i, orig_idx, dm.diff_bits, dm.max_abs);
            }

            if (T == 4) {
                std::memcpy(tok0_t4_out.data(), ref_out.data(), 4 * H * sizeof(__nv_bfloat16));
            }
            if (T == 8) {
                // Place token 0 at slot 5 with completely different co-batched neighbors (tokens 40..46)!
                std::vector<int> cross_perm = {40, 41, 42, 43, 44, 0, 45, 46};
                upload_permuted(cross_perm, 0);
                solo::launch_moe_nvfp4_bf16tc_decode(
                    d_X, d_w_gate, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                    d_wd_q4, d_wd_s1, d_wd_s2, d_Sh, d_w_sh_gate, d_Inj, d_Xhc, ws, 8, K, H, I, E);
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaMemcpy(tok0_t8_out.data(), d_Xhc + static_cast<size_t>(5) * 4 * H,
                                      4 * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                const DiffMetrics dm = compare_bf16(tok0_t8_out.data(), tok0_t4_out.data(), 4 * H);
                CHECK(dm.diff_bits == 0 && dm.n_nan_inf == 0,
                      "RC-3 BF16-TC cross-batch (T=4 slot0 vs T=8 slot5 diff neighbors) mismatch: diff_bits=%zu max_abs=%.3e",
                      dm.diff_bits, dm.max_abs);
            }
            std::printf("  [PASS] 7A (RC-3) BF16-TC MoE decode T=%2d (5x replay + slot-perm%s): diff_bits=0\n",
                        T, (T == 8) ? " + cross-batch T4!=T8 neighbors" : "");
        }
        CHECK_CUDA(cudaFree(d_ws_buf));
    }

    // Shared router buffers for 7B & 7C
    float   *d_rlogits = nullptr, *d_raw_w = nullptr, *d_tok_w = nullptr;
    int32_t *d_raw_e = nullptr, *d_U_act = nullptr, *d_act_exp = nullptr;
    int32_t *d_tok_off = nullptr, *d_tok_ids = nullptr, *d_slot_map = nullptr;
    int32_t *d_exp_cnt = nullptr, *d_exp_cur = nullptr;
    const int kMaxSlots = kMaxT * K;
    CHECK_CUDA(cudaMalloc(&d_rlogits,  static_cast<size_t>(kMaxT) * E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_raw_e,    static_cast<size_t>(kMaxSlots) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_raw_w,    static_cast<size_t>(kMaxSlots) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_U_act,    sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_act_exp,  static_cast<size_t>(E) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tok_off,  static_cast<size_t>(E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tok_ids,  static_cast<size_t>(kMaxSlots) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tok_w,    static_cast<size_t>(kMaxSlots) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_slot_map, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_exp_cnt,  static_cast<size_t>(E) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_exp_cur,  static_cast<size_t>(E) * sizeof(int32_t)));

    // --- 7B (RC-2): MXF4-N16 MoE Decode/Short-Prefill (T=24 & T=60 w5b5 + direct persist170, FP32 OutSlots) ---
    {
        constexpr int kDecMaxT = 64;
        constexpr int kDecMaxM = kDecMaxT * K;
        solo::MoeMxf4DecodeWorkspace dws{};
        CHECK_CUDA(cudaMalloc(&dws.x_q4_hi, static_cast<size_t>(kDecMaxT) * (H >> 3) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&dws.x_s1_hi, static_cast<size_t>(kDecMaxT) * (H >> 4) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&dws.x_q4_lo, static_cast<size_t>(kDecMaxT) * (H >> 3) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&dws.x_s1_lo, static_cast<size_t>(kDecMaxT) * (H >> 4) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&dws.m_q4_hi, static_cast<size_t>(kDecMaxM) * (I >> 3) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&dws.m_s1_hi, static_cast<size_t>(kDecMaxM) * (I >> 4) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&dws.m_q4_lo, static_cast<size_t>(kDecMaxM) * (I >> 3) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&dws.m_s1_lo, static_cast<size_t>(kDecMaxM) * (I >> 4) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&dws.y_f32,   static_cast<size_t>(kDecMaxT) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dws.d_sync,  8 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(dws.d_sync, 0, 8 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&dws.tile_exp,   320 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dws.tile_m_off, 320 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dws.tile_m_len, 320 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dws.d_n_tiles,  sizeof(int32_t)));

        float* d_OutSlots_f32 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_OutSlots_f32, static_cast<size_t>(kDecMaxM) * H * sizeof(float)));

        struct DecCase {
            int T;
            int K_cur;
            int grid_override; // 0 = w5b5 (cpasync / cpasync_splitm), >0 = direct persist170_kernel!
            const char* label;
        };
        const DecCase cases[] = {
            {24, 8,  0, "w5b5-splitm/cpasync"},
            {60, 8,  0, "w5b5-cpasync"},
            {24, 6,  0, "w5b5-K6"},
            {24, 4,  0, "w5b5-K4"},
            {24, 8, 16, "persist170-direct"},
        };

        for (const auto& dc : cases) {
            const int T = dc.T;
            const int K_cur = dc.K_cur;
            std::vector<int> id_perm(T);
            std::iota(id_perm.begin(), id_perm.end(), 0);
            std::vector<int> shuf_perm = make_perm(T, 7, 11); // gcd(7, 24)=1, gcd(7, 60)=1

            auto run_once = [&](const std::vector<int>& perm,
                                std::vector<__nv_bfloat16>& out_hc,
                                std::vector<float>& out_y_f32,
                                std::vector<__nv_bfloat16>& out_y_bf16,
                                bool verify_cpu_ref) {
                upload_permuted(perm, 0);
                bool wrote_splitm = false;
                solo::MoeSplitMTileTable stbl = dws.splitm_table();
                if (T <= 32) {
                    solo::launch_router_topk_sort(
                        d_X, d_w_gate, d_rlogits, d_raw_e, d_raw_w, d_U_act, d_act_exp,
                        d_tok_off, d_tok_ids, d_tok_w, d_slot_map, T, H, E, K_cur, nullptr, false, nullptr,
                        &stbl, &wrote_splitm);
                } else {
                    solo::launch_router_topk_prefill(
                        d_X, d_w_gate, d_rlogits, d_raw_e, d_raw_w, d_exp_cnt, d_exp_cur,
                        d_U_act, d_act_exp, d_tok_off, d_tok_ids, d_tok_w, d_slot_map, T, H, E, K_cur);
                }
                const int U_grid = std::min(T * K_cur, E);
                const int splitm_gy = std::min(T * K_cur, U_grid + std::max(0, (T * K_cur - U_grid) / 16));
                solo::launch_moe_nvfp4_mxf4_n16_persist170<true>(
                    d_X, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                    d_wd_q4, d_wd_s1, d_wd_s2, d_act_exp, d_tok_off, d_tok_ids, d_tok_w,
                    dws, nullptr, T, U_grid, H, I, nullptr, d_U_act, dc.grid_override,
                    /*skip_f32_to_bf16=*/true, wrote_splitm, splitm_gy,
                    /*skip_zero_y=*/true, /*self_zero_y=*/false, /*write_out_slots=*/true, d_OutSlots_f32);
                solo::launch_moe_deterministic_reduce_f32_to_f32(d_OutSlots_f32, d_slot_map, dws.y_f32, T, K_cur, H);
                solo::launch_moe_deterministic_reduce_f32_to_bf16(d_OutSlots_f32, d_slot_map, d_Ybf16, T, K_cur, H);
                solo::moe_f32_shared_hc_wb_kernel<false><<<dim3(T, 4), 128>>>(
                    dws.y_f32, d_Sh, d_X, d_w_sh_gate, d_Inj, d_Xhc, T, H);
                CHECK_CUDA(cudaDeviceSynchronize());

                out_hc.resize(static_cast<size_t>(T) * 4 * H);
                out_y_f32.resize(static_cast<size_t>(T) * H);
                out_y_bf16.resize(static_cast<size_t>(T) * H);
                CHECK_CUDA(cudaMemcpy(out_hc.data(),     d_Xhc,     out_hc.size()     * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(out_y_f32.data(),  dws.y_f32, out_y_f32.size()  * sizeof(float),         cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(out_y_bf16.data(), d_Ybf16,   out_y_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                if (verify_cpu_ref) {
                    std::vector<float> h_slots_f32(static_cast<size_t>(T) * K_cur * H);
                    std::vector<int32_t> h_smap(static_cast<size_t>(T) * K_cur);
                    CHECK_CUDA(cudaMemcpy(h_slots_f32.data(), d_OutSlots_f32, h_slots_f32.size() * sizeof(float),   cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(h_smap.data(),      d_slot_map,     h_smap.size()      * sizeof(int32_t), cudaMemcpyDeviceToHost));

                    std::vector<float> cpu_f32(static_cast<size_t>(T) * H);
                    std::vector<__nv_bfloat16> cpu_bf16(static_cast<size_t>(T) * H);
                    size_t nonzero_sub_bf16 = 0;
                    for (int t = 0; t < T; ++t) {
                        for (int h = 0; h < H; ++h) {
                            float acc = 0.0f;
                            for (int k = 0; k < K_cur; ++k) {
                                const int sl = h_smap[static_cast<size_t>(t) * K_cur + k];
                                const float v = h_slots_f32[static_cast<size_t>(sl) * H + h];
                                if (k == 0 && (f32_bits(v) & 0xFFFFu) != 0u) ++nonzero_sub_bf16;
                                acc = (k == 0) ? v : (acc + v);
                            }
                            cpu_f32[static_cast<size_t>(t) * H + h]  = acc;
                            cpu_bf16[static_cast<size_t>(t) * H + h] = __float2bfloat16_rn(acc);
                        }
                    }
                    // Prove OutSlots_f32 actually retains full FP32 mantissa bits (no BF16 pre-rounding!)
                    CHECK(nonzero_sub_bf16 > static_cast<size_t>(T * H) / 2,
                          "RC-2 %s T=%d K=%d OutSlots_f32 appears BF16-rounded! nonzero_low16=%zu",
                          dc.label, T, K_cur, nonzero_sub_bf16);
                    const DiffMetrics df = compare_f32(out_y_f32.data(), cpu_f32.data(), cpu_f32.size());
                    const DiffMetrics db = compare_bf16(out_y_bf16.data(), cpu_bf16.data(), cpu_bf16.size());
                    CHECK(df.diff_bits == 0 && df.n_nan_inf == 0 && db.diff_bits == 0 && db.n_nan_inf == 0,
                          "RC-2 %s T=%d K=%d GPU vs CPU FP32 ref mismatch: f32_bits=%zu (max=%.3e) bf16_bits=%zu",
                          dc.label, T, K_cur, df.diff_bits, df.max_abs, db.diff_bits);
                }
            };

            std::vector<__nv_bfloat16> ref_hc, ref_bf16;
            std::vector<float> ref_f32;
            for (int rep = 0; rep < kReplays; ++rep) {
                std::vector<__nv_bfloat16> got_hc, got_bf16;
                std::vector<float> got_f32;
                run_once(id_perm, got_hc, got_f32, got_bf16, /*verify_cpu_ref=*/(rep == 0));
                if (rep == 0) {
                    ref_hc   = got_hc;
                    ref_f32  = got_f32;
                    ref_bf16 = got_bf16;
                } else {
                    const DiffMetrics dm_hc = compare_bf16(got_hc.data(),   ref_hc.data(),   got_hc.size());
                    const DiffMetrics dm_f3 = compare_f32(got_f32.data(),   ref_f32.data(),  got_f32.size());
                    const DiffMetrics dm_bf = compare_bf16(got_bf16.data(), ref_bf16.data(), got_bf16.size());
                    CHECK(dm_hc.diff_bits == 0 && dm_hc.n_nan_inf == 0
                          && dm_f3.diff_bits == 0 && dm_f3.n_nan_inf == 0
                          && dm_bf.diff_bits == 0 && dm_bf.n_nan_inf == 0,
                          "RC-2 %s T=%d K=%d replay %d non-deterministic: hc=%zu f32=%zu bf16=%zu",
                          dc.label, T, K_cur, rep, dm_hc.diff_bits, dm_f3.diff_bits, dm_bf.diff_bits);
                }
            }
            std::vector<__nv_bfloat16> shuf_hc, shuf_bf16;
            std::vector<float> shuf_f32;
            run_once(shuf_perm, shuf_hc, shuf_f32, shuf_bf16, /*verify_cpu_ref=*/false);
            for (int i = 0; i < T; ++i) {
                const int orig_idx = shuf_perm[i];
                const DiffMetrics dm_hc = compare_bf16(
                    shuf_hc.data() + static_cast<size_t>(i) * 4 * H,
                    ref_hc.data()  + static_cast<size_t>(orig_idx) * 4 * H,
                    4 * H);
                const DiffMetrics dm_f3 = compare_f32(
                    shuf_f32.data() + static_cast<size_t>(i) * H,
                    ref_f32.data()  + static_cast<size_t>(orig_idx) * H,
                    H);
                CHECK(dm_hc.diff_bits == 0 && dm_hc.n_nan_inf == 0 && dm_f3.diff_bits == 0 && dm_f3.n_nan_inf == 0,
                      "RC-2 %s T=%d K=%d slot-perm mismatch row %d (orig %d): hc=%zu f32=%zu",
                      dc.label, T, K_cur, i, orig_idx, dm_hc.diff_bits, dm_f3.diff_bits);
            }
            std::printf("  [PASS] 7B (RC-2) MXF4-N16 MoE %-20s T=%2d K=%d (FP32 CPU ref 0-ULP + 5x replay + slot-perm): diff_bits=0\n",
                        dc.label, T, K_cur);
        }

        CHECK_CUDA(cudaFree(d_OutSlots_f32));
        CHECK_CUDA(cudaFree(dws.x_q4_hi));
        CHECK_CUDA(cudaFree(dws.x_s1_hi));
        CHECK_CUDA(cudaFree(dws.x_q4_lo));
        CHECK_CUDA(cudaFree(dws.x_s1_lo));
        CHECK_CUDA(cudaFree(dws.m_q4_hi));
        CHECK_CUDA(cudaFree(dws.m_s1_hi));
        CHECK_CUDA(cudaFree(dws.m_q4_lo));
        CHECK_CUDA(cudaFree(dws.m_s1_lo));
        CHECK_CUDA(cudaFree(dws.y_f32));
        CHECK_CUDA(cudaFree(dws.d_sync));
        CHECK_CUDA(cudaFree(dws.tile_exp));
        CHECK_CUDA(cudaFree(dws.tile_m_off));
        CHECK_CUDA(cudaFree(dws.tile_m_len));
        CHECK_CUDA(cudaFree(dws.d_n_tiles));
    }

    // --- 7C (RC-1): TC Prefill MoE (T=104 BM64 & T=512 BM128 1T, write_out_slots=true) ---
    {
        solo::MoeTcPrefillWorkspace pws{};
        const int max_tiles = E + (kMaxSlots + 63) / 64 + 16;
        CHECK_CUDA(cudaMalloc(&pws.x_q4_hi,   static_cast<size_t>(kMaxT) * (H >> 3) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&pws.x_s1_hi,   static_cast<size_t>(kMaxT) * (H >> 4) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&pws.x_q4_lo,   static_cast<size_t>(kMaxT) * (H >> 3) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&pws.x_s1_lo,   static_cast<size_t>(kMaxT) * (H >> 4) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&pws.m_q4_hi,   static_cast<size_t>(kMaxSlots) * (I >> 3) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&pws.m_s1_hi,   static_cast<size_t>(kMaxSlots) * (I >> 4) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&pws.m_q4_lo,   static_cast<size_t>(kMaxSlots) * (I >> 3) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&pws.m_s1_lo,   static_cast<size_t>(kMaxSlots) * (I >> 4) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&pws.tiles,     static_cast<size_t>(max_tiles) * sizeof(solo::MoeTcTile)));
        CHECK_CUDA(cudaMalloc(&pws.d_n_tiles, sizeof(int32_t)));

        const int ts[] = {104, 512};
        for (int T : ts) {
            std::vector<int> id_perm(T);
            std::iota(id_perm.begin(), id_perm.end(), 0);
            std::vector<int> shuf_perm = make_perm(T, 9, 17); // gcd(9, 104)=1, gcd(9, 512)=1

            auto run_once = [&](const std::vector<int>& perm,
                                std::vector<__nv_bfloat16>& out_hc,
                                std::vector<__nv_bfloat16>& out_bf16) {
                upload_permuted(perm, 0);
                solo::launch_router_topk_prefill(
                    d_X, d_w_gate, d_rlogits, d_raw_e, d_raw_w, d_exp_cnt, d_exp_cur,
                    d_U_act, d_act_exp, d_tok_off, d_tok_ids, d_tok_w, d_slot_map, T, H, E, K);
                const int M_total = T * K;
                const int U_grid  = std::min(M_total, E);
                if (T >= 512) {
                    solo::launch_moe_nvfp4_tc_prefill_to_bf16_bm128_1t(
                        d_X, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                        d_wd_q4, d_wd_s1, d_wd_s2, d_act_exp, d_tok_off, d_tok_ids, d_tok_w,
                        d_OutSlots, pws, T, M_total, U_grid, H, I, nullptr, d_U_act,
                        true, -1, -1, -1, -1, -1, -1, /*write_out_slots=*/true);
                } else {
                    solo::launch_moe_nvfp4_tc_prefill_to_bf16<true>(
                        d_X, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                        d_wd_q4, d_wd_s1, d_wd_s2, d_act_exp, d_tok_off, d_tok_ids, d_tok_w,
                        d_OutSlots, pws, T, M_total, U_grid, H, I, nullptr, d_U_act,
                        true, /*write_out_slots=*/true);
                }
                solo::launch_moe_deterministic_reduce_bf16(d_OutSlots, d_slot_map, d_Ybf16, T, K, H);
                solo::launch_moe_reduce_shared_hc_wb(
                    d_OutSlots, d_slot_map, d_Sh, d_X, d_w_sh_gate, d_Inj, d_Xhc, T, K, H);
                CHECK_CUDA(cudaDeviceSynchronize());
                out_hc.resize(static_cast<size_t>(T) * 4 * H);
                out_bf16.resize(static_cast<size_t>(T) * H);
                CHECK_CUDA(cudaMemcpy(out_hc.data(),   d_Xhc,   out_hc.size()   * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(out_bf16.data(), d_Ybf16, out_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            };

            std::vector<__nv_bfloat16> ref_hc, ref_bf16;
            for (int rep = 0; rep < kReplays; ++rep) {
                std::vector<__nv_bfloat16> got_hc, got_bf16;
                run_once(id_perm, got_hc, got_bf16);
                if (rep == 0) {
                    ref_hc = got_hc;
                    ref_bf16 = got_bf16;
                } else {
                    const DiffMetrics dm_hc = compare_bf16(got_hc.data(), ref_hc.data(), got_hc.size());
                    const DiffMetrics dm_bf = compare_bf16(got_bf16.data(), ref_bf16.data(), got_bf16.size());
                    CHECK(dm_hc.diff_bits == 0 && dm_hc.n_nan_inf == 0 && dm_bf.diff_bits == 0 && dm_bf.n_nan_inf == 0,
                          "RC-1 TC Prefill T=%d replay %d non-deterministic: hc_bits=%zu bf_bits=%zu",
                          T, rep, dm_hc.diff_bits, dm_bf.diff_bits);
                }
            }
            std::vector<__nv_bfloat16> shuf_hc, shuf_bf16;
            run_once(shuf_perm, shuf_hc, shuf_bf16);
            for (int i = 0; i < T; ++i) {
                const int orig_idx = shuf_perm[i];
                const DiffMetrics dm_hc = compare_bf16(
                    shuf_hc.data() + static_cast<size_t>(i) * 4 * H,
                    ref_hc.data()  + static_cast<size_t>(orig_idx) * 4 * H,
                    4 * H);
                const DiffMetrics dm_bf = compare_bf16(
                    shuf_bf16.data() + static_cast<size_t>(i) * H,
                    ref_bf16.data()  + static_cast<size_t>(orig_idx) * H,
                    H);
                CHECK(dm_hc.diff_bits == 0 && dm_hc.n_nan_inf == 0 && dm_bf.diff_bits == 0 && dm_bf.n_nan_inf == 0,
                      "RC-1 TC Prefill T=%d slot-perm mismatch row %d (orig %d): hc_bits=%zu bf_bits=%zu",
                      T, i, orig_idx, dm_hc.diff_bits, dm_bf.diff_bits);
            }
            std::printf("  [PASS] 7C (RC-1) TC Prefill MoE T=%3d (%s, 5x replay + slot-perm, HC WB & deferred BF16): diff_bits=0\n",
                        T, (T >= 512) ? "BM128 1T" : "BM64 2T");
        }

        // --- 7C-Stripe: H-Striped L2-Resident BM128 1T Prefill (T=1152 > 1024) across K in {4, 6, 8} ---
        // Directly exercises can_stripe + moe_deterministic_reduce_stripe_bf16_kernel<4/6/8> and verifies
        // 0-ULP bit-exact parity vs full non-striped OutSlots + launch_moe_deterministic_reduce_bf16!
        {
            constexpr int T = 1152;
            const int stripe_ks[] = {4, 6, 8};
            __nv_bfloat16* d_Ybf16_ref = nullptr;
            CHECK_CUDA(cudaMalloc(&d_Ybf16_ref, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));

            std::vector<int> id_perm(T);
            std::iota(id_perm.begin(), id_perm.end(), 0);
            std::vector<int> shuf_perm = make_perm(T, 11, 29); // gcd(11, 1152) == 1

            for (int K_cur : stripe_ks) {
                auto run_striped = [&](const std::vector<int>& perm,
                                       std::vector<__nv_bfloat16>& out_bf16,
                                       bool cross_check_unstriped) {
                    upload_permuted(perm, 0);
                    solo::launch_router_topk_prefill(
                        d_X, d_w_gate, d_rlogits, d_raw_e, d_raw_w, d_exp_cnt, d_exp_cur,
                        d_U_act, d_act_exp, d_tok_off, d_tok_ids, d_tok_w, d_slot_map, T, H, E, K_cur);
                    const int M_total = T * K_cur;
                    const int U_grid  = std::min(M_total, E);
                    bool did_stripe = false;
                    solo::launch_moe_nvfp4_tc_prefill_to_bf16_bm128_1t(
                        d_X, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                        d_wd_q4, d_wd_s1, d_wd_s2, d_act_exp, d_tok_off, d_tok_ids, d_tok_w,
                        d_OutSlots, pws, T, M_total, U_grid, H, I, nullptr, d_U_act,
                        true, -1, -1, -1, -1, -1, -1, /*write_out_slots=*/true,
                        d_slot_map, d_Ybf16, K_cur, &did_stripe);
                    CHECK(did_stripe, "7C-Stripe T=%d K=%d did NOT take H-striped path (can_stripe=false)!", T, K_cur);
                    CHECK_CUDA(cudaDeviceSynchronize());
                    out_bf16.resize(static_cast<size_t>(T) * H);
                    CHECK_CUDA(cudaMemcpy(out_bf16.data(), d_Ybf16, out_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                    if (cross_check_unstriped) {
                        bool did_stripe_ref = true;
                        solo::launch_moe_nvfp4_tc_prefill_to_bf16_bm128_1t(
                            d_X, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                            d_wd_q4, d_wd_s1, d_wd_s2, d_act_exp, d_tok_off, d_tok_ids, d_tok_w,
                            d_OutSlots, pws, T, M_total, U_grid, H, I, nullptr, d_U_act,
                            true, -1, -1, -1, -1, -1, -1, /*write_out_slots=*/true,
                            nullptr, nullptr, K_cur, &did_stripe_ref);
                        CHECK(!did_stripe_ref, "7C-Stripe unstriped reference unexpectedly striped!");
                        solo::launch_moe_deterministic_reduce_bf16(d_OutSlots, d_slot_map, d_Ybf16_ref, T, K_cur, H);
                        CHECK_CUDA(cudaDeviceSynchronize());
                        std::vector<__nv_bfloat16> ref_unstriped(static_cast<size_t>(T) * H);
                        CHECK_CUDA(cudaMemcpy(ref_unstriped.data(), d_Ybf16_ref, ref_unstriped.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                        const DiffMetrics dm = compare_bf16(out_bf16.data(), ref_unstriped.data(), out_bf16.size());
                        CHECK(dm.diff_bits == 0 && dm.n_nan_inf == 0,
                              "7C-Stripe T=%d K=%d striped vs unstriped mismatch: diff_bits=%zu max_abs=%.3e",
                              T, K_cur, dm.diff_bits, dm.max_abs);
                    }
                };

                std::vector<__nv_bfloat16> ref_bf16;
                for (int rep = 0; rep < kReplays; ++rep) {
                    std::vector<__nv_bfloat16> got_bf16;
                    run_striped(id_perm, got_bf16, /*cross_check_unstriped=*/(rep == 0));
                    if (rep == 0) {
                        ref_bf16 = got_bf16;
                    } else {
                        const DiffMetrics dm = compare_bf16(got_bf16.data(), ref_bf16.data(), got_bf16.size());
                        CHECK(dm.diff_bits == 0 && dm.n_nan_inf == 0,
                              "7C-Stripe T=%d K=%d replay %d non-deterministic: diff_bits=%zu",
                              T, K_cur, rep, dm.diff_bits);
                    }
                }
                std::vector<__nv_bfloat16> shuf_bf16;
                run_striped(shuf_perm, shuf_bf16, /*cross_check_unstriped=*/false);
                for (int i = 0; i < T; ++i) {
                    const int orig_idx = shuf_perm[i];
                    const DiffMetrics dm = compare_bf16(
                        shuf_bf16.data() + static_cast<size_t>(i) * H,
                        ref_bf16.data()  + static_cast<size_t>(orig_idx) * H,
                        H);
                    CHECK(dm.diff_bits == 0 && dm.n_nan_inf == 0,
                          "7C-Stripe T=%d K=%d slot-perm mismatch row %d (orig %d): diff_bits=%zu",
                          T, K_cur, i, orig_idx, dm.diff_bits);
                }
                std::printf("  [PASS] 7C (RC-1) H-Striped BM128 1T MoE T=%4d K=%d (striped==unstriped 0-ULP + 5x replay + slot-perm): diff_bits=0\n",
                            T, K_cur);
            }
            CHECK_CUDA(cudaFree(d_Ybf16_ref));
        }

        CHECK_CUDA(cudaFree(pws.x_q4_hi));
        CHECK_CUDA(cudaFree(pws.x_s1_hi));
        CHECK_CUDA(cudaFree(pws.x_q4_lo));
        CHECK_CUDA(cudaFree(pws.x_s1_lo));
        CHECK_CUDA(cudaFree(pws.m_q4_hi));
        CHECK_CUDA(cudaFree(pws.m_s1_hi));
        CHECK_CUDA(cudaFree(pws.m_q4_lo));
        CHECK_CUDA(cudaFree(pws.m_s1_lo));
        CHECK_CUDA(cudaFree(pws.tiles));
        CHECK_CUDA(cudaFree(pws.d_n_tiles));
    }

    CHECK_CUDA(cudaFree(d_rlogits));
    CHECK_CUDA(cudaFree(d_raw_e));
    CHECK_CUDA(cudaFree(d_raw_w));
    CHECK_CUDA(cudaFree(d_U_act));
    CHECK_CUDA(cudaFree(d_act_exp));
    CHECK_CUDA(cudaFree(d_tok_off));
    CHECK_CUDA(cudaFree(d_tok_ids));
    CHECK_CUDA(cudaFree(d_tok_w));
    CHECK_CUDA(cudaFree(d_slot_map));
    CHECK_CUDA(cudaFree(d_exp_cnt));
    CHECK_CUDA(cudaFree(d_exp_cur));
    CHECK_CUDA(cudaFree(d_X));
    CHECK_CUDA(cudaFree(d_Sh));
    CHECK_CUDA(cudaFree(d_Xhc));
    CHECK_CUDA(cudaFree(d_OutSlots));
    CHECK_CUDA(cudaFree(d_Ybf16));
    CHECK_CUDA(cudaFree(d_Inj));
    CHECK_CUDA(cudaFree(d_wg_q4));
    CHECK_CUDA(cudaFree(d_wu_q4));
    CHECK_CUDA(cudaFree(d_wd_q4));
    CHECK_CUDA(cudaFree(d_wg_s1));
    CHECK_CUDA(cudaFree(d_wu_s1));
    CHECK_CUDA(cudaFree(d_wd_s1));
    CHECK_CUDA(cudaFree(d_wg_s2));
    CHECK_CUDA(cudaFree(d_wu_s2));
    CHECK_CUDA(cudaFree(d_wd_s2));
    CHECK_CUDA(cudaFree(d_w_gate));
    CHECK_CUDA(cudaFree(d_w_sh_gate));
}

// ============================================================================
// SUITE 8 — Phase 2 D1c (`c=32..64`) Default-ON Batched Kernel Parity Suite
//   Covers all newly introduced default-ON D1c kernels:
//     8A: `quant_bf16_to_mxf4_2t_vec_kernel` + `mxf4_dense_preq_2t_bk256_kernel<32|64>` (SK=1 & SK=8)
//     8B: `fp8_e4m3_tc_b64_sk_kernel<false|true>` (T=32,64; small-N Split-K)
//     8C: `hc_wb_invrms_inj_quant_fp8_b64_kernel` + `hc_down_r32_sk16_preq_fp8_b64_kernel` +
//         `hc_up_mix_fp8_b64_128cta_kernel` (DO_WB={false,true}, T=32,64, H=2048, R=256)
//     8D: `lm_head_int6_g32_y4_prefetch_bk256_b64_kernel<32>` (T=32) &
//         4-warp `lm_head_int6_g32_y4_prefetch_bk128_b64_kernel` (T=64)
//     8E: `router_gemm_tc_small_kernel<64,false>` (0-ULP vs 2x MT=32) &
//         `moe_det_reduce_f32_shared_hc_wb_kernel` (0-ULP vs separate reduce + wb)
//     8F: `moe_mxf4_gu_swiglu_cpasync_t32_kernel` / `moe_mxf4_down_cpasync_t32_kernel` SINGLE_ACC
// ============================================================================
static void run_suite8_d1c_batched_kernels() {
    std::printf("\n=== [SUITE 8] Phase 2 D1c (c=32..64) Batched Kernel Parity Suite ===\n");
    uint32_t rng = 0xD1C20268u;

    // --- 8A: MXF4 Dense PreQ-2T BK=256 (SK=1 & SK=8, T=32 & T=64) vs exact BF16-act reference ---
    {
        struct Shape { int T; int N; int K; const char* tag; };
        const Shape shapes[] = {
            {17, 8192, 2048, "gdn_qkvz_tail17"},
            {31, 8192, 2048, "gdn_qkvz_tail31"},
            {32, 8192, 2048, "gdn_qkvz_like_SK1"},
            {33, 8192, 2048, "gdn_qkvz_tail33"},
            {63, 8192, 2048, "gdn_qkvz_tail63"},
            {64, 8192, 2048, "gdn_qkvz_like_SK1"},
            {17, 2048, 4096, "gdn_out_SK8_t17"},
            {31, 2048, 4096, "gdn_out_SK8_t31"},
            {32, 2048, 4096, "gdn_out_SK8"},
            {33, 2048, 4096, "gdn_out_SK8_t33"},
            {63, 2048, 4096, "gdn_out_SK8_t63"},
            {64, 2048, 4096, "gdn_out_SK8"},
        };
        for (const auto& sh : shapes) {
            const int T = sh.T, N = sh.N, K = sh.K;
            std::vector<__nv_bfloat16> h_X(static_cast<size_t>(T) * K);
            std::vector<uint64_t>      h_Wq4(static_cast<size_t>(N) * (K / 16));
            std::vector<uint8_t>       h_Ws1(static_cast<size_t>(N) * (K / 16));
            const float h_Ws2 = 0.08f;
            for (auto& v : h_X)   v = __float2bfloat16(rand_sym(rng, 1.0f));
            for (auto& v : h_Wq4) v = (static_cast<uint64_t>(xorshift32(rng)) << 32) | xorshift32(rng);
            for (auto& v : h_Ws1) v = static_cast<uint8_t>(0x30u + (xorshift32(rng) & 0x1Fu)); // finite UE4M3

            __nv_bfloat16 *d_X = nullptr, *d_Yref = nullptr, *d_Ygot = nullptr, *d_Yrep = nullptr;
            uint64_t* d_Wq4 = nullptr;
            uint8_t*  d_Ws1 = nullptr;
            float*    d_Ws2 = nullptr;
            float*    d_sk  = nullptr;
            uint32_t* d_ctr = nullptr;
            const size_t sk_elems = 32ULL * 8ULL * 64ULL * 64ULL + 131072ULL; // fits SK=8 + PreQ scratch
            CHECK_CUDA(cudaMalloc(&d_X,    h_X.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Yref, static_cast<size_t>(T) * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Ygot, static_cast<size_t>(T) * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Yrep, static_cast<size_t>(T) * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Wq4,  h_Wq4.size() * sizeof(uint64_t)));
            CHECK_CUDA(cudaMalloc(&d_Ws1,  h_Ws1.size() * sizeof(uint8_t)));
            CHECK_CUDA(cudaMalloc(&d_Ws2,  sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_sk,   sk_elems * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_ctr,  512 * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemset(d_ctr, 0, 512 * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemcpy(d_X,   h_X.data(),   h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_Wq4, h_Wq4.data(), h_Wq4.size() * sizeof(uint64_t),    cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_Ws1, h_Ws1.data(), h_Ws1.size() * sizeof(uint8_t),     cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_Ws2, &h_Ws2,       sizeof(float),                      cudaMemcpyHostToDevice));

            solo::launch_mxf4_dense_linear(
                d_X, d_Wq4, d_Ws1, d_Ws2, d_Yref, T, N, K, nullptr,
                nullptr, nullptr, false, d_sk, d_ctr, /*decode_two_term=*/true, /*canonical=*/false, /*allow_d1c_b64=*/false);
            solo::launch_mxf4_dense_linear(
                d_X, d_Wq4, d_Ws1, d_Ws2, d_Ygot, T, N, K, nullptr,
                nullptr, nullptr, false, d_sk, d_ctr, /*decode_two_term=*/true, /*canonical=*/false, /*allow_d1c_b64=*/true);
            solo::launch_mxf4_dense_linear(
                d_X, d_Wq4, d_Ws1, d_Ws2, d_Yrep, T, N, K, nullptr,
                nullptr, nullptr, false, d_sk, d_ctr, /*decode_two_term=*/true, /*canonical=*/false, /*allow_d1c_b64=*/true);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> ref(static_cast<size_t>(T) * N), got(ref.size()), rep(ref.size());
            CHECK_CUDA(cudaMemcpy(ref.data(), d_Yref, ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data(), d_Ygot, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(rep.data(), d_Yrep, rep.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            const DiffMetrics dm  = compare_bf16(got.data(), ref.data(), ref.size());
            const DiffMetrics dr  = compare_bf16(got.data(), rep.data(), ref.size());
            CHECK(dm.n_nan_inf == 0 && dm.cos_sim >= 0.9995 && dm.rel_l2 <= 0.035 && dr.diff_bits == 0,
                  "8A MXF4 PreQ-2T BK256 %s T=%d failed: cos=%.6f rel_l2=%.5f nan=%d replay_bits=%zu",
                  sh.tag, T, dm.cos_sim, dm.rel_l2, dm.n_nan_inf, dr.diff_bits);
            std::printf("  [PASS] 8A MXF4 PreQ-2T BK256 %-18s T=%2d [%d,%d]: cos=%.6f rel_l2=%.5f replay_bits=0\n",
                        sh.tag, T, N, K, dm.cos_sim, dm.rel_l2);

            CHECK_CUDA(cudaFree(d_X)); CHECK_CUDA(cudaFree(d_Yref)); CHECK_CUDA(cudaFree(d_Ygot)); CHECK_CUDA(cudaFree(d_Yrep));
            CHECK_CUDA(cudaFree(d_Wq4)); CHECK_CUDA(cudaFree(d_Ws1)); CHECK_CUDA(cudaFree(d_Ws2));
            CHECK_CUDA(cudaFree(d_sk)); CHECK_CUDA(cudaFree(d_ctr));
        }
    }

    // --- 8B: FP8 Small-N Split-K (`fp8_e4m3_tc_b64_sk_kernel<false|true>`, T=32,64) ---
    {
        struct Shape { int T; int N; int K; const char* tag; };
        const Shape shapes[] = {
            {17, 1024, 2048, "qsa_kv_K2048_t17"},
            {31, 1024, 2048, "qsa_kv_K2048_t31"},
            {32, 1024, 2048, "qsa_kv_K2048"},
            {33, 1024, 2048, "qsa_kv_K2048_t33"},
            {63, 1024, 2048, "qsa_kv_K2048_t63"},
            {64, 1024, 2048, "qsa_kv_K2048"},
            {17, 2048, 4096, "qsa_o_K4096_t17"},
            {31, 2048, 4096, "qsa_o_K4096_t31"},
            {32, 2048, 4096, "qsa_o_K4096"},
            {33, 2048, 4096, "qsa_o_K4096_t33"},
            {63, 2048, 4096, "qsa_o_K4096_t63"},
            {64, 2048, 4096, "qsa_o_K4096"},
        };
        for (const auto& sh : shapes) {
            const int T = sh.T, N = sh.N, K = sh.K;
            std::vector<__nv_bfloat16> h_X(static_cast<size_t>(T) * K);
            std::vector<uint8_t>       h_W(static_cast<size_t>(N) * K);
            std::vector<float>         h_Wsc(N);
            for (auto& v : h_X)   v = __float2bfloat16(rand_sym(rng, 0.8f));
            for (auto& v : h_W)   v = __nv_fp8_e4m3(rand_sym(rng, 4.0f)).__x;
            for (auto& v : h_Wsc) v = 0.02f + 0.03f * rand_uniform(rng);

            __nv_bfloat16 *d_X = nullptr, *d_Yref = nullptr, *d_Ygot = nullptr, *d_Yrep = nullptr;
            uint8_t *d_W = nullptr, *d_Xfp8 = nullptr;
            float *d_Wsc = nullptr, *d_Xsc = nullptr, *d_sk = nullptr;
            uint32_t* d_ctr = nullptr;
            CHECK_CUDA(cudaMalloc(&d_X,    h_X.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Yref, static_cast<size_t>(T) * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Ygot, static_cast<size_t>(T) * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Yrep, static_cast<size_t>(T) * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_W,    h_W.size()));
            CHECK_CUDA(cudaMalloc(&d_Wsc,  N * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_Xfp8, static_cast<size_t>(T) * K));
            CHECK_CUDA(cudaMalloc(&d_Xsc,  T * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_sk,   8ULL * 64ULL * 2048ULL * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_ctr,  512 * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemset(d_ctr, 0, 512 * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemcpy(d_X,   h_X.data(),   h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_W,   h_W.data(),   h_W.size(),                         cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_Wsc, h_Wsc.data(), N * sizeof(float),                  cudaMemcpyHostToDevice));

            solo::launch_fp8_e4m3_dense_linear(
                d_X, d_W, d_Wsc, d_Yref, T, N, K, nullptr, d_sk, d_ctr, false, d_Xfp8, d_Xsc, false, nullptr, false);
            solo::launch_fp8_e4m3_dense_linear(
                d_X, d_W, d_Wsc, d_Ygot, T, N, K, nullptr, d_sk, d_ctr, false, d_Xfp8, d_Xsc, false, nullptr, true);
            solo::launch_fp8_e4m3_dense_linear(
                d_X, d_W, d_Wsc, d_Yrep, T, N, K, nullptr, d_sk, d_ctr, false, d_Xfp8, d_Xsc, false, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> ref(static_cast<size_t>(T) * N), got(ref.size()), rep(ref.size());
            CHECK_CUDA(cudaMemcpy(ref.data(), d_Yref, ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data(), d_Ygot, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(rep.data(), d_Yrep, rep.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            const DiffMetrics dm = compare_bf16(got.data(), ref.data(), ref.size());
            const DiffMetrics dr = compare_bf16(got.data(), rep.data(), ref.size());
            CHECK(dm.n_nan_inf == 0 && dm.cos_sim >= 0.9999 && dm.rel_l2 <= 0.015 && dr.diff_bits == 0,
                  "8B FP8 Split-K %s T=%d failed: cos=%.6f rel_l2=%.5f nan=%d replay_bits=%zu",
                  sh.tag, T, dm.cos_sim, dm.rel_l2, dm.n_nan_inf, dr.diff_bits);
            std::printf("  [PASS] 8B FP8 Split-K BN=32  %-18s T=%2d [%d,%d]: cos=%.6f rel_l2=%.5f replay_bits=0\n",
                        sh.tag, T, N, K, dm.cos_sim, dm.rel_l2);

            CHECK_CUDA(cudaFree(d_X)); CHECK_CUDA(cudaFree(d_Yref)); CHECK_CUDA(cudaFree(d_Ygot)); CHECK_CUDA(cudaFree(d_Yrep));
            CHECK_CUDA(cudaFree(d_W)); CHECK_CUDA(cudaFree(d_Wsc)); CHECK_CUDA(cudaFree(d_Xfp8)); CHECK_CUDA(cudaFree(d_Xsc));
            CHECK_CUDA(cudaFree(d_sk)); CHECK_CUDA(cudaFree(d_ctr));
        }
    }

    // --- 8C: PreQ 128-CTA FP8 Dynamic HC (`DO_WB={false,true}`, T=32,64, H=2048, R=256) ---
    {
        constexpr int H = 2048, R = 256, H4 = 4 * H;
        std::vector<float>         h_gamma(H4);
        std::vector<uint8_t>       h_Wd(static_cast<size_t>(R) * H4), h_Wu(static_cast<size_t>(H4) * R);
        std::vector<float>         h_Wd_sc(R), h_Wu_sc(H4);
        std::vector<__nv_bfloat16> h_Winj(4ULL * H4);
        for (auto& v : h_gamma) v = 0.8f + 0.4f * rand_uniform(rng);
        for (auto& v : h_Wd)    v = __nv_fp8_e4m3(rand_sym(rng, 2.0f)).__x;
        for (auto& v : h_Wu)    v = __nv_fp8_e4m3(rand_sym(rng, 2.0f)).__x;
        for (auto& v : h_Wd_sc) v = 0.02f + 0.02f * rand_uniform(rng);
        for (auto& v : h_Wu_sc) v = 0.02f + 0.02f * rand_uniform(rng);
        for (auto& v : h_Winj)  v = __float2bfloat16(rand_sym(rng, 0.05f));

        float *d_gamma = nullptr, *d_Wd_sc = nullptr, *d_Wu_sc = nullptr, *d_part = nullptr;
        uint8_t *d_Wd = nullptr, *d_Wu = nullptr;
        __nv_bfloat16 *d_Winj = nullptr, *d_Xnorm = nullptr, *d_Mdown = nullptr;
        uint32_t *d_sk_done = nullptr, *d_pf_done = nullptr;
        CHECK_CUDA(cudaMalloc(&d_gamma,   H4 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Wd,      h_Wd.size()));
        CHECK_CUDA(cudaMalloc(&d_Wd_sc,   R * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Wu,      h_Wu.size()));
        CHECK_CUDA(cudaMalloc(&d_Wu_sc,   H4 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Winj,    h_Winj.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Xnorm,   64ULL * H4 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Mdown,   64ULL * R * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_part,    16ULL * 64ULL * R * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sk_done, 256 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_pf_done, 256 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_sk_done, 0, 256 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_pf_done, 0, 256 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(d_gamma, h_gamma.data(), H4 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Wd,    h_Wd.data(),    h_Wd.size(),        cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Wd_sc, h_Wd_sc.data(), R * sizeof(float),  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Wu,    h_Wu.data(),    h_Wu.size(),        cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Wu_sc, h_Wu_sc.data(), H4 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Winj,  h_Winj.data(),  h_Winj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        optc::HcMatrixView mv_d{}, mv_u{};
        mv_d.fp8 = d_Wd; mv_d.fp8_sc = d_Wd_sc;
        mv_u.fp8 = d_Wu; mv_u.fp8_sc = d_Wu_sc;

        for (int T : {17, 31, 32, 33, 63, 64}) {
            std::vector<__nv_bfloat16> h_X0(static_cast<size_t>(T) * H4);
            std::vector<__nv_bfloat16> h_blk(static_cast<size_t>(T) * H);
            std::vector<float>         h_pinj(static_cast<size_t>(T) * 4);
            for (auto& v : h_X0)   v = __float2bfloat16(rand_sym(rng, 0.7f));
            for (auto& v : h_blk)  v = __float2bfloat16(rand_sym(rng, 0.3f));
            for (auto& v : h_pinj) v = rand_sym(rng, 0.5f);

            __nv_bfloat16 *d_Xref = nullptr, *d_Xgot = nullptr, *d_blk = nullptr, *d_Yref = nullptr, *d_Ygot = nullptr;
            float *d_pinj = nullptr, *d_Iref = nullptr, *d_Igot = nullptr;
            CHECK_CUDA(cudaMalloc(&d_Xref, h_X0.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Xgot, h_X0.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_blk,  h_blk.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Yref, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Ygot, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_pinj, h_pinj.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_Iref, static_cast<size_t>(T) * 4 * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_Igot, static_cast<size_t>(T) * 4 * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_blk,  h_blk.data(),  h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pinj, h_pinj.data(), h_pinj.size() * sizeof(float),        cudaMemcpyHostToDevice));

            auto check_hc = [&](bool do_wb) {
                CHECK_CUDA(cudaMemcpy(d_Xref, h_X0.data(), h_X0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_Xgot, h_X0.data(), h_X0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                if (do_wb) {
                    solo::launch_hc_dynamic_fp8_fused<true>(
                        d_Xref, d_blk, d_pinj, d_gamma, mv_d, mv_u, d_Winj,
                        d_Xnorm, d_Mdown, d_Iref, d_Yref, nullptr, T, H, R, nullptr,
                        d_part, false, d_sk_done, d_pf_done,
                        nullptr, nullptr, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr,
                        -1, nullptr, nullptr, -1, -1, -1, -1, nullptr, /*allow_d1c_hc_b64=*/false);
                    solo::launch_hc_dynamic_fp8_fused<true>(
                        d_Xgot, d_blk, d_pinj, d_gamma, mv_d, mv_u, d_Winj,
                        d_Xnorm, d_Mdown, d_Igot, d_Ygot, nullptr, T, H, R, nullptr,
                        d_part, false, d_sk_done, d_pf_done,
                        nullptr, nullptr, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr,
                        -1, nullptr, nullptr, -1, -1, -1, -1, nullptr, /*allow_d1c_hc_b64=*/true);
                } else {
                    solo::launch_hc_dynamic_fp8_fused<false>(
                        d_Xref, nullptr, nullptr, d_gamma, mv_d, mv_u, nullptr,
                        d_Xnorm, d_Mdown, nullptr, d_Yref, nullptr, T, H, R, nullptr,
                        d_part, false, d_sk_done, d_pf_done,
                        nullptr, nullptr, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr,
                        -1, nullptr, nullptr, -1, -1, -1, -1, nullptr, /*allow_d1c_hc_b64=*/false);
                    solo::launch_hc_dynamic_fp8_fused<false>(
                        d_Xgot, nullptr, nullptr, d_gamma, mv_d, mv_u, nullptr,
                        d_Xnorm, d_Mdown, nullptr, d_Ygot, nullptr, T, H, R, nullptr,
                        d_part, false, d_sk_done, d_pf_done,
                        nullptr, nullptr, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr,
                        -1, nullptr, nullptr, -1, -1, -1, -1, nullptr, /*allow_d1c_hc_b64=*/true);
                }
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> yref(static_cast<size_t>(T) * H), ygot(yref.size());
                CHECK_CUDA(cudaMemcpy(yref.data(), d_Yref, yref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ygot.data(), d_Ygot, ygot.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                const DiffMetrics dy = compare_bf16(ygot.data(), yref.data(), yref.size());
                CHECK(dy.n_nan_inf == 0 && dy.cos_sim >= 0.9998 && dy.rel_l2 <= 0.02,
                      "8C PreQ FP8 HC (wb=%d T=%d) Y mismatch: cos=%.6f rel_l2=%.5f nan=%d",
                      int(do_wb), T, dy.cos_sim, dy.rel_l2, dy.n_nan_inf);
                if (do_wb) {
                    std::vector<__nv_bfloat16> xref(h_X0.size()), xgot(h_X0.size());
                    std::vector<float> iref(static_cast<size_t>(T) * 4), igot(iref.size());
                    CHECK_CUDA(cudaMemcpy(xref.data(), d_Xref, xref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(xgot.data(), d_Xgot, xgot.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(iref.data(), d_Iref, iref.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(igot.data(), d_Igot, igot.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    const DiffMetrics dx = compare_bf16(xgot.data(), xref.data(), xref.size());
                    const DiffMetrics di = compare_f32(igot.data(), iref.data(), iref.size());
                    CHECK(dx.n_nan_inf == 0 && dx.diff_bits == 0 && di.n_nan_inf == 0 && di.rel_l2 <= 1e-4,
                          "8C PreQ FP8 HC (wb=1 T=%d) WB/Inj mismatch: x_bits=%zu inj_rel=%.3e",
                          T, dx.diff_bits, di.rel_l2);
                }
                std::printf("  [PASS] 8C PreQ 128-CTA FP8 HC (DO_WB=%d T=%2d): Y cos=%.6f rel_l2=%.5f\n",
                            int(do_wb), T, dy.cos_sim, dy.rel_l2);
            };
            check_hc(false);
            check_hc(true);

            CHECK_CUDA(cudaFree(d_Xref)); CHECK_CUDA(cudaFree(d_Xgot)); CHECK_CUDA(cudaFree(d_blk));
            CHECK_CUDA(cudaFree(d_Yref)); CHECK_CUDA(cudaFree(d_Ygot)); CHECK_CUDA(cudaFree(d_pinj));
            CHECK_CUDA(cudaFree(d_Iref)); CHECK_CUDA(cudaFree(d_Igot));
        }

        CHECK_CUDA(cudaFree(d_gamma)); CHECK_CUDA(cudaFree(d_Wd)); CHECK_CUDA(cudaFree(d_Wd_sc));
        CHECK_CUDA(cudaFree(d_Wu)); CHECK_CUDA(cudaFree(d_Wu_sc)); CHECK_CUDA(cudaFree(d_Winj));
        CHECK_CUDA(cudaFree(d_Xnorm)); CHECK_CUDA(cudaFree(d_Mdown)); CHECK_CUDA(cudaFree(d_part));
        CHECK_CUDA(cudaFree(d_sk_done)); CHECK_CUDA(cudaFree(d_pf_done));
    }

    // --- 8D: LM Head INT6-G32 (tail T in {17,31,32,33,63,64}, H in {256,768,2048}, non-mult V, persistent V loop) ---
    {
        struct LmCase { int T; int V; int H; const char* tag; };
        const LmCase cases[] = {
            {17,  2055, 2048, "tail17_nonmultV"},
            {31,  2055, 2048, "tail31_nonmultV"},
            {32,  2048, 2048, "bk256_b64<32>"},
            {33,  2055, 2048, "tail33_nonmultV"},
            {63,  2055, 2048, "tail63_nonmultV"},
            {64,  2048, 2048, "4w_bk128_b64"},
            {63,  2055,  256, "H256_no_oob_fb"},
            {64,  2055,  768, "H768_no_oob_fb"},
            {32, 45061,  512, "persist_bk256"},
            {64, 34053,  512, "persist_bk128"},
        };
        for (const auto& lc : cases) {
            const int T = lc.T, V = lc.V, H = lc.H;
            std::vector<uint32_t> h_qlo(static_cast<size_t>(V) * (H / 8));
            std::vector<uint16_t> h_qhi(static_cast<size_t>(V) * (H / 8));
            std::vector<__half>   h_sc(static_cast<size_t>(V) * (H / 32));
            std::vector<__nv_bfloat16> h_Hin(static_cast<size_t>(T) * H);
            for (auto& v : h_qlo) v = xorshift32(rng);
            for (auto& v : h_qhi) v = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
            for (auto& v : h_sc)  v = __float2half(0.01f + 0.04f * rand_uniform(rng));
            for (auto& v : h_Hin) v = __float2bfloat16(rand_sym(rng, 0.5f));

            uint32_t* d_qlo = nullptr;
            uint16_t* d_qhi = nullptr;
            __half*   d_sc  = nullptr;
            __nv_bfloat16* d_Hin = nullptr;
            float *d_Lref = nullptr, *d_Lgot = nullptr;
            CHECK_CUDA(cudaMalloc(&d_qlo,  h_qlo.size() * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_qhi,  h_qhi.size() * sizeof(uint16_t)));
            CHECK_CUDA(cudaMalloc(&d_sc,   h_sc.size() * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_Hin,  h_Hin.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Lref, static_cast<size_t>(T) * V * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_Lgot, static_cast<size_t>(T) * V * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_qlo, h_qlo.data(), h_qlo.size() * sizeof(uint32_t),      cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_qhi, h_qhi.data(), h_qhi.size() * sizeof(uint16_t),      cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sc,  h_sc.data(),  h_sc.size() * sizeof(__half),         cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_Hin, h_Hin.data(), h_Hin.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            // Reference: legacy <=32-token batched TC kernel
            for (int off = 0; off < T; off += 32) {
                const int chunk = std::min(32, T - off);
                if (chunk <= 8) {
                    solo::launch_lm_head_int6_g32_tc_batch_impl<8>(
                        d_Hin + static_cast<size_t>(off) * H, d_qlo, d_qhi, d_sc,
                        d_Lref + static_cast<size_t>(off) * V, chunk, V, H, nullptr, nullptr, nullptr, nullptr,
                        solo::kLmHeadTcBatchDefaultBlocks);
                } else if (chunk <= 16) {
                    solo::launch_lm_head_int6_g32_tc_batch_impl<16>(
                        d_Hin + static_cast<size_t>(off) * H, d_qlo, d_qhi, d_sc,
                        d_Lref + static_cast<size_t>(off) * V, chunk, V, H, nullptr, nullptr, nullptr, nullptr,
                        solo::kLmHeadTcBatchDefaultBlocks);
                } else {
                    solo::launch_lm_head_int6_g32_tc_batch_impl<32>(
                        d_Hin + static_cast<size_t>(off) * H, d_qlo, d_qhi, d_sc,
                        d_Lref + static_cast<size_t>(off) * V, chunk, V, H, nullptr, nullptr, nullptr, nullptr,
                        solo::kLmHeadTcBatchDefaultBlocks);
                }
            }
            // Candidate: full public dispatcher (`launch_lm_head_int6_g32_tc_batch`) — directly tests H%512!=0 fallback!
            solo::launch_lm_head_int6_g32_tc_batch(d_Hin, d_qlo, d_qhi, d_sc, d_Lgot, T, V, H, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> lref(static_cast<size_t>(T) * V), lgot(lref.size());
            CHECK_CUDA(cudaMemcpy(lref.data(), d_Lref, lref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(lgot.data(), d_Lgot, lgot.size() * sizeof(float), cudaMemcpyDeviceToHost));

            const DiffMetrics dl = compare_f32(lgot.data(), lref.data(), lref.size());
            int argmax_match = 0;
            for (int t = 0; t < T; ++t) {
                int ir = 0, ig = 0;
                float vr = -1e30f, vg = -1e30f;
                for (int v = 0; v < V; ++v) {
                    const float fr = lref[static_cast<size_t>(t) * V + v];
                    const float fg = lgot[static_cast<size_t>(t) * V + v];
                    if (fr > vr) { vr = fr; ir = v; }
                    if (fg > vg) { vg = fg; ig = v; }
                }
                if (ir == ig) ++argmax_match;
            }
            CHECK(dl.n_nan_inf == 0 && dl.cos_sim >= 0.999999 && dl.rel_l2 <= 1e-4 && argmax_match == T,
                  "8D LM Head D1c %s (T=%d V=%d H=%d) failed: cos=%.8f rel_l2=%.3e argmax=%d/%d nan=%d",
                  lc.tag, T, V, H, dl.cos_sim, dl.rel_l2, argmax_match, T, dl.n_nan_inf);
            std::printf("  [PASS] 8D LM Head INT6-G32 (%-15s T=%2d V=%5d H=%4d): cos=%.8f rel_l2=%.2e argmax=%d/%d\n",
                        lc.tag, T, V, H, dl.cos_sim, dl.rel_l2, argmax_match, T);

            CHECK_CUDA(cudaFree(d_qlo)); CHECK_CUDA(cudaFree(d_qhi)); CHECK_CUDA(cudaFree(d_sc));
            CHECK_CUDA(cudaFree(d_Hin)); CHECK_CUDA(cudaFree(d_Lref)); CHECK_CUDA(cudaFree(d_Lgot));
        }
    }

    // --- 8E: Router MT=64 (T=63,64 0-ULP) & Fused `moe_det_reduce_f32_shared_hc_wb_kernel` (K=4,6,8 + slot<0) ---
    {
        constexpr int H = 2048, E = 256;
        for (int T : {63, 64}) {
            std::vector<__nv_bfloat16> h_X(static_cast<size_t>(T) * H), h_Wg(static_cast<size_t>(E) * H);
            for (auto& v : h_X)  v = __float2bfloat16(rand_sym(rng, 0.5f));
            for (auto& v : h_Wg) v = __float2bfloat16(rand_sym(rng, 0.3f));

            __nv_bfloat16 *d_X = nullptr, *d_Wg = nullptr;
            float *d_Lref = nullptr, *d_Lgot = nullptr;
            CHECK_CUDA(cudaMalloc(&d_X,    h_X.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Wg,   h_Wg.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_Lref, static_cast<size_t>(T) * E * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_Lgot, static_cast<size_t>(T) * E * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_X,  h_X.data(),  h_X.size() * sizeof(__nv_bfloat16),  cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_Wg, h_Wg.data(), h_Wg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            const dim3 rgrid(E / 8, 4);
            solo::router_gemm_tc_small_kernel<32, false><<<rgrid, 128>>>(
                d_X, d_Wg, d_Lref, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 32, H, E, 8, 4);
            solo::router_gemm_tc_small_kernel<32, false><<<rgrid, 128>>>(
                d_X + 32ULL * H, d_Wg, d_Lref + 32ULL * E, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, T - 32, H, E, 8, 4);
            solo::router_gemm_tc_small_kernel<64, false><<<rgrid, 128>>>(
                d_X, d_Wg, d_Lgot, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, H, E, 8, 4);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> rref(static_cast<size_t>(T) * E), rgot(rref.size());
            CHECK_CUDA(cudaMemcpy(rref.data(), d_Lref, rref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(rgot.data(), d_Lgot, rgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffMetrics dr = compare_f32(rgot.data(), rref.data(), rref.size());
            CHECK(dr.n_nan_inf == 0 && dr.diff_bits == 0,
                  "8E Router MT=64 T=%d vs 2x MT=32 mismatch: diff_bits=%zu max_abs=%.3e", T, dr.diff_bits, dr.max_abs);
            std::printf("  [PASS] 8E Router MT=64 vs 2x MT=32 (T=%2d H=2048 E=256 SK=4): 0-ULP diff_bits=0\n", T);
            CHECK_CUDA(cudaFree(d_X)); CHECK_CUDA(cudaFree(d_Wg)); CHECK_CUDA(cudaFree(d_Lref)); CHECK_CUDA(cudaFree(d_Lgot));
        }

        // Fused `moe_det_reduce_f32_shared_hc_wb_kernel`: test K in {4, 6, 8} + pruned `slot < 0` + tail T=63!
        struct RedCase { int T; int K; bool with_pruned; const char* tag; };
        const RedCase rcases[] = {
            {64, 8, false, "K8_full"},
            {63, 8, true,  "K8_t63_pruned"},
            {63, 6, true,  "K6_t63_pruned"},
            {31, 4, true,  "K4_t31_pruned"},
        };
        for (const auto& rc : rcases) {
            const int T = rc.T, K = rc.K, M_tot = T * K;
            std::vector<float>         h_out(static_cast<size_t>(M_tot) * H), h_inj(static_cast<size_t>(T) * 4);
            std::vector<int32_t>       h_map(M_tot);
            std::vector<__nv_bfloat16> h_sh(static_cast<size_t>(T) * H), h_xin(static_cast<size_t>(T) * H);
            std::vector<__nv_bfloat16> h_wsh(H), h_xhc0(static_cast<size_t>(T) * 4 * H);
            for (auto& v : h_out)  v = rand_sym(rng, 0.5f);
            for (auto& v : h_inj)  v = rand_sym(rng, 0.6f);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    const int idx = t * K + k;
                    if (rc.with_pruned && ((t % 3 == 0 && k >= K - 2) || (t % 5 == 0 && k == K - 1))) {
                        h_map[idx] = -1;
                    } else {
                        h_map[idx] = (idx * 13 + 7) % M_tot;
                    }
                }
            }
            for (auto& v : h_sh)   v = __float2bfloat16(rand_sym(rng, 0.4f));
            for (auto& v : h_xin)  v = __float2bfloat16(rand_sym(rng, 0.5f));
            for (auto& v : h_wsh)  v = __float2bfloat16(rand_sym(rng, 0.2f));
            for (auto& v : h_xhc0) v = __float2bfloat16(rand_sym(rng, 0.8f));

            float *d_out = nullptr, *d_yf32 = nullptr, *d_inj = nullptr;
            int32_t* d_map = nullptr;
            __nv_bfloat16 *d_sh = nullptr, *d_xin = nullptr, *d_wsh = nullptr, *d_xhc_ref = nullptr, *d_xhc_got = nullptr;
            CHECK_CUDA(cudaMalloc(&d_out,     h_out.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_yf32,    static_cast<size_t>(T) * H * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_inj,     h_inj.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_map,     h_map.size() * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_sh,      h_sh.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_xin,     h_xin.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_wsh,     h_wsh.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_xhc_ref, h_xhc0.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_xhc_got, h_xhc0.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(d_out,     h_out.data(),  h_out.size() * sizeof(float),          cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_inj,     h_inj.data(),  h_inj.size() * sizeof(float),          cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_map,     h_map.data(),  h_map.size() * sizeof(int32_t),        cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sh,      h_sh.data(),   h_sh.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_xin,     h_xin.data(),  h_xin.size() * sizeof(__nv_bfloat16),  cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_wsh,     h_wsh.data(),  h_wsh.size() * sizeof(__nv_bfloat16),  cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_xhc_ref, h_xhc0.data(), h_xhc0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_xhc_got, h_xhc0.data(), h_xhc0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            solo::launch_moe_deterministic_reduce_f32_to_f32(d_out, d_map, d_yf32, T, K, H, nullptr);
            solo::moe_f32_shared_hc_wb_kernel<false><<<dim3(T, 4), 128>>>(d_yf32, d_sh, d_xin, d_wsh, d_inj, d_xhc_ref, T, H);
            solo::moe_det_reduce_f32_shared_hc_wb_kernel<<<dim3(T, 4), 128>>>(d_out, d_map, d_sh, d_xin, d_wsh, d_inj, d_xhc_got, T, K, H);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> xhref(h_xhc0.size()), xhgot(h_xhc0.size());
            CHECK_CUDA(cudaMemcpy(xhref.data(), d_xhc_ref, xhref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(xhgot.data(), d_xhc_got, xhgot.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const DiffMetrics df = compare_bf16(xhgot.data(), xhref.data(), xhref.size());
            CHECK(df.n_nan_inf == 0 && df.diff_bits == 0,
                  "8E moe_det_reduce_f32_shared_hc_wb %s mismatch: diff_bits=%zu max_abs=%.3e",
                  rc.tag, df.diff_bits, df.max_abs);
            std::printf("  [PASS] 8E Fused moe_det_reduce_f32_shared_hc_wb (%-13s T=%2d K=%d): 0-ULP diff_bits=0\n",
                        rc.tag, T, K);

            CHECK_CUDA(cudaFree(d_out)); CHECK_CUDA(cudaFree(d_yf32)); CHECK_CUDA(cudaFree(d_inj));
            CHECK_CUDA(cudaFree(d_map)); CHECK_CUDA(cudaFree(d_sh)); CHECK_CUDA(cudaFree(d_xin));
            CHECK_CUDA(cudaFree(d_wsh)); CHECK_CUDA(cudaFree(d_xhc_ref)); CHECK_CUDA(cudaFree(d_xhc_got));
        }
    }

    // --- 8F: MoE `t32` SINGLE_ACC (`allow_d1c_single_acc=true`) vs dual-acc (`false`), T=32,64 ---
    {
        constexpr int E = 64, H = 512, I = 512, K = 8, kMaxT = 64;
        const size_t w_gu_q4_n = static_cast<size_t>(E) * I * (H / 8);
        const size_t w_gu_s1_n = static_cast<size_t>(E) * I * (H / 16);
        const size_t w_dn_q4_n = static_cast<size_t>(E) * H * (I / 8);
        const size_t w_dn_s1_n = static_cast<size_t>(E) * H * (I / 16);
        std::vector<uint32_t> h_wg(w_gu_q4_n), h_wu(w_gu_q4_n), h_wd(w_dn_q4_n);
        std::vector<uint8_t>  h_wgs(w_gu_s1_n), h_wus(w_gu_s1_n), h_wds(w_dn_s1_n);
        std::vector<float>    h_s2(E, 0.08f);
        for (auto& v : h_wg)  v = xorshift32(rng);
        for (auto& v : h_wu)  v = xorshift32(rng);
        for (auto& v : h_wd)  v = xorshift32(rng);
        for (auto& v : h_wgs) v = static_cast<uint8_t>(0x30u + (xorshift32(rng) & 0x1Fu));
        for (auto& v : h_wus) v = static_cast<uint8_t>(0x30u + (xorshift32(rng) & 0x1Fu));
        for (auto& v : h_wds) v = static_cast<uint8_t>(0x30u + (xorshift32(rng) & 0x1Fu));

        uint32_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
        uint8_t  *d_wgs = nullptr, *d_wus = nullptr, *d_wds = nullptr;
        float    *d_s2 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_wg,  w_gu_q4_n * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_wu,  w_gu_q4_n * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_wd,  w_dn_q4_n * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_wgs, w_gu_s1_n));
        CHECK_CUDA(cudaMalloc(&d_wus, w_gu_s1_n));
        CHECK_CUDA(cudaMalloc(&d_wds, w_dn_s1_n));
        CHECK_CUDA(cudaMalloc(&d_s2,  E * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_wg,  h_wg.data(),  w_gu_q4_n * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wu,  h_wu.data(),  w_gu_q4_n * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wd,  h_wd.data(),  w_dn_q4_n * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wgs, h_wgs.data(), w_gu_s1_n, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wus, h_wus.data(), w_gu_s1_n, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wds, h_wds.data(), w_dn_s1_n, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2,  h_s2.data(),  E * sizeof(float), cudaMemcpyHostToDevice));

        const int max_m = kMaxT * K;
        solo::MoeMxf4DecodeWorkspace dws{};
        CHECK_CUDA(cudaMalloc(&dws.x_q4_hi,    static_cast<size_t>(kMaxT) * (H >> 3) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&dws.x_s1_hi,    static_cast<size_t>(kMaxT) * (H >> 4) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&dws.x_q4_lo,    static_cast<size_t>(kMaxT) * (H >> 3) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&dws.x_s1_lo,    static_cast<size_t>(kMaxT) * (H >> 4) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&dws.m_q4_hi,    static_cast<size_t>(max_m) * (I >> 3) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&dws.m_s1_hi,    static_cast<size_t>(max_m) * (I >> 4) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&dws.m_q4_lo,    static_cast<size_t>(max_m) * (I >> 3) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&dws.m_s1_lo,    static_cast<size_t>(max_m) * (I >> 4) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&dws.y_f32,      static_cast<size_t>(kMaxT) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dws.d_sync,     4 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(dws.d_sync, 0,   4 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&dws.tile_exp,   static_cast<size_t>(max_m) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dws.tile_m_off, static_cast<size_t>(max_m) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dws.tile_m_len, static_cast<size_t>(max_m) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dws.d_n_tiles,  sizeof(int32_t)));

        __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
        float *d_out_ref = nullptr, *d_out_got = nullptr, *d_tw = nullptr;
        int32_t *d_act = nullptr, *d_off = nullptr, *d_ids = nullptr, *d_U = nullptr;
        CHECK_CUDA(cudaMalloc(&d_X,       static_cast<size_t>(kMaxT) * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Y,       static_cast<size_t>(kMaxT) * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out_ref, static_cast<size_t>(max_m) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_out_got, static_cast<size_t>(max_m) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_tw,      static_cast<size_t>(max_m) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_act,     static_cast<size_t>(E) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_off,     static_cast<size_t>(E + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ids,     static_cast<size_t>(max_m) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_U,       sizeof(int32_t)));

        for (int T : {32, 64}) {
            const int M_tot = T * K;
            std::vector<__nv_bfloat16> h_X(static_cast<size_t>(T) * H);
            for (auto& v : h_X) v = __float2bfloat16(rand_sym(rng, 0.8f));
            // Build deterministic routing with some experts having >16 tokens to exercise TM=32!
            std::vector<int32_t> h_act, h_off(1, 0), h_ids, h_texp, h_toff, h_tlen;
            std::vector<float>   h_tw;
            std::vector<std::vector<int>> exp_toks(E);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    const int e = (k < 2) ? k : ((t * 7 + k * 11) % E);
                    exp_toks[e].push_back(t);
                }
            }
            for (int e = 0; e < E; ++e) {
                if (exp_toks[e].empty()) continue;
                const int m0 = static_cast<int>(h_ids.size());
                const int cnt = static_cast<int>(exp_toks[e].size());
                h_act.push_back(e);
                for (int tk : exp_toks[e]) {
                    h_ids.push_back(tk);
                    h_tw.push_back(1.0f / static_cast<float>(K));
                }
                h_off.push_back(m0 + cnt);
                for (int s = 0; s < cnt; s += 32) {
                    h_texp.push_back(e);
                    h_toff.push_back(m0 + s);
                    h_tlen.push_back(std::min(32, cnt - s));
                }
            }
            const int U = static_cast<int>(h_act.size());
            const int n_tiles = static_cast<int>(h_texp.size());
            CHECK_CUDA(cudaMemcpy(d_X,   h_X.data(),    h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_act, h_act.data(),  h_act.size() * sizeof(int32_t),     cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_off, h_off.data(),  h_off.size() * sizeof(int32_t),     cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(),  h_ids.size() * sizeof(int32_t),     cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_tw,  h_tw.data(),   h_tw.size() * sizeof(float),        cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_U,   &U,            sizeof(int32_t),                    cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dws.tile_exp,   h_texp.data(), h_texp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dws.tile_m_off, h_toff.data(), h_toff.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dws.tile_m_len, h_tlen.data(), h_tlen.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dws.d_n_tiles,  &n_tiles,      sizeof(int32_t),                 cudaMemcpyHostToDevice));

            const auto* d_wg64 = reinterpret_cast<const uint64_t*>(d_wg);
            const auto* d_wu64 = reinterpret_cast<const uint64_t*>(d_wu);
            const auto* d_wd64 = reinterpret_cast<const uint64_t*>(d_wd);
            solo::launch_moe_nvfp4_mxf4_n16_persist170(
                d_X, d_wg64, d_wgs, d_s2, d_wu64, d_wus, d_s2, d_wd64, d_wds, d_s2,
                d_act, d_off, d_ids, d_tw, dws, d_Y, T, U, H, I, nullptr, d_U, 0,
                true, true, n_tiles, true, false, true, d_out_ref, 32, /*allow_d1c_single_acc=*/false);
            solo::launch_moe_nvfp4_mxf4_n16_persist170(
                d_X, d_wg64, d_wgs, d_s2, d_wu64, d_wus, d_s2, d_wd64, d_wds, d_s2,
                d_act, d_off, d_ids, d_tw, dws, d_Y, T, U, H, I, nullptr, d_U, 0,
                true, true, n_tiles, true, false, true, d_out_got, 32, /*allow_d1c_single_acc=*/true);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> oref(static_cast<size_t>(M_tot) * H), ogot(oref.size());
            CHECK_CUDA(cudaMemcpy(oref.data(), d_out_ref, oref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ogot.data(), d_out_got, ogot.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const DiffMetrics dm = compare_f32(ogot.data(), oref.data(), oref.size());
            CHECK(dm.n_nan_inf == 0 && dm.cos_sim >= 0.99999 && dm.rel_l2 <= 2e-3,
                  "8F MoE t32 SINGLE_ACC T=%d failed: cos=%.7f rel_l2=%.3e nan=%d",
                  T, dm.cos_sim, dm.rel_l2, dm.n_nan_inf);
            std::printf("  [PASS] 8F MoE t32 SINGLE_ACC (T=%2d n_tiles=%d): cos=%.7f rel_l2=%.2e\n",
                        T, n_tiles, dm.cos_sim, dm.rel_l2);
        }

        CHECK_CUDA(cudaFree(d_wg)); CHECK_CUDA(cudaFree(d_wu)); CHECK_CUDA(cudaFree(d_wd));
        CHECK_CUDA(cudaFree(d_wgs)); CHECK_CUDA(cudaFree(d_wus)); CHECK_CUDA(cudaFree(d_wds)); CHECK_CUDA(cudaFree(d_s2));
        CHECK_CUDA(cudaFree(dws.x_q4_hi)); CHECK_CUDA(cudaFree(dws.x_s1_hi));
        CHECK_CUDA(cudaFree(dws.x_q4_lo)); CHECK_CUDA(cudaFree(dws.x_s1_lo));
        CHECK_CUDA(cudaFree(dws.m_q4_hi)); CHECK_CUDA(cudaFree(dws.m_s1_hi));
        CHECK_CUDA(cudaFree(dws.m_q4_lo)); CHECK_CUDA(cudaFree(dws.m_s1_lo));
        CHECK_CUDA(cudaFree(dws.y_f32)); CHECK_CUDA(cudaFree(dws.d_sync));
        CHECK_CUDA(cudaFree(dws.tile_exp)); CHECK_CUDA(cudaFree(dws.tile_m_off));
        CHECK_CUDA(cudaFree(dws.tile_m_len)); CHECK_CUDA(cudaFree(dws.d_n_tiles));
        CHECK_CUDA(cudaFree(d_X)); CHECK_CUDA(cudaFree(d_Y));
        CHECK_CUDA(cudaFree(d_out_ref)); CHECK_CUDA(cudaFree(d_out_got));
        CHECK_CUDA(cudaFree(d_tw)); CHECK_CUDA(cudaFree(d_act)); CHECK_CUDA(cudaFree(d_off));
        CHECK_CUDA(cudaFree(d_ids)); CHECK_CUDA(cudaFree(d_U));
    }

    // --- 8G: Real CUDA Graph Capture & 5x Replay Determinism across D1c Split-K / Turnstile Kernels ---
    {
        constexpr int T = 63, H = 2048, R = 256, H4 = 4 * H, N_mxf4 = 2048, K_mxf4 = 4096, N_fp8 = 1024, V = 2055;
        cudaStream_t cap_st = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking));

        // Allocate inputs/outputs for a realistic D1c decode pipeline: HC -> MXF4 SK=8 -> FP8 SK -> LM Head
        std::vector<__nv_bfloat16> h_Xhc(static_cast<size_t>(T) * H4), h_Xmxf4(static_cast<size_t>(T) * K_mxf4);
        std::vector<float>         h_gamma(H4), h_Wd_sc(R), h_Wu_sc(H4), h_Wfp8_sc(N_fp8);
        std::vector<uint8_t>       h_Wd(static_cast<size_t>(R) * H4), h_Wu(static_cast<size_t>(H4) * R);
        std::vector<uint8_t>       h_Wfp8(static_cast<size_t>(N_fp8) * H);
        std::vector<uint64_t>      h_Wq4(static_cast<size_t>(N_mxf4) * (K_mxf4 / 16));
        std::vector<uint8_t>       h_Ws1(static_cast<size_t>(N_mxf4) * (K_mxf4 / 16));
        std::vector<uint32_t>      h_qlo(static_cast<size_t>(V) * (H / 8));
        std::vector<uint16_t>      h_qhi(static_cast<size_t>(V) * (H / 8));
        std::vector<__half>        h_sc(static_cast<size_t>(V) * (H / 32));
        const float h_Ws2 = 0.08f;
        for (auto& v : h_Xhc)     v = __float2bfloat16(rand_sym(rng, 0.7f));
        for (auto& v : h_Xmxf4)   v = __float2bfloat16(rand_sym(rng, 0.9f));
        for (auto& v : h_gamma)   v = 0.9f + 0.2f * rand_uniform(rng);
        for (auto& v : h_Wd)      v = __nv_fp8_e4m3(rand_sym(rng, 2.0f)).__x;
        for (auto& v : h_Wu)      v = __nv_fp8_e4m3(rand_sym(rng, 2.0f)).__x;
        for (auto& v : h_Wd_sc)   v = 0.025f;
        for (auto& v : h_Wu_sc)   v = 0.025f;
        for (auto& v : h_Wfp8)    v = __nv_fp8_e4m3(rand_sym(rng, 3.0f)).__x;
        for (auto& v : h_Wfp8_sc) v = 0.025f;
        for (auto& v : h_Wq4)     v = (static_cast<uint64_t>(xorshift32(rng)) << 32) | xorshift32(rng);
        for (auto& v : h_Ws1)     v = static_cast<uint8_t>(0x34u + (xorshift32(rng) & 0x0Fu));
        for (auto& v : h_qlo)     v = xorshift32(rng);
        for (auto& v : h_qhi)     v = static_cast<uint16_t>(xorshift32(rng) & 0xFFFFu);
        for (auto& v : h_sc)      v = __float2half(0.02f);

        __nv_bfloat16 *d_Xhc = nullptr, *d_Yhc = nullptr, *d_Xmxf4 = nullptr, *d_Ymxf4 = nullptr, *d_Yfp8 = nullptr;
        __nv_bfloat16 *d_Xnorm = nullptr, *d_Mdown = nullptr;
        float *d_gamma = nullptr, *d_Wd_sc = nullptr, *d_Wu_sc = nullptr, *d_Wfp8_sc = nullptr;
        float *d_Ws2 = nullptr, *d_part = nullptr, *d_sk = nullptr, *d_Xsc = nullptr, *d_logits = nullptr;
        uint8_t *d_Wd = nullptr, *d_Wu = nullptr, *d_Wfp8 = nullptr, *d_Xfp8 = nullptr, *d_Ws1 = nullptr;
        uint64_t* d_Wq4 = nullptr;
        uint32_t *d_qlo = nullptr, *d_ctr_hc = nullptr, *d_ctr_mxf4 = nullptr, *d_ctr_fp8 = nullptr;
        uint16_t* d_qhi = nullptr;
        __half*   d_sc  = nullptr;

        CHECK_CUDA(cudaMalloc(&d_Xhc,      h_Xhc.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Yhc,      static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Xmxf4,    h_Xmxf4.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Ymxf4,    static_cast<size_t>(T) * N_mxf4 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Yfp8,     static_cast<size_t>(T) * N_fp8 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Xnorm,    64ULL * H4 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_Mdown,    64ULL * R * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_gamma,    H4 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Wd,       h_Wd.size()));
        CHECK_CUDA(cudaMalloc(&d_Wd_sc,    R * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Wu,       h_Wu.size()));
        CHECK_CUDA(cudaMalloc(&d_Wu_sc,    H4 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Wfp8,     h_Wfp8.size()));
        CHECK_CUDA(cudaMalloc(&d_Wfp8_sc,  N_fp8 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Xfp8,     static_cast<size_t>(T) * H));
        CHECK_CUDA(cudaMalloc(&d_Xsc,      T * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Wq4,      h_Wq4.size() * sizeof(uint64_t)));
        CHECK_CUDA(cudaMalloc(&d_Ws1,      h_Ws1.size()));
        CHECK_CUDA(cudaMalloc(&d_Ws2,      sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_part,     16ULL * 64ULL * R * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sk,       (32ULL * 8ULL * 64ULL * 64ULL + 131072ULL) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_qlo,      h_qlo.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_qhi,      h_qhi.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_sc,       h_sc.size() * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_logits,   static_cast<size_t>(T) * V * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ctr_hc,   256 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_ctr_mxf4, 512 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_ctr_fp8,  512 * sizeof(uint32_t)));

        CHECK_CUDA(cudaMemset(d_ctr_hc,   0, 256 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_ctr_mxf4, 0, 512 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_ctr_fp8,  0, 512 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(d_Xhc,     h_Xhc.data(),     h_Xhc.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Xmxf4,   h_Xmxf4.data(),   h_Xmxf4.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gamma,   h_gamma.data(),   H4 * sizeof(float),                     cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Wd,      h_Wd.data(),      h_Wd.size(),                            cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Wd_sc,   h_Wd_sc.data(),   R * sizeof(float),                      cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Wu,      h_Wu.data(),      h_Wu.size(),                            cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Wu_sc,   h_Wu_sc.data(),   H4 * sizeof(float),                     cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Wfp8,    h_Wfp8.data(),    h_Wfp8.size(),                          cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Wfp8_sc, h_Wfp8_sc.data(), N_fp8 * sizeof(float),                  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Wq4,     h_Wq4.data(),     h_Wq4.size() * sizeof(uint64_t),        cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Ws1,     h_Ws1.data(),     h_Ws1.size(),                           cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Ws2,     &h_Ws2,           sizeof(float),                          cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qlo,     h_qlo.data(),     h_qlo.size() * sizeof(uint32_t),        cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qhi,     h_qhi.data(),     h_qhi.size() * sizeof(uint16_t),        cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sc,      h_sc.data(),      h_sc.size() * sizeof(__half),           cudaMemcpyHostToDevice));

        optc::HcMatrixView mv_d{}, mv_u{};
        mv_d.fp8 = d_Wd; mv_d.fp8_sc = d_Wd_sc;
        mv_u.fp8 = d_Wu; mv_u.fp8_sc = d_Wu_sc;

        auto enqueue_d1c_chain = [&](cudaStream_t st) {
            solo::launch_hc_dynamic_fp8_fused<false>(
                d_Xhc, nullptr, nullptr, d_gamma, mv_d, mv_u, nullptr,
                d_Xnorm, d_Mdown, nullptr, d_Yhc, nullptr, T, H, R, st,
                d_part, false, d_ctr_hc, d_ctr_hc,
                nullptr, nullptr, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr,
                -1, nullptr, nullptr, -1, -1, -1, -1, nullptr, /*allow_d1c_hc_b64=*/true);
            solo::launch_mxf4_dense_linear(
                d_Xmxf4, d_Wq4, d_Ws1, d_Ws2, d_Ymxf4, T, N_mxf4, K_mxf4, st,
                nullptr, nullptr, false, d_sk, d_ctr_mxf4, /*decode_two_term=*/true, /*canonical=*/false, /*allow_d1c_b64=*/true);
            solo::launch_fp8_e4m3_dense_linear(
                d_Yhc, d_Wfp8, d_Wfp8_sc, d_Yfp8, T, N_fp8, H, st,
                d_sk, d_ctr_fp8, false, d_Xfp8, d_Xsc, false, nullptr, /*allow_small_n_sk=*/true);
            solo::launch_lm_head_int6_g32_tc_batch(d_Ymxf4, d_qlo, d_qhi, d_sc, d_logits, T, V, H, st);
        };

        // Eager reference
        enqueue_d1c_chain(cap_st);
        CHECK_CUDA(cudaStreamSynchronize(cap_st));
        std::vector<__nv_bfloat16> ref_fp8(static_cast<size_t>(T) * N_fp8);
        std::vector<float>         ref_log(static_cast<size_t>(T) * V);
        CHECK_CUDA(cudaMemcpy(ref_fp8.data(), d_Yfp8,   ref_fp8.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref_log.data(), d_logits, ref_log.size() * sizeof(float),         cudaMemcpyDeviceToHost));

        // Capture CUDA Graph and replay 5x (verifies self-resetting turnstiles & 0-ULP replay determinism!)
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t gx = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeGlobal));
        enqueue_d1c_chain(cap_st);
        CHECK_CUDA(cudaStreamEndCapture(cap_st, &gr));
        CHECK_CUDA(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(gr));

        for (int rep = 0; rep < 5; ++rep) {
            CHECK_CUDA(cudaMemsetAsync(d_Yfp8,   0, ref_fp8.size() * sizeof(__nv_bfloat16), cap_st));
            CHECK_CUDA(cudaMemsetAsync(d_logits, 0, ref_log.size() * sizeof(float),         cap_st));
            CHECK_CUDA(cudaGraphLaunch(gx, cap_st));
            CHECK_CUDA(cudaStreamSynchronize(cap_st));

            std::vector<__nv_bfloat16> got_fp8(ref_fp8.size());
            std::vector<float>         got_log(ref_log.size());
            CHECK_CUDA(cudaMemcpy(got_fp8.data(), d_Yfp8,   got_fp8.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_log.data(), d_logits, got_log.size() * sizeof(float),         cudaMemcpyDeviceToHost));
            const DiffMetrics df = compare_bf16(got_fp8.data(), ref_fp8.data(), ref_fp8.size());
            const DiffMetrics dl = compare_f32(got_log.data(),  ref_log.data(), ref_log.size());
            CHECK(df.n_nan_inf == 0 && df.diff_bits == 0 && dl.n_nan_inf == 0 && dl.diff_bits == 0,
                  "8G D1c CUDA Graph replay %d mismatch: fp8_bits=%zu log_bits=%zu", rep, df.diff_bits, dl.diff_bits);
        }
        std::printf("  [PASS] 8G D1c CUDA Graph Capture & 5x Replay (HC+MXF4_SK8+FP8_SK+LMHead, T=63 V=2055): 0-ULP diff_bits=0\n");

        CHECK_CUDA(cudaGraphExecDestroy(gx));
        CHECK_CUDA(cudaStreamDestroy(cap_st));
        CHECK_CUDA(cudaFree(d_Xhc)); CHECK_CUDA(cudaFree(d_Yhc)); CHECK_CUDA(cudaFree(d_Xmxf4));
        CHECK_CUDA(cudaFree(d_Ymxf4)); CHECK_CUDA(cudaFree(d_Yfp8)); CHECK_CUDA(cudaFree(d_Xnorm));
        CHECK_CUDA(cudaFree(d_Mdown)); CHECK_CUDA(cudaFree(d_gamma)); CHECK_CUDA(cudaFree(d_Wd));
        CHECK_CUDA(cudaFree(d_Wd_sc)); CHECK_CUDA(cudaFree(d_Wu)); CHECK_CUDA(cudaFree(d_Wu_sc));
        CHECK_CUDA(cudaFree(d_Wfp8)); CHECK_CUDA(cudaFree(d_Wfp8_sc)); CHECK_CUDA(cudaFree(d_Xfp8));
        CHECK_CUDA(cudaFree(d_Xsc)); CHECK_CUDA(cudaFree(d_Wq4)); CHECK_CUDA(cudaFree(d_Ws1));
        CHECK_CUDA(cudaFree(d_Ws2)); CHECK_CUDA(cudaFree(d_part)); CHECK_CUDA(cudaFree(d_sk));
        CHECK_CUDA(cudaFree(d_qlo)); CHECK_CUDA(cudaFree(d_qhi)); CHECK_CUDA(cudaFree(d_sc));
        CHECK_CUDA(cudaFree(d_logits)); CHECK_CUDA(cudaFree(d_ctr_hc));
        CHECK_CUDA(cudaFree(d_ctr_mxf4)); CHECK_CUDA(cudaFree(d_ctr_fp8));
    }
}

} // namespace

int main() {
    int dev_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev_count));
    CHECK(dev_count > 0, "No CUDA device available");
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Qwen4 Continuous Batching L1 GPU Parity Suite on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    run_suite1_ple_dilated_conv();
    run_suite2_gdn_parity();
    run_suite3_qsa_paged_parity();
    run_suite4_solo_migration();
    run_suite5_penalties_and_sampler();
    run_suite6_cuda_graph_determinism();
    run_suite7_moe_determinism();
    run_suite8_d1c_batched_kernels();

    CHECK_CUDA(cudaDeviceSynchronize());
    std::printf("\nALL 8 QWEN4 BATCH L1 PARITY & DETERMINISM SUITES PASSED!\n");
    return 0;
}
