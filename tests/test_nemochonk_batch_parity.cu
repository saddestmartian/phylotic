// Phylotic v3 D1 Phase 4a — Nano (`nemochonk`) Continuous Batching L1 GPU Kernel Parity Suite
// (`tests/test_nemochonk_batch_parity.cu`)
//
// Links directly against `src/runners/nemochonk_batch_kernels.cu` via the pure-C++20
// `src/runners/nemochonk_batch_launchers.hpp` ABI and cross-checks all 19 batched kernels
// against the existing solo Nano reference kernels (`kernels/nemochonk_ops.cuh`) and exact CPU refs:
//
//   Suite 1: Batched GDP Conv1d(k=4)+SiLU & P=3 Householder Recurrence Parity
//            (`H_gdp=24` [Nano-95B] & `H_gdp=2` [Mini], decode `B in {1,2,8,16,32,64}` +
//            dummy `-1` + canary `0 B` + `Slot[0]` zero-copy alias + ragged varlen prefill `<= 512`).
//   Suite 2: Batched QSA NoPE MQA Paged Scatter, Split-KV Decode & Varlen Prefill Parity
//            (`FP16`, `K8V8`, `K4V4`; BOTH `Hq=16` [Nano-95B] & `Hq=2` [Mini]; shuffled non-identity
//            4-sub-tensor `VmmPagedBlockPool`; BOTH dense `<= topk` AND sparse `> topk`; canary `0 B`).
//   Suite 3: Batched FP8-DSA & FP16-DSA Paged K-Scatter, Score & Radix Top-K Parity
//            (`idx_cr=1` exact causal masking, short-ctx bypass `pos_q + 1 <= topk`, dummy `-1` skip,
//            exact Top-K index set parity vs solo + adversarial all-equal lowest-ID tie-break).
//   Suite 4: HC3 Emit-Read-RMSNorm + Sparse CSR Penalties + Overflow Bypass + Greedy Skip +
//            Philox4x32-10 (`salt=0xA511E9B3u`) Top-K (`K in {1,20,64}`) + `min_p`/`top_p` Sampler
//            Parity (`V=262144`, `V=512`, odd `V=10003`, zero-copy mapped out, dummy `-1` untouched).
//   Suite 5: Solo -> Paged Bit-Exact Migration (`FP16`/`K8V8`/`K4V4` x `FP8`/`FP16`-DSA, 2500 toks = 5 pages)
//            + CoW Page Copy (multi-page & single-page) + `Slot[0]` zero-copy GDP alias identity.
//   Suite 6: Bucketed CUDA Graph Capture & 10x Replay Determinism (`B in {2,8,16,32,64}`) +
//            canary `0 B` + exact bucket-2 vs bucket-64 active-slot row invariance.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif

#include "optc/paged_kv_pool.hpp"
#include "src/runners/nemochonk_batch_launchers.hpp"
#include "nemochonk_ops.cuh"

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

namespace solo = optc::kernels::nemochonk;
namespace nb   = optc::nemo_batch;

// ============================================================================
// Compile-Time ABI Verification (`PagedKvDeviceView` == `NemoBatchKvPoolDesc`)
// ============================================================================
static_assert(sizeof(optc::PagedKvDeviceView) == sizeof(nb::NemoBatchKvPoolDesc),
              "PagedKvDeviceView and NemoBatchKvPoolDesc must be ABI-identical");
static_assert(alignof(optc::PagedKvDeviceView) == alignof(nb::NemoBatchKvPoolDesc),
              "PagedKvDeviceView and NemoBatchKvPoolDesc alignment mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, pool_base) == offsetof(nb::NemoBatchKvPoolDesc, pool_base),
              "pool_base offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, d_block_tables) == offsetof(nb::NemoBatchKvPoolDesc, d_block_tables),
              "d_block_tables offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, bt_stride) == offsetof(nb::NemoBatchKvPoolDesc, bt_stride),
              "bt_stride offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, max_slots) == offsetof(nb::NemoBatchKvPoolDesc, max_slots),
              "max_slots offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, num_layers) == offsetof(nb::NemoBatchKvPoolDesc, num_layers),
              "num_layers offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, page_tokens) == offsetof(nb::NemoBatchKvPoolDesc, page_tokens),
              "page_tokens offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, num_sub_tensors) == offsetof(nb::NemoBatchKvPoolDesc, num_sub_tensors),
              "num_sub_tensors offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, page_stride_bytes) == offsetof(nb::NemoBatchKvPoolDesc, page_stride_bytes),
              "page_stride_bytes offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, layer_stride_bytes) == offsetof(nb::NemoBatchKvPoolDesc, layer_stride_bytes),
              "layer_stride_bytes offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, sub_offsets) == offsetof(nb::NemoBatchKvPoolDesc, sub_offsets),
              "sub_offsets offset mismatch");
static_assert(offsetof(optc::PagedKvDeviceView, sub_bytes) == offsetof(nb::NemoBatchKvPoolDesc, sub_bytes),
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

constexpr int   kPageTokens  = nb::kNemoBatchKvPageTokens; // 512
constexpr int   kQsaD        = nb::kNemoBatchQsaD;         // 256
constexpr int   kIdxH        = nb::kNemoBatchIdxH;         // 4
constexpr int   kIdxD        = nb::kNemoBatchIdxD;         // 128
constexpr int   kGdpDk       = nb::kNemoBatchGdpDk;        // 128
constexpr int   kGdpDv       = nb::kNemoBatchGdpDv;        // 64
constexpr int   kGdpP        = nb::kNemoBatchGdpP;         // 3
constexpr float kAttnScale   = 0.0625f;                    // 256^-0.5
constexpr float kIdxScale    = 0.04419417382415922f;       // (4 * 128)^-0.5
constexpr float kRmsEps      = 1e-5f;
constexpr float kDsaLnEps    = 1e-6f;

inline nb::NemoBatchKvPoolDesc to_kv_desc(const optc::PagedKvDeviceView& v) noexcept {
    nb::NemoBatchKvPoolDesc d{};
    std::memcpy(&d, &v, sizeof(d));
    return d;
}

inline const char* kv_mode_name(nb::NemoBatchKvMode m) noexcept {
    switch (m) {
        case nb::NEMO_KV_FP16: return "FP16";
        case nb::NEMO_KV_K8V8: return "K8V8";
        case nb::NEMO_KV_K4V4: return "K4V4";
    }
    return "UNKNOWN";
}

inline std::array<size_t, 4> make_sub_bytes(nb::NemoBatchKvMode mode, bool use_fp8_dsa) noexcept {
    return {
        nb::nemo_batch_kv_sub0_bytes(mode),
        nb::nemo_batch_kv_sub1_bytes(mode),
        nb::nemo_batch_kv_sub2_bytes(use_fp8_dsa),
        nb::nemo_batch_kv_sub3_bytes(use_fp8_dsa),
    };
}

// ============================================================================
// RAII Device Buffer & Deterministic PRNG / Comparison Helpers
// ============================================================================
template <typename T>
struct DevBuf {
    T*     ptr   = nullptr;
    size_t count = 0;

    explicit DevBuf(size_t n = 0) { alloc(n); }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void reset() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
        count = 0;
    }

    void alloc(size_t n) {
        reset();
        count = n;
        if (n > 0) CHECK_CUDA(cudaMalloc(&ptr, n * sizeof(T)));
    }

    void h2d(const std::vector<T>& v) {
        if (v.size() > count) alloc(v.size());
        if (!v.empty()) CHECK_CUDA(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    void d2h(std::vector<T>& v) const {
        v.resize(count);
        if (count > 0) CHECK_CUDA(cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void zero() {
        if (ptr && count > 0) CHECK_CUDA(cudaMemset(ptr, 0, count * sizeof(T)));
    }
};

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
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb_v = 0.0;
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
        const double db = static_cast<double>(fb);
        num += (da - db) * (da - db);
        den += db * db;
        dot += da * db;
        na  += da * da;
        nb_v += db * db;
    }
    m.rel_l2  = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    m.cos_sim = (na > 0.0 && nb_v > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb_v))) : 1.0;
    return m;
}

inline DiffMetrics compare_fp16(const __half* got, const __half* ref, size_t n) {
    DiffMetrics m{};
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb_v = 0.0;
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
        const double db = static_cast<double>(fb);
        num += (da - db) * (da - db);
        den += db * db;
        dot += da * db;
        na  += da * da;
        nb_v += db * db;
    }
    m.rel_l2  = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    m.cos_sim = (na > 0.0 && nb_v > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb_v))) : 1.0;
    return m;
}

inline DiffMetrics compare_f32(const float* got, const float* ref, size_t n) {
    DiffMetrics m{};
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb_v = 0.0;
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
        const double db = static_cast<double>(fb);
        num += (da - db) * (da - db);
        den += db * db;
        dot += da * db;
        na  += da * da;
        nb_v += db * db;
    }
    m.rel_l2  = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    m.cos_sim = (na > 0.0 && nb_v > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb_v))) : 1.0;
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

inline float host_philox4x32_10_u01(uint64_t seed, uint32_t pos, uint32_t salt) noexcept {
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
        const uint64_t p0  = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
        const uint64_t p1  = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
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
    return std::min(std::max(u, 1e-7f), 1.0f - 1e-7f);
}

inline uint32_t host_f32_to_sortable(float v) noexcept {
    v += 0.0f; // canonicalize -0.0f -> +0.0f
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Exact CPU reference matching solo `nemo_sample_topk_stage1/stage2` (`nemochonk_ops_kernels.cu`).
inline int32_t cpu_ref_sample_row(
    const float* row, int V,
    const nb::NemoBatchSampleParamsDevice& sp,
    uint32_t pos_u
) {
    const int K = (sp.temperature <= 0.0f) ? 1 : std::max(1, std::min(sp.top_k, nb::kNemoBatchSamplerMaxTopK));
    struct Cand {
        uint32_t key;
        float    val;
        int32_t  idx;
    };
    std::vector<Cand> cands(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        float v = row[i];
        if (!std::isfinite(v)) v = -1e30f;
        cands[static_cast<size_t>(i)] = {host_f32_to_sortable(v), v, i};
    }
    const int keep = std::min(K, V);
    std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(),
                      [](const Cand& a, const Cand& b) {
                          return (a.key != b.key) ? (a.key > b.key) : (a.idx < b.idx);
                      });
    if (sp.temperature <= 0.0f || K <= 1) {
        return cands[0].idx;
    }
    const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
    const float m0 = cands[0].val * inv_t;
    std::vector<float> probs(static_cast<size_t>(keep), 0.0f);
    float sum_p = 0.0f;
    for (int k = 0; k < keep; ++k) {
        const float p = std::exp(cands[static_cast<size_t>(k)].val * inv_t - m0);
        probs[static_cast<size_t>(k)] = p;
        sum_p += p;
    }
    const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
    int eff_k = keep;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        const float thresh = sp.min_p * probs[0];
        int mk = 1;
        for (int k = 1; k < eff_k; ++k) {
            if (probs[static_cast<size_t>(k)] >= thresh) mk = k + 1;
            else break;
        }
        eff_k = mk;
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        float cum = 0.0f;
        int pk = 1;
        for (int k = 0; k < eff_k; ++k) {
            cum += probs[static_cast<size_t>(k)] * inv_sum;
            pk = k + 1;
            if (cum >= sp.top_p) break;
        }
        eff_k = pk;
    }
    const float u = host_philox4x32_10_u01(sp.seed, pos_u, nb::kNemoBatchPhiloxSalt);
    float norm_p = 0.0f;
    for (int k = 0; k < eff_k; ++k) norm_p += probs[static_cast<size_t>(k)];
    const float target = u * norm_p;
    float run = 0.0f;
    int32_t chosen = cands[static_cast<size_t>(eff_k - 1)].idx;
    for (int k = 0; k < eff_k; ++k) {
        run += probs[static_cast<size_t>(k)];
        if (run >= target) {
            chosen = cands[static_cast<size_t>(k)].idx;
            break;
        }
    }
    return chosen;
}

// ============================================================================
// SUITE 1 — Batched GDP Conv1d + Fused Decode & Varlen Parity (Nano H=24 & Mini H=2)
// ============================================================================
static void run_suite1_gdp_parity() {
    std::printf("\n=== [SUITE 1] Batched GDP Conv1d + Fused Decode & Varlen Parity (H=24 & H=2) ===\n");
    constexpr int kMaxSlots = 64;
    constexpr int kNumGdpLayers = 2;
    constexpr int kTestLayer = 1; // non-zero layer offset

    for (int H : {2, 24}) {
        const int dim_q   = H * kGdpDk;
        const int dim_k   = H * kGdpP * kGdpDk;
        const int dim_v   = H * kGdpP * kGdpDv;
        const int dim_tot = dim_q + dim_k + dim_v;
        const int dim_o   = H * kGdpDv;

        const size_t s_layer_bytes    = optc::paged_kv_align_up(static_cast<size_t>(H) * kGdpDv * kGdpDk * sizeof(float));
        const size_t conv_layer_bytes = optc::paged_kv_align_up(3ULL * static_cast<size_t>(dim_tot) * sizeof(__nv_bfloat16));
        const size_t off_gdp_conv     = static_cast<size_t>(kNumGdpLayers) * s_layer_bytes;
        const size_t slot_bytes       = optc::paged_kv_align_up(off_gdp_conv + static_cast<size_t>(kNumGdpLayers) * conv_layer_bytes);

        DevBuf<uint8_t> d_slot0_alias(slot_bytes);
        d_slot0_alias.zero();

        optc::LazySlotStateSlab slab;
        optc::SlotStateSlabConfig scfg{};
        scfg.max_slots        = kMaxSlots;
        scfg.slot_bytes       = slot_bytes;
        scfg.solo_slot0_alias = d_slot0_alias.ptr;
        CHECK(slab.init(scfg), "GDP LazySlotStateSlab::init(H=%d) failed: %s", H, slab.last_error().c_str());

        std::vector<void*> slot_ptrs(kMaxSlots, nullptr);
        for (int s = 0; s < kMaxSlots; ++s) {
            CHECK(slab.acquire_slot(s, slot_ptrs[s], false), "acquire_slot(%d) failed", s);
        }
        CHECK(slot_ptrs[0] == d_slot0_alias.ptr, "GDP Slot[0] zero-copy alias mismatch");
        CHECK(slab.sync_slot_ptrs_to_device(), "sync_slot_ptrs_to_device failed");

        nb::NemoBatchStateSlabDesc sdesc{};
        sdesc.d_slot_ptrs    = slab.d_slot_ptrs();
        sdesc.off_gdp_S      = 0;
        sdesc.gdp_s_bytes    = s_layer_bytes;
        sdesc.off_gdp_conv   = off_gdp_conv;
        sdesc.gdp_conv_bytes = conv_layer_bytes;
        sdesc.n_gdp_layers   = kNumGdpLayers;
        sdesc.max_slots      = kMaxSlots;

        uint32_t rng = 0x11223344u ^ static_cast<uint32_t>(H * 997);
        std::vector<__nv_bfloat16> h_conv_w(static_cast<size_t>(dim_tot) * 4);
        std::vector<float> h_A_log(static_cast<size_t>(H));
        std::vector<float> h_dt_bias(static_cast<size_t>(H));
        std::vector<float> h_o_norm(static_cast<size_t>(dim_o));
        for (auto& v : h_conv_w)  v = __float2bfloat16(rand_sym(rng, 0.45f));
        for (auto& v : h_A_log)   v = rand_sym(rng, 0.8f) - 1.5f;
        for (auto& v : h_dt_bias) v = rand_sym(rng, 0.7f);
        for (auto& v : h_o_norm)  v = 0.6f + std::fabs(rand_sym(rng, 0.8f));

        DevBuf<__nv_bfloat16> d_conv_w(h_conv_w.size()); d_conv_w.h2d(h_conv_w);
        DevBuf<float> d_A_log(H), d_dt_bias(H), d_o_norm(dim_o);
        d_A_log.h2d(h_A_log); d_dt_bias.h2d(h_dt_bias); d_o_norm.h2d(h_o_norm);

        const size_t s_elems    = static_cast<size_t>(H) * kGdpDv * kGdpDk;
        const size_t conv_elems = 3ULL * static_cast<size_t>(dim_tot);

        // --- 1A. Batched Decode across B in {1, 2, 8, 16, 32, 64} ---
        const int buckets[] = {1, 2, 8, 16, 32, 64};
        for (int B : buckets) {
            constexpr int kSteps = 3;
            const int n_real = (B == 1) ? 1 : ((B == 2) ? 1 : (B - (B / 4)));
            std::vector<int32_t> h_row_slots(static_cast<size_t>(B), -1);
            std::vector<bool> used(kMaxSlots, false);
            for (int r = 0; r < n_real; ++r) {
                const int s = (r == 0) ? 0 : ((r * 7 + 3) % (kMaxSlots - 2)) + 1;
                if (!used[static_cast<size_t>(s)]) {
                    h_row_slots[static_cast<size_t>(r)] = s;
                    used[static_cast<size_t>(s)] = true;
                }
            }
            int canary_slot = -1;
            for (int s = kMaxSlots - 1; s >= 1; --s) {
                if (!used[static_cast<size_t>(s)]) { canary_slot = s; break; }
            }
            CHECK(canary_slot >= 0, "No canary slot available");

            // Initialize state for used slots + canary slot
            std::vector<std::vector<float>>         init_S(kMaxSlots);
            std::vector<std::vector<__nv_bfloat16>> init_conv(kMaxSlots);
            auto init_slot = [&](int s) {
                init_S[static_cast<size_t>(s)].resize(s_elems);
                init_conv[static_cast<size_t>(s)].resize(conv_elems);
                for (auto& v : init_S[static_cast<size_t>(s)])    v = rand_sym(rng, 0.25f);
                for (auto& v : init_conv[static_cast<size_t>(s)]) v = __float2bfloat16(rand_sym(rng, 0.4f));
                uint8_t* base = static_cast<uint8_t*>(slot_ptrs[static_cast<size_t>(s)]);
                CHECK_CUDA(cudaMemcpy(base + sdesc.off_gdp_S + static_cast<size_t>(kTestLayer) * sdesc.gdp_s_bytes,
                                      init_S[static_cast<size_t>(s)].data(),
                                      s_elems * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(base + sdesc.off_gdp_conv + static_cast<size_t>(kTestLayer) * sdesc.gdp_conv_bytes,
                                      init_conv[static_cast<size_t>(s)].data(),
                                      conv_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            };
            for (int s = 0; s < kMaxSlots; ++s) {
                if (used[static_cast<size_t>(s)] || s == canary_slot) init_slot(s);
            }

            std::vector<uint8_t> canary_before(slot_bytes);
            CHECK_CUDA(cudaMemcpy(canary_before.data(), slot_ptrs[static_cast<size_t>(canary_slot)],
                                  slot_bytes, cudaMemcpyDeviceToHost));

            DevBuf<int32_t> d_rslots(static_cast<size_t>(B)); d_rslots.h2d(h_row_slots);
            DevBuf<__half>  d_q(static_cast<size_t>(B) * dim_q), d_k(static_cast<size_t>(B) * dim_k),
                            d_v(static_cast<size_t>(B) * dim_v), d_z(static_cast<size_t>(B) * dim_o),
                            d_b(static_cast<size_t>(B) * H * kGdpP), d_a(static_cast<size_t>(B) * H),
                            d_out(static_cast<size_t>(B) * dim_o);
            DevBuf<float>   d_qt(static_cast<size_t>(B) * dim_q), d_kt(static_cast<size_t>(B) * dim_k),
                            d_vt(static_cast<size_t>(B) * dim_v);

            std::vector<std::vector<__half>> st_q(kSteps), st_k(kSteps), st_v(kSteps),
                                             st_z(kSteps), st_b(kSteps), st_a(kSteps), st_out(kSteps);
            for (int st = 0; st < kSteps; ++st) {
                st_q[st].resize(static_cast<size_t>(B) * dim_q);
                st_k[st].resize(static_cast<size_t>(B) * dim_k);
                st_v[st].resize(static_cast<size_t>(B) * dim_v);
                st_z[st].resize(static_cast<size_t>(B) * dim_o);
                st_b[st].resize(static_cast<size_t>(B) * H * kGdpP);
                st_a[st].resize(static_cast<size_t>(B) * H);
                for (auto& x : st_q[st]) x = __float2half(rand_sym(rng, 0.8f));
                for (auto& x : st_k[st]) x = __float2half(rand_sym(rng, 0.8f));
                for (auto& x : st_v[st]) x = __float2half(rand_sym(rng, 0.8f));
                for (auto& x : st_z[st]) x = __float2half(rand_sym(rng, 0.8f));
                for (auto& x : st_b[st]) x = __float2half(rand_sym(rng, 1.2f));
                for (auto& x : st_a[st]) x = __float2half(rand_sym(rng, 1.2f));
                d_q.h2d(st_q[st]); d_k.h2d(st_k[st]); d_v.h2d(st_v[st]);
                d_z.h2d(st_z[st]); d_b.h2d(st_b[st]); d_a.h2d(st_a[st]);

                nb::launch_nemo_batch_gdp_conv1d_silu_decode(
                    d_q.ptr, d_k.ptr, d_v.ptr, d_conv_w.ptr, nullptr,
                    sdesc, kTestLayer, d_rslots.ptr, d_qt.ptr, d_kt.ptr, d_vt.ptr,
                    B, dim_q, dim_k, dim_v);
                nb::launch_nemo_batch_gdp_decode_fused(
                    d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                    d_A_log.ptr, d_dt_bias.ptr, d_o_norm.ptr,
                    sdesc, kTestLayer, d_rslots.ptr, d_out.ptr, B, H, kRmsEps);
                CHECK_CUDA(cudaDeviceSynchronize());
                d_out.d2h(st_out[st]);

                // Verify dummy rows are cleanly zeroed
                for (int r = 0; r < B; ++r) {
                    if (h_row_slots[static_cast<size_t>(r)] < 0) {
                        for (int c = 0; c < dim_o; ++c) {
                            const float v = __half2float(st_out[st][static_cast<size_t>(r) * dim_o + c]);
                            CHECK(v == 0.0f, "GDP decode dummy row r=%d not zeroed (val=%f)", r, v);
                        }
                    }
                }
            }

            // Canary check
            std::vector<uint8_t> canary_after(slot_bytes);
            CHECK_CUDA(cudaMemcpy(canary_after.data(), slot_ptrs[static_cast<size_t>(canary_slot)],
                                  slot_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(canary_before, canary_after) == 0,
                  "GDP decode H=%d B=%d mutated canary slot %d", H, B, canary_slot);

            // Cross-check active rows (all rows for B<=8, representative subset incl. Slot[0] + last for B>8)
            DevBuf<__half>        ds_q(kSteps * dim_q), ds_k(kSteps * dim_k), ds_v(kSteps * dim_v),
                                  ds_z(kSteps * dim_o), ds_b(kSteps * H * kGdpP), ds_a(kSteps * H),
                                  ds_o(kSteps * dim_o);
            DevBuf<float>         ds_qt(kSteps * dim_q), ds_kt(kSteps * dim_k), ds_vt(kSteps * dim_v);
            DevBuf<float>         ds_S(s_elems);
            DevBuf<__nv_bfloat16> ds_conv(conv_elems);

            float max_o_err = 0.0f, max_s_err = 0.0f;
            size_t total_conv_diffs = 0;
            std::vector<int> check_rows;
            for (int r = 0; r < B; ++r) {
                if (h_row_slots[static_cast<size_t>(r)] < 0) continue;
                if (B <= 8 || r == 0 || r == 1 || r == n_real / 2 || r == n_real - 1) check_rows.push_back(r);
            }
            for (int r : check_rows) {
                const int s = h_row_slots[static_cast<size_t>(r)];
                std::vector<__half> sq(kSteps * dim_q), sk(kSteps * dim_k), sv(kSteps * dim_v),
                                    sz(kSteps * dim_o), sb(kSteps * H * kGdpP), sa(kSteps * H);
                for (int st = 0; st < kSteps; ++st) {
                    std::memcpy(sq.data() + static_cast<size_t>(st) * dim_q, st_q[st].data() + static_cast<size_t>(r) * dim_q, dim_q * sizeof(__half));
                    std::memcpy(sk.data() + static_cast<size_t>(st) * dim_k, st_k[st].data() + static_cast<size_t>(r) * dim_k, dim_k * sizeof(__half));
                    std::memcpy(sv.data() + static_cast<size_t>(st) * dim_v, st_v[st].data() + static_cast<size_t>(r) * dim_v, dim_v * sizeof(__half));
                    std::memcpy(sz.data() + static_cast<size_t>(st) * dim_o, st_z[st].data() + static_cast<size_t>(r) * dim_o, dim_o * sizeof(__half));
                    std::memcpy(sb.data() + static_cast<size_t>(st) * H * kGdpP, st_b[st].data() + static_cast<size_t>(r) * H * kGdpP, H * kGdpP * sizeof(__half));
                    std::memcpy(sa.data() + static_cast<size_t>(st) * H, st_a[st].data() + static_cast<size_t>(r) * H, H * sizeof(__half));
                }
                ds_q.h2d(sq); ds_k.h2d(sk); ds_v.h2d(sv); ds_z.h2d(sz); ds_b.h2d(sb); ds_a.h2d(sa);
                ds_S.h2d(init_S[static_cast<size_t>(s)]);
                ds_conv.h2d(init_conv[static_cast<size_t>(s)]);

                for (int st = 0; st < kSteps; ++st) {
                    solo::gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                        ds_q.ptr + static_cast<size_t>(st) * dim_q,
                        ds_k.ptr + static_cast<size_t>(st) * dim_k,
                        ds_v.ptr + static_cast<size_t>(st) * dim_v,
                        d_conv_w.ptr, nullptr,
                        ds_conv.ptr, ds_conv.ptr, nullptr,
                        ds_qt.ptr + static_cast<size_t>(st) * dim_q,
                        ds_kt.ptr + static_cast<size_t>(st) * dim_k,
                        ds_vt.ptr + static_cast<size_t>(st) * dim_v,
                        1, dim_q, dim_k, dim_v);
                    solo::gdp_decode_fused<float, __half, __half>(
                        ds_qt.ptr + static_cast<size_t>(st) * dim_q,
                        ds_kt.ptr + static_cast<size_t>(st) * dim_k,
                        ds_vt.ptr + static_cast<size_t>(st) * dim_v,
                        ds_z.ptr + static_cast<size_t>(st) * dim_o,
                        ds_b.ptr + static_cast<size_t>(st) * H * kGdpP,
                        ds_a.ptr + static_cast<size_t>(st) * H,
                        d_A_log.ptr, d_dt_bias.ptr, d_o_norm.ptr,
                        ds_S.ptr, ds_S.ptr, nullptr,
                        ds_o.ptr + static_cast<size_t>(st) * dim_o,
                        1, H, kRmsEps);
                }
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__half> ref_o; ds_o.d2h(ref_o);
                std::vector<float>  ref_S, got_S(s_elems); ds_S.d2h(ref_S);
                std::vector<__nv_bfloat16> ref_c, got_c(conv_elems); ds_conv.d2h(ref_c);
                uint8_t* base = static_cast<uint8_t*>(slot_ptrs[static_cast<size_t>(s)]);
                CHECK_CUDA(cudaMemcpy(got_S.data(), base + sdesc.off_gdp_S + static_cast<size_t>(kTestLayer) * sdesc.gdp_s_bytes,
                                      s_elems * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_c.data(), base + sdesc.off_gdp_conv + static_cast<size_t>(kTestLayer) * sdesc.gdp_conv_bytes,
                                      conv_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                for (int st = 0; st < kSteps; ++st) {
                    const DiffMetrics dm = compare_fp16(st_out[st].data() + static_cast<size_t>(r) * dim_o,
                                                        ref_o.data() + static_cast<size_t>(st) * dim_o, dim_o);
                    max_o_err = std::max(max_o_err, dm.max_abs);
                    CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 2e-3f && dm.rel_l2 < 1e-3,
                          "GDP decode out mismatch H=%d B=%d r=%d st=%d max_abs=%.3e rel_l2=%.3e",
                          H, B, r, st, dm.max_abs, dm.rel_l2);
                }
                const DiffMetrics ds = compare_f32(got_S.data(), ref_S.data(), s_elems);
                max_s_err = std::max(max_s_err, ds.max_abs);
                CHECK(ds.n_nan_inf == 0 && ds.max_abs <= 1e-4f && ds.rel_l2 < 1e-5,
                      "GDP decode S mismatch H=%d B=%d slot=%d max_abs=%.3e", H, B, s, ds.max_abs);
                const DiffMetrics dc = compare_bf16(got_c.data(), ref_c.data(), conv_elems);
                total_conv_diffs += dc.diff_bits;
                CHECK(dc.n_nan_inf == 0 && dc.diff_bits == 0,
                      "GDP decode conv state mismatch H=%d B=%d slot=%d diff_bits=%zu", H, B, s, dc.diff_bits);
            }
            std::printf("  [PASS] GDP decode H=%2d B=%2d (real=%2d, dummy=%2d): out_err=%.2e S_err=%.2e conv_diffs=%zu canary=0B\n",
                        H, B, n_real, B - n_real, max_o_err, max_s_err, total_conv_diffs);
        }

        // --- 1B. Batched GDP Varlen Prefill (ragged lengths, dummy -1 seq, canary slot) ---
        {
            const std::vector<int32_t> h_seq_slots = {0, 3, -1, 7, 12, 19};
            const std::vector<int32_t> h_seq_lens  = {17, 65, 11, 1, 130, 33}; // sum = 257 <= 512
            const int n_seqs = static_cast<int>(h_seq_slots.size());
            std::vector<int32_t> h_seq_offs(static_cast<size_t>(n_seqs + 1), 0);
            for (int i = 0; i < n_seqs; ++i) h_seq_offs[static_cast<size_t>(i + 1)] = h_seq_offs[static_cast<size_t>(i)] + h_seq_lens[static_cast<size_t>(i)];
            const int R_total = h_seq_offs.back();
            const int canary_slot = 63;

            std::vector<std::vector<float>>         init_S(kMaxSlots);
            std::vector<std::vector<__nv_bfloat16>> init_conv(kMaxSlots);
            for (int s : {0, 3, 7, 12, 19, canary_slot}) {
                init_S[static_cast<size_t>(s)].resize(s_elems);
                init_conv[static_cast<size_t>(s)].resize(conv_elems);
                for (auto& v : init_S[static_cast<size_t>(s)])    v = rand_sym(rng, 0.2f);
                for (auto& v : init_conv[static_cast<size_t>(s)]) v = __float2bfloat16(rand_sym(rng, 0.35f));
                uint8_t* base = static_cast<uint8_t*>(slot_ptrs[static_cast<size_t>(s)]);
                CHECK_CUDA(cudaMemcpy(base + sdesc.off_gdp_S + static_cast<size_t>(kTestLayer) * sdesc.gdp_s_bytes,
                                      init_S[static_cast<size_t>(s)].data(), s_elems * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(base + sdesc.off_gdp_conv + static_cast<size_t>(kTestLayer) * sdesc.gdp_conv_bytes,
                                      init_conv[static_cast<size_t>(s)].data(), conv_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            }
            std::vector<uint8_t> canary_before(slot_bytes);
            CHECK_CUDA(cudaMemcpy(canary_before.data(), slot_ptrs[static_cast<size_t>(canary_slot)], slot_bytes, cudaMemcpyDeviceToHost));

            std::vector<__half> h_q(static_cast<size_t>(R_total) * dim_q), h_k(static_cast<size_t>(R_total) * dim_k),
                                h_v(static_cast<size_t>(R_total) * dim_v), h_z(static_cast<size_t>(R_total) * dim_o),
                                h_b(static_cast<size_t>(R_total) * H * kGdpP), h_a(static_cast<size_t>(R_total) * H);
            for (auto& x : h_q) x = __float2half(rand_sym(rng, 0.8f));
            for (auto& x : h_k) x = __float2half(rand_sym(rng, 0.8f));
            for (auto& x : h_v) x = __float2half(rand_sym(rng, 0.8f));
            for (auto& x : h_z) x = __float2half(rand_sym(rng, 0.8f));
            for (auto& x : h_b) x = __float2half(rand_sym(rng, 1.2f));
            for (auto& x : h_a) x = __float2half(rand_sym(rng, 1.2f));

            DevBuf<__half>  d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size()),
                            d_z(h_z.size()), d_b(h_b.size()), d_a(h_a.size()),
                            d_out(static_cast<size_t>(R_total) * dim_o);
            DevBuf<float>   d_qt(h_q.size()), d_kt(h_k.size()), d_vt(h_v.size());
            DevBuf<int32_t> d_ss(h_seq_slots.size()), d_so(h_seq_offs.size()), d_sl(h_seq_lens.size());
            d_q.h2d(h_q); d_k.h2d(h_k); d_v.h2d(h_v); d_z.h2d(h_z); d_b.h2d(h_b); d_a.h2d(h_a);
            d_ss.h2d(h_seq_slots); d_so.h2d(h_seq_offs); d_sl.h2d(h_seq_lens);

            nb::launch_nemo_batch_gdp_conv1d_silu_varlen(
                d_q.ptr, d_k.ptr, d_v.ptr, d_conv_w.ptr, nullptr,
                sdesc, kTestLayer, d_ss.ptr, d_so.ptr, d_sl.ptr,
                d_qt.ptr, d_kt.ptr, d_vt.ptr, n_seqs, dim_q, dim_k, dim_v);
            nb::launch_nemo_batch_gdp_varlen(
                d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
                d_A_log.ptr, d_dt_bias.ptr, d_o_norm.ptr,
                sdesc, kTestLayer, d_ss.ptr, d_so.ptr, d_sl.ptr,
                d_out.ptr, n_seqs, H, kRmsEps);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__half> got_out; d_out.d2h(got_out);
            std::vector<uint8_t> canary_after(slot_bytes);
            CHECK_CUDA(cudaMemcpy(canary_after.data(), slot_ptrs[static_cast<size_t>(canary_slot)], slot_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(canary_before, canary_after) == 0, "GDP varlen mutated canary slot");

            float max_o_err = 0.0f, max_s_err = 0.0f;
            size_t total_conv_diffs = 0;
            for (int si = 0; si < n_seqs; ++si) {
                const int s   = h_seq_slots[static_cast<size_t>(si)];
                const int r0  = h_seq_offs[static_cast<size_t>(si)];
                const int len = h_seq_lens[static_cast<size_t>(si)];
                if (s < 0) continue;

                // Compare against sequential solo T=1 steps (0-drift reference!)
                DevBuf<float>         ds_S(s_elems); ds_S.h2d(init_S[static_cast<size_t>(s)]);
                DevBuf<__nv_bfloat16> ds_conv(conv_elems); ds_conv.h2d(init_conv[static_cast<size_t>(s)]);
                DevBuf<__half>        ds_q(static_cast<size_t>(len) * dim_q), ds_k(static_cast<size_t>(len) * dim_k),
                                      ds_v(static_cast<size_t>(len) * dim_v), ds_z(static_cast<size_t>(len) * dim_o),
                                      ds_b(static_cast<size_t>(len) * H * kGdpP), ds_a(static_cast<size_t>(len) * H),
                                      ds_o(static_cast<size_t>(len) * dim_o);
                DevBuf<float>         ds_qt(static_cast<size_t>(len) * dim_q), ds_kt(static_cast<size_t>(len) * dim_k),
                                      ds_vt(static_cast<size_t>(len) * dim_v);
                CHECK_CUDA(cudaMemcpy(ds_q.ptr, h_q.data() + static_cast<size_t>(r0) * dim_q, static_cast<size_t>(len) * dim_q * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(ds_k.ptr, h_k.data() + static_cast<size_t>(r0) * dim_k, static_cast<size_t>(len) * dim_k * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(ds_v.ptr, h_v.data() + static_cast<size_t>(r0) * dim_v, static_cast<size_t>(len) * dim_v * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(ds_z.ptr, h_z.data() + static_cast<size_t>(r0) * dim_o, static_cast<size_t>(len) * dim_o * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(ds_b.ptr, h_b.data() + static_cast<size_t>(r0) * H * kGdpP, static_cast<size_t>(len) * H * kGdpP * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(ds_a.ptr, h_a.data() + static_cast<size_t>(r0) * H, static_cast<size_t>(len) * H * sizeof(__half), cudaMemcpyHostToDevice));

                solo::gdp_causal_conv1d_silu<__half, __nv_bfloat16, __nv_bfloat16, float>(
                    ds_q.ptr, ds_k.ptr, ds_v.ptr, d_conv_w.ptr, nullptr,
                    ds_conv.ptr, ds_conv.ptr, nullptr, ds_qt.ptr, ds_kt.ptr, ds_vt.ptr,
                    len, dim_q, dim_k, dim_v);
                // Run sequential solo T=1 fused steps (exact match to varlen sequential recurrence!)
                for (int t = 0; t < len; ++t) {
                    solo::gdp_decode_fused<float, __half, __half>(
                        ds_qt.ptr + static_cast<size_t>(t) * dim_q,
                        ds_kt.ptr + static_cast<size_t>(t) * dim_k,
                        ds_vt.ptr + static_cast<size_t>(t) * dim_v,
                        ds_z.ptr + static_cast<size_t>(t) * dim_o,
                        ds_b.ptr + static_cast<size_t>(t) * H * kGdpP,
                        ds_a.ptr + static_cast<size_t>(t) * H,
                        d_A_log.ptr, d_dt_bias.ptr, d_o_norm.ptr,
                        ds_S.ptr, ds_S.ptr, nullptr,
                        ds_o.ptr + static_cast<size_t>(t) * dim_o,
                        1, H, kRmsEps);
                }
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__half> ref_o; ds_o.d2h(ref_o);
                std::vector<float>  ref_S, got_S(s_elems); ds_S.d2h(ref_S);
                std::vector<__nv_bfloat16> ref_c, got_c(conv_elems); ds_conv.d2h(ref_c);
                uint8_t* base = static_cast<uint8_t*>(slot_ptrs[static_cast<size_t>(s)]);
                CHECK_CUDA(cudaMemcpy(got_S.data(), base + sdesc.off_gdp_S + static_cast<size_t>(kTestLayer) * sdesc.gdp_s_bytes,
                                      s_elems * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_c.data(), base + sdesc.off_gdp_conv + static_cast<size_t>(kTestLayer) * sdesc.gdp_conv_bytes,
                                      conv_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                const DiffMetrics dm = compare_fp16(got_out.data() + static_cast<size_t>(r0) * dim_o,
                                                    ref_o.data(), static_cast<size_t>(len) * dim_o);
                max_o_err = std::max(max_o_err, dm.max_abs);
                CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 2e-3f && dm.rel_l2 < 1e-3,
                      "GDP varlen out mismatch H=%d seq=%d len=%d max_abs=%.3e rel_l2=%.3e",
                      H, si, len, dm.max_abs, dm.rel_l2);
                const DiffMetrics ds = compare_f32(got_S.data(), ref_S.data(), s_elems);
                max_s_err = std::max(max_s_err, ds.max_abs);
                CHECK(ds.n_nan_inf == 0 && ds.max_abs <= 1e-4f && ds.rel_l2 < 1e-5,
                      "GDP varlen S mismatch H=%d seq=%d max_abs=%.3e", H, si, ds.max_abs);
                const DiffMetrics dc = compare_bf16(got_c.data(), ref_c.data(), conv_elems);
                total_conv_diffs += dc.diff_bits;
                CHECK(dc.n_nan_inf == 0 && dc.diff_bits == 0,
                      "GDP varlen conv mismatch H=%d seq=%d diff_bits=%zu", H, si, dc.diff_bits);
            }
            std::printf("  [PASS] GDP varlen H=%2d R=%d (n_seqs=%d incl. dummy -1): out_err=%.2e S_err=%.2e conv_diffs=%zu canary=0B\n",
                        H, R_total, n_seqs, max_o_err, max_s_err, total_conv_diffs);
        }
    }
}

// ============================================================================
// SUITE 2 — Batched QSA NoPE MQA Scatter + Decode + Varlen Parity
//           (FP16/K8V8/K4V4 x Hq=16 & Hq=2, Dense <= topk & Sparse > topk)
// ============================================================================
static void run_suite2_qsa_parity() {
    std::printf("\n=== [SUITE 2] Batched QSA NoPE MQA Parity (FP16/K8V8/K4V4 x Hq={16,2}, Dense & Sparse) ===\n");
    constexpr int kNumQsaLayers = 2;
    constexpr int kTestQi       = 1;
    constexpr int kMaxSlots     = 8;
    constexpr int kMaxPagesSlot = 6;
    constexpr int kTotalPages   = 24;

    uint32_t rng = 0x22334455u;

    for (nb::NemoBatchKvMode mode : {nb::NEMO_KV_FP16, nb::NEMO_KV_K8V8, nb::NEMO_KV_K4V4}) {
        // Real 4-sub-tensor VmmPagedBlockPool
        optc::VmmPagedBlockPool pool;
        optc::PagedKvPoolConfig pcfg{};
        pcfg.max_slots          = kMaxSlots;
        pcfg.max_pages_per_slot = kMaxPagesSlot;
        pcfg.total_pages        = kTotalPages;
        pcfg.page_tokens        = kPageTokens;
        pcfg.num_layers         = kNumQsaLayers;
        pcfg.num_sub_tensors    = nb::nemo_batch_kv_num_sub_tensors(true);
        pcfg.sub_tensor_bytes   = make_sub_bytes(mode, true);
        CHECK(pool.init(pcfg), "QSA VmmPagedBlockPool::init(%s) failed: %s", kv_mode_name(mode), pool.last_error().c_str());

        // Allocate shuffled non-identity pages:
        //   slot 0: 5 pages (sparse history = 2304 > topk=2048)
        //   slot 1: 2 pages (dense history = 640 <= 2048, AND > mini topk=16!)
        //   slot 2: 5 pages (sparse history = 2304)
        //   slot 5: 1 canary page (never touched!)
        std::vector<int32_t> tmp_p, p0, p1, p2, p5;
        CHECK(pool.alloc_pages_for_slot(7, 3, tmp_p), "alloc tmp pages failed");
        for (int r = 0; r < 5; ++r) {
            if (r == 0) CHECK(pool.alloc_pages_for_slot(5, 1, p5), "alloc canary failed");
            CHECK(pool.alloc_pages_for_slot(2, 1, p2), "alloc slot 2 failed");
            if (r == 1) pool.release_slot_pages(7, 0, false);
            if (r < 2) CHECK(pool.alloc_pages_for_slot(1, 1, p1), "alloc slot 1 failed");
            CHECK(pool.alloc_pages_for_slot(0, 1, p0), "alloc slot 0 failed");
        }
        CHECK(pool.sync_all_block_tables_to_device(), "sync_all_block_tables_to_device failed");
        const nb::NemoBatchKvPoolDesc kv_desc = to_kv_desc(pool.device_view());
        const size_t page_bytes = pool.stats().page_stride_bytes;

        std::vector<uint8_t> canary_before(page_bytes);
        CHECK_CUDA(cudaMemcpy(canary_before.data(), kv_desc.pool_base + static_cast<size_t>(p5[0]) * page_bytes,
                              page_bytes, cudaMemcpyDeviceToHost));

        // Populate history for slot 0 (2304 toks), slot 1 (640 toks), slot 2 (2304 toks)
        const int hist_slots[3] = {0, 1, 2};
        const int hist_lens[3]  = {2304, 640, 2304};
        std::vector<std::vector<__half>> h_K_hist(3), h_V_hist(3);
        for (int si = 0; si < 3; ++si) {
            const int L = hist_lens[si];
            h_K_hist[si].resize(static_cast<size_t>(L) * kQsaD);
            h_V_hist[si].resize(static_cast<size_t>(L) * kQsaD);
            for (auto& x : h_K_hist[si]) x = __float2half(rand_sym(rng, 1.0f));
            for (auto& x : h_V_hist[si]) x = __float2half(rand_sym(rng, 0.7f));

            // Scatter in chunks of 512 via batched scatter
            for (int off = 0; off < L; off += 512) {
                const int n = std::min(512, L - off);
                std::vector<int32_t> rs(static_cast<size_t>(n), hist_slots[si]);
                std::vector<int32_t> rp(static_cast<size_t>(n));
                for (int i = 0; i < n; ++i) rp[static_cast<size_t>(i)] = off + i;
                DevBuf<__half> d_k(static_cast<size_t>(n) * kQsaD), d_v(static_cast<size_t>(n) * kQsaD);
                CHECK_CUDA(cudaMemcpy(d_k.ptr, h_K_hist[si].data() + static_cast<size_t>(off) * kQsaD,
                                      static_cast<size_t>(n) * kQsaD * sizeof(__half), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_v.ptr, h_V_hist[si].data() + static_cast<size_t>(off) * kQsaD,
                                      static_cast<size_t>(n) * kQsaD * sizeof(__half), cudaMemcpyHostToDevice));
                DevBuf<int32_t> d_rs(n), d_rp(n);
                d_rs.h2d(rs); d_rp.h2d(rp);
                nb::launch_nemo_batch_qsa_kv_scatter(d_k.ptr, d_v.ptr, kv_desc, kTestQi, d_rs.ptr, d_rp.ptr, n, mode);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Populate matching solo contiguous reference pages for slot 0 (5 pages) and slot 1 (2 pages)
        const int solo_pages[2] = {5, 2};
        std::array<DevBuf<__half>, 2>  d_sKf16, d_sVf16;
        std::array<DevBuf<int8_t>, 2>  d_sKi8, d_sVi8;
        std::array<DevBuf<uint8_t>, 2> d_sKu4, d_sVu4;
        std::array<DevBuf<float>, 2>   d_sKsc, d_sVsc;
        std::array<DevBuf<int32_t>, 2> d_sPt;

        for (int si = 0; si < 2; ++si) {
            const int P = solo_pages[si];
            const int L = hist_lens[si];
            std::vector<int32_t> h_pt(static_cast<size_t>(P));
            std::iota(h_pt.begin(), h_pt.end(), 0);
            d_sPt[si].h2d(h_pt);
            DevBuf<__half>  d_k(h_K_hist[si].size()), d_v(h_V_hist[si].size());
            d_k.h2d(h_K_hist[si]); d_v.h2d(h_V_hist[si]);
            std::vector<int32_t> h_pos(static_cast<size_t>(L));
            std::iota(h_pos.begin(), h_pos.end(), 0);
            DevBuf<int32_t> d_pos(L); d_pos.h2d(h_pos);

            if (mode == nb::NEMO_KV_FP16) {
                d_sKf16[si].alloc(static_cast<size_t>(P) * kPageTokens * kQsaD); d_sKf16[si].zero();
                d_sVf16[si].alloc(static_cast<size_t>(P) * kPageTokens * kQsaD); d_sVf16[si].zero();
                solo::nope_mqa_kv_scatter<__half>(d_k.ptr, d_v.ptr, d_sKf16[si].ptr, d_sVf16[si].ptr,
                                                  nullptr, nullptr, nullptr, nullptr, d_sPt[si].ptr, d_pos.ptr, L);
            } else if (mode == nb::NEMO_KV_K8V8) {
                d_sKi8[si].alloc(static_cast<size_t>(P) * kPageTokens * kQsaD); d_sKi8[si].zero();
                d_sVi8[si].alloc(static_cast<size_t>(P) * kPageTokens * kQsaD); d_sVi8[si].zero();
                d_sKsc[si].alloc(static_cast<size_t>(P) * kPageTokens); d_sKsc[si].zero();
                d_sVsc[si].alloc(static_cast<size_t>(P) * kPageTokens); d_sVsc[si].zero();
                solo::nope_mqa_kv_scatter<__half>(d_k.ptr, d_v.ptr, nullptr, nullptr,
                                                  d_sKi8[si].ptr, d_sVi8[si].ptr, d_sKsc[si].ptr, d_sVsc[si].ptr,
                                                  d_sPt[si].ptr, d_pos.ptr, L);
            } else {
                d_sKu4[si].alloc(static_cast<size_t>(P) * kPageTokens * (kQsaD / 2)); d_sKu4[si].zero();
                d_sVu4[si].alloc(static_cast<size_t>(P) * kPageTokens * (kQsaD / 2)); d_sVu4[si].zero();
                d_sKsc[si].alloc(static_cast<size_t>(P) * kPageTokens); d_sKsc[si].zero();
                d_sVsc[si].alloc(static_cast<size_t>(P) * kPageTokens); d_sVsc[si].zero();
                solo::nope_mqa_kv_scatter_k4v4<__half>(d_k.ptr, d_v.ptr, d_sKu4[si].ptr, d_sVu4[si].ptr,
                                                       d_sKsc[si].ptr, d_sVsc[si].ptr, d_sPt[si].ptr, d_pos.ptr, L);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Verify bit-exact scatter parity on slot 0 physical pages vs solo!
        {
            const size_t half_b = nb::nemo_batch_kv_half_bytes(mode);
            const size_t sc_b   = nb::nemo_batch_kv_scale_half_bytes();
            size_t scatter_byte_diffs = 0;
            for (int lp = 0; lp < 4; ++lp) { // first 4 full pages = 2048 toks
                const int phys = p0[static_cast<size_t>(lp)];
                const size_t base = static_cast<size_t>(phys) * kv_desc.page_stride_bytes
                                  + static_cast<size_t>(kTestQi) * kv_desc.layer_stride_bytes;
                std::vector<uint8_t> bk(half_b), bv(half_b), sk(half_b), sv(half_b);
                CHECK_CUDA(cudaMemcpy(bk.data(), kv_desc.pool_base + base + kv_desc.sub_offsets[0], half_b, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(bv.data(), kv_desc.pool_base + base + kv_desc.sub_offsets[0] + half_b, half_b, cudaMemcpyDeviceToHost));
                const uint8_t* solo_k = (mode == nb::NEMO_KV_FP16) ? reinterpret_cast<const uint8_t*>(d_sKf16[0].ptr)
                                      : (mode == nb::NEMO_KV_K8V8) ? reinterpret_cast<const uint8_t*>(d_sKi8[0].ptr)
                                                                   : d_sKu4[0].ptr;
                const uint8_t* solo_v = (mode == nb::NEMO_KV_FP16) ? reinterpret_cast<const uint8_t*>(d_sVf16[0].ptr)
                                      : (mode == nb::NEMO_KV_K8V8) ? reinterpret_cast<const uint8_t*>(d_sVi8[0].ptr)
                                                                   : d_sVu4[0].ptr;
                CHECK_CUDA(cudaMemcpy(sk.data(), solo_k + static_cast<size_t>(lp) * half_b, half_b, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(sv.data(), solo_v + static_cast<size_t>(lp) * half_b, half_b, cudaMemcpyDeviceToHost));
                scatter_byte_diffs += count_byte_diffs(bk, sk) + count_byte_diffs(bv, sv);
                if (mode != nb::NEMO_KV_FP16) {
                    std::vector<uint8_t> bks(sc_b), bvs(sc_b), sks(sc_b), svs(sc_b);
                    CHECK_CUDA(cudaMemcpy(bks.data(), kv_desc.pool_base + base + kv_desc.sub_offsets[1], sc_b, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(bvs.data(), kv_desc.pool_base + base + kv_desc.sub_offsets[1] + sc_b, sc_b, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(sks.data(), reinterpret_cast<const uint8_t*>(d_sKsc[0].ptr) + static_cast<size_t>(lp) * sc_b, sc_b, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(svs.data(), reinterpret_cast<const uint8_t*>(d_sVsc[0].ptr) + static_cast<size_t>(lp) * sc_b, sc_b, cudaMemcpyDeviceToHost));
                    scatter_byte_diffs += count_byte_diffs(bks, sks) + count_byte_diffs(bvs, svs);
                }
            }
            CHECK(scatter_byte_diffs == 0, "QSA scatter (%s) byte mismatch vs solo: %zu", kv_mode_name(mode), scatter_byte_diffs);
        }

        // Test BOTH Hq = 16 (Nano-95B, topk=2048) AND Hq = 2 (Mini, topk=16)!
        for (int Hq : {16, 2}) {
            const int topk = (Hq == 16) ? 2048 : 16;
            // Batch of B=4 rows:
            //   row 0: slot 0, pos = 2303 (sparse: 2304 > topk!)
            //   row 1: slot 1, pos = (Hq==16 ? 639 : 11) (dense: <= topk!)
            //   row 2: dummy slot -1, pos = 0
            //   row 3: slot 1, pos = 639 (for Hq=2: sparse 640 > 16; for Hq=16: dense 640 <= 2048)
            const int B = 4;
            const std::vector<int32_t> h_rslots = {0, 1, -1, 1};
            const std::vector<int32_t> h_rpos   = {2303, (Hq == 16) ? 639 : 11, 0, 639};

            // Deterministic sparse topk indices (strictly within [0..pos]) for each row
            std::vector<int32_t> h_sparse(static_cast<size_t>(B) * topk, -1);
            for (int r = 0; r < B; ++r) {
                if (h_rslots[static_cast<size_t>(r)] < 0) continue;
                const int clen = h_rpos[static_cast<size_t>(r)] + 1;
                if (clen > topk) {
                    // Pick deterministic stride-spread unique indices in [0..clen-1]
                    for (int k = 0; k < topk; ++k) {
                        h_sparse[static_cast<size_t>(r) * topk + k] = (k * 17 + r * 31) % clen;
                    }
                }
            }

            std::vector<__half> h_Q(static_cast<size_t>(B) * Hq * kQsaD);
            for (auto& x : h_Q) x = __float2half(rand_sym(rng, 0.9f));

            DevBuf<__half>  d_Q(h_Q.size()), d_out_dec(h_Q.size()), d_out_var(h_Q.size());
            DevBuf<int32_t> d_rs(B), d_rp(B), d_sp(h_sparse.size());
            d_Q.h2d(h_Q); d_rs.h2d(h_rslots); d_rp.h2d(h_rpos); d_sp.h2d(h_sparse);

            const int n_splits = nb::nemo_batch_qsa_decode_splits(B);
            DevBuf<uint8_t> d_scratch(nb::nemo_batch_qsa_decode_scratch_bytes(B, Hq, n_splits));

            nb::launch_nemo_batch_qsa_decode(
                d_Q.ptr, kv_desc, kTestQi, d_rs.ptr, d_rp.ptr, d_sp.ptr, topk,
                d_scratch.ptr, d_out_dec.ptr, B, Hq, n_splits, mode, kAttnScale);
            nb::launch_nemo_batch_qsa_varlen_prefill(
                d_Q.ptr, kv_desc, kTestQi, d_rs.ptr, d_rp.ptr, d_sp.ptr, topk,
                d_out_var.ptr, B, Hq, mode, kAttnScale);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__half> got_dec, got_var;
            d_out_dec.d2h(got_dec);
            d_out_var.d2h(got_var);

            // Verify dummy row 2 is zeroed in decode & finite/zeroed in varlen
            for (int i = 0; i < Hq * kQsaD; ++i) {
                CHECK(__half2float(got_dec[static_cast<size_t>(2) * Hq * kQsaD + i]) == 0.0f,
                      "QSA decode dummy row not zeroed");
                CHECK(std::isfinite(__half2float(got_var[static_cast<size_t>(2) * Hq * kQsaD + i])),
                      "QSA varlen dummy row non-finite");
            }

            // Cross-check active rows 0, 1, 3 against solo nope_mqa_decode / nope_mqa_decode_k4v4
            float max_dec_err = 0.0f, max_var_err = 0.0f;
            for (int r : {0, 1, 3}) {
                const int si   = (h_rslots[static_cast<size_t>(r)] == 0) ? 0 : 1;
                const int pos  = h_rpos[static_cast<size_t>(r)];
                const bool use_sp = (pos + 1 > topk);
                DevBuf<int32_t> d_pos1(1); d_pos1.h2d({pos});
                DevBuf<int32_t> d_sp1(use_sp ? topk : 1);
                if (use_sp) {
                    CHECK_CUDA(cudaMemcpy(d_sp1.ptr, h_sparse.data() + static_cast<size_t>(r) * topk,
                                          static_cast<size_t>(topk) * sizeof(int32_t), cudaMemcpyHostToDevice));
                }

                std::vector<__half> ref_row(static_cast<size_t>(Hq) * kQsaD);
                if (mode == nb::NEMO_KV_K4V4) {
                    DevBuf<__half> d_q1(static_cast<size_t>(Hq) * kQsaD), d_o1(static_cast<size_t>(Hq) * kQsaD);
                    CHECK_CUDA(cudaMemcpy(d_q1.ptr, h_Q.data() + static_cast<size_t>(r) * Hq * kQsaD,
                                          static_cast<size_t>(Hq) * kQsaD * sizeof(__half), cudaMemcpyHostToDevice));
                    DevBuf<uint8_t> d_s_sc(solo::nope_mqa_decode_scratch_bytes(1, Hq, kQsaD, 16));
                    solo::nope_mqa_decode_k4v4<__half, __half>(
                        d_q1.ptr, d_sKu4[si].ptr, d_sVu4[si].ptr, d_sKsc[si].ptr, d_sVsc[si].ptr,
                        d_sPt[si].ptr, d_pos1.ptr, use_sp ? d_sp1.ptr : nullptr, topk,
                        d_s_sc.ptr, d_o1.ptr, 1, Hq, 16, kAttnScale);
                    CHECK_CUDA(cudaDeviceSynchronize());
                    d_o1.d2h(ref_row);
                } else {
                    // Solo FP16/K8V8 decode expects Hq=16; pad Q to 16 heads when Hq==2!
                    std::vector<__half> q_pad(16ULL * kQsaD, __float2half(0.0f));
                    std::memcpy(q_pad.data(), h_Q.data() + static_cast<size_t>(r) * Hq * kQsaD,
                                static_cast<size_t>(Hq) * kQsaD * sizeof(__half));
                    DevBuf<__half> d_q16(16ULL * kQsaD), d_o16(16ULL * kQsaD);
                    d_q16.h2d(q_pad);
                    DevBuf<uint8_t> d_s_sc(solo::nope_mqa_decode_scratch_bytes(1, 16, kQsaD, 16));
                    if (mode == nb::NEMO_KV_FP16) {
                        solo::nope_mqa_decode<false, __half, __half>(
                            d_q16.ptr, d_sKf16[si].ptr, d_sVf16[si].ptr, nullptr, nullptr, nullptr, nullptr,
                            d_sPt[si].ptr, d_pos1.ptr, use_sp ? d_sp1.ptr : nullptr, topk,
                            d_s_sc.ptr, d_o16.ptr, 1, 16, kAttnScale);
                    } else {
                        solo::nope_mqa_decode<true, __half, __half>(
                            d_q16.ptr, nullptr, nullptr, d_sKi8[si].ptr, d_sVi8[si].ptr, d_sKsc[si].ptr, d_sVsc[si].ptr,
                            d_sPt[si].ptr, d_pos1.ptr, use_sp ? d_sp1.ptr : nullptr, topk,
                            d_s_sc.ptr, d_o16.ptr, 1, 16, kAttnScale);
                    }
                    CHECK_CUDA(cudaDeviceSynchronize());
                    std::vector<__half> o16; d_o16.d2h(o16);
                    std::memcpy(ref_row.data(), o16.data(), static_cast<size_t>(Hq) * kQsaD * sizeof(__half));
                }

                const DiffMetrics dm_dec = compare_fp16(got_dec.data() + static_cast<size_t>(r) * Hq * kQsaD,
                                                        ref_row.data(), static_cast<size_t>(Hq) * kQsaD);
                const DiffMetrics dm_var = compare_fp16(got_var.data() + static_cast<size_t>(r) * Hq * kQsaD,
                                                        ref_row.data(), static_cast<size_t>(Hq) * kQsaD);
                max_dec_err = std::max(max_dec_err, dm_dec.max_abs);
                max_var_err = std::max(max_var_err, dm_var.max_abs);
                CHECK(dm_dec.n_nan_inf == 0 && dm_dec.max_abs <= 2e-3f && dm_dec.cos_sim > 0.9999,
                      "QSA decode (%s Hq=%d r=%d sparse=%d) err=%.3e cos=%.6f",
                      kv_mode_name(mode), Hq, r, (int)use_sp, dm_dec.max_abs, dm_dec.cos_sim);
                CHECK(dm_var.n_nan_inf == 0 && dm_var.max_abs <= 3e-3f && dm_var.cos_sim > 0.9998,
                      "QSA varlen (%s Hq=%d r=%d sparse=%d) err=%.3e cos=%.6f",
                      kv_mode_name(mode), Hq, r, (int)use_sp, dm_var.max_abs, dm_var.cos_sim);
            }
            std::printf("  [PASS] QSA %-4s Hq=%2d (topk=%4d, dense+sparse+dummy): scatter=0B dec_err=%.2e var_err=%.2e\n",
                        kv_mode_name(mode), Hq, topk, max_dec_err, max_var_err);
        }

        // Verify canary page untouched
        std::vector<uint8_t> canary_after(page_bytes);
        CHECK_CUDA(cudaMemcpy(canary_after.data(), kv_desc.pool_base + static_cast<size_t>(p5[0]) * page_bytes,
                              page_bytes, cudaMemcpyDeviceToHost));
        CHECK(count_byte_diffs(canary_before, canary_after) == 0, "QSA (%s) mutated canary page", kv_mode_name(mode));
    }
}

// ============================================================================
// SUITE 3 — Batched FP8-DSA & FP16-DSA Paged Score + Radix Top-K Parity
// ============================================================================
static void run_suite3_dsa_parity() {
    std::printf("\n=== [SUITE 3] Batched FP8-DSA & FP16-DSA Paged Score + Radix Top-K Parity ===\n");
    constexpr int kNumQsaLayers = 2;
    constexpr int kTestQi       = 1;
    constexpr int kMaxSlots     = 8;
    constexpr int kMaxPagesSlot = 6;
    constexpr int kTotalPages   = 20;
    constexpr int kKvLen        = 2560; // 5 pages > 2048
    constexpr int kTopK         = 2048;

    uint32_t rng = 0x33445566u;
    std::vector<float> h_kn_w(kIdxD), h_kn_b(kIdxD);
    for (int d = 0; d < kIdxD; ++d) {
        h_kn_w[static_cast<size_t>(d)] = 0.8f + rand_sym(rng, 0.25f);
        h_kn_b[static_cast<size_t>(d)] = rand_sym(rng, 0.2f);
    }
    DevBuf<float> d_kn_w(kIdxD), d_kn_b(kIdxD);
    d_kn_w.h2d(h_kn_w); d_kn_b.h2d(h_kn_b);

    std::vector<__half> h_kraw0(static_cast<size_t>(kKvLen) * kIdxD);
    std::vector<__half> h_kraw1(static_cast<size_t>(kKvLen) * kIdxD);
    for (auto& x : h_kraw0) x = __float2half(rand_sym(rng, 1.2f));
    for (auto& x : h_kraw1) x = __float2half(rand_sym(rng, 1.2f));

    for (bool use_fp8 : {true, false}) {
        optc::VmmPagedBlockPool pool;
        optc::PagedKvPoolConfig pcfg{};
        pcfg.max_slots          = kMaxSlots;
        pcfg.max_pages_per_slot = kMaxPagesSlot;
        pcfg.total_pages        = kTotalPages;
        pcfg.page_tokens        = kPageTokens;
        pcfg.num_layers         = kNumQsaLayers;
        pcfg.num_sub_tensors    = nb::nemo_batch_kv_num_sub_tensors(use_fp8);
        pcfg.sub_tensor_bytes   = make_sub_bytes(nb::NEMO_KV_K8V8, use_fp8);
        CHECK(pool.init(pcfg), "DSA VmmPagedBlockPool::init(fp8=%d) failed", (int)use_fp8);

        std::vector<int32_t> p0, p1, p5;
        CHECK(pool.alloc_pages_for_slot(5, 1, p5), "alloc canary failed");
        for (int r = 0; r < 5; ++r) {
            CHECK(pool.alloc_pages_for_slot(1, 1, p1), "alloc slot 1 failed");
            CHECK(pool.alloc_pages_for_slot(0, 1, p0), "alloc slot 0 failed");
        }
        CHECK(pool.sync_all_block_tables_to_device(), "sync_all_block_tables_to_device failed");
        const nb::NemoBatchKvPoolDesc kv_desc = to_kv_desc(pool.device_view());
        const size_t page_bytes = pool.stats().page_stride_bytes;
        std::vector<uint8_t> canary_before(page_bytes);
        CHECK_CUDA(cudaMemcpy(canary_before.data(), kv_desc.pool_base + static_cast<size_t>(p5[0]) * page_bytes,
                              page_bytes, cudaMemcpyDeviceToHost));

        // Scatter both slots via batched DSA K scatter
        auto scatter_slot = [&](int slot_id, const std::vector<__half>& h_kr) {
            for (int off = 0; off < kKvLen; off += 512) {
                const int n = std::min(512, kKvLen - off);
                std::vector<int32_t> rs(static_cast<size_t>(n), slot_id), rp(static_cast<size_t>(n));
                for (int i = 0; i < n; ++i) rp[static_cast<size_t>(i)] = off + i;
                DevBuf<__half> d_kr(static_cast<size_t>(n) * kIdxD);
                CHECK_CUDA(cudaMemcpy(d_kr.ptr, h_kr.data() + static_cast<size_t>(off) * kIdxD,
                                      static_cast<size_t>(n) * kIdxD * sizeof(__half), cudaMemcpyHostToDevice));
                DevBuf<int32_t> d_rs(n), d_rp(n); d_rs.h2d(rs); d_rp.h2d(rp);
                if (use_fp8) {
                    nb::launch_nemo_batch_dsa_k_ln_quant_scatter_fp8(
                        d_kr.ptr, d_kn_w.ptr, d_kn_b.ptr, kv_desc, kTestQi, d_rs.ptr, d_rp.ptr, n, kDsaLnEps);
                } else {
                    nb::launch_nemo_batch_dsa_k_ln_scatter_fp16(
                        d_kr.ptr, d_kn_w.ptr, d_kn_b.ptr, kv_desc, kTestQi, d_rs.ptr, d_rp.ptr, n, kDsaLnEps);
                }
            }
        };
        scatter_slot(0, h_kraw0);
        scatter_slot(1, h_kraw1);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Populate solo reference pages for slot 0 and slot 1
        std::vector<int32_t> h_spt(5); std::iota(h_spt.begin(), h_spt.end(), 0);
        DevBuf<int32_t> d_spt(5); d_spt.h2d(h_spt);
        std::vector<int32_t> h_allpos(kKvLen); std::iota(h_allpos.begin(), h_allpos.end(), 0);
        DevBuf<int32_t> d_allpos(kKvLen); d_allpos.h2d(h_allpos);

        std::array<DevBuf<uint8_t>, 2> d_sKfp8, d_sKue8;
        std::array<DevBuf<__half>, 2>  d_sKf16;
        for (int si = 0; si < 2; ++si) {
            DevBuf<__half> d_kr(static_cast<size_t>(kKvLen) * kIdxD);
            d_kr.h2d(si == 0 ? h_kraw0 : h_kraw1);
            if (use_fp8) {
                d_sKfp8[si].alloc(5ULL * kPageTokens * kIdxD); d_sKfp8[si].zero();
                d_sKue8[si].alloc(5ULL * kPageTokens);         d_sKue8[si].zero();
                solo::dsa_k_ln_quant_scatter_fp8<__half>(
                    d_kr.ptr, d_kn_w.ptr, d_kn_b.ptr, d_sKfp8[si].ptr, d_sKue8[si].ptr,
                    d_spt.ptr, d_allpos.ptr, kKvLen, kDsaLnEps);
            } else {
                d_sKf16[si].alloc(5ULL * kPageTokens * kIdxD); d_sKf16[si].zero();
                solo::dsa_knorm_scatter<__half>(
                    d_kr.ptr, d_kn_w.ptr, d_kn_b.ptr, d_sKf16[si].ptr,
                    d_spt.ptr, d_allpos.ptr, kKvLen, kDsaLnEps);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Verify bit-exact DSA K scatter vs solo on slot 0
        {
            const size_t s2b = nb::nemo_batch_kv_sub2_bytes(use_fp8);
            const size_t s3b = nb::nemo_batch_kv_sub3_bytes(use_fp8);
            size_t diffs = 0;
            for (int lp = 0; lp < 5; ++lp) {
                const size_t base = static_cast<size_t>(p0[static_cast<size_t>(lp)]) * kv_desc.page_stride_bytes
                                  + static_cast<size_t>(kTestQi) * kv_desc.layer_stride_bytes;
                std::vector<uint8_t> b2(s2b), s2(s2b);
                CHECK_CUDA(cudaMemcpy(b2.data(), kv_desc.pool_base + base + kv_desc.sub_offsets[2], s2b, cudaMemcpyDeviceToHost));
                const uint8_t* solo_p2 = use_fp8 ? d_sKfp8[0].ptr : reinterpret_cast<const uint8_t*>(d_sKf16[0].ptr);
                CHECK_CUDA(cudaMemcpy(s2.data(), solo_p2 + static_cast<size_t>(lp) * s2b, s2b, cudaMemcpyDeviceToHost));
                diffs += count_byte_diffs(b2, s2);
                if (use_fp8) {
                    std::vector<uint8_t> b3(s3b), s3(s3b);
                    CHECK_CUDA(cudaMemcpy(b3.data(), kv_desc.pool_base + base + kv_desc.sub_offsets[3], s3b, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(s3.data(), d_sKue8[0].ptr + static_cast<size_t>(lp) * s3b, s3b, cudaMemcpyDeviceToHost));
                    diffs += count_byte_diffs(b3, s3);
                }
            }
            CHECK(diffs == 0, "DSA K scatter (fp8=%d) byte diffs vs solo: %zu", (int)use_fp8, diffs);
        }

        // Batch of 5 rows:
        //   0: slot 0, pos = 2559 (sparse > 2048)
        //   1: slot 1, pos = 2211 (sparse > 2048, mid-context causal mask!)
        //   2: slot 0, pos = 1024 (short-ctx bypass <= 2048!)
        //   3: dummy slot -1, pos = 2559 (must skip!)
        //   4: slot 1, pos = 2559 (sparse > 2048)
        constexpr int R = 5;
        const std::vector<int32_t> h_rs = {0, 1, 0, -1, 1};
        const std::vector<int32_t> h_rp = {2559, 2211, 1024, 2559, 2559};
        std::vector<__half> h_qi(static_cast<size_t>(R) * kIdxH * kIdxD), h_wi(static_cast<size_t>(R) * kIdxH);
        for (auto& x : h_qi) x = __float2half(rand_sym(rng, 1.0f));
        for (auto& x : h_wi) x = __float2half(0.25f + std::fabs(rand_sym(rng, 0.75f)));

        DevBuf<__half>  d_qi(h_qi.size()), d_wi(h_wi.size()); d_qi.h2d(h_qi); d_wi.h2d(h_wi);
        DevBuf<int32_t> d_rs(R), d_rp(R); d_rs.h2d(h_rs); d_rp.h2d(h_rp);
        std::vector<float>   h_sc_poison(static_cast<size_t>(R) * kKvLen, -777.0f);
        std::vector<int32_t> h_tk_poison(static_cast<size_t>(R) * kTopK, -555);
        DevBuf<float>   d_sc(h_sc_poison.size()); d_sc.h2d(h_sc_poison);
        DevBuf<int32_t> d_tk(h_tk_poison.size()); d_tk.h2d(h_tk_poison);

        if (use_fp8) {
            nb::launch_nemo_batch_dsa_score_fp8(
                d_qi.ptr, d_wi.ptr, kv_desc, kTestQi, d_rs.ptr, d_rp.ptr,
                d_sc.ptr, R, kKvLen, kKvLen, kTopK, kIdxScale);
        } else {
            nb::launch_nemo_batch_dsa_score_fp16(
                d_qi.ptr, d_wi.ptr, kv_desc, kTestQi, d_rs.ptr, d_rp.ptr,
                d_sc.ptr, R, kKvLen, kKvLen, kTopK, kIdxScale);
        }
        nb::launch_nemo_batch_dsa_topk_select(
            d_sc.ptr, d_rs.ptr, d_rp.ptr, d_tk.ptr, R, kKvLen, kTopK, kMaxSlots);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float>   got_sc; d_sc.d2h(got_sc);
        std::vector<int32_t> got_tk; d_tk.d2h(got_tk);

        // Check short-ctx bypass (row 2) and dummy skip (row 3) untouched!
        for (int r : {2, 3}) {
            for (int s = 0; s < kKvLen; ++s) {
                CHECK(got_sc[static_cast<size_t>(r) * kKvLen + s] == -777.0f,
                      "DSA (fp8=%d) bypass/dummy row %d mutated scores[%d]", (int)use_fp8, r, s);
            }
            for (int k = 0; k < kTopK; ++k) {
                CHECK(got_tk[static_cast<size_t>(r) * kTopK + k] == -555,
                      "DSA (fp8=%d) bypass/dummy row %d mutated topk[%d]", (int)use_fp8, r, k);
            }
        }

        // Cross-check active sparse rows 0, 1, 4 against solo DSA score + topk
        float max_sc_err = 0.0f;
        int total_set_mism = 0;
        for (int r : {0, 1, 4}) {
            const int si  = h_rs[static_cast<size_t>(r)];
            const int pos = h_rp[static_cast<size_t>(r)];
            const int cl  = pos + 1;

            DevBuf<__half>  d_q1(kIdxH * kIdxD), d_w1(kIdxH);
            CHECK_CUDA(cudaMemcpy(d_q1.ptr, h_qi.data() + static_cast<size_t>(r) * kIdxH * kIdxD, kIdxH * kIdxD * sizeof(__half), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_w1.ptr, h_wi.data() + static_cast<size_t>(r) * kIdxH, kIdxH * sizeof(__half), cudaMemcpyHostToDevice));
            DevBuf<int32_t> d_p1(1), d_tk1(kTopK); d_p1.h2d({pos});
            DevBuf<float>   d_sc1(kKvLen); d_sc1.zero();

            if (use_fp8) {
                solo::dsa_indexer_score_and_topk_fp8<__half, __half>(
                    d_q1.ptr, d_w1.ptr, d_sKfp8[si].ptr, d_sKue8[si].ptr, d_spt.ptr, d_p1.ptr,
                    d_sc1.ptr, d_tk1.ptr, 1, kKvLen, kKvLen, kTopK, kIdxScale);
            } else {
                solo::dsa_indexer_score<__half, __half>(
                    d_q1.ptr, d_w1.ptr, d_sKf16[si].ptr, d_spt.ptr, d_p1.ptr,
                    d_sc1.ptr, 1, kKvLen, kKvLen, kIdxScale);
                solo::dsa_topk_select(d_sc1.ptr, d_p1.ptr, d_tk1.ptr, 1, kKvLen, kKvLen, kTopK);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float>   ref_sc; d_sc1.d2h(ref_sc);
            std::vector<int32_t> ref_tk; d_tk1.d2h(ref_tk);

            const DiffMetrics dm = compare_f32(got_sc.data() + static_cast<size_t>(r) * kKvLen, ref_sc.data(), static_cast<size_t>(cl));
            max_sc_err = std::max(max_sc_err, dm.max_abs);
            CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 1e-4f,
                  "DSA score (fp8=%d) row %d err=%.3e", (int)use_fp8, r, dm.max_abs);

            std::vector<int32_t> got_set(got_tk.begin() + static_cast<size_t>(r) * kTopK,
                                         got_tk.begin() + static_cast<size_t>(r + 1) * kTopK);
            std::vector<int32_t> ref_set = ref_tk;
            std::sort(got_set.begin(), got_set.end());
            std::sort(ref_set.begin(), ref_set.end());
            if (got_set != ref_set) {
                for (int32_t idx : got_set) {
                    if (!std::binary_search(ref_set.begin(), ref_set.end(), idx)) ++total_set_mism;
                }
            }
            CHECK(total_set_mism == 0, "DSA topk (fp8=%d) row %d set mismatches=%d", (int)use_fp8, r, total_set_mism);
        }

        // Verify canary page untouched
        std::vector<uint8_t> canary_after(page_bytes);
        CHECK_CUDA(cudaMemcpy(canary_after.data(), kv_desc.pool_base + static_cast<size_t>(p5[0]) * page_bytes,
                              page_bytes, cudaMemcpyDeviceToHost));
        CHECK(count_byte_diffs(canary_before, canary_after) == 0, "DSA (fp8=%d) mutated canary page", (int)use_fp8);

        std::printf("  [PASS] DSA %-4s (kv=%d, topk=%d, short-ctx bypass + dummy -1): score_err=%.2e topk_set_mism=%d canary=0B\n",
                    use_fp8 ? "FP8" : "FP16", kKvLen, kTopK, max_sc_err, total_set_mism);
    }

    // Adversarial all-equal scores tie-break check (lowest indices 0..kTopK-1 exact)
    {
        constexpr int kKvEq = 4096;
        std::vector<float>   h_eq(kKvEq, 2.71828f);
        std::vector<int32_t> h_rs = {0}, h_rp = {kKvEq - 1};
        DevBuf<float>   d_eq(kKvEq); d_eq.h2d(h_eq);
        DevBuf<int32_t> d_rs(1), d_rp(1), d_tk(kTopK);
        d_rs.h2d(h_rs); d_rp.h2d(h_rp);
        nb::launch_nemo_batch_dsa_topk_select(d_eq.ptr, d_rs.ptr, d_rp.ptr, d_tk.ptr, 1, kKvEq, kTopK, kMaxSlots);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<int32_t> got; d_tk.d2h(got);
        std::sort(got.begin(), got.end());
        for (int i = 0; i < kTopK; ++i) {
            CHECK(got[static_cast<size_t>(i)] == i, "DSA batch topk all-equal tie-break mismatch at %d: got %d", i, got[static_cast<size_t>(i)]);
        }
        std::printf("  [PASS] DSA batch Top-K adversarial all-equal (kv=%d): lowest-index tie-break=EXACT\n", kKvEq);
    }
}

// ============================================================================
// SUITE 4 — HC3 Emit-Read-RMSNorm + Sparse CSR Penalties + Overflow Bypass +
//           Greedy Skip + Philox4x32-10 Sampler Parity
// ============================================================================
static void run_suite4_hc3_penalties_sampler() {
    std::printf("\n=== [SUITE 4] HC3 Emit-Read-RMSNorm + CSR Penalties + Philox4x32-10 Sampler Parity ===\n");
    uint32_t rng = 0x44556677u;

    // --- 4A. HC3 Emit-Read-RMSNorm (Nano H=3072 & Mini H=256) ---
    for (int H : {256, 3072}) {
        constexpr int R_total = 32;
        const std::vector<int32_t> h_emit_rows  = {0, 5, 7, 13, 19, 25, 31, 2};
        const std::vector<int32_t> h_emit_slots = {0, 2, -1, 5, 9, -1, 15, 1};
        const int n_emit = static_cast<int>(h_emit_rows.size());

        std::vector<float> h_streams(static_cast<size_t>(R_total) * 3 * H);
        std::vector<float> h_rlogit(3), h_gamma(static_cast<size_t>(H));
        for (auto& x : h_streams) x = rand_sym(rng, 1.5f);
        for (auto& x : h_rlogit)  x = rand_sym(rng, 2.0f);
        for (auto& x : h_gamma)   x = 0.5f + std::fabs(rand_sym(rng, 1.0f));

        DevBuf<float>   d_st(h_streams.size()), d_rl(3), d_gm(H);
        DevBuf<int32_t> d_er(n_emit), d_es(n_emit);
        DevBuf<__half>  d_bat_out(static_cast<size_t>(n_emit) * H), d_solo_out(static_cast<size_t>(R_total) * H);
        d_st.h2d(h_streams); d_rl.h2d(h_rlogit); d_gm.h2d(h_gamma);
        d_er.h2d(h_emit_rows); d_es.h2d(h_emit_slots);

        nb::launch_nemo_batch_hc3_emit_read_rmsnorm(
            d_st.ptr, d_rl.ptr, d_gm.ptr, d_er.ptr, d_es.ptr, d_bat_out.ptr, n_emit, H, 64, kRmsEps);
        solo::wide_residual_read_rmsnorm<__half>(
            d_st.ptr, d_rl.ptr, d_gm.ptr, d_solo_out.ptr, R_total, H, kRmsEps);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__half> got_b, got_s;
        d_bat_out.d2h(got_b); d_solo_out.d2h(got_s);

        float max_err = 0.0f;
        for (int e = 0; e < n_emit; ++e) {
            if (h_emit_slots[static_cast<size_t>(e)] < 0) {
                for (int c = 0; c < H; ++c) {
                    CHECK(__half2float(got_b[static_cast<size_t>(e) * H + c]) == 0.0f,
                          "HC3 dummy row e=%d not zeroed", e);
                }
            } else {
                const int r = h_emit_rows[static_cast<size_t>(e)];
                const DiffMetrics dm = compare_fp16(got_b.data() + static_cast<size_t>(e) * H,
                                                    got_s.data() + static_cast<size_t>(r) * H, H);
                max_err = std::max(max_err, dm.max_abs);
                CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 1e-3f,
                      "HC3 emit H=%d e=%d mismatch max_abs=%.3e", H, e, dm.max_abs);
            }
        }
        std::printf("  [PASS] HC3 emit_read_rmsnorm H=%4d (n_emit=%d incl. dummy -1): max_abs=%.2e\n", H, n_emit, max_err);
    }

    // --- 4B. Sparse CSR Penalties + Overflow Bypass + Greedy Skip ---
    for (int V : {10003, 262144}) {
        constexpr int n_emit = 8;
        std::vector<int32_t> h_eslots = {0, 1, 2, 3, -1, 5, 6, 7};
        std::vector<int32_t> h_use_pen = {1, 1, 1, 1, 1, 0, 1, 1};
        std::vector<int32_t> h_overflow = {0, 0, 0, 1, 0, 0, 0, 0};

        std::vector<nb::NemoBatchSampleParamsDevice> h_sp(n_emit);
        // Row 0: active pres+freq+rep
        h_sp[0] = {0.85f, 0.95f, 0.05f, 0.7f, 0.25f, 1.35f, 40, 10, nb::kNemoBatchDefaultSeed};
        // Row 1: greedy temp=0 -> MUST SKIP
        h_sp[1] = {0.0f,  0.95f, 0.0f,  2.0f, 1.5f,  1.8f,  40, 11, nb::kNemoBatchDefaultSeed};
        // Row 2: greedy top_k=1 -> MUST SKIP
        h_sp[2] = {0.8f,  0.95f, 0.0f,  2.0f, 1.5f,  1.8f,  1,  12, nb::kNemoBatchDefaultSeed};
        // Row 3: overflow=1 (>16384 entries!) -> MUST BYPASS cleanly
        h_sp[3] = {0.85f, 0.95f, 0.05f, 0.7f, 0.25f, 1.35f, 40, 13, nb::kNemoBatchDefaultSeed};
        // Row 4: dummy slot -1 -> MUST SKIP
        h_sp[4] = {0.85f, 0.95f, 0.05f, 0.7f, 0.25f, 1.35f, 40, 14, nb::kNemoBatchDefaultSeed};
        // Row 5: use_pen=0 -> MUST SKIP
        h_sp[5] = {0.85f, 0.95f, 0.05f, 0.7f, 0.25f, 1.35f, 40, 15, nb::kNemoBatchDefaultSeed};
        // Row 6: all neutral penalties -> MUST SKIP
        h_sp[6] = {0.85f, 0.95f, 0.05f, 0.0f, 0.0f,  1.0f,  40, 16, nb::kNemoBatchDefaultSeed};
        // Row 7: repetition_penalty ONLY (1.4f)
        h_sp[7] = {0.9f,  0.95f, 0.02f, 0.0f, 0.0f,  1.4f,  64, 17, nb::kNemoBatchDefaultSeed};

        std::vector<nb::NemoBatchPenaltyEntry> h_entries;
        std::vector<int32_t> h_row_offs(n_emit + 1, 0);
        for (int e = 0; e < n_emit; ++e) {
            h_row_offs[static_cast<size_t>(e)] = static_cast<int32_t>(h_entries.size());
            const int n_ent = (e == 3) ? 20000 : 128; // row 3 tests >16384 overflow bypass
            for (int j = 0; j < n_ent; ++j) {
                const int32_t tid = (j * 73 + e * 19) % V;
                h_entries.push_back({tid, (j % 5) + 1});
            }
        }
        h_row_offs[n_emit] = static_cast<int32_t>(h_entries.size());

        std::vector<float> h_logits_init(static_cast<size_t>(n_emit) * V);
        for (auto& x : h_logits_init) x = rand_sym(rng, 4.0f);

        DevBuf<float> d_logits(h_logits_init.size()); d_logits.h2d(h_logits_init);
        DevBuf<nb::NemoBatchSampleParamsDevice> d_sp(n_emit); d_sp.h2d(h_sp);
        DevBuf<int32_t> d_es(n_emit), d_ro(n_emit + 1), d_up(n_emit), d_ov(n_emit);
        DevBuf<nb::NemoBatchPenaltyEntry> d_ent(h_entries.size());
        d_es.h2d(h_eslots); d_ro.h2d(h_row_offs); d_up.h2d(h_use_pen); d_ov.h2d(h_overflow); d_ent.h2d(h_entries);

        nb::NemoBatchPenaltyCsrDesc csr{};
        csr.entries     = d_ent.ptr;
        csr.row_offsets = d_ro.ptr;
        csr.use_pen     = d_up.ptr;
        csr.overflow    = d_ov.ptr;

        nb::launch_nemo_batch_apply_sparse_penalties(d_logits.ptr, d_sp.ptr, d_es.ptr, csr, n_emit, V, 64);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> got_logits; d_logits.d2h(got_logits);

        // Compute exact CPU reference
        std::vector<float> ref_logits = h_logits_init;
        for (int e : {0, 7}) {
            const auto& sp = h_sp[static_cast<size_t>(e)];
            for (int idx = h_row_offs[static_cast<size_t>(e)]; idx < h_row_offs[static_cast<size_t>(e + 1)]; ++idx) {
                const auto ent = h_entries[static_cast<size_t>(idx)];
                float& lv = ref_logits[static_cast<size_t>(e) * V + ent.token_id];
                if (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) {
                    lv = (lv > 0.0f) ? (lv / sp.repetition_penalty) : (lv * sp.repetition_penalty);
                }
                lv -= sp.presence_penalty + sp.frequency_penalty * static_cast<float>(ent.count);
            }
        }

        // Rows 1, 2, 3, 4, 5, 6 MUST have 0 bit diffs!
        for (int e : {1, 2, 3, 4, 5, 6}) {
            const DiffMetrics dm = compare_f32(got_logits.data() + static_cast<size_t>(e) * V,
                                               h_logits_init.data() + static_cast<size_t>(e) * V, V);
            CHECK(dm.diff_bits == 0, "CSR penalty skip/bypass failed on row %d (V=%d): diff_bits=%zu", e, V, dm.diff_bits);
        }
        // Active rows 0, 7 MUST match CPU ref tightly!
        float max_pen_err = 0.0f;
        for (int e : {0, 7}) {
            const DiffMetrics dm = compare_f32(got_logits.data() + static_cast<size_t>(e) * V,
                                               ref_logits.data() + static_cast<size_t>(e) * V, V);
            max_pen_err = std::max(max_pen_err, dm.max_abs);
            CHECK(dm.n_nan_inf == 0 && dm.max_abs <= 1e-5f,
                  "CSR penalty active row %d (V=%d) err=%.3e", e, V, dm.max_abs);
        }
        std::printf("  [PASS] CSR penalties V=%6d (active+greedy-skip+overflow-bypass+dummy): max_abs=%.2e skip_diffs=0\n",
                    V, max_pen_err);
    }

    // --- 4C. Philox4x32-10 Sampler Exact Bit Parity (`top_k in {1, 20, 64}`, `min_p`, `top_p`) ---
    for (int V : {512, 10003, 262144}) {
        constexpr int n_emit = 16;
        std::vector<int32_t> h_eslots(n_emit);
        std::vector<int32_t> h_epos(n_emit);
        std::vector<nb::NemoBatchSampleParamsDevice> h_sp(n_emit);
        const int topk_vals[3] = {1, 20, 64};

        for (int e = 0; e < n_emit; ++e) {
            h_eslots[static_cast<size_t>(e)] = (e == 3 || e == 11) ? -1 : e;
            h_epos[static_cast<size_t>(e)]   = 100 + e * 7;
            auto& sp = h_sp[static_cast<size_t>(e)];
            sp.top_k       = topk_vals[e % 3];
            sp.temperature = (e % 4 == 0) ? 0.0f : (0.65f + 0.2f * static_cast<float>(e % 3));
            sp.min_p       = (e % 2 == 0) ? 0.05f : 0.15f;
            sp.top_p       = (e % 3 == 0) ? 0.90f : 0.95f;
            sp.pos         = 9999; // overridden by d_emit_pos_ids!
            sp.seed        = nb::kNemoBatchDefaultSeed ^ (static_cast<uint64_t>(e + 1) * 0x9E3779B97F4A7C15ULL);
        }

        std::vector<float> h_logits(static_cast<size_t>(n_emit) * V);
        for (auto& x : h_logits) x = rand_sym(rng, 2.5f);
        // Inject explicit greedy tie (-0.0f / +0.0f & equal max + NaN) on row 0!
        for (int i = 0; i < V; ++i) h_logits[static_cast<size_t>(i)] = -5.0f;
        h_logits[17] = +0.0f;
        h_logits[5]  = -0.0f; // ties with +0.0f; lowest ID 5 MUST win!
        h_logits[3]  = std::numeric_limits<float>::quiet_NaN();

        DevBuf<float> d_logits(h_logits.size()); d_logits.h2d(h_logits);
        DevBuf<float> d_bv(static_cast<size_t>(n_emit) * nb::kNemoBatchSamplerStage1Blks * nb::kNemoBatchSamplerMaxTopK);
        DevBuf<int32_t> d_bi(static_cast<size_t>(n_emit) * nb::kNemoBatchSamplerStage1Blks * nb::kNemoBatchSamplerMaxTopK);
        DevBuf<nb::NemoBatchSampleParamsDevice> d_sp(n_emit); d_sp.h2d(h_sp);
        DevBuf<int32_t> d_es(n_emit), d_ep(n_emit), d_out(n_emit);
        d_es.h2d(h_eslots); d_ep.h2d(h_epos);
        std::vector<int32_t> h_sentinel(n_emit, -777);
        d_out.h2d(h_sentinel);

        int32_t* h_mapped = nullptr;
        int32_t* d_mapped = nullptr;
        CHECK_CUDA(cudaHostAlloc(&h_mapped, static_cast<size_t>(n_emit) * sizeof(int32_t), cudaHostAllocMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&d_mapped, h_mapped, 0));
        for (int e = 0; e < n_emit; ++e) h_mapped[e] = -777;

        nb::launch_nemo_batch_sample_topk(
            d_logits.ptr, d_bv.ptr, d_bi.ptr, d_sp.ptr, d_ep.ptr, d_es.ptr,
            d_out.ptr, d_mapped, n_emit, V, 64);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t> got_tok; d_out.d2h(got_tok);
        int mismatches = 0;
        for (int e = 0; e < n_emit; ++e) {
            if (h_eslots[static_cast<size_t>(e)] < 0) {
                CHECK(got_tok[static_cast<size_t>(e)] == -777 && h_mapped[e] == -777,
                      "Sampler V=%d mutated dummy row e=%d (out=%d mapped=%d)", V, e, got_tok[static_cast<size_t>(e)], h_mapped[e]);
                continue;
            }
            const int32_t ref_tok = cpu_ref_sample_row(
                h_logits.data() + static_cast<size_t>(e) * V, V, h_sp[static_cast<size_t>(e)],
                static_cast<uint32_t>(h_epos[static_cast<size_t>(e)]));
            if (got_tok[static_cast<size_t>(e)] != ref_tok || h_mapped[e] != ref_tok) {
                ++mismatches;
                std::fprintf(stderr, "  [MISMATCH] Sampler V=%d e=%d (K=%d T=%.2f): got=%d mapped=%d ref=%d\n",
                             V, e, h_sp[static_cast<size_t>(e)].top_k, h_sp[static_cast<size_t>(e)].temperature,
                             got_tok[static_cast<size_t>(e)], h_mapped[e], ref_tok);
            }
        }
        CHECK(mismatches == 0, "Sampler V=%d had %d token mismatches vs exact solo/CPU Philox ref", V, mismatches);
        CHECK(got_tok[0] == 5, "Sampler V=%d -0.0/+0.0 tie-break expected token 5, got %d", V, got_tok[0]);

        // Also verify GPU-vs-GPU n_emit=1 vs n_emit=16 invariance on stochastic K=20 (row 1) & K=64 (row 2)
        for (int e : {1, 2}) {
            DevBuf<int32_t> d_o1(1); d_o1.h2d({-777});
            nb::launch_nemo_batch_sample_topk(
                d_logits.ptr + static_cast<size_t>(e) * V,
                d_bv.ptr, d_bi.ptr,
                d_sp.ptr + e, d_ep.ptr + e, d_es.ptr + e,
                d_o1.ptr, nullptr, 1, V, 64);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<int32_t> t1; d_o1.d2h(t1);
            CHECK(t1[0] == got_tok[static_cast<size_t>(e)],
                  "Sampler V=%d row %d n_emit=1 (%d) != n_emit=16 (%d)",
                  V, e, t1[0], got_tok[static_cast<size_t>(e)]);
        }

        CHECK_CUDA(cudaFreeHost(h_mapped));

        std::printf("  [PASS] Philox4x32-10 Sampler V=%6d (n_emit=%d, K={1,20,64}, min_p+top_p+tie+dummy): 0 mismatches\n",
                    V, n_emit);
    }
}

// ============================================================================
// SUITE 5 — Solo -> Paged Bit-Exact Migration (FP16/K8V8/K4V4 x FP8/FP16-DSA)
//           + CoW Page Copy + Slot[0] Zero-Copy GDP Alias
// ============================================================================
static void run_suite5_migration_and_cow() {
    std::printf("\n=== [SUITE 5] Solo -> Paged Bit-Exact Migration + CoW Page Copy + Slot[0] Alias ===\n");
    constexpr int kNumQsaLayers = 2;
    constexpr int kCurPos       = 2500;
    constexpr int kNumPages     = (kCurPos + kPageTokens - 1) / kPageTokens; // 5 pages
    constexpr int kMaxSlots     = 8;
    constexpr int kTotalPages   = 20;

    uint32_t rng = 0x55667788u;
    std::vector<int32_t> h_solo_pt = {3, 0, 4, 1, 2}; // non-identity solo page table!
    DevBuf<int32_t> d_solo_pt(kNumPages); d_solo_pt.h2d(h_solo_pt);

    std::vector<int32_t> h_allpos(kCurPos); std::iota(h_allpos.begin(), h_allpos.end(), 0);
    DevBuf<int32_t> d_allpos(kCurPos); d_allpos.h2d(h_allpos);

    std::vector<float> h_kn_w(kIdxD, 1.0f), h_kn_b(kIdxD, 0.0f);
    DevBuf<float> d_kn_w(kIdxD), d_kn_b(kIdxD); d_kn_w.h2d(h_kn_w); d_kn_b.h2d(h_kn_b);

    for (nb::NemoBatchKvMode mode : {nb::NEMO_KV_FP16, nb::NEMO_KV_K8V8, nb::NEMO_KV_K4V4}) {
        for (bool use_fp8 : {true, false}) {
            optc::VmmPagedBlockPool pool;
            optc::PagedKvPoolConfig pcfg{};
            pcfg.max_slots          = kMaxSlots;
            pcfg.max_pages_per_slot = 8;
            pcfg.total_pages        = kTotalPages;
            pcfg.page_tokens        = kPageTokens;
            pcfg.num_layers         = kNumQsaLayers;
            pcfg.num_sub_tensors    = nb::nemo_batch_kv_num_sub_tensors(use_fp8);
            pcfg.sub_tensor_bytes   = make_sub_bytes(mode, use_fp8);
            CHECK(pool.init(pcfg), "Migration pool init failed (%s fp8=%d)", kv_mode_name(mode), (int)use_fp8);

            // Non-identity physical pages for slot 0 (migrated), slot 1 (CoW dst), slot 5 (canary)
            std::vector<int32_t> p0, p1, p5;
            CHECK(pool.alloc_pages_for_slot(5, 1, p5), "alloc canary failed");
            for (int r = 0; r < kNumPages; ++r) {
                CHECK(pool.alloc_pages_for_slot(1, 1, p1), "alloc cow dst failed");
                CHECK(pool.alloc_pages_for_slot(0, 1, p0), "alloc slot 0 failed");
            }
            CHECK(pool.sync_all_block_tables_to_device(), "sync_all_block_tables_to_device failed");
            const nb::NemoBatchKvPoolDesc kv_desc = to_kv_desc(pool.device_view());
            const size_t page_bytes = pool.stats().page_stride_bytes;

            std::vector<uint8_t> canary_before(page_bytes);
            CHECK_CUDA(cudaMemcpy(canary_before.data(), kv_desc.pool_base + static_cast<size_t>(p5[0]) * page_bytes,
                                  page_bytes, cudaMemcpyDeviceToHost));

            // Allocate and fill solo layer arrays via solo scatter kernels
            const size_t half_b = nb::nemo_batch_kv_half_bytes(mode);
            const size_t sc_b   = nb::nemo_batch_kv_scale_half_bytes();
            const size_t s2_b   = nb::nemo_batch_kv_sub2_bytes(use_fp8);
            const size_t s3_b   = nb::nemo_batch_kv_sub3_bytes(use_fp8);

            std::array<DevBuf<uint8_t>, kNumQsaLayers> s_k, s_v, s_kidx, s_kidx_sc;
            std::array<DevBuf<float>,   kNumQsaLayers> s_ksc, s_vsc;
            std::vector<nb::NemoSoloQsaLayerSrc> h_srcs(kNumQsaLayers);

            for (int q = 0; q < kNumQsaLayers; ++q) {
                std::vector<__half> hK(static_cast<size_t>(kCurPos) * kQsaD), hV(static_cast<size_t>(kCurPos) * kQsaD),
                                    hKr(static_cast<size_t>(kCurPos) * kIdxD);
                for (auto& x : hK)  x = __float2half(rand_sym(rng, 1.0f));
                for (auto& x : hV)  x = __float2half(rand_sym(rng, 0.7f));
                for (auto& x : hKr) x = __float2half(rand_sym(rng, 1.1f));
                DevBuf<__half> dK(hK.size()), dV(hV.size()), dKr(hKr.size());
                dK.h2d(hK); dV.h2d(hV); dKr.h2d(hKr);

                s_k[q].alloc(static_cast<size_t>(kNumPages) * half_b); s_k[q].zero();
                s_v[q].alloc(static_cast<size_t>(kNumPages) * half_b); s_v[q].zero();
                if (mode != nb::NEMO_KV_FP16) {
                    s_ksc[q].alloc(static_cast<size_t>(kNumPages) * kPageTokens); s_ksc[q].zero();
                    s_vsc[q].alloc(static_cast<size_t>(kNumPages) * kPageTokens); s_vsc[q].zero();
                }
                s_kidx[q].alloc(static_cast<size_t>(kNumPages) * s2_b); s_kidx[q].zero();
                if (use_fp8) {
                    s_kidx_sc[q].alloc(static_cast<size_t>(kNumPages) * s3_b); s_kidx_sc[q].zero();
                }

                if (mode == nb::NEMO_KV_FP16) {
                    solo::nope_mqa_kv_scatter<__half>(
                        dK.ptr, dV.ptr, reinterpret_cast<__half*>(s_k[q].ptr), reinterpret_cast<__half*>(s_v[q].ptr),
                        nullptr, nullptr, nullptr, nullptr, d_solo_pt.ptr, d_allpos.ptr, kCurPos);
                } else if (mode == nb::NEMO_KV_K8V8) {
                    solo::nope_mqa_kv_scatter<__half>(
                        dK.ptr, dV.ptr, nullptr, nullptr,
                        reinterpret_cast<int8_t*>(s_k[q].ptr), reinterpret_cast<int8_t*>(s_v[q].ptr),
                        s_ksc[q].ptr, s_vsc[q].ptr, d_solo_pt.ptr, d_allpos.ptr, kCurPos);
                } else {
                    solo::nope_mqa_kv_scatter_k4v4<__half>(
                        dK.ptr, dV.ptr, s_k[q].ptr, s_v[q].ptr,
                        s_ksc[q].ptr, s_vsc[q].ptr, d_solo_pt.ptr, d_allpos.ptr, kCurPos);
                }
                if (use_fp8) {
                    solo::dsa_k_ln_quant_scatter_fp8<__half>(
                        dKr.ptr, d_kn_w.ptr, d_kn_b.ptr, s_kidx[q].ptr, s_kidx_sc[q].ptr,
                        d_solo_pt.ptr, d_allpos.ptr, kCurPos, kDsaLnEps);
                } else {
                    solo::dsa_knorm_scatter<__half>(
                        dKr.ptr, d_kn_w.ptr, d_kn_b.ptr, reinterpret_cast<__half*>(s_kidx[q].ptr),
                        d_solo_pt.ptr, d_allpos.ptr, kCurPos, kDsaLnEps);
                }

                h_srcs[static_cast<size_t>(q)].k_pages            = s_k[q].ptr;
                h_srcs[static_cast<size_t>(q)].v_pages            = s_v[q].ptr;
                h_srcs[static_cast<size_t>(q)].k_scales           = (mode != nb::NEMO_KV_FP16) ? s_ksc[q].ptr : nullptr;
                h_srcs[static_cast<size_t>(q)].v_scales           = (mode != nb::NEMO_KV_FP16) ? s_vsc[q].ptr : nullptr;
                h_srcs[static_cast<size_t>(q)].k_idx_pages        = s_kidx[q].ptr;
                h_srcs[static_cast<size_t>(q)].k_idx_scales_ue8m0 = use_fp8 ? s_kidx_sc[q].ptr : nullptr;
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            DevBuf<nb::NemoSoloQsaLayerSrc> d_srcs(kNumQsaLayers); d_srcs.h2d(h_srcs);

            // Launch migration using slot_id block-table lookup (`d_dst_pages == nullptr`)!
            nb::launch_nemo_batch_migrate_solo_to_paged_kv(
                d_srcs.ptr, d_solo_pt.ptr, kv_desc, nullptr, 0, kNumPages, kNumQsaLayers, mode, use_fp8);
            CHECK_CUDA(cudaDeviceSynchronize());

            // Bit-exact 0-byte-diff verification across ALL 5 pages x 2 layers x all sub-tensors!
            size_t total_mig_diffs = 0;
            for (int q = 0; q < kNumQsaLayers; ++q) {
                for (int lp = 0; lp < kNumPages; ++lp) {
                    const int spg = h_solo_pt[static_cast<size_t>(lp)];
                    const int dpg = p0[static_cast<size_t>(lp)];
                    const size_t base = static_cast<size_t>(dpg) * kv_desc.page_stride_bytes
                                      + static_cast<size_t>(q) * kv_desc.layer_stride_bytes;

                    std::vector<uint8_t> bk(half_b), bv(half_b), sk(half_b), sv(half_b);
                    CHECK_CUDA(cudaMemcpy(bk.data(), kv_desc.pool_base + base + kv_desc.sub_offsets[0], half_b, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(bv.data(), kv_desc.pool_base + base + kv_desc.sub_offsets[0] + half_b, half_b, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(sk.data(), s_k[q].ptr + static_cast<size_t>(spg) * half_b, half_b, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(sv.data(), s_v[q].ptr + static_cast<size_t>(spg) * half_b, half_b, cudaMemcpyDeviceToHost));
                    total_mig_diffs += count_byte_diffs(bk, sk) + count_byte_diffs(bv, sv);

                    if (mode != nb::NEMO_KV_FP16) {
                        std::vector<uint8_t> bks(sc_b), bvs(sc_b), sks(sc_b), svs(sc_b);
                        CHECK_CUDA(cudaMemcpy(bks.data(), kv_desc.pool_base + base + kv_desc.sub_offsets[1], sc_b, cudaMemcpyDeviceToHost));
                        CHECK_CUDA(cudaMemcpy(bvs.data(), kv_desc.pool_base + base + kv_desc.sub_offsets[1] + sc_b, sc_b, cudaMemcpyDeviceToHost));
                        CHECK_CUDA(cudaMemcpy(sks.data(), reinterpret_cast<const uint8_t*>(s_ksc[q].ptr) + static_cast<size_t>(spg) * sc_b, sc_b, cudaMemcpyDeviceToHost));
                        CHECK_CUDA(cudaMemcpy(svs.data(), reinterpret_cast<const uint8_t*>(s_vsc[q].ptr) + static_cast<size_t>(spg) * sc_b, sc_b, cudaMemcpyDeviceToHost));
                        total_mig_diffs += count_byte_diffs(bks, sks) + count_byte_diffs(bvs, svs);
                    }

                    std::vector<uint8_t> b2(s2_b), s2(s2_b);
                    CHECK_CUDA(cudaMemcpy(b2.data(), kv_desc.pool_base + base + kv_desc.sub_offsets[2], s2_b, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(s2.data(), s_kidx[q].ptr + static_cast<size_t>(spg) * s2_b, s2_b, cudaMemcpyDeviceToHost));
                    total_mig_diffs += count_byte_diffs(b2, s2);

                    if (use_fp8) {
                        std::vector<uint8_t> b3(s3_b), s3(s3_b);
                        CHECK_CUDA(cudaMemcpy(b3.data(), kv_desc.pool_base + base + kv_desc.sub_offsets[3], s3_b, cudaMemcpyDeviceToHost));
                        CHECK_CUDA(cudaMemcpy(s3.data(), s_kidx_sc[q].ptr + static_cast<size_t>(spg) * s3_b, s3_b, cudaMemcpyDeviceToHost));
                        total_mig_diffs += count_byte_diffs(b3, s3);
                    }
                }
            }
            CHECK(total_mig_diffs == 0, "Solo->Paged migration (%s, fp8=%d) byte diffs=%zu",
                  kv_mode_name(mode), (int)use_fp8, total_mig_diffs);

            // CoW Page Copy verification: multi-page (pages 0..3) + single-page (page 4)
            DevBuf<int32_t> d_csrc(kNumPages - 1), d_cdst(kNumPages - 1);
            CHECK_CUDA(cudaMemcpy(d_csrc.ptr, p0.data(), (kNumPages - 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_cdst.ptr, p1.data(), (kNumPages - 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            nb::launch_nemo_batch_copy_paged_kv_pages(kv_desc, d_csrc.ptr, d_cdst.ptr, kNumPages - 1, kNumQsaLayers);
            nb::launch_nemo_batch_copy_paged_kv_page_single(kv_desc, p0[kNumPages - 1], p1[kNumPages - 1], kNumQsaLayers);
            CHECK_CUDA(cudaDeviceSynchronize());

            size_t cow_diffs = 0;
            for (int lp = 0; lp < kNumPages; ++lp) {
                std::vector<uint8_t> src_b(page_bytes), dst_b(page_bytes);
                CHECK_CUDA(cudaMemcpy(src_b.data(), kv_desc.pool_base + static_cast<size_t>(p0[static_cast<size_t>(lp)]) * page_bytes, page_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(dst_b.data(), kv_desc.pool_base + static_cast<size_t>(p1[static_cast<size_t>(lp)]) * page_bytes, page_bytes, cudaMemcpyDeviceToHost));
                cow_diffs += count_byte_diffs(src_b, dst_b);
            }
            CHECK(cow_diffs == 0, "CoW page copy (%s, fp8=%d) byte diffs=%zu", kv_mode_name(mode), (int)use_fp8, cow_diffs);

            // Canary page untouched
            std::vector<uint8_t> canary_after(page_bytes);
            CHECK_CUDA(cudaMemcpy(canary_after.data(), kv_desc.pool_base + static_cast<size_t>(p5[0]) * page_bytes,
                                  page_bytes, cudaMemcpyDeviceToHost));
            CHECK(count_byte_diffs(canary_before, canary_after) == 0, "Migration/CoW mutated canary page");

            std::printf("  [PASS] Solo->Paged %-4s + %-4s-DSA (5 pages x 2L): mig_diffs=0B cow_diffs=0B canary=0B\n",
                        kv_mode_name(mode), use_fp8 ? "FP8" : "FP16");
        }
    }

    // Slot[0] zero-copy GDP alias identity & 0 B extra VMM commit when only Slot[0] active
    {
        constexpr int H_gdp = 24;
        constexpr int n_gdp = 4;
        const size_t s_b = optc::paged_kv_align_up(static_cast<size_t>(H_gdp) * kGdpDv * kGdpDk * sizeof(float));
        const int d_tot  = H_gdp * kGdpDk + H_gdp * kGdpP * kGdpDk + H_gdp * kGdpP * kGdpDv;
        const size_t c_b = optc::paged_kv_align_up(3ULL * static_cast<size_t>(d_tot) * sizeof(__nv_bfloat16));
        const size_t slot_b = optc::paged_kv_align_up(static_cast<size_t>(n_gdp) * (s_b + c_b));
        DevBuf<uint8_t> d_solo_slab(slot_b);

        optc::LazySlotStateSlab slab;
        optc::SlotStateSlabConfig scfg{};
        scfg.max_slots        = 32;
        scfg.slot_bytes       = slot_b;
        scfg.solo_slot0_alias = d_solo_slab.ptr;
        CHECK(slab.init(scfg), "Slot[0] alias slab init failed");
        void* p0 = nullptr;
        CHECK(slab.acquire_slot(0, p0, false), "acquire Slot[0] failed");
        CHECK(p0 == d_solo_slab.ptr, "Slot[0] pointer did not alias solo GDP slab");
        CHECK(slab.stats().committed_bytes == 0, "Slot[0] alias unexpectedly committed %zu B VMM", slab.stats().committed_bytes);
        std::printf("  [PASS] Slot[0] zero-copy GDP alias identity verified (committed_bytes=0 B)\n");
    }
}

// ============================================================================
// SUITE 6 — Bucketed CUDA Graph Capture & 10x Replay Determinism
//           (`B in {2, 8, 16, 32, 64}` + Canary `0 B` + Bucket-2 vs Bucket-64 Row Invariance)
// ============================================================================
static void run_suite6_cuda_graph_determinism() {
    std::printf("\n=== [SUITE 6] Bucketed CUDA Graph Capture & 10x Replay Determinism (B={2,8,16,32,64}) ===\n");
    constexpr int kMaxSlots     = 64;
    constexpr int kH_gdp        = 24;
    constexpr int kHq           = 16;
    constexpr int kH_model      = 256;
    constexpr int kVocab        = 8192;
    constexpr int kTopK         = 64;
    constexpr int kKvLen        = 128; // > kTopK so DSA score + topk + sparse QSA ALL execute inside graph!
    constexpr int kNumGdpLayers = 1;
    constexpr int kNumQsaLayers = 1;

    const int dim_q   = kH_gdp * kGdpDk;
    const int dim_k   = kH_gdp * kGdpP * kGdpDk;
    const int dim_v   = kH_gdp * kGdpP * kGdpDv;
    const int dim_tot = dim_q + dim_k + dim_v;
    const int dim_o   = kH_gdp * kGdpDv;

    const size_t s_bytes    = optc::paged_kv_align_up(static_cast<size_t>(kH_gdp) * kGdpDv * kGdpDk * sizeof(float));
    const size_t conv_bytes = optc::paged_kv_align_up(3ULL * static_cast<size_t>(dim_tot) * sizeof(__nv_bfloat16));
    const size_t slot_bytes = optc::paged_kv_align_up(s_bytes + conv_bytes);

    DevBuf<uint8_t> d_slot0_alias(slot_bytes);
    optc::LazySlotStateSlab slab;
    optc::SlotStateSlabConfig scfg{};
    scfg.max_slots        = kMaxSlots;
    scfg.slot_bytes       = slot_bytes;
    scfg.solo_slot0_alias = d_slot0_alias.ptr;
    CHECK(slab.init(scfg), "Graph slab init failed");
    std::vector<void*> slot_ptrs(kMaxSlots, nullptr);
    for (int s = 0; s < kMaxSlots; ++s) {
        CHECK(slab.acquire_slot(s, slot_ptrs[static_cast<size_t>(s)], true), "acquire_slot(%d) failed", s);
    }
    CHECK(slab.sync_slot_ptrs_to_device(), "sync_slot_ptrs_to_device failed");

    nb::NemoBatchStateSlabDesc sdesc{};
    sdesc.d_slot_ptrs    = slab.d_slot_ptrs();
    sdesc.off_gdp_S      = 0;
    sdesc.gdp_s_bytes    = s_bytes;
    sdesc.off_gdp_conv   = s_bytes;
    sdesc.gdp_conv_bytes = conv_bytes;
    sdesc.n_gdp_layers   = kNumGdpLayers;
    sdesc.max_slots      = kMaxSlots;

    optc::VmmPagedBlockPool pool;
    optc::PagedKvPoolConfig pcfg{};
    pcfg.max_slots          = kMaxSlots;
    pcfg.max_pages_per_slot = 2;
    pcfg.total_pages        = kMaxSlots + 2;
    pcfg.page_tokens        = kPageTokens;
    pcfg.num_layers         = kNumQsaLayers;
    pcfg.num_sub_tensors    = nb::nemo_batch_kv_num_sub_tensors(true);
    pcfg.sub_tensor_bytes   = make_sub_bytes(nb::NEMO_KV_K8V8, true);
    CHECK(pool.init(pcfg), "Graph pool init failed: %s", pool.last_error().c_str());

    std::vector<int32_t> slot_page(kMaxSlots, -1);
    for (int s = 0; s < kMaxSlots; ++s) {
        std::vector<int32_t> ps;
        CHECK(pool.alloc_pages_for_slot(s, 1, ps), "alloc page for slot %d failed", s);
        slot_page[static_cast<size_t>(s)] = ps[0];
    }
    CHECK(pool.sync_all_block_tables_to_device(), "sync_all_block_tables_to_device failed");
    const nb::NemoBatchKvPoolDesc kv_desc = to_kv_desc(pool.device_view());
    const size_t page_bytes = pool.stats().page_stride_bytes;

    // Shared deterministic weights & fixed Slot[0] inputs for bucket-2 vs bucket-64 invariance check
    uint32_t rng = 0x66778899u;
    std::vector<__nv_bfloat16> h_cw(static_cast<size_t>(dim_tot) * 4);
    std::vector<float> h_al(kH_gdp), h_dtb(kH_gdp), h_on(dim_o), h_knw(kIdxD), h_knb(kIdxD), h_rl(3), h_gm(kH_model);
    for (auto& x : h_cw)  x = __float2bfloat16(rand_sym(rng, 0.4f));
    for (auto& x : h_al)  x = rand_sym(rng, 0.8f) - 1.5f;
    for (auto& x : h_dtb) x = rand_sym(rng, 0.6f);
    for (auto& x : h_on)  x = 0.7f + std::fabs(rand_sym(rng, 0.5f));
    for (auto& x : h_knw) x = 0.9f + rand_sym(rng, 0.2f);
    for (auto& x : h_knb) x = rand_sym(rng, 0.1f);
    for (auto& x : h_rl)  x = rand_sym(rng, 1.0f);
    for (auto& x : h_gm)  x = 0.8f + std::fabs(rand_sym(rng, 0.4f));

    DevBuf<__nv_bfloat16> d_cw(h_cw.size()); d_cw.h2d(h_cw);
    DevBuf<float> d_al(kH_gdp), d_dtb(kH_gdp), d_on(dim_o), d_knw(kIdxD), d_knb(kIdxD), d_rl(3), d_gm(kH_model);
    d_al.h2d(h_al); d_dtb.h2d(h_dtb); d_on.h2d(h_on); d_knw.h2d(h_knw); d_knb.h2d(h_knb); d_rl.h2d(h_rl); d_gm.h2d(h_gm);

    // Pre-seed Slot[0] KV page & GDP slab so Slot[0] can be compared identically across B=2 and B=64!
    std::vector<uint8_t> h_slot0_slab_init(slot_bytes);
    for (size_t i = 0; i < s_bytes / sizeof(float); ++i) {
        const float v = rand_sym(rng, 0.2f);
        std::memcpy(h_slot0_slab_init.data() + i * sizeof(float), &v, sizeof(float));
    }
    for (size_t i = 0; i < 3ULL * dim_tot; ++i) {
        const __nv_bfloat16 b = __float2bfloat16(rand_sym(rng, 0.3f));
        std::memcpy(h_slot0_slab_init.data() + s_bytes + i * sizeof(__nv_bfloat16), &b, sizeof(__nv_bfloat16));
    }
    // Seed 128 tokens of KV + DSA history into Slot[0]'s page
    {
        std::vector<__half> hK(static_cast<size_t>(kKvLen) * kQsaD), hV(static_cast<size_t>(kKvLen) * kQsaD),
                            hKr(static_cast<size_t>(kKvLen) * kIdxD);
        for (auto& x : hK)  x = __float2half(rand_sym(rng, 0.9f));
        for (auto& x : hV)  x = __float2half(rand_sym(rng, 0.7f));
        for (auto& x : hKr) x = __float2half(rand_sym(rng, 1.0f));
        std::vector<int32_t> rs(kKvLen, 0), rp(kKvLen); std::iota(rp.begin(), rp.end(), 0);
        DevBuf<__half> dK(hK.size()), dV(hV.size()), dKr(hKr.size()); dK.h2d(hK); dV.h2d(hV); dKr.h2d(hKr);
        DevBuf<int32_t> drs(kKvLen), drp(kKvLen); drs.h2d(rs); drp.h2d(rp);
        nb::launch_nemo_batch_dsa_k_ln_quant_scatter_fp8(dKr.ptr, d_knw.ptr, d_knb.ptr, kv_desc, 0, drs.ptr, drp.ptr, kKvLen, kDsaLnEps);
        nb::launch_nemo_batch_qsa_kv_scatter(dK.ptr, dV.ptr, kv_desc, 0, drs.ptr, drp.ptr, kKvLen, nb::NEMO_KV_K8V8);
        CHECK_CUDA(cudaDeviceSynchronize());
    }
    // Clone Slot[0]'s KV page snapshot to all other slots (except canary slot 63) so every active slot has valid history
    std::vector<uint8_t> h_slot0_page_init(page_bytes);
    CHECK_CUDA(cudaMemcpy(h_slot0_page_init.data(),
                          kv_desc.pool_base + static_cast<size_t>(slot_page[0]) * page_bytes,
                          page_bytes, cudaMemcpyDeviceToHost));
    for (int s = 1; s < kMaxSlots - 1; ++s) {
        CHECK_CUDA(cudaMemcpy(kv_desc.pool_base + static_cast<size_t>(slot_page[static_cast<size_t>(s)]) * page_bytes,
                              h_slot0_page_init.data(), page_bytes, cudaMemcpyHostToDevice));
    }

    // Fixed row-0 inputs shared across all buckets for B=2 vs B=64 invariance check
    std::vector<__half> h_q0(dim_q), h_k0(dim_k), h_v0(dim_v), h_z0(dim_o), h_b0(kH_gdp * kGdpP), h_a0(kH_gdp);
    std::vector<__half> h_qsaQ0(kHq * kQsaD), h_qsaK0(kQsaD), h_qsaV0(kQsaD), h_idxK0(kIdxD),
                        h_idxQ0(kIdxH * kIdxD), h_idxW0(kIdxH);
    std::vector<float>  h_st0(3 * kH_model), h_log0(kVocab);
    for (auto& x : h_q0)    x = __float2half(rand_sym(rng, 0.8f));
    for (auto& x : h_k0)    x = __float2half(rand_sym(rng, 0.8f));
    for (auto& x : h_v0)    x = __float2half(rand_sym(rng, 0.8f));
    for (auto& x : h_z0)    x = __float2half(rand_sym(rng, 0.8f));
    for (auto& x : h_b0)    x = __float2half(rand_sym(rng, 1.0f));
    for (auto& x : h_a0)    x = __float2half(rand_sym(rng, 1.0f));
    for (auto& x : h_qsaQ0) x = __float2half(rand_sym(rng, 0.9f));
    for (auto& x : h_qsaK0) x = __float2half(rand_sym(rng, 0.9f));
    for (auto& x : h_qsaV0) x = __float2half(rand_sym(rng, 0.7f));
    for (auto& x : h_idxK0) x = __float2half(rand_sym(rng, 1.0f));
    for (auto& x : h_idxQ0) x = __float2half(rand_sym(rng, 1.0f));
    for (auto& x : h_idxW0) x = __float2half(0.3f + std::fabs(rand_sym(rng, 0.6f)));
    for (auto& x : h_st0)   x = rand_sym(rng, 1.2f);
    for (auto& x : h_log0)  x = rand_sym(rng, 3.0f);

    std::vector<__half>  slot0_gdp_b2, slot0_qsa_b2, slot0_hc3_b2;
    int32_t              slot0_tok_b2 = -1;

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    const int canary_slot = kMaxSlots - 1;
    std::vector<uint8_t> canary_slab_before(slot_bytes), canary_page_before(page_bytes);
    CHECK_CUDA(cudaMemcpy(canary_slab_before.data(), slot_ptrs[static_cast<size_t>(canary_slot)], slot_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(canary_page_before.data(),
                          kv_desc.pool_base + static_cast<size_t>(slot_page[static_cast<size_t>(canary_slot)]) * page_bytes,
                          page_bytes, cudaMemcpyDeviceToHost));

    for (int B : {2, 8, 16, 32, 64}) {
        const int n_active = (B == 2) ? 1 : (B - (B / 4));
        std::vector<int32_t> h_rs(static_cast<size_t>(B), -1);
        std::vector<int32_t> h_rp(static_cast<size_t>(B), 0);
        for (int r = 0; r < n_active; ++r) {
            h_rs[static_cast<size_t>(r)] = r; // slots 0..n_active-1 (canary slot 63 NEVER used!)
            h_rp[static_cast<size_t>(r)] = kKvLen; // position 128 (so causal_len=129 > kTopK=64)
        }

        // Build per-bucket input buffers (row 0 = fixed h_*0, rows 1..B-1 = deterministic random)
        std::vector<__half> h_q(static_cast<size_t>(B) * dim_q), h_k(static_cast<size_t>(B) * dim_k),
                            h_v(static_cast<size_t>(B) * dim_v), h_z(static_cast<size_t>(B) * dim_o),
                            h_b(static_cast<size_t>(B) * kH_gdp * kGdpP), h_a(static_cast<size_t>(B) * kH_gdp),
                            h_qsaQ(static_cast<size_t>(B) * kHq * kQsaD), h_qsaK(static_cast<size_t>(B) * kQsaD),
                            h_qsaV(static_cast<size_t>(B) * kQsaD), h_idxK(static_cast<size_t>(B) * kIdxD),
                            h_idxQ(static_cast<size_t>(B) * kIdxH * kIdxD), h_idxW(static_cast<size_t>(B) * kIdxH);
        std::vector<float>  h_st(static_cast<size_t>(B) * 3 * kH_model), h_log(static_cast<size_t>(B) * kVocab);
        for (auto& x : h_q)    x = __float2half(rand_sym(rng, 0.8f));
        for (auto& x : h_k)    x = __float2half(rand_sym(rng, 0.8f));
        for (auto& x : h_v)    x = __float2half(rand_sym(rng, 0.8f));
        for (auto& x : h_z)    x = __float2half(rand_sym(rng, 0.8f));
        for (auto& x : h_b)    x = __float2half(rand_sym(rng, 1.0f));
        for (auto& x : h_a)    x = __float2half(rand_sym(rng, 1.0f));
        for (auto& x : h_qsaQ) x = __float2half(rand_sym(rng, 0.9f));
        for (auto& x : h_qsaK) x = __float2half(rand_sym(rng, 0.9f));
        for (auto& x : h_qsaV) x = __float2half(rand_sym(rng, 0.7f));
        for (auto& x : h_idxK) x = __float2half(rand_sym(rng, 1.0f));
        for (auto& x : h_idxQ) x = __float2half(rand_sym(rng, 1.0f));
        for (auto& x : h_idxW) x = __float2half(0.3f + std::fabs(rand_sym(rng, 0.6f)));
        for (auto& x : h_st)   x = rand_sym(rng, 1.2f);
        for (auto& x : h_log)  x = rand_sym(rng, 3.0f);

        std::memcpy(h_q.data(),    h_q0.data(),    h_q0.size() * sizeof(__half));
        std::memcpy(h_k.data(),    h_k0.data(),    h_k0.size() * sizeof(__half));
        std::memcpy(h_v.data(),    h_v0.data(),    h_v0.size() * sizeof(__half));
        std::memcpy(h_z.data(),    h_z0.data(),    h_z0.size() * sizeof(__half));
        std::memcpy(h_b.data(),    h_b0.data(),    h_b0.size() * sizeof(__half));
        std::memcpy(h_a.data(),    h_a0.data(),    h_a0.size() * sizeof(__half));
        std::memcpy(h_qsaQ.data(), h_qsaQ0.data(), h_qsaQ0.size() * sizeof(__half));
        std::memcpy(h_qsaK.data(), h_qsaK0.data(), h_qsaK0.size() * sizeof(__half));
        std::memcpy(h_qsaV.data(), h_qsaV0.data(), h_qsaV0.size() * sizeof(__half));
        std::memcpy(h_idxK.data(), h_idxK0.data(), h_idxK0.size() * sizeof(__half));
        std::memcpy(h_idxQ.data(), h_idxQ0.data(), h_idxQ0.size() * sizeof(__half));
        std::memcpy(h_idxW.data(), h_idxW0.data(), h_idxW0.size() * sizeof(__half));
        std::memcpy(h_st.data(),   h_st0.data(),   h_st0.size() * sizeof(float));
        std::memcpy(h_log.data(),  h_log0.data(),  h_log0.size() * sizeof(float));

        // Sample params & CSR penalties
        std::vector<nb::NemoBatchSampleParamsDevice> h_sp(static_cast<size_t>(B));
        std::vector<nb::NemoBatchPenaltyEntry> h_pent;
        std::vector<int32_t> h_poff(static_cast<size_t>(B + 1), 0);
        for (int r = 0; r < B; ++r) {
            h_poff[static_cast<size_t>(r)] = static_cast<int32_t>(h_pent.size());
            h_sp[static_cast<size_t>(r)] = {
                0.85f, 0.95f, 0.05f, 0.5f, 0.2f, 1.2f, 64, kKvLen,
                nb::kNemoBatchDefaultSeed ^ (static_cast<uint64_t>(r + 1) * 1315423911ULL)
            };
            for (int j = 0; j < 16; ++j) h_pent.push_back({(j * 37 + r * 11) % kVocab, (j % 3) + 1});
        }
        h_poff[static_cast<size_t>(B)] = static_cast<int32_t>(h_pent.size());

        DevBuf<int32_t> d_rs(B), d_rp(B), d_poff(B + 1), d_tok_out(B), d_topk(static_cast<size_t>(B) * kTopK);
        DevBuf<__half>  d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size()), d_z(h_z.size()),
                        d_b(h_b.size()), d_a(h_a.size()), d_gdp_out(static_cast<size_t>(B) * dim_o),
                        d_qsaQ(h_qsaQ.size()), d_qsaK(h_qsaK.size()), d_qsaV(h_qsaV.size()),
                        d_qsa_out(static_cast<size_t>(B) * kHq * kQsaD),
                        d_idxK(h_idxK.size()), d_idxQ(h_idxQ.size()), d_idxW(h_idxW.size()),
                        d_hc3_out(static_cast<size_t>(B) * kH_model);
        DevBuf<float>   d_qt(h_q.size()), d_kt(h_k.size()), d_vt(h_v.size()),
                        d_scores(static_cast<size_t>(B) * (kKvLen + 1)),
                        d_st(h_st.size()), d_log(h_log.size()),
                        d_bv(static_cast<size_t>(B) * nb::kNemoBatchSamplerStage1Blks * nb::kNemoBatchSamplerMaxTopK);
        DevBuf<int32_t> d_bi(static_cast<size_t>(B) * nb::kNemoBatchSamplerStage1Blks * nb::kNemoBatchSamplerMaxTopK);
        DevBuf<nb::NemoBatchSampleParamsDevice> d_sp(B);
        DevBuf<nb::NemoBatchPenaltyEntry>       d_pent(h_pent.size());

        const int n_splits = nb::nemo_batch_qsa_decode_splits(B);
        DevBuf<uint8_t> d_qsa_sc(nb::nemo_batch_qsa_decode_scratch_bytes(B, kHq, n_splits));

        d_gdp_out.zero(); d_qsa_out.zero(); d_hc3_out.zero();
        d_rs.h2d(h_rs); d_rp.h2d(h_rp); d_poff.h2d(h_poff);
        d_q.h2d(h_q); d_k.h2d(h_k); d_v.h2d(h_v); d_z.h2d(h_z); d_b.h2d(h_b); d_a.h2d(h_a);
        d_qsaQ.h2d(h_qsaQ); d_qsaK.h2d(h_qsaK); d_qsaV.h2d(h_qsaV);
        d_idxK.h2d(h_idxK); d_idxQ.h2d(h_idxQ); d_idxW.h2d(h_idxW);
        d_st.h2d(h_st); d_sp.h2d(h_sp); d_pent.h2d(h_pent);

        nb::NemoBatchPenaltyCsrDesc csr{};
        csr.entries     = d_pent.ptr;
        csr.row_offsets = d_poff.ptr;
        csr.use_pen     = nullptr;
        csr.overflow    = nullptr;

        // Capture full batched decode chain into a single CUDA Graph!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        nb::launch_nemo_batch_gdp_conv1d_silu_decode(
            d_q.ptr, d_k.ptr, d_v.ptr, d_cw.ptr, nullptr, sdesc, 0, d_rs.ptr,
            d_qt.ptr, d_kt.ptr, d_vt.ptr, B, dim_q, dim_k, dim_v, stream);
        nb::launch_nemo_batch_gdp_decode_fused(
            d_qt.ptr, d_kt.ptr, d_vt.ptr, d_z.ptr, d_b.ptr, d_a.ptr,
            d_al.ptr, d_dtb.ptr, d_on.ptr, sdesc, 0, d_rs.ptr, d_gdp_out.ptr, B, kH_gdp, kRmsEps, false, 0.0f, stream);
        nb::launch_nemo_batch_dsa_k_ln_quant_scatter_fp8(
            d_idxK.ptr, d_knw.ptr, d_knb.ptr, kv_desc, 0, d_rs.ptr, d_rp.ptr, B, kDsaLnEps, stream);
        nb::launch_nemo_batch_qsa_kv_scatter(
            d_qsaK.ptr, d_qsaV.ptr, kv_desc, 0, d_rs.ptr, d_rp.ptr, B, nb::NEMO_KV_K8V8, stream);
        nb::launch_nemo_batch_dsa_score_fp8(
            d_idxQ.ptr, d_idxW.ptr, kv_desc, 0, d_rs.ptr, d_rp.ptr, d_scores.ptr,
            B, kKvLen + 1, kKvLen + 1, kTopK, kIdxScale, stream);
        nb::launch_nemo_batch_dsa_topk_select(
            d_scores.ptr, d_rs.ptr, d_rp.ptr, d_topk.ptr, B, kKvLen + 1, kTopK, kMaxSlots, stream);
        nb::launch_nemo_batch_qsa_decode(
            d_qsaQ.ptr, kv_desc, 0, d_rs.ptr, d_rp.ptr, d_topk.ptr, kTopK,
            d_qsa_sc.ptr, d_qsa_out.ptr, B, kHq, n_splits, nb::NEMO_KV_K8V8, kAttnScale, stream);
        nb::launch_nemo_batch_hc3_emit_read_rmsnorm(
            d_st.ptr, d_rl.ptr, d_gm.ptr, nullptr, d_rs.ptr, d_hc3_out.ptr, B, kH_model, kMaxSlots, kRmsEps, stream);
        nb::launch_nemo_batch_apply_sparse_penalties(
            d_log.ptr, d_sp.ptr, d_rs.ptr, csr, B, kVocab, kMaxSlots, stream);
        nb::launch_nemo_batch_sample_topk(
            d_log.ptr, d_bv.ptr, d_bi.ptr, d_sp.ptr, d_rp.ptr, d_rs.ptr, d_tok_out.ptr, nullptr,
            B, kVocab, kMaxSlots, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // 10x deterministic replay from identical initial state
        std::vector<__half>  ref_gdp, ref_qsa, ref_hc3;
        std::vector<int32_t> ref_tok;
        for (int rep = 0; rep < 10; ++rep) {
            for (int r = 0; r < n_active; ++r) {
                CHECK_CUDA(cudaMemcpyAsync(slot_ptrs[static_cast<size_t>(r)], h_slot0_slab_init.data(),
                                           slot_bytes, cudaMemcpyHostToDevice, stream));
            }
            CHECK_CUDA(cudaMemcpyAsync(d_log.ptr, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_tok_out.ptr, 0xFF, static_cast<size_t>(B) * sizeof(int32_t), stream));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<__half> cur_gdp, cur_qsa, cur_hc3;
            std::vector<int32_t> cur_tok;
            d_gdp_out.d2h(cur_gdp); d_qsa_out.d2h(cur_qsa); d_hc3_out.d2h(cur_hc3); d_tok_out.d2h(cur_tok);

            if (rep == 0) {
                ref_gdp = cur_gdp; ref_qsa = cur_qsa; ref_hc3 = cur_hc3; ref_tok = cur_tok;
            } else {
                CHECK(compare_fp16(cur_gdp.data(), ref_gdp.data(), cur_gdp.size()).diff_bits == 0,
                      "Graph B=%d rep=%d GDP nondeterminism!", B, rep);
                CHECK(compare_fp16(cur_qsa.data(), ref_qsa.data(), cur_qsa.size()).diff_bits == 0,
                      "Graph B=%d rep=%d QSA nondeterminism!", B, rep);
                CHECK(compare_fp16(cur_hc3.data(), ref_hc3.data(), cur_hc3.size()).diff_bits == 0,
                      "Graph B=%d rep=%d HC3 nondeterminism!", B, rep);
                CHECK(cur_tok == ref_tok, "Graph B=%d rep=%d sampler token nondeterminism!", B, rep);
            }
        }

        // Save Slot[0] outputs for B=2 and compare bit-exact against B=64!
        if (B == 2) {
            slot0_gdp_b2.assign(ref_gdp.begin(), ref_gdp.begin() + dim_o);
            slot0_qsa_b2.assign(ref_qsa.begin(), ref_qsa.begin() + kHq * kQsaD);
            slot0_hc3_b2.assign(ref_hc3.begin(), ref_hc3.begin() + kH_model);
            slot0_tok_b2 = ref_tok[0];
        } else if (B == 64) {
            CHECK(compare_fp16(ref_gdp.data(), slot0_gdp_b2.data(), dim_o).diff_bits == 0,
                  "Bucket-2 vs Bucket-64 Slot[0] GDP invariance failed!");
            // Note: QSA split count changes (n_splits=64 @ B=2 vs n_splits=16 @ B=64), so verify <= 1e-3f FP16 parity
            const DiffMetrics dq = compare_fp16(ref_qsa.data(), slot0_qsa_b2.data(), kHq * kQsaD);
            CHECK(dq.n_nan_inf == 0 && dq.max_abs <= 1e-3f,
                  "Bucket-2 vs Bucket-64 Slot[0] QSA invariance err=%.3e", dq.max_abs);
            CHECK(compare_fp16(ref_hc3.data(), slot0_hc3_b2.data(), kH_model).diff_bits == 0,
                  "Bucket-2 vs Bucket-64 Slot[0] HC3 invariance failed!");
            CHECK(ref_tok[0] == slot0_tok_b2,
                  "Bucket-2 vs Bucket-64 Slot[0] sampler token mismatch: %d vs %d", ref_tok[0], slot0_tok_b2);
        }

        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));

        std::vector<uint8_t> canary_slab_after(slot_bytes), canary_page_after(page_bytes);
        CHECK_CUDA(cudaMemcpy(canary_slab_after.data(), slot_ptrs[static_cast<size_t>(canary_slot)], slot_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(canary_page_after.data(),
                              kv_desc.pool_base + static_cast<size_t>(slot_page[static_cast<size_t>(canary_slot)]) * page_bytes,
                              page_bytes, cudaMemcpyDeviceToHost));
        CHECK(count_byte_diffs(canary_slab_before, canary_slab_after) == 0, "Graph B=%d mutated canary slab", B);
        CHECK(count_byte_diffs(canary_page_before, canary_page_after) == 0, "Graph B=%d mutated canary page", B);

        std::printf("  [PASS] CUDA Graph B=%2d (active=%2d, dummy=%2d, 10x replay): diff_bits=0 canary=0B\n",
                    B, n_active, B - n_active);
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("  [PASS] Bucket-2 vs Bucket-64 Slot[0] row invariance verified (GDP=0b, HC3=0b, tok=EXACT, QSA<=1e-3)\n");
}

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("========================================================================\n");
    std::printf("Phylotic Phase 4a — Nano Continuous Batching L1 GPU Parity Suite\n");
    std::printf("GPU: %s (SM %d.%d, %.2f GiB VRAM)\n",
                prop.name, prop.major, prop.minor,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("========================================================================\n");

    run_suite1_gdp_parity();
    run_suite2_qsa_parity();
    run_suite3_dsa_parity();
    run_suite4_hc3_penalties_sampler();
    run_suite5_migration_and_cow();
    run_suite6_cuda_graph_determinism();

    std::printf("\n[ALL 6 SUITES PASSED] test_nemochonk_batch_parity 100%% GREEN!\n");
    return 0;
}
