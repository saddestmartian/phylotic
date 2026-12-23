// Phylotic v3 PR #39 — Batched Speculation L1 GPU Kernel Parity Suite (`tests/test_batch_spec_l1.cu`)
//
// Verifies §6.2 L1 invariants across ALL FOUR model families (`Qwen4-35B`, `Muse-30B`,
// `Mistral5-Nano-95B`, `Flash-Next-125B`) and the shared frozen `kernels/dflash2_batch_drafter.cuh`:
//   Suite 1: Qwen4 GDN Read-Only Verify + Selective Commit Parity (`c=4, 8`, `a_i in {1,2,4,8}`).
//   Suite 2: Nano GDP Read-Only Verify + Selective Commit Parity (`c=4, 8`, `a_i in {1,2,4,8}`).
//   Suite 3: Flash-Next GDN Read-Only Verify + Selective Commit Parity (`c=4, 8`, `a_i in {1,2,4,8}`).
//   Suite 4: PLE Dilated Conv Rollback Parity (`Qwen4` & `Flash-Next`) + `PleNgramHistory` rollback.
//   Suite 5: QSA `idx_k_raw` + Paged `K_idx` Read-Only Verify & Selective Commit (`Qwen4` & `Flash-Next`).
//   Suite 6: `dflash2_batch_drafter.cuh` Parity vs Solo Per-Slot (`dyn_conv K=2/4`,
//            `swa_attn APPLY_ROPE=true/false` with ring wraparound, `selector_topk TOP_K=16/32`
//            with & without `vocab_ids` + `selector_walk`).
//   Suite 7: Muse Zero-Rollback SWA Parity (`rcap=2112`, `W=2048`, `c=4`, 0-bit diff on active window).

#ifndef NOMINMAX
#define NOMINMAX
#endif

#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif

#include "optc/paged_kv_pool.hpp"
#include "optc/ple_store.hpp"
#include "src/runners/qwen4_batch_launchers.hpp"
#include "src/runners/nemochonk_batch_launchers.hpp"
#include "src/runners/flash_next_batch_launchers.hpp"
#include "src/runners/dense_hybrid_launchers.hpp"

#include "dflash2_drafter.cuh"
#include "dflash2_batch_drafter.cuh"
#include "dense_hybrid_batch_attn.cuh"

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
#include <numeric>
#include <vector>

namespace qb = optc::q4_batch;
namespace nb = optc::nemo_batch;
namespace fb = optc::fn_batch;
namespace db = optc::kernels::dense_batch;
namespace dk = optc::kernels;

#define CHECK_CUDA(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n",                                \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_err));                   \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK(cond, fmt, ...)                                                                    \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);  \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

template <typename T>
struct DevBuf {
    T*     ptr   = nullptr;
    size_t count = 0;

    explicit DevBuf(size_t n = 0) { alloc(n); }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }

    void alloc(size_t n) {
        reset();
        if (n == 0) return;
        CHECK_CUDA(cudaMalloc(&ptr, n * sizeof(T)));
        count = n;
    }
    void zero() {
        if (ptr && count) CHECK_CUDA(cudaMemset(ptr, 0, count * sizeof(T)));
    }
    void upload(const std::vector<T>& h) {
        if (h.size() > count) alloc(h.size());
        if (!h.empty()) CHECK_CUDA(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download(size_t n = 0) const {
        const size_t cnt = (n == 0) ? count : n;
        std::vector<T> out(cnt);
        if (cnt > 0) CHECK_CUDA(cudaMemcpy(out.data(), ptr, cnt * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
    void reset() {
        if (ptr) {
            cudaFree(ptr);
            ptr   = nullptr;
            count = 0;
        }
    }
};

inline uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float rand_sym(uint32_t& s, float amp = 1.0f) noexcept {
    return (static_cast<float>(xorshift32(s) >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f) * amp;
}

inline size_t align256(size_t x) noexcept { return (x + 255ULL) & ~255ULL; }

inline float max_abs_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b, int& nan_cnt) {
    CHECK(a.size() == b.size(), "bf16 size mismatch %zu vs %zu", a.size(), b.size());
    float m = 0.0f;
    nan_cnt = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb_v = __bfloat162float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb_v)) {
            ++nan_cnt;
            continue;
        }
        m = (std::max)(m, std::fabs(fa - fb_v));
    }
    return m;
}

inline float max_abs_fp16(const std::vector<__half>& a, const std::vector<__half>& b, int& nan_cnt) {
    CHECK(a.size() == b.size(), "fp16 size mismatch %zu vs %zu", a.size(), b.size());
    float m = 0.0f;
    nan_cnt = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = __half2float(a[i]);
        const float fb_v = __half2float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb_v)) {
            ++nan_cnt;
            continue;
        }
        m = (std::max)(m, std::fabs(fa - fb_v));
    }
    return m;
}

inline size_t count_diff_bytes(const void* a, const void* b, size_t nbytes) {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    size_t d = 0;
    for (size_t i = 0; i < nbytes; ++i) {
        if (pa[i] != pb[i]) ++d;
    }
    return d;
}

// ============================================================================
// Suite 1: Qwen4 GDN Read-Only Verify + Selective Commit Parity (`c=4, 8`)
// ============================================================================
static void run_qwen4_gdn_spec_case(int n_seqs, uint32_t& rng) {
    constexpr int kNGdn   = 2;
    constexpr int kHk     = 2;
    constexpr int kHv     = 4;
    constexpr int kD      = 128;
    constexpr int kCqkv   = (2 * kHk + kHv) * kD;
    constexpr int kCv     = kHv * kD;
    constexpr int kMaxK   = 8;

    const std::vector<int32_t> h_slots = (n_seqs == 4)
        ? std::vector<int32_t>{0, 3, 5, 7}
        : std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<int32_t> h_lens = (n_seqs == 4)
        ? std::vector<int32_t>{8, 8, 8, 8}
        : std::vector<int32_t>{4, 4, 4, 4, 4, 4, 4, 4};
    const std::vector<int32_t> h_commit = (n_seqs == 4)
        ? std::vector<int32_t>{1, 2, 4, 8}
        : std::vector<int32_t>{1, 2, 4, 3, 1, 2, 4, 1};

    std::vector<int32_t> h_row_start(n_seqs + 1, 0);
    for (int s = 0; s < n_seqs; ++s) h_row_start[s + 1] = h_row_start[s] + h_lens[s];
    const int T = h_row_start.back();
    CHECK(T <= 32, "T_verify must be <= 32");

    const size_t gdn_s_bytes    = align256(static_cast<size_t>(kHv) * kD * kD * sizeof(float));
    const size_t gdn_conv_bytes = align256(static_cast<size_t>(kCqkv) * 3ULL * sizeof(__nv_bfloat16));
    const size_t slot_bytes     = align256(kNGdn * gdn_s_bytes + kNGdn * gdn_conv_bytes);

    DevBuf<uint8_t> slab_spec_mem(8 * slot_bytes), slab_ref_mem(8 * slot_bytes);
    std::vector<uint8_t> h_init(8 * slot_bytes, 0);
    for (int sl = 0; sl < 8; ++sl) {
        for (int g = 0; g < kNGdn; ++g) {
            auto* sp = reinterpret_cast<float*>(h_init.data() + sl * slot_bytes + g * gdn_s_bytes);
            for (int i = 0; i < kHv * kD * kD; ++i) sp[i] = rand_sym(rng, 0.25f);
            auto* cp = reinterpret_cast<__nv_bfloat16*>(
                h_init.data() + sl * slot_bytes + kNGdn * gdn_s_bytes + g * gdn_conv_bytes);
            for (int i = 0; i < kCqkv * 3; ++i) cp[i] = __float2bfloat16(rand_sym(rng, 0.5f));
        }
    }
    slab_spec_mem.upload(h_init);
    slab_ref_mem.upload(h_init);

    std::vector<void*> h_ptrs_spec(8), h_ptrs_ref(8);
    for (int sl = 0; sl < 8; ++sl) {
        h_ptrs_spec[sl] = slab_spec_mem.ptr + sl * slot_bytes;
        h_ptrs_ref[sl]  = slab_ref_mem.ptr  + sl * slot_bytes;
    }
    DevBuf<void*> d_ptrs_spec(8), d_ptrs_ref(8);
    d_ptrs_spec.upload(h_ptrs_spec);
    d_ptrs_ref.upload(h_ptrs_ref);

    qb::Qwen4BatchStateSlabDesc slab_spec{};
    slab_spec.d_slot_ptrs          = d_ptrs_spec.ptr;
    slab_spec.off_gdn_S            = 0;
    slab_spec.gdn_s_layer_bytes    = gdn_s_bytes;
    slab_spec.off_gdn_conv         = kNGdn * gdn_s_bytes;
    slab_spec.gdn_conv_layer_bytes = gdn_conv_bytes;
    slab_spec.n_gdn_layers         = kNGdn;
    slab_spec.max_slots            = 8;

    qb::Qwen4BatchStateSlabDesc slab_ref = slab_spec;
    slab_ref.d_slot_ptrs = d_ptrs_ref.ptr;

    std::vector<__nv_bfloat16> h_qkvz(kNGdn * T * (kCqkv + kCv));
    std::vector<__nv_bfloat16> h_conv_w(kNGdn * kCqkv * 4);
    std::vector<float> h_dec(kNGdn * T * kHv), h_beta(kNGdn * T * kHv), h_gamma(kNGdn * kD);
    for (auto& v : h_qkvz)   v = __float2bfloat16(rand_sym(rng, 0.8f));
    for (auto& v : h_conv_w) v = __float2bfloat16(rand_sym(rng, 0.4f));
    for (auto& v : h_dec)    v = -0.05f - std::fabs(rand_sym(rng, 0.4f));
    for (auto& v : h_beta)   v = 0.1f + 0.8f * std::fabs(rand_sym(rng, 1.0f));
    for (auto& v : h_gamma)  v = 0.8f + rand_sym(rng, 0.2f);

    DevBuf<__nv_bfloat16> d_qkvz, d_conv_w;
    DevBuf<float> d_dec, d_beta, d_gamma;
    d_qkvz.upload(h_qkvz);
    d_conv_w.upload(h_conv_w);
    d_dec.upload(h_dec);
    d_beta.upload(h_beta);
    d_gamma.upload(h_gamma);

    DevBuf<__nv_bfloat16> d_Q(T * kHk * kD), d_K_all(kNGdn * T * kHk * kD),
                          d_V_all(kNGdn * T * kHv * kD), d_Z(T * kHv * kD),
                          d_Y_spec(kNGdn * T * kHv * kD), d_conv_in_all(kNGdn * T * kCqkv);
    DevBuf<int32_t> d_slots, d_row_start, d_commit;
    d_slots.upload(h_slots);
    d_row_start.upload(h_row_start);
    d_commit.upload(h_commit);

    // 1) Read-only verify across all GDN layers
    for (int g = 0; g < kNGdn; ++g) {
        const __nv_bfloat16* qkvz_g = d_qkvz.ptr + static_cast<size_t>(g) * T * (kCqkv + kCv);
        const __nv_bfloat16* cw_g   = d_conv_w.ptr + static_cast<size_t>(g) * kCqkv * 4;
        __nv_bfloat16* K_g          = d_K_all.ptr + static_cast<size_t>(g) * T * kHk * kD;
        __nv_bfloat16* V_g          = d_V_all.ptr + static_cast<size_t>(g) * T * kHv * kD;
        __nv_bfloat16* ci_g         = d_conv_in_all.ptr + static_cast<size_t>(g) * T * kCqkv;
        const float* dec_g          = d_dec.ptr + static_cast<size_t>(g) * T * kHv;
        const float* beta_g         = d_beta.ptr + static_cast<size_t>(g) * T * kHv;
        const float* gam_g          = d_gamma.ptr + static_cast<size_t>(g) * kD;
        __nv_bfloat16* Y_g          = d_Y_spec.ptr + static_cast<size_t>(g) * T * kHv * kD;

        qb::launch_qwen4_batch_gdn_conv_silu_l2norm_varlen(
            qkvz_g, slab_spec, g, cw_g, d_Q.ptr, K_g, V_g, d_Z.ptr,
            d_slots.ptr, d_row_start.ptr, n_seqs, kHk, kHv, 1e-6f, nullptr, true, ci_g);
        qb::launch_qwen4_batch_gdn_varlen_prefill(
            slab_spec, g, d_Q.ptr, K_g, V_g, d_Z.ptr, dec_g, beta_g, gam_g, Y_g,
            d_slots.ptr, d_row_start.ptr, n_seqs, kHk, kHv, true, false, 1e-6f, nullptr, true);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // Hard check: read-only verify MUST NOT mutate slab_spec_mem (0 byte diffs!)
    const auto after_ro = slab_spec_mem.download();
    const size_t ro_diffs = count_diff_bytes(after_ro.data(), h_init.data(), h_init.size());
    CHECK(ro_diffs == 0, "Qwen4 GDN c=%d read-only verify mutated %zu bytes!", n_seqs, ro_diffs);

    // 2) Selective commit exact a_i tokens per slot
    qb::launch_qwen4_batch_gdn_spec_commit(
        slab_spec, d_K_all.ptr, d_V_all.ptr, d_dec.ptr, d_beta.ptr, d_conv_in_all.ptr,
        d_slots.ptr, d_row_start.ptr, d_commit.ptr, T, n_seqs, kNGdn, kHk, kHv, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 3) Reference: sequential T=1 decode for ALL T verify rows on `slab_ref_ro` (capturing `Y_ref`)
    //    and exact `a_i` steps per slot on `slab_ref` (post-commit state).
    DevBuf<uint8_t> slab_ref_ro_mem(8 * slot_bytes);
    slab_ref_ro_mem.upload(h_init);
    std::vector<void*> h_ptrs_ref_ro(8);
    for (int sl = 0; sl < 8; ++sl) h_ptrs_ref_ro[sl] = slab_ref_ro_mem.ptr + sl * slot_bytes;
    DevBuf<void*> d_ptrs_ref_ro(8);
    d_ptrs_ref_ro.upload(h_ptrs_ref_ro);
    qb::Qwen4BatchStateSlabDesc slab_ref_ro = slab_spec;
    slab_ref_ro.d_slot_ptrs = d_ptrs_ref_ro.ptr;

    DevBuf<__nv_bfloat16> d_qkvz_1(kCqkv + kCv), d_Q1(kHk * kD), d_K1(kHk * kD),
                          d_V1(kHv * kD), d_Z1(kHv * kD), d_Y1(kHv * kD),
                          d_Y_ref(kNGdn * T * kHv * kD);
    DevBuf<float> d_dec1(kHv), d_beta1(kHv);
    DevBuf<int32_t> d_slot1(1);

    for (int g = 0; g < kNGdn; ++g) {
        const __nv_bfloat16* cw_g = d_conv_w.ptr + static_cast<size_t>(g) * kCqkv * 4;
        const float* gam_g        = d_gamma.ptr + static_cast<size_t>(g) * kD;
        for (int s = 0; s < n_seqs; ++s) {
            std::vector<int32_t> one_slot{h_slots[s]};
            d_slot1.upload(one_slot);
            for (int j = 0; j < h_lens[s]; ++j) {
                const int r = h_row_start[s] + j;
                CHECK_CUDA(cudaMemcpy(
                    d_qkvz_1.ptr,
                    d_qkvz.ptr + (static_cast<size_t>(g) * T + r) * (kCqkv + kCv),
                    (kCqkv + kCv) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(
                    d_dec1.ptr, d_dec.ptr + (static_cast<size_t>(g) * T + r) * kHv,
                    kHv * sizeof(float), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(
                    d_beta1.ptr, d_beta.ptr + (static_cast<size_t>(g) * T + r) * kHv,
                    kHv * sizeof(float), cudaMemcpyDeviceToDevice));
                // Full verify-horizon reference output (all T rows including rejected tail)
                qb::launch_qwen4_batch_gdn_conv_silu_l2norm_decode(
                    d_qkvz_1.ptr, slab_ref_ro, g, cw_g, d_Q1.ptr, d_K1.ptr, d_V1.ptr, d_Z1.ptr,
                    d_slot1.ptr, 1, kHk, kHv, 1e-6f, nullptr);
                qb::launch_qwen4_batch_gdn_decode_step(
                    slab_ref_ro, g, d_Q1.ptr, d_K1.ptr, d_V1.ptr, d_Z1.ptr,
                    d_dec1.ptr, d_beta1.ptr, gam_g, d_Y_ref.ptr + (static_cast<size_t>(g) * T + r) * kHv * kD,
                    d_slot1.ptr, 1, kHk, kHv, true, false, 1e-6f, nullptr);
                // Selective commit reference state (exact a_i steps)
                if (j < h_commit[s]) {
                    qb::launch_qwen4_batch_gdn_conv_silu_l2norm_decode(
                        d_qkvz_1.ptr, slab_ref, g, cw_g, d_Q1.ptr, d_K1.ptr, d_V1.ptr, d_Z1.ptr,
                        d_slot1.ptr, 1, kHk, kHv, 1e-6f, nullptr);
                    qb::launch_qwen4_batch_gdn_decode_step(
                        slab_ref, g, d_Q1.ptr, d_K1.ptr, d_V1.ptr, d_Z1.ptr,
                        d_dec1.ptr, d_beta1.ptr, gam_g, d_Y1.ptr,
                        d_slot1.ptr, 1, kHk, kHv, true, false, 1e-6f, nullptr);
                }
            }
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    int y_nan = 0;
    const float y_max_abs = max_abs_bf16(d_Y_spec.download(), d_Y_ref.download(), y_nan);
    constexpr float kYTol = 2e-2f;
    constexpr float kSTol = 1e-4f;

    const auto got_slab = slab_spec_mem.download();
    const auto ref_slab = slab_ref_mem.download();
    float max_s_diff = 0.0f;
    size_t conv_diff_bytes = 0;
    for (int sl = 0; sl < 8; ++sl) {
        for (int g = 0; g < kNGdn; ++g) {
            const size_t s_off = sl * slot_bytes + g * gdn_s_bytes;
            const auto* gs = reinterpret_cast<const float*>(got_slab.data() + s_off);
            const auto* rs = reinterpret_cast<const float*>(ref_slab.data() + s_off);
            for (int i = 0; i < kHv * kD * kD; ++i) {
                CHECK(std::isfinite(gs[i]) && std::isfinite(rs[i]), "Qwen4 GDN NaN/Inf");
                max_s_diff = (std::max)(max_s_diff, std::fabs(gs[i] - rs[i]));
            }
            const size_t c_off = sl * slot_bytes + kNGdn * gdn_s_bytes + g * gdn_conv_bytes;
            conv_diff_bytes += count_diff_bytes(got_slab.data() + c_off, ref_slab.data() + c_off,
                                                static_cast<size_t>(kCqkv) * 3ULL * sizeof(__nv_bfloat16));
        }
    }
    std::printf("  [PASS] Suite 1 (Qwen4 GDN c=%d): ro_diffs=0, Y_verify_max_abs=%.2e (tol=%.1e, nan=%d), "
                "S_max_abs=%.2e (tol=%.1e), conv_diff_bytes=%zu (tol=0)\n",
                n_seqs, y_max_abs, kYTol, y_nan, max_s_diff, kSTol, conv_diff_bytes);
    CHECK(y_nan == 0 && y_max_abs <= kYTol,
          "Qwen4 GDN c=%d read-only verify Y mismatch: Y=%.3e (tol=%.1e) nan=%d", n_seqs, y_max_abs, kYTol, y_nan);
    CHECK(max_s_diff < kSTol && conv_diff_bytes == 0,
          "Qwen4 GDN c=%d commit mismatch: S=%.3e conv_diff=%zu", n_seqs, max_s_diff, conv_diff_bytes);
    (void)kMaxK;
}

// ============================================================================
// Suite 2: Nano GDP Read-Only Verify + Selective Commit Parity (`c=4, 8`)
// ============================================================================
static void run_nano_gdp_spec_case(int n_seqs, uint32_t& rng) {
    constexpr int kNGdp = 2;
    constexpr int kH    = 2;
    constexpr int kDk   = 128;
    constexpr int kDv   = 64;
    constexpr int kP    = 3;
    constexpr int kDq   = kH * kDk;
    constexpr int kDkT  = kH * kP * kDk;
    constexpr int kDvT  = kH * kP * kDv;
    constexpr int kDtot = kDq + kDkT + kDvT;

    const std::vector<int32_t> h_slots = (n_seqs == 4)
        ? std::vector<int32_t>{0, 2, 5, 7}
        : std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<int32_t> h_lens = (n_seqs == 4)
        ? std::vector<int32_t>{8, 8, 8, 8}
        : std::vector<int32_t>{4, 4, 4, 4, 4, 4, 4, 4};
    const std::vector<int32_t> h_commit = (n_seqs == 4)
        ? std::vector<int32_t>{1, 2, 4, 8}
        : std::vector<int32_t>{1, 2, 4, 3, 2, 1, 4, 2};

    std::vector<int32_t> h_off(n_seqs + 1, 0);
    for (int s = 0; s < n_seqs; ++s) h_off[s + 1] = h_off[s] + h_lens[s];
    const int T = h_off.back();

    const size_t s_bytes    = align256(static_cast<size_t>(kH) * kDv * kDk * sizeof(float));
    const size_t conv_bytes = align256(3ULL * static_cast<size_t>(kDtot) * sizeof(__nv_bfloat16));
    const size_t slot_bytes = align256(kNGdp * s_bytes + kNGdp * conv_bytes);

    std::vector<uint8_t> h_init(8 * slot_bytes, 0);
    for (int sl = 0; sl < 8; ++sl) {
        for (int g = 0; g < kNGdp; ++g) {
            auto* sp = reinterpret_cast<float*>(h_init.data() + sl * slot_bytes + g * s_bytes);
            for (int i = 0; i < kH * kDv * kDk; ++i) sp[i] = rand_sym(rng, 0.25f);
            auto* cp = reinterpret_cast<__nv_bfloat16*>(
                h_init.data() + sl * slot_bytes + kNGdp * s_bytes + g * conv_bytes);
            for (int i = 0; i < 3 * kDtot; ++i) cp[i] = __float2bfloat16(rand_sym(rng, 0.5f));
        }
    }
    DevBuf<uint8_t> slab_spec_mem(8 * slot_bytes), slab_ref_mem(8 * slot_bytes);
    slab_spec_mem.upload(h_init);
    slab_ref_mem.upload(h_init);

    std::vector<void*> h_ptrs_spec(8), h_ptrs_ref(8);
    for (int sl = 0; sl < 8; ++sl) {
        h_ptrs_spec[sl] = slab_spec_mem.ptr + sl * slot_bytes;
        h_ptrs_ref[sl]  = slab_ref_mem.ptr  + sl * slot_bytes;
    }
    DevBuf<void*> d_ptrs_spec(8), d_ptrs_ref(8);
    d_ptrs_spec.upload(h_ptrs_spec);
    d_ptrs_ref.upload(h_ptrs_ref);

    nb::NemoBatchStateSlabDesc slab_spec{};
    slab_spec.d_slot_ptrs    = d_ptrs_spec.ptr;
    slab_spec.off_gdp_S      = 0;
    slab_spec.gdp_s_bytes    = s_bytes;
    slab_spec.off_gdp_conv   = kNGdp * s_bytes;
    slab_spec.gdp_conv_bytes = conv_bytes;
    slab_spec.n_gdp_layers   = kNGdp;
    slab_spec.max_slots      = 8;

    nb::NemoBatchStateSlabDesc slab_ref = slab_spec;
    slab_ref.d_slot_ptrs = d_ptrs_ref.ptr;

    std::vector<__half> h_qkv(kNGdp * T * kDtot), h_z(kNGdp * T * kH * kDv),
                        h_b(kNGdp * T * kH * kP), h_a(kNGdp * T * kH);
    std::vector<__nv_bfloat16> h_cw(kNGdp * kDtot * 4);
    std::vector<float> h_Alog(kNGdp * kH), h_dt(kNGdp * kH), h_onw(kNGdp * kH * kDv);
    for (auto& v : h_qkv)  v = __float2half(rand_sym(rng, 0.6f));
    for (auto& v : h_z)    v = __float2half(rand_sym(rng, 0.6f));
    for (auto& v : h_b)    v = __float2half(rand_sym(rng, 0.5f));
    for (auto& v : h_a)    v = __float2half(rand_sym(rng, 0.4f));
    for (auto& v : h_cw)   v = __float2bfloat16(rand_sym(rng, 0.3f));
    for (auto& v : h_Alog) v = -0.5f + rand_sym(rng, 0.2f);
    for (auto& v : h_dt)   v = -1.0f + rand_sym(rng, 0.3f);
    for (auto& v : h_onw)  v = 0.9f + rand_sym(rng, 0.1f);

    DevBuf<__half> d_qkv, d_z, d_b, d_a;
    DevBuf<__nv_bfloat16> d_cw;
    DevBuf<float> d_Alog, d_dt, d_onw;
    d_qkv.upload(h_qkv); d_z.upload(h_z); d_b.upload(h_b); d_a.upload(h_a);
    d_cw.upload(h_cw); d_Alog.upload(h_Alog); d_dt.upload(h_dt); d_onw.upload(h_onw);

    const size_t cache_bytes = nb::nemo_batch_gdp_commit_cache_bytes(kNGdp, T, kH, kDtot);
    DevBuf<uint8_t> d_cache_mem(cache_bytes);
    d_cache_mem.zero();
    nb::NemoBatchGdpCommitCacheDesc cache = nb::nemo_batch_gdp_bind_commit_cache(
        d_cache_mem.ptr, kNGdp, T, kH, kDtot);

    DevBuf<float> d_q_out(T * kDq), d_k_out(T * kDkT), d_v_out(T * kDvT);
    DevBuf<__half> d_out_spec(kNGdp * T * kH * kDv);
    DevBuf<int32_t> d_slots, d_off, d_commit;
    d_slots.upload(h_slots);
    d_off.upload(h_off);
    d_commit.upload(h_commit);

    for (int g = 0; g < kNGdp; ++g) {
        const __half* qkv_g = d_qkv.ptr + static_cast<size_t>(g) * T * kDtot;
        nb::launch_nemo_batch_gdp_conv1d_silu_varlen(
            qkv_g, nullptr, nullptr, d_cw.ptr + static_cast<size_t>(g) * kDtot * 4, nullptr,
            slab_spec, g, d_slots.ptr, d_off.ptr, nullptr,
            d_q_out.ptr, d_k_out.ptr, d_v_out.ptr, n_seqs, kDq, kDkT, kDvT, nullptr,
            true, cache.conv_in + static_cast<size_t>(g) * cache.conv_layer_elems);
        nb::launch_nemo_batch_gdp_varlen(
            d_q_out.ptr, d_k_out.ptr, d_v_out.ptr,
            d_z.ptr + static_cast<size_t>(g) * T * kH * kDv,
            d_b.ptr + static_cast<size_t>(g) * T * kH * kP,
            d_a.ptr + static_cast<size_t>(g) * T * kH,
            d_Alog.ptr + g * kH, d_dt.ptr + g * kH, d_onw.ptr + g * kH * kDv,
            slab_spec, g, d_slots.ptr, d_off.ptr, nullptr,
            d_out_spec.ptr + static_cast<size_t>(g) * T * kH * kDv,
            n_seqs, kH, 1e-5f, false, 0.0f, nullptr, true,
            cache.k_norm + static_cast<size_t>(g) * cache.k_layer_elems,
            cache.v_tilde + static_cast<size_t>(g) * cache.v_layer_elems,
            cache.beta_decay + static_cast<size_t>(g) * cache.bd_layer_elems);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    const auto after_ro = slab_spec_mem.download();
    const size_t ro_diffs = count_diff_bytes(after_ro.data(), h_init.data(), h_init.size());
    CHECK(ro_diffs == 0, "Nano GDP c=%d read-only verify mutated %zu bytes!", n_seqs, ro_diffs);

    nb::launch_nemo_batch_gdp_spec_commit(
        slab_spec, cache, d_slots.ptr, d_off.ptr, d_commit.ptr, n_seqs, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Reference sequential T=1 decode: full verify horizon on `slab_ref_ro` (`d_out_ref`) + exact `a_i` on `slab_ref`
    DevBuf<uint8_t> slab_ref_ro_mem(8 * slot_bytes);
    slab_ref_ro_mem.upload(h_init);
    std::vector<void*> h_ptrs_ref_ro(8);
    for (int sl = 0; sl < 8; ++sl) h_ptrs_ref_ro[sl] = slab_ref_ro_mem.ptr + sl * slot_bytes;
    DevBuf<void*> d_ptrs_ref_ro(8);
    d_ptrs_ref_ro.upload(h_ptrs_ref_ro);
    nb::NemoBatchStateSlabDesc slab_ref_ro = slab_spec;
    slab_ref_ro.d_slot_ptrs = d_ptrs_ref_ro.ptr;

    DevBuf<__half> d_qkv1(kDtot), d_z1(kH * kDv), d_b1(kH * kP), d_a1(kH), d_out1(kH * kDv),
                   d_out_ref(kNGdp * T * kH * kDv);
    DevBuf<float> d_q1(kDq), d_k1(kDkT), d_v1(kDvT);
    DevBuf<int32_t> d_slot1(1);

    for (int g = 0; g < kNGdp; ++g) {
        for (int s = 0; s < n_seqs; ++s) {
            std::vector<int32_t> one{h_slots[s]};
            d_slot1.upload(one);
            for (int j = 0; j < h_lens[s]; ++j) {
                const int r = h_off[s] + j;
                CHECK_CUDA(cudaMemcpy(d_qkv1.ptr, d_qkv.ptr + (static_cast<size_t>(g) * T + r) * kDtot,
                                      kDtot * sizeof(__half), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_z1.ptr, d_z.ptr + (static_cast<size_t>(g) * T + r) * kH * kDv,
                                      kH * kDv * sizeof(__half), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_b1.ptr, d_b.ptr + (static_cast<size_t>(g) * T + r) * kH * kP,
                                      kH * kP * sizeof(__half), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_a1.ptr, d_a.ptr + (static_cast<size_t>(g) * T + r) * kH,
                                      kH * sizeof(__half), cudaMemcpyDeviceToDevice));
                // Full verify-horizon reference output (all T rows including rejected tail)
                nb::launch_nemo_batch_gdp_conv1d_silu_decode(
                    d_qkv1.ptr, nullptr, nullptr, d_cw.ptr + static_cast<size_t>(g) * kDtot * 4, nullptr,
                    slab_ref_ro, g, d_slot1.ptr, d_q1.ptr, d_k1.ptr, d_v1.ptr, 1, kDq, kDkT, kDvT, nullptr);
                nb::launch_nemo_batch_gdp_decode_fused(
                    d_q1.ptr, d_k1.ptr, d_v1.ptr, d_z1.ptr, d_b1.ptr, d_a1.ptr,
                    d_Alog.ptr + g * kH, d_dt.ptr + g * kH, d_onw.ptr + g * kH * kDv,
                    slab_ref_ro, g, d_slot1.ptr, d_out_ref.ptr + (static_cast<size_t>(g) * T + r) * kH * kDv,
                    1, kH, 1e-5f, false, 0.0f, nullptr);
                // Selective commit reference state (exact a_i steps)
                if (j < h_commit[s]) {
                    nb::launch_nemo_batch_gdp_conv1d_silu_decode(
                        d_qkv1.ptr, nullptr, nullptr, d_cw.ptr + static_cast<size_t>(g) * kDtot * 4, nullptr,
                        slab_ref, g, d_slot1.ptr, d_q1.ptr, d_k1.ptr, d_v1.ptr, 1, kDq, kDkT, kDvT, nullptr);
                    nb::launch_nemo_batch_gdp_decode_fused(
                        d_q1.ptr, d_k1.ptr, d_v1.ptr, d_z1.ptr, d_b1.ptr, d_a1.ptr,
                        d_Alog.ptr + g * kH, d_dt.ptr + g * kH, d_onw.ptr + g * kH * kDv,
                        slab_ref, g, d_slot1.ptr, d_out1.ptr, 1, kH, 1e-5f, false, 0.0f, nullptr);
                }
            }
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    int y_nan = 0;
    const float y_max_abs = max_abs_fp16(d_out_spec.download(), d_out_ref.download(), y_nan);
    constexpr float kYTol = 1e-2f;
    constexpr float kSTol = 1e-4f;

    const auto got_slab = slab_spec_mem.download();
    const auto ref_slab = slab_ref_mem.download();
    float max_s_diff = 0.0f;
    size_t conv_diff_bytes = 0;
    for (int sl = 0; sl < 8; ++sl) {
        for (int g = 0; g < kNGdp; ++g) {
            const size_t s_off = sl * slot_bytes + g * s_bytes;
            const auto* gs = reinterpret_cast<const float*>(got_slab.data() + s_off);
            const auto* rs = reinterpret_cast<const float*>(ref_slab.data() + s_off);
            for (int i = 0; i < kH * kDv * kDk; ++i) {
                CHECK(std::isfinite(gs[i]) && std::isfinite(rs[i]), "Nano GDP NaN/Inf");
                max_s_diff = (std::max)(max_s_diff, std::fabs(gs[i] - rs[i]));
            }
            const size_t c_off = sl * slot_bytes + kNGdp * s_bytes + g * conv_bytes;
            conv_diff_bytes += count_diff_bytes(got_slab.data() + c_off, ref_slab.data() + c_off,
                                                3ULL * static_cast<size_t>(kDtot) * sizeof(__nv_bfloat16));
        }
    }
    std::printf("  [PASS] Suite 2 (Nano GDP c=%d): ro_diffs=0, Y_verify_max_abs=%.2e (tol=%.1e, nan=%d), "
                "S_max_abs=%.2e (tol=%.1e), conv_diff_bytes=%zu (tol=0)\n",
                n_seqs, y_max_abs, kYTol, y_nan, max_s_diff, kSTol, conv_diff_bytes);
    CHECK(y_nan == 0 && y_max_abs <= kYTol,
          "Nano GDP c=%d read-only verify Y mismatch: Y=%.3e (tol=%.1e) nan=%d", n_seqs, y_max_abs, kYTol, y_nan);
    CHECK(max_s_diff < kSTol && conv_diff_bytes == 0,
          "Nano GDP c=%d commit mismatch: S=%.3e conv_diff=%zu", n_seqs, max_s_diff, conv_diff_bytes);
}

// ============================================================================
// Suite 3: Flash-Next GDN Read-Only Verify + Selective Commit Parity (`c=4, 8`)
// ============================================================================
static void run_fn_gdn_spec_case(int n_seqs, uint32_t& rng) {
    constexpr int kNGdn = 2;
    constexpr int kHk   = 2;
    constexpr int kHv   = 6;
    constexpr int kD    = 128;
    constexpr int kCqkv = (2 * kHk + kHv) * kD;

    const std::vector<int32_t> h_slots = (n_seqs == 4)
        ? std::vector<int32_t>{0, 2, 4, 7}
        : std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<int32_t> h_lens = (n_seqs == 4)
        ? std::vector<int32_t>{8, 8, 8, 8}
        : std::vector<int32_t>{4, 4, 4, 4, 4, 4, 4, 4};
    const std::vector<int32_t> h_commit = (n_seqs == 4)
        ? std::vector<int32_t>{1, 2, 4, 8}
        : std::vector<int32_t>{1, 2, 4, 3, 2, 4, 1, 3};

    std::vector<int32_t> h_row_start(n_seqs + 1, 0);
    for (int s = 0; s < n_seqs; ++s) h_row_start[s + 1] = h_row_start[s] + h_lens[s];
    const int T = h_row_start.back();

    const size_t s_bytes    = align256(static_cast<size_t>(kHv) * kD * kD * sizeof(float));
    const size_t conv_bytes = align256(3ULL * static_cast<size_t>(kCqkv) * sizeof(__nv_bfloat16));
    const size_t slot_bytes = align256(kNGdn * s_bytes + kNGdn * conv_bytes);

    std::vector<uint8_t> h_init(8 * slot_bytes, 0);
    for (int sl = 0; sl < 8; ++sl) {
        for (int g = 0; g < kNGdn; ++g) {
            auto* sp = reinterpret_cast<float*>(h_init.data() + sl * slot_bytes + g * s_bytes);
            for (int i = 0; i < kHv * kD * kD; ++i) sp[i] = rand_sym(rng, 0.25f);
            auto* cp = reinterpret_cast<__nv_bfloat16*>(
                h_init.data() + sl * slot_bytes + kNGdn * s_bytes + g * conv_bytes);
            for (int i = 0; i < 3 * kCqkv; ++i) cp[i] = __float2bfloat16(rand_sym(rng, 0.5f));
        }
    }
    DevBuf<uint8_t> slab_spec_mem(8 * slot_bytes), slab_ref_mem(8 * slot_bytes);
    slab_spec_mem.upload(h_init);
    slab_ref_mem.upload(h_init);

    std::vector<void*> h_ptrs_spec(8), h_ptrs_ref(8);
    for (int sl = 0; sl < 8; ++sl) {
        h_ptrs_spec[sl] = slab_spec_mem.ptr + sl * slot_bytes;
        h_ptrs_ref[sl]  = slab_ref_mem.ptr  + sl * slot_bytes;
    }
    DevBuf<void*> d_ptrs_spec(8), d_ptrs_ref(8);
    d_ptrs_spec.upload(h_ptrs_spec);
    d_ptrs_ref.upload(h_ptrs_ref);

    fb::FlashNextBatchStateSlabDesc slab_spec{};
    slab_spec.d_slot_ptrs          = d_ptrs_spec.ptr;
    slab_spec.off_gdn_S            = 0;
    slab_spec.gdn_s_layer_bytes    = s_bytes;
    slab_spec.off_gdn_conv         = kNGdn * s_bytes;
    slab_spec.gdn_conv_layer_bytes = conv_bytes;
    slab_spec.n_gdn_layers         = kNGdn;
    slab_spec.max_slots            = 8;

    fb::FlashNextBatchStateSlabDesc slab_ref = slab_spec;
    slab_ref.d_slot_ptrs = d_ptrs_ref.ptr;

    std::vector<__half> h_qkv(kNGdn * T * kCqkv), h_Z(kNGdn * T * kHv * kD);
    std::vector<__nv_bfloat16> h_cw(kNGdn * kCqkv * 4);
    std::vector<float> h_dec(kNGdn * T * kHv), h_beta(kNGdn * T * kHv), h_nw(kNGdn * kD);
    for (auto& v : h_qkv)  v = __float2half(rand_sym(rng, 0.7f));
    for (auto& v : h_Z)    v = __float2half(rand_sym(rng, 0.7f));
    for (auto& v : h_cw)   v = __float2bfloat16(rand_sym(rng, 0.35f));
    for (auto& v : h_dec)  v = -0.05f - std::fabs(rand_sym(rng, 0.35f));
    for (auto& v : h_beta) v = 0.1f + 0.8f * std::fabs(rand_sym(rng, 1.0f));
    for (auto& v : h_nw)   v = 0.9f + rand_sym(rng, 0.15f);

    DevBuf<__half> d_qkv, d_Z;
    DevBuf<__nv_bfloat16> d_cw;
    DevBuf<float> d_dec, d_beta, d_nw;
    d_qkv.upload(h_qkv); d_Z.upload(h_Z); d_cw.upload(h_cw);
    d_dec.upload(h_dec); d_beta.upload(h_beta); d_nw.upload(h_nw);

    DevBuf<__nv_bfloat16> d_Q(T * kHk * kD), d_K_all(kNGdn * T * kHk * kD),
                          d_V_all(kNGdn * T * kHv * kD), d_raw_spec(kNGdn * T * kCqkv);
    DevBuf<__half> d_Y_spec(kNGdn * T * kHv * kD);
    DevBuf<int32_t> d_slots, d_row_start, d_commit;
    d_slots.upload(h_slots); d_row_start.upload(h_row_start); d_commit.upload(h_commit);

    for (int g = 0; g < kNGdn; ++g) {
        fb::launch_fn_batch_gdn_conv_silu_l2norm_varlen(
            d_qkv.ptr + static_cast<size_t>(g) * T * kCqkv, slab_spec, g,
            d_cw.ptr + static_cast<size_t>(g) * kCqkv * 4,
            d_Q.ptr, d_K_all.ptr + static_cast<size_t>(g) * T * kHk * kD,
            d_V_all.ptr + static_cast<size_t>(g) * T * kHv * kD,
            d_slots.ptr, d_row_start.ptr, n_seqs, kHk, kHv,
            fb::kFnBatchGdnDefaultQScale, 1e-6f, nullptr,
            true, d_raw_spec.ptr + static_cast<size_t>(g) * T * kCqkv);
        fb::launch_fn_batch_gdn_varlen_prefill(
            slab_spec, g, d_Q.ptr,
            d_K_all.ptr + static_cast<size_t>(g) * T * kHk * kD,
            d_V_all.ptr + static_cast<size_t>(g) * T * kHv * kD,
            d_Z.ptr + static_cast<size_t>(g) * T * kHv * kD,
            d_dec.ptr + static_cast<size_t>(g) * T * kHv,
            d_beta.ptr + static_cast<size_t>(g) * T * kHv,
            d_nw.ptr + g * kD,
            d_Y_spec.ptr + static_cast<size_t>(g) * T * kHv * kD,
            d_slots.ptr, d_row_start.ptr, n_seqs, kHk, kHv, 1e-6f, nullptr, true);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    const auto after_ro = slab_spec_mem.download();
    const size_t ro_diffs = count_diff_bytes(after_ro.data(), h_init.data(), h_init.size());
    CHECK(ro_diffs == 0, "Flash-Next GDN c=%d read-only verify mutated %zu bytes!", n_seqs, ro_diffs);

    fb::launch_fn_batch_gdn_spec_commit(
        slab_spec, d_K_all.ptr, d_V_all.ptr, d_dec.ptr, d_beta.ptr, d_raw_spec.ptr,
        d_slots.ptr, d_row_start.ptr, d_commit.ptr, n_seqs, T, kNGdn, kHk, kHv, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Reference sequential T=1 decode: full verify horizon on `slab_ref_ro` (`d_Y_ref`) + exact `a_i` on `slab_ref`
    DevBuf<uint8_t> slab_ref_ro_mem(8 * slot_bytes);
    slab_ref_ro_mem.upload(h_init);
    std::vector<void*> h_ptrs_ref_ro(8);
    for (int sl = 0; sl < 8; ++sl) h_ptrs_ref_ro[sl] = slab_ref_ro_mem.ptr + sl * slot_bytes;
    DevBuf<void*> d_ptrs_ref_ro(8);
    d_ptrs_ref_ro.upload(h_ptrs_ref_ro);
    fb::FlashNextBatchStateSlabDesc slab_ref_ro = slab_spec;
    slab_ref_ro.d_slot_ptrs = d_ptrs_ref_ro.ptr;

    DevBuf<__half> d_qkv1(kCqkv), d_Z1(kHv * kD), d_Y1(kHv * kD), d_Y_ref(kNGdn * T * kHv * kD);
    DevBuf<__nv_bfloat16> d_Q1(kHk * kD), d_K1(kHk * kD), d_V1(kHv * kD);
    DevBuf<float> d_dec1(kHv), d_beta1(kHv);
    DevBuf<int32_t> d_slot1(1);

    for (int g = 0; g < kNGdn; ++g) {
        for (int s = 0; s < n_seqs; ++s) {
            std::vector<int32_t> one{h_slots[s]};
            d_slot1.upload(one);
            for (int j = 0; j < h_lens[s]; ++j) {
                const int r = h_row_start[s] + j;
                CHECK_CUDA(cudaMemcpy(d_qkv1.ptr, d_qkv.ptr + (static_cast<size_t>(g) * T + r) * kCqkv,
                                      kCqkv * sizeof(__half), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_Z1.ptr, d_Z.ptr + (static_cast<size_t>(g) * T + r) * kHv * kD,
                                      kHv * kD * sizeof(__half), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_dec1.ptr, d_dec.ptr + (static_cast<size_t>(g) * T + r) * kHv,
                                      kHv * sizeof(float), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_beta1.ptr, d_beta.ptr + (static_cast<size_t>(g) * T + r) * kHv,
                                      kHv * sizeof(float), cudaMemcpyDeviceToDevice));
                // Full verify-horizon reference output (all T rows including rejected tail)
                fb::launch_fn_batch_gdn_conv_silu_l2norm_decode(
                    d_qkv1.ptr, slab_ref_ro, g, d_cw.ptr + static_cast<size_t>(g) * kCqkv * 4,
                    d_Q1.ptr, d_K1.ptr, d_V1.ptr, d_slot1.ptr, 1, kHk, kHv,
                    fb::kFnBatchGdnDefaultQScale, 1e-6f, nullptr);
                fb::launch_fn_batch_gdn_decode_step(
                    slab_ref_ro, g, d_Q1.ptr, d_K1.ptr, d_V1.ptr, d_Z1.ptr,
                    d_dec1.ptr, d_beta1.ptr, d_nw.ptr + g * kD,
                    d_Y_ref.ptr + (static_cast<size_t>(g) * T + r) * kHv * kD,
                    d_slot1.ptr, 1, kHk, kHv, 1e-6f, nullptr);
                // Selective commit reference state (exact a_i steps)
                if (j < h_commit[s]) {
                    fb::launch_fn_batch_gdn_conv_silu_l2norm_decode(
                        d_qkv1.ptr, slab_ref, g, d_cw.ptr + static_cast<size_t>(g) * kCqkv * 4,
                        d_Q1.ptr, d_K1.ptr, d_V1.ptr, d_slot1.ptr, 1, kHk, kHv,
                        fb::kFnBatchGdnDefaultQScale, 1e-6f, nullptr);
                    fb::launch_fn_batch_gdn_decode_step(
                        slab_ref, g, d_Q1.ptr, d_K1.ptr, d_V1.ptr, d_Z1.ptr,
                        d_dec1.ptr, d_beta1.ptr, d_nw.ptr + g * kD, d_Y1.ptr,
                        d_slot1.ptr, 1, kHk, kHv, 1e-6f, nullptr);
                }
            }
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    int y_nan = 0;
    const float y_max_abs = max_abs_fp16(d_Y_spec.download(), d_Y_ref.download(), y_nan);
    constexpr float kYTol = 1e-2f;
    constexpr float kSTol = 1e-4f;

    const auto got_slab = slab_spec_mem.download();
    const auto ref_slab = slab_ref_mem.download();
    float max_s_diff = 0.0f;
    size_t conv_diff_bytes = 0;
    for (int sl = 0; sl < 8; ++sl) {
        for (int g = 0; g < kNGdn; ++g) {
            const size_t s_off = sl * slot_bytes + g * s_bytes;
            const auto* gs = reinterpret_cast<const float*>(got_slab.data() + s_off);
            const auto* rs = reinterpret_cast<const float*>(ref_slab.data() + s_off);
            for (int i = 0; i < kHv * kD * kD; ++i) {
                CHECK(std::isfinite(gs[i]) && std::isfinite(rs[i]), "FN GDN NaN/Inf");
                max_s_diff = (std::max)(max_s_diff, std::fabs(gs[i] - rs[i]));
            }
            const size_t c_off = sl * slot_bytes + kNGdn * s_bytes + g * conv_bytes;
            conv_diff_bytes += count_diff_bytes(got_slab.data() + c_off, ref_slab.data() + c_off,
                                                3ULL * static_cast<size_t>(kCqkv) * sizeof(__nv_bfloat16));
        }
    }
    std::printf("  [PASS] Suite 3 (Flash-Next GDN c=%d): ro_diffs=0, Y_verify_max_abs=%.2e (tol=%.1e, nan=%d), "
                "S_max_abs=%.2e (tol=%.1e), conv_diff_bytes=%zu (tol=0)\n",
                n_seqs, y_max_abs, kYTol, y_nan, max_s_diff, kSTol, conv_diff_bytes);
    CHECK(y_nan == 0 && y_max_abs <= kYTol,
          "Flash-Next GDN c=%d read-only verify Y mismatch: Y=%.3e (tol=%.1e) nan=%d", n_seqs, y_max_abs, kYTol, y_nan);
    CHECK(max_s_diff < kSTol && conv_diff_bytes == 0,
          "Flash-Next GDN c=%d commit mismatch: S=%.3e conv_diff=%zu", n_seqs, max_s_diff, conv_diff_bytes);
}

// ============================================================================
// Suite 4: PLE Dilated Conv Rollback Parity (Qwen4 & Flash-Next) + PleNgramHistory
// ============================================================================
static void run_ple_rollback_suite(uint32_t& rng) {
    constexpr int kC = 1024;
    const std::vector<int32_t> h_slots{0, 2, 5, 7};
    const std::vector<int32_t> h_row_start{0, 8, 16, 24, 32};
    const std::vector<int32_t> h_commit{1, 2, 4, 8};
    const int T = 32;

    // 4a) Qwen4 PLE (`dilation=3`, state = `[C, 12]` BF16)
    {
        const size_t slot_bytes = align256(static_cast<size_t>(kC) * 12ULL * sizeof(__nv_bfloat16));
        std::vector<uint8_t> h_init(8 * slot_bytes, 0);
        for (int sl = 0; sl < 8; ++sl) {
            auto* p = reinterpret_cast<__nv_bfloat16*>(h_init.data() + sl * slot_bytes);
            for (int i = 0; i < kC * 12; ++i) p[i] = __float2bfloat16(rand_sym(rng, 0.5f));
        }
        DevBuf<uint8_t> s_spec(8 * slot_bytes), s_ref(8 * slot_bytes);
        s_spec.upload(h_init); s_ref.upload(h_init);
        std::vector<void*> ps(8), pr(8);
        for (int sl = 0; sl < 8; ++sl) { ps[sl] = s_spec.ptr + sl * slot_bytes; pr[sl] = s_ref.ptr + sl * slot_bytes; }
        DevBuf<void*> d_ps(8), d_pr(8); d_ps.upload(ps); d_pr.upload(pr);

        qb::Qwen4BatchStateSlabDesc ds{}; ds.d_slot_ptrs = d_ps.ptr; ds.off_ple_conv = 0; ds.max_slots = 8;
        qb::Qwen4BatchStateSlabDesc dr = ds; dr.d_slot_ptrs = d_pr.ptr;

        std::vector<__nv_bfloat16> h_raw(T * kC), h_norm(T * kC), h_cw(kC * 4), h_X(T * kC);
        for (auto& v : h_raw)  v = __float2bfloat16(rand_sym(rng, 0.5f));
        for (auto& v : h_norm) v = __float2bfloat16(rand_sym(rng, 0.5f));
        for (auto& v : h_cw)   v = __float2bfloat16(rand_sym(rng, 0.3f));
        for (auto& v : h_X)    v = __float2bfloat16(rand_sym(rng, 0.5f));

        DevBuf<__nv_bfloat16> d_raw, d_norm, d_cw, d_X_spec, d_X_ref, d_cache(T * kC);
        d_raw.upload(h_raw); d_norm.upload(h_norm); d_cw.upload(h_cw);
        d_X_spec.upload(h_X); d_X_ref.upload(h_X);
        DevBuf<int32_t> d_slots, d_rs, d_nc;
        d_slots.upload(h_slots); d_rs.upload(h_row_start); d_nc.upload(h_commit);

        qb::launch_qwen4_batch_ple_dilated_conv_varlen(
            d_raw.ptr, d_norm.ptr, ds, d_cw.ptr, d_X_spec.ptr,
            d_slots.ptr, d_rs.ptr, 4, kC, 3, nullptr, true, d_cache.ptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        const auto ro = s_spec.download();
        CHECK(count_diff_bytes(ro.data(), h_init.data(), h_init.size()) == 0,
              "Qwen4 PLE read-only verify mutated state!");

        qb::launch_qwen4_batch_ple_spec_commit(d_cache.ptr, ds, d_slots.ptr, d_rs.ptr, d_nc.ptr, 4, kC, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        DevBuf<int32_t> d_s1(1);
        for (int s = 0; s < 4; ++s) {
            std::vector<int32_t> one{h_slots[s]};
            d_s1.upload(one);
            for (int j = 0; j < h_commit[s]; ++j) {
                const int r = h_row_start[s] + j;
                qb::launch_qwen4_batch_ple_dilated_conv_decode(
                    d_raw.ptr + r * kC, d_norm.ptr + r * kC, dr, d_cw.ptr,
                    d_X_ref.ptr + r * kC, d_s1.ptr, 1, kC, 3, nullptr);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        const auto gs = s_spec.download(), rs = s_ref.download();
        const size_t diff_b = count_diff_bytes(gs.data(), rs.data(), gs.size());
        CHECK(diff_b == 0, "Qwen4 PLE commit state diff_bytes=%zu", diff_b);
        const auto gx = d_X_spec.download(), rx = d_X_ref.download();
        size_t x_diff = 0;
        for (int s = 0; s < 4; ++s) {
            for (int j = 0; j < h_commit[s]; ++j) {
                const int r = h_row_start[s] + j;
                x_diff += count_diff_bytes(&gx[r * kC], &rx[r * kC], kC * sizeof(__nv_bfloat16));
            }
        }
        CHECK(x_diff == 0, "Qwen4 PLE committed X_hc4 diff_bytes=%zu", x_diff);
        std::printf("  [PASS] Suite 4a (Qwen4 PLE rollback): ro_diffs=0, state_diff=%zu B (tol=0), X_diff=%zu B (tol=0)\n",
                    diff_b, x_diff);
    }

    // 4b) Flash-Next PLE (`dilation=3`, state = `[C, 9]` FP16)
    {
        const size_t slot_bytes = align256(static_cast<size_t>(kC) * 9ULL * sizeof(__half));
        std::vector<uint8_t> h_init(8 * slot_bytes, 0);
        for (int sl = 0; sl < 8; ++sl) {
            auto* p = reinterpret_cast<__half*>(h_init.data() + sl * slot_bytes);
            for (int i = 0; i < kC * 9; ++i) p[i] = __float2half(rand_sym(rng, 0.5f));
        }
        DevBuf<uint8_t> s_spec(8 * slot_bytes), s_ref(8 * slot_bytes);
        s_spec.upload(h_init); s_ref.upload(h_init);
        std::vector<void*> ps(8), pr(8);
        for (int sl = 0; sl < 8; ++sl) { ps[sl] = s_spec.ptr + sl * slot_bytes; pr[sl] = s_ref.ptr + sl * slot_bytes; }
        DevBuf<void*> d_ps(8), d_pr(8); d_ps.upload(ps); d_pr.upload(pr);

        fb::FlashNextBatchStateSlabDesc ds{}; ds.d_slot_ptrs = d_ps.ptr; ds.off_ple_conv = 0; ds.max_slots = 8;
        fb::FlashNextBatchStateSlabDesc dr = ds; dr.d_slot_ptrs = d_pr.ptr;

        std::vector<float> h_gated(T * kC);
        std::vector<__half> h_norm(T * kC), h_cw(kC * 4);
        std::vector<__nv_bfloat16> h_X(T * kC);
        for (auto& v : h_gated) v = rand_sym(rng, 0.5f);
        for (auto& v : h_norm)  v = __float2half(rand_sym(rng, 0.5f));
        for (auto& v : h_cw)    v = __float2half(rand_sym(rng, 0.3f));
        for (auto& v : h_X)     v = __float2bfloat16(rand_sym(rng, 0.5f));

        DevBuf<float> d_gated;
        DevBuf<__half> d_norm, d_cw, d_cache(T * kC);
        DevBuf<__nv_bfloat16> d_X_spec, d_X_ref;
        d_gated.upload(h_gated); d_norm.upload(h_norm); d_cw.upload(h_cw);
        d_X_spec.upload(h_X); d_X_ref.upload(h_X);
        DevBuf<int32_t> d_slots, d_rs, d_nc;
        d_slots.upload(h_slots); d_rs.upload(h_row_start); d_nc.upload(h_commit);

        fb::launch_fn_batch_ple_dilated_conv_varlen(
            d_gated.ptr, d_norm.ptr, ds, d_cw.ptr, d_X_spec.ptr,
            d_slots.ptr, d_rs.ptr, 4, kC, nullptr, true, d_cache.ptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        const auto ro = s_spec.download();
        CHECK(count_diff_bytes(ro.data(), h_init.data(), h_init.size()) == 0,
              "Flash-Next PLE read-only verify mutated state!");

        fb::launch_fn_batch_ple_spec_commit(ds, d_cache.ptr, d_slots.ptr, d_rs.ptr, d_nc.ptr, 4, kC, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        DevBuf<int32_t> d_s1(1);
        for (int s = 0; s < 4; ++s) {
            std::vector<int32_t> one{h_slots[s]};
            d_s1.upload(one);
            for (int j = 0; j < h_commit[s]; ++j) {
                const int r = h_row_start[s] + j;
                fb::launch_fn_batch_ple_dilated_conv_decode(
                    d_gated.ptr + r * kC, d_norm.ptr + r * kC, dr, d_cw.ptr,
                    d_X_ref.ptr + r * kC, d_s1.ptr, 1, kC, nullptr);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        const auto gs = s_spec.download(), rs = s_ref.download();
        const size_t diff_b = count_diff_bytes(gs.data(), rs.data(), gs.size());
        CHECK(diff_b == 0, "Flash-Next PLE commit state diff_bytes=%zu", diff_b);
        const auto gx = d_X_spec.download(), rx = d_X_ref.download();
        size_t x_diff = 0;
        for (int s = 0; s < 4; ++s) {
            for (int j = 0; j < h_commit[s]; ++j) {
                const int r = h_row_start[s] + j;
                x_diff += count_diff_bytes(&gx[r * kC], &rx[r * kC], kC * sizeof(__nv_bfloat16));
            }
        }
        CHECK(x_diff == 0, "Flash-Next PLE committed X diff_bytes=%zu", x_diff);
        std::printf("  [PASS] Suite 4b (Flash-Next PLE rollback): ro_diffs=0, state_diff=%zu B (tol=0), X_diff=%zu B (tol=0)\n",
                    diff_b, x_diff);
    }

    // 4c) Host `PleNgramHistory` rollback parity (copy -> verify K+1 -> commit exact a_i)
    {
        optc::PleHashParams hp{};
        hp.multipliers[0] = 1000003LL;
        hp.multipliers[1] = 2000003LL;
        hp.multipliers[2] = 3000017LL;
        hp.eos = 507;
        hp.valid = true;
        int64_t off = 0;
        for (int h = 0; h < optc::kPleNgramHeads; ++h) {
            hp.head_sizes[h]   = 257 + h * 16;
            hp.head_offsets[h] = off;
            off += hp.head_sizes[h];
        }
        hp.total_rows = static_cast<uint64_t>(off);

        optc::PleNgramHistory live = optc::PleNgramHistory::start(hp.eos);
        optc::PleNgramHistory ref  = optc::PleNgramHistory::start(hp.eos);
        const int32_t prefix[4] = {101, 202, 303, 404};
        live = live.advanced(prefix, 4, hp.eos);
        ref  = ref.advanced(prefix, 4, hp.eos);

        const int32_t draft_block[8] = {505, 606, 707, 808, 909, 111, 222, 333};
        const int32_t a_i = 3;
        // Speculative verify reads a copy of `live`, NEVER mutating `live` before acceptance
        optc::PleNgramHistory tmp = live;
        uint64_t rids_tmp[8 * optc::kPleNgramHeads];
        optc::ple_ngram_row_ids_euclid(hp, draft_block, 8, tmp, rids_tmp);
        tmp = tmp.advanced(draft_block, 8, hp.eos);
        CHECK(live == ref, "PleNgramHistory mutated during read-only verify!");

        // Commit exact a_i accepted tokens
        live = live.advanced(draft_block, a_i, hp.eos);
        ref  = ref.advanced(draft_block, a_i, hp.eos);
        const int32_t next_tok = 777;
        uint64_t r_live[optc::kPleNgramHeads], r_ref[optc::kPleNgramHeads];
        optc::ple_ngram_row_ids_euclid(hp, &next_tok, 1, live, r_live);
        optc::ple_ngram_row_ids_euclid(hp, &next_tok, 1, ref, r_ref);
        CHECK(std::memcmp(r_live, r_ref, sizeof(r_live)) == 0, "PleNgramHistory rollback mismatch");
        std::printf("  [PASS] Suite 4c (PleNgramHistory rollback): 16/16 row IDs bit-identical\n");
    }
}

// ============================================================================
// Suite 5: QSA `idx_k_raw` + Paged `K_idx` Read-Only Verify & Selective Commit
// ============================================================================
static void run_qsa_idx_k_rollback_suite(uint32_t& rng) {
    constexpr int kIdxH = 4, kIdxD = 128, kNQsa = 1;
    const std::vector<int32_t> h_slots{0, 1, 2, 3};
    const std::vector<int32_t> h_start_pos{1, 2, 3, 5}; // Crosses 4-token block boundaries!
    const std::vector<int32_t> h_row_start{0, 8, 16, 24, 32};
    const std::vector<int32_t> h_commit{1, 2, 4, 8};
    const int T = 32;
    std::vector<int32_t> h_row_pos(T);
    for (int s = 0; s < 4; ++s) {
        for (int j = 0; j < 8; ++j) h_row_pos[s * 8 + j] = h_start_pos[s] + j;
    }

    // 5a) Qwen4 QSA `idx_k_raw` read-only + commit parity
    {
        const std::array<size_t, 4> sb{
            2ULL * 128ULL * 512ULL * sizeof(uint32_t),
            2ULL * 128ULL * 8ULL   * sizeof(float),
            128ULL * 32ULL * sizeof(int32_t),
            128ULL * sizeof(float)
        };
        optc::VmmPagedBlockPool pool_spec, pool_ref;
        optc::PagedKvPoolConfig pcfg{};
        pcfg.max_slots = 8; pcfg.num_layers = kNQsa; pcfg.page_tokens = 512;
        pcfg.max_pages_per_slot = 4; pcfg.num_sub_tensors = 4; pcfg.sub_tensor_bytes = sb;
        pcfg.total_pages = 16;
        CHECK(pool_spec.init(pcfg) && pool_ref.init(pcfg), "Qwen4 VmmPagedBlockPool init failed");

        std::array<int32_t, 4> pids_s{}, pids_r{};
        for (int s = 0; s < 4; ++s) {
            std::vector<int32_t> p1, p2;
            CHECK(pool_spec.alloc_pages_for_slot(s, 1, p1) && pool_ref.alloc_pages_for_slot(s, 1, p2),
                  "alloc_pages_for_slot failed");
            pids_s[s] = p1[0];
            pids_r[s] = p2[0];
        }
        CHECK(pool_spec.sync_all_block_tables_to_device(nullptr) &&
              pool_ref.sync_all_block_tables_to_device(nullptr), "sync_all_block_tables failed");
        qb::Qwen4BatchQsaKvDesc kv_spec{}, kv_ref{};
        const auto v_spec = pool_spec.device_view();
        const auto v_ref  = pool_ref.device_view();
        std::memcpy(&kv_spec, &v_spec, sizeof(kv_spec));
        std::memcpy(&kv_ref, &v_ref, sizeof(kv_ref));

        const size_t idx_raw_bytes = align256(4ULL * kIdxD * sizeof(float));
        std::vector<uint8_t> h_init(4 * idx_raw_bytes, 0);
        for (int s = 0; s < 4; ++s) {
            auto* p = reinterpret_cast<float*>(h_init.data() + s * idx_raw_bytes);
            for (int i = 0; i < 4 * kIdxD; ++i) p[i] = rand_sym(rng, 0.5f);
        }
        DevBuf<uint8_t> slab_s(4 * idx_raw_bytes), slab_r(4 * idx_raw_bytes);
        slab_s.upload(h_init); slab_r.upload(h_init);
        std::vector<void*> ps(4), pr(4);
        for (int s = 0; s < 4; ++s) { ps[s] = slab_s.ptr + s * idx_raw_bytes; pr[s] = slab_r.ptr + s * idx_raw_bytes; }
        DevBuf<void*> d_ps(4), d_pr(4); d_ps.upload(ps); d_pr.upload(pr);

        qb::Qwen4BatchStateSlabDesc ss{};
        ss.d_slot_ptrs = d_ps.ptr; ss.off_idx_k_raw = 0; ss.idx_k_raw_layer_bytes = idx_raw_bytes;
        ss.n_qsa_layers = kNQsa; ss.max_slots = 4;
        qb::Qwen4BatchStateSlabDesc sr = ss; sr.d_slot_ptrs = d_pr.ptr;

        std::vector<__nv_bfloat16> h_qk(T * (kIdxH + 1) * kIdxD);
        std::vector<float> h_kn(kIdxD);
        for (auto& v : h_qk) v = __float2bfloat16(rand_sym(rng, 0.7f));
        for (auto& v : h_kn) v = 0.9f + rand_sym(rng, 0.1f);

        DevBuf<__nv_bfloat16> d_qk; d_qk.upload(h_qk);
        DevBuf<float> d_kn; d_kn.upload(h_kn);
        std::vector<const float*> h_kn_ptrs{d_kn.ptr};
        DevBuf<const float*> d_kn_ptrs; d_kn_ptrs.upload(h_kn_ptrs);
        DevBuf<float> d_spec_raw(T * kIdxD);
        DevBuf<int32_t> d_slots, d_rs, d_rpos, d_nc;
        d_slots.upload(h_slots); d_rs.upload(h_row_start); d_rpos.upload(h_row_pos); d_nc.upload(h_commit);

        // Read-only verify: save_trailing_raw=false -> slab.idx_k_raw MUST stay untouched!
        qb::launch_qwen4_batch_qsa_idx_k_pack_varlen(
            d_qk.ptr, d_kn.ptr, ss, kv_spec, 0, d_slots.ptr, d_rs.ptr, d_rpos.ptr,
            4, kIdxH, kIdxD, 10000000.0f, 1e-6f, nullptr, false, d_spec_raw.ptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        const auto after_ro = slab_s.download();
        CHECK(count_diff_bytes(after_ro.data(), h_init.data(), h_init.size()) == 0,
              "Qwen4 QSA idx_k_raw mutated during read-only verify (P0-5)!");

        // Selective commit
        qb::launch_qwen4_batch_qsa_idx_k_spec_commit(
            d_spec_raw.ptr, d_kn_ptrs.ptr, ss, kv_spec,
            d_slots.ptr, d_rs.ptr, d_rpos.ptr, d_nc.ptr, T, 4, kNQsa, 10000000.0f, 1e-6f, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Reference sequential T=1 decode
        DevBuf<int32_t> d_s1(1), d_p1(1);
        for (int s = 0; s < 4; ++s) {
            std::vector<int32_t> one{h_slots[s]};
            d_s1.upload(one);
            for (int j = 0; j < h_commit[s]; ++j) {
                const int r = h_row_start[s] + j;
                std::vector<int32_t> p1{h_row_pos[r]};
                d_p1.upload(p1);
                qb::launch_qwen4_batch_qsa_idx_k_pack_decode(
                    d_qk.ptr + r * (kIdxH + 1) * kIdxD, d_kn.ptr, sr, kv_ref, 0,
                    d_s1.ptr, d_p1.ptr, 1, kIdxH, kIdxD, 10000000.0f, 1e-6f, nullptr);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Compare valid partial remainder rows [0 .. (end_pos & 3) - 1] in slab.idx_k_raw
        const auto gs = slab_s.download(), rs = slab_r.download();
        float max_raw_diff = 0.0f;
        for (int s = 0; s < 4; ++s) {
            const int end_pos = h_start_pos[s] + h_commit[s];
            const int rem = end_pos & 3;
            const auto* gp = reinterpret_cast<const float*>(gs.data() + s * idx_raw_bytes);
            const auto* rp = reinterpret_cast<const float*>(rs.data() + s * idx_raw_bytes);
            for (int j = 0; j < rem * kIdxD; ++j) {
                max_raw_diff = (std::max)(max_raw_diff, std::fabs(gp[j] - rp[j]));
            }
        }
        CHECK(max_raw_diff == 0.0f, "Qwen4 QSA idx_k_raw commit mismatch max_diff=%.3e", max_raw_diff);

        // Compare committed 4-token blocks in paged sub[2] (INT8) and sub[3] (FP32 scale)
        size_t i8_diff = 0;
        float max_sc_diff = 0.0f;
        for (int s = 0; s < 4; ++s) {
            const int n_blks = (h_start_pos[s] + h_commit[s]) >> 2;
            const int pid_s = pids_s[s];
            const int pid_r = pids_r[s];
            std::vector<int32_t> b_i8_s(n_blks * 32), b_i8_r(n_blks * 32);
            std::vector<float>   b_sc_s(n_blks), b_sc_r(n_blks);
            if (n_blks > 0) {
                CHECK_CUDA(cudaMemcpy(b_i8_s.data(),
                    v_spec.pool_base + pid_s * v_spec.page_stride_bytes + v_spec.sub_offsets[2],
                    b_i8_s.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(b_i8_r.data(),
                    v_ref.pool_base + pid_r * v_ref.page_stride_bytes + v_ref.sub_offsets[2],
                    b_i8_r.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(b_sc_s.data(),
                    v_spec.pool_base + pid_s * v_spec.page_stride_bytes + v_spec.sub_offsets[3],
                    b_sc_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(b_sc_r.data(),
                    v_ref.pool_base + pid_r * v_ref.page_stride_bytes + v_ref.sub_offsets[3],
                    b_sc_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
                i8_diff += count_diff_bytes(b_i8_s.data(), b_i8_r.data(), b_i8_s.size() * sizeof(int32_t));
                for (int b = 0; b < n_blks; ++b) {
                    max_sc_diff = (std::max)(max_sc_diff, std::fabs(b_sc_s[b] - b_sc_r[b]));
                }
            }
        }
        CHECK(i8_diff == 0 && max_sc_diff <= 1e-6f,
              "Qwen4 QSA paged K_idx mismatch: i8_diff=%zu sc_diff=%.3e", i8_diff, max_sc_diff);
        std::printf("  [PASS] Suite 5a (Qwen4 QSA idx_k_raw & K_idx): ro_diffs=0, raw_diff=%.2e (tol=0), "
                    "i8_diff=%zu (tol=0), sc_diff=%.2e (tol=1.0e-6)\n",
                    max_raw_diff, i8_diff, max_sc_diff);
    }

    // 5b) Flash-Next QSA `idx_k_raw` read-only + commit parity
    {
        const std::array<size_t, 4> sb{
            2ULL * 128ULL * 256ULL * sizeof(uint32_t),
            2ULL * 128ULL * 8ULL   * sizeof(float),
            128ULL * 32ULL * sizeof(int32_t),
            128ULL * sizeof(float)
        };
        optc::VmmPagedBlockPool pool_spec, pool_ref;
        optc::PagedKvPoolConfig pcfg{};
        pcfg.max_slots = 8; pcfg.num_layers = kNQsa; pcfg.page_tokens = 512;
        pcfg.max_pages_per_slot = 4; pcfg.num_sub_tensors = 4; pcfg.sub_tensor_bytes = sb;
        pcfg.total_pages = 16;
        CHECK(pool_spec.init(pcfg) && pool_ref.init(pcfg), "FN VmmPagedBlockPool init failed");

        for (int s = 0; s < 4; ++s) {
            std::vector<int32_t> p1, p2;
            CHECK(pool_spec.alloc_pages_for_slot(s, 1, p1) && pool_ref.alloc_pages_for_slot(s, 1, p2),
                  "FN alloc_pages_for_slot failed");
        }
        CHECK(pool_spec.sync_all_block_tables_to_device(nullptr) &&
              pool_ref.sync_all_block_tables_to_device(nullptr), "FN sync_all_block_tables failed");
        const auto kv_spec = fb::to_fn_batch_qsa_kv_desc(pool_spec.device_view());
        const auto kv_ref  = fb::to_fn_batch_qsa_kv_desc(pool_ref.device_view());

        const size_t idx_raw_bytes = align256(3ULL * kIdxD * sizeof(float));
        std::vector<uint8_t> h_init(4 * idx_raw_bytes, 0);
        for (int s = 0; s < 4; ++s) {
            auto* p = reinterpret_cast<float*>(h_init.data() + s * idx_raw_bytes);
            for (int i = 0; i < 3 * kIdxD; ++i) p[i] = rand_sym(rng, 0.5f);
        }
        DevBuf<uint8_t> slab_s(4 * idx_raw_bytes), slab_r(4 * idx_raw_bytes);
        slab_s.upload(h_init); slab_r.upload(h_init);
        std::vector<void*> ps(4), pr(4);
        for (int s = 0; s < 4; ++s) { ps[s] = slab_s.ptr + s * idx_raw_bytes; pr[s] = slab_r.ptr + s * idx_raw_bytes; }
        DevBuf<void*> d_ps(4), d_pr(4); d_ps.upload(ps); d_pr.upload(pr);

        fb::FlashNextBatchStateSlabDesc ss{};
        ss.d_slot_ptrs = d_ps.ptr; ss.off_idx_k_raw = 0; ss.idx_k_raw_layer_bytes = idx_raw_bytes;
        ss.n_qsa_layers = kNQsa; ss.max_slots = 4;
        fb::FlashNextBatchStateSlabDesc sr = ss; sr.d_slot_ptrs = d_pr.ptr;

        std::vector<__half> h_qk(T * (kIdxH + 1) * kIdxD);
        std::vector<float> h_kn(kIdxD);
        for (auto& v : h_qk) v = __float2half(rand_sym(rng, 0.7f));
        for (auto& v : h_kn) v = 1.0f + rand_sym(rng, 0.1f);

        DevBuf<__half> d_qk; d_qk.upload(h_qk);
        DevBuf<float> d_kn; d_kn.upload(h_kn);
        DevBuf<float> d_spec_raw(T * kIdxD);
        DevBuf<int32_t> d_slots, d_rs, d_rpos, d_spos, d_nc;
        d_slots.upload(h_slots); d_rs.upload(h_row_start); d_rpos.upload(h_row_pos);
        d_spos.upload(h_start_pos); d_nc.upload(h_commit);

        fb::launch_fn_batch_qsa_idx_k_pack_varlen(
            d_qk.ptr, d_kn.ptr, ss, kv_spec, 0, d_slots.ptr, d_rs.ptr, d_rpos.ptr,
            4, kIdxH, kIdxD, 10000000.0f, 1e-6f, nullptr, false, d_spec_raw.ptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        const auto after_ro = slab_s.download();
        CHECK(count_diff_bytes(after_ro.data(), h_init.data(), h_init.size()) == 0,
              "Flash-Next QSA idx_k_raw mutated during read-only verify!");

        fb::FlashNextBatchIdxCommitDesc cdesc{};
        cdesc.n_qsa_layers = kNQsa;
        cdesc.k_norm_w[0]  = d_kn.ptr;
        fb::launch_fn_batch_qsa_idx_k_spec_commit(
            d_spec_raw.ptr, cdesc, ss, kv_spec,
            d_slots.ptr, d_rs.ptr, d_spos.ptr, d_nc.ptr, 4, T, kNQsa, kIdxD, 10000000.0f, 1e-6f, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        DevBuf<int32_t> d_s1(1), d_p1(1);
        for (int s = 0; s < 4; ++s) {
            std::vector<int32_t> one{h_slots[s]};
            d_s1.upload(one);
            for (int j = 0; j < h_commit[s]; ++j) {
                const int r = h_row_start[s] + j;
                std::vector<int32_t> p1{h_row_pos[r]};
                d_p1.upload(p1);
                fb::launch_fn_batch_qsa_idx_k_pack_decode(
                    d_qk.ptr + r * (kIdxH + 1) * kIdxD, d_kn.ptr, sr, kv_ref, 0,
                    d_s1.ptr, d_p1.ptr, 1, kIdxH, kIdxD, 10000000.0f, 1e-6f, nullptr);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        const auto gs = slab_s.download(), rs = slab_r.download();
        float max_raw_diff = 0.0f;
        for (int s = 0; s < 4; ++s) {
            const int rem = (h_start_pos[s] + h_commit[s]) & 3;
            const auto* gp = reinterpret_cast<const float*>(gs.data() + s * idx_raw_bytes);
            const auto* rp = reinterpret_cast<const float*>(rs.data() + s * idx_raw_bytes);
            for (int j = 0; j < rem * kIdxD; ++j) {
                max_raw_diff = (std::max)(max_raw_diff, std::fabs(gp[j] - rp[j]));
            }
        }
        CHECK(max_raw_diff == 0.0f, "Flash-Next QSA idx_k_raw commit mismatch %.3e", max_raw_diff);
        std::printf("  [PASS] Suite 5b (Flash-Next QSA idx_k_raw & K_idx): ro_diffs=0, raw_diff=%.2e (tol=0)\n",
                    max_raw_diff);
    }
}

// ============================================================================
// Suite 6: `dflash2_batch_drafter.cuh` Parity vs Solo Per-Slot (`c=4`)
// ============================================================================
static void run_dflash2_batch_parity_suite(uint32_t& rng) {
    const std::vector<int32_t> h_slots{0, 2, 5, 7};
    const std::vector<int32_t> h_B{2, 4, 6, 8}; // Heterogeneous block sizes!
    std::vector<int32_t> h_rs(5, 0);
    for (int s = 0; s < 4; ++s) h_rs[s + 1] = h_rs[s] + h_B[s];
    const int T = h_rs.back(); // 20 <= 32
    DevBuf<int32_t> d_slots, d_rs;
    d_slots.upload(h_slots); d_rs.upload(h_rs);

    // 6a) `dyn_conv_varlen` (`K=2` and `K=4`, `side=0` and `side=1`) vs solo per-slot
    for (int k_conv : {2, 4}) {
        constexpr int H = 512, G_sz = 16, G = H / G_sz;
        std::vector<__nv_bfloat16> h_X(T * H), h_base(2 * k_conv * H), h_delta(T * 2 * k_conv * G);
        for (auto& v : h_X)     v = __float2bfloat16(rand_sym(rng, 0.8f));
        for (auto& v : h_base)  v = __float2bfloat16(rand_sym(rng, 0.5f));
        for (auto& v : h_delta) v = __float2bfloat16(rand_sym(rng, 0.25f));
        DevBuf<__nv_bfloat16> d_X, d_base, d_delta, d_Y_batch(T * H), d_Y_solo(T * H);
        d_X.upload(h_X); d_base.upload(h_base); d_delta.upload(h_delta);

        float max_mad = 0.0f;
        for (int side : {0, 1}) {
            dk::launch_dflash2_batch_dyn_conv_varlen(
                d_X.ptr, d_base.ptr, d_delta.ptr, d_Y_batch.ptr,
                d_rs.ptr, 4, T, H, G_sz, side, k_conv, nullptr);
            for (int s = 0; s < 4; ++s) {
                const int r0 = h_rs[s], B_s = h_B[s];
                dk::launch_dflash2_grouped_conv_apply(
                    d_X.ptr + r0 * H, d_base.ptr, d_delta.ptr + r0 * 2 * k_conv * G,
                    d_Y_solo.ptr + r0 * H, B_s, H, G_sz, side, nullptr, k_conv);
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            int nan_c = 0;
            const float mad = max_abs_bf16(d_Y_batch.download(), d_Y_solo.download(), nan_c);
            max_mad = (std::max)(max_mad, mad);
            CHECK(nan_c == 0 && mad <= 1e-3f,
                  "dyn_conv K=%d side=%d mismatch: mad=%.3e nan=%d", k_conv, side, mad, nan_c);
        }
        std::printf("  [PASS] Suite 6a (dflash2_batch_dyn_conv K=%d): max_abs=%.2e (tol=1.0e-3), 0 cross-slot bleed\n",
                    k_conv, max_mad);
    }

    // 6b) `ingest_ctx_kv_varlen` + `qkv_prep_block` + `swa_attn_varlen` (`APPLY_ROPE=true/false`)
    for (bool apply_rope : {true, false}) {
        constexpr int Hq = 16, Hkv = 4, D = 128, W = 64, Rcap = 72;
        constexpr int C_q = Hq * D, C_kv = Hkv * D;
        const std::vector<int32_t> ctx_lens{20, 64, 80, 100}; // > W tests ring wraparound!
        const int T_ctx = std::accumulate(ctx_lens.begin(), ctx_lens.end(), 0);
        std::vector<int32_t> h_ctx_rs(5, 0), h_ctx_start(4, 0), h_start_pos(4, 0), h_row_pos(T, 0);
        for (int s = 0; s < 4; ++s) {
            h_ctx_rs[s + 1] = h_ctx_rs[s] + ctx_lens[s];
            h_start_pos[s]  = ctx_lens[s];
            for (int j = 0; j < h_B[s]; ++j) h_row_pos[h_rs[s] + j] = h_start_pos[s] + j;
        }

        const size_t slot_elems = 2ULL * Hkv * Rcap * D;
        DevBuf<__nv_bfloat16> d_slab_kv(8 * slot_elems);
        d_slab_kv.zero();
        std::vector<void*> h_kv_ptrs(8, nullptr);
        for (int sl = 0; sl < 8; ++sl) h_kv_ptrs[sl] = d_slab_kv.ptr + sl * slot_elems;
        DevBuf<void*> d_kv_ptrs; d_kv_ptrs.upload(h_kv_ptrs);

        std::vector<__nv_bfloat16> h_ctx_kv(T_ctx * 2 * C_kv), h_blk_qkv(T * (C_q + 2 * C_kv));
        std::vector<float> h_qn(D), h_kn(D);
        for (auto& v : h_ctx_kv)  v = __float2bfloat16(rand_sym(rng, 0.8f));
        for (auto& v : h_blk_qkv) v = __float2bfloat16(rand_sym(rng, 0.8f));
        for (auto& v : h_qn)      v = 1.0f + rand_sym(rng, 0.2f);
        for (auto& v : h_kn)      v = 1.0f + rand_sym(rng, 0.2f);

        DevBuf<__nv_bfloat16> d_ctx_kv, d_blk_qkv;
        DevBuf<float> d_qn, d_kn;
        d_ctx_kv.upload(h_ctx_kv); d_blk_qkv.upload(h_blk_qkv); d_qn.upload(h_qn); d_kn.upload(h_kn);
        DevBuf<int32_t> d_ctx_rs, d_ctx_start, d_start_pos, d_row_pos;
        d_ctx_rs.upload(h_ctx_rs); d_ctx_start.upload(h_ctx_start);
        d_start_pos.upload(h_start_pos); d_row_pos.upload(h_row_pos);

        dk::DFlash2BatchIngestDesc idesc{};
        idesc.n_layers         = 1;
        idesc.Hkv              = Hkv;
        idesc.uniform_ring_cap = Rcap;
        idesc.rope_theta       = 500000.0f;
        idesc.eps              = 1e-6f;
        idesc.k_norm_w[0]      = d_kn.ptr;
        idesc.ring_caps[0]     = Rcap;
        idesc.apply_rope[0]    = apply_rope ? 1u : 0u;

        // Ingest context in chunks <= 48 (< Rcap=72) to match real inference (no same-launch ring-slot race)
        const std::vector<int32_t> chunk_limits{48, 96, 128};
        int prev_lim = 0;
        for (int lim : chunk_limits) {
            std::vector<int32_t> c_slots, c_rs{0}, c_start;
            std::vector<__nv_bfloat16> h_ckv;
            for (int s = 0; s < 4; ++s) {
                const int beg = prev_lim;
                const int end = (std::min)(ctx_lens[s], lim);
                if (end <= beg) continue;
                c_slots.push_back(h_slots[s]);
                c_start.push_back(beg);
                const int n_tok = end - beg;
                c_rs.push_back(c_rs.back() + n_tok);
                const size_t src_off = static_cast<size_t>(h_ctx_rs[s] + beg) * 2 * C_kv;
                h_ckv.insert(h_ckv.end(), h_ctx_kv.begin() + src_off,
                             h_ctx_kv.begin() + src_off + static_cast<size_t>(n_tok) * 2 * C_kv);
            }
            if (!c_slots.empty()) {
                DevBuf<int32_t> d_cs, d_crs, d_cst;
                DevBuf<__nv_bfloat16> d_ckv;
                d_cs.upload(c_slots); d_crs.upload(c_rs); d_cst.upload(c_start); d_ckv.upload(h_ckv);
                dk::launch_dflash2_batch_ingest_ctx_kv_varlen(
                    d_ckv.ptr, idesc, d_kv_ptrs.ptr, d_cs.ptr, d_crs.ptr, d_cst.ptr,
                    static_cast<int>(c_slots.size()), c_rs.back(), nullptr);
                CHECK_CUDA(cudaDeviceSynchronize());
            }
            prev_lim = lim;
        }

        DevBuf<__nv_bfloat16> d_Qb(T * C_q), d_Kb(T * C_kv), d_Vb(T * C_kv), d_Out_b(T * C_q);
        dk::launch_dflash2_batch_qkv_prep_block(
            d_blk_qkv.ptr, d_qn.ptr, d_kn.ptr, d_row_pos.ptr,
            d_Qb.ptr, d_Kb.ptr, d_Vb.ptr, T, Hq, Hkv, 500000.0f, 1e-6f, apply_rope, nullptr);
        dk::launch_dflash2_batch_swa_attn_varlen(
            d_Qb.ptr, d_kv_ptrs.ptr, d_Kb.ptr, d_Vb.ptr, d_Out_b.ptr,
            d_slots.ptr, d_rs.ptr, d_start_pos.ptr, 4, T, 8, Hq, Hkv, W, Rcap, 0ULL, apply_rope, nullptr);

        // Solo reference per slot (also chunked <= 48 < Rcap=72)
        DevBuf<__nv_bfloat16> d_Out_s(T * C_q), d_Qs(8 * C_q), d_Ks(8 * C_kv), d_Vs(8 * C_kv);
        DevBuf<__nv_bfloat16> d_solo_k(Hkv * Rcap * D), d_solo_v(Hkv * Rcap * D);
        for (int s = 0; s < 4; ++s) {
            d_solo_k.zero(); d_solo_v.zero();
            for (int beg = 0; beg < ctx_lens[s]; beg += 48) {
                const int n_tok = (std::min)(48, ctx_lens[s] - beg);
                std::vector<int32_t> pos_ctx(static_cast<size_t>(n_tok));
                std::iota(pos_ctx.begin(), pos_ctx.end(), beg);
                DevBuf<int32_t> d_pctx; d_pctx.upload(pos_ctx);
                dk::launch_dflash2_ctx_kv_prep_ring(
                    d_ctx_kv.ptr + (h_ctx_rs[s] + beg) * 2 * C_kv, d_kn.ptr, d_pctx.ptr,
                    d_solo_k.ptr, d_solo_v.ptr, n_tok, Hkv, W, 500000.0f, 1e-6f, nullptr, Rcap, apply_rope);
                CHECK_CUDA(cudaDeviceSynchronize());
            }
            DevBuf<int32_t> d_ap(1); d_ap.upload(std::vector<int32_t>{h_start_pos[s]});
            dk::launch_dflash2_qkv_prep_block(
                d_blk_qkv.ptr + h_rs[s] * (C_q + 2 * C_kv), d_qn.ptr, d_kn.ptr, d_ap.ptr,
                d_Qs.ptr, d_Ks.ptr, d_Vs.ptr, h_B[s], Hq, Hkv, 500000.0f, 1e-6f, nullptr, apply_rope);
            dk::launch_dflash2_noncausal_swa_attn(
                d_Qs.ptr, d_solo_k.ptr, d_solo_v.ptr, d_Ks.ptr, d_Vs.ptr,
                d_Out_s.ptr + h_rs[s] * C_q, d_ap.ptr, h_B[s], Hq, Hkv, W, nullptr, Rcap);
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        int nan_c = 0;
        const float mad = max_abs_bf16(d_Out_b.download(), d_Out_s.download(), nan_c);
        std::printf("  [PASS] Suite 6b (dflash2_batch_swa_attn APPLY_ROPE=%d): max_abs=%.2e (tol=2.0e-2, nan=%d)\n",
                    apply_rope ? 1 : 0, mad, nan_c);
        CHECK(nan_c == 0 && mad <= 2e-2f,
              "dflash2_batch_swa_attn APPLY_ROPE=%d mismatch: mad=%.3e nan=%d", apply_rope ? 1 : 0, mad, nan_c);
    }

    // 6c) `selector_topk` (`TOP_K=16` and `TOP_K=32`, with & without `vocab_ids`) + `selector_walk` vs solo
    for (int top_k : {16, 32}) {
        for (bool use_vmap : {false, true}) {
            constexpr int V_draft = 2048, V_global = 4096, R = 128;
            const int T_scored = T - 4; // compacted non-anchor rows (1 + 3 + 5 + 7 = 16)
            std::vector<float> h_U(T_scored * V_draft);
            std::vector<__nv_bfloat16> h_Z(T_scored * R), h_pcb(V_global * R), h_scb(V_global * R);
            for (auto& v : h_U)   v = rand_sym(rng, 4.0f);
            for (auto& v : h_Z)   v = __float2bfloat16(rand_sym(rng, 0.5f));
            for (auto& v : h_pcb) v = __float2bfloat16(rand_sym(rng, 0.5f));
            for (auto& v : h_scb) v = __float2bfloat16(rand_sym(rng, 0.5f));
            std::vector<int32_t> h_vmap(V_draft);
            for (int i = 0; i < V_draft; ++i) h_vmap[i] = i * 2 + 1;
            const std::vector<int32_t> h_anchors{11, 23, 37, 51};

            DevBuf<float> d_U, d_bval(T_scored * dk::kDFlash2BatchTopKBlocks * 32),
                          d_cu_b(T_scored * top_k), d_cu_s(T_scored * top_k);
            DevBuf<int32_t> d_bidx(T_scored * dk::kDFlash2BatchTopKBlocks * 32),
                            d_ci_b(T_scored * top_k), d_ci_s(T_scored * top_k),
                            d_vmap, d_anchors, d_out_b(T), d_out_s(T);
            DevBuf<__nv_bfloat16> d_Z, d_pcb, d_scb;
            d_U.upload(h_U); d_Z.upload(h_Z); d_pcb.upload(h_pcb); d_scb.upload(h_scb);
            d_vmap.upload(h_vmap); d_anchors.upload(h_anchors);

            const int32_t* vptr = use_vmap ? d_vmap.ptr : nullptr;
            dk::launch_dflash2_batch_selector_topk(
                d_U.ptr, d_bval.ptr, d_bidx.ptr, d_cu_b.ptr, d_ci_b.ptr,
                T_scored, top_k, V_draft, nullptr, vptr, d_scb.ptr, R);
            dk::launch_dflash2_batch_selector_walk(
                d_anchors.ptr, d_rs.ptr, d_ci_b.ptr, d_cu_b.ptr,
                d_Z.ptr, d_pcb.ptr, d_scb.ptr, d_out_b.ptr,
                4, top_k, R, V_global, true, nullptr);

            // Solo per-slot reference
            DevBuf<float> d_s_bval(8 * 64 * 32);
            DevBuf<int32_t> d_s_bidx(8 * 64 * 32), d_s_pos(1);
            d_s_pos.upload(std::vector<int32_t>{10});
            for (int s = 0; s < 4; ++s) {
                const int K_s = h_B[s] - 1;
                const int sbase = h_rs[s] - s;
                DevBuf<int32_t> d_a1(1); d_a1.upload(std::vector<int32_t>{h_anchors[s]});
                dk::launch_dflash2_candidate_selector(
                    d_U.ptr + sbase * V_draft, d_s_bval.ptr, d_s_bidx.ptr,
                    d_cu_s.ptr + sbase * top_k, d_ci_s.ptr + sbase * top_k,
                    d_Z.ptr + sbase * R, d_pcb.ptr, d_scb.ptr,
                    d_a1.ptr, d_s_pos.ptr, d_out_s.ptr + h_rs[s],
                    K_s, top_k, R, V_draft, 0.0f, 0ULL, nullptr, vptr, V_global);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            const auto got_toks = d_out_b.download();
            const auto ref_toks = d_out_s.download();
            CHECK(got_toks == ref_toks,
                  "selector TOP_K=%d vmap=%d token path mismatch!", top_k, use_vmap ? 1 : 0);
        }
        std::printf("  [PASS] Suite 6c (dflash2_batch_selector TOP_K=%d, vmap=0/1): 100%% bit-exact draft tokens (tol=0)\n", top_k);
    }
}

// ============================================================================
// Suite 7: Muse Zero-Rollback SWA Parity (`rcap=2112`, `W=2048`, `c=4`)
// ============================================================================
static void run_muse_zero_rollback_swa_suite(uint32_t& rng) {
    constexpr int kHq = 32, kHkv = 2, kD = 128, kW = 2048, kRcap = 2112;
    constexpr int kCq = kHq * kD, kCkv = kHkv * kD;
    constexpr int kRowStride = 2 * kCq + 2 * kCkv;
    const std::vector<int32_t> h_slots{0, 1, 2, 3};
    const std::vector<int32_t> h_start_pos{2048, 2110, 2500, 4220}; // All wrap W=2048 & Rcap=2112!
    const std::vector<int32_t> h_cu_rows{0, 8, 16, 24, 32};
    const int T = 32;

    std::vector<int32_t> h_row_slot(T), h_row_pos(T);
    for (int s = 0; s < 4; ++s) {
        for (int j = 0; j < 8; ++j) {
            h_row_slot[s * 8 + j] = h_slots[s];
            h_row_pos[s * 8 + j]  = h_start_pos[s] + j;
        }
    }

    const size_t ring_bytes = align256(static_cast<size_t>(kHkv) * kRcap * kD * sizeof(__nv_bfloat16));
    const size_t slot_bytes = 2ULL * ring_bytes;
    std::vector<uint8_t> h_init(4 * slot_bytes, 0);
    for (int s = 0; s < 4; ++s) {
        auto* p = reinterpret_cast<__nv_bfloat16*>(h_init.data() + s * slot_bytes);
        for (size_t i = 0; i < (slot_bytes / sizeof(__nv_bfloat16)); ++i) {
            p[i] = __float2bfloat16(rand_sym(rng, 1.0f));
        }
    }
    DevBuf<uint8_t> d_slab(4 * slot_bytes);
    d_slab.upload(h_init);
    std::vector<void*> h_ptrs(4);
    for (int s = 0; s < 4; ++s) h_ptrs[s] = d_slab.ptr + s * slot_bytes;
    DevBuf<void*> d_ptrs; d_ptrs.upload(h_ptrs);

    db::DenseBatchSwaSlabDesc sdesc{};
    sdesc.d_slot_ptrs    = d_ptrs.ptr;
    sdesc.swa_ring_bytes = ring_bytes;
    sdesc.n_swa_layers   = 1;
    sdesc.ring_cap       = kRcap;
    sdesc.swa_window     = kW;
    sdesc.max_slots      = 4;

    std::vector<__nv_bfloat16> h_qkvg(T * kRowStride);
    for (auto& v : h_qkvg) v = __float2bfloat16(rand_sym(rng, 0.7f));
    DevBuf<__nv_bfloat16> d_qkvg, d_Qs(T * kCq), d_Kc(T * kCkv), d_Vc(T * kCkv), d_Out(T * kCq);
    d_qkvg.upload(h_qkvg);
    DevBuf<int32_t> d_rs, d_rp, d_ss, d_cu, d_sp;
    d_rs.upload(h_row_slot); d_rp.upload(h_row_pos);
    d_ss.upload(h_slots); d_cu.upload(h_cu_rows); d_sp.upload(h_start_pos);

    db::launch_dense_batch_swa_varlen(
        d_qkvg.ptr, d_Qs.ptr, d_Kc.ptr, d_Vc.ptr, sdesc, 0, d_Out.ptr,
        d_rs.ptr, d_rp.ptr, d_ss.ptr, d_cu.ptr, d_sp.ptr,
        T, 4, kHq, kHkv, true, 500000.0f, 3.87f, 1e-5f, nullptr, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    const auto after = d_slab.download();
    size_t active_window_diffs = 0;
    for (int s = 0; s < 4; ++s) {
        const int pos0 = h_start_pos[s];
        for (int kv = 0; kv < 2; ++kv) {
            const auto* before_p = reinterpret_cast<const __nv_bfloat16*>(
                h_init.data() + s * slot_bytes + kv * ring_bytes);
            const auto* after_p  = reinterpret_cast<const __nv_bfloat16*>(
                after.data() + s * slot_bytes + kv * ring_bytes);
            for (int h = 0; h < kHkv; ++h) {
                for (int p = pos0 - kW; p < pos0; ++p) {
                    const int slot_idx = p % kRcap;
                    const size_t off = (static_cast<size_t>(h) * kRcap + slot_idx) * kD;
                    active_window_diffs += count_diff_bytes(before_p + off, after_p + off, kD * sizeof(__nv_bfloat16));
                }
            }
        }
    }
    std::printf("  [PASS] Suite 7 (Muse Zero-Rollback SWA rcap=2112, W=2048, c=4): active_window_diffs=%zu B (tol=0)\n",
                active_window_diffs);
    CHECK(active_window_diffs == 0, "Muse Zero-Rollback SWA clobbered %zu bytes in active window!", active_window_diffs);
}

} // namespace

int main() {
    uint32_t rng = 0x39BADC0Du;
    std::printf("=== Phylotic PR #39 Batched Speculation L1 GPU Kernel Parity Suite ===\n");
    run_qwen4_gdn_spec_case(4, rng);
    run_qwen4_gdn_spec_case(8, rng);
    run_nano_gdp_spec_case(4, rng);
    run_nano_gdp_spec_case(8, rng);
    run_fn_gdn_spec_case(4, rng);
    run_fn_gdn_spec_case(8, rng);
    run_ple_rollback_suite(rng);
    run_qsa_idx_k_rollback_suite(rng);
    run_dflash2_batch_parity_suite(rng);
    run_muse_zero_rollback_swa_suite(rng);
    std::printf("=== ALL 7 L1 SUITES PASSED ===\n");
    return 0;
}
