// B8-0 L1 GPU Verification Test (`tests/test_b80_exl3_moe_coalescing.cu`)
// Verifies EXL3 Runner MoE Verify Expert Coalescing, In-Graph GPU `dE/dC` Tree Pruning,
// Opt-In Mass-Preserving Dynamic Top-P / Min-Rel-W Pruning, Compactor/Reduce Safety, and
// CUDA-Graph-Safe Sticky-Router `|U_T|` Telemetry for Mistral 5 Nano & Flash-Next:
//   1. Bit-exact baseline identity when OFF (`topp=1.0, min_rel_w=0.0, d_active_T=nullptr, dedc=OFF`) across T in {1,4,8}.
//   2. Nano `DS3_SIGMOID_SCORE_BIAS` bias-inversion test: rank-9 has higher unbiased `sigmoid` than rank-2 ->
//      pruning drops rank-2 and KEEPS rank-9, kept weight sum == routed_scale (3.16f).
//   3. Flash-Next `SOFTMAX_TOPK` Top-P + min_rel_w + min_k renorm (sum == 1.0f) on BOTH default
//      `nemochonk_router_*` and opt-in `fn_router_*_fast` (`ej == -1` NOT clamped to `0`!).
//   4. `d_active_T < T` row masking (`T=8, eff_T=4`): rows 4..7 emit `-1` / `0.0f`, `|U_T|` counts only rows 0..3,
//      `exl3_sticky_router_accum` matches exact `|U_T|` & active slots, and BOTH `latent_moe_reduce_rmsnorm*`
//      and `fn_moe_csr_reduce*` safely write finite `0.0f` for dummy rows without OOB.
//   5. NaN/Inf fail-closed fallback on both Nano & Flash-Next routers (0 NaNs, `k_keep == K`).
//   6. `dflash2_candidate_selector_tree_kernel` `dE/dC` early-stop invariants (OFF bit-exact, flat stops early
//      with `sz >= min_nodes`, peaked keeps full `B_verify`, full tree plan invariants hold).

#include "dflash2_drafter.cuh"
#include "nemochonk_ops.cuh"
#include "src/runners/flash_next_launchers.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <vector>

namespace nk = optc::kernels::nemochonk;
namespace fl = optc::fn_launch;
namespace dk = optc::kernels;

#define CUDA_CHECK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", \
                     __FILE__, __LINE__, #expr, cudaGetErrorString(_err)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        std::exit(1); \
    } \
} while (0)

namespace {

inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float rand_uniform(uint32_t& s, float lo, float hi) {
    const float u = static_cast<float>(xorshift32(s) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    return lo + u * (hi - lo);
}

struct RouterOutHost {
    std::vector<int32_t> raw_exp;
    std::vector<float>   raw_w;
    int32_t              U_active = 0;
    std::vector<int32_t> active_exp;
    std::vector<int32_t> tok_offsets;
    std::vector<int32_t> tok_ids;
    std::vector<float>   tok_weights;
    std::vector<int32_t> tok_slot_map;
};

struct RouterBufsDev {
    float*   logits       = nullptr;
    float*   biases       = nullptr;
    int32_t* raw_exp      = nullptr;
    float*   raw_w        = nullptr;
    int32_t* d_U_active   = nullptr;
    int32_t* active_exp   = nullptr;
    int32_t* tok_offsets  = nullptr;
    int32_t* tok_ids      = nullptr;
    float*   tok_weights  = nullptr;
    int32_t* tok_slot_map = nullptr;
    int32_t* d_active_T   = nullptr;
    int      T_max        = 0;
    int      E            = 0;
    int      K            = 0;

    void alloc(int t_max, int e, int k) {
        T_max = t_max; E = e; K = k;
        const int slots = t_max * k;
        CUDA_CHECK(cudaMalloc(&logits,       static_cast<size_t>(t_max) * e * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&biases,       static_cast<size_t>(e) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&raw_exp,      static_cast<size_t>(slots) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&raw_w,        static_cast<size_t>(slots) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_U_active,   sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&active_exp,   static_cast<size_t>(e) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&tok_offsets,  static_cast<size_t>(e + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&tok_ids,      static_cast<size_t>(slots) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&tok_weights,  static_cast<size_t>(slots) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&tok_slot_map, static_cast<size_t>(slots) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_active_T,   sizeof(int32_t)));
    }

    void poison_outputs(int T) {
        const int slots = T * K;
        CUDA_CHECK(cudaMemset(raw_exp,      0xA5, static_cast<size_t>(slots) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(raw_w,        0xA5, static_cast<size_t>(slots) * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_U_active,   0xA5, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(active_exp,   0xA5, static_cast<size_t>(E) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(tok_offsets,  0xA5, static_cast<size_t>(E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(tok_ids,      0xA5, static_cast<size_t>(slots) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(tok_weights,  0xA5, static_cast<size_t>(slots) * sizeof(float)));
        CUDA_CHECK(cudaMemset(tok_slot_map, 0xA5, static_cast<size_t>(slots) * sizeof(int32_t)));
    }

    RouterOutHost read_back(int T) const {
        CUDA_CHECK(cudaDeviceSynchronize());
        RouterOutHost out;
        const int slots = T * K;
        out.raw_exp.resize(slots);
        out.raw_w.resize(slots);
        out.tok_slot_map.resize(slots);
        CUDA_CHECK(cudaMemcpy(out.raw_exp.data(),      raw_exp,      static_cast<size_t>(slots) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.raw_w.data(),        raw_w,        static_cast<size_t>(slots) * sizeof(float),   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.tok_slot_map.data(), tok_slot_map, static_cast<size_t>(slots) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&out.U_active,           d_U_active,   sizeof(int32_t),                              cudaMemcpyDeviceToHost));
        CHECK(out.U_active >= 0 && out.U_active <= E, "U_active out of range: %d", out.U_active);
        out.active_exp.resize(out.U_active);
        out.tok_offsets.resize(out.U_active + 1);
        if (out.U_active > 0) {
            CUDA_CHECK(cudaMemcpy(out.active_exp.data(), active_exp, static_cast<size_t>(out.U_active) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaMemcpy(out.tok_offsets.data(), tok_offsets, static_cast<size_t>(out.U_active + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        const int n_csr = out.tok_offsets[out.U_active];
        CHECK(n_csr >= 0 && n_csr <= slots, "CSR total slots out of range: %d (max %d)", n_csr, slots);
        out.tok_ids.resize(n_csr);
        out.tok_weights.resize(n_csr);
        if (n_csr > 0) {
            CUDA_CHECK(cudaMemcpy(out.tok_ids.data(),     tok_ids,     static_cast<size_t>(n_csr) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(out.tok_weights.data(), tok_weights, static_cast<size_t>(n_csr) * sizeof(float),   cudaMemcpyDeviceToHost));
        }
        return out;
    }

    void free_all() {
        cudaFree(logits); cudaFree(biases); cudaFree(raw_exp); cudaFree(raw_w);
        cudaFree(d_U_active); cudaFree(active_exp); cudaFree(tok_offsets);
        cudaFree(tok_ids); cudaFree(tok_weights); cudaFree(tok_slot_map);
        cudaFree(d_active_T);
    }
};

void check_bit_identical(const RouterOutHost& a, const RouterOutHost& b, const char* tag) {
    CHECK(a.U_active == b.U_active, "%s: U_active mismatch (%d vs %d)", tag, a.U_active, b.U_active);
    CHECK(a.raw_exp == b.raw_exp, "%s: raw_exp mismatch", tag);
    CHECK(a.raw_w.size() == b.raw_w.size() &&
          std::memcmp(a.raw_w.data(), b.raw_w.data(), a.raw_w.size() * sizeof(float)) == 0,
          "%s: raw_w bit mismatch", tag);
    CHECK(a.active_exp == b.active_exp, "%s: active_exp mismatch", tag);
    CHECK(a.tok_offsets == b.tok_offsets, "%s: tok_offsets mismatch", tag);
    CHECK(a.tok_ids == b.tok_ids, "%s: tok_ids mismatch", tag);
    CHECK(a.tok_weights.size() == b.tok_weights.size() &&
          std::memcmp(a.tok_weights.data(), b.tok_weights.data(), a.tok_weights.size() * sizeof(float)) == 0,
          "%s: tok_weights bit mismatch", tag);
    CHECK(a.tok_slot_map == b.tok_slot_map, "%s: tok_slot_map mismatch", tag);
}

void check_csr_consistency(const RouterOutHost& r, int T, int E, int K, const char* tag) {
    const int U = r.U_active;
    for (int u = 1; u < U; ++u) {
        CHECK(r.active_exp[u] > r.active_exp[u - 1], "%s: active_exp not strictly ascending at u=%d", tag, u);
    }
    for (int u = 0; u < U; ++u) {
        CHECK(r.active_exp[u] >= 0 && r.active_exp[u] < E, "%s: bad active_exp[%d]=%d", tag, u, r.active_exp[u]);
        CHECK(r.tok_offsets[u + 1] > r.tok_offsets[u], "%s: empty CSR bucket at u=%d", tag, u);
    }
    int active_slots = 0;
    for (int i = 0; i < T * K; ++i) {
        const int e = r.raw_exp[i];
        const int s = r.tok_slot_map[i];
        if (e < 0) {
            CHECK(s == -1, "%s: pruned slot %d has tok_slot_map=%d != -1", tag, i, s);
            CHECK(r.raw_w[i] == 0.0f, "%s: pruned slot %d has raw_w=%g != 0", tag, i, r.raw_w[i]);
        } else {
            CHECK(e < E, "%s: invalid raw_exp[%d]=%d", tag, i, e);
            CHECK(s >= 0 && s < r.tok_offsets[U], "%s: invalid tok_slot_map[%d]=%d", tag, i, s);
            CHECK(r.tok_ids[s] == i / K, "%s: tok_ids[%d]=%d != tok %d", tag, s, r.tok_ids[s], i / K);
            CHECK(std::fabs(r.tok_weights[s] - r.raw_w[i]) == 0.0f, "%s: weight mismatch at slot %d", tag, s);
            // Find owning u
            int u_found = -1;
            for (int u = 0; u < U; ++u) {
                if (s >= r.tok_offsets[u] && s < r.tok_offsets[u + 1]) { u_found = u; break; }
            }
            CHECK(u_found >= 0 && r.active_exp[u_found] == e, "%s: slot %d mapped to wrong expert", tag, s);
            ++active_slots;
        }
    }
    CHECK(active_slots == r.tok_offsets[U], "%s: active_slots=%d != tok_offsets[U]=%d", tag, active_slots, r.tok_offsets[U]);
}

// ============================================================================
// Test 1: Bit-Exact Baseline Identity When OFF Across T in {1, 4, 8}
// ============================================================================
void test_baseline_bit_exact() {
    constexpr int E = 512, K = 10;
    RouterBufsDev dev;
    dev.alloc(8, E, K);
    uint32_t rng = 0xB8001234u;
    std::vector<float> h_logits(8 * E), h_bias(E);
    for (float& v : h_logits) v = rand_uniform(rng, -4.0f, 4.0f);
    for (float& v : h_bias)   v = rand_uniform(rng, -0.5f, 0.5f);
    CUDA_CHECK(cudaMemcpy(dev.logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev.biases, h_bias.data(),   h_bias.size()   * sizeof(float), cudaMemcpyHostToDevice));

    nk::MoeRouterPrunePod p_off{}; // topp=1.0, min_rel_w=0.0, min_k=0, min_t=2
    fl::MoeRouterPrunePod fp_off{};
    fl::MoeRouterPrunePod fp_noop{1.0f, 0.0f, 5, 1};

    for (int T : {1, 4, 8}) {
        // 1a) Nano DS3 128T path: <false> vs <true> with prune OFF
        if (T == 1) {
            dev.poison_outputs(T);
            nk::nano_router_topk_csr_t1_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, false><<<1, 128>>>(
                dev.logits, dev.biases, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, E, K, 3.16f, p_off);
            const auto r0 = dev.read_back(T);
            dev.poison_outputs(T);
            nk::nano_router_topk_csr_t1_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, true><<<1, 128>>>(
                dev.logits, dev.biases, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, E, K, 3.16f, p_off);
            const auto r1 = dev.read_back(T);
            check_csr_consistency(r0, T, E, K, "nano_t1_off");
            check_bit_identical(r0, r1, "nano_t1_off_vs_prune_noop");

            // Flash-Next default t1 & fast t1
            dev.poison_outputs(T);
            nk::nemochonk_router_topk_csr_t1_kernel<nk::RouterMode::SOFTMAX_TOPK, false><<<1, 512>>>(
                dev.logits, nullptr, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, E, K, 1.0f, p_off);
            const auto f0 = dev.read_back(T);
            dev.poison_outputs(T);
            nk::nemochonk_router_topk_csr_t1_kernel<nk::RouterMode::SOFTMAX_TOPK, true><<<1, 512>>>(
                dev.logits, nullptr, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, E, K, 1.0f, p_off);
            const auto f1 = dev.read_back(T);
            check_bit_identical(f0, f1, "fn_default_t1_off");

            dev.poison_outputs(T);
            CUDA_CHECK(fl::router_topk_csr_t1_fast_from_logits(
                dev.logits, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, E, K, 1.0f, nullptr, fp_off));
            const auto ff0 = dev.read_back(T);
            dev.poison_outputs(T);
            CUDA_CHECK(fl::router_topk_csr_t1_fast_from_logits(
                dev.logits, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, E, K, 1.0f, nullptr, fp_noop));
            const auto ff1 = dev.read_back(T);
            check_bit_identical(ff0, ff1, "fn_fast_t1_off");
        } else {
            // Nano per_tok 128T
            dev.poison_outputs(T);
            nk::nano_router_topk_per_tok_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, false><<<T, 128>>>(
                dev.logits, dev.biases, dev.raw_exp, dev.raw_w, T, E, K, 3.16f, nullptr, p_off);
            nk::nano_router_csr_compact_small_t_kernel<<<1, 512>>>(
                dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K);
            const auto r0 = dev.read_back(T);

            dev.poison_outputs(T);
            nk::nano_router_topk_per_tok_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, true><<<T, 128>>>(
                dev.logits, dev.biases, dev.raw_exp, dev.raw_w, T, E, K, 3.16f, nullptr, p_off);
            nk::nano_router_csr_compact_small_t_kernel<<<1, 512>>>(
                dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K);
            const auto r1 = dev.read_back(T);
            check_csr_consistency(r0, T, E, K, "nano_pertok_off");
            check_bit_identical(r0, r1, "nano_pertok_off_vs_prune_noop");

            // Flash-Next default cluster (4 for T=4, 8 for T=8)
            dev.poison_outputs(T);
            if (T == 4) {
                nk::nemo_launch_pdl(dim3(4), dim3(512), 0, nullptr,
                    nk::nemochonk_router_topk_csr_cluster_kernel<nk::RouterMode::SOFTMAX_TOPK, 4, false>,
                    dev.logits, static_cast<const float*>(nullptr), dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                    dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K, 1.0f,
                    static_cast<const int32_t*>(nullptr), p_off);
            } else {
                nk::nemo_launch_pdl(dim3(8), dim3(512), 0, nullptr,
                    nk::nemochonk_router_topk_csr_cluster_kernel<nk::RouterMode::SOFTMAX_TOPK, 8, false>,
                    dev.logits, static_cast<const float*>(nullptr), dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                    dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K, 1.0f,
                    static_cast<const int32_t*>(nullptr), p_off);
            }
            const auto c0 = dev.read_back(T);
            dev.poison_outputs(T);
            if (T == 4) {
                nk::nemo_launch_pdl(dim3(4), dim3(512), 0, nullptr,
                    nk::nemochonk_router_topk_csr_cluster_kernel<nk::RouterMode::SOFTMAX_TOPK, 4, true>,
                    dev.logits, static_cast<const float*>(nullptr), dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                    dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K, 1.0f,
                    static_cast<const int32_t*>(nullptr), p_off);
            } else {
                nk::nemo_launch_pdl(dim3(8), dim3(512), 0, nullptr,
                    nk::nemochonk_router_topk_csr_cluster_kernel<nk::RouterMode::SOFTMAX_TOPK, 8, true>,
                    dev.logits, static_cast<const float*>(nullptr), dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                    dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K, 1.0f,
                    static_cast<const int32_t*>(nullptr), p_off);
            }
            const auto c1 = dev.read_back(T);
            check_csr_consistency(c0, T, E, K, "fn_cluster_off");
            check_bit_identical(c0, c1, "fn_cluster_off_vs_prune_noop");

            // Flash-Next opt-in fast b2_16
            dev.poison_outputs(T);
            CUDA_CHECK(fl::router_topk_csr_decode_fast_from_logits(
                dev.logits, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K, 1.0f, nullptr, nullptr, fp_off));
            const auto ff0 = dev.read_back(T);
            dev.poison_outputs(T);
            CUDA_CHECK(fl::router_topk_csr_decode_fast_from_logits(
                dev.logits, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
                dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K, 1.0f, nullptr, nullptr, fp_noop));
            const auto ff1 = dev.read_back(T);
            check_csr_consistency(ff0, T, E, K, "fn_fast_b216_off");
            check_bit_identical(ff0, ff1, "fn_fast_b216_off_vs_prune_noop");
        }
    }

    dev.free_all();
    std::printf("[PASS] Test 1: Bit-exact baseline identity when OFF across T in {1, 4, 8}\n");
}

// ============================================================================
// Test 2: Nano DS3 Bias-Inversion Test (Rank-9 High Sigmoid Kept, Rank-2 Low Sigmoid Dropped!)
// ============================================================================
void test_nano_ds3_bias_inversion() {
    constexpr int T = 4, E = 512, K = 10;
    constexpr float kScale = 3.16f;
    RouterBufsDev dev;
    dev.alloc(T, E, K);

    // Construct deterministic experts 10..19 as the Top-10 via bias, with deliberate inversion:
    //   rank 0: e=10, logit=+5.0 (sc=0.9933), bias=+10.0 -> sel=10.9933
    //   rank 1: e=11, logit=+4.0 (sc=0.9820), bias=+9.0  -> sel=9.9820
    //   rank 2: e=12, logit=-6.0 (sc=0.00247), bias=+9.0 -> sel=9.0025  <-- TINY unbiased sigmoid, high rank!
    //   rank 3: e=13, logit=+3.5 (sc=0.9707), bias=+7.0  -> sel=7.9707
    //   rank 4: e=14, logit=-5.5 (sc=0.00407), bias=+7.0 -> sel=7.0041  <-- TINY unbiased sigmoid
    //   rank 5: e=15, logit=-5.0 (sc=0.00669), bias=+6.0 -> sel=6.0067  <-- TINY
    //   rank 6: e=16, logit=-4.5 (sc=0.01099), bias=+5.0 -> sel=5.0110  <-- TINY
    //   rank 7: e=17, logit=-4.0 (sc=0.01799), bias=+4.0 -> sel=4.0180  <-- TINY
    //   rank 8: e=18, logit=-3.5 (sc=0.02931), bias=+3.0 -> sel=3.0293  <-- TINY
    //   rank 9: e=19, logit=+4.5 (sc=0.9890), bias=+1.5  -> sel=2.4890  <-- HUGE unbiased sigmoid, rank 9!
    // All other experts have logit=-10.0, bias=0.0 -> sel ~ 0.000045.
    std::vector<float> h_logits(T * E, -10.0f);
    std::vector<float> h_bias(E, 0.0f);
    const float top_l[10] = { 5.0f, 4.0f, -6.0f, 3.5f, -5.5f, -5.0f, -4.5f, -4.0f, -3.5f, 4.5f };
    const float top_b[10] = { 10.0f, 9.0f, 9.0f, 7.0f, 7.0f, 6.0f, 5.0f, 4.0f, 3.0f, 1.5f };
    for (int j = 0; j < 10; ++j) h_bias[10 + j] = top_b[j];
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < 10; ++j) h_logits[t * E + 10 + j] = top_l[j];
    }
    CUDA_CHECK(cudaMemcpy(dev.logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev.biases, h_bias.data(),   h_bias.size()   * sizeof(float), cudaMemcpyHostToDevice));

    // Top-4 by unbiased sigmoid are e={10, 19, 11, 13} (~98.2% of total unbiased mass!),
    // while e={12, 14, 15, 16, 17, 18} each have < 1% mass!
    // With topp=0.95, min_rel_w=0.10, min_k=4: MUST keep {10, 11, 13, 19} (including rank-9 e=19!)
    // and DROP rank-2 e=12 (plus 14..18)!
    nk::MoeRouterPrunePod prune{0.95f, 0.10f, 4, 1};

    auto verify_bias_inv = [&](const RouterOutHost& r, int n_tok, const char* tag) {
        check_csr_consistency(r, n_tok, E, K, tag);
        for (int t = 0; t < n_tok; ++t) {
            const int base = t * K;
            // Rank 0 (e=10), Rank 1 (e=11), Rank 3 (e=13), Rank 9 (e=19) MUST be kept!
            CHECK(r.raw_exp[base + 0] == 10, "%s t=%d: rank-0 e=10 dropped!", tag, t);
            CHECK(r.raw_exp[base + 1] == 11, "%s t=%d: rank-1 e=11 dropped!", tag, t);
            CHECK(r.raw_exp[base + 3] == 13, "%s t=%d: rank-3 e=13 dropped!", tag, t);
            CHECK(r.raw_exp[base + 9] == 19, "%s t=%d: rank-9 high-sigmoid e=19 was wrongly dropped!", tag, t);
            // Rank 2 (e=12) MUST be dropped despite rank 2!
            CHECK(r.raw_exp[base + 2] == -1, "%s t=%d: rank-2 low-sigmoid e=12 was NOT dropped (got %d)!", tag, t, r.raw_exp[base + 2]);
            CHECK(r.raw_w[base + 2] == 0.0f && r.tok_slot_map[base + 2] == -1, "%s t=%d: rank-2 slot not cleared!", tag, t);
            int k_keep = 0;
            float sum_w = 0.0f;
            for (int k = 0; k < K; ++k) {
                if (r.raw_exp[base + k] >= 0) { ++k_keep; sum_w += r.raw_w[base + k]; }
            }
            CHECK(k_keep == 4, "%s t=%d: expected k_keep=4, got %d", tag, t, k_keep);
            CHECK(std::fabs(sum_w - kScale) < 1e-4f, "%s t=%d: weight sum=%f != %f", tag, t, sum_w, kScale);
        }
        CHECK(r.U_active == 4, "%s: expected U_active=4, got %d", tag, r.U_active);
    };

    // 2a) Nano per-tok 128T (T=4)
    dev.poison_outputs(T);
    nk::nano_router_topk_per_tok_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, true><<<T, 128>>>(
        dev.logits, dev.biases, dev.raw_exp, dev.raw_w, T, E, K, kScale, nullptr, prune);
    nk::nano_router_csr_compact_small_t_kernel<<<1, 512>>>(
        dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K);
    verify_bias_inv(dev.read_back(T), T, "nano_ds3_pertok_128t");

    // 2b) Nano t1 128T (T=1)
    dev.poison_outputs(1);
    nk::nano_router_topk_csr_t1_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, true><<<1, 128>>>(
        dev.logits, dev.biases, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, E, K, kScale, prune);
    verify_bias_inv(dev.read_back(1), 1, "nano_ds3_t1_128t");

    // 2c) Nemochonk cluster-4 (T=4)
    dev.poison_outputs(T);
    nk::nemochonk_router_topk_csr_cluster_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, 4, true><<<4, 512>>>(
        dev.logits, dev.biases, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K, kScale, nullptr, prune);
    verify_bias_inv(dev.read_back(T), T, "nano_ds3_cluster4");

    // 2d) Nemochonk decode fallback (T=4)
    dev.poison_outputs(T);
    nk::nemochonk_router_topk_csr_decode_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, true><<<1, 512>>>(
        dev.logits, dev.biases, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K, kScale, nullptr, prune);
    verify_bias_inv(dev.read_back(T), T, "nano_ds3_decode");

    dev.free_all();
    std::printf("[PASS] Test 2: Nano DS3 bias-inversion (drops rank-2 low-sc, keeps rank-9 high-sc, sum==3.16)\n");
}

// ============================================================================
// Test 3: Flash-Next Softmax Top-P + min_rel_w + min_k (Default & Fast, ej==-1 NOT Clamped to 0!)
// ============================================================================
void test_flash_next_softmax_pruning() {
    constexpr int T = 4, E = 512, K = 10;
    RouterBufsDev dev;
    dev.alloc(T, E, K);

    // Deliberately make expert 0 have VERY LOW logit (-25.0f) so if any compactor wrongly clamps
    // pruned ej=-1 -> 0, expert 0 would appear in active_exp!
    std::vector<float> h_logits(T * E, -25.0f);
    // Experts 100..109 have steep decay: top 3 carry >95% mass, tail 5..9 are tiny.
    const float vals[10] = { 6.0f, 5.5f, 4.8f, 3.0f, 2.0f, 0.5f, 0.2f, 0.1f, 0.0f, -0.5f };
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < 10; ++j) h_logits[t * E + 100 + j] = vals[j];
    }
    CUDA_CHECK(cudaMemcpy(dev.logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    // With topp=0.90, min_rel_w=0.05, min_k=5 (min_t=1): top-3 cross 0.90, min_k=5 forces keeping exactly 5!
    nk::MoeRouterPrunePod np{0.90f, 0.05f, 5, 1};
    fl::MoeRouterPrunePod fp{0.90f, 0.05f, 5, 1};

    auto verify_fn = [&](const RouterOutHost& r, int n_tok, const char* tag) {
        check_csr_consistency(r, n_tok, E, K, tag);
        for (int e : r.active_exp) {
            CHECK(e != 0, "%s: BUG! expert 0 appeared in active_exp (pruned ej=-1 was clamped to 0!)", tag);
            CHECK(e >= 100 && e < 105, "%s: unexpected active expert %d", tag, e);
        }
        CHECK(r.U_active == 5, "%s: expected U_active=5, got %d", tag, r.U_active);
        for (int t = 0; t < n_tok; ++t) {
            float sum_w = 0.0f;
            int kept = 0;
            for (int k = 0; k < K; ++k) {
                const int idx = t * K + k;
                if (k < 5) {
                    CHECK(r.raw_exp[idx] == 100 + k, "%s: expected kept expert %d, got %d", tag, 100 + k, r.raw_exp[idx]);
                    sum_w += r.raw_w[idx];
                    ++kept;
                } else {
                    CHECK(r.raw_exp[idx] == -1 && r.raw_w[idx] == 0.0f && r.tok_slot_map[idx] == -1,
                          "%s: expected pruned slot at k=%d", tag, k);
                }
            }
            CHECK(kept == 5, "%s: expected 5 kept", tag);
            CHECK(std::fabs(sum_w - 1.0f) < 1e-5f, "%s: kept weight sum=%f != 1.0", tag, sum_w);
        }
    };

    // 3a) Default Flash-Next cluster-4
    dev.poison_outputs(T);
    nk::nemochonk_router_topk_csr_cluster_kernel<nk::RouterMode::SOFTMAX_TOPK, 4, true><<<4, 512>>>(
        dev.logits, nullptr, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K, 1.0f, nullptr, np);
    verify_fn(dev.read_back(T), T, "fn_default_cluster4_prune");

    // 3b) Default Flash-Next t1
    dev.poison_outputs(1);
    nk::nemochonk_router_topk_csr_t1_kernel<nk::RouterMode::SOFTMAX_TOPK, true><<<1, 512>>>(
        dev.logits, nullptr, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, E, K, 1.0f, np);
    verify_fn(dev.read_back(1), 1, "fn_default_t1_prune");

    // 3c) Opt-in Flash-Next fast decode (`fn_router_topk_b2_16_fast_kernel` + fixed `fn_router_csr_compact_small_kernel`!)
    dev.poison_outputs(T);
    CUDA_CHECK(fl::router_topk_csr_decode_fast_from_logits(
        dev.logits, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map,
        T, E, K, 1.0f, nullptr, nullptr, fp));
    verify_fn(dev.read_back(T), T, "fn_fast_b216_prune");

    // 3d) Opt-in Flash-Next fast t1
    dev.poison_outputs(1);
    CUDA_CHECK(fl::router_topk_csr_t1_fast_from_logits(
        dev.logits, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map,
        E, K, 1.0f, nullptr, fp));
    verify_fn(dev.read_back(1), 1, "fn_fast_t1_prune");

    dev.free_all();
    std::printf("[PASS] Test 3: Flash-Next Softmax Top-P/min_rel_w/min_k renorm & ej==-1 non-clamp on default & fast paths\n");
}

// ============================================================================
// Test 4: `d_active_T < T` Row Masking (T=8, eff_T=4) + Reduce OOB/Finite Safety + Telemetry Accum
// ============================================================================
void test_active_t_masking_and_reduce_safety() {
    constexpr int T = 8, eff_T = 4, E = 512, K = 10;
    RouterBufsDev dev;
    dev.alloc(T, E, K);
    CUDA_CHECK(cudaMemcpy(dev.d_active_T, &eff_T, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Rows 0..3 route strictly to disjoint experts 0..39; rows 4..7 route to 200..239.
    // With d_active_T == 4, experts 200..239 MUST NEVER appear in active_exp!
    std::vector<float> h_logits(T * E, -10.0f);
    for (int t = 0; t < T; ++t) {
        const int e_base = (t < eff_T) ? (t * K) : (200 + (t - eff_T) * K);
        for (int k = 0; k < K; ++k) h_logits[t * E + e_base + k] = 5.0f - 0.1f * k;
    }
    CUDA_CHECK(cudaMemcpy(dev.logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    auto verify_masked = [&](const RouterOutHost& r, const char* tag) {
        check_csr_consistency(r, T, E, K, tag);
        CHECK(r.U_active == eff_T * K, "%s: expected U_active=%d, got %d", tag, eff_T * K, r.U_active);
        CHECK(r.tok_offsets[r.U_active] == eff_T * K, "%s: active CSR slots mismatch", tag);
        for (int e : r.active_exp) {
            CHECK(e < eff_T * K, "%s: masked row leaked expert %d into active_exp!", tag, e);
        }
        for (int t = eff_T; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                const int idx = t * K + k;
                CHECK(r.raw_exp[idx] == -1 && r.raw_w[idx] == 0.0f && r.tok_slot_map[idx] == -1,
                      "%s: masked row t=%d k=%d not -1/0/-1 (e=%d, w=%g, s=%d)",
                      tag, t, k, r.raw_exp[idx], r.raw_w[idx], r.tok_slot_map[idx]);
            }
        }
    };

    // 4a) Nano 128T per-tok + compactor
    dev.poison_outputs(T);
    nk::nano_router_topk_per_tok_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, false><<<T, 128>>>(
        dev.logits, nullptr, dev.raw_exp, dev.raw_w, T, E, K, 3.16f, dev.d_active_T);
    nk::nano_router_csr_compact_small_t_kernel<<<1, 512>>>(
        dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K);
    const auto r_nano = dev.read_back(T);
    verify_masked(r_nano, "nano_active_T");

    // 4b) Default Flash-Next cluster-8
    dev.poison_outputs(T);
    nk::nemochonk_router_topk_csr_cluster_kernel<nk::RouterMode::SOFTMAX_TOPK, 8, false><<<8, 512>>>(
        dev.logits, nullptr, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K, 1.0f, dev.d_active_T);
    verify_masked(dev.read_back(T), "fn_cluster8_active_T");

    // 4c) Opt-in Flash-Next fast b2_16
    dev.poison_outputs(T);
    CUDA_CHECK(fl::router_topk_csr_decode_fast_from_logits(
        dev.logits, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map,
        T, E, K, 1.0f, nullptr, dev.d_active_T));
    const auto r_fn = dev.read_back(T);
    verify_masked(r_fn, "fn_fast_active_T");

    // 4d) Verify exl3_sticky_router_accum with d_active_T == 4
    nk::Exl3StickyRouterAccum* d_acc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_acc, sizeof(nk::Exl3StickyRouterAccum)));
    CUDA_CHECK(cudaMemset(d_acc, 0, sizeof(nk::Exl3StickyRouterAccum)));
    nk::exl3_sticky_router_accum(dev.raw_exp, T, K, E, dev.d_active_T, d_acc);
    CUDA_CHECK(cudaDeviceSynchronize());
    nk::Exl3StickyRouterAccum h_acc{};
    CUDA_CHECK(cudaMemcpy(&h_acc, d_acc, sizeof(h_acc), cudaMemcpyDeviceToHost));
    CHECK(h_acc.sample_count == 1ULL, "accum sample_count=%llu", (unsigned long long)h_acc.sample_count);
    CHECK(h_acc.sum_tokens == static_cast<uint64_t>(eff_T), "accum sum_tokens=%llu", (unsigned long long)h_acc.sum_tokens);
    CHECK(h_acc.sum_unique_experts == static_cast<uint64_t>(eff_T * K), "accum sum_unique=%llu", (unsigned long long)h_acc.sum_unique_experts);
    CHECK(h_acc.sum_active_slots == static_cast<uint64_t>(eff_T * K), "accum active_slots=%llu", (unsigned long long)h_acc.sum_active_slots);
    CHECK(h_acc.sum_nominal_slots == static_cast<uint64_t>(eff_T * K), "accum nominal_slots=%llu", (unsigned long long)h_acc.sum_nominal_slots);
    cudaFree(d_acc);

    // 4e) Reduce safety test on BOTH Nano (`latent_moe_reduce_rmsnorm_kernel` & `_cluster4_kernel`)
    //     and Flash-Next (`fn_launch::moe_csr_reduce` vec8 H=2560 AND scalar H=770)!
    {
        constexpr int D = 768;
        const int n_slots = eff_T * K;
        std::vector<__half> h_exp_out(static_cast<size_t>(n_slots) * D);
        for (int s = 0; s < n_slots; ++s) {
            for (int d = 0; d < D; ++d) h_exp_out[static_cast<size_t>(s) * D + d] = __float2half(0.5f + 0.01f * (s % 7));
        }
        std::vector<float> h_nw(D, 1.0f);
        __half* d_exp_out = nullptr;
        __half* d_y_out   = nullptr;
        float*  d_nw      = nullptr;
        CUDA_CHECK(cudaMalloc(&d_exp_out, h_exp_out.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_y_out,   static_cast<size_t>(T) * D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_nw,      D * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_exp_out, h_exp_out.data(), h_exp_out.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw,      h_nw.data(),      D * sizeof(float),                cudaMemcpyHostToDevice));

        // Base kernel (D=768)
        CUDA_CHECK(cudaMemset(d_y_out, 0xFF, static_cast<size_t>(T) * D * sizeof(__half)));
        nk::latent_moe_reduce_rmsnorm_kernel<__half, __half><<<T, 256>>>(
            d_exp_out, dev.raw_w, dev.tok_slot_map, d_nw, d_y_out, T, K, D, 1e-5f);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> h_y(static_cast<size_t>(T) * D);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y_out, h_y.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < D; ++d) {
                const float v = __half2float(h_y[static_cast<size_t>(t) * D + d]);
                CHECK(std::isfinite(v), "nano reduce base nonfinite at t=%d d=%d", t, d);
                if (t >= eff_T) CHECK(v == 0.0f, "nano reduce base dummy row t=%d d=%d got %g != 0", t, d, v);
                else            CHECK(std::fabs(v - 1.0f) < 1e-2f, "nano reduce base active row t=%d got %g", t, v);
            }
        }

        // Cluster-4 kernel (D=768)
        CUDA_CHECK(cudaMemset(d_y_out, 0xFF, static_cast<size_t>(T) * D * sizeof(__half)));
        nk::latent_moe_reduce_rmsnorm_cluster4_kernel<__half, __half><<<dim3(4, T), 96>>>(
            d_exp_out, dev.raw_w, dev.tok_slot_map, d_nw, d_y_out, T, K, 1e-5f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y_out, h_y.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < D; ++d) {
                const float v = __half2float(h_y[static_cast<size_t>(t) * D + d]);
                CHECK(std::isfinite(v), "nano reduce cluster4 nonfinite at t=%d d=%d", t, d);
                if (t >= eff_T) CHECK(v == 0.0f, "nano reduce cluster4 dummy row t=%d d=%d got %g != 0", t, d, v);
                else            CHECK(std::fabs(v - 1.0f) < 1e-2f, "nano reduce cluster4 active row t=%d got %g", t, v);
            }
        }
        cudaFree(d_exp_out); cudaFree(d_y_out); cudaFree(d_nw);
    }

    // Flash-Next reduce: BOTH vec8 (H=2560, H%8==0) AND non-vec8 (H=770, H%8!=0)
    for (int H_fn : {2560, 770}) {
        const int n_slots = eff_T * K;
        std::vector<__half> h_ydown(static_cast<size_t>(n_slots) * H_fn, __float2half(1.25f));
        __half* d_ydown = nullptr;
        __half* d_ymoe  = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ydown, h_ydown.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_ymoe,  static_cast<size_t>(T) * H_fn * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(d_ydown, h_ydown.data(), h_ydown.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_ymoe, 0xFF, static_cast<size_t>(T) * H_fn * sizeof(__half)));

        optc::fn_launch::moe_csr_reduce(d_ydown, dev.tok_slot_map, dev.raw_w, d_ymoe, T, H_fn, K, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> h_ymoe(static_cast<size_t>(T) * H_fn);
        CUDA_CHECK(cudaMemcpy(h_ymoe.data(), d_ymoe, h_ymoe.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < H_fn; ++d) {
                const float v = __half2float(h_ymoe[static_cast<size_t>(t) * H_fn + d]);
                CHECK(std::isfinite(v), "fn reduce H=%d nonfinite at t=%d d=%d", H_fn, t, d);
                if (t >= eff_T) CHECK(v == 0.0f, "fn reduce H=%d dummy row t=%d d=%d got %g != 0", H_fn, t, d, v);
                else            CHECK(std::fabs(v - 1.25f) < 1e-2f, "fn reduce H=%d active row t=%d got %g", H_fn, t, v);
            }
        }
        cudaFree(d_ydown); cudaFree(d_ymoe);
    }

    dev.free_all();
    std::printf("[PASS] Test 4: d_active_T<T masking, sticky accum, and Nano/Flash-Next reduce slot<0 safety\n");
}

// ============================================================================
// Test 5: NaN / +Inf Fail-Closed Fallback on Both Nano & Flash-Next Routers
// ============================================================================
void test_nan_inf_fail_closed() {
    constexpr int T = 4, E = 512, K = 10;
    RouterBufsDev dev;
    dev.alloc(T, E, K);

    std::vector<float> h_logits(T * E, -2.0f);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < 10; ++j) h_logits[t * E + 20 + j] = 8.0f - 1.0f * j;
    }
    // Inject NaN on row 0, +Inf on row 1, -Inf on row 2, all-NaN on row 3!
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    h_logits[0 * E + 5]   = qnan;
    h_logits[1 * E + 123] = pinf;
    h_logits[2 * E + 400] = -pinf;
    for (int e = 0; e < E; ++e) h_logits[3 * E + e] = qnan;

    CUDA_CHECK(cudaMemcpy(dev.logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dev.biases, 0, E * sizeof(float)));

    // Aggressive pruning that WOULD drop experts if fail-closed did not trigger!
    nk::MoeRouterPrunePod np{0.50f, 0.25f, 3, 1};
    fl::MoeRouterPrunePod fp{0.50f, 0.25f, 3, 1};

    auto verify_fail_closed = [&](const RouterOutHost& r, int n_tok, const char* tag) {
        check_csr_consistency(r, n_tok, E, K, tag);
        for (int t = 0; t < n_tok; ++t) {
            int kept = 0;
            for (int k = 0; k < K; ++k) {
                const int idx = t * K + k;
                CHECK(r.raw_exp[idx] >= 0 && r.raw_exp[idx] < E,
                      "%s t=%d k=%d: expected fail-closed keep, got raw_exp=%d", tag, t, k, r.raw_exp[idx]);
                CHECK(std::isfinite(r.raw_w[idx]), "%s t=%d k=%d: NaN/Inf raw_w!", tag, t, k);
                CHECK(r.tok_slot_map[idx] >= 0, "%s t=%d k=%d: expected valid slot!", tag, t, k);
                ++kept;
            }
            CHECK(kept == K, "%s t=%d: expected k_keep=%d, got %d", tag, t, K, kept);
        }
        for (float w : r.tok_weights) CHECK(std::isfinite(w), "%s: NaN/Inf tok_weight!", tag);
    };

    // 5a) Nano 128T per-tok
    dev.poison_outputs(T);
    nk::nano_router_topk_per_tok_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, true><<<T, 128>>>(
        dev.logits, dev.biases, dev.raw_exp, dev.raw_w, T, E, K, 3.16f, nullptr, np);
    nk::nano_router_csr_compact_small_t_kernel<<<1, 512>>>(
        dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K);
    verify_fail_closed(dev.read_back(T), T, "nano_128t_nan_fail_closed");

    // 5b) Nano 128T t1 (row 0 has NaN)
    dev.poison_outputs(1);
    nk::nano_router_topk_csr_t1_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, true><<<1, 128>>>(
        dev.logits, dev.biases, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, E, K, 3.16f, np);
    verify_fail_closed(dev.read_back(1), 1, "nano_t1_nan_fail_closed");

    // 5c) Flash-Next default cluster-4
    dev.poison_outputs(T);
    nk::nemochonk_router_topk_csr_cluster_kernel<nk::RouterMode::SOFTMAX_TOPK, 4, true><<<4, 512>>>(
        dev.logits, nullptr, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K, 1.0f, nullptr, np);
    verify_fail_closed(dev.read_back(T), T, "fn_cluster4_nan_fail_closed");

    // 5d) Flash-Next fast b2_16
    dev.poison_outputs(T);
    CUDA_CHECK(fl::router_topk_csr_decode_fast_from_logits(
        dev.logits, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map,
        T, E, K, 1.0f, nullptr, nullptr, fp));
    verify_fail_closed(dev.read_back(T), T, "fn_fast_b216_nan_fail_closed");

    // 5e) Flash-Next fast t1
    dev.poison_outputs(1);
    CUDA_CHECK(fl::router_topk_csr_t1_fast_from_logits(
        dev.logits, dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
        dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map,
        E, K, 1.0f, nullptr, fp));
    verify_fail_closed(dev.read_back(1), 1, "fn_fast_t1_nan_fail_closed");

    dev.free_all();
    std::printf("[PASS] Test 5: NaN/Inf fail-closed fallback (0 NaNs, k_keep==K) on Nano & Flash-Next\n");
}

// ============================================================================
// Test 6: `dflash2_candidate_selector_tree_kernel` GPU `dE/dC` Early-Stop Invariants
// ============================================================================
void verify_tree_invariants(const dk::DFlash2TreePlanDevice& p, int anchor_tok, int anchor_pos, const char* tag) {
    CHECK(p.size >= 1 && p.size <= 32, "%s: invalid size=%d", tag, p.size);
    CHECK(p.token_ids[0] == anchor_tok, "%s: root tok mismatch", tag);
    CHECK(p.parent_idx[0] == -1 && p.depth[0] == 0 && p.abs_pos[0] == anchor_pos, "%s: bad root", tag);
    CHECK(p.ancestor_mask[0] == 1u, "%s: bad root anc mask", tag);
    for (int i = 1; i < p.size; ++i) {
        const int par = p.parent_idx[i];
        CHECK(par >= 0 && par < i, "%s: bad parent[%d]=%d", tag, i, par);
        CHECK(p.depth[i] == p.depth[par] + 1, "%s: bad depth[%d]", tag, i);
        CHECK(p.abs_pos[i] == anchor_pos + p.depth[i], "%s: bad abs_pos[%d]", tag, i);
        CHECK(p.ancestor_mask[i] == (p.ancestor_mask[par] | (1u << i)), "%s: bad anc_mask[%d]", tag, i);
    }
    for (int i = p.size; i < 32; ++i) {
        CHECK(p.ancestor_mask[i] == 0u, "%s: dummy node %d has nonzero anc_mask", tag, i);
        CHECK(p.token_ids[i] == anchor_tok, "%s: dummy node %d token != anchor", tag, i);
    }
    CHECK(p.child_offsets[0] == 0 && p.child_offsets[p.size] == p.size - 1, "%s: bad child_offsets", tag);
    std::set<int> visited;
    for (int k = 0; k < p.size; ++k) visited.insert(p.dfs_order[k]);
    CHECK(static_cast<int>(visited.size()) == p.size, "%s: dfs_order does not cover all nodes", tag);
}

void test_dflash2_tree_dedc() {
    constexpr int S = 7, K_sel = 16, R = 256, V = 64, B_verify = 8;
    constexpr int anchor_tok = 7, anchor_pos = 100;

    int32_t* d_anchor_tok = nullptr;
    int32_t* d_anchor_pos = nullptr;
    int32_t* d_cand_ids   = nullptr;
    float*   d_cand_unary = nullptr;
    __nv_bfloat16* d_Z    = nullptr;
    __nv_bfloat16* d_pred = nullptr;
    __nv_bfloat16* d_succ = nullptr;
    dk::DFlash2TreePlanDevice* d_plan = nullptr;
    int32_t* d_block_toks = nullptr;

    CUDA_CHECK(cudaMalloc(&d_anchor_tok, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_anchor_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cand_ids,   S * K_sel * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cand_unary, S * K_sel * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Z,          S * R * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pred,       V * R * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_succ,       V * R * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_plan,       sizeof(dk::DFlash2TreePlanDevice)));
    CUDA_CHECK(cudaMalloc(&d_block_toks, B_verify * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_anchor_tok, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_anchor_pos, &anchor_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
    // Zero bilinear codebooks so candidate probabilities are determined purely by unary logits!
    CUDA_CHECK(cudaMemset(d_Z,    0, S * R * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_pred, 0, V * R * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_succ, 0, V * R * sizeof(__nv_bfloat16)));

    std::vector<int32_t> h_cids(S * K_sel);
    for (int s = 0; s < S; ++s) {
        for (int k = 0; k < K_sel; ++k) h_cids[s * K_sel + k] = (s * 7 + k + 1) % V;
    }
    CUDA_CHECK(cudaMemcpy(d_cand_ids, h_cids.data(), h_cids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Case A: Flat / high-entropy unary logits (all 0.0f -> p_cand = 1/16 = 0.0625)
    std::vector<float> h_flat(S * K_sel, 0.0f);
    CUDA_CHECK(cudaMemcpy(d_cand_unary, h_flat.data(), h_flat.size() * sizeof(float), cudaMemcpyHostToDevice));

    dk::DFlash2TreeDedcParams dedc_off{};
    dk::DFlash2TreeDedcParams dedc_off_ge{B_verify, 3.2f, 0.35f, 1.02f};
    dk::DFlash2TreeDedcParams dedc_on{3, 3.2f, 0.35f, 1.02f};

    dk::DFlash2TreePlanDevice p_off0{}, p_off1{}, p_flat_on{};
    dk::launch_dflash2_candidate_selector_tree_from_topk(
        d_cand_ids, d_cand_unary, d_Z, d_pred, d_succ, d_anchor_tok, d_anchor_pos,
        d_plan, S, K_sel, R, V, B_verify, S, 6, 1.0f, nullptr, d_block_toks, nullptr, dedc_off);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&p_off0, d_plan, sizeof(p_off0), cudaMemcpyDeviceToHost));

    dk::launch_dflash2_candidate_selector_tree_from_topk(
        d_cand_ids, d_cand_unary, d_Z, d_pred, d_succ, d_anchor_tok, d_anchor_pos,
        d_plan, S, K_sel, R, V, B_verify, S, 6, 1.0f, nullptr, d_block_toks, nullptr, dedc_off_ge);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&p_off1, d_plan, sizeof(p_off1), cudaMemcpyDeviceToHost));

    CHECK(p_off0.size == B_verify, "dedc OFF expected size=%d, got %d", B_verify, p_off0.size);
    CHECK(std::memcmp(&p_off0, &p_off1, sizeof(p_off0)) == 0, "dedc OFF (min_nodes=0 vs B_verify) not 0-bit identical!");
    verify_tree_invariants(p_off0, anchor_tok, anchor_pos, "dedc_flat_off");

    dk::launch_dflash2_candidate_selector_tree_from_topk(
        d_cand_ids, d_cand_unary, d_Z, d_pred, d_succ, d_anchor_tok, d_anchor_pos,
        d_plan, S, K_sel, R, V, B_verify, S, 6, 1.0f, nullptr, d_block_toks, nullptr, dedc_on);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&p_flat_on, d_plan, sizeof(p_flat_on), cudaMemcpyDeviceToHost));
    verify_tree_invariants(p_flat_on, anchor_tok, anchor_pos, "dedc_flat_on");
    CHECK(p_flat_on.size >= dedc_on.min_nodes && p_flat_on.size < B_verify,
          "dedc flat expected early stop in [%d, %d), got size=%d", dedc_on.min_nodes, B_verify, p_flat_on.size);

    // Case B: Strongly peaked / high-confidence unary logits (top-1 = +10.0f, rest = 0.0f -> p_top1 ~ 0.9993)
    std::vector<float> h_peaked(S * K_sel, 0.0f);
    for (int s = 0; s < S; ++s) h_peaked[s * K_sel + 0] = 10.0f;
    CUDA_CHECK(cudaMemcpy(d_cand_unary, h_peaked.data(), h_peaked.size() * sizeof(float), cudaMemcpyHostToDevice));

    dk::DFlash2TreePlanDevice p_peak_off{}, p_peak_on{};
    dk::launch_dflash2_candidate_selector_tree_from_topk(
        d_cand_ids, d_cand_unary, d_Z, d_pred, d_succ, d_anchor_tok, d_anchor_pos,
        d_plan, S, K_sel, R, V, B_verify, S, 6, 1.0f, nullptr, d_block_toks, nullptr, dedc_off);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&p_peak_off, d_plan, sizeof(p_peak_off), cudaMemcpyDeviceToHost));

    dk::launch_dflash2_candidate_selector_tree_from_topk(
        d_cand_ids, d_cand_unary, d_Z, d_pred, d_succ, d_anchor_tok, d_anchor_pos,
        d_plan, S, K_sel, R, V, B_verify, S, 6, 1.0f, nullptr, d_block_toks, nullptr, dedc_on);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&p_peak_on, d_plan, sizeof(p_peak_on), cudaMemcpyDeviceToHost));

    verify_tree_invariants(p_peak_on, anchor_tok, anchor_pos, "dedc_peaked_on");
    CHECK(p_peak_on.size == B_verify, "dedc peaked expected full size=%d, got %d", B_verify, p_peak_on.size);
    CHECK(std::memcmp(&p_peak_off, &p_peak_on, sizeof(p_peak_off)) == 0,
          "dedc peaked tree should match baseline bit-for-bit!");

    cudaFree(d_anchor_tok); cudaFree(d_anchor_pos); cudaFree(d_cand_ids); cudaFree(d_cand_unary);
    cudaFree(d_Z); cudaFree(d_pred); cudaFree(d_succ); cudaFree(d_plan); cudaFree(d_block_toks);
    std::printf("[PASS] Test 6: dflash2 tree dE/dC early-stop (flat sz=%d/%d, peaked sz=%d/%d, OFF 0-bit exact)\n",
                p_flat_on.size, B_verify, p_peak_on.size, B_verify);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test_baseline_bit_exact();
    test_nano_ds3_bias_inversion();
    test_flash_next_softmax_pruning();
    test_active_t_masking_and_reduce_safety();
    test_nan_inf_fail_closed();
    test_dflash2_tree_dedc();
    std::printf("[ALL PASS] test_b80_exl3_moe_coalescing\n");
    return 0;
}
