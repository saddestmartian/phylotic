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

// ============================================================================
// Test 7 (B8-0 P0 Regression): Nano Tree-Verify `kv_slot` Scatter Protection
//   Dummy rows `i >= eff_T` have `kv_slot[i] == apos` (same as root node 0!).
//   ALL Nano DSA + NoPE MQA + Cold-KV scatter kernels MUST skip `t >= eff_T`
//   so dummy rows NEVER overwrite root slot `apos`!
// ============================================================================
void test_nano_tree_kv_slot_scatter_protection() {
    constexpr int T = 8, eff_T = 3, apos = 17;
    constexpr int page_sz = 512, D_kv = 256, D_idx = 128;

    std::vector<int32_t> h_pt = {0};
    std::vector<int32_t> h_pos(T);
    for (int i = 0; i < eff_T; ++i) h_pos[i] = apos + i;
    for (int i = eff_T; i < T; ++i) h_pos[i] = apos; // Exact DFlash2TreePlanDevice dummy aliasing!

    int32_t *d_pt = nullptr, *d_pos = nullptr, *d_act_T = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pt,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos,   T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_act_T, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_pt,    h_pt.data(),  sizeof(int32_t),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos,   h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_act_T, &eff_T,       sizeof(int32_t),     cudaMemcpyHostToDevice));

    // Root row 0 has distinct positive pattern; dummy rows 3..7 have opposite large-negative pattern!
    // If ANY dummy row writes to slot `apos`, root slot `apos` becomes negative and fails immediately!
    std::vector<__half> h_K(T * D_kv), h_V(T * D_kv), h_kraw(T * D_idx);
    for (int t = 0; t < T; ++t) {
        const float sgn = (t < eff_T) ? 1.0f : -1.0f;
        for (int d = 0; d < D_kv; ++d) {
            const float kv = sgn * (0.5f + 0.01f * static_cast<float>(d % 16) + 0.25f * t);
            const float vv = sgn * (0.75f + 0.01f * static_cast<float>((d + 3) % 16) + 0.25f * t);
            h_K[t * D_kv + d] = __float2half(kv);
            h_V[t * D_kv + d] = __float2half(vv);
        }
        for (int d = 0; d < D_idx; ++d) {
            // Non-constant vector so LayerNorm preserves sign on d >= 64 (+1 vs -1)!
            const float base = (d < 64) ? -1.0f : 1.0f;
            h_kraw[t * D_idx + d] = __float2half(sgn * base * (1.0f + 0.02f * t));
        }
    }
    std::vector<float> h_nw(D_idx, 1.0f), h_nb(D_idx, 0.0f);

    __half *d_K = nullptr, *d_V = nullptr, *d_kraw = nullptr;
    float  *d_nw = nullptr, *d_nb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_K,    h_K.size()    * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_V,    h_V.size()    * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_kraw, h_kraw.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_nw,   D_idx * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nb,   D_idx * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_K,    h_K.data(),    h_K.size()    * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V,    h_V.data(),    h_V.size()    * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kraw, h_kraw.data(), h_kraw.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw,   h_nw.data(),   D_idx * sizeof(float),          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nb,   h_nb.data(),   D_idx * sizeof(float),          cudaMemcpyHostToDevice));

    // 7a) DSA FP16 scatter (`dsa_knorm_scatter`)
    {
        __half* d_kidx = nullptr;
        CUDA_CHECK(cudaMalloc(&d_kidx, page_sz * D_idx * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_kidx, 0, page_sz * D_idx * sizeof(__half)));
        nk::dsa_knorm_scatter<__half>(d_kraw, d_nw, d_nb, d_kidx, d_pt, d_pos, T, 1e-6f, nullptr, d_act_T);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> h_root(D_idx);
        CUDA_CHECK(cudaMemcpy(h_root.data(), d_kidx + apos * D_idx, D_idx * sizeof(__half), cudaMemcpyDeviceToHost));
        CHECK(__half2float(h_root[0]) < -0.5f && __half2float(h_root[127]) > 0.5f,
              "dsa_knorm_scatter: dummy row overwrote root slot apos! (d0=%g, d127=%g)",
              __half2float(h_root[0]), __half2float(h_root[127]));
        cudaFree(d_kidx);
    }

    // 7b) DSA FP8 scatter (`dsa_k_ln_quant_scatter_fp8`) — compare root slot vs exact T=eff_T baseline!
    {
        uint8_t *d_kfp8_ref = nullptr, *d_ksc_ref = nullptr, *d_kfp8_tst = nullptr, *d_ksc_tst = nullptr;
        CUDA_CHECK(cudaMalloc(&d_kfp8_ref, page_sz * D_idx));
        CUDA_CHECK(cudaMalloc(&d_ksc_ref,  page_sz));
        CUDA_CHECK(cudaMalloc(&d_kfp8_tst, page_sz * D_idx));
        CUDA_CHECK(cudaMalloc(&d_ksc_tst,  page_sz));
        CUDA_CHECK(cudaMemset(d_kfp8_ref, 0, page_sz * D_idx));
        CUDA_CHECK(cudaMemset(d_ksc_ref,  0, page_sz));
        CUDA_CHECK(cudaMemset(d_kfp8_tst, 0, page_sz * D_idx));
        CUDA_CHECK(cudaMemset(d_ksc_tst,  0, page_sz));
        nk::dsa_k_ln_quant_scatter_fp8<__half>(d_kraw, d_nw, d_nb, d_kfp8_ref, d_ksc_ref, d_pt, d_pos, eff_T, 1e-6f, nullptr, nullptr);
        nk::dsa_k_ln_quant_scatter_fp8<__half>(d_kraw, d_nw, d_nb, d_kfp8_tst, d_ksc_tst, d_pt, d_pos, T,     1e-6f, nullptr, d_act_T);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> r_fp8(eff_T * D_idx), t_fp8(eff_T * D_idx), r_sc(eff_T), t_sc(eff_T);
        CUDA_CHECK(cudaMemcpy(r_fp8.data(), d_kfp8_ref + apos * D_idx, r_fp8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(t_fp8.data(), d_kfp8_tst + apos * D_idx, t_fp8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r_sc.data(),  d_ksc_ref  + apos,         r_sc.size(),  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(t_sc.data(),  d_ksc_tst  + apos,         t_sc.size(),  cudaMemcpyDeviceToHost));
        CHECK(r_fp8 == t_fp8 && r_sc == t_sc, "dsa_k_ln_quant_scatter_fp8: root/active KV mismatch vs T=eff_T baseline!");
        cudaFree(d_kfp8_ref); cudaFree(d_ksc_ref); cudaFree(d_kfp8_tst); cudaFree(d_ksc_tst);
    }

    // 7c) NoPE MQA FP16 + K8V8 scatter (`nope_mqa_kv_scatter`)
    {
        __half *d_Kf_ref = nullptr, *d_Vf_ref = nullptr, *d_Kf_tst = nullptr, *d_Vf_tst = nullptr;
        int8_t *d_Ki_ref = nullptr, *d_Vi_ref = nullptr, *d_Ki_tst = nullptr, *d_Vi_tst = nullptr;
        float  *d_Ks_ref = nullptr, *d_Vs_ref = nullptr, *d_Ks_tst = nullptr, *d_Vs_tst = nullptr;
        CUDA_CHECK(cudaMalloc(&d_Kf_ref, page_sz * D_kv * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_Vf_ref, page_sz * D_kv * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_Kf_tst, page_sz * D_kv * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_Vf_tst, page_sz * D_kv * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_Ki_ref, page_sz * D_kv));
        CUDA_CHECK(cudaMalloc(&d_Vi_ref, page_sz * D_kv));
        CUDA_CHECK(cudaMalloc(&d_Ki_tst, page_sz * D_kv));
        CUDA_CHECK(cudaMalloc(&d_Vi_tst, page_sz * D_kv));
        CUDA_CHECK(cudaMalloc(&d_Ks_ref, page_sz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Vs_ref, page_sz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Ks_tst, page_sz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Vs_tst, page_sz * sizeof(float)));
        nk::nope_mqa_kv_scatter<__half>(d_K, d_V, d_Kf_ref, d_Vf_ref, d_Ki_ref, d_Vi_ref, d_Ks_ref, d_Vs_ref, d_pt, d_pos, eff_T, nullptr, nullptr);
        nk::nope_mqa_kv_scatter<__half>(d_K, d_V, d_Kf_tst, d_Vf_tst, d_Ki_tst, d_Vi_tst, d_Ks_tst, d_Vs_tst, d_pt, d_pos, T,     nullptr, d_act_T);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> rk(eff_T * D_kv), tk(eff_T * D_kv);
        std::vector<int8_t> rki(eff_T * D_kv), tki(eff_T * D_kv);
        std::vector<float>  rks(eff_T), tks(eff_T);
        CUDA_CHECK(cudaMemcpy(rk.data(),  d_Kf_ref + apos * D_kv, rk.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tk.data(),  d_Kf_tst + apos * D_kv, tk.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(rki.data(), d_Ki_ref + apos * D_kv, rki.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tki.data(), d_Ki_tst + apos * D_kv, tki.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(rks.data(), d_Ks_ref + apos, rks.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tks.data(), d_Ks_tst + apos, tks.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(rk.data(), tk.data(), rk.size() * sizeof(__half)) == 0 && rki == tki && rks == tks,
              "nope_mqa_kv_scatter (FP16+K8V8): dummy row overwrote root slot apos!");
        CHECK(__half2float(tk[0]) > 0.0f && tki[0] > 0, "nope_mqa_kv_scatter: root value sanity");
        cudaFree(d_Kf_ref); cudaFree(d_Vf_ref); cudaFree(d_Kf_tst); cudaFree(d_Vf_tst);
        cudaFree(d_Ki_ref); cudaFree(d_Vi_ref); cudaFree(d_Ki_tst); cudaFree(d_Vi_tst);
        cudaFree(d_Ks_ref); cudaFree(d_Vs_ref); cudaFree(d_Ks_tst); cudaFree(d_Vs_tst);
    }

    // 7d) NoPE MQA K4V4, NVFP4, K6V4, DEFECT, and Cold8 (K8V8 + K4V4) scatters
    auto check_u8_scatter = [&](const char* name, int k_bpt, int v_bpt, auto launch_fn) {
        uint8_t *dk0 = nullptr, *dv0 = nullptr, *dk1 = nullptr, *dv1 = nullptr;
        float   *sk0 = nullptr, *sv0 = nullptr, *sk1 = nullptr, *sv1 = nullptr;
        CUDA_CHECK(cudaMalloc(&dk0, page_sz * k_bpt)); CUDA_CHECK(cudaMalloc(&dv0, page_sz * v_bpt));
        CUDA_CHECK(cudaMalloc(&dk1, page_sz * k_bpt)); CUDA_CHECK(cudaMalloc(&dv1, page_sz * v_bpt));
        CUDA_CHECK(cudaMalloc(&sk0, page_sz * sizeof(float))); CUDA_CHECK(cudaMalloc(&sv0, page_sz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&sk1, page_sz * sizeof(float))); CUDA_CHECK(cudaMalloc(&sv1, page_sz * sizeof(float)));
        CUDA_CHECK(cudaMemset(dk0, 0, page_sz * k_bpt)); CUDA_CHECK(cudaMemset(dv0, 0, page_sz * v_bpt));
        CUDA_CHECK(cudaMemset(dk1, 0, page_sz * k_bpt)); CUDA_CHECK(cudaMemset(dv1, 0, page_sz * v_bpt));
        launch_fn(dk0, dv0, sk0, sv0, eff_T, nullptr);
        launch_fn(dk1, dv1, sk1, sv1, T,     d_act_T);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> hk0(eff_T * k_bpt), hk1(eff_T * k_bpt), hv0(eff_T * v_bpt), hv1(eff_T * v_bpt);
        std::vector<float>   hs0(eff_T), hs1(eff_T);
        CUDA_CHECK(cudaMemcpy(hk0.data(), dk0 + apos * k_bpt, hk0.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hk1.data(), dk1 + apos * k_bpt, hk1.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv0.data(), dv0 + apos * v_bpt, hv0.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv1.data(), dv1 + apos * v_bpt, hv1.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hs0.data(), sk0 + apos, hs0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hs1.data(), sk1 + apos, hs1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(hk0 == hk1 && hv0 == hv1 && hs0 == hs1, "%s: dummy row overwrote root slot apos!", name);
        cudaFree(dk0); cudaFree(dv0); cudaFree(dk1); cudaFree(dv1);
        cudaFree(sk0); cudaFree(sv0); cudaFree(sk1); cudaFree(sv1);
    };
    check_u8_scatter("nope_mqa_kv_scatter_k4v4", 128, 128, [&](uint8_t* dk, uint8_t* dv, float* sk, float* sv, int n, const int32_t* act) {
        nk::nope_mqa_kv_scatter_k4v4<__half>(d_K, d_V, dk, dv, sk, sv, d_pt, d_pos, n, nullptr, act);
    });
    check_u8_scatter("nope_mqa_kv_scatter_nvfp4", 144, 144, [&](uint8_t* dk, uint8_t* dv, float* sk, float* sv, int n, const int32_t* act) {
        nk::nope_mqa_kv_scatter_nvfp4<__half>(d_K, d_V, dk, dv, sk, sv, d_pt, d_pos, n, nullptr, act);
    });
    check_u8_scatter("nope_mqa_kv_scatter_k6v4", 192, 128, [&](uint8_t* dk, uint8_t* dv, float* sk, float* sv, int n, const int32_t* act) {
        nk::nope_mqa_kv_scatter_k6v4<__half>(d_K, d_V, dk, dv, sk, sv, d_pt, d_pos, n, nullptr, act);
    });
    check_u8_scatter("nope_mqa_kv_scatter_defect", 64, 64, [&](uint8_t* dk, uint8_t* dv, float* sk, float* sv, int n, const int32_t* act) {
        nk::nope_mqa_kv_scatter_defect<__half>(d_K, d_V, dk, dv, sk, sv, d_pt, d_pos, n, nullptr, nullptr, act);
    });

    // Cold8 linear scatter (K8V8 & K4V4)
    for (bool is_k4 : {false, true}) {
        const size_t blk_b = is_k4 ? 2048ULL : 4096ULL;
        constexpr int n_blks = 8;
        uint8_t *d_kv0 = nullptr, *d_kv1 = nullptr;
        float   *d_sc0 = nullptr, *d_sc1 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_kv0, n_blks * blk_b)); CUDA_CHECK(cudaMalloc(&d_kv1, n_blks * blk_b));
        CUDA_CHECK(cudaMalloc(&d_sc0, n_blks * 16 * sizeof(float))); CUDA_CHECK(cudaMalloc(&d_sc1, n_blks * 16 * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_kv0, 0, n_blks * blk_b)); CUDA_CHECK(cudaMemset(d_kv1, 0, n_blks * blk_b));
        CUDA_CHECK(cudaMemset(d_sc0, 0, n_blks * 16 * sizeof(float))); CUDA_CHECK(cudaMemset(d_sc1, 0, n_blks * 16 * sizeof(float)));
        if (is_k4) {
            nk::nope_mqa_kv_scatter_cold8<true, __half>(d_K, d_V, d_kv0, d_sc0, nullptr, d_pos, eff_T, nullptr, nullptr);
            nk::nope_mqa_kv_scatter_cold8<true, __half>(d_K, d_V, d_kv1, d_sc1, nullptr, d_pos, T,     nullptr, d_act_T);
        } else {
            nk::nope_mqa_kv_scatter_cold8<false, __half>(d_K, d_V, d_kv0, d_sc0, nullptr, d_pos, eff_T, nullptr, nullptr);
            nk::nope_mqa_kv_scatter_cold8<false, __half>(d_K, d_V, d_kv1, d_sc1, nullptr, d_pos, T,     nullptr, d_act_T);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> h0(n_blks * blk_b), h1(n_blks * blk_b);
        std::vector<float>   s0(n_blks * 16), s1(n_blks * 16);
        CUDA_CHECK(cudaMemcpy(h0.data(), d_kv0, h0.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h1.data(), d_kv1, h1.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s0.data(), d_sc0, s0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s1.data(), d_sc1, s1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(h0 == h1 && s0 == s1, "nope_mqa_kv_scatter_cold8 (is_k4=%d): dummy row overwrote root slot apos!", is_k4 ? 1 : 0);
        cudaFree(d_kv0); cudaFree(d_kv1); cudaFree(d_sc0); cudaFree(d_sc1);
    }

    cudaFree(d_pt); cudaFree(d_pos); cudaFree(d_act_T);
    cudaFree(d_K); cudaFree(d_V); cudaFree(d_kraw); cudaFree(d_nw); cudaFree(d_nb);
    std::printf("[PASS] Test 7: Nano tree-verify kv_slot scatter protection (all 8 DSA/MQA/Cold8 variants, 0-bit root overwrite!)\n");
}

// ============================================================================
// Test 8 (B8-0 Edge Regressions): `d_active_T` clamping & `eff_T==1` w/ `min_t=2`,
//         `T > 16` prefill `d_active_T` masking, and `K=1` / `min_k == K`
// ============================================================================
void test_edge_cases_active_t_and_k_bounds() {
    constexpr int E = 512, K = 10;
    RouterBufsDev dev;
    dev.alloc(24, E, K);

    std::vector<float> h_logits(24 * E, -20.0f);
    for (int t = 0; t < 24; ++t) {
        for (int k = 0; k < K; ++k) {
            h_logits[t * E + (t * K + k) % E] = 8.0f - 1.5f * k;
        }
    }
    CUDA_CHECK(cudaMemcpy(dev.logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dev.biases, 0, E * sizeof(float)));

    // 8a) `d_active_T == 1` with `min_t = 2` on T = 8: row 0 MUST NOT prune (keeps all K=10), rows 1..7 masked!
    {
        const int T = 8, act = 1;
        CUDA_CHECK(cudaMemcpy(dev.d_active_T, &act, sizeof(int32_t), cudaMemcpyHostToDevice));
        nk::MoeRouterPrunePod p_min_t2{0.50f, 0.25f, 2, 2}; // aggressive pruning, but min_t=2!
        dev.poison_outputs(T);
        nk::nano_router_topk_per_tok_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, true><<<T, 128>>>(
            dev.logits, dev.biases, dev.raw_exp, dev.raw_w, T, E, K, 3.16f, dev.d_active_T, p_min_t2);
        nk::nano_router_csr_compact_small_t_kernel<<<1, 512>>>(
            dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
            dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K);
        const auto r = dev.read_back(T);
        check_csr_consistency(r, T, E, K, "active_T_1_min_t2");
        CHECK(r.U_active == K, "eff_T==1 with min_t=2 must keep all K=%d experts (got U=%d)", K, r.U_active);
        for (int k = 0; k < K; ++k) CHECK(r.raw_exp[k] >= 0, "row 0 must not prune when eff_T=1 < min_t=2");
        for (int i = K; i < T * K; ++i) CHECK(r.raw_exp[i] == -1 && r.tok_slot_map[i] == -1, "rows >=1 must be masked");
    }

    // 8b) `d_active_T <= 0` clamps to 1; `d_active_T > T` clamps to T!
    for (int raw_act : {0, -5, 99}) {
        const int T = 8;
        const int expected_eff = (raw_act < 1) ? 1 : ((raw_act > T) ? T : raw_act);
        CUDA_CHECK(cudaMemcpy(dev.d_active_T, &raw_act, sizeof(int32_t), cudaMemcpyHostToDevice));
        dev.poison_outputs(T);
        nk::nano_router_topk_per_tok_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, false><<<T, 128>>>(
            dev.logits, dev.biases, dev.raw_exp, dev.raw_w, T, E, K, 3.16f, dev.d_active_T);
        nk::nano_router_csr_compact_small_t_kernel<<<1, 512>>>(
            dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
            dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K);
        const auto r = dev.read_back(T);
        check_csr_consistency(r, T, E, K, "active_T_clamp");
        CHECK(r.tok_offsets[r.U_active] == expected_eff * K,
              "d_active_T=%d clamp expected %d active slots, got %d", raw_act, expected_eff * K, r.tok_offsets[r.U_active]);
    }

    // 8c) `T = 24 > 16` prefill router with `d_active_T = 6` (P1 #3 fix!)
    {
        constexpr int T = 24, eff_T = 6;
        CUDA_CHECK(cudaMemcpy(dev.d_active_T, &eff_T, sizeof(int32_t), cudaMemcpyHostToDevice));
        int32_t* d_cursor = nullptr;
        CUDA_CHECK(cudaMalloc(&d_cursor, E * sizeof(int32_t)));
        dev.poison_outputs(T);
        nk::nemochonk_router_topk_prefill_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, false><<<(T + 7) / 8, 256>>>(
            dev.logits, dev.biases, dev.raw_exp, dev.raw_w, nullptr, T, E, K, 3.16f, dev.d_active_T);
        nk::nemochonk_router_csr_hist_scan_kernel<<<1, 512>>>(
            dev.raw_exp, dev.d_U_active, dev.active_exp, dev.tok_offsets, d_cursor, T * K, E);
        nk::nemochonk_router_csr_scatter_kernel<<<(T * K + 255) / 256, 256>>>(
            dev.raw_exp, dev.raw_w, d_cursor, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T * K, K);
        const auto r = dev.read_back(T);
        check_csr_consistency(r, T, E, K, "prefill_t24_active_T6");
        CHECK(r.tok_offsets[r.U_active] == eff_T * K,
              "prefill T=24 d_active_T=6 expected %d slots, got %d", eff_T * K, r.tok_offsets[r.U_active]);
        for (int t = eff_T; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                CHECK(r.raw_exp[t * K + k] == -1 && r.tok_slot_map[t * K + k] == -1,
                      "prefill T=24 dummy row t=%d k=%d not masked", t, k);
            }
        }
        cudaFree(d_cursor);
    }

    // 8d) `K=1` and `min_k == K` (must never prune, keep all K with exact renorm!)
    {
        nk::MoeRouterPrunePod p_k1{0.50f, 0.25f, 1, 1};
        CHECK(!p_k1.active_for(4, 1), "K=1 must disable pruning");
        nk::MoeRouterPrunePod p_mink_eq{0.50f, 0.25f, K, 1};
        CHECK(!p_mink_eq.active_for(4, K), "min_k == K must disable pruning");

        // Launch K=1 through Nano per-tok 128T and K=10 with min_k=K through PRUNE_EN=true
        const int T = 4;
        dev.poison_outputs(T);
        nk::nano_router_topk_per_tok_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, true><<<T, 128>>>(
            dev.logits, dev.biases, dev.raw_exp, dev.raw_w, T, E, K, 3.16f, nullptr, p_mink_eq);
        nk::nano_router_csr_compact_small_t_kernel<<<1, 512>>>(
            dev.raw_exp, dev.raw_w, dev.d_U_active, dev.active_exp,
            dev.tok_offsets, dev.tok_ids, dev.tok_weights, dev.tok_slot_map, T, E, K);
        const auto r_eq = dev.read_back(T);
        check_csr_consistency(r_eq, T, E, K, "min_k_eq_K");
        CHECK(r_eq.tok_offsets[r_eq.U_active] == T * K, "min_k == K must keep all T*K slots");

        RouterBufsDev dev1;
        dev1.alloc(T, E, 1);
        CUDA_CHECK(cudaMemcpy(dev1.logits, h_logits.data(), T * E * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dev1.biases, 0, E * sizeof(float)));
        dev1.poison_outputs(T);
        nk::nano_router_topk_per_tok_128t_kernel<nk::RouterMode::DS3_SIGMOID_SCORE_BIAS, true><<<T, 128>>>(
            dev1.logits, dev1.biases, dev1.raw_exp, dev1.raw_w, T, E, 1, 3.16f, nullptr, p_k1);
        nk::nano_router_csr_compact_small_t_kernel<<<1, 512>>>(
            dev1.raw_exp, dev1.raw_w, dev1.d_U_active, dev1.active_exp,
            dev1.tok_offsets, dev1.tok_ids, dev1.tok_weights, dev1.tok_slot_map, T, E, 1);
        const auto r_k1 = dev1.read_back(T);
        check_csr_consistency(r_k1, T, E, 1, "K_eq_1");
        CHECK(r_k1.tok_offsets[r_k1.U_active] == T, "K=1 must keep all T slots");
        dev1.free_all();
    }

    dev.free_all();
    std::printf("[PASS] Test 8: d_active_T==1/<=0/>T clamping, T=24 prefill d_active_T, K=1 & min_k==K\n");
}

// ============================================================================
// Test 9: Wave F5-D2 `moe_csr_reduce_active` (`d_active_T = eff_T < T`) Exact Active-Row Parity
// ============================================================================
void test_wave_f5_moe_csr_reduce_active_parity() {
    constexpr int T     = 8;
    constexpr int eff_T = 4;
    constexpr int H     = 2560;
    constexpr int K     = 10;
    uint32_t rng = 0xF5D2B801u;

    std::vector<__half>  h_down(static_cast<size_t>(T * K) * H);
    std::vector<int32_t> h_smap(T * K);
    std::vector<float>   h_rw(T * K);
    for (auto& v : h_down) {
        const float f = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
        v = __float2half_rn(f);
    }
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            h_smap[t * K + k] = (t < eff_T) ? (t * K + k) : -1;
            h_rw[t * K + k]   = (t < eff_T) ? (0.05f + 0.02f * static_cast<float>(k)) : 0.0f;
        }
    }

    __half*  d_down = nullptr;
    int32_t* d_smap = nullptr;
    float*   d_rw   = nullptr;
    __half*  d_y0   = nullptr;
    __half*  d_y1   = nullptr;
    int32_t* d_eff  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_smap, h_smap.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rw,   h_rw.size()   * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y0,   static_cast<size_t>(T) * H * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_y1,   static_cast<size_t>(T) * H * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_eff,  sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_smap, h_smap.data(), h_smap.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rw,   h_rw.data(),   h_rw.size()   * sizeof(float),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eff,  &eff_T,        sizeof(int32_t),                 cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y0,   0,             static_cast<size_t>(T) * H * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_y1,   0x5A,          static_cast<size_t>(T) * H * sizeof(__half)));

    fl::moe_csr_reduce(d_down, d_smap, d_rw, d_y0, T, H, K, nullptr);
    fl::moe_csr_reduce_active(d_down, d_smap, d_rw, d_y1, T, H, K, d_eff, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__half> y0(static_cast<size_t>(T) * H), y1(static_cast<size_t>(T) * H);
    CUDA_CHECK(cudaMemcpy(y0.data(), d_y0, y0.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y1.data(), d_y1, y1.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    size_t diffs = 0;
    for (size_t i = 0; i < static_cast<size_t>(eff_T) * H; ++i) {
        if (__half_as_ushort(y0[i]) != __half_as_ushort(y1[i])) ++diffs;
    }
    CHECK(diffs == 0, "moe_csr_reduce_active active-row mismatch (%zu diffs)!", diffs);

    cudaFree(d_down); cudaFree(d_smap); cudaFree(d_rw);
    cudaFree(d_y0);   cudaFree(d_y1);   cudaFree(d_eff);
    std::printf("[PASS] Test 9: Wave F5-D2 moe_csr_reduce_active (eff_T=%d/%d) 0-bit active-row parity\n", eff_T, T);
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
    test_nano_tree_kv_slot_scatter_protection();
    test_edge_cases_active_t_and_k_bounds();
    test_wave_f5_moe_csr_reduce_active_parity();
    std::printf("[ALL PASS] test_b80_exl3_moe_coalescing\n");
    return 0;
}
