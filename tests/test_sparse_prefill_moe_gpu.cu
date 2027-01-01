// Fast (<1s) GPU unit tests for Prefill-Only Adaptive Sparse-MoE kernels:
//   1) `sparse_pp_reduce_gdn_beta_kernel`: multi-sub-chunk reduction, bulk-range sum, NaN/Inf fail-closed
//   2) `nemochonk_router_topk_prefill_sparse_kernel<SOFTMAX_TOPK>`:
//      - Sink/tail bit-exactness vs dense `nemochonk_router_topk_prefill_kernel<SOFTMAX_TOPK, false>`
//      - Mode 1 (uniform), Mode 2 (router_conc), Mode 3 (gdn_beta relative & absolute), Mode 4 (hybrid)
//      - Exact `-1` sentinels, renormalized weight sum == 1.0, NaN beta_score fail-closed to full K
//   3) `sparse_pp_stats_accum_kernel` + CSR hist/scatter exactness with pruned `-1` slots

#include "optc/tier_c_codesign.hpp"
#include "nemochonk_ops.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

#define CK_CUDA(call)                                                                              \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(err__));                                               \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

void test_reduce_gdn_beta_and_nan_fail_closed() {
    constexpr int T = 64;
    constexpr int Hv = 48;
    constexpr int bulk_beg = 8;
    constexpr int bulk_end = 56;
    constexpr int nan_tok = 20;
    constexpr int inf_tok = 35;

    std::vector<float> h_beta(static_cast<size_t>(T) * Hv);
    std::vector<float> ref_score(T, 0.0f);
    double ref_sum = 0.0;

    for (int t = 0; t < T; ++t) {
        double s = 0.0;
        for (int h = 0; h < Hv; ++h) {
            const float v = 0.10f + 0.01f * static_cast<float>(t % 25) + 0.002f * static_cast<float>(h);
            h_beta[static_cast<size_t>(t) * Hv + h] = v;
            s += v;
        }
        ref_score[t] = static_cast<float>(s / Hv);
    }
    h_beta[static_cast<size_t>(nan_tok) * Hv + 7]  = std::numeric_limits<float>::quiet_NaN();
    h_beta[static_cast<size_t>(inf_tok) * Hv + 13] = std::numeric_limits<float>::infinity();
    for (int t = bulk_beg; t < bulk_end; ++t) {
        if (t != nan_tok && t != inf_tok) ref_sum += ref_score[t];
    }

    float *d_beta = nullptr, *d_score = nullptr, *d_sum = nullptr;
    CK_CUDA(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_score, T * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_sum, sizeof(float)));
    CK_CUDA(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Launch in 2 sub-chunks (32 + 32) matching Flash-Next sub-chunked GDN execution
    optc::tier_c::launch_sparse_pp_reduce_gdn_beta(d_beta, d_score, d_sum, 32, Hv, 0, bulk_beg, bulk_end, true, nullptr);
    optc::tier_c::launch_sparse_pp_reduce_gdn_beta(d_beta + 32 * Hv, d_score, d_sum, 32, Hv, 32, bulk_beg, bulk_end, false, nullptr);
    CK_CUDA(cudaDeviceSynchronize());

    std::vector<float> got_score(T, 0.0f);
    float got_sum = 0.0f;
    CK_CUDA(cudaMemcpy(got_score.data(), d_score, T * sizeof(float), cudaMemcpyDeviceToHost));
    CK_CUDA(cudaMemcpy(&got_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));

    for (int t = 0; t < T; ++t) {
        if (t == nan_tok || t == inf_tok) {
            CHECK(std::isnan(got_score[t]), "NaN/Inf head must produce NaN beta_score (fail closed)");
        } else {
            CHECK(std::fabs(got_score[t] - ref_score[t]) < 1e-5f, "beta_score mean matches CPU");
        }
    }
    CHECK(std::fabs(got_sum - static_cast<float>(ref_sum)) < 1e-3f, "multi-sub-chunk beta_sum matches finite bulk sum");

    CK_CUDA(cudaFree(d_beta));
    CK_CUDA(cudaFree(d_score));
    CK_CUDA(cudaFree(d_sum));
}

void test_router_sparse_prefill_modes_and_csr() {
    using namespace optc::kernels::nemochonk;
    constexpr int T = 48;
    constexpr int E = 512;
    constexpr int K = 10;
    constexpr int k_low = 4;
    constexpr int bulk_beg = 8;
    constexpr int bulk_end = 40;

    std::vector<float> h_logits(static_cast<size_t>(T) * E);
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < E; ++e) {
            // Deterministic varied logits; tokens with (t % 2 == 0) have sharp top-4 concentration,
            // odd tokens have flatter top-10 spread so router_conc distinguishes them!
            float base = -4.0f + 0.001f * static_cast<float>((t * 37 + e * 13) % 512);
            const int rank = (e + t * 7) % E;
            if (t % 2 == 0) {
                if (rank < 4) base = 5.0f - 0.1f * static_cast<float>(rank);
                else if (rank < 10) base = 1.0f - 0.05f * static_cast<float>(rank);
            } else {
                if (rank < 10) base = 3.0f - 0.02f * static_cast<float>(rank);
            }
            h_logits[static_cast<size_t>(t) * E + e] = base;
        }
    }

    // Beta scores: even bulk tokens low (0.20), odd bulk tokens high (0.80), token 22 NaN (must fail closed!)
    std::vector<float> h_bscore(T, 0.50f);
    float bsum = 0.0f;
    for (int t = bulk_beg; t < bulk_end; ++t) {
        if (t == 22) {
            h_bscore[t] = std::numeric_limits<float>::quiet_NaN();
        } else {
            h_bscore[t] = (t % 2 == 0) ? 0.20f : 0.80f;
            bsum += h_bscore[t];
        }
    }

    float *d_logits = nullptr, *d_bscore = nullptr, *d_bsum = nullptr;
    int32_t *d_raw_e_dense = nullptr, *d_raw_e = nullptr;
    float *d_raw_w_dense = nullptr, *d_raw_w = nullptr;
    int32_t *d_U = nullptr, *d_act_e = nullptr, *d_off = nullptr, *d_cur = nullptr;
    int32_t *d_tids = nullptr, *d_smap = nullptr;
    float *d_tw = nullptr;
    optc::tier_c::SparsePrefillStatsAccum* d_stats = nullptr;

    CK_CUDA(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_bscore, T * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_bsum, sizeof(float)));
    CK_CUDA(cudaMalloc(&d_raw_e_dense, T * K * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_raw_w_dense, T * K * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_raw_e, T * K * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_raw_w, T * K * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_U, sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_act_e, E * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_off, (E + 1) * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_cur, E * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_tids, T * K * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_tw, T * K * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_smap, T * K * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_stats, sizeof(optc::tier_c::SparsePrefillStatsAccum)));

    CK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_bscore, h_bscore.data(), T * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_bsum, &bsum, sizeof(float), cudaMemcpyHostToDevice));

    // Reference dense prefill kernel
    const int g_topk = (T + 7) / 8;
    nemochonk_router_topk_prefill_kernel<RouterMode::SOFTMAX_TOPK, false><<<g_topk, 256>>>(
        d_logits, nullptr, d_raw_e_dense, d_raw_w_dense, nullptr, T, E, K, 1.0f, nullptr, {});
    CK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> ref_e(T * K);
    std::vector<float> ref_w(T * K);
    CK_CUDA(cudaMemcpy(ref_e.data(), d_raw_e_dense, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK_CUDA(cudaMemcpy(ref_w.data(), d_raw_w_dense, T * K * sizeof(float), cudaMemcpyDeviceToHost));

    auto run_mode = [&](int mode, float tau, float beta_tau) {
        SparsePrefillMoePod sp{};
        sp.mode         = mode;
        sp.k_low        = k_low;
        sp.tau          = tau;
        sp.beta_tau     = beta_tau;
        sp.bulk_beg     = bulk_beg;
        sp.bulk_end     = bulk_end;
        sp.inv_bulk_len = 1.0f / static_cast<float>(bulk_end - bulk_beg);
        sp.beta_score   = (mode == 3 || mode == 4) ? d_bscore : nullptr;
        sp.beta_sum     = (mode == 3 || mode == 4) ? d_bsum   : nullptr;

        CK_CUDA(cudaMemset(d_stats, 0, sizeof(optc::tier_c::SparsePrefillStatsAccum)));
        nemochonk_router_topk_prefill_sparse_kernel<RouterMode::SOFTMAX_TOPK><<<g_topk, 256>>>(
            d_logits, nullptr, d_raw_e, d_raw_w, nullptr, T, E, K, 1.0f, nullptr, {}, sp);
        nemochonk_router_csr_hist_scan_kernel<<<1, 512>>>(d_raw_e, d_U, d_act_e, d_off, d_cur, T * K, E);
        nemochonk_router_csr_scatter_kernel<<<(T * K + 255) / 256, 256>>>(
            d_raw_e, d_raw_w, d_cur, d_tids, d_tw, d_smap, T * K, K);
        optc::tier_c::launch_sparse_pp_stats_accum(d_U, d_off, T, K, bulk_end - bulk_beg, d_stats, nullptr);
        CK_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t> got_e(T * K), got_smap(T * K);
        std::vector<float> got_w(T * K);
        optc::tier_c::SparsePrefillStatsAccum st{};
        CK_CUDA(cudaMemcpy(got_e.data(), d_raw_e, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(got_w.data(), d_raw_w, T * K * sizeof(float), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(got_smap.data(), d_smap, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(&st, d_stats, sizeof(st), cudaMemcpyDeviceToHost));

        int total_kept = 0;
        for (int t = 0; t < T; ++t) {
            const bool in_bulk = (t >= bulk_beg && t < bulk_end);
            int kept = 0;
            float wsum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const int idx = t * K + k;
                if (!in_bulk) {
                    CHECK(got_e[idx] == ref_e[idx], "sink/tail expert id bit-exact vs dense");
                    CHECK(got_w[idx] == ref_w[idx], "sink/tail weight bit-exact vs dense");
                    CHECK(got_smap[idx] >= 0, "sink/tail slot_map non-negative");
                }
                if (got_e[idx] >= 0) {
                    ++kept;
                    wsum += got_w[idx];
                    CHECK(got_smap[idx] >= 0, "kept slot has valid CSR offset");
                } else {
                    CHECK(got_e[idx] == -1 && got_w[idx] == 0.0f && got_smap[idx] == -1,
                          "pruned slot uses exact -1 / 0.0f sentinels");
                }
            }
            CHECK(std::fabs(wsum - 1.0f) < 1e-4f, "renormalized weights sum to 1.0");
            if (in_bulk) {
                if (mode == 1) {
                    CHECK(kept == k_low, "mode 1 uniform keeps exactly k_low");
                } else if (mode == 2) {
                    if (t % 2 == 0) CHECK(kept == k_low, "mode 2 sharp token prunes to k_low");
                    else            CHECK(kept > k_low, "mode 2 flat token retains > k_low");
                } else if (mode == 3) {
                    if (t == 22)         CHECK(kept == K, "mode 3 NaN beta_score fails closed to full K");
                    else if (t % 2 == 0) CHECK(kept == k_low, "mode 3 low-beta token prunes to k_low");
                    else                 CHECK(kept == K, "mode 3 high-beta token protected at full K");
                } else if (mode == 4) {
                    if (t == 22 || t % 2 == 1) CHECK(kept == K, "mode 4 high/NaN beta protected at full K");
                    else                       CHECK(kept == k_low, "mode 4 low-beta sharp token pruned");
                }
            }
            total_kept += kept;
        }
        CHECK(st.invocations == 1ULL, "stats invocations == 1");
        CHECK(st.sum_active_slots == static_cast<uint64_t>(total_kept), "CSR active_slots matches kept slots");
        CHECK(st.sum_nominal_slots == static_cast<uint64_t>(T * K), "nominal_slots == T * K");
    };

    run_mode(1, 0.75f, -1.20f); // uniform
    run_mode(2, 0.80f, -1.20f); // router_conc
    run_mode(3, 0.75f, -1.00f); // gdn_beta relative
    run_mode(3, 0.75f,  0.50f); // gdn_beta absolute
    run_mode(4, 0.80f, -1.00f); // hybrid

    CK_CUDA(cudaFree(d_logits));
    CK_CUDA(cudaFree(d_bscore));
    CK_CUDA(cudaFree(d_bsum));
    CK_CUDA(cudaFree(d_raw_e_dense));
    CK_CUDA(cudaFree(d_raw_w_dense));
    CK_CUDA(cudaFree(d_raw_e));
    CK_CUDA(cudaFree(d_raw_w));
    CK_CUDA(cudaFree(d_U));
    CK_CUDA(cudaFree(d_act_e));
    CK_CUDA(cudaFree(d_off));
    CK_CUDA(cudaFree(d_cur));
    CK_CUDA(cudaFree(d_tids));
    CK_CUDA(cudaFree(d_tw));
    CK_CUDA(cudaFree(d_smap));
    CK_CUDA(cudaFree(d_stats));
}

} // namespace

int main() {
    test_reduce_gdn_beta_and_nan_fail_closed();
    test_router_sparse_prefill_modes_and_csr();
    if (g_failures == 0) {
        std::printf("[PASS] test_sparse_prefill_moe_gpu: all GPU kernel & CSR suites passed.\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_sparse_prefill_moe_gpu: %d assertion(s) failed.\n", g_failures);
    return 1;
}
