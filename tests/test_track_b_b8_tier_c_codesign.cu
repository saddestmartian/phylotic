// ============================================================================
// Track B Rank 7 (B8): Tier C Base-Model Co-Design GPU Telemetry & Skip-Block Test
//   Verifies:
//     1) `sticky_router_telemetry_kernel`: exact |U_T|, mean consecutive Jaccard,
//        and HBM traffic ratio on both high-sprawl (unregularized) and sticky
//        (beta <= 0.35 co-trained) routing schedules.
//     2) `ansible_skip_block_eval_kernel`: exact 0/1 layer-skip predicate under
//        easy (low-entropy -> skip masked blocks) vs hard (high-entropy -> run all).
// ============================================================================

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "optc/tier_c_codesign.hpp"

#define CK(call)                                                               \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err__));                           \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

#define REQUIRE(cond, msg)                                                     \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         msg);                                                 \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

int main() {
    std::printf("[B8] Testing Tier C Sticky-Router |U_T| Telemetry & Ansible Skip-Block Gate...\n");

    constexpr int T = 16, K = 8, E = 256;
    // 1a) High-sprawl unregularized routing: each token picks 8 distinct experts -> |U_16| = 128, Jaccard = 0.0
    std::vector<int32_t> h_sprawl(T * K);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) h_sprawl[t * K + k] = (t * K + k) % E;

    // 1b) Sticky-router co-designed routing: 6 shared anchor experts + 2 rotating -> |U_16| = 24, high Jaccard!
    std::vector<int32_t> h_sticky(T * K);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < 6; ++k) h_sticky[t * K + k] = k;
        h_sticky[t * K + 6] = 6 + (t % 9);
        h_sticky[t * K + 7] = 15 + (t % 9);
    }

    int32_t* d_ids = nullptr;
    optc::tier_c::StickyRouterTelemetry* d_tel = nullptr;
    CK(cudaMalloc(&d_ids, T * K * sizeof(int32_t)));
    CK(cudaMalloc(&d_tel, sizeof(optc::tier_c::StickyRouterTelemetry)));

    optc::tier_c::StickyRouterTelemetry t_sprawl{}, t_sticky{};
    CK(cudaMemcpy(d_ids, h_sprawl.data(), T * K * sizeof(int32_t), cudaMemcpyHostToDevice));
    optc::tier_c::sticky_router_telemetry_kernel<<<1, 128>>>(d_ids, T, K, E, d_tel);
    CK(cudaMemcpy(&t_sprawl, d_tel, sizeof(t_sprawl), cudaMemcpyDeviceToHost));

    CK(cudaMemcpy(d_ids, h_sticky.data(), T * K * sizeof(int32_t), cudaMemcpyHostToDevice));
    optc::tier_c::sticky_router_telemetry_kernel<<<1, 128>>>(d_ids, T, K, E, d_tel);
    CK(cudaMemcpy(&t_sticky, d_tel, sizeof(t_sticky), cudaMemcpyDeviceToHost));

    std::printf("  [B8 Sticky Telemetry] sprawl: |U_16|=%u J=%.3f hbm=%.3f | sticky: |U_16|=%u J=%.3f hbm=%.3f\n",
                t_sprawl.unique_experts, t_sprawl.mean_jaccard, t_sprawl.hbm_traffic_ratio,
                t_sticky.unique_experts, t_sticky.mean_jaccard, t_sticky.hbm_traffic_ratio);
    REQUIRE(t_sprawl.unique_experts == 128u, "Sprawl |U_16| mismatch");
    REQUIRE(t_sprawl.mean_jaccard < 1e-5f, "Sprawl Jaccard should be 0");
    REQUIRE(t_sticky.unique_experts == 24u, "Sticky |U_16| mismatch");
    REQUIRE(t_sticky.mean_jaccard > 0.55f, "Sticky Jaccard should be > 0.55");
    REQUIRE(t_sticky.hbm_traffic_ratio < t_sprawl.hbm_traffic_ratio * 0.25f, "Sticky HBM ratio should drop >4x");

    // 2) Ansible Skip-Block predicate kernel
    constexpr int L = 40;
    const uint64_t skip_mask = (1ULL << 10) | (1ULL << 14) | (1ULL << 22) | (1ULL << 30);
    float* d_ent = nullptr;
    uint32_t* d_pred = nullptr;
    CK(cudaMalloc(&d_ent, T * sizeof(float)));
    CK(cudaMalloc(&d_pred, L * sizeof(uint32_t)));

    // Easy batch (max entropy 0.20 <= 0.35) -> 4 masked layers MUST be 0 (skip), 36 layers MUST be 1
    std::vector<float> h_easy(T, 0.20f);
    std::vector<uint32_t> h_pred(L, 99u);
    CK(cudaMemcpy(d_ent, h_easy.data(), T * sizeof(float), cudaMemcpyHostToDevice));
    optc::tier_c::ansible_skip_block_eval_kernel<<<1, 64>>>(d_ent, T, skip_mask, 0.35f, L, d_pred);
    CK(cudaMemcpy(h_pred.data(), d_pred, L * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    int skipped = 0;
    for (int l = 0; l < L; ++l) {
        const bool exp_skip = ((skip_mask >> l) & 1ULL) != 0ULL;
        REQUIRE(h_pred[l] == (exp_skip ? 0u : 1u), "Easy batch skip predicate mismatch");
        if (h_pred[l] == 0u) ++skipped;
    }
    REQUIRE(skipped == 4, "Expected exactly 4 skipped blocks on easy batch");

    // Hard batch (one token has entropy 0.85 > 0.35) -> ALL 40 layers MUST be 1 (run)
    std::vector<float> h_hard(T, 0.15f);
    h_hard[7] = 0.85f;
    CK(cudaMemcpy(d_ent, h_hard.data(), T * sizeof(float), cudaMemcpyHostToDevice));
    optc::tier_c::ansible_skip_block_eval_kernel<<<1, 64>>>(d_ent, T, skip_mask, 0.35f, L, d_pred);
    CK(cudaMemcpy(h_pred.data(), d_pred, L * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (int l = 0; l < L; ++l) REQUIRE(h_pred[l] == 1u, "Hard batch must execute all layers");

    // NaN entropy regression test (Pro Review #6): NaN MUST fail CLOSED (run all layers, skip 0!)
    std::vector<float> h_nan(T, 0.10f);
    h_nan[3] = std::nanf("");
    CK(cudaMemcpy(d_ent, h_nan.data(), T * sizeof(float), cudaMemcpyHostToDevice));
    optc::tier_c::ansible_skip_block_eval_kernel<<<1, 64>>>(d_ent, T, skip_mask, 0.35f, L, d_pred);
    CK(cudaMemcpy(h_pred.data(), d_pred, L * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (int l = 0; l < L; ++l) REQUIRE(h_pred[l] == 1u, "NaN entropy MUST fail closed (run all layers)");

    std::printf("  [B8 Ansible Skip-Block] easy_skipped=%d/40 hard_skipped=0/40 nan_skipped=0/40  PASS\n", skipped);

    CK(cudaFree(d_ids)); CK(cudaFree(d_tel)); CK(cudaFree(d_ent)); CK(cudaFree(d_pred));
    std::printf("ALL TRACK B RANK 7 (B8) TESTS PASSED!\n");
    return 0;
}
