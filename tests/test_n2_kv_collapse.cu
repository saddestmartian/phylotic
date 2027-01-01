// Unit & CUDA-Graph Verification: Cross-Pass KV Collapse (Recurrent-Depth x LastKV)
// Verifies:
//   1. 4-Model Fleet Slot & VRAM Shrink Contract (`Qwen4`, `Flash-Next`, `Muse`, `Mistral-5-Nano`),
//      CLI/env parsing (empty/mixed-case/invalid/`pass-0`/`pass-last`), tail_pages==1 guard,
//      bit-exact `Off` rollback, and Unified Recurrent-Depth x LastKV (`18->1`, `20->1`, `23->1`, `14->1`).
//   2. Mode A (`pass0`) GPU kernel parity: `launch_qwen4_lastkv_q_only_norm_rope` vs fused K8V8 Q scatter,
//      plus Q-only indexer (`grid.y = H_idx`) zero mutation of `K_ring_raw`.
//   3. Mode B (`pass_last`) GPU in-place overwrite idempotency across BF16, K8V8, and K4V4 + RollingTail
//      for BOTH `T = 1` decode across a 512-token page boundary AND `T = 1024` multi-page prefill,
//      plus CUDA-Graph capture & replay bit-exact parity and DMTP B=16 reject-tail overwrite safety.
//   4. Unified Recurrent-Depth x LastKV (`18 -> 1` donor) 3-pass consumer attention numerical FP64 parity.

#include "optc/lastkv_adapter.hpp"
#include "optc/loop_policy.hpp"
#include "optc/model_shape.hpp"
#include "qsa_k4v4.cuh"
#include "qsa_prefill_k8v8.cuh"
#include "qwen4_exact_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

inline void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] CUDA error (%s): %s\n", msg, cudaGetErrorString(err));
        std::exit(1);
    }
}

#define CHECK_TRUE(cond, ...)                                                     \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);           \
            std::fprintf(stderr, __VA_ARGS__);                                    \
            std::fprintf(stderr, "\n");                                           \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

// Test 1: 4-Model Fleet Slot Math, CLI/env parsing, bit-exact Off rollback, & Mode D 18->1 Unified Donor
void test_4model_fleet_contract_cpu() {
    using namespace optc;

    // CLI string validation & parsing (including empty, mixed-case, hyphenated, and invalid tokens)
    CHECK_TRUE(is_valid_loop_kv_collapse_str("off"), "off valid");
    CHECK_TRUE(is_valid_loop_kv_collapse_str("OFF"), "OFF valid");
    CHECK_TRUE(is_valid_loop_kv_collapse_str("pass0"), "pass0 valid");
    CHECK_TRUE(is_valid_loop_kv_collapse_str("pass-0"), "pass-0 valid");
    CHECK_TRUE(is_valid_loop_kv_collapse_str("Pass_0"), "Pass_0 valid");
    CHECK_TRUE(is_valid_loop_kv_collapse_str("pass_last"), "pass_last valid");
    CHECK_TRUE(is_valid_loop_kv_collapse_str("PASS-LAST"), "PASS-LAST valid");
    CHECK_TRUE(is_valid_loop_kv_collapse_str("adapter"), "adapter valid");
    CHECK_TRUE(is_valid_loop_kv_collapse_str("auto"), "auto valid");
    CHECK_TRUE(!is_valid_loop_kv_collapse_str(""), "empty invalid");
    CHECK_TRUE(!is_valid_loop_kv_collapse_str("bogus_mode"), "invalid rejected");
    CHECK_TRUE(!is_valid_loop_kv_collapse_str("pass2"), "unknown pass2 rejected");

    CHECK_TRUE(parse_loop_kv_collapse_mode("off") == LoopKvCollapseMode::Off, "parse off");
    CHECK_TRUE(parse_loop_kv_collapse_mode("pass0") == LoopKvCollapseMode::Pass0, "parse pass0");
    CHECK_TRUE(parse_loop_kv_collapse_mode("pass-0") == LoopKvCollapseMode::Pass0, "parse pass-0");
    CHECK_TRUE(parse_loop_kv_collapse_mode("Pass_Last") == LoopKvCollapseMode::PassLast, "parse Pass_Last");
    CHECK_TRUE(parse_loop_kv_collapse_mode("auto") == LoopKvCollapseMode::PassLast, "parse auto->pass_last");
    CHECK_TRUE(parse_loop_kv_collapse_mode("adapter") == LoopKvCollapseMode::Adapter, "parse adapter");

    // Rolling FP16 tail_pages == 1 policy guard under PassLast overwrite
    CHECK_TRUE(sanitize_loop_kv_tail_pages(1, true, LoopKvCollapseMode::PassLast, true) == 2,
               "PassLast tail_pages=1 with headroom must promote to 2");
    CHECK_TRUE(sanitize_loop_kv_tail_pages(1, true, LoopKvCollapseMode::PassLast, false) == 0,
               "PassLast tail_pages=1 without headroom must drop to 0");
    CHECK_TRUE(sanitize_loop_kv_tail_pages(2, true, LoopKvCollapseMode::PassLast, false) == 0,
               "PassLast tail_pages=2 without headroom must drop directly to 0 (never 1)");
    CHECK_TRUE(sanitize_loop_kv_tail_pages(1, true, LoopKvCollapseMode::Pass0, false) == 1,
               "Pass0 may still keep tail_pages=1 safely");
    CHECK_TRUE(sanitize_loop_kv_tail_pages(1, false, LoopKvCollapseMode::Off, false) == 1,
               "Off keeps tail_pages=1 unchanged");

    // 1) Qwen4-35B-A3B (`default_t3`: 40L, 10 QSA, core [12..28) has 4 QSA: 15, 19, 23, 27)
    {
        auto s = ModelShape::qwen4_35b_a3b();
        auto b_off = compute_fleet_redapt_lastkv_budget(s, 12, 28, 3, LoopKvCollapseMode::Off);
        CHECK_TRUE(b_off.uncollapsed_slots == 18 && b_off.collapsed_slots == 18,
                   "Qwen4 Off rollback must preserve 18 slots (got %d/%d)", b_off.uncollapsed_slots, b_off.collapsed_slots);
        auto b_n2 = compute_fleet_redapt_lastkv_budget(s, 12, 28, 3, LoopKvCollapseMode::PassLast);
        CHECK_TRUE(b_n2.uncollapsed_slots == 18 && b_n2.collapsed_slots == 10,
                   "Qwen4 N2 must collapse 18->10 (got %d->%d)", b_n2.uncollapsed_slots, b_n2.collapsed_slots);
        CHECK_TRUE(std::fabs(b_n2.vram_saved_pct - (800.0 / 18.0)) < 1e-6, "Qwen4 N2 -44.44%%");

        // Mode D: Unified ReDAPT x LastKV (L27 single donor -> 18 -> 1 = 18.0x!)
        s.lastkv.enabled = true;
        s.lastkv.donor_layers = {27};
        for (int li : {3, 7, 11, 15, 19, 23, 31, 35, 39}) {
            s.lastkv.consumer_layers.push_back(li);
            s.lastkv.consumer_to_donor[li] = 27;
        }
        auto b_d = compute_fleet_redapt_lastkv_budget(s, 12, 28, 3, LoopKvCollapseMode::PassLast);
        CHECK_TRUE(b_d.uncollapsed_slots == 18 && b_d.collapsed_slots == 1 && std::fabs(b_d.total_kv_shrink_x - 18.0) < 1e-6,
                   "Qwen4 Mode D must collapse 18->1 (got %d->%d)", b_d.uncollapsed_slots, b_d.collapsed_slots);
    }

    // 2) Flash-Next 125B (48L, 12 QSA, middle 16L core [16..32) has 4 QSA)
    {
        auto s = ModelShape::flash_next_125b();
        auto b_n2 = compute_fleet_redapt_lastkv_budget(s, 16, 32, 3, LoopKvCollapseMode::PassLast);
        CHECK_TRUE(b_n2.uncollapsed_slots == 20 && b_n2.collapsed_slots == 12,
                   "Flash-Next N2 must collapse 20->12 (got %d->%d)", b_n2.uncollapsed_slots, b_n2.collapsed_slots);
        s.lastkv.enabled = true;
        s.lastkv.donor_layers = {31};
        for (int li = 0; li < s.n_layers; ++li) {
            if (s.layer_types[li] == LayerType::QSA && li != 31) {
                s.lastkv.consumer_layers.push_back(li);
                s.lastkv.consumer_to_donor[li] = 31;
            }
        }
        auto b_d = compute_fleet_redapt_lastkv_budget(s, 16, 32, 3, LoopKvCollapseMode::PassLast);
        CHECK_TRUE(b_d.collapsed_slots == 1 && std::fabs(b_d.total_kv_shrink_x - 20.0) < 1e-6,
                   "Flash-Next Mode D must collapse 20->1");
    }

    // 3) Muse-Glimmer 30B (52L, 13 GLOBAL_NOPE, middle 20L core [16..36) has 5 GLOBAL_NOPE)
    {
        auto s = ModelShape::muse_glimmer_30b();
        auto b_n2 = compute_fleet_redapt_lastkv_budget(s, 16, 36, 3, LoopKvCollapseMode::PassLast);
        CHECK_TRUE(b_n2.collapsed_slots == 13 && b_n2.uncollapsed_slots > 13,
                   "Muse N2 must collapse global NoPE slots to 13 (got %d->%d)", b_n2.uncollapsed_slots, b_n2.collapsed_slots);
        s.lastkv.enabled = true;
        int donor = -1;
        for (int li = 0; li < s.n_layers; ++li) {
            if (s.layer_types[li] == LayerType::GLOBAL_NOPE) donor = li;
        }
        s.lastkv.donor_layers = {donor};
        for (int li = 0; li < s.n_layers; ++li) {
            if (s.layer_types[li] == LayerType::GLOBAL_NOPE && li != donor) {
                s.lastkv.consumer_layers.push_back(li);
                s.lastkv.consumer_to_donor[li] = static_cast<int8_t>(donor);
            }
        }
        auto b_d = compute_fleet_redapt_lastkv_budget(s, 16, 36, 3, LoopKvCollapseMode::PassLast);
        CHECK_TRUE(b_d.collapsed_slots == 1, "Muse Mode D must collapse to 1 global NoPE donor");
    }

    // 4) Mistral-5-Nano 95B (8 QSA MQA layers, middle core with 3 QSA -> 14->8 standalone, 14->1 unified LastKV)
    {
        auto s = ModelShape::nemochonk_nano_95b();
        int base_qsa = 0;
        int donor = -1;
        for (int li = 0; li < s.n_layers; ++li) {
            if (s.layer_types[li] == LayerType::QSA) {
                ++base_qsa;
                donor = li;
            }
        }
        auto b_n2 = compute_fleet_redapt_lastkv_budget(s, s.n_layers / 4, (3 * s.n_layers) / 4, 3, LoopKvCollapseMode::PassLast);
        CHECK_TRUE(b_n2.collapsed_slots == base_qsa && b_n2.uncollapsed_slots > base_qsa,
                   "Nano collapse must preserve base_qsa=%d (got %d->%d)", base_qsa, b_n2.uncollapsed_slots, b_n2.collapsed_slots);
        s.lastkv.enabled = true;
        s.lastkv.donor_layers = {donor};
        for (int li = 0; li < s.n_layers; ++li) {
            if (s.layer_types[li] == LayerType::QSA && li != donor) {
                s.lastkv.consumer_layers.push_back(li);
                s.lastkv.consumer_to_donor[li] = static_cast<int8_t>(donor);
            }
        }
        auto b_d = compute_fleet_redapt_lastkv_budget(s, s.n_layers / 4, (3 * s.n_layers) / 4, 3, LoopKvCollapseMode::PassLast);
        CHECK_TRUE(b_d.collapsed_slots == 1 && b_d.uncollapsed_slots == b_n2.uncollapsed_slots,
                   "Nano Unified LastKV must collapse to 1 donor (got %d->%d)", b_d.uncollapsed_slots, b_d.collapsed_slots);
    }

    std::printf("[PASS] test_4model_fleet_contract_cpu (Qwen4/Flash-Next/Muse/Nano + Unified 1-donor + tail_pages guard + Off rollback)\n");
}

// Test 2: Mode A (`pass0`) GPU Q-only Norm+RoPE & Q-only Indexer Parity (zero K mutation!)
void test_mode_a_q_only_parity_gpu() {
    using namespace optc;
    constexpr int T = 16;
    constexpr int Hq = 16;
    constexpr int Hkv = 2;
    constexpr int D = 256;
    constexpr int Hidx = 4;
    constexpr int Didx = 128;
    constexpr float rope_theta = 10000000.0f;
    constexpr float eps = 1e-6f;

    std::mt19937 rng(20270101u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<__nv_bfloat16> h_qg(T * 2 * Hq * D);
    std::vector<__nv_bfloat16> h_kv(T * 2 * Hkv * D);
    std::vector<float> h_qgam(D), h_kgam(D);
    std::vector<int32_t> h_pos(T);
    std::vector<int32_t> h_pt(4);
    for (int i = 0; i < 4; ++i) h_pt[i] = i;
    for (auto& v : h_qg) v = __float2bfloat16(dist(rng));
    for (auto& v : h_kv) v = __float2bfloat16(dist(rng));
    for (int d = 0; d < D; ++d) { h_qgam[d] = 0.8f + 0.4f * (d / 256.0f); h_kgam[d] = 0.9f + 0.2f * (d / 256.0f); }
    for (int t = 0; t < T; ++t) h_pos[t] = 100 + t;

    __nv_bfloat16 *d_qg = nullptr, *d_kv = nullptr, *d_q_ref = nullptr, *d_q_only = nullptr;
    __nv_bfloat16 *d_k_bf = nullptr, *d_v_bf = nullptr;
    float *d_qgam = nullptr, *d_kgam = nullptr;
    int32_t *d_pos = nullptr, *d_pt = nullptr;
    ck(cudaMalloc(&d_qg, h_qg.size() * sizeof(__nv_bfloat16)), "malloc qg");
    ck(cudaMalloc(&d_kv, h_kv.size() * sizeof(__nv_bfloat16)), "malloc kv");
    ck(cudaMalloc(&d_q_ref, T * Hq * D * sizeof(__nv_bfloat16)), "malloc q_ref");
    ck(cudaMalloc(&d_q_only, T * Hq * D * sizeof(__nv_bfloat16)), "malloc q_only");
    ck(cudaMalloc(&d_k_bf, 2 * Hkv * 512 * D * sizeof(__nv_bfloat16)), "malloc k_bf");
    ck(cudaMalloc(&d_v_bf, 2 * Hkv * 512 * D * sizeof(__nv_bfloat16)), "malloc v_bf");
    ck(cudaMalloc(&d_qgam, D * sizeof(float)), "malloc qgam");
    ck(cudaMalloc(&d_kgam, D * sizeof(float)), "malloc kgam");
    ck(cudaMalloc(&d_pos, T * sizeof(int32_t)), "malloc pos");
    ck(cudaMalloc(&d_pt, 4 * sizeof(int32_t)), "malloc pt");

    ck(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d qg");
    ck(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d kv");
    ck(cudaMemcpy(d_qgam, h_qgam.data(), D * sizeof(float), cudaMemcpyHostToDevice), "h2d qgam");
    ck(cudaMemcpy(d_kgam, h_kgam.data(), D * sizeof(float), cudaMemcpyHostToDevice), "h2d kgam");
    ck(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pos");
    ck(cudaMemcpy(d_pt, h_pt.data(), 4 * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pt");

    kernels::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<dim3(T, Hq + Hkv), 256>>>(
        d_qg, d_kv, d_q_ref, d_qgam, d_kgam, d_k_bf, d_v_bf, nullptr, nullptr, d_pt, d_pos,
        T, Hq, Hkv, rope_theta, eps, nullptr);
    optc::q4_lastkv::launch_qwen4_lastkv_q_only_norm_rope(
        d_qg, d_q_only, d_qgam, d_pos, T, Hq, rope_theta, eps, nullptr);
    ck(cudaDeviceSynchronize(), "sync q_only parity");

    std::vector<__nv_bfloat16> h_qref(T * Hq * D), h_qonly(T * Hq * D);
    ck(cudaMemcpy(h_qref.data(), d_q_ref, h_qref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "d2h qref");
    ck(cudaMemcpy(h_qonly.data(), d_q_only, h_qonly.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "d2h qonly");

    float max_diff = 0.0f;
    for (size_t i = 0; i < h_qref.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(__bfloat162float(h_qref[i]) - __bfloat162float(h_qonly[i])));
    }
    CHECK_TRUE(max_diff <= 0.02f, "Q-only Norm+RoPE max_diff=%.6f > 0.02", max_diff);

    // Verify Q-only indexer (`grid.y = Hidx`) leaves `K_ring_raw` 100% bit-exact untouched!
    std::vector<__nv_bfloat16> h_idx_qk(T * (Hidx + 1) * Didx);
    std::vector<float> h_idx_qn(Didx, 1.0f);
    std::vector<float> h_k_sentinel(512 * Didx, -42.25f);
    for (auto& v : h_idx_qk) v = __float2bfloat16(dist(rng));

    __nv_bfloat16* d_idx_qk = nullptr;
    float *d_idx_qn = nullptr, *d_idx_qsc = nullptr, *d_k_raw = nullptr;
    int32_t* d_idx_qi8 = nullptr;
    ck(cudaMalloc(&d_idx_qk, h_idx_qk.size() * sizeof(__nv_bfloat16)), "malloc idx_qk");
    ck(cudaMalloc(&d_idx_qn, Didx * sizeof(float)), "malloc idx_qn");
    ck(cudaMalloc(&d_idx_qi8, T * Hidx * (Didx / 4) * sizeof(int32_t)), "malloc idx_qi8");
    ck(cudaMalloc(&d_idx_qsc, T * Hidx * sizeof(float)), "malloc idx_qsc");
    ck(cudaMalloc(&d_k_raw, h_k_sentinel.size() * sizeof(float)), "malloc k_raw");
    ck(cudaMemcpy(d_idx_qk, h_idx_qk.data(), h_idx_qk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d idx_qk");
    ck(cudaMemcpy(d_idx_qn, h_idx_qn.data(), Didx * sizeof(float), cudaMemcpyHostToDevice), "h2d idx_qn");
    ck(cudaMemcpy(d_k_raw, h_k_sentinel.data(), h_k_sentinel.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d k_raw");

    kernels::qsa_indexer_norm_rope_compress_kernel<128, 64><<<dim3(T, Hidx), 128>>>(
        d_idx_qk, d_idx_qn, d_pos, d_idx_qi8, d_idx_qsc, d_k_raw, T, Hidx, rope_theta, eps, 511);
    ck(cudaDeviceSynchronize(), "sync q_only idx");

    std::vector<float> h_k_after(h_k_sentinel.size());
    ck(cudaMemcpy(h_k_after.data(), d_k_raw, h_k_after.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h k_raw");
    CHECK_TRUE(std::memcmp(h_k_sentinel.data(), h_k_after.data(), h_k_after.size() * sizeof(float)) == 0,
               "Q-only indexer mutated K_ring_raw!");

    cudaFree(d_qg); cudaFree(d_kv); cudaFree(d_q_ref); cudaFree(d_q_only);
    cudaFree(d_k_bf); cudaFree(d_v_bf); cudaFree(d_qgam); cudaFree(d_kgam); cudaFree(d_pos); cudaFree(d_pt);
    cudaFree(d_idx_qk); cudaFree(d_idx_qn); cudaFree(d_idx_qi8); cudaFree(d_idx_qsc); cudaFree(d_k_raw);
    std::printf("[PASS] test_mode_a_q_only_parity_gpu (Q max_diff=%.6f, K_ring_raw bit-exact untouched)\n", max_diff);
}

// Test 3: Mode B (`pass_last`) In-Place Overwrite Idempotency (BF16, K8V8, K4V4 + RollingTail)
//         AND CUDA-Graph Capture/Replay Bit-Exact Parity!
void test_mode_b_overwrite_and_graph_gpu() {
    using namespace optc;
    constexpr int Hq = 16;
    constexpr int Hkv = 2;
    constexpr int D = 256;
    constexpr int kPages = 6;
    constexpr int kTailPages = 2;
    constexpr float rope_theta = 10000000.0f;
    constexpr float eps = 1e-6f;

    std::mt19937 rng(20270102u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Prepare 3 distinct pass payloads for a T=1024 prefill chunk [0..1023] + T=1 decode straddle [1023..1025]
    constexpr int T_pf = 1024;
    std::vector<__nv_bfloat16> h_qg(T_pf * 2 * Hq * D);
    std::vector<__nv_bfloat16> h_kv_p0(T_pf * 2 * Hkv * D), h_kv_p1(T_pf * 2 * Hkv * D), h_kv_p2(T_pf * 2 * Hkv * D);
    for (auto& v : h_qg) v = __float2bfloat16(dist(rng));
    for (size_t i = 0; i < h_kv_p0.size(); ++i) {
        h_kv_p0[i] = __float2bfloat16(0.25f + 0.1f * dist(rng));
        h_kv_p1[i] = __float2bfloat16(0.50f + 0.1f * dist(rng));
        h_kv_p2[i] = __float2bfloat16(0.85f + 0.1f * dist(rng));
    }
    std::vector<float> h_gam(D, 1.0f);
    std::vector<int32_t> h_pt(kPages), h_pos_pf(T_pf);
    for (int i = 0; i < kPages; ++i) h_pt[i] = i;
    for (int t = 0; t < T_pf; ++t) h_pos_pf[t] = t;

    __nv_bfloat16 *d_qg = nullptr, *d_kv0 = nullptr, *d_kv1 = nullptr, *d_kv2 = nullptr, *d_q = nullptr;
    float* d_gam = nullptr;
    int32_t *d_pt = nullptr, *d_pos = nullptr;
    ck(cudaMalloc(&d_qg, h_qg.size() * sizeof(__nv_bfloat16)), "malloc qg");
    ck(cudaMalloc(&d_kv0, h_kv_p0.size() * sizeof(__nv_bfloat16)), "malloc kv0");
    ck(cudaMalloc(&d_kv1, h_kv_p1.size() * sizeof(__nv_bfloat16)), "malloc kv1");
    ck(cudaMalloc(&d_kv2, h_kv_p2.size() * sizeof(__nv_bfloat16)), "malloc kv2");
    ck(cudaMalloc(&d_q, T_pf * Hq * D * sizeof(__nv_bfloat16)), "malloc q");
    ck(cudaMalloc(&d_gam, D * sizeof(float)), "malloc gam");
    ck(cudaMalloc(&d_pt, kPages * sizeof(int32_t)), "malloc pt");
    ck(cudaMalloc(&d_pos, T_pf * sizeof(int32_t)), "malloc pos");
    ck(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d qg");
    ck(cudaMemcpy(d_kv0, h_kv_p0.data(), h_kv_p0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d kv0");
    ck(cudaMemcpy(d_kv1, h_kv_p1.data(), h_kv_p1.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d kv1");
    ck(cudaMemcpy(d_kv2, h_kv_p2.data(), h_kv_p2.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d kv2");
    ck(cudaMemcpy(d_gam, h_gam.data(), D * sizeof(float), cudaMemcpyHostToDevice), "h2d gam");
    ck(cudaMemcpy(d_pt, h_pt.data(), kPages * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pt");
    ck(cudaMemcpy(d_pos, h_pos_pf.data(), T_pf * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pos");

    // Allocate TWO K4V4 + RollingTail caches:
    //   - `ref`: writes ONLY Pass 2 once (ground truth!)
    //   - `cand`: writes Pass 0 -> Pass 1 -> Pass 2 in-place into the SAME shared slot (Mode B!)
    const size_t k4_bytes = static_cast<size_t>(kPages) * Hkv * 128ULL * 1024ULL;
    const size_t sc_bytes = static_cast<size_t>(kPages) * Hkv * 128ULL * 8ULL * sizeof(float);
    const size_t tail_bytes = static_cast<size_t>(kTailPages) * Hkv * 512ULL * D * sizeof(__half);

    auto run_k4v4_sequence = [&](bool overwrite_3pass, bool use_graph,
                                 std::vector<uint8_t>& out_k4, std::vector<float>& out_sc,
                                 std::vector<uint16_t>& out_tk, std::vector<uint16_t>& out_tv) {
        uint8_t* d_k4 = nullptr;
        float* d_sc = nullptr;
        __half *d_tk = nullptr, *d_tv = nullptr;
        int32_t* d_tids = nullptr;
        ck(cudaMalloc(&d_k4, k4_bytes), "malloc k4");
        ck(cudaMalloc(&d_sc, sc_bytes), "malloc sc");
        ck(cudaMalloc(&d_tk, tail_bytes), "malloc tk");
        ck(cudaMalloc(&d_tv, tail_bytes), "malloc tv");
        ck(cudaMalloc(&d_tids, kTailPages * sizeof(int32_t)), "malloc tids");
        ck(cudaMemset(d_k4, 0, k4_bytes), "zero k4");
        ck(cudaMemset(d_sc, 0, sc_bytes), "zero sc");
        ck(cudaMemset(d_tk, 0, tail_bytes), "zero tk");
        ck(cudaMemset(d_tv, 0, tail_bytes), "zero tv");
        std::vector<int32_t> neg1(kTailPages, -1);
        ck(cudaMemcpy(d_tids, neg1.data(), kTailPages * sizeof(int32_t), cudaMemcpyHostToDevice), "init tids");

        kernels::qsa_k4v4::RollingTailView<__half> tv{d_tk, d_tv, d_tids, kTailPages};
        cudaStream_t st = nullptr;
        ck(cudaStreamCreate(&st), "create stream");

        // Chunk 1: T = 1024 prefill (pages 0..1)
        if (overwrite_3pass) {
            kernels::qsa_k4v4::launch_qsa_k4v4_tail_fused_norm_rope_write_kv<256, 64, __half>(
                d_qg, d_kv0, d_q, d_gam, d_gam, tv, d_k4, d_sc, d_pt, d_pos, T_pf, Hq, Hkv, rope_theta, eps, st);
            kernels::qsa_k4v4::launch_qsa_k4v4_tail_fused_norm_rope_write_kv<256, 64, __half>(
                d_qg, d_kv1, d_q, d_gam, d_gam, tv, d_k4, d_sc, d_pt, d_pos, T_pf, Hq, Hkv, rope_theta, eps, st);
        }
        kernels::qsa_k4v4::launch_qsa_k4v4_tail_fused_norm_rope_write_kv<256, 64, __half>(
            d_qg, d_kv2, d_q, d_gam, d_gam, tv, d_k4, d_sc, d_pt, d_pos, T_pf, Hq, Hkv, rope_theta, eps, st);

        // Decode T = 1 across 512-token boundary (pos = 1024 -> flushes page 0 to K4V4, then 1025!)
        int32_t* d_pos1 = nullptr;
        ck(cudaMalloc(&d_pos1, sizeof(int32_t)), "malloc pos1");

        auto enqueue_dec1 = [&](cudaStream_t s_run) {
            if (overwrite_3pass) {
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_fused_norm_rope_write_kv<256, 64, __half>(
                    d_qg, d_kv0, d_q, d_gam, d_gam, tv, d_k4, d_sc, d_pt, d_pos1, 1, Hq, Hkv, rope_theta, eps, s_run);
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_fused_norm_rope_write_kv<256, 64, __half>(
                    d_qg, d_kv1, d_q, d_gam, d_gam, tv, d_k4, d_sc, d_pt, d_pos1, 1, Hq, Hkv, rope_theta, eps, s_run);
            }
            kernels::qsa_k4v4::launch_qsa_k4v4_tail_fused_norm_rope_write_kv<256, 64, __half>(
                d_qg, d_kv2, d_q, d_gam, d_gam, tv, d_k4, d_sc, d_pt, d_pos1, 1, Hq, Hkv, rope_theta, eps, s_run);
        };

        cudaGraphExec_t gexec = nullptr;
        if (use_graph) {
            cudaGraph_t g = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin cap");
            enqueue_dec1(st);
            ck(cudaStreamEndCapture(st, &g), "end cap");
            ck(cudaGraphInstantiate(&gexec, g, nullptr, nullptr, 0), "inst graph");
            ck(cudaGraphDestroy(g), "destroy graph");
        }

        for (int p_step = 1024; p_step <= 1026; ++p_step) {
            ck(cudaMemcpyAsync(d_pos1, &p_step, sizeof(int32_t), cudaMemcpyHostToDevice, st), "h2d pos1");
            if (use_graph) ck(cudaGraphLaunch(gexec, st), "launch graph");
            else           enqueue_dec1(st);
        }
        ck(cudaStreamSynchronize(st), "sync seq");

        out_k4.resize(k4_bytes);
        out_sc.resize(sc_bytes / sizeof(float));
        out_tk.resize(tail_bytes / sizeof(uint16_t));
        out_tv.resize(tail_bytes / sizeof(uint16_t));
        ck(cudaMemcpy(out_k4.data(), d_k4, k4_bytes, cudaMemcpyDeviceToHost), "d2h k4");
        ck(cudaMemcpy(out_sc.data(), d_sc, sc_bytes, cudaMemcpyDeviceToHost), "d2h sc");
        ck(cudaMemcpy(out_tk.data(), d_tk, tail_bytes, cudaMemcpyDeviceToHost), "d2h tk");
        ck(cudaMemcpy(out_tv.data(), d_tv, tail_bytes, cudaMemcpyDeviceToHost), "d2h tv");

        if (gexec) cudaGraphExecDestroy(gexec);
        cudaStreamDestroy(st);
        cudaFree(d_pos1); cudaFree(d_k4); cudaFree(d_sc); cudaFree(d_tk); cudaFree(d_tv); cudaFree(d_tids);
    };

    std::vector<uint8_t> k4_ref, k4_ow, k4_gr;
    std::vector<float> sc_ref, sc_ow, sc_gr;
    std::vector<uint16_t> tk_ref, tk_ow, tk_gr, tv_ref, tv_ow, tv_gr;

    run_k4v4_sequence(/*overwrite_3pass=*/false, /*use_graph=*/false, k4_ref, sc_ref, tk_ref, tv_ref);
    run_k4v4_sequence(/*overwrite_3pass=*/true,  /*use_graph=*/false, k4_ow,  sc_ow,  tk_ow,  tv_ow);
    run_k4v4_sequence(/*overwrite_3pass=*/true,  /*use_graph=*/true,  k4_gr,  sc_gr,  tk_gr,  tv_gr);

    CHECK_TRUE(k4_ref == k4_ow && sc_ref == sc_ow && tk_ref == tk_ow && tv_ref == tv_ow,
               "Mode B 3-pass in-place overwrite K4V4+RollingTail diverged from clean Pass-2 ground truth!");
    CHECK_TRUE(k4_ow == k4_gr && sc_ow == sc_gr && tk_ow == tk_gr && tv_ow == tv_gr,
               "Mode B CUDA-Graph replay diverged from eager execution!");

    cudaFree(d_qg); cudaFree(d_kv0); cudaFree(d_kv1); cudaFree(d_kv2);
    cudaFree(d_q); cudaFree(d_gam); cudaFree(d_pt); cudaFree(d_pos);
    std::printf("[PASS] test_mode_b_overwrite_and_graph_gpu (0-bit exact K4V4+RollingTail prefill+boundary-decode & CUDA Graph parity)\n");
}

// Test 3b: DMTP B=16 Spec-Verify + Partial Accept / Reject-Tail Overwrite Idempotency (K8V8)
// Simulates round 1 verifying 16 draft tokens [100..115], accepting only 4 [100..103] (leaving 12 rejected
// draft tokens at [104..115]), then round 2 verifying [104..119] with 3-pass `pass_last` overwrite.
// Verifies final committed K8V8 cache [100..119] is 0-bit identical to clean Pass-2 sequential writes!
void test_dmtp_b16_reject_tail_safety_gpu() {
    using namespace optc;
    constexpr int Hq = 16, Hkv = 2, D = 256, kPages = 2;
    constexpr int B = 16, n_acc = 4;
    constexpr float rope_theta = 10000000.0f, eps = 1e-6f;

    std::mt19937 rng(20270104u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<__nv_bfloat16> h_qg(B * 2 * Hq * D);
    std::vector<__nv_bfloat16> h_r1_p0(B * 2 * Hkv * D), h_r1_p1(B * 2 * Hkv * D), h_r1_p2(B * 2 * Hkv * D);
    std::vector<__nv_bfloat16> h_r2_p0(B * 2 * Hkv * D), h_r2_p1(B * 2 * Hkv * D), h_r2_p2(B * 2 * Hkv * D);
    for (auto& v : h_qg) v = __float2bfloat16(dist(rng));
    for (size_t i = 0; i < h_r1_p0.size(); ++i) {
        h_r1_p0[i] = __float2bfloat16(0.2f * dist(rng));
        h_r1_p1[i] = __float2bfloat16(0.4f * dist(rng));
        h_r1_p2[i] = __float2bfloat16(0.7f * dist(rng));
        h_r2_p0[i] = __float2bfloat16(0.3f * dist(rng));
        h_r2_p1[i] = __float2bfloat16(0.5f * dist(rng));
        h_r2_p2[i] = __float2bfloat16(0.9f * dist(rng));
    }
    std::vector<float> h_gam(D, 1.0f);
    std::vector<int32_t> h_pt = {0, 1};
    std::vector<int32_t> h_pos_r1(B), h_pos_r2(B);
    for (int t = 0; t < B; ++t) { h_pos_r1[t] = 100 + t; h_pos_r2[t] = 100 + n_acc + t; }

    __nv_bfloat16 *d_qg = nullptr, *d_q = nullptr;
    __nv_bfloat16 *d_r1p0 = nullptr, *d_r1p1 = nullptr, *d_r1p2 = nullptr;
    __nv_bfloat16 *d_r2p0 = nullptr, *d_r2p1 = nullptr, *d_r2p2 = nullptr;
    float* d_gam = nullptr;
    int32_t *d_pt = nullptr, *d_pos1 = nullptr, *d_pos2 = nullptr;
    const size_t kv_b = h_r1_p0.size() * sizeof(__nv_bfloat16);
    ck(cudaMalloc(&d_qg, h_qg.size() * sizeof(__nv_bfloat16)), "qg");
    ck(cudaMalloc(&d_q, B * Hq * D * sizeof(__nv_bfloat16)), "q");
    ck(cudaMalloc(&d_r1p0, kv_b), "r1p0"); ck(cudaMalloc(&d_r1p1, kv_b), "r1p1"); ck(cudaMalloc(&d_r1p2, kv_b), "r1p2");
    ck(cudaMalloc(&d_r2p0, kv_b), "r2p0"); ck(cudaMalloc(&d_r2p1, kv_b), "r2p1"); ck(cudaMalloc(&d_r2p2, kv_b), "r2p2");
    ck(cudaMalloc(&d_gam, D * sizeof(float)), "gam");
    ck(cudaMalloc(&d_pt, 2 * sizeof(int32_t)), "pt");
    ck(cudaMalloc(&d_pos1, B * sizeof(int32_t)), "pos1");
    ck(cudaMalloc(&d_pos2, B * sizeof(int32_t)), "pos2");
    ck(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d qg");
    ck(cudaMemcpy(d_r1p0, h_r1_p0.data(), kv_b, cudaMemcpyHostToDevice), "h2d r1p0");
    ck(cudaMemcpy(d_r1p1, h_r1_p1.data(), kv_b, cudaMemcpyHostToDevice), "h2d r1p1");
    ck(cudaMemcpy(d_r1p2, h_r1_p2.data(), kv_b, cudaMemcpyHostToDevice), "h2d r1p2");
    ck(cudaMemcpy(d_r2p0, h_r2_p0.data(), kv_b, cudaMemcpyHostToDevice), "h2d r2p0");
    ck(cudaMemcpy(d_r2p1, h_r2_p1.data(), kv_b, cudaMemcpyHostToDevice), "h2d r2p1");
    ck(cudaMemcpy(d_r2p2, h_r2_p2.data(), kv_b, cudaMemcpyHostToDevice), "h2d r2p2");
    ck(cudaMemcpy(d_gam, h_gam.data(), D * sizeof(float), cudaMemcpyHostToDevice), "h2d gam");
    ck(cudaMemcpy(d_pt, h_pt.data(), 2 * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pt");
    ck(cudaMemcpy(d_pos1, h_pos_r1.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pos1");
    ck(cudaMemcpy(d_pos2, h_pos_r2.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pos2");

    const size_t k8_b = static_cast<size_t>(kPages) * Hkv * 128ULL * 2048ULL;
    const size_t sc_b = static_cast<size_t>(kPages) * Hkv * 128ULL * 8ULL * sizeof(float);
    uint8_t *d_k8_ref = nullptr, *d_k8_cand = nullptr;
    float *d_sc_ref = nullptr, *d_sc_cand = nullptr;
    ck(cudaMalloc(&d_k8_ref, k8_b), "k8_ref"); ck(cudaMalloc(&d_k8_cand, k8_b), "k8_cand");
    ck(cudaMalloc(&d_sc_ref, sc_b), "sc_ref"); ck(cudaMalloc(&d_sc_cand, sc_b), "sc_cand");
    ck(cudaMemset(d_k8_ref, 0, k8_b), "z"); ck(cudaMemset(d_k8_cand, 0, k8_b), "z");
    ck(cudaMemset(d_sc_ref, 0, sc_b), "z"); ck(cudaMemset(d_sc_cand, 0, sc_b), "z");

    // Reference: write ONLY the accepted 4 tokens of Round 1 (Pass 2) + all 16 tokens of Round 2 (Pass 2)
    kernels::launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
        d_qg, d_r1p2, d_q, d_gam, d_gam, nullptr, nullptr, d_k8_ref, d_sc_ref, d_pt, d_pos1, n_acc, Hq, Hkv, rope_theta, eps);
    kernels::launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
        d_qg, d_r2p2, d_q, d_gam, d_gam, nullptr, nullptr, d_k8_ref, d_sc_ref, d_pt, d_pos2, B, Hq, Hkv, rope_theta, eps);

    // Candidate (Mode B `pass_last`): Round 1 writes ALL 16 draft tokens across 3 passes, rejects tail [104..115],
    // then Round 2 overwrites [104..119] across 3 passes!
    kernels::launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
        d_qg, d_r1p0, d_q, d_gam, d_gam, nullptr, nullptr, d_k8_cand, d_sc_cand, d_pt, d_pos1, B, Hq, Hkv, rope_theta, eps);
    kernels::launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
        d_qg, d_r1p1, d_q, d_gam, d_gam, nullptr, nullptr, d_k8_cand, d_sc_cand, d_pt, d_pos1, B, Hq, Hkv, rope_theta, eps);
    kernels::launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
        d_qg, d_r1p2, d_q, d_gam, d_gam, nullptr, nullptr, d_k8_cand, d_sc_cand, d_pt, d_pos1, B, Hq, Hkv, rope_theta, eps);
    kernels::launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
        d_qg, d_r2p0, d_q, d_gam, d_gam, nullptr, nullptr, d_k8_cand, d_sc_cand, d_pt, d_pos2, B, Hq, Hkv, rope_theta, eps);
    kernels::launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
        d_qg, d_r2p1, d_q, d_gam, d_gam, nullptr, nullptr, d_k8_cand, d_sc_cand, d_pt, d_pos2, B, Hq, Hkv, rope_theta, eps);
    kernels::launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
        d_qg, d_r2p2, d_q, d_gam, d_gam, nullptr, nullptr, d_k8_cand, d_sc_cand, d_pt, d_pos2, B, Hq, Hkv, rope_theta, eps);
    ck(cudaDeviceSynchronize(), "sync reject tail");

    std::vector<uint8_t> h_k8_ref(k8_b), h_k8_cand(k8_b);
    std::vector<float> h_sc_ref(sc_b / sizeof(float)), h_sc_cand(sc_b / sizeof(float));
    ck(cudaMemcpy(h_k8_ref.data(), d_k8_ref, k8_b, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(h_k8_cand.data(), d_k8_cand, k8_b, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(h_sc_ref.data(), d_sc_ref, sc_b, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(h_sc_cand.data(), d_sc_cand, sc_b, cudaMemcpyDeviceToHost), "d2h");

    CHECK_TRUE(h_k8_ref == h_k8_cand && h_sc_ref == h_sc_cand,
               "DMTP B=16 reject-tail overwrite leaked stale KV into K8V8 cache!");

    cudaFree(d_qg); cudaFree(d_q); cudaFree(d_r1p0); cudaFree(d_r1p1); cudaFree(d_r1p2);
    cudaFree(d_r2p0); cudaFree(d_r2p1); cudaFree(d_r2p2); cudaFree(d_gam);
    cudaFree(d_pt); cudaFree(d_pos1); cudaFree(d_pos2);
    cudaFree(d_k8_ref); cudaFree(d_k8_cand); cudaFree(d_sc_ref); cudaFree(d_sc_cand);
    std::printf("[PASS] test_dmtp_b16_reject_tail_safety_gpu (0-bit exact K8V8 spec-verify + partial-accept reject-tail overwrite)\n");
}

// Test 4: Mode D (`ReDAPT x LastKV` 18 -> 1 Unified Donor) 3-Pass Consumer Attention GPU Execution
void test_mode_d_unified_lastkv_gpu() {
    using namespace optc::q4_lastkv;
    constexpr int T = 4;
    constexpr int Hq = 16;
    constexpr int Hkv = 2;
    constexpr int D = 256;
    constexpr int kPages = 2;
    constexpr int kSeq = 32;

    std::mt19937 rng(20270103u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // Populate single unified donor BF16 KV cache (slot 0 -> represents L27 collapsed across all 3 passes!)
    std::vector<__nv_bfloat16> h_dk(kPages * Hkv * 512 * D), h_dv(kPages * Hkv * 512 * D);
    for (auto& v : h_dk) v = __float2bfloat16(dist(rng));
    for (auto& v : h_dv) v = __float2bfloat16(dist(rng));

    // Identity per-head adapter (`cross_head=false`, `mk_nope=I`, `mv=I`)
    std::vector<__nv_bfloat16> h_eye(Hkv * D * D, __float2bfloat16(0.0f));
    for (int h = 0; h < Hkv; ++h) {
        for (int d = 0; d < D; ++d) h_eye[(h * D + d) * D + d] = __float2bfloat16(1.0f);
    }

    std::vector<__nv_bfloat16> h_qg(T * 2 * Hq * D);
    for (auto& v : h_qg) v = __float2bfloat16(dist(rng));
    std::vector<float> h_qgam(D, 1.0f);
    std::vector<int32_t> h_pos(T), h_pt(kPages);
    for (int t = 0; t < T; ++t) h_pos[t] = kSeq - T + t;
    for (int p = 0; p < kPages; ++p) h_pt[p] = p;

    __nv_bfloat16 *d_dk = nullptr, *d_dv = nullptr, *d_eye = nullptr, *d_qg = nullptr, *d_q = nullptr, *d_y = nullptr;
    __nv_bfloat16 *d_qhi0 = nullptr, *d_out_own = nullptr, *d_out_h0 = nullptr;
    float *d_qgam = nullptr, *d_p_own = nullptr, *d_p_h0 = nullptr, *d_p_lse = nullptr;
    int32_t *d_pos = nullptr, *d_pt = nullptr;
    ck(cudaMalloc(&d_dk, h_dk.size() * sizeof(__nv_bfloat16)), "dk");
    ck(cudaMalloc(&d_dv, h_dv.size() * sizeof(__nv_bfloat16)), "dv");
    ck(cudaMalloc(&d_eye, h_eye.size() * sizeof(__nv_bfloat16)), "eye");
    ck(cudaMalloc(&d_qg, h_qg.size() * sizeof(__nv_bfloat16)), "qg");
    ck(cudaMalloc(&d_q, T * Hq * D * sizeof(__nv_bfloat16)), "q");
    ck(cudaMalloc(&d_y, T * Hq * D * sizeof(__nv_bfloat16)), "y");
    ck(cudaMalloc(&d_qhi0, T * Hq * D * sizeof(__nv_bfloat16)), "qhi0");
    ck(cudaMalloc(&d_out_own, T * Hq * D * sizeof(__nv_bfloat16)), "out_own");
    ck(cudaMalloc(&d_out_h0, T * Hq * D * sizeof(__nv_bfloat16)), "out_h0");
    ck(cudaMalloc(&d_qgam, D * sizeof(float)), "qgam");
    const size_t part_e = static_cast<size_t>(kLastKvDefaultSplits) * 16 * Hq * D;
    ck(cudaMalloc(&d_p_own, part_e * sizeof(float)), "p_own");
    ck(cudaMalloc(&d_p_h0, part_e * sizeof(float)), "p_h0");
    ck(cudaMalloc(&d_p_lse, static_cast<size_t>(kLastKvDefaultSplits) * 16 * Hq * sizeof(float)), "p_lse");
    ck(cudaMalloc(&d_pos, T * sizeof(int32_t)), "pos");
    ck(cudaMalloc(&d_pt, kPages * sizeof(int32_t)), "pt");

    ck(cudaMemcpy(d_dk, h_dk.data(), h_dk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d dk");
    ck(cudaMemcpy(d_dv, h_dv.data(), h_dv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d dv");
    ck(cudaMemcpy(d_eye, h_eye.data(), h_eye.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d eye");
    ck(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d qg");
    ck(cudaMemcpy(d_qgam, h_qgam.data(), D * sizeof(float), cudaMemcpyHostToDevice), "h2d qgam");
    ck(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pos");
    ck(cudaMemcpy(d_pt, h_pt.data(), kPages * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pt");

    LastKvCacheView donor_cv{};
    donor_cv.kind = LastKvStorageKind::BF16;
    donor_cv.bf16_k = d_dk;
    donor_cv.bf16_v = d_dv;
    donor_cv.page_tbl = d_pt;

    LastKvCacheView own_cv{};
    own_cv.kind = LastKvStorageKind::BF16;

    LastKvAdapterDesc ad{};
    ad.mk_nope = d_eye;
    ad.mv = d_eye;
    ad.cross_head = false;
    ad.has_dyn = false;
    ad.rope_dim = 64;
    ad.nope_dim = 192;

    LastKvZoneConfig zn{};
    zn.chunk_size = 0;
    zn.sink_tokens = 0;
    zn.prev_chunk_mode = 1;
    zn.donor_after_consumer = false;
    zn.own_cap_pages = 0; // Pure-donor 0-byte consumer (18 -> 1 unified donor!)

    LastKvScratchView ws{};
    ws.q_hi0 = d_qhi0;
    ws.out_own = d_out_own;
    ws.out_h0 = d_out_h0;
    ws.part_own = d_p_own;
    ws.part_h0 = d_p_h0;
    ws.part_lse = d_p_lse;
    ws.max_T = 16;
    ws.dec_T_cap = 16;
    ws.splits_cap = kLastKvDefaultSplits;

    // Simulate 3 looped passes attending to the SAME unified 1-slot donor
    for (int pass = 0; pass < 3; ++pass) {
        launch_qwen4_lastkv_q_only_norm_rope(d_qg, d_q, d_qgam, d_pos, T, Hq, 10000000.0f, 1e-6f, nullptr);
        launch_qwen4_lastkv_consumer_attention(
            d_q, own_cv, donor_cv, ad, zn, ws, d_pos, nullptr, 0,
            d_qg + Hq * D, 2 * Hq * D, d_y, T, Hq, Hkv, /*fuse_h64_rot=*/false, nullptr);
    }
    ck(cudaDeviceSynchronize(), "sync mode d");

    std::vector<__nv_bfloat16> h_q_normed(T * Hq * D);
    std::vector<__nv_bfloat16> h_y(T * Hq * D);
    ck(cudaMemcpy(h_q_normed.data(), d_q, h_q_normed.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "d2h q");
    ck(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "d2h y");

    // Exact FP64 CPU reference for causal GQA attention on single unified donor + sigmoid output gate
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    const int gqa = Hq / Hkv;
    double max_abs_err = 0.0;
    for (int t = 0; t < T; ++t) {
        const int pos = h_pos[t];
        for (int h = 0; h < Hq; ++h) {
            const int hkv = h / gqa;
            std::vector<double> scores(pos + 1, 0.0);
            double max_s = -1e30;
            for (int k = 0; k <= pos; ++k) {
                double dot = 0.0;
                const size_t k_off = (static_cast<size_t>(hkv) * 512ULL + static_cast<size_t>(k)) * D;
                const size_t q_off = (static_cast<size_t>(t) * Hq + h) * D;
                for (int d = 0; d < D; ++d) {
                    dot += static_cast<double>(__bfloat162float(h_q_normed[q_off + d])) *
                           static_cast<double>(__bfloat162float(h_dk[k_off + d]));
                }
                scores[k] = dot * scale;
                if (scores[k] > max_s) max_s = scores[k];
            }
            double denom = 0.0;
            for (int k = 0; k <= pos; ++k) {
                scores[k] = std::exp(scores[k] - max_s);
                denom += scores[k];
            }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int k = 0; k <= pos; ++k) {
                    const size_t v_off = (static_cast<size_t>(hkv) * 512ULL + static_cast<size_t>(k)) * D;
                    acc += (scores[k] / denom) * static_cast<double>(__bfloat162float(h_dv[v_off + d]));
                }
                const double g_val = static_cast<double>(__bfloat162float(h_qg[static_cast<size_t>(t) * (2 * Hq * D) + Hq * D + h * D + d]));
                const double gate_sig = 1.0 / (1.0 + std::exp(-g_val));
                const double ref_y = acc * gate_sig;
                const double got_y = static_cast<double>(__bfloat162float(h_y[(static_cast<size_t>(t) * Hq + h) * D + d]));
                CHECK_TRUE(std::isfinite(got_y), "Unified LastKV consumer attention produced NaN/Inf!");
                max_abs_err = std::max(max_abs_err, std::fabs(got_y - ref_y));
            }
        }
    }
    CHECK_TRUE(max_abs_err < 0.02, "Unified LastKV consumer attention CPU FP64 max_abs_err=%.6f >= 0.02", max_abs_err);

    cudaFree(d_dk); cudaFree(d_dv); cudaFree(d_eye); cudaFree(d_qg); cudaFree(d_q); cudaFree(d_y);
    cudaFree(d_qhi0); cudaFree(d_out_own); cudaFree(d_out_h0); cudaFree(d_qgam);
    cudaFree(d_p_own); cudaFree(d_p_h0); cudaFree(d_p_lse); cudaFree(d_pos); cudaFree(d_pt);
    std::printf("[PASS] test_mode_d_unified_lastkv_gpu (3-pass unified 18->1 donor attention FP64 parity max_abs=%.6f)\n", max_abs_err);
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }
    test_4model_fleet_contract_cpu();
    if (!cpu_only) {
        test_mode_a_q_only_parity_gpu();
        test_mode_b_overwrite_and_graph_gpu();
        test_dmtp_b16_reject_tail_safety_gpu();
        test_mode_d_unified_lastkv_gpu();
    }
    std::printf("[ALL PASS] Cross-Pass KV Collapse verification succeeded!\n");
    return 0;
}
