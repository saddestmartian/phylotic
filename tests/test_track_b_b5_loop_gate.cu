// Track B Rank 1 (B5 / H3) Unit & CUDA-Graph Verification: Dynamic Loop-2 Gate
// Verifies:
//   1. Exact CPU FP64 parity for `loop_gate_accum_router_kernel` (top-K entropy + temporal novelty),
//      `loop_gate_commit_prev_exp_kernel`, `loop_gate_extract_draft_p1_kernel`,
//      `loop_gate_eval_and_set_cond_kernel` (Hybrid / Router / DraftConf + residual drift + PI tau),
//      and `loop_gate_restore_easy_dX_kernel` (0-bit exact preservation of Hard rows & Pass-0 restore of Easy rows).
//   2. Single-graph `cudaGraphCondTypeIf` (`if_pass2_h` / `if_mirror_h`) dynamic branching AND
//      dual-stream (`st_main` + `st_aux`) fork-join capture inside ONE static CUDA Graph without
//      recapture across `k_hard == 0` (Fast-Skip -> Mirror) and `k_hard > 0` (Pass-2).
//   3. Edge-case invariants: `T_verify = 48` (> 32) draft-p1 extraction, all-zero greedy probs -> -1.0f,
//      automatic post-eval `draft_p1` clear, and `tail_pages == 1` 512-token boundary straddle mirror.
//   4. Bit-exact Pass-0 -> Pass-1 mirror parity (`optc_loop_gate_mirror_spec_gdn_kernel` and
//      `optc_loop_gate_mirror_qsa_kv_idx_kernel` across BF16, K8V8, K4V4+Tail, DEFECT, and `qsa_idx_K_raw`).

#include "optc/loop_adapter.hpp"
#include "optc/engine.hpp"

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
#include <random>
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

__global__ void inc_counter_kernel(int32_t* ctr, int32_t delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        atomicAdd(ctr, delta);
    }
}

// Test 1: CPU FP64 parity of router entropy/novelty + drift + Hybrid/Router/DraftConf + restore_easy_dX + PI tau
void test_gate_kernels_fp64_parity() {
    constexpr int T = 8;
    constexpr int K = 8;
    constexpr int kSlots = 4;
    constexpr int kW = optc::kLoopStreamWidth; // 8192

    std::mt19937 rng(20261224u);
    std::uniform_real_distribution<float> u01(0.05f, 1.0f);
    std::uniform_real_distribution<float> ubf(-1.5f, 1.5f);

    std::vector<int32_t> h_prev_exp(kSlots * K, -1);
    std::vector<std::vector<int32_t>> h_raw_exp(kSlots, std::vector<int32_t>(T * K));
    std::vector<std::vector<float>>   h_raw_w(kSlots, std::vector<float>(T * K));

    // Seed prev_exp for slot 0..3 with deterministic experts 0..7
    for (int s = 0; s < kSlots; ++s) {
        for (int k = 0; k < K; ++k) h_prev_exp[s * K + k] = (s * 11 + k) % 256;
    }
    for (int s = 0; s < kSlots; ++s) {
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                // Make t=0,2 low-novelty & peaked weights (Easy), t=1,5 high-novelty & flat weights (Hard)
                if (t == 0 || t == 2) {
                    h_raw_exp[s][t * K + k] = h_prev_exp[s * K + k];
                    h_raw_w[s][t * K + k] = (k == 0) ? 0.96f : (0.04f / 7.0f);
                } else {
                    h_raw_exp[s][t * K + k] = (s * 37 + t * 19 + k * 3 + 17) % 256;
                    h_raw_w[s][t * K + k] = u01(rng);
                }
            }
        }
    }

    // Build anchor & dX_cur BF16
    std::vector<uint16_t> h_anc(T * kW), h_dx(T * kW), h_sprev(T * kW);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < kW; ++i) {
            float a = ubf(rng);
            float delta = (t == 0 || t == 2) ? 0.02f * ubf(rng) : 0.8f * ubf(rng);
            h_anc[t * kW + i]   = optc::loop_detail::f32_to_bf16_rn_host(a);
            h_dx[t * kW + i]    = optc::loop_detail::f32_to_bf16_rn_host(a + delta);
            h_sprev[t * kW + i] = optc::loop_detail::f32_to_bf16_rn_host(a - 0.5f * delta);
        }
    }

    // Build synthetic draft probs (stride 33 floats, dist_k = 16)
    constexpr int kStride = 33;
    constexpr int kDistK  = 16;
    std::vector<float> h_dists((T - 1) * kStride, 0.0f);
    for (int t = 0; t < T - 1; ++t) {
        const float p1 = (t == 0 || t == 2) ? 0.95f : 0.25f;
        h_dists[t * kStride + 0] = p1;
        const float rem = (1.0f - p1) / static_cast<float>(kDistK - 1);
        for (int k = 1; k < kDistK; ++k) h_dists[t * kStride + k] = rem;
    }

    // CPU FP64 Reference
    std::vector<double> ref_h(T, 0.0), ref_n(T, 0.0), ref_r(T, 0.0), ref_p1(T, -1.0);
    for (int t = 0; t < T - 1; ++t) ref_p1[t] = (t == 0 || t == 2) ? 0.95 : 0.25;
    for (int s = 0; s < kSlots; ++s) {
        for (int t = 0; t < T; ++t) {
            double wt = 0.0;
            for (int k = 0; k < K; ++k) wt += std::max(0.0, static_cast<double>(h_raw_w[s][t * K + k]));
            double ent = 0.0;
            for (int k = 0; k < K; ++k) {
                double p = std::max(0.0, static_cast<double>(h_raw_w[s][t * K + k])) / wt;
                if (p > 1e-7) ent -= p * std::log(p);
            }
            ref_h[t] += std::min(1.0, std::max(0.0, ent / std::log(static_cast<double>(K))));

            const int32_t* ref_e = (t == 0) ? (h_prev_exp.data() + s * K) : (h_raw_exp[s].data() + (t - 1) * K);
            int ov = 0;
            for (int k = 0; k < K; ++k) {
                int32_t ek = h_raw_exp[s][t * K + k];
                bool found = false;
                for (int j = 0; j < K; ++j) if (ref_e[j] == ek) found = true;
                if (found) ++ov;
            }
            ref_n[t] += 1.0 - static_cast<double>(ov) / static_cast<double>(K);
        }
    }
    for (int t = 0; t < T; ++t) {
        double d2 = 0.0, a2 = 0.0;
        for (int i = 0; i < kW; ++i) {
            double a = optc::loop_detail::bf16_to_f32_host(h_anc[t * kW + i]);
            double x = optc::loop_detail::bf16_to_f32_host(h_dx[t * kW + i]);
            d2 += (x - a) * (x - a);
            a2 += a * a;
        }
        ref_r[t] = std::min(1.0, std::sqrt(d2 / std::max(a2, 1e-6)));
    }

    // Allocate device buffers
    int32_t *d_prev = nullptr, *d_bexp = nullptr, *d_re = nullptr, *d_kh = nullptr;
    float   *d_rw = nullptr, *d_hsum = nullptr, *d_nsum = nullptr, *d_dists = nullptr;
    float   *d_dp1 = nullptr, *d_score = nullptr, *d_tau = nullptr;
    uint8_t *d_mask = nullptr;
    uint64_t *d_stats = nullptr;
    __nv_bfloat16 *d_anc = nullptr, *d_dx = nullptr, *d_sprev = nullptr;

    ck(cudaMalloc(&d_prev,  kSlots * K * sizeof(int32_t)), "malloc d_prev");
    ck(cudaMalloc(&d_bexp,  kSlots * T * K * sizeof(int32_t)), "malloc d_bexp");
    ck(cudaMalloc(&d_re,    T * K * sizeof(int32_t)), "malloc d_re");
    ck(cudaMalloc(&d_rw,    T * K * sizeof(float)), "malloc d_rw");
    ck(cudaMalloc(&d_hsum,  T * sizeof(float)), "malloc d_hsum");
    ck(cudaMalloc(&d_nsum,  T * sizeof(float)), "malloc d_nsum");
    ck(cudaMalloc(&d_dists, (T - 1) * kStride * sizeof(float)), "malloc d_dists");
    ck(cudaMalloc(&d_dp1,   T * sizeof(float)), "malloc d_dp1");
    ck(cudaMalloc(&d_score, T * sizeof(float)), "malloc d_score");
    ck(cudaMalloc(&d_mask,  T * sizeof(uint8_t)), "malloc d_mask");
    ck(cudaMalloc(&d_kh,    sizeof(int32_t)), "malloc d_kh");
    ck(cudaMalloc(&d_tau,   sizeof(float)), "malloc d_tau");
    ck(cudaMalloc(&d_stats, 4 * sizeof(uint64_t)), "malloc d_stats");
    ck(cudaMalloc(&d_anc,   T * kW * sizeof(__nv_bfloat16)), "malloc d_anc");
    ck(cudaMalloc(&d_dx,    T * kW * sizeof(__nv_bfloat16)), "malloc d_dx");
    ck(cudaMalloc(&d_sprev, T * kW * sizeof(__nv_bfloat16)), "malloc d_sprev");

    ck(cudaMemcpy(d_prev,  h_prev_exp.data(), kSlots * K * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D prev");
    ck(cudaMemcpy(d_dists, h_dists.data(), h_dists.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D dists");
    ck(cudaMemcpy(d_anc,   h_anc.data(), h_anc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D anc");
    ck(cudaMemcpy(d_dx,    h_dx.data(), h_dx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D dx");
    ck(cudaMemcpy(d_sprev, h_sprev.data(), h_sprev.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D sprev");
    ck(cudaMemset(d_stats, 0, 4 * sizeof(uint64_t)), "memset stats");

    optc::loop_kernels::loop_gate_extract_draft_p1_kernel<<<1, 32>>>(
        d_dists, kStride, kDistK, T - 1, T, d_dp1);
    for (int s = 0; s < kSlots; ++s) {
        ck(cudaMemcpy(d_re, h_raw_exp[s].data(), T * K * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D re");
        ck(cudaMemcpy(d_rw, h_raw_w[s].data(),   T * K * sizeof(float),   cudaMemcpyHostToDevice), "H2D rw");
        optc::loop_kernels::loop_gate_accum_router_kernel<<<T, 32>>>(
            d_re, d_rw, d_prev, d_bexp, d_hsum, d_nsum, T, K, s, T, /*update_prev_inplace=*/0);
    }

    const float tau0 = 0.45f;
    const float wH = 0.45f, wN = 0.25f, wD = 0.30f, wR = 0.15f;
    const float target_rate = 0.20f, pi_lr = 0.05f;
    ck(cudaMemcpy(d_tau, &tau0, sizeof(float), cudaMemcpyHostToDevice), "H2D tau");

    optc::loop_kernels::loop_gate_eval_and_set_cond_kernel<<<1, 256>>>(
        d_dx, d_anc, d_hsum, d_nsum, d_dp1, d_score, d_mask, d_kh, d_tau, d_stats,
        T, kSlots, /*Hybrid*/0, wH, wN, wD, wR, target_rate, pi_lr, /*use_cond=*/0);
    ck(cudaDeviceSynchronize(), "sync eval");

    std::vector<float> h_score(T);
    std::vector<uint8_t> h_mask(T);
    int32_t h_kh = -1;
    float h_tau_after = 0.0f;
    uint64_t h_stats[4] = {};
    ck(cudaMemcpy(h_score.data(), d_score, T * sizeof(float), cudaMemcpyDeviceToHost), "D2H score");
    ck(cudaMemcpy(h_mask.data(),  d_mask,  T * sizeof(uint8_t), cudaMemcpyDeviceToHost), "D2H mask");
    ck(cudaMemcpy(&h_kh,          d_kh,    sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H kh");
    ck(cudaMemcpy(&h_tau_after,   d_tau,   sizeof(float), cudaMemcpyDeviceToHost), "D2H tau");
    ck(cudaMemcpy(h_stats,        d_stats, 4 * sizeof(uint64_t), cudaMemcpyDeviceToHost), "D2H stats");

    int ref_kh = 0;
    for (int t = 0; t < T; ++t) {
        const double h_avg = ref_h[t] / kSlots;
        const double n_avg = ref_n[t] / kSlots;
        const bool has_p1 = (ref_p1[t] >= 0.0);
        const double eff_wd = has_p1 ? wD : 0.0;
        const double u_dr = has_p1 ? (1.0 - ref_p1[t]) : 0.0;
        const double ref_s = (wH * h_avg + wN * n_avg + wR * ref_r[t] + eff_wd * u_dr) / (wH + wN + wR + eff_wd);
        const double err = std::fabs(static_cast<double>(h_score[t]) - ref_s);
        CHECK_TRUE(err < 1e-4, "score[%d] mismatch: gpu=%.6f ref=%.6f err=%.6g", t, h_score[t], ref_s, err);
        const uint8_t ref_m = (ref_s >= tau0) ? 1u : 0u;
        CHECK_TRUE(h_mask[t] == ref_m, "mask[%d] mismatch: gpu=%u ref=%u", t, h_mask[t], ref_m);
        ref_kh += ref_m;
    }
    CHECK_TRUE(h_mask[0] == 0u && h_mask[2] == 0u, "expected t=0,2 Easy (0), got %u,%u", h_mask[0], h_mask[2]);
    CHECK_TRUE(h_kh == ref_kh && h_kh > 0 && h_kh < T, "k_hard mismatch: gpu=%d ref=%d", h_kh, ref_kh);
    const float ref_tau_after = std::min(0.98f, std::max(0.05f, tau0 + pi_lr * ((ref_kh > 0 ? 1.0f : 0.0f) - target_rate)));
    CHECK_TRUE(std::fabs(h_tau_after - ref_tau_after) < 1e-5f, "PI tau mismatch: gpu=%.6f ref=%.6f", h_tau_after, ref_tau_after);
    CHECK_TRUE(h_stats[0] == T && h_stats[1] == static_cast<uint64_t>(ref_kh) && h_stats[2] == 0 && h_stats[3] == 1,
               "stats mismatch: [%llu, %llu, %llu, %llu]",
               static_cast<unsigned long long>(h_stats[0]), static_cast<unsigned long long>(h_stats[1]),
               static_cast<unsigned long long>(h_stats[2]), static_cast<unsigned long long>(h_stats[3]));

    // Verify restore_easy_dX: Easy rows (mask==0) == h_sprev bit-exact; Hard rows (mask==1) == h_dx bit-exact!
    optc::loop_kernels::loop_gate_restore_easy_dX_kernel<<<dim3(T, 4), 256>>>(d_dx, d_sprev, d_mask, T);
    ck(cudaDeviceSynchronize(), "sync restore");
    std::vector<uint16_t> h_dx_out(T * kW);
    ck(cudaMemcpy(h_dx_out.data(), d_dx, T * kW * sizeof(uint16_t), cudaMemcpyDeviceToHost), "D2H dx_out");
    for (int t = 0; t < T; ++t) {
        const auto& exp_vec = (h_mask[t] == 0u) ? h_sprev : h_dx;
        for (int i = 0; i < kW; ++i) {
            CHECK_TRUE(h_dx_out[t * kW + i] == exp_vec[t * kW + i],
                       "restore_easy_dX bit mismatch at t=%d i=%d", t, i);
        }
    }

    // Verify commit_prev_exp copies t = n_commit - 1 into d_prev
    const int n_commit = 3;
    optc::loop_kernels::loop_gate_commit_prev_exp_kernel<<<kSlots, 32>>>(d_bexp, d_prev, nullptr, n_commit, T);
    ck(cudaDeviceSynchronize(), "sync commit_prev");
    std::vector<int32_t> h_prev_after(kSlots * K);
    ck(cudaMemcpy(h_prev_after.data(), d_prev, kSlots * K * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H prev");
    for (int s = 0; s < kSlots; ++s) {
        for (int k = 0; k < K; ++k) {
            CHECK_TRUE(h_prev_after[s * K + k] == h_raw_exp[s][(n_commit - 1) * K + k],
                       "commit_prev_exp mismatch at slot=%d k=%d", s, k);
        }
    }

    cudaFree(d_prev); cudaFree(d_bexp); cudaFree(d_re); cudaFree(d_rw);
    cudaFree(d_hsum); cudaFree(d_nsum); cudaFree(d_dists); cudaFree(d_dp1);
    cudaFree(d_score); cudaFree(d_mask); cudaFree(d_kh); cudaFree(d_tau);
    cudaFree(d_stats); cudaFree(d_anc); cudaFree(d_dx); cudaFree(d_sprev);
    std::printf("[PASS] test_gate_kernels_fp64_parity (H/N/drift/draft-p1/PI/restore/commit)\n");
}

// Test 2: Single static CUDA Graph with mutually-exclusive `cudaGraphCondTypeIf` (if_pass2_h / if_mirror_h)
void test_cuda_graph_conditional_branching() {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    constexpr int T = 4;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "create stream");

    float *d_hsum = nullptr, *d_nsum = nullptr, *d_score = nullptr, *d_tau = nullptr;
    uint8_t *d_mask = nullptr;
    int32_t *d_kh = nullptr, *d_p2_cnt = nullptr, *d_mr_cnt = nullptr;
    ck(cudaMalloc(&d_hsum,   T * sizeof(float)), "malloc hsum");
    ck(cudaMalloc(&d_nsum,   T * sizeof(float)), "malloc nsum");
    ck(cudaMalloc(&d_score,  T * sizeof(float)), "malloc score");
    ck(cudaMalloc(&d_tau,    sizeof(float)), "malloc tau");
    ck(cudaMalloc(&d_mask,   T * sizeof(uint8_t)), "malloc mask");
    ck(cudaMalloc(&d_kh,     sizeof(int32_t)), "malloc kh");
    ck(cudaMalloc(&d_p2_cnt, sizeof(int32_t)), "malloc p2_cnt");
    ck(cudaMalloc(&d_mr_cnt, sizeof(int32_t)), "malloc mr_cnt");

    std::vector<float> h_val(T, 2.0f); // avg = 0.5 across 4 layers
    ck(cudaMemcpy(d_hsum, h_val.data(), T * sizeof(float), cudaMemcpyHostToDevice), "H2D hsum");
    ck(cudaMemcpy(d_nsum, h_val.data(), T * sizeof(float), cudaMemcpyHostToDevice), "H2D nsum");
    ck(cudaMemset(d_p2_cnt, 0, sizeof(int32_t)), "memset p2");
    ck(cudaMemset(d_mr_cnt, 0, sizeof(int32_t)), "memset mr");

    cudaGraph_t root_g = nullptr;
    ck(cudaGraphCreate(&root_g, 0), "graph create");
    cudaGraphConditionalHandle if_pass2_h = 0, if_mirror_h = 0;
    ck(cudaGraphConditionalHandleCreate(&if_pass2_h,  root_g, 0u, cudaGraphCondAssignDefault), "h pass2");
    ck(cudaGraphConditionalHandleCreate(&if_mirror_h, root_g, 0u, cudaGraphCondAssignDefault), "h mirror");

    cudaGraph_t cap_out = nullptr;
    ck(cudaStreamBeginCaptureToGraph(st, root_g, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal), "begin cap");
    optc::loop_kernels::loop_gate_eval_and_set_cond_kernel<<<1, 256, 0, st>>>(
        nullptr, nullptr, d_hsum, d_nsum, nullptr, d_score, d_mask, d_kh, d_tau, nullptr,
        T, 4, /*Router*/1, 0.5f, 0.5f, 0.0f, 0.0f, -1.0f, 0.0f, /*use_cond=*/1,
        if_pass2_h, if_mirror_h);

    cudaStreamCaptureStatus cap_st{};
    cudaGraph_t cap_g = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* ed = nullptr;
    size_t nd = 0;
    ck(cudaStreamGetCaptureInfo(st, &cap_st, nullptr, &cap_g, &deps, &ed, &nd), "get cap info");
    cudaStreamCaptureMode saved = cudaStreamCaptureModeRelaxed;
    ck(cudaThreadExchangeStreamCaptureMode(&saved), "relax");

    cudaGraphNodeParams p2_np{};
    p2_np.type = cudaGraphNodeTypeConditional;
    p2_np.conditional.handle = if_pass2_h;
    p2_np.conditional.type   = cudaGraphCondTypeIf;
    p2_np.conditional.size   = 1;
    cudaGraphNode_t p2_node = nullptr;
    ck(cudaGraphAddNode(&p2_node, cap_g, deps, ed, nd, &p2_np), "add p2 if");

    cudaGraphNodeParams mr_np{};
    mr_np.type = cudaGraphNodeTypeConditional;
    mr_np.conditional.handle = if_mirror_h;
    mr_np.conditional.type   = cudaGraphCondTypeIf;
    mr_np.conditional.size   = 1;
    cudaGraphNode_t mr_node = nullptr;
    ck(cudaGraphAddNode(&mr_node, cap_g, &p2_node, nullptr, 1, &mr_np), "add mr if");

    ck(cudaThreadExchangeStreamCaptureMode(&saved), "restore");
    ck(cudaStreamUpdateCaptureDependencies(st, &mr_node, nullptr, 1, cudaStreamSetCaptureDependencies), "upd deps");
    ck(cudaStreamEndCapture(st, &cap_out), "end root cap");

    // Populate child graphs (with dual-stream st_main + st_aux fork/join inside Pass-2 If!)
    cudaStream_t st_aux = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    ck(cudaStreamCreate(&st_aux), "create st_aux");
    ck(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "ev_fork");
    ck(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming), "ev_join");

    ck(cudaStreamBeginCaptureToGraph(st, p2_np.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeGlobal), "cap p2");
    ck(cudaEventRecord(ev_fork, st), "fork rec");
    ck(cudaStreamWaitEvent(st_aux, ev_fork, 0), "aux wait");
    inc_counter_kernel<<<1, 1, 0, st_aux>>>(d_p2_cnt, 1);
    ck(cudaEventRecord(ev_join, st_aux), "join rec");
    ck(cudaStreamWaitEvent(st, ev_join, 0), "main wait");
    ck(cudaStreamEndCapture(st, &cap_out), "end p2");

    ck(cudaStreamBeginCaptureToGraph(st, mr_np.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeGlobal), "cap mr");
    inc_counter_kernel<<<1, 1, 0, st>>>(d_mr_cnt, 1);
    ck(cudaStreamEndCapture(st, &cap_out), "end mr");

    cudaGraphExec_t exec = nullptr;
    ck(cudaGraphInstantiate(&exec, root_g, nullptr, nullptr, 0), "instantiate");
    ck(cudaGraphDestroy(root_g), "destroy");

    // Launch 1: tau = 0.90 (score=0.5 < 0.9 -> k_hard=0 -> mirror runs, pass2 skipped!)
    float tau = 0.90f;
    ck(cudaMemcpyAsync(d_tau, &tau, sizeof(float), cudaMemcpyHostToDevice, st), "H2D tau1");
    ck(cudaGraphLaunch(exec, st), "launch 1");
    // Launch 2: tau = 0.20 (score=0.5 >= 0.2 -> k_hard=4 -> pass2 runs on dual-stream, mirror skipped!)
    tau = 0.20f;
    ck(cudaMemcpyAsync(d_tau, &tau, sizeof(float), cudaMemcpyHostToDevice, st), "H2D tau2");
    ck(cudaGraphLaunch(exec, st), "launch 2");
    // Launch 3: tau = 10.0 (forced all-0 -> mirror runs)
    tau = 10.0f;
    ck(cudaMemcpyAsync(d_tau, &tau, sizeof(float), cudaMemcpyHostToDevice, st), "H2D tau3");
    ck(cudaGraphLaunch(exec, st), "launch 3");
    // Launch 4: tau = -10.0 (forced all-1 -> pass2 runs)
    tau = -10.0f;
    ck(cudaMemcpyAsync(d_tau, &tau, sizeof(float), cudaMemcpyHostToDevice, st), "H2D tau4");
    ck(cudaGraphLaunch(exec, st), "launch 4");
    ck(cudaStreamSynchronize(st), "sync launches");

    int32_t h_p2 = 0, h_mr = 0;
    ck(cudaMemcpy(&h_p2, d_p2_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H p2");
    ck(cudaMemcpy(&h_mr, d_mr_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H mr");
    CHECK_TRUE(h_p2 == 2 && h_mr == 2, "expected p2=2 mr=2 across 4 launches, got p2=%d mr=%d", h_p2, h_mr);

    cudaGraphExecDestroy(exec);
    cudaEventDestroy(ev_fork); cudaEventDestroy(ev_join);
    cudaStreamDestroy(st_aux); cudaStreamDestroy(st);
    cudaFree(d_hsum); cudaFree(d_nsum); cudaFree(d_score); cudaFree(d_tau);
    cudaFree(d_mask); cudaFree(d_kh); cudaFree(d_p2_cnt); cudaFree(d_mr_cnt);
    std::printf("[PASS] test_cuda_graph_conditional_branching (single static graph + dual-stream st_aux fork-join)\n");
#else
    std::printf("[SKIP] test_cuda_graph_conditional_branching (requires CUDA >= 12.4)\n");
#endif
}

// Test 3: Edge cases — T_verify=48 (>32) draft-p1, all-zero greedy probs -> -1.0f, auto-clear after eval,
//         and `tail_pages == 1` 512-token boundary straddle (`pos = 511, 512`) in QSA mirror.
void test_edge_case_invariants() {
    // 3a) T_verify = 48 draft-p1 + all-zero greedy slot + auto-clear after eval
    constexpr int T48 = 48;
    constexpr int kStride = 33, kDistK = 16;
    std::vector<float> h_dists(T48 * kStride, 0.0f);
    for (int t = 0; t < T48 - 1; ++t) {
        if (t == 5) continue; // leave slot 5 all-zero (greedy empty probs) -> must emit -1.0f!
        h_dists[t * kStride + 0] = 0.80f;
        h_dists[t * kStride + 1] = 0.20f;
    }
    float *d_dists = nullptr, *d_dp1 = nullptr, *d_score = nullptr, *d_tau = nullptr;
    uint8_t *d_mask = nullptr;
    ck(cudaMalloc(&d_dists, h_dists.size() * sizeof(float)), "d_dists");
    ck(cudaMalloc(&d_dp1,   T48 * sizeof(float)), "d_dp1");
    ck(cudaMalloc(&d_score, T48 * sizeof(float)), "d_score");
    ck(cudaMalloc(&d_mask,  T48 * sizeof(uint8_t)), "d_mask");
    ck(cudaMalloc(&d_tau,   sizeof(float)), "d_tau");
    ck(cudaMemcpy(d_dists, h_dists.data(), h_dists.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D dists48");
    const float tau = 0.55f;
    ck(cudaMemcpy(d_tau, &tau, sizeof(float), cudaMemcpyHostToDevice), "H2D tau48");

    optc::loop_kernels::loop_gate_extract_draft_p1_kernel<<<1, 32>>>(
        d_dists, kStride, kDistK, T48 - 1, T48, d_dp1);
    ck(cudaDeviceSynchronize(), "sync dp1_48");

    std::vector<float> h_dp1(T48, 0.0f);
    ck(cudaMemcpy(h_dp1.data(), d_dp1, T48 * sizeof(float), cudaMemcpyDeviceToHost), "D2H dp1_48");
    CHECK_TRUE(h_dp1[5] == -1.0f, "all-zero greedy slot 5 expected -1.0f, got %.4f", h_dp1[5]);
    CHECK_TRUE(h_dp1[47] == -1.0f, "bonus slot 47 expected -1.0f, got %.4f", h_dp1[47]);
    CHECK_TRUE(std::fabs(h_dp1[40] - 0.80f) < 1e-5f, "slot 40 (>32) expected 0.80, got %.4f", h_dp1[40]);

    // Consuming eval must auto-clear ALL 48 draft_p1 slots back to -1.0f
    optc::loop_kernels::loop_gate_eval_and_set_cond_kernel<<<1, 256>>>(
        nullptr, nullptr, nullptr, nullptr, d_dp1, d_score, d_mask, nullptr, d_tau, nullptr,
        T48, 4, /*Hybrid*/0, 0.45f, 0.25f, 0.30f, 0.0f, -1.0f, 0.0f, 0);
    ck(cudaDeviceSynchronize(), "sync eval48");
    ck(cudaMemcpy(h_dp1.data(), d_dp1, T48 * sizeof(float), cudaMemcpyDeviceToHost), "D2H dp1_clear");
    for (int t = 0; t < T48; ++t) {
        CHECK_TRUE(h_dp1[t] == -1.0f, "draft_p1[%d] was not auto-cleared after eval (got %.4f)", t, h_dp1[t]);
    }
    cudaFree(d_dists); cudaFree(d_dp1); cudaFree(d_score); cudaFree(d_mask); cudaFree(d_tau);

    // 3b) `tail_pages == 1` straddling 512-token boundary (`pos = {511, 512}` -> lp=0 history, lp=1 tail)
    constexpr int T2 = 2, Hkv = 2, D = 256, kPages = 2;
    const size_t def_u32 = static_cast<size_t>(kPages) * Hkv * 128 * optc::kernels::qsa_defect::kDefectBlockU32;
    const size_t tail_el = static_cast<size_t>(1) * Hkv * 512 * D;
    std::vector<uint32_t> hDefs(def_u32, 0u), hDefd(def_u32, 0xAAAAAAAAu);
    std::vector<uint16_t> hKts(tail_el, 0u),  hKtd(tail_el, 0x7777u);
    std::vector<uint16_t> hVts(tail_el, 0u),  hVtd(tail_el, 0x8888u);
    std::vector<int32_t>  hTpid(1, -1), hPt = {0, 1}, hPos = {511, 512};

    // Populate lp=0 pos=511 in DEFECT history (blk=127, tb=3) and lp=1 pos=512 in tail (slot=0)
    for (int h = 0; h < Hkv; ++h) {
        size_t bi = (static_cast<size_t>(0) * Hkv + h) * 128 + 127;
        for (int i = 0; i < 16; ++i) {
            hDefs[bi * optc::kernels::qsa_defect::kDefectBlockU32 + 3 * 16 + i]      = 0x10000000u + h * 100 + i;
            hDefs[bi * optc::kernels::qsa_defect::kDefectBlockU32 + 64 + 3 * 16 + i] = 0x20000000u + h * 100 + i;
        }
        hDefs[bi * optc::kernels::qsa_defect::kDefectBlockU32 + 128 + 6] = 0x33330000u + h;
        hDefs[bi * optc::kernels::qsa_defect::kDefectBlockU32 + 128 + 7] = 0x44440000u + h;
        for (int d = 0; d < D; ++d) {
            hKts[(h * 512 + 0) * D + d] = static_cast<uint16_t>(0x3C00u + h * 10 + (d & 15));
            hVts[(h * 512 + 0) * D + d] = static_cast<uint16_t>(0x4000u + h * 10 + (d & 15));
        }
    }

    uint32_t *dDefs = nullptr, *dDefd = nullptr;
    __half *dKts = nullptr, *dKtd = nullptr, *dVts = nullptr, *dVtd = nullptr;
    int32_t *dTpid = nullptr, *dPt = nullptr, *dPos = nullptr;
    ck(cudaMalloc(&dDefs, def_u32 * 4), "dDefs"); ck(cudaMalloc(&dDefd, def_u32 * 4), "dDefd");
    ck(cudaMalloc(&dKts,  tail_el * 2), "dKts");  ck(cudaMalloc(&dKtd,  tail_el * 2), "dKtd");
    ck(cudaMalloc(&dVts,  tail_el * 2), "dVts");  ck(cudaMalloc(&dVtd,  tail_el * 2), "dVtd");
    ck(cudaMalloc(&dTpid, 4), "dTpid"); ck(cudaMalloc(&dPt, 8), "dPt"); ck(cudaMalloc(&dPos, 8), "dPos");
    ck(cudaMemcpy(dDefs, hDefs.data(), def_u32 * 4, cudaMemcpyHostToDevice), "H2D Defs");
    ck(cudaMemcpy(dDefd, hDefd.data(), def_u32 * 4, cudaMemcpyHostToDevice), "H2D Defd");
    ck(cudaMemcpy(dKts,  hKts.data(),  tail_el * 2, cudaMemcpyHostToDevice), "H2D Kts");
    ck(cudaMemcpy(dKtd,  hKtd.data(),  tail_el * 2, cudaMemcpyHostToDevice), "H2D Ktd");
    ck(cudaMemcpy(dVts,  hVts.data(),  tail_el * 2, cudaMemcpyHostToDevice), "H2D Vts");
    ck(cudaMemcpy(dVtd,  hVtd.data(),  tail_el * 2, cudaMemcpyHostToDevice), "H2D Vtd");
    ck(cudaMemcpy(dTpid, hTpid.data(), 4, cudaMemcpyHostToDevice), "H2D Tpid");
    ck(cudaMemcpy(dPt,   hPt.data(),   8, cudaMemcpyHostToDevice), "H2D Pt");
    ck(cudaMemcpy(dPos,  hPos.data(),  8, cudaMemcpyHostToDevice), "H2D Pos");

    optc::optc_loop_gate_mirror_qsa_kv_idx_kernel<<<dim3(T2, Hkv + 1), 256>>>(
        nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, dDefs, dDefd,
        nullptr, nullptr, dKts, dKtd, dVts, dVtd, dTpid,
        nullptr, nullptr, dPt, dPos, nullptr,
        T2, Hkv, D, /*tail_pages=*/1, 128, 2047);
    ck(cudaDeviceSynchronize(), "sync straddle");

    ck(cudaMemcpy(hDefd.data(), dDefd, def_u32 * 4, cudaMemcpyDeviceToHost), "D2H Defd");
    ck(cudaMemcpy(hKtd.data(),  dKtd,  tail_el * 2, cudaMemcpyDeviceToHost), "D2H Ktd");
    ck(cudaMemcpy(hVtd.data(),  dVtd,  tail_el * 2, cudaMemcpyDeviceToHost), "D2H Vtd");
    ck(cudaMemcpy(hTpid.data(), dTpid, 4, cudaMemcpyDeviceToHost), "D2H Tpid");

    CHECK_TRUE(hTpid[0] == 1, "tail_page_ids[0] expected 1 after straddle, got %d", hTpid[0]);
    for (int h = 0; h < Hkv; ++h) {
        size_t bi = (static_cast<size_t>(0) * Hkv + h) * 128 + 127;
        CHECK_TRUE(hDefd[bi * optc::kernels::qsa_defect::kDefectBlockU32 + 3 * 16 + 0] == (0x10000000u + h * 100),
                   "pos=511 DEFECT history was not mirrored on tail_pages=1 straddle!");
        CHECK_TRUE(hKtd[(h * 512 + 0) * D + 0] == hKts[(h * 512 + 0) * D + 0] &&
                   hVtd[(h * 512 + 0) * D + 0] == hVts[(h * 512 + 0) * D + 0],
                   "pos=512 tail slot was not mirrored on tail_pages=1 straddle!");
        CHECK_TRUE(hKtd[(h * 512 + 511) * D + 0] == 0x7777u,
                   "pos=511 erroneously overwrote tail slot 511 on tail_pages=1 straddle!");
    }
    cudaFree(dDefs); cudaFree(dDefd); cudaFree(dKts); cudaFree(dKtd);
    cudaFree(dVts); cudaFree(dVtd); cudaFree(dTpid); cudaFree(dPt); cudaFree(dPos);
    std::printf("[PASS] test_edge_case_invariants (T=48 draft_p1, greedy zero->-1, auto-clear, tail_pages=1 straddle)\n");
}

// Test 4: Bit-exact Pass-0 -> Pass-1 GDN spec trace mirror & QSA KV+Indexer mirror (full & masked)
void test_pass0_to_pass1_mirror_kernels() {
    // 4a) GDN spec mirror: 4 core layers, T=6, spec_T_cap=16, mixed mask [0, 1, 0, 1, 0, 0]
    constexpr int kCoreGdn = 4;
    constexpr int kGdnBase0 = 2;
    constexpr int kGdnPass1 = 10;
    constexpr int kTotalGdn = 14;
    constexpr int T = 6;
    constexpr int kCap = 16;
    constexpr int C_k = 2048, C_v = 4096, C_qkv = 2 * C_k + C_v, Hv = 32;

    std::vector<uint16_t> hK(kTotalGdn * kCap * C_k, 0x1111u);
    std::vector<uint16_t> hV(kTotalGdn * kCap * C_v, 0x2222u);
    std::vector<uint16_t> hC(kTotalGdn * kCap * C_qkv, 0x3333u);
    std::vector<float>    hD(kTotalGdn * kCap * Hv, 1.5f);
    std::vector<float>    hB(kTotalGdn * kCap * Hv, 0.25f);
    for (int r = 0; r < kCoreGdn; ++r) {
        int gi0 = kGdnBase0 + r;
        int gi1 = kGdnPass1 + r;
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < C_k; ++i)   hK[(gi0 * kCap + t) * C_k + i]   = static_cast<uint16_t>(0x4000u + r * 100 + t * 7 + (i & 31));
            for (int i = 0; i < C_v; ++i)   hV[(gi0 * kCap + t) * C_v + i]   = static_cast<uint16_t>(0x5000u + r * 100 + t * 7 + (i & 31));
            for (int i = 0; i < C_qkv; ++i) hC[(gi0 * kCap + t) * C_qkv + i] = static_cast<uint16_t>(0x6000u + r * 100 + t * 7 + (i & 31));
            for (int i = 0; i < Hv; ++i) {
                hD[(gi0 * kCap + t) * Hv + i] = 10.0f + r + 0.1f * t + 0.001f * i;
                hB[(gi0 * kCap + t) * Hv + i] = 20.0f + r + 0.1f * t + 0.001f * i;
                hD[(gi1 * kCap + t) * Hv + i] = -99.0f;
                hB[(gi1 * kCap + t) * Hv + i] = -88.0f;
            }
            for (int i = 0; i < C_k; ++i)   hK[(gi1 * kCap + t) * C_k + i]   = 0xBEEFu;
            for (int i = 0; i < C_v; ++i)   hV[(gi1 * kCap + t) * C_v + i]   = 0xCAFEu;
            for (int i = 0; i < C_qkv; ++i) hC[(gi1 * kCap + t) * C_qkv + i] = 0xDEADu;
        }
    }
    const std::vector<uint8_t> hMask = {0u, 1u, 0u, 1u, 0u, 0u};

    __nv_bfloat16 *dK = nullptr, *dV = nullptr, *dC = nullptr;
    float *dD = nullptr, *dB = nullptr;
    uint8_t *dM = nullptr;
    ck(cudaMalloc(&dK, hK.size() * 2), "dK");
    ck(cudaMalloc(&dV, hV.size() * 2), "dV");
    ck(cudaMalloc(&dC, hC.size() * 2), "dC");
    ck(cudaMalloc(&dD, hD.size() * 4), "dD");
    ck(cudaMalloc(&dB, hB.size() * 4), "dB");
    ck(cudaMalloc(&dM, T), "dM");
    ck(cudaMemcpy(dK, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice), "H2D K");
    ck(cudaMemcpy(dV, hV.data(), hV.size() * 2, cudaMemcpyHostToDevice), "H2D V");
    ck(cudaMemcpy(dC, hC.data(), hC.size() * 2, cudaMemcpyHostToDevice), "H2D C");
    ck(cudaMemcpy(dD, hD.data(), hD.size() * 4, cudaMemcpyHostToDevice), "H2D D");
    ck(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice), "H2D B");
    ck(cudaMemcpy(dM, hMask.data(), T, cudaMemcpyHostToDevice), "H2D M");

    optc::optc_loop_gate_mirror_spec_gdn_kernel<<<dim3(kCoreGdn, T), 256>>>(
        dK, dV, dD, dB, dC, dM, kGdnBase0, kGdnPass1, kCoreGdn, T, kCap, C_k, C_v, C_qkv, Hv);
    ck(cudaDeviceSynchronize(), "sync gdn mirror");

    std::vector<uint16_t> outK(hK.size()), outV(hV.size()), outC(hC.size());
    std::vector<float> outD(hD.size()), outB(hB.size());
    ck(cudaMemcpy(outK.data(), dK, hK.size() * 2, cudaMemcpyDeviceToHost), "D2H K");
    ck(cudaMemcpy(outV.data(), dV, hV.size() * 2, cudaMemcpyDeviceToHost), "D2H V");
    ck(cudaMemcpy(outC.data(), dC, hC.size() * 2, cudaMemcpyDeviceToHost), "D2H C");
    ck(cudaMemcpy(outD.data(), dD, hD.size() * 4, cudaMemcpyDeviceToHost), "D2H D");
    ck(cudaMemcpy(outB.data(), dB, hB.size() * 4, cudaMemcpyDeviceToHost), "D2H B");

    for (int r = 0; r < kCoreGdn; ++r) {
        int gi0 = kGdnBase0 + r;
        int gi1 = kGdnPass1 + r;
        for (int t = 0; t < T; ++t) {
            const bool easy = (hMask[t] == 0u);
            for (int i = 0; i < C_k; ++i) {
                uint16_t exp = easy ? hK[(gi0 * kCap + t) * C_k + i] : 0xBEEFu;
                CHECK_TRUE(outK[(gi1 * kCap + t) * C_k + i] == exp, "GDN K mirror mismatch r=%d t=%d i=%d", r, t, i);
            }
            for (int i = 0; i < Hv; ++i) {
                float expD = easy ? hD[(gi0 * kCap + t) * Hv + i] : -99.0f;
                float expB = easy ? hB[(gi0 * kCap + t) * Hv + i] : -88.0f;
                CHECK_TRUE(outD[(gi1 * kCap + t) * Hv + i] == expD && outB[(gi1 * kCap + t) * Hv + i] == expB,
                           "GDN dec/beta mirror mismatch r=%d t=%d i=%d", r, t, i);
            }
        }
    }
    cudaFree(dK); cudaFree(dV); cudaFree(dC); cudaFree(dD); cudaFree(dB); cudaFree(dM);

    // 4b) QSA KV (K8V8 + idx_K_raw) mirror check with mixed mask
    constexpr int Hkv = 2, D = 256, kPages = 2, kIdxD = 128, kRingMask = 2047;
    std::vector<uint8_t>  hK8s(kPages * Hkv * 128 * 2048, 0), hK8d(kPages * Hkv * 128 * 2048, 0x5Au);
    std::vector<float>    hScs(kPages * Hkv * 128 * 8, 0.0f), hScd(kPages * Hkv * 128 * 8, -7.0f);
    std::vector<float>    hIxs(2048 * kIdxD, 0.0f), hIxd(2048 * kIdxD, -3.0f);
    std::vector<int32_t>  hPt = {1, 0}; // permuted page table to prove page_table lookup works!
    std::vector<int32_t>  hPos = {5, 6, 7, 513, 514, 515};
    for (int t = 0; t < T; ++t) {
        int pos = hPos[t];
        int phys = hPt[pos >> 9];
        int blk = (pos & 511) >> 2;
        int tb  = pos & 3;
        for (int h = 0; h < Hkv; ++h) {
            size_t bi = (static_cast<size_t>(phys) * Hkv + h) * 128 + blk;
            for (int d = 0; d < D; ++d) {
                hK8s[bi * 2048 + tb * D + d]        = static_cast<uint8_t>((t * 17 + h * 3 + d) & 0xFF);
                hK8s[bi * 2048 + 1024 + d * 4 + tb] = static_cast<uint8_t>((t * 29 + h * 5 + d) & 0xFF);
            }
            hScs[bi * 8 + tb]     = 1.25f + 0.1f * t + h;
            hScs[bi * 8 + 4 + tb] = 2.50f + 0.1f * t + h;
        }
        for (int d = 0; d < kIdxD; ++d) hIxs[(pos & kRingMask) * kIdxD + d] = 3.0f + t + 0.01f * d;
    }

    uint8_t *dK8s = nullptr, *dK8d = nullptr, *dMq = nullptr;
    float *dScs = nullptr, *dScd = nullptr, *dIxs = nullptr, *dIxd = nullptr;
    int32_t *dPt = nullptr, *dPos = nullptr;
    ck(cudaMalloc(&dK8s, hK8s.size()), "dK8s"); ck(cudaMalloc(&dK8d, hK8d.size()), "dK8d");
    ck(cudaMalloc(&dScs, hScs.size() * 4), "dScs"); ck(cudaMalloc(&dScd, hScd.size() * 4), "dScd");
    ck(cudaMalloc(&dIxs, hIxs.size() * 4), "dIxs"); ck(cudaMalloc(&dIxd, hIxd.size() * 4), "dIxd");
    ck(cudaMalloc(&dPt,  hPt.size() * 4), "dPt"); ck(cudaMalloc(&dPos, hPos.size() * 4), "dPos");
    ck(cudaMalloc(&dMq,  T), "dMq");
    ck(cudaMemcpy(dK8s, hK8s.data(), hK8s.size(), cudaMemcpyHostToDevice), "H2D K8s");
    ck(cudaMemcpy(dK8d, hK8d.data(), hK8d.size(), cudaMemcpyHostToDevice), "H2D K8d");
    ck(cudaMemcpy(dScs, hScs.data(), hScs.size() * 4, cudaMemcpyHostToDevice), "H2D Scs");
    ck(cudaMemcpy(dScd, hScd.data(), hScd.size() * 4, cudaMemcpyHostToDevice), "H2D Scd");
    ck(cudaMemcpy(dIxs, hIxs.data(), hIxs.size() * 4, cudaMemcpyHostToDevice), "H2D Ixs");
    ck(cudaMemcpy(dIxd, hIxd.data(), hIxd.size() * 4, cudaMemcpyHostToDevice), "H2D Ixd");
    ck(cudaMemcpy(dPt,  hPt.data(),  hPt.size() * 4,  cudaMemcpyHostToDevice), "H2D Pt");
    ck(cudaMemcpy(dPos, hPos.data(), hPos.size() * 4, cudaMemcpyHostToDevice), "H2D Pos");
    ck(cudaMemcpy(dMq,  hMask.data(), T, cudaMemcpyHostToDevice), "H2D Mq");

    optc::optc_loop_gate_mirror_qsa_kv_idx_kernel<<<dim3(T, Hkv + 1), 256>>>(
        nullptr, nullptr, nullptr, nullptr,
        dK8s, dK8d, nullptr, nullptr, nullptr, nullptr,
        dScs, dScd, nullptr, nullptr, nullptr, nullptr, nullptr,
        dIxs, dIxd, dPt, dPos, dMq,
        T, Hkv, D, /*tail_pages=*/0, kIdxD, kRingMask);
    ck(cudaDeviceSynchronize(), "sync qsa mirror");

    ck(cudaMemcpy(hK8d.data(), dK8d, hK8d.size(), cudaMemcpyDeviceToHost), "D2H K8d");
    ck(cudaMemcpy(hScd.data(), dScd, hScd.size() * 4, cudaMemcpyDeviceToHost), "D2H Scd");
    ck(cudaMemcpy(hIxd.data(), dIxd, hIxd.size() * 4, cudaMemcpyDeviceToHost), "D2H Ixd");

    for (int t = 0; t < T; ++t) {
        const bool easy = (hMask[t] == 0u);
        int pos = hPos[t];
        int phys = hPt[pos >> 9];
        int blk = (pos & 511) >> 2;
        int tb  = pos & 3;
        for (int h = 0; h < Hkv; ++h) {
            size_t bi = (static_cast<size_t>(phys) * Hkv + h) * 128 + blk;
            for (int d = 0; d < D; ++d) {
                uint8_t expK = easy ? hK8s[bi * 2048 + tb * D + d] : 0x5Au;
                uint8_t expV = easy ? hK8s[bi * 2048 + 1024 + d * 4 + tb] : 0x5Au;
                CHECK_TRUE(hK8d[bi * 2048 + tb * D + d] == expK && hK8d[bi * 2048 + 1024 + d * 4 + tb] == expV,
                           "QSA K8V8 mirror mismatch t=%d h=%d d=%d", t, h, d);
            }
            float expKs = easy ? hScs[bi * 8 + tb] : -7.0f;
            float expVs = easy ? hScs[bi * 8 + 4 + tb] : -7.0f;
            CHECK_TRUE(hScd[bi * 8 + tb] == expKs && hScd[bi * 8 + 4 + tb] == expVs,
                       "QSA sc mirror mismatch t=%d h=%d", t, h);
        }
        for (int d = 0; d < kIdxD; ++d) {
            float expI = easy ? hIxs[(pos & kRingMask) * kIdxD + d] : -3.0f;
            CHECK_TRUE(hIxd[(pos & kRingMask) * kIdxD + d] == expI, "QSA idx K_raw mirror mismatch t=%d d=%d", t, d);
        }
    }
    cudaFree(dK8s); cudaFree(dK8d); cudaFree(dScs); cudaFree(dScd);
    cudaFree(dIxs); cudaFree(dIxd); cudaFree(dPt); cudaFree(dPos); cudaFree(dMq);

    // 3) Calibrated DEFECT DKM1 codebook re-encoding mirror:
    //    Pass-0 and Pass-1 have DISTINCT per-slot codebooks (cb_dst is a cyclic permutation of cb_src).
    //    Verify that mirrored easy tokens decode to the EXACT same 2D centroids under cb_dst,
    //    V + Meta are preserved bit-for-bit, and hard tokens in Def_dst are untouched!
    {
        constexpr int kCbElems = optc::kernels::qsa_defect::kCodebookElemsPerHkv; // 128*16 = 2048
        constexpr int kBlkU32  = optc::kernels::qsa_defect::kDefectBlockU32;      // 136
        std::vector<__half2> hCbSrc(static_cast<size_t>(Hkv) * kCbElems);
        std::vector<__half2> hCbDst(static_cast<size_t>(Hkv) * kCbElems);
        for (int h = 0; h < Hkv; ++h) {
            for (int p = 0; p < 128; ++p) {
                for (int k = 0; k < 16; ++k) {
                    const float x = -1.5f + 0.2f * static_cast<float>(k) + 0.001f * static_cast<float>(p);
                    const float y =  1.2f - 0.15f * static_cast<float>(k) + 0.002f * static_cast<float>(h);
                    const __half2 c = __floats2half2_rn(x, y);
                    hCbSrc[static_cast<size_t>(h) * kCbElems + p * 16 + k] = c;
                    // Cyclic permutation shift by (3 + h + (p & 3)) so raw byte copy would decode wrong centroids!
                    const int dst_k = (k + 3 + h + (p & 3)) & 15;
                    hCbDst[static_cast<size_t>(h) * kCbElems + p * 16 + dst_k] = c;
                }
            }
        }
        const size_t def_u32_n = static_cast<size_t>(2) * Hkv * 128 * kBlkU32;
        std::vector<uint32_t> hDefSrc(def_u32_n, 0u);
        std::vector<uint32_t> hDefDst(def_u32_n, 0xDEADBEEFu);
        for (int t = 0; t < T; ++t) {
            const int pos  = hPos[t];
            const int phys = hPt[pos >> 9];
            const int blk  = (pos & 511) >> 2;
            const int tb   = pos & 3;
            for (int h = 0; h < Hkv; ++h) {
                const size_t bi = (static_cast<size_t>(phys) * Hkv + h) * 128 + blk;
                uint32_t* bs = hDefSrc.data() + bi * kBlkU32;
                // Pack 32 lanes x 4 nibbles = 128 4-bit centroid indices into 16 u32 words
                for (int w = 0; w < 16; ++w) {
                    const int lane0 = w * 2 + 0;
                    const int lane1 = w * 2 + 1;
                    uint32_t u0 = 0u, u1 = 0u;
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t c0 = static_cast<uint32_t>((t * 5 + h * 3 + lane0 * 4 + s) & 15);
                        const uint32_t c1 = static_cast<uint32_t>((t * 5 + h * 3 + lane1 * 4 + s) & 15);
                        u0 |= (c0 << (4 * s));
                        u1 |= (c1 << (4 * s));
                    }
                    bs[optc::kernels::qsa_defect::kDefectKOffU32 + tb * 16 + w] = u0 | (u1 << 16);
                    bs[optc::kernels::qsa_defect::kDefectVOffU32 + tb * 16 + w] = 0x10203040u ^ static_cast<uint32_t>(t * 17 + h * 7 + w);
                }
                bs[optc::kernels::qsa_defect::kDefectMetaOffU32 + tb * 2 + 0] = 0x3C003C00u ^ static_cast<uint32_t>(t + h);
                bs[optc::kernels::qsa_defect::kDefectMetaOffU32 + tb * 2 + 1] = 0x40004000u ^ static_cast<uint32_t>(t * 3 + h);
            }
        }
        uint32_t *dDefS = nullptr, *dDefD = nullptr;
        __half2 *dCbS = nullptr, *dCbD = nullptr;
        int32_t *dPt2 = nullptr, *dPos2 = nullptr;
        uint8_t *dMq2 = nullptr;
        ck(cudaMalloc(&dDefS, def_u32_n * sizeof(uint32_t)), "dDefS");
        ck(cudaMalloc(&dDefD, def_u32_n * sizeof(uint32_t)), "dDefD");
        ck(cudaMalloc(&dCbS, hCbSrc.size() * sizeof(__half2)), "dCbS");
        ck(cudaMalloc(&dCbD, hCbDst.size() * sizeof(__half2)), "dCbD");
        ck(cudaMalloc(&dPt2, hPt.size() * 4), "dPt2");
        ck(cudaMalloc(&dPos2, hPos.size() * 4), "dPos2");
        ck(cudaMalloc(&dMq2, T), "dMq2");
        ck(cudaMemcpy(dDefS, hDefSrc.data(), def_u32_n * sizeof(uint32_t), cudaMemcpyHostToDevice), "H2D DefS");
        ck(cudaMemcpy(dDefD, hDefDst.data(), def_u32_n * sizeof(uint32_t), cudaMemcpyHostToDevice), "H2D DefD");
        ck(cudaMemcpy(dCbS, hCbSrc.data(), hCbSrc.size() * sizeof(__half2), cudaMemcpyHostToDevice), "H2D CbS");
        ck(cudaMemcpy(dCbD, hCbDst.data(), hCbDst.size() * sizeof(__half2), cudaMemcpyHostToDevice), "H2D CbD");
        ck(cudaMemcpy(dPt2, hPt.data(), hPt.size() * 4, cudaMemcpyHostToDevice), "H2D Pt2");
        ck(cudaMemcpy(dPos2, hPos.data(), hPos.size() * 4, cudaMemcpyHostToDevice), "H2D Pos2");
        ck(cudaMemcpy(dMq2, hMask.data(), T, cudaMemcpyHostToDevice), "H2D Mq2");

        optc::optc_loop_gate_mirror_qsa_kv_idx_kernel<<<dim3(T, Hkv + 1), 256>>>(
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, dDefS, dDefD,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, dPt2, dPos2, dMq2,
            T, Hkv, D, /*tail_pages=*/0, kIdxD, kRingMask, dCbS, dCbD);
        ck(cudaDeviceSynchronize(), "sync defect cb mirror");
        ck(cudaMemcpy(hDefDst.data(), dDefD, def_u32_n * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H DefD");

        for (int t = 0; t < T; ++t) {
            const bool easy = (hMask[t] == 0u);
            const int pos   = hPos[t];
            const int phys  = hPt[pos >> 9];
            const int blk   = (pos & 511) >> 2;
            const int tb    = pos & 3;
            for (int h = 0; h < Hkv; ++h) {
                const size_t bi = (static_cast<size_t>(phys) * Hkv + h) * 128 + blk;
                const uint32_t* bs = hDefSrc.data() + bi * kBlkU32;
                const uint32_t* bd = hDefDst.data() + bi * kBlkU32;
                for (int w = 0; w < 16; ++w) {
                    if (!easy) {
                        CHECK_TRUE(bd[optc::kernels::qsa_defect::kDefectKOffU32 + tb * 16 + w] == 0xDEADBEEFu &&
                                   bd[optc::kernels::qsa_defect::kDefectVOffU32 + tb * 16 + w] == 0xDEADBEEFu,
                                   "DEFECT hard token unexpectedly overwritten t=%d h=%d w=%d", t, h, w);
                    } else {
                        CHECK_TRUE(bd[optc::kernels::qsa_defect::kDefectVOffU32 + tb * 16 + w] ==
                                   bs[optc::kernels::qsa_defect::kDefectVOffU32 + tb * 16 + w],
                                   "DEFECT V mirror mismatch t=%d h=%d w=%d", t, h, w);
                        const uint32_t wd = bd[optc::kernels::qsa_defect::kDefectKOffU32 + tb * 16 + w];
                        const uint32_t ws = bs[optc::kernels::qsa_defect::kDefectKOffU32 + tb * 16 + w];
                        for (int half = 0; half < 2; ++half) {
                            const int lane = w * 2 + half;
                            const uint32_t ud = (half == 0) ? (wd & 0xFFFFu) : (wd >> 16);
                            const uint32_t us = (half == 0) ? (ws & 0xFFFFu) : (ws >> 16);
                            for (int s = 0; s < 4; ++s) {
                                const int p = lane * 4 + s;
                                const int ks = static_cast<int>((us >> (4 * s)) & 0xFu);
                                const int kd = static_cast<int>((ud >> (4 * s)) & 0xFu);
                                const int exp_kd = (ks + 3 + h + (p & 3)) & 15;
                                CHECK_TRUE(kd == exp_kd,
                                           "DEFECT DKM1 re-encode mismatch t=%d h=%d p=%d: got %d exp %d (src=%d)",
                                           t, h, p, kd, exp_kd, ks);
                            }
                        }
                    }
                }
                for (int m = 0; m < 2; ++m) {
                    const uint32_t expM = easy ? bs[optc::kernels::qsa_defect::kDefectMetaOffU32 + tb * 2 + m] : 0xDEADBEEFu;
                    CHECK_TRUE(bd[optc::kernels::qsa_defect::kDefectMetaOffU32 + tb * 2 + m] == expM,
                               "DEFECT Meta mirror mismatch t=%d h=%d m=%d", t, h, m);
                }
            }
        }
        cudaFree(dDefS); cudaFree(dDefD); cudaFree(dCbS); cudaFree(dCbD);
        cudaFree(dPt2); cudaFree(dPos2); cudaFree(dMq2);
    }
    std::printf("[PASS] test_pass0_to_pass1_mirror_kernels (GDN spec trace + QSA K8V8/idx + DEFECT DKM1 codebook re-encode mirror)\n");
}

// Test 5: 3-Tier Elastic Gate (Pass-1 -> Pass-2 -> Pass-3) FP64 parity:
//   - Cross-pass routing churn (`cross_pass_ref = 1`, Pass-1 experts vs saved Pass-0 `batch_exp`),
//   - Pass-0 -> Pass-1 convergence delta `||dX_p1 - d_s_prev|| / ||d_s_prev||`,
//   - `draft_p1` auto-clear + stage-2 forwarding (`draft_p1_stage2`),
//   - `tau3` PI update & 6-counter telemetry accuracy!
void test_3tier_elastic_gate_fp64_parity() {
    constexpr int T = 4;
    constexpr int K = 8;
    constexpr int kSlots = 4;
    constexpr int kW = optc::kLoopStreamWidth;

    std::mt19937 rng(20270101u);
    std::uniform_real_distribution<float> ubf(-1.2f, 1.2f);

    std::vector<int32_t> h_prev(kSlots * K, 0);
    std::vector<std::vector<int32_t>> h_p0_exp(kSlots, std::vector<int32_t>(T * K));
    std::vector<std::vector<float>>   h_p0_w(kSlots, std::vector<float>(T * K));
    std::vector<std::vector<int32_t>> h_p1_exp(kSlots, std::vector<int32_t>(T * K));
    std::vector<std::vector<float>>   h_p1_w(kSlots, std::vector<float>(T * K));

    for (int s = 0; s < kSlots; ++s) {
        for (int k = 0; k < K; ++k) h_prev[s * K + k] = k;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                h_p0_exp[s][t * K + k] = (s * 16 + t * 8 + k) % 128;
                h_p0_w[s][t * K + k]   = 1.0f / static_cast<float>(K); // high entropy in Pass 0
                // t=0,2 converge in Pass 1 (same experts as Pass 0, peaked weights); t=1,3 churn all 8 experts!
                if (t == 0 || t == 2) {
                    h_p1_exp[s][t * K + k] = h_p0_exp[s][t * K + k];
                    h_p1_w[s][t * K + k]   = (k == 0) ? 0.97f : (0.03f / 7.0f);
                } else {
                    h_p1_exp[s][t * K + k] = (h_p0_exp[s][t * K + k] + 64) % 128;
                    h_p1_w[s][t * K + k]   = 1.0f / static_cast<float>(K);
                }
            }
        }
    }

    std::vector<uint16_t> h_anc(T * kW), h_p0(T * kW), h_p1(T * kW);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < kW; ++i) {
            const float a = ubf(rng);
            const float p0 = a + 0.5f * ubf(rng);
            const float conv_d = (t == 0 || t == 2) ? 0.01f * ubf(rng) : 0.9f * ubf(rng);
            h_anc[t * kW + i] = optc::loop_detail::f32_to_bf16_rn_host(a);
            h_p0[t * kW + i]  = optc::loop_detail::f32_to_bf16_rn_host(p0);
            h_p1[t * kW + i]  = optc::loop_detail::f32_to_bf16_rn_host(p0 + conv_d);
        }
    }
    std::vector<float> h_dp1 = {0.95f, 0.20f, 0.92f, 0.15f};

    int32_t *d_prev = nullptr, *d_bexp = nullptr, *d_re = nullptr, *d_kh2 = nullptr, *d_kh3 = nullptr;
    float *d_rw = nullptr, *d_hsum = nullptr, *d_nsum = nullptr, *d_dp1 = nullptr, *d_dp1_s2 = nullptr;
    float *d_sc2 = nullptr, *d_sc3 = nullptr, *d_tau2 = nullptr, *d_tau3 = nullptr;
    uint8_t *d_m2 = nullptr, *d_m3 = nullptr;
    uint64_t *d_stats = nullptr;
    __nv_bfloat16 *d_anc = nullptr, *d_p0 = nullptr, *d_p1 = nullptr;

    ck(cudaMalloc(&d_prev,   kSlots * K * sizeof(int32_t)), "m prev");
    ck(cudaMalloc(&d_bexp,   kSlots * T * K * sizeof(int32_t)), "m bexp");
    ck(cudaMalloc(&d_re,     T * K * sizeof(int32_t)), "m re");
    ck(cudaMalloc(&d_rw,     T * K * sizeof(float)), "m rw");
    ck(cudaMalloc(&d_hsum,   T * sizeof(float)), "m hsum");
    ck(cudaMalloc(&d_nsum,   T * sizeof(float)), "m nsum");
    ck(cudaMalloc(&d_dp1,    T * sizeof(float)), "m dp1");
    ck(cudaMalloc(&d_dp1_s2, T * sizeof(float)), "m dp1_s2");
    ck(cudaMalloc(&d_sc2,    T * sizeof(float)), "m sc2");
    ck(cudaMalloc(&d_sc3,    T * sizeof(float)), "m sc3");
    ck(cudaMalloc(&d_m2,     T * sizeof(uint8_t)), "m m2");
    ck(cudaMalloc(&d_m3,     T * sizeof(uint8_t)), "m m3");
    ck(cudaMalloc(&d_kh2,    sizeof(int32_t)), "m kh2");
    ck(cudaMalloc(&d_kh3,    sizeof(int32_t)), "m kh3");
    ck(cudaMalloc(&d_tau2,   sizeof(float)), "m tau2");
    ck(cudaMalloc(&d_tau3,   sizeof(float)), "m tau3");
    ck(cudaMalloc(&d_stats,  6 * sizeof(uint64_t)), "m stats");
    ck(cudaMalloc(&d_anc,    T * kW * sizeof(__nv_bfloat16)), "m anc");
    ck(cudaMalloc(&d_p0,     T * kW * sizeof(__nv_bfloat16)), "m p0");
    ck(cudaMalloc(&d_p1,     T * kW * sizeof(__nv_bfloat16)), "m p1");

    ck(cudaMemcpy(d_prev, h_prev.data(), kSlots * K * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d prev");
    ck(cudaMemcpy(d_dp1,  h_dp1.data(),  T * sizeof(float), cudaMemcpyHostToDevice), "h2d dp1");
    ck(cudaMemcpy(d_anc,  h_anc.data(),  h_anc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d anc");
    ck(cudaMemcpy(d_p0,   h_p0.data(),   h_p0.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d p0");
    ck(cudaMemcpy(d_p1,   h_p1.data(),   h_p1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d p1");
    ck(cudaMemset(d_stats, 0, 6 * sizeof(uint64_t)), "zero stats");
    const float tau2 = 0.25f, tau3 = 0.60f;
    ck(cudaMemcpy(d_tau2, &tau2, sizeof(float), cudaMemcpyHostToDevice), "h2d tau2");
    ck(cudaMemcpy(d_tau3, &tau3, sizeof(float), cudaMemcpyHostToDevice), "h2d tau3");

    // Stage 1 (Pass 0): accumulate + eval Gate 1 (forwards dp1 -> dp1_s2 and auto-clears dp1)
    for (int s = 0; s < kSlots; ++s) {
        ck(cudaMemcpy(d_re, h_p0_exp[s].data(), T * K * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d p0e");
        ck(cudaMemcpy(d_rw, h_p0_w[s].data(),   T * K * sizeof(float),   cudaMemcpyHostToDevice), "h2d p0w");
        optc::loop_kernels::loop_gate_accum_router_kernel<<<T, 32>>>(
            d_re, d_rw, d_prev, d_bexp, d_hsum, d_nsum, T, K, s, T, 0, /*cross_pass_ref=*/0);
    }
    optc::loop_kernels::loop_gate_eval_and_set_cond_kernel<<<1, 256>>>(
        d_p0, d_anc, d_hsum, d_nsum, d_dp1, d_sc2, d_m2, d_kh2, d_tau2, d_stats,
        T, kSlots, 0, 0.45f, 0.25f, 0.30f, 0.15f, -1.0f, 0.02f, 0, 0, 0, d_dp1_s2);

    // Stage 2 (Pass 1): accumulate with cross_pass_ref=1 (churn vs Pass-0 batch_exp) + eval Gate 2
    for (int s = 0; s < kSlots; ++s) {
        ck(cudaMemcpy(d_re, h_p1_exp[s].data(), T * K * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d p1e");
        ck(cudaMemcpy(d_rw, h_p1_w[s].data(),   T * K * sizeof(float),   cudaMemcpyHostToDevice), "h2d p1w");
        optc::loop_kernels::loop_gate_accum_router_kernel<<<T, 32>>>(
            d_re, d_rw, d_prev, d_bexp, d_hsum, d_nsum, T, K, s, T, 0, /*cross_pass_ref=*/1);
    }
    optc::loop_kernels::loop_gate_eval_pass3_and_set_cond_kernel<<<1, 256>>>(
        d_p1, d_p0, d_hsum, d_nsum, d_dp1_s2, d_sc3, d_m3, d_kh3, d_tau3, d_stats,
        T, kSlots, 0, 0.45f, 0.25f, 0.30f, 0.15f, 0.15f, 0.04f, 0);
    ck(cudaDeviceSynchronize(), "sync 3tier");

    std::vector<float> h_dp1_after(T), h_dp1_s2_after(T), h_sc3(T);
    std::vector<uint8_t> h_m3(T);
    int32_t h_kh3 = -1;
    float h_tau3_after = 0.0f;
    uint64_t h_stats[6] = {};
    ck(cudaMemcpy(h_dp1_after.data(),    d_dp1,    T * sizeof(float), cudaMemcpyDeviceToHost), "d2h dp1");
    ck(cudaMemcpy(h_dp1_s2_after.data(), d_dp1_s2, T * sizeof(float), cudaMemcpyDeviceToHost), "d2h dp1_s2");
    ck(cudaMemcpy(h_sc3.data(),          d_sc3,    T * sizeof(float), cudaMemcpyDeviceToHost), "d2h sc3");
    ck(cudaMemcpy(h_m3.data(),           d_m3,     T * sizeof(uint8_t), cudaMemcpyDeviceToHost), "d2h m3");
    ck(cudaMemcpy(&h_kh3,                d_kh3,    sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h kh3");
    ck(cudaMemcpy(&h_tau3_after,         d_tau3,   sizeof(float), cudaMemcpyDeviceToHost), "d2h tau3");
    ck(cudaMemcpy(h_stats,               d_stats,  6 * sizeof(uint64_t), cudaMemcpyDeviceToHost), "d2h stats");

    for (int t = 0; t < T; ++t) {
        CHECK_TRUE(h_dp1_after[t] == -1.0f, "dp1[%d] not auto-cleared", t);
        CHECK_TRUE(std::fabs(h_dp1_s2_after[t] - h_dp1[t]) < 1e-6f, "dp1_s2[%d] forward mismatch", t);
    }
    // Exact CPU FP64 reference check for h_avg, cross-pass n_churn, r_conv, u_dr, and score_p3
    const double inv_logK = 1.0 / std::log(static_cast<double>(K));
    for (int t = 0; t < T; ++t) {
        double h_sum_ref = 0.0;
        double n_sum_ref = 0.0;
        for (int s = 0; s < kSlots; ++s) {
            double wsum = 0.0;
            for (int k = 0; k < K; ++k) {
                const double w = std::max(0.0, static_cast<double>(h_p1_w[s][t * K + k]));
                wsum += w;
            }
            const double inv_w = (wsum > 1e-12) ? (1.0 / wsum) : 0.0;
            double H = 0.0;
            int matches = 0;
            for (int k = 0; k < K; ++k) {
                const double p = std::max(0.0, static_cast<double>(h_p1_w[s][t * K + k])) * inv_w;
                if (p > 1e-9) H -= p * std::log(p);
                const int32_t eid = h_p1_exp[s][t * K + k];
                for (int j = 0; j < K; ++j) {
                    if (h_p0_exp[s][t * K + j] == eid) { ++matches; break; }
                }
            }
            h_sum_ref += std::min(1.0, std::max(0.0, H * inv_logK));
            n_sum_ref += 1.0 - (static_cast<double>(matches) / static_cast<double>(K));
        }
        const double h_avg_ref = h_sum_ref / static_cast<double>(kSlots);
        const double n_avg_ref = n_sum_ref / static_cast<double>(kSlots);
        double d2_ref = 0.0, p2_ref = 0.0;
        for (int i = 0; i < kW; ++i) {
            const double xf = static_cast<double>(optc::loop_detail::bf16_to_f32_host(h_p1[t * kW + i]));
            const double pf = static_cast<double>(optc::loop_detail::bf16_to_f32_host(h_p0[t * kW + i]));
            const double dx = xf - pf;
            d2_ref += dx * dx;
            p2_ref += pf * pf;
        }
        const double r_conv_ref = std::min(1.0, std::sqrt(d2_ref / std::max(p2_ref, 1e-6)));
        const double u_dr_ref   = std::min(1.0, std::max(0.0, 1.0 - static_cast<double>(h_dp1[t])));
        const double wsum_ref   = 0.45 + 0.25 + 0.15 + 0.30;
        const double sc3_ref    = (0.45 * h_avg_ref + 0.25 * n_avg_ref + 0.15 * r_conv_ref + 0.30 * u_dr_ref) / wsum_ref;
        CHECK_TRUE(std::fabs(static_cast<double>(h_sc3[t]) - sc3_ref) < 1e-4,
                   "score_p3[%d] FP64 parity mismatch: gpu=%.6f ref=%.6f", t, h_sc3[t], sc3_ref);
    }
    CHECK_TRUE(h_m3[0] == 0u && h_m3[2] == 0u, "converged t=0,2 should skip Pass-3, got %u,%u (scores %.3f, %.3f)",
               h_m3[0], h_m3[2], h_sc3[0], h_sc3[2]);
    CHECK_TRUE(h_m3[1] == 1u && h_m3[3] == 1u, "churning t=1,3 should run Pass-3, got %u,%u (scores %.3f, %.3f)",
               h_m3[1], h_m3[3], h_sc3[1], h_sc3[3]);
    CHECK_TRUE(h_kh3 == 2, "expected k_hard_p3 == 2, got %d", h_kh3);
    const float exp_tau3 = std::min(0.98f, std::max(0.05f, tau3 + 0.04f * (1.0f - 0.15f)));
    CHECK_TRUE(std::fabs(h_tau3_after - exp_tau3) < 1e-5f, "tau3 PI mismatch: got %.6f exp %.6f", h_tau3_after, exp_tau3);
    CHECK_TRUE(h_stats[0] == T && h_stats[4] == 2ULL && h_stats[5] == 0ULL,
               "3-tier stats mismatch: total=%llu p3=%llu p3_skips=%llu",
               static_cast<unsigned long long>(h_stats[0]),
               static_cast<unsigned long long>(h_stats[4]),
               static_cast<unsigned long long>(h_stats[5]));

    cudaFree(d_prev); cudaFree(d_bexp); cudaFree(d_re); cudaFree(d_rw);
    cudaFree(d_hsum); cudaFree(d_nsum); cudaFree(d_dp1); cudaFree(d_dp1_s2);
    cudaFree(d_sc2); cudaFree(d_sc3); cudaFree(d_m2); cudaFree(d_m3);
    cudaFree(d_kh2); cudaFree(d_kh3); cudaFree(d_tau2); cudaFree(d_tau3);
    cudaFree(d_stats); cudaFree(d_anc); cudaFree(d_p0); cudaFree(d_p1);
    optc::LoopGateConfig gcfg_cond{};
    gcfg_cond.target_rate  = 0.25f;
    gcfg_cond.target_rate3 = 0.08f;
    CHECK_TRUE(std::fabs(gcfg_cond.effective_cond_target_rate3() - 0.32f) < 1e-5f,
               "conditional target3 mismatch: got %.6f exp 0.32", gcfg_cond.effective_cond_target_rate3());
    // Edge cases for effective_cond_target_rate3() & LoopGateStats::avg_passes()
    gcfg_cond.target_rate  = 0.10f;
    gcfg_cond.target_rate3 = 0.50f; // r3 > r2 -> r3 clamped to r2, ratio clamped to 0.90f
    CHECK_TRUE(std::fabs(gcfg_cond.effective_cond_target_rate3() - 0.90f) < 1e-5f,
               "r3 > r2 clamp mismatch: got %.6f exp 0.90", gcfg_cond.effective_cond_target_rate3());
    gcfg_cond.target_rate  = 0.80f;
    gcfg_cond.target_rate3 = 0.001f; // r3_raw clamped to 0.02f -> 0.02 / 0.80 = 0.025f
    CHECK_TRUE(std::fabs(gcfg_cond.effective_cond_target_rate3() - 0.025f) < 1e-5f,
               "tiny r3/r2 mismatch: got %.6f exp 0.025", gcfg_cond.effective_cond_target_rate3());
    gcfg_cond.target_rate  = -1.0f; // Gate-1 fixed tau, Gate-2 PI enabled -> returns r3_raw (0.08f)
    gcfg_cond.target_rate3 = 0.08f;
    CHECK_TRUE(std::fabs(gcfg_cond.effective_cond_target_rate3() - 0.08f) < 1e-5f,
               "fixed Gate-1 + PI Gate-2 should return 0.08f, got %.6f", gcfg_cond.effective_cond_target_rate3());
    gcfg_cond.target_rate  = -1.0f; // Both PI disabled -> -1.0f
    gcfg_cond.target_rate3 = -1.0f;
    CHECK_TRUE(gcfg_cond.effective_cond_target_rate3() == -1.0f,
               "both PI disabled should return -1.0f, got %.6f", gcfg_cond.effective_cond_target_rate3());
    optc::LoopGateStats empty_st{};
    CHECK_TRUE(empty_st.avg_passes(3) == 0.0, "avg_passes on 0 tokens must be 0.0, got %.6f", empty_st.avg_passes(3));
    std::printf("[PASS] test_3tier_elastic_gate_fp64_parity (cross-pass churn + R_conv + FP64 score_p3 + dp1_s2 + tau3 PI + Bayes cond target3 + 6-counter stats)\n");
}

// Test 6: Single static CUDA Graph with 4 flat sibling `cudaGraphCondTypeIf` nodes (3-tier elastic exit):
//   - Launch 1 (Easy):     ONLY mr0 fires (`p2=0, p3=0, mr1=0, mr0=1`)
//   - Launch 2 (Moderate): ONLY p2 + mr1 fire (`p2=1, p3=0, mr1=1, mr0=0`)
//   - Launch 3 (Hard):     ONLY p2 + p3 fire (`p2=1, p3=1, mr1=0, mr0=0`)
void test_3tier_cuda_graph_conditional_branching() {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    constexpr int T = 4;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream 3t");

    float *d_hsum = nullptr, *d_nsum = nullptr, *d_sc2 = nullptr, *d_sc3 = nullptr;
    float *d_tau2 = nullptr, *d_tau3 = nullptr;
    uint8_t *d_m2 = nullptr, *d_m3 = nullptr;
    int32_t *d_cnt = nullptr; // [4]: p2, p3, mr1, mr0
    ck(cudaMalloc(&d_hsum, T * sizeof(float)), "m hsum");
    ck(cudaMalloc(&d_nsum, T * sizeof(float)), "m nsum");
    ck(cudaMalloc(&d_sc2,  T * sizeof(float)), "m sc2");
    ck(cudaMalloc(&d_sc3,  T * sizeof(float)), "m sc3");
    ck(cudaMalloc(&d_m2,   T * sizeof(uint8_t)), "m m2");
    ck(cudaMalloc(&d_m3,   T * sizeof(uint8_t)), "m m3");
    ck(cudaMalloc(&d_tau2, sizeof(float)), "m tau2");
    ck(cudaMalloc(&d_tau3, sizeof(float)), "m tau3");
    ck(cudaMalloc(&d_cnt,  4 * sizeof(int32_t)), "m cnt");

    std::vector<float> h_val(T, 2.0f); // avg = 0.5 across 4 layers
    ck(cudaMemcpy(d_hsum, h_val.data(), T * sizeof(float), cudaMemcpyHostToDevice), "h2d h");
    ck(cudaMemcpy(d_nsum, h_val.data(), T * sizeof(float), cudaMemcpyHostToDevice), "h2d n");

    cudaGraph_t root_g = nullptr;
    ck(cudaGraphCreate(&root_g, 0), "gc 3t");
    cudaGraphConditionalHandle h_p2 = 0, h_p3 = 0, h_mr1 = 0, h_mr0 = 0;
    ck(cudaGraphConditionalHandleCreate(&h_p2,  root_g, 0u, cudaGraphCondAssignDefault), "h p2");
    ck(cudaGraphConditionalHandleCreate(&h_p3,  root_g, 0u, cudaGraphCondAssignDefault), "h p3");
    ck(cudaGraphConditionalHandleCreate(&h_mr1, root_g, 0u, cudaGraphCondAssignDefault), "h mr1");
    ck(cudaGraphConditionalHandleCreate(&h_mr0, root_g, 0u, cudaGraphCondAssignDefault), "h mr0");

    cudaGraph_t cap_out = nullptr;
    ck(cudaStreamBeginCaptureToGraph(st, root_g, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal), "bcap 3t");
    optc::loop_kernels::loop_gate_eval_and_set_cond_kernel<<<1, 256, 0, st>>>(
        nullptr, nullptr, d_hsum, d_nsum, nullptr, d_sc2, d_m2, nullptr, d_tau2, nullptr,
        T, 4, 1, 0.5f, 0.5f, 0.0f, 0.0f, -1.0f, 0.0f, 1, h_p2, h_mr0, nullptr, 1, h_p3, h_mr1);

    cudaStreamCaptureStatus cs{};
    cudaGraph_t cg = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* ed = nullptr;
    size_t nd = 0;
    ck(cudaStreamGetCaptureInfo(st, &cs, nullptr, &cg, &deps, &ed, &nd), "capinfo 3t");
    cudaStreamCaptureMode saved = cudaStreamCaptureModeRelaxed;
    ck(cudaThreadExchangeStreamCaptureMode(&saved), "relax 3t");

    auto add_if = [&](cudaGraphConditionalHandle h, const cudaGraphNode_t* d, const cudaGraphEdgeData* e, size_t n,
                      cudaGraphNode_t& node_out, cudaGraph_t& body_out) {
        cudaGraphNodeParams np{};
        std::memset(&np, 0, sizeof(np));
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = h;
        np.conditional.type = cudaGraphCondTypeIf;
        np.conditional.size = 1;
        ck(cudaGraphAddNode(&node_out, cg, d, e, n, &np), "add if 3t");
        body_out = np.conditional.phGraph_out[0];
    };
    cudaGraphNode_t n_p2 = nullptr, n_p3 = nullptr, n_mr1 = nullptr, n_mr0 = nullptr;
    cudaGraph_t g_p2 = nullptr, g_p3 = nullptr, g_mr1 = nullptr, g_mr0 = nullptr;
    add_if(h_p2,  deps,   ed,      nd, n_p2,  g_p2);
    add_if(h_p3,  &n_p2,  nullptr, 1,  n_p3,  g_p3);
    add_if(h_mr1, &n_p3,  nullptr, 1,  n_mr1, g_mr1);
    add_if(h_mr0, &n_mr1, nullptr, 1,  n_mr0, g_mr0);
    ck(cudaThreadExchangeStreamCaptureMode(&saved), "restore 3t");
    ck(cudaStreamUpdateCaptureDependencies(st, &n_mr0, nullptr, 1, cudaStreamSetCaptureDependencies), "upd 3t");
    ck(cudaStreamEndCapture(st, &cap_out), "ecap root 3t");

    // Populate Pass-2 body (increments cnt[0] and evaluates Gate 2 -> sets h_p3 / h_mr1)
    ck(cudaStreamBeginCaptureToGraph(st, g_p2, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal), "cap p2");
    inc_counter_kernel<<<1, 1, 0, st>>>(d_cnt + 0, 1);
    optc::loop_kernels::loop_gate_eval_pass3_and_set_cond_kernel<<<1, 256, 0, st>>>(
        nullptr, nullptr, d_hsum, d_nsum, nullptr, d_sc3, d_m3, nullptr, d_tau3, nullptr,
        T, 4, 1, 0.5f, 0.5f, 0.0f, 0.0f, -1.0f, 0.0f, 1, h_p3, h_mr1);
    ck(cudaStreamEndCapture(st, &cap_out), "ecap p2");

    // Populate Pass-3 body (increments cnt[1])
    ck(cudaStreamBeginCaptureToGraph(st, g_p3, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal), "cap p3");
    inc_counter_kernel<<<1, 1, 0, st>>>(d_cnt + 1, 1);
    ck(cudaStreamEndCapture(st, &cap_out), "ecap p3");

    // Populate Mirror P1->P2 body (increments cnt[2])
    ck(cudaStreamBeginCaptureToGraph(st, g_mr1, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal), "cap mr1");
    inc_counter_kernel<<<1, 1, 0, st>>>(d_cnt + 2, 1);
    ck(cudaStreamEndCapture(st, &cap_out), "ecap mr1");

    // Populate Mirror P0->All body (increments cnt[3])
    ck(cudaStreamBeginCaptureToGraph(st, g_mr0, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal), "cap mr0");
    inc_counter_kernel<<<1, 1, 0, st>>>(d_cnt + 3, 1);
    ck(cudaStreamEndCapture(st, &cap_out), "ecap mr0");

    cudaGraphExec_t exec = nullptr;
    ck(cudaGraphInstantiate(&exec, root_g, nullptr, nullptr, 0), "inst 3t");

    auto run_case = [&](float t2, float t3, int e0, int e1, int e2, int e3, const char* label) {
        ck(cudaMemsetAsync(d_cnt, 0, 4 * sizeof(int32_t), st), "zero cnt");
        ck(cudaMemcpyAsync(d_tau2, &t2, sizeof(float), cudaMemcpyHostToDevice, st), "t2");
        ck(cudaMemcpyAsync(d_tau3, &t3, sizeof(float), cudaMemcpyHostToDevice, st), "t3");
        ck(cudaGraphLaunch(exec, st), "launch 3t");
        int32_t c[4] = {};
        ck(cudaMemcpyAsync(c, d_cnt, sizeof(c), cudaMemcpyDeviceToHost, st), "d2h cnt");
        ck(cudaStreamSynchronize(st), "sync 3t");
        CHECK_TRUE(c[0] == e0 && c[1] == e1 && c[2] == e2 && c[3] == e3,
                   "3-tier graph %s mismatch: got [%d,%d,%d,%d] exp [%d,%d,%d,%d]",
                   label, c[0], c[1], c[2], c[3], e0, e1, e2, e3);
    };
    run_case(0.90f, 0.20f, 0, 0, 0, 1, "Tier1-Easy");
    run_case(0.20f, 0.90f, 1, 0, 1, 0, "Tier2-Moderate");
    run_case(0.20f, 0.20f, 1, 1, 0, 0, "Tier3-Hard");
    run_case(0.90f, 0.20f, 0, 0, 0, 1, "Tier1-Easy-Again");

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(root_g);
    cudaStreamDestroy(st);
    cudaFree(d_hsum); cudaFree(d_nsum); cudaFree(d_sc2); cudaFree(d_sc3);
    cudaFree(d_m2); cudaFree(d_m3); cudaFree(d_tau2); cudaFree(d_tau3); cudaFree(d_cnt);
    std::printf("[PASS] test_3tier_cuda_graph_conditional_branching (4-sibling flat If: Easy/Moderate/Hard/Easy on 1 static graph)\n");
#else
    std::printf("[SKIP] test_3tier_cuda_graph_conditional_branching (CUDA < 12.4)\n");
#endif
}

// Test 7: Generic LoopSelfDraftController + GPU self-draft stash/unpack kernels bit-exact parity
void test_loop_self_draft_controller_and_kernels() {
    optc::LoopSelfDraftConfig cfg{};
    cfg.enabled = true;
    cfg.draft_k = 6;
    cfg.adaptive_k = true;
    cfg.min_accept_ratio = 0.45f;
    cfg.ema_alpha = 0.50f;
    cfg.pause_steps = 3;
    optc::LoopSelfDraftController ctrl(cfg);

    CHECK_TRUE(ctrl.select_k(20) == 6, "initial select_k expected 6");
    ctrl.observe_round(6, 6, 6);
    CHECK_TRUE(ctrl.stats().rounds == 1 && ctrl.stats().accepted == 6 && ctrl.select_k(20) == 6, "high-accept round");

    // Drive EMA below min_accept_ratio -> shrink K -> pause -> recover after 3 paused steps
    for (int i = 0; i < 6; ++i) ctrl.observe_round(ctrl.current_k(), 0, 1);
    CHECK_TRUE(ctrl.is_paused() && ctrl.select_k(20) == 0, "expected low-accept pause");
    for (int i = 0; i < 3; ++i) ctrl.note_paused_step();
    CHECK_TRUE(!ctrl.is_paused() && ctrl.select_k(20) >= 2, "expected recovery after pause_steps");

    // Verify parse_finite_float & NaN/Inf guards on LoopSelfDraftController
    float parsed = 0.0f;
    CHECK_TRUE(optc::parse_finite_float("0.52", parsed) && std::fabs(parsed - 0.52f) < 1e-6f, "parse_finite_float valid");
    CHECK_TRUE(!optc::parse_finite_float("nan", parsed), "parse_finite_float must reject NaN");
    CHECK_TRUE(!optc::parse_finite_float("inf", parsed), "parse_finite_float must reject Inf");
    CHECK_TRUE(!optc::parse_finite_float("-inf", parsed), "parse_finite_float must reject -Inf");
    CHECK_TRUE(!optc::parse_finite_float("0.5abc", parsed), "parse_finite_float must reject trailing garbage");
    CHECK_TRUE(!optc::parse_finite_float("", parsed) && !optc::parse_finite_float(nullptr, parsed), "parse_finite_float empty/null");
    {
        optc::LoopSelfDraftConfig nan_cfg{};
        nan_cfg.enabled = true;
        nan_cfg.draft_k = 6;
        nan_cfg.min_accept_ratio = std::numeric_limits<float>::quiet_NaN();
        nan_cfg.ema_alpha        = std::numeric_limits<float>::infinity();
        optc::LoopSelfDraftController nan_ctrl(nan_cfg);
        CHECK_TRUE(std::isfinite(nan_ctrl.config().min_accept_ratio) && std::isfinite(nan_ctrl.config().ema_alpha),
                   "LoopSelfDraftController::configure must sanitize NaN/Inf");
    }

    // Verify optc_sd_save_bf16_at_step_kernel bit-exact across K=4 steps + out-of-bounds guard
    constexpr int K = 4;
    constexpr int elems = 2048;
    std::vector<uint16_t> h_src(K * elems);
    for (int i = 0; i < K * elems; ++i) h_src[i] = static_cast<uint16_t>((i * 29 + 7) & 0xFFFFu);
    std::vector<uint16_t> h_sentinel(elems, 0xBEEFu);
    __nv_bfloat16 *d_src = nullptr, *d_dst = nullptr;
    int32_t* d_step = nullptr;
    ck(cudaMalloc(&d_src, elems * sizeof(uint16_t)), "m sd_src");
    // Allocate (K + 1) rows so we can prove step == K does NOT touch guard row K!
    ck(cudaMalloc(&d_dst, (K + 1) * elems * sizeof(uint16_t)), "m sd_dst");
    ck(cudaMalloc(&d_step, sizeof(int32_t)), "m sd_step");
    ck(cudaMemcpy(d_dst + K * elems, h_sentinel.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d guard");
    for (int s = 0; s < K; ++s) {
        ck(cudaMemcpy(d_src, h_src.data() + s * elems, elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d sd_src");
        ck(cudaMemcpy(d_step, &s, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d sd_step");
        optc::optc_sd_save_bf16_at_step_kernel<<<((elems >> 3) + 255) / 256, 256>>>(d_dst, d_src, d_step, elems, K);
    }
    // Out-of-bounds step = K and step = -1 must be no-ops!
    std::vector<uint16_t> h_poison(elems, 0xDEADu);
    ck(cudaMemcpy(d_src, h_poison.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d poison");
    for (int bad_s : {K, -1}) {
        ck(cudaMemcpy(d_step, &bad_s, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d bad_s");
        optc::optc_sd_save_bf16_at_step_kernel<<<((elems >> 3) + 255) / 256, 256>>>(d_dst, d_src, d_step, elems, K);
    }
    ck(cudaDeviceSynchronize(), "sync sd_save");
    std::vector<uint16_t> h_dst((K + 1) * elems, 0);
    ck(cudaMemcpy(h_dst.data(), d_dst, (K + 1) * elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h sd_dst");
    for (int i = 0; i < K * elems; ++i) {
        CHECK_TRUE(h_dst[i] == h_src[i], "sd_save_bf16 mismatch at %d", i);
    }
    for (int i = 0; i < elems; ++i) {
        CHECK_TRUE(h_dst[K * elems + i] == 0xBEEFu, "sd_save_bf16 OOB step overwrote guard row at %d", i);
    }
    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_step);

    // Verify optc_sd_stash_gdn_trace_kernel + optc_sd_unpack_gdn_traces_kernel across K=4 steps
    // including Hv = 300 (> 256 threads) to exercise the stride loop for all 5 GDN buffers!
    {
        constexpr int kGdn = 3;
        constexpr int kCap = 16;
        constexpr int kStashBase = 8;
        constexpr int C_k = 256, C_v = 512, C_qkv = 2 * C_k + C_v, Hv = 300;
        std::vector<uint16_t> hK(kGdn * kCap * C_k, 0x1111u);
        std::vector<uint16_t> hV(kGdn * kCap * C_v, 0x2222u);
        std::vector<uint16_t> hC(kGdn * kCap * C_qkv, 0x3333u);
        std::vector<float>    hD(kGdn * kCap * Hv, -1.0f);
        std::vector<float>    hB(kGdn * kCap * Hv, -2.0f);

        // Expected per-step payloads that will be written to slot 0 at each draft step s=0..K-1
        std::vector<std::vector<uint16_t>> expK(K, std::vector<uint16_t>(kGdn * C_k));
        std::vector<std::vector<uint16_t>> expV(K, std::vector<uint16_t>(kGdn * C_v));
        std::vector<std::vector<uint16_t>> expC(K, std::vector<uint16_t>(kGdn * C_qkv));
        std::vector<std::vector<float>>    expD(K, std::vector<float>(kGdn * Hv));
        std::vector<std::vector<float>>    expB(K, std::vector<float>(kGdn * Hv));
        for (int s = 0; s < K; ++s) {
            for (int g = 0; g < kGdn; ++g) {
                for (int i = 0; i < C_k; ++i)   expK[s][g * C_k + i]   = static_cast<uint16_t>(0x4100u + s * 131 + g * 17 + i);
                for (int i = 0; i < C_v; ++i)   expV[s][g * C_v + i]   = static_cast<uint16_t>(0x5200u + s * 137 + g * 19 + i);
                for (int i = 0; i < C_qkv; ++i) expC[s][g * C_qkv + i] = static_cast<uint16_t>(0x6300u + s * 149 + g * 23 + i);
                for (int h = 0; h < Hv; ++h) {
                    expD[s][g * Hv + h] = 1.0f + 10.0f * s + 100.0f * g + 0.001f * h;
                    expB[s][g * Hv + h] = 2.0f + 10.0f * s + 100.0f * g + 0.001f * h;
                }
            }
        }

        __nv_bfloat16 *dK = nullptr, *dV = nullptr, *dC = nullptr;
        float *dD = nullptr, *dB = nullptr;
        int32_t* dSt = nullptr;
        ck(cudaMalloc(&dK, hK.size() * sizeof(uint16_t)), "m sd_gdn_K");
        ck(cudaMalloc(&dV, hV.size() * sizeof(uint16_t)), "m sd_gdn_V");
        ck(cudaMalloc(&dC, hC.size() * sizeof(uint16_t)), "m sd_gdn_C");
        ck(cudaMalloc(&dD, hD.size() * sizeof(float)), "m sd_gdn_D");
        ck(cudaMalloc(&dB, hB.size() * sizeof(float)), "m sd_gdn_B");
        ck(cudaMalloc(&dSt, sizeof(int32_t)), "m sd_gdn_st");
        ck(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d gdnK");
        ck(cudaMemcpy(dV, hV.data(), hV.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d gdnV");
        ck(cudaMemcpy(dC, hC.data(), hC.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d gdnC");
        ck(cudaMemcpy(dD, hD.data(), hD.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d gdnD");
        ck(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d gdnB");

        // Simulate K draft steps: write step s payload into t=0 of each layer g, then stash into t=kStashBase+s
        for (int s = 0; s < K; ++s) {
            for (int g = 0; g < kGdn; ++g) {
                ck(cudaMemcpy(dK + static_cast<size_t>(g * kCap) * C_k,   expK[s].data() + g * C_k,   C_k * sizeof(uint16_t),   cudaMemcpyHostToDevice), "h2d stepK");
                ck(cudaMemcpy(dV + static_cast<size_t>(g * kCap) * C_v,   expV[s].data() + g * C_v,   C_v * sizeof(uint16_t),   cudaMemcpyHostToDevice), "h2d stepV");
                ck(cudaMemcpy(dC + static_cast<size_t>(g * kCap) * C_qkv, expC[s].data() + g * C_qkv, C_qkv * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d stepC");
                ck(cudaMemcpy(dD + static_cast<size_t>(g * kCap) * Hv,    expD[s].data() + g * Hv,    Hv * sizeof(float),       cudaMemcpyHostToDevice), "h2d stepD");
                ck(cudaMemcpy(dB + static_cast<size_t>(g * kCap) * Hv,    expB[s].data() + g * Hv,    Hv * sizeof(float),       cudaMemcpyHostToDevice), "h2d stepB");
            }
            ck(cudaMemcpy(dSt, &s, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d st");
            optc::optc_sd_stash_gdn_trace_kernel<<<kGdn, 256>>>(
                dK, dV, dD, dB, dC, dSt, kGdn, kStashBase, kCap, C_k, C_v, C_qkv, Hv);
        }
        // Unpack t=kStashBase..kStashBase+K-1 back into contiguous t=0..K-1
        optc::optc_sd_unpack_gdn_traces_kernel<<<dim3(kGdn, K), 256>>>(
            dK, dV, dD, dB, dC, kGdn, K, kStashBase, kCap, C_k, C_v, C_qkv, Hv);
        ck(cudaDeviceSynchronize(), "sync sd_gdn");

        ck(cudaMemcpy(hK.data(), dK, hK.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h gdnK");
        ck(cudaMemcpy(hV.data(), dV, hV.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h gdnV");
        ck(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h gdnC");
        ck(cudaMemcpy(hD.data(), dD, hD.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h gdnD");
        ck(cudaMemcpy(hB.data(), dB, hB.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h gdnB");

        for (int g = 0; g < kGdn; ++g) {
            for (int s = 0; s < K; ++s) {
                const size_t baseK = static_cast<size_t>(g * kCap + s) * C_k;
                const size_t baseV = static_cast<size_t>(g * kCap + s) * C_v;
                const size_t baseC = static_cast<size_t>(g * kCap + s) * C_qkv;
                const size_t baseH = static_cast<size_t>(g * kCap + s) * Hv;
                for (int i = 0; i < C_k; ++i)   CHECK_TRUE(hK[baseK + i] == expK[s][g * C_k + i], "gdn K unpack mismatch g=%d s=%d i=%d", g, s, i);
                for (int i = 0; i < C_v; ++i)   CHECK_TRUE(hV[baseV + i] == expV[s][g * C_v + i], "gdn V unpack mismatch g=%d s=%d i=%d", g, s, i);
                for (int i = 0; i < C_qkv; ++i) CHECK_TRUE(hC[baseC + i] == expC[s][g * C_qkv + i], "gdn C unpack mismatch g=%d s=%d i=%d", g, s, i);
                for (int h = 0; h < Hv; ++h) {
                    CHECK_TRUE(hD[baseH + h] == expD[s][g * Hv + h], "gdn dec unpack mismatch g=%d s=%d h=%d", g, s, h);
                    CHECK_TRUE(hB[baseH + h] == expB[s][g * Hv + h], "gdn beta unpack mismatch g=%d s=%d h=%d", g, s, h);
                }
            }
        }
        cudaFree(dK); cudaFree(dV); cudaFree(dC); cudaFree(dD); cudaFree(dB); cudaFree(dSt);
    }
    std::printf("[PASS] test_loop_self_draft_controller_and_kernels (LoopSelfDraftController + parse_finite_float + GPU save/OOB + GDN 5-buf stash/unpack Hv=300 parity)\n");
}

} // namespace

int main() {
    test_gate_kernels_fp64_parity();
    test_cuda_graph_conditional_branching();
    test_edge_case_invariants();
    test_pass0_to_pass1_mirror_kernels();
    test_3tier_elastic_gate_fp64_parity();
    test_3tier_cuda_graph_conditional_branching();
    test_loop_self_draft_controller_and_kernels();
    std::printf("[ALL PASS] Multi-Tier Elastic Loop Gate & Self-Drafting verification succeeded (7/7)!\n");
    return 0;
}
