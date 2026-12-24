// ============================================================================
// Track B Rank 2 (B2) Unit & Kernel Verification Suite
//   B2.1: gdn_tree_wy_ck16_ro_b2_kernel (0 MiB, 1-launch Blackwell L2::256B +
//         128B-padded turnstile) vs exact FP64 CPU reference & legacy w5b4 2-launch,
//         10x CUDA Graph bit-exact determinism, and cold-L2 paired latency.
//   B2.2: launch_qsa_k4v4_tail_decode_tree & launch_qsa_defect_tail_decode_tree
//         (Mode 0 Zero-Cal H128*D_128 + Mode 1 Calibrated DKM1 H64*D_64) across
//         base_pos in {0, 64, 1200} + FUSE_H64_ROT in {false, true} + winning-path commit.
//   B2.3: Perturbed-Margin Online-Calibrated dE/dC width selector + BayesianSpecController
//         read-only getters and margin_12 causal feature.
//   B2.4: Mode C Entropy-Gated Iso-Route Same-T Swap (strict fixed-T plan.size == k_sp+1)
//         + 100,000-trial Monte Carlo TVD = 0 proof on verify_dmtp_tree_sampled!
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/gdn_step_fused.cuh"
#include "kernels/qsa_k4v4.cuh"
#include "kernels/qsa_defect_kv.cuh"
#include "optc/bayesian_spec_controller.hpp"
#include "optc/dmtp_tree.hpp"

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

namespace {

using namespace optc;
namespace kernels = optc::kernels;

double cosine_sim_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void wht64_cpu_inplace(float* x) {
    constexpr float kInv8 = 0.125f;
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < 64; ++i) x[i] *= kInv8;
}

// Build a deterministic nontrivial branching tree of size T (4..16)
void make_test_tree(int T, std::vector<int8_t>& parent, std::vector<uint32_t>& anc_mask) {
    parent.assign(T, -1);
    anc_mask.assign(T, 0u);
    parent[0] = -1;
    for (int i = 1; i < T; ++i) {
        if (i <= std::min(T - 1, std::max(2, T / 2))) {
            parent[i] = static_cast<int8_t>(i - 1); // primary spine
        } else if (i == std::max(2, T / 2) + 1) {
            parent[i] = 0; // root sibling
        } else if (i == std::max(2, T / 2) + 2) {
            parent[i] = static_cast<int8_t>(i - 1); // child of root sibling
        } else if (i == std::max(2, T / 2) + 3 && T > 4) {
            parent[i] = 1; // depth-1 sibling
        } else {
            parent[i] = static_cast<int8_t>(i - 2); // mixed deeper branch
        }
    }
    for (int i = 0; i < T; ++i) {
        uint32_t m = 0u;
        int cur = i;
        while (cur >= 0) {
            m |= (1u << cur);
            cur = parent[cur];
        }
        anc_mask[i] = m;
    }
}

// Exact FP64 CPU reference for GDN tree recurrence + RMSNorm + SiLU/Sigmoid gate + optional WHT-64
std::vector<float> gdn_tree_cpu_ref(
    const std::vector<float>& S0,
    const std::vector<__nv_bfloat16>& Q,
    const std::vector<__nv_bfloat16>& K,
    const std::vector<__nv_bfloat16>& V,
    const std::vector<__nv_bfloat16>& Z,
    const std::vector<float>& decay,
    const std::vector<float>& beta,
    const std::vector<float>& gamma,
    const std::vector<int8_t>& parent,
    int T, int Hk, int Hv,
    bool use_sigmoid, bool do_wht64
) {
    constexpr int D = 128;
    const int heads_per_k = Hv / Hk;
    std::vector<float> out(static_cast<size_t>(T) * Hv * D, 0.0f);

    for (int hv = 0; hv < Hv; ++hv) {
        const int hk = hv / heads_per_k;
        std::vector<std::vector<double>> S_node(T, std::vector<double>(D * D, 0.0));
        for (int t = 0; t < T; ++t) {
            const int p = parent[t];
            std::vector<double> S_cur(D * D);
            if (p < 0) {
                const float* s0 = S0.data() + static_cast<size_t>(hv) * D * D;
                for (int i = 0; i < D * D; ++i) S_cur[i] = static_cast<double>(s0[i]);
            } else {
                S_cur = S_node[p];
            }
            const double dec = std::exp(static_cast<double>(decay[static_cast<size_t>(t) * Hv + hv]));
            const double bt  = static_cast<double>(beta[static_cast<size_t>(t) * Hv + hv]);
            double q[D], k[D], v[D], z[D];
            for (int d = 0; d < D; ++d) {
                q[d] = __bfloat162float(Q[(static_cast<size_t>(t) * Hk + hk) * D + d]);
                k[d] = __bfloat162float(K[(static_cast<size_t>(t) * Hk + hk) * D + d]);
                v[d] = __bfloat162float(V[(static_cast<size_t>(t) * Hv + hv) * D + d]);
                z[d] = __bfloat162float(Z[(static_cast<size_t>(t) * Hv + hv) * D + d]);
            }
            // S_new[r, c] = dec * S_cur[r, c] + bt * k[c] * (v[r] - dec * sum_j S_cur[r, j] * k[j])
            double y_raw[D];
            for (int r = 0; r < D; ++r) {
                double sk = 0.0;
                for (int c = 0; c < D; ++c) sk += S_cur[r * D + c] * k[c];
                const double delta = bt * (v[r] - dec * sk);
                double yv = 0.0;
                for (int c = 0; c < D; ++c) {
                    const double s_new = dec * S_cur[r * D + c] + delta * k[c];
                    S_node[t][r * D + c] = s_new;
                    yv += s_new * q[c];
                }
                y_raw[r] = yv;
            }
            // RMSNorm + gate
            double sq = 0.0;
            for (int d = 0; d < D; ++d) sq += y_raw[d] * y_raw[d];
            const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(D) + 1e-6);
            float y_gated[D];
            for (int d = 0; d < D; ++d) {
                const double sig = 1.0 / (1.0 + std::exp(-z[d]));
                const double g = use_sigmoid ? sig : (z[d] * sig);
                y_gated[d] = static_cast<float>(y_raw[d] * inv_rms * static_cast<double>(gamma[d]) * g);
            }
            if (do_wht64) {
                wht64_cpu_inplace(y_gated);
                wht64_cpu_inplace(y_gated + 64);
            }
            float* dst = out.data() + (static_cast<size_t>(t) * Hv + hv) * D;
            for (int d = 0; d < D; ++d) dst[d] = y_gated[d];
        }
    }
    return out;
}

// ============================================================================
// TEST 1: B2.1 GDN Tree-WY 1-launch Kernel Parity + Determinism + Cold-L2 Timing
// ============================================================================
void test_b2_1_gdn_tree_wy() {
    std::printf("[B2.1] Testing gdn_tree_wy_ck16_ro_b2_kernel parity, CUDA Graph determinism, & cold-L2 timing...\n");
    std::mt19937 rng(42026);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> ud_dec(-0.45f, -0.02f); // log-decay g <= 0
    std::uniform_real_distribution<float> ud_beta(0.05f, 0.45f);

    struct Shape { int Hk; int Hv; const char* name; };
    const Shape shapes[] = { {16, 32, "Qwen4"}, {16, 48, "Flash-Next"} };
    const int Ts[] = {4, 6, 8, 12, 16};
    constexpr int D = 128;

    for (const auto& sh : shapes) {
        const int Hk = sh.Hk, Hv = sh.Hv;
        for (int T : Ts) {
            std::vector<int8_t> h_parent;
            std::vector<uint32_t> h_anc;
            make_test_tree(T, h_parent, h_anc);

            std::vector<float> h_S(static_cast<size_t>(Hv) * D * D);
            std::vector<__nv_bfloat16> h_Q(static_cast<size_t>(T) * Hk * D);
            std::vector<__nv_bfloat16> h_K(static_cast<size_t>(T) * Hk * D);
            std::vector<__nv_bfloat16> h_V(static_cast<size_t>(T) * Hv * D);
            std::vector<__nv_bfloat16> h_Z(static_cast<size_t>(T) * Hv * D);
            std::vector<float> h_dec(static_cast<size_t>(T) * Hv);
            std::vector<float> h_beta(static_cast<size_t>(T) * Hv);
            std::vector<float> h_gamma(D);

            for (auto& x : h_S) x = nd(rng) * 0.2f;
            for (int t = 0; t < T; ++t) {
                for (int hk = 0; hk < Hk; ++hk) {
                    float nk = 0.0f, nq = 0.0f;
                    float kv[D], qv[D];
                    for (int d = 0; d < D; ++d) { kv[d] = nd(rng); qv[d] = nd(rng); nk += kv[d]*kv[d]; nq += qv[d]*qv[d]; }
                    nk = 1.0f / std::sqrt(nk + 1e-6f);
                    nq = 1.0f / std::sqrt(nq + 1e-6f);
                    for (int d = 0; d < D; ++d) {
                        h_K[(static_cast<size_t>(t) * Hk + hk) * D + d] = __float2bfloat16(kv[d] * nk);
                        h_Q[(static_cast<size_t>(t) * Hk + hk) * D + d] = __float2bfloat16(qv[d] * nq);
                    }
                }
            }
            for (auto& x : h_V) x = __float2bfloat16(nd(rng));
            for (auto& x : h_Z) x = __float2bfloat16(nd(rng) * 2.0f);
            for (auto& x : h_dec) x = ud_dec(rng);
            for (auto& x : h_beta) x = ud_beta(rng);
            for (auto& x : h_gamma) x = 0.8f + 0.4f * std::abs(nd(rng));

            float *d_S = nullptr, *d_dec = nullptr, *d_beta = nullptr, *d_gamma = nullptr, *d_Yraw = nullptr;
            __nv_bfloat16 *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_Z = nullptr, *d_Y = nullptr;
            int8_t* d_par = nullptr;
            uint32_t* d_anc = nullptr;
            CK(cudaMalloc(&d_S, h_S.size() * sizeof(float)));
            CK(cudaMalloc(&d_Q, h_Q.size() * sizeof(__nv_bfloat16)));
            CK(cudaMalloc(&d_K, h_K.size() * sizeof(__nv_bfloat16)));
            CK(cudaMalloc(&d_V, h_V.size() * sizeof(__nv_bfloat16)));
            CK(cudaMalloc(&d_Z, h_Z.size() * sizeof(__nv_bfloat16)));
            CK(cudaMalloc(&d_dec, h_dec.size() * sizeof(float)));
            CK(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)));
            CK(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)));
            CK(cudaMalloc(&d_par, h_parent.size() * sizeof(int8_t)));
            CK(cudaMalloc(&d_anc, h_anc.size() * sizeof(uint32_t)));
            CK(cudaMalloc(&d_Yraw, static_cast<size_t>(T) * Hv * D * sizeof(float)));
            CK(cudaMalloc(&d_Y, static_cast<size_t>(T) * Hv * D * sizeof(__nv_bfloat16)));

            CK(cudaMemcpy(d_S, h_S.data(), h_S.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_Z, h_Z.data(), h_Z.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_dec, h_dec.data(), h_dec.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_par, h_parent.data(), h_parent.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_anc, h_anc.data(), h_anc.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

            // Test both do_wht64=true (EXL3/Qwen4) and do_wht64=false (NVFP4/FP8)
            for (bool do_wht : {true, false}) {
                const bool use_sig = (sh.Hv == 48); // Flash-Next uses sigmoid gate on some variants
                auto ref = gdn_tree_cpu_ref(h_S, h_Q, h_K, h_V, h_Z, h_dec, h_beta, h_gamma, h_parent, T, Hk, Hv, use_sig, do_wht);
                CK(cudaMemset(d_Y, 0, static_cast<size_t>(T) * Hv * D * sizeof(__nv_bfloat16)));
                kernels::launch_gdn_tree_wy_ck16_ro_h64<int8_t>(
                    d_S, d_Q, d_K, d_V, d_Z, d_dec, d_beta, d_gamma,
                    d_anc, d_par, d_Yraw, d_Y, T, Hk, Hv, nullptr, use_sig, do_wht);
                CK(cudaDeviceSynchronize());

                std::vector<uint16_t> h_Y_raw(static_cast<size_t>(T) * Hv * D);
                CK(cudaMemcpy(h_Y_raw.data(), d_Y, h_Y_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                std::vector<float> got(h_Y_raw.size());
                float max_abs = 0.0f;
                for (size_t i = 0; i < h_Y_raw.size(); ++i) {
                    if (do_wht) {
                        __half h; std::memcpy(&h, &h_Y_raw[i], sizeof(h));
                        got[i] = __half2float(h);
                    } else {
                        __nv_bfloat16 b; std::memcpy(&b, &h_Y_raw[i], sizeof(b));
                        got[i] = __bfloat162float(b);
                    }
                    REQUIRE(std::isfinite(got[i]), "B2.1 NaN/Inf in gdn_tree_wy_ck16_ro_b2_kernel output");
                    max_abs = std::max(max_abs, std::abs(got[i] - ref[i]));
                }
                const double cos = cosine_sim_f32(ref, got);
                if (do_wht) {
                    std::printf("  [B2.1] %-10s T=%2d (sig=%d wht=%d): cos=%.7f max_abs=%.5f\n",
                                sh.name, T, use_sig ? 1 : 0, do_wht ? 1 : 0, cos, max_abs);
                }
                REQUIRE(cos > 0.99990, "B2.1 GDN Tree-WY cosine similarity below 0.99990");
                REQUIRE(max_abs < 2e-2f, "B2.1 GDN Tree-WY max_abs too high");
            }

            // 10x CUDA Graph bit-exact determinism on Qwen4 T=16
            if (sh.Hv == 32 && T == 16) {
                cudaStream_t st = nullptr;
                CK(cudaStreamCreate(&st));
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                kernels::launch_gdn_tree_wy_ck16_ro_h64<int8_t>(
                    d_S, d_Q, d_K, d_V, d_Z, d_dec, d_beta, d_gamma,
                    d_anc, d_par, d_Yraw, d_Y, T, Hk, Hv, st, false, true);
                CK(cudaStreamEndCapture(st, &graph));
                CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                std::vector<uint16_t> first_bits(static_cast<size_t>(T) * Hv * D);
                std::vector<uint16_t> cur_bits(static_cast<size_t>(T) * Hv * D);
                for (int r = 0; r < 10; ++r) {
                    CK(cudaGraphLaunch(exec, st));
                    CK(cudaStreamSynchronize(st));
                    CK(cudaMemcpy(cur_bits.data(), d_Y, cur_bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    if (r == 0) first_bits = cur_bits;
                    else {
                        int diff = 0;
                        for (size_t i = 0; i < cur_bits.size(); ++i) if (cur_bits[i] != first_bits[i]) ++diff;
                        REQUIRE(diff == 0, "B2.1 CUDA Graph 10x determinism failed (diff_bits != 0)");
                    }
                }
                CK(cudaGraphExecDestroy(exec));
                CK(cudaGraphDestroy(graph));
                CK(cudaStreamDestroy(st));
                std::printf("  [B2.1] CUDA Graph 10x replay determinism (Qwen4 T=16): diff_bits = 0 PASS!\n");
            }

            // Cold-L2 paired timing: B2 1-launch vs legacy w5b4 2-launch (Qwen4)
            if (sh.Hv == 32) {
                uint8_t* d_flush = nullptr;
                constexpr size_t kFlushBytes = 128ULL * 1024ULL * 1024ULL;
                CK(cudaMalloc(&d_flush, kFlushBytes));
                cudaEvent_t e0, e1;
                CK(cudaEventCreate(&e0));
                CK(cudaEventCreate(&e1));

                auto time_fn = [&](bool b2_mode) -> float {
                    constexpr int kIters = 25;
                    std::vector<float> ms_list;
                    ms_list.reserve(kIters);
                    for (int it = 0; it < kIters; ++it) {
                        CK(cudaMemset(d_flush, it & 0xFF, kFlushBytes));
                        CK(cudaDeviceSynchronize());
                        CK(cudaEventRecord(e0));
                        if (b2_mode) {
                            kernels::gdn_tree_wy_ck16_ro_b2_kernel<int8_t, false, true><<<dim3(Hv, 8), 128>>>(
                                d_S, d_Q, d_K, d_V, d_Z, d_dec, d_beta, d_gamma,
                                d_anc, d_par, d_Yraw, d_Y, T, Hk, Hv);
                        } else {
                            kernels::gdn_tree_wy_ck16_ro_w5b4_kernel<int8_t, false, false, true><<<dim3(Hv, 8), 128>>>(
                                d_S, d_Q, d_K, d_V, d_Z, d_dec, d_beta, d_gamma,
                                d_anc, d_par, d_Yraw, d_Y, T, Hk, Hv);
                            kernels::gdn_wy_norm_gate_h64_w5b4_kernel<false, true><<<dim3((T + 3) / 4, Hv), 128>>>(
                                d_Yraw, d_Z, d_gamma, d_Y, T, Hv);
                        }
                        CK(cudaEventRecord(e1));
                        CK(cudaEventSynchronize(e1));
                        float ms = 0.0f;
                        CK(cudaEventElapsedTime(&ms, e0, e1));
                        ms_list.push_back(ms * 1000.0f);
                    }
                    std::sort(ms_list.begin(), ms_list.end());
                    return ms_list[kIters / 2];
                };
                const float us_old = time_fn(false);
                const float us_b2  = time_fn(true);
                std::printf("  [B2.1 Cold-L2] Qwen4 T=%2d: legacy_w5b4_2launch=%.2f us  b2_1launch=%.2f us  speedup=%.2fx\n",
                            T, us_old, us_b2, us_old / std::max(0.01f, us_b2));
                CK(cudaEventDestroy(e0));
                CK(cudaEventDestroy(e1));
                CK(cudaFree(d_flush));
            }

            CK(cudaFree(d_S)); CK(cudaFree(d_Q)); CK(cudaFree(d_K)); CK(cudaFree(d_V));
            CK(cudaFree(d_Z)); CK(cudaFree(d_dec)); CK(cudaFree(d_beta)); CK(cudaFree(d_gamma));
            CK(cudaFree(d_par)); CK(cudaFree(d_anc)); CK(cudaFree(d_Yraw)); CK(cudaFree(d_Y));
        }
    }
    std::printf("[B2.1] PASS!\n");
}

// Exact FP32 CPU reference for tree attention over committed [0..base_pos-1] + tree ancestors anc(t)
std::vector<float> qsa_tree_cpu_ref(
    const std::vector<__nv_bfloat16>& K_comm, // [base_pos, Hkv, D]
    const std::vector<__nv_bfloat16>& V_comm, // [base_pos, Hkv, D]
    const std::vector<__nv_bfloat16>& Q_tree, // [T, Hq, D]
    const std::vector<__nv_bfloat16>& K_tree, // [T, Hkv, D]
    const std::vector<__nv_bfloat16>& V_tree, // [T, Hkv, D]
    const std::vector<__nv_bfloat16>& gate,   // [T, Hq, D]
    const std::vector<uint32_t>& anc_mask,
    int base_pos, int T, int Hq, int Hkv, bool fuse_h64
) {
    constexpr int D = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int gqa = Hq / Hkv;
    std::vector<float> out(static_cast<size_t>(T) * Hq * D, 0.0f);

    for (int t = 0; t < T; ++t) {
        for (int hq = 0; hq < Hq; ++hq) {
            const int hkv = hq / gqa;
            std::vector<float> scores;
            std::vector<int> src_kind; // 0=comm, 1=tree
            std::vector<int> src_idx;
            scores.reserve(base_pos + T);

            const __nv_bfloat16* qp = Q_tree.data() + (static_cast<size_t>(t) * Hq + hq) * D;
            float max_s = -1e30f;
            for (int p = 0; p < base_pos; ++p) {
                const __nv_bfloat16* kp = K_comm.data() + (static_cast<size_t>(p) * Hkv + hkv) * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += static_cast<double>(__bfloat162float(qp[d])) * static_cast<double>(__bfloat162float(kp[d]));
                const float s = static_cast<float>(dot) * scale;
                scores.push_back(s); src_kind.push_back(0); src_idx.push_back(p);
                if (s > max_s) max_s = s;
            }
            for (int j = 0; j < T; ++j) {
                if (((anc_mask[t] >> j) & 1u) == 0u) continue;
                const __nv_bfloat16* kp = K_tree.data() + (static_cast<size_t>(j) * Hkv + hkv) * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += static_cast<double>(__bfloat162float(qp[d])) * static_cast<double>(__bfloat162float(kp[d]));
                const float s = static_cast<float>(dot) * scale;
                scores.push_back(s); src_kind.push_back(1); src_idx.push_back(j);
                if (s > max_s) max_s = s;
            }
            double sum_w = 0.0;
            std::vector<double> acc(D, 0.0);
            for (size_t i = 0; i < scores.size(); ++i) {
                const double w = std::exp(static_cast<double>(scores[i] - max_s));
                sum_w += w;
                const __nv_bfloat16* vp = (src_kind[i] == 0)
                    ? (V_comm.data() + (static_cast<size_t>(src_idx[i]) * Hkv + hkv) * D)
                    : (V_tree.data() + (static_cast<size_t>(src_idx[i]) * Hkv + hkv) * D);
                for (int d = 0; d < D; ++d) acc[d] += w * static_cast<double>(__bfloat162float(vp[d]));
            }
            const __nv_bfloat16* gp = gate.data() + (static_cast<size_t>(t) * Hq + hq) * D;
            float y[D];
            for (int d = 0; d < D; ++d) {
                const float g = 1.0f / (1.0f + std::exp(-__bfloat162float(gp[d])));
                y[d] = static_cast<float>(acc[d] / sum_w) * g;
            }
            if (fuse_h64) {
                for (int blk = 0; blk < 4; ++blk) wht64_cpu_inplace(y + blk * 64);
            }
            float* dst = out.data() + (static_cast<size_t>(t) * Hq + hq) * D;
            for (int d = 0; d < D; ++d) dst[d] = y[d];
        }
    }
    return out;
}

// ============================================================================
// TEST 2: B2.2 K4V4 + DEFECT (Mode 0 & Mode 1) Tree Verify & Commit Parity
// ============================================================================
void test_b2_2_k4v4_defect_tree_verify() {
    std::printf("[B2.2] Testing K4V4 & A3 DEFECT (Mode 0 Zero-Cal + Mode 1 DKM1) Tree Verify + Commit...\n");
    constexpr int D = 256;
    constexpr int Hq = 16;
    constexpr int Hkv = 2;
    constexpr int T = 8;
    constexpr int kTailPages = 2;
    constexpr int kMaxPages = 4; // 2048 tokens
    constexpr int kSplits = 8;

    std::mt19937 rng(77721);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<int8_t> h_parent;
    std::vector<uint32_t> h_anc;
    make_test_tree(T, h_parent, h_anc);

    // Build a synthetic DKM1 codebook [Hkv, 128, 16] __half2 (16 unit-circle-ish centroids)
    std::vector<__half2> h_cb(static_cast<size_t>(Hkv) * 128 * 16);
    for (int h = 0; h < Hkv; ++h) {
        for (int p = 0; p < 128; ++p) {
            for (int c = 0; c < 16; ++c) {
                const float r = (c < 8) ? 0.35f : 0.85f;
                const float ang = static_cast<float>(c & 7) * (6.2831853f / 8.0f) + 0.13f * static_cast<float>(p & 3);
                h_cb[(static_cast<size_t>(h) * 128 + p) * 16 + c] = __floats2half2_rn(r * std::cos(ang), r * std::sin(ang));
            }
        }
    }
    __half2* d_cb = nullptr;
    CK(cudaMalloc(&d_cb, h_cb.size() * sizeof(__half2)));
    CK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(__half2), cudaMemcpyHostToDevice));

    // Shared device buffers
    std::vector<int32_t> h_pt(kMaxPages);
    for (int i = 0; i < kMaxPages; ++i) h_pt[i] = i;
    int32_t* d_pt = nullptr;
    CK(cudaMalloc(&d_pt, kMaxPages * sizeof(int32_t)));
    CK(cudaMemcpy(d_pt, h_pt.data(), kMaxPages * sizeof(int32_t), cudaMemcpyHostToDevice));

    uint8_t*  d_k4 = nullptr;
    float*    d_sc = nullptr;
    uint32_t* d_def = nullptr;
    __half*   d_ktail = nullptr;
    __half*   d_vtail = nullptr;
    int32_t*  d_tpids = nullptr;
    CK(cudaMalloc(&d_k4, static_cast<size_t>(kMaxPages) * Hkv * 128 * 1024));
    CK(cudaMalloc(&d_sc, static_cast<size_t>(kMaxPages) * Hkv * 128 * 8 * sizeof(float)));
    CK(cudaMalloc(&d_def, static_cast<size_t>(kMaxPages) * Hkv * 128 * kernels::qsa_defect::kDefectBlockU32 * sizeof(uint32_t)));
    CK(cudaMalloc(&d_ktail, static_cast<size_t>(kTailPages) * Hkv * 512 * D * sizeof(__half)));
    CK(cudaMalloc(&d_vtail, static_cast<size_t>(kTailPages) * Hkv * 512 * D * sizeof(__half)));
    CK(cudaMalloc(&d_tpids, kernels::qsa_k4v4::kMaxTailPages * sizeof(int32_t)));

    kernels::qsa_k4v4::RollingTailView<__half> tail_view{d_ktail, d_vtail, d_tpids, kTailPages};
    kernels::qsa_k4v4::RollingTailConstView<__half> tail_ro(tail_view);

    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
    CK(cudaMalloc(&d_pm, static_cast<size_t>(T) * Hq * kSplits * sizeof(float)));
    CK(cudaMalloc(&d_pl, static_cast<size_t>(T) * Hq * kSplits * sizeof(float)));
    CK(cudaMalloc(&d_po, static_cast<size_t>(T) * Hq * kSplits * D * sizeof(float)));

    __nv_bfloat16 *d_Qt = nullptr, *d_Kt = nullptr, *d_Vt = nullptr, *d_gate = nullptr, *d_Y = nullptr;
    uint32_t* d_anc = nullptr;
    int32_t *d_cpos = nullptr, *d_bpos = nullptr;
    CK(cudaMalloc(&d_Qt, static_cast<size_t>(T) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Kt, static_cast<size_t>(T) * Hkv * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Vt, static_cast<size_t>(T) * Hkv * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_gate, static_cast<size_t>(T) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y, static_cast<size_t>(T) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_anc, T * sizeof(uint32_t)));
    CK(cudaMalloc(&d_cpos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_bpos, sizeof(int32_t)));
    CK(cudaMemcpy(d_anc, h_anc.data(), T * sizeof(uint32_t), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_Qt(static_cast<size_t>(T) * Hq * D);
    std::vector<__nv_bfloat16> h_Kt(static_cast<size_t>(T) * Hkv * D);
    std::vector<__nv_bfloat16> h_Vt(static_cast<size_t>(T) * Hkv * D);
    std::vector<__nv_bfloat16> h_gate(static_cast<size_t>(T) * Hq * D);
    for (auto& x : h_Qt) x = __float2bfloat16(nd(rng));
    for (auto& x : h_Kt) x = __float2bfloat16(nd(rng));
    for (auto& x : h_Vt) x = __float2bfloat16(nd(rng));
    for (auto& x : h_gate) x = __float2bfloat16(nd(rng) * 2.0f);
    CK(cudaMemcpy(d_Qt, h_Qt.data(), h_Qt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Kt, h_Kt.data(), h_Kt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Vt, h_Vt.data(), h_Vt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    const int base_positions[] = {0, 64, 1200};
    for (int base_pos : base_positions) {
        std::vector<__nv_bfloat16> h_Kc(static_cast<size_t>(std::max(1, base_pos)) * Hkv * D);
        std::vector<__nv_bfloat16> h_Vc(static_cast<size_t>(std::max(1, base_pos)) * Hkv * D);
        std::vector<int32_t> h_pos(std::max(1, base_pos));
        for (int p = 0; p < base_pos; ++p) {
            h_pos[p] = p;
            for (int i = 0; i < Hkv * D; ++i) {
                h_Kc[static_cast<size_t>(p) * Hkv * D + i] = __float2bfloat16(nd(rng));
                h_Vc[static_cast<size_t>(p) * Hkv * D + i] = __float2bfloat16(nd(rng));
            }
        }
        __nv_bfloat16 *d_Kc = nullptr, *d_Vc = nullptr;
        int32_t* d_pos = nullptr;
        CK(cudaMalloc(&d_Kc, h_Kc.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_Vc, h_Vc.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
        CK(cudaMemcpy(d_Kc, h_Kc.data(), h_Kc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Vc, h_Vc.data(), h_Vc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        const int cpos_val = (base_pos > 0) ? (base_pos - 1) : 0;
        std::vector<int32_t> h_cpos(T, cpos_val);
        CK(cudaMemcpy(d_cpos, h_cpos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bpos, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice));

        for (bool fuse_h64 : {false, true}) {
            auto ref = qsa_tree_cpu_ref(h_Kc, h_Vc, h_Qt, h_Kt, h_Vt, h_gate, h_anc, base_pos, T, Hq, Hkv, fuse_h64);

            // (A) K4V4 + Rolling FP16 Tail
            kernels::qsa_k4v4::launch_qsa_k4v4_tail_reset(tail_view);
            if (base_pos > 0) {
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_write_kv<D, __half, __nv_bfloat16>(
                    d_Kc, d_Vc, tail_view, d_k4, d_sc, d_pt, d_pos, base_pos, Hkv);
            }
            if (fuse_h64) {
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_decode_tree<D, __half, true>(
                    d_Qt, d_Kt, d_Vt, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail_ro,
                    d_pt, d_cpos, d_bpos, d_anc, nullptr, 0, d_gate, d_pm, d_pl, d_po, d_Y, T, Hq, Hkv, kSplits);
            } else {
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_decode_tree<D, __half, false>(
                    d_Qt, d_Kt, d_Vt, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail_ro,
                    d_pt, d_cpos, d_bpos, d_anc, nullptr, 0, d_gate, d_pm, d_pl, d_po, d_Y, T, Hq, Hkv, kSplits);
            }
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> h_Y_raw(static_cast<size_t>(T) * Hq * D);
            CK(cudaMemcpy(h_Y_raw.data(), d_Y, h_Y_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            std::vector<float> got_k4(h_Y_raw.size());
            for (size_t i = 0; i < h_Y_raw.size(); ++i) {
                if (fuse_h64) {
                    __half h; std::memcpy(&h, &h_Y_raw[i], sizeof(h));
                    got_k4[i] = __half2float(h);
                } else {
                    __nv_bfloat16 b; std::memcpy(&b, &h_Y_raw[i], sizeof(b));
                    got_k4[i] = __bfloat162float(b);
                }
                REQUIRE(std::isfinite(got_k4[i]), "B2.2 K4V4 tree verify NaN/Inf");
            }
            const double cos_k4 = cosine_sim_f32(ref, got_k4);
            const double thresh_k4 = (base_pos <= 1024) ? 0.9995 : 0.990;
            REQUIRE(cos_k4 > thresh_k4, "B2.2 K4V4 tree verify cosine below threshold");

            // Regression check for Pro Review Critical #1 (ln vs log2 base in K4V4 tree reducer):
            // Compare K4V4 tree node t=0 against sequential `launch_qsa_k4v4_tail_decode` on high-magnitude Q/K!
            if (base_pos == 1200 && !fuse_h64) {
                std::vector<__nv_bfloat16> h_Qt_hi = h_Qt, h_Kc_hi = h_Kc;
                for (auto& x : h_Qt_hi) x = __float2bfloat16(__bfloat162float(x) * 6.0f);
                for (auto& x : h_Kc_hi) x = __float2bfloat16(__bfloat162float(x) * 4.0f);
                __nv_bfloat16 *d_Qt_hi = nullptr, *d_Kc_hi = nullptr;
                int32_t* d_rpos = nullptr;
                int32_t root_pos = base_pos;
                CK(cudaMalloc(&d_Qt_hi, h_Qt_hi.size() * sizeof(__nv_bfloat16)));
                CK(cudaMalloc(&d_Kc_hi, h_Kc_hi.size() * sizeof(__nv_bfloat16)));
                CK(cudaMalloc(&d_rpos, sizeof(int32_t)));
                CK(cudaMemcpy(d_Qt_hi, h_Qt_hi.data(), h_Qt_hi.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_Kc_hi, h_Kc_hi.data(), h_Kc_hi.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_rpos, &root_pos, sizeof(int32_t), cudaMemcpyHostToDevice));

                kernels::qsa_k4v4::launch_qsa_k4v4_tail_reset(tail_view);
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_write_kv<D, __half, __nv_bfloat16>(
                    d_Kc_hi, d_Vc, tail_view, d_k4, d_sc, d_pt, d_pos, base_pos, Hkv);
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_decode_tree<D, __half, false>(
                    d_Qt_hi, d_Kt, d_Vt, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail_ro,
                    d_pt, d_cpos, d_bpos, d_anc, nullptr, 0, d_gate, d_pm, d_pl, d_po, d_Y, T, Hq, Hkv, kSplits);
                CK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> h_Yt0(static_cast<size_t>(Hq) * D);
                CK(cudaMemcpy(h_Yt0.data(), d_Y, h_Yt0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                // Sequential reference: append K_tree[0]/V_tree[0] at pos=1200 and run `launch_qsa_k4v4_tail_decode`
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_write_kv<D, __half, __nv_bfloat16>(
                    d_Kt, d_Vt, tail_view, d_k4, d_sc, d_pt, d_rpos, 1, Hkv);
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_decode<D, __half, false>(
                    d_Qt_hi, reinterpret_cast<const uint32_t*>(d_k4), d_sc, tail_ro,
                    d_pt, d_rpos, nullptr, 0, d_gate, d_pm, d_pl, d_po, d_Y, 1, Hq, Hkv, kSplits);
                CK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> h_Ys0(static_cast<size_t>(Hq) * D);
                CK(cudaMemcpy(h_Ys0.data(), d_Y, h_Ys0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                std::vector<float> ft0(h_Yt0.size()), fs0(h_Ys0.size());
                for (size_t i = 0; i < h_Yt0.size(); ++i) {
                    ft0[i] = __bfloat162float(h_Yt0[i]);
                    fs0[i] = __bfloat162float(h_Ys0[i]);
                }
                const double cos_k4_hi = cosine_sim_f32(fs0, ft0);
                std::printf("  [B2.2] K4V4 high-logit (ln->log2) tree vs seq t=0 parity: cos=%.7f\n", cos_k4_hi);
                REQUIRE(cos_k4_hi > 0.9999, "B2.2 K4V4 high-logit ln->log2 tree vs seq parity failed!");

                // Also test pure-compressed tail_pages == 0 path (no Rolling Tail)
                kernels::qsa_k4v4::RollingTailView<__half> no_tail{nullptr, nullptr, nullptr, 0};
                kernels::qsa_k4v4::RollingTailConstView<__half> no_tail_ro(no_tail);
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_write_kv<D, __half, __nv_bfloat16>(
                    d_Kc_hi, d_Vc, no_tail, d_k4, d_sc, d_pt, d_pos, base_pos, Hkv);
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_decode_tree<D, __half, false>(
                    d_Qt_hi, d_Kt, d_Vt, reinterpret_cast<const uint32_t*>(d_k4), d_sc, no_tail_ro,
                    d_pt, d_cpos, d_bpos, d_anc, nullptr, 0, d_gate, d_pm, d_pl, d_po, d_Y, T, Hq, Hkv, kSplits);
                CK(cudaDeviceSynchronize());
                CK(cudaFree(d_Qt_hi)); CK(cudaFree(d_Kc_hi)); CK(cudaFree(d_rpos));
            }

            // (B) A3 DEFECT Mode 0 (Zero-Cal H128*D_128) & Mode 1 (Calibrated DKM1 H64*D_64)
            for (int mode = 0; mode <= 1; ++mode) {
                kernels::qsa_defect::DefectMainKvLayerDesc desc{(mode == 1) ? d_cb : nullptr, 1000000.0f};
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_reset(tail_view);
                if (base_pos > 0) {
                    kernels::qsa_defect::launch_qsa_defect_tail_write_kv<D, 64, __half, __nv_bfloat16>(
                        d_Kc, d_Vc, tail_view, d_def, desc, d_pt, d_pos, base_pos, Hkv);
                }
                if (fuse_h64) {
                    kernels::qsa_defect::launch_qsa_defect_tail_decode_tree<D, 64, __half, true>(
                        d_Qt, d_Kt, d_Vt, d_def, desc, tail_ro,
                        d_pt, d_cpos, d_bpos, d_anc, nullptr, 0, d_gate, d_pm, d_pl, d_po, d_Y, T, Hq, Hkv, kSplits);
                } else {
                    kernels::qsa_defect::launch_qsa_defect_tail_decode_tree<D, 64, __half, false>(
                        d_Qt, d_Kt, d_Vt, d_def, desc, tail_ro,
                        d_pt, d_cpos, d_bpos, d_anc, nullptr, 0, d_gate, d_pm, d_pl, d_po, d_Y, T, Hq, Hkv, kSplits);
                }
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(h_Y_raw.data(), d_Y, h_Y_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                std::vector<float> got_def(h_Y_raw.size());
                for (size_t i = 0; i < h_Y_raw.size(); ++i) {
                    if (fuse_h64) {
                        __half h; std::memcpy(&h, &h_Y_raw[i], sizeof(h));
                        got_def[i] = __half2float(h);
                    } else {
                        __nv_bfloat16 b; std::memcpy(&b, &h_Y_raw[i], sizeof(b));
                        got_def[i] = __bfloat162float(b);
                    }
                    REQUIRE(std::isfinite(got_def[i]), "B2.2 DEFECT tree verify NaN/Inf");
                }
                const double cos_def = cosine_sim_f32(ref, got_def);
                // On base_pos <= 1024 (all in Rolling FP16 Tail), compare directly to FP32 ref (> 0.9995).
                // On base_pos == 1200 (1024 compressed 2-bit DEFECT history + 176 FP16 tail),
                // verify exact parity (cos > 0.9999) of tree node t=0 vs sequential `launch_qsa_defect_tail_decode`
                // on the exact same quantized KV pages + tree root K_tree[0]/V_tree[0] written at pos=1200!
                double cos_seq_t0 = 1.0;
                if (base_pos > 1024) {
                    int32_t root_pos = base_pos;
                    int32_t* d_rpos = nullptr;
                    CK(cudaMalloc(&d_rpos, sizeof(int32_t)));
                    CK(cudaMemcpy(d_rpos, &root_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
                    kernels::qsa_defect::launch_qsa_defect_tail_write_kv<D, 64, __half, __nv_bfloat16>(
                        d_Kt, d_Vt, tail_view, d_def, desc, d_pt, d_rpos, 1, Hkv);
                    if (fuse_h64) {
                        kernels::qsa_defect::launch_qsa_defect_tail_decode<D, 64, __half, true>(
                            d_Qt, d_def, desc, tail_ro, d_pt, d_rpos, nullptr, 0,
                            d_gate, d_pm, d_pl, d_po, d_Y, 1, Hq, Hkv, kSplits);
                    } else {
                        kernels::qsa_defect::launch_qsa_defect_tail_decode<D, 64, __half, false>(
                            d_Qt, d_def, desc, tail_ro, d_pt, d_rpos, nullptr, 0,
                            d_gate, d_pm, d_pl, d_po, d_Y, 1, Hq, Hkv, kSplits);
                    }
                    CK(cudaDeviceSynchronize());
                    std::vector<uint16_t> h_Y0(static_cast<size_t>(Hq) * D);
                    CK(cudaMemcpy(h_Y0.data(), d_Y, h_Y0.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    std::vector<float> seq_t0(h_Y0.size()), tree_t0(h_Y0.size());
                    for (size_t i = 0; i < h_Y0.size(); ++i) {
                        if (fuse_h64) {
                            __half h; std::memcpy(&h, &h_Y0[i], sizeof(h));
                            seq_t0[i] = __half2float(h);
                        } else {
                            __nv_bfloat16 b; std::memcpy(&b, &h_Y0[i], sizeof(b));
                            seq_t0[i] = __bfloat162float(b);
                        }
                        tree_t0[i] = got_def[i];
                    }
                    cos_seq_t0 = cosine_sim_f32(seq_t0, tree_t0);
                    CK(cudaFree(d_rpos));
                }
                if (fuse_h64) {
                    std::printf("  [B2.2] base_pos=%4d h64=1: K4V4 cos_fp32=%.6f  DEFECT_M%d cos_fp32=%.6f  cos_vs_seq_t0=%.6f\n",
                                base_pos, cos_k4, mode, cos_def, cos_seq_t0);
                }
                if (base_pos <= 1024) {
                    REQUIRE(cos_def > 0.9995, "B2.2 DEFECT tail-only tree verify cosine below 0.9995");
                } else {
                    REQUIRE(cos_seq_t0 > 0.9999, "B2.2 DEFECT tree verify t=0 mismatch vs sequential DEFECT decode");
                    REQUIRE(cos_def > 0.90, "B2.2 DEFECT compressed tree verify sanity cos vs FP32 below 0.90");
                }
            }
        }

        // Winning-path commit check at base_pos == 1200 (commit 3 nodes along branch -> decode at pos=1202)
        if (base_pos == 1200) {
            const int win_nodes[3] = {0, 5, 6}; // root -> root sibling -> child of root sibling
            std::vector<__nv_bfloat16> h_Kwin(3ULL * Hkv * D);
            std::vector<__nv_bfloat16> h_Vwin(3ULL * Hkv * D);
            std::vector<int32_t> h_wpos = {1200, 1201, 1202};
            for (int k = 0; k < 3; ++k) {
                std::memcpy(&h_Kwin[static_cast<size_t>(k) * Hkv * D], &h_Kt[static_cast<size_t>(win_nodes[k]) * Hkv * D], Hkv * D * sizeof(__nv_bfloat16));
                std::memcpy(&h_Vwin[static_cast<size_t>(k) * Hkv * D], &h_Vt[static_cast<size_t>(win_nodes[k]) * Hkv * D], Hkv * D * sizeof(__nv_bfloat16));
            }
            __nv_bfloat16 *d_Kw = nullptr, *d_Vw = nullptr;
            int32_t* d_wp = nullptr;
            CK(cudaMalloc(&d_Kw, h_Kwin.size() * sizeof(__nv_bfloat16)));
            CK(cudaMalloc(&d_Vw, h_Vwin.size() * sizeof(__nv_bfloat16)));
            CK(cudaMalloc(&d_wp, 3 * sizeof(int32_t)));
            CK(cudaMemcpy(d_Kw, h_Kwin.data(), h_Kwin.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_Vw, h_Vwin.data(), h_Vwin.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_wp, h_wpos.data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice));

            // Commit to DEFECT Mode 0 and verify next-token decode matches exact full-sequence DEFECT write!
            kernels::qsa_defect::DefectMainKvLayerDesc desc0{nullptr, 1000000.0f};
            kernels::qsa_k4v4::launch_qsa_k4v4_tail_reset(tail_view);
            kernels::qsa_defect::launch_qsa_defect_tail_write_kv<D, 64, __half, __nv_bfloat16>(
                d_Kc, d_Vc, tail_view, d_def, desc0, d_pt, d_pos, base_pos, Hkv);
            kernels::qsa_defect::launch_qsa_defect_tail_write_kv<D, 64, __half, __nv_bfloat16>(
                d_Kw, d_Vw, tail_view, d_def, desc0, d_pt, d_wp, 3, Hkv);
            int32_t next_pos = 1202;
            CK(cudaMemcpy(d_cpos, &next_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
            kernels::qsa_defect::launch_qsa_defect_tail_decode<D, 64, __half, false>(
                d_Qt, d_def, desc0, tail_ro, d_pt, d_cpos, nullptr, 0,
                d_gate, d_pm, d_pl, d_po, d_Y, 1, Hq, Hkv, kSplits);
            CK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> h_Y1(static_cast<size_t>(Hq) * D);
            CK(cudaMemcpy(h_Y1.data(), d_Y, h_Y1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            std::vector<float> got1(h_Y1.size());
            for (size_t i = 0; i < h_Y1.size(); ++i) got1[i] = __bfloat162float(h_Y1[i]);

            // Compare against single-shot full sequential [0..1202] DEFECT write + decode (MUST be bit/near-bit exact!)
            std::vector<__nv_bfloat16> h_Kc_full = h_Kc;
            std::vector<__nv_bfloat16> h_Vc_full = h_Vc;
            h_Kc_full.insert(h_Kc_full.end(), h_Kwin.begin(), h_Kwin.end());
            h_Vc_full.insert(h_Vc_full.end(), h_Vwin.begin(), h_Vwin.end());
            std::vector<int32_t> h_pos_full(1203);
            for (int p = 0; p < 1203; ++p) h_pos_full[p] = p;
            __nv_bfloat16 *d_Kcf = nullptr, *d_Vcf = nullptr;
            int32_t* d_posf = nullptr;
            CK(cudaMalloc(&d_Kcf, h_Kc_full.size() * sizeof(__nv_bfloat16)));
            CK(cudaMalloc(&d_Vcf, h_Vc_full.size() * sizeof(__nv_bfloat16)));
            CK(cudaMalloc(&d_posf, h_pos_full.size() * sizeof(int32_t)));
            CK(cudaMemcpy(d_Kcf, h_Kc_full.data(), h_Kc_full.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_Vcf, h_Vc_full.data(), h_Vc_full.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_posf, h_pos_full.data(), h_pos_full.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            kernels::qsa_k4v4::launch_qsa_k4v4_tail_reset(tail_view);
            kernels::qsa_defect::launch_qsa_defect_tail_write_kv<D, 64, __half, __nv_bfloat16>(
                d_Kcf, d_Vcf, tail_view, d_def, desc0, d_pt, d_posf, 1203, Hkv);
            kernels::qsa_defect::launch_qsa_defect_tail_decode<D, 64, __half, false>(
                d_Qt, d_def, desc0, tail_ro, d_pt, d_cpos, nullptr, 0,
                d_gate, d_pm, d_pl, d_po, d_Y, 1, Hq, Hkv, kSplits);
            CK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> h_Yref(static_cast<size_t>(Hq) * D);
            CK(cudaMemcpy(h_Yref.data(), d_Y, h_Yref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            std::vector<float> ref1(h_Yref.size());
            for (size_t i = 0; i < h_Yref.size(); ++i) ref1[i] = __bfloat162float(h_Yref[i]);
            const double cos_commit = cosine_sim_f32(ref1, got1);
            std::printf("  [B2.2] DEFECT Mode 0 winning-path commit (pos 1200..1202 -> decode vs full seq): cos=%.7f\n", cos_commit);
            REQUIRE(cos_commit > 0.99999, "B2.2 DEFECT winning-path commit parity vs full sequential failed");

            CK(cudaFree(d_Kcf)); CK(cudaFree(d_Vcf)); CK(cudaFree(d_posf));
            CK(cudaFree(d_Kw)); CK(cudaFree(d_Vw)); CK(cudaFree(d_wp));
        }

        CK(cudaFree(d_Kc)); CK(cudaFree(d_Vc)); CK(cudaFree(d_pos));
    }

    CK(cudaFree(d_cb)); CK(cudaFree(d_pt)); CK(cudaFree(d_k4)); CK(cudaFree(d_sc)); CK(cudaFree(d_def));
    CK(cudaFree(d_ktail)); CK(cudaFree(d_vtail)); CK(cudaFree(d_tpids));
    CK(cudaFree(d_pm)); CK(cudaFree(d_pl)); CK(cudaFree(d_po));
    CK(cudaFree(d_Qt)); CK(cudaFree(d_Kt)); CK(cudaFree(d_Vt)); CK(cudaFree(d_gate)); CK(cudaFree(d_Y));
    CK(cudaFree(d_anc)); CK(cudaFree(d_cpos)); CK(cudaFree(d_bpos));
    std::printf("[B2.2] PASS!\n");
}

// ============================================================================
// TEST 3: B2.3 Perturbed-Margin Online-Calibrated dE/dC + Controller Getters
// ============================================================================
void test_b2_3_dedc_calibrated() {
    std::printf("[B2.3] Testing Perturbed-Margin Online-Calibrated dE/dC & BayesianSpecController getters...\n");

    // 1) Plateau over-drafting prevention via margin_eps
    // Construct probs where k=4 has rate ~ R and k=5 has rate ~ 1.005 * R (< 1.015 hurdle)
    const double probs_plateau[8] = {0.90, 0.85, 0.80, 0.75, 0.25, 0.20, 0.10, 0.05};
    const int k_no_margin = optc::choose_dmtp_spec_width_dedc_probs(probs_plateau, 8, 2, 8, 3200.0, 175.0, 0.0);
    const int k_with_margin = optc::choose_dmtp_spec_width_dedc_probs(probs_plateau, 8, 2, 8, 3200.0, 175.0, 0.015);
    std::printf("  [B2.3] Plateau check: k(margin=0)=%d  k(margin=0.015)=%d\n", k_no_margin, k_with_margin);
    REQUIRE(k_with_margin <= k_no_margin, "B2.3 margin_eps must not increase width on plateau");

    // 2) Margin_12 damping: narrow p1-p2 reduces width vs sharp p1-p2 with identical p1!
    std::array<int32_t, 8> drafts{10, 11, 12, 13, 14, 15, 16, 17};
    std::array<optc::dmtp::DmtpDraftDist, 8> dists_sharp{}, dists_ambig{};
    for (int j = 0; j < 8; ++j) {
        dists_sharp[j].n = 2;
        dists_sharp[j].ids[0] = drafts[j]; dists_sharp[j].probs[0] = 0.50f;
        dists_sharp[j].ids[1] = 999;       dists_sharp[j].probs[1] = 0.05f; // margin = 0.45

        dists_ambig[j].n = 2;
        dists_ambig[j].ids[0] = drafts[j]; dists_ambig[j].probs[0] = 0.50f;
        dists_ambig[j].ids[1] = 999;       dists_ambig[j].probs[1] = 0.48f; // margin = 0.02
    }
    const int k_sharp = optc::choose_dmtp_spec_width_dedc_calibrated(
        drafts.data(), dists_sharp.data(), 64, false, 1, 8, 3200.0, 175.0, nullptr, 0, 0.015);
    const int k_ambig = optc::choose_dmtp_spec_width_dedc_calibrated(
        drafts.data(), dists_ambig.data(), 64, false, 1, 8, 3200.0, 175.0, nullptr, 0, 0.015);
    std::printf("  [B2.3] Margin_12 damping: k(sharp m12=0.45)=%d  k(ambig m12=0.02)=%d\n", k_sharp, k_ambig);
    REQUIRE(k_ambig <= k_sharp, "B2.3 narrow margin_12 must not pick larger width than sharp margin_12");

    // 3) Online slope adaptation: high 256K verify slope tightens k vs low 1K slope
    const int k_1k   = optc::choose_dmtp_spec_width_dedc_calibrated(
        drafts.data(), dists_sharp.data(), 64, false, 1, 8, 3200.0, 120.0, nullptr, 0, 0.015);
    const int k_256k = optc::choose_dmtp_spec_width_dedc_calibrated(
        drafts.data(), dists_sharp.data(), 64, false, 1, 8, 3200.0, 950.0, nullptr, 0, 0.015);
    std::printf("  [B2.3] Online slope adaptation: k(1K slope=120us)=%d  k(256K slope=950us)=%d\n", k_1k, k_256k);
    REQUIRE(k_256k < k_1k, "B2.3 higher verify slope must tighten speculative width");

    // 4) BayesianSpecController getters + PreDrawSlotFeature::margin_12
    optc::BayesianSpecController ctrl;
    REQUIRE(ctrl.est_base_verify_ms() > 0.0, "est_base_verify_ms must be > 0");
    REQUIRE(ctrl.est_verify_per_tok_ms() > 0.0, "est_verify_per_tok_ms must be > 0");
    optc::PreDrawSlotFeature f{};
    f.top1_prob = 0.62f; f.sum_p_sq = 0.44f; f.p_draft = 0.62f; f.margin_12 = 0.40f; f.valid = true;
    const double pcal = ctrl.calibrated_drafter_slot_prob(0, false, &f);
    REQUIRE(pcal > 0.0 && pcal <= 1.0, "calibrated_drafter_slot_prob out of range");
    std::printf("[B2.3] PASS!\n");
}

// ============================================================================
// TEST 4: B2.4 Mode C Entropy-Gated Iso-Route Same-T Swap + TVD = 0 Proof
// ============================================================================
void test_b2_4_same_t_iso_route_and_tvd() {
    std::printf("[B2.4] Testing Mode C Same-T Iso-Route Swap + 100,000-trial TVD = 0 proof...\n");
#ifdef _WIN32
    _putenv_s("OPTC_DMTP_TREE_MODE", "2");
    _putenv_s("OPTC_DMTP_TREE_P1_GATE", "0.55");
    _putenv_s("OPTC_DMTP_TREE_SWAP_MARGIN", "0.05");
#else
    setenv("OPTC_DMTP_TREE_MODE", "2", 1);
    setenv("OPTC_DMTP_TREE_P1_GATE", "0.55", 1);
    setenv("OPTC_DMTP_TREE_SWAP_MARGIN", "0.05", 1);
#endif
    REQUIRE(optc::dmtp_tree_same_t_enabled(), "OPTC_DMTP_TREE_MODE=2 must enable Mode C same_t");

    constexpr int V = 16;
    constexpr int k_sp = 5;
    std::array<int32_t, 8> drafts{1, 2, 3, 4, 5, 6, 7, 8};
    std::array<optc::dmtp::DmtpDraftDist, 8> q_dists{};
    optc::dmtp::DmtpTreeExtras extras{};

    // (A) High-confidence prompt (p1 >= 0.85 across slots 0..2) -> MUST stay linear!
    for (int d = 0; d < 8; ++d) {
        extras.slot_ids[d][0] = drafts[d]; extras.slot_probs[d][0] = 0.88f;
        extras.slot_ids[d][1] = (drafts[d] + 1) % V; extras.slot_probs[d][1] = 0.08f;
        extras.slot_ids[d][2] = (drafts[d] + 2) % V; extras.slot_probs[d][2] = 0.04f;
        q_dists[d].n = 3;
        for (int c = 0; c < 3; ++c) { q_dists[d].ids[c] = extras.slot_ids[d][c]; q_dists[d].probs[c] = extras.slot_probs[d][c]; }
    }
    auto lin = optc::build_dmtp_tree_plan(0, drafts.data(), q_dists.data(), extras, k_sp, 16, 0.15f, 64, true, V, 8);
    REQUIRE(!lin.is_tree, "B2.4 high-confidence prompt must bypass tree (is_tree == false)");
    REQUIRE(lin.plan.size == k_sp + 1, "B2.4 linear plan size must equal k_sp + 1");

    // (B) High-entropy prompt (p1_0 = 0.42 < 0.55, strong root siblings 9 (0.32) & 10 (0.18) + continuation)
    //     -> MUST swap tail spine nodes into root/depth-1 siblings while keeping EXACT plan.size == k_sp + 1!
    extras = optc::dmtp::DmtpTreeExtras{};
    extras.slot_ids[0][0] = 1;  extras.slot_probs[0][0] = 0.42f;
    extras.slot_ids[0][1] = 9;  extras.slot_probs[0][1] = 0.32f;
    extras.slot_ids[0][2] = 10; extras.slot_probs[0][2] = 0.18f;
    extras.slot_ids[0][3] = 11; extras.slot_probs[0][3] = 0.08f;
    extras.t1_alt_d2[0].parent_tok = 9;
    extras.t1_alt_d2[0].count = 2;
    extras.t1_alt_d2[0].ids[0] = 12; extras.t1_alt_d2[0].probs[0] = 0.70f;
    extras.t1_alt_d2[0].ids[1] = 13; extras.t1_alt_d2[0].probs[1] = 0.25f;

    for (int d = 1; d < 8; ++d) {
        extras.slot_ids[d][0] = drafts[d];           extras.slot_probs[d][0] = 0.45f;
        extras.slot_ids[d][1] = (drafts[d] + 5) % V; extras.slot_probs[d][1] = 0.30f;
        extras.slot_ids[d][2] = (drafts[d] + 6) % V; extras.slot_probs[d][2] = 0.15f;
        extras.slot_ids[d][3] = (drafts[d] + 7) % V; extras.slot_probs[d][3] = 0.10f;
    }
    for (int d = 0; d < 8; ++d) {
        q_dists[d].n = 4;
        for (int c = 0; c < 4; ++c) { q_dists[d].ids[c] = extras.slot_ids[d][c]; q_dists[d].probs[c] = extras.slot_probs[d][c]; }
    }

    auto tree = optc::build_dmtp_tree_plan(0, drafts.data(), q_dists.data(), extras, k_sp, 16, 0.15f, 64, true, V, 8);
    std::printf("  [B2.4] Mode C Same-T plan: orig_T=%d  plan.size=%d  k_spine=%d  is_tree=%d  net_gain=%.4f\n",
                k_sp + 1, tree.plan.size, tree.k_spine, tree.is_tree ? 1 : 0, tree.expected_branch_gain);
    REQUIRE(tree.is_tree, "B2.4 high-entropy prompt must activate Mode C Same-T tree");
    REQUIRE(tree.plan.size == k_sp + 1, "B2.4 strict fixed-T invariant VIOLATED (plan.size != k_sp + 1)");
    REQUIRE(tree.k_spine < k_sp && tree.k_spine >= 2, "B2.4 k_spine must trim tail while keeping >= 2");
    REQUIRE(tree.expected_branch_gain > 0.0f, "B2.4 net expected branch gain must be > 0");
    for (int i = 1; i < tree.plan.size; ++i) {
        REQUIRE(tree.plan.parent_idx[i] >= 0 && tree.plan.parent_idx[i] < i, "B2.4 topological parent order violated");
    }

    // (C) 100,000-trial Monte Carlo TVD = 0 Proof on verify_dmtp_tree_sampled!
    // Target distribution P at root intentionally disagrees with drafter Q (shifts mass onto sibling 9 & token 14)
    const float P_root[V] = {
        0.02f, 0.25f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f,
        0.01f, 0.36f, 0.14f, 0.04f, 0.01f, 0.01f, 0.09f, 0.01f
    }; // sum = 1.00
    std::array<optc::kernels::TargetTopKDist, optc::kTreeVerifyMaxNodes> tdists{};
    for (int u = 0; u < tree.plan.size; ++u) {
        tdists[u].count = V;
        for (int v = 0; v < V; ++v) {
            tdists[u].tok_ids[v] = v;
            tdists[u].probs[v] = (u == 0) ? P_root[v] : (1.0f / static_cast<float>(V));
        }
    }

    // In sampled verification, we redraw drafts[0] from Q_0 on every trial (exactly as DMTP does!)
    struct TestRng {
        std::mt19937_64 g{20261224ULL};
        double next_uniform() noexcept {
            return std::uniform_real_distribution<double>(0.0, 1.0)(g);
        }
    } mc_rng;
    constexpr int kTrials = 100000;
    std::array<int64_t, V> emp_counts{};
    for (int tr = 0; tr < kTrials; ++tr) {
        // Draw primary draft token at root from Q_0
        float u = static_cast<float>(mc_rng.next_uniform()), acc = 0.0f;
        int32_t d0 = extras.slot_ids[0][0];
        for (int c = 0; c < 4; ++c) {
            acc += extras.slot_probs[0][c];
            if (u <= acc) { d0 = extras.slot_ids[0][c]; break; }
        }
        drafts[0] = d0;
        auto cur_tree = optc::build_dmtp_tree_plan(0, drafts.data(), q_dists.data(), extras, k_sp, 16, 0.15f, 64, true, V, 8);
        auto res = optc::verify_dmtp_tree_sampled(cur_tree, tdists.data(), mc_rng);
        REQUIRE(res.n_commit >= 1, "verify_dmtp_tree_sampled must emit >= 1 token");
        const int32_t tok0 = res.emitted_tokens[0];
        REQUIRE(tok0 >= 0 && tok0 < V, "emitted token out of vocab range");
        emp_counts[static_cast<size_t>(tok0)]++;
    }
    double tvd = 0.0;
    for (int v = 0; v < V; ++v) {
        const double p_emp = static_cast<double>(emp_counts[static_cast<size_t>(v)]) / static_cast<double>(kTrials);
        tvd += 0.5 * std::abs(p_emp - static_cast<double>(P_root[v]));
    }
    std::printf("  [B2.4] 100,000-trial Monte Carlo TVD(empirical_root, P_target) = %.5f (limit < 0.00800)\n", tvd);
    REQUIRE(tvd < 0.008, "B2.4 Mode C Same-T TVD != 0!");

    // (D) Regression check for Pro Review High #2: adversarial sampled dE/dC causality proof!
    // Slot 0 has Q=(0: 0.90, 1: 0.10), P=(0: 0.50, 1: 0.50). If choose_dmtp_spec_width_dedc_calibrated
    // leaked realized drafts[0], k_use would vary between d0=0 and d0=1 and break TVD = 0 (TVD ~ 0.05)!
    {
        std::array<optc::dmtp::DmtpDraftDist, 8> adv_q{};
        for (int j = 0; j < 8; ++j) {
            adv_q[j].n = 2;
            adv_q[j].ids[0] = 0; adv_q[j].probs[0] = 0.90f;
            adv_q[j].ids[1] = 1; adv_q[j].probs[1] = 0.10f;
        }
        std::array<int32_t, 8> d_a{0, 0, 0, 0, 0, 0, 0, 0};
        std::array<int32_t, 8> d_b{1, 1, 1, 1, 1, 1, 1, 1};
        const int k_a = optc::choose_dmtp_spec_width_dedc_calibrated(
            d_a.data(), adv_q.data(), 64, /*is_sampled=*/true, 1, 8, 3200.0, 175.0, nullptr, 0, 0.015);
        const int k_b = optc::choose_dmtp_spec_width_dedc_calibrated(
            d_b.data(), adv_q.data(), 64, /*is_sampled=*/true, 1, 8, 3200.0, 175.0, nullptr, 0, 0.015);
        std::printf("  [B2.3/B2.4] Sampled dE/dC strict causality invariant: k(d=0)=%d  k(d=1)=%d (must be equal!)\n", k_a, k_b);
        REQUIRE(k_a == k_b, "HIGH #2 regression: sampled dE/dC width leaked realized drafts[j]!");
    }
    std::printf("[B2.4] PASS!\n");
}

} // namespace

int main() {
    test_b2_1_gdn_tree_wy();
    test_b2_2_k4v4_defect_tree_verify();
    test_b2_3_dedc_calibrated();
    test_b2_4_same_t_iso_route_and_tvd();
    std::printf("ALL TRACK B RANK 2 (B2) TESTS PASSED!\n");
    return 0;
}
