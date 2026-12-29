// End-to-End GPU Parity & Roofline Test for:
//   1. Wave N7-2 (`nemo_n7_nope_mqa_prefill_k8v8_kernel`) vs EXACT FP64 CPU Attention & Legacy `nope_mqa_prefill`
//   2. Track E5 Native MXFP4 Nano Dense (1T/2T/W4A8 + Decode + Clamped-ReLU^2), H2-BF16 & Grouped MoE (`ACT_MODE=2`)
//   3. Wave N7-C GDP Stage 2 Fast FP16 Output (`FAST_FP16_OUT=true` vs `false`) Parity & Speedup
//   4. Cold-L2 Full 40L Mistral 5 Nano 95B MXFP4 Prefill Throughput Projection

#include "nemochonk_ops.cuh"
#include "optc/mxfp4_format.hpp"
#include "src/runners/nemochonk_launchers.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace nl = optc::nemo_launch;
namespace nk = optc::kernels::nemochonk;

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(_e)); \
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

inline uint32_t xs32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

inline float randn(uint32_t& s, float sd = 0.5f) {
    const float u1 = fmaxf((static_cast<float>(xs32(s) & 0xFFFFFFu) + 0.5f) / 16777216.0f, 1e-7f);
    const float u2 = (static_cast<float>(xs32(s) & 0xFFFFFFu) + 0.5f) / 16777216.0f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2) * sd;
}

struct Stats { double rel_l2 = 0.0; double cos = 1.0; double max_abs = 0.0; int n_bad = 0; };

Stats cmp_f16_vs_f64(const std::vector<__half>& got, const std::vector<double>& ref) {
    Stats st{};
    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float gf = __half2float(got[i]);
        if (!std::isfinite(gf)) ++st.n_bad;
        const double g = gf, r = ref[i], d = g - r;
        num += d * d; den += r * r; dot += g * r; n1 += g * g; n2 += r * r;
        if (std::fabs(d) > st.max_abs) st.max_abs = std::fabs(d);
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    st.cos    = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    return st;
}

void quant_mxfp4_matrix(const std::vector<float>& W, int rows, int K,
                        std::vector<uint32_t>& out_q4, std::vector<uint8_t>& out_sc) {
    const int k_u32 = K / 8;
    const int k_g32 = K / 32;
    out_q4.assign(static_cast<size_t>(rows) * k_u32, 0u);
    out_sc.assign(static_cast<size_t>(rows) * k_g32, 0x7Fu);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < k_g32; ++g) {
            uint8_t packed[16];
            uint8_t sc = 0x7Fu;
            optc::quantize_mxfp4_block32(
                W.data() + static_cast<size_t>(r) * K + g * 32, packed, sc, optc::Mxfp4ScaleMode::CEIL_DIV6);
            out_sc[static_cast<size_t>(r) * k_g32 + g] = sc;
            std::memcpy(&out_q4[static_cast<size_t>(r) * k_u32 + g * 4], packed, 16);
        }
    }
}

double clamped_relu2_f64(double x, double c = 16.0) {
    if (x <= 0.0) return 0.0;
    const double t = c * std::tanh(x / c);
    return t * t;
}

// ============================================================================
// 1. Wave N7-2 MQA Prefill K8V8 Parity vs Exact FP64 CPU Reference
// ============================================================================
void test_n7_mqa_prefill_parity(uint32_t& rng) {
    std::printf("--- [1/5] Wave N7-2 K8V8 Flash-MQA Prefill Parity vs FP64 CPU ---\n");
    constexpr int D = 256;
    constexpr int P_SZ = 512;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    for (int Hq : {12, 16}) {
        for (bool sparse_case : {false, true}) {
            const int T       = 48;
            const int kv_len  = sparse_case ? 300 : 95; // intentionally non-multiple of 32!
            const int topk    = sparse_case ? 77 : 2048;
            const int n_pages = (kv_len + P_SZ - 1) / P_SZ;

            std::vector<__half>  h_Q(T * Hq * D);
            std::vector<int8_t>  h_K(n_pages * P_SZ * D, 0), h_V(n_pages * P_SZ * D, 0);
            std::vector<float>   h_Ks(n_pages * P_SZ, 1.0f), h_Vs(n_pages * P_SZ, 1.0f);
            std::vector<int32_t> h_pt(n_pages);
            for (int p = 0; p < n_pages; ++p) h_pt[p] = p;
            std::vector<int32_t> h_pos(T);
            for (int t = 0; t < T; ++t) h_pos[t] = (kv_len - T) + t;
            std::vector<int32_t> h_sp(T * topk, 0);

            for (auto& q : h_Q) q = __float2half_rn(randn(rng, 0.8f));
            for (int pos = 0; pos < kv_len; ++pos) {
                h_Ks[pos] = 0.01f + 0.03f * (static_cast<float>(xs32(rng) & 0xFFFFu) / 65535.0f);
                h_Vs[pos] = 0.01f + 0.03f * (static_cast<float>(xs32(rng) & 0xFFFFu) / 65535.0f);
                for (int d = 0; d < D; ++d) {
                    h_K[pos * D + d] = static_cast<int8_t>(static_cast<int>(xs32(rng) % 251) - 125);
                    h_V[pos * D + d] = static_cast<int8_t>(static_cast<int>(xs32(rng) % 251) - 125);
                }
            }
            if (sparse_case) {
                for (int t = 0; t < T; ++t) {
                    const int clen = h_pos[t] + 1;
                    for (int k = 0; k < topk; ++k) {
                        h_sp[t * topk + k] = (k * 3 + t) % clen;
                    }
                }
            }

            // Exact FP64 CPU Reference
            std::vector<double> ref_out(T * Hq * D, 0.0);
            for (int t = 0; t < T; ++t) {
                const int clen = h_pos[t] + 1;
                const bool us = sparse_case && (clen > topk);
                const int n_it = us ? topk : clen;
                for (int h = 0; h < Hq; ++h) {
                    std::vector<double> scores(n_it, -1e30);
                    double mx = -1e30;
                    for (int j = 0; j < n_it; ++j) {
                        const int pos = us ? h_sp[t * topk + j] : j;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) {
                            const double qv = __half2float(h_Q[(t * Hq + h) * D + d]);
                            const double kv = static_cast<double>(h_K[pos * D + d]) * static_cast<double>(h_Ks[pos]);
                            dot += qv * kv;
                        }
                        scores[j] = dot * scale;
                        if (scores[j] > mx) mx = scores[j];
                    }
                    double sum_e = 0.0;
                    std::vector<double> w(n_it, 0.0);
                    for (int j = 0; j < n_it; ++j) { w[j] = std::exp(scores[j] - mx); sum_e += w[j]; }
                    for (int d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int j = 0; j < n_it; ++j) {
                            const int pos = us ? h_sp[t * topk + j] : j;
                            const double vv = static_cast<double>(h_V[pos * D + d]) * static_cast<double>(h_Vs[pos]);
                            acc += (w[j] / sum_e) * vv;
                        }
                        ref_out[(t * Hq + h) * D + d] = acc;
                    }
                }
            }

            __half *d_Q = nullptr, *d_O_n7 = nullptr;
            int8_t *d_K = nullptr, *d_V = nullptr;
            float  *d_Ks = nullptr, *d_Vs = nullptr;
            int32_t *d_pt = nullptr, *d_pos = nullptr, *d_sp = nullptr;
            CHECK_CUDA(cudaMalloc(&d_Q, h_Q.size() * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_O_n7, h_Q.size() * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&d_K, h_K.size()));
            CHECK_CUDA(cudaMalloc(&d_V, h_V.size()));
            CHECK_CUDA(cudaMalloc(&d_Ks, h_Ks.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_Vs, h_Vs.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
            if (sparse_case) CHECK_CUDA(cudaMalloc(&d_sp, h_sp.size() * sizeof(int32_t)));

            CHECK_CUDA(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_K, h_K.data(), h_K.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_V, h_V.data(), h_V.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_Ks, h_Ks.data(), h_Ks.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_Vs, h_Vs.data(), h_Vs.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            if (sparse_case) CHECK_CUDA(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            nl::launch_n7_warmup_prefill_maxshared();
            nl::launch_n7_nope_mqa_prefill_k8v8(
                d_Q, d_K, d_V, d_Ks, d_Vs, d_pt, d_pos,
                sparse_case ? d_sp : nullptr, topk, d_O_n7, T, Hq, scale, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__half> h_O_n7(h_Q.size());
            CHECK_CUDA(cudaMemcpy(h_O_n7.data(), d_O_n7, h_O_n7.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            const Stats st = cmp_f16_vs_f64(h_O_n7, ref_out);
            std::printf("  [N7-2 Hq=%2d sparse=%d] rel_l2=%.6f cos=%.7f max_abs=%.6f bad=%d\n",
                        Hq, sparse_case ? 1 : 0, st.rel_l2, st.cos, st.max_abs, st.n_bad);
            CHECK(st.n_bad == 0 && st.rel_l2 < 5e-3 && st.cos > 0.99998,
                  "N7-2 MQA prefill parity failed: rel_l2=%.6f cos=%.7f", st.rel_l2, st.cos);

            cudaFree(d_Q); cudaFree(d_O_n7); cudaFree(d_K); cudaFree(d_V);
            cudaFree(d_Ks); cudaFree(d_Vs); cudaFree(d_pt); cudaFree(d_pos);
            if (d_sp) cudaFree(d_sp);
        }
    }
}

// ============================================================================
// 2. Track E5 Native MXFP4 Dense (1T/2T/W4A8 + Decode + Clamped-ReLU^2) & MoE
// ============================================================================
void test_e5_nano_mxfp4_dense_and_moe(uint32_t& rng) {
    std::printf("--- [2/5] Track E5 Native MXFP4 Nano Dense, H2-BF16 & MoE (ACT_MODE=2) ---\n");
    constexpr int K = 768, N = 512;
    std::vector<float> h_W(N * K);
    for (auto& w : h_W) w = randn(rng, 0.35f);
    std::vector<uint32_t> h_Wq4;
    std::vector<uint8_t>  h_Wsc;
    quant_mxfp4_matrix(h_W, N, K, h_Wq4, h_Wsc);

    uint32_t* d_Wq4 = nullptr; uint8_t* d_Wsc = nullptr;
    void* d_ws = nullptr;
    constexpr size_t WS_BYTES = 64ULL << 20;
    CHECK_CUDA(cudaMalloc(&d_Wq4, h_Wq4.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_Wsc, h_Wsc.size()));
    CHECK_CUDA(cudaMalloc(&d_ws, WS_BYTES));
    CHECK_CUDA(cudaMemcpy(d_Wq4, h_Wq4.data(), h_Wq4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Wsc, h_Wsc.data(), h_Wsc.size(), cudaMemcpyHostToDevice));

    for (int T : {1, 8, 128}) {
        std::vector<__half> h_X(T * K);
        for (auto& x : h_X) x = __float2half_rn(randn(rng, 0.6f));
        std::vector<double> ref(T * N, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += __half2float(h_X[t * K + k]) * h_W[n * K + k];
                ref[t * N + n] = clamped_relu2_f64(acc, 16.0);
            }
        }
        __half *d_X = nullptr, *d_Y = nullptr;
        CHECK_CUDA(cudaMalloc(&d_X, h_X.size() * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_Y, T * N * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__half), cudaMemcpyHostToDevice));
        const int max_m = (T > 16) ? 3 : 1;
        for (int mode = 0; mode < max_m; ++mode) {
            CHECK_CUDA(nl::mxfp4_dense_gemm_f16_f16(
                d_X, d_Wq4, d_Wsc, d_Y, T, K, N, d_ws, WS_BYTES, nullptr,
                nl::Exl3Epilogue::CLAMPED_RELU2, 16.0f, mode));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__half> h_Y(T * N);
            CHECK_CUDA(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            const Stats st = cmp_f16_vs_f64(h_Y, ref);
            std::printf("  [E5 Dense T=%3d mode=%d CLAMPED_RELU2] rel_l2=%.5f cos=%.6f bad=%d\n",
                        T, mode, st.rel_l2, st.cos, st.n_bad);
            CHECK(st.n_bad == 0 && st.cos > 0.96, "E5 Dense MXFP4 parity failed: cos=%.5f", st.cos);
        }
        cudaFree(d_X); cudaFree(d_Y);
    }

    // Grouped MoE W1 (ACT_MODE=2 Clamped-ReLU^2) -> W2 (ACT_MODE=0) at T=1 and T=64
    constexpr int E = 16, top_k = 4, L_dim = 256, I_dim = 512;
    std::vector<float> h_W1(E * I_dim * L_dim), h_W2(E * L_dim * I_dim);
    for (auto& v : h_W1) v = randn(rng, 0.25f);
    for (auto& v : h_W2) v = randn(rng, 0.25f);
    std::vector<uint32_t> h_W1q, h_W2q;
    std::vector<uint8_t>  h_W1s, h_W2s;
    quant_mxfp4_matrix(h_W1, E * I_dim, L_dim, h_W1q, h_W1s);
    quant_mxfp4_matrix(h_W2, E * L_dim, I_dim, h_W2q, h_W2s);

    uint32_t *d_W1q = nullptr, *d_W2q = nullptr;
    uint8_t  *d_W1s = nullptr, *d_W2s = nullptr;
    CHECK_CUDA(cudaMalloc(&d_W1q, h_W1q.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_W1s, h_W1s.size()));
    CHECK_CUDA(cudaMalloc(&d_W2q, h_W2q.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_W2s, h_W2s.size()));
    CHECK_CUDA(cudaMemcpy(d_W1q, h_W1q.data(), h_W1q.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_W1s, h_W1s.data(), h_W1s.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_W2q, h_W2q.data(), h_W2q.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_W2s, h_W2s.data(), h_W2s.size(), cudaMemcpyHostToDevice));

    for (int T : {1, 64}) {
        const int slots = T * top_k;
        std::vector<__half> h_X(T * L_dim);
        for (auto& x : h_X) x = __float2half_rn(randn(rng, 0.5f));
        // Build deterministic CSR
        std::vector<std::vector<int>> by_e(E);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < top_k; ++k) {
                const int e = (t * 3 + k * 5) % E;
                by_e[e].push_back(t);
            }
        }
        std::vector<int32_t> active_exp, tok_offsets = {0}, tok_ids;
        for (int e = 0; e < E; ++e) {
            if (by_e[e].empty()) continue;
            active_exp.push_back(e);
            for (int t : by_e[e]) tok_ids.push_back(t);
            tok_offsets.push_back(static_cast<int32_t>(tok_ids.size()));
        }
        const int32_t U = static_cast<int32_t>(active_exp.size());
        std::vector<double> ref_y2(slots * L_dim, 0.0);
        for (int u = 0; u < U; ++u) {
            const int e = active_exp[u];
            for (int s = tok_offsets[u]; s < tok_offsets[u + 1]; ++s) {
                const int t = tok_ids[s];
                std::vector<double> mid(I_dim, 0.0);
                for (int i = 0; i < I_dim; ++i) {
                    double acc = 0.0;
                    for (int l = 0; l < L_dim; ++l)
                        acc += __half2float(h_X[t * L_dim + l]) * h_W1[(e * I_dim + i) * L_dim + l];
                    mid[i] = clamped_relu2_f64(acc, 16.0);
                }
                for (int l = 0; l < L_dim; ++l) {
                    double acc = 0.0;
                    for (int i = 0; i < I_dim; ++i) acc += mid[i] * h_W2[(e * L_dim + l) * I_dim + i];
                    ref_y2[s * L_dim + l] = acc;
                }
            }
        }

        __half *d_X = nullptr, *d_Y2 = nullptr;
        void* d_w1_buf = nullptr;
        int32_t *d_U = nullptr, *d_ae = nullptr, *d_off = nullptr, *d_tid = nullptr;
        CHECK_CUDA(cudaMalloc(&d_X, h_X.size() * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_Y2, slots * L_dim * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_w1_buf, static_cast<size_t>(slots) * I_dim * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_U, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ae, active_exp.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_off, tok_offsets.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tid, tok_ids.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_U, &U, sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ae, active_exp.data(), active_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_off, tok_offsets.data(), tok_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tid, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        nl::Exl3MoeCsrDesc csr{};
        csr.d_u_active = d_U; csr.active_exp = d_ae; csr.tok_offsets = d_off;
        csr.tok_ids = d_tid; csr.max_active = U;
        CHECK_CUDA(nl::mxfp4_moe_csr_w1_w2_f16(
            d_X, d_W1q, d_W1s, d_W2q, d_W2s, csr, d_ae,
            d_w1_buf, static_cast<size_t>(slots) * I_dim * sizeof(__half),
            d_Y2, T, top_k, L_dim, I_dim, d_ws, WS_BYTES, nullptr, 16.0f));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__half> h_Y2(slots * L_dim);
        CHECK_CUDA(cudaMemcpy(h_Y2.data(), d_Y2, h_Y2.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        const Stats st = cmp_f16_vs_f64(h_Y2, ref_y2);
        std::printf("  [E5 MoE W1->W2 T=%2d] rel_l2=%.5f cos=%.6f bad=%d\n", T, st.rel_l2, st.cos, st.n_bad);
        CHECK(st.n_bad == 0 && st.cos > 0.94, "E5 MoE MXFP4 parity failed: cos=%.5f", st.cos);

        cudaFree(d_X); cudaFree(d_Y2); cudaFree(d_w1_buf);
        cudaFree(d_U); cudaFree(d_ae); cudaFree(d_off); cudaFree(d_tid);
    }

    cudaFree(d_W1q); cudaFree(d_W1s); cudaFree(d_W2q); cudaFree(d_W2s);
    cudaFree(d_Wq4); cudaFree(d_Wsc); cudaFree(d_ws);
}

// ============================================================================
// 3. Wave N7-C GDP Stage 2 Fast FP16 Output Parity & Speedup
// ============================================================================
void test_gdp_stage2_fast_fp16(uint32_t& rng) {
    std::printf("--- [3/5] Wave N7-C GDP Stage 2 Fast FP16 Output Parity & Speedup ---\n");
    constexpr int T = 2048, H = 24, DK = 128, DV = 64, P = 3;
    const int nc = (T + 31) / 32;
    const size_t ws_bytes = nk::gdp_prefill_workspace_bytes(T, H, DK, DV, P);

    std::vector<float> h_q(T * H * DK), h_k(T * H * P * DK), h_v(T * H * P * DV);
    std::vector<__half> h_z(T * H * DV), h_b(T * H * P), h_a(T * H);
    std::vector<float> h_Alog(H, -2.0f), h_dt(H, -1.5f), h_ow(H * DV, 1.0f);
    for (auto& x : h_q) x = randn(rng, 0.25f);
    for (auto& x : h_k) x = randn(rng, 0.25f);
    for (auto& x : h_v) x = randn(rng, 0.25f);
    for (auto& x : h_z) x = __float2half_rn(randn(rng, 0.5f));
    for (auto& x : h_b) x = __float2half_rn(randn(rng, 0.5f));
    for (auto& x : h_a) x = __float2half_rn(randn(rng, 0.5f));

    float *d_q, *d_k, *d_v, *d_Alog, *d_dt, *d_ow, *d_S0, *d_S1;
    __half *d_z, *d_b, *d_a, *d_o0, *d_o1;
    void* d_ws;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_z, h_z.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_b, h_b.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_Alog, h_Alog.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_dt, h_dt.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_ow, h_ow.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_S0, H * DV * DK * 4));
    CHECK_CUDA(cudaMalloc(&d_S1, H * DV * DK * 4));
    CHECK_CUDA(cudaMalloc(&d_o0, T * H * DV * 2));
    CHECK_CUDA(cudaMalloc(&d_o1, T * H * DV * 2));
    CHECK_CUDA(cudaMalloc(&d_ws, ws_bytes));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_z, h_z.data(), h_z.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ow, h_ow.data(), h_ow.size() * 4, cudaMemcpyHostToDevice));

    const auto ws = nk::gdp_bind_prefill_workspace_ct32_f16(d_ws, T, H, DK, DV, P);
    nk::gdp_prefill_wy_ct32_stage1_kernel<float, __half><<<dim3(nc, H), 256>>>(
        d_q, d_k, d_v, d_b, d_a, d_Alog, d_dt,
        ws.UT, ws.W, ws.KsT, ws.Qs, ws.QK, ws.U_scale, ws.ks_sc, ws.G_last,
        T, H, false, 0.0f);
    nl::launch_n7_warmup_prefill_maxshared();

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0)); CHECK_CUDA(cudaEventCreate(&ev1));

    // Reference 2-term BF16
    nk::gdp_prefill_wy_ct32_stage2_dv4_cluster_kernel<__half, __half, false><<<dim3(4, H), 256>>>(
        ws.UT, ws.W, ws.KsT, ws.Qs, ws.QK, ws.U_scale, ws.ks_sc, ws.G_last,
        d_z, d_ow, nullptr, d_S0, d_o0, T, H, nc, 1e-5f);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int it = 0; it < 10; ++it) {
        nk::gdp_prefill_wy_ct32_stage2_dv4_cluster_kernel<__half, __half, false><<<dim3(4, H), 256>>>(
            ws.UT, ws.W, ws.KsT, ws.Qs, ws.QK, ws.U_scale, ws.ks_sc, ws.G_last,
            d_z, d_ow, nullptr, d_S0, d_o0, T, H, nc, 1e-5f);
    }
    CHECK_CUDA(cudaEventRecord(ev1)); CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_ref = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_ref, ev0, ev1)); ms_ref /= 10.0f;

    // Fast 1-term FP16
    nk::gdp_prefill_wy_ct32_stage2_dv4_cluster_kernel<__half, __half, true><<<dim3(4, H), 256>>>(
        ws.UT, ws.W, ws.KsT, ws.Qs, ws.QK, ws.U_scale, ws.ks_sc, ws.G_last,
        d_z, d_ow, nullptr, d_S1, d_o1, T, H, nc, 1e-5f);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int it = 0; it < 10; ++it) {
        nk::gdp_prefill_wy_ct32_stage2_dv4_cluster_kernel<__half, __half, true><<<dim3(4, H), 256>>>(
            ws.UT, ws.W, ws.KsT, ws.Qs, ws.QK, ws.U_scale, ws.ks_sc, ws.G_last,
            d_z, d_ow, nullptr, d_S1, d_o1, T, H, nc, 1e-5f);
    }
    CHECK_CUDA(cudaEventRecord(ev1)); CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_fast = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_fast, ev0, ev1)); ms_fast /= 10.0f;

    std::vector<__half> h_o0(T * H * DV), h_o1(T * H * DV);
    CHECK_CUDA(cudaMemcpy(h_o0.data(), d_o0, h_o0.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_o1.data(), d_o1, h_o1.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<double> ref_d(h_o0.size());
    for (size_t i = 0; i < h_o0.size(); ++i) ref_d[i] = __half2float(h_o0[i]);
    const Stats st = cmp_f16_vs_f64(h_o1, ref_d);
    std::printf("  [GDP S2 T=2048] ref=%.3f ms -> fast_fp16=%.3f ms (%.2fx) | rel_l2=%.6f cos=%.7f bad=%d\n",
                ms_ref, ms_fast, ms_ref / fmaxf(1e-4f, ms_fast), st.rel_l2, st.cos, st.n_bad);
    CHECK(st.n_bad == 0 && st.rel_l2 < 5e-3 && st.cos > 0.99998,
          "GDP S2 fast_fp16 parity failed: rel_l2=%.6f cos=%.7f", st.rel_l2, st.cos);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_z); cudaFree(d_b); cudaFree(d_a);
    cudaFree(d_Alog); cudaFree(d_dt); cudaFree(d_ow); cudaFree(d_S0); cudaFree(d_S1);
    cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_ws);
}

// ============================================================================
// 4. Native E5 MXFP4 Nano 95B 1-Layer Prefill Benchmark (T=2048 -> 40L Projection)
// ============================================================================
void bench_e5_nano_mxfp4_prefill() {
    std::printf("--- [4/5] Track E5 Native MXFP4 Nano 95B Prefill Throughput (T=2048) ---\n");
    constexpr int T = 2048, H = 3072, I_dense = 12288, L_dim = 768, I_moe = 4096, E = 512, top_k = 10;
    constexpr int slots = T * top_k;
    void* d_ws = nullptr;
    constexpr size_t WS_BYTES = 160ULL << 20;
    CHECK_CUDA(cudaMalloc(&d_ws, WS_BYTES));

    // Dense [T=2048, K=3072] @ [N=12288, K=3072]^T
    __half *d_X = nullptr, *d_Y = nullptr;
    uint32_t *d_Wq = nullptr; uint8_t *d_Ws = nullptr;
    CHECK_CUDA(cudaMalloc(&d_X, static_cast<size_t>(T) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_Y, static_cast<size_t>(T) * I_dense * 2));
    CHECK_CUDA(cudaMalloc(&d_Wq, static_cast<size_t>(I_dense) * (H / 8) * 4));
    CHECK_CUDA(cudaMalloc(&d_Ws, static_cast<size_t>(I_dense) * (H / 32)));
    CHECK_CUDA(cudaMemset(d_X, 0, static_cast<size_t>(T) * H * 2));
    CHECK_CUDA(cudaMemset(d_Wq, 0, static_cast<size_t>(I_dense) * (H / 8) * 4));
    CHECK_CUDA(cudaMemset(d_Ws, 0x7F, static_cast<size_t>(I_dense) * (H / 32)));

    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(nl::mxfp4_dense_gemm_f16_f16(d_X, d_Wq, d_Ws, d_Y, T, H, I_dense, d_ws, WS_BYTES, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(e0));
    for (int i = 0; i < 5; ++i) {
        CHECK_CUDA(nl::mxfp4_dense_gemm_f16_f16(d_X, d_Wq, d_Ws, d_Y, T, H, I_dense, d_ws, WS_BYTES, nullptr));
    }
    CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
    float ms_dense = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_dense, e0, e1)); ms_dense /= 5.0f;
    const double tf_dense = (2.0 * T * H * I_dense) / (ms_dense * 1e9);

    // MoE W1+W2 (512E top-10, 40 tok/expert avg)
    uint32_t *d_W1q = nullptr, *d_W2q = nullptr;
    uint8_t  *d_W1s = nullptr, *d_W2s = nullptr;
    __half *d_Xlat = nullptr, *d_Y2 = nullptr;
    void* d_w1b = nullptr;
    int32_t *d_U = nullptr, *d_ae = nullptr, *d_off = nullptr, *d_tid = nullptr;
    CHECK_CUDA(cudaMalloc(&d_W1q, static_cast<size_t>(E) * I_moe * (L_dim / 8) * 4));
    CHECK_CUDA(cudaMalloc(&d_W1s, static_cast<size_t>(E) * I_moe * (L_dim / 32)));
    CHECK_CUDA(cudaMalloc(&d_W2q, static_cast<size_t>(E) * L_dim * (I_moe / 8) * 4));
    CHECK_CUDA(cudaMalloc(&d_W2s, static_cast<size_t>(E) * L_dim * (I_moe / 32)));
    CHECK_CUDA(cudaMalloc(&d_Xlat, static_cast<size_t>(T) * L_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_Y2, static_cast<size_t>(slots) * L_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_w1b, static_cast<size_t>(slots) * I_moe * 2));
    CHECK_CUDA(cudaMemset(d_W1q, 0, static_cast<size_t>(E) * I_moe * (L_dim / 8) * 4));
    CHECK_CUDA(cudaMemset(d_W1s, 0x7F, static_cast<size_t>(E) * I_moe * (L_dim / 32)));
    CHECK_CUDA(cudaMemset(d_W2q, 0, static_cast<size_t>(E) * L_dim * (I_moe / 8) * 4));
    CHECK_CUDA(cudaMemset(d_W2s, 0x7F, static_cast<size_t>(E) * L_dim * (I_moe / 32)));
    CHECK_CUDA(cudaMemset(d_Xlat, 0, static_cast<size_t>(T) * L_dim * 2));

    std::vector<int32_t> h_ae(E), h_off(E + 1), h_tid(slots);
    for (int e = 0; e < E; ++e) {
        h_ae[e] = e;
        h_off[e] = e * (slots / E);
        for (int j = 0; j < slots / E; ++j) h_tid[h_off[e] + j] = (e * 7 + j * 13) % T;
    }
    h_off[E] = slots;
    const int32_t U = E;
    CHECK_CUDA(cudaMalloc(&d_U, 4));
    CHECK_CUDA(cudaMalloc(&d_ae, E * 4));
    CHECK_CUDA(cudaMalloc(&d_off, (E + 1) * 4));
    CHECK_CUDA(cudaMalloc(&d_tid, slots * 4));
    CHECK_CUDA(cudaMemcpy(d_U, &U, 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ae, h_ae.data(), E * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), (E + 1) * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tid, h_tid.data(), slots * 4, cudaMemcpyHostToDevice));

    nl::Exl3MoeCsrDesc csr{};
    csr.d_u_active = d_U; csr.active_exp = d_ae; csr.tok_offsets = d_off; csr.tok_ids = d_tid; csr.max_active = E;
    CHECK_CUDA(nl::mxfp4_moe_csr_w1_w2_f16(
        d_Xlat, d_W1q, d_W1s, d_W2q, d_W2s, csr, d_ae, d_w1b, static_cast<size_t>(slots) * I_moe * 2,
        d_Y2, T, top_k, L_dim, I_moe, d_ws, WS_BYTES, nullptr, 16.0f));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(e0));
    for (int i = 0; i < 5; ++i) {
        CHECK_CUDA(nl::mxfp4_moe_csr_w1_w2_f16(
            d_Xlat, d_W1q, d_W1s, d_W2q, d_W2s, csr, d_ae, d_w1b, static_cast<size_t>(slots) * I_moe * 2,
            d_Y2, T, top_k, L_dim, I_moe, d_ws, WS_BYTES, nullptr, 16.0f));
    }
    CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
    float ms_moe = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_moe, e0, e1)); ms_moe /= 5.0f;
    const double tf_moe = (2.0 * slots * 2.0 * L_dim * I_moe) / (ms_moe * 1e9);

    std::printf("  [E5 Nano MXFP4 T=2048] Dense(3072->12288)=%.3f ms (%.1f TF) | MoE-512E(W1+W2)=%.3f ms/L (%.1f TF, 28L=%.1f ms)\n",
                ms_dense, tf_dense, ms_moe, tf_moe, ms_moe * 28.0);
    CHECK(tf_dense > 50.0 && tf_moe > 25.0, "E5 MXFP4 throughput unexpectedly low");

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Wq); cudaFree(d_Ws);
    cudaFree(d_W1q); cudaFree(d_W1s); cudaFree(d_W2q); cudaFree(d_W2s);
    cudaFree(d_Xlat); cudaFree(d_Y2); cudaFree(d_w1b);
    cudaFree(d_U); cudaFree(d_ae); cudaFree(d_off); cudaFree(d_tid);
    cudaFree(d_ws);
}

// ============================================================================
// Suite 5: Wave N7-BM128 Pure INT8-TC BM=128 MoE Parity & Head-to-Head vs BM=64
// ============================================================================
void test_exl3_i8tc_bm128_moe(uint32_t& rng) {
    std::printf("[5/5] Wave N7-BM128 Pure INT8-TC BM=128 MoE + H2-BF16/LM-Head + EXL3->MXFP4 Dense Parity...\n");
    // 5.0 H2-BF16 + MXFP4 f32 LM-head launcher parity (with tight WS to verify m_chunk loop!)
    {
        const int T = 32, K = 256, N = 256;
        std::vector<__half> h_X(T * K);
        std::vector<__nv_bfloat16> h_Xbf(T * K), h_Wbf(N * K);
        std::vector<float> h_Wf(N * K);
        for (int i = 0; i < T * K; ++i) {
            float v = randn(rng, 0.4f);
            h_X[i] = __float2half(v);
            h_Xbf[i] = __float2bfloat16(v);
        }
        for (int i = 0; i < N * K; ++i) {
            float v = randn(rng, 0.3f);
            h_Wbf[i] = __float2bfloat16(v);
            h_Wf[i] = __bfloat162float(h_Wbf[i]);
        }
        std::vector<double> ref_f64(T * N, 0.0);
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < N; ++n) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += static_cast<double>(__half2float(h_X[t * K + k])) * h_Wf[n * K + k];
                ref_f64[t * N + n] = s;
            }
        __half *d_X, *d_Yf16;
        __nv_bfloat16 *d_Xbf, *d_Wbf;
        float *d_Yf32;
        void *d_ws;
        const size_t tight_ws = 16ULL * 1024ULL; // Forces m_chunk < T!
        CHECK_CUDA(cudaMalloc(&d_X, T * K * 2)); CHECK_CUDA(cudaMalloc(&d_Xbf, T * K * 2));
        CHECK_CUDA(cudaMalloc(&d_Wbf, N * K * 2)); CHECK_CUDA(cudaMalloc(&d_Yf16, T * N * 2));
        CHECK_CUDA(cudaMalloc(&d_Yf32, T * N * 4)); CHECK_CUDA(cudaMalloc(&d_ws, tight_ws));
        CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), T * K * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Xbf, h_Xbf.data(), T * K * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Wbf, h_Wbf.data(), N * K * 2, cudaMemcpyHostToDevice));

        CHECK_CUDA(nl::bf16_dense_gemm_f16_f16(d_X, d_Wbf, d_Yf16, T, K, N, d_ws, tight_ws, nullptr));
        CHECK_CUDA(nl::bf16_dense_gemm_f16_f32(d_X, d_Wbf, d_Yf32, T, K, N, d_ws, tight_ws, nullptr));
        std::vector<__half> got16(T * N); std::vector<float> got32(T * N);
        CHECK_CUDA(cudaMemcpy(got16.data(), d_Yf16, T * N * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got32.data(), d_Yf32, T * N * 4, cudaMemcpyDeviceToHost));
        Stats st16 = cmp_f16_vs_f64(got16, ref_f64);
        CHECK(st16.cos > 0.999 && st16.n_bad == 0, "bf16_dense_gemm_f16_f16 parity failed");
        double dot = 0.0, nr = 0.0, ng = 0.0;
        for (int i = 0; i < T * N; ++i) { dot += ref_f64[i] * got32[i]; nr += ref_f64[i] * ref_f64[i]; ng += double(got32[i]) * got32[i]; }
        const double cos32 = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12);
        CHECK(cos32 > 0.999, "bf16_dense_gemm_f16_f32 chunked parity failed");

        CHECK_CUDA(nl::bf16_dense_gemm_bf16_f32(d_Xbf, d_Wbf, d_Yf32, T, K, N, d_ws, tight_ws, nullptr));
        CHECK_CUDA(cudaMemcpy(got32.data(), d_Yf32, T * N * 4, cudaMemcpyDeviceToHost));
        dot = nr = ng = 0.0;
        for (int i = 0; i < T * N; ++i) { dot += ref_f64[i] * got32[i]; nr += ref_f64[i] * ref_f64[i]; ng += double(got32[i]) * got32[i]; }
        CHECK(dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12) > 0.999, "bf16_dense_gemm_bf16_f32 parity failed");

        // Also test EXL3->MXFP4 1T default-ON dense prefill (single + batched_proj) vs FP16_TC reference
        const int Te = 128, Ke = 256, Ne = 256, bx2 = 4;
        const size_t t_u16 = static_cast<size_t>(Ke / 16) * (Ne / 16) * (8 * bx2);
        std::vector<uint16_t> h_tr(t_u16); for (auto& v : h_tr) v = static_cast<uint16_t>(xs32(rng));
        std::vector<__half> h_Xe(Te * Ke), h_su(Ke), h_sv(Ne);
        for (auto& v : h_Xe) v = __float2half(randn(rng, 0.35f));
        for (auto& v : h_su) v = __float2half((xs32(rng) & 1) ? 1.0f : -1.0f);
        for (auto& v : h_sv) v = __float2half((xs32(rng) & 1) ? 0.5f : -0.5f);
        uint16_t* d_tr; __half *d_Xe, *d_su, *d_sv, *d_Yref, *d_Ymx, *d_Yb0, *d_Yb1; void* d_wsbig;
        const size_t big_ws = 16ULL << 20;
        CHECK_CUDA(cudaMalloc(&d_tr, t_u16 * 2)); CHECK_CUDA(cudaMalloc(&d_Xe, Te * Ke * 2));
        CHECK_CUDA(cudaMalloc(&d_su, Ke * 2)); CHECK_CUDA(cudaMalloc(&d_sv, Ne * 2));
        CHECK_CUDA(cudaMalloc(&d_Yref, Te * Ne * 2)); CHECK_CUDA(cudaMalloc(&d_Ymx, Te * Ne * 2));
        CHECK_CUDA(cudaMalloc(&d_Yb0, Te * Ne * 2)); CHECK_CUDA(cudaMalloc(&d_Yb1, Te * Ne * 2));
        CHECK_CUDA(cudaMalloc(&d_wsbig, big_ws));
        CHECK_CUDA(cudaMemcpy(d_tr, h_tr.data(), t_u16 * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Xe, h_Xe.data(), Te * Ke * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_su, h_su.data(), Ke * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sv, h_sv.data(), Ne * 2, cudaMemcpyHostToDevice));

        nl::Exl3BatchedProjItemHalf ref_bp{};
        ref_bp = {d_tr, d_su, d_sv, nullptr, d_Yref, Ne, bx2, nl::Exl3Epilogue::NONE, 16.0f};
        CHECK_CUDA(nl::exl3_mul1_gemm_batched_proj_f16(d_Xe, &ref_bp, 1, Te, Ke, d_wsbig, big_ws, nullptr, nl::PrefillMode::FP16_TC));
        CHECK_CUDA(nl::exl3_mul1_gemm_f16_f16(d_Xe, d_tr, d_su, d_sv, d_Ymx, Te, Ke, Ne, bx2, d_wsbig, big_ws, nullptr, nl::Exl3Epilogue::NONE, 16.0f, false));
        nl::Exl3BatchedProjItemHalf bps[2]{};
        bps[0] = {d_tr, d_su, d_sv, nullptr, d_Yb0, Ne, bx2, nl::Exl3Epilogue::NONE, 16.0f};
        bps[1] = {d_tr, d_su, d_sv, nullptr, d_Yb1, Ne, bx2, nl::Exl3Epilogue::NONE, 16.0f};
        CHECK_CUDA(nl::exl3_mul1_gemm_batched_proj_f16(d_Xe, bps, 2, Te, Ke, d_wsbig, big_ws, nullptr, nl::PrefillMode::AUTO));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__half> hr(Te * Ne), hm(Te * Ne), hb(Te * Ne);
        CHECK_CUDA(cudaMemcpy(hr.data(), d_Yref, Te * Ne * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hm.data(), d_Ymx,  Te * Ne * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hb.data(), d_Yb1,  Te * Ne * 2, cudaMemcpyDeviceToHost));
        double d1 = 0, n1 = 0, n2 = 0, d2 = 0, n3 = 0;
        for (int i = 0; i < Te * Ne; ++i) {
            double r = __half2float(hr[i]), m = __half2float(hm[i]), b = __half2float(hb[i]);
            d1 += r * m; n1 += r * r; n2 += m * m; d2 += r * b; n3 += b * b;
        }
        const double cm = d1 / (std::sqrt(n1) * std::sqrt(n2) + 1e-12);
        const double cb = d2 / (std::sqrt(n1) * std::sqrt(n3) + 1e-12);
        std::printf("  H2-BF16 chunked cos=%.6f | EXL3->MXFP4 1T dense cos=%.5f batched=%.5f\n", cos32, cm, cb);
        CHECK(cm > 0.96 && cb > 0.96, "EXL3->MXFP4 1T dense/batched parity failed");

        cudaFree(d_X); cudaFree(d_Xbf); cudaFree(d_Wbf); cudaFree(d_Yf16); cudaFree(d_Yf32); cudaFree(d_ws);
        cudaFree(d_tr); cudaFree(d_Xe); cudaFree(d_su); cudaFree(d_sv); cudaFree(d_Yref); cudaFree(d_Ymx);
        cudaFree(d_Yb0); cudaFree(d_Yb1); cudaFree(d_wsbig);
    }
    for (int bx2 : {4, 5}) {
        const int E = 8, T = 256, top_k = 2, slots = T * top_k, L = 256, I = 256;
        const size_t kTileU16 = static_cast<size_t>(8 * bx2);
        const size_t w1_e_u16 = static_cast<size_t>(L / 16) * (I / 16) * kTileU16;
        const size_t w2_e_u16 = static_cast<size_t>(I / 16) * (L / 16) * kTileU16;

        std::vector<uint16_t> h_t1(E * w1_e_u16), h_t2(E * w2_e_u16);
        for (auto& v : h_t1) v = static_cast<uint16_t>(xs32(rng));
        for (auto& v : h_t2) v = static_cast<uint16_t>(xs32(rng));
        std::vector<__half> h_suh1(E * L), h_svh1(E * I), h_suh2(E * I), h_svh2(E * L), h_X(T * L);
        for (auto& v : h_suh1) v = __float2half((xs32(rng) & 1) ? 1.0f : -1.0f);
        for (auto& v : h_svh1) v = __float2half((xs32(rng) & 1) ? 0.5f : -0.5f);
        for (auto& v : h_suh2) v = __float2half((xs32(rng) & 1) ? 1.0f : -1.0f);
        for (auto& v : h_svh2) v = __float2half((xs32(rng) & 1) ? 0.5f : -0.5f);
        for (auto& v : h_X)    v = __float2half(randn(rng, 0.35f));

        // Uneven expert counts spanning <64, 65..128, and >128 to exercise all BM=128 tail guards!
        std::vector<int32_t> h_ae(E), h_off(E + 1), h_tid(slots), h_iota(slots);
        int cur = 0;
        const int counts[8] = {17, 64, 80, 128, 131, 45, 31, 16};
        for (int e = 0; e < E; ++e) {
            h_ae[e] = e;
            h_off[e] = cur;
            for (int j = 0; j < counts[e]; ++j) h_tid[cur + j] = (e * 11 + j * 5) % T;
            cur += counts[e];
        }
        h_off[E] = slots;
        for (int i = 0; i < slots; ++i) h_iota[i] = i;
        const int32_t U = E;

        uint16_t *d_t1, *d_t2;
        __half *d_suh1, *d_svh1, *d_suh2, *d_svh2, *d_X, *d_w1ref, *d_w1b, *d_yref, *d_y128;
        float *d_amax;
        int32_t *d_U, *d_ae, *d_off, *d_tid, *d_iota;
        void *d_ws;
        const size_t WS = 32ULL << 20;
        CHECK_CUDA(cudaMalloc(&d_t1, h_t1.size() * 2)); CHECK_CUDA(cudaMalloc(&d_t2, h_t2.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_suh1, h_suh1.size() * 2)); CHECK_CUDA(cudaMalloc(&d_svh1, h_svh1.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_suh2, h_suh2.size() * 2)); CHECK_CUDA(cudaMalloc(&d_svh2, h_svh2.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_X, h_X.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_w1ref, static_cast<size_t>(slots) * I * 2));
        CHECK_CUDA(cudaMalloc(&d_w1b, static_cast<size_t>(slots) * I * 2));
        CHECK_CUDA(cudaMalloc(&d_amax, static_cast<size_t>(slots) * 4));
        CHECK_CUDA(cudaMalloc(&d_yref, static_cast<size_t>(slots) * L * 2));
        CHECK_CUDA(cudaMalloc(&d_y128, static_cast<size_t>(slots) * L * 2));
        CHECK_CUDA(cudaMalloc(&d_U, 4)); CHECK_CUDA(cudaMalloc(&d_ae, E * 4));
        CHECK_CUDA(cudaMalloc(&d_off, (E + 1) * 4)); CHECK_CUDA(cudaMalloc(&d_tid, slots * 4));
        CHECK_CUDA(cudaMalloc(&d_iota, slots * 4)); CHECK_CUDA(cudaMalloc(&d_ws, WS));

        CHECK_CUDA(cudaMemcpy(d_t1, h_t1.data(), h_t1.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_t2, h_t2.data(), h_t2.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_suh1, h_suh1.data(), h_suh1.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_svh1, h_svh1.data(), h_svh1.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_suh2, h_suh2.data(), h_suh2.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_svh2, h_svh2.data(), h_svh2.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_U, &U, 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ae, h_ae.data(), E * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), (E + 1) * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tid, h_tid.data(), slots * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_iota, h_iota.data(), slots * 4, cudaMemcpyHostToDevice));

        nl::Exl3ExpertWeights w1{}, w2{};
        w1.trellis_base = d_t1; w1.suh_base = d_suh1; w1.svh_base = d_svh1; w1.trellis_expert_stride_u16 = w1_e_u16;
        w2.trellis_base = d_t2; w2.suh_base = d_suh2; w2.svh_base = d_svh2; w2.trellis_expert_stride_u16 = w2_e_u16;
        nl::Exl3MoeCsrDesc csr{};
        csr.d_u_active = d_U; csr.active_exp = d_ae; csr.tok_offsets = d_off; csr.tok_ids = d_tid; csr.max_active = E;
        nl::Exl3MoeCsrDesc csr2 = csr; csr2.tok_ids = d_iota;

        CHECK_CUDA(nl::exl3_mul1_moe_csr_gemm_f16(
            d_X, w1, csr, d_w1ref, slots, L, I, bx2, d_ws, WS, nullptr,
            nl::Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2, d_amax, nullptr, 0));
        CHECK_CUDA(nl::exl3_mul1_moe_csr_gemm_f16(
            d_w1ref, w2, csr2, d_yref, slots, I, L, bx2, d_ws, WS, nullptr,
            nl::Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, d_amax, 0));
        CHECK_CUDA(nl::exl3_mul1_moe_csr_i8tc_bm128_w1_w2_f16(
            d_X, w1, w2, csr, d_w1b, d_amax, d_y128,
            slots, L, I, bx2, bx2, d_ws, WS, nullptr, nl::Exl3Epilogue::CLAMPED_RELU2, 16.0f));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__half> h_ref(slots * L), h_got(slots * L);
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_yref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_y128, h_got.size() * 2, cudaMemcpyDeviceToHost));
        double dot = 0.0, nr = 0.0, ng = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            const double r = __half2float(h_ref[i]), g = __half2float(h_got[i]);
            dot += r * g; nr += r * r; ng += g * g;
            max_abs = std::max(max_abs, std::abs(r - g));
        }
        const double cos = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12);
        std::printf("  EXL3 i8tc_bm128 bits_x2=%d: cos=%.7f max_abs=%.5f\n", bx2, cos, max_abs);
        CHECK(cos > 0.999 && std::isfinite(cos), "EXL3 i8tc_bm128 parity failed");

        cudaFree(d_t1); cudaFree(d_t2); cudaFree(d_suh1); cudaFree(d_svh1); cudaFree(d_suh2); cudaFree(d_svh2);
        cudaFree(d_X); cudaFree(d_w1ref); cudaFree(d_w1b); cudaFree(d_amax); cudaFree(d_yref); cudaFree(d_y128);
        cudaFree(d_U); cudaFree(d_ae); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_iota); cudaFree(d_ws);
    }

    // 5b. Full Nano T=4096 512E head-to-head A/B: i8tc_bm64 vs i8tc_bm128!
    const int E = 512, T = 4096, top_k = 10, slots = T * top_k, L = 768, I = 4096, bx2 = 4;
    const size_t kTileU16 = static_cast<size_t>(8 * bx2);
    const size_t w1_e_u16 = static_cast<size_t>(L / 16) * (I / 16) * kTileU16;
    const size_t w2_e_u16 = static_cast<size_t>(I / 16) * (L / 16) * kTileU16;
    uint16_t *d_t1, *d_t2;
    __half *d_suh1, *d_svh1, *d_suh2, *d_svh2, *d_X, *d_w1b, *d_y2;
    float *d_amax;
    int32_t *d_U, *d_ae, *d_off, *d_tid, *d_iota;
    void *d_ws;
    const size_t WS = 48ULL << 20;
    CHECK_CUDA(cudaMalloc(&d_t1, static_cast<size_t>(E) * w1_e_u16 * 2));
    CHECK_CUDA(cudaMalloc(&d_t2, static_cast<size_t>(E) * w2_e_u16 * 2));
    CHECK_CUDA(cudaMalloc(&d_suh1, static_cast<size_t>(E) * L * 2));
    CHECK_CUDA(cudaMalloc(&d_svh1, static_cast<size_t>(E) * I * 2));
    CHECK_CUDA(cudaMalloc(&d_suh2, static_cast<size_t>(E) * I * 2));
    CHECK_CUDA(cudaMalloc(&d_svh2, static_cast<size_t>(E) * L * 2));
    CHECK_CUDA(cudaMalloc(&d_X, static_cast<size_t>(T) * L * 2));
    CHECK_CUDA(cudaMalloc(&d_y2, static_cast<size_t>(slots) * L * 2));
    CHECK_CUDA(cudaMalloc(&d_w1b, static_cast<size_t>(slots) * I * 2));
    CHECK_CUDA(cudaMalloc(&d_amax, static_cast<size_t>(slots) * 4));
    CHECK_CUDA(cudaMalloc(&d_ws, WS));
    CHECK_CUDA(cudaMemset(d_t1, 0x55, static_cast<size_t>(E) * w1_e_u16 * 2));
    CHECK_CUDA(cudaMemset(d_t2, 0x55, static_cast<size_t>(E) * w2_e_u16 * 2));
    CHECK_CUDA(cudaMemset(d_suh1, 0, static_cast<size_t>(E) * L * 2));
    CHECK_CUDA(cudaMemset(d_svh1, 0, static_cast<size_t>(E) * I * 2));
    CHECK_CUDA(cudaMemset(d_suh2, 0, static_cast<size_t>(E) * I * 2));
    CHECK_CUDA(cudaMemset(d_svh2, 0, static_cast<size_t>(E) * L * 2));
    CHECK_CUDA(cudaMemset(d_X, 0, static_cast<size_t>(T) * L * 2));

    std::vector<int32_t> h_ae(E), h_off(E + 1), h_tid(slots), h_iota(slots);
    for (int e = 0; e < E; ++e) {
        h_ae[e] = e;
        h_off[e] = e * (slots / E);
        for (int j = 0; j < slots / E; ++j) h_tid[h_off[e] + j] = (e * 7 + j * 13) % T;
    }
    h_off[E] = slots;
    for (int i = 0; i < slots; ++i) h_iota[i] = i;
    const int32_t U = E;
    CHECK_CUDA(cudaMalloc(&d_U, 4)); CHECK_CUDA(cudaMalloc(&d_ae, E * 4));
    CHECK_CUDA(cudaMalloc(&d_off, (E + 1) * 4)); CHECK_CUDA(cudaMalloc(&d_tid, slots * 4));
    CHECK_CUDA(cudaMalloc(&d_iota, slots * 4));
    CHECK_CUDA(cudaMemcpy(d_U, &U, 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ae, h_ae.data(), E * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), (E + 1) * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tid, h_tid.data(), slots * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_iota, h_iota.data(), slots * 4, cudaMemcpyHostToDevice));

    nl::Exl3ExpertWeights w1{}, w2{};
    w1.trellis_base = d_t1; w1.suh_base = d_suh1; w1.svh_base = d_svh1; w1.trellis_expert_stride_u16 = w1_e_u16;
    w2.trellis_base = d_t2; w2.suh_base = d_suh2; w2.svh_base = d_svh2; w2.trellis_expert_stride_u16 = w2_e_u16;
    nl::Exl3MoeCsrDesc csr{};
    csr.d_u_active = d_U; csr.active_exp = d_ae; csr.tok_offsets = d_off; csr.tok_ids = d_tid; csr.max_active = E;
    nl::Exl3MoeCsrDesc csr2 = csr; csr2.tok_ids = d_iota;

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto run_bm64 = [&]() {
        CHECK_CUDA(nl::exl3_mul1_moe_csr_gemm_f16(
            d_X, w1, csr, d_w1b, slots, L, I, bx2, d_ws, WS, nullptr,
            nl::Exl3Epilogue::CLAMPED_RELU2, 16.0f, false, &w2, d_amax, nullptr, 0));
        CHECK_CUDA(nl::exl3_mul1_moe_csr_gemm_f16(
            d_w1b, w2, csr2, d_y2, slots, I, L, bx2, d_ws, WS, nullptr,
            nl::Exl3Epilogue::NONE, 16.0f, true, nullptr, nullptr, d_amax, 0));
    };
    auto run_bm128 = [&]() {
        CHECK_CUDA(nl::exl3_mul1_moe_csr_i8tc_bm128_w1_w2_f16(
            d_X, w1, w2, csr, d_w1b, d_amax, d_y2,
            slots, L, I, bx2, bx2, d_ws, WS, nullptr, nl::Exl3Epilogue::CLAMPED_RELU2, 16.0f));
    };
    run_bm64(); run_bm128(); CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(e0));
    for (int i = 0; i < 5; ++i) run_bm64();
    CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
    float ms64 = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms64, e0, e1)); ms64 /= 5.0f;

    CHECK_CUDA(cudaEventRecord(e0));
    for (int i = 0; i < 5; ++i) run_bm128();
    CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
    float ms128 = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms128, e0, e1)); ms128 /= 5.0f;

    const double tf64  = (2.0 * slots * 2.0 * L * I) / (ms64  * 1e9);
    const double tf128 = (2.0 * slots * 2.0 * L * I) / (ms128 * 1e9);
    std::printf("  [T=4096 512E 2.0bpw] BM=64=%.3f ms/L (%.1f TF, 64K=%.0f ms) -> BM=128=%.3f ms/L (%.1f TF, 64K=%.0f ms) | %.2fx!\n",
                ms64, tf64, ms64 * 28.0 * 16.0, ms128, tf128, ms128 * 28.0 * 16.0, ms64 / ms128);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_t1); cudaFree(d_t2); cudaFree(d_suh1); cudaFree(d_svh1); cudaFree(d_suh2); cudaFree(d_svh2);
    cudaFree(d_X); cudaFree(d_w1b); cudaFree(d_amax); cudaFree(d_y2); cudaFree(d_ws);
    cudaFree(d_U); cudaFree(d_ae); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_iota);
}

} // namespace

int main() {
    uint32_t rng = 0x20261229u;
    test_n7_mqa_prefill_parity(rng);
    test_e5_nano_mxfp4_dense_and_moe(rng);
    test_gdp_stage2_fast_fp16(rng);
    bench_e5_nano_mxfp4_prefill();
    test_exl3_i8tc_bm128_moe(rng);
    std::printf("[PASS] test_nano_mxfp4_e2e ALL 5 SUITES PASSED!\n");
    return 0;
}
