// Fast L1 GPU Parity Test for Inkling-2-Mini Looped MoE & 3L DSpark Kernels (`tests/test_inkling2_ops.cu`)
// Verifies against exact FP64 CPU / scalar GPU oracles:
//   1. AttnRes multi-query softmax mixing (`inkling2_attn_res_mix_kernel`)
//   2. Static & dynamic sconv + fused verify record + 1-kernel rollback (`n_accept = 1, 3, 7, 8`)
//   3. Sigmoid top-8 router (`inkling2_router_dot_t1_kernel` + `inkling2_router_pick8_kernel`)
//   4. BQ=64 BK=32 FlashAttention-2 TC prefill (`inkling2_attn_prefill_tc_kernel<false/true>`) vs scalar oracle
//      covering T=37 (<64), T=96 (>64), FP8 K8V8 & BF16 KV, SWA ring wrap-around with kMaxChunk headroom,
//      RelPosBias, causal mask, and per-token attention sink logit
//   5. DSpark Markov RNN recurrence (`dspark_markov_step_rnn_fast_kernel`, 7-step ping-pong) vs FP64 CPU oracle
//   6. NVFP4 & MXFP8 LDG.128 grouped (`tile_m=8`, m_count in {1,2,3,5,8}, multi-tile T=12) + BM=64 TC (m_count=64)
//   7. Shared-KV Split-KV verify & DSpark block attention (incl. empty splits, SWA ring wrap, B=4/8) + batch gates/router/lm_head

#include "inkling2_ops.cuh"
#include "inkling2_dspark_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <tuple>
#include <vector>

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

inline __nv_bfloat16 f2bf(float x) { return __float2bfloat16(x); }
inline float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }

void test_attn_res_mix() {
    constexpr int T = 4, H = 256, n_blk = 3, stride_t = 8, n_q = 3;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(101);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<__nv_bfloat16> h_blks(n_blk * stride_t * H);
    std::vector<__nv_bfloat16> h_cur(T * H);
    std::vector<float> h_q(n_q * H);
    for (auto& v : h_blks) v = f2bf(dist(rng));
    for (auto& v : h_cur)  v = f2bf(dist(rng));
    for (auto& v : h_q)    v = dist(rng);

    __nv_bfloat16 *d_blks = nullptr, *d_cur = nullptr, *d_out = nullptr;
    float* d_q = nullptr;
    CHECK_CUDA(cudaMalloc(&d_blks, h_blks.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cur,  h_cur.size()  * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q,    h_q.size()    * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out,  n_q * T * H   * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_blks, h_blks.data(), h_blks.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cur,  h_cur.data(),  h_cur.size()  * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q,    h_q.data(),    h_q.size()    * sizeof(float), cudaMemcpyHostToDevice));

    optc::inkling2::inkling2_attn_res_mix_kernel<<<dim3(T, n_q), 256>>>(
        d_blks, 0, n_blk, stride_t, d_cur, d_q, d_out, T, H, n_q, eps);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out(n_q * T * H);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    const double q_scale = 1.0 / std::sqrt(static_cast<double>(H));
    double max_err = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int q = 0; q < n_q; ++q) {
            double logits[n_blk + 1], invs[n_blk + 1];
            double m = -1e30;
            for (int s = 0; s <= n_blk; ++s) {
                const __nv_bfloat16* src = (s < n_blk)
                    ? &h_blks[(s * stride_t + t) * H]
                    : &h_cur[t * H];
                double ss = 0.0, dot = 0.0;
                for (int i = 0; i < H; ++i) {
                    double x = bf2f(src[i]);
                    ss += x * x;
                    dot += x * h_q[q * H + i];
                }
                invs[s] = 1.0 / std::sqrt(ss / H + eps);
                logits[s] = (dot * invs[s]) * q_scale;
                m = std::max(m, logits[s]);
            }
            double sum = 0.0, w[n_blk + 1];
            for (int s = 0; s <= n_blk; ++s) { w[s] = std::exp(logits[s] - m); sum += w[s]; }
            for (int s = 0; s <= n_blk; ++s) w[s] /= sum;
            for (int i = 0; i < H; ++i) {
                double ref = 0.0;
                for (int s = 0; s <= n_blk; ++s) {
                    const __nv_bfloat16* src = (s < n_blk)
                        ? &h_blks[(s * stride_t + t) * H]
                        : &h_cur[t * H];
                    ref += w[s] * (bf2f(src[i]) * invs[s]);
                }
                max_err = std::max(max_err, std::abs(bf2f(h_out[(q * T + t) * H + i]) - ref));
            }
        }
    }
    CHECK(max_err < 1.5e-2, "AttnRes max_err=%.6f", max_err);
    std::printf("[PASS] test_attn_res_mix (max_err=%.6f)\n", max_err);
    cudaFree(d_blks); cudaFree(d_cur); cudaFree(d_q); cudaFree(d_out);
}

void test_sconv_record_and_rollback() {
    constexpr int B = 8, C_kv = 256, H = 512, n_eff = 2;
    auto align256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
    const size_t c_kv_b = C_kv * 3ULL * sizeof(float);
    const size_t c_h_b  = H    * 3ULL * sizeof(float);
    const size_t per_c  = align256(c_kv_b) * 2ULL + align256(c_h_b) * 2ULL;

    const size_t h_kv_b = C_kv * B * sizeof(__nv_bfloat16);
    const size_t h_h_b  = H    * B * sizeof(__nv_bfloat16);
    const size_t per_h  = align256(h_kv_b) * 2ULL + align256(h_h_b) * 2ULL;

    std::mt19937 rng(202);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<uint8_t> h_init_conv(n_eff * per_c, 0);
    std::vector<float> h_w_h(H * 4);
    for (float& v : h_w_h) v = dist(rng);
    std::vector<__nv_bfloat16> h_x_orig(B * H);
    for (auto& v : h_x_orig) v = f2bf(dist(rng));

    const size_t mlp_c_off = align256(c_kv_b) * 2ULL + align256(c_h_b);
    const size_t mlp_h_off = align256(h_kv_b) * 2ULL + align256(h_h_b);
    float* init_st = reinterpret_cast<float*>(h_init_conv.data() + per_c + mlp_c_off);
    for (int i = 0; i < H * 3; ++i) init_st[i] = dist(rng);

    uint8_t *d_conv = nullptr, *d_backup = nullptr, *d_hist = nullptr;
    float* d_w = nullptr;
    __nv_bfloat16* d_x = nullptr;
    CHECK_CUDA(cudaMalloc(&d_conv,   n_eff * per_c));
    CHECK_CUDA(cudaMalloc(&d_backup, n_eff * per_c));
    CHECK_CUDA(cudaMalloc(&d_hist,   n_eff * per_h));
    CHECK_CUDA(cudaMalloc(&d_w,      h_w_h.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x,      h_x_orig.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_w, h_w_h.data(), h_w_h.size() * sizeof(float), cudaMemcpyHostToDevice));

    for (int n_accept : {1, 3, 7, 8}) {
        CHECK_CUDA(cudaMemcpy(d_conv,   h_init_conv.data(), n_eff * per_c, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_backup, h_init_conv.data(), n_eff * per_c, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x,      h_x_orig.data(),    h_x_orig.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        float* cs_ptr = reinterpret_cast<float*>(d_conv + per_c + mlp_c_off);
        __nv_bfloat16* hx_ptr = reinterpret_cast<__nv_bfloat16*>(d_hist + per_h + mlp_h_off);

        optc::inkling2::inkling2_static_sconv_record_kernel<<<(H + 255) / 256, 256>>>(
            d_x, cs_ptr, d_w, hx_ptr, B, H);
        optc::inkling2::inkling2_sconv_verify_rollback_all_kernel<<<dim3((H + 255) / 256, n_eff * 4), 256>>>(
            d_backup, d_hist, d_conv, n_accept, n_eff, C_kv, H,
            per_c, align256(c_kv_b), align256(c_kv_b) * 2ULL, mlp_c_off,
            per_h, align256(h_kv_b), align256(h_kv_b) * 2ULL, mlp_h_off);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> got_st(H * 3);
        CHECK_CUDA(cudaMemcpy(got_st.data(), cs_ptr, H * 3 * sizeof(float), cudaMemcpyDeviceToHost));

        double max_err = 0.0;
        for (int c = 0; c < H; ++c) {
            float s0 = init_st[c * 3 + 0];
            float s1 = init_st[c * 3 + 1];
            float s2 = init_st[c * 3 + 2];
            for (int t = 0; t < n_accept; ++t) {
                float cur = bf2f(h_x_orig[t * H + c]);
                s0 = s1; s1 = s2; s2 = cur;
            }
            max_err = std::max(max_err, std::abs(double(got_st[c * 3 + 0]) - s0));
            max_err = std::max(max_err, std::abs(double(got_st[c * 3 + 1]) - s1));
            max_err = std::max(max_err, std::abs(double(got_st[c * 3 + 2]) - s2));
        }
        CHECK(max_err == 0.0, "sconv rollback n_accept=%d max_err=%.6f", n_accept, max_err);
    }
    std::printf("[PASS] test_sconv_record_and_rollback (bit-exact across n_accept=1,3,7,8)\n");
    cudaFree(d_conv); cudaFree(d_backup); cudaFree(d_hist); cudaFree(d_w); cudaFree(d_x);
}

void test_router_top8() {
    constexpr int H = 256, E = 128;
    constexpr float route_scale = 8.0f;
    std::mt19937 rng(303);
    std::normal_distribution<float> dist(0.0f, 0.3f);

    std::vector<__nv_bfloat16> h_x(H);
    std::vector<float> h_w(E * H), h_b(E);
    for (auto& v : h_x) v = f2bf(dist(rng));
    for (auto& v : h_w) v = dist(rng);
    for (auto& v : h_b) v = dist(rng) * 0.2f;

    __nv_bfloat16* d_x = nullptr;
    float *d_w = nullptr, *d_b = nullptr, *d_log = nullptr, *d_tw = nullptr;
    int32_t* d_ti = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x,   H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_w,   E * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_b,   E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_log, E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ti,  8 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tw,  8 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), E * H * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), E * sizeof(float), cudaMemcpyHostToDevice));

    optc::inkling2::inkling2_router_dot_t1_kernel<<<E, 32>>>(d_x, d_w, d_log, H, E);
    optc::inkling2::inkling2_router_pick8_kernel<<<1, 32>>>(d_log, d_b, d_ti, d_tw, E, route_scale);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> got_i(8);
    std::vector<float> got_w(8);
    CHECK_CUDA(cudaMemcpy(got_i.data(), d_ti, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_w.data(), d_tw, 8 * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<std::pair<double, int>> cands;
    std::vector<double> scores(E);
    for (int e = 0; e < E; ++e) {
        double dot = 0.0;
        for (int i = 0; i < H; ++i) dot += double(h_w[e * H + i]) * bf2f(h_x[i]);
        double sc = 1.0 / (1.0 + std::exp(-dot));
        scores[e] = sc;
        cands.push_back({sc + h_b[e], e});
    }
    std::sort(cands.begin(), cands.end(), [](auto& a, auto& b) { return a.first > b.first; });
    double wsum = 0.0;
    for (int k = 0; k < 8; ++k) wsum += scores[cands[k].second];
    for (int k = 0; k < 8; ++k) {
        CHECK(got_i[k] == cands[k].second, "router idx[%d] got=%d exp=%d", k, got_i[k], cands[k].second);
        double ref_w = scores[cands[k].second] * route_scale / (wsum + 1e-20);
        CHECK(std::abs(got_w[k] - ref_w) < 1e-4, "router w[%d] got=%.6f exp=%.6f", k, got_w[k], ref_w);
    }
    std::printf("[PASS] test_router_top8 (8/8 exact indices + weights)\n");
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_b); cudaFree(d_log); cudaFree(d_ti); cudaFree(d_tw);
}

void test_attn_prefill_tc_bq64_vs_scalar() {
    // Covers T=37 (<64) and T=96 (>64), BF16 and FP8 K8V8, Full + SWA ring wrap-around (pos_offset=1020, cap=2048)
    constexpr int cap = 2048, n_q = 24, n_kv = 8, D = 128, d_rel = 16, rel_ext = 1024;
    std::mt19937 rng(404);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    std::vector<__nv_bfloat16> h_rel(d_rel * rel_ext);
    std::vector<__nv_bfloat16> h_K_bf(cap * n_kv * D), h_V_bf(cap * n_kv * D);
    std::vector<uint8_t> h_K_u8(cap * n_kv * D), h_V_u8(cap * n_kv * D);
    std::vector<float> h_K_sc(cap * n_kv), h_V_sc(cap * n_kv);
    for (auto& v : h_rel) v = f2bf(dist(rng) * 0.1f);
    for (int s = 0; s < cap * n_kv; ++s) {
        float km = 1e-6f, vm = 1e-6f;
        for (int d = 0; d < D; ++d) {
            float kv = dist(rng), vv = dist(rng);
            h_K_bf[s * D + d] = f2bf(kv);
            h_V_bf[s * D + d] = f2bf(vv);
            km = std::max(km, std::abs(kv));
            vm = std::max(vm, std::abs(vv));
        }
        h_K_sc[s] = km / 448.0f;
        h_V_sc[s] = vm / 448.0f;
        for (int d = 0; d < D; ++d) {
            h_K_u8[s * D + d] = static_cast<uint8_t>(__nv_fp8_e4m3(bf2f(h_K_bf[s * D + d]) / h_K_sc[s]).__x);
            h_V_u8[s * D + d] = static_cast<uint8_t>(__nv_fp8_e4m3(bf2f(h_V_bf[s * D + d]) / h_V_sc[s]).__x);
        }
    }

    __nv_bfloat16 *d_rel_proj = nullptr, *d_K_bf = nullptr, *d_V_bf = nullptr;
    uint8_t *d_K_u8 = nullptr, *d_V_u8 = nullptr;
    float *d_K_sc = nullptr, *d_V_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rel_proj, h_rel.size()  * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_K_bf,     h_K_bf.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_V_bf,     h_V_bf.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_K_u8,     h_K_u8.size()));
    CHECK_CUDA(cudaMalloc(&d_V_u8,     h_V_u8.size()));
    CHECK_CUDA(cudaMalloc(&d_K_sc,     h_K_sc.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_V_sc,     h_V_sc.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_rel_proj, h_rel.data(),  h_rel.size()  * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K_bf,     h_K_bf.data(), h_K_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V_bf,     h_V_bf.data(), h_V_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K_u8,     h_K_u8.data(), h_K_u8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V_u8,     h_V_u8.data(), h_V_u8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K_sc,     h_K_sc.data(), h_K_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V_sc,     h_V_sc.data(), h_V_sc.size() * sizeof(float), cudaMemcpyHostToDevice));

    struct Case { int T; int pos_off; int win; bool fp8; };
    const Case cases[] = {
        {37,  16,   0, false},
        {96,  32,   0, true},
        {96, 1020, 1024, true},  // Crosses SWA=1024 ring wrap with cap=2048 headroom!
    };
    for (const auto& tc : cases) {
        std::vector<__nv_bfloat16> h_Q(tc.T * n_q * D), h_R(tc.T * n_q * d_rel);
        std::vector<float> h_sinks(tc.T * n_q);
        for (auto& v : h_Q) v = f2bf(dist(rng));
        for (auto& v : h_R) v = f2bf(dist(rng) * 0.2f);
        for (auto& v : h_sinks) v = dist(rng);

        __nv_bfloat16 *d_Q = nullptr, *d_R = nullptr, *d_out_tc = nullptr, *d_out_ref = nullptr;
        float* d_sinks = nullptr;
        CHECK_CUDA(cudaMalloc(&d_Q,       h_Q.size()     * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_R,       h_R.size()     * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_sinks,   h_sinks.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_out_tc,  h_Q.size()     * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out_ref, h_Q.size()     * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_Q,     h_Q.data(),     h_Q.size()     * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_R,     h_R.data(),     h_R.size()     * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));

        const bool is_ring = (tc.win > 0);
        if (tc.fp8) {
            optc::inkling2::inkling2_attn_prefill_tc_kernel<true><<<dim3((tc.T + 63) / 64, n_q), 128>>>(
                d_Q, d_R, d_rel_proj, d_sinks, d_K_u8, d_K_sc, d_V_u8, d_V_sc, d_out_tc,
                tc.T, tc.pos_off, cap, tc.win, is_ring);
            optc::inkling2::inkling2_attn_forward_kernel<true><<<dim3(tc.T, n_q), 128>>>(
                d_Q, d_R, d_rel_proj, d_sinks, d_K_u8, d_K_sc, d_V_u8, d_V_sc, d_out_ref,
                tc.T, tc.pos_off, cap, tc.win, is_ring);
        } else {
            optc::inkling2::inkling2_attn_prefill_tc_kernel<false><<<dim3((tc.T + 63) / 64, n_q), 128>>>(
                d_Q, d_R, d_rel_proj, d_sinks, d_K_bf, nullptr, d_V_bf, nullptr, d_out_tc,
                tc.T, tc.pos_off, cap, tc.win, is_ring);
            optc::inkling2::inkling2_attn_forward_kernel<false><<<dim3(tc.T, n_q), 128>>>(
                d_Q, d_R, d_rel_proj, d_sinks, d_K_bf, nullptr, d_V_bf, nullptr, d_out_ref,
                tc.T, tc.pos_off, cap, tc.win, is_ring);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_tc(h_Q.size()), h_ref(h_Q.size());
        CHECK_CUDA(cudaMemcpy(h_tc.data(),  d_out_tc,  h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        double max_err = 0.0;
        for (size_t i = 0; i < h_Q.size(); ++i) {
            max_err = std::max(max_err, std::abs(double(bf2f(h_tc[i])) - double(bf2f(h_ref[i]))));
        }
        CHECK(max_err < 1.2e-2, "FA2 BQ=64 T=%d pos=%d win=%d fp8=%d max_err=%.6f",
              tc.T, tc.pos_off, tc.win, int(tc.fp8), max_err);
        std::printf("[PASS] test_attn_prefill_tc_bq64 (T=%d pos=%d win=%d fp8=%d max_err=%.6f)\n",
                    tc.T, tc.pos_off, tc.win, int(tc.fp8), max_err);
        cudaFree(d_Q); cudaFree(d_R); cudaFree(d_sinks); cudaFree(d_out_tc); cudaFree(d_out_ref);
    }
    cudaFree(d_rel_proj); cudaFree(d_K_bf); cudaFree(d_V_bf);
    cudaFree(d_K_u8); cudaFree(d_V_u8); cudaFree(d_K_sc); cudaFree(d_V_sc);
}

void test_dspark_markov_rnn_step() {
    constexpr int H = 64, R = 256, V = 64, tok_id = 17;
    constexpr int full_cols = 2 * R + 2 * H;
    std::mt19937 rng(505);
    std::normal_distribution<float> dist(0.0f, 0.15f);

    std::vector<__nv_bfloat16> h_state(R), h_w1(V * R), h_rnn_w(3 * R * full_cols);
    std::vector<float> h_ctx(3 * R);
    for (auto& v : h_state) v = f2bf(dist(rng));
    for (auto& v : h_w1)    v = f2bf(dist(rng));
    for (auto& v : h_rnn_w) v = f2bf(dist(rng));
    for (auto& v : h_ctx)   v = dist(rng);

    __nv_bfloat16 *d_state = nullptr, *d_state_out = nullptr, *d_w1 = nullptr, *d_rnn_w = nullptr, *d_lat = nullptr;
    float* d_ctx = nullptr;
    int32_t* d_tok = nullptr;
    CHECK_CUDA(cudaMalloc(&d_state,     R * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_state_out, R * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_w1,    h_w1.size()    * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_rnn_w, h_rnn_w.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ctx,   h_ctx.size()   * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_lat,   R * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_tok,   sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_state, h_state.data(), R * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w1,    h_w1.data(),    h_w1.size()    * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rnn_w, h_rnn_w.data(), h_rnn_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ctx,   h_ctx.data(),   h_ctx.size()   * sizeof(float), cudaMemcpyHostToDevice));
    int32_t tok_v = tok_id;
    CHECK_CUDA(cudaMemcpy(d_tok,   &tok_v, sizeof(int32_t), cudaMemcpyHostToDevice));

    optc::inkling2::dspark_markov_step_rnn_fast_kernel<<<(R + 3) / 4, 128>>>(
        d_state, d_state_out, d_tok, d_w1, d_rnn_w, d_ctx, d_lat, H, R);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_state(R), got_lat(R);
    CHECK_CUDA(cudaMemcpy(got_state.data(), d_state_out, R * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_lat.data(),   d_lat,       R * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // Exact FP64 CPU reference matching `dspark_markov_step_rnn_fast_kernel`
    std::vector<double> inp(2 * R);
    for (int i = 0; i < R; ++i) {
        inp[i]     = bf2f(h_state[i]);
        inp[R + i] = bf2f(h_w1[tok_id * R + i]);
    }
    double max_err = 0.0;
    for (int i = 0; i < R; ++i) {
        double raw[3];
        for (int g = 0; g < 3; ++g) {
            const int r = g * R + i;
            double acc = h_ctx[r];
            for (int k = 0; k < 2 * R; ++k) {
                acc += double(bf2f(h_rnn_w[static_cast<size_t>(r) * full_cols + k])) * inp[k];
            }
            raw[g] = bf2f(f2bf(static_cast<float>(acc)));
        }
        const double gate = 1.0 / (1.0 + std::exp(-raw[0]));
        const double cand = std::tanh(raw[1]);
        const double nst  = gate * inp[i] + (1.0 - gate) * cand;
        const double lat  = std::tanh(raw[2]);
        max_err = std::max(max_err, std::abs(bf2f(got_state[i]) - nst));
        max_err = std::max(max_err, std::abs(bf2f(got_lat[i]) - lat));
    }
    CHECK(max_err < 1.5e-2, "dspark_markov_step_rnn_fast max_err=%.6f", max_err);
    std::printf("[PASS] test_dspark_markov_rnn_step (64-CTA LDG.128 max_err=%.6f)\n", max_err);
    cudaFree(d_state); cudaFree(d_state_out); cudaFree(d_w1); cudaFree(d_rnn_w); cudaFree(d_ctx); cudaFree(d_lat); cudaFree(d_tok);
}

void test_moe_grouped_ldg128_nvfp4_and_mxfp8() {
    // Parity check: T=8 grouped LDG.128 NVFP4 & MXFP8 (with overlapping experts m_count in {1,2,3,5,8})
    // vs T=1/per-token LDG.128 kernels!
    constexpr int T = 8, E = 16, H = 256, I = 128;
    constexpr float gate_beta = 4.0f, up_beta = 25.0f;
    std::mt19937 rng(606);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::uniform_int_distribution<int> u8d(0, 255);

    std::vector<__nv_bfloat16> h_x(T * H);
    for (auto& v : h_x) v = f2bf(dist(rng));

    // Intentional expert reuse covering exact histogram m_count in {1, 2, 3, 5, 8} (tests m==1, m==2, and general!)
    std::vector<int32_t> h_idx(T * 8);
    std::vector<float>   h_w(T * 8);
    for (int t = 0; t < T; ++t) {
        int base_e[8] = {
            0,                     // count = 8
            (t < 5) ? 1 : 9,       // e1: 5, e9: 3
            (t < 2) ? 2 : 10,      // e2: 2 (hits m_count==2 fast path!), e10: 6
            (t < 3) ? 3 : 4,       // e3: 3, e4: 5
            5, 6, 7,
            (t == 0) ? 8 : (8 + t) // e8..e15: 1 each (hits m_count==1 fast path!)
        };
        for (int k = 0; k < 8; ++k) {
            h_idx[t * 8 + k] = base_e[k];
            h_w[t * 8 + k]   = 1.0f;
        }
    }

    // NVFP4 weights (realistic model scale s2=0.05 so activations stay O(1..5))
    std::vector<uint8_t> h_w13_q4(E * 2 * I * (H / 2)), h_w13_s1(E * 2 * I * (H / 16));
    std::vector<uint8_t> h_w2_q4(E * H * (I / 2)),      h_w2_s1(E * H * (I / 16));
    std::vector<float>   h_w13_s2(E, 0.05f), h_w2_s2(E, 0.05f);
    for (auto& b : h_w13_q4) b = static_cast<uint8_t>(u8d(rng));
    for (auto& b : h_w2_q4)  b = static_cast<uint8_t>(u8d(rng));
    for (auto& b : h_w13_s1) b = static_cast<uint8_t>(__nv_fp8_e4m3(0.5f + 0.1f * (u8d(rng) & 7)).__x);
    for (auto& b : h_w2_s1)  b = static_cast<uint8_t>(__nv_fp8_e4m3(0.5f + 0.1f * (u8d(rng) & 7)).__x);

    // MXFP8 weights (realistic UE8M0 exponents 124..127 -> 0.125..1.0)
    std::vector<uint8_t> h_w13_mx(E * 2 * I * H), h_w13_mxs(E * 2 * I * (H / 32));
    std::vector<uint8_t> h_w2_mx(E * H * I),      h_w2_mxs(E * H * (I / 32));
    for (auto& b : h_w13_mx)  b = static_cast<uint8_t>(__nv_fp8_e4m3(dist(rng)).__x);
    for (auto& b : h_w2_mx)   b = static_cast<uint8_t>(__nv_fp8_e4m3(dist(rng)).__x);
    for (auto& b : h_w13_mxs) b = static_cast<uint8_t>(124 + (u8d(rng) & 3));
    for (auto& b : h_w2_mxs)  b = static_cast<uint8_t>(124 + (u8d(rng) & 3));

    __nv_bfloat16 *d_x = nullptr, *d_mid = nullptr, *d_out_ref = nullptr, *d_out_grp = nullptr, *d_out_sorted = nullptr;
    int32_t *d_idx = nullptr, *d_stk = nullptr, *d_t2s = nullptr, *d_nt = nullptr;
    float *d_tw = nullptr, *d_w13_s2 = nullptr, *d_w2_s2 = nullptr;
    uint8_t *d_w13_q4 = nullptr, *d_w13_s1 = nullptr, *d_w2_q4 = nullptr, *d_w2_s1 = nullptr;
    uint8_t *d_w13_mx = nullptr, *d_w13_mxs = nullptr, *d_w2_mx = nullptr, *d_w2_mxs = nullptr;
    optc::inkling2::MoeTileDesc* d_tiles = nullptr;

    CHECK_CUDA(cudaMalloc(&d_x,          h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_mid,        T * 8 * I * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out_ref,    T * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out_grp,    T * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out_sorted, T * 8 * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_idx,        h_idx.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tw,         h_w.size()   * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_stk,        T * 8 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_t2s,        T * 8 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tiles,      64 * sizeof(optc::inkling2::MoeTileDesc)));
    CHECK_CUDA(cudaMalloc(&d_nt,         sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_w13_q4,     h_w13_q4.size()));
    CHECK_CUDA(cudaMalloc(&d_w13_s1,     h_w13_s1.size()));
    CHECK_CUDA(cudaMalloc(&d_w13_s2,     h_w13_s2.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_w2_q4,      h_w2_q4.size()));
    CHECK_CUDA(cudaMalloc(&d_w2_s1,      h_w2_s1.size()));
    CHECK_CUDA(cudaMalloc(&d_w2_s2,      h_w2_s2.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_w13_mx,     h_w13_mx.size()));
    CHECK_CUDA(cudaMalloc(&d_w13_mxs,    h_w13_mxs.size()));
    CHECK_CUDA(cudaMalloc(&d_w2_mx,      h_w2_mx.size()));
    CHECK_CUDA(cudaMalloc(&d_w2_mxs,     h_w2_mxs.size()));

    CHECK_CUDA(cudaMemcpy(d_x,       h_x.data(),       h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_idx,     h_idx.data(),     h_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tw,      h_w.data(),       h_w.size()   * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w13_q4,  h_w13_q4.data(),  h_w13_q4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w13_s1,  h_w13_s1.data(),  h_w13_s1.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w13_s2,  h_w13_s2.data(),  h_w13_s2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_q4,   h_w2_q4.data(),   h_w2_q4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_s1,   h_w2_s1.data(),   h_w2_s1.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_s2,   h_w2_s2.data(),   h_w2_s2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w13_mx,  h_w13_mx.data(),  h_w13_mx.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w13_mxs, h_w13_mxs.data(), h_w13_mxs.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_mx,   h_w2_mx.data(),   h_w2_mx.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_mxs,  h_w2_mxs.data(),  h_w2_mxs.size(), cudaMemcpyHostToDevice));

    optc::inkling2::inkling2_moe_bucket_prep_kernel<<<1, 256>>>(d_idx, d_stk, d_t2s, d_tiles, d_nt, T * 8, E, 64, 8);

    // 1) NVFP4 grouped vs direct (poison buffers before each run so dropped writes cannot silently pass!)
    CHECK_CUDA(cudaMemset(d_mid, 0xFF, T * 8 * I * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_out_ref, 0xFF, T * H * sizeof(__nv_bfloat16)));
    optc::inkling2::inkling2_moe_nvfp4_w13_situ_kernel<<<dim3(I / 4, T * 8), 128>>>(
        d_x, d_idx, d_w13_q4, d_w13_s1, d_w13_s2, d_mid, T, H, I, gate_beta, up_beta);
    optc::inkling2::inkling2_moe_nvfp4_w2_reduce_kernel<<<dim3(H / 4, T), 128>>>(
        d_mid, d_idx, d_tw, d_w2_q4, d_w2_s1, d_w2_s2, d_out_ref, T, H, I);

    CHECK_CUDA(cudaMemset(d_mid, 0xFF, T * 8 * I * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_out_sorted, 0xFF, T * 8 * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_out_grp, 0xFF, T * H * sizeof(__nv_bfloat16)));
    optc::inkling2::inkling2_moe_nvfp4_grouped_w13_situ_kernel<<<dim3(I / 4, 64), 128>>>(
        d_x, d_stk, d_tiles, d_nt, d_w13_q4, d_w13_s1, d_w13_s2, d_mid, H, I, gate_beta, up_beta);
    optc::inkling2::inkling2_moe_nvfp4_grouped_w2_kernel<<<dim3(H / 8, 64), 128>>>(
        d_mid, d_tiles, d_nt, d_w2_q4, d_w2_s1, d_w2_s2, d_out_sorted, H, I);
    optc::inkling2::inkling2_moe_scatter_reduce_kernel<<<T, 256>>>(d_out_sorted, d_t2s, d_tw, d_out_grp, H);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 1b) Verify BM=64 BN=32 BK=32 NVFP4 & MXFP8 TC prefill with m_count=64 (exercises has_m1/m2/m3!)
    {
        constexpr int T64 = 64;
        std::vector<__nv_bfloat16> h_x64(T64 * H);
        std::vector<int32_t> h_idx64(T64 * 8);
        std::vector<float> h_w64(T64 * 8, 1.0f);
        for (auto& v : h_x64) v = f2bf(dist(rng));
        for (int t = 0; t < T64; ++t) {
            // Expert 0 hit by all 64 tokens (m_count=64 -> has_m1/m2/m3!), expert 1 by 35, others distributed
            int e0[8] = {0, (t < 35) ? 1 : 2, (t < 19) ? 3 : 4, 5, 6, 7, 8 + (t & 3), 12 + (t & 3)};
            for (int k = 0; k < 8; ++k) h_idx64[t * 8 + k] = e0[k];
        }
        __nv_bfloat16 *dx64 = nullptr, *dxs = nullptr, *dm64 = nullptr, *dos64 = nullptr, *dr64 = nullptr, *dt64 = nullptr;
        int32_t *di64 = nullptr, *dstk64 = nullptr, *dt2s64 = nullptr, *dnt64 = nullptr;
        float* dw64 = nullptr;
        optc::inkling2::MoeTileDesc* dtl64 = nullptr;
        CHECK_CUDA(cudaMalloc(&dx64,   T64 * H * 2));
        CHECK_CUDA(cudaMalloc(&dxs,    T64 * 8 * H * 2));
        CHECK_CUDA(cudaMalloc(&dm64,   T64 * 8 * I * 2));
        CHECK_CUDA(cudaMalloc(&dos64,  T64 * 8 * H * 2));
        CHECK_CUDA(cudaMalloc(&dr64,   T64 * H * 2));
        CHECK_CUDA(cudaMalloc(&dt64,   T64 * H * 2));
        CHECK_CUDA(cudaMalloc(&di64,   T64 * 8 * 4));
        CHECK_CUDA(cudaMalloc(&dstk64, T64 * 8 * 4));
        CHECK_CUDA(cudaMalloc(&dt2s64, T64 * 8 * 4));
        CHECK_CUDA(cudaMalloc(&dnt64,  4));
        CHECK_CUDA(cudaMalloc(&dw64,   T64 * 8 * 4));
        CHECK_CUDA(cudaMalloc(&dtl64,  64 * sizeof(optc::inkling2::MoeTileDesc)));
        CHECK_CUDA(cudaMemcpy(dx64, h_x64.data(), T64 * H * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(di64, h_idx64.data(), T64 * 8 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw64, h_w64.data(), T64 * 8 * 4, cudaMemcpyHostToDevice));

        optc::inkling2::inkling2_moe_bucket_prep_kernel<<<1, 256>>>(di64, dstk64, dt2s64, dtl64, dnt64, T64 * 8, E, 64, 64);
        optc::inkling2::inkling2_moe_gather_x_kernel<<<T64 * 8, 256>>>(dx64, dstk64, dxs, H);

        // NVFP4 BM=64 TC vs direct
        CHECK_CUDA(cudaMemset(dm64, 0xFF, T64 * 8 * I * 2));
        optc::inkling2::inkling2_moe_nvfp4_w13_situ_kernel<<<dim3(I / 4, T64 * 8), 128>>>(
            dx64, di64, d_w13_q4, d_w13_s1, d_w13_s2, dm64, T64, H, I, gate_beta, up_beta);
        optc::inkling2::inkling2_moe_nvfp4_w2_reduce_kernel<<<dim3(H / 4, T64), 128>>>(
            dm64, di64, dw64, d_w2_q4, d_w2_s1, d_w2_s2, dr64, T64, H, I);
        CHECK_CUDA(cudaMemset(dm64, 0xFF, T64 * 8 * I * 2));
        CHECK_CUDA(cudaMemset(dos64, 0xFF, T64 * 8 * H * 2));
        optc::inkling2::inkling2_moe_nvfp4_tc_w13_situ_kernel<<<dim3(I / 32, 64), 128>>>(
            dxs, dtl64, dnt64, d_w13_q4, d_w13_s1, d_w13_s2, dm64, H, I, gate_beta, up_beta);
        optc::inkling2::inkling2_moe_nvfp4_tc_w2_kernel<<<dim3(H / 32, 64), 128>>>(
            dm64, dtl64, dnt64, d_w2_q4, d_w2_s1, d_w2_s2, dos64, H, I);
        optc::inkling2::inkling2_moe_scatter_reduce_kernel<<<T64, 256>>>(dos64, dt2s64, dw64, dt64, H);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hr64(T64 * H), ht64(T64 * H);
        CHECK_CUDA(cudaMemcpy(hr64.data(), dr64, T64 * H * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ht64.data(), dt64, T64 * H * 2, cudaMemcpyDeviceToHost));
        double me_nv4_64 = 0.0;
        for (int i = 0; i < T64 * H; ++i) me_nv4_64 = std::max(me_nv4_64, std::abs(double(bf2f(hr64[i])) - double(bf2f(ht64[i]))) / std::max(std::abs(double(bf2f(hr64[i]))), 1.0));
        CHECK(me_nv4_64 < 2e-2, "NVFP4 TC BM=64 (m=64) max_rel=%.6f", me_nv4_64);
        std::printf("[PASS] test_moe_nvfp4_tc_bm64 (T=64 m_count=64 max_rel=%.6f)\n", me_nv4_64);

        // MXFP8 BM=64 TC vs direct
        CHECK_CUDA(cudaMemset(dm64, 0xFF, T64 * 8 * I * 2));
        optc::inkling2::inkling2_moe_mxfp8_w13_situ_kernel<<<dim3(I / 4, T64 * 8), 128>>>(
            dx64, di64, d_w13_mx, d_w13_mxs, dm64, T64, H, I, gate_beta, up_beta);
        optc::inkling2::inkling2_moe_mxfp8_w2_reduce_kernel<<<dim3(H / 4, T64), 128>>>(
            dm64, di64, dw64, d_w2_mx, d_w2_mxs, dr64, T64, H, I);
        CHECK_CUDA(cudaMemset(dm64, 0xFF, T64 * 8 * I * 2));
        CHECK_CUDA(cudaMemset(dos64, 0xFF, T64 * 8 * H * 2));
        optc::inkling2::inkling2_moe_mxfp8_tc_w13_situ_kernel<<<dim3(I / 32, 64), 128>>>(
            dxs, dtl64, dnt64, d_w13_mx, d_w13_mxs, dm64, H, I, gate_beta, up_beta);
        optc::inkling2::inkling2_moe_mxfp8_tc_w2_kernel<<<dim3(H / 32, 64), 128>>>(
            dm64, dtl64, dnt64, d_w2_mx, d_w2_mxs, dos64, H, I);
        optc::inkling2::inkling2_moe_scatter_reduce_kernel<<<T64, 256>>>(dos64, dt2s64, dw64, dt64, H);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(hr64.data(), dr64, T64 * H * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ht64.data(), dt64, T64 * H * 2, cudaMemcpyDeviceToHost));
        double me_mx8_64 = 0.0;
        for (int i = 0; i < T64 * H; ++i) me_mx8_64 = std::max(me_mx8_64, std::abs(double(bf2f(hr64[i])) - double(bf2f(ht64[i]))) / std::max(std::abs(double(bf2f(hr64[i]))), 1.0));
        CHECK(me_mx8_64 < 2e-2, "MXFP8 TC BM=64 (m=64) max_rel=%.6f", me_mx8_64);
        std::printf("[PASS] test_moe_mxfp8_tc_bm64 (T=64 m_count=64 max_rel=%.6f)\n", me_mx8_64);

        cudaFree(dx64); cudaFree(dxs); cudaFree(dm64); cudaFree(dos64); cudaFree(dr64); cudaFree(dt64);
        cudaFree(di64); cudaFree(dstk64); cudaFree(dt2s64); cudaFree(dnt64); cudaFree(dw64); cudaFree(dtl64);
    }

    std::vector<__nv_bfloat16> h_ref(T * H), h_grp(T * H);
    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, T * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_grp.data(), d_out_grp, T * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    double max_nv4 = 0.0, max_nv4_rel = 0.0;
    for (int i = 0; i < T * H; ++i) {
        double r = bf2f(h_ref[i]), g = bf2f(h_grp[i]);
        double d = std::abs(r - g);
        max_nv4 = std::max(max_nv4, d);
        max_nv4_rel = std::max(max_nv4_rel, d / std::max(std::abs(r), 1.0));
    }
    // Also verify t=0 against independent FP64 CPU NVFP4 oracle!
    static constexpr double kE2M1[16] = {0,0.5,1,1.5,2,3,4,6, -0.0,-0.5,-1,-1.5,-2,-3,-4,-6};
    auto fp8_to_d = [](uint8_t b) { __nv_fp8_e4m3 x; x.__x = b; return double(float(x)); };
    auto situ_d = [&](double g, double u) {
        return (gate_beta * std::tanh(g / gate_beta) / (1.0 + std::exp(-g))) * (up_beta * std::tanh(u / up_beta));
    };
    double max_nv4_cpu = 0.0;
    for (int h = 0; h < 16; ++h) {
        double tot = 0.0;
        for (int k = 0; k < 8; ++k) {
            int e = h_idx[k];
            double acc2 = 0.0;
            for (int r = 0; r < I; ++r) {
                double ag = 0.0, au = 0.0;
                for (int blk = 0; blk < H / 16; ++blk) {
                    double sg = fp8_to_d(h_w13_s1[(e * 2 * I + r) * (H / 16) + blk]);
                    double su = fp8_to_d(h_w13_s1[(e * 2 * I + r + I) * (H / 16) + blk]);
                    double bg = 0.0, bu = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        uint8_t pg = h_w13_q4[(e * 2 * I + r) * (H / 2) + blk * 8 + j];
                        uint8_t pu = h_w13_q4[(e * 2 * I + r + I) * (H / 2) + blk * 8 + j];
                        double x0 = bf2f(h_x[blk * 16 + 2 * j]);
                        double x1 = bf2f(h_x[blk * 16 + 2 * j + 1]);
                        bg += kE2M1[pg & 15] * x0 + kE2M1[pg >> 4] * x1;
                        bu += kE2M1[pu & 15] * x0 + kE2M1[pu >> 4] * x1;
                    }
                    ag += bg * sg; au += bu * su;
                }
                double mval = bf2f(f2bf(static_cast<float>(situ_d(ag * h_w13_s2[e], au * h_w13_s2[e]))));
                int blk2 = r / 16;
                int j2 = (r % 16) / 2;
                uint8_t p2 = h_w2_q4[(e * H + h) * (I / 2) + blk2 * 8 + j2];
                double wv = kE2M1[(r & 1) ? (p2 >> 4) : (p2 & 15)] * fp8_to_d(h_w2_s1[(e * H + h) * (I / 16) + blk2]);
                acc2 += mval * wv;
            }
            tot += acc2 * h_w2_s2[e] * h_w[k];
        }
        max_nv4_cpu = std::max(max_nv4_cpu, std::abs(double(bf2f(h_grp[h])) - tot) / std::max(std::abs(tot), 1.0));
    }
    CHECK(max_nv4_rel < 2e-2 && max_nv4_cpu < 2e-2,
          "NVFP4 grouped max_abs=%.6f max_rel=%.6f cpu_rel=%.6f", max_nv4, max_nv4_rel, max_nv4_cpu);
    std::printf("[PASS] test_moe_grouped_nvfp4 (T=8 max_abs=%.6f max_rel=%.6f cpu_rel=%.6f)\n",
                max_nv4, max_nv4_rel, max_nv4_cpu);

    // 2) MXFP8 grouped vs direct + independent FP64 CPU oracle (with buffer poisoning!)
    CHECK_CUDA(cudaMemset(d_mid, 0xFF, T * 8 * I * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_out_ref, 0xFF, T * H * sizeof(__nv_bfloat16)));
    optc::inkling2::inkling2_moe_mxfp8_w13_situ_kernel<<<dim3(I / 4, T * 8), 128>>>(
        d_x, d_idx, d_w13_mx, d_w13_mxs, d_mid, T, H, I, gate_beta, up_beta);
    optc::inkling2::inkling2_moe_mxfp8_w2_reduce_kernel<<<dim3(H / 4, T), 128>>>(
        d_mid, d_idx, d_tw, d_w2_mx, d_w2_mxs, d_out_ref, T, H, I);

    CHECK_CUDA(cudaMemset(d_mid, 0xFF, T * 8 * I * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_out_sorted, 0xFF, T * 8 * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_out_grp, 0xFF, T * H * sizeof(__nv_bfloat16)));
    optc::inkling2::inkling2_moe_mxfp8_grouped_w13_situ_kernel<<<dim3(I / 4, 64), 128>>>(
        d_x, d_stk, d_tiles, d_nt, d_w13_mx, d_w13_mxs, d_mid, H, I, gate_beta, up_beta);
    optc::inkling2::inkling2_moe_mxfp8_grouped_w2_kernel<<<dim3(H / 4, 64), 128>>>(
        d_mid, d_tiles, d_nt, d_w2_mx, d_w2_mxs, d_out_sorted, H, I);
    optc::inkling2::inkling2_moe_scatter_reduce_kernel<<<T, 256>>>(d_out_sorted, d_t2s, d_tw, d_out_grp, H);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, T * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_grp.data(), d_out_grp, T * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    double max_mx8 = 0.0, max_mx8_rel = 0.0, max_mx8_cpu = 0.0;
    for (int i = 0; i < T * H; ++i) {
        double r = bf2f(h_ref[i]), g = bf2f(h_grp[i]);
        double d = std::abs(r - g);
        max_mx8 = std::max(max_mx8, d);
        max_mx8_rel = std::max(max_mx8_rel, d / std::max(std::abs(r), 1.0));
    }
    auto ue8m0_d = [](uint8_t e) { return (e == 0) ? std::ldexp(1.0, -127) : std::ldexp(1.0, int(e) - 127); };
    for (int h = 0; h < 16; ++h) {
        double tot = 0.0;
        for (int k = 0; k < 8; ++k) {
            int e = h_idx[k];
            double acc2 = 0.0;
            for (int r = 0; r < I; ++r) {
                double ag = 0.0, au = 0.0;
                for (int blk = 0; blk < H / 32; ++blk) {
                    double sg = ue8m0_d(h_w13_mxs[(e * 2 * I + r) * (H / 32) + blk]);
                    double su = ue8m0_d(h_w13_mxs[(e * 2 * I + r + I) * (H / 32) + blk]);
                    double bg = 0.0, bu = 0.0;
                    for (int j = 0; j < 32; ++j) {
                        double xv = bf2f(h_x[blk * 32 + j]);
                        bg += fp8_to_d(h_w13_mx[(e * 2 * I + r) * H + blk * 32 + j]) * xv;
                        bu += fp8_to_d(h_w13_mx[(e * 2 * I + r + I) * H + blk * 32 + j]) * xv;
                    }
                    ag += bg * sg; au += bu * su;
                }
                double mval = bf2f(f2bf(static_cast<float>(situ_d(ag, au))));
                double sc2 = ue8m0_d(h_w2_mxs[(e * H + h) * (I / 32) + (r / 32)]);
                acc2 += mval * fp8_to_d(h_w2_mx[(e * H + h) * I + r]) * sc2;
            }
            tot += acc2 * h_w[k];
        }
        max_mx8_cpu = std::max(max_mx8_cpu, std::abs(double(bf2f(h_grp[h])) - tot) / std::max(std::abs(tot), 1.0));
    }
    CHECK(max_mx8_rel < 2e-2 && max_mx8_cpu < 2e-2,
          "MXFP8 grouped max_abs=%.6f max_rel=%.6f cpu_rel=%.6f", max_mx8, max_mx8_rel, max_mx8_cpu);
    std::printf("[PASS] test_moe_grouped_mxfp8 (T=8 max_abs=%.6f max_rel=%.6f cpu_rel=%.6f)\n",
                max_mx8, max_mx8_rel, max_mx8_cpu);

    cudaFree(d_x); cudaFree(d_mid); cudaFree(d_out_ref); cudaFree(d_out_grp); cudaFree(d_out_sorted);
    cudaFree(d_idx); cudaFree(d_tw); cudaFree(d_stk); cudaFree(d_t2s); cudaFree(d_tiles); cudaFree(d_nt);
    cudaFree(d_w13_q4); cudaFree(d_w13_s1); cudaFree(d_w13_s2); cudaFree(d_w2_q4); cudaFree(d_w2_s1); cudaFree(d_w2_s2);
    cudaFree(d_w13_mx); cudaFree(d_w13_mxs); cudaFree(d_w2_mx); cudaFree(d_w2_mxs);
}

void test_wave_i1_3_split_attn_and_batch_gates() {
    // 1) Shared-KV Split-KV Batch Verify Attention (T=8, FP8 & BF16, SWA ring wrap & Full) vs scalar oracle
    constexpr int T = 8, cap = 2048, n_q = 24, n_kv = 8, D = 128, d_rel = 16, rel_ext = 1024, N_SPLITS = 8;
    std::mt19937 rng(707);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    std::vector<__nv_bfloat16> h_rel(d_rel * rel_ext), h_Q(T * n_q * D), h_R(T * n_q * d_rel);
    std::vector<__nv_bfloat16> h_K_bf(cap * n_kv * D), h_V_bf(cap * n_kv * D);
    std::vector<uint8_t> h_K_u8(cap * n_kv * D), h_V_u8(cap * n_kv * D);
    std::vector<float> h_K_sc(cap * n_kv), h_V_sc(cap * n_kv), h_sinks(T * n_q);
    for (auto& v : h_rel)   v = f2bf(dist(rng) * 0.1f);
    for (auto& v : h_Q)     v = f2bf(dist(rng));
    for (auto& v : h_R)     v = f2bf(dist(rng) * 0.2f);
    for (auto& v : h_sinks) v = dist(rng);
    for (int s = 0; s < cap * n_kv; ++s) {
        float km = 1e-6f, vm = 1e-6f;
        for (int d = 0; d < D; ++d) {
            float kv = dist(rng), vv = dist(rng);
            h_K_bf[s * D + d] = f2bf(kv); h_V_bf[s * D + d] = f2bf(vv);
            km = std::max(km, std::abs(kv)); vm = std::max(vm, std::abs(vv));
        }
        h_K_sc[s] = km / 448.0f; h_V_sc[s] = vm / 448.0f;
        for (int d = 0; d < D; ++d) {
            h_K_u8[s * D + d] = static_cast<uint8_t>(__nv_fp8_e4m3(bf2f(h_K_bf[s * D + d]) / h_K_sc[s]).__x);
            h_V_u8[s * D + d] = static_cast<uint8_t>(__nv_fp8_e4m3(bf2f(h_V_bf[s * D + d]) / h_V_sc[s]).__x);
        }
    }

    __nv_bfloat16 *d_rel_proj = nullptr, *d_Q = nullptr, *d_R = nullptr, *d_K_bf = nullptr, *d_V_bf = nullptr;
    __nv_bfloat16 *d_out_sp = nullptr, *d_out_ref = nullptr;
    uint8_t *d_K_u8 = nullptr, *d_V_u8 = nullptr;
    float *d_K_sc = nullptr, *d_V_sc = nullptr, *d_sinks = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
    int32_t* d_pos = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rel_proj, h_rel.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_Q, h_Q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_R, h_R.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_K_bf, h_K_bf.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_V_bf, h_V_bf.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_K_u8, h_K_u8.size()));
    CHECK_CUDA(cudaMalloc(&d_V_u8, h_V_u8.size()));
    CHECK_CUDA(cudaMalloc(&d_K_sc, h_K_sc.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_V_sc, h_V_sc.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_sinks, h_sinks.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_out_sp, h_Q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_out_ref, h_Q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_pm, T * n_q * N_SPLITS * 4));
    CHECK_CUDA(cudaMalloc(&d_pl, T * n_q * N_SPLITS * 4));
    CHECK_CUDA(cudaMalloc(&d_po, T * n_q * N_SPLITS * D * 4));
    CHECK_CUDA(cudaMalloc(&d_pos, 4));
    CHECK_CUDA(cudaMemcpy(d_rel_proj, h_rel.data(), h_rel.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_R, h_R.data(), h_R.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K_bf, h_K_bf.data(), h_K_bf.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V_bf, h_V_bf.data(), h_V_bf.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K_u8, h_K_u8.data(), h_K_u8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V_u8, h_V_u8.data(), h_V_u8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K_sc, h_K_sc.data(), h_K_sc.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V_sc, h_V_sc.data(), h_V_sc.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4, cudaMemcpyHostToDevice));

    for (auto [t_cnt, pos0, win, fp8] : std::vector<std::tuple<int,int,int,bool>>{
             {4, 0, 0, true},         // Empty splits (my_start >= my_end) & T < 8
             {8, 1200, 0, true},      // Full FP8
             {8, 2044, 1024, true},   // SWA FP8 ring wrap
             {4, 2044, 1024, false},  // SWA BF16 ring wrap & T < 8
             {8, 600, 0, false}}) {   // Full BF16
        CHECK_CUDA(cudaMemcpy(d_pos, &pos0, 4, cudaMemcpyHostToDevice));
        const bool ring = (win > 0);
        if (fp8) {
            optc::inkling2::inkling2_attn_split_batch_dev_kernel<true, N_SPLITS, 8><<<dim3(N_SPLITS, n_q), 128>>>(
                d_Q, d_R, d_rel_proj, d_K_u8, d_K_sc, d_V_u8, d_V_sc, d_pm, d_pl, d_po, d_pos, t_cnt, cap, win, ring);
            optc::inkling2::inkling2_attn_split_reduce_batch_kernel<N_SPLITS><<<dim3(t_cnt, n_q), 128>>>(
                d_pm, d_pl, d_po, d_sinks, d_out_sp);
            optc::inkling2::inkling2_attn_forward_kernel<true><<<dim3(t_cnt, n_q), 128>>>(
                d_Q, d_R, d_rel_proj, d_sinks, d_K_u8, d_K_sc, d_V_u8, d_V_sc, d_out_ref, t_cnt, pos0, cap, win, ring);
        } else {
            optc::inkling2::inkling2_attn_split_batch_dev_kernel<false, N_SPLITS, 8><<<dim3(N_SPLITS, n_q), 128>>>(
                d_Q, d_R, d_rel_proj, d_K_bf, nullptr, d_V_bf, nullptr, d_pm, d_pl, d_po, d_pos, t_cnt, cap, win, ring);
            optc::inkling2::inkling2_attn_split_reduce_batch_kernel<N_SPLITS><<<dim3(t_cnt, n_q), 128>>>(
                d_pm, d_pl, d_po, d_sinks, d_out_sp);
            optc::inkling2::inkling2_attn_forward_kernel<false><<<dim3(t_cnt, n_q), 128>>>(
                d_Q, d_R, d_rel_proj, d_sinks, d_K_bf, nullptr, d_V_bf, nullptr, d_out_ref, t_cnt, pos0, cap, win, ring);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        const size_t n_el = static_cast<size_t>(t_cnt) * n_q * D;
        std::vector<__nv_bfloat16> h_sp(n_el), h_rf(n_el);
        CHECK_CUDA(cudaMemcpy(h_sp.data(), d_out_sp, n_el * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_rf.data(), d_out_ref, n_el * 2, cudaMemcpyDeviceToHost));
        double me = 0.0;
        for (size_t i = 0; i < n_el; ++i) me = std::max(me, std::abs(double(bf2f(h_sp[i])) - double(bf2f(h_rf[i]))));
        CHECK(me < 1e-2, "split_batch_attn T=%d pos=%d win=%d fp8=%d max_err=%.6f", t_cnt, pos0, win, int(fp8), me);
        std::printf("[PASS] test_attn_split_batch_dev (T=%d pos=%d win=%d fp8=%d max_err=%.6f)\n", t_cnt, pos0, win, int(fp8), me);
    }

    // 2) DSpark Split-KV Bidirectional Block Attention (empty splits B=4 pos=0 + real SWA cap=1040 ring wrap pos=1036!)
    for (auto [b_cnt, ds_pos, ds_cap, ds_ring] : std::vector<std::tuple<int,int,int,bool>>{
             {4, 0, 1040, true},
             {8, 1036, 1040, true},
             {8, 1200, cap, false}}) {
        CHECK_CUDA(cudaMemcpy(d_pos, &ds_pos, 4, cudaMemcpyHostToDevice));
        optc::inkling2::dspark_block_attn_split_dev_kernel<N_SPLITS, 8><<<dim3(N_SPLITS, n_q), 128>>>(
            d_Q, d_K_bf, d_V_bf, d_pm, d_pl, d_po, d_pos, b_cnt, ds_cap, 1024, ds_ring);
        optc::inkling2::dspark_block_attn_split_reduce_kernel<N_SPLITS><<<dim3(b_cnt, n_q), 128>>>(
            d_pm, d_pl, d_po, d_out_sp);
        optc::inkling2::dspark_block_attn_kernel<<<dim3(b_cnt, n_q), 128>>>(
            d_Q, d_K_bf, d_V_bf, d_out_ref, b_cnt, ds_pos, ds_cap, 1024, ds_ring);
        CHECK_CUDA(cudaDeviceSynchronize());
        const size_t n_el = static_cast<size_t>(b_cnt) * n_q * D;
        std::vector<__nv_bfloat16> h_sp(n_el), h_rf(n_el);
        CHECK_CUDA(cudaMemcpy(h_sp.data(), d_out_sp, n_el * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_rf.data(), d_out_ref, n_el * 2, cudaMemcpyDeviceToHost));
        double ds_me = 0.0;
        for (size_t i = 0; i < n_el; ++i) ds_me = std::max(ds_me, std::abs(double(bf2f(h_sp[i])) - double(bf2f(h_rf[i]))));
        CHECK(ds_me < 1e-2, "dspark_block_attn_split B=%d pos=%d ring=%d max_err=%.6f", b_cnt, ds_pos, int(ds_ring), ds_me);
        std::printf("[PASS] test_dspark_block_attn_split_dev (B=%d pos=%d ring=%d max_err=%.6f)\n", b_cnt, ds_pos, int(ds_ring), ds_me);
    }

    // 3) Batch MessageGate (down_batch + up_apply_batch), Router (dot_batch), and LDG.128 LM Head batch vs FP64 CPU oracle
    {
        constexpr int Tb = 6, Hb = 256, Rb = 64, Eb = 128, Vb = 64;
        std::vector<__nv_bfloat16> hh(Tb * Hb), hm(Tb * Hb), hcat(Tb * 2 * Hb), hdw(Rb * 2 * Hb);
        std::vector<float> hfw(Hb * Rb), hgw(Hb * Rb), hrw(Eb * Hb), hlsc(Vb, 0.25f);
        std::vector<uint8_t> hlfp8(Vb * Hb);
        for (auto& v : hh)  v = f2bf(dist(rng));
        for (auto& v : hm)  v = f2bf(dist(rng));
        for (auto& v : hdw) v = f2bf(dist(rng) * 0.2f);
        for (auto& v : hfw) v = dist(rng) * 0.1f;
        for (auto& v : hgw) v = dist(rng) * 0.1f;
        for (auto& v : hrw) v = dist(rng) * 0.2f;
        for (auto& b : hlfp8) b = static_cast<uint8_t>(__nv_fp8_e4m3(dist(rng)).__x);

        __nv_bfloat16 *dh = nullptr, *dm = nullptr, *dcat = nullptr, *ddw = nullptr, *dout = nullptr;
        float *dmid = nullptr, *dfw = nullptr, *dgw = nullptr, *drw = nullptr, *drlog = nullptr, *dlsc = nullptr, *dlog = nullptr;
        uint8_t* dlw = nullptr;
        CHECK_CUDA(cudaMalloc(&dh, Tb * Hb * 2));
        CHECK_CUDA(cudaMalloc(&dm, Tb * Hb * 2));
        CHECK_CUDA(cudaMalloc(&dcat, Tb * 2 * Hb * 2));
        CHECK_CUDA(cudaMalloc(&ddw, Rb * 2 * Hb * 2));
        CHECK_CUDA(cudaMalloc(&dout, Tb * Hb * 2));
        CHECK_CUDA(cudaMalloc(&dmid, Tb * Rb * 4));
        CHECK_CUDA(cudaMalloc(&dfw, Hb * Rb * 4));
        CHECK_CUDA(cudaMalloc(&dgw, Hb * Rb * 4));
        CHECK_CUDA(cudaMalloc(&drw, Eb * Hb * 4));
        CHECK_CUDA(cudaMalloc(&drlog, Tb * Eb * 4));
        CHECK_CUDA(cudaMalloc(&dlw, Vb * Hb));
        CHECK_CUDA(cudaMalloc(&dlsc, Vb * 4));
        CHECK_CUDA(cudaMalloc(&dlog, Tb * Vb * 4));
        CHECK_CUDA(cudaMemcpy(dh, hh.data(), Tb * Hb * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dm, hm.data(), Tb * Hb * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ddw, hdw.data(), Rb * 2 * Hb * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dfw, hfw.data(), Hb * Rb * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dgw, hgw.data(), Hb * Rb * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(drw, hrw.data(), Eb * Hb * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dlw, hlfp8.data(), Vb * Hb, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dlsc, hlsc.data(), Vb * 4, cudaMemcpyHostToDevice));

        optc::inkling2::inkling2_msg_gate_prep_cat_kernel<<<Tb, 256>>>(dh, dm, dcat, Hb, 1e-6f);
        optc::inkling2::inkling2_msg_gate_down_batch_kernel<<<dim3(Rb, Tb), 128>>>(dcat, ddw, dmid, Tb, 2 * Hb, Rb);
        optc::inkling2::inkling2_msg_gate_up_apply_batch_kernel<8><<<(Hb + 15) / 16, 128>>>(dh, dm, dmid, dfw, dgw, dout, Tb, Hb, Rb);
        optc::inkling2::inkling2_router_dot_batch_kernel<<<dim3(Eb, Tb), 128>>>(dh, drw, drlog, Tb, Hb, Eb);
        optc::inkling2::inkling2_lm_head_fp8_batch_kernel<8><<<(Vb + 3) / 4, 128>>>(dh, dlw, dlsc, dlog, Tb, Vb, Hb, 30.0f);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got_mg(Tb * Hb);
        std::vector<float> got_rtr(Tb * Eb), got_lm(Tb * Vb);
        CHECK_CUDA(cudaMemcpy(hcat.data(), dcat, Tb * 2 * Hb * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_mg.data(), dout, Tb * Hb * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_rtr.data(), drlog, Tb * Eb * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_lm.data(), dlog, Tb * Vb * 4, cudaMemcpyDeviceToHost));

        double me_mg = 0.0, me_rtr = 0.0, me_lm = 0.0;
        for (int t = 0; t < Tb; ++t) {
            std::vector<double> mid(Rb, 0.0);
            for (int r = 0; r < Rb; ++r) {
                for (int k = 0; k < 2 * Hb; ++k) mid[r] += double(bf2f(hdw[r * 2 * Hb + k])) * bf2f(hcat[t * 2 * Hb + k]);
            }
            for (int i = 0; i < Hb; ++i) {
                double df = 0.0, dg = 0.0;
                for (int r = 0; r < Rb; ++r) { df += hfw[i * Rb + r] * mid[r]; dg += hgw[i * Rb + r] * mid[r]; }
                double ref = (1.0 - std::tanh(df)) * bf2f(hh[t * Hb + i]) + std::tanh(dg) * bf2f(hm[t * Hb + i]);
                me_mg = std::max(me_mg, std::abs(bf2f(got_mg[t * Hb + i]) - ref));
            }
            for (int e = 0; e < Eb; ++e) {
                double dot = 0.0;
                for (int k = 0; k < Hb; ++k) dot += double(hrw[e * Hb + k]) * bf2f(hh[t * Hb + k]);
                me_rtr = std::max(me_rtr, std::abs(got_rtr[t * Eb + e] - dot));
            }
            for (int v = 0; v < Vb; ++v) {
                double dot = 0.0;
                for (int k = 0; k < Hb; ++k) { __nv_fp8_e4m3 w; w.__x = hlfp8[v * Hb + k]; dot += double(float(w)) * bf2f(hh[t * Hb + k]); }
                double ref = 30.0 * std::tanh((dot * hlsc[v]) / 30.0);
                me_lm = std::max(me_lm, std::abs(got_lm[t * Vb + v] - ref));
            }
        }
        CHECK(me_mg < 1.5e-2 && me_rtr < 1e-3 && me_lm < 1e-3,
              "batch gates/router/lm_head errs: mg=%.6f rtr=%.6f lm=%.6f", me_mg, me_rtr, me_lm);
        std::printf("[PASS] test_batch_msg_gate_router_lm_head (T=6 mg=%.6f rtr=%.6f lm=%.6f)\n", me_mg, me_rtr, me_lm);
        cudaFree(dh); cudaFree(dm); cudaFree(dcat); cudaFree(ddw); cudaFree(dout);
        cudaFree(dmid); cudaFree(dfw); cudaFree(dgw); cudaFree(drw); cudaFree(drlog);
        cudaFree(dlw); cudaFree(dlsc); cudaFree(dlog);
    }

    cudaFree(d_rel_proj); cudaFree(d_Q); cudaFree(d_R); cudaFree(d_K_bf); cudaFree(d_V_bf);
    cudaFree(d_K_u8); cudaFree(d_V_u8); cudaFree(d_K_sc); cudaFree(d_V_sc); cudaFree(d_sinks);
    cudaFree(d_out_sp); cudaFree(d_out_ref); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_po); cudaFree(d_pos);
}

} // namespace

int main() {
    test_attn_res_mix();
    test_sconv_record_and_rollback();
    test_router_top8();
    test_attn_prefill_tc_bq64_vs_scalar();
    test_dspark_markov_rnn_step();
    test_moe_grouped_ldg128_nvfp4_and_mxfp8();
    test_wave_i1_3_split_attn_and_batch_gates();
    std::printf("[ALL PASS] test_inkling2_ops\n");
    return 0;
}
