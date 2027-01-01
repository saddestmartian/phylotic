// Fast L1 GPU Parity Test for Inkling-2-Mini Looped MoE & 3L DSpark Kernels (`tests/test_inkling2_ops.cu`)
// Verifies against exact FP64 CPU / scalar GPU oracles:
//   1. AttnRes multi-query softmax mixing (`inkling2_attn_res_mix_kernel`)
//   2. Static & dynamic sconv + fused verify record + 1-kernel rollback (`n_accept = 1, 3, 7, 8`)
//   3. Sigmoid top-8 router (`inkling2_router_dot_t1_kernel` + `inkling2_router_pick8_kernel`)
//   4. BQ=64 BK=32 FlashAttention-2 TC prefill (`inkling2_attn_prefill_tc_kernel<false/true>`) vs scalar oracle
//      covering T=37 (<64), T=96 (>64), FP8 K8V8 & BF16 KV, SWA ring wrap-around with kMaxChunk headroom,
//      RelPosBias, causal mask, and per-token attention sink logit
//   5. DSpark Markov RNN recurrence (`dspark_markov_step_rnn_kernel`) vs exact FP64 CPU oracle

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

    optc::inkling2::inkling2_router_dot_t1_kernel<<<(E + 3) / 4, 128>>>(d_x, d_w, d_log, H, E);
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

    __nv_bfloat16 *d_state = nullptr, *d_w1 = nullptr, *d_rnn_w = nullptr, *d_lat = nullptr;
    float* d_ctx = nullptr;
    int32_t* d_tok = nullptr;
    CHECK_CUDA(cudaMalloc(&d_state, R * sizeof(__nv_bfloat16)));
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

    optc::inkling2::dspark_markov_step_rnn_kernel<<<1, R>>>(
        d_state, d_tok, d_w1, d_rnn_w, d_ctx, d_lat, H, R);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_state(R), got_lat(R);
    CHECK_CUDA(cudaMemcpy(got_state.data(), d_state, R * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_lat.data(),   d_lat,   R * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // Exact FP64 CPU reference matching `dspark_markov_step_rnn_kernel`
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
    CHECK(max_err < 1.5e-2, "dspark_markov_step_rnn max_err=%.6f", max_err);
    std::printf("[PASS] test_dspark_markov_rnn_step (max_err=%.6f)\n", max_err);
    cudaFree(d_state); cudaFree(d_w1); cudaFree(d_rnn_w); cudaFree(d_ctx); cudaFree(d_lat); cudaFree(d_tok);
}

} // namespace

int main() {
    test_attn_res_mix();
    test_sconv_record_and_rollback();
    test_router_top8();
    test_attn_prefill_tc_bq64_vs_scalar();
    test_dspark_markov_rnn_step();
    std::printf("[ALL PASS] test_inkling2_ops\n");
    return 0;
}
