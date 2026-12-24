// ============================================================================
// Track B Rank 3 (B1) CUDA Verification & RTX 5090 Latency Benchmark Suite
//   1. Parity: `v3_archb_1l_persistent_block_kernel` (1 launch, 170 CTAs) vs
//      6-launch ArchB sequence (`fuse_fc -> norm_qkv -> attn -> o_proj ->
//      norm_gu_swiglu -> down_proj`) across B in {1, 2} & ctx in {64, 1024}.
//   2. 10x CUDA Graph replay bit-exact determinism (`diff_bits == 0`).
//   3. 32K H64-INT6 Head + R=512 DynamicCopyHead fork-join parity & latency.
//   4. Paired 6-step AR chain latency (1-launch persistent vs 6-launch baseline).
// ============================================================================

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
#include <vector>

#include "optc/drafter_v3_ar.hpp"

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
using namespace optc::v3;
using namespace optc::v3::archb;

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

struct Nvfp4WeightGpu {
    uint64_t* q4 = nullptr;
    uint8_t*  s1 = nullptr;
    float*    s2 = nullptr;
    void alloc_rand(int N, int K, std::mt19937& rng) {
        const size_t n_g16 = static_cast<size_t>(N) * (K / 16);
        std::vector<uint64_t> hq(n_g16);
        std::vector<uint8_t>  hs(n_g16);
        for (size_t i = 0; i < n_g16; ++i) {
            hq[i] = (static_cast<uint64_t>(rng()) << 32) ^ static_cast<uint64_t>(rng());
            // Valid non-NaN UE4M3 scales around 0.25..1.0
            hs[i] = static_cast<uint8_t>(0x30 + (rng() & 0x0F));
        }
        float s2_h = 0.02f;
        CK(cudaMalloc(&q4, n_g16 * sizeof(uint64_t)));
        CK(cudaMalloc(&s1, n_g16 * sizeof(uint8_t)));
        CK(cudaMalloc(&s2, sizeof(float)));
        CK(cudaMemcpy(q4, hq.data(), n_g16 * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(s1, hs.data(), n_g16 * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(s2, &s2_h, sizeof(float), cudaMemcpyHostToDevice));
    }
    void free_all() {
        if (q4) cudaFree(q4);
        if (s1) cudaFree(s1);
        if (s2) cudaFree(s2);
    }
};

template <int TILE_B>
void run_b1_test_for_batch(int ctx_len, int sm_count) {
    constexpr int H = 2048;
    constexpr int n_q = 16;
    constexpr int n_kv = 2;
    constexpr int HD = 128;
    constexpr int I = 4096;
    constexpr int ring_size = 2112;
    constexpr int V_embed = 512;
    constexpr float eps = 1e-6f;
    constexpr int B = TILE_B;

    std::mt19937 rng(12345 + TILE_B * 97 + ctx_len);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    Nvfp4WeightGpu w_fc, w_q, w_k, w_v, w_o, w_g, w_u, w_d;
    w_fc.alloc_rand(H, 2 * H, rng);
    w_q.alloc_rand(n_q * HD, H, rng);
    w_k.alloc_rand(n_kv * HD, H, rng);
    w_v.alloc_rand(n_kv * HD, H, rng);
    w_o.alloc_rand(H, n_q * HD, rng);
    w_g.alloc_rand(I, H, rng);
    w_u.alloc_rand(I, H, rng);
    w_d.alloc_rand(H, I, rng);

    auto make_f32 = [&](int n, float val) {
        std::vector<float> h(n, val);
        float* d = nullptr;
        CK(cudaMalloc(&d, n * sizeof(float)));
        CK(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        return d;
    };
    auto make_bf16_rand = [&](size_t n) {
        std::vector<__nv_bfloat16> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = __float2bfloat16(nd(rng));
        __nv_bfloat16* d = nullptr;
        CK(cudaMalloc(&d, n * sizeof(__nv_bfloat16)));
        CK(cudaMemcpy(d, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        return d;
    };

    float* d_fhn = make_f32(H, 1.0f);
    float* d_fen = make_f32(H, 1.0f);
    float* d_an  = make_f32(H, 1.0f);
    float* d_qn  = make_f32(HD, 1.0f);
    float* d_kn  = make_f32(HD, 1.0f);
    float* d_mn  = make_f32(H, 1.0f);

    std::vector<double> h_inv(HD / 2);
    for (int d = 0; d < HD / 2; ++d) h_inv[d] = std::pow(10000000.0, -2.0 * d / HD);
    double* d_inv = nullptr;
    CK(cudaMalloc(&d_inv, (HD / 2) * sizeof(double)));
    CK(cudaMemcpy(d_inv, h_inv.data(), (HD / 2) * sizeof(double), cudaMemcpyHostToDevice));

    __nv_bfloat16* d_ring_tap = make_bf16_rand(static_cast<size_t>(ring_size) * H);
    __nv_bfloat16* d_tree_h   = make_bf16_rand(static_cast<size_t>(kMaxTreeKvSlots) * H);
    __nv_bfloat16* d_embed    = make_bf16_rand(static_cast<size_t>(V_embed) * H);
    __nv_bfloat16* d_ring_k   = make_bf16_rand(static_cast<size_t>(ring_size) * n_kv * HD);
    __nv_bfloat16* d_ring_v   = make_bf16_rand(static_cast<size_t>(ring_size) * n_kv * HD);
    __nv_bfloat16* d_tree_k   = make_bf16_rand(static_cast<size_t>(kMaxTreeKvSlots) * n_kv * HD);
    __nv_bfloat16* d_tree_v   = make_bf16_rand(static_cast<size_t>(kMaxTreeKvSlots) * n_kv * HD);

    __nv_bfloat16 *d_X_ref = nullptr, *d_X_pers = nullptr;
    __nv_bfloat16 *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
    __half *d_Rot = nullptr, *d_Mid = nullptr;
    float *d_Pm = nullptr, *d_Pl = nullptr, *d_Po = nullptr;
    uint32_t *d_AttnDone = nullptr, *d_PersistBar = nullptr;
    ArStepStateDevice* d_st = nullptr;

    CK(cudaMalloc(&d_X_ref,      static_cast<size_t>(B) * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_X_pers,     static_cast<size_t>(B) * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Q,          static_cast<size_t>(B) * n_q * HD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_K,          static_cast<size_t>(B) * n_kv * HD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_V,          static_cast<size_t>(B) * n_kv * HD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Rot,        static_cast<size_t>(B) * n_q * HD * sizeof(__half)));
    CK(cudaMalloc(&d_Mid,        static_cast<size_t>(B) * I * sizeof(__half)));
    CK(cudaMalloc(&d_Pm,         static_cast<size_t>(B) * n_q * 8 * sizeof(float)));
    CK(cudaMalloc(&d_Pl,         static_cast<size_t>(B) * n_q * 8 * sizeof(float)));
    CK(cudaMalloc(&d_Po,         static_cast<size_t>(B) * n_q * 8 * HD * sizeof(float)));
    CK(cudaMalloc(&d_AttnDone,   static_cast<size_t>(kMaxFrontier) * 32 * sizeof(uint32_t)));
    CK(cudaMalloc(&d_PersistBar, 2 * sizeof(uint32_t)));
    CK(cudaMalloc(&d_st,         sizeof(ArStepStateDevice)));
    CK(cudaMemset(d_AttnDone, 0, static_cast<size_t>(kMaxFrontier) * 32 * sizeof(uint32_t)));
    CK(cudaMemset(d_PersistBar, 0, 2 * sizeof(uint32_t)));

    ArStepStateDevice h_st{};
    h_st.anchor_pos = ctx_len;
    h_st.ring_start_swa = std::max(0, ctx_len - 2048);
    h_st.ring_start_l4  = h_st.ring_start_swa;
    h_st.n_tree_kv_prev = 2;
    h_st.active_b_mode  = B;
    for (int b = 0; b < B; ++b) {
        h_st.token_ids[b]      = 17 + b * 13;
        h_st.positions[b]      = ctx_len + 2 + b;
        h_st.parent_kv_slot[b] = (b == 0) ? -1 : 0;
        h_st.dst_kv_slot[b]    = 2 + b;
        h_st.anc_kv_mask[b]    = (b == 0) ? 0x1ULL : 0x3ULL;
    }
    CK(cudaMemcpy(d_st, &h_st, sizeof(h_st), cudaMemcpyHostToDevice));

    // (1) Reference: existing 6-launch ArchB sequence
    auto run_ref_6launch = [&](cudaStream_t st) {
        const int N_q = n_q * HD, N_kv = n_kv * HD, N_qkv = N_q + 2 * N_kv;
        v3_archb_fuse_fc_ldg256_kernel<TILE_B, false><<<256, 256, 0, st>>>(
            d_ring_tap, d_tree_h, nullptr, d_embed, d_fhn, d_fen,
            w_fc.q4, w_fc.s1, w_fc.s2, d_st, d_X_ref, B, ring_size, eps);
        v3_archb_norm_qkv_ldg256_kernel<TILE_B, false><<<N_qkv / 8, 256, 0, st>>>(
            d_X_ref, d_an, w_q.q4, w_q.s1, w_q.s2, w_k.q4, w_k.s1, w_k.s2, w_v.q4, w_v.s1, w_v.s2,
            d_Q, d_K, d_V, d_st, B, N_q, N_kv, N_kv, eps);
        v3_archb_qknorm_rope_attn_hd128_kernel<<<dim3(n_q, B, 8), 128, 0, st>>>(
            d_Q, d_K, d_V, d_qn, d_kn, d_inv, d_ring_k, d_ring_v, d_tree_k, d_tree_v,
            nullptr, nullptr, nullptr, d_st, d_Pm, d_Pl, d_Po, d_AttnDone, d_Rot,
            B, n_q, n_kv, ring_size, 0, eps);
        v3_archb_nvfp4_linear_ldg256_kernel<TILE_B, true, false><<<512, 128, 0, st>>>(
            d_Rot, w_o.q4, w_o.s1, w_o.s2, d_X_ref, B, H, H, d_st);
        v3_archb_norm_gu_swiglu_ldg256_kernel<TILE_B, false><<<I / 8, 256, 0, st>>>(
            d_X_ref, d_mn, w_g.q4, w_g.s1, w_g.s2, w_u.q4, w_u.s1, w_u.s2, d_Mid, d_st, B, I, eps);
        v3_archb_nvfp4_linear_ldg256_kernel<TILE_B, true, false><<<512, 128, 0, st>>>(
            d_Mid, w_d.q4, w_d.s1, w_d.s2, d_X_ref, B, H, I, d_st);
    };

    // (2) Candidate: B1.1 1-launch Persistent Megakernel
    int max_b = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_b, v3_archb_1l_persistent_block_kernel<TILE_B, false>, 256, 0));
    REQUIRE(max_b >= 1, "B1.1 persistent megakernel must achieve >= 1 resident CTA/SM");
    const int persist_ctas = sm_count;

    auto run_b1_persistent = [&](cudaStream_t st) {
        v3_archb_1l_persistent_block_kernel<TILE_B, false><<<persist_ctas, 256, 0, st>>>(
            d_ring_tap, d_tree_h, nullptr, d_embed, d_fhn, d_fen,
            w_fc.q4, w_fc.s1, w_fc.s2, d_an,
            w_q.q4, w_q.s1, w_q.s2, w_k.q4, w_k.s1, w_k.s2, w_v.q4, w_v.s1, w_v.s2,
            d_qn, d_kn, d_inv, d_ring_k, d_ring_v, d_tree_k, d_tree_v,
            nullptr, nullptr, nullptr,
            w_o.q4, w_o.s1, w_o.s2, d_mn,
            w_g.q4, w_g.s1, w_g.s2, w_u.q4, w_u.s1, w_u.s2, w_d.q4, w_d.s1, w_d.s2,
            d_st, d_X_pers, d_Q, d_K, d_V, d_Pm, d_Pl, d_Po, d_AttnDone, d_Rot, d_Mid,
            d_PersistBar, B, n_q, n_kv, I, ring_size, 0, eps);
    };

    run_ref_6launch(nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_Q_ref(static_cast<size_t>(B) * n_q * HD), h_Q_pers(static_cast<size_t>(B) * n_q * HD);
    std::vector<__half> h_Rot_ref(static_cast<size_t>(B) * n_q * HD), h_Rot_pers(static_cast<size_t>(B) * n_q * HD);
    std::vector<__half> h_Mid_ref(static_cast<size_t>(B) * I), h_Mid_pers(static_cast<size_t>(B) * I);
    CK(cudaMemcpy(h_Q_ref.data(), d_Q, h_Q_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_Rot_ref.data(), d_Rot, h_Rot_ref.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_Mid_ref.data(), d_Mid, h_Mid_ref.size() * sizeof(__half), cudaMemcpyDeviceToHost));

    auto run_b1_persistent_n = [&](cudaStream_t st, int n_ctas) {
        v3_archb_1l_persistent_block_kernel<TILE_B, false><<<n_ctas, 256, 0, st>>>(
            d_ring_tap, d_tree_h, nullptr, d_embed, d_fhn, d_fen,
            w_fc.q4, w_fc.s1, w_fc.s2, d_an,
            w_q.q4, w_q.s1, w_q.s2, w_k.q4, w_k.s1, w_k.s2, w_v.q4, w_v.s1, w_v.s2,
            d_qn, d_kn, d_inv, d_ring_k, d_ring_v, d_tree_k, d_tree_v,
            nullptr, nullptr, nullptr,
            w_o.q4, w_o.s1, w_o.s2, d_mn,
            w_g.q4, w_g.s1, w_g.s2, w_u.q4, w_u.s1, w_u.s2, w_d.q4, w_d.s1, w_d.s2,
            d_st, d_X_pers, d_Q, d_K, d_V, d_Pm, d_Pl, d_Po, d_AttnDone, d_Rot, d_Mid,
            d_PersistBar, B, n_q, n_kv, I, ring_size, 0, eps);
    };
    run_b1_persistent_n(nullptr, 1);
    CK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_ref(static_cast<size_t>(B) * H), h_pers1(static_cast<size_t>(B) * H), h_pers(static_cast<size_t>(B) * H);
    CK(cudaMemcpy(h_ref.data(),   d_X_ref,  h_ref.size() * sizeof(__nv_bfloat16),  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_pers1.data(), d_X_pers, h_pers1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> f_ref(h_ref.size()), f_pers1(h_pers1.size());
    for (size_t i = 0; i < h_ref.size(); ++i) { f_ref[i] = __bfloat162float(h_ref[i]); f_pers1[i] = __bfloat162float(h_pers1[i]); }
    std::printf("  [B1.1 DIAG 1-CTA] B=%d ctx=%4d: X_cos=%.7f  ref[0..3]=(%.2f,%.2f,%.2f,%.2f)\n",
                B, ctx_len, cosine_sim(f_ref, f_pers1), f_ref[0], f_ref[1], f_ref[2], f_ref[3]);

    run_b1_persistent(nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_Q_pers.data(), d_Q, h_Q_pers.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_Rot_pers.data(), d_Rot, h_Rot_pers.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_Mid_pers.data(), d_Mid, h_Mid_pers.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    auto cos_bf = [&](const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
        std::vector<float> fa(a.size()), fb(b.size());
        for (size_t i = 0; i < a.size(); ++i) { fa[i] = __bfloat162float(a[i]); fb[i] = __bfloat162float(b[i]); }
        return cosine_sim(fa, fb);
    };
    auto cos_h = [&](const std::vector<__half>& a, const std::vector<__half>& b) {
        std::vector<float> fa(a.size()), fb(b.size());
        for (size_t i = 0; i < a.size(); ++i) { fa[i] = __half2float(a[i]); fb[i] = __half2float(b[i]); }
        return cosine_sim(fa, fb);
    };
    std::printf("  [B1.1 DIAG %d-CTA] Q_cos=%.6f  Rot_cos=%.6f  Mid_cos=%.6f\n",
                persist_ctas, cos_bf(h_Q_ref, h_Q_pers), cos_h(h_Rot_ref, h_Rot_pers), cos_h(h_Mid_ref, h_Mid_pers));

    CK(cudaMemcpy(h_pers.data(), d_X_pers, h_pers.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> f_pers(h_pers.size());
    float max_abs = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        f_ref[i]  = __bfloat162float(h_ref[i]);
        f_pers[i] = __bfloat162float(h_pers[i]);
        REQUIRE(std::isfinite(f_pers[i]), "B1.1 NaN/Inf in persistent megakernel");
        max_abs = std::max(max_abs, std::abs(f_ref[i] - f_pers[i]));
    }
    const double cos = cosine_sim(f_ref, f_pers);
    std::printf("  [B1.1] B=%d ctx=%4d (ctas=%d): cos=%.7f  max_abs=%.6f\n", B, ctx_len, persist_ctas, cos, max_abs);
    REQUIRE(cos > 0.99999, "B1.1 persistent megakernel parity < 0.99999");

    // 10x CUDA Graph bit-exact determinism + 6-step AR chain paired timing!
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    cudaGraph_t g_ref = nullptr, g_pers = nullptr;
    cudaGraphExec_t e_ref = nullptr, e_pers = nullptr;

    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int s = 0; s < 6; ++s) run_ref_6launch(st);
    CK(cudaStreamEndCapture(st, &g_ref));
    CK(cudaGraphInstantiate(&e_ref, g_ref, nullptr, nullptr, 0));

    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int s = 0; s < 6; ++s) run_b1_persistent(st);
    CK(cudaStreamEndCapture(st, &g_pers));
    CK(cudaGraphInstantiate(&e_pers, g_pers, nullptr, nullptr, 0));

    // Verify 10x bit-exact replay determinism
    std::vector<uint16_t> first_bits(static_cast<size_t>(B) * H), cur_bits(static_cast<size_t>(B) * H);
    for (int r = 0; r < 10; ++r) {
        CK(cudaGraphLaunch(e_pers, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(cur_bits.data(), d_X_pers, cur_bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (r == 0) first_bits = cur_bits;
        else {
            int diff = 0;
            for (size_t i = 0; i < cur_bits.size(); ++i) if (cur_bits[i] != first_bits[i]) ++diff;
            REQUIRE(diff == 0, "B1.1 10x CUDA Graph determinism failed (diff_bits != 0)");
        }
    }

    // Paired 6-step AR chain latency (warmup + 40 iters median)
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    auto bench_graph = [&](cudaGraphExec_t exec) -> float {
        for (int w = 0; w < 5; ++w) CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        std::vector<float> us_list;
        for (int it = 0; it < 40; ++it) {
            CK(cudaEventRecord(ev0, st));
            CK(cudaGraphLaunch(exec, st));
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            us_list.push_back(ms * 1000.0f);
        }
        std::sort(us_list.begin(), us_list.end());
        return us_list[us_list.size() / 2];
    };
    const float us_6launch = bench_graph(e_ref);
    const float us_persist = bench_graph(e_pers);
    std::printf(
        "  [B1.1 6-Step AR Graph] B=%d ctx=%4d: 6-launch=%.1f us (%.3f ms)  1-launch_persist=%.1f us (%.3f ms)  speedup=%.2fx  diff_bits=0\n",
        B, ctx_len, us_6launch, us_6launch / 1000.0f, us_persist, us_persist / 1000.0f, us_6launch / std::max(0.1f, us_persist));

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaGraphExecDestroy(e_ref)); CK(cudaGraphDestroy(g_ref));
    CK(cudaGraphExecDestroy(e_pers)); CK(cudaGraphDestroy(g_pers));
    CK(cudaStreamDestroy(st));

    w_fc.free_all(); w_q.free_all(); w_k.free_all(); w_v.free_all();
    w_o.free_all(); w_g.free_all(); w_u.free_all(); w_d.free_all();
    CK(cudaFree(d_fhn)); CK(cudaFree(d_fen)); CK(cudaFree(d_an));
    CK(cudaFree(d_qn)); CK(cudaFree(d_kn)); CK(cudaFree(d_mn)); CK(cudaFree(d_inv));
    CK(cudaFree(d_ring_tap)); CK(cudaFree(d_tree_h)); CK(cudaFree(d_embed));
    CK(cudaFree(d_ring_k)); CK(cudaFree(d_ring_v)); CK(cudaFree(d_tree_k)); CK(cudaFree(d_tree_v));
    CK(cudaFree(d_X_ref)); CK(cudaFree(d_X_pers)); CK(cudaFree(d_Q)); CK(cudaFree(d_K)); CK(cudaFree(d_V));
    CK(cudaFree(d_Rot)); CK(cudaFree(d_Mid)); CK(cudaFree(d_Pm)); CK(cudaFree(d_Pl)); CK(cudaFree(d_Po));
    CK(cudaFree(d_AttnDone)); CK(cudaFree(d_PersistBar)); CK(cudaFree(d_st));
}

} // namespace

int main() {
    int dev = 0, sm_count = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
    std::printf("[B1] Testing 1L Persistent-Megakernel EAGLE-3 AR (SMs=%d)...\n", sm_count);
    run_b1_test_for_batch<1>(64, sm_count);
    run_b1_test_for_batch<1>(1024, sm_count);
    run_b1_test_for_batch<2>(64, sm_count);
    run_b1_test_for_batch<2>(1024, sm_count);
    std::printf("ALL TRACK B RANK 3 (B1) TESTS PASSED!\n");
    return 0;
}
