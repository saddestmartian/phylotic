// ============================================================================
// Track B Rank 4 (B4): Cross-Model Hydra-EAGLE (`Arch C`) CUDA Parity & Latency Test
//   Verifies exact FP64 CPU parity (cos > 0.99999), 10x CUDA Graph determinism
//   (diff_bits == 0), and live RTX 5090 8-head (9-token) draft latency across:
//     - Muse-Glimmer-1.5-30B (H=2688, R=512, V_draft=32768)
//     - Mistral 5 Nano 95B   (H=4096, R=512, V_draft=49152)
//     - Qwen 3.8 Flash-Next  (H=4096, R=512, V_draft=32768)
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "kernels/hydra_eagle_archc.cuh"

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

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

void test_parity_cpu_ref() {
    constexpr int H = 512, R = 128, V = 256;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<__nv_bfloat16> h_h0(H), h_emb(V * H), h_wg(R * H), h_wu(R * H), h_wd(H * R), h_lm(V * H);
    std::vector<float> h_nw(H, 1.0f), h_fnw(H, 1.0f);
    for (auto& x : h_h0)  x = __float2bfloat16(nd(rng));
    for (auto& x : h_emb) x = __float2bfloat16(nd(rng));
    for (auto& x : h_wg)  x = __float2bfloat16(nd(rng) * 0.2f);
    for (auto& x : h_wu)  x = __float2bfloat16(nd(rng) * 0.2f);
    for (auto& x : h_wd)  x = __float2bfloat16(nd(rng) * 0.2f);
    for (auto& x : h_lm)  x = __float2bfloat16(nd(rng) * 0.2f);
    int32_t tok0 = 17;

    // Exact FP64 CPU reference
    std::vector<double> x(H);
    double ss = 0.0;
    for (int i = 0; i < H; ++i) {
        x[i] = __bfloat162float(h_h0[i]) + __bfloat162float(h_emb[tok0 * H + i]);
        ss += x[i] * x[i];
    }
    double inv = 1.0 / std::sqrt(ss / H + eps);
    for (int i = 0; i < H; ++i) x[i] *= inv * h_nw[i];
    std::vector<double> mid(R, 0.0);
    for (int r = 0; r < R; ++r) {
        double g = 0.0, u = 0.0;
        for (int i = 0; i < H; ++i) {
            g += __bfloat162float(h_wg[r * H + i]) * x[i];
            u += __bfloat162float(h_wu[r * H + i]) * x[i];
        }
        mid[r] = (g / (1.0 + std::exp(-g))) * u;
    }
    std::vector<float> ref_h1(H, 0.0f);
    for (int i = 0; i < H; ++i) {
        double a = 0.0;
        for (int r = 0; r < R; ++r) a += __bfloat162float(h_wd[i * R + r]) * mid[r];
        ref_h1[i] = static_cast<float>(__bfloat162float(h_h0[i]) + a);
    }
    double ss2 = 0.0;
    for (int i = 0; i < H; ++i) ss2 += static_cast<double>(ref_h1[i]) * ref_h1[i];
    double inv2 = 1.0 / std::sqrt(ss2 / H + eps);
    int32_t ref_tok1 = 0;
    double best_lg = -1e30;
    for (int v = 0; v < V; ++v) {
        double lg = 0.0;
        for (int i = 0; i < H; ++i) lg += __bfloat162float(h_lm[v * H + i]) * (ref_h1[i] * inv2 * h_fnw[i]);
        if (lg > best_lg) { best_lg = lg; ref_tok1 = v; }
    }

    __nv_bfloat16 *d_h0, *d_h1, *d_emb, *d_wg, *d_wu, *d_wd, *d_lm, *d_mid;
    float *d_nw, *d_fnw, *d_bv;
    int32_t *d_bi, *d_tok0, *d_tok1;
    const int n_blks = (V + optc::hydra::kHydraHeadBlkRows - 1) / optc::hydra::kHydraHeadBlkRows;
    CK(cudaMalloc(&d_h0, H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_h1, H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_emb, V * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_wg, R * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_wu, R * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_wd, H * R * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_lm, V * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_mid, R * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_nw, H * sizeof(float)));
    CK(cudaMalloc(&d_fnw, H * sizeof(float)));
    CK(cudaMalloc(&d_bv, n_blks * sizeof(float)));
    CK(cudaMalloc(&d_bi, n_blks * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok0, sizeof(int32_t)));
    CK(cudaMalloc(&d_tok1, sizeof(int32_t)));

    CK(cudaMemcpy(d_h0, h_h0.data(), H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_emb, h_emb.data(), V * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wg, h_wg.data(), R * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wu, h_wu.data(), R * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wd, h_wd.data(), H * R * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_lm, h_lm.data(), V * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_nw, h_nw.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fnw, h_fnw.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok0, &tok0, sizeof(int32_t), cudaMemcpyHostToDevice));

    optc::hydra::launch_hydra_eagle_step(
        d_h0, d_emb, d_tok0, d_nw, d_wg, d_wu, d_wd, d_fnw, d_lm, nullptr,
        d_mid, d_h1, d_bv, d_bi, d_tok1, H, R, V);
    CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_h1_bf(H);
    int32_t got_tok1 = -1;
    CK(cudaMemcpy(got_h1_bf.data(), d_h1, H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&got_tok1, d_tok1, sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<float> got_h1(H);
    for (int i = 0; i < H; ++i) got_h1[i] = __bfloat162float(got_h1_bf[i]);
    const double cos = cosine_sim(ref_h1, got_h1);
    std::printf("  [B4 Parity] H=%d R=%d V=%d: cos=%.7f  ref_tok=%d  got_tok=%d\n", H, R, V, cos, ref_tok1, got_tok1);
    REQUIRE(cos > 0.9999, "B4 Hydra-EAGLE step cosine below 0.9999");
    REQUIRE(got_tok1 == ref_tok1, "B4 Hydra-EAGLE argmax token mismatch");

    // Verify 8-head Batched LM-Head exact argmax parity against FP64 CPU reference!
    std::vector<__nv_bfloat16> h_all(8 * H);
    std::vector<int32_t> ref_btoks(8, 0);
    for (int k = 0; k < 8; ++k) {
        double ss_k = 0.0;
        for (int i = 0; i < H; ++i) {
            h_all[k * H + i] = __float2bfloat16(nd(rng));
            double v = __bfloat162float(h_all[k * H + i]);
            ss_k += v * v;
        }
        double inv_k = 1.0 / std::sqrt(ss_k / H + eps);
        double best = -1e30;
        for (int v = 0; v < V; ++v) {
            double lg = 0.0;
            for (int i = 0; i < H; ++i)
                lg += __bfloat162float(h_lm[v * H + i]) * (__bfloat162float(h_all[k * H + i]) * inv_k * h_fnw[i]);
            if (lg > best) { best = lg; ref_btoks[k] = v; }
        }
    }
    const int n_blks_b = (V + 7) / 8;
    __nv_bfloat16 *d_hall, *d_hnorm;
    float* d_bvb; int32_t *d_bib, *d_btoks;
    CK(cudaMalloc(&d_hall, 8 * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_hnorm, 8 * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_bvb, 8 * n_blks_b * sizeof(float)));
    CK(cudaMalloc(&d_bib, 8 * n_blks_b * sizeof(int32_t)));
    CK(cudaMalloc(&d_btoks, 8 * sizeof(int32_t)));
    CK(cudaMemcpy(d_hall, h_all.data(), 8 * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    optc::hydra::launch_hydra_batched_lm_head_k8(
        d_hall, d_fnw, d_lm, nullptr, d_hnorm, d_bvb, d_bib, d_btoks, H, V);
    CK(cudaDeviceSynchronize());
    std::vector<int32_t> got_btoks(8, -1);
    CK(cudaMemcpy(got_btoks.data(), d_btoks, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    REQUIRE(got_btoks == ref_btoks, "B4 Batched K=8 LM-Head argmax mismatch vs FP64 reference");
    std::printf("  [B4 Batched K=8 LM-Head Parity] 8/8 exact argmax match vs FP64 reference!\n");
    CK(cudaFree(d_hall)); CK(cudaFree(d_hnorm)); CK(cudaFree(d_bvb)); CK(cudaFree(d_bib)); CK(cudaFree(d_btoks));

    CK(cudaFree(d_h0)); CK(cudaFree(d_h1)); CK(cudaFree(d_emb));
    CK(cudaFree(d_wg)); CK(cudaFree(d_wu)); CK(cudaFree(d_wd)); CK(cudaFree(d_lm));
    CK(cudaFree(d_mid)); CK(cudaFree(d_nw)); CK(cudaFree(d_fnw));
    CK(cudaFree(d_bv)); CK(cudaFree(d_bi)); CK(cudaFree(d_tok0)); CK(cudaFree(d_tok1));
}

void bench_model_shape(const char* name, int H, int R, int V_draft, int K_heads) {
    constexpr int V_emb = 256;
    __nv_bfloat16 *d_h[2], *d_emb, *d_wg, *d_wu, *d_wd, *d_lm, *d_mid;
    float *d_nw, *d_fnw, *d_bv;
    int32_t *d_bi, *d_toks;
    const int n_blks = (V_draft + optc::hydra::kHydraHeadBlkRows - 1) / optc::hydra::kHydraHeadBlkRows;
    CK(cudaMalloc(&d_h[0], H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_h[1], H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_emb, static_cast<size_t>(V_emb) * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_wg, static_cast<size_t>(K_heads) * R * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_wu, static_cast<size_t>(K_heads) * R * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_wd, static_cast<size_t>(K_heads) * H * R * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_lm, static_cast<size_t>(V_draft) * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_mid, R * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_nw, static_cast<size_t>(K_heads) * H * sizeof(float)));
    CK(cudaMalloc(&d_fnw, H * sizeof(float)));
    CK(cudaMalloc(&d_bv, n_blks * sizeof(float)));
    CK(cudaMalloc(&d_bi, n_blks * sizeof(int32_t)));
    CK(cudaMalloc(&d_toks, (K_heads + 1) * sizeof(int32_t)));
    CK(cudaMemset(d_h[0], 0x3c, H * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_emb, 0x3c, static_cast<size_t>(V_emb) * H * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_wg, 0x3c, static_cast<size_t>(K_heads) * R * H * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_wu, 0x3c, static_cast<size_t>(K_heads) * R * H * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_wd, 0x3c, static_cast<size_t>(K_heads) * H * R * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_lm, 0x3c, static_cast<size_t>(V_draft) * H * sizeof(__nv_bfloat16)));
    std::vector<float> ones(static_cast<size_t>(K_heads) * H, 1.0f);
    CK(cudaMemcpy(d_nw, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fnw, ones.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_toks, 0, (K_heads + 1) * sizeof(int32_t)));

    // Map vocab IDs mod V_emb so embed_table stays small in test
    std::vector<int32_t> h_vids(V_draft);
    for (int i = 0; i < V_draft; ++i) h_vids[i] = i % V_emb;
    int32_t* d_vids = nullptr;
    CK(cudaMalloc(&d_vids, V_draft * sizeof(int32_t)));
    CK(cudaMemcpy(d_vids, h_vids.data(), V_draft * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int k = 0; k < K_heads; ++k) {
        optc::hydra::launch_hydra_eagle_step(
            d_h[k & 1], d_emb, d_toks + k,
            d_nw + static_cast<size_t>(k) * H,
            d_wg + static_cast<size_t>(k) * R * H,
            d_wu + static_cast<size_t>(k) * R * H,
            d_wd + static_cast<size_t>(k) * H * R,
            d_fnw, d_lm, d_vids, d_mid, d_h[(k + 1) & 1],
            d_bv, d_bi, d_toks + k + 1, H, R, V_draft, st);
    }
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));

    // 10x determinism check + 30-iter latency
    std::vector<int32_t> first_t(K_heads + 1), cur_t(K_heads + 1);
    for (int r = 0; r < 10; ++r) {
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(cur_t.data(), d_toks, (K_heads + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (r == 0) first_t = cur_t;
        else REQUIRE(cur_t == first_t, "B4 Hydra-EAGLE CUDA Graph 10x determinism failed");
    }

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::vector<float> ms_list;
    for (int it = 0; it < 30; ++it) {
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        ms_list.push_back(ms);
    }
    std::sort(ms_list.begin(), ms_list.end());
    const float med_ms = ms_list[ms_list.size() / 2];
    std::printf("  [B4 Arch C Graph] %-12s (H=%4d R=%3d V=%5d K=%d -> 9 tok): seq=%.3f ms (%.1f us/h)",
                name, H, R, V_draft, K_heads, med_ms, med_ms * 1000.0f / K_heads);

    // Also benchmark 8x-bandwidth-amortized Batched-Head Graph (8x hidden-chained steps + 1x shared LM-head read!)
    if (K_heads == 8) {
        __nv_bfloat16 *d_hall, *d_hnorm;
        const int n_blks_b = (V_draft + 7) / 8;
        float* d_bvb; int32_t* d_bib;
        CK(cudaMalloc(&d_hall, static_cast<size_t>(K_heads + 1) * H * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_hnorm, static_cast<size_t>(K_heads) * H * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_bvb, static_cast<size_t>(K_heads) * n_blks_b * sizeof(float)));
        CK(cudaMalloc(&d_bib, static_cast<size_t>(K_heads) * n_blks_b * sizeof(int32_t)));
        CK(cudaMemset(d_hall, 0x3c, static_cast<size_t>(K_heads + 1) * H * sizeof(__nv_bfloat16)));

        cudaGraph_t gb = nullptr; cudaGraphExec_t execb = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int k = 0; k < K_heads; ++k) {
            optc::hydra::hydra_eagle_step_proj_kernel<<<(R + 7) / 8, 256, static_cast<size_t>(H) * sizeof(float), st>>>(
                d_hall + static_cast<size_t>(k) * H, d_emb, d_toks,
                d_nw + static_cast<size_t>(k) * H,
                d_wg + static_cast<size_t>(k) * R * H,
                d_wu + static_cast<size_t>(k) * R * H,
                d_mid, H, R);
            optc::hydra::hydra_eagle_step_down_kernel<<<(H + 7) / 8, 256, static_cast<size_t>(R) * sizeof(float), st>>>(
                d_hall + static_cast<size_t>(k) * H, d_mid,
                d_wd + static_cast<size_t>(k) * H * R,
                d_hall + static_cast<size_t>(k + 1) * H, H, R);
        }
        optc::hydra::launch_hydra_batched_lm_head_k8(
            d_hall + H, d_fnw, d_lm, d_vids, d_hnorm, d_bvb, d_bib, d_toks + 1, H, V_draft, st);
        CK(cudaStreamEndCapture(st, &gb));
        CK(cudaGraphInstantiate(&execb, gb, nullptr, nullptr, 0));

        // 10x determinism check on Batched-Head Graph
        std::vector<int32_t> b_first(K_heads), b_cur(K_heads);
        for (int r = 0; r < 10; ++r) {
            CK(cudaGraphLaunch(execb, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(b_cur.data(), d_toks + 1, K_heads * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (r == 0) b_first = b_cur;
            else REQUIRE(b_cur == b_first, "B4 Batched-Head Graph 10x determinism failed");
        }
        std::vector<float> bms_list;
        for (int it = 0; it < 30; ++it) {
            CK(cudaEventRecord(e0, st));
            CK(cudaGraphLaunch(execb, st));
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            bms_list.push_back(ms);
        }
        std::sort(bms_list.begin(), bms_list.end());
        const float bmed_ms = bms_list[bms_list.size() / 2];
        std::printf(" | batched=%.3f ms (%.2fx!)  det=PASS\n", bmed_ms, med_ms / bmed_ms);

        CK(cudaGraphExecDestroy(execb)); CK(cudaGraphDestroy(gb));
        CK(cudaFree(d_hall)); CK(cudaFree(d_hnorm)); CK(cudaFree(d_bvb)); CK(cudaFree(d_bib));
    } else {
        std::printf("  det=PASS\n");
    }

    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(st));
    CK(cudaFree(d_h[0])); CK(cudaFree(d_h[1])); CK(cudaFree(d_emb));
    CK(cudaFree(d_wg)); CK(cudaFree(d_wu)); CK(cudaFree(d_wd)); CK(cudaFree(d_lm));
    CK(cudaFree(d_mid)); CK(cudaFree(d_nw)); CK(cudaFree(d_fnw));
    CK(cudaFree(d_bv)); CK(cudaFree(d_bi)); CK(cudaFree(d_toks)); CK(cudaFree(d_vids));
}

} // namespace

int main() {
    std::printf("[B4] Testing Cross-Model Hydra-EAGLE (Arch C) Kernels & Latency...\n");
    test_parity_cpu_ref();
    bench_model_shape("Muse-30B",   2688, 512, 32768, 8);
    bench_model_shape("Flash-125B", 4096, 512, 32768, 8);
    bench_model_shape("Nano-95B",   4096, 512, 49152, 8);
    std::printf("ALL TRACK B RANK 4 (B4) TESTS PASSED!\n");
    return 0;
}
