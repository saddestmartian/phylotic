// Wave Z5 Stream Z5-C: VSM-Targeted Qwen4 Ops Verification & Paired Cold-L2 Microbench
// Covers ALL 3 kernel families:
//   1) VSM #2: `indexer_topk` (`kernels/qwen4_exact_ops.cuh`) — FP32 & FP16 exact set parity,
//      tie-breaking & adversarial all-equal tests, 10x CUDA Graph diff_bits==0, paired Cold-L2
//      across 2K / 64K (17,408) / 256K (65,536) / 1M (262,144) for T=1 and T=16.
//   2) VSM #4: FP8 Hyper-Connections Prefill (`kernels/hc_prefill_fp8_s3.cuh`, T=64/2048/4096)
//      & Decode (`kernels/hc_dec_u1.cuh`, T=1/8/16, 81-layer rotating Cold-L2).
//   3) VSM #8: GDN `st2_scan` DV=16 2-CTA/SM (`kernels/gdn_step_fused.cuh`, T=2048/4096)
//      & PDL `T=1` GDN Decode (`S_live LDG.256` before `pdl_wait()`, 30-layer rotating Cold-L2).
//
// Build (sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas=-v \
//     -Xcompiler "/MT /EHsc /utf-8 /bigobj" -Iinclude -Ikernels \
//     tests/test_qwen4_wave_z5_ops.cu -o build/test_qwen4_wave_z5_ops.exe

#include "hc_dec_u1.cuh"
#include "gdn_step_fused.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace optc::kernels;

#define CK(call)                                                                             \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(err__));                                         \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

namespace {

static uint32_t lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }
static float rf(uint32_t& s, float lo = -1.0f, float hi = 1.0f) {
    return lo + (hi - lo) * (static_cast<float>(lcg(s) & 0xFFFFFFu) / 16777216.0f);
}

static __global__ void l2_flush_kernel(uint32_t* __restrict__ buf, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n; i += stride) {
        acc ^= buf[i];
        buf[i] = acc + 1u;
    }
    if (acc == 0xDEADBEEFu) buf[0] = acc;
}

struct L2Flusher {
    uint32_t* d_buf = nullptr;
    size_t n = 0;
    explicit L2Flusher(size_t bytes = 192ULL * 1024ULL * 1024ULL) {
        n = bytes / sizeof(uint32_t);
        CK(cudaMalloc(&d_buf, n * sizeof(uint32_t)));
        CK(cudaMemset(d_buf, 0x5A, n * sizeof(uint32_t)));
    }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
    void flush(cudaStream_t st) const {
        l2_flush_kernel<<<340, 256, 0, st>>>(d_buf, n);
    }
};

static double cosine_sim_f32(const float* a, const float* b, size_t n, double* max_abs = nullptr) {
    double dot = 0.0, na = 0.0, nb = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
        ma = std::max(ma, std::fabs(x - y));
    }
    if (max_abs) *max_abs = ma;
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

static double cosine_sim_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n,
                              double* max_abs = nullptr, size_t* diff_bits = nullptr) {
    double dot = 0.0, na = 0.0, nb = 0.0, ma = 0.0;
    size_t db = 0;
    for (size_t i = 0; i < n; ++i) {
        uint16_t ua, ub;
        std::memcpy(&ua, a + i, 2);
        std::memcpy(&ub, b + i, 2);
        if (ua != ub) ++db;
        const double x = __bfloat162float(a[i]);
        const double y = __bfloat162float(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
        ma = std::max(ma, std::fabs(x - y));
    }
    if (max_abs) *max_abs = ma;
    if (diff_bits) *diff_bits = db;
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

template <typename Fn>
static float bench_cold_us(L2Flusher& flusher, cudaStream_t st, Fn&& fn, int warm = 4, int reps = 16) {
    for (int i = 0; i < warm; ++i) {
        flusher.flush(st);
        fn();
    }
    CK(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::vector<float> samples;
    samples.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        flusher.flush(st);
        CK(cudaEventRecord(e0, st));
        fn();
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        samples.push_back(ms * 1000.0f);
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

// Paired Cold-L2 CTL1 -> CAND -> CTL2 benchmark returning {ctl_avg_us, cand_us, delta_pct}
struct PairedResult {
    float ctl1_us;
    float cand_us;
    float ctl2_us;
    float ctl_avg_us;
    float speedup_pct;
};

template <typename CtlFn, typename CandFn>
static PairedResult bench_paired_cold(
    L2Flusher& flusher, cudaStream_t st, CtlFn&& ctl_fn, CandFn&& cand_fn, int warm = 3, int reps = 12
) {
    const float c1 = bench_cold_us(flusher, st, ctl_fn, warm, reps);
    const float ca = bench_cold_us(flusher, st, cand_fn, warm, reps);
    const float c2 = bench_cold_us(flusher, st, ctl_fn, warm, reps);
    const float avg = 0.5f * (c1 + c2);
    const float pct = (avg > 0.0f) ? ((avg - ca) / avg * 100.0f) : 0.0f;
    return {c1, ca, c2, avg, pct};
}

// Lightweight producer kernel with PDL trigger to benchmark realistic T=1 GDN PDL overlap
static __global__ void __launch_bounds__(128, 6)
dummy_gdn_conv_producer_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    __nv_bfloat16* __restrict__ V,
    int Hk, int Hv, bool trigger_pdl
) {
    const int h = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int n_qkv = 2 * Hk + Hv;
    if (h >= n_qkv) return;
    const size_t off = static_cast<size_t>(h) * 128 + tid;
    const float x = __bfloat162float(__ldg(src + off));
    const float y = x / (1.0f + __expf(-x));
    const __nv_bfloat16 yb = __float2bfloat16(y);
    if (h < Hk) Q[static_cast<size_t>(h) * 128 + tid] = yb;
    else if (h < 2 * Hk) K[static_cast<size_t>(h - Hk) * 128 + tid] = yb;
    else V[static_cast<size_t>(h - 2 * Hk) * 128 + tid] = yb;
    if (trigger_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
}

// ============================================================================
// FAMILY 1: VSM #2 — `indexer_topk` (FP32 & FP16)
// ============================================================================
static bool test_family1_indexer_topk(L2Flusher& flusher, cudaStream_t st) {
    std::printf("\n====================================================================\n");
    std::printf("[FAMILY 1] VSM #2: indexer_topk (FP32 & FP16) Parity + Determinism + Cold-L2\n");
    std::printf("====================================================================\n");

    const int B = 512;
    const int max_T = 16;
    const int max_nb = 262144; // 1M context!
    float* d_scores_f32 = nullptr;
    __half* d_scores_f16 = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_ref = nullptr;
    int32_t* d_cand = nullptr;
    CK(cudaMalloc(&d_scores_f32, static_cast<size_t>(max_T) * max_nb * sizeof(float)));
    CK(cudaMalloc(&d_scores_f16, static_cast<size_t>(max_T) * max_nb * sizeof(__half)));
    CK(cudaMalloc(&d_pos, max_T * sizeof(int32_t)));
    CK(cudaMalloc(&d_ref, static_cast<size_t>(max_T) * B * sizeof(int32_t)));
    CK(cudaMalloc(&d_cand, static_cast<size_t>(max_T) * B * sizeof(int32_t)));

    QsaTopkSplitKWorkspace ws{};
    ws.max_T = max_T;
    ws.max_splits = 64;
    CK(cudaMalloc(&ws.d_hist, static_cast<size_t>(max_T) * 2048 * sizeof(uint32_t)));
    CK(cudaMalloc(&ws.d_state, static_cast<size_t>(max_T) * 8 * sizeof(uint32_t)));
    CK(cudaMalloc(&ws.d_split_cnt, static_cast<size_t>(max_T) * ws.max_splits * 2 * sizeof(uint32_t)));
    CK(cudaMalloc(&ws.d_cand_gt, static_cast<size_t>(max_T) * ws.max_splits * 512 * sizeof(int32_t)));
    CK(cudaMalloc(&ws.d_cand_eq, static_cast<size_t>(max_T) * ws.max_splits * 512 * sizeof(int32_t)));

    struct Case { int T; int nb; int dist; const char* name; };
    std::vector<Case> cases = {
        {1,  512,    0, "T=1 nb=512 (trivial)"},
        {1,  2048,   0, "T=1 nb=2048 (8K)"},
        {1,  16384,  0, "T=1 nb=16384 (64K)"},
        {1,  17408,  0, "T=1 nb=17408 (68K Qwen4 cap)"},
        {1,  17405,  0, "T=1 nb=17405 (unaligned odd)"},
        {1,  17408,  1, "T=1 nb=17408 (heavy ties)"},
        {1,  17408,  2, "T=1 nb=17408 (adversarial all-equal >2048)"},
        {1,  65536,  0, "T=1 nb=65536 (256K)"},
        {1,  262144, 0, "T=1 nb=262144 (1M)"},
        {16, 2048,   0, "T=16 nb=2048 (DMTP 8K)"},
        {16, 17408,  0, "T=16 nb=17408 (DMTP 64K)"},
        {16, 17408,  1, "T=16 nb=17408 (DMTP heavy ties)"},
        {16, 17408,  2, "T=16 nb=17408 (DMTP all-equal)"},
        {16, 65536,  0, "T=16 nb=65536 (DMTP 256K)"},
        {16, 262144, 0, "T=16 nb=262144 (DMTP 1M)"},
    };

    bool all_ok = true;
    uint32_t seed = 0x5A5A1234u;
    for (const auto& c : cases) {
        std::vector<float> h_f32(static_cast<size_t>(c.T) * c.nb);
        std::vector<__half> h_f16(static_cast<size_t>(c.T) * c.nb);
        std::vector<int32_t> h_pos(c.T);
        for (int t = 0; t < c.T; ++t) {
            h_pos[t] = (c.nb - 1) * 4 + 3;
            for (int b = 0; b < c.nb; ++b) {
                float v = 0.0f;
                if (c.dist == 0) {
                    // Realistic sparse ReLU indexer scores
                    float r = rf(seed, 0.0f, 1.0f);
                    v = (r < 0.35f) ? 0.0f : (r * r * 12.0f);
                } else if (c.dist == 1) {
                    // Heavy ties (quantized to 16 levels)
                    v = static_cast<float>(lcg(seed) & 15u) * 0.5f;
                } else {
                    // Adversarial all-equal (>2048 ties in same bin!)
                    v = 1.25f;
                }
                h_f32[static_cast<size_t>(t) * c.nb + b] = v;
                h_f16[static_cast<size_t>(t) * c.nb + b] = __float2half_rn(v);
            }
        }
        CK(cudaMemcpyAsync(d_scores_f32, h_f32.data(), h_f32.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_scores_f16, h_f16.data(), h_f16.size() * sizeof(__half), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

        // 1a) FP32 Reference via canonical exact kernel
        qsa_indexer_topk_blocks_kernel<false><<<c.T, 256, 0, st>>>(d_scores_f32, d_pos, d_ref, c.T, c.nb, B);
        std::vector<int32_t> h_ref(static_cast<size_t>(c.T) * B);
        std::vector<int32_t> h_cand(static_cast<size_t>(c.T) * B);
        CK(cudaMemcpyAsync(h_ref.data(), d_ref, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int t = 0; t < c.T; ++t) {
            std::sort(h_ref.begin() + t * B, h_ref.begin() + (t + 1) * B);
        }

        const int f32_modes[3] = {1, 2, 3};
        for (int m : f32_modes) {
            CK(cudaMemsetAsync(d_cand, 0xFF, h_cand.size() * sizeof(int32_t), st));
            launch_qsa_indexer_topk_blocks_impl(
                d_scores_f32, d_pos, d_cand, c.T, c.nb, B, st, &ws, false, false, 1, m);
            CK(cudaMemcpyAsync(h_cand.data(), d_cand, h_cand.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            for (int t = 0; t < c.T; ++t) {
                std::sort(h_cand.begin() + t * B, h_cand.begin() + (t + 1) * B);
            }
            int mismatches = 0;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                if (h_ref[i] != h_cand[i]) ++mismatches;
            }
            if (mismatches != 0) {
                std::printf("  [FAIL] FP32 %s mode=%d mismatches=%d/%zu\n", c.name, m, mismatches, h_ref.size());
                all_ok = false;
            }
        }

        // 1b) FP16 Reference via baseline (z5=0) vs z5=1,2
        launch_qsa_indexer_topk_blocks_fp16_2pass_impl(
            d_scores_f16, d_pos, d_ref, c.T, c.nb, B, st, true, 1, 1, 1, 0);
        CK(cudaMemcpyAsync(h_ref.data(), d_ref, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int t = 0; t < c.T; ++t) {
            std::sort(h_ref.begin() + t * B, h_ref.begin() + (t + 1) * B);
        }

        for (int m : {1, 2}) {
            CK(cudaMemsetAsync(d_cand, 0xFF, h_cand.size() * sizeof(int32_t), st));
            launch_qsa_indexer_topk_blocks_fp16_2pass_impl(
                d_scores_f16, d_pos, d_cand, c.T, c.nb, B, st, true, 1, 1, 1, m);
            CK(cudaMemcpyAsync(h_cand.data(), d_cand, h_cand.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            int mismatches = 0;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                if (h_ref[i] != h_cand[i]) ++mismatches;
            }
            if (mismatches != 0) {
                std::printf("  [FAIL] FP16 %s mode=%d mismatches=%d/%zu\n", c.name, m, mismatches, h_ref.size());
                all_ok = false;
            }
        }
    }
    std::printf("  [PARITY] All 15 FP32+FP16 cases (incl. heavy ties, odd nb, all-equal >2048): %s\n",
                all_ok ? "PASS (100% exact set + lowest-id tie-break)" : "FAIL");

    // 10x CUDA Graph determinism test (T=1 nb=17408 FP32 + T=16 nb=17408 FP16)
    {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_qsa_indexer_topk_blocks_impl(d_scores_f32, d_pos, d_ref, 1, 17408, B, st, &ws, false, false, 1, 1);
        launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores_f16, d_pos, d_cand, 16, 17408, B, st, true, 1, 1, 1, 1);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
        std::vector<int32_t> g0_a(B), g0_b(16 * B), gi_a(B), gi_b(16 * B);
        size_t diff_bits = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            if (r == 0) {
                CK(cudaMemcpy(g0_a.data(), d_ref, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(g0_b.data(), d_cand, 16 * B * sizeof(int32_t), cudaMemcpyDeviceToHost));
            } else {
                CK(cudaMemcpy(gi_a.data(), d_ref, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(gi_b.data(), d_cand, 16 * B * sizeof(int32_t), cudaMemcpyDeviceToHost));
                for (int i = 0; i < B; ++i) if (g0_a[i] != gi_a[i]) ++diff_bits;
                for (int i = 0; i < 16 * B; ++i) if (g0_b[i] != gi_b[i]) ++diff_bits;
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(gr));
        std::printf("  [GRAPH 10x] diff_bits = %zu -> %s\n", diff_bits, diff_bits == 0 ? "PASS" : "FAIL");
        if (diff_bits != 0) all_ok = false;
    }

    // Paired Cold-L2 Microbench (10 QSA layers total in us/step!)
    const int bench_nbs[4] = {2048, 17408, 65536, 262144};
    const char* bench_lbls[4] = {"8K (2048)", "64K (17408)", "256K (65536)", "1M (262144)"};

    std::printf("\n  --- FP32 T=1 Paired Cold-L2 Graph (10 QSA layers, us/tok) ---\n");
    for (int bi = 0; bi < 4; ++bi) {
        const int nb = bench_nbs[bi];
        int32_t pos0 = (nb - 1) * 4 + 3;
        CK(cudaMemcpy(d_pos, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice));
        auto bench_10l_graph = [&](int z5_m) -> float {
            cudaGraph_t gr = nullptr; cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (int l = 0; l < 10; ++l)
                launch_qsa_indexer_topk_blocks_impl(d_scores_f32, d_pos, (z5_m == 0) ? d_ref : d_cand, 1, nb, B, st, &ws, false, false, 1, z5_m);
            CK(cudaStreamEndCapture(st, &gr));
            CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
            float us = bench_cold_us(flusher, st, [&]() { CK(cudaGraphLaunch(exec, st)); }, 3, 12);
            CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(gr));
            return us;
        };
        float ctl1 = bench_10l_graph(0);
        float aut  = bench_10l_graph(1);
        float ctl2 = bench_10l_graph(0);
        float cavg = 0.5f * (ctl1 + ctl2);
        std::printf("  FP32 T=1 %-13s | CTL1=%.1f AUTO=%.1f CTL2=%.1f (%.1f -> %.1f us, %+.1f%%)\n",
                    bench_lbls[bi], ctl1, aut, ctl2, cavg, aut, (cavg - aut) / cavg * 100.0f);
    }

    std::printf("\n  --- FP16 T=16 Paired Cold-L2 Graph (10 QSA layers, us/round) ---\n");
    for (int bi = 0; bi < 4; ++bi) {
        const int nb = bench_nbs[bi];
        std::vector<int32_t> hp(16, (nb - 1) * 4 + 3);
        CK(cudaMemcpy(d_pos, hp.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
        auto bench_10l_f16 = [&](int z5_m) -> float {
            cudaGraph_t gr = nullptr; cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (int l = 0; l < 10; ++l)
                launch_qsa_indexer_topk_blocks_fp16_2pass_impl(d_scores_f16, d_pos, (z5_m == 0) ? d_ref : d_cand, 16, nb, B, st, true, 1, 1, 1, z5_m);
            CK(cudaStreamEndCapture(st, &gr));
            CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
            float us = bench_cold_us(flusher, st, [&]() { CK(cudaGraphLaunch(exec, st)); }, 3, 12);
            CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(gr));
            return us;
        };
        float ctl1 = bench_10l_f16(0);
        float aut  = bench_10l_f16(1);
        float f1p  = bench_10l_f16(2);
        float ctl2 = bench_10l_f16(0);
        float cavg = 0.5f * (ctl1 + ctl2);
        std::printf("  FP16 T=16 %-12s | CTL1=%.1f AUTO=%.1f CTL2=%.1f (%.1f -> %.1f us, %+.1f%%) | 1pass512=%.1f (%+.1f%%)\n",
                    bench_lbls[bi], ctl1, aut, ctl2, cavg, aut, (cavg - aut) / cavg * 100.0f,
                    f1p, (cavg - f1p) / cavg * 100.0f);
    }

    CK(cudaFree(d_scores_f32));
    CK(cudaFree(d_scores_f16));
    CK(cudaFree(d_pos));
    CK(cudaFree(d_ref));
    CK(cudaFree(d_cand));
    CK(cudaFree(ws.d_hist));
    CK(cudaFree(ws.d_state));
    CK(cudaFree(ws.d_split_cnt));
    CK(cudaFree(ws.d_cand_gt));
    CK(cudaFree(ws.d_cand_eq));
    return all_ok;
}

// ============================================================================
// FAMILY 2A: VSM #4 — FP8 HC Prefill (`hc_prefill_fp8_s3.cuh`, T=64/2048/4096)
// ============================================================================
static bool test_family2a_hc_prefill(L2Flusher& flusher, cudaStream_t st) {
    std::printf("\n====================================================================\n");
    std::printf("[FAMILY 2A] VSM #4: FP8 HC Prefill (`hc_prefill_fp8_s3.cuh`) Parity + Cold-L2\n");
    std::printf("====================================================================\n");

    const int H = 2048, H4 = 8192, R = 256;
    const int max_T = 4096;
    __nv_bfloat16 *d_X0 = nullptr, *d_X_ref = nullptr, *d_X_cand = nullptr, *d_br = nullptr, *d_Winj = nullptr;
    __nv_bfloat16 *d_part = nullptr;
    float *d_beta = nullptr, *d_gamma = nullptr, *d_Wdsc = nullptr, *d_inj_part = nullptr;
    float *d_ir_ref = nullptr, *d_ir_cand = nullptr, *d_Msc_ref = nullptr, *d_Msc_cand = nullptr;
    float *d_inj_ref = nullptr, *d_inj_cand = nullptr;
    uint8_t *d_Wdfp8 = nullptr, *d_Mfp8_ref = nullptr, *d_Mfp8_cand = nullptr;
    uint32_t *d_sk = nullptr;

    CK(cudaMalloc(&d_X0,      static_cast<size_t>(max_T) * H4 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_X_ref,   static_cast<size_t>(max_T) * H4 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_X_cand,  static_cast<size_t>(max_T) * H4 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_br,      static_cast<size_t>(max_T) * H  * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Winj,    static_cast<size_t>(4)     * H4 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_part,    static_cast<size_t>(4) * max_T * R * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_beta,    static_cast<size_t>(max_T) * 4 * sizeof(float)));
    CK(cudaMalloc(&d_gamma,   static_cast<size_t>(H4) * sizeof(float)));
    CK(cudaMalloc(&d_Wdsc,    static_cast<size_t>(R)  * sizeof(float)));
    CK(cudaMalloc(&d_inj_part, static_cast<size_t>(4) * max_T * 4 * sizeof(float)));
    CK(cudaMalloc(&d_ir_ref,  static_cast<size_t>(max_T) * 4 * sizeof(float)));
    CK(cudaMalloc(&d_ir_cand, static_cast<size_t>(max_T) * 4 * sizeof(float)));
    CK(cudaMalloc(&d_Msc_ref, static_cast<size_t>(max_T) * sizeof(float)));
    CK(cudaMalloc(&d_Msc_cand, static_cast<size_t>(max_T) * sizeof(float)));
    CK(cudaMalloc(&d_inj_ref, static_cast<size_t>(max_T) * 4 * sizeof(float)));
    CK(cudaMalloc(&d_inj_cand, static_cast<size_t>(max_T) * 4 * sizeof(float)));
    CK(cudaMalloc(&d_Wdfp8,   static_cast<size_t>(R) * H4 * sizeof(uint8_t)));
    CK(cudaMalloc(&d_Mfp8_ref, static_cast<size_t>(max_T) * R * sizeof(uint8_t)));
    CK(cudaMalloc(&d_Mfp8_cand, static_cast<size_t>(max_T) * R * sizeof(uint8_t)));
    CK(cudaMalloc(&d_sk,      128 * sizeof(uint32_t)));
    CK(cudaMemset(d_sk, 0, 128 * sizeof(uint32_t)));

    uint32_t seed = 0x11223344u;
    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(max_T) * H4);
    std::vector<__nv_bfloat16> h_br(static_cast<size_t>(max_T) * H);
    std::vector<__nv_bfloat16> h_Winj(4 * H4);
    std::vector<float> h_beta(max_T * 4), h_gamma(H4), h_Wdsc(R);
    std::vector<uint8_t> h_Wdfp8(R * H4);
    for (auto& v : h_X) v = __float2bfloat16(rf(seed, -0.5f, 0.5f));
    for (auto& v : h_br) v = __float2bfloat16(rf(seed, -0.3f, 0.3f));
    for (auto& v : h_Winj) v = __float2bfloat16(rf(seed, -0.05f, 0.05f));
    for (auto& v : h_beta) v = rf(seed, -1.0f, 1.0f);
    for (auto& v : h_gamma) v = rf(seed, 0.5f, 1.5f);
    for (auto& v : h_Wdsc) v = rf(seed, 0.01f, 0.05f);
    for (auto& v : h_Wdfp8) v = static_cast<uint8_t>(__nv_cvt_float_to_fp8(rf(seed, -1.5f, 1.5f), __NV_SATFINITE, __NV_E4M3));

    CK(cudaMemcpy(d_X0, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_br, h_br.data(), h_br.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Winj, h_Winj.data(), h_Winj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Wdsc, h_Wdsc.data(), h_Wdsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Wdfp8, h_Wdfp8.data(), h_Wdfp8.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));

    bool all_ok = true;
    const int T_list[3] = {64, 2048, 4096};
    for (int T : T_list) {
        CK(cudaMemcpy(d_X_ref, d_X0, static_cast<size_t>(T) * H4 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_X_cand, d_X0, static_cast<size_t>(T) * H4 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));

        // CTL: archived Wave Y2 2-CTA/SM (`y2_override = 2`)
        launch_hc_wb_down_inj_fp8_y2_bm32<true, true, true>(
            d_X_ref, d_br, d_beta, d_gamma, d_Wdfp8, d_Wdsc, d_Winj,
            d_part, d_inj_part, d_ir_ref, d_Mfp8_ref, d_Msc_ref, d_inj_ref, d_sk, T, H, st, 1e-6f, 2);
        // CAND: Wave Z5 3-CTA/SM BN=128 (`y2_override = 1`)
        launch_hc_wb_down_inj_fp8_y2_bm32<true, true, true>(
            d_X_cand, d_br, d_beta, d_gamma, d_Wdfp8, d_Wdsc, d_Winj,
            d_part, d_inj_part, d_ir_cand, d_Mfp8_cand, d_Msc_cand, d_inj_cand, d_sk, T, H, st, 1e-6f, 1);
        CK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> hx_r(static_cast<size_t>(T) * H4), hx_c(static_cast<size_t>(T) * H4);
        std::vector<float> hir_r(T * 4), hir_c(T * 4), hinj_r(T * 4), hinj_c(T * 4), hmsc_r(T), hmsc_c(T);
        std::vector<uint8_t> hmf_r(static_cast<size_t>(T) * R), hmf_c(static_cast<size_t>(T) * R);
        CK(cudaMemcpy(hx_r.data(), d_X_ref, hx_r.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hx_c.data(), d_X_cand, hx_c.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hir_r.data(), d_ir_ref, hir_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hir_c.data(), d_ir_cand, hir_c.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hinj_r.data(), d_inj_ref, hinj_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hinj_c.data(), d_inj_cand, hinj_c.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hmsc_r.data(), d_Msc_ref, hmsc_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hmsc_c.data(), d_Msc_cand, hmsc_c.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hmf_r.data(), d_Mfp8_ref, hmf_r.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hmf_c.data(), d_Mfp8_cand, hmf_c.size(), cudaMemcpyDeviceToHost));

        size_t x_db = 0;
        double x_cos = cosine_sim_bf16(hx_r.data(), hx_c.data(), hx_r.size(), nullptr, &x_db);
        double ir_cos = cosine_sim_f32(hir_r.data(), hir_c.data(), hir_r.size());
        double inj_cos = cosine_sim_f32(hinj_r.data(), hinj_c.data(), hinj_r.size());
        std::vector<float> mf_r_f(hmf_r.size()), mf_c_f(hmf_c.size());
        for (size_t i = 0; i < hmf_r.size(); ++i) {
            int tk = static_cast<int>(i / R);
            mf_r_f[i] = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(hmf_r[i])) * hmsc_r[tk];
            mf_c_f[i] = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3&>(hmf_c[i])) * hmsc_c[tk];
        }
        double m_cos = cosine_sim_f32(mf_r_f.data(), mf_c_f.data(), mf_r_f.size());
        const bool ok = (x_db == 0) && (ir_cos >= 0.99999) && (inj_cos >= 0.99999) && (m_cos >= 0.99998);
        std::printf("  [PARITY] T=%-4d | X_diff=%zu (cos=%.7f) inv_rms=%.7f inj=%.7f M_deq=%.7f -> %s\n",
                    T, x_db, x_cos, ir_cos, inj_cos, m_cos, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;

        // Paired Cold-L2 Microbench
        auto run_ctl = [&]() {
            launch_hc_wb_down_inj_fp8_y2_bm32<true, true, true>(
                d_X_ref, d_br, d_beta, d_gamma, d_Wdfp8, d_Wdsc, d_Winj,
                d_part, d_inj_part, d_ir_ref, d_Mfp8_ref, d_Msc_ref, d_inj_ref, d_sk, T, H, st, 1e-6f, 2);
        };
        auto run_cand = [&]() {
            launch_hc_wb_down_inj_fp8_y2_bm32<true, true, true>(
                d_X_cand, d_br, d_beta, d_gamma, d_Wdfp8, d_Wdsc, d_Winj,
                d_part, d_inj_part, d_ir_cand, d_Mfp8_cand, d_Msc_cand, d_inj_cand, d_sk, T, H, st, 1e-6f, 1);
        };
        auto p = bench_paired_cold(flusher, st, run_ctl, run_cand, 3, 12);
        std::printf("  [COLD-L2] T=%-4d | CTL1=%.1f Z5=%.1f CTL2=%.1f (%.1f -> %.1f us, %+.1f%%)\n",
                    T, p.ctl1_us, p.cand_us, p.ctl2_us, p.ctl_avg_us, p.cand_us, p.speedup_pct);
    }

    // 10x CUDA Graph determinism (T=2048)
    {
        const int T = 2048;
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_hc_wb_down_inj_fp8_y2_bm32<false, true, true>(
            d_X0, nullptr, nullptr, d_gamma, d_Wdfp8, d_Wdsc, d_Winj,
            d_part, d_inj_part, d_ir_cand, d_Mfp8_cand, d_Msc_cand, d_inj_cand, d_sk, T, H, st, 1e-6f, 1);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
        std::vector<uint8_t> g0(T * R), gi(T * R);
        size_t diff_bits = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            if (r == 0) CK(cudaMemcpy(g0.data(), d_Mfp8_cand, g0.size(), cudaMemcpyDeviceToHost));
            else {
                CK(cudaMemcpy(gi.data(), d_Mfp8_cand, gi.size(), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < g0.size(); ++i) if (g0[i] != gi[i]) ++diff_bits;
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(gr));
        std::printf("  [GRAPH 10x] T=2048 diff_bits = %zu -> %s\n", diff_bits, diff_bits == 0 ? "PASS" : "FAIL");
        if (diff_bits != 0) all_ok = false;
    }

    CK(cudaFree(d_X0)); CK(cudaFree(d_X_ref)); CK(cudaFree(d_X_cand)); CK(cudaFree(d_br)); CK(cudaFree(d_Winj));
    CK(cudaFree(d_part)); CK(cudaFree(d_beta)); CK(cudaFree(d_gamma)); CK(cudaFree(d_Wdsc)); CK(cudaFree(d_inj_part));
    CK(cudaFree(d_ir_ref)); CK(cudaFree(d_ir_cand)); CK(cudaFree(d_Msc_ref)); CK(cudaFree(d_Msc_cand));
    CK(cudaFree(d_inj_ref)); CK(cudaFree(d_inj_cand)); CK(cudaFree(d_Wdfp8));
    CK(cudaFree(d_Mfp8_ref)); CK(cudaFree(d_Mfp8_cand)); CK(cudaFree(d_sk));
    return all_ok;
}

// ============================================================================
// FAMILY 2B: VSM #4 — FP8 HC Decode (`hc_dec_u1.cuh`, T=1, 8, 16; 81 rotating layers!)
// ============================================================================
static bool test_family2b_hc_decode(L2Flusher& flusher, cudaStream_t st) {
    std::printf("\n====================================================================\n");
    std::printf("[FAMILY 2B] VSM #4: FP8 HC Decode (`hc_dec_u1.cuh`, 81-Layer Cold-L2) T=1/8/16\n");
    std::printf("====================================================================\n");

    const int H = 2048, H4 = 8192, R = 256, max_T = 16;
    const int NL = 81; // Exact Qwen4 HC mixer count (348 MB weights >> 96 MB L2!)

    // Allocate 81 distinct cold weight layers
    uint8_t *d_Wd_all = nullptr, *d_Wu_all = nullptr;
    float *d_Wdsc_all = nullptr, *d_Wusc_all = nullptr, *d_gam_all = nullptr;
    __nv_bfloat16 *d_Winj_all = nullptr;
    CK(cudaMalloc(&d_Wd_all,   static_cast<size_t>(NL) * R * H4));
    CK(cudaMalloc(&d_Wu_all,   static_cast<size_t>(NL) * H4 * R));
    CK(cudaMalloc(&d_Wdsc_all, static_cast<size_t>(NL) * R * sizeof(float)));
    CK(cudaMalloc(&d_Wusc_all, static_cast<size_t>(NL) * H4 * sizeof(float)));
    CK(cudaMalloc(&d_gam_all,  static_cast<size_t>(NL) * H4 * sizeof(float)));
    CK(cudaMalloc(&d_Winj_all, static_cast<size_t>(NL) * 4 * H4 * sizeof(__nv_bfloat16)));

    // Populate layer 0 with realistic values & replicate across NL layers with slight variation
    uint32_t seed = 0xCAFE5566u;
    std::vector<uint8_t> h_wd(R * H4), h_wu(H4 * R);
    std::vector<float> h_wdsc(R), h_wusc(H4), h_gam(H4);
    std::vector<__nv_bfloat16> h_winj(4 * H4);
    for (auto& v : h_wd) v = static_cast<uint8_t>(__nv_cvt_float_to_fp8(rf(seed, -1.5f, 1.5f), __NV_SATFINITE, __NV_E4M3));
    for (auto& v : h_wu) v = static_cast<uint8_t>(__nv_cvt_float_to_fp8(rf(seed, -1.5f, 1.5f), __NV_SATFINITE, __NV_E4M3));
    for (auto& v : h_wdsc) v = rf(seed, 0.01f, 0.04f);
    for (auto& v : h_wusc) v = rf(seed, 0.01f, 0.04f);
    for (auto& v : h_gam)  v = rf(seed, 0.5f, 1.5f);
    for (auto& v : h_winj) v = __float2bfloat16(rf(seed, -0.05f, 0.05f));

    for (int l = 0; l < NL; ++l) {
        CK(cudaMemcpy(d_Wd_all + static_cast<size_t>(l) * R * H4, h_wd.data(), h_wd.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Wu_all + static_cast<size_t>(l) * H4 * R, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Wdsc_all + static_cast<size_t>(l) * R, h_wdsc.data(), h_wdsc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Wusc_all + static_cast<size_t>(l) * H4, h_wusc.data(), h_wusc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gam_all + static_cast<size_t>(l) * H4, h_gam.data(), h_gam.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Winj_all + static_cast<size_t>(l) * 4 * H4, h_winj.data(), h_winj.size() * 2, cudaMemcpyHostToDevice));
    }

    __nv_bfloat16 *d_X0 = nullptr, *d_X_ref = nullptr, *d_X_cand = nullptr, *d_bo = nullptr;
    __nv_bfloat16 *d_Xnorm = nullptr, *d_Mdown = nullptr, *d_Y_ref = nullptr, *d_Y_cand = nullptr;
    float *d_pinj = nullptr, *d_inj_ref = nullptr, *d_inj_cand = nullptr, *d_part = nullptr;
    uint32_t *d_sk = nullptr;
    CK(cudaMalloc(&d_X0,       static_cast<size_t>(max_T) * H4 * 2));
    CK(cudaMalloc(&d_X_ref,    static_cast<size_t>(max_T) * H4 * 2));
    CK(cudaMalloc(&d_X_cand,   static_cast<size_t>(max_T) * H4 * 2));
    CK(cudaMalloc(&d_bo,       static_cast<size_t>(max_T) * H  * 2));
    CK(cudaMalloc(&d_Xnorm,    static_cast<size_t>(max_T) * H4 * 2));
    CK(cudaMalloc(&d_Mdown,    static_cast<size_t>(max_T) * R  * 2));
    CK(cudaMalloc(&d_Y_ref,    static_cast<size_t>(max_T) * H  * 2));
    CK(cudaMalloc(&d_Y_cand,   static_cast<size_t>(max_T) * H  * 2));
    CK(cudaMalloc(&d_pinj,     static_cast<size_t>(max_T) * 4 * 4));
    CK(cudaMalloc(&d_inj_ref,  static_cast<size_t>(max_T) * 4 * 4));
    CK(cudaMalloc(&d_inj_cand, static_cast<size_t>(max_T) * 4 * 4));
    CK(cudaMalloc(&d_part,     static_cast<size_t>(max_T) * 16384));
    CK(cudaMalloc(&d_sk,       32 * sizeof(uint32_t)));
    CK(cudaMemset(d_sk, 0, 32 * sizeof(uint32_t)));

    std::vector<__nv_bfloat16> h_X(max_T * H4), h_bo(max_T * H);
    std::vector<float> h_pinj(max_T * 4);
    for (auto& v : h_X) v = __float2bfloat16(rf(seed, -0.5f, 0.5f));
    for (auto& v : h_bo) v = __float2bfloat16(rf(seed, -0.25f, 0.25f));
    for (auto& v : h_pinj) v = rf(seed, -1.0f, 1.0f);
    CK(cudaMemcpy(d_X0, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pinj, h_pinj.data(), h_pinj.size() * 4, cudaMemcpyHostToDevice));

    auto make_views = [&](int l, optc::HcMatrixView& wd, optc::HcMatrixView& wu) {
        wd = {}; wu = {};
        wd.fp8    = d_Wd_all + static_cast<size_t>(l) * R * H4;
        wd.fp8_sc = d_Wdsc_all + static_cast<size_t>(l) * R;
        wu.fp8    = d_Wu_all + static_cast<size_t>(l) * H4 * R;
        wu.fp8_sc = d_Wusc_all + static_cast<size_t>(l) * H4;
    };

    bool all_ok = true;
    optc::HcMatrixView wd0, wu0;
    make_views(0, wd0, wu0);

    // ---- T = 1 Parity (Modes 1, 2, 3 vs baseline launch_hc_dynamic_fp8_fused!) ----
    {
        CK(cudaMemcpy(d_X_ref, d_X0, H4 * 2, cudaMemcpyDeviceToDevice));
        launch_hc_dynamic_fp8_fused<true>(
            d_X_ref, d_bo, d_pinj, d_gam_all, wd0, wu0, d_Winj_all,
            d_Xnorm, d_Mdown, d_inj_ref, d_Y_ref, nullptr, 1, H, R, st, d_part, false, d_sk);
        CK(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> hx_r(H4), hy_r(H);
        std::vector<float> hi_r(4);
        CK(cudaMemcpy(hx_r.data(), d_X_ref, H4 * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hy_r.data(), d_Y_ref, H * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi_r.data(), d_inj_ref, 4 * 4, cudaMemcpyDeviceToHost));

        for (int m : {4, 5, 6, 7}) {
            CK(cudaMemsetAsync(d_sk, 0, 32 * sizeof(uint32_t), st));
            CK(cudaMemcpy(d_X_cand, d_X0, H4 * 2, cudaMemcpyDeviceToDevice));
            CK(cudaMemsetAsync(d_Y_cand, 0, H * 2, st));
            CK(cudaMemsetAsync(d_inj_cand, 0, 4 * 4, st));
            bool ok_run = launch_hc_dynamic_fp8_u1<true>(
                d_X_cand, d_bo, d_pinj, d_gam_all, wd0, wu0, d_Winj_all,
                d_Xnorm, d_Mdown, d_inj_cand, d_Y_cand, nullptr, 1, H, R, st, d_part, d_sk, 1e-6f, false, m, 0);
            CK(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> hx_c(H4), hy_c(H);
            std::vector<float> hi_c(4);
            CK(cudaMemcpy(hx_c.data(), d_X_cand, H4 * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hy_c.data(), d_Y_cand, H * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hi_c.data(), d_inj_cand, 4 * 4, cudaMemcpyDeviceToHost));
            size_t x_db = 0;
            cosine_sim_bf16(hx_r.data(), hx_c.data(), H4, nullptr, &x_db);
            double y_ma = 0.0;
            double y_cos = cosine_sim_bf16(hy_r.data(), hy_c.data(), H, &y_ma);
            double i_cos = cosine_sim_f32(hi_r.data(), hi_c.data(), 4);
            bool ok = ok_run && (x_db == 0) && (y_cos >= 0.99998) && (i_cos >= 0.99999);
            std::printf("  [PARITY] T=1  mode=%d | X_diff=%zu Y_cos=%.7f (max=%.4g) Inj_cos=%.7f -> %s\n",
                        m, x_db, y_cos, y_ma, i_cos, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        }
    }

    // ---- T = 8 & T = 16 Parity (z5_dec = 3, 4 vs baseline z5_dec = 0) ----
    for (int T : {8, 16}) {
        CK(cudaMemsetAsync(d_sk, 0, 32 * sizeof(uint32_t), st));
        CK(cudaMemcpy(d_X_ref, d_X0, T * H4 * 2, cudaMemcpyDeviceToDevice));
        bool ok_ref = launch_hc_dynamic_fp8_u1<true>(
            d_X_ref, d_bo, d_pinj, d_gam_all, wd0, wu0, d_Winj_all,
            d_Xnorm, d_Mdown, d_inj_ref, d_Y_ref, nullptr, T, H, R, st, d_part, d_sk, 1e-6f, false, 0, 0);
        CK(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> hx_r(T * H4), hy_r(T * H);
        std::vector<float> hi_r(T * 4);
        CK(cudaMemcpy(hx_r.data(), d_X_ref, hx_r.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hy_r.data(), d_Y_ref, hy_r.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi_r.data(), d_inj_ref, hi_r.size() * 4, cudaMemcpyDeviceToHost));

        for (int dm : {3, 4}) {
            CK(cudaMemsetAsync(d_sk, 0, 32 * sizeof(uint32_t), st));
            CK(cudaMemcpy(d_X_cand, d_X0, T * H4 * 2, cudaMemcpyDeviceToDevice));
            CK(cudaMemsetAsync(d_Y_cand, 0, T * H * 2, st));
            bool ok_run = launch_hc_dynamic_fp8_u1<true>(
                d_X_cand, d_bo, d_pinj, d_gam_all, wd0, wu0, d_Winj_all,
                d_Xnorm, d_Mdown, d_inj_cand, d_Y_cand, nullptr, T, H, R, st, d_part, d_sk, 1e-6f, false, 0, dm);
            CK(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> hx_c(T * H4), hy_c(T * H);
            std::vector<float> hi_c(T * 4);
            CK(cudaMemcpy(hx_c.data(), d_X_cand, hx_c.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hy_c.data(), d_Y_cand, hy_c.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hi_c.data(), d_inj_cand, hi_c.size() * 4, cudaMemcpyDeviceToHost));
            size_t x_db = 0;
            cosine_sim_bf16(hx_r.data(), hx_c.data(), hx_r.size(), nullptr, &x_db);
            double y_ma = 0.0;
            double y_cos = cosine_sim_bf16(hy_r.data(), hy_c.data(), hy_r.size(), &y_ma);
            double i_cos = cosine_sim_f32(hi_r.data(), hi_c.data(), hi_r.size());
            bool ok = ok_ref && ok_run && (x_db == 0) && (y_cos >= 0.99998) && (i_cos >= 0.99999);
            std::printf("  [PARITY] T=%-2d dec_mode=%d | X_diff=%zu Y_cos=%.7f (max=%.4g) Inj_cos=%.7f -> %s\n",
                        T, dm, x_db, y_cos, y_ma, i_cos, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        }
    }

    // ---- 10x CUDA Graph Determinism (T=1 mode=5 1-launch 170-CTA + T=16 dec_mode=3) ----
    {
        CK(cudaMemsetAsync(d_sk, 0, 32 * sizeof(uint32_t), st));
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_hc_dynamic_fp8_u1<false>(
            d_X0, nullptr, nullptr, d_gam_all, wd0, wu0, d_Winj_all,
            d_Xnorm, d_Mdown, d_inj_ref, d_Y_ref, nullptr, 1, H, R, st, d_part, d_sk, 1e-6f, false, 5, 0);
        launch_hc_dynamic_fp8_u1<false>(
            d_X0, nullptr, nullptr, d_gam_all, wd0, wu0, d_Winj_all,
            d_Xnorm, d_Mdown, d_inj_cand, d_Y_cand, nullptr, 16, H, R, st, d_part, d_sk, 1e-6f, false, 0, 3);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
        std::vector<__nv_bfloat16> g0_a(H), g0_b(16 * H), gi_a(H), gi_b(16 * H);
        size_t diff_bits = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            if (r == 0) {
                CK(cudaMemcpy(g0_a.data(), d_Y_ref, H * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(g0_b.data(), d_Y_cand, 16 * H * 2, cudaMemcpyDeviceToHost));
            } else {
                CK(cudaMemcpy(gi_a.data(), d_Y_ref, H * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(gi_b.data(), d_Y_cand, 16 * H * 2, cudaMemcpyDeviceToHost));
                size_t da = 0, db = 0;
                cosine_sim_bf16(g0_a.data(), gi_a.data(), H, nullptr, &da);
                cosine_sim_bf16(g0_b.data(), gi_b.data(), 16 * H, nullptr, &db);
                diff_bits += da + db;
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(gr));
        std::printf("  [GRAPH 10x] T=1(m5-1L-170)+T=16(dm3) diff_bits = %zu -> %s\n", diff_bits, diff_bits == 0 ? "PASS" : "FAIL");
        if (diff_bits != 0) all_ok = false;
    }

    // ---- 81-Layer Rotating Cold-L2 CUDA-Graph Paired Benchmarks (exact 348 MB model footprint!) ----
    auto bench_81l_graph = [&](auto&& launch_layer_fn) -> float {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < NL; ++l) {
            optc::HcMatrixView wd, wu;
            make_views(l, wd, wu);
            const float* gam = d_gam_all + static_cast<size_t>(l) * H4;
            const __nv_bfloat16* winj = (l < 80) ? (d_Winj_all + static_cast<size_t>(l) * 4 * H4) : nullptr;
            float* inj_o = (l < 80) ? d_inj_cand : nullptr;
            launch_layer_fn(l, wd, wu, gam, winj, inj_o);
        }
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
        float us = bench_cold_us(flusher, st, [&]() { CK(cudaGraphLaunch(exec, st)); }, 3, 12);
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(gr));
        return us;
    };

    std::printf("\n  --- T=1 81-Layer Rotating Cold-L2 Graph (348 MB weights, us/tok) ---\n");
    {
        auto ctl_fn = [&](int l, const optc::HcMatrixView& wd, const optc::HcMatrixView& wu,
                          const float* gam, const __nv_bfloat16* winj, float* inj_o) {
            if (l & 1) {
                launch_hc_dynamic_fp8_fused<true>(d_X_ref, d_bo, d_pinj, gam, wd, wu, winj,
                    d_Xnorm, d_Mdown, inj_o, d_Y_ref, nullptr, 1, H, R, st, d_part, false, d_sk);
            } else {
                launch_hc_dynamic_fp8_fused<false>(d_X_ref, nullptr, nullptr, gam, wd, wu, winj,
                    d_Xnorm, d_Mdown, inj_o, d_Y_ref, nullptr, 1, H, R, st, d_part, false, d_sk);
            }
        };
        float ctl1 = bench_81l_graph(ctl_fn);
        auto run_t1_m = [&](int m) {
            CK(cudaMemset(d_sk, 0, 32 * sizeof(uint32_t)));
            return bench_81l_graph([&](int l, const optc::HcMatrixView& wd, const optc::HcMatrixView& wu,
                                       const float* gam, const __nv_bfloat16* winj, float* inj_o) {
                if (l & 1) launch_hc_dynamic_fp8_u1<true>(d_X_cand, d_bo, d_pinj, gam, wd, wu, winj, d_Xnorm, d_Mdown, inj_o, d_Y_cand, nullptr, 1, H, R, st, d_part, d_sk, 1e-6f, false, m, 0);
                else       launch_hc_dynamic_fp8_u1<false>(d_X_cand, nullptr, nullptr, gam, wd, wu, winj, d_Xnorm, d_Mdown, inj_o, d_Y_cand, nullptr, 1, H, R, st, d_part, d_sk, 1e-6f, false, m, 0);
            });
        };
        float m4 = run_t1_m(4);
        float m5 = run_t1_m(5);
        float m6 = run_t1_m(6);
        float m7 = run_t1_m(7);
        float ctl2 = bench_81l_graph(ctl_fn);
        float cavg = 0.5f * (ctl1 + ctl2);
        std::printf("  T=1  81L | CTL1=%.1f CTL2=%.1f (avg=%.1f us) | M4(2L-170)=%.1f (%+.1f%%) | M5(1L-170)=%.1f (%+.1f%%) | M6(2L-170-F16)=%.1f (%+.1f%%) | M7(1L-170-F16)=%.1f (%+.1f%%)\n",
                    ctl1, ctl2, cavg,
                    m4, (cavg - m4) / cavg * 100.0f, m5, (cavg - m5) / cavg * 100.0f,
                    m6, (cavg - m6) / cavg * 100.0f, m7, (cavg - m7) / cavg * 100.0f);
    }

    std::printf("\n  --- T=8 & T=16 81-Layer Rotating Cold-L2 Graph (348 MB weights, us/round) ---\n");
    for (int T : {8, 16}) {
        auto run_dm = [&](int dm) {
            CK(cudaMemset(d_sk, 0, 32 * sizeof(uint32_t)));
            return bench_81l_graph([&](int l, const optc::HcMatrixView& wd, const optc::HcMatrixView& wu,
                                       const float* gam, const __nv_bfloat16* winj, float* inj_o) {
                if (l & 1) launch_hc_dynamic_fp8_u1<true>(d_X_cand, d_bo, d_pinj, gam, wd, wu, winj, d_Xnorm, d_Mdown, inj_o, d_Y_cand, nullptr, T, H, R, st, d_part, d_sk, 1e-6f, false, 0, dm);
                else       launch_hc_dynamic_fp8_u1<false>(d_X_cand, nullptr, nullptr, gam, wd, wu, winj, d_Xnorm, d_Mdown, inj_o, d_Y_cand, nullptr, T, H, R, st, d_part, d_sk, 1e-6f, false, 0, dm);
            });
        };
        float ctl1 = run_dm(0);
        float dm3  = run_dm(3);
        float dm4  = run_dm(4);
        float ctl2 = run_dm(0);
        float cavg = 0.5f * (ctl1 + ctl2);
        std::printf("  T=%-2d 81L | CTL1=%.1f CTL2=%.1f (avg=%.1f us) | DM3(SK8-Z5+CoaUp)=%.1f (%+.1f%%) | DM4(U1+CoaUp)=%.1f (%+.1f%%)\n",
                    T, ctl1, ctl2, cavg, dm3, (cavg - dm3) / cavg * 100.0f, dm4, (cavg - dm4) / cavg * 100.0f);
    }

    CK(cudaFree(d_Wd_all)); CK(cudaFree(d_Wu_all)); CK(cudaFree(d_Wdsc_all));
    CK(cudaFree(d_Wusc_all)); CK(cudaFree(d_gam_all)); CK(cudaFree(d_Winj_all));
    CK(cudaFree(d_X0)); CK(cudaFree(d_X_ref)); CK(cudaFree(d_X_cand)); CK(cudaFree(d_bo));
    CK(cudaFree(d_Xnorm)); CK(cudaFree(d_Mdown)); CK(cudaFree(d_Y_ref)); CK(cudaFree(d_Y_cand));
    CK(cudaFree(d_pinj)); CK(cudaFree(d_inj_ref)); CK(cudaFree(d_inj_cand));
    CK(cudaFree(d_part)); CK(cudaFree(d_sk));
    return all_ok;
}

// ============================================================================
// FAMILY 3: VSM #8 — GDN `st2_scan` DV=16 (T=2048/4096) & PDL `T=1` GDN Decode
// ============================================================================
static bool test_family3_gdn(L2Flusher& flusher, cudaStream_t st) {
    std::printf("\n====================================================================\n");
    std::printf("[FAMILY 3] VSM #8: GDN st2_scan (2 CTAs/SM DV=16) & PDL T=1 GDN Decode\n");
    std::printf("====================================================================\n");

    const int Hk = 16, Hv = 32, D = 128;
    const int max_T = 4096;
    const size_t ws_bytes = gdn_ck64_v2_workspace_bytes(max_T, Hv);

    float *d_S0 = nullptr, *d_S_ref = nullptr, *d_S_cand = nullptr;
    __nv_bfloat16 *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
    __nv_bfloat16 *d_Y_ref = nullptr, *d_Y_cand = nullptr;
    float *d_dec = nullptr, *d_beta = nullptr;
    void* d_ws = nullptr;

    CK(cudaMalloc(&d_S0,     static_cast<size_t>(Hv) * D * D * sizeof(float)));
    CK(cudaMalloc(&d_S_ref,  static_cast<size_t>(Hv) * D * D * sizeof(float)));
    CK(cudaMalloc(&d_S_cand, static_cast<size_t>(Hv) * D * D * sizeof(float)));
    CK(cudaMalloc(&d_Q,      static_cast<size_t>(max_T) * Hk * D * 2));
    CK(cudaMalloc(&d_K,      static_cast<size_t>(max_T) * Hk * D * 2));
    CK(cudaMalloc(&d_V,      static_cast<size_t>(max_T) * Hv * D * 2));
    CK(cudaMalloc(&d_Y_ref,  static_cast<size_t>(max_T) * Hv * D * 2));
    CK(cudaMalloc(&d_Y_cand, static_cast<size_t>(max_T) * Hv * D * 2));
    CK(cudaMalloc(&d_dec,    static_cast<size_t>(max_T) * Hv * 4));
    CK(cudaMalloc(&d_beta,   static_cast<size_t>(max_T) * Hv * 4));
    CK(cudaMalloc(&d_ws,     ws_bytes));

    uint32_t seed = 0x99887766u;
    std::vector<float> h_S(Hv * D * D), h_dec(max_T * Hv), h_beta(max_T * Hv);
    std::vector<__nv_bfloat16> h_Q(max_T * Hk * D), h_K(max_T * Hk * D), h_V(max_T * Hv * D);
    for (auto& v : h_S) v = rf(seed, -0.05f, 0.05f);
    for (auto& v : h_dec) v = rf(seed, -0.15f, -0.005f);
    for (auto& v : h_beta) v = rf(seed, 0.05f, 0.4f);
    for (auto& v : h_Q) v = __float2bfloat16(rf(seed, -0.12f, 0.12f));
    for (auto& v : h_K) v = __float2bfloat16(rf(seed, -0.12f, 0.12f));
    for (auto& v : h_V) v = __float2bfloat16(rf(seed, -0.3f, 0.3f));

    CK(cudaMemcpy(d_S0,   h_S.data(),   h_S.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dec,  h_dec.data(), h_dec.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Q,    h_Q.data(),   h_Q.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_K,    h_K.data(),   h_K.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_V,    h_V.data(),   h_V.size() * 2, cudaMemcpyHostToDevice));

    bool all_ok = true;
    for (int T : {2048, 4096}) {
        const int nc = (T + 63) / 64;
        auto ws = bind_gdn_ck64_v2_workspace(d_ws, T, Hv);
        init_gdn_r3_attrs_once();
        gdn_ck64_stage1_wy_r3_kernel<true, false><<<dim3(nc, Hv), 256, 0, st>>>(
            d_Q, d_K, d_V, d_dec, d_beta, ws, T, Hk, Hv, nc);
        CK(cudaStreamSynchronize(st));

        // Reference: R3 DV=32 (`z5_mode = 0`)
        CK(cudaMemcpy(d_S_ref, d_S0, h_S.size() * 4, cudaMemcpyDeviceToDevice));
        launch_gdn_ck64_stage2_r3_or_y3(d_S_ref, d_Q, d_K, ws, d_Y_ref, T, Hk, Hv, nc, st, 0, 0);
        CK(cudaStreamSynchronize(st));
        std::vector<float> hs_r(h_S.size());
        std::vector<__nv_bfloat16> hy_r(static_cast<size_t>(T) * Hv * D);
        CK(cudaMemcpy(hs_r.data(), d_S_ref, hs_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hy_r.data(), d_Y_ref, hy_r.size() * 2, cudaMemcpyDeviceToHost));

        for (int zm : {3}) {
            CK(cudaMemcpy(d_S_cand, d_S0, h_S.size() * 4, cudaMemcpyDeviceToDevice));
            launch_gdn_ck64_stage2_r3_or_y3(d_S_cand, d_Q, d_K, ws, d_Y_cand, T, Hk, Hv, nc, st, 0, zm);
            CK(cudaStreamSynchronize(st));
            std::vector<float> hs_c(h_S.size());
            std::vector<__nv_bfloat16> hy_c(static_cast<size_t>(T) * Hv * D);
            CK(cudaMemcpy(hs_c.data(), d_S_cand, hs_c.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hy_c.data(), d_Y_cand, hy_c.size() * 2, cudaMemcpyDeviceToHost));
            double s_ma = 0.0, y_ma = 0.0;
            double s_cos = cosine_sim_f32(hs_r.data(), hs_c.data(), hs_r.size(), &s_ma);
            double y_cos = cosine_sim_bf16(hy_r.data(), hy_c.data(), hy_r.size(), &y_ma);
            bool ok = (s_cos >= 0.99999) && (y_cos >= 0.99999);
            std::printf("  [PARITY] st2_scan T=%-4d z5_mode=%d | Y_cos=%.7f (max=%.4g) S_cos=%.7f (max=%.4g) -> %s\n",
                        T, zm, y_cos, y_ma, s_cos, s_ma, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        }

        // Paired Cold-L2 Microbench (single call in us, x30 layers in ms!)
        auto run_ctl = [&]() {
            launch_gdn_ck64_stage2_r3_or_y3(d_S_ref, d_Q, d_K, ws, d_Y_ref, T, Hk, Hv, nc, st, 0, 0);
        };
        auto run_z3 = [&]() {
            launch_gdn_ck64_stage2_r3_or_y3(d_S_cand, d_Q, d_K, ws, d_Y_cand, T, Hk, Hv, nc, st, 0, 3);
        };
        auto p3 = bench_paired_cold(flusher, st, run_ctl, run_z3, 3, 12);
        std::printf("  [COLD-L2] st2_scan T=%-4d | CTL1=%.1f Z5-Y3=%.1f CTL2=%.1f (%.1f -> %.1f us, %+.1f%%)\n",
                    T, p3.ctl1_us, p3.cand_us, p3.ctl2_us, p3.ctl_avg_us, p3.cand_us, p3.speedup_pct);
    }

    // 10x CUDA Graph determinism on st2_scan (T=2048, default z5_mode=3)
    {
        const int T = 2048, nc = 32;
        auto ws = bind_gdn_ck64_v2_workspace(d_ws, T, Hv);
        gdn_ck64_stage1_wy_r3_kernel<true, false><<<dim3(nc, Hv), 256, 0, st>>>(d_Q, d_K, d_V, d_dec, d_beta, ws, T, Hk, Hv, nc);
        CK(cudaStreamSynchronize(st));
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        CK(cudaMemcpyAsync(d_S_cand, d_S0, h_S.size() * 4, cudaMemcpyDeviceToDevice, st));
        launch_gdn_ck64_stage2_r3_or_y3(d_S_cand, d_Q, d_K, ws, d_Y_cand, T, Hk, Hv, nc, st, 0, 3);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
        std::vector<__nv_bfloat16> g0(static_cast<size_t>(T) * Hv * D), gi(static_cast<size_t>(T) * Hv * D);
        size_t diff_bits = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            if (r == 0) CK(cudaMemcpy(g0.data(), d_Y_cand, g0.size() * 2, cudaMemcpyDeviceToHost));
            else {
                CK(cudaMemcpy(gi.data(), d_Y_cand, gi.size() * 2, cudaMemcpyDeviceToHost));
                size_t db = 0;
                cosine_sim_bf16(g0.data(), gi.data(), g0.size(), nullptr, &db);
                diff_bits += db;
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(gr));
        std::printf("  [GRAPH 10x] st2_scan T=2048 diff_bits = %zu -> %s\n", diff_bits, diff_bits == 0 ? "PASS" : "FAIL");
        if (diff_bits != 0) all_ok = false;
    }

    // ---- T = 1 GDN Decode Parity + 30-Layer Rotating Cold-L2 (Standalone + PDL Producer) ----
    const int NL_GDN = 30;
    float *d_S_30 = nullptr, *d_Yraw = nullptr, *d_gamma_gdn = nullptr;
    __nv_bfloat16 *d_Z = nullptr, *d_src_prod = nullptr;
    uint32_t *d_vdone = nullptr;
    CK(cudaMalloc(&d_S_30, static_cast<size_t>(NL_GDN) * Hv * D * D * sizeof(float)));
    CK(cudaMalloc(&d_Yraw, Hv * D * sizeof(float)));
    CK(cudaMalloc(&d_gamma_gdn, D * sizeof(float)));
    CK(cudaMalloc(&d_Z, Hv * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_src_prod, (2 * Hk + Hv) * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_vdone, Hv * sizeof(uint32_t)));
    CK(cudaMemset(d_vdone, 0, Hv * sizeof(uint32_t)));

    std::vector<float> h_gam_g(D);
    std::vector<__nv_bfloat16> h_Z(Hv * D), h_src_p((2 * Hk + Hv) * D);
    for (auto& v : h_gam_g) v = rf(seed, 0.5f, 1.5f);
    for (auto& v : h_Z) v = __float2bfloat16(rf(seed, -1.0f, 1.0f));
    for (auto& v : h_src_p) v = __float2bfloat16(rf(seed, -0.5f, 0.5f));
    CK(cudaMemcpy(d_gamma_gdn, h_gam_g.data(), D * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Z, h_Z.data(), h_Z.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_src_prod, h_src_p.data(), h_src_p.size() * 2, cudaMemcpyHostToDevice));
    for (int l = 0; l < NL_GDN; ++l) {
        CK(cudaMemcpy(d_S_30 + static_cast<size_t>(l) * Hv * D * D, h_S.data(), h_S.size() * 4, cudaMemcpyHostToDevice));
    }

    // T=1 Parity: 0-ULP check (`z5_pdl = 1, 2` vs `z5_pdl = 0` W1!)
    {
        CK(cudaMemcpy(d_S_ref, d_S0, h_S.size() * 4, cudaMemcpyDeviceToDevice));
        launch_fused_gdn_step_norm_h64_128cta(
            d_S_ref, d_Q, d_K, d_V, d_Z, d_dec, d_beta, d_gamma_gdn,
            d_Yraw, d_vdone, d_Y_ref, 1, Hk, Hv, st, true, true, false, 0);
        CK(cudaStreamSynchronize(st));
        std::vector<float> hs_r(h_S.size());
        std::vector<__nv_bfloat16> hy_r(Hv * D);
        CK(cudaMemcpy(hs_r.data(), d_S_ref, hs_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hy_r.data(), d_Y_ref, hy_r.size() * 2, cudaMemcpyDeviceToHost));

        for (int pm : {1, 2}) {
            CK(cudaMemcpy(d_S_cand, d_S0, h_S.size() * 4, cudaMemcpyDeviceToDevice));
            launch_fused_gdn_step_norm_h64_128cta(
                d_S_cand, d_Q, d_K, d_V, d_Z, d_dec, d_beta, d_gamma_gdn,
                d_Yraw, d_vdone, d_Y_cand, 1, Hk, Hv, st, true, true, false, pm);
            CK(cudaStreamSynchronize(st));
            std::vector<float> hs_c(h_S.size());
            std::vector<__nv_bfloat16> hy_c(Hv * D);
            CK(cudaMemcpy(hs_c.data(), d_S_cand, hs_c.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hy_c.data(), d_Y_cand, hy_c.size() * 2, cudaMemcpyDeviceToHost));
            size_t y_db = 0, s_db = 0;
            double y_cos = cosine_sim_bf16(hy_r.data(), hy_c.data(), hy_r.size(), nullptr, &y_db);
            double s_cos = cosine_sim_f32(hs_r.data(), hs_c.data(), hs_r.size());
            for (size_t i = 0; i < hs_r.size(); ++i) {
                uint32_t ua, ub; std::memcpy(&ua, &hs_r[i], 4); std::memcpy(&ub, &hs_c[i], 4);
                if (ua != ub) ++s_db;
            }
            bool ok = (y_db == 0) && (s_db == 0);
            std::printf("  [PARITY] GDN T=1 z5_pdl=%d | Y_diff=%zu (cos=%.7f) S_diff=%zu (cos=%.7f) -> %s\n",
                        pm, y_db, y_cos, s_db, s_cos, ok ? "PASS (0-ULP!)" : "FAIL");
            if (!ok) all_ok = false;
        }
    }

    // 30-Layer Rotating Cold-L2 Graph (with realistic preceding producer kernel to measure PDL overlap!)
    auto bench_gdn_30l = [&](int pm, bool with_prod, bool prod_pdl) -> float {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < NL_GDN; ++l) {
            if (with_prod) {
                if (prod_pdl) {
                    gdn_z5_launch_pdl(dim3(static_cast<unsigned int>(2 * Hk + Hv)), dim3(128u), st,
                        dummy_gdn_conv_producer_kernel, d_src_prod, d_Q, d_K, d_V, Hk, Hv, true);
                } else {
                    dummy_gdn_conv_producer_kernel<<<2 * Hk + Hv, 128, 0, st>>>(
                        d_src_prod, d_Q, d_K, d_V, Hk, Hv, false);
                }
            }
            launch_fused_gdn_step_norm_h64_128cta(
                d_S_30 + static_cast<size_t>(l) * Hv * D * D,
                d_Q, d_K, d_V, d_Z, d_dec, d_beta, d_gamma_gdn,
                d_Yraw, d_vdone, d_Y_cand, 1, Hk, Hv, st, true, true, false, pm);
        }
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
        float us = bench_cold_us(flusher, st, [&]() { CK(cudaGraphLaunch(exec, st)); }, 3, 12);
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(gr));
        return us;
    };

    {
        float c1 = bench_gdn_30l(0, false, false);
        float p1 = bench_gdn_30l(1, false, false);
        float p2 = bench_gdn_30l(2, false, false);
        float c2 = bench_gdn_30l(0, false, false);
        float cavg = 0.5f * (c1 + c2);
        std::printf("  [COLD-L2] GDN T=1 30L Solo | CTL1=%.1f CTL2=%.1f (avg=%.1f us) | Z5-N8=%.1f (%+.1f%%) | Z5-N10=%.1f (%+.1f%%)\n",
                    c1, c2, cavg, p1, (cavg - p1) / cavg * 100.0f, p2, (cavg - p2) / cavg * 100.0f);

        float pc1 = bench_gdn_30l(0, true, false);
        float pp1 = bench_gdn_30l(1, true, true);
        float pp2 = bench_gdn_30l(2, true, true);
        float pc2 = bench_gdn_30l(0, true, false);
        float pcavg = 0.5f * (pc1 + pc2);
        std::printf("  [COLD-L2] GDN T=1 30L +Prod| CTL1=%.1f CTL2=%.1f (avg=%.1f us) | Z5-N8-PDL=%.1f (%+.1f%%) | Z5-N10-PDL=%.1f (%+.1f%%)\n",
                    pc1, pc2, pcavg, pp1, (pcavg - pp1) / pcavg * 100.0f, pp2, (pcavg - pp2) / pcavg * 100.0f);
    }

    CK(cudaFree(d_S0)); CK(cudaFree(d_S_ref)); CK(cudaFree(d_S_cand));
    CK(cudaFree(d_Q)); CK(cudaFree(d_K)); CK(cudaFree(d_V));
    CK(cudaFree(d_Y_ref)); CK(cudaFree(d_Y_cand));
    CK(cudaFree(d_dec)); CK(cudaFree(d_beta)); CK(cudaFree(d_ws));
    CK(cudaFree(d_S_30)); CK(cudaFree(d_Yraw)); CK(cudaFree(d_gamma_gdn));
    CK(cudaFree(d_Z)); CK(cudaFree(d_src_prod)); CK(cudaFree(d_vdone));
    return all_ok;
}

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Wave Z5 Stream Z5-C Ops Suite on %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    L2Flusher flusher(192ULL * 1024ULL * 1024ULL);

    bool ok1 = test_family1_indexer_topk(flusher, st);
    bool ok2a = test_family2a_hc_prefill(flusher, st);
    bool ok2b = test_family2b_hc_decode(flusher, st);
    bool ok3 = test_family3_gdn(flusher, st);

    CK(cudaStreamDestroy(st));
    const bool all_ok = ok1 && ok2a && ok2b && ok3;
    std::printf("\n====================================================================\n");
    std::printf("[SUMMARY] Family1=%s | Family2A=%s | Family2B=%s | Family3=%s => %s\n",
                ok1 ? "PASS" : "FAIL", ok2a ? "PASS" : "FAIL",
                ok2b ? "PASS" : "FAIL", ok3 ? "PASS" : "FAIL",
                all_ok ? "ALL PASS" : "FAILED");
    std::printf("====================================================================\n");
    return all_ok ? 0 : 1;
}
