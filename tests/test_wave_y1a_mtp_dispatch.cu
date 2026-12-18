// Wave Y1a Unit Test & Cold-L2 Microbenchmark (`tests/test_wave_y1a_mtp_dispatch.cu`):
//   1) MTP-T1 Indexer QK Projection: `launch_qsa_indexer_qk_proj_tc` (`regdir_q2`) vs `launch_qsa_indexer_qk_proj_tiled`
//   2) MTP-T1 MXF4 Dense Projection (`fc_hidden` B=16 T=64 & B=8 T=32):
//      `dmtp::launch_dmtp_mxf4_v3_batched` (2D-grid Wave V3, L2-cached W, optional dynamic `d_valid_mtp`)
//      vs `launch_mxf4_dense_linear` (`mxf4_dense_bf16act_tc_batched_kernel<16>`)
//   3) Correctness (`cos >= 0.99999`, max abs diff, 10x CUDA Graph `diff_bits == 0`) & Cold-L2 median us.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "optc/drafter_dmtp.hpp"

using namespace optc::kernels;
namespace dmtp = optc::dmtp;

#define CK(call)                                                                 \
    do {                                                                         \
        cudaError_t err_ = (call);                                               \
        if (err_ != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                         cudaGetErrorString(err_));                              \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

struct L2Flusher {
    uint32_t* buf = nullptr;
    size_t n = 0;
    void init(size_t bytes = 128ULL * 1024 * 1024) {
        n = bytes / sizeof(uint32_t);
        CK(cudaMalloc(&buf, bytes));
        CK(cudaMemset(buf, 0, bytes));
    }
    void flush(cudaStream_t st) const {
        CK(cudaMemsetAsync(buf, 0xA5, n * sizeof(uint32_t), st));
    }
    void release() {
        if (buf) { cudaFree(buf); buf = nullptr; }
    }
};

struct ParityStats {
    double cos_sim = 0.0;
    double max_abs = 0.0;
    double mae = 0.0;
    int mismatch_gt_1ulp = 0;
};

static ParityStats compare_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
    ParityStats s{};
    double dot = 0.0, na = 0.0, nb = 0.0, sum_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double fa = static_cast<double>(__bfloat162float(a[i]));
        const double fb = static_cast<double>(__bfloat162float(b[i]));
        dot += fa * fb;
        na  += fa * fa;
        nb  += fb * fb;
        const double d = std::fabs(fa - fb);
        if (d > s.max_abs) s.max_abs = d;
        sum_abs += d;
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        if (std::abs(static_cast<int>(ua) - static_cast<int>(ub)) > 1) ++s.mismatch_gt_1ulp;
    }
    s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    s.mae = (n > 0) ? (sum_abs / static_cast<double>(n)) : 0.0;
    return s;
}

template <typename LaunchFn>
static double bench_cold_l2_us(cudaStream_t st, const L2Flusher& flusher, LaunchFn&& fn, int warmup = 10, int iters = 40) {
    for (int i = 0; i < warmup; ++i) {
        flusher.flush(st);
        fn(st);
    }
    CK(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        flusher.flush(st);
        CK(cudaEventRecord(ev0, st));
        fn(st);
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename LaunchFn>
static int check_graph_determinism_10x(cudaStream_t st, __nv_bfloat16* d_out, size_t check_elems, size_t total_elems, LaunchFn&& fn) {
    CK(cudaStreamSynchronize(st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    fn(st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(graph));

    std::vector<uint16_t> ref(check_elems), cur(check_elems);
    CK(cudaMemsetAsync(d_out, 0, total_elems * sizeof(__nv_bfloat16), st));
    CK(cudaGraphLaunch(exec, st));
    CK(cudaMemcpyAsync(ref.data(), d_out, check_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));

    int diff_bits = 0;
    for (int it = 0; it < 10; ++it) {
        CK(cudaMemsetAsync(d_out, 0x5A, total_elems * sizeof(__nv_bfloat16), st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaMemcpyAsync(cur.data(), d_out, check_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (size_t i = 0; i < check_elems; ++i) {
            if (cur[i] != ref[i]) ++diff_bits;
        }
    }
    CK(cudaGraphExecDestroy(exec));
    return diff_bits;
}

static bool test_idx_qk_proj(cudaStream_t st, const L2Flusher& flusher) {
    std::printf("\n=== [1] MTP-T1 Indexer QK Projection (regdir_q2 vs tiled/prefill) ===\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int H = 2048;
    const int D_idx = 128;
    struct Case { int T; int H_idx; const char* name; };
    const Case cases[] = {
        {16, 4, "B=16 MTP-T1 full QK (T=16, N=640, H=2048)"},
        {8,  4, "B=8  MTP-T1 full QK (T=8,  N=640, H=2048)"},
        {1,  4, "Single MTP-T1 QK    (T=1,  N=640, H=2048)"},
        {16, 0, "KV-only MTP-T1 K    (T=16, N=128, H=2048)"},
    };

    bool ok = true;
    for (const auto& c : cases) {
        const int N_out = (c.H_idx + 1) * D_idx;
        const size_t y_elems = static_cast<size_t>(c.T) * N_out;
        std::vector<__nv_bfloat16> hX(static_cast<size_t>(c.T) * H);
        std::vector<__nv_bfloat16> hW(static_cast<size_t>(N_out) * H);
        for (auto& v : hX) v = __float2bfloat16(dist(rng));
        for (auto& v : hW) v = __float2bfloat16(dist(rng));

        __nv_bfloat16 *dX = nullptr, *dW = nullptr, *dY_ref = nullptr, *dY_fast = nullptr;
        CK(cudaMalloc(&dX, hX.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dW, hW.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY_ref,  y_elems * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY_fast, y_elems * sizeof(__nv_bfloat16)));
        CK(cudaMemcpyAsync(dX, hX.data(), hX.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(dW, hW.data(), hW.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));

        launch_qsa_indexer_qk_proj_tiled(dX, dW, dY_ref, c.T, N_out, H, st);
        const bool ran_tc = launch_qsa_indexer_qk_proj_tc(dX, dW, dY_fast, nullptr, 0, c.T, c.H_idx, D_idx, H, st);
        CK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> hRef(y_elems), hFast(y_elems);
        CK(cudaMemcpyAsync(hRef.data(),  dY_ref,  y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(hFast.data(), dY_fast, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        const ParityStats ps = compare_bf16(hRef.data(), hFast.data(), y_elems);
        const int gdiff = check_graph_determinism_10x(st, dY_fast, y_elems, y_elems, [&](cudaStream_t s) {
            (void)launch_qsa_indexer_qk_proj_tc(dX, dW, dY_fast, nullptr, 0, c.T, c.H_idx, D_idx, H, s);
        });
        const double us_ref  = bench_cold_l2_us(st, flusher, [&](cudaStream_t s) {
            launch_qsa_indexer_qk_proj_tiled(dX, dW, dY_ref, c.T, N_out, H, s);
        });
        const double us_fast = bench_cold_l2_us(st, flusher, [&](cudaStream_t s) {
            (void)launch_qsa_indexer_qk_proj_tc(dX, dW, dY_fast, nullptr, 0, c.T, c.H_idx, D_idx, H, s);
        });

        const bool pass = ran_tc && (ps.cos_sim >= 0.99999) && (gdiff == 0);
        std::printf("  %-44s | ran=%d cos=%.7f max_abs=%.5f gdiff=%d | tiled=%.2f us -> q2=%.2f us (%.2fx) [%s]\n",
                    c.name, ran_tc ? 1 : 0, ps.cos_sim, ps.max_abs, gdiff,
                    us_ref, us_fast, us_ref / std::max(0.01, us_fast), pass ? "PASS" : "FAIL");
        if (!pass) ok = false;

        CK(cudaFree(dX)); CK(cudaFree(dW)); CK(cudaFree(dY_ref)); CK(cudaFree(dY_fast));
    }
    return ok;
}

static bool test_mxf4_mtp_dispatch(cudaStream_t st, const L2Flusher& flusher) {
    std::printf("\n=== [2] MTP-T1 MXF4 Dense Dispatch (Y1 2D-Grid Wave V3 vs Batched-TC) ===\n");
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_int_distribution<uint32_t> u32d(0, 0xFFFFFFFFu);

    struct Case { int T; int N; int K; int valid_mtp; const char* name; };
    const Case cases[] = {
        {64, 2048, 2048, -1, "fc_hidden B=16 full  (T=64,  valid=all)"},
        {64, 2048, 2048,  3, "fc_hidden B=16 dyn   (T=64,  valid_mtp=3 -> 16r)"},
        {64, 2048, 2048,  5, "fc_hidden B=16 dyn   (T=64,  valid_mtp=5 -> 24r)"},
        {64, 2048, 2048,  7, "fc_hidden B=16 dyn   (T=64,  valid_mtp=7 -> 32r)"},
        {64, 2048, 2048, 15, "fc_hidden B=16 dyn   (T=64,  valid_mtp=15-> 64r)"},
        {32, 2048, 2048, -1, "fc_hidden B=8  full  (T=32,  valid=all)"},
        {32, 2048, 2048,  3, "fc_hidden B=8  dyn   (T=32,  valid_mtp=3 -> 16r)"},
    };

    float* d_sk = nullptr;
    uint32_t* d_done = nullptr;
    int32_t* d_valid = nullptr;
    CK(cudaMalloc(&d_sk, 4096ULL * 32ULL * 64ULL * sizeof(float)));
    CK(cudaMalloc(&d_done, 4096ULL * sizeof(uint32_t)));
    CK(cudaMalloc(&d_valid, sizeof(int32_t)));
    CK(cudaMemsetAsync(d_done, 0, 4096ULL * sizeof(uint32_t), st));

    bool ok = true;
    for (const auto& c : cases) {
        const size_t y_elems = static_cast<size_t>(c.T) * c.N;
        const int active_rows = (c.valid_mtp < 0) ? c.T : std::min(c.T, (1 + c.valid_mtp) * 4);
        const size_t check_elems = static_cast<size_t>(active_rows) * c.N;

        std::vector<__nv_bfloat16> hX(static_cast<size_t>(c.T) * c.K);
        std::vector<uint64_t> hWq4(static_cast<size_t>(c.N) * (c.K / 16));
        std::vector<uint8_t>  hWs1(static_cast<size_t>(c.N) * (c.K / 16));
        float hWs2 = 0.05f;
        for (auto& v : hX) v = __float2bfloat16(dist(rng));
        for (auto& v : hWq4) v = (static_cast<uint64_t>(u32d(rng)) << 32) | u32d(rng);
        for (auto& v : hWs1) v = static_cast<uint8_t>(0x38 + (u32d(rng) & 0x0F));

        __nv_bfloat16 *dX = nullptr, *dY_ref = nullptr, *dY_y1 = nullptr;
        uint64_t* dWq4 = nullptr;
        uint8_t* dWs1 = nullptr;
        float* dWs2 = nullptr;
        CK(cudaMalloc(&dX, hX.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dWq4, hWq4.size() * sizeof(uint64_t)));
        CK(cudaMalloc(&dWs1, hWs1.size() * sizeof(uint8_t)));
        CK(cudaMalloc(&dWs2, sizeof(float)));
        CK(cudaMalloc(&dY_ref, y_elems * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY_y1,  y_elems * sizeof(__nv_bfloat16)));
        CK(cudaMemcpyAsync(dX, hX.data(), hX.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(dWq4, hWq4.data(), hWq4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(dWs1, hWs1.data(), hWs1.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(dWs2, &hWs2, sizeof(float), cudaMemcpyHostToDevice, st));
        if (c.valid_mtp >= 0) {
            int32_t v = c.valid_mtp;
            CK(cudaMemcpyAsync(d_valid, &v, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        }

        const int32_t* vptr = (c.valid_mtp >= 0) ? d_valid : nullptr;
        auto run_ref = [&](cudaStream_t s) {
            launch_mxf4_dense_linear(dX, dWq4, dWs1, dWs2, dY_ref, c.T, c.N, c.K, s,
                                     nullptr, nullptr, false, d_sk, d_done, true);
        };
        auto run_y1 = [&](cudaStream_t s) {
            dmtp::launch_dmtp_mxf4_v3_batched(dX, dWq4, dWs1, dWs2, dY_y1, c.T, c.N, c.K, s, vptr);
        };

        CK(cudaMemsetAsync(dY_y1, 0, y_elems * sizeof(__nv_bfloat16), st));
        run_ref(st);
        run_y1(st);
        CK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> hRef(y_elems), hY1(y_elems);
        CK(cudaMemcpyAsync(hRef.data(), dY_ref, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(hY1.data(),  dY_y1,  y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        const ParityStats ps = compare_bf16(hRef.data(), hY1.data(), check_elems);
        const int gdiff = check_graph_determinism_10x(st, dY_y1, check_elems, y_elems, run_y1);
        const double us_ref = bench_cold_l2_us(st, flusher, run_ref);
        const double us_y1  = bench_cold_l2_us(st, flusher, run_y1);

        const bool pass = (ps.cos_sim >= 0.99999) && (gdiff == 0);
        std::printf("  %-48s | cos=%.7f max_abs=%.5f gd=%d | ref=%.2f us -> y1=%.2f us (%.2fx) [%s]\n",
                    c.name, ps.cos_sim, ps.max_abs, gdiff,
                    us_ref, us_y1, us_ref / std::max(0.01, us_y1), pass ? "PASS" : "FAIL");
        if (!pass) ok = false;

        CK(cudaFree(dX)); CK(cudaFree(dWq4)); CK(cudaFree(dWs1)); CK(cudaFree(dWs2));
        CK(cudaFree(dY_ref)); CK(cudaFree(dY_y1));
    }

    CK(cudaFree(d_sk)); CK(cudaFree(d_done)); CK(cudaFree(d_valid));
    return ok;
}

int main() {
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("[Wave Y1a MTP Dispatch Test] GPU 0: %s (SM %d.%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    L2Flusher flusher;
    flusher.init();

    bool ok1 = test_idx_qk_proj(st, flusher);
    bool ok2 = test_mxf4_mtp_dispatch(st, flusher);

    flusher.release();
    CK(cudaStreamDestroy(st));
    std::printf("\n[Wave Y1a Test Summary] idx_qk=%s mxf4=%s -> %s\n",
                ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL", (ok1 && ok2) ? "ALL PASS" : "FAILED");
    return (ok1 && ok2) ? 0 : 1;
}
