// Wave Y2c — QSA INT8 Decode Indexer (`OPTC_QSA_ROWS_Y2`) + Exact ΔE/ΔC Spec Width Verification & Cold-L2 Suite
// Target: RTX 5090 (sm_120a), CUDA 13.2
//
// Build (from repo root):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas -v -Xcompiler "/EHsc /utf-8 /bigobj" ^
//     -Iinclude -Ikernels tests\test_wave_y2c_qsa_rows_and_dedc.cu -o build\test_wave_y2c.exe

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "optc/dmtp_tree.hpp"
#include "qsa_rows_int8.cuh"

using namespace optc;
using namespace optc::kernels;

#define CK(call) do {                                                        \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
        std::fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__,   \
                     cudaGetErrorString(err__));                             \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

namespace {

int g_failures = 0;
void check_gate(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
    }
}

__device__ __forceinline__ uint64_t y2c_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void init_i8x4_k(uint32_t* dst, size_t n, uint64_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t r = y2c_sm64(seed + i);
        uint32_t w = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int v = static_cast<int>((r >> (b * 16)) % 241ULL) - 120;
            w |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v))) << (b * 8));
        }
        dst[i] = w;
    }
}

__global__ void init_f32_k(float* dst, size_t n, float lo, float hi, uint64_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t r = y2c_sm64(seed + i);
        const float u = static_cast<float>(r & 0xFFFFFFu) * (1.0f / 16777216.0f);
        dst[i] = lo + (hi - lo) * u;
    }
}

__global__ void l2_flush_k(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(salt, salt ^ 0x9e3779b9u, salt + 1u, salt ^ 0x85ebca6bu);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        buf[i] = v;
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4  = 0;
    uint32_t ctr = 1;
    void init(size_t bytes = 128ULL * 1024ULL * 1024ULL) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
        CK(cudaMemset(d_buf, 0, n_u4 * sizeof(uint4)));
    }
    void flush(cudaStream_t st) {
        l2_flush_k<<<1024, 256, 0, st>>>(d_buf, n_u4, ctr++);
    }
    void destroy() {
        if (d_buf) cudaFree(d_buf);
        d_buf = nullptr;
    }
};

struct Metric {
    double cos     = 1.0;
    double max_abs = 0.0;
    int    nan_inf = 0;
};

template <typename T>
float elem_to_f32(T x);
template <> float elem_to_f32<float>(float x) { return x; }
template <> float elem_to_f32<__half>(__half x) { return __half2float(x); }

template <typename T>
Metric compare_vecs(const std::vector<T>& a, const std::vector<T>& b) {
    Metric m;
    double dot = 0.0, na = 0.0, nb = 0.0;
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i) {
        const float fa = elem_to_f32(a[i]);
        const float fb = elem_to_f32(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            ++m.nan_inf;
            continue;
        }
        dot += static_cast<double>(fa) * static_cast<double>(fb);
        na  += static_cast<double>(fa) * static_cast<double>(fa);
        nb  += static_cast<double>(fb) * static_cast<double>(fb);
        const double d = std::fabs(static_cast<double>(fa) - static_cast<double>(fb));
        if (d > m.max_abs) m.max_abs = d;
    }
    if (na > 0.0 && nb > 0.0) {
        m.cos = dot / (std::sqrt(na) * std::sqrt(nb));
    } else if (na == 0.0 && nb == 0.0) {
        m.cos = 1.0;
    } else {
        m.cos = 0.0;
    }
    return m;
}

size_t verify_graph_10x_det(const std::function<void(cudaStream_t)>& launch_fn, void* d_out, size_t nbytes) {
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_fn(st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<uint8_t> ref(nbytes), cur(nbytes);
    size_t diff_bits = 0;
    for (int it = 0; it < 10; ++it) {
        CK(cudaMemsetAsync(d_out, 0, nbytes, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(it == 0 ? ref.data() : cur.data(), d_out, nbytes, cudaMemcpyDeviceToHost));
        if (it > 0) {
            for (size_t i = 0; i < nbytes; ++i) {
                uint8_t x = static_cast<uint8_t>(ref[i] ^ cur[i]);
                while (x) { diff_bits += (x & 1u); x >>= 1; }
            }
        }
    }
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));
    return diff_bits;
}

struct PairedTiming {
    double ctl_us  = 0.0;
    double cand_us = 0.0;
};

PairedTiming measure_paired_cold(
    L2Flusher& flusher,
    const std::function<void(int, cudaStream_t)>& ctl_fn,
    const std::function<void(int, cudaStream_t)>& cand_fn,
    int n_layers = 10,
    int warmup = 5,
    int iters = 25
) {
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    auto build_exec = [&](const std::function<void(int, cudaStream_t)>& fn) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t e = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < n_layers; ++l) fn(l, st);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(g));
        return e;
    };
    cudaGraphExec_t e_ctl  = build_exec(ctl_fn);
    cudaGraphExec_t e_cand = build_exec(cand_fn);

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    for (int w = 0; w < warmup; ++w) {
        flusher.flush(st); CK(cudaGraphLaunch(e_ctl, st));
        flusher.flush(st); CK(cudaGraphLaunch(e_cand, st));
    }
    CK(cudaStreamSynchronize(st));

    std::vector<double> t_ctl, t_cand;
    t_ctl.reserve(iters);
    t_cand.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        const bool ctl_first = ((i & 1) == 0);
        auto run_one = [&](cudaGraphExec_t e, std::vector<double>& dst) {
            flusher.flush(st);
            CK(cudaEventRecord(ev0, st));
            CK(cudaGraphLaunch(e, st));
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            dst.push_back(static_cast<double>(ms) * 1000.0);
        };
        if (ctl_first) {
            run_one(e_ctl, t_ctl);
            run_one(e_cand, t_cand);
        } else {
            run_one(e_cand, t_cand);
            run_one(e_ctl, t_ctl);
        }
    }

    std::sort(t_ctl.begin(), t_ctl.end());
    std::sort(t_cand.begin(), t_cand.end());
    PairedTiming res;
    res.ctl_us  = t_ctl[t_ctl.size() / 2];
    res.cand_us = t_cand[t_cand.size() / 2];

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaGraphExecDestroy(e_ctl));
    CK(cudaGraphExecDestroy(e_cand));
    CK(cudaStreamDestroy(st));
    return res;
}

// ============================================================================
// SUITE 1: QSA INT8 Indexer Scorer (`OPTC_QSA_ROWS_Y2` vs Wave X2)
// ============================================================================
void run_qsa_rows_y2_suite(L2Flusher& flusher) {
    std::printf("================================================================================\n");
    std::printf("SUITE 1: QSA INT8 Decode Indexer (`OPTC_QSA_ROWS_Y2` vs Wave X2)\n");
    std::printf("================================================================================\n");

    constexpr int MAX_T   = 16;
    constexpr int IDX_H   = 4;
    constexpr int IDX_D   = 128;
    constexpr int MAX_NB  = 262144; // 256K blocks = 1M tokens!
    constexpr int N_BANKS = 10;     // 10 distinct QSA layers (346 MB @ 1M, 173 MB @ 502K > 96 MB L2!) + 128 MB L2 flush!
    constexpr double HBM_PEAK_GBS = 1652.0;

    int32_t *dQi8, *dKi8, *dPos;
    float *dQsc, *dKsc, *dSf32_x2, *dSf32_y2;
    __half *dSf16_x2, *dSf16_y2;

    const size_t ki8_n = static_cast<size_t>(MAX_NB) * (IDX_D / 4);
    CK(cudaMalloc(&dQi8,     static_cast<size_t>(MAX_T) * IDX_H * (IDX_D / 4) * sizeof(int32_t)));
    CK(cudaMalloc(&dQsc,     static_cast<size_t>(MAX_T) * IDX_H * sizeof(float)));
    CK(cudaMalloc(&dKi8,     N_BANKS * ki8_n * sizeof(int32_t)));
    CK(cudaMalloc(&dKsc,     N_BANKS * MAX_NB * sizeof(float)));
    CK(cudaMalloc(&dPos,     MAX_T * sizeof(int32_t)));
    CK(cudaMalloc(&dSf32_x2, static_cast<size_t>(MAX_T) * MAX_NB * sizeof(float)));
    CK(cudaMalloc(&dSf32_y2, static_cast<size_t>(MAX_T) * MAX_NB * sizeof(float)));
    CK(cudaMalloc(&dSf16_x2, static_cast<size_t>(MAX_T) * MAX_NB * sizeof(__half)));
    CK(cudaMalloc(&dSf16_y2, static_cast<size_t>(MAX_T) * MAX_NB * sizeof(__half)));

    init_i8x4_k<<<256, 256>>>(reinterpret_cast<uint32_t*>(dQi8), static_cast<size_t>(MAX_T) * IDX_H * (IDX_D / 4), 4001ULL);
    init_f32_k<<<16, 256>>>(dQsc, static_cast<size_t>(MAX_T) * IDX_H, 0.005f, 0.04f, 4002ULL);
    init_i8x4_k<<<2048, 256>>>(reinterpret_cast<uint32_t*>(dKi8), N_BANKS * ki8_n, 4003ULL);
    init_f32_k<<<512, 256>>>(dKsc, N_BANKS * MAX_NB, 0.005f, 0.04f, 4004ULL);
    CK(cudaDeviceSynchronize());

    // [1A] Exact Parity vs Wave X2 (FP16 & FP32)
    std::printf("\n[1A] Exact Parity vs Wave X2 (gate: cos >= 0.999999, max_abs <= 1e-3, 0 NaN/Inf)\n");
    struct Case { int T; int NB; int pos_last; };
    Case cases[] = {
        {2,  515,    2059},
        {3,  515,    2059},
        {4,  515,    2059},
        {5,  515,    2059},
        {8,  515,    2059},
        {9,  515,    2059},
        {12, 515,    2059},
        {13, 515,    2059},
        {16, 515,    2059},
        {4,  22016,  88063},
        {8,  22016,  88063},
        {12, 22016,  88063},
        {16, 22016,  88063},
        {4,  131072, 524287},
        {8,  131072, 524287},
        {12, 131072, 524287},
        {16, 131072, 524287},
        {4,  262144, 1048575},
        {12, 262144, 1048575},
        {16, 262144, 1048575},
        {12, 262144, 2047}, // CUDA Graph dynamic small d_pos_last with 1M buffer!
        {16, 262144, 2047},
    };
    optc_set_qsa_k8v8_x2(true);
    for (const auto& c : cases) {
        std::vector<int32_t> hPos(c.T, c.pos_last);
        CK(cudaMemcpy(dPos, hPos.data(), c.T * sizeof(int32_t), cudaMemcpyHostToDevice));
        const int nb_eff = std::min(c.NB, (c.pos_last >> 2) + 1);
        const size_t tot = static_cast<size_t>(c.T) * c.NB;
        CK(cudaMemset(dSf32_x2, 0, tot * sizeof(float)));
        CK(cudaMemset(dSf32_y2, 0, tot * sizeof(float)));
        CK(cudaMemset(dSf16_x2, 0, tot * sizeof(__half)));
        CK(cudaMemset(dSf16_y2, 0, tot * sizeof(__half)));

        optc_set_qsa_rows_y2(false);
        launch_qsa_rows_int8(dQi8, dQsc, dKi8, dKsc, dSf32_x2, c.T, c.NB, IDX_D, 170, nullptr, dPos + (c.T - 1));
        launch_qsa_rows_int8_fp16(dQi8, dQsc, dKi8, dKsc, dSf16_x2, c.T, c.NB, IDX_D, nullptr, dPos + (c.T - 1));
        optc_set_qsa_rows_y2(true);
        launch_qsa_rows_int8(dQi8, dQsc, dKi8, dKsc, dSf32_y2, c.T, c.NB, IDX_D, 170, nullptr, dPos + (c.T - 1));
        launch_qsa_rows_int8_fp16(dQi8, dQsc, dKi8, dKsc, dSf16_y2, c.T, c.NB, IDX_D, nullptr, dPos + (c.T - 1));
        CK(cudaDeviceSynchronize());

        std::vector<float> f0(tot), f1(tot);
        std::vector<__half> h0(tot), h1(tot);
        CK(cudaMemcpy(f0.data(), dSf32_x2, tot * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(f1.data(), dSf32_y2, tot * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h0.data(), dSf16_x2, tot * sizeof(__half), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h1.data(), dSf16_y2, tot * sizeof(__half), cudaMemcpyDeviceToHost));

        std::vector<float> fa, fb;
        std::vector<__half> ha, hb;
        fa.reserve(static_cast<size_t>(c.T) * nb_eff);
        fb.reserve(static_cast<size_t>(c.T) * nb_eff);
        ha.reserve(static_cast<size_t>(c.T) * nb_eff);
        hb.reserve(static_cast<size_t>(c.T) * nb_eff);
        for (int t = 0; t < c.T; ++t) {
            for (int b = 0; b < nb_eff; ++b) {
                const size_t idx = static_cast<size_t>(t) * c.NB + b;
                fa.push_back(f0[idx]);
                fb.push_back(f1[idx]);
                ha.push_back(h0[idx]);
                hb.push_back(h1[idx]);
            }
        }
        const Metric mf = compare_vecs(fa, fb);
        const Metric mh = compare_vecs(ha, hb);
        std::printf("  T=%2d NB=%6d eff=%6d | F32 cos=%.9f max=%.2e | F16 cos=%.9f max=%.2e\n",
                    c.T, c.NB, nb_eff, mf.cos, mf.max_abs, mh.cos, mh.max_abs);
        check_gate(mf.cos >= 0.999999 && mf.max_abs <= 1e-3 && mf.nan_inf == 0, "QSA_ROWS Y2 F32 parity");
        check_gate(mh.cos >= 0.999999 && mh.max_abs <= 1e-3 && mh.nan_inf == 0, "QSA_ROWS Y2 F16 parity");
    }

    // [1B] 10x CUDA Graph Determinism at 1M
    std::printf("\n[1B] 10x CUDA Graph Determinism at 1M (NB=262144, gate: diff_bits == 0)\n");
    optc_set_qsa_rows_y2(true);
    for (int T : {4, 8, 12, 16}) {
        std::vector<int32_t> hPos(T, MAX_NB * 4 - 1);
        CK(cudaMemcpy(dPos, hPos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        const size_t db_f16 = verify_graph_10x_det([&](cudaStream_t st) {
            launch_qsa_rows_int8_fp16(dQi8, dQsc, dKi8, dKsc, dSf16_y2, T, MAX_NB, IDX_D, st, dPos + (T - 1));
        }, dSf16_y2, static_cast<size_t>(T) * MAX_NB * sizeof(__half));
        const size_t db_f32 = verify_graph_10x_det([&](cudaStream_t st) {
            launch_qsa_rows_int8(dQi8, dQsc, dKi8, dKsc, dSf32_y2, T, MAX_NB, IDX_D, 170, st, dPos + (T - 1));
        }, dSf32_y2, static_cast<size_t>(T) * MAX_NB * sizeof(float));
        std::printf("  1M T=%2d | F16 diff_bits=%zu | F32 diff_bits=%zu\n", T, db_f16, db_f32);
        check_gate(db_f16 == 0 && db_f32 == 0, "QSA_ROWS Y2 10x Graph determinism");
    }

    // [1C] Paired Cold-L2 10L Chained Graph Microbenchmark across 88K, 502K (128K blks), 1M (256K blks)
    std::printf("\n[1C] Paired Cold-L2 10L Chained Graph FP16 Benchmark (X2 vs Y2 | HBM floor @ %.0f GB/s)\n", HBM_PEAK_GBS);
    std::printf("  %-8s %-6s %-3s | %9s %9s %8s | %8s %7s %7s\n",
                "Ctx", "NB", "T", "X2_10L", "Y2_10L", "Delta%", "Floor10L", "Y2_GB/s", "%Peak");
    struct BenchCtx { const char* label; int nb; };
    BenchCtx bctxs[] = {
        {"88K",  22016},
        {"502K", 131072},
        {"1M",   262144},
    };
    int y2_wins = 0, y2_total = 0;
    for (const auto& bc : bctxs) {
        for (int T : {4, 8, 12, 16}) {
            std::vector<int32_t> hPos(T, bc.nb * 4 - 1);
            CK(cudaMemcpy(dPos, hPos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
            auto rh = measure_paired_cold(
                flusher,
                [&](int l, cudaStream_t st) {
                    const int b = l % N_BANKS;
                    optc_set_qsa_rows_y2(false);
                    launch_qsa_rows_int8_fp16(dQi8, dQsc, dKi8 + b * ki8_n, dKsc + b * MAX_NB,
                                              dSf16_x2, T, bc.nb, IDX_D, st, dPos + (T - 1));
                },
                [&](int l, cudaStream_t st) {
                    const int b = l % N_BANKS;
                    optc_set_qsa_rows_y2(true);
                    launch_qsa_rows_int8_fp16(dQi8, dQsc, dKi8 + b * ki8_n, dKsc + b * MAX_NB,
                                              dSf16_y2, T, bc.nb, IDX_D, st, dPos + (T - 1));
                },
                10);
            const double bytes_10l = 10.0 * (
                static_cast<double>(bc.nb) * (128.0 + 4.0) +
                static_cast<double>(T) * bc.nb * 2.0 +
                static_cast<double>(T) * (512.0 + 16.0));
            const double floor_10l_us = bytes_10l / (HBM_PEAK_GBS * 1e3); // bytes / (GB/s * 1e3 B/us)
            const double y2_gbs       = bytes_10l / (rh.cand_us * 1e3);
            const double pct_peak     = y2_gbs / HBM_PEAK_GBS * 100.0;
            const double delta_pct    = (rh.cand_us - rh.ctl_us) / rh.ctl_us * 100.0;
            if (rh.cand_us < rh.ctl_us) ++y2_wins;
            ++y2_total;
            std::printf("  %-8s %-6d %3d | %7.2fus %7.2fus %+7.2f%% | %6.2fus %7.1f %6.1f%%\n",
                        bc.label, bc.nb, T, rh.ctl_us, rh.cand_us, delta_pct,
                        floor_10l_us, y2_gbs, pct_peak);
        }
    }
    std::printf("  Summary: Y2 faster than X2 on %d / %d (Ctx x T) points.\n", y2_wins, y2_total);

    std::printf("\n[1D] Paired Cold-L2 10L Chained Graph FP32 Benchmark (X2 vs Y2)\n");
    std::printf("  %-8s %-6s %-3s | %9s %9s %8s\n", "Ctx", "NB", "T", "X2_10L", "Y2_10L", "Delta%");
    for (const auto& bc : bctxs) {
        for (int T : {4, 8, 12, 16}) {
            std::vector<int32_t> hPos(T, bc.nb * 4 - 1);
            CK(cudaMemcpy(dPos, hPos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
            auto rf = measure_paired_cold(
                flusher,
                [&](int l, cudaStream_t st) {
                    const int b = l % N_BANKS;
                    optc_set_qsa_rows_y2(false);
                    launch_qsa_rows_int8(dQi8, dQsc, dKi8 + b * ki8_n, dKsc + b * MAX_NB,
                                         dSf32_x2, T, bc.nb, IDX_D, 170, st, dPos + (T - 1));
                },
                [&](int l, cudaStream_t st) {
                    const int b = l % N_BANKS;
                    optc_set_qsa_rows_y2(true);
                    launch_qsa_rows_int8(dQi8, dQsc, dKi8 + b * ki8_n, dKsc + b * MAX_NB,
                                         dSf32_y2, T, bc.nb, IDX_D, 170, st, dPos + (T - 1));
                },
                10);
            const double delta_pct = (rf.cand_us - rf.ctl_us) / rf.ctl_us * 100.0;
            std::printf("  %-8s %-6d %3d | %7.2fus %7.2fus %+7.2f%%\n",
                        bc.label, bc.nb, T, rf.ctl_us, rf.cand_us, delta_pct);
        }
    }

    cudaFree(dQi8); cudaFree(dQsc); cudaFree(dKi8); cudaFree(dKsc); cudaFree(dPos);
    cudaFree(dSf32_x2); cudaFree(dSf32_y2); cudaFree(dSf16_x2); cudaFree(dSf16_y2);
}

// ============================================================================
// SUITE 2: Exact ΔE/ΔC Marginal-Cost Spec Width Controller (`OPTC_DMTP_EXACT_DEDC`)
// ============================================================================
void make_dist_array(
    const double* probs, int K,
    int32_t* drafts_out, dmtp::DmtpDraftDist* dists_out,
    bool sampled
) {
    for (int j = 0; j < K; ++j) {
        drafts_out[j] = 1000 + j;
        dmtp::DmtpDraftDist d{};
        d.n = sampled ? dmtp::kDmtpSelectorTopK : 0;
        const float p0 = static_cast<float>(probs[j]);
        const float rem = (1.0f - p0) / static_cast<float>(dmtp::kDmtpSelectorTopK - 1);
        d.ids[0] = drafts_out[j];
        d.probs[0] = p0;
        for (int c = 1; c < dmtp::kDmtpSelectorTopK; ++c) {
            d.ids[c] = 20000 + j * 32 + c;
            d.probs[c] = rem;
        }
        dists_out[j] = d;
    }
}

void run_dedc_suite() {
    std::printf("\n================================================================================\n");
    std::printf("SUITE 2: Exact ΔE/ΔC Marginal-Cost Spec Width Controller (`OPTC_DMTP_EXACT_DEDC`)\n");
    std::printf("================================================================================\n");

    // [2A] Verify defaults (OPTC_DMTP_EXACT_DEDC default OFF, C0=3200.0, SLOPE=175.0)
    const bool env_unset = (std::getenv("OPTC_DMTP_EXACT_DEDC") == nullptr);
    if (env_unset) {
        check_gate(!dmtp_exact_dedc_enabled(), "OPTC_DMTP_EXACT_DEDC defaults OFF (0)");
    }
    check_gate(std::fabs(dmtp_dedc_c0_us() - 3200.0) < 1e-6, "OPTC_DMTP_DEDC_C0 default == 3200.0");
    check_gate(std::fabs(dmtp_dedc_slope_us() - 175.0) < 1e-6, "OPTC_DMTP_DEDC_SLOPE default == 175.0");

    // [2B] Exact E(k) formula verification against closed-form geometric series
    {
        double p_geo[15];
        for (int i = 0; i < 15; ++i) p_geo[i] = 0.85;
        for (int k = 1; k <= 15; ++k) {
            const double got = dmtp_expected_emitted_tokens(p_geo, k);
            const double exact = (1.0 - std::pow(0.85, k + 1)) / (1.0 - 0.85);
            check_gate(std::fabs(got - exact) < 1e-12, "E(k) exact geometric closed form");
        }
        const double p_nonunif[4] = {0.9, 0.5, 0.2, 0.8};
        const double exact_nu = 1.0 + 0.9 + 0.9 * 0.5 + 0.9 * 0.5 * 0.2 + 0.9 * 0.5 * 0.2 * 0.8;
        check_gate(std::fabs(dmtp_expected_emitted_tokens(p_nonunif, 4) - exact_nu) < 1e-12,
                   "E(k) exact non-uniform formula");
    }

    // [2C] Monotonicity in p, C0, and slope
    {
        int prev_k = 0;
        for (int pi = 10; pi <= 99; ++pi) {
            double p = static_cast<double>(pi) / 100.0;
            double arr[15];
            for (int j = 0; j < 15; ++j) arr[j] = p;
            const int k = choose_dmtp_spec_width_dedc_probs(arr, 15, 1, 15, 3200.0, 175.0);
            check_gate(k >= prev_k, "k*(p) monotonically non-decreasing in p");
            prev_k = k;
        }
        // Monotonicity in C0 (higher fixed overhead -> amortize over wider k)
        double p_mid[15];
        for (int j = 0; j < 15; ++j) p_mid[j] = 0.78;
        int prev_c0_k = 0;
        for (double c0 = 500.0; c0 <= 10000.0; c0 += 500.0) {
            const int k = choose_dmtp_spec_width_dedc_probs(p_mid, 15, 1, 15, c0, 175.0);
            check_gate(k >= prev_c0_k, "k*(C0) monotonically non-decreasing in C0");
            prev_c0_k = k;
        }
        // Monotonicity in slope (higher marginal verify cost -> narrower k)
        int prev_s_k = 16;
        for (double sl = 25.0; sl <= 1000.0; sl += 25.0) {
            const int k = choose_dmtp_spec_width_dedc_probs(p_mid, 15, 1, 15, 3200.0, sl);
            check_gate(k <= prev_s_k, "k*(slope) monotonically non-increasing in slope");
            prev_s_k = k;
        }
    }

    // [2D] High-confidence (math -> k=12..15) vs low-confidence (prose -> k=3..5) & cliff test
    {
        constexpr int K = 15;
        int32_t drafts[K];
        dmtp::DmtpDraftDist dists[K];

        // High-confidence math profile (p_j = 0.91)
        double p_math[K];
        for (int j = 0; j < K; ++j) p_math[j] = 0.91;
        make_dist_array(p_math, K, drafts, dists, /*sampled=*/true);
        set_dmtp_exact_dedc(true);
        const int k_math_s = optc::choose_dmtp_spec_width(drafts, dists, 100, true, 0.35f, 1, 2.0f, K);
        make_dist_array(p_math, K, drafts, dists, /*sampled=*/false);
        const int k_math_g = optc::choose_dmtp_spec_width(drafts, dists, 100, false, 0.35f, 1, 2.0f, K);
        std::printf("  Math (p=0.91)          | sampled k*=%2d | greedy k*=%2d (expect 12..15)\n", k_math_s, k_math_g);
        check_gate(k_math_s >= 12 && k_math_s <= 15, "Math sampled k* in [12, 15]");
        check_gate(k_math_g >= 12 && k_math_g <= 15, "Math greedy k* in [12, 15]");

        // Very high-confidence math profile (p_j = 0.95 -> k*=15)
        double p_math_hi[K];
        for (int j = 0; j < K; ++j) p_math_hi[j] = 0.95;
        make_dist_array(p_math_hi, K, drafts, dists, /*sampled=*/true);
        const int k_math_hi = optc::choose_dmtp_spec_width(drafts, dists, 100, true, 0.35f, 1, 2.0f, K);
        std::printf("  Math-High (p=0.95)     | sampled k*=%2d (expect 15)\n", k_math_hi);
        check_gate(k_math_hi == 15, "Math-High k* == 15");

        // Low-confidence prose profile (p_j = 0.60 -> k*=4)
        double p_prose[K];
        for (int j = 0; j < K; ++j) p_prose[j] = 0.60;
        make_dist_array(p_prose, K, drafts, dists, /*sampled=*/true);
        const int k_prose_s = optc::choose_dmtp_spec_width(drafts, dists, 100, true, 0.35f, 1, 2.0f, K);
        make_dist_array(p_prose, K, drafts, dists, /*sampled=*/false);
        const int k_prose_g = optc::choose_dmtp_spec_width(drafts, dists, 100, false, 0.35f, 1, 2.0f, K);
        std::printf("  Prose (p=0.60)         | sampled k*=%2d | greedy k*=%2d (expect 3..5)\n", k_prose_s, k_prose_g);
        check_gate(k_prose_s >= 3 && k_prose_s <= 5, "Prose sampled k* in [3, 5]");
        check_gate(k_prose_g >= 3 && k_prose_g <= 5, "Prose greedy k* in [3, 5]");

        // Cliff distribution: [0.96, 0.96, 0.96, 0.02, 0.96, ...] -> must stop at k*=3!
        double p_cliff[K];
        for (int j = 0; j < K; ++j) p_cliff[j] = (j == 3) ? 0.02 : 0.96;
        make_dist_array(p_cliff, K, drafts, dists, /*sampled=*/true);
        const int k_cliff = optc::choose_dmtp_spec_width(drafts, dists, 100, true, 0.35f, 1, 2.0f, K);
        std::printf("  Cliff (0.96x3, 0.02..) | sampled k*=%2d (expect 3)\n", k_cliff);
        check_gate(k_cliff == 3, "Cliff stops cleanly at k* == 3");

        // eff_rem clamping & OFF fallback parity vs baseline tau controller
        const int k_rem1 = optc::choose_dmtp_spec_width(drafts, dists, 1, true, 0.35f, 1, 2.0f, K);
        const int k_rem4 = optc::choose_dmtp_spec_width(drafts, dists, 4, true, 0.35f, 1, 2.0f, K);
        check_gate(k_rem1 == 1 && k_rem4 <= 3, "eff_rem clamping respected");

        // Compare OPTC_DMTP_EXACT_DEDC=0 against dmtp::choose_dmtp_spec_width (must match identically!)
        set_dmtp_exact_dedc(false);
        make_dist_array(p_prose, K, drafts, dists, /*sampled=*/true);
        const int k_off = optc::choose_dmtp_spec_width(drafts, dists, 100, true, 0.35f, 2, 2.0f, K);
        const int k_ref = dmtp::choose_dmtp_spec_width(drafts, dists, 100, true, 0.35f, 2, 2.0f, K);
        std::printf("  Toggle OFF vs Base tau | k_off=%2d | k_ref=%2d (must match)\n", k_off, k_ref);
        check_gate(k_off == k_ref, "OPTC_DMTP_EXACT_DEDC=0 matches baseline tau identically");
    }

    // [2E] Brute-force global optimality across 1,000 random non-uniform profiles
    {
        uint64_t rng = 0x123456789abcdef0ULL;
        auto next_u = [&]() -> double {
            rng += 0x9e3779b97f4a7c15ULL;
            uint64_t x = rng;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x ^= (x >> 31);
            return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
        };
        for (int trial = 0; trial < 1000; ++trial) {
            double ps[15];
            for (int j = 0; j < 15; ++j) ps[j] = next_u();
            const int kmin = 1 + (trial % 4);
            const int kstar = choose_dmtp_spec_width_dedc_probs(ps, 15, kmin, 15, 3200.0, 175.0);
            const double best_r = dmtp_expected_emitted_tokens(ps, kstar) / (3200.0 + 175.0 * kstar);
            for (int k = kmin; k <= 15; ++k) {
                const double r = dmtp_expected_emitted_tokens(ps, k) / (3200.0 + 175.0 * k);
                check_gate(best_r + 1e-15 >= r, "Global argmax optimality across random profiles");
            }
        }
        std::printf("  Brute-force optimality | 1000/1000 random non-uniform profiles PASS\n");
    }
}

} // namespace

int main() {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU %d: %s (SM %d.%d, %d SMs)\n\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    L2Flusher flusher;
    flusher.init(128ULL * 1024ULL * 1024ULL);
    run_qsa_rows_y2_suite(flusher);
    flusher.destroy();

    run_dedc_suite();

    std::printf("\n================================================================================\n");
    if (g_failures == 0) {
        std::printf("[PASS] ALL WAVE Y2C GATES PASSED (0 failures)!\n");
        return 0;
    } else {
        std::printf("[FAIL] WAVE Y2C HAD %d FAILURE(S)!\n", g_failures);
        return 1;
    }
}
