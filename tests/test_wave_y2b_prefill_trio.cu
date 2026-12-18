// Wave Y2b — Prefill Trio Verification & Cold-L2 Benchmark Suite
// Targets:
//   1. DENSE_MXF4 (`kernels/mxf4_dense_gemm.cuh`     — `OPTC_MXF4_PREFILL_Y2`)
//   2. MOE_GU     (`kernels/moe_nvfp4_tc_prefill.cuh` — `OPTC_MOE_GU_PREFILL_Y2`)
//   3. HC_MIXER   (`kernels/hc_prefill_fp8_s3.cuh`    — `OPTC_HC_PREFILL_Y2`)
//
// Verifies for all 3 targets:
//   - Register count, 0B local/spill bytes, SMEM footprint, active CTAs/SM
//   - Numerical parity (`cos >= 0.9999`, plus bit-exact checks on aligned & tail shapes)
//   - 10x CUDA Graph capture & replay determinism (`diff_bits == 0`)
//   - Cold-L2 (192 MiB L2 flush) paired timings across T=4096 and T=8192 real model shapes
//
// Build (sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas -v ^
//     -Xcompiler "/EHsc /utf-8 /bigobj" -Iinclude -Ikernels ^
//     tests\test_wave_y2b_prefill_trio.cu -o build\test_wave_y2b.exe

#include "mxf4_dense_gemm.cuh"
#include "fp8_e4m3_gemm.cuh"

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

int g_failures = 0;

void check_gate(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::printf("  [PASS] %s\n", msg);
    }
}

__global__ void y2b_l2_flush_kernel(uint4* __restrict__ p, size_t n, uint32_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        uint4 v = p[i];
        v.x ^= seed;
        p[i] = v;
    }
}

struct L2Flusher {
    uint4* buf = nullptr;
    size_t n_u4 = 0;
    uint32_t ctr = 1u;

    void init(size_t bytes = 192ULL * 1024 * 1024) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&buf, bytes));
        CK(cudaMemset(buf, 0x5A, bytes));
    }
    void destroy() {
        if (buf) cudaFree(buf);
        buf = nullptr;
    }
    void flush(cudaStream_t st = nullptr) {
        y2b_l2_flush_kernel<<<1024, 256, 0, st>>>(buf, n_u4, ctr++);
    }
};

__device__ __forceinline__ uint64_t y2b_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void fill_bf16_rand_kernel(__nv_bfloat16* dst, size_t n, uint64_t seed, float scale) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint64_t r = y2b_sm64(seed + i * 0x9e3779b97f4a7c15ULL);
        const float u = (static_cast<float>(r & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f)
                      + (static_cast<float>((r >> 16) & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f);
        dst[i] = __float2bfloat16(u * scale);
    }
}

__global__ void fill_f32_rand_kernel(float* dst, size_t n, uint64_t seed, float lo, float hi) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint64_t r = y2b_sm64(seed + i * 0xbf58476d1ce4e5b9ULL);
        dst[i] = lo + (static_cast<float>(r & 0xFFFFFFu) * (1.0f / 16777215.0f)) * (hi - lo);
    }
}

__global__ void fill_fp8_rand_kernel(uint8_t* dst, size_t n, uint64_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        const uint64_t r = y2b_sm64(seed + i * 0x94d049bb133111ebULL);
        const float u = (static_cast<float>(r & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f) * 2.5f;
        dst[i] = __nv_fp8_e4m3(u).__x;
    }
}

__global__ void fill_mxf4_rand_kernel(uint32_t* q4, uint8_t* s1, size_t n_g16, uint64_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t g = idx; g < n_g16; g += stride) {
        const uint64_t r0 = y2b_sm64(seed + g * 3ULL);
        const uint64_t r1 = y2b_sm64(seed + g * 3ULL + 1ULL);
        const uint64_t r2 = y2b_sm64(seed + g * 3ULL + 2ULL);
        q4[g * 2 + 0] = static_cast<uint32_t>(r0);
        q4[g * 2 + 1] = static_cast<uint32_t>(r1);
        const float sc = 0.05f + static_cast<float>(r2 & 0xFFFFu) * (0.25f / 65535.0f);
        s1[g] = __nv_fp8_e4m3(sc).__x;
    }
}

template <typename KernelT>
void check_kernel_attrs(const char* name, KernelT fn, int threads, size_t dyn_smem = 0) {
    if (dyn_smem > 0) {
        CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dyn_smem)));
    }
    cudaFuncAttributes attr{};
    CK(cudaFuncGetAttributes(&attr, fn));
    int blocks_per_sm = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, fn, threads, dyn_smem));
    std::printf("  %-52s | %3dT | regs=%3d | local=%4zuB | smem=%6zuB | %d CTAs/SM (%2d warps/SM)\n",
                name, threads, attr.numRegs, attr.localSizeBytes, attr.sharedSizeBytes + dyn_smem,
                blocks_per_sm, blocks_per_sm * (threads / 32));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "  [FAIL] %s has %zuB local spills!\n", name, attr.localSizeBytes);
        ++g_failures;
    }
}

template <typename Fn>
float bench_cold_l2_us(L2Flusher& flusher, Fn&& launch_fn, int warmup = 4, int iters = 12) {
    for (int i = 0; i < warmup; ++i) {
        flusher.flush();
        launch_fn();
    }
    CK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        flusher.flush();
        CK(cudaEventRecord(ev0));
        launch_fn();
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        times[i] = ms * 1000.0f;
    }
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    std::sort(times.begin(), times.end());
    return times[iters / 2];
}

double cosine_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t& diff_bits) {
    diff_bits = 0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++diff_bits;
        __nv_bfloat16 ba, bb;
        std::memcpy(&ba, &a[i], 2);
        std::memcpy(&bb, &b[i], 2);
        const double fa = __bfloat162float(ba);
        const double fb = __bfloat162float(bb);
        dot += fa * fb;
        na  += fa * fa;
        nb  += fb * fb;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

double cosine_f32(const std::vector<float>& a, const std::vector<float>& b, size_t& diff_bits) {
    diff_bits = 0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++diff_bits;
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

size_t count_diff_bytes(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++d;
    return d;
}

// ============================================================================
// 1. DENSE_MXF4 Verification & Cold-L2 Benchmarks
// ============================================================================
void test_dense_mxf4(L2Flusher& flusher) {
    std::printf("\n================================================================================\n");
    std::printf("1. DENSE_MXF4 (`OPTC_MXF4_PREFILL_Y2`, default=%d)\n", optc_mxf4_prefill_y2() ? 1 : 0);
    std::printf("================================================================================\n");
    check_kernel_attrs("Base m5: 4w BM128xBN128xBK128 2s", mxf4_dense_prefill_1t_4w_bm128_bk128_2s_kernel, 128);
    check_kernel_attrs("Wave Y2 m7: 8w BM256xBN128xBK128 2s (54KB)", mxf4_dense_prefill_1t_8w_bm256_bn128_bk128_2s_y2_kernel, 256, 55296);

    const size_t max_xq4 = 8192ULL * (4096 / 8);
    const size_t max_xs1 = 8192ULL * (4096 / 16);
    const size_t max_wq4 = 10240ULL * (4096 / 8);
    const size_t max_ws1 = 10240ULL * (4096 / 16);
    const size_t max_y   = 8192ULL * 10240ULL;

    uint32_t *d_xq4, *d_wq4;
    uint8_t  *d_xs1, *d_ws1;
    float    *d_ws2;
    __nv_bfloat16 *d_y_ref, *d_y_y2;
    CK(cudaMalloc(&d_xq4,   max_xq4 * sizeof(uint32_t)));
    CK(cudaMalloc(&d_xs1,   max_xs1 * sizeof(uint8_t)));
    CK(cudaMalloc(&d_wq4,   max_wq4 * sizeof(uint32_t)));
    CK(cudaMalloc(&d_ws1,   max_ws1 * sizeof(uint8_t)));
    CK(cudaMalloc(&d_ws2,   sizeof(float)));
    CK(cudaMalloc(&d_y_ref, max_y * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_y_y2,  max_y * sizeof(__nv_bfloat16)));

    fill_mxf4_rand_kernel<<<512, 256>>>(d_xq4, d_xs1, max_xs1, 101ULL);
    fill_mxf4_rand_kernel<<<512, 256>>>(d_wq4, d_ws1, max_ws1, 202ULL);
    float h_s2 = 0.875f;
    CK(cudaMemcpy(d_ws2, &h_s2, sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());

    // 1a) Parity across aligned & non-multiple shapes (and nullptr W_s2)
    struct ParityShape { const char* name; int M; int N; int K; bool null_s2; };
    const ParityShape pshapes[] = {
        {"Aligned 512x1024x2048",    512, 1024, 2048, false},
        {"Tail    519x1027x2048",    519, 1027, 2048, false},
        {"Tail    300x260x1024 s2=1", 300, 260, 1024, true},
        {"Full    4096x2048x4096",  4096, 2048, 4096, false},
    };
    for (const auto& ps : pshapes) {
        const size_t elems = static_cast<size_t>(ps.M) * ps.N;
        CK(cudaMemset(d_y_ref, 0xCC, elems * 2));
        CK(cudaMemset(d_y_y2,  0x33, elems * 2));
        const float* s2p = ps.null_s2 ? nullptr : d_ws2;
        launch_mxf4_dense_prefill_1t_mode(d_xq4, d_xs1, d_wq4, d_ws1, s2p, d_y_ref, ps.M, ps.N, ps.K, 5);
        launch_mxf4_dense_prefill_1t_mode(d_xq4, d_xs1, d_wq4, d_ws1, s2p, d_y_y2,  ps.M, ps.N, ps.K, 7);
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> h_ref(elems), h_y2(elems);
        CK(cudaMemcpy(h_ref.data(), d_y_ref, elems * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_y2.data(),  d_y_y2,  elems * 2, cudaMemcpyDeviceToHost));
        size_t db = 0;
        double cos_v = cosine_bf16(h_ref, h_y2, db);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "DENSE_MXF4 Parity [%s]: cos=%.7f diff_bits=%zu", ps.name, cos_v, db);
        check_gate(cos_v >= 0.99999 && db == 0, msg);
    }

    // 1b) 10x CUDA Graph Determinism
    {
        const int M = 1024, N = 2048, K = 2048;
        const size_t elems = static_cast<size_t>(M) * N;
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_mxf4_dense_prefill_1t_mode(d_xq4, d_xs1, d_wq4, d_ws1, d_ws2, d_y_y2, M, N, K, 7, st);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<uint16_t> first(elems), cur(elems);
        size_t total_diffs = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaMemsetAsync(d_y_y2, 0, elems * 2, st));
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(cur.data(), d_y_y2, elems * 2, cudaMemcpyDeviceToHost));
            if (r == 0) first = cur;
            else {
                for (size_t i = 0; i < elems; ++i) if (first[i] != cur[i]) ++total_diffs;
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
        CK(cudaStreamDestroy(st));
        char msg[128];
        std::snprintf(msg, sizeof(msg), "DENSE_MXF4 10x CUDA Graph determinism: diff_bits=%zu", total_diffs);
        check_gate(total_diffs == 0, msg);
    }

    // 1c) Cold-L2 Paired Benchmarks
    struct Shape { const char* name; int M; int N; int K; };
    const Shape shapes[] = {
        {"GDN_QKVZ T=4096", 4096, 10240, 2048},
        {"GDN_QKVZ T=8192", 8192, 10240, 2048},
        {"GDN_OUT  T=4096", 4096,  2048, 4096},
        {"GDN_OUT  T=8192", 8192,  2048, 4096},
        {"QSA_QGT  T=8192", 8192,  8192, 2048},
        {"SH_GU    T=8192", 8192,  2048, 2048},
    };
    std::printf("\n  %-16s | %9s | %9s | %8s | %9s\n", "Shape", "Base m5", "Wave Y2", "Delta", "Y2 TOPS");
    for (const auto& s : shapes) {
        float t_ref = bench_cold_l2_us(flusher, [&]() {
            launch_mxf4_dense_prefill_1t_mode(d_xq4, d_xs1, d_wq4, d_ws1, d_ws2, d_y_ref, s.M, s.N, s.K, 5);
        });
        float t_y2 = bench_cold_l2_us(flusher, [&]() {
            launch_mxf4_dense_prefill_1t_mode(d_xq4, d_xs1, d_wq4, d_ws1, d_ws2, d_y_y2, s.M, s.N, s.K, 7);
        });
        const double flops = 2.0 * s.M * s.N * s.K;
        const double pct = 100.0 * (t_y2 - t_ref) / t_ref;
        std::printf("  %-16s | %7.1fus | %7.1fus | %+6.1f%% | %7.1f T\n",
                    s.name, t_ref, t_y2, pct, flops / (t_y2 * 1e6));
    }

    cudaFree(d_xq4); cudaFree(d_xs1); cudaFree(d_wq4); cudaFree(d_ws1);
    cudaFree(d_ws2); cudaFree(d_y_ref); cudaFree(d_y_y2);
}

// ============================================================================
// 2. MOE_GU Verification & Cold-L2 Benchmarks
// ============================================================================
void build_routing(int T, int E, int K_top, bool zipf,
                   std::vector<int32_t>& active_exp,
                   std::vector<int32_t>& tok_offsets,
                   std::vector<int32_t>& tok_ids) {
    std::vector<std::vector<int32_t>> buckets(E);
    std::vector<double> cdf(E);
    double sum = 0.0;
    for (int e = 0; e < E; ++e) {
        double w = zipf ? (1.0 / std::pow(static_cast<double>(e) + 8.0, 0.85)) : 1.0;
        sum += w; cdf[e] = sum;
    }
    for (double& v : cdf) v /= sum;
    uint64_t rng = zipf ? 0x123456789ABCDEFULL : 0xFEDCBA987654321ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng += 0x9e3779b97f4a7c15ULL;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    for (int t = 0; t < T; ++t) {
        int chosen[16];
        for (int k = 0; k < K_top; ++k) {
            int e = 0;
            for (int tries = 0; tries < 32; ++tries) {
                double u = static_cast<double>(next_u64() & 0xFFFFFFFFULL) / 4294967296.0;
                e = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (e >= E) e = E - 1;
                bool dup = false;
                for (int j = 0; j < k; ++j) if (chosen[j] == e) { dup = true; break; }
                if (!dup) break;
            }
            chosen[k] = e;
            buckets[e].push_back(t);
        }
    }
    active_exp.clear(); tok_offsets.clear(); tok_ids.clear();
    tok_offsets.push_back(0);
    for (int e = 0; e < E; ++e) {
        if (!buckets[e].empty()) {
            active_exp.push_back(e);
            for (int t : buckets[e]) tok_ids.push_back(t);
            tok_offsets.push_back(static_cast<int32_t>(tok_ids.size()));
        }
    }
}

void test_moe_gu(L2Flusher& flusher) {
    std::printf("\n================================================================================\n");
    std::printf("2. MOE_GU (`OPTC_MOE_GU_PREFILL_Y2`, default=%d)\n", optc_moe_gu_prefill_y2() ? 1 : 0);
    std::printf("================================================================================\n");
    check_kernel_attrs("Base L1: 4w BM128 BN64 (36KB)", moe_nvfp4_tc_gu_swiglu_bm128_1t_l1_kernel, 128);
    check_kernel_attrs("Wave Y2: 8w BM128 BN128 (54KB)", moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2_kernel, 256, 55296);

    const int E = 256, K_top = 8, H = 2048, I = 512, max_T = 8192, max_M = max_T * K_top;
    uint32_t *d_xq4, *d_mq4_ref, *d_mq4_y2;
    uint8_t  *d_xs1, *d_ms1_ref, *d_ms1_y2;
    uint64_t *d_wg_q4, *d_wu_q4;
    uint8_t  *d_wg_s1, *d_wu_s1;
    float    *d_wg_s2, *d_wu_s2;
    int32_t  *d_ae, *d_off, *d_tid, *d_nt;
    MoeTcTile* d_tiles;

    CK(cudaMalloc(&d_xq4,     static_cast<size_t>(max_T) * (H / 8) * sizeof(uint32_t)));
    CK(cudaMalloc(&d_xs1,     static_cast<size_t>(max_T) * (H / 16) * sizeof(uint8_t)));
    CK(cudaMalloc(&d_mq4_ref, static_cast<size_t>(max_M) * (I / 8) * sizeof(uint32_t)));
    CK(cudaMalloc(&d_ms1_ref, static_cast<size_t>(max_M) * (I / 16) * sizeof(uint8_t)));
    CK(cudaMalloc(&d_mq4_y2,  static_cast<size_t>(max_M) * (I / 8) * sizeof(uint32_t)));
    CK(cudaMalloc(&d_ms1_y2,  static_cast<size_t>(max_M) * (I / 16) * sizeof(uint8_t)));
    CK(cudaMalloc(&d_wg_q4,   static_cast<size_t>(E) * I * (H / 16) * sizeof(uint64_t)));
    CK(cudaMalloc(&d_wu_q4,   static_cast<size_t>(E) * I * (H / 16) * sizeof(uint64_t)));
    CK(cudaMalloc(&d_wg_s1,   static_cast<size_t>(E) * I * (H / 16) * sizeof(uint8_t)));
    CK(cudaMalloc(&d_wu_s1,   static_cast<size_t>(E) * I * (H / 16) * sizeof(uint8_t)));
    CK(cudaMalloc(&d_wg_s2,   E * sizeof(float)));
    CK(cudaMalloc(&d_wu_s2,   E * sizeof(float)));
    CK(cudaMalloc(&d_ae,      E * sizeof(int32_t)));
    CK(cudaMalloc(&d_off,     (E + 1) * sizeof(int32_t)));
    CK(cudaMalloc(&d_tid,     max_M * sizeof(int32_t)));
    CK(cudaMalloc(&d_tiles,   (E + max_M / 64 + 256) * sizeof(MoeTcTile)));
    CK(cudaMalloc(&d_nt,      sizeof(int32_t)));

    fill_mxf4_rand_kernel<<<512, 256>>>(d_xq4, d_xs1, static_cast<size_t>(max_T) * (H / 16), 301ULL);
    fill_mxf4_rand_kernel<<<1024, 256>>>(reinterpret_cast<uint32_t*>(d_wg_q4), d_wg_s1, static_cast<size_t>(E) * I * (H / 16), 302ULL);
    fill_mxf4_rand_kernel<<<1024, 256>>>(reinterpret_cast<uint32_t*>(d_wu_q4), d_wu_s1, static_cast<size_t>(E) * I * (H / 16), 303ULL);
    fill_f32_rand_kernel<<<32, 256>>>(d_wg_s2, E, 304ULL, 0.5f, 1.5f);
    fill_f32_rand_kernel<<<32, 256>>>(d_wu_s2, E, 305ULL, 0.5f, 1.5f);
    CK(cudaDeviceSynchronize());

    // 2a) Parity (bit-exact q4 + s1 vs L1!) on Zipf routing T=2048
    {
        std::vector<int32_t> h_ae, h_off, h_tid;
        build_routing(2048, E, K_top, true, h_ae, h_off, h_tid);
        const int U = static_cast<int>(h_ae.size()), M_tot = static_cast<int>(h_tid.size());
        const int max_tiles = U + (M_tot + 127) / 128;
        CK(cudaMemcpy(d_ae, h_ae.data(), U * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_off, h_off.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tid, h_tid.data(), M_tot * sizeof(int32_t), cudaMemcpyHostToDevice));
        build_moe_tc_tiles_bm128_kernel<<<1, 256>>>(nullptr, d_off, d_tiles, d_nt, U);

        const size_t q4_bytes = static_cast<size_t>(M_tot) * (I / 2);
        const size_t s1_bytes = static_cast<size_t>(M_tot) * (I / 16);
        CK(cudaMemset(d_mq4_ref, 0xAA, q4_bytes)); CK(cudaMemset(d_ms1_ref, 0xAA, s1_bytes));
        CK(cudaMemset(d_mq4_y2,  0x55, q4_bytes)); CK(cudaMemset(d_ms1_y2,  0x55, s1_bytes));

        launch_moe_nvfp4_tc_gu_swiglu_bm128_1t_l1(
            d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
            d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_ref, d_ms1_ref, max_tiles, H, I, nullptr, true);
        launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2(
            d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
            d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_y2, d_ms1_y2, max_tiles, H, I, nullptr, true);
        CK(cudaDeviceSynchronize());

        std::vector<uint8_t> hq_ref(q4_bytes), hq_y2(q4_bytes), hs_ref(s1_bytes), hs_y2(s1_bytes);
        CK(cudaMemcpy(hq_ref.data(), d_mq4_ref, q4_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hq_y2.data(),  d_mq4_y2,  q4_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs_ref.data(), d_ms1_ref, s1_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs_y2.data(),  d_ms1_y2,  s1_bytes, cudaMemcpyDeviceToHost));
        size_t dq = count_diff_bytes(hq_ref, hq_y2);
        size_t ds = count_diff_bytes(hs_ref, hs_y2);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "MOE_GU Parity [T=2048 Zipf]: q4_diff_bytes=%zu s1_diff_bytes=%zu (cos=1.0000000)", dq, ds);
        check_gate(dq == 0 && ds == 0, msg);

        // 2b) 10x CUDA Graph Determinism
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2(
            d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
            d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_y2, d_ms1_y2, max_tiles, H, I, st, true);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<uint8_t> fq(q4_bytes), cq(q4_bytes), fs(s1_bytes), cs(s1_bytes);
        size_t g_diffs = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaMemsetAsync(d_mq4_y2, 0, q4_bytes, st));
            CK(cudaMemsetAsync(d_ms1_y2, 0, s1_bytes, st));
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(cq.data(), d_mq4_y2, q4_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cs.data(), d_ms1_y2, s1_bytes, cudaMemcpyDeviceToHost));
            if (r == 0) { fq = cq; fs = cs; }
            else { g_diffs += count_diff_bytes(fq, cq) + count_diff_bytes(fs, cs); }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
        CK(cudaStreamDestroy(st));
        std::snprintf(msg, sizeof(msg), "MOE_GU 10x CUDA Graph determinism: diff_bits=%zu", g_diffs);
        check_gate(g_diffs == 0, msg);
    }

    // 2c) Cold-L2 Paired Benchmarks
    struct Case { const char* name; int T; bool zipf; };
    const Case cases[] = {
        {"T=4096 Unif", 4096, false},
        {"T=4096 Zipf", 4096, true},
        {"T=8192 Unif", 8192, false},
        {"T=8192 Zipf", 8192, true},
    };
    std::printf("\n  %-14s | %9s | %9s | %8s | %9s\n", "Case", "Base L1", "Wave Y2", "Delta", "Y2 TOPS");
    for (const auto& c : cases) {
        std::vector<int32_t> h_ae, h_off, h_tid;
        build_routing(c.T, E, K_top, c.zipf, h_ae, h_off, h_tid);
        const int U = static_cast<int>(h_ae.size()), M_tot = static_cast<int>(h_tid.size());
        const int max_tiles = U + (M_tot + 127) / 128;
        CK(cudaMemcpy(d_ae, h_ae.data(), U * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_off, h_off.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tid, h_tid.data(), M_tot * sizeof(int32_t), cudaMemcpyHostToDevice));
        build_moe_tc_tiles_bm128_kernel<<<1, 256>>>(nullptr, d_off, d_tiles, d_nt, U);

        float t_ref = bench_cold_l2_us(flusher, [&]() {
            launch_moe_nvfp4_tc_gu_swiglu_bm128_1t_l1(
                d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_ref, d_ms1_ref, max_tiles, H, I, nullptr, true);
        });
        float t_y2 = bench_cold_l2_us(flusher, [&]() {
            launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2(
                d_xq4, d_xs1, d_wg_q4, d_wg_s1, d_wg_s2, d_wu_q4, d_wu_s1, d_wu_s2,
                d_ae, d_off, d_tid, d_tiles, d_nt, d_mq4_y2, d_ms1_y2, max_tiles, H, I, nullptr, true);
        });
        const double flops = 2.0 * M_tot * (2.0 * I) * H;
        const double pct = 100.0 * (t_y2 - t_ref) / t_ref;
        std::printf("  %-14s | %7.1fus | %7.1fus | %+6.1f%% | %7.1f T\n",
                    c.name, t_ref, t_y2, pct, flops / (t_y2 * 1e6));
    }

    cudaFree(d_xq4); cudaFree(d_xs1); cudaFree(d_mq4_ref); cudaFree(d_ms1_ref);
    cudaFree(d_mq4_y2); cudaFree(d_ms1_y2);
    cudaFree(d_wg_q4); cudaFree(d_wu_q4); cudaFree(d_wg_s1); cudaFree(d_wu_s1);
    cudaFree(d_wg_s2); cudaFree(d_wu_s2);
    cudaFree(d_ae); cudaFree(d_off); cudaFree(d_tid); cudaFree(d_tiles); cudaFree(d_nt);
}

// ============================================================================
// 3. HC_MIXER Verification & Cold-L2 Benchmarks
// ============================================================================
void test_hc_mixer(L2Flusher& flusher) {
    std::printf("\n================================================================================\n");
    std::printf("3. HC_MIXER (`OPTC_HC_PREFILL_Y2`, default=%d)\n", optc_hc_prefill_y2() ? 1 : 0);
    std::printf("================================================================================\n");
    check_kernel_attrs("Base S3 BM32 orig (L2_PIN=1)", hc_wb_down_inj_fp8_s3_bm32_orig_kernel<true, false, true, true, 1, 2, true>, 256);
    check_kernel_attrs("Wave Y2 BM32 LDG256 (L2_PIN=1)", hc_wb_down_inj_fp8_s3_bm32_pf_kernel<true, false, true, true, 1, 2, true>, 256);
    check_kernel_attrs("Wave Y2 BM32 LDG256 (L2_PIN=0)", hc_wb_down_inj_fp8_s3_bm32_pf_kernel<true, false, true, false, 1, 2, true>, 256);

    const int H = 2048, R = 256, H4 = 4 * H, max_T = 8192, max_sub = 4096;
    __nv_bfloat16 *d_X_init, *d_X_ref, *d_X_y2, *d_br, *d_winj, *d_part;
    float *d_beta, *d_gamma, *d_wsc, *d_inj_part;
    float *d_ir_ref, *d_ir_y2, *d_msc_ref, *d_msc_y2, *d_io_ref, *d_io_y2;
    uint8_t *d_wfp8, *d_mf_ref, *d_mf_y2;
    uint32_t *d_sk_done;

    CK(cudaMalloc(&d_X_init,   static_cast<size_t>(max_T) * H4 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_X_ref,    static_cast<size_t>(max_T) * H4 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_X_y2,     static_cast<size_t>(max_T) * H4 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_br,       static_cast<size_t>(max_T) * H  * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_winj,     static_cast<size_t>(4) * H4     * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_part,     static_cast<size_t>(4) * max_sub * R * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_beta,     static_cast<size_t>(max_T) * 4  * sizeof(float)));
    CK(cudaMalloc(&d_gamma,    static_cast<size_t>(H4)         * sizeof(float)));
    CK(cudaMalloc(&d_wsc,      static_cast<size_t>(R)          * sizeof(float)));
    CK(cudaMalloc(&d_inj_part, static_cast<size_t>(4) * max_sub * 4 * sizeof(float)));
    CK(cudaMalloc(&d_ir_ref,   static_cast<size_t>(max_T) * 4  * sizeof(float)));
    CK(cudaMalloc(&d_ir_y2,    static_cast<size_t>(max_T) * 4  * sizeof(float)));
    CK(cudaMalloc(&d_msc_ref,  static_cast<size_t>(max_T)      * sizeof(float)));
    CK(cudaMalloc(&d_msc_y2,   static_cast<size_t>(max_T)      * sizeof(float)));
    CK(cudaMalloc(&d_io_ref,   static_cast<size_t>(max_T) * 4  * sizeof(float)));
    CK(cudaMalloc(&d_io_y2,    static_cast<size_t>(max_T) * 4  * sizeof(float)));
    CK(cudaMalloc(&d_wfp8,     static_cast<size_t>(R) * H4     * sizeof(uint8_t)));
    CK(cudaMalloc(&d_mf_ref,   static_cast<size_t>(max_T) * R  * sizeof(uint8_t)));
    CK(cudaMalloc(&d_mf_y2,    static_cast<size_t>(max_T) * R  * sizeof(uint8_t)));
    CK(cudaMalloc(&d_sk_done,  256 * sizeof(uint32_t)));

    fill_bf16_rand_kernel<<<1024, 256>>>(d_X_init, static_cast<size_t>(max_T) * H4, 401ULL, 1.0f);
    fill_bf16_rand_kernel<<<512,  256>>>(d_br,     static_cast<size_t>(max_T) * H,  402ULL, 0.2f);
    fill_bf16_rand_kernel<<<64,   256>>>(d_winj,   static_cast<size_t>(4) * H4,     405ULL, 0.5f);
    fill_f32_rand_kernel<<<128,   256>>>(d_beta,   static_cast<size_t>(max_T) * 4,  406ULL, -1.0f, 1.0f);
    fill_f32_rand_kernel<<<32,    256>>>(d_gamma,  H4, 408ULL, 0.5f, 1.5f);
    fill_f32_rand_kernel<<<8,     256>>>(d_wsc,    R,  409ULL, 0.1f, 0.5f);
    fill_fp8_rand_kernel<<<256,   256>>>(d_wfp8,   static_cast<size_t>(R) * H4,     411ULL);
    CK(cudaMemset(d_sk_done, 0, 256 * sizeof(uint32_t)));
    CK(cudaDeviceSynchronize());

    // 3a) Parity across T=519 (non-multiple) and T=4096
    for (int T : {519, 4096}) {
        const size_t x_elems = static_cast<size_t>(T) * H4;
        CK(cudaMemcpy(d_X_ref, d_X_init, x_elems * 2, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_X_y2,  d_X_init, x_elems * 2, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(d_sk_done, 0, 256 * sizeof(uint32_t)));

        launch_hc_wb_down_inj_fp8_y2_bm32<true, true, true>(
            d_X_ref, d_br, d_beta, d_gamma, d_wfp8, d_wsc, d_winj,
            d_part, d_inj_part, d_ir_ref, d_mf_ref, d_msc_ref, d_io_ref,
            d_sk_done, T, H, nullptr, 1e-6f, /*y2_override=*/0);
        launch_hc_wb_down_inj_fp8_y2_bm32<true, true, true>(
            d_X_y2, d_br, d_beta, d_gamma, d_wfp8, d_wsc, d_winj,
            d_part, d_inj_part, d_ir_y2, d_mf_y2, d_msc_y2, d_io_y2,
            d_sk_done, T, H, nullptr, 1e-6f, /*y2_override=*/1);
        CK(cudaDeviceSynchronize());

        std::vector<uint16_t> hx_ref(x_elems), hx_y2(x_elems);
        CK(cudaMemcpy(hx_ref.data(), d_X_ref, x_elems * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hx_y2.data(),  d_X_y2,  x_elems * 2, cudaMemcpyDeviceToHost));
        size_t x_db = 0;
        double cos_x = cosine_bf16(hx_ref, hx_y2, x_db);

        std::vector<float> hir_ref(T * 4), hir_y2(T * 4), hio_ref(T * 4), hio_y2(T * 4);
        std::vector<float> hmsc_ref(T), hmsc_y2(T);
        std::vector<uint8_t> hmf_ref(static_cast<size_t>(T) * R), hmf_y2(static_cast<size_t>(T) * R);
        CK(cudaMemcpy(hir_ref.data(),  d_ir_ref,  T * 4 * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hir_y2.data(),   d_ir_y2,   T * 4 * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hio_ref.data(),  d_io_ref,  T * 4 * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hio_y2.data(),   d_io_y2,   T * 4 * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hmsc_ref.data(), d_msc_ref, T * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hmsc_y2.data(),  d_msc_y2,  T * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hmf_ref.data(),  d_mf_ref,  hmf_ref.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hmf_y2.data(),   d_mf_y2,   hmf_y2.size(),  cudaMemcpyDeviceToHost));

        // Dequantize M = M_fp8 * M_sc for exact cosine check
        std::vector<float> hm_ref(hmf_ref.size()), hm_y2(hmf_y2.size());
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < R; ++r) {
                __nv_fp8_e4m3 fa, fb;
                fa.__x = hmf_ref[static_cast<size_t>(t) * R + r];
                fb.__x = hmf_y2 [static_cast<size_t>(t) * R + r];
                hm_ref[static_cast<size_t>(t) * R + r] = static_cast<float>(fa) * hmsc_ref[t];
                hm_y2 [static_cast<size_t>(t) * R + r] = static_cast<float>(fb) * hmsc_y2[t];
            }
        }
        size_t ir_db = 0, io_db = 0, m_db = 0;
        double cos_ir = cosine_f32(hir_ref, hir_y2, ir_db);
        double cos_io = cosine_f32(hio_ref, hio_y2, io_db);
        double cos_m  = cosine_f32(hm_ref,  hm_y2,  m_db);
        char msg[200];
        std::snprintf(msg, sizeof(msg),
                      "HC_MIXER Parity [T=%d]: X_diff=%zu (cos=%.7f) invrms=%.7f inj=%.7f M=%.7f",
                      T, x_db, cos_x, cos_ir, cos_io, cos_m);
        check_gate(x_db == 0 && cos_ir >= 0.99999 && cos_io >= 0.99999 && cos_m >= 0.9999, msg);
    }

    // 3b) 10x CUDA Graph Determinism (resetting X each replay inside/outside graph)
    {
        const int T = 1024;
        const size_t x_bytes = static_cast<size_t>(T) * H4 * 2;
        const size_t m_bytes = static_cast<size_t>(T) * R;
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        CK(cudaMemcpyAsync(d_X_y2, d_X_init, x_bytes, cudaMemcpyDeviceToDevice, st));
        launch_hc_wb_down_inj_fp8_y2_bm32<true, true, true>(
            d_X_y2, d_br, d_beta, d_gamma, d_wfp8, d_wsc, d_winj,
            d_part, d_inj_part, d_ir_y2, d_mf_y2, d_msc_y2, d_io_y2,
            d_sk_done, T, H, st, 1e-6f, /*y2_override=*/1);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<uint8_t> fx(x_bytes), cx(x_bytes), fm(m_bytes), cm(m_bytes);
        std::vector<float> fir(T * 4), cir(T * 4), fio(T * 4), cio(T * 4);
        size_t g_diffs = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(cx.data(),  d_X_y2,  x_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cm.data(),  d_mf_y2, m_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cir.data(), d_ir_y2, T * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cio.data(), d_io_y2, T * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            if (r == 0) { fx = cx; fm = cm; fir = cir; fio = cio; }
            else {
                g_diffs += count_diff_bytes(fx, cx) + count_diff_bytes(fm, cm);
                size_t d1 = 0, d2 = 0;
                (void)cosine_f32(fir, cir, d1);
                (void)cosine_f32(fio, cio, d2);
                g_diffs += d1 + d2;
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
        CK(cudaStreamDestroy(st));
        char msg[128];
        std::snprintf(msg, sizeof(msg), "HC_MIXER 10x CUDA Graph determinism: diff_bits=%zu", g_diffs);
        check_gate(g_diffs == 0, msg);
    }

    // 3c) Cold-L2 Paired Benchmarks across T=4096 and T=8192 (chunked 4096 like production)
    std::printf("\n  %-22s | %9s | %9s | %8s | %9s\n", "HC Case", "Base S3", "Wave Y2", "Delta", "Y2 GB/s");
    for (int pin = 1; pin >= 0; --pin) {
        for (int T : {4096, 8192}) {
            auto run_chunked = [&](int y2_ov) {
                for (int off = 0; off < T; off += 4096) {
                    const int tc = std::min(4096, T - off);
                    auto* Xc = d_X_y2 + static_cast<size_t>(off) * H4;
                    const auto* brc = d_br + static_cast<size_t>(off) * H;
                    const auto* betc = d_beta + static_cast<size_t>(off) * 4;
                    auto* irc = d_ir_y2 + static_cast<size_t>(off) * 4;
                    auto* mfc = d_mf_y2 + static_cast<size_t>(off) * R;
                    auto* msc = d_msc_y2 + static_cast<size_t>(off);
                    auto* ioc = d_io_y2 + static_cast<size_t>(off) * 4;
                    if (pin) {
                        launch_hc_wb_down_inj_fp8_y2_bm32<true, true, true>(
                            Xc, brc, betc, d_gamma, d_wfp8, d_wsc, d_winj,
                            d_part, d_inj_part, irc, mfc, msc, ioc, d_sk_done, tc, H, nullptr, 1e-6f, y2_ov);
                    } else {
                        launch_hc_wb_down_inj_fp8_y2_bm32<true, true, false>(
                            Xc, brc, betc, d_gamma, d_wfp8, d_wsc, d_winj,
                            d_part, d_inj_part, irc, mfc, msc, ioc, d_sk_done, tc, H, nullptr, 1e-6f, y2_ov);
                    }
                }
            };
            float t_ref = bench_cold_l2_us(flusher, [&]() { run_chunked(0); });
            float t_y2  = bench_cold_l2_us(flusher, [&]() { run_chunked(1); });
            // Minimum HBM bytes: 2*X + branch_out + W_down + M_fp8
            const double bytes = static_cast<double>(T) * (2.0 * H4 * 2.0 + H * 2.0 + R) + static_cast<double>(R) * H4;
            const double pct = 100.0 * (t_y2 - t_ref) / t_ref;
            char lbl[32];
            std::snprintf(lbl, sizeof(lbl), "WB+INJ pin=%d T=%d", pin, T);
            std::printf("  %-22s | %7.1fus | %7.1fus | %+6.1f%% | %6.0f GB/s\n",
                        lbl, t_ref, t_y2, pct, bytes / (t_y2 * 1e3));
        }
    }

    cudaFree(d_X_init); cudaFree(d_X_ref); cudaFree(d_X_y2); cudaFree(d_br); cudaFree(d_winj); cudaFree(d_part);
    cudaFree(d_beta); cudaFree(d_gamma); cudaFree(d_wsc); cudaFree(d_inj_part);
    cudaFree(d_ir_ref); cudaFree(d_ir_y2); cudaFree(d_msc_ref); cudaFree(d_msc_y2);
    cudaFree(d_io_ref); cudaFree(d_io_y2);
    cudaFree(d_wfp8); cudaFree(d_mf_ref); cudaFree(d_mf_y2); cudaFree(d_sk_done);
}

} // namespace

int main() {
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave Y2b Prefill Trio Suite on GPU 0: %s (%d SMs, %.0f MB L2)\n",
                prop.name, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

    L2Flusher flusher;
    flusher.init(192ULL * 1024 * 1024);

    test_dense_mxf4(flusher);
    test_moe_gu(flusher);
    test_hc_mixer(flusher);

    flusher.destroy();
    std::printf("\n================================================================================\n");
    std::printf("Wave Y2b Suite Complete: %s (%d failures)\n", g_failures == 0 ? "ALL PASSED" : "FAILED", g_failures);
    std::printf("================================================================================\n");
    return g_failures ? 1 : 0;
}
