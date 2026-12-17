// Wave V1 (WT-V1) — Zero-Overflow Blackwell sm_120a FP8-E4M3 Prefill Verification & Cold-L2 Suite
//   Verifies:
//     1. Runtime occupancy (2/3 CTAs/SM, 12-16 warps/SM) & 0B register spills (via -Xptxas=-v)
//     2. Coherent extreme-outlier + 100x sparse-outlier + x_already_fp8 stress across K={2048,3072,4096,8192}, T={2048,4096,8192}
//        - ZERO NaN/Inf, max(|raw_dot|) < 32,000 on unpromoted U3, cos_f32 >= 0.99999 vs exact FP32 reference!
//     3. Residual + non-multiple T=519 parity & 10x CUDA Graph replay determinism (diff_bits == 0)
//     4. Cold-L2 paired benchmark across all 18 real V3-MIX3 prefill shapes vs legacy OPTC_FP8_PREFILL_U3=0
//
// Build (sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas=-v -Xcompiler "/EHsc /utf-8 /bigobj" ^
//     -Itools/optc-engine/include -Itools/optc-engine/kernels ^
//     tools/optc-engine/tests/test_wave_v1_fp8_prefill.cu -o test_wave_v1_fp8_prefill.exe

#include "fp8_e4m3_gemm.cuh"
#include "fp8_prefill_u3.cuh"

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
    }
}

__global__ void v1_l2_flush_kernel(uint4* __restrict__ p, size_t n, uint32_t seed) {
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

    void init(size_t bytes = 128ULL * 1024 * 1024) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&buf, bytes));
        CK(cudaMemset(buf, 0x5A, bytes));
    }
    void destroy() {
        if (buf) cudaFree(buf);
        buf = nullptr;
    }
    void flush(cudaStream_t st = nullptr) {
        v1_l2_flush_kernel<<<1024, 256, 0, st>>>(buf, n_u4, ctr++);
    }
};

__device__ __forceinline__ uint64_t v1_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Stress generator (disjoint 64-bit seeds for X and W -> zero accidental seed collision):
//   stress_mode 0: Standard Gaussian
//   stress_mode 1: Sparse 100x Outlier (4 channels = ±100, rest ~ N(0,1); half of W rows zero on outlier channels)
//   stress_mode 2: Coherent 40x-100x Qwen4 Kurtosis Outlier (32 channels = ±50..100 coherent with W + coherent background)
//   stress_mode 3: Extreme Coherent 100x Multi-Channel (16 channels = ±100 aligned with W=±448 + dense coherent background)
__global__ void init_stress_xw_kernel(
    __nv_bfloat16* __restrict__ X_bf16,
    uint8_t*       __restrict__ W_fp8,
    float*         __restrict__ W_sc,
    int T, int N, int K,
    int stress_mode,
    uint64_t seed
) {
    const int idx = blockIdx.x;
    if (idx < N) {
        if (threadIdx.x == 0) {
            const uint64_t rs = v1_sm64(seed ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL));
            W_sc[idx] = (0.5f + static_cast<float>(rs & 0xFFFFu) * (1.5f / 65535.0f)) * (1.0f / 448.0f);
        }
        uint8_t* wrow = W_fp8 + static_cast<size_t>(idx) * K;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            const uint64_t r = v1_sm64((seed ^ 0xA5A5A5A5A5A5A5A5ULL) + static_cast<uint64_t>(idx) * 131071ULL + static_cast<uint64_t>(k) * 17ULL);
            const float g = (static_cast<float>(r & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f)
                          + (static_cast<float>((r >> 16) & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f);
            float w = g * 280.0f;
            if (stress_mode == 1 && (idx & 1) == 0 && k < 4) {
                w = 0.0f;
            } else if (stress_mode == 2) {
                if (k < 32) {
                    w = (k & 1) ? 448.0f : -448.0f;
                } else {
                    const float sgn = ((k & 3) == 0) ? -1.0f : 1.0f;
                    w = sgn * (150.0f + fabsf(g) * 170.0f);
                }
            } else if (stress_mode == 3) {
                if (k < 16) {
                    w = (k & 1) ? 448.0f : -448.0f;
                } else {
                    const float sgn = ((k & 3) == 0) ? -1.0f : 1.0f;
                    w = sgn * (160.0f + fabsf(g) * 180.0f);
                }
            }
            const __nv_fp8_e4m3 q(w);
            wrow[k] = q.__x;
        }
    }
    if (idx < T) {
        __nv_bfloat16* xrow = X_bf16 + static_cast<size_t>(idx) * K;
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            const uint64_t r = v1_sm64((seed ^ 0x5A5A5A5A5A5A5A5AULL) + static_cast<uint64_t>(idx) * 131071ULL + static_cast<uint64_t>(k) * 31ULL);
            const float g = (static_cast<float>(r & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f)
                          + (static_cast<float>((r >> 16) & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f)
                          + (static_cast<float>((r >> 32) & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f);
            float x = g;
            if (stress_mode == 1 && k < 4) {
                x = (k & 1) ? 100.0f : -100.0f;
            } else if (stress_mode == 2) {
                if (k < 32) {
                    x = (k & 1) ? 50.0f : -50.0f;
                } else {
                    const float sgn = ((k & 3) == 0) ? -1.0f : 1.0f;
                    x = sgn * (1.5f + fabsf(g) * 0.8f);
                }
            } else if (stress_mode == 3) {
                if (k < 16) {
                    x = (k & 1) ? 100.0f : -100.0f;
                } else {
                    const float sgn = ((k & 3) == 0) ? -1.0f : 1.0f;
                    x = sgn * (2.0f + fabsf(g) * 1.0f);
                }
            }
            xrow[k] = __float2bfloat16(x);
        }
    }
}

__global__ void init_bf16_res_kernel(__nv_bfloat16* dst, size_t n, uint64_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t r = v1_sm64(seed + i);
        const float u = static_cast<float>(r & 0xFFFFu) * (1.0f / 65535.0f) - 0.5f;
        dst[i] = __float2bfloat16(u * 0.5f);
    }
}

__global__ void exact_f32_fp8in_ref_kernel(
    const uint8_t*       __restrict__ X_fp8,
    const float*         __restrict__ X_sc,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    float*               __restrict__ Y_ref,
    float*               __restrict__ max_raw_dot,
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (n >= N || t >= T) return;
    const uint8_t* xr = X_fp8 + static_cast<size_t>(t) * K;
    const uint8_t* wr = W_fp8 + static_cast<size_t>(n) * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        __nv_fp8_e4m3 xq, wq;
        xq.__x = xr[k];
        wq.__x = wr[k];
        acc = fmaf(static_cast<float>(xq), static_cast<float>(wq), acc);
    }
    if (max_raw_dot != nullptr) {
        const int bits = __float_as_int(fabsf(acc));
        atomicMax(reinterpret_cast<int*>(max_raw_dot), bits);
    }
    float out = acc * X_sc[t] * W_sc[n];
    if (residual != nullptr) out += __bfloat162float(residual[static_cast<size_t>(t) * N + n]);
    Y_ref[static_cast<size_t>(t) * N + n] = out;
}

__global__ void exact_f32_bf16in_ref_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    float*               __restrict__ Y_ref,
    int T, int N, int K
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (n >= N || t >= T) return;
    const __nv_bfloat16* xr = X_bf16 + static_cast<size_t>(t) * K;
    const uint8_t*       wr = W_fp8 + static_cast<size_t>(n) * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        __nv_fp8_e4m3 wq;
        wq.__x = wr[k];
        acc = fmaf(__bfloat162float(xr[k]), static_cast<float>(wq), acc);
    }
    Y_ref[static_cast<size_t>(t) * N + n] = acc * W_sc[n];
}

struct Stats {
    double cos_sim;
    float max_abs;
    uint64_t bad_cnt;
    uint64_t diff_bits;
};

Stats compare_bf16_vs_f32(const __nv_bfloat16* d_y, const float* d_ref, size_t n) {
    std::vector<__nv_bfloat16> hy(n);
    std::vector<float> hr(n);
    CK(cudaMemcpy(hy.data(), d_y, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hr.data(), d_ref, n * sizeof(float), cudaMemcpyDeviceToHost));
    double dot = 0.0, ny = 0.0, nr = 0.0;
    float ma = 0.0f;
    uint64_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const float y = __bfloat162float(hy[i]);
        const float r = hr[i];
        if (!std::isfinite(y)) {
            ++bad;
            continue;
        }
        dot += static_cast<double>(y) * static_cast<double>(r);
        ny  += static_cast<double>(y) * static_cast<double>(y);
        nr  += static_cast<double>(r) * static_cast<double>(r);
        const float d = std::fabs(y - r);
        if (d > ma) ma = d;
    }
    return { dot / (std::sqrt(ny * nr) + 1e-30), ma, bad, 0ULL };
}

Stats compare_bf16_vs_bf16(const __nv_bfloat16* d_a, const __nv_bfloat16* d_b, size_t n) {
    std::vector<uint16_t> ha(n), hb(n);
    CK(cudaMemcpy(ha.data(), d_a, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), d_b, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    double dot = 0.0, na = 0.0, nb = 0.0;
    float ma = 0.0f;
    uint64_t bad = 0, dbits = 0;
    for (size_t i = 0; i < n; ++i) {
        if (ha[i] != hb[i]) ++dbits;
        __nv_bfloat16 ba, bb;
        std::memcpy(&ba, &ha[i], 2);
        std::memcpy(&bb, &hb[i], 2);
        const float fa = __bfloat162float(ba);
        const float fb = __bfloat162float(bb);
        if (!std::isfinite(fa) || !std::isfinite(fb)) { ++bad; continue; }
        dot += static_cast<double>(fa) * static_cast<double>(fb);
        na  += static_cast<double>(fa) * static_cast<double>(fa);
        nb  += static_cast<double>(fb) * static_cast<double>(fb);
        const float d = std::fabs(fa - fb);
        if (d > ma) ma = d;
    }
    return { dot / (std::sqrt(na * nb) + 1e-30), ma, bad, dbits };
}

template <typename Fn>
float bench_cold_l2_us(L2Flusher& flusher, Fn&& fn, int warmup = 4, int iters = 15) {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int i = 0; i < warmup; ++i) {
        flusher.flush();
        fn();
    }
    CK(cudaDeviceSynchronize());

    std::vector<float> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        flusher.flush();
        CK(cudaEventRecord(e0));
        fn();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        times.push_back(ms * 1000.0f);
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void run_occupancy_check() {
    std::printf("\n====================================================================\n");
    std::printf("SUITE 0: Runtime Occupancy Verification (RTX 5090 sm_120a)\n");
    std::printf("====================================================================\n");
    auto check_occ = [](const char* name, const void* fn, int threads, int expected_min_ctas) {
        int b = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, fn, threads, 0));
        std::printf("  %-32s: %d CTAs/SM (%2d warps/SM) [expect >= %d]\n", name, b, b * (threads / 32), expected_min_ctas);
        check_gate(b >= expected_min_ctas, name);
    };
    check_occ("M1 8w_bm128_bn256_bk64_2s_cande", (const void*)fp8_u3_8w_bm128_bn256_bk64_2s_cande_kernel<true>, 256, 2);
    check_occ("M2 4w_bm128_bk64_2s_3cta_cande",  (const void*)fp8_u3_4w_bm128_bk64_2s_3cta_cande_kernel<true>,  128, 3);
    check_occ("M3 8w_bm128_bk64_3s_16w_fp16",    (const void*)fp8_u3_8w_bm128_bk64_3s_16w_fp16_kernel<true>,    256, 2);
    check_occ("M5 4w_bm128_bk64_3cta_hscale_k256", (const void*)fp8_u3_4w_bm128_bk64_2s_3cta_hscale_kernel<4, true>, 128, 3);
    check_occ("M6 4w_bm128_bk64_3cta_hscale_k512", (const void*)fp8_u3_4w_bm128_bk64_2s_3cta_hscale_kernel<8, true>, 128, 3);
}

void run_outlier_stress_suite() {
    std::printf("\n====================================================================\n");
    std::printf("SUITE 1: Coherent Extreme-Outlier & Subnormal Precision Stress\n");
    std::printf("  (optc_fp8_prefill_u3()=%d, optc_fp8_prefill_act_max()=%.4f)\n",
                optc_fp8_prefill_u3() ? 1 : 0, optc_fp8_prefill_act_max());
    std::printf("====================================================================\n");

    const char* s_names[] = { "Gauss      ", "Sparse100x ", "Coh50xOut  ", "Coh100xOut " };
    struct Case { int T; int N; int K; };
    const Case cases[] = {
        { 2048, 1024, 2048 },
        { 4096, 1024, 3072 },
        { 4096, 1024, 4096 },
        { 8192, 1024, 2048 },
        { 2048, 1024, 8192 },
    };

    float* dMaxRaw = nullptr;
    CK(cudaMalloc(&dMaxRaw, sizeof(float)));

    for (const auto& c : cases) {
        const size_t x_elems = static_cast<size_t>(c.T) * c.K;
        const size_t w_elems = static_cast<size_t>(c.N) * c.K;
        const size_t y_elems = static_cast<size_t>(c.T) * c.N;
        __nv_bfloat16 *dX = nullptr, *dY = nullptr;
        uint8_t *dX8 = nullptr, *dW8 = nullptr;
        float *dXs = nullptr, *dWs = nullptr, *dRef8 = nullptr, *dRefB = nullptr;
        CK(cudaMalloc(&dX,    x_elems * 2));
        CK(cudaMalloc(&dY,    y_elems * 2));
        CK(cudaMalloc(&dX8,   x_elems));
        CK(cudaMalloc(&dW8,   w_elems));
        CK(cudaMalloc(&dXs,   static_cast<size_t>(c.T) * 4));
        CK(cudaMalloc(&dWs,   static_cast<size_t>(c.N) * 4));
        CK(cudaMalloc(&dRef8, y_elems * 4));
        CK(cudaMalloc(&dRefB, y_elems * 4));

        // Sample first 256 tokens for exact O(T*N*K) FP32 reference check while launching full T to trigger U3!
        const int T_chk = std::min(c.T, 256);
        const size_t chk_elems = static_cast<size_t>(T_chk) * c.N;

        for (int sm = 0; sm < 4; ++sm) {
            init_stress_xw_kernel<<<std::max(c.T, c.N), 256>>>(dX, dW8, dWs, c.T, c.N, c.K, sm, 0x12345678ULL + sm * 997ULL + c.K);
            exact_f32_bf16in_ref_kernel<<<dim3((c.N + 255) / 256, T_chk), 256>>>(dX, dW8, dWs, dRefB, T_chk, c.N, c.K);

            // Path A: End-to-end `!x_already_fp8` (quantizes inside launch_fp8_e4m3_gemm_prefill!)
            CK(cudaMemset(dY, 0, y_elems * 2));
            CK(cudaMemset(dMaxRaw, 0, 4));
            launch_fp8_e4m3_gemm_prefill(dX, dW8, dWs, dY, c.T, c.N, c.K, nullptr, dX8, dXs, /*x_already_fp8=*/false, nullptr);
            exact_f32_fp8in_ref_kernel<<<dim3((c.N + 255) / 256, T_chk), 256>>>(dX8, dXs, dW8, dWs, dRef8, dMaxRaw, T_chk, c.N, c.K);
            CK(cudaDeviceSynchronize());
            float max_raw_a = 0.0f;
            CK(cudaMemcpy(&max_raw_a, dMaxRaw, 4, cudaMemcpyDeviceToHost));
            // Check ALL T*N elements for NaN/Inf AND check T_chk*N against exact FP32 reference!
            auto st_a8 = compare_bf16_vs_f32(dY, dRef8, chk_elems);
            auto st_ab = compare_bf16_vs_f32(dY, dRefB, chk_elems);
            // Full-tensor NaN/Inf scan on entire [T, N] output
            std::vector<__nv_bfloat16> hy_full(y_elems);
            CK(cudaMemcpy(hy_full.data(), dY, y_elems * 2, cudaMemcpyDeviceToHost));
            uint64_t full_bad_a = 0;
            for (size_t i = 0; i < y_elems; ++i) {
                if (!std::isfinite(__bfloat162float(hy_full[i]))) ++full_bad_a;
            }
            std::printf("  [T=%4d N=%4d K=%4d | %s | !x_fp8] max_raw=%7.0f bad=%llu cos_f32=%.7f cos_bf16=%.7f max_abs=%.4f\n",
                        c.T, c.N, c.K, s_names[sm], max_raw_a, static_cast<unsigned long long>(full_bad_a),
                        st_a8.cos_sim, st_ab.cos_sim, st_a8.max_abs);
            check_gate(full_bad_a == 0 && st_a8.cos_sim >= 0.99999, "!x_already_fp8 outlier gate");
            if (optc_fp8_prefill_u3() && c.K <= 4096) {
                check_gate(max_raw_a < 32000.0f, "!x_already_fp8 max_raw < 32000 headroom gate");
            }

            // Path B: End-to-end `x_already_fp8=true` with `X_bf16=nullptr` (simulates hc_up_mix & emit_gdn_fp8!)
            CK(cudaMemset(dY, 0, y_elems * 2));
            CK(cudaMemset(dMaxRaw, 0, 4));
            const float preq_inv_max = 1.0f / optc_fp8_prefill_act_max();
            launch_fp8_quantize_bf16_pertok(dX, dX8, dXs, c.T, c.K, preq_inv_max, nullptr);
            launch_fp8_e4m3_gemm_prefill(nullptr, dW8, dWs, dY, c.T, c.N, c.K, nullptr, dX8, dXs, /*x_already_fp8=*/true, nullptr);
            exact_f32_fp8in_ref_kernel<<<dim3((c.N + 255) / 256, T_chk), 256>>>(dX8, dXs, dW8, dWs, dRef8, dMaxRaw, T_chk, c.N, c.K);
            CK(cudaDeviceSynchronize());
            float max_raw_b = 0.0f;
            CK(cudaMemcpy(&max_raw_b, dMaxRaw, 4, cudaMemcpyDeviceToHost));
            auto st_b8 = compare_bf16_vs_f32(dY, dRef8, chk_elems);
            auto st_bb = compare_bf16_vs_f32(dY, dRefB, chk_elems);
            CK(cudaMemcpy(hy_full.data(), dY, y_elems * 2, cudaMemcpyDeviceToHost));
            uint64_t full_bad_b = 0;
            for (size_t i = 0; i < y_elems; ++i) {
                if (!std::isfinite(__bfloat162float(hy_full[i]))) ++full_bad_b;
            }
            std::printf("  [T=%4d N=%4d K=%4d | %s |  x_fp8] max_raw=%7.0f bad=%llu cos_f32=%.7f cos_bf16=%.7f max_abs=%.4f\n",
                        c.T, c.N, c.K, s_names[sm], max_raw_b, static_cast<unsigned long long>(full_bad_b),
                        st_b8.cos_sim, st_bb.cos_sim, st_b8.max_abs);
            check_gate(full_bad_b == 0 && st_b8.cos_sim >= 0.99999, "x_already_fp8 outlier gate");
        }

        CK(cudaFree(dX)); CK(cudaFree(dY)); CK(cudaFree(dX8)); CK(cudaFree(dW8));
        CK(cudaFree(dXs)); CK(cudaFree(dWs)); CK(cudaFree(dRef8)); CK(cudaFree(dRefB));
    }
    CK(cudaFree(dMaxRaw));
}

void run_graph_and_residual_suite() {
    std::printf("\n====================================================================\n");
    std::printf("SUITE 2: Non-Multiple T=519 Residual Parity & 10x CUDA Graph Replay\n");
    std::printf("====================================================================\n");

    const int T = 519, N = 2048, K = 2048;
    __nv_bfloat16 *dX = nullptr, *dRes = nullptr, *dY_g0 = nullptr, *dY_u3 = nullptr;
    uint8_t *dX8 = nullptr, *dW8 = nullptr;
    float *dXs = nullptr, *dWs = nullptr, *dRef = nullptr;
    CK(cudaMalloc(&dX,    static_cast<size_t>(T) * K * 2));
    CK(cudaMalloc(&dRes,  static_cast<size_t>(T) * N * 2));
    CK(cudaMalloc(&dY_g0, static_cast<size_t>(T) * N * 2));
    CK(cudaMalloc(&dY_u3, static_cast<size_t>(T) * N * 2));
    CK(cudaMalloc(&dX8,   static_cast<size_t>(T) * K));
    CK(cudaMalloc(&dW8,   static_cast<size_t>(N) * K));
    CK(cudaMalloc(&dXs,   static_cast<size_t>(T) * 4));
    CK(cudaMalloc(&dWs,   static_cast<size_t>(N) * 4));
    CK(cudaMalloc(&dRef,  static_cast<size_t>(T) * N * 4));

    init_stress_xw_kernel<<<std::max(T, N), 256>>>(dX, dW8, dWs, T, N, K, 2, 0xCAFEBABEULL);
    init_bf16_res_kernel<<<256, 256>>>(dRes, static_cast<size_t>(T) * N, 0xDEADBEEFULL);
    launch_fp8_quantize_bf16_pertok(dX, dX8, dXs, T, K, 1.0f / optc_fp8_prefill_u3_act_max(), nullptr);
    exact_f32_fp8in_ref_kernel<<<dim3((N + 255) / 256, T), 256>>>(dX8, dXs, dW8, dWs, dRef, nullptr, T, N, K, dRes);

    cudaStream_t gs;
    CK(cudaStreamCreate(&gs));

    struct ModeInfo { int m; const char* name; };
    const ModeInfo modes[] = {
        { 0, "M0 AUTO_DISPATCH       " },
        { 1, "M1 8w_128x256_2s       " },
        { 2, "M2 4w_128x128_3CTA     " },
        { 3, "M3 8w_128x128_3s       " },
        { 5, "M5 4w_3CTA_HSCALE_K256 " },
        { 6, "M6 4w_3CTA_HSCALE_K512 " },
    };
    for (const auto& mi : modes) {
        CK(cudaMemsetAsync(dY_g0, 0, static_cast<size_t>(T) * N * 2, gs));
        bool ok = launch_fp8_e4m3_prefill_u3(dX8, dXs, dW8, dWs, dY_g0, T, N, K, true, true, dRes, gs, mi.m);
        CK(cudaStreamSynchronize(gs));
        auto st = compare_bf16_vs_f32(dY_g0, dRef, static_cast<size_t>(T) * N);

        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
        launch_fp8_e4m3_prefill_u3(dX8, dXs, dW8, dWs, dY_u3, T, N, K, true, true, dRes, gs, mi.m);
        CK(cudaStreamEndCapture(gs, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        uint64_t total_diff = 0;
        for (int r = 0; r < 10; ++r) {
            CK(cudaMemsetAsync(dY_u3, 0, static_cast<size_t>(T) * N * 2, gs));
            CK(cudaGraphLaunch(exec, gs));
            CK(cudaStreamSynchronize(gs));
            total_diff += compare_bf16_vs_bf16(dY_u3, dY_g0, static_cast<size_t>(T) * N).diff_bits;
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));

        std::printf("  %-24s: bad=%llu cos_f32=%.7f max_abs=%.4f 10x_graph_diff_bits=%llu\n",
                    mi.name, static_cast<unsigned long long>(st.bad_cnt), st.cos_sim, st.max_abs,
                    static_cast<unsigned long long>(total_diff));
        check_gate(ok && st.bad_cnt == 0 && st.cos_sim >= 0.99999 && total_diff == 0, mi.name);
    }

    CK(cudaStreamDestroy(gs));
    CK(cudaFree(dX)); CK(cudaFree(dRes)); CK(cudaFree(dY_g0)); CK(cudaFree(dY_u3));
    CK(cudaFree(dX8)); CK(cudaFree(dW8)); CK(cudaFree(dXs)); CK(cudaFree(dWs)); CK(cudaFree(dRef));
}

void run_cold_l2_suite(L2Flusher& flusher) {
    std::printf("\n====================================================================\n");
    std::printf("SUITE 3: Cold-L2 Paired Benchmark (All 18 Real V3-MIX3 Shapes)\n");
    std::printf("====================================================================\n");

    struct Shape { const char* name; int N; int K; int calls_per_chunk; bool preq_fp8; };
    const Shape shapes[] = {
        { "qsa.q_gate ",  8192, 2048, 10, true  },
        { "gdn.qkvz   ", 12288, 2048,  2, true  },
        { "o/out_proj ",  2048, 4096, 12, false },
        { "sh_gu/kv   ",  1024, 2048, 50, true  },
        { "qsa.k_or_v ",   512, 2048,  0, true  },
        { "shared_down",  2048,  512, 40, true  },
    };
    const int Ts[] = { 4096, 8192, 12288 };

    const size_t max_X = 12288ULL * 4096ULL;
    const size_t max_W = 12288ULL * 4096ULL;
    const size_t max_Y = 12288ULL * 12288ULL;
    uint8_t *dX_fp8 = nullptr, *dW_fp8 = nullptr;
    float *dX_sc = nullptr, *dW_sc = nullptr;
    __nv_bfloat16 *dY = nullptr;
    CK(cudaMalloc(&dX_fp8, max_X));
    CK(cudaMalloc(&dW_fp8, max_W));
    CK(cudaMalloc(&dX_sc,  12288ULL * 4));
    CK(cudaMalloc(&dW_sc,  12288ULL * 4));
    CK(cudaMalloc(&dY,     max_Y * 2));
    CK(cudaMemset(dX_fp8, 0x38, max_X));
    CK(cudaMemset(dW_fp8, 0x38, max_W));
    CK(cudaMemset(dX_sc,  0,    12288ULL * 4));
    CK(cudaMemset(dW_sc,  0,    12288ULL * 4));

    std::printf("%-11s %5s | %11s | %9s %9s %9s | %s\n",
                "Shape", "T", "BASE(us|T)", "M1_8w256", "M2_4w3CTA", "M5_3ctaH", "V1 AUTO-U3 (mode, us, TOPS, speedup)");
    std::printf("-----------------------------------------------------------------------------------------------------\n");

    for (int T : Ts) {
        double chunk_base_us = 0.0, chunk_u3_us = 0.0;
        for (const auto& s : shapes) {
            const double flops = 2.0 * static_cast<double>(T) * static_cast<double>(s.N) * static_cast<double>(s.K);
            const int num_m128 = (T + 127) / 128;
            const bool base_bm128 = ((s.N % 128) == 0) && (T >= 2048) && (((s.N / 128) * num_m128) >= 512);
            const bool u3_st_cs = true;
            float base_us = bench_cold_l2_us(flusher, [&]() {
                if (base_bm128) {
                    fp8_e4m3_tc_prefill_m16n8k32_4w_bm128_fp16_kernel<true, true, false>
                        <<<dim3(s.N / 128, num_m128), 128>>>(dX_fp8, dX_sc, dW_fp8, dW_sc, dY, T, s.N, s.K, nullptr);
                } else {
                    fp8_e4m3_tc_prefill_m16n8k32_fp16_kernel<128, 64, true, true>
                        <<<dim3(s.N / 128, (T + 63) / 64), 256>>>(dX_fp8, dX_sc, dW_fp8, dW_sc, dY, T, s.N, s.K, nullptr);
                }
            });
            float m1_us = ((s.N & 255) == 0)
                ? bench_cold_l2_us(flusher, [&]() { launch_fp8_e4m3_prefill_u3(dX_fp8, dX_sc, dW_fp8, dW_sc, dY, T, s.N, s.K, true, u3_st_cs, nullptr, nullptr, 1, s.preq_fp8); })
                : 999999.0f;
            float m2_us = bench_cold_l2_us(flusher, [&]() { launch_fp8_e4m3_prefill_u3(dX_fp8, dX_sc, dW_fp8, dW_sc, dY, T, s.N, s.K, true, u3_st_cs, nullptr, nullptr, 2, s.preq_fp8); });
            float m5_us = bench_cold_l2_us(flusher, [&]() { launch_fp8_e4m3_prefill_u3(dX_fp8, dX_sc, dW_fp8, dW_sc, dY, T, s.N, s.K, true, u3_st_cs, nullptr, nullptr, 5, s.preq_fp8); });
            const int auto_m = choose_fp8_prefill_u3_mode(T, s.N, s.K, s.preq_fp8);
            const float auto_us = bench_cold_l2_us(flusher, [&]() {
                launch_fp8_e4m3_prefill_u3(dX_fp8, dX_sc, dW_fp8, dW_sc, dY, T, s.N, s.K, true, u3_st_cs, nullptr, nullptr, 0, s.preq_fp8);
            });
            const double base_tops = (flops / (base_us * 1e-6)) / 1e12;
            const double auto_tops = (flops / (auto_us * 1e-6)) / 1e12;
            std::printf("%-11s %5d | %6.1f(%3.0fT)| %9.1f %9.1f %9.1f | M%d %6.1fus (%3.0fT, %.2fx)\n",
                        s.name, T, base_us, base_tops, m1_us, m2_us, m5_us, auto_m, auto_us, auto_tops, base_us / auto_us);
            chunk_base_us += static_cast<double>(base_us) * s.calls_per_chunk;
            chunk_u3_us   += static_cast<double>(auto_us) * s.calls_per_chunk;
        }
        const double chunks = 65536.0 / static_cast<double>(T);
        const double tot_base_ms = (chunk_base_us * chunks) / 1000.0;
        const double tot_u3_ms   = (chunk_u3_us   * chunks) / 1000.0;
        std::printf("  >> Projected 64K FP8 GEMM @ T=%d: BASE=%.2f ms -> V1-AUTO=%.2f ms (delta=%+.2f ms, %+.1f%%)\n",
                    T, tot_base_ms, tot_u3_ms, tot_u3_ms - tot_base_ms, (tot_u3_ms / tot_base_ms - 1.0) * 100.0);
        check_gate(tot_u3_ms < tot_base_ms, "Cold-L2 V1-AUTO beats BASE");
    }

    CK(cudaFree(dX_fp8)); CK(cudaFree(dW_fp8)); CK(cudaFree(dX_sc)); CK(cudaFree(dW_sc)); CK(cudaFree(dY));
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (SM %d.%d, %d SMs, L2 %.1f MiB, SMEM/SM %zu KiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                prop.sharedMemPerMultiprocessor / 1024);

    run_occupancy_check();
    run_outlier_stress_suite();
    run_graph_and_residual_suite();

    L2Flusher flusher;
    flusher.init();
    run_cold_l2_suite(flusher);
    flusher.destroy();

    std::printf("\n=== WAVE V1 SUMMARY: %s (failures=%d) ===\n",
                (g_failures == 0) ? "ALL GATES PASSED" : "FAILED", g_failures);
    return (g_failures == 0) ? 0 : 1;
}
