// Wave V3 — Full Verification, 10x CUDA-Graph Determinism, and Paired Cold-L2 Benchmark
//   Covers:
//     1. GDN MXF4 Dense (`gdn_qkvz [12288, 2048]` & `[10240, 2048]`, `gdn_out_proj [2048, 4096]`,
//        plus unaligned N, W_s2==nullptr, splitk==nullptr) at T in {1, 2, 5, 8, 9, 13, 16}
//        (30-layer Cold-L2 rotating banks, 100% HBM-cold, paired CTL1 -> CAND -> CTL2!)
//     2. LM-Head INT6-g32 (`V=248,320, H=2048` & unaligned `V=151,939, H=2048`) at T in {1, 5, 8, 9, 13, 16}
//        for `launch_lm_head_int6_g32_tc_batch` (arg_only, log+arg, logits_only) AND `launch_lm_head_int6_g32`!
//
// Build (Windows RTX 5090 sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --ptxas-options=-v -Xcompiler "/EHsc /utf-8" \
//        -Itools/optc-engine/include -Itools/optc-engine/kernels \
//        tools/optc-engine/tests/test_wave_v3_gdn_mxf4_lmhead.cu -o test_wave_v3_gdn_mxf4_lmhead.exe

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

#include "mxf4_dense_gemm.cuh"
#include "lm_head_int6_g32.cuh"

using namespace optc::kernels;

#define CK(call)                                                                       \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(err__));                                   \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

namespace {

__device__ __forceinline__ uint64_t v3_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void v3_init_bf16_kernel(__nv_bfloat16* dst, size_t n, uint64_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint64_t r = v3_sm64(seed + i);
        float u = (static_cast<float>(r & 0xFFFFu) * (2.0f / 65535.0f)) - 1.0f;
        if ((r & 0x3F0000u) == 0u) u *= 6.0f;
        dst[i] = __float2bfloat16(u);
    }
}

__global__ void v3_init_nvfp4_kernel(uint64_t* W_q4, uint8_t* W_s1, size_t n_g16, uint64_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_g16) {
        W_q4[i] = v3_sm64(seed + i * 2ULL);
        const uint64_t rs = v3_sm64(seed + i * 2ULL + 1ULL);
        W_s1[i] = ((rs & 0xFFu) == 0u) ? static_cast<uint8_t>(0)
                                       : static_cast<uint8_t>(0x10u + (rs % 0x39u));
    }
}

__global__ void v3_init_int6_lmhead_kernel(
    uint32_t* W_qlo, uint16_t* W_qhi, __half* W_sc, size_t n_u32, size_t n_sc, uint64_t seed
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n_u32; idx += stride) {
        const uint64_t r = v3_sm64(seed + idx);
        W_qlo[idx] = static_cast<uint32_t>(r);
        W_qhi[idx] = static_cast<uint16_t>(r >> 32);
    }
    for (size_t idx = i; idx < n_sc; idx += stride) {
        const uint64_t r = v3_sm64(seed + 0x100000000ULL + idx);
        const float sc = 0.005f + 0.04f * (static_cast<float>(r & 0xFFFFu) / 65535.0f);
        W_sc[idx] = __float2half_rn(sc);
    }
}

// Exact FP32 reference for NVFP4 (E2M1 x UE4M3 x s2) x BF16 activations
__device__ __forceinline__ float ref_e2m1(uint32_t nibble) {
    const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = lut[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

__device__ __forceinline__ float ref_ue4m3(uint8_t s) {
    const uint32_t e = (s >> 3) & 0xFu;
    const uint32_t m = s & 0x7u;
    if (e == 0u) return ldexpf(static_cast<float>(m), -9);
    return ldexpf(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
}

__global__ void v3_ref_nvfp4_fp32_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint64_t*      __restrict__ W_q4,
    const uint8_t*       __restrict__ W_s1,
    const float*         __restrict__ W_s2,
    float*               __restrict__ Y_ref,
    int T, int N, int K
) {
    const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int tk  = static_cast<int>(blockIdx.y);
    if (row >= N || tk >= T) return;
    const int n_g16 = K >> 4;
    const uint64_t* w_row = W_q4 + static_cast<size_t>(row) * n_g16;
    const uint8_t*  s_row = W_s1 + static_cast<size_t>(row) * n_g16;
    const __nv_bfloat16* x_row = X_bf16 + static_cast<size_t>(tk) * K;
    double acc = 0.0;
    for (int g = 0; g < n_g16; ++g) {
        const uint64_t q = w_row[g];
        const double sc = static_cast<double>(ref_ue4m3(s_row[g]));
        double gsum = 0.0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float w = ref_e2m1(static_cast<uint32_t>((q >> (i * 4)) & 0xFu));
            const float x = __bfloat162float(x_row[g * 16 + i]);
            gsum += static_cast<double>(w) * static_cast<double>(x);
        }
        acc += gsum * sc;
    }
    const double s2 = (W_s2 != nullptr) ? static_cast<double>(*W_s2) : 1.0;
    Y_ref[static_cast<size_t>(tk) * N + row] = static_cast<float>(acc * s2);
}

__global__ void v3_l2_flush_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4 v = make_uint4(salt, salt ^ 0x9e3779b9u, salt + 1u, salt ^ 0x85ebca6bu);
    for (size_t idx = i; idx < n_u4; idx += stride) buf[idx] = v;
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4  = 0;
    uint32_t ctr = 1;
    void init(size_t bytes = 128ULL * 1024ULL * 1024ULL) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
    }
    void flush(cudaStream_t st = nullptr) {
        v3_l2_flush_kernel<<<1024, 256, 0, st>>>(d_buf, n_u4, ctr++);
    }
    void destroy() {
        if (d_buf) cudaFree(d_buf);
        d_buf = nullptr;
    }
};

struct ParityStats {
    double cos_sim   = 0.0;
    double max_abs   = 0.0;
    int    nan_count = 0;
};

ParityStats compare_bf16_vs_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    ParityStats st{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) { st.nan_count++; continue; }
        dot += static_cast<double>(fa) * fb;
        na  += static_cast<double>(fa) * fa;
        nb  += static_cast<double>(fb) * fb;
        const double d = std::fabs(static_cast<double>(fa) - fb);
        if (d > st.max_abs) st.max_abs = d;
    }
    st.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return st;
}

ParityStats compare_bf16_vs_f32(const std::vector<__nv_bfloat16>& a, const std::vector<float>& b) {
    ParityStats st{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb = b[i];
        if (!std::isfinite(fa) || !std::isfinite(fb)) { st.nan_count++; continue; }
        dot += static_cast<double>(fa) * fb;
        na  += static_cast<double>(fa) * fa;
        nb  += static_cast<double>(fb) * fb;
        const double d = std::fabs(static_cast<double>(fa) - fb);
        if (d > st.max_abs) st.max_abs = d;
    }
    st.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return st;
}

ParityStats compare_f32_vs_f32(const std::vector<float>& a, const std::vector<float>& b) {
    ParityStats st{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = a[i];
        const float fb = b[i];
        if (!std::isfinite(fa) || !std::isfinite(fb)) { st.nan_count++; continue; }
        dot += static_cast<double>(fa) * fb;
        na  += static_cast<double>(fa) * fa;
        nb  += static_cast<double>(fb) * fb;
        const double d = std::fabs(static_cast<double>(fa) - fb);
        if (d > st.max_abs) st.max_abs = d;
    }
    st.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return st;
}

static bool check_done_ctr_zero(const uint32_t* d_done, size_t count) {
    std::vector<uint32_t> h(count);
    CK(cudaMemcpy(h.data(), d_done, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (uint32_t v : h) {
        if (v != 0u) return false;
    }
    return true;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

template <typename Fn>
double bench_cold_graph_us(L2Flusher& flusher, Fn&& fn, int warmup = 4, int iters = 17) {
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    fn(st);
    CK(cudaStreamSynchronize(st));

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    fn(st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int i = 0; i < warmup; ++i) {
        flusher.flush(st);
        CK(cudaGraphLaunch(exec, st));
    }
    CK(cudaStreamSynchronize(st));

    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        flusher.flush(st);
        CK(cudaEventRecord(ev0, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }

    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaStreamDestroy(st));
    return median_of(samples);
}

// ============================================================================
// Gate 1A: GDN MXF4 Dense Parity (Wave V3 vs Baseline & vs FP32 Reference)
// ============================================================================
bool run_gate1a_gdn_parity() {
    printf("\n=== [Gate 1A] GDN MXF4 Dense Parity (cos_f32 >= 0.999999 & done_ctr == 0) ===\n");
    bool all_ok = true;

    struct Case {
        const char* name;
        int N;
        int K;
        bool use_s2;
        bool use_splitk;
    };
    const Case cases[] = {
        {"gdn_qkvz_12288",   12288, 2048, true,  true},
        {"gdn_qkvz_10240",   10240, 2048, true,  true},
        {"gdn_out_proj",      2048, 4096, true,  true},
        {"unaligned_N2051_2k", 2051, 2048, true, true},
        {"unaligned_N2051_4k", 2051, 4096, true, true},
        {"null_s2_out_proj",  2048, 4096, false, true},
        {"null_sk_out_proj",  2048, 4096, true,  false},
    };
    const int Ts[] = {1, 2, 5, 8, 9, 13, 16};

    float* d_sk_y = nullptr;
    uint32_t* d_sk_done = nullptr;
    CK(cudaMalloc(&d_sk_y, 65536ULL * 32ULL * sizeof(float)));
    CK(cudaMalloc(&d_sk_done, 1024ULL * sizeof(uint32_t)));
    CK(cudaMemset(d_sk_done, 0, 1024ULL * sizeof(uint32_t)));
    float* d_s2 = nullptr;
    CK(cudaMalloc(&d_s2, sizeof(float)));
    const float h_s2 = 0.73f;
    CK(cudaMemcpy(d_s2, &h_s2, sizeof(float), cudaMemcpyHostToDevice));

    double worst_cos_base = 1.0;
    double worst_cos_ref  = 1.0;

    for (const auto& c : cases) {
        const size_t n_g16 = static_cast<size_t>(c.N) * (c.K >> 4);
        uint64_t* d_wq4 = nullptr;
        uint8_t*  d_ws1 = nullptr;
        __nv_bfloat16* d_x = nullptr;
        __nv_bfloat16* d_y_base = nullptr;
        __nv_bfloat16* d_y_v3   = nullptr;
        float* d_y_ref = nullptr;

        CK(cudaMalloc(&d_wq4, n_g16 * sizeof(uint64_t)));
        CK(cudaMalloc(&d_ws1, n_g16 * sizeof(uint8_t)));
        CK(cudaMalloc(&d_x, 16ULL * c.K * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_y_base, 16ULL * c.N * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_y_v3,   16ULL * c.N * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_y_ref,  16ULL * c.N * sizeof(float)));

        v3_init_nvfp4_kernel<<<static_cast<unsigned>((n_g16 + 255) / 256), 256>>>(d_wq4, d_ws1, n_g16, 0xABC000ULL + c.N);
        v3_init_bf16_kernel<<<(16 * c.K + 255) / 256, 256>>>(d_x, 16ULL * c.K, 0x555000ULL + c.K);
        CK(cudaDeviceSynchronize());

        const float* s2_ptr = c.use_s2 ? d_s2 : nullptr;
        float* sk_y_ptr = c.use_splitk ? d_sk_y : nullptr;
        uint32_t* sk_d_ptr = c.use_splitk ? d_sk_done : nullptr;

        double case_min_base = 1.0;
        double case_min_ref  = 1.0;
        double case_max_diff = 0.0;
        bool   case_ok = true;

        for (int T : Ts) {
            const size_t out_n = static_cast<size_t>(T) * c.N;
            CK(cudaMemset(d_y_base, 0x55, out_n * sizeof(__nv_bfloat16)));
            CK(cudaMemset(d_y_v3,   0xAA, out_n * sizeof(__nv_bfloat16)));

            // Baseline
            optc_set_mxf4_dense_v3(false);
            launch_mxf4_dense_linear(d_x, d_wq4, d_ws1, s2_ptr, d_y_base, T, c.N, c.K, nullptr,
                                     nullptr, nullptr, false, sk_y_ptr, sk_d_ptr, true, false);
            CK(cudaDeviceSynchronize());
            if (c.use_splitk && !check_done_ctr_zero(d_sk_done, 1024)) {
                printf("  [FAIL] %s T=%d: BASE done_ctr non-zero!\n", c.name, T);
                case_ok = false;
            }

            // Wave V3
            optc_set_mxf4_dense_v3(true);
            launch_mxf4_dense_linear(d_x, d_wq4, d_ws1, s2_ptr, d_y_v3, T, c.N, c.K, nullptr,
                                     nullptr, nullptr, false, sk_y_ptr, sk_d_ptr, true, false);
            CK(cudaDeviceSynchronize());
            if (c.use_splitk && !check_done_ctr_zero(d_sk_done, 1024)) {
                printf("  [FAIL] %s T=%d: V3 done_ctr non-zero!\n", c.name, T);
                case_ok = false;
            }

            // FP32 reference
            v3_ref_nvfp4_fp32_kernel<<<dim3((c.N + 255) / 256, T), 256>>>(d_x, d_wq4, d_ws1, s2_ptr, d_y_ref, T, c.N, c.K);
            CK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> h_base(out_n), h_v3(out_n);
            std::vector<float> h_ref(out_n);
            CK(cudaMemcpy(h_base.data(), d_y_base, out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_v3.data(),   d_y_v3,   out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_ref.data(),  d_y_ref,  out_n * sizeof(float),         cudaMemcpyDeviceToHost));

            const auto st_base = compare_bf16_vs_bf16(h_v3, h_base);
            const auto st_ref  = compare_bf16_vs_f32(h_v3, h_ref);

            if (st_base.cos_sim < case_min_base) case_min_base = st_base.cos_sim;
            if (st_ref.cos_sim  < case_min_ref)  case_min_ref  = st_ref.cos_sim;
            if (st_base.max_abs > case_max_diff) case_max_diff = st_base.max_abs;

            if (st_base.nan_count > 0 || st_ref.nan_count > 0 || st_base.cos_sim < 0.999999 || st_ref.cos_sim < 0.999990) {
                printf("  [FAIL] %s T=%d: cos_vs_base=%.9f (max_abs=%.6f), cos_vs_fp32ref=%.9f, nan=%d\n",
                       c.name, T, st_base.cos_sim, st_base.max_abs, st_ref.cos_sim, st_base.nan_count + st_ref.nan_count);
                case_ok = false;
            }
        }

        if (case_min_base < worst_cos_base) worst_cos_base = case_min_base;
        if (case_min_ref  < worst_cos_ref)  worst_cos_ref  = case_min_ref;
        if (!case_ok) all_ok = false;

        printf("  [%s] %-18s (N=%5d,K=%4d) | min cos_vs_base=%.9f | min cos_vs_fp32=%.9f | max_abs_base=%.5f\n",
               case_ok ? "PASS" : "FAIL", c.name, c.N, c.K, case_min_base, case_min_ref, case_max_diff);

        CK(cudaFree(d_wq4));
        CK(cudaFree(d_ws1));
        CK(cudaFree(d_x));
        CK(cudaFree(d_y_base));
        CK(cudaFree(d_y_v3));
        CK(cudaFree(d_y_ref));
    }

    CK(cudaFree(d_s2));
    CK(cudaFree(d_sk_y));
    CK(cudaFree(d_sk_done));
    printf("  => Gate 1A Summary: %s (worst cos_vs_base=%.9f, worst cos_vs_fp32=%.9f)\n",
           all_ok ? "PASS" : "FAIL", worst_cos_base, worst_cos_ref);
    return all_ok;
}

// ============================================================================
// Gate 1B: LM-Head INT6-g32 Parity (Wave V3 vs Baseline, aligned & unaligned V)
// ============================================================================
bool run_gate1b_lmhead_parity() {
    printf("\n=== [Gate 1B] LM-Head INT6-g32 Parity (cos_f32 >= 0.999999 & 100%% Argmax Match) ===\n");
    bool all_ok = true;
    constexpr int H = 2048;
    const int Vs[] = {248320, 151939}; // Qwen4 exact + unaligned odd V
    const int Ts[] = {1, 5, 8, 9, 13, 16};

    double worst_cos = 1.0;
    int total_argmax_checked = 0;
    int total_argmax_matched = 0;

    for (int V : Vs) {
        const size_t n_u32 = static_cast<size_t>(V) * (H >> 3);
        const size_t n_sc  = static_cast<size_t>(V) * (H >> 5);

        uint32_t* d_qlo = nullptr;
        uint16_t* d_qhi = nullptr;
        __half*   d_sc  = nullptr;
        __nv_bfloat16* d_h = nullptr;
        float* d_log_base = nullptr;
        float* d_log_v3   = nullptr;
        float* d_bval = nullptr;
        int32_t* d_bidx = nullptr;
        int32_t* d_tok_base = nullptr;
        int32_t* d_tok_v3   = nullptr;

        CK(cudaMalloc(&d_qlo, n_u32 * sizeof(uint32_t)));
        CK(cudaMalloc(&d_qhi, n_u32 * sizeof(uint16_t)));
        CK(cudaMalloc(&d_sc,  n_sc  * sizeof(__half)));
        CK(cudaMalloc(&d_h,   16ULL * H * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_log_base, 16ULL * V * sizeof(float)));
        CK(cudaMalloc(&d_log_v3,   16ULL * V * sizeof(float)));
        CK(cudaMalloc(&d_bval, 2048ULL * 16ULL * sizeof(float)));
        CK(cudaMalloc(&d_bidx, 2048ULL * 16ULL * sizeof(int32_t)));
        CK(cudaMalloc(&d_tok_base, 16ULL * sizeof(int32_t)));
        CK(cudaMalloc(&d_tok_v3,   16ULL * sizeof(int32_t)));

        v3_init_int6_lmhead_kernel<<<1024, 256>>>(d_qlo, d_qhi, d_sc, n_u32, n_sc, 0xCAFE0000ULL + V);
        v3_init_bf16_kernel<<<(16 * H + 255) / 256, 256>>>(d_h, 16ULL * H, 0xBEEF0000ULL + V);
        CK(cudaDeviceSynchronize());

        for (int T : Ts) {
            const size_t tot = static_cast<size_t>(T) * V;
            std::vector<float> h_log_base(tot), h_log_v3(tot);
            std::vector<int32_t> h_tok_base(T), h_tok_v3(T);

            // 1) tc_batch (log + arg)
            optc_set_lmhead_t16_v3(false);
            launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, d_log_base, T, V, H, nullptr, d_bval, d_bidx, d_tok_base);
            optc_set_lmhead_t16_v3(true);
            launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, d_log_v3,   T, V, H, nullptr, d_bval, d_bidx, d_tok_v3);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h_log_base.data(), d_log_base, tot * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_log_v3.data(),   d_log_v3,   tot * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_tok_base.data(), d_tok_base, T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_tok_v3.data(),   d_tok_v3,   T * sizeof(int32_t), cudaMemcpyDeviceToHost));

            const auto st_tc = compare_f32_vs_f32(h_log_v3, h_log_base);
            if (st_tc.cos_sim < worst_cos) worst_cos = st_tc.cos_sim;
            bool ok_la = (st_tc.nan_count == 0 && st_tc.cos_sim >= 0.999999);
            for (int t = 0; t < T; ++t) {
                total_argmax_checked++;
                if (h_tok_v3[t] == h_tok_base[t]) total_argmax_matched++;
                else ok_la = false;
            }

            // 2) tc_batch (arg_only)
            CK(cudaMemset(d_tok_v3, 0xFF, T * sizeof(int32_t)));
            optc_set_lmhead_t16_v3(true);
            launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, nullptr, T, V, H, nullptr, d_bval, d_bidx, d_tok_v3);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h_tok_v3.data(), d_tok_v3, T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            bool ok_ao = true;
            for (int t = 0; t < T; ++t) {
                total_argmax_checked++;
                if (h_tok_v3[t] == h_tok_base[t]) total_argmax_matched++;
                else ok_ao = false;
            }

            // 3) launch_lm_head_int6_g32 (logits)
            optc_set_lmhead_t16_v3(false);
            launch_lm_head_int6_g32(d_h, d_qlo, d_qhi, d_sc, d_log_base, T, V, H, nullptr);
            optc_set_lmhead_t16_v3(true);
            launch_lm_head_int6_g32(d_h, d_qlo, d_qhi, d_sc, d_log_v3,   T, V, H, nullptr);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h_log_base.data(), d_log_base, tot * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_log_v3.data(),   d_log_v3,   tot * sizeof(float), cudaMemcpyDeviceToHost));
            const auto st_r2 = compare_f32_vs_f32(h_log_v3, h_log_base);
            if (st_r2.cos_sim < worst_cos) worst_cos = st_r2.cos_sim;
            bool ok_r2 = (st_r2.nan_count == 0 && st_r2.cos_sim >= 0.999999);

            const bool ok = ok_la && ok_ao && ok_r2;
            if (!ok) all_ok = false;
            printf("  [%s] V=%6d T=%2d | tc_log+arg cos=%.9f (max=%.5f) | arg_only=%s | r2_log cos=%.9f\n",
                   ok ? "PASS" : "FAIL", V, T, st_tc.cos_sim, st_tc.max_abs, ok_ao ? "EXACT" : "MISMATCH", st_r2.cos_sim);
        }

        CK(cudaFree(d_qlo));
        CK(cudaFree(d_qhi));
        CK(cudaFree(d_sc));
        CK(cudaFree(d_h));
        CK(cudaFree(d_log_base));
        CK(cudaFree(d_log_v3));
        CK(cudaFree(d_bval));
        CK(cudaFree(d_bidx));
        CK(cudaFree(d_tok_base));
        CK(cudaFree(d_tok_v3));
    }

    printf("  => Gate 1B Summary: %s (worst cos_f32=%.9f, argmax=%d/%d exact)\n",
           all_ok ? "PASS" : "FAIL", worst_cos, total_argmax_matched, total_argmax_checked);
    return all_ok;
}

// ============================================================================
// Gate 2: 10x CUDA Graph Replay Determinism (diff_bits == 0)
// ============================================================================
template <typename Fn>
bool verify_graph10_determinism(const char* label, void* d_out, size_t bytes, Fn&& fn, const uint32_t* d_done = nullptr) {
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaGraph_t graph;
    cudaGraphExec_t exec;

    CK(cudaMemsetAsync(d_out, 0, bytes, st));
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    fn(st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<uint8_t> ref_bytes(bytes), cur_bytes(bytes);
    size_t total_diff_bits = 0;
    bool done_ok = true;

    for (int rep = 0; rep < 10; ++rep) {
        CK(cudaMemsetAsync(d_out, 0, bytes, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        if (d_done && !check_done_ctr_zero(d_done, 1024)) done_ok = false;
        CK(cudaMemcpy(cur_bytes.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        if (rep == 0) {
            ref_bytes = cur_bytes;
        } else {
            for (size_t i = 0; i < bytes; ++i) {
                uint8_t x = ref_bytes[i] ^ cur_bytes[i];
                while (x) { total_diff_bits += (x & 1u); x >>= 1; }
            }
        }
    }

    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));

    const bool ok = (total_diff_bits == 0 && done_ok);
    printf("  [%s] %-36s | 10x Graph replay diff_bits=%zu | done_ctr=%s\n",
           ok ? "PASS" : "FAIL", label, total_diff_bits, done_ok ? "0" : "NONZERO");
    return ok;
}

bool run_gate2_graph10() {
    printf("\n=== [Gate 2] 10x CUDA Graph Replay Determinism (diff_bits == 0) ===\n");
    bool all_ok = true;
    optc_set_mxf4_dense_v3(true);
    optc_set_lmhead_t16_v3(true);

    // GDN Graph10
    {
        float* d_sk_y = nullptr;
        uint32_t* d_sk_done = nullptr;
        float* d_s2 = nullptr;
        CK(cudaMalloc(&d_sk_y, 65536ULL * 32ULL * sizeof(float)));
        CK(cudaMalloc(&d_sk_done, 1024ULL * sizeof(uint32_t)));
        CK(cudaMemset(d_sk_done, 0, 1024ULL * sizeof(uint32_t)));
        CK(cudaMalloc(&d_s2, sizeof(float)));
        const float h_s2 = 0.75f;
        CK(cudaMemcpy(d_s2, &h_s2, sizeof(float), cudaMemcpyHostToDevice));

        struct Shape { const char* name; int N; int K; };
        const Shape shapes[] = {{"gdn_qkvz_12288", 12288, 2048}, {"gdn_out_proj", 2048, 4096}};
        for (const auto& sh : shapes) {
            const size_t n_g16 = static_cast<size_t>(sh.N) * (sh.K >> 4);
            uint64_t* d_wq4 = nullptr;
            uint8_t*  d_ws1 = nullptr;
            __nv_bfloat16* d_x = nullptr;
            __nv_bfloat16* d_y = nullptr;
            CK(cudaMalloc(&d_wq4, n_g16 * sizeof(uint64_t)));
            CK(cudaMalloc(&d_ws1, n_g16 * sizeof(uint8_t)));
            CK(cudaMalloc(&d_x, 16ULL * sh.K * sizeof(__nv_bfloat16)));
            CK(cudaMalloc(&d_y, 16ULL * sh.N * sizeof(__nv_bfloat16)));
            v3_init_nvfp4_kernel<<<static_cast<unsigned>((n_g16 + 255) / 256), 256>>>(d_wq4, d_ws1, n_g16, 0x1111ULL + sh.N);
            v3_init_bf16_kernel<<<(16 * sh.K + 255) / 256, 256>>>(d_x, 16ULL * sh.K, 0x2222ULL);
            CK(cudaDeviceSynchronize());

            for (int T : {1, 8, 16}) {
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "%s T=%d", sh.name, T);
                bool ok = verify_graph10_determinism(
                    lbl, d_y, static_cast<size_t>(T) * sh.N * sizeof(__nv_bfloat16),
                    [&](cudaStream_t st) {
                        launch_mxf4_dense_linear(d_x, d_wq4, d_ws1, d_s2, d_y, T, sh.N, sh.K, st,
                                                 nullptr, nullptr, false, d_sk_y, d_sk_done, true, false);
                    },
                    d_sk_done);
                if (!ok) all_ok = false;
            }
            CK(cudaFree(d_wq4));
            CK(cudaFree(d_ws1));
            CK(cudaFree(d_x));
            CK(cudaFree(d_y));
        }
        CK(cudaFree(d_s2));
        CK(cudaFree(d_sk_y));
        CK(cudaFree(d_sk_done));
    }

    // LM-Head Graph10
    {
        constexpr int V = 248320;
        constexpr int H = 2048;
        const size_t n_u32 = static_cast<size_t>(V) * (H >> 3);
        const size_t n_sc  = static_cast<size_t>(V) * (H >> 5);
        uint32_t* d_qlo = nullptr;
        uint16_t* d_qhi = nullptr;
        __half*   d_sc  = nullptr;
        __nv_bfloat16* d_h = nullptr;
        float* d_logits = nullptr;
        float* d_bval = nullptr;
        int32_t* d_bidx = nullptr;
        int32_t* d_tok = nullptr;

        CK(cudaMalloc(&d_qlo, n_u32 * sizeof(uint32_t)));
        CK(cudaMalloc(&d_qhi, n_u32 * sizeof(uint16_t)));
        CK(cudaMalloc(&d_sc,  n_sc  * sizeof(__half)));
        CK(cudaMalloc(&d_h,   16ULL * H * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_logits, 16ULL * V * sizeof(float)));
        CK(cudaMalloc(&d_bval, 2048ULL * 16ULL * sizeof(float)));
        CK(cudaMalloc(&d_bidx, 2048ULL * 16ULL * sizeof(int32_t)));
        CK(cudaMalloc(&d_tok,  16ULL * sizeof(int32_t)));
        v3_init_int6_lmhead_kernel<<<1024, 256>>>(d_qlo, d_qhi, d_sc, n_u32, n_sc, 0xCAFEBABEULL);
        v3_init_bf16_kernel<<<(16 * H + 255) / 256, 256>>>(d_h, 16ULL * H, 0xBEEF0001ULL);
        CK(cudaDeviceSynchronize());

        for (int T : {8, 16}) {
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "lmhead tc_batch arg_only T=%d", T);
            if (!verify_graph10_determinism(lbl, d_tok, T * sizeof(int32_t), [&](cudaStream_t st) {
                    launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, nullptr, T, V, H, st, d_bval, d_bidx, d_tok);
                })) all_ok = false;

            std::snprintf(lbl, sizeof(lbl), "lmhead tc_batch log+arg T=%d", T);
            if (!verify_graph10_determinism(lbl, d_logits, static_cast<size_t>(T) * V * sizeof(float), [&](cudaStream_t st) {
                    launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, d_logits, T, V, H, st, d_bval, d_bidx, d_tok);
                })) all_ok = false;

            std::snprintf(lbl, sizeof(lbl), "lmhead r2_bk256 logits T=%d", T);
            if (!verify_graph10_determinism(lbl, d_logits, static_cast<size_t>(T) * V * sizeof(float), [&](cudaStream_t st) {
                    launch_lm_head_int6_g32(d_h, d_qlo, d_qhi, d_sc, d_logits, T, V, H, st);
                })) all_ok = false;
        }

        CK(cudaFree(d_qlo));
        CK(cudaFree(d_qhi));
        CK(cudaFree(d_sc));
        CK(cudaFree(d_h));
        CK(cudaFree(d_logits));
        CK(cudaFree(d_bval));
        CK(cudaFree(d_bidx));
        CK(cudaFree(d_tok));
    }

    printf("  => Gate 2 Summary: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ============================================================================
// Gate 3: Paired Cold-L2 Benchmark (CTL1 -> CAND -> CTL2)
// ============================================================================
void run_gate3_paired_cold_l2(L2Flusher& flusher) {
    printf("\n=== [Gate 3A] Paired Cold-L2 30-Layer GDN MXF4 Benchmark (CTL1 -> CAND -> CTL2) ===\n");
    constexpr int L = 30;
    struct Shape { const char* name; int N; int K; };
    const Shape shapes[] = {
        {"gdn_qkvz_12288", 12288, 2048},
        {"gdn_qkvz_10240", 10240, 2048},
        {"gdn_out_proj",    2048, 4096},
    };
    const int Ts[] = {1, 8, 16};

    float* d_sk_y = nullptr;
    uint32_t* d_sk_done = nullptr;
    float* d_s2 = nullptr;
    CK(cudaMalloc(&d_sk_y, 65536ULL * 32ULL * sizeof(float)));
    CK(cudaMalloc(&d_sk_done, 1024ULL * sizeof(uint32_t)));
    CK(cudaMemset(d_sk_done, 0, 1024ULL * sizeof(uint32_t)));
    CK(cudaMalloc(&d_s2, sizeof(float)));
    const float h_s2 = 0.75f;
    CK(cudaMemcpy(d_s2, &h_s2, sizeof(float), cudaMemcpyHostToDevice));

    double qkvz12_ctl[3] = {}, qkvz12_cand[3] = {};
    double out_ctl[3] = {}, out_cand[3] = {};

    for (int si = 0; si < 3; ++si) {
        const auto& sh = shapes[si];
        const size_t n_g16 = static_cast<size_t>(sh.N) * static_cast<size_t>(sh.K >> 4);
        const double bytes_30l = static_cast<double>(n_g16) * 9.0 * L;

        std::vector<uint64_t*> wq4(L);
        std::vector<uint8_t*>  ws1(L);
        uint64_t* wq4_all = nullptr;
        uint8_t*  ws1_all = nullptr;
        CK(cudaMalloc(&wq4_all, static_cast<size_t>(L) * n_g16 * sizeof(uint64_t)));
        CK(cudaMalloc(&ws1_all, static_cast<size_t>(L) * n_g16 * sizeof(uint8_t)));
        v3_init_nvfp4_kernel<<<static_cast<unsigned>((static_cast<size_t>(L) * n_g16 + 255) / 256), 256>>>(
            wq4_all, ws1_all, static_cast<size_t>(L) * n_g16, 0x12345678ULL + sh.N);
        for (int l = 0; l < L; ++l) {
            wq4[l] = wq4_all + static_cast<size_t>(l) * n_g16;
            ws1[l] = ws1_all + static_cast<size_t>(l) * n_g16;
        }

        __nv_bfloat16* d_x = nullptr;
        __nv_bfloat16* d_y = nullptr;
        CK(cudaMalloc(&d_x, 16ULL * sh.K * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_y, 16ULL * sh.N * sizeof(__nv_bfloat16)));
        v3_init_bf16_kernel<<<(16 * sh.K + 255) / 256, 256>>>(d_x, 16ULL * sh.K, 0x9999ULL);
        CK(cudaDeviceSynchronize());

        for (int ti = 0; ti < 3; ++ti) {
            const int T = Ts[ti];
            auto run_one = [&](bool v3_on) {
                optc_set_mxf4_dense_v3(v3_on);
                return bench_cold_graph_us(flusher, [&](cudaStream_t st) {
                    for (int l = 0; l < L; ++l) {
                        launch_mxf4_dense_linear(
                            d_x, wq4[l], ws1[l], d_s2, d_y, T, sh.N, sh.K, st,
                            nullptr, nullptr, false, d_sk_y, d_sk_done, true, false);
                    }
                });
            };
            const double ctl1 = run_one(false);
            const double cand = run_one(true);
            const double ctl2 = run_one(false);
            const double ctl_avg = 0.5 * (ctl1 + ctl2);
            const double delta = cand - ctl_avg;
            const double pct = 100.0 * (ctl_avg - cand) / ctl_avg;
            const double gbs = (bytes_30l / (cand * 1e-6)) / 1e9;
            printf("  %-15s T=%2d | CTL1=%6.2f CAND=%6.2f CTL2=%6.2f | CTL_avg=%6.2f | delta=%+6.2f us (%+5.2f%%) | %7.1f GB/s\n",
                   sh.name, T, ctl1, cand, ctl2, ctl_avg, delta, pct, gbs);
            if (si == 0) { qkvz12_ctl[ti] = ctl_avg; qkvz12_cand[ti] = cand; }
            if (si == 2) { out_ctl[ti]    = ctl_avg; out_cand[ti]    = cand; }
        }

        CK(cudaFree(d_x));
        CK(cudaFree(d_y));
        CK(cudaFree(wq4_all));
        CK(cudaFree(ws1_all));
    }

    printf("\n  --- Combined 30-Layer GDN (gdn_qkvz_12288 + gdn_out_proj) ---\n");
    for (int ti = 0; ti < 3; ++ti) {
        const double c = qkvz12_ctl[ti] + out_ctl[ti];
        const double v = qkvz12_cand[ti] + out_cand[ti];
        printf("  GDN_30L_TOTAL   T=%2d | CTL=%6.2f us -> CAND=%6.2f us | delta=%+6.2f us (%+5.2f%%)\n",
               Ts[ti], c, v, v - c, 100.0 * (c - v) / c);
    }

    CK(cudaFree(d_s2));
    CK(cudaFree(d_sk_y));
    CK(cudaFree(d_sk_done));

    printf("\n=== [Gate 3B] Paired Cold-L2 INT6-g32 LM-Head Benchmark (V=248320, H=2048, CTL1 -> CAND -> CTL2) ===\n");
    constexpr int V = 248320;
    constexpr int H = 2048;
    const size_t n_u32 = static_cast<size_t>(V) * (H >> 3);
    const size_t n_sc  = static_cast<size_t>(V) * (H >> 5);
    const double w_bytes = static_cast<double>(n_u32) * 6.0 + static_cast<double>(n_sc) * 2.0;

    uint32_t* d_qlo = nullptr;
    uint16_t* d_qhi = nullptr;
    __half*   d_sc  = nullptr;
    __nv_bfloat16* d_h = nullptr;
    float* d_logits = nullptr;
    float* d_bval = nullptr;
    int32_t* d_bidx = nullptr;
    int32_t* d_tok = nullptr;

    CK(cudaMalloc(&d_qlo, n_u32 * sizeof(uint32_t)));
    CK(cudaMalloc(&d_qhi, n_u32 * sizeof(uint16_t)));
    CK(cudaMalloc(&d_sc,  n_sc  * sizeof(__half)));
    CK(cudaMalloc(&d_h,   16ULL * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_logits, 16ULL * V * sizeof(float)));
    CK(cudaMalloc(&d_bval, 2048ULL * 16ULL * sizeof(float)));
    CK(cudaMalloc(&d_bidx, 2048ULL * 16ULL * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok,  16ULL * sizeof(int32_t)));

    v3_init_int6_lmhead_kernel<<<1024, 256>>>(d_qlo, d_qhi, d_sc, n_u32, n_sc, 0xCAFEBABEULL);
    v3_init_bf16_kernel<<<(16 * H + 255) / 256, 256>>>(d_h, 16ULL * H, 0xBEEF0001ULL);
    CK(cudaDeviceSynchronize());

    for (int T : {8, 16}) {
        auto bench_pair = [&](const char* label, double bytes, auto&& launcher) {
            optc_set_lmhead_t16_v3(false);
            const double ctl1 = bench_cold_graph_us(flusher, launcher);
            optc_set_lmhead_t16_v3(true);
            const double cand = bench_cold_graph_us(flusher, launcher);
            optc_set_lmhead_t16_v3(false);
            const double ctl2 = bench_cold_graph_us(flusher, launcher);
            const double ctl_avg = 0.5 * (ctl1 + ctl2);
            const double delta = cand - ctl_avg;
            const double pct = 100.0 * (ctl_avg - cand) / ctl_avg;
            const double gbs = (bytes / (cand * 1e-6)) / 1e9;
            printf("  %-19s T=%2d | CTL1=%6.2f CAND=%6.2f CTL2=%6.2f | CTL_avg=%6.2f | delta=%+7.2f us (%+5.2f%%) | %7.1f GB/s\n",
                   label, T, ctl1, cand, ctl2, ctl_avg, delta, pct, gbs);
        };

        bench_pair("tc_batch (arg_only)", w_bytes, [&](cudaStream_t st) {
            launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, nullptr, T, V, H, st, d_bval, d_bidx, d_tok);
        });
        bench_pair("tc_batch (log+arg)", w_bytes + static_cast<double>(T) * V * 4.0, [&](cudaStream_t st) {
            launch_lm_head_int6_g32_tc_batch(d_h, d_qlo, d_qhi, d_sc, d_logits, T, V, H, st, d_bval, d_bidx, d_tok);
        });
        bench_pair("r2_bk256 (logits)", w_bytes + static_cast<double>(T) * V * 4.0, [&](cudaStream_t st) {
            launch_lm_head_int6_g32(d_h, d_qlo, d_qhi, d_sc, d_logits, T, V, H, st);
        });
    }

    // Restore defaults
    optc_set_mxf4_dense_v3(true);
    optc_set_lmhead_t16_v3(true);

    CK(cudaFree(d_qlo));
    CK(cudaFree(d_qhi));
    CK(cudaFree(d_sc));
    CK(cudaFree(d_h));
    CK(cudaFree(d_logits));
    CK(cudaFree(d_bval));
    CK(cudaFree(d_bidx));
    CK(cudaFree(d_tok));
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("Device 0: %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

    const bool ok1a = run_gate1a_gdn_parity();
    const bool ok1b = run_gate1b_lmhead_parity();
    const bool ok2  = run_gate2_graph10();

    L2Flusher flusher;
    flusher.init(128ULL * 1024ULL * 1024ULL);
    run_gate3_paired_cold_l2(flusher);
    flusher.destroy();

    const bool all_ok = ok1a && ok1b && ok2;
    printf("\n=== WAVE V3 FINAL VERDICT: %s ===\n", all_ok ? "ALL GATES PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
