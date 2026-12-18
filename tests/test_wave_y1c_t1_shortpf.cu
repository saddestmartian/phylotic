// Wave Y1c Verification Gate & Paired Cold-L2 Benchmark Suite
//   Targets:
//     1) Plain T=1 `gdn_ab` (`OPTC_GDN_AB_T1_Y1`, `gdn_ab_gemv_gate_y1_t1_kernel`)
//     2) Plain T=1 FP8 Dynamic `HC_MIXER` Blackwell PDL (`OPTC_HC_T1_Y1`, 3-stage PDL pipeline)
//     3) Short-Prompt (`T = 17, 32, 60, 88`) GDN v2 (`gdn_conv1d_silu_qkv_l2norm_v2_kernel` +
//        `launch_gdn_wy_ck64_v2_norm_gate_h64`) & W5B4 `gdn_ab` parity + Cold-L2 30L speedup
//     4) `commit_spec_state_prefix` CUDA Graph (`OPTC_COMMIT_GRAPH_Y1`) 0-bit parity + launch speedup
//
// Build (sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math -Xptxas -v ^
//     -Xcompiler "/EHsc /utf-8" -Iinclude -Ikernels ^
//     tests/test_wave_y1c_t1_shortpf.cu -o build/test_wave_y1c.exe

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "qwen4_exact_ops.cuh"
#include "ple_embed_conv.cuh"
#include "fp8_e4m3_gemm.cuh"
#include "gdn_step_fused.cuh"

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
    } else {
        std::printf("  [PASS] %s\n", msg);
    }
}

struct ErrMetrics {
    double max_abs = 0.0;
    double cos_sim = 1.0;
    size_t diff_bits = 0;
    size_t non_finite = 0;
};

ErrMetrics compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    ErrMetrics m{};
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        if (!std::isfinite(r) || !std::isfinite(g)) { ++m.non_finite; continue; }
        m.max_abs = std::max(m.max_abs, std::fabs(r - g));
        dot += r * g;
        nr  += r * r;
        ng  += g * g;
        uint32_t br = 0, bg = 0;
        std::memcpy(&br, &ref[i], 4);
        std::memcpy(&bg, &got[i], 4);
        if (br != bg) ++m.diff_bits;
    }
    const double denom = std::sqrt(nr) * std::sqrt(ng);
    m.cos_sim = (m.non_finite > 0) ? 0.0 : ((denom > 0.0) ? (dot / denom) : 1.0);
    return m;
}

ErrMetrics compare_bf16(const std::vector<__nv_bfloat16>& ref, const std::vector<__nv_bfloat16>& got) {
    ErrMetrics m{};
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(__bfloat162float(ref[i]));
        const double g = static_cast<double>(__bfloat162float(got[i]));
        m.max_abs = std::max(m.max_abs, std::fabs(r - g));
        dot += r * g;
        nr  += r * r;
        ng  += g * g;
        uint16_t br = 0, bg = 0;
        std::memcpy(&br, &ref[i], 2);
        std::memcpy(&bg, &got[i], 2);
        if (br != bg) ++m.diff_bits;
    }
    const double denom = std::sqrt(nr) * std::sqrt(ng);
    m.cos_sim = (denom > 0.0) ? (dot / denom) : 1.0;
    return m;
}

size_t count_diff_bits_bytes(const void* a, const void* b, size_t nbytes) {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    size_t diff = 0;
    for (size_t i = 0; i < nbytes; ++i) {
        uint8_t x = static_cast<uint8_t>(pa[i] ^ pb[i]);
        while (x) {
            x &= static_cast<uint8_t>(x - 1);
            ++diff;
        }
    }
    return diff;
}

std::vector<__nv_bfloat16> rand_bf16(size_t n, float scale, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<__nv_bfloat16> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16(dist(rng));
    return v;
}

std::vector<float> rand_f32(size_t n, float lo, float hi, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

void quantize_fp8_per_row(
    const std::vector<float>& w_f32, int N, int K,
    std::vector<uint8_t>& w_fp8, std::vector<float>& w_sc
) {
    w_fp8.resize(static_cast<size_t>(N) * K);
    w_sc.resize(N);
    for (int r = 0; r < N; ++r) {
        float amax = 1e-6f;
        for (int c = 0; c < K; ++c) {
            amax = std::max(amax, std::fabs(w_f32[static_cast<size_t>(r) * K + c]));
        }
        const float sc = amax / 448.0f;
        const float inv = 1.0f / sc;
        w_sc[r] = sc;
        for (int c = 0; c < K; ++c) {
            float v = w_f32[static_cast<size_t>(r) * K + c] * inv;
            v = std::max(-448.0f, std::min(448.0f, v));
            __nv_fp8_e4m3 f8(v);
            uint8_t b = 0;
            std::memcpy(&b, &f8, 1);
            w_fp8[static_cast<size_t>(r) * K + c] = b;
        }
    }
}

__global__ void l2_flush_kernel(uint4* buf, size_t n_u4, uint32_t salt) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v{salt, salt ^ 0x9e3779b9u, salt + 17u, salt ^ 0x85ebca6bu};
    for (size_t i = idx; i < n_u4; i += stride) {
        buf[i] = v;
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4 = 0;
    uint32_t salt = 1;
    explicit L2Flusher(size_t mb = 128) {
        n_u4 = (mb * 1024ULL * 1024ULL) / sizeof(uint4);
        CK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
    }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
    void flush(cudaStream_t st) {
        l2_flush_kernel<<<1024, 256, 0, st>>>(d_buf, n_u4, salt++);
    }
};

double median_ms(std::vector<float>& vals) {
    std::sort(vals.begin(), vals.end());
    return static_cast<double>(vals[vals.size() / 2]);
}

// ============================================================================
// Test 1: Plain T=1 `gdn_ab` (`OPTC_GDN_AB_T1_Y1`)
// ============================================================================
void test_gdn_ab_t1(cudaStream_t st, L2Flusher& flusher) {
    std::printf("\n=== Test 1: Plain T=1 gdn_ab (OPTC_GDN_AB_T1_Y1) ===\n");

    auto run_parity_case = [&](int Hv, int H, uint32_t seed) {
        auto h_x    = rand_bf16(H, 0.5f, seed + 1);
        auto h_wa   = rand_bf16(static_cast<size_t>(Hv) * H, 0.05f, seed + 2);
        auto h_wb   = rand_bf16(static_cast<size_t>(Hv) * H, 0.05f, seed + 3);
        auto h_Alog = rand_f32(Hv, -3.0f, 0.5f, seed + 4);
        auto h_dt   = rand_f32(Hv, -2.0f, 2.0f, seed + 5);

        __nv_bfloat16 *d_x = nullptr, *d_wa = nullptr, *d_wb = nullptr;
        float *d_Alog = nullptr, *d_dt = nullptr, *d_dec = nullptr, *d_beta = nullptr;
        CK(cudaMalloc(&d_x,    h_x.size() * 2));
        CK(cudaMalloc(&d_wa,   h_wa.size() * 2));
        CK(cudaMalloc(&d_wb,   h_wb.size() * 2));
        CK(cudaMalloc(&d_Alog, h_Alog.size() * 4));
        CK(cudaMalloc(&d_dt,   h_dt.size() * 4));
        CK(cudaMalloc(&d_dec,  Hv * 4));
        CK(cudaMalloc(&d_beta, Hv * 4));
        CK(cudaMemcpy(d_x,    h_x.data(),    h_x.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wa,   h_wa.data(),   h_wa.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wb,   h_wb.data(),   h_wb.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dt,   h_dt.data(),   h_dt.size() * 4, cudaMemcpyHostToDevice));

        // FP64 CPU reference (exact BF16 linear output -> log-decay g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b))
        std::vector<float> ref_dec(Hv), ref_beta(Hv);
        for (int h = 0; h < Hv; ++h) {
            double sa = 0.0, sb = 0.0;
            for (int c = 0; c < H; ++c) {
                const double xv = static_cast<double>(__bfloat162float(h_x[c]));
                sa += xv * static_cast<double>(__bfloat162float(h_wa[static_cast<size_t>(h) * H + c]));
                sb += xv * static_cast<double>(__bfloat162float(h_wb[static_cast<size_t>(h) * H + c]));
            }
            const double a_bf16 = static_cast<double>(__bfloat162float(__float2bfloat16(static_cast<float>(sa))));
            const double b_bf16 = static_cast<double>(__bfloat162float(__float2bfloat16(static_cast<float>(sb))));
            const double xsp = a_bf16 + static_cast<double>(h_dt[h]);
            const double sp = (xsp > 20.0) ? xsp : std::log1p(std::exp(xsp));
            ref_dec[h]  = static_cast<float>(-std::exp(static_cast<double>(h_Alog[h])) * sp);
            ref_beta[h] = static_cast<float>(1.0 / (1.0 + std::exp(-b_bf16)));
        }

        // Baseline Q2 T=1
        optc_set_gdn_ab_t1_y1(false);
        launch_gdn_ab_gemv_gate_fused(d_x, d_wa, d_wb, d_Alog, d_dt, d_dec, d_beta, 1, Hv, H, st, false);
        CK(cudaStreamSynchronize(st));
        std::vector<float> base_dec(Hv), base_beta(Hv);
        CK(cudaMemcpy(base_dec.data(),  d_dec,  Hv * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(base_beta.data(), d_beta, Hv * 4, cudaMemcpyDeviceToHost));

        // Candidate Y1c T=1
        optc_set_gdn_ab_t1_y1(true);
        launch_gdn_ab_gemv_gate_fused(d_x, d_wa, d_wb, d_Alog, d_dt, d_dec, d_beta, 1, Hv, H, st, false);
        CK(cudaStreamSynchronize(st));
        std::vector<float> y1_dec(Hv), y1_beta(Hv);
        CK(cudaMemcpy(y1_dec.data(),  d_dec,  Hv * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y1_beta.data(), d_beta, Hv * 4, cudaMemcpyDeviceToHost));

        auto md_base = compare_f32(base_dec, y1_dec);
        auto mb_base = compare_f32(base_beta, y1_beta);
        auto md_cpu  = compare_f32(ref_dec, y1_dec);
        auto mb_cpu  = compare_f32(ref_beta, y1_beta);
        std::printf("  H=%d Hv=%d vs base: dec max_abs=%.2e cos=%.8f | beta max_abs=%.2e cos=%.8f\n",
                    H, Hv, md_base.max_abs, md_base.cos_sim, mb_base.max_abs, mb_base.cos_sim);
        std::printf("  H=%d Hv=%d vs FP64: dec max_abs=%.2e cos=%.8f | beta max_abs=%.2e cos=%.8f\n",
                    H, Hv, md_cpu.max_abs, md_cpu.cos_sim, mb_cpu.max_abs, mb_cpu.cos_sim);

        char buf[160];
        std::snprintf(buf, sizeof(buf), "gdn_ab T=1 H=%d parity (max_abs <= 1e-6, cos >= 0.9999999)", H);
        check_gate(md_base.max_abs <= 1e-6 && mb_base.max_abs <= 1e-6 &&
                   md_cpu.max_abs <= 1e-5 && mb_cpu.max_abs <= 1e-5 &&
                   md_base.cos_sim >= 0.9999999 && mb_base.cos_sim >= 0.9999999, buf);

        // 10x CUDA Graph determinism
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        launch_gdn_ab_gemv_gate_fused(d_x, d_wa, d_wb, d_Alog, d_dt, d_dec, d_beta, 1, Hv, H, st, false);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(g));

        std::vector<float> g0_d(Hv), g0_b(Hv), gi_d(Hv), gi_b(Hv);
        size_t max_diff = 0;
        for (int it = 0; it < 10; ++it) {
            CK(cudaMemsetAsync(d_dec, 0, Hv * 4, st));
            CK(cudaMemsetAsync(d_beta, 0, Hv * 4, st));
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(gi_d.data(), d_dec, Hv * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gi_b.data(), d_beta, Hv * 4, cudaMemcpyDeviceToHost));
            if (it == 0) { g0_d = gi_d; g0_b = gi_b; }
            else {
                max_diff = std::max(max_diff, count_diff_bits_bytes(g0_d.data(), gi_d.data(), Hv * 4));
                max_diff = std::max(max_diff, count_diff_bits_bytes(g0_b.data(), gi_b.data(), Hv * 4));
            }
        }
        CK(cudaGraphExecDestroy(exec));
        std::snprintf(buf, sizeof(buf), "gdn_ab T=1 H=%d 10x CUDA Graph diff_bits == 0 (got %zu)", H, max_diff);
        check_gate(max_diff == 0, buf);

        cudaFree(d_x); cudaFree(d_wa); cudaFree(d_wb);
        cudaFree(d_Alog); cudaFree(d_dt); cudaFree(d_dec); cudaFree(d_beta);
    };

    run_parity_case(32, 2048, 100);
    run_parity_case(32, 1024, 200);

    // Paired Cold-L2 30L CUDA-Graphed Benchmark (Hv=32, H=2048)
    constexpr int kL = 30;
    constexpr int Hv = 32, H = 2048;
    const size_t w_el = static_cast<size_t>(Hv) * H;
    __nv_bfloat16 *d_x = nullptr, *d_wa = nullptr, *d_wb = nullptr;
    float *d_Alog = nullptr, *d_dt = nullptr, *d_dec = nullptr, *d_beta = nullptr;
    CK(cudaMalloc(&d_x,    static_cast<size_t>(kL) * H * 2));
    CK(cudaMalloc(&d_wa,   static_cast<size_t>(kL) * w_el * 2));
    CK(cudaMalloc(&d_wb,   static_cast<size_t>(kL) * w_el * 2));
    CK(cudaMalloc(&d_Alog, static_cast<size_t>(kL) * Hv * 4));
    CK(cudaMalloc(&d_dt,   static_cast<size_t>(kL) * Hv * 4));
    CK(cudaMalloc(&d_dec,  static_cast<size_t>(kL) * Hv * 4));
    CK(cudaMalloc(&d_beta, static_cast<size_t>(kL) * Hv * 4));
    CK(cudaMemset(d_x, 0x3c, static_cast<size_t>(kL) * H * 2));
    CK(cudaMemset(d_wa, 0x3b, static_cast<size_t>(kL) * w_el * 2));
    CK(cudaMemset(d_wb, 0x3b, static_cast<size_t>(kL) * w_el * 2));
    CK(cudaMemset(d_Alog, 0, static_cast<size_t>(kL) * Hv * 4));
    CK(cudaMemset(d_dt, 0, static_cast<size_t>(kL) * Hv * 4));

    auto capture_30l = [&](bool use_y1) {
        optc_set_gdn_ab_t1_y1(use_y1);
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < kL; ++l) {
            launch_gdn_ab_gemv_gate_fused(
                d_x + static_cast<size_t>(l) * H,
                d_wa + static_cast<size_t>(l) * w_el,
                d_wb + static_cast<size_t>(l) * w_el,
                d_Alog + static_cast<size_t>(l) * Hv,
                d_dt + static_cast<size_t>(l) * Hv,
                d_dec + static_cast<size_t>(l) * Hv,
                d_beta + static_cast<size_t>(l) * Hv,
                1, Hv, H, st, false);
        }
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(g));
        return exec;
    };

    cudaGraphExec_t exec_base = capture_30l(false);
    cudaGraphExec_t exec_y1   = capture_30l(true);
    optc_set_gdn_ab_t1_y1(true);

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int w = 0; w < 5; ++w) {
        flusher.flush(st); CK(cudaGraphLaunch(exec_base, st));
        flusher.flush(st); CK(cudaGraphLaunch(exec_y1, st));
    }
    CK(cudaStreamSynchronize(st));

    constexpr int kIters = 25;
    std::vector<float> t_base(kIters), t_y1(kIters);
    for (int i = 0; i < kIters; ++i) {
        flusher.flush(st);
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(exec_base, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&t_base[i], e0, e1));

        flusher.flush(st);
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(exec_y1, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&t_y1[i], e0, e1));
    }
    const double us_base = median_ms(t_base) * 1000.0;
    const double us_y1   = median_ms(t_y1)   * 1000.0;
    std::printf("  [BENCH Cold-L2 30L Graph] gdn_ab T=1: base=%.2f us (%.2f us/call) vs Y1c=%.2f us (%.2f us/call), delta=%+.2f us\n",
                us_base, us_base / kL, us_y1, us_y1 / kL, us_y1 - us_base);

    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    CK(cudaGraphExecDestroy(exec_base)); CK(cudaGraphExecDestroy(exec_y1));
    cudaFree(d_x); cudaFree(d_wa); cudaFree(d_wb);
    cudaFree(d_Alog); cudaFree(d_dt); cudaFree(d_dec); cudaFree(d_beta);
}

// ============================================================================
// Test 2: Plain T=1 FP8 Dynamic HC Blackwell PDL (`OPTC_HC_T1_Y1`)
// ============================================================================
void test_hc_t1_pdl(cudaStream_t st, L2Flusher& flusher) {
    std::printf("\n=== Test 2: Plain T=1 HC_MIXER Blackwell PDL (OPTC_HC_T1_Y1) ===\n");
    constexpr int H = 2048, H4 = 4 * H, R = 256;

    auto run_case = [&](bool do_wb, bool has_inj, bool want_rot, uint32_t seed) {
        auto h_X0     = rand_bf16(H4, 0.4f, seed + 1);
        auto h_blk    = rand_bf16(H,  0.3f, seed + 2);
        auto h_pinj   = rand_f32(4, -0.5f, 0.5f, seed + 3);
        auto h_gamma  = rand_f32(H4, 0.8f, 1.2f, seed + 4);
        auto h_wdf32  = rand_f32(static_cast<size_t>(R) * H4, -0.05f, 0.05f, seed + 5);
        auto h_wuf32  = rand_f32(static_cast<size_t>(H) * R,  -0.05f, 0.05f, seed + 6);
        auto h_winj   = rand_bf16(static_cast<size_t>(4) * H4, 0.03f, seed + 7);
        std::vector<uint8_t> h_wd8, h_wu8;
        std::vector<float>   h_wdsc, h_wusc;
        quantize_fp8_per_row(h_wdf32, R, H4, h_wd8, h_wdsc);
        quantize_fp8_per_row(h_wuf32, H, R,  h_wu8, h_wusc);

        __nv_bfloat16 *d_X = nullptr, *d_blk = nullptr, *d_winj = nullptr;
        __nv_bfloat16 *d_Xn = nullptr, *d_Md = nullptr, *d_Y = nullptr, *d_Yrot = nullptr;
        uint8_t *d_wd8 = nullptr, *d_wu8 = nullptr;
        float *d_pinj = nullptr, *d_gamma = nullptr, *d_wdsc = nullptr, *d_wusc = nullptr, *d_inj = nullptr;
        CK(cudaMalloc(&d_X,     H4 * 2));
        CK(cudaMalloc(&d_blk,   H * 2));
        CK(cudaMalloc(&d_pinj,  4 * 4));
        CK(cudaMalloc(&d_gamma, H4 * 4));
        CK(cudaMalloc(&d_wd8,   h_wd8.size()));
        CK(cudaMalloc(&d_wdsc,  R * 4));
        CK(cudaMalloc(&d_wu8,   h_wu8.size()));
        CK(cudaMalloc(&d_wusc,  H * 4));
        CK(cudaMalloc(&d_winj,  h_winj.size() * 2));
        CK(cudaMalloc(&d_Xn,    H4 * 2));
        CK(cudaMalloc(&d_Md,    R * 2));
        CK(cudaMalloc(&d_inj,   4 * 4));
        CK(cudaMalloc(&d_Y,     H * 2));
        CK(cudaMalloc(&d_Yrot,  H * 2));

        CK(cudaMemcpy(d_blk,   h_blk.data(),   H * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pinj,  h_pinj.data(),  4 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gamma, h_gamma.data(), H4 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wd8,   h_wd8.data(),   h_wd8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wdsc,  h_wdsc.data(),  R * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wu8,   h_wu8.data(),   h_wu8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wusc,  h_wusc.data(),  H * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_winj,  h_winj.data(),  h_winj.size() * 2, cudaMemcpyHostToDevice));

        optc::HcMatrixView Wd{}, Wu{};
        Wd.fp8 = d_wd8; Wd.fp8_sc = d_wdsc;
        Wu.fp8 = d_wu8; Wu.fp8_sc = d_wusc;

        auto invoke = [&](bool use_y1) {
            optc_set_hc_t1_y1(use_y1);
            if (do_wb) {
                launch_hc_dynamic_fp8_fused<true>(
                    d_X, d_blk, d_pinj, d_gamma, Wd, Wu,
                    has_inj ? d_winj : nullptr, d_Xn, d_Md,
                    has_inj ? d_inj : nullptr, d_Y, want_rot ? d_Yrot : nullptr,
                    1, H, R, st, nullptr, false);
            } else {
                launch_hc_dynamic_fp8_fused<false>(
                    d_X, nullptr, nullptr, d_gamma, Wd, Wu,
                    has_inj ? d_winj : nullptr, d_Xn, d_Md,
                    has_inj ? d_inj : nullptr, d_Y, want_rot ? d_Yrot : nullptr,
                    1, H, R, st, nullptr, false);
            }
        };

        // Baseline
        CK(cudaMemcpy(d_X, h_X0.data(), H4 * 2, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_Y, 0, H * 2));
        CK(cudaMemset(d_inj, 0, 4 * 4));
        invoke(false);
        CK(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> base_X(H4), base_Y(H);
        std::vector<float> base_inj(4);
        CK(cudaMemcpy(base_X.data(),   d_X,   H4 * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(base_Y.data(),   d_Y,   H * 2,  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(base_inj.data(), d_inj, 4 * 4,  cudaMemcpyDeviceToHost));

        // Candidate PDL
        CK(cudaMemcpy(d_X, h_X0.data(), H4 * 2, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_Y, 0, H * 2));
        CK(cudaMemset(d_inj, 0, 4 * 4));
        invoke(true);
        CK(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> y1_X(H4), y1_Y(H);
        std::vector<float> y1_inj(4);
        CK(cudaMemcpy(y1_X.data(),   d_X,   H4 * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y1_Y.data(),   d_Y,   H * 2,  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y1_inj.data(), d_inj, 4 * 4,  cudaMemcpyDeviceToHost));

        auto mX   = compare_bf16(base_X, y1_X);
        auto mY   = compare_bf16(base_Y, y1_Y);
        auto mInj = compare_f32(base_inj, y1_inj);
        std::printf("  WB=%d INJ=%d ROT=%d: X_diff_bits=%zu | Y cos=%.8f max_abs=%.2e | Inj cos=%.8f max_abs=%.2e\n",
                    int(do_wb), int(has_inj), int(want_rot),
                    mX.diff_bits, mY.cos_sim, mY.max_abs, mInj.cos_sim, mInj.max_abs);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "HC T=1 PDL parity WB=%d INJ=%d ROT=%d (X_diff==0, cos>=0.999999)",
                      int(do_wb), int(has_inj), int(want_rot));
        check_gate(mX.diff_bits == 0 && mY.cos_sim >= 0.999999 && (!has_inj || mInj.cos_sim >= 0.999999), buf);

        // 10x CUDA Graph determinism (with DO_WB=true we copy X0 inside/before graph)
        if (!want_rot) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            invoke(true);
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CK(cudaGraphDestroy(g));

            std::vector<__nv_bfloat16> g0_X(H4), g0_Y(H), gi_X(H4), gi_Y(H);
            std::vector<float> g0_inj(4), gi_inj(4);
            size_t max_diff = 0;
            for (int it = 0; it < 10; ++it) {
                CK(cudaMemcpyAsync(d_X, h_X0.data(), H4 * 2, cudaMemcpyHostToDevice, st));
                CK(cudaMemsetAsync(d_Y, 0, H * 2, st));
                CK(cudaMemsetAsync(d_inj, 0, 4 * 4, st));
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(gi_X.data(),   d_X,   H4 * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(gi_Y.data(),   d_Y,   H * 2,  cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(gi_inj.data(), d_inj, 4 * 4,  cudaMemcpyDeviceToHost));
                if (it == 0) { g0_X = gi_X; g0_Y = gi_Y; g0_inj = gi_inj; }
                else {
                    max_diff = std::max(max_diff, count_diff_bits_bytes(g0_X.data(),   gi_X.data(),   H4 * 2));
                    max_diff = std::max(max_diff, count_diff_bits_bytes(g0_Y.data(),   gi_Y.data(),   H * 2));
                    max_diff = std::max(max_diff, count_diff_bits_bytes(g0_inj.data(), gi_inj.data(), 4 * 4));
                }
            }
            CK(cudaGraphExecDestroy(exec));
            std::snprintf(buf, sizeof(buf), "HC T=1 PDL 10x Graph WB=%d INJ=%d diff_bits==0 (got %zu)",
                          int(do_wb), int(has_inj), max_diff);
            check_gate(max_diff == 0, buf);
        }

        cudaFree(d_X); cudaFree(d_blk); cudaFree(d_pinj); cudaFree(d_gamma);
        cudaFree(d_wd8); cudaFree(d_wdsc); cudaFree(d_wu8); cudaFree(d_wusc);
        cudaFree(d_winj); cudaFree(d_Xn); cudaFree(d_Md); cudaFree(d_inj);
        cudaFree(d_Y); cudaFree(d_Yrot);
    };

    run_case(false, true,  false, 300);
    run_case(true,  true,  false, 400);
    run_case(false, false, false, 500);
    run_case(true,  false, false, 600);
    run_case(true,  true,  true,  700);

    // Paired Cold-L2 81L CUDA-Graphed Benchmark (40 attn + 40 mlp + 1 final_hc; ~216 MiB unique weights >> 96 MiB L2!)
    constexpr int kL = 81;
    const size_t wd_sz = static_cast<size_t>(R) * H4;
    const size_t wu_sz = static_cast<size_t>(H) * R;
    const size_t wi_sz = static_cast<size_t>(4) * H4;
    __nv_bfloat16 *d_X = nullptr, *d_blk = nullptr, *d_winj = nullptr;
    __nv_bfloat16 *d_Xn = nullptr, *d_Md = nullptr, *d_Y = nullptr;
    uint8_t *d_wd8 = nullptr, *d_wu8 = nullptr;
    float *d_pinj = nullptr, *d_gamma = nullptr, *d_wdsc = nullptr, *d_wusc = nullptr, *d_inj = nullptr;
    CK(cudaMalloc(&d_X,     H4 * 2));
    CK(cudaMalloc(&d_blk,   H * 2));
    CK(cudaMalloc(&d_pinj,  4 * 4));
    CK(cudaMalloc(&d_gamma, static_cast<size_t>(kL) * H4 * 4));
    CK(cudaMalloc(&d_wd8,   static_cast<size_t>(kL) * wd_sz));
    CK(cudaMalloc(&d_wdsc,  static_cast<size_t>(kL) * R * 4));
    CK(cudaMalloc(&d_wu8,   static_cast<size_t>(kL) * wu_sz));
    CK(cudaMalloc(&d_wusc,  static_cast<size_t>(kL) * H * 4));
    CK(cudaMalloc(&d_winj,  static_cast<size_t>(kL) * wi_sz * 2));
    CK(cudaMalloc(&d_Xn,    H4 * 2));
    CK(cudaMalloc(&d_Md,    R * 2));
    CK(cudaMalloc(&d_inj,   4 * 4));
    CK(cudaMalloc(&d_Y,     H * 2));

    CK(cudaMemset(d_X, 0x3c, H4 * 2));
    CK(cudaMemset(d_blk, 0x3b, H * 2));
    CK(cudaMemset(d_pinj, 0, 4 * 4));
    CK(cudaMemset(d_gamma, 0x3f, static_cast<size_t>(kL) * H4 * 4));
    CK(cudaMemset(d_wd8, 0x38, static_cast<size_t>(kL) * wd_sz));
    CK(cudaMemset(d_wdsc, 0x3c, static_cast<size_t>(kL) * R * 4));
    CK(cudaMemset(d_wu8, 0x38, static_cast<size_t>(kL) * wu_sz));
    CK(cudaMemset(d_wusc, 0x3c, static_cast<size_t>(kL) * H * 4));
    CK(cudaMemset(d_winj, 0x3b, static_cast<size_t>(kL) * wi_sz * 2));

    auto capture_81l = [&](bool use_y1) {
        optc_set_hc_t1_y1(use_y1);
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < kL; ++l) {
            optc::HcMatrixView Wd{}, Wu{};
            Wd.fp8    = d_wd8  + static_cast<size_t>(l) * wd_sz;
            Wd.fp8_sc = d_wdsc + static_cast<size_t>(l) * R;
            Wu.fp8    = d_wu8  + static_cast<size_t>(l) * wu_sz;
            Wu.fp8_sc = d_wusc + static_cast<size_t>(l) * H;
            const float* g_ptr = d_gamma + static_cast<size_t>(l) * H4;
            const __nv_bfloat16* wi_ptr = (l < 80) ? (d_winj + static_cast<size_t>(l) * wi_sz) : nullptr;
            float* inj_ptr = (l < 80) ? d_inj : nullptr;
            if ((l & 1) == 1 && l < 80) {
                launch_hc_dynamic_fp8_fused<true>(
                    d_X, d_blk, d_pinj, g_ptr, Wd, Wu, wi_ptr,
                    d_Xn, d_Md, inj_ptr, d_Y, nullptr, 1, H, R, st, nullptr, false);
            } else {
                launch_hc_dynamic_fp8_fused<false>(
                    d_X, nullptr, nullptr, g_ptr, Wd, Wu, wi_ptr,
                    d_Xn, d_Md, inj_ptr, d_Y, nullptr, 1, H, R, st, nullptr, false);
            }
        }
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(g));
        return exec;
    };

    cudaGraphExec_t exec_base = capture_81l(false);
    cudaGraphExec_t exec_y1   = capture_81l(true);
    optc_set_hc_t1_y1(true);

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int w = 0; w < 5; ++w) {
        flusher.flush(st); CK(cudaGraphLaunch(exec_base, st));
        flusher.flush(st); CK(cudaGraphLaunch(exec_y1, st));
    }
    CK(cudaStreamSynchronize(st));

    constexpr int kIters = 21;
    std::vector<float> t_base(kIters), t_y1(kIters);
    for (int i = 0; i < kIters; ++i) {
        flusher.flush(st);
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(exec_base, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&t_base[i], e0, e1));

        flusher.flush(st);
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(exec_y1, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&t_y1[i], e0, e1));
    }
    const double us_base = median_ms(t_base) * 1000.0;
    const double us_y1   = median_ms(t_y1)   * 1000.0;
    const double pct     = (us_y1 - us_base) / us_base * 100.0;
    std::printf("  [BENCH Cold-L2 81L Graph] HC T=1: base=%.2f us (%.2f us/call) vs Y1c PDL=%.2f us (%.2f us/call), delta=%+.2f us (%+.1f%%)\n",
                us_base, us_base / kL, us_y1, us_y1 / kL, us_y1 - us_base, pct);
    check_gate(us_y1 < us_base, "HC T=1 PDL Cold-L2 81L strictly faster than baseline");

    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    CK(cudaGraphExecDestroy(exec_base)); CK(cudaGraphExecDestroy(exec_y1));
    cudaFree(d_X); cudaFree(d_blk); cudaFree(d_pinj); cudaFree(d_gamma);
    cudaFree(d_wd8); cudaFree(d_wdsc); cudaFree(d_wu8); cudaFree(d_wusc);
    cudaFree(d_winj); cudaFree(d_Xn); cudaFree(d_Md); cudaFree(d_inj); cudaFree(d_Y);
}

// ============================================================================
// Test 3: Short-Prefill (`T = 17, 32, 60, 88`) GDN v2 Parity + Cold-L2 Speedup
// ============================================================================
void test_short_prefill_gdn_v2(cudaStream_t st, L2Flusher& flusher) {
    std::printf("\n=== Test 3: Short-Prefill (T=17, 32, 60, 88) GDN v2 & W5B4 a/b ===\n");
    constexpr int Hk = 16, Hv = 32, D = 128, H = 2048;
    constexpr int C_k = Hk * D, C_v = Hv * D, C_qkv = 2 * C_k + C_v, C_tot = C_qkv + C_v;
    constexpr size_t S_el = static_cast<size_t>(Hv) * D * D;
    constexpr size_t Conv_el = static_cast<size_t>(C_qkv) * 3;
    const int n_qkv_heads = 2 * Hk + Hv;

    const int test_Ts[] = {17, 32, 60, 88};
    for (int T : test_Ts) {
        const uint32_t seed = 1000u + static_cast<uint32_t>(T) * 17u;
        auto h_qkvz   = rand_bf16(static_cast<size_t>(T) * C_tot, 0.3f, seed + 1);
        auto h_conv0  = rand_bf16(Conv_el, 0.25f, seed + 2);
        auto h_convw  = rand_bf16(static_cast<size_t>(C_qkv) * 4, 0.2f, seed + 3);
        auto h_S0     = rand_f32(S_el, -0.05f, 0.05f, seed + 4);
        auto h_dec    = rand_f32(static_cast<size_t>(T) * Hv, -0.40f, -0.01f, seed + 5); // negative log-decay g <= 0
        auto h_beta   = rand_f32(static_cast<size_t>(T) * Hv, 0.05f, 0.40f, seed + 6);
        auto h_gamma  = rand_f32(D, 0.8f, 1.2f, seed + 7);
        auto h_x_ab   = rand_bf16(static_cast<size_t>(T) * H, 0.4f, seed + 8);
        auto h_wa     = rand_bf16(static_cast<size_t>(Hv) * H, 0.04f, seed + 9);
        auto h_wb     = rand_bf16(static_cast<size_t>(Hv) * H, 0.04f, seed + 10);
        auto h_Alog   = rand_f32(Hv, -2.5f, 0.3f, seed + 11);
        auto h_dt     = rand_f32(Hv, -1.5f, 1.5f, seed + 12);

        __nv_bfloat16 *d_qkvz = nullptr, *d_conv_ref = nullptr, *d_conv_v2 = nullptr, *d_convw = nullptr;
        __nv_bfloat16 *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_Z = nullptr;
        __nv_bfloat16 *d_Yref = nullptr, *d_Yv2_rot = nullptr, *d_Yraw = nullptr;
        float *d_Sref = nullptr, *d_Sv2 = nullptr, *d_dec = nullptr, *d_beta = nullptr, *d_gamma = nullptr;
        uint8_t *d_Yfp8 = nullptr;
        float *d_Yfp8_sc = nullptr;
        void* d_ws = nullptr;
        const size_t ws_bytes = gdn_ck64_v2_workspace_bytes(std::max(T, 128), Hv);

        CK(cudaMalloc(&d_qkvz,     h_qkvz.size() * 2));
        CK(cudaMalloc(&d_conv_ref, Conv_el * 2));
        CK(cudaMalloc(&d_conv_v2,  Conv_el * 2));
        CK(cudaMalloc(&d_convw,    h_convw.size() * 2));
        CK(cudaMalloc(&d_Q,        static_cast<size_t>(T) * C_k * 2));
        CK(cudaMalloc(&d_K,        static_cast<size_t>(T) * C_k * 2));
        CK(cudaMalloc(&d_V,        static_cast<size_t>(T) * C_v * 2));
        CK(cudaMalloc(&d_Z,        static_cast<size_t>(T) * C_v * 2));
        CK(cudaMalloc(&d_Yref,     static_cast<size_t>(T) * C_v * 2));
        CK(cudaMalloc(&d_Yv2_rot,  static_cast<size_t>(T) * C_v * 2));
        CK(cudaMalloc(&d_Yraw,     static_cast<size_t>(T) * C_v * 2));
        CK(cudaMalloc(&d_Sref,     S_el * 4));
        CK(cudaMalloc(&d_Sv2,      S_el * 4));
        CK(cudaMalloc(&d_dec,      static_cast<size_t>(T) * Hv * 4));
        CK(cudaMalloc(&d_beta,     static_cast<size_t>(T) * Hv * 4));
        CK(cudaMalloc(&d_gamma,    D * 4));
        CK(cudaMalloc(&d_Yfp8,     static_cast<size_t>(T) * C_v));
        CK(cudaMalloc(&d_Yfp8_sc,  static_cast<size_t>(T) * 4));
        CK(cudaMalloc(&d_ws,       ws_bytes));

        CK(cudaMemcpy(d_qkvz,     h_qkvz.data(),  h_qkvz.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_conv_ref, h_conv0.data(), Conv_el * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_conv_v2,  h_conv0.data(), Conv_el * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_convw,    h_convw.data(), h_convw.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Sref,     h_S0.data(),    S_el * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Sv2,      h_S0.data(),    S_el * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dec,      h_dec.data(),   h_dec.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_beta,     h_beta.data(),  h_beta.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gamma,    h_gamma.data(), D * 4, cudaMemcpyHostToDevice));

        // 1) Serial reference: split_conv1d_silu_l2norm + fused_gdn_step_norm (unrotated BF16)
        launch_gdn_conv1d_silu_qkv_l2norm_prefill(d_qkvz, d_conv_ref, d_convw, d_Q, d_K, d_V, d_Z, T, Hk, Hv, st);
        launch_fused_gdn_step_norm(d_Sref, d_Q, d_K, d_V, d_Z, d_dec, d_beta, d_gamma, d_Yref, T, Hk, Hv, st, /*use_sigmoid=*/false, /*update_state=*/true);

        // 2) Short-Prefill Y1c GDN v2 (direct FP8 emit path + conv_state update)
        gdn_conv1d_silu_qkv_l2norm_v2_kernel<<<dim3((n_qkv_heads + 3) / 4, (T + 63) / 64), 128, 0, st>>>(
            d_qkvz, d_conv_v2, d_convw, d_Q, d_K, d_V, 0, T, Hk, Hv);
        launch_gdn_wy_ck64_v2_norm_gate_h64<16>(
            d_Sv2, d_ws, d_qkvz, d_conv_v2, d_Q, d_K, d_V, d_dec, d_beta, d_gamma,
            d_Yraw, nullptr, T, Hk, Hv, /*use_sigmoid=*/false, st,
            nullptr, nullptr, nullptr, nullptr, d_Yfp8, d_Yfp8_sc, 1.0f / 448.0f, 0, T);
        CK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> h_Yref(static_cast<size_t>(T) * C_v);
        std::vector<uint8_t> h_Yfp8(static_cast<size_t>(T) * C_v);
        std::vector<float> h_Yfp8_sc(T), h_Sref(S_el), h_Sv2(S_el);
        std::vector<__nv_bfloat16> h_cref(Conv_el), h_cv2(Conv_el);
        CK(cudaMemcpy(h_Yref.data(),    d_Yref,     h_Yref.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_Yfp8.data(),    d_Yfp8,     h_Yfp8.size(),     cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_Yfp8_sc.data(), d_Yfp8_sc,  T * 4,             cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_Sref.data(),    d_Sref,     S_el * 4,          cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_Sv2.data(),     d_Sv2,      S_el * 4,          cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_cref.data(),    d_conv_ref, Conv_el * 2,       cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_cv2.data(),     d_conv_v2,  Conv_el * 2,       cudaMemcpyDeviceToHost));

        std::vector<float> f_Yref(h_Yref.size()), f_Yv2(h_Yref.size());
        for (int t = 0; t < T; ++t) {
            const float sc = h_Yfp8_sc[t];
            for (int c = 0; c < C_v; ++c) {
                const size_t idx = static_cast<size_t>(t) * C_v + c;
                f_Yref[idx] = __bfloat162float(h_Yref[idx]);
                __nv_fp8_e4m3 q;
                std::memcpy(&q, &h_Yfp8[idx], 1);
                f_Yv2[idx] = static_cast<float>(q) * sc;
            }
        }
        auto mY = compare_f32(f_Yref, f_Yv2);
        auto mS = compare_f32(h_Sref, h_Sv2);
        auto mC = compare_bf16(h_cref, h_cv2);

        // Also test W5B4 gdn_ab parity vs canonical baseline at this T
        __nv_bfloat16 *d_xab = nullptr, *d_wa = nullptr, *d_wb = nullptr;
        float *d_Alog = nullptr, *d_dt = nullptr, *d_dec_ref = nullptr, *d_beta_ref = nullptr, *d_dec_w5 = nullptr, *d_beta_w5 = nullptr;
        CK(cudaMalloc(&d_xab,      h_x_ab.size() * 2));
        CK(cudaMalloc(&d_wa,       h_wa.size() * 2));
        CK(cudaMalloc(&d_wb,       h_wb.size() * 2));
        CK(cudaMalloc(&d_Alog,     Hv * 4));
        CK(cudaMalloc(&d_dt,       Hv * 4));
        CK(cudaMalloc(&d_dec_ref,  static_cast<size_t>(T) * Hv * 4));
        CK(cudaMalloc(&d_beta_ref, static_cast<size_t>(T) * Hv * 4));
        CK(cudaMalloc(&d_dec_w5,   static_cast<size_t>(T) * Hv * 4));
        CK(cudaMalloc(&d_beta_w5,  static_cast<size_t>(T) * Hv * 4));
        CK(cudaMemcpy(d_xab,  h_x_ab.data(), h_x_ab.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wa,   h_wa.data(),   h_wa.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wb,   h_wb.data(),   h_wb.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Alog, h_Alog.data(), Hv * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dt,   h_dt.data(),   Hv * 4, cudaMemcpyHostToDevice));

        launch_gdn_ab_gemv_gate_fused(d_xab, d_wa, d_wb, d_Alog, d_dt, d_dec_ref, d_beta_ref, T, Hv, H, st, /*canonical=*/true);
        gdn_ab_gemv_gate_w5b4_kernel<<<dim3(Hv, (T + 3) / 4), 256, 0, st>>>(d_xab, d_wa, d_wb, d_Alog, d_dt, d_dec_w5, d_beta_w5, T, Hv, H);
        CK(cudaStreamSynchronize(st));

        std::vector<float> dr(static_cast<size_t>(T) * Hv), br(static_cast<size_t>(T) * Hv);
        std::vector<float> dw(static_cast<size_t>(T) * Hv), bw(static_cast<size_t>(T) * Hv);
        CK(cudaMemcpy(dr.data(), d_dec_ref,  dr.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(br.data(), d_beta_ref, br.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(dw.data(), d_dec_w5,   dw.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(bw.data(), d_beta_w5,  bw.size() * 4, cudaMemcpyDeviceToHost));
        auto mAbD = compare_f32(dr, dw);
        auto mAbB = compare_f32(br, bw);

        std::printf("  T=%2d: GDN_v2_fp8 Y cos=%.6f | S cos=%.7f max_abs=%.2e | conv_state diff_bits=%zu | ab_w5b4 max_abs=%.2e\n",
                    T, mY.cos_sim, mS.cos_sim, mS.max_abs, mC.diff_bits, std::max(mAbD.max_abs, mAbB.max_abs));
        char buf[160];
        std::snprintf(buf, sizeof(buf), "Short-Prefill T=%d GDN v2 parity (finite, Y>=0.999, S>=0.9999, conv_diff==0, ab<=1e-5)", T);
        check_gate(mY.non_finite == 0 && mS.non_finite == 0 &&
                   mY.cos_sim >= 0.999 && mS.cos_sim >= 0.9999 && mC.diff_bits == 0 &&
                   mAbD.max_abs <= 1e-5 && mAbB.max_abs <= 1e-5, buf);

        // Cold-L2 30L timing at T = 32, 60, 88 (serial step_norm vs GDN v2 direct FP8)
        if (T >= 32) {
            constexpr int kL = 30;
            float* d_S30 = nullptr;
            __nv_bfloat16* d_c30 = nullptr;
            CK(cudaMalloc(&d_S30, static_cast<size_t>(kL) * S_el * 4));
            CK(cudaMalloc(&d_c30, static_cast<size_t>(kL) * Conv_el * 2));
            CK(cudaMemset(d_S30, 0, static_cast<size_t>(kL) * S_el * 4));
            CK(cudaMemset(d_c30, 0, static_cast<size_t>(kL) * Conv_el * 2));

            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

            auto run_serial_30 = [&]() {
                for (int l = 0; l < kL; ++l) {
                    float* Sl = d_S30 + static_cast<size_t>(l) * S_el;
                    __nv_bfloat16* cl = d_c30 + static_cast<size_t>(l) * Conv_el;
                    launch_gdn_conv1d_silu_qkv_l2norm_prefill(d_qkvz, cl, d_convw, d_Q, d_K, d_V, d_Z, T, Hk, Hv, st);
                    launch_fused_gdn_step_norm(Sl, d_Q, d_K, d_V, d_Z, d_dec, d_beta, d_gamma, d_Yref, T, Hk, Hv, st, false, true);
                }
            };
            auto run_v2_30 = [&]() {
                for (int l = 0; l < kL; ++l) {
                    float* Sl = d_S30 + static_cast<size_t>(l) * S_el;
                    __nv_bfloat16* cl = d_c30 + static_cast<size_t>(l) * Conv_el;
                    gdn_conv1d_silu_qkv_l2norm_v2_kernel<<<dim3((n_qkv_heads + 3) / 4, (T + 63) / 64), 128, 0, st>>>(
                        d_qkvz, cl, d_convw, d_Q, d_K, d_V, 0, T, Hk, Hv);
                    launch_gdn_wy_ck64_v2_norm_gate_h64<16>(
                        Sl, d_ws, d_qkvz, cl, d_Q, d_K, d_V, d_dec, d_beta, d_gamma,
                        d_Yraw, nullptr, T, Hk, Hv, false, st,
                        nullptr, nullptr, nullptr, nullptr, d_Yfp8, d_Yfp8_sc, 1.0f / 448.0f, 0, T);
                }
            };

            run_serial_30(); run_v2_30();
            CK(cudaStreamSynchronize(st));

            constexpr int kIters = 7;
            std::vector<float> ts(kIters), tv(kIters);
            for (int i = 0; i < kIters; ++i) {
                flusher.flush(st);
                CK(cudaEventRecord(e0, st)); run_serial_30(); CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ts[i], e0, e1));

                flusher.flush(st);
                CK(cudaEventRecord(e0, st)); run_v2_30(); CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&tv[i], e0, e1));
            }
            const double us_ser = median_ms(ts) * 1000.0;
            const double us_v2  = median_ms(tv) * 1000.0;
            std::printf("  [BENCH Cold-L2 30L] T=%2d GDN: serial=%.1f us (%.1f us/L) vs Y1c v2=%.1f us (%.1f us/L), speedup=%.2fx (%+.1f us)\n",
                        T, us_ser, us_ser / kL, us_v2, us_v2 / kL, us_ser / us_v2, us_v2 - us_ser);
            std::snprintf(buf, sizeof(buf), "Short-Prefill T=%d GDN v2 faster than serial", T);
            check_gate(us_v2 < us_ser, buf);

            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            cudaFree(d_S30); cudaFree(d_c30);
        }

        cudaFree(d_xab); cudaFree(d_wa); cudaFree(d_wb); cudaFree(d_Alog); cudaFree(d_dt);
        cudaFree(d_dec_ref); cudaFree(d_beta_ref); cudaFree(d_dec_w5); cudaFree(d_beta_w5);
        cudaFree(d_qkvz); cudaFree(d_conv_ref); cudaFree(d_conv_v2); cudaFree(d_convw);
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_Z);
        cudaFree(d_Yref); cudaFree(d_Yv2_rot); cudaFree(d_Yraw);
        cudaFree(d_Sref); cudaFree(d_Sv2); cudaFree(d_dec); cudaFree(d_beta); cudaFree(d_gamma);
        cudaFree(d_Yfp8); cudaFree(d_Yfp8_sc); cudaFree(d_ws);
    }
}

// ============================================================================
// Test 4: `commit_spec_state_prefix` CUDA Graph (`OPTC_COMMIT_GRAPH_Y1`)
// ============================================================================
void test_commit_prefix_graph(cudaStream_t st, L2Flusher& flusher) {
    std::printf("\n=== Test 4: commit_spec_state_prefix CUDA Graph (OPTC_COMMIT_GRAPH_Y1) ===\n");
    constexpr int n_gdn = 30, Hk = 16, Hv = 32, D = 128, H = 2048;
    constexpr int C_k = Hk * D, C_v = Hv * D, C_qkv = 2 * C_k + C_v;
    constexpr int spec_T_cap = 16, T_verify = 8, n_commit = 4;
    constexpr size_t S_all_el    = static_cast<size_t>(n_gdn) * Hv * D * D;
    constexpr size_t Conv_all_el = static_cast<size_t>(n_gdn) * C_qkv * 3;
    constexpr size_t Ple_st_el   = static_cast<size_t>(4 * H) * 12;
    constexpr size_t Tap_el      = static_cast<size_t>(5) * T_verify * H;

    auto h_S0     = rand_f32(S_all_el, -0.05f, 0.05f, 901);
    auto h_K      = rand_bf16(static_cast<size_t>(n_gdn) * spec_T_cap * C_k, 0.1f, 902);
    auto h_V      = rand_bf16(static_cast<size_t>(n_gdn) * spec_T_cap * C_v, 0.1f, 903);
    auto h_dec    = rand_f32(static_cast<size_t>(n_gdn) * spec_T_cap * Hv, -0.40f, -0.01f, 904);
    auto h_beta   = rand_f32(static_cast<size_t>(n_gdn) * spec_T_cap * Hv, 0.05f, 0.35f, 905);
    auto h_conv0  = rand_bf16(Conv_all_el, 0.2f, 906);
    auto h_cin    = rand_bf16(static_cast<size_t>(n_gdn) * spec_T_cap * C_qkv, 0.2f, 907);
    auto h_ple0   = rand_bf16(Ple_st_el, 0.2f, 908);
    auto h_plegvn = rand_bf16(static_cast<size_t>(T_verify) * 4 * H, 0.2f, 909);
    auto h_tap0   = rand_bf16(Tap_el, 0.3f, 910);

    float *d_S = nullptr, *d_dec = nullptr, *d_beta = nullptr;
    __nv_bfloat16 *d_K = nullptr, *d_V = nullptr, *d_conv = nullptr, *d_cin = nullptr;
    __nv_bfloat16 *d_ple = nullptr, *d_plegvn = nullptr, *d_tap = nullptr;
    CK(cudaMalloc(&d_S,      S_all_el * 4));
    CK(cudaMalloc(&d_K,      h_K.size() * 2));
    CK(cudaMalloc(&d_V,      h_V.size() * 2));
    CK(cudaMalloc(&d_dec,    h_dec.size() * 4));
    CK(cudaMalloc(&d_beta,   h_beta.size() * 4));
    CK(cudaMalloc(&d_conv,   Conv_all_el * 2));
    CK(cudaMalloc(&d_cin,    h_cin.size() * 2));
    CK(cudaMalloc(&d_ple,    Ple_st_el * 2));
    CK(cudaMalloc(&d_plegvn, h_plegvn.size() * 2));
    CK(cudaMalloc(&d_tap,    Tap_el * 2));

    CK(cudaMemcpy(d_K,      h_K.data(),      h_K.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_V,      h_V.data(),      h_V.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dec,    h_dec.data(),    h_dec.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_beta,   h_beta.data(),   h_beta.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cin,    h_cin.data(),    h_cin.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_plegvn, h_plegvn.data(), h_plegvn.size() * 2, cudaMemcpyHostToDevice));

    auto enqueue_4 = [&]() {
        launch_gdn_commit_state_all_layers(d_S, d_K, d_V, d_dec, d_beta, n_commit, spec_T_cap, Hk, Hv, n_gdn, st, nullptr, 0);
        gdn_conv_commit_all_layers_kernel<<<dim3((C_qkv + 255) / 256, n_gdn), 256, 0, st>>>(d_conv, d_cin, n_commit, spec_T_cap, C_qkv);
        ple_conv_commit_kernel<<<(4 * H + 255) / 256, 256, 0, st>>>(d_plegvn, d_ple, n_commit, 4 * H);
        launch_compact_dmtp_taps_bf16(d_tap, T_verify, n_commit - 1, H, st);
    };

    // Eager baseline
    CK(cudaMemcpy(d_S,    h_S0.data(),    S_all_el * 4,    cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_conv, h_conv0.data(), Conv_all_el * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ple,  h_ple0.data(),  Ple_st_el * 2,   cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tap,  h_tap0.data(),  Tap_el * 2,      cudaMemcpyHostToDevice));
    enqueue_4();
    CK(cudaStreamSynchronize(st));

    std::vector<float> e_S(S_all_el);
    std::vector<__nv_bfloat16> e_conv(Conv_all_el), e_ple(Ple_st_el), e_tap(5 * H);
    CK(cudaMemcpy(e_S.data(),    d_S,    S_all_el * 4,    cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(e_conv.data(), d_conv, Conv_all_el * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(e_ple.data(),  d_ple,  Ple_st_el * 2,   cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(e_tap.data(),  d_tap,  5 * H * 2,       cudaMemcpyDeviceToHost));

    // Captured CUDA Graph
    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    enqueue_4();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(g));

    CK(cudaMemcpy(d_S,    h_S0.data(),    S_all_el * 4,    cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_conv, h_conv0.data(), Conv_all_el * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ple,  h_ple0.data(),  Ple_st_el * 2,   cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tap,  h_tap0.data(),  Tap_el * 2,      cudaMemcpyHostToDevice));
    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));

    std::vector<float> g_S(S_all_el);
    std::vector<__nv_bfloat16> g_conv(Conv_all_el), g_ple(Ple_st_el), g_tap(5 * H);
    CK(cudaMemcpy(g_S.data(),    d_S,    S_all_el * 4,    cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_conv.data(), d_conv, Conv_all_el * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_ple.data(),  d_ple,  Ple_st_el * 2,   cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_tap.data(),  d_tap,  5 * H * 2,       cudaMemcpyDeviceToHost));

    const size_t diff_S    = count_diff_bits_bytes(e_S.data(),    g_S.data(),    S_all_el * 4);
    const size_t diff_conv = count_diff_bits_bytes(e_conv.data(), g_conv.data(), Conv_all_el * 2);
    const size_t diff_ple  = count_diff_bits_bytes(e_ple.data(),  g_ple.data(),  Ple_st_el * 2);
    const size_t diff_tap  = count_diff_bits_bytes(e_tap.data(),  g_tap.data(),  5 * H * 2);
    std::printf("  Commit Graph vs eager diff_bits: S=%zu conv=%zu ple=%zu tap=%zu\n",
                diff_S, diff_conv, diff_ple, diff_tap);
    check_gate((diff_S | diff_conv | diff_ple | diff_tap) == 0, "Commit Graph 0-bit exact parity vs eager 4-kernel launch");

    // Wall-time benchmark (CPU launch + GPU execution)
    for (int w = 0; w < 5; ++w) {
        enqueue_4();
        CK(cudaGraphLaunch(exec, st));
    }
    CK(cudaStreamSynchronize(st));

    constexpr int kIters = 25;
    std::vector<float> w_eager(kIters), w_graph(kIters);
    for (int i = 0; i < kIters; ++i) {
        flusher.flush(st); CK(cudaStreamSynchronize(st));
        auto t0 = std::chrono::steady_clock::now();
        enqueue_4();
        CK(cudaStreamSynchronize(st));
        auto t1 = std::chrono::steady_clock::now();
        w_eager[i] = std::chrono::duration<float, std::milli>(t1 - t0).count();

        flusher.flush(st); CK(cudaStreamSynchronize(st));
        auto t2 = std::chrono::steady_clock::now();
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        auto t3 = std::chrono::steady_clock::now();
        w_graph[i] = std::chrono::duration<float, std::milli>(t3 - t2).count();
    }
    const double us_e = median_ms(w_eager) * 1000.0;
    const double us_g = median_ms(w_graph) * 1000.0;
    std::printf("  [BENCH Wall Cold-L2] commit_spec_state_prefix (n=4,T=8): eager=%.1f us vs Graph=%.1f us (delta=%+.1f us)\n",
                us_e, us_g, us_g - us_e);

    CK(cudaGraphExecDestroy(exec));
    cudaFree(d_S); cudaFree(d_K); cudaFree(d_V); cudaFree(d_dec); cudaFree(d_beta);
    cudaFree(d_conv); cudaFree(d_cin); cudaFree(d_ple); cudaFree(d_plegvn); cudaFree(d_tap);
}

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Wave Y1c Verification Suite on GPU %d: %s (sm_%d%d, %d SMs)\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    L2Flusher flusher(128);

    test_gdn_ab_t1(st, flusher);
    test_hc_t1_pdl(st, flusher);
    test_short_prefill_gdn_v2(st, flusher);
    test_commit_prefix_graph(st, flusher);

    CK(cudaStreamDestroy(st));
    std::printf("\n=== Wave Y1c Summary: %s (%d failures) ===\n",
                (g_failures == 0) ? "ALL PASS" : "FAILED", g_failures);
    return (g_failures == 0) ? 0 : 1;
}
