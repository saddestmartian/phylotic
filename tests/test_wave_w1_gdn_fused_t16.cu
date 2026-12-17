// Wave W1 Verification Gate & Paired Cold-L2 Benchmark Suite
//   Target: `gdn_spec_ro_w1_8lane_kernel` (T=1..16 Spec-RO) + `gdn_step_t1_w1_ldg256_kernel` (T=1)
//           gated by `OPTC_GDN_SPEC_RO_W1` (default ON; =0 reverts to Wave U2 / T2 baseline).
//
// Build (sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --ptxas-options=-v ^
//     -Itools/optc-engine/include -Itools/optc-engine/kernels ^
//     tools/optc-engine/tests/test_wave_w1_gdn_fused_t16.cu -o test_wave_w1_gdn_fused_t16.exe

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
#include <random>
#include <vector>

#include "gdn_step_fused.cuh"
#include "ple_embed_conv.cuh"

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

__device__ __forceinline__ uint64_t w1_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void w1_init_f32_k(float* dst, size_t n, float lo, float hi, uint64_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t r = w1_sm64(seed + i);
        const float u = static_cast<float>(r & 0xFFFFFFu) * (1.0f / 16777216.0f);
        dst[i] = lo + (hi - lo) * u;
    }
}

__global__ void w1_init_bf16_k(__nv_bfloat16* dst, size_t n, float scale, uint64_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t r = w1_sm64(seed + i);
        const float u = (static_cast<float>(r & 0xFFFFu) * (2.0f / 65535.0f)) - 1.0f;
        dst[i] = __float2bfloat16_rn(u * scale);
    }
}

// 192 MiB L2 flusher (> 2x RTX 5090 96 MiB L2)
__global__ void w1_l2_flush_k(uint4* buf, size_t n_u4, uint32_t salt) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        buf[i] = make_uint4(static_cast<uint32_t>(i) ^ salt, salt, static_cast<uint32_t>(i >> 32), salt + 1u);
    }
}

struct Metric {
    double cos     = 1.0;
    double max_abs = 0.0;
    int    nan_inf = 0;
};

template <typename T> float elem_to_f32(T x);
template <> float elem_to_f32<float>(float x) { return x; }
template <> float elem_to_f32<__half>(__half x) { return __half2float(x); }
template <> float elem_to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename A, typename B>
Metric compare_vecs(const std::vector<A>& ref, const std::vector<B>& got) {
    Metric m{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float fx = elem_to_f32(ref[i]);
        const float fy = elem_to_f32(got[i]);
        if (!std::isfinite(fx) || !std::isfinite(fy)) { ++m.nan_inf; continue; }
        const double x = fx, y = fy;
        m.max_abs = std::max(m.max_abs, std::fabs(x - y));
        dot += x * y; na += x * x; nb += y * y;
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    m.cos = (den > 0.0) ? (dot / den) : ((na == 0.0 && nb == 0.0) ? 1.0 : 0.0);
    return m;
}

static void host_wht64_dual(std::vector<double>& y, size_t off) {
    for (int blk = 0; blk < 2; ++blk) {
        double* v = y.data() + off + blk * 64;
        for (int len = 1; len < 64; len <<= 1) {
            for (int i = 0; i < 64; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const double a = v[i + j], b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 64; ++i) v[i] *= 0.125;
    }
}

static size_t verify_graph_10x_det(
    std::function<void(cudaStream_t)> fn,
    const void* d_out, size_t out_bytes
) {
    cudaStream_t st; CK(cudaStreamCreate(&st));
    fn(st);
    CK(cudaStreamSynchronize(st));
    std::vector<uint8_t> eager(out_bytes);
    CK(cudaMemcpy(eager.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));

    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    fn(st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

    std::vector<uint8_t> ref(out_bytes), cur(out_bytes);
    size_t max_diff = 0;
    for (int rep = 0; rep < 10; ++rep) {
        CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(cur.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
        const std::vector<uint8_t>& cmp = (rep == 0) ? eager : ref;
        size_t diff_bits = 0;
        for (size_t i = 0; i < out_bytes; ++i) {
            uint8_t x = cur[i] ^ cmp[i];
            while (x) { diff_bits += (x & 1u); x >>= 1; }
        }
        max_diff = std::max(max_diff, diff_bits);
        if (rep == 0) ref = cur;
    }
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    CK(cudaStreamDestroy(st));
    return max_diff;
}

struct PairRes {
    double ctl_us  = 0.0;
    double cand_us = 0.0;
    double drift_pct = 0.0;
};

static double time_graph_ring_us(std::function<void(int, cudaStream_t)> fn_idx, int ring_len, int reps = 15, int warmup = 3) {
    cudaStream_t st; CK(cudaStreamCreate(&st));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int r = 0; r < ring_len; ++r) fn_idx(r, st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int w = 0; w < warmup; ++w) CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st));
    std::vector<double> samples;
    samples.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
        samples.push_back(static_cast<double>(ms) * 1000.0 / ring_len);
    }
    std::sort(samples.begin(), samples.end());
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
    CK(cudaStreamDestroy(st));
    return samples[samples.size() / 2];
}

// Paired CTL1 -> CAND -> CTL2 over a graph ring (per-layer us)
static PairRes measure_paired_ring(
    std::function<void(int, cudaStream_t)> fn_ctl,
    std::function<void(int, cudaStream_t)> fn_cand,
    int ring_len
) {
    const double c1   = time_graph_ring_us(fn_ctl,  ring_len);
    const double cand = time_graph_ring_us(fn_cand, ring_len);
    const double c2   = time_graph_ring_us(fn_ctl,  ring_len);
    const double ctl  = 0.5 * (c1 + c2);
    const double drift = std::fabs(c1 - c2) / std::max(ctl, 1e-9) * 100.0;
    return {ctl, cand, drift};
}

// Explicit 192 MiB L2-flush + 30-layer real S_state bank graph timing (total 30L us)
static double time_30l_flushed_us(
    std::function<void(int, cudaStream_t)> fn_layer,
    uint4* d_flush, size_t flush_u4, int reps = 15, int warmup = 3
) {
    cudaStream_t st; CK(cudaStreamCreate(&st));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < 30; ++l) fn_layer(l, st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    for (int w = 0; w < warmup; ++w) {
        w1_l2_flush_k<<<2048, 256, 0, st>>>(d_flush, flush_u4, static_cast<uint32_t>(w + 1));
        CK(cudaGraphLaunch(ge, st));
    }
    CK(cudaStreamSynchronize(st));

    std::vector<double> samples;
    samples.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        w1_l2_flush_k<<<2048, 256, 0, st>>>(d_flush, flush_u4, static_cast<uint32_t>(i + 100));
        CK(cudaEventRecord(e0, st));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }
    std::sort(samples.begin(), samples.end());
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
    CK(cudaStreamDestroy(st));
    return samples[samples.size() / 2];
}

static PairRes measure_paired_30l_flushed(
    std::function<void(int, cudaStream_t)> fn_ctl,
    std::function<void(int, cudaStream_t)> fn_cand,
    uint4* d_flush, size_t flush_u4
) {
    const double c1   = time_30l_flushed_us(fn_ctl,  d_flush, flush_u4);
    const double cand = time_30l_flushed_us(fn_cand, d_flush, flush_u4);
    const double c2   = time_30l_flushed_us(fn_ctl,  d_flush, flush_u4);
    const double ctl  = 0.5 * (c1 + c2);
    const double drift = std::fabs(c1 - c2) / std::max(ctl, 1e-9) * 100.0;
    return {ctl, cand, drift};
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave W1 GDN Verification & Paired Cold-L2 Suite on %s (SM %d.%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    constexpr int GD = 128, MAX_T = 16;

    // ========================================================================
    // 1) PARITY SUITE: Spec-RO (T=1,2,4,8,12,16) & Plain T=1 (WS=true/false)
    //    vs CPU FP64 Reference AND vs Wave U2 / T2 Baseline (OPTC_GDN_SPEC_RO_W1=0)
    // ========================================================================
    std::printf("\n====================================================================\n");
    std::printf("[1A] Spec-RO Parity vs CPU FP64 & U2 Baseline (cos >= 0.999999, FP32 max_abs < 1e-4)\n");
    std::printf("====================================================================\n");

    std::mt19937 rng(20261217);
    auto fill_norm = [&](std::vector<__nv_bfloat16>& v, int rows, float norm) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        v.resize(static_cast<size_t>(rows) * GD);
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0; std::vector<float> tmp(GD);
            for (int c = 0; c < GD; ++c) { tmp[c] = nd(rng); ss += double(tmp[c]) * tmp[c]; }
            const float inv = static_cast<float>(norm / std::sqrt(ss + 1e-12));
            for (int c = 0; c < GD; ++c) v[static_cast<size_t>(r) * GD + c] = __float2bfloat16(tmp[c] * inv);
        }
    };

    struct SpecCase { const char* name; int Hk; int Hv; int T; bool sig; bool wht; bool wout; bool rw; };
    SpecCase scases[] = {
        {"35B T=1  sig wht64",         16, 32,  1, true,  true,  false, false},
        {"35B T=2  sig wht64",         16, 32,  2, true,  true,  false, false},
        {"35B T=4  sig wht64",         16, 32,  4, true,  true,  false, false},
        {"35B T=8  sig wht64 wout",    16, 32,  8, true,  true,  true,  false},
        {"35B T=8  silu bf16 rw",      16, 32,  8, false, false, false, true},
        {"35B T=12 sig wht64",         16, 32, 12, true,  true,  false, false},
        {"35B T=16 sig wht64 wout rw", 16, 32, 16, true,  true,  true,  true},
        {"35B T=16 sig bf16  wout",    16, 32, 16, true,  false, true,  false},
        {"125B T=8  silu wht64",       24, 48,  8, false, true,  false, false},
        {"125B T=16 silu wht64 wout",  24, 48, 16, false, true,  true,  false},
    };

    for (const auto& gc : scases) {
        const size_t s_n = static_cast<size_t>(gc.Hv) * GD * GD;
        const size_t y_n = static_cast<size_t>(gc.T) * gc.Hv * GD;
        std::vector<float> hS(s_n), hDec(gc.T * gc.Hv), hBeta(gc.T * gc.Hv), hGamma(GD);
        std::uniform_real_distribution<float> uS(-0.05f, 0.05f), uD(-0.4f, -0.01f), uB(0.1f, 0.9f), uG(0.5f, 1.5f);
        for (auto& x : hS) x = uS(rng);
        for (auto& x : hDec) x = uD(rng);
        for (auto& x : hBeta) x = uB(rng);
        for (auto& x : hGamma) x = uG(rng);
        std::vector<__nv_bfloat16> hQ, hK, hV, hZ;
        fill_norm(hQ, gc.T * gc.Hk, 0.5f);
        fill_norm(hK, gc.T * gc.Hk, 0.5f);
        fill_norm(hV, gc.T * gc.Hv, 1.0f);
        fill_norm(hZ, gc.T * gc.Hv, 2.0f);

        // Exact CPU FP64 Reference (both Y_raw FP32 and Y_out)
        std::vector<double> ref_S(hS.begin(), hS.end());
        std::vector<double> ref_Yraw(y_n, 0.0);
        std::vector<double> ref_Y(y_n, 0.0);
        const int gqa = gc.Hv / gc.Hk;
        for (int hv = 0; hv < gc.Hv; ++hv) {
            const int hk = hv / gqa;
            double* S_h = ref_S.data() + static_cast<size_t>(hv) * GD * GD;
            for (int t = 0; t < gc.T; ++t) {
                const double alpha = std::exp(static_cast<double>(hDec[t * gc.Hv + hv]));
                const double bt    = static_cast<double>(hBeta[t * gc.Hv + hv]);
                const size_t y_off = (static_cast<size_t>(t) * gc.Hv + hv) * GD;
                double y_raw[GD];
                for (int r = 0; r < GD; ++r) {
                    double pred = 0.0;
                    for (int c = 0; c < GD; ++c) {
                        S_h[r * GD + c] *= alpha;
                        pred += S_h[r * GD + c] * static_cast<double>(__bfloat162float(hK[(t * gc.Hk + hk) * GD + c]));
                    }
                    const double vr = static_cast<double>(__bfloat162float(hV[y_off + r]));
                    const double delta = bt * (vr - pred);
                    double yr = 0.0;
                    for (int c = 0; c < GD; ++c) {
                        S_h[r * GD + c] += delta * static_cast<double>(__bfloat162float(hK[(t * gc.Hk + hk) * GD + c]));
                        yr += S_h[r * GD + c] * static_cast<double>(__bfloat162float(hQ[(t * gc.Hk + hk) * GD + c]));
                    }
                    y_raw[r] = yr;
                    ref_Yraw[y_off + r] = yr;
                }
                double ss = 0.0;
                for (int r = 0; r < GD; ++r) ss += y_raw[r] * y_raw[r];
                const double inv = 1.0 / std::sqrt(ss / 128.0 + 1e-6);
                for (int r = 0; r < GD; ++r) {
                    const double z = static_cast<double>(__bfloat162float(hZ[y_off + r]));
                    const double sig = 1.0 / (1.0 + std::exp(-z));
                    const double g = gc.sig ? sig : (z * sig);
                    ref_Y[y_off + r] = (y_raw[r] * inv * static_cast<double>(hGamma[r])) * g;
                }
                if (gc.wht) host_wht64_dual(ref_Y, y_off);
            }
        }
        std::vector<float> ref_Yf(y_n), ref_Yrawf(y_n), ref_Sf(s_n);
        for (size_t i = 0; i < y_n; ++i) { ref_Yf[i] = static_cast<float>(ref_Y[i]); ref_Yrawf[i] = static_cast<float>(ref_Yraw[i]); }
        for (size_t i = 0; i < s_n; ++i) ref_Sf[i] = static_cast<float>(ref_S[i]);

        float *dS, *dSout0, *dSout1, *dDec, *dBeta, *dGamma, *dYraw0, *dYraw1;
        __nv_bfloat16 *dQ, *dK, *dV, *dZ, *dY0, *dY1;
        CK(cudaMalloc(&dS,     s_n * sizeof(float)));
        CK(cudaMalloc(&dSout0, s_n * sizeof(float)));
        CK(cudaMalloc(&dSout1, s_n * sizeof(float)));
        CK(cudaMalloc(&dDec,   hDec.size() * sizeof(float)));
        CK(cudaMalloc(&dBeta,  hBeta.size() * sizeof(float)));
        CK(cudaMalloc(&dGamma, GD * sizeof(float)));
        CK(cudaMalloc(&dYraw0, y_n * sizeof(float)));
        CK(cudaMalloc(&dYraw1, y_n * sizeof(float)));
        CK(cudaMalloc(&dQ,     hQ.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dK,     hK.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dV,     hV.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dZ,     hZ.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY0,    y_n * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&dY1,    y_n * sizeof(__nv_bfloat16)));

        CK(cudaMemcpy(dS,     hS.data(),     s_n * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dDec,   hDec.data(),   hDec.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dBeta,  hBeta.data(),  hBeta.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dGamma, hGamma.data(), GD * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dQ,     hQ.data(),     hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dK,     hK.data(),     hK.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dV,     hV.data(),     hV.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dZ,     hZ.data(),     hZ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // U2 Baseline (W1=0)
        optc_set_gdn_spec_ro_w1(false);
        optc_set_gdn_spec_ro_u2(true);
        launch_gdn_wy_spec_ck16_ro_h64(dS, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw0, dY0,
                                       gc.T, gc.Hk, gc.Hv, nullptr, gc.sig, gc.wout ? dSout0 : nullptr, gc.rw, gc.wht);
        // W1 Candidate (W1=1)
        optc_set_gdn_spec_ro_w1(true);
        launch_gdn_wy_spec_ck16_ro_h64(dS, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw1, dY1,
                                       gc.T, gc.Hk, gc.Hv, nullptr, gc.sig, gc.wout ? dSout1 : nullptr, gc.rw, gc.wht);
        CK(cudaDeviceSynchronize());

        std::vector<float> yr0(y_n), yr1(y_n);
        CK(cudaMemcpy(yr0.data(), dYraw0, y_n * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yr1.data(), dYraw1, y_n * sizeof(float), cudaMemcpyDeviceToHost));
        Metric m_yr_ref  = compare_vecs(ref_Yrawf, yr1);
        Metric m_yr_base = compare_vecs(yr0, yr1);

        Metric m_ref{}, m_base{}, m_s{};
        if (gc.wht) {
            std::vector<__half> y0(y_n), y1(y_n);
            CK(cudaMemcpy(y0.data(), dY0, y_n * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y1.data(), dY1, y_n * 2, cudaMemcpyDeviceToHost));
            m_ref  = compare_vecs(ref_Yf, y1);
            m_base = compare_vecs(y0, y1);
        } else {
            std::vector<__nv_bfloat16> y0(y_n), y1(y_n);
            CK(cudaMemcpy(y0.data(), dY0, y_n * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y1.data(), dY1, y_n * 2, cudaMemcpyDeviceToHost));
            m_ref  = compare_vecs(ref_Yf, y1);
            m_base = compare_vecs(y0, y1);
        }
        if (gc.wout) {
            std::vector<float> s1(s_n);
            CK(cudaMemcpy(s1.data(), dSout1, s_n * sizeof(float), cudaMemcpyDeviceToHost));
            m_s = compare_vecs(ref_Sf, s1);
        }
        std::printf("  %-26s | Y_cos=%.9f | Yraw_abs=%.2e (vsU2=%.2e) | S_abs=%.2e | nan=%d\n",
                    gc.name, m_base.cos, m_yr_ref.max_abs, m_yr_base.max_abs, gc.wout ? m_s.max_abs : 0.0,
                    m_ref.nan_inf + m_yr_ref.nan_inf);
        const double min_ref = gc.wht ? 0.999999 : 0.99999;
        check_gate(m_ref.cos >= min_ref && m_base.cos >= 0.999999 &&
                   m_yr_ref.cos >= 0.9999999 && m_yr_ref.max_abs < 1e-4 &&
                   m_yr_base.max_abs < 1e-4 &&
                   (!gc.wout || (m_s.cos >= 0.9999999 && m_s.max_abs < 1e-4)) &&
                   (m_ref.nan_inf + m_yr_ref.nan_inf) == 0, gc.name);

        cudaFree(dS); cudaFree(dSout0); cudaFree(dSout1); cudaFree(dDec); cudaFree(dBeta); cudaFree(dGamma);
        cudaFree(dYraw0); cudaFree(dYraw1); cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dZ); cudaFree(dY0); cudaFree(dY1);
    }

    // ---- 1B: Plain T=1 Parity (WRITE_STATE=true & false, SIGMOID & SiLU, WHT64 & BF16) ----
    std::printf("\n[1B] T=1 Plain Decode Parity vs T2 Baseline (WRITE_STATE=true & false)\n");
    struct T1Case { const char* name; int Hk; int Hv; bool sig; bool ws; bool wht; };
    T1Case t1cases[] = {
        {"35B T=1 sig  WS=1 wht64", 16, 32, true,  true,  true},
        {"35B T=1 sig  WS=0 wht64", 16, 32, true,  false, true},
        {"35B T=1 silu WS=1 bf16",  16, 32, false, true,  false},
        {"125B T=1 silu WS=1 wht64",24, 48, false, true,  true},
        {"125B T=1 sig  WS=0 wht64",24, 48, true,  false, true},
    };
    for (const auto& tc : t1cases) {
        const size_t s_n = static_cast<size_t>(tc.Hv) * GD * GD;
        const size_t y_n = static_cast<size_t>(tc.Hv) * GD;
        std::vector<float> hS(s_n), hDec(tc.Hv), hBeta(tc.Hv), hGamma(GD);
        std::uniform_real_distribution<float> uS(-0.05f, 0.05f), uD(-0.4f, -0.01f), uB(0.1f, 0.9f), uG(0.5f, 1.5f);
        for (auto& x : hS) x = uS(rng);
        for (auto& x : hDec) x = uD(rng);
        for (auto& x : hBeta) x = uB(rng);
        for (auto& x : hGamma) x = uG(rng);
        std::vector<__nv_bfloat16> hQ, hK, hV, hZ;
        fill_norm(hQ, tc.Hk, 0.5f); fill_norm(hK, tc.Hk, 0.5f);
        fill_norm(hV, tc.Hv, 1.0f); fill_norm(hZ, tc.Hv, 2.0f);

        float *dS0, *dS1, *dDec, *dBeta, *dGamma, *dYraw0, *dYraw1;
        __nv_bfloat16 *dQ, *dK, *dV, *dZ, *dY0, *dY1;
        uint32_t* dDone;
        CK(cudaMalloc(&dS0,    s_n * sizeof(float)));
        CK(cudaMalloc(&dS1,    s_n * sizeof(float)));
        CK(cudaMalloc(&dDec,   tc.Hv * sizeof(float)));
        CK(cudaMalloc(&dBeta,  tc.Hv * sizeof(float)));
        CK(cudaMalloc(&dGamma, GD * sizeof(float)));
        CK(cudaMalloc(&dYraw0, y_n * sizeof(float)));
        CK(cudaMalloc(&dYraw1, y_n * sizeof(float)));
        CK(cudaMalloc(&dQ,     hQ.size() * 2));
        CK(cudaMalloc(&dK,     hK.size() * 2));
        CK(cudaMalloc(&dV,     hV.size() * 2));
        CK(cudaMalloc(&dZ,     hZ.size() * 2));
        CK(cudaMalloc(&dY0,    y_n * 2));
        CK(cudaMalloc(&dY1,    y_n * 2));
        CK(cudaMalloc(&dDone,  tc.Hv * sizeof(uint32_t)));
        CK(cudaMemset(dDone, 0, tc.Hv * sizeof(uint32_t)));
        CK(cudaMemcpy(dS0,    hS.data(),     s_n * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dS1,    hS.data(),     s_n * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dDec,   hDec.data(),   tc.Hv * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dBeta,  hBeta.data(),  tc.Hv * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dGamma, hGamma.data(), GD * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dQ,     hQ.data(),     hQ.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dK,     hK.data(),     hK.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dV,     hV.data(),     hV.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dZ,     hZ.data(),     hZ.size() * 2, cudaMemcpyHostToDevice));

        optc_set_gdn_spec_ro_w1(false);
        optc_set_gdn_t1_t2(true);
        launch_fused_gdn_step_norm_h64_128cta(dS0, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw0, dDone, dY0, 1, tc.Hk, tc.Hv, nullptr, tc.sig, tc.ws, tc.wht);
        optc_set_gdn_spec_ro_w1(true);
        launch_fused_gdn_step_norm_h64_128cta(dS1, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw1, dDone, dY1, 1, tc.Hk, tc.Hv, nullptr, tc.sig, tc.ws, tc.wht);
        CK(cudaDeviceSynchronize());

        std::vector<float> s0(s_n), s1(s_n), yr0(y_n), yr1(y_n);
        CK(cudaMemcpy(s0.data(), dS0, s_n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s1.data(), dS1, s_n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yr0.data(), dYraw0, y_n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yr1.data(), dYraw1, y_n * 4, cudaMemcpyDeviceToHost));
        Metric m_s  = compare_vecs(s0, s1);
        Metric m_yr = compare_vecs(yr0, yr1);
        Metric m_y{};
        if (tc.wht) {
            std::vector<__half> y0(y_n), y1(y_n);
            CK(cudaMemcpy(y0.data(), dY0, y_n * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y1.data(), dY1, y_n * 2, cudaMemcpyDeviceToHost));
            m_y = compare_vecs(y0, y1);
        } else {
            std::vector<__nv_bfloat16> y0(y_n), y1(y_n);
            CK(cudaMemcpy(y0.data(), dY0, y_n * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y1.data(), dY1, y_n * 2, cudaMemcpyDeviceToHost));
            m_y = compare_vecs(y0, y1);
        }
        std::printf("  %-26s | Y_cos=%.9f | Yraw_abs=%.2e | S_abs=%.2e | nan=%d\n",
                    tc.name, m_y.cos, m_yr.max_abs, m_s.max_abs, m_y.nan_inf + m_s.nan_inf);
        check_gate(m_y.cos >= 0.999999 && m_yr.max_abs < 1e-4 && m_s.max_abs < 1e-4 && (m_y.nan_inf + m_s.nan_inf) == 0, tc.name);

        cudaFree(dS0); cudaFree(dS1); cudaFree(dDec); cudaFree(dBeta); cudaFree(dGamma);
        cudaFree(dYraw0); cudaFree(dYraw1); cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dZ);
        cudaFree(dY0); cudaFree(dY1); cudaFree(dDone);
    }

    // ========================================================================
    // 2) 10x CUDA GRAPH CAPTURE & REPLAY DETERMINISM (diff_bits == 0)
    // ========================================================================
    constexpr int Hk = 16, Hv = 32, RING_COLD = 96, RING_30L = 30;
    const size_t s_floats = static_cast<size_t>(Hv) * GD * GD;
    const size_t flush_u4 = (192ULL * 1024 * 1024) / sizeof(uint4); // 192 MiB L2 flush

    float *dS, *dS_t1_bak, *dDec, *dBeta, *dGamma, *dYraw;
    __nv_bfloat16 *dQ, *dK, *dV, *dZ, *dY0, *dY1;
    uint32_t* dDone;
    uint4* dFlush;
    CK(cudaMalloc(&dS,        RING_COLD * s_floats * sizeof(float)));
    CK(cudaMalloc(&dS_t1_bak, s_floats * sizeof(float)));
    CK(cudaMalloc(&dDec,      MAX_T * Hv * sizeof(float)));
    CK(cudaMalloc(&dBeta,     MAX_T * Hv * sizeof(float)));
    CK(cudaMalloc(&dGamma,    GD * sizeof(float)));
    CK(cudaMalloc(&dYraw,     MAX_T * Hv * GD * sizeof(float)));
    CK(cudaMalloc(&dQ,        MAX_T * Hk * GD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dK,        MAX_T * Hk * GD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dV,        MAX_T * Hv * GD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dZ,        MAX_T * Hv * GD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY0,       MAX_T * Hv * GD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dY1,       MAX_T * Hv * GD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&dDone,     Hv * sizeof(uint32_t)));
    CK(cudaMalloc(&dFlush,    flush_u4 * sizeof(uint4)));
    CK(cudaMemset(dDone, 0,   Hv * sizeof(uint32_t)));

    w1_init_f32_k<<<2048, 256>>>(dS,    RING_COLD * s_floats, -0.05f, 0.05f, 9001ULL);
    w1_init_f32_k<<<64, 256>>>(dDec,    MAX_T * Hv, -0.4f, -0.01f, 9002ULL);
    w1_init_f32_k<<<64, 256>>>(dBeta,   MAX_T * Hv, 0.1f, 0.9f, 9003ULL);
    w1_init_f32_k<<<16, 256>>>(dGamma,  GD, 0.5f, 1.5f, 9004ULL);
    w1_init_bf16_k<<<64, 256>>>(dQ,     MAX_T * Hk * GD, 0.08f, 9005ULL);
    w1_init_bf16_k<<<64, 256>>>(dK,     MAX_T * Hk * GD, 0.08f, 9006ULL);
    w1_init_bf16_k<<<64, 256>>>(dV,     MAX_T * Hv * GD, 0.5f,  9007ULL);
    w1_init_bf16_k<<<64, 256>>>(dZ,     MAX_T * Hv * GD, 1.0f,  9008ULL);
    CK(cudaMemcpy(dS_t1_bak, dS, s_floats * sizeof(float), cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());

    std::printf("\n====================================================================\n");
    std::printf("[2] 10x CUDA Graph Capture & Replay Determinism (gate: diff_bits == 0)\n");
    std::printf("====================================================================\n");
    optc_set_gdn_spec_ro_w1(true);
    for (int T : {1, 2, 4, 8, 12, 16}) {
        const size_t bytes = static_cast<size_t>(T) * Hv * GD * 2;
        const size_t db = verify_graph_10x_det([&](cudaStream_t st) {
            launch_gdn_wy_spec_ck16_ro_h64(dS, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw, dY1, T, Hk, Hv, st, true, nullptr, false, true);
        }, dY1, bytes);
        std::printf("  GDN Spec-RO W1 T=%2d | 10x Graph diff_bits = %zu\n", T, db);
        check_gate(db == 0, "GDN Spec-RO W1 10x Graph determinism");
    }
    for (int ws : {0, 1}) {
        const size_t bytes = static_cast<size_t>(Hv) * GD * 2;
        const size_t db = verify_graph_10x_det([&](cudaStream_t st) {
            // Reset S inside graph before WRITE_STATE=1 so all 10 replays see identical initial state!
            if (ws) CK(cudaMemcpyAsync(dS, dS_t1_bak, s_floats * sizeof(float), cudaMemcpyDeviceToDevice, st));
            launch_fused_gdn_step_norm_h64_128cta(dS, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw, dDone, dY1, 1, Hk, Hv, st, true, ws != 0, true);
        }, dY1, bytes);
        std::printf("  GDN Plain T=1 WS=%d  | 10x Graph diff_bits = %zu\n", ws, db);
        check_gate(db == 0, "GDN Plain T=1 W1 10x Graph determinism");
    }

    // ========================================================================
    // 3) PAIRED COLD-L2 TIMING: CTL1 -> CAND -> CTL2 (30L Flushed + RING=96 + RING=30)
    // ========================================================================
    std::printf("\n====================================================================\n");
    std::printf("[3A] Paired 30-Layer Real S_state Banks + 192 MiB L2 Flush (CTL1->CAND->CTL2)\n");
    std::printf("     Shape: Hk=16, Hv=32, D=128 (30L x 2.097 MB = 62.9 MiB FP32 state)\n");
    std::printf("====================================================================\n");
    std::printf("  %-14s | %9s | %9s | %7s | %10s | %6s\n",
                "Mode / T", "U2/T2(us)", "W1(us)", "Delta%", "30L Save", "Drift%");
    for (int T : {1, 2, 4, 8, 12, 16}) {
        auto r = measure_paired_30l_flushed(
            [&](int l, cudaStream_t st) {
                optc_set_gdn_spec_ro_w1(false);
                optc_set_gdn_spec_ro_u2(true);
                launch_gdn_wy_spec_ck16_ro_h64(dS + l * s_floats, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw, dY0, T, Hk, Hv, st, true, nullptr, false, true);
            },
            [&](int l, cudaStream_t st) {
                optc_set_gdn_spec_ro_w1(true);
                launch_gdn_wy_spec_ck16_ro_h64(dS + l * s_floats, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw, dY1, T, Hk, Hv, st, true, nullptr, false, true);
            },
            dFlush, flush_u4);
        const double pct = (r.cand_us - r.ctl_us) / r.ctl_us * 100.0;
        std::printf("  Spec-RO T=%-2d   | %9.2f | %9.2f | %+6.1f%% | %+7.2f us | %5.2f%%\n",
                    T, r.ctl_us, r.cand_us, pct, r.cand_us - r.ctl_us, r.drift_pct);
        check_gate(r.cand_us < r.ctl_us, "Spec-RO W1 must beat U2 baseline on 30L Cold-L2");
    }
    for (int ws : {1, 0}) {
        auto r = measure_paired_30l_flushed(
            [&](int l, cudaStream_t st) {
                optc_set_gdn_spec_ro_w1(false);
                optc_set_gdn_t1_t2(true);
                launch_fused_gdn_step_norm_h64_128cta(dS + l * s_floats, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw, dDone, dY0, 1, Hk, Hv, st, true, ws != 0, true);
            },
            [&](int l, cudaStream_t st) {
                optc_set_gdn_spec_ro_w1(true);
                launch_fused_gdn_step_norm_h64_128cta(dS + l * s_floats, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw, dDone, dY1, 1, Hk, Hv, st, true, ws != 0, true);
            },
            dFlush, flush_u4);
        const double pct = (r.cand_us - r.ctl_us) / r.ctl_us * 100.0;
        std::printf("  Plain T=1 WS=%d | %9.2f | %9.2f | %+6.1f%% | %+7.2f us | %5.2f%%\n",
                    ws, r.ctl_us, r.cand_us, pct, r.cand_us - r.ctl_us, r.drift_pct);
    }

    for (int ring : {RING_COLD, RING_30L}) {
        std::printf("\n====================================================================\n");
        std::printf("[3B] Paired Ring Timing — RING=%d (%s)\n",
                    ring, ring == RING_COLD ? "Cold-L2 201 MiB" : "30L L2-Hot 62.9 MiB");
        std::printf("====================================================================\n");
        std::printf("  %-14s | %8s | %8s | %7s | %10s | %6s\n",
                    "Mode / T", "Base/L", "W1/L", "Delta%", "30L Save", "Drift%");
        for (int T : {1, 2, 4, 8, 12, 16}) {
            auto r = measure_paired_ring(
                [&](int b, cudaStream_t st) {
                    optc_set_gdn_spec_ro_w1(false);
                    optc_set_gdn_spec_ro_u2(true);
                    launch_gdn_wy_spec_ck16_ro_h64(dS + b * s_floats, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw, dY0, T, Hk, Hv, st, true, nullptr, false, true);
                },
                [&](int b, cudaStream_t st) {
                    optc_set_gdn_spec_ro_w1(true);
                    launch_gdn_wy_spec_ck16_ro_h64(dS + b * s_floats, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw, dY1, T, Hk, Hv, st, true, nullptr, false, true);
                },
                ring);
            const double pct = (r.cand_us - r.ctl_us) / r.ctl_us * 100.0;
            std::printf("  Spec-RO T=%-2d   | %8.2f | %8.2f | %+6.1f%% | %+7.2f us | %5.2f%%\n",
                        T, r.ctl_us, r.cand_us, pct, (r.cand_us - r.ctl_us) * 30.0, r.drift_pct);
            check_gate(r.cand_us < r.ctl_us, "Spec-RO W1 must beat U2 baseline on paired ring");
        }
        for (int ws : {1, 0}) {
            auto r = measure_paired_ring(
                [&](int b, cudaStream_t st) {
                    optc_set_gdn_spec_ro_w1(false);
                    optc_set_gdn_t1_t2(true);
                    launch_fused_gdn_step_norm_h64_128cta(dS + b * s_floats, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw, dDone, dY0, 1, Hk, Hv, st, true, ws != 0, true);
                },
                [&](int b, cudaStream_t st) {
                    optc_set_gdn_spec_ro_w1(true);
                    launch_fused_gdn_step_norm_h64_128cta(dS + b * s_floats, dQ, dK, dV, dZ, dDec, dBeta, dGamma, dYraw, dDone, dY1, 1, Hk, Hv, st, true, ws != 0, true);
                },
                ring);
            const double pct = (r.cand_us - r.ctl_us) / r.ctl_us * 100.0;
            std::printf("  Plain T=1 WS=%d | %8.2f | %8.2f | %+6.1f%% | %+7.2f us | %5.2f%%\n",
                        ws, r.ctl_us, r.cand_us, pct, (r.cand_us - r.ctl_us) * 30.0, r.drift_pct);
        }
    }

    // ========================================================================
    // 4) REFERENCE BASELINE MEASUREMENT OF GDN_conv_30L (read-only ple_embed_conv.cuh)
    // ========================================================================
    {
        std::printf("\n====================================================================\n");
        std::printf("[4] Reference Cold-L2 30L Measurement: GDN_conv_30L (ple_embed_conv.cuh, read-only)\n");
        std::printf("====================================================================\n");
        constexpr int C_k = Hk * GD, C_v = Hv * GD, C_qkv = 2 * C_k + C_v, tot = C_qkv + C_v;
        __nv_bfloat16 *dQkvz, *dConvSt, *dConvW, *dConvSave;
        CK(cudaMalloc(&dQkvz,     30ULL * MAX_T * tot * 2));
        CK(cudaMalloc(&dConvSt,   30ULL * C_qkv * 3 * 2));
        CK(cudaMalloc(&dConvW,    30ULL * C_qkv * 4 * 2));
        CK(cudaMalloc(&dConvSave, 30ULL * MAX_T * C_qkv * 2));
        w1_init_bf16_k<<<256, 256>>>(dQkvz,   30ULL * MAX_T * tot, 0.2f, 9101ULL);
        w1_init_bf16_k<<<256, 256>>>(dConvSt, 30ULL * C_qkv * 3,   0.2f, 9102ULL);
        w1_init_bf16_k<<<256, 256>>>(dConvW,  30ULL * C_qkv * 4,   0.2f, 9103ULL);
        CK(cudaDeviceSynchronize());

        for (int T : {1, 2, 4, 8, 12, 16}) {
            const double conv_us = time_30l_flushed_us([&](int l, cudaStream_t st) {
                gdn_split_conv1d_silu_l2norm_decode_kernel<false><<<2 * Hk + 2 * Hv, 128, 0, st>>>(
                    dQkvz + static_cast<size_t>(l) * MAX_T * tot,
                    dConvSt + static_cast<size_t>(l) * C_qkv * 3,
                    dConvW + static_cast<size_t>(l) * C_qkv * 4,
                    dQ, dK, dV, dZ, T, Hk, Hv,
                    dConvSave + static_cast<size_t>(l) * MAX_T * C_qkv);
            }, dFlush, flush_u4);
            std::printf("  GDN_conv_30L (Spec-RO) T=%2d | 30L Cold-L2 = %7.2f us (%.2f us/L)\n",
                        T, conv_us, conv_us / 30.0);
        }
        cudaFree(dQkvz); cudaFree(dConvSt); cudaFree(dConvW); cudaFree(dConvSave);
    }

    cudaFree(dS); cudaFree(dS_t1_bak); cudaFree(dDec); cudaFree(dBeta); cudaFree(dGamma); cudaFree(dYraw);
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dZ); cudaFree(dY0); cudaFree(dY1);
    cudaFree(dDone); cudaFree(dFlush);

    std::printf("\n====================================================================\n");
    if (g_failures == 0) {
        std::printf("WAVE W1 SUITE: ALL GATES PASSED (0 failures)\n");
        return 0;
    } else {
        std::printf("WAVE W1 SUITE: FAILED (%d failure(s))\n", g_failures);
        return 1;
    }
}
