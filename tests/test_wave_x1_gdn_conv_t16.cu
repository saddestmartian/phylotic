// Wave X1 Verification Gate & Paired Cold-L2 Benchmark Suite
//   Targets:
//     1) `launch_gdn_split_conv1d_silu_l2norm_decode` (Multi-CTA X1: `x1_t1` + `x1_4w128`)
//     2) `gdn_split_conv1d_silu_l2norm_decode_kernel` (Drop-in 96-CTA vectorized X1)
//     3) `launch_gdn_ab_gemv_gate_fused` (Turnstile-free Split-T=4 dispatch for T=2..12)
//   Toggle: `OPTC_GDN_CONV_X1` (default ON; =0 reverts to Wave Q2 baseline).
//
// Build (sm_120a, CUDA 13.2):
//   nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --ptxas-options=-v ^
//     -Xcompiler "/EHsc /utf-8" -Itools/optc-engine/include -Itools/optc-engine/kernels ^
//     tools/optc-engine/tests/test_wave_x1_gdn_conv_t16.cu -o test_wave_x1_gdn_conv_t16.exe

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

__device__ __forceinline__ uint64_t x1_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void x1_init_bf16_k(__nv_bfloat16* dst, size_t n, float scale, uint64_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t r = x1_sm64(seed + i);
        const float u = (static_cast<float>(r & 0xFFFFu) * (2.0f / 65535.0f)) - 1.0f;
        dst[i] = __float2bfloat16_rn(u * scale);
    }
}

__global__ void x1_init_f32_k(float* dst, size_t n, float lo, float hi, uint64_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint64_t r = x1_sm64(seed + i);
        const float u = static_cast<float>(r & 0xFFFFFFu) * (1.0f / 16777216.0f);
        dst[i] = lo + (hi - lo) * u;
    }
}

// 192 MiB L2 flusher (> 2x RTX 5090 96 MiB L2)
__global__ void x1_l2_flush_k(uint4* buf, size_t n_u4, uint32_t salt) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        buf[i] = make_uint4(static_cast<uint32_t>(i) ^ salt, salt, static_cast<uint32_t>(i >> 32), salt + 1u);
    }
}

struct Metric {
    double cos       = 1.0;
    double max_abs   = 0.0;
    size_t diff_bits = 0;
    int    max_ulp   = 0;
    int    nan_inf   = 0;
};

template <typename T> float elem_to_f32(T x);
template <> float elem_to_f32<float>(float x) { return x; }
template <> float elem_to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
size_t count_diff_bits(const std::vector<T>& a, const std::vector<T>& b) {
    size_t diff = 0;
    const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
    const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
    const size_t nbytes = a.size() * sizeof(T);
    for (size_t i = 0; i < nbytes; ++i) {
        uint8_t x = pa[i] ^ pb[i];
        while (x) { diff += (x & 1u); x >>= 1; }
    }
    return diff;
}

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
    if constexpr (std::is_same_v<A, B>) {
        m.diff_bits = count_diff_bits(ref, got);
    }
    if constexpr (std::is_same_v<A, __nv_bfloat16> && std::is_same_v<B, __nv_bfloat16>) {
        for (size_t i = 0; i < ref.size(); ++i) {
            uint16_t a, b;
            std::memcpy(&a, &ref[i], 2);
            std::memcpy(&b, &got[i], 2);
            auto to_ord = [](uint16_t u) -> int32_t {
                return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
            };
            const int ulp = std::abs(to_ord(a) - to_ord(b));
            if (ulp > m.max_ulp) m.max_ulp = ulp;
        }
    }
    return m;
}

void fill_rand_bf16(std::vector<__nv_bfloat16>& v, std::mt19937& rng, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    for (auto& x : v) x = __float2bfloat16_rn(nd(rng));
}

void fill_rand_f32(std::vector<float>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> ud(lo, hi);
    for (auto& x : v) x = ud(rng);
}

struct PairRes {
    double ctl_us    = 0.0;
    double cand_us   = 0.0;
    double drift_pct = 0.0;
};

static double time_30l_flushed_us(
    std::function<void(int, cudaStream_t)> fn_layer,
    uint4* d_flush, size_t flush_u4, int reps = 15, int warmup = 4
) {
    cudaStream_t st; CK(cudaStreamCreate(&st));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < 30; ++l) fn_layer(l, st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    for (int w = 0; w < warmup; ++w) {
        x1_l2_flush_k<<<2048, 256, 0, st>>>(d_flush, flush_u4, static_cast<uint32_t>(w + 1));
        CK(cudaGraphLaunch(ge, st));
    }
    CK(cudaStreamSynchronize(st));

    std::vector<double> samples;
    samples.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        x1_l2_flush_k<<<2048, 256, 0, st>>>(d_flush, flush_u4, static_cast<uint32_t>(i + 100));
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

static PairRes measure_paired_30l(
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

// ============================================================================
// Suite 1A: GDN Conv1D+SiLU+L2Norm Parity vs Wave Q2 Baseline & CPU FP64 Ref
//           Tests BOTH Multi-CTA (`launch_gdn_split_conv1d_silu_l2norm_decode`)
//           AND Drop-In 96-CTA (`gdn_split_conv1d_silu_l2norm_decode_kernel`)
//           across T={1,2,3,4,6,8,12,16,20} for BOTH spec_read_only=true & false, 35B & 125B!
// ============================================================================
void run_suite_1a_conv_parity(cudaStream_t st) {
    std::printf("\n====================================================================\n");
    std::printf("[1A] GDN Conv1D+SiLU+L2Norm Parity (Multi-CTA X1 + Drop-In 96c vs Q2 Baseline & CPU FP64)\n");
    std::printf("====================================================================\n");
    std::mt19937 rng(20261217);
    const std::pair<int, int> shapes[] = {{16, 32}, {24, 48}};
    const int Ts[] = {1, 2, 3, 4, 6, 8, 12, 16, 20};
    constexpr int MAX_T = 20;

    for (auto [Hk, Hv] : shapes) {
        const int C_k = Hk * 128, C_v = Hv * 128, C_qkv = 2 * C_k + C_v, tot = C_qkv + C_v;
        std::vector<__nv_bfloat16> hIn(MAX_T * tot), hCsInit(C_qkv * 3), hCw(C_qkv * 4);
        fill_rand_bf16(hIn, rng, 0.5f);
        fill_rand_bf16(hCsInit, rng, 0.4f);
        fill_rand_bf16(hCw, rng, 0.25f);

        __nv_bfloat16 *dIn, *dCw, *dCs0, *dCs1, *dCs2;
        __nv_bfloat16 *dQ0, *dK0, *dV0, *dZ0, *dSv0;
        __nv_bfloat16 *dQ1, *dK1, *dV1, *dZ1, *dSv1;
        __nv_bfloat16 *dQ2, *dK2, *dV2, *dZ2, *dSv2;
        CK(cudaMalloc(&dIn,  hIn.size() * 2));
        CK(cudaMalloc(&dCw,  hCw.size() * 2));
        CK(cudaMalloc(&dCs0, hCsInit.size() * 2));
        CK(cudaMalloc(&dCs1, hCsInit.size() * 2));
        CK(cudaMalloc(&dCs2, hCsInit.size() * 2));
        CK(cudaMalloc(&dQ0,  MAX_T * C_k * 2)); CK(cudaMalloc(&dK0,  MAX_T * C_k * 2));
        CK(cudaMalloc(&dV0,  MAX_T * C_v * 2)); CK(cudaMalloc(&dZ0,  MAX_T * C_v * 2));
        CK(cudaMalloc(&dSv0, MAX_T * C_qkv * 2));
        CK(cudaMalloc(&dQ1,  MAX_T * C_k * 2)); CK(cudaMalloc(&dK1,  MAX_T * C_k * 2));
        CK(cudaMalloc(&dV1,  MAX_T * C_v * 2)); CK(cudaMalloc(&dZ1,  MAX_T * C_v * 2));
        CK(cudaMalloc(&dSv1, MAX_T * C_qkv * 2));
        CK(cudaMalloc(&dQ2,  MAX_T * C_k * 2)); CK(cudaMalloc(&dK2,  MAX_T * C_k * 2));
        CK(cudaMalloc(&dV2,  MAX_T * C_v * 2)); CK(cudaMalloc(&dZ2,  MAX_T * C_v * 2));
        CK(cudaMalloc(&dSv2, MAX_T * C_qkv * 2));

        CK(cudaMemcpy(dIn, hIn.data(), hIn.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dCw, hCw.data(), hCw.size() * 2, cudaMemcpyHostToDevice));

        for (int T : Ts) {
            // Exact CPU FP64 Reference
            std::vector<float> ref_Q(T * C_k), ref_K(T * C_k), ref_V(T * C_v);
            std::vector<__nv_bfloat16> ref_Z(T * C_v), ref_Sv(T * C_qkv), ref_Cs(hCsInit);
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < C_v; ++c) ref_Z[t * C_v + c] = hIn[t * tot + C_qkv + c];
                for (int c = 0; c < C_qkv; ++c) ref_Sv[t * C_qkv + c] = hIn[t * tot + c];
            }
            for (int h = 0; h < 2 * Hk + Hv; ++h) {
                for (int t = 0; t < T; ++t) {
                    double v_head[128];
                    double ss = 0.0;
                    for (int d = 0; d < 128; ++d) {
                        const int c = h * 128 + d;
                        auto tap = [&](int idx) -> double {
                            if (idx < 0) return __bfloat162float(hCsInit[c * 3 + (3 + idx)]);
                            return __bfloat162float(hIn[idx * tot + c]);
                        };
                        const double y = __bfloat162float(hCw[c * 4 + 0]) * tap(t - 3)
                                       + __bfloat162float(hCw[c * 4 + 1]) * tap(t - 2)
                                       + __bfloat162float(hCw[c * 4 + 2]) * tap(t - 1)
                                       + __bfloat162float(hCw[c * 4 + 3]) * tap(t);
                        const double sy = y / (1.0 + std::exp(-y));
                        const double vb = __bfloat162float(__float2bfloat16_rn(static_cast<float>(sy)));
                        v_head[d] = vb;
                        ss += vb * vb;
                    }
                    if (h >= 2 * Hk) {
                        const int hv = h - 2 * Hk;
                        for (int d = 0; d < 128; ++d) ref_V[(t * Hv + hv) * 128 + d] = static_cast<float>(v_head[d]);
                    } else {
                        const bool is_q = (h < Hk);
                        const int hk = is_q ? h : (h - Hk);
                        const double qm = is_q ? 0.08838834764831845 : 1.0;
                        const double inv = (1.0 / std::sqrt(ss + 1e-6)) * qm;
                        auto& dst = is_q ? ref_Q : ref_K;
                        for (int d = 0; d < 128; ++d) dst[(t * Hk + hk) * 128 + d] = static_cast<float>(v_head[d] * inv);
                    }
                }
                for (int d = 0; d < 128; ++d) {
                    const int c = h * 128 + d;
                    auto tap = [&](int idx) -> __nv_bfloat16 {
                        if (idx < 0) return hCsInit[c * 3 + (3 + idx)];
                        return hIn[idx * tot + c];
                    };
                    ref_Cs[c * 3 + 0] = tap(T - 3);
                    ref_Cs[c * 3 + 1] = tap(T - 2);
                    ref_Cs[c * 3 + 2] = tap(T - 1);
                }
            }

            for (int spec_ro : {1, 0}) {
                CK(cudaMemcpy(dCs0, hCsInit.data(), hCsInit.size() * 2, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dCs1, hCsInit.data(), hCsInit.size() * 2, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dCs2, hCsInit.data(), hCsInit.size() * 2, cudaMemcpyHostToDevice));
                CK(cudaMemset(dSv0, 0, MAX_T * C_qkv * 2));
                CK(cudaMemset(dSv1, 0, MAX_T * C_qkv * 2));
                CK(cudaMemset(dSv2, 0, MAX_T * C_qkv * 2));

                if (spec_ro) {
                    optc_set_gdn_conv_x1(false);
                    optc_set_gdn_qsa_dec_q2(true);
                    launch_gdn_split_conv1d_silu_l2norm_decode<false>(dIn, dCs0, dCw, dQ0, dK0, dV0, dZ0, T, Hk, Hv, dSv0, st);
                    optc_set_gdn_conv_x1(true);
                    launch_gdn_split_conv1d_silu_l2norm_decode<false>(dIn, dCs1, dCw, dQ1, dK1, dV1, dZ1, T, Hk, Hv, dSv1, st);
                    gdn_split_conv1d_silu_l2norm_decode_kernel<false><<<2 * Hk + 2 * Hv, 128, 0, st>>>(
                        dIn, dCs2, dCw, dQ2, dK2, dV2, dZ2, T, Hk, Hv, dSv2);
                } else {
                    optc_set_gdn_conv_x1(false);
                    optc_set_gdn_qsa_dec_q2(true);
                    launch_gdn_split_conv1d_silu_l2norm_decode<true>(dIn, dCs0, dCw, dQ0, dK0, dV0, dZ0, T, Hk, Hv, nullptr, st);
                    optc_set_gdn_conv_x1(true);
                    launch_gdn_split_conv1d_silu_l2norm_decode<true>(dIn, dCs1, dCw, dQ1, dK1, dV1, dZ1, T, Hk, Hv, nullptr, st);
                    gdn_split_conv1d_silu_l2norm_decode_kernel<true><<<2 * Hk + 2 * Hv, 128, 0, st>>>(
                        dIn, dCs2, dCw, dQ2, dK2, dV2, dZ2, T, Hk, Hv, nullptr);
                }
                CK(cudaStreamSynchronize(st));

                std::vector<__nv_bfloat16> q0(T * C_k), k0(T * C_k), v0(T * C_v), z0(T * C_v), sv0(T * C_qkv), cs0(C_qkv * 3);
                std::vector<__nv_bfloat16> q1(T * C_k), k1(T * C_k), v1(T * C_v), z1(T * C_v), sv1(T * C_qkv), cs1(C_qkv * 3);
                std::vector<__nv_bfloat16> q2(T * C_k), k2(T * C_k), v2(T * C_v), z2(T * C_v), sv2(T * C_qkv), cs2(C_qkv * 3);
                CK(cudaMemcpy(q0.data(), dQ0, q0.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(k0.data(), dK0, k0.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(v0.data(), dV0, v0.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(z0.data(), dZ0, z0.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(sv0.data(), dSv0, sv0.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(cs0.data(), dCs0, cs0.size() * 2, cudaMemcpyDeviceToHost));

                CK(cudaMemcpy(q1.data(), dQ1, q1.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(k1.data(), dK1, k1.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(v1.data(), dV1, v1.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(z1.data(), dZ1, z1.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(sv1.data(), dSv1, sv1.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(cs1.data(), dCs1, cs1.size() * 2, cudaMemcpyDeviceToHost));

                CK(cudaMemcpy(q2.data(), dQ2, q2.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(k2.data(), dK2, k2.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(v2.data(), dV2, v2.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(z2.data(), dZ2, z2.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(sv2.data(), dSv2, sv2.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(cs2.data(), dCs2, cs2.size() * 2, cudaMemcpyDeviceToHost));

                auto mq1 = compare_vecs(q0, q1), mk1 = compare_vecs(k0, k1), mv1 = compare_vecs(v0, v1), mz1 = compare_vecs(z0, z1);
                auto mq2 = compare_vecs(q0, q2), mk2 = compare_vecs(k0, k2), mv2 = compare_vecs(v0, v2), mz2 = compare_vecs(z0, z2);
                auto mq_fp64 = compare_vecs(ref_Q, q1), mk_fp64 = compare_vecs(ref_K, k1), mv_fp64 = compare_vecs(ref_V, v1);

                const auto& cs_exp = spec_ro ? hCsInit : ref_Cs;
                const size_t cs_db1 = count_diff_bits(cs_exp, cs1);
                const size_t cs_db2 = count_diff_bits(cs_exp, cs2);
                const size_t sv_db1 = spec_ro ? count_diff_bits(ref_Sv, sv1) : 0;
                const size_t sv_db2 = spec_ro ? count_diff_bits(ref_Sv, sv2) : 0;
                const size_t z_db1  = count_diff_bits(ref_Z, z1);
                const size_t z_db2  = count_diff_bits(ref_Z, z2);

                const double min_cos_mc = std::min({mq1.cos, mk1.cos, mv1.cos, mz1.cos});
                const double max_abs_mc = std::max({mq1.max_abs, mk1.max_abs, mv1.max_abs, mz1.max_abs});
                const int    max_ulp_mc = std::max({mq1.max_ulp, mk1.max_ulp, mv1.max_ulp, mz1.max_ulp});
                const double min_cos_di = std::min({mq2.cos, mk2.cos, mv2.cos, mz2.cos});
                const int    max_ulp_di = std::max({mq2.max_ulp, mk2.max_ulp, mv2.max_ulp, mz2.max_ulp});
                const double min_cos_64 = std::min({mq_fp64.cos, mk_fp64.cos, mv_fp64.cos});

                const bool ok_mc = (mq1.nan_inf == 0 && mk1.nan_inf == 0 && mv1.nan_inf == 0 &&
                                    min_cos_mc >= 0.9999999 && max_ulp_mc <= 1 &&
                                    mv1.diff_bits == 0 && cs_db1 == 0 && sv_db1 == 0 && z_db1 == 0);
                const bool ok_di = (mq2.nan_inf == 0 && mk2.nan_inf == 0 && mv2.nan_inf == 0 &&
                                    min_cos_di >= 0.9999999 && max_ulp_di <= 1 &&
                                    mv2.diff_bits == 0 && cs_db2 == 0 && sv_db2 == 0 && z_db2 == 0);
                const bool ok_64 = (min_cos_64 >= 0.99999);

                std::printf("  [%2d/%2d T=%2d RO=%d] MC: cos=%.9f max=%.2e ulp=%d db(Q,K,V,Z,CS,SV)=%zu,%zu,%zu,%zu,%zu,%zu | DI96: cos=%.9f ulp=%d | FP64=%.7f -> %s\n",
                            Hk, Hv, T, spec_ro,
                            min_cos_mc, max_abs_mc, max_ulp_mc, mq1.diff_bits, mk1.diff_bits, mv1.diff_bits, z_db1, cs_db1, sv_db1,
                            min_cos_di, max_ulp_di, min_cos_64,
                            (ok_mc && ok_di && ok_64) ? "PASS" : "FAIL");
                check_gate(ok_mc && ok_di && ok_64, "GDN Conv1D+SiLU+L2Norm parity gate");
            }
        }

        CK(cudaFree(dIn)); CK(cudaFree(dCw)); CK(cudaFree(dCs0)); CK(cudaFree(dCs1)); CK(cudaFree(dCs2));
        CK(cudaFree(dQ0)); CK(cudaFree(dK0)); CK(cudaFree(dV0)); CK(cudaFree(dZ0)); CK(cudaFree(dSv0));
        CK(cudaFree(dQ1)); CK(cudaFree(dK1)); CK(cudaFree(dV1)); CK(cudaFree(dZ1)); CK(cudaFree(dSv1));
        CK(cudaFree(dQ2)); CK(cudaFree(dK2)); CK(cudaFree(dV2)); CK(cudaFree(dZ2)); CK(cudaFree(dSv2));
    }
}

// ============================================================================
// Suite 1B: GDN a/b Parity (`OPTC_GDN_CONV_X1=1` vs `=0` & CPU FP64)
// ============================================================================
void run_suite_1b_ab_parity(cudaStream_t st) {
    std::printf("\n====================================================================\n");
    std::printf("[1B] GDN a/b Gate Parity (X1 Split-T=4 vs Q2 Baseline & CPU FP64)\n");
    std::printf("====================================================================\n");
    std::mt19937 rng(20261218);
    constexpr int H = 2048, Hv = 32, MAX_T = 16;
    std::vector<__nv_bfloat16> hX(MAX_T * H), hWa(Hv * H), hWb(Hv * H);
    std::vector<float> hAlog(Hv), hDt(Hv);
    fill_rand_bf16(hX, rng, 0.5f);
    fill_rand_bf16(hWa, rng, 0.04f);
    fill_rand_bf16(hWb, rng, 0.04f);
    fill_rand_f32(hAlog, rng, -2.0f, 1.0f);
    fill_rand_f32(hDt, rng, -1.0f, 1.0f);

    __nv_bfloat16 *dX, *dWa, *dWb;
    float *dAlog, *dDt, *dDec0, *dBeta0, *dDec1, *dBeta1;
    CK(cudaMalloc(&dX,     hX.size() * 2));
    CK(cudaMalloc(&dWa,    hWa.size() * 2));
    CK(cudaMalloc(&dWb,    hWb.size() * 2));
    CK(cudaMalloc(&dAlog,  hAlog.size() * 4));
    CK(cudaMalloc(&dDt,    hDt.size() * 4));
    CK(cudaMalloc(&dDec0,  MAX_T * Hv * 4)); CK(cudaMalloc(&dBeta0, MAX_T * Hv * 4));
    CK(cudaMalloc(&dDec1,  MAX_T * Hv * 4)); CK(cudaMalloc(&dBeta1, MAX_T * Hv * 4));
    CK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWa, hWa.data(), hWa.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWb, hWb.data(), hWb.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dAlog, hAlog.data(), hAlog.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dDt, hDt.data(), hDt.size() * 4, cudaMemcpyHostToDevice));

    for (int T : {1, 2, 4, 8, 12, 16}) {
        optc_set_gdn_qsa_dec_q2(true);
        optc_set_gdn_conv_x1(false);
        launch_gdn_ab_gemv_gate_fused(dX, dWa, dWb, dAlog, dDt, dDec0, dBeta0, T, Hv, H, st);
        optc_set_gdn_conv_x1(true);
        launch_gdn_ab_gemv_gate_fused(dX, dWa, dWb, dAlog, dDt, dDec1, dBeta1, T, Hv, H, st);
        CK(cudaStreamSynchronize(st));

        std::vector<float> dec0(T * Hv), beta0(T * Hv), dec1(T * Hv), beta1(T * Hv);
        CK(cudaMemcpy(dec0.data(), dDec0, dec0.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(beta0.data(), dBeta0, beta0.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(dec1.data(), dDec1, dec1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(beta1.data(), dBeta1, beta1.size() * 4, cudaMemcpyDeviceToHost));

        auto md = compare_vecs(dec0, dec1), mb = compare_vecs(beta0, beta1);
        const bool ok = (md.nan_inf == 0 && mb.nan_inf == 0 &&
                         md.cos >= 0.9999999 && mb.cos >= 0.9999999 &&
                         md.max_abs <= 1e-5 && mb.max_abs <= 1e-5);
        std::printf("  [GDN a/b H=%d Hv=%d T=%2d] dec_cos=%.9f max=%.2e | beta_cos=%.9f max=%.2e -> %s\n",
                    H, Hv, T, md.cos, md.max_abs, mb.cos, mb.max_abs, ok ? "PASS" : "FAIL");
        check_gate(ok, "GDN a/b X1 parity gate");
    }

    CK(cudaFree(dX)); CK(cudaFree(dWa)); CK(cudaFree(dWb));
    CK(cudaFree(dAlog)); CK(cudaFree(dDt));
    CK(cudaFree(dDec0)); CK(cudaFree(dBeta0)); CK(cudaFree(dDec1)); CK(cudaFree(dBeta1));
}

// ============================================================================
// Suite 2: 10x CUDA Graph Capture & Replay Determinism (`diff_bits == 0`)
// ============================================================================
void run_suite_2_graph_10x() {
    std::printf("\n====================================================================\n");
    std::printf("[2] 10x CUDA Graph Capture & Replay Determinism (gate: diff_bits == 0)\n");
    std::printf("====================================================================\n");
    constexpr int Hk = 16, Hv = 32, C_k = Hk * 128, C_v = Hv * 128, C_qkv = 2 * C_k + C_v, tot = C_qkv + C_v, MAX_T = 16;

    __nv_bfloat16 *dIn, *dCs, *dCsBak, *dCw, *dQ, *dK, *dV, *dZ, *dSv;
    CK(cudaMalloc(&dIn,    MAX_T * tot * 2));
    CK(cudaMalloc(&dCs,    C_qkv * 3 * 2));
    CK(cudaMalloc(&dCsBak, C_qkv * 3 * 2));
    CK(cudaMalloc(&dCw,    C_qkv * 4 * 2));
    CK(cudaMalloc(&dQ,     MAX_T * C_k * 2));
    CK(cudaMalloc(&dK,     MAX_T * C_k * 2));
    CK(cudaMalloc(&dV,     MAX_T * C_v * 2));
    CK(cudaMalloc(&dZ,     MAX_T * C_v * 2));
    CK(cudaMalloc(&dSv,    MAX_T * C_qkv * 2));
    x1_init_bf16_k<<<256, 256>>>(dIn,    MAX_T * tot, 0.4f, 7001ULL);
    x1_init_bf16_k<<<256, 256>>>(dCsBak, C_qkv * 3,   0.4f, 7002ULL);
    x1_init_bf16_k<<<256, 256>>>(dCw,    C_qkv * 4,   0.25f, 7003ULL);
    CK(cudaDeviceSynchronize());

    optc_set_gdn_conv_x1(true);
    cudaStream_t st; CK(cudaStreamCreate(&st));

    for (int T : {1, 2, 4, 8, 12, 16}) {
        for (int spec_ro : {1, 0}) {
            auto run_one = [&](cudaStream_t s) {
                CK(cudaMemcpyAsync(dCs, dCsBak, C_qkv * 3 * 2, cudaMemcpyDeviceToDevice, s));
                if (spec_ro) {
                    launch_gdn_split_conv1d_silu_l2norm_decode<false>(dIn, dCs, dCw, dQ, dK, dV, dZ, T, Hk, Hv, dSv, s);
                } else {
                    launch_gdn_split_conv1d_silu_l2norm_decode<true>(dIn, dCs, dCw, dQ, dK, dV, dZ, T, Hk, Hv, nullptr, s);
                }
            };

            run_one(st);
            CK(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> eQ(T * C_k), eK(T * C_k), eV(T * C_v), eZ(T * C_v), eCs(C_qkv * 3), eSv(T * C_qkv);
            CK(cudaMemcpy(eQ.data(), dQ, eQ.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(eK.data(), dK, eK.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(eV.data(), dV, eV.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(eZ.data(), dZ, eZ.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(eCs.data(), dCs, eCs.size() * 2, cudaMemcpyDeviceToHost));
            if (spec_ro) CK(cudaMemcpy(eSv.data(), dSv, eSv.size() * 2, cudaMemcpyDeviceToHost));

            cudaGraph_t g; cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            run_one(st);
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

            size_t total_diff = 0;
            std::vector<__nv_bfloat16> gQ(T * C_k), gK(T * C_k), gV(T * C_v), gZ(T * C_v), gCs(C_qkv * 3), gSv(T * C_qkv);
            for (int rep = 0; rep < 10; ++rep) {
                CK(cudaGraphLaunch(ge, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(gQ.data(), dQ, gQ.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(gK.data(), dK, gK.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(gV.data(), dV, gV.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(gZ.data(), dZ, gZ.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(gCs.data(), dCs, gCs.size() * 2, cudaMemcpyDeviceToHost));
                total_diff += count_diff_bits(eQ, gQ) + count_diff_bits(eK, gK)
                            + count_diff_bits(eV, gV) + count_diff_bits(eZ, gZ)
                            + count_diff_bits(eCs, gCs);
                if (spec_ro) {
                    CK(cudaMemcpy(gSv.data(), dSv, gSv.size() * 2, cudaMemcpyDeviceToHost));
                    total_diff += count_diff_bits(eSv, gSv);
                }
            }
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
            std::printf("  GDN Conv X1 T=%2d RO=%d | 10x Graph diff_bits = %zu -> %s\n",
                        T, spec_ro, total_diff, total_diff == 0 ? "PASS" : "FAIL");
            check_gate(total_diff == 0, "GDN Conv X1 10x Graph determinism");
        }
    }

    CK(cudaStreamDestroy(st));
    CK(cudaFree(dIn)); CK(cudaFree(dCs)); CK(cudaFree(dCsBak)); CK(cudaFree(dCw));
    CK(cudaFree(dQ)); CK(cudaFree(dK)); CK(cudaFree(dV)); CK(cudaFree(dZ)); CK(cudaFree(dSv));
}

// ============================================================================
// Suite 3: Paired Cold-L2 30-Layer Banks + 192 MiB L2 Flush (CTL1 -> CAND -> CTL2)
// ============================================================================
void run_suite_3_paired_cold_l2() {
    constexpr int Hk = 16, Hv = 32, GD = 128, MAX_T = 16, H = 2048;
    constexpr int C_k = Hk * GD, C_v = Hv * GD, C_qkv = 2 * C_k + C_v, tot = C_qkv + C_v;
    constexpr size_t flush_u4 = (192ULL * 1024 * 1024) / sizeof(uint4);

    uint4* dFlush;
    __nv_bfloat16 *dQkvz, *dConvSt, *dConvW, *dConvSave, *dQ, *dK, *dV, *dZ;
    CK(cudaMalloc(&dFlush,    flush_u4 * sizeof(uint4)));
    CK(cudaMalloc(&dQkvz,     30ULL * MAX_T * tot * 2));
    CK(cudaMalloc(&dConvSt,   30ULL * C_qkv * 3 * 2));
    CK(cudaMalloc(&dConvW,    30ULL * C_qkv * 4 * 2));
    CK(cudaMalloc(&dConvSave, 30ULL * MAX_T * C_qkv * 2));
    CK(cudaMalloc(&dQ,        30ULL * MAX_T * C_k * 2));
    CK(cudaMalloc(&dK,        30ULL * MAX_T * C_k * 2));
    CK(cudaMalloc(&dV,        30ULL * MAX_T * C_v * 2));
    CK(cudaMalloc(&dZ,        30ULL * MAX_T * C_v * 2));
    x1_init_bf16_k<<<256, 256>>>(dQkvz,   30ULL * MAX_T * tot, 0.2f, 9101ULL);
    x1_init_bf16_k<<<256, 256>>>(dConvSt, 30ULL * C_qkv * 3,   0.2f, 9102ULL);
    x1_init_bf16_k<<<256, 256>>>(dConvW,  30ULL * C_qkv * 4,   0.2f, 9103ULL);

    __nv_bfloat16 *dX, *dWa, *dWb;
    float *dAlog, *dDt, *dDec, *dBeta;
    CK(cudaMalloc(&dX,    30ULL * MAX_T * H * 2));
    CK(cudaMalloc(&dWa,   30ULL * Hv * H * 2));
    CK(cudaMalloc(&dWb,   30ULL * Hv * H * 2));
    CK(cudaMalloc(&dAlog, 30ULL * Hv * 4));
    CK(cudaMalloc(&dDt,   30ULL * Hv * 4));
    CK(cudaMalloc(&dDec,  30ULL * MAX_T * Hv * 4));
    CK(cudaMalloc(&dBeta, 30ULL * MAX_T * Hv * 4));
    x1_init_bf16_k<<<256, 256>>>(dX,    30ULL * MAX_T * H, 0.2f, 9201ULL);
    x1_init_bf16_k<<<256, 256>>>(dWa,   30ULL * Hv * H,    0.05f, 9202ULL);
    x1_init_bf16_k<<<256, 256>>>(dWb,   30ULL * Hv * H,    0.05f, 9203ULL);
    x1_init_f32_k<<<64, 256>>>(dAlog,   30ULL * Hv, -2.0f, 1.0f, 9204ULL);
    x1_init_f32_k<<<64, 256>>>(dDt,     30ULL * Hv, -1.0f, 1.0f, 9205ULL);

    // GPU boost clock warmup (~100 ms)
    for (int i = 0; i < 40; ++i) x1_l2_flush_k<<<2048, 256>>>(dFlush, flush_u4, static_cast<uint32_t>(i));
    CK(cudaDeviceSynchronize());

    // [3A] Multi-CTA Launcher (`launch_gdn_split_conv1d_silu_l2norm_decode`) Spec-RO & WriteState
    for (int spec_ro : {1, 0}) {
        std::printf("\n====================================================================\n");
        std::printf("[3A] Paired Cold-L2 30L: launch_gdn_split_conv1d_silu_l2norm_decode (Spec-RO=%d)\n", spec_ro);
        std::printf("     CTL = OPTC_GDN_CONV_X1=0 (Wave Q2) | CAND = OPTC_GDN_CONV_X1=1 (Multi-CTA X1)\n");
        std::printf("====================================================================\n");
        std::printf("  %-6s | %9s | %9s | %7s | %10s | %7s | %6s\n",
                    "T", "Q2(us)", "X1(us)", "Delta%", "30L Save", "Speedup", "Drift%");
        for (int T : {1, 2, 4, 8, 12, 16}) {
            auto r = measure_paired_30l(
                [&](int l, cudaStream_t st) {
                    optc_set_gdn_qsa_dec_q2(true);
                    optc_set_gdn_conv_x1(false);
                    if (spec_ro) {
                        launch_gdn_split_conv1d_silu_l2norm_decode<false>(
                            dQkvz + l * MAX_T * tot, dConvSt + l * C_qkv * 3, dConvW + l * C_qkv * 4,
                            dQ + l * MAX_T * C_k, dK + l * MAX_T * C_k, dV + l * MAX_T * C_v, dZ + l * MAX_T * C_v,
                            T, Hk, Hv, dConvSave + l * MAX_T * C_qkv, st);
                    } else {
                        launch_gdn_split_conv1d_silu_l2norm_decode<true>(
                            dQkvz + l * MAX_T * tot, dConvSt + l * C_qkv * 3, dConvW + l * C_qkv * 4,
                            dQ + l * MAX_T * C_k, dK + l * MAX_T * C_k, dV + l * MAX_T * C_v, dZ + l * MAX_T * C_v,
                            T, Hk, Hv, nullptr, st);
                    }
                },
                [&](int l, cudaStream_t st) {
                    optc_set_gdn_qsa_dec_q2(true);
                    optc_set_gdn_conv_x1(true);
                    if (spec_ro) {
                        launch_gdn_split_conv1d_silu_l2norm_decode<false>(
                            dQkvz + l * MAX_T * tot, dConvSt + l * C_qkv * 3, dConvW + l * C_qkv * 4,
                            dQ + l * MAX_T * C_k, dK + l * MAX_T * C_k, dV + l * MAX_T * C_v, dZ + l * MAX_T * C_v,
                            T, Hk, Hv, dConvSave + l * MAX_T * C_qkv, st);
                    } else {
                        launch_gdn_split_conv1d_silu_l2norm_decode<true>(
                            dQkvz + l * MAX_T * tot, dConvSt + l * C_qkv * 3, dConvW + l * C_qkv * 4,
                            dQ + l * MAX_T * C_k, dK + l * MAX_T * C_k, dV + l * MAX_T * C_v, dZ + l * MAX_T * C_v,
                            T, Hk, Hv, nullptr, st);
                    }
                },
                dFlush, flush_u4);
            const double pct = (r.cand_us - r.ctl_us) / r.ctl_us * 100.0;
            std::printf("  T=%-4d | %9.2f | %9.2f | %+6.1f%% | %+7.2f us | %6.2fx | %5.2f%%\n",
                        T, r.ctl_us, r.cand_us, pct, r.cand_us - r.ctl_us, r.ctl_us / r.cand_us, r.drift_pct);
            check_gate(r.cand_us < r.ctl_us, "Multi-CTA X1 must beat Wave Q2 baseline on 30L Cold-L2");
        }
    }

    // [3B] Drop-In 96-CTA `gdn_split_conv1d_silu_l2norm_decode_kernel<<<96, 128>>>` vs Wave Q2
    for (int spec_ro : {1, 0}) {
        std::printf("\n====================================================================\n");
        std::printf("[3B] Paired Cold-L2 30L: Drop-In <<<96, 128>>> decode_kernel (Spec-RO=%d)\n", spec_ro);
        std::printf("     CTL = decode_q2_kernel<<<96,128>>> | CAND = decode_kernel<<<96,128>>> (X1 Drop-In)\n");
        std::printf("====================================================================\n");
        std::printf("  %-6s | %9s | %9s | %7s | %10s | %7s | %6s\n",
                    "T", "Q2(us)", "DI96(us)", "Delta%", "30L Save", "Speedup", "Drift%");
        for (int T : {1, 2, 4, 8, 12, 16}) {
            auto r = measure_paired_30l(
                [&](int l, cudaStream_t st) {
                    if (spec_ro) {
                        gdn_split_conv1d_silu_l2norm_decode_q2_kernel<false><<<96, 128, 0, st>>>(
                            dQkvz + l * MAX_T * tot, dConvSt + l * C_qkv * 3, dConvW + l * C_qkv * 4,
                            dQ + l * MAX_T * C_k, dK + l * MAX_T * C_k, dV + l * MAX_T * C_v, dZ + l * MAX_T * C_v,
                            T, Hk, Hv, dConvSave + l * MAX_T * C_qkv);
                    } else {
                        gdn_split_conv1d_silu_l2norm_decode_q2_kernel<true><<<96, 128, 0, st>>>(
                            dQkvz + l * MAX_T * tot, dConvSt + l * C_qkv * 3, dConvW + l * C_qkv * 4,
                            dQ + l * MAX_T * C_k, dK + l * MAX_T * C_k, dV + l * MAX_T * C_v, dZ + l * MAX_T * C_v,
                            T, Hk, Hv, nullptr);
                    }
                },
                [&](int l, cudaStream_t st) {
                    if (spec_ro) {
                        gdn_split_conv1d_silu_l2norm_decode_kernel<false><<<96, 128, 0, st>>>(
                            dQkvz + l * MAX_T * tot, dConvSt + l * C_qkv * 3, dConvW + l * C_qkv * 4,
                            dQ + l * MAX_T * C_k, dK + l * MAX_T * C_k, dV + l * MAX_T * C_v, dZ + l * MAX_T * C_v,
                            T, Hk, Hv, dConvSave + l * MAX_T * C_qkv);
                    } else {
                        gdn_split_conv1d_silu_l2norm_decode_kernel<true><<<96, 128, 0, st>>>(
                            dQkvz + l * MAX_T * tot, dConvSt + l * C_qkv * 3, dConvW + l * C_qkv * 4,
                            dQ + l * MAX_T * C_k, dK + l * MAX_T * C_k, dV + l * MAX_T * C_v, dZ + l * MAX_T * C_v,
                            T, Hk, Hv, nullptr);
                    }
                },
                dFlush, flush_u4);
            const double pct = (r.cand_us - r.ctl_us) / r.ctl_us * 100.0;
            std::printf("  T=%-4d | %9.2f | %9.2f | %+6.1f%% | %+7.2f us | %6.2fx | %5.2f%%\n",
                        T, r.ctl_us, r.cand_us, pct, r.cand_us - r.ctl_us, r.ctl_us / r.cand_us, r.drift_pct);
            check_gate(r.cand_us < r.ctl_us, "Drop-In 96-CTA X1 must beat Wave Q2 baseline on 30L Cold-L2");
        }
    }

    // [3C] GDN a/b Gate Standalone Paired Cold-L2 30L
    {
        std::printf("\n====================================================================\n");
        std::printf("[3C] Paired Cold-L2 30L: launch_gdn_ab_gemv_gate_fused (X1 vs Q2)\n");
        std::printf("====================================================================\n");
        std::printf("  %-6s | %9s | %9s | %7s | %10s | %6s\n",
                    "T", "Q2(us)", "X1(us)", "Delta%", "30L Save", "Drift%");
        for (int T : {1, 2, 4, 8, 12, 16}) {
            auto r = measure_paired_30l(
                [&](int l, cudaStream_t st) {
                    optc_set_gdn_qsa_dec_q2(true);
                    optc_set_gdn_conv_x1(false);
                    launch_gdn_ab_gemv_gate_fused(
                        dX + l * MAX_T * H, dWa + l * Hv * H, dWb + l * Hv * H,
                        dAlog + l * Hv, dDt + l * Hv, dDec + l * MAX_T * Hv, dBeta + l * MAX_T * Hv,
                        T, Hv, H, st);
                },
                [&](int l, cudaStream_t st) {
                    optc_set_gdn_qsa_dec_q2(true);
                    optc_set_gdn_conv_x1(true);
                    launch_gdn_ab_gemv_gate_fused(
                        dX + l * MAX_T * H, dWa + l * Hv * H, dWb + l * Hv * H,
                        dAlog + l * Hv, dDt + l * Hv, dDec + l * MAX_T * Hv, dBeta + l * MAX_T * Hv,
                        T, Hv, H, st);
                },
                dFlush, flush_u4);
            const double pct = (r.cand_us - r.ctl_us) / r.ctl_us * 100.0;
            std::printf("  T=%-4d | %9.2f | %9.2f | %+6.1f%% | %+7.2f us | %5.2f%%\n",
                        T, r.ctl_us, r.cand_us, pct, r.cand_us - r.ctl_us, r.drift_pct);
        }
    }

    // [3D] Realistic Dual-Stream Overlapped (`st_main`: GDN_conv RO || `st_aux`: gdn_ab + ev_join) 30L Cold-L2
    {
        std::printf("\n====================================================================\n");
        std::printf("[3D] Paired Cold-L2 30L: Overlapped st_main(GDN_conv RO) || st_aux(gdn_ab) + ev_join\n");
        std::printf("====================================================================\n");
        std::printf("  %-6s | %9s | %9s | %7s | %10s | %7s | %6s\n",
                    "T", "Q2(us)", "X1(us)", "Delta%", "30L Save", "Speedup", "Drift%");
        cudaStream_t st_aux; CK(cudaStreamCreate(&st_aux));
        cudaEvent_t ev_fork, ev_join;
        CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

        for (int T : {1, 2, 4, 8, 12, 16}) {
            auto run_ov = [&](bool use_x1, int l, cudaStream_t st_main) {
                optc_set_gdn_qsa_dec_q2(true);
                optc_set_gdn_conv_x1(use_x1);
                CK(cudaEventRecord(ev_fork, st_main));
                CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                launch_gdn_ab_gemv_gate_fused(
                    dX + l * MAX_T * H, dWa + l * Hv * H, dWb + l * Hv * H,
                    dAlog + l * Hv, dDt + l * Hv, dDec + l * MAX_T * Hv, dBeta + l * MAX_T * Hv,
                    T, Hv, H, st_aux);
                CK(cudaEventRecord(ev_join, st_aux));
                launch_gdn_split_conv1d_silu_l2norm_decode<false>(
                    dQkvz + l * MAX_T * tot, dConvSt + l * C_qkv * 3, dConvW + l * C_qkv * 4,
                    dQ + l * MAX_T * C_k, dK + l * MAX_T * C_k, dV + l * MAX_T * C_v, dZ + l * MAX_T * C_v,
                    T, Hk, Hv, dConvSave + l * MAX_T * C_qkv, st_main);
                CK(cudaStreamWaitEvent(st_main, ev_join, 0));
            };
            auto r = measure_paired_30l(
                [&](int l, cudaStream_t st) { run_ov(false, l, st); },
                [&](int l, cudaStream_t st) { run_ov(true,  l, st); },
                dFlush, flush_u4);
            const double pct = (r.cand_us - r.ctl_us) / r.ctl_us * 100.0;
            std::printf("  T=%-4d | %9.2f | %9.2f | %+6.1f%% | %+7.2f us | %6.2fx | %5.2f%%\n",
                        T, r.ctl_us, r.cand_us, pct, r.cand_us - r.ctl_us, r.ctl_us / r.cand_us, r.drift_pct);
            check_gate(r.cand_us < r.ctl_us, "Overlapped X1 (GDN_conv || gdn_ab) must beat Wave Q2 baseline");
        }
        CK(cudaEventDestroy(ev_fork)); CK(cudaEventDestroy(ev_join));
        CK(cudaStreamDestroy(st_aux));
    }

    optc_set_gdn_conv_x1(true);
    CK(cudaFree(dFlush)); CK(cudaFree(dQkvz)); CK(cudaFree(dConvSt)); CK(cudaFree(dConvW));
    CK(cudaFree(dConvSave)); CK(cudaFree(dQ)); CK(cudaFree(dK)); CK(cudaFree(dV)); CK(cudaFree(dZ));
    CK(cudaFree(dX)); CK(cudaFree(dWa)); CK(cudaFree(dWb)); CK(cudaFree(dAlog)); CK(cudaFree(dDt));
    CK(cudaFree(dDec)); CK(cudaFree(dBeta));
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave X1 GDN Conv1D+SiLU+L2Norm & a/b Verification Suite on %s (SM %d.%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t st; CK(cudaStreamCreate(&st));
    run_suite_1a_conv_parity(st);
    run_suite_1b_ab_parity(st);
    run_suite_2_graph_10x();
    run_suite_3_paired_cold_l2();
    CK(cudaStreamDestroy(st));

    std::printf("\n====================================================================\n");
    if (g_failures == 0) {
        std::printf("WAVE X1 SUITE: ALL GATES PASSED (0 failures)\n");
        return 0;
    } else {
        std::printf("WAVE X1 SUITE: FAILED (%d failure(s))\n", g_failures);
        return 1;
    }
}
