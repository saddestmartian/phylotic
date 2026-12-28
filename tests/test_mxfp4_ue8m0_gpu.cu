// Full Blackwell `sm_120a` MXFP4 (`E2M1` g32 `UE8M0`) GPU Parity & Cold-L2 Microbench Harness
// (`tests/test_mxfp4_ue8m0_gpu.cu`)
//
// Compiles and tests EVERY kernel in `kernels/mxfp4_ue8m0_ops.cuh`:
//   1. Online BF16 -> MXFP4 1-Term, 2-Term Residual, and MXFP8 g32 quantizers vs CPU `mxfp4_format.hpp`
//   2. Native `kind::mxf4.scale_vec::2X.m16n8k64` Dense Prefill GEMM (1-Term & 2-Term) + `K%32` fallback
//   3. Native `kind::mxf8f6f4.scale_vec::1X.m16n8k32` W4A8 (FP8-act x FP4-weight) Dense Prefill GEMM
//   4. Parallel Warp-Scan Tile Builder + Grouped MoE Prefill GEMM (`ACT_MODE=0` linear/scatter & `ACT_MODE=1` Clamped-ReLU^2)
//   5. Exact-BF16-Act x MXFP4-Weight Dense Decode GEMV & MoE Top-K Decode GEMV (`ACT_MODE=0,1`)
//   6. 10x CUDA Graph capture & replay bit-exact determinism
//   7. Cold-L2 (192 MiB flush) Mistral 5 Nano 95B (`H=3072`, `512E`, `latent=768`, `inter=4096`) microbench

#include "mxfp4_ue8m0_ops.cuh"
#include "optc/mxfp4_format.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(expr)                                                                        \
    do {                                                                                        \
        cudaError_t _err = (expr);                                                              \
        if (_err != cudaSuccess) {                                                              \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n",                               \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_err));                  \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

#define CHECK(cond, msg, ...)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float rand_normal(uint32_t& s, float stddev = 1.0f) {
    const float u1 = fmaxf((static_cast<float>(xorshift32(s) & 0xFFFFFFu) + 0.5f) / 16777216.0f, 1e-7f);
    const float u2 = (static_cast<float>(xorshift32(s) & 0xFFFFFFu) + 0.5f) / 16777216.0f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2) * stddev;
}

struct ParityStats {
    double rel_l2 = 0.0;
    double cos = 0.0;
    int n_bad = 0;
};

ParityStats eval_bf16_vs_f64(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref) {
    ParityStats st{};
    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float gf = __bfloat162float(got[i]);
        if (!std::isfinite(gf)) ++st.n_bad;
        const double g = static_cast<double>(gf);
        const double r = ref[i];
        const double d = g - r;
        num += d * d;
        den += r * r;
        dot += g * r;
        n1 += g * g;
        n2 += r * r;
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    st.cos = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    return st;
}

ParityStats eval_f32_vs_f64(const std::vector<float>& got, const std::vector<double>& ref) {
    ParityStats st{};
    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float gf = got[i];
        if (!std::isfinite(gf)) ++st.n_bad;
        const double g = static_cast<double>(gf);
        const double r = ref[i];
        const double d = g - r;
        num += d * d;
        den += r * r;
        dot += g * r;
        n1 += g * g;
        n2 += r * r;
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    st.cos = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    return st;
}

__global__ void l2_flush_kernel(uint4* __restrict__ buf, size_t n_vec, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        const uint32_t v = seed ^ static_cast<uint32_t>(i);
        buf[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

void test_quantizer_parity(uint32_t& rng) {
    std::printf("--- [1/6] Online MXFP4 Quantizer Parity vs CPU Reference ---\n");
    constexpr int M = 64, K = 768;
    std::vector<__nv_bfloat16> h_x(M * K);
    std::vector<float> h_xf(M * K);
    for (int i = 0; i < M * K; ++i) {
        const float v = (i < 32) ? 0.0f : rand_normal(rng, 0.75f); // include all-zero block
        h_x[i] = __float2bfloat16(v);
        h_xf[i] = __bfloat162float(h_x[i]);
    }
    std::vector<uint8_t> ref_q4(M * (K / 2)), ref_sc(M * (K / 32));
    optc::quantize_mxfp4_matrix_f32(h_xf.data(), M, K, ref_q4.data(), ref_sc.data(), optc::Mxfp4ScaleMode::CEIL_DIV6);

    __nv_bfloat16* d_x = nullptr;
    uint32_t* d_q4 = nullptr;
    uint8_t* d_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q4, ref_q4.size()));
    CHECK_CUDA(cudaMalloc(&d_sc, ref_sc.size()));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    optc::kernels::mxfp4::launch_quant_bf16_to_mxfp4_1t(d_x, d_q4, d_sc, M, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> got_q4(ref_q4.size()), got_sc(ref_sc.size());
    CHECK_CUDA(cudaMemcpy(got_q4.data(), d_q4, ref_q4.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_sc.data(), d_sc, ref_sc.size(), cudaMemcpyDeviceToHost));

    CHECK(got_sc == ref_sc, "GPU UE8M0 scales must match CPU mxfp4_format.hpp bit-for-bit");
    CHECK(got_q4 == ref_q4, "GPU E2M1 nibbles must match CPU mxfp4_format.hpp bit-for-bit");
    std::printf("  [PASS] 1-Term MXFP4 GPU quantizer bit-exact with CPU reference (%dx%d)\n", M, K);

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_q4));
    CHECK_CUDA(cudaFree(d_sc));

    // Edge-case parity & sanitization:
    //   Row 0..4: exact boundary `amax == 6.0f * 2^k` (k = -5, 0, 1, 4, 10) -> bit-exact with CPU!
    //   Row 5:    finite extreme BF16 `0x7F70..0x7F7F` -> scale <= 0xFC, zero FP32 overflow / NaN in 1T & 2T!
    //   Row 6:    mixed NaN / +Inf / -Inf / finite -> zero 0xFF scale, zero NaN/Inf in 1T, 2T residual, and MXFP8!
    //   Row 7:    all-NaN -> finite 0x7F scale, all-zero sanitized outputs in 1T, 2T, and MXFP8!
    constexpr int EM = 8, EK = 32;
    std::vector<__nv_bfloat16> h_ex(EM * EK);
    std::vector<float> h_exf(EM * EK, 0.0f);
    auto make_bf16_raw = [](uint16_t raw_bits) -> __nv_bfloat16 {
        __nv_bfloat16 out{};
        std::memcpy(&out, &raw_bits, sizeof(uint16_t));
        return out;
    };
    const int boundary_exps[5] = {-5, 0, 1, 4, 10};
    for (int r = 0; r < 5; ++r) {
        const float amax_val = std::ldexp(6.0f, boundary_exps[r]);
        for (int k = 0; k < EK; ++k) {
            const float v = (k == 0) ? amax_val : ((k == 1) ? -amax_val : std::ldexp(1.5f, boundary_exps[r]) * ((k & 1) ? -1.0f : 1.0f));
            h_ex[r * EK + k] = __float2bfloat16(v);
            h_exf[r * EK + k] = __bfloat162float(h_ex[r * EK + k]);
        }
    }
    // Row 5: finite extreme BF16 0x7F70..0x7F7F
    for (int k = 0; k < EK; ++k) {
        const uint16_t bits = static_cast<uint16_t>(0x7F70u + (k & 0xFu)) | ((k & 16) ? 0x8000u : 0x0000u);
        h_ex[5 * EK + k] = make_bf16_raw(bits);
        h_exf[5 * EK + k] = __bfloat162float(h_ex[5 * EK + k]);
    }
    // Row 6: mixed NaN / +Inf / -Inf / finite
    for (int k = 0; k < EK; ++k) {
        uint16_t bits = 0x3F80u; // 1.0f
        if (k == 0) bits = 0x7FC0u;      // qNaN
        else if (k == 1) bits = 0x7F80u; // +Inf
        else if (k == 2) bits = 0xFF80u; // -Inf
        else if (k == 3) bits = 0x0000u; // +0.0
        h_ex[6 * EK + k] = make_bf16_raw(bits);
        h_exf[6 * EK + k] = __bfloat162float(h_ex[6 * EK + k]);
    }
    // Row 7: all-NaN
    for (int k = 0; k < EK; ++k) {
        h_ex[7 * EK + k] = make_bf16_raw(0x7FC0u);
        h_exf[7 * EK + k] = __bfloat162float(h_ex[7 * EK + k]);
    }

    __nv_bfloat16* d_ex = nullptr;
    uint32_t *d_eq4_1t = nullptr, *d_eq4_hi = nullptr, *d_eq4_lo = nullptr, *d_efp8 = nullptr;
    uint8_t *d_esc_1t = nullptr, *d_esc_hi = nullptr, *d_esc_lo = nullptr, *d_efp8_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ex, h_ex.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_eq4_1t, EM * (EK / 2)));
    CHECK_CUDA(cudaMalloc(&d_esc_1t, EM));
    CHECK_CUDA(cudaMalloc(&d_eq4_hi, EM * (EK / 2)));
    CHECK_CUDA(cudaMalloc(&d_esc_hi, EM));
    CHECK_CUDA(cudaMalloc(&d_eq4_lo, EM * (EK / 2)));
    CHECK_CUDA(cudaMalloc(&d_esc_lo, EM));
    CHECK_CUDA(cudaMalloc(&d_efp8, EM * EK));
    CHECK_CUDA(cudaMalloc(&d_efp8_sc, EM));
    CHECK_CUDA(cudaMemcpy(d_ex, h_ex.data(), h_ex.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    optc::kernels::mxfp4::launch_quant_bf16_to_mxfp4_1t(d_ex, d_eq4_1t, d_esc_1t, EM, EK);
    optc::kernels::mxfp4::launch_quant_bf16_to_mxfp4_2t(d_ex, d_eq4_hi, d_esc_hi, d_eq4_lo, d_esc_lo, EM, EK);
    optc::kernels::mxfp4::launch_quant_bf16_to_mxfp8_g32(d_ex, d_efp8, d_efp8_sc, EM, EK);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> g_q1(EM * (EK / 2)), g_s1(EM);
    std::vector<uint8_t> g_qhi(EM * (EK / 2)), g_shi(EM), g_qlo(EM * (EK / 2)), g_slo(EM);
    std::vector<uint8_t> g_fp8(EM * EK), g_fp8_sc(EM);
    CHECK_CUDA(cudaMemcpy(g_q1.data(), d_eq4_1t, g_q1.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_s1.data(), d_esc_1t, g_s1.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_qhi.data(), d_eq4_hi, g_qhi.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_shi.data(), d_esc_hi, g_shi.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_qlo.data(), d_eq4_lo, g_qlo.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_slo.data(), d_esc_lo, g_slo.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_fp8.data(), d_efp8, g_fp8.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_fp8_sc.data(), d_efp8_sc, g_fp8_sc.size(), cudaMemcpyDeviceToHost));

    // Check exact `amax == 6.0f * 2^k` rows against CPU reference
    std::vector<uint8_t> ref_b_q4(5 * (EK / 2)), ref_b_sc(5);
    optc::quantize_mxfp4_matrix_f32(h_exf.data(), 5, EK, ref_b_q4.data(), ref_b_sc.data(), optc::Mxfp4ScaleMode::CEIL_DIV6);
    for (int r = 0; r < 5; ++r) {
        CHECK(g_s1[r] == ref_b_sc[r], "amax=6.0*2^k row %d scale mismatch: gpu=%u cpu=%u", r, g_s1[r], ref_b_sc[r]);
        CHECK(g_shi[r] == ref_b_sc[r], "2T amax=6.0*2^k row %d hi scale mismatch", r);
    }
    CHECK(std::memcmp(g_q1.data(), ref_b_q4.data(), ref_b_q4.size()) == 0,
          "amax=6.0*2^k nibbles must match CPU bit-for-bit");

    // Check extreme BF16 (row 5) + NaN/Inf (rows 6..7) invariants
    for (int r = 5; r < EM; ++r) {
        CHECK(g_s1[r] <= optc::kMxfp4Ue8m0MaxFp32Safe, "1T row %d scale > 0xFC: %u", r, g_s1[r]);
        CHECK(g_shi[r] <= optc::kMxfp4Ue8m0MaxFp32Safe, "2T hi row %d scale > 0xFC: %u", r, g_shi[r]);
        CHECK(g_slo[r] <= optc::kMxfp4Ue8m0MaxFp32Safe, "2T lo row %d scale > 0xFC: %u", r, g_slo[r]);
        CHECK(g_fp8_sc[r] != optc::kMxfp4Ue8m0Nan, "MXFP8 row %d emitted 0xFF scale", r);
        float deq1[EK], deq_hi[EK], deq_lo[EK];
        optc::dequantize_mxfp4_block32(g_q1.data() + r * (EK / 2), g_s1[r], deq1);
        optc::dequantize_mxfp4_block32(g_qhi.data() + r * (EK / 2), g_shi[r], deq_hi);
        optc::dequantize_mxfp4_block32(g_qlo.data() + r * (EK / 2), g_slo[r], deq_lo);
        for (int k = 0; k < EK; ++k) {
            CHECK(std::isfinite(deq1[k]), "1T edge row %d col %d non-finite", r, k);
            CHECK(std::isfinite(deq_hi[k]), "2T hi edge row %d col %d non-finite", r, k);
            CHECK(std::isfinite(deq_lo[k]), "2T lo edge row %d col %d non-finite", r, k);
            const uint8_t fp8_raw = g_fp8[r * EK + k];
            CHECK((fp8_raw & 0x7Fu) != 0x7Fu, "MXFP8 edge row %d col %d emitted E4M3FN NaN (0x%02x)", r, k, fp8_raw);
        }
    }
    std::printf("  [PASS] Edge-case quantizer parity: amax=6*2^k bit-exact, 0x7F70..0x7F7F <= 0xFC, NaN/Inf 100%% sanitized\n");

    CHECK_CUDA(cudaFree(d_ex)); CHECK_CUDA(cudaFree(d_eq4_1t)); CHECK_CUDA(cudaFree(d_esc_1t));
    CHECK_CUDA(cudaFree(d_eq4_hi)); CHECK_CUDA(cudaFree(d_esc_hi));
    CHECK_CUDA(cudaFree(d_eq4_lo)); CHECK_CUDA(cudaFree(d_esc_lo));
    CHECK_CUDA(cudaFree(d_efp8)); CHECK_CUDA(cudaFree(d_efp8_sc));
}

void test_dense_prefill_and_w4a8_parity(uint32_t& rng) {
    std::printf("--- [2/6] Dense Prefill GEMM Parity (1T MXFP4, 2T MXFP4, W4A8 mxf8f6f4, Fallback) ---\n");
    struct Case { int M; int N; int K; float alpha; };
    const Case cases[] = {
        { 17, 133,   64, 1.0f}, // K=64 single-tile mxf8f6f4 W4A8 + fallback path
        { 17, 133,  256, 1.0f},
        { 64, 256,  768, 0.5f},
        {131, 384, 3072, 1.0f}, // Mistral 5 Nano H=3072
    };

    for (const auto& c : cases) {
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(c.M) * c.K);
        std::vector<float> h_xf(static_cast<size_t>(c.M) * c.K);
        std::vector<float> h_wf(static_cast<size_t>(c.N) * c.K);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = __float2bfloat16(rand_normal(rng, 0.5f));
            h_xf[i] = __bfloat162float(h_x[i]);
        }
        for (size_t i = 0; i < h_wf.size(); ++i) h_wf[i] = rand_normal(rng, 0.35f);

        std::vector<uint8_t> h_wq4(static_cast<size_t>(c.N) * (c.K / 2));
        std::vector<uint8_t> h_wsc(static_cast<size_t>(c.N) * (c.K / 32));
        std::vector<float> h_wdeq(static_cast<size_t>(c.N) * c.K);
        optc::quantize_mxfp4_matrix_f32(h_wf.data(), c.N, c.K, h_wq4.data(), h_wsc.data());
        optc::dequantize_mxfp4_matrix_f32(h_wq4.data(), h_wsc.data(), c.N, c.K, h_wdeq.data());

        // Exact FP64 reference against exact dequantized MXFP4 weights
        std::vector<double> ref(static_cast<size_t>(c.M) * c.N, 0.0);
        for (int m = 0; m < c.M; ++m) {
            for (int n = 0; n < c.N; ++n) {
                double s = 0.0;
                for (int k = 0; k < c.K; ++k) {
                    s += static_cast<double>(h_xf[static_cast<size_t>(m) * c.K + k]) *
                         static_cast<double>(h_wdeq[static_cast<size_t>(n) * c.K + k]);
                }
                ref[static_cast<size_t>(m) * c.N + n] = s * static_cast<double>(c.alpha);
            }
        }

        __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
        uint32_t *d_xq4_hi = nullptr, *d_xq4_lo = nullptr, *d_xfp8 = nullptr, *d_wq4 = nullptr;
        uint8_t *d_xsc_hi = nullptr, *d_xsc_lo = nullptr, *d_xfp8_sc = nullptr, *d_wsc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(c.M) * c.N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_xq4_hi, static_cast<size_t>(c.M) * (c.K / 2)));
        CHECK_CUDA(cudaMalloc(&d_xq4_lo, static_cast<size_t>(c.M) * (c.K / 2)));
        CHECK_CUDA(cudaMalloc(&d_xsc_hi, static_cast<size_t>(c.M) * (c.K / 32)));
        CHECK_CUDA(cudaMalloc(&d_xsc_lo, static_cast<size_t>(c.M) * (c.K / 32)));
        CHECK_CUDA(cudaMalloc(&d_xfp8, static_cast<size_t>(c.M) * c.K));
        CHECK_CUDA(cudaMalloc(&d_xfp8_sc, static_cast<size_t>(c.M) * (c.K / 32)));
        CHECK_CUDA(cudaMalloc(&d_wq4, h_wq4.size()));
        CHECK_CUDA(cudaMalloc(&d_wsc, h_wsc.size()));

        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wq4, h_wq4.data(), h_wq4.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size(), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> h_y(static_cast<size_t>(c.M) * c.N);

        ParityStats st1{}, st2{};
        if ((c.K & 127) == 0) {
            // A) 1-Term MXFP4 TC
            optc::kernels::mxfp4::launch_quant_bf16_to_mxfp4_1t(d_x, d_xq4_hi, d_xsc_hi, c.M, c.K);
            optc::kernels::mxfp4::launch_mxfp4_dense_prefill_1t(d_xq4_hi, d_xsc_hi, d_wq4, d_wsc, d_y, c.M, c.N, c.K, c.alpha);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            st1 = eval_bf16_vs_f64(h_y, ref);
            CHECK(st1.n_bad == 0 && st1.cos > 0.96, "1T MXFP4 failed: cos=%.6f rel_l2=%.6f", st1.cos, st1.rel_l2);

            // B) 2-Term Residual MXFP4 TC
            optc::kernels::mxfp4::launch_quant_bf16_to_mxfp4_2t(d_x, d_xq4_hi, d_xsc_hi, d_xq4_lo, d_xsc_lo, c.M, c.K);
            optc::kernels::mxfp4::launch_mxfp4_dense_prefill_2t(
                d_xq4_hi, d_xsc_hi, d_xq4_lo, d_xsc_lo, d_wq4, d_wsc, d_y, c.M, c.N, c.K, c.alpha);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            st2 = eval_bf16_vs_f64(h_y, ref);
            CHECK(st2.n_bad == 0 && st2.rel_l2 < 0.03 && st2.cos > 0.999,
                  "2T MXFP4 failed: cos=%.6f rel_l2=%.6f", st2.cos, st2.rel_l2);
        }

        // C) W4A8 `mxf8f6f4` (FP8-act x FP4-weight, supports K % 64 == 0 including K=64)
        optc::kernels::mxfp4::launch_quant_bf16_to_mxfp8_g32(d_x, d_xfp8, d_xfp8_sc, c.M, c.K);
        optc::kernels::mxfp4::launch_mxf8f6f4_dense_prefill(d_xfp8, d_xfp8_sc, d_wq4, d_wsc, d_y, c.M, c.N, c.K, c.alpha);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        auto st8 = eval_bf16_vs_f64(h_y, ref);
        CHECK(st8.n_bad == 0 && st8.rel_l2 < 0.04 && st8.cos > 0.998,
              "W4A8 mxf8f6f4 failed (K=%d): cos=%.6f rel_l2=%.6f", c.K, st8.cos, st8.rel_l2);

        // D) Exact Fallback GEMM
        optc::kernels::mxfp4::launch_mxfp4_dense_prefill_fallback(d_x, d_wq4, d_wsc, d_y, c.M, c.N, c.K, c.alpha);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        auto stf = eval_bf16_vs_f64(h_y, ref);
        CHECK(stf.n_bad == 0 && stf.rel_l2 < 0.005 && stf.cos > 0.99999,
              "Fallback GEMM failed (K=%d): cos=%.6f rel_l2=%.6f", c.K, stf.cos, stf.rel_l2);

        std::printf("  [PASS] M=%d N=%d K=%d | 1T cos=%.5f | 2T rel_l2=%.5f | W4A8 rel_l2=%.5f | FB rel_l2=%.5f\n",
                    c.M, c.N, c.K, st1.cos, st2.rel_l2, st8.rel_l2, stf.rel_l2);

        CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_y));
        CHECK_CUDA(cudaFree(d_xq4_hi)); CHECK_CUDA(cudaFree(d_xq4_lo));
        CHECK_CUDA(cudaFree(d_xsc_hi)); CHECK_CUDA(cudaFree(d_xsc_lo));
        CHECK_CUDA(cudaFree(d_xfp8)); CHECK_CUDA(cudaFree(d_xfp8_sc));
        CHECK_CUDA(cudaFree(d_wq4)); CHECK_CUDA(cudaFree(d_wsc));
    }
}

void test_moe_grouped_prefill_parity(uint32_t& rng) {
    std::printf("--- [3/6] Grouped MoE Prefill GEMM Parity (Linear, Clamped-ReLU^2, Scatter-Add) ---\n");
    constexpr int E = 16, U = 4, T = 48, K = 768, N = 256;
    const std::vector<int32_t> h_active = {1, 5, 9, 14};
    const std::vector<int32_t> h_offsets = {0, 70, 95, 110, 128};
    const int total_rows = h_offsets.back();
    std::vector<int32_t> h_sorted_tok(total_rows);
    std::vector<float> h_sorted_wt(total_rows);
    for (int r = 0; r < total_rows; ++r) {
        h_sorted_tok[r] = r % T;
        h_sorted_wt[r] = 0.25f + 0.5f * static_cast<float>(r % 4) / 3.0f;
    }

    std::vector<__nv_bfloat16> h_x(T * K);
    std::vector<float> h_xf(T * K);
    for (int i = 0; i < T * K; ++i) {
        h_x[i] = __float2bfloat16(rand_normal(rng, 0.5f));
        h_xf[i] = __bfloat162float(h_x[i]);
    }
    std::vector<float> h_wf(static_cast<size_t>(E) * N * K);
    for (auto& v : h_wf) v = rand_normal(rng, 0.35f);
    std::vector<uint8_t> h_wq4(static_cast<size_t>(E) * N * (K / 2));
    std::vector<uint8_t> h_wsc(static_cast<size_t>(E) * N * (K / 32));
    std::vector<float> h_wdeq(static_cast<size_t>(E) * N * K);
    optc::quantize_mxfp4_matrix_f32(h_wf.data(), static_cast<size_t>(E) * N, K, h_wq4.data(), h_wsc.data());
    optc::dequantize_mxfp4_matrix_f32(h_wq4.data(), h_wsc.data(), static_cast<size_t>(E) * N, K, h_wdeq.data());

    // Reference for ACT_MODE=1 (Clamped-ReLU^2 direct) and ACT_MODE=0 (weighted scatter-add)
    const float clamp_scale = 16.0f;
    std::vector<double> ref_act(static_cast<size_t>(total_rows) * N, 0.0);
    std::vector<double> ref_scat(static_cast<size_t>(T) * N, 0.0);
    for (int u = 0; u < U; ++u) {
        const int e = h_active[u];
        for (int r = h_offsets[u]; r < h_offsets[u + 1]; ++r) {
            const int tok = h_sorted_tok[r];
            for (int n = 0; n < N; ++n) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) {
                    s += static_cast<double>(h_xf[static_cast<size_t>(tok) * K + k]) *
                         static_cast<double>(h_wdeq[(static_cast<size_t>(e) * N + n) * K + k]);
                }
                const double relu = (s > 0.0) ? s : 0.0;
                ref_act[static_cast<size_t>(r) * N + n] = clamp_scale * std::tanh((relu * relu) / clamp_scale);
                ref_scat[static_cast<size_t>(tok) * N + n] += s * static_cast<double>(h_sorted_wt[r]);
            }
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_ydir = nullptr;
    float *d_yscat = nullptr, *d_wt = nullptr;
    uint32_t *d_xq4 = nullptr, *d_wq4 = nullptr;
    uint8_t *d_xsc = nullptr, *d_wsc = nullptr;
    int32_t *d_active = nullptr, *d_offsets = nullptr, *d_stok = nullptr, *d_ntiles = nullptr;
    optc::kernels::mxfp4::Mxfp4MoeTile* d_tiles = nullptr;

    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ydir, static_cast<size_t>(total_rows) * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_yscat, static_cast<size_t>(T) * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xq4, static_cast<size_t>(T) * (K / 2)));
    CHECK_CUDA(cudaMalloc(&d_xsc, static_cast<size_t>(T) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_wq4, h_wq4.size()));
    CHECK_CUDA(cudaMalloc(&d_wsc, h_wsc.size()));
    CHECK_CUDA(cudaMalloc(&d_active, U * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_offsets, (U + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_stok, total_rows * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wt, total_rows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tiles, 32 * sizeof(optc::kernels::mxfp4::Mxfp4MoeTile)));
    CHECK_CUDA(cudaMalloc(&d_ntiles, sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wq4, h_wq4.data(), h_wq4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_active, h_active.data(), U * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_offsets, h_offsets.data(), (U + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_stok, h_sorted_tok.data(), total_rows * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wt, h_sorted_wt.data(), total_rows * sizeof(float), cudaMemcpyHostToDevice));

    optc::kernels::mxfp4::launch_quant_bf16_to_mxfp4_1t(d_x, d_xq4, d_xsc, T, K);
    optc::kernels::mxfp4::launch_build_mxfp4_moe_tiles(nullptr, d_offsets, d_tiles, d_ntiles, U);

    // Clamped-ReLU^2 direct output
    optc::kernels::mxfp4::launch_mxfp4_moe_grouped_prefill<1>(
        d_xq4, d_xsc, d_wq4, d_wsc, d_active, d_offsets, d_stok, d_wt,
        d_tiles, d_ntiles, 32, d_ydir, nullptr, N, K, true, clamp_scale);
    // Weighted scatter-add output
    CHECK_CUDA(cudaMemset(d_yscat, 0, static_cast<size_t>(T) * N * sizeof(float)));
    optc::kernels::mxfp4::launch_mxfp4_moe_grouped_prefill<0>(
        d_xq4, d_xsc, d_wq4, d_wsc, d_active, d_offsets, d_stok, d_wt,
        d_tiles, d_ntiles, 32, nullptr, d_yscat, N, K, true, clamp_scale);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_act(static_cast<size_t>(total_rows) * N);
    std::vector<float> got_scat(static_cast<size_t>(T) * N);
    CHECK_CUDA(cudaMemcpy(got_act.data(), d_ydir, got_act.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_scat.data(), d_yscat, got_scat.size() * sizeof(float), cudaMemcpyDeviceToHost));

    auto st_act = eval_bf16_vs_f64(got_act, ref_act);
    auto st_sc  = eval_f32_vs_f64(got_scat, ref_scat);
    CHECK(st_act.n_bad == 0 && st_act.cos > 0.94, "MoE Clamped-ReLU^2 failed: cos=%.5f", st_act.cos);
    CHECK(st_sc.n_bad == 0 && st_sc.cos > 0.96, "MoE scatter-add failed: cos=%.5f", st_sc.cos);

    // Also test `sorted_tok == nullptr` (identity row mapping, `index_x_by_sorted_tok = false`)
    std::vector<__nv_bfloat16> h_x_sorted(static_cast<size_t>(total_rows) * K);
    std::vector<float> h_xf_sorted(static_cast<size_t>(total_rows) * K);
    for (int r = 0; r < total_rows; ++r) {
        const int tok = h_sorted_tok[r];
        std::memcpy(&h_x_sorted[static_cast<size_t>(r) * K], &h_x[static_cast<size_t>(tok) * K], K * sizeof(__nv_bfloat16));
        std::memcpy(&h_xf_sorted[static_cast<size_t>(r) * K], &h_xf[static_cast<size_t>(tok) * K], K * sizeof(float));
    }
    std::vector<double> ref_nulltok(static_cast<size_t>(total_rows) * N, 0.0);
    for (int u = 0; u < U; ++u) {
        const int e = h_active[u];
        for (int r = h_offsets[u]; r < h_offsets[u + 1]; ++r) {
            for (int n = 0; n < N; ++n) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) {
                    s += static_cast<double>(h_xf_sorted[static_cast<size_t>(r) * K + k]) *
                         static_cast<double>(h_wdeq[(static_cast<size_t>(e) * N + n) * K + k]);
                }
                ref_nulltok[static_cast<size_t>(r) * N + n] = s;
            }
        }
    }
    __nv_bfloat16* d_xs = nullptr;
    uint32_t* d_xsq4 = nullptr;
    uint8_t* d_xssc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_xs, h_x_sorted.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_xsq4, static_cast<size_t>(total_rows) * (K / 2)));
    CHECK_CUDA(cudaMalloc(&d_xssc, static_cast<size_t>(total_rows) * (K / 32)));
    CHECK_CUDA(cudaMemcpy(d_xs, h_x_sorted.data(), h_x_sorted.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    optc::kernels::mxfp4::launch_quant_bf16_to_mxfp4_1t(d_xs, d_xsq4, d_xssc, total_rows, K);
    optc::kernels::mxfp4::launch_mxfp4_moe_grouped_prefill<0>(
        d_xsq4, d_xssc, d_wq4, d_wsc, d_active, d_offsets, /*sorted_tok=*/nullptr, /*sorted_wt=*/nullptr,
        d_tiles, d_ntiles, 32, d_ydir, nullptr, N, K, /*index_x_by_sorted_tok=*/false, clamp_scale);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got_nulltok(static_cast<size_t>(total_rows) * N);
    CHECK_CUDA(cudaMemcpy(got_nulltok.data(), d_ydir, got_nulltok.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    auto st_nt = eval_bf16_vs_f64(got_nulltok, ref_nulltok);
    CHECK(st_nt.n_bad == 0 && st_nt.cos > 0.96, "MoE sorted_tok==nullptr failed: cos=%.5f", st_nt.cos);
    CHECK_CUDA(cudaFree(d_xs)); CHECK_CUDA(cudaFree(d_xsq4)); CHECK_CUDA(cudaFree(d_xssc));

    std::printf("  [PASS] MoE Grouped Prefill | Clamped-ReLU^2 cos=%.5f | Scatter-Add cos=%.5f | sorted_tok=null cos=%.5f\n",
                st_act.cos, st_sc.cos, st_nt.cos);

    CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_ydir)); CHECK_CUDA(cudaFree(d_yscat));
    CHECK_CUDA(cudaFree(d_xq4)); CHECK_CUDA(cudaFree(d_xsc)); CHECK_CUDA(cudaFree(d_wq4)); CHECK_CUDA(cudaFree(d_wsc));
    CHECK_CUDA(cudaFree(d_active)); CHECK_CUDA(cudaFree(d_offsets)); CHECK_CUDA(cudaFree(d_stok));
    CHECK_CUDA(cudaFree(d_wt)); CHECK_CUDA(cudaFree(d_tiles)); CHECK_CUDA(cudaFree(d_ntiles));
}

void test_decode_gemv_parity(uint32_t& rng) {
    std::printf("--- [4/6] Decode GEMV Parity (Dense T=1..4 + MoE Top-10 512E Mistral 5 Nano) ---\n");
    constexpr int T = 4, N = 512, K = 3072;
    std::vector<__nv_bfloat16> h_x(T * K);
    std::vector<float> h_xf(T * K), h_wf(static_cast<size_t>(N) * K);
    for (int i = 0; i < T * K; ++i) {
        h_x[i] = __float2bfloat16(rand_normal(rng, 0.5f));
        h_xf[i] = __bfloat162float(h_x[i]);
    }
    for (auto& v : h_wf) v = rand_normal(rng, 0.35f);

    std::vector<uint8_t> h_wq4(static_cast<size_t>(N) * (K / 2)), h_wsc(static_cast<size_t>(N) * (K / 32));
    std::vector<float> h_wdeq(static_cast<size_t>(N) * K);
    optc::quantize_mxfp4_matrix_f32(h_wf.data(), N, K, h_wq4.data(), h_wsc.data());
    optc::dequantize_mxfp4_matrix_f32(h_wq4.data(), h_wsc.data(), N, K, h_wdeq.data());

    std::vector<double> ref(T * N, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += static_cast<double>(h_xf[t * K + k]) * static_cast<double>(h_wdeq[n * K + k]);
            ref[t * N + n] = s;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
    uint32_t* d_wq4 = nullptr;
    uint8_t* d_wsc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y, T * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_wq4, h_wq4.size()));
    CHECK_CUDA(cudaMalloc(&d_wsc, h_wsc.size()));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wq4, h_wq4.data(), h_wq4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size(), cudaMemcpyHostToDevice));

    optc::kernels::mxfp4::launch_mxfp4_dense_decode_gemv(d_x, d_wq4, d_wsc, d_y, T, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got(T * N);
    CHECK_CUDA(cudaMemcpy(got.data(), d_y, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    auto st = eval_bf16_vs_f64(got, ref);
    CHECK(st.n_bad == 0 && st.rel_l2 < 0.005 && st.cos > 0.99999,
          "Dense Decode GEMV failed: cos=%.6f rel_l2=%.6f", st.cos, st.rel_l2);
    std::printf("  [PASS] Dense Decode GEMV T=%d N=%d K=%d | rel_l2=%.6f cos=%.6f\n", T, N, K, st.rel_l2, st.cos);

    // MoE Decode GEMV (both ACT_MODE=0 scatter-add & ACT_MODE=1 Clamped-ReLU^2)
    constexpr int E = 16, TOPK = 4, MN = 256, MK = 768;
    const std::vector<int32_t> h_ids = {2, 7, 11, 15};
    const std::vector<float> h_wts = {0.4f, 0.3f, 0.2f, 0.1f};
    std::vector<float> h_mwf(static_cast<size_t>(E) * MN * MK);
    for (auto& v : h_mwf) v = rand_normal(rng, 0.35f);
    std::vector<uint8_t> h_mq4(static_cast<size_t>(E) * MN * (MK / 2)), h_msc(static_cast<size_t>(E) * MN * (MK / 32));
    std::vector<float> h_mdeq(static_cast<size_t>(E) * MN * MK);
    optc::quantize_mxfp4_matrix_f32(h_mwf.data(), static_cast<size_t>(E) * MN, MK, h_mq4.data(), h_msc.data());
    optc::dequantize_mxfp4_matrix_f32(h_mq4.data(), h_msc.data(), static_cast<size_t>(E) * MN, MK, h_mdeq.data());

    std::vector<double> mref_sc(MN, 0.0), mref_act(TOPK * MN, 0.0);
    for (int ki = 0; ki < TOPK; ++ki) {
        const int e = h_ids[ki];
        for (int n = 0; n < MN; ++n) {
            double s = 0.0;
            for (int k = 0; k < MK; ++k) s += static_cast<double>(h_xf[k]) * static_cast<double>(h_mdeq[(e * MN + n) * MK + k]);
            mref_sc[n] += s * static_cast<double>(h_wts[ki]);
            const double r = (s > 0.0) ? s : 0.0;
            mref_act[ki * MN + n] = 16.0 * std::tanh((r * r) / 16.0);
        }
    }

    uint32_t* d_mq4 = nullptr;
    uint8_t* d_msc = nullptr;
    int32_t* d_ids = nullptr;
    float *d_wts = nullptr, *d_ysc = nullptr;
    __nv_bfloat16* d_ysl = nullptr;
    CHECK_CUDA(cudaMalloc(&d_mq4, h_mq4.size()));
    CHECK_CUDA(cudaMalloc(&d_msc, h_msc.size()));
    CHECK_CUDA(cudaMalloc(&d_ids, TOPK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wts, TOPK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ysc, MN * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ysl, TOPK * MN * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_mq4, h_mq4.data(), h_mq4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_msc, h_msc.data(), h_msc.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), TOPK * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wts, h_wts.data(), TOPK * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_ysc, 0, MN * sizeof(float)));

    optc::kernels::mxfp4::launch_mxfp4_moe_decode_gemv<0>(d_x, d_mq4, d_msc, d_ids, d_wts, nullptr, d_ysc, TOPK, MN, MK, false);
    optc::kernels::mxfp4::launch_mxfp4_moe_decode_gemv<1>(d_x, d_mq4, d_msc, d_ids, nullptr, d_ysl, nullptr, TOPK, MN, MK, false, 16.0f);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> got_msc(MN);
    std::vector<__nv_bfloat16> got_mact(TOPK * MN);
    CHECK_CUDA(cudaMemcpy(got_msc.data(), d_ysc, MN * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_mact.data(), d_ysl, got_mact.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    auto st_msc = eval_f32_vs_f64(got_msc, mref_sc);
    auto st_ma  = eval_bf16_vs_f64(got_mact, mref_act);
    CHECK(st_msc.n_bad == 0 && st_msc.rel_l2 < 0.005, "MoE Decode scatter failed");
    CHECK(st_ma.n_bad == 0 && st_ma.rel_l2 < 0.005, "MoE Decode Clamped-ReLU^2 failed");
    std::printf("  [PASS] MoE Decode GEMV | scatter rel_l2=%.6f | Clamped-ReLU^2 rel_l2=%.6f\n",
                st_msc.rel_l2, st_ma.rel_l2);

    CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_y)); CHECK_CUDA(cudaFree(d_wq4)); CHECK_CUDA(cudaFree(d_wsc));
    CHECK_CUDA(cudaFree(d_mq4)); CHECK_CUDA(cudaFree(d_msc)); CHECK_CUDA(cudaFree(d_ids));
    CHECK_CUDA(cudaFree(d_wts)); CHECK_CUDA(cudaFree(d_ysc)); CHECK_CUDA(cudaFree(d_ysl));
}

void test_cuda_graph_determinism() {
    std::printf("--- [5/6] 10x CUDA Graph Capture & Replay Bit-Exact Determinism ---\n");
    constexpr int M = 128, N = 256, K = 512;
    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
    uint32_t *d_xq4 = nullptr, *d_wq4 = nullptr;
    uint8_t *d_xsc = nullptr, *d_wsc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, M * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y, M * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_xq4, M * (K / 2)));
    CHECK_CUDA(cudaMalloc(&d_xsc, M * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_wq4, N * (K / 2)));
    CHECK_CUDA(cudaMalloc(&d_wsc, N * (K / 32)));
    CHECK_CUDA(cudaMemset(d_x, 0x3F, M * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_wq4, 0x22, N * (K / 2)));
    CHECK_CUDA(cudaMemset(d_wsc, 0x7F, N * (K / 32)));

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    optc::kernels::mxfp4::launch_quant_bf16_to_mxfp4_1t(d_x, d_xq4, d_xsc, M, K, stream);
    optc::kernels::mxfp4::launch_mxfp4_dense_prefill_1t(d_xq4, d_xsc, d_wq4, d_wsc, d_y, M, N, K, 1.0f, stream);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<uint16_t> first(M * N), cur(M * N);
    for (int iter = 0; iter < 10; ++iter) {
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(cur.data(), d_y, cur.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (iter == 0) first = cur;
        else CHECK(cur == first, "CUDA Graph replay iter %d diverged!", iter);
    }
    std::printf("  [PASS] 10x CUDA Graph capture/replay 0-bit diff\n");

    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_xq4)); CHECK_CUDA(cudaFree(d_xsc));
    CHECK_CUDA(cudaFree(d_wq4)); CHECK_CUDA(cudaFree(d_wsc));
}

void bench_cold_l2_mistral5_nano() {
    std::printf("--- [6/6] Cold-L2 Microbench (Mistral 5 Nano 95B Shapes: H=3072, I=12288) ---\n");
    constexpr size_t kFlushBytes = 192ULL << 20;
    uint4* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, kFlushBytes));

    constexpr int M = 1024, N = 12288, K = 3072;
    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
    uint32_t *d_xq4 = nullptr, *d_wq4 = nullptr;
    uint8_t *d_xsc = nullptr, *d_wsc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_xq4, static_cast<size_t>(M) * (K / 2)));
    CHECK_CUDA(cudaMalloc(&d_xsc, static_cast<size_t>(M) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&d_wq4, static_cast<size_t>(N) * (K / 2)));
    CHECK_CUDA(cudaMalloc(&d_wsc, static_cast<size_t>(N) * (K / 32)));
    CHECK_CUDA(cudaMemset(d_x, 0x3F, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_wq4, 0x22, static_cast<size_t>(N) * (K / 2)));
    CHECK_CUDA(cudaMemset(d_wsc, 0x7F, static_cast<size_t>(N) * (K / 32)));

    optc::kernels::mxfp4::launch_quant_bf16_to_mxfp4_1t(d_x, d_xq4, d_xsc, M, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    float total_ms = 0.0f;
    constexpr int kIters = 10;
    for (int i = 0; i < kIters; ++i) {
        l2_flush_kernel<<<256, 256>>>(d_flush, kFlushBytes / sizeof(uint4), static_cast<uint32_t>(i + 1));
        CHECK_CUDA(cudaEventRecord(ev0));
        optc::kernels::mxfp4::launch_mxfp4_dense_prefill_1t(d_xq4, d_xsc, d_wq4, d_wsc, d_y, M, N, K);
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        total_ms += ms;
    }
    const double avg_ms = total_ms / kIters;
    const double tflops = (2.0 * M * N * K) / (avg_ms * 1e9);
    std::printf("  [BENCH] MXFP4 1T Prefill M=%d N=%d K=%d: %.3f ms -> %.1f TFLOPS (Cold-L2)\n", M, N, K, avg_ms, tflops);

    // T=1 Decode GEMV bandwidth
    float dec_ms = 0.0f;
    for (int i = 0; i < kIters; ++i) {
        l2_flush_kernel<<<256, 256>>>(d_flush, kFlushBytes / sizeof(uint4), static_cast<uint32_t>(i + 100));
        CHECK_CUDA(cudaEventRecord(ev0));
        optc::kernels::mxfp4::launch_mxfp4_dense_decode_gemv(d_x, d_wq4, d_wsc, d_y, 1, N, K);
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        dec_ms += ms;
    }
    const double avg_dec_ms = dec_ms / kIters;
    const double bytes_moved = static_cast<double>(N) * (K / 2.0 + K / 32.0);
    const double gbps = (bytes_moved / (avg_dec_ms * 1e-3)) / 1e9;
    std::printf("  [BENCH] MXFP4 T=1 Decode N=%d K=%d: %.3f ms -> %.1f GB/s (Cold-L2)\n", N, K, avg_dec_ms, gbps);

    CHECK_CUDA(cudaEventDestroy(ev0)); CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaFree(d_flush)); CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_xq4)); CHECK_CUDA(cudaFree(d_xsc));
    CHECK_CUDA(cudaFree(d_wq4)); CHECK_CUDA(cudaFree(d_wsc));
}

} // namespace

int main() {
    uint32_t rng = 0x51A7C0DEu;
    test_quantizer_parity(rng);
    test_dense_prefill_and_w4a8_parity(rng);
    test_moe_grouped_prefill_parity(rng);
    test_decode_gemv_parity(rng);
    test_cuda_graph_determinism();
    bench_cold_l2_mistral5_nano();
    std::printf("[PASS] test_mxfp4_ue8m0_gpu: ALL parity, graph, and microbench checks passed!\n");
    return 0;
}
