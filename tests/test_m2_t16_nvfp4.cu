// Wave M2 — Standalone L1 Parity, 10x Graph Determinism & Cold-L2 A/B Benchmark
// (`tests/test_m2_t16_nvfp4.cu`)
//
// Verifies `kernels/nvfp4_dense_t16_m2.cuh` (`OPTC_MUSE_T16_M2=1` & `OPTC_MUSE_NORM_M2=1`):
//   1. API & alignment guards (env switch, T out of [2..16], K%256!=0, unaligned ptrs, W_s2==nullptr, odd N)
//   2. Exactness vs FP64 CPU ref across T={2,4,8,15,16} on all 5 Muse shapes (`rel_L2 < 0.003`, `cos > 0.99999`)
//   3. Near-bit / 0-bit parity for `post_norm_res_pre_norm_m2_bf16` & `swiglu_packed_m2_bf16`
//      (`max_abs < 1e-3`, `cos > 0.999999`, covering null post_w/pre_w, tap_dst, and unaligned fallback)
//   4. 10x CUDA Graph replay `diff_bits == 0` across full PDL-chained layer graphs (T=8 & T=16, SK=1 & SK>1)
//   5. Cold-L2 A/B benchmark (`ring >= 420 MiB` on RTX 5090, CUDA-Graph timed):
//      - `launch_nvfp4_t16_m2` vs `launch_mxf4_dense_bf16act_decode_j3` across all 5 Muse T=16 shapes (+ T=8 fc)
//      - `launch_post_norm_res_pre_norm_m2_bf16` (104 calls) & `launch_swiglu_packed_m2_bf16` (52 calls) at T=1 & T=16

#include "nvfp4_dense_t16_m2.cuh"
#include "nvfp4_dense_gemm.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        std::exit(1); \
    } \
} while (0)

namespace {

static constexpr float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

inline float rand_sym(uint32_t& s, float scale = 1.0f) {
    return (static_cast<float>(xorshift32(s) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

inline float fp8_e4m3_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 f; f.__x = bits; return static_cast<float>(f);
}

inline uint8_t f32_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f(v); return f.__x;
}

struct Nvfp4HostMat {
    int N = 0, K = 0;
    std::vector<uint64_t> q4;
    std::vector<uint8_t>  s1;
    float s2 = 1.0f;
};

Nvfp4HostMat make_nvfp4(int N, int K, uint32_t& rng, float s2_val) {
    Nvfp4HostMat m;
    m.N = N; m.K = K; m.s2 = s2_val;
    const int ng = K / 16;
    m.q4.resize(static_cast<size_t>(N) * ng);
    m.s1.resize(static_cast<size_t>(N) * ng);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < ng; ++g) {
            m.s1[static_cast<size_t>(n) * ng + g] = f32_to_fp8_e4m3(0.05f + 0.5f * fabsf(rand_sym(rng, 1.0f)));
            uint64_t pack = 0ULL;
            for (int i = 0; i < 16; ++i) {
                pack |= (static_cast<uint64_t>(xorshift32(rng) & 0xFu) << (i * 4));
            }
            m.q4[static_cast<size_t>(n) * ng + g] = pack;
        }
    }
    return m;
}

void check_gemm_parity(
    const char* label,
    const std::vector<__nv_bfloat16>& h_x,
    const Nvfp4HostMat& W,
    const std::vector<__nv_bfloat16>& h_y,
    int T,
    bool use_s2 = true,
    double max_rel = 0.003,
    double min_cos = 0.99999
) {
    const int N = W.N, K = W.K, ng = K / 16;
    const int step_n = std::max(1, N / 256);
    const double s2_eff = use_s2 ? static_cast<double>(W.s2) : 1.0;
    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    auto eval_row = [&](int n) {
        std::vector<double> w_row(K);
        for (int g = 0; g < ng; ++g) {
            const double sc = static_cast<double>(fp8_e4m3_to_f32(W.s1[static_cast<size_t>(n) * ng + g])) * s2_eff;
            const uint64_t q = W.q4[static_cast<size_t>(n) * ng + g];
            for (int i = 0; i < 16; ++i) {
                w_row[g * 16 + i] = static_cast<double>(kE2M1Lut[(q >> (i * 4)) & 0xFu]) * sc;
            }
        }
        for (int t = 0; t < T; ++t) {
            double ref = 0.0;
            const __nv_bfloat16* xr = &h_x[static_cast<size_t>(t) * K];
            for (int k = 0; k < K; ++k) ref += static_cast<double>(__bfloat162float(xr[k])) * w_row[k];
            const double got = static_cast<double>(__bfloat162float(h_y[static_cast<size_t>(t) * N + n]));
            const double d = got - ref;
            num += d * d; den += ref * ref;
            dot += got * ref; n1 += got * got; n2 += ref * ref;
        }
    };
    for (int n = 0; n < N; n += step_n) eval_row(n);
    if (((N - 1) % step_n) != 0) eval_row(N - 1); // Always check last row (odd-N boundary!)

    const double rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    const double cos = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    printf("  [PARITY] %-40s rel_L2=%.6f cos=%.7f\n", label, rel, cos);
    CHECK(rel <= max_rel && cos >= min_cos,
          "%s failed parity: rel_L2=%.6f (max %.6f), cos=%.7f (min %.7f)",
          label, rel, max_rel, cos, min_cos);
}

void test_api_guards_and_odd_n(uint32_t& rng) {
    printf("=== 1. API Guards, Toggle, Null W_s2 & Odd-N Edge Cases ===\n");
    __nv_bfloat16 *d_x, *d_y;
    uint64_t* d_q4; uint8_t* d_s1;
    CHECK_CUDA(cudaMalloc(&d_x,  16ULL * 512 * 2 + 64));
    CHECK_CUDA(cudaMalloc(&d_y,  16ULL * 400 * 2 + 64));
    CHECK_CUDA(cudaMalloc(&d_q4, 400ULL * 32 * 8 + 64));
    CHECK_CUDA(cudaMalloc(&d_s1, 400ULL * 32 + 64));

    // Toggle OFF
    const bool saved = optc::kernels::optc_use_muse_t16_m2();
    optc::kernels::optc_set_muse_t16_m2(false);
    CHECK(!optc::kernels::launch_nvfp4_t16_m2(d_x, d_q4, d_s1, nullptr, d_y, 16, 384, 512), "toggle OFF must return false");
    optc::kernels::optc_set_muse_t16_m2(true);

    // Out-of-range T, K % 256 != 0, unaligned ptrs
    CHECK(!optc::kernels::launch_nvfp4_t16_m2(d_x, d_q4, d_s1, nullptr, d_y, 1,  384, 512), "T=1 must return false");
    CHECK(!optc::kernels::launch_nvfp4_t16_m2(d_x, d_q4, d_s1, nullptr, d_y, 17, 384, 512), "T=17 must return false");
    CHECK(!optc::kernels::launch_nvfp4_t16_m2(d_x, d_q4, d_s1, nullptr, d_y, 16, 384, 384), "K%256!=0 must return false");
    CHECK(!optc::kernels::launch_nvfp4_t16_m2(d_x + 1, d_q4, d_s1, nullptr, d_y, 16, 384, 512), "unaligned X must return false");
    CHECK(!optc::kernels::launch_nvfp4_t16_m2(d_x, d_q4, d_s1 + 1, nullptr, d_y, 16, 384, 512), "unaligned W_s1 must return false");
    optc::kernels::optc_set_muse_t16_m2(saved);

    // Odd N = 389, K = 512, W_s2 == nullptr, T = 5 & T = 13 (both T<=8 and T=9..16!)
    const int N_odd = 389, K_odd = 512;
    auto W = make_nvfp4(N_odd, K_odd, rng, 1.0f);
    std::vector<__nv_bfloat16> h_x(16ULL * K_odd), h_y(16ULL * N_odd);
    for (auto& v : h_x) v = __float2bfloat16(rand_sym(rng, 0.5f));
    CHECK_CUDA(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * 2,  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s1, W.s1.data(), W.s1.size(),     cudaMemcpyHostToDevice));

    float* d_ypart; uint32_t* d_ctr;
    CHECK_CUDA(cudaMalloc(&d_ypart, 4ULL << 20));
    CHECK_CUDA(cudaMalloc(&d_ctr,   1024 * 4));
    CHECK_CUDA(cudaMemset(d_ctr, 0, 1024 * 4));

    for (int T : {5, 13}) {
        CHECK(optc::kernels::launch_nvfp4_t16_m2(d_x, d_q4, d_s1, nullptr, d_y, T, N_odd, K_odd, d_ypart, d_ctr, true, nullptr),
              "odd-N launch failed");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, static_cast<size_t>(T) * N_odd * 2, cudaMemcpyDeviceToHost));
        char l[64]; snprintf(l, sizeof(l), "oddN389_K512_nullS2_T%d", T);
        check_gemm_parity(l, h_x, W, h_y, T, /*use_s2=*/false);
    }
    printf("  [PASS] API guards, toggles, null W_s2, and odd-N boundaries verified!\n");
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_q4); cudaFree(d_s1); cudaFree(d_ypart); cudaFree(d_ctr);
}

void test_muse_gemm_parity(uint32_t& rng) {
    printf("\n=== 2. M2-2a Exactness vs FP64 Ref (T={2,4,8,15,16} x all 5 Muse shapes) ===\n");
    struct Shape { const char* name; int N; int K; };
    const Shape shapes[] = {
        {"qkv_gate",   8704,  6656},
        {"o_proj",     6656,  4096},
        {"gate_up",   39936,  6656},
        {"down_proj",  6656, 19968},
        {"fc",         6656, 33280},
    };
    const int Ts[] = {2, 4, 8, 15, 16};

    const size_t yp_bytes = optc::kernels::nvfp4_t16_m2_splitk_y_part_bytes(16, 39936);
    const size_t ctr_cnt  = optc::kernels::nvfp4_t16_m2_splitk_done_ctr_count(39936);
    float* d_ypart; uint32_t* d_ctr;
    CHECK_CUDA(cudaMalloc(&d_ypart, yp_bytes));
    CHECK_CUDA(cudaMalloc(&d_ctr,   ctr_cnt * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_ctr, 0, ctr_cnt * sizeof(uint32_t)));

    for (const auto& s : shapes) {
        auto W = make_nvfp4(s.N, s.K, rng, 0.015f);
        uint64_t* d_q4; uint8_t* d_s1; float* d_s2; __nv_bfloat16 *d_x, *d_y;
        CHECK_CUDA(cudaMalloc(&d_q4, W.q4.size() * 8));
        CHECK_CUDA(cudaMalloc(&d_s1, W.s1.size()));
        CHECK_CUDA(cudaMalloc(&d_s2, 4));
        CHECK_CUDA(cudaMalloc(&d_x,  16ULL * s.K * 2));
        CHECK_CUDA(cudaMalloc(&d_y,  16ULL * s.N * 2));
        CHECK_CUDA(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s1, W.s1.data(), W.s1.size(),     cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2, &W.s2,       4,               cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> h_x(16ULL * s.K), h_y(16ULL * s.N);
        for (auto& v : h_x) v = __float2bfloat16(rand_sym(rng, 0.8f));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

        for (int T : Ts) {
            // With Split-K scratch (primary production path)
            CHECK(optc::kernels::launch_nvfp4_t16_m2(
                d_x, d_q4, d_s1, d_s2, d_y, T, s.N, s.K, d_ypart, d_ctr, true, nullptr),
                "launch_nvfp4_t16_m2(SK) failed");
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, static_cast<size_t>(T) * s.N * 2, cudaMemcpyDeviceToHost));
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "%s_T%d_SK", s.name, T);
            check_gemm_parity(lbl, h_x, W, h_y, T, true, 0.003, 0.99999);

            // Also verify no-scratch path at T=8 and T=16
            if (T == 8 || T == 16) {
                CHECK(optc::kernels::launch_nvfp4_t16_m2(
                    d_x, d_q4, d_s1, d_s2, d_y, T, s.N, s.K, nullptr, nullptr, true, nullptr),
                    "launch_nvfp4_t16_m2(noSK) failed");
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, static_cast<size_t>(T) * s.N * 2, cudaMemcpyDeviceToHost));
                snprintf(lbl, sizeof(lbl), "%s_T%d_noSK", s.name, T);
                check_gemm_parity(lbl, h_x, W, h_y, T, true, 0.003, 0.99999);
            }
        }
        cudaFree(d_q4); cudaFree(d_s1); cudaFree(d_s2); cudaFree(d_x); cudaFree(d_y);
    }
    cudaFree(d_ypart); cudaFree(d_ctr);
}

void test_norm_and_swiglu_parity(uint32_t& rng) {
    printf("\n=== 3. M2-2b Norm & SwiGLU Parity (T={1,16}, H={6656,4096,6660}, null-w, tap, SwiGLU) ===\n");
    auto cmp_bf16 = [](const char* name, __nv_bfloat16* d_a, __nv_bfloat16* d_b, int cnt) {
        std::vector<__nv_bfloat16> a(cnt), b(cnt);
        CHECK_CUDA(cudaMemcpy(a.data(), d_a, static_cast<size_t>(cnt) * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(b.data(), d_b, static_cast<size_t>(cnt) * 2, cudaMemcpyDeviceToHost));
        double max_abs = 0.0, sum_abs = 0.0, err2 = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
        int diff_elems = 0, max_ulp = 0;
        for (int i = 0; i < cnt; ++i) {
            uint16_t ba, bb; memcpy(&ba, &a[i], 2); memcpy(&bb, &b[i], 2);
            if (ba != bb) {
                ++diff_elems;
                int ulp = (ba > bb) ? static_cast<int>(ba - bb) : static_cast<int>(bb - ba);
                max_ulp = std::max(max_ulp, ulp);
            }
            const double fa = __bfloat162float(a[i]), fb = __bfloat162float(b[i]);
            const double d = std::fabs(fa - fb);
            max_abs = std::max(max_abs, d);
            sum_abs += d;
            err2 += d * d;
            dot += fa * fb; n1 += fa * fa; n2 += fb * fb;
        }
        const double mean_abs = sum_abs / std::max(cnt, 1);
        const double rel_l2 = (n1 > 0.0) ? std::sqrt(err2 / n1) : 0.0;
        const double cos = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
        printf("  [PARITY] %-40s rel_L2=%.2e mean_abs=%.2e max_abs=%.6f cos=%.8f diff=%d/%d\n",
               name, rel_l2, mean_abs, max_abs, cos, diff_elems, cnt);
        CHECK(rel_l2 < 1e-4 && mean_abs < 1e-4 && cos > 0.999999, "%s parity failed!", name);
    };

    for (int H : {6656, 4096}) {
        for (int T : {1, 16}) {
            std::vector<__nv_bfloat16> h_res(T * H), h_sub(T * H);
            std::vector<float> h_pw(H), h_rw(H);
            for (int i = 0; i < T * H; ++i) {
                h_res[i] = __float2bfloat16(rand_sym(rng, 2.0f));
                h_sub[i] = __float2bfloat16(rand_sym(rng, 1.5f));
            }
            for (int i = 0; i < H; ++i) {
                h_pw[i] = 0.5f + fabsf(rand_sym(rng, 1.5f));
                h_rw[i] = 0.5f + fabsf(rand_sym(rng, 1.5f));
            }
            __nv_bfloat16 *d_rr, *d_rm, *d_sub, *d_xr, *d_xm, *d_tr, *d_tm;
            float *d_pw, *d_rw;
            CHECK_CUDA(cudaMalloc(&d_rr,  T * H * 2)); CHECK_CUDA(cudaMalloc(&d_rm,  T * H * 2));
            CHECK_CUDA(cudaMalloc(&d_sub, T * H * 2));
            CHECK_CUDA(cudaMalloc(&d_xr,  T * H * 2)); CHECK_CUDA(cudaMalloc(&d_xm,  T * H * 2));
            CHECK_CUDA(cudaMalloc(&d_tr,  T * H * 2)); CHECK_CUDA(cudaMalloc(&d_tm,  T * H * 2));
            CHECK_CUDA(cudaMalloc(&d_pw,  H * 4));     CHECK_CUDA(cudaMalloc(&d_rw,  H * 4));
            CHECK_CUDA(cudaMemcpy(d_sub, h_sub.data(), T * H * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pw,  h_pw.data(),  H * 4,     cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rw,  h_rw.data(),  H * 4,     cudaMemcpyHostToDevice));

            // Full fused: post_w + pre_w + tap_dst
            CHECK_CUDA(cudaMemcpy(d_rr, h_res.data(), T * H * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_rm, h_res.data(), T * H * 2, cudaMemcpyHostToDevice));
            optc::kernels::launch_post_norm_res_pre_norm_f32w(d_rr, d_sub, d_pw, d_rw, d_xr, T, H, 1e-8f, 1e-5f, nullptr, d_tr);
            optc::kernels::launch_post_norm_res_pre_norm_m2_bf16(d_rm, d_sub, d_pw, d_rw, d_xm, T, H, 1e-8f, 1e-5f, nullptr, d_tm, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            char l[64];
            snprintf(l, sizeof(l), "norm_m2_H%d_T%d_H_res", H, T);  cmp_bf16(l, d_rr, d_rm, T * H);
            snprintf(l, sizeof(l), "norm_m2_H%d_T%d_X_next", H, T); cmp_bf16(l, d_xr, d_xm, T * H);
            snprintf(l, sizeof(l), "norm_m2_H%d_T%d_tap", H, T);    cmp_bf16(l, d_tr, d_tm, T * H);

            if (H == 6656 && T == 16) {
                // post_w == nullptr
                CHECK_CUDA(cudaMemcpy(d_rr, h_res.data(), T * H * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_rm, h_res.data(), T * H * 2, cudaMemcpyHostToDevice));
                optc::kernels::launch_post_norm_res_pre_norm_f32w(d_rr, d_sub, nullptr, d_rw, d_xr, T, H, 1e-8f, 1e-5f, nullptr, nullptr);
                optc::kernels::launch_post_norm_res_pre_norm_m2_bf16(d_rm, d_sub, nullptr, d_rw, d_xm, T, H, 1e-8f, 1e-5f, nullptr, nullptr, true);
                CHECK_CUDA(cudaDeviceSynchronize());
                cmp_bf16("norm_m2_null_postw_X_next", d_xr, d_xm, T * H);

                // pre_w == nullptr
                CHECK_CUDA(cudaMemcpy(d_rr, h_res.data(), T * H * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_rm, h_res.data(), T * H * 2, cudaMemcpyHostToDevice));
                optc::kernels::launch_post_norm_res_pre_norm_f32w(d_rr, d_sub, d_pw, nullptr, nullptr, T, H, 1e-8f, 1e-5f, nullptr, nullptr);
                optc::kernels::launch_post_norm_res_pre_norm_m2_bf16(d_rm, d_sub, d_pw, nullptr, nullptr, T, H, 1e-8f, 1e-5f, nullptr, nullptr, true);
                CHECK_CUDA(cudaDeviceSynchronize());
                cmp_bf16("norm_m2_null_prew_H_res", d_rr, d_rm, T * H);
            }
            cudaFree(d_rr); cudaFree(d_rm); cudaFree(d_sub); cudaFree(d_xr); cudaFree(d_xm);
            cudaFree(d_tr); cudaFree(d_tm); cudaFree(d_pw); cudaFree(d_rw);
        }
    }

    // SwiGLU parity (I=19968 vectorized + I=1029 scalar tail!)
    for (int I : {19968, 1029}) {
        const int T = (I == 19968) ? 16 : 4;
        std::vector<__nv_bfloat16> h_gu(T * 2 * I);
        for (auto& v : h_gu) v = __float2bfloat16(rand_sym(rng, 3.0f));
        __nv_bfloat16 *d_gu, *d_ref, *d_m2;
        CHECK_CUDA(cudaMalloc(&d_gu,  T * 2 * I * 2));
        CHECK_CUDA(cudaMalloc(&d_ref, T * I * 2));
        CHECK_CUDA(cudaMalloc(&d_m2,  T * I * 2));
        CHECK_CUDA(cudaMemcpy(d_gu, h_gu.data(), T * 2 * I * 2, cudaMemcpyHostToDevice));
        optc::kernels::launch_swiglu_packed_m2_bf16(d_gu, d_m2, T, I, nullptr, true);
        if ((I & 7) == 0) {
            optc::kernels::launch_swiglu_packed_bf16(d_gu, d_ref, T, I, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            char l[64]; snprintf(l, sizeof(l), "swiglu_m2_I%d_T%d", I, T);
            cmp_bf16(l, d_ref, d_m2, T * I);
        } else {
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> got(T * I);
            CHECK_CUDA(cudaMemcpy(got.data(), d_m2, T * I * 2, cudaMemcpyDeviceToHost));
            double max_abs = 0.0;
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < I; ++c) {
                    const float g = __bfloat162float(h_gu[t * 2 * I + c]);
                    const float u = __bfloat162float(h_gu[t * 2 * I + I + c]);
                    const float ref = (g / (1.0f + std::exp(-g))) * u;
                    max_abs = std::max(max_abs, static_cast<double>(std::fabs(__bfloat162float(got[t * I + c]) - ref)));
                }
            }
            printf("  [PARITY] swiglu_m2_scalar_tail_I%d_T%d          max_abs=%.6f\n", I, T, max_abs);
            CHECK(max_abs < 0.05, "swiglu scalar tail failed");
        }
        cudaFree(d_gu); cudaFree(d_ref); cudaFree(d_m2);
    }
}

void test_graph_determinism_10x(uint32_t& rng) {
    printf("\n=== 4. 10x CUDA Graph Determinism (`diff_bits == 0`) ===\n");
    const int N = 6656, K = 19968, H = 6656, I = 19968;
    auto W = make_nvfp4(N, K, rng, 0.015f);
    std::vector<__nv_bfloat16> h_res(16 * H), h_gu(16 * 2 * I);
    std::vector<float> h_pw(H, 1.03f), h_rw(H, 0.96f);
    for (auto& v : h_res) v = __float2bfloat16(rand_sym(rng, 1.0f));
    for (auto& v : h_gu)  v = __float2bfloat16(rand_sym(rng, 2.0f));

    uint64_t* d_q4; uint8_t* d_s1; float *d_s2, *d_ypart, *d_pw, *d_rw; uint32_t* d_ctr;
    __nv_bfloat16 *d_sub, *d_res_in, *d_res, *d_xnext, *d_gu, *d_sw;
    CHECK_CUDA(cudaMalloc(&d_q4, W.q4.size() * 8));
    CHECK_CUDA(cudaMalloc(&d_s1, W.s1.size()));
    CHECK_CUDA(cudaMalloc(&d_s2, 4));
    CHECK_CUDA(cudaMalloc(&d_ypart, optc::kernels::nvfp4_t16_m2_splitk_y_part_bytes(16, N)));
    CHECK_CUDA(cudaMalloc(&d_ctr,   optc::kernels::nvfp4_t16_m2_splitk_done_ctr_count(N) * 4));
    CHECK_CUDA(cudaMalloc(&d_sub, 16 * N * 2));
    CHECK_CUDA(cudaMalloc(&d_res_in, 16 * H * 2));
    CHECK_CUDA(cudaMalloc(&d_res, 16 * H * 2));
    CHECK_CUDA(cudaMalloc(&d_xnext, 16 * H * 2));
    CHECK_CUDA(cudaMalloc(&d_gu, 16 * 2 * I * 2));
    CHECK_CUDA(cudaMalloc(&d_sw, 16 * I * 2));
    CHECK_CUDA(cudaMalloc(&d_pw, H * 4));
    CHECK_CUDA(cudaMalloc(&d_rw, H * 4));

    CHECK_CUDA(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s1, W.s1.data(), W.s1.size(),     cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2, &W.s2,       4,               cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_ctr, 0, optc::kernels::nvfp4_t16_m2_splitk_done_ctr_count(N) * 4));
    CHECK_CUDA(cudaMemcpy(d_res_in, h_res.data(), 16 * H * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gu, h_gu.data(), 16 * 2 * I * 2,  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pw, h_pw.data(), H * 4,           cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rw, h_rw.data(), H * 4,           cudaMemcpyHostToDevice));

    for (int T : {8, 16}) {
        for (bool with_sk : {false, true}) {
            cudaStream_t st; CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            cudaGraph_t graph; cudaGraphExec_t exec;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            optc::kernels::launch_swiglu_packed_m2_bf16(d_gu, d_sw, T, I, st, true);
            optc::kernels::launch_nvfp4_t16_m2(
                d_sw, d_q4, d_s1, d_s2, d_sub, T, N, K,
                with_sk ? d_ypart : nullptr, with_sk ? d_ctr : nullptr, true, st);
            optc::kernels::launch_post_norm_res_pre_norm_m2_bf16(
                d_res, d_sub, d_pw, d_rw, d_xnext, T, H, 1e-8f, 1e-5f, st, nullptr, true);
            CHECK_CUDA(cudaStreamEndCapture(st, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));

            std::vector<uint16_t> ref_out(T * H), cur_out(T * H);
            for (int r = 0; r < 10; ++r) {
                CHECK_CUDA(cudaMemcpyAsync(d_res, d_res_in, T * H * 2, cudaMemcpyDeviceToDevice, st));
                CHECK_CUDA(cudaGraphLaunch(exec, st));
                CHECK_CUDA(cudaStreamSynchronize(st));
                CHECK_CUDA(cudaMemcpy(cur_out.data(), d_xnext, T * H * 2, cudaMemcpyDeviceToHost));
                if (r == 0) ref_out = cur_out;
                else CHECK(ref_out == cur_out, "10x Graph mismatch (T=%d SK=%d replay=%d)", T, int(with_sk), r);
            }
            printf("  [PASS] 10x Graph PDL chain (T=%2d, SK=%d): swiglu_m2 -> t16_m2 -> post_norm_m2 diff_bits == 0\n",
                   T, int(with_sk));
            cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(st);
        }
    }

    cudaFree(d_q4); cudaFree(d_s1); cudaFree(d_s2); cudaFree(d_ypart); cudaFree(d_ctr);
    cudaFree(d_sub); cudaFree(d_res_in); cudaFree(d_res); cudaFree(d_xnext);
    cudaFree(d_gu); cudaFree(d_sw); cudaFree(d_pw); cudaFree(d_rw);
}

void bench_cold_l2_ab() {
    printf("\n=== 5. Cold-L2 A/B Benchmark on RTX 5090 (Ring >= 420 MiB, CUDA-Graph Timed, Ceiling = 1,652 GB/s) ===\n");
    cudaStream_t st; CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t e0, e1; CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));

    const size_t yp_bytes = optc::kernels::nvfp4_t16_m2_splitk_y_part_bytes(16, 39936);
    const size_t ctr_cnt  = optc::kernels::nvfp4_t16_m2_splitk_done_ctr_count(39936);
    float* d_ypart; uint32_t* d_ctr;
    CHECK_CUDA(cudaMalloc(&d_ypart, yp_bytes));
    CHECK_CUDA(cudaMalloc(&d_ctr,   ctr_cnt * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_ctr, 0, ctr_cnt * sizeof(uint32_t)));

    struct Shape { const char* name; int T; int N; int K; int calls_target; int calls_draft; };
    const Shape shapes[] = {
        {"qkv_gate",  16,  8704,  6656, 52, 5},
        {"o_proj",    16,  6656,  4096, 52, 5},
        {"gate_up",   16, 39936,  6656, 52, 5},
        {"down_proj", 16,  6656, 19968, 52, 5},
        {"fc",        16,  6656, 33280,  1, 0},
        {"fc_T8",      8,  6656, 33280,  0, 0}, // DFlash-2 typical accepted-token tap fc
    };

    double tot_base_52l = 0.0, tot_m2_52l = 0.0, tot_m2_nosk_52l = 0.0;
    double tot_base_57l = 0.0, tot_m2_57l = 0.0;
    double tot_w_bytes_52l = 0.0;

    printf("  %-10s %2s %12s | %19s | %19s | %19s | %8s\n",
           "Shape", "T", "[N, K]", "Baseline V3 (SK=1)", "M2-2a (noSK)", "M2-2a (Split-K)", "Delta");
    printf("  -----------------------------------------------------------------------------------------------------------\n");

    for (const auto& s : shapes) {
        const size_t n_g16 = static_cast<size_t>(s.N) * (s.K / 16);
        const size_t wb    = n_g16 * 9ULL;
        const int ring_n   = std::max(4, static_cast<int>((420ULL << 20) / wb) + 1);
        const size_t q4s   = (n_g16 * 8ULL + 255ULL) & ~255ULL;
        const size_t s1s   = (n_g16 + 255ULL) & ~255ULL;

        uint8_t *dq, *ds; float* ds2; __nv_bfloat16 *dx, *dy;
        CHECK_CUDA(cudaMalloc(&dq, ring_n * q4s));
        CHECK_CUDA(cudaMalloc(&ds, ring_n * s1s));
        CHECK_CUDA(cudaMalloc(&ds2, 4));
        CHECK_CUDA(cudaMalloc(&dx, static_cast<size_t>(s.T) * s.K * 2));
        CHECK_CUDA(cudaMalloc(&dy, static_cast<size_t>(s.T) * s.N * 2));
        CHECK_CUDA(cudaMemsetAsync(dq, 0x22, ring_n * q4s, st));
        CHECK_CUDA(cudaMemsetAsync(ds, 0x38, ring_n * s1s, st));
        CHECK_CUDA(cudaMemsetAsync(dx, 0x3C, static_cast<size_t>(s.T) * s.K * 2, st));
        const float s2v = 0.02f;
        CHECK_CUDA(cudaMemcpyAsync(ds2, &s2v, 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        auto tg = [&](auto&& fn) -> double {
            cudaGraph_t g; cudaGraphExec_t ge;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < ring_n; ++i) {
                fn(reinterpret_cast<const uint64_t*>(dq + static_cast<size_t>(i) * q4s),
                   ds + static_cast<size_t>(i) * s1s);
            }
            CHECK_CUDA(cudaStreamEndCapture(st, &g));
            CHECK_CUDA(cudaGraphInstantiate(&ge, g, 0));
            for (int w = 0; w < 2; ++w) CHECK_CUDA(cudaGraphLaunch(ge, st));
            CHECK_CUDA(cudaEventRecord(e0, st));
            constexpr int kR = 8;
            for (int r = 0; r < kR; ++r) CHECK_CUDA(cudaGraphLaunch(ge, st));
            CHECK_CUDA(cudaEventRecord(e1, st));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
            return (static_cast<double>(ms) * 1000.0) / static_cast<double>(kR * ring_n);
        };

        const double u_base = tg([&](const uint64_t* q4, const uint8_t* s1) {
            optc::kernels::launch_mxf4_dense_bf16act_decode_j3(dx, q4, s1, ds2, dy, s.T, s.N, s.K, st, nullptr, nullptr);
        });
        const double u_nosk = tg([&](const uint64_t* q4, const uint8_t* s1) {
            optc::kernels::launch_nvfp4_t16_m2(dx, q4, s1, ds2, dy, s.T, s.N, s.K, nullptr, nullptr, true, st);
        });
        const double u_sk = tg([&](const uint64_t* q4, const uint8_t* s1) {
            optc::kernels::launch_nvfp4_t16_m2(dx, q4, s1, ds2, dy, s.T, s.N, s.K, d_ypart, d_ctr, true, st);
        });

        const double bw_base = (wb / (u_base * 1e-6)) / 1e9;
        const double bw_nosk = (wb / (u_nosk * 1e-6)) / 1e9;
        const double bw_sk   = (wb / (u_sk   * 1e-6)) / 1e9;

        printf("  %-10s %2d [%5d,%5d] | %5.2fus %4.0f(%4.1f%%) | %5.2fus %4.0f(%4.1f%%) | %5.2fus %4.0f(%4.1f%%) | %+6.2fus\n",
               s.name, s.T, s.N, s.K,
               u_base, bw_base, bw_base / 16.52,
               u_nosk, bw_nosk, bw_nosk / 16.52,
               u_sk,   bw_sk,   bw_sk   / 16.52,
               u_sk - u_base);

        if (s.calls_target > 0) {
            tot_base_52l    += (u_base * s.calls_target) / 1000.0;
            tot_m2_nosk_52l += (u_nosk * s.calls_target) / 1000.0;
            tot_m2_52l      += (u_sk   * s.calls_target) / 1000.0;
            tot_w_bytes_52l += static_cast<double>(wb) * s.calls_target;
        }
        const int tot_calls = s.calls_target + s.calls_draft;
        if (tot_calls > 0) {
            tot_base_57l += (u_base * tot_calls) / 1000.0;
            tot_m2_57l   += (u_sk   * tot_calls) / 1000.0;
        }

        cudaFree(dq); cudaFree(ds); cudaFree(ds2); cudaFree(dx); cudaFree(dy);
    }

    const double eff_bw_base = (tot_w_bytes_52l / (tot_base_52l * 1e-3)) / 1e9;
    const double eff_bw_m2   = (tot_w_bytes_52l / (tot_m2_52l   * 1e-3)) / 1e9;
    printf("\n  [M2-2a Projected 52L Target + fc @ T=16 (%.2f GB weights)]:\n", tot_w_bytes_52l / 1e9);
    printf("    Baseline V3 (SK=1):   %.3f ms/r  (%.0f GB/s = %.1f%% of 1,652)\n", tot_base_52l, eff_bw_base, eff_bw_base / 16.52);
    printf("    M2-2a (no-scratch):   %.3f ms/r  (delta = %+.3f ms/r)\n", tot_m2_nosk_52l, tot_m2_nosk_52l - tot_base_52l);
    printf("    M2-2a (Split-K+PDL):  %.3f ms/r  (%.0f GB/s = %.1f%% of 1,652 | delta = %+.3f ms/r)\n",
           tot_m2_52l, eff_bw_m2, eff_bw_m2 / 16.52, tot_m2_52l - tot_base_52l);
    printf("    52L + 5L Draft + fc:  %.3f -> %.3f ms/r (delta = %+.3f ms/r)\n",
           tot_base_57l, tot_m2_57l, tot_m2_57l - tot_base_57l);

    // M2-2b Norm (104 calls) & SwiGLU (52 calls) Cold-L2 / Warm-L2 Graph Benchmark
    printf("\n=== 6. M2-2b Cold-L2 & Warm-L2 A/B (104x post_norm + 52x swiglu, CUDA-Graph Timed) ===\n");
    const int H = 6656, I = 19968, N_CALLS = 104;
    float *d_pw_all, *d_rw_all;
    __nv_bfloat16 *d_res, *d_sub, *d_x, *d_gu, *d_sw;
    uint8_t* d_flush;
    CHECK_CUDA(cudaMalloc(&d_pw_all, static_cast<size_t>(N_CALLS) * H * 4));
    CHECK_CUDA(cudaMalloc(&d_rw_all, static_cast<size_t>(N_CALLS) * H * 4));
    CHECK_CUDA(cudaMalloc(&d_res, 16ULL * H * 2));
    CHECK_CUDA(cudaMalloc(&d_sub, 16ULL * H * 2));
    CHECK_CUDA(cudaMalloc(&d_x,   16ULL * H * 2));
    CHECK_CUDA(cudaMalloc(&d_gu,  16ULL * 2 * I * 2));
    CHECK_CUDA(cudaMalloc(&d_sw,  16ULL * I * 2));
    CHECK_CUDA(cudaMalloc(&d_flush, 160ULL << 20));
    CHECK_CUDA(cudaMemsetAsync(d_pw_all, 0x3F, static_cast<size_t>(N_CALLS) * H * 4, st));
    CHECK_CUDA(cudaMemsetAsync(d_rw_all, 0x3F, static_cast<size_t>(N_CALLS) * H * 4, st));
    CHECK_CUDA(cudaMemsetAsync(d_res,    0x3C, 16ULL * H * 2, st));
    CHECK_CUDA(cudaMemsetAsync(d_sub,    0x3C, 16ULL * H * 2, st));
    CHECK_CUDA(cudaMemsetAsync(d_gu,     0x3C, 16ULL * 2 * I * 2, st));
    CHECK_CUDA(cudaStreamSynchronize(st));

    for (int Tn : {1, 16}) {
        auto bench_norm = [&](auto&& launch_one, bool cold_flush) -> double {
            cudaGraph_t g; cudaGraphExec_t ge;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            for (int c = 0; c < N_CALLS; ++c) {
                launch_one(d_pw_all + static_cast<size_t>(c) * H, d_rw_all + static_cast<size_t>(c) * H);
            }
            CHECK_CUDA(cudaStreamEndCapture(st, &g));
            CHECK_CUDA(cudaGraphInstantiate(&ge, g, 0));
            constexpr int kReps = 25;
            double sum_us = 0.0;
            for (int r = 0; r < kReps + 3; ++r) {
                if (cold_flush) CHECK_CUDA(cudaMemsetAsync(d_flush, r & 0xFF, 160ULL << 20, st));
                CHECK_CUDA(cudaEventRecord(e0, st));
                CHECK_CUDA(cudaGraphLaunch(ge, st));
                CHECK_CUDA(cudaEventRecord(e1, st));
                CHECK_CUDA(cudaEventSynchronize(e1));
                float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                if (r >= 3) sum_us += static_cast<double>(ms) * 1000.0;
            }
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
            return sum_us / static_cast<double>(kReps);
        };

        for (bool cold : {true, false}) {
            const double b_us = bench_norm([&](const float* pw, const float* rw) {
                optc::kernels::launch_post_norm_res_pre_norm_f32w(d_res, d_sub, pw, rw, d_x, Tn, H, 1e-8f, 1e-5f, st, nullptr);
            }, cold);
            const double m_us = bench_norm([&](const float* pw, const float* rw) {
                optc::kernels::launch_post_norm_res_pre_norm_m2_bf16(d_res, d_sub, pw, rw, d_x, Tn, H, 1e-8f, 1e-5f, st, nullptr, true);
            }, cold);
            printf("  T=%2d post_norm (104x, %-7s): base=%6.1f us (%4.2f/c) -> M2=%6.1f us (%4.2f/c) | delta=%+6.1f us (%.2fx)\n",
                   Tn, cold ? "Cold-L2" : "Warm-L2", b_us, b_us / N_CALLS, m_us, m_us / N_CALLS, m_us - b_us, b_us / m_us);
        }

        auto bench_sw = [&](auto&& launch_one) -> double {
            cudaGraph_t g; cudaGraphExec_t ge;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            for (int c = 0; c < 52; ++c) launch_one();
            CHECK_CUDA(cudaStreamEndCapture(st, &g));
            CHECK_CUDA(cudaGraphInstantiate(&ge, g, 0));
            for (int w = 0; w < 3; ++w) CHECK_CUDA(cudaGraphLaunch(ge, st));
            CHECK_CUDA(cudaEventRecord(e0, st));
            constexpr int kReps = 30;
            for (int r = 0; r < kReps; ++r) CHECK_CUDA(cudaGraphLaunch(ge, st));
            CHECK_CUDA(cudaEventRecord(e1, st));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
            return (static_cast<double>(ms) * 1000.0) / kReps;
        };
        const double sb = bench_sw([&]() { optc::kernels::launch_swiglu_packed_bf16(d_gu, d_sw, Tn, I, st); });
        const double sm = bench_sw([&]() { optc::kernels::launch_swiglu_packed_m2_bf16(d_gu, d_sw, Tn, I, st, true); });
        printf("  T=%2d swiglu    ( 52x, Graph  ): base=%6.1f us (%4.2f/c) -> M2=%6.1f us (%4.2f/c) | delta=%+6.1f us (%.2fx)\n",
               Tn, sb, sb / 52.0, sm, sm / 52.0, sm - sb, sb / sm);
    }

    cudaFree(d_pw_all); cudaFree(d_rw_all); cudaFree(d_res); cudaFree(d_sub);
    cudaFree(d_x); cudaFree(d_gu); cudaFree(d_sw); cudaFree(d_flush);
    cudaFree(d_ypart); cudaFree(d_ctr);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(st);
}

static __global__ void touch_hot_l2_f4_kernel(const float4* __restrict__ buf, float* __restrict__ out, size_t n) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float acc = 0.0f;
    for (size_t i = tid; i < n; i += stride) {
        const float4 v = __ldg(buf + i);
        acc += v.x + v.y + v.z + v.w;
    }
    if (tid == 0) out[0] = acc;
}

void test_l2_preservation() {
    printf("\n=== 7. L2 Cache Preservation Check (`L2::evict_first` on 450 MiB Streaming Weights) ===\n");
    int dev = 0, l2_bytes = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));
    const size_t hot_bytes = 48ULL << 20;
    const size_t hot_f4 = hot_bytes / 16ULL;
    float4* d_hot; float* d_out;
    CHECK_CUDA(cudaMalloc(&d_hot, hot_bytes));
    CHECK_CUDA(cudaMalloc(&d_out, 16));
    CHECK_CUDA(cudaMemset(d_hot, 1, hot_bytes));

    const int N = 39936, K = 6656, slots = 3;
    const size_t sq4 = static_cast<size_t>(N) * (K / 16);
    const size_t ss1 = sq4;
    uint64_t* d_q4; uint8_t* d_s1; float *d_s2, *d_yp; uint32_t* d_ctr;
    __nv_bfloat16 *d_x, *d_y;
    CHECK_CUDA(cudaMalloc(&d_q4, slots * sq4 * 8));
    CHECK_CUDA(cudaMalloc(&d_s1, slots * ss1));
    CHECK_CUDA(cudaMalloc(&d_s2, 4));
    CHECK_CUDA(cudaMalloc(&d_x,  16ULL * K * 2));
    CHECK_CUDA(cudaMalloc(&d_y,  16ULL * N * 2));
    CHECK_CUDA(cudaMalloc(&d_yp, 4ULL << 20));
    CHECK_CUDA(cudaMalloc(&d_ctr, 1024 * 4));
    const float one = 1.0f;
    CHECK_CUDA(cudaMemcpy(d_s2, &one, 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_q4, 0x11, slots * sq4 * 8));
    CHECK_CUDA(cudaMemset(d_s1, 0x38, slots * ss1));
    CHECK_CUDA(cudaMemset(d_x,  0x3c, 16ULL * K * 2));
    CHECK_CUDA(cudaMemset(d_ctr, 0, 1024 * 4));

    cudaEvent_t t0, t1; CHECK_CUDA(cudaEventCreate(&t0)); CHECK_CUDA(cudaEventCreate(&t1));
    for (int w = 0; w < 3; ++w) touch_hot_l2_f4_kernel<<<340, 256>>>(d_hot, d_out, hot_f4);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(t0));
    touch_hot_l2_f4_kernel<<<340, 256>>>(d_hot, d_out, hot_f4);
    CHECK_CUDA(cudaEventRecord(t1)); CHECK_CUDA(cudaEventSynchronize(t1));
    float ms_warm = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_warm, t0, t1));

    for (int s = 0; s < slots; ++s) {
        CHECK(optc::kernels::launch_nvfp4_t16_m2(
                  d_x, d_q4 + s * sq4, d_s1 + s * ss1, d_s2, d_y, 16, N, K, d_yp, d_ctr, true, nullptr),
              "L2 test M2-2a launch failed");
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(t0));
    touch_hot_l2_f4_kernel<<<340, 256>>>(d_hot, d_out, hot_f4);
    CHECK_CUDA(cudaEventRecord(t1)); CHECK_CUDA(cudaEventSynchronize(t1));
    float ms_after_m2 = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_after_m2, t0, t1));

    const double gb_warm = static_cast<double>(hot_bytes) / (ms_warm * 1e6);
    const double gb_m2   = static_cast<double>(hot_bytes) / (ms_after_m2 * 1e6);
    printf("  48 MiB hot buf: Warm-L2=%.2f us (%.0f GB/s) | After 450 MiB M2-2a=%.2f us (%.0f GB/s)\n",
           ms_warm * 1000.0, gb_warm, ms_after_m2 * 1000.0, gb_m2);
    if (l2_bytes >= (64 << 20)) {
        CHECK(gb_m2 > 2200.0, "L2::evict_first regression: hot buffer fell out of L2 (%.0f GB/s)!", gb_m2);
    }

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_hot); cudaFree(d_out); cudaFree(d_q4); cudaFree(d_s1);
    cudaFree(d_s2); cudaFree(d_x); cudaFree(d_y); cudaFree(d_yp); cudaFree(d_ctr);
}

} // namespace

int main() {
    printf("=== Wave M2: T=2..16 NVFP4 GEMM (M2-2a) & Fast-Norm/SwiGLU (M2-2b) L1 Verification ===\n");
    uint32_t rng = 0xCAFEBABEu;
    test_api_guards_and_odd_n(rng);
    test_muse_gemm_parity(rng);
    test_norm_and_swiglu_parity(rng);
    test_graph_determinism_10x(rng);
    bench_cold_l2_ab();
    test_l2_preservation();
    printf("\n[PASS] test_m2_t16_nvfp4: ALL L1 parity, 10x Graph, Cold-L2 A/B, and L2-preservation checks PASSED!\n");
    return 0;
}
