// Single-Pass T=17..32 NVFP4 GEMM, T=4 Bucket & Opt-Out Parity Test
// (`tests/test_muse_t32_m2_parity.cu`)
//
// Verifies:
//   CPU mode (`--cpu-only`, zero GPU touch):
//     1. Locale-independent whole-token bool parser for `OPTC_MUSE_SINGLE_PASS_T32`
//     2. Unified activation predicate (`OPTC_MUSE_SINGLE_PASS_T32` && `OPTC_MUSE_T16_M2`)
//     3. `pick_t16_m2_config` full-SM CTA occupancy across all dense + drafter shapes + 8 MiB Split-K scratch
//     4. Real `dense_launch::kSamBucketSizes` & `choose_sam_bucket_idx` (`kSamBuckets == 7`, including `T=4`)
//   GPU mode (default on RTX 5090):
//     5. API & edge-case guards (`OPTC_MUSE_SINGLE_PASS_T32=0`, `OPTC_MUSE_T16_M2=0`, `T=0/33`, unaligned ptrs,
//        `W_s2==nullptr`, odd `N`, `K=256/768`)
//     6. Exact FP64 CPU reference parity across `T in {17, 20, 24, 31, 32}` on all dense + DFlash-2 `SK=4` shapes
//     7. Parity vs chunked `launch_nvfp4_t16_m2` across `T in {17, 20, 24, 31, 32}` (`rel_vs_t16 <= 0.0025`)
//     8. 10x CUDA Graph Replay Determinism (`diff_bits == 0`) across `SK=1, 2, 3, 4` with PDL enabled!

#include "dense_hybrid_t32_m2.cuh"
#include "../src/runners/dense_hybrid_launchers.hpp"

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

void run_cpu_checks() {
    auto set_env = [](const char* k, const char* v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1); else unsetenv(k);
#endif
    };
    const char* kTestKey = "OPTC_TEST_MUSE_BOOL_CHECK";
    set_env(kTestKey, "0");     CHECK(!optc::kernels::dense_t32_m2_detail::parse_whole_token_bool_env(kTestKey, true), "0 -> false");
    set_env(kTestKey, " 0 ");   CHECK(!optc::kernels::dense_t32_m2_detail::parse_whole_token_bool_env(kTestKey, true), "trimmed 0 -> false");
    set_env(kTestKey, "false"); CHECK(!optc::kernels::dense_t32_m2_detail::parse_whole_token_bool_env(kTestKey, true), "false -> false");
    set_env(kTestKey, "OFF");   CHECK(!optc::kernels::dense_t32_m2_detail::parse_whole_token_bool_env(kTestKey, true), "OFF -> false");
    set_env(kTestKey, "no");    CHECK(!optc::kernels::dense_t32_m2_detail::parse_whole_token_bool_env(kTestKey, true), "no -> false");
    set_env(kTestKey, "1");     CHECK(optc::kernels::dense_t32_m2_detail::parse_whole_token_bool_env(kTestKey, false), "1 -> true");
    set_env(kTestKey, "true");  CHECK(optc::kernels::dense_t32_m2_detail::parse_whole_token_bool_env(kTestKey, false), "true -> true");
    set_env(kTestKey, "01");    CHECK(optc::kernels::dense_t32_m2_detail::parse_whole_token_bool_env(kTestKey, true), "01 must NOT parse as 0");
    set_env(kTestKey, "0x0");   CHECK(optc::kernels::dense_t32_m2_detail::parse_whole_token_bool_env(kTestKey, true), "0x0 must NOT parse as 0");
    set_env(kTestKey, "");      CHECK(optc::kernels::dense_t32_m2_detail::parse_whole_token_bool_env(kTestKey, true), "empty -> default");

    // Unified activation predicate (OPTC_MUSE_SINGLE_PASS_T32 && OPTC_MUSE_T16_M2)
    optc::kernels::optc_set_muse_single_pass_t32(false);
    optc::kernels::optc_set_muse_t16_m2(true);
    CHECK(!optc::kernels::optc_muse_single_pass_t32_active(), "single_pass=0 -> inactive");
    optc::kernels::optc_set_muse_single_pass_t32(true);
    optc::kernels::optc_set_muse_t16_m2(false);
    CHECK(!optc::kernels::optc_muse_single_pass_t32_active(), "t16_m2=0 -> inactive (no split-brain)");
    optc::kernels::optc_set_muse_t16_m2(true);
    CHECK(optc::kernels::optc_muse_single_pass_t32_active(), "both=1 -> active");

    // Split-K scratch sizing and CTA occupancy across dense + DFlash-2 SK=4 shapes
    const size_t sk_bytes = optc::kernels::nvfp4_t16_m2_splitk_y_part_bytes(32, 16384);
    CHECK(sk_bytes == 8ULL * 1024ULL * 1024ULL, "T=32 Split-K scratch expected 8 MiB, got %zu", sk_bytes);

    int bm = 0, sk = 0;
    optc::kernels::pick_t16_m2_config(39936, 6656, true, bm, sk);
    CHECK(bm == 64 && sk == 1 && (39936 / bm) * sk >= 170, "gate_up CTAs=%d", (39936 / bm) * sk);
    optc::kernels::pick_t16_m2_config(6656, 19968, true, bm, sk);
    CHECK(bm == 64 && sk == 3 && (6656 / bm) * sk >= 170, "down_proj CTAs=%d", (6656 / bm) * sk);
    optc::kernels::pick_t16_m2_config(8704, 6656, true, bm, sk);
    CHECK(bm == 32 && sk == 1 && (8704 / bm) * sk >= 170, "qkv_gate CTAs=%d", (8704 / bm) * sk);
    optc::kernels::pick_t16_m2_config(6656, 4096, true, bm, sk);
    CHECK(bm == 32 && sk == 2 && (6656 / bm) * sk >= 170, "o_proj CTAs=%d", (6656 / bm) * sk);
    optc::kernels::pick_t16_m2_config(1024, 6656, true, bm, sk);
    CHECK(bm == 32 && sk == 4, "dflash2_kv_slice expected BM=32 SK=4, got BM=%d SK=%d", bm, sk);

    // Real SAM/Warm bucket helper checks (from dense_hybrid_launchers.hpp)
    static_assert(optc::dense_launch::kSamBuckets == 7, "Expected 7 SAM/Warm buckets including T=4");
    using optc::dense_launch::choose_sam_bucket_idx;
    using optc::dense_launch::kSamBucketSizes;
    CHECK(kSamBucketSizes[choose_sam_bucket_idx(2)] == 4 && kSamBucketSizes[choose_sam_bucket_idx(4)] == 4, "T=2..4 -> T=4");
    CHECK(kSamBucketSizes[choose_sam_bucket_idx(5)] == 8 && kSamBucketSizes[choose_sam_bucket_idx(8)] == 8, "T=5..8 -> T=8");
    CHECK(kSamBucketSizes[choose_sam_bucket_idx(16)] == 16 && kSamBucketSizes[choose_sam_bucket_idx(17)] == 24, "T=16..17");
    CHECK(kSamBucketSizes[choose_sam_bucket_idx(32)] == 32 && kSamBucketSizes[choose_sam_bucket_idx(48)] == 48, "T=32..48");
    CHECK(kSamBucketSizes[choose_sam_bucket_idx(64)] == 64 && choose_sam_bucket_idx(65) == -1, "T=64 and >64");

    printf("[PASS] test_muse_t32_m2_parity CPU checks passed!\n");
}

void check_gemm_vs_fp64(
    const char* label,
    const std::vector<__nv_bfloat16>& h_x,
    const Nvfp4HostMat& W,
    const std::vector<__nv_bfloat16>& h_y,
    int T, bool use_s2 = true, double max_rel = 0.003, double min_cos = 0.99999
) {
    const int N = W.N, K = W.K, ng = K / 16;
    const int step_n = std::max(1, N / 128);
    const double s2_eff = use_s2 ? static_cast<double>(W.s2) : 1.0;
    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int n = 0; n < N; n += step_n) {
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
            const double diff = got - ref;
            num += diff * diff;
            den += ref * ref;
            dot += got * ref;
            n1  += got * got;
            n2  += ref * ref;
        }
    }
    const double rel = std::sqrt(num / std::max(den, 1e-12));
    const double cos = dot / std::sqrt(std::max(n1 * n2, 1e-12));
    printf("  [PARITY] %-34s T=%2d N=%5d K=%5d rel_L2=%.6f cos=%.8f\n", label, T, N, K, rel, cos);
    CHECK(rel <= max_rel, "%s rel_L2=%.6f > %.6f", label, rel, max_rel);
    CHECK(cos >= min_cos, "%s cos=%.8f < %.8f", label, cos, min_cos);
}

void run_gpu_checks() {
    uint32_t rng = 0x5A17EA51u;
    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));

    const size_t sk_bytes = optc::kernels::nvfp4_t16_m2_splitk_y_part_bytes(32, 16384);
    float* d_sk_y = nullptr;
    uint32_t* d_sk_ctr = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sk_y, sk_bytes));
    CHECK_CUDA(cudaMalloc(&d_sk_ctr, 2048ULL * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_sk_ctr, 0, 2048ULL * sizeof(uint32_t)));

    // 1. Guard checks (including OPTC_MUSE_T16_M2=0 + OPTC_MUSE_SINGLE_PASS_T32=1 combo)
    {
        __nv_bfloat16* d_x = nullptr;
        __nv_bfloat16* d_y = nullptr;
        uint64_t* d_q4 = nullptr;
        uint8_t*  d_s1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, 32 * 256 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y, 32 * 64 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_q4, 64 * 16 * sizeof(uint64_t)));
        CHECK_CUDA(cudaMalloc(&d_s1, 64 * 16 * sizeof(uint8_t)));

        optc::kernels::optc_set_muse_single_pass_t32(false);
        CHECK(!optc::kernels::launch_nvfp4_t32_m2(d_x, d_q4, d_s1, nullptr, d_y, 24, 64, 256, d_sk_y, d_sk_ctr, true, st),
              "OPTC_MUSE_SINGLE_PASS_T32=0 must return false");
        optc::kernels::optc_set_muse_single_pass_t32(true);
        optc::kernels::optc_set_muse_t16_m2(false);
        CHECK(!optc::kernels::launch_nvfp4_t32_m2(d_x, d_q4, d_s1, nullptr, d_y, 24, 64, 256, d_sk_y, d_sk_ctr, true, st),
              "OPTC_MUSE_T16_M2=0 must return false");
        optc::kernels::optc_set_muse_t16_m2(true);

        CHECK(!optc::kernels::launch_nvfp4_t32_m2(d_x, d_q4, d_s1, nullptr, d_y, 0, 64, 256, d_sk_y, d_sk_ctr, true, st),
              "T=0 must return false");
        CHECK(!optc::kernels::launch_nvfp4_t32_m2(d_x, d_q4, d_s1, nullptr, d_y, 33, 64, 256, d_sk_y, d_sk_ctr, true, st),
              "T=33 must return false");
        CHECK(!optc::kernels::launch_nvfp4_t32_m2(d_x + 1, d_q4, d_s1, nullptr, d_y, 24, 64, 256, d_sk_y, d_sk_ctr, true, st),
              "unaligned X must return false");
        CHECK(!optc::kernels::launch_nvfp4_t32_m2(d_x, d_q4, d_s1, nullptr, d_y, 24, 64, 128, d_sk_y, d_sk_ctr, true, st),
              "K<256 must return false");

        cudaFree(d_x); cudaFree(d_y); cudaFree(d_q4); cudaFree(d_s1);
    }

    // 2. Exact FP64 parity + T16-chunked parity + 10x Graph determinism across SK=1, 2, 3, 4
    struct Shape { const char* name; int N; int K; bool null_s2; bool run_graph; };
    const Shape shapes[] = {
        {"edge_k256_oddN",    655,   256,   false, false},
        {"edge_k768_nulls2",  512,   768,   true,  false},
        {"dflash2_kv_sk4",    1024,  6656,  false, true},
        {"o_proj_sk2",        6656,  4096,  false, true},
        {"qkv_gate_sk1",      8704,  6656,  false, true},
        {"down_proj_sk3",     6656,  19968, false, true},
        {"gate_up_sk1",       39936, 6656,  false, false},
    };
    const int test_ts[] = {17, 20, 24, 31, 32};

    for (const auto& sh : shapes) {
        Nvfp4HostMat W = make_nvfp4(sh.N, sh.K, rng, sh.null_s2 ? 1.0f : 0.375f);
        uint64_t* d_q4 = nullptr;
        uint8_t*  d_s1 = nullptr;
        float*    d_s2 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_q4, W.q4.size() * sizeof(uint64_t)));
        CHECK_CUDA(cudaMalloc(&d_s1, W.s1.size() * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&d_s2, sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s1, W.s1.data(), W.s1.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2, &W.s2, sizeof(float), cudaMemcpyHostToDevice));

        __nv_bfloat16* d_x = nullptr;
        __nv_bfloat16* d_y = nullptr;
        __nv_bfloat16* d_y_ref = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(32) * sh.K * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(32) * sh.N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_ref, static_cast<size_t>(32) * sh.N * sizeof(__nv_bfloat16)));

        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(32) * sh.K);
        for (auto& v : h_x) v = __float2bfloat16(rand_sym(rng, 1.5f));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        for (int T : test_ts) {
            const float* s2_ptr = sh.null_s2 ? nullptr : d_s2;
            const bool ok = optc::kernels::launch_nvfp4_t32_m2(
                d_x, d_q4, d_s1, s2_ptr, d_y, T, sh.N, sh.K, d_sk_y, d_sk_ctr, true, st);
            CHECK(ok, "launch_nvfp4_t32_m2 failed for %s T=%d", sh.name, T);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> h_y(static_cast<size_t>(T) * sh.N);
            CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            check_gemm_vs_fp64(sh.name, h_x, W, h_y, T, !sh.null_s2);

            // Compare against chunked launch_nvfp4_t16_m2 across ALL T in {17, 20, 24, 31, 32}
            const int tc0 = (T == 17) ? 9 : 16;
            const int tc1 = T - tc0;
            CHECK(optc::kernels::launch_nvfp4_t16_m2(
                d_x, d_q4, d_s1, s2_ptr, d_y_ref, tc0, sh.N, sh.K, d_sk_y, d_sk_ctr, true, st), "t16 chunk0");
            CHECK(optc::kernels::launch_nvfp4_t16_m2(
                d_x + static_cast<size_t>(tc0) * sh.K, d_q4, d_s1, s2_ptr,
                d_y_ref + static_cast<size_t>(tc0) * sh.N, tc1, sh.N, sh.K, d_sk_y, d_sk_ctr, true, st), "t16 chunk1");
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> h_ref(static_cast<size_t>(T) * sh.N);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < h_y.size(); ++i) {
                const double a = static_cast<double>(__bfloat162float(h_y[i]));
                const double b = static_cast<double>(__bfloat162float(h_ref[i]));
                num += (a - b) * (a - b);
                den += b * b;
            }
            const double rel_vs_t16 = std::sqrt(num / std::max(den, 1e-12));
            CHECK(rel_vs_t16 <= 0.0025, "%s T=%d rel_vs_t16=%.6f > 0.0025", sh.name, T, rel_vs_t16);
        }

        // 3. 10x CUDA Graph Replay Determinism (`diff_bits == 0`) for SK=1, 2, 3, 4 at T=24 & T=32
        if (sh.run_graph) {
            for (int T : {24, 32}) {
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t exec = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                CHECK(optc::kernels::launch_nvfp4_t32_m2(
                    d_x, d_q4, d_s1, d_s2, d_y, T, sh.N, sh.K, d_sk_y, d_sk_ctr, true, st), "graph launch");
                CHECK_CUDA(cudaStreamEndCapture(st, &gr));
                CHECK_CUDA(cudaGraphInstantiate(&exec, gr, 0));
                CHECK_CUDA(cudaGraphDestroy(gr));

                std::vector<uint16_t> first_bits(static_cast<size_t>(T) * sh.N);
                std::vector<uint16_t> cur_bits(static_cast<size_t>(T) * sh.N);
                for (int rep = 0; rep < 10; ++rep) {
                    CHECK_CUDA(cudaMemsetAsync(d_y, 0, static_cast<size_t>(T) * sh.N * sizeof(__nv_bfloat16), st));
                    CHECK_CUDA(cudaGraphLaunch(exec, st));
                    CHECK_CUDA(cudaStreamSynchronize(st));
                    CHECK_CUDA(cudaMemcpy(cur_bits.data(), d_y, cur_bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    if (rep == 0) {
                        first_bits = cur_bits;
                    } else {
                        size_t diff_bits = 0;
                        for (size_t i = 0; i < cur_bits.size(); ++i) {
                            if (cur_bits[i] != first_bits[i]) ++diff_bits;
                        }
                        CHECK(diff_bits == 0, "%s T=%d graph rep %d diff_bits=%zu", sh.name, T, rep, diff_bits);
                    }
                }
                CHECK_CUDA(cudaGraphExecDestroy(exec));
                printf("  [GRAPH]  %-34s T=%2d 10x replay diff_bits=0\n", sh.name, T);
            }
        }

        cudaFree(d_q4); cudaFree(d_s1); cudaFree(d_s2);
        cudaFree(d_x);  cudaFree(d_y);  cudaFree(d_y_ref);
    }

    cudaFree(d_sk_y);
    cudaFree(d_sk_ctr);
    cudaStreamDestroy(st);
    printf("[PASS] ALL test_muse_t32_m2_parity GPU checks passed!\n");
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }
    run_cpu_checks();
    if (!cpu_only) {
        run_gpu_checks();
    }
    return 0;
}
