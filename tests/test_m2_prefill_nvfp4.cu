// Wave M2-1: L1 Exactness, 10x CUDA Graph Determinism & Cold-L2 A/B Benchmark
// (`tests/test_m2_prefill_nvfp4.cu`)
//
// Verifies `kernels/nvfp4_dense_prefill_m2.cuh` on Blackwell `sm_120a`:
//   1. API safety guards (nullptr/undersized/offset scratch, alignment, K%128, env switch, W_s2==nullptr)
//   2. Exactness vs FP64 CPU reference across T={17, 37, 64, 255, 256, 513, 1024}, odd N tails,
//      K={384 (K%256==128), 4096, 6656, 19968}, activation scales std={0.05, 1.0, 50.0}, & Uniform
//   3. 10x CUDA Graph capture & replay determinism (`diff_bits == 0`) on BOTH BK256 & BK128 paths
//   4. Cold-L2 A/B benchmark (192 MiB L2 flush before EVERY iter) vs Wave M1 inline 2-Term across
//      all 4 Muse shapes at T=1024, T=256, and T=64 (tail chunk) + 52L 4K projection!

#include "nvfp4_dense_prefill_m2.cuh"
#include "nvfp4_dense_gemm.cuh"
#include "optc/arena.hpp"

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
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float rand_uniform01(uint32_t& s) {
    return (static_cast<float>(xorshift32(s) & 0xFFFFFFu) + 0.5f) / 16777216.0f;
}

inline float rand_sym(uint32_t& s, float scale = 1.0f) {
    return (2.0f * rand_uniform01(s) - 1.0f) * scale;
}

inline float rand_normal(uint32_t& s, float stddev = 1.0f) {
    const float u1 = fmaxf(rand_uniform01(s), 1e-7f);
    const float u2 = rand_uniform01(s);
    const float r  = std::sqrt(-2.0f * std::log(u1));
    return r * std::cos(6.283185307179586f * u2) * stddev;
}

inline float fp8_e4m3_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 f;
    f.__x = bits;
    return static_cast<float>(f);
}

inline uint8_t f32_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f(v);
    return f.__x;
}

struct Nvfp4HostMatrix {
    int N = 0;
    int K = 0;
    std::vector<uint64_t> q4;
    std::vector<uint8_t>  s1;
    float s2 = 1.0f;
    std::vector<float> w_deq; // exact dequantized FP32 [N, K]
};

Nvfp4HostMatrix make_random_nvfp4(int N, int K, uint32_t& rng, float s2_val) {
    Nvfp4HostMatrix m;
    m.N = N;
    m.K = K;
    const int n_g16 = K / 16;
    m.q4.resize(static_cast<size_t>(N) * n_g16);
    m.s1.resize(static_cast<size_t>(N) * n_g16);
    m.s2 = s2_val;
    m.w_deq.resize(static_cast<size_t>(N) * K);

    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < n_g16; ++g) {
            const float sc_raw = 0.05f + 0.5f * fabsf(rand_sym(rng, 1.0f));
            const uint8_t s1_b = f32_to_fp8_e4m3(sc_raw);
            const float s1_f   = fp8_e4m3_to_f32(s1_b);
            uint64_t pack = 0ULL;
            for (int i = 0; i < 16; ++i) {
                const uint32_t nib = xorshift32(rng) & 0xFu;
                pack |= (static_cast<uint64_t>(nib) << (i * 4));
                m.w_deq[static_cast<size_t>(n) * K + g * 16 + i] = kE2M1Lut[nib] * s1_f * s2_val;
            }
            m.q4[static_cast<size_t>(n) * n_g16 + g] = pack;
            m.s1[static_cast<size_t>(n) * n_g16 + g] = s1_b;
        }
    }
    return m;
}

struct ParityStats {
    double rel_l2 = 0.0;
    double cos    = 0.0;
    int    n_bad  = 0;
};

ParityStats eval_bf16_vs_ref(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref) {
    ParityStats st{};
    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float gf = __bfloat162float(got[i]);
        if (!std::isfinite(gf)) st.n_bad++;
        const double g = static_cast<double>(gf);
        const double r = ref[i];
        const double d = g - r;
        num += d * d;
        den += r * r;
        dot += g * r;
        n1  += g * g;
        n2  += r * r;
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    st.cos    = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    return st;
}

static __global__ void l2_flush_kernel(uint4* __restrict__ buf, size_t n_vec, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        const uint32_t v = seed ^ static_cast<uint32_t>(i);
        buf[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

void test_api_guards() {
    printf("--- [1/4] API & Safety Guard Tests ---\n");
    CHECK(optc::kernels::nvfp4_prefill_m2_scratch_bytes(0, 6656) == 0ULL, "zero T scratch");
    CHECK(optc::kernels::nvfp4_prefill_m2_scratch_bytes(1024, 0) == 0ULL, "zero K scratch");
    const size_t sb_1k = optc::kernels::nvfp4_prefill_m2_scratch_bytes(1024, 19968);
    printf("  nvfp4_prefill_m2_scratch_bytes(1024, 19968) = %.2f MiB (%llu B)\n",
           sb_1k / (1024.0 * 1024.0), static_cast<unsigned long long>(sb_1k));
    CHECK(sb_1k > 20ULL * 1024ULL * 1024ULL && sb_1k < 32ULL * 1024ULL * 1024ULL, "unexpected scratch size");

    optc::StaticVramArena arena(8ULL << 20);
    auto* d_x  = arena.alloc_typed<__nv_bfloat16>(64ULL * 256);
    auto* d_q4 = arena.alloc_typed<uint64_t>(128ULL * 16);
    auto* d_s1 = arena.alloc_typed<uint8_t>(128ULL * 16);
    auto* d_y  = arena.alloc_typed<__nv_bfloat16>(64ULL * 128);
    const size_t full_sb = optc::kernels::nvfp4_prefill_m2_scratch_bytes(64, 256);
    auto* d_sc = arena.alloc_typed<uint8_t>(full_sb);

    CHECK(!optc::kernels::launch_nvfp4_prefill_m2(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 256, nullptr, full_sb),
          "nullptr scratch must return false");
    CHECK(!optc::kernels::launch_nvfp4_prefill_m2(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 256, d_sc, 64),
          "undersized scratch must return false");
    CHECK(!optc::kernels::launch_nvfp4_prefill_m2(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 192, d_sc, full_sb),
          "K%128!=0 must return false");
    CHECK(!optc::kernels::launch_nvfp4_prefill_m2(d_x + 1, d_q4, d_s1, nullptr, d_y, 64, 128, 256, d_sc, full_sb),
          "misaligned X_bf16 must return false");
    CHECK(!optc::kernels::launch_nvfp4_prefill_m2(d_x, d_q4, d_s1 + 1, nullptr, d_y, 64, 128, 256, d_sc, full_sb),
          "misaligned W_s1 must return false");

    const bool saved = optc::kernels::optc_use_muse_prefill_m2();
    optc::kernels::optc_set_muse_prefill_m2(false);
    CHECK(!optc::kernels::launch_nvfp4_prefill_m2(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 256, d_sc, full_sb),
          "OPTC_MUSE_PREFILL_M2=0 must return false");
    optc::kernels::optc_set_muse_prefill_m2(saved);

    // 16B-offset scratch with slack + W_s2 == nullptr must succeed cleanly
    CHECK(optc::kernels::launch_nvfp4_prefill_m2(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 256, d_sc + 16, full_sb - 16),
          "16B-offset scratch with slack should succeed");
    // 8B-aligned W_s1 (not 16B-aligned) must cleanly route to BK128 path and succeed
    CHECK(optc::kernels::launch_nvfp4_prefill_m2(d_x, d_q4, d_s1 + 8, nullptr, d_y, 64, 128, 128, d_sc, full_sb),
          "8B-aligned W_s1 should cleanly route to BK128 path");
    OPTC_CK(cudaDeviceSynchronize());
    printf("  [PASS] All API safety guards, alignment fallbacks & W_s2==nullptr verified\n");
}

void test_exactness_sweep(uint32_t& rng) {
    printf("--- [2/4] Exactness Sweep vs FP64 Ref (Edge T/N/K, Small/Large Scales, Both Kernels) ---\n");
    struct Case { int T; int N; int K; bool gaussian; float scale; bool null_s2; const char* lbl; };
    const Case cases[] = {
        {  17, 389,  6656, true,   1.0f, false, "T17_N389_K6656_bk256"},
        {  37, 515,  4096, true,   1.0f, false, "T37_N515_K4096_bk256"},
        {  64, 389,  6656, true,   0.05f,false, "T64_N389_K6656_std0.05"},
        {  64, 389,   384, true,   1.0f, true,  "T64_N389_K384_nulls2"},
        { 255, 389,  6656, true,   1.0f, false, "T255_N389_K6656_bk128"},
        { 256, 512, 19968, true,   1.0f, false, "T256_N512_K19968_bk128"},
        { 513, 389,  6656, true,  50.0f, false, "T513_N389_K6656_std50"},
        {1024, 256,  6656, true,   1.0f, false, "T1024_N256_K6656_bk256"},
        {  64, 256,  6656, false,  0.8f, false, "T64_N256_K6656_unif"},
    };

    for (const auto& c : cases) {
        const float s2_val = c.null_s2 ? 1.0f : 0.015f;
        auto W = make_random_nvfp4(c.N, c.K, rng, s2_val);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(c.T) * c.K);
        std::vector<float> x_f32(static_cast<size_t>(c.T) * c.K);
        for (size_t i = 0; i < h_x.size(); ++i) {
            const float val = c.gaussian ? rand_normal(rng, c.scale) : rand_sym(rng, c.scale);
            h_x[i]   = __float2bfloat16(val);
            x_f32[i] = __bfloat162float(h_x[i]);
        }

        std::vector<double> ref(static_cast<size_t>(c.T) * c.N, 0.0);
        for (int t = 0; t < c.T; ++t) {
            const float* xr = &x_f32[static_cast<size_t>(t) * c.K];
            for (int n = 0; n < c.N; ++n) {
                const float* wr = &W.w_deq[static_cast<size_t>(n) * c.K];
                double acc = 0.0;
                for (int k = 0; k < c.K; ++k) acc += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
                ref[static_cast<size_t>(t) * c.N + n] = acc;
            }
        }

        const size_t sc_bytes = optc::kernels::nvfp4_prefill_m2_scratch_bytes(c.T, c.K);
        optc::StaticVramArena arena(128ULL << 20);
        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4 = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1 = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(c.T) * c.N);
        auto* d_sc = arena.alloc_typed<uint8_t>(sc_bytes);

        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,       sizeof(float), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> h_y(static_cast<size_t>(c.T) * c.N);
        const float* s2_ptr = c.null_s2 ? nullptr : d_s2;

        // Wave M1 baseline
        const dim3 grid_m1((c.N + 127) / 128, (c.T + 63) / 64);
        OPTC_CK(cudaMemset(d_y, 0, h_y.size() * sizeof(__nv_bfloat16)));
        optc::kernels::nvfp4_prefill_inline_bm64_bn128_bk128_kernel<true><<<grid_m1, 256>>>(
            d_x, d_q4, d_s1, s2_ptr, d_y, c.T, c.N, c.K);
        OPTC_CK(cudaDeviceSynchronize());
        OPTC_CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const auto st_m1 = eval_bf16_vs_ref(h_y, ref);

        // Wave M2-1 public API
        OPTC_CK(cudaMemset(d_y, 0, h_y.size() * sizeof(__nv_bfloat16)));
        const bool ok = optc::kernels::launch_nvfp4_prefill_m2(
            d_x, d_q4, d_s1, s2_ptr, d_y, c.T, c.N, c.K, d_sc, sc_bytes, nullptr);
        CHECK(ok, "launch_nvfp4_prefill_m2 returned false on %s", c.lbl);
        OPTC_CK(cudaDeviceSynchronize());
        OPTC_CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const auto st_m2 = eval_bf16_vs_ref(h_y, ref);

        printf("  %-24s | M1_2T: rel=%.5f cos=%.7f | M2_2T: rel=%.5f cos=%.7f (%.1f%% lower err)\n",
               c.lbl, st_m1.rel_l2, st_m1.cos, st_m2.rel_l2, st_m2.cos,
               100.0 * (st_m1.rel_l2 - st_m2.rel_l2) / st_m1.rel_l2);
        CHECK(st_m2.n_bad == 0, "NaN/Inf in %s", c.lbl);
        CHECK(st_m2.rel_l2 < 0.0090 && st_m2.cos > 0.99996,
              "Parity fail %s: rel=%.6f cos=%.7f", c.lbl, st_m2.rel_l2, st_m2.cos);
        CHECK(st_m2.rel_l2 <= st_m1.rel_l2,
              "M2 rel_L2 (%.6f) should beat M1 (%.6f) on %s", st_m2.rel_l2, st_m1.rel_l2, c.lbl);
    }
}

void test_graph_determinism_10x(uint32_t& rng) {
    printf("--- [3/4] 10x CUDA Graph Replay Determinism (diff_bits == 0, BK256 & BK128 paths) ---\n");
    struct GCase { int T; int N; int K; const char* lbl; };
    const GCase gcases[] = {
        {513, 389, 6656, "BK256_T513_N389_K6656"},
        {256, 389, 6656, "BK128_T256_N389_K6656"},
        { 73, 389,  384, "BK128_T73_N389_K384"},
    };
    for (const auto& gc : gcases) {
        auto W = make_random_nvfp4(gc.N, gc.K, rng, 0.015f);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(gc.T) * gc.K);
        for (auto& v : h_x) v = __float2bfloat16(rand_normal(rng, 1.0f));

        const size_t sc_bytes = optc::kernels::nvfp4_prefill_m2_scratch_bytes(gc.T, gc.K);
        optc::StaticVramArena arena(64ULL << 20);
        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4 = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1 = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(gc.T) * gc.N);
        auto* d_sc = arena.alloc_typed<uint8_t>(sc_bytes);
        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,       sizeof(float), cudaMemcpyHostToDevice));

        cudaStream_t st = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const bool ok = optc::kernels::launch_nvfp4_prefill_m2(
            d_x, d_q4, d_s1, d_s2, d_y, gc.T, gc.N, gc.K, d_sc, sc_bytes, st);
        CHECK(ok, "graph capture launch failed on %s", gc.lbl);
        OPTC_CK(cudaStreamEndCapture(st, &graph));
        OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));

        std::vector<uint16_t> ref_b(static_cast<size_t>(gc.T) * gc.N), cur_b(static_cast<size_t>(gc.T) * gc.N);
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemsetAsync(d_y, 0, cur_b.size() * sizeof(uint16_t), st));
            OPTC_CK(cudaGraphLaunch(exec, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cur_b.data(), d_y, cur_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (r == 0) ref_b = cur_b;
            else CHECK(ref_b == cur_b, "10x Graph diff_bits != 0 on %s replay %d", gc.lbl, r);
        }
        OPTC_CK(cudaGraphExecDestroy(exec));
        OPTC_CK(cudaGraphDestroy(graph));
        OPTC_CK(cudaStreamDestroy(st));
        printf("  [PASS] %-24s 10x CUDA Graph replay diff_bits == 0\n", gc.lbl);
    }
}

void bench_cold_l2_ab() {
    printf("--- [4/4] Cold-L2 A/B Benchmark on RTX 5090 (192 MiB L2 Flush before EVERY iter!) ---\n");
    cudaStream_t st = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    OPTC_CK(cudaEventCreate(&e0));
    OPTC_CK(cudaEventCreate(&e1));

    constexpr size_t kFlushBytes = 192ULL << 20;
    constexpr size_t kFlushVecs  = kFlushBytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    OPTC_CK(cudaMalloc(&d_flush, kFlushBytes));

    auto flush_l2 = [&](uint32_t seed) {
        l2_flush_kernel<<<1024, 256, 0, st>>>(d_flush, kFlushVecs, seed);
    };

    struct Shape { const char* name; int N; int K; };
    const Shape shapes[] = {
        {"qkv_gate",   8704,  6656},
        {"o_proj",     6656,  4096},
        {"gate_up",   39936,  6656},
        {"down_proj",  6656, 19968},
    };

    double layer_1k_m1 = 0.0, layer_1k_m2 = 0.0, layer_1k_pq = 0.0, layer_1k_flops = 0.0;
    double layer_64_m1 = 0.0, layer_64_m2 = 0.0;

    for (int T : {1024, 256, 64}) {
        printf("\n  === T = %d (Cold-L2, median of 15 timed iters) ===\n", T);
        double tot_m1 = 0.0, tot_m2 = 0.0, tot_pq = 0.0, tot_flops = 0.0;

        for (const auto& s : shapes) {
            const size_t n_g16    = static_cast<size_t>(s.N) * (s.K / 16);
            const size_t sc_bytes = optc::kernels::nvfp4_prefill_m2_scratch_bytes(T, s.K);
            optc::StaticVramArena arena(512ULL << 20);
            auto* d_x  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * s.K);
            auto* d_q4 = arena.alloc_typed<uint64_t>(n_g16);
            auto* d_s1 = arena.alloc_typed<uint8_t>(n_g16);
            auto* d_s2 = arena.alloc_typed<float>(1);
            auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * s.N);
            auto* d_sc = arena.alloc_typed<uint8_t>(sc_bytes);
            OPTC_CK(cudaMemsetAsync(d_x,  0x3Cu, static_cast<size_t>(T) * s.K * sizeof(__nv_bfloat16), st));
            OPTC_CK(cudaMemsetAsync(d_q4, 0x22u, n_g16 * sizeof(uint64_t), st));
            OPTC_CK(cudaMemsetAsync(d_s1, 0x38u, n_g16 * sizeof(uint8_t), st));
            const float s2 = 0.02f;
            OPTC_CK(cudaMemcpyAsync(d_s2, &s2, sizeof(float), cudaMemcpyHostToDevice, st));
            OPTC_CK(cudaStreamSynchronize(st));

            auto measure_cold = [&](auto fn) -> double {
                for (int w = 0; w < 3; ++w) { flush_l2(w); fn(); }
                OPTC_CK(cudaStreamSynchronize(st));
                constexpr int kIters = 15;
                std::vector<double> samples(kIters);
                for (int it = 0; it < kIters; ++it) {
                    flush_l2(100u + it);
                    OPTC_CK(cudaEventRecord(e0, st));
                    fn();
                    OPTC_CK(cudaEventRecord(e1, st));
                    OPTC_CK(cudaEventSynchronize(e1));
                    float ms = 0.0f;
                    OPTC_CK(cudaEventElapsedTime(&ms, e0, e1));
                    samples[it] = static_cast<double>(ms) * 1000.0;
                }
                std::sort(samples.begin(), samples.end());
                return samples[kIters / 2];
            };

            const dim3 grid_m1((s.N + 127) / 128, (T + 63) / 64);
            const double us_m1 = measure_cold([&]() {
                optc::kernels::nvfp4_prefill_inline_bm64_bn128_bk128_kernel<true><<<grid_m1, 256, 0, st>>>(
                    d_x, d_q4, d_s1, d_s2, d_y, T, s.N, s.K);
            });

            optc::kernels::nvfp4_prefill_m2_detail::ScratchSlices sl{};
            optc::kernels::nvfp4_prefill_m2_detail::partition_scratch(d_sc, sc_bytes, T, s.K, sl);
            const size_t total_g16 = static_cast<size_t>(T) * static_cast<size_t>(s.K >> 4);
            const unsigned q_grid  = static_cast<unsigned>((total_g16 + 255ULL) / 256ULL);
            const double us_pq = measure_cold([&]() {
                optc::kernels::nvfp4_prefill_m2_detail::nvfp4_prequant_2term_x_kernel<<<q_grid, 256, 0, st>>>(
                    d_x, sl.x_q4_t0, sl.x_s1_t0, sl.x_q4_t1, sl.x_s1_t1, total_g16);
            });

            const double us_m2 = measure_cold([&]() {
                optc::kernels::launch_nvfp4_prefill_m2(
                    d_x, d_q4, d_s1, d_s2, d_y, T, s.N, s.K, d_sc, sc_bytes, st);
            });

            const double flops = 2.0 * static_cast<double>(T) * static_cast<double>(s.N) * static_cast<double>(s.K);
            tot_m1 += us_m1;
            tot_m2 += us_m2;
            tot_pq += us_pq;
            tot_flops += flops;

            auto tf = [&](double us) { return (flops / (us * 1e-6)) / 1e12; };
            printf("  %-9s [%5d,%5d]: M1=%6.1fus (%3.0fTF) -> M2=%6.1fus (%3.0fTF, %.2fx) [pq=%4.1fus, gemm=%.0fTF]\n",
                   s.name, s.N, s.K, us_m1, tf(us_m1), us_m2, tf(us_m2), us_m1 / us_m2,
                   us_pq, tf(std::max(1.0, us_m2 - us_pq)));
        }

        if (T == 1024) { layer_1k_m1 = tot_m1; layer_1k_m2 = tot_m2; layer_1k_pq = tot_pq; layer_1k_flops = tot_flops; }
        if (T == 64)   { layer_64_m1 = tot_m1; layer_64_m2 = tot_m2; }
    }

    // Exact 52-layer 4K Cold Prefill (`T=4,153 = 4 * 1024 + 57 (~64 tail)`) projection!
    const double proj_4k_m1_ms = (52.0 * (4.0 * layer_1k_m1 + layer_64_m1)) / 1000.0;
    const double proj_4k_m2_ms = (52.0 * (4.0 * layer_1k_m2 + layer_64_m2)) / 1000.0;
    const double proj_4k_pq_ms = (52.0 * (4.0 * layer_1k_pq)) / 1000.0;
    const double tf_1k_m1 = (layer_1k_flops / (layer_1k_m1 * 1e-6)) / 1e12;
    const double tf_1k_m2 = (layer_1k_flops / (layer_1k_m2 * 1e-6)) / 1e12;
    printf("\n  >>> 52L 4K Cold Prefill (4x T=1024 + 1x T=64 tail) PROJECTED GEMM TOTAL:\n");
    printf("      Wave M1 inline:   %6.1f ms (T=1024 avg %3.0f TF)\n", proj_4k_m1_ms, tf_1k_m1);
    printf("      Wave M2 prequant: %6.1f ms (T=1024 avg %3.0f TF, %.2fx speedup, pq=%.1f ms)\n",
           proj_4k_m2_ms, tf_1k_m2, proj_4k_m1_ms / proj_4k_m2_ms, proj_4k_pq_ms);

    OPTC_CK(cudaFree(d_flush));
    OPTC_CK(cudaEventDestroy(e0));
    OPTC_CK(cudaEventDestroy(e1));
    OPTC_CK(cudaStreamDestroy(st));
}

} // namespace

int main() {
    printf("=== L1 Test: Wave M2-1 Pre-Quantized 2-Term NVFP4 Prefill TC GEMM ===\n");
    uint32_t rng = 0x5A17BEEFu;
    test_api_guards();
    test_exactness_sweep(rng);
    test_graph_determinism_10x(rng);
    bench_cold_l2_ab();
    printf("[PASS] test_m2_prefill_nvfp4: ALL checks passed!\n");
    return 0;
}
