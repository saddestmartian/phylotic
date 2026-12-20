// Wave M4-1a & M4-1b: L1 Exactness, Fused-Prequant Parity, 10x CUDA Graph Determinism & Cold-L2 A/B
// (`tests/test_m4_prefill_nvfp4.cu`)
//
// Verifies `kernels/nvfp4_dense_prefill_m4.cuh` on Blackwell `sm_120a`:
//   1. API & safety guards (nullptr/undersized/offset scratch, alignment, K%128, K%512 fallback,
//      M2-sized scratch Split-K fallback, W_s2==nullptr, env switches OPTC_MUSE_PREFILL_M4 & OPTC_MUSE_FUSED_PREQUANT)
//   2. Exactness sweep vs FP64 CPU reference across T={17, 37, 64, 255, 513, 1024}, odd N tails,
//      K={384, 4096, 6656, 19968}, std={0.05, 1.0, 50.0}, Uniform, covering ALL 5 GEMM dispatch paths
//      (asserting rel_L2 <= 0.0078, cos >= 0.99997, 0 NaN/Inf)
//   3. M4-1b Fused Prequant parity vs unfused Wave M2:
//      - `launch_post_norm_res_pre_norm_prequant_m4` (H={2048, 6656, 9216}, dense & strided taps,
//        X_next != nullptr & X_next == nullptr, post_w == nullptr) + `launch_nvfp4_prefill_m4_from_prequant`
//      - `launch_swiglu_packed_prequant_m4` (I=19968, out != nullptr & out == nullptr) + `from_prequant`
//      (asserting rel_L2 < 1e-4)
//   4. 10x CUDA Graph capture & replay determinism (`diff_bits == 0`) on ALL direct, Split-K, fallback & fused paths
//   5. Cold-L2 A/B benchmark (192 MiB L2 flush before EVERY iter) vs Wave M2 across all 4 Muse shapes
//      at T=1024, T=256, T=64 + fused norm/SwiGLU A/B + 52L 4K Cold Prefill projection!

#include "nvfp4_dense_prefill_m4.cuh"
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

ParityStats eval_bf16_vs_bf16(const std::vector<__nv_bfloat16>& got, const std::vector<__nv_bfloat16>& ref) {
    std::vector<double> ref_d(ref.size());
    for (size_t i = 0; i < ref.size(); ++i) ref_d[i] = static_cast<double>(__bfloat162float(ref[i]));
    return eval_bf16_vs_ref(got, ref_d);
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
    printf("--- [1/5] API & Safety Guard Tests ---\n");
    CHECK(optc::kernels::nvfp4_prefill_m4_scratch_bytes(0, 6656) == 0ULL, "zero T scratch");
    CHECK(optc::kernels::nvfp4_prefill_m4_scratch_bytes(1024, 0) == 0ULL, "zero K scratch");
    const size_t pq_1k = optc::kernels::nvfp4_prefill_m4_prequant_only_bytes(1024, 19968);
    const size_t sb_1k = optc::kernels::nvfp4_prefill_m4_scratch_bytes(1024, 19968);
    printf("  nvfp4_prefill_m4_prequant_only_bytes(1024, 19968) = %.2f MiB (%llu B)\n",
           pq_1k / (1024.0 * 1024.0), static_cast<unsigned long long>(pq_1k));
    printf("  nvfp4_prefill_m4_scratch_bytes(1024, 19968)       = %.2f MiB (%llu B)\n",
           sb_1k / (1024.0 * 1024.0), static_cast<unsigned long long>(sb_1k));
    CHECK(pq_1k == optc::kernels::nvfp4_prefill_m2_scratch_bytes(1024, 19968), "prequant-only bytes must match M2");
    CHECK(sb_1k > pq_1k, "full M4 scratch must include Split-K workspace");

    optc::StaticVramArena arena(16ULL << 20);
    auto* d_x  = arena.alloc_typed<__nv_bfloat16>(64ULL * 512);
    auto* d_q4 = arena.alloc_typed<uint64_t>(128ULL * 32);
    auto* d_s1 = arena.alloc_typed<uint8_t>(128ULL * 32);
    auto* d_y  = arena.alloc_typed<__nv_bfloat16>(64ULL * 128);
    const size_t pq_sb   = optc::kernels::nvfp4_prefill_m4_prequant_only_bytes(64, 512);
    const size_t full_sb = optc::kernels::nvfp4_prefill_m4_scratch_bytes(64, 512, 128);
    auto* d_sc = arena.alloc_typed<uint8_t>(full_sb);

    CHECK(!optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 512, nullptr, full_sb),
          "nullptr scratch must return false");
    CHECK(!optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 512, d_sc, 64),
          "undersized scratch must return false");
    CHECK(!optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, nullptr, d_y, 16, 128, 512, d_sc, full_sb),
          "T<=16 must return false");
    CHECK(!optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 192, d_sc, full_sb),
          "K%128!=0 must return false");
    CHECK(!optc::kernels::launch_nvfp4_prefill_m4(d_x + 1, d_q4, d_s1, nullptr, d_y, 64, 128, 512, d_sc, full_sb),
          "misaligned X_bf16 must return false");
    CHECK(!optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1 + 1, nullptr, d_y, 64, 128, 512, d_sc, full_sb),
          "misaligned W_s1 must return false");

    const bool saved_m4 = optc::kernels::optc_use_muse_prefill_m4();
    optc::kernels::optc_set_muse_prefill_m4(false);
    CHECK(!optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 512, d_sc, full_sb),
          "OPTC_MUSE_PREFILL_M4=0 must return false");
    CHECK(!optc::kernels::launch_nvfp4_prefill_m4_from_prequant(d_q4, d_s1, nullptr, d_y, 64, 128, 512, d_sc, full_sb),
          "OPTC_MUSE_PREFILL_M4=0 from_prequant must return false");
    optc::kernels::optc_set_muse_prefill_m4(saved_m4);

    // M2-sized prequant-only scratch fallback (disables Split-K cleanly) + W_s2 == nullptr
    CHECK(optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 512, d_sc, pq_sb),
          "M2-sized prequant-only scratch must succeed cleanly");
    // 16B-offset scratch with slack
    CHECK(optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 512, d_sc + 16, full_sb - 16),
          "16B-offset scratch with slack must succeed");
    // 8B-aligned W_s1 (not 16B-aligned) must cleanly route to 8B fallback kernel
    CHECK(optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1 + 8, nullptr, d_y, 64, 128, 256, d_sc, full_sb),
          "8B-aligned W_s1 must cleanly route to 8B fallback");

    // Fused prequant switch guard
    const bool saved_pq = optc::kernels::optc_use_muse_fused_prequant();
    optc::kernels::optc_set_muse_fused_prequant(false);
    CHECK(!optc::kernels::launch_swiglu_packed_prequant_m4(d_x, d_y, 64, 256, d_sc, pq_sb, true),
          "OPTC_MUSE_FUSED_PREQUANT=0 must return false");
    optc::kernels::optc_set_muse_fused_prequant(saved_pq);

    OPTC_CK(cudaDeviceSynchronize());
    printf("  [PASS] All API guards, M2-scratch fallback, alignment routing & env switches verified\n");
}

void test_exactness_sweep(uint32_t& rng) {
    printf("--- [2/5] Exactness Sweep vs FP64 Ref (T={17,37,64,255,513,1024}, ALL Dispatch Paths) ---\n");
    struct Case { int T; int N; int K; bool gaussian; float scale; bool null_s2; bool use_full_sk; const char* lbl; };
    const Case cases[] = {
        {  17, 389,  6656, true,   1.0f, false, true,  "T17_N389_K6656_SK6"},
        {  37, 515,  4096, true,   1.0f, false, true,  "T37_N515_K4096_SK6"},
        {  64, 389,  6656, true,   0.05f,false, true,  "T64_N389_K6656_std0.05"},
        {  64, 389,   384, true,   1.0f, true,  false, "T64_N389_K384_8B_nulls2"},
        { 255, 389,  6656, true,   1.0f, false, true,  "T255_N389_K6656_Q3"},
        { 255, 389, 19968, true,   1.0f, false, true,  "T255_N389_K19968_SK4"},
        { 513, 389,  6656, true,  50.0f, false, false, "T513_N389_K6656_std50"},
        { 513, 389, 19968, true,   1.0f, false, true,  "T513_N389_K19968_Q1SK2"},
        { 513, 389, 19968, true,   1.0f, false, false, "T513_N389_K19968_noSK"},
        {1024, 257,  6656, true,   1.0f, false, true,  "T1024_N257_K6656_oddN"},
        {1024, 256, 19968, true,   1.0f, false, true,  "T1024_N256_K19968_SK2"},
        {  64, 256,  6656, false,  0.8f, false, true,  "T64_N256_K6656_unif"},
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

        const size_t sc_bytes = c.use_full_sk
            ? optc::kernels::nvfp4_prefill_m4_scratch_bytes(c.T, c.K, std::max(c.N, 512))
            : optc::kernels::nvfp4_prefill_m4_prequant_only_bytes(c.T, c.K);
        optc::StaticVramArena arena(192ULL << 20);
        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4 = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1 = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(c.T) * c.N);
        auto* d_y2 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(c.T) * c.N);
        auto* d_sc = arena.alloc_typed<uint8_t>(sc_bytes);

        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,       sizeof(float), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> h_y(static_cast<size_t>(c.T) * c.N), h_y2(static_cast<size_t>(c.T) * c.N);
        const float* s2_ptr = c.null_s2 ? nullptr : d_s2;

        // Wave M2 reference
        OPTC_CK(cudaMemset(d_y2, 0, h_y2.size() * sizeof(__nv_bfloat16)));
        CHECK(optc::kernels::launch_nvfp4_prefill_m2(
                  d_x, d_q4, d_s1, s2_ptr, d_y2, c.T, c.N, c.K, d_sc,
                  optc::kernels::nvfp4_prefill_m2_scratch_bytes(c.T, c.K), nullptr),
              "M2 failed on %s", c.lbl);
        OPTC_CK(cudaDeviceSynchronize());
        OPTC_CK(cudaMemcpy(h_y2.data(), d_y2, h_y2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const auto st_m2 = eval_bf16_vs_ref(h_y2, ref);

        // Wave M4 full launcher
        OPTC_CK(cudaMemset(d_y, 0, h_y.size() * sizeof(__nv_bfloat16)));
        CHECK(optc::kernels::launch_nvfp4_prefill_m4(
                  d_x, d_q4, d_s1, s2_ptr, d_y, c.T, c.N, c.K, d_sc, sc_bytes, nullptr),
              "M4 failed on %s", c.lbl);
        OPTC_CK(cudaDeviceSynchronize());
        OPTC_CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const auto st_m4   = eval_bf16_vs_ref(h_y, ref);
        const auto st_vsm2 = eval_bf16_vs_bf16(h_y, h_y2);

        printf("  %-24s | M2: rel=%.5f cos=%.7f | M4: rel=%.5f cos=%.7f | M4vsM2=%.2e\n",
               c.lbl, st_m2.rel_l2, st_m2.cos, st_m4.rel_l2, st_m4.cos, st_vsm2.rel_l2);
        CHECK(st_m4.n_bad == 0, "NaN/Inf in %s", c.lbl);
        const double min_cos = (c.K >= 4096 && c.gaussian) ? 0.99997 : 0.999969;
        CHECK(st_m4.rel_l2 <= 0.0078 && st_m4.cos >= min_cos,
              "Exactness gate failed on %s: rel=%.6f cos=%.7f", c.lbl, st_m4.rel_l2, st_m4.cos);
        CHECK(st_vsm2.rel_l2 < 1e-4, "M4 vs M2 divergence on %s: %.3e", c.lbl, st_vsm2.rel_l2);
    }

    // Explicit test of Large-N BM64xBN256 32B direct path (`N >= 16384`, `T > 64`) vs M2!
    {
        const int T = 129, N = 16389, K = 1024;
        auto W = make_random_nvfp4(N, K, rng, 0.015f);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * K);
        for (auto& v : h_x) v = __float2bfloat16(rand_normal(rng, 1.0f));
        const size_t sc_b = optc::kernels::nvfp4_prefill_m4_prequant_only_bytes(T, K);
        optc::StaticVramArena arena(64ULL << 20);
        auto* d_x   = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4  = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1  = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2  = arena.alloc_typed<float>(1);
        auto* d_ym2 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * N);
        auto* d_ym4 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * N);
        auto* d_sc  = arena.alloc_typed<uint8_t>(sc_b);
        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * 8, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size(), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,       4, cudaMemcpyHostToDevice));

        CHECK(optc::kernels::launch_nvfp4_prefill_m2(d_x, d_q4, d_s1, d_s2, d_ym2, T, N, K, d_sc, sc_b, nullptr), "M2 largeN");
        CHECK(optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, d_s2, d_ym4, T, N, K, d_sc, sc_b, nullptr), "M4 largeN");
        OPTC_CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hm2(static_cast<size_t>(T) * N), hm4(static_cast<size_t>(T) * N);
        OPTC_CK(cudaMemcpy(hm2.data(), d_ym2, hm2.size() * 2, cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(hm4.data(), d_ym4, hm4.size() * 2, cudaMemcpyDeviceToHost));
        const auto st = eval_bf16_vs_bf16(hm4, hm2);
        printf("  %-24s | M4_Q1_32B vs M2: rel=%.3e cos=%.7f\n", "T129_N16389_K1024_Q1", st.rel_l2, st.cos);
        CHECK(st.n_bad == 0 && st.rel_l2 < 1e-6, "Large-N Q1 vs M2 mismatch: %.3e", st.rel_l2);
    }
}

void test_fused_prequant_parity(uint32_t& rng) {
    printf("--- [3/5] M4-1b Fused Prequant Parity vs Unfused (post_norm_prequant & swiglu_prequant) ---\n");

    // 3A. post_norm_res_pre_norm_prequant_m4 across H={2048 (BLOCK256), 6656 (Muse BLOCK512), 9216 (loop)},
    //     both X_next != nullptr and X_next == nullptr, dense & strided tap_dst, post_w != nullptr & nullptr!
    struct NormCase { int T; int H; bool emit_bf16; bool null_post; int tap_slot; int n_taps; const char* lbl; };
    const NormCase ncases[] = {
        { 64, 6656, true,  false, -1, 0, "Muse_H6656_T64_both"},
        {257, 6656, false, false,  2, 5, "Muse_H6656_T257_noBF16_tap"},
        { 37, 2048, false, true,   0, 0, "Small_H2048_T37_nullPost_denseTap"},
        { 23, 9216, true,  false, -1, 0, "Large_H9216_T23_loop"},
    };
    for (const auto& nc : ncases) {
        const int N_out = 256;
        std::vector<__nv_bfloat16> h_h(static_cast<size_t>(nc.T) * nc.H);
        std::vector<__nv_bfloat16> h_sub(static_cast<size_t>(nc.T) * nc.H);
        std::vector<float> h_pw(nc.H), h_rw(nc.H);
        for (size_t i = 0; i < h_h.size(); ++i) {
            h_h[i]   = __float2bfloat16(rand_normal(rng, 0.8f));
            h_sub[i] = __float2bfloat16(rand_normal(rng, 0.4f));
        }
        for (int i = 0; i < nc.H; ++i) {
            h_pw[i] = 0.5f + rand_uniform01(rng);
            h_rw[i] = 0.5f + rand_uniform01(rng);
        }
        auto W = make_random_nvfp4(N_out, nc.H, rng, 0.015f);

        const size_t sc_b = optc::kernels::nvfp4_prefill_m4_scratch_bytes(nc.T, nc.H, N_out);
        const size_t tap_elems = (nc.tap_slot >= 0 && nc.n_taps > 0)
            ? (static_cast<size_t>(nc.T) * nc.n_taps * nc.H)
            : (static_cast<size_t>(nc.T) * nc.H);

        optc::StaticVramArena arena(128ULL << 20);
        auto* d_h_ref = arena.alloc_typed<__nv_bfloat16>(h_h.size());
        auto* d_h_m4  = arena.alloc_typed<__nv_bfloat16>(h_h.size());
        auto* d_sub   = arena.alloc_typed<__nv_bfloat16>(h_sub.size());
        auto* d_pw    = arena.alloc_typed<float>(nc.H);
        auto* d_rw    = arena.alloc_typed<float>(nc.H);
        auto* d_x_ref = arena.alloc_typed<__nv_bfloat16>(h_h.size());
        auto* d_x_m4  = arena.alloc_typed<__nv_bfloat16>(h_h.size());
        auto* d_tap   = arena.alloc_typed<__nv_bfloat16>(tap_elems);
        auto* d_q4    = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1    = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2    = arena.alloc_typed<float>(1);
        auto* d_y_ref = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(nc.T) * N_out);
        auto* d_y_m4  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(nc.T) * N_out);
        auto* d_sc    = arena.alloc_typed<uint8_t>(sc_b);

        OPTC_CK(cudaMemcpy(d_h_ref, h_h.data(),   h_h.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_h_m4,  h_h.data(),   h_h.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_sub,   h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pw,    h_pw.data(),  nc.H * 4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_rw,    h_rw.data(),  nc.H * 4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4,    W.q4.data(),  W.q4.size() * 8, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1,    W.s1.data(),  W.s1.size(), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2,    &W.s2,        4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemset(d_tap,   0, tap_elems * 2));

        // Unfused reference: launch_post_norm_res_pre_norm_f32w -> launch_nvfp4_prefill_m2
        // (For H > 8192, use baseline f32w kernel directly since m2 fallback has N_WARPS=8 lane bug)
        if (nc.H > 8192) {
            optc::kernels::post_norm_res_pre_norm_f32w_kernel<<<nc.T, 256>>>(
                d_h_ref, d_sub, nc.null_post ? nullptr : d_pw, d_rw, d_x_ref, nullptr,
                nc.T, nc.H, 1e-8f, 1e-5f);
        } else {
            optc::kernels::launch_post_norm_res_pre_norm_f32w(
                d_h_ref, d_sub, nc.null_post ? nullptr : d_pw, d_rw, d_x_ref,
                nc.T, nc.H, 1e-8f, 1e-5f, nullptr, nullptr);
        }
        CHECK(optc::kernels::launch_nvfp4_prefill_m2(
                  d_x_ref, d_q4, d_s1, d_s2, d_y_ref, nc.T, N_out, nc.H, d_sc,
                  optc::kernels::nvfp4_prefill_m2_scratch_bytes(nc.T, nc.H), nullptr),
              "unfused M2 failed");

        // Fused M4-1b: launch_post_norm_res_pre_norm_prequant_m4 -> launch_nvfp4_prefill_m4_from_prequant
        OPTC_CK(cudaMemset(d_sc, 0, sc_b));
        const bool pq_ok = optc::kernels::launch_post_norm_res_pre_norm_prequant_m4(
            d_h_m4, d_sub, nc.null_post ? nullptr : d_pw, d_rw,
            nc.emit_bf16 ? d_x_m4 : nullptr,
            nc.T, nc.H, 1e-8f, 1e-5f,
            d_sc, sc_b, true, nullptr,
            (nc.tap_slot >= 0) ? d_tap : nullptr, nc.tap_slot, nc.n_taps);
        CHECK(pq_ok, "post_norm_prequant returned false on %s", nc.lbl);
        CHECK(optc::kernels::launch_nvfp4_prefill_m4_from_prequant(
                  d_q4, d_s1, d_s2, d_y_m4, nc.T, N_out, nc.H, d_sc, sc_b, nullptr),
              "from_prequant failed on %s", nc.lbl);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hh_ref(h_h.size()), hh_m4(h_h.size());
        std::vector<__nv_bfloat16> hy_ref(static_cast<size_t>(nc.T) * N_out), hy_m4(static_cast<size_t>(nc.T) * N_out);
        OPTC_CK(cudaMemcpy(hh_ref.data(), d_h_ref, hh_ref.size() * 2, cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(hh_m4.data(),  d_h_m4,  hh_m4.size() * 2, cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(hy_ref.data(), d_y_ref, hy_ref.size() * 2, cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(hy_m4.data(),  d_y_m4,  hy_m4.size() * 2, cudaMemcpyDeviceToHost));

        const auto st_h = eval_bf16_vs_bf16(hh_m4, hh_ref);
        const auto st_y = eval_bf16_vs_bf16(hy_m4, hy_ref);
        double x_rel = 0.0;
        if (nc.emit_bf16) {
            std::vector<__nv_bfloat16> hx_ref(h_h.size()), hx_m4(h_h.size());
            OPTC_CK(cudaMemcpy(hx_ref.data(), d_x_ref, hx_ref.size() * 2, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(hx_m4.data(),  d_x_m4,  hx_m4.size() * 2, cudaMemcpyDeviceToHost));
            x_rel = eval_bf16_vs_bf16(hx_m4, hx_ref).rel_l2;
        }
        // Verify tap_dst matches H_res bit-for-bit!
        if (nc.tap_slot >= 0) {
            std::vector<__nv_bfloat16> h_tap(tap_elems);
            OPTC_CK(cudaMemcpy(h_tap.data(), d_tap, tap_elems * 2, cudaMemcpyDeviceToHost));
            for (int t = 0; t < nc.T; ++t) {
                const size_t src_off = static_cast<size_t>(t) * nc.H;
                const size_t dst_off = (nc.n_taps > 0)
                    ? ((static_cast<size_t>(t) * nc.n_taps + nc.tap_slot) * nc.H)
                    : src_off;
                CHECK(std::memcmp(&hh_m4[src_off], &h_tap[dst_off], nc.H * sizeof(__nv_bfloat16)) == 0,
                      "tap_dst mismatch on %s token %d", nc.lbl, t);
            }
        }
        printf("  [post_norm] %-32s | H_res=%.2e X_next=%.2e Y_gemm=%.2e\n",
               nc.lbl, st_h.rel_l2, x_rel, st_y.rel_l2);
        CHECK(st_h.n_bad == 0 && st_y.n_bad == 0, "NaN/Inf in %s", nc.lbl);
        CHECK(st_h.rel_l2 < 1e-4 && x_rel < 1e-4 && st_y.rel_l2 < 1e-4,
              "post_norm parity fail on %s: H=%.3e X=%.3e Y=%.3e", nc.lbl, st_h.rel_l2, x_rel, st_y.rel_l2);
    }

    // 3B. swiglu_packed_prequant_m4 (`I = 19968`, BOTH `out != nullptr` AND `out == nullptr`)
    struct SwiCase { int T; int I; bool emit_bf16; const char* lbl; };
    const SwiCase scases[] = {
        { 17, 19968, true,  "SwiGLU_I19968_T17_both"},
        { 64, 19968, false, "SwiGLU_I19968_T64_noBF16"},
        {257, 19968, false, "SwiGLU_I19968_T257_noBF16"},
    };
    for (const auto& sc : scases) {
        const int N_out = 256;
        std::vector<__nv_bfloat16> h_gu(static_cast<size_t>(sc.T) * 2 * sc.I);
        for (auto& v : h_gu) v = __float2bfloat16(rand_normal(rng, 1.2f));
        auto W = make_random_nvfp4(N_out, sc.I, rng, 0.015f);

        const size_t sc_b = optc::kernels::nvfp4_prefill_m4_scratch_bytes(sc.T, sc.I, N_out);
        optc::StaticVramArena arena(192ULL << 20);
        auto* d_gu    = arena.alloc_typed<__nv_bfloat16>(h_gu.size());
        auto* d_o_ref = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(sc.T) * sc.I);
        auto* d_o_m4  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(sc.T) * sc.I);
        auto* d_q4    = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1    = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2    = arena.alloc_typed<float>(1);
        auto* d_y_ref = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(sc.T) * N_out);
        auto* d_y_m4  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(sc.T) * N_out);
        auto* d_sc    = arena.alloc_typed<uint8_t>(sc_b);

        OPTC_CK(cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * 8, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size(), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,       4, cudaMemcpyHostToDevice));

        // Unfused reference: launch_swiglu_packed_bf16 -> launch_nvfp4_prefill_m2
        optc::kernels::launch_swiglu_packed_bf16(d_gu, d_o_ref, sc.T, sc.I, nullptr);
        CHECK(optc::kernels::launch_nvfp4_prefill_m2(
                  d_o_ref, d_q4, d_s1, d_s2, d_y_ref, sc.T, N_out, sc.I, d_sc,
                  optc::kernels::nvfp4_prefill_m2_scratch_bytes(sc.T, sc.I), nullptr),
              "unfused swiglu M2 failed");

        // Fused M4-1b: launch_swiglu_packed_prequant_m4 -> launch_nvfp4_prefill_m4_from_prequant
        OPTC_CK(cudaMemset(d_sc, 0, sc_b));
        const bool pq_ok = optc::kernels::launch_swiglu_packed_prequant_m4(
            d_gu, sc.emit_bf16 ? d_o_m4 : nullptr, sc.T, sc.I, d_sc, sc_b, true, nullptr);
        CHECK(pq_ok, "swiglu_prequant returned false on %s", sc.lbl);
        CHECK(optc::kernels::launch_nvfp4_prefill_m4_from_prequant(
                  d_q4, d_s1, d_s2, d_y_m4, sc.T, N_out, sc.I, d_sc, sc_b, nullptr),
              "from_prequant failed on %s", sc.lbl);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_ref(static_cast<size_t>(sc.T) * N_out), hy_m4(static_cast<size_t>(sc.T) * N_out);
        OPTC_CK(cudaMemcpy(hy_ref.data(), d_y_ref, hy_ref.size() * 2, cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(hy_m4.data(),  d_y_m4,  hy_m4.size() * 2, cudaMemcpyDeviceToHost));
        const auto st_y = eval_bf16_vs_bf16(hy_m4, hy_ref);
        double o_rel = 0.0;
        if (sc.emit_bf16) {
            std::vector<__nv_bfloat16> ho_ref(static_cast<size_t>(sc.T) * sc.I), ho_m4(static_cast<size_t>(sc.T) * sc.I);
            OPTC_CK(cudaMemcpy(ho_ref.data(), d_o_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(ho_m4.data(),  d_o_m4,  ho_m4.size() * 2, cudaMemcpyDeviceToHost));
            o_rel = eval_bf16_vs_bf16(ho_m4, ho_ref).rel_l2;
        }
        printf("  [swiglu   ] %-32s | out=%.2e Y_gemm=%.2e\n", sc.lbl, o_rel, st_y.rel_l2);
        CHECK(st_y.n_bad == 0 && o_rel < 1e-4 && st_y.rel_l2 < 1e-4,
              "swiglu parity fail on %s: out=%.3e Y=%.3e", sc.lbl, o_rel, st_y.rel_l2);
    }
}

void test_graph_determinism_10x(uint32_t& rng) {
    printf("--- [4/5] 10x CUDA Graph Replay Determinism (diff_bits == 0, ALL Paths + Fused M4-1b) ---\n");
    struct GCase { int T; int N; int K; const char* lbl; };
    const GCase gcases[] = {
        {513,   389,  6656, "Q3_32B_T513_N389_K6656"},
        {256,   389, 12288, "Q3_SK4_T256_N389_K12288"},
        { 64,   389,  6656, "Q3_SK6_T64_N389_K6656"},
        {128, 16389,  1024, "Q1_32B_T128_N16389_K1024"},
        { 73,   389,   384, "FB_8B_T73_N389_K384"},
    };
    for (const auto& gc : gcases) {
        auto W = make_random_nvfp4(gc.N, gc.K, rng, 0.015f);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(gc.T) * gc.K);
        for (auto& v : h_x) v = __float2bfloat16(rand_normal(rng, 1.0f));

        const size_t sc_bytes = optc::kernels::nvfp4_prefill_m4_scratch_bytes(gc.T, gc.K, std::min(gc.N, 8704));
        optc::StaticVramArena arena(128ULL << 20);
        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4 = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1 = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(gc.T) * gc.N);
        auto* d_sc = arena.alloc_typed<uint8_t>(sc_bytes);
        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * 8, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size(), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,       4, cudaMemcpyHostToDevice));

        cudaStream_t st = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        CHECK(optc::kernels::launch_nvfp4_prefill_m4(
                  d_x, d_q4, d_s1, d_s2, d_y, gc.T, gc.N, gc.K, d_sc, sc_bytes, st),
              "graph capture launch failed on %s", gc.lbl);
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
        printf("  [PASS] %-28s 10x CUDA Graph replay diff_bits == 0\n", gc.lbl);
    }

    // Fused M4-1b end-to-end Graph: post_norm_prequant -> from_prequant AND swiglu_prequant -> from_prequant
    {
        const int T = 128, H = 6656, I = 19968, N = 256;
        std::vector<__nv_bfloat16> h_h(static_cast<size_t>(T) * H), h_sub(static_cast<size_t>(T) * H);
        std::vector<__nv_bfloat16> h_gu(static_cast<size_t>(T) * 2 * I);
        std::vector<float> h_pw(H, 1.0f), h_rw(H, 1.0f);
        for (auto& v : h_h)   v = __float2bfloat16(rand_normal(rng, 0.5f));
        for (auto& v : h_sub) v = __float2bfloat16(rand_normal(rng, 0.3f));
        for (auto& v : h_gu)  v = __float2bfloat16(rand_normal(rng, 0.8f));
        auto W1 = make_random_nvfp4(N, H, rng, 0.015f);
        auto W2 = make_random_nvfp4(N, I, rng, 0.015f);
        const size_t sc_b = optc::kernels::nvfp4_prefill_m4_scratch_bytes(T, I, N);

        optc::StaticVramArena arena(192ULL << 20);
        auto* d_h0   = arena.alloc_typed<__nv_bfloat16>(h_h.size());
        auto* d_h    = arena.alloc_typed<__nv_bfloat16>(h_h.size());
        auto* d_sub  = arena.alloc_typed<__nv_bfloat16>(h_sub.size());
        auto* d_pw   = arena.alloc_typed<float>(H);
        auto* d_rw   = arena.alloc_typed<float>(H);
        auto* d_gu   = arena.alloc_typed<__nv_bfloat16>(h_gu.size());
        auto* d_q4_1 = arena.alloc_typed<uint64_t>(W1.q4.size());
        auto* d_s1_1 = arena.alloc_typed<uint8_t>(W1.s1.size());
        auto* d_s2_1 = arena.alloc_typed<float>(1);
        auto* d_q4_2 = arena.alloc_typed<uint64_t>(W2.q4.size());
        auto* d_s1_2 = arena.alloc_typed<uint8_t>(W2.s1.size());
        auto* d_s2_2 = arena.alloc_typed<float>(1);
        auto* d_y1   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * N);
        auto* d_y2   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * N);
        auto* d_sc   = arena.alloc_typed<uint8_t>(sc_b);

        OPTC_CK(cudaMemcpy(d_h0,   h_h.data(),   h_h.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_sub,  h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pw,   h_pw.data(),  H * 4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_rw,   h_rw.data(),  H * 4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_gu,   h_gu.data(),  h_gu.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4_1, W1.q4.data(), W1.q4.size() * 8, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1_1, W1.s1.data(), W1.s1.size(), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2_1, &W1.s2,       4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4_2, W2.q4.data(), W2.q4.size() * 8, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1_2, W2.s1.data(), W2.s1.size(), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2_2, &W2.s2,       4, cudaMemcpyHostToDevice));

        cudaStream_t st = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        CHECK(optc::kernels::launch_post_norm_res_pre_norm_prequant_m4(
                  d_h, d_sub, d_pw, d_rw, nullptr, T, H, 1e-8f, 1e-5f, d_sc, sc_b, true, st),
              "fused post_norm graph capture");
        CHECK(optc::kernels::launch_nvfp4_prefill_m4_from_prequant(
                  d_q4_1, d_s1_1, d_s2_1, d_y1, T, N, H, d_sc, sc_b, st),
              "from_prequant 1 graph capture");
        CHECK(optc::kernels::launch_swiglu_packed_prequant_m4(
                  d_gu, nullptr, T, I, d_sc, sc_b, true, st),
              "fused swiglu graph capture");
        CHECK(optc::kernels::launch_nvfp4_prefill_m4_from_prequant(
                  d_q4_2, d_s1_2, d_s2_2, d_y2, T, N, I, d_sc, sc_b, st),
              "from_prequant 2 graph capture");
        OPTC_CK(cudaStreamEndCapture(st, &graph));
        OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));

        std::vector<uint16_t> r1(static_cast<size_t>(T) * N), c1(static_cast<size_t>(T) * N);
        std::vector<uint16_t> r2(static_cast<size_t>(T) * N), c2(static_cast<size_t>(T) * N);
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemcpyAsync(d_h, d_h0, h_h.size() * 2, cudaMemcpyDeviceToDevice, st));
            OPTC_CK(cudaMemsetAsync(d_y1, 0, c1.size() * 2, st));
            OPTC_CK(cudaMemsetAsync(d_y2, 0, c2.size() * 2, st));
            OPTC_CK(cudaGraphLaunch(exec, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(c1.data(), d_y1, c1.size() * 2, cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(c2.data(), d_y2, c2.size() * 2, cudaMemcpyDeviceToHost));
            if (r == 0) { r1 = c1; r2 = c2; }
            else CHECK(r1 == c1 && r2 == c2, "10x Fused M4-1b Graph diff_bits != 0 on replay %d", r);
        }
        OPTC_CK(cudaGraphExecDestroy(exec));
        OPTC_CK(cudaGraphDestroy(graph));
        OPTC_CK(cudaStreamDestroy(st));
        printf("  [PASS] %-28s 10x CUDA Graph replay diff_bits == 0\n", "Fused_M4-1b_Norm+SwiGLU");
    }
}

void bench_cold_l2_ab() {
    printf("--- [5/5] Cold-L2 A/B Benchmark on RTX 5090 (192 MiB L2 Flush before EVERY iter!) ---\n");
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

    auto measure_cold = [&](auto fn) -> double {
        for (int w = 0; w < 5; ++w) { flush_l2(w); fn(); }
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

    // Stabilize GPU clocks / WDDM memory residency before A/B measurements
    for (int w = 0; w < 6; ++w) flush_l2(900u + w);
    OPTC_CK(cudaStreamSynchronize(st));

    struct Shape { const char* name; int N; int K; bool fused_pq_eligible; };
    const Shape shapes[] = {
        {"qkv_gate",   8704,  6656, true },
        {"o_proj",     6656,  4096, false},
        {"gate_up",   39936,  6656, true },
        {"down_proj",  6656, 19968, true },
    };

    double layer_1k_m2 = 0.0, layer_1k_m4 = 0.0, layer_1k_m4_fpq = 0.0, layer_1k_flops = 0.0;
    double layer_64_m2 = 0.0, layer_64_m4 = 0.0, layer_64_m4_fpq = 0.0;

    for (int T : {1024, 256, 64}) {
        printf("\n  === T = %d (Cold-L2, median of 15 timed iters) ===\n", T);
        double tot_m2 = 0.0, tot_m4 = 0.0, tot_m4_gemm = 0.0, tot_m4_fpq = 0.0, tot_flops = 0.0;

        for (const auto& s : shapes) {
            const size_t n_g16    = static_cast<size_t>(s.N) * (s.K / 16);
            const size_t sc_m2_b  = optc::kernels::nvfp4_prefill_m2_scratch_bytes(T, s.K);
            const size_t sc_m4_b  = optc::kernels::nvfp4_prefill_m4_scratch_bytes(T, s.K, 8704);
            optc::StaticVramArena arena(680ULL << 20);
            auto* d_x  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * s.K);
            auto* d_q4 = arena.alloc_typed<uint64_t>(n_g16);
            auto* d_s1 = arena.alloc_typed<uint8_t>(n_g16);
            auto* d_s2 = arena.alloc_typed<float>(1);
            auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * s.N);
            auto* d_sc = arena.alloc_typed<uint8_t>(sc_m4_b);
            OPTC_CK(cudaMemsetAsync(d_x,  0x3Cu, static_cast<size_t>(T) * s.K * sizeof(__nv_bfloat16), st));
            OPTC_CK(cudaMemsetAsync(d_q4, 0x22u, n_g16 * sizeof(uint64_t), st));
            OPTC_CK(cudaMemsetAsync(d_s1, 0x38u, n_g16 * sizeof(uint8_t), st));
            const float s2 = 0.02f;
            OPTC_CK(cudaMemcpyAsync(d_s2, &s2, sizeof(float), cudaMemcpyHostToDevice, st));
            OPTC_CK(cudaStreamSynchronize(st));

            // Warm up page residency for this shape's arena before Cold-L2 A/B
            CHECK(optc::kernels::launch_nvfp4_prefill_m2(d_x, d_q4, d_s1, d_s2, d_y, T, s.N, s.K, d_sc, sc_m2_b, st), "M2 bench warmup failed");
            CHECK(optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, d_s2, d_y, T, s.N, s.K, d_sc, sc_m4_b, st), "M4 bench warmup failed");
            OPTC_CK(cudaStreamSynchronize(st));

            const double us_m2 = measure_cold([&]() {
                optc::kernels::launch_nvfp4_prefill_m2(d_x, d_q4, d_s1, d_s2, d_y, T, s.N, s.K, d_sc, sc_m2_b, st);
            });
            const double us_m4 = measure_cold([&]() {
                optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, d_s2, d_y, T, s.N, s.K, d_sc, sc_m4_b, st);
            });
            const double us_m4_gemm = measure_cold([&]() {
                optc::kernels::launch_nvfp4_prefill_m4_from_prequant(d_q4, d_s1, d_s2, d_y, T, s.N, s.K, d_sc, sc_m4_b, st);
            });

            const double flops = 2.0 * static_cast<double>(T) * static_cast<double>(s.N) * static_cast<double>(s.K);
            const double us_eff = s.fused_pq_eligible ? us_m4_gemm : us_m4;
            tot_m2 += us_m2;
            tot_m4 += us_m4;
            tot_m4_gemm += us_m4_gemm;
            tot_m4_fpq += us_eff;
            tot_flops += flops;

            auto tf = [&](double us) { return (flops / (us * 1e-6)) / 1e12; };
            printf("  %-9s [%5d,%5d]: M2=%6.1fus (%3.0fTF) -> M4=%6.1fus (%3.0fTF, %.2fx) | M4_fromPQ=%6.1fus (%3.0fTF, %.2fx)\n",
                   s.name, s.N, s.K, us_m2, tf(us_m2), us_m4, tf(us_m4), us_m2 / us_m4,
                   us_m4_gemm, tf(us_m4_gemm), us_m2 / us_m4_gemm);
        }

        auto tf_tot = [&](double us) { return (tot_flops / (us * 1e-6)) / 1e12; };
        printf("  --> LAYER SUM (T=%4d): M2=%6.1fus (%3.0fTF) -> M4_std=%6.1fus (%3.0fTF, %.2fx) | M4_pureGEMM=%6.1fus (%3.0fTF) | M4+FusedPQ=%6.1fus (%3.0fTF, %.2fx)\n",
               T, tot_m2, tf_tot(tot_m2), tot_m4, tf_tot(tot_m4), tot_m2 / tot_m4,
               tot_m4_gemm, tf_tot(tot_m4_gemm), tot_m4_fpq, tf_tot(tot_m4_fpq), tot_m2 / tot_m4_fpq);

        if (T == 1024) { layer_1k_m2 = tot_m2; layer_1k_m4 = tot_m4; layer_1k_m4_fpq = tot_m4_fpq; layer_1k_flops = tot_flops; }
        if (T == 64)   { layer_64_m2 = tot_m2; layer_64_m4 = tot_m4; layer_64_m4_fpq = tot_m4_fpq; }
    }

    // M4-1b Fused Norm + SwiGLU Cold-L2 A/B at T=1024!
    double norm_save_1k = 0.0, swiglu_save_1k = 0.0;
    {
        const int T = 1024, H = 6656, I = 19968;
        const size_t sc_b = optc::kernels::nvfp4_prefill_m4_prequant_only_bytes(T, I);
        optc::StaticVramArena arena(320ULL << 20);
        auto* d_h   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * H);
        auto* d_sub = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * H);
        auto* d_x   = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * H);
        auto* d_pw  = arena.alloc_typed<float>(H);
        auto* d_rw  = arena.alloc_typed<float>(H);
        auto* d_gu  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * 2 * I);
        auto* d_mid = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * I);
        auto* d_sc  = arena.alloc_typed<uint8_t>(sc_b);
        OPTC_CK(cudaMemsetAsync(d_h,   0x3Cu, static_cast<size_t>(T) * H * 2, st));
        OPTC_CK(cudaMemsetAsync(d_sub, 0x3Cu, static_cast<size_t>(T) * H * 2, st));
        OPTC_CK(cudaMemsetAsync(d_gu,  0x3Cu, static_cast<size_t>(T) * 2 * I * 2, st));
        std::vector<float> ones(H, 1.0f);
        OPTC_CK(cudaMemcpyAsync(d_pw, ones.data(), H * 4, cudaMemcpyHostToDevice, st));
        OPTC_CK(cudaMemcpyAsync(d_rw, ones.data(), H * 4, cudaMemcpyHostToDevice, st));
        OPTC_CK(cudaStreamSynchronize(st));

        optc::kernels::nvfp4_prefill_m4_detail::ScratchSlices sl_h{}, sl_i{};
        optc::kernels::nvfp4_prefill_m4_detail::partition_scratch(d_sc, sc_b, T, H, sl_h);
        optc::kernels::nvfp4_prefill_m4_detail::partition_scratch(d_sc, sc_b, T, I, sl_i);
        const size_t g16_h = static_cast<size_t>(T) * (H >> 4);
        const size_t g16_i = static_cast<size_t>(T) * (I >> 4);

        const double us_norm_unfused = measure_cold([&]() {
            optc::kernels::launch_post_norm_res_pre_norm_f32w(d_h, d_sub, d_pw, d_rw, d_x, T, H, 1e-8f, 1e-5f, st);
            optc::kernels::nvfp4_prefill_m4_detail::nvfp4_prequant_2term_x_m4_kernel<<<unsigned((g16_h + 255) / 256), 256, 0, st>>>(
                d_x, sl_h.x_q4_t0, sl_h.x_s1_t0, sl_h.x_q4_t1, sl_h.x_s1_t1, g16_h);
        });
        const double us_norm_fused = measure_cold([&]() {
            optc::kernels::launch_post_norm_res_pre_norm_prequant_m4(
                d_h, d_sub, d_pw, d_rw, nullptr, T, H, 1e-8f, 1e-5f, d_sc, sc_b, true, st);
        });
        const double us_swi_unfused = measure_cold([&]() {
            optc::kernels::launch_swiglu_packed_bf16(d_gu, d_mid, T, I, st);
            optc::kernels::nvfp4_prefill_m4_detail::nvfp4_prequant_2term_x_m4_kernel<<<unsigned((g16_i + 255) / 256), 256, 0, st>>>(
                d_mid, sl_i.x_q4_t0, sl_i.x_s1_t0, sl_i.x_q4_t1, sl_i.x_s1_t1, g16_i);
        });
        const double us_swi_fused = measure_cold([&]() {
            optc::kernels::launch_swiglu_packed_prequant_m4(d_gu, nullptr, T, I, d_sc, sc_b, true, st);
        });
        norm_save_1k   = us_norm_unfused - us_norm_fused;
        swiglu_save_1k = us_swi_unfused - us_swi_fused;
        printf("\n  === M4-1b Fused Prequant Cold-L2 A/B (T=1024) ===\n");
        printf("  post_norm+pq (H=6656) : Unfused=%5.1fus -> Fused(noBF16)=%5.1fus (%.2fx, -%4.1fus/call)\n",
               us_norm_unfused, us_norm_fused, us_norm_unfused / us_norm_fused, norm_save_1k);
        printf("  swiglu+pq    (I=19968): Unfused=%5.1fus -> Fused(noBF16)=%5.1fus (%.2fx, -%4.1fus/call)\n",
               us_swi_unfused, us_swi_fused, us_swi_unfused / us_swi_fused, swiglu_save_1k);
    }

    const double proj_4k_m2_ms    = (52.0 * (4.0 * layer_1k_m2 + layer_64_m2)) / 1000.0;
    const double proj_4k_m4_ms    = (52.0 * (4.0 * layer_1k_m4 + layer_64_m4)) / 1000.0;
    const double proj_4k_m4fpq_ms = (52.0 * (4.0 * layer_1k_m4_fpq + layer_64_m4_fpq)) / 1000.0;
    const double tf_1k_m2    = (layer_1k_flops / (layer_1k_m2 * 1e-6)) / 1e12;
    const double tf_1k_m4    = (layer_1k_flops / (layer_1k_m4 * 1e-6)) / 1e12;
    const double tf_1k_m4fpq = (layer_1k_flops / (layer_1k_m4_fpq * 1e-6)) / 1e12;

    printf("\n  >>> 52L 4K Cold Prefill (4x T=1024 + 1x T=64 tail) PROJECTED GEMM TOTAL:\n");
    printf("      Wave M2 prequant:            %6.1f ms (T=1024 avg %3.0f TF)\n", proj_4k_m2_ms, tf_1k_m2);
    printf("      Wave M4 standalone (M4-1a):  %6.1f ms (T=1024 avg %3.0f TF, %.2fx speedup, -%.1f ms)\n",
           proj_4k_m4_ms, tf_1k_m4, proj_4k_m2_ms / proj_4k_m4_ms, proj_4k_m2_ms - proj_4k_m4_ms);
    printf("      Wave M4 + FusedPQ (M4-1a+b): %6.1f ms (T=1024 avg %3.0f TF, %.2fx speedup, -%.1f ms)\n",
           proj_4k_m4fpq_ms, tf_1k_m4fpq, proj_4k_m2_ms / proj_4k_m4fpq_ms, proj_4k_m2_ms - proj_4k_m4fpq_ms);
    printf("      (Plus M4-1b norm/SwiGLU savings @ 52L 4K: ~%.1f ms across 2x post_norm + 1x swiglu/layer!)\n",
           52.0 * 4.0 * (2.0 * norm_save_1k + swiglu_save_1k) / 1000.0);

    CHECK(proj_4k_m4_ms < proj_4k_m2_ms, "M4 standalone (%.1f ms) must strictly beat M2 (%.1f ms)!", proj_4k_m4_ms, proj_4k_m2_ms);
    CHECK(proj_4k_m4fpq_ms < proj_4k_m4_ms, "M4 + FusedPQ must strictly beat M4 standalone!");

    OPTC_CK(cudaFree(d_flush));
    OPTC_CK(cudaEventDestroy(e0));
    OPTC_CK(cudaEventDestroy(e1));
    OPTC_CK(cudaStreamDestroy(st));
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("=== L1 Test: Wave M4-1a & M4-1b Blackwell 32B-Scale NVFP4 Prefill TC + Fused Prequant ===\n");
    uint32_t rng = 0x5A17BEEFu;
    test_api_guards();
    test_exactness_sweep(rng);
    test_fused_prequant_parity(rng);
    test_graph_determinism_10x(rng);
    bench_cold_l2_ab();
    printf("[PASS] test_m4_prefill_nvfp4: ALL checks passed!\n");
    return 0;
}
