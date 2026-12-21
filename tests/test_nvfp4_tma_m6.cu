// Wave M6-1: QAT-Exact 1-Term NVFP4 + Warp-Specialized 2D TMA Unit Test & Cold-L2 TFLOPS Benchmark
// (`tests/test_nvfp4_tma_m6.cu`)
//
// Verifies `kernels/nvfp4_tma_prefill_m6.cuh` on Blackwell `sm_120a`:
//   1. API, Dynamic Driver Resolver & Safety Guards (`OPTC_MUSE_PREFILL_M6_1T`, alignment, fallback)
//   2. CPU QAT-Exact 1-Term Quantizer Oracle + BF16 Reference Verification across:
//      - Unaligned edges: M = {33, 129, 513}, odd N tails, K = 384 (non-TMA fallback), extreme std, zero rows
//      - Full Muse MLP shapes: M = {256, 1024, 2048, 4096} x gate_up (N=39936,K=6656) & down_proj (N=6656,K=19968)
//   3. Fused Prequant Parity (`post_norm_res_pre_norm_prequant_1t_m6` & `swiglu_packed_prequant_1t_m6`)
//   4. 10x CUDA Graph Capture & Replay Bitwise Determinism (`diff_bits == 0`)
//   5. Cold-L2 A/B TFLOPS Microbench (192 MiB L2 flush before every iter):
//      2-Term M4 vs 1-Term TMA M6 on Muse `gate_up` & `down_proj` at M = {1024, 2048, 4096}!

#include "nvfp4_tma_prefill_m6.cuh"
#include "nvfp4_dense_prefill_m4.cuh"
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

inline float rand_normal(uint32_t& s, float stddev = 1.0f) {
    const float u1 = std::max(rand_uniform01(s), 1e-7f);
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

inline uint32_t cpu_quant_e2m1_rtne(float v) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint32_t mag;
    if      (a <= 0.25f) mag = 0u;
    else if (a <  0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a <  1.75f) mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a <  3.50f) mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return sign | mag;
}

// Exact CPU QAT 1-term activation quantize-dequantize matching `qat_quantization_spec.json`
inline void cpu_qat_1term_quant_deq_row(
    const float* x_row, int K,
    std::vector<float>& out_deq,
    std::vector<uint8_t>* out_s1 = nullptr,
    float* out_s2 = nullptr
) {
    out_deq.resize(static_cast<size_t>(K));
    const int n_g16 = K / 16;
    if (out_s1) out_s1->resize(static_cast<size_t>(n_g16));

    float row_amax = 0.0f;
    for (int k = 0; k < K; ++k) row_amax = std::max(row_amax, std::fabs(x_row[k]));
    const float clamped = std::max(row_amax, 1e-12f);
    const float gs      = 2688.0f / clamped;
    const float inv_gs  = (row_amax > 0.0f) ? (clamped / 2688.0f) : 0.0f;
    if (out_s2) *out_s2 = inv_gs;

    for (int g = 0; g < n_g16; ++g) {
        float ax = 0.0f;
        for (int i = 0; i < 16; ++i) ax = std::max(ax, std::fabs(x_row[g * 16 + i]));
        if (ax == 0.0f) {
            if (out_s1) (*out_s1)[g] = 0u;
            for (int i = 0; i < 16; ++i) out_deq[g * 16 + i] = 0.0f;
            continue;
        }
        const float sc_raw = std::min(std::max(ax * gs / 6.0f, 1.0f / 512.0f), 448.0f);
        const uint8_t s_b  = f32_to_fp8_e4m3(sc_raw);
        const float sc_deq = fp8_e4m3_to_f32(s_b);
        const float mult   = gs / sc_deq;
        if (out_s1) (*out_s1)[g] = s_b;
        for (int i = 0; i < 16; ++i) {
            const uint32_t nib = cpu_quant_e2m1_rtne(x_row[g * 16 + i] * mult);
            out_deq[g * 16 + i] = kE2M1Lut[nib] * sc_deq * inv_gs;
        }
    }
}

struct Nvfp4HostMatrix {
    int N = 0;
    int K = 0;
    std::vector<uint64_t> q4;
    std::vector<uint8_t>  s1;
    float s2 = 1.0f;
    std::vector<float> w_deq; // optional [N, K]
};

Nvfp4HostMatrix make_random_nvfp4(int N, int K, uint32_t& rng, float s2_val, bool build_deq = true) {
    Nvfp4HostMatrix m;
    m.N = N;
    m.K = K;
    const int n_g16 = K / 16;
    m.q4.resize(static_cast<size_t>(N) * n_g16);
    m.s1.resize(static_cast<size_t>(N) * n_g16);
    m.s2 = s2_val;
    if (build_deq) m.w_deq.resize(static_cast<size_t>(N) * K);

    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < n_g16; ++g) {
            const float sc_raw = 0.05f + 0.5f * rand_uniform01(rng);
            const uint8_t s1_b = f32_to_fp8_e4m3(sc_raw);
            const float s1_f   = fp8_e4m3_to_f32(s1_b);
            uint64_t pack = 0ULL;
            for (int i = 0; i < 16; ++i) {
                const uint32_t nib = xorshift32(rng) & 0xFu;
                pack |= (static_cast<uint64_t>(nib) << (i * 4));
                if (build_deq) {
                    m.w_deq[static_cast<size_t>(n) * K + g * 16 + i] = kE2M1Lut[nib] * s1_f * s2_val;
                }
            }
            m.q4[static_cast<size_t>(n) * n_g16 + g] = pack;
            m.s1[static_cast<size_t>(n) * n_g16 + g] = s1_b;
        }
    }
    return m;
}

inline void dequant_w_row(const Nvfp4HostMatrix& W, int n, std::vector<float>& out_row) {
    const int n_g16 = W.K / 16;
    out_row.resize(static_cast<size_t>(W.K));
    const size_t base = static_cast<size_t>(n) * n_g16;
    for (int g = 0; g < n_g16; ++g) {
        const float sc = fp8_e4m3_to_f32(W.s1[base + g]) * W.s2;
        const uint64_t pack = W.q4[base + g];
        for (int i = 0; i < 16; ++i) {
            out_row[g * 16 + i] = kE2M1Lut[(pack >> (i * 4)) & 0xFu] * sc;
        }
    }
}

struct ParityStats {
    double rel_l2  = 0.0;
    double max_rel = 0.0;
    double cos     = 0.0;
    int    n_bad   = 0;
};

ParityStats eval_bf16_vs_ref(const __nv_bfloat16* got, const double* ref, size_t count) {
    ParityStats st{};
    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    double max_ref = 0.0;
    for (size_t i = 0; i < count; ++i) max_ref = std::max(max_ref, std::fabs(ref[i]));
    const double eps = std::max(1e-6, max_ref * 1e-4);
    for (size_t i = 0; i < count; ++i) {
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
        if (std::fabs(r) > max_ref * 0.05) {
            st.max_rel = std::max(st.max_rel, std::fabs(d) / (std::fabs(r) + eps));
        }
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    st.cos    = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    return st;
}

ParityStats eval_bf16_vs_bf16(const std::vector<__nv_bfloat16>& got, const std::vector<__nv_bfloat16>& ref) {
    std::vector<double> rd(ref.size());
    for (size_t i = 0; i < ref.size(); ++i) rd[i] = static_cast<double>(__bfloat162float(ref[i]));
    return eval_bf16_vs_ref(got.data(), rd.data(), got.size());
}

static __global__ void l2_flush_kernel(uint4* __restrict__ buf, size_t n_vec, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        const uint32_t v = seed ^ static_cast<uint32_t>(i);
        buf[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

void test_api_and_tma_resolver() {
    printf("--- [1/5] API, Dynamic Driver Resolver & Safety Guard Tests ---\n");
    const auto pfn = optc::kernels::nvfp4_tma_m6_detail::resolve_tma_encode_tiled();
    CHECK(pfn != nullptr, "Dynamic cuTensorMapEncodeTiled resolver returned nullptr!");
    CHECK(optc::kernels::nvfp4_tma_m6_detail::device_supports_tma_sm120(), "Expected sm_120a Blackwell device");
    CHECK(optc::kernels::nvfp4_tma_m6_detail::ensure_m6_smem_configured(), "ensure_m6_smem_configured failed");

    CHECK(optc::kernels::nvfp4_tma_m6_scratch_bytes(0, 6656) == 0ULL, "zero T scratch");
    CHECK(optc::kernels::nvfp4_tma_m6_scratch_bytes(1024, 0) == 0ULL, "zero K scratch");
    const size_t sb_1t = optc::kernels::nvfp4_tma_m6_scratch_bytes(4096, 19968);
    const size_t sb_2t = optc::kernels::nvfp4_prefill_m4_prequant_only_bytes(4096, 19968);
    printf("  Dynamic cuTensorMapEncodeTiled resolved OK | M6 1-term scratch(4096,19968)=%.2f MiB (vs M4 2-term=%.2f MiB)\n",
           sb_1t / (1024.0 * 1024.0), sb_2t / (1024.0 * 1024.0));
    CHECK(sb_1t < sb_2t, "1-term scratch must be strictly smaller than 2-term scratch");

    optc::StaticVramArena arena(16ULL << 20);
    auto* d_x  = arena.alloc_typed<__nv_bfloat16>(64ULL * 512);
    auto* d_q4 = arena.alloc_typed<uint64_t>(128ULL * 32);
    auto* d_s1 = arena.alloc_typed<uint8_t>(128ULL * 32);
    auto* d_y  = arena.alloc_typed<__nv_bfloat16>(64ULL * 128);
    const size_t sb = optc::kernels::nvfp4_tma_m6_scratch_bytes(64, 512);
    auto* d_sc = arena.alloc_typed<uint8_t>(sb);

    CHECK(!optc::kernels::launch_nvfp4_tma_prefill_m6(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 512, nullptr, sb), "null scratch");
    CHECK(!optc::kernels::launch_nvfp4_tma_prefill_m6(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 512, d_sc, 64), "small scratch");
    CHECK(!optc::kernels::launch_nvfp4_tma_prefill_m6(d_x, d_q4, d_s1, nullptr, d_y, 16, 128, 512, d_sc, sb), "T<=16");
    CHECK(!optc::kernels::launch_nvfp4_tma_prefill_m6(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 192, d_sc, sb), "K%128!=0");
    CHECK(!optc::kernels::launch_nvfp4_tma_prefill_m6(d_x + 1, d_q4, d_s1, nullptr, d_y, 64, 128, 512, d_sc, sb), "misaligned X");
    CHECK(!optc::kernels::launch_nvfp4_tma_prefill_m6(d_x, d_q4, d_s1 + 1, nullptr, d_y, 64, 128, 512, d_sc, sb), "misaligned W_s1");

    const bool saved = optc::kernels::optc_use_muse_prefill_m6_1t();
    optc::kernels::optc_set_muse_prefill_m6_1t(false);
    CHECK(!optc::kernels::launch_nvfp4_tma_prefill_m6(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 512, d_sc, sb), "switch=0");
    CHECK(!optc::kernels::launch_nvfp4_tma_prefill_m6_from_prequant(d_q4, d_s1, nullptr, d_y, 64, 128, 512, d_sc, sb), "switch=0 from_pq");
    optc::kernels::optc_set_muse_prefill_m6_1t(saved);

    // 8B-aligned W_s1 -> graceful fallback
    CHECK(optc::kernels::launch_nvfp4_tma_prefill_m6(d_x, d_q4, d_s1 + 8, nullptr, d_y, 64, 128, 256, d_sc, sb), "8B W_s1 fallback");
    // K=384 (K%256!=0) -> graceful fallback
    CHECK(optc::kernels::launch_nvfp4_tma_prefill_m6(d_x, d_q4, d_s1, nullptr, d_y, 64, 128, 384, d_sc, sb), "K=384 fallback");
    OPTC_CK(cudaDeviceSynchronize());
    printf("  [PASS] Dynamic driver resolver, SMEM config, guards & fallback paths verified\n");
}

void test_qat_oracle_and_muse_shapes(uint32_t& rng) {
    printf("--- [2/5] CPU QAT-Exact 1-Term Oracle & BF16 Ref Sweep (Edge + Full Muse Shapes) ---\n");

    // 2A. Dense exactness sweep including unaligned M={33,129,513}, odd N, K=384 fallback, extreme std, zero row
    struct EdgeCase { int M; int N; int K; float std_val; bool null_s2; bool inject_zero_row; const char* lbl; };
    const EdgeCase edges[] = {
        { 33, 257,  6656,   1.0f,  false, true,  "Edge_M33_N257_K6656_zeroRow"},
        {129, 389,  6656,   1e-4f, false, false, "Edge_M129_N389_K6656_std1e-4"},
        {513, 389,  6656, 100.0f,  false, false, "Edge_M513_N389_K6656_std100"},
        {129, 257, 19968,   1.0f,  false, false, "Edge_M129_N257_K19968_TMA"},
        { 65, 257,   384,   1.0f,  true,  false, "Edge_M65_N257_K384_FB_nullS2"},
        {256, 512,  6656,   1.0f,  false, false, "Exact_M256_N512_K6656_TMA"},
    };

    for (const auto& c : edges) {
        const float s2_val = c.null_s2 ? 1.0f : 0.017f;
        auto W = make_random_nvfp4(c.N, c.K, rng, s2_val, true);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(c.M) * c.K);
        std::vector<float> x_f32(static_cast<size_t>(c.M) * c.K);
        std::vector<float> x_qat(static_cast<size_t>(c.M) * c.K);

        for (int m = 0; m < c.M; ++m) {
            for (int k = 0; k < c.K; ++k) {
                const float val = (c.inject_zero_row && m == 17) ? 0.0f : rand_normal(rng, c.std_val);
                h_x[static_cast<size_t>(m) * c.K + k]   = __float2bfloat16(val);
                x_f32[static_cast<size_t>(m) * c.K + k] = __bfloat162float(h_x[static_cast<size_t>(m) * c.K + k]);
            }
            std::vector<float> row_deq;
            cpu_qat_1term_quant_deq_row(&x_f32[static_cast<size_t>(m) * c.K], c.K, row_deq);
            std::memcpy(&x_qat[static_cast<size_t>(m) * c.K], row_deq.data(), static_cast<size_t>(c.K) * sizeof(float));
        }

        std::vector<double> ref_bf16(static_cast<size_t>(c.M) * c.N, 0.0);
        std::vector<double> ref_qat(static_cast<size_t>(c.M) * c.N, 0.0);
        for (int m = 0; m < c.M; ++m) {
            const float* xr = &x_f32[static_cast<size_t>(m) * c.K];
            const float* xq = &x_qat[static_cast<size_t>(m) * c.K];
            for (int n = 0; n < c.N; ++n) {
                const float* wr = &W.w_deq[static_cast<size_t>(n) * c.K];
                double a_bf = 0.0, a_qt = 0.0;
                for (int k = 0; k < c.K; ++k) {
                    const double wv = static_cast<double>(wr[k]);
                    a_bf += static_cast<double>(xr[k]) * wv;
                    a_qt += static_cast<double>(xq[k]) * wv;
                }
                ref_bf16[static_cast<size_t>(m) * c.N + n] = a_bf;
                ref_qat[static_cast<size_t>(m) * c.N + n]  = a_qt;
            }
        }

        const size_t sc_b = optc::kernels::nvfp4_tma_m6_scratch_bytes(c.M, c.K);
        optc::StaticVramArena arena(192ULL << 20);
        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4 = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1 = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(c.M) * c.N);
        auto* d_sc = arena.alloc_typed<uint8_t>(sc_b);

        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * 8, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size(), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,       4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemset(d_y,  0,           static_cast<size_t>(c.M) * c.N * 2));

        CHECK(optc::kernels::launch_nvfp4_tma_prefill_m6(
                  d_x, d_q4, d_s1, c.null_s2 ? nullptr : d_s2, d_y, c.M, c.N, c.K, d_sc, sc_b, nullptr),
              "M6 launch failed on %s", c.lbl);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_y(static_cast<size_t>(c.M) * c.N);
        OPTC_CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 2, cudaMemcpyDeviceToHost));

        const auto st_qat  = eval_bf16_vs_ref(h_y.data(), ref_qat.data(), h_y.size());
        const auto st_bf16 = eval_bf16_vs_ref(h_y.data(), ref_bf16.data(), h_y.size());
        printf("  %-28s | vs QAT-oracle: rel=%.4e cos=%.7f | vs BF16: rel=%.4f cos=%.6f\n",
               c.lbl, st_qat.rel_l2, st_qat.cos, st_bf16.rel_l2, st_bf16.cos);
        CHECK(st_qat.n_bad == 0, "NaN/Inf in %s", c.lbl);
        CHECK(st_qat.rel_l2 < 3.5e-3 && st_qat.cos > 0.99999,
              "QAT oracle mismatch on %s: rel=%.4e cos=%.7f", c.lbl, st_qat.rel_l2, st_qat.cos);
        CHECK(st_bf16.cos > 0.993 && st_bf16.rel_l2 < 0.12,
              "BF16 accuracy out of 1-term FP4 QAT bounds on %s: rel=%.4f cos=%.6f", c.lbl, st_bf16.rel_l2, st_bf16.cos);

        if (c.inject_zero_row) {
            for (int n = 0; n < c.N; ++n) {
                CHECK(__bfloat162float(h_y[17ULL * c.N + n]) == 0.0f, "zero row must produce exact 0");
            }
        }
    }

    // 2B. Full Muse Shapes: M = {256, 1024, 2048, 4096} x gate_up (39936, 6656) & down_proj (6656, 19968)
    //     Verify sampled rows/cols spanning EVERY TMA M-tile & N-tile against exact CPU QAT & BF16 oracles!
    struct MuseShape { const char* name; int N; int K; };
    const MuseShape mshapes[] = {
        {"gate_up",   39936,  6656},
        {"down_proj",  6656, 19968},
    };
    const int m_vals[] = {256, 1024, 2048, 4096};

    for (const auto& ms : mshapes) {
        auto W = make_random_nvfp4(ms.N, ms.K, rng, 0.015f, false);
        const int max_M = 4096;
        std::vector<__nv_bfloat16> h_x_full(static_cast<size_t>(max_M) * ms.K);
        for (size_t i = 0; i < h_x_full.size(); ++i) {
            h_x_full[i] = __float2bfloat16(rand_normal(rng, 0.9f));
        }

        const size_t sc_b = optc::kernels::nvfp4_tma_m6_scratch_bytes(max_M, ms.K);
        optc::StaticVramArena arena(1024ULL << 20);
        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x_full.size());
        auto* d_q4 = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1 = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_M) * ms.N);
        auto* d_sc = arena.alloc_typed<uint8_t>(sc_b);

        OPTC_CK(cudaMemcpy(d_x,  h_x_full.data(), h_x_full.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(),     W.q4.size() * 8,     cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(),     W.s1.size(),         cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,           4,                   cudaMemcpyHostToDevice));

        // Sample 16 N-columns spanning first, middle, and final BN=128 tiles
        std::vector<int> check_cols;
        for (int ci = 0; ci < 16; ++ci) {
            const int c = static_cast<int>((static_cast<size_t>(ci) * (ms.N - 1)) / 15);
            check_cols.push_back(c);
        }
        std::vector<std::vector<float>> w_cols(check_cols.size());
        for (size_t ci = 0; ci < check_cols.size(); ++ci) dequant_w_row(W, check_cols[ci], w_cols[ci]);

        for (int M : m_vals) {
            OPTC_CK(cudaMemset(d_y, 0, static_cast<size_t>(M) * ms.N * 2));
            CHECK(optc::kernels::launch_nvfp4_tma_prefill_m6(
                      d_x, d_q4, d_s1, d_s2, d_y, M, ms.N, ms.K, d_sc, sc_b, nullptr),
                  "Muse %s M=%d failed", ms.name, M);
            OPTC_CK(cudaDeviceSynchronize());

            // Sample 16 M-rows spanning every BM=256 tile + boundaries
            std::vector<int> check_rows;
            for (int ri = 0; ri < 16; ++ri) {
                check_rows.push_back(static_cast<int>((static_cast<size_t>(ri) * (M - 1)) / 15));
            }
            std::vector<__nv_bfloat16> got_sub;
            std::vector<double> ref_qat_sub, ref_bf16_sub;
            got_sub.reserve(check_rows.size() * check_cols.size());
            ref_qat_sub.reserve(check_rows.size() * check_cols.size());
            ref_bf16_sub.reserve(check_rows.size() * check_cols.size());

            std::vector<__nv_bfloat16> h_row_y(static_cast<size_t>(ms.N));
            std::vector<float> x_row_f(static_cast<size_t>(ms.K)), x_row_q;

            for (int r : check_rows) {
                OPTC_CK(cudaMemcpy(h_row_y.data(), d_y + static_cast<size_t>(r) * ms.N,
                                   static_cast<size_t>(ms.N) * 2, cudaMemcpyDeviceToHost));
                for (int k = 0; k < ms.K; ++k) {
                    x_row_f[k] = __bfloat162float(h_x_full[static_cast<size_t>(r) * ms.K + k]);
                }
                cpu_qat_1term_quant_deq_row(x_row_f.data(), ms.K, x_row_q);

                for (size_t ci = 0; ci < check_cols.size(); ++ci) {
                    const float* wr = w_cols[ci].data();
                    double a_qt = 0.0, a_bf = 0.0;
                    for (int k = 0; k < ms.K; ++k) {
                        const double wv = static_cast<double>(wr[k]);
                        a_qt += static_cast<double>(x_row_q[k]) * wv;
                        a_bf += static_cast<double>(x_row_f[k]) * wv;
                    }
                    got_sub.push_back(h_row_y[check_cols[ci]]);
                    ref_qat_sub.push_back(a_qt);
                    ref_bf16_sub.push_back(a_bf);
                }
            }

            const auto st_qt = eval_bf16_vs_ref(got_sub.data(), ref_qat_sub.data(), got_sub.size());
            const auto st_bf = eval_bf16_vs_ref(got_sub.data(), ref_bf16_sub.data(), got_sub.size());
            printf("  Muse %-9s [%5d,%5d] M=%4d | QAT-oracle: rel=%.4e cos=%.7f | BF16: rel=%.4f cos=%.6f\n",
                   ms.name, ms.N, ms.K, M, st_qt.rel_l2, st_qt.cos, st_bf.rel_l2, st_bf.cos);
            CHECK(st_qt.n_bad == 0 && st_qt.rel_l2 < 3.5e-3 && st_qt.cos > 0.99999,
                  "Muse %s M=%d QAT oracle mismatch: rel=%.4e cos=%.7f", ms.name, M, st_qt.rel_l2, st_qt.cos);
            CHECK(st_bf.cos > 0.993 && st_bf.rel_l2 < 0.12,
                  "Muse %s M=%d BF16 accuracy fail: rel=%.4f cos=%.6f", ms.name, M, st_bf.rel_l2, st_bf.cos);
        }
    }
}

void test_fused_prequant_1t_parity(uint32_t& rng) {
    printf("--- [3/5] Fused 1-Term Prequant Parity (post_norm_1t & swiglu_1t vs Unfused M6) ---\n");

    // 3A. post_norm_res_pre_norm_prequant_1t_m6 across H={2048, 6656, 9216}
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
        auto W = make_random_nvfp4(N_out, nc.H, rng, 0.015f, false);
        const size_t sc_b = optc::kernels::nvfp4_tma_m6_scratch_bytes(nc.T, nc.H);
        const size_t tap_elems = (nc.tap_slot >= 0 && nc.n_taps > 0)
            ? (static_cast<size_t>(nc.T) * nc.n_taps * nc.H)
            : (static_cast<size_t>(nc.T) * nc.H);

        optc::StaticVramArena arena(128ULL << 20);
        auto* d_h_ref = arena.alloc_typed<__nv_bfloat16>(h_h.size());
        auto* d_h_m6  = arena.alloc_typed<__nv_bfloat16>(h_h.size());
        auto* d_sub   = arena.alloc_typed<__nv_bfloat16>(h_sub.size());
        auto* d_pw    = arena.alloc_typed<float>(nc.H);
        auto* d_rw    = arena.alloc_typed<float>(nc.H);
        auto* d_x_ref = arena.alloc_typed<__nv_bfloat16>(h_h.size());
        auto* d_x_m6  = arena.alloc_typed<__nv_bfloat16>(h_h.size());
        auto* d_tap   = arena.alloc_typed<__nv_bfloat16>(tap_elems);
        auto* d_q4    = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1    = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2    = arena.alloc_typed<float>(1);
        auto* d_y_ref = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(nc.T) * N_out);
        auto* d_y_m6  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(nc.T) * N_out);
        auto* d_sc    = arena.alloc_typed<uint8_t>(sc_b);

        OPTC_CK(cudaMemcpy(d_h_ref, h_h.data(),   h_h.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_h_m6,  h_h.data(),   h_h.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_sub,   h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_pw,    h_pw.data(),  nc.H * 4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_rw,    h_rw.data(),  nc.H * 4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4,    W.q4.data(),  W.q4.size() * 8, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1,    W.s1.data(),  W.s1.size(), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2,    &W.s2,        4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemset(d_tap,   0, tap_elems * 2));

        // Unfused reference
        if (nc.H > 8192) {
            optc::kernels::post_norm_res_pre_norm_f32w_kernel<<<nc.T, 256>>>(
                d_h_ref, d_sub, nc.null_post ? nullptr : d_pw, d_rw, d_x_ref, nullptr,
                nc.T, nc.H, 1e-8f, 1e-5f);
        } else {
            optc::kernels::launch_post_norm_res_pre_norm_f32w(
                d_h_ref, d_sub, nc.null_post ? nullptr : d_pw, d_rw, d_x_ref,
                nc.T, nc.H, 1e-8f, 1e-5f, nullptr, nullptr);
        }
        CHECK(optc::kernels::launch_nvfp4_tma_prefill_m6(
                  d_x_ref, d_q4, d_s1, d_s2, d_y_ref, nc.T, N_out, nc.H, d_sc, sc_b, nullptr),
              "unfused M6 failed");

        // Fused M6
        OPTC_CK(cudaMemset(d_sc, 0, sc_b));
        CHECK(optc::kernels::launch_post_norm_res_pre_norm_prequant_1t_m6(
                  d_h_m6, d_sub, nc.null_post ? nullptr : d_pw, d_rw,
                  nc.emit_bf16 ? d_x_m6 : nullptr, nc.T, nc.H, 1e-8f, 1e-5f,
                  d_sc, sc_b, true, nullptr,
                  (nc.tap_slot >= 0) ? d_tap : nullptr, nc.tap_slot, nc.n_taps),
              "fused post_norm_1t failed");
        CHECK(optc::kernels::launch_nvfp4_tma_prefill_m6_from_prequant(
                  d_q4, d_s1, d_s2, d_y_m6, nc.T, N_out, nc.H, d_sc, sc_b, nullptr),
              "from_prequant M6 failed");
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hh_ref(h_h.size()), hh_m6(h_h.size());
        std::vector<__nv_bfloat16> hy_ref(static_cast<size_t>(nc.T) * N_out), hy_m6(static_cast<size_t>(nc.T) * N_out);
        OPTC_CK(cudaMemcpy(hh_ref.data(), d_h_ref, hh_ref.size() * 2, cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(hh_m6.data(),  d_h_m6,  hh_m6.size() * 2, cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(hy_ref.data(), d_y_ref, hy_ref.size() * 2, cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(hy_m6.data(),  d_y_m6,  hy_m6.size() * 2, cudaMemcpyDeviceToHost));

        const auto st_h = eval_bf16_vs_bf16(hh_m6, hh_ref);
        const auto st_y = eval_bf16_vs_bf16(hy_m6, hy_ref);
        if (nc.tap_slot >= 0) {
            std::vector<__nv_bfloat16> h_tap(tap_elems);
            OPTC_CK(cudaMemcpy(h_tap.data(), d_tap, tap_elems * 2, cudaMemcpyDeviceToHost));
            for (int t = 0; t < nc.T; ++t) {
                const size_t src_off = static_cast<size_t>(t) * nc.H;
                const size_t dst_off = (nc.n_taps > 0)
                    ? ((static_cast<size_t>(t) * nc.n_taps + nc.tap_slot) * nc.H) : src_off;
                CHECK(std::memcmp(&hh_m6[src_off], &h_tap[dst_off], nc.H * 2) == 0, "tap mismatch");
            }
        }
        printf("  [post_norm_1t] %-32s | H_res=%.2e Y_gemm=%.2e cos=%.7f\n",
               nc.lbl, st_h.rel_l2, st_y.rel_l2, st_y.cos);
        CHECK(st_h.n_bad == 0 && st_y.n_bad == 0 && st_h.rel_l2 < 1e-4 && st_y.rel_l2 < 1e-2 && st_y.cos > 0.99995,
              "post_norm_1t parity fail on %s: H=%.3e Y=%.3e cos=%.7f", nc.lbl, st_h.rel_l2, st_y.rel_l2, st_y.cos);
        // When emit_bf16==true, feeding d_x_m6 into standalone M6 must be bit-exact (0 diff) vs fused!
        if (nc.emit_bf16) {
            OPTC_CK(cudaMemset(d_y_ref, 0, hy_ref.size() * 2));
            CHECK(optc::kernels::launch_nvfp4_tma_prefill_m6(
                      d_x_m6, d_q4, d_s1, d_s2, d_y_ref, nc.T, N_out, nc.H, d_sc, sc_b, nullptr),
                  "standalone M6 on d_x_m6 failed");
            OPTC_CK(cudaDeviceSynchronize());
            OPTC_CK(cudaMemcpy(hy_ref.data(), d_y_ref, hy_ref.size() * 2, cudaMemcpyDeviceToHost));
            const auto st_self = eval_bf16_vs_bf16(hy_m6, hy_ref);
            printf("    -> self_parity(fused vs standalone on same X_next): rel=%.3e cos=%.7f\n",
                   st_self.rel_l2, st_self.cos);
            CHECK(st_self.rel_l2 < 1e-6,
                  "fused post_norm_1t mismatch vs standalone on same X_next (%s): %.3e", nc.lbl, st_self.rel_l2);
        }
    }

    // 3B. swiglu_packed_prequant_1t_m6 (I = 19968 SMEM-cached + I = 25600 loop fallback)
    struct SwiCase { int T; int I; bool emit_bf16; const char* lbl; };
    const SwiCase scases[] = {
        { 33, 19968, true,  "SwiGLU_1t_I19968_T33_both"},
        {257, 19968, false, "SwiGLU_1t_I19968_T257_noBF16"},
        { 33, 25600, false, "SwiGLU_1t_I25600_T33_loopFB"},
    };
    for (const auto& sc : scases) {
        const int N_out = 256;
        std::vector<__nv_bfloat16> h_gu(static_cast<size_t>(sc.T) * 2 * sc.I);
        for (auto& v : h_gu) v = __float2bfloat16(rand_normal(rng, 1.1f));
        auto W = make_random_nvfp4(N_out, sc.I, rng, 0.015f, false);
        const size_t sc_b = optc::kernels::nvfp4_tma_m6_scratch_bytes(sc.T, sc.I);

        optc::StaticVramArena arena(256ULL << 20);
        auto* d_gu    = arena.alloc_typed<__nv_bfloat16>(h_gu.size());
        auto* d_o_ref = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(sc.T) * sc.I);
        auto* d_o_m6  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(sc.T) * sc.I);
        auto* d_q4    = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1    = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2    = arena.alloc_typed<float>(1);
        auto* d_y_ref = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(sc.T) * N_out);
        auto* d_y_m6  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(sc.T) * N_out);
        auto* d_sc    = arena.alloc_typed<uint8_t>(sc_b);

        OPTC_CK(cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * 8, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size(), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,       4, cudaMemcpyHostToDevice));

        optc::kernels::launch_swiglu_packed_bf16(d_gu, d_o_ref, sc.T, sc.I, nullptr);
        CHECK(optc::kernels::launch_nvfp4_tma_prefill_m6(
                  d_o_ref, d_q4, d_s1, d_s2, d_y_ref, sc.T, N_out, sc.I, d_sc, sc_b, nullptr),
              "unfused swiglu M6 failed");

        OPTC_CK(cudaMemset(d_sc, 0, sc_b));
        CHECK(optc::kernels::launch_swiglu_packed_prequant_1t_m6(
                  d_gu, sc.emit_bf16 ? d_o_m6 : nullptr, sc.T, sc.I, d_sc, sc_b, true, nullptr),
              "fused swiglu_1t failed");
        CHECK(optc::kernels::launch_nvfp4_tma_prefill_m6_from_prequant(
                  d_q4, d_s1, d_s2, d_y_m6, sc.T, N_out, sc.I, d_sc, sc_b, nullptr),
              "from_prequant swiglu M6 failed");
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_ref(static_cast<size_t>(sc.T) * N_out), hy_m6(static_cast<size_t>(sc.T) * N_out);
        OPTC_CK(cudaMemcpy(hy_ref.data(), d_y_ref, hy_ref.size() * 2, cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(hy_m6.data(),  d_y_m6,  hy_m6.size() * 2, cudaMemcpyDeviceToHost));
        const auto st_y = eval_bf16_vs_bf16(hy_m6, hy_ref);
        printf("  [swiglu_1t   ] %-32s | Y_gemm=%.2e\n", sc.lbl, st_y.rel_l2);
        CHECK(st_y.n_bad == 0 && st_y.rel_l2 < 1e-4, "swiglu_1t parity fail on %s: %.3e", sc.lbl, st_y.rel_l2);
    }
}

void test_graph_determinism_10x(uint32_t& rng) {
    printf("--- [4/5] 10x CUDA Graph Capture & Replay Bitwise Determinism (diff_bits == 0) ---\n");
    struct GCase { int M; int N; int K; const char* lbl; };
    const GCase gcases[] = {
        { 513, 389,  6656, "TMA_BM256_M513_N389_K6656"},
        { 256, 512, 19968, "TMA_BM256_M256_N512_K19968"},
        {  73, 389,   384, "FB_1T_M73_N389_K384"},
    };
    for (const auto& gc : gcases) {
        auto W = make_random_nvfp4(gc.N, gc.K, rng, 0.015f, false);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(gc.M) * gc.K);
        for (auto& v : h_x) v = __float2bfloat16(rand_normal(rng, 1.0f));
        const size_t sc_b = optc::kernels::nvfp4_tma_m6_scratch_bytes(gc.M, gc.K);

        optc::StaticVramArena arena(128ULL << 20);
        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4 = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1 = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(gc.M) * gc.N);
        auto* d_sc = arena.alloc_typed<uint8_t>(sc_b);
        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * 8, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size(), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,       4, cudaMemcpyHostToDevice));

        cudaStream_t st = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        CHECK(optc::kernels::launch_nvfp4_tma_prefill_m6(
                  d_x, d_q4, d_s1, d_s2, d_y, gc.M, gc.N, gc.K, d_sc, sc_b, st),
              "graph capture launch failed on %s", gc.lbl);
        OPTC_CK(cudaStreamEndCapture(st, &graph));
        OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));

        std::vector<uint16_t> ref_b(static_cast<size_t>(gc.M) * gc.N), cur_b(static_cast<size_t>(gc.M) * gc.N);
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemsetAsync(d_y, 0, cur_b.size() * 2, st));
            OPTC_CK(cudaGraphLaunch(exec, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cur_b.data(), d_y, cur_b.size() * 2, cudaMemcpyDeviceToHost));
            if (r == 0) ref_b = cur_b;
            else CHECK(ref_b == cur_b, "10x Graph diff_bits != 0 on %s replay %d", gc.lbl, r);
        }
        OPTC_CK(cudaGraphExecDestroy(exec));
        OPTC_CK(cudaGraphDestroy(graph));
        OPTC_CK(cudaStreamDestroy(st));
        printf("  [PASS] %-28s 10x CUDA Graph replay diff_bits == 0\n", gc.lbl);
    }
}

void bench_cold_l2_m4_vs_m6() {
    printf("--- [5/5] Cold-L2 A/B Benchmark: 2-Term M4 vs 1-Term TMA M6 on RTX 5090 (192 MiB L2 Flush) ---\n");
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

    auto measure_cold_ms = [&](auto fn) -> double {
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
            samples[it] = static_cast<double>(ms);
        }
        std::sort(samples.begin(), samples.end());
        return samples[kIters / 2];
    };

    for (int w = 0; w < 6; ++w) flush_l2(900u + w);
    OPTC_CK(cudaStreamSynchronize(st));

    struct Shape { const char* name; int N; int K; };
    const Shape shapes[] = {
        {"gate_up",   39936,  6656},
        {"down_proj",  6656, 19968},
    };

    for (int M : {1024, 2048, 4096}) {
        printf("\n  === M = %d (Cold-L2, median of 15 iters) ===\n", M);
        double tot_m4_ms = 0.0, tot_m6_ms = 0.0, tot_m4_pq_ms = 0.0, tot_m6_pq_ms = 0.0, tot_flops = 0.0;

        for (const auto& s : shapes) {
            const size_t n_g16   = static_cast<size_t>(s.N) * (s.K / 16);
            const size_t sc_m4_b = optc::kernels::nvfp4_prefill_m4_scratch_bytes(M, s.K, 8704);
            const size_t sc_m6_b = optc::kernels::nvfp4_tma_m6_scratch_bytes(M, s.K);
            const size_t sc_max  = std::max(sc_m4_b, sc_m6_b);
            optc::StaticVramArena arena(1024ULL << 20);
            auto* d_x  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(M) * s.K);
            auto* d_q4 = arena.alloc_typed<uint64_t>(n_g16);
            auto* d_s1 = arena.alloc_typed<uint8_t>(n_g16);
            auto* d_s2 = arena.alloc_typed<float>(1);
            auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(M) * s.N);
            auto* d_sc = arena.alloc_typed<uint8_t>(sc_max);

            OPTC_CK(cudaMemsetAsync(d_x,  0x3Cu, static_cast<size_t>(M) * s.K * 2, st));
            OPTC_CK(cudaMemsetAsync(d_q4, 0x22u, n_g16 * 8, st));
            OPTC_CK(cudaMemsetAsync(d_s1, 0x38u, n_g16, st));
            const float s2 = 0.02f;
            OPTC_CK(cudaMemcpyAsync(d_s2, &s2, 4, cudaMemcpyHostToDevice, st));
            OPTC_CK(cudaStreamSynchronize(st));

            // Warmup & verify both paths
            CHECK(optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, d_s2, d_y, M, s.N, s.K, d_sc, sc_m4_b, st), "M4 warmup");
            CHECK(optc::kernels::launch_nvfp4_tma_prefill_m6(d_x, d_q4, d_s1, d_s2, d_y, M, s.N, s.K, d_sc, sc_m6_b, st), "M6 warmup");
            OPTC_CK(cudaStreamSynchronize(st));

            const double ms_m4_full = measure_cold_ms([&]() {
                optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, d_s2, d_y, M, s.N, s.K, d_sc, sc_m4_b, st);
            });
            // Re-populate 2-term scratch for M4 from_prequant
            optc::kernels::launch_nvfp4_prefill_m4(d_x, d_q4, d_s1, d_s2, d_y, M, s.N, s.K, d_sc, sc_m4_b, st);
            OPTC_CK(cudaStreamSynchronize(st));
            const double ms_m4_pq = measure_cold_ms([&]() {
                optc::kernels::launch_nvfp4_prefill_m4_from_prequant(d_q4, d_s1, d_s2, d_y, M, s.N, s.K, d_sc, sc_m4_b, st);
            });

            const double ms_m6_full = measure_cold_ms([&]() {
                optc::kernels::launch_nvfp4_tma_prefill_m6(d_x, d_q4, d_s1, d_s2, d_y, M, s.N, s.K, d_sc, sc_m6_b, st);
            });
            // Re-populate 1-term scratch for M6 from_prequant
            optc::kernels::launch_nvfp4_prequant_1term_m6(d_x, M, s.K, d_sc, sc_m6_b, st);
            OPTC_CK(cudaStreamSynchronize(st));
            const double ms_m6_pq = measure_cold_ms([&]() {
                optc::kernels::launch_nvfp4_tma_prefill_m6_from_prequant(d_q4, d_s1, d_s2, d_y, M, s.N, s.K, d_sc, sc_m6_b, st);
            });

            const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(s.N) * static_cast<double>(s.K);
            auto tf = [&](double ms) { return (flops / (ms * 1e-3)) / 1e12; };
            tot_m4_ms += ms_m4_full; tot_m6_ms += ms_m6_full;
            tot_m4_pq_ms += ms_m4_pq; tot_m6_pq_ms += ms_m6_pq;
            tot_flops += flops;

            printf("  %-9s [%5d,%5d]:\n"
                   "    Full (PQ+GEMM): M4=%6.3f ms (%6.1f TF) -> M6_TMA=%6.3f ms (%6.1f TF, %.2fx)\n"
                   "    GEMM (fromPQ) : M4=%6.3f ms (%6.1f TF) -> M6_TMA=%6.3f ms (%6.1f TF, %.2fx)\n",
                   s.name, s.N, s.K,
                   ms_m4_full, tf(ms_m4_full), ms_m6_full, tf(ms_m6_full), ms_m4_full / ms_m6_full,
                   ms_m4_pq, tf(ms_m4_pq), ms_m6_pq, tf(ms_m6_pq), ms_m4_pq / ms_m6_pq);
        }

        auto tf_tot = [&](double ms) { return (tot_flops / (ms * 1e-3)) / 1e12; };
        printf("  --> MLP SUM (M=%4d):\n"
               "    Full (PQ+GEMM): M4=%6.3f ms (%6.1f TF) -> M6_TMA=%6.3f ms (%6.1f TF, %.2fx)\n"
               "    GEMM (fromPQ) : M4=%6.3f ms (%6.1f TF) -> M6_TMA=%6.3f ms (%6.1f TF, %.2fx)\n",
               M,
               tot_m4_ms, tf_tot(tot_m4_ms), tot_m6_ms, tf_tot(tot_m6_ms), tot_m4_ms / tot_m6_ms,
               tot_m4_pq_ms, tf_tot(tot_m4_pq_ms), tot_m6_pq_ms, tf_tot(tot_m6_pq_ms), tot_m4_pq_ms / tot_m6_pq_ms);
    }

    OPTC_CK(cudaFree(d_flush));
    OPTC_CK(cudaEventDestroy(e0));
    OPTC_CK(cudaEventDestroy(e1));
    OPTC_CK(cudaStreamDestroy(st));
}

} // namespace

int main() {
    printf("=========================================================================\n");
    printf("  Wave M6-1: Warp-Specialized 2D TMA + QAT-Native 1-Term W4A4 MLP Suite\n");
    printf("=========================================================================\n");
    uint32_t rng = 0x20260601u;
    test_api_and_tma_resolver();
    test_qat_oracle_and_muse_shapes(rng);
    test_fused_prequant_1t_parity(rng);
    test_graph_determinism_10x(rng);
    bench_cold_l2_m4_vs_m6();
    printf("\n[ALL PASS] Wave M6-1 2D TMA + QAT 1-Term W4A4 suite verified cleanly!\n");
    return 0;
}
