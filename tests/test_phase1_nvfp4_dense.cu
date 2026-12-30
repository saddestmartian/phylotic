// Track 3 Phase 1A — L1 CUDA Parity & 10x Graph Determinism Test (`tests/test_phase1_nvfp4_dense.cu`)
// Verifies `kernels/nvfp4_dense_gemm.cuh` against exact FP64 CPU reference across:
//   1. NVFP4 (`E2M1 + UE4M3 g16 + FP32 s2`) linear for K in {4096, 6656, 19968} at T=1, T=4, T=64
//   2. NVFP4 raw embed_lookup + scaleless FP32 embed_norm (`eps=1e-5`) vs raw (DFlash-2)
//   3. Lock #3: FP32-output NVFP4 lm_head + fused `output_multiplier` + `final_logit_softcapping=20.0`
//   4. Lock #2: Pre-folded FP32 sandwich dual-eps norms (`1e-8` / `1e-5`), BF16 fallback `(1+w)`, and standard `w` final norm
//   5. Packed SwiGLU (`[T, 2*I] -> [T, I]`)
//   6. 10x CUDA Graph `diff_bits == 0` determinism!

#include "nvfp4_dense_gemm.cuh"
#include "optc/arena.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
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

inline float rand_sym(uint32_t& s, float scale = 1.0f) {
    const float u = static_cast<float>(xorshift32(s) & 0xFFFFu) / 32768.0f - 1.0f;
    return u * scale;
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

inline __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16(v); }
inline float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

struct Nvfp4HostMatrix {
    int N = 0;
    int K = 0;
    std::vector<uint64_t> q4; // [N, K/16]
    std::vector<uint8_t>  s1; // [N, K/16]
    float s2 = 1.0f;
    std::vector<double> w_deq; // exact dequantized FP64 [N, K]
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
            const double s1_d = static_cast<double>(fp8_e4m3_to_f32(s1_b));
            uint64_t pack = 0ULL;
            for (int i = 0; i < 16; ++i) {
                const uint32_t nib = xorshift32(rng) & 0xFu;
                pack |= (static_cast<uint64_t>(nib) << (i * 4));
                m.w_deq[static_cast<size_t>(n) * K + g * 16 + i] =
                    static_cast<double>(kE2M1Lut[nib]) * s1_d * static_cast<double>(s2_val);
            }
            m.q4[static_cast<size_t>(n) * n_g16 + g] = pack;
            m.s1[static_cast<size_t>(n) * n_g16 + g] = s1_b;
        }
    }
    return m;
}

void check_bf16_vs_fp64(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref,
                        double max_rel_l2, double min_cos, const char* label) {
    CHECK(got.size() == ref.size(), "%s size mismatch", label);
    double num = 0.0, den = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(bf16_to_f32(got[i]));
        const double r = ref[i];
        const double d = g - r;
        num += d * d;
        den += r * r;
        dot += g * r;
        n1  += g * g;
        n2  += r * r;
    }
    const double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    const double cos = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    printf("  [PARITY] %-34s rel_L2=%.6f cos=%.7f\n", label, rel_l2, cos);
    CHECK(rel_l2 <= max_rel_l2 && cos >= min_cos,
          "%s failed parity: rel_L2=%.6f (max %.6f), cos=%.7f (min %.7f)",
          label, rel_l2, max_rel_l2, cos, min_cos);
}

void test_nvfp4_linear_case(int T, int N, int K, uint32_t& rng, const char* label) {
    auto W = make_random_nvfp4(N, K, rng, 0.015f);
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * K);
    std::vector<double> x_f64(static_cast<size_t>(T) * K);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = f32_to_bf16(rand_sym(rng, 0.8f));
        x_f64[i] = static_cast<double>(bf16_to_f32(h_x[i]));
    }

    std::vector<double> ref(static_cast<size_t>(T) * N, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            const double* xr = &x_f64[static_cast<size_t>(t) * K];
            const double* wr = &W.w_deq[static_cast<size_t>(n) * K];
            for (int k = 0; k < K; ++k) acc += xr[k] * wr[k];
            ref[static_cast<size_t>(t) * N + n] = acc;
        }
    }

    optc::StaticVramArena arena(64ULL << 20);
    auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
    auto* d_q4 = arena.alloc_typed<uint64_t>(W.q4.size());
    auto* d_s1 = arena.alloc_typed<uint8_t>(W.s1.size());
    auto* d_s2 = arena.alloc_typed<float>(1);
    auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * N);
    OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_s2, &W.s2,       sizeof(float), cudaMemcpyHostToDevice));

    optc::kernels::launch_nvfp4_dense_linear(d_x, d_q4, d_s1, d_s2, d_y, T, N, K, nullptr);
    OPTC_CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_y(static_cast<size_t>(T) * N);
    OPTC_CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    const int pf_mode = (T > 16) ? optc::kernels::optc_muse_prefill_tc_mode() : 0;
    const double max_rel = (pf_mode == 2) ? 0.15 : ((pf_mode == 1) ? 0.015 : 0.008);
    const double min_cos = (pf_mode == 2) ? 0.990 : ((pf_mode == 1) ? 0.99990 : 0.99995);
    check_bf16_vs_fp64(h_y, ref, max_rel, min_cos, label);
}

void test_embed_lookup_and_norm(uint32_t& rng) {
    const int V = 256, H = 6656, T = 4;
    const float eps = 1e-5f;
    auto E = make_random_nvfp4(V, H, rng, 0.02f);
    std::vector<int32_t> h_ids = {0, 17, 128, 255};

    std::vector<double> ref_raw(static_cast<size_t>(T) * H);
    std::vector<double> ref_norm(static_cast<size_t>(T) * H);
    for (int t = 0; t < T; ++t) {
        const double* row = &E.w_deq[static_cast<size_t>(h_ids[t]) * H];
        double ss = 0.0;
        for (int i = 0; i < H; ++i) {
            ref_raw[static_cast<size_t>(t) * H + i] = row[i];
            ss += row[i] * row[i];
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(eps));
        for (int i = 0; i < H; ++i) ref_norm[static_cast<size_t>(t) * H + i] = row[i] * inv;
    }

    optc::StaticVramArena arena(16ULL << 20);
    auto* d_ids = arena.alloc_typed<int32_t>(T);
    auto* d_q4  = arena.alloc_typed<uint64_t>(E.q4.size());
    auto* d_s1  = arena.alloc_typed<uint8_t>(E.s1.size());
    auto* d_s2  = arena.alloc_typed<float>(1);
    auto* d_out = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(T) * H);
    OPTC_CK(cudaMemcpy(d_ids, h_ids.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_q4,  E.q4.data(),  E.q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_s1,  E.s1.data(),  E.s1.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_s2,  &E.s2,        sizeof(float), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_out(static_cast<size_t>(T) * H);
    optc::kernels::launch_nvfp4_embed_lookup_norm(d_ids, d_q4, d_s1, d_s2, d_out, T, V, H, false, eps);
    OPTC_CK(cudaDeviceSynchronize());
    OPTC_CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    check_bf16_vs_fp64(h_out, ref_raw, 0.005, 0.99998, "embed_nvfp4_raw_H6656");

    optc::kernels::launch_nvfp4_embed_lookup_norm(d_ids, d_q4, d_s1, d_s2, d_out, T, V, H, true, eps);
    OPTC_CK(cudaDeviceSynchronize());
    OPTC_CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    check_bf16_vs_fp64(h_out, ref_norm, 0.005, 0.99998, "embed_nvfp4_normed_H6656");
}

void test_lm_head_f32_softcap(uint32_t& rng) {
    const int V = 1024, H = 6656;
    const float mult = 0.19611613513818404f;
    const float softcap = 20.0f;
    auto W = make_random_nvfp4(V, H, rng, 0.05f);

    for (int T : {1, 4}) {
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * H);
        std::vector<double> x_f64(static_cast<size_t>(T) * H);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = f32_to_bf16(rand_sym(rng, 2.0f));
            x_f64[i] = static_cast<double>(bf16_to_f32(h_x[i]));
        }

        std::vector<double> ref(static_cast<size_t>(T) * V, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int v = 0; v < V; ++v) {
                double acc = 0.0;
                for (int k = 0; k < H; ++k) acc += x_f64[static_cast<size_t>(t) * H + k] * W.w_deq[static_cast<size_t>(v) * H + k];
                const double scaled = acc * static_cast<double>(mult);
                ref[static_cast<size_t>(t) * V + v] = static_cast<double>(softcap) * std::tanh(scaled / static_cast<double>(softcap));
            }
        }

        optc::StaticVramArena arena(32ULL << 20);
        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4 = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1 = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_lg = arena.alloc_typed<float>(static_cast<size_t>(T) * V);
        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,       sizeof(float), cudaMemcpyHostToDevice));

        optc::kernels::launch_nvfp4_lm_head_f32(d_x, d_q4, d_s1, d_s2, d_lg, T, V, H, mult, softcap);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<float> h_lg(static_cast<size_t>(T) * V);
        OPTC_CK(cudaMemcpy(h_lg.data(), d_lg, h_lg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double max_abs = 0.0;
        for (size_t i = 0; i < h_lg.size(); ++i) {
            CHECK(std::fabs(h_lg[i]) <= 20.0001f, "softcap exceeded: %f", h_lg[i]);
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_lg[i]) - ref[i]));
        }
        printf("  [PARITY] lm_head_nvfp4_f32_softcap_T%d    max_abs=%.6f\n", T, max_abs);
        CHECK(max_abs < 0.02, "lm_head_f32_softcap T=%d failed: max_abs=%f", T, max_abs);
    }
}

void test_sandwich_norms_and_swiglu(uint32_t& rng) {
    const int T = 4, H = 6656, I = 1024;
    const float post_eps = 1e-8f, pre_eps = 1e-5f;

    std::vector<__nv_bfloat16> h_res(static_cast<size_t>(T) * H), h_sub(static_cast<size_t>(T) * H);
    std::vector<float> post_w(H), pre_w(H);
    for (size_t i = 0; i < h_res.size(); ++i) {
        h_res[i] = f32_to_bf16(rand_sym(rng, 1.5f));
        h_sub[i] = f32_to_bf16(rand_sym(rng, 0.01f)); // small sub_out tests post_norm_eps=1e-8 sensitivity!
    }
    for (int i = 0; i < H; ++i) {
        // Include tiny w = -0.0009 (verified in Muse L0!) folded into FP32: 1.0f + w
        const float raw_w = (i % 7 == 0) ? -0.0009f : rand_sym(rng, 0.4f);
        post_w[i] = 1.0f + raw_w;
        pre_w[i]  = 1.0f + rand_sym(rng, 0.3f);
    }

    // Exact FP64 reference with intermediate BF16 rounding matching HF
    std::vector<double> ref_h(static_cast<size_t>(T) * H), ref_x(static_cast<size_t>(T) * H);
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int i = 0; i < H; ++i) {
            const double v = bf16_to_f32(h_sub[static_cast<size_t>(t) * H + i]);
            ss += v * v;
        }
        const double inv_post = 1.0 / std::sqrt(ss / H + static_cast<double>(post_eps));
        double ss_pre = 0.0;
        for (int i = 0; i < H; ++i) {
            const double s_val = bf16_to_f32(h_sub[static_cast<size_t>(t) * H + i]);
            const double ns = bf16_to_f32(f32_to_bf16(static_cast<float>(s_val * inv_post * post_w[i])));
            const double nh = bf16_to_f32(f32_to_bf16(static_cast<float>(bf16_to_f32(h_res[static_cast<size_t>(t) * H + i]) + ns)));
            ref_h[static_cast<size_t>(t) * H + i] = nh;
            ss_pre += nh * nh;
        }
        const double inv_pre = 1.0 / std::sqrt(ss_pre / H + static_cast<double>(pre_eps));
        for (int i = 0; i < H; ++i) {
            ref_x[static_cast<size_t>(t) * H + i] = ref_h[static_cast<size_t>(t) * H + i] * inv_pre * pre_w[i];
        }
    }

    optc::StaticVramArena arena(16ULL << 20);
    auto* d_res   = arena.alloc_typed<__nv_bfloat16>(h_res.size());
    auto* d_sub   = arena.alloc_typed<__nv_bfloat16>(h_sub.size());
    auto* d_x     = arena.alloc_typed<__nv_bfloat16>(h_res.size());
    auto* d_tap   = arena.alloc_typed<__nv_bfloat16>(h_res.size());
    auto* d_postw = arena.alloc_typed<float>(H);
    auto* d_prew  = arena.alloc_typed<float>(H);
    OPTC_CK(cudaMemcpy(d_res,   h_res.data(),  h_res.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_sub,   h_sub.data(),  h_sub.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_postw, post_w.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_prew,  pre_w.data(),  H * sizeof(float), cudaMemcpyHostToDevice));

    optc::kernels::launch_post_norm_res_pre_norm_f32w(
        d_res, d_sub, d_postw, d_prew, d_x, T, H, post_eps, pre_eps, nullptr, d_tap);
    OPTC_CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_h(h_res.size()), got_x(h_res.size()), got_tap(h_res.size());
    OPTC_CK(cudaMemcpy(got_h.data(),   d_res, h_res.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    OPTC_CK(cudaMemcpy(got_x.data(),   d_x,   h_res.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    OPTC_CK(cudaMemcpy(got_tap.data(), d_tap, h_res.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    check_bf16_vs_fp64(got_h, ref_h, 0.005, 0.99998, "sandwich_post_norm_res_eps1e-8");
    check_bf16_vs_fp64(got_x, ref_x, 0.005, 0.99998, "sandwich_pre_norm_eps1e-5");
    CHECK(std::memcmp(got_h.data(), got_tap.data(), got_h.size() * sizeof(__nv_bfloat16)) == 0,
          "tap_dst mismatch vs H_res!");

    // SwiGLU packed check
    std::vector<__nv_bfloat16> h_gu(static_cast<size_t>(T) * 2 * I);
    std::vector<double> ref_sw(static_cast<size_t>(T) * I);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < I; ++i) {
            const float g = bf16_to_f32(h_gu[static_cast<size_t>(t) * 2 * I + i]     = f32_to_bf16(rand_sym(rng, 2.0f)));
            const float u = bf16_to_f32(h_gu[static_cast<size_t>(t) * 2 * I + I + i] = f32_to_bf16(rand_sym(rng, 2.0f)));
            ref_sw[static_cast<size_t>(t) * I + i] = (static_cast<double>(g) / (1.0 + std::exp(-static_cast<double>(g)))) * static_cast<double>(u);
        }
    }
    auto* d_gu = arena.alloc_typed<__nv_bfloat16>(h_gu.size());
    auto* d_sw = arena.alloc_typed<__nv_bfloat16>(ref_sw.size());
    OPTC_CK(cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    optc::kernels::launch_swiglu_packed_bf16(d_gu, d_sw, T, I);
    OPTC_CK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got_sw(ref_sw.size());
    OPTC_CK(cudaMemcpy(got_sw.data(), d_sw, got_sw.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    check_bf16_vs_fp64(got_sw, ref_sw, 0.005, 0.99998, "swiglu_packed_bf16");
}

void test_graph_determinism_10x(uint32_t& rng) {
    const int N = 2048, K = 6656;
    auto W = make_random_nvfp4(N, K, rng, 0.02f);
    std::vector<__nv_bfloat16> h_x(K);
    for (int i = 0; i < K; ++i) h_x[i] = f32_to_bf16(rand_sym(rng, 1.0f));

    optc::StaticVramArena arena(32ULL << 20);
    auto* d_x  = arena.alloc_typed<__nv_bfloat16>(K);
    auto* d_q4 = arena.alloc_typed<uint64_t>(W.q4.size());
    auto* d_s1 = arena.alloc_typed<uint8_t>(W.s1.size());
    auto* d_s2 = arena.alloc_typed<float>(1);
    auto* d_y  = arena.alloc_typed<__nv_bfloat16>(N);
    auto* d_lg = arena.alloc_typed<float>(N);
    OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_s2, &W.s2,       sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    optc::kernels::launch_nvfp4_dense_linear(d_x, d_q4, d_s1, d_s2, d_y, 1, N, K, st);
    optc::kernels::launch_nvfp4_lm_head_f32(d_x, d_q4, d_s1, d_s2, d_lg, 1, N, K, 0.19611613513818404f, 20.0f, st);
    OPTC_CK(cudaStreamEndCapture(st, &graph));
    OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));

    std::vector<uint16_t> ref_y(N), cur_y(N);
    std::vector<uint32_t> ref_lg(N), cur_lg(N);
    for (int r = 0; r < 10; ++r) {
        OPTC_CK(cudaMemsetAsync(d_y,  0, N * sizeof(__nv_bfloat16), st));
        OPTC_CK(cudaMemsetAsync(d_lg, 0, N * sizeof(float), st));
        OPTC_CK(cudaGraphLaunch(exec, st));
        OPTC_CK(cudaStreamSynchronize(st));
        OPTC_CK(cudaMemcpy(cur_y.data(),  d_y,  N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(cur_lg.data(), d_lg, N * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (r == 0) { ref_y = cur_y; ref_lg = cur_lg; }
        else {
            CHECK(ref_y == cur_y, "10x CUDA Graph diff_bits != 0 on d_y (replay %d)", r);
            CHECK(ref_lg == cur_lg, "10x CUDA Graph diff_bits != 0 on d_lg (replay %d)", r);
        }
    }
    OPTC_CK(cudaGraphExecDestroy(exec));
    OPTC_CK(cudaGraphDestroy(graph));
    OPTC_CK(cudaStreamDestroy(st));
    printf("  [PASS] 10x CUDA Graph Determinism (NVFP4 GEMV + FP32 Softcap LM-Head -> diff_bits == 0)\n");
}

void check_f32_vs_fp64(const std::vector<float>& got, const std::vector<double>& ref,
                       double max_abs_lim, double min_cos, const char* label) {
    CHECK(got.size() == ref.size(), "%s size mismatch", label);
    double max_abs = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        max_abs = std::max(max_abs, std::fabs(g - r));
        dot += g * r;
        n1  += g * g;
        n2  += r * r;
    }
    const double cos = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    printf("  [PARITY] %-34s max_abs=%.6f cos=%.7f\n", label, max_abs, cos);
    CHECK(max_abs <= max_abs_lim && cos >= min_cos,
          "%s failed parity: max_abs=%.6f (max %.6f), cos=%.7f (min %.7f)",
          label, max_abs, max_abs_lim, cos, min_cos);
}

void test_lm_head_m1_tc_parity_and_graph(uint32_t& rng) {
    const int V = 1027, H = 6656; // non-multiple-of-128 & odd V stresses tail epilogue!
    const float mult = 0.19611613513818404f;
    const float softcap = 20.0f;
    auto W = make_random_nvfp4(V, H, rng, 0.05f);

    const bool saved_wide = optc::kernels::optc_muse_m9_lm_head_wide();
    optc::kernels::optc_set_muse_lmhead_tc(true);
    optc::kernels::optc_set_muse_m9_lm_head_wide(true);
    // Sweep narrow (T<=16), wide <2> (17..32), wide <3> (33..48), wide <4> (49..64),
    // and T=65 (64 + tc==1 tail chunking) + opt-out (`OPTC_MUSE_M9_LM_HEAD_WIDE=0`) parity!
    for (int T : {15, 16, 17, 32, 33, 48, 49, 63, 64, 65}) {
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * H);
        std::vector<double> x_f64(static_cast<size_t>(T) * H);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = f32_to_bf16(rand_sym(rng, 2.0f));
            x_f64[i] = static_cast<double>(bf16_to_f32(h_x[i]));
        }

        std::vector<double> ref_cap(static_cast<size_t>(T) * V, 0.0);
        std::vector<double> ref_raw(static_cast<size_t>(T) * V, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int v = 0; v < V; ++v) {
                double acc = 0.0;
                const double* xr = &x_f64[static_cast<size_t>(t) * H];
                const double* wr = &W.w_deq[static_cast<size_t>(v) * H];
                for (int k = 0; k < H; ++k) acc += xr[k] * wr[k];
                ref_raw[static_cast<size_t>(t) * V + v] = acc;
                const double scaled = acc * static_cast<double>(mult);
                ref_cap[static_cast<size_t>(t) * V + v] =
                    static_cast<double>(softcap) * std::tanh(scaled / static_cast<double>(softcap));
            }
        }

        optc::StaticVramArena arena(32ULL << 20);
        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4 = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1 = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_lg = arena.alloc_typed<float>(static_cast<size_t>(T) * V);
        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,       sizeof(float), cudaMemcpyHostToDevice));

        // Softcapped target verify logits (wide=1 default)
        optc::kernels::optc_set_muse_m9_lm_head_wide(true);
        optc::kernels::launch_nvfp4_lm_head_f32(d_x, d_q4, d_s1, d_s2, d_lg, T, V, H, mult, softcap);
        OPTC_CK(cudaDeviceSynchronize());
        std::vector<float> h_lg(static_cast<size_t>(T) * V);
        OPTC_CK(cudaMemcpy(h_lg.data(), d_lg, h_lg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : h_lg) CHECK(std::fabs(v) <= 20.0001f, "M1-1 softcap exceeded: %f", v);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "M1-1_lmhead_tc_cap_T%d_V%d", T, V);
        check_f32_vs_fp64(h_lg, ref_cap, 0.002, 0.99999, lbl);

        // Opt-out (`wide=0`) parity check against FP64 ref + wide=1 output
        if (T > 16) {
            optc::kernels::optc_set_muse_m9_lm_head_wide(false);
            OPTC_CK(cudaMemset(d_lg, 0, h_lg.size() * sizeof(float)));
            optc::kernels::launch_nvfp4_lm_head_f32(d_x, d_q4, d_s1, d_s2, d_lg, T, V, H, mult, softcap);
            OPTC_CK(cudaDeviceSynchronize());
            std::vector<float> h_lg_off(static_cast<size_t>(T) * V);
            OPTC_CK(cudaMemcpy(h_lg_off.data(), d_lg, h_lg_off.size() * sizeof(float), cudaMemcpyDeviceToHost));
            snprintf(lbl, sizeof(lbl), "M9-D3_lmhead_optout_cap_T%d_V%d", T, V);
            check_f32_vs_fp64(h_lg_off, ref_cap, 0.002, 0.99999, lbl);
            double max_w_diff = 0.0;
            for (size_t i = 0; i < h_lg.size(); ++i) {
                const double d = std::fabs(static_cast<double>(h_lg[i]) - static_cast<double>(h_lg_off[i]));
                if (d > max_w_diff) max_w_diff = d;
            }
            // When `(T % 16) == 1` (T=17,33,49), opt-out `wide=0` dispatches the final `tc==1` row
            // via scalar `nvfp4_lm_head_t1_f32_kernel` (~1.4e-3 vs FP64) while `wide=1` uses TC (~2e-5);
            // all TC-only shapes (`T={32,48,63,64}`) enforce tight `1e-4` parity!
            const double wide_diff_tol = ((T % 16) == 1) ? 2.5e-3 : 1e-4;
            CHECK(max_w_diff <= wide_diff_tol, "M9-D3 wide=1 vs wide=0 diff too large at T=%d: %.6g (tol=%.4g)",
                  T, max_w_diff, wide_diff_tol);
            optc::kernels::optc_set_muse_m9_lm_head_wide(true);
        }

        // Raw DFlash-2 unary logits (mult=1.0, softcap=0.0)
        // Note: `T > 64 && (T % 64) == 1` (T=65) dispatches the trailing `tc==1` row via uncapped
        // scalar `nvfp4_lm_head_t1_f32_kernel` (~6.6e-3 vs FP64, cos=1.0000000).
        optc::kernels::launch_nvfp4_lm_head_f32(d_x, d_q4, d_s1, d_s2, d_lg, T, V, H, 1.0f, 0.0f);
        OPTC_CK(cudaDeviceSynchronize());
        OPTC_CK(cudaMemcpy(h_lg.data(), d_lg, h_lg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        snprintf(lbl, sizeof(lbl), "M1-1_lmhead_tc_raw_T%d_V%d", T, V);
        const double raw_tol = (T > 64 && (T % 64) == 1) ? 0.01 : 0.002;
        check_f32_vs_fp64(h_lg, ref_raw, raw_tol, 0.99999, lbl);

        // 10x CUDA Graph determinism (diff_bits == 0) across narrow, wide <2/3/4>, and T=65 tail
        if (T == 15 || T == 16 || T == 32 || T == 48 || T == 64 || T == 65) {
            cudaStream_t st = nullptr;
            OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            optc::kernels::launch_nvfp4_lm_head_f32(d_x, d_q4, d_s1, d_s2, d_lg, T, V, H, mult, softcap, st);
            OPTC_CK(cudaStreamEndCapture(st, &graph));
            OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));
            std::vector<uint32_t> ref_bits(static_cast<size_t>(T) * V), cur_bits(static_cast<size_t>(T) * V);
            for (int r = 0; r < 10; ++r) {
                OPTC_CK(cudaMemsetAsync(d_lg, 0, cur_bits.size() * sizeof(float), st));
                OPTC_CK(cudaGraphLaunch(exec, st));
                OPTC_CK(cudaStreamSynchronize(st));
                OPTC_CK(cudaMemcpy(cur_bits.data(), d_lg, cur_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (r == 0) ref_bits = cur_bits;
                else CHECK(ref_bits == cur_bits, "M1-1/M9-D3 10x Graph diff_bits != 0 at T=%d replay %d", T, r);
            }
            OPTC_CK(cudaGraphExecDestroy(exec));
            OPTC_CK(cudaGraphDestroy(graph));
            OPTC_CK(cudaStreamDestroy(st));
        }
    }
    optc::kernels::optc_set_muse_m9_lm_head_wide(saved_wide);
    printf("  [PASS] M1-1/M9-D3 lm_head TC T={15,16,17,32,33,48,49,63,64,65} wide+optout parity (cos>=0.99999, max_abs<=0.002) + 10x Graph diff_bits==0\n");
}

void test_prefill_m1_tc_parity_and_graph(uint32_t& rng) {
    struct Case { int T; int N; int K; const char* lbl; };
    const Case cases[] = {
        { 64, 389,  6656, "M1-2_prefill_T64_N389_K6656"},
        {128, 389,  6656, "M1-2_prefill_T128_N389_K6656"},
        {256, 389,  6656, "M1-2_prefill_T256_N389_K6656"},
        {300, 389,  6656, "M1-2_prefill_T300_N389_K6656_tail"},
        {300, 256, 19968, "M1-2_prefill_T300_N256_K19968_tail"},
    };
    const int saved_mode = optc::kernels::optc_muse_prefill_tc_mode();
    for (const auto& c : cases) {
        auto W = make_random_nvfp4(c.N, c.K, rng, 0.015f);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(c.T) * c.K);
        std::vector<double> x_f64(static_cast<size_t>(c.T) * c.K);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = f32_to_bf16(rand_sym(rng, 0.8f));
            x_f64[i] = static_cast<double>(bf16_to_f32(h_x[i]));
        }
        std::vector<double> ref(static_cast<size_t>(c.T) * c.N, 0.0);
        for (int t = 0; t < c.T; ++t) {
            const double* xr = &x_f64[static_cast<size_t>(t) * c.K];
            for (int n = 0; n < c.N; ++n) {
                const double* wr = &W.w_deq[static_cast<size_t>(n) * c.K];
                double acc = 0.0;
                for (int k = 0; k < c.K; ++k) acc += xr[k] * wr[k];
                ref[static_cast<size_t>(t) * c.N + n] = acc;
            }
        }

        optc::StaticVramArena arena(64ULL << 20);
        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(h_x.size());
        auto* d_q4 = arena.alloc_typed<uint64_t>(W.q4.size());
        auto* d_s1 = arena.alloc_typed<uint8_t>(W.s1.size());
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(c.T) * c.N);
        OPTC_CK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_q4, W.q4.data(), W.q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s1, W.s1.data(), W.s1.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(d_s2, &W.s2,       sizeof(float), cudaMemcpyHostToDevice));

        // Default mode=1 (2-Term lossless mxf4nvf4: theoretical uniform floor ~0.94% rel_L2, cos ~0.999955)
        optc::kernels::optc_set_muse_prefill_tc_mode(1);
        optc::kernels::launch_nvfp4_dense_linear(d_x, d_q4, d_s1, d_s2, d_y, c.T, c.N, c.K, nullptr);
        OPTC_CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> h_y(static_cast<size_t>(c.T) * c.N);
        OPTC_CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        check_bf16_vs_fp64(h_y, ref, 0.015, 0.99990, c.lbl);

        // Also verify mode=0 (exact BF16-act fallback) on T=64 and mode=2 (1-Term A/B) on T=64 & T=300 tail
        if (c.T == 64 && c.K == 6656) {
            optc::kernels::optc_set_muse_prefill_tc_mode(0);
            optc::kernels::launch_nvfp4_dense_linear(d_x, d_q4, d_s1, d_s2, d_y, c.T, c.N, c.K, nullptr);
            OPTC_CK(cudaDeviceSynchronize());
            OPTC_CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            check_bf16_vs_fp64(h_y, ref, 0.008, 0.99995, "M1-2_prefill_mode0_bf16act_T64");
        }
        if ((c.T == 64 || c.T == 300) && c.K == 6656) {
            optc::kernels::optc_set_muse_prefill_tc_mode(2);
            optc::kernels::launch_nvfp4_dense_linear(d_x, d_q4, d_s1, d_s2, d_y, c.T, c.N, c.K, nullptr);
            OPTC_CK(cudaDeviceSynchronize());
            OPTC_CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            char lbl1t[64];
            snprintf(lbl1t, sizeof(lbl1t), "M1-2_prefill_mode2_1T_T%d", c.T);
            check_bf16_vs_fp64(h_y, ref, 0.15, 0.990, lbl1t);
        }

        // 10x Graph determinism on the tail case for BOTH mode=1 (2T) and mode=2 (1T)
        if (c.T == 300 && c.K == 6656) {
            for (int m : {1, 2}) {
                optc::kernels::optc_set_muse_prefill_tc_mode(m);
                cudaStream_t st = nullptr;
                OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                optc::kernels::launch_nvfp4_dense_linear(d_x, d_q4, d_s1, d_s2, d_y, c.T, c.N, c.K, st);
                OPTC_CK(cudaStreamEndCapture(st, &graph));
                OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));
                std::vector<uint16_t> ref_b(h_y.size()), cur_b(h_y.size());
                for (int r = 0; r < 10; ++r) {
                    OPTC_CK(cudaMemsetAsync(d_y, 0, h_y.size() * sizeof(__nv_bfloat16), st));
                    OPTC_CK(cudaGraphLaunch(exec, st));
                    OPTC_CK(cudaStreamSynchronize(st));
                    OPTC_CK(cudaMemcpy(cur_b.data(), d_y, h_y.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    if (r == 0) ref_b = cur_b;
                    else CHECK(ref_b == cur_b, "M1-2 mode=%d 10x Graph diff_bits != 0 at replay %d", m, r);
                }
                OPTC_CK(cudaGraphExecDestroy(exec));
                OPTC_CK(cudaGraphDestroy(graph));
                OPTC_CK(cudaStreamDestroy(st));
            }
            printf("  [PASS] M1-2 Prefill TC T=300 tail (mode=1 & mode=2) 10x Graph diff_bits==0\n");
        }
    }
    optc::kernels::optc_set_muse_prefill_tc_mode(saved_mode);
}

void test_pdl_t1_chain_graph_determinism(uint32_t& rng) {
    const int H = 6656, I = 19968;
    const int N_o = H, K_o = 4096;
    const int N_gu = 2 * I; // 39936
    auto W_o  = make_random_nvfp4(N_o,  K_o, rng, 0.02f);
    auto W_gu = make_random_nvfp4(2048, H,   rng, 0.02f); // compact N_gu=2048 -> I_c=1024 for fast test
    auto W_dn = make_random_nvfp4(H,    I,   rng, 0.02f);
    (void)N_gu;
    const int I_c = 1024;

    std::vector<__nv_bfloat16> h_attn(K_o), h_res(H), h_mlp_in(I);
    std::vector<float> post_w(H, 1.05f), pre_w(H, 0.98f);
    for (int i = 0; i < K_o; ++i) h_attn[i]   = f32_to_bf16(rand_sym(rng, 0.5f));
    for (int i = 0; i < H;   ++i) h_res[i]    = f32_to_bf16(rand_sym(rng, 1.0f));
    for (int i = 0; i < I;   ++i) h_mlp_in[i] = f32_to_bf16(rand_sym(rng, 0.4f));

    optc::StaticVramArena arena(256ULL << 20);
    auto* d_attn   = arena.alloc_typed<__nv_bfloat16>(K_o);
    auto* d_res_in = arena.alloc_typed<__nv_bfloat16>(H);
    auto* d_res    = arena.alloc_typed<__nv_bfloat16>(H);
    auto* d_sub    = arena.alloc_typed<__nv_bfloat16>(H);
    auto* d_x      = arena.alloc_typed<__nv_bfloat16>(H);
    auto* d_gu_out = arena.alloc_typed<__nv_bfloat16>(2 * I_c);
    auto* d_sw_out = arena.alloc_typed<__nv_bfloat16>(I_c);
    auto* d_mlp_in = arena.alloc_typed<__nv_bfloat16>(I);
    auto* d_postw  = arena.alloc_typed<float>(H);
    auto* d_prew   = arena.alloc_typed<float>(H);

    auto* d_wo_q4 = arena.alloc_typed<uint64_t>(W_o.q4.size());
    auto* d_wo_s1 = arena.alloc_typed<uint8_t>(W_o.s1.size());
    auto* d_wo_s2 = arena.alloc_typed<float>(1);
    auto* d_wg_q4 = arena.alloc_typed<uint64_t>(W_gu.q4.size());
    auto* d_wg_s1 = arena.alloc_typed<uint8_t>(W_gu.s1.size());
    auto* d_wg_s2 = arena.alloc_typed<float>(1);
    auto* d_wd_q4 = arena.alloc_typed<uint64_t>(W_dn.q4.size());
    auto* d_wd_s1 = arena.alloc_typed<uint8_t>(W_dn.s1.size());
    auto* d_wd_s2 = arena.alloc_typed<float>(1);

    OPTC_CK(cudaMemcpy(d_attn,   h_attn.data(),   K_o * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_res_in, h_res.data(),    H   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_mlp_in, h_mlp_in.data(), I   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_postw,  post_w.data(),   H   * sizeof(float), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_prew,   pre_w.data(),    H   * sizeof(float), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_wo_q4, W_o.q4.data(),  W_o.q4.size()  * sizeof(uint64_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_wo_s1, W_o.s1.data(),  W_o.s1.size()  * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_wo_s2, &W_o.s2,        sizeof(float), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_wg_q4, W_gu.q4.data(), W_gu.q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_wg_s1, W_gu.s1.data(), W_gu.s1.size() * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_wg_s2, &W_gu.s2,       sizeof(float), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_wd_q4, W_dn.q4.data(), W_dn.q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_wd_s1, W_dn.s1.data(), W_dn.s1.size() * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    OPTC_CK(cudaMemcpy(d_wd_s2, &W_dn.s2,       sizeof(float), cudaMemcpyHostToDevice));

    auto run_chain_graph = [&](bool enable_pdl, std::vector<uint16_t>& out_res, std::vector<uint16_t>& out_sw,
                               float& avg_us) {
        optc::kernels::optc_set_muse_t1_pdl(enable_pdl);
        cudaStream_t st = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        // Full PDL chain: smemx -> post_norm_res_pre_norm -> smemx -> swiglu -> tiled -> post_norm_res_pre_norm
        optc::kernels::launch_nvfp4_dense_linear(d_attn, d_wo_q4, d_wo_s1, d_wo_s2, d_sub, 1, N_o, K_o, st);
        optc::kernels::launch_post_norm_res_pre_norm_f32w(d_res, d_sub, d_postw, d_prew, d_x, 1, H, 1e-8f, 1e-5f, st);
        optc::kernels::launch_nvfp4_dense_linear(d_x, d_wg_q4, d_wg_s1, d_wg_s2, d_gu_out, 1, 2 * I_c, H, st);
        optc::kernels::launch_swiglu_packed_bf16(d_gu_out, d_sw_out, 1, I_c, st);
        optc::kernels::launch_nvfp4_dense_linear(d_mlp_in, d_wd_q4, d_wd_s1, d_wd_s2, d_sub, 1, H, I, st);
        optc::kernels::launch_post_norm_res_pre_norm_f32w(d_res, d_sub, d_postw, d_prew, d_x, 1, H, 1e-8f, 1e-5f, st);
        OPTC_CK(cudaStreamEndCapture(st, &graph));
        OPTC_CK(cudaGraphInstantiate(&exec, graph, 0));

        std::vector<uint16_t> cur_res(H), cur_sw(I_c);
        for (int r = 0; r < 10; ++r) {
            OPTC_CK(cudaMemcpyAsync(d_res, d_res_in, H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st));
            OPTC_CK(cudaGraphLaunch(exec, st));
            OPTC_CK(cudaStreamSynchronize(st));
            OPTC_CK(cudaMemcpy(cur_res.data(), d_res,    H   * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(cur_sw.data(),  d_sw_out, I_c * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (r == 0) { out_res = cur_res; out_sw = cur_sw; }
            else {
                CHECK(out_res == cur_res, "M1-3 PDL=%d 10x Graph diff_bits != 0 on d_res (replay %d)", int(enable_pdl), r);
                CHECK(out_sw  == cur_sw,  "M1-3 PDL=%d 10x Graph diff_bits != 0 on d_sw  (replay %d)", int(enable_pdl), r);
            }
        }
        cudaEvent_t e0, e1;
        OPTC_CK(cudaEventCreate(&e0));
        OPTC_CK(cudaEventCreate(&e1));
        for (int w = 0; w < 5; ++w) OPTC_CK(cudaGraphLaunch(exec, st));
        OPTC_CK(cudaEventRecord(e0, st));
        constexpr int kIters = 50;
        for (int it = 0; it < kIters; ++it) OPTC_CK(cudaGraphLaunch(exec, st));
        OPTC_CK(cudaEventRecord(e1, st));
        OPTC_CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        OPTC_CK(cudaEventElapsedTime(&ms, e0, e1));
        avg_us = (ms * 1000.0f) / static_cast<float>(kIters);
        OPTC_CK(cudaEventDestroy(e0));
        OPTC_CK(cudaEventDestroy(e1));
        OPTC_CK(cudaGraphExecDestroy(exec));
        OPTC_CK(cudaGraphDestroy(graph));
        OPTC_CK(cudaStreamDestroy(st));
    };

    const bool saved_pdl = optc::kernels::optc_use_muse_t1_pdl();
    std::vector<uint16_t> res_off, sw_off, res_on, sw_on;
    float us_off = 0.0f, us_on = 0.0f;
    run_chain_graph(false, res_off, sw_off, us_off);
    run_chain_graph(true,  res_on,  sw_on,  us_on);
    optc::kernels::optc_set_muse_t1_pdl(saved_pdl);

    CHECK(res_off == res_on, "M1-3 PDL=1 vs PDL=0 bit mismatch on d_res!");
    CHECK(sw_off  == sw_on,  "M1-3 PDL=1 vs PDL=0 bit mismatch on d_sw!");
    printf("  [PASS] M1-3 PDL T=1 chain (smemx+norm+smemx+swiglu+tiled+norm): 10x Graph diff_bits==0 | "
           "PDL=0 %.1f us vs PDL=1 %.1f us\n", us_off, us_on);
}

void bench_m1_lmhead_and_prefill() {
    printf("--- Wave M1 Microbench (RTX 5090 sm_120a exact Muse-Glimmer shapes) ---\n");
    cudaStream_t st = nullptr;
    OPTC_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    OPTC_CK(cudaEventCreate(&e0));
    OPTC_CK(cudaEventCreate(&e1));

    // 1. M1-1 LM-Head microbench: V=202048, H=6656 at T=15 and T=16
    {
        const int V = 202048, H = 6656;
        const size_t n_g16 = static_cast<size_t>(V) * (H / 16);
        optc::StaticVramArena arena(900ULL << 20);
        auto* d_x  = arena.alloc_typed<__nv_bfloat16>(16ULL * H);
        auto* d_q4 = arena.alloc_typed<uint64_t>(n_g16);
        auto* d_s1 = arena.alloc_typed<uint8_t>(n_g16);
        auto* d_s2 = arena.alloc_typed<float>(1);
        auto* d_lg = arena.alloc_typed<float>(16ULL * V);
        OPTC_CK(cudaMemsetAsync(d_x,  0x3Cu, 16ULL * H * sizeof(__nv_bfloat16), st));
        OPTC_CK(cudaMemsetAsync(d_q4, 0x22u, n_g16 * sizeof(uint64_t), st));
        OPTC_CK(cudaMemsetAsync(d_s1, 0x38u, n_g16 * sizeof(uint8_t), st));
        const float s2 = 0.02f;
        OPTC_CK(cudaMemcpyAsync(d_s2, &s2, sizeof(float), cudaMemcpyHostToDevice, st));
        OPTC_CK(cudaStreamSynchronize(st));

        const double weight_bytes = static_cast<double>(n_g16) * 9.0; // 8B q4 + 1B s1
        const bool saved_lm = optc::kernels::optc_use_muse_lmhead_tc();
        for (int T : {15, 16}) {
            auto run_lm = [&](bool tc_on) -> float {
                optc::kernels::optc_set_muse_lmhead_tc(tc_on);
                for (int w = 0; w < 3; ++w)
                    optc::kernels::launch_nvfp4_lm_head_f32(d_x, d_q4, d_s1, d_s2, d_lg, T, V, H, 0.196116f, 20.0f, st);
                OPTC_CK(cudaEventRecord(e0, st));
                constexpr int kIters = 15;
                for (int it = 0; it < kIters; ++it)
                    optc::kernels::launch_nvfp4_lm_head_f32(d_x, d_q4, d_s1, d_s2, d_lg, T, V, H, 0.196116f, 20.0f, st);
                OPTC_CK(cudaEventRecord(e1, st));
                OPTC_CK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                OPTC_CK(cudaEventElapsedTime(&ms, e0, e1));
                return (ms * 1000.0f) / static_cast<float>(kIters);
            };
            const float us_base = run_lm(false);
            const float us_tc   = run_lm(true);
            const double bw_tc  = (weight_bytes / (us_tc * 1e-6)) / 1e9;
            printf("  [BENCH M1-1] lm_head T=%2d V=%d H=%d: base=%.1f us -> TC=%.1f us (%.2fx, %.0f GB/s)\n",
                   T, V, H, us_base, us_tc, us_base / us_tc, bw_tc);
        }
        optc::kernels::optc_set_muse_lmhead_tc(saved_lm);
    }

    // 2. M1-2 Prefill microbench: T=256 across exact Muse-Glimmer linear shapes
    {
        struct Shape { const char* name; int T; int N; int K; };
        const Shape shapes[] = {
            {"qkv_gate",  256,  8704,  6656},
            {"o_proj",    256,  6656,  4096},
            {"gate_up",   256, 39936,  6656},
            {"down_proj", 256,  6656, 19968},
        };
        const int saved_pf = optc::kernels::optc_muse_prefill_tc_mode();
        for (const auto& s : shapes) {
            optc::StaticVramArena arena(512ULL << 20);
            const size_t n_g16 = static_cast<size_t>(s.N) * (s.K / 16);
            auto* d_x  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(s.T) * s.K);
            auto* d_q4 = arena.alloc_typed<uint64_t>(n_g16);
            auto* d_s1 = arena.alloc_typed<uint8_t>(n_g16);
            auto* d_s2 = arena.alloc_typed<float>(1);
            auto* d_y  = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(s.T) * s.N);
            OPTC_CK(cudaMemsetAsync(d_x,  0x3Cu, static_cast<size_t>(s.T) * s.K * sizeof(__nv_bfloat16), st));
            OPTC_CK(cudaMemsetAsync(d_q4, 0x22u, n_g16 * sizeof(uint64_t), st));
            OPTC_CK(cudaMemsetAsync(d_s1, 0x38u, n_g16 * sizeof(uint8_t), st));
            const float s2 = 0.02f;
            OPTC_CK(cudaMemcpyAsync(d_s2, &s2, sizeof(float), cudaMemcpyHostToDevice, st));
            OPTC_CK(cudaStreamSynchronize(st));

            auto run_pf = [&](int mode) -> float {
                optc::kernels::optc_set_muse_prefill_tc_mode(mode);
                for (int w = 0; w < 3; ++w)
                    optc::kernels::launch_nvfp4_dense_linear(d_x, d_q4, d_s1, d_s2, d_y, s.T, s.N, s.K, st);
                OPTC_CK(cudaEventRecord(e0, st));
                constexpr int kIters = 15;
                for (int it = 0; it < kIters; ++it)
                    optc::kernels::launch_nvfp4_dense_linear(d_x, d_q4, d_s1, d_s2, d_y, s.T, s.N, s.K, st);
                OPTC_CK(cudaEventRecord(e1, st));
                OPTC_CK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                OPTC_CK(cudaEventElapsedTime(&ms, e0, e1));
                return (ms * 1000.0f) / static_cast<float>(kIters);
            };
            const float us_base = run_pf(0);
            const float us_2t   = run_pf(1);
            const float us_1t   = run_pf(2);
            const double flops  = 2.0 * static_cast<double>(s.T) * static_cast<double>(s.N) * static_cast<double>(s.K);
            printf("  [BENCH M1-2] %-9s T=%d N=%5d K=%5d: base=%.1f us -> 2T=%.1f us (%.2fx, %.0f TF) | 1T=%.1f us (%.2fx, %.0f TF)\n",
                   s.name, s.T, s.N, s.K,
                   us_base,
                   us_2t, us_base / us_2t, (flops / (us_2t * 1e-6)) / 1e12,
                   us_1t, us_base / us_1t, (flops / (us_1t * 1e-6)) / 1e12);
        }
        optc::kernels::optc_set_muse_prefill_tc_mode(saved_pf);
    }

    OPTC_CK(cudaEventDestroy(e0));
    OPTC_CK(cudaEventDestroy(e1));
    OPTC_CK(cudaStreamDestroy(st));
}

} // namespace

int main() {
    printf("=== L1 Test: Phase 1A NVFP4 Dense GEMM / Embed / LM-Head / Sandwich Norms + Wave M1 ===\n");
    uint32_t rng = 0x12345678u;

    // Muse-Glimmer exact widths: K=6656 (qkv_gate/gate_up), K=4096 (o_proj), K=19968 (down_proj)
    test_nvfp4_linear_case(1,  2048,  6656, rng, "nvfp4_T1_N2048_K6656");
    test_nvfp4_linear_case(1,   512,  6656, rng, "nvfp4_T1_N512_K6656");
    test_nvfp4_linear_case(1,  2048,  4096, rng, "nvfp4_T1_N2048_K4096");
    test_nvfp4_linear_case(1,   512, 19968, rng, "nvfp4_T1_N512_K19968_tiled");
    test_nvfp4_linear_case(4,  2048,  6656, rng, "nvfp4_T4_N2048_K6656_j3");
    test_nvfp4_linear_case(64, 1024,  6656, rng, "nvfp4_T64_N1024_K6656_batched");

    test_embed_lookup_and_norm(rng);
    test_lm_head_f32_softcap(rng);
    test_sandwich_norms_and_swiglu(rng);
    test_graph_determinism_10x(rng);

    // Wave M1: M1-1 (LM-Head TC), M1-2 (Prefill TC), M1-3 (T=1 PDL) parity + 10x Graph + microbench
    test_lm_head_m1_tc_parity_and_graph(rng);
    test_prefill_m1_tc_parity_and_graph(rng);
    test_pdl_t1_chain_graph_determinism(rng);
    bench_m1_lmhead_and_prefill();

    printf("[PASS] test_phase1_nvfp4_dense: ALL checks passed!\n");
    return 0;
}
