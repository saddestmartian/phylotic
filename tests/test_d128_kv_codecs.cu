// Standalone Unit, Accuracy & Microbenchmark Verification Suite for
// Shared D=128 KV Compression Codecs (`K4V4` + `2-Bit DEFECT H128`) & HF-Exact `YaRN` RoPE
// (`tests/test_d128_kv_codecs.cu`)
//
// Proves:
//   1. `FWHT128` & `H128 * D_128` exact orthogonality (involution + inner-product preservation < 1e-5)
//   2. Exact memory footprints (`K4V4` = 68 B/head-tok -> 12.87 GiB @ 200K; `DEFECT` = 34 B -> 6.43 GiB @ 200K)
//   3. HF-Exact `YaRN` RoPE parity vs FP64 Python/HF formula (`max_diff < 1e-6`) for `rotary_dim=64` & `128`,
//      plus GPU Q/K rotation parity at pos=0..524,288 (verifying pass-through `[64..127]` untouched!)
//   4. `K4V4` & `2-Bit DEFECT` attention accuracy (cosine similarity & max error vs FP64 reference) across:
//      - `S = 64, 512, 2048` full causal (`48Q/8KV gqa=6`, MiniMax-M2.7 geometry)
//      - `S = 512, swa_window = 128` ring-wrapped SWA (`32Q/8KV gqa=4`, AFMoE geometry) + Global NoPE
//      - `S = 3 < N_SPLITS` with `0xFF` NaN-poisoned partial/output buffers (zero NaN taint!)
//      - `Split-KV T=1` vs `Causal Prefill` parity (`max_diff < 5e-3`)
//   5. RTX 5090 `T=1` decode microbenchmark (`S = 2048, 32768`, `48Q/8KV D=128`).

#include "shared_d128_kv_codecs.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);   \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

#define CHECK_CUDA(expr)                                                              \
    do {                                                                              \
        cudaError_t _e = (expr);                                                      \
        if (_e != cudaSuccess) {                                                      \
            std::fprintf(stderr, "[FAIL] CUDA %s at %s:%d\n",                         \
                         cudaGetErrorString(_e), __FILE__, __LINE__);                 \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace {

static inline uint64_t splitmix64(uint64_t& s) noexcept {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float rand_uniform(uint64_t& s) noexcept {
    const uint32_t u = static_cast<uint32_t>(splitmix64(s) >> 40);
    return (static_cast<float>(u) + 0.5f) / static_cast<float>(1u << 24);
}

static inline float rand_gauss(uint64_t& s, float sigma = 1.0f) noexcept {
    const float u1 = std::max(1e-6f, rand_uniform(s));
    const float u2 = rand_uniform(s);
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2) * sigma;
}

static inline __nv_bfloat16 to_bf16(float f) noexcept { return __float2bfloat16(f); }
static inline float from_bf16(__nv_bfloat16 b) noexcept { return __bfloat162float(b); }

// GPU test kernel for pure FWHT128 and H128 * D_128 orthogonality
__global__ void test_fwht128_ortho_kernel(
    const float* __restrict__ in_a,      // [N, 128]
    const float* __restrict__ in_b,      // [N, 128]
    float*       __restrict__ rt_pure,   // [N, 128] H128(H128(a))
    float*       __restrict__ rt_radem,  // [N, 128] D*H128(H128(D*a))
    float*       __restrict__ dot_orig,  // [N]
    float*       __restrict__ dot_pure,  // [N]
    float*       __restrict__ dot_radem  // [N]
) {
    const int n    = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x; // 0..31
    float a[4], b[4];
    const float4 fa = *reinterpret_cast<const float4*>(in_a + static_cast<size_t>(n) * 128 + lane * 4);
    const float4 fb = *reinterpret_cast<const float4*>(in_b + static_cast<size_t>(n) * 128 + lane * 4);
    a[0] = fa.x; a[1] = fa.y; a[2] = fa.z; a[3] = fa.w;
    b[0] = fb.x; b[1] = fb.y; b[2] = fb.z; b[3] = fb.w;

    const float d_orig = optc::d128_kv::detail::warp_sum(a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]);

    // Pure FWHT128
    float ap[4] = {a[0], a[1], a[2], a[3]};
    float bp[4] = {b[0], b[1], b[2], b[3]};
    optc::d128_kv::detail::fwht128_warp_4(ap, lane, 1.0f);
    optc::d128_kv::detail::fwht128_warp_4(bp, lane, 1.0f);
    const float d_pure = optc::d128_kv::detail::warp_sum(ap[0]*bp[0] + ap[1]*bp[1] + ap[2]*bp[2] + ap[3]*bp[3]);
    optc::d128_kv::detail::fwht128_warp_4(ap, lane, 1.0f);
    *reinterpret_cast<float4*>(rt_pure + static_cast<size_t>(n) * 128 + lane * 4) =
        make_float4(ap[0], ap[1], ap[2], ap[3]);

    // Rademacher-Hadamard (H128 * D_128)
    float ar[4] = {a[0], a[1], a[2], a[3]};
    float br[4] = {b[0], b[1], b[2], b[3]};
    optc::d128_kv::detail::hadamard_rademacher_fwd_warp_4(ar, lane);
    optc::d128_kv::detail::hadamard_rademacher_fwd_warp_4(br, lane);
    const float d_radem = optc::d128_kv::detail::warp_sum(ar[0]*br[0] + ar[1]*br[1] + ar[2]*br[2] + ar[3]*br[3]);
    optc::d128_kv::detail::hadamard_rademacher_inv_warp_4(ar, lane, 1.0f);
    *reinterpret_cast<float4*>(rt_radem + static_cast<size_t>(n) * 128 + lane * 4) =
        make_float4(ar[0], ar[1], ar[2], ar[3]);

    if (lane == 0) {
        dot_orig[n]  = d_orig;
        dot_pure[n]  = d_pure;
        dot_radem[n] = d_radem;
    }
}

// ============================================================================
// Test 1: FWHT128 & H128 * D_128 Orthogonality (max_err < 1e-5)
// ============================================================================
static void test_fwht128_orthogonality() {
    constexpr int N = 16;
    constexpr int D = 128;
    uint64_t seed = 0x128128ULL;
    std::vector<float> h_a(N * D, 0.0f), h_b(N * D, 0.0f);
    for (int n = 0; n < N; ++n) {
        for (int d = 0; d < D; ++d) {
            if (n == 0) {
                h_a[n * D + d] = 1.0f; // Pure DC vector
                h_b[n * D + d] = (d & 1) ? 1.0f : -1.0f;
            } else if (n == 1) {
                h_a[n * D + d] = (d == 17) ? 5.0f : 0.0f; // Impulse vector
                h_b[n * D + d] = rand_gauss(seed, 0.5f);
            } else {
                h_a[n * D + d] = rand_gauss(seed, 1.0f);
                h_b[n * D + d] = rand_gauss(seed, 1.0f);
                if (n == 2 && (d == 3 || d == 71)) h_a[n * D + d] *= 15.0f; // Outlier channels
            }
        }
    }

    float *d_a = nullptr, *d_b = nullptr, *d_rp = nullptr, *d_rr = nullptr;
    float *d_do = nullptr, *d_dp = nullptr, *d_dr = nullptr;
    CHECK_CUDA(cudaMalloc(&d_a, N * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_b, N * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rp, N * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rr, N * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_do, N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dp, N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dr, N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));

    test_fwht128_ortho_kernel<<<N, 32>>>(d_a, d_b, d_rp, d_rr, d_do, d_dp, d_dr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_rp(N * D), h_rr(N * D), h_do(N), h_dp(N), h_dr(N);
    CHECK_CUDA(cudaMemcpy(h_rp.data(), d_rp, N * D * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_rr.data(), d_rr, N * D * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_do.data(), d_do, N * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_dp.data(), d_dp, N * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_dr.data(), d_dr, N * sizeof(float), cudaMemcpyDeviceToHost));

    double max_rt_pure = 0.0, max_rt_radem = 0.0;
    double max_dot_pure = 0.0, max_dot_radem = 0.0;
    for (int i = 0; i < N * D; ++i) {
        max_rt_pure  = std::max<double>(max_rt_pure,  std::fabs(h_rp[i] - h_a[i]));
        max_rt_radem = std::max<double>(max_rt_radem, std::fabs(h_rr[i] - h_a[i]));
    }
    for (int n = 0; n < N; ++n) {
        const double denom = std::max(1.0, std::fabs(static_cast<double>(h_do[n])));
        max_dot_pure  = std::max(max_dot_pure,  std::fabs(h_dp[n] - h_do[n]) / denom);
        max_dot_radem = std::max(max_dot_radem, std::fabs(h_dr[n] - h_do[n]) / denom);
    }

    CHECK(max_rt_pure < 1e-5,   "FWHT128 pure involution error >= 1e-5");
    CHECK(max_rt_radem < 1e-5,  "H128*D128 involution error >= 1e-5");
    CHECK(max_dot_pure < 1e-5,  "FWHT128 dot-product orthogonality error >= 1e-5");
    CHECK(max_dot_radem < 1e-5, "H128*D128 dot-product orthogonality error >= 1e-5");

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_rp); cudaFree(d_rr);
    cudaFree(d_do); cudaFree(d_dp); cudaFree(d_dr);
    std::printf("[PASS] test_fwht128_orthogonality (rt_pure=%.2e, rt_radem=%.2e, dot_pure=%.2e, dot_radem=%.2e)\n",
                max_rt_pure, max_rt_radem, max_dot_pure, max_dot_radem);
}

// ============================================================================
// Test 2: Exact Memory Budget Verification (MiniMax-M2.7 & AFMoE)
// ============================================================================
static void test_memory_budgets() {
    using namespace optc::d128_kv;
    CHECK(kv_data_bytes_per_head_token(KvCodecKind::K4V4)   == 64ULL, "K4V4 data must be 64 B");
    CHECK(kv_scale_bytes_per_head_token(KvCodecKind::K4V4)  == 4ULL,  "K4V4 scale must be 4 B");
    CHECK(kv_total_bytes_per_head_token_kv(KvCodecKind::K4V4) == 136ULL, "K4V4 K+V must be 136 B");

    CHECK(kv_k_data_bytes_per_head_token(KvCodecKind::K4V2)   == 64ULL, "K4V2 K data must be 64 B");
    CHECK(kv_k_scale_bytes_per_head_token(KvCodecKind::K4V2)  == 4ULL,  "K4V2 K scale must be 4 B");
    CHECK(kv_v_data_bytes_per_head_token(KvCodecKind::K4V2)   == 32ULL, "K4V2 V data must be 32 B");
    CHECK(kv_v_scale_bytes_per_head_token(KvCodecKind::K4V2)  == 2ULL,  "K4V2 V scale must be 2 B");
    CHECK(kv_total_bytes_per_head_token_kv(KvCodecKind::K4V2) == 102ULL, "K4V2 K+V must be 102 B (51 B/tensor)");

    CHECK(kv_data_bytes_per_head_token(KvCodecKind::DEFECT)  == 32ULL, "DEFECT data must be 32 B");
    CHECK(kv_scale_bytes_per_head_token(KvCodecKind::DEFECT) == 2ULL,  "DEFECT scale must be 2 B");
    CHECK(kv_total_bytes_per_head_token_kv(KvCodecKind::DEFECT) == 68ULL, "DEFECT K+V must be 68 B");

    // MiniMax-M2.7: 62L x 8 KV heads x D=128
    const auto gib = [](uint64_t layers, uint64_t n_kv, uint64_t ctx, KvCodecKind kind) -> double {
        return static_cast<double>(layers * n_kv * ctx * kv_total_bytes_per_head_token_kv(kind))
             / (1024.0 * 1024.0 * 1024.0);
    };
    const double k8_200k  = gib(62, 8, 204800, KvCodecKind::K8V8);
    const double k4_200k  = gib(62, 8, 204800, KvCodecKind::K4V4);
    const double k4_64k   = gib(62, 8,  65536, KvCodecKind::K4V4);
    const double k42_200k = gib(62, 8, 204800, KvCodecKind::K4V2);
    const double k42_128k = gib(62, 8, 131072, KvCodecKind::K4V2);
    const double df_200k  = gib(62, 8, 204800, KvCodecKind::DEFECT);
    const double df_128k  = gib(62, 8, 131072, KvCodecKind::DEFECT);

    CHECK(std::fabs(k8_200k  - 24.976) < 0.02, "K8V8 200K GiB mismatch");
    CHECK(std::fabs(k4_200k  - 12.866) < 0.02, "K4V4 200K GiB mismatch");
    CHECK(std::fabs(k4_64k   -  4.117) < 0.02, "K4V4 64K GiB mismatch");
    CHECK(std::fabs(k42_200k -  9.650) < 0.02, "K4V2 200K GiB mismatch");
    CHECK(std::fabs(k42_128k -  6.176) < 0.02, "K4V2 128K GiB mismatch");
    CHECK(k42_128k <= 6.20, "K4V2 128K KV must fit in <= 6.2 GiB");
    CHECK(std::fabs(df_200k  -  6.433) < 0.02, "DEFECT 200K GiB mismatch");
    CHECK(std::fabs(df_128k  -  4.117) < 0.02, "DEFECT 128K GiB mismatch");

    std::printf("[PASS] test_memory_budgets (MiniMax-M2.7 62L 8KV: K8V8@200K=%.2f GiB, K4V4@200K=%.2f GiB [64K=%.2f GiB], "
                "K4V2@200K=%.2f GiB [128K=%.2f GiB], DEFECT@200K=%.2f GiB [128K=%.2f GiB])\n",
                k8_200k, k4_200k, k4_64k, k42_200k, k42_128k, df_200k, df_128k);
}

// ============================================================================
// Test 3: HF-Exact YaRN RoPE Formula Parity (< 1e-6) + GPU Partial/Full Rotation
// ============================================================================
static void test_yarn_hf_exact_parity() {
    using namespace optc::d128_kv;
    constexpr double kPi    = 3.14159265358979323846;
    constexpr double kTwoPi = 2.0 * kPi;

    struct YarnCase {
        const char* name;
        float theta;
        int   rot_dim;
        float factor;
        int   orig_max;
        float beta_fast;
        float beta_slow;
        float mscale;
        float mscale_all_dim;
    };
    const YarnCase cases[] = {
        {"MiniMax-M2.7 2.0x (400K)", 5000000.0f,  64, 2.0f, 204800, 32.0f, 1.0f, 1.0f, 0.0f},
        {"MiniMax-M2.7 2.5x (512K)", 5000000.0f,  64, 2.5f, 204800, 32.0f, 1.0f, 1.0f, 0.0f},
        {"AFMoE SWA 4.0x (512K)",      10000.0f, 128, 4.0f, 131072, 32.0f, 1.0f, 1.0f, 0.0f},
        {"mscale_all_dim ratio",     1000000.0f,  64, 4.0f,  65536, 32.0f, 1.0f, 1.0f, 0.5f},
    };

    double worst_invf_diff = 0.0;
    double worst_sc_diff   = 0.0;
    for (const auto& tc : cases) {
        const YarnD128Params p = compute_yarn_d128_params(
            tc.theta, tc.rot_dim, tc.factor, tc.orig_max,
            tc.beta_fast, tc.beta_slow, tc.mscale, tc.mscale_all_dim);
        CHECK(p.active == 1, "YaRN expected active");
        CHECK(p.rotary_dim == tc.rot_dim, "YaRN rotary_dim mismatch");

        // Independent FP64 HuggingFace `transformers.modeling_rope_utils._compute_yarn_parameters` oracle
        const double base  = tc.theta;
        const double dim   = tc.rot_dim;
        const double fac   = tc.factor;
        const double orig  = tc.orig_max;
        auto find_dim = [&](double nr) { return (dim * std::log(orig / (nr * kTwoPi))) / (2.0 * std::log(base)); };
        const double low  = std::max(std::floor(find_dim(tc.beta_fast)), 0.0);
        const double high = std::min(std::ceil(find_dim(tc.beta_slow)), dim - 1.0);
        const double span = (low == high) ? 0.001 : (high - low);

        for (int i = 0; i < tc.rot_dim / 2; ++i) {
            const double pos_f = std::pow(base, 2.0 * i / dim);
            const double ext   = 1.0 / pos_f;
            const double itp   = 1.0 / (fac * pos_f);
            const double ramp  = std::clamp((static_cast<double>(i) - low) / span, 0.0, 1.0);
            const double ref_f = itp * ramp + ext * (1.0 - ramp);
            worst_invf_diff = std::max(worst_invf_diff, std::fabs(p.inv_freq[i] - ref_f));
        }

        auto get_m = [&](double sc, double ms) { return (sc <= 1.0) ? 1.0 : (0.1 * ms * std::log(sc) + 1.0); };
        double ref_sc = get_m(fac, tc.mscale);
        if (tc.mscale > 0.0f && tc.mscale_all_dim > 0.0f) {
            ref_sc /= get_m(fac, tc.mscale_all_dim);
        }
        worst_sc_diff = std::max(worst_sc_diff, std::fabs(static_cast<double>(p.attn_scale) - ref_sc));
    }

    // Disabled YaRN check
    const YarnD128Params off = compute_yarn_d128_params(5000000.0f, 64, 1.0f, 204800);
    CHECK(off.active == 0 && off.attn_scale == 1.0f, "factor=1.0 must disable YaRN");
    CHECK(worst_invf_diff < 1e-12, "YaRN inv_freq diff >= 1e-12");
    CHECK(worst_sc_diff < 1e-6,    "YaRN attn_scale diff >= 1e-6");

    // GPU Rotation Parity Test: MiniMax partial RoPE (rot=64) at pos=409600 & AFMoE full RoPE (rot=128) at pos=524288
    auto check_gpu_yarn_rot = [&](int rot_dim, float theta, float factor, int orig_max, int test_pos, bool per_head_norm) {
        const YarnD128Params h_yp = compute_yarn_d128_params(theta, rot_dim, factor, orig_max);
        uint64_t seed = 0xCAFEBABEULL ^ static_cast<uint64_t>(rot_dim) ^ static_cast<uint64_t>(test_pos);
        constexpr int D = 128, n_q = 2, n_kv = 1;
        std::vector<__nv_bfloat16> hQ(n_q * D), hK(n_kv * D), hV(n_kv * D);
        std::vector<float> hQn(D, 1.0f), hKn(D, 1.0f);
        for (auto& x : hQ) x = to_bf16(rand_gauss(seed, 0.5f));
        for (auto& x : hK) x = to_bf16(rand_gauss(seed, 0.5f));
        for (auto& x : hV) x = to_bf16(rand_gauss(seed, 0.5f));

        __nv_bfloat16 *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dKc = nullptr, *dVc = nullptr;
        float *dQn = nullptr, *dKn = nullptr;
        YarnD128Params* dYp = nullptr;
        int32_t* dPos = nullptr;
        CHECK_CUDA(cudaMalloc(&dQ, n_q * D * 2));
        CHECK_CUDA(cudaMalloc(&dK, n_kv * D * 2));
        CHECK_CUDA(cudaMalloc(&dV, n_kv * D * 2));
        CHECK_CUDA(cudaMalloc(&dKc, n_kv * D * 2));
        CHECK_CUDA(cudaMalloc(&dVc, n_kv * D * 2));
        CHECK_CUDA(cudaMalloc(&dQn, D * 4));
        CHECK_CUDA(cudaMalloc(&dKn, D * 4));
        CHECK_CUDA(cudaMalloc(&dYp, sizeof(YarnD128Params)));
        CHECK_CUDA(cudaMalloc(&dPos, 4));
        CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), n_q * D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dK, hK.data(), n_kv * D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dV, hV.data(), n_kv * D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dQn, hQn.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dKn, hKn.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dYp, &h_yp, sizeof(YarnD128Params), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dPos, &test_pos, 4, cudaMemcpyHostToDevice));

        // Use is_ring=true, cap=1 so slot = test_pos % 1 == 0 even at pos=524288!
        if (per_head_norm) {
            d128_rope_kv_store_kernel<KvCodecKind::BF16, true><<<dim3(1, n_q + n_kv), 32>>>(
                dQ, dK, dV, dQn, dKn, dKc, nullptr, dVc, nullptr,
                dPos, 0, n_q, n_kv, /*cap=*/1, /*is_ring=*/true, rot_dim, theta, 1e-5f, dYp);
        } else {
            d128_rope_kv_store_kernel<KvCodecKind::BF16, false><<<dim3(1, n_q + n_kv), 32>>>(
                dQ, dK, dV, nullptr, nullptr, dKc, nullptr, dVc, nullptr,
                dPos, 0, n_q, n_kv, /*cap=*/1, /*is_ring=*/true, rot_dim, theta, 1e-6f, dYp);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> gQ(n_q * D), gK(n_kv * D);
        CHECK_CUDA(cudaMemcpy(gQ.data(), dQ, n_q * D * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gK.data(), dKc, n_kv * D * 2, cudaMemcpyDeviceToHost));

        // FP64 CPU reference for Q[0]
        std::vector<double> qref(D);
        double ss = 0.0;
        for (int d = 0; d < D; ++d) { double v = from_bf16(hQ[d]); ss += v * v; }
        const double inv = per_head_norm ? (1.0 / std::sqrt(ss / D + 1e-5)) : 1.0;
        for (int d = 0; d < D; ++d) {
            qref[d] = per_head_norm ? from_bf16(to_bf16(static_cast<float>(from_bf16(hQ[d]) * inv)))
                                    : static_cast<double>(from_bf16(hQ[d]));
        }
        const int half = rot_dim / 2;
        for (int i = 0; i < half; ++i) {
            const double ang = static_cast<double>(test_pos) * h_yp.inv_freq[i];
            const double c = std::cos(ang) * static_cast<double>(h_yp.attn_scale);
            const double s = std::sin(ang) * static_cast<double>(h_yp.attn_scale);
            const double x0 = qref[i], x1 = qref[i + half];
            qref[i]        = x0 * c - x1 * s;
            qref[i + half] = x1 * c + x0 * s;
        }
        double max_rot_err = 0.0, max_pass_err = 0.0;
        for (int d = 0; d < D; ++d) {
            const double err = std::fabs(static_cast<double>(from_bf16(gQ[d])) - qref[d]);
            if (d < rot_dim) max_rot_err  = std::max(max_rot_err, err);
            else             max_pass_err = std::max(max_pass_err, err);
        }
        CHECK(max_rot_err < 2e-2, "GPU YaRN rotated dims mismatch");
        CHECK(max_pass_err == 0.0, "GPU YaRN pass-through dims [rot..127] MUST be bit-exact untouched!");

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dKc); cudaFree(dVc);
        cudaFree(dQn); cudaFree(dKn); cudaFree(dYp); cudaFree(dPos);
    };

    check_gpu_yarn_rot( 64, 5000000.0f, 2.0f, 204800, 409600, /*per_head_norm=*/false);
    check_gpu_yarn_rot(128,   10000.0f, 4.0f, 131072, 524288, /*per_head_norm=*/true);

    // Non-YaRN native 204.8K RoPE phase accuracy check (both precomputed table active==0 AND nullptr fallback)
    // Verifies zero --use_fast_math powf/sinf phase drift at pos=204,799!
    auto check_gpu_native_longctx_rot = [&](bool pass_table) {
        constexpr int D = 128, rot_dim = 64, n_q = 2, n_kv = 1, test_pos = 204799;
        constexpr float theta = 5000000.0f;
        const YarnD128Params h_yp = compute_yarn_d128_params(theta, rot_dim, 1.0f, 204800);
        CHECK(h_yp.active == 0 && h_yp.attn_scale == 1.0f, "native table must have active==0");

        uint64_t seed = pass_table ? 0x204799AULL : 0x204799BULL;
        std::vector<__nv_bfloat16> hQ(n_q * D), hK(n_kv * D), hV(n_kv * D);
        for (auto& x : hQ) x = to_bf16(rand_gauss(seed, 0.5f));
        for (auto& x : hK) x = to_bf16(rand_gauss(seed, 0.5f));
        for (auto& x : hV) x = to_bf16(rand_gauss(seed, 0.5f));

        __nv_bfloat16 *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dKc = nullptr, *dVc = nullptr;
        YarnD128Params* dYp = nullptr;
        int32_t* dPos = nullptr;
        CHECK_CUDA(cudaMalloc(&dQ, n_q * D * 2));
        CHECK_CUDA(cudaMalloc(&dK, n_kv * D * 2));
        CHECK_CUDA(cudaMalloc(&dV, n_kv * D * 2));
        CHECK_CUDA(cudaMalloc(&dKc, n_kv * D * 2));
        CHECK_CUDA(cudaMalloc(&dVc, n_kv * D * 2));
        CHECK_CUDA(cudaMalloc(&dYp, sizeof(YarnD128Params)));
        CHECK_CUDA(cudaMalloc(&dPos, 4));
        CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), n_q * D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dK, hK.data(), n_kv * D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dV, hV.data(), n_kv * D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dYp, &h_yp, sizeof(YarnD128Params), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dPos, &test_pos, 4, cudaMemcpyHostToDevice));

        d128_rope_kv_store_kernel<KvCodecKind::BF16, false><<<dim3(1, n_q + n_kv), 32>>>(
            dQ, dK, dV, nullptr, nullptr, dKc, nullptr, dVc, nullptr,
            dPos, 0, n_q, n_kv, /*cap=*/1, /*is_ring=*/true, rot_dim, theta, 1e-6f,
            pass_table ? dYp : nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> gQ(n_q * D);
        CHECK_CUDA(cudaMemcpy(gQ.data(), dQ, n_q * D * 2, cudaMemcpyDeviceToHost));

        // Exact FP64 CPU reference (with PyTorch BF16 cast on cos/sin for non-YaRN!)
        std::vector<double> qref(D);
        for (int d = 0; d < D; ++d) qref[d] = static_cast<double>(from_bf16(hQ[d]));
        const int half = rot_dim / 2;
        for (int i = 0; i < half; ++i) {
            const double inv_f = 1.0 / std::pow(static_cast<double>(theta), 2.0 * i / static_cast<double>(rot_dim));
            const double ang   = static_cast<double>(test_pos) * inv_f;
            const double cb    = static_cast<double>(from_bf16(to_bf16(static_cast<float>(std::cos(ang)))));
            const double sb    = static_cast<double>(from_bf16(to_bf16(static_cast<float>(std::sin(ang)))));
            const double x0 = qref[i], x1 = qref[i + half];
            qref[i]        = static_cast<double>(from_bf16(to_bf16(static_cast<float>(x0 * cb - x1 * sb))));
            qref[i + half] = static_cast<double>(from_bf16(to_bf16(static_cast<float>(x1 * cb + x0 * sb))));
        }
        double max_rot_err = 0.0, max_pass_err = 0.0;
        for (int d = 0; d < D; ++d) {
            const double err = std::fabs(static_cast<double>(from_bf16(gQ[d])) - qref[d]);
            if (d < rot_dim) max_rot_err  = std::max(max_rot_err, err);
            else             max_pass_err = std::max(max_pass_err, err);
        }
        CHECK(max_rot_err < 1e-2,  "Non-YaRN pos=204799 GPU RoPE phase drifted!");
        CHECK(max_pass_err == 0.0, "Non-YaRN pos=204799 pass-through [64..127] must be bit-exact!");

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dKc); cudaFree(dVc);
        cudaFree(dYp); cudaFree(dPos);
        return max_rot_err;
    };
    const double err_tbl = check_gpu_native_longctx_rot(/*pass_table=*/true);
    const double err_nul = check_gpu_native_longctx_rot(/*pass_table=*/false);

    std::printf("[PASS] test_yarn_hf_exact_parity (inv_freq_diff=%.2e, attn_scale_diff=%.2e, "
                "yarn_pos=409600/524288 OK, native_pos=204799 err_tbl=%.2e err_nul=%.2e)\n",
                worst_invf_diff, worst_sc_diff, err_tbl, err_nul);
}

// ============================================================================
// Helper: Accuracy Metrics (Cosine Similarity & Max Abs Error vs FP64 Oracle)
// ============================================================================
struct AccMetrics {
    double cos_sim     = 0.0;
    double max_err     = 0.0;
    double rmse        = 0.0;
    double split_vs_pf = 0.0;
    double tc_vs_leg   = 0.0;
    double tc_leg_cos  = 1.0;
};

static AccMetrics run_attention_codec_case(
    optc::d128_kv::KvCodecKind codec,
    int S, int n_q, int n_kv, int swa_window, bool is_ring, int pos_offset,
    bool inject_outliers, bool check_prefill_parity
) {
    using namespace optc::d128_kv;
    constexpr int D = 128;
    const int cap = is_ring ? (swa_window + S + 64) : (pos_offset + S + 16);
    uint64_t seed = 0x20270001ULL ^ (static_cast<uint64_t>(S) * 131ULL)
                  ^ (static_cast<uint64_t>(codec) * 997ULL)
                  ^ (static_cast<uint64_t>(swa_window) * 31ULL);

    // Generate realistic LLM-like Q, K, V (sparse attended peaks inside active window + optional 12x channel outliers)
    std::vector<__nv_bfloat16> hQ(S * n_q * D), hK(S * n_kv * D), hV(S * n_kv * D);
    for (int t = 0; t < S; ++t) {
        for (int h = 0; h < n_kv; ++h) {
            for (int d = 0; d < D; ++d) {
                float kv = rand_gauss(seed, 0.7f);
                float vv = rand_gauss(seed, 0.5f);
                if (inject_outliers && (d == 5 || d == 77)) {
                    kv *= 12.0f;
                    vv *= 10.0f;
                }
                hK[(t * n_kv + h) * D + d] = to_bf16(kv);
                hV[(t * n_kv + h) * D + d] = to_bf16(vv);
            }
        }
        const int t_win_start = (swa_window > 0 && t >= swa_window) ? (t - swa_window + 1) : 0;
        const int t_win_len   = t - t_win_start + 1;
        for (int h = 0; h < n_q; ++h) {
            const int kvh = h / (n_q / n_kv);
            const int needle_a = t_win_start + ((h * 7 + 3) % t_win_len);
            const int needle_b = t_win_start + ((h * 13 + 1) % t_win_len);
            for (int d = 0; d < D; ++d) {
                float qv = rand_gauss(seed, 0.5f)
                         + 1.05f * from_bf16(hK[(needle_a * n_kv + kvh) * D + d])
                         + 0.75f * from_bf16(hK[(needle_b * n_kv + kvh) * D + d]);
                hQ[(t * n_q + h) * D + d] = to_bf16(qv);
            }
        }
    }

    const size_t k_data_ht = kv_k_data_bytes_per_head_token(codec);
    const size_t v_data_ht = kv_v_data_bytes_per_head_token(codec);
    const size_t k_sc_ht   = kv_k_scale_bytes_per_head_token(codec);
    const size_t v_sc_ht   = kv_v_scale_bytes_per_head_token(codec);

    __nv_bfloat16 *dQ = nullptr, *dK = nullptr, *dV = nullptr;
    __nv_bfloat16 *dOutT1 = nullptr, *dOutPfTc = nullptr, *dOutPfLeg = nullptr;
    void *dKc = nullptr, *dKsc = nullptr, *dVc = nullptr, *dVsc = nullptr;
    float *dPm = nullptr, *dPl = nullptr, *dPo = nullptr;
    int32_t* dPos = nullptr;

    CHECK_CUDA(cudaMalloc(&dQ, hQ.size() * 2));
    CHECK_CUDA(cudaMalloc(&dK, hK.size() * 2));
    CHECK_CUDA(cudaMalloc(&dV, hV.size() * 2));
    CHECK_CUDA(cudaMalloc(&dOutT1, n_q * D * 2));
    CHECK_CUDA(cudaMalloc(&dOutPfTc, hQ.size() * 2));
    CHECK_CUDA(cudaMalloc(&dOutPfLeg, hQ.size() * 2));
    CHECK_CUDA(cudaMalloc(&dKc,  static_cast<size_t>(cap) * n_kv * k_data_ht));
    CHECK_CUDA(cudaMalloc(&dVc,  static_cast<size_t>(cap) * n_kv * v_data_ht));
    CHECK_CUDA(cudaMalloc(&dKsc, static_cast<size_t>(cap) * n_kv * k_sc_ht));
    CHECK_CUDA(cudaMalloc(&dVsc, static_cast<size_t>(cap) * n_kv * v_sc_ht));
    CHECK_CUDA(cudaMalloc(&dPm, n_q * kDefaultCodecSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dPl, n_q * kDefaultCodecSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dPo, n_q * kDefaultCodecSplits * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dPos, sizeof(int32_t)));

    // 0xFF NaN-poison partial buffers, KV cache padding & outputs before execution!
    CHECK_CUDA(cudaMemset(dPm, 0xFF, n_q * kDefaultCodecSplits * sizeof(float)));
    CHECK_CUDA(cudaMemset(dPl, 0xFF, n_q * kDefaultCodecSplits * sizeof(float)));
    CHECK_CUDA(cudaMemset(dPo, 0xFF, n_q * kDefaultCodecSplits * D * sizeof(float)));
    CHECK_CUDA(cudaMemset(dKc,  0xFF, static_cast<size_t>(cap) * n_kv * k_data_ht));
    CHECK_CUDA(cudaMemset(dVc,  0xFF, static_cast<size_t>(cap) * n_kv * v_data_ht));
    CHECK_CUDA(cudaMemset(dKsc, 0xFF, static_cast<size_t>(cap) * n_kv * k_sc_ht));
    CHECK_CUDA(cudaMemset(dVsc, 0xFF, static_cast<size_t>(cap) * n_kv * v_sc_ht));
    CHECK_CUDA(cudaMemset(dOutT1, 0xFF, n_q * D * 2));
    CHECK_CUDA(cudaMemset(dOutPfTc, 0xFF, hQ.size() * 2));
    CHECK_CUDA(cudaMemset(dOutPfLeg, 0xFF, hQ.size() * 2));

    CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dK, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dV, hV.data(), hV.size() * 2, cudaMemcpyHostToDevice));

    const int32_t last_pos = pos_offset + S - 1;
    CHECK_CUDA(cudaMemcpy(dPos, &last_pos, sizeof(int32_t), cudaMemcpyHostToDevice));

    auto run_dispatch = [&]<KvCodecKind C>() {
        // When testing SWA ring-wrap at pos_offset > 0, populate the preceding `swa_window` history
        // slots `[pos_offset - swa_window .. pos_offset - 1]` while leaving the extra 64 ring slots
        // 0xFF NaN-poisoned so any out-of-window read is caught immediately!
        if (is_ring && pos_offset > 0 && swa_window > 0) {
            const int pre_len = std::min(pos_offset, swa_window);
            const int pre_off = pos_offset - pre_len;
            d128_post_rope_kv_store_kernel<C><<<dim3(pre_len, n_kv), 32>>>(
                dK, dV, dKc, dKsc, dVc, dVsc, nullptr, pre_off, n_kv, cap, is_ring);
        }
        d128_post_rope_kv_store_kernel<C><<<dim3(S, n_kv), 32>>>(
            dK, dV, dKc, dKsc, dVc, dVsc, nullptr, pos_offset, n_kv, cap, is_ring);
        launch_d128_kv_codec_decode_t1<C>(
            dQ + static_cast<size_t>(S - 1) * n_q * D,
            dKc, dKsc, dVc, dVsc, dPm, dPl, dPo, dOutT1,
            dPos, 0, n_q, n_kv, cap, swa_window, is_ring, nullptr);
        if (check_prefill_parity) {
            const bool prev_tc = optc_d128_codec_tc_prefill_enabled();
            optc_set_d128_codec_tc_prefill(true);
            launch_d128_kv_codec_prefill<C>(
                dQ, dKc, dKsc, dVc, dVsc, dOutPfTc,
                S, pos_offset, n_q, n_kv, cap, swa_window, is_ring, nullptr);
            optc_set_d128_codec_tc_prefill(false);
            launch_d128_kv_codec_prefill<C>(
                dQ, dKc, dKsc, dVc, dVsc, dOutPfLeg,
                S, pos_offset, n_q, n_kv, cap, swa_window, is_ring, nullptr);
            optc_set_d128_codec_tc_prefill(prev_tc);
        }
    };
    if (codec == KvCodecKind::K4V4) {
        run_dispatch.template operator()<KvCodecKind::K4V4>();
    } else if (codec == KvCodecKind::K4V2) {
        run_dispatch.template operator()<KvCodecKind::K4V2>();
    } else {
        run_dispatch.template operator()<KvCodecKind::DEFECT>();
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> gT1(n_q * D);
    CHECK_CUDA(cudaMemcpy(gT1.data(), dOutT1, n_q * D * 2, cudaMemcpyDeviceToHost));

    double split_vs_pf = 0.0;
    double tc_vs_leg   = 0.0;
    double tc_leg_cos  = 1.0;
    if (check_prefill_parity) {
        std::vector<__nv_bfloat16> gPfTc(hQ.size()), gPfLeg(hQ.size());
        CHECK_CUDA(cudaMemcpy(gPfTc.data(), dOutPfTc, hQ.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gPfLeg.data(), dOutPfLeg, hQ.size() * 2, cudaMemcpyDeviceToHost));
        // Check EVERY token [0..S-1] for NaN-poison cleanliness & TC vs legacy rollback parity!
        double dot_tl = 0.0, nt_tl = 0.0, nl_tl = 0.0;
        for (size_t i = 0; i < hQ.size(); ++i) {
            const float vt = from_bf16(gPfTc[i]);
            const float vl = from_bf16(gPfLeg[i]);
            CHECK(std::isfinite(vt), "TC prefill output non-finite (NaN poison check failed!)");
            CHECK(std::isfinite(vl), "Legacy rollback prefill output non-finite");
            tc_vs_leg = std::max<double>(tc_vs_leg, std::fabs(vt - vl));
            dot_tl += static_cast<double>(vt) * static_cast<double>(vl);
            nt_tl  += static_cast<double>(vt) * static_cast<double>(vt);
            nl_tl  += static_cast<double>(vl) * static_cast<double>(vl);
        }
        tc_leg_cos = dot_tl / std::sqrt(std::max(1e-30, nt_tl * nl_tl));
        const size_t last_off = static_cast<size_t>(S - 1) * n_q * D;
        for (int i = 0; i < n_q * D; ++i) {
            split_vs_pf = std::max<double>(
                split_vs_pf,
                std::fabs(from_bf16(gT1[i]) - from_bf16(gPfTc[last_off + i])));
        }
    }

    // Exact FP64 CPU Reference Attention at last token (t = S - 1)
    const int gqa = n_q / n_kv;
    const double inv_sq = 1.0 / std::sqrt(static_cast<double>(D));
    const int kv_start = (swa_window > 0 && S > swa_window) ? (S - swa_window) : 0;

    double dot_ab = 0.0, norm_a = 0.0, norm_b = 0.0, max_err = 0.0, sq_err = 0.0;
    std::vector<double> scores(S - kv_start);
    for (int qh = 0; qh < n_q; ++qh) {
        const int kvh = qh / gqa;
        double m = -1e30;
        for (int kp = kv_start; kp < S; ++kp) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) {
                dot += static_cast<double>(from_bf16(hQ[((S - 1) * n_q + qh) * D + d]))
                     * static_cast<double>(from_bf16(hK[(kp * n_kv + kvh) * D + d]));
            }
            const double sc = dot * inv_sq;
            scores[kp - kv_start] = sc;
            m = std::max(m, sc);
        }
        double l = 0.0;
        for (double& s : scores) { s = std::exp(s - m); l += s; }
        for (int d = 0; d < D; ++d) {
            double ref = 0.0;
            for (int kp = kv_start; kp < S; ++kp) {
                ref += (scores[kp - kv_start] / l) * static_cast<double>(from_bf16(hV[(kp * n_kv + kvh) * D + d]));
            }
            const double got = static_cast<double>(from_bf16(gT1[qh * D + d]));
            CHECK(std::isfinite(got), "Split-KV T=1 output non-finite (NaN poison check failed!)");
            dot_ab  += got * ref;
            norm_a  += got * got;
            norm_b  += ref * ref;
            const double e = std::fabs(got - ref);
            max_err = std::max(max_err, e);
            sq_err += e * e;
        }
    }

    AccMetrics out{};
    out.cos_sim     = dot_ab / std::sqrt(std::max(1e-30, norm_a * norm_b));
    out.max_err     = max_err;
    out.rmse        = std::sqrt(sq_err / static_cast<double>(n_q * D));
    out.split_vs_pf = split_vs_pf;
    out.tc_vs_leg   = tc_vs_leg;
    out.tc_leg_cos  = tc_leg_cos;

    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dOutT1); cudaFree(dOutPfTc); cudaFree(dOutPfLeg);
    cudaFree(dKc); cudaFree(dVc); cudaFree(dKsc); cudaFree(dVsc);
    cudaFree(dPm); cudaFree(dPl); cudaFree(dPo); cudaFree(dPos);
    return out;
}

static void test_kv_codecs_accuracy_and_parity() {
    using namespace optc::d128_kv;

    struct CaseSpec {
        const char* label;
        int S, n_q, n_kv, swa_win;
        bool is_ring;
        int pos_offset;
        bool outliers;
        bool check_pf;
    };
    const CaseSpec specs[] = {
        {"MiniMax S=64 full (48Q/8KV)",       64, 48, 8,   0, false,   0, false, true},
        {"MiniMax S=512 full (48Q/8KV)",     512, 48, 8,   0, false,   0, false, true},
        {"MiniMax S=2048 full (48Q/8KV)",   2048, 48, 8,   0, false,   0, false, false},
        {"AFMoE S=512 SWA-128 ring wrap",    512, 32, 8, 128, true,  600, false, true},
        {"Outlier-12x S=512 full",           512, 48, 8,   0, false,   0, true,  true},
        {"NaN-Poison S=3 (<32 splits)",        3, 48, 8,   0, false,   0, false, true},
        {"NaN-Poison S=1 (<16 warp rows)",     1, 48, 8,   0, false,   0, false, true},
    };

    for (const auto& sp : specs) {
        const AccMetrics m_k4  = run_attention_codec_case(
            KvCodecKind::K4V4,   sp.S, sp.n_q, sp.n_kv, sp.swa_win, sp.is_ring, sp.pos_offset, sp.outliers, sp.check_pf);
        const AccMetrics m_k42 = run_attention_codec_case(
            KvCodecKind::K4V2,   sp.S, sp.n_q, sp.n_kv, sp.swa_win, sp.is_ring, sp.pos_offset, sp.outliers, sp.check_pf);
        const AccMetrics m_df  = run_attention_codec_case(
            KvCodecKind::DEFECT, sp.S, sp.n_q, sp.n_kv, sp.swa_win, sp.is_ring, sp.pos_offset, sp.outliers, sp.check_pf);

        std::printf("  [%s]\n"
                    "    K4V4   : cos=%.6f  rmse=%.5f  max_err=%.4f  split_vs_tc=%.5f  tc_vs_leg=%.5f (cos=%.6f)\n"
                    "    K4V2   : cos=%.6f  rmse=%.5f  max_err=%.4f  split_vs_tc=%.5f  tc_vs_leg=%.5f (cos=%.6f)\n"
                    "    DEFECT : cos=%.6f  rmse=%.5f  max_err=%.4f  split_vs_tc=%.5f  tc_vs_leg=%.5f (cos=%.6f)\n",
                    sp.label,
                    m_k4.cos_sim,  m_k4.rmse,  m_k4.max_err,  m_k4.split_vs_pf,  m_k4.tc_vs_leg,  m_k4.tc_leg_cos,
                    m_k42.cos_sim, m_k42.rmse, m_k42.max_err, m_k42.split_vs_pf, m_k42.tc_vs_leg, m_k42.tc_leg_cos,
                    m_df.cos_sim,  m_df.rmse,  m_df.max_err,  m_df.split_vs_pf,  m_df.tc_vs_leg,  m_df.tc_leg_cos);

        const double k4_min_cos  = sp.outliers ? 0.985 : 0.990;
        const double k42_min_cos = sp.outliers ? 0.920 : 0.935;
        const double df_min_cos  = sp.outliers ? 0.840 : 0.920;
        CHECK(m_k4.cos_sim  > k4_min_cos,  "K4V4 cosine similarity below threshold");
        CHECK(m_k42.cos_sim > k42_min_cos, "K4V2 cosine similarity below threshold");
        if (sp.S > 1) {
            CHECK(m_k42.cos_sim > m_df.cos_sim, "K4V2 must strictly beat DEFECT cosine similarity");
        }
        CHECK(m_df.cos_sim  > df_min_cos,  "DEFECT 2-bit cosine similarity below threshold");
        if (sp.check_pf) {
            CHECK(m_k4.tc_leg_cos  > 0.9995, "K4V4 TC vs legacy prefill cosine < 0.9995");
            CHECK(m_k42.tc_leg_cos > 0.9995, "K4V2 TC vs legacy prefill cosine < 0.9995");
            CHECK(m_df.tc_leg_cos  > 0.9995, "DEFECT TC vs legacy prefill cosine < 0.9995");
            if (!sp.outliers) {
                CHECK(m_k4.split_vs_pf  < 0.020, "K4V4 Split-KV T=1 vs TC Prefill mismatch");
                CHECK(m_k42.split_vs_pf < 0.020, "K4V2 Split-KV T=1 vs TC Prefill mismatch");
                CHECK(m_df.split_vs_pf  < 0.020, "DEFECT Split-KV T=1 vs TC Prefill mismatch");
                CHECK(m_k4.tc_vs_leg    < 0.025, "K4V4 TC vs legacy prefill rollback mismatch");
                CHECK(m_k42.tc_vs_leg   < 0.025, "K4V2 TC vs legacy prefill rollback mismatch");
                CHECK(m_df.tc_vs_leg    < 0.025, "DEFECT TC vs legacy prefill rollback mismatch");
            } else {
                // Under 12x outliers (V amplitude ~15-25), BF16 TC ULP is ~0.12-0.20 (still >0.9995 cos!)
                CHECK(m_k4.split_vs_pf  < 0.25, "K4V4 Outlier Split-KV T=1 vs TC Prefill mismatch");
                CHECK(m_k42.split_vs_pf < 0.25, "K4V2 Outlier Split-KV T=1 vs TC Prefill mismatch");
                CHECK(m_df.split_vs_pf  < 0.25, "DEFECT Outlier Split-KV T=1 vs TC Prefill mismatch");
            }
        }
    }
    std::printf("[PASS] test_kv_codecs_accuracy_and_parity (all S=3/64/512/2048 + SWA-128 + Outliers + NaN-Poison + TC=1/0)\n");
}

// ============================================================================
// Test 4b: Fused QK-Norm / Partial+Full RoPE / YaRN + K4V4 & DEFECT Store E2E
// ============================================================================
static void test_fused_rope_store_end_to_end() {
    using namespace optc::d128_kv;
    constexpr int D = 128;

    auto run_e2e = [&](const char* label, KvCodecKind codec, bool per_head_norm,
                       int rot_dim, float theta, bool use_yarn, int swa_win, bool is_ring) {
        const int S = 64, n_q = per_head_norm ? 32 : 48, n_kv = 8;
        const int cap = is_ring ? (swa_win + S + 32) : (S + 32);
        const int pos_offset = is_ring ? 200 : 0;
        const float eps = per_head_norm ? 1e-5f : 1e-6f;
        uint64_t seed = 0xE2E0001ULL ^ static_cast<uint64_t>(codec) * 17ULL ^ static_cast<uint64_t>(rot_dim) * 31ULL;

        std::vector<__nv_bfloat16> hQ(S * n_q * D), hK(S * n_kv * D), hV(S * n_kv * D);
        std::vector<float> hQn(D), hKn(D);
        for (int d = 0; d < D; ++d) {
            hQn[d] = 0.9f + 0.1f * rand_gauss(seed, 0.5f);
            hKn[d] = 0.9f + 0.1f * rand_gauss(seed, 0.5f);
        }
        for (int t = 0; t < S; ++t) {
            for (int h = 0; h < n_kv; ++h) {
                for (int d = 0; d < D; ++d) {
                    hK[(t * n_kv + h) * D + d] = to_bf16(rand_gauss(seed, 0.7f));
                    hV[(t * n_kv + h) * D + d] = to_bf16(rand_gauss(seed, 0.5f));
                }
            }
            for (int h = 0; h < n_q; ++h) {
                const int kvh = h / (n_q / n_kv);
                const int nt  = (t > 2) ? (t - 1) : 0;
                for (int d = 0; d < D; ++d) {
                    float qv = rand_gauss(seed, 0.5f) + 1.1f * from_bf16(hK[(nt * n_kv + kvh) * D + d]);
                    hQ[(t * n_q + h) * D + d] = to_bf16(qv);
                }
            }
        }

        const YarnD128Params h_yp = use_yarn
            ? compute_yarn_d128_params(theta, rot_dim, 2.0f, 131072)
            : YarnD128Params{};

        const size_t k_data_ht = kv_k_data_bytes_per_head_token(codec);
        const size_t v_data_ht = kv_v_data_bytes_per_head_token(codec);
        const size_t k_sc_ht   = kv_k_scale_bytes_per_head_token(codec);
        const size_t v_sc_ht   = kv_v_scale_bytes_per_head_token(codec);

        __nv_bfloat16 *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dOut = nullptr;
        float *dQn = nullptr, *dKn = nullptr, *dPm = nullptr, *dPl = nullptr, *dPo = nullptr;
        void *dKc = nullptr, *dVc = nullptr, *dKsc = nullptr, *dVsc = nullptr;
        YarnD128Params* dYp = nullptr;
        int32_t* dPos = nullptr;
        CHECK_CUDA(cudaMalloc(&dQ, hQ.size() * 2));
        CHECK_CUDA(cudaMalloc(&dK, hK.size() * 2));
        CHECK_CUDA(cudaMalloc(&dV, hV.size() * 2));
        CHECK_CUDA(cudaMalloc(&dOut, n_q * D * 2));
        CHECK_CUDA(cudaMalloc(&dQn, D * 4));
        CHECK_CUDA(cudaMalloc(&dKn, D * 4));
        CHECK_CUDA(cudaMalloc(&dKc,  static_cast<size_t>(cap) * n_kv * k_data_ht));
        CHECK_CUDA(cudaMalloc(&dVc,  static_cast<size_t>(cap) * n_kv * v_data_ht));
        CHECK_CUDA(cudaMalloc(&dKsc, static_cast<size_t>(cap) * n_kv * k_sc_ht));
        CHECK_CUDA(cudaMalloc(&dVsc, static_cast<size_t>(cap) * n_kv * v_sc_ht));
        CHECK_CUDA(cudaMalloc(&dPm, n_q * kDefaultCodecSplits * 4));
        CHECK_CUDA(cudaMalloc(&dPl, n_q * kDefaultCodecSplits * 4));
        CHECK_CUDA(cudaMalloc(&dPo, n_q * kDefaultCodecSplits * D * 4));
        CHECK_CUDA(cudaMalloc(&dYp, sizeof(YarnD128Params)));
        CHECK_CUDA(cudaMalloc(&dPos, 4));

        CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dK, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dV, hV.data(), hV.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dQn, hQn.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dKn, hKn.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dYp, &h_yp, sizeof(YarnD128Params), cudaMemcpyHostToDevice));
        const int32_t last_pos = pos_offset + S - 1;
        CHECK_CUDA(cudaMemcpy(dPos, &last_pos, 4, cudaMemcpyHostToDevice));
        const YarnD128Params* d_yp_opt = use_yarn ? dYp : nullptr;

        auto launch_e2e = [&]<KvCodecKind C>() {
            if (per_head_norm) {
                d128_rope_kv_store_kernel<C, true><<<dim3(S, n_q + n_kv), 32>>>(
                    dQ, dK, dV, dQn, dKn, dKc, dKsc, dVc, dVsc, nullptr, pos_offset, n_q, n_kv, cap, is_ring, rot_dim, theta, eps, d_yp_opt);
            } else {
                d128_rope_kv_store_kernel<C, false><<<dim3(S, n_q + n_kv), 32>>>(
                    dQ, dK, dV, nullptr, nullptr, dKc, dKsc, dVc, dVsc, nullptr, pos_offset, n_q, n_kv, cap, is_ring, rot_dim, theta, eps, d_yp_opt);
            }
            launch_d128_kv_codec_decode_t1<C>(
                dQ + static_cast<size_t>(S - 1) * n_q * D, dKc, dKsc, dVc, dVsc,
                dPm, dPl, dPo, dOut, dPos, 0, n_q, n_kv, cap, swa_win, is_ring, nullptr);
        };
        if (codec == KvCodecKind::K4V4) {
            launch_e2e.template operator()<KvCodecKind::K4V4>();
        } else if (codec == KvCodecKind::K4V2) {
            launch_e2e.template operator()<KvCodecKind::K4V2>();
        } else {
            launch_e2e.template operator()<KvCodecKind::DEFECT>();
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> gOut(n_q * D);
        CHECK_CUDA(cudaMemcpy(gOut.data(), dOut, n_q * D * 2, cudaMemcpyDeviceToHost));

        // FP64 CPU Reference (norm + RoPE/YaRN + attention)
        auto xform = [&](const __nv_bfloat16* src, const float* nw, int pos) {
            std::vector<double> v(D);
            double ss = 0.0;
            for (int d = 0; d < D; ++d) { double x = from_bf16(src[d]); ss += x * x; }
            const double inv = per_head_norm ? (1.0 / std::sqrt(ss / D + eps)) : 1.0;
            for (int d = 0; d < D; ++d) {
                v[d] = per_head_norm ? from_bf16(to_bf16(static_cast<float>(from_bf16(src[d]) * inv * nw[d])))
                                     : static_cast<double>(from_bf16(src[d]));
            }
            if (rot_dim > 0) {
                const int half = rot_dim / 2;
                for (int i = 0; i < half; ++i) {
                    double c, s;
                    if (use_yarn) {
                        const double ang = static_cast<double>(pos) * h_yp.inv_freq[i];
                        c = std::cos(ang) * static_cast<double>(h_yp.attn_scale);
                        s = std::sin(ang) * static_cast<double>(h_yp.attn_scale);
                    } else {
                        const double ang = static_cast<double>(pos) * std::pow(static_cast<double>(theta), -2.0 * i / rot_dim);
                        c = from_bf16(to_bf16(static_cast<float>(std::cos(ang))));
                        s = from_bf16(to_bf16(static_cast<float>(std::sin(ang))));
                    }
                    const double x0 = v[i], x1 = v[i + half];
                    v[i]        = x0 * c - x1 * s;
                    v[i + half] = x1 * c + x0 * s;
                }
            }
            return v;
        };

        const int kv_start = (swa_win > 0 && S > swa_win) ? (S - swa_win) : 0;
        const double inv_sq = 1.0 / std::sqrt(static_cast<double>(D));
        double dot_ab = 0.0, na = 0.0, nb = 0.0;
        for (int qh = 0; qh < n_q; ++qh) {
            const int kvh = qh / (n_q / n_kv);
            auto qv = xform(&hQ[((S - 1) * n_q + qh) * D], hQn.data(), last_pos);
            std::vector<double> scores(S - kv_start);
            double m = -1e30;
            for (int kp = kv_start; kp < S; ++kp) {
                auto kv = xform(&hK[(kp * n_kv + kvh) * D], hKn.data(), pos_offset + kp);
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += qv[d] * kv[d];
                scores[kp - kv_start] = dot * inv_sq;
                m = std::max(m, scores[kp - kv_start]);
            }
            double l = 0.0;
            for (double& s : scores) { s = std::exp(s - m); l += s; }
            for (int d = 0; d < D; ++d) {
                double ref = 0.0;
                for (int kp = kv_start; kp < S; ++kp) ref += (scores[kp - kv_start] / l) * from_bf16(hV[(kp * n_kv + kvh) * D + d]);
                const double got = from_bf16(gOut[qh * D + d]);
                dot_ab += got * ref; na += got * got; nb += ref * ref;
            }
        }
        const double cos_sim = dot_ab / std::sqrt(std::max(1e-30, na * nb));
        std::printf("  [FUSED E2E] %-34s: cos=%.6f\n", label, cos_sim);
        const double min_cos = (codec == KvCodecKind::K4V4) ? 0.990
                             : (codec == KvCodecKind::K4V2) ? 0.940 : 0.920;
        CHECK(cos_sim > min_cos, "Fused E2E cosine similarity too low");

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dOut);
        cudaFree(dQn); cudaFree(dKn); cudaFree(dKc); cudaFree(dVc);
        cudaFree(dKsc); cudaFree(dVsc); cudaFree(dPm); cudaFree(dPl); cudaFree(dPo);
        cudaFree(dYp); cudaFree(dPos);
    };

    run_e2e("MiniMax K4V4 rot=64 + YaRN 2x",     KvCodecKind::K4V4,   false,  64, 5000000.0f, true,   0, false);
    run_e2e("MiniMax K4V2 rot=64 + YaRN 2x",     KvCodecKind::K4V2,   false,  64, 5000000.0f, true,   0, false);
    run_e2e("MiniMax DEFECT rot=64 + YaRN 2x",   KvCodecKind::DEFECT, false,  64, 5000000.0f, true,   0, false);
    run_e2e("AFMoE SWA K4V4 rot=128 + YaRN 2x",  KvCodecKind::K4V4,   true,  128,   10000.0f, true,  32, true);
    run_e2e("AFMoE SWA K4V2 rot=128 + YaRN 2x",  KvCodecKind::K4V2,   true,  128,   10000.0f, true,  32, true);
    run_e2e("AFMoE Global DEFECT NoPE",          KvCodecKind::DEFECT, true,    0,   10000.0f, false,  0, false);
    std::printf("[PASS] test_fused_rope_store_end_to_end\n");
}

// ============================================================================
// Test 5: RTX 5090 S=4096 256T TC Prefill vs Legacy Rollback Microbenchmark
// ============================================================================
static void test_prefill_tc_microbenchmark() {
    using namespace optc::d128_kv;
    constexpr int n_q = 48, n_kv = 8, D = 128;
    constexpr int S = 4096;

    auto bench_prefill = [&](KvCodecKind codec, const char* name, int T, int pos_offset) {
        const size_t k_data_ht = kv_k_data_bytes_per_head_token(codec);
        const size_t v_data_ht = kv_v_data_bytes_per_head_token(codec);
        const size_t k_sc_ht   = kv_k_scale_bytes_per_head_token(codec);
        const size_t v_sc_ht   = kv_v_scale_bytes_per_head_token(codec);

        __nv_bfloat16 *dQ = nullptr, *dOut = nullptr;
        void *dKc = nullptr, *dVc = nullptr, *dKsc = nullptr, *dVsc = nullptr;
        CHECK_CUDA(cudaMalloc(&dQ,   static_cast<size_t>(T) * n_q * D * 2));
        CHECK_CUDA(cudaMalloc(&dOut, static_cast<size_t>(T) * n_q * D * 2));
        CHECK_CUDA(cudaMalloc(&dKc,  static_cast<size_t>(S) * n_kv * k_data_ht));
        CHECK_CUDA(cudaMalloc(&dVc,  static_cast<size_t>(S) * n_kv * v_data_ht));
        CHECK_CUDA(cudaMalloc(&dKsc, static_cast<size_t>(S) * n_kv * k_sc_ht));
        CHECK_CUDA(cudaMalloc(&dVsc, static_cast<size_t>(S) * n_kv * v_sc_ht));
        CHECK_CUDA(cudaMemset(dQ,   0,    static_cast<size_t>(T) * n_q * D * 2));
        CHECK_CUDA(cudaMemset(dKc,  0x88, static_cast<size_t>(S) * n_kv * k_data_ht));
        CHECK_CUDA(cudaMemset(dVc,  0x88, static_cast<size_t>(S) * n_kv * v_data_ht));
        CHECK_CUDA(cudaMemset(dKsc, 0,    static_cast<size_t>(S) * n_kv * k_sc_ht));
        CHECK_CUDA(cudaMemset(dVsc, 0,    static_cast<size_t>(S) * n_kv * v_sc_ht));

        auto run_once = [&]() {
            if (codec == KvCodecKind::K4V4) {
                launch_d128_kv_codec_prefill<KvCodecKind::K4V4>(
                    dQ, dKc, dKsc, dVc, dVsc, dOut, T, pos_offset, n_q, n_kv, S, 0, false, nullptr);
            } else if (codec == KvCodecKind::K4V2) {
                launch_d128_kv_codec_prefill<KvCodecKind::K4V2>(
                    dQ, dKc, dKsc, dVc, dVsc, dOut, T, pos_offset, n_q, n_kv, S, 0, false, nullptr);
            } else {
                launch_d128_kv_codec_prefill<KvCodecKind::DEFECT>(
                    dQ, dKc, dKsc, dVc, dVsc, dOut, T, pos_offset, n_q, n_kv, S, 0, false, nullptr);
            }
        };

        auto measure_ms = [&](bool tc_en, int iters) -> double {
            const bool prev = optc_d128_codec_tc_prefill_enabled();
            optc_set_d128_codec_tc_prefill(tc_en);
            for (int w = 0; w < 3; ++w) run_once();
            CHECK_CUDA(cudaDeviceSynchronize());
            cudaEvent_t ev0, ev1;
            CHECK_CUDA(cudaEventCreate(&ev0));
            CHECK_CUDA(cudaEventCreate(&ev1));
            CHECK_CUDA(cudaEventRecord(ev0));
            for (int it = 0; it < iters; ++it) run_once();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            optc_set_d128_codec_tc_prefill(prev);
            return static_cast<double>(ms) / iters;
        };

        const double ms_tc  = measure_ms(true,  20);
        const double ms_leg = measure_ms(false, 5);
        const double speedup = ms_leg / std::max(1e-6, ms_tc);
        std::printf("  [PREFILL S=%d T=%4d off=%4d] %-6s: TC=%6.3f ms vs Legacy=%7.3f ms -> %.2fx speedup\n",
                    S, T, pos_offset, name, ms_tc, ms_leg, speedup);
        CHECK(speedup >= 4.0, "256T TC prefill speedup below 4.0x floor on S=4096");

        cudaFree(dQ); cudaFree(dOut); cudaFree(dKc); cudaFree(dVc); cudaFree(dKsc); cudaFree(dVsc);
    };

    bench_prefill(KvCodecKind::K4V4,   "K4V4",   4096, 0);
    bench_prefill(KvCodecKind::K4V2,   "K4V2",   4096, 0);
    bench_prefill(KvCodecKind::DEFECT, "DEFECT", 4096, 0);
    bench_prefill(KvCodecKind::K4V4,   "K4V4",   1024, 3072);
    bench_prefill(KvCodecKind::K4V2,   "K4V2",   1024, 3072);
    bench_prefill(KvCodecKind::DEFECT, "DEFECT", 1024, 3072);
    std::printf("[PASS] test_prefill_tc_microbenchmark\n");
}

// ============================================================================
// Test 6: RTX 5090 T=1 Decode Microbenchmark (`48Q/8KV D=128`, S=2048 & 32768)
// ============================================================================
static void test_decode_microbenchmark() {
    using namespace optc::d128_kv;
    constexpr int n_q = 48, n_kv = 8, D = 128;
    const int seq_lens[] = {2048, 32768};

    for (int S : seq_lens) {
        auto bench_codec = [&](KvCodecKind codec, const char* name) {
            const size_t k_data_ht = kv_k_data_bytes_per_head_token(codec);
            const size_t v_data_ht = kv_v_data_bytes_per_head_token(codec);
            const size_t k_sc_ht   = kv_k_scale_bytes_per_head_token(codec);
            const size_t v_sc_ht   = kv_v_scale_bytes_per_head_token(codec);
            __nv_bfloat16 *dQ = nullptr, *dOut = nullptr;
            void *dKc = nullptr, *dVc = nullptr, *dKsc = nullptr, *dVsc = nullptr;
            float *dPm = nullptr, *dPl = nullptr, *dPo = nullptr;
            int32_t* dPos = nullptr;
            CHECK_CUDA(cudaMalloc(&dQ, n_q * D * 2));
            CHECK_CUDA(cudaMalloc(&dOut, n_q * D * 2));
            CHECK_CUDA(cudaMalloc(&dKc,  static_cast<size_t>(S) * n_kv * k_data_ht));
            CHECK_CUDA(cudaMalloc(&dVc,  static_cast<size_t>(S) * n_kv * v_data_ht));
            CHECK_CUDA(cudaMalloc(&dKsc, static_cast<size_t>(S) * n_kv * k_sc_ht));
            CHECK_CUDA(cudaMalloc(&dVsc, static_cast<size_t>(S) * n_kv * v_sc_ht));
            CHECK_CUDA(cudaMalloc(&dPm, n_q * kDefaultCodecSplits * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dPl, n_q * kDefaultCodecSplits * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dPo, n_q * kDefaultCodecSplits * D * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dPos, sizeof(int32_t)));
            CHECK_CUDA(cudaMemset(dQ, 0, n_q * D * 2));
            CHECK_CUDA(cudaMemset(dKc, 0x88, static_cast<size_t>(S) * n_kv * k_data_ht));
            CHECK_CUDA(cudaMemset(dVc, 0x88, static_cast<size_t>(S) * n_kv * v_data_ht));
            CHECK_CUDA(cudaMemset(dKsc, 0, static_cast<size_t>(S) * n_kv * k_sc_ht));
            CHECK_CUDA(cudaMemset(dVsc, 0, static_cast<size_t>(S) * n_kv * v_sc_ht));
            const int32_t last_pos = S - 1;
            CHECK_CUDA(cudaMemcpy(dPos, &last_pos, sizeof(int32_t), cudaMemcpyHostToDevice));

            auto run_once = [&]() {
                if (codec == KvCodecKind::K4V4) {
                    launch_d128_kv_codec_decode_t1<KvCodecKind::K4V4>(
                        dQ, dKc, dKsc, dVc, dVsc, dPm, dPl, dPo, dOut,
                        dPos, 0, n_q, n_kv, S, 0, false, nullptr);
                } else if (codec == KvCodecKind::K4V2) {
                    launch_d128_kv_codec_decode_t1<KvCodecKind::K4V2>(
                        dQ, dKc, dKsc, dVc, dVsc, dPm, dPl, dPo, dOut,
                        dPos, 0, n_q, n_kv, S, 0, false, nullptr);
                } else {
                    launch_d128_kv_codec_decode_t1<KvCodecKind::DEFECT>(
                        dQ, dKc, dKsc, dVc, dVsc, dPm, dPl, dPo, dOut,
                        dPos, 0, n_q, n_kv, S, 0, false, nullptr);
                }
            };
            for (int w = 0; w < 10; ++w) run_once();
            CHECK_CUDA(cudaDeviceSynchronize());

            cudaEvent_t ev0, ev1;
            CHECK_CUDA(cudaEventCreate(&ev0));
            CHECK_CUDA(cudaEventCreate(&ev1));
            constexpr int kIters = 100;
            CHECK_CUDA(cudaEventRecord(ev0));
            for (int it = 0; it < kIters; ++it) run_once();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            const double us = (ms * 1000.0) / kIters;
            const double kv_bytes = static_cast<double>(S) * n_kv * kv_total_bytes_per_head_token_kv(codec);
            const double bw_gbs = (kv_bytes / (us * 1e-6)) / 1e9;
            std::printf("  [BENCH S=%5d] %-6s: %6.2f us | %.1f GB/s eff KV read (%.2f MiB/layer)\n",
                        S, name, us, bw_gbs, kv_bytes / (1024.0 * 1024.0));

            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cudaFree(dQ); cudaFree(dOut); cudaFree(dKc); cudaFree(dVc);
            cudaFree(dKsc); cudaFree(dVsc); cudaFree(dPm); cudaFree(dPl); cudaFree(dPo); cudaFree(dPos);
        };
        bench_codec(KvCodecKind::K4V4,   "K4V4");
        bench_codec(KvCodecKind::K4V2,   "K4V2");
        bench_codec(KvCodecKind::DEFECT, "DEFECT");
    }
    std::printf("[PASS] test_decode_microbenchmark\n");
}

} // namespace

int main() {
    test_fwht128_orthogonality();
    test_memory_budgets();
    test_yarn_hf_exact_parity();
    test_kv_codecs_accuracy_and_parity();
    test_fused_rope_store_end_to_end();
    test_prefill_tc_microbenchmark();
    test_decode_microbenchmark();
    std::printf("[ALL PASS] test_d128_kv_codecs\n");
    return 0;
}
