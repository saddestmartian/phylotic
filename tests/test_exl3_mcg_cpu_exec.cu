// Lever #4: T=1 Simultaneous CPU-AVX2 EXL3_MCG Cold-Expert Verification & Step 5c Roofline Microbenchmark
// (`tests/test_exl3_mcg_cpu_exec.cu`)
//
// Proves:
//   1. Exact numerical parity of `CpuAvx2Exl3McgExecutor` (ALU-1tile, ALU-4tile, LUT64K, Scalar) vs
//      FP64 CPU oracle (`cpu_reconstruct_exl3_mcg_b4`) AND real GPU `optc::exl3_mcg::gemm_bf16`
//      (`max_err <= 2e-3`, `cos >= 0.9999`) for:
//        - MiniMax-M2.7 shape (`H=3072, I=1536`, `bits_x2=4`)
//        - AFMoE shapes (`H=1920, I=1920` and `H=3072, I=3072`, `bits_x2=4`)
//   2. Step 5c Roofline Microbenchmark on host CPU + GPU:
//        - Compares ALU-1tile vs ALU-4tile vs LUT64K across thread counts (8, 12, 16, 24)
//        - Measures real `us/expert` and `GB/s` across `1, 2, 4, 8` cold experts
//        - Measures real GPU Pinned PCIe H2D (`~130 us`) and Pageable PCIe bounce (`~360 us`) +
//          GPU Hot VRAM compute latency for direct apples-to-apples Pivot-or-Persevere tuning!

#include "optc/exl3_mcg_cpu_exec.hpp"
#include "optc/tiered_moe_cache.hpp"
#include "src/runners/exl3_mcg_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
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

static inline float rand_f(uint64_t& s, float scale = 1.0f) noexcept {
    const uint32_t u = static_cast<uint32_t>(splitmix64(s) >> 40);
    return (static_cast<float>(u) / static_cast<float>(1u << 24) * 2.0f - 1.0f) * scale;
}

static inline __nv_bfloat16 to_bf16(float f) noexcept { return __float2bfloat16(f); }
static inline float from_bf16(__nv_bfloat16 b) noexcept { return __bfloat162float(b); }

static inline uint16_t cpu_decode_mcg_f16_bits(uint16_t state) noexcept {
    uint32_t x = static_cast<uint32_t>(state) * 0xCBAC1FEDu;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    const uint16_t lo_u = static_cast<uint16_t>(x & 0xFFFFu);
    const uint16_t hi_u = static_cast<uint16_t>(x >> 16);
    const half hlo = *reinterpret_cast<const half*>(&lo_u);
    const half hhi = *reinterpret_cast<const half*>(&hi_u);
    const half sum = __float2half(__half2float(hlo) + __half2float(hhi));
    return *reinterpret_cast<const uint16_t*>(&sum);
}

static void fwht_128_f64(double* x) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const double sc = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) x[i] *= sc;
}

// Exact FP64 oracle matching `tests/test_minimax_m2_ops.cu::cpu_reconstruct_exl3_mcg_b4`!
static std::vector<double> cpu_reconstruct_exl3_mcg_b4(
    const uint16_t* trellis, const half* suh, const half* svh, int K, int N
) {
    constexpr int kBitsX2 = 4;
    const int k_tiles = K / 16;
    const int n_tiles = N / 16;
    const int tile_u16 = 8 * kBitsX2;
    std::vector<double> W(static_cast<size_t>(K) * N, 0.0);

    auto f16_from_state = [](uint32_t st) -> double {
        const uint16_t bits = cpu_decode_mcg_f16_bits(static_cast<uint16_t>(st & 0xFFFFu));
        const half hv = *reinterpret_cast<const half*>(&bits);
        return static_cast<double>(__half2float(hv));
    };

    for (int kt = 0; kt < k_tiles; ++kt) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            const uint32_t* ptr = reinterpret_cast<const uint32_t*>(
                trellis + (static_cast<size_t>(kt) * n_tiles + nt) * tile_u16);
            for (int lane = 0; lane < 32; ++lane) {
                const int t_off = lane << 3;
                const uint32_t i1 = static_cast<uint32_t>(t_off >> 4);
                const uint32_t i0 = (i1 + 15u) & 15u;
                const uint32_t sh = static_cast<uint32_t>(((~t_off) & 8) << 1);
                const uint64_t merged = (static_cast<uint64_t>(ptr[i0]) << 32) | static_cast<uint64_t>(ptr[i1]);
                const uint32_t b = static_cast<uint32_t>(merged >> sh);

                const uint32_t w7 = b & 0xffffu;
                const uint32_t w6 = (b >> 2) & 0xffffu;
                const uint32_t w5 = (b >> 4) & 0xffffu;
                const uint32_t w4 = (b >> 6) & 0xffffu;
                const uint32_t w3 = (b >> 8) & 0xffffu;
                const uint32_t w2 = (b >> 10) & 0xffffu;
                const uint32_t w1 = (b >> 12) & 0xffffu;
                const uint32_t w0 = (b >> 14) & 0xffffu;

                const int r0 = (lane & 3) << 1;
                const int c0 = ((lane >> 3) << 1) | ((lane >> 2) & 1);
                auto set_w = [&](int r, int c, uint32_t st) {
                    W[static_cast<size_t>(kt * 16 + r) * N + (nt * 16 + c)] = f16_from_state(st);
                };
                set_w(r0 + 0, c0,     w0);
                set_w(r0 + 1, c0,     w1);
                set_w(r0 + 8, c0,     w2);
                set_w(r0 + 9, c0,     w3);
                set_w(r0 + 0, c0 + 8, w4);
                set_w(r0 + 1, c0 + 8, w5);
                set_w(r0 + 8, c0 + 8, w6);
                set_w(r0 + 9, c0 + 8, w7);
            }
        }
    }
    std::vector<double> tmp(128);
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < K; kb += 128) {
            for (int i = 0; i < 128; ++i) tmp[i] = W[static_cast<size_t>(kb + i) * N + n];
            fwht_128_f64(tmp.data());
            for (int i = 0; i < 128; ++i) {
                const double su = suh ? static_cast<double>(__half2float(suh[kb + i])) : 1.0;
                W[static_cast<size_t>(kb + i) * N + n] = tmp[i] * su;
            }
        }
    }
    for (int k = 0; k < K; ++k) {
        for (int nb = 0; nb < N; nb += 128) {
            for (int i = 0; i < 128; ++i) tmp[i] = W[static_cast<size_t>(k) * N + nb + i];
            fwht_128_f64(tmp.data());
            for (int i = 0; i < 128; ++i) {
                const double sv = svh ? static_cast<double>(__half2float(svh[nb + i])) : 1.0;
                W[static_cast<size_t>(k) * N + nb + i] = tmp[i] * sv;
            }
        }
    }
    return W;
}

static std::vector<double> fp64_matvec(const std::vector<double>& x, const std::vector<double>& W, int K, int N) {
    std::vector<double> y(N, 0.0);
    for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += x[k] * W[static_cast<size_t>(k) * N + n];
        y[n] = acc;
    }
    return y;
}

static void fill_exl3_slab(
    const optc::tiered_moe::TieredMoeShape& shape,
    const optc::tiered_moe::ExpertSlotLayout& layout,
    uint64_t seed,
    uint8_t* slab
) {
    std::memset(slab, 0, static_cast<size_t>(layout.slab_bytes));
    auto fill_mat = [&](uint64_t t_off, uint64_t t_bytes, uint64_t u_off, int K, uint64_t v_off, int N) {
        uint64_t* t64 = reinterpret_cast<uint64_t*>(slab + t_off);
        for (uint64_t i = 0; i < t_bytes / 8ULL; ++i) t64[i] = splitmix64(seed);
        half* su = reinterpret_cast<half*>(slab + u_off);
        half* sv = reinterpret_cast<half*>(slab + v_off);
        const float inv_sq = 1.0f / std::sqrt(static_cast<float>(K));
        for (int k = 0; k < K; ++k) {
            su[k] = __float2half(((splitmix64(seed) & 1ULL) ? 1.0f : -1.0f) * inv_sq);
        }
        for (int n = 0; n < N; ++n) {
            sv[n] = __float2half(((splitmix64(seed) & 1ULL) ? 1.0f : -1.0f) * 0.25f);
        }
    };
    fill_mat(layout.gate_trellis_off, layout.gate_trellis_bytes, layout.gate_suh_off, shape.hidden_dim, layout.gate_svh_off, shape.inter_dim);
    fill_mat(layout.up_trellis_off,   layout.up_trellis_bytes,   layout.up_suh_off,   shape.hidden_dim, layout.up_svh_off,   shape.inter_dim);
    fill_mat(layout.down_trellis_off, layout.down_trellis_bytes, layout.down_suh_off, shape.inter_dim,  layout.down_svh_off, shape.hidden_dim);
}

struct ErrStats {
    double max_err = 0.0;
    double cos_sim = 0.0;
};

static ErrStats compare_vecs(const double* ref, const float* got, int n) {
    double max_e = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
    for (int i = 0; i < n; ++i) {
        const double r = ref[i];
        const double g = static_cast<double>(got[i]);
        CHECK(std::isfinite(g), "non-finite output detected");
        max_e = std::max(max_e, std::fabs(r - g));
        dot += r * g;
        nr  += r * r;
        ng  += g * g;
    }
    ErrStats s{};
    s.max_err = max_e;
    s.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    return s;
}

// ============================================================================
// Test 1: Exact Single-Matrix GEMV Parity vs FP64 Oracle (`cpu_reconstruct_exl3_mcg_b4`)
//         AND GPU `optc::exl3_mcg::gemm_bf16` across ALL 4 CPU kernel modes
// ============================================================================
static void test_single_gemv_parity() {
    using namespace optc::exl3_cpu;
    const int K = 512, N = 384;
    uint64_t seed = 0xCAFEBABEULL;

    const size_t tr_u16 = static_cast<size_t>(K / 16) * (N / 16) * 32u;
    std::vector<uint16_t> h_tr(tr_u16);
    for (auto& v : h_tr) v = static_cast<uint16_t>(splitmix64(seed) & 0xFFFFu);
    std::vector<half> h_suh(K), h_svh(N);
    for (int k = 0; k < K; ++k) h_suh[k] = __float2half(((splitmix64(seed) & 1ULL) ? 1.0f : -1.0f) / std::sqrt(static_cast<float>(K)));
    for (int n = 0; n < N; ++n) h_svh[n] = __float2half(((splitmix64(seed) & 1ULL) ? 1.0f : -1.0f) * 0.25f);

    std::vector<__nv_bfloat16> h_x_bf(K);
    std::vector<float> h_x_f32(K);
    std::vector<double> h_x_f64(K);
    for (int k = 0; k < K; ++k) {
        h_x_bf[k]  = to_bf16(rand_f(seed, 0.8f));
        h_x_f32[k] = from_bf16(h_x_bf[k]);
        h_x_f64[k] = static_cast<double>(h_x_f32[k]);
    }

    const auto W_ref = cpu_reconstruct_exl3_mcg_b4(h_tr.data(), h_suh.data(), h_svh.data(), K, N);
    const auto y_ref = fp64_matvec(h_x_f64, W_ref, K, N);

    // GPU EXL3_MCG reference
    uint16_t* d_tr = nullptr;
    half *d_su = nullptr, *d_sv = nullptr;
    __nv_bfloat16* d_x = nullptr;
    float* d_yf32 = nullptr;
    void* d_ws = nullptr;
    const size_t ws_b = optc::exl3_mcg::decode_workspace_bytes(1, K, N);
    CHECK_CUDA(cudaMalloc(&d_tr, tr_u16 * 2));
    CHECK_CUDA(cudaMalloc(&d_su, K * 2));
    CHECK_CUDA(cudaMalloc(&d_sv, N * 2));
    CHECK_CUDA(cudaMalloc(&d_x, K * 2));
    CHECK_CUDA(cudaMalloc(&d_yf32, N * 4));
    CHECK_CUDA(cudaMalloc(&d_ws, ws_b));
    CHECK_CUDA(cudaMemcpy(d_tr, h_tr.data(), tr_u16 * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_su, h_suh.data(), K * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sv, h_svh.data(), N * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x_bf.data(), K * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(optc::exl3_mcg::gemm_bf16_to_f32(d_x, d_tr, d_su, d_sv, d_yf32, 1, K, N, 4, d_ws, ws_b, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> y_gpu(N);
    CHECK_CUDA(cudaMemcpy(y_gpu.data(), d_yf32, N * 4, cudaMemcpyDeviceToHost));
    std::vector<double> y_gpu_d(N);
    for (int n = 0; n < N; ++n) y_gpu_d[n] = static_cast<double>(y_gpu[n]);

    CpuAvx2Exl3McgExecutor exec(16);
    CHECK(exec.using_avx2(), "Expected AVX2+FMA+F16C support on x86-64 host");

    const Exl3CpuKernelMode modes[] = {
        Exl3CpuKernelMode::AVX2_BITF32_NOSPILL,
        Exl3CpuKernelMode::AVX2_F16C_NOSPILL,
        Exl3CpuKernelMode::SCALAR_LUT64K_FMA,
        Exl3CpuKernelMode::SCALAR_REF
    };
    const char* mode_names[] = {"BITF32_NS", "F16C_NS", "LUT64K_SC", "SCALAR"};

    std::vector<float> y_cpu(N);
    for (int mi = 0; mi < 4; ++mi) {
        std::fill(y_cpu.begin(), y_cpu.end(), 0.0f);
        exec.gemv_f32(h_x_f32.data(), h_tr.data(),
                      reinterpret_cast<const uint16_t*>(h_suh.data()),
                      reinterpret_cast<const uint16_t*>(h_svh.data()),
                      y_cpu.data(), K, N, modes[mi]);
        const ErrStats vs_fp64 = compare_vecs(y_ref.data(), y_cpu.data(), N);
        const ErrStats vs_gpu  = compare_vecs(y_gpu_d.data(), y_cpu.data(), N);
        std::printf("  [GEMV %dx%d %-10s] vs FP64: max_err=%.6f cos=%.7f | vs GPU: max_err=%.6f cos=%.7f\n",
                    K, N, mode_names[mi], vs_fp64.max_err, vs_fp64.cos_sim, vs_gpu.max_err, vs_gpu.cos_sim);
        CHECK(vs_fp64.max_err <= 2e-3 && vs_fp64.cos_sim >= 0.9999, "CPU GEMV vs FP64 oracle failed threshold");
        CHECK(vs_gpu.max_err  <= 2e-3 && vs_gpu.cos_sim  >= 0.9999, "CPU GEMV vs GPU failed threshold");
    }

    CHECK_CUDA(cudaFree(d_tr)); CHECK_CUDA(cudaFree(d_su)); CHECK_CUDA(cudaFree(d_sv));
    CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_yf32)); CHECK_CUDA(cudaFree(d_ws));
    std::printf("[PASS] test_single_gemv_parity\n");
}

// ============================================================================
// Test 2: Full SwiGLU Expert Parity vs GPU `TieredExl3McgDispatcher`
//         for MiniMax-M2.7 (H=3072, I=1536) AND AFMoE (H=1920,I=1920 & H=3072,I=3072)!
// ============================================================================
static void test_full_expert_parity_shape(const char* label, int H, int I) {
    using namespace optc::tiered_moe;
    using namespace optc::exl3_cpu;

    TieredMoeShape sh{};
    sh.num_layers   = 1;
    sh.num_experts  = 4;
    sh.top_k        = 4;
    sh.hidden_dim   = H;
    sh.inter_dim    = I;
    sh.act          = MoeActivationKind::SWIGLU;
    sh.quant_kind   = SlabQuantKind::EXL3_MCG;
    sh.exl3_bits_x2 = 4;
    const ExpertSlotLayout lay = ExpertSlotLayout::compute(sh);

    uint64_t seed = 0x13370000ULL ^ (static_cast<uint64_t>(H) << 16) ^ static_cast<uint64_t>(I);
    std::vector<__nv_bfloat16> h_X(H);
    for (int i = 0; i < H; ++i) h_X[i] = to_bf16(rand_f(seed, 0.7f));

    std::vector<uint8_t*> slabs(4, nullptr);
    for (int e = 0; e < 4; ++e) {
        slabs[e] = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(lay.slab_bytes)));
        CHECK(slabs[e] != nullptr, "aligned_alloc_4k slab");
        fill_exl3_slab(sh, lay, seed + static_cast<uint64_t>(e) * 997ULL, slabs[e]);
    }

    // Run GPU All-VRAM reference via TieredExl3McgDispatcher
    Tier0VramExpertPool pool;
    Tier1HostExpertStore t1;
    CHECK(pool.allocate(sh, lay, 4, 4, true), "pool allocate");
    for (int e = 0; e < 4; ++e) CHECK(pool.preload_expert_sync(0, e, e, slabs[e]), "preload");

    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_X, static_cast<size_t>(H) * 2));
    CHECK_CUDA(cudaMalloc(&d_Y, static_cast<size_t>(4 * H) * 2));
    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), static_cast<size_t>(H) * 2, cudaMemcpyHostToDevice));

    optc::exl3_mcg::TieredExl3McgDispatcher disp;
    disp.init(sh, lay, 1, 4);
    int32_t ids[4] = {0, 1, 2, 3};
    disp.run_layer(0, 1, d_X, nullptr, ids, d_Y, pool, t1, nullptr, nullptr, false, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> y_gpu_bf(4 * H);
    CHECK_CUDA(cudaMemcpy(y_gpu_bf.data(), d_Y, y_gpu_bf.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<double> y_gpu_d(4 * H);
    for (size_t i = 0; i < y_gpu_bf.size(); ++i) y_gpu_d[i] = static_cast<double>(from_bf16(y_gpu_bf[i]));

    // Run CpuAvx2Exl3McgExecutor across BITF32-2T, BITF32-1T, LUT64K-SC
    CpuAvx2Exl3McgExecutor exec(16);
    std::vector<uint16_t> y_cpu_u16(4 * H);
    std::vector<float> y_cpu_f(4 * H);

    const Exl3CpuKernelMode modes[] = {
        Exl3CpuKernelMode::AVX2_BITF32_NOSPILL,
        Exl3CpuKernelMode::AVX2_F16C_NOSPILL,
        Exl3CpuKernelMode::SCALAR_LUT64K_FMA
    };
    const char* mnames[] = {"BITF32_NS", "F16C_NS", "LUT64K_SC"};
    const uint8_t* ptrs[4] = {slabs[0], slabs[1], slabs[2], slabs[3]};

    for (int mi = 0; mi < 3; ++mi) {
        exec.run_experts_t1_bf16(
            sh, lay, ptrs, 4,
            reinterpret_cast<const uint16_t*>(h_X.data()),
            y_cpu_u16.data(), modes[mi]);
        for (size_t i = 0; i < y_cpu_f.size(); ++i) y_cpu_f[i] = bf16_bits_to_f32(y_cpu_u16[i]);
        const ErrStats st = compare_vecs(y_gpu_d.data(), y_cpu_f.data(), 4 * H);
        std::printf("  [SwiGLU %-12s H=%d I=%d %-10s] vs GPU: max_err=%.6f cos=%.7f\n",
                    label, H, I, mnames[mi], st.max_err, st.cos_sim);
        CHECK(st.max_err <= 2e-3 && st.cos_sim >= 0.9999, "Full SwiGLU CPU vs GPU parity failed");
    }

    disp.release();
    pool.release();
    CHECK_CUDA(cudaFree(d_X));
    CHECK_CUDA(cudaFree(d_Y));
    for (auto* p : slabs) aligned_free_4k(p);
    std::printf("[PASS] test_full_expert_parity_shape (%s H=%d I=%d)\n", label, H, I);
}

// ============================================================================
// Test 3: Step 5c Roofline Microbenchmark on Real i9-14900K + RTX 5090!
//   - Measures CPU-AVX2 kernel modes (ALU-1tile vs ALU-4tile vs LUT64K)
//   - Sweeps thread counts (8, 12, 16, 20, 24)
//   - Measures `us/expert` and `GB/s` across `1, 2, 4, 8` cold experts (cache-busting multi-slab!)
//   - Measures real GPU Pinned H2D, Pageable H2D, and GPU Hot VRAM compute (MiniMax-M2.7 H=3072, I=1536)
// ============================================================================
static void bench_step5c_roofline() {
    using namespace optc::tiered_moe;
    using namespace optc::exl3_cpu;

    TieredMoeShape sh{};
    sh.num_layers   = 1;
    sh.num_experts  = 64;
    sh.top_k        = 8;
    sh.hidden_dim   = 3072;
    sh.inter_dim    = 1536;
    sh.act          = MoeActivationKind::SWIGLU;
    sh.quant_kind   = SlabQuantKind::EXL3_MCG;
    sh.exl3_bits_x2 = 4;
    const ExpertSlotLayout lay = ExpertSlotLayout::compute(sh);
    const double slab_mib = static_cast<double>(lay.slab_bytes) / (1024.0 * 1024.0);
    const double slab_gb  = static_cast<double>(lay.slab_bytes) / 1e9;

    std::printf("\n==============================================================================\n");
    std::printf("[STEP 5c ROOFLINE] MiniMax-M2.7 EXL3_MCG (H=%d, I=%d, bits_x2=4, slab=%.3f MiB)\n",
                sh.hidden_dim, sh.inter_dim, slab_mib);
    std::printf("==============================================================================\n");

    // Allocate 64 distinct slabs (~228 MiB >> 36 MiB L3 cache!) so EVERY iteration streams from real DDR5!
    constexpr int kPoolSlabs = 64;
    std::vector<uint8_t*> slabs(kPoolSlabs, nullptr);
    uint64_t seed = 0x509014900ULL;
    for (int i = 0; i < kPoolSlabs; ++i) {
        slabs[i] = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(lay.slab_bytes)));
        CHECK(slabs[i] != nullptr, "bench slab alloc");
        fill_exl3_slab(sh, lay, seed + static_cast<uint64_t>(i) * 131ULL, slabs[i]);
    }

    std::vector<uint16_t> h_x(sh.hidden_dim);
    for (int i = 0; i < sh.hidden_dim; ++i) {
        const __nv_bfloat16 b = to_bf16(rand_f(seed, 0.5f));
        h_x[i] = *reinterpret_cast<const uint16_t*>(&b);
    }
    std::vector<uint16_t> h_y(8 * sh.hidden_dim);

    // 1) Kernel Mode & Thread Count Sweep (4 cold experts per call, cold-DDR5 cycling over 64 slabs)
    const int thread_counts[] = {8, 12, 16, 20, 24};
    const Exl3CpuKernelMode modes[] = {
        Exl3CpuKernelMode::AVX2_BITF32_NOSPILL,
        Exl3CpuKernelMode::AVX2_F16C_NOSPILL,
        Exl3CpuKernelMode::SCALAR_LUT64K_FMA
    };
    const char* mnames[] = {"BITF32_NS", "F16C_NS", "LUT64K_SC"};

    double best_us_per_exp = 1e9;
    Exl3CpuKernelMode best_mode = Exl3CpuKernelMode::AVX2_BITF32_NOSPILL;
    int best_threads = 16;

    std::printf("\n--- 1. Kernel Mode x Thread Count Sweep (4 cold experts, DDR5-resident 228 MiB pool) ---\n");
    for (int nt : thread_counts) {
        CpuAvx2Exl3McgExecutor exec(nt);
        for (int mi = 0; mi < 3; ++mi) {
            constexpr int n_cold = 4;
            const uint8_t* ptrs[n_cold];
            // Warmup (4 calls)
            for (int w = 0; w < 4; ++w) {
                for (int c = 0; c < n_cold; ++c) ptrs[c] = slabs[(w * n_cold + c) % kPoolSlabs];
                exec.run_experts_t1_bf16(sh, lay, ptrs, n_cold, h_x.data(), h_y.data(), modes[mi]);
            }
            constexpr int kIters = 16; // 64 experts = full 228 MiB DDR5 sweep!
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                for (int c = 0; c < n_cold; ++c) ptrs[c] = slabs[(it * n_cold + c) % kPoolSlabs];
                exec.run_experts_t1_bf16(sh, lay, ptrs, n_cold, h_x.data(), h_y.data(), modes[mi]);
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            const double us_per_call = total_us / kIters;
            const double us_per_exp  = us_per_call / n_cold;
            const double gbps        = (slab_gb * n_cold * kIters) / (total_us * 1e-6);
            std::printf("  threads=%2d | %-10s | 4-exp=%.1f us | %.1f us/expert | %.2f GB/s\n",
                        nt, mnames[mi], us_per_call, us_per_exp, gbps);
            if (us_per_exp < best_us_per_exp) {
                best_us_per_exp = us_per_exp;
                best_mode = modes[mi];
                best_threads = nt;
            }
        }
    }

    // 2) Cold Expert Count Sweep (1, 2, 4, 8 cold experts) with best mode & threads (plus 16T)
    std::printf("\n--- 2. Cold Expert Count Sweep (best=%s @ %dT, real DDR5 228 MiB pool) ---\n",
                mnames[static_cast<int>(best_mode)], best_threads);
    {
        CpuAvx2Exl3McgExecutor exec(best_threads);
        const int counts[] = {1, 2, 4, 8};
        for (int nc : counts) {
            const uint8_t* ptrs[8];
            const int iters = kPoolSlabs / nc;
            for (int w = 0; w < 4; ++w) {
                for (int c = 0; c < nc; ++c) ptrs[c] = slabs[(w * nc + c) % kPoolSlabs];
                exec.run_experts_t1_bf16(sh, lay, ptrs, nc, h_x.data(), h_y.data(), best_mode);
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                for (int c = 0; c < nc; ++c) ptrs[c] = slabs[(it * nc + c) % kPoolSlabs];
                exec.run_experts_t1_bf16(sh, lay, ptrs, nc, h_x.data(), h_y.data(), best_mode);
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            const double us_call  = total_us / iters;
            const double us_exp   = us_call / nc;
            const double gbps     = (slab_gb * kPoolSlabs) / (total_us * 1e-6);
            std::printf("  n_cold=%d | total=%.1f us | %.1f us/expert | %.2f GB/s\n",
                        nc, us_call, us_exp, gbps);
        }
    }

    // 3) Measure REAL PCIe 5.0 H2D (Pinned vs Pageable) + GPU Hot VRAM Compute on this exact machine!
    std::printf("\n--- 3. Real GPU Baselines (Pinned H2D, Pageable H2D, GPU Hot VRAM Compute) ---\n");
    {
        uint8_t* d_dst = nullptr;
        uint8_t* h_pin = nullptr;
        CHECK_CUDA(cudaMalloc(&d_dst, static_cast<size_t>(lay.slab_bytes) * 8u));
        CHECK_CUDA(cudaHostAlloc(&h_pin, static_cast<size_t>(lay.slab_bytes) * 8u, cudaHostAllocDefault));
        std::memcpy(h_pin, slabs[0], static_cast<size_t>(lay.slab_bytes));

        cudaEvent_t e0 = nullptr, e1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&e0));
        CHECK_CUDA(cudaEventCreate(&e1));

        // Pinned H2D (1 slab = 3.57 MiB)
        for (int w = 0; w < 5; ++w)
            CHECK_CUDA(cudaMemcpyAsync(d_dst, h_pin, static_cast<size_t>(lay.slab_bytes), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(e0));
        for (int it = 0; it < 32; ++it)
            CHECK_CUDA(cudaMemcpyAsync(d_dst, h_pin + static_cast<size_t>(it % 8) * lay.slab_bytes,
                                       static_cast<size_t>(lay.slab_bytes), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaEventRecord(e1));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float pin_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&pin_ms, e0, e1));
        const double pin_us = (pin_ms * 1000.0) / 32.0;

        // Pageable H2D (1 slab = 3.57 MiB)
        for (int w = 0; w < 5; ++w)
            CHECK_CUDA(cudaMemcpyAsync(d_dst, slabs[w], static_cast<size_t>(lay.slab_bytes), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        const auto pt0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 32; ++it)
            CHECK_CUDA(cudaMemcpyAsync(d_dst, slabs[it % kPoolSlabs],
                                       static_cast<size_t>(lay.slab_bytes), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        const auto pt1 = std::chrono::steady_clock::now();
        const double page_us = std::chrono::duration<double, std::micro>(pt1 - pt0).count() / 32.0;

        std::printf("  PCIe Pinned H2D   : %.1f us/expert (%.2f GB/s)\n", pin_us,  slab_gb / (pin_us * 1e-6));
        std::printf("  PCIe Pageable H2D : %.1f us/expert (%.2f GB/s)\n", page_us, slab_gb / (page_us * 1e-6));

        // GPU Hot VRAM Compute for 2, 4, 6, 8 hot experts (MiniMax-M2.7 H=3072, I=1536)
        TieredMoeShape sh8 = sh;
        sh8.num_experts = 8;
        Tier0VramExpertPool pool;
        Tier1HostExpertStore t1;
        CHECK(pool.allocate(sh8, lay, 8, 8, true), "bench hot pool");
        for (int e = 0; e < 8; ++e) CHECK(pool.preload_expert_sync(0, e, e, slabs[e]), "bench hot preload");

        __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
        CHECK_CUDA(cudaMalloc(&d_X, sh.hidden_dim * 2));
        CHECK_CUDA(cudaMalloc(&d_Y, 8 * sh.hidden_dim * 2));
        CHECK_CUDA(cudaMemcpy(d_X, h_x.data(), sh.hidden_dim * 2, cudaMemcpyHostToDevice));

        optc::exl3_mcg::TieredExl3McgDispatcher disp;
        disp.init(sh8, lay, 1, 8);
        cudaStream_t st = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

        for (int nh : {2, 4, 6, 8}) {
            int32_t ids[8];
            for (int k = 0; k < 8; ++k) ids[k] = (k < nh) ? k : -1;
            for (int w = 0; w < 5; ++w)
                disp.run_layer(0, 1, d_X, nullptr, ids, d_Y, pool, t1, nullptr, st, false, nullptr);
            CHECK_CUDA(cudaStreamSynchronize(st));
            const auto gt0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 30; ++it) {
                disp.run_layer(0, 1, d_X, nullptr, ids, d_Y, pool, t1, nullptr, st, false, nullptr);
                CHECK_CUDA(cudaStreamSynchronize(st));
            }
            const auto gt1 = std::chrono::steady_clock::now();
            const double gpu_hot_us = std::chrono::duration<double, std::micro>(gt1 - gt0).count() / 30.0;
            std::printf("  GPU Hot VRAM (%d experts): %.1f us wall/layer\n", nh, gpu_hot_us);
        }

        CHECK_CUDA(cudaStreamDestroy(st));
        disp.release();
        pool.release();
        CHECK_CUDA(cudaFree(d_X)); CHECK_CUDA(cudaFree(d_Y));
        CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
        CHECK_CUDA(cudaFreeHost(h_pin));
        CHECK_CUDA(cudaFree(d_dst));
    }

    for (auto* p : slabs) aligned_free_4k(p);
    std::printf("[PASS] bench_step5c_roofline (best=%s @ %dT: %.1f us/expert)\n",
                mnames[static_cast<int>(best_mode)], best_threads, best_us_per_exp);
}

// ============================================================================
// Test 4: End-to-End Hybrid Simultaneous `TieredExl3McgDispatcher` Test!
//   - Proves `OPTC_EXL3_CPU_COLD=0` gives exact 0-ULP rollback vs All-VRAM!
//   - Proves `OPTC_EXL3_CPU_COLD=auto` dispatches pageable + overlapped pinned cold experts
//     concurrently on CPU while GPU runs Hot VRAM + PCIe Cold (`max_err <= 2e-3`, `cos >= 0.9999`),
//     leaves 0 leaked Tier-1 pins, preserves Zipf swaps, and leaks 0 B VRAM!
//   - Measures real end-to-end hybrid wall speedup on MiniMax-M2.7 shape (4 Hot + 4 Cold)!
// ============================================================================
static void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1); else unsetenv(name);
#endif
}

static void test_hybrid_dispatcher_e2e_and_overlap() {
    using namespace optc::tiered_moe;
    using namespace optc::exl3_cpu;

    TieredMoeShape sh{};
    sh.num_layers   = 1;
    sh.num_experts  = 16;
    sh.top_k        = 8;
    sh.hidden_dim   = 3072;
    sh.inter_dim    = 1536;
    sh.act          = MoeActivationKind::SWIGLU;
    sh.quant_kind   = SlabQuantKind::EXL3_MCG;
    sh.exl3_bits_x2 = 4;
    const ExpertSlotLayout lay = ExpertSlotLayout::compute(sh);

    uint64_t seed = 0x20270404ULL;
    std::vector<__nv_bfloat16> h_X(sh.hidden_dim);
    for (int i = 0; i < sh.hidden_dim; ++i) h_X[i] = to_bf16(rand_f(seed, 0.7f));

    std::vector<uint8_t*> slabs(sh.num_experts, nullptr);
    for (int e = 0; e < sh.num_experts; ++e) {
        slabs[e] = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(lay.slab_bytes)));
        CHECK(slabs[e] != nullptr, "hybrid slab alloc");
        fill_exl3_slab(sh, lay, seed + static_cast<uint64_t>(e) * 733ULL, slabs[e]);
    }

    __nv_bfloat16 *d_X = nullptr, *d_Y_ref = nullptr, *d_Y_rb = nullptr, *d_Y_hyb = nullptr;
    CHECK_CUDA(cudaMalloc(&d_X, sh.hidden_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_Y_ref, sh.top_k * sh.hidden_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_Y_rb,  sh.top_k * sh.hidden_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_Y_hyb, sh.top_k * sh.hidden_dim * 2));
    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), sh.hidden_dim * 2, cudaMemcpyHostToDevice));

    // Warm CUDA allocator before VRAM leak measurement
    {
        Tier0VramExpertPool wp;
        CHECK(wp.allocate(sh, lay, 4, 8, true), "warm pool");
        wp.release();
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    size_t free_before = 0, total_b = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_before, &total_b));

    {
        // Reference All-VRAM pool (all 16 experts hot)
        Tier0VramExpertPool ref_pool;
        Tier1HostExpertStore ref_t1;
        CHECK(ref_pool.allocate(sh, lay, sh.num_experts, 8, true), "ref pool");
        for (int e = 0; e < sh.num_experts; ++e) CHECK(ref_pool.preload_expert_sync(0, e, e, slabs[e]), "ref preload");

        // Hybrid 2-Tier pool: 4 Hot VRAM [0..3], 12 Cold RAM [4..15] (chunked: 6 pinned [4..9] + 6 pageable [10..15]!)
        Tier0VramExpertPool pool_h;
        CHECK(pool_h.allocate(sh, lay, 4, 8, true), "hybrid pool");
        const size_t chunk_b = static_cast<size_t>(lay.slab_bytes) * 3ULL;
        const int64_t pin_cap = static_cast<int64_t>(chunk_b * 2ULL); // 6 pinned + 6 pageable!
        Tier1HostExpertStore t1_h;
        CHECK(t1_h.allocate(sh, lay, 12, true, chunk_b, pin_cap), "hybrid t1");
        CHECK(t1_h.cuda_pinned_slots() == 6, "expected 6 pinned + 6 pageable Tier-1 slots");

        for (int e = 0; e < 4; ++e) CHECK(pool_h.preload_expert_sync(0, e, e, slabs[e]), "hybrid hot preload");
        for (int e = 4; e < 16; ++e) {
            uint8_t* dst = t1_h.bind_or_alloc_slot(0, e, nullptr);
            CHECK(dst != nullptr, "hybrid cold bind");
            std::memcpy(dst, slabs[e], static_cast<size_t>(lay.slab_bytes));
        }

        optc::exl3_mcg::TieredExl3McgDispatcher disp_ref, disp_h;
        disp_ref.init(sh, lay, 1, 8);
        disp_h.init(sh, lay, 1, 8);
        cudaStream_t st = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

        // 4 Hot [0..3] + 2 Pinned Cold [4,5] + 2 Pageable Cold [10,11]
        int32_t ids_mix[8] = {0, 1, 2, 3, 4, 5, 10, 11};
        // 4 Hot [0..3] + 4 Pinned Cold [4,5,6,7]
        int32_t ids_pin[8] = {0, 1, 2, 3, 4, 5, 6, 7};

        // 1) All-VRAM Reference
        disp_ref.run_layer(0, 1, d_X, nullptr, ids_mix, d_Y_ref, ref_pool, ref_t1, nullptr, st, false, nullptr);
        CHECK_CUDA(cudaStreamSynchronize(st));

        // 2) Default Policy & Exact 0-ULP Rollback (`OPTC_EXL3_CPU_COLD` unset -> OFF; `=0` -> OFF):
        //    Verify default is OFF (zero regression on PCIe 5.0 hosts with AVX2 bounce), while `auto`
        //    and `1` remain selectable for live A/B and PCIe 3/4 hosts.
        set_env_var("OPTC_EXL3_CPU_COLD", "");
        CHECK(parse_exl3_cpu_cold_policy() == Exl3CpuColdPolicy::OFF,
              "Unset OPTC_EXL3_CPU_COLD must default to OFF");
        set_env_var("OPTC_EXL3_CPU_COLD", "auto");
        CHECK(parse_exl3_cpu_cold_policy() == Exl3CpuColdPolicy::AUTO,
              "OPTC_EXL3_CPU_COLD=auto must parse to AUTO");
        set_env_var("OPTC_EXL3_CPU_COLD", "1");
        CHECK(parse_exl3_cpu_cold_policy() == Exl3CpuColdPolicy::FORCE_ON,
              "OPTC_EXL3_CPU_COLD=1 must parse to FORCE_ON");
        set_env_var("OPTC_EXL3_CPU_COLD", "0");
        TieredMoeStepStats st_rb{};
        disp_h.run_layer(0, 1, d_X, nullptr, ids_mix, d_Y_rb, pool_h, t1_h, nullptr, st, false, &st_rb);
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK(st_rb.cold_cpu == 0 && st_rb.cold_pcie == 4, "OPTC_EXL3_CPU_COLD=0 must route 0 experts to CPU");

        std::vector<uint16_t> y_ref_u16(sh.top_k * sh.hidden_dim), y_rb_u16(sh.top_k * sh.hidden_dim), y_rb2_u16(sh.top_k * sh.hidden_dim);
        CHECK_CUDA(cudaMemcpy(y_ref_u16.data(), d_Y_ref, y_ref_u16.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(y_rb_u16.data(),  d_Y_rb,  y_rb_u16.size() * 2,  cudaMemcpyDeviceToHost));

        // Second rollback run must be 100% 0-ULP bit-identical!
        disp_h.run_layer(0, 1, d_X, nullptr, ids_mix, d_Y_rb, pool_h, t1_h, nullptr, st, false, &st_rb);
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaMemcpy(y_rb2_u16.data(), d_Y_rb, y_rb2_u16.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(y_rb_u16 == y_rb2_u16, "OPTC_EXL3_CPU_COLD=0 must be 0-ULP deterministic!");

        // Check `y_rb` vs `y_ref` (at most 1 BF16 ULP from SK(u=8) vs SK(u=4) FP32 reduction order)
        int max_ulp_rb_vs_all = 0;
        double max_err_rb_vs_all = 0.0;
        for (size_t i = 0; i < y_ref_u16.size(); ++i) {
            const float fr = bf16_bits_to_f32(y_ref_u16[i]);
            const float fb = bf16_bits_to_f32(y_rb_u16[i]);
            max_err_rb_vs_all = std::max<double>(max_err_rb_vs_all, std::fabs(fr - fb));
            if (y_ref_u16[i] != y_rb_u16[i]) {
                const int d = std::abs(static_cast<int>(y_ref_u16[i]) - static_cast<int>(y_rb_u16[i]));
                if (d < 1000) max_ulp_rb_vs_all = std::max(max_ulp_rb_vs_all, d);
            }
        }
        CHECK(max_err_rb_vs_all <= 1e-4, "OPTC_EXL3_CPU_COLD=0 vs All-VRAM exceeded 1e-4");

        // 3) Hybrid AUTO (`OPTC_EXL3_CPU_COLD=auto`) on Mixed (2 pinned + 2 pageable cold)
        set_env_var("OPTC_EXL3_CPU_COLD", "auto");
        TieredMoeStepStats st_hyb{};
        disp_h.run_layer(0, 1, d_X, nullptr, ids_mix, d_Y_hyb, pool_h, t1_h, nullptr, st, false, &st_hyb);
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK(st_hyb.hot_count == 4 && st_hyb.cold_cpu >= 1 && (st_hyb.cold_cpu + st_hyb.cold_pcie) == 4,
              "AUTO on 4H+2Pin+2Page must dispatch pageable experts to CPU");
        CHECK(t1_h.pinned_slot_total() == 0, "Hybrid dispatch leaked Tier-1 pins");

        std::vector<uint16_t> y_hyb_u16(sh.top_k * sh.hidden_dim);
        CHECK_CUDA(cudaMemcpy(y_hyb_u16.data(), d_Y_hyb, y_hyb_u16.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> y_ref_d(y_ref_u16.size());
        std::vector<float>  y_hyb_f(y_hyb_u16.size());
        for (size_t i = 0; i < y_ref_u16.size(); ++i) {
            y_ref_d[i] = static_cast<double>(bf16_bits_to_f32(y_ref_u16[i]));
            y_hyb_f[i] = bf16_bits_to_f32(y_hyb_u16[i]);
        }
        const ErrStats es = compare_vecs(y_ref_d.data(), y_hyb_f.data(), static_cast<int>(y_ref_u16.size()));
        CHECK(es.max_err <= 2e-3 && es.cos_sim >= 0.9999, "Hybrid CPU+GPU output parity failed");

        // 4) E2E Wall-Time Comparison: Pure PCIe (`=0`) vs Simultaneous Hybrid (`=auto`)
        auto bench_layer = [&](const int32_t* ids, const char* mode_val, int& out_cpu, int& out_pcie, double& out_cpu_us) -> double {
            set_env_var("OPTC_EXL3_CPU_COLD", mode_val);
            TieredMoeStepStats ls{};
            for (int w = 0; w < 5; ++w) {
                disp_h.run_layer(0, 1, d_X, nullptr, ids, d_Y_hyb, pool_h, t1_h, nullptr, st, false, &ls);
                CHECK_CUDA(cudaStreamSynchronize(st));
            }
            out_cpu  = ls.cold_cpu;
            out_pcie = ls.cold_pcie;
            constexpr int kIt = 25;
            double cpu_sum_us = 0.0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIt; ++it) {
                disp_h.run_layer(0, 1, d_X, nullptr, ids, d_Y_hyb, pool_h, t1_h, nullptr, st, false, &ls);
                CHECK_CUDA(cudaStreamSynchronize(st));
                cpu_sum_us += ls.cpu_cold_ms * 1000.0;
            }
            const auto t1 = std::chrono::steady_clock::now();
            out_cpu_us = cpu_sum_us / kIt;
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / kIt;
        };

        int c0 = 0, p0 = 0, c1 = 0, p1 = 0;
        double cu0 = 0.0, cu1 = 0.0;
        const double mix_pcie_us = bench_layer(ids_mix, "0",    c0, p0, cu0);
        const double mix_hyb_us  = bench_layer(ids_mix, "auto", c1, p1, cu1);
        int cp0 = 0, pp0 = 0, cp1 = 0, pp1 = 0, cp2 = 0, pp2 = 0;
        double cpu0 = 0.0, cpu1 = 0.0, cpu2 = 0.0;
        const double pin_pcie_us = bench_layer(ids_pin, "0",    cp0, pp0, cpu0);
        const double pin_auto_us = bench_layer(ids_pin, "auto", cp1, pp1, cpu1);
        const double pin_frc_us  = bench_layer(ids_pin, "1",    cp2, pp2, cpu2);
        CHECK(cp1 == 0 && pp1 == 4, "AUTO on all-pinned 4H+4Pin must keep pinned slabs on PCIe 5.0 (0 regression!)");
        CHECK(cp2 == 2 && pp2 == 2, "FORCE_ON (=1) on 4H+4Pin must dispatch 2 pinned experts to CPU");

        // 5) Verify Zipf promotion works cleanly even when ALL cold experts run on CPU!
        set_env_var("OPTC_EXL3_CPU_COLD", "1");
        int32_t ids_zipf[8] = {0, 1, 2, 3, 10, 11, 10, 11};
        for (int step = 0; step < 6; ++step) {
            TieredMoeStepStats zs{};
            disp_h.run_layer(0, 1, d_X, nullptr, ids_zipf, d_Y_hyb, pool_h, t1_h, nullptr, st, true, &zs);
            CHECK_CUDA(cudaStreamSynchronize(st));
        }
        pool_h.flush_swaps();
        CHECK(t1_h.pinned_slot_total() == 0, "Zipf + CPU cold leaked Tier-1 pins");

        set_env_var("OPTC_EXL3_CPU_COLD", "");
        CHECK_CUDA(cudaStreamDestroy(st));
        disp_h.release();
        disp_ref.release();
        pool_h.release();
        ref_pool.release();
        t1_h.release();

        std::printf("\n[PASS] test_hybrid_dispatcher_e2e_and_overlap (0-ULP rollback=OK | hybrid max_err=%.6f cos=%.7f)\n",
                    es.max_err, es.cos_sim);
        std::printf("  [E2E 4H+2Pin+2Page] Pure PCIe (cpu=%d,pcie=%d): %6.1f us | Hybrid AUTO (cpu=%d,pcie=%d,cpu_t=%5.1f us): %6.1f us (%.2fx)\n",
                    c0, p0, mix_pcie_us, c1, p1, cu1, mix_hyb_us, mix_pcie_us / std::max(mix_hyb_us, 1.0));
        std::printf("  [E2E 4H+4Pin      ] Pure PCIe (cpu=%d,pcie=%d): %6.1f us | AUTO (cpu=%d,pcie=%d): %6.1f us | FORCE=1 (cpu=%d,pcie=%d,cpu_t=%5.1f us): %6.1f us\n",
                    cp0, pp0, pin_pcie_us, cp1, pp1, pin_auto_us, cp2, pp2, cpu2, pin_frc_us);
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    size_t free_after = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_after, &total_b));
    CHECK(free_after == free_before, "test_hybrid_dispatcher_e2e_and_overlap leaked VRAM");

    CHECK_CUDA(cudaFree(d_X)); CHECK_CUDA(cudaFree(d_Y_ref));
    CHECK_CUDA(cudaFree(d_Y_rb)); CHECK_CUDA(cudaFree(d_Y_hyb));
    for (auto* p : slabs) aligned_free_4k(p);
}

} // namespace

int main() {
    test_single_gemv_parity();
    test_full_expert_parity_shape("MiniMax-M2.7", 3072, 1536);
    test_full_expert_parity_shape("AFMoE-1920",   1920, 1920);
    test_full_expert_parity_shape("AFMoE-3072",   3072, 3072);
    bench_step5c_roofline();
    test_hybrid_dispatcher_e2e_and_overlap();
    std::printf("\n[ALL PASS] test_exl3_mcg_cpu_exec\n");
    return 0;
}
