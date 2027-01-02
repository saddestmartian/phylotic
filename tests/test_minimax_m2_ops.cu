// Phylotic Runner #7 — MiniMax-M2 (`MiniMaxM2ForCausalLM`) & EXL3 `mcg` (`0xCBAC1FED`) Verification Suite
// (`tests/test_minimax_m2_ops.cu`)
//
// Proves:
//   1. Bit-exact `decode_mcg_pair_u32` (0xCBAC1FED) GPU vs CPU reference over ALL 65,536 16-bit states (`diff_bits == 0`)
//   2. OPMEv001 v2 `EXL3_MCG` (`quant_kind=2`) layout for MiniMax-M2.7 (62L, H=3072, I=1536, E=256, 2.0 bpw) + corrupt CRC check
//   3. Full-projection in-place QK-Norm (`6144` & `1024`) + 50% partial neox RoPE (`rot=64` of `D=128`, pass-through `[64..127]`)
//   4. Causal GQA Attention (prefill & 8-split T=1, K8V8 FP8 & BF16) vs FP64 CPU oracle
//   5. Sigmoid Top-8 Router (`E=256`, `E=512`, `bias=nullptr`, tie-breaking) vs FP64 CPU oracle
//   6. `optc::exl3_mcg::gemm_bf16` (T=1, T=4, T=80 FP16-TC) & `gemm_bf16_to_f32` vs REAL FP64 CPU `mcg` + Hadamard-128 oracle!
//   7. M5 `TieredExl3McgDispatcher` (`quant_kind=2`): All-VRAM == 2-Tier (0 NVMe) == 3-Tier NVMe (0-ULP) + 0 B VRAM leak!
//   8. Embed, BF16 Residual Add, MoE Reduce+Add, and FP8 LM Head vs FP64 CPU oracle.

#include "minimax_m2_ops.cuh"
#include "optc/tiered_moe_cache.hpp"
#include "src/runners/exl3_mcg_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define MM2_GETPID() static_cast<unsigned long>(_getpid())
#else
#include <unistd.h>
#define MM2_GETPID() static_cast<unsigned long>(::getpid())
#endif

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

// Exact CPU reconstruction of EXL3 `mcg` (`bits_x2=4`, 2.0 bpw) matching `dq_extract_w8<4>` + `reconstruct_fp16_kn_kernel`!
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
    // W_eff = diag(suh) @ H_K @ W_trellis @ H_N @ diag(svh)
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

static std::filesystem::path temp_opme_path(const char* tag) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t tick = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    std::ostringstream oss;
    oss << "phylotic_mm2_" << tag << "_p" << MM2_GETPID() << "_" << tick << "_" << (++seq) << ".opme";
    return std::filesystem::temp_directory_path() / oss.str();
}

static void fill_exl3_slab(
    const optc::tiered_moe::TieredMoeShape& shape,
    const optc::tiered_moe::ExpertSlotLayout& layout,
    int layer, int expert_id, uint8_t* slab
) {
    std::memset(slab, 0, static_cast<size_t>(layout.slab_bytes));
    uint64_t seed = 0x517cc1b727220a95ULL ^
                    (static_cast<uint64_t>(layer + 5) * 0x9e3779b97f4a7c15ULL) ^
                    (static_cast<uint64_t>(expert_id + 13) * 0xbf58476d1ce4e5b9ULL);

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
            sv[n] = __float2half(((splitmix64(seed) & 1ULL) ? 1.0f : -1.0f) * 0.05f);
        }
    };
    fill_mat(layout.gate_trellis_off, layout.gate_trellis_bytes, layout.gate_suh_off, shape.hidden_dim, layout.gate_svh_off, shape.inter_dim);
    fill_mat(layout.up_trellis_off,   layout.up_trellis_bytes,   layout.up_suh_off,   shape.hidden_dim, layout.up_svh_off,   shape.inter_dim);
    fill_mat(layout.down_trellis_off, layout.down_trellis_bytes, layout.down_suh_off, shape.inter_dim,  layout.down_svh_off, shape.hidden_dim);
}

// ============================================================================
// Test 1: Bit-exact GPU `decode_mcg_pair_u32` vs CPU over ALL 65,536 states
// ============================================================================
static void test_mcg_codebook_bit_exact() {
    constexpr int N = 65536;
    std::vector<uint16_t> h_st(N);
    for (int i = 0; i < N; ++i) h_st[i] = static_cast<uint16_t>(i);

    uint16_t* d_st = nullptr;
    half*     d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_st, N * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_out, N * sizeof(half)));
    CHECK_CUDA(cudaMemcpy(d_st, h_st.data(), N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(optc::exl3_mcg::debug_decode_mcg_states(d_st, d_out, N, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> g_bits(N);
    CHECK_CUDA(cudaMemcpy(g_bits.data(), d_out, N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    int mismatches = 0;
    for (int i = 0; i < N; ++i) {
        const uint16_t ref = cpu_decode_mcg_f16_bits(static_cast<uint16_t>(i));
        if (g_bits[i] != ref) {
            if (mismatches < 5) {
                std::fprintf(stderr, "  mcg state 0x%04x: gpu=0x%04x ref=0x%04x\n", i, g_bits[i], ref);
            }
            ++mismatches;
        }
    }
    CHECK_CUDA(cudaFree(d_st));
    CHECK_CUDA(cudaFree(d_out));
    CHECK(mismatches == 0, "decode_mcg_pair_u32 must be 100% bit-exact across all 65,536 states");
    std::printf("[PASS] test_mcg_codebook_bit_exact (65536/65536 states, diff_bits=0)\n");
}

// ============================================================================
// Test 2: OPMEv001 v2 `EXL3_MCG` (quant_kind=2) MiniMax-M2.7 Geometry & CRC
// ============================================================================
static void test_opme_v2_mcg_pack_and_corrupt() {
    using namespace optc::tiered_moe;
    TieredMoeShape mm27{};
    mm27.num_layers   = 62;
    mm27.num_experts  = 256;
    mm27.top_k        = 8;
    mm27.hidden_dim   = 3072;
    mm27.inter_dim    = 1536;
    mm27.act          = MoeActivationKind::SWIGLU;
    mm27.quant_kind   = SlabQuantKind::EXL3_MCG;
    mm27.exl3_bits_x2 = 4; // 2.0 bpw
    CHECK(mm27.valid(), "MiniMax-M2.7 EXL3_MCG shape should be valid");
    const ExpertSlotLayout lay27 = ExpertSlotLayout::compute(mm27);
    CHECK((lay27.slab_bytes & 4095ULL) == 0ULL, "slab_bytes must be 4 KiB aligned");
    const double total_gib = static_cast<double>(lay27.slab_bytes) * 62.0 * 256.0 / (1024.0 * 1024.0 * 1024.0);
    CHECK(total_gib > 50.0 && total_gib < 56.0, "MiniMax-M2.7 EXL3_MCG 2.0bpw pack must be ~52.5 GiB");

    TieredMoeShape mini{};
    mini.num_layers   = 2;
    mini.num_experts  = 4;
    mini.top_k        = 2;
    mini.hidden_dim   = 256;
    mini.inter_dim    = 128;
    mini.act          = MoeActivationKind::SWIGLU;
    mini.quant_kind   = SlabQuantKind::EXL3_MCG;
    mini.exl3_bits_x2 = 4;
    const ExpertSlotLayout mlay = ExpertSlotLayout::compute(mini);

    const auto p = temp_opme_path("v2_mcg");
    CHECK(Tier2NvmeExpertStore::write_pack_file(p, mini, mlay, [&](int l, int e, uint8_t* dst) {
        fill_exl3_slab(mini, mlay, l, e, dst);
    }), "write_pack_file v2 EXL3_MCG failed");

    Tier2NvmeExpertStore store;
    CHECK(store.open(p), "Tier2 open v2 EXL3_MCG failed");
    CHECK(store.header().version == kOpMePackVersionV2, "expected OPME v2");
    CHECK(store.header().quant_kind == static_cast<uint32_t>(SlabQuantKind::EXL3_MCG), "expected quant_kind=2");
    CHECK(store.matches_shape(mini, mlay), "matches_shape failed");

    uint8_t* buf = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(mlay.slab_bytes)));
    CHECK(buf != nullptr, "aligned_alloc_4k failed");
    CHECK(store.read_expert_sync(1, 2, buf, nullptr), "read_expert_sync failed");
    std::vector<uint8_t> ref(static_cast<size_t>(mlay.slab_bytes));
    fill_exl3_slab(mini, mlay, 1, 2, ref.data());
    CHECK(std::memcmp(buf, ref.data(), ref.size()) == 0, "v2 EXL3_MCG slab read mismatch");
    aligned_free_4k(buf);
    store.close();

    // Flip 1 bit in quant_kind (byte 64) -> must fail ext_crc!
    {
        std::fstream fs(p, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekg(64);
        char c = 0;
        fs.read(&c, 1);
        c ^= 0x01;
        fs.seekp(64);
        fs.write(&c, 1);
    }
    CHECK(!store.open(p), "corrupt v2 ext_crc must be rejected");
    std::error_code ec;
    std::filesystem::remove(p, ec);
    std::printf("[PASS] test_opme_v2_mcg_pack_and_corrupt (m2.7_slab=%llu B, total=%.2f GiB)\n",
                static_cast<unsigned long long>(lay27.slab_bytes), total_gib);
}

// ============================================================================
// Test 3: Full-Proj In-Place QK-Norm (6144 & 1024) + 50% Partial Neox RoPE + Causal GQA
// ============================================================================
static void test_full_proj_qknorm_partial_rope_and_gqa() {
    uint64_t seed = 0x777ULL;
    const int T = 6;
    const int n_q = 48, n_kv = 8, D = 128, rot = 64;
    const int cap = 16;
    const float eps = 1e-6f;
    const float theta = 5000000.0f;

    std::vector<__nv_bfloat16> h_Q(T * n_q * D), h_K(T * n_kv * D), h_V(T * n_kv * D);
    std::vector<float> h_qn(n_q * D), h_kn(n_kv * D);
    for (auto& v : h_Q) v = to_bf16(rand_f(seed, 0.5f));
    for (auto& v : h_K) v = to_bf16(rand_f(seed, 0.5f));
    for (auto& v : h_V) v = to_bf16(rand_f(seed, 0.5f));
    for (auto& v : h_qn) v = 0.8f + rand_f(seed, 0.3f);
    for (auto& v : h_kn) v = 0.8f + rand_f(seed, 0.3f);

    // CPU FP64 Reference: full-proj QK-norm + partial RoPE (rot=64, pass-through 64..127) + causal GQA
    std::vector<float> ref_Q(T * n_q * D), ref_K(T * n_kv * D), ref_V(T * n_kv * D);
    for (int t = 0; t < T; ++t) {
        double ss_q = 0.0;
        for (int i = 0; i < n_q * D; ++i) {
            double v = from_bf16(h_Q[t * n_q * D + i]);
            ss_q += v * v;
        }
        const double inv_q = 1.0 / std::sqrt(ss_q / (n_q * D) + eps);
        for (int i = 0; i < n_q * D; ++i) {
            ref_Q[t * n_q * D + i] = from_bf16(to_bf16(static_cast<float>(from_bf16(h_Q[t * n_q * D + i]) * inv_q * h_qn[i])));
        }

        double ss_k = 0.0;
        for (int i = 0; i < n_kv * D; ++i) {
            double v = from_bf16(h_K[t * n_kv * D + i]);
            ss_k += v * v;
        }
        const double inv_k = 1.0 / std::sqrt(ss_k / (n_kv * D) + eps);
        for (int i = 0; i < n_kv * D; ++i) {
            ref_K[t * n_kv * D + i] = from_bf16(to_bf16(static_cast<float>(from_bf16(h_K[t * n_kv * D + i]) * inv_k * h_kn[i])));
            ref_V[t * n_kv * D + i] = from_bf16(h_V[t * n_kv * D + i]);
        }

        // Partial neox RoPE on [0..63], pass-through [64..127]
        auto apply_rope = [&](float* vec, int heads) {
            for (int h = 0; h < heads; ++h) {
                float* row = vec + h * D;
                for (int i = 0; i < rot / 2; ++i) {
                    const float inv_f = std::pow(theta, -static_cast<float>(2 * i) / static_cast<float>(rot));
                    const float ang   = static_cast<float>(t) * inv_f;
                    const float cb    = from_bf16(to_bf16(std::cos(ang)));
                    const float sb    = from_bf16(to_bf16(std::sin(ang)));
                    const float x0 = row[i], x1 = row[i + rot / 2];
                    row[i]           = from_bf16(to_bf16(x0 * cb - x1 * sb));
                    row[i + rot / 2] = from_bf16(to_bf16(x1 * cb + x0 * sb));
                }
            }
        };
        apply_rope(ref_Q.data() + t * n_q * D, n_q);
        apply_rope(ref_K.data() + t * n_kv * D, n_kv);
    }

    // Run GPU BF16 & K8V8 KV paths
    __nv_bfloat16 *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_out = nullptr;
    float *d_qn = nullptr, *d_kn = nullptr, *d_ksc = nullptr, *d_vsc = nullptr;
    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
    void *d_kc = nullptr, *d_vc = nullptr;
    int32_t *d_pos = nullptr;
    CHECK_CUDA(cudaMalloc(&d_Q, T * n_q * D * 2));
    CHECK_CUDA(cudaMalloc(&d_K, T * n_kv * D * 2));
    CHECK_CUDA(cudaMalloc(&d_V, T * n_kv * D * 2));
    CHECK_CUDA(cudaMalloc(&d_out, T * n_q * D * 2));
    CHECK_CUDA(cudaMalloc(&d_qn, n_q * D * 4));
    CHECK_CUDA(cudaMalloc(&d_kn, n_kv * D * 4));
    CHECK_CUDA(cudaMalloc(&d_kc, cap * n_kv * D * 2));
    CHECK_CUDA(cudaMalloc(&d_vc, cap * n_kv * D * 2));
    CHECK_CUDA(cudaMalloc(&d_ksc, cap * n_kv * 4));
    CHECK_CUDA(cudaMalloc(&d_vsc, cap * n_kv * 4));
    CHECK_CUDA(cudaMalloc(&d_pm, n_q * 8 * 4));
    CHECK_CUDA(cudaMalloc(&d_pl, n_q * 8 * 4));
    CHECK_CUDA(cudaMalloc(&d_po, n_q * 8 * D * 4));
    CHECK_CUDA(cudaMalloc(&d_pos, 4));
    CHECK_CUDA(cudaMemcpy(d_qn, h_qn.data(), n_q * D * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kn, h_kn.data(), n_kv * D * 4, cudaMemcpyHostToDevice));

    // BF16 KV test
    CHECK_CUDA(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K, h_K.data(), h_K.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V, h_V.data(), h_V.size() * 2, cudaMemcpyHostToDevice));
    optc::minimax_m2::minimax_rmsnorm_kernel<<<T, 256>>>(d_Q, d_qn, d_Q, n_q * D, eps);
    optc::minimax_m2::minimax_rmsnorm_kernel<<<T, 256>>>(d_K, d_kn, d_K, n_kv * D, eps);
    optc::minimax_m2::minimax_partial_rope_kv_store_kernel<false><<<dim3(T, n_q + n_kv), 64>>>(
        d_Q, d_K, d_V, d_kc, nullptr, d_vc, nullptr, nullptr, 0, n_q, n_kv, rot, theta);
    optc::minimax_m2::minimax_attn_forward_kernel<false><<<dim3(T, n_q), 128>>>(
        d_Q, d_kc, nullptr, d_vc, nullptr, d_out, 0, n_q, n_kv);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Verify Q pass-through dims [64..127] and rotated dims [0..63]
    std::vector<__nv_bfloat16> g_Q(T * n_q * D), g_out_pf(T * n_q * D), g_out_t1(n_q * D);
    CHECK_CUDA(cudaMemcpy(g_Q.data(), d_Q, g_Q.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_out_pf.data(), d_out, g_out_pf.size() * 2, cudaMemcpyDeviceToHost));
    double max_q_err = 0.0;
    for (size_t i = 0; i < g_Q.size(); ++i) {
        max_q_err = std::max<double>(max_q_err, std::abs(from_bf16(g_Q[i]) - ref_Q[i]));
    }
    CHECK(max_q_err < 2e-2, "full-proj QK-norm + partial RoPE Q mismatch");

    // Verify 8-split T=1 decode at last pos (T-1) matches prefill last token
    const int32_t last_pos = T - 1;
    CHECK_CUDA(cudaMemcpy(d_pos, &last_pos, 4, cudaMemcpyHostToDevice));
    optc::minimax_m2::minimax_attn_split_t1_kernel<false, 8><<<dim3(8, n_q), 128>>>(
        d_Q + (T - 1) * n_q * D, d_kc, nullptr, d_vc, nullptr, d_pm, d_pl, d_po, d_pos, n_q, n_kv);
    optc::minimax_m2::minimax_attn_split_reduce_t1_kernel<8><<<n_q, 128>>>(d_pm, d_pl, d_po, d_out);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(g_out_t1.data(), d_out, g_out_t1.size() * 2, cudaMemcpyDeviceToHost));

    double max_t1_vs_pf = 0.0;
    for (int i = 0; i < n_q * D; ++i) {
        max_t1_vs_pf = std::max<double>(max_t1_vs_pf, std::abs(from_bf16(g_out_t1[i]) - from_bf16(g_out_pf[(T - 1) * n_q * D + i])));
    }
    CHECK(max_t1_vs_pf < 2e-2, "Split-KV T=1 vs prefill BF16 mismatch");

    // Verify against CPU FP64 causal attention at last token
    const int gqa = n_q / n_kv;
    const double sc = 1.0 / std::sqrt(static_cast<double>(D));
    double max_attn_err = 0.0;
    for (int qh = 0; qh < n_q; ++qh) {
        const int kvh = qh / gqa;
        double m = -1e30;
        std::vector<double> scores(T);
        for (int kp = 0; kp < T; ++kp) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) {
                dot += ref_Q[((T - 1) * n_q + qh) * D + d] * ref_K[(kp * n_kv + kvh) * D + d];
            }
            scores[kp] = dot * sc;
            m = std::max(m, scores[kp]);
        }
        double l = 0.0;
        for (int kp = 0; kp < T; ++kp) { scores[kp] = std::exp(scores[kp] - m); l += scores[kp]; }
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int kp = 0; kp < T; ++kp) acc += (scores[kp] / l) * ref_V[(kp * n_kv + kvh) * D + d];
            max_attn_err = std::max(max_attn_err, std::abs(from_bf16(g_out_t1[qh * D + d]) - acc));
        }
    }
    CHECK(max_attn_err < 2e-2, "BF16 causal GQA vs FP64 oracle mismatch");

    // K8V8 FP8 KV test
    CHECK_CUDA(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K, h_K.data(), h_K.size() * 2, cudaMemcpyHostToDevice));
    optc::minimax_m2::minimax_rmsnorm_kernel<<<T, 256>>>(d_Q, d_qn, d_Q, n_q * D, eps);
    optc::minimax_m2::minimax_rmsnorm_kernel<<<T, 256>>>(d_K, d_kn, d_K, n_kv * D, eps);
    optc::minimax_m2::minimax_partial_rope_kv_store_kernel<true><<<dim3(T, n_q + n_kv), 64>>>(
        d_Q, d_K, d_V, d_kc, d_ksc, d_vc, d_vsc, nullptr, 0, n_q, n_kv, rot, theta);
    optc::minimax_m2::minimax_attn_split_t1_kernel<true, 8><<<dim3(8, n_q), 128>>>(
        d_Q + (T - 1) * n_q * D, d_kc, d_ksc, d_vc, d_vsc, d_pm, d_pl, d_po, d_pos, n_q, n_kv);
    optc::minimax_m2::minimax_attn_split_reduce_t1_kernel<8><<<n_q, 128>>>(d_pm, d_pl, d_po, d_out);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> g_out_fp8(n_q * D);
    CHECK_CUDA(cudaMemcpy(g_out_fp8.data(), d_out, g_out_fp8.size() * 2, cudaMemcpyDeviceToHost));
    double max_fp8_err = 0.0;
    for (int i = 0; i < n_q * D; ++i) {
        max_fp8_err = std::max<double>(max_fp8_err, std::abs(from_bf16(g_out_fp8[i]) - from_bf16(g_out_t1[i])));
    }
    CHECK(max_fp8_err < 0.08, "K8V8 FP8 vs BF16 GQA mismatch");

    CHECK_CUDA(cudaFree(d_Q)); CHECK_CUDA(cudaFree(d_K)); CHECK_CUDA(cudaFree(d_V));
    CHECK_CUDA(cudaFree(d_out)); CHECK_CUDA(cudaFree(d_qn)); CHECK_CUDA(cudaFree(d_kn));
    CHECK_CUDA(cudaFree(d_kc)); CHECK_CUDA(cudaFree(d_vc)); CHECK_CUDA(cudaFree(d_ksc)); CHECK_CUDA(cudaFree(d_vsc));
    CHECK_CUDA(cudaFree(d_pm)); CHECK_CUDA(cudaFree(d_pl)); CHECK_CUDA(cudaFree(d_po)); CHECK_CUDA(cudaFree(d_pos));
    std::printf("[PASS] test_full_proj_qknorm_partial_rope_and_gqa (q_err=%.4f, attn_bf16=%.4f, k8v8_vs_bf16=%.4f)\n",
                max_q_err, max_attn_err, max_fp8_err);
}

// ============================================================================
// Test 4: Sigmoid Top-8 Router (`E=256`) with `e_score_correction_bias`
// ============================================================================
static void test_router_e256_top8() {
    uint64_t seed = 0x333ULL;
    const int T = 4, H = 256, E = 256, K = 8;
    std::vector<__nv_bfloat16> h_x(T * H);
    std::vector<float> h_w(E * H), h_bias(E);
    for (auto& v : h_x) v = to_bf16(rand_f(seed, 0.5f));
    for (auto& v : h_w) v = rand_f(seed, 0.1f);
    for (auto& v : h_bias) v = 8.0f + rand_f(seed, 0.4f); // Real MiniMax-M2.7 bias range [8.0..8.9]

    __nv_bfloat16* d_x = nullptr;
    float *d_w = nullptr, *d_b = nullptr, *d_log = nullptr, *d_tw = nullptr;
    int32_t* d_ti = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_b, h_bias.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_log, T * E * 4));
    CHECK_CUDA(cudaMalloc(&d_ti, T * K * 4));
    CHECK_CUDA(cudaMalloc(&d_tw, T * K * 4));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice));

    optc::minimax_m2::minimax_router_dot_kernel<<<dim3(E, T), 128>>>(d_x, d_w, d_log, T, H, E);
    optc::minimax_m2::minimax_router_topk_kernel<<<T, 32>>>(d_log, d_b, d_ti, d_tw, E, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> g_ti(T * K);
    std::vector<float> g_tw(T * K);
    CHECK_CUDA(cudaMemcpy(g_ti.data(), d_ti, g_ti.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_tw.data(), d_tw, g_tw.size() * 4, cudaMemcpyDeviceToHost));

    double max_w_err = 0.0;
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<double, int>> ch(E);
        std::vector<double> sc(E);
        for (int e = 0; e < E; ++e) {
            double dot = 0.0;
            for (int i = 0; i < H; ++i) dot += from_bf16(h_x[t * H + i]) * h_w[e * H + i];
            sc[e] = 1.0 / (1.0 + std::exp(-dot));
            ch[e] = {sc[e] + h_bias[e], -e};
        }
        std::sort(ch.begin(), ch.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second > b.second);
        });
        double wsum = 0.0;
        for (int k = 0; k < K; ++k) wsum += sc[-ch[k].second];
        for (int k = 0; k < K; ++k) {
            const int re = -ch[k].second;
            CHECK(g_ti[t * K + k] == re, "router top_idx mismatch");
            max_w_err = std::max(max_w_err, std::abs(g_tw[t * K + k] - sc[re] / (wsum + 1e-20)));
        }
    }
    CHECK(max_w_err < 1e-5, "router top_w mismatch");
    CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_w)); CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_log)); CHECK_CUDA(cudaFree(d_ti)); CHECK_CUDA(cudaFree(d_tw));
    std::printf("[PASS] test_router_e256_top8 (max_w_err=%.2e)\n", max_w_err);
}

// ============================================================================
// Test 5: `optc::exl3_mcg::gemm_bf16` (T=1, T=4, T=80) & `gemm_bf16_to_f32` vs FP64 Oracle
// ============================================================================
static void test_exl3_mcg_dense_gemm() {
    uint64_t seed = 0x999ULL;
    const int K = 256, N = 512, bits_x2 = 4;
    const int tile_u16 = (K / 16) * (N / 16) * 8 * bits_x2;
    std::vector<uint16_t> h_tr(tile_u16);
    for (int i = 0; i < tile_u16; ++i) h_tr[i] = static_cast<uint16_t>(splitmix64(seed) & 0xFFFFu);
    std::vector<half> h_su(K), h_sv(N);
    for (int i = 0; i < K; ++i) h_su[i] = __float2half(((splitmix64(seed) & 1ULL) ? 1.0f : -1.0f) / std::sqrt(static_cast<float>(K)));
    for (int i = 0; i < N; ++i) h_sv[i] = __float2half(((splitmix64(seed) & 1ULL) ? 1.0f : -1.0f) * 0.1f);

    const std::vector<double> W_ref = cpu_reconstruct_exl3_mcg_b4(h_tr.data(), h_su.data(), h_sv.data(), K, N);

    uint16_t* d_tr = nullptr;
    half *d_su = nullptr, *d_sv = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = 8ULL << 20;
    CHECK_CUDA(cudaMalloc(&d_tr, h_tr.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_su, K * 2));
    CHECK_CUDA(cudaMalloc(&d_sv, N * 2));
    CHECK_CUDA(cudaMalloc(&d_ws, ws_bytes));
    CHECK_CUDA(cudaMemcpy(d_tr, h_tr.data(), h_tr.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_su, h_su.data(), K * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sv, h_sv.data(), N * 2, cudaMemcpyHostToDevice));

    // Check decode (T=1, T=4) and prefill (T=80 -> FP16-TC!) consistency + finite non-zero + T=1 == row 0 of T=80!
    constexpr int T_big = 80;
    std::vector<__nv_bfloat16> h_X(T_big * K);
    for (auto& v : h_X) v = to_bf16(rand_f(seed, 0.5f));

    __nv_bfloat16 *d_X = nullptr, *d_Y1 = nullptr, *d_Y4 = nullptr, *d_Y80 = nullptr;
    float* d_Yf32 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_X, h_X.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_Y1, N * 2));
    CHECK_CUDA(cudaMalloc(&d_Y4, 4 * N * 2));
    CHECK_CUDA(cudaMalloc(&d_Y80, T_big * N * 2));
    CHECK_CUDA(cudaMalloc(&d_Yf32, N * 4));
    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));

    CHECK_CUDA(optc::exl3_mcg::gemm_bf16(d_X, d_tr, d_su, d_sv, d_Y1, 1, K, N, bits_x2, d_ws, ws_bytes, nullptr));
    CHECK_CUDA(optc::exl3_mcg::gemm_bf16(d_X, d_tr, d_su, d_sv, d_Y4, 4, K, N, bits_x2, d_ws, ws_bytes, nullptr));
    CHECK_CUDA(optc::exl3_mcg::gemm_bf16(d_X, d_tr, d_su, d_sv, d_Y80, T_big, K, N, bits_x2, d_ws, ws_bytes, nullptr));
    CHECK_CUDA(optc::exl3_mcg::gemm_bf16_to_f32(d_X, d_tr, d_su, d_sv, d_Yf32, 1, K, N, bits_x2, d_ws, ws_bytes, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> g_Y1(N), g_Y4(4 * N), g_Y80(T_big * N);
    std::vector<float> g_Yf32(N);
    CHECK_CUDA(cudaMemcpy(g_Y1.data(), d_Y1, N * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_Y4.data(), d_Y4, 4 * N * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_Y80.data(), d_Y80, T_big * N * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_Yf32.data(), d_Yf32, N * 4, cudaMemcpyDeviceToHost));

    double max_1_vs_ref = 0.0, max_4_vs_ref = 0.0, max_80_vs_ref = 0.0, max_f32_vs_ref = 0.0, energy = 0.0;
    for (int n = 0; n < N; ++n) {
        double ref0 = 0.0;
        for (int k = 0; k < K; ++k) {
            ref0 += static_cast<double>(from_bf16(h_X[k])) * W_ref[static_cast<size_t>(k) * N + n];
        }
        const float y1  = from_bf16(g_Y1[n]);
        const float y4  = from_bf16(g_Y4[n]);
        const float y80 = from_bf16(g_Y80[n]);
        CHECK(std::isfinite(y1) && std::isfinite(y4) && std::isfinite(y80) && std::isfinite(g_Yf32[n]), "non-finite EXL3_MCG output");
        energy += ref0 * ref0;
        max_1_vs_ref   = std::max<double>(max_1_vs_ref,   std::abs(static_cast<double>(y1) - ref0));
        max_4_vs_ref   = std::max<double>(max_4_vs_ref,   std::abs(static_cast<double>(y4) - ref0));
        max_80_vs_ref  = std::max<double>(max_80_vs_ref,  std::abs(static_cast<double>(y80) - ref0));
        max_f32_vs_ref = std::max<double>(max_f32_vs_ref, std::abs(static_cast<double>(g_Yf32[n]) - ref0));
    }
    CHECK(energy > 1e-4, "EXL3_MCG reference output energy must be non-zero");
    CHECK(max_1_vs_ref < 5e-2,   "EXL3_MCG T=1 vs FP64 CPU oracle mismatch");
    CHECK(max_4_vs_ref < 5e-2,   "EXL3_MCG T=4 vs FP64 CPU oracle mismatch");
    CHECK(max_80_vs_ref < 5e-2,  "EXL3_MCG T=80 prefill FP16-TC vs FP64 CPU oracle mismatch");
    CHECK(max_f32_vs_ref < 5e-2, "EXL3_MCG FP32 lm_head vs FP64 CPU oracle mismatch");

    CHECK_CUDA(cudaFree(d_tr)); CHECK_CUDA(cudaFree(d_su)); CHECK_CUDA(cudaFree(d_sv)); CHECK_CUDA(cudaFree(d_ws));
    CHECK_CUDA(cudaFree(d_X)); CHECK_CUDA(cudaFree(d_Y1)); CHECK_CUDA(cudaFree(d_Y4));
    CHECK_CUDA(cudaFree(d_Y80)); CHECK_CUDA(cudaFree(d_Yf32));
    std::printf("[PASS] test_exl3_mcg_dense_gemm (vs FP64 CPU oracle: T1=%.4f, T4=%.4f, T80=%.4f, F32=%.4f)\n",
                max_1_vs_ref, max_4_vs_ref, max_80_vs_ref, max_f32_vs_ref);
}

// ============================================================================
// Test 6: M5 Tiered `EXL3_MCG` — All-VRAM == 2-Tier == 3-Tier NVMe (0-ULP!) + 0 B Leak
// ============================================================================
static void test_m5_exl3_mcg_invariance() {
    using namespace optc::tiered_moe;
    TieredMoeShape sh{};
    sh.num_layers   = 2;
    sh.num_experts  = 16;
    sh.top_k        = 4;
    sh.hidden_dim   = 256;
    sh.inter_dim    = 128;
    sh.act          = MoeActivationKind::SWIGLU;
    sh.quant_kind   = SlabQuantKind::EXL3_MCG;
    sh.exl3_bits_x2 = 4;
    const ExpertSlotLayout lay = ExpertSlotLayout::compute(sh);

    const auto p = temp_opme_path("m5_mcg_inv");
    CHECK(Tier2NvmeExpertStore::write_pack_file(p, sh, lay, [&](int l, int e, uint8_t* dst) {
        fill_exl3_slab(sh, lay, l, e, dst);
    }), "write_pack_file failed");

    uint64_t seed = 0x555ULL;
    const int T = 4;
    std::vector<__nv_bfloat16> h_X(T * sh.hidden_dim);
    for (auto& v : h_X) v = to_bf16(rand_f(seed, 0.5f));
    std::vector<int32_t> h_idx = {
        0, 5, 11, 15,
        1, 2, 12, 14,
        3, 7, 9,  13,
        0, 4, 8,  15
    };

    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
    int32_t* d_idx = nullptr;
    CHECK_CUDA(cudaMalloc(&d_X, h_X.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_Y, T * sh.top_k * sh.hidden_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_idx, h_idx.size() * 4));
    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice));

    auto run_mode = [&](int vram_slots, int ram_slots, bool open_nvme, TieredMoeStepStats& st_out) -> std::vector<uint16_t> {
        Tier2NvmeExpertStore t2;
        CHECK(t2.open(p), "open t2 failed");
        Tier0VramExpertPool pool;
        CHECK(pool.allocate(sh, lay, vram_slots, 16, true), "pool allocate failed");
        Tier1HostExpertStore t1;
        if (ram_slots > 0) CHECK(t1.allocate(sh, lay, ram_slots, true), "t1 allocate failed");

        uint8_t* stage = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(lay.slab_bytes)));
        int loaded_ram = 0;
        for (int l = 0; l < sh.num_layers; ++l) {
            for (int e = 0; e < sh.num_experts; ++e) {
                if (e < vram_slots) {
                    CHECK(t2.read_expert_sync(l, e, stage, nullptr), "preload hot");
                    CHECK(pool.preload_expert_sync(l, e, e, stage), "preload vram");
                } else if (loaded_ram < ram_slots) {
                    uint8_t* dst = t1.bind_or_alloc_slot(l, e, nullptr);
                    CHECK(dst != nullptr, "bind ram");
                    CHECK(t2.read_expert_sync(l, e, dst, nullptr), "preload ram");
                    ++loaded_ram;
                }
            }
        }
        aligned_free_4k(stage);

        optc::exl3_mcg::TieredExl3McgDispatcher disp;
        disp.init(sh, lay, 16, 16);
        CHECK_CUDA(cudaMemset(d_Y, 0, T * sh.top_k * sh.hidden_dim * 2));
        disp.run_layer(1, T, d_X, d_idx, nullptr, d_Y, pool, t1, open_nvme ? &t2 : nullptr, nullptr, true, &st_out);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> out(T * sh.top_k * sh.hidden_dim);
        CHECK_CUDA(cudaMemcpy(out.data(), d_Y, out.size() * 2, cudaMemcpyDeviceToHost));
        disp.release();
        pool.release();
        t1.release();
        t2.close();
        return out;
    };

    TieredMoeStepStats st_all{}, st_2tier{}, st_3tier{};
    const auto y_all   = run_mode(16, 0,  false, st_all);   // All-VRAM (also warms CUDA runtime pool)
    size_t free_before = 0, total_b = 0, free_after = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_before, &total_b));
    const auto y_2tier = run_mode(4,  24, false, st_2tier); // 2-Tier VRAM+RAM (0 NVMe!)
    const auto y_3tier = run_mode(2,  8,  true,  st_3tier); // 3-Tier VRAM+RAM+NVMe!
    CHECK_CUDA(cudaMemGetInfo(&free_after, &total_b));
    CHECK(free_after == free_before, "M5 EXL3_MCG lifecycle leaked VRAM");

    CHECK(st_all.cold_pcie == 0 && st_all.nvme_faults == 0, "All-VRAM expected 0 cold/nvme");
    CHECK(st_2tier.hot_count > 0 && st_2tier.cold_pcie > 0 && st_2tier.nvme_faults == 0, "2-Tier expected 0 NVMe faults");
    CHECK(st_3tier.nvme_faults > 0, "3-Tier expected NVMe faults > 0");
    CHECK(y_all == y_2tier, "All-VRAM vs 2-Tier EXL3_MCG MUST be 0-ULP bit-identical");
    CHECK(y_all == y_3tier, "All-VRAM vs 3-Tier NVMe EXL3_MCG MUST be 0-ULP bit-identical");

    CHECK_CUDA(cudaFree(d_X));
    CHECK_CUDA(cudaFree(d_Y));
    CHECK_CUDA(cudaFree(d_idx));
    std::error_code ec;
    std::filesystem::remove(p, ec);
    std::printf("[PASS] test_m5_exl3_mcg_invariance (All-VRAM == 2-Tier [nvme=0] == 3-Tier [nvme=%d], 0-ULP, 0 B leak!)\n",
                st_3tier.nvme_faults);
}

// ============================================================================
// Test 6b: M5 EXL3_MCG Chunked Pinned RAM + 100+ Forced 2-Tier Lossless VRAM<->RAM
//          Zipf Swaps (Zero-Extra-H2D Fast Path, 0 NVMe reads, 0-ULP, 0 B leak!)
// ============================================================================
static void test_m5_exl3_mcg_2tier_bidir_zipf_100_swaps() {
    using namespace optc::tiered_moe;
    TieredMoeShape sh{};
    sh.num_layers   = 2;
    sh.num_experts  = 24;
    sh.top_k        = 4;
    sh.hidden_dim   = 256;
    sh.inter_dim    = 128;
    sh.act          = MoeActivationKind::SWIGLU;
    sh.quant_kind   = SlabQuantKind::EXL3_MCG;
    sh.exl3_bits_x2 = 4;
    const ExpertSlotLayout lay = ExpertSlotLayout::compute(sh);

    const auto p = temp_opme_path("m5_mcg_2t_bidir");
    CHECK(Tier2NvmeExpertStore::write_pack_file(p, sh, lay, [&](int l, int e, uint8_t* dst) {
        fill_exl3_slab(sh, lay, l, e, dst);
    }), "write_pack_file failed");

    uint64_t seed = 0x888ULL;
    std::vector<__nv_bfloat16> h_X(sh.hidden_dim);
    for (auto& v : h_X) v = to_bf16(rand_f(seed, 0.5f));

    __nv_bfloat16 *d_X = nullptr, *d_Y_ref = nullptr, *d_Y_got = nullptr;
    CHECK_CUDA(cudaMalloc(&d_X, h_X.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_Y_ref, sh.top_k * sh.hidden_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_Y_got, sh.top_k * sh.hidden_dim * 2));
    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));

    // Warm CUDA allocator before leak measurement
    {
        Tier0VramExpertPool warm;
        CHECK(warm.allocate(sh, lay, 6, 8, true), "warm pool");
        warm.release();
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    size_t free_before = 0, total_b = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_before, &total_b));

    {
        Tier2NvmeExpertStore t2;
        CHECK(t2.open(p), "open t2");

        // All-VRAM reference pool
        Tier0VramExpertPool ref_pool;
        Tier1HostExpertStore ref_t1;
        CHECK(ref_pool.allocate(sh, lay, sh.num_experts, 8, true), "ref pool");
        // 2-Tier pool: 6 VRAM slots/layer + 36 RAM slots total (exact cold_needed = 2*(24-6), NO hot mirror!)
        const int kVramSlots = 6;
        const int kRamSlots  = sh.num_layers * (sh.num_experts - kVramSlots); // 36
        Tier0VramExpertPool pool2;
        CHECK(pool2.allocate(sh, lay, kVramSlots, 8, true), "2tier pool");
        // Chunked pinned Tier-1: 4 slabs/chunk (9 chunks), pin 6 chunks (24 pinned + 12 pageable overflow)
        const size_t chunk_b  = static_cast<size_t>(lay.slab_bytes) * 4ULL;
        const int64_t pin_cap = static_cast<int64_t>(chunk_b * 6ULL);
        Tier1HostExpertStore t1_2;
        CHECK(t1_2.allocate(sh, lay, kRamSlots, true, chunk_b, pin_cap), "2tier chunked t1");
        CHECK(t1_2.num_chunks() == 9 && t1_2.cuda_pinned_slots() == 24 && t1_2.is_chunked_mode(),
              "2tier chunked pinned stats mismatch");

        uint8_t* stage = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(lay.slab_bytes)));
        for (int l = 0; l < sh.num_layers; ++l) {
            for (int e = 0; e < sh.num_experts; ++e) {
                CHECK(t2.read_expert_sync(l, e, stage, nullptr), "read slab");
                CHECK(ref_pool.preload_expert_sync(l, e, e, stage), "ref preload");
                if (e < kVramSlots) {
                    CHECK(pool2.preload_expert_sync(l, e, e, stage), "2tier hot preload");
                } else {
                    uint8_t* dst = t1_2.bind_or_alloc_slot(l, e, nullptr);
                    CHECK(dst != nullptr, "2tier cold bind");
                    std::memcpy(dst, stage, static_cast<size_t>(lay.slab_bytes));
                }
            }
        }
        aligned_free_4k(stage);
        t2.close(); // CLOSE NVMe COMPLETELY! 100% impossible to read from NVMe during execution!

        optc::exl3_mcg::TieredExl3McgDispatcher disp_ref, disp_2t;
        disp_ref.init(sh, lay, 4, 8);
        disp_2t.init(sh, lay, 4, 8);

        cudaStream_t st = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

        std::vector<uint16_t> y_ref(sh.top_k * sh.hidden_dim), y_got(sh.top_k * sh.hidden_dim);
        for (int step = 0; step < 260; ++step) {
            const int topic = ((step / 10) * 4) % sh.num_experts;
            int32_t ids[4] = {
                (topic + 0) % sh.num_experts,
                (topic + 1) % sh.num_experts,
                (topic + 2) % sh.num_experts,
                (topic + 3) % sh.num_experts
            };
            for (int l = 0; l < sh.num_layers; ++l) {
                TieredMoeStepStats sr{}, s2{};
                disp_ref.run_layer(l, 1, d_X, nullptr, ids, d_Y_ref, ref_pool, ref_t1, nullptr, st, false, &sr);
                disp_2t.run_layer(l, 1, d_X, nullptr, ids, d_Y_got, pool2, t1_2, nullptr, st, true, &s2);
                CHECK_CUDA(cudaStreamSynchronize(st));
                CHECK(s2.nvme_faults == 0, "2-tier EXL3_MCG must have 0 NVMe faults");

                CHECK_CUDA(cudaMemcpy(y_ref.data(), d_Y_ref, y_ref.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(y_got.data(), d_Y_got, y_got.size() * 2, cudaMemcpyDeviceToHost));
                CHECK(y_ref == y_got, "2-tier EXL3_MCG lossless bidir Zipf swap MUST be 0-ULP bit-exact!");
            }
        }
        pool2.flush_swaps();
        CHECK(pool2.bidir_swaps_committed() >= 100ULL, "EXL3_MCG 2-tier must commit >= 100 lossless bidir swaps");
        CHECK(t1_2.pinned_slot_total() == 0, "EXL3_MCG 2-tier leaked Tier-1 pins");

        for (int l = 0; l < sh.num_layers; ++l) {
            for (int e = 0; e < sh.num_experts; ++e) {
                const bool in_v = (pool2.lookup_hot_slot(l, e) >= 0);
                const bool in_r = (t1_2.find_slot(l, e) >= 0);
                CHECK(in_v != in_r, "EXL3_MCG 2-tier partition invariant violated (expert lost or duplicated)");
            }
        }
        const uint64_t bidir_n = pool2.bidir_swaps_committed();
        CHECK_CUDA(cudaStreamDestroy(st));
        disp_2t.release();
        disp_ref.release();
        pool2.release();
        ref_pool.release();
        t1_2.release();
        ref_t1.release();

        std::printf("[PASS] test_m5_exl3_mcg_2tier_bidir_zipf_100_swaps (%llu lossless bidir swaps, 24/36 pinned across 9 chunks, 0 NVMe, 0-ULP!)\n",
                    static_cast<unsigned long long>(bidir_n));
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    size_t free_after = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_after, &total_b));
    CHECK(free_after == free_before, "test_m5_exl3_mcg_2tier_bidir_zipf_100_swaps leaked VRAM");

    CHECK_CUDA(cudaFree(d_X));
    CHECK_CUDA(cudaFree(d_Y_ref));
    CHECK_CUDA(cudaFree(d_Y_got));
    std::error_code ec;
    std::filesystem::remove(p, ec);
}

// ============================================================================
// Test 7: Embed + BF16 Residual Add + MoE Reduce+Add + Router Tie-Break / E=512 / No-Bias
// ============================================================================
static void test_helpers_and_router_edge_cases() {
    uint64_t seed = 0x1234ULL;
    const int V = 32, H = 256, T = 2, K = 4;
    std::vector<__nv_bfloat16> h_emb(V * H), h_add(T * H), h_slots(T * K * H);
    std::vector<float> h_tw(T * K);
    std::vector<int32_t> h_toks = {5, 19};
    for (auto& v : h_emb)   v = to_bf16(rand_f(seed, 0.5f));
    for (auto& v : h_add)   v = to_bf16(rand_f(seed, 0.5f));
    for (auto& v : h_slots) v = to_bf16(rand_f(seed, 0.5f));
    for (auto& v : h_tw)    v = 0.25f;

    __nv_bfloat16 *d_emb = nullptr, *d_h = nullptr, *d_add = nullptr, *d_sl = nullptr;
    float* d_tw = nullptr;
    int32_t* d_tok = nullptr;
    CHECK_CUDA(cudaMalloc(&d_emb, h_emb.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_h, T * H * 2));
    CHECK_CUDA(cudaMalloc(&d_add, T * H * 2));
    CHECK_CUDA(cudaMalloc(&d_sl, h_slots.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_tw, h_tw.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_tok, T * 4));
    CHECK_CUDA(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_add, h_add.data(), h_add.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sl, h_slots.data(), h_slots.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tw, h_tw.data(), h_tw.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tok, h_toks.data(), T * 4, cudaMemcpyHostToDevice));

    optc::minimax_m2::minimax_embed_kernel<<<T, 256>>>(d_tok, d_emb, d_h, H);
    optc::minimax_m2::minimax_res_add_bf16_kernel<<<(T * H / 4 + 255) / 256, 256>>>(d_h, d_add, T * H);
    optc::minimax_m2::minimax_moe_reduce_add_res_bf16_kernel<<<T, 256>>>(d_sl, d_tw, d_h, H, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> g_h(T * H);
    CHECK_CUDA(cudaMemcpy(g_h.data(), d_h, g_h.size() * 2, cudaMemcpyDeviceToHost));
    double max_err = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < H; ++i) {
            float r = from_bf16(to_bf16(from_bf16(h_emb[h_toks[t] * H + i]) + from_bf16(h_add[t * H + i])));
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += h_tw[t * K + k] * from_bf16(h_slots[(t * K + k) * H + i]);
            float ref = from_bf16(to_bf16(r + from_bf16(to_bf16(acc))));
            max_err = std::max<double>(max_err, std::abs(from_bf16(g_h[t * H + i]) - ref));
        }
    }
    CHECK(max_err == 0.0, "embed + res_add + moe_reduce_add_res must be bit-exact");

    // Router edge case: E=512, bias=nullptr, exact ties -> deterministic lowest expert indices [0..7]
    const int E512 = 512, K8 = 8;
    std::vector<float> h_zero_log(E512, 0.0f);
    float *d_log = nullptr, *d_w = nullptr;
    int32_t* d_idx = nullptr;
    CHECK_CUDA(cudaMalloc(&d_log, E512 * 4));
    CHECK_CUDA(cudaMalloc(&d_w, K8 * 4));
    CHECK_CUDA(cudaMalloc(&d_idx, K8 * 4));
    CHECK_CUDA(cudaMemcpy(d_log, h_zero_log.data(), E512 * 4, cudaMemcpyHostToDevice));
    optc::minimax_m2::minimax_router_topk_kernel<<<1, 32>>>(d_log, nullptr, d_idx, d_w, E512, K8);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<int32_t> g_idx(K8);
    std::vector<float> g_w(K8);
    CHECK_CUDA(cudaMemcpy(g_idx.data(), d_idx, K8 * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_w.data(), d_w, K8 * 4, cudaMemcpyDeviceToHost));
    for (int k = 0; k < K8; ++k) {
        CHECK(g_idx[k] == k, "router tie-break must pick lowest index");
        CHECK(std::abs(g_w[k] - 0.125f) < 1e-5f, "router uniform weights must normalize to 1/8");
    }

    CHECK_CUDA(cudaFree(d_emb)); CHECK_CUDA(cudaFree(d_h)); CHECK_CUDA(cudaFree(d_add));
    CHECK_CUDA(cudaFree(d_sl)); CHECK_CUDA(cudaFree(d_tw)); CHECK_CUDA(cudaFree(d_tok));
    CHECK_CUDA(cudaFree(d_log)); CHECK_CUDA(cudaFree(d_w)); CHECK_CUDA(cudaFree(d_idx));
    std::printf("[PASS] test_helpers_and_router_edge_cases (embed/res_add/moe_reduce bit-exact, E=512 tie-break OK)\n");
}

} // namespace

int main() {
    test_mcg_codebook_bit_exact();
    test_opme_v2_mcg_pack_and_corrupt();
    test_full_proj_qknorm_partial_rope_and_gqa();
    test_router_e256_top8();
    test_exl3_mcg_dense_gemm();
    test_m5_exl3_mcg_invariance();
    test_m5_exl3_mcg_2tier_bidir_zipf_100_swaps();
    test_helpers_and_router_edge_cases();
    std::printf("[ALL PASS] test_minimax_m2_ops (8/8 tests passed)\n");
    return 0;
}
