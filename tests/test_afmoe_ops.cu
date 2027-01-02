// Phylotic Runner #6 — Arcee AFMoE (`AfmoeForCausalLM`) & M5 Tiered-EXL3 Verification Suite
// (`tests/test_afmoe_ops.cu`)
//
// Proves:
//   1. OPMEv001 v2 EXL3 slab layout (incl. Neo-Lite 206B H=1920/I=1920/E=512), IOCP reads & corrupt CRC rejection
//   2. muP embedding scaling, dual RMSNorm, fused post-norm residual add vs FP64 CPU oracle
//   3. SWA-128 RoPE ring wrap vs Global Full NoPE attention (prefill & 8-split T=1, K8V8 & BF16)
//   4. Sigmoid Top-4 Router at full Neo-Lite E=512 + deterministic lowest-index tie-breaking
//   5. Path A (2-Tier VRAM+RAM EXL3) & 3-Tier (VRAM+RAM+NVMe) strict 0-ULP parity vs All-VRAM (Path B),
//      double-buffered ping-pong cold waves, Zipf async promotion stress, and 0 B VRAM leak
//   6. LDG.128 FP8 LM head (no softcap) vs FP64 CPU oracle.

#include "afmoe_ops.cuh"
#include "afmoe_tiered_moe.cuh"
#include "optc/tiered_moe_cache.hpp"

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
#define AFMOE_GETPID() static_cast<unsigned long>(_getpid())
#else
#include <unistd.h>
#define AFMOE_GETPID() static_cast<unsigned long>(::getpid())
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

static std::filesystem::path temp_opme_path(const char* tag) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t tick = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    std::ostringstream oss;
    oss << "phylotic_afmoe_" << tag << "_p" << AFMOE_GETPID() << "_" << tick << "_" << (++seq) << ".opme";
    return std::filesystem::temp_directory_path() / oss.str();
}

static void fill_exl3_slab(
    const optc::tiered_moe::TieredMoeShape& shape,
    const optc::tiered_moe::ExpertSlotLayout& layout,
    int layer, int expert_id, uint8_t* slab
) {
    std::memset(slab, 0, static_cast<size_t>(layout.slab_bytes));
    uint64_t seed = 0x243f6a8885a308d3ULL ^
                    (static_cast<uint64_t>(layer + 3) * 0x9e3779b97f4a7c15ULL) ^
                    (static_cast<uint64_t>(expert_id + 11) * 0xbf58476d1ce4e5b9ULL);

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
// Test 1: OPMEv001 v2 EXL3 Layout (Neo-Lite Geometry) + Corrupt Header Checks
// ============================================================================
static void test_opme_v2_exl3_pack_and_corrupt() {
    using namespace optc::tiered_moe;

    // Verify exact Neo-Lite-Base 206B geometry slab size at EXL3 2.0 bpw (bits_x2=4)
    TieredMoeShape neo{};
    neo.num_layers   = 36;
    neo.num_experts  = 512;
    neo.top_k        = 4;
    neo.hidden_dim   = 1920;
    neo.inter_dim    = 1920;
    neo.act          = MoeActivationKind::SWIGLU;
    neo.quant_kind   = SlabQuantKind::EXL3_MUL1;
    neo.exl3_bits_x2 = 4;
    CHECK(neo.valid(), "Neo-Lite EXL3 shape should be valid");
    const ExpertSlotLayout neo_lay = ExpertSlotLayout::compute(neo);
    CHECK(neo_lay.slab_bytes == 2789376ULL, "Neo-Lite 2.0bpw EXL3 slab_bytes expected 2,789,376 B");
    CHECK((neo_lay.slab_bytes & 4095ULL) == 0ULL, "slab_bytes must be 4 KiB aligned");

    // Reject unsupported bits_x2 or non-128 dims for EXL3
    TieredMoeShape bad = neo;
    bad.exl3_bits_x2 = 9;
    CHECK(!bad.valid(), "bits_x2=9 must be rejected");
    bad = neo;
    bad.hidden_dim = 1920 - 32;
    CHECK(!bad.valid(), "non-128 hidden_dim must be rejected for EXL3");

    // Write small v2 EXL3 pack and verify IOCP read + corrupt ext_crc rejection
    TieredMoeShape mini_sh{};
    mini_sh.num_layers   = 2;
    mini_sh.num_experts  = 4;
    mini_sh.top_k        = 2;
    mini_sh.hidden_dim   = 256;
    mini_sh.inter_dim    = 256;
    mini_sh.act          = MoeActivationKind::SWIGLU;
    mini_sh.quant_kind   = SlabQuantKind::EXL3_MUL1;
    mini_sh.exl3_bits_x2 = 4;
    const ExpertSlotLayout slay = ExpertSlotLayout::compute(mini_sh);

    const auto p = temp_opme_path("v2_check");
    CHECK(Tier2NvmeExpertStore::write_pack_file(p, mini_sh, slay, [&](int l, int e, uint8_t* dst) {
        fill_exl3_slab(mini_sh, slay, l, e, dst);
    }), "write_pack_file v2 failed");

    Tier2NvmeExpertStore store;
    CHECK(store.open(p), "Tier2 open v2 EXL3 failed");
    CHECK(store.header().version == kOpMePackVersionV2, "expected OPME v2");
    CHECK(store.matches_shape(mini_sh, slay), "matches_shape failed");

    uint8_t* buf = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(slay.slab_bytes)));
    CHECK(buf != nullptr, "aligned_alloc_4k failed");
    CHECK(store.read_expert_sync(1, 3, buf, nullptr), "read_expert_sync failed");
    std::vector<uint8_t> ref(static_cast<size_t>(slay.slab_bytes));
    fill_exl3_slab(mini_sh, slay, 1, 3, ref.data());
    CHECK(std::memcmp(buf, ref.data(), ref.size()) == 0, "v2 slab read mismatch");
    aligned_free_4k(buf);
    store.close();

    // Flip 1 bit in exl3_bits_x2 (byte 68) -> must fail ext_crc!
    {
        std::fstream fs(p, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekg(68);
        char c = 0;
        fs.read(&c, 1);
        c ^= 0x01;
        fs.seekp(68);
        fs.write(&c, 1);
    }
    CHECK(!store.open(p), "corrupt v2 ext_crc must be rejected");
    std::error_code ec;
    std::filesystem::remove(p, ec);
    std::printf("[PASS] test_opme_v2_exl3_pack_and_corrupt (neo_slab=%llu B = %.3f MiB)\n",
                static_cast<unsigned long long>(neo_lay.slab_bytes),
                static_cast<double>(neo_lay.slab_bytes) / (1024.0 * 1024.0));
}

// ============================================================================
// Test 2: muP Embed + RMSNorm + Fused Post-Norm Residual Add vs FP64 Oracle
// ============================================================================
static void test_embed_mup_and_dual_norm() {
    uint64_t seed = 0x101ULL;
    const int V = 32, H = 256, T = 4;
    const float eps = 1e-5f;
    const float scale = std::sqrt(static_cast<float>(H));

    std::vector<__nv_bfloat16> h_emb(V * H), h_sub(T * H);
    std::vector<float> h_nw1(H), h_nw2(H);
    std::vector<int32_t> h_toks = {3, 17, 0, 29};
    for (auto& v : h_emb) v = to_bf16(rand_f(seed, 0.25f));
    for (auto& v : h_sub) v = to_bf16(rand_f(seed, 0.5f));
    for (auto& v : h_nw1) v = 0.8f + rand_f(seed, 0.3f);
    for (auto& v : h_nw2) v = 0.9f + rand_f(seed, 0.3f);

    __nv_bfloat16 *d_emb = nullptr, *d_h = nullptr, *d_n = nullptr, *d_sub = nullptr;
    float *d_nw1 = nullptr, *d_nw2 = nullptr;
    int32_t *d_tok = nullptr;
    CHECK_CUDA(cudaMalloc(&d_emb, h_emb.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_h,   T * H * 2));
    CHECK_CUDA(cudaMalloc(&d_n,   T * H * 2));
    CHECK_CUDA(cudaMalloc(&d_sub, T * H * 2));
    CHECK_CUDA(cudaMalloc(&d_nw1, H * 4));
    CHECK_CUDA(cudaMalloc(&d_nw2, H * 4));
    CHECK_CUDA(cudaMalloc(&d_tok, T * 4));

    CHECK_CUDA(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nw1, h_nw1.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nw2, h_nw2.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tok, h_toks.data(), T * 4, cudaMemcpyHostToDevice));

    optc::afmoe::afmoe_embed_mup_kernel<<<T, 256>>>(d_tok, d_emb, d_h, H, scale);
    optc::afmoe::afmoe_rmsnorm_kernel<<<T, 256>>>(d_h, d_nw1, d_n, H, eps);
    optc::afmoe::afmoe_post_norm_res_add_kernel<<<T, 256>>>(d_sub, d_nw2, d_h, H, eps);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> g_h(T * H), g_n(T * H);
    CHECK_CUDA(cudaMemcpy(g_h.data(), d_h, T * H * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g_n.data(), d_n, T * H * 2, cudaMemcpyDeviceToHost));

    double max_err_n = 0.0, max_err_res = 0.0;
    for (int t = 0; t < T; ++t) {
        std::vector<double> emb_row(H);
        double ss1 = 0.0, ss2 = 0.0;
        for (int i = 0; i < H; ++i) {
            float e = from_bf16(to_bf16(from_bf16(h_emb[h_toks[t] * H + i]) * scale));
            emb_row[i] = e;
            ss1 += static_cast<double>(e) * e;
            double s = from_bf16(h_sub[t * H + i]);
            ss2 += s * s;
        }
        const double inv1 = 1.0 / std::sqrt(ss1 / H + eps);
        const double inv2 = 1.0 / std::sqrt(ss2 / H + eps);
        for (int i = 0; i < H; ++i) {
            const float ref_n = from_bf16(to_bf16(static_cast<float>(emb_row[i] * inv1 * h_nw1[i])));
            const float post  = from_bf16(to_bf16(static_cast<float>(from_bf16(h_sub[t * H + i]) * inv2 * h_nw2[i])));
            const float ref_r = from_bf16(to_bf16(static_cast<float>(emb_row[i]) + post));
            max_err_n   = std::max(max_err_n,   std::fabs(static_cast<double>(from_bf16(g_n[t * H + i]) - ref_n)));
            max_err_res = std::max(max_err_res, std::fabs(static_cast<double>(from_bf16(g_h[t * H + i]) - ref_r)));
        }
    }
    CHECK(max_err_n < 0.05 && max_err_res < 0.05, "embed/rmsnorm/post_norm error too high");

    cudaFree(d_emb); cudaFree(d_h); cudaFree(d_n); cudaFree(d_sub);
    cudaFree(d_nw1); cudaFree(d_nw2); cudaFree(d_tok);
    std::printf("[PASS] test_embed_mup_and_dual_norm (norm_err=%.6f res_err=%.6f)\n", max_err_n, max_err_res);
}

// ============================================================================
// Test 3: Q/K Norm + Conditional RoPE (SWA ring) vs Pure NoPE (Full) Attention
// ============================================================================
static void test_qk_norm_rope_and_attn_swa_vs_full() {
    uint64_t seed = 0x303ULL;
    const int n_q = 4, n_kv = 2, D = 128, swa_win = 8, T = 16;
    const float rope_theta = 10000.0f, eps = 1e-5f;

    auto run_case = [&](bool is_local, bool use_fp8) {
        const int cap = is_local ? (swa_win + T) : 32;
        // For SWA, start at `cap - 4` so positions `[cap-4 .. cap+T-5]` genuinely wrap around `cap`!
        const int pos_offset = is_local ? (cap - 4) : 0;
        std::vector<__nv_bfloat16> hQ(T * n_q * D), hK(T * n_kv * D), hV(T * n_kv * D);
        std::vector<float> hQn(D), hKn(D);
        for (auto& v : hQ) v = to_bf16(rand_f(seed, 0.5f));
        for (auto& v : hK) v = to_bf16(rand_f(seed, 0.5f));
        for (auto& v : hV) v = to_bf16(rand_f(seed, 0.5f));
        for (int d = 0; d < D; ++d) { hQn[d] = 1.0f + rand_f(seed, 0.1f); hKn[d] = 1.0f + rand_f(seed, 0.1f); }

        __nv_bfloat16 *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dOutPf = nullptr, *dOutT1 = nullptr;
        float *dQn = nullptr, *dKn = nullptr, *dKsc = nullptr, *dVsc = nullptr;
        float *dPm = nullptr, *dPl = nullptr, *dPo = nullptr;
        void *dKc = nullptr, *dVc = nullptr;
        int32_t *dPos = nullptr;
        CHECK_CUDA(cudaMalloc(&dQ, hQ.size() * 2));
        CHECK_CUDA(cudaMalloc(&dK, hK.size() * 2));
        CHECK_CUDA(cudaMalloc(&dV, hV.size() * 2));
        CHECK_CUDA(cudaMalloc(&dOutPf, hQ.size() * 2));
        CHECK_CUDA(cudaMalloc(&dOutT1, n_q * D * 2));
        CHECK_CUDA(cudaMalloc(&dQn, D * 4));
        CHECK_CUDA(cudaMalloc(&dKn, D * 4));
        CHECK_CUDA(cudaMalloc(&dKc, cap * n_kv * D * (use_fp8 ? 1 : 2)));
        CHECK_CUDA(cudaMalloc(&dVc, cap * n_kv * D * (use_fp8 ? 1 : 2)));
        if (use_fp8) {
            CHECK_CUDA(cudaMalloc(&dKsc, cap * n_kv * 4));
            CHECK_CUDA(cudaMalloc(&dVsc, cap * n_kv * 4));
        }
        CHECK_CUDA(cudaMalloc(&dPm, n_q * 8 * 4));
        CHECK_CUDA(cudaMalloc(&dPl, n_q * 8 * 4));
        CHECK_CUDA(cudaMalloc(&dPo, n_q * 8 * D * 4));
        CHECK_CUDA(cudaMalloc(&dPos, 4));

        CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dK, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dV, hV.data(), hV.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dQn, hQn.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dKn, hKn.data(), D * 4, cudaMemcpyHostToDevice));

        // Populate positions [pos_offset .. pos_offset + T - 2] via host pos_offset,
        // and the final token [pos_offset + T - 1] via device pointer `dPos` (genuinely wrapping SWA ring!)
        const int32_t last_pos = pos_offset + T - 1;
        CHECK_CUDA(cudaMemcpy(dPos, &last_pos, 4, cudaMemcpyHostToDevice));
        const int T_head = T - 1;
        if (use_fp8) {
            optc::afmoe::afmoe_qk_norm_rope_store_kernel<true><<<dim3(T_head, n_q + n_kv), 64>>>(
                dQ, dK, dV, dQn, dKn, dKc, dKsc, dVc, dVsc, nullptr, pos_offset, n_q, n_kv, cap, is_local, is_local, rope_theta, eps);
            optc::afmoe::afmoe_qk_norm_rope_store_kernel<true><<<dim3(1, n_q + n_kv), 64>>>(
                dQ + static_cast<size_t>(T_head) * n_q * D,
                dK + static_cast<size_t>(T_head) * n_kv * D,
                dV + static_cast<size_t>(T_head) * n_kv * D,
                dQn, dKn, dKc, dKsc, dVc, dVsc, dPos, 0, n_q, n_kv, cap, is_local, is_local, rope_theta, eps);
            optc::afmoe::afmoe_attn_forward_kernel<true><<<dim3(T, n_q), 128>>>(
                dQ, dKc, dKsc, dVc, dVsc, dOutPf, T, pos_offset, n_q, n_kv, cap, is_local ? swa_win : 0, is_local);
        } else {
            optc::afmoe::afmoe_qk_norm_rope_store_kernel<false><<<dim3(T_head, n_q + n_kv), 64>>>(
                dQ, dK, dV, dQn, dKn, dKc, nullptr, dVc, nullptr, nullptr, pos_offset, n_q, n_kv, cap, is_local, is_local, rope_theta, eps);
            optc::afmoe::afmoe_qk_norm_rope_store_kernel<false><<<dim3(1, n_q + n_kv), 64>>>(
                dQ + static_cast<size_t>(T_head) * n_q * D,
                dK + static_cast<size_t>(T_head) * n_kv * D,
                dV + static_cast<size_t>(T_head) * n_kv * D,
                dQn, dKn, dKc, nullptr, dVc, nullptr, dPos, 0, n_q, n_kv, cap, is_local, is_local, rope_theta, eps);
            optc::afmoe::afmoe_attn_forward_kernel<false><<<dim3(T, n_q), 128>>>(
                dQ, dKc, nullptr, dVc, nullptr, dOutPf, T, pos_offset, n_q, n_kv, cap, is_local ? swa_win : 0, is_local);
        }

        // Now run T=1 8-split FlashDecoding at pos = last_pos using the ALREADY-normed Q[T-1]
        const __nv_bfloat16* dQ_last = dQ + static_cast<size_t>(T - 1) * n_q * D;
        if (use_fp8) {
            optc::afmoe::afmoe_attn_split_t1_kernel<true, 8><<<dim3(8, n_q), 128>>>(
                dQ_last, dKc, dKsc, dVc, dVsc, dPm, dPl, dPo, dPos, n_q, n_kv, cap, is_local ? swa_win : 0, is_local);
        } else {
            optc::afmoe::afmoe_attn_split_t1_kernel<false, 8><<<dim3(8, n_q), 128>>>(
                dQ_last, dKc, nullptr, dVc, nullptr, dPm, dPl, dPo, dPos, n_q, n_kv, cap, is_local ? swa_win : 0, is_local);
        }
        optc::afmoe::afmoe_attn_split_reduce_t1_kernel<8><<<n_q, 128>>>(dPm, dPl, dPo, dOutT1);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> gPf(hQ.size()), gT1(n_q * D);
        CHECK_CUDA(cudaMemcpy(gPf.data(), dOutPf, hQ.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gT1.data(), dOutT1, n_q * D * 2, cudaMemcpyDeviceToHost));

        // 1) Split-T1 must match prefill last token
        double max_t1_diff = 0.0;
        for (int i = 0; i < n_q * D; ++i) {
            max_t1_diff = std::max(max_t1_diff, std::fabs(static_cast<double>(
                from_bf16(gT1[i]) - from_bf16(gPf[(T - 1) * n_q * D + i]))));
        }

        // 2) FP64 CPU oracle for pos = T - 1 (validates SWA-8 windowing AND RoPE-only-on-local!)
        auto apply_qk = [&](const __nv_bfloat16* src, const float* nw, int pos, bool rope) {
            std::vector<double> out(D);
            double ss = 0.0;
            for (int d = 0; d < D; ++d) { double v = from_bf16(src[d]); ss += v * v; }
            const double inv = 1.0 / std::sqrt(ss / D + eps);
            std::vector<double> nr(D);
            for (int d = 0; d < D; ++d) nr[d] = from_bf16(to_bf16(static_cast<float>(from_bf16(src[d]) * inv * nw[d])));
            if (!rope) return nr;
            for (int d = 0; d < D / 2; ++d) {
                double inv_f = std::pow(static_cast<double>(rope_theta), -static_cast<double>(2 * d) / D);
                double ang   = static_cast<double>(pos) * inv_f;
                double cb    = from_bf16(to_bf16(static_cast<float>(std::cos(ang))));
                double sb    = from_bf16(to_bf16(static_cast<float>(std::sin(ang))));
                out[d]         = nr[d] * cb - nr[d + D / 2] * sb;
                out[d + D / 2] = nr[d + D / 2] * cb + nr[d] * sb;
            }
            return out;
        };

        const int kv_start = is_local ? (T - swa_win) : 0;
        double max_cpu_diff = 0.0;
        for (int qh = 0; qh < n_q; ++qh) {
            const int kvh = qh / (n_q / n_kv);
            auto qv = apply_qk(&hQ[((T - 1) * n_q + qh) * D], hQn.data(), last_pos, is_local);
            std::vector<double> logits;
            double m = -1e30;
            for (int kp = kv_start; kp < T; ++kp) {
                auto kv = apply_qk(&hK[(kp * n_kv + kvh) * D], hKn.data(), pos_offset + kp, is_local);
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += qv[d] * kv[d];
                dot /= std::sqrt(static_cast<double>(D));
                logits.push_back(dot);
                m = std::max(m, dot);
            }
            double l = 0.0;
            std::vector<double> acc(D, 0.0);
            for (size_t j = 0; j < logits.size(); ++j) {
                const int kp = kv_start + static_cast<int>(j);
                double p = std::exp(logits[j] - m);
                l += p;
                for (int d = 0; d < D; ++d) acc[d] += p * from_bf16(hV[(kp * n_kv + kvh) * D + d]);
            }
            for (int d = 0; d < D; ++d) {
                double ref = acc[d] / l;
                max_cpu_diff = std::max(max_cpu_diff, std::fabs(from_bf16(gT1[qh * D + d]) - ref));
            }
        }
        const double tol = use_fp8 ? 0.04 : 0.01;
        CHECK(max_t1_diff < 0.005, "split-t1 vs prefill mismatch");
        CHECK(max_cpu_diff < tol, "attention vs FP64 CPU oracle mismatch");

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dOutPf); cudaFree(dOutT1);
        cudaFree(dQn); cudaFree(dKn); cudaFree(dKc); cudaFree(dVc);
        if (dKsc) cudaFree(dKsc);
        if (dVsc) cudaFree(dVsc);
        cudaFree(dPm); cudaFree(dPl); cudaFree(dPo); cudaFree(dPos);
        std::printf("[PASS] test_qk_norm_rope_attn (local=%d fp8=%d split_diff=%.6f cpu_diff=%.6f)\n",
                    is_local ? 1 : 0, use_fp8 ? 1 : 0, max_t1_diff, max_cpu_diff);
    };

    run_case(/*is_local=*/true,  /*use_fp8=*/false);
    run_case(/*is_local=*/true,  /*use_fp8=*/true);
    run_case(/*is_local=*/false, /*use_fp8=*/false);
    run_case(/*is_local=*/false, /*use_fp8=*/true);
}

// ============================================================================
// Test 4: Sigmoid Top-4 Router at Full Neo-Lite E=512 + Tie-Breaking
// ============================================================================
static void test_router_topk_512e() {
    uint64_t seed = 0x404ULL;
    const int T = 4, H = 256, E = 512, top_k = 4;
    const float route_scale = 2.448f;

    std::vector<__nv_bfloat16> hX(T * H);
    std::vector<float> hW(E * H), hB(E);
    for (auto& v : hX) v = to_bf16(rand_f(seed, 0.5f));
    for (auto& v : hW) v = rand_f(seed, 0.2f);
    for (auto& v : hB) v = rand_f(seed, 0.1f);
    // Inject an exact tie on token 0 by making row 100 identical to row 5
    std::memcpy(&hW[100 * H], &hW[5 * H], H * sizeof(float));
    hB[100] = hB[5];

    __nv_bfloat16* dX = nullptr;
    float *dW = nullptr, *dB = nullptr, *dLog = nullptr, *dTw = nullptr;
    int32_t *dTi = nullptr;
    CHECK_CUDA(cudaMalloc(&dX, hX.size() * 2));
    CHECK_CUDA(cudaMalloc(&dW, hW.size() * 4));
    CHECK_CUDA(cudaMalloc(&dB, hB.size() * 4));
    CHECK_CUDA(cudaMalloc(&dLog, T * E * 4));
    CHECK_CUDA(cudaMalloc(&dTw, T * top_k * 4));
    CHECK_CUDA(cudaMalloc(&dTi, T * top_k * 4));
    CHECK_CUDA(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dW, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));

    optc::afmoe::afmoe_router_dot_kernel<<<dim3(E, T), 128>>>(dX, dW, dLog, T, H, E);
    optc::afmoe::afmoe_router_topk_kernel<<<T, 32>>>(dLog, dB, dTi, dTw, E, top_k, true, route_scale);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> gTi(T * top_k);
    std::vector<float>   gTw(T * top_k);
    CHECK_CUDA(cudaMemcpy(gTi.data(), dTi, gTi.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gTw.data(), dTw, gTw.size() * 4, cudaMemcpyDeviceToHost));

    double max_w_err = 0.0;
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<double, int>> scored(E);
        std::vector<double> sigs(E);
        for (int e = 0; e < E; ++e) {
            double dot = 0.0;
            for (int k = 0; k < H; ++k) dot += static_cast<double>(from_bf16(hX[t * H + k])) * hW[e * H + k];
            double sc = 1.0 / (1.0 + std::exp(-dot));
            sigs[e] = sc;
            scored[e] = {sc + hB[e], e};
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        double sum = 0.0;
        for (int k = 0; k < top_k; ++k) sum += sigs[scored[k].second];
        for (int k = 0; k < top_k; ++k) {
            CHECK(gTi[t * top_k + k] == scored[k].second, "router top-k index mismatch");
            double ref_w = (sigs[scored[k].second] / (sum + 1e-20)) * route_scale;
            max_w_err = std::max(max_w_err, std::fabs(gTw[t * top_k + k] - ref_w));
        }
    }
    CHECK(max_w_err < 1e-5, "router weight mismatch");

    // NaN robustness: all-NaN logits must still pick `top_k` DISTINCT experts (0..top_k-1)
    std::vector<float> nan_log(E, std::numeric_limits<float>::quiet_NaN());
    CHECK_CUDA(cudaMemcpy(dLog, nan_log.data(), E * 4, cudaMemcpyHostToDevice));
    optc::afmoe::afmoe_router_topk_kernel<<<1, 32>>>(dLog, dB, dTi, dTw, E, top_k, true, route_scale);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<int32_t> nan_ti(top_k);
    CHECK_CUDA(cudaMemcpy(nan_ti.data(), dTi, top_k * 4, cudaMemcpyDeviceToHost));
    for (int k = 0; k < top_k; ++k) {
        CHECK(nan_ti[k] == k, "all-NaN router must pick distinct experts 0..top_k-1");
    }

    cudaFree(dX); cudaFree(dW); cudaFree(dB); cudaFree(dLog); cudaFree(dTw); cudaFree(dTi);
    std::printf("[PASS] test_router_topk_512e (E=512 top_k=4 exact indices, max_w_err=%.8f nan_distinct=OK)\n", max_w_err);
}

// ============================================================================
// Test 5: Path A (2-Tier VRAM+RAM EXL3) & 3-Tier NVMe vs All-VRAM 0-ULP Parity + Zipf Swaps
// ============================================================================
static void test_tiered_exl3_0ulp_parity_and_zipf_swaps() {
    using namespace optc::tiered_moe;
    using namespace optc::afmoe;

    uint64_t seed = 0x505ULL;
    TieredMoeShape shape{};
    shape.num_layers   = 2;
    shape.num_experts  = 16;
    shape.top_k        = 4;
    shape.hidden_dim   = 256;
    shape.inter_dim    = 256;
    shape.act          = MoeActivationKind::SWIGLU;
    shape.quant_kind   = SlabQuantKind::EXL3_MUL1;
    shape.exl3_bits_x2 = 4; // 2.0 bpw EXL3
    const ExpertSlotLayout layout = ExpertSlotLayout::compute(shape);

    const auto pack_path = temp_opme_path("tiered_exl3");
    CHECK(Tier2NvmeExpertStore::write_pack_file(pack_path, shape, layout, [&](int l, int e, uint8_t* dst) {
        fill_exl3_slab(shape, layout, l, e, dst);
    }), "write OPMEv001 v2 failed");

    const int T_dec = 1;
    const int T_pf  = 12; // 12*4 = 48 slots across up to 16 experts -> exercises ping-pong cold batches!
    std::vector<__nv_bfloat16> hX(T_pf * shape.hidden_dim), hShared(T_pf * shape.hidden_dim);
    std::vector<int32_t> hIdx(T_pf * shape.top_k);
    std::vector<float>   hW(T_pf * shape.top_k);
    for (auto& v : hX)      v = to_bf16(rand_f(seed, 0.5f));
    for (auto& v : hShared) v = to_bf16(rand_f(seed, 0.25f));
    for (int t = 0; t < T_pf; ++t) {
        // Distinct 4 experts per token mixing low (hot) and high (cold) expert IDs
        for (int k = 0; k < shape.top_k; ++k) {
            hIdx[t * shape.top_k + k] = (t * 3 + k * 4) % shape.num_experts;
            hW[t * shape.top_k + k]   = 0.25f * 2.448f;
        }
    }

    __nv_bfloat16 *dX = nullptr, *dShared = nullptr, *dSlots = nullptr, *dOut = nullptr;
    float *dW = nullptr;
    CHECK_CUDA(cudaMalloc(&dX,      hX.size() * 2));
    CHECK_CUDA(cudaMalloc(&dShared, hShared.size() * 2));
    CHECK_CUDA(cudaMalloc(&dSlots,  T_pf * shape.top_k * shape.hidden_dim * 2));
    CHECK_CUDA(cudaMalloc(&dOut,    T_pf * shape.hidden_dim * 2));
    CHECK_CUDA(cudaMalloc(&dW,      hW.size() * 4));
    CHECK_CUDA(cudaMemcpy(dX,      hX.data(),      hX.size() * 2,      cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dShared, hShared.data(), hShared.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dW,      hW.data(),      hW.size() * 4,      cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    auto run_config = [&](int vram_slots, int ram_slots, int T, bool do_zipf_stress,
                          TieredMoeStepStats& stats_out) -> std::vector<uint16_t> {
        Tier2NvmeExpertStore tier2;
        CHECK(tier2.open(pack_path), "open tier2");
        Tier0VramExpertPool pool;
        CHECK(pool.allocate(shape, layout, vram_slots, /*cold_scratch=*/8, true), "alloc pool");
        Tier1HostExpertStore tier1;
        CHECK(tier1.allocate(shape, layout, ram_slots, /*use_cuda_pinned=*/true), "alloc tier1");

        const int total_exp = shape.num_layers * shape.num_experts;
        const bool mirror_hot_in_ram = (ram_slots >= total_exp);
        uint8_t* stage = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(layout.slab_bytes)));
        int loaded_t1 = 0;
        for (int l = 0; l < shape.num_layers; ++l) {
            for (int e = 0; e < shape.num_experts; ++e) {
                if (e < vram_slots) {
                    uint8_t* src_buf = stage;
                    if (mirror_hot_in_ram) {
                        int s = -1;
                        src_buf = tier1.bind_or_alloc_slot(l, e, &s);
                        CHECK(src_buf != nullptr, "bind tier1 mirror");
                        ++loaded_t1;
                    }
                    CHECK(tier2.read_expert_sync(l, e, src_buf, nullptr), "preload hot");
                    CHECK(pool.preload_expert_sync(l, e, e, src_buf), "preload vram");
                } else if (loaded_t1 < ram_slots) {
                    int s = -1;
                    uint8_t* dst = tier1.bind_or_alloc_slot(l, e, &s);
                    CHECK(dst != nullptr, "bind tier1");
                    CHECK(tier2.read_expert_sync(l, e, dst, nullptr), "preload ram");
                    ++loaded_t1;
                }
            }
        }
        aligned_free_4k(stage);

        TieredExl3MoeDispatcher disp;
        disp.init(shape, layout, T_pf, /*cold_scratch=*/8);

        if (do_zipf_stress) {
            // Hammer cold experts {10, 11, 12, 13} for 10 rounds -> must trigger async Zipf swaps!
            int32_t zipf_idx[4] = {10, 11, 12, 13};
            uint64_t total_swaps = 0;
            for (int r = 0; r < 10; ++r) {
                TieredMoeStepStats zst{};
                disp.run_layer(1, 1, dX, nullptr, zipf_idx, dSlots, pool, tier1, &tier2, st, true, &zst);
                CHECK_CUDA(cudaStreamSynchronize(st));
                total_swaps += static_cast<uint64_t>(zst.swaps_started);
            }
            pool.flush_swaps();
            CHECK(pool.swaps_committed() > 0 && total_swaps > 0, "Zipf stress should promote cold experts to VRAM");
            CHECK(tier1.pinned_slot_total() == 0, "Tier-1 pins must be 0 after swap flush");
        }

        // Poison outputs with 0xFF before target run!
        CHECK_CUDA(cudaMemsetAsync(dSlots, 0xFF, T * shape.top_k * shape.hidden_dim * 2, st));
        CHECK_CUDA(cudaMemsetAsync(dOut,   0xFF, T * shape.hidden_dim * 2, st));
        // Back-to-back async run_layer calls WITHOUT intermediate host sync (validates persistent ping_used_ + ev_hot_meta_done_!)
        TieredMoeStepStats dummy_st{};
        disp.run_layer(1, T, dX, nullptr, hIdx.data(), dSlots, pool, tier1, &tier2, st, false, &dummy_st);
        CHECK_CUDA(cudaMemsetAsync(dSlots, 0xFF, T * shape.top_k * shape.hidden_dim * 2, st));
        disp.run_layer(1, T, dX, nullptr, hIdx.data(), dSlots, pool, tier1, &tier2, st, false, &stats_out);
        afmoe_moe_slot_reduce_bf16_kernel<<<T, 256, 0, st>>>(dSlots, dW, dShared, dOut, shape.hidden_dim, shape.top_k);
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK(tier1.pinned_slot_total() == 0, "Tier-1 pins leaked after run_layer");

        std::vector<uint16_t> out(static_cast<size_t>(T * shape.hidden_dim));
        CHECK_CUDA(cudaMemcpy(out.data(), dOut, out.size() * 2, cudaMemcpyDeviceToHost));
        return out;
    };

    // Measure VRAM before and after all tiered allocations
    size_t vram_free_before = 0, vram_tot = 0;
    CHECK_CUDA(cudaMemGetInfo(&vram_free_before, &vram_tot));

    // 1) T=1 Decode: Path B (All-VRAM) vs Path A (2-Tier VRAM+RAM, 0 NVMe) vs 3-Tier NVMe + Zipf Swaps!
    TieredMoeStepStats st_all1{}, st_2t1{}, st_3t1{};
    auto y_all1 = run_config(/*vram=*/16, /*ram=*/4,  T_dec, false, st_all1);
    auto y_2t1  = run_config(/*vram=*/6,  /*ram=*/32, T_dec, true,  st_2t1);
    auto y_3t1  = run_config(/*vram=*/4,  /*ram=*/2,  T_dec, false, st_3t1);
    CHECK(st_all1.cold_pcie == 0 && st_all1.nvme_faults == 0, "All-VRAM should have 0 cold misses");
    CHECK(st_2t1.nvme_faults == 0, "Path A 2-Tier must have 0 NVMe faults");
    CHECK(y_all1 == y_2t1, "Path A 2-Tier T=1 must be 0-ULP bit-exact vs All-VRAM!");
    CHECK(y_all1 == y_3t1, "3-Tier NVMe T=1 (ram=2 tight stress) must be 0-ULP bit-exact vs All-VRAM!");

    // 2) T=12 Multi-Wave Ping-Pong Prefill: Path B vs Path A vs 3-Tier NVMe (including ram=2 extreme stress)!
    TieredMoeStepStats st_all12{}, st_2t12{}, st_3t12{};
    auto y_all12 = run_config(/*vram=*/16, /*ram=*/4,  T_pf, false, st_all12);
    auto y_2t12  = run_config(/*vram=*/6,  /*ram=*/32, T_pf, false, st_2t12);
    auto y_3t12  = run_config(/*vram=*/4,  /*ram=*/2,  T_pf, false, st_3t12);
    CHECK(st_2t12.cold_pcie > 4 && st_2t12.nvme_faults == 0, "Path A T=12 must stream multi-wave cold from RAM with 0 NVMe");
    CHECK(st_3t12.nvme_faults > 0, "3-Tier tiny-RAM T=12 must exercise NVMe fault-in");
    CHECK(y_all12 == y_2t12, "Path A 2-Tier T=12 must be 0-ULP bit-exact vs All-VRAM!");
    CHECK(y_all12 == y_3t12, "3-Tier NVMe T=12 (ram=2 tight stress) must be 0-ULP bit-exact vs All-VRAM!");

    // 2b) Lossless 2-Tier Unmirrored (`ram = cold_needed`, `tier2 = nullptr`) Zipf Bidirectional Swaps + Chunked Pin!
    {
        const int kVram2 = 6;
        const int kRam2  = shape.num_layers * (shape.num_experts - kVram2); // 20 exact cold slots, NO mirror!
        Tier2NvmeExpertStore t2_load;
        CHECK(t2_load.open(pack_path), "open t2 for 2tier bidir");
        Tier0VramExpertPool pool2;
        CHECK(pool2.allocate(shape, layout, kVram2, /*cold_scratch=*/8, true), "alloc pool2");
        const size_t chunk_b = static_cast<size_t>(layout.slab_bytes) * 4ULL;
        Tier1HostExpertStore t1_2;
        CHECK(t1_2.allocate(shape, layout, kRam2, /*use_cuda_pinned=*/true, chunk_b, static_cast<int64_t>(chunk_b * 3ULL)),
              "alloc chunked t1_2");
        CHECK(t1_2.num_chunks() == 5 && t1_2.cuda_pinned_slots() == 12 && t1_2.is_chunked_mode(),
              "AFMoE chunked pinned stats mismatch");

        uint8_t* stage = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(layout.slab_bytes)));
        for (int l = 0; l < shape.num_layers; ++l) {
            for (int e = 0; e < shape.num_experts; ++e) {
                CHECK(t2_load.read_expert_sync(l, e, stage, nullptr), "read 2t slab");
                if (e < kVram2) {
                    CHECK(pool2.preload_expert_sync(l, e, e, stage), "preload 2t hot");
                } else {
                    uint8_t* dst = t1_2.bind_or_alloc_slot(l, e, nullptr);
                    CHECK(dst != nullptr, "bind 2t cold");
                    std::memcpy(dst, stage, static_cast<size_t>(layout.slab_bytes));
                }
            }
        }
        aligned_free_4k(stage);
        t2_load.close(); // 0 NVMe backing!

        TieredExl3MoeDispatcher disp2;
        disp2.init(shape, layout, T_pf, /*cold_scratch=*/8);
        for (int step = 0; step < 64; ++step) {
            const int topic = (kVram2 + (step / 12) * 4) % shape.num_experts;
            int32_t zidx[4] = {
                (topic + 0) % shape.num_experts, (topic + 1) % shape.num_experts,
                (topic + 2) % shape.num_experts, (topic + 3) % shape.num_experts
            };
            TieredMoeStepStats zst{};
            disp2.run_layer(1, 1, dX, nullptr, zidx, dSlots, pool2, t1_2, nullptr, st, true, &zst);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK(zst.nvme_faults == 0, "AFMoE 2-tier bidir swap must have 0 NVMe faults");
        }
        pool2.flush_swaps();
        CHECK(pool2.bidir_swaps_committed() >= 8ULL && t1_2.pinned_slot_total() == 0,
              "AFMoE 2-tier bidir swaps must commit & release pins");

        CHECK_CUDA(cudaMemsetAsync(dSlots, 0xFF, T_pf * shape.top_k * shape.hidden_dim * 2, st));
        CHECK_CUDA(cudaMemsetAsync(dOut,   0xFF, T_pf * shape.hidden_dim * 2, st));
        TieredMoeStepStats st_after{};
        disp2.run_layer(1, T_pf, dX, nullptr, hIdx.data(), dSlots, pool2, t1_2, nullptr, st, false, &st_after);
        afmoe_moe_slot_reduce_bf16_kernel<<<T_pf, 256, 0, st>>>(dSlots, dW, dShared, dOut, shape.hidden_dim, shape.top_k);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<uint16_t> y_2t_bidir(static_cast<size_t>(T_pf * shape.hidden_dim));
        CHECK_CUDA(cudaMemcpy(y_2t_bidir.data(), dOut, y_2t_bidir.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(st_after.nvme_faults == 0 && y_2t_bidir == y_all12,
              "AFMoE 2-tier after lossless bidir Zipf swaps MUST remain 0-ULP bit-exact vs All-VRAM!");
    }

    // 3) Verify `afmoe_moe_slot_reduce_f32_kernel` with `top_w == nullptr` (unit weight Path C fast path)
    {
        std::vector<float> h_f32(shape.hidden_dim, 1.5f);
        float* d_f32 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_f32, shape.hidden_dim * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_f32, h_f32.data(), shape.hidden_dim * sizeof(float), cudaMemcpyHostToDevice));
        afmoe_moe_slot_reduce_f32_kernel<<<1, 256, 0, st>>>(d_f32, nullptr, nullptr, dOut, shape.hidden_dim, 1);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> g_f32(shape.hidden_dim);
        CHECK_CUDA(cudaMemcpy(g_f32.data(), dOut, shape.hidden_dim * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < shape.hidden_dim; ++i) {
            CHECK(std::fabs(from_bf16(g_f32[i]) - 1.5f) < 1e-3f, "f32 unit-weight reduce mismatch");
        }
        cudaFree(d_f32);
    }

    size_t vram_free_after = 0;
    CHECK_CUDA(cudaMemGetInfo(&vram_free_after, &vram_tot));
    const long long leak_bytes = static_cast<long long>(vram_free_before) - static_cast<long long>(vram_free_after);
    CHECK(leak_bytes <= (4LL << 20), "Unexpected VRAM leak across tiered lifecycle");

    cudaStreamDestroy(st);
    cudaFree(dX); cudaFree(dShared); cudaFree(dSlots); cudaFree(dOut); cudaFree(dW);
    std::error_code ec;
    std::filesystem::remove(pack_path, ec);
    std::printf("[PASS] test_tiered_exl3_0ulp_parity_and_zipf_swaps (T=1 & T=12 0-ULP bit-exact! 2T_cold=%d 3T_nvme=%d leak=%lld B)\n",
                st_2t12.cold_pcie, st_3t12.nvme_faults, leak_bytes);
}

// ============================================================================
// Test 6: LDG.128 FP8 LM Head (No Softcap — logits > 30 preserved!)
// ============================================================================
static void test_lm_head_fp8_no_softcap() {
    uint64_t seed = 0x606ULL;
    const int V = 128, H = 256;
    std::vector<__nv_bfloat16> hH(H);
    std::vector<uint8_t> hW(V * H);
    std::vector<float> hSc(V);
    for (auto& v : hH) v = to_bf16(rand_f(seed, 2.0f));
    for (int v = 0; v < V; ++v) {
        hSc[v] = (v == 0) ? 5.0f : 0.2f; // Row 0 produces large logit > 30 to verify NO softcap!
        for (int k = 0; k < H; ++k) {
            __nv_fp8_e4m3 f(v == 0 ? 1.0f : rand_f(seed, 1.0f));
            hW[v * H + k] = *reinterpret_cast<const uint8_t*>(&f);
        }
    }
    if (true) {
        for (int k = 0; k < H; ++k) hH[k] = to_bf16(1.0f);
    }

    __nv_bfloat16* dH = nullptr;
    uint8_t* dW = nullptr;
    float *dSc = nullptr, *dLog = nullptr;
    CHECK_CUDA(cudaMalloc(&dH, H * 2));
    CHECK_CUDA(cudaMalloc(&dW, V * H));
    CHECK_CUDA(cudaMalloc(&dSc, V * 4));
    CHECK_CUDA(cudaMalloc(&dLog, V * 4));
    CHECK_CUDA(cudaMemcpy(dH, hH.data(), H * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dW, hW.data(), V * H, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dSc, hSc.data(), V * 4, cudaMemcpyHostToDevice));

    optc::afmoe::afmoe_lm_head_fp8_kernel<<<(V + 3) / 4, 128>>>(dH, dW, dSc, dLog, V, H);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> gLog(V);
    CHECK_CUDA(cudaMemcpy(gLog.data(), dLog, V * 4, cudaMemcpyDeviceToHost));
    CHECK(gLog[0] > 1000.0f, "LM head must NOT apply softcapping (expected ~1280.0)");
    double max_err = 0.0;
    for (int v = 0; v < V; ++v) {
        double acc = 0.0;
        for (int k = 0; k < H; ++k) {
            __nv_fp8_e4m3 f;
            *reinterpret_cast<uint8_t*>(&f) = hW[v * H + k];
            acc += static_cast<double>(static_cast<float>(f)) * static_cast<double>(from_bf16(hH[k]));
        }
        max_err = std::max(max_err, std::fabs(gLog[v] - acc * hSc[v]));
    }
    CHECK(max_err < 1e-3, "LM head FP8 mismatch vs FP64 oracle");
    cudaFree(dH); cudaFree(dW); cudaFree(dSc); cudaFree(dLog);
    std::printf("[PASS] test_lm_head_fp8_no_softcap (logit0=%.1f max_err=%.6f)\n", gLog[0], max_err);
}

// ============================================================================
// Test 7: Wave M2-1 Shared D=128 GQA-Grouped FlashDecoding + 256T ldmatrix TC Prefill
//         AFMoE Neo-Lite (32Q/8KV, SWA-128 ring + Global) & Trinity-Large (48Q/8KV, SWA-4096 ring)
//         Exact parity vs FP64 CPU & legacy across S=1, 63, 128, 1024, 4096 + NaN-poisoned padding + microbench!
// ============================================================================
static void test_wave_m2_1_afmoe_swa_and_global() {
    using namespace optc::afmoe;
    using namespace optc::shared_gqa_d128;

    const bool saved_dec = optc_gqa_grouped_decode_enabled();
    const bool saved_pf  = optc_gqa_tc_prefill_enabled();

    struct CaseCfg {
        const char* name;
        int n_q;
        int n_kv;
        int swa_win;
        bool is_ring;
        int cap;
        int seq_len;
        int pf_T;
    };
    const CaseCfg cases[] = {
        {"NeoLite-Global-S1",       32, 8, 0,    false, 1 + 32,       1,    1},
        {"NeoLite-Global-S63",      32, 8, 0,    false, 63 + 32,      63,   63},
        {"NeoLite-SWA128-S128",     32, 8, 128,  true,  128 + 512,    128,  128},
        {"NeoLite-SWA128-Wrap1024", 32, 8, 128,  true,  128 + 512,    1024, 127},
        {"NeoLite-Global-S4096",    32, 8, 0,    false, 4096 + 64,    4096, 127},
        {"Trinity-SWA4096-Wrap5K",  48, 8, 4096, true,  4096 + 512,   5000, 127},
    };

    constexpr int D = 128;
    uint64_t seed = 0xAF0E2027ULL;
    double worst_dec_fp64 = 0.0, worst_dec_leg = 0.0;
    double worst_pf_fp64  = 0.0, worst_pf_leg  = 0.0;

    for (const auto& tc : cases) {
        const int gqa = tc.n_q / tc.n_kv;
        const int pf_off = tc.seq_len - tc.pf_T;
        // Generate full logical K/V history [0 .. seq_len-1] and Q for [pf_off .. seq_len-1]
        std::vector<__nv_bfloat16> hQ(static_cast<size_t>(tc.pf_T) * tc.n_q * D);
        std::vector<__nv_bfloat16> hK_log(static_cast<size_t>(tc.seq_len) * tc.n_kv * D);
        std::vector<__nv_bfloat16> hV_log(static_cast<size_t>(tc.seq_len) * tc.n_kv * D);
        for (auto& v : hQ)     v = to_bf16(rand_f(seed, 0.4f));
        for (auto& v : hK_log) v = to_bf16(rand_f(seed, 0.4f));
        for (auto& v : hV_log) v = to_bf16(rand_f(seed, 0.5f));

        // Active logical range that ANY query in [pf_off .. seq_len-1] can legally access:
        const int active_kv_beg = (tc.swa_win > 0 && pf_off >= tc.swa_win) ? (pf_off - tc.swa_win + 1) : 0;
        const int active_kv_end = tc.seq_len;

        // Build ring/linear KV cache on host, 0xFF NaN-poisoned everywhere outside active window!
        std::vector<uint16_t> hK_bf_c(static_cast<size_t>(tc.cap) * tc.n_kv * D, 0xFFFFu);
        std::vector<uint16_t> hV_bf_c(static_cast<size_t>(tc.cap) * tc.n_kv * D, 0xFFFFu);
        std::vector<uint8_t>  hK_u8_c(static_cast<size_t>(tc.cap) * tc.n_kv * D, 0xFFu);
        std::vector<uint8_t>  hV_u8_c(static_cast<size_t>(tc.cap) * tc.n_kv * D, 0xFFu);
        std::vector<float>    hK_sc_c(static_cast<size_t>(tc.cap) * tc.n_kv, std::numeric_limits<float>::quiet_NaN());
        std::vector<float>    hV_sc_c(static_cast<size_t>(tc.cap) * tc.n_kv, std::numeric_limits<float>::quiet_NaN());

        for (int kp = active_kv_beg; kp < active_kv_end; ++kp) {
            const int slot = tc.is_ring ? (kp % tc.cap) : kp;
            for (int kh = 0; kh < tc.n_kv; ++kh) {
                const size_t src_h = static_cast<size_t>(kp) * tc.n_kv + kh;
                const size_t dst_h = static_cast<size_t>(slot) * tc.n_kv + kh;
                float km = 0.0f, vm = 0.0f;
                for (int d = 0; d < D; ++d) {
                    const __nv_bfloat16 kb = hK_log[src_h * D + d];
                    const __nv_bfloat16 vb = hV_log[src_h * D + d];
                    hK_bf_c[dst_h * D + d] = *reinterpret_cast<const uint16_t*>(&kb);
                    hV_bf_c[dst_h * D + d] = *reinterpret_cast<const uint16_t*>(&vb);
                    km = std::max(km, std::fabs(from_bf16(kb)));
                    vm = std::max(vm, std::fabs(from_bf16(vb)));
                }
                const float ksc = std::max(km / 448.0f, 1e-8f);
                const float vsc = std::max(vm / 448.0f, 1e-8f);
                hK_sc_c[dst_h] = ksc;
                hV_sc_c[dst_h] = vsc;
                for (int d = 0; d < D; ++d) {
                    __nv_fp8_e4m3 kf(from_bf16(hK_log[src_h * D + d]) / ksc);
                    __nv_fp8_e4m3 vf(from_bf16(hV_log[src_h * D + d]) / vsc);
                    hK_u8_c[dst_h * D + d] = *reinterpret_cast<const uint8_t*>(&kf);
                    hV_u8_c[dst_h * D + d] = *reinterpret_cast<const uint8_t*>(&vf);
                }
            }
        }

        __nv_bfloat16 *dQ = nullptr, *dOutNew = nullptr, *dOutRef = nullptr, *dOutRb = nullptr;
        void *dKc_bf = nullptr, *dVc_bf = nullptr, *dKc_u8 = nullptr, *dVc_u8 = nullptr;
        float *dKsc = nullptr, *dVsc = nullptr, *dPm = nullptr, *dPl = nullptr, *dPo = nullptr;
        int32_t* dPos = nullptr;
        const size_t pf_elems = static_cast<size_t>(tc.pf_T) * tc.n_q * D;
        CHECK_CUDA(cudaMalloc(&dQ, pf_elems * 2));
        CHECK_CUDA(cudaMalloc(&dOutNew, pf_elems * 2));
        CHECK_CUDA(cudaMalloc(&dOutRef, pf_elems * 2));
        CHECK_CUDA(cudaMalloc(&dOutRb,  pf_elems * 2));
        CHECK_CUDA(cudaMalloc(&dKc_bf, hK_bf_c.size() * 2));
        CHECK_CUDA(cudaMalloc(&dVc_bf, hV_bf_c.size() * 2));
        CHECK_CUDA(cudaMalloc(&dKc_u8, hK_u8_c.size()));
        CHECK_CUDA(cudaMalloc(&dVc_u8, hV_u8_c.size()));
        CHECK_CUDA(cudaMalloc(&dKsc,   hK_sc_c.size() * 4));
        CHECK_CUDA(cudaMalloc(&dVsc,   hV_sc_c.size() * 4));
        CHECK_CUDA(cudaMalloc(&dPm, static_cast<size_t>(tc.n_q) * kGqaDecodeMaxSplits * 4));
        CHECK_CUDA(cudaMalloc(&dPl, static_cast<size_t>(tc.n_q) * kGqaDecodeMaxSplits * 4));
        CHECK_CUDA(cudaMalloc(&dPo, static_cast<size_t>(tc.n_q) * kGqaDecodeMaxSplits * D * 4));
        CHECK_CUDA(cudaMalloc(&dPos, sizeof(int32_t)));

        CHECK_CUDA(cudaMemcpy(dQ, hQ.data(), pf_elems * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dKc_bf, hK_bf_c.data(), hK_bf_c.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dVc_bf, hV_bf_c.data(), hV_bf_c.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dKc_u8, hK_u8_c.data(), hK_u8_c.size(),     cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dVc_u8, hV_u8_c.data(), hV_u8_c.size(),     cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dKsc,   hK_sc_c.data(), hK_sc_c.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dVsc,   hV_sc_c.data(), hV_sc_c.size() * 4, cudaMemcpyHostToDevice));

        const int32_t last_pos = tc.seq_len - 1;
        CHECK_CUDA(cudaMemcpy(dPos, &last_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        const __nv_bfloat16* dQ_last = dQ + static_cast<size_t>(tc.pf_T - 1) * tc.n_q * D;

        auto cpu_fp64_last = [&](int qh, bool use_fp8) -> std::vector<double> {
            const int kvh = qh / gqa;
            const int kv_beg = (tc.swa_win > 0 && last_pos >= tc.swa_win) ? (last_pos - tc.swa_win + 1) : 0;
            const double sc = 1.0 / std::sqrt(static_cast<double>(D));
            std::vector<double> scores(static_cast<size_t>(last_pos - kv_beg + 1));
            double mx = -1e30;
            for (int kp = kv_beg; kp <= last_pos; ++kp) {
                const int slot = tc.is_ring ? (kp % tc.cap) : kp;
                const size_t hidx = static_cast<size_t>(slot) * tc.n_kv + kvh;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double qv = static_cast<double>(from_bf16(hQ[(static_cast<size_t>(tc.pf_T - 1) * tc.n_q + qh) * D + d]));
                    double kv = 0.0;
                    if (use_fp8) {
                        __nv_fp8_e4m3 f;
                        *reinterpret_cast<uint8_t*>(&f) = hK_u8_c[hidx * D + d];
                        kv = static_cast<double>(static_cast<float>(f)) * static_cast<double>(hK_sc_c[hidx]);
                    } else {
                        kv = static_cast<double>(from_bf16(*reinterpret_cast<const __nv_bfloat16*>(&hK_bf_c[hidx * D + d])));
                    }
                    dot += qv * kv;
                }
                scores[kp - kv_beg] = dot * sc;
                mx = std::max(mx, scores[kp - kv_beg]);
            }
            double denom = 0.0;
            for (auto& s : scores) { s = std::exp(s - mx); denom += s; }
            std::vector<double> out(D, 0.0);
            for (int kp = kv_beg; kp <= last_pos; ++kp) {
                const double w = scores[kp - kv_beg] / denom;
                const int slot = tc.is_ring ? (kp % tc.cap) : kp;
                const size_t hidx = static_cast<size_t>(slot) * tc.n_kv + kvh;
                for (int d = 0; d < D; ++d) {
                    double vv = 0.0;
                    if (use_fp8) {
                        __nv_fp8_e4m3 f;
                        *reinterpret_cast<uint8_t*>(&f) = hV_u8_c[hidx * D + d];
                        vv = static_cast<double>(static_cast<float>(f)) * static_cast<double>(hV_sc_c[hidx]);
                    } else {
                        vv = static_cast<double>(from_bf16(*reinterpret_cast<const __nv_bfloat16*>(&hV_bf_c[hidx * D + d])));
                    }
                    out[d] += w * vv;
                }
            }
            return out;
        };

        for (int mode = 0; mode < 2; ++mode) {
            const bool use_fp8 = (mode == 1);

            // Decode T=1: New vs Rollback(=0) vs Direct Legacy
            CHECK_CUDA(cudaMemset(dPm, 0xFF, static_cast<size_t>(tc.n_q) * kGqaDecodeMaxSplits * 4));
            CHECK_CUDA(cudaMemset(dPl, 0xFF, static_cast<size_t>(tc.n_q) * kGqaDecodeMaxSplits * 4));
            CHECK_CUDA(cudaMemset(dPo, 0xFF, static_cast<size_t>(tc.n_q) * kGqaDecodeMaxSplits * D * 4));
            CHECK_CUDA(cudaMemset(dOutNew, 0xFF, static_cast<size_t>(tc.n_q) * D * 2));
            optc_set_gqa_grouped_decode(true);
            if (use_fp8) {
                launch_afmoe_attn_decode_t1<true>(dQ_last, dKc_u8, dKsc, dVc_u8, dVsc, dPm, dPl, dPo, dOutNew, dPos, 0, tc.n_q, tc.n_kv, tc.cap, tc.swa_win, tc.is_ring);
            } else {
                launch_afmoe_attn_decode_t1<false>(dQ_last, dKc_bf, nullptr, dVc_bf, nullptr, dPm, dPl, dPo, dOutNew, dPos, 0, tc.n_q, tc.n_kv, tc.cap, tc.swa_win, tc.is_ring);
            }

            CHECK_CUDA(cudaMemset(dOutRef, 0xFF, static_cast<size_t>(tc.n_q) * D * 2));
            CHECK_CUDA(cudaMemset(dOutRb,  0xFF, static_cast<size_t>(tc.n_q) * D * 2));
            optc_set_gqa_grouped_decode(false);
            if (use_fp8) {
                launch_afmoe_attn_decode_t1<true>(dQ_last, dKc_u8, dKsc, dVc_u8, dVsc, dPm, dPl, dPo, dOutRb, dPos, 0, tc.n_q, tc.n_kv, tc.cap, tc.swa_win, tc.is_ring);
                afmoe_attn_split_t1_kernel<true, 8><<<dim3(8, tc.n_q), 128>>>(dQ_last, dKc_u8, dKsc, dVc_u8, dVsc, dPm, dPl, dPo, dPos, tc.n_q, tc.n_kv, tc.cap, tc.swa_win, tc.is_ring);
            } else {
                launch_afmoe_attn_decode_t1<false>(dQ_last, dKc_bf, nullptr, dVc_bf, nullptr, dPm, dPl, dPo, dOutRb, dPos, 0, tc.n_q, tc.n_kv, tc.cap, tc.swa_win, tc.is_ring);
                afmoe_attn_split_t1_kernel<false, 8><<<dim3(8, tc.n_q), 128>>>(dQ_last, dKc_bf, nullptr, dVc_bf, nullptr, dPm, dPl, dPo, dPos, tc.n_q, tc.n_kv, tc.cap, tc.swa_win, tc.is_ring);
            }
            afmoe_attn_split_reduce_t1_kernel<8><<<tc.n_q, 128>>>(dPm, dPl, dPo, dOutRef);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint16_t> gNew(tc.n_q * D), gRef(tc.n_q * D), gRb(tc.n_q * D);
            CHECK_CUDA(cudaMemcpy(gNew.data(), dOutNew, tc.n_q * D * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gRef.data(), dOutRef, tc.n_q * D * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gRb.data(),  dOutRb,  tc.n_q * D * 2, cudaMemcpyDeviceToHost));
            CHECK(gRb == gRef, "AFMoE OPTC_GQA_GROUPED_DECODE=0 rollback must be 0-ULP bit-exact");
            for (int i = 0; i < tc.n_q * D; ++i) {
                const float vn = from_bf16(*reinterpret_cast<const __nv_bfloat16*>(&gNew[i]));
                const float vr = from_bf16(*reinterpret_cast<const __nv_bfloat16*>(&gRef[i]));
                CHECK(std::isfinite(vn), "NaN/Inf in AFMoE GQA-grouped decode");
                worst_dec_leg = std::max<double>(worst_dec_leg, std::fabs(vn - vr));
            }
            const int h_step = (tc.seq_len <= 128) ? 1 : 7;
            for (int qh = 0; qh < tc.n_q; qh += h_step) {
                const auto ref64 = cpu_fp64_last(qh, use_fp8);
                for (int d = 0; d < D; ++d) {
                    const float vn = from_bf16(*reinterpret_cast<const __nv_bfloat16*>(&gNew[qh * D + d]));
                    worst_dec_fp64 = std::max(worst_dec_fp64, std::fabs(static_cast<double>(vn) - ref64[d]));
                }
            }

            // Prefill: 256T ldmatrix TC vs Rollback(=0) vs Direct Legacy
            CHECK_CUDA(cudaMemset(dOutNew, 0xFF, pf_elems * 2));
            CHECK_CUDA(cudaMemset(dOutRef, 0xFF, pf_elems * 2));
            CHECK_CUDA(cudaMemset(dOutRb,  0xFF, pf_elems * 2));
            optc_set_gqa_tc_prefill(true);
            if (use_fp8) {
                launch_afmoe_attn_prefill<true>(dQ, dKc_u8, dKsc, dVc_u8, dVsc, dOutNew, tc.pf_T, pf_off, tc.n_q, tc.n_kv, tc.cap, tc.swa_win, tc.is_ring);
            } else {
                launch_afmoe_attn_prefill<false>(dQ, dKc_bf, nullptr, dVc_bf, nullptr, dOutNew, tc.pf_T, pf_off, tc.n_q, tc.n_kv, tc.cap, tc.swa_win, tc.is_ring);
            }
            optc_set_gqa_tc_prefill(false);
            if (use_fp8) {
                launch_afmoe_attn_prefill<true>(dQ, dKc_u8, dKsc, dVc_u8, dVsc, dOutRb, tc.pf_T, pf_off, tc.n_q, tc.n_kv, tc.cap, tc.swa_win, tc.is_ring);
                afmoe_attn_forward_kernel<true><<<dim3(tc.pf_T, tc.n_q), 128>>>(dQ, dKc_u8, dKsc, dVc_u8, dVsc, dOutRef, tc.pf_T, pf_off, tc.n_q, tc.n_kv, tc.cap, tc.swa_win, tc.is_ring);
            } else {
                launch_afmoe_attn_prefill<false>(dQ, dKc_bf, nullptr, dVc_bf, nullptr, dOutRb, tc.pf_T, pf_off, tc.n_q, tc.n_kv, tc.cap, tc.swa_win, tc.is_ring);
                afmoe_attn_forward_kernel<false><<<dim3(tc.pf_T, tc.n_q), 128>>>(dQ, dKc_bf, nullptr, dVc_bf, nullptr, dOutRef, tc.pf_T, pf_off, tc.n_q, tc.n_kv, tc.cap, tc.swa_win, tc.is_ring);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint16_t> pNew(pf_elems), pRef(pf_elems), pRb(pf_elems);
            CHECK_CUDA(cudaMemcpy(pNew.data(), dOutNew, pf_elems * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(pRef.data(), dOutRef, pf_elems * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(pRb.data(),  dOutRb,  pf_elems * 2, cudaMemcpyDeviceToHost));
            CHECK(pRb == pRef, "AFMoE OPTC_GQA_TC_PREFILL=0 rollback must be 0-ULP bit-exact");
            for (size_t i = 0; i < pf_elems; ++i) {
                const float vn = from_bf16(*reinterpret_cast<const __nv_bfloat16*>(&pNew[i]));
                const float vr = from_bf16(*reinterpret_cast<const __nv_bfloat16*>(&pRef[i]));
                CHECK(std::isfinite(vn), "NaN/Inf in AFMoE 256T ldmatrix TC prefill");
                worst_pf_leg = std::max<double>(worst_pf_leg, std::fabs(vn - vr));
            }
            for (int qh = 0; qh < tc.n_q; qh += h_step) {
                const auto ref64 = cpu_fp64_last(qh, use_fp8);
                for (int d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(tc.pf_T - 1) * tc.n_q + qh) * D + d;
                    const float vn = from_bf16(*reinterpret_cast<const __nv_bfloat16*>(&pNew[idx]));
                    worst_pf_fp64 = std::max(worst_pf_fp64, std::fabs(static_cast<double>(vn) - ref64[d]));
                }
            }
        }

        cudaFree(dQ); cudaFree(dOutNew); cudaFree(dOutRef); cudaFree(dOutRb);
        cudaFree(dKc_bf); cudaFree(dVc_bf); cudaFree(dKc_u8); cudaFree(dVc_u8);
        cudaFree(dKsc); cudaFree(dVsc); cudaFree(dPm); cudaFree(dPl); cudaFree(dPo); cudaFree(dPos);
    }

    CHECK(worst_dec_leg  < 5e-3, "AFMoE GQA-grouped decode vs legacy error too high");
    CHECK(worst_dec_fp64 < 5e-3, "AFMoE GQA-grouped decode vs FP64 oracle error too high");
    CHECK(worst_pf_leg   < 8e-3, "AFMoE 256T ldmatrix TC prefill vs legacy error too high");
    CHECK(worst_pf_fp64  < 8e-3, "AFMoE 256T ldmatrix TC prefill vs FP64 oracle error too high");

    // Microbenchmark Neo-Lite 32Q/8KV Global @ S=4096 (Decode T=1 & Prefill T=512, K8V8)
    {
        constexpr int n_q = 32, n_kv = 8, S = 4096, T = 512, cap = 4096;
        __nv_bfloat16 *dQ = nullptr, *dOut = nullptr;
        uint8_t *dK = nullptr, *dV = nullptr;
        float *dKsc = nullptr, *dVsc = nullptr, *dPm = nullptr, *dPl = nullptr, *dPo = nullptr;
        int32_t* dPos = nullptr;
        CHECK_CUDA(cudaMalloc(&dQ, static_cast<size_t>(T) * n_q * D * 2));
        CHECK_CUDA(cudaMalloc(&dOut, static_cast<size_t>(T) * n_q * D * 2));
        CHECK_CUDA(cudaMalloc(&dK, static_cast<size_t>(cap) * n_kv * D));
        CHECK_CUDA(cudaMalloc(&dV, static_cast<size_t>(cap) * n_kv * D));
        CHECK_CUDA(cudaMalloc(&dKsc, static_cast<size_t>(cap) * n_kv * 4));
        CHECK_CUDA(cudaMalloc(&dVsc, static_cast<size_t>(cap) * n_kv * 4));
        CHECK_CUDA(cudaMalloc(&dPm, static_cast<size_t>(n_q) * kGqaDecodeMaxSplits * 4));
        CHECK_CUDA(cudaMalloc(&dPl, static_cast<size_t>(n_q) * kGqaDecodeMaxSplits * 4));
        CHECK_CUDA(cudaMalloc(&dPo, static_cast<size_t>(n_q) * kGqaDecodeMaxSplits * D * 4));
        CHECK_CUDA(cudaMalloc(&dPos, sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(dQ, 0, static_cast<size_t>(T) * n_q * D * 2));
        CHECK_CUDA(cudaMemset(dK, 0, static_cast<size_t>(cap) * n_kv * D));
        CHECK_CUDA(cudaMemset(dV, 0, static_cast<size_t>(cap) * n_kv * D));
        std::vector<float> ones(static_cast<size_t>(cap) * n_kv, 0.01f);
        CHECK_CUDA(cudaMemcpy(dKsc, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dVsc, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice));
        const int32_t pos_val = S - 1;
        CHECK_CUDA(cudaMemcpy(dPos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice));

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        auto bench_us = [&](auto fn, int warmup, int iters) -> double {
            for (int i = 0; i < warmup; ++i) fn();
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaEventRecord(ev0));
            for (int i = 0; i < iters; ++i) fn();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
        };

        optc_set_gqa_grouped_decode(false);
        const double dec_leg_us = bench_us([&]() {
            launch_afmoe_attn_decode_t1<true>(dQ, dK, dKsc, dV, dVsc, dPm, dPl, dPo, dOut, dPos, 0, n_q, n_kv, cap, 0, false);
        }, 10, 50);
        optc_set_gqa_grouped_decode(true);
        const double dec_new_us = bench_us([&]() {
            launch_afmoe_attn_decode_t1<true>(dQ, dK, dKsc, dV, dVsc, dPm, dPl, dPo, dOut, dPos, 0, n_q, n_kv, cap, 0, false);
        }, 10, 50);

        optc_set_gqa_tc_prefill(false);
        const double pf_leg_us = bench_us([&]() {
            launch_afmoe_attn_prefill<true>(dQ, dK, dKsc, dV, dVsc, dOut, T, S - T, n_q, n_kv, cap, 0, false);
        }, 3, 10);
        optc_set_gqa_tc_prefill(true);
        const double pf_new_us = bench_us([&]() {
            launch_afmoe_attn_prefill<true>(dQ, dK, dKsc, dV, dVsc, dOut, T, S - T, n_q, n_kv, cap, 0, false);
        }, 5, 20);

        CHECK_CUDA(cudaEventDestroy(ev0)); CHECK_CUDA(cudaEventDestroy(ev1));
        cudaFree(dQ); cudaFree(dOut); cudaFree(dK); cudaFree(dV);
        cudaFree(dKsc); cudaFree(dVsc); cudaFree(dPm); cudaFree(dPl); cudaFree(dPo); cudaFree(dPos);

        std::printf("[BENCH] AFMoE Neo-Lite 32Q/8KV D=128 K8V8 @ S=4096: "
                    "Decode T=1 %.1f -> %.1f us (%.2fx) | Prefill T=512 %.1f -> %.1f us (%.2fx)\n",
                    dec_leg_us, dec_new_us, dec_leg_us / std::max(dec_new_us, 1e-6),
                    pf_leg_us, pf_new_us, pf_leg_us / std::max(pf_new_us, 1e-6));
    }

    optc_set_gqa_grouped_decode(saved_dec);
    optc_set_gqa_tc_prefill(saved_pf);
    std::printf("[PASS] test_wave_m2_1_afmoe_swa_and_global "
                "(SWA-128/4096 + Global S={1,63,128,1024,4096,5000} NaN-pad=OK rb=0-ULP | "
                "dec_fp64=%.4f dec_leg=%.4f pf_fp64=%.4f pf_leg=%.4f)\n",
                worst_dec_fp64, worst_dec_leg, worst_pf_fp64, worst_pf_leg);
}

struct ScopedEnvAfmoe {
    std::string name;
    std::string prev;
    bool had_prev = false;
    ScopedEnvAfmoe(const char* n, const char* val) : name(n) {
        if (const char* p = std::getenv(n)) { had_prev = true; prev = p; }
        set_v(val);
    }
    ~ScopedEnvAfmoe() { set_v(had_prev ? prev.c_str() : nullptr); }
    void set_v(const char* v) {
#ifdef _WIN32
        _putenv_s(name.c_str(), v ? v : "");
#else
        if (v) setenv(name.c_str(), v, 1);
        else unsetenv(name.c_str());
#endif
    }
};

// ============================================================================
// Test 8: Levers #1a + #1b + #2 + #3 on AFMoE EXL3_MUL1 Dispatcher
//   - Round-robin per-layer pinned Tier-1 (+ =0 rollback)
//   - AVX2 pinned bounce staging for pageable slabs (0-ULP + =0 rollback)
//   - Prefill-tracked bulk Zipf promotion (0-ULP + cold->100% hot + =0 rollback)
//   - Mapped generation flag poll + deferred unpin ring (0-ULP + 0 fallbacks + =0 rollback)
//   - Strict 0 B VRAM leak + 0 leaked Tier-1 pins
// ============================================================================
static void test_m5_levers123_afmoe_exl3_mul1() {
    using namespace optc::tiered_moe;
    using namespace optc::afmoe;

    TieredMoeShape sh{};
    sh.num_layers   = 4;
    sh.num_experts  = 16;
    sh.top_k        = 4;
    sh.hidden_dim   = 256;
    sh.inter_dim    = 128;
    sh.act          = MoeActivationKind::SWIGLU;
    sh.quant_kind   = SlabQuantKind::EXL3_MUL1;
    sh.exl3_bits_x2 = 4;
    const ExpertSlotLayout lay = ExpertSlotLayout::compute(sh);

    const int kVram = 4;
    const int kRam  = sh.num_layers * (sh.num_experts - kVram); // 48 cold slots
    const size_t chunk_b = static_cast<size_t>(lay.slab_bytes) * 6ULL; // 8 chunks
    const int64_t pin_cap = static_cast<int64_t>(chunk_b * 6ULL);      // 36 pinned (75%) + 12 pageable (25%)

    const auto pack_path = temp_opme_path("afmoe_levers123");
    CHECK(Tier2NvmeExpertStore::write_pack_file(pack_path, sh, lay, [&](int l, int e, uint8_t* dst) {
        fill_exl3_slab(sh, lay, l, e, dst);
    }), "write_pack_file afmoe levers123");

    const int T_pf = 12;
    uint64_t seed = 0xAF0E123ULL;
    std::vector<__nv_bfloat16> hX(static_cast<size_t>(T_pf) * sh.hidden_dim);
    for (auto& v : hX) v = to_bf16(rand_f(seed, 0.5f));

    __nv_bfloat16 *dX = nullptr, *dY_ref = nullptr, *dY_got = nullptr;
    int32_t* dTop = nullptr;
    CHECK_CUDA(cudaMalloc(&dX, hX.size() * 2));
    CHECK_CUDA(cudaMalloc(&dY_ref, static_cast<size_t>(T_pf) * sh.top_k * sh.hidden_dim * 2));
    CHECK_CUDA(cudaMalloc(&dY_got, static_cast<size_t>(T_pf) * sh.top_k * sh.hidden_dim * 2));
    CHECK_CUDA(cudaMalloc(&dTop, static_cast<size_t>(T_pf) * sh.top_k * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));

    {
        Tier0VramExpertPool warm;
        CHECK(warm.allocate(sh, lay, kVram, 8, true), "warm afmoe levers123");
        warm.release();
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    size_t free_before = 0, total_b = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_before, &total_b));

    {
        ScopedEnvAfmoe g_rr1("OPTC_M5_ROUND_ROBIN_PIN", "1");
        ScopedEnvAfmoe g_bn1("OPTC_M5_AVX2_BOUNCE", "1");
        ScopedEnvAfmoe g_pz1("OPTC_M5_PREFILL_ZIPF", "1");
        ScopedEnvAfmoe g_mp1("OPTC_M5_MAPPED_POLL", "1");

        Tier2NvmeExpertStore t2;
        CHECK(t2.open(pack_path), "open afmoe levers123");
        Tier0VramExpertPool ref_pool, pool2;
        Tier1HostExpertStore ref_t1, t1_2;
        CHECK(ref_pool.allocate(sh, lay, sh.num_experts, 8, true), "ref_pool alloc");
        CHECK(pool2.allocate(sh, lay, kVram, 8, true), "pool2 alloc");
        CHECK(t1_2.allocate(sh, lay, kRam, true, chunk_b, pin_cap), "t1_2 alloc");

        uint8_t* stage = static_cast<uint8_t*>(aligned_alloc_4k(static_cast<size_t>(lay.slab_bytes)));
        for (int l = 0; l < sh.num_layers; ++l) {
            for (int e = 0; e < sh.num_experts; ++e) {
                CHECK(t2.read_expert_sync(l, e, stage, nullptr), "read slab");
                CHECK(ref_pool.preload_expert_sync(l, e, e, stage), "ref preload");
                if (e < kVram) {
                    CHECK(pool2.preload_expert_sync(l, e, e, stage), "pool2 hot preload");
                } else {
                    uint8_t* dst = t1_2.bind_or_alloc_slot(l, e, nullptr);
                    CHECK(dst != nullptr, "t1_2 cold bind");
                    std::memcpy(dst, stage, static_cast<size_t>(lay.slab_bytes));
                }
            }
        }
        aligned_free_4k(stage);
        t2.close();

        for (int l = 0; l < sh.num_layers; ++l) {
            CHECK(t1_2.layer_cuda_pinned_slots(l) == 9, "AFMoE Lever #1a must distribute 9/12 pinned per layer");
        }

        TieredExl3MoeDispatcher disp_ref, disp_2t;
        disp_ref.init(sh, lay, T_pf, 8);
        disp_2t.init(sh, lay, T_pf, 8);

        cudaStream_t st = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

        std::vector<uint16_t> y_ref(static_cast<size_t>(sh.top_k) * sh.hidden_dim);
        std::vector<uint16_t> y_got(static_cast<size_t>(sh.top_k) * sh.hidden_dim);

        // 1) Decode T=1 across all 4 layers using device dTop (mapped poll + AVX2 bounce + deferred unpin)
        for (int l = 0; l < sh.num_layers; ++l) {
            int pg0 = -1, pg1 = -1, pn0 = -1;
            for (int e = kVram; e < sh.num_experts; ++e) {
                const int s = t1_2.find_slot(l, e);
                if (s >= 0 && !t1_2.is_slot_pinned(s)) {
                    if (pg0 < 0) pg0 = e;
                    else if (pg1 < 0) pg1 = e;
                } else if (s >= 0 && pn0 < 0) {
                    pn0 = e;
                }
            }
            int32_t ids[4] = {0, pn0, pg0, pg1};
            CHECK_CUDA(cudaMemcpyAsync(dTop, ids, sizeof(ids), cudaMemcpyHostToDevice, st));
            disp_ref.run_layer(l, 1, dX, dTop, nullptr, dY_ref, ref_pool, ref_t1, nullptr, st, false, nullptr);
            disp_2t.run_layer(l, 1, dX, dTop, nullptr, dY_got, pool2, t1_2, nullptr, st, false, nullptr);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(y_ref.data(), dY_ref, y_ref.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(y_got.data(), dY_got, y_got.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(y_ref == y_got, "AFMoE EXL3_MUL1 Lever #1b + #3 MUST be 0-ULP bit-exact vs All-VRAM!");
        }
        CHECK(disp_2t.bounce_copies() >= 8ULL, "AFMoE Lever #1b AVX2 bounce must fire");
        CHECK(disp_2t.mapped_poll_hits() >= 4ULL && disp_2t.mapped_poll_fallbacks() == 0ULL,
              "AFMoE Lever #3 mapped poll must hit with 0 fallbacks");
        CHECK(disp_2t.deferred_unpins() >= 4ULL, "AFMoE Lever #3 deferred unpin must fire");
        CHECK(t1_2.pinned_slot_total() == 0, "AFMoE Lever #3 leaked Tier-1 pins");

        // 2) Prefill T=12 -> Lever #2 bulk promotion -> decode step 0 starts 100% hot & 0-ULP!
        pool2.reset_conversation(false);
        std::vector<int32_t> pf_ids(static_cast<size_t>(T_pf) * sh.top_k);
        for (int t = 0; t < T_pf; ++t) {
            pf_ids[static_cast<size_t>(t) * 4 + 0] = 12;
            pf_ids[static_cast<size_t>(t) * 4 + 1] = 13;
            pf_ids[static_cast<size_t>(t) * 4 + 2] = 14;
            pf_ids[static_cast<size_t>(t) * 4 + 3] = 15;
        }
        CHECK_CUDA(cudaMemcpyAsync(dTop, pf_ids.data(), pf_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        for (int l = 0; l < sh.num_layers; ++l) {
            disp_2t.run_layer(l, T_pf, dX, dTop, nullptr, dY_got, pool2, t1_2, nullptr, st, false, nullptr);
        }
        CHECK_CUDA(cudaStreamSynchronize(st));
        const int n_prom = promote_prefill_hot_experts(sh.num_layers, pool2, t1_2, st, 8);
        CHECK(n_prom == 16, "AFMoE Lever #2 prefill bulk promotion must promote 16 experts across 4 layers");

        int32_t dec_ids[4] = {12, 13, 14, 15};
        CHECK_CUDA(cudaMemcpyAsync(dTop, dec_ids, sizeof(dec_ids), cudaMemcpyHostToDevice, st));
        for (int l = 0; l < sh.num_layers; ++l) {
            TieredMoeStepStats sd{};
            disp_ref.run_layer(l, 1, dX, dTop, nullptr, dY_ref, ref_pool, ref_t1, nullptr, st, false, nullptr);
            disp_2t.run_layer(l, 1, dX, dTop, nullptr, dY_got, pool2, t1_2, nullptr, st, true, &sd);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK(sd.hot_count == 4 && sd.cold_pcie == 0 && sd.nvme_faults == 0,
                  "AFMoE decode step 0 after Lever #2 must hit 100% hot in VRAM!");
            CHECK_CUDA(cudaMemcpy(y_ref.data(), dY_ref, y_ref.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(y_got.data(), dY_got, y_got.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(y_ref == y_got, "AFMoE decode step 0 after Lever #2 MUST be 0-ULP bit-exact!");
        }

        // 3) Rollback =0 verification
        {
            const uint64_t b0 = disp_2t.bounce_copies();
            const uint64_t m0 = disp_2t.mapped_poll_hits();
            const uint64_t u0 = disp_2t.deferred_unpins();
            ScopedEnvAfmoe g_bn0("OPTC_M5_AVX2_BOUNCE", "0");
            ScopedEnvAfmoe g_mp0("OPTC_M5_MAPPED_POLL", "0");
            int32_t rb_ids[4] = {0, 1, 10, 11};
            CHECK_CUDA(cudaMemcpyAsync(dTop, rb_ids, sizeof(rb_ids), cudaMemcpyHostToDevice, st));
            disp_ref.run_layer(2, 1, dX, dTop, nullptr, dY_ref, ref_pool, ref_t1, nullptr, st, false, nullptr);
            disp_2t.run_layer(2, 1, dX, dTop, nullptr, dY_got, pool2, t1_2, nullptr, st, false, nullptr);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(y_ref.data(), dY_ref, y_ref.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(y_got.data(), dY_got, y_got.size() * 2, cudaMemcpyDeviceToHost));
            CHECK(y_ref == y_got, "AFMoE rollback =0 must be 0-ULP bit-exact!");
            CHECK(disp_2t.bounce_copies() == b0 && disp_2t.mapped_poll_hits() == m0 && disp_2t.deferred_unpins() == u0,
                  "AFMoE rollback =0 must bypass bounce, mapped poll, and deferred unpin");
        }

        const uint64_t bc = disp_2t.bounce_copies();
        const uint64_t mp = disp_2t.mapped_poll_hits();
        const uint64_t du = disp_2t.deferred_unpins();
        CHECK_CUDA(cudaStreamDestroy(st));
        disp_2t.release();
        disp_ref.release();
        pool2.release();
        ref_pool.release();
        t1_2.release();
        ref_t1.release();
        std::printf("[PASS] test_m5_levers123_afmoe_exl3_mul1 "
                    "(RR-pin 9/9/9/9, bounce=%llu, prefill_prom=%d, mapped_poll=%llu/0fb, defer_unpin=%llu, 0-ULP!)\n",
                    static_cast<unsigned long long>(bc), n_prom,
                    static_cast<unsigned long long>(mp), static_cast<unsigned long long>(du));
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    size_t free_after = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_after, &total_b));
    CHECK(free_after == free_before, "test_m5_levers123_afmoe_exl3_mul1 leaked VRAM");

    cudaFree(dX); cudaFree(dY_ref); cudaFree(dY_got); cudaFree(dTop);
    std::error_code ec;
    std::filesystem::remove(pack_path, ec);
}

} // namespace

int main() {
    test_opme_v2_exl3_pack_and_corrupt();
    test_embed_mup_and_dual_norm();
    test_qk_norm_rope_and_attn_swa_vs_full();
    test_router_topk_512e();
    test_tiered_exl3_0ulp_parity_and_zipf_swaps();
    test_lm_head_fp8_no_softcap();
    test_wave_m2_1_afmoe_swa_and_global();
    test_m5_levers123_afmoe_exl3_mul1();
    std::printf("[ALL PASS] test_afmoe_ops\n");
    return 0;
}
