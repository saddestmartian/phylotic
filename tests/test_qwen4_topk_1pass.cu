// Exact-Threshold 1-Pass + Multi-CTA Fallback QSA Top-K Verification Suite
// (`tests/test_qwen4_topk_1pass.cu`)
//
// Verifies 100% TVD=0 bit-exact ascending block-ID selection for BOTH FP32 and FP16
// `OPTC_QWEN4_TOPK_1PASS` across:
//   1. Concentrated scores inside a single 2-mantissa-bit bin [2.0, 2.5) at 1M (227,556 blks)
//      and 2.09M (524,288 blks) for T=1, T=4, and T=32 (`kQ4Topk1PMaxT`).
//   2. Small-slice boundary regression (`max_blk` in {513, 600, 1025, 1091}) on both 32B-aligned
//      (`n_blocks=227552`) and unaligned (`n_blocks=227556`) rows — guards against duplicate block IDs
//      when `aligned_beg > aligned_end` and CTA-staging overflow on unaligned rows.
//   3. Massive tie plateaus (>1,024 and 200,000+ identical values, both gt=0 and gt>0) verifying
//      exact ascending block-ID tie-breaking.
//   4. Adversarial hidden overflow (>20,000 non-sampled needles > tau_exact) that deterministically
//      forces `g_q4_1p_cnt > kQ4Topk1PMaxCand` and exercises the multi-CTA `fb_p1`/`fb_p2` fallback.
//   5. Negative values, `-0.0` / `+0.0` canonicalization, and `NaN` bit-pattern parity.
//   6. Small/trivial `pos_ids[t]` inside a 1M CUDA Graph capture + 5x replay + self-reset.

#include "qwen4_exact_ops.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace optc::kernels;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

#define CK_CUDA(expr)                                                                         \
    do {                                                                                      \
        cudaError_t _e = (expr);                                                              \
        if (_e != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA ERROR at %s:%d: %s\n", __FILE__, __LINE__,             \
                         cudaGetErrorString(_e));                                             \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

namespace {

static std::vector<int32_t> cpu_topk_ref_f32(const float* scores, int max_blk, int B) {
    std::vector<int32_t> out(static_cast<size_t>(B));
    if (max_blk <= B) {
        for (int i = 0; i < B; ++i) out[static_cast<size_t>(i)] = (i < max_blk) ? i : max_blk;
        return out;
    }
    std::vector<std::pair<uint32_t, int32_t>> items(static_cast<size_t>(max_blk));
    for (int i = 0; i < max_blk; ++i) {
        float v = scores[i];
        if (v == 0.0f) v = 0.0f; // canonicalize -0.0f -> +0.0f matching qsa_float_to_sortable_u32
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(uint32_t));
        const uint32_t key = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        items[static_cast<size_t>(i)] = {key, i};
    }
    std::nth_element(
        items.begin(), items.begin() + B, items.end(),
        [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
    for (int i = 0; i < B; ++i) out[static_cast<size_t>(i)] = items[static_cast<size_t>(i)].second;
    std::sort(out.begin(), out.end());
    return out;
}

static std::vector<int32_t> cpu_topk_ref_f16(const uint16_t* scores_u16, int max_blk, int B) {
    std::vector<int32_t> out(static_cast<size_t>(B));
    if (max_blk <= B) {
        for (int i = 0; i < B; ++i) out[static_cast<size_t>(i)] = (i < max_blk) ? i : max_blk;
        return out;
    }
    std::vector<std::pair<uint16_t, int32_t>> items(static_cast<size_t>(max_blk));
    for (int i = 0; i < max_blk; ++i) {
        uint16_t u = scores_u16[i];
        if (u == 0x8000u) u = 0x0000u; // canonicalize -0.0 == +0.0 matching qsa_half_bits_to_sortable_u16
        const uint16_t key = (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u | 0x8000u);
        items[static_cast<size_t>(i)] = {key, i};
    }
    std::nth_element(
        items.begin(), items.begin() + B, items.end(),
        [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
    for (int i = 0; i < B; ++i) out[static_cast<size_t>(i)] = items[static_cast<size_t>(i)].second;
    std::sort(out.begin(), out.end());
    return out;
}

void run_f32_case(const char* name, int T, int n_blocks, const std::vector<int32_t>& h_pos, const std::vector<float>& h_scores, int B = 512) {
    float* d_scores = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_out = nullptr;
    CK_CUDA(cudaMalloc(&d_scores, h_scores.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(T) * B * sizeof(int32_t)));
    CK_CUDA(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    launch_qsa_indexer_topk_blocks(d_scores, d_pos, d_out, T, n_blocks, B, nullptr, nullptr, /*sort_asc=*/true, /*canonical=*/false);
    CK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> h_out(static_cast<size_t>(T) * B);
    CK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int t = 0; t < T; ++t) {
        const int max_blk = std::max(0, std::min(n_blocks, (h_pos[static_cast<size_t>(t)] >> 2) + 1));
        const auto ref = cpu_topk_ref_f32(h_scores.data() + static_cast<size_t>(t) * n_blocks, max_blk, B);
        for (int i = 0; i < B; ++i) {
            const int32_t got = h_out[static_cast<size_t>(t) * B + i];
            if (got != ref[static_cast<size_t>(i)]) {
                std::fprintf(stderr, "[FAIL] FP32 %s t=%d idx=%d got=%d ref=%d (max_blk=%d)\n",
                             name, t, i, got, ref[static_cast<size_t>(i)], max_blk);
                std::abort();
            }
        }
    }

    CK_CUDA(cudaFree(d_scores));
    CK_CUDA(cudaFree(d_pos));
    CK_CUDA(cudaFree(d_out));
    std::printf("[PASS] FP32 %s (T=%d, n_blocks=%d)\n", name, T, n_blocks);
}

void run_f16_case(const char* name, int T, int n_blocks, const std::vector<int32_t>& h_pos, const std::vector<__half>& h_scores, int B = 512) {
    __half* d_scores = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_out = nullptr;
    CK_CUDA(cudaMalloc(&d_scores, h_scores.size() * sizeof(__half)));
    CK_CUDA(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(T) * B * sizeof(int32_t)));
    CK_CUDA(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    launch_qsa_indexer_topk_blocks_fp16_2pass(d_scores, d_pos, d_out, T, n_blocks, B, nullptr, /*sort_asc=*/true);
    CK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> h_out(static_cast<size_t>(T) * B);
    CK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    const uint16_t* h_u16 = reinterpret_cast<const uint16_t*>(h_scores.data());
    for (int t = 0; t < T; ++t) {
        const int max_blk = std::max(0, std::min(n_blocks, (h_pos[static_cast<size_t>(t)] >> 2) + 1));
        const auto ref = cpu_topk_ref_f16(h_u16 + static_cast<size_t>(t) * n_blocks, max_blk, B);
        for (int i = 0; i < B; ++i) {
            const int32_t got = h_out[static_cast<size_t>(t) * B + i];
            if (got != ref[static_cast<size_t>(i)]) {
                std::fprintf(stderr, "[FAIL] FP16 %s t=%d idx=%d got=%d ref=%d (max_blk=%d)\n",
                             name, t, i, got, ref[static_cast<size_t>(i)], max_blk);
                std::abort();
            }
        }
    }

    CK_CUDA(cudaFree(d_scores));
    CK_CUDA(cudaFree(d_pos));
    CK_CUDA(cudaFree(d_out));
    std::printf("[PASS] FP16 %s (T=%d, n_blocks=%d)\n", name, T, n_blocks);
}

void test_cuda_graph_replay_1m() {
    constexpr int T = 4;
    constexpr int NB = 227556; // 910,225 tok (1M ctx; odd-row 16B misaligned)
    constexpr int B = 512;
    std::mt19937 rng(4901);
    std::uniform_real_distribution<float> dist(2.0f, 2.49f);

    std::vector<float> h_f32(static_cast<size_t>(T) * NB);
    std::vector<__half> h_f16(static_cast<size_t>(T) * NB);
    for (size_t i = 0; i < h_f32.size(); ++i) {
        h_f32[i] = dist(rng);
        h_f16[i] = __float2half_rn(h_f32[i]);
    }
    // Mix full 1M pos, mid pos, small slice pos (600 blks), and trivial <= B_budget pos in one CUDA Graph!
    const std::vector<int32_t> h_pos = {NB * 4 - 1, 65536, 599 * 4, 512};

    float* d_f32 = nullptr;
    __half* d_f16 = nullptr;
    int32_t *d_pos = nullptr, *d_out32 = nullptr, *d_out16 = nullptr;
    CK_CUDA(cudaMalloc(&d_f32, h_f32.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_f16, h_f16.size() * sizeof(__half)));
    CK_CUDA(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_out32, static_cast<size_t>(T) * B * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_out16, static_cast<size_t>(T) * B * sizeof(int32_t)));
    CK_CUDA(cudaMemcpy(d_f32, h_f32.data(), h_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_f16, h_f16.data(), h_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t ex = nullptr;
    CK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    launch_qsa_indexer_topk_blocks(d_f32, d_pos, d_out32, T, NB, B, st, nullptr, true, false);
    launch_qsa_indexer_topk_blocks_fp16_2pass(d_f16, d_pos, d_out16, T, NB, B, st, true);
    CK_CUDA(cudaStreamEndCapture(st, &gr));
    CK_CUDA(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
    for (int r = 0; r < 5; ++r) {
        CK_CUDA(cudaGraphLaunch(ex, st));
    }
    CK_CUDA(cudaStreamSynchronize(st));

    std::vector<int32_t> o32(static_cast<size_t>(T) * B), o16(static_cast<size_t>(T) * B);
    CK_CUDA(cudaMemcpy(o32.data(), d_out32, o32.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK_CUDA(cudaMemcpy(o16.data(), d_out16, o16.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const uint16_t* h_u16 = reinterpret_cast<const uint16_t*>(h_f16.data());
    for (int t = 0; t < T; ++t) {
        const int max_blk = std::max(0, std::min(NB, (h_pos[static_cast<size_t>(t)] >> 2) + 1));
        const auto ref32 = cpu_topk_ref_f32(h_f32.data() + static_cast<size_t>(t) * NB, max_blk, B);
        const auto ref16 = cpu_topk_ref_f16(h_u16 + static_cast<size_t>(t) * NB, max_blk, B);
        for (int i = 0; i < B; ++i) {
            CHECK(o32[static_cast<size_t>(t) * B + i] == ref32[static_cast<size_t>(i)]);
            CHECK(o16[static_cast<size_t>(t) * B + i] == ref16[static_cast<size_t>(i)]);
        }
    }

    CK_CUDA(cudaGraphExecDestroy(ex));
    CK_CUDA(cudaGraphDestroy(gr));
    CK_CUDA(cudaStreamDestroy(st));
    CK_CUDA(cudaFree(d_f32));
    CK_CUDA(cudaFree(d_f16));
    CK_CUDA(cudaFree(d_pos));
    CK_CUDA(cudaFree(d_out32));
    CK_CUDA(cudaFree(d_out16));
    std::printf("[PASS] CUDA Graph 5x Replay @ 1M (FP32 + FP16, mixed pos_ids incl. small slice & trivial <=B)\n");
}

void test_cuda_graph_pdl_fallback_stress() {
    constexpr int T = 1;
    constexpr int NB = 227563; // Exact 1M (910,248 tok) block count
    constexpr int B = 512;
    std::vector<uint8_t> is_sampled(NB, 0);
    for (int si = 0; si < 2048; ++si) {
        const int bi = static_cast<int>((static_cast<uint64_t>(si) * static_cast<uint64_t>(NB)) >> 11);
        is_sampled[static_cast<size_t>(bi)] = 1;
    }
    // Realistic ReLU-sparse distribution (>90% exact 0.0f) + 24,000 non-sampled positive blocks -> guaranteed PDL fallback!
    std::vector<float> h_f32(NB, 0.0f);
    std::vector<__half> h_f16(NB, __float2half_rn(0.0f));
    int placed = 0;
    for (int b = 0; b < NB && placed < 24000; ++b) {
        if (!is_sampled[static_cast<size_t>(b)]) {
            h_f32[static_cast<size_t>(b)] = 0.5f + static_cast<float>(placed % 4096) * 0.002f
                + ((placed < 600) ? (12.0f + static_cast<float>(placed) * 0.01f) : 0.0f);
            h_f16[static_cast<size_t>(b)] = __float2half_rn(h_f32[static_cast<size_t>(b)]);
            ++placed;
        }
    }
    const std::vector<int32_t> h_pos = {NB * 4 - 1};
    const auto ref32 = cpu_topk_ref_f32(h_f32.data(), NB, B);
    const auto ref16 = cpu_topk_ref_f16(reinterpret_cast<const uint16_t*>(h_f16.data()), NB, B);

    float* d_f32 = nullptr;
    __half* d_f16 = nullptr;
    int32_t *d_pos = nullptr, *d_out32 = nullptr, *d_out16 = nullptr;
    CK_CUDA(cudaMalloc(&d_f32, h_f32.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_f16, h_f16.size() * sizeof(__half)));
    CK_CUDA(cudaMalloc(&d_pos, sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_out32, B * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_out16, B * sizeof(int32_t)));
    CK_CUDA(cudaMemcpy(d_f32, h_f32.data(), h_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_f16, h_f16.data(), h_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_pos, h_pos.data(), sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t ex = nullptr;
    CK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    // 10 back-to-back PDL-chained launches (matching 10 QSA layers in a 1M T=1 decode graph!)
    for (int l = 0; l < 10; ++l) {
        launch_qsa_indexer_topk_blocks(d_f32, d_pos, d_out32, T, NB, B, st, nullptr, true, false);
        launch_qsa_indexer_topk_blocks_fp16_2pass(d_f16, d_pos, d_out16, T, NB, B, st, true);
    }
    CK_CUDA(cudaStreamEndCapture(st, &gr));
    CK_CUDA(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));

    std::vector<int32_t> o32(B), o16(B);
    for (int r = 0; r < 10; ++r) {
        CK_CUDA(cudaMemsetAsync(d_out32, 0xFF, B * sizeof(int32_t), st));
        CK_CUDA(cudaMemsetAsync(d_out16, 0xFF, B * sizeof(int32_t), st));
        CK_CUDA(cudaGraphLaunch(ex, st));
        CK_CUDA(cudaStreamSynchronize(st));
        CK_CUDA(cudaMemcpy(o32.data(), d_out32, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(o16.data(), d_out16, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < B; ++i) {
            CHECK(o32[static_cast<size_t>(i)] == ref32[static_cast<size_t>(i)]);
            CHECK(o16[static_cast<size_t>(i)] == ref16[static_cast<size_t>(i)]);
        }
    }

    CK_CUDA(cudaGraphExecDestroy(ex));
    CK_CUDA(cudaGraphDestroy(gr));
    CK_CUDA(cudaStreamDestroy(st));
    CK_CUDA(cudaFree(d_f32));
    CK_CUDA(cudaFree(d_f16));
    CK_CUDA(cudaFree(d_pos));
    CK_CUDA(cudaFree(d_out32));
    CK_CUDA(cudaFree(d_out16));
    std::printf("[PASS] CUDA Graph 10x10 Back-to-Back PDL Fallback Stress @ 1M (FP32 + FP16)\n");
}

} // namespace

int main() {
    CK_CUDA(cudaSetDevice(0));
    CK_CUDA(cudaFree(nullptr));
    // Exercise opt-in FP16 1-pass alongside default-ON FP32 1-pass
#ifdef _WIN32
    _putenv_s("OPTC_QWEN4_TOPK_1PASS_FP16", "1");
#else
    setenv("OPTC_QWEN4_TOPK_1PASS_FP16", "1", 1);
#endif
    CHECK(optc_qwen4_topk_1pass());
    CHECK(optc_qwen4_topk_1pass_fp16());

    std::mt19937 rng(4949);

    // 1. Tight 2-mantissa-bit bin [2.0, 2.49) at 1M (227,556 blks) T=4 and 2.09M (524,288 blks) T=1!
    for (int nb : {227556, 524288}) {
        const int T = (nb == 227556) ? 4 : 1;
        std::uniform_real_distribution<float> tight(2.0f, 2.49f);
        std::vector<float> s32(static_cast<size_t>(T) * nb);
        std::vector<__half> s16(static_cast<size_t>(T) * nb);
        for (size_t i = 0; i < s32.size(); ++i) {
            s32[i] = tight(rng);
            s16[i] = __float2half_rn(s32[i]);
        }
        std::vector<int32_t> pos(static_cast<size_t>(T), nb * 4 - 1);
        run_f32_case("tight_2bit_bin", T, nb, pos, s32);
        run_f16_case("tight_2bit_bin", T, nb, pos, s16);
    }

    // 2. Small-slice boundary regression: max_blk in {513, 600, 1025, 1091} on BOTH
    //    32B-aligned (`n_blocks=227552`) and unaligned (`n_blocks=227556`, rows t=1,3 misaligned!)
    for (int nb : {227552, 227556}) {
        constexpr int T = 4;
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        std::vector<float> s32(static_cast<size_t>(T) * nb);
        std::vector<__half> s16(static_cast<size_t>(T) * nb);
        for (size_t i = 0; i < s32.size(); ++i) {
            s32[i] = dist(rng);
            s16[i] = __float2half_rn(s32[i]);
        }
        // pos = (max_blk - 1) * 4 => (pos >> 2) + 1 == max_blk
        const std::vector<int32_t> pos = {512 * 4, 599 * 4, 1024 * 4, 1090 * 4};
        run_f32_case(nb == 227552 ? "small_slice_aligned" : "small_slice_unaligned", T, nb, pos, s32);
        run_f16_case(nb == 227552 ? "small_slice_aligned" : "small_slice_unaligned", T, nb, pos, s16);
    }

    // 3. Massive tie plateaus (>1,024 ties at boundary, both gt=0 and gt=200 -> exact ascending tie-break!)
    {
        constexpr int nb = 227556;
        // 3a: 200 strict winners + 227,356 identical ties
        std::vector<float> s32(nb, 1.5f);
        std::vector<__half> s16(nb, __float2half_rn(1.5f));
        for (int k = 0; k < 200; ++k) {
            const int idx = (k * 1009 + 37) % nb;
            s32[static_cast<size_t>(idx)] = 3.0f + static_cast<float>(k) * 0.01f;
            s16[static_cast<size_t>(idx)] = __float2half_rn(s32[static_cast<size_t>(idx)]);
        }
        std::vector<int32_t> pos = {nb * 4 - 1};
        run_f32_case("tie_plateau_200gt", 1, nb, pos, s32);
        run_f16_case("tie_plateau_200gt", 1, nb, pos, s16);

        // 3b: 0 strict winners + 227,556 identical ties (must pick [0..511])
        std::vector<float> all_eq32(nb, 0.25f);
        std::vector<__half> all_eq16(nb, __float2half_rn(0.25f));
        run_f32_case("tie_plateau_all_equal", 1, nb, pos, all_eq32);
        run_f16_case("tie_plateau_all_equal", 1, nb, pos, all_eq16);

        // 3c: >1,024 ties inside a narrow boundary band with 10 strict winners (tests tie > sh_tie[1024] path!)
        std::vector<float> band32(nb, -10.0f);
        std::vector<__half> band16(nb, __float2half_rn(-10.0f));
        for (int b = 1000; b < 3500; ++b) {
            band32[static_cast<size_t>(b)] = 2.0f;
            band16[static_cast<size_t>(b)] = __float2half_rn(2.0f);
        }
        for (int k = 0; k < 10; ++k) {
            const int idx = 50000 + k * 777;
            band32[static_cast<size_t>(idx)] = 9.0f + static_cast<float>(k);
            band16[static_cast<size_t>(idx)] = __float2half_rn(band32[static_cast<size_t>(idx)]);
        }
        run_f32_case("tie_plateau_2500_band", 1, nb, pos, band32);
        run_f16_case("tie_plateau_2500_band", 1, nb, pos, band16);
    }

    // 4. Adversarial hidden overflow (>20,000 non-sampled needles > tau_exact):
    //    Guarantees `g_q4_1p_cnt > kQ4Topk1PMaxCand` (16,384) -> deterministically triggers `fb_p1`/`fb_p2`!
    {
        constexpr int nb = 227556;
        std::vector<uint8_t> is_sampled(nb, 0);
        for (int si = 0; si < 2048; ++si) {
            const int bi = static_cast<int>((static_cast<uint64_t>(si) * static_cast<uint64_t>(nb)) >> 11);
            is_sampled[static_cast<size_t>(bi)] = 1;
        }
        std::vector<float> s32(nb, -2.0f);
        std::vector<__half> s16(nb, __float2half_rn(-2.0f));
        int placed = 0;
        for (int b = 0; b < nb && placed < 24000; ++b) {
            if (!is_sampled[static_cast<size_t>(b)]) {
                // Distinct scores > 0.0f while every sampled index stays -2.0f => tau_exact = -2.0f,
                // so all 24,000 non-sampled indices have k > tau_exact (> 16,384 -> guaranteed overflow!)
                s32[static_cast<size_t>(b)] = 1.0f + static_cast<float>(placed % 4096) * 0.0025f
                    + ((placed < 600) ? (20.0f + static_cast<float>(placed) * 0.01f) : 0.0f);
                s16[static_cast<size_t>(b)] = __float2half_rn(s32[static_cast<size_t>(b)]);
                ++placed;
            }
        }
        CHECK(placed == 24000);
        std::vector<int32_t> pos = {nb * 4 - 1};
        run_f32_case("adversarial_forced_fallback_24k", 1, nb, pos, s32);
        run_f16_case("adversarial_forced_fallback_24k", 1, nb, pos, s16);
    }

    // 5. Negative values, -0.0 / +0.0 canonicalization, and NaN bit-pattern parity
    {
        constexpr int nb = 65536;
        std::vector<float> s32(nb);
        std::vector<__half> s16(nb);
        std::uniform_real_distribution<float> neg(-100.0f, -0.01f);
        for (int b = 0; b < nb; ++b) {
            if (b % 97 == 0) {
                s32[static_cast<size_t>(b)] = -0.0f;
                uint16_t nz = 0x8000u;
                std::memcpy(&s16[static_cast<size_t>(b)], &nz, sizeof(uint16_t));
            } else if (b % 97 == 1) {
                s32[static_cast<size_t>(b)] = +0.0f;
                uint16_t pz = 0x0000u;
                std::memcpy(&s16[static_cast<size_t>(b)], &pz, sizeof(uint16_t));
            } else if (b == 1234 || b == 54321) {
                s32[static_cast<size_t>(b)] = std::numeric_limits<float>::quiet_NaN();
                uint16_t qn = 0x7E00u;
                std::memcpy(&s16[static_cast<size_t>(b)], &qn, sizeof(uint16_t));
            } else {
                s32[static_cast<size_t>(b)] = neg(rng);
                s16[static_cast<size_t>(b)] = __float2half_rn(s32[static_cast<size_t>(b)]);
            }
        }
        std::vector<int32_t> pos = {nb * 4 - 1};
        run_f32_case("neg_signed_zero_nan", 1, nb, pos, s32);
        run_f16_case("neg_signed_zero_nan", 1, nb, pos, s16);
    }

    // 6. Max T = kQ4Topk1PMaxT (32) with unaligned row stride (n_blocks = 40003)
    {
        constexpr int T = 32;
        constexpr int nb = 40003;
        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
        std::vector<float> s32(static_cast<size_t>(T) * nb);
        std::vector<__half> s16(static_cast<size_t>(T) * nb);
        for (size_t i = 0; i < s32.size(); ++i) {
            s32[i] = dist(rng);
            s16[i] = __float2half_rn(s32[i]);
        }
        std::vector<int32_t> pos(T);
        for (int t = 0; t < T; ++t) {
            pos[static_cast<size_t>(t)] = (t == 0) ? (599 * 4) : (nb * 4 - 1 - t * 16);
        }
        run_f32_case("max_t32_unaligned", T, nb, pos, s32);
        run_f16_case("max_t32_unaligned", T, nb, pos, s16);
    }

    // 7. CUDA Graph 5x replay @ 1M + 10x10 back-to-back PDL fallback stress @ 1M
    test_cuda_graph_replay_1m();
    test_cuda_graph_pdl_fallback_stress();

    std::printf("[PASS] test_qwen4_topk_1pass: ALL suites passed (100%% TVD=0 bit-exact)!\n");
    return 0;
}
