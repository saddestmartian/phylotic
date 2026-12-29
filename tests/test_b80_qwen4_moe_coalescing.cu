// ============================================================================
// P0 Synergy #2 (`B8-0`): Qwen4 MoE Coalescing, Dynamic Top-P Pruning,
// Down-Kernel NaN-Safety & CUDA-Graph Sticky-Router Accumulator Unit Test
//
// Proves:
//   (a) `topp=1.0, min_rel_w=0.0` is 0-bit identical to baseline across T in {1, 4, 8, 16}
//   (b) Top-P + min_rel_w + min_k mass-preserving renorm (`sum == 1.0f`) & exact
//       `e == -1 / raw_w == 0.0f / tok_slot_map == -1` across BF16-TC, T=1, T=17..32 & T64 routers
//   (c) NaN / +Inf fail-closed fallback (0 NaN outputs, k_keep == K!)
//   (d) Qwen4 Down kernels (`s1_down_128_nobar_l1s1`, `v2_down_1k_128cta_par4_t16`,
//       `bf16tc_down_combine_hc*`) NaN-safety against poisoned `0x7FC00000` SMEM `ybuf` +
//       grouped reduce (`moe_deterministic_reduce_fast`, `moe_reduce_shared_hc_wb`) `sl < 0` safety
//   (e) `StickyRouterAccum` exact `|U_T|`, `k_eff`, `pruned%`, Jaccard & CUDA-Graph capture replay
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <vector>

#include "optc/tier_c_codesign.hpp"
#include "moe_nvfp4_bf16tc_decode.cuh"
#include "router_topk_sort.cuh"
#include "moe_nvfp4_grouped.cuh"
#include "moe_nvfp4_tc_prefill.cuh"

#define CK(call)                                                               \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err__));                           \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

#define REQUIRE(cond, msg)                                                     \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         msg);                                                 \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace {

// Poisons 40 KiB of SMEM per CTA with quiet NaN (`0x7FC00000`) right before a Down kernel launches
// so any unguarded read of uninitialized `ybuf` slots would trigger `0.0f * NaN = NaN`!
__global__ void poison_smem_nan_kernel(uint32_t* sink) {
    __shared__ uint32_t sh_poison[10240]; // 40 KiB > ybuf size (16-32 KiB)
    for (int i = threadIdx.x; i < 10240; i += blockDim.x) {
        sh_poison[i] = 0x7FC00000u;
    }
    __syncthreads();
    if (threadIdx.x == 0 && sink != nullptr) {
        sink[blockIdx.x] = sh_poison[(blockIdx.x * 17) % 10240];
    }
}

struct Bf16TcWsAlloc {
    optc::kernels::MoeBf16TcWorkspace ws{};
    void alloc() {
        CK(cudaMalloc(&ws.logits_partials,  16ULL * 16ULL * 256ULL * sizeof(float)));
        CK(cudaMalloc(&ws.sh_gate_partials, 16ULL * 16ULL * sizeof(float)));
        CK(cudaMalloc(&ws.sh_gate,          16ULL * sizeof(float)));
        CK(cudaMalloc(&ws.router_done_ctr,  sizeof(uint32_t)));
        CK(cudaMalloc(&ws.d_u_active,       sizeof(int32_t)));
        CK(cudaMalloc(&ws.unique_exp,       128ULL * sizeof(int32_t)));
        CK(cudaMalloc(&ws.slot_mask_lo,     128ULL * sizeof(uint32_t)));
        CK(cudaMalloc(&ws.slot_mask_hi,     128ULL * sizeof(uint32_t)));
        CK(cudaMalloc(&ws.slot_mask_w2,     128ULL * sizeof(uint32_t)));
        CK(cudaMalloc(&ws.slot_mask_w3,     128ULL * sizeof(uint32_t)));
        CK(cudaMalloc(&ws.tok_weights,      128ULL * sizeof(float)));
        CK(cudaMalloc(&ws.mid_bf16,         128ULL * 512ULL * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&ws.down_partials,    256ULL * 2ULL * 16ULL * 16ULL * sizeof(float)));
        CK(cudaMalloc(&ws.down_tile_done,   256ULL * sizeof(uint32_t)));
        CK(cudaMemset(ws.router_done_ctr, 0, sizeof(uint32_t)));
        CK(cudaMemset(ws.down_tile_done,  0, 256ULL * sizeof(uint32_t)));
    }
    void free_all() {
        cudaFree(ws.logits_partials);
        cudaFree(ws.sh_gate_partials);
        cudaFree(ws.sh_gate);
        cudaFree(ws.router_done_ctr);
        cudaFree(ws.d_u_active);
        cudaFree(ws.unique_exp);
        cudaFree(ws.slot_mask_lo);
        cudaFree(ws.slot_mask_hi);
        cudaFree(ws.slot_mask_w2);
        cudaFree(ws.slot_mask_w3);
        cudaFree(ws.tok_weights);
        cudaFree(ws.mid_bf16);
        cudaFree(ws.down_partials);
        cudaFree(ws.down_tile_done);
    }
};

// Encodes exact E2M1 value +1.0 (nibble 0x2) in all 16 lanes of a uint64_t word: 0x2222222222222222ULL.
// With UE4M3 scale byte 0x38 (= 1.0f) and Wd_s2[e] = e_scale, each NVFP4 weight equals +e_scale!
static constexpr uint64_t kNvfp4AllPlusOneQ4 = 0x2222222222222222ULL;
static constexpr uint8_t  kUe4m3One          = 0x38u; // 2^(7-7) * (1 + 0/8) = 1.0f

// Builds exact identity W_gate[e, h] = (h == e ? 1.0f : 0.0f) so dot(X[t], W_gate[e]) == X[t, e] exactly!
static std::vector<__nv_bfloat16> make_identity_w_gate(int E, int H) {
    std::vector<__nv_bfloat16> w(static_cast<size_t>(E) * H, __float2bfloat16_rn(0.0f));
    for (int e = 0; e < E; ++e) {
        w[static_cast<size_t>(e) * H + e] = __float2bfloat16_rn(1.0f);
    }
    return w;
}

// Helper: deterministic peaked logits where top-2 dominate (~0.55, 0.28) and ranks 2..7 decay sharply.
static std::vector<__nv_bfloat16> make_peaked_X(int T, int H, int E) {
    std::vector<__nv_bfloat16> x(static_cast<size_t>(T) * H, __float2bfloat16_rn(0.0f));
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < E; ++e) {
            x[static_cast<size_t>(t) * H + e] = __float2bfloat16_rn(-8.0f);
        }
        // Shared anchor experts 0, 1 + token-specific tail experts
        const int e_list[8] = {
            0, 1,
            (10 + t * 6 + 0) % E,
            (10 + t * 6 + 1) % E,
            (10 + t * 6 + 2) % E,
            (10 + t * 6 + 3) % E,
            (10 + t * 6 + 4) % E,
            (10 + t * 6 + 5) % E
        };
        const float l_list[8] = { 6.0f, 5.25f, 3.75f, 2.5f, 1.25f, 0.5f, 0.0f, -0.5f };
        for (int k = 0; k < 8; ++k) {
            x[static_cast<size_t>(t) * H + e_list[k]] = __float2bfloat16_rn(l_list[k]);
        }
    }
    return x;
}

static void cpu_reference_prune_softmax(
    const std::vector<float>& logits_row,
    int E, int K,
    const optc::tier_c::MoeRouterPruneConfig& cfg,
    bool prune_active,
    std::vector<int32_t>& out_e,
    std::vector<float>& out_w
) {
    out_e.assign(K, -1);
    out_w.assign(K, 0.0f);
    bool nonfinite = false;
    float mx = -1e30f;
    std::vector<float> vals(E, -1e30f);
    for (int e = 0; e < E; ++e) {
        float lv = logits_row[e];
        if (!std::isfinite(lv)) {
            nonfinite = true;
            lv = -1e30f;
        }
        vals[e] = lv;
        mx = std::max(mx, lv);
    }
    float sum = 0.0f;
    for (int e = 0; e < E; ++e) {
        vals[e] = std::exp(vals[e] - mx);
        sum += vals[e];
    }
    const float inv_s = 1.0f / std::max(sum, 1e-12f);
    for (int e = 0; e < E; ++e) vals[e] *= inv_s;

    std::vector<int> top_e(K, 0);
    std::vector<float> top_w(K, 0.0f);
    float w_sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bv = -1.0f;
        int be = 1000000;
        for (int e = 0; e < E; ++e) {
            if (vals[e] > bv || (vals[e] == bv && e < be)) {
                bv = vals[e];
                be = e;
            }
        }
        top_e[k] = be;
        top_w[k] = bv;
        w_sum += bv;
        vals[be] = -2.0f;
    }

    if (!prune_active || nonfinite || w_sum <= 1e-12f) {
        const float inv_w = 1.0f / std::max(w_sum, 1e-9f);
        for (int k = 0; k < K; ++k) {
            out_e[k] = top_e[k];
            out_w[k] = top_w[k] * inv_w;
        }
        return;
    }

    const int eff_min_k = cfg.effective_min_k(K);
    float cum_prev = 0.0f;
    const float w_max = top_w[0] / w_sum;
    std::vector<bool> keep(K, false);
    float s_keep = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float wn = top_w[k] / w_sum;
        const bool keep_topp = (cfg.topp >= 1.0f) || (cum_prev < cfg.topp);
        const bool keep_rel  = (cfg.min_rel_w <= 0.0f) || (wn >= cfg.min_rel_w * w_max);
        keep[k] = (k < eff_min_k) || (keep_topp && keep_rel);
        if (keep[k]) s_keep += top_w[k];
        cum_prev += wn;
    }
    for (int k = 0; k < K; ++k) {
        if (keep[k]) {
            out_e[k] = top_e[k];
            out_w[k] = top_w[k] / s_keep;
        } else {
            out_e[k] = -1;
            out_w[k] = 0.0f;
        }
    }
}

void test_part_a_bit_exact_off() {
    std::printf("  [Part A] Verifying 0-bit identity when pruning is OFF across T in {1, 4, 8, 16}...\n");
    constexpr int H = 2048, E = 256, K = 8;

    const auto h_W = make_identity_w_gate(E, H);
    const auto h_X16 = make_peaked_X(16, H, E);

    __nv_bfloat16 *d_W = nullptr, *d_X = nullptr;
    CK(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_X, h_X16.size() * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_X, h_X16.data(), h_X16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    optc::tier_c::MoeRouterPruneConfig off_cfg{};
    off_cfg.topp = 1.0f;
    off_cfg.min_rel_w = 0.0f;
    off_cfg.min_k = 0;
    off_cfg.min_t = 1;
    REQUIRE(!off_cfg.active_for(1, K), "topp=1.0, min_rel_w=0.0 must not be active for T=1");
    REQUIRE(!off_cfg.active_for(16, K), "topp=1.0, min_rel_w=0.0 must not be active for T=16");

    // 1) T=1 CSR router (`launch_router_topk_sort_fast_t1`)
    {
        float *d_logits = nullptr, *d_raw_w = nullptr, *d_tw = nullptr;
        int32_t *d_raw_e = nullptr, *d_U = nullptr, *d_aexp = nullptr, *d_toff = nullptr, *d_tids = nullptr, *d_smap = nullptr;
        CK(cudaMalloc(&d_logits, 32ULL * E * sizeof(float)));
        CK(cudaMalloc(&d_raw_e,  32ULL * K * sizeof(int32_t)));
        CK(cudaMalloc(&d_raw_w,  32ULL * K * sizeof(float)));
        CK(cudaMalloc(&d_U,      sizeof(int32_t)));
        CK(cudaMalloc(&d_aexp,   256ULL * sizeof(int32_t)));
        CK(cudaMalloc(&d_toff,   257ULL * sizeof(int32_t)));
        CK(cudaMalloc(&d_tids,   32ULL * K * sizeof(int32_t)));
        CK(cudaMalloc(&d_tw,     32ULL * K * sizeof(float)));
        CK(cudaMalloc(&d_smap,   32ULL * K * sizeof(int32_t)));

        optc::kernels::launch_router_topk_sort_fast_t1(
            d_X, d_W, d_logits, d_raw_e, d_raw_w, d_U, d_aexp, d_toff, d_tids, d_tw, d_smap,
            1, H, E, K, nullptr, nullptr, nullptr);
        int32_t u0 = 0; std::vector<int32_t> re0(K), sm0(K), ae0(K); std::vector<float> rw0(K), tw0(K);
        CK(cudaMemcpy(&u0, d_U, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(re0.data(), d_raw_e, K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rw0.data(), d_raw_w, K * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ae0.data(), d_aexp, K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tw0.data(), d_tw, K * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sm0.data(), d_smap, K * sizeof(int32_t), cudaMemcpyDeviceToHost));

        optc::kernels::launch_router_topk_sort_fast_t1(
            d_X, d_W, d_logits, d_raw_e, d_raw_w, d_U, d_aexp, d_toff, d_tids, d_tw, d_smap,
            1, H, E, K, nullptr, nullptr, &off_cfg);
        int32_t u1 = 0; std::vector<int32_t> re1(K), sm1(K), ae1(K); std::vector<float> rw1(K), tw1(K);
        CK(cudaMemcpy(&u1, d_U, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(re1.data(), d_raw_e, K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rw1.data(), d_raw_w, K * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ae1.data(), d_aexp, K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tw1.data(), d_tw, K * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sm1.data(), d_smap, K * sizeof(int32_t), cudaMemcpyDeviceToHost));

        REQUIRE(u0 == u1 && u0 == K, "T=1 off U_active mismatch");
        REQUIRE(std::memcmp(re0.data(), re1.data(), K * sizeof(int32_t)) == 0, "T=1 off raw_exp bit mismatch");
        REQUIRE(std::memcmp(rw0.data(), rw1.data(), K * sizeof(float)) == 0,   "T=1 off raw_w bit mismatch");
        REQUIRE(std::memcmp(ae0.data(), ae1.data(), K * sizeof(int32_t)) == 0, "T=1 off active_exp bit mismatch");
        REQUIRE(std::memcmp(tw0.data(), tw1.data(), K * sizeof(float)) == 0,   "T=1 off tok_weights bit mismatch");
        REQUIRE(std::memcmp(sm0.data(), sm1.data(), K * sizeof(int32_t)) == 0, "T=1 off tok_slot_map bit mismatch");

        cudaFree(d_logits); cudaFree(d_raw_e); cudaFree(d_raw_w);
        cudaFree(d_U); cudaFree(d_aexp); cudaFree(d_toff); cudaFree(d_tids); cudaFree(d_tw); cudaFree(d_smap);
    }

    // 2) T in {4, 8, 16} BF16-TC router (`launch_moe_bf16tc_router_worklist`)
    Bf16TcWsAlloc wsa;
    wsa.alloc();
    int32_t* d_raw_e = nullptr;
    float*   d_raw_w = nullptr;
    CK(cudaMalloc(&d_raw_e, 16ULL * K * sizeof(int32_t)));
    CK(cudaMalloc(&d_raw_w, 16ULL * K * sizeof(float)));

    for (int T : {4, 8, 16}) {
        optc::kernels::launch_moe_bf16tc_router_worklist(
            d_X, d_W, nullptr, wsa.ws, T, H, E, K, nullptr, d_raw_e, d_raw_w, -1, nullptr);
        int32_t u0 = 0;
        std::vector<int32_t> re0(T * K), ue0(128);
        std::vector<float> rw0(T * K), tw0(128);
        std::vector<uint32_t> mlo0(128), mhi0(128), mw20(128), mw30(128);
        CK(cudaMemcpy(&u0, wsa.ws.d_u_active, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(re0.data(), d_raw_e, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rw0.data(), d_raw_w, T * K * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ue0.data(), wsa.ws.unique_exp, u0 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tw0.data(), wsa.ws.tok_weights, T * 8 * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(mlo0.data(), wsa.ws.slot_mask_lo, u0 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(mhi0.data(), wsa.ws.slot_mask_hi, u0 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (T > 8) {
            CK(cudaMemcpy(mw20.data(), wsa.ws.slot_mask_w2, u0 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(mw30.data(), wsa.ws.slot_mask_w3, u0 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }

        optc::kernels::launch_moe_bf16tc_router_worklist(
            d_X, d_W, nullptr, wsa.ws, T, H, E, K, nullptr, d_raw_e, d_raw_w, -1, &off_cfg);
        int32_t u1 = 0;
        std::vector<int32_t> re1(T * K), ue1(128);
        std::vector<float> rw1(T * K), tw1(128);
        std::vector<uint32_t> mlo1(128), mhi1(128), mw21(128), mw31(128);
        CK(cudaMemcpy(&u1, wsa.ws.d_u_active, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(re1.data(), d_raw_e, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rw1.data(), d_raw_w, T * K * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ue1.data(), wsa.ws.unique_exp, u1 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tw1.data(), wsa.ws.tok_weights, T * 8 * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(mlo1.data(), wsa.ws.slot_mask_lo, u1 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(mhi1.data(), wsa.ws.slot_mask_hi, u1 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (T > 8) {
            CK(cudaMemcpy(mw21.data(), wsa.ws.slot_mask_w2, u1 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(mw31.data(), wsa.ws.slot_mask_w3, u1 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }

        REQUIRE(u0 == u1, "BF16-TC off U_active mismatch");
        REQUIRE(std::memcmp(re0.data(), re1.data(), T * K * sizeof(int32_t)) == 0, "BF16-TC off raw_exp bit mismatch");
        REQUIRE(std::memcmp(rw0.data(), rw1.data(), T * K * sizeof(float)) == 0,   "BF16-TC off raw_w bit mismatch");
        REQUIRE(std::memcmp(ue0.data(), ue1.data(), u0 * sizeof(int32_t)) == 0,    "BF16-TC off unique_exp bit mismatch");
        REQUIRE(std::memcmp(tw0.data(), tw1.data(), T * 8 * sizeof(float)) == 0,   "BF16-TC off tok_weights bit mismatch");
        REQUIRE(std::memcmp(mlo0.data(), mlo1.data(), u0 * sizeof(uint32_t)) == 0, "BF16-TC off slot_mask_lo bit mismatch");
        REQUIRE(std::memcmp(mhi0.data(), mhi1.data(), u0 * sizeof(uint32_t)) == 0, "BF16-TC off slot_mask_hi bit mismatch");
        if (T > 8) {
            REQUIRE(std::memcmp(mw20.data(), mw21.data(), u0 * sizeof(uint32_t)) == 0, "BF16-TC off slot_mask_w2 bit mismatch");
            REQUIRE(std::memcmp(mw30.data(), mw31.data(), u0 * sizeof(uint32_t)) == 0, "BF16-TC off slot_mask_w3 bit mismatch");
        }
    }

    wsa.free_all();
    cudaFree(d_raw_e); cudaFree(d_raw_w);
    cudaFree(d_W); cudaFree(d_X);
    std::printf("    [PASS] 0-bit identical across T in {1, 4, 8, 16}!\n");
}

void test_part_b_pruning_renorm_exactness() {
    std::printf("  [Part B] Verifying Dynamic Top-P + min_rel_w + min_k renorm & e==-1/w==0 exactness...\n");
    constexpr int H = 2048, E = 256, K = 8;

    const auto h_W   = make_identity_w_gate(E, H);
    const auto h_X20 = make_peaked_X(20, H, E);

    __nv_bfloat16 *d_W = nullptr, *d_X = nullptr;
    CK(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_X, h_X20.size() * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_X, h_X20.data(), h_X20.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    optc::tier_c::MoeRouterPruneConfig pcfg{};
    pcfg.topp      = 0.90f;
    pcfg.min_rel_w = 0.08f;
    pcfg.min_k     = 3;
    pcfg.min_t     = 1;

    // 1) BF16-TC router for T in {4, 8, 16} (covers v2_t8 and v2_512t<16> AND i2_kernel via direct launch)
    Bf16TcWsAlloc wsa;
    wsa.alloc();
    int32_t* d_raw_e = nullptr;
    float*   d_raw_w = nullptr;
    CK(cudaMalloc(&d_raw_e, 20ULL * K * sizeof(int32_t)));
    CK(cudaMalloc(&d_raw_w, 20ULL * K * sizeof(float)));

    for (int T : {4, 8, 16}) {
        // Baseline U
        optc::kernels::launch_moe_bf16tc_router_worklist(
            d_X, d_W, nullptr, wsa.ws, T, H, E, K, nullptr, d_raw_e, d_raw_w, -1, nullptr);
        int32_t u_base = 0;
        CK(cudaMemcpy(&u_base, wsa.ws.d_u_active, sizeof(int32_t), cudaMemcpyDeviceToHost));

        // Pruned run
        optc::kernels::launch_moe_bf16tc_router_worklist(
            d_X, d_W, nullptr, wsa.ws, T, H, E, K, nullptr, d_raw_e, d_raw_w, -1, &pcfg);
        int32_t u_pruned = 0;
        std::vector<int32_t> re(T * K), ue(128);
        std::vector<float> rw(T * K), tw(T * 8);
        CK(cudaMemcpy(&u_pruned, wsa.ws.d_u_active, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(re.data(), d_raw_e, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rw.data(), d_raw_w, T * K * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ue.data(), wsa.ws.unique_exp, u_pruned * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tw.data(), wsa.ws.tok_weights, T * 8 * sizeof(float), cudaMemcpyDeviceToHost));

        REQUIRE(u_pruned > 0 && u_pruned < u_base, "Expected pruned |U_T| strictly smaller than baseline");
        std::set<int32_t> expected_u;
        for (int t = 0; t < T; ++t) {
            std::vector<float> lrow(E);
            for (int e = 0; e < E; ++e) lrow[e] = __bfloat162float(h_X20[static_cast<size_t>(t) * H + e]);
            std::vector<int32_t> ref_e; std::vector<float> ref_w;
            cpu_reference_prune_softmax(lrow, E, K, pcfg, true, ref_e, ref_w);

            float sum_w = 0.0f;
            int kept = 0;
            for (int k = 0; k < K; ++k) {
                const int32_t ge = re[t * K + k];
                const float   gw = rw[t * K + k];
                const float   gtw = tw[t * 8 + k];
                REQUIRE(ge == ref_e[k], "Pruned expert ID mismatch vs CPU reference");
                REQUIRE(std::fabs(gw - ref_w[k]) < 1e-4f, "Pruned renormalized weight mismatch vs CPU reference");
                REQUIRE(std::fabs(gtw - gw) < 1e-6f, "tok_weights must match raw_w");
                if (ge < 0) {
                    REQUIRE(ge == -1 && gw == 0.0f && gtw == 0.0f, "Pruned slot must have e==-1 and w==0.0f");
                } else {
                    ++kept;
                    sum_w += gw;
                    expected_u.insert(ge);
                }
            }
            REQUIRE(kept >= pcfg.min_k && kept < K, "Kept count must obey min_k <= kept < K on peaked logits");
            REQUIRE(std::fabs(sum_w - 1.0f) < 1e-5f, "Mass-preserving renorm must sum to 1.0f");
        }
        REQUIRE(u_pruned == static_cast<int32_t>(expected_u.size()), "|U_T| must equal unique kept experts");
        for (int u = 0; u < u_pruned; ++u) {
            REQUIRE(expected_u.count(ue[u]) == 1, "unique_exp must contain only non-pruned experts");
        }
        std::printf("    [BF16-TC T=%2d] |U_T| %d -> %d (%.1f%% reduction) PASS\n",
                    T, u_base, u_pruned, 100.0 * (1.0 - double(u_pruned) / double(u_base)));
    }

    // Also test `moe_bf16tc_router_i2_kernel<8, 2, true, true>` directly
    {
        const int T = 4;
        optc::kernels::moe_bf16tc_router_i2_kernel<8, 2, true, true><<<E / 2, 256>>>(
            d_X, d_W, nullptr, wsa.ws.logits_partials, wsa.ws.sh_gate,
            wsa.ws.router_done_ctr, wsa.ws.d_u_active, wsa.ws.unique_exp,
            wsa.ws.slot_mask_lo, wsa.ws.slot_mask_hi, wsa.ws.slot_mask_w2, wsa.ws.slot_mask_w3,
            wsa.ws.tok_weights, d_raw_e, d_raw_w, T, H, E, K,
            pcfg.topp, pcfg.min_rel_w, pcfg.effective_min_k(K));
        int32_t u_i2 = 0;
        std::vector<int32_t> re(T * K);
        std::vector<float> rw(T * K);
        CK(cudaMemcpy(&u_i2, wsa.ws.d_u_active, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(re.data(), d_raw_e, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rw.data(), d_raw_w, T * K * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            float sw = 0.0f; int kept = 0;
            for (int k = 0; k < K; ++k) {
                if (re[t * K + k] >= 0) { sw += rw[t * K + k]; ++kept; }
                else { REQUIRE(re[t * K + k] == -1 && rw[t * K + k] == 0.0f, "i2 pruned slot invariant"); }
            }
            REQUIRE(kept >= pcfg.min_k && kept < K, "i2 kept count");
            REQUIRE(std::fabs(sw - 1.0f) < 1e-5f, "i2 renorm sum == 1.0f");
        }
        std::printf("    [BF16-TC i2 T=4] |U_4|=%d PASS\n", u_i2);
    }

    // 2) T=1 & T=20 CSR routers (`launch_router_topk_sort_fast_t1` + `launch_router_topk_sort`)
    {
        float *d_logits = nullptr, *d_tw = nullptr;
        int32_t *d_U = nullptr, *d_aexp = nullptr, *d_toff = nullptr, *d_tids = nullptr, *d_smap = nullptr;
        CK(cudaMalloc(&d_logits, 32ULL * E * sizeof(float)));
        CK(cudaMalloc(&d_U,      sizeof(int32_t)));
        CK(cudaMalloc(&d_aexp,   256ULL * sizeof(int32_t)));
        CK(cudaMalloc(&d_toff,   257ULL * sizeof(int32_t)));
        CK(cudaMalloc(&d_tids,   32ULL * K * sizeof(int32_t)));
        CK(cudaMalloc(&d_tw,     32ULL * K * sizeof(float)));
        CK(cudaMalloc(&d_smap,   32ULL * K * sizeof(int32_t)));

        for (int T : {1, 20}) {
            if (T == 1) {
                optc::kernels::launch_router_topk_sort_fast_t1(
                    d_X, d_W, d_logits, d_raw_e, d_raw_w, d_U, d_aexp, d_toff, d_tids, d_tw, d_smap,
                    1, H, E, K, nullptr, nullptr, &pcfg);
            } else {
                optc::kernels::launch_router_topk_sort(
                    d_X, d_W, d_logits, d_raw_e, d_raw_w, d_U, d_aexp, d_toff, d_tids, d_tw, d_smap,
                    T, H, E, K, nullptr, false, nullptr, nullptr, nullptr, nullptr, &pcfg);
            }
            int32_t u_act = 0;
            std::vector<int32_t> re(T * K), sm(T * K), toff(257);
            std::vector<float> rw(T * K), tw(T * K);
            CK(cudaMemcpy(&u_act, d_U, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(re.data(), d_raw_e, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(rw.data(), d_raw_w, T * K * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sm.data(), d_smap, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(toff.data(), d_toff, (u_act + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tw.data(), d_tw, toff[u_act] * sizeof(float), cudaMemcpyDeviceToHost));

            int tot_kept = 0;
            for (int t = 0; t < T; ++t) {
                float sw = 0.0f; int kept = 0;
                for (int k = 0; k < K; ++k) {
                    const int idx = t * K + k;
                    if (re[idx] < 0) {
                        REQUIRE(re[idx] == -1 && rw[idx] == 0.0f && sm[idx] == -1, "CSR pruned slot must have e=-1,w=0,slot=-1");
                    } else {
                        REQUIRE(sm[idx] >= 0 && sm[idx] < toff[u_act], "CSR valid slot index out of range");
                        REQUIRE(std::fabs(tw[sm[idx]] - rw[idx]) < 1e-6f, "CSR scattered weight mismatch");
                        sw += rw[idx];
                        ++kept;
                        ++tot_kept;
                    }
                }
                REQUIRE(kept >= pcfg.min_k && kept < K, "CSR kept count mismatch");
                REQUIRE(std::fabs(sw - 1.0f) < 1e-5f, "CSR renorm sum == 1.0f");
            }
            REQUIRE(toff[u_act] == tot_kept, "CSR total offsets must equal total kept slots");
            std::printf("    [CSR Router T=%2d] |U_T|=%d total_slots=%d/%d PASS\n", T, u_act, tot_kept, T * K);
        }

        cudaFree(d_logits); cudaFree(d_U); cudaFree(d_aexp);
        cudaFree(d_toff); cudaFree(d_tids); cudaFree(d_tw); cudaFree(d_smap);
    }

    wsa.free_all();
    cudaFree(d_raw_e); cudaFree(d_raw_w);
    cudaFree(d_W); cudaFree(d_X);
}

void test_part_c_nan_inf_fail_closed() {
    std::printf("  [Part C] Verifying NaN / +Inf fail-closed fallback (0 NaN outputs, k_keep == K)...\n");
    constexpr int H = 2048, E = 256, K = 8;

    const auto h_W = make_identity_w_gate(E, H);
    auto h_X = make_peaked_X(16, H, E);
    // Inject NaN into token 0 expert 5, and +Inf into token 1 expert 9 (and token 10 expert 3 for T=16!)
    const uint16_t bf16_nan = 0x7FC0u;
    const uint16_t bf16_inf = 0x7F80u;
    std::memcpy(&h_X[0 * H + 5],  &bf16_nan, sizeof(uint16_t));
    std::memcpy(&h_X[1 * H + 9],  &bf16_inf, sizeof(uint16_t));
    std::memcpy(&h_X[10 * H + 3], &bf16_nan, sizeof(uint16_t));

    __nv_bfloat16 *d_W = nullptr, *d_X = nullptr;
    CK(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    optc::tier_c::MoeRouterPruneConfig pcfg{};
    pcfg.topp = 0.85f;
    pcfg.min_rel_w = 0.10f;
    pcfg.min_k = 2;
    pcfg.min_t = 1;

    Bf16TcWsAlloc wsa;
    wsa.alloc();
    int32_t* d_raw_e = nullptr;
    float*   d_raw_w = nullptr;
    CK(cudaMalloc(&d_raw_e, 16ULL * K * sizeof(int32_t)));
    CK(cudaMalloc(&d_raw_w, 16ULL * K * sizeof(float)));

    for (int T : {8, 16}) {
        optc::kernels::launch_moe_bf16tc_router_worklist(
            d_X, d_W, nullptr, wsa.ws, T, H, E, K, nullptr, d_raw_e, d_raw_w, -1, &pcfg);
        std::vector<int32_t> re(T * K);
        std::vector<float> rw(T * K), tw(T * 8);
        CK(cudaMemcpy(re.data(), d_raw_e, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rw.data(), d_raw_w, T * K * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tw.data(), wsa.ws.tok_weights, T * 8 * sizeof(float), cudaMemcpyDeviceToHost));

        for (int t = 0; t < T; ++t) {
            int kept = 0;
            float sw = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float w = rw[t * K + k];
                const float twv = tw[t * 8 + k];
                REQUIRE(std::isfinite(w) && std::isfinite(twv), "Router output weight must never be NaN/Inf");
                if (re[t * K + k] >= 0) { ++kept; sw += w; }
            }
            REQUIRE(std::fabs(sw - 1.0f) < 1e-4f, "Sum of weights must remain 1.0f even under NaN/Inf");
            const bool poisoned_tok = (t == 0 || t == 1 || (T == 16 && t == 10));
            if (poisoned_tok) {
                REQUIRE(kept == K, "NaN/Inf token MUST fail closed with k_keep == K!");
            } else {
                REQUIRE(kept >= pcfg.min_k && kept < K, "Clean tokens must still prune normally");
            }
        }
    }

    // Also test CSR router_topk_sort_1cta_kernel<true> directly with FP32 NaN/+Inf logits
    {
        constexpr int T = 4;
        std::vector<float> h_logits(T * E, -8.0f);
        for (int t = 0; t < T; ++t) {
            h_logits[t * E + 0] = 6.0f; h_logits[t * E + 1] = 5.0f;
            h_logits[t * E + 2] = 3.0f; h_logits[t * E + 3] = 1.0f;
        }
        h_logits[0 * E + 42] = std::numeric_limits<float>::quiet_NaN();
        h_logits[2 * E + 77] = std::numeric_limits<float>::infinity();

        float *d_logits = nullptr, *d_tw = nullptr;
        int32_t *d_U = nullptr, *d_aexp = nullptr, *d_toff = nullptr, *d_tids = nullptr, *d_smap = nullptr;
        CK(cudaMalloc(&d_logits, T * E * sizeof(float)));
        CK(cudaMalloc(&d_U, sizeof(int32_t)));
        CK(cudaMalloc(&d_aexp, 256 * sizeof(int32_t)));
        CK(cudaMalloc(&d_toff, 257 * sizeof(int32_t)));
        CK(cudaMalloc(&d_tids, T * K * sizeof(int32_t)));
        CK(cudaMalloc(&d_tw, T * K * sizeof(float)));
        CK(cudaMalloc(&d_smap, T * K * sizeof(int32_t)));
        CK(cudaMemcpy(d_logits, h_logits.data(), T * E * sizeof(float), cudaMemcpyHostToDevice));

        optc::kernels::router_topk_sort_1cta_kernel<true><<<1, 256>>>(
            d_logits, d_raw_e, d_raw_w, d_U, d_aexp, d_toff, d_tids, d_tw, d_smap,
            T, K, E, nullptr, nullptr, nullptr, nullptr,
            pcfg.topp, pcfg.min_rel_w, pcfg.effective_min_k(K));
        std::vector<int32_t> re(T * K), sm(T * K);
        std::vector<float> rw(T * K);
        CK(cudaMemcpy(re.data(), d_raw_e, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rw.data(), d_raw_w, T * K * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sm.data(), d_smap, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            int kept = 0; float sw = 0.0f;
            for (int k = 0; k < K; ++k) {
                REQUIRE(std::isfinite(rw[t * K + k]), "CSR NaN/Inf fail-closed must emit finite weights");
                if (re[t * K + k] >= 0) {
                    REQUIRE(sm[t * K + k] >= 0, "Kept slot must have valid CSR index");
                    ++kept; sw += rw[t * K + k];
                }
            }
            REQUIRE(std::fabs(sw - 1.0f) < 1e-4f, "CSR NaN/Inf renorm sum == 1.0f");
            if (t == 0 || t == 2) REQUIRE(kept == K, "CSR NaN/Inf token MUST fail closed with k_keep == K!");
            else REQUIRE(kept < K, "CSR clean token must prune");
        }
        cudaFree(d_logits); cudaFree(d_U); cudaFree(d_aexp);
        cudaFree(d_toff); cudaFree(d_tids); cudaFree(d_tw); cudaFree(d_smap);
    }

    wsa.free_all();
    cudaFree(d_raw_e); cudaFree(d_raw_w);
    cudaFree(d_W); cudaFree(d_X);
    std::printf("    [PASS] NaN / +Inf fail-closed verified across BF16-TC & CSR routers!\n");
}

void test_part_d_down_smem_nan_and_reduce_safety() {
    std::printf("  [Part D] Verifying Down kernels against NaN-poisoned ybuf SMEM + grouped reduce sl<0 safety...\n");
    constexpr int H = 2048, I = 512, E = 16, K = 8;

    // Allocate tiny 16-expert NVFP4 Wd bank: Wd[e, h, i] = +Wd_s2[e]
    std::vector<uint64_t> h_wd_q4(static_cast<size_t>(E) * H * (I / 16), kNvfp4AllPlusOneQ4);
    std::vector<uint8_t>  h_wd_s1(static_cast<size_t>(E) * H * (I / 16), kUe4m3One);
    std::vector<float>    h_wd_s2(E);
    for (int e = 0; e < E; ++e) h_wd_s2[e] = 0.01f * static_cast<float>(e + 1);

    uint64_t* d_wd_q4 = nullptr;
    uint8_t*  d_wd_s1 = nullptr;
    float*    d_wd_s2 = nullptr;
    uint32_t* d_sink  = nullptr;
    __nv_bfloat16* d_Y = nullptr;
    CK(cudaMalloc(&d_wd_q4, h_wd_q4.size() * sizeof(uint64_t)));
    CK(cudaMalloc(&d_wd_s1, h_wd_s1.size() * sizeof(uint8_t)));
    CK(cudaMalloc(&d_wd_s2, h_wd_s2.size() * sizeof(float)));
    CK(cudaMalloc(&d_sink,  256ULL * sizeof(uint32_t)));
    CK(cudaMalloc(&d_Y,     16ULL * H * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_wd_q4, h_wd_q4.data(), h_wd_q4.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wd_s1, h_wd_s1.data(), h_wd_s1.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wd_s2, h_wd_s2.data(), h_wd_s2.size() * sizeof(float), cudaMemcpyHostToDevice));

    Bf16TcWsAlloc wsa;
    wsa.alloc();

    // Populate Mid_bf16[n*8+k, :] = (k < 3) ? (0.5f * (n+1) / 16.0f) : NaN!
    // Pruned slots (k >= 3) have tok_weights == 0.0f and are NOT in slot_mask_*!
    for (int T : {4, 8, 16}) {
        std::vector<__nv_bfloat16> h_mid(128ULL * I, __float2bfloat16_rn(0.0f));
        std::vector<float> h_tw(128, 0.0f);
        std::vector<int32_t> h_uexp(128, 0);
        std::vector<uint32_t> h_mlo(128, 0u), h_mhi(128, 0u), h_mw2(128, 0u), h_mw3(128, 0u);
        // Active unique experts: e = 0, 1, 2 (only slots k=0,1,2 active; k=3..7 pruned!)
        const int32_t U = 3;
        const float w_kept[3] = {0.5f, 0.3f, 0.2f};
        for (int u = 0; u < U; ++u) h_uexp[u] = u;
        for (int n = 0; n < T; ++n) {
            const float xval = 0.0625f * static_cast<float>((n % 4) + 1);
            for (int k = 0; k < 3; ++k) {
                h_tw[n * 8 + k] = w_kept[k];
                const int wd = n >> 2;
                const uint32_t bit = 1u << ((n & 3) * 8 + k);
                if (wd == 0) h_mlo[k] |= bit;
                else if (wd == 1) h_mhi[k] |= bit;
                else if (wd == 2) h_mw2[k] |= bit;
                else h_mw3[k] |= bit;
                for (int i = 0; i < I; ++i) {
                    h_mid[(static_cast<size_t>(n) * 8 + k) * I + i] = __float2bfloat16_rn(xval);
                }
            }
            // Deliberately fill pruned Mid rows with NaN too!
            const uint16_t bf16_nan = 0x7FC0u;
            __nv_bfloat16 nan_bf16;
            std::memcpy(&nan_bf16, &bf16_nan, sizeof(uint16_t));
            for (int k = 3; k < 8; ++k) {
                h_tw[n * 8 + k] = 0.0f;
                for (int i = 0; i < I; ++i) {
                    h_mid[(static_cast<size_t>(n) * 8 + k) * I + i] = nan_bf16;
                }
            }
        }
        std::vector<float> h_sh_gate(16, 1.0f);
        CK(cudaMemcpy(wsa.ws.mid_bf16,     h_mid.data(),     h_mid.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(wsa.ws.tok_weights,  h_tw.data(),      128 * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(wsa.ws.d_u_active,   &U,               sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(wsa.ws.unique_exp,   h_uexp.data(),    128 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(wsa.ws.slot_mask_lo, h_mlo.data(),     128 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(wsa.ws.slot_mask_hi, h_mhi.data(),     128 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(wsa.ws.slot_mask_w2, h_mw2.data(),     128 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(wsa.ws.slot_mask_w3, h_mw3.data(),     128 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(wsa.ws.sh_gate,      h_sh_gate.data(), 16 * sizeof(float), cudaMemcpyHostToDevice));

        auto verify_y = [&](const char* label) {
            std::vector<__nv_bfloat16> h_Y(static_cast<size_t>(T) * H);
            CK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            float max_err = 0.0f;
            for (int n = 0; n < T; ++n) {
                const float xval = 0.0625f * static_cast<float>((n % 4) + 1);
                // dot(Mid, Wd) = I * xval * 1.0 * Wd_s2[k]
                float ref = 0.0f;
                for (int k = 0; k < 3; ++k) ref += w_kept[k] * (static_cast<float>(I) * xval * h_wd_s2[k]);
                for (int h = 0; h < H; ++h) {
                    const float got = __bfloat162float(h_Y[static_cast<size_t>(n) * H + h]);
                    REQUIRE(std::isfinite(got), "Down kernel emitted NaN/Inf from poisoned ybuf SMEM!");
                    max_err = std::max(max_err, std::fabs(got - ref));
                }
            }
            REQUIRE(max_err < 1e-2f, "Down kernel pruned output error exceeds tolerance");
            std::printf("    [%s T=%2d] 0 NaNs, max_err=%.5f PASS\n", label, T, max_err);
        };

        // Poison SMEM right before launching default Down kernel (`s1_down` for T=4/8, `v2_down` for T=16)
        poison_smem_nan_kernel<<<256, 256>>>(d_sink);
        optc::kernels::launch_moe_bf16tc_down_combine_hc(
            d_wd_q4, d_wd_s1, d_wd_s2, wsa.ws, nullptr, nullptr, nullptr,
            T, K, H, I, nullptr, d_Y);
        CK(cudaDeviceSynchronize());
        verify_y(T <= 8 ? "s1_down_128_nobar_l1s1" : "v2_down_1k_128cta_par4_t16");

        // Also explicitly verify `moe_bf16tc_down_combine_hc_kernel` (T<=8) / `moe_bf16tc_down_combine_hc_t16_kernel` (T=16)
        poison_smem_nan_kernel<<<256, 256>>>(d_sink);
        const dim3 grid(static_cast<unsigned int>(H / 16));
        if (T <= 4) {
            optc::kernels::moe_bf16tc_down_combine_hc_kernel<4, 512><<<grid, 512>>>(
                wsa.ws.mid_bf16, d_wd_q4, d_wd_s1, d_wd_s2,
                wsa.ws.d_u_active, wsa.ws.unique_exp, wsa.ws.slot_mask_lo, wsa.ws.slot_mask_hi,
                wsa.ws.tok_weights, wsa.ws.sh_gate, nullptr, nullptr, nullptr, d_Y, T, K, H, I);
        } else if (T <= 8) {
            optc::kernels::moe_bf16tc_down_combine_hc_kernel<8, 512><<<grid, 512>>>(
                wsa.ws.mid_bf16, d_wd_q4, d_wd_s1, d_wd_s2,
                wsa.ws.d_u_active, wsa.ws.unique_exp, wsa.ws.slot_mask_lo, wsa.ws.slot_mask_hi,
                wsa.ws.tok_weights, wsa.ws.sh_gate, nullptr, nullptr, nullptr, d_Y, T, K, H, I);
        } else {
            optc::kernels::moe_bf16tc_down_combine_hc_t16_kernel<512><<<grid, 512>>>(
                wsa.ws.mid_bf16, d_wd_q4, d_wd_s1, d_wd_s2,
                wsa.ws.d_u_active, wsa.ws.unique_exp,
                wsa.ws.slot_mask_lo, wsa.ws.slot_mask_hi, wsa.ws.slot_mask_w2, wsa.ws.slot_mask_w3,
                wsa.ws.tok_weights, wsa.ws.sh_gate, nullptr, nullptr, nullptr, d_Y, T, K, H, I);
        }
        CK(cudaDeviceSynchronize());
        verify_y(T <= 8 ? "bf16tc_down_combine_hc" : "bf16tc_down_combine_hc_t16");
    }

    // Grouped reduce `sl < 0` safety (`moe_deterministic_reduce_fast_kernel` & `moe_reduce_shared_hc_wb_kernel`)
    {
        constexpr int T = 4;
        const int n_valid_slots = 12; // 3 active slots per token, 5 pruned (-1)
        std::vector<__nv_bfloat16> h_slots_bf16(static_cast<size_t>(n_valid_slots) * H);
        std::vector<float>         h_slots_f32(static_cast<size_t>(n_valid_slots) * H);
        std::vector<int32_t>       h_smap(T * K, -1);
        int cursor = 0;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 3; ++k) {
                const float v = static_cast<float>((t + 1) * 0.25f + k * 0.125f);
                h_smap[t * K + k] = cursor;
                for (int h = 0; h < H; ++h) {
                    h_slots_bf16[static_cast<size_t>(cursor) * H + h] = __float2bfloat16_rn(v);
                    h_slots_f32[static_cast<size_t>(cursor) * H + h]  = v;
                }
                ++cursor;
            }
            // k = 3..7 remain -1 (pruned!)
        }

        __nv_bfloat16 *d_slots_bf16 = nullptr, *d_shared = nullptr, *d_xhc4 = nullptr;
        float *d_slots_f32 = nullptr, *d_y_f32 = nullptr, *d_hc_inj = nullptr;
        int32_t *d_smap = nullptr;
        CK(cudaMalloc(&d_slots_bf16, h_slots_bf16.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_slots_f32,  h_slots_f32.size() * sizeof(float)));
        CK(cudaMalloc(&d_smap,       h_smap.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_y_f32,      static_cast<size_t>(T) * H * sizeof(float)));
        CK(cudaMalloc(&d_shared,     static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_xhc4,       static_cast<size_t>(T) * 4 * H * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_hc_inj,     static_cast<size_t>(T) * 4 * sizeof(float)));

        CK(cudaMemcpy(d_slots_bf16, h_slots_bf16.data(), h_slots_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_slots_f32,  h_slots_f32.data(),  h_slots_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_smap,       h_smap.data(),       h_smap.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_shared, 0, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
        CK(cudaMemset(d_xhc4,   0, static_cast<size_t>(T) * 4 * H * sizeof(__nv_bfloat16)));
        std::vector<float> h_inj(T * 4, 0.0f); // 2/(1+exp(0)) == 1.0f
        CK(cudaMemcpy(d_hc_inj, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));

        optc::kernels::launch_moe_deterministic_reduce_bf16(d_slots_bf16, d_smap, d_Y, T, K, H);
        optc::kernels::launch_moe_deterministic_reduce_f32_to_f32(d_slots_f32, d_smap, d_y_f32, T, K, H);
        optc::kernels::moe_reduce_shared_hc_wb_kernel<<<dim3(T, 8), 128>>>(
            d_slots_bf16, d_smap, d_shared, d_shared, nullptr, d_hc_inj, d_xhc4, T, K, H);
        CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_Y(T * H), h_xhc4(T * 4 * H);
        std::vector<float> h_yf32(T * H);
        CK(cudaMemcpy(h_Y.data(),    d_Y,     h_Y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_yf32.data(), d_y_f32, h_yf32.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_xhc4.data(), d_xhc4,  h_xhc4.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        for (int t = 0; t < T; ++t) {
            const float expected = 3.0f * (t + 1) * 0.25f + (0.0f + 0.125f + 0.25f);
            REQUIRE(std::fabs(__bfloat162float(h_Y[t * H]) - expected) < 1e-2f, "det_reduce_bf16 pruned mismatch");
            REQUIRE(std::fabs(h_yf32[t * H] - expected) < 1e-5f, "det_reduce_f32 pruned mismatch");
            REQUIRE(std::fabs(__bfloat162float(h_xhc4[t * 4 * H]) - expected) < 1e-2f, "reduce_shared_hc_wb pruned mismatch");
        }

        // P0 #2 + P1 #2 regressions: `moe_deterministic_reduce_vec_kernel`, `moe_deterministic_reduce_kernel`,
        // `moe_reduce_shared_hc_wb_baseline_kernel`, and `moe_deterministic_reduce_stripe_bf16_kernel<8>` with `slots[k] == -1`!
        CK(cudaMemset(d_Y, 0, T * H * sizeof(__nv_bfloat16)));
        optc::kernels::moe_deterministic_reduce_vec_kernel<<<T, 256>>>(d_slots_bf16, d_smap, d_Y, T, K, H);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            const float expected = 3.0f * (t + 1) * 0.25f + (0.0f + 0.125f + 0.25f);
            for (int h = 0; h < H; ++h) {
                REQUIRE(std::fabs(__bfloat162float(h_Y[t * H + h]) - expected) < 1e-2f, "det_reduce_vec pruned mismatch");
            }
        }

        CK(cudaMemset(d_Y, 0, T * H * sizeof(__nv_bfloat16)));
        optc::kernels::moe_deterministic_reduce_kernel<<<T, 256>>>(d_slots_bf16, d_smap, d_Y, T, K, H);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            const float expected = 3.0f * (t + 1) * 0.25f + (0.0f + 0.125f + 0.25f);
            REQUIRE(std::fabs(__bfloat162float(h_Y[t * H]) - expected) < 1e-2f, "det_reduce_scalar pruned mismatch");
        }

        CK(cudaMemset(d_xhc4, 0, T * 4 * H * sizeof(__nv_bfloat16)));
        optc::kernels::moe_reduce_shared_hc_wb_baseline_kernel<<<dim3(T, 8), 128>>>(
            d_slots_bf16, d_smap, d_shared, d_shared, nullptr, d_hc_inj, d_xhc4, T, K, H);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_xhc4.data(), d_xhc4, h_xhc4.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            const float expected = 3.0f * (t + 1) * 0.25f + (0.0f + 0.125f + 0.25f);
            REQUIRE(std::fabs(__bfloat162float(h_xhc4[t * 4 * H]) - expected) < 1e-2f, "reduce_shared_hc_wb_baseline pruned mismatch");
        }

        CK(cudaMemset(d_Y, 0, T * H * sizeof(__nv_bfloat16)));
        optc::kernels::moe_deterministic_reduce_stripe_bf16_kernel<8><<<(T + 7) / 8, 256>>>(
            d_slots_bf16, d_smap, d_Y, T, K, H, 0, H);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            const float expected = 3.0f * (t + 1) * 0.25f + (0.0f + 0.125f + 0.25f);
            REQUIRE(std::fabs(__bfloat162float(h_Y[t * H]) - expected) < 1e-2f, "det_reduce_stripe_bf16 pruned mismatch");
        }
        std::printf("    [Grouped Reduce sl<0] det_reduce_{bf16,f32,vec,scalar,stripe} + reduce_shared_hc_wb{,_baseline} PASS\n");

        cudaFree(d_slots_bf16); cudaFree(d_slots_f32); cudaFree(d_smap);
        cudaFree(d_y_f32); cudaFree(d_shared); cudaFree(d_xhc4); cudaFree(d_hc_inj);
    }

    wsa.free_all();
    cudaFree(d_wd_q4); cudaFree(d_wd_s1); cudaFree(d_wd_s2);
    cudaFree(d_sink); cudaFree(d_Y);
}

void test_part_e_sticky_router_accum_and_graph() {
    std::printf("  [Part E] Verifying StickyRouterAccum exact |U_T|, k_eff, pruned%%, Jaccard & CUDA-Graph replay...\n");
    constexpr int T = 8, K = 8, E = 256;

    // 6 active rows (d_active_T = 6 < T = 8), each with 4 kept experts (4 pruned = -1):
    //   kept experts for token t: {0, 1, 2, 10 + t}
    //   => |U_6| = 3 + 6 = 9
    //   => active_slots = 6 * 4 = 24, nominal_slots = 6 * 8 = 48 (50.0% pruned, k_eff = 4.0)
    //   => consecutive Jaccard for every adjacent pair (t-1, t): inter=3 ({0,1,2}), union=5 -> 0.600
    //   => hbm_ratio = 9 / min(256, 48) = 9 / 48 = 0.1875
    std::vector<int32_t> h_ids(T * K, -1);
    for (int t = 0; t < T; ++t) {
        h_ids[t * K + 0] = 0;
        h_ids[t * K + 1] = 1;
        h_ids[t * K + 2] = 2;
        h_ids[t * K + 3] = 10 + t;
        // slots 4..7 remain -1 (pruned); rows 6..7 ignored because d_active_T = 6!
    }
    const int32_t h_active_T = 6;

    int32_t *d_ids = nullptr, *d_act_T = nullptr;
    optc::tier_c::StickyRouterAccum* d_acc = nullptr;
    CK(cudaMalloc(&d_ids,   T * K * sizeof(int32_t)));
    CK(cudaMalloc(&d_act_T, sizeof(int32_t)));
    CK(cudaMalloc(&d_acc,   sizeof(optc::tier_c::StickyRouterAccum)));
    CK(cudaMemcpy(d_ids, h_ids.data(), T * K * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_act_T, &h_active_T, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_acc, 0, sizeof(optc::tier_c::StickyRouterAccum)));

    // Capture into a CUDA Graph and replay 3 times!
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    optc::tier_c::launch_sticky_router_telemetry_accum(d_ids, T, K, E, d_act_T, d_acc, st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

    for (int r = 0; r < 3; ++r) {
        CK(cudaGraphLaunch(ge, st));
    }
    CK(cudaStreamSynchronize(st));

    optc::tier_c::StickyRouterAccum out{};
    CK(cudaMemcpy(&out, d_acc, sizeof(out), cudaMemcpyDeviceToHost));

    const double mean_t   = static_cast<double>(out.sum_tokens) / static_cast<double>(out.sample_count);
    const double mean_u   = static_cast<double>(out.sum_unique_experts) / static_cast<double>(out.sample_count);
    const double k_eff    = static_cast<double>(out.sum_active_slots) / static_cast<double>(out.sum_tokens);
    const double pruned_p = (1.0 - static_cast<double>(out.sum_active_slots) / static_cast<double>(out.sum_nominal_slots)) * 100.0;
    const double mean_j   = out.sum_jaccard / static_cast<double>(out.sample_count);
    const double mean_hbm = out.sum_hbm_ratio / static_cast<double>(out.sample_count);

    std::printf("    [StickyRouterAccum x3 Graph] samples=%llu mean_T=%.2f mean_U=%.2f k_eff=%.2f/%d pruned=%.1f%% jaccard=%.3f hbm_ratio=%.4f\n",
                static_cast<unsigned long long>(out.sample_count),
                mean_t, mean_u, k_eff, K, pruned_p, mean_j, mean_hbm);

    REQUIRE(out.sample_count == 3ULL, "sample_count must be 3");
    REQUIRE(out.sum_tokens == 18ULL, "sum_tokens must be 3 * 6 = 18");
    REQUIRE(out.sum_unique_experts == 27ULL, "sum_unique_experts must be 3 * 9 = 27");
    REQUIRE(out.sum_active_slots == 72ULL, "sum_active_slots must be 3 * 24 = 72");
    REQUIRE(out.sum_nominal_slots == 144ULL, "sum_nominal_slots must be 3 * 48 = 144");
    REQUIRE(std::fabs(k_eff - 4.0) < 1e-6, "k_eff must be 4.0");
    REQUIRE(std::fabs(pruned_p - 50.0) < 1e-6, "pruned_pct must be 50.0%");
    REQUIRE(std::fabs(mean_j - 0.6) < 1e-6, "mean Jaccard must be 0.600");
    REQUIRE(std::fabs(mean_hbm - 0.1875) < 1e-6, "mean hbm_ratio must be 9/48 = 0.1875");

    // Verify MoeRouterPruneConfig helper semantics
    optc::tier_c::MoeRouterPruneConfig cfg{};
    REQUIRE(!cfg.active_for(8, 8), "Default config must be OFF");
    cfg.topp = 0.95f;
    REQUIRE(!cfg.active_for(1, 8), "Default min_t=2 must keep T=1 OFF");
    REQUIRE(cfg.active_for(2, 8),  "Default min_t=2 must be ON at T=2");
    REQUIRE(cfg.effective_min_k(8) == 4, "Auto min_k for K=8 must be 4");
    REQUIRE(cfg.effective_min_k(10) == 5, "Auto min_k for K=10 must be 5");
    cfg.min_k = 8;
    REQUIRE(!cfg.active_for(8, 8), "min_k >= K must disable pruning");

    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    CK(cudaStreamDestroy(st));
    cudaFree(d_ids); cudaFree(d_act_T); cudaFree(d_acc);
    std::printf("    [PASS] StickyRouterAccum & CUDA-Graph replay verified!\n");
}

void test_part_f_edge_bounds_and_override() {
    std::printf("  [Part F] Verifying min_t=2 on T=1, K=1, min_k==K, and router_fused_override==0 -> i2<PRUNE_EN>...\n");
    constexpr int H = 2048, E = 256, K = 8;

    const auto h_W = make_identity_w_gate(E, H);
    const auto h_X = make_peaked_X(4, H, E);
    __nv_bfloat16 *d_W = nullptr, *d_X = nullptr;
    CK(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    Bf16TcWsAlloc wsa;
    wsa.alloc();
    int32_t* d_raw_e = nullptr;
    float*   d_raw_w = nullptr;
    CK(cudaMalloc(&d_raw_e, 16ULL * K * sizeof(int32_t)));
    CK(cudaMalloc(&d_raw_w, 16ULL * K * sizeof(float)));

    // F1) `min_t=2` on actual `T=1` launch: MUST NOT prune (keeps all K=8)!
    {
        optc::tier_c::MoeRouterPruneConfig p_mt2{0.50f, 0.25f, 2, 2};
        optc::kernels::launch_moe_bf16tc_router_worklist(
            d_X, d_W, nullptr, wsa.ws, 1, H, E, K, nullptr, d_raw_e, d_raw_w, -1, &p_mt2);
        std::vector<int32_t> re(K);
        std::vector<float>   rw(K);
        CK(cudaMemcpy(re.data(), d_raw_e, K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rw.data(), d_raw_w, K * sizeof(float),   cudaMemcpyDeviceToHost));
        float sw = 0.0f;
        for (int k = 0; k < K; ++k) {
            REQUIRE(re[k] >= 0, "min_t=2 on T=1 must keep all K experts");
            sw += rw[k];
        }
        REQUIRE(std::fabs(sw - 1.0f) < 1e-5f, "min_t=2 on T=1 weight sum == 1.0f");
    }

    // F2) `min_k == K` on T=4: MUST keep all K=8!
    {
        optc::tier_c::MoeRouterPruneConfig p_eq{0.50f, 0.25f, K, 1};
        optc::kernels::launch_moe_bf16tc_router_worklist(
            d_X, d_W, nullptr, wsa.ws, 4, H, E, K, nullptr, d_raw_e, d_raw_w, -1, &p_eq);
        std::vector<int32_t> re(4 * K);
        CK(cudaMemcpy(re.data(), d_raw_e, 4 * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 4 * K; ++i) REQUIRE(re[i] >= 0, "min_k == K must keep all slots");
    }

    // F3) `K=1` on T=4: MUST keep all 4 slots with weight 1.0f!
    {
        optc::tier_c::MoeRouterPruneConfig p_k1{0.50f, 0.25f, 1, 1};
        optc::kernels::launch_moe_bf16tc_router_worklist(
            d_X, d_W, nullptr, wsa.ws, 4, H, E, 1, nullptr, d_raw_e, d_raw_w, -1, &p_k1);
        std::vector<int32_t> re(4);
        std::vector<float>   rw(4);
        CK(cudaMemcpy(re.data(), d_raw_e, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rw.data(), d_raw_w, 4 * sizeof(float),   cudaMemcpyDeviceToHost));
        for (int t = 0; t < 4; ++t) {
            REQUIRE(re[t] == 0 && std::fabs(rw[t] - 1.0f) < 1e-5f, "K=1 must pick top-1 expert with weight 1.0f");
        }
    }

    // F4) `router_fused_override == 0` with `prune_active == true` routes to `i2<PRUNE_EN>` cleanly!
    {
        optc::tier_c::MoeRouterPruneConfig p_on{0.90f, 0.08f, 3, 1};
        optc::kernels::launch_moe_bf16tc_router_worklist(
            d_X, d_W, nullptr, wsa.ws, 4, H, E, K, nullptr, d_raw_e, d_raw_w, /*router_fused_override=*/0, &p_on);
        std::vector<int32_t> re(4 * K);
        std::vector<float>   rw(4 * K);
        CK(cudaMemcpy(re.data(), d_raw_e, 4 * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rw.data(), d_raw_w, 4 * K * sizeof(float),   cudaMemcpyDeviceToHost));
        for (int t = 0; t < 4; ++t) {
            int kept = 0; float sw = 0.0f;
            for (int k = 0; k < K; ++k) {
                if (re[t * K + k] >= 0) { ++kept; sw += rw[t * K + k]; }
            }
            REQUIRE(kept >= 3 && kept < K, "override=0 i2<PRUNE_EN> must prune on peaked logits");
            REQUIRE(std::fabs(sw - 1.0f) < 1e-5f, "override=0 i2<PRUNE_EN> weight sum == 1.0f");
        }
    }

    wsa.free_all();
    cudaFree(d_raw_e); cudaFree(d_raw_w);
    cudaFree(d_W); cudaFree(d_X);
    std::printf("    [PASS] min_t=2 on T=1, K=1, min_k==K, and router_fused_override==0 verified!\n");
}

} // namespace

int main() {
    std::printf("[B8-0 Qwen4] Running MoE Coalescing, Dynamic Top-P, Down NaN-Safety & Telemetry Tests...\n");
    test_part_a_bit_exact_off();
    test_part_b_pruning_renorm_exactness();
    test_part_c_nan_inf_fail_closed();
    test_part_d_down_smem_nan_and_reduce_safety();
    test_part_e_sticky_router_accum_and_graph();
    test_part_f_edge_bounds_and_override();
    std::printf("ALL B8-0 QWEN4 MOE COALESCING TESTS PASSED!\n");
    return 0;
}
