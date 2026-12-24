// Track A Rank 8 (`A2`) Unit, 0-ULP Bit-Exact Parity & Determinism Gate:
//   - Verifies Mixed-TM (`BM=32 / BM=64 / BM=128`) 1-Term NVFP4 MoE Prefill
//     (`kernels/moe_nvfp4_mixed_tm_prefill.cuh`) matches baseline `BM=128` (`y2` GU + `m3` Down)
//     BIT-FOR-BIT (`diff_bits == 0` on `M_q4_hi`, `M_s1_hi`, `OutSlots`, and `Y_reduced`) across:
//       1. Zipf-skewed Qwen4 geometry (`E=24, H=2048, I=512`, `cnt` hitting all 3 buckets: 1..289)
//       2. `K=4`, `K=6` (Qwen4 default), AND `K=5` (generic `K_FIXED=0` with `H_stripe=128` -> warp-divergence safety!)
//       3. Odd `n_k128` (`I=640`, Flash-Next geometry) and multi-iteration `U > 256` (`E=272`) tile-builder check
//       4. Uniform `BM=32`, Uniform `BM=64`, and 3-bucket Mixed-TM (`diff_bits == 0` on `M_q4`, `M_s1`, `Y_bf16`)
//       5. `WRITE_OUT_SLOTS = false` (`atomicAdd` path cosine `> 0.99999`) + 10x bit-exact determinism

#include "moe_nvfp4_tc_prefill.cuh"
#include "moe_nvfp4_mixed_tm_prefill.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

namespace {

double cosine_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double fa = static_cast<double>(__bfloat162float(__ushort_as_bfloat16(a[i])));
        const double fb = static_cast<double>(__bfloat162float(__ushort_as_bfloat16(b[i])));
        dot += fa * fb;
        na  += fa * fa;
        nb  += fb * fb;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
}

void run_mixed_tm_suite(const char* label, int H_stripe, int K, int I_dim) {
    printf("\n=== A2 Suite (%s, H_stripe=%d, K=%d, I=%d): Mixed-TM BM=32/64/128 vs BM=128 ===\n", label, H_stripe, K, I_dim);
    constexpr int E = 24, H = 2048;
    const int I = I_dim;
    // Deliberately exercise EVERY boundary across all 3 buckets:
    //   Bucket 32: 1, 7, 16, 31, 32, 129 (128+1), 160 (128+32), 260 (256+4), 15 -> 9 tiles
    //   Bucket 64: 33, 47, 63, 64, 161 (128+33), 192 (128+64), 289 (256+33), 40 -> 8 tiles
    //   Bucket 128: 65, 96, 127, 128, 129(1), 160(1), 161(1), 192(1), 193(2), 256(2), 260(2), 289(2) -> 16 tiles
    const int counts[E] = {
        1, 7, 16, 31, 32, 33, 47, 63, 64, 65, 96, 127,
        128, 129, 160, 161, 192, 193, 256, 260, 289, 0, 15, 40
    };
    int M_total = 0;
    std::vector<int32_t> h_active, h_offsets;
    h_offsets.push_back(0);
    for (int e = 0; e < E; ++e) {
        if (counts[e] > 0) {
            h_active.push_back(e);
            M_total += counts[e];
            h_offsets.push_back(M_total);
        }
    }
    const int rem_k = M_total % K;
    if (rem_k != 0) {
        const int add = K - rem_k;
        M_total += add;
        h_offsets.back() += add;
    }
    int exp_n128 = 0, exp_n64 = 0, exp_n32 = 0;
    for (size_t u = 0; u < h_active.size(); ++u) {
        const int c = h_offsets[u + 1] - h_offsets[u];
        const int nf = c >> 7, r = c & 127;
        exp_n128 += nf + ((r > 64) ? 1 : 0);
        if (r > 32 && r <= 64) ++exp_n64;
        else if (r > 0 && r <= 32) ++exp_n32;
    }
    const int U = static_cast<int>(h_active.size());
    const int T = M_total / K;
    printf("  U=%d active experts, T=%d tokens (K=%d, M_total=%d)\n", U, T, K, M_total);

    std::mt19937 rng(202602u + static_cast<uint32_t>(H_stripe));
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);
    std::uniform_int_distribution<int> s1d(16, 96);

    std::vector<__nv_bfloat16> hX(static_cast<size_t>(T) * H);
    for (auto& x : hX) x = __float2bfloat16_rn(nd(rng));

    // Random valid token-to-slot assignment (bijection of T*K slots)
    std::vector<int32_t> perm(M_total);
    for (int i = 0; i < M_total; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> h_tok_ids(M_total), h_slot_map(M_total);
    std::vector<float>   h_tok_w(M_total);
    for (int slot = 0; slot < M_total; ++slot) {
        const int flat = perm[slot];
        h_tok_ids[slot] = flat / K;
        h_slot_map[flat] = slot;
        h_tok_w[slot] = 0.25f + 0.05f * static_cast<float>(flat % K);
    }

    const size_t wgu_q4_n = static_cast<size_t>(E) * I * (H >> 4);
    const size_t wgu_s1_n = static_cast<size_t>(E) * I * (H >> 4);
    const size_t wd_q4_n  = static_cast<size_t>(E) * H * (I >> 4);
    const size_t wd_s1_n  = static_cast<size_t>(E) * H * (I >> 4);

    std::vector<uint64_t> hWg_q4(wgu_q4_n), hWu_q4(wgu_q4_n), hWd_q4(wd_q4_n);
    std::vector<uint8_t>  hWg_s1(wgu_s1_n), hWu_s1(wgu_s1_n), hWd_s1(wd_s1_n);
    std::vector<float>    hWg_s2(E, 0.02f), hWu_s2(E, 0.02f), hWd_s2(E, 0.02f);
    for (auto& v : hWg_q4) v = (static_cast<uint64_t>(u32d(rng)) << 32) | u32d(rng);
    for (auto& v : hWu_q4) v = (static_cast<uint64_t>(u32d(rng)) << 32) | u32d(rng);
    for (auto& v : hWd_q4) v = (static_cast<uint64_t>(u32d(rng)) << 32) | u32d(rng);
    for (auto& v : hWg_s1) v = static_cast<uint8_t>(s1d(rng));
    for (auto& v : hWu_s1) v = static_cast<uint8_t>(s1d(rng));
    for (auto& v : hWd_s1) v = static_cast<uint8_t>(s1d(rng));

    // Device allocations
    __nv_bfloat16 *dX = nullptr, *dOutRef = nullptr, *dOutMix = nullptr, *dYRef = nullptr, *dYMix = nullptr;
    uint32_t *dXq4 = nullptr, *dMq4Ref = nullptr, *dMq4Mix = nullptr;
    uint8_t  *dXs1 = nullptr, *dMs1Ref = nullptr, *dMs1Mix = nullptr;
    uint64_t *dWg_q4 = nullptr, *dWu_q4 = nullptr, *dWd_q4 = nullptr;
    uint8_t  *dWg_s1 = nullptr, *dWu_s1 = nullptr, *dWd_s1 = nullptr;
    float    *dWg_s2 = nullptr, *dWu_s2 = nullptr, *dWd_s2 = nullptr, *dTokW = nullptr;
    int32_t  *dActive = nullptr, *dOffsets = nullptr, *dTokIds = nullptr, *dSlotMap = nullptr, *dU = nullptr;
    optc::kernels::MoeTcTile *dTilesRef = nullptr, *dTiles128 = nullptr, *dTiles64 = nullptr, *dTiles32 = nullptr;
    int32_t *dNRef = nullptr, *dN128 = nullptr, *dN64 = nullptr, *dN32 = nullptr;

    const int max_tiles = U + (M_total + 127) / 128 + 16;
    const size_t mq4_n = static_cast<size_t>(M_total) * (I >> 3);
    const size_t ms1_n = static_cast<size_t>(M_total) * (I >> 4);
    const size_t out_n = static_cast<size_t>(M_total) * H_stripe;

    CK(cudaMalloc(&dX, hX.size() * 2));
    CK(cudaMalloc(&dOutRef, out_n * 2));
    CK(cudaMalloc(&dOutMix, out_n * 2));
    CK(cudaMalloc(&dYRef, static_cast<size_t>(T) * H * 2));
    CK(cudaMalloc(&dYMix, static_cast<size_t>(T) * H * 2));
    CK(cudaMalloc(&dXq4, static_cast<size_t>(T) * (H >> 3) * 4));
    CK(cudaMalloc(&dXs1, static_cast<size_t>(T) * (H >> 4)));
    CK(cudaMalloc(&dMq4Ref, mq4_n * 4));
    CK(cudaMalloc(&dMs1Ref, ms1_n));
    CK(cudaMalloc(&dMq4Mix, mq4_n * 4));
    CK(cudaMalloc(&dMs1Mix, ms1_n));
    CK(cudaMalloc(&dWg_q4, wgu_q4_n * 8)); CK(cudaMalloc(&dWu_q4, wgu_q4_n * 8)); CK(cudaMalloc(&dWd_q4, wd_q4_n * 8));
    CK(cudaMalloc(&dWg_s1, wgu_s1_n));     CK(cudaMalloc(&dWu_s1, wgu_s1_n));     CK(cudaMalloc(&dWd_s1, wd_s1_n));
    CK(cudaMalloc(&dWg_s2, E * 4));        CK(cudaMalloc(&dWu_s2, E * 4));        CK(cudaMalloc(&dWd_s2, E * 4));
    CK(cudaMalloc(&dTokW, M_total * 4));
    CK(cudaMalloc(&dActive, U * 4));
    CK(cudaMalloc(&dOffsets, (U + 1) * 4));
    CK(cudaMalloc(&dTokIds, M_total * 4));
    CK(cudaMalloc(&dSlotMap, M_total * 4));
    CK(cudaMalloc(&dU, 4));
    CK(cudaMalloc(&dTilesRef, max_tiles * sizeof(optc::kernels::MoeTcTile)));
    CK(cudaMalloc(&dTiles128, max_tiles * sizeof(optc::kernels::MoeTcTile)));
    CK(cudaMalloc(&dTiles64,  static_cast<size_t>(U) * sizeof(optc::kernels::MoeTcTile)));
    CK(cudaMalloc(&dTiles32,  static_cast<size_t>(U) * sizeof(optc::kernels::MoeTcTile)));
    CK(cudaMalloc(&dNRef, 4)); CK(cudaMalloc(&dN128, 4)); CK(cudaMalloc(&dN64, 4)); CK(cudaMalloc(&dN32, 4));

    CK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWg_q4, hWg_q4.data(), wgu_q4_n * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWu_q4, hWu_q4.data(), wgu_q4_n * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWd_q4, hWd_q4.data(), wd_q4_n * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWg_s1, hWg_s1.data(), wgu_s1_n, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWu_s1, hWu_s1.data(), wgu_s1_n, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWd_s1, hWd_s1.data(), wd_s1_n, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWg_s2, hWg_s2.data(), E * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWu_s2, hWu_s2.data(), E * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWd_s2, hWd_s2.data(), E * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dTokW, h_tok_w.data(), M_total * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dActive, h_active.data(), U * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dOffsets, h_offsets.data(), (U + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dTokIds, h_tok_ids.data(), M_total * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSlotMap, h_slot_map.data(), M_total * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dU, &U, 4, cudaMemcpyHostToDevice));

    // Quantize X once
    const int x_g16 = T * (H >> 4);
    optc::kernels::quant_bf16_to_nvfp4_vec2_zero_kernel<<<(x_g16 + 31) / 32, 256>>>(dX, dXq4, dXs1, nullptr, T, H);
    CK(cudaGetLastError());

    // Reference: Baseline BM=128 (`y2` GU + `m3` Down + H-striped reduce)
    CK(cudaMemset(dMq4Ref, 0xA5, mq4_n * 4));
    CK(cudaMemset(dMs1Ref, 0xA5, ms1_n));
    CK(cudaMemset(dOutRef, 0xA5, out_n * 2));
    CK(cudaMemset(dOutMix, 0x5A, out_n * 2));
    optc::kernels::launch_build_moe_tc_tiles_bm128(dU, dOffsets, dTilesRef, dNRef, U, nullptr, 0);
    optc::kernels::launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2(
        dXq4, dXs1, dWg_q4, dWg_s1, dWg_s2, dWu_q4, dWu_s1, dWu_s2,
        dActive, dOffsets, dTokIds, dTilesRef, dNRef, dMq4Ref, dMs1Ref, max_tiles, H, I, nullptr, true);
    for (int h_beg = 0; h_beg < H; h_beg += H_stripe) {
        optc::kernels::launch_moe_nvfp4_tc_down_bm128_1t_m3(
            dMq4Ref, dMs1Ref, dWd_q4, dWd_s1, dWd_s2,
            dActive, dOffsets, dTokIds, dTokW, dTilesRef, dNRef,
            dOutRef, max_tiles, H, I, nullptr, true, true, h_beg, H_stripe);
        optc::kernels::launch_moe_deterministic_reduce_stripe_bf16(
            dOutRef, dSlotMap, dYRef, T, K, H, h_beg, H_stripe, nullptr);
    }
    CK(cudaGetLastError());

    // Candidate: Mixed-TM (`BM=128` + `BM=64` + `BM=32`)
    CK(cudaMemset(dMq4Mix, 0x5A, mq4_n * 4));
    CK(cudaMemset(dMs1Mix, 0x5A, ms1_n));
    optc::kernels::moe_mixed_a2::launch_build_mixed_tiles(
        dU, dOffsets, dTiles128, dTiles64, dTiles32, dN128, dN64, dN32, U, nullptr);
    optc::kernels::launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2(
        dXq4, dXs1, dWg_q4, dWg_s1, dWg_s2, dWu_q4, dWu_s1, dWu_s2,
        dActive, dOffsets, dTokIds, dTiles128, dN128, dMq4Mix, dMs1Mix, max_tiles, H, I, nullptr, true);
    optc::kernels::moe_mixed_a2::launch_gu_mixed_tail(
        dXq4, dXs1, dWg_q4, dWg_s1, dWg_s2, dWu_q4, dWu_s1, dWu_s2,
        dActive, dOffsets, dTokIds, dTiles64, dN64, dTiles32, dN32, dMq4Mix, dMs1Mix, U, H, I, nullptr, true);
    for (int h_beg = 0; h_beg < H; h_beg += H_stripe) {
        optc::kernels::launch_moe_nvfp4_tc_down_bm128_1t_m3(
            dMq4Mix, dMs1Mix, dWd_q4, dWd_s1, dWd_s2,
            dActive, dOffsets, dTokIds, dTokW, dTiles128, dN128,
            dOutMix, max_tiles, H, I, nullptr, true, true, h_beg, H_stripe);
        optc::kernels::moe_mixed_a2::launch_down_mixed_tail(
            dMq4Mix, dMs1Mix, dWd_q4, dWd_s1, dWd_s2,
            dActive, dOffsets, dTokIds, dTokW, dTiles64, dN64, dTiles32, dN32,
            dOutMix, U, H, I, nullptr, true, true, h_beg, H_stripe);
        optc::kernels::launch_moe_deterministic_reduce_stripe_bf16(
            dOutMix, dSlotMap, dYMix, T, K, H, h_beg, H_stripe, nullptr);
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    int n128 = 0, n64 = 0, n32 = 0;
    CK(cudaMemcpy(&n128, dN128, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&n64,  dN64,  4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&n32,  dN32,  4, cudaMemcpyDeviceToHost));
    printf("  Tile counts: B128=%d (exp %d) | B64=%d (exp %d) | B32=%d (exp %d)\n",
           n128, exp_n128, n64, exp_n64, n32, exp_n32);
    if (n128 != exp_n128 || n64 != exp_n64 || n32 != exp_n32) {
        fprintf(stderr, "FAIL: bucket tile count mismatch!\n");
        exit(1);
    }

    std::vector<uint32_t> mq4_ref(mq4_n), mq4_mix(mq4_n);
    std::vector<uint8_t>  ms1_ref(ms1_n), ms1_mix(ms1_n);
    std::vector<uint16_t> y_ref(static_cast<size_t>(T) * H), y_mix(static_cast<size_t>(T) * H);
    CK(cudaMemcpy(mq4_ref.data(), dMq4Ref, mq4_n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(mq4_mix.data(), dMq4Mix, mq4_n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ms1_ref.data(), dMs1Ref, ms1_n, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ms1_mix.data(), dMs1Mix, ms1_n, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_ref.data(), dYRef, y_ref.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_mix.data(), dYMix, y_mix.size() * 2, cudaMemcpyDeviceToHost));

    if (mq4_ref != mq4_mix || ms1_ref != ms1_mix) {
        fprintf(stderr, "FAIL: MOE_GU Mixed-TM M_q4_hi/M_s1_hi bit mismatch vs BM=128!\n");
        exit(1);
    }
    if (y_ref != y_mix) {
        const double cos_y = cosine_bf16(y_ref, y_mix);
        fprintf(stderr, "FAIL: MOE_DOWN Mixed-TM Y_reduced bit mismatch vs BM=128 (cos=%.7f)!\n", cos_y);
        exit(1);
    }
    printf("  [MOE_GU + MOE_DOWN Striped] 0-ULP BIT-EXACT (diff_bits == 0 on M_q4, M_s1, Y_bf16) [PASS]\n");

    // Uniform BM=32 and BM=64 single-kernel bit-exact checks (`diff_bits == 0` vs BM=128!)
    for (int bm : {32, 64}) {
        const int u_max_tiles = U + (M_total + bm - 1) / bm;
        optc::kernels::MoeTcTile* dTilesU = nullptr;
        int32_t* dNU = nullptr;
        CK(cudaMalloc(&dTilesU, static_cast<size_t>(u_max_tiles) * sizeof(optc::kernels::MoeTcTile)));
        CK(cudaMalloc(&dNU, 4));
        CK(cudaMemset(dMq4Mix, 0x33, mq4_n * 4));
        CK(cudaMemset(dMs1Mix, 0x33, ms1_n));
        optc::kernels::moe_mixed_a2::launch_build_uniform_tiles(dU, dOffsets, dTilesU, dNU, U, bm, nullptr);
        optc::kernels::moe_mixed_a2::launch_gu_uniform(
            dXq4, dXs1, dWg_q4, dWg_s1, dWg_s2, dWu_q4, dWu_s1, dWu_s2,
            dActive, dOffsets, dTokIds, dTilesU, dNU, dMq4Mix, dMs1Mix, u_max_tiles, H, I, bm, nullptr, true);
        for (int h_beg = 0; h_beg < H; h_beg += H_stripe) {
            optc::kernels::moe_mixed_a2::launch_down_uniform(
                dMq4Mix, dMs1Mix, dWd_q4, dWd_s1, dWd_s2,
                dActive, dOffsets, dTokIds, dTokW, dTilesU, dNU, dOutMix, u_max_tiles, H, I, bm, nullptr, true, true, h_beg, H_stripe);
            optc::kernels::launch_moe_deterministic_reduce_stripe_bf16(
                dOutMix, dSlotMap, dYMix, T, K, H, h_beg, H_stripe, nullptr);
        }
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(mq4_mix.data(), dMq4Mix, mq4_n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ms1_mix.data(), dMs1Mix, ms1_n, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y_mix.data(), dYMix, y_mix.size() * 2, cudaMemcpyDeviceToHost));
        if (mq4_ref != mq4_mix || ms1_ref != ms1_mix || y_ref != y_mix) {
            fprintf(stderr, "FAIL: Uniform BM=%d bit mismatch vs BM=128!\n", bm);
            exit(1);
        }
        printf("  [Uniform BM=%d Striped] 0-ULP BIT-EXACT (diff_bits == 0 on M_q4, M_s1, Y_bf16) [PASS]\n", bm);
        CK(cudaFree(dNU));
        CK(cudaFree(dTilesU));
    }

    // AtomicAdd path check (`WRITE_OUT_SLOTS=false`)
    CK(cudaMemset(dYRef, 0, y_ref.size() * 2));
    CK(cudaMemset(dYMix, 0, y_mix.size() * 2));
    optc::kernels::launch_moe_nvfp4_tc_down_bm128_1t_m3(
        dMq4Ref, dMs1Ref, dWd_q4, dWd_s1, dWd_s2,
        dActive, dOffsets, dTokIds, dTokW, dTilesRef, dNRef,
        dYRef, max_tiles, H, I, nullptr, true, false, 0, 0);
    optc::kernels::launch_moe_nvfp4_tc_down_bm128_1t_m3(
        dMq4Mix, dMs1Mix, dWd_q4, dWd_s1, dWd_s2,
        dActive, dOffsets, dTokIds, dTokW, dTiles128, dN128,
        dYMix, max_tiles, H, I, nullptr, true, false, 0, 0);
    optc::kernels::moe_mixed_a2::launch_down_mixed_tail(
        dMq4Mix, dMs1Mix, dWd_q4, dWd_s1, dWd_s2,
        dActive, dOffsets, dTokIds, dTokW, dTiles64, dN64, dTiles32, dN32,
        dYMix, U, H, I, nullptr, true, false, 0, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> ya_ref(y_ref.size()), ya_mix(y_mix.size());
    CK(cudaMemcpy(ya_ref.data(), dYRef, ya_ref.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ya_mix.data(), dYMix, ya_mix.size() * 2, cudaMemcpyDeviceToHost));
    const double cos_atom = cosine_bf16(ya_ref, ya_mix);
    printf("  [MOE_DOWN AtomicAdd] cos=%.7f [PASS]\n", cos_atom);
    if (cos_atom < 0.99999) {
        fprintf(stderr, "FAIL: AtomicAdd cosine %.7f < 0.99999!\n", cos_atom);
        exit(1);
    }

    // 10x determinism check on striped path
    std::vector<uint16_t> y_cur(y_mix.size());
    for (int rep = 0; rep < 10; ++rep) {
        for (int h_beg = 0; h_beg < H; h_beg += H_stripe) {
            optc::kernels::launch_moe_nvfp4_tc_down_bm128_1t_m3(
                dMq4Mix, dMs1Mix, dWd_q4, dWd_s1, dWd_s2,
                dActive, dOffsets, dTokIds, dTokW, dTiles128, dN128,
                dOutMix, max_tiles, H, I, nullptr, true, true, h_beg, H_stripe);
            optc::kernels::moe_mixed_a2::launch_down_mixed_tail(
                dMq4Mix, dMs1Mix, dWd_q4, dWd_s1, dWd_s2,
                dActive, dOffsets, dTokIds, dTokW, dTiles64, dN64, dTiles32, dN32,
                dOutMix, U, H, I, nullptr, true, true, h_beg, H_stripe);
            optc::kernels::launch_moe_deterministic_reduce_stripe_bf16(
                dOutMix, dSlotMap, dYMix, T, K, H, h_beg, H_stripe, nullptr);
        }
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(y_cur.data(), dYMix, y_cur.size() * 2, cudaMemcpyDeviceToHost));
        if (y_cur != y_mix) {
            fprintf(stderr, "FAIL: Mixed-TM nondeterminism at rep %d!\n", rep);
            exit(1);
        }
    }
    printf("  [Mixed-TM] 10x Determinism: diff_bits == 0 [PASS]\n");

    CK(cudaFree(dN32)); CK(cudaFree(dN64)); CK(cudaFree(dN128)); CK(cudaFree(dNRef));
    CK(cudaFree(dTiles32)); CK(cudaFree(dTiles64)); CK(cudaFree(dTiles128)); CK(cudaFree(dTilesRef));
    CK(cudaFree(dU)); CK(cudaFree(dSlotMap)); CK(cudaFree(dTokIds)); CK(cudaFree(dOffsets)); CK(cudaFree(dActive));
    CK(cudaFree(dTokW)); CK(cudaFree(dWd_s2)); CK(cudaFree(dWu_s2)); CK(cudaFree(dWg_s2));
    CK(cudaFree(dWd_s1)); CK(cudaFree(dWu_s1)); CK(cudaFree(dWg_s1));
    CK(cudaFree(dWd_q4)); CK(cudaFree(dWu_q4)); CK(cudaFree(dWg_q4));
    CK(cudaFree(dMs1Mix)); CK(cudaFree(dMq4Mix)); CK(cudaFree(dMs1Ref)); CK(cudaFree(dMq4Ref));
    CK(cudaFree(dXs1)); CK(cudaFree(dXq4));
    CK(cudaFree(dYMix)); CK(cudaFree(dYRef)); CK(cudaFree(dOutMix)); CK(cudaFree(dOutRef)); CK(cudaFree(dX));
}

void run_large_u_tile_builder_test() {
    printf("\n=== A2 Suite (LargeU-272): Multi-iteration u_base+=256 tile builder check ===\n");
    constexpr int U = 272;
    std::vector<int32_t> h_off(U + 1, 0);
    int exp128 = 0, exp64 = 0, exp32 = 0, exp_u32 = 0, exp_u64 = 0;
    for (int u = 0; u < U; ++u) {
        const int c = (u % 140) + 1;
        h_off[u + 1] = h_off[u] + c;
        const int nf = c >> 7, r = c & 127;
        exp128 += nf + ((r > 64) ? 1 : 0);
        if (r > 32 && r <= 64) ++exp64;
        else if (r > 0 && r <= 32) ++exp32;
        exp_u32 += (c + 31) / 32;
        exp_u64 += (c + 63) / 64;
    }
    int32_t *dOff = nullptr, *dU = nullptr, *dN128 = nullptr, *dN64 = nullptr, *dN32 = nullptr;
    optc::kernels::MoeTcTile *dT128 = nullptr, *dT64 = nullptr, *dT32 = nullptr;
    CK(cudaMalloc(&dOff, (U + 1) * 4));
    CK(cudaMalloc(&dU, 4));
    CK(cudaMalloc(&dN128, 4)); CK(cudaMalloc(&dN64, 4)); CK(cudaMalloc(&dN32, 4));
    CK(cudaMalloc(&dT128, static_cast<size_t>(exp_u32 + 16) * sizeof(optc::kernels::MoeTcTile)));
    CK(cudaMalloc(&dT64,  static_cast<size_t>(U) * sizeof(optc::kernels::MoeTcTile)));
    CK(cudaMalloc(&dT32,  static_cast<size_t>(U) * sizeof(optc::kernels::MoeTcTile)));
    CK(cudaMemcpy(dOff, h_off.data(), (U + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dU, &U, 4, cudaMemcpyHostToDevice));

    optc::kernels::moe_mixed_a2::launch_build_mixed_tiles(dU, dOff, dT128, dT64, dT32, dN128, dN64, dN32, U, nullptr);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int n128 = 0, n64 = 0, n32 = 0;
    CK(cudaMemcpy(&n128, dN128, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&n64,  dN64,  4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&n32,  dN32,  4, cudaMemcpyDeviceToHost));
    if (n128 != exp128 || n64 != exp64 || n32 != exp32) {
        fprintf(stderr, "FAIL: LargeU mixed counts (%d,%d,%d) != (%d,%d,%d)\n", n128, n64, n32, exp128, exp64, exp32);
        exit(1);
    }
    optc::kernels::moe_mixed_a2::launch_build_uniform_tiles(dU, dOff, dT128, dN128, U, 32, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&n128, dN128, 4, cudaMemcpyDeviceToHost));
    if (n128 != exp_u32) {
        fprintf(stderr, "FAIL: LargeU uniform BM=32 count %d != %d\n", n128, exp_u32);
        exit(1);
    }
    optc::kernels::moe_mixed_a2::launch_build_uniform_tiles(dU, dOff, dT128, dN128, U, 64, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&n128, dN128, 4, cudaMemcpyDeviceToHost));
    if (n128 != exp_u64) {
        fprintf(stderr, "FAIL: LargeU uniform BM=64 count %d != %d\n", n128, exp_u64);
        exit(1);
    }
    printf("  [LargeU-272] Mixed=(%d,%d,%d) Uniform32=%d Uniform64=%d [PASS]\n", exp128, exp64, exp32, exp_u32, exp_u64);
    CK(cudaFree(dT32)); CK(cudaFree(dT64)); CK(cudaFree(dT128));
    CK(cudaFree(dN32)); CK(cudaFree(dN64)); CK(cudaFree(dN128));
    CK(cudaFree(dU)); CK(cudaFree(dOff));
}

} // namespace

int main() {
    run_mixed_tm_suite("Stripe256-K4",       256, 4, 512);
    run_mixed_tm_suite("Stripe128-K6-16K",   128, 6, 512);
    run_mixed_tm_suite("Stripe128-K5-Gen",   128, 5, 512); // Tests generic K_FIXED=0 + H_stripe=128 (no warp divergence!)
    run_mixed_tm_suite("Stripe128-OddK-640", 128, 4, 640); // Tests odd n_k128=5 (I=640)
    run_large_u_tile_builder_test();
    printf("\n[PASS] ALL Track A A2 Mixed-TM (BM=32/64/128) & H_stripe=128 tests passed!\n");
    return 0;
}
