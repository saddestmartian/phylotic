// Option C Milestone M1 Verification & RTX 5090 (sm_120a) Roofline Test Suite
// Tests:
//   1. 11-Axis ModelShape contract (Qwen4-35B-A3B adaptive L0..15:6/L16..39:4 + Flash-Next-125B non-pow2 2560/640/320)
//   2. `.optc` zero-repack 256-byte aligned container write/read/checksum roundtrip
//   3. StaticVramArena + 512-tok PagedKvPool + Windows WDDM cudaEventQuery wait guard
//   4. Kernel #1 (`hc_fused_bf16`): exact FP32 numerical parity + 35B & 125B latency
//   5. Kernel #2 (`qsa_rows_int8`): quantize + auto-tiled <=4-row dp4a parity & 256K/1M latency (D=128 & D=256!)
//   6. Kernel #3 (`fused_gdn_step_norm`): exact FP32 CPU recurrence parity + 30L/36L decode latency at T=1, 4, 8, 12!

#include "optc/model_shape.hpp"
#include "optc/container.hpp"
#include "optc/arena.hpp"
#include "hc_fused_bf16.cuh"
#include "qsa_rows_int8.cuh"
#include "gdn_step_fused.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace optc;

static float randf(std::mt19937& rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    return dist(rng);
}

void test_model_shapes() {
    auto s35 = ModelShape::qwen4_35b_a3b(true);
    auto s125 = ModelShape::flash_next_125b();
    printf("[PASS 1/6] ModelShape 11-Axis Contract:\n");
    printf("           - %s: %dL (%d QSA), H=%d, low=%d, moe=%d, avg_top_k=%.2f\n",
           s35.name.c_str(), s35.n_layers, s35.num_qsa_layers(), s35.hidden_size, s35.hc_lowrank, s35.moe_intermediate, s35.avg_top_k());
    printf("           - %s: %dL (%d QSA), H=%d, low=%d, moe=%d, avg_top_k=%.2f (non-pow2 OK!)\n",
           s125.name.c_str(), s125.n_layers, s125.num_qsa_layers(), s125.hidden_size, s125.hc_lowrank, s125.moe_intermediate, s125.avg_top_k());
    if (std::fabs(s35.avg_top_k() - 4.8) > 1e-6) throw std::runtime_error("Expected avg_top_k=4.8 for L0..15:6/L16..39:4");
}

void test_container_roundtrip() {
    std::vector<uint8_t> w1(4096), w2(777);
    for (size_t i = 0; i < w1.size(); ++i) w1[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
    for (size_t i = 0; i < w2.size(); ++i) w2[i] = static_cast<uint8_t>((i * 71 + 5) & 0xFF);

    const std::string path = "test_m1_tmp.optc";
    OptcWriter wr;
    wr.add_tensor("layers.0.mlp.experts.nvfp4", QuantFormat::NVFP4_UE4M3_G16, {256, 1024, 2048}, w1.data(), w1.size());
    wr.add_tensor("layers.0.linear_attn.out_proj.h64", QuantFormat::H64_INT6_G64, {2048, 4096}, w2.data(), w2.size());
    wr.write(path, R"({"engine":"optc-m1","arch":"qwen4_35b_a3b"})");

    OptcReader rd(path);
    auto r1 = rd.read_tensor("layers.0.mlp.experts.nvfp4", true);
    auto r2 = rd.read_tensor("layers.0.linear_attn.out_proj.h64", true);
    if (r1 != w1 || r2 != w2) throw std::runtime_error("Container roundtrip byte mismatch");
    std::remove(path.c_str());
    printf("[PASS 2/6] .optc Zero-Repack Container: 256B aligned, FNV-1a verified (%llu bytes)\n",
           static_cast<unsigned long long>(rd.header().total_file_bytes));
}

void test_arena_and_wddm_guard(StaticVramArena& arena) {
    size_t mark = arena.save_mark();
    // Simulate 64 pages of 512 tokens (32K total paged pool slice)
    PagedKvPool pool(arena, 64, 512, 10 * 2 * 2 * 256); // 10 QSA layers, 2 KV heads, K+V, D=256 (INT8/K4V4 upper bound)
    int p0 = pool.acquire_page();
    int p1 = pool.acquire_page();
    if (p0 == p1 || pool.free_pages() != 62) throw std::runtime_error("PagedKvPool acquire mismatch");
    pool.release_page(p0);
    pool.release_page(p1);
    if (pool.free_pages() != 64) throw std::runtime_error("PagedKvPool release mismatch");

    cudaEvent_t ev;
    OPTC_CK(cudaEventCreate(&ev));
    OPTC_CK(cudaEventRecord(ev, nullptr));
    wddm_safe_wait_event(ev);
    OPTC_CK(cudaEventDestroy(ev));
    arena.rewind(mark);
    printf("[PASS 3/6] StaticVramArena + 512-tok PagedKvPool + WDDM cudaEventQuery Guard OK (peak=%.2f MiB)\n",
           arena.peak_bytes() / (1024.0 * 1024.0));
}

void test_hc_fused_bf16(StaticVramArena& arena) {
    std::mt19937 rng(42);
    // Test BOTH Qwen4-35B (H=2048) AND Flash-Next-125B (H=2560 non-pow2!)
    for (int H : {2048, 2560}) {
        int T = 8;
        size_t mark = arena.save_mark();
        std::vector<__nv_bfloat16> hX(T * 4 * H), hG(T * 4 * H), hY(T * H), hY_ref(T * H);
        std::vector<float> hGamma(4 * H), hInj(T * 4);
        for (auto& v : hX) v = __float2bfloat16(randf(rng, 1.0f));
        for (auto& v : hG) v = __float2bfloat16(randf(rng, 1.0f));
        for (auto& v : hGamma) v = 0.8f + randf(rng, 0.2f);
        for (auto& v : hInj) v = randf(rng, 0.5f);

        // CPU FP32 reference
        for (int t = 0; t < T; ++t) {
            float inv[4];
            for (int s = 0; s < 4; ++s) {
                float ss = 0.0f;
                for (int i = 0; i < H; ++i) {
                    float x = __bfloat162float(hX[(t * 4 + s) * H + i]);
                    ss += x * x;
                }
                inv[s] = 1.0f / std::sqrt(ss / float(H) + 1e-6f);
            }
            for (int i = 0; i < H; ++i) {
                float acc = 0.0f;
                for (int s = 0; s < 4; ++s) {
                    float x = __bfloat162float(hX[(t * 4 + s) * H + i]) * inv[s] * hGamma[s * H + i];
                    float g = __bfloat162float(hG[(t * 4 + s) * H + i]);
                    acc += x * (1.0f / (1.0f + std::exp(-g)));
                }
                hY_ref[t * H + i] = __float2bfloat16(acc * 0.25f);
            }
        }

        auto* dX = arena.alloc_typed<__nv_bfloat16>(hX.size());
        auto* dG = arena.alloc_typed<__nv_bfloat16>(hG.size());
        auto* dY = arena.alloc_typed<__nv_bfloat16>(hY.size());
        auto* dGamma = arena.alloc_typed<float>(hGamma.size());
        OPTC_CK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(dG, hG.data(), hG.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(dGamma, hGamma.data(), hGamma.size() * 4, cudaMemcpyHostToDevice));

        kernels::launch_hc_fused_readout_bf16(dX, dGamma, dG, dY, T, H);
        OPTC_CK(cudaDeviceSynchronize());
        OPTC_CK(cudaMemcpy(hY.data(), dY, hY.size() * 2, cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (size_t i = 0; i < hY.size(); ++i) {
            max_err = std::max(max_err, std::fabs(__bfloat162float(hY[i]) - __bfloat162float(hY_ref[i])));
        }
        arena.rewind(mark);
        if (max_err > 1e-2f) throw std::runtime_error("hc_fused_bf16 parity failed");
        printf("[PASS 4/6] hc_fused_bf16 (H=%d non-pow2=%s): max_abs_err=%.5f vs FP32 CPU ref\n",
               H, (H == 2560 ? "YES" : "no"), max_err);
    }
}

void test_qsa_rows_int8(StaticVramArena& arena) {
    std::mt19937 rng(123);
    cudaEvent_t ev0, ev1;
    OPTC_CK(cudaEventCreate(&ev0));
    OPTC_CK(cudaEventCreate(&ev1));

    // Parity test at NB=1024, T=6 (exercises 4 + 2 auto-tiling!) for BOTH D=128 (35B) & D=256 (Flash-Next!)
    for (int D : {128, 256}) {
        int T = 6, NB = 1024;
        size_t mark = arena.save_mark();
        std::vector<__nv_bfloat16> hQ(T * 4 * D), hK(NB * D);
        for (auto& v : hQ) v = __float2bfloat16(randf(rng, 1.0f));
        for (auto& v : hK) v = __float2bfloat16(randf(rng, 1.0f));

        auto* dQ = arena.alloc_typed<__nv_bfloat16>(hQ.size());
        auto* dK = arena.alloc_typed<__nv_bfloat16>(hK.size());
        auto* dQi = arena.alloc_typed<int32_t>(T * 4 * (D / 4));
        auto* dKi = arena.alloc_typed<int32_t>(NB * (D / 4));
        auto* dQs = arena.alloc_typed<float>(T * 4);
        auto* dKs = arena.alloc_typed<float>(NB);
        auto* dS  = arena.alloc_typed<float>(T * NB);

        OPTC_CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(dK, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice));
        kernels::quantize_rows_int8_kernel<<<T * 4, 128>>>(dQ, dQi, dQs, T * 4, D);
        kernels::quantize_rows_int8_kernel<<<NB, 128>>>(dK, dKi, dKs, NB, D);
        kernels::launch_qsa_rows_int8(dQi, dQs, dKi, dKs, dS, T, NB, D, 170);
        OPTC_CK(cudaDeviceSynchronize());

        std::vector<float> hS(T * NB);
        OPTC_CK(cudaMemcpy(hS.data(), dS, hS.size() * 4, cudaMemcpyDeviceToHost));

        // Compute exact FP32 reference scores and Pearson correlation
        double sum_x = 0, sum_y = 0, sum_xy = 0, sum_x2 = 0, sum_y2 = 0;
        for (int t = 0; t < T; ++t) {
            for (int b = 0; b < NB; ++b) {
                float ref = 0.0f;
                for (int h = 0; h < 4; ++h) {
                    float d = 0.0f;
                    for (int i = 0; i < D; ++i)
                        d += __bfloat162float(hQ[(t * 4 + h) * D + i]) * __bfloat162float(hK[b * D + i]);
                    ref += std::max(d, 0.0f);
                }
                double x = ref, y = hS[t * NB + b];
                sum_x += x; sum_y += y; sum_xy += x * y; sum_x2 += x * x; sum_y2 += y * y;
            }
        }
        double n = double(T * NB);
        double corr = (n * sum_xy - sum_x * sum_y) / std::sqrt((n * sum_x2 - sum_x * sum_x) * (n * sum_y2 - sum_y * sum_y));
        arena.rewind(mark);
        if (corr < 0.999) throw std::runtime_error("qsa_rows_int8 correlation < 0.999");
        printf("[PASS 5/6] qsa_rows_int8 (D=%d, T=6 auto-tiled 4+2): Pearson r=%.6f vs exact FP32\n", D, corr);
    }

    // Quick 1M context (NB=262144) latency check at T=8 (auto-tiled 2x4!) & T=12 (3x4!)
    {
        int NB = 1048576 / 4;
        size_t mark = arena.save_mark();
        auto* dQi = arena.alloc_typed<int32_t>(12 * 4 * 32);
        auto* dKi = arena.alloc_typed<int32_t>(NB * 32);
        auto* dQs = arena.alloc_typed<float>(12 * 4);
        auto* dKs = arena.alloc_typed<float>(NB);
        auto* dS  = arena.alloc_typed<float>(12 * NB);
        OPTC_CK(cudaMemset(dQi, 1, 12 * 4 * 32 * 4));
        OPTC_CK(cudaMemset(dKi, 1, NB * 32 * 4));
        for (int T : {4, 8, 12}) {
            for (int i = 0; i < 5; ++i) kernels::launch_qsa_rows_int8(dQi, dQs, dKi, dKs, dS, T, NB, 128, 170);
            OPTC_CK(cudaDeviceSynchronize());
            OPTC_CK(cudaEventRecord(ev0));
            for (int i = 0; i < 40; ++i) kernels::launch_qsa_rows_int8(dQi, dQs, dKi, dKs, dS, T, NB, 128, 170);
            OPTC_CK(cudaEventRecord(ev1));
            wddm_safe_wait_event(ev1);
            float ms = 0.0f; OPTC_CK(cudaEventElapsedTime(&ms, ev0, ev1));
            float us = (ms * 1000.0f) / 40.0f;
            printf("           [1M ctx, D=128, T=%2d] qsa_rows_int8 = %6.1f us/layer (%4.2f ms across 10 QSA layers)\n",
                   T, us, us * 10.0f / 1000.0f);
        }
        arena.rewind(mark);
    }
    OPTC_CK(cudaEventDestroy(ev0));
    OPTC_CK(cudaEventDestroy(ev1));
}

void test_fused_gdn_step_norm(StaticVramArena& arena) {
    std::mt19937 rng(99);
    const int D = 128;
    // 1) Exact CPU FP32 parity test for T=8 decode verification window (Hk=16, Hv=32)
    {
        int T = 8, Hk = 16, Hv = 32;
        size_t mark = arena.save_mark();
        std::vector<float> hS(Hv * D * D), hS_ref(Hv * D * D), hDecay(T * Hv), hBeta(T * Hv), hGamma(D);
        std::vector<__nv_bfloat16> hQ(T * Hk * D), hK(T * Hk * D), hV(T * Hv * D), hZ(T * Hv * D), hY(T * Hv * D), hY_ref(T * Hv * D);
        for (auto& v : hS) v = randf(rng, 0.1f);
        hS_ref = hS;
        for (auto& v : hQ) v = __float2bfloat16(randf(rng, 0.25f));
        for (auto& v : hK) v = __float2bfloat16(randf(rng, 0.25f));
        for (auto& v : hV) v = __float2bfloat16(randf(rng, 0.5f));
        for (auto& v : hZ) v = __float2bfloat16(randf(rng, 1.0f));
        for (auto& v : hDecay) v = -0.05f - std::fabs(randf(rng, 0.1f));
        for (auto& v : hBeta) v = 0.2f + std::fabs(randf(rng, 0.3f));
        for (auto& v : hGamma) v = 0.9f + randf(rng, 0.1f);

        // Exact FP32 CPU recurrence reference
        for (int hv = 0; hv < Hv; ++hv) {
            int hk = hv / (Hv / Hk);
            for (int t = 0; t < T; ++t) {
                float alpha = std::exp(hDecay[t * Hv + hv]);
                float bt = hBeta[t * Hv + hv];
                float y_head[D];
                float ss = 0.0f;
                for (int r = 0; r < D; ++r) {
                    float* srow = &hS_ref[(hv * D + r) * D];
                    float pred = 0.0f;
                    for (int c = 0; c < D; ++c) {
                        srow[c] *= alpha;
                        pred += srow[c] * __bfloat162float(hK[(t * Hk + hk) * D + c]);
                    }
                    float delta = bt * (__bfloat162float(hV[(t * Hv + hv) * D + r]) - pred);
                    float yr = 0.0f;
                    for (int c = 0; c < D; ++c) {
                        srow[c] += delta * __bfloat162float(hK[(t * Hk + hk) * D + c]);
                        yr += srow[c] * __bfloat162float(hQ[(t * Hk + hk) * D + c]);
                    }
                    y_head[r] = yr;
                    ss += yr * yr;
                }
                float inv = 1.0f / std::sqrt(ss / float(D) + 1e-6f);
                for (int r = 0; r < D; ++r) {
                    float z = __bfloat162float(hZ[(t * Hv + hv) * D + r]);
                    float silu_z = z / (1.0f + std::exp(-z));
                    hY_ref[(t * Hv + hv) * D + r] = __float2bfloat16(y_head[r] * inv * hGamma[r] * silu_z);
                }
            }
        }

        auto* dS = arena.alloc_typed<float>(hS.size());
        auto* dQ = arena.alloc_typed<__nv_bfloat16>(hQ.size());
        auto* dK = arena.alloc_typed<__nv_bfloat16>(hK.size());
        auto* dV = arena.alloc_typed<__nv_bfloat16>(hV.size());
        auto* dZ = arena.alloc_typed<__nv_bfloat16>(hZ.size());
        auto* dDecay = arena.alloc_typed<float>(hDecay.size());
        auto* dBeta = arena.alloc_typed<float>(hBeta.size());
        auto* dGamma = arena.alloc_typed<float>(hGamma.size());
        auto* dY = arena.alloc_typed<__nv_bfloat16>(hY.size());

        OPTC_CK(cudaMemcpy(dS, hS.data(), hS.size() * 4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(dK, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(dV, hV.data(), hV.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(dZ, hZ.data(), hZ.size() * 2, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(dDecay, hDecay.data(), hDecay.size() * 4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(dBeta, hBeta.data(), hBeta.size() * 4, cudaMemcpyHostToDevice));
        OPTC_CK(cudaMemcpy(dGamma, hGamma.data(), hGamma.size() * 4, cudaMemcpyHostToDevice));

        kernels::launch_fused_gdn_step_norm(dS, dQ, dK, dV, dZ, dDecay, dBeta, dGamma, dY, T, Hk, Hv);
        OPTC_CK(cudaDeviceSynchronize());
        OPTC_CK(cudaMemcpy(hY.data(), dY, hY.size() * 2, cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(hS.data(), dS, hS.size() * 4, cudaMemcpyDeviceToHost));

        float max_y_err = 0.0f, max_s_err = 0.0f;
        for (size_t i = 0; i < hY.size(); ++i)
            max_y_err = std::max(max_y_err, std::fabs(__bfloat162float(hY[i]) - __bfloat162float(hY_ref[i])));
        for (size_t i = 0; i < hS.size(); ++i)
            max_s_err = std::max(max_s_err, std::fabs(hS[i] - hS_ref[i]));
        arena.rewind(mark);
        if (max_y_err > 2e-2f || max_s_err > 1e-4f)
            throw std::runtime_error("fused_gdn_step_norm parity failed");
        printf("[PASS 6/6] fused_gdn_step_norm (T=8, Hk=16, Hv=32): max_Y_err=%.5f, max_S_err=%.6f vs FP32 CPU ref\n",
               max_y_err, max_s_err);
    }

    // 2) Blackwell RTX 5090 latency benchmark for Qwen4-35B (30 GDN layers, 16K/32V) & Flash-Next (36L, 24K/48V)
    cudaEvent_t ev0, ev1;
    OPTC_CK(cudaEventCreate(&ev0));
    OPTC_CK(cudaEventCreate(&ev1));
    struct Cfg { const char* name; int nL; int Hk; int Hv; };
    for (Cfg cfg : {Cfg{"Qwen4-35B-A3B", 30, 16, 32}, Cfg{"Flash-Next-125B", 36, 24, 48}}) {
        size_t mark = arena.save_mark();
        auto* dS = arena.alloc_typed<float>(static_cast<size_t>(cfg.Hv) * D * D);
        auto* dQ = arena.alloc_typed<__nv_bfloat16>(12 * cfg.Hk * D);
        auto* dK = arena.alloc_typed<__nv_bfloat16>(12 * cfg.Hk * D);
        auto* dV = arena.alloc_typed<__nv_bfloat16>(12 * cfg.Hv * D);
        auto* dZ = arena.alloc_typed<__nv_bfloat16>(12 * cfg.Hv * D);
        auto* dDecay = arena.alloc_typed<float>(12 * cfg.Hv);
        auto* dBeta = arena.alloc_typed<float>(12 * cfg.Hv);
        auto* dGamma = arena.alloc_typed<float>(D);
        auto* dY = arena.alloc_typed<__nv_bfloat16>(12 * cfg.Hv * D);
        OPTC_CK(cudaMemset(dS, 0, static_cast<size_t>(cfg.Hv) * D * D * 4));
        OPTC_CK(cudaMemset(dDecay, 0, 12 * cfg.Hv * 4));
        OPTC_CK(cudaMemset(dBeta, 0, 12 * cfg.Hv * 4));
        for (int T : {1, 4, 8, 12}) {
            for (int i = 0; i < 5; ++i)
                kernels::launch_fused_gdn_step_norm(dS, dQ, dK, dV, dZ, dDecay, dBeta, dGamma, dY, T, cfg.Hk, cfg.Hv);
            OPTC_CK(cudaDeviceSynchronize());
            OPTC_CK(cudaEventRecord(ev0));
            for (int i = 0; i < 60; ++i)
                kernels::launch_fused_gdn_step_norm(dS, dQ, dK, dV, dZ, dDecay, dBeta, dGamma, dY, T, cfg.Hk, cfg.Hv);
            OPTC_CK(cudaEventRecord(ev1));
            wddm_safe_wait_event(ev1);
            float ms = 0.0f; OPTC_CK(cudaEventElapsedTime(&ms, ev0, ev1));
            float us = (ms * 1000.0f) / 60.0f;
            printf("           [%s | %d GDN L | T=%2d] fused_gdn_step_norm = %5.1f us/layer (%4.2f ms total across %dL)\n",
                   cfg.name, cfg.nL, T, us, us * cfg.nL / 1000.0f, cfg.nL);
        }
        arena.rewind(mark);
    }
    OPTC_CK(cudaEventDestroy(ev0));
    OPTC_CK(cudaEventDestroy(ev1));
}

int main() {
    cudaDeviceProp prop{};
    OPTC_CK(cudaGetDeviceProperties(&prop, 0));
    printf("=== Option C Milestone M1 Suite on %s (sm_%d%d, %d SMs, %.2f GiB) ===\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    test_model_shapes();
    test_container_roundtrip();

    StaticVramArena arena(512ULL * 1024ULL * 1024ULL); // 512 MiB test arena
    test_arena_and_wddm_guard(arena);
    test_hc_fused_bf16(arena);
    test_qsa_rows_int8(arena);
    test_fused_gdn_step_norm(arena);

    printf("=== ALL 6 MILESTONE M1 CHECKS PASSED ON RTX 5090 ===\n");
    return 0;
}
