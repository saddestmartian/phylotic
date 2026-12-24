// Track A Rank 7 (`A5`) Unit, Parity & Determinism Gate:
//   1. Warp-Specialized GDN Stage 2 Prefill (`kernels/gdn_stage2_ws_a5.cuh`):
//        - Exact parity (`cos > 0.99999`) against Stage 2 Y3 on Qwen4 (`Hk=16, Hv=32`),
//          Flash-Next (`Hk=16, Hv=48`), and partial-tail (`T=65`, `len=1`)
//        - Independent CPU FP32 recurrent GDN reference check on `T=65` (`cos > 0.9995`)
//        - 10x determinism check (`diff_bits == 0`) on BOTH `S_fp32` AND `Y_raw_bf16`
//   2. 2D TMA `BKV=64` Dense K8V8 QSA Prefill (`kernels/qsa_tma_prefill_a5.cuh`):
//        - Exact parity (`cos > 0.9995`) against CPU FP32 causal K8V8 attention reference
//        - Bit-exact `TMA == fallback` parity (`diff_bits == 0`) and 10x determinism
//        - Covers `T=33` (`tx_bytes == 0` second half), `Hq=24, Hkv=2` (`gqa=12` tail group),
//          non-identity multi-page `page_table = {1, 0}` (`T=600`), `FUSE_H64_ROT=true`
//          (CPU Hadamard-64 reference), and `EMIT_MXF4_1T=true` (`Y` + `X_mxf4_q4` + `X_mxf4_s1`).

#include "gdn_stage2_ws_a5.cuh"
#include "qsa_tma_prefill_a5.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
}

void fwht64_inplace(float* x) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
}

void run_gdn_ws_suite(const char* label, int Hk, int Hv, int T, bool check_cpu_ref) {
    printf("\n=== A5 Suite 1 (%s): GDN Stage 2 Warp-Spec (Hk=%d, Hv=%d, T=%d) ===\n", label, Hk, Hv, T);
    constexpr int D = 128;
    const int nc = (T + 63) / 64;
    std::mt19937 rng(2026u + static_cast<uint32_t>(Hv) * 13u + static_cast<uint32_t>(T));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud_dec(-0.08f, -0.005f);
    std::uniform_real_distribution<float> ud_beta(0.05f, 0.45f);

    std::vector<__nv_bfloat16> hQ(static_cast<size_t>(T) * Hk * D);
    std::vector<__nv_bfloat16> hK(static_cast<size_t>(T) * Hk * D);
    std::vector<__nv_bfloat16> hV(static_cast<size_t>(T) * Hv * D);
    std::vector<float> hDec(static_cast<size_t>(T) * Hv);
    std::vector<float> hBeta(static_cast<size_t>(T) * Hv);
    std::vector<float> hS0(static_cast<size_t>(Hv) * D * D);

    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < Hk; ++h) {
            float nq = 0.0f, nk = 0.0f;
            float qf[D], kf[D];
            for (int d = 0; d < D; ++d) {
                qf[d] = nd(rng); kf[d] = nd(rng);
                nq += qf[d] * qf[d]; nk += kf[d] * kf[d];
            }
            const float iq = 1.0f / std::sqrt(nq + 1e-6f);
            const float ik = 1.0f / std::sqrt(nk + 1e-6f);
            for (int d = 0; d < D; ++d) {
                hQ[(static_cast<size_t>(t) * Hk + h) * D + d] = __float2bfloat16_rn(qf[d] * iq);
                hK[(static_cast<size_t>(t) * Hk + h) * D + d] = __float2bfloat16_rn(kf[d] * ik);
            }
        }
        for (int h = 0; h < Hv; ++h) {
            hDec[static_cast<size_t>(t) * Hv + h]  = ud_dec(rng);
            hBeta[static_cast<size_t>(t) * Hv + h] = ud_beta(rng);
            for (int d = 0; d < D; ++d) {
                hV[(static_cast<size_t>(t) * Hv + h) * D + d] = __float2bfloat16_rn(0.25f * nd(rng));
            }
        }
    }
    for (auto& x : hS0) x = 0.05f * nd(rng);

    __nv_bfloat16 *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dY_y3 = nullptr, *dY_ws = nullptr;
    float *dDec = nullptr, *dBeta = nullptr, *dS_y3 = nullptr, *dS_ws = nullptr;
    void* dWs = nullptr;
    const size_t ws_bytes = optc::kernels::gdn_a5::workspace_bytes(T, Hv);

    CK(cudaMalloc(&dQ, hQ.size() * 2));
    CK(cudaMalloc(&dK, hK.size() * 2));
    CK(cudaMalloc(&dV, hV.size() * 2));
    CK(cudaMalloc(&dDec, hDec.size() * 4));
    CK(cudaMalloc(&dBeta, hBeta.size() * 4));
    CK(cudaMalloc(&dS_y3, hS0.size() * 4));
    CK(cudaMalloc(&dS_ws, hS0.size() * 4));
    CK(cudaMalloc(&dY_y3, static_cast<size_t>(T) * Hv * D * 2));
    CK(cudaMalloc(&dY_ws, static_cast<size_t>(T) * Hv * D * 2));
    CK(cudaMalloc(&dWs, ws_bytes));

    CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dK, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV, hV.data(), hV.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dDec, hDec.data(), hDec.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dBeta, hBeta.data(), hBeta.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dS_y3, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dS_ws, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice));

    const auto ws = optc::kernels::gdn_a5::bind_workspace(dWs, T, Hv);
    optc::kernels::gdn_a5::launch_stage1_r3(dQ, dK, dV, dDec, dBeta, ws, T, Hk, Hv, nc, nullptr);
    CK(cudaGetLastError());
    optc::kernels::gdn_a5::launch_stage2_y3(dS_y3, dQ, dK, ws, dY_y3, T, Hk, Hv, nc, nullptr);
    CK(cudaGetLastError());
    optc::kernels::gdn_a5::launch_stage2_ws_a5(dS_ws, dQ, dK, ws, dY_ws, T, Hk, Hv, nc, nullptr);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<float> s_y3(hS0.size()), s_ws(hS0.size());
    std::vector<__nv_bfloat16> y_y3(static_cast<size_t>(T) * Hv * D), y_ws(static_cast<size_t>(T) * Hv * D);
    CK(cudaMemcpy(s_y3.data(), dS_y3, s_y3.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s_ws.data(), dS_ws, s_ws.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_y3.data(), dY_y3, y_y3.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_ws.data(), dY_ws, y_ws.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<float> yf_y3(y_y3.size()), yf_ws(y_ws.size());
    for (size_t i = 0; i < y_y3.size(); ++i) {
        yf_y3[i] = __bfloat162float(y_y3[i]);
        yf_ws[i] = __bfloat162float(y_ws[i]);
    }
    const double cos_s = cosine_f32(s_y3, s_ws);
    const double cos_y = cosine_f32(yf_y3, yf_ws);
    printf("  [GDN-WS vs Y3] S_fp32 cos=%.7f | Y_raw_bf16 cos=%.7f\n", cos_s, cos_y);
    if (cos_s < 0.99999 || cos_y < 0.99999) {
        fprintf(stderr, "FAIL: GDN Stage 2 Warp-Spec parity below 0.99999!\n");
        exit(1);
    }

    if (check_cpu_ref) {
        // Independent CPU FP32 step-by-step GDN recurrence reference:
        //   S <- exp(g) * S;  delta = beta * (v - S @ k);  S <- S + delta outer k;  y = S @ q
        std::vector<float> s_cpu = hS0;
        std::vector<float> y_cpu(static_cast<size_t>(T) * Hv * D, 0.0f);
        const int gqa_v = Hv / Hk;
        for (int hv = 0; hv < Hv; ++hv) {
            const int hk = hv / gqa_v;
            float* Sh = s_cpu.data() + static_cast<size_t>(hv) * D * D;
            for (int t = 0; t < T; ++t) {
                const float alpha = std::exp(hDec[static_cast<size_t>(t) * Hv + hv]);
                const float beta  = hBeta[static_cast<size_t>(t) * Hv + hv];
                float qv[D], kv[D], vv[D];
                for (int d = 0; d < D; ++d) {
                    qv[d] = __bfloat162float(hQ[(static_cast<size_t>(t) * Hk + hk) * D + d]);
                    kv[d] = __bfloat162float(hK[(static_cast<size_t>(t) * Hk + hk) * D + d]);
                    vv[d] = __bfloat162float(hV[(static_cast<size_t>(t) * Hv + hv) * D + d]);
                }
                for (int dv = 0; dv < D; ++dv) {
                    float* row = Sh + dv * D;
                    float sk = 0.0f;
                    for (int dk = 0; dk < D; ++dk) {
                        row[dk] *= alpha;
                        sk += row[dk] * kv[dk];
                    }
                    const float delta = beta * (vv[dv] - sk);
                    float yv = 0.0f;
                    for (int dk = 0; dk < D; ++dk) {
                        row[dk] += delta * kv[dk];
                        yv += row[dk] * qv[dk];
                    }
                    y_cpu[(static_cast<size_t>(t) * Hv + hv) * D + dv] = yv;
                }
            }
        }
        const double cos_s_cpu = cosine_f32(s_cpu, s_ws);
        const double cos_y_cpu = cosine_f32(y_cpu, yf_ws);
        printf("  [GDN-WS vs CPU FP32] S_fp32 cos=%.7f | Y_raw_bf16 cos=%.7f\n", cos_s_cpu, cos_y_cpu);
        if (cos_s_cpu < 0.9995 || cos_y_cpu < 0.9995) {
            fprintf(stderr, "FAIL: GDN Stage 2 Warp-Spec vs CPU FP32 parity below 0.9995!\n");
            exit(1);
        }
    }

    // 10x determinism check (`diff_bits == 0`) on BOTH Y_raw_bf16 AND S_fp32
    std::vector<uint16_t> y_ref(y_ws.size()), y_cur(y_ws.size());
    std::vector<uint32_t> s_ref(s_ws.size()), s_cur(s_ws.size());
    std::memcpy(y_ref.data(), y_ws.data(), y_ref.size() * 2);
    std::memcpy(s_ref.data(), s_ws.data(), s_ref.size() * 4);
    for (int rep = 0; rep < 10; ++rep) {
        CK(cudaMemcpy(dS_ws, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice));
        optc::kernels::gdn_a5::launch_stage2_ws_a5(dS_ws, dQ, dK, ws, dY_ws, T, Hk, Hv, nc, nullptr);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(y_cur.data(), dY_ws, y_cur.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s_cur.data(), dS_ws, s_cur.size() * 4, cudaMemcpyDeviceToHost));
        if (y_cur != y_ref || s_cur != s_ref) {
            fprintf(stderr, "FAIL: GDN Stage 2 Warp-Spec nondeterminism at rep %d\n", rep);
            exit(1);
        }
    }
    printf("  [GDN-WS] 10x Determinism (Y_raw + S_fp32): diff_bits == 0 [PASS]\n");

    CK(cudaFree(dWs)); CK(cudaFree(dY_ws)); CK(cudaFree(dY_y3));
    CK(cudaFree(dS_ws)); CK(cudaFree(dS_y3)); CK(cudaFree(dBeta));
    CK(cudaFree(dDec)); CK(cudaFree(dV)); CK(cudaFree(dK)); CK(cudaFree(dQ));
}

template <bool FUSE_H64_ROT, bool EMIT_MXF4_1T>
void run_qsa_tma_case(
    const char* label, int T, int Hq, int Hkv,
    const std::vector<int32_t>& page_table, bool check_cpu_ref, bool check_10x_det
) {
    printf("\n=== A5 Suite 2 (%s): 2D TMA BKV=64 QSA (T=%d, Hq=%d, Hkv=%d, pages=%zu, rot=%d, mxf4=%d) ===\n",
           label, T, Hq, Hkv, page_table.size(), int(FUSE_H64_ROT), int(EMIT_MXF4_1T));
    constexpr int D = 256, BLKS_PER_PAGE = 128;
    const int GQA = Hq / Hkv;
    const int N_PAGES = static_cast<int>(page_table.size());
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(777u + static_cast<uint32_t>(T) * 7u + static_cast<uint32_t>(Hq));
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<__nv_bfloat16> hQ(static_cast<size_t>(T) * Hq * D);
    std::vector<__nv_bfloat16> hGate(static_cast<size_t>(T) * Hq * D);
    for (auto& x : hQ) x = __float2bfloat16_rn(nd(rng));
    for (auto& x : hGate) x = __float2bfloat16_rn(nd(rng));

    std::vector<uint8_t> hKV(static_cast<size_t>(N_PAGES) * Hkv * BLKS_PER_PAGE * 2048, 0);
    std::vector<float>   hSc(static_cast<size_t>(N_PAGES) * Hkv * BLKS_PER_PAGE * 8, 0.0f);
    std::vector<int32_t> hPos(T);
    for (int t = 0; t < T; ++t) hPos[t] = t;

    // Populate K_i8 & V_i8 blocks in physical pages indexed by `page_table`
    std::vector<float> k_ref(static_cast<size_t>(T) * Hkv * D), v_ref(static_cast<size_t>(T) * Hkv * D);
    for (int t = 0; t < T; ++t) {
        const int blk_id = t >> 2, tb = t & 3;
        const int log_page = blk_id >> 7, blk_in_page = blk_id & 127;
        const int phys_page = page_table[static_cast<size_t>(log_page)];
        for (int h = 0; h < Hkv; ++h) {
            const size_t bidx = (static_cast<size_t>(phys_page) * Hkv + h) * BLKS_PER_PAGE + blk_in_page;
            const float ksc = 0.015f, vsc = 0.012f;
            hSc[bidx * 8 + tb]     = ksc;
            hSc[bidx * 8 + 4 + tb] = vsc;
            for (int d = 0; d < D; ++d) {
                const int8_t kq = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(nd(rng) * 40.0f)))));
                const int8_t vq = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(nd(rng) * 40.0f)))));
                hKV[bidx * 2048 + tb * D + d] = static_cast<uint8_t>(kq);
                hKV[bidx * 2048 + 1024 + d * 4 + tb] = static_cast<uint8_t>(vq);
                k_ref[(static_cast<size_t>(t) * Hkv + h) * D + d] = static_cast<float>(kq) * ksc;
                v_ref[(static_cast<size_t>(t) * Hkv + h) * D + d] = static_cast<float>(vq) * vsc;
            }
        }
    }

    std::vector<float> cpu_y;
    if (check_cpu_ref) {
        cpu_y.assign(static_cast<size_t>(T) * Hq * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int hq = 0; hq < Hq; ++hq) {
                const int hkv = hq / GQA;
                std::vector<float> scores(t + 1);
                float mx = -1e30f;
                for (int s = 0; s <= t; ++s) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += __bfloat162float(hQ[(static_cast<size_t>(t) * Hq + hq) * D + d]) *
                               k_ref[(static_cast<size_t>(s) * Hkv + hkv) * D + d];
                    }
                    scores[s] = dot * scale;
                    mx = std::max(mx, scores[s]);
                }
                float sum = 0.0f;
                for (int s = 0; s <= t; ++s) { scores[s] = std::exp(scores[s] - mx); sum += scores[s]; }
                float* out_row = cpu_y.data() + (static_cast<size_t>(t) * Hq + hq) * D;
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int s = 0; s <= t; ++s) acc += (scores[s] / sum) * v_ref[(static_cast<size_t>(s) * Hkv + hkv) * D + d];
                    const float g = __bfloat162float(hGate[(static_cast<size_t>(t) * Hq + hq) * D + d]);
                    out_row[d] = acc / (1.0f + std::exp(-g));
                }
                if constexpr (FUSE_H64_ROT) {
                    for (int ch = 0; ch < 4; ++ch) fwht64_inplace(out_row + ch * 64);
                }
            }
        }
    }

    __nv_bfloat16 *dQ = nullptr, *dGate = nullptr, *dY_tma = nullptr, *dY_fb = nullptr;
    uint32_t *dKV = nullptr, *dQ4_tma = nullptr, *dQ4_fb = nullptr;
    uint8_t  *dS1_tma = nullptr, *dS1_fb = nullptr;
    float* dSc = nullptr;
    int32_t *dPt = nullptr, *dPos = nullptr;
    const size_t n_g16 = static_cast<size_t>(T) * Hq * (D / 16);

    CK(cudaMalloc(&dQ, hQ.size() * 2));
    CK(cudaMalloc(&dGate, hGate.size() * 2));
    CK(cudaMalloc(&dY_tma, hQ.size() * 2));
    CK(cudaMalloc(&dY_fb, hQ.size() * 2));
    CK(cudaMalloc(&dKV, hKV.size()));
    CK(cudaMalloc(&dSc, hSc.size() * 4));
    CK(cudaMalloc(&dPt, page_table.size() * 4));
    CK(cudaMalloc(&dPos, hPos.size() * 4));
    if constexpr (EMIT_MXF4_1T) {
        CK(cudaMalloc(&dQ4_tma, n_g16 * 8));
        CK(cudaMalloc(&dQ4_fb,  n_g16 * 8));
        CK(cudaMalloc(&dS1_tma, n_g16));
        CK(cudaMalloc(&dS1_fb,  n_g16));
    }

    CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dGate, hGate.data(), hGate.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dKV, hKV.data(), hKV.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSc, hSc.data(), hSc.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPt, page_table.data(), page_table.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPos, hPos.data(), hPos.size() * 4, cudaMemcpyHostToDevice));

    const uint64_t tot_blks = static_cast<uint64_t>(N_PAGES) * Hkv * BLKS_PER_PAGE;
    const bool ok1 = optc::kernels::qsa_tma_a5::launch_qsa_dense_k8v8_a5_bkv64_impl<256, FUSE_H64_ROT, EMIT_MXF4_1T, true>(
        dQ, dKV, dSc, dPt, dPos, dGate, Hq * D, dY_tma, T, Hq, Hkv, scale, nullptr, nullptr, dQ4_tma, dS1_tma, tot_blks);
    CK(cudaGetLastError());
    const bool ok2 = optc::kernels::qsa_tma_a5::launch_qsa_dense_k8v8_a5_bkv64_impl<256, FUSE_H64_ROT, EMIT_MXF4_1T, true>(
        dQ, dKV, dSc, dPt, dPos, dGate, Hq * D, dY_fb,  T, Hq, Hkv, scale, nullptr, nullptr, dQ4_fb,  dS1_fb,  0ULL);
    CK(cudaGetLastError());
    if (!ok1 || !ok2) {
        fprintf(stderr, "FAIL: launch_qsa_dense_k8v8_a5_bkv64_impl returned false for %s!\n", label);
        exit(1);
    }
    CK(cudaDeviceSynchronize());

    std::vector<uint16_t> y_tma_u(hQ.size()), y_fb_u(hQ.size());
    CK(cudaMemcpy(y_tma_u.data(), dY_tma, y_tma_u.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_fb_u.data(),  dY_fb,  y_fb_u.size() * 2,  cudaMemcpyDeviceToHost));
    if (y_tma_u != y_fb_u) {
        fprintf(stderr, "FAIL: 2D TMA BKV=64 vs fallback Y bit mismatch (%s)!\n", label);
        exit(1);
    }
    if constexpr (EMIT_MXF4_1T) {
        std::vector<uint32_t> q4_tma(n_g16 * 2), q4_fb(n_g16 * 2);
        std::vector<uint8_t>  s1_tma(n_g16),     s1_fb(n_g16);
        CK(cudaMemcpy(q4_tma.data(), dQ4_tma, q4_tma.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(q4_fb.data(),  dQ4_fb,  q4_fb.size() * 4,  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s1_tma.data(), dS1_tma, s1_tma.size(),     cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s1_fb.data(),  dS1_fb,  s1_fb.size(),      cudaMemcpyDeviceToHost));
        if (q4_tma != q4_fb || s1_tma != s1_fb) {
            fprintf(stderr, "FAIL: 2D TMA BKV=64 vs fallback MXF4 bit mismatch (%s)!\n", label);
            exit(1);
        }
        bool any_nonzero_s1 = false;
        for (uint8_t s : s1_tma) if (s != 0) { any_nonzero_s1 = true; break; }
        if (!any_nonzero_s1) {
            fprintf(stderr, "FAIL: MXF4 scales are all zero (%s)!\n", label);
            exit(1);
        }
    }

    if (check_cpu_ref) {
        std::vector<float> y_tma_f(hQ.size());
        for (size_t i = 0; i < hQ.size(); ++i) {
            if constexpr (FUSE_H64_ROT) y_tma_f[i] = __half2float(__ushort_as_half(y_tma_u[i]));
            else                        y_tma_f[i] = __bfloat162float(__ushort_as_bfloat16(y_tma_u[i]));
        }
        const double cos_ref = cosine_f32(cpu_y, y_tma_f);
        printf("  [QSA-TMA-BKV64] TMA==Fallback (diff_bits==0) | vs CPU FP32 cos=%.6f\n", cos_ref);
        if (cos_ref < 0.9995) {
            fprintf(stderr, "FAIL: 2D TMA BKV=64 cosine %.6f < 0.9995 (%s)!\n", cos_ref, label);
            exit(1);
        }
    } else {
        printf("  [QSA-TMA-BKV64] TMA==Fallback (diff_bits==0) [PASS]\n");
    }

    if (check_10x_det) {
        std::vector<uint16_t> y_cur(hQ.size());
        for (int rep = 0; rep < 10; ++rep) {
            optc::kernels::qsa_tma_a5::launch_qsa_dense_k8v8_a5_bkv64_impl<256, FUSE_H64_ROT, EMIT_MXF4_1T, true>(
                dQ, dKV, dSc, dPt, dPos, dGate, Hq * D, dY_tma, T, Hq, Hkv, scale, nullptr, nullptr, dQ4_tma, dS1_tma, tot_blks);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(y_cur.data(), dY_tma, y_cur.size() * 2, cudaMemcpyDeviceToHost));
            if (y_cur != y_tma_u) {
                fprintf(stderr, "FAIL: 2D TMA BKV=64 nondeterminism at rep %d (%s)\n", rep, label);
                exit(1);
            }
        }
        printf("  [QSA-TMA-BKV64] 10x Determinism: diff_bits == 0 [PASS]\n");
    }

    if constexpr (EMIT_MXF4_1T) {
        CK(cudaFree(dS1_fb)); CK(cudaFree(dS1_tma));
        CK(cudaFree(dQ4_fb)); CK(cudaFree(dQ4_tma));
    }
    CK(cudaFree(dPos)); CK(cudaFree(dPt)); CK(cudaFree(dSc)); CK(cudaFree(dKV));
    CK(cudaFree(dY_fb)); CK(cudaFree(dY_tma)); CK(cudaFree(dGate)); CK(cudaFree(dQ));
}

} // namespace

int main() {
    // GDN Warp-Spec suites: partial-tail + CPU FP32 reference, Qwen4, Flash-Next
    run_gdn_ws_suite("PartialTail-CPU", 4,  8,  65,  /*check_cpu_ref=*/true);
    run_gdn_ws_suite("Qwen4",           16, 32, 512, /*check_cpu_ref=*/false);
    run_gdn_ws_suite("Flash-Next",      16, 48, 512, /*check_cpu_ref=*/false);

    // 2D TMA BKV=64 QSA suites: standard, zero-tx tail (T=33), GQA=12 tail, multi-page {1,0}, H64-Rot, MXF4
    run_qsa_tma_case<false, false>("Base-128",      128, 16, 2, {0},    /*cpu=*/true,  /*det=*/true);
    run_qsa_tma_case<false, false>("ZeroTxTail-33",  33, 16, 2, {0},    /*cpu=*/true,  /*det=*/false);
    run_qsa_tma_case<false, false>("GQA12-Tail",     64, 24, 2, {0},    /*cpu=*/true,  /*det=*/false);
    run_qsa_tma_case<false, false>("MultiPage-600", 600, 16, 2, {1, 0}, /*cpu=*/false, /*det=*/false);
    run_qsa_tma_case<true,  false>("FuseH64Rot",     64, 16, 2, {0},    /*cpu=*/true,  /*det=*/false);
    run_qsa_tma_case<false, true> ("EmitMXF4",       64, 16, 2, {0},    /*cpu=*/true,  /*det=*/false);

    printf("\n[PASS] ALL Track A A5 GDN Warp-Spec & 2D TMA BKV=64 QSA Prefill tests passed!\n");
    return 0;
}
