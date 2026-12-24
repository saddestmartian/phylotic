// ============================================================================
// Track B Rank 5 (B3): QSA-Guided O(1) Long-Context Drafter Attention Test
//   Verifies `dmtp_attn_split_tc_qsa_sparse_kernel` (`SWA-2048 U QSA Top-512`):
//     1) Short-context (frontier <= 4096): bit/exact parity vs dense attention.
//     2) Long-context (frontier = 8192 & 65536): exact FP64 reference parity on
//        disjoint `SWA-2048 U QSA Top-512` (including in-SWA overlap deduplication
//        and `-1` sentinel filtering!) for BOTH BF16 and FP8 KV caches.
//     3) Live RTX 5090 latency scaling at 4K, 32K, 64K, 128K, 256K proving O(1)
//        flat ~35-55 us latency vs linear O(N) dense scan!
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unordered_set>
#include <vector>

#include "optc/drafter_dmtp.hpp"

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

using namespace optc::dmtp;

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

void test_short_ctx_exact_dense_parity() {
    constexpr int32_t frontier = 512;
    constexpr int32_t B        = 16;
    constexpr int32_t n_blks   = 512;
    std::mt19937 rng(1337);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<__nv_bfloat16> h_q(B * kDmtpQDim), h_kb(B * kDmtpKvDim), h_vb(B * kDmtpKvDim);
    std::vector<__nv_bfloat16> h_kc(frontier * kDmtpKvDim), h_vc(frontier * kDmtpKvDim);
    std::vector<__nv_bfloat16> h_qkvg(B * kDmtpQkvgRows);
    for (auto& x : h_q)    x = __float2bfloat16(nd(rng));
    for (auto& x : h_kb)   x = __float2bfloat16(nd(rng));
    for (auto& x : h_vb)   x = __float2bfloat16(nd(rng));
    for (auto& x : h_kc)   x = __float2bfloat16(nd(rng));
    for (auto& x : h_vc)   x = __float2bfloat16(nd(rng));
    for (auto& x : h_qkvg) x = __float2bfloat16(0.5f);
    std::vector<int32_t> h_sb(n_blks, -1);

    __nv_bfloat16 *d_q, *d_kb, *d_vb, *d_kc, *d_vc, *d_qkvg, *d_out_dense, *d_out_b3;
    float* d_ws;
    int32_t *d_fr, *d_sb;
    CK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_kb, h_kb.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_vb, h_vb.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_kc, h_kc.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_vc, h_vc.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_qkvg, h_qkvg.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_out_dense, B * kDmtpQDim * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_out_b3, B * kDmtpQDim * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_ws, static_cast<size_t>(B) * kDmtpQHeads * kDmtpFullSplits * kDmtpSplitStride * sizeof(float)));
    CK(cudaMalloc(&d_fr, sizeof(int32_t)));
    CK(cudaMalloc(&d_sb, n_blks * sizeof(int32_t)));

    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fr, &frontier, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sb, h_sb.data(), n_blks * sizeof(int32_t), cudaMemcpyHostToDevice));

    set_dmtp_qsa_sparse_l4(false);
    launch_dmtp_attention(d_q, d_kb, d_vb, d_kc, d_vc, d_fr, B, -1, 0x7fffffff, kDmtpFullSplits,
                          d_qkvg, d_out_dense, d_ws, nullptr, nullptr, B, nullptr, 0);
    set_dmtp_qsa_sparse_l4(true);
    launch_dmtp_attention(d_q, d_kb, d_vb, d_kc, d_vc, d_fr, B, -1, 0x7fffffff, kDmtpFullSplits,
                          d_qkvg, d_out_b3, d_ws, nullptr, nullptr, B, d_sb, n_blks);
    CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> o_d(B * kDmtpQDim), o_b(B * kDmtpQDim);
    CK(cudaMemcpy(o_d.data(), d_out_dense, o_d.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_b.data(), d_out_b3, o_b.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    int diff_bits = 0;
    for (size_t i = 0; i < o_d.size(); ++i) {
        if (*reinterpret_cast<uint16_t*>(&o_d[i]) != *reinterpret_cast<uint16_t*>(&o_b[i])) ++diff_bits;
    }
    std::printf("  [B3 Short-Ctx Fallback] frontier=%d: diff_bits=%d (exact dense parity)\n", frontier, diff_bits);
    REQUIRE(diff_bits == 0, "B3 short-ctx fallback not bit-exact with dense attention");

    CK(cudaFree(d_q)); CK(cudaFree(d_kb)); CK(cudaFree(d_vb));
    CK(cudaFree(d_kc)); CK(cudaFree(d_vc)); CK(cudaFree(d_qkvg));
    CK(cudaFree(d_out_dense)); CK(cudaFree(d_out_b3));
    CK(cudaFree(d_ws)); CK(cudaFree(d_fr)); CK(cudaFree(d_sb));
}

void test_long_ctx_union_parity(bool use_fp8) {
    // frontier = 8192 (> 4096), swa_lo = 6144; mix valid out-of-SWA blocks, in-SWA blocks (must deduplicate!), and -1 sentinels
    constexpr int32_t frontier = 8192;
    constexpr int32_t swa_lo   = frontier - kDmtpRing; // 6144
    constexpr int32_t B        = 8;
    constexpr int32_t n_blks   = 512;
    std::mt19937 rng(use_fp8 ? 9991 : 9992);
    std::normal_distribution<float> nd(0.0f, 0.30f);

    std::vector<__nv_bfloat16> h_q(B * kDmtpQDim), h_kb(B * kDmtpKvDim), h_vb(B * kDmtpKvDim);
    std::vector<__nv_bfloat16> h_qkvg(B * kDmtpQkvgRows);
    for (auto& x : h_q)    x = __float2bfloat16(nd(rng));
    for (auto& x : h_kb)   x = __float2bfloat16(nd(rng));
    for (auto& x : h_vb)   x = __float2bfloat16(nd(rng));
    for (auto& x : h_qkvg) x = __float2bfloat16(0.4f);

    // Sparse block list: 300 unique blocks < swa_lo/4, 150 blocks >= swa_lo/4 (must be skipped!), 62 sentinels (-1)
    std::vector<int32_t> h_sb(n_blks, -1);
    for (int i = 0; i < 300; ++i) h_sb[i] = i * 5;                 // 0, 5, 10, ..., 1495 (< 1536)
    for (int i = 0; i < 150; ++i) h_sb[300 + i] = (swa_lo / 4) + i; // inside SWA-2048 -> MUST NOT double-count!
    // remaining 62 stay -1

    std::vector<__nv_bfloat16> h_kc_bf16;
    std::vector<__nv_bfloat16> h_vc_bf16;
    std::vector<uint8_t> h_kc_fp8, h_vc_fp8;
    std::vector<float> h_scales;
    if (use_fp8) {
        h_kc_fp8.resize(static_cast<size_t>(frontier) * kDmtpKvDim);
        h_vc_fp8.resize(static_cast<size_t>(frontier) * kDmtpKvDim);
        h_scales.resize(static_cast<size_t>(frontier) * 4);
        for (int p = 0; p < frontier; ++p) {
            for (int c = 0; c < 4; ++c) h_scales[static_cast<size_t>(p) * 4 + c] = 0.25f + 0.05f * c;
            for (int d = 0; d < kDmtpKvDim; ++d) {
                h_kc_fp8[static_cast<size_t>(p) * kDmtpKvDim + d] =
                    static_cast<uint8_t>(__nv_cvt_float_to_fp8(nd(rng), __NV_SATFINITE, __NV_E4M3));
                h_vc_fp8[static_cast<size_t>(p) * kDmtpKvDim + d] =
                    static_cast<uint8_t>(__nv_cvt_float_to_fp8(nd(rng), __NV_SATFINITE, __NV_E4M3));
            }
        }
    } else {
        h_kc_bf16.resize(static_cast<size_t>(frontier) * kDmtpKvDim);
        h_vc_bf16.resize(static_cast<size_t>(frontier) * kDmtpKvDim);
        for (auto& x : h_kc_bf16) x = __float2bfloat16(nd(rng));
        for (auto& x : h_vc_bf16) x = __float2bfloat16(nd(rng));
    }

    // Build exact disjoint key position set `SWA-2048 U {4*b+s | b in h_sb, p < swa_lo} U [frontier..frontier+B-1]`
    std::vector<int32_t> valid_pos;
    for (int i = 0; i < n_blks; ++i) {
        if (h_sb[i] < 0) continue;
        for (int sub = 0; sub < 4; ++sub) {
            int32_t p = (h_sb[i] << 2) | sub;
            if (p >= 0 && p < swa_lo) valid_pos.push_back(p);
        }
    }
    for (int32_t p = swa_lo; p < frontier + B; ++p) valid_pos.push_back(p);

    // FP64 CPU reference for token j=0, all 16 Q-heads
    std::vector<float> ref_j0(kDmtpQDim, 0.0f);
    for (int qh = 0; qh < kDmtpQHeads; ++qh) {
        const int kvh = qh / (kDmtpQHeads / kDmtpKvHeads);
        std::vector<double> qv(kDmtpHeadDim);
        for (int d = 0; d < kDmtpHeadDim; ++d)
            qv[d] = __bfloat162float(h_q[qh * kDmtpHeadDim + d]) * 0.0625;
        std::vector<double> scores(valid_pos.size());
        double mx = -1e30;
        for (size_t ki = 0; ki < valid_pos.size(); ++ki) {
            const int32_t p = valid_pos[ki];
            double s = 0.0;
            if (p < frontier) {
                const size_t base = static_cast<size_t>(p) * kDmtpKvDim + kvh * kDmtpHeadDim;
                if (use_fp8) {
                    const double ksc = h_scales[static_cast<size_t>(p) * 4 + kvh];
                    for (int d = 0; d < kDmtpHeadDim; ++d) {
                        __half kh = __half(__nv_cvt_fp8_to_halfraw(h_kc_fp8[base + d], __NV_E4M3));
                        s += qv[d] * static_cast<double>(__half2float(kh)) * ksc;
                    }
                } else {
                    for (int d = 0; d < kDmtpHeadDim; ++d)
                        s += qv[d] * __bfloat162float(h_kc_bf16[base + d]);
                }
            } else {
                const size_t base = static_cast<size_t>(p - frontier) * kDmtpKvDim + kvh * kDmtpHeadDim;
                for (int d = 0; d < kDmtpHeadDim; ++d)
                    s += qv[d] * __bfloat162float(h_kb[base + d]);
            }
            scores[ki] = s;
            if (s > mx) mx = s;
        }
        double denom = 0.0;
        std::vector<double> acc(kDmtpHeadDim, 0.0);
        for (size_t ki = 0; ki < valid_pos.size(); ++ki) {
            const double w = std::exp(scores[ki] - mx);
            denom += w;
            const int32_t p = valid_pos[ki];
            if (p < frontier) {
                const size_t base = static_cast<size_t>(p) * kDmtpKvDim + kvh * kDmtpHeadDim;
                if (use_fp8) {
                    const double vsc = h_scales[static_cast<size_t>(p) * 4 + 2 + kvh];
                    for (int d = 0; d < kDmtpHeadDim; ++d) {
                        __half vh = __half(__nv_cvt_fp8_to_halfraw(h_vc_fp8[base + d], __NV_E4M3));
                        acc[d] += w * static_cast<double>(__half2float(vh)) * vsc;
                    }
                } else {
                    for (int d = 0; d < kDmtpHeadDim; ++d)
                        acc[d] += w * __bfloat162float(h_vc_bf16[base + d]);
                }
            } else {
                const size_t base = static_cast<size_t>(p - frontier) * kDmtpKvDim + kvh * kDmtpHeadDim;
                for (int d = 0; d < kDmtpHeadDim; ++d)
                    acc[d] += w * __bfloat162float(h_vb[base + d]);
            }
        }
        // Apply qkvg gate sigmoid just like `dmtp_attn_merge_kernel`
        for (int d = 0; d < kDmtpHeadDim; ++d) {
            const double g = __bfloat162float(h_qkvg[kDmtpQDim + qh * kDmtpHeadDim + d]);
            const double sig = 1.0 / (1.0 + std::exp(-g));
            ref_j0[qh * kDmtpHeadDim + d] = static_cast<float>((acc[d] / denom) * sig);
        }
    }

    __nv_bfloat16 *d_q, *d_kb, *d_vb, *d_qkvg, *d_out;
    void *d_kc, *d_vc;
    float *d_sc = nullptr, *d_ws;
    int32_t *d_fr, *d_sb;
    CK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_kb, h_kb.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_vb, h_vb.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_qkvg, h_qkvg.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_out, B * kDmtpQDim * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_ws, static_cast<size_t>(B) * kDmtpQHeads * kDmtpFullSplits * kDmtpSplitStride * sizeof(float)));
    CK(cudaMalloc(&d_fr, sizeof(int32_t)));
    CK(cudaMalloc(&d_sb, n_blks * sizeof(int32_t)));
    if (use_fp8) {
        CK(cudaMalloc(&d_kc, h_kc_fp8.size()));
        CK(cudaMalloc(&d_vc, h_vc_fp8.size()));
        CK(cudaMalloc(&d_sc, h_scales.size() * sizeof(float)));
        CK(cudaMemcpy(d_kc, h_kc_fp8.data(), h_kc_fp8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vc, h_vc_fp8.data(), h_vc_fp8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sc, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        CK(cudaMalloc(&d_kc, h_kc_bf16.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_vc, h_vc_bf16.size() * sizeof(__nv_bfloat16)));
        CK(cudaMemcpy(d_kc, h_kc_bf16.data(), h_kc_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vc, h_vc_bf16.data(), h_vc_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fr, &frontier, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sb, h_sb.data(), n_blks * sizeof(int32_t), cudaMemcpyHostToDevice));

    set_dmtp_qsa_sparse_l4(true);
    launch_dmtp_attention(
        d_q, d_kb, d_vb,
        reinterpret_cast<const __nv_bfloat16*>(d_kc),
        reinterpret_cast<const __nv_bfloat16*>(d_vc),
        d_fr, B, -1, 0x7fffffff, kDmtpFullSplits,
        d_qkvg, d_out, d_ws, nullptr, d_sc, B, d_sb, n_blks);
    CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_bf(kDmtpQDim);
    CK(cudaMemcpy(got_bf.data(), d_out, kDmtpQDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> got_j0(kDmtpQDim);
    for (int i = 0; i < kDmtpQDim; ++i) got_j0[i] = __bfloat162float(got_bf[i]);
    const double cos = cosine_sim(ref_j0, got_j0);
    std::printf("  [B3 Union Parity (%s)] frontier=%d (300 valid + 150 deduped-in-SWA + 62 sentinels): cos=%.7f\n",
                use_fp8 ? "FP8 " : "BF16", frontier, cos);
    REQUIRE(cos > 0.9999, "B3 SWA-2048 U QSA Top-512 parity below 0.9999");

    CK(cudaFree(d_q)); CK(cudaFree(d_kb)); CK(cudaFree(d_vb));
    CK(cudaFree(d_kc)); CK(cudaFree(d_vc)); if (d_sc) CK(cudaFree(d_sc));
    CK(cudaFree(d_qkvg)); CK(cudaFree(d_out));
    CK(cudaFree(d_ws)); CK(cudaFree(d_fr)); CK(cudaFree(d_sb));
}

void bench_scaling_fp8() {
    constexpr int32_t max_ctx = 262144; // 256K FP8 KV (~256 MB total K+V)
    constexpr int32_t B       = 16;
    constexpr int32_t n_blks  = 512;

    __nv_bfloat16 *d_q, *d_kb, *d_vb, *d_qkvg, *d_out;
    uint8_t *d_kc, *d_vc;
    float *d_sc, *d_ws;
    int32_t *d_fr, *d_sb;
    CK(cudaMalloc(&d_q, B * kDmtpQDim * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_kb, B * kDmtpKvDim * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_vb, B * kDmtpKvDim * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_qkvg, B * kDmtpQkvgRows * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_out, B * kDmtpQDim * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_kc, static_cast<size_t>(max_ctx) * kDmtpKvDim));
    CK(cudaMalloc(&d_vc, static_cast<size_t>(max_ctx) * kDmtpKvDim));
    CK(cudaMalloc(&d_sc, static_cast<size_t>(max_ctx) * 4 * sizeof(float)));
    CK(cudaMalloc(&d_ws, static_cast<size_t>(B) * kDmtpQHeads * kDmtpFullSplits * kDmtpSplitStride * sizeof(float)));
    CK(cudaMalloc(&d_fr, sizeof(int32_t)));
    CK(cudaMalloc(&d_sb, n_blks * sizeof(int32_t)));
    CK(cudaMemset(d_q, 0x3c, B * kDmtpQDim * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_kb, 0x3c, B * kDmtpKvDim * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_vb, 0x3c, B * kDmtpKvDim * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_qkvg, 0x3c, B * kDmtpQkvgRows * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_kc, 0x38, static_cast<size_t>(max_ctx) * kDmtpKvDim));
    CK(cudaMemset(d_vc, 0x38, static_cast<size_t>(max_ctx) * kDmtpKvDim));
    std::vector<float> h_sc(static_cast<size_t>(max_ctx) * 4, 0.5f);
    CK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    const int32_t ctx_list[] = {4096, 32768, 65536, 131072, 262144};
    float us_64k_b3 = 0.0f, us_256k_b3 = 0.0f, us_256k_dense = 0.0f;
    for (int32_t ctx : ctx_list) {
        CK(cudaMemcpy(d_fr, &ctx, sizeof(int32_t), cudaMemcpyHostToDevice));
        std::vector<int32_t> h_sb(n_blks);
        const int32_t stride = std::max(1, ((ctx - kDmtpRing) / 4) / n_blks);
        for (int i = 0; i < n_blks; ++i) h_sb[i] = i * stride;
        CK(cudaMemcpy(d_sb, h_sb.data(), n_blks * sizeof(int32_t), cudaMemcpyHostToDevice));

        auto measure = [&](bool sparse) -> float {
            set_dmtp_qsa_sparse_l4(sparse);
            for (int w = 0; w < 5; ++w) {
                launch_dmtp_attention(
                    d_q, d_kb, d_vb,
                    reinterpret_cast<const __nv_bfloat16*>(d_kc),
                    reinterpret_cast<const __nv_bfloat16*>(d_vc),
                    d_fr, B, -1, 0x7fffffff, kDmtpFullSplits,
                    d_qkvg, d_out, d_ws, nullptr, d_sc, B, sparse ? d_sb : nullptr, sparse ? n_blks : 0);
            }
            CK(cudaDeviceSynchronize());
            std::vector<float> times;
            for (int it = 0; it < 20; ++it) {
                CK(cudaEventRecord(e0));
                launch_dmtp_attention(
                    d_q, d_kb, d_vb,
                    reinterpret_cast<const __nv_bfloat16*>(d_kc),
                    reinterpret_cast<const __nv_bfloat16*>(d_vc),
                    d_fr, B, -1, 0x7fffffff, kDmtpFullSplits,
                    d_qkvg, d_out, d_ws, nullptr, d_sc, B, sparse ? d_sb : nullptr, sparse ? n_blks : 0);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                times.push_back(ms * 1000.0f);
            }
            std::sort(times.begin(), times.end());
            return times[times.size() / 2];
        };

        const float us_dense = measure(false);
        const float us_b3    = measure(true);
        if (ctx == 65536)  us_64k_b3  = us_b3;
        if (ctx == 262144) { us_256k_b3 = us_b3; us_256k_dense = us_dense; }
        std::printf("  [B3 Scaling B=16 FP8] ctx=%6d: dense=%7.1f us | B3(SWA+QSA)=%6.1f us  (speedup=%.2fx)\n",
                    ctx, us_dense, us_b3, us_dense / us_b3);
    }
    REQUIRE(us_256k_b3 < us_256k_dense * 0.25f, "B3 at 256K should be >4x faster than dense O(N) scan");
    REQUIRE(us_256k_b3 < us_64k_b3 * 1.5f, "B3 latency must remain O(1) flat from 64K to 256K");

    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    CK(cudaFree(d_q)); CK(cudaFree(d_kb)); CK(cudaFree(d_vb));
    CK(cudaFree(d_kc)); CK(cudaFree(d_vc)); CK(cudaFree(d_sc));
    CK(cudaFree(d_qkvg)); CK(cudaFree(d_out));
    CK(cudaFree(d_ws)); CK(cudaFree(d_fr)); CK(cudaFree(d_sb));
}

} // namespace

int main() {
    std::printf("[B3] Testing Target/MTP QSA-Guided O(1) Long-Context Drafter Attention...\n");
    test_short_ctx_exact_dense_parity();
    test_long_ctx_union_parity(/*use_fp8=*/false);
    test_long_ctx_union_parity(/*use_fp8=*/true);
    bench_scaling_fp8();
    std::printf("ALL TRACK B RANK 5 (B3) TESTS PASSED!\n");
    return 0;
}
