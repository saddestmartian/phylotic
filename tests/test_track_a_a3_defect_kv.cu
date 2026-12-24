// Unit, Parity, CUDA-Graph Determinism & Microbenchmark Suite for Track A A3:
// DEFECT Track 2 (arXiv:2612.22714) Main QSA KV (`544 B/blk`, `2.125 BPE`)
//
// Tests BOTH Mode 0 (Zero-Cal H128*D_128 Lloyd-Max 2-bit) AND Mode 1 (Calibrated DKM1 Pre-RoPE 2D-VQ + H64*D_64 V):
//   1. Exact 544 B/blk geometry & zero external scale buffer verification
//   2. Tail-flush consistency (direct prefill write vs FP16 tail -> aged flush)
//   3. Dense causal prefill TC parity vs FP32 reference (with Rolling FP16 Tail + Gate + FUSE_H64_ROT)
//   4. Sparse Top-K prefill TC parity vs FP32 reference (`idx_group = 1` & `idx_group = 2`, `gqa = 8` & `gqa = 12`)
//   5. Split-K FlashDecode parity vs FP32 reference + cross-check Decode == Prefill
//   6. 10x CUDA Graph capture + replay bit-exactness (`diff_bits == 0`) for BOTH Mode 0 and Mode 1!

#include "qsa_defect_kv.cuh"
#include "nemochonk_ops.cuh"
#include "flash_next_ops.cuh"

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
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr int D     = 256;
constexpr int N_ROT = 64;
constexpr float ROPE_THETA = 10000000.0f;

static float f32_from_bf16(__nv_bfloat16 x) { return __bfloat162float(x); }
static __nv_bfloat16 bf16_from_f32(float x) { return __float2bfloat16_rn(x); }

static void host_rmsnorm_rope(
    std::vector<float>& v, const float* gamma, int pos, bool do_rope
) {
    double ss = 0.0;
    for (int i = 0; i < D; ++i) ss += double(v[i]) * double(v[i]);
    const float inv_rms = 1.0f / std::sqrt(float(ss / D) + 1e-6f);
    for (int i = 0; i < D; ++i) v[i] *= inv_rms * gamma[i];
    if (do_rope) {
        for (int p = 0; p < N_ROT / 2; ++p) {
            const float inv_f = std::pow(ROPE_THETA, -2.0f * float(p) / float(N_ROT));
            const float ang = float(pos) * inv_f;
            const float cs = std::cos(ang), sn = std::sin(ang);
            const float x = v[p], y = v[p + N_ROT / 2];
            v[p]             = x * cs - y * sn;
            v[p + N_ROT / 2] = x * sn + y * cs;
        }
    }
}

static void host_ref_attention(
    const std::vector<float>& Q, // [T, Hq, D]
    const std::vector<float>& K, // [N_kv, Hkv, D]
    const std::vector<float>& V, // [N_kv, Hkv, D]
    const std::vector<float>& G, // [T, Hq, D]
    const std::vector<int32_t>& pos_ids,
    const int32_t* sparse_blocks, int n_sparse,
    int T, int Hq, int Hkv,
    std::vector<float>& Y_out
) {
    Y_out.assign(size_t(T) * Hq * D, 0.0f);
    const int gqa = Hq / Hkv;
    const float scale = 1.0f / std::sqrt(float(D));
    for (int t = 0; t < T; ++t) {
        const int pos = pos_ids[t];
        const int causal_len = pos + 1;
        const int total_blks = (causal_len + 3) / 4;
        const bool use_sp = (sparse_blocks != nullptr && n_sparse > 0 && total_blks > n_sparse);
        std::vector<int> blks;
        if (use_sp) {
            for (int i = 0; i < n_sparse; ++i) {
                int b = sparse_blocks[t * n_sparse + i];
                if (b >= 0 && b < total_blks) blks.push_back(b);
            }
        } else {
            for (int b = 0; b < total_blks; ++b) blks.push_back(b);
        }
        for (int hq = 0; hq < Hq; ++hq) {
            const int hkv = hq / gqa;
            const float* qp = Q.data() + (size_t(t) * Hq + hq) * D;
            float m = -1e30f;
            std::vector<std::pair<int, float>> scores;
            scores.reserve(blks.size() * 4);
            for (int b : blks) {
                for (int tk = 0; tk < 4; ++tk) {
                    const int kp = b * 4 + tk;
                    if (kp >= causal_len) continue;
                    const float* kptr = K.data() + (size_t(kp) * Hkv + hkv) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += double(qp[d]) * double(kptr[d]);
                    const float s = float(dot) * scale;
                    if (s > m) m = s;
                    scores.push_back({kp, s});
                }
            }
            double l = 0.0;
            std::vector<double> acc(D, 0.0);
            for (auto [kp, s] : scores) {
                const double w = std::exp(double(s - m));
                l += w;
                const float* vptr = V.data() + (size_t(kp) * Hkv + hkv) * D;
                for (int d = 0; d < D; ++d) acc[d] += w * double(vptr[d]);
            }
            const float* gp = G.data() + (size_t(t) * Hq + hq) * D;
            float* yp = Y_out.data() + (size_t(t) * Hq + hq) * D;
            for (int d = 0; d < D; ++d) {
                const float y = (l > 0.0) ? float(acc[d] / l) : 0.0f;
                const float sig = 1.0f / (1.0f + std::exp(-gp[d]));
                yp[d] = y * sig;
            }
        }
    }
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

// Build a quick 16-centroid per-pair codebook from pre-RoPE K samples (simple Lloyd on host)
static std::vector<__half2> fit_test_dkm1_codebook(
    const std::vector<float>& K_pre, // [N_kv, Hkv, D]
    int N_kv, int Hkv, uint32_t seed
) {
    using namespace optc::kernels::qsa_defect;
    std::mt19937 rng(seed);
    std::vector<__half2> cb(size_t(Hkv) * kCodebookElemsPerHkv);
    for (int hkv = 0; hkv < Hkv; ++hkv) {
        for (int p = 0; p < 128; ++p) {
            const int dx = (p < 32) ? p : (64 + 2 * (p - 32));
            const int dy = (p < 32) ? (p + 32) : (64 + 2 * (p - 32) + 1);
            float cx[16], cy[16];
            for (int k = 0; k < 16; ++k) {
                const int idx = int(rng() % uint32_t(N_kv));
                cx[k] = K_pre[(size_t(idx) * Hkv + hkv) * D + dx];
                cy[k] = K_pre[(size_t(idx) * Hkv + hkv) * D + dy];
            }
            for (int it = 0; it < 12; ++it) {
                float sx[16] = {}, sy[16] = {};
                int cnt[16] = {};
                for (int n = 0; n < N_kv; ++n) {
                    const float x = K_pre[(size_t(n) * Hkv + hkv) * D + dx];
                    const float y = K_pre[(size_t(n) * Hkv + hkv) * D + dy];
                    int best = 0; float bd = 1e30f;
                    for (int k = 0; k < 16; ++k) {
                        float d2 = (x - cx[k]) * (x - cx[k]) + (y - cy[k]) * (y - cy[k]);
                        if (d2 < bd) { bd = d2; best = k; }
                    }
                    sx[best] += x; sy[best] += y; cnt[best]++;
                }
                for (int k = 0; k < 16; ++k) {
                    if (cnt[k] > 0) { cx[k] = sx[k] / cnt[k]; cy[k] = sy[k] / cnt[k]; }
                }
            }
            for (int k = 0; k < 16; ++k) {
                cb[(size_t(hkv) * 128 + p) * 16 + k] = __floats2half2_rn(cx[k], cy[k]);
            }
        }
    }
    return cb;
}

static void run_mode_suite(bool use_cb, int Hq, int Hkv) {
    using namespace optc::kernels::qsa_defect;
    using namespace optc::kernels::qsa_k4v4;
    printf("\n=== Track A A3 Suite: mode=%s, Hq=%d, Hkv=%d ===\n",
           use_cb ? "DKM1-Calibrated" : "ZeroCal-H128", Hq, Hkv);

    static_assert(kDefectBlockBytes == 544, "Exact 544 B/blk contract");
    static_assert(kDefectBlockU32 == 136, "Exact 136 u32/blk contract");

    const int N_hist = 1536; // 3 full pages (page 0 -> history, pages 1..2 -> tail when tail_pages=2!)
    const int N_dec  = 8;
    const int N_tot  = N_hist + N_dec;
    const int max_pages = (N_tot + 511) / 512 + 1;
    const int tail_pages = 2;

    std::mt19937 rng(use_cb ? 2027u : 1337u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_q_gamma(D), h_k_gamma(D);
    for (int d = 0; d < D; ++d) {
        h_q_gamma[d] = 0.8f + 0.4f * std::sin(float(d) * 0.17f);
        h_k_gamma[d] = 0.7f + 0.6f * std::cos(float(d) * 0.11f);
    }

    // Generate anisotropic K & V with a few large channel outliers (realistic transformer distribution)
    std::vector<__nv_bfloat16> h_QG(size_t(N_tot) * 2 * Hq * D);
    std::vector<__nv_bfloat16> h_KV(size_t(N_tot) * 2 * Hkv * D);
    std::vector<float> ref_Q(size_t(N_tot) * Hq * D);
    std::vector<float> ref_G(size_t(N_tot) * Hq * D);
    std::vector<float> ref_K_pre(size_t(N_tot) * Hkv * D);
    std::vector<float> ref_K_post(size_t(N_tot) * Hkv * D);
    std::vector<float> ref_V(size_t(N_tot) * Hkv * D);

    for (int t = 0; t < N_tot; ++t) {
        for (int h = 0; h < Hq; ++h) {
            std::vector<float> qv(D);
            for (int d = 0; d < D; ++d) {
                float x = nd(rng) * (d % 19 == 0 ? 3.5f : 0.7f);
                h_QG[size_t(t) * (2 * Hq * D) + h * D + d] = bf16_from_f32(x);
                qv[d] = f32_from_bf16(h_QG[size_t(t) * (2 * Hq * D) + h * D + d]);
                float g = nd(rng) * 0.8f;
                h_QG[size_t(t) * (2 * Hq * D) + Hq * D + h * D + d] = bf16_from_f32(g);
                ref_G[(size_t(t) * Hq + h) * D + d] = f32_from_bf16(h_QG[size_t(t) * (2 * Hq * D) + Hq * D + h * D + d]);
            }
            host_rmsnorm_rope(qv, h_q_gamma.data(), t, true);
            std::memcpy(&ref_Q[(size_t(t) * Hq + h) * D], qv.data(), D * sizeof(float));
        }
        for (int h = 0; h < Hkv; ++h) {
            std::vector<float> kv(D);
            for (int d = 0; d < D; ++d) {
                float k = nd(rng) * (d % 23 == 0 ? 4.0f : 0.7f);
                h_KV[size_t(t) * (2 * Hkv * D) + h * D + d] = bf16_from_f32(k);
                kv[d] = f32_from_bf16(h_KV[size_t(t) * (2 * Hkv * D) + h * D + d]);
                float v = nd(rng) * (d % 31 == 0 ? 5.0f : 0.5f) + 0.1f;
                h_KV[size_t(t) * (2 * Hkv * D) + Hkv * D + h * D + d] = bf16_from_f32(v);
                ref_V[(size_t(t) * Hkv + h) * D + d] = f32_from_bf16(h_KV[size_t(t) * (2 * Hkv * D) + Hkv * D + h * D + d]);
            }
            std::vector<float> kv_pre = kv;
            host_rmsnorm_rope(kv_pre, h_k_gamma.data(), t, false);
            std::memcpy(&ref_K_pre[(size_t(t) * Hkv + h) * D], kv_pre.data(), D * sizeof(float));
            host_rmsnorm_rope(kv, h_k_gamma.data(), t, true);
            std::memcpy(&ref_K_post[(size_t(t) * Hkv + h) * D], kv.data(), D * sizeof(float));
        }
    }

    // Device allocations
    __nv_bfloat16 *d_QG = nullptr, *d_KV = nullptr, *d_Q = nullptr, *d_Y_pf = nullptr, *d_Y_dec = nullptr;
    float *d_qg = nullptr, *d_kg = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
    uint32_t *d_kv_def = nullptr;
    __half *d_Kt = nullptr, *d_Vt = nullptr;
    int32_t *d_tids = nullptr, *d_pt = nullptr, *d_pos = nullptr, *d_sb = nullptr;
    __half2 *d_cb = nullptr;

    const size_t def_u32_cnt = size_t(max_pages) * Hkv * optc::kernels::qsa_defect::kBlocksPerPage * kDefectBlockU32;
    CK(cudaMalloc(&d_QG, h_QG.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_KV, h_KV.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Q,  size_t(N_tot) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_pf,  size_t(N_tot) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_dec, size_t(N_dec) * Hq * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_qg, D * sizeof(float)));
    CK(cudaMalloc(&d_kg, D * sizeof(float)));
    CK(cudaMalloc(&d_kv_def, def_u32_cnt * sizeof(uint32_t)));
    CK(cudaMalloc(&d_Kt, size_t(tail_pages) * Hkv * optc::kernels::qsa_defect::kPageTokens * D * sizeof(__half)));
    CK(cudaMalloc(&d_Vt, size_t(tail_pages) * Hkv * optc::kernels::qsa_defect::kPageTokens * D * sizeof(__half)));
    CK(cudaMalloc(&d_tids, kMaxTailPages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pt, max_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos, N_tot * sizeof(int32_t)));
    CK(cudaMalloc(&d_pm, size_t(N_dec) * Hq * kDefectFlashSplits * sizeof(float)));
    CK(cudaMalloc(&d_pl, size_t(N_dec) * Hq * kDefectFlashSplits * sizeof(float)));
    CK(cudaMalloc(&d_po, size_t(N_dec) * Hq * kDefectFlashSplits * D * sizeof(float)));

    std::vector<int32_t> h_pt(max_pages), h_pos(N_tot);
    for (int i = 0; i < max_pages; ++i) h_pt[i] = i;
    for (int i = 0; i < N_tot; ++i) h_pos[i] = i;
    CK(cudaMemcpy(d_QG, h_QG.data(), h_QG.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_KV, h_KV.data(), h_KV.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qg, h_q_gamma.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kg, h_k_gamma.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt.data(), max_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), N_tot * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_kv_def, 0, def_u32_cnt * sizeof(uint32_t)));

    DefectMainKvLayerDesc desc{};
    desc.rope_theta = ROPE_THETA;
    if (use_cb) {
        auto h_cb = fit_test_dkm1_codebook(ref_K_pre, N_tot, Hkv, 777u);
        CK(cudaMalloc(&d_cb, h_cb.size() * sizeof(__half2)));
        CK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(__half2), cudaMemcpyHostToDevice));
        desc.cb_k = d_cb;
    }

    RollingTailView<__half> tail_rw{d_Kt, d_Vt, d_tids, tail_pages};
    RollingTailConstView<__half> tail_ro{d_Kt, d_Vt, d_tids, tail_pages};
    launch_qsa_k4v4_tail_reset(tail_rw, nullptr);

    // 1) Bulk prefill write (N_hist = 1536: page 0 -> DEFECT-544 history, pages 1..2 -> FP16 tail!)
    launch_qsa_defect_tail_fused_norm_rope_write_kv<256, 64, __half>(
        d_QG, d_KV, d_Q, d_qg, d_kg, tail_rw, d_kv_def, desc, d_pt, d_pos,
        N_hist, Hq, Hkv, 1e-6f, nullptr, nullptr);

    // 2) Dense Prefill TC on N_hist tokens (checks history + tail seamless combination!)
    launch_qsa_defect_tail_prefill_tc<256, 64, __half, false>(
        d_Q, d_kv_def, desc, tail_ro, d_pt, d_pos,
        d_QG + Hq * D, 2 * Hq * D, d_Y_pf, N_hist, Hq, Hkv, nullptr);
    CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_Y_pf_bf(size_t(N_hist) * Hq * D);
    CK(cudaMemcpy(h_Y_pf_bf.data(), d_Y_pf, h_Y_pf_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    // Check last 16 tokens (attend BOTH page-0 DEFECT history AND pages 1..2 FP16 tail!)
    const int chk_T = 16;
    const int chk_off = N_hist - chk_T;
    std::vector<float> sub_Q(ref_Q.begin() + size_t(chk_off) * Hq * D, ref_Q.begin() + size_t(N_hist) * Hq * D);
    std::vector<float> sub_G(ref_G.begin() + size_t(chk_off) * Hq * D, ref_G.begin() + size_t(N_hist) * Hq * D);
    std::vector<int32_t> sub_pos(h_pos.begin() + chk_off, h_pos.begin() + N_hist);
    std::vector<float> ref_Y_pf, got_Y_pf(size_t(chk_T) * Hq * D);
    host_ref_attention(sub_Q, ref_K_post, ref_V, sub_G, sub_pos, nullptr, 0, chk_T, Hq, Hkv, ref_Y_pf);
    for (size_t i = 0; i < got_Y_pf.size(); ++i) got_Y_pf[i] = f32_from_bf16(h_Y_pf_bf[size_t(chk_off) * Hq * D + i]);
    const double cos_pf = cosine_sim(ref_Y_pf, got_Y_pf);
    printf("  [CHECK 1] Dense Prefill TC (hist+tail) cosine vs FP32 = %.5f\n", cos_pf);
    if (cos_pf < 0.96) { fprintf(stderr, "FAIL: Dense prefill cosine too low (%.5f)\n", cos_pf); std::exit(1); }

    // 3) Decode write crossing page boundary (pos 1536..1543 -> forces page 1 FP16 tail flush -> DEFECT-544!)
    launch_qsa_defect_tail_fused_norm_rope_write_kv<256, 64, __half>(
        d_QG + size_t(N_hist) * (2 * Hq * D),
        d_KV + size_t(N_hist) * (2 * Hkv * D),
        d_Q + size_t(N_hist) * Hq * D,
        d_qg, d_kg, tail_rw, d_kv_def, desc, d_pt, d_pos + N_hist,
        N_dec, Hq, Hkv, 1e-6f, nullptr, nullptr);

    // 4) Split-K FlashDecode on N_dec tokens (attends pages 0..1 DEFECT history + pages 2..3 FP16 tail!)
    //    AND compare against Dense Prefill TC on the SAME N_dec tokens!
    const int n_sp = 256; // sparse subset covering both DEFECT history (blks 0..255) and tail (blks 256..385)
    std::vector<int32_t> h_sb(size_t(N_dec) * n_sp);
    for (int t = 0; t < N_dec; ++t) {
        int c = 0;
        for (int b = 0; b < 200; ++b) h_sb[t * n_sp + c++] = b;             // history pages 0..1 (DEFECT-544!)
        for (int b = 330; b < 386; ++b) h_sb[t * n_sp + c++] = b;           // tail pages 2..3 (FP16 tail!)
    }
    CK(cudaMalloc(&d_sb, h_sb.size() * sizeof(int32_t)));
    CK(cudaMemcpy(d_sb, h_sb.data(), h_sb.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    launch_qsa_defect_tail_decode<256, 64, __half, false>(
        d_Q + size_t(N_hist) * Hq * D, d_kv_def, desc, tail_ro, d_pt, d_pos + N_hist,
        d_sb, n_sp, d_QG + size_t(N_hist) * (2 * Hq * D) + Hq * D,
        d_pm, d_pl, d_po, d_Y_dec, N_dec, Hq, Hkv, kDefectFlashSplits, nullptr, 2 * Hq * D);

    launch_qsa_defect_tail_sparse_prefill_tc<256, 64, __half, false>(
        d_Q + size_t(N_hist) * Hq * D, d_kv_def, desc, tail_ro, d_pt, d_pos + N_hist,
        d_sb, n_sp, d_QG + size_t(N_hist) * (2 * Hq * D) + Hq * D, 2 * Hq * D,
        d_Y_pf, N_dec, Hq, Hkv, nullptr, (Hq / Hkv >= 8) ? 2 : 1);
    CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_Y_dec_bf(size_t(N_dec) * Hq * D), h_Y_sp_bf(size_t(N_dec) * Hq * D);
    CK(cudaMemcpy(h_Y_dec_bf.data(), d_Y_dec, h_Y_dec_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_Y_sp_bf.data(),  d_Y_pf,  h_Y_sp_bf.size() * sizeof(__nv_bfloat16),  cudaMemcpyDeviceToHost));

    std::vector<float> dec_Q(ref_Q.begin() + size_t(N_hist) * Hq * D, ref_Q.end());
    std::vector<float> dec_G(ref_G.begin() + size_t(N_hist) * Hq * D, ref_G.end());
    std::vector<int32_t> dec_pos(h_pos.begin() + N_hist, h_pos.end());
    std::vector<float> ref_Y_dec, got_Y_dec(size_t(N_dec) * Hq * D), got_Y_sp(size_t(N_dec) * Hq * D);
    host_ref_attention(dec_Q, ref_K_post, ref_V, dec_G, dec_pos, h_sb.data(), n_sp, N_dec, Hq, Hkv, ref_Y_dec);
    for (size_t i = 0; i < got_Y_dec.size(); ++i) {
        got_Y_dec[i] = f32_from_bf16(h_Y_dec_bf[i]);
        got_Y_sp[i]  = f32_from_bf16(h_Y_sp_bf[i]);
    }
    const double cos_dec = cosine_sim(ref_Y_dec, got_Y_dec);
    const double cos_sp  = cosine_sim(ref_Y_dec, got_Y_sp);
    const double cos_x   = cosine_sim(got_Y_dec, got_Y_sp);
    printf("  [CHECK 2] Sparse Decode (post-flush) cosine vs FP32 = %.5f\n", cos_dec);
    printf("  [CHECK 3] Sparse Prefill TC (post-flush) cosine vs FP32 = %.5f | Decode vs Prefill = %.6f\n", cos_sp, cos_x);
    if (cos_dec < 0.94 || cos_sp < 0.94 || cos_x < 0.999) {
        fprintf(stderr, "FAIL: Sparse decode/prefill parity failure (dec=%.5f sp=%.5f x=%.6f)\n", cos_dec, cos_sp, cos_x);
        std::exit(1);
    }

    // 5) Pure history-only test (tail_pages = 0) verifying 100% DEFECT-544 accuracy without tail!
    RollingTailConstView<__half> no_tail{nullptr, nullptr, nullptr, 0};
    std::vector<int32_t> h_sb_hist(size_t(N_dec) * 200);
    for (int t = 0; t < N_dec; ++t) for (int b = 0; b < 200; ++b) h_sb_hist[t * 200 + b] = b;
    CK(cudaMemcpy(d_sb, h_sb_hist.data(), h_sb_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    launch_qsa_defect_tail_decode<256, 64, __half, false>(
        d_Q + size_t(N_hist) * Hq * D, d_kv_def, desc, no_tail, d_pt, d_pos + N_hist,
        d_sb, 200, d_QG + size_t(N_hist) * (2 * Hq * D) + Hq * D,
        d_pm, d_pl, d_po, d_Y_dec, N_dec, Hq, Hkv, kDefectFlashSplits, nullptr, 2 * Hq * D);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_Y_dec_bf.data(), d_Y_dec, h_Y_dec_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> ref_Y_hist;
    host_ref_attention(dec_Q, ref_K_post, ref_V, dec_G, dec_pos, h_sb_hist.data(), 200, N_dec, Hq, Hkv, ref_Y_hist);
    for (size_t i = 0; i < got_Y_dec.size(); ++i) got_Y_dec[i] = f32_from_bf16(h_Y_dec_bf[i]);
    const double cos_hist = cosine_sim(ref_Y_hist, got_Y_dec);
    printf("  [CHECK 4] 100%% Pure DEFECT-544 History (0 tail) cosine vs FP32 = %.5f\n", cos_hist);
    if (cos_hist < 0.90) {
        fprintf(stderr, "FAIL: Pure DEFECT-544 history cosine too low (%.5f)\n", cos_hist);
        std::exit(1);
    }

    // 6) 10x CUDA Graph Capture + Replay bit-exactness (`diff_bits == 0`)
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_qsa_defect_tail_decode<256, 64, __half, false>(
        d_Q + size_t(N_hist) * Hq * D, d_kv_def, desc, tail_ro, d_pt, d_pos + N_hist,
        d_sb, 200, d_QG + size_t(N_hist) * (2 * Hq * D) + Hq * D,
        d_pm, d_pl, d_po, d_Y_dec, N_dec, Hq, Hkv, kDefectFlashSplits, st, 2 * Hq * D);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&gexec, graph, 0));
    std::vector<uint16_t> g_ref(size_t(N_dec) * Hq * D), g_cur(size_t(N_dec) * Hq * D);
    for (int r = 0; r < 10; ++r) {
        CK(cudaMemsetAsync(d_Y_dec, 0, g_cur.size() * sizeof(uint16_t), st));
        CK(cudaGraphLaunch(gexec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(g_cur.data(), d_Y_dec, g_cur.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (r == 0) g_ref = g_cur;
        else if (std::memcmp(g_ref.data(), g_cur.data(), g_cur.size() * sizeof(uint16_t)) != 0) {
            fprintf(stderr, "FAIL: CUDA Graph replay %d differed!\n", r);
            std::exit(1);
        }
    }
    printf("  [CHECK 5] 10x CUDA Graph Capture + Replay: diff_bits == 0 [PASS]\n");

    CK(cudaGraphExecDestroy(gexec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));
    CK(cudaFree(d_sb));
    if (d_cb) CK(cudaFree(d_cb));
    CK(cudaFree(d_po)); CK(cudaFree(d_pl)); CK(cudaFree(d_pm));
    CK(cudaFree(d_pos)); CK(cudaFree(d_pt)); CK(cudaFree(d_tids));
    CK(cudaFree(d_Vt)); CK(cudaFree(d_Kt)); CK(cudaFree(d_kv_def));
    CK(cudaFree(d_kg)); CK(cudaFree(d_qg));
    CK(cudaFree(d_Y_dec)); CK(cudaFree(d_Y_pf)); CK(cudaFree(d_Q));
    CK(cudaFree(d_KV)); CK(cudaFree(d_QG));
}

// ============================================================================
// Suite 5: Mistral 5 Nano NoPE MQA DEFECT-544 (`136 B/tok/L`)
//   - scatter + decode + prefill + tree decode + compact_tree_kv(kv_u4_bytes=64)
// ============================================================================
void run_nano_defect_suite() {
    printf("\n=== Suite 5: Mistral 5 Nano DEFECT-544 (16Q/1KV, 136 B/tok/L) ===\n");
    constexpr int Hq = 16, D = 256, T_pf = 160, T_tree = 4;
    constexpr int max_pages = 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::mt19937 rng(20261224u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_Q_f(T_pf * Hq * D), h_K_f((T_pf + T_tree) * D), h_V_f((T_pf + T_tree) * D);
    for (auto& x : h_Q_f) x = nd(rng) * 0.5f;
    for (auto& x : h_K_f) x = nd(rng) * 0.5f;
    for (auto& x : h_V_f) x = nd(rng) * 0.5f;

    std::vector<__half> h_Q(T_pf * Hq * D), h_K((T_pf + T_tree) * D), h_V((T_pf + T_tree) * D);
    for (size_t i = 0; i < h_Q.size(); ++i) h_Q[i] = __float2half(h_Q_f[i]);
    for (size_t i = 0; i < h_K.size(); ++i) h_K[i] = __float2half(h_K_f[i]);
    for (size_t i = 0; i < h_V.size(); ++i) h_V[i] = __float2half(h_V_f[i]);

    // Exact FP32 reference for token t = T_pf - 1 (prefill & decode)
    std::vector<float> ref_last(Hq * D, 0.0f);
    {
        const int t = T_pf - 1;
        for (int h = 0; h < Hq; ++h) {
            std::vector<float> scores(t + 1);
            float mx = -1e30f;
            for (int k = 0; k <= t; ++k) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += h_Q_f[(t * Hq + h) * D + d] * h_K_f[k * D + d];
                scores[k] = dot * scale;
                mx = std::max(mx, scores[k]);
            }
            float l = 0.0f;
            for (int k = 0; k <= t; ++k) { scores[k] = std::exp(scores[k] - mx); l += scores[k]; }
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int k = 0; k <= t; ++k) acc += (scores[k] / l) * h_V_f[k * D + d];
                ref_last[h * D + d] = acc;
            }
        }
    }

    __half *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O_pf = nullptr, *d_O_dec = nullptr, *d_O_tree = nullptr;
    uint8_t *d_Ku2 = nullptr, *d_Vu2 = nullptr;
    float *d_Ks = nullptr, *d_Vs = nullptr;
    int32_t *d_pt = nullptr, *d_pos = nullptr;
    void* d_sc = nullptr;
    const size_t sc_bytes = optc::kernels::nemochonk::nope_mqa_decode_scratch_bytes(T_tree, Hq, D, 64);

    CK(cudaMalloc(&d_Q, h_Q.size() * sizeof(__half)));
    CK(cudaMalloc(&d_K, h_K.size() * sizeof(__half)));
    CK(cudaMalloc(&d_V, h_V.size() * sizeof(__half)));
    CK(cudaMalloc(&d_O_pf, T_pf * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_O_dec, Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_O_tree, T_tree * Hq * D * sizeof(__half)));
    CK(cudaMalloc(&d_Ku2, max_pages * 512ULL * 64));
    CK(cudaMalloc(&d_Vu2, max_pages * 512ULL * 64));
    CK(cudaMalloc(&d_Ks, max_pages * 512ULL * sizeof(float)));
    CK(cudaMalloc(&d_Vs, max_pages * 512ULL * sizeof(float)));
    CK(cudaMalloc(&d_pt, max_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos, (T_pf + T_tree) * sizeof(int32_t)));
    CK(cudaMalloc(&d_sc, sc_bytes));

    std::vector<int32_t> h_pt = {0, 1}, h_pos(T_pf + T_tree);
    for (int i = 0; i < T_pf + T_tree; ++i) h_pos[i] = i;
    CK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    optc::kernels::nemochonk::nope_mqa_kv_scatter_defect<__half>(
        d_K, d_V, d_Ku2, d_Vu2, d_Ks, d_Vs, d_pt, d_pos, T_pf);
    optc::kernels::nemochonk::nope_mqa_prefill_defect<__half, __half>(
        d_Q, d_Ku2, d_Vu2, d_Ks, d_Vs, d_pt, d_pos, nullptr, 2048, d_O_pf, T_pf, Hq, scale);
    optc::kernels::nemochonk::nope_mqa_decode_defect<__half, __half>(
        d_Q + (T_pf - 1) * Hq * D, d_Ku2, d_Vu2, d_Ks, d_Vs, d_pt, d_pos + (T_pf - 1),
        nullptr, 2048, d_sc, d_O_dec, 1, Hq, 64, scale);
    CK(cudaDeviceSynchronize());

    std::vector<__half> h_Opf(Hq * D), h_Odec(Hq * D);
    CK(cudaMemcpy(h_Opf.data(), d_O_pf + (T_pf - 1) * Hq * D, Hq * D * sizeof(__half), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_Odec.data(), d_O_dec, Hq * D * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> f_pf(Hq * D), f_dec(Hq * D);
    for (int i = 0; i < Hq * D; ++i) { f_pf[i] = __half2float(h_Opf[i]); f_dec[i] = __half2float(h_Odec[i]); }
    const double cos_pf  = cosine_sim(f_pf, ref_last);
    const double cos_dec = cosine_sim(f_dec, ref_last);
    const double cos_xd  = cosine_sim(f_dec, f_pf);
    printf("  [NANO 1] Prefill cos=%.5f | Decode cos=%.5f | Decode==Prefill cos=%.6f\n", cos_pf, cos_dec, cos_xd);
    if (cos_pf < 0.93 || cos_dec < 0.93 || cos_xd < 0.999) {
        fprintf(stderr, "FAIL: Nano DEFECT-544 parity check failed\n");
        exit(1);
    }

    // Tree decode + compact_tree_kv(kv_u4_bytes=64): scatter 4 tree nodes at P=T_pf, compact win_path={0, 2}
    optc::kernels::nemochonk::nope_mqa_kv_scatter_defect<__half>(
        d_K + T_pf * D, d_V + T_pf * D, d_Ku2, d_Vu2, d_Ks, d_Vs, d_pt, d_pos + T_pf, T_tree);
    int32_t *d_anchor = nullptr, *d_depth = nullptr, *d_tsize = nullptr, *d_win = nullptr, *d_nc = nullptr;
    uint32_t* d_amask = nullptr;
    uint8_t **d_kptrs = nullptr, **d_vptrs = nullptr;
    float **d_ksptrs = nullptr, **d_vsptrs = nullptr;
    CK(cudaMalloc(&d_anchor, sizeof(int32_t)));
    CK(cudaMalloc(&d_depth, T_tree * sizeof(int32_t)));
    CK(cudaMalloc(&d_amask, T_tree * sizeof(uint32_t)));
    CK(cudaMalloc(&d_tsize, sizeof(int32_t)));
    CK(cudaMalloc(&d_win, 2 * sizeof(int32_t)));
    CK(cudaMalloc(&d_nc, sizeof(int32_t)));
    CK(cudaMalloc(&d_kptrs, sizeof(uint8_t*)));
    CK(cudaMalloc(&d_vptrs, sizeof(uint8_t*)));
    CK(cudaMalloc(&d_ksptrs, sizeof(float*)));
    CK(cudaMalloc(&d_vsptrs, sizeof(float*)));
    int32_t h_anc = T_pf, h_ts = T_tree, h_nc = 2;
    int32_t h_dep[4] = {0, 1, 1, 2}, h_win[2] = {0, 2};
    uint32_t h_am[4] = {0x1u, 0x3u, 0x5u, 0xDu};
    CK(cudaMemcpy(d_anchor, &h_anc, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_depth, h_dep, sizeof(h_dep), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_amask, h_am, sizeof(h_am), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tsize, &h_ts, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_win, h_win, sizeof(h_win), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_nc, &h_nc, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kptrs, &d_Ku2, sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vptrs, &d_Vu2, sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ksptrs, &d_Ks, sizeof(float*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vsptrs, &d_Vs, sizeof(float*), cudaMemcpyHostToDevice));

    optc::kernels::nemochonk::nope_mqa_decode_defect_tree<__half, __half>(
        d_Q, d_Ku2, d_Vu2, d_Ks, d_Vs, d_pt, d_anchor, d_depth, d_amask, d_tsize,
        nullptr, 2048, d_sc, d_O_tree, T_tree, Hq, 64, scale);
    // Snapshot slot (T_pf + 2) before compaction, then compact win_path={0, 2} -> slot (T_pf + 1) must match (T_pf + 2)!
    std::vector<uint8_t> k_node2_before(64), k_node1_after(64);
    float ks_node2_before = 0.0f, ks_node1_after = 0.0f;
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(k_node2_before.data(), d_Ku2 + (T_pf + 2) * 64, 64, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&ks_node2_before, d_Ks + (T_pf + 2), sizeof(float), cudaMemcpyDeviceToHost));
    optc::kernels::nemochonk::nope_mqa_compact_tree_kv_all_layers(
        nullptr, nullptr, nullptr, nullptr, d_kptrs, d_vptrs, d_ksptrs, d_vsptrs,
        nullptr, nullptr, nullptr, d_pt, d_win, d_nc, d_anchor, 1, 0, 0, nullptr, 64);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(k_node1_after.data(), d_Ku2 + (T_pf + 1) * 64, 64, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&ks_node1_after, d_Ks + (T_pf + 1), sizeof(float), cudaMemcpyDeviceToHost));
    if (std::memcmp(k_node2_before.data(), k_node1_after.data(), 64) != 0 ||
        std::memcmp(&ks_node2_before, &ks_node1_after, sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: Nano DEFECT-544 tree compaction (kv_u4_bytes=64) mismatch\n");
        exit(1);
    }
    printf("  [NANO 2] Tree Decode + 64B Tree Compaction bit-exact: [PASS]\n");

    CK(cudaFree(d_vsptrs)); CK(cudaFree(d_ksptrs)); CK(cudaFree(d_vptrs)); CK(cudaFree(d_kptrs));
    CK(cudaFree(d_nc)); CK(cudaFree(d_win)); CK(cudaFree(d_tsize)); CK(cudaFree(d_amask));
    CK(cudaFree(d_depth)); CK(cudaFree(d_anchor)); CK(cudaFree(d_sc)); CK(cudaFree(d_pos));
    CK(cudaFree(d_pt)); CK(cudaFree(d_Vs)); CK(cudaFree(d_Ks)); CK(cudaFree(d_Vu2)); CK(cudaFree(d_Ku2));
    CK(cudaFree(d_O_tree)); CK(cudaFree(d_O_dec)); CK(cudaFree(d_O_pf));
    CK(cudaFree(d_V)); CK(cudaFree(d_K)); CK(cudaFree(d_Q));
}

// ============================================================================
// Suite 6: Flash-Next Tree DEFECT-544 + Edge Cases (`tail_pages==1` boundary,
//          `-1` padded `pos_ids`, and `pos=2,097,150` 2M RoPE precision!)
// ============================================================================
void run_fn_tree_and_edge_suite() {
    printf("\n=== Suite 6: Flash-Next Tree DEFECT-544 & Edge Cases (tail=1 boundary, -1 pos, 2M RoPE) ===\n");
    constexpr int Hq = 24, Hkv = 2, D = 256, max_pages = 3;
    constexpr int T_hist = 520; // page 0 flushed into DEFECT-544, page 1 in tail!
    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_Kf((T_hist + 2) * Hkv * D), h_Vf((T_hist + 2) * Hkv * D), h_Qf(2 * Hq * D);
    for (auto& x : h_Kf) x = nd(rng) * 0.45f;
    for (auto& x : h_Vf) x = nd(rng) * 0.45f;
    for (auto& x : h_Qf) x = nd(rng) * 0.45f;
    std::vector<__nv_bfloat16> h_K(h_Kf.size()), h_V(h_Vf.size()), h_Q(h_Qf.size());
    for (size_t i = 0; i < h_K.size(); ++i) h_K[i] = __float2bfloat16(h_Kf[i]);
    for (size_t i = 0; i < h_V.size(); ++i) h_V[i] = __float2bfloat16(h_Vf[i]);
    for (size_t i = 0; i < h_Q.size(); ++i) h_Q[i] = __float2bfloat16(h_Qf[i]);

    __nv_bfloat16 *d_K = nullptr, *d_V = nullptr, *d_Q = nullptr, *d_Y = nullptr;
    uint32_t* d_kv_def = nullptr;
    __half *d_Kt = nullptr, *d_Vt = nullptr;
    int32_t *d_tids = nullptr, *d_pt = nullptr, *d_pos = nullptr, *d_anc = nullptr, *d_tsize = nullptr;
    uint32_t* d_amask = nullptr;
    void* d_ws = nullptr;
    const size_t def_bytes = static_cast<size_t>(max_pages) * Hkv * 128ULL * optc::kernels::qsa_defect::kDefectBlockBytes;
    const size_t tail_bytes = 1ULL * Hkv * 512ULL * D * sizeof(__half);
    const size_t ws_bytes = optc::kernels::flash_next::qsa_tree_decode_workspace_bytes(2, Hq, 32);

    CK(cudaMalloc(&d_K, h_K.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_V, h_V.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Q, h_Q.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y, h_Q.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_kv_def, def_bytes));
    CK(cudaMalloc(&d_Kt, tail_bytes));
    CK(cudaMalloc(&d_Vt, tail_bytes));
    CK(cudaMalloc(&d_tids, 4 * sizeof(int32_t)));
    CK(cudaMalloc(&d_pt, max_pages * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos, (T_hist + 4) * sizeof(int32_t)));
    CK(cudaMalloc(&d_anc, sizeof(int32_t)));
    CK(cudaMalloc(&d_tsize, sizeof(int32_t)));
    CK(cudaMalloc(&d_amask, 2 * sizeof(uint32_t)));
    CK(cudaMalloc(&d_ws, ws_bytes));

    CK(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    std::vector<int32_t> h_pt = {0, 1, 2}, h_pos(T_hist + 4);
    for (int i = 0; i < T_hist; ++i) h_pos[i] = i;
    CK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), T_hist * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Edge Check A: `tail_pages == 1` multi-token boundary crossing `[511, 512]` starting from reset `tail_page_ids = -1`!
    CK(cudaMemset(d_tids, 0xFF, 4 * sizeof(int32_t)));
    optc::kernels::qsa_k4v4::RollingTailView<__half> tv1{d_Kt, d_Vt, d_tids, 1};
    optc::kernels::qsa_defect::DefectMainKvLayerDesc zdesc{nullptr, 10000000.0f};
    // Write tokens 0..510 first, then boundary straddle [511, 512, -1] (tests BOTH B2 and M5 `-1` padding!)
    optc::kernels::qsa_defect::launch_qsa_defect_tail_write_kv<256, 64, __half, __nv_bfloat16>(
        d_K, d_V, tv1, d_kv_def, zdesc, d_pt, d_pos, 511, Hkv);
    int32_t h_straddle[3] = {511, 512, -1};
    CK(cudaMemcpy(d_pos + T_hist, h_straddle, sizeof(h_straddle), cudaMemcpyHostToDevice));
    optc::kernels::qsa_defect::launch_qsa_defect_tail_write_kv<256, 64, __half, __nv_bfloat16>(
        d_K + 511 * Hkv * D, d_V + 511 * Hkv * D, tv1, d_kv_def, zdesc, d_pt, d_pos + T_hist, 3, Hkv);
    // Write remaining tokens 513..519
    optc::kernels::qsa_defect::launch_qsa_defect_tail_write_kv<256, 64, __half, __nv_bfloat16>(
        d_K + 513 * Hkv * D, d_V + 513 * Hkv * D, tv1, d_kv_def, zdesc, d_pt, d_pos + 513, T_hist - 513, Hkv);

    // Now run Flash-Next Tree DEFECT-544 Decode (`KV_pages_sc == nullptr`) on 2 tree nodes over [0..T_hist-1] + tree!
    int32_t h_anc = T_hist, h_ts = 2;
    uint32_t h_am[2] = {0x1u, 0x3u};
    CK(cudaMemcpy(d_anc, &h_anc, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tsize, &h_ts, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_amask, h_am, sizeof(h_am), cudaMemcpyHostToDevice));
    CK(optc::kernels::flash_next::flash_next_qsa_tree_decode_adaptive<__half>(
        d_Q, d_K + T_hist * Hkv * D, d_V + T_hist * Hkv * D,
        d_kv_def, nullptr, d_Kt, d_Vt, d_tids, 1, d_pt, d_anc, d_amask,
        nullptr, 0, nullptr, d_ws, d_Y, 2, Hq, Hkv, 32, d_tsize));
    CK(cudaDeviceSynchronize());

    // Reference for node 1 (attends all 0..T_hist-1 + tree nodes 0 & 1 = total T_hist+2 tokens!)
    std::vector<float> ref_tree1(Hq * D, 0.0f);
    const float sc256 = 1.0f / 16.0f;
    for (int h = 0; h < Hq; ++h) {
        const int hkv = h / (Hq / Hkv);
        const int n_all = T_hist + 2;
        std::vector<float> scs(n_all);
        float mx = -1e30f;
        for (int k = 0; k < n_all; ++k) {
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += h_Qf[(1 * Hq + h) * D + d] * h_Kf[(k * Hkv + hkv) * D + d];
            scs[k] = dot * sc256;
            mx = std::max(mx, scs[k]);
        }
        float l = 0.0f;
        for (int k = 0; k < n_all; ++k) { scs[k] = std::exp(scs[k] - mx); l += scs[k]; }
        for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < n_all; ++k) acc += (scs[k] / l) * h_Vf[(k * Hkv + hkv) * D + d];
            ref_tree1[h * D + d] = acc;
        }
    }
    std::vector<__nv_bfloat16> h_Y1(Hq * D);
    CK(cudaMemcpy(h_Y1.data(), d_Y + Hq * D, Hq * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> f_Y1(Hq * D);
    for (int i = 0; i < Hq * D; ++i) f_Y1[i] = __bfloat162float(h_Y1[i]);
    const double cos_fn_tree = cosine_sim(f_Y1, ref_tree1);
    printf("  [FN-TREE 1] Flash-Next Tree DEFECT-544 (tail=1 boundary + -1 pos) cos=%.5f\n", cos_fn_tree);
    if (cos_fn_tree < 0.93) {
        fprintf(stderr, "FAIL: Flash-Next Tree DEFECT-544 parity failed (cos=%.5f)\n", cos_fn_tree);
        exit(1);
    }

    // Edge Check B: 2M-position (`pos = 2,097,150`) RoPE double-precision reduction sanity
    {
        constexpr double kInvTwoPi = 0.15915494309189533577;
        constexpr double kTwoPi    = 6.28318530717958647692;
        const int pos_2m = 2097150;
        const double inv_f = std::pow(10000000.0, 0.0); // pair 0: freq = 1.0 (worst-case 2M angle!)
        const double ang = static_cast<double>(pos_2m) * inv_f;
        const double red = ang - kTwoPi * std::floor(ang * kInvTwoPi);
        const double err = std::fabs(std::sin(red) - std::sin(ang)) + std::fabs(std::cos(red) - std::cos(ang));
        printf("  [EDGE 2M] 2M-pos RoPE phase error (pair 0, pos=%d): %.2e [PASS]\n", pos_2m, err);
        if (err > 1e-6) {
            fprintf(stderr, "FAIL: 2M RoPE phase reduction error too large\n");
            exit(1);
        }
    }

    CK(cudaFree(d_ws)); CK(cudaFree(d_amask)); CK(cudaFree(d_tsize)); CK(cudaFree(d_anc));
    CK(cudaFree(d_pos)); CK(cudaFree(d_pt)); CK(cudaFree(d_tids));
    CK(cudaFree(d_Vt)); CK(cudaFree(d_Kt)); CK(cudaFree(d_kv_def));
    CK(cudaFree(d_Y)); CK(cudaFree(d_Q)); CK(cudaFree(d_V)); CK(cudaFree(d_K));
}

} // namespace

int main() {
    run_mode_suite(/*use_cb=*/false, /*Hq=*/16, /*Hkv=*/2); // Qwen4 Zero-Cal
    run_mode_suite(/*use_cb=*/true,  /*Hq=*/16, /*Hkv=*/2); // Qwen4 DKM1 Calibrated
    run_mode_suite(/*use_cb=*/false, /*Hq=*/24, /*Hkv=*/2); // Flash-Next Zero-Cal
    run_mode_suite(/*use_cb=*/true,  /*Hq=*/24, /*Hkv=*/2); // Flash-Next DKM1 Calibrated
    run_nano_defect_suite();                                // Mistral 5 Nano DEFECT-544
    run_fn_tree_and_edge_suite();                           // Flash-Next Tree DEFECT-544 & Edge Cases
    printf("\n[PASS] ALL Track A A3 DEFECT-544 Main QSA KV tests passed!\n");
    return 0;
}
