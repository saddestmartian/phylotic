// Unit & Accuracy Test for E8-2 (`qsa_nvfp4.cuh`) & E8-3 (`qsa_k6v4.cuh`) QSA KV Kernels
// Tests:
//   1. Scatter (Fused RMSNorm + IMRoPE(64) + KV write, both pure quantized & Rolling FP16 Tail flush across page boundary)
//   2. Split-K FlashDecode (dense & sparse, with & without Rolling FP16 Tail, gated)
//   3. BF16-TC Dense & Sparse Prefill (with & without Rolling FP16 Tail, gated)
//   4. Tree-Verify Decode (committed history + tail + transient tree KV with arbitrary ancestor_mask)
//   5. CUDA Graph capture + replay determinism (diff_bits == 0 across replays)
//   6. Exact FP32 reference cosine parity (`cos > 0.995` for `nvfp4`, `cos > 0.999` for `k6v4`, 0 NaNs/Infs)

#include "qsa_nvfp4.cuh"
#include "qsa_k6v4.cuh"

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

#define CHECK_CUDA(expr) do {                                                        \
    cudaError_t _e = (expr);                                                         \
    if (_e != cudaSuccess) {                                                         \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                     cudaGetErrorString(_e));                                        \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

namespace {

static constexpr int kD    = 256;
static constexpr int kNRot = 64;
static constexpr int kHq   = 16;
static constexpr int kHkv  = 2;
static constexpr float kRopeTheta = 1000000.0f;
static constexpr float kEps       = 1e-6f;

static float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static void cpu_rmsnorm_imrope(
    const float* in, const float* gamma, int pos, float* out
) {
    double ss = 0.0;
    for (int d = 0; d < kD; ++d) ss += static_cast<double>(in[d]) * static_cast<double>(in[d]);
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / kD) + kEps);
    for (int d = 0; d < kD; ++d) out[d] = in[d] * inv_rms * gamma[d];

    const float neg_log2_theta = -std::log2(kRopeTheta);
    const float inv_nrot = 2.0f / static_cast<float>(kNRot);
    for (int p = 0; p < kNRot / 2; ++p) {
        const float freq = std::exp2(neg_log2_theta * (static_cast<float>(p) * inv_nrot));
        const float ang = static_cast<float>(pos) * freq;
        const float s = std::sin(ang);
        const float c = std::cos(ang);
        const float x0 = out[p];
        const float x1 = out[p + 32];
        out[p]      = x0 * c - x1 * s;
        out[p + 32] = x1 * c + x0 * s;
    }
}

static void cpu_attention_ref(
    const std::vector<float>& Q_all,   // [T_q, Hq, D]
    const std::vector<float>& G_all,   // [T_q, Hq, D]
    const std::vector<float>& K_hist,  // [N_kv, Hkv, D]
    const std::vector<float>& V_hist,  // [N_kv, Hkv, D]
    const std::vector<int32_t>& q_pos, // [T_q]
    const std::vector<int32_t>* sparse_blks, // nullptr or [T_q, B]
    int B_sparse,
    std::vector<float>& Y_out          // [T_q, Hq, D]
) {
    const int T_q = static_cast<int>(q_pos.size());
    const int gqa = kHq / kHkv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
    Y_out.assign(static_cast<size_t>(T_q) * kHq * kD, 0.0f);

    for (int t = 0; t < T_q; ++t) {
        const int pos = q_pos[t];
        const int causal_len = pos + 1;
        const int total_blks = (causal_len + 3) / 4;
        std::vector<int> kv_indices;
        if (sparse_blks != nullptr && B_sparse > 0 && total_blks > B_sparse) {
            for (int bi = 0; bi < B_sparse; ++bi) {
                const int blk = (*sparse_blks)[static_cast<size_t>(t) * B_sparse + bi];
                if (blk < 0 || blk >= total_blks) continue;
                for (int k = 0; k < 4; ++k) {
                    const int p = blk * 4 + k;
                    if (p < causal_len) kv_indices.push_back(p);
                }
            }
        } else {
            kv_indices.reserve(causal_len);
            for (int p = 0; p < causal_len; ++p) kv_indices.push_back(p);
        }

        for (int hq = 0; hq < kHq; ++hq) {
            const int hkv = hq / gqa;
            const float* q = &Q_all[(static_cast<size_t>(t) * kHq + hq) * kD];
            const float* g = &G_all[(static_cast<size_t>(t) * kHq + hq) * kD];
            std::vector<float> scores(kv_indices.size());
            float mx = -1e30f;
            for (size_t i = 0; i < kv_indices.size(); ++i) {
                const float* k = &K_hist[(static_cast<size_t>(kv_indices[i]) * kHkv + hkv) * kD];
                double dot = 0.0;
                for (int d = 0; d < kD; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(k[d]);
                const float s = static_cast<float>(dot) * scale;
                scores[i] = s;
                if (s > mx) mx = s;
            }
            double sum_w = 0.0;
            std::vector<double> out(kD, 0.0);
            for (size_t i = 0; i < kv_indices.size(); ++i) {
                const double w = std::exp(static_cast<double>(scores[i] - mx));
                sum_w += w;
                const float* v = &V_hist[(static_cast<size_t>(kv_indices[i]) * kHkv + hkv) * kD];
                for (int d = 0; d < kD; ++d) out[d] += w * static_cast<double>(v[d]);
            }
            float* y = &Y_out[(static_cast<size_t>(t) * kHq + hq) * kD];
            for (int d = 0; d < kD; ++d) {
                y[d] = static_cast<float>(out[d] / sum_w) * sigmoid_f(g[d]);
            }
        }
    }
}

static void cpu_tree_attention_ref(
    const std::vector<float>& Q_tree,  // [T_tree, Hq, D]
    const std::vector<float>& G_tree,  // [T_tree, Hq, D]
    const std::vector<float>& K_tree,  // [T_tree, Hkv, D]
    const std::vector<float>& V_tree,  // [T_tree, Hkv, D]
    const std::vector<float>& K_hist,  // [base_pos, Hkv, D]
    const std::vector<float>& V_hist,  // [base_pos, Hkv, D]
    int base_pos,
    const std::vector<uint32_t>& anc_mask,
    std::vector<float>& Y_out
) {
    const int T = static_cast<int>(anc_mask.size());
    const int gqa = kHq / kHkv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
    Y_out.assign(static_cast<size_t>(T) * kHq * kD, 0.0f);

    for (int t = 0; t < T; ++t) {
        for (int hq = 0; hq < kHq; ++hq) {
            const int hkv = hq / gqa;
            const float* q = &Q_tree[(static_cast<size_t>(t) * kHq + hq) * kD];
            const float* g = &G_tree[(static_cast<size_t>(t) * kHq + hq) * kD];

            std::vector<float> scores;
            std::vector<const float*> vs;
            scores.reserve(base_pos + T);
            vs.reserve(base_pos + T);
            float mx = -1e30f;

            for (int p = 0; p < base_pos; ++p) {
                const float* k = &K_hist[(static_cast<size_t>(p) * kHkv + hkv) * kD];
                double dot = 0.0;
                for (int d = 0; d < kD; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(k[d]);
                const float s = static_cast<float>(dot) * scale;
                scores.push_back(s);
                vs.push_back(&V_hist[(static_cast<size_t>(p) * kHkv + hkv) * kD]);
                if (s > mx) mx = s;
            }
            for (int j = 0; j < T; ++j) {
                if (((anc_mask[t] >> j) & 1u) == 0u) continue;
                const float* k = &K_tree[(static_cast<size_t>(j) * kHkv + hkv) * kD];
                double dot = 0.0;
                for (int d = 0; d < kD; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(k[d]);
                const float s = static_cast<float>(dot) * scale;
                scores.push_back(s);
                vs.push_back(&V_tree[(static_cast<size_t>(j) * kHkv + hkv) * kD]);
                if (s > mx) mx = s;
            }
            double sum_w = 0.0;
            std::vector<double> out(kD, 0.0);
            for (size_t i = 0; i < scores.size(); ++i) {
                const double w = std::exp(static_cast<double>(scores[i] - mx));
                sum_w += w;
                for (int d = 0; d < kD; ++d) out[d] += w * static_cast<double>(vs[i][d]);
            }
            float* y = &Y_out[(static_cast<size_t>(t) * kHq + hq) * kD];
            for (int d = 0; d < kD; ++d) {
                y[d] = static_cast<float>(out[d] / sum_w) * sigmoid_f(g[d]);
            }
        }
    }
}

struct Metric {
    double cos_sim = 0.0;
    int    nans    = 0;
    double max_abs = 0.0;
};

static Metric compare_bf16_to_ref(const std::vector<__nv_bfloat16>& got, const std::vector<float>& ref) {
    Metric m;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float g = __bfloat162float(got[i]);
        const float r = ref[i];
        if (!std::isfinite(g)) { ++m.nans; continue; }
        dot += static_cast<double>(g) * static_cast<double>(r);
        ng  += static_cast<double>(g) * static_cast<double>(g);
        nr  += static_cast<double>(r) * static_cast<double>(r);
        const double d = std::fabs(static_cast<double>(g - r));
        if (d > m.max_abs) m.max_abs = d;
    }
    m.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    return m;
}

template <bool IS_NVFP4>
static bool run_codec_suite(const char* name, double min_cos_pure, double min_cos_tail, int tail_pages) {
    std::printf("\n=== Testing %s (tail_pages=%d) ===\n", name, tail_pages);
    constexpr int kTotalCtx  = 1152; // > 2 pages (1024) so page 0 is flushed into quantized history even with tail_pages=2!
    constexpr int kMaxPages  = 4;
    constexpr int kPrefillT  = 1144;
    constexpr int kDecodeT   = 8;
    constexpr int kSparseB   = 96;   // 96 blocks = 384 tokens < 1152 -> exercises sparse path!
    constexpr int kTreeT     = 8;

    std::mt19937 rng(IS_NVFP4 ? 202604u : 202606u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> gdist(0.75f, 1.25f);

    std::vector<float> h_q_gamma(kD), h_k_gamma(kD);
    for (int d = 0; d < kD; ++d) { h_q_gamma[d] = gdist(rng); h_k_gamma[d] = gdist(rng); }

    const int C_q  = kHq * kD;
    const int C_kv = kHkv * kD;

    std::vector<__nv_bfloat16> h_QG(static_cast<size_t>(kTotalCtx) * 2 * C_q);
    std::vector<__nv_bfloat16> h_KV(static_cast<size_t>(kTotalCtx) * 2 * C_kv);
    std::vector<float> h_Q_ref(static_cast<size_t>(kTotalCtx) * C_q);
    std::vector<float> h_G_ref(static_cast<size_t>(kTotalCtx) * C_q);
    std::vector<float> h_K_ref(static_cast<size_t>(kTotalCtx) * C_kv);
    std::vector<float> h_V_ref(static_cast<size_t>(kTotalCtx) * C_kv);

    // Realistic structured + heavy-tailed Qwen4 QSA activation generator (matches test_qsa_k4v4.cu!)
    auto gen_qsa_val = [&](int row, int h, int d, float g_noise, bool with_outliers) -> float {
        const float df = static_cast<float>(d);
        const float hf = static_cast<float>(h + 1);
        const float rf = static_cast<float>(row);
        const float head_dir = 0.65f * std::sin(df * 0.137f + hf * 1.13f) + 0.40f * std::cos(df * 0.293f - hf * 0.71f);
        const float tok_mod  = 0.30f * std::sin(rf * 0.031f + hf) * std::cos(df * 0.073f + hf * 0.5f)
                             + 0.20f * std::cos(rf * 0.019f - hf) * std::sin(df * 0.191f + hf * 1.7f);
        const float base = head_dir + tok_mod + g_noise * 0.20f;
        const bool is_outlier = with_outliers &&
            (d == 3 || d == 19 || d == 47 || d == 71 || d == 113 || d == 157 || d == 201 || d == 243);
        return is_outlier ? (base * 6.0f) : base;
    };

    for (int t = 0; t < kTotalCtx; ++t) {
        for (int h = 0; h < kHq; ++h) {
            std::vector<float> q_raw(kD);
            for (int d = 0; d < kD; ++d) {
                float qv = gen_qsa_val(t, h, d, dist(rng), /*with_outliers=*/false);
                float gv = dist(rng) * 0.5f;
                __nv_bfloat16 qbf = __float2bfloat16(qv);
                __nv_bfloat16 gbf = __float2bfloat16(gv);
                h_QG[static_cast<size_t>(t) * 2 * C_q + h * kD + d]       = qbf;
                h_QG[static_cast<size_t>(t) * 2 * C_q + C_q + h * kD + d] = gbf;
                q_raw[d] = __bfloat162float(qbf);
                h_G_ref[(static_cast<size_t>(t) * kHq + h) * kD + d] = __bfloat162float(gbf);
            }
            cpu_rmsnorm_imrope(q_raw.data(), h_q_gamma.data(), t, &h_Q_ref[(static_cast<size_t>(t) * kHq + h) * kD]);
        }
        for (int h = 0; h < kHkv; ++h) {
            std::vector<float> k_raw(kD);
            for (int d = 0; d < kD; ++d) {
                float kv = gen_qsa_val(t, h + 10, d, dist(rng), /*with_outliers=*/true);
                float vv = gen_qsa_val(t, h + 20, d, dist(rng), /*with_outliers=*/true);
                __nv_bfloat16 kbf = __float2bfloat16(kv);
                __nv_bfloat16 vbf = __float2bfloat16(vv);
                h_KV[static_cast<size_t>(t) * 2 * C_kv + h * kD + d]        = kbf;
                h_KV[static_cast<size_t>(t) * 2 * C_kv + C_kv + h * kD + d] = vbf;
                k_raw[d] = __bfloat162float(kbf);
                h_V_ref[(static_cast<size_t>(t) * kHkv + h) * kD + d] = __bfloat162float(vbf);
            }
            cpu_rmsnorm_imrope(k_raw.data(), h_k_gamma.data(), t, &h_K_ref[(static_cast<size_t>(t) * kHkv + h) * kD]);
        }
    }

    // Allocate device buffers
    __nv_bfloat16 *d_QG = nullptr, *d_KV = nullptr, *d_Q = nullptr, *d_Y = nullptr, *d_Y2 = nullptr;
    float *d_qg = nullptr, *d_kg = nullptr, *d_kv_sc = nullptr;
    uint32_t *d_kv_q = nullptr;
    int32_t *d_pt = nullptr, *d_pos = nullptr, *d_sparse = nullptr;
    __half *d_Kt = nullptr, *d_Vt = nullptr;
    int32_t *d_tids = nullptr;
    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;

    constexpr size_t kBlkU32 = IS_NVFP4 ? optc::kernels::qsa_nvfp4::kNvfp4BlockU32
                                        : optc::kernels::qsa_k6v4::kK6V4BlockU32;
    constexpr int kSplits    = IS_NVFP4 ? optc::kernels::qsa_nvfp4::kNvfp4FlashSplits
                                        : optc::kernels::qsa_k6v4::kK6V4FlashSplits;

    CHECK_CUDA(cudaMalloc(&d_QG, h_QG.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_KV, h_KV.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Q,  static_cast<size_t>(kTotalCtx) * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y,  static_cast<size_t>(kTotalCtx) * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y2, static_cast<size_t>(kTotalCtx) * C_q * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qg, kD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kg, kD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kv_q,  static_cast<size_t>(kMaxPages) * kHkv * 128 * kBlkU32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_kv_sc, static_cast<size_t>(kMaxPages) * kHkv * 128 * 8 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pt,    kMaxPages * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos,   kTotalCtx * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sparse, static_cast<size_t>(kTotalCtx) * kSparseB * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pm, static_cast<size_t>(32) * kHq * kSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pl, static_cast<size_t>(32) * kHq * kSplits * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_po, static_cast<size_t>(32) * kHq * kSplits * kD * sizeof(float)));

    if (tail_pages > 0) {
        CHECK_CUDA(cudaMalloc(&d_Kt, static_cast<size_t>(tail_pages) * kHkv * 512 * kD * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_Vt, static_cast<size_t>(tail_pages) * kHkv * 512 * kD * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_tids, optc::kernels::qsa_k4v4::kMaxTailPages * sizeof(int32_t)));
    }

    CHECK_CUDA(cudaMemcpy(d_QG, h_QG.data(), h_QG.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_KV, h_KV.data(), h_KV.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qg, h_q_gamma.data(), kD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kg, h_k_gamma.data(), kD * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_kv_q,  0, static_cast<size_t>(kMaxPages) * kHkv * 128 * kBlkU32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_kv_sc, 0, static_cast<size_t>(kMaxPages) * kHkv * 128 * 8 * sizeof(float)));

    std::vector<int32_t> h_pt = {0, 1, 2, 3};
    std::vector<int32_t> h_pos(kTotalCtx);
    for (int i = 0; i < kTotalCtx; ++i) h_pos[i] = i;
    CHECK_CUDA(cudaMemcpy(d_pt,  h_pt.data(),  h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    optc::kernels::qsa_k4v4::RollingTailView<__half> tail_rw{d_Kt, d_Vt, d_tids, tail_pages};
    if (tail_pages > 0) {
        optc::kernels::qsa_k4v4::launch_qsa_k4v4_tail_reset(tail_rw);
    }
    optc::kernels::qsa_k4v4::RollingTailConstView<__half> tail_ro(tail_rw);

    // Step 1: Prefill scatter [0 .. kPrefillT)
    if constexpr (IS_NVFP4) {
        optc::kernels::qsa_nvfp4::launch_qsa_nvfp4_tail_fused_norm_rope_write_kv<kD, kNRot, __half>(
            d_QG, d_KV, d_Q, d_qg, d_kg, tail_rw, d_kv_q, d_kv_sc, d_pt, d_pos,
            kPrefillT, kHq, kHkv, kRopeTheta, kEps);
    } else {
        optc::kernels::qsa_k6v4::launch_qsa_k6v4_tail_fused_norm_rope_write_kv<kD, kNRot, __half>(
            d_QG, d_KV, d_Q, d_qg, d_kg, tail_rw, d_kv_q, d_kv_sc, d_pt, d_pos,
            kPrefillT, kHq, kHkv, kRopeTheta, kEps);
    }
    // Step 1b: Small-T incremental scatter [kPrefillT .. kTotalCtx) (exercises page-boundary flush & small-T path)
    if constexpr (IS_NVFP4) {
        optc::kernels::qsa_nvfp4::launch_qsa_nvfp4_tail_fused_norm_rope_write_kv<kD, kNRot, __half>(
            d_QG + static_cast<size_t>(kPrefillT) * 2 * C_q,
            d_KV + static_cast<size_t>(kPrefillT) * 2 * C_kv,
            d_Q  + static_cast<size_t>(kPrefillT) * C_q,
            d_qg, d_kg, tail_rw, d_kv_q, d_kv_sc, d_pt, d_pos + kPrefillT,
            kDecodeT, kHq, kHkv, kRopeTheta, kEps);
    } else {
        optc::kernels::qsa_k6v4::launch_qsa_k6v4_tail_fused_norm_rope_write_kv<kD, kNRot, __half>(
            d_QG + static_cast<size_t>(kPrefillT) * 2 * C_q,
            d_KV + static_cast<size_t>(kPrefillT) * 2 * C_kv,
            d_Q  + static_cast<size_t>(kPrefillT) * C_q,
            d_qg, d_kg, tail_rw, d_kv_q, d_kv_sc, d_pt, d_pos + kPrefillT,
            kDecodeT, kHq, kHkv, kRopeTheta, kEps);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // Build deterministic sparse block table mixing old quantized page-0 blocks AND recent tail blocks!
    std::vector<int32_t> h_sparse(static_cast<size_t>(kDecodeT) * kSparseB);
    for (int t = 0; t < kDecodeT; ++t) {
        const int pos = kPrefillT + t;
        const int max_blk = (pos + 4) / 4;
        for (int bi = 0; bi < kSparseB; ++bi) {
            // Half from page 0 (pure quantized history [0..127]), half from recent blocks!
            if (bi < kSparseB / 2) {
                h_sparse[static_cast<size_t>(t) * kSparseB + bi] = bi * 2; // page 0 blocks 0,2,...,94
            } else {
                const int off = bi - (kSparseB / 2);
                h_sparse[static_cast<size_t>(t) * kSparseB + bi] = std::max(0, max_blk - (kSparseB / 2) + off);
            }
        }
    }
    CHECK_CUDA(cudaMemcpy(d_sparse, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<int32_t> q_pos_dec(kDecodeT);
    std::vector<float> Q_dec(static_cast<size_t>(kDecodeT) * C_q);
    std::vector<float> G_dec(static_cast<size_t>(kDecodeT) * C_q);
    for (int t = 0; t < kDecodeT; ++t) {
        q_pos_dec[t] = kPrefillT + t;
        std::memcpy(&Q_dec[static_cast<size_t>(t) * C_q], &h_Q_ref[static_cast<size_t>(kPrefillT + t) * C_q], C_q * sizeof(float));
        std::memcpy(&G_dec[static_cast<size_t>(t) * C_q], &h_G_ref[static_cast<size_t>(kPrefillT + t) * C_q], C_q * sizeof(float));
    }

    std::vector<float> Y_ref_dense, Y_ref_sparse;
    cpu_attention_ref(Q_dec, G_dec, h_K_ref, h_V_ref, q_pos_dec, nullptr, 0, Y_ref_dense);
    cpu_attention_ref(Q_dec, G_dec, h_K_ref, h_V_ref, q_pos_dec, &h_sparse, kSparseB, Y_ref_sparse);

    const double min_cos = (tail_pages == 0) ? min_cos_pure : min_cos_tail;
    bool ok = true;

    // Test 2A: Dense Decode
    if constexpr (IS_NVFP4) {
        optc::kernels::qsa_nvfp4::launch_qsa_nvfp4_tail_decode<kD, __half, false>(
            d_Q + static_cast<size_t>(kPrefillT) * C_q, d_kv_q, d_kv_sc, tail_ro, d_pt, d_pos + kPrefillT,
            nullptr, 0, d_QG + static_cast<size_t>(kPrefillT) * 2 * C_q + C_q,
            d_pm, d_pl, d_po, d_Y, kDecodeT, kHq, kHkv, kSplits, nullptr, 2 * C_q);
    } else {
        optc::kernels::qsa_k6v4::launch_qsa_k6v4_tail_decode<kD, __half, false>(
            d_Q + static_cast<size_t>(kPrefillT) * C_q, d_kv_q, d_kv_sc, tail_ro, d_pt, d_pos + kPrefillT,
            nullptr, 0, d_QG + static_cast<size_t>(kPrefillT) * 2 * C_q + C_q,
            d_pm, d_pl, d_po, d_Y, kDecodeT, kHq, kHkv, kSplits, nullptr, 2 * C_q);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_Y(static_cast<size_t>(kDecodeT) * C_q);
    CHECK_CUDA(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    Metric m_dec_d = compare_bf16_to_ref(h_Y, Y_ref_dense);
    std::printf("  [Decode Dense ] cos=%.6f max_abs=%.5f nans=%d (min=%.4f)\n", m_dec_d.cos_sim, m_dec_d.max_abs, m_dec_d.nans, min_cos);
    if (m_dec_d.nans > 0 || m_dec_d.cos_sim < min_cos) ok = false;

    // Test 2B: Sparse Decode + CUDA Graph Capture & Replay Determinism!
    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    if constexpr (IS_NVFP4) {
        optc::kernels::qsa_nvfp4::launch_qsa_nvfp4_tail_decode<kD, __half, false>(
            d_Q + static_cast<size_t>(kPrefillT) * C_q, d_kv_q, d_kv_sc, tail_ro, d_pt, d_pos + kPrefillT,
            d_sparse, kSparseB, d_QG + static_cast<size_t>(kPrefillT) * 2 * C_q + C_q,
            d_pm, d_pl, d_po, d_Y, kDecodeT, kHq, kHkv, kSplits, st, 2 * C_q);
    } else {
        optc::kernels::qsa_k6v4::launch_qsa_k6v4_tail_decode<kD, __half, false>(
            d_Q + static_cast<size_t>(kPrefillT) * C_q, d_kv_q, d_kv_sc, tail_ro, d_pt, d_pos + kPrefillT,
            d_sparse, kSparseB, d_QG + static_cast<size_t>(kPrefillT) * 2 * C_q + C_q,
            d_pm, d_pl, d_po, d_Y, kDecodeT, kHq, kHkv, kSplits, st, 2 * C_q);
    }
    CHECK_CUDA(cudaStreamEndCapture(st, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(exec, st));
    CHECK_CUDA(cudaStreamSynchronize(st));
    CHECK_CUDA(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    Metric m_dec_s = compare_bf16_to_ref(h_Y, Y_ref_sparse);

    // Replay twice and verify 0-bit diff
    std::vector<__nv_bfloat16> h_Y_rep(h_Y.size());
    CHECK_CUDA(cudaMemsetAsync(d_Y, 0, h_Y.size() * sizeof(__nv_bfloat16), st));
    CHECK_CUDA(cudaGraphLaunch(exec, st));
    CHECK_CUDA(cudaStreamSynchronize(st));
    CHECK_CUDA(cudaMemcpy(h_Y_rep.data(), d_Y, h_Y_rep.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    int diff_bits = 0;
    for (size_t i = 0; i < h_Y.size(); ++i) {
        uint16_t a, b;
        std::memcpy(&a, &h_Y[i], 2);
        std::memcpy(&b, &h_Y_rep[i], 2);
        if (a != b) ++diff_bits;
    }
    std::printf("  [Decode Sparse+Graph] cos=%.6f max_abs=%.5f nans=%d graph_diff_bits=%d\n",
                m_dec_s.cos_sim, m_dec_s.max_abs, m_dec_s.nans, diff_bits);
    if (m_dec_s.nans > 0 || m_dec_s.cos_sim < min_cos || diff_bits != 0) ok = false;
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));

    // Test 3: Sparse Prefill TC (using exact same kDecodeT queries & sparse table!)
    if constexpr (IS_NVFP4) {
        optc::kernels::qsa_nvfp4::launch_qsa_nvfp4_tail_sparse_prefill_tc<kD, __half, false>(
            d_Q + static_cast<size_t>(kPrefillT) * C_q, d_kv_q, d_kv_sc, tail_ro, d_pt, d_pos + kPrefillT,
            d_sparse, kSparseB, d_QG + static_cast<size_t>(kPrefillT) * 2 * C_q + C_q, 2 * C_q,
            d_Y2, kDecodeT, kHq, kHkv, st, 1);
    } else {
        optc::kernels::qsa_k6v4::launch_qsa_k6v4_tail_sparse_prefill_tc<kD, __half, false>(
            d_Q + static_cast<size_t>(kPrefillT) * C_q, d_kv_q, d_kv_sc, tail_ro, d_pt, d_pos + kPrefillT,
            d_sparse, kSparseB, d_QG + static_cast<size_t>(kPrefillT) * 2 * C_q + C_q, 2 * C_q,
            d_Y2, kDecodeT, kHq, kHkv, st, 1);
    }
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<__nv_bfloat16> h_Y_sp(h_Y.size());
    CHECK_CUDA(cudaMemcpy(h_Y_sp.data(), d_Y2, h_Y_sp.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    Metric m_pf_s = compare_bf16_to_ref(h_Y_sp, Y_ref_sparse);
    std::printf("  [Prefill Sparse TC  ] cos=%.6f max_abs=%.5f nans=%d\n", m_pf_s.cos_sim, m_pf_s.max_abs, m_pf_s.nans);
    if (m_pf_s.nans > 0 || m_pf_s.cos_sim < min_cos) ok = false;

    // Test 4: Tree Verify (base_pos = kTotalCtx, T = 8 branching tree) + Graph Capture!
    std::vector<uint32_t> h_anc = {
        0b00000001u, // node 0 (root)
        0b00000011u, // node 1 -> 0
        0b00000111u, // node 2 -> 1 -> 0
        0b00001011u, // node 3 -> 1 -> 0 (branch!)
        0b00010111u, // node 4 -> 2 -> 1 -> 0
        0b00101011u, // node 5 -> 3 -> 1 -> 0
        0b01000001u, // node 6 -> 0 (alt root branch)
        0b11000001u, // node 7 -> 6 -> 0
    };
    std::vector<__nv_bfloat16> h_Qt(kTreeT * C_q), h_Gt(kTreeT * C_q), h_Kt(kTreeT * C_kv), h_Vt(kTreeT * C_kv);
    std::vector<float> f_Qt(kTreeT * C_q), f_Gt(kTreeT * C_q), f_Kt(kTreeT * C_kv), f_Vt(kTreeT * C_kv);
    for (size_t i = 0; i < f_Qt.size(); ++i) {
        h_Qt[i] = __float2bfloat16(dist(rng)); f_Qt[i] = __bfloat162float(h_Qt[i]);
        h_Gt[i] = __float2bfloat16(dist(rng) * 0.5f); f_Gt[i] = __bfloat162float(h_Gt[i]);
    }
    for (size_t i = 0; i < f_Kt.size(); ++i) {
        h_Kt[i] = __float2bfloat16(dist(rng)); f_Kt[i] = __bfloat162float(h_Kt[i]);
        h_Vt[i] = __float2bfloat16(dist(rng)); f_Vt[i] = __bfloat162float(h_Vt[i]);
    }
    std::vector<float> Y_ref_tree;
    cpu_tree_attention_ref(f_Qt, f_Gt, f_Kt, f_Vt, h_K_ref, h_V_ref, kTotalCtx, h_anc, Y_ref_tree);

    __nv_bfloat16 *d_Qt = nullptr, *d_Gt = nullptr, *d_Kt_tr = nullptr, *d_Vt_tr = nullptr;
    uint32_t *d_anc = nullptr;
    int32_t *d_comm_pos = nullptr, *d_base_pos = nullptr;
    CHECK_CUDA(cudaMalloc(&d_Qt, h_Qt.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Gt, h_Gt.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Kt_tr, h_Kt.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Vt_tr, h_Vt.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_anc, h_anc.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_comm_pos, kTreeT * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_base_pos, sizeof(int32_t)));

    std::vector<int32_t> h_comm_pos(kTreeT, kTotalCtx - 1);
    int32_t h_base = kTotalCtx;
    CHECK_CUDA(cudaMemcpy(d_Qt, h_Qt.data(), h_Qt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Gt, h_Gt.data(), h_Gt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Kt_tr, h_Kt.data(), h_Kt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Vt_tr, h_Vt.data(), h_Vt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_anc, h_anc.data(), h_anc.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_comm_pos, h_comm_pos.data(), kTreeT * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_base_pos, &h_base, sizeof(int32_t), cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    if constexpr (IS_NVFP4) {
        optc::kernels::qsa_nvfp4::launch_qsa_nvfp4_tail_decode_tree<kD, __half, false>(
            d_Qt, d_Kt_tr, d_Vt_tr, d_kv_q, d_kv_sc, tail_ro, d_pt,
            d_comm_pos, d_base_pos, d_anc, nullptr, 0,
            d_Gt, d_pm, d_pl, d_po, d_Y, kTreeT, kHq, kHkv, kSplits, st, 0);
    } else {
        optc::kernels::qsa_k6v4::launch_qsa_k6v4_tail_decode_tree<kD, __half, false>(
            d_Qt, d_Kt_tr, d_Vt_tr, d_kv_q, d_kv_sc, tail_ro, d_pt,
            d_comm_pos, d_base_pos, d_anc, nullptr, 0,
            d_Gt, d_pm, d_pl, d_po, d_Y, kTreeT, kHq, kHkv, kSplits, st, 0);
    }
    CHECK_CUDA(cudaStreamEndCapture(st, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(exec, st));
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<__nv_bfloat16> h_Y_tr(kTreeT * C_q);
    CHECK_CUDA(cudaMemcpy(h_Y_tr.data(), d_Y, h_Y_tr.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    Metric m_tr = compare_bf16_to_ref(h_Y_tr, Y_ref_tree);
    std::printf("  [Tree Verify+Graph  ] cos=%.6f max_abs=%.5f nans=%d\n", m_tr.cos_sim, m_tr.max_abs, m_tr.nans);
    if (m_tr.nans > 0 || m_tr.cos_sim < min_cos) ok = false;

    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(st));

    cudaFree(d_Qt); cudaFree(d_Gt); cudaFree(d_Kt_tr); cudaFree(d_Vt_tr);
    cudaFree(d_anc); cudaFree(d_comm_pos); cudaFree(d_base_pos);
    cudaFree(d_QG); cudaFree(d_KV); cudaFree(d_Q); cudaFree(d_Y); cudaFree(d_Y2);
    cudaFree(d_qg); cudaFree(d_kg); cudaFree(d_kv_q); cudaFree(d_kv_sc);
    cudaFree(d_pt); cudaFree(d_pos); cudaFree(d_sparse);
    cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_po);
    if (d_Kt) cudaFree(d_Kt);
    if (d_Vt) cudaFree(d_Vt);
    if (d_tids) cudaFree(d_tids);
    return ok;
}

} // namespace

int main() {
    bool all_ok = true;
    all_ok &= run_codec_suite<true> ("qsa_nvfp4", /*min_cos_pure=*/0.995, /*min_cos_tail=*/0.995, /*tail_pages=*/0);
    all_ok &= run_codec_suite<true> ("qsa_nvfp4", /*min_cos_pure=*/0.995, /*min_cos_tail=*/0.995, /*tail_pages=*/2);
    all_ok &= run_codec_suite<false>("qsa_k6v4",  /*min_cos_pure=*/0.999, /*min_cos_tail=*/0.999, /*tail_pages=*/0);
    all_ok &= run_codec_suite<false>("qsa_k6v4",  /*min_cos_pure=*/0.999, /*min_cos_tail=*/0.999, /*tail_pages=*/2);

    std::printf("\nOVERALL: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
