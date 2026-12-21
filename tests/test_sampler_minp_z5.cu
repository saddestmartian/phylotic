// Wave Z5 Stream Z5-B: Unit Parity, Determinism & Paired Cold-L2 Microbench
// for Vectorized `float4 LDG.128` 11-Bit Radix-Histogram + 256-Entry Warp-Bitonic
// Top-K (K <= 64) + `min_p` + PDL Sampler (`kernels/sampler.cuh`).

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "sampler.cuh"

using namespace optc::kernels;

#define CK(call)                                                                          \
    do {                                                                                  \
        cudaError_t _e = (call);                                                          \
        if (_e != cudaSuccess) {                                                          \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,            \
                         cudaGetErrorString(_e));                                         \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static inline float rand_uniform(uint32_t& s) {
    return static_cast<float>(xorshift32(s) >> 8) * (1.0f / 16777216.0f);
}

static inline float rand_logit(uint32_t& s) {
    // Realistic sharp-ish logit distribution in [-8, +8]
    const float u1 = rand_uniform(s) - 0.5f;
    const float u2 = rand_uniform(s) - 0.5f;
    return (u1 + u2) * 8.0f;
}

struct CpuDistRef {
    int count = 0;
    int32_t tok_ids[kSamplerMaxTopK]{};
    float   probs[kSamplerMaxTopK]{};
    int32_t sampled_tok = 0;
};

static CpuDistRef compute_cpu_ref_row(
    const float* row,
    int V,
    int t,
    const SampleParamsDevice& sp,
    int max_k_cap,
    const int32_t* token_counts,
    const int32_t* batch_toks,
    uint32_t abs_pos
) {
    CpuDistRef out{};
    const bool greedy = (sp.temperature <= 0.0f || sp.top_k <= 1);
    const int K = greedy ? 1 : std::min(std::max(sp.top_k, 1), std::min(max_k_cap, V));
    const bool has_rep = (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f);
    const bool use_pen = (!greedy) && (token_counts != nullptr)
                      && (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f || has_rep);
    const int n_intra = (use_pen && sp.apply_batch_pen && batch_toks != nullptr && t > 0) ? std::min(t, 64) : 0;

    std::vector<std::pair<float, int32_t>> items(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        float v = row[i];
        if (std::isnan(v)) {
            v = -3.402823466e+38f;
        } else if (use_pen) {
            int cnt = token_counts[i];
            for (int u = 0; u < n_intra; ++u) {
                if (batch_toks[u + 1] == i) ++cnt;
            }
            if (cnt > 0) {
                if (has_rep) {
                    v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
                }
                v -= (sp.presence_penalty + sp.frequency_penalty * static_cast<float>(cnt));
            }
        }
        if (v < -3.402823466e+38f) v = -3.402823466e+38f;
        items[static_cast<size_t>(i)] = {v, i};
    }

    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    std::partial_sort(items.begin(), items.begin() + K, items.end(), cmp);

    if (greedy || K == 1) {
        out.count = 1;
        out.tok_ids[0] = items[0].second;
        out.probs[0] = 1.0f;
        out.sampled_tok = items[0].second;
        return out;
    }

    const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
    const float v0 = items[0].first;
    float w[kSamplerMaxTopK]{};
    float sum_p = 0.0f;
    for (int k = 0; k < K; ++k) {
        w[k] = std::exp((items[static_cast<size_t>(k)].first - v0) * inv_t);
        sum_p += w[k];
    }

    int eff_k = K;
    if (sp.min_p > 0.0f) {
        const float min_thresh = sp.min_p * w[0];
        int mk = 1;
        for (int k = 1; k < eff_k; ++k) {
            if (w[k] >= min_thresh) mk = k + 1;
            else break;
        }
        eff_k = mk;
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        const float p_thresh = sp.top_p * sum_p;
        float cum = 0.0f;
        int pk = 1;
        for (int k = 0; k < eff_k; ++k) {
            if (k > 0 && cum >= p_thresh) break;
            cum += w[k];
            pk = k + 1;
        }
        eff_k = pk;
    }

    double norm_sum = 0.0;
    for (int k = 0; k < eff_k; ++k) norm_sum += static_cast<double>(w[k]);
    const double inv_norm = (norm_sum > 0.0) ? (1.0 / norm_sum) : 0.0;
    out.count = eff_k;
    for (int k = 0; k < eff_k; ++k) {
        out.tok_ids[k] = items[static_cast<size_t>(k)].second;
        out.probs[k] = (norm_sum > 0.0)
            ? static_cast<float>(static_cast<double>(w[k]) * inv_norm)
            : ((k == 0) ? 1.0f : 0.0f);
    }

    float best_sc = -3.402823466e+38f;
    int32_t best_tok = items[0].second;
    for (int k = 0; k < eff_k; ++k) {
        const float sc = (items[static_cast<size_t>(k)].first - v0) * inv_t
                       + philox4x32_10_gumbel(sp.seed, abs_pos, static_cast<uint32_t>(items[static_cast<size_t>(k)].second));
        if (sc > best_sc || (sc == best_sc && items[static_cast<size_t>(k)].second < best_tok)) {
            best_sc = sc;
            best_tok = items[static_cast<size_t>(k)].second;
        }
    }
    out.sampled_tok = best_tok;
    return out;
}

static void fill_test_logits(std::vector<float>& h_logits, int T, int V, uint32_t& rng) {
    h_logits.resize(static_cast<size_t>(T) * static_cast<size_t>(V));
    for (int t = 0; t < T; ++t) {
        float* row = h_logits.data() + static_cast<size_t>(t) * static_cast<size_t>(V);
        if (t == 1 && T >= 4) {
            // Exact all-equal constant row -> exercises 3-pass radix + ascending-index tie-break!
            for (int i = 0; i < V; ++i) row[i] = 1.25f;
        } else if (t == 2 && T >= 4) {
            // Multi-way exact tie across distant blocks + within same float4 + -0.0f/+0.0f!
            for (int i = 0; i < V; ++i) row[i] = -5.0f - rand_uniform(rng) * 3.0f;
            row[0] = -0.0f;
            if (V > 1) row[1] = +0.0f;
            if (V > 1025) row[1025] = +0.0f;
            if (V > 10000) {
                row[9999] = 7.5f;
                row[10000] = 7.5f;
                row[10001] = 7.5f;
                row[V - 3] = 7.5f;
                row[37] = 7.5f; // lowest index -> MUST win greedy tie-break!
            } else if (V > 20) {
                row[15] = 7.5f;
                row[16] = 7.5f;
                row[V - 2] = 7.5f;
                row[5] = 7.5f;
            }
        } else if (t == 3 && T >= 4) {
            // Heavy cluster near top with sharp decay -> exercises min_p & top_p cutoffs!
            for (int i = 0; i < V; ++i) row[i] = -6.0f + rand_uniform(rng) * 4.0f;
            const int n_peak = std::min(V, 80);
            for (int k = 0; k < n_peak; ++k) {
                const int idx = (k * 313 + 17) % V;
                row[idx] = 12.0f - 0.12f * static_cast<float>(k);
            }
        } else {
            for (int i = 0; i < V; ++i) row[i] = rand_logit(rng);
            // Plant realistic softmax peaks so min_p / top_p see structured distributions
            const int n_peak = std::min(V, 64);
            for (int k = 0; k < n_peak; ++k) {
                const int idx = static_cast<int>(xorshift32(rng) % static_cast<uint32_t>(V));
                row[idx] = 10.0f - 0.14f * static_cast<float>(k) + (rand_uniform(rng) - 0.5f) * 0.05f;
            }
        }
    }
}

static void test_greedy_parity(cudaStream_t st) {
    const int vocabs[] = {248320, 32768, 1001};
    const int batches[] = {1, 8, 16, 64};
    uint32_t rng = 0x13572468u;

    for (int V : vocabs) {
        for (int T : batches) {
            std::vector<float> h_logits;
            fill_test_logits(h_logits, T, V, rng);

            std::vector<int32_t> ref_tok(static_cast<size_t>(T));
            SampleParamsDevice sp_greedy{};
            sp_greedy.top_k = 1;
            sp_greedy.temperature = 0.0f;
            sp_greedy.top_p = 1.0f;
            for (int t = 0; t < T; ++t) {
                ref_tok[static_cast<size_t>(t)] = compute_cpu_ref_row(
                    h_logits.data() + static_cast<size_t>(t) * V, V, t, sp_greedy, 1, nullptr, nullptr, static_cast<uint32_t>(t)).sampled_tok;
            }

            float* d_logits = nullptr;
            float* d_bv = nullptr;
            int32_t* d_bi = nullptr;
            int32_t* d_out = nullptr;
            int32_t* d_pos = nullptr;
            SampleParamsDevice* d_sp = nullptr;
            const size_t scratch_n = static_cast<size_t>(T) * 256ULL * kMaxGumbelTopK;
            CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
            CK(cudaMalloc(&d_bv, scratch_n * sizeof(float)));
            CK(cudaMalloc(&d_bi, scratch_n * sizeof(int32_t)));
            CK(cudaMalloc(&d_out, static_cast<size_t>(T) * sizeof(int32_t)));
            CK(cudaMalloc(&d_pos, static_cast<size_t>(T) * sizeof(int32_t)));
            CK(cudaMalloc(&d_sp, sizeof(SampleParamsDevice)));

            CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_sp, &sp_greedy, sizeof(sp_greedy), cudaMemcpyHostToDevice));
            CK(cudaMemset(d_pos, 0, static_cast<size_t>(T) * sizeof(int32_t)));

            std::vector<int32_t> h_out(static_cast<size_t>(T));

            // 1) launch_argmax_248k
            launch_argmax_248k(d_logits, d_bv, d_bi, d_out, T, V, st);
            CK(cudaMemcpyAsync(h_out.data(), d_out, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            for (int t = 0; t < T; ++t) {
                if (h_out[static_cast<size_t>(t)] != ref_tok[static_cast<size_t>(t)]) {
                    std::fprintf(stderr, "FAIL greedy launch_argmax_248k V=%d T=%d t=%d got=%d exp=%d\n",
                                 V, T, t, h_out[static_cast<size_t>(t)], ref_tok[static_cast<size_t>(t)]);
                    std::exit(1);
                }
            }

            // 2) launch_sample_top20_gumbel_248k_dev (temp=0)
            CK(cudaMemsetAsync(d_out, 0xFF, static_cast<size_t>(T) * sizeof(int32_t), st));
            launch_sample_top20_gumbel_248k_dev(d_logits, d_bv, d_bi, d_pos, d_out, T, V, d_sp, nullptr, nullptr, st);
            CK(cudaMemcpyAsync(h_out.data(), d_out, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            for (int t = 0; t < T; ++t) {
                if (h_out[static_cast<size_t>(t)] != ref_tok[static_cast<size_t>(t)]) {
                    std::fprintf(stderr, "FAIL greedy top20_dev V=%d T=%d t=%d got=%d exp=%d\n",
                                 V, T, t, h_out[static_cast<size_t>(t)], ref_tok[static_cast<size_t>(t)]);
                    std::exit(1);
                }
            }

            // 3) launch_sample_radix_topk64_dev (temp=0)
            CK(cudaMemsetAsync(d_out, 0xFF, static_cast<size_t>(T) * sizeof(int32_t), st));
            launch_sample_radix_topk64_dev(d_logits, d_bv, d_bi, d_pos, d_out, T, V, d_sp, nullptr, nullptr, st);
            CK(cudaMemcpyAsync(h_out.data(), d_out, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            for (int t = 0; t < T; ++t) {
                if (h_out[static_cast<size_t>(t)] != ref_tok[static_cast<size_t>(t)]) {
                    std::fprintf(stderr, "FAIL greedy topk64_dev V=%d T=%d t=%d got=%d exp=%d\n",
                                 V, T, t, h_out[static_cast<size_t>(t)], ref_tok[static_cast<size_t>(t)]);
                    std::exit(1);
                }
            }

            CK(cudaFree(d_sp));
            CK(cudaFree(d_pos));
            CK(cudaFree(d_out));
            CK(cudaFree(d_bi));
            CK(cudaFree(d_bv));
            CK(cudaFree(d_logits));
        }
    }
    std::printf("[PASS] Greedy T=0 exact argmax parity (0-diff incl. ties/-0.0f/all-equal across V=248320,32768,1001 & T=1,8,16,64)\n");
}

static void test_stochastic_minp_and_penalties(cudaStream_t st) {
    struct TestCfg {
        const char* name;
        int top_k;
        float temp;
        float top_p;
        float min_p;
        float pres_pen;
        float freq_pen;
        float rep_pen;
        int apply_batch_pen;
    };

    const TestCfg cfgs[] = {
        {"K=1 greedy-via-K1",          1,  1.0f, 0.95f, 0.005f, 0.0f,  0.0f,  0.0f,  0},
        {"K=20 min_p=0.005 top_p=1.0", 20, 1.0f, 1.0f,  0.005f, 0.0f,  0.0f,  0.0f,  0},
        {"K=20 min_p=0.05  top_p=0.95",20, 0.8f, 0.95f, 0.05f,  0.0f,  0.0f,  0.0f,  0},
        {"K=40 min_p=0.005 top_p=0.90",40, 1.0f, 0.90f, 0.005f, 0.0f,  0.0f,  0.0f,  0},
        {"K=64 min_p=0.005 top_p=0.95",64, 1.0f, 0.95f, 0.005f, 0.0f,  0.0f,  0.0f,  0},
        {"K=64 min_p=0.20  top_p=0.95",64, 1.3f, 0.95f, 0.20f,  0.0f,  0.0f,  0.0f,  0},
        {"K=64 pres+freq+batch_pen",   64, 1.0f, 0.95f, 0.005f, 0.8f,  0.35f, 0.0f,  1},
        {"K=64 rep_pen=1.25+pres+minp",64, 0.9f, 0.90f, 0.05f,  0.4f,  0.15f, 1.25f, 1},
    };

    const int vocabs[]  = {248320, 32768};
    const int batches[] = {1, 8, 16, 64};
    uint32_t rng = 0xCAFE1234u;

    for (int V : vocabs) {
        std::vector<int32_t> h_counts(static_cast<size_t>(V), 0);
        for (int i = 0; i < V; i += 7) h_counts[static_cast<size_t>(i)] = 1 + (i % 4);
        int32_t* d_counts = nullptr;
        CK(cudaMalloc(&d_counts, static_cast<size_t>(V) * sizeof(int32_t)));
        CK(cudaMemcpy(d_counts, h_counts.data(), static_cast<size_t>(V) * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int T : batches) {
            std::vector<float> h_logits;
            fill_test_logits(h_logits, T, V, rng);

            std::vector<int32_t> h_pos(static_cast<size_t>(T));
            std::vector<int32_t> h_batch_toks(static_cast<size_t>(T));
            for (int t = 0; t < T; ++t) {
                h_pos[static_cast<size_t>(t)] = 100 + t * 3;
                h_batch_toks[static_cast<size_t>(t)] = (t * 313 + 17) % V;
            }

            float* d_logits = nullptr;
            float* d_bv = nullptr;
            int32_t* d_bi = nullptr;
            int32_t* d_pos = nullptr;
            int32_t* d_btoks = nullptr;
            int32_t* d_out = nullptr;
            TargetTopK64Dist* d_dist64 = nullptr;
            TargetTopKDist*   d_dist20 = nullptr;
            SampleParamsDevice* d_sp = nullptr;

            const size_t scratch_n = static_cast<size_t>(T) * 256ULL * kMaxGumbelTopK;
            CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
            CK(cudaMalloc(&d_bv, scratch_n * sizeof(float)));
            CK(cudaMalloc(&d_bi, scratch_n * sizeof(int32_t)));
            CK(cudaMalloc(&d_pos, static_cast<size_t>(T) * sizeof(int32_t)));
            CK(cudaMalloc(&d_btoks, static_cast<size_t>(T) * sizeof(int32_t)));
            CK(cudaMalloc(&d_out, static_cast<size_t>(T) * sizeof(int32_t)));
            CK(cudaMalloc(&d_dist64, static_cast<size_t>(T) * sizeof(TargetTopK64Dist)));
            CK(cudaMalloc(&d_dist20, static_cast<size_t>(T) * sizeof(TargetTopKDist)));
            CK(cudaMalloc(&d_sp, sizeof(SampleParamsDevice)));

            CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_pos, h_pos.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_btoks, h_batch_toks.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice));

            std::vector<int32_t> h_out(static_cast<size_t>(T));
            std::vector<TargetTopK64Dist> h_dist64(static_cast<size_t>(T));
            std::vector<TargetTopKDist>   h_dist20(static_cast<size_t>(T));

            for (const auto& cfg : cfgs) {
                SampleParamsDevice sp{};
                sp.top_k              = cfg.top_k;
                sp.temperature        = cfg.temp;
                sp.top_p              = cfg.top_p;
                sp.min_p              = cfg.min_p;
                sp.seed               = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(V);
                sp.presence_penalty   = cfg.pres_pen;
                sp.frequency_penalty  = cfg.freq_pen;
                sp.repetition_penalty = cfg.rep_pen;
                sp.apply_batch_pen    = cfg.apply_batch_pen;
                CK(cudaMemcpy(d_sp, &sp, sizeof(sp), cudaMemcpyHostToDevice));

                // A) Test Top-64 Radix+Bitonic sampler + TargetTopK64Dist extraction
                launch_sample_radix_topk64_dev(d_logits, d_bv, d_bi, d_pos, d_out, T, V, d_sp, d_counts, d_btoks, st);
                launch_sample_radix_extract_dist64_dev(d_logits, d_bv, d_bi, d_dist64, T, V, d_sp, d_counts, d_btoks, st);
                CK(cudaMemcpyAsync(h_out.data(), d_out, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(h_dist64.data(), d_dist64, static_cast<size_t>(T) * sizeof(TargetTopK64Dist), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));

                for (int t = 0; t < T; ++t) {
                    const CpuDistRef ref = compute_cpu_ref_row(
                        h_logits.data() + static_cast<size_t>(t) * V, V, t, sp, kSamplerMaxTopK,
                        h_counts.data(), h_batch_toks.data(), static_cast<uint32_t>(h_pos[static_cast<size_t>(t)]));
                    const auto& got_d = h_dist64[static_cast<size_t>(t)];
                    if (got_d.count != ref.count) {
                        std::fprintf(stderr, "FAIL top64 count [%s] V=%d T=%d t=%d got=%d exp=%d\n",
                                     cfg.name, V, T, t, got_d.count, ref.count);
                        std::exit(1);
                    }
                    double psum = 0.0;
                    for (int k = 0; k < ref.count; ++k) {
                        if (got_d.tok_ids[k] != ref.tok_ids[k]) {
                            std::fprintf(stderr, "FAIL top64 tok_id [%s] V=%d T=%d t=%d k=%d got=%d exp=%d\n",
                                         cfg.name, V, T, t, k, got_d.tok_ids[k], ref.tok_ids[k]);
                            std::exit(1);
                        }
                        if (std::fabs(got_d.probs[k] - ref.probs[k]) > 1e-5f) {
                            std::fprintf(stderr, "FAIL top64 prob [%s] V=%d T=%d t=%d k=%d got=%.7f exp=%.7f\n",
                                         cfg.name, V, T, t, k, got_d.probs[k], ref.probs[k]);
                            std::exit(1);
                        }
                        psum += static_cast<double>(got_d.probs[k]);
                    }
                    if (std::fabs(psum - 1.0) > 1e-4) {
                        std::fprintf(stderr, "FAIL top64 prob_sum [%s] V=%d T=%d t=%d sum=%.8f\n",
                                     cfg.name, V, T, t, psum);
                        std::exit(1);
                    }
                    if (h_out[static_cast<size_t>(t)] != ref.sampled_tok) {
                        std::fprintf(stderr, "FAIL top64 sampled_tok [%s] V=%d T=%d t=%d got=%d exp=%d\n",
                                     cfg.name, V, T, t, h_out[static_cast<size_t>(t)], ref.sampled_tok);
                        std::exit(1);
                    }
                }

                // B) For K <= 20, also verify launch_sample_top20_gumbel_248k_dev + launch_sample_top20_extract_dist_248k_dev
                if (cfg.top_k <= kMaxGumbelTopK) {
                    launch_sample_top20_gumbel_248k_dev(d_logits, d_bv, d_bi, d_pos, d_out, T, V, d_sp, d_counts, d_btoks, st);
                    launch_sample_top20_extract_dist_248k_dev(d_logits, d_bv, d_bi, d_dist20, T, V, d_sp, d_counts, d_btoks, st);
                    CK(cudaMemcpyAsync(h_out.data(), d_out, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                    CK(cudaMemcpyAsync(h_dist20.data(), d_dist20, static_cast<size_t>(T) * sizeof(TargetTopKDist), cudaMemcpyDeviceToHost, st));
                    CK(cudaStreamSynchronize(st));

                    for (int t = 0; t < T; ++t) {
                        const CpuDistRef ref = compute_cpu_ref_row(
                            h_logits.data() + static_cast<size_t>(t) * V, V, t, sp, kMaxGumbelTopK,
                            h_counts.data(), h_batch_toks.data(), static_cast<uint32_t>(h_pos[static_cast<size_t>(t)]));
                        const auto& got_d = h_dist20[static_cast<size_t>(t)];
                        if (got_d.count != ref.count || h_out[static_cast<size_t>(t)] != ref.sampled_tok) {
                            std::fprintf(stderr, "FAIL top20 [%s] V=%d T=%d t=%d cnt=%d/%d tok=%d/%d\n",
                                         cfg.name, V, T, t, got_d.count, ref.count,
                                         h_out[static_cast<size_t>(t)], ref.sampled_tok);
                            std::exit(1);
                        }
                        for (int k = 0; k < ref.count; ++k) {
                            if (got_d.tok_ids[k] != ref.tok_ids[k] || std::fabs(got_d.probs[k] - ref.probs[k]) > 1e-5f) {
                                std::fprintf(stderr, "FAIL top20 entry [%s] V=%d T=%d t=%d k=%d\n",
                                             cfg.name, V, T, t, k);
                                std::exit(1);
                            }
                        }
                    }
                }
            }

            CK(cudaFree(d_sp));
            CK(cudaFree(d_dist20));
            CK(cudaFree(d_dist64));
            CK(cudaFree(d_out));
            CK(cudaFree(d_btoks));
            CK(cudaFree(d_pos));
            CK(cudaFree(d_bi));
            CK(cudaFree(d_bv));
            CK(cudaFree(d_logits));
        }

        CK(cudaFree(d_counts));
    }
    std::printf("[PASS] Stochastic min_p (0.005/0.05/0.2) + top_k (1/20/40/64) + top_p (0.9/0.95) + rep/pres/freq/batch penalties exact parity (V=248320,32768; T=1,8,16,64)\n");
}

static void test_target_topk_dist_vs_legacy(cudaStream_t st) {
    const int vocabs[]  = {248320, 32768};
    const int batches[] = {1, 8, 16};
    uint32_t rng = 0xBEEF4242u;

    for (int V : vocabs) {
        std::vector<int32_t> h_counts(static_cast<size_t>(V), 0);
        for (int i = 0; i < V; i += 11) h_counts[static_cast<size_t>(i)] = 1 + (i % 3);
        int32_t* d_counts = nullptr;
        CK(cudaMalloc(&d_counts, static_cast<size_t>(V) * sizeof(int32_t)));
        CK(cudaMemcpy(d_counts, h_counts.data(), static_cast<size_t>(V) * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int T : batches) {
            std::vector<float> h_logits;
            fill_test_logits(h_logits, T, V, rng);
            std::vector<int32_t> h_btoks(static_cast<size_t>(T));
            for (int t = 0; t < T; ++t) h_btoks[static_cast<size_t>(t)] = (t * 997 + 5) % V;

            float* d_logits = nullptr;
            float* d_bv = nullptr;
            int32_t* d_bi = nullptr;
            int32_t* d_btoks = nullptr;
            int32_t* d_pos = nullptr;
            int32_t* d_out = nullptr;
            TargetTopKDist* d_legacy = nullptr;
            TargetTopKDist* d_new    = nullptr;
            TargetTopKDist* d_compat = nullptr;
            SampleParamsDevice* d_sp = nullptr;

            const size_t scratch_n = static_cast<size_t>(T) * 256ULL * kMaxGumbelTopK;
            CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
            CK(cudaMalloc(&d_bv, scratch_n * sizeof(float)));
            CK(cudaMalloc(&d_bi, scratch_n * sizeof(int32_t)));
            CK(cudaMalloc(&d_btoks, static_cast<size_t>(T) * sizeof(int32_t)));
            CK(cudaMalloc(&d_pos, static_cast<size_t>(T) * sizeof(int32_t)));
            CK(cudaMalloc(&d_out, static_cast<size_t>(T) * sizeof(int32_t)));
            CK(cudaMalloc(&d_legacy, static_cast<size_t>(T) * sizeof(TargetTopKDist)));
            CK(cudaMalloc(&d_new,    static_cast<size_t>(T) * sizeof(TargetTopKDist)));
            CK(cudaMalloc(&d_compat, static_cast<size_t>(T) * sizeof(TargetTopKDist)));
            CK(cudaMalloc(&d_sp, sizeof(SampleParamsDevice)));

            CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_btoks, h_btoks.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemset(d_pos, 0, static_cast<size_t>(T) * sizeof(int32_t)));

            SampleParamsDevice sp{};
            sp.top_k = 20;
            sp.temperature = 0.85f;
            sp.top_p = 0.95f;
            sp.seed = 42ULL;
            sp.presence_penalty = 0.5f;
            sp.frequency_penalty = 0.2f;
            sp.apply_batch_pen = (T > 1) ? 1 : 0;
            sp.min_p = 0.0f; // backward-compatible default!
            CK(cudaMemcpy(d_sp, &sp, sizeof(sp), cudaMemcpyHostToDevice));

            // Legacy Stage 1 + Stage 2
            sample_top20_stage1_dev_kernel<<<dim3(256, T), 256, 0, st>>>(
                d_logits, d_bv, d_bi, V, d_sp, d_counts, d_btoks);
            extract_target_topk_probs_stage2_dev_kernel<<<T, 256, 0, st>>>(
                d_bv, d_bi, d_legacy, V, d_sp);

            // New Wave Z5 Stage 1 + Stage 2
            launch_sample_top20_extract_dist_248k_dev(
                d_logits, d_bv, d_bi, d_new, T, V, d_sp, d_counts, d_btoks, st);

            // Cross-compat check: New Stage 1 (`launch_sample_top20_gumbel_248k_dev`) followed by
            // Legacy `extract_target_topk_probs_stage2_dev_kernel` (mirrors qwen4_runner MappedTopKDistBuf::extract!)
            launch_sample_top20_gumbel_248k_dev(
                d_logits, d_bv, d_bi, d_pos, d_out, T, V, d_sp, d_counts, d_btoks, st);
            extract_target_topk_probs_stage2_dev_kernel<<<T, 256, 0, st>>>(
                d_bv, d_bi, d_compat, V, d_sp);

            std::vector<TargetTopKDist> h_leg(static_cast<size_t>(T));
            std::vector<TargetTopKDist> h_nw(static_cast<size_t>(T));
            std::vector<TargetTopKDist> h_cmp(static_cast<size_t>(T));
            CK(cudaMemcpyAsync(h_leg.data(), d_legacy, static_cast<size_t>(T) * sizeof(TargetTopKDist), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_nw.data(),  d_new,    static_cast<size_t>(T) * sizeof(TargetTopKDist), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_cmp.data(), d_compat, static_cast<size_t>(T) * sizeof(TargetTopKDist), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));

            for (int t = 0; t < T; ++t) {
                const auto& a = h_leg[static_cast<size_t>(t)];
                const auto& b = h_nw[static_cast<size_t>(t)];
                const auto& c = h_cmp[static_cast<size_t>(t)];
                if (a.count != b.count || a.count != c.count) {
                    std::fprintf(stderr, "FAIL TargetTopKDist count vs legacy V=%d T=%d t=%d leg=%d new=%d compat=%d\n",
                                 V, T, t, a.count, b.count, c.count);
                    std::exit(1);
                }
                for (int k = 0; k < a.count; ++k) {
                    uint32_t pa_bits = 0, pb_bits = 0, pc_bits = 0;
                    std::memcpy(&pa_bits, &a.probs[k], 4);
                    std::memcpy(&pb_bits, &b.probs[k], 4);
                    std::memcpy(&pc_bits, &c.probs[k], 4);
                    if (a.tok_ids[k] != b.tok_ids[k] || a.tok_ids[k] != c.tok_ids[k] ||
                        pa_bits != pb_bits || pa_bits != pc_bits) {
                        std::fprintf(stderr, "FAIL TargetTopKDist bit-exact V=%d T=%d t=%d k=%d\n", V, T, t, k);
                        std::exit(1);
                    }
                }
            }

            CK(cudaFree(d_sp));
            CK(cudaFree(d_compat));
            CK(cudaFree(d_new));
            CK(cudaFree(d_legacy));
            CK(cudaFree(d_out));
            CK(cudaFree(d_pos));
            CK(cudaFree(d_btoks));
            CK(cudaFree(d_bi));
            CK(cudaFree(d_bv));
            CK(cudaFree(d_logits));
        }

        CK(cudaFree(d_counts));
    }
    std::printf("[PASS] TargetTopKDist extraction 0-bit diff vs legacy + Stage-1/Stage-2 cross-compat verified\n");
}

static void test_graph_replay_determinism(cudaStream_t st) {
    constexpr int V = 248320;
    constexpr int T = 16;
    uint32_t rng = 0x77779999u;

    std::vector<float> h_logits;
    fill_test_logits(h_logits, T, V, rng);
    std::vector<int32_t> h_pos(T);
    for (int t = 0; t < T; ++t) h_pos[t] = 500 + t;

    float* d_logits = nullptr;
    float* d_bv = nullptr;
    int32_t* d_bi = nullptr;
    int32_t* d_pos = nullptr;
    SampleParamsDevice* d_sp = nullptr;
    int32_t* h_out_mapped = nullptr;
    int32_t* d_out_mapped = nullptr;
    TargetTopK64Dist* d_dist64 = nullptr;

    CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CK(cudaMalloc(&d_bv, static_cast<size_t>(T) * 256ULL * kMaxGumbelTopK * sizeof(float)));
    CK(cudaMalloc(&d_bi, static_cast<size_t>(T) * 256ULL * kMaxGumbelTopK * sizeof(int32_t)));
    CK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_sp, sizeof(SampleParamsDevice)));
    CK(cudaMalloc(&d_dist64, T * sizeof(TargetTopK64Dist)));
    CK(cudaHostAlloc(&h_out_mapped, 64 * sizeof(int32_t), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d_out_mapped, h_out_mapped, 0));

    CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Capture a single CUDA Graph running Top-64 Radix+Bitonic sampler + TargetTopK64Dist extraction!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    launch_sample_radix_topk64_dev(d_logits, d_bv, d_bi, d_pos, d_out_mapped, T, V, d_sp, nullptr, nullptr, st);
    launch_sample_radix_extract_dist64_dev(d_logits, d_bv, d_bi, d_dist64, T, V, d_sp, nullptr, nullptr, st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(graph));

    // 1) 10x Greedy replays
    SampleParamsDevice sp{};
    sp.top_k = 1;
    sp.temperature = 0.0f;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    sp.seed = 0x123456789ABCDEF0ULL;
    CK(cudaMemcpy(d_sp, &sp, sizeof(sp), cudaMemcpyHostToDevice));

    std::vector<int32_t> ref_g(T);
    for (int t = 0; t < T; ++t) {
        ref_g[t] = compute_cpu_ref_row(h_logits.data() + static_cast<size_t>(t) * V, V, t, sp, kSamplerMaxTopK,
                                       nullptr, nullptr, static_cast<uint32_t>(h_pos[t])).sampled_tok;
    }
    for (int rep = 0; rep < 10; ++rep) {
        for (int t = 0; t < T; ++t) h_out_mapped[t] = -1;
        std::atomic_thread_fence(std::memory_order_release);
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        for (int t = 0; t < T; ++t) {
            if (h_out_mapped[t] != ref_g[t]) {
                std::fprintf(stderr, "FAIL Graph Greedy replay=%d t=%d got=%d exp=%d\n", rep, t, h_out_mapped[t], ref_g[t]);
                std::exit(1);
            }
        }
    }

    // 2) 10x Stochastic min_p replays (same captured graph, dynamic d_sp update!)
    sp.top_k = 64;
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.min_p = 0.005f;
    CK(cudaMemcpy(d_sp, &sp, sizeof(sp), cudaMemcpyHostToDevice));

    std::vector<int32_t> ref_s(T);
    for (int t = 0; t < T; ++t) {
        ref_s[t] = compute_cpu_ref_row(h_logits.data() + static_cast<size_t>(t) * V, V, t, sp, kSamplerMaxTopK,
                                       nullptr, nullptr, static_cast<uint32_t>(h_pos[t])).sampled_tok;
    }
    std::vector<TargetTopK64Dist> dist_ref(T), dist_cur(T);
    for (int rep = 0; rep < 10; ++rep) {
        for (int t = 0; t < T; ++t) h_out_mapped[t] = -1;
        std::atomic_thread_fence(std::memory_order_release);
        CK(cudaGraphLaunch(exec, st));
        CK(cudaMemcpyAsync(dist_cur.data(), d_dist64, T * sizeof(TargetTopK64Dist), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int t = 0; t < T; ++t) {
            if (h_out_mapped[t] != ref_s[t]) {
                std::fprintf(stderr, "FAIL Graph Stochastic min_p replay=%d t=%d got=%d exp=%d\n", rep, t, h_out_mapped[t], ref_s[t]);
                std::exit(1);
            }
        }
        if (rep == 0) {
            dist_ref = dist_cur;
        } else {
            if (std::memcmp(dist_ref.data(), dist_cur.data(), T * sizeof(TargetTopK64Dist)) != 0) {
                std::fprintf(stderr, "FAIL Graph TargetTopK64Dist replay=%d diff_bits != 0\n", rep);
                std::exit(1);
            }
        }
    }

    CK(cudaGraphExecDestroy(exec));
    CK(cudaFreeHost(h_out_mapped));
    CK(cudaFree(d_dist64));
    CK(cudaFree(d_sp));
    CK(cudaFree(d_pos));
    CK(cudaFree(d_bi));
    CK(cudaFree(d_bv));
    CK(cudaFree(d_logits));
    std::printf("[PASS] 10x CUDA Graph replay diff_bits == 0 (Greedy + Stochastic K=64 min_p=0.005 + TargetTopK64Dist, T=%d V=%d)\n", T, V);
}

static __global__ void flush_l2_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t val) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        buf[i] = make_uint4(val, val + 1u, val + 2u, val + 3u);
    }
}

template <typename Fn>
static double measure_cold_l2_median_us(
    Fn&& fn,
    uint4* d_flush,
    size_t n_flush_u4,
    cudaStream_t st,
    int warmup = 8,
    int iters = 40
) {
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    const int flush_grid = static_cast<int>((n_flush_u4 + 255) / 256);

    for (int w = 0; w < warmup; ++w) {
        flush_l2_kernel<<<flush_grid, 256, 0, st>>>(d_flush, n_flush_u4, static_cast<uint32_t>(w));
        fn();
    }
    CK(cudaStreamSynchronize(st));

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        flush_l2_kernel<<<flush_grid, 256, 0, st>>>(d_flush, n_flush_u4, static_cast<uint32_t>(it + 100));
        CK(cudaEventRecord(ev0, st));
        fn();
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }
    CK(cudaEventDestroy(ev1));
    CK(cudaEventDestroy(ev0));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static void run_paired_cold_l2_bench(cudaStream_t st) {
    constexpr int V = 248320;
    constexpr size_t kFlushBytes = 128ULL * 1024ULL * 1024ULL; // 128 MiB > 96 MiB RTX 5090 L2
    constexpr size_t kFlushU4 = kFlushBytes / sizeof(uint4);

    uint4* d_flush = nullptr;
    CK(cudaMalloc(&d_flush, kFlushBytes));

    std::printf("\n=== Paired Cold-L2 Microbench (CTL1 -> CAND -> CTL2, 128 MiB L2 flush, V=%d) ===\n", V);
    const int batches[] = {1, 16};
    uint32_t rng = 0x5090BEEFu;

    for (int T : batches) {
        // Realistic peaked LLM logit rows for benchmark (all-equal / tie rows are tested in parity suites above!)
        std::vector<float> h_logits(static_cast<size_t>(T) * static_cast<size_t>(V));
        for (int t = 0; t < T; ++t) {
            float* row = h_logits.data() + static_cast<size_t>(t) * static_cast<size_t>(V);
            for (int i = 0; i < V; ++i) row[i] = rand_logit(rng);
            for (int k = 0; k < 64; ++k) {
                const int idx = static_cast<int>(xorshift32(rng) % static_cast<uint32_t>(V));
                row[idx] = 10.0f - 0.14f * static_cast<float>(k) + (rand_uniform(rng) - 0.5f) * 0.05f;
            }
        }
        std::vector<int32_t> h_pos(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) h_pos[static_cast<size_t>(t)] = 1000 + t;

        float* d_logits = nullptr;
        float* d_bv = nullptr;
        int32_t* d_bi = nullptr;
        int32_t* d_pos = nullptr;
        int32_t* d_out = nullptr;
        SampleParamsDevice* d_sp20 = nullptr;
        SampleParamsDevice* d_sp64 = nullptr;

        const size_t scratch_n = static_cast<size_t>(T) * 256ULL * kMaxGumbelTopK;
        CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        CK(cudaMalloc(&d_bv, scratch_n * sizeof(float)));
        CK(cudaMalloc(&d_bi, scratch_n * sizeof(int32_t)));
        CK(cudaMalloc(&d_pos, static_cast<size_t>(T) * sizeof(int32_t)));
        CK(cudaMalloc(&d_out, static_cast<size_t>(T) * sizeof(int32_t)));
        CK(cudaMalloc(&d_sp20, sizeof(SampleParamsDevice)));
        CK(cudaMalloc(&d_sp64, sizeof(SampleParamsDevice)));

        CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos, h_pos.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice));

        SampleParamsDevice sp20{};
        sp20.top_k = 20; sp20.temperature = 1.0f; sp20.top_p = 0.95f; sp20.min_p = 0.005f; sp20.seed = 42ULL;
        SampleParamsDevice sp64{};
        sp64.top_k = 64; sp64.temperature = 1.0f; sp64.top_p = 0.95f; sp64.min_p = 0.005f; sp64.seed = 42ULL;
        CK(cudaMemcpy(d_sp20, &sp20, sizeof(sp20), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sp64, &sp64, sizeof(sp64), cudaMemcpyHostToDevice));

        // 1) Greedy argmax: Legacy scalar vs New float4 + PDL
        auto run_legacy_greedy = [&]() {
            argmax_stage1_kernel<<<dim3(256, T), 256, 0, st>>>(d_logits, d_bv, d_bi, V);
            argmax_stage2_kernel<<<T, 256, 0, st>>>(d_bv, d_bi, d_out, 256);
        };
        auto run_cand_greedy = [&]() {
            launch_argmax_248k(d_logits, d_bv, d_bi, d_out, T, V, st);
        };
        const double g_ctl1 = measure_cold_l2_median_us(run_legacy_greedy, d_flush, kFlushU4, st);
        const double g_cand = measure_cold_l2_median_us(run_cand_greedy,   d_flush, kFlushU4, st);
        const double g_ctl2 = measure_cold_l2_median_us(run_legacy_greedy, d_flush, kFlushU4, st);
        const double g_ctl  = 0.5 * (g_ctl1 + g_ctl2);
        std::printf("  [T=%2d Greedy]         CTL1=%6.2f us | CAND(vec4+PDL)=%6.2f us | CTL2=%6.2f us | speedup=%.2fx (drift=%.1f%%)\n",
                    T, g_ctl1, g_cand, g_ctl2, g_ctl / g_cand, 100.0 * std::fabs(g_ctl2 - g_ctl1) / g_ctl1);

        // 2) Stochastic Top-20 + min_p=0.005: Legacy 40-bar O(K) vs New float4 Radix+Bitonic+PDL (NB=256)
        auto run_legacy_stoch = [&]() {
            sample_top20_stage1_dev_kernel<<<dim3(256, T), 256, 0, st>>>(d_logits, d_bv, d_bi, V, d_sp20, nullptr, nullptr);
            sample_top20_gumbel_stage2_dev_kernel<<<T, 256, 0, st>>>(d_bv, d_bi, d_pos, d_out, d_sp20);
        };
        auto run_cand_top20 = [&]() {
            launch_sample_top20_gumbel_248k_dev(d_logits, d_bv, d_bi, d_pos, d_out, T, V, d_sp20, nullptr, nullptr, st);
        };
        auto run_cand_top64 = [&]() {
            launch_sample_radix_topk64_dev(d_logits, d_bv, d_bi, d_pos, d_out, T, V, d_sp64, nullptr, nullptr, st);
        };

        const double s20_ctl1 = measure_cold_l2_median_us(run_legacy_stoch, d_flush, kFlushU4, st);
        const double s20_cand = measure_cold_l2_median_us(run_cand_top20,   d_flush, kFlushU4, st);
        const double s20_ctl2 = measure_cold_l2_median_us(run_legacy_stoch, d_flush, kFlushU4, st);
        const double s20_ctl  = 0.5 * (s20_ctl1 + s20_ctl2);
        std::printf("  [T=%2d Stoch K=20]     CTL1=%6.2f us | CAND(Radix256)=%6.2f us | CTL2=%6.2f us | speedup=%.2fx (drift=%.1f%%)\n",
                    T, s20_ctl1, s20_cand, s20_ctl2, s20_ctl / s20_cand, 100.0 * std::fabs(s20_ctl2 - s20_ctl1) / s20_ctl1);

        const double s64_ctl1 = measure_cold_l2_median_us(run_legacy_stoch, d_flush, kFlushU4, st);
        const double s64_cand = measure_cold_l2_median_us(run_cand_top64,   d_flush, kFlushU4, st);
        const double s64_ctl2 = measure_cold_l2_median_us(run_legacy_stoch, d_flush, kFlushU4, st);
        const double s64_ctl  = 0.5 * (s64_ctl1 + s64_ctl2);
        std::printf("  [T=%2d Stoch K=64]     CTL1(K=20)=%6.2f us | CAND(Radix64 K=64)=%6.2f us | CTL2=%6.2f us | speedup=%.2fx (drift=%.1f%%)\n",
                    T, s64_ctl1, s64_cand, s64_ctl2, s64_ctl / s64_cand, 100.0 * std::fabs(s64_ctl2 - s64_ctl1) / s64_ctl1);

        CK(cudaFree(d_sp64));
        CK(cudaFree(d_sp20));
        CK(cudaFree(d_out));
        CK(cudaFree(d_pos));
        CK(cudaFree(d_bi));
        CK(cudaFree(d_bv));
        CK(cudaFree(d_logits));
    }

    CK(cudaFree(d_flush));
}

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    test_greedy_parity(st);
    test_stochastic_minp_and_penalties(st);
    test_target_topk_dist_vs_legacy(st);
    test_graph_replay_determinism(st);
    run_paired_cold_l2_bench(st);

    CK(cudaStreamDestroy(st));
    std::printf("\nALL WAVE Z5 SAMPLER TESTS PASSED!\n");
    return 0;
}
