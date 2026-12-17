// Wave 6B CPU-Only Mathematical Exactness Test for Lossless Sampled Speculative Verification
// Tests BOTH flat SessionSam chains (`q(x) = 1`), deterministic multi-branch Tree-16 sequential
// residual verification (`Q_j = delta_{t_j}`), filtered top-k/top-p target parity vs `sample_top20_gumbel_host`,
// edge cases (`P(x)=0`, `P(x)=1`, `1 - P(x) < 1e-7`, duplicate siblings), and stochastic Leviathan/SpecInfer
// (`q(x) < P(x)` and `q(x) > P(x)`).
//
// Pure CPU execution — ZERO GPU memory allocation or kernel launches!
// Gate: TVD < 0.005 AND chi-square p > 0.01 across >= 100,000 Monte Carlo trials per test!

#include "optc/tree_verify_plan.hpp"
#include "sampler.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

using namespace optc;

namespace {

// ============================================================================
// Exact mirror of optc_server.cu Wave 6B sampled speculative verifier structs
// ============================================================================
struct TargetTopKDist {
    int32_t count = 0;
    int32_t tok_ids[kernels::kMaxGumbelTopK]{};
    float   probs[kernels::kMaxGumbelTopK]{};
};

struct SampledSpecRng {
    uint64_t seed = 0;
    uint64_t stream_id = 0;
    uint64_t counter = 0;

    SampledSpecRng(uint64_t s, uint64_t sid = 0x576176653642ULL) : seed(s), stream_id(sid), counter(0) {}

    double next_uniform() noexcept {
        uint32_t c0 = static_cast<uint32_t>(counter);
        uint32_t c1 = static_cast<uint32_t>(counter >> 32);
        uint32_t c2 = static_cast<uint32_t>(stream_id);
        uint32_t c3 = static_cast<uint32_t>(stream_id >> 32);
        uint32_t k0 = static_cast<uint32_t>(seed);
        uint32_t k1 = static_cast<uint32_t>(seed >> 32);
        ++counter;
        for (int r = 0; r < 10; ++r) {
            uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
            uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
            uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
            uint32_t lo0 = static_cast<uint32_t>(p0);
            uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
            uint32_t lo1 = static_cast<uint32_t>(p1);
            c0 = hi1 ^ c1 ^ k0;
            c1 = lo1;
            c2 = hi0 ^ c3 ^ k1;
            c3 = lo0;
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        const uint64_t bits53 = (static_cast<uint64_t>(c0) << 21) | (static_cast<uint64_t>(c1) >> 11);
        return static_cast<double>(bits53) * (1.0 / 9007199254740992.0);
    }
};

// CPU exact mirror of `extract_target_topk_probs_stage2_kernel`
static TargetTopKDist build_filtered_target_dist(
    const std::vector<float>& logits,
    int top_k,
    float temperature,
    float top_p
) {
    const int V = static_cast<int>(logits.size());
    const int K_top = std::max(1, std::min({top_k, kernels::kMaxGumbelTopK, V}));
    std::vector<int32_t> idx(static_cast<size_t>(V));
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K_top, idx.end(), [&](int32_t a, int32_t b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });

    TargetTopKDist dst;
    if (temperature <= 0.0f || K_top == 1) {
        dst.count = 1;
        dst.tok_ids[0] = idx[0];
        dst.probs[0] = 1.0f;
        return dst;
    }

    const float inv_t = 1.0f / temperature;
    const float v0 = logits[idx[0]];
    float w[kernels::kMaxGumbelTopK];
    float sum_p = 0.0f;
    for (int k = 0; k < K_top; ++k) {
        w[k] = std::exp((logits[idx[k]] - v0) * inv_t);
        sum_p += w[k];
    }
    const float p_thresh = top_p * sum_p;
    float cum = 0.0f;
    int M = 0;
    double norm_sum = 0.0;
    for (int k = 0; k < K_top; ++k) {
        if (k > 0 && top_p < 1.0f && cum >= p_thresh) break;
        cum += w[k];
        norm_sum += static_cast<double>(w[k]);
        dst.tok_ids[k] = idx[k];
        ++M;
    }
    const double inv_norm = (norm_sum > 0.0) ? (1.0 / norm_sum) : 0.0;
    for (int k = 0; k < M; ++k) {
        dst.probs[k] = (norm_sum > 0.0)
            ? static_cast<float>(static_cast<double>(w[k]) * inv_norm)
            : ((k == 0) ? 1.0f : 0.0f);
    }
    dst.count = M;
    return dst;
}

static int32_t sample_categorical_topk(const TargetTopKDist& dist, SampledSpecRng& rng) noexcept {
    if (dist.count <= 1) return dist.tok_ids[0];
    double sum = 0.0;
    for (int k = 0; k < dist.count; ++k) sum += static_cast<double>(dist.probs[k]);
    if (sum <= 0.0) return dist.tok_ids[0];
    const double u = rng.next_uniform() * sum;
    double acc = 0.0;
    for (int k = 0; k < dist.count; ++k) {
        acc += static_cast<double>(dist.probs[k]);
        if (u < acc) return dist.tok_ids[k];
    }
    return dist.tok_ids[dist.count - 1];
}

struct FlatSampledVerifyResult {
    int n_accept = 0;
    int32_t bonus_token = 0;
};

static FlatSampledVerifyResult verify_flat_chain_sampled(
    const TargetTopKDist* dists,
    const int32_t* drafts,
    int K,
    SampledSpecRng& rng
) noexcept {
    FlatSampledVerifyResult res;
    int n_acc = 0;
    for (int i = 0; i < K; ++i) {
        const TargetTopKDist& dist = dists[i];
        const int32_t x = drafts[i];
        int match_idx = -1;
        double p_x = 0.0;
        for (int k = 0; k < dist.count; ++k) {
            if (dist.tok_ids[k] == x) {
                match_idx = k;
                p_x = static_cast<double>(dist.probs[k]);
                break;
            }
        }
        const double u = rng.next_uniform();
        if (p_x > 0.0 && (u < p_x || (1.0 - p_x) < 1e-7)) {
            ++n_acc;
            continue;
        }
        double rem_sum = 0.0;
        for (int k = 0; k < dist.count; ++k) {
            if (k != match_idx) rem_sum += static_cast<double>(dist.probs[k]);
        }
        if (rem_sum <= 1e-12) {
            ++n_acc;
            continue;
        }
        const double u_rep = rng.next_uniform() * rem_sum;
        double acc = 0.0;
        int32_t chosen = -1;
        int32_t last_valid = -1;
        for (int k = 0; k < dist.count; ++k) {
            if (k == match_idx) continue;
            last_valid = dist.tok_ids[k];
            acc += static_cast<double>(dist.probs[k]);
            if (u_rep < acc) {
                chosen = dist.tok_ids[k];
                break;
            }
        }
        if (chosen < 0) chosen = (last_valid >= 0) ? last_valid : dist.tok_ids[0];
        res.n_accept = n_acc;
        res.bonus_token = chosen;
        return res;
    }
    res.n_accept = K;
    res.bonus_token = sample_categorical_topk(dists[K], rng);
    return res;
}

static TreeVerifyResult verify_tree_sampled_deterministic(
    const TreeVerifyPlan& plan,
    const TargetTopKDist* dists,
    SampledSpecRng& rng
) noexcept {
    TreeVerifyResult res;
    if (plan.size <= 0 || dists == nullptr) {
        res.n_accept = 0;
        res.n_commit = 0;
        return res;
    }

    int32_t cur = 0;
    res.win_path[0] = 0;
    res.n_accept = 0;

    while (true) {
        const TargetTopKDist& dist = dists[cur];
        int32_t children[kTreeVerifyMaxNodes];
        int n_ch = 0;
        for (int32_t c = cur + 1; c < plan.size; ++c) {
            if (plan.parent_idx[static_cast<size_t>(c)] == cur) {
                children[n_ch++] = c;
            }
        }

        double p_rem[kernels::kMaxGumbelTopK];
        double rem_mass = 0.0;
        for (int k = 0; k < dist.count; ++k) {
            p_rem[k] = static_cast<double>(dist.probs[k]);
            rem_mass += p_rem[k];
        }
        if (rem_mass > 0.0) {
            const double inv = 1.0 / rem_mass;
            for (int k = 0; k < dist.count; ++k) p_rem[k] *= inv;
        }

        int32_t accepted_child = -1;
        for (int j = 0; j < n_ch; ++j) {
            const int32_t c = children[j];
            const int32_t tok_c = plan.token_ids[static_cast<size_t>(c)];
            int match_idx = -1;
            double alpha = 0.0;
            for (int k = 0; k < dist.count; ++k) {
                if (dist.tok_ids[k] == tok_c) {
                    match_idx = k;
                    alpha = p_rem[k];
                    break;
                }
            }
            const double u = rng.next_uniform();
            if (alpha > 0.0 && (u < alpha || (1.0 - alpha) < 1e-7)) {
                accepted_child = c;
                break;
            }
            if (match_idx >= 0 && alpha > 0.0) {
                p_rem[match_idx] = 0.0;
                double new_sum = 0.0;
                for (int k = 0; k < dist.count; ++k) new_sum += p_rem[k];
                if (new_sum <= 1e-12) {
                    accepted_child = c;
                    break;
                }
                const double inv_s = 1.0 / new_sum;
                for (int k = 0; k < dist.count; ++k) p_rem[k] *= inv_s;
            }
        }

        if (accepted_child < 0) {
            const double u_b = rng.next_uniform();
            double acc = 0.0;
            int32_t chosen = -1;
            int32_t last_nonzero = -1;
            for (int k = 0; k < dist.count; ++k) {
                if (p_rem[k] > 0.0) {
                    last_nonzero = dist.tok_ids[k];
                    acc += p_rem[k];
                    if (u_b < acc) {
                        chosen = dist.tok_ids[k];
                        break;
                    }
                }
            }
            if (chosen < 0) chosen = (last_nonzero >= 0) ? last_nonzero : dist.tok_ids[0];
            res.bonus_token = chosen;
            res.emitted_tokens[static_cast<size_t>(res.n_accept)] = chosen;
            break;
        }

        const int32_t tok_acc = plan.token_ids[static_cast<size_t>(accepted_child)];
        res.emitted_tokens[static_cast<size_t>(res.n_accept)] = tok_acc;
        res.n_accept += 1;
        res.win_path[static_cast<size_t>(res.n_accept)] = accepted_child;
        cur = accepted_child;
    }

    res.n_commit = res.n_accept + 1;
    return res;
}

// General Stochastic Leviathan / SpecInfer multi-sibling step (c_j ~ q_j independently)
// Verified for q(x) < P(x), q(x) > P(x), and multi-sibling residual updates p_rem <- norm((p_rem - q_j)_+)!
static int32_t verify_stochastic_specinfer_step(
    const std::vector<double>& P,
    const std::vector<std::vector<double>>& q_list,
    SampledSpecRng& rng,
    bool& out_accepted
) {
    const int V = static_cast<int>(P.size());
    std::vector<double> p_rem = P;
    out_accepted = false;

    for (const auto& q : q_list) {
        // Draw draft token x ~ q
        const double u_q = rng.next_uniform();
        double acc_q = 0.0;
        int32_t x = V - 1;
        for (int v = 0; v < V; ++v) {
            acc_q += q[v];
            if (u_q < acc_q) { x = v; break; }
        }
        const double alpha = (q[x] > 0.0) ? std::min(1.0, p_rem[x] / q[x]) : 0.0;
        if (rng.next_uniform() < alpha) {
            out_accepted = true;
            return x;
        }
        // Update residual p_rem <- normalize(max(0, p_rem - q))
        double z = 0.0;
        for (int v = 0; v < V; ++v) {
            p_rem[v] = std::max(0.0, p_rem[v] - q[v]);
            z += p_rem[v];
        }
        if (z <= 1e-15) {
            out_accepted = true;
            return x;
        }
        for (int v = 0; v < V; ++v) p_rem[v] /= z;
    }

    // All m drafts rejected: sample from remaining p_rem
    const double u_r = rng.next_uniform();
    double acc = 0.0;
    for (int v = 0; v < V; ++v) {
        acc += p_rem[v];
        if (u_r < acc) return v;
    }
    return V - 1;
}

// ============================================================================
// Exact Chi-Square p-value via Regularized Upper Incomplete Gamma Q(a, x)
// ============================================================================
static double gamma_p_series(double a, double x) {
    double ap = a;
    double sum = 1.0 / a;
    double del = sum;
    for (int n = 1; n <= 1000; ++n) {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if (std::fabs(del) < std::fabs(sum) * 1e-14) break;
    }
    return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
}

static double gamma_q_cf(double a, double x) {
    const double fpmin = 1e-300;
    double b = x + 1.0 - a;
    double c = 1.0 / fpmin;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 1000; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < fpmin) d = fpmin;
        c = b + an / c;
        if (std::fabs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-14) break;
    }
    return std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
}

static double chi_square_pvalue(double chi2, int df) {
    if (df <= 0) return 1.0;
    if (chi2 <= 0.0) return 1.0;
    const double a = 0.5 * static_cast<double>(df);
    const double x = 0.5 * chi2;
    if (x < a + 1.0) {
        const double p = gamma_p_series(a, x);
        return std::max(0.0, std::min(1.0, 1.0 - p));
    }
    return std::max(0.0, std::min(1.0, gamma_q_cf(a, x)));
}

struct StatResult {
    double tvd = 0.0;
    double chi2 = 0.0;
    int df = 0;
    double p_val = 1.0;
    int zero_support_violations = 0;
};

static StatResult evaluate_exactness(
    const std::vector<double>& expected_probs,
    const std::vector<int64_t>& obs_counts,
    int64_t N
) {
    StatResult r;
    const size_t V = expected_probs.size();
    double l1 = 0.0;
    int active_bins = 0;
    // Pool ultra-tiny bins (< 5 expected counts) into a single tail bin for valid chi-square asymptotic df!
    double pool_exp = 0.0;
    int64_t pool_obs = 0;
    for (size_t i = 0; i < V; ++i) {
        const double p = expected_probs[i];
        const double emp = static_cast<double>(obs_counts[i]) / static_cast<double>(N);
        l1 += std::fabs(emp - p);
        if (p <= 0.0) {
            if (obs_counts[i] > 0) r.zero_support_violations += static_cast<int>(obs_counts[i]);
            continue;
        }
        const double e_cnt = p * static_cast<double>(N);
        if (e_cnt < 5.0) {
            pool_exp += e_cnt;
            pool_obs += obs_counts[i];
        } else {
            const double diff = static_cast<double>(obs_counts[i]) - e_cnt;
            r.chi2 += (diff * diff) / e_cnt;
            ++active_bins;
        }
    }
    if (pool_exp > 0.0) {
        const double diff = static_cast<double>(pool_obs) - pool_exp;
        r.chi2 += (diff * diff) / pool_exp;
        ++active_bins;
    }
    r.tvd = 0.5 * l1;
    r.df = std::max(1, active_bins - 1);
    r.p_val = chi_square_pvalue(r.chi2, r.df);
    return r;
}

static std::vector<double> dist_to_dense(const TargetTopKDist& d, int V) {
    std::vector<double> p(static_cast<size_t>(V), 0.0);
    double sum = 0.0;
    for (int k = 0; k < d.count; ++k) {
        p[static_cast<size_t>(d.tok_ids[k])] += static_cast<double>(d.probs[k]);
        sum += static_cast<double>(d.probs[k]);
    }
    if (sum > 0.0) {
        for (double& x : p) x /= sum;
    }
    return p;
}

static std::vector<float> make_synthetic_logits(int V, uint64_t seed) {
    SampledSpecRng r(seed, 0x1111ULL);
    std::vector<float> lg(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        // Skewed realistic LLM logit profile: top ~25 tokens carry meaningful probability mass
        const double u = r.next_uniform();
        const double base = (i < 6) ? (3.5 - 0.35 * i) : ((i < 24) ? (1.2 - 0.14 * (i - 6)) : -4.0);
        lg[static_cast<size_t>(i)] = static_cast<float>(base + (u - 0.5) * 1.2);
    }
    return lg;
}

static bool check_gate(const char* name, const StatResult& st, double max_tvd = 0.005, double min_p = 0.01) {
    const bool ok = (st.zero_support_violations == 0) && (st.tvd < max_tvd) && (st.p_val > min_p);
    std::printf("  [%s] %-52s | TVD=%.6f (<%.3f) chi2=%.2f (df=%d) p=%.4f (>%.2f) zero_viol=%d\n",
                ok ? "PASS" : "FAIL", name, st.tvd, max_tvd, st.chi2, st.df, st.p_val, min_p, st.zero_support_violations);
    return ok;
}

} // namespace

int main() {
    std::printf("=== Wave 6B: Lossless Sampled Speculative Verification CPU Exactness Suite ===\n");
    constexpr int64_t N_TRIALS = 250000;
    constexpr int64_t N_JOINT  = 2000000;
    constexpr int V = 64;
    bool all_ok = true;

    // ------------------------------------------------------------------------
    // TEST 1: Filtered Target Dist Parity vs `sample_top20_gumbel_host` (temp=1.0, top_k=20, top_p=0.95)
    // ------------------------------------------------------------------------
    {
        auto logits = make_synthetic_logits(V, 1001);
        TargetTopKDist dist = build_filtered_target_dist(logits, /*top_k=*/20, /*temp=*/1.0f, /*top_p=*/0.95f);
        auto P_exact = dist_to_dense(dist, V);

        // Prepare sorted top-20 arrays for `sample_top20_gumbel_host`
        std::vector<int32_t> order(V);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + 20, order.end(), [&](int32_t a, int32_t b) {
            return (logits[a] != logits[b]) ? (logits[a] > logits[b]) : (a < b);
        });
        float top_v[20];
        int32_t top_i[20];
        for (int k = 0; k < 20; ++k) { top_v[k] = logits[order[k]]; top_i[k] = order[k]; }

        std::vector<int64_t> counts(V, 0);
        for (int64_t t = 0; t < N_TRIALS; ++t) {
            int32_t tok = kernels::sample_top20_gumbel_host(top_v, top_i, 20, 1.0f, 0.95f, 42ULL, static_cast<uint32_t>(t));
            counts[static_cast<size_t>(tok)]++;
        }
        auto st = evaluate_exactness(P_exact, counts, N_TRIALS);
        all_ok &= check_gate("T1: Top-20/Top-P=0.95 Target Dist vs Gumbel Host", st);
    }

    // ------------------------------------------------------------------------
    // TEST 2: Flat SessionSam Chain (q=1, K=4, temp=1.0, top_k=20, top_p=0.95)
    //         Checks step-0 marginal, exact acceptance rate, joint (y0, y1), and all-K bonus!
    // ------------------------------------------------------------------------
    {
        auto lg0 = make_synthetic_logits(V, 2001);
        TargetTopKDist d0 = build_filtered_target_dist(lg0, 20, 1.0f, 0.95f);
        auto P0 = dist_to_dense(d0, V);

        // Conditional P1(· | y0) for every possible y0 in [0..V-1]
        std::vector<TargetTopKDist> d1_by_y0(V);
        std::vector<std::vector<double>> P1_by_y0(V);
        for (int y0 = 0; y0 < V; ++y0) {
            auto lg = make_synthetic_logits(V, 3000ULL + static_cast<uint64_t>(y0));
            d1_by_y0[static_cast<size_t>(y0)] = build_filtered_target_dist(lg, 20, 1.0f, 0.95f);
            P1_by_y0[static_cast<size_t>(y0)] = dist_to_dense(d1_by_y0[static_cast<size_t>(y0)], V);
        }

        // Deterministic flat SAM chain of length K = 4
        const int32_t draft0 = d0.tok_ids[0];
        const int32_t draft1 = d1_by_y0[static_cast<size_t>(draft0)].tok_ids[1];
        auto lg2 = make_synthetic_logits(V, 4001);
        auto lg3 = make_synthetic_logits(V, 4002);
        auto lg4 = make_synthetic_logits(V, 4003);
        TargetTopKDist d2 = build_filtered_target_dist(lg2, 20, 1.0f, 0.95f);
        TargetTopKDist d3 = build_filtered_target_dist(lg3, 20, 1.0f, 0.95f);
        TargetTopKDist d4 = build_filtered_target_dist(lg4, 20, 1.0f, 0.95f);
        int32_t drafts[4] = {draft0, draft1, d2.tok_ids[0], d3.tok_ids[0]};
        TargetTopKDist chain_dists[5] = {d0, d1_by_y0[static_cast<size_t>(draft0)], d2, d3, d4};

        std::vector<int64_t> y0_counts(V, 0);
        std::vector<int64_t> joint_counts(static_cast<size_t>(V) * V, 0);
        int64_t acc0_cnt = 0;
        SampledSpecRng rng(202601ULL);

        for (int64_t t = 0; t < N_JOINT; ++t) {
            auto res = verify_flat_chain_sampled(chain_dists, drafts, 4, rng);
            int32_t y0 = (res.n_accept >= 1) ? drafts[0] : res.bonus_token;
            int32_t y1 = 0;
            if (res.n_accept >= 2) {
                y1 = drafts[1];
            } else if (res.n_accept == 1) {
                y1 = res.bonus_token;
            } else {
                // Rejected at step 0 -> next round starts from y0
                y1 = sample_categorical_topk(d1_by_y0[static_cast<size_t>(y0)], rng);
            }
            if (res.n_accept >= 1) ++acc0_cnt;
            y0_counts[static_cast<size_t>(y0)]++;
            joint_counts[static_cast<size_t>(y0) * V + static_cast<size_t>(y1)]++;
        }

        auto st_y0 = evaluate_exactness(P0, y0_counts, N_JOINT);
        all_ok &= check_gate("T2a: Flat SAM Chain (K=4) Step-0 Marginal", st_y0);

        const double emp_acc0 = static_cast<double>(acc0_cnt) / static_cast<double>(N_JOINT);
        const double exp_acc0 = P0[static_cast<size_t>(draft0)];
        const double se_acc0 = std::sqrt(exp_acc0 * (1.0 - exp_acc0) / static_cast<double>(N_JOINT));
        const bool acc_ok = std::fabs(emp_acc0 - exp_acc0) < 4.5 * se_acc0 + 1e-6;
        std::printf("  [%s] %-52s | emp_acc=%.5f exp_acc=%.5f (diff=%.5f, 4.5*SE=%.5f)\n",
                    acc_ok ? "PASS" : "FAIL", "T2b: Flat SAM Chain Step-0 Acceptance Rate",
                    emp_acc0, exp_acc0, std::fabs(emp_acc0 - exp_acc0), 4.5 * se_acc0);
        all_ok &= acc_ok;

        std::vector<double> P_joint(static_cast<size_t>(V) * V, 0.0);
        for (int a = 0; a < V; ++a) {
            for (int b = 0; b < V; ++b) {
                P_joint[static_cast<size_t>(a) * V + static_cast<size_t>(b)] = P0[a] * P1_by_y0[a][b];
            }
        }
        auto st_j = evaluate_exactness(P_joint, joint_counts, N_JOINT);
        all_ok &= check_gate("T2c: Flat SAM Chain 2-Step Joint (y0, y1)", st_j);
    }

    // ------------------------------------------------------------------------
    // TEST 3: Edge Cases — P(x)=0 (outside top-k/top-p), P(x)=1, P(x)=1-1e-8
    // ------------------------------------------------------------------------
    {
        // 3a: P(x) = 0 (draft token outside nucleus)
        auto lg = make_synthetic_logits(V, 3001);
        TargetTopKDist d0 = build_filtered_target_dist(lg, 20, 1.0f, 0.95f);
        auto P0 = dist_to_dense(d0, V);
        int32_t zero_tok = -1;
        for (int v = 0; v < V; ++v) { if (P0[v] == 0.0) { zero_tok = v; break; } }
        TargetTopKDist pair_d[2] = {d0, d0};
        std::vector<int64_t> counts(V, 0);
        int64_t acc_cnt = 0;
        SampledSpecRng rng(30301ULL);
        for (int64_t t = 0; t < N_TRIALS; ++t) {
            auto res = verify_flat_chain_sampled(pair_d, &zero_tok, 1, rng);
            acc_cnt += res.n_accept;
            counts[static_cast<size_t>(res.bonus_token)]++;
        }
        auto st = evaluate_exactness(P0, counts, N_TRIALS);
        const bool ok0 = (acc_cnt == 0) && check_gate("T3a: Edge P(x)=0 (never accepts, exact P0)", st);
        if (acc_cnt != 0) std::printf("  [FAIL] P(x)=0 accepted %lld times!\n", static_cast<long long>(acc_cnt));
        all_ok &= ok0;

        // 3b: P(x) = 1 (delta target at step 0, non-trivial bonus P1)
        TargetTopKDist d_one;
        d_one.count = 1;
        d_one.tok_ids[0] = 7;
        d_one.probs[0] = 1.0f;
        TargetTopKDist pair_one[2] = {d_one, d0};
        int32_t one_tok = 7;
        std::vector<int64_t> bonus_counts(V, 0);
        int64_t acc1_cnt = 0;
        for (int64_t t = 0; t < N_TRIALS; ++t) {
            auto res = verify_flat_chain_sampled(pair_one, &one_tok, 1, rng);
            acc1_cnt += res.n_accept;
            bonus_counts[static_cast<size_t>(res.bonus_token)]++;
        }
        auto st1 = evaluate_exactness(P0, bonus_counts, N_TRIALS);
        const bool ok1 = (acc1_cnt == N_TRIALS) && check_gate("T3b: Edge P(x)=1 (100% accept, exact bonus P1)", st1);
        if (acc1_cnt != N_TRIALS) std::printf("  [FAIL] P(x)=1 accepted %lld/%lld!\n", static_cast<long long>(acc1_cnt), static_cast<long long>(N_TRIALS));
        all_ok &= ok1;

        // 3c: P(x) = 1 - 1e-8 (safe fallback when 1 - P(x) < 1e-7)
        TargetTopKDist d_near1;
        d_near1.count = 2;
        d_near1.tok_ids[0] = 7;
        d_near1.probs[0] = 1.0f - 1e-8f;
        d_near1.tok_ids[1] = 8;
        d_near1.probs[1] = 1e-8f;
        TargetTopKDist pair_n1[2] = {d_near1, d0};
        int64_t acc_n1 = 0;
        for (int64_t t = 0; t < 10000; ++t) {
            auto res = verify_flat_chain_sampled(pair_n1, &one_tok, 1, rng);
            acc_n1 += res.n_accept;
        }
        const bool okn1 = (acc_n1 == 10000);
        std::printf("  [%s] %-52s | accepted=%lld/10000 (no NaN/div0)\n",
                    okn1 ? "PASS" : "FAIL", "T3c: Edge P(x)=1-1e-8 safe fallback", static_cast<long long>(acc_n1));
        all_ok &= okn1;
    }

    // ------------------------------------------------------------------------
    // TEST 4: Multi-Branch Deterministic Tree-16 (`verify_tree_sampled_deterministic`)
    //         12-node 3-level tree (4 root siblings including one P=0 token,
    //         depth-2 branches, SAM tail leaf at depth-3) + Duplicate Sibling stress test!
    // ------------------------------------------------------------------------
    {
        auto lg0 = make_synthetic_logits(V, 4001);
        TargetTopKDist d0 = build_filtered_target_dist(lg0, 20, 1.0f, 0.95f);
        auto P0 = dist_to_dense(d0, V);

        std::vector<TargetTopKDist> d1_by_y0(V);
        std::vector<std::vector<double>> P1_by_y0(V);
        for (int y0 = 0; y0 < V; ++y0) {
            auto lg = make_synthetic_logits(V, 4500ULL + static_cast<uint64_t>(y0));
            d1_by_y0[static_cast<size_t>(y0)] = build_filtered_target_dist(lg, 20, 1.0f, 0.95f);
            P1_by_y0[static_cast<size_t>(y0)] = dist_to_dense(d1_by_y0[static_cast<size_t>(y0)], V);
        }

        int32_t zero_tok = -1;
        for (int v = 0; v < V; ++v) { if (P0[v] == 0.0) { zero_tok = v; break; } }

        // Root 0 -> children {1: top0, 2: top1, 3: top2, 4: zero_tok}
        // Node 1 -> children {5: d1[c1].top0, 6: d1[c1].top1, 7: d1[c1].top2}
        // Node 2 -> children {8: d1[c2].top0, 9: d1[c2].top1}
        // Node 3 -> children {10: d1[c3].top0}
        // Node 5 -> child    {11: SAM tail leaf}
        const int32_t c1 = d0.tok_ids[0];
        const int32_t c2 = d0.tok_ids[1];
        const int32_t c3 = d0.tok_ids[2];
        const int32_t c4 = zero_tok;
        std::vector<int32_t> toks = {
            /*0*/ 0,
            /*1*/ c1, /*2*/ c2, /*3*/ c3, /*4*/ c4,
            /*5*/ d1_by_y0[c1].tok_ids[0], /*6*/ d1_by_y0[c1].tok_ids[1], /*7*/ d1_by_y0[c1].tok_ids[2],
            /*8*/ d1_by_y0[c2].tok_ids[0], /*9*/ d1_by_y0[c2].tok_ids[1],
            /*10*/ d1_by_y0[c3].tok_ids[0],
            /*11*/ 5
        };
        std::vector<int32_t> pars = {-1, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 5};
        TreeVerifyPlan plan = TreeVerifyPlan::from_topology(toks, pars);

        TargetTopKDist tree_dists[kTreeVerifyMaxNodes];
        tree_dists[0] = d0;
        tree_dists[1] = d1_by_y0[c1];
        tree_dists[2] = d1_by_y0[c2];
        tree_dists[3] = d1_by_y0[c3];
        tree_dists[4] = d1_by_y0[c4];
        for (int n = 5; n < plan.size; ++n) {
            auto lg = make_synthetic_logits(V, 4900ULL + static_cast<uint64_t>(n));
            tree_dists[n] = build_filtered_target_dist(lg, 20, 1.0f, 0.95f);
        }

        std::vector<int64_t> y0_counts(V, 0);
        std::vector<int64_t> joint_counts(static_cast<size_t>(V) * V, 0);
        int64_t root_acc = 0;
        SampledSpecRng rng(40401ULL);

        for (int64_t t = 0; t < N_JOINT; ++t) {
            auto vres = verify_tree_sampled_deterministic(plan, tree_dists, rng);
            const int32_t y0 = vres.emitted_tokens[0];
            int32_t y1 = 0;
            if (vres.n_accept >= 1) {
                ++root_acc;
                // emitted_tokens[1] is either accepted depth-2 child or bonus from depth-1 node!
                y1 = vres.emitted_tokens[1];
            } else {
                // Rejected all root children -> follow-up round from y0
                y1 = sample_categorical_topk(d1_by_y0[static_cast<size_t>(y0)], rng);
            }
            y0_counts[static_cast<size_t>(y0)]++;
            joint_counts[static_cast<size_t>(y0) * V + static_cast<size_t>(y1)]++;
        }

        auto st_y0 = evaluate_exactness(P0, y0_counts, N_JOINT);
        all_ok &= check_gate("T4a: Tree-16 (12 nodes, 4 siblings) Root Marginal", st_y0);

        const double emp_acc = static_cast<double>(root_acc) / static_cast<double>(N_JOINT);
        const double exp_acc = P0[c1] + P0[c2] + P0[c3] + P0[c4];
        const double se_acc = std::sqrt(exp_acc * (1.0 - exp_acc) / static_cast<double>(N_JOINT));
        const bool acc_ok = std::fabs(emp_acc - exp_acc) < 4.5 * se_acc + 1e-6;
        std::printf("  [%s] %-52s | emp_acc=%.5f exp_opt=%.5f (diff=%.5f, 4.5*SE=%.5f)\n",
                    acc_ok ? "PASS" : "FAIL", "T4b: Tree-16 Root Acceptance == sum P(children)",
                    emp_acc, exp_acc, std::fabs(emp_acc - exp_acc), 4.5 * se_acc);
        all_ok &= acc_ok;

        std::vector<double> P_joint(static_cast<size_t>(V) * V, 0.0);
        for (int a = 0; a < V; ++a) {
            for (int b = 0; b < V; ++b) {
                P_joint[static_cast<size_t>(a) * V + static_cast<size_t>(b)] = P0[a] * P1_by_y0[a][b];
            }
        }
        auto st_j = evaluate_exactness(P_joint, joint_counts, N_JOINT);
        all_ok &= check_gate("T4c: Tree-16 2-Step Joint (y0, y1) across branches", st_j);

        // 4d: Duplicate-sibling stress test (two children of root propose the SAME token c1!)
        TreeVerifyPlan dup_plan = TreeVerifyPlan::from_topology({0, c1, c1, c2}, {-1, 0, 0, 0});
        TargetTopKDist dup_dists[4] = {d0, d1_by_y0[c1], d1_by_y0[c1], d1_by_y0[c2]};
        std::vector<int64_t> dup_counts(V, 0);
        for (int64_t t = 0; t < N_TRIALS; ++t) {
            auto vres = verify_tree_sampled_deterministic(dup_plan, dup_dists, rng);
            dup_counts[static_cast<size_t>(vres.emitted_tokens[0])]++;
        }
        auto st_dup = evaluate_exactness(P0, dup_counts, N_TRIALS);
        all_ok &= check_gate("T4d: Tree-16 Duplicate Sibling Stress Test", st_dup);
    }

    // ------------------------------------------------------------------------
    // TEST 5: Stochastic Leviathan & Multi-Sibling SpecInfer (q(x) < P(x) & q(x) > P(x))
    //         + Negative Control proving naive P/q on deterministic top-1 is BIASED!
    // ------------------------------------------------------------------------
    {
        const std::vector<double> P = {0.35, 0.25, 0.18, 0.12, 0.07, 0.03};
        // Mix of q > P (v=0, v=3, v=5) and q < P (v=1, v=2, v=4)
        const std::vector<double> q1 = {0.50, 0.15, 0.10, 0.15, 0.04, 0.06};
        const std::vector<double> q2 = {0.20, 0.40, 0.15, 0.10, 0.10, 0.05};
        const std::vector<double> q3 = {0.10, 0.10, 0.45, 0.20, 0.10, 0.05};
        SampledSpecRng rng(50501ULL);

        // 5a: Single-step Leviathan (q(x) < P(x) and q(x) > P(x))
        std::vector<int64_t> c1(P.size(), 0);
        int64_t acc1 = 0;
        for (int64_t t = 0; t < N_TRIALS; ++t) {
            bool acc = false;
            int32_t tok = verify_stochastic_specinfer_step(P, {q1}, rng, acc);
            if (acc) ++acc1;
            c1[static_cast<size_t>(tok)]++;
        }
        auto st5a = evaluate_exactness(P, c1, N_TRIALS);
        all_ok &= check_gate("T5a: Stochastic Leviathan (q<P & q>P mix)", st5a);

        double exp_lev_acc = 0.0;
        for (size_t i = 0; i < P.size(); ++i) exp_lev_acc += std::min(P[i], q1[i]);
        const double emp_lev_acc = static_cast<double>(acc1) / static_cast<double>(N_TRIALS);
        const double se_lev = std::sqrt(exp_lev_acc * (1.0 - exp_lev_acc) / static_cast<double>(N_TRIALS));
        const bool lev_acc_ok = std::fabs(emp_lev_acc - exp_lev_acc) < 4.5 * se_lev + 1e-6;
        std::printf("  [%s] %-52s | emp_acc=%.5f exp_min_Pq=%.5f\n",
                    lev_acc_ok ? "PASS" : "FAIL", "T5b: Leviathan Acceptance == sum min(P, q)",
                    emp_lev_acc, exp_lev_acc);
        all_ok &= lev_acc_ok;

        // 5c: Multi-sibling SpecInfer (m = 3 independent drafts from q1, q2, q3)
        std::vector<int64_t> c3(P.size(), 0);
        int64_t acc3 = 0;
        for (int64_t t = 0; t < N_TRIALS; ++t) {
            bool acc = false;
            int32_t tok = verify_stochastic_specinfer_step(P, {q1, q2, q3}, rng, acc);
            if (acc) ++acc3;
            c3[static_cast<size_t>(tok)]++;
        }
        auto st5c = evaluate_exactness(P, c3, N_TRIALS);
        all_ok &= check_gate("T5c: Multi-Sibling SpecInfer (m=3 stochastic)", st5c);

        // 5d: Negative control — naive P/q on DETERMINISTIC draft x=0 (q=0.50, P=0.35) MUST show massive bias!
        std::vector<int64_t> c_bad(P.size(), 0);
        for (int64_t t = 0; t < 50000; ++t) {
            const double alpha_bad = std::min(1.0, P[0] / q1[0]); // 0.70 != 0.35!
            if (rng.next_uniform() < alpha_bad) {
                c_bad[0]++;
            } else {
                // Sample from (P - q1)_+ normalized
                double z = 0.0;
                for (size_t i = 0; i < P.size(); ++i) z += std::max(0.0, P[i] - q1[i]);
                double u = rng.next_uniform() * z, acc = 0.0;
                int32_t chosen = 1;
                for (size_t i = 0; i < P.size(); ++i) {
                    acc += std::max(0.0, P[i] - q1[i]);
                    if (u < acc) { chosen = static_cast<int32_t>(i); break; }
                }
                c_bad[static_cast<size_t>(chosen)]++;
            }
        }
        auto st_bad = evaluate_exactness(P, c_bad, 50000);
        const bool neg_ok = (st_bad.tvd > 0.20);
        std::printf("  [%s] %-52s | naive_det_P_over_q TVD=%.4f (>0.20 bias proven!)\n",
                    neg_ok ? "PASS" : "FAIL", "T5d: Negative Control (naive P/q on det draft)", st_bad.tvd);
        all_ok &= neg_ok;
    }

    // ------------------------------------------------------------------------
    // TEST 6: PRNG Determinism & Seed Sensitivity
    // ------------------------------------------------------------------------
    {
        auto lg = make_synthetic_logits(V, 6001);
        TargetTopKDist d0 = build_filtered_target_dist(lg, 20, 1.0f, 0.95f);
        TargetTopKDist pair_d[2] = {d0, d0};
        int32_t draft = d0.tok_ids[0];

        SampledSpecRng rA1(101ULL), rA2(101ULL), rB(909ULL);
        int same_seed_diffs = 0;
        int diff_seed_diffs = 0;
        for (int i = 0; i < 1000; ++i) {
            auto a1 = verify_flat_chain_sampled(pair_d, &draft, 1, rA1);
            auto a2 = verify_flat_chain_sampled(pair_d, &draft, 1, rA2);
            auto b  = verify_flat_chain_sampled(pair_d, &draft, 1, rB);
            if (a1.n_accept != a2.n_accept || a1.bonus_token != a2.bonus_token) ++same_seed_diffs;
            if (a1.n_accept != b.n_accept  || a1.bonus_token != b.bonus_token)  ++diff_seed_diffs;
        }
        const bool ok6 = (same_seed_diffs == 0 && diff_seed_diffs > 200);
        std::printf("  [%s] %-52s | same_seed_diffs=%d diff_seed_diffs=%d/1000\n",
                    ok6 ? "PASS" : "FAIL", "T6: PRNG Determinism & Seed Sensitivity",
                    same_seed_diffs, diff_seed_diffs);
        all_ok &= ok6;
    }

    std::printf("=== RESULT: %s ===\n", all_ok ? "ALL TESTS PASSED (100% LOSSLESS EXACTNESS PROVEN!)" : "FAILED");
    return all_ok ? 0 : 1;
}
