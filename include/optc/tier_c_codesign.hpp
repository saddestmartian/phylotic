#pragma once
// ============================================================================
// Track B Rank 7 (B8): Tier C Base-Model Co-Design Engine Telemetry & Hooks
//   Zero-overhead opt-in runtime primitives (0 B hot-path impact when OFF):
//     1) Sticky-Router `|U_T|` Unique-Expert & Consecutive-Token Jaccard Telemetry
//        (`OPTC_STICKY_ROUTER_TELEMETRY=1`): measures live expert sprawl `|U_T|`
//        across T-token speculative verify blocks (`1..32`) directly on GPU.
//     2) Ansible Skip-Block Runtime Mask & Per-Token Entropy Gate Predicate
//        (`OPTC_ANSIBLE_SKIP_BLOCK_MASK`): extends B5 `LoopGateConfig` with a
//        64-bit layer-block skip mask + entropy threshold emitting GPU 0/1
//        conditional predicates (`cudaGraphSetConditional`-compatible).
// ============================================================================

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace optc {
namespace tier_c {

struct StickyRouterTelemetry {
    uint32_t unique_experts;   // |U_T|: count of distinct experts routed in [0..T-1]
    uint32_t total_slots;      // T * top_k
    float    mean_jaccard;     // Mean consecutive-token Jaccard overlap |E_t n E_{t-1}| / |E_t u E_{t-1}|
    float    hbm_traffic_ratio;// |U_T| / min(E, T * top_k) (lower = stickier router = less MoE weight HBM!)
};

struct AnsibleSkipBlockConfig {
    uint64_t skip_block_mask     = 0ULL;  // Bit l == 1 -> layer/block l eligible for dynamic skip
    float    entropy_threshold   = 0.35f; // Skip eligible blocks when token entropy <= threshold
    bool     enabled             = false;
};

inline bool sticky_router_telemetry_enabled() noexcept {
    static bool en = [] {
        const char* e = std::getenv("OPTC_STICKY_ROUTER_TELEMETRY");
        return (e != nullptr && e[0] != '\0' && e[0] != '0' && e[0] != 'f' && e[0] != 'F' && e[0] != 'n' && e[0] != 'N');
    }();
    return en;
}

inline AnsibleSkipBlockConfig ansible_skip_block_config_from_env() noexcept {
    AnsibleSkipBlockConfig cfg;
    const char* m = std::getenv("OPTC_ANSIBLE_SKIP_BLOCK_MASK");
    if (m != nullptr && m[0] != '\0') {
        cfg.skip_block_mask = std::strtoull(m, nullptr, 0);
        cfg.enabled = (cfg.skip_block_mask != 0ULL);
    }
    const char* th = std::getenv("OPTC_ANSIBLE_SKIP_ENTROPY_THR");
    if (th != nullptr && th[0] != '\0') {
        const float v = static_cast<float>(std::atof(th));
        if (v >= 0.0f && v <= 10.0f) cfg.entropy_threshold = v;
    }
    return cfg;
}

#ifdef __CUDACC__
// Single-CTA GPU kernel computing exact `|U_T|` unique routed experts & mean consecutive
// Jaccard stickiness from `topk_ids[T, top_k]` (supports up to E <= 512 experts, T <= 64).
static __global__ void sticky_router_telemetry_kernel(
    const int32_t* __restrict__ topk_ids, // [T, top_k]
    int32_t T,
    int32_t top_k,
    int32_t n_experts,
    StickyRouterTelemetry* __restrict__ out
) {
    __shared__ uint32_t s_seen[16]; // 512-bit expert presence bitmap
    const int tid = threadIdx.x;
    if (tid < 16) s_seen[tid] = 0u;
    __syncthreads();

    const int64_t total = (T > 0 && top_k > 0) ? (static_cast<int64_t>(T) * top_k) : 0;
    for (int64_t i = tid; i < total; i += blockDim.x) {
        const int32_t e = topk_ids[i];
        if (e >= 0 && e < 512) {
            atomicOr(&s_seen[e >> 5], 1u << (e & 31));
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t uniq = 0u;
        #pragma unroll
        for (int w = 0; w < 16; ++w) uniq += __popc(s_seen[w]);

        float j_sum = 0.0f;
        if (T > 1 && top_k > 0) {
            for (int t = 1; t < T; ++t) {
                int inter = 0, u_cur = 0, u_prev = 0;
                const int32_t* cur  = topk_ids + static_cast<int64_t>(t) * top_k;
                const int32_t* prev = topk_ids + static_cast<int64_t>(t - 1) * top_k;
                for (int a = 0; a < top_k; ++a) {
                    const int32_t ea = cur[a];
                    if (ea < 0) continue;
                    bool dup = false;
                    for (int p = 0; p < a; ++p) if (cur[p] == ea) { dup = true; break; }
                    if (dup) continue;
                    ++u_cur;
                    for (int b = 0; b < top_k; ++b) {
                        if (prev[b] == ea) { ++inter; break; }
                    }
                }
                for (int b = 0; b < top_k; ++b) {
                    const int32_t eb = prev[b];
                    if (eb < 0) continue;
                    bool dup = false;
                    for (int p = 0; p < b; ++p) if (prev[p] == eb) { dup = true; break; }
                    if (!dup) ++u_prev;
                }
                const int uni = u_cur + u_prev - inter;
                j_sum += (uni > 0) ? (static_cast<float>(inter) / static_cast<float>(uni)) : 0.0f;
            }
        }
        const int64_t denom = (static_cast<int64_t>(n_experts) < total) ? static_cast<int64_t>(n_experts) : total;
        out->unique_experts    = uniq;
        out->total_slots       = static_cast<uint32_t>(total);
        out->mean_jaccard      = (T <= 0 || top_k <= 0) ? 0.0f : ((T > 1) ? (j_sum / static_cast<float>(T - 1)) : 1.0f);
        out->hbm_traffic_ratio = (denom > 0) ? (static_cast<float>(uniq) / static_cast<float>(denom)) : 0.0f;
    }
}

// Evaluates Ansible Skip-Block predicate per layer `l in [0..n_layers-1]` for a batch's max token entropy.
// Writes `run_layer_pred[l] = 0` (skip!) iff block `l` is marked skippable AND `max_entropy <= threshold`,
// else `1` (execute!). Fails CLOSED (runs all layers) on NaN/Inf entropy and supports any `n_layers`.
static __global__ void ansible_skip_block_eval_kernel(
    const float* __restrict__ token_entropies, // [T]
    int32_t T,
    uint64_t skip_block_mask,
    float entropy_threshold,
    int32_t n_layers,
    uint32_t* __restrict__ run_layer_pred      // [n_layers] 1=run, 0=skip
) {
    __shared__ float s_max_ent;
    if (threadIdx.x == 0) {
        float mx = 0.0f;
        for (int t = 0; t < T; ++t) {
            const float e = token_entropies[t];
            if (isnan(e)) { mx = __int_as_float(0x7f800000); break; }
            if (e > mx) mx = e;
        }
        s_max_ent = mx;
    }
    __syncthreads();

    for (int l = threadIdx.x; l < n_layers; l += blockDim.x) {
        const bool eligible = (l < 64) && (((skip_block_mask >> l) & 1ULL) != 0ULL);
        const bool skip_now = eligible && !isnan(s_max_ent) && (s_max_ent <= entropy_threshold);
        run_layer_pred[l] = skip_now ? 0u : 1u;
    }
}
#endif // __CUDACC__

// ============================================================================
// P0 Synergy #2 (`B8-0`): Opt-In Mass-Preserving MoE Dynamic Top-P / Rel-W
// Pruning & CUDA-Graph-Safe Live Sticky-Router Accumulator (`0 B` when OFF)
// ============================================================================

#ifdef __CUDACC__
#define OPTC_TIER_C_HD __host__ __device__
#else
#define OPTC_TIER_C_HD
#endif

struct MoeRouterPruneConfig {
    float   topp      = 1.0f; // (0, 1]; >= 1.0 disables Top-P pruning
    float   min_rel_w = 0.0f; // [0, 1); <= 0.0 disables relative-weight pruning
    int32_t min_k     = 0;    // 0 -> auto max(1, K/2) when pruning active; clamped [1, K]
    int32_t min_t     = 2;    // Minimum T to apply pruning (default 2: keep T=1 plain untouched!)

    OPTC_TIER_C_HD inline bool active_for(int T, int K) const noexcept {
        if (T < min_t || K <= 1) return false;
        if (!(topp < 1.0f) && !(min_rel_w > 0.0f)) return false;
        return effective_min_k(K) < K;
    }
    OPTC_TIER_C_HD inline int effective_min_k(int K) const noexcept {
        if (K <= 1) return K;
        const int mk = (min_k > 0) ? min_k : ((K >= 2) ? (K >> 1) : 1);
        return (mk < 1) ? 1 : ((mk > K) ? K : mk);
    }
};

#undef OPTC_TIER_C_HD

namespace detail {

inline bool parse_env_float_strict(const char* name, float& out) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return false;
    if (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(raw, &end);
    if ((errno == ERANGE && v != 0.0) || end == raw) return false;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0' || !std::isfinite(v)) return false;
    const float fv = static_cast<float>(v);
    if (!std::isfinite(fv)) return false;
    out = fv;
    return true;
}

inline bool parse_env_int32_strict(const char* name, int32_t& out) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return false;
    if (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') return false;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (errno == ERANGE || end == raw) return false;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0' || v < -2147483647L || v > 2147483647L) return false;
    out = static_cast<int32_t>(v);
    return true;
}

} // namespace detail

inline float moe_topp_from_env() noexcept {
    float v = 1.0f;
    if (detail::parse_env_float_strict("OPTC_MOE_TOPP", v) && v > 0.0f && v <= 1.0f) {
        return v;
    }
    return 1.0f;
}

inline float moe_min_rel_w_from_env() noexcept {
    float v = 0.0f;
    if (detail::parse_env_float_strict("OPTC_MOE_MIN_REL_W", v) && v >= 0.0f && v < 1.0f) {
        return v;
    }
    return 0.0f;
}

inline int32_t moe_min_k_from_env() noexcept {
    int32_t v = 0;
    if (detail::parse_env_int32_strict("OPTC_MOE_MIN_K", v) && v >= 0 && v <= 64) {
        return v;
    }
    return 0;
}

inline int32_t moe_prune_min_t_from_env() noexcept {
    int32_t v = 2;
    if (detail::parse_env_int32_strict("OPTC_MOE_PRUNE_MIN_T", v) && v >= 1 && v <= 64) {
        return v;
    }
    return 2;
}

inline MoeRouterPruneConfig moe_router_prune_config_from_env() noexcept {
    MoeRouterPruneConfig cfg;
    cfg.topp      = moe_topp_from_env();
    cfg.min_rel_w = moe_min_rel_w_from_env();
    cfg.min_k     = moe_min_k_from_env();
    cfg.min_t     = moe_prune_min_t_from_env();
    return cfg;
}

inline bool sticky_router_telemetry_per_req_enabled() noexcept {
    static bool en = [] {
        const char* e = std::getenv("OPTC_STICKY_ROUTER_TELEMETRY_PER_REQ");
        if (e == nullptr || e[0] == '\0') return true; // Default ON: clean per-request stats
        return !(e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N');
    }();
    return en;
}

struct StickyRouterAccum {
    uint64_t sample_count;        // Total (forward, layer) invocations recorded
    uint64_t sum_tokens;          // Total active tokens T_eff recorded
    uint64_t sum_unique_experts;  // Sum of |U_T|
    uint64_t sum_active_slots;    // Sum of non-pruned slots (topk_ids[i] >= 0)
    uint64_t sum_nominal_slots;   // Sum of T_eff * top_k
    double   sum_jaccard;         // Sum of per-invocation mean consecutive-token Jaccard
    double   sum_hbm_ratio;       // Sum of |U_T| / min(E, T_eff * top_k)
};

#ifdef __CUDACC__
// Warp-level fail-closed mass-preserving Dynamic Top-P + Relative-Weight Tail-Expert Pruning
// for strictly descending Softmax Top-K lanes `0..K-1` (`K <= 16`).
//   - If `row_nonfinite` is true, or any `my_w` is non-finite/negative, or `w_sum <= 1e-12f`:
//     FAILS CLOSED (keeps all `K` slots with finite normalized weights, zero NaNs!).
//   - Otherwise computes nucleus exclusive prefix mass `cum_prev`, keeps lane `j < K` iff
//     `(j < eff_min_k) || ((topp >= 1.0f || cum_prev < topp) && (min_rel_w <= 0.0f || w_norm >= min_rel_w * w_max))`,
//     and renormalizes kept weights so `sum_{kept} cw_out == 1.0f` (pruned slots get `cw_out = 0.0f`).
__device__ __forceinline__ void moe_prune_softmax_topk_warp(
    int lane,
    float my_w,
    float w_sum,
    int K,
    float topp,
    float min_rel_w,
    int eff_min_k,
    bool row_nonfinite,
    bool& keep_out,
    float& cw_out
) {
    const bool lane_bad = (lane < K) && (!isfinite(my_w) || my_w < 0.0f);
    const bool any_bad  = row_nonfinite || (__ballot_sync(0xffffffffu, lane_bad) != 0u)
                       || !isfinite(w_sum) || (w_sum <= 1e-12f);

    if (any_bad) {
        const float safe_p = (lane < K && isfinite(my_w) && my_w >= 0.0f) ? my_w : 0.0f;
        float safe_sum = safe_p;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            safe_sum += __shfl_xor_sync(0xffffffffu, safe_sum, off);
        }
        keep_out = (lane < K);
        cw_out   = (lane < K)
            ? ((isfinite(safe_sum) && safe_sum > 1e-20f)
                   ? (safe_p / (safe_sum + 1e-20f))
                   : (1.0f / static_cast<float>(K)))
            : 0.0f;
        return;
    }

    const float inv_w_all = 1.0f / fmaxf(w_sum, 1e-9f);
    const float w_norm    = (lane < K) ? (my_w * inv_w_all) : 0.0f;

    float cum = w_norm;
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
        const float up = __shfl_up_sync(0xffffffffu, cum, off);
        if (lane >= off) cum += up;
    }
    const float cum_prev = cum - w_norm;
    const float w_max    = __shfl_sync(0xffffffffu, w_norm, 0);

    const bool keep_topp = (topp >= 1.0f) || (cum_prev < topp);
    const bool keep_rel  = (min_rel_w <= 0.0f) || (w_norm >= min_rel_w * w_max);
    const bool keep      = (lane < K) && ((lane < eff_min_k) || (keep_topp && keep_rel));

    float s_keep = keep ? my_w : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        s_keep += __shfl_xor_sync(0xffffffffu, s_keep, off);
    }

    if (!isfinite(s_keep) || s_keep <= 1e-12f) {
        keep_out = (lane < K);
        cw_out   = (lane < K) ? w_norm : 0.0f;
        return;
    }
    keep_out = keep;
    cw_out   = keep ? (my_w / s_keep) : 0.0f;
}

// Single-CTA CUDA-Graph-safe accumulator kernel (`<<<1, 128>>>`, `0 B` spills, `64 B` SMEM).
// Supports up to `E <= 512`, pruned slots (`e < 0`), and dynamic GPU `d_active_T` row counts.
static __global__ __launch_bounds__(128, 4)
void sticky_router_telemetry_accum_kernel(
    const int32_t* __restrict__ topk_ids,    // [T, top_k] (-1 for pruned slots)
    int32_t T,
    int32_t top_k,
    int32_t n_experts,
    const int32_t* __restrict__ d_active_T,  // optional GPU active row count (nullptr -> T)
    StickyRouterAccum* __restrict__ accum
) {
    __shared__ uint32_t s_seen[16]; // Exact 64 B SMEM (512-bit expert presence bitmap)
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    if (tid < 16) s_seen[tid] = 0u;
    __syncthreads();

    int32_t eff_T = (d_active_T != nullptr) ? __ldg(d_active_T) : T;
    if (eff_T < 0) eff_T = 0;
    if (T < 0) eff_T = 0;
    else if (eff_T > T) eff_T = T;
    if (eff_T <= 0 || top_k <= 0) return;

    const int64_t total = static_cast<int64_t>(eff_T) * top_k;
    const int32_t e_lim = (n_experts < 512) ? n_experts : 512;
    uint32_t local_act  = 0u;
    for (int64_t i = tid; i < total; i += static_cast<int64_t>(blockDim.x)) {
        const int32_t e = topk_ids[i];
        if (e >= 0 && e < e_lim) {
            ++local_act;
            atomicOr(&s_seen[e >> 5], 1u << (e & 31));
        }
    }

    // Warp-reduce active slots -> 4 atomicAdds total (0 extra SMEM!)
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_act += __shfl_down_sync(0xffffffffu, local_act, o);
    }
    if (lane == 0 && local_act > 0u) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->sum_active_slots),
                  static_cast<unsigned long long>(local_act));
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t uniq = 0u;
        #pragma unroll
        for (int w = 0; w < 16; ++w) uniq += __popc(s_seen[w]);

        double j_sum = 0.0;
        if (eff_T > 1) {
            for (int t = 1; t < eff_T; ++t) {
                int inter = 0, u_cur = 0, u_prev = 0;
                const int32_t* cur  = topk_ids + static_cast<int64_t>(t) * top_k;
                const int32_t* prev = topk_ids + static_cast<int64_t>(t - 1) * top_k;
                for (int a = 0; a < top_k; ++a) {
                    const int32_t ea = cur[a];
                    if (ea < 0 || ea >= e_lim) continue;
                    bool dup = false;
                    for (int p = 0; p < a; ++p) if (cur[p] == ea) { dup = true; break; }
                    if (dup) continue;
                    ++u_cur;
                    for (int b = 0; b < top_k; ++b) {
                        if (prev[b] == ea) { ++inter; break; }
                    }
                }
                for (int b = 0; b < top_k; ++b) {
                    const int32_t eb = prev[b];
                    if (eb < 0 || eb >= e_lim) continue;
                    bool dup = false;
                    for (int p = 0; p < b; ++p) if (prev[p] == eb) { dup = true; break; }
                    if (!dup) ++u_prev;
                }
                const int uni = u_cur + u_prev - inter;
                j_sum += (uni > 0) ? (static_cast<double>(inter) / static_cast<double>(uni)) : 0.0;
            }
        }
        const double mean_j = (eff_T > 1) ? (j_sum / static_cast<double>(eff_T - 1)) : 1.0;
        const int64_t denom = (static_cast<int64_t>(n_experts) < total) ? static_cast<int64_t>(n_experts) : total;
        const double hbm_r  = (denom > 0) ? (static_cast<double>(uniq) / static_cast<double>(denom)) : 0.0;

        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->sample_count), 1ULL);
        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->sum_tokens), static_cast<unsigned long long>(eff_T));
        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->sum_unique_experts), static_cast<unsigned long long>(uniq));
        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->sum_nominal_slots), static_cast<unsigned long long>(total));
        atomicAdd(&accum->sum_jaccard, mean_j);
        atomicAdd(&accum->sum_hbm_ratio, hbm_r);
    }
}

inline void launch_sticky_router_telemetry_accum(
    const int32_t* topk_ids,
    int32_t T,
    int32_t top_k,
    int32_t n_experts,
    const int32_t* d_active_T,
    StickyRouterAccum* accum,
    cudaStream_t stream = nullptr
) {
    if (topk_ids == nullptr || accum == nullptr || T <= 0 || top_k <= 0) return;
    sticky_router_telemetry_accum_kernel<<<1, 128, 0, stream>>>(
        topk_ids, T, top_k, n_experts, d_active_T, accum);
}
#endif // __CUDACC__

// ============================================================================
// Opt-In Prefill-Only Adaptive Sparse-MoE Routing (`OPTC_SPARSE_PP_MOE`)
//   Strictly opt-in (default OFF = 0, zero overhead when disabled).
//   Applies ONLY to interior bulk prompt tokens `[sink .. prompt_len - tail)`
//   during long-context prefill (NEVER decode, NEVER spec verify, NEVER sink/tail).
//   Modes:
//     0 = OFF
//     1 = uniform      : drop bulk tokens from top-K -> k_low (renormalized)
//     2 = router_conc  : dynamic Top-P probability mass `tau` with floor `k_low`
//     3 = gdn_beta     : drop bulk tokens with low GDN update-gate `beta_t` to `k_low`
//     4 = hybrid       : protect high `beta_t` tokens; apply `router_conc` to low `beta_t`
// ============================================================================

#ifdef __CUDACC__
#define OPTC_SPARSE_PP_HD __host__ __device__
#else
#define OPTC_SPARSE_PP_HD
#endif

struct SparsePrefillMoePod {
    int32_t      mode         = 0;       // 0=off, 1=uniform, 2=router_conc, 3=gdn_beta, 4=hybrid
    int32_t      k_low        = 4;       // reduced K floor for pruned bulk tokens
    float        tau          = 0.75f;   // router cumulative probability mass threshold (0, 1]
    float        beta_tau     = -1.20f;  // >0: absolute beta threshold; <0: (-beta_tau) * chunk_mean_beta
    int32_t      bulk_beg     = 0;       // chunk-local inclusive start of prunable bulk range
    int32_t      bulk_end     = 0;       // chunk-local exclusive end of prunable bulk range
    float        inv_bulk_len = 0.0f;    // 1.0f / max(1, bulk_end - bulk_beg)
    const float* beta_score   = nullptr; // optional [T] per-token GDN beta magnitude
    const float* beta_sum     = nullptr; // optional [1] sum of beta_score over [bulk_beg, bulk_end)

    OPTC_SPARSE_PP_HD inline bool active(int K) const noexcept {
        return (mode >= 1 && mode <= 4) && (bulk_end > bulk_beg) && (inv_bulk_len > 0.0f)
            && (k_low >= 1) && (k_low < K) && (K <= 16);
    }
};

struct SparsePrefillMoeConfig {
    int32_t mode        = 0;      // 0=off (default), 1=uniform, 2=router_conc, 3=gdn_beta, 4=hybrid
    int32_t k_low       = 4;      // reduced K floor
    float   tau         = 0.75f;  // router_conc Top-P mass threshold
    float   beta_tau    = -1.20f; // >0 absolute, <0 relative multiplier vs chunk mean
    int32_t sink_tokens = 512;    // protected prefix sink tokens [0..sink)
    int32_t tail_tokens = 2048;   // protected suffix query/tail tokens [prompt_len-tail..prompt_len)
    int32_t min_prompt  = 4096;   // minimum total prompt length to activate
    int32_t layer_min   = 0;      // inclusive first eligible layer
    int32_t layer_max   = 0;      // <0 => n_layers + layer_max; 0 => n_layers; >0 => literal exclusive cap
    int32_t qsa_policy  = -1;     // -1=auto, 0=full_k_on_qsa, 1=reuse_prev_gdn_beta, 2=router_conc_on_qsa

    inline bool enabled() const noexcept { return mode >= 1 && mode <= 4; }
    inline bool uses_beta() const noexcept { return mode == 3 || mode == 4; }

    inline bool layer_eligible(int layer_idx, int n_layers) const noexcept {
        if (!enabled() || layer_idx < 0 || layer_idx >= n_layers) return false;
        const int eff_max = (layer_max < 0) ? (n_layers + layer_max)
                          : ((layer_max == 0 || layer_max > n_layers) ? n_layers : layer_max);
        return (layer_idx >= layer_min) && (layer_idx < eff_max);
    }

    inline int effective_qsa_policy() const noexcept {
        if (qsa_policy >= 0 && qsa_policy <= 2) return qsa_policy;
        if (mode == 3) return 1; // gdn_beta: reuse preceding GDN layer's beta salience on QSA layers
        if (mode == 4) return 2; // hybrid: use router_conc on QSA layers
        return 2;
    }

    inline bool chunk_bulk_range(
        int chunk_pos_beg, int T, int total_prompt_len,
        int& out_bulk_beg, int& out_bulk_end
    ) const noexcept {
        out_bulk_beg = 0;
        out_bulk_end = 0;
        if (!enabled() || chunk_pos_beg < 0 || T <= 0 || total_prompt_len < min_prompt) return false;
        const int prot_end = total_prompt_len - tail_tokens;
        if (prot_end <= sink_tokens) return false;
        const int b0 = (sink_tokens > chunk_pos_beg) ? (sink_tokens - chunk_pos_beg) : 0;
        const int b1 = (prot_end - chunk_pos_beg < T) ? (prot_end - chunk_pos_beg) : T;
        if (b1 <= b0) return false;
        out_bulk_beg = b0;
        out_bulk_end = b1;
        return true;
    }

    inline SparsePrefillMoePod build_pod(
        int layer_idx, int n_layers, bool is_gdn_layer, int K,
        int chunk_pos_beg, int T, int total_prompt_len,
        const float* d_beta_score, const float* d_beta_sum, bool beta_valid
    ) const noexcept {
        SparsePrefillMoePod pod{};
        if (!layer_eligible(layer_idx, n_layers)) return pod;
        int b0 = 0, b1 = 0;
        if (!chunk_bulk_range(chunk_pos_beg, T, total_prompt_len, b0, b1)) return pod;
        if (k_low < 1 || k_low >= K) return pod;

        int eff_mode = mode;
        const float* eff_bscore = nullptr;
        const float* eff_bsum   = nullptr;
        if (mode == 3 || mode == 4) {
            if (is_gdn_layer && beta_valid && d_beta_score != nullptr) {
                eff_bscore = d_beta_score;
                eff_bsum   = d_beta_sum;
            } else if (!is_gdn_layer) {
                const int qp = effective_qsa_policy();
                if (qp == 0) {
                    return pod; // keep full K on QSA layers
                } else if (qp == 1 && beta_valid && d_beta_score != nullptr) {
                    eff_bscore = d_beta_score;
                    eff_bsum   = d_beta_sum;
                } else {
                    eff_mode = 2; // router_conc fallback on QSA layers
                }
            } else {
                // GDN layer requested beta but beta buffer unavailable -> fail closed to full K
                return pod;
            }
        }

        pod.mode         = eff_mode;
        pod.k_low        = k_low;
        pod.tau          = tau;
        pod.beta_tau     = beta_tau;
        pod.bulk_beg     = b0;
        pod.bulk_end     = b1;
        pod.inv_bulk_len = 1.0f / static_cast<float>(b1 - b0);
        pod.beta_score   = eff_bscore;
        pod.beta_sum     = eff_bsum;
        return pod;
    }
};

#undef OPTC_SPARSE_PP_HD

namespace detail {

inline bool ascii_ieq_span(const char* beg, const char* end, const char* lit) noexcept {
    while (beg < end && *lit != '\0') {
        char a = *beg++;
        char b = *lit++;
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return (beg == end) && (*lit == '\0');
}

inline int32_t parse_sparse_pp_mode_str(const char* raw) noexcept {
    if (raw == nullptr) return 0;
    const char* b = raw;
    while (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n') ++b;
    const char* e = b;
    while (*e != '\0') ++e;
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) --e;
    if (b == e) return 0;

    if (ascii_ieq_span(b, e, "0") || ascii_ieq_span(b, e, "off") ||
        ascii_ieq_span(b, e, "false") || ascii_ieq_span(b, e, "no")) {
        return 0;
    }
    if (ascii_ieq_span(b, e, "1") || ascii_ieq_span(b, e, "uniform")) return 1;
    if (ascii_ieq_span(b, e, "2") || ascii_ieq_span(b, e, "router_conc") || ascii_ieq_span(b, e, "rconc")) return 2;
    if (ascii_ieq_span(b, e, "3") || ascii_ieq_span(b, e, "gdn_beta") || ascii_ieq_span(b, e, "beta")) return 3;
    if (ascii_ieq_span(b, e, "4") || ascii_ieq_span(b, e, "hybrid")) return 4;
    return 0; // fail closed on unrecognized strings
}

} // namespace detail

inline SparsePrefillMoeConfig sparse_prefill_moe_config_from_env() noexcept {
    SparsePrefillMoeConfig cfg;
    cfg.mode = detail::parse_sparse_pp_mode_str(std::getenv("OPTC_SPARSE_PP_MOE"));
    if (!cfg.enabled()) return cfg;

    int32_t iv = 0;
    float   fv = 0.0f;
    if (detail::parse_env_int32_strict("OPTC_SPARSE_PP_K_LOW", iv) && iv >= 1 && iv <= 16) cfg.k_low = iv;
    if (detail::parse_env_float_strict("OPTC_SPARSE_PP_TAU", fv) && std::isfinite(fv) && fv > 0.0f && fv <= 1.0f) cfg.tau = fv;
    if (detail::parse_env_float_strict("OPTC_SPARSE_PP_BETA_TAU", fv) && std::isfinite(fv) && fv != 0.0f && fv >= -10.0f && fv <= 1.0f) cfg.beta_tau = fv;
    if (detail::parse_env_int32_strict("OPTC_SPARSE_PP_SINK", iv) && iv >= 0 && iv <= 65536) cfg.sink_tokens = iv;
    if (detail::parse_env_int32_strict("OPTC_SPARSE_PP_TAIL", iv) && iv >= 0 && iv <= 65536) cfg.tail_tokens = iv;
    if (detail::parse_env_int32_strict("OPTC_SPARSE_PP_MIN_PROMPT", iv) && iv >= 64) cfg.min_prompt = iv;
    if (detail::parse_env_int32_strict("OPTC_SPARSE_PP_LAYER_MIN", iv) && iv >= 0 && iv <= 256) cfg.layer_min = iv;
    if (detail::parse_env_int32_strict("OPTC_SPARSE_PP_LAYER_MAX", iv) && iv >= -256 && iv <= 256) cfg.layer_max = iv;
    if (detail::parse_env_int32_strict("OPTC_SPARSE_PP_QSA_POLICY", iv) && iv >= -1 && iv <= 2) cfg.qsa_policy = iv;
    return cfg;
}

#ifdef __CUDACC__
// Reduces per-head GDN update gate `beta[tc, Hv]` -> per-token mean magnitude `beta_score[t_off + i]`
// and accumulates bulk-range sum into `beta_sum[0]` (zero SMEM, 0 B spills, <2 us @ T=16384).
static __global__ __launch_bounds__(256, 4)
void sparse_pp_reduce_gdn_beta_kernel(
    const float* __restrict__ beta,       // [tc, Hv]
    float*       __restrict__ beta_score, // [T_chunk] (writes at t_off + i)
    float*       __restrict__ beta_sum,   // [1] optional bulk-range accumulator
    int tc, int Hv, int t_off, int bulk_beg, int bulk_end
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float contrib = 0.0f;
    if (i < tc) {
        const int tg = t_off + i;
        if (Hv <= 0) {
            beta_score[tg] = __int_as_float(0x7fc00000);
        } else {
            const float* row = beta + static_cast<size_t>(i) * Hv;
            float s = 0.0f;
            bool any_nf = false;
            for (int h = 0; h < Hv; ++h) {
                const float v = __ldg(row + h);
                if (!isfinite(v)) {
                    any_nf = true;
                } else {
                    s += v;
                }
            }
            if (any_nf || !isfinite(s)) {
                // Fail closed: mark token NaN so router keeps full K, and exclude from bulk mean sum.
                beta_score[tg] = __int_as_float(0x7fc00000);
            } else {
                const float mean_v = s / static_cast<float>(Hv);
                beta_score[tg] = mean_v;
                if (tg >= bulk_beg && tg < bulk_end) {
                    contrib = mean_v;
                }
            }
        }
    }
    if (beta_sum != nullptr) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            contrib += __shfl_down_sync(0xffffffffu, contrib, o);
        }
        if (lane == 0 && contrib != 0.0f) {
            atomicAdd(beta_sum, contrib);
        }
    }
}

inline void launch_sparse_pp_reduce_gdn_beta(
    const float* beta,
    float* beta_score,
    float* beta_sum,
    int tc, int Hv, int t_off, int bulk_beg, int bulk_end,
    bool reset_sum,
    cudaStream_t stream = nullptr
) {
    if (beta == nullptr || beta_score == nullptr || tc <= 0 || Hv <= 0) return;
    if (reset_sum && beta_sum != nullptr) {
        cudaMemsetAsync(beta_sum, 0, sizeof(float), stream);
    }
    const int blocks = (tc + 255) >> 8;
    sparse_pp_reduce_gdn_beta_kernel<<<blocks, 256, 0, stream>>>(
        beta, beta_score, beta_sum, tc, Hv, t_off, bulk_beg, bulk_end);
}

struct SparsePrefillStatsAccum {
    uint64_t invocations;
    uint64_t sum_active_slots;
    uint64_t sum_nominal_slots;
    uint64_t sum_bulk_tokens;
    uint64_t sum_total_tokens;
};

static __global__ void sparse_pp_stats_accum_kernel(
    const int32_t* __restrict__ d_U_active,
    const int32_t* __restrict__ tok_offsets,
    int32_t T, int32_t K, int32_t bulk_tokens,
    SparsePrefillStatsAccum* __restrict__ accum
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int32_t U = (d_U_active != nullptr) ? *d_U_active : 0;
        const int32_t active_slots = (U >= 0 && tok_offsets != nullptr) ? tok_offsets[U] : 0;
        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->invocations), 1ULL);
        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->sum_active_slots),
                  static_cast<unsigned long long>(active_slots > 0 ? active_slots : 0));
        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->sum_nominal_slots),
                  static_cast<unsigned long long>(T) * static_cast<unsigned long long>(K));
        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->sum_bulk_tokens),
                  static_cast<unsigned long long>(bulk_tokens > 0 ? bulk_tokens : 0));
        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->sum_total_tokens),
                  static_cast<unsigned long long>(T > 0 ? T : 0));
    }
}

inline void launch_sparse_pp_stats_accum(
    const int32_t* d_U_active,
    const int32_t* tok_offsets,
    int32_t T, int32_t K, int32_t bulk_tokens,
    SparsePrefillStatsAccum* accum,
    cudaStream_t stream = nullptr
) {
    if (accum == nullptr || d_U_active == nullptr || tok_offsets == nullptr || T <= 0 || K <= 0) return;
    sparse_pp_stats_accum_kernel<<<1, 1, 0, stream>>>(d_U_active, tok_offsets, T, K, bulk_tokens, accum);
}
#endif // __CUDACC__

namespace detail {

inline bool parse_sparse_pp_bool_str(const char* raw) noexcept {
    if (raw == nullptr) return false;
    const char* b = raw;
    while (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n') ++b;
    const char* e = b;
    while (*e != '\0') ++e;
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) --e;
    return ascii_ieq_span(b, e, "1") || ascii_ieq_span(b, e, "true")
        || ascii_ieq_span(b, e, "on") || ascii_ieq_span(b, e, "yes");
}

} // namespace detail

inline bool sparse_prefill_stats_enabled() noexcept {
    static const bool en = detail::parse_sparse_pp_bool_str(std::getenv("OPTC_SPARSE_PP_STATS"));
    return en;
}

} // namespace tier_c
} // namespace optc
