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

#include <cuda_runtime.h>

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

// Single-CTA GPU kernel computing exact `|U_T|` unique routed experts & mean consecutive
// Jaccard stickiness from `topk_ids[T, top_k]` (supports up to E <= 512 experts, T <= 64).
__global__ void sticky_router_telemetry_kernel(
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
__global__ void ansible_skip_block_eval_kernel(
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
            if (isnan(e)) { mx = INFINITY; break; }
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

} // namespace tier_c
} // namespace optc
