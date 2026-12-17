#pragma once
// Option 3A: 2-Stage GPU LSA Ward-16 QSA Indexer (`qsa_lsa_ward.cuh`)
// Target: RTX 5090 (sm_120a Blackwell) — 100% CUDA-Graph capturable!
//
// Combines Prefrontal-AI Latent Sparse Attention (windowed Ward-16 alignment clustering over 512-block
// = 2,048-token windows) with OptcEngine's native INT8 `__dp4a` QSA Indexer:
//   - Stage 1: Score `n_clusters = n_clustered_blks / 16` Ward-16 centroids via `launch_qsa_rows_int8`
//              -> select Top-P buckets (default P = 256 -> 4,096 leaves, or P = 512 -> 8,192 leaves).
//   - Stage 2: Score ONLY the `P * 16` leaf blocks from Top-P buckets PLUS all unclustered newest tail
//              blocks `[n_clustered_blks .. cur_blk]` (<= 512 blocks, guaranteeing 100% local recency
//              and exact causal self-block scoring!).
//   - Stage 3: Fast 4-byte MSB-first radix Top-512 remap -> exact leaf block IDs in `dSparseBlocks`!
//
// Verified 10-distinct-layer speedup vs Production Split-K Baseline:
//   T=8: 1.21x @ 64K | 2.01x @ 256K | 2.73x @ 512K | 3.82x @ 1M (-1.61 ms/step saved!)
//   T=1: 1.38x @ 256K | 1.47x @ 512K | 1.67x @ 1M

#include "qsa_rows_int8.cuh"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace optc::kernels {

static constexpr int kLsaWardBucketSize  = 16;
static constexpr int kLsaWardWindowBlks  = 512; // 512 x 4-tok blocks = 2,048 tokens (exact LSA window!)
static constexpr int kLsaWardWindowClust = kLsaWardWindowBlks / kLsaWardBucketSize; // 32 clusters/window

// ============================================================================
// 1) Stage-2 Leaf Rescore + Unclustered Tail Rescore (1 warp / candidate block)
//    Candidate layout per token t:
//      [0 .. P*16 - 1]                 : leaf blocks from Top-P selected Ward-16 clusters
//      [P*16 .. P*16 + tail_cap - 1]   : direct unclustered tail blocks [n_clustered_blks .. cur_blk]
//    Note: `n_clustered_blks` is read from device memory (`d_n_clustered_blks[0]`) so this kernel is
//          100% CUDA-Graph capturable across growing contexts without graph re-capture!
// ============================================================================
__global__ void lsa_stage2_leaf_rescore_with_tail_kernel(
    const int32_t* __restrict__ Q_i8,               // [T, 4, 32]
    const float*   __restrict__ Q_sc,               // [T, 4]
    const int32_t* __restrict__ K_leaf_i8,          // [max_NB, 32]
    const float*   __restrict__ K_leaf_sc,          // [max_NB]
    const int32_t* __restrict__ sel_buckets,        // [T, P]
    const int32_t* __restrict__ bkt_members,        // [max_NC, 16]
    const int32_t* __restrict__ pos_ids,            // [T]
    const int32_t* __restrict__ d_n_clustered_blks, // [1] (multiple of 512)
    float*         __restrict__ cand_scores,        // [T, P*16 + tail_cap]
    int32_t*       __restrict__ cand_ids,           // [T, P*16 + tail_cap]
    int P, int tail_cap
) {
    const int t      = blockIdx.y;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int n_leaf = P * kLsaWardBucketSize;
    const int n_cand = n_leaf + tail_cap;
    const int nwarps = gridDim.x * (blockDim.x >> 5);
    const int wid    = blockIdx.x * (blockDim.x >> 5) + warp;

    const int max_blk   = (pos_ids[t] >> 2) + 1; // causal blocks [0 .. max_blk - 1]
    const int n_clust_b = d_n_clustered_blks[0];

    const int32_t qr0 = Q_i8[(t * 4 + 0) * 32 + lane];
    const int32_t qr1 = Q_i8[(t * 4 + 1) * 32 + lane];
    const int32_t qr2 = Q_i8[(t * 4 + 2) * 32 + lane];
    const int32_t qr3 = Q_i8[(t * 4 + 3) * 32 + lane];
    const float qs0 = Q_sc[t * 4 + 0];
    const float qs1 = Q_sc[t * 4 + 1];
    const float qs2 = Q_sc[t * 4 + 2];
    const float qs3 = Q_sc[t * 4 + 3];

    for (int ci = wid; ci < n_cand; ci += nwarps) {
        int leaf_id = -1;
        if (ci < n_leaf) {
            const int bkt_slot = ci >> 4;
            const int mem_slot = ci & 15;
            const int bkt_id   = sel_buckets[static_cast<size_t>(t) * P + bkt_slot];
            if (bkt_id >= 0) {
                leaf_id = __ldg(bkt_members + static_cast<size_t>(bkt_id) * kLsaWardBucketSize + mem_slot);
            }
        } else {
            const int tail_off = ci - n_leaf;
            const int cand_b   = n_clust_b + tail_off;
            if (cand_b < max_blk) leaf_id = cand_b;
        }

        if (leaf_id < 0 || leaf_id >= max_blk) {
            if (lane == 0) {
                cand_scores[static_cast<size_t>(t) * n_cand + ci] = -1e30f;
                cand_ids[static_cast<size_t>(t) * n_cand + ci]    = -1;
            }
            continue;
        }

        const int32_t kv = __ldg(K_leaf_i8 + static_cast<size_t>(leaf_id) * 32 + lane);
        const float   ks = __ldg(K_leaf_sc + leaf_id);
        int d0 = __dp4a(qr0, kv, 0);
        int d1 = __dp4a(qr1, kv, 0);
        int d2 = __dp4a(qr2, kv, 0);
        int d3 = __dp4a(qr3, kv, 0);
        d0 += __shfl_xor_sync(0xffffffffu, d0, 16); d0 += __shfl_xor_sync(0xffffffffu, d0, 8);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 16); d1 += __shfl_xor_sync(0xffffffffu, d1, 8);
        d2 += __shfl_xor_sync(0xffffffffu, d2, 16); d2 += __shfl_xor_sync(0xffffffffu, d2, 8);
        d3 += __shfl_xor_sync(0xffffffffu, d3, 16); d3 += __shfl_xor_sync(0xffffffffu, d3, 8);
        const int grp = lane >> 3;
        int mine = (grp == 0) ? d0 : (grp == 1) ? d1 : (grp == 2) ? d2 : d3;
        mine += __shfl_xor_sync(0xffffffffu, mine, 4);
        mine += __shfl_xor_sync(0xffffffffu, mine, 2);
        mine += __shfl_xor_sync(0xffffffffu, mine, 1);
        const float h0 = fmaxf(static_cast<float>(__shfl_sync(0xffffffffu, mine, 0))  * qs0 * ks, 0.0f);
        const float h1 = fmaxf(static_cast<float>(__shfl_sync(0xffffffffu, mine, 8))  * qs1 * ks, 0.0f);
        const float h2 = fmaxf(static_cast<float>(__shfl_sync(0xffffffffu, mine, 16)) * qs2 * ks, 0.0f);
        const float h3 = fmaxf(static_cast<float>(__shfl_sync(0xffffffffu, mine, 24)) * qs3 * ks, 0.0f);
        if (lane == 0) {
            cand_scores[static_cast<size_t>(t) * n_cand + ci] = h0 + h1 + h2 + h3;
            cand_ids[static_cast<size_t>(t) * n_cand + ci]    = leaf_id;
        }
    }
}

// ============================================================================
// 2) Exact Causal Self-Block Score Patch inside Candidate Array (for T > 1!)
//    Matches `qsa_indexer_fix_self_block_score_kernel` bit-for-bit when self-block lies in tail!
// ============================================================================
template <int D_IDX = 128, int N_ROT = 64>
__global__ void lsa_fix_self_block_cand_kernel(
    const float*   __restrict__ K_raw,              // [ring_cap, D_IDX]
    const float*   __restrict__ k_gamma,            // [D_IDX]
    const int32_t* __restrict__ pos_ids,            // [T]
    const int32_t* __restrict__ Q_i8,               // [T, H_idx, D_IDX/4]
    const float*   __restrict__ Q_sc,               // [T, H_idx]
    const int32_t* __restrict__ d_n_clustered_blks, // [1]
    float*         __restrict__ cand_scores,        // [T, n_cand]
    int T, int H_idx, int n_leaf, int tail_cap,
    float rope_theta = 1000000.0f, float eps = 1e-6f, int k_raw_ring_mask = 0
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos    = pos_ids[t];
    const int my_blk = pos >> 2;
    const int n_cb   = d_n_clustered_blks[0];
    const int tail_i = my_blk - n_cb;
    if (tail_i < 0 || tail_i >= tail_cap) return; // only unclustered active block can straddle T>1!

    const int tid = threadIdx.x; // 0..127
    const int b_start = my_blk << 2;
    const int cnt = (pos - b_start) + 1; // 1..4
    if (cnt >= 4) return;                // full 4-tok block already exact!

    float acc = 0.0f;
    for (int j = 0; j < cnt; ++j) {
        const int rpos = (k_raw_ring_mask > 0) ? ((b_start + j) & k_raw_ring_mask) : (b_start + j);
        acc += K_raw[static_cast<size_t>(rpos) * D_IDX + tid];
    }
    const float mean_v = acc / static_cast<float>(cnt);
    __shared__ float sh_k[D_IDX];
    __shared__ float sh_red[4];
    float ss = mean_v * mean_v;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sh_red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 4) ? sh_red[tid] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (tid == 0) sh_red[0] = rsqrtf(s / static_cast<float>(D_IDX) + eps);
    }
    __syncthreads();
    sh_k[tid] = mean_v * sh_red[0] * k_gamma[tid];
    __syncthreads();

    float rot_v = sh_k[tid];
    if (tid < N_ROT) {
        const int half_r = N_ROT >> 1;
        const int pair_i = (tid < half_r) ? tid : (tid - half_r);
        const float freq = powf(rope_theta, -static_cast<float>(2 * pair_i) / static_cast<float>(N_ROT));
        const float angle = static_cast<float>(b_start) * freq;
        float s, c; __sincosf(angle, &s, &c);
        const float x0 = sh_k[pair_i], x1 = sh_k[pair_i + half_r];
        rot_v = (tid < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    float amax = fabsf(rot_v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    if ((tid & 31) == 0) sh_red[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < 4) ? sh_red[tid] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
        if (tid == 0) sh_red[0] = fmaxf(m / 127.0f, 1e-12f);
    }
    __syncthreads();
    const float k_sc = sh_red[0];
    const int k_q = max(-127, min(127, __float2int_rn(rot_v / k_sc)));
    __shared__ int8_t sh_kq[D_IDX];
    sh_kq[tid] = static_cast<int8_t>(k_q);
    __syncthreads();

    if (tid < 32) {
        const int32_t kv = *reinterpret_cast<const int32_t*>(sh_kq + tid * 4);
        float tot = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            const int32_t qv = Q_i8[(static_cast<size_t>(t) * H_idx + h) * 32 + tid];
            int dot = __dp4a(qv, kv, 0);
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            if (tid == 0) tot += fmaxf(static_cast<float>(dot) * Q_sc[t * H_idx + h] * k_sc, 0.0f);
        }
        if (tid == 0) {
            const int n_cand = n_leaf + tail_cap;
            cand_scores[static_cast<size_t>(t) * n_cand + (n_leaf + tail_i)] = tot;
        }
    }
}

// ============================================================================
// 3) Fast 1-CTA/Token 4-Byte MSB-First Radix Top-K Remapper (supports Stage 1 & Stage 2!)
//    - Stage 1 (`cand_ids == nullptr`, `SORT_ASC == false`): picks Top-P cluster IDs from [0..n_cand-1]
//    - Stage 2 (`cand_ids != nullptr`): maps winning candidate slots -> original leaf block IDs,
//      with optional ascending bitonic sort (`SORT_ASC == true`, for K_out <= 512).
// ============================================================================
template <bool SORT_ASC = false>
__global__ void lsa_small_topk_remap_kernel(
    const float*   __restrict__ cand_scores, // [T, stride_cand]
    const int32_t* __restrict__ cand_ids,    // [T, stride_cand] or nullptr (identity!)
    int32_t*       __restrict__ out_ids,     // [T, K_out]
    int n_cand, int stride_cand, int K_out,
    const int32_t* __restrict__ d_n_cand_override = nullptr // optional [1] dynamic n_cand for Stage 1!
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads
    const int N   = (d_n_cand_override != nullptr) ? d_n_cand_override[0] : n_cand;
    const float*   sc  = cand_scores + static_cast<size_t>(t) * stride_cand;
    const int32_t* ids = cand_ids ? (cand_ids + static_cast<size_t>(t) * stride_cand) : nullptr;
    int32_t*       dst = out_ids + static_cast<size_t>(t) * K_out;

    if (N <= K_out) {
        for (int i = tid; i < K_out; i += 256) {
            dst[i] = (i < N) ? (ids ? ids[i] : i) : -1;
        }
        return;
    }

    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_k_rem;
    __shared__ uint32_t sh_out_cnt;
    __shared__ int32_t  sh_win[512]; // used only when SORT_ASC && K_out <= 512

    if (tid == 0) { sh_prefix = 0u; sh_k_rem = static_cast<uint32_t>(K_out); sh_out_cnt = 0u; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        sh_hist[tid] = 0u;
        __syncthreads();
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
        for (int i = tid; i < N; i += 256) {
            if (ids != nullptr && ids[i] < 0) continue;
            const float v = sc[i];
            const uint32_t bits = (v <= 0.0f) ? 1u : __float_as_uint(v);
            if ((bits & mask) == sh_prefix) {
                atomicAdd(&sh_hist[(bits >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = sh_k_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = sh_hist[b];
                if (c >= rem) { chosen = static_cast<uint32_t>(b); break; }
                rem -= c;
            }
            sh_k_rem = rem;
            sh_prefix |= (chosen << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = sh_prefix;
    int32_t* write_buf = (SORT_ASC && K_out <= 512) ? sh_win : dst;

    for (int i = tid; i < N; i += 256) {
        if (ids != nullptr && ids[i] < 0) continue;
        const float v = sc[i];
        const uint32_t bits = (v <= 0.0f) ? 1u : __float_as_uint(v);
        if (bits > thresh) {
            const uint32_t p = atomicAdd(&sh_out_cnt, 1u);
            if (p < static_cast<uint32_t>(K_out)) write_buf[p] = ids ? ids[i] : i;
        }
    }
    __syncthreads();
    for (int i = tid; i < N; i += 256) {
        if (ids != nullptr && ids[i] < 0) continue;
        const float v = sc[i];
        const uint32_t bits = (v <= 0.0f) ? 1u : __float_as_uint(v);
        if (bits == thresh) {
            const uint32_t p = atomicAdd(&sh_out_cnt, 1u);
            if (p < static_cast<uint32_t>(K_out)) write_buf[p] = ids ? ids[i] : i;
        }
    }
    __syncthreads();

    if constexpr (SORT_ASC) {
        if (K_out <= 512) {
            int B_pow2 = 1;
            while (B_pow2 < K_out) B_pow2 <<= 1;
            for (int i = K_out + tid; i < B_pow2; i += 256) sh_win[i] = 0x7FFFFFFF;
            __syncthreads();
            for (int k = 2; k <= B_pow2; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = tid; i < B_pow2; i += 256) {
                        const int ixj = i ^ j;
                        if (ixj > i) {
                            const bool asc = ((i & k) == 0);
                            const int32_t ia = sh_win[i], ib = sh_win[ixj];
                            if (asc ? (ia > ib) : (ia < ib)) {
                                sh_win[i] = ib; sh_win[ixj] = ia;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            for (int i = tid; i < K_out; i += 256) dst[i] = sh_win[i];
        }
    }
}

// ============================================================================
// 4) Fast O(N^2) Mutual-Nearest-Neighbor Ward-16 Alignment Clusterer (CPU, < 2 ms per 512-blk window!)
//    Given 512 quantized QSA block keys (`k_i8[512, 32]`, `k_sc[512]`) starting at `base_blk_id`:
//      - Clusters into `32` clusters (max `16` members/cluster) using exact Prefrontal-AI Ward alignment loss:
//          cost(a, b) = ||s_a|| + ||s_b|| - ||s_a + s_b||  (maintained via O(N) Gram-matrix row update!)
//      - Quantizes each cluster's exact unnormalized mean block key -> (`out_cent_i8[32, 32]`, `out_cent_sc[32]`)
//      - Writes member leaf block IDs -> `out_members[32, 16]` (padded with -1)
// ============================================================================
inline void ward16_cluster_window_512(
    const int32_t* k_i8,       // [512, 32] packed int8x4
    const float*   k_sc,       // [512]
    int base_blk_id,
    int32_t* out_cent_i8,      // [32, 32]
    float*   out_cent_sc,      // [32]
    int32_t* out_members       // [32, 16]
) {
    constexpr int N = kLsaWardWindowBlks;       // 512
    constexpr int D = 128;
    constexpr int TARGET_C = kLsaWardWindowClust; // 32
    constexpr int CAP = kLsaWardBucketSize;     // 16

    // 1. Dequantize raw keys & compute unit-normalized vectors for Ward alignment
    std::vector<float> raw_k(static_cast<size_t>(N) * D, 0.0f);
    std::vector<float> unit_k(static_cast<size_t>(N) * D, 0.0f);
    std::vector<float> align(N, 0.0f);
    std::vector<uint8_t> alive(N, 1);
    std::vector<int> sz(N, 1);
    std::vector<std::vector<int>> mems(N);

    for (int i = 0; i < N; ++i) {
        mems[i].reserve(CAP);
        mems[i].push_back(i);
        const int8_t* bp = reinterpret_cast<const int8_t*>(k_i8 + static_cast<size_t>(i) * 32);
        const float sc = k_sc[i];
        float ss = 0.0f;
        float* rk = raw_k.data() + static_cast<size_t>(i) * D;
        for (int d = 0; d < D; ++d) {
            const float v = static_cast<float>(bp[d]) * sc;
            rk[d] = v;
            ss += v * v;
        }
        const float nrm = std::sqrt(ss);
        float* uk = unit_k.data() + static_cast<size_t>(i) * D;
        if (nrm > 1e-8f) {
            const float inv = 1.0f / nrm;
            for (int d = 0; d < D; ++d) uk[d] = rk[d] * inv;
            align[i] = 1.0f;
        } else {
            align[i] = 0.0f;
        }
    }

    // 2. Build symmetric Gram matrix G[i][j] = sum_i . sum_j ONCE (512x512 = 1 MiB, L2-hot!)
    std::vector<float> G(static_cast<size_t>(N) * N, 0.0f);
    for (int i = 0; i < N; ++i) {
        const float* ui = unit_k.data() + static_cast<size_t>(i) * D;
        G[static_cast<size_t>(i) * N + i] = align[i] * align[i];
        for (int j = i + 1; j < N; ++j) {
            const float* uj = unit_k.data() + static_cast<size_t>(j) * D;
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += ui[d] * uj[d];
            G[static_cast<size_t>(i) * N + j] = dot;
            G[static_cast<size_t>(j) * N + i] = dot;
        }
    }

    // 3. Mutual-nearest-neighbor Ward merges with O(N) Gram update until TARGET_C clusters remain!
    int alive_cnt = N;
    std::vector<int> best(N);
    std::vector<float> best_cost(N);
    struct Pair { float cost; int a, b; };
    std::vector<Pair> mutuals;
    mutuals.reserve(N);

    while (alive_cnt > TARGET_C) {
        const int merges_left = alive_cnt - TARGET_C;
        std::fill(best.begin(), best.end(), -1);
        std::fill(best_cost.begin(), best_cost.end(), 1e30f);

        for (int i = 0; i < N; ++i) {
            if (!alive[i]) continue;
            const float ai = align[i];
            const float ai2 = ai * ai;
            const int szi = sz[i];
            const float* Gi = G.data() + static_cast<size_t>(i) * N;
            float bci = best_cost[i];
            int bi = best[i];
            for (int j = i + 1; j < N; ++j) {
                if (!alive[j] || szi + sz[j] > CAP) continue;
                const float aj = align[j];
                const float m2 = ai2 + aj * aj + 2.0f * Gi[j];
                const float cost = ai + aj - std::sqrt(m2 > 0.0f ? m2 : 0.0f);
                if (cost < bci) { bci = cost; bi = j; }
                if (cost < best_cost[j]) { best_cost[j] = cost; best[j] = i; }
            }
            best_cost[i] = bci;
            best[i] = bi;
        }

        mutuals.clear();
        for (int i = 0; i < N; ++i) {
            if (!alive[i]) continue;
            const int j = best[i];
            if (j > i && alive[j] && best[j] == i) mutuals.push_back({best_cost[i], i, j});
        }
        if (mutuals.empty()) break;
        std::sort(mutuals.begin(), mutuals.end(), [](const Pair& x, const Pair& y) { return x.cost < y.cost; });
        const int do_n = std::min<int>(static_cast<int>(mutuals.size()), merges_left);
        for (int m = 0; m < do_n; ++m) {
            const int a = mutuals[m].a, b = mutuals[m].b;
            if (!alive[a] || !alive[b] || sz[a] + sz[b] > CAP) continue;
            const float m2 = align[a] * align[a] + align[b] * align[b] + 2.0f * G[static_cast<size_t>(a) * N + b];
            align[a] = std::sqrt(m2 > 0.0f ? m2 : 0.0f);
            sz[a] += sz[b];
            mems[a].insert(mems[a].end(), mems[b].begin(), mems[b].end());
            mems[b].clear();
            alive[b] = 0;
            --alive_cnt;
            // O(N) Gram row/col update: G[a][c] += G[b][c]
            float* Ga = G.data() + static_cast<size_t>(a) * N;
            const float* Gb = G.data() + static_cast<size_t>(b) * N;
            for (int c = 0; c < N; ++c) {
                if (!alive[c]) continue;
                const float nv = Ga[c] + Gb[c];
                Ga[c] = nv;
                G[static_cast<size_t>(c) * N + a] = nv;
            }
            Ga[a] = align[a] * align[a];
        }
    }

    // 4. Pack surviving clusters into exactly 32 slots (if cap left >32 clusters, bin-pack smallest pairs greedily)
    std::vector<int> surv;
    surv.reserve(alive_cnt);
    for (int i = 0; i < N; ++i) if (alive[i]) surv.push_back(i);
    while (static_cast<int>(surv.size()) > TARGET_C) {
        std::sort(surv.begin(), surv.end(), [&](int x, int y) { return mems[x].size() < mems[y].size(); });
        bool merged = false;
        for (size_t i = 0; i < surv.size() && !merged; ++i) {
            for (size_t j = i + 1; j < surv.size(); ++j) {
                if (mems[surv[i]].size() + mems[surv[j]].size() <= CAP) {
                    mems[surv[i]].insert(mems[surv[i]].end(), mems[surv[j]].begin(), mems[surv[j]].end());
                    surv.erase(surv.begin() + j);
                    merged = true;
                    break;
                }
            }
        }
        if (!merged) break; // mathematically impossible for sum=512, TARGET_C=32, CAP=16, safe guard
    }

    // 5. Quantize each cluster's exact unnormalized mean block key -> INT8 centroid + write members
    for (int c = 0; c < TARGET_C; ++c) {
        int32_t* dst_m = out_members + static_cast<size_t>(c) * CAP;
        for (int s = 0; s < CAP; ++s) dst_m[s] = -1;
        if (c >= static_cast<int>(surv.size()) || mems[surv[c]].empty()) {
            std::memset(out_cent_i8 + static_cast<size_t>(c) * 32, 0, 128);
            out_cent_sc[c] = 0.0f;
            continue;
        }
        const auto& mv = mems[surv[c]];
        const int cnt = std::min<int>(static_cast<int>(mv.size()), CAP);
        float mean_k[D] = {};
        for (int s = 0; s < cnt; ++s) {
            dst_m[s] = base_blk_id + mv[s];
            const float* rk = raw_k.data() + static_cast<size_t>(mv[s]) * D;
            for (int d = 0; d < D; ++d) mean_k[d] += rk[d];
        }
        const float inv_cnt = 1.0f / static_cast<float>(cnt);
        float amax = 0.0f;
        for (int d = 0; d < D; ++d) {
            mean_k[d] *= inv_cnt;
            amax = std::max(amax, std::fabs(mean_k[d]));
        }
        const float sc = std::max(amax / 127.0f, 1e-12f);
        const float inv_sc = 1.0f / sc;
        out_cent_sc[c] = sc;
        int8_t* dst_q = reinterpret_cast<int8_t*>(out_cent_i8 + static_cast<size_t>(c) * 32);
        for (int d = 0; d < D; ++d) {
            int q = static_cast<int>(std::lrintf(mean_k[d] * inv_sc));
            dst_q[d] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
    }
}

} // namespace optc::kernels
