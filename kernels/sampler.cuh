#pragma once
// Option C Kernel #9 — Fast 248,320-Vocab GPU Argmax + Lossless Leviathan Speculative Verifier (`sampler.cuh`)
// Supports exact greedy argmax (`T=1..12` in < 15 us) AND exact lossless speculative token verification
// (accepts all matching draft tokens + 1 bonus token from target distribution with ZERO quality loss!).

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace optc::kernels {

// Wave Z4s (W-4): Formally system-ordered GPU->Host token write for zero-copy mapped output polling.
__device__ __forceinline__ void optc_store_release_sys_s32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile int32_t*>(ptr) = val;
#endif
}

// 2-stage block-reduce Argmax over V=248,320 FP32 logits (stage 1: 256 blocks/token -> stage 2: 1 block/token)
__global__ void argmax_stage1_kernel(
    const float* __restrict__ Logits, // [T, V]
    float*   __restrict__ blk_val,    // [T, 256]
    int32_t* __restrict__ blk_idx,    // [T, 256]
    int V
) {
    const int t = blockIdx.y;
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const float* row = Logits + static_cast<size_t>(t) * V;

    float best_v = -1e30f;
    int32_t best_i = 0;
    const int stride = gridDim.x * blockDim.x;
    for (int i = b * blockDim.x + tid; i < V; i += stride) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, o);
        int32_t oi = __shfl_down_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if ((tid & 31) == 0) { sh_v[tid >> 5] = best_v; sh_i[tid >> 5] = best_i; }
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh_v[tid] : -1e30f;
        int32_t idx = (tid < 8) ? sh_i[tid] : 0;
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (tid == 0) {
            blk_val[t * gridDim.x + b] = v;
            blk_idx[t * gridDim.x + b] = idx;
        }
    }
}

__global__ void argmax_stage2_kernel(
    const float*   __restrict__ blk_val, // [T, 256]
    const int32_t* __restrict__ blk_idx, // [T, 256]
    int32_t*       __restrict__ out_tok, // [T]
    int n_blocks
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    float v = (tid < n_blocks) ? blk_val[t * n_blocks + tid] : -1e30f;
    int32_t idx = (tid < n_blocks) ? blk_idx[t * n_blocks + tid] : 0;

    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, o);
        int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if ((tid & 31) == 0) { sh_v[tid >> 5] = v; sh_i[tid >> 5] = idx; }
    __syncthreads();
    if (tid < 32) {
        float vv = (tid < 8) ? sh_v[tid] : -1e30f;
        int32_t ii = (tid < 8) ? sh_i[tid] : 0;
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, vv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (tid == 0) optc_store_release_sys_s32(&out_tok[t], ii);
    }
}

// Greedy Lossless Speculative Verification: compares target argmax[0..T-1] against draft[1..T-1],
// emits exact accepted token count (1..T) and accepted token sequence (including bonus/corrected token)!
__global__ void verify_greedy_spec_kernel(
    const int32_t* __restrict__ target_argmax, // [T] target greedy predictions at positions 0..T-1
    const int32_t* __restrict__ draft_tokens,  // [T] input sequence [cur_tok, d_1, d_2, ..., d_{T-1}]
    int32_t*       __restrict__ out_tokens,    // [T] accepted tokens (valid up to *out_n_accept)
    int32_t*       __restrict__ out_n_accept,  // [1] count in [1..T]
    int T
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int accepted = 0;
    for (int i = 0; i < T - 1; ++i) {
        int32_t pred = target_argmax[i];
        out_tokens[accepted++] = pred;
        if (pred != draft_tokens[i + 1]) {
            *out_n_accept = accepted;
            return;
        }
    }
    // All T-1 draft tokens accepted -> emit T-th bonus token from position T-1!
    out_tokens[accepted++] = target_argmax[T - 1];
    *out_n_accept = accepted;
}

inline void launch_argmax_248k(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    int32_t* out_tok, int T, int V, cudaStream_t stream = nullptr
) {
    constexpr int NB = 256;
    argmax_stage1_kernel<<<dim3(NB, T), 256, 0, stream>>>(Logits, blk_val_scratch, blk_idx_scratch, V);
    argmax_stage2_kernel<<<T, 256, 0, stream>>>(blk_val_scratch, blk_idx_scratch, out_tok, NB);
}

inline void launch_verify_greedy_spec(
    const int32_t* target_argmax, const int32_t* draft_tokens,
    int32_t* out_tokens, int32_t* out_n_accept, int T, cudaStream_t stream = nullptr
) {
    verify_greedy_spec_kernel<<<1, 1, 0, stream>>>(target_argmax, draft_tokens, out_tokens, out_n_accept, T);
}

// ============================================================================
// Philox4x32-10 Counter-Based Top-20 Gumbel-Coupled Speculative Sampler (#206/#240/#303)
//   - Counter-based RNG keyed by (seed, abs_output_pos, token_id) -> 100% stateless & drafter-invariant!
//   - Strict open-interval U in (2^-25, 1 - 2^-25) -> finite G = -log(-log(U)) ALWAYS.
//   - Exact 2-stage Top-K (K <= 20) over V <= 262,144 -> Temperature + Top-P nucleus + Gumbel argmax.
//   - Reuses exact Zero-Replay equality verifier (`preds[i] == drafts[i]`): ZERO residual (p-q)+ table!
// ============================================================================
static constexpr int kMaxGumbelTopK = 20;

// Device-resident dynamic sampling parameters for 100% CUDA-Graphed greedy/sampled/penalized decode!
struct SampleParamsDevice {
    int32_t  top_k;
    float    temperature;
    float    top_p;
    uint64_t seed;
    float    presence_penalty;
    float    frequency_penalty;
    int32_t  apply_batch_pen; // 1 for T>1 speculative verify (counts d_batch_toks[1..t]), 0 otherwise
};

__global__ void increment_token_counts_kernel(
    int32_t* __restrict__ counts,
    const int32_t* __restrict__ toks,
    int n,
    int V
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 0; i < n; ++i) {
        int32_t id = toks[i];
        if (id >= 0 && id < V) counts[id] += 1;
    }
}

__host__ __device__ __forceinline__ float philox4x32_10_gumbel(
    uint64_t seed, uint32_t abs_pos, uint32_t token_id
) {
    uint32_t c0 = token_id;
    uint32_t c1 = abs_pos;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    #pragma unroll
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
    // Map upper 24 bits to strict open interval (0, 1): [0.5/2^24, (2^24 - 0.5)/2^24]
    float u = (static_cast<float>(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

// Host/CPU helper for drafter & exact verification tests: exact same Top-K + Top-P + Philox Gumbel rule!
inline int32_t sample_top20_gumbel_host(
    const float* top_v, const int32_t* top_i, int K_top,
    float temperature, float top_p, uint64_t seed, uint32_t abs_pos
) {
    if (K_top <= 0) return 0;
    if (temperature <= 0.0f || K_top == 1) return top_i[0];
    const float inv_t = 1.0f / temperature;
    const float v0 = top_v[0];
    float probs[kMaxGumbelTopK];
    float sum_p = 0.0f;
    for (int k = 0; k < K_top; ++k) {
        probs[k] = expf((top_v[k] - v0) * inv_t);
        sum_p += probs[k];
    }
    const float p_thresh = top_p * sum_p;
    float cum = 0.0f;
    float best_sc = -1e30f;
    int32_t best_tok = top_i[0];
    for (int k = 0; k < K_top; ++k) {
        if (k > 0 && top_p < 1.0f && cum >= p_thresh) break;
        cum += probs[k];
        float sc = (top_v[k] - v0) * inv_t + philox4x32_10_gumbel(seed, abs_pos, static_cast<uint32_t>(top_i[k]));
        if (sc > best_sc || (sc == best_sc && top_i[k] < best_tok)) {
            best_sc = sc;
            best_tok = top_i[k];
        }
    }
    return best_tok;
}

// Stage 1: 256 blocks/token x 256 threads/block -> exact per-block Top-K (K <= 20, V <= 262,144)!
// Optional fused additive presence_penalty / frequency_penalty (zero overhead when penalties == 0 or temp <= 0!).
__global__ void sample_top20_stage1_kernel(
    const float* __restrict__ Logits, // [T, V]
    float*   __restrict__ blk_val,    // [T, 256, K_top]
    int32_t* __restrict__ blk_idx,    // [T, 256, K_top]
    int V,
    int K_top,
    const int32_t* __restrict__ token_counts = nullptr, // optional [V] generated token counts
    const int32_t* __restrict__ batch_toks   = nullptr, // optional [T] spec batch [anchor, d_1, ..., d_{T-1}]
    float presence_penalty = 0.0f,
    float frequency_penalty = 0.0f,
    int apply_batch_pen = 0
) {
    const int t = blockIdx.y;
    const int b = blockIdx.x; // 0..255
    const int tid = threadIdx.x; // 0..255
    const float* row = Logits + static_cast<size_t>(t) * V;
    const bool use_pen = (token_counts != nullptr) && (presence_penalty != 0.0f || frequency_penalty != 0.0f);

    int32_t intra[16];
    const int n_intra = (use_pen && apply_batch_pen && batch_toks != nullptr && t > 0) ? min(t, 16) : 0;
    for (int u = 0; u < n_intra; ++u) intra[u] = batch_toks[u + 1];

    // 256 * 256 * 4 = 262,144 >= 248,320 -> every vocab element sits in 4 registers!
    float r_v[4];
    int32_t r_i[4];
    const int base = b * 256 + tid;
    constexpr int stride = 256 * 256;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int idx = base + m * stride;
        if (idx < V) {
            float v = row[idx];
            if (use_pen) {
                int cnt = __ldg(token_counts + idx);
                for (int u = 0; u < n_intra; ++u) {
                    if (intra[u] == idx) ++cnt;
                }
                if (cnt > 0) {
                    v -= (presence_penalty + frequency_penalty * static_cast<float>(cnt));
                }
            }
            r_v[m] = v;
            r_i[m] = idx;
        } else {
            r_v[m] = -1e30f;
            r_i[m] = 0x7fffffff;
        }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_win_i;

    const size_t out_base = (static_cast<size_t>(t) * 256 + b) * K_top;
    for (int k = 0; k < K_top; ++k) {
        float bv = r_v[0];
        int32_t bi = r_i[0];
        #pragma unroll
        for (int m = 1; m < 4; ++m) {
            if (r_v[m] > bv || (r_v[m] == bv && r_i[m] < bi)) { bv = r_v[m]; bi = r_i[m]; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (tid == 0) {
                blk_val[out_base + k] = v;
                blk_idx[out_base + k] = idx;
                sh_win_i = idx;
            }
        }
        __syncthreads();
        int32_t win = sh_win_i;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (r_i[m] == win) { r_v[m] = -1e30f; r_i[m] = 0x7fffffff; }
        }
    }
}

// Device-param Stage 1 variant: reads SampleParamsDevice from GPU memory -> 100% CUDA-Graph-capturable across ANY temp/top_k/seed/penalty!
__global__ void sample_top20_stage1_dev_kernel(
    const float* __restrict__ Logits,
    float*   __restrict__ blk_val,
    int32_t* __restrict__ blk_idx,
    int V,
    const SampleParamsDevice* __restrict__ d_params,
    const int32_t* __restrict__ token_counts,
    const int32_t* __restrict__ batch_toks
) {
    const SampleParamsDevice p = *d_params;
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int K_top = greedy ? 1 : min(max(p.top_k, 1), kMaxGumbelTopK);
    const bool use_pen = (!greedy) && (token_counts != nullptr) && (p.presence_penalty != 0.0f || p.frequency_penalty != 0.0f);

    const int t = blockIdx.y;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = Logits + static_cast<size_t>(t) * V;

    int32_t intra[16];
    const int n_intra = (use_pen && p.apply_batch_pen && batch_toks != nullptr && t > 0) ? min(t, 16) : 0;
    for (int u = 0; u < n_intra; ++u) intra[u] = batch_toks[u + 1];

    float r_v[4];
    int32_t r_i[4];
    const int base = b * 256 + tid;
    constexpr int stride = 256 * 256;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int idx = base + m * stride;
        if (idx < V) {
            float v = row[idx];
            if (use_pen) {
                int cnt = __ldg(token_counts + idx);
                for (int u = 0; u < n_intra; ++u) {
                    if (intra[u] == idx) ++cnt;
                }
                if (cnt > 0) v -= (p.presence_penalty + p.frequency_penalty * static_cast<float>(cnt));
            }
            r_v[m] = v;
            r_i[m] = idx;
        } else {
            r_v[m] = -1e30f;
            r_i[m] = 0x7fffffff;
        }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_win_i;

    const size_t out_base = (static_cast<size_t>(t) * 256 + b) * K_top;
    for (int k = 0; k < K_top; ++k) {
        float bv = r_v[0];
        int32_t bi = r_i[0];
        #pragma unroll
        for (int m = 1; m < 4; ++m) {
            if (r_v[m] > bv || (r_v[m] == bv && r_i[m] < bi)) { bv = r_v[m]; bi = r_i[m]; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (tid == 0) {
                blk_val[out_base + k] = v;
                blk_idx[out_base + k] = idx;
                sh_win_i = idx;
            }
        }
        __syncthreads();
        if (k + 1 < K_top) {
            int32_t win = sh_win_i;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (r_i[m] == win) { r_v[m] = -1e30f; r_i[m] = 0x7fffffff; }
            }
        }
    }
}

// Stage 2: Exact merge of 256 sorted Top-K streams -> exact global Top-K + Top-P + Philox Gumbel selection!
__global__ void sample_top20_gumbel_stage2_kernel(
    const float*   __restrict__ blk_val, // [T, 256, K_top]
    const int32_t* __restrict__ blk_idx, // [T, 256, K_top]
    const int32_t* __restrict__ pos_ids, // [T] absolute output position (keyed into Philox!)
    int32_t*       __restrict__ out_tok, // [T]
    int K_top,
    float temperature,
    float top_p,
    uint64_t seed
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 (1 thread per Stage-1 block!)
    const size_t my_base = (static_cast<size_t>(t) * 256 + tid) * K_top;

    int ptr = 0;
    float cur_v = blk_val[my_base];
    int32_t cur_i = blk_idx[my_base];

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_b[8];
    __shared__ int32_t sh_win_b;
    __shared__ float sh_top_v[kMaxGumbelTopK];
    __shared__ int32_t sh_top_i[kMaxGumbelTopK];

    for (int k = 0; k < K_top; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
        int32_t bb = tid;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            int32_t ob = __shfl_down_sync(0xffffffffu, bb, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; sh_b[tid >> 5] = bb; }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            int32_t blk = (tid < 8) ? sh_b[tid] : 0;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                int32_t ob = __shfl_down_sync(0xffffffffu, blk, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; blk = ob; }
            }
            if (tid == 0) {
                sh_top_v[k] = v;
                sh_top_i[k] = idx;
                sh_win_b = blk;
            }
        }
        __syncthreads();
        if (tid == sh_win_b) {
            ++ptr;
            if (ptr < K_top) {
                cur_v = blk_val[my_base + ptr];
                cur_i = blk_idx[my_base + ptr];
            } else {
                cur_v = -1e30f;
                cur_i = 0x7fffffff;
            }
        }
    }

    if (tid == 0) {
        if (temperature <= 0.0f || K_top <= 1) {
            optc_store_release_sys_s32(&out_tok[t], sh_top_i[0]);
            return;
        }
        const float inv_t = 1.0f / temperature;
        const float v0 = sh_top_v[0];
        float probs[kMaxGumbelTopK];
        float sum_p = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            probs[k] = __expf((sh_top_v[k] - v0) * inv_t);
            sum_p += probs[k];
        }
        const float p_thresh = top_p * sum_p;
        const uint32_t abs_pos = static_cast<uint32_t>(pos_ids[t]);
        float cum = 0.0f;
        float best_sc = -1e30f;
        int32_t best_tok = sh_top_i[0];
        for (int k = 0; k < K_top; ++k) {
            if (k > 0 && top_p < 1.0f && cum >= p_thresh) break;
            cum += probs[k];
            float sc = (sh_top_v[k] - v0) * inv_t + philox4x32_10_gumbel(seed, abs_pos, static_cast<uint32_t>(sh_top_i[k]));
            if (sc > best_sc || (sc == best_sc && sh_top_i[k] < best_tok)) {
                best_sc = sc;
                best_tok = sh_top_i[k];
            }
        }
        optc_store_release_sys_s32(&out_tok[t], best_tok);
    }
}

__global__ void sample_top20_gumbel_stage2_dev_kernel(
    const float*   __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    const int32_t* __restrict__ pos_ids,
    int32_t*       __restrict__ out_tok,
    const SampleParamsDevice* __restrict__ d_params
) {
    const SampleParamsDevice p = *d_params;
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int K_top = greedy ? 1 : min(max(p.top_k, 1), kMaxGumbelTopK);

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t my_base = (static_cast<size_t>(t) * 256 + tid) * K_top;

    int ptr = 0;
    float cur_v = blk_val[my_base];
    int32_t cur_i = blk_idx[my_base];

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_b[8];
    __shared__ int32_t sh_win_b;
    __shared__ float sh_top_v[kMaxGumbelTopK];
    __shared__ int32_t sh_top_i[kMaxGumbelTopK];

    for (int k = 0; k < K_top; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
        int32_t bb = tid;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            int32_t ob = __shfl_down_sync(0xffffffffu, bb, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; sh_b[tid >> 5] = bb; }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            int32_t blk = (tid < 8) ? sh_b[tid] : 0;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                int32_t ob = __shfl_down_sync(0xffffffffu, blk, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; blk = ob; }
            }
            if (tid == 0) {
                sh_top_v[k] = v;
                sh_top_i[k] = idx;
                sh_win_b = blk;
            }
        }
        __syncthreads();
        if (k + 1 < K_top && tid == sh_win_b) {
            ++ptr;
            if (ptr < K_top) {
                cur_v = blk_val[my_base + ptr];
                cur_i = blk_idx[my_base + ptr];
            } else {
                cur_v = -1e30f;
                cur_i = 0x7fffffff;
            }
        }
    }

    if (tid == 0) {
        if (greedy) {
            optc_store_release_sys_s32(&out_tok[t], sh_top_i[0]);
            return;
        }
        const float inv_t = 1.0f / p.temperature;
        const float v0 = sh_top_v[0];
        float probs[kMaxGumbelTopK];
        float sum_p = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            probs[k] = __expf((sh_top_v[k] - v0) * inv_t);
            sum_p += probs[k];
        }
        const float p_thresh = p.top_p * sum_p;
        const uint32_t abs_pos = (pos_ids != nullptr) ? static_cast<uint32_t>(pos_ids[t]) : static_cast<uint32_t>(t);
        float cum = 0.0f;
        float best_sc = -1e30f;
        int32_t best_tok = sh_top_i[0];
        for (int k = 0; k < K_top; ++k) {
            if (k > 0 && p.top_p < 1.0f && cum >= p_thresh) break;
            cum += probs[k];
            float sc = (sh_top_v[k] - v0) * inv_t + philox4x32_10_gumbel(p.seed, abs_pos, static_cast<uint32_t>(sh_top_i[k]));
            if (sc > best_sc || (sc == best_sc && sh_top_i[k] < best_tok)) {
                best_sc = sc;
                best_tok = sh_top_i[k];
            }
        }
        optc_store_release_sys_s32(&out_tok[t], best_tok);
    }
}

// Stage 2 (General n_blocks <= 1024, e.g. 680 CTAs = 170 SMs x 4): Exact merge of n_blocks sorted Top-K streams!
__global__ void __launch_bounds__(256, 4) sample_top20_gumbel_stage2_nblk_kernel(
    const float*   __restrict__ blk_val, // [T, n_blocks, K_top]
    const int32_t* __restrict__ blk_idx, // [T, n_blocks, K_top]
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t*       __restrict__ out_tok, // [T]
    int n_blocks,
    int K_top,
    float temperature,
    float top_p,
    uint64_t seed
) {
    constexpr int kMaxSlots = 4; // supports up to 256 * 4 = 1024 blocks (680 -> 3 slots)
    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const size_t tok_base = static_cast<size_t>(t) * static_cast<size_t>(n_blocks) * static_cast<size_t>(K_top);

    int     ptr[kMaxSlots];
    float   cv[kMaxSlots];
    int32_t ci[kMaxSlots];
    #pragma unroll
    for (int s = 0; s < kMaxSlots; ++s) {
        ptr[s] = 0;
        const int b = tid + s * 256;
        if (b < n_blocks) {
            const size_t off = tok_base + static_cast<size_t>(b) * K_top;
            cv[s] = blk_val[off];
            ci[s] = blk_idx[off];
        } else {
            cv[s] = -1e30f;
            ci[s] = 0x7fffffff;
        }
    }

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_b[8];
    __shared__ int32_t sh_win_b;
    __shared__ float   sh_top_v[kMaxGumbelTopK];
    __shared__ int32_t sh_top_i[kMaxGumbelTopK];

    for (int k = 0; k < K_top; ++k) {
        float   bv = cv[0];
        int32_t bi = ci[0];
        int32_t bb = tid;
        #pragma unroll
        for (int s = 1; s < kMaxSlots; ++s) {
            if (cv[s] > bv || (cv[s] == bv && ci[s] < bi)) {
                bv = cv[s];
                bi = ci[s];
                bb = tid + s * 256;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            const int32_t ob = __shfl_down_sync(0xffffffffu, bb, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; sh_b[tid >> 5] = bb; }
        __syncthreads();
        if (tid < 32) {
            float   v   = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            int32_t blk = (tid < 8) ? sh_b[tid] : 0;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, v, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                const int32_t ob = __shfl_down_sync(0xffffffffu, blk, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; blk = ob; }
            }
            if (tid == 0) {
                sh_top_v[k] = v;
                sh_top_i[k] = idx;
                sh_win_b    = blk;
            }
        }
        __syncthreads();
        const int wb = sh_win_b;
        if (k + 1 < K_top && (wb & 255) == tid) {
            const int ws = wb >> 8;
            #pragma unroll
            for (int s = 0; s < kMaxSlots; ++s) {
                if (s == ws) {
                    ++ptr[s];
                    if (ptr[s] < K_top) {
                        const size_t off = tok_base + static_cast<size_t>(wb) * K_top + ptr[s];
                        cv[s] = blk_val[off];
                        ci[s] = blk_idx[off];
                    } else {
                        cv[s] = -1e30f;
                        ci[s] = 0x7fffffff;
                    }
                }
            }
        }
    }

    if (tid == 0) {
        if (temperature <= 0.0f || K_top <= 1) {
            optc_store_release_sys_s32(&out_tok[t], sh_top_i[0]);
            return;
        }
        const float inv_t = 1.0f / temperature;
        const float v0 = sh_top_v[0];
        float probs[kMaxGumbelTopK];
        float sum_p = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            probs[k] = __expf((sh_top_v[k] - v0) * inv_t);
            sum_p += probs[k];
        }
        const float p_thresh = top_p * sum_p;
        const uint32_t abs_pos = static_cast<uint32_t>(pos_ids[t]);
        float cum = 0.0f;
        float best_sc = -1e30f;
        int32_t best_tok = sh_top_i[0];
        for (int k = 0; k < K_top; ++k) {
            if (k > 0 && top_p < 1.0f && cum >= p_thresh) break;
            cum += probs[k];
            float sc = (sh_top_v[k] - v0) * inv_t + philox4x32_10_gumbel(seed, abs_pos, static_cast<uint32_t>(sh_top_i[k]));
            if (sc > best_sc || (sc == best_sc && sh_top_i[k] < best_tok)) {
                best_sc = sc;
                best_tok = sh_top_i[k];
            }
        }
        optc_store_release_sys_s32(&out_tok[t], best_tok);
    }
}

__global__ void __launch_bounds__(256, 4) sample_top20_gumbel_stage2_nblk_dev_kernel(
    const float*   __restrict__ blk_val, // [T, n_blocks, K_top]
    const int32_t* __restrict__ blk_idx, // [T, n_blocks, K_top]
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t*       __restrict__ out_tok, // [T]
    int n_blocks,
    const SampleParamsDevice* __restrict__ d_params
) {
    constexpr int kMaxSlots = 4;
    const SampleParamsDevice p = *d_params;
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int K_top = greedy ? 1 : min(max(p.top_k, 1), kMaxGumbelTopK);

    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const size_t tok_base = static_cast<size_t>(t) * static_cast<size_t>(n_blocks) * static_cast<size_t>(K_top);

    int     ptr[kMaxSlots];
    float   cv[kMaxSlots];
    int32_t ci[kMaxSlots];
    #pragma unroll
    for (int s = 0; s < kMaxSlots; ++s) {
        ptr[s] = 0;
        const int b = tid + s * 256;
        if (b < n_blocks) {
            const size_t off = tok_base + static_cast<size_t>(b) * K_top;
            cv[s] = blk_val[off];
            ci[s] = blk_idx[off];
        } else {
            cv[s] = -1e30f;
            ci[s] = 0x7fffffff;
        }
    }

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_b[8];
    __shared__ int32_t sh_win_b;
    __shared__ float   sh_top_v[kMaxGumbelTopK];
    __shared__ int32_t sh_top_i[kMaxGumbelTopK];

    for (int k = 0; k < K_top; ++k) {
        float   bv = cv[0];
        int32_t bi = ci[0];
        int32_t bb = tid;
        #pragma unroll
        for (int s = 1; s < kMaxSlots; ++s) {
            if (cv[s] > bv || (cv[s] == bv && ci[s] < bi)) {
                bv = cv[s];
                bi = ci[s];
                bb = tid + s * 256;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            const int32_t ob = __shfl_down_sync(0xffffffffu, bb, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; sh_b[tid >> 5] = bb; }
        __syncthreads();
        if (tid < 32) {
            float   v   = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            int32_t blk = (tid < 8) ? sh_b[tid] : 0;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, v, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                const int32_t ob = __shfl_down_sync(0xffffffffu, blk, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; blk = ob; }
            }
            if (tid == 0) {
                sh_top_v[k] = v;
                sh_top_i[k] = idx;
                sh_win_b    = blk;
            }
        }
        __syncthreads();
        const int wb = sh_win_b;
        if (k + 1 < K_top && (wb & 255) == tid) {
            const int ws = wb >> 8;
            #pragma unroll
            for (int s = 0; s < kMaxSlots; ++s) {
                if (s == ws) {
                    ++ptr[s];
                    if (ptr[s] < K_top) {
                        const size_t off = tok_base + static_cast<size_t>(wb) * K_top + ptr[s];
                        cv[s] = blk_val[off];
                        ci[s] = blk_idx[off];
                    } else {
                        cv[s] = -1e30f;
                        ci[s] = 0x7fffffff;
                    }
                }
            }
        }
    }

    if (tid == 0) {
        if (greedy) {
            optc_store_release_sys_s32(&out_tok[t], sh_top_i[0]);
            return;
        }
        const float inv_t = 1.0f / p.temperature;
        const float v0 = sh_top_v[0];
        float probs[kMaxGumbelTopK];
        float sum_p = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            probs[k] = __expf((sh_top_v[k] - v0) * inv_t);
            sum_p += probs[k];
        }
        const float p_thresh = p.top_p * sum_p;
        const uint32_t abs_pos = (pos_ids != nullptr) ? static_cast<uint32_t>(pos_ids[t]) : static_cast<uint32_t>(t);
        float cum = 0.0f;
        float best_sc = -1e30f;
        int32_t best_tok = sh_top_i[0];
        for (int k = 0; k < K_top; ++k) {
            if (k > 0 && p.top_p < 1.0f && cum >= p_thresh) break;
            cum += probs[k];
            float sc = (sh_top_v[k] - v0) * inv_t + philox4x32_10_gumbel(p.seed, abs_pos, static_cast<uint32_t>(sh_top_i[k]));
            if (sc > best_sc || (sc == best_sc && sh_top_i[k] < best_tok)) {
                best_sc = sc;
                best_tok = sh_top_i[k];
            }
        }
        optc_store_release_sys_s32(&out_tok[t], best_tok);
    }
}

inline void launch_sample_top20_gumbel_248k(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    const int32_t* pos_ids, int32_t* out_tok,
    int T, int V, int top_k, float temperature, float top_p, uint64_t seed,
    cudaStream_t stream = nullptr,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    float presence_penalty = 0.0f,
    float frequency_penalty = 0.0f,
    int apply_batch_pen = 0
) {
    int k_eff = (top_k < 1) ? 1 : (top_k > kMaxGumbelTopK ? kMaxGumbelTopK : top_k);
    if (temperature <= 0.0f || k_eff == 1) {
        launch_argmax_248k(Logits, blk_val_scratch, blk_idx_scratch, out_tok, T, V, stream);
        return;
    }
    constexpr int NB = 256;
    sample_top20_stage1_kernel<<<dim3(NB, T), 256, 0, stream>>>(
        Logits, blk_val_scratch, blk_idx_scratch, V, k_eff,
        token_counts, batch_toks, presence_penalty, frequency_penalty, apply_batch_pen);
    sample_top20_gumbel_stage2_kernel<<<T, 256, 0, stream>>>(blk_val_scratch, blk_idx_scratch, pos_ids, out_tok, k_eff, temperature, top_p, seed);
}

inline void launch_sample_top20_gumbel_248k_dev(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    const int32_t* pos_ids, int32_t* out_tok,
    int T, int V,
    const SampleParamsDevice* d_params,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    cudaStream_t stream = nullptr
) {
    constexpr int NB = 256;
    sample_top20_stage1_dev_kernel<<<dim3(NB, T), 256, 0, stream>>>(
        Logits, blk_val_scratch, blk_idx_scratch, V, d_params, token_counts, batch_toks);
    sample_top20_gumbel_stage2_dev_kernel<<<T, 256, 0, stream>>>(
        blk_val_scratch, blk_idx_scratch, pos_ids, out_tok, d_params);
}

// Wave G2b: Single-Sync Sampled Spec-Verify Target Top-K Distribution (100% CUDA-Graphable!)
// Runs Stage-2 Top-K + Temperature + Top-P Nucleus directly into mapped pinned `TargetTopKDist[T]`
// inside `spec_verify_sampled_graphs[T]`, eliminating the discarded Gumbel Stage-2 kernel and the
// second `cudaStreamSynchronize` WDDM round-trip!
struct TargetTopKDist {
    int32_t count;
    int32_t tok_ids[kMaxGumbelTopK];
    float   probs[kMaxGumbelTopK];
};

__global__ void extract_target_topk_probs_stage2_dev_kernel(
    const float*    __restrict__ blk_val,  // [T, 256, K_top] from sample_top20_stage1_dev_kernel
    const int32_t*  __restrict__ blk_idx,  // [T, 256, K_top]
    TargetTopKDist* __restrict__ out_dist, // [T] mapped pinned host or device buffer
    int V,
    const SampleParamsDevice* __restrict__ d_params
) {
    const SampleParamsDevice p = *d_params;
    const bool greedy = (p.temperature <= 0.0f || p.top_k <= 1);
    const int K_top = greedy ? 1 : min(max(p.top_k, 1), kMaxGumbelTopK);

    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 (1 thread per Stage-1 block)
    const size_t my_base = (static_cast<size_t>(t) * 256 + tid) * K_top;

    int ptr = 0;
    float cur_v = blk_val[my_base];
    int32_t cur_i = blk_idx[my_base];

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_b[8];
    __shared__ int32_t sh_win_b;
    __shared__ float sh_top_v[kMaxGumbelTopK];
    __shared__ int32_t sh_top_i[kMaxGumbelTopK];
    __shared__ float sh_w[kMaxGumbelTopK];

    for (int k = 0; k < K_top; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
        int32_t bb = tid;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            int32_t ob = __shfl_down_sync(0xffffffffu, bb, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if ((tid & 31) == 0) { sh_v[tid >> 5] = bv; sh_i[tid >> 5] = bi; sh_b[tid >> 5] = bb; }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t idx = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            int32_t blk = (tid < 8) ? sh_b[tid] : 0;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                int32_t ob = __shfl_down_sync(0xffffffffu, blk, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; blk = ob; }
            }
            if (tid == 0) {
                sh_top_v[k] = v;
                sh_top_i[k] = idx;
                sh_win_b = blk;
            }
        }
        __syncthreads();
        if (k + 1 < K_top && tid == sh_win_b) {
            ++ptr;
            if (ptr < K_top) {
                cur_v = blk_val[my_base + ptr];
                cur_i = blk_idx[my_base + ptr];
            } else {
                cur_v = -1e30f;
                cur_i = 0x7fffffff;
            }
        }
    }

    if (tid == 0) {
        TargetTopKDist* dst = out_dist + t;
        int n_valid = 0;
        while (n_valid < K_top && sh_top_i[n_valid] >= 0 && sh_top_i[n_valid] < V) {
            ++n_valid;
        }
        if (n_valid <= 0) {
            dst->count = 1;
            dst->tok_ids[0] = 0;
            dst->probs[0] = 1.0f;
            return;
        }
        if (greedy || n_valid == 1) {
            dst->count = 1;
            dst->tok_ids[0] = sh_top_i[0];
            dst->probs[0] = 1.0f;
            return;
        }
        const float inv_t = 1.0f / p.temperature;
        const float v0 = sh_top_v[0];
        float sum_p = 0.0f;
        for (int k = 0; k < n_valid; ++k) {
            const float wk = expf((sh_top_v[k] - v0) * inv_t);
            sh_w[k] = wk;
            sum_p += wk;
        }
        const float p_thresh = p.top_p * sum_p;
        float cum = 0.0f;
        int M = 0;
        double norm_sum = 0.0;
        for (int k = 0; k < n_valid; ++k) {
            if (k > 0 && p.top_p < 1.0f && cum >= p_thresh) break;
            cum += sh_w[k];
            norm_sum += static_cast<double>(sh_w[k]);
            dst->tok_ids[k] = sh_top_i[k];
            ++M;
        }
        const double inv_norm = (norm_sum > 0.0) ? (1.0 / norm_sum) : 0.0;
        for (int k = 0; k < M; ++k) {
            dst->probs[k] = (norm_sum > 0.0)
                ? static_cast<float>(static_cast<double>(sh_w[k]) * inv_norm)
                : ((k == 0) ? 1.0f : 0.0f);
        }
        dst->count = M;
    }
}

inline void launch_sample_top20_extract_dist_248k_dev(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    TargetTopKDist* out_dist,
    int T, int V,
    const SampleParamsDevice* d_params,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    cudaStream_t stream = nullptr
) {
    constexpr int NB = 256;
    sample_top20_stage1_dev_kernel<<<dim3(NB, T), 256, 0, stream>>>(
        Logits, blk_val_scratch, blk_idx_scratch, V, d_params, token_counts, batch_toks);
    extract_target_topk_probs_stage2_dev_kernel<<<T, 256, 0, stream>>>(
        blk_val_scratch, blk_idx_scratch, out_dist, V, d_params);
}

// ============================================================================
// Wave Z4b (W-1): Depth-2 Pre-Queued Self-Chained Decode Control Kernels (0B Spills!)
//   - `chain_init_kernel`: pass-by-value single-launch setup (0 H2D DMA!)
//   - `chain_cond_gate_kernel`: reads `d_ctrl->active`, drives CUDA 12.4+ IF conditional node
//   - `chain_epilogue_advance_kernel`: advances `dTokIn`/`dPosIds`/`ple_target_seq` on-device,
//     clears `d_ctrl->active` on EOS so already-queued next graph skips body with 0 state mutation,
//     and publishes output token to mapped host slot LAST via `st.release.sys.global.s32`!
// ============================================================================
struct ChainControlDevice {
    int32_t  active;            // 1 = run conditional body, 0 = EOS reached -> skip body!
    int32_t  eos0;              // primary EOS token ID (-1 if none)
    int32_t  eos1;              // secondary EOS token ID (-1 if none)
    int32_t  vocab_size;        // V
    uint64_t ple_target_seq[2]; // per-slot expected host PLE ready seq (+= 2 in IF epilogue, [0] += 1 in WHILE)
    uint32_t steps_executed;    // exact count of conditional bodies executed in chain
    uint32_t max_steps;         // max iterations for WHILE single-launch chunk (<= 128 for TDR safety!)
};

__device__ __forceinline__ int32_t optc_load_acquire_sys_s32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t v = 0;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    int32_t v = *reinterpret_cast<const volatile int32_t*>(ptr);
    __threadfence_system();
    return v;
#endif
}

__global__ void chain_init_kernel(
    ChainControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice* __restrict__ d_sp,
    int32_t*            __restrict__ d_tok_in,
    int32_t*            __restrict__ d_pos_ids,
    SampleParamsDevice sp_val,
    int32_t first_tok,
    int32_t first_pos,
    int32_t eos0,
    int32_t eos1,
    int32_t vocab_size,
    uint64_t seq0,
    uint64_t seq1,
    uint32_t max_steps = 0u
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_ctrl->active            = 1;
        d_ctrl->eos0              = eos0;
        d_ctrl->eos1              = eos1;
        d_ctrl->vocab_size        = vocab_size;
        d_ctrl->ple_target_seq[0] = seq0;
        d_ctrl->ple_target_seq[1] = seq1;
        d_ctrl->steps_executed    = 0u;
        d_ctrl->max_steps         = max_steps;
        if (d_sp != nullptr)      *d_sp = sp_val;
        if (d_tok_in != nullptr)  *d_tok_in = first_tok;
        if (d_pos_ids != nullptr) *d_pos_ids = first_pos;
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
__global__ void chain_cond_gate_kernel(
    const int32_t* __restrict__ d_active,
    cudaGraphConditionalHandle cond_handle
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const unsigned int run = (*d_active != 0) ? 1u : 0u;
        cudaGraphSetConditional(cond_handle, run);
    }
}

// Wave Z4b (W-1v2): Single-Launch `cudaGraphCondTypeWhile` Epilogue Kernel (0B Spills!)
// Advances `dTokIn`/`dPosIds`/`ple_target_seq[0]`, checks EOS / `max_steps` / mapped `d_host_cancel_mapped`,
// calls `cudaGraphSetConditional(while_handle, keep_going)` directly inside the WHILE body (ZERO inter-graph
// WDDM launch boundaries!), and publishes `tok` to `d_out_ring_mapped[step]` LAST via `st.release.sys`!
__global__ void chain_while_epilogue_kernel(
    const int32_t*      __restrict__ d_tok_in_out,         // [1] device sampler output
    int32_t*            __restrict__ d_next_tok_in,        // [1] dTokIn
    int32_t*            __restrict__ d_pos_ids,            // [1] dPosIds
    ChainControlDevice* __restrict__ d_ctrl,               // [1] chain control block
    int32_t*            __restrict__ d_out_ring_mapped,    // [max_chunk_steps] mapped host token ring
    const int32_t*      __restrict__ d_host_cancel_mapped, // [1] mapped host cancel flag (0=run, 1=stop)
    cudaGraphConditionalHandle while_handle
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t  tok   = *d_tok_in_out;
        const uint32_t step  = d_ctrl->steps_executed;
        const uint32_t nexts = step + 1u;
        const int32_t  eos0  = d_ctrl->eos0;
        const int32_t  eos1  = d_ctrl->eos1;
        const int32_t  V     = d_ctrl->vocab_size;
        const bool is_eos    = (tok == eos0) || (tok == eos1) || (tok < 0) || (tok >= V);
        const bool is_last   = (nexts >= d_ctrl->max_steps);
        const bool canceled  = (d_host_cancel_mapped != nullptr) && (optc_load_acquire_sys_s32(d_host_cancel_mapped) != 0);
        const bool keep      = (!is_eos && !is_last && !canceled);
        if (keep) {
            *d_next_tok_in = tok;
            *d_pos_ids     = *d_pos_ids + 1;
            d_ctrl->ple_target_seq[0] += 1ULL;
        } else {
            d_ctrl->active = 0;
        }
        d_ctrl->steps_executed = nexts;
        cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
        optc_store_release_sys_s32(d_out_ring_mapped + step, tok);
    }
}
#endif

__global__ void chain_epilogue_advance_kernel(
    const int32_t*      __restrict__ d_tok_in_out,      // [1] device output token written by sampler
    int32_t*            __restrict__ d_next_tok_in,     // [1] dTokIn (advanced on-device for next step)
    int32_t*            __restrict__ d_pos_ids,         // [1] dPosIds (incremented += 1 on-device)
    ChainControlDevice* __restrict__ d_ctrl,            // [1] chain control block
    int32_t*            __restrict__ d_out_mapped_slot, // [1] mapped host output slot (st.release.sys LAST!)
    int slot
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t tok  = *d_tok_in_out;
        const int32_t eos0 = d_ctrl->eos0;
        const int32_t eos1 = d_ctrl->eos1;
        const int32_t V    = d_ctrl->vocab_size;
        const bool is_eos  = (tok == eos0) || (tok == eos1) || (tok < 0) || (tok >= V);
        if (is_eos) {
            d_ctrl->active = 0;
        } else {
            *d_next_tok_in = tok;
            *d_pos_ids     = *d_pos_ids + 1;
        }
        d_ctrl->ple_target_seq[slot & 1] += 2ULL;
        d_ctrl->steps_executed           += 1u;
        optc_store_release_sys_s32(d_out_mapped_slot, tok);
    }
}

} // namespace optc::kernels
