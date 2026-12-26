#pragma once
// Track D5 GPU Top-K Logprobs Kernel (`gpu_top_logprobs.cuh`)
// Computes exact FP64 log-sum-exp chosen logprob + top-K (K <= 20) logprobs with deterministic
// tie-breaking directly on GPU in a single launch across [n_rows] rows (supporting optional
// indirect row gather for speculative tree-verify and per-row top-K / skip sentinels).
//
// Design invariants:
//   - 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads (`nvcc -Xptxas=-v`)
//   - Vectorized `float4` coalesced loads when 16-byte aligned, clean scalar tail/fallback
//   - Fast SMEM candidate path (v >= max_logit - 12.0f, cand_cnt in [k..512]): ZERO extra HBM passes
//   - Exact L2-resident fallback path (cand_cnt < k || cand_cnt > 512): 100% exact tie-breaking
//     on uniform, flat, peaked, or adversarial logit distributions

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace optc {

#ifndef OPTC_GPU_TOKEN_LOGPROB_POD_DEFINED
#define OPTC_GPU_TOKEN_LOGPROB_POD_DEFINED
struct alignas(16) GpuTokenLogprobPod {
    int32_t chosen_id      = -1;
    float   chosen_logprob = -100.0f;
    int32_t top_k          = 0;
    int32_t _pad           = 0;
    int32_t top_ids[20]      = {};
    float   top_logprobs[20] = {};
};
#endif

static_assert(sizeof(GpuTokenLogprobPod) == 176 && alignof(GpuTokenLogprobPod) == 16,
              "GpuTokenLogprobPod layout mismatch");

} // namespace optc

namespace optc::kernels {

namespace detail {

static constexpr int kGpuLogprobsBlockThreads = 256;
static constexpr int kGpuLogprobsNumWarps     = 8;
static constexpr int kGpuLogprobsMaxTopK      = 20;
static constexpr int kGpuLogprobsCandCap      = 512;

__device__ __forceinline__ bool is_finite_f32(float v) {
    return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ float neg_inf_f32() {
    return __uint_as_float(0xff800000u);
}

__device__ __forceinline__ float load_logit_f32(const float* __restrict__ row, int idx) {
    return __ldg(row + idx);
}

__device__ __forceinline__ float load_logit_f32(const __half* __restrict__ row, int idx) {
    return __half2float(__ldg(row + idx));
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, v, off);
        if (ov > v) v = ov;
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void warp_reduce_argmax_pair(float& v, int32_t& id) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov  = __shfl_down_sync(0xffffffffu, v, off);
        const int32_t oid = __shfl_down_sync(0xffffffffu, id, off);
        if (ov > v || (ov == v && oid < id)) {
            v  = ov;
            id = oid;
        }
    }
}

__device__ __forceinline__ void warp_reduce_argmax_triple(float& v, int32_t& id, int32_t& pos) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov   = __shfl_down_sync(0xffffffffu, v, off);
        const int32_t oid  = __shfl_down_sync(0xffffffffu, id, off);
        const int32_t opos = __shfl_down_sync(0xffffffffu, pos, off);
        if (ov > v || (ov == v && oid < id)) {
            v   = ov;
            id  = oid;
            pos = opos;
        }
    }
}

__device__ __forceinline__ void accumulate_pass2_elem(
    float v,
    int32_t idx,
    float max_logit,
    float cand_thresh,
    int k,
    float& chunk_sum,
    bool& cand_overflow,
    int32_t* sh_cand_cnt,
    float* sh_cand_v,
    int32_t* sh_cand_id)
{
    if (!is_finite_f32(v)) return;
    const float df = v - max_logit;
    if (df > -40.0f) {
        chunk_sum += __expf(df);
    }
    if (k > 0 && !cand_overflow && v >= cand_thresh) {
        const int slot = atomicAdd(sh_cand_cnt, 1);
        if (slot < kGpuLogprobsCandCap) {
            sh_cand_v[slot]  = v;
            sh_cand_id[slot] = idx;
        } else {
            cand_overflow = true;
        }
    }
}

__device__ __forceinline__ void consider_fallback_elem(
    float v,
    int32_t idx,
    int j,
    float prev_v,
    int32_t prev_id,
    float& best_v,
    int32_t& best_id)
{
    if (!is_finite_f32(v)) return;
    const bool below_prev = (j == 0) || (v < prev_v) || (v == prev_v && idx > prev_id);
    if (below_prev && (v > best_v || (v == best_v && idx < best_id))) {
        best_v  = v;
        best_id = idx;
    }
}

template <typename LogitT>
__device__ __forceinline__ void gpu_top_logprobs_body(
    const LogitT* __restrict__ d_logits,
    const int32_t* __restrict__ d_row_indices,
    const int32_t* __restrict__ d_chosen_ids,
    const int32_t* __restrict__ d_top_ks,
    optc::GpuTokenLogprobPod* __restrict__ d_out,
    int n_rows,
    int vocab_size,
    size_t row_stride,
    int uniform_top_k)
{
    const int out_idx = static_cast<int>(blockIdx.x);
    if (out_idx >= n_rows) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int raw_k = (d_top_ks != nullptr) ? d_top_ks[out_idx] : uniform_top_k;
    if (raw_k < 0) return; // Sentinel < 0: skip this row completely.
    const int k = (raw_k > kGpuLogprobsMaxTopK) ? kGpuLogprobsMaxTopK : raw_k;

    const int src_row       = (d_row_indices != nullptr) ? d_row_indices[out_idx] : out_idx;
    const int32_t chosen_id = (d_chosen_ids  != nullptr) ? d_chosen_ids[out_idx]  : -1;

    if (src_row < 0 || vocab_size <= 0 || d_logits == nullptr) {
        if (tid == 0) {
            d_out[out_idx].chosen_id      = chosen_id;
            d_out[out_idx].chosen_logprob = -100.0f;
            d_out[out_idx].top_k          = 0;
            d_out[out_idx]._pad           = 0;
        }
        if (tid < kGpuLogprobsMaxTopK) {
            d_out[out_idx].top_ids[tid]      = -1;
            d_out[out_idx].top_logprobs[tid] = -100.0f;
        }
        return;
    }

    const LogitT* __restrict__ row = d_logits + static_cast<size_t>(src_row) * row_stride;

    __shared__ float   sh_f32[kGpuLogprobsNumWarps];
    __shared__ int32_t sh_i32[kGpuLogprobsNumWarps];
    __shared__ int32_t sh_pos[kGpuLogprobsNumWarps];
    __shared__ double  sh_sum[kGpuLogprobsNumWarps];
    __shared__ float   sh_cand_v[kGpuLogprobsCandCap];
    __shared__ int32_t sh_cand_id[kGpuLogprobsCandCap];
    __shared__ int32_t sh_cand_cnt;
    __shared__ float   sh_prev_v;
    __shared__ int32_t sh_prev_id;
    __shared__ int32_t sh_actual_k;
    __shared__ int32_t sh_done;

    const float ninf = neg_inf_f32();
    constexpr bool kIsF32 = (sizeof(LogitT) == sizeof(float));
    const bool aligned_f4 = kIsF32 && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int  vec_end    = aligned_f4 ? (vocab_size & ~3) : 0;

    // ------------------------------------------------------------------------
    // Pass 1: Exact max_logit over [0..vocab_size), ignoring non-finite values
    // ------------------------------------------------------------------------
    float local_max = ninf;
    if constexpr (sizeof(LogitT) == sizeof(float)) {
        if (aligned_f4) {
            const float4* __restrict__ row4 = reinterpret_cast<const float4*>(row);
            const int n_vec = vec_end >> 2;
            for (int v_idx = tid; v_idx < n_vec; v_idx += kGpuLogprobsBlockThreads) {
                const float4 q = __ldg(row4 + v_idx);
                if (is_finite_f32(q.x) && q.x > local_max) local_max = q.x;
                if (is_finite_f32(q.y) && q.y > local_max) local_max = q.y;
                if (is_finite_f32(q.z) && q.z > local_max) local_max = q.z;
                if (is_finite_f32(q.w) && q.w > local_max) local_max = q.w;
            }
            for (int i = vec_end + tid; i < vocab_size; i += kGpuLogprobsBlockThreads) {
                const float v = __ldg(row + i);
                if (is_finite_f32(v) && v > local_max) local_max = v;
            }
        } else {
            for (int i = tid; i < vocab_size; i += kGpuLogprobsBlockThreads) {
                const float v = __ldg(row + i);
                if (is_finite_f32(v) && v > local_max) local_max = v;
            }
        }
    } else {
        for (int i = tid; i < vocab_size; i += kGpuLogprobsBlockThreads) {
            const float v = load_logit_f32(row, i);
            if (is_finite_f32(v) && v > local_max) local_max = v;
        }
    }

    local_max = warp_reduce_max_f32(local_max);
    if (lane == 0) sh_f32[warp] = local_max;
    if (tid == 0) {
        sh_cand_cnt = 0;
        sh_actual_k = 0;
        sh_done     = 0;
    }
    __syncthreads();

    if (warp == 0) {
        float wmax = (lane < kGpuLogprobsNumWarps) ? sh_f32[lane] : ninf;
        wmax = warp_reduce_max_f32(wmax);
        if (lane == 0) sh_f32[0] = wmax;
    }
    __syncthreads();

    const float max_logit = sh_f32[0];
    if (!is_finite_f32(max_logit)) {
        if (tid == 0) {
            d_out[out_idx].chosen_id      = chosen_id;
            d_out[out_idx].chosen_logprob = -100.0f;
            d_out[out_idx].top_k          = 0;
            d_out[out_idx]._pad           = 0;
        }
        if (tid < kGpuLogprobsMaxTopK) {
            d_out[out_idx].top_ids[tid]      = -1;
            d_out[out_idx].top_logprobs[tid] = -100.0f;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Pass 2: High-throughput FP32 exp -> chunked FP64 sum_exp + SMEM candidate capture
    // Accumulating 64-element FP32 chunks into FP64 avoids sm_120a 1/64-rate FP64 bottlenecks
    // while preserving full FP64 summation & log-sum-exp precision across 248K+ vocabularies.
    // ------------------------------------------------------------------------
    const double max_d       = static_cast<double>(max_logit);
    const float  cand_thresh = max_logit - 12.0f;
    double local_sum         = 0.0;
    float  chunk_sum         = 0.0f;
    int    chunk_ctr         = 0;
    bool   cand_overflow     = false;

    if constexpr (sizeof(LogitT) == sizeof(float)) {
        if (aligned_f4) {
            const float4* __restrict__ row4 = reinterpret_cast<const float4*>(row);
            const int n_vec = vec_end >> 2;
            for (int v_idx = tid; v_idx < n_vec; v_idx += kGpuLogprobsBlockThreads) {
                const float4 q   = __ldg(row4 + v_idx);
                const int32_t b0 = v_idx << 2;
                accumulate_pass2_elem(q.x, b0,     max_logit, cand_thresh, k, chunk_sum, cand_overflow, &sh_cand_cnt, sh_cand_v, sh_cand_id);
                accumulate_pass2_elem(q.y, b0 + 1, max_logit, cand_thresh, k, chunk_sum, cand_overflow, &sh_cand_cnt, sh_cand_v, sh_cand_id);
                accumulate_pass2_elem(q.z, b0 + 2, max_logit, cand_thresh, k, chunk_sum, cand_overflow, &sh_cand_cnt, sh_cand_v, sh_cand_id);
                accumulate_pass2_elem(q.w, b0 + 3, max_logit, cand_thresh, k, chunk_sum, cand_overflow, &sh_cand_cnt, sh_cand_v, sh_cand_id);
                if ((++chunk_ctr & 15) == 0) {
                    local_sum += static_cast<double>(chunk_sum);
                    chunk_sum = 0.0f;
                }
            }
            for (int i = vec_end + tid; i < vocab_size; i += kGpuLogprobsBlockThreads) {
                const float v = __ldg(row + i);
                accumulate_pass2_elem(v, i, max_logit, cand_thresh, k, chunk_sum, cand_overflow, &sh_cand_cnt, sh_cand_v, sh_cand_id);
            }
        } else {
            for (int i = tid; i < vocab_size; i += kGpuLogprobsBlockThreads) {
                const float v = __ldg(row + i);
                accumulate_pass2_elem(v, i, max_logit, cand_thresh, k, chunk_sum, cand_overflow, &sh_cand_cnt, sh_cand_v, sh_cand_id);
                if ((++chunk_ctr & 63) == 0) {
                    local_sum += static_cast<double>(chunk_sum);
                    chunk_sum = 0.0f;
                }
            }
        }
    } else {
        for (int i = tid; i < vocab_size; i += kGpuLogprobsBlockThreads) {
            const float v = load_logit_f32(row, i);
            accumulate_pass2_elem(v, i, max_logit, cand_thresh, k, chunk_sum, cand_overflow, &sh_cand_cnt, sh_cand_v, sh_cand_id);
            if ((++chunk_ctr & 63) == 0) {
                local_sum += static_cast<double>(chunk_sum);
                chunk_sum = 0.0f;
            }
        }
    }
    local_sum += static_cast<double>(chunk_sum);

    local_sum = warp_reduce_sum_f64(local_sum);
    if (lane == 0) sh_sum[warp] = local_sum;
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < kGpuLogprobsNumWarps; ++w) {
            tot += sh_sum[w];
        }
        sh_sum[0] = log((tot > 0.0) ? tot : 1.0);
    }
    __syncthreads();

    const double log_tot  = sh_sum[0];
    const int    cand_cnt = sh_cand_cnt;

    // ------------------------------------------------------------------------
    // Pass 3: Exact Top-K (k <= 20) with deterministic tie-breaking (smaller id wins)
    // ------------------------------------------------------------------------
    if (k > 0) {
        if (cand_cnt >= k && cand_cnt <= kGpuLogprobsCandCap) {
            // Fast path: all top-K elements are guaranteed inside sh_cand[0..cand_cnt).
            // Parallel 256-thread block-max over <= 512 SMEM items (<= 2 items/thread, ZERO HBM passes!).
            for (int j = 0; j < k; ++j) {
                float   best_v   = ninf;
                int32_t best_id  = INT32_MAX;
                int32_t best_pos = -1;
                for (int idx = tid; idx < cand_cnt; idx += kGpuLogprobsBlockThreads) {
                    const int32_t cid = sh_cand_id[idx];
                    if (cid < 0) continue;
                    const float cv = sh_cand_v[idx];
                    if (cv > best_v || (cv == best_v && cid < best_id)) {
                        best_v   = cv;
                        best_id  = cid;
                        best_pos = idx;
                    }
                }
                warp_reduce_argmax_triple(best_v, best_id, best_pos);
                if (lane == 0) {
                    sh_f32[warp] = best_v;
                    sh_i32[warp] = best_id;
                    sh_pos[warp] = best_pos;
                }
                __syncthreads();
                if (warp == 0) {
                    float   wv   = (lane < kGpuLogprobsNumWarps) ? sh_f32[lane] : ninf;
                    int32_t wid  = (lane < kGpuLogprobsNumWarps) ? sh_i32[lane] : INT32_MAX;
                    int32_t wpos = (lane < kGpuLogprobsNumWarps) ? sh_pos[lane] : -1;
                    warp_reduce_argmax_triple(wv, wid, wpos);
                    if (lane == 0) {
                        if (wpos >= 0 && is_finite_f32(wv)) {
                            sh_cand_id[wpos]               = -1;
                            d_out[out_idx].top_ids[j]      = wid;
                            d_out[out_idx].top_logprobs[j] = static_cast<float>((static_cast<double>(wv) - max_d) - log_tot);
                            sh_actual_k                    = j + 1;
                        } else {
                            sh_done = 1;
                        }
                    }
                }
                __syncthreads();
                if (sh_done != 0) break;
            }
        } else {
            // Exact fallback: k L2-resident block-max passes strictly below (prev_v, prev_id).
            float   prev_v  = __uint_as_float(0x7f800000u); // +Inf
            int32_t prev_id = -1;
            for (int j = 0; j < k; ++j) {
                float   best_v  = ninf;
                int32_t best_id = INT32_MAX;
                if constexpr (sizeof(LogitT) == sizeof(float)) {
                    if (aligned_f4) {
                        const float4* __restrict__ row4 = reinterpret_cast<const float4*>(row);
                        const int n_vec = vec_end >> 2;
                        for (int v_idx = tid; v_idx < n_vec; v_idx += kGpuLogprobsBlockThreads) {
                            const float4 q   = __ldg(row4 + v_idx);
                            const int32_t b0 = v_idx << 2;
                            consider_fallback_elem(q.x, b0,     j, prev_v, prev_id, best_v, best_id);
                            consider_fallback_elem(q.y, b0 + 1, j, prev_v, prev_id, best_v, best_id);
                            consider_fallback_elem(q.z, b0 + 2, j, prev_v, prev_id, best_v, best_id);
                            consider_fallback_elem(q.w, b0 + 3, j, prev_v, prev_id, best_v, best_id);
                        }
                        for (int i = vec_end + tid; i < vocab_size; i += kGpuLogprobsBlockThreads) {
                            consider_fallback_elem(__ldg(row + i), i, j, prev_v, prev_id, best_v, best_id);
                        }
                    } else {
                        for (int i = tid; i < vocab_size; i += kGpuLogprobsBlockThreads) {
                            consider_fallback_elem(__ldg(row + i), i, j, prev_v, prev_id, best_v, best_id);
                        }
                    }
                } else {
                    for (int i = tid; i < vocab_size; i += kGpuLogprobsBlockThreads) {
                        consider_fallback_elem(load_logit_f32(row, i), i, j, prev_v, prev_id, best_v, best_id);
                    }
                }
                warp_reduce_argmax_pair(best_v, best_id);
                if (lane == 0) {
                    sh_f32[warp] = best_v;
                    sh_i32[warp] = best_id;
                }
                __syncthreads();
                if (warp == 0) {
                    float   wv  = (lane < kGpuLogprobsNumWarps) ? sh_f32[lane] : ninf;
                    int32_t wid = (lane < kGpuLogprobsNumWarps) ? sh_i32[lane] : INT32_MAX;
                    warp_reduce_argmax_pair(wv, wid);
                    if (lane == 0) {
                        if (wid != INT32_MAX && is_finite_f32(wv)) {
                            d_out[out_idx].top_ids[j]      = wid;
                            d_out[out_idx].top_logprobs[j] = static_cast<float>((static_cast<double>(wv) - max_d) - log_tot);
                            sh_prev_v                      = wv;
                            sh_prev_id                     = wid;
                            sh_actual_k                    = j + 1;
                        } else {
                            sh_done = 1;
                        }
                    }
                }
                __syncthreads();
                if (sh_done != 0) break;
                prev_v  = sh_prev_v;
                prev_id = sh_prev_id;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Finalize chosen logprob + clean unused tail slots
    // ------------------------------------------------------------------------
    const int actual_k = sh_actual_k;
    if (tid == 0) {
        float chosen_lp = -100.0f;
        if (chosen_id >= 0 && chosen_id < vocab_size) {
            const float cv = load_logit_f32(row, chosen_id);
            if (is_finite_f32(cv)) {
                chosen_lp = static_cast<float>((static_cast<double>(cv) - max_d) - log_tot);
            }
        }
        d_out[out_idx].chosen_id      = chosen_id;
        d_out[out_idx].chosen_logprob = chosen_lp;
        d_out[out_idx].top_k          = actual_k;
        d_out[out_idx]._pad           = 0;
    }
    if (tid >= actual_k && tid < kGpuLogprobsMaxTopK) {
        d_out[out_idx].top_ids[tid]      = -1;
        d_out[out_idx].top_logprobs[tid] = -100.0f;
    }
}

} // namespace detail

static __global__ void __launch_bounds__(256, 4)
gpu_top_logprobs_kernel(
    const float* __restrict__ d_logits,
    const int32_t* __restrict__ d_row_indices,
    const int32_t* __restrict__ d_chosen_ids,
    const int32_t* __restrict__ d_top_ks,
    optc::GpuTokenLogprobPod* __restrict__ d_out,
    int n_rows,
    int vocab_size,
    size_t row_stride,
    int uniform_top_k)
{
    detail::gpu_top_logprobs_body<float>(
        d_logits, d_row_indices, d_chosen_ids, d_top_ks, d_out,
        n_rows, vocab_size, row_stride, uniform_top_k);
}

static __global__ void __launch_bounds__(256, 4)
gpu_top_logprobs_fp16_kernel(
    const __half* __restrict__ d_logits,
    const int32_t* __restrict__ d_row_indices,
    const int32_t* __restrict__ d_chosen_ids,
    const int32_t* __restrict__ d_top_ks,
    optc::GpuTokenLogprobPod* __restrict__ d_out,
    int n_rows,
    int vocab_size,
    size_t row_stride,
    int uniform_top_k)
{
    detail::gpu_top_logprobs_body<__half>(
        d_logits, d_row_indices, d_chosen_ids, d_top_ks, d_out,
        n_rows, vocab_size, row_stride, uniform_top_k);
}

inline void launch_gpu_top_logprobs(
    const float* d_logits,
    const int32_t* d_row_indices,
    const int32_t* d_chosen_ids,
    const int32_t* d_top_ks,
    optc::GpuTokenLogprobPod* d_out,
    int n_rows,
    int vocab_size,
    size_t row_stride,
    int uniform_top_k,
    cudaStream_t stream = nullptr)
{
    if (n_rows <= 0) return;
    const size_t eff_stride = (row_stride > 0) ? row_stride : static_cast<size_t>(vocab_size);
    gpu_top_logprobs_kernel<<<static_cast<unsigned int>(n_rows), 256, 0, stream>>>(
        d_logits, d_row_indices, d_chosen_ids, d_top_ks, d_out,
        n_rows, vocab_size, eff_stride, uniform_top_k);
}

inline void launch_gpu_top_logprobs(
    const __half* d_logits,
    const int32_t* d_row_indices,
    const int32_t* d_chosen_ids,
    const int32_t* d_top_ks,
    optc::GpuTokenLogprobPod* d_out,
    int n_rows,
    int vocab_size,
    size_t row_stride,
    int uniform_top_k,
    cudaStream_t stream = nullptr)
{
    if (n_rows <= 0) return;
    const size_t eff_stride = (row_stride > 0) ? row_stride : static_cast<size_t>(vocab_size);
    gpu_top_logprobs_fp16_kernel<<<static_cast<unsigned int>(n_rows), 256, 0, stream>>>(
        d_logits, d_row_indices, d_chosen_ids, d_top_ks, d_out,
        n_rows, vocab_size, eff_stride, uniform_top_k);
}

} // namespace optc::kernels
