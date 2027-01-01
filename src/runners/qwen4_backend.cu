// Qwen4-Exp CUDA Kernel & Engine Backend TU (`src/runners/qwen4_backend.cu`, sm_120a, -rdc=false)
// Single CUDA TU owning `engine.hpp`, `drafter.hpp`, `drafter_v3_ar.hpp`, `drafter_dmtp.hpp`,
// `dmtp_tree.hpp`, `solospec_m3.hpp`, and the 5 Qwen4 local helper kernels.
// Zero LNK2005 duplicate symbols, 100% identical PTXAS/SASS!

#include "qwen4_backend.hpp"

#include "optc/drafter.hpp"
#include "optc/drafter_v3_ar.hpp"
#include "optc/drafter_dmtp.hpp"
#include "optc/dmtp_tree.hpp"
#include "optc/solospec_m3.hpp"
#include "optc/nemochonk_fast_loader.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <utility>

namespace optc::kernels {
#if defined(PHYLOTIC_ENABLE_MUSE) && PHYLOTIC_ENABLE_MUSE
void qwen4_z6_ensure_nvfp4_tma_ready();
bool qwen4_z6_launch_nvfp4_tma_raw_1t(
    const uint32_t* X_q4,
    const uint8_t*  X_s1,
    const uint32_t* W_q4,
    const uint8_t*  W_s1,
    const float*    W_s2,
    __nv_bfloat16*  Y_bf16,
    int M, int N, int K,
    cudaStream_t stream);
#endif
void qwen4_a1_ensure_moe_tma_ready();
bool qwen4_a1_launch_moe_tma_gu_1t(
    const uint32_t* X_q4_hi, const uint8_t* X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    int max_tiles, int E, int H, int I,
    cudaStream_t stream, bool swizzle_l2);
bool qwen4_a1_launch_moe_tma_down_1t(
    const uint32_t* M_q4_hi, const uint8_t* M_s1_hi,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    __nv_bfloat16* Y_moe_bf16,
    int max_tiles, int M_total, int E, int H, int I,
    cudaStream_t stream, bool swizzle_l2, bool write_out_slots, int h_beg, int out_stride);
void qwen4_a4_ensure_ready();
bool qwen4_a4_launch_router_v4_gsh(
    const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, float*,
    int32_t*, float*, uint8_t*, int32_t*, int32_t*, int, int, int, cudaStream_t);
void qwen4_a5_launch_gdn_stage2_ws(
    float*, const __nv_bfloat16*, const __nv_bfloat16*,
    __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, float*,
    __nv_bfloat16*, int, int, int, int, cudaStream_t);
bool qwen4_a5_launch_qsa_dense_k8v8_bkv64(
    const __nv_bfloat16*, const uint32_t*, const float*,
    const int32_t*, const int32_t*,
    const __nv_bfloat16*, int, __nv_bfloat16*,
    int, int, int, float, cudaStream_t,
    const int32_t*, uint32_t*, uint8_t*,
    bool, bool, uint64_t);
void qwen4_a2_build_moe_mixed_tiles(
    const int32_t*, const int32_t*,
    MoeTcTile*, MoeTcTile*, MoeTcTile*,
    int32_t*, int32_t*, int32_t*,
    int, cudaStream_t);
void qwen4_a2_launch_moe_gu_mixed_tail(
    const uint32_t*, const uint8_t*,
    const uint64_t*, const uint8_t*, const float*,
    const uint64_t*, const uint8_t*, const float*,
    const int32_t*, const int32_t*, const int32_t*,
    const MoeTcTile*, const int32_t*,
    const MoeTcTile*, const int32_t*,
    uint32_t*, uint8_t*,
    int, int, int, cudaStream_t, bool);
void qwen4_a2_launch_moe_down_mixed_tail(
    const uint32_t*, const uint8_t*,
    const uint64_t*, const uint8_t*, const float*,
    const int32_t*, const int32_t*, const int32_t*,
    const float*,
    const MoeTcTile*, const int32_t*,
    const MoeTcTile*, const int32_t*,
    __nv_bfloat16*,
    int, int, int, cudaStream_t, bool, bool, int, int);
void qwen4_a2_launch_moe_uniform_bm_1t(
    const uint32_t*, const uint8_t*,
    const uint64_t*, const uint8_t*, const float*,
    const uint64_t*, const uint8_t*, const float*,
    const uint64_t*, const uint8_t*, const float*,
    const int32_t*, const int32_t*,
    const int32_t*, const int32_t*, const float*,
    MoeTcTile*, int32_t*,
    uint32_t*, uint8_t*,
    __nv_bfloat16*,
    int, int, int, int, int,
    cudaStream_t, bool, bool, bool, int, int);
} // namespace optc::kernels

namespace optc::q4 {

// ============================================================================
// ABI Parity Static Assertions (Zero Layout Drift!)
// ============================================================================
static_assert(kMaxGumbelTopK == kernels::kMaxGumbelTopK);
static_assert(kSamplerMaxTopK == kernels::kSamplerMaxTopK);
static_assert(kSoloSpecMaxTopK == optc::kSoloSpecMaxTopK);
static_assert(kMaxFastChainDepth == v3::kMaxFastChainDepth);
static_assert(kV3TopKOut == v3::kTopKOut);
static_assert(kDmtpLayers == dmtp::kDmtpLayers);
static_assert(kDmtpTaps == dmtp::kDmtpTaps);
static_assert(kDmtpBlock == dmtp::kDmtpBlock);
static_assert(kDmtpMaxBlock == dmtp::kDmtpMaxBlock);
static_assert(kDmtpTotalDrafts == dmtp::kDmtpTotalDrafts);
static_assert(kDmtpMaxTotalDrafts == dmtp::kDmtpMaxTotalDrafts);
static_assert(kDmtpMaxScoredSlots == dmtp::kDmtpMaxScoredSlots);
static_assert(kDmtpSelectorTopK == dmtp::kDmtpSelectorTopK);
static_assert(kDmtpRing == dmtp::kDmtpRing);

static_assert(sizeof(SampleParamsDevice) == sizeof(kernels::SampleParamsDevice));
static_assert(sizeof(TargetTopKDist) == sizeof(kernels::TargetTopKDist));
static_assert(sizeof(LmHeadInt6View) == sizeof(optc::LmHeadInt6View));
static_assert(sizeof(DrafterWeightFmt) == sizeof(optc::DrafterWeightFmt));
static_assert(sizeof(V3LinearFmt) == sizeof(v3::LinearFmt));
static_assert(sizeof(DraftTree16Config) == sizeof(optc::DraftTree16Config));
static_assert(sizeof(FastChainResult) == sizeof(optc::FastChainResult));
static_assert(sizeof(DmtpSamplingConfig) == sizeof(dmtp::DmtpSamplingConfig));
static_assert(sizeof(DmtpDraftDist) == sizeof(dmtp::DmtpDraftDist));
static_assert(sizeof(DmtpBranchContinuations) == sizeof(dmtp::DmtpBranchContinuations));
static_assert(sizeof(DmtpTreeExtras) == sizeof(dmtp::DmtpTreeExtras));
static_assert(sizeof(DmtpWinNodes16) == sizeof(dmtp::DmtpWinNodes16));
static_assert(sizeof(DmtpTreePlan) == sizeof(optc::DmtpTreePlan));
static_assert(sizeof(SoloSpecGpuTreeOut) == sizeof(optc::SoloSpecGpuTreeOut));
static_assert(sizeof(SoloSpecGpuGreedyVerifyOut) == sizeof(optc::SoloSpecGpuGreedyVerifyOut));
static_assert(sizeof(PleNgramHistory) == sizeof(optc::PleNgramHistory));
static_assert(sizeof(SpeculativeStats) == sizeof(optc::SpeculativeStats));
static_assert(sizeof(FastChainVerifyResult) == sizeof(optc::FastChainVerifyResult));
static_assert(sizeof(SoloRecurrentSlabInfo) == sizeof(OptcEngine::SoloRecurrentSlabInfo));
static_assert(sizeof(DmtpBatchKvSlabDesc) == sizeof(dmtp::DmtpBatchKvSlabDesc));
static_assert(sizeof(DmtpBatchIngestSeq) == sizeof(dmtp::DmtpBatchIngestSeq));
static_assert(sizeof(DmtpBatchDraftSeq) == sizeof(dmtp::DmtpBatchDraftSeq));
static_assert(sizeof(optc::GpuTokenLogprobPod) == 176 && alignof(optc::GpuTokenLogprobPod) == 16);

void compute_dmtp_batch_kv_slab_layout(
    int32_t n_dmtp_layers, int32_t mtp_kv_dim,
    size_t& out_off_mtp_kv, size_t& out_total_bytes) noexcept
{
    dmtp::compute_batch_kv_slab_layout(n_dmtp_layers, mtp_kv_dim, out_off_mtp_kv, out_total_bytes);
}

namespace {

static __global__ void extract_target_topk_probs_stage2_kernel(
    const float*    __restrict__ blk_val, // [T, 256, K_top] from sample_top20_stage1
    const int32_t*  __restrict__ blk_idx, // [T, 256, K_top]
    kernels::TargetTopKDist* __restrict__ out_dist,// [T] mapped pinned host or device buffer
    int V,
    int K_top,
    float temperature,
    float top_p,
    float min_p = 0.0f
) {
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
    __shared__ float sh_top_v[kernels::kMaxGumbelTopK];
    __shared__ int32_t sh_top_i[kernels::kMaxGumbelTopK];
    __shared__ float sh_w[kernels::kMaxGumbelTopK];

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
        kernels::TargetTopKDist* dst = out_dist + t;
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
        if (temperature <= 0.0f || n_valid == 1) {
            dst->count = 1;
            dst->tok_ids[0] = sh_top_i[0];
            dst->probs[0] = 1.0f;
            return;
        }
        const float inv_t = 1.0f / temperature;
        const float v0 = sh_top_v[0];
        float sum_p = 0.0f;
        for (int k = 0; k < n_valid; ++k) {
            const float wk = expf((sh_top_v[k] - v0) * inv_t);
            sh_w[k] = wk;
            sum_p += wk;
        }
        const float p_thresh = top_p * sum_p;
        const float minp_thresh = (min_p > 0.0f && min_p < 1.0f) ? (min_p * sh_w[0]) : 0.0f;
        float cum = 0.0f;
        int M = 0;
        double norm_sum = 0.0;
        for (int k = 0; k < n_valid; ++k) {
            if (k > 0 && minp_thresh > 0.0f && sh_w[k] < minp_thresh) break;
            if (k > 0 && top_p < 1.0f && cum >= p_thresh) break;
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

__device__ __forceinline__ void dmtp_while_store_release_sys_u64(uint64_t* ptr, uint64_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ int32_t dmtp_while_load_acquire_sys_s32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t val = 0;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
#else
    const int32_t val = *reinterpret_cast<const volatile int32_t*>(ptr);
    __threadfence_system();
    return val;
#endif
}

__device__ __forceinline__ double dmtp_while_philox_next_uniform(
    uint64_t seed, uint64_t stream_id, uint64_t& counter
) {
    uint32_t c0 = static_cast<uint32_t>(counter);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32);
    uint32_t c2 = static_cast<uint32_t>(stream_id);
    uint32_t c3 = static_cast<uint32_t>(stream_id >> 32);
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    ++counter;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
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

static __global__ void dmtp_spec_while_init_kernel(
    DmtpSpecWhileCtrlDevice* __restrict__ ctrl,
    kernels::SampleParamsDevice* __restrict__ d_sp,
    DmtpStepInPacked* __restrict__ d_step_in,
    const DmtpStepInPacked* __restrict__ d_step_in_mapped,
    DmtpSpecWhileCtrlDevice init_ctrl,
    kernels::SampleParamsDevice init_sp
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *ctrl = init_ctrl;
    *d_sp = init_sp;
    *d_step_in = *d_step_in_mapped;
}

template <int T_WHILE>
static __global__ void dmtp_spec_while_prep_verify_kernel(
    DmtpSpecWhileCtrlDevice* __restrict__ ctrl,
    const int32_t* __restrict__ d_drafts_out,
    int32_t* __restrict__ d_tok_in,
    int32_t* __restrict__ d_pos_ids,
    DmtpSpecWhileMappedIO* __restrict__ io_mapped,
    int publish_ple_req
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int32_t V = ctrl->V;
    const int32_t pos0 = ctrl->cur_pos;
    const int32_t anc = ctrl->anchor;
    d_tok_in[0] = anc;
    d_pos_ids[0] = pos0;
    if (publish_ple_req) {
        io_mapped->ple_req_toks[0] = anc;
    }
    #pragma unroll
    for (int k = 0; k < T_WHILE - 1; ++k) {
        int32_t dt = d_drafts_out[k];
        if (dt < 0 || dt >= V) dt = 0;
        d_tok_in[1 + k] = dt;
        d_pos_ids[1 + k] = pos0 + 1 + k;
        if (publish_ple_req) {
            io_mapped->ple_req_toks[1 + k] = dt;
        }
    }
    if (publish_ple_req) {
        const uint64_t next_seq = ctrl->ple_target_seq + 1ULL;
        ctrl->ple_target_seq = next_seq;
        io_mapped->ple_req_round_idx = ctrl->round_idx;
        dmtp_while_store_release_sys_u64(&io_mapped->ple_req_seq, next_seq);
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
template <int T_WHILE, bool IS_SAMPLED>
static __global__ void dmtp_spec_while_verify_epilogue_kernel(
    DmtpSpecWhileCtrlDevice* __restrict__ ctrl,
    const int32_t* __restrict__ d_tok_in,
    const int32_t* __restrict__ d_target_out,
    const kernels::TargetTopKDist* __restrict__ d_target_dists,
    const dmtp::DmtpDraftDist* __restrict__ d_draft_dists,
    DmtpStepInPacked* __restrict__ d_step_in,
    DmtpSpecWhileMappedIO* __restrict__ io_mapped,
    cudaGraphConditionalHandle while_h,
    cudaGraphConditionalHandle if_draft_h
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    __shared__ double sh_res_w[kernels::kMaxGumbelTopK];
    __shared__ int32_t sh_committed[T_WHILE];

    const int K = T_WHILE - 1;
    int n_acc = 0;
    int32_t bonus_tok = 0;

    if constexpr (!IS_SAMPLED) {
        for (int i = 0; i < K; ++i) {
            const int32_t pred = d_target_out[i];
            if (pred == d_tok_in[1 + i]) {
                ++n_acc;
            } else {
                bonus_tok = pred;
                break;
            }
        }
        if (n_acc == K) {
            bonus_tok = d_target_out[K];
        }
    } else {
        uint64_t rng_ctr = ctrl->spec_rng_counter;
        const uint64_t rng_seed = ctrl->spec_rng_seed;
        const uint64_t rng_sid  = ctrl->spec_rng_stream_id;
        bool rejected = false;
        for (int i = 0; i < K; ++i) {
            const kernels::TargetTopKDist& dist = d_target_dists[i];
            const int32_t x = d_tok_in[1 + i];
            double p_x = 0.0;
            for (int k = 0; k < dist.count; ++k) {
                if (dist.tok_ids[k] == x) {
                    p_x = static_cast<double>(dist.probs[k]);
                    break;
                }
            }
            const bool has_q = (d_draft_dists != nullptr && d_draft_dists[i].n > 0);
            double q_x = 0.0;
            if (!has_q) {
                q_x = 1.0;
            } else {
                for (int c = 0; c < d_draft_dists[i].n; ++c) {
                    if (d_draft_dists[i].ids[c] == x) q_x += static_cast<double>(d_draft_dists[i].probs[c]);
                }
            }
            const double alpha = (q_x > 0.0) ? ((p_x / q_x < 1.0) ? (p_x / q_x) : 1.0) : ((p_x > 0.0) ? 1.0 : 0.0);
            const double u = dmtp_while_philox_next_uniform(rng_seed, rng_sid, rng_ctr);
            if (alpha >= 1.0 - 1e-7 || (alpha > 0.0 && u < alpha)) {
                ++n_acc;
                continue;
            }
            double res_sum = 0.0;
            for (int k = 0; k < dist.count; ++k) {
                const int32_t tok = dist.tok_ids[k];
                const double pv = static_cast<double>(dist.probs[k]);
                double qv = 0.0;
                if (!has_q) {
                    qv = (tok == x) ? 1.0 : 0.0;
                } else {
                    for (int c = 0; c < d_draft_dists[i].n; ++c) {
                        if (d_draft_dists[i].ids[c] == tok) qv += static_cast<double>(d_draft_dists[i].probs[c]);
                    }
                }
                const double diff = (pv > qv) ? (pv - qv) : 0.0;
                sh_res_w[k] = diff;
                res_sum += diff;
            }
            int32_t chosen = -1;
            if (res_sum <= 1e-12) {
                double sum = 0.0;
                for (int k = 0; k < dist.count; ++k) sum += static_cast<double>(dist.probs[k]);
                if (sum <= 0.0 || dist.count <= 1) {
                    chosen = dist.tok_ids[0];
                } else {
                    const double u_cat = dmtp_while_philox_next_uniform(rng_seed, rng_sid, rng_ctr) * sum;
                    double acc = 0.0;
                    chosen = dist.tok_ids[dist.count - 1];
                    for (int k = 0; k < dist.count; ++k) {
                        acc += static_cast<double>(dist.probs[k]);
                        if (u_cat < acc) { chosen = dist.tok_ids[k]; break; }
                    }
                }
            } else {
                const double u_rep = dmtp_while_philox_next_uniform(rng_seed, rng_sid, rng_ctr) * res_sum;
                double acc = 0.0;
                int32_t last_valid = dist.tok_ids[0];
                for (int k = 0; k < dist.count; ++k) {
                    if (!(sh_res_w[k] > 0.0)) continue;
                    last_valid = dist.tok_ids[k];
                    acc += sh_res_w[k];
                    if (u_rep < acc) { chosen = dist.tok_ids[k]; break; }
                }
                if (chosen < 0) chosen = last_valid;
            }
            bonus_tok = chosen;
            rejected = true;
            break;
        }
        if (!rejected) {
            const kernels::TargetTopKDist& dist = d_target_dists[K];
            double sum = 0.0;
            for (int k = 0; k < dist.count; ++k) sum += static_cast<double>(dist.probs[k]);
            if (sum <= 0.0 || dist.count <= 1) {
                bonus_tok = dist.tok_ids[0];
            } else {
                const double u_cat = dmtp_while_philox_next_uniform(rng_seed, rng_sid, rng_ctr) * sum;
                double acc = 0.0;
                bonus_tok = dist.tok_ids[dist.count - 1];
                for (int k = 0; k < dist.count; ++k) {
                    acc += static_cast<double>(dist.probs[k]);
                    if (u_cat < acc) { bonus_tok = dist.tok_ids[k]; break; }
                }
            }
        }
        ctrl->spec_rng_counter = rng_ctr;
    }

    const int rem = ctrl->rem_tokens;
    const int32_t eos0 = ctrl->eos0;
    const int32_t eos1 = ctrl->eos1;
    const int32_t V = ctrl->V;
    int n_commit = 0;
    int round_acc = 0;
    int hit_eos = 0;
    for (int i = 0; i < n_acc && n_commit < rem; ++i) {
        const int32_t tk = d_tok_in[1 + i];
        sh_committed[n_commit++] = tk;
        ++round_acc;
        if ((eos0 >= 0 && tk == eos0) || (eos1 >= 0 && tk == eos1) || tk < 0 || tk >= V) {
            hit_eos = 1;
            break;
        }
    }
    if (!hit_eos && n_commit < rem) {
        sh_committed[n_commit++] = bonus_tok;
        if ((eos0 >= 0 && bonus_tok == eos0) || (eos1 >= 0 && bonus_tok == eos1) || bonus_tok < 0 || bonus_tok >= V) {
            hit_eos = 1;
        }
    }
    if (n_commit <= 0) n_commit = 1;

    const int32_t old_cur_pos = ctrl->cur_pos;
    const int32_t old_rel_pos0 = ctrl->rel_pos0;
    const int32_t new_cur_pos = old_cur_pos + n_commit;
    const int32_t new_rel_pos0 = old_rel_pos0 + n_commit;
    const int32_t next_anchor = sh_committed[n_commit - 1];
    const int r = ctrl->round_idx;

    if (r >= 0 && r < kDmtpSpecWhileMaxRounds) {
        DmtpSpecWhileRoundRec& rec = io_mapped->rounds[r];
        for (int i = 0; i < n_commit; ++i) {
            rec.committed_toks[i] = sh_committed[i];
            rec.input_toks[i]     = d_tok_in[i];
        }
        rec.n_acc       = round_acc;
        rec.n_commit    = n_commit;
        rec.next_anchor = next_anchor;
        rec.next_pos    = new_cur_pos;
        rec.hit_eos     = hit_eos;
        kernels::optc_store_release_sys_s32(&rec.n_commit_ready, n_commit);
    }

    ctrl->n_commit         = n_commit;
    ctrl->commit_pos_end   = new_cur_pos - 1;
    ctrl->commit_valid_len = new_cur_pos;
    ctrl->cur_pos          = new_cur_pos;
    ctrl->rel_pos0         = new_rel_pos0;
    ctrl->anchor           = next_anchor;
    ctrl->rem_tokens      -= n_commit;
    ctrl->round_idx        = r + 1;

    // Prepare next `draft_step` inputs on-device (ZERO host round-trip!)
    d_step_in->mtp_toks[0] = next_anchor;
    d_step_in->mtp_pos[0]  = new_rel_pos0 - 1;
    d_step_in->valid_mtp   = n_commit - 1;
    for (int i = 0; i < n_commit - 1; ++i) {
        d_step_in->mtp_toks[1 + i] = d_tok_in[1 + i];
        d_step_in->mtp_pos[1 + i]  = old_rel_pos0 + i;
    }
    d_step_in->pos0       = old_rel_pos0;
    d_step_in->valid_taps = n_commit;
    d_step_in->seq       += 1u;

    const int cancelled = dmtp_while_load_acquire_sys_s32(&io_mapped->host_cancel);
    const bool keep = (!hit_eos)
                   && (cancelled == 0)
                   && (ctrl->rem_tokens > 0)
                   && (ctrl->round_idx < ctrl->max_rounds)
                   && (new_cur_pos + T_WHILE <= ctrl->max_seq_cap)
                   && (new_rel_pos0 + T_WHILE <= ctrl->dmtp_max_ctx);
    if (!keep) {
        io_mapped->final_cur_pos          = new_cur_pos;
        io_mapped->final_rel_pos0         = new_rel_pos0;
        io_mapped->final_anchor           = next_anchor;
        io_mapped->final_dmtp_rng_seq     = d_step_in->seq;
        io_mapped->final_spec_rng_counter = ctrl->spec_rng_counter;
        kernels::optc_store_release_sys_s32(reinterpret_cast<int32_t*>(&io_mapped->rounds_executed), ctrl->round_idx);
    }
    cudaGraphSetConditional(while_h, keep ? 1u : 0u);
    cudaGraphSetConditional(if_draft_h, keep ? 1u : 0u);
}
#endif

static __global__ void dmtp_spec_while_copy_taps_and_x_dev_n_kernel(
    const __nv_bfloat16* __restrict__ src_taps, // [5, T_src, H]
    __nv_bfloat16* __restrict__ dst_taps,       // [5, B_dst, H]
    const __nv_bfloat16* __restrict__ src_x,    // [T_src, 4*H]
    __nv_bfloat16* __restrict__ dst_x_all,      // [B_dst, 4*H]
    const int32_t* __restrict__ d_n_commit,
    int T_src,
    int B_dst,
    int n_taps,
    int H
) {
    const int n_commit = __ldg(d_n_commit);
    if (n_commit <= 0 || n_commit > B_dst || n_commit > T_src) return;
    const int plane = static_cast<int>(blockIdx.y);
    const int vec_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (plane < n_taps) {
        const int vec_H = H >> 3;
        const int total_vecs = n_commit * vec_H;
        if (vec_idx >= total_vecs) return;
        const int row = vec_idx / vec_H;
        const int c8  = vec_idx - row * vec_H;
        const uint4* sp = reinterpret_cast<const uint4*>(
            src_taps + (static_cast<size_t>(plane) * T_src + row) * H);
        uint4* dp = reinterpret_cast<uint4*>(
            dst_taps + (static_cast<size_t>(plane) * B_dst + row) * H);
        dp[c8] = __ldg(sp + c8);
    } else if (plane == n_taps) {
        const int vec_4H = (4 * H) >> 3;
        const int total_vecs = n_commit * vec_4H;
        if (vec_idx >= total_vecs) return;
        const int dst_row = vec_idx / vec_4H;
        const int c8      = vec_idx - dst_row * vec_4H;
        const int src_row = (dst_row == 0) ? (n_commit - 1) : (dst_row - 1);
        const uint4* sp = reinterpret_cast<const uint4*>(src_x + static_cast<size_t>(src_row) * (4 * H));
        uint4* dp = reinterpret_cast<uint4*>(dst_x_all + static_cast<size_t>(dst_row) * (4 * H));
        dp[c8] = __ldg(sp + c8);
    }
}

struct WideDmtpAnchorPairs64 {
    int32_t src_row[64];
    int32_t dst_slot[64];
};

struct WideDmtpGroupSlots8 {
    int32_t id[8];
};

static __global__ void wide_dmtp_save_anchors_kernel(
    const __nv_bfloat16* __restrict__ d_x_Tx4H,
    __nv_bfloat16* __restrict__ d_wide_anchor_x,
    WideDmtpAnchorPairs64 pairs,
    int n_seqs,
    int H4,
    int max_slots
) {
    const int q = static_cast<int>(blockIdx.x);
    if (q >= n_seqs) return;
    const int srow  = pairs.src_row[q];
    const int dslot = pairs.dst_slot[q];
    if (srow < 0 || dslot < 0 || dslot >= max_slots) return;
    const int vec_n = H4 >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(d_x_Tx4H + static_cast<size_t>(srow) * H4);
    uint4* dst       = reinterpret_cast<uint4*>(d_wide_anchor_x + static_cast<size_t>(dslot) * H4);
    for (int i = static_cast<int>(threadIdx.x); i < vec_n; i += static_cast<int>(blockDim.x)) {
        dst[i] = __ldg(src + i);
    }
}

static __global__ void wide_dmtp_gather_slot_ptrs_kernel(
    void* const* __restrict__ all_slot_ptrs,
    void** __restrict__ out_group_ptrs,
    WideDmtpGroupSlots8 slots,
    int g_sz,
    int max_all_slots
) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < g_sz) {
        const int sid = slots.id[i];
        out_group_ptrs[i] = (sid >= 0 && sid < max_all_slots) ? all_slot_ptrs[sid] : nullptr;
    } else if (i < 8) {
        out_group_ptrs[i] = nullptr;
    }
}

struct WideDmtpState {
    __nv_bfloat16* d_anchor_x        = nullptr; // [max_slots, 4*H]
    void**         d_group_slot_ptrs = nullptr; // [8] fixed device pointer array -> 100% DMTP draft graph reuse!
    int            max_slots         = 0;
    int            H4                = 0;
    size_t         vram_bytes        = 0;
    uint8_t        dirty_anchor_mask = 0;       // bit s in [0..7] = local batch_sc_.d_slot_anchor_x[s] needs restore from d_anchor_x[s]

    void free_all(OptcDmtpDrafter* raw = nullptr) noexcept {
        if (d_group_slot_ptrs != nullptr && raw != nullptr) {
            raw->destroy_batch_draft_graphs();
        }
        if (d_anchor_x != nullptr)        { cudaFree(d_anchor_x);        d_anchor_x = nullptr; }
        if (d_group_slot_ptrs != nullptr) { cudaFree(d_group_slot_ptrs); d_group_slot_ptrs = nullptr; }
        max_slots         = 0;
        H4                = 0;
        vram_bytes        = 0;
        dirty_anchor_mask = 0;
    }

    bool ensure(int need_slots, int need_H4, OptcDmtpDrafter* raw, cudaStream_t stream) noexcept {
        if (need_slots <= 0 || need_H4 <= 0) return false;
        const int eff_slots = std::min(64, std::max(need_slots, 8));
        if (d_anchor_x != nullptr && d_group_slot_ptrs != nullptr && max_slots >= eff_slots && H4 == need_H4) {
            return true;
        }
        const size_t anc_bytes = static_cast<size_t>(eff_slots) * static_cast<size_t>(need_H4) * sizeof(__nv_bfloat16);
        const size_t ptr_bytes = 8ULL * sizeof(void*);
        __nv_bfloat16* new_anc = nullptr;
        if (cudaMalloc(&new_anc, anc_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaMemsetAsync(new_anc, 0, anc_bytes, stream) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaFree(new_anc);
            return false;
        }
        const bool preserving_rows = (d_anchor_x != nullptr && H4 == need_H4 && max_slots > 0);
        if (preserving_rows) {
            const int copy_slots = std::min(max_slots, eff_slots);
            const size_t copy_bytes = static_cast<size_t>(copy_slots) * static_cast<size_t>(need_H4) * sizeof(__nv_bfloat16);
            if (cudaMemcpyAsync(new_anc, d_anchor_x, copy_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                (void)cudaGetLastError();
                cudaFree(new_anc);
                return false;
            }
        }
        void** new_ptrs = nullptr;
        if (cudaMalloc(&new_ptrs, ptr_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaFree(new_anc);
            return false;
        }
        if (cudaMemsetAsync(new_ptrs, 0, ptr_bytes, stream) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaFree(new_anc);
            cudaFree(new_ptrs);
            return false;
        }
        if (d_anchor_x != nullptr || d_group_slot_ptrs != nullptr) {
            (void)cudaStreamSynchronize(stream);
            if (d_group_slot_ptrs != nullptr && raw != nullptr) {
                raw->destroy_batch_draft_graphs();
            }
            if (d_anchor_x != nullptr)        { cudaFree(d_anchor_x);        d_anchor_x = nullptr; }
            if (d_group_slot_ptrs != nullptr) { cudaFree(d_group_slot_ptrs); d_group_slot_ptrs = nullptr; }
        }
        d_anchor_x        = new_anc;
        d_group_slot_ptrs = new_ptrs;
        max_slots         = eff_slots;
        H4                = need_H4;
        vram_bytes        = anc_bytes + ptr_bytes;
        if (!preserving_rows) {
            dirty_anchor_mask = 0;
        }
        return true;
    }
};

static std::mutex& wide_dmtp_mu() {
    static std::mutex mu;
    return mu;
}

static std::unordered_map<const OptcDmtpDrafter*, WideDmtpState>& wide_dmtp_states() {
    static std::unordered_map<const OptcDmtpDrafter*, WideDmtpState> mp;
    return mp;
}

static void wide_dmtp_free_for_raw(OptcDmtpDrafter* raw) noexcept {
    if (raw == nullptr) return;
    std::lock_guard<std::mutex> lk(wide_dmtp_mu());
    auto& mp = wide_dmtp_states();
    auto it = mp.find(raw);
    if (it != mp.end()) {
        it->second.free_all(raw);
        mp.erase(it);
    }
}

} // namespace

// ============================================================================
// Opaque RAII Boxes & HostPleStoreBox
// ============================================================================
HostPleStoreBox::HostPleStoreBox() : raw(new HostPleStore()), owns(true) {}
HostPleStoreBox::~HostPleStoreBox() { if (owns) delete raw; }
HostPleStoreBox& HostPleStoreBox::operator=(HostPleStoreBox&& o) noexcept {
    if (this != &o) {
        if (owns) delete raw;
        raw = o.raw;
        owns = o.owns;
        o.raw = nullptr;
        o.owns = false;
    }
    return *this;
}
void HostPleStoreBox::load_df11(const std::string& df11_path) { raw->load_df11(df11_path); }
bool HostPleStoreBox::is_loaded() const noexcept { return raw && raw->is_loaded(); }
bool HostPleStoreBox::is_int4() const noexcept { return raw && raw->is_int4(); }
bool HostPleStoreBox::is_df11_mmap() const noexcept { return raw && raw->is_df11_mmap(); }
size_t HostPleStoreBox::df11_resident_bytes() const noexcept { return raw ? raw->df11_resident_bytes() : 0; }
PleParamsView HostPleStoreBox::params() const noexcept {
    if (!raw) return PleParamsView{};
    return PleParamsView{raw->params().weight_scale, raw->params().eos};
}
bool HostPleStoreBox::has_vram_cache() const noexcept { return raw && raw->has_vram_cache(); }
PleVramCacheView HostPleStoreBox::vram_cache() const noexcept {
    if (!raw) return PleVramCacheView{};
    const auto& vc = raw->vram_cache();
    return PleVramCacheView{vc.vram_bytes(), vc.total_slots(), vc.num_sets()};
}
void HostPleStoreBox::start_background_df11_warm() { if (raw) raw->start_background_df11_warm(); }
void HostPleStoreBox::load_zipf_hot_tier(const std::string& hot_path) {
    if (raw) raw->load_zipf_hot_tier(hot_path);
}
bool HostPleStoreBox::has_zipf_hot_tier() const noexcept { return raw && raw->has_zipf_hot_tier(); }
size_t HostPleStoreBox::zipf_hot_allocated_bytes() const noexcept {
    return raw ? raw->zipf_hot_stats().allocated_bytes : 0ULL;
}
size_t HostPleStoreBox::zipf_hot_rows() const noexcept {
    return raw ? raw->zipf_hot_stats().hot_rows : 0ULL;
}
double HostPleStoreBox::zipf_hot_load_ms() const noexcept {
    return raw ? raw->zipf_hot_stats().load_ms : 0.0;
}
double HostPleStoreBox::zipf_hot_hit_rate() const noexcept {
    return raw ? raw->zipf_hot_stats().hit_rate() : 0.0;
}
uint64_t HostPleStoreBox::zipf_hot_hits() const noexcept {
    return raw ? raw->zipf_hot_stats().hits : 0ULL;
}
uint64_t HostPleStoreBox::zipf_hot_misses() const noexcept {
    return raw ? raw->zipf_hot_stats().misses : 0ULL;
}
void HostPleStoreBox::enable_host_zipf_cache(size_t budget_bytes, bool try_mlock) {
    if (raw) raw->enable_host_zipf_cache(budget_bytes, try_mlock);
}
bool HostPleStoreBox::has_host_zipf_cache() const noexcept { return raw && raw->has_host_zipf_cache(); }
size_t HostPleStoreBox::host_zipf_allocated_bytes() const noexcept {
    return raw ? raw->host_zipf_stats().allocated_bytes : 0ULL;
}
size_t HostPleStoreBox::host_zipf_capacity_rows() const noexcept {
    return raw ? raw->host_zipf_stats().capacity_rows : 0ULL;
}
bool HostPleStoreBox::host_zipf_mlocked() const noexcept {
    return raw ? raw->host_zipf_stats().mlocked : false;
}
void HostPleStoreBox::start_background_warm_host_zipf_vocab(
    std::vector<int32_t> hot_tokens, std::vector<int32_t> hot_prev_tokens, bool pin_rows, size_t max_rows
) {
    if (raw) raw->start_background_warm_host_zipf_vocab(std::move(hot_tokens), std::move(hot_prev_tokens), pin_rows, max_rows);
}
size_t HostPleStoreBox::prewarm_vram_zipf_vocab(
    const int32_t* hot_tokens, size_t n_tokens, const int32_t* hot_prev_tokens, size_t n_prev, size_t max_rows
) {
    return raw ? raw->prewarm_vram_zipf_vocab(hot_tokens, n_tokens, hot_prev_tokens, n_prev, max_rows) : 0ULL;
}
void HostPleStoreBox::gather_tokens(const int32_t* tok_ids, int n_tokens, const PleNgramHistory& hist, uint8_t* dst_bytes) const {
    if (raw) raw->gather_tokens(tok_ids, n_tokens, *reinterpret_cast<const optc::PleNgramHistory*>(&hist), dst_bytes);
}
uint64_t detect_host_total_ram_bytes() noexcept { return optc::detect_host_total_ram_bytes(); }

EngineHostPleRef::operator bool() const noexcept { return eng_raw && eng_raw->host_ple != nullptr; }
const HostPleStoreBox* EngineHostPleRef::operator->() const noexcept {
    view_.raw = eng_raw ? eng_raw->host_ple.get() : nullptr;
    view_.owns = false;
    return &view_;
}
HostPleStoreBox* EngineHostPleRef::operator->() noexcept {
    view_.raw = eng_raw ? eng_raw->host_ple.get() : nullptr;
    view_.owns = false;
    return &view_;
}

size_t EngineProxy::ArenaView::used_bytes() const noexcept {
    return eng_raw ? eng_raw->rt.arena.used_bytes() : 0;
}

size_t EngineProxy::ArenaView::capacity_bytes() const noexcept {
    return eng_raw ? eng_raw->rt.arena.capacity_bytes() : 0;
}

DmtpStateSnapshotBox::DmtpStateSnapshotBox() : ptr(new dmtp::DmtpStateSnapshot()) {}
DmtpStateSnapshotBox::~DmtpStateSnapshotBox() { delete ptr; }
DmtpStateSnapshotBox::DmtpStateSnapshotBox(const DmtpStateSnapshotBox& o)
    : ptr(o.ptr ? new dmtp::DmtpStateSnapshot(*o.ptr) : new dmtp::DmtpStateSnapshot()) {}
DmtpStateSnapshotBox& DmtpStateSnapshotBox::operator=(const DmtpStateSnapshotBox& o) {
    if (this != &o) {
        if (!ptr) ptr = new dmtp::DmtpStateSnapshot();
        if (o.ptr) *ptr = *o.ptr;
    }
    return *this;
}
DmtpStateSnapshotBox& DmtpStateSnapshotBox::operator=(DmtpStateSnapshotBox&& o) noexcept {
    if (this != &o) {
        delete ptr;
        ptr = o.ptr;
        o.ptr = nullptr;
    }
    return *this;
}
bool DmtpStateSnapshotBox::has_pinned_pending_x(size_t bytes) const noexcept {
    return ptr != nullptr && ptr->inplace_prefix_only &&
           ptr->pinned_slab != nullptr && ptr->pinned_slab->ptr != nullptr &&
           bytes > 0 && ptr->pin_bytes_pending_x == bytes;
}

struct FastBootLoaderBox::Impl {
#if defined(_WIN32)
    fast_boot::OverlappedJaneBootLoader loader;
#endif
};

FastBootLoaderBox::FastBootLoaderBox() : impl(new Impl()) {}
FastBootLoaderBox::~FastBootLoaderBox() { delete impl; }

void FastBootLoaderBox::start_preread(std::vector<fast_boot::FastLoadSegment> segs) {
#if defined(_WIN32)
    impl->loader.start_preread(std::move(segs));
#else
    (void)segs;
#endif
}

void FastBootLoaderBox::start_streaming_async(const std::vector<uint8_t*>& d_dsts) {
#if defined(_WIN32)
    impl->loader.start_streaming_async(d_dsts);
#else
    (void)d_dsts;
#endif
}

fast_boot::FastBootStats FastBootLoaderBox::wait_streaming(bool defer_cleanup_async) {
#if defined(_WIN32)
    return impl->loader.wait_streaming(defer_cleanup_async);
#else
    (void)defer_cleanup_async;
    return fast_boot::FastBootStats{};
#endif
}

void FastBootLoaderBox::join_async_cleanup() noexcept {
#if defined(_WIN32)
    if (impl) impl->loader.join_async_cleanup();
#endif
}

// ============================================================================
// EngineProxy
// ============================================================================
EngineProxy::EngineProxy(OptcEngine* r)
    : raw(r),
      rt{r->rt.shape, {r}, {r->rt.scratch.logits, r->rt.scratch.out_tokens, r->rt.scratch.argmax_blk_val, r->rt.scratch.argmax_blk_idx}},
      embed_tokens(r->embed_tokens),
      ple{r->ple.enabled, r->ple.embed_table},
      loop_depth(r->loop_depth),
      gdn_S_all(r->gdn_S_all),
      spec_T_cap(r->spec_T_cap),
      use_defect_kidx_z2(r->use_defect_kidx_z2),
      max_seq_cap(r->max_seq_cap),
      max_batch_cap(r->max_batch_cap),
      cur_pos(r->cur_pos),
      st_main(r->st_main),
      st_aux(r->st_aux),
      st_commit(r->st_commit),
      dY(r->dY),
      h_ple_raw_pinned(r->h_ple_raw_pinned),
      host_ple{r},
      ple_history(*reinterpret_cast<PleNgramHistory*>(&r->ple_history)),
      use_ple_anchor_prefetch(r->use_ple_anchor_prefetch),
      dTapBuf(r->dTapBuf),
      tap_buf_cap(r->tap_buf_cap),
      last_tap_T(r->last_tap_T),
      tap_layers(r->tap_layers),
      tap_capture_all_prefill(r->tap_capture_all_prefill),
      tap_capture_tail_n(r->tap_capture_tail_n),
      gdn_tc_max_T(r->gdn_tc_max_T),
      gdn_tc_ws_max_T(r->gdn_tc_ws_max_T),
      dPosIds(r->dPosIds),
      dTokenCounts(r->dTokenCounts),
      dSampleParams(*reinterpret_cast<SampleParamsDevice**>(&r->dSampleParams)),
      h_out_mapped(r->h_out_mapped),
      last_out_was_mapped(r->last_out_was_mapped),
      decode_graph_while(r->decode_graph_while),
      decode_graph_chain_uses_ple_wait(r->decode_graph_chain_uses_ple_wait),
      d_io_packed_mapped(r->d_io_packed_mapped),
      canonical_prefix_invariant(r->canonical_prefix_invariant),
      force_serial_gdn(r->force_serial_gdn),
      fixed_origin_gdn(r->fixed_origin_gdn),
      prefill_idx_group(r->prefill_idx_group),
      hc_nvfp4_two_term(r->hc_nvfp4_two_term),
      hc_nvfp4_2t_mask(r->hc_nvfp4_2t_mask),
      hc_nvfp4_2t_decode_only(r->hc_nvfp4_2t_decode_only),
      mxf4_dense_decode_2t(r->mxf4_dense_decode_2t),
      use_prefill_skip_head(r->use_prefill_skip_head),
      use_short_ttft_z1(r->use_short_ttft_z1),
      k8v8_only_kv(r->k8v8_only_kv),
      k4v4_only_kv(r->k4v4_only_kv),
      defect_only_kv(r->defect_only_kv),
      nvfp4_only_kv(r->nvfp4_only_kv),
      k6v4_only_kv(r->k6v4_only_kv),
      vocab_block_embed(r->vocab_block_embed),
      defect_kv_cb_hash(r->defect_kv_cb_hash),
      use_lsa_indexer(r->use_lsa_indexer),
      cold_kv_enabled(r->cold_kv_enabled),
      cold_kv_hot_blocks(r->cold_kv_hot_blocks),
      cold_kv_prefetch(r->cold_kv_prefetch),
      kv_retrieve_stride(r->kv_retrieve_stride),
      cold_kv_spill_dir(r->cold_kv_spill_dir),
      cold_kv_ram_gb(r->cold_kv_ram_gb),
      cold_kv_nvme_gb(r->cold_kv_nvme_gb),
      prefix_ram_mb(r->prefix_ram_mb),
      sample_top_k(r->sample_top_k),
      sample_temperature(r->sample_temperature),
      sample_top_p(r->sample_top_p),
      sample_seed(r->sample_seed),
      sample_presence_penalty(r->sample_presence_penalty),
      sample_frequency_penalty(r->sample_frequency_penalty),
      sample_min_p(r->sample_min_p),
      sample_repetition_penalty(r->sample_repetition_penalty),
      tidar_verifier_reuse(r->tidar_verifier_reuse),
      tidar_draft_shared_topk(r->tidar_draft_shared_topk),
      preopened_optc_reader(r->preopened_optc_reader),
      on_load_weights_planned(r->on_load_weights_planned),
      on_contiguous_weights_ready(r->on_contiguous_weights_ready)
{
#if defined(PHYLOTIC_ENABLE_MUSE) && PHYLOTIC_ENABLE_MUSE
    ::optc::kernels::mxf4_dense_tma_raw_1t_hook().store(
        &::optc::kernels::qwen4_z6_launch_nvfp4_tma_raw_1t, std::memory_order_release);
    ::optc::kernels::qwen4_z6_ensure_nvfp4_tma_ready();
#endif
    ::optc::kernels::moe_nvfp4_tma_gu_1t_hook().store(
        &::optc::kernels::qwen4_a1_launch_moe_tma_gu_1t, std::memory_order_release);
    ::optc::kernels::moe_nvfp4_tma_down_1t_hook().store(
        &::optc::kernels::qwen4_a1_launch_moe_tma_down_1t, std::memory_order_release);
    ::optc::kernels::qwen4_a1_ensure_moe_tma_ready();
    ::optc::kernels::router_a4_v4_gsh_hook().store(
        &::optc::kernels::qwen4_a4_launch_router_v4_gsh, std::memory_order_release);
    ::optc::kernels::qwen4_a4_ensure_ready();
    ::optc::kernels::gdn_a5_stage2_ws_hook().store(
        &::optc::kernels::qwen4_a5_launch_gdn_stage2_ws, std::memory_order_release);
    ::optc::kernels::qsa_a5_dense_bkv64_hook().store(
        &::optc::kernels::qwen4_a5_launch_qsa_dense_k8v8_bkv64, std::memory_order_release);
    ::optc::kernels::moe_a2_build_mixed_tiles_hook().store(
        &::optc::kernels::qwen4_a2_build_moe_mixed_tiles, std::memory_order_release);
    ::optc::kernels::moe_a2_gu_mixed_tail_hook().store(
        &::optc::kernels::qwen4_a2_launch_moe_gu_mixed_tail, std::memory_order_release);
    ::optc::kernels::moe_a2_down_mixed_tail_hook().store(
        &::optc::kernels::qwen4_a2_launch_moe_down_mixed_tail, std::memory_order_release);
    ::optc::kernels::moe_a2_uniform_bm_1t_hook().store(
        &::optc::kernels::qwen4_a2_launch_moe_uniform_bm_1t, std::memory_order_release);
}

std::unique_ptr<EngineProxy> EngineProxy::create(const ModelShape& shape, size_t arena_bytes) {
    OptcEngine* r = new OptcEngine(shape, arena_bytes);
    try {
        return std::unique_ptr<EngineProxy>(new EngineProxy(r));
    } catch (...) {
        delete r;
        throw;
    }
}

namespace {

struct Qwen4MidEditCkpt {
    int32_t cur_pos = 0;
    std::vector<float> gdn_S;
    std::vector<__nv_bfloat16> gdn_conv;
    std::vector<__nv_bfloat16> fo_k;
    std::vector<__nv_bfloat16> fo_v;
    std::vector<float> fo_dec;
    std::vector<float> fo_beta;
    std::vector<__nv_bfloat16> ple_conv;
    std::vector<float> router_ema;
    optc::PleNgramHistory ple_history{};
};

struct Qwen4MidEditBank {
    uint64_t kv_generation = 0ULL;
    uint64_t steering_salt = 0ULL;
    bool     committed     = false;
    std::vector<int32_t> live_tokens;
    std::map<int32_t, Qwen4MidEditCkpt> ckpts;
};

std::mutex& mid_edit_bank_mutex() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const OptcEngine*, std::unique_ptr<Qwen4MidEditBank>>& mid_edit_bank_table() {
    static std::unordered_map<const OptcEngine*, std::unique_ptr<Qwen4MidEditBank>> tbl;
    return tbl;
}

Qwen4MidEditBank& mid_edit_bank_get_or_create(const OptcEngine* raw) {
    std::lock_guard<std::mutex> lk(mid_edit_bank_mutex());
    auto& ptr = mid_edit_bank_table()[raw];
    if (!ptr) ptr = std::make_unique<Qwen4MidEditBank>();
    return *ptr;
}

Qwen4MidEditBank* mid_edit_bank_find(const OptcEngine* raw) noexcept {
    try {
        std::lock_guard<std::mutex> lk(mid_edit_bank_mutex());
        auto& tbl = mid_edit_bank_table();
        auto it = tbl.find(raw);
        return (it != tbl.end()) ? it->second.get() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

void mid_edit_free_for_raw(const OptcEngine* raw) noexcept {
    try {
        std::lock_guard<std::mutex> lk(mid_edit_bank_mutex());
        mid_edit_bank_table().erase(raw);
    } catch (...) {}
}

} // namespace

EngineProxy::~EngineProxy() {
    mid_edit_free_for_raw(raw);
    delete raw;
}

void EngineProxy::set_solospec_adapter(SoloSpecProxy* sp) noexcept {
    raw->solospec_adapter = sp ? sp->raw : nullptr;
}
bool EngineProxy::has_spec_verify_graph(int tb) const noexcept {
    return raw->spec_verify_graphs.find(tb) != raw->spec_verify_graphs.end();
}
size_t EngineProxy::spec_verify_graph_count() const noexcept {
    return raw->spec_verify_graphs.size();
}
bool EngineProxy::has_tree_verify_graph(int tb) const noexcept {
    return raw->tree_verify_graphs.find(tb) != raw->tree_verify_graphs.end();
}
size_t EngineProxy::gdn_s_count() const noexcept { return raw->gdn_S.size(); }
size_t EngineProxy::qsa_k_pages_count() const noexcept { return raw->qsa_K_pages.size(); }
size_t EngineProxy::leaked_bf16_snapshot_bytes() const noexcept {
    size_t leaked = 0;
    for (const auto& kv : raw->prefix_cache) {
        if (kv.second) {
            leaked += kv.second->qsa_k_host.capacity() * sizeof(__nv_bfloat16);
            leaked += kv.second->qsa_v_host.capacity() * sizeof(__nv_bfloat16);
        }
    }
    return leaked;
}
LoopAdapterSummary EngineProxy::loop_adapter_summary() const {
    LoopAdapterSummary s{};
    if (raw->loop_enabled() && raw->loop_adapter) {
        s.enabled = true;
        s.core_start = raw->loop_adapter->config().core_start;
        s.core_end = raw->loop_adapter->config().core_end;
        s.weight_vram_bytes = static_cast<double>(raw->loop_adapter->weight_vram_bytes());
        s.scratch_vram_bytes = static_cast<double>(raw->loop_adapter->scratch_vram_bytes());
        s.resolved_dir = raw->loop_adapter->resolved_dir();
        s.gate_enabled = raw->loop_gate_enabled();
        const auto gcfg = raw->loop_gate_config();
        s.gate_policy  = loop_gate_policy_name(gcfg.policy);
        s.gate_mode    = loop_gate_mode_name(gcfg.mode);
        s.gate_tau     = gcfg.tau;
        s.gate_tau3    = gcfg.tau3;
        s.gate_target  = gcfg.target_rate;
        s.gate_target3 = gcfg.effective_target_rate3();
    }
    return s;
}

bool EngineProxy::has_causal_ema_router() const noexcept { return raw->has_causal_ema_router(); }
bool EngineProxy::loop_enabled() const noexcept { return raw->loop_enabled(); }
void EngineProxy::load_loop_adapter(const std::string& loop_dir, int depth) { raw->load_loop_adapter(loop_dir, depth); }
void EngineProxy::set_loop_kv_collapse_mode(const std::string& mode_str) { raw->set_loop_kv_collapse_mode(mode_str); }
bool EngineProxy::loop_kv_collapse_active() const noexcept { return raw->loop_kv_collapse_active(); }
const char* EngineProxy::loop_kv_collapse_mode_name() const noexcept {
    return raw->loop_enabled() ? optc::loop_kv_collapse_mode_name(raw->loop_kv_collapse_mode) : "off";
}
size_t EngineProxy::qsa_full_donor_count() const noexcept { return raw->qsa_full_donor_count(); }
void EngineProxy::set_loop_gate_config(const std::string& policy, const std::string& mode, float tau, float target_rate,
                                       float tau3, bool tau3_explicit, float target_rate3) {
    LoopGateConfig gcfg{};
    gcfg.policy        = parse_loop_gate_policy(policy);
    gcfg.mode          = parse_loop_gate_mode(mode);
    gcfg.tau           = tau;
    gcfg.tau3          = tau3;
    gcfg.tau3_explicit = tau3_explicit;
    gcfg.target_rate   = target_rate;
    gcfg.target_rate3  = target_rate3;
    raw->set_loop_gate_config(gcfg);
}
bool EngineProxy::loop_gate_enabled() const noexcept { return raw->loop_gate_enabled(); }
LoopGateStatsProxy EngineProxy::loop_gate_stats() const {
    return raw->loop_gate_stats();
}
void EngineProxy::reset_loop_gate_stats() { raw->reset_loop_gate_stats(); }
void EngineProxy::set_loop_gate_draft_p1_from_dists(
    const float* probs_base, int stride_floats, int dist_k, int n_drafts, int T_verify, cudaStream_t st
) {
    raw->set_loop_gate_draft_p1_from_dists(probs_base, stride_floats, dist_k, n_drafts, T_verify, st);
}
void EngineProxy::clear_loop_gate_draft_p1(int T, cudaStream_t st) { raw->clear_loop_gate_draft_p1(T, st); }
bool EngineProxy::loop_self_draft_supported() const noexcept { return raw->loop_self_draft_supported(); }
bool EngineProxy::can_run_loop_self_draft_greedy() const noexcept { return raw->can_run_loop_self_draft_greedy(); }
void EngineProxy::run_loop_self_draft_round_greedy(
    int32_t anchor_tok, int K, std::vector<int32_t>& out_emitted, int& out_n_acc,
    const int32_t* eos_ids, int n_eos
) {
    raw->run_loop_self_draft_round_greedy(anchor_tok, K, out_emitted, out_n_acc, eos_ids, n_eos);
}
void EngineProxy::set_moe_prune_config(const MoeRouterPruneConfigProxy& cfg) {
    tier_c::MoeRouterPruneConfig c{};
    c.topp      = cfg.topp;
    c.min_rel_w = cfg.min_rel_w;
    c.min_k     = cfg.min_k;
    c.min_t     = cfg.min_t;
    raw->set_moe_prune_config(c);
}
MoeRouterPruneConfigProxy EngineProxy::moe_prune_config() const noexcept {
    const auto c = raw->moe_prune_config();
    MoeRouterPruneConfigProxy out{};
    out.topp      = c.topp;
    out.min_rel_w = c.min_rel_w;
    out.min_k     = c.min_k;
    out.min_t     = c.min_t;
    return out;
}
bool EngineProxy::sticky_router_telemetry_active() const noexcept {
    return raw->sticky_router_telemetry_active();
}
bool EngineProxy::sticky_router_telemetry_per_req() const noexcept {
    return tier_c::sticky_router_telemetry_per_req_enabled();
}
void EngineProxy::reset_router_telemetry() {
    raw->reset_router_telemetry(raw->st_main);
}
StickyRouterTelemetrySummary EngineProxy::read_router_telemetry() const {
    StickyRouterTelemetrySummary out{};
    out.enabled = raw->sticky_router_telemetry_active();
    int32_t nom_k = 8;
    for (int k : raw->rt.shape.layer_top_k) {
        if (k > 0) { nom_k = k; break; }
    }
    out.nominal_top_k = nom_k;
    if (!out.enabled) return out;
    const auto acc = raw->read_router_telemetry(raw->st_main);
    out.sample_count       = acc.sample_count;
    out.sum_tokens         = acc.sum_tokens;
    out.sum_unique_experts = acc.sum_unique_experts;
    out.sum_active_slots   = acc.sum_active_slots;
    out.sum_nominal_slots  = acc.sum_nominal_slots;
    out.sum_jaccard        = acc.sum_jaccard;
    out.sum_hbm_ratio      = acc.sum_hbm_ratio;
    return out;
}
void EngineProxy::set_defect_kidx_codebook(const std::string& path) { raw->set_defect_kidx_codebook(path); }
bool EngineProxy::cold_kv_blocks_graph() const noexcept { return raw->cold_kv_blocks_graph(); }
bool EngineProxy::cold_kv_v2_active() const noexcept { return raw->cold_kv_v2_active(); }
void EngineProxy::set_batch_cold_kv_pool_pages(int total_pages) noexcept { raw->set_batch_cold_kv_pool_pages(total_pages); }
void EngineProxy::reset_batch_cold_kv_slot(int32_t slot_id) { raw->reset_batch_cold_kv_slot(slot_id); }
void EngineProxy::set_defect_kv_codebook(const std::string& path) { raw->set_defect_kv_codebook(path); }
void EngineProxy::wait_pending_commit_on(cudaStream_t target_st) { raw->wait_pending_commit_on(target_st); }
void EngineProxy::record_commit_fork_on(cudaStream_t src_st) { raw->record_commit_fork_on(src_st); }
void EngineProxy::note_kv_high_water(int end_pos) noexcept { raw->note_kv_high_water(end_pos); }
uint64_t EngineProxy::inplace_prefix_generation() const noexcept { return raw->inplace_prefix_generation(); }
void EngineProxy::clear_prefix_cache() { raw->clear_prefix_cache(); }
void EngineProxy::invalidate_anchor_ple_prefetch() noexcept { raw->invalidate_anchor_ple_prefetch(); }
bool EngineProxy::use_ple_vram_cache_for(int T) const noexcept { return raw->use_ple_vram_cache_for(T); }
bool EngineProxy::can_run_decode_chain_t1() const noexcept { return raw->can_run_decode_chain_t1(); }
bool EngineProxy::should_draft_first(int n_commit) const noexcept { return raw->should_draft_first(n_commit); }
void EngineProxy::attach_host_ple(const std::string& ple_safetensors_path, bool use_int4) { raw->attach_host_ple(ple_safetensors_path, use_int4); }
uint64_t EngineProxy::hash_prefix(const std::vector<int32_t>& ids, uint64_t steering_salt) { return OptcEngine::hash_prefix(ids, steering_salt); }
bool EngineProxy::load_thinkingless_adapter(const std::string& path, float default_scale, const std::string& effort_gate_str, std::string& err_out) {
    return raw->load_thinkingless_adapter(path, default_scale, effort_gate_str, err_out);
}
bool EngineProxy::thinkingless_loaded() const noexcept { return raw->thinkingless_loaded(); }
uint64_t EngineProxy::thinkingless_fingerprint() const noexcept { return raw->thinkingless_fingerprint(); }
float EngineProxy::solo_thinkingless_scale() const noexcept { return raw->solo_thinkingless_scale(); }
uint64_t EngineProxy::active_steering_salt() const noexcept { return raw->active_steering_salt(); }
float EngineProxy::resolve_thinkingless_request_scale(
    bool has_req_scale, float req_scale, bool enable_thinking,
    const std::string& req_effort, const std::string& server_effort) const noexcept {
    return raw->resolve_thinkingless_request_scale(has_req_scale, req_scale, enable_thinking, req_effort, server_effort);
}
void EngineProxy::set_solo_thinkingless_state(float scale, uint64_t steering_salt) {
    raw->set_solo_thinkingless_state(scale, steering_salt);
}
void EngineProxy::upload_batch_thinkingless_scales(const float* host_row_scales, int n_rows) {
    raw->upload_batch_thinkingless_scales(host_row_scales, n_rows);
}
bool EngineProxy::extract_custom_taps_bf16(
    const std::vector<int32_t>& token_ids,
    const std::vector<int32_t>& anchor_positions,
    const std::vector<int>& tap_layers_vec,
    const std::string& tap_mode,
    std::vector<uint16_t>& out_taps_bf16,
    std::vector<uint16_t>& out_hidden_bf16,
    std::string& err_out) {
    return raw->extract_custom_taps_bf16(token_ids, anchor_positions, tap_layers_vec, tap_mode, out_taps_bf16, out_hidden_bf16, err_out);
}


bool EngineProxy::mid_edit_supported() const noexcept {
    if (!raw) return false;
    if (raw->cold_kv_enabled || raw->use_lsa_indexer || raw->loop_enabled() || raw->kv_retrieve_stride > 1) return false;
    if (raw->lastkv_enabled() || raw->qsa_k4v4_tail_pages > 0) return false;
    if (raw->k4v4_only_kv || raw->defect_only_kv || raw->nvfp4_only_kv || raw->k6v4_only_kv) return false;
    const bool has_bf16_kv = !raw->qsa_K_pages.empty() && raw->qsa_K_pages[0] != nullptr;
    const bool has_k8v8_kv = !raw->qsa_KV_k8v8.empty() && raw->qsa_KV_k8v8[0] != nullptr;
    return (has_bf16_kv || has_k8v8_kv) && raw->gdn_S_all != nullptr && !raw->gdn_S.empty();
}

size_t EngineProxy::mid_edit_ckpt_bytes() const noexcept {
    if (!raw) return 0ULL;
    const auto& s = raw->rt.shape;
    const size_t n_gdn = raw->gdn_S.size();
    size_t b = 0ULL;
    b += n_gdn * static_cast<size_t>(s.gdn_v_heads) * static_cast<size_t>(s.gdn_head_dim) * static_cast<size_t>(s.gdn_head_dim) * sizeof(float);
    b += n_gdn * static_cast<size_t>(2 * s.gdn_k_heads + s.gdn_v_heads) * static_cast<size_t>(s.gdn_head_dim) * 3ULL * sizeof(__nv_bfloat16);
    if (raw->fo_gdn_K_all) {
        b += n_gdn * 16ULL * static_cast<size_t>(s.gdn_k_heads) * static_cast<size_t>(s.gdn_head_dim) * sizeof(__nv_bfloat16);
        b += n_gdn * 16ULL * static_cast<size_t>(s.gdn_v_heads) * static_cast<size_t>(s.gdn_head_dim) * sizeof(__nv_bfloat16);
        b += n_gdn * 16ULL * static_cast<size_t>(s.gdn_v_heads) * 2ULL * sizeof(float);
    }
    if (raw->dPleConvState) {
        b += static_cast<size_t>(4 * s.hidden_size) * 12ULL * sizeof(__nv_bfloat16);
    }
    if (raw->has_causal_ema_router() && raw->d_router_ema_state) {
        b += static_cast<size_t>(s.n_layers) * static_cast<size_t>(s.n_experts) * sizeof(float);
    }
    return b;
}

void EngineProxy::mid_edit_clear() noexcept {
    if (auto* bank = mid_edit_bank_find(raw)) {
        bank->committed     = false;
        bank->kv_generation = 0ULL;
        bank->steering_salt = 0ULL;
        bank->live_tokens.clear();
        bank->ckpts.clear();
    }
}

void EngineProxy::mid_edit_erase_range(int32_t gt_pos, int32_t le_pos) noexcept {
    if (auto* bank = mid_edit_bank_find(raw)) {
        for (auto it = bank->ckpts.begin(); it != bank->ckpts.end(); ) {
            if (it->first > gt_pos && it->first <= le_pos) {
                it = bank->ckpts.erase(it);
            } else {
                ++it;
            }
        }
    }
}

bool EngineProxy::mid_edit_capture_ckpt(size_t max_ram_mb, int32_t pinned_pos) {
    if (!mid_edit_supported()) return false;
    const int32_t pos = raw->cur_pos;
    if (pos <= 0 || (pos % 16) != 0) return false;

    const size_t per_b = mid_edit_ckpt_bytes();
    const size_t cap_b = max_ram_mb * 1024ULL * 1024ULL;
    if (per_b == 0ULL || cap_b < per_b) return false;
    const size_t max_ckpts = cap_b / per_b;

    auto& bank = mid_edit_bank_get_or_create(raw);
    const bool already_exists = (bank.ckpts.find(pos) != bank.ckpts.end());
    if (!already_exists) {
        // Enforce host RAM budget BEFORE allocating/inserting, never evicting pinned_pos.
        while (bank.ckpts.size() >= max_ckpts) {
            auto victim = bank.ckpts.end();
            int32_t best_span = (std::numeric_limits<int32_t>::max)();
            if (bank.ckpts.size() > 2ULL) {
                auto end_minus_1 = std::prev(bank.ckpts.end());
                for (auto it = std::next(bank.ckpts.begin()); it != end_minus_1; ++it) {
                    if (it->first == pinned_pos) continue;
                    const int32_t span = std::next(it)->first - std::prev(it)->first;
                    if (span < best_span) {
                        best_span = span;
                        victim = it;
                    }
                }
            }
            if (victim == bank.ckpts.end()) {
                for (auto it = bank.ckpts.begin(); it != bank.ckpts.end(); ++it) {
                    if (it->first != pinned_pos) {
                        victim = it;
                        break;
                    }
                }
            }
            if (victim == bank.ckpts.end()) {
                return false;
            }
            bank.ckpts.erase(victim);
        }
    }

    const auto& s = raw->rt.shape;
    const size_t n_gdn     = raw->gdn_S.size();
    const size_t gdn_s_tot = n_gdn * static_cast<size_t>(s.gdn_v_heads) * static_cast<size_t>(s.gdn_head_dim) * static_cast<size_t>(s.gdn_head_dim);
    const size_t gdn_c_tot = n_gdn * static_cast<size_t>(2 * s.gdn_k_heads + s.gdn_v_heads) * static_cast<size_t>(s.gdn_head_dim) * 3ULL;
    const size_t fo_k_tot  = n_gdn * 16ULL * static_cast<size_t>(s.gdn_k_heads) * static_cast<size_t>(s.gdn_head_dim);
    const size_t fo_v_tot  = n_gdn * 16ULL * static_cast<size_t>(s.gdn_v_heads) * static_cast<size_t>(s.gdn_head_dim);
    const size_t fo_d_tot  = n_gdn * 16ULL * static_cast<size_t>(s.gdn_v_heads);
    const size_t ple_c_tot = static_cast<size_t>(4 * s.hidden_size) * 12ULL;
    const size_t ema_tot   = static_cast<size_t>(s.n_layers) * static_cast<size_t>(s.n_experts);

    raw->wait_pending_commit_on(raw->st_main);
    raw->sync_pending_prefill_ple_io();
    OPTC_CK(cudaStreamSynchronize(raw->st_main));

    Qwen4MidEditCkpt ck;
    ck.cur_pos     = pos;
    ck.ple_history = raw->ple_history;
    if (gdn_s_tot > 0 && raw->gdn_S_all) {
        ck.gdn_S.resize(gdn_s_tot);
        OPTC_CK(cudaMemcpy(ck.gdn_S.data(), raw->gdn_S_all, gdn_s_tot * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (gdn_c_tot > 0 && raw->gdn_conv_all) {
        ck.gdn_conv.resize(gdn_c_tot);
        OPTC_CK(cudaMemcpy(ck.gdn_conv.data(), raw->gdn_conv_all, gdn_c_tot * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    }
    if (raw->fo_gdn_K_all && fo_k_tot > 0) {
        ck.fo_k.resize(fo_k_tot);
        ck.fo_v.resize(fo_v_tot);
        ck.fo_dec.resize(fo_d_tot);
        ck.fo_beta.resize(fo_d_tot);
        OPTC_CK(cudaMemcpy(ck.fo_k.data(),    raw->fo_gdn_K_all,    fo_k_tot * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(ck.fo_v.data(),    raw->fo_gdn_V_all,    fo_v_tot * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(ck.fo_dec.data(),  raw->fo_gdn_dec_all,  fo_d_tot * sizeof(float),         cudaMemcpyDeviceToHost));
        OPTC_CK(cudaMemcpy(ck.fo_beta.data(), raw->fo_gdn_beta_all, fo_d_tot * sizeof(float),         cudaMemcpyDeviceToHost));
    }
    if (raw->dPleConvState && ple_c_tot > 0) {
        ck.ple_conv.resize(ple_c_tot);
        OPTC_CK(cudaMemcpy(ck.ple_conv.data(), raw->dPleConvState, ple_c_tot * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    }
    if (raw->has_causal_ema_router() && raw->d_router_ema_state && ema_tot > 0) {
        ck.router_ema.resize(ema_tot);
        OPTC_CK(cudaMemcpy(ck.router_ema.data(), raw->d_router_ema_state, ema_tot * sizeof(float), cudaMemcpyDeviceToHost));
    }

    bank.ckpts[pos] = std::move(ck);
    return true;
}

void EngineProxy::mid_edit_commit_session(const std::vector<int32_t>& tokens, uint64_t steering_salt) {
    if (!mid_edit_supported()) return;
    auto& bank = mid_edit_bank_get_or_create(raw);
    const int32_t n_tok = static_cast<int32_t>(tokens.size());
    for (auto it = bank.ckpts.begin(); it != bank.ckpts.end(); ) {
        if (it->first > n_tok) it = bank.ckpts.erase(it);
        else ++it;
    }
    bank.live_tokens   = tokens;
    bank.steering_salt = steering_salt;
    bank.kv_generation = raw->inplace_prefix_generation();
    bank.committed     = (bank.kv_generation != 0ULL && !bank.live_tokens.empty());
}

bool EngineProxy::mid_edit_query_bank(
    uint64_t steering_salt,
    std::vector<int32_t>& out_old_tokens,
    std::vector<int32_t>& out_ckpt_positions) const
{
    out_old_tokens.clear();
    out_ckpt_positions.clear();
    if (!mid_edit_supported()) return false;
    const auto* bank = mid_edit_bank_find(raw);
    if (!bank || !bank->committed || bank->live_tokens.empty()) return false;
    if (bank->steering_salt != steering_salt) return false;
    if (bank->kv_generation == 0ULL || bank->kv_generation != raw->inplace_prefix_generation()) return false;

    out_old_tokens = bank->live_tokens;
    out_ckpt_positions.reserve(bank->ckpts.size() + 1);
    out_ckpt_positions.push_back(0); // Implicit zero-state checkpoint at position 0 (0 B RAM)
    for (const auto& kv : bank->ckpts) {
        out_ckpt_positions.push_back(kv.first);
    }
    return true;
}

bool EngineProxy::mid_edit_restore_ckpt(int32_t ckpt_pos) {
    if (!mid_edit_supported() || ckpt_pos < 0 || (ckpt_pos % 16) != 0) return false;

    const auto& s = raw->rt.shape;
    const size_t n_gdn     = raw->gdn_S.size();
    const size_t gdn_s_tot = n_gdn * static_cast<size_t>(s.gdn_v_heads) * static_cast<size_t>(s.gdn_head_dim) * static_cast<size_t>(s.gdn_head_dim);
    const size_t gdn_c_tot = n_gdn * static_cast<size_t>(2 * s.gdn_k_heads + s.gdn_v_heads) * static_cast<size_t>(s.gdn_head_dim) * 3ULL;
    const size_t fo_k_tot  = n_gdn * 16ULL * static_cast<size_t>(s.gdn_k_heads) * static_cast<size_t>(s.gdn_head_dim);
    const size_t fo_v_tot  = n_gdn * 16ULL * static_cast<size_t>(s.gdn_v_heads) * static_cast<size_t>(s.gdn_head_dim);
    const size_t fo_d_tot  = n_gdn * 16ULL * static_cast<size_t>(s.gdn_v_heads);
    const size_t ple_c_tot = static_cast<size_t>(4 * s.hidden_size) * 12ULL;
    const size_t ema_tot   = static_cast<size_t>(s.n_layers) * static_cast<size_t>(s.n_experts);

    const Qwen4MidEditCkpt* ck_ptr = nullptr;
    if (ckpt_pos > 0) {
        const auto* bank = mid_edit_bank_find(raw);
        if (!bank) return false;
        auto it = bank->ckpts.find(ckpt_pos);
        if (it == bank->ckpts.end()) return false;
        const Qwen4MidEditCkpt& ck = it->second;
        if (ck.cur_pos != ckpt_pos) return false;
        if (gdn_s_tot > 0 && raw->gdn_S_all && ck.gdn_S.size() != gdn_s_tot) return false;
        if (gdn_c_tot > 0 && raw->gdn_conv_all && ck.gdn_conv.size() != gdn_c_tot) return false;
        if (raw->fo_gdn_K_all && fo_k_tot > 0) {
            if (ck.fo_k.size() != fo_k_tot || ck.fo_v.size() != fo_v_tot ||
                ck.fo_dec.size() != fo_d_tot || ck.fo_beta.size() != fo_d_tot) return false;
        }
        if (raw->dPleConvState && ple_c_tot > 0 && ck.ple_conv.size() != ple_c_tot) return false;
        if (raw->has_causal_ema_router() && raw->d_router_ema_state && ema_tot > 0 && ck.router_ema.size() != ema_tot) return false;
        ck_ptr = &ck;
    }

    raw->wait_pending_commit_on(raw->st_main);
    raw->sync_pending_prefill_ple_io();
    raw->invalidate_anchor_ple_prefetch();
    raw->invalidate_inplace_prefix();

    if (ckpt_pos == 0) {
        if (gdn_s_tot > 0 && raw->gdn_S_all) OPTC_CK(cudaMemsetAsync(raw->gdn_S_all, 0, gdn_s_tot * sizeof(float), raw->st_main));
        if (gdn_c_tot > 0 && raw->gdn_conv_all) OPTC_CK(cudaMemsetAsync(raw->gdn_conv_all, 0, gdn_c_tot * sizeof(__nv_bfloat16), raw->st_main));
        if (raw->fo_gdn_K_all && fo_k_tot > 0) {
            OPTC_CK(cudaMemsetAsync(raw->fo_gdn_K_all,    0, fo_k_tot * sizeof(__nv_bfloat16), raw->st_main));
            OPTC_CK(cudaMemsetAsync(raw->fo_gdn_V_all,    0, fo_v_tot * sizeof(__nv_bfloat16), raw->st_main));
            OPTC_CK(cudaMemsetAsync(raw->fo_gdn_dec_all,  0, fo_d_tot * sizeof(float),         raw->st_main));
            OPTC_CK(cudaMemsetAsync(raw->fo_gdn_beta_all, 0, fo_d_tot * sizeof(float),         raw->st_main));
        }
        if (raw->dPleConvState && ple_c_tot > 0) OPTC_CK(cudaMemsetAsync(raw->dPleConvState, 0, ple_c_tot * sizeof(__nv_bfloat16), raw->st_main));
        if (raw->has_causal_ema_router() && raw->d_router_ema_state && ema_tot > 0) {
            OPTC_CK(cudaMemsetAsync(raw->d_router_ema_state, 0, ema_tot * sizeof(float), raw->st_main));
        }
        raw->cur_pos = 0;
        const int32_t ple_eos = (raw->host_ple && raw->host_ple->is_loaded()) ? raw->host_ple->params().eos : kQwen4EosToken;
        raw->ple_history = optc::PleNgramHistory::start(ple_eos);
        OPTC_CK(cudaStreamSynchronize(raw->st_main));
        return true;
    }

    const Qwen4MidEditCkpt& ck = *ck_ptr;
    if (gdn_s_tot > 0 && raw->gdn_S_all) {
        OPTC_CK(cudaMemcpyAsync(raw->gdn_S_all, ck.gdn_S.data(), gdn_s_tot * sizeof(float), cudaMemcpyHostToDevice, raw->st_main));
    }
    if (gdn_c_tot > 0 && raw->gdn_conv_all) {
        OPTC_CK(cudaMemcpyAsync(raw->gdn_conv_all, ck.gdn_conv.data(), gdn_c_tot * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, raw->st_main));
    }
    if (raw->fo_gdn_K_all && fo_k_tot > 0) {
        OPTC_CK(cudaMemcpyAsync(raw->fo_gdn_K_all,    ck.fo_k.data(),    fo_k_tot * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, raw->st_main));
        OPTC_CK(cudaMemcpyAsync(raw->fo_gdn_V_all,    ck.fo_v.data(),    fo_v_tot * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, raw->st_main));
        OPTC_CK(cudaMemcpyAsync(raw->fo_gdn_dec_all,  ck.fo_dec.data(),  fo_d_tot * sizeof(float),         cudaMemcpyHostToDevice, raw->st_main));
        OPTC_CK(cudaMemcpyAsync(raw->fo_gdn_beta_all, ck.fo_beta.data(), fo_d_tot * sizeof(float),         cudaMemcpyHostToDevice, raw->st_main));
    }
    if (raw->dPleConvState && ple_c_tot > 0) {
        OPTC_CK(cudaMemcpyAsync(raw->dPleConvState, ck.ple_conv.data(), ple_c_tot * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, raw->st_main));
    }
    if (raw->has_causal_ema_router() && raw->d_router_ema_state && ema_tot > 0) {
        OPTC_CK(cudaMemcpyAsync(raw->d_router_ema_state, ck.router_ema.data(), ema_tot * sizeof(float), cudaMemcpyHostToDevice, raw->st_main));
    }
    raw->cur_pos     = ck.cur_pos;
    raw->ple_history = ck.ple_history;
    raw->note_kv_high_water(ck.cur_pos);
    OPTC_CK(cudaStreamSynchronize(raw->st_main));
    return true;
}
void EngineProxy::store_release_u64_host(uint64_t* p, uint64_t v) noexcept { OptcEngine::store_release_u64_host(p, v); }
void EngineProxy::invalidate_inplace_prefix() noexcept { raw->invalidate_inplace_prefix(); }
void EngineProxy::abort_pending_prefix_checkpoint_z1() noexcept { raw->abort_pending_prefix_checkpoint_z1(); }
void EngineProxy::attach_preloaded_host_ple_df11(std::unique_ptr<HostPleStoreBox> store, size_t vram_cache_mb, bool start_bg_warm) {
    std::unique_ptr<HostPleStore> raw_store;
    if (store && store->raw) {
        raw_store.reset(store->raw);
        store->raw = nullptr;
        store->owns = false;
    }
    raw->attach_preloaded_host_ple_df11(std::move(raw_store), vram_cache_mb, start_bg_warm);
}
void EngineProxy::enable_ple_vram_cache(size_t cache_mb) { raw->enable_ple_vram_cache(cache_mb); }
void EngineProxy::prefetch_anchor_ple_async(int32_t anchor_tok) { raw->prefetch_anchor_ple_async(anchor_tok); }
void EngineProxy::load_optc(const std::string& path, int max_seq_tokens, int max_batch_T, bool verify, int max_tc_prefill_T, bool force_k8v8_kv, bool k8v8_only, bool k4v4_only, bool defect_only, bool nvfp4_only, bool k6v4_only) {
    raw->load_optc(path, max_seq_tokens, max_batch_T, verify, max_tc_prefill_T, force_k8v8_kv, k8v8_only, k4v4_only, defect_only, nvfp4_only, k6v4_only);
}
const __nv_bfloat16* EngineProxy::last_layer_dX() const noexcept { return raw->last_layer_dX(); }
const __nv_bfloat16* EngineProxy::embed_weight_device() const noexcept { return raw->embed_weight_device(); }
LmHeadInt6View EngineProxy::lm_head_int6_view() const noexcept {
    const auto v = raw->lm_head_int6_view();
    return LmHeadInt6View{v.qlo, v.qhi, v.sc, v.V, v.H};
}
const __nv_bfloat16* EngineProxy::tap_buffer_device() const noexcept { return raw->tap_buffer_device(); }
void EngineProxy::set_tail_draft_hook(std::function<void(const __nv_bfloat16*, const __nv_bfloat16*, int, cudaStream_t)> hook, int max_T, bool recapture_existing) {
    raw->set_tail_draft_hook(std::move(hook), max_T, recapture_existing);
}
void EngineProxy::configure_taps(std::array<int, 5> layers_cfg, bool capture_post_next_hc_mix, int max_tap_T) {
    raw->configure_taps(layers_cfg, capture_post_next_hc_mix, max_tap_T);
}
void EngineProxy::enable_drafter_taps(int max_tap_T) { raw->enable_drafter_taps(max_tap_T); }
void EngineProxy::set_tap_config(std::array<int, 5> layers_cfg, bool attn_gr) { raw->set_tap_config(layers_cfg, attn_gr); }
void EngineProxy::reset_state() { raw->reset_state(); }
void EngineProxy::reset_kv() { raw->reset_kv(); }
void EngineProxy::reset_token_counts() { raw->reset_token_counts(); }
void EngineProxy::record_generated_tokens(const int32_t* toks, int n) { raw->record_generated_tokens(toks, n); }
void EngineProxy::fill_sample_params_struct(SampleParamsDevice& dst, bool apply_batch_pen) const noexcept {
    raw->fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(&dst), apply_batch_pen);
}
void EngineProxy::wait_prefix_archive_done() { raw->wait_prefix_archive_done(); }
void EngineProxy::wait_prefix_d2h_host() { raw->wait_prefix_d2h_host(); }
void EngineProxy::wait_prefix_d2h_host_nothrow() noexcept { raw->wait_prefix_d2h_host_nothrow(); }
void EngineProxy::note_prefill_stream_synced() noexcept { raw->note_prefill_stream_synced(); }
bool EngineProxy::begin_prefix_checkpoint_z1(const std::vector<int32_t>& ids, int logits_row, int tap_T, bool save_l2, bool defer_argmax_and_archive) {
    return raw->begin_prefix_checkpoint_z1(ids, logits_row, tap_T, save_l2, defer_argmax_and_archive);
}
void EngineProxy::finalize_prefix_checkpoint_z1(int logits_row) { raw->finalize_prefix_checkpoint_z1(logits_row); }
bool EngineProxy::save_prefix_checkpoint_z1(const std::vector<int32_t>& ids, int logits_row, int tap_T, bool save_l2) {
    return raw->save_prefix_checkpoint_z1(ids, logits_row, tap_T, save_l2);
}
void EngineProxy::save_prefix_snapshot(const std::vector<int32_t>& ids, int logits_row, int tap_T) {
    raw->save_prefix_snapshot(ids, logits_row, tap_T);
}
bool EngineProxy::try_restore_prefix(const std::vector<int32_t>& ids) { return raw->try_restore_prefix(ids); }
int EngineProxy::try_restore_longest_prefix(const std::vector<int32_t>& ids, bool* out_is_exact) { return raw->try_restore_longest_prefix(ids, out_is_exact); }
void EngineProxy::configure_disk_kv_cache(const std::string& cache_dir, size_t max_gb, const std::string& model_fingerprint, const std::string& kv_mode) {
    raw->configure_disk_kv_cache(cache_dir, max_gb, model_fingerprint, kv_mode);
}
size_t EngineProxy::flush_prefix_cache_to_disk() { return raw->flush_prefix_cache_to_disk(); }
size_t EngineProxy::warm_prefix_cache_from_disk() { return raw->warm_prefix_cache_from_disk(); }
bool EngineProxy::vmm_kv_active() const noexcept { return raw->vmm_kv_active(); }
size_t EngineProxy::vmm_kv_committed_bytes() const noexcept { return raw->vmm_kv_committed_bytes(); }
size_t EngineProxy::vmm_kv_reserved_bytes() const noexcept { return raw->vmm_kv_reserved_bytes(); }
bool EngineProxy::ensure_vmm_kv_committed(int seq_len) noexcept { return raw->ensure_vmm_kv_committed(seq_len); }
InplacePrefixMatch EngineProxy::match_inplace_prefix_primary(const std::vector<int32_t>& ids, bool allow_extension) const noexcept {
    return static_cast<InplacePrefixMatch>(raw->match_inplace_prefix_primary(ids, allow_extension));
}
InplacePrefixMatch EngineProxy::match_prethink_prefix(const std::vector<int32_t>& ids) const noexcept {
    return static_cast<InplacePrefixMatch>(raw->match_prethink_prefix(ids));
}
InplacePrefixMatch EngineProxy::match_inplace_prefix(const std::vector<int32_t>& ids, bool allow_extension) const noexcept {
    return static_cast<InplacePrefixMatch>(raw->match_inplace_prefix(ids, allow_extension));
}
bool EngineProxy::save_prethink_prefix_checkpoint(const std::vector<int32_t>& ids, int tap_T) {
    return raw->save_prethink_prefix_checkpoint(ids, tap_T);
}
void EngineProxy::prealloc_prethink_pinned_slab() noexcept {
    raw->prealloc_prethink_pinned_slab();
}
bool EngineProxy::save_inplace_prefix_checkpoint(const std::vector<int32_t>& ids, int logits_row, int tap_T) {
    return raw->save_inplace_prefix_checkpoint(ids, logits_row, tap_T);
}
int EngineProxy::try_restore_prethink_prefix(const std::vector<int32_t>& ids, bool sync) {
    return raw->try_restore_prethink_prefix(ids, sync);
}
int EngineProxy::try_restore_inplace_prefix(const std::vector<int32_t>& ids, bool allow_extension, bool* out_is_exact, bool sync) {
    return raw->try_restore_inplace_prefix(ids, allow_extension, out_is_exact, sync);
}
int EngineProxy::save_spec_state_gpu() { return raw->save_spec_state_gpu(); }
void EngineProxy::restore_spec_state_gpu(int saved_pos) { raw->restore_spec_state_gpu(saved_pos); }
void EngineProxy::capture_spec_verify_graph(int T_g) { raw->capture_spec_verify_graph(T_g); }
void EngineProxy::capture_decode_graph(int T_g) { raw->capture_decode_graph(T_g); }
void EngineProxy::sync_pending_prefill_ple_io() { raw->sync_pending_prefill_ple_io(); }
std::vector<int32_t> EngineProxy::forward_tokens_spec_verify(const std::vector<int32_t>& tokens, bool need_logits) {
    return raw->forward_tokens_spec_verify(tokens, need_logits);
}
const TargetTopKDist* EngineProxy::forward_tokens_spec_verify_sampled(const std::vector<int32_t>& tokens) {
    return reinterpret_cast<const TargetTopKDist*>(raw->forward_tokens_spec_verify_sampled(tokens));
}
void EngineProxy::enqueue_spec_verify_logits_only(const std::vector<int32_t>& tokens) {
    raw->enqueue_spec_verify_logits_only(tokens);
}
std::vector<int32_t> EngineProxy::finish_spec_verify_masked_greedy(int T_active, const uint32_t* d_masks, const uint8_t* d_active, size_t mask_stride) {
    return raw->finish_spec_verify_masked_greedy(T_active, d_masks, d_active, mask_stride);
}
const TargetTopKDist* EngineProxy::finish_spec_verify_masked_sampled(int T_active, const uint32_t* d_masks, const uint8_t* d_active, size_t mask_stride) {
    return reinterpret_cast<const TargetTopKDist*>(raw->finish_spec_verify_masked_sampled(T_active, d_masks, d_active, mask_stride));
}
void EngineProxy::commit_spec_state_prefix(int n_commit, int T_verify, const int32_t* batch_tokens, cudaStream_t commit_st, bool fork_already_recorded) {
    raw->commit_spec_state_prefix(n_commit, T_verify, batch_tokens, commit_st, fork_already_recorded);
}
void EngineProxy::capture_tree_verify_graph(int T_g) { raw->capture_tree_verify_graph(T_g); }
std::vector<int32_t> EngineProxy::forward_tokens_spec_verify_tree(const TreeVerifyPlan& plan, bool force_eager, std::vector<float>* out_logits, bool need_logits) {
    return raw->forward_tokens_spec_verify_tree(plan, force_eager, out_logits, need_logits);
}
const TargetTopKDist* EngineProxy::forward_tokens_spec_verify_tree_sampled(const TreeVerifyPlan& plan, bool force_eager) {
    return reinterpret_cast<const TargetTopKDist*>(raw->forward_tokens_spec_verify_tree_sampled(plan, force_eager));
}
void EngineProxy::gather_winning_path_taps(const int32_t* win_nodes, int n_commit, __nv_bfloat16* dst_flat_taps, cudaStream_t stream, int n_taps) {
    raw->gather_winning_path_taps(win_nodes, n_commit, dst_flat_taps, stream, n_taps);
}
void EngineProxy::commit_spec_state_tree(const TreeVerifyPlan& plan, const std::vector<int32_t>& win_nodes, cudaStream_t commit_st, bool fork_already_recorded) {
    raw->commit_spec_state_tree(plan, win_nodes, commit_st, fork_already_recorded);
}
void EngineProxy::capture_tidar_graph(int T_ver, int T_msk, bool sparse_mode) { raw->capture_tidar_graph(T_ver, T_msk, sparse_mode); }
SoloSpecGpuTreeOut EngineProxy::forward_solospec_pass_a_to_tree16_fused(int32_t anchor, int B_d, bool use_litetree, int K_top, bool graphed, bool commit_anchor, int tree_size, int mask_id_filter) {
    const auto o = raw->forward_solospec_pass_a_to_tree16_fused(anchor, B_d, use_litetree, K_top, graphed, commit_anchor, tree_size, mask_id_filter);
    SoloSpecGpuTreeOut out{};
    std::memcpy(&out, &o, sizeof(out));
    return out;
}
void EngineProxy::capture_solospec_duallane_tree_graph(int T_ver, int B_d, bool sparse_mode, int draft_ver_attn_mode) {
    raw->capture_solospec_duallane_tree_graph(T_ver, B_d, sparse_mode, draft_ver_attn_mode);
}
std::vector<int32_t> EngineProxy::forward_tokens_solospec_duallane_tree(
    const TreeVerifyPlan& plan, int B_d, int draft_ver_attn_mode, bool graphed,
    std::vector<float>* out_logits, std::vector<__nv_bfloat16>* out_draft_hidden,
    const int32_t* carry_ids, const float* carry_probs, int carry_k,
    bool force_write_logits, int in_graph_tree16_mode)
{
    return raw->forward_tokens_solospec_duallane_tree(
        plan, B_d, draft_ver_attn_mode, graphed, out_logits, out_draft_hidden,
        carry_ids, carry_probs, carry_k, force_write_logits, in_graph_tree16_mode);
}
int32_t EngineProxy::prefill_tokens(const std::vector<int32_t>& tokens, bool skip_head, const int32_t* next_tokens, int next_T, bool defer_sync) {
    return raw->prefill_tokens(tokens, skip_head, next_tokens, next_T, defer_sync);
}
bool EngineProxy::should_use_layer_prefill(int seq_len) const noexcept {
    return raw->should_use_layer_prefill(seq_len);
}
int32_t EngineProxy::prefill_tokens_chunked(const std::vector<int32_t>& tokens, int chunk_size, bool skip_final_head) {
    return raw->prefill_tokens_chunked(tokens, chunk_size, skip_final_head);
}
std::vector<int32_t> EngineProxy::forward_tokens_all_argmax(const std::vector<int32_t>& tokens, bool need_logits) {
    return raw->forward_tokens_all_argmax(tokens, need_logits);
}
void EngineProxy::extract_top_logprobs(
    const int32_t* h_row_indices,
    const int32_t* h_chosen_ids,
    const int32_t* h_top_ks,
    int n_rows,
    int uniform_top_k,
    GpuTokenLogprobPod* h_out,
    const float* d_logits_override,
    const int32_t* d_chosen_ids_override)
{
    raw->extract_top_logprobs(
        h_row_indices, h_chosen_ids, h_top_ks, n_rows, uniform_top_k, h_out,
        d_logits_override, d_chosen_ids_override);
}
void EngineProxy::set_solo_token_bitmask(const uint32_t* d_mask) noexcept {
    raw->set_solo_token_bitmask(d_mask);
}
void EngineProxy::apply_token_bitmask_on_logits(const uint32_t* d_mask) {
    raw->apply_token_bitmask_on_logits(d_mask);
}
int32_t EngineProxy::apply_token_bitmask_and_argmax_current_logits(const uint32_t* d_mask) {
    return raw->apply_token_bitmask_and_argmax_current_logits(d_mask);
}
DecodeChainResult EngineProxy::run_decode_chain_t1(int32_t first_anchor_tok, int max_steps, int32_t eos0, int32_t eos1, const std::function<ChainStepAction(int32_t)>& on_token, const std::atomic<bool>* promote_flag) {
    const auto r = raw->run_decode_chain_t1(first_anchor_tok, max_steps, eos0, eos1, [&](int32_t tok) -> OptcEngine::ChainStepAction {
        const ChainStepAction a = on_token(tok);
        if (a == ChainStepAction::STOP_NOW) return OptcEngine::ChainStepAction::STOP_NOW;
        if (a == ChainStepAction::PROMOTE_NOW) return OptcEngine::ChainStepAction::PROMOTE_NOW;
        return OptcEngine::ChainStepAction::CONTINUE;
    }, promote_flag);
    return DecodeChainResult{r.next_tok, r.hit_eos, r.stopped_by_cb, r.cb_ingested_extra, r.promoted};
}

SoloRecurrentSlabInfo EngineProxy::solo_recurrent_slab_info() const noexcept {
    const auto s = raw->solo_recurrent_slab_info();
    SoloRecurrentSlabInfo out{};
    out.base_ptr              = s.base_ptr;
    out.total_bytes           = s.total_bytes;
    out.off_gdn_S             = s.off_gdn_S;
    out.gdn_s_layer_bytes     = s.gdn_s_layer_bytes;
    out.off_gdn_conv          = s.off_gdn_conv;
    out.gdn_conv_layer_bytes  = s.gdn_conv_layer_bytes;
    out.off_ple_conv          = s.off_ple_conv;
    out.off_idx_k_raw         = s.off_idx_k_raw;
    out.idx_k_raw_layer_bytes = s.idx_k_raw_layer_bytes;
    out.n_gdn_layers          = s.n_gdn_layers;
    out.n_qsa_layers          = s.n_qsa_layers;
    out.any_qsa_idx           = s.any_qsa_idx;
    return out;
}

q4_batch::Qwen4BatchKvMode EngineProxy::kv_mode_for_batch() const noexcept {
    return raw->kv_mode_for_batch();
}

void EngineProxy::init_batch_engine_scratch() {
    raw->init_batch_engine_scratch();
}

void EngineProxy::destroy_batch_graphs() noexcept {
    raw->destroy_batch_graphs();
}

size_t EngineProxy::trim_solo_vmm_kv_to_zero() noexcept {
    return raw->trim_solo_vmm_kv_to_zero();
}
size_t EngineProxy::yield_solo_vmm_kv(size_t target_reclaim_bytes) noexcept {
    return raw->yield_solo_vmm_kv(target_reclaim_bytes);
}

void EngineProxy::set_vmm_growth_guard(std::function<bool(size_t)> guard) {
    raw->set_vmm_growth_guard(std::move(guard));
}

void EngineProxy::signal_chain_promote_cancel() noexcept {
    raw->signal_chain_promote_cancel();
}

void EngineProxy::clear_chain_promote_cancel() noexcept {
    raw->clear_chain_promote_cancel();
}

void EngineProxy::run_batched_decode_step(
    int B,
    const int32_t* flat_toks,
    const q4_batch::Qwen4BatchStepMetaDevice& meta,
    const q4_batch::Qwen4BatchSampleParamsDevice* sp_rows,
    const q4_batch::Qwen4SparsePenaltyEntry* pen_entries,
    size_t n_pen_entries,
    const int32_t* pen_row_offsets,
    const int32_t* pen_use_pen,
    const q4_batch::Qwen4BatchQsaKvDesc& kv_desc,
    const q4_batch::Qwen4BatchStateSlabDesc& slab,
    q4_batch::Qwen4BatchKvMode kv_mode,
    PleNgramHistory* slot_ple_histories,
    int32_t* out_tokens,
    const int32_t* lp_top_ks,
    GpuTokenLogprobPod* lp_out,
    const uint32_t* d_fsm_masks,
    size_t fsm_mask_stride,
    const uint8_t* d_fsm_active)
{
    raw->run_batched_decode_step(
        B, flat_toks, meta, sp_rows, pen_entries, n_pen_entries, pen_row_offsets, pen_use_pen,
        kv_desc, slab, kv_mode, reinterpret_cast<optc::PleNgramHistory*>(slot_ple_histories), out_tokens,
        lp_top_ks, lp_out, d_fsm_masks, fsm_mask_stride, d_fsm_active);
}

int EngineProxy::batch_varlen_max_T() const noexcept {
    return raw->batch_varlen_max_T();
}

void EngineProxy::run_batched_varlen_step(
    int n_rows,
    int n_seqs,
    int n_emit,
    int max_pos_in_step,
    const int32_t* flat_toks,
    const q4_batch::Qwen4BatchStepMetaDevice& meta,
    const q4_batch::Qwen4BatchSampleParamsDevice* sp_rows,
    const q4_batch::Qwen4SparsePenaltyEntry* pen_entries,
    size_t n_pen_entries,
    const int32_t* pen_row_offsets,
    const int32_t* pen_use_pen,
    const q4_batch::Qwen4BatchQsaKvDesc& kv_desc,
    const q4_batch::Qwen4BatchStateSlabDesc& slab,
    q4_batch::Qwen4BatchKvMode kv_mode,
    PleNgramHistory* slot_ple_histories,
    int32_t* out_tokens,
    void* single_seq_slot_ptr,
    const int32_t* lp_top_ks,
    GpuTokenLogprobPod* lp_out,
    const uint32_t* d_fsm_masks,
    size_t fsm_mask_stride,
    const uint8_t* d_fsm_active)
{
    raw->run_batched_varlen_step(
        n_rows, n_seqs, n_emit, max_pos_in_step,
        flat_toks, meta, sp_rows, pen_entries, n_pen_entries, pen_row_offsets, pen_use_pen,
        kv_desc, slab, kv_mode, reinterpret_cast<optc::PleNgramHistory*>(slot_ple_histories), out_tokens,
        single_seq_slot_ptr, lp_top_ks, lp_out, d_fsm_masks, fsm_mask_stride, d_fsm_active);
}

void EngineProxy::migrate_solo_qsa_kv_to_slot0(
    const q4_batch::Qwen4BatchQsaKvDesc& kv_desc,
    const q4_batch::Qwen4BatchStateSlabDesc& slab,
    q4_batch::Qwen4BatchKvMode kv_mode,
    int32_t committed_pos)
{
    raw->migrate_solo_qsa_kv_to_slot0(kv_desc, slab, kv_mode, committed_pos);
}

size_t EngineProxy::batch_spec_scratch_bytes() const noexcept {
    return raw->batch_spec_scratch_bytes();
}

void EngineProxy::free_batch_spec_scratch() noexcept {
    raw->free_batch_spec_scratch();
}

void EngineProxy::run_batched_spec_verify_step(
    int n_rows,
    int n_seqs,
    int max_pos_in_step,
    const int32_t* flat_toks,
    const q4_batch::Qwen4BatchStepMetaDevice& meta,
    const q4_batch::Qwen4BatchSampleParamsDevice* sp_rows,
    const q4_batch::Qwen4SparsePenaltyEntry* pen_entries,
    size_t n_pen_entries,
    const int32_t* pen_row_offsets,
    const int32_t* pen_use_pen,
    const q4_batch::Qwen4BatchQsaKvDesc& kv_desc,
    const q4_batch::Qwen4BatchStateSlabDesc& slab,
    q4_batch::Qwen4BatchKvMode kv_mode,
    const PleNgramHistory* slot_ple_histories,
    bool capture_taps,
    int32_t* out_tokens)
{
    raw->run_batched_spec_verify_step(
        n_rows, n_seqs, max_pos_in_step,
        flat_toks, meta, sp_rows, pen_entries, n_pen_entries, pen_row_offsets, pen_use_pen,
        kv_desc, slab, kv_mode,
        reinterpret_cast<const optc::PleNgramHistory*>(slot_ple_histories),
        capture_taps, out_tokens);
}

void EngineProxy::commit_batched_spec_state(
    int n_seqs,
    const int32_t* h_seq_n_commit,
    const q4_batch::Qwen4BatchStepMetaDevice& meta,
    const int32_t* flat_toks,
    const q4_batch::Qwen4BatchQsaKvDesc& kv_desc,
    const q4_batch::Qwen4BatchStateSlabDesc& slab,
    PleNgramHistory* slot_ple_histories)
{
    raw->commit_batched_spec_state(
        n_seqs, h_seq_n_commit, meta, flat_toks, kv_desc, slab,
        reinterpret_cast<optc::PleNgramHistory*>(slot_ple_histories));
}

// ============================================================================
// Stage3DrafterProxy
// ============================================================================
Stage3DrafterProxy::Stage3DrafterProxy(Stage3Drafter* r)
    : raw(r), arch(r->arch),
      weight_fmt(*reinterpret_cast<DrafterWeightFmt*>(&r->weight_fmt)),
      n_taps(r->n_taps), n_layers(r->n_layers), inter(r->inter),
      n_q(r->n_q), n_kv(r->n_kv), head_dim(r->head_dim), k_draft(r->k_draft)
{}
std::unique_ptr<Stage3DrafterProxy> Stage3DrafterProxy::create() {
    auto* r = new Stage3Drafter();
    return std::unique_ptr<Stage3DrafterProxy>(new Stage3DrafterProxy(r));
}
Stage3DrafterProxy::~Stage3DrafterProxy() { delete raw; }
void Stage3DrafterProxy::load_optc(EngineProxy& eng, const std::string& path, bool verify) { raw->load_optc(*eng.raw, path, verify); }
void Stage3DrafterProxy::capture_draft_graph(EngineProxy& eng, int active_k) const { raw->capture_draft_graph(*eng.raw, active_k); }
std::vector<int32_t> Stage3DrafterProxy::draft_k(EngineProxy& eng, int32_t anchor_tok, int last_T, int active_k) const { return raw->draft_k(*eng.raw, anchor_tok, last_T, active_k); }

// ============================================================================
// DrafterV3Proxy
// ============================================================================
DrafterV3Proxy::DrafterV3Proxy(RollingKvArDrafterV3* r)
    : raw(r), arch(r->arch), version(r->version),
      weight_fmt(*reinterpret_cast<V3LinearFmt*>(&r->weight_fmt)),
      H(r->H), n_taps(r->n_taps), tap_layers(r->tap_layers), tap_mode(r->tap_mode),
      n_layers(r->n_layers), inter_size(r->inter_size), n_q(r->n_q), n_kv(r->n_kv),
      swa_window(r->swa_window), draft_vocab_size(r->draft_vocab_size),
      use_copy_head(r->use_copy_head), copy_rank(r->copy_rank), cur_pos(r->cur_pos),
      dIngestTapFlat(r->dIngestTapFlat), use_gpu_tree(r->use_gpu_tree)
{}
std::unique_ptr<DrafterV3Proxy> DrafterV3Proxy::create() {
    auto* r = new RollingKvArDrafterV3();
    return std::unique_ptr<DrafterV3Proxy>(new DrafterV3Proxy(r));
}
DrafterV3Proxy::~DrafterV3Proxy() { delete raw; }
bool DrafterV3Proxy::copy_head_enabled() const noexcept { return raw->copy_head.enabled; }
void DrafterV3Proxy::load_optc(EngineProxy& eng, const std::string& path, bool verify, int max_evict_windows) { raw->load_optc(*eng.raw, path, verify, max_evict_windows); }
void DrafterV3Proxy::reset(int min_pos_) { raw->reset(min_pos_); }
void DrafterV3Proxy::observe_tokens(const int32_t* token_ids, int count, cudaStream_t stream) { raw->observe_tokens(token_ids, count, stream); }
void DrafterV3Proxy::capture_ingest_body_graph(int tc, cudaStream_t stream) const { raw->capture_ingest_body_graph(tc, stream); }
void DrafterV3Proxy::ingest_taps(const __nv_bfloat16* d_taps, int T, cudaStream_t stream) { raw->ingest_taps(d_taps, T, stream); }
void DrafterV3Proxy::gather_engine_taps_flat(const __nv_bfloat16* dTapBuf, int tap_T, int n_take, cudaStream_t stream, int row_offset) const { raw->gather_engine_taps_flat(dTapBuf, tap_T, n_take, stream, row_offset); }
void DrafterV3Proxy::ingest_taps_from_engine(const __nv_bfloat16* dTapBuf, int tap_T, int n_take, cudaStream_t stream) { raw->ingest_taps_from_engine(dTapBuf, tap_T, n_take, stream); }
bool DrafterV3Proxy::can_use_archb_fast(int B) const { return raw->can_use_archb_fast(B); }
bool DrafterV3Proxy::can_use_archb_head() const { return raw->can_use_archb_head(); }
void DrafterV3Proxy::capture_step_graphs(const __nv_bfloat16* d_embed_table, cudaStream_t stream, const __nv_bfloat16* d_ext_h_prev) const { raw->capture_step_graphs(d_embed_table, stream, d_ext_h_prev); }
bool DrafterV3Proxy::can_use_fast_chain() const { return raw->can_use_fast_chain(); }
void DrafterV3Proxy::capture_fast_chain_graph(int depth, const __nv_bfloat16* d_embed_table, cudaStream_t stream, bool has_oov, const __nv_bfloat16* d_ext_h_prev) const { raw->capture_fast_chain_graph(depth, d_embed_table, stream, has_oov, d_ext_h_prev); }
FastChainResult DrafterV3Proxy::draft_chain_fast(int32_t anchor_id, int depth, cudaStream_t stream, const __nv_bfloat16* d_embed_table, const __nv_bfloat16* d_anchor_h_tap, float conf_thresh, int min_k, bool stochastic_top8, float draft_temp, uint64_t rng_seed) const {
    const auto r = raw->draft_chain_fast(anchor_id, depth, stream, d_embed_table, d_anchor_h_tap, conf_thresh, min_k, stochastic_top8, draft_temp, rng_seed);
    FastChainResult out{};
    std::memcpy(&out, &r, sizeof(out));
    return out;
}
bool DrafterV3Proxy::can_use_gpu_tree() const { return raw->can_use_gpu_tree(); }
void DrafterV3Proxy::capture_gpu_tree_graph(int max_depth, int beam_w, const __nv_bfloat16* d_embed_table, cudaStream_t stream, const __nv_bfloat16* d_ext_h_prev, int oov_mode) const {
    raw->capture_gpu_tree_graph(max_depth, beam_w, d_embed_table, stream, d_ext_h_prev, oov_mode);
}
void DrafterV3Proxy::draft_tree_16_gpu_async(int32_t anchor_id, const __nv_bfloat16* d_anchor_h_tap, const DraftTree16Config& tcfg, cudaStream_t stream, const __nv_bfloat16* d_embed_table) const {
    raw->draft_tree_16_gpu_async(anchor_id, d_anchor_h_tap, *reinterpret_cast<const optc::DraftTree16Config*>(&tcfg), stream, d_embed_table);
}
TreeVerifyPlan DrafterV3Proxy::sync_and_read_gpu_tree_plan(cudaStream_t stream, int* out_stopped_depth) const {
    return raw->sync_and_read_gpu_tree_plan(stream, out_stopped_depth);
}
TreeVerifyPlan DrafterV3Proxy::draft_tree_16(int32_t anchor_id, const __nv_bfloat16* d_anchor_h_tap, const DraftTree16Config& tcfg, cudaStream_t stream, const __nv_bfloat16* d_embed_table, int* out_stopped_depth) const {
    return raw->draft_tree_16(anchor_id, d_anchor_h_tap, *reinterpret_cast<const optc::DraftTree16Config*>(&tcfg), stream, d_embed_table, out_stopped_depth);
}

// ============================================================================
// DmtpDrafterProxy
// ============================================================================
DmtpDrafterProxy::DmtpDrafterProxy(OptcDmtpDrafter* r)
    : raw(r), H(r->H), vocab_size(r->vocab_size),
      mtp_qsa_kv_heads(r->mtp_qsa_kv_heads), mtp_qsa_head_dim(r->mtp_qsa_head_dim),
      dmtp_num_layers(r->dmtp_num_layers), dmtp_n_taps(r->dmtp_n_taps),
      dmtp_block_size(r->dmtp_block_size), dmtp_total_drafts(r->dmtp_total_drafts),
      target_layer_ids(r->target_layer_ids), has_target_layer_ids(r->has_target_layer_ids),
      has_draft_head(r->has_draft_head), draft_vocab_size(r->draft_vocab_size),
      dmtp_full_fp8(r->dmtp_full_fp8), max_ctx(r->max_ctx),
      aux_overlap_enabled(r->aux_overlap_enabled)
{}
std::unique_ptr<DmtpDrafterProxy> DmtpDrafterProxy::create() {
    auto* r = new OptcDmtpDrafter();
    return std::unique_ptr<DmtpDrafterProxy>(new DmtpDrafterProxy(r));
}
DmtpDrafterProxy::~DmtpDrafterProxy() {
    wide_dmtp_free_for_raw(raw);
    delete raw;
}
size_t DmtpDrafterProxy::vram_bytes() const noexcept { return raw->vram_bytes(); }
ContiguousWeightSlice DmtpDrafterProxy::prepare_contiguous_load(const OptcReader& rd, int max_ctx_tokens, const __nv_bfloat16* target_embed_ptr, const LmHeadInt6View& target_lm_head_view, cudaStream_t stream, bool use_full_layer_fp8, bool init_oov_from_reader) {
    const auto s = raw->prepare_contiguous_load(rd, max_ctx_tokens, target_embed_ptr, *reinterpret_cast<const optc::LmHeadInt6View*>(&target_lm_head_view), stream, use_full_layer_fp8, init_oov_from_reader);
    return ContiguousWeightSlice{s.d_base, s.payload_bytes, s.base_file_offset};
}
void DmtpDrafterProxy::finalize_preloaded_oov(cudaStream_t stream, const int32_t* host_draft_vocab_ids) { raw->finalize_preloaded_oov(stream, host_draft_vocab_ids); }
void DmtpDrafterProxy::load(const std::string& path, int max_ctx_tokens, const __nv_bfloat16* target_embed_ptr, const LmHeadInt6View& target_lm_head_view, cudaStream_t stream, bool use_full_layer_fp8, bool verify_checksum) {
    raw->load(path, max_ctx_tokens, target_embed_ptr, *reinterpret_cast<const optc::LmHeadInt6View*>(&target_lm_head_view), stream, use_full_layer_fp8, verify_checksum);
}
void DmtpDrafterProxy::bind_target_vb1_embed(const EngineProxy& eng) noexcept {
    raw->set_target_vb1_embed(eng.raw->embed_vb1_view());
}
void DmtpDrafterProxy::reset_state(cudaStream_t stream) { raw->reset_state(stream); }
void DmtpDrafterProxy::observe_session_tokens(const int32_t* tokens, int count, cudaStream_t stream) { raw->observe_session_tokens(tokens, count, stream); }
void DmtpDrafterProxy::observe_session_tokens_async_ckpt(const int32_t* tokens, int count, cudaStream_t fallback_st) { raw->observe_session_tokens_async_ckpt(tokens, count, fallback_st); }
void DmtpDrafterProxy::fence_ckpt_mtp_on(cudaStream_t st) const { raw->fence_ckpt_mtp_on(st); }
void DmtpDrafterProxy::fence_ckpt_full_on(cudaStream_t st) const { raw->fence_ckpt_full_on(st); }
void DmtpDrafterProxy::fence_ckpt_for_draft_step(cudaStream_t st, bool writes_dmtp_swa) const { raw->fence_ckpt_for_draft_step(st, writes_dmtp_swa); }
void DmtpDrafterProxy::sync_ckpt_host() const { raw->sync_ckpt_host(); }
void DmtpDrafterProxy::sync_ckpt_host_nothrow() const noexcept { raw->sync_ckpt_host_nothrow(); }
void DmtpDrafterProxy::save_snapshot(DmtpStateSnapshotBox& snap, cudaStream_t stream) const { raw->save_snapshot(*snap.ptr, stream); }
void DmtpDrafterProxy::save_snapshot_inplace_prefix(DmtpStateSnapshotBox& snap, cudaStream_t stream, bool sync, const __nv_bfloat16* d_pending_x, size_t pending_x_bytes, bool use_async_ckpt_stream) const {
    raw->save_snapshot_inplace_prefix(*snap.ptr, stream, sync, d_pending_x, pending_x_bytes, use_async_ckpt_stream);
}
void DmtpDrafterProxy::restore_snapshot_inplace_prefix(const DmtpStateSnapshotBox& snap, cudaStream_t stream, __nv_bfloat16* d_pending_x_out, size_t pending_x_bytes, bool use_async_ckpt_stream) {
    raw->restore_snapshot_inplace_prefix(*snap.ptr, stream, d_pending_x_out, pending_x_bytes, use_async_ckpt_stream);
}
void DmtpDrafterProxy::restore_snapshot(const DmtpStateSnapshotBox& snap, cudaStream_t stream) { raw->restore_snapshot(*snap.ptr, stream); }
void DmtpDrafterProxy::ingest_prefill_chunk(const __nv_bfloat16* d_taps_5xTxH, const __nv_bfloat16* d_x_pre_mixer_Tx4H, const int32_t* d_next_tokens, const int32_t* d_positions, int32_t T, int32_t pos0_host, cudaStream_t stream, bool skip_swa, int32_t tap_T, bool precomputed_fc_hid) {
    raw->ingest_prefill_chunk(d_taps_5xTxH, d_x_pre_mixer_Tx4H, d_next_tokens, d_positions, T, pos0_host, stream, skip_swa, tap_T, precomputed_fc_hid);
}
int DmtpDrafterProxy::tail_spec_max_T() noexcept { return OptcDmtpDrafter::tail_spec_max_T(); }
void DmtpDrafterProxy::tail_spec_precompute(const __nv_bfloat16* d_taps_5xTxH, const __nv_bfloat16* d_x_Tx4H, int32_t T, cudaStream_t stream) {
    raw->tail_spec_precompute(d_taps_5xTxH, d_x_Tx4H, T, stream);
}
const __nv_bfloat16* DmtpDrafterProxy::spec_dmtp_ctx_n_device() const noexcept { return raw->spec_dmtp_ctx_n_device(); }
const __nv_bfloat16* DmtpDrafterProxy::spec_mtp_fc_hid_device() const noexcept { return raw->spec_mtp_fc_hid_device(); }
void DmtpDrafterProxy::precompute_dmtp_ctx_n(const __nv_bfloat16* d_taps_5xTxH, __nv_bfloat16* dst_ctx_n_TxH, int32_t T, int32_t tap_T, cudaStream_t stream) { raw->precompute_dmtp_ctx_n(d_taps_5xTxH, dst_ctx_n_TxH, T, tap_T, stream); }
void DmtpDrafterProxy::precompute_mtp_fc_hidden(const __nv_bfloat16* src_x_Tx4H, __nv_bfloat16* dst_fc_hid_Tx4H, int32_t T, cudaStream_t stream) { raw->precompute_mtp_fc_hidden(src_x_Tx4H, dst_fc_hid_Tx4H, T, stream); }
void DmtpDrafterProxy::ingest_precomputed_dmtp_ctx_n(const __nv_bfloat16* d_ctx_n_TxH, int32_t T, int32_t pos0_host, cudaStream_t stream, bool skip_swa) { raw->ingest_precomputed_dmtp_ctx_n(d_ctx_n_TxH, T, pos0_host, stream, skip_swa); }
void DmtpDrafterProxy::draft_step(
    const __nv_bfloat16* d_x_pre_mixer_4H, const int32_t* d_anchor_tok, const int32_t* d_pos_mtp,
    const int32_t* d_pos0_dev, const int32_t* d_add_count_dev, const uint32_t* d_seq_dev,
    const DmtpSamplingConfig* d_sampling_cfg, int32_t* d_drafts_out_7, DmtpDraftDist* d_dists_out_7,
    cudaStream_t stream, const __nv_bfloat16* d_taps_verify, int32_t T_taps,
    const int32_t* d_valid_taps, const __nv_bfloat16* d_pending_x_all_8x4H,
    const int32_t* d_mtp_toks_8, const int32_t* d_mtp_pos_8, const int32_t* d_valid_mtp,
    DmtpTreeExtras* d_tree_extras_out, int32_t block_size_override,
    bool capture_chain2_bridge, bool precomputed_tail_spec)
{
    raw->draft_step(
        d_x_pre_mixer_4H, d_anchor_tok, d_pos_mtp, d_pos0_dev, d_add_count_dev, d_seq_dev,
        reinterpret_cast<const dmtp::DmtpSamplingConfig*>(d_sampling_cfg),
        d_drafts_out_7, reinterpret_cast<dmtp::DmtpDraftDist*>(d_dists_out_7),
        stream, d_taps_verify, T_taps, d_valid_taps, d_pending_x_all_8x4H,
        d_mtp_toks_8, d_mtp_pos_8, d_valid_mtp,
        reinterpret_cast<dmtp::DmtpTreeExtras*>(d_tree_extras_out),
        block_size_override, capture_chain2_bridge, precomputed_tail_spec);
}

size_t DmtpDrafterProxy::batch_scratch_bytes() const noexcept {
    return raw->batch_scratch_bytes();
}

size_t DmtpDrafterProxy::estimate_batch_scratch_bytes() const noexcept {
    return raw->estimate_batch_scratch_bytes();
}

void DmtpDrafterProxy::ensure_batch_scratch(cudaStream_t stream) {
    raw->ensure_batch_scratch(stream);
}

void DmtpDrafterProxy::free_batch_scratch() noexcept {
    wide_dmtp_free_for_raw(raw);
    raw->free_batch_scratch();
}

void DmtpDrafterProxy::ingest_taps_and_mtp_batched(
    const __nv_bfloat16* d_taps_5xTxH,
    const __nv_bfloat16* d_x_Tx4H,
    int32_t T_verify,
    const DmtpBatchKvSlabDesc& kv_slab,
    const DmtpBatchIngestSeq* seqs,
    int32_t n_seqs,
    cudaStream_t stream)
{
    raw->ingest_taps_and_mtp_batched(
        d_taps_5xTxH, d_x_Tx4H, T_verify,
        *reinterpret_cast<const dmtp::DmtpBatchKvSlabDesc*>(&kv_slab),
        reinterpret_cast<const dmtp::DmtpBatchIngestSeq*>(seqs),
        n_seqs, stream);
}

void DmtpDrafterProxy::draft_step_batched(
    const DmtpBatchKvSlabDesc& kv_slab,
    const DmtpBatchDraftSeq* seqs,
    int32_t n_seqs,
    int32_t* h_out_drafts_8x8,
    cudaStream_t stream)
{
    raw->draft_step_batched(
        *reinterpret_cast<const dmtp::DmtpBatchKvSlabDesc*>(&kv_slab),
        reinterpret_cast<const dmtp::DmtpBatchDraftSeq*>(seqs),
        n_seqs, h_out_drafts_8x8, stream);
}

// ============================================================================
// SoloSpecProxy
// ============================================================================
SoloSpecProxy::SoloSpecProxy(SoloSpecM3Adapter* r)
    : raw(r), lora_rank(r->lora_rank), lora_alpha(r->lora_alpha), lora_scale(r->lora_scale),
      block_size(r->block_size), mask_token_id(r->mask_token_id), exit_layer(r->exit_layer),
      bridge_mlp_dim(r->bridge_mlp_dim), num_loaded_projs(r->num_loaded_projs),
      d_topk_ids(r->d_topk_ids), d_topk_lp(r->d_topk_lp), d_topk_none_lp(r->d_topk_none_lp),
      h_topk_ids_pinned(r->h_topk_ids_pinned), h_topk_lp_pinned(r->h_topk_lp_pinned),
      precomputed_tree16_valid(r->precomputed_tree16_valid),
      precomputed_tree16_use_lt(r->precomputed_tree16_use_lt),
      precomputed_tree16_bd(r->precomputed_tree16_bd),
      precomputed_tree16_k(r->precomputed_tree16_k)
{}
std::unique_ptr<SoloSpecProxy> SoloSpecProxy::create() {
    auto* r = new SoloSpecM3Adapter();
    return std::unique_ptr<SoloSpecProxy>(new SoloSpecProxy(r));
}
SoloSpecProxy::~SoloSpecProxy() { delete raw; }
size_t SoloSpecProxy::vram_bytes() const { return raw->vram_bytes(); }
void SoloSpecProxy::fused_layer_counts(int& n_gdn_f, int& n_qsa_f) const {
    n_gdn_f = 0; n_qsa_f = 0;
    for (const auto& L : raw->layers) {
        if (L.qsa_fused.enabled) ++n_qsa_f;
        if (L.gdn_fused.enabled) ++n_gdn_f;
    }
}
bool SoloSpecProxy::litetree_loaded() const noexcept { return raw->litetree.loaded; }
bool SoloSpecProxy::litetree_gpu_loaded() const noexcept { return raw->litetree_gpu.loaded; }
int SoloSpecProxy::litetree_gpu_top_k() const noexcept { return raw->litetree_gpu.cfg.top_k; }
void SoloSpecProxy::litetree_gpu_score_async(const int32_t* d_ids, const float* d_lp, const float* d_none_lp, const __nv_bfloat16* d_draft_hidden, const __nv_bfloat16* d_embed_tokens, int live_rows, int32_t root_tok, int vocab_size, cudaStream_t stream, int row_offset, int src_rows) const {
    raw->litetree_gpu.score_gpu_async(d_ids, d_lp, d_none_lp, d_draft_hidden, d_embed_tokens, live_rows, root_tok, vocab_size, stream, row_offset, src_rows);
}
void SoloSpecProxy::load_optc_lora(const std::string& path, const ModelShape& shape) { raw->load_optc_lora(path, shape); }
void SoloSpecProxy::clear_precomputed_tree16() const { raw->clear_precomputed_tree16(); }
SoloSpecGpuTreeOut SoloSpecProxy::read_precomputed_tree16() const {
    const auto o = raw->read_precomputed_tree16();
    SoloSpecGpuTreeOut out{};
    std::memcpy(&out, &o, sizeof(out));
    return out;
}
SoloSpecGpuGreedyVerifyOut SoloSpecProxy::read_precomputed_greedy_verify() const {
    const auto o = raw->read_precomputed_greedy_verify();
    SoloSpecGpuGreedyVerifyOut out{};
    std::memcpy(&out, &o, sizeof(out));
    return out;
}
void SoloSpecProxy::clear_precomputed_topk() const { raw->clear_precomputed_topk(); }
void SoloSpecProxy::extract_draft_topk_gpu_async(const float* d_draft_logits, int B_d, int V, int K, cudaStream_t stream, int mask_id) const {
    raw->extract_draft_topk_gpu_async(d_draft_logits, B_d, V, K, stream, mask_id);
}
void SoloSpecProxy::build_tree16_gpu_async(int live_rows, int K, bool after_bonus_mode, bool use_litetree, const int32_t* d_bonus_tok, int32_t root_tok_arg, cudaStream_t stream, int row_offset, int tree_size) const {
    raw->build_tree16_gpu_async(live_rows, K, after_bonus_mode, use_litetree, d_bonus_tok, root_tok_arg, stream, row_offset, tree_size);
}
SoloSpecGpuTreeOut SoloSpecProxy::sync_and_read_tree16(cudaStream_t stream) const {
    const auto o = raw->sync_and_read_tree16(stream);
    SoloSpecGpuTreeOut out{};
    std::memcpy(&out, &o, sizeof(out));
    return out;
}
TreeVerifyPlan SoloSpecProxy::tree_plan_from_gpu_out(const SoloSpecGpuTreeOut& out) {
    return SoloSpecM3Adapter::tree_plan_from_gpu_out(*reinterpret_cast<const optc::SoloSpecGpuTreeOut*>(&out));
}
void SoloSpecProxy::build_shifted_soft_carry(
    const std::vector<int32_t>& topk_ids, const std::vector<float>& topk_lp,
    int B_d, int K, int shift, int carry_k,
    std::vector<int32_t>& out_carry_ids, std::vector<float>& out_carry_probs)
{
    SoloSpecM3Adapter::build_shifted_soft_carry(topk_ids, topk_lp, B_d, K, shift, carry_k, out_carry_ids, out_carry_probs);
}
SoloSpecGpuTreeOut SoloSpecProxy::run_post_commit_tree16_graphed(const __nv_bfloat16* d_draft_hidden, const __nv_bfloat16* d_embed_tokens, int live_rows, int row_offset, int src_rows, int32_t root_tok, int V, int K, bool use_litetree, int tree_size, cudaStream_t stream) const {
    const auto o = raw->run_post_commit_tree16_graphed(d_draft_hidden, d_embed_tokens, live_rows, row_offset, src_rows, root_tok, V, K, use_litetree, tree_size, stream);
    SoloSpecGpuTreeOut out{};
    std::memcpy(&out, &o, sizeof(out));
    return out;
}

// ============================================================================
// Free Launchers, Env Getters & Spec-WHILE Graph Builder
// ============================================================================
bool optc_env_bool(const char* name, bool default_val) { return optc::optc_env_bool(name, default_val); }
int  optc_env_int(const char* name, int default_val) { return optc::optc_env_int(name, default_val); }
int  optc_gdn_prefill_tsub() noexcept { return kernels::optc_gdn_prefill_tsub(); }
bool optc_gdn_st2_dv16_2cta() noexcept { return kernels::optc_gdn_st2_dv16_2cta(); }
bool optc_gdn_st1_fp16_accum() noexcept { return kernels::optc_gdn_st1_fp16_accum(); }
bool optc_use_mxf4_dense_bf16_act() noexcept { return kernels::optc_use_mxf4_dense_bf16_act(); }
bool optc_use_w8c2_lora() noexcept { return optc::optc_use_w8c2_lora(); }
bool optc_use_w8c2_tail() noexcept { return optc::optc_use_w8c2_tail(); }
bool optc_use_w9c_litetree() noexcept { return optc::optc_use_w9c_litetree(); }
bool dmtp_ingraph_mtp_ingest_enabled() noexcept { return dmtp::dmtp_ingraph_mtp_ingest_enabled(); }
bool dmtp_kv_only_prefill_enabled() noexcept { return dmtp::dmtp_kv_only_prefill_enabled(); }
int  dmtp_max_kv_env() noexcept { return dmtp::dmtp_max_kv_env(); }
int  dmtp_prefill_tail_window() noexcept { return dmtp::dmtp_prefill_tail_window(); }
bool mtp_fast_dispatch_y1_enabled() noexcept { return dmtp::mtp_fast_dispatch_y1_enabled(); }
bool tail_draft_overlap_y2_enabled() noexcept { return dmtp::tail_draft_overlap_y2_enabled(); }
bool z8_async_snap_enabled() noexcept { return dmtp::z8_async_snap_enabled(); }

void launch_dmtp_copy_u32(const uint32_t* src, uint32_t* dst, int32_t n_words, cudaStream_t stream) {
    dmtp::launch_dmtp_copy_u32(src, dst, n_words, stream);
}
void launch_dmtp_publish_step_out(const int32_t* d_drafts, int32_t* d_drafts_mapped, int32_t n_drafts, const DmtpDraftDist* d_dists, DmtpDraftDist* d_dists_mapped, int32_t n_dists, const DmtpTreeExtras* d_tree, DmtpTreeExtras* d_tree_mapped, cudaStream_t stream) {
    dmtp::launch_dmtp_publish_step_out(
        d_drafts, d_drafts_mapped, n_drafts,
        reinterpret_cast<const dmtp::DmtpDraftDist*>(d_dists),
        reinterpret_cast<dmtp::DmtpDraftDist*>(d_dists_mapped), n_dists,
        reinterpret_cast<const dmtp::DmtpTreeExtras*>(d_tree),
        reinterpret_cast<dmtp::DmtpTreeExtras*>(d_tree_mapped), stream);
}
void launch_dmtp_write_tok_pos(int32_t* d_toks, int32_t* d_pos, const int32_t* h_toks, int32_t pos0, int32_t count, cudaStream_t stream) {
    dmtp::launch_dmtp_write_tok_pos(d_toks, d_pos, h_toks, pos0, count, stream);
}
void launch_dmtp_iota_i32(int32_t* dst, int32_t base, int32_t count, cudaStream_t stream) {
    dmtp::launch_dmtp_iota_i32(dst, base, count, stream);
}
void launch_dmtp_copy_taps_and_x_for_mtp(const __nv_bfloat16* src_taps, __nv_bfloat16* dst_taps, const __nv_bfloat16* src_dX, __nv_bfloat16* dst_x_all, int32_t n_commit, int32_t src_T, int32_t dst_T, int32_t n_taps, int32_t H, bool copy_all_x, cudaStream_t stream) {
    dmtp::launch_dmtp_copy_taps_and_x_for_mtp(src_taps, dst_taps, src_dX, dst_x_all, n_commit, src_T, dst_T, n_taps, H, copy_all_x, stream);
}
void launch_dmtp_copy_spec_ctx_and_h(const __nv_bfloat16* src_ctx_n, __nv_bfloat16* dst_ctx_n, const __nv_bfloat16* src_fc_hid, __nv_bfloat16* dst_mtp_h, int32_t n_commit, int32_t H, bool copy_all_h, cudaStream_t stream) {
    dmtp::launch_dmtp_copy_spec_ctx_and_h(src_ctx_n, dst_ctx_n, src_fc_hid, dst_mtp_h, n_commit, H, copy_all_h, stream);
}
void launch_dmtp_gather_tree_spec_ctx_and_h(const __nv_bfloat16* src_ctx_n, __nv_bfloat16* dst_ctx_n, const __nv_bfloat16* src_fc_hid, __nv_bfloat16* dst_mtp_h, const DmtpWinNodes16& win, int32_t n_commit, int32_t H, bool copy_all_h, cudaStream_t stream) {
    dmtp::launch_dmtp_gather_tree_spec_ctx_and_h(src_ctx_n, dst_ctx_n, src_fc_hid, dst_mtp_h, *reinterpret_cast<const dmtp::DmtpWinNodes16*>(&win), n_commit, H, copy_all_h, stream);
}
void launch_dmtp_gather_tree_taps(const __nv_bfloat16* src_taps, __nv_bfloat16* dst_taps, const DmtpWinNodes16& win, int32_t n_copy, int32_t src_T, int32_t dst_T, int32_t n_taps, int32_t H, cudaStream_t stream) {
    dmtp::launch_dmtp_gather_tree_taps(src_taps, dst_taps, *reinterpret_cast<const dmtp::DmtpWinNodes16*>(&win), n_copy, src_T, dst_T, n_taps, H, stream);
}
void launch_dmtp_gather_tree_x_for_mtp(const __nv_bfloat16* src_dX, __nv_bfloat16* dst_x_all, const DmtpWinNodes16& win, int32_t n_commit, int32_t H4, cudaStream_t stream) {
    dmtp::launch_dmtp_gather_tree_x_for_mtp(src_dX, dst_x_all, *reinterpret_cast<const dmtp::DmtpWinNodes16*>(&win), n_commit, H4, stream);
}

void launch_sample_radix_topk64(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    const int32_t* pos_ids, int32_t* out_tok,
    int T, int V, int top_k, float temperature, float top_p, float min_p, uint64_t seed,
    cudaStream_t stream, const int32_t* token_counts, const int32_t* batch_toks,
    float presence_penalty, float frequency_penalty, int apply_batch_pen, float repetition_penalty)
{
    kernels::launch_sample_radix_topk64(
        Logits, blk_val_scratch, blk_idx_scratch, pos_ids, out_tok,
        T, V, top_k, temperature, top_p, min_p, seed, stream,
        token_counts, batch_toks, presence_penalty, frequency_penalty, apply_batch_pen, repetition_penalty);
}

void launch_sample_top20_gumbel_248k(
    const float* Logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    const int32_t* pos_ids, int32_t* out_tok,
    int T, int V, int top_k, float temperature, float top_p, uint64_t seed,
    cudaStream_t stream, const int32_t* token_counts, const int32_t* batch_toks,
    float presence_penalty, float frequency_penalty, int apply_batch_pen, float min_p, float repetition_penalty)
{
    kernels::launch_sample_top20_gumbel_248k(
        Logits, blk_val_scratch, blk_idx_scratch, pos_ids, out_tok,
        T, V, top_k, temperature, top_p, seed, stream,
        token_counts, batch_toks, presence_penalty, frequency_penalty, apply_batch_pen, min_p, repetition_penalty);
}

DmtpTreePlan build_dmtp_tree_plan(
    int32_t anchor, const int32_t* drafts_7, const DmtpDraftDist* q_dists_7,
    const DmtpTreeExtras& extras, int k_spine, int max_tree_size, float min_uncert,
    int eff_rem, bool is_sampled, int vocab_size, int total_drafts)
{
    const auto p = optc::build_dmtp_tree_plan(
        anchor, drafts_7, reinterpret_cast<const dmtp::DmtpDraftDist*>(q_dists_7),
        *reinterpret_cast<const dmtp::DmtpTreeExtras*>(&extras),
        k_spine, max_tree_size, min_uncert, eff_rem, is_sampled, vocab_size, total_drafts);
    DmtpTreePlan out{};
    std::memcpy(&out, &p, sizeof(out));
    return out;
}

bool dmtp_exact_dedc_enabled() noexcept {
    return optc::dmtp_exact_dedc_enabled();
}

double dmtp_dedc_margin() noexcept {
    return optc::dmtp_dedc_margin();
}

int choose_dmtp_spec_width_dedc_calibrated(
    const int32_t* drafts, const DmtpDraftDist* dists, int eff_rem, bool is_sampled,
    int kmin, int total_drafts, double c0_us, double slope_us,
    const double* calibrated_probs, int n_calibrated, double margin_eps) noexcept
{
    const double eff_margin = (margin_eps >= 0.0) ? margin_eps : optc::dmtp_dedc_margin();
    return optc::choose_dmtp_spec_width_dedc_calibrated(
        drafts, reinterpret_cast<const dmtp::DmtpDraftDist*>(dists),
        eff_rem, is_sampled, kmin, total_drafts, c0_us, slope_us,
        calibrated_probs, n_calibrated, eff_margin);
}

int choose_dmtp_spec_width(
    const int32_t* drafts, const DmtpDraftDist* dists, int eff_rem, bool is_sampled,
    float tau, int kmin, float gamma, int total_drafts, int greedy_mode) noexcept
{
    return optc::choose_dmtp_spec_width(
        drafts, reinterpret_cast<const dmtp::DmtpDraftDist*>(dists),
        eff_rem, is_sampled, tau, kmin, gamma, total_drafts, greedy_mode);
}

TreeVerifyResult verify_dmtp_tree_sampled(
    const DmtpTreePlan& dtree, const TargetTopKDist* target_dists, SampledSpecRng& rng) noexcept
{
    return optc::verify_dmtp_tree_sampled(
        *reinterpret_cast<const optc::DmtpTreePlan*>(&dtree),
        reinterpret_cast<const kernels::TargetTopKDist*>(target_dists), rng);
}

TreeVerifyPlan fuse_supertree16_v3_and_solospec(
    int32_t anchor, const TreeVerifyPlan& v3_plan, const TreeVerifyPlan* ss_plan,
    const int32_t* ss_topk_ids, const float* ss_topk_lp, int ss_B_d, int ss_K, int committed,
    float alpha_v3_d1, float alpha_v3_d2, float alpha_v3_d3,
    int max_nodes, int max_depth, int32_t fallback_pad_tok)
{
    return optc::fuse_supertree16_v3_and_solospec(
        anchor, v3_plan, ss_plan, ss_topk_ids, ss_topk_lp, ss_B_d, ss_K, committed,
        alpha_v3_d1, alpha_v3_d2, alpha_v3_d3, max_nodes, max_depth, fallback_pad_tok);
}

FastChainVerifyResult verify_fast_chain_leviathan_top8(
    const TargetTopKDist* dists, const FastChainResult& chain, int K,
    const std::function<double()>& next_uniform_fn) noexcept
{
    const auto r = optc::verify_fast_chain_leviathan_top8(
        reinterpret_cast<const kernels::TargetTopKDist*>(dists),
        *reinterpret_cast<const optc::FastChainResult*>(&chain), K, next_uniform_fn);
    return FastChainVerifyResult{r.n_accept, r.bonus_token};
}

std::vector<int32_t> run_lossless_speculative_decode(
    EngineProxy& eng, int32_t first_tok, int last_prefill_T, int max_new_tokens, int k_draft,
    const std::function<std::vector<int32_t>(int32_t, int, int)>& propose_drafts,
    SpeculativeStats* out_stats, SessionSam* sam,
    int sam_min_match, int sam_max_ext, bool sam_prefix_first,
    int sam_prefix_min_match, int sam_prefix_k,
    std::function<bool(int32_t)> is_eos_fn,
    std::function<bool(const std::vector<int32_t>&)> early_stop_fn)
{
    return optc::run_lossless_speculative_decode(
        *eng.raw, first_tok, last_prefill_T, max_new_tokens, k_draft, propose_drafts,
        reinterpret_cast<optc::SpeculativeStats*>(out_stats), sam,
        sam_min_match, sam_max_ext, sam_prefix_first, sam_prefix_min_match, sam_prefix_k,
        std::move(is_eos_fn), std::move(early_stop_fn));
}

std::vector<int32_t> run_lossless_sam_decode(
    EngineProxy& eng, int32_t first_tok, int max_new_tokens, SessionSam& sam,
    int sam_k, int sam_min_match, SpeculativeStats* out_stats,
    std::function<bool(int32_t)> is_eos_fn,
    std::function<bool(const std::vector<int32_t>&)> early_stop_fn)
{
    return optc::run_lossless_sam_decode(
        *eng.raw, first_tok, max_new_tokens, sam, sam_k, sam_min_match,
        reinterpret_cast<optc::SpeculativeStats*>(out_stats),
        std::move(is_eos_fn), std::move(early_stop_fn));
}

void launch_extract_target_topk_probs_stage2(
    const float* blk_val, const int32_t* blk_idx, TargetTopKDist* out_dists,
    int T, int V, int K_top, float temperature, float top_p, float min_p, cudaStream_t stream)
{
    extract_target_topk_probs_stage2_kernel<<<T, 256, 0, stream>>>(
        blk_val, blk_idx, reinterpret_cast<kernels::TargetTopKDist*>(out_dists),
        V, K_top, temperature, top_p, min_p);
}

void launch_dmtp_spec_while_init(
    DmtpSpecWhileCtrlDevice* ctrl, SampleParamsDevice* d_sp,
    DmtpStepInPacked* d_step_in, const DmtpStepInPacked* d_step_in_mapped,
    DmtpSpecWhileCtrlDevice init_ctrl, SampleParamsDevice init_sp, cudaStream_t stream)
{
    dmtp_spec_while_init_kernel<<<1, 1, 0, stream>>>(
        ctrl, reinterpret_cast<kernels::SampleParamsDevice*>(d_sp),
        d_step_in, d_step_in_mapped, init_ctrl,
        *reinterpret_cast<const kernels::SampleParamsDevice*>(&init_sp));
}

cudaGraphExec_t build_dmtp_spec_while_graph(
    EngineProxy& eng_p, DmtpDrafterProxy& drafter_p, const DmtpSpecWhileGraphArgs& a,
    int T_while, bool is_sampled)
{
#if !defined(CUDART_VERSION) || (CUDART_VERSION < 12040)
    (void)eng_p; (void)drafter_p; (void)a; (void)T_while; (void)is_sampled;
    return nullptr;
#else
    OptcEngine& eng = *eng_p.raw;
    OptcDmtpDrafter& drafter = *drafter_p.raw;
    const bool has_host_ple = (eng.ple.enabled && eng.ple.embed_table == nullptr && eng.host_ple && eng.host_ple->is_loaded());

    eng.wait_pending_commit_on(eng.st_main);
    eng.wait_prefix_d2h_host();
    OPTC_CK(cudaStreamSynchronize(eng.st_main));

    const int block_override = (T_while == dmtp::kDmtpBlock && drafter.dmtp_block_size > dmtp::kDmtpBlock)
        ? dmtp::kDmtpBlock : 0;
    const int H = eng.rt.shape.hidden_size;
    const int32_t* target_out_ptr = eng.want_mapped_out(T_while) ? eng.d_out_mapped : eng.rt.scratch.out_tokens;
    const kernels::TargetTopKDist* target_dists_ptr = (eng.d_topk_dist_mapped != nullptr) ? eng.d_topk_dist_mapped : eng.d_topk_dist_fallback;
    const bool greedy_use_tc_argmax = (!is_sampled) && eng.can_use_lmhead_tc(T_while) && eng.use_w5b_lmhead_argmax_only;
    const int vec_max = std::max(T_while * (H >> 3), T_while * ((4 * H) >> 3));
    const int copy_blocks = (vec_max + 255) / 256;

    eng.ext_ple_ready_seq_mapped_ = has_host_ple ? &a.d_io->ple_ready_seq : nullptr;
    eng.ext_ple_target_seq_       = has_host_ple ? &a.d_ctrl->ple_target_seq : nullptr;

    cudaGraph_t root_g = nullptr;
    cudaGraphExec_t exec = nullptr;
    auto* k_dists_out = reinterpret_cast<dmtp::DmtpDraftDist*>(a.d_dists_out);
    auto* k_cfg_ptr   = reinterpret_cast<const dmtp::DmtpSamplingConfig*>(&a.d_step_in->cfg);

    if (cudaGraphCreate(&root_g, 0) == cudaSuccess) {
        cudaGraphConditionalHandle while_h = 0;
        cudaGraphConditionalHandle if_draft_h = 0;
        if (cudaGraphConditionalHandleCreate(&while_h, root_g, 1u, cudaGraphCondAssignDefault) == cudaSuccess &&
            cudaGraphConditionalHandleCreate(&if_draft_h, root_g, 0u, cudaGraphCondAssignDefault) == cudaSuccess) {
            const auto idx_handles  = eng.create_qsa_idx_cond_handles(root_g, T_while);
            const auto loop_handles = eng.create_loop_gate_cond_handles(root_g, T_while);
            std::vector<OptcEngine::PendingQsaIdxIfCapture> pending_ifs;
            std::vector<OptcEngine::PendingLoopGateIfCapture> pending_loop_ifs;

            cudaGraph_t cap_root = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(eng.st_main, root_g, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
            drafter.draft_step(
                a.d_pending_x_4H,
                &a.d_step_in->mtp_toks[0], &a.d_step_in->mtp_pos[0],
                &a.d_step_in->pos0, &a.d_step_in->valid_taps, &a.d_step_in->seq,
                k_cfg_ptr, a.d_drafts_out, k_dists_out, eng.st_main,
                a.d_prev_taps, drafter.dmtp_block_size, &a.d_step_in->valid_taps,
                a.d_pending_x_all, a.d_step_in->mtp_toks, a.d_step_in->mtp_pos, &a.d_step_in->valid_mtp,
                nullptr, block_override, false, false);
            if (T_while == 8) {
                dmtp_spec_while_prep_verify_kernel<8><<<1, 1, 0, eng.st_main>>>(
                    a.d_ctrl, a.d_drafts_out, eng.dTokIn_dec, eng.dPosIds_dec, a.d_io, has_host_ple ? 1 : 0);
            } else {
                dmtp_spec_while_prep_verify_kernel<16><<<1, 1, 0, eng.st_main>>>(
                    a.d_ctrl, a.d_drafts_out, eng.dTokIn_dec, eng.dPosIds_dec, a.d_io, has_host_ple ? 1 : 0);
            }

            cudaStreamCaptureStatus cap_st{};
            cudaGraph_t cap_graph = nullptr;
            const cudaGraphNode_t* deps = nullptr;
            const cudaGraphEdgeData* edge_data = nullptr;
            size_t num_deps = 0;
            OPTC_CK(cudaStreamGetCaptureInfo(eng.st_main, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
            cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
            cudaGraphNodeParams while_np{};
            std::memset(&while_np, 0, sizeof(while_np));
            while_np.type               = cudaGraphNodeTypeConditional;
            while_np.conditional.handle = while_h;
            while_np.conditional.type   = cudaGraphCondTypeWhile;
            while_np.conditional.size   = 1;
            cudaGraphNode_t while_node = nullptr;
            OPTC_CK(cudaGraphAddNode(&while_node, cap_graph, deps, edge_data, num_deps, &while_np));
            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
            OPTC_CK(cudaStreamUpdateCaptureDependencies(eng.st_main, &while_node, nullptr, 1, cudaStreamSetCaptureDependencies));
            cudaGraph_t body_g = while_np.conditional.phGraph_out[0];
            OPTC_CK(cudaStreamEndCapture(eng.st_main, &cap_root));

            cudaGraph_t if_draft_body_g = nullptr;
            cudaGraph_t cap_body = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(eng.st_main, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
            if (eng.loop_gate_enabled() && k_dists_out != nullptr) {
                eng.set_loop_gate_draft_p1_from_dists(
                    &k_dists_out[0].probs[0],
                    static_cast<int>(sizeof(dmtp::DmtpDraftDist) / sizeof(float)),
                    dmtp::kDmtpSelectorTopK, T_while - 1, T_while, eng.st_main);
            }
            eng.enqueue_forward_body(
                T_while, false, true, false,
                !greedy_use_tc_argmax, greedy_use_tc_argmax,
                false, is_sampled, -2,
                (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs,
                loop_handles.active ? &loop_handles : nullptr, &pending_loop_ifs);
            if (T_while == 8) {
                if (is_sampled) {
                    dmtp_spec_while_verify_epilogue_kernel<8, true><<<1, 1, 0, eng.st_main>>>(
                        a.d_ctrl, eng.dTokIn_dec, target_out_ptr, target_dists_ptr, k_dists_out,
                        a.d_step_in, a.d_io, while_h, if_draft_h);
                } else {
                    dmtp_spec_while_verify_epilogue_kernel<8, false><<<1, 1, 0, eng.st_main>>>(
                        a.d_ctrl, eng.dTokIn_dec, target_out_ptr, target_dists_ptr, k_dists_out,
                        a.d_step_in, a.d_io, while_h, if_draft_h);
                }
            } else {
                if (is_sampled) {
                    dmtp_spec_while_verify_epilogue_kernel<16, true><<<1, 1, 0, eng.st_main>>>(
                        a.d_ctrl, eng.dTokIn_dec, target_out_ptr, target_dists_ptr, k_dists_out,
                        a.d_step_in, a.d_io, while_h, if_draft_h);
                } else {
                    dmtp_spec_while_verify_epilogue_kernel<16, false><<<1, 1, 0, eng.st_main>>>(
                        a.d_ctrl, eng.dTokIn_dec, target_out_ptr, target_dists_ptr, k_dists_out,
                        a.d_step_in, a.d_io, while_h, if_draft_h);
                }
            }
            dmtp_spec_while_copy_taps_and_x_dev_n_kernel<<<dim3(copy_blocks, drafter.dmtp_n_taps + 1), 256, 0, eng.st_main>>>(
                eng.tap_buffer_device(), a.d_prev_taps,
                eng.last_layer_dX(), a.d_pending_x_all,
                &a.d_ctrl->n_commit, T_while, drafter.dmtp_block_size, drafter.dmtp_n_taps, H);

            OPTC_CK(cudaEventRecord(eng.ev_commit_fork, eng.st_main));
            OPTC_CK(cudaStreamWaitEvent(eng.st_commit, eng.ev_commit_fork, 0));
            eng.enqueue_commit_spec_state_prefix_dev_n(
                &a.d_ctrl->n_commit, &a.d_ctrl->commit_pos_end, &a.d_ctrl->commit_valid_len, T_while, eng.st_commit);
            OPTC_CK(cudaEventRecord(eng.ev_commit_done, eng.st_commit));

            OPTC_CK(cudaStreamGetCaptureInfo(eng.st_main, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
            saved_mode = cudaStreamCaptureModeRelaxed;
            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
            cudaGraphNodeParams if_np{};
            std::memset(&if_np, 0, sizeof(if_np));
            if_np.type               = cudaGraphNodeTypeConditional;
            if_np.conditional.handle = if_draft_h;
            if_np.conditional.type   = cudaGraphCondTypeIf;
            if_np.conditional.size   = 1;
            cudaGraphNode_t if_node = nullptr;
            OPTC_CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &if_np));
            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
            OPTC_CK(cudaStreamUpdateCaptureDependencies(eng.st_main, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));
            if_draft_body_g = if_np.conditional.phGraph_out[0];

            OPTC_CK(cudaStreamWaitEvent(eng.st_main, eng.ev_commit_done, 0));
            OPTC_CK(cudaStreamEndCapture(eng.st_main, &cap_body));

            eng.populate_pending_loop_gate_ifs(
                pending_loop_ifs, (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs);
            eng.populate_pending_qsa_idx_ifs(pending_ifs);
            if (if_draft_body_g != nullptr) {
                cudaGraph_t cap_if = nullptr;
                OPTC_CK(cudaStreamBeginCaptureToGraph(eng.st_main, if_draft_body_g, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
                drafter.draft_step(
                    a.d_pending_x_4H,
                    &a.d_step_in->mtp_toks[0], &a.d_step_in->mtp_pos[0],
                    &a.d_step_in->pos0, &a.d_step_in->valid_taps, &a.d_step_in->seq,
                    k_cfg_ptr, a.d_drafts_out, k_dists_out, eng.st_main,
                    a.d_prev_taps, drafter.dmtp_block_size, &a.d_step_in->valid_taps,
                    a.d_pending_x_all, a.d_step_in->mtp_toks, a.d_step_in->mtp_pos, &a.d_step_in->valid_mtp,
                    nullptr, block_override, false, false);
                if (T_while == 8) {
                    dmtp_spec_while_prep_verify_kernel<8><<<1, 1, 0, eng.st_main>>>(
                        a.d_ctrl, a.d_drafts_out, eng.dTokIn_dec, eng.dPosIds_dec, a.d_io, has_host_ple ? 1 : 0);
                } else {
                    dmtp_spec_while_prep_verify_kernel<16><<<1, 1, 0, eng.st_main>>>(
                        a.d_ctrl, a.d_drafts_out, eng.dTokIn_dec, eng.dPosIds_dec, a.d_io, has_host_ple ? 1 : 0);
                }
                OPTC_CK(cudaStreamEndCapture(eng.st_main, &cap_if));
            }

            if (cudaGraphInstantiate(&exec, root_g, nullptr, nullptr, 0) != cudaSuccess) {
                exec = nullptr;
            }
        }
        cudaGraphDestroy(root_g);
    }

    eng.ext_ple_ready_seq_mapped_ = nullptr;
    eng.ext_ple_target_seq_       = nullptr;
    OPTC_CK(cudaStreamSynchronize(eng.st_main));
    return exec;
#endif
}

// ============================================================================
// Track D1b: Wide `c=2..64` Graphed Continuous Batch-Spec Helpers (0 B Idle!)
// ============================================================================
int engine_batch_spec_max_T(const EngineProxy& eng) noexcept {
    return (eng.raw != nullptr) ? OptcEngine::kBatchSpecMaxT_ : 32;
}

size_t engine_estimate_batch_spec_scratch_bytes(const EngineProxy& eng, int need_T) noexcept {
    return (eng.raw != nullptr) ? eng.raw->estimate_batch_spec_scratch_bytes(need_T) : 0ULL;
}

void engine_destroy_batch_spec_graphs(EngineProxy& eng) noexcept {
    if (eng.raw != nullptr) eng.raw->destroy_batch_spec_graphs();
}

size_t dmtp_wide_batch_scratch_bytes(const DmtpDrafterProxy& d) noexcept {
    if (d.raw == nullptr) return 0ULL;
    std::lock_guard<std::mutex> lk(wide_dmtp_mu());
    const auto& mp = wide_dmtp_states();
    auto it = mp.find(d.raw);
    return (it != mp.end()) ? it->second.vram_bytes : 0ULL;
}

size_t dmtp_wide_batch_estimate_bytes(const DmtpDrafterProxy& d, int max_slots) noexcept {
    if (d.raw == nullptr || max_slots <= 8) return 0ULL;
    const int eff_slots = std::min(64, max_slots);
    const size_t anc_b = static_cast<size_t>(eff_slots) * static_cast<size_t>(4 * d.H) * sizeof(__nv_bfloat16) + 8ULL * sizeof(void*);
    const size_t cur_b = dmtp_wide_batch_scratch_bytes(d);
    return (anc_b > cur_b) ? (anc_b - cur_b) : 0ULL;
}

void dmtp_wide_batch_free(DmtpDrafterProxy& d) noexcept {
    wide_dmtp_free_for_raw(d.raw);
}

void dmtp_wide_destroy_graphs(DmtpDrafterProxy& d) noexcept {
    if (d.raw != nullptr) d.raw->destroy_batch_draft_graphs();
}

bool dmtp_wide_ingest_batched(
    DmtpDrafterProxy& d,
    const __nv_bfloat16* d_taps_5xTxH,
    const __nv_bfloat16* d_x_Tx4H,
    int32_t T_verify,
    const DmtpBatchKvSlabDesc& kv_slab,
    const DmtpBatchIngestSeq* seqs,
    int32_t n_seqs,
    cudaStream_t stream
) {
    if (d.raw == nullptr || n_seqs <= 0 || seqs == nullptr) return false;
    const auto& raw_slab = *reinterpret_cast<const dmtp::DmtpBatchKvSlabDesc*>(&kv_slab);
    const auto* raw_seqs = reinterpret_cast<const dmtp::DmtpBatchIngestSeq*>(seqs);

    bool need_wide_chunk = (n_seqs > dmtp::kDmtpBatchMaxSlots);
    int32_t tot_taps = 0;
    int32_t tot_mtp  = 0;
    for (int32_t i = 0; i < n_seqs; ++i) {
        if (seqs[i].kv_slot >= dmtp::kDmtpBatchMaxSlots) need_wide_chunk = true;
        tot_taps += std::max<int32_t>(0, seqs[i].n_commit);
        tot_mtp  += std::max<int32_t>(0, seqs[i].n_commit - 1);
    }
    if (tot_taps > dmtp::kDmtpBatchMaxDraftT || tot_mtp > dmtp::kDmtpBatchMaxDraftT) {
        need_wide_chunk = true;
    }

    // Whenever `kv_slab.max_slots > 8`, mirror ALL committed anchors into `d_anchor_x[global_kv_slot]` (1 MiB lazy)
    // so growing/shrinking concurrency across `c <= 8 <-> c >= 9` NEVER loses any slot's anchor!
    WideDmtpState* ws_ptr = nullptr;
    __nv_bfloat16* d_anchor_x_cur = nullptr;
    void** d_group_ptrs_cur = nullptr;
    int ws_max_slots = 0;
    if (kv_slab.max_slots > dmtp::kDmtpBatchMaxSlots || need_wide_chunk) {
        std::lock_guard<std::mutex> lk(wide_dmtp_mu());
        auto& st = wide_dmtp_states()[d.raw];
        if (st.ensure(std::max(kv_slab.max_slots, dmtp::kDmtpBatchMaxSlots), 4 * d.H, d.raw, stream)) {
            ws_ptr           = &st;
            d_anchor_x_cur   = st.d_anchor_x;
            d_group_ptrs_cur = st.d_group_slot_ptrs;
            ws_max_slots     = st.max_slots;
        }
    }

    if (ws_ptr != nullptr && d_x_Tx4H != nullptr) {
        WideDmtpAnchorPairs64 pairs{};
        int32_t n_anc = 0;
        for (int32_t i = 0; i < n_seqs && n_anc < 64; ++i) {
            if (seqs[i].kv_slot >= 0 && seqs[i].n_commit > 0) {
                pairs.src_row[n_anc]  = seqs[i].row_start + seqs[i].n_commit - 1;
                pairs.dst_slot[n_anc] = seqs[i].kv_slot;
                ++n_anc;
            }
        }
        if (n_anc > 0) {
            wide_dmtp_save_anchors_kernel<<<static_cast<unsigned>(n_anc), 256, 0, stream>>>(
                d_x_Tx4H, d_anchor_x_cur, pairs, n_anc, 4 * d.H, ws_max_slots);
        }
    }

    if (!need_wide_chunk) {
        d.raw->ingest_taps_and_mtp_batched(d_taps_5xTxH, d_x_Tx4H, T_verify, raw_slab, raw_seqs, n_seqs, stream);
        // Ensure pinned `batch_sc_.h_ing_meta` H2D DMA completes before returning so the next step
        // (e.g. wide-chunk growth or anchor restore) cannot overwrite `h_ing_meta` mid-transfer.
        OPTC_CK(cudaStreamSynchronize(stream));
        if (ws_ptr != nullptr && d_x_Tx4H != nullptr) {
            uint8_t clear_mask = 0;
            for (int32_t i = 0; i < n_seqs; ++i) {
                const int32_t s = seqs[i].kv_slot;
                if (s >= 0 && s < dmtp::kDmtpBatchMaxSlots && seqs[i].n_commit > 0) {
                    clear_mask |= static_cast<uint8_t>(1u << static_cast<unsigned>(s));
                }
            }
            if (clear_mask != 0u) {
                std::lock_guard<std::mutex> lk(wide_dmtp_mu());
                ws_ptr->dirty_anchor_mask &= static_cast<uint8_t>(~clear_mask);
            }
        }
        return true;
    }
    if (ws_ptr == nullptr) return false;

    dmtp::DmtpBatchKvSlabDesc local_slab = raw_slab;
    local_slab.d_slot_ptrs = d_group_ptrs_cur;
    local_slab.max_slots   = dmtp::kDmtpBatchMaxSlots;

    uint8_t dirty_added = 0;
    int32_t idx = 0;
    while (idx < n_seqs) {
        dmtp::DmtpBatchIngestSeq grp[dmtp::kDmtpBatchMaxSlots]{};
        WideDmtpGroupSlots8 gslots{};
        int32_t g_sz   = 0;
        int32_t g_taps = 0;
        while (idx < n_seqs && g_sz < dmtp::kDmtpBatchMaxSlots) {
            const int32_t nc = std::max<int32_t>(1, seqs[idx].n_commit);
            if (g_sz > 0 && g_taps + nc > dmtp::kDmtpBatchMaxDraftT) break;
            gslots.id[g_sz]   = seqs[idx].kv_slot;
            grp[g_sz]         = raw_seqs[idx];
            grp[g_sz].kv_slot = g_sz;
            g_taps += nc;
            ++g_sz;
            ++idx;
        }
        wide_dmtp_gather_slot_ptrs_kernel<<<1, 32, 0, stream>>>(
            raw_slab.d_slot_ptrs, d_group_ptrs_cur, gslots, g_sz, raw_slab.max_slots);
        d.raw->ingest_taps_and_mtp_batched(d_taps_5xTxH, d_x_Tx4H, T_verify, local_slab, grp, g_sz, stream);
        // Sync each wide chunk so `batch_sc_.h_ing_meta` pinned H2D DMA + `d_group_ptrs_cur` never race across
        // consecutive 8-slot groups (or into next round's `dmtp_wide_draft_batched` anchor load)!
        OPTC_CK(cudaStreamSynchronize(stream));
        if (g_sz > 0) {
            dirty_added |= static_cast<uint8_t>((1u << static_cast<unsigned>(g_sz)) - 1u);
        }
    }
    if (dirty_added != 0u) {
        std::lock_guard<std::mutex> lk(wide_dmtp_mu());
        ws_ptr->dirty_anchor_mask |= dirty_added;
    }
    return true;
}

bool dmtp_wide_draft_batched(
    DmtpDrafterProxy& d,
    const DmtpBatchKvSlabDesc& kv_slab,
    const DmtpBatchDraftSeq* seqs,
    int32_t n_seqs,
    int32_t* h_out_drafts_nx8,
    cudaStream_t stream
) {
    if (d.raw == nullptr || n_seqs <= 0 || seqs == nullptr || h_out_drafts_nx8 == nullptr) return false;
    const auto& raw_slab = *reinterpret_cast<const dmtp::DmtpBatchKvSlabDesc*>(&kv_slab);
    const auto* raw_seqs = reinterpret_cast<const dmtp::DmtpBatchDraftSeq*>(seqs);

    bool need_wide_chunk = (n_seqs > dmtp::kDmtpBatchMaxSlots);
    int32_t tot_dmtp_rows = 0;
    for (int32_t i = 0; i < n_seqs; ++i) {
        if (seqs[i].kv_slot >= dmtp::kDmtpBatchMaxSlots) need_wide_chunk = true;
        if (seqs[i].k_draft >= 2) tot_dmtp_rows += (seqs[i].k_draft + 1);
    }
    if (tot_dmtp_rows > dmtp::kDmtpBatchMaxDraftT) need_wide_chunk = true;

    WideDmtpState* ws_ptr = nullptr;
    __nv_bfloat16* d_anchor_x_cur = nullptr;
    void** d_group_ptrs_cur = nullptr;
    int ws_max_slots = 0;
    {
        std::lock_guard<std::mutex> lk(wide_dmtp_mu());
        auto& mp = wide_dmtp_states();
        auto it = mp.find(d.raw);
        if (it != mp.end() && it->second.d_anchor_x != nullptr && !need_wide_chunk) {
            ws_ptr           = &it->second;
            d_anchor_x_cur   = it->second.d_anchor_x;
            d_group_ptrs_cur = it->second.d_group_slot_ptrs;
            ws_max_slots     = it->second.max_slots;
        } else if (need_wide_chunk) {
            auto& st = mp[d.raw];
            if (st.ensure(std::max(kv_slab.max_slots, dmtp::kDmtpBatchMaxSlots), 4 * d.H, d.raw, stream)) {
                ws_ptr           = &st;
                d_anchor_x_cur   = st.d_anchor_x;
                d_group_ptrs_cur = st.d_group_slot_ptrs;
                ws_max_slots     = st.max_slots;
            }
        }
    }

    if (!need_wide_chunk) {
        if (ws_ptr != nullptr) {
            // Restore only dirty local slots from `d_anchor_x[kv_slot]` into `batch_sc_.d_slot_anchor_x[kv_slot]`
            // and clear ONLY those restored bits in `dirty_anchor_mask`!
            dmtp::DmtpBatchIngestSeq anc_seqs[dmtp::kDmtpBatchMaxSlots]{};
            int32_t n_restore = 0;
            uint8_t restore_mask = 0;
            {
                std::lock_guard<std::mutex> lk(wide_dmtp_mu());
                const uint8_t dm = ws_ptr->dirty_anchor_mask;
                if (dm != 0u) {
                    for (int32_t i = 0; i < n_seqs; ++i) {
                        const int32_t s = seqs[i].kv_slot;
                        if (s >= 0 && s < dmtp::kDmtpBatchMaxSlots) {
                            const uint8_t bit = static_cast<uint8_t>(1u << static_cast<unsigned>(s));
                            if ((dm & bit) != 0u && (restore_mask & bit) == 0u) {
                                anc_seqs[n_restore].kv_slot   = s;
                                anc_seqs[n_restore].row_start = s;
                                anc_seqs[n_restore].n_commit  = 1;
                                ++n_restore;
                                restore_mask |= bit;
                            }
                        }
                    }
                    ws_ptr->dirty_anchor_mask &= static_cast<uint8_t>(~restore_mask);
                }
            }
            if (n_restore > 0) {
                d.raw->ingest_taps_and_mtp_batched(
                    nullptr, d_anchor_x_cur, ws_max_slots, raw_slab, anc_seqs, n_restore, stream);
            }
        }
        d.raw->draft_step_batched(raw_slab, raw_seqs, n_seqs, h_out_drafts_nx8, stream);
        return true;
    }
    if (ws_ptr == nullptr) return false;

    dmtp::DmtpBatchKvSlabDesc local_slab = raw_slab;
    local_slab.d_slot_ptrs = d_group_ptrs_cur;
    local_slab.max_slots   = dmtp::kDmtpBatchMaxSlots;

    uint8_t dirty_added = 0;
    int32_t idx = 0;
    while (idx < n_seqs) {
        dmtp::DmtpBatchDraftSeq  grp[dmtp::kDmtpBatchMaxSlots]{};
        dmtp::DmtpBatchIngestSeq anc_seqs[dmtp::kDmtpBatchMaxSlots]{};
        WideDmtpGroupSlots8 gslots{};
        int32_t g_sz   = 0;
        int32_t g_rows = 0;
        const int32_t grp_beg = idx;
        while (idx < n_seqs && g_sz < dmtp::kDmtpBatchMaxSlots) {
            const int32_t b_len = (seqs[idx].k_draft >= 2) ? (seqs[idx].k_draft + 1) : 0;
            if (g_sz > 0 && g_rows + b_len > dmtp::kDmtpBatchMaxDraftT) break;
            gslots.id[g_sz]          = seqs[idx].kv_slot;
            grp[g_sz]                = raw_seqs[idx];
            grp[g_sz].kv_slot        = g_sz;
            anc_seqs[g_sz].kv_slot   = g_sz;
            anc_seqs[g_sz].row_start = seqs[idx].kv_slot;
            anc_seqs[g_sz].n_commit  = 1;
            g_rows += b_len;
            ++g_sz;
            ++idx;
        }
        // Gather fixed 8-slot pointers (100% cached DMTP draft graph hit rate across ALL groups!)
        wide_dmtp_gather_slot_ptrs_kernel<<<1, 32, 0, stream>>>(
            raw_slab.d_slot_ptrs, d_group_ptrs_cur, gslots, g_sz, raw_slab.max_slots);
        // Load group's `d_anchor_x[global_kv_slot]` -> `batch_sc_.d_slot_anchor_x[0..g_sz-1]` (1 kernel, zero KV touch!)
        d.raw->ingest_taps_and_mtp_batched(
            nullptr, d_anchor_x_cur, ws_max_slots, local_slab, anc_seqs, g_sz, stream);
        // Replay cached DMTP draft CUDA Graph for this group!
        d.raw->draft_step_batched(
            local_slab, grp, g_sz, h_out_drafts_nx8 + static_cast<size_t>(grp_beg) * 8, stream);
        if (g_sz > 0) {
            dirty_added |= static_cast<uint8_t>((1u << static_cast<unsigned>(g_sz)) - 1u);
        }
    }
    if (dirty_added != 0u) {
        std::lock_guard<std::mutex> lk(wide_dmtp_mu());
        ws_ptr->dirty_anchor_mask |= dirty_added;
    }
    return true;
}

} // namespace optc::q4

// Shared ODR-safe host wrappers for Blackwell FP8 dense GEMM & argmax/sampler kernels
// so sibling CUDA runner TUs (e.g. `inkling2_runner.cu`) reuse `qwen4_backend.cu.obj`
// without re-instantiating `optc::kernels::*` `__global__` symbols (`LNK2005`).
namespace optc::shared_fp8_sampler {

void fp8_e4m3_gemm_decode(
    const __nv_bfloat16* X, const uint8_t* W_fp8, const float* W_sc, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream)
{
    optc::kernels::launch_fp8_e4m3_gemm_decode(X, W_fp8, W_sc, Y, T, N, K, stream, nullptr, nullptr);
}

void fp8_e4m3_gemm_prefill(
    const __nv_bfloat16* X, const uint8_t* W_fp8, const float* W_sc, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream, uint8_t* x_fp8, float* x_sc, bool x_already_fp8)
{
    optc::kernels::launch_fp8_e4m3_gemm_prefill(X, W_fp8, W_sc, Y, T, N, K, stream, x_fp8, x_sc, x_already_fp8);
}

void argmax_248k(
    const float* logits, float* blk_val, int32_t* blk_idx, int32_t* out_tok,
    int T, int V, cudaStream_t stream)
{
    optc::kernels::launch_argmax_248k(logits, blk_val, blk_idx, out_tok, T, V, stream);
}

void verify_greedy_spec(
    const int32_t* target_argmax, const int32_t* verify_toks,
    int32_t* accept_toks, int32_t* n_accept, int B, cudaStream_t stream)
{
    optc::kernels::launch_verify_greedy_spec(target_argmax, verify_toks, accept_toks, n_accept, B, stream);
}

void sample_radix_topk64(
    const float* logits, float* blk_val, int32_t* blk_idx, const int32_t* pos_ids, int32_t* out_tok,
    int T, int V, int top_k, float temperature, float top_p, float min_p, uint64_t seed,
    cudaStream_t stream, const int32_t* token_counts,
    float presence_penalty, float frequency_penalty, float repetition_penalty)
{
    optc::kernels::launch_sample_radix_topk64(
        logits, blk_val, blk_idx, pos_ids, out_tok,
        T, V, top_k, temperature, top_p, min_p, seed, stream,
        token_counts, nullptr, presence_penalty, frequency_penalty, 0, repetition_penalty);
}

void increment_token_counts(int32_t* counts, const int32_t* tok, int n, int V, cudaStream_t stream) {
    optc::kernels::increment_token_counts_kernel<<<1, 1, 0, stream>>>(counts, tok, n, V);
}

} // namespace optc::shared_fp8_sampler
