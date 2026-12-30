// Dense-Hybrid NVFP4 GEMM, DFlash-2 & Sampler/Control Kernel TU
// (`src/runners/dense_hybrid_gemm_kernels.cu`, sm_120a, -rdc=false)
// Owns ONLY `nvfp4_dense_gemm.cuh` + `dflash2_drafter.cuh` + runner-local sampler/WHILE/M3 kernels
// (100% disjoint from `dense_hybrid_attn_kernels.cu` -> zero LNK2005!).

#include "dense_hybrid_launchers.hpp"
#include "dflash2_drafter.cuh"
#include "nvfp4_dense_gemm.cuh"

#include <type_traits>

namespace optc::dense_launch {

static_assert(kDFlash2HeadDim == kernels::kDFlash2HeadDim);
static_assert(kDFlash2MaxBlockSize == kernels::kDFlash2MaxBlockSize);
static_assert(kDFlash2MaxTopK == kernels::kDFlash2MaxTopK);
static_assert(kDFlash2MaxTopK32 == kernels::kDFlash2MaxTopK32);
static_assert(kDFlash2MaxLayers == kernels::kDFlash2MaxLayers);
static_assert(sizeof(DFlash2Nvfp4KvSliceBatchDesc) == sizeof(kernels::DFlash2Nvfp4KvSliceBatchDesc));
static_assert(sizeof(DFlash2CtxKvRingBatchDesc) == sizeof(kernels::DFlash2CtxKvRingBatchDesc));
static_assert(sizeof(DFlash2IngestTreeDesc) == sizeof(kernels::DFlash2IngestTreeDesc));
static_assert(sizeof(DFlash2TreePlanDevice) == sizeof(kernels::DFlash2TreePlanDevice));
static_assert(alignof(DFlash2TreePlanDevice) == alignof(kernels::DFlash2TreePlanDevice));

namespace {

namespace dense_sampler = ::optc::dense_launch;

__device__ __forceinline__ void store_release_sys_s32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile int32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ int32_t load_acquire_sys_s32(const int32_t* ptr) {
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

static __global__ __launch_bounds__(32, 1)
void dense_while_init_kernel(
    WhileControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice* __restrict__ d_sp,
    int32_t*            __restrict__ d_use_pen,
    int32_t*            __restrict__ d_tok_in,
    int32_t*            __restrict__ d_pos_ids,
    int32_t*            __restrict__ d_token_counts,
    SampleParamsDevice  sp_val,
    WhileControlDevice  ctrl_init,
    int32_t             first_tok,
    int32_t             first_pos
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *d_ctrl      = ctrl_init;
    *d_sp        = sp_val;
    if (d_use_pen != nullptr) *d_use_pen = ctrl_init.use_pen;
    d_tok_in[0]  = first_tok;
    d_pos_ids[0] = first_pos;
    if (ctrl_init.use_pen != 0 && d_token_counts != nullptr &&
        first_tok >= 0 && first_tok < ctrl_init.vocab_size) {
        d_token_counts[first_tok] += 1;
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
static __global__ __launch_bounds__(32, 1)
void dense_while_epilogue_kernel(
    const int32_t*             __restrict__ d_out_tok,
    int32_t*                   __restrict__ d_tok_in,
    int32_t*                   __restrict__ d_pos_ids,
    int32_t*                   __restrict__ d_token_counts,
    WhileControlDevice*        __restrict__ d_ctrl,
    int32_t*                   __restrict__ d_out_ring_mapped,
    const int32_t*             __restrict__ d_host_cancel_mapped,
    cudaGraphConditionalHandle while_handle
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int32_t  tok   = d_out_tok[0];
    const uint32_t step  = d_ctrl->steps_executed;
    const uint32_t nexts = step + 1u;
    const int32_t  V     = d_ctrl->vocab_size;
    bool is_eos = (tok < 0 || tok >= V);
    const int32_t n_eos = d_ctrl->num_eos;
    for (int i = 0; i < n_eos; ++i) {
        if (tok == d_ctrl->eos_ids[i]) {
            is_eos = true;
            break;
        }
    }
    const bool is_last  = (nexts >= d_ctrl->max_steps);
    const bool canceled = (d_host_cancel_mapped != nullptr) &&
                          (load_acquire_sys_s32(d_host_cancel_mapped) != 0);
    const bool keep     = (!is_eos && !is_last && !canceled);
    if (keep) {
        d_tok_in[0]  = tok;
        d_pos_ids[0] = d_pos_ids[0] + 1;
        if (d_ctrl->use_pen != 0 && d_token_counts != nullptr && tok >= 0 && tok < V) {
            d_token_counts[tok] += 1;
        }
    }
    d_ctrl->steps_executed = nexts;
    cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
    store_release_sys_s32(d_out_ring_mapped + step, tok);
}

// Wave M4-4b: Initialize multi-round Linear DFlash-2 Spec-WHILE chunk state on device
static __global__ __launch_bounds__(32, 1)
void dense_spec_while_init_kernel(
    SpecWhileControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice*     __restrict__ d_sp,
    int32_t*                __restrict__ d_use_pen,
    int32_t*                __restrict__ d_anchor_tok,
    int32_t*                __restrict__ d_anchor_pos,
    float*                  __restrict__ d_draft_temp,
    uint64_t*               __restrict__ d_draft_seed,
    int32_t*                __restrict__ d_pos_ids,
    int32_t*                __restrict__ d_token_counts,
    SampleParamsDevice      sp_val,
    SpecWhileControlDevice  ctrl_init,
    int32_t                 first_anchor,
    int32_t                 first_pos
) {
    if (blockIdx.x != 0) return;
    const int i = threadIdx.x;
    if (i < ctrl_init.B) {
        d_pos_ids[i] = first_pos + i;
    }
    if (i == 0) {
        *d_ctrl       = ctrl_init;
        *d_sp         = sp_val;
        if (d_use_pen != nullptr) *d_use_pen = ctrl_init.use_pen;
        *d_anchor_tok = first_anchor;
        *d_anchor_pos = first_pos;
        *d_draft_temp = sp_val.temperature;
        *d_draft_seed = sp_val.seed;
        if (ctrl_init.use_pen != 0 && d_token_counts != nullptr &&
            first_anchor >= 0 && first_anchor < ctrl_init.vocab_size) {
            d_token_counts[first_anchor] += 1;
        }
    }
}

// Wave M5: Initialize Tree-DFlash2 Spec-WHILE chunk state on device (0B spills, 0B stack!)
static __global__ __launch_bounds__(32, 1)
void dense_tree_spec_while_init_kernel(
    SpecWhileControlDevice* __restrict__ d_ctrl,
    SampleParamsDevice*     __restrict__ d_sp,
    int32_t*                __restrict__ d_use_pen,
    int32_t*                __restrict__ d_anchor_tok,
    int32_t*                __restrict__ d_anchor_pos,
    float*                  __restrict__ d_draft_temp,
    uint64_t*               __restrict__ d_draft_seed,
    float*                  __restrict__ d_tree_tau,
    int32_t*                __restrict__ d_token_counts,
    SampleParamsDevice      sp_val,
    SpecWhileControlDevice  ctrl_init,
    float                   draft_temp,
    uint64_t                draft_seed,
    float                   tree_tau
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *d_ctrl       = ctrl_init;
    *d_sp         = sp_val;
    if (d_use_pen != nullptr) *d_use_pen = ctrl_init.use_pen;
    *d_anchor_tok = ctrl_init.next_anchor_tok;
    *d_anchor_pos = ctrl_init.next_anchor_pos;
    *d_draft_temp = draft_temp;
    *d_draft_seed = draft_seed;
    if (d_tree_tau != nullptr) *d_tree_tau = tree_tau;
    if (ctrl_init.use_pen != 0 && d_token_counts != nullptr &&
        ctrl_init.next_anchor_tok >= 0 && ctrl_init.next_anchor_tok < ctrl_init.vocab_size) {
        d_token_counts[ctrl_init.next_anchor_tok] += 1;
    }
}

// Wave M4-4b Linear Accept (kept for OPTC_MUSE_TREE_MODE=0 A/B parity)
static __global__ __launch_bounds__(32, 1)
void dense_spec_while_accept_kernel(
    const int32_t*          __restrict__ d_draft_toks,
    const int32_t*          __restrict__ d_pred_toks,
    int32_t*                __restrict__ d_token_counts,
    SpecWhileControlDevice* __restrict__ d_ctrl
) {
    if (blockIdx.x != 0) return;
    const int i = threadIdx.x;
    const int B = d_ctrl->B;

    __shared__ alignas(16) int32_t sh_draft[kRunnerMaxSpecBlock];
    __shared__ alignas(16) int32_t sh_pred[kRunnerMaxSpecBlock];

    if (i < B) {
        sh_draft[i] = d_draft_toks[i];
        sh_pred[i]  = d_pred_toks[i];
    }
    __syncthreads();

    if (i == 0) {
        int acc = 0;
        while (acc < B - 1 && sh_pred[acc] == sh_draft[acc + 1]) {
            ++acc;
        }
        const int n_commit = acc + 1;
        d_ctrl->last_accepted = acc;
        d_ctrl->last_n_commit = n_commit;
        if (d_ctrl->use_pen != 0 && d_token_counts != nullptr && acc > 0) {
            const int V = d_ctrl->vocab_size;
            for (int j = 1; j <= acc; ++j) {
                const int32_t tok = sh_draft[j];
                if (tok >= 0 && tok < V) {
                    d_token_counts[tok] += 1;
                }
            }
        }
    }
}

// Wave M4-4b Linear Epilogue (kept for OPTC_MUSE_TREE_MODE=0 A/B parity)
static __global__ __launch_bounds__(32, 1)
void dense_spec_while_epilogue_kernel(
    const int32_t*             __restrict__ d_draft_toks,
    const int32_t*             __restrict__ d_pred_toks,
    int32_t*                   __restrict__ d_anchor_tok,
    int32_t*                   __restrict__ d_anchor_pos,
    int32_t*                   __restrict__ d_pos_ids,
    int32_t*                   __restrict__ d_token_counts,
    SpecWhileControlDevice*    __restrict__ d_ctrl,
    SpecWhileIoMapped*         __restrict__ d_io_mapped,
    cudaGraphConditionalHandle while_handle
) {
    if (blockIdx.x != 0) return;
    const int i = threadIdx.x;
    const int B = d_ctrl->B;
    const int n_commit = d_ctrl->last_n_commit;
    const uint32_t r   = d_ctrl->rounds_executed;

    __shared__ alignas(16) int32_t sh_draft[kRunnerMaxSpecBlock];
    __shared__ alignas(16) int32_t sh_pred[kRunnerMaxSpecBlock];
    __shared__ alignas(16) int32_t sh_keep;
    __shared__ alignas(16) int32_t sh_next_pos;

    if (i < n_commit) {
        sh_draft[i] = d_draft_toks[i];
        sh_pred[i]  = d_pred_toks[i];
        d_io_mapped->rounds[r].draft_tok[i] = sh_draft[i];
        d_io_mapped->rounds[r].pred_tok[i]  = sh_pred[i];
    }
    __syncthreads();

    if (i == 0) {
        const int32_t anchor_pos = *d_anchor_pos;
        const int32_t acc        = d_ctrl->last_accepted;
        const int32_t V          = d_ctrl->vocab_size;
        const int32_t rem_before = d_ctrl->max_emit_tokens - d_ctrl->emitted_tokens;
        const int32_t n_check    = (n_commit < rem_before) ? n_commit : ((rem_before > 0) ? rem_before : 0);

        bool hit_eos = false;
        const int32_t n_eos = d_ctrl->num_eos;
        for (int j = 0; j < n_check; ++j) {
            const int32_t tok = sh_pred[j];
            if (tok < 0 || tok >= V) {
                hit_eos = true;
                break;
            }
            for (int e = 0; e < n_eos; ++e) {
                if (tok == d_ctrl->eos_ids[e]) {
                    hit_eos = true;
                    break;
                }
            }
            if (hit_eos) break;
        }

        const int32_t next_pos      = anchor_pos + n_commit;
        const int32_t next_emitted  = d_ctrl->emitted_tokens + n_commit;
        const int32_t rem_after     = d_ctrl->max_emit_tokens - next_emitted;
        const uint32_t next_rounds  = r + 1u;
        const bool hit_max_rounds   = (next_rounds >= d_ctrl->max_rounds);
        const bool hit_max_tokens   = (rem_after < 2);
        const bool hit_ctx_limit    = (next_pos + B > d_ctrl->max_ctx) || (next_pos >= d_ctrl->max_ctx - 1);
        const bool canceled         = (load_acquire_sys_s32(&d_io_mapped->host_cancel) != 0);
        const bool keep             = (!hit_eos && !hit_max_rounds && !hit_max_tokens && !hit_ctx_limit && !canceled);
        const int32_t next_anchor   = sh_pred[acc];

        d_io_mapped->rounds[r].start_pos      = anchor_pos;
        d_io_mapped->rounds[r].accepted_draft = acc;
        d_io_mapped->rounds_executed          = next_rounds;
        d_io_mapped->next_anchor_tok          = next_anchor;
        d_io_mapped->next_anchor_pos          = next_pos;

        d_ctrl->rounds_executed = next_rounds;
        d_ctrl->emitted_tokens  = next_emitted;
        d_ctrl->hit_eos_or_stop = hit_eos ? 1 : 0;
        d_ctrl->next_anchor_tok = next_anchor;
        d_ctrl->next_anchor_pos = next_pos;

        if (keep) {
            *d_anchor_tok = next_anchor;
            *d_anchor_pos = next_pos;
            if (d_ctrl->use_pen != 0 && d_token_counts != nullptr && next_anchor >= 0 && next_anchor < V) {
                d_token_counts[next_anchor] += 1;
            }
        }
        sh_keep     = keep ? 1 : 0;
        sh_next_pos = next_pos;
        cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
    }
    __syncthreads();

    if (sh_keep != 0 && i < B) {
        d_pos_ids[i] = sh_next_pos + i;
    }
    __syncthreads();

    if (i == 0) {
        __threadfence_system();
        store_release_sys_s32(&d_io_mapped->rounds[r].n_commit_ready, n_commit);
    }
}

// Wave M5 1-Launch PDL Fused CSR Tree Verify + EOS/Emit/Ctx Clamp + Mapped Publish + Conditional Gate!
// Exact port of Wave N5 `nemo_tree_spec_while_verify_clamp_publish_kernel` (`0B` spills, `0B` stack!).
template <bool USE_WHILE_HANDLE, bool USE_IF_DRAFT_HANDLE = false>
static __global__ __launch_bounds__(32, 1)
void dense_tree_spec_while_verify_clamp_publish_kernel(
    const int32_t*                        __restrict__ d_out_tok,
    const kernels::DFlash2TreePlanDevice* __restrict__ d_plan,
    int32_t*                              __restrict__ d_win_path,
    int32_t*                              __restrict__ d_emit_tokens,
    int32_t*                              __restrict__ d_n_commit,
    int32_t*                              __restrict__ d_pre_anchor_pos,
    int32_t*                              __restrict__ d_anchor_tok,
    int32_t*                              __restrict__ d_anchor_pos,
    int32_t*                              __restrict__ d_token_counts,
    SpecWhileControlDevice*               __restrict__ d_ctrl,
    SpecWhileIoMapped*                    __restrict__ d_io_mapped,
    cudaGraphConditionalHandle                         while_handle,
    cudaGraphConditionalHandle                         if_draft_handle
) {
    kernels::dflash2_detail::pdl_wait();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int sz = kernels::nvfp4_t16_m2_detail::load_active_T(&d_plan->size, kTreeMaxNodes);

        // 1) CSR tree walk from root node 0
        int u = 0;
        int raw_nc = 0;
        for (int step = 0; step < kTreeMaxNodes; ++step) {
            d_win_path[raw_nc] = u;
            const int32_t sampled = d_out_tok[u];
            if (d_emit_tokens != nullptr) d_emit_tokens[raw_nc] = sampled;
            ++raw_nc;

            const int cbeg = __ldg(&d_plan->child_offsets[u]);
            const int cend = __ldg(&d_plan->child_offsets[u + 1]);
            int next_u = -1;
            for (int ci = cbeg; ci < cend; ++ci) {
                const int c = __ldg(&d_plan->children[ci]);
                if (c > u && c < sz && __ldg(&d_plan->token_ids[c]) == sampled) {
                    next_u = c;
                    break;
                }
            }
            if (next_u < 0) break;
            u = next_u;
        }

        const uint32_t r         = d_ctrl->rounds_executed;
        const int32_t  B         = d_ctrl->B;
        const int32_t  V         = d_ctrl->vocab_size;
        const int32_t  start_pos = *d_anchor_pos;
        if (d_pre_anchor_pos != nullptr) *d_pre_anchor_pos = start_pos;

        const int32_t rem_emit = d_ctrl->max_emit_tokens - d_ctrl->emitted_tokens;
        const int32_t rem_ctx  = d_ctrl->max_ctx - start_pos - 1;
        int32_t max_take = raw_nc;
        if (rem_emit < max_take) max_take = rem_emit;
        if (rem_ctx  < max_take) max_take = rem_ctx;
        if (max_take < 1) max_take = 1;

        int32_t n_commit = max_take;
        bool hit_eos = false;
        for (int k = 0; k < max_take; ++k) {
            const int32_t pt = d_emit_tokens[k];
            bool is_eos = (pt < 0 || pt >= V);
            for (int e = 0; e < d_ctrl->num_eos; ++e) {
                if (d_ctrl->eos_ids[e] == pt) is_eos = true;
            }
            if (is_eos) {
                n_commit = k + 1;
                hit_eos = true;
                break;
            }
        }

        const int32_t accepted  = n_commit - 1;
        const int32_t bonus_tok = d_emit_tokens[accepted];
        const int32_t next_pos  = start_pos + n_commit;

        *d_n_commit   = n_commit;
        *d_anchor_tok = bonus_tok;
        *d_anchor_pos = next_pos;

        if (d_ctrl->use_pen != 0 && d_token_counts != nullptr) {
            for (int i = 0; i < n_commit; ++i) {
                const int32_t tk = d_emit_tokens[i];
                if (tk >= 0 && tk < V) d_token_counts[tk] += 1;
            }
        }

        const uint32_t next_r = r + 1u;
        d_ctrl->last_accepted   = accepted;
        d_ctrl->last_n_commit   = n_commit;
        d_ctrl->emitted_tokens += n_commit;
        d_ctrl->next_anchor_tok = bonus_tok;
        d_ctrl->next_anchor_pos = next_pos;
        d_ctrl->rounds_executed = next_r;
        if (hit_eos) d_ctrl->hit_eos_or_stop = 1;

        if (d_io_mapped != nullptr && r < kSpecWhileMaxRounds) {
            SpecWhileRoundRecord& rec = d_io_mapped->rounds[r];
            for (int k = 0; k < n_commit; ++k) {
                const int32_t node = d_win_path[k];
                rec.draft_tok[k] = __ldg(&d_plan->token_ids[node]);
                rec.pred_tok[k]  = d_emit_tokens[k];
            }
            rec.start_pos                = start_pos;
            rec.accepted_draft           = accepted;
            d_io_mapped->rounds_executed = next_r;
            d_io_mapped->next_anchor_tok = bonus_tok;
            d_io_mapped->next_anchor_pos = next_pos;
            __threadfence_system();
            store_release_sys_s32(&rec.n_commit_ready, n_commit);
        }

        if constexpr (USE_WHILE_HANDLE || USE_IF_DRAFT_HANDLE) {
            const int32_t rem_after = d_ctrl->max_emit_tokens - d_ctrl->emitted_tokens;
            const int32_t cancel = (d_io_mapped != nullptr) ? load_acquire_sys_s32(&d_io_mapped->host_cancel) : 0;
            const bool keep = !hit_eos && (cancel == 0) &&
                              (next_r < d_ctrl->max_rounds) &&
                              (rem_after >= 2) &&
                              (next_pos + B <= d_ctrl->max_ctx) &&
                              (next_pos < d_ctrl->max_ctx - 1);
            if constexpr (USE_WHILE_HANDLE) {
                cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
            }
            if constexpr (USE_IF_DRAFT_HANDLE) {
                cudaGraphSetConditional(if_draft_handle, keep ? 1u : 0u);
            }
        }
    }
    kernels::dflash2_detail::pdl_trigger();
}
#endif

static __global__ __launch_bounds__(32, 1)
void dense_stage_t1_inputs_kernel(
    const MappedIoBlock* __restrict__ io,
    int32_t*             __restrict__ d_tok_in,
    int32_t*             __restrict__ d_pos_ids,
    SampleParamsDevice*  __restrict__ d_sp,
    int32_t*             __restrict__ d_use_pen,
    int32_t*             __restrict__ d_token_counts,
    int V
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int32_t tok = io->tok_in[0];
    d_tok_in[0]  = tok;
    d_pos_ids[0] = io->pos_ids[0];
    *d_sp        = io->sample_params;
    if (d_use_pen != nullptr) *d_use_pen = io->use_pen;
    if (io->use_pen != 0 && d_token_counts != nullptr && tok >= 0 && tok < V) {
        d_token_counts[tok] += 1;
    }
}

static __global__ __launch_bounds__(32, 1)
void dense_stage_spec_inputs_kernel(
    const MappedIoBlock* __restrict__ io,
    int32_t*             __restrict__ d_anchor_tok,
    int32_t*             __restrict__ d_anchor_pos,
    float*               __restrict__ d_draft_temp,
    uint64_t*            __restrict__ d_draft_seed,
    int32_t*             __restrict__ d_pos_ids,
    SampleParamsDevice*  __restrict__ d_sp,
    int32_t*             __restrict__ d_use_pen,
    int32_t*             __restrict__ d_token_counts,
    int B, int V
) {
    if (blockIdx.x != 0) return;
    const int i = threadIdx.x;
    if (i < B) {
        d_pos_ids[i] = io->pos_ids[i];
    }
    if (i == 0) {
        const int32_t anchor = io->anchor_tok;
        *d_anchor_tok = anchor;
        *d_anchor_pos = io->anchor_pos;
        *d_draft_temp = io->draft_temperature;
        *d_draft_seed = io->draft_seed;
        *d_sp         = io->sample_params;
        if (d_use_pen != nullptr) *d_use_pen = io->use_pen;
        if (io->use_pen != 0 && d_token_counts != nullptr && anchor >= 0 && anchor < V) {
            d_token_counts[anchor] += 1;
        }
    }
}

static __global__ __launch_bounds__(32, 1)
void dense_copy_i32_vec_kernel(
    const int32_t* __restrict__ src,
    int32_t*       __restrict__ dst,
    int n
) {
    const int i = threadIdx.x;
    if (blockIdx.x == 0 && i < n) {
        dst[i] = src[i];
    }
}

static __global__ __launch_bounds__(32, 1)
void dense_publish_spec_out_kernel(
    const int32_t* __restrict__ d_draft_toks,
    const int32_t* __restrict__ d_pred_toks,
    MappedIoBlock* __restrict__ io,
    int B
) {
    if (blockIdx.x != 0) return;
    const int i = threadIdx.x;
    if (i < B) {
        io->draft_tok[i] = d_draft_toks[i];
    }
    __syncthreads();
    if (i == 0) {
        __threadfence_system();
    }
    __syncthreads();
    if (i < B) {
        store_release_sys_s32(&io->out_tok[i], d_pred_toks[i]);
    }
}

static __global__ __launch_bounds__(32, 1)
void dense_increment_token_counts_kernel(
    int32_t* __restrict__ counts,
    const int32_t* __restrict__ toks,
    int n,
    int V
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 0; i < n; ++i) {
        const int32_t id = toks[i];
        if (id >= 0 && id < V) counts[id] += 1;
    }
}

__device__ __forceinline__ float philox4x32_10_u01(uint64_t seed, uint32_t pos, uint32_t salt) {
    uint32_t c0 = pos;
    uint32_t c1 = salt;
    uint32_t c2 = 0x9E3779B9u;
    uint32_t c3 = 0xBB67AE85u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    const float u = static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

__device__ __forceinline__ float penalized_logit(
    float v, int32_t id,
    const int32_t* __restrict__ token_counts,
    const int32_t* __restrict__ sh_intra, int n_intra,
    int32_t use_pen, float pres_pen, float freq_pen, float rep_pen = 1.0f
) {
    if (use_pen != 0 && token_counts != nullptr) {
        int32_t c = token_counts[id];
        for (int u = 0; u < n_intra; ++u) {
            if (sh_intra[u] == id) c += 1;
        }
        if (c > 0) {
            if (rep_pen > 0.0f && rep_pen != 1.0f) {
                v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
            }
            v -= pres_pen + freq_pen * static_cast<float>(c);
        }
    }
    return v;
}

__device__ __forceinline__ uint32_t samp_f32_to_sortable(float v) {
    v += 0.0f; // canonicalize -0.0f -> +0.0f so sortable key matches float == tie-breaking
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Warp-accelerated 256-element descending bitonic sort on shared arrays (key desc, idx asc tie-break).
// Only 9 __syncthreads() across the entire 256-element sort (0B spills, 0B stack)!
__device__ __forceinline__ void samp_bitonic_sort_256_desc(
    uint32_t* sh_k, float* sh_v, int32_t* sh_i, int tid
) {
    uint32_t my_k = sh_k[tid];
    float    my_v = sh_v[tid];
    int32_t  my_i = sh_i[tid];

    auto warp_bitonic = [&](int size, int start_step) {
        const bool dir_desc = ((tid & size) == 0);
        #pragma unroll
        for (int step = 16; step >= 1; step >>= 1) {
            if (step <= start_step) {
                const uint32_t pk = __shfl_xor_sync(0xffffffffu, my_k, step);
                const float    pv = __shfl_xor_sync(0xffffffffu, my_v, step);
                const int32_t  pi = __shfl_xor_sync(0xffffffffu, my_i, step);
                const int partner = tid ^ step;
                const bool keep_better = (tid < partner) ? dir_desc : !dir_desc;
                const bool my_better   = (my_k > pk) || (my_k == pk && my_i < pi);
                if (my_better != keep_better) {
                    my_k = pk;
                    my_v = pv;
                    my_i = pi;
                }
            }
        }
    };

    warp_bitonic(2,  1);
    warp_bitonic(4,  2);
    warp_bitonic(8,  4);
    warp_bitonic(16, 8);
    warp_bitonic(32, 16);

    #pragma unroll
    for (int stage = 0; stage < 3; ++stage) {
        const int size = 64 << stage;
        const bool dir_desc = ((tid & size) == 0);
        sh_k[tid] = my_k;
        sh_v[tid] = my_v;
        sh_i[tid] = my_i;
        __syncthreads();
        for (int step = size >> 1; step >= 32; step >>= 1) {
            const int partner = tid ^ step;
            if (partner > tid) {
                const uint32_t ka = sh_k[tid], kb = sh_k[partner];
                const int32_t  ia = sh_i[tid], ib = sh_i[partner];
                const bool a_gt_b = (ka > kb) || (ka == kb && ia < ib);
                if (dir_desc ? (!a_gt_b) : a_gt_b) {
                    const float va = sh_v[tid], vb = sh_v[partner];
                    sh_k[tid] = kb; sh_k[partner] = ka;
                    sh_v[tid] = vb; sh_v[partner] = va;
                    sh_i[tid] = ib; sh_i[partner] = ia;
                }
            }
            __syncthreads();
        }
        my_k = sh_k[tid];
        my_v = sh_v[tid];
        my_i = sh_i[tid];
        warp_bitonic(size, 16);
    }

    sh_k[tid] = my_k;
    sh_v[tid] = my_v;
    sh_i[tid] = my_i;
    __syncthreads();
}

// Find exact cutoff bin in reverse over 2048-bin SMEM histogram where count(bin > cut) < target <= count(bin >= cut).
__device__ __forceinline__ void samp_find_hist_cutoff(
    const uint32_t* sh_hist, uint32_t* sh_warp_sum,
    uint32_t& sh_cut_bin, uint32_t& sh_gt_cnt, uint32_t& sh_eq_cnt,
    int n_bins, int target, int tid
) {
    const int wp = tid >> 5;
    const int ln = tid & 31;
    const int bins_per_warp = n_bins >> 3;
    const int w_hi = n_bins - 1 - wp * bins_per_warp;
    const int w_lo = w_hi - bins_per_warp + 1;

    uint32_t s = 0u;
    for (int b = w_lo + ln; b <= w_hi; b += 32) s += sh_hist[b];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (ln == 0) sh_warp_sum[wp] = s;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int hit_w = 7;
        for (int w = 0; w < 8; ++w) {
            if (acc + sh_warp_sum[w] >= static_cast<uint32_t>(target)) {
                hit_w = w;
                break;
            }
            acc += sh_warp_sum[w];
        }
        const int hi = n_bins - 1 - hit_w * bins_per_warp;
        const int lo = hi - bins_per_warp + 1;
        uint32_t cut = static_cast<uint32_t>(lo);
        uint32_t eq  = 0u;
        for (int b = hi; b >= lo; --b) {
            const uint32_t c = sh_hist[b];
            if (acc + c >= static_cast<uint32_t>(target)) {
                cut = static_cast<uint32_t>(b);
                eq  = c;
                break;
            }
            acc += c;
        }
        sh_cut_bin = cut;
        sh_gt_cnt  = acc;
        sh_eq_cnt  = eq;
    }
    __syncthreads();
}

template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256, 4)
void dense_argmax_stage1_kernel(
    const float*              __restrict__ logits,     // [T, V]
    const int32_t*            __restrict__ counts,     // optional [V]
    const SampleParamsDevice* __restrict__ d_sp,
    const int32_t*            __restrict__ d_use_pen,
    const int32_t*            __restrict__ batch_toks, // optional [T]
    int32_t                                apply_batch_pen,
    float*                    __restrict__ blk_val,    // [T, 256]
    int32_t*                  __restrict__ blk_idx,    // [T, 256]
    int V,
    int T_cap = 0,
    const int32_t*            __restrict__ d_active_T = nullptr
) {
    kernels::dflash2_detail::pdl_wait();
    const int t   = static_cast<int>(blockIdx.y);
    if constexpr (HAS_ACTIVE_T) {
        if (t >= kernels::nvfp4_t16_m2_detail::load_active_T(d_active_T, T_cap)) {
            kernels::dflash2_detail::pdl_trigger();
            return;
        }
    }
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    const float pres_pen = (d_sp != nullptr) ? d_sp->presence_penalty : 0.0f;
    const float freq_pen = (d_sp != nullptr) ? d_sp->frequency_penalty : 0.0f;
    const float rep_pen  = (d_sp != nullptr) ? d_sp->repetition_penalty : 1.0f;
    const bool  has_rep  = (rep_pen > 0.0f && rep_pen != 1.0f);
    const int32_t use_pen = (counts != nullptr) &&
                            ((d_use_pen != nullptr) ? (*d_use_pen != 0) : (pres_pen != 0.0f || freq_pen != 0.0f || has_rep))
                            ? 1 : 0;

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_intra[kRunnerMaxSpecBlock];

    const int n_intra = (use_pen != 0 && apply_batch_pen != 0 && batch_toks != nullptr && t > 0)
        ? ((t < kRunnerMaxSpecBlock) ? t : kRunnerMaxSpecBlock) : 0;
    if (tid < n_intra) sh_intra[tid] = batch_toks[tid + 1];
    if (n_intra > 0) __syncthreads();

    const float* row = logits + static_cast<size_t>(t) * V;
    float bv = -1e30f;
    int32_t bi = 0x7fffffff;

    const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    if (vec4_ok) {
        const int v4 = V >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        auto check_one = [&](float v, int32_t idx) {
            if (!isfinite(v)) v = -1e30f;
            else v = penalized_logit(v, idx, counts, sh_intra, n_intra, use_pen, pres_pen, freq_pen, rep_pen);
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        };
        for (int i4 = b * 256 + tid; i4 < v4; i4 += kStage1Blocks * 256) {
            const float4 f = row4[i4];
            const int32_t base = i4 << 2;
            check_one(f.x, base + 0);
            check_one(f.y, base + 1);
            check_one(f.z, base + 2);
            check_one(f.w, base + 3);
        }
    } else {
        for (int i = b * 256 + tid; i < V; i += kStage1Blocks * 256) {
            float v = row[i];
            if (!isfinite(v)) v = -1e30f;
            else v = penalized_logit(v, i, counts, sh_intra, n_intra, use_pen, pres_pen, freq_pen, rep_pen);
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    if (ln == 0) { sh_v[wp] = bv; sh_i[wp] = bi; }
    __syncthreads();

    if (tid < 32) {
        float vv = (tid < 8) ? sh_v[tid] : -1e30f;
        int32_t ii = (tid < 8) ? sh_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, vv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (tid == 0) {
            blk_val[static_cast<size_t>(t) * kStage1Blocks + b] = vv;
            blk_idx[static_cast<size_t>(t) * kStage1Blocks + b] = (ii == 0x7fffffff) ? 0 : ii;
        }
    }
    kernels::dflash2_detail::pdl_trigger();
}

template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256, 4)
void dense_argmax_stage2_kernel(
    const float*   __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    int32_t*       __restrict__ out_tok,
    int32_t*       __restrict__ out_tok_mapped,
    int T_cap = 0,
    const int32_t* __restrict__ d_active_T = nullptr
) {
    kernels::dflash2_detail::pdl_wait();
    const int t   = static_cast<int>(blockIdx.x);
    if constexpr (HAS_ACTIVE_T) {
        if (t >= kernels::nvfp4_t16_m2_detail::load_active_T(d_active_T, T_cap)) {
            kernels::dflash2_detail::pdl_trigger();
            return;
        }
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    float bv = blk_val[static_cast<size_t>(t) * kStage1Blocks + tid];
    int32_t bi = blk_idx[static_cast<size_t>(t) * kStage1Blocks + tid];

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (ln == 0) { sh_v[wp] = bv; sh_i[wp] = bi; }
    __syncthreads();

    if (tid < 32) {
        float vv = (tid < 8) ? sh_v[tid] : -1e30f;
        int32_t ii = (tid < 8) ? sh_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, vv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (tid == 0) {
            const int32_t tok = (ii == 0x7fffffff) ? 0 : ii;
            if (out_tok != nullptr) out_tok[t] = tok;
            if (out_tok_mapped != nullptr) store_release_sys_s32(out_tok_mapped + t, tok);
        }
    }
    kernels::dflash2_detail::pdl_trigger();
}

// Wave M5 Vectorized `float4` + 11-bit SMEM Radix + 256-Elem Warp-Bitonic Top-K Sampler (0B spills, 0B stack!)
template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256, 2)
void dense_sample_topk_stage1_kernel(
    const float*              __restrict__ logits,
    const int32_t*            __restrict__ counts,
    const SampleParamsDevice* __restrict__ d_sp,
    const int32_t*            __restrict__ d_use_pen,
    const int32_t*            __restrict__ batch_toks,
    int32_t                                apply_batch_pen,
    float*                    __restrict__ blk_val,    // [T, kTopkStage1Blocks, kMaxTopK]
    int32_t*                  __restrict__ blk_idx,    // [T, kTopkStage1Blocks, kMaxTopK]
    int V,
    int T_cap = 0,
    const int32_t*            __restrict__ d_active_T = nullptr
) {
    kernels::dflash2_detail::pdl_wait();
    const int t   = static_cast<int>(blockIdx.y);
    if constexpr (HAS_ACTIVE_T) {
        if (t >= kernels::nvfp4_t16_m2_detail::load_active_T(d_active_T, T_cap)) {
            kernels::dflash2_detail::pdl_trigger();
            return;
        }
    }
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    const SampleParamsDevice sp = *d_sp;
    const int K = (sp.temperature <= 0.0f) ? 1 : max(1, min(sp.top_k, kMaxTopK));
    const bool has_rep = (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f);
    const int32_t use_pen = (counts != nullptr) &&
                            ((d_use_pen != nullptr)
                                 ? (*d_use_pen != 0)
                                 : (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f || has_rep))
                            ? 1 : 0;

    const float* row = logits + static_cast<size_t>(t) * V;
    const size_t out_base = (static_cast<size_t>(t) * kTopkStage1Blocks + b) * kMaxTopK;

    const int chunk = (((V + kTopkStage1Blocks - 1) / kTopkStage1Blocks) + 3) & ~3;
    const int s_beg = b * chunk;
    const int s_end = min(V, s_beg + chunk);
    const int s_len = max(0, s_end - s_beg);

    if (s_len == 0) {
        if (tid < K) {
            blk_val[out_base + tid] = -1e30f;
            blk_idx[out_base + tid] = 0x7fffffff;
        }
        kernels::dflash2_detail::pdl_trigger();
        return;
    }

    __shared__ uint32_t sh_hist[2048];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ int32_t  sh_intra[kRunnerMaxSpecBlock];
    __shared__ int32_t  sh_cand_cnt;
    __shared__ uint32_t sh_cut_bin;
    __shared__ uint32_t sh_gt_cnt;
    __shared__ uint32_t sh_eq_cnt;

    const int n_intra = (use_pen != 0 && apply_batch_pen != 0 && batch_toks != nullptr && t > 0)
        ? ((t < kRunnerMaxSpecBlock) ? t : kRunnerMaxSpecBlock) : 0;
    if (tid < n_intra) sh_intra[tid] = batch_toks[tid + 1];
    if (n_intra > 0) __syncthreads();

    auto clean_val = [&](float v, int32_t idx) -> float {
        if (!isfinite(v)) return -1e30f;
        v = penalized_logit(v, idx, counts, sh_intra, n_intra, use_pen, sp.presence_penalty, sp.frequency_penalty, sp.repetition_penalty);
        return (v < -1e30f) ? -1e30f : v;
    };

    const bool vec4_ok = ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int  eff_k   = min(K, s_len);

    if (chunk <= 4096) {
        float4 fv0 = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        float4 fv1 = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        float4 fv2 = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        float4 fv3 = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        const int32_t i0 = s_beg + (tid << 2);
        const int32_t i1 = i0 + 1024;
        const int32_t i2 = i0 + 2048;
        const int32_t i3 = i0 + 3072;

        auto load4 = [&](int32_t base_i) -> float4 {
            if (base_i >= s_end) return make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
            float4 f;
            if (vec4_ok && base_i + 4 <= s_end) {
                f = *reinterpret_cast<const float4*>(row + base_i);
            } else {
                f.x = (base_i + 0 < s_end) ? row[base_i + 0] : -1e30f;
                f.y = (base_i + 1 < s_end) ? row[base_i + 1] : -1e30f;
                f.z = (base_i + 2 < s_end) ? row[base_i + 2] : -1e30f;
                f.w = (base_i + 3 < s_end) ? row[base_i + 3] : -1e30f;
            }
            if (base_i + 0 < s_end) f.x = clean_val(f.x, base_i + 0);
            if (base_i + 1 < s_end) f.y = clean_val(f.y, base_i + 1);
            if (base_i + 2 < s_end) f.z = clean_val(f.z, base_i + 2);
            if (base_i + 3 < s_end) f.w = clean_val(f.w, base_i + 3);
            return f;
        };

        fv0 = load4(i0);
        fv1 = load4(i1);
        fv2 = load4(i2);
        fv3 = load4(i3);

        if (K == 1) {
            float bv = -1e30f;
            int32_t bi = 0x7fffffff;
            auto upd4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end && (f.x > bv || (f.x == bv && base_i + 0 < bi))) { bv = f.x; bi = base_i + 0; }
                if (base_i + 1 < s_end && (f.y > bv || (f.y == bv && base_i + 1 < bi))) { bv = f.y; bi = base_i + 1; }
                if (base_i + 2 < s_end && (f.z > bv || (f.z == bv && base_i + 2 < bi))) { bv = f.z; bi = base_i + 2; }
                if (base_i + 3 < s_end && (f.w > bv || (f.w == bv && base_i + 3 < bi))) { bv = f.w; bi = base_i + 3; }
            };
            upd4(fv0, i0); upd4(fv1, i1); upd4(fv2, i2); upd4(fv3, i3);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
            __syncthreads();
            if (tid < 32) {
                float vv = (tid < 8) ? sh_cand_v[tid] : -1e30f;
                int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, vv, o);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                    if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
                }
                if (tid == 0) {
                    blk_val[out_base] = vv;
                    blk_idx[out_base] = (ii == 0x7fffffff) ? 0 : ii;
                }
            }
            kernels::dflash2_detail::pdl_trigger();
            return;
        }

        for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
        if (tid == 0) sh_cand_cnt = 0;
        __syncthreads();

        auto hist_one = [&](float v, int32_t idx) {
            if (idx < s_end) atomicAdd(&sh_hist[samp_f32_to_sortable(v) >> 21], 1u);
        };
        auto hist4 = [&](float4 f, int32_t base_i) {
            hist_one(f.x, base_i + 0); hist_one(f.y, base_i + 1);
            hist_one(f.z, base_i + 2); hist_one(f.w, base_i + 3);
        };
        hist4(fv0, i0); hist4(fv1, i1); hist4(fv2, i2); hist4(fv3, i3);
        __syncthreads();

        samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, eff_k, tid);
        const uint32_t cut1 = sh_cut_bin;
        const uint32_t tot1 = sh_gt_cnt + sh_eq_cnt;

        auto push_cand = [&](float v, int32_t idx, uint32_t key) {
            const int pos = atomicAdd(&sh_cand_cnt, 1);
            if (pos < 256) {
                sh_cand_k[pos] = key;
                sh_cand_v[pos] = v;
                sh_cand_i[pos] = idx;
            }
        };

        if (tot1 <= 256u) {
            auto emit4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) >= cut1) push_cand(f.x, base_i + 0, k); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) >= cut1) push_cand(f.y, base_i + 1, k); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) >= cut1) push_cand(f.z, base_i + 2, k); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) >= cut1) push_cand(f.w, base_i + 3, k); }
            };
            emit4(fv0, i0); emit4(fv1, i1); emit4(fv2, i2); emit4(fv3, i3);
            __syncthreads();
        } else {
            auto emit_gt1 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) > cut1) push_cand(f.x, base_i + 0, k); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) > cut1) push_cand(f.y, base_i + 1, k); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) > cut1) push_cand(f.z, base_i + 2, k); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) > cut1) push_cand(f.w, base_i + 3, k); }
            };
            emit_gt1(fv0, i0); emit_gt1(fv1, i1); emit_gt1(fv2, i2); emit_gt1(fv3, i3);
            for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
            __syncthreads();

            const int rem1 = eff_k - sh_cand_cnt;
            auto hist2_4 = [&](float4 f, int32_t base_i) {
                if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
                if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u); }
            };
            hist2_4(fv0, i0); hist2_4(fv1, i1); hist2_4(fv2, i2); hist2_4(fv3, i3);
            __syncthreads();
            samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, rem1, tid);
            const uint32_t pfx2 = (cut1 << 11) | sh_cut_bin;

            if (static_cast<uint32_t>(sh_cand_cnt) + sh_gt_cnt + sh_eq_cnt <= 256u) {
                auto emit_ge2 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(f.w, base_i + 3, k); }
                };
                emit_ge2(fv0, i0); emit_ge2(fv1, i1); emit_ge2(fv2, i2); emit_ge2(fv3, i3);
                __syncthreads();
            } else {
                auto emit_gt2 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(f.w, base_i + 3, k); }
                };
                emit_gt2(fv0, i0); emit_gt2(fv1, i1); emit_gt2(fv2, i2); emit_gt2(fv3, i3);
                for (int u = tid; u < 1024; u += 256) sh_hist[u] = 0u;
                __syncthreads();

                const int rem2 = eff_k - sh_cand_cnt;
                auto hist3_4 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u); }
                };
                hist3_4(fv0, i0); hist3_4(fv1, i1); hist3_4(fv2, i2); hist3_4(fv3, i3);
                __syncthreads();
                samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 1024, rem2, tid);
                const uint32_t cut_key = (pfx2 << 10) | sh_cut_bin;

                auto emit_gt3 = [&](float4 f, int32_t base_i) {
                    if (base_i + 0 < s_end) { uint32_t k = samp_f32_to_sortable(f.x); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.x, base_i + 0, k); }
                    if (base_i + 1 < s_end) { uint32_t k = samp_f32_to_sortable(f.y); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.y, base_i + 1, k); }
                    if (base_i + 2 < s_end) { uint32_t k = samp_f32_to_sortable(f.z); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.z, base_i + 2, k); }
                    if (base_i + 3 < s_end) { uint32_t k = samp_f32_to_sortable(f.w); if ((k >> 10) == pfx2 && k > cut_key) push_cand(f.w, base_i + 3, k); }
                };
                emit_gt3(fv0, i0); emit_gt3(fv1, i1); emit_gt3(fv2, i2); emit_gt3(fv3, i3);
                __syncthreads();

                auto emit_eq_slice = [&](float4 f, int32_t base_i) {
                    const int need = eff_k - sh_cand_cnt;
                    if (need <= 0) return;
                    const bool m0 = (base_i + 0 < s_end) && (samp_f32_to_sortable(f.x) == cut_key);
                    const bool m1 = (base_i + 1 < s_end) && (samp_f32_to_sortable(f.y) == cut_key);
                    const bool m2 = (base_i + 2 < s_end) && (samp_f32_to_sortable(f.z) == cut_key);
                    const bool m3 = (base_i + 3 < s_end) && (samp_f32_to_sortable(f.w) == cut_key);
                    int tc = (m0 ? 1 : 0) + (m1 ? 1 : 0) + (m2 ? 1 : 0) + (m3 ? 1 : 0);
                    int wp_exc = tc;
                    #pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int up = __shfl_up_sync(0xffffffffu, wp_exc, o);
                        if (ln >= o) wp_exc += up;
                    }
                    if (ln == 31) sh_warp_sum[wp] = static_cast<uint32_t>(wp_exc);
                    wp_exc -= tc;
                    __syncthreads();
                    int blk_off = 0;
                    for (int w = 0; w < wp; ++w) blk_off += static_cast<int>(sh_warp_sum[w]);
                    int cur_base = sh_cand_cnt;
                    int pos = cur_base + blk_off + wp_exc;
                    if (m0 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.x; sh_cand_i[pos] = base_i + 0; ++pos; }
                    if (m1 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.y; sh_cand_i[pos] = base_i + 1; ++pos; }
                    if (m2 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.z; sh_cand_i[pos] = base_i + 2; ++pos; }
                    if (m3 && pos < eff_k) { sh_cand_k[pos] = cut_key; sh_cand_v[pos] = f.w; sh_cand_i[pos] = base_i + 3; ++pos; }
                    __syncthreads();
                    if (tid == 0) {
                        int tot_eq = 0;
                        for (int w = 0; w < 8; ++w) tot_eq += static_cast<int>(sh_warp_sum[w]);
                        sh_cand_cnt = min(eff_k, cur_base + tot_eq);
                    }
                    __syncthreads();
                };
                emit_eq_slice(fv0, i0);
                emit_eq_slice(fv1, i1);
                emit_eq_slice(fv2, i2);
                emit_eq_slice(fv3, i3);
            }
        }

        const int cnt = min(sh_cand_cnt, 256);
        if (tid >= cnt) {
            sh_cand_k[tid] = 0u;
            sh_cand_v[tid] = -1e30f;
            sh_cand_i[tid] = 0x7fffffff;
        }
        __syncthreads();
        samp_bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

        if (tid < K) {
            blk_val[out_base + tid] = sh_cand_v[tid];
            blk_idx[out_base + tid] = (sh_cand_i[tid] == 0x7fffffff) ? 0x7fffffff : sh_cand_i[tid];
        }
        kernels::dflash2_detail::pdl_trigger();
        return;
    }

    // General fallback for V > 262,144
    __shared__ int32_t sh_win[kMaxTopK];
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int32_t bi = 0x7fffffff;
        for (int i = s_beg + tid; i < s_end; i += 256) {
            bool taken = false;
            for (int p = 0; p < k; ++p) {
                if (sh_win[p] == i) { taken = true; break; }
            }
            if (taken) continue;
            const float v = clean_val(row[i], i);
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
        __syncthreads();
        if (tid < 32) {
            float vv = (tid < 8) ? sh_cand_v[tid] : -1e30f;
            int32_t ii = (tid < 8) ? sh_cand_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, vv, o);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
                if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
            }
            if (tid == 0) {
                blk_val[out_base + k] = vv;
                blk_idx[out_base + k] = ii;
                sh_win[k] = ii;
            }
        }
        __syncthreads();
    }
    kernels::dflash2_detail::pdl_trigger();
}

template <bool HAS_ACTIVE_T = false>
static __global__ __launch_bounds__(256, 2)
void dense_sample_topk_stage2_kernel(
    const float*              __restrict__ blk_val,
    const int32_t*            __restrict__ blk_idx,
    const SampleParamsDevice* __restrict__ d_sp,
    const int32_t*            __restrict__ pos_ids,
    int32_t*                  __restrict__ out_tok,
    int32_t*                  __restrict__ out_tok_mapped,
    int T_cap = 0,
    const int32_t*            __restrict__ d_active_T = nullptr
) {
    kernels::dflash2_detail::pdl_wait();
    const int t   = static_cast<int>(blockIdx.x);
    if constexpr (HAS_ACTIVE_T) {
        if (t >= kernels::nvfp4_t16_m2_detail::load_active_T(d_active_T, T_cap)) {
            kernels::dflash2_detail::pdl_trigger();
            return;
        }
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    const SampleParamsDevice sp = *d_sp;
    const int K = (sp.temperature <= 0.0f) ? 1 : max(1, min(sp.top_k, kMaxTopK));

    __shared__ uint32_t sh_hist[2048];
    __shared__ uint32_t sh_warp_sum[8];
    __shared__ uint32_t sh_cand_k[256];
    __shared__ float    sh_cand_v[256];
    __shared__ int32_t  sh_cand_i[256];
    __shared__ int32_t  sh_cand_cnt;
    __shared__ uint32_t sh_cut_bin;
    __shared__ uint32_t sh_gt_cnt;
    __shared__ uint32_t sh_eq_cnt;
    __shared__ float    sh_probs[kMaxTopK];

    if (K == 1) {
        float bv = -1e30f;
        int32_t bi = 0x7fffffff;
        if (tid < kTopkStage1Blocks) {
            const size_t base = (static_cast<size_t>(t) * kTopkStage1Blocks + tid) * kMaxTopK;
            bv = blk_val[base];
            bi = blk_idx[base];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_cand_v[wp] = bv; sh_cand_i[wp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float vv = sh_cand_v[0];
            int32_t ii = sh_cand_i[0];
            for (int w = 1; w < 2; ++w) {
                if (sh_cand_v[w] > vv || (sh_cand_v[w] == vv && sh_cand_i[w] < ii)) {
                    vv = sh_cand_v[w];
                    ii = sh_cand_i[w];
                }
            }
            const int32_t chosen = (ii == 0x7fffffff) ? 0 : ii;
            if (out_tok != nullptr) out_tok[t] = chosen;
            if (out_tok_mapped != nullptr) store_release_sys_s32(out_tok_mapped + t, chosen);
        }
        kernels::dflash2_detail::pdl_trigger();
        return;
    }

    const int blk   = tid >> 2;
    const int lane4 = tid & 3;
    const size_t blk_base = (static_cast<size_t>(t) * kTopkStage1Blocks + blk) * kMaxTopK;

    float   rv[16];
    int32_t ri[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int kk = (j << 2) + lane4;
        if (kk < K) {
            rv[j] = blk_val[blk_base + kk];
            ri[j] = blk_idx[blk_base + kk];
        } else {
            rv[j] = -1e30f;
            ri[j] = 0x7fffffff;
        }
    }

    for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
    if (tid == 0) sh_cand_cnt = 0;
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (ri[j] != 0x7fffffff) {
            atomicAdd(&sh_hist[samp_f32_to_sortable(rv[j]) >> 21], 1u);
        }
    }
    __syncthreads();

    samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, K, tid);
    const uint32_t cut1 = sh_cut_bin;
    const uint32_t tot1 = sh_gt_cnt + sh_eq_cnt;

    auto push_cand = [&](float v, int32_t idx, uint32_t key) {
        const int pos = atomicAdd(&sh_cand_cnt, 1);
        if (pos < 256) {
            sh_cand_k[pos] = key;
            sh_cand_v[pos] = v;
            sh_cand_i[pos] = idx;
        }
    };

    if (tot1 <= 256u) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = samp_f32_to_sortable(rv[j]);
                if ((k >> 21) >= cut1) push_cand(rv[j], ri[j], k);
            }
        }
        __syncthreads();
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = samp_f32_to_sortable(rv[j]);
                if ((k >> 21) > cut1) push_cand(rv[j], ri[j], k);
            }
        }
        for (int u = tid; u < 2048; u += 256) sh_hist[u] = 0u;
        __syncthreads();
        const int rem1 = K - sh_cand_cnt;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ri[j] != 0x7fffffff) {
                const uint32_t k = samp_f32_to_sortable(rv[j]);
                if ((k >> 21) == cut1) atomicAdd(&sh_hist[(k >> 10) & 0x7FFu], 1u);
            }
        }
        __syncthreads();
        samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 2048, rem1, tid);
        const uint32_t pfx2 = (cut1 << 11) | sh_cut_bin;

        if (static_cast<uint32_t>(sh_cand_cnt) + sh_gt_cnt + sh_eq_cnt <= 256u) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 21) == cut1 && (k >> 10) >= pfx2) push_cand(rv[j], ri[j], k);
                }
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 21) == cut1 && (k >> 10) > pfx2) push_cand(rv[j], ri[j], k);
                }
            }
            for (int u = tid; u < 1024; u += 256) sh_hist[u] = 0u;
            __syncthreads();
            const int rem2 = K - sh_cand_cnt;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 10) == pfx2) atomicAdd(&sh_hist[k & 0x3FFu], 1u);
                }
            }
            __syncthreads();
            samp_find_hist_cutoff(sh_hist, sh_warp_sum, sh_cut_bin, sh_gt_cnt, sh_eq_cnt, 1024, rem2, tid);
            const uint32_t cut_key = (pfx2 << 10) | sh_cut_bin;

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ri[j] != 0x7fffffff) {
                    const uint32_t k = samp_f32_to_sortable(rv[j]);
                    if ((k >> 10) == pfx2 && k > cut_key) push_cand(rv[j], ri[j], k);
                }
            }
            __syncthreads();

            const int need_eq = K - sh_cand_cnt;
            if (need_eq > 0) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const bool m = (ri[j] != 0x7fffffff) && (samp_f32_to_sortable(rv[j]) == cut_key);
                    const uint32_t mask = __ballot_sync(0xffffffffu, m);
                    const int lc = __popc(mask & ((1u << ln) - 1u));
                    if (ln == 0) sh_warp_sum[wp] = static_cast<uint32_t>(__popc(mask));
                    __syncthreads();
                    int boff = 0;
                    for (int w = 0; w < wp; ++w) boff += static_cast<int>(sh_warp_sum[w]);
                    const int cur_base = sh_cand_cnt;
                    if (m) {
                        const int pos = cur_base + boff + lc;
                        if (pos < K) {
                            sh_cand_k[pos] = cut_key;
                            sh_cand_v[pos] = rv[j];
                            sh_cand_i[pos] = ri[j];
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        int tot_eq = 0;
                        for (int w = 0; w < 8; ++w) tot_eq += static_cast<int>(sh_warp_sum[w]);
                        sh_cand_cnt = min(K, cur_base + tot_eq);
                    }
                    __syncthreads();
                }
            }
        }
    }

    const int cnt = min(sh_cand_cnt, 256);
    if (tid >= cnt) {
        sh_cand_k[tid] = 0u;
        sh_cand_v[tid] = -1e30f;
        sh_cand_i[tid] = 0x7fffffff;
    }
    __syncthreads();
    samp_bitonic_sort_256_desc(sh_cand_k, sh_cand_v, sh_cand_i, tid);

    if (tid == 0) {
        int32_t chosen = (sh_cand_i[0] == 0x7fffffff) ? 0 : sh_cand_i[0];
        if (sp.temperature > 0.0f && K > 1) {
            const float inv_t = 1.0f / fmaxf(sp.temperature, 1e-5f);
            const float m0 = sh_cand_v[0] * inv_t;
            float sum_p = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float p = (sh_cand_i[k] != 0x7fffffff) ? expf(sh_cand_v[k] * inv_t - m0) : 0.0f;
                sh_probs[k] = p;
                sum_p += p;
            }
            const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
            int eff_k = K;
            if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
                const float thresh = sp.min_p * sh_probs[0];
                int mk = 1;
                for (int k = 1; k < eff_k; ++k) {
                    if (sh_cand_i[k] != 0x7fffffff && sh_probs[k] >= thresh) mk = k + 1;
                    else break;
                }
                eff_k = mk;
            }
            if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
                float cum = 0.0f;
                int pk = 1;
                for (int k = 0; k < eff_k; ++k) {
                    if (sh_cand_i[k] == 0x7fffffff) break;
                    cum += sh_probs[k] * inv_sum;
                    pk = k + 1;
                    if (cum >= sp.top_p) break;
                }
                eff_k = pk;
            }
            const uint32_t pos_u = (pos_ids != nullptr) ? static_cast<uint32_t>(pos_ids[t]) : static_cast<uint32_t>(t);
            const float u = philox4x32_10_u01(sp.seed, pos_u, 0xA511E9B3u);
            float norm_p = 0.0f;
            for (int k = 0; k < eff_k; ++k) norm_p += sh_probs[k];
            const float target = u * norm_p;
            float run = 0.0f;
            chosen = (sh_cand_i[eff_k - 1] == 0x7fffffff) ? 0 : sh_cand_i[eff_k - 1];
            for (int k = 0; k < eff_k; ++k) {
                run += sh_probs[k];
                if (run >= target) {
                    chosen = (sh_cand_i[k] == 0x7fffffff) ? 0 : sh_cand_i[k];
                    break;
                }
            }
        }
        if (out_tok != nullptr) out_tok[t] = chosen;
        if (out_tok_mapped != nullptr) store_release_sys_s32(out_tok_mapped + t, chosen);
    }
    kernels::dflash2_detail::pdl_trigger();
}

inline void launch_sample_logits_impl(
    const float* Logits, float* blk_val, int32_t* blk_idx,
    const int32_t* pos_ids, int32_t* out_tok, int32_t* out_tok_mapped,
    int T, int V,
    const SampleParamsDevice* d_params,
    const int32_t* d_token_counts,
    const int32_t* d_use_pen,
    bool greedy_only,
    cudaStream_t stream,
    const int32_t* d_batch_toks = nullptr,
    int32_t apply_batch_pen = 0,
    const int32_t* d_active_T = nullptr
) {
    const bool use_pdl = kernels::optc_muse_dflash_pdl();
    if (d_active_T != nullptr) {
        if (greedy_only) {
            kernels::dflash2_detail::launch_pdl(
                use_pdl, dim3(kStage1Blocks, T), dim3(256), 0, stream,
                dense_argmax_stage1_kernel<true>,
                Logits, d_token_counts, d_params, d_use_pen, d_batch_toks, apply_batch_pen,
                blk_val, blk_idx, V, T, d_active_T);
            kernels::dflash2_detail::launch_pdl(
                use_pdl, dim3(T), dim3(256), 0, stream,
                dense_argmax_stage2_kernel<true>,
                blk_val, blk_idx, out_tok, out_tok_mapped, T, d_active_T);
        } else {
            kernels::dflash2_detail::launch_pdl(
                use_pdl, dim3(kTopkStage1Blocks, T), dim3(256), 0, stream,
                dense_sample_topk_stage1_kernel<true>,
                Logits, d_token_counts, d_params, d_use_pen, d_batch_toks, apply_batch_pen,
                blk_val, blk_idx, V, T, d_active_T);
            kernels::dflash2_detail::launch_pdl(
                use_pdl, dim3(T), dim3(256), 0, stream,
                dense_sample_topk_stage2_kernel<true>,
                blk_val, blk_idx, d_params, pos_ids, out_tok, out_tok_mapped, T, d_active_T);
        }
        return;
    }
    if (greedy_only) {
        kernels::dflash2_detail::launch_pdl(
            use_pdl, dim3(kStage1Blocks, T), dim3(256), 0, stream,
            dense_argmax_stage1_kernel<false>,
            Logits, d_token_counts, d_params, d_use_pen, d_batch_toks, apply_batch_pen,
            blk_val, blk_idx, V, T, nullptr);
        kernels::dflash2_detail::launch_pdl(
            use_pdl, dim3(T), dim3(256), 0, stream,
            dense_argmax_stage2_kernel<false>,
            blk_val, blk_idx, out_tok, out_tok_mapped, T, nullptr);
    } else {
        kernels::dflash2_detail::launch_pdl(
            use_pdl, dim3(kTopkStage1Blocks, T), dim3(256), 0, stream,
            dense_sample_topk_stage1_kernel<false>,
            Logits, d_token_counts, d_params, d_use_pen, d_batch_toks, apply_batch_pen,
            blk_val, blk_idx, V, T, nullptr);
        kernels::dflash2_detail::launch_pdl(
            use_pdl, dim3(T), dim3(256), 0, stream,
            dense_sample_topk_stage2_kernel<false>,
            blk_val, blk_idx, d_params, pos_ids, out_tok, out_tok_mapped, T, nullptr);
    }
}

// Broadcast pre-dequantized constant `mask_token_id` BF16 embedding `[H]` into rows `1..B-1`
// of `d_draft_h_ [B, H]` (eliminates 15x NVFP4 dequant + fill_block_ids every draft round!).
static __global__ __launch_bounds__(256, 4)
void dense_broadcast_mask_embed_kernel(
    const __nv_bfloat16* __restrict__ mask_embed, // [H] (16B aligned)
    __nv_bfloat16*       __restrict__ draft_h,    // [B, H] (16B aligned)
    int B, int H
) {
    const int b = static_cast<int>(blockIdx.y) + 1;
    if (b >= B) return;
    const int idx8 = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int h8   = H >> 3;
    if (idx8 < h8) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(mask_embed) + idx8);
        reinterpret_cast<uint4*>(draft_h + static_cast<size_t>(b) * H)[idx8] = v;
    }
}

inline void launch_dense_broadcast_mask_embed_impl(
    const __nv_bfloat16* mask_embed, __nv_bfloat16* draft_h, int B, int H, cudaStream_t stream
) {
    if (B <= 1 || H <= 0) return;
    const int h8 = H >> 3;
    dense_broadcast_mask_embed_kernel<<<dim3((h8 + 255) / 256, B - 1), 256, 0, stream>>>(
        mask_embed, draft_h, B, H);
}

// Fused Single-Pass Register-Cached Post-Norm + Residual + Pre-Norm + Strided DFlash-2 Tap Write:
// Identical 0-ULP math & PDL protocol to `post_norm_res_pre_norm_m2_regcache_kernel`, writing
// `new_h` directly into `Taps_dst[(t * n_taps + tap_slot) * H]` -> drops 5x `dflash2_copy_tap_slot` launches!
template <bool USE_PDL, bool HAS_ACTIVE_T = false>
__global__ __launch_bounds__(1024, 1)
void dense_post_norm_res_pre_norm_tap_kernel(
    __nv_bfloat16*       __restrict__ H_res,
    const __nv_bfloat16* __restrict__ sub_out,
    const float*         __restrict__ post_w,
    const float*         __restrict__ pre_w,
    __nv_bfloat16*       __restrict__ X_next,
    __nv_bfloat16*       __restrict__ Taps_dst, // [T, n_taps * H]
    int T, int H, int tap_slot, int n_taps,
    float post_eps, float pre_eps,
    const int32_t*       __restrict__ d_active_T = nullptr
) {
    constexpr int N_WARPS = 32;

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    if constexpr (HAS_ACTIVE_T) {
        if (t >= kernels::nvfp4_t16_m2_detail::load_active_T(d_active_T, T)) {
            if constexpr (USE_PDL) kernels::nvfp4_t16_m2_detail::pdl_trigger();
            return;
        }
    }
    const int tid = threadIdx.x;
    const int col = tid * 8;

    __nv_bfloat16* hr       = H_res + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sr = sub_out + static_cast<size_t>(t) * H;
    __nv_bfloat16* xr       = (X_next != nullptr) ? (X_next + static_cast<size_t>(t) * H) : nullptr;
    __nv_bfloat16* tr       = Taps_dst + (static_cast<size_t>(t) * static_cast<size_t>(n_taps) +
                                          static_cast<size_t>(tap_slot)) * static_cast<size_t>(H);

    const bool has_post = (post_w != nullptr);
    const bool has_pre  = (pre_w != nullptr && xr != nullptr);

    kernels::nvfp4_t16_m2_detail::f32x8 pw{};
    kernels::nvfp4_t16_m2_detail::f32x8 rw{};
    if (col < H) {
        if (has_post) pw = kernels::nvfp4_t16_m2_detail::ldg256_f32_l2(post_w + col);
        if (has_pre)  rw = kernels::nvfp4_t16_m2_detail::ldg256_f32_l2(pre_w + col);
    }

    if constexpr (USE_PDL) {
        kernels::nvfp4_t16_m2_detail::pdl_wait();
    }

    uint4 s_reg = make_uint4(0u, 0u, 0u, 0u);
    uint4 h_reg = make_uint4(0u, 0u, 0u, 0u);
    float ss_post = 0.0f;

    if (col < H) {
        s_reg = *reinterpret_cast<const uint4*>(sr + col);
        h_reg = *reinterpret_cast<const uint4*>(hr + col);
        if (has_post) {
            const auto* sv = reinterpret_cast<const __nv_bfloat162*>(&s_reg);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(sv[p]);
                ss_post = fmaf(f.x, f.x, ss_post);
                ss_post = fmaf(f.y, f.y, ss_post);
            }
        }
    }

    __shared__ alignas(16) float sh_post[N_WARPS];
    __shared__ alignas(16) float sh_pre[N_WARPS];

    float inv_post = 1.0f;
    if (has_post) {
        const float sum_post = kernels::nvfp4_t16_m2_detail::block_reduce_sum_1bar_f32<N_WARPS>(ss_post, tid, sh_post);
        inv_post = rsqrtf(sum_post / static_cast<float>(H) + post_eps);
    }

    uint4 nh_reg = make_uint4(0u, 0u, 0u, 0u);
    float ss_pre = 0.0f;
    if (col < H) {
        const auto* hv = reinterpret_cast<const __nv_bfloat162*>(&h_reg);
        const auto* sv = reinterpret_cast<const __nv_bfloat162*>(&s_reg);
        auto* nhv      = reinterpret_cast<__nv_bfloat162*>(&nh_reg);
        if (has_post) {
            const float gw[8] = {pw.x0, pw.x1, pw.x2, pw.x3, pw.x4, pw.x5, pw.x6, pw.x7};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv[p]);
                const float2 sf = __bfloat1622float2(sv[p]);
                const float2 ns = __bfloat1622float2(__floats2bfloat162_rn(
                    sf.x * inv_post * gw[p * 2], sf.y * inv_post * gw[p * 2 + 1]));
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + ns.x, hf.y + ns.y);
                nhv[p] = nh;
                if (has_pre) {
                    const float2 rf = __bfloat1622float2(nh);
                    ss_pre = fmaf(rf.x, rf.x, ss_pre);
                    ss_pre = fmaf(rf.y, rf.y, ss_pre);
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 hf = __bfloat1622float2(hv[p]);
                const float2 sf = __bfloat1622float2(sv[p]);
                const __nv_bfloat162 nh = __floats2bfloat162_rn(hf.x + sf.x, hf.y + sf.y);
                nhv[p] = nh;
                if (has_pre) {
                    const float2 rf = __bfloat1622float2(nh);
                    ss_pre = fmaf(rf.x, rf.x, ss_pre);
                    ss_pre = fmaf(rf.y, rf.y, ss_pre);
                }
            }
        }
        *reinterpret_cast<uint4*>(hr + col) = nh_reg;
        *reinterpret_cast<uint4*>(tr + col) = nh_reg;
    }

    if (has_pre) {
        const float sum_pre = kernels::nvfp4_t16_m2_detail::block_reduce_sum_1bar_f32<N_WARPS>(ss_pre, tid, sh_pre);
        const float inv_pre = rsqrtf(sum_pre / static_cast<float>(H) + pre_eps);
        if constexpr (USE_PDL) {
            kernels::nvfp4_t16_m2_detail::pdl_trigger();
        }
        if (col < H) {
            const auto* hv = reinterpret_cast<const __nv_bfloat162*>(&nh_reg);
            const float2 f0 = __bfloat1622float2(hv[0]);
            const float2 f1 = __bfloat1622float2(hv[1]);
            const float2 f2 = __bfloat1622float2(hv[2]);
            const float2 f3 = __bfloat1622float2(hv[3]);
            uint4 xraw;
            auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
            xv[0] = __floats2bfloat162_rn(f0.x * inv_pre * rw.x0, f0.y * inv_pre * rw.x1);
            xv[1] = __floats2bfloat162_rn(f1.x * inv_pre * rw.x2, f1.y * inv_pre * rw.x3);
            xv[2] = __floats2bfloat162_rn(f2.x * inv_pre * rw.x4, f2.y * inv_pre * rw.x5);
            xv[3] = __floats2bfloat162_rn(f3.x * inv_pre * rw.x6, f3.y * inv_pre * rw.x7);
            *reinterpret_cast<uint4*>(xr + col) = xraw;
        }
    } else if constexpr (USE_PDL) {
        kernels::nvfp4_t16_m2_detail::pdl_trigger();
    }
}

inline void launch_post_norm_res_pre_norm_with_tap_impl(
    __nv_bfloat16* H_res, const __nv_bfloat16* sub_out,
    const float* post_w, const float* pre_w, __nv_bfloat16* X_next,
    __nv_bfloat16* Taps_dst, int T, int H, int tap_slot, int n_taps,
    float post_eps, float pre_eps, cudaStream_t stream,
    const int32_t* d_active_T = nullptr
) {
    if (T <= 0 || H <= 0) return;
    const bool aligned = ((H & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(H_res)    & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(sub_out)  & 15u) == 0u)
        && (post_w == nullptr || ((reinterpret_cast<uintptr_t>(post_w) & 31u) == 0u))
        && (pre_w  == nullptr || ((reinterpret_cast<uintptr_t>(pre_w)  & 31u) == 0u))
        && (X_next == nullptr || ((reinterpret_cast<uintptr_t>(X_next) & 15u) == 0u))
        && ((reinterpret_cast<uintptr_t>(Taps_dst) & 15u) == 0u);
    if (aligned && H <= 8192 && tap_slot >= 0 && tap_slot < n_taps) {
        const bool pdl = kernels::optc_use_muse_t1_pdl() && (T <= 32);
        if (d_active_T != nullptr) {
            if (pdl) {
                kernels::nvfp4_t16_m2_detail::launch_pdl(
                    true, dim3(T), dim3(1024), 0, stream,
                    dense_post_norm_res_pre_norm_tap_kernel<true, true>,
                    H_res, sub_out, post_w, pre_w, X_next, Taps_dst, T, H, tap_slot, n_taps, post_eps, pre_eps, d_active_T);
            } else {
                dense_post_norm_res_pre_norm_tap_kernel<false, true><<<T, 1024, 0, stream>>>(
                    H_res, sub_out, post_w, pre_w, X_next, Taps_dst, T, H, tap_slot, n_taps, post_eps, pre_eps, d_active_T);
            }
            return;
        }
        if (pdl) {
            kernels::nvfp4_t16_m2_detail::launch_pdl(
                true, dim3(T), dim3(1024), 0, stream,
                dense_post_norm_res_pre_norm_tap_kernel<true, false>,
                H_res, sub_out, post_w, pre_w, X_next, Taps_dst, T, H, tap_slot, n_taps, post_eps, pre_eps, nullptr);
        } else {
            dense_post_norm_res_pre_norm_tap_kernel<false, false><<<T, 1024, 0, stream>>>(
                H_res, sub_out, post_w, pre_w, X_next, Taps_dst, T, H, tap_slot, n_taps, post_eps, pre_eps, nullptr);
        }
        return;
    }
    kernels::launch_post_norm_res_pre_norm_f32w(
        H_res, sub_out, post_w, pre_w, X_next, T, H, post_eps, pre_eps, stream, nullptr, d_active_T);
    kernels::launch_dflash2_copy_tap_slot(H_res, Taps_dst, T, H, tap_slot, n_taps, stream);
}

// Wave M4-4b: Batched On-Device Multi-Layer DFlash-2 Context KV Commit Kernel (0B spills, 0B stack!)
// Replaces 5x ungraphed `launch_dflash2_ctx_kv_prep_ring` host launches with ONE graph-capturable launch
// reading dynamic `n_commit = d_ctrl->last_n_commit` and `anchor_pos = *d_anchor_pos` on device!
static __global__ __launch_bounds__(128, 6)
void dense_dflash2_ctx_kv_commit_batched_kernel(
    const __nv_bfloat16*                  __restrict__ KV_staged,   // [n_layers, B_stride, 2 * Hkv * 128]
    const float* const*                   __restrict__ k_norm_ptrs, // [n_layers]
    __nv_bfloat16* const*                 __restrict__ K_ring_ptrs, // [n_layers]
    __nv_bfloat16* const*                 __restrict__ V_ring_ptrs, // [n_layers]
    const int32_t*                        __restrict__ d_anchor_pos,// [1]
    const dense_sampler::SpecWhileControlDevice* __restrict__ d_ctrl,
    int B_stride, int Hkv, int rcap, int n_layers, float rope_theta, float eps
) {
    constexpr int D = kernels::kDFlash2HeadDim;
    const int h_blk    = static_cast<int>(blockIdx.x);
    const int t        = static_cast<int>(blockIdx.y);
    const int l        = static_cast<int>(blockIdx.z);
    const int n_commit = d_ctrl->last_n_commit;
    if (t >= n_commit || l >= n_layers) return;

    const int tid  = threadIdx.x; // 0..127
    const int wp   = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    __shared__ alignas(16) float sh_cos[64];
    __shared__ alignas(16) float sh_sin[64];
    __shared__ alignas(16) float sh_kn[D];

    const float* k_norm_w = k_norm_ptrs[l];
    sh_kn[tid] = __ldg(k_norm_w + tid);
    const int pos = (*d_anchor_pos) + t;
    if (tid < 64) {
        float c, s;
        kernels::dflash2_detail::neox_rope_cos_sin_128(pos, tid, rope_theta, c, s);
        sh_cos[tid] = c;
        sh_sin[tid] = s;
    }
    __syncthreads();

    const int hkv = h_blk * 4 + wp;
    if (hkv < Hkv) {
        const int slot = kernels::dflash2_detail::ring_slot_mod(pos, rcap);
        const size_t c_kv = static_cast<size_t>(Hkv) * D;
        const size_t layer_off = static_cast<size_t>(l) * static_cast<size_t>(B_stride) * (2ULL * c_kv);
        const size_t row_off   = layer_off + static_cast<size_t>(t) * (2ULL * c_kv);
        const int p0 = lane * 2;
        const int p1 = p0 + 1;

        const __nv_bfloat16* k_src = KV_staged + row_off + static_cast<size_t>(hkv) * D;
        const __nv_bfloat162 lo_b2 = *reinterpret_cast<const __nv_bfloat162*>(k_src + p0);
        const __nv_bfloat162 hi_b2 = *reinterpret_cast<const __nv_bfloat162*>(k_src + 64 + p0);
        const float2 lo_f = __bfloat1622float2(lo_b2);
        const float2 hi_f = __bfloat1622float2(hi_b2);

        float ss = fmaf(lo_f.x, lo_f.x, fmaf(lo_f.y, lo_f.y, fmaf(hi_f.x, hi_f.x, hi_f.y * hi_f.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
        }
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const float x0 = lo_f.x * inv * sh_kn[p0];
        const float x1 = lo_f.y * inv * sh_kn[p1];
        const float y0 = hi_f.x * inv * sh_kn[64 + p0];
        const float y1 = hi_f.y * inv * sh_kn[64 + p1];

        const float c0 = sh_cos[p0], s0 = sh_sin[p0];
        const float c1 = sh_cos[p1], s1 = sh_sin[p1];
        const __nv_bfloat162 rot_lo = __floats2bfloat162_rn(x0 * c0 - y0 * s0, x1 * c1 - y1 * s1);
        const __nv_bfloat162 rot_hi = __floats2bfloat162_rn(y0 * c0 + x0 * s0, y1 * c1 + x1 * s1);

        __nv_bfloat16* K_ring = K_ring_ptrs[l];
        __nv_bfloat16* V_ring = V_ring_ptrs[l];
        const size_t ring_base = (static_cast<size_t>(hkv) * rcap + slot) * D;
        *reinterpret_cast<__nv_bfloat162*>(K_ring + ring_base + p0)      = rot_lo;
        *reinterpret_cast<__nv_bfloat162*>(K_ring + ring_base + 64 + p0) = rot_hi;

        const __nv_bfloat16* v_src = KV_staged + row_off + c_kv + static_cast<size_t>(hkv) * D;
        *reinterpret_cast<__nv_bfloat162*>(V_ring + ring_base + p0)      = *reinterpret_cast<const __nv_bfloat162*>(v_src + p0);
        *reinterpret_cast<__nv_bfloat162*>(V_ring + ring_base + 64 + p0) = *reinterpret_cast<const __nv_bfloat162*>(v_src + 64 + p0);
    }
}

inline void launch_dense_dflash2_ctx_kv_commit_batched_impl(
    const __nv_bfloat16* KV_staged,
    const float* const*  k_norm_ptrs,
    __nv_bfloat16* const* K_ring_ptrs,
    __nv_bfloat16* const* V_ring_ptrs,
    const int32_t*       d_anchor_pos,
    const dense_sampler::SpecWhileControlDevice* d_ctrl,
    int B_stride, int Hkv, int rcap, int n_layers, float rope_theta, float eps,
    cudaStream_t stream
) {
    if (B_stride <= 0 || Hkv <= 0 || rcap <= 0 || n_layers <= 0) return;
    const dim3 grid(static_cast<unsigned>((Hkv + 3) / 4),
                    static_cast<unsigned>(B_stride),
                    static_cast<unsigned>(n_layers));
    dense_dflash2_ctx_kv_commit_batched_kernel<<<grid, 128, 0, stream>>>(
        KV_staged, k_norm_ptrs, K_ring_ptrs, V_ring_ptrs,
        d_anchor_pos, d_ctrl, B_stride, Hkv, rcap, n_layers, rope_theta, eps);
}

} // namespace

void ensure_m4_smem_configured() {
    kernels::nvfp4_prefill_m4_detail::ensure_m4_smem_configured();
}

void ensure_m6_smem_configured() {
    kernels::ensure_m6_smem_configured();
    kernels::ensure_m7_2t_smem_configured();
}

bool optc_use_muse_prefill_m4() {
    return kernels::optc_use_muse_prefill_m4();
}

bool optc_use_muse_prefill_m6_1t() {
    return kernels::optc_use_muse_prefill_m6_1t();
}

bool optc_use_muse_fused_prequant() {
    return kernels::optc_use_muse_fused_prequant();
}

bool optc_use_muse_t16_m2() noexcept {
    return kernels::optc_use_muse_t16_m2();
}

bool optc_muse_dflash_pdl() noexcept {
    return kernels::optc_muse_dflash_pdl();
}

size_t nvfp4_prefill_m4_scratch_bytes(int max_T, int max_K, int max_splitk_N) {
    return kernels::nvfp4_prefill_m4_scratch_bytes(max_T, max_K, max_splitk_N);
}

size_t nvfp4_prefill_m4_prequant_only_bytes(int max_T, int max_K) {
    return kernels::nvfp4_prefill_m4_prequant_only_bytes(max_T, max_K);
}

size_t nvfp4_tma_m6_scratch_bytes(int max_T, int max_K) {
    return kernels::nvfp4_tma_m6_scratch_bytes(max_T, max_K);
}

size_t nvfp4_t16_m2_splitk_y_part_bytes(int max_T, int max_N) noexcept {
    return kernels::nvfp4_t16_m2_splitk_y_part_bytes(max_T, max_N);
}

int dflash2_tree_effective_steps(int S, int B_verify, int max_depth) noexcept {
    return kernels::dflash2_tree_effective_steps(S, B_verify, max_depth);
}

// ============================================================================
// Wave M8-1: 2-CTA/SM 2-Stage 2D TMA 1-Term NVFP4 W4A4 Prefill (`BM128xBN128xBK128`)
//   - Static SMEM: 41,088 B (40.125 KiB <= 48 KiB <= 55 KiB Dead-End #4 compliant!)
//   - 2 CTAs/SM co-resident on Blackwell 100 KiB SMEM (hides TMA & epilogue bubbles!)
//   - Warp-specialized 384T: 128 Prod (`setmaxnreg.dec 32`) + 256 Cons (`setmaxnreg.inc 112`)
//   - Thread-local CUtensorMap cache (eliminates 200+ cuTensorMapEncodeTiled calls/chunk)
//   - Guarded by `OPTC_MUSE_M8_TMA_2S=1` or `OPTC_MUSE_M8_ALL=1` (default 0 for paired A/B!)
// ============================================================================
static inline bool optc_muse_m8_env_flag(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    return !(v[0] == '0' && v[1] == '\0') &&
           !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

static inline bool optc_muse_m8_tma_2s() noexcept {
    static const bool enabled = optc_muse_m8_env_flag(
        "OPTC_MUSE_M8_TMA_2S", optc_muse_m8_env_flag("OPTC_MUSE_M8_ALL", false));
    return enabled;
}

static __global__ __launch_bounds__(384, 2)
void muse_m8_nvfp4_tma_1t_bm128_bn128_bk128_2s_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const __grid_constant__ CUtensorMap tmap_sa,
    const __grid_constant__ CUtensorMap tmap_sb,
    const float*   __restrict__ X_s2,
    const float*   __restrict__ W_s2,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K
) {
    using namespace kernels::nvfp4_tma_m6_detail;
    struct alignas(128) ShMemM8_2S {
        union alignas(128) {
            struct {
                alignas(128) uint32_t a[2][128][16];  // 16,384 B (8,192 B/stage, SWIZZLE_64B)
                alignas(128) uint32_t b[2][128][16];  // 16,384 B (8,192 B/stage, SWIZZLE_64B)
                alignas(128) uint32_t sa[2][128][4];  //  4,096 B (2,048 B/stage, 16B/row = K256)
                alignas(128) uint32_t sb[2][128][4];  //  4,096 B (2,048 B/stage, 16B/row = K256)
            } k;                                      // 40,960 B
            alignas(128) __nv_bfloat16 y[128][136];   // 34,816 B (1-pass consumer epilogue!)
        } u;
        alignas(128) uint64_t mbar_data_full[2];      // 16 B
        uint64_t              mbar_data_empty[2];     // 16 B
        uint64_t              mbar_scale_full[2];     // 16 B
        uint64_t              mbar_scale_empty[2];    // 16 B
        uint64_t              mbar_pad[8];            // pad to 128 B
    };
    static_assert(sizeof(ShMemM8_2S) == 41088ULL, "ShMemM8_2S exact size check (<=48 KiB)");
    __shared__ ShMemM8_2S sh;

    int n_idx, m_idx;
    l2_swizzle_m6<8>(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                     static_cast<int>(gridDim.x), static_cast<int>(gridDim.y),
                     n_idx, m_idx);
    const int m_block = m_idx * 128;
    const int n_block = n_idx * 128;
    if (m_block >= M || n_block >= N) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int n_k128 = K >> 7;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            mbarrier_init_m6(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_data_full[s])), 1u);
            mbarrier_init_m6(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_data_empty[s])), 8u);
            mbarrier_init_m6(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_scale_full[s])), 1u);
            mbarrier_init_m6(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_scale_empty[s])), 8u);
        }
        fence_mbarrier_init_m6();
    }
    __syncthreads();

    if (warp < 4) {
        setmaxnreg_dec_m6<32>();
        if (warp == 0 && elect_one_sync_m6()) {
            const uint32_t a_s0    = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.a[0][0][0]));
            const uint32_t b_s0    = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.b[0][0][0]));
            const uint32_t sa_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sa[0][0][0]));
            const uint32_t sb_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sb[0][0][0]));
            const uint32_t df_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_data_full[0]));
            const uint32_t de_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_data_empty[0]));
            const uint32_t sf_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_scale_full[0]));
            const uint32_t se_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_scale_empty[0]));

            constexpr uint32_t kDataTxBytes  = 8192u + 8192u; // 16,384 B
            constexpr uint32_t kScaleTxBytes = 2048u + 2048u; //  4,096 B

            int ds = 0;
            uint32_t d_empty_phase = 1u;
            int ss = 0;
            uint32_t s_empty_phase = 1u;

            #pragma unroll 1
            for (int k128 = 0; k128 < n_k128; ++k128) {
                if ((k128 & 1) == 0) {
                    const uint32_t se_addr = se_base + static_cast<uint32_t>(ss << 3);
                    const uint32_t sf_addr = sf_base + static_cast<uint32_t>(ss << 3);
                    mbarrier_wait_parity_m6(se_addr, s_empty_phase);
                    mbarrier_arrive_expect_tx_m6(sf_addr, kScaleTxBytes);
                    const int32_t k_s_byte = (k128 >> 1) << 4; // k256 * 16 bytes
                    const uint32_t s_off   = static_cast<uint32_t>(ss << 11); // ss * 2048 B
                    tma_load_2d_m6(sa_s0 + s_off, &tmap_sa, k_s_byte, m_block, sf_addr);
                    tma_load_2d_m6(sb_s0 + s_off, &tmap_sb, k_s_byte, n_block, sf_addr);
                    ss ^= 1;
                    if (ss == 0) s_empty_phase ^= 1u;
                }

                const uint32_t de_addr = de_base + static_cast<uint32_t>(ds << 3);
                const uint32_t df_addr = df_base + static_cast<uint32_t>(ds << 3);
                mbarrier_wait_parity_m6(de_addr, d_empty_phase);
                mbarrier_arrive_expect_tx_m6(df_addr, kDataTxBytes);
                const int32_t k_d_byte = k128 << 6; // k128 * 64 bytes
                const uint32_t d_off   = static_cast<uint32_t>(ds << 13); // ds * 8192 B
                tma_load_2d_m6(a_s0 + d_off, &tmap_a, k_d_byte, m_block, df_addr);
                tma_load_2d_m6(b_s0 + d_off, &tmap_b, k_d_byte, n_block, df_addr);
                ds ^= 1;
                if (ds == 0) d_empty_phase ^= 1u;
            }
        }
        return;
    }

    setmaxnreg_inc_m6<112>();

    const int c_tid  = tid - 128;   // 0..255
    const int c_warp = c_tid >> 5;  // 0..7
    const int lane   = c_tid & 31;  // 0..31
    const int wm     = c_warp >> 1; // 0..3 -> 32 rows/warp (mi = 0..1)
    const int wn     = c_warp & 1;  // 0..1 -> 64 cols/warp (ni = 0..7)
    const int g      = lane >> 2;   // 0..7
    const int t      = lane & 3;    // 0..3

    float dd[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            dd[mi][ni][0] = 0.0f; dd[mi][ni][1] = 0.0f;
            dd[mi][ni][2] = 0.0f; dd[mi][ni][3] = 0.0f;
        }
    }

    const int m_wbase = wm * 32;
    const int n_wbase = wn * 64;
    const int a_row0  = m_wbase + (lane & 15);
    const int a_sub   = (lane >> 4) << 2;
    const int a_sw    = ((a_row0 >> 1) & 3) << 2;
    const int b_row0  = n_wbase + ((lane >> 4) << 3) + (lane & 7);
    const int b_sub   = ((lane >> 3) & 1) << 2;
    const int b_sw    = ((b_row0 >> 1) & 3) << 2;
    const int sa_row0 = m_wbase + g + ((t & 1) << 3);
    const int sb_row0 = n_wbase + g;

    const uint32_t a_s0_k0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.a[0][a_row0][a_sub ^ a_sw]));
    const uint32_t a_s0_k1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.a[0][a_row0][(8 + a_sub) ^ a_sw]));
    const uint32_t b_s0_k0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.b[0][b_row0][b_sub ^ b_sw]));
    const uint32_t b_s0_k1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.b[0][b_row0][(8 + b_sub) ^ b_sw]));
    const uint32_t sa_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sa[0][sa_row0][0]));
    const uint32_t sb_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.u.k.sb[0][sb_row0][0]));

    const uint32_t df_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_data_full[0]));
    const uint32_t de_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_data_empty[0]));
    const uint32_t sf_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_scale_full[0]));
    const uint32_t se_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.mbar_scale_empty[0]));

    int ds = 0;
    uint32_t d_full_phase = 0u;
    int ss = 0;
    uint32_t s_full_phase = 0u;

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int sub_k = k128 & 1;
        if (sub_k == 0) {
            mbarrier_wait_parity_m6(sf_base + static_cast<uint32_t>(ss << 3), s_full_phase);
        }
        mbarrier_wait_parity_m6(df_base + static_cast<uint32_t>(ds << 3), d_full_phase);

        const uint32_t d_off   = static_cast<uint32_t>(ds << 13); // ds * 8192 B
        const uint32_t a_k0    = a_s0_k0 + d_off;
        const uint32_t a_k1    = a_s0_k1 + d_off;
        const uint32_t b_k0    = b_s0_k0 + d_off;
        const uint32_t b_k1    = b_s0_k1 + d_off;
        const uint32_t sa_cur  = sa_s0 + static_cast<uint32_t>(ss << 11) + static_cast<uint32_t>(sub_k << 3);
        const uint32_t sb_cur  = sb_s0 + static_cast<uint32_t>(ss << 11) + static_cast<uint32_t>(sub_k << 3);

        uint32_t a[2][4];
        uint32_t sa[2];
        uint32_t b_buf[2][2][2];
        uint32_t sb_buf[2][2];

        // kh = 0 (sa stride = 16B/row -> +16 rows = +256B; sb +8 rows = +128B)
        ldmatrix_x4_imm_m6<0u>(a[0], a_k0);    sa[0] = lds_u32_imm_m6<0u>(sa_cur);
        ldmatrix_x4_imm_m6<1024u>(a[1], a_k0); sa[1] = lds_u32_imm_m6<256u>(sa_cur);

        ldmatrix_x4_pair_imm_m6<0u>(b_buf[0][0], b_buf[0][1], b_k0);
        sb_buf[0][0] = lds_u32_imm_m6<0u>(sb_cur);
        sb_buf[0][1] = lds_u32_imm_m6<128u>(sb_cur);

        ldmatrix_x4_pair_imm_m6<1024u>(b_buf[1][0], b_buf[1][1], b_k0);
        sb_buf[1][0] = lds_u32_imm_m6<256u>(sb_cur);
        sb_buf[1][1] = lds_u32_imm_m6<384u>(sb_cur);
        mma_nvfp4_m16n8k64_m6(dd[0][0], a[0], b_buf[0][0], sa[0], sb_buf[0][0]);
        mma_nvfp4_m16n8k64_m6(dd[1][0], a[1], b_buf[0][0], sa[1], sb_buf[0][0]);
        mma_nvfp4_m16n8k64_m6(dd[0][1], a[0], b_buf[0][1], sa[0], sb_buf[0][1]);
        mma_nvfp4_m16n8k64_m6(dd[1][1], a[1], b_buf[0][1], sa[1], sb_buf[0][1]);

        ldmatrix_x4_pair_imm_m6<2048u>(b_buf[0][0], b_buf[0][1], b_k0);
        sb_buf[0][0] = lds_u32_imm_m6<512u>(sb_cur);
        sb_buf[0][1] = lds_u32_imm_m6<640u>(sb_cur);
        mma_nvfp4_m16n8k64_m6(dd[0][2], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
        mma_nvfp4_m16n8k64_m6(dd[1][2], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
        mma_nvfp4_m16n8k64_m6(dd[0][3], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
        mma_nvfp4_m16n8k64_m6(dd[1][3], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);

        ldmatrix_x4_pair_imm_m6<3072u>(b_buf[1][0], b_buf[1][1], b_k0);
        sb_buf[1][0] = lds_u32_imm_m6<768u>(sb_cur);
        sb_buf[1][1] = lds_u32_imm_m6<896u>(sb_cur);
        mma_nvfp4_m16n8k64_m6(dd[0][4], a[0], b_buf[0][0], sa[0], sb_buf[0][0]);
        mma_nvfp4_m16n8k64_m6(dd[1][4], a[1], b_buf[0][0], sa[1], sb_buf[0][0]);
        mma_nvfp4_m16n8k64_m6(dd[0][5], a[0], b_buf[0][1], sa[0], sb_buf[0][1]);
        mma_nvfp4_m16n8k64_m6(dd[1][5], a[1], b_buf[0][1], sa[1], sb_buf[0][1]);

        ldmatrix_x4_pair_imm_m6<0u>(b_buf[0][0], b_buf[0][1], b_k1);
        sb_buf[0][0] = lds_u32_imm_m6<4u>(sb_cur);
        sb_buf[0][1] = lds_u32_imm_m6<132u>(sb_cur);
        mma_nvfp4_m16n8k64_m6(dd[0][6], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
        mma_nvfp4_m16n8k64_m6(dd[0][7], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
        ldmatrix_x4_imm_m6<0u>(a[0], a_k1);    sa[0] = lds_u32_imm_m6<4u>(sa_cur);
        mma_nvfp4_m16n8k64_m6(dd[1][6], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
        mma_nvfp4_m16n8k64_m6(dd[1][7], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);
        ldmatrix_x4_imm_m6<1024u>(a[1], a_k1); sa[1] = lds_u32_imm_m6<260u>(sa_cur);

        // kh = 1
        ldmatrix_x4_pair_imm_m6<1024u>(b_buf[1][0], b_buf[1][1], b_k1);
        sb_buf[1][0] = lds_u32_imm_m6<260u>(sb_cur);
        sb_buf[1][1] = lds_u32_imm_m6<388u>(sb_cur);
        mma_nvfp4_m16n8k64_m6(dd[0][0], a[0], b_buf[0][0], sa[0], sb_buf[0][0]);
        mma_nvfp4_m16n8k64_m6(dd[1][0], a[1], b_buf[0][0], sa[1], sb_buf[0][0]);
        mma_nvfp4_m16n8k64_m6(dd[0][1], a[0], b_buf[0][1], sa[0], sb_buf[0][1]);
        mma_nvfp4_m16n8k64_m6(dd[1][1], a[1], b_buf[0][1], sa[1], sb_buf[0][1]);

        ldmatrix_x4_pair_imm_m6<2048u>(b_buf[0][0], b_buf[0][1], b_k1);
        sb_buf[0][0] = lds_u32_imm_m6<516u>(sb_cur);
        sb_buf[0][1] = lds_u32_imm_m6<644u>(sb_cur);
        mma_nvfp4_m16n8k64_m6(dd[0][2], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
        mma_nvfp4_m16n8k64_m6(dd[1][2], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
        mma_nvfp4_m16n8k64_m6(dd[0][3], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
        mma_nvfp4_m16n8k64_m6(dd[1][3], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);

        ldmatrix_x4_pair_imm_m6<3072u>(b_buf[1][0], b_buf[1][1], b_k1);
        sb_buf[1][0] = lds_u32_imm_m6<772u>(sb_cur);
        sb_buf[1][1] = lds_u32_imm_m6<900u>(sb_cur);
        mma_nvfp4_m16n8k64_m6(dd[0][4], a[0], b_buf[0][0], sa[0], sb_buf[0][0]);
        mma_nvfp4_m16n8k64_m6(dd[1][4], a[1], b_buf[0][0], sa[1], sb_buf[0][0]);
        mma_nvfp4_m16n8k64_m6(dd[0][5], a[0], b_buf[0][1], sa[0], sb_buf[0][1]);
        mma_nvfp4_m16n8k64_m6(dd[1][5], a[1], b_buf[0][1], sa[1], sb_buf[0][1]);

        __syncwarp();
        if (lane == 0) {
            mbarrier_arrive_m6(de_base + static_cast<uint32_t>(ds << 3));
            if (sub_k == 1 || (k128 + 1 == n_k128)) {
                mbarrier_arrive_m6(se_base + static_cast<uint32_t>(ss << 3));
            }
        }

        mma_nvfp4_m16n8k64_m6(dd[0][6], a[0], b_buf[1][0], sa[0], sb_buf[1][0]);
        mma_nvfp4_m16n8k64_m6(dd[1][6], a[1], b_buf[1][0], sa[1], sb_buf[1][0]);
        mma_nvfp4_m16n8k64_m6(dd[0][7], a[0], b_buf[1][1], sa[0], sb_buf[1][1]);
        mma_nvfp4_m16n8k64_m6(dd[1][7], a[1], b_buf[1][1], sa[1], sb_buf[1][1]);

        ds ^= 1;
        if (ds == 0) d_full_phase ^= 1u;
        if (sub_k == 1) {
            ss ^= 1;
            if (ss == 0) s_full_phase ^= 1u;
        }
    }

    // Single-pass coalesced consumer epilogue (`bar.sync 1, 256` -> zero producer wait!)
    const float w_s2 = (W_s2 != nullptr) ? ld_global_nc_f32_m6(W_s2) : 1.0f;
    float row_sc0[2], row_sc1[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int mg0 = m_block + m_wbase + mi * 16 + g;
        const int mg1 = mg0 + 8;
        row_sc0[mi] = ((mg0 < M) ? ((X_s2 != nullptr) ? ld_global_nc_f32_m6(X_s2 + mg0) : 1.0f) : 0.0f) * w_s2;
        row_sc1[mi] = ((mg1 < M) ? ((X_s2 != nullptr) ? ld_global_nc_f32_m6(X_s2 + mg1) : 1.0f) : 0.0f) * w_s2;
    }

    consumer_bar_sync_256_m6();
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        const float sc0 = row_sc0[mi];
        const float sc1 = row_sc1[mi];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh.u.y[r0][col]) =
                __floats2bfloat162_rn(dd[mi][ni][0] * sc0, dd[mi][ni][1] * sc0);
            *reinterpret_cast<__nv_bfloat162*>(&sh.u.y[r1][col]) =
                __floats2bfloat162_rn(dd[mi][ni][2] * sc1, dd[mi][ni][3] * sc1);
        }
    }
    consumer_bar_sync_256_m6();

    const bool n_aligned8 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
    const int ep_r0 = c_tid >> 4;       // 0..15
    const int ep_c  = (c_tid & 15) * 8; // 0, 8, ..., 120
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lr = ep_r0 + p * 16;
        const int mg = m_block + lr;
        if (mg < M) {
            const int ng = n_block + ep_c;
            if (n_aligned8 && (ng + 8 <= N)) {
                const uint4 v = *reinterpret_cast<const uint4*>(&sh.u.y[lr][ep_c]);
                st_global_cs_u4_m6(Y + static_cast<size_t>(mg) * N + ng, v);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ng + j < N) Y[static_cast<size_t>(mg) * N + ng + j] = sh.u.y[lr][ep_c + j];
                }
            }
        }
    }
}

static inline bool try_launch_muse_m8_tma_1t_2s(
    const __nv_bfloat16* X_bf16,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16,
    int T, int N, int K,
    void* prequant_scratch, size_t prequant_scratch_bytes,
    bool x_is_prequantized, cudaStream_t stream
) {
    if (!optc_muse_m8_tma_2s() || T <= 16 || N <= 0 || K < 256 || (K & 255) != 0) return false;
    if (W_q4 == nullptr || W_s1 == nullptr || Y_bf16 == nullptr || prequant_scratch == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(W_q4) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(W_s1) & 15u) != 0u) return false;
    if (!kernels::nvfp4_tma_m6_detail::device_supports_tma_sm120()) return false;

    kernels::nvfp4_tma_m6_detail::M6ScratchSlices sl{};
    if (!kernels::nvfp4_tma_m6_detail::partition_scratch_1t(
            prequant_scratch, prequant_scratch_bytes, T, K, sl)) {
        return false;
    }
    if (!x_is_prequantized) {
        if (!kernels::launch_nvfp4_prequant_1term_m6(
                X_bf16, T, K, prequant_scratch, prequant_scratch_bytes, stream)) {
            return false;
        }
    }

    int device_id = -1;
    if (cudaGetDevice(&device_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    struct M8TmaCacheEntry {
        int       device_id = -1;
        uintptr_t ptr       = 0;
        uint64_t  cols      = 0;
        uint64_t  rows      = 0;
        uint32_t  box_x     = 0;
        uint32_t  box_y     = 0;
        uint32_t  swizzle   = 0;
        bool      valid     = false;
        alignas(64) CUtensorMap tmap{};
    };
    static constexpr int kCacheSlots = 128;
    thread_local M8TmaCacheEntry tl_cache[kCacheSlots];
    auto get_or_encode = [&](const void* ptr, uint64_t cols, uint64_t rows,
                             uint32_t box_x, uint32_t box_y, CUtensorMapSwizzle sw,
                             CUtensorMap& out_tmap) -> bool {
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        const uint32_t sw_u = static_cast<uint32_t>(sw);
        uint64_t h = static_cast<uint64_t>(p >> 4) ^ (rows * 0x9E3779B97F4A7C15ULL) ^
                     (cols * 0xBF58476D1CE4E5B9ULL) ^ (static_cast<uint64_t>(box_x) << 3) ^ sw_u ^
                     (static_cast<uint64_t>(device_id) * 0x94D049BB133111EBULL);
        h ^= (h >> 27);
        auto& slot = tl_cache[h & (kCacheSlots - 1)];
        if (slot.valid && slot.device_id == device_id && slot.ptr == p && slot.cols == cols &&
            slot.rows == rows && slot.box_x == box_x && slot.box_y == box_y && slot.swizzle == sw_u) {
            out_tmap = slot.tmap;
            return true;
        }
        alignas(64) CUtensorMap tmp{};
        if (!kernels::nvfp4_tma_m6_detail::encode_tma_2d_u8(tmp, ptr, cols, rows, box_x, box_y, sw)) {
            return false;
        }
        slot.device_id = device_id;
        slot.ptr = p; slot.cols = cols; slot.rows = rows;
        slot.box_x = box_x; slot.box_y = box_y; slot.swizzle = sw_u;
        slot.tmap = tmp; slot.valid = true;
        out_tmap = tmp;
        return true;
    };

    const uint64_t data_cols  = static_cast<uint64_t>(K) >> 1;
    const uint64_t scale_cols = static_cast<uint64_t>(K) >> 4;
    alignas(64) CUtensorMap tmap_a{}, tmap_b{}, tmap_sa{}, tmap_sb{};
    if (!get_or_encode(sl.x_q4, data_cols,  static_cast<uint64_t>(T), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B,  tmap_a)  ||
        !get_or_encode(W_q4,    data_cols,  static_cast<uint64_t>(N), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B,  tmap_b)  ||
        !get_or_encode(sl.x_s1, scale_cols, static_cast<uint64_t>(T), 16u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE, tmap_sa) ||
        !get_or_encode(W_s1,    scale_cols, static_cast<uint64_t>(N), 16u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE, tmap_sb)) {
        return false;
    }

    const dim3 grid(static_cast<unsigned>((N + 127) / 128),
                    static_cast<unsigned>((T + 127) / 128));
    muse_m8_nvfp4_tma_1t_bm128_bn128_bk128_2s_kernel<<<grid, 384, 0, stream>>>(
        tmap_a, tmap_b, tmap_sa, tmap_sb, sl.x_s2, W_s2, Y_bf16, T, N, K);
    return true;
}

void launch_nvfp4_dense_linear(
    const __nv_bfloat16* X_bf16,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16,
    int T, int N, int K,
    cudaStream_t stream,
    uint32_t* scratch_x_q4, uint8_t* scratch_x_s1,
    float* splitk_y_part, uint32_t* splitk_done_ctr,
    bool bf16_act_prefill,
    void* prequant_scratch, size_t prequant_scratch_bytes,
    bool x_is_prequantized,
    bool is_mlp_1term,
    const int32_t* d_active_T)
{
    if (is_mlp_1term && T > 16 && prequant_scratch != nullptr && prequant_scratch_bytes > 0 &&
        kernels::optc_use_muse_prefill_m6_1t()) {
        if (try_launch_muse_m8_tma_1t_2s(
                X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K,
                prequant_scratch, prequant_scratch_bytes, x_is_prequantized, stream)) {
            return;
        }
    }
    kernels::launch_nvfp4_dense_linear(
        X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream,
        scratch_x_q4, scratch_x_s1, splitk_y_part, splitk_done_ctr,
        bf16_act_prefill, prequant_scratch, prequant_scratch_bytes,
        x_is_prequantized, is_mlp_1term, d_active_T);
}

void launch_bf16_dense_linear(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream)
{
    kernels::launch_bf16_dense_linear(X, W, Y, T, N, K, stream);
}

void launch_nvfp4_embed_lookup_norm(
    const int32_t* tok_ids,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* H_out,
    int T, int V, int H, bool apply_scaleless_norm, float eps,
    cudaStream_t stream)
{
    kernels::launch_nvfp4_embed_lookup_norm(
        tok_ids, W_q4, W_s1, W_s2, H_out, T, V, H, apply_scaleless_norm, eps, stream);
}

void launch_bf16_embed_lookup_norm(
    const int32_t* tok_ids, const __nv_bfloat16* W_bf16, __nv_bfloat16* H_out,
    int T, int V, int H, bool apply_scaleless_norm, float eps,
    cudaStream_t stream)
{
    kernels::launch_bf16_embed_lookup_norm(
        tok_ids, W_bf16, H_out, T, V, H, apply_scaleless_norm, eps, stream);
}

void launch_nvfp4_lm_head_f32(
    const __nv_bfloat16* H_in,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* Logits,
    int T, int V, int H,
    float output_multiplier, float softcap,
    cudaStream_t stream,
    const int32_t* d_active_T)
{
    kernels::launch_nvfp4_lm_head_f32(
        H_in, W_q4, W_s1, W_s2, Logits, T, V, H, output_multiplier, softcap, stream, d_active_T);
}

void launch_bf16_lm_head_f32(
    const __nv_bfloat16* H_in, const __nv_bfloat16* W_bf16, float* Logits,
    int T, int V, int H,
    float output_multiplier, float softcap,
    cudaStream_t stream)
{
    kernels::launch_bf16_lm_head_f32(
        H_in, W_bf16, Logits, T, V, H, output_multiplier, softcap, stream);
}

void launch_rmsnorm_bf16_f32w(
    const __nv_bfloat16* X, const float* W_f32, __nv_bfloat16* Y,
    int T, int H, float eps, cudaStream_t stream)
{
    kernels::launch_rmsnorm_bf16_f32w(X, W_f32, Y, T, H, eps, stream);
}

void launch_post_norm_res_pre_norm_f32w(
    __nv_bfloat16* H_res, const __nv_bfloat16* sub_out,
    const float* post_w, const float* pre_w, __nv_bfloat16* X_next,
    int T, int H, float post_eps, float pre_eps,
    cudaStream_t stream, __nv_bfloat16* tap_dst,
    const int32_t* d_active_T)
{
    kernels::launch_post_norm_res_pre_norm_f32w(
        H_res, sub_out, post_w, pre_w, X_next, T, H, post_eps, pre_eps, stream, tap_dst, d_active_T);
}

bool launch_post_norm_res_pre_norm_prequant_m4(
    __nv_bfloat16* H_res, const __nv_bfloat16* sub_out,
    const float* post_w, const float* pre_w, __nv_bfloat16* X_next,
    int T, int H, float post_eps, float pre_eps,
    void* prequant_scratch, size_t prequant_bytes,
    bool emit_prequant, cudaStream_t stream,
    __nv_bfloat16* tap_dst, int tap_slot, int n_taps)
{
    return kernels::launch_post_norm_res_pre_norm_prequant_m4(
        H_res, sub_out, post_w, pre_w, X_next, T, H, post_eps, pre_eps,
        prequant_scratch, prequant_bytes, emit_prequant, stream, tap_dst, tap_slot, n_taps);
}

bool launch_post_norm_res_pre_norm_prequant_1t_m6(
    __nv_bfloat16* H_res, const __nv_bfloat16* sub_out,
    const float* post_w, const float* pre_w, __nv_bfloat16* X_next,
    int T, int H, float post_eps, float pre_eps,
    void* prequant_scratch, size_t prequant_bytes,
    bool emit_prequant, cudaStream_t stream,
    __nv_bfloat16* tap_dst, int tap_slot, int n_taps)
{
    return kernels::launch_post_norm_res_pre_norm_prequant_1t_m6(
        H_res, sub_out, post_w, pre_w, X_next, T, H, post_eps, pre_eps,
        prequant_scratch, prequant_bytes, emit_prequant, stream, tap_dst, tap_slot, n_taps);
}

void launch_swiglu_packed_bf16(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int T, int I,
    cudaStream_t stream, const int32_t* d_active_T)
{
    kernels::launch_swiglu_packed_bf16(gate_up, out, T, I, stream, d_active_T);
}

bool launch_swiglu_packed_prequant_m4(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int T, int I,
    void* prequant_scratch, size_t prequant_bytes,
    bool emit_prequant, cudaStream_t stream)
{
    return kernels::launch_swiglu_packed_prequant_m4(
        gate_up, out, T, I, prequant_scratch, prequant_bytes, emit_prequant, stream);
}

bool launch_swiglu_packed_prequant_1t_m6(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int T, int I,
    void* prequant_scratch, size_t prequant_bytes,
    bool emit_prequant, cudaStream_t stream)
{
    return kernels::launch_swiglu_packed_prequant_1t_m6(
        gate_up, out, T, I, prequant_scratch, prequant_bytes, emit_prequant, stream);
}

void launch_dflash2_bf16_linear_b16(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream)
{
    kernels::launch_dflash2_bf16_linear_b16(X, W, Y, T, N, K, stream);
}

void launch_dflash2_nvfp4_linear(
    const __nv_bfloat16* X_bf16,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int N, int K,
    cudaStream_t stream)
{
    kernels::launch_dflash2_nvfp4_linear(X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream);
}

void launch_dflash2_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* X_bf16,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int I, int K,
    cudaStream_t stream)
{
    kernels::launch_dflash2_nvfp4_gate_up_swiglu(X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, I, K, stream);
}

void launch_dflash2_nvfp4_batched_kv_slice(
    const __nv_bfloat16* X_bf16,
    const DFlash2Nvfp4KvSliceBatchDesc& desc,
    __nv_bfloat16* Y_all, int T, int N_kv, int K,
    cudaStream_t stream, const int32_t* d_n_commit)
{
    kernels::launch_dflash2_nvfp4_batched_kv_slice(
        X_bf16, *reinterpret_cast<const kernels::DFlash2Nvfp4KvSliceBatchDesc*>(&desc),
        Y_all, T, N_kv, K, stream, d_n_commit);
}

void launch_dflash2_rmsnorm_bf16_f32w(
    const __nv_bfloat16* X, const float* W_f32, __nv_bfloat16* Y,
    int T, int H, float eps, cudaStream_t stream,
    const int32_t* d_n_commit)
{
    kernels::launch_dflash2_rmsnorm_bf16_f32w(X, W_f32, Y, T, H, eps, stream, d_n_commit);
}

void launch_dflash2_grouped_conv_apply(
    const __nv_bfloat16* X, const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta, __nv_bfloat16* Y,
    int B, int H, int conv_group_size, int side,
    cudaStream_t stream, int conv_kernel_size)
{
    kernels::launch_dflash2_grouped_conv_apply(
        X, base_kernel, delta, Y, B, H, conv_group_size, side, stream, conv_kernel_size);
}

void launch_dflash2_conv_res_norm_bf16(
    const __nv_bfloat16* X_in, const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* delta, __nv_bfloat16* H_res,
    const float* norm_w, __nv_bfloat16* X_norm_out,
    int B, int H, int conv_group_size, int side, float eps,
    cudaStream_t stream, int norm_row_offset, int conv_kernel_size)
{
    kernels::launch_dflash2_conv_res_norm_bf16(
        X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
        B, H, conv_group_size, side, eps, stream, norm_row_offset, conv_kernel_size);
}

void launch_dflash2_qkv_prep_block(
    const __nv_bfloat16* QKV_block, const float* q_norm_w, const float* k_norm_w,
    const int32_t* d_anchor_pos,
    __nv_bfloat16* Q_out, __nv_bfloat16* K_out, __nv_bfloat16* V_out,
    int B, int Hq, int Hkv, float rope_theta, float eps,
    cudaStream_t stream, bool apply_rope)
{
    kernels::launch_dflash2_qkv_prep_block(
        QKV_block, q_norm_w, k_norm_w, d_anchor_pos, Q_out, K_out, V_out,
        B, Hq, Hkv, rope_theta, eps, stream, apply_rope);
}

void launch_dflash2_noncausal_swa_attn(
    const __nv_bfloat16* Q_block,
    const __nv_bfloat16* K_ctx_ring, const __nv_bfloat16* V_ctx_ring,
    const __nv_bfloat16* K_block, const __nv_bfloat16* V_block,
    __nv_bfloat16* Out, const int32_t* d_anchor_pos,
    int B, int Hq, int Hkv, int swa_window,
    cudaStream_t stream, int ring_cap,
    float* part_m, float* part_l, float* part_o, int max_splits)
{
    kernels::launch_dflash2_noncausal_swa_attn(
        Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, Out, d_anchor_pos,
        B, Hq, Hkv, swa_window, stream, ring_cap, part_m, part_l, part_o, max_splits);
}

void launch_dflash2_ctx_kv_prep_ring(
    const __nv_bfloat16* KV_ctx, const float* k_norm_w, const int32_t* pos_ids,
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    int T_ctx, int Hkv, int swa_window, float rope_theta, float eps,
    cudaStream_t stream, int ring_cap, bool apply_rope)
{
    kernels::launch_dflash2_ctx_kv_prep_ring(
        KV_ctx, k_norm_w, pos_ids, K_ring, V_ring,
        T_ctx, Hkv, swa_window, rope_theta, eps, stream, ring_cap, apply_rope);
}

void launch_dflash2_ctx_kv_prep_ring_batched(
    const __nv_bfloat16* KV_ctx_all, const DFlash2CtxKvRingBatchDesc& desc,
    const int32_t* pos_ids, int T_ctx, int Hkv, float rope_theta, float eps,
    cudaStream_t stream)
{
    kernels::launch_dflash2_ctx_kv_prep_ring_batched(
        KV_ctx_all, *reinterpret_cast<const kernels::DFlash2CtxKvRingBatchDesc*>(&desc),
        pos_ids, T_ctx, Hkv, rope_theta, eps, stream);
}

void launch_dflash2_ingest_ctx_kv_tree(
    const DFlash2IngestTreeDesc& desc,
    const __nv_bfloat16* d_tap_buf,
    const int32_t* d_win_path, const int32_t* d_n_commit, const int32_t* d_pos_ref,
    __nv_bfloat16* d_tap_compact, __nv_bfloat16* d_ctx_proj, __nv_bfloat16* d_ctx_kv_all,
    int T_cap, bool pos_is_post_commit, cudaStream_t stream)
{
    kernels::launch_dflash2_ingest_ctx_kv_tree(
        *reinterpret_cast<const kernels::DFlash2IngestTreeDesc*>(&desc),
        d_tap_buf, d_win_path, d_n_commit, d_pos_ref,
        d_tap_compact, d_ctx_proj, d_ctx_kv_all, T_cap, pos_is_post_commit, stream);
}

void launch_dflash2_candidate_selector(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    int32_t* out_block_toks,
    int S, int K_sel, int R, int V,
    float temperature, uint64_t seed,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global)
{
    kernels::launch_dflash2_candidate_selector(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos, out_block_toks,
        S, K_sel, R, V, temperature, seed, stream, vocab_ids, V_global);
}

void launch_dflash2_candidate_selector_dev(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    const float* d_temperature, const uint64_t* d_seed,
    int32_t* out_block_toks,
    int S, int K_sel, int R, int V,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global)
{
    kernels::launch_dflash2_candidate_selector_dev(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos, d_temperature, d_seed,
        out_block_toks, S, K_sel, R, V, stream, vocab_ids, V_global);
}

static_assert(sizeof(DFlash2TreeDedcParamsPod) == sizeof(kernels::DFlash2TreeDedcParams),
              "DFlash2TreeDedcParamsPod size mismatch");

inline kernels::DFlash2TreeDedcParams to_kernel_dedc_params(DFlash2TreeDedcParamsPod p) noexcept {
    kernels::DFlash2TreeDedcParams k{};
    k.min_nodes    = p.min_nodes;
    k.c0_ms        = p.c0_ms;
    k.slope_ms     = p.slope_ms;
    k.margin_scale = p.margin_scale;
    return k;
}

void launch_dflash2_candidate_selector_tree(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    DFlash2TreePlanDevice* out_plan,
    int S, int K_sel, int R, int V_draft, int B_verify,
    int max_depth, int max_fanout, float tau_tree,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree,
    DFlash2TreeDedcParamsPod dedc)
{
    kernels::launch_dflash2_candidate_selector_tree(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos,
        reinterpret_cast<kernels::DFlash2TreePlanDevice*>(out_plan),
        S, K_sel, R, V_draft, B_verify, max_depth, max_fanout, tau_tree,
        stream, vocab_ids, V_global, out_block_toks, d_tau_tree, to_kernel_dedc_params(dedc));
}

void launch_dflash2_nvfp4_draft_head_selector_tree(
    const __nv_bfloat16* H_in,
    const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    DFlash2TreePlanDevice* out_plan,
    int S, int K_sel, int R, int V_draft, int H, int B_verify,
    int max_depth, int max_fanout, float tau_tree,
    float output_multiplier,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree, float* logits_fallback,
    DFlash2TreeDedcParamsPod dedc)
{
    kernels::launch_dflash2_nvfp4_draft_head_selector_tree(
        H_in, W_q4, W_s1, W_s2, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos,
        reinterpret_cast<kernels::DFlash2TreePlanDevice*>(out_plan),
        S, K_sel, R, V_draft, H, B_verify, max_depth, max_fanout, tau_tree,
        output_multiplier, stream, vocab_ids, V_global, out_block_toks, d_tau_tree, logits_fallback,
        to_kernel_dedc_params(dedc));
}

void launch_dflash2_swa_ring_backup(
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    __nv_bfloat16* K_backup, __nv_bfloat16* V_backup,
    int pos_base, int n_slots, int Hkv, int swa_window,
    cudaStream_t stream, int ring_cap)
{
    kernels::launch_dflash2_swa_ring_backup(
        K_ring, V_ring, K_backup, V_backup, pos_base, n_slots, Hkv, swa_window, stream, ring_cap);
}

void launch_dflash2_swa_ring_backup_batched_dev(
    __nv_bfloat16* const* K_rings, __nv_bfloat16* const* V_rings,
    __nv_bfloat16* const* K_backups, __nv_bfloat16* const* V_backups,
    const int32_t* d_pos_base, int n_slots, int Hkv, int swa_window, int n_swa,
    cudaStream_t stream, int ring_cap)
{
    kernels::launch_dflash2_swa_ring_backup_batched_dev(
        K_rings, V_rings, K_backups, V_backups, d_pos_base, n_slots, Hkv, swa_window, n_swa, stream, ring_cap);
}

void launch_dflash2_swa_ring_restore_tail(
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    __nv_bfloat16* K_backup, __nv_bfloat16* V_backup,
    int pos_base, int n_commit, int total_slots, int Hkv, int swa_window,
    cudaStream_t stream, int ring_cap)
{
    kernels::launch_dflash2_swa_ring_restore_tail(
        K_ring, V_ring, K_backup, V_backup, pos_base, n_commit, total_slots, Hkv, swa_window, stream, ring_cap);
}

void launch_dflash2_swa_ring_restore_tail_batched(
    __nv_bfloat16* const* K_rings, __nv_bfloat16* const* V_rings,
    __nv_bfloat16* const* K_backups, __nv_bfloat16* const* V_backups,
    int pos_base, int n_commit, int total_slots, int Hkv, int swa_window, int n_swa,
    cudaStream_t stream, int ring_cap)
{
    kernels::launch_dflash2_swa_ring_restore_tail_batched(
        K_rings, V_rings, K_backups, V_backups, pos_base, n_commit, total_slots, Hkv, swa_window, n_swa, stream, ring_cap);
}

void launch_dense_broadcast_mask_embed(
    const __nv_bfloat16* mask_embed, __nv_bfloat16* draft_h, int B, int H, cudaStream_t stream)
{
    launch_dense_broadcast_mask_embed_impl(mask_embed, draft_h, B, H, stream);
}

void launch_post_norm_res_pre_norm_with_tap(
    __nv_bfloat16* H_res, const __nv_bfloat16* sub_out,
    const float* post_w, const float* pre_w, __nv_bfloat16* X_next,
    __nv_bfloat16* Taps_dst, int T, int H, int tap_slot, int n_taps,
    float post_eps, float pre_eps, cudaStream_t stream,
    const int32_t* d_active_T)
{
    launch_post_norm_res_pre_norm_with_tap_impl(
        H_res, sub_out, post_w, pre_w, X_next, Taps_dst, T, H, tap_slot, n_taps, post_eps, pre_eps, stream, d_active_T);
}

void launch_dense_dflash2_ctx_kv_commit_batched(
    const __nv_bfloat16* KV_staged,
    const float* const* k_norm_ptrs,
    __nv_bfloat16* const* K_ring_ptrs,
    __nv_bfloat16* const* V_ring_ptrs,
    const int32_t* d_anchor_pos,
    const SpecWhileControlDevice* d_ctrl,
    int B_stride, int Hkv, int rcap, int n_layers, float rope_theta, float eps,
    cudaStream_t stream)
{
    launch_dense_dflash2_ctx_kv_commit_batched_impl(
        KV_staged, k_norm_ptrs, K_ring_ptrs, V_ring_ptrs,
        d_anchor_pos, d_ctrl, B_stride, Hkv, rcap, n_layers, rope_theta, eps, stream);
}

void launch_sample_logits(
    const float* Logits, float* blk_val, int32_t* blk_idx,
    const int32_t* pos_ids, int32_t* out_tok, int32_t* out_tok_mapped,
    int T, int V,
    const SampleParamsDevice* d_params,
    const int32_t* d_token_counts,
    const int32_t* d_use_pen,
    bool greedy_only,
    cudaStream_t stream,
    const int32_t* d_batch_toks,
    int32_t apply_batch_pen,
    const int32_t* d_active_T)
{
    launch_sample_logits_impl(
        Logits, blk_val, blk_idx, pos_ids, out_tok, out_tok_mapped,
        T, V, d_params, d_token_counts, d_use_pen, greedy_only, stream, d_batch_toks, apply_batch_pen, d_active_T);
}

void launch_dense_while_init(
    WhileControlDevice* d_ctrl, SampleParamsDevice* d_sp, int32_t* d_use_pen,
    int32_t* d_tok_in, int32_t* d_pos_ids, int32_t* d_token_counts,
    SampleParamsDevice sp_val, WhileControlDevice ctrl_init,
    int32_t first_tok, int32_t first_pos, cudaStream_t stream)
{
    dense_while_init_kernel<<<1, 1, 0, stream>>>(
        d_ctrl, d_sp, d_use_pen, d_tok_in, d_pos_ids, d_token_counts,
        sp_val, ctrl_init, first_tok, first_pos);
}

void launch_dense_while_epilogue(
    const int32_t* d_out_tok, int32_t* d_tok_in, int32_t* d_pos_ids,
    int32_t* d_token_counts, WhileControlDevice* d_ctrl,
    int32_t* d_out_ring_mapped, const int32_t* d_host_cancel_mapped,
    cudaGraphConditionalHandle while_handle, cudaStream_t stream)
{
    dense_while_epilogue_kernel<<<1, 1, 0, stream>>>(
        d_out_tok, d_tok_in, d_pos_ids, d_token_counts, d_ctrl,
        d_out_ring_mapped, d_host_cancel_mapped, while_handle);
}

void launch_dense_spec_while_init(
    SpecWhileControlDevice* d_ctrl, SampleParamsDevice* d_sp, int32_t* d_use_pen,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos, float* d_draft_temp, uint64_t* d_draft_seed,
    int32_t* d_pos_ids, int32_t* d_token_counts,
    SampleParamsDevice sp_val, SpecWhileControlDevice ctrl_init,
    int32_t first_anchor, int32_t first_pos, cudaStream_t stream)
{
    dense_spec_while_init_kernel<<<1, 32, 0, stream>>>(
        d_ctrl, d_sp, d_use_pen, d_anchor_tok, d_anchor_pos, d_draft_temp, d_draft_seed,
        d_pos_ids, d_token_counts, sp_val, ctrl_init, first_anchor, first_pos);
}

void launch_dense_tree_spec_while_init(
    SpecWhileControlDevice* d_ctrl, SampleParamsDevice* d_sp, int32_t* d_use_pen,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos, float* d_draft_temp, uint64_t* d_draft_seed,
    float* d_tree_tau, int32_t* d_token_counts,
    SampleParamsDevice sp_val, SpecWhileControlDevice ctrl_init,
    float draft_temp, uint64_t draft_seed, float tree_tau, cudaStream_t stream)
{
    dense_tree_spec_while_init_kernel<<<1, 32, 0, stream>>>(
        d_ctrl, d_sp, d_use_pen, d_anchor_tok, d_anchor_pos, d_draft_temp, d_draft_seed,
        d_tree_tau, d_token_counts, sp_val, ctrl_init, draft_temp, draft_seed, tree_tau);
}

void launch_dense_spec_while_accept(
    const int32_t* d_draft_toks, const int32_t* d_pred_toks,
    int32_t* d_token_counts, SpecWhileControlDevice* d_ctrl, cudaStream_t stream)
{
    dense_spec_while_accept_kernel<<<1, 32, 0, stream>>>(
        d_draft_toks, d_pred_toks, d_token_counts, d_ctrl);
}

void launch_dense_spec_while_epilogue(
    const int32_t* d_draft_toks, const int32_t* d_pred_toks,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos, int32_t* d_pos_ids,
    int32_t* d_token_counts, SpecWhileControlDevice* d_ctrl,
    SpecWhileIoMapped* d_io_mapped, cudaGraphConditionalHandle while_handle,
    cudaStream_t stream)
{
    dense_spec_while_epilogue_kernel<<<1, 32, 0, stream>>>(
        d_draft_toks, d_pred_toks, d_anchor_tok, d_anchor_pos, d_pos_ids,
        d_token_counts, d_ctrl, d_io_mapped, while_handle);
}

void launch_dense_tree_spec_while_verify_clamp_publish(
    bool use_pdl, bool emit_if_draft,
    const int32_t* d_out_tok, const DFlash2TreePlanDevice* d_plan,
    int32_t* d_win_path, int32_t* d_emit_tokens, int32_t* d_n_commit,
    int32_t* d_pre_anchor_pos, int32_t* d_anchor_tok, int32_t* d_anchor_pos,
    int32_t* d_token_counts, SpecWhileControlDevice* d_ctrl,
    SpecWhileIoMapped* d_io_mapped,
    cudaGraphConditionalHandle while_handle,
    cudaGraphConditionalHandle if_draft_handle,
    cudaStream_t stream)
{
    const auto* kplan = reinterpret_cast<const kernels::DFlash2TreePlanDevice*>(d_plan);
    if (emit_if_draft) {
        kernels::dflash2_detail::launch_pdl(
            use_pdl, dim3(1), dim3(32), 0, stream,
            dense_tree_spec_while_verify_clamp_publish_kernel<true, true>,
            d_out_tok, kplan, d_win_path, d_emit_tokens, d_n_commit,
            d_pre_anchor_pos, d_anchor_tok, d_anchor_pos,
            d_token_counts, d_ctrl, d_io_mapped, while_handle, if_draft_handle);
    } else {
        kernels::dflash2_detail::launch_pdl(
            use_pdl, dim3(1), dim3(32), 0, stream,
            dense_tree_spec_while_verify_clamp_publish_kernel<true, false>,
            d_out_tok, kplan, d_win_path, d_emit_tokens, d_n_commit,
            d_pre_anchor_pos, d_anchor_tok, d_anchor_pos,
            d_token_counts, d_ctrl, d_io_mapped, while_handle, if_draft_handle);
    }
}

void launch_dense_stage_t1_inputs(
    const MappedIoBlock* io, int32_t* d_tok_in, int32_t* d_pos_ids,
    SampleParamsDevice* d_sp, int32_t* d_use_pen, int32_t* d_token_counts,
    int V, cudaStream_t stream)
{
    dense_stage_t1_inputs_kernel<<<1, 32, 0, stream>>>(
        io, d_tok_in, d_pos_ids, d_sp, d_use_pen, d_token_counts, V);
}

void launch_dense_stage_spec_inputs(
    const MappedIoBlock* io, int32_t* d_anchor_tok, int32_t* d_anchor_pos,
    float* d_draft_temp, uint64_t* d_draft_seed, int32_t* d_pos_ids,
    SampleParamsDevice* d_sp, int32_t* d_use_pen, int32_t* d_token_counts,
    int B, int V, cudaStream_t stream)
{
    dense_stage_spec_inputs_kernel<<<1, 32, 0, stream>>>(
        io, d_anchor_tok, d_anchor_pos, d_draft_temp, d_draft_seed, d_pos_ids,
        d_sp, d_use_pen, d_token_counts, B, V);
}

void launch_dense_copy_i32_vec(
    const int32_t* src, int32_t* dst, int n, cudaStream_t stream)
{
    dense_copy_i32_vec_kernel<<<1, 32, 0, stream>>>(src, dst, n);
}

void launch_dense_publish_spec_out(
    const int32_t* d_draft_toks, const int32_t* d_pred_toks,
    MappedIoBlock* io, int B, cudaStream_t stream)
{
    dense_publish_spec_out_kernel<<<1, 32, 0, stream>>>(d_draft_toks, d_pred_toks, io, B);
}

void launch_dense_increment_token_counts(
    int32_t* counts, const int32_t* toks, int n, int V, cudaStream_t stream)
{
    dense_increment_token_counts_kernel<<<1, 32, 0, stream>>>(counts, toks, n, V);
}

} // namespace optc::dense_launch

namespace optc::kernels {

// Cross-TU trampoline so `qwen4_backend.cu` invokes Wave M6 2D TMA W4A4 prefill without
// pulling `extern __shared__ __align__(128)` into Qwen4's TU (keeps static SMEM budgets exact!).
void qwen4_z6_ensure_nvfp4_tma_ready() {
    if (nvfp4_tma_m6_detail::device_supports_tma_sm120()) {
        ensure_m6_smem_configured();
    }
}

bool qwen4_z6_launch_nvfp4_tma_raw_1t(
    const uint32_t* X_q4,
    const uint8_t*  X_s1,
    const uint32_t* W_q4,
    const uint8_t*  W_s1,
    const float*    W_s2,
    __nv_bfloat16*  Y_bf16,
    int M, int N, int K,
    cudaStream_t stream
) {
    return launch_nvfp4_tma_prefill_m6_raw_1t(
        X_q4, X_s1, W_q4, W_s1, W_s2, Y_bf16, M, N, K, stream);
}

} // namespace optc::kernels
