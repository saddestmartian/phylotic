// Dense-Hybrid Blackwell CUDA Runner (`src/runners/dense_hybrid_runner.cu`, sm_120a, -rdc=false)
// Isolated TU implementing `IModelRunner` for `ArchFamily::DENSE_HYBRID` (`Muse-Glimmer-1.5-30B`
// + `-Uncensored` + Phase 1B `DFlash-2` tap hooks).
//
// Zero edits to `qwen4_runner.cu`, `engine.hpp`, or any existing Qwen4 kernel!

#include "optc/arena.hpp"
#include "optc/chat_template.hpp"
#include "optc/container.hpp"
#include "optc/http_server.hpp"
#include "optc/model_metadata.hpp"
#include "optc/model_runner.hpp"
#include "optc/model_shape.hpp"
#include "optc/runner_factory.hpp"
#include "optc/tokenizer.hpp"

#include "dense_hybrid_attn.cuh"
#include "dflash2_drafter.cuh"
#include "nvfp4_dense_gemm.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define DENSE_CPU_PAUSE() _mm_pause()
#else
#define DENSE_CPU_PAUSE() ((void)0)
#endif

namespace optc {
namespace {

// Salvage #2 (`OPTC_MUSE_PREFILL_CHUNK`, default 1024): fills full `kGroupM=8` L2 waves on
// `BM64` NVFP4 TC prefill and cuts 4K weight-read passes from 17x -> 5x (bounded by `max_ctx_` & VRAM cap!).
inline int optc_muse_prefill_chunk_default() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_PREFILL_CHUNK");
        if (!v || !*v) return 1024;
        const int parsed = std::atoi(v);
        if (parsed < 32) return 32;
        if (parsed > 1024) return 1024;
        return parsed;
    }();
    return val;
}

// Lever M1-4 (`OPTC_MUSE_SPEC_GRAPH`, default ON):
//   - Captured combined DFlash-2 Draft + Batched SWA Backup + Target T=B Verify CUDA Graph
//   - Zero-copy mapped host I/O (`cudaHostAllocMapped` + `st.release.sys`) + pure 1T `_mm_pause()` spin wait
//     with 50 ms `cudaStreamQuery` TDR safety fallback for BOTH Plain T=1 AND DFlash-2 rounds!
inline bool optc_muse_spec_graph() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_SPEC_GRAPH");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

// Lever M2-3 (`OPTC_MUSE_WHILE_DECODE`, default ON):
//   - Single-launch `cudaGraphCondTypeWhile` GPU decode loop for Plain T=1 decode (TDR-safe chunk <= 128,
//     default 64 tokens/launch ~ 0.64s << 2s WDDM TDR), streaming tokens via zero-copy mapped host ring
//     (`st.release.sys` + 1T `_mm_pause()` consumer) while hiding detokenize/SSE/stop-filter behind GPU!
inline bool optc_muse_while_decode() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MUSE_WHILE_DECODE");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline int optc_muse_while_chunk_steps() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_MUSE_WHILE_CHUNK_STEPS");
        if (!v || !*v) return 64;
        const int parsed = std::atoi(v);
        if (parsed < 1) return 1;
        if (parsed > 128) return 128;
        return parsed;
    }();
    return val;
}

// Self-contained 0B-spill, 0B-stack dense argmax + Top-K (K <= 64) + Top-P + Philox4x32-10
// Gumbel-Max sampler (internal linkage only -> zero LNK2005 with qwen4_runner.obj!).
namespace dense_sampler {

static constexpr int kMaxTopK      = 64;
static constexpr int kStage1Blocks = 256;
static constexpr int kWhileRingCap = 128;
static constexpr int kMaxWhileEos  = 8;

struct SampleParamsDevice {
    int32_t  top_k;
    float    temperature;
    float    top_p;
    uint64_t seed;
    float    presence_penalty;
    float    frequency_penalty;
};

struct alignas(64) WhileControlDevice {
    uint32_t steps_executed;
    uint32_t max_steps;
    int32_t  vocab_size;
    int32_t  use_pen;
    int32_t  num_eos;
    int32_t  pad0;
    int32_t  eos_ids[kMaxWhileEos];
};

struct alignas(64) WhileIoMapped {
    alignas(64) int32_t host_cancel;
    alignas(64) int32_t out_ring[kWhileRingCap];
};

struct alignas(64) MappedIoBlock {
    int32_t  tok_in[kernels::kDFlash2MaxBlockSize];
    int32_t  pos_ids[kernels::kDFlash2MaxBlockSize];
    int32_t  anchor_tok;
    int32_t  anchor_pos;
    int32_t  use_pen;
    int32_t  pad0;
    float    draft_temperature;
    uint32_t pad1;
    uint64_t draft_seed;
    SampleParamsDevice sample_params;
    // Device -> Host output cachelines (separated from H->D inputs)
    alignas(64) int32_t draft_tok[kernels::kDFlash2MaxBlockSize];
    alignas(64) int32_t out_tok[kernels::kDFlash2MaxBlockSize];
};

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
    d_tok_in[0]  = first_tok;
    d_pos_ids[0] = first_pos;
    if (ctrl_init.use_pen != 0 && d_token_counts != nullptr &&
        first_tok >= 0 && first_tok < ctrl_init.vocab_size) {
        d_token_counts[first_tok] += 1;
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
// Lever M2-3: Single-Launch `cudaGraphCondTypeWhile` Epilogue Kernel (0B Spills, 0B Stack!)
// Advances `d_tok_in`/`d_pos_ids` (+ optional `d_token_counts`), checks EOS / `max_steps` /
// mapped `d_host_cancel_mapped`, calls `cudaGraphSetConditional(while_handle, keep)`,
// and publishes `tok` to `d_out_ring_mapped[step]` LAST via `st.release.sys`!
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
#endif

static __global__ __launch_bounds__(32, 1)
void dense_stage_t1_inputs_kernel(
    const MappedIoBlock* __restrict__ io,
    int32_t*             __restrict__ d_tok_in,
    int32_t*             __restrict__ d_pos_ids,
    SampleParamsDevice*  __restrict__ d_sp,
    int32_t*             __restrict__ d_token_counts,
    int V
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int32_t tok = io->tok_in[0];
    d_tok_in[0]  = tok;
    d_pos_ids[0] = io->pos_ids[0];
    *d_sp        = io->sample_params;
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

__device__ __forceinline__ float philox4x32_10_gumbel(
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
    const float u = (static_cast<float>(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

__device__ __forceinline__ bool better_pair(float av, int32_t ai, float bv, int32_t bi) {
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ float load_penalized_logit(
    const float* __restrict__ row,
    const int32_t* __restrict__ token_counts,
    const int32_t* sh_intra, int n_intra,
    int idx, int V, bool use_pen, float pres_pen, float freq_pen
) {
    if (idx >= V) return -1e30f;
    float v = row[idx];
    if (use_pen) {
        int32_t c = token_counts[idx];
        for (int u = 0; u < n_intra; ++u) {
            if (sh_intra[u] == idx) c += 1;
        }
        if (c > 0) v -= (pres_pen + freq_pen * static_cast<float>(c));
    }
    return v;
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

static __global__ __launch_bounds__(256, 4)
void dense_sample_stage1_kernel(
    const float* __restrict__ Logits,            // [T, V]
    float*       __restrict__ blk_val,           // [T, 256, kMaxTopK]
    int32_t*     __restrict__ blk_idx,           // [T, 256, kMaxTopK]
    int V,
    const SampleParamsDevice* __restrict__ params,
    const int32_t* __restrict__ token_counts,    // optional [V]
    const int32_t* __restrict__ batch_toks,      // optional [T] ([anchor, d_1, ..., d_{T-1}])
    int32_t apply_batch_pen
) {
    const int t   = blockIdx.y;
    const int b   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    const SampleParamsDevice sp = *params;
    const int K_eff = (sp.temperature <= 0.0f || sp.top_k <= 1)
        ? 1
        : ((sp.top_k > kMaxTopK) ? kMaxTopK : sp.top_k);
    const bool use_pen = (token_counts != nullptr) &&
                         (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f);
    const float* row = Logits + static_cast<size_t>(t) * V;
    const size_t out_base = (static_cast<size_t>(t) * kStage1Blocks + b) * kMaxTopK;

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_win_i;
    __shared__ int32_t sh_intra[16];

    const int n_intra = (use_pen && apply_batch_pen && batch_toks != nullptr && t > 0)
        ? ((t < 16) ? t : 16) : 0;
    if (tid < n_intra) {
        sh_intra[tid] = batch_toks[tid + 1];
    }
    if (n_intra > 0) __syncthreads();

    if (K_eff == 1) {
        float   bv = -1e30f;
        int32_t bi = 0x7fffffff;
        const int stride = kStage1Blocks * 256;
        for (int idx = b * 256 + tid; idx < V; idx += stride) {
            const float v = load_penalized_logit(
                row, token_counts, sh_intra, n_intra, idx, V, use_pen, sp.presence_penalty, sp.frequency_penalty);
            if (better_pair(v, idx, bv, bi)) { bv = v; bi = idx; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_v[wp] = bv; sh_i[wp] = bi; }
        __syncthreads();
        if (tid < 32) {
            float   vv = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t ii = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, vv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, off);
                if (better_pair(ov, oi, vv, ii)) { vv = ov; ii = oi; }
            }
            if (tid == 0) {
                blk_val[out_base] = vv;
                blk_idx[out_base] = ii;
            }
        }
        return;
    }

    // Exact per-block Top-K (K_eff <= 64, V <= 262,144): 4 scalar regs/thread -> 0B stack frame!
    int32_t i0 = b * 256 + tid;
    int32_t i1 = i0 + 65536;
    int32_t i2 = i0 + 131072;
    int32_t i3 = i0 + 196608;
    float v0 = load_penalized_logit(row, token_counts, sh_intra, n_intra, i0, V, use_pen, sp.presence_penalty, sp.frequency_penalty);
    float v1 = load_penalized_logit(row, token_counts, sh_intra, n_intra, i1, V, use_pen, sp.presence_penalty, sp.frequency_penalty);
    float v2 = load_penalized_logit(row, token_counts, sh_intra, n_intra, i2, V, use_pen, sp.presence_penalty, sp.frequency_penalty);
    float v3 = load_penalized_logit(row, token_counts, sh_intra, n_intra, i3, V, use_pen, sp.presence_penalty, sp.frequency_penalty);
    if (i0 >= V) i0 = 0x7fffffff;
    if (i1 >= V) i1 = 0x7fffffff;
    if (i2 >= V) i2 = 0x7fffffff;
    if (i3 >= V) i3 = 0x7fffffff;

    for (int k = 0; k < K_eff; ++k) {
        float   bv = v0;
        int32_t bi = i0;
        if (better_pair(v1, i1, bv, bi)) { bv = v1; bi = i1; }
        if (better_pair(v2, i2, bv, bi)) { bv = v2; bi = i2; }
        if (better_pair(v3, i3, bv, bi)) { bv = v3; bi = i3; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (ln == 0) { sh_v[wp] = bv; sh_i[wp] = bi; }
        __syncthreads();
        if (tid < 32) {
            float   vv = (tid < 8) ? sh_v[tid] : -1e30f;
            int32_t ii = (tid < 8) ? sh_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, vv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, off);
                if (better_pair(ov, oi, vv, ii)) { vv = ov; ii = oi; }
            }
            if (tid == 0) {
                blk_val[out_base + k] = vv;
                blk_idx[out_base + k] = ii;
                sh_win_i = ii;
            }
        }
        __syncthreads();
        const int32_t wi = sh_win_i;
        if (i0 == wi) { v0 = -1e30f; i0 = 0x7fffffff; }
        if (i1 == wi) { v1 = -1e30f; i1 = 0x7fffffff; }
        if (i2 == wi) { v2 = -1e30f; i2 = 0x7fffffff; }
        if (i3 == wi) { v3 = -1e30f; i3 = 0x7fffffff; }
    }
}

static __global__ __launch_bounds__(256, 4)
void dense_sample_stage2_kernel(
    const float*   __restrict__ blk_val, // [T, 256, kMaxTopK]
    const int32_t* __restrict__ blk_idx, // [T, 256, kMaxTopK]
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t*       __restrict__ out_tok, // [T]
    const SampleParamsDevice* __restrict__ params
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wp  = tid >> 5;
    const int ln  = tid & 31;

    const SampleParamsDevice sp = *params;
    const int K_eff = (sp.temperature <= 0.0f || sp.top_k <= 1)
        ? 1
        : ((sp.top_k > kMaxTopK) ? kMaxTopK : sp.top_k);
    const size_t base = (static_cast<size_t>(t) * kStage1Blocks + tid) * kMaxTopK;

    int     cur_k = 0;
    float   cur_v = blk_val[base];
    int32_t cur_i = blk_idx[base];

    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_tid[8];
    __shared__ int32_t sh_win_tid;
    __shared__ float   top_v[kMaxTopK];
    __shared__ int32_t top_i[kMaxTopK];
    __shared__ float   top_prob[kMaxTopK];

    for (int k = 0; k < K_eff; ++k) {
        float   bv = cur_v;
        int32_t bi = cur_i;
        int32_t bt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            const int32_t ot = __shfl_down_sync(0xffffffffu, bt, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bt = ot; }
        }
        if (ln == 0) { sh_v[wp] = bv; sh_i[wp] = bi; sh_tid[wp] = bt; }
        __syncthreads();
        if (tid < 32) {
            float   vv = (tid < 8) ? sh_v[tid]   : -1e30f;
            int32_t ii = (tid < 8) ? sh_i[tid]   : 0x7fffffff;
            int32_t tt = (tid < 8) ? sh_tid[tid] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, vv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, ii, off);
                const int32_t ot = __shfl_down_sync(0xffffffffu, tt, off);
                if (better_pair(ov, oi, vv, ii)) { vv = ov; ii = oi; tt = ot; }
            }
            if (tid == 0) {
                top_v[k] = vv;
                top_i[k] = (ii == 0x7fffffff) ? 0 : ii;
                sh_win_tid = tt;
            }
        }
        __syncthreads();
        if (tid == sh_win_tid) {
            cur_k += 1;
            if (cur_k < K_eff) {
                cur_v = blk_val[base + cur_k];
                cur_i = blk_idx[base + cur_k];
            } else {
                cur_v = -1e30f;
                cur_i = 0x7fffffff;
            }
        }
    }

    if (tid == 0) {
        if (sp.temperature <= 0.0f || K_eff == 1) {
            store_release_sys_s32(&out_tok[t], top_i[0]);
            return;
        }
        const float inv_t = 1.0f / sp.temperature;
        const float v0    = top_v[0];
        float sum_p = 0.0f;
        for (int k = 0; k < K_eff; ++k) {
            const float p = (top_v[k] > -1e29f) ? expf((top_v[k] - v0) * inv_t) : 0.0f;
            top_prob[k] = p;
            sum_p += p;
        }
        const float p_thresh = sp.top_p * sum_p;
        float   cum      = 0.0f;
        float   best_sc  = -1e30f;
        int32_t best_tok = top_i[0];
        const uint32_t abs_pos = static_cast<uint32_t>(pos_ids[t]);
        for (int k = 0; k < K_eff; ++k) {
            if (top_v[k] <= -1e29f) break;
            if (k > 0 && sp.top_p < 1.0f && cum >= p_thresh) break;
            cum += top_prob[k];
            const float sc = (top_v[k] - v0) * inv_t
                           + philox4x32_10_gumbel(sp.seed, abs_pos, static_cast<uint32_t>(top_i[k]));
            if (better_pair(sc, top_i[k], best_sc, best_tok)) {
                best_sc  = sc;
                best_tok = top_i[k];
            }
        }
        store_release_sys_s32(&out_tok[t], best_tok);
    }
}

inline void launch_sample_dev(
    const float* Logits, float* blk_val, int32_t* blk_idx,
    const int32_t* pos_ids, int32_t* out_tok,
    int T, int V,
    const SampleParamsDevice* d_params,
    const int32_t* d_token_counts,
    cudaStream_t stream,
    const int32_t* d_batch_toks = nullptr,
    int32_t apply_batch_pen = 0
) {
    dense_sample_stage1_kernel<<<dim3(kStage1Blocks, T), 256, 0, stream>>>(
        Logits, blk_val, blk_idx, V, d_params, d_token_counts, d_batch_toks, apply_batch_pen);
    dense_sample_stage2_kernel<<<T, 256, 0, stream>>>(
        blk_val, blk_idx, pos_ids, out_tok, d_params);
}

} // namespace dense_sampler

// Forward-compatible C++20 accessors for Muse-Glimmer ModelShape v2 fields
// (bind directly to ModelShape fields when present, with verified ground-truth defaults).
template <typename S>
inline float dh_rms_norm_eps(const S& s) noexcept {
    if constexpr (requires { s.rms_norm_eps; }) return s.rms_norm_eps;
    else return 1e-5f;
}

template <typename S>
inline float dh_post_norm_eps(const S& s) noexcept {
    if constexpr (requires { s.post_norm_eps; }) return s.post_norm_eps;
    else return 1e-8f;
}

template <typename S>
inline bool dh_sandwich_norms(const S& s) noexcept {
    if constexpr (requires { s.sandwich_norms; }) return s.sandwich_norms;
    else return true;
}

template <typename S>
inline bool dh_embed_norm_scaleless(const S& s) noexcept {
    if constexpr (requires { s.embed_norm_scaleless; }) return s.embed_norm_scaleless;
    else return true;
}

template <typename S>
inline float dh_qk_scale_factor(const S& s) noexcept {
    if constexpr (requires { s.qk_scale_factor; }) return s.qk_scale_factor;
    else return 3.87f;
}

template <typename S>
inline float dh_output_multiplier(const S& s) noexcept {
    if constexpr (requires { s.output_multiplier; }) return s.output_multiplier;
    else return 0.19611613513818404f;
}

template <typename S>
inline float dh_final_logit_softcapping(const S& s) noexcept {
    if constexpr (requires { s.final_logit_softcapping; }) return s.final_logit_softcapping;
    else return 20.0f;
}

inline float bf16_bits_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

struct DenseStopFilter {
    const std::vector<std::string>* stops = nullptr;
    size_t max_stop_len = 0;
    std::string pending;
    bool matched = false;

    void init(const std::vector<std::string>& s) {
        stops = &s;
        max_stop_len = 0;
        pending.clear();
        matched = false;
        for (const auto& item : s) {
            if (item.size() > max_stop_len) max_stop_len = item.size();
        }
    }

    bool active() const noexcept { return max_stop_len > 0; }

    bool push(const std::string& piece, const TokenCallback& cb, bool stream_mode,
              std::string& non_stream_acc, bool& client_ok) {
        if (matched) return true;
        if (!active()) {
            if (piece.empty()) return false;
            if (stream_mode) {
                if (!cb(piece)) client_ok = false;
            } else {
                non_stream_acc += piece;
            }
            return false;
        }
        pending += piece;
        size_t best_pos = std::string::npos;
        for (const auto& stp : *stops) {
            if (stp.empty()) continue;
            const size_t p = pending.find(stp);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
            }
        }
        if (best_pos != std::string::npos) {
            if (best_pos > 0) {
                const std::string safe = pending.substr(0, best_pos);
                if (stream_mode) {
                    if (!cb(safe)) client_ok = false;
                } else {
                    non_stream_acc += safe;
                }
            }
            pending.clear();
            matched = true;
            return true;
        }
        const size_t keep = (max_stop_len > 1) ? (max_stop_len - 1) : 0;
        if (pending.size() > keep) {
            const size_t emit_n = pending.size() - keep;
            const std::string safe = pending.substr(0, emit_n);
            pending.erase(0, emit_n);
            if (stream_mode) {
                if (!cb(safe)) client_ok = false;
            } else {
                non_stream_acc += safe;
            }
        }
        return false;
    }

    void flush(const TokenCallback& cb, bool stream_mode, std::string& non_stream_acc, bool& client_ok) {
        if (!matched && !pending.empty()) {
            if (stream_mode) {
                if (client_ok && !cb(pending)) client_ok = false;
            } else {
                non_stream_acc += pending;
            }
            pending.clear();
        }
    }
};

struct DenseLinearView {
    const uint64_t*      q4   = nullptr;
    const uint8_t*       s1   = nullptr;
    const float*         s2   = nullptr;
    const __nv_bfloat16* bf16 = nullptr;
    int N = 0;
    int K = 0;
    bool is_nvfp4() const noexcept { return q4 != nullptr; }
};

struct DenseLmHeadView {
    // Primary: NVFP4
    const uint64_t*      q4   = nullptr;
    const uint8_t*       s1   = nullptr;
    const float*         s2   = nullptr;
    // Fallback: BF16
    const __nv_bfloat16* bf16 = nullptr;
    int V = 0;
    int H = 0;
};

struct DenseEmbedView {
    const uint64_t*      q4   = nullptr;
    const uint8_t*       s1   = nullptr;
    const float*         s2   = nullptr;
    const __nv_bfloat16* bf16 = nullptr;
    int V = 0;
    int H = 0;
};

struct DenseLayerWeights {
    const float* input_norm    = nullptr; // pre-folded FP32 [H]
    const float* post_attn_norm = nullptr; // pre-folded FP32 [H] (nullable if !sandwich_norms)
    const float* pre_ffn_norm  = nullptr; // pre-folded FP32 [H]
    const float* post_ffn_norm = nullptr; // pre-folded FP32 [H] (nullable if !sandwich_norms)
    DenseLinearView qkv_gate;             // [2*Hq*D + 2*Hkv*D, H] (or [Hq*D + 2*Hkv*D, H])
    DenseLinearView o_proj;               // [H, Hq*D]
    DenseLinearView gate_up;              // [2*I, H]
    DenseLinearView down_proj;            // [H, I]
    bool is_swa = true;
    int  swa_idx = -1;
    int  global_idx = -1;
    int  tap_slot = -1;                   // Phase 1B DFlash-2 tap index (0..tap_layers.size()-1, or -1)
};

struct DFlash2Config {
    int n_layers = 0;
    int hidden_size = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 128;
    int swa_window = 2048;
    float rope_theta = 500000.0f;
    float rms_norm_eps = 1e-5f;
    int block_size = 16;
    int32_t mask_token_id = 201818;
    std::vector<int> target_layer_ids;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
};

struct DFlash2LayerWeights {
    const float* input_norm = nullptr;     // FP32 [H] standard `w`
    const float* post_attn_norm = nullptr; // FP32 [H] standard `w`
    const float* q_norm = nullptr;         // FP32 [D] weighted standard `w`
    const float* k_norm = nullptr;         // FP32 [D] weighted standard `w`
    DenseLinearView qkv;                   // [(Hq+2*Hkv)*D, H]
    DenseLinearView kv_slice;              // [2*Hkv*D, H] view into `qkv` rows [Hq*D .. end]
    DenseLinearView o_proj;                // [H, Hq*D]
    DenseLinearView gate_up;               // [2*I, H]
    DenseLinearView down_proj;             // [H, I]
    const __nv_bfloat16* attn_conv_base = nullptr; // [2, 2, H]
    const __nv_bfloat16* attn_conv_proj = nullptr; // [4*G, H]
    const __nv_bfloat16* mlp_conv_base  = nullptr; // [2, 2, H]
    const __nv_bfloat16* mlp_conv_proj  = nullptr; // [4*G, H]
};

struct DFlash2Weights {
    DenseLinearView fc;                             // [H, N_taps * H]
    const float*    hidden_norm = nullptr;          // FP32 [H] standard `w`
    const float*    final_norm  = nullptr;          // FP32 [H] standard `w`
    const __nv_bfloat16* sel_hidden_proj = nullptr; // BF16 [R, H]
    const __nv_bfloat16* sel_pred_cb     = nullptr; // BF16 [V, R]
    const __nv_bfloat16* sel_succ_cb     = nullptr; // BF16 [V, R]
    std::vector<DFlash2LayerWeights> layers;
};

inline DFlash2Config parse_dflash2_config(const OptcReader& rd, const ModelShape& target) {
    JsonVal root;
    if (!parse_json_root_public(rd.metadata_json(), root) || root.kind != JsonVal::JObj) {
        throw std::runtime_error("DFlash-2 metadata JSON must be a valid object");
    }
    const auto* af = root.get("arch_family");
    if (!af || af->kind != JsonVal::JStr || af->str != "muse_dflash2") {
        throw std::runtime_error("Unsupported drafter arch_family for DenseHybridRunner (expected 'muse_dflash2')");
    }
    auto req_int = [&](const char* k) -> int {
        const auto* v = root.get(k);
        if (!v) throw std::runtime_error(std::string("DFlash-2 metadata missing key: ") + k);
        return detail::parse_meta_int(*v, k);
    };
    auto req_f32 = [&](const char* k) -> float {
        const auto* v = root.get(k);
        if (!v) throw std::runtime_error(std::string("DFlash-2 metadata missing key: ") + k);
        return detail::parse_meta_float(*v, k);
    };

    DFlash2Config c;
    c.n_layers          = req_int("n_layers");
    c.hidden_size       = req_int("hidden_size");
    c.intermediate_size = req_int("intermediate_size");
    c.vocab_size        = req_int("vocab_size");
    c.q_heads           = req_int("q_heads");
    c.kv_heads          = req_int("kv_heads");
    c.head_dim          = req_int("head_dim");
    c.swa_window        = req_int("swa_window");
    c.rope_theta        = req_f32("rope_theta");
    c.rms_norm_eps      = req_f32("rms_norm_eps");
    c.block_size        = req_int("block_size");
    c.mask_token_id     = static_cast<int32_t>(req_int("mask_token_id"));
    c.conv_kernel_size  = req_int("conv_kernel_size");
    c.conv_group_size   = req_int("conv_group_size");
    c.selector_rank     = req_int("selector_rank");
    c.selector_top_k    = req_int("selector_top_k");

    const auto* tids = root.get("target_layer_ids");
    if (!tids || tids->kind != JsonVal::JArr || tids->arr.empty()) {
        throw std::runtime_error("DFlash-2 metadata missing non-empty target_layer_ids");
    }
    for (const auto& item : tids->arr) {
        const int lid = detail::parse_meta_int(item, "target_layer_ids[]");
        if (lid < 0 || lid >= target.n_layers) {
            throw std::runtime_error("DFlash-2 target_layer_ids out of range for target model");
        }
        c.target_layer_ids.push_back(lid);
    }

    if (c.hidden_size != target.hidden_size || c.vocab_size != target.vocab_size) {
        throw std::runtime_error("DFlash-2 hidden_size/vocab_size mismatch with target model");
    }
    if (c.head_dim != kernels::kDFlash2HeadDim || c.conv_kernel_size != 2 || c.conv_group_size <= 0 ||
        (c.hidden_size % c.conv_group_size) != 0) {
        throw std::runtime_error("DFlash-2 unsupported head_dim or conv geometry");
    }
    if (c.block_size < 2 || c.block_size > kernels::kDFlash2MaxBlockSize ||
        c.selector_top_k < 1 || c.selector_top_k > kernels::kDFlash2MaxTopK) {
        throw std::runtime_error("DFlash-2 block_size or selector_top_k out of supported range [2..16]/[1..16]");
    }
    if (c.q_heads <= 0 || c.kv_heads <= 0 || (c.q_heads % c.kv_heads) != 0 || c.swa_window <= 0) {
        throw std::runtime_error("DFlash-2 invalid attention geometry");
    }
    return c;
}

struct DensePrefixSnapshot {
    std::vector<int32_t> tokens;
    int seq_len = 0;
    // SWA ring buffers (BF16): [n_swa * 2 * Hkv * swa_window * 128]
    std::vector<uint16_t> swa_kv_bf16;
    // Optional DFlash-2 draft SWA ring buffers (BF16): empty when !has_drafter_
    std::vector<uint16_t> draft_swa_kv_bf16;
    // Global NoPE active pages (ONLY allocated for the active KV mode — 0 leaked BF16 bytes in K8V8/K4V4!)
    int n_global_pages = 0;
    std::vector<uint16_t> global_kv_bf16; // empty unless kv_mode == DENSE_KV_BF16!
    std::vector<uint32_t> global_kv_q;    // empty unless kv_mode == K8V8 or K4V4
    std::vector<float>    global_kv_sc;   // empty unless kv_mode == K8V8 or K4V4
    std::vector<float>    last_logits;    // [V] FP32 exact post-softcap logits for last prompt token
};

class DenseHybridRunner final : public IModelRunner {
public:
    DenseHybridRunner(
        const ServerConfig& cfg,
        std::shared_ptr<ITokenizer> tok,
        std::function<void()> finish_tok_load,
        std::shared_ptr<const IChatTemplate> chat_tmpl,
        const ParsedModelMeta& parsed_meta
    )
        : cfg_(cfg),
          tok_(std::move(tok)),
          chat_tmpl_(std::move(chat_tmpl)),
          shape_(parsed_meta.shape)
    {
        shape_.validate();
        if (shape_.arch_family != ArchFamily::DENSE_HYBRID) {
            throw std::runtime_error("DenseHybridRunner requires ArchFamily::DENSE_HYBRID");
        }
        if (shape_.qsa_head_dim != kernels::kDenseAttnHeadDim) {
            throw std::runtime_error("DenseHybridRunner currently requires head_dim == 128, got " +
                                     std::to_string(shape_.qsa_head_dim));
        }
        if (shape_.vocab_size > 262144) {
            throw std::runtime_error("DenseHybridRunner sampler requires vocab_size <= 262144, got " +
                                     std::to_string(shape_.vocab_size));
        }

        rms_norm_eps_            = dh_rms_norm_eps(shape_);
        post_norm_eps_           = dh_post_norm_eps(shape_);
        sandwich_norms_          = dh_sandwich_norms(shape_);
        embed_norm_scaleless_    = dh_embed_norm_scaleless(shape_);
        qk_scale_factor_         = dh_qk_scale_factor(shape_);
        output_multiplier_       = dh_output_multiplier(shape_);
        final_logit_softcapping_ = dh_final_logit_softcapping(shape_);

        OPTC_CK(cudaGetDeviceProperties(&prop_, 0));
        OPTC_CK(cudaStreamCreateWithFlags(&st_main_, cudaStreamNonBlocking));
        OPTC_CK(cudaEventCreateWithFlags(&ev_step_, cudaEventDisableTiming));

        use_spec_graph_    = optc_muse_spec_graph();
        use_while_decode_  = optc_muse_while_decode();
        while_chunk_steps_ = optc_muse_while_chunk_steps();
        if (cudaHostAlloc(&h_io_mapped_, sizeof(dense_sampler::MappedIoBlock), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_io_mapped_, 0, sizeof(dense_sampler::MappedIoBlock));
            if (cudaHostGetDevicePointer(&d_io_mapped_, h_io_mapped_, 0) == cudaSuccess) {
                mapped_io_ready_ = true;
            } else {
                cudaFreeHost(h_io_mapped_);
                h_io_mapped_ = nullptr;
                d_io_mapped_ = nullptr;
            }
        }
        if (cudaHostAlloc(&h_while_io_mapped_, sizeof(dense_sampler::WhileIoMapped), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_while_io_mapped_, 0, sizeof(dense_sampler::WhileIoMapped));
            if (cudaHostGetDevicePointer(&d_while_io_mapped_, h_while_io_mapped_, 0) == cudaSuccess) {
                while_io_ready_ = true;
            } else {
                cudaFreeHost(h_while_io_mapped_);
                h_while_io_mapped_ = nullptr;
                d_while_io_mapped_ = nullptr;
            }
        }

        // Open container and inspect exact weight footprint
        OptcReader rd(cfg_.model_path);
        std::unique_ptr<OptcReader> draft_rd;
        if (!cfg_.drafter_path.empty()) {
            draft_rd = std::make_unique<OptcReader>(cfg_.drafter_path);
            dflash2_cfg_ = parse_dflash2_config(*draft_rd, shape_);
            has_drafter_ = true;
            n_taps_ = static_cast<int>(dflash2_cfg_.target_layer_ids.size());
        } else {
            n_taps_ = static_cast<int>(shape_.tap_layers.size());
        }

        n_swa_    = shape_.num_swa_layers();
        n_global_ = shape_.num_global_nope_layers();
        if (n_swa_ + n_global_ != shape_.n_layers) {
            throw std::runtime_error("DenseHybridRunner supports SWA and GLOBAL_NOPE layers only");
        }

        // Choose Global NoPE KV storage mode
        if (cfg_.k4v4_only_kv) {
            kv_mode_ = kernels::DENSE_KV_K4V4;
        } else if (cfg_.k8v8_only_kv) {
            kv_mode_ = kernels::DENSE_KV_K8V8;
        } else if (!cfg_.k8v8_only_explicit_off && shape_.n_layers >= 32) {
            // Default K8V8 for full-scale 30B (1M ctx fits easily on 31.84 GiB RTX 5090!)
            kv_mode_ = kernels::DENSE_KV_K8V8;
        } else {
            kv_mode_ = kernels::DENSE_KV_BF16;
        }

        // Determine max context & prefill chunk size
        const int default_ctx = (parsed_meta.default_max_ctx > 0)
            ? parsed_meta.default_max_ctx
            : std::min(shape_.max_context_tokens, 65536);
        max_ctx_ = (cfg_.max_ctx_override > 0) ? cfg_.max_ctx_override : default_ctx;
        if (max_ctx_ < 512) max_ctx_ = 512;
        max_ctx_ = ((max_ctx_ + 511) / 512) * 512;

        max_prefill_chunk_ = (cfg_.prefill_chunk_override > 0)
            ? cfg_.prefill_chunk_override
            : optc_muse_prefill_chunk_default();
        if (max_prefill_chunk_ < 32) max_prefill_chunk_ = 32;
        if (max_prefill_chunk_ > 1024) max_prefill_chunk_ = 1024;
        if (max_prefill_chunk_ > max_ctx_) max_prefill_chunk_ = max_ctx_;

        // Exact weights bytes (including possible BF16 -> FP32 norm promotion)
        auto measure_weights_bytes = [](const OptcReader& r) -> size_t {
            size_t tot = 0;
            for (const auto& ent : r.entries()) {
                size_t nb = static_cast<size_t>(ent.nbytes);
                if (std::string(ent.name).find("norm") != std::string::npos &&
                    ent.format == static_cast<uint8_t>(QuantFormat::BF16)) {
                    nb *= 2;
                }
                tot += (nb + StaticVramArena::kAlign - 1) & ~(StaticVramArena::kAlign - 1);
            }
            return tot;
        };
        size_t weights_bytes = measure_weights_bytes(rd);
        if (has_drafter_) {
            weights_bytes += measure_weights_bytes(*draft_rd);
        }

        // Exact SWA ring buffer bytes (fixed BF16, fits in 96 MiB L2 for 30B!)
        const size_t swa_per_layer_elems =
            static_cast<size_t>(shape_.qsa_kv_heads) * static_cast<size_t>(std::max(1, shape_.swa_window)) * kernels::kDenseAttnHeadDim;
        size_t swa_total_bytes =
            static_cast<size_t>(n_swa_) * 2ULL * ((swa_per_layer_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);
        if (has_drafter_) {
            // Draft 5L SWA-W ring + target SWA B-slot rollback backup (624 KiB on 30B)
            const size_t d_ring_elems =
                static_cast<size_t>(dflash2_cfg_.kv_heads) * static_cast<size_t>(dflash2_cfg_.swa_window) * kernels::kDFlash2HeadDim;
            swa_total_bytes += static_cast<size_t>(dflash2_cfg_.n_layers) * 2ULL *
                ((d_ring_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);
            const size_t bak_elems =
                static_cast<size_t>(dflash2_cfg_.block_size) * static_cast<size_t>(shape_.qsa_kv_heads) * kernels::kDenseAttnHeadDim;
            swa_total_bytes += static_cast<size_t>(n_swa_) * 2ULL *
                ((bak_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);
        }

        // Per-page bytes across ALL Global NoPE layers
        const size_t global_per_page_bytes = compute_global_kv_bytes_per_page();

        // Respect free VRAM / --vram-mb ceiling, scaling prefill chunk (if default) & max_ctx_ down safely if needed
        size_t free_vram = 0, total_vram = 0;
        OPTC_CK(cudaMemGetInfo(&free_vram, &total_vram));
        const size_t vram_cap = (cfg_.vram_mb_override > 0)
            ? (static_cast<size_t>(cfg_.vram_mb_override) << 20)
            : ((free_vram > (1200ULL << 20)) ? (free_vram - (1200ULL << 20)) : (free_vram * 85 / 100));

        // Auto-shrink default prefill chunk (1024 -> 512 -> 256) when a tight --vram-mb cap leaves <1 Global KV page
        size_t scratch_bytes = compute_scratch_bytes(max_prefill_chunk_);
        size_t base_fixed = weights_bytes + swa_total_bytes + scratch_bytes + (48ULL << 20);
        if (cfg_.prefill_chunk_override <= 0) {
            const size_t min_kv = (n_global_ > 0) ? global_per_page_bytes : 0ULL;
            while (max_prefill_chunk_ > 256 && (base_fixed + min_kv) > vram_cap) {
                max_prefill_chunk_ >>= 1;
                scratch_bytes = compute_scratch_bytes(max_prefill_chunk_);
                base_fixed = weights_bytes + swa_total_bytes + scratch_bytes + (48ULL << 20);
            }
        }
        if (base_fixed > vram_cap) {
            throw std::runtime_error("DenseHybridRunner VRAM budget exceeded before KV pool: need " +
                                     std::to_string(base_fixed >> 20) + " MiB, cap " +
                                     std::to_string(vram_cap >> 20) + " MiB");
        }
        int num_pages = (max_ctx_ + 511) / 512;
        if (n_global_ > 0 && global_per_page_bytes > 0) {
            const size_t avail_for_kv = vram_cap - base_fixed;
            const int max_fit_pages = static_cast<int>(avail_for_kv / global_per_page_bytes);
            if (max_fit_pages < 1) {
                throw std::runtime_error("DenseHybridRunner insufficient VRAM for even 1 Global KV page");
            }
            if (num_pages > max_fit_pages) {
                num_pages = max_fit_pages;
                max_ctx_  = num_pages * 512;
            }
        }
        num_global_pages_ = std::max(1, num_pages);

        const size_t arena_bytes =
            base_fixed + static_cast<size_t>(num_global_pages_) * global_per_page_bytes;
        arena_ = std::make_unique<StaticVramArena>(arena_bytes);

        // Load all weights into StaticVramArena
        load_weights(rd);
        if (has_drafter_) {
            load_dflash2_weights(*draft_rd);
        }

        // Allocate SWA ring buffers, Global NoPE paged KV, and execution scratch
        allocate_kv_and_scratch();

        // Finish overlapped tokenizer load before resolving EOS IDs
        if (finish_tok_load) finish_tok_load();
        resolve_eos_tokens();

        // Populate RunnerInfo
        info_.model_id = !cfg_.model_id_override.empty()
            ? cfg_.model_id_override
            : (!shape_.name.empty() ? shape_.name : "Muse-Glimmer-1.5-30B");
        info_.arch_family = "dense_hybrid";
        info_.max_context = max_ctx_;
        info_.vocab_size  = shape_.vocab_size;
        info_.is_gpu_engine = true;
        info_.gpu_label   = prop_.name;
        info_.kv_label    = (kv_mode_ == kernels::DENSE_KV_K4V4) ? "SWA-BF16+Global-K4V4"
                          : (kv_mode_ == kernels::DENSE_KV_K8V8) ? "SWA-BF16+Global-K8V8"
                                                                 : "SWA-BF16+Global-BF16";
        info_.drafter_label = has_drafter_
            ? ("DFlash-2-B" + std::to_string(dflash2_cfg_.block_size))
            : "none";

        printf("[DENSE-HYBRID] Loaded %s (%dL = %d SWA-%d + %d Global-NoPE, H=%d, I=%d, %dQ/%dKV D=128, V=%d) | "
               "KV=%s Drafter=%s max_ctx=%d | Arena=%.1f/%.1f MiB\n",
               info_.model_id.c_str(), shape_.n_layers, n_swa_, shape_.swa_window, n_global_,
               shape_.hidden_size, shape_.dense_intermediate, shape_.qsa_q_heads, shape_.qsa_kv_heads,
               shape_.vocab_size, info_.kv_label.c_str(), info_.drafter_label.c_str(), max_ctx_,
               arena_->used_bytes() / (1024.0 * 1024.0), arena_->capacity_bytes() / (1024.0 * 1024.0));
        fflush(stdout);
    }

    ~DenseHybridRunner() override {
        stop_background_warmup();
        if (st_main_) cudaStreamSynchronize(st_main_);
        if (decode_graph_while_exec_) cudaGraphExecDestroy(decode_graph_while_exec_);
        if (spec_round_graph_exec_) cudaGraphExecDestroy(spec_round_graph_exec_);
        if (spec_round_graph_) cudaGraphDestroy(spec_round_graph_);
        if (decode_graph_t1_mapped_exec_) cudaGraphExecDestroy(decode_graph_t1_mapped_exec_);
        if (decode_graph_t1_mapped_) cudaGraphDestroy(decode_graph_t1_mapped_);
        if (decode_graph_t1_exec_) cudaGraphExecDestroy(decode_graph_t1_exec_);
        if (decode_graph_t1_) cudaGraphDestroy(decode_graph_t1_);
        if (h_while_io_mapped_) cudaFreeHost(h_while_io_mapped_);
        if (h_io_mapped_) cudaFreeHost(h_io_mapped_);
        if (ev_step_) cudaEventDestroy(ev_step_);
        if (st_main_) cudaStreamDestroy(st_main_);
    }

    RunnerInfo info() const override { return info_; }

    std::string health_extra_json() const override {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "\"kv_mode\":\"%s\",\"max_context\":%d,\"vram_used_mb\":%.1f",
                      info_.kv_label.c_str(), max_ctx_,
                      arena_ ? (arena_->used_bytes() / (1024.0 * 1024.0)) : 0.0);
        return std::string(buf);
    }

    std::string telemetry_extra_json() const override {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "\"arch\":\"dense_hybrid\",\"kv_mode\":\"%s\",\"vram_used_mb\":%.1f,\"prefix_cache_entries\":%zu",
                      info_.kv_label.c_str(),
                      arena_ ? (arena_->used_bytes() / (1024.0 * 1024.0)) : 0.0,
                      prefix_cache_.size());
        return std::string(buf);
    }

    void set_live_telemetry_hooks(LiveTelemetryHooks hooks) override {
        hooks_ = hooks;
    }

    void clear_caches_and_reset_sampling() override {
        std::lock_guard<std::mutex> lk(mu_);
        prefix_cache_.clear();
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
        OPTC_CK(cudaStreamSynchronize(st_main_));
    }

    RunnerDiagnostics diagnostics() override {
        std::lock_guard<std::mutex> lk(mu_);
        RunnerDiagnostics d;
        d.k8v8_or_k4v4_only = (kv_mode_ != kernels::DENSE_KV_BF16);
        size_t bf16_snap_bytes = 0;
        for (const auto& entry : prefix_cache_) {
            bf16_snap_bytes += entry.global_kv_bf16.capacity() * sizeof(uint16_t);
        }
        d.leaked_bf16_snapshot_bytes = bf16_snap_bytes;
        return d;
    }

    void start_background_warmup() override {
        // Capture T=1, WHILE (Plain T=1), and DFlash-2 spec round CUDA Graphs eagerly once
        std::lock_guard<std::mutex> lk(mu_);
        ensure_t1_graph_captured();
        if (can_use_while_decode()) {
            ensure_while_graph_captured();
        }
        if (has_drafter_ && use_spec_graph_ && mapped_io_ready_) {
            ensure_spec_round_graph_captured();
        }
    }

    void stop_background_warmup() override {}

    bool verify_graph_determinism(int steps, int replays, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (steps <= 0) steps = 12;
        if (replays <= 1) replays = 10;

        ensure_t1_graph_captured();

        // Build a deterministic 4-token seed prompt inside [0, V-1]
        std::vector<int32_t> seed_prompt = {1, 2, 3, 4};
        for (auto& id : seed_prompt) id %= shape_.vocab_size;

        // Zero KV state, prefill seed prompt, and snapshot exact KV + logits
        reset_kv_and_counts();
        prefill_tokens(seed_prompt.data(), static_cast<int>(seed_prompt.size()), 0);
        DensePrefixSnapshot base_snap = capture_snapshot(seed_prompt, static_cast<int>(seed_prompt.size()));

        // Run greedy T=1 CUDA Graph `steps` times per replay across `replays` replays
        std::vector<int32_t> ref_toks;
        std::vector<uint32_t> ref_logit_bits(static_cast<size_t>(shape_.vocab_size));
        std::vector<uint32_t> cur_logit_bits(static_cast<size_t>(shape_.vocab_size));

        dense_sampler::SampleParamsDevice sp{};
        sp.top_k = 1;
        sp.temperature = 0.0f;
        sp.top_p = 1.0f;
        sp.seed = 0;
        sp.presence_penalty = 0.0f;
        sp.frequency_penalty = 0.0f;
        set_sample_params(sp);

        for (int r = 0; r < replays; ++r) {
            restore_snapshot(base_snap);
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));

            // Sample first token from restored base logits (greedy)
            int32_t cur_tok = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()));
            int cur_pos = static_cast<int>(seed_prompt.size());
            std::vector<int32_t> run_toks;
            run_toks.reserve(static_cast<size_t>(steps));
            run_toks.push_back(cur_tok);

            for (int s = 1; s < steps && cur_pos < max_ctx_ - 1; ++s) {
                cur_tok = run_t1_graphed_step(cur_tok, cur_pos);
                ++cur_pos;
                run_toks.push_back(cur_tok);
            }

            OPTC_CK(cudaStreamSynchronize(st_main_));
            OPTC_CK(cudaMemcpy(cur_logit_bits.data(), d_logits_,
                               static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));

            if (r == 0) {
                ref_toks = run_toks;
                ref_logit_bits = cur_logit_bits;
            } else {
                if (run_toks != ref_toks) {
                    err_out = "DenseHybridRunner graph determinism token mismatch on replay " + std::to_string(r);
                    return false;
                }
                if (std::memcmp(cur_logit_bits.data(), ref_logit_bits.data(),
                                ref_logit_bits.size() * sizeof(uint32_t)) != 0) {
                    err_out = "DenseHybridRunner graph determinism logit diff_bits != 0 on replay " + std::to_string(r);
                    return false;
                }
            }
        }

        // Lever M2-3 (`OPTC_MUSE_WHILE_DECODE=1`): verify 10x CUDA Graph Determinism (`diff_bits == 0`),
        // bit-exact greedy parity vs non-WHILE T=1 (`while_toks == ref_toks` & `logit diff_bits == 0`),
        // AND on-device EOS early-exit inside `cudaGraphCondTypeWhile`!
        if (can_use_while_decode()) {
            ensure_while_graph_captured();
            if (decode_graph_while_exec_ == nullptr) {
                err_out = "DenseHybridRunner WHILE decode graph failed to capture";
                return false;
            }
            const int n_while_steps = static_cast<int>(ref_toks.size()) - 1;
            if (n_while_steps > 0) {
                for (int r = 0; r < replays; ++r) {
                    restore_snapshot(base_snap);
                    OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));

                    int32_t cur_tok = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()));
                    int cur_pos = static_cast<int>(seed_prompt.size());
                    std::vector<int32_t> while_toks;
                    while_toks.reserve(ref_toks.size());
                    while_toks.push_back(cur_tok);

                    int rem = n_while_steps;
                    while (rem > 0) {
                        const int chunk = std::min(rem, while_chunk_steps_);
                        launch_while_chunk(cur_tok, cur_pos, chunk, sp, /*use_pen=*/false, /*enable_eos=*/false);
                        for (int s = 0; s < chunk; ++s) {
                            cur_tok = wait_while_ring_slot(s);
                            ++cur_pos;
                            while_toks.push_back(cur_tok);
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        rem -= chunk;
                    }

                    OPTC_CK(cudaMemcpy(cur_logit_bits.data(), d_logits_,
                                       static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
                    if (while_toks != ref_toks) {
                        err_out = "DenseHybridRunner WHILE parity token mismatch vs non-WHILE T=1 on replay " + std::to_string(r);
                        return false;
                    }
                    if (std::memcmp(cur_logit_bits.data(), ref_logit_bits.data(),
                                    ref_logit_bits.size() * sizeof(uint32_t)) != 0) {
                        err_out = "DenseHybridRunner WHILE parity logit diff_bits != 0 vs non-WHILE T=1 on replay " + std::to_string(r);
                        return false;
                    }
                }

                // Verify on-device EOS early-exit stops at exact step without running trailing steps!
                if (n_while_steps >= 4) {
                    const int32_t target_eos = ref_toks[3];
                    const bool distinct_prefix = (ref_toks[1] != target_eos) && (ref_toks[2] != target_eos);
                    if (distinct_prefix) {
                        restore_snapshot(base_snap);
                        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
                        const int32_t tok0 = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()));
                        const int32_t pos0 = static_cast<int32_t>(seed_prompt.size());
                        launch_while_chunk(tok0, pos0, n_while_steps, sp, /*use_pen=*/false,
                                           /*enable_eos=*/true, /*eos_override=*/target_eos);
                        for (int s = 0; s < 3; ++s) {
                            const int32_t got = wait_while_ring_slot(s);
                            if (got != ref_toks[static_cast<size_t>(s + 1)]) {
                                OPTC_CK(cudaStreamSynchronize(st_main_));
                                err_out = "DenseHybridRunner WHILE EOS early-exit token mismatch at step " + std::to_string(s);
                                return false;
                            }
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        dense_sampler::WhileControlDevice h_ctrl{};
                        OPTC_CK(cudaMemcpy(&h_ctrl, d_while_ctrl_, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
                        if (h_ctrl.steps_executed != 3u) {
                            err_out = "DenseHybridRunner WHILE EOS early-exit expected steps_executed==3, got " +
                                      std::to_string(h_ctrl.steps_executed);
                            return false;
                        }
                    }
                }

                printf("  [PASS M2-3 WHILE] %dx CUDA Graph Determinism + Bit-Exact Greedy Parity vs T=1 (diff_bits == 0, chunk=%d)\n",
                       replays, while_chunk_steps_);
                fflush(stdout);
            }
        }

        // When DFlash-2 drafter is attached, ALSO verify:
        //   (a) 10x CUDA Graph determinism of the DFlash-2 draft block forward (`diff_bits == 0`), AND
        //   (b) 100% Exact Lossless Greedy Parity (DFlash-2 B-speculative == plain T=1 target across SWA wraparound)!
        if (has_drafter_) {
            const int spec_steps = std::max(steps, 24);
            // Reference plain T=1 greedy trajectory (`spec_steps` tokens)
            restore_snapshot(base_snap);
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
            int32_t t1_tok = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
            int t1_pos = static_cast<int>(seed_prompt.size());
            std::vector<int32_t> plain_toks;
            plain_toks.reserve(static_cast<size_t>(spec_steps));
            plain_toks.push_back(t1_tok);
            for (int s = 1; s < spec_steps && t1_pos < max_ctx_ - 1; ++s) {
                t1_tok = run_t1_graphed_step(t1_tok, t1_pos);
                ++t1_pos;
                plain_toks.push_back(t1_tok);
            }

            // 10x CUDA Graph Determinism on DFlash-2 draft block forward
            restore_snapshot(base_snap);
            const int B_test = std::min(dflash2_cfg_.block_size, max_ctx_ - static_cast<int>(seed_prompt.size()));
            const int32_t anchor0 = plain_toks[0];
            const int32_t pos0    = static_cast<int32_t>(seed_prompt.size());
            OPTC_CK(cudaMemcpyAsync(d_draft_anchor_tok_, &anchor0, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_draft_anchor_pos_, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaStreamSynchronize(st_main_));

            cudaGraph_t dg = nullptr;
            cudaGraphExec_t dge = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
            run_dflash2_draft_block_device(B_test, 0.0f, 0);
            OPTC_CK(cudaStreamEndCapture(st_main_, &dg));
            OPTC_CK(cudaGraphInstantiate(&dge, dg, 0));

            std::vector<int32_t> dref_toks(static_cast<size_t>(B_test)), dcur_toks(static_cast<size_t>(B_test));
            for (int r = 0; r < replays; ++r) {
                OPTC_CK(cudaGraphLaunch(dge, st_main_));
                OPTC_CK(cudaStreamSynchronize(st_main_));
                OPTC_CK(cudaMemcpy(dcur_toks.data(), d_draft_block_toks_,
                                   static_cast<size_t>(B_test) * sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (r == 0) dref_toks = dcur_toks;
                else if (dcur_toks != dref_toks) {
                    cudaGraphExecDestroy(dge);
                    cudaGraphDestroy(dg);
                    err_out = "DFlash-2 draft block 10x CUDA Graph determinism mismatch on replay " + std::to_string(r);
                    return false;
                }
            }
            OPTC_CK(cudaGraphExecDestroy(dge));
            OPTC_CK(cudaGraphDestroy(dg));

            // Exact Lossless Greedy Parity: DFlash-2 B-speculative vs plain T=1 (`spec_steps` tokens!)
            restore_snapshot(base_snap);
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
            int32_t sp_anchor = sample_current_logits_greedy(static_cast<int>(seed_prompt.size()) - 1);
            int sp_pos = static_cast<int>(seed_prompt.size());
            std::vector<int32_t> spec_toks;
            spec_toks.reserve(static_cast<size_t>(spec_steps));
            spec_toks.push_back(sp_anchor);

            int sp_rounds = 0, sp_acc = 0;
            while (static_cast<int>(spec_toks.size()) < spec_steps && sp_pos < max_ctx_ - 1) {
                const int B_eff = std::min(dflash2_cfg_.block_size, max_ctx_ - sp_pos);
                const int rem = spec_steps - static_cast<int>(spec_toks.size());
                if (B_eff < 2 || rem < 2) {
                    sp_anchor = run_t1_graphed_step(sp_anchor, sp_pos);
                    ++sp_pos;
                    spec_toks.push_back(sp_anchor);
                    continue;
                }
                int32_t h_draft[kernels::kDFlash2MaxBlockSize];
                int32_t h_pred[kernels::kDFlash2MaxBlockSize];
                int accepted_draft = 0;
                run_dflash2_spec_round(
                    sp_anchor, sp_pos, B_eff, /*temp=*/0.0f, /*seed=*/0, /*use_pen=*/false,
                    h_draft, h_pred, accepted_draft);
                ++sp_rounds;
                sp_acc += accepted_draft;
                const int n_commit = accepted_draft + 1;
                for (int j = 0; j < n_commit && static_cast<int>(spec_toks.size()) < spec_steps; ++j) {
                    spec_toks.push_back(h_pred[j]);
                }
                if (static_cast<int>(spec_toks.size()) < spec_steps) {
                    update_dflash2_ctx_kv(n_commit);
                    sp_pos += n_commit;
                    sp_anchor = h_pred[accepted_draft];
                }
            }
            if (spec_toks != plain_toks) {
                size_t first_diff = 0;
                while (first_diff < spec_toks.size() && first_diff < plain_toks.size() &&
                       spec_toks[first_diff] == plain_toks[first_diff]) ++first_diff;
                err_out = "DFlash-2 lossless greedy parity mismatch at step " + std::to_string(first_diff) +
                          " (spec=" + std::to_string(first_diff < spec_toks.size() ? spec_toks[first_diff] : -1) +
                          " vs T1=" + std::to_string(first_diff < plain_toks.size() ? plain_toks[first_diff] : -1) + ")";
                return false;
            }
            printf("  [PASS DFLASH-2] %dx Draft Graph Determinism + %d-Step Lossless Greedy Parity (rounds=%d acc=%d -> 100%% exact vs T=1)\n",
                   replays, spec_steps, sp_rounds, sp_acc);
            fflush(stdout);
        }

        // Clean state after verification
        reset_kv_and_counts();
        printf("  [PASS 11/11] DenseHybridRunner %dx CUDA Graph Determinism (%d steps -> diff_bits == 0)\n",
               replays, steps);
        fflush(stdout);
        return true;
    }

    GenerateStats generate(const GenerateRequest& req, TokenCallback cb) override {
        std::lock_guard<std::mutex> lk(mu_);
        GenerateStats st;

        // 1. Format chat prompt and tokenize (no double-BOS: chat template emits BOS if needed)
        const std::string prompt_text = chat_tmpl_->format_prompt(
            req.messages, req.enable_thinking, req.tools_json);
        std::vector<int32_t> prompt_ids = tok_->encode(prompt_text);
        if (prompt_ids.empty()) {
            prompt_ids.push_back(0);
        }
        const int prompt_n = static_cast<int>(prompt_ids.size());
        if (prompt_n >= max_ctx_) {
            throw std::invalid_argument(
                "Prompt length (" + std::to_string(prompt_n) +
                ") exceeds max_context (" + std::to_string(max_ctx_) + ")");
        }
        st.prompt_tokens = prompt_n;

        // 2. Resolve effective sampling parameters (request overrides -> ServerConfig defaults)
        const float eff_temp  = req.has_temperature ? req.temperature : cfg_.default_temperature;
        const float eff_top_p = req.has_top_p       ? req.top_p       : cfg_.default_top_p;
        const int   eff_top_k = std::min(req.has_top_k ? req.top_k : cfg_.default_top_k, dense_sampler::kMaxTopK);
        const float eff_pres  = req.has_presence_penalty  ? req.presence_penalty  : cfg_.default_presence_penalty;
        const float eff_freq  = req.has_frequency_penalty ? req.frequency_penalty : cfg_.default_frequency_penalty;
        const uint64_t eff_seed = req.seed;

        dense_sampler::SampleParamsDevice sp{};
        sp.top_k             = (eff_temp <= 0.0f) ? 1 : std::max(1, eff_top_k);
        sp.temperature       = (eff_temp < 0.0f) ? 0.0f : eff_temp;
        sp.top_p             = std::max(0.01f, std::min(1.0f, eff_top_p));
        sp.seed              = eff_seed;
        sp.presence_penalty  = eff_pres;
        sp.frequency_penalty = eff_freq;

        ensure_t1_graph_captured();
        if (can_use_while_decode()) {
            ensure_while_graph_captured();
        }
        if (has_drafter_ && use_spec_graph_ && mapped_io_ready_) {
            ensure_spec_round_graph_captured();
        }

        // 3. Prefix cache lookup (exact match or longest cached prefix!)
        auto t_pre0 = std::chrono::steady_clock::now();
        int best_idx = -1;
        int best_lcp = 0;
        for (int idx = 0; idx < static_cast<int>(prefix_cache_.size()); ++idx) {
            const auto& e = prefix_cache_[idx];
            if (e.seq_len <= prompt_n && e.seq_len > best_lcp) {
                bool match = true;
                for (int k = 0; k < e.seq_len; ++k) {
                    if (e.tokens[k] != prompt_ids[k]) { match = false; break; }
                }
                if (match) {
                    best_lcp = e.seq_len;
                    best_idx = idx;
                }
            }
        }

        // Always reset per-request token counts (Check 9 cross-request isolation!)
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));

        int cache_n = 0;
        if (best_idx >= 0) {
            restore_snapshot(prefix_cache_[best_idx]);
            cache_n = prefix_cache_[best_idx].seq_len;
            if (cache_n < prompt_n) {
                prefill_tokens(prompt_ids.data() + cache_n, prompt_n - cache_n, cache_n);
            }
        } else {
            reset_kv_only();
            prefill_tokens(prompt_ids.data(), prompt_n, 0);
        }

        // Save snapshot for this prompt (enables Check 5 warm hit & multi-turn reuse!)
        if (best_idx < 0 || cache_n < prompt_n) {
            store_snapshot(capture_snapshot(prompt_ids, prompt_n));
        }

        OPTC_CK(cudaStreamSynchronize(st_main_));
        auto t_pre1 = std::chrono::steady_clock::now();
        st.cache_n    = cache_n;
        st.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
        hooks_.emit_prefill(prompt_n, cache_n);

        // 4. Upload per-request sampling params & sample first generated token from prompt logits
        set_sample_params(sp);

        const int max_gen = std::max(1, std::min(req.max_tokens, max_ctx_ - prompt_n));
        int32_t next_tok = sample_current_logits_dev(prompt_n - 1);

        DenseStopFilter stop_filter;
        stop_filter.init(req.stop);
        std::string non_stream_acc;
        std::string utf8_carry;
        bool client_ok = true;

        auto t_dec0 = std::chrono::steady_clock::now();
        int cur_pos = prompt_n;
        int emitted = 0;
        st.finish_reason = "length";
        const bool use_pen = (eff_pres != 0.0f || eff_freq != 0.0f);

        auto emit_token = [&](int32_t tok) -> bool {
            if (is_eos_token(tok)) {
                st.finish_reason = "stop";
                return false;
            }
            ++emitted;
            hooks_.emit_tokens(1);
            const std::string piece = tok_->decode_stream_piece(tok, utf8_carry);
            const bool hit_stop = stop_filter.push(piece, cb, req.stream, non_stream_acc, client_ok);
            if (hit_stop || (req.stream && !client_ok)) {
                st.finish_reason = "stop";
                return false;
            }
            return true;
        };

        if (!has_drafter_) {
            if (emit_token(next_tok)) {
                const int max_steps = std::min(max_gen - 1, std::max(0, (max_ctx_ - 1) - cur_pos));
                if (max_steps > 0 && can_use_while_decode() && decode_graph_while_exec_ != nullptr) {
                    int32_t cur_tok = next_tok;
                    int rem_steps   = max_steps;
                    bool stop_early = false;
                    while (rem_steps > 0 && !stop_early) {
                        const int chunk_steps = std::min(rem_steps, while_chunk_steps_);
                        launch_while_chunk(cur_tok, cur_pos, chunk_steps, sp, use_pen, /*enable_eos=*/true);
                        for (int s = 0; s < chunk_steps; ++s) {
                            const int32_t tok = wait_while_ring_slot(s);
                            ++cur_pos;
                            cur_tok = tok;
                            if (is_eos_token(tok) || tok < 0 || tok >= shape_.vocab_size) {
                                // On-device WHILE epilogue already cleared handle -> exits cleanly!
                                st.finish_reason = "stop";
                                stop_early = true;
                                break;
                            }
                            bool keep_going = false;
                            try {
                                keep_going = emit_token(tok);
                            } catch (...) {
                                signal_while_host_cancel();
                                (void)cudaStreamSynchronize(st_main_);
                                throw;
                            }
                            if (!keep_going) {
                                signal_while_host_cancel();
                                stop_early = true;
                                break;
                            }
                        }
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        rem_steps -= chunk_steps;
                    }
                } else {
                    for (int step = 0; step < max_steps; ++step) {
                        next_tok = run_t1_graphed_step(next_tok, cur_pos, use_pen);
                        ++cur_pos;
                        if (!emit_token(next_tok)) break;
                    }
                }
            }
        } else {
            // Phase 1B: Exact Lossless DFlash-2 B-Token Speculative Decode (Greedy + Stochastic + Penalties!)
            int32_t anchor = next_tok;
            if (emit_token(anchor)) {
                while (emitted < max_gen && cur_pos < max_ctx_ - 1) {
                    const int B_eff = std::min(dflash2_cfg_.block_size, max_ctx_ - cur_pos);
                    const int rem   = max_gen - emitted;
                    if (B_eff < 2 || rem < 2) {
                        anchor = run_t1_graphed_step(anchor, cur_pos, use_pen);
                        ++cur_pos;
                        if (!emit_token(anchor)) break;
                        continue;
                    }

                    int32_t h_draft[kernels::kDFlash2MaxBlockSize];
                    int32_t h_pred[kernels::kDFlash2MaxBlockSize];
                    int accepted_draft = 0;
                    run_dflash2_spec_round(
                        anchor, cur_pos, B_eff, sp.temperature, sp.seed, use_pen,
                        h_draft, h_pred, accepted_draft);

                    const int n_commit = accepted_draft + 1;
                    st.spec_rounds   += 1;
                    st.spec_drafted  += (B_eff - 1);
                    st.spec_accepted += accepted_draft;

                    bool keep_going = true;
                    for (int j = 0; j < n_commit; ++j) {
                        if (emitted >= max_gen) { keep_going = false; break; }
                        st.spec_emitted += 1;
                        if (!emit_token(h_pred[j])) { keep_going = false; break; }
                    }
                    if (!keep_going || emitted >= max_gen || cur_pos + n_commit >= max_ctx_ - 1) {
                        break;
                    }

                    // Update token counts for accepted draft tokens h_draft[1..accepted_draft]
                    // (anchor was counted before verify; new anchor h_pred[accepted_draft] will be counted next round!)
                    if (use_pen && accepted_draft > 0) {
                        OPTC_CK(cudaMemcpyAsync(d_draft_pen_tmp_, &h_draft[1],
                                                static_cast<size_t>(accepted_draft) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, st_main_));
                        dense_sampler::dense_increment_token_counts_kernel<<<1, 32, 0, st_main_>>>(
                            d_token_counts_, d_draft_pen_tmp_, accepted_draft, shape_.vocab_size);
                    }
                    // Commit ONLY accepted target taps 0..n_commit-1 into DFlash-2 draft SWA context KV!
                    update_dflash2_ctx_kv(n_commit);
                    cur_pos += n_commit;
                    anchor   = h_pred[accepted_draft];
                }
            }
        }

        if (!utf8_carry.empty() && !stop_filter.matched) {
            stop_filter.push(utf8_carry, cb, req.stream, non_stream_acc, client_ok);
            utf8_carry.clear();
        }
        stop_filter.flush(cb, req.stream, non_stream_acc, client_ok);
        if (!req.stream && !non_stream_acc.empty()) {
            cb(non_stream_acc);
        }

        auto t_dec1 = std::chrono::steady_clock::now();
        st.completion_tokens = emitted;
        st.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        return st;
    }

private:
    size_t compute_global_kv_bytes_per_page() const noexcept {
        if (n_global_ <= 0) return 0;
        const size_t hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        size_t per_layer = 0;
        if (kv_mode_ == kernels::DENSE_KV_BF16) {
            per_layer = 2ULL * hkv * 512ULL * kernels::kDenseAttnHeadDim * sizeof(__nv_bfloat16);
        } else if (kv_mode_ == kernels::DENSE_KV_K8V8) {
            const size_t q_bytes  = hkv * 128ULL * 256ULL * sizeof(uint32_t); // 1024 B/blk
            const size_t sc_bytes = hkv * 128ULL * 8ULL * sizeof(float);
            per_layer = ((q_bytes + 255ULL) & ~255ULL) + ((sc_bytes + 255ULL) & ~255ULL);
        } else {
            const size_t q_bytes  = hkv * 128ULL * 128ULL * sizeof(uint32_t); // 512 B/blk
            const size_t sc_bytes = hkv * 128ULL * 8ULL * sizeof(float);
            per_layer = ((q_bytes + 255ULL) & ~255ULL) + ((sc_bytes + 255ULL) & ~255ULL);
        }
        return static_cast<size_t>(n_global_) * ((per_layer + 255ULL) & ~255ULL);
    }

    size_t compute_prequant_k_max() const noexcept {
        size_t K_max = std::max<size_t>(shape_.hidden_size, shape_.dense_intermediate);
        if (has_drafter_) {
            K_max = std::max(K_max, static_cast<size_t>(n_taps_) * static_cast<size_t>(shape_.hidden_size));
            K_max = std::max(K_max, static_cast<size_t>(dflash2_cfg_.intermediate_size));
        }
        return K_max;
    }

    // Reusable pre-quantized NVFP4 activation scratch for Wave M2-1 prefill TC:
    //   2-term Q4 (`T * K_max` bytes) + 2-term UE4M3 S1 (`T * K_max / 8` bytes) + 64 KiB scale/align headroom
    //   (~22 MiB plain 30B @ T=1024, ~37 MiB with DFlash-2 tap fc; fully accounted in `--vram-mb`!)
    size_t compute_prequant_scratch_bytes(int max_T) const noexcept {
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        const size_t T     = static_cast<size_t>(max_T);
        const size_t K_max = compute_prequant_k_max();
        const size_t q4_bytes = align256(T * K_max);
        const size_t s1_bytes = align256(T * ((K_max + 7ULL) / 8ULL));
        return q4_bytes + s1_bytes + (64ULL << 10);
    }

    size_t compute_scratch_bytes(int max_T) const noexcept {
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        const size_t T    = static_cast<size_t>(max_T);
        const size_t H    = static_cast<size_t>(shape_.hidden_size);
        const size_t I    = static_cast<size_t>(shape_.dense_intermediate);
        const size_t C_q  = static_cast<size_t>(shape_.qsa_q_heads) * kernels::kDenseAttnHeadDim;
        const size_t C_kv = static_cast<size_t>(shape_.qsa_kv_heads) * kernels::kDenseAttnHeadDim;
        const size_t C_qkvg = shape_.attn_output_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);
        const size_t V    = static_cast<size_t>(shape_.vocab_size);
        const size_t max_splits = static_cast<size_t>(kernels::kDenseAttnGlobalSplits);

        size_t tot = 0;
        tot += align256(T * H * sizeof(__nv_bfloat16)) * 3;          // dH, dX, dSubOut
        tot += align256(T * C_qkvg * sizeof(__nv_bfloat16));         // dQkvg
        tot += align256(T * C_q * sizeof(__nv_bfloat16)) * 2;        // dQScratch, dAttnOut
        tot += align256(T * C_kv * sizeof(__nv_bfloat16)) * 2;       // dKChunk, dVChunk (Lock #4!)
        tot += align256(T * (2 * I) * sizeof(__nv_bfloat16));        // dGateUp
        tot += align256(T * I * sizeof(__nv_bfloat16));              // dMlpMid
        tot += align256(compute_prequant_scratch_bytes(max_T));      // prequant_scratch_ (M2-1!)
        tot += align256(kernels::nvfp4_t16_m2_splitk_y_part_bytes(16, 16384)); // d_splitk_y_part_ (M2-2a!)
        tot += align256(2048ULL * sizeof(uint32_t));                           // d_splitk_done_ctr_ (M2-2a!)
        tot += align256(16ULL * shape_.qsa_q_heads * max_splits * sizeof(float)) * 2; // part_m, part_l
        tot += align256(16ULL * shape_.qsa_q_heads * max_splits * kernels::kDenseAttnHeadDim * sizeof(float)); // part_o
        tot += align256(16ULL * V * sizeof(float));                  // dLogits (up to T=16 for DFlash-2!)
        tot += align256(16ULL * 256ULL * dense_sampler::kMaxTopK * sizeof(float));
        tot += align256(16ULL * 256ULL * dense_sampler::kMaxTopK * sizeof(int32_t));
        tot += align256(V * sizeof(int32_t));                        // dTokenCounts
        tot += align256(T * sizeof(int32_t)) * 2;                    // dTokIn, dPosIds
        tot += align256(static_cast<size_t>((max_ctx_ + 511) / 512) * sizeof(int32_t)); // dPageTable
        if (has_drafter_) {
            const size_t B = static_cast<size_t>(dflash2_cfg_.block_size);
            const size_t T_tap = std::max(T, B);
            const size_t Hq_d  = static_cast<size_t>(dflash2_cfg_.q_heads);
            const size_t Hkv_d = static_cast<size_t>(dflash2_cfg_.kv_heads);
            const size_t I_d   = static_cast<size_t>(dflash2_cfg_.intermediate_size);
            const size_t G_d   = H / static_cast<size_t>(dflash2_cfg_.conv_group_size);
            const size_t R_d   = static_cast<size_t>(dflash2_cfg_.selector_rank);
            tot += align256(T_tap * static_cast<size_t>(n_taps_) * H * sizeof(__nv_bfloat16)); // d_tap_buf_
            tot += align256(T_tap * H * sizeof(__nv_bfloat16)) * 2;                            // d_draft_ctx_proj_, d_draft_ctx_
            tot += align256(T_tap * 2ULL * Hkv_d * kernels::kDFlash2HeadDim * sizeof(__nv_bfloat16)); // d_draft_ctx_kv_
            tot += align256(B * H * sizeof(__nv_bfloat16)) * 3;                                // d_draft_h_, d_draft_x_, d_draft_conv_out_
            tot += align256(B * 4ULL * G_d * sizeof(__nv_bfloat16));                           // d_draft_delta_
            tot += align256(B * (Hq_d + 2ULL * Hkv_d) * kernels::kDFlash2HeadDim * sizeof(__nv_bfloat16)); // d_draft_qkv_
            tot += align256(B * Hq_d * kernels::kDFlash2HeadDim * sizeof(__nv_bfloat16)) * 2;  // d_draft_q_, d_draft_attn_out_
            tot += align256(B * Hkv_d * kernels::kDFlash2HeadDim * sizeof(__nv_bfloat16)) * 2; // d_draft_k_blk_, d_draft_v_blk_
            tot += align256(B * 2ULL * I_d * sizeof(__nv_bfloat16));                           // d_draft_gate_up_
            tot += align256(B * I_d * sizeof(__nv_bfloat16));                                  // d_draft_mlp_mid_
            tot += align256(B * R_d * sizeof(__nv_bfloat16));                                  // d_draft_z_
            tot += align256(B * 256ULL * kernels::kDFlash2MaxTopK * sizeof(float));            // d_draft_topk_val_
            tot += align256(B * 256ULL * kernels::kDFlash2MaxTopK * sizeof(int32_t));          // d_draft_topk_idx_
            tot += align256(B * kernels::kDFlash2MaxTopK * sizeof(float));                     // d_draft_cand_unary_
            tot += align256(B * kernels::kDFlash2MaxTopK * sizeof(int32_t));                   // d_draft_cand_ids_
        } else if (n_taps_ > 0) {
            tot += align256(static_cast<size_t>(n_taps_) * 16ULL * H * sizeof(__nv_bfloat16));
        }
        tot += 4ULL << 20; // misc tiny structs
        return tot;
    }

    template <typename T>
    const T* upload_raw(OptcReader& rd, const std::string& name) {
        auto raw = rd.read_tensor(name, /*verify_checksum=*/true);
        T* dst = reinterpret_cast<T*>(arena_->alloc_typed<uint8_t>(raw.size()));
        OPTC_CK(cudaMemcpy(dst, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        return dst;
    }

    // Lock #2: FP32 norm tensors are ALWAYS pre-folded (upload directly);
    // BF16 norm fallback promotes to FP32 with optional `(1.0f + float(w))` on host (0 ULP loss!).
    const float* upload_norm_f32(OptcReader& rd, const std::string& name, bool add_one_if_bf16) {
        const auto& ent = rd.entry(name);
        auto raw = rd.read_tensor(name, /*verify_checksum=*/true);
        if (ent.format == static_cast<uint8_t>(QuantFormat::FP32)) {
            float* dst = reinterpret_cast<float*>(arena_->alloc_typed<uint8_t>(raw.size()));
            OPTC_CK(cudaMemcpy(dst, raw.data(), raw.size(), cudaMemcpyHostToDevice));
            return dst;
        }
        if (ent.format == static_cast<uint8_t>(QuantFormat::BF16)) {
            const size_t n = raw.size() / sizeof(uint16_t);
            std::vector<float> f32(n);
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            const float off = add_one_if_bf16 ? 1.0f : 0.0f;
            for (size_t i = 0; i < n; ++i) f32[i] = off + bf16_bits_to_f32(src[i]);
            float* dst = arena_->alloc_typed<float>(n);
            OPTC_CK(cudaMemcpy(dst, f32.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            return dst;
        }
        throw std::runtime_error("Unsupported norm tensor format for " + name);
    }

    DenseLinearView upload_linear(OptcReader& rd, const std::string& prefix, int N, int K) {
        DenseLinearView v;
        v.N = N;
        v.K = K;
        if (rd.has(prefix + ".q4")) {
            v.q4 = upload_raw<uint64_t>(rd, prefix + ".q4");
            v.s1 = upload_raw<uint8_t>(rd,  prefix + ".s1");
            v.s2 = upload_raw<float>(rd,    prefix + ".s2");
        } else if (rd.has(prefix + ".weight")) {
            v.bf16 = upload_raw<__nv_bfloat16>(rd, prefix + ".weight");
        } else {
            throw std::runtime_error("Missing dense linear tensor: " + prefix);
        }
        return v;
    }

    void load_weights(OptcReader& rd) {
        const int H    = shape_.hidden_size;
        const int I    = shape_.dense_intermediate;
        const int V    = shape_.vocab_size;
        const int C_q  = shape_.qsa_q_heads * kernels::kDenseAttnHeadDim;
        const int C_kv = shape_.qsa_kv_heads * kernels::kDenseAttnHeadDim;
        const int C_qkvg = shape_.attn_output_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);

        // Embeddings (RAW un-normed NVFP4 primary, BF16 fallback)
        embed_.V = V;
        embed_.H = H;
        if (rd.has("embed_tokens.q4")) {
            embed_.q4 = upload_raw<uint64_t>(rd, "embed_tokens.q4");
            embed_.s1 = upload_raw<uint8_t>(rd,  "embed_tokens.s1");
            embed_.s2 = upload_raw<float>(rd,    "embed_tokens.s2");
        } else {
            embed_.bf16 = upload_raw<__nv_bfloat16>(rd, "embed_tokens.weight");
        }

        // Final norm: ALWAYS STANDARD `w` (NO +1.0!)
        final_norm_w_ = upload_norm_f32(rd, "final_norm.weight", /*add_one_if_bf16=*/false);

        // LM Head: NVFP4 primary, BF16 fallback (INT6-g32 fails loud)
        lm_head_.V = V;
        lm_head_.H = H;
        if (rd.has("lm_head.q4")) {
            lm_head_.q4 = upload_raw<uint64_t>(rd, "lm_head.q4");
            lm_head_.s1 = upload_raw<uint8_t>(rd,  "lm_head.s1");
            lm_head_.s2 = upload_raw<float>(rd,    "lm_head.s2");
        } else if (rd.has("lm_head.qlo")) {
            throw std::runtime_error(
                "DenseHybridRunner does not support INT6-g32 lm_head; pack lm_head as NVFP4 (default) or BF16");
        } else {
            lm_head_.bf16 = upload_raw<__nv_bfloat16>(rd, "lm_head.weight");
        }

        // 52 Decoder Layers
        const bool per_layer_add_one = (shape_.norm_type == NormType::ONE_PLUS_W);
        layers_.resize(static_cast<size_t>(shape_.n_layers));
        int swa_c = 0;
        int glob_c = 0;
        for (int i = 0; i < shape_.n_layers; ++i) {
            auto& L = layers_[i];
            const std::string p = "layers." + std::to_string(i);
            L.input_norm   = upload_norm_f32(rd, p + ".input_layernorm.weight", per_layer_add_one);
            L.pre_ffn_norm = upload_norm_f32(rd, p + ".pre_feedforward_layernorm.weight", per_layer_add_one);
            if (sandwich_norms_ && rd.has(p + ".post_attention_layernorm.weight")) {
                L.post_attn_norm = upload_norm_f32(rd, p + ".post_attention_layernorm.weight", per_layer_add_one);
            }
            if (sandwich_norms_ && rd.has(p + ".post_feedforward_layernorm.weight")) {
                L.post_ffn_norm = upload_norm_f32(rd, p + ".post_feedforward_layernorm.weight", per_layer_add_one);
            }
            L.qkv_gate  = upload_linear(rd, p + ".attn.qkv_gate", C_qkvg, H);
            L.o_proj    = upload_linear(rd, p + ".attn.o_proj",   H, C_q);
            L.gate_up   = upload_linear(rd, p + ".mlp.gate_up",   2 * I, H);
            L.down_proj = upload_linear(rd, p + ".mlp.down_proj", H, I);

            L.is_swa = (shape_.layer_types[i] == LayerType::SWA);
            if (L.is_swa) L.swa_idx = swa_c++;
            else          L.global_idx = glob_c++;

            L.tap_slot = -1;
            const auto& tap_list = has_drafter_ ? dflash2_cfg_.target_layer_ids : shape_.tap_layers;
            for (int ts = 0; ts < static_cast<int>(tap_list.size()); ++ts) {
                if (tap_list[ts] == i) { L.tap_slot = ts; break; }
            }
        }
    }

    void load_dflash2_weights(OptcReader& drd) {
        const int H     = dflash2_cfg_.hidden_size;
        const int I     = dflash2_cfg_.intermediate_size;
        const int Hq    = dflash2_cfg_.q_heads;
        const int Hkv   = dflash2_cfg_.kv_heads;
        const int D     = dflash2_cfg_.head_dim;
        const int C_q   = Hq * D;
        const int C_kv  = Hkv * D;
        const int C_qkv = C_q + 2 * C_kv;

        // ALL DFlash-2 norms are STANDARD `w` FP32 (NO +1.0!)
        dflash2_w_.fc          = upload_linear(drd, "fc", H, n_taps_ * H);
        dflash2_w_.hidden_norm = upload_norm_f32(drd, "hidden_norm.weight", /*add_one_if_bf16=*/false);
        dflash2_w_.final_norm  = upload_norm_f32(drd, "final_norm.weight",  /*add_one_if_bf16=*/false);

        dflash2_w_.sel_hidden_proj = upload_raw<__nv_bfloat16>(drd, "candidate_selector.hidden_projection");
        dflash2_w_.sel_pred_cb     = upload_raw<__nv_bfloat16>(drd, "candidate_selector.predecessor_codebook");
        dflash2_w_.sel_succ_cb     = upload_raw<__nv_bfloat16>(drd, "candidate_selector.successor_codebook");

        dflash2_w_.layers.resize(static_cast<size_t>(dflash2_cfg_.n_layers));
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            auto& DL = dflash2_w_.layers[l];
            const std::string p = "layers." + std::to_string(l);
            DL.input_norm     = upload_norm_f32(drd, p + ".input_layernorm.weight",          false);
            DL.post_attn_norm = upload_norm_f32(drd, p + ".post_attention_layernorm.weight", false);
            DL.q_norm         = upload_norm_f32(drd, p + ".self_attn.q_norm.weight",         false);
            DL.k_norm         = upload_norm_f32(drd, p + ".self_attn.k_norm.weight",         false);

            DL.qkv = upload_linear(drd, p + ".self_attn.qkv", C_qkv, H);
            // Zero-copy view into rows [C_q .. C_q + 2*C_kv) of `qkv` (shared `s2`!) for fast context KV projection
            DL.kv_slice.N = 2 * C_kv;
            DL.kv_slice.K = H;
            if (DL.qkv.is_nvfp4()) {
                const size_t ng = static_cast<size_t>(H) / 16ULL;
                DL.kv_slice.q4 = DL.qkv.q4 + static_cast<size_t>(C_q) * ng;
                DL.kv_slice.s1 = DL.qkv.s1 + static_cast<size_t>(C_q) * ng;
                DL.kv_slice.s2 = DL.qkv.s2;
            } else {
                DL.kv_slice.bf16 = DL.qkv.bf16 + static_cast<size_t>(C_q) * static_cast<size_t>(H);
            }

            DL.o_proj    = upload_linear(drd, p + ".self_attn.o_proj", H, C_q);
            DL.gate_up   = upload_linear(drd, p + ".mlp.gate_up",      2 * I, H);
            DL.down_proj = upload_linear(drd, p + ".mlp.down_proj",    H, I);

            DL.attn_conv_base = upload_raw<__nv_bfloat16>(drd, p + ".attention_conv.base_kernel");
            DL.attn_conv_proj = upload_raw<__nv_bfloat16>(drd, p + ".attention_conv.kernel_projection");
            DL.mlp_conv_base  = upload_raw<__nv_bfloat16>(drd, p + ".mlp_conv.base_kernel");
            DL.mlp_conv_proj  = upload_raw<__nv_bfloat16>(drd, p + ".mlp_conv.kernel_projection");
        }
    }

    void allocate_kv_and_scratch() {
        const size_t T    = static_cast<size_t>(max_prefill_chunk_);
        const size_t H    = static_cast<size_t>(shape_.hidden_size);
        const size_t I    = static_cast<size_t>(shape_.dense_intermediate);
        const size_t V    = static_cast<size_t>(shape_.vocab_size);
        const size_t Hq   = static_cast<size_t>(shape_.qsa_q_heads);
        const size_t Hkv  = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D    = kernels::kDenseAttnHeadDim;
        const size_t C_q  = Hq * D;
        const size_t C_kv = Hkv * D;
        const size_t C_qkvg = shape_.attn_output_gate ? (2 * C_q + 2 * C_kv) : (C_q + 2 * C_kv);

        // SWA ring buffers (BF16)
        swa_ring_elems_ = Hkv * static_cast<size_t>(std::max(1, shape_.swa_window)) * D;
        d_swa_k_.resize(static_cast<size_t>(n_swa_), nullptr);
        d_swa_v_.resize(static_cast<size_t>(n_swa_), nullptr);
        for (int s = 0; s < n_swa_; ++s) {
            d_swa_k_[s] = arena_->alloc_typed<__nv_bfloat16>(swa_ring_elems_);
            d_swa_v_[s] = arena_->alloc_typed<__nv_bfloat16>(swa_ring_elems_);
        }

        // Global NoPE paged KV pools
        d_glob_k_bf16_.resize(static_cast<size_t>(n_global_), nullptr);
        d_glob_v_bf16_.resize(static_cast<size_t>(n_global_), nullptr);
        d_glob_kv_q_.resize(static_cast<size_t>(n_global_), nullptr);
        d_glob_kv_sc_.resize(static_cast<size_t>(n_global_), nullptr);
        const size_t P = static_cast<size_t>(num_global_pages_);
        for (int g = 0; g < n_global_; ++g) {
            if (kv_mode_ == kernels::DENSE_KV_BF16) {
                d_glob_k_bf16_[g] = arena_->alloc_typed<__nv_bfloat16>(P * Hkv * 512ULL * D);
                d_glob_v_bf16_[g] = arena_->alloc_typed<__nv_bfloat16>(P * Hkv * 512ULL * D);
            } else if (kv_mode_ == kernels::DENSE_KV_K8V8) {
                d_glob_kv_q_[g]  = arena_->alloc_typed<uint32_t>(P * Hkv * 128ULL * 256ULL);
                d_glob_kv_sc_[g] = arena_->alloc_typed<float>(P * Hkv * 128ULL * 8ULL);
            } else {
                d_glob_kv_q_[g]  = arena_->alloc_typed<uint32_t>(P * Hkv * 128ULL * 128ULL);
                d_glob_kv_sc_[g] = arena_->alloc_typed<float>(P * Hkv * 128ULL * 8ULL);
            }
        }

        // Identity logical->physical page table (0..num_global_pages_-1)
        d_page_table_ = arena_->alloc_typed<int32_t>(P);
        std::vector<int32_t> h_pt(P);
        for (size_t p = 0; p < P; ++p) h_pt[p] = static_cast<int32_t>(p);
        OPTC_CK(cudaMemcpy(d_page_table_, h_pt.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Activation & attention scratch buffers
        d_h_          = arena_->alloc_typed<__nv_bfloat16>(T * H);
        d_x_          = arena_->alloc_typed<__nv_bfloat16>(T * H);
        d_sub_out_    = arena_->alloc_typed<__nv_bfloat16>(T * H);
        d_qkvg_       = arena_->alloc_typed<__nv_bfloat16>(T * C_qkvg);
        d_q_scratch_  = arena_->alloc_typed<__nv_bfloat16>(T * C_q);
        d_attn_out_   = arena_->alloc_typed<__nv_bfloat16>(T * C_q);
        d_k_chunk_    = arena_->alloc_typed<__nv_bfloat16>(T * C_kv);
        d_v_chunk_    = arena_->alloc_typed<__nv_bfloat16>(T * C_kv);
        d_gate_up_    = arena_->alloc_typed<__nv_bfloat16>(T * (2 * I));
        d_mlp_mid_    = arena_->alloc_typed<__nv_bfloat16>(T * I);

        const size_t max_sp = static_cast<size_t>(kernels::kDenseAttnGlobalSplits);
        d_part_m_ = arena_->alloc_typed<float>(16ULL * Hq * max_sp);
        d_part_l_ = arena_->alloc_typed<float>(16ULL * Hq * max_sp);
        d_part_o_ = arena_->alloc_typed<float>(16ULL * Hq * max_sp * D);

        d_logits_        = arena_->alloc_typed<float>(16ULL * V);
        d_argmax_val_    = arena_->alloc_typed<float>(16ULL * 256ULL * dense_sampler::kMaxTopK);
        d_argmax_idx_    = arena_->alloc_typed<int32_t>(16ULL * 256ULL * dense_sampler::kMaxTopK);
        d_token_counts_  = arena_->alloc_typed<int32_t>(V);
        d_tok_in_        = arena_->alloc_typed<int32_t>(T);
        d_pos_ids_       = arena_->alloc_typed<int32_t>(T);
        d_out_tok_       = arena_->alloc_typed<int32_t>(16);
        d_single_tok_tmp_= arena_->alloc_typed<int32_t>(1);
        d_sample_params_ = arena_->alloc_typed<dense_sampler::SampleParamsDevice>(1);
        d_while_ctrl_    = arena_->alloc_typed<dense_sampler::WhileControlDevice>(1);

        // Reusable M2-1 prefill activation pre-quant scratch (`max_prefill_chunk_ x max(H, I, ...)`)
        prequant_scratch_bytes_ = compute_prequant_scratch_bytes(max_prefill_chunk_);
        prequant_scratch_       = arena_->alloc_typed<uint8_t>(prequant_scratch_bytes_);
        prequant_x_q4_          = reinterpret_cast<uint32_t*>(prequant_scratch_);
        const size_t pq_q4_bytes = ((T * compute_prequant_k_max()) + 255ULL) & ~255ULL;
        prequant_x_s1_          = reinterpret_cast<uint8_t*>(prequant_scratch_) + pq_q4_bytes;

        // Reusable M2-2a T=2..16 Split-K scratch (`SK <= 4`, `N < 16384`, 100% self-resetting turnstile)
        const size_t sk_y_bytes = kernels::nvfp4_t16_m2_splitk_y_part_bytes(16, 16384);
        d_splitk_y_part_        = reinterpret_cast<float*>(arena_->alloc_typed<uint8_t>(sk_y_bytes));
        d_splitk_done_ctr_      = arena_->alloc_typed<uint32_t>(2048ULL);
        OPTC_CK(cudaMemset(d_splitk_done_ctr_, 0, 2048ULL * sizeof(uint32_t)));

        if (has_drafter_) {
            const size_t B     = static_cast<size_t>(dflash2_cfg_.block_size);
            const size_t T_tap = std::max(T, B);
            const size_t Hq_d  = static_cast<size_t>(dflash2_cfg_.q_heads);
            const size_t Hkv_d = static_cast<size_t>(dflash2_cfg_.kv_heads);
            const size_t I_d   = static_cast<size_t>(dflash2_cfg_.intermediate_size);
            const size_t G_d   = H / static_cast<size_t>(dflash2_cfg_.conv_group_size);
            const size_t R_d   = static_cast<size_t>(dflash2_cfg_.selector_rank);

            draft_swa_ring_elems_ = Hkv_d * static_cast<size_t>(dflash2_cfg_.swa_window) * D;
            d_draft_swa_k_.resize(static_cast<size_t>(dflash2_cfg_.n_layers), nullptr);
            d_draft_swa_v_.resize(static_cast<size_t>(dflash2_cfg_.n_layers), nullptr);
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                d_draft_swa_k_[l] = arena_->alloc_typed<__nv_bfloat16>(draft_swa_ring_elems_);
                d_draft_swa_v_[l] = arena_->alloc_typed<__nv_bfloat16>(draft_swa_ring_elems_);
            }
            const size_t bak_elems = B * Hkv * D;
            d_swa_bak_k_.resize(static_cast<size_t>(n_swa_), nullptr);
            d_swa_bak_v_.resize(static_cast<size_t>(n_swa_), nullptr);
            for (int s = 0; s < n_swa_; ++s) {
                d_swa_bak_k_[s] = arena_->alloc_typed<__nv_bfloat16>(bak_elems);
                d_swa_bak_v_[s] = arena_->alloc_typed<__nv_bfloat16>(bak_elems);
            }

            d_tap_buf_          = arena_->alloc_typed<__nv_bfloat16>(T_tap * static_cast<size_t>(n_taps_) * H);
            d_draft_ctx_proj_   = arena_->alloc_typed<__nv_bfloat16>(T_tap * H);
            d_draft_ctx_        = arena_->alloc_typed<__nv_bfloat16>(T_tap * H);
            d_draft_ctx_kv_     = arena_->alloc_typed<__nv_bfloat16>(T_tap * 2ULL * Hkv_d * D);
            d_draft_h_          = arena_->alloc_typed<__nv_bfloat16>(B * H);
            d_draft_x_          = arena_->alloc_typed<__nv_bfloat16>(B * H);
            d_draft_conv_out_   = arena_->alloc_typed<__nv_bfloat16>(B * H);
            d_draft_delta_      = arena_->alloc_typed<__nv_bfloat16>(B * 4ULL * G_d);
            d_draft_qkv_        = arena_->alloc_typed<__nv_bfloat16>(B * (Hq_d + 2ULL * Hkv_d) * D);
            d_draft_q_          = arena_->alloc_typed<__nv_bfloat16>(B * Hq_d * D);
            d_draft_attn_out_   = arena_->alloc_typed<__nv_bfloat16>(B * Hq_d * D);
            d_draft_k_blk_      = arena_->alloc_typed<__nv_bfloat16>(B * Hkv_d * D);
            d_draft_v_blk_      = arena_->alloc_typed<__nv_bfloat16>(B * Hkv_d * D);
            d_draft_gate_up_    = arena_->alloc_typed<__nv_bfloat16>(B * 2ULL * I_d);
            d_draft_mlp_mid_    = arena_->alloc_typed<__nv_bfloat16>(B * I_d);
            d_draft_z_          = arena_->alloc_typed<__nv_bfloat16>(B * R_d);
            d_draft_topk_val_   = arena_->alloc_typed<float>(B * 256ULL * kernels::kDFlash2MaxTopK);
            d_draft_topk_idx_   = arena_->alloc_typed<int32_t>(B * 256ULL * kernels::kDFlash2MaxTopK);
            d_draft_cand_unary_ = arena_->alloc_typed<float>(B * kernels::kDFlash2MaxTopK);
            d_draft_cand_ids_   = arena_->alloc_typed<int32_t>(B * kernels::kDFlash2MaxTopK);
            d_draft_block_toks_ = arena_->alloc_typed<int32_t>(B);
            d_draft_pen_tmp_    = arena_->alloc_typed<int32_t>(B);
            d_draft_anchor_tok_ = arena_->alloc_typed<int32_t>(1);
            d_draft_anchor_pos_ = arena_->alloc_typed<int32_t>(1);
            d_draft_temp_       = arena_->alloc_typed<float>(1);
            d_draft_seed_       = arena_->alloc_typed<uint64_t>(1);

            if (n_swa_ > 0) {
                d_swa_k_ptrs_     = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                d_swa_v_ptrs_     = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                d_swa_bak_k_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                d_swa_bak_v_ptrs_ = arena_->alloc_typed<__nv_bfloat16*>(static_cast<size_t>(n_swa_));
                const size_t ptr_bytes = static_cast<size_t>(n_swa_) * sizeof(__nv_bfloat16*);
                OPTC_CK(cudaMemcpy(d_swa_k_ptrs_,     d_swa_k_.data(),     ptr_bytes, cudaMemcpyHostToDevice));
                OPTC_CK(cudaMemcpy(d_swa_v_ptrs_,     d_swa_v_.data(),     ptr_bytes, cudaMemcpyHostToDevice));
                OPTC_CK(cudaMemcpy(d_swa_bak_k_ptrs_, d_swa_bak_k_.data(), ptr_bytes, cudaMemcpyHostToDevice));
                OPTC_CK(cudaMemcpy(d_swa_bak_v_ptrs_, d_swa_bak_v_.data(), ptr_bytes, cudaMemcpyHostToDevice));
            }
        } else if (n_taps_ > 0) {
            d_tap_buf_ = arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_taps_) * 16ULL * H);
        }

        reset_kv_and_counts();
    }

    void resolve_eos_tokens() {
        eos_ids_.clear();
        auto add_unique = [&](int32_t id) {
            if (id < 0 || id >= shape_.vocab_size) return;
            for (int32_t x : eos_ids_) if (x == id) return;
            eos_ids_.push_back(id);
        };
        for (int32_t id : shape_.eos_token_ids) add_unique(id);
        if (tok_) {
            for (int32_t id : tok_->eos_token_ids()) add_unique(id);
        }
        if (eos_ids_.empty()) {
            add_unique(200001);
            add_unique(200008);
        }
    }

    bool is_eos_token(int32_t tid) const noexcept {
        for (int32_t e : eos_ids_) {
            if (tid == e) return true;
        }
        return false;
    }

    void reset_kv_only() {
        for (int s = 0; s < n_swa_; ++s) {
            OPTC_CK(cudaMemsetAsync(d_swa_k_[s], 0, swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
            OPTC_CK(cudaMemsetAsync(d_swa_v_[s], 0, swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
        }
        if (has_drafter_) {
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                OPTC_CK(cudaMemsetAsync(d_draft_swa_k_[l], 0, draft_swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
                OPTC_CK(cudaMemsetAsync(d_draft_swa_v_[l], 0, draft_swa_ring_elems_ * sizeof(__nv_bfloat16), st_main_));
            }
        }
    }

    void reset_kv_and_counts() {
        reset_kv_only();
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
    }

    void run_linear(const __nv_bfloat16* X, const DenseLinearView& W, __nv_bfloat16* Y, int T) {
        if (W.is_nvfp4()) {
            const bool use_m2_sk = kernels::optc_use_muse_t16_m2();
            kernels::launch_nvfp4_dense_linear(
                X, W.q4, W.s1, W.s2, Y, T, W.N, W.K, st_main_,
                prequant_x_q4_, prequant_x_s1_,
                use_m2_sk ? d_splitk_y_part_ : nullptr,
                use_m2_sk ? d_splitk_done_ctr_ : nullptr,
                /*bf16_act_prefill=*/true,
                prequant_scratch_, prequant_scratch_bytes_);
        } else {
            kernels::launch_bf16_dense_linear(X, W.bf16, Y, T, W.N, W.K, st_main_);
        }
    }

    void run_lm_head(const __nv_bfloat16* H_final, int T_head) {
        if (lm_head_.q4 != nullptr) {
            kernels::launch_nvfp4_lm_head_f32(
                H_final, lm_head_.q4, lm_head_.s1, lm_head_.s2, d_logits_,
                T_head, lm_head_.V, lm_head_.H,
                output_multiplier_, final_logit_softcapping_, st_main_);
        } else {
            kernels::launch_bf16_lm_head_f32(
                H_final, lm_head_.bf16, d_logits_, T_head, lm_head_.V, lm_head_.H,
                output_multiplier_, final_logit_softcapping_, st_main_);
        }
    }

    // DFlash-2 shared target LM Head with raw unary logits (`scale = 1.0`, NO softcap!)
    void run_lm_head_raw(const __nv_bfloat16* H_final, int T_head) {
        if (lm_head_.q4 != nullptr) {
            kernels::launch_nvfp4_lm_head_f32(
                H_final, lm_head_.q4, lm_head_.s1, lm_head_.s2, d_logits_,
                T_head, lm_head_.V, lm_head_.H,
                /*output_multiplier=*/1.0f, /*softcap=*/0.0f, st_main_);
        } else {
            kernels::launch_bf16_lm_head_f32(
                H_final, lm_head_.bf16, d_logits_, T_head, lm_head_.V, lm_head_.H,
                /*output_multiplier=*/1.0f, /*softcap=*/0.0f, st_main_);
        }
    }

    void forward_layers(int T, bool capture_taps, bool apply_final_norm) {
        const int H   = shape_.hidden_size;
        const int I   = shape_.dense_intermediate;
        const int Hq  = shape_.qsa_q_heads;
        const int Hkv = shape_.qsa_kv_heads;

        // 1. Raw Embedding Lookup + optional scaleless FP32 embed_norm (`eps = rms_norm_eps_`)
        if (embed_.q4 != nullptr) {
            kernels::launch_nvfp4_embed_lookup_norm(
                d_tok_in_, embed_.q4, embed_.s1, embed_.s2, d_h_,
                T, embed_.V, H, embed_norm_scaleless_, rms_norm_eps_, st_main_);
        } else {
            kernels::launch_bf16_embed_lookup_norm(
                d_tok_in_, embed_.bf16, d_h_,
                T, embed_.V, H, embed_norm_scaleless_, rms_norm_eps_, st_main_);
        }

        // 2. Layer 0 pre-attention norm
        kernels::launch_rmsnorm_bf16_f32w(d_h_, layers_[0].input_norm, d_x_, T, H, rms_norm_eps_, st_main_);

        // 3. 52 Decoder Layers (39 SWA-2048 + 13 Global NoPE)
        for (int i = 0; i < shape_.n_layers; ++i) {
            const auto& L = layers_[i];

            run_linear(d_x_, L.qkv_gate, d_qkvg_, T);

            if (L.is_swa) {
                kernels::launch_dense_swa_attn(
                    d_qkvg_, d_q_scratch_, d_k_chunk_, d_v_chunk_,
                    d_swa_k_[L.swa_idx], d_swa_v_[L.swa_idx], d_attn_out_,
                    d_part_m_, d_part_l_, d_part_o_, d_pos_ids_,
                    T, Hq, Hkv, shape_.swa_window,
                    shape_.attn_output_gate, shape_.rope_theta, qk_scale_factor_, rms_norm_eps_,
                    st_main_);
            } else {
                kernels::launch_dense_global_nope_attn(
                    d_qkvg_, d_q_scratch_,
                    d_glob_k_bf16_[L.global_idx], d_glob_v_bf16_[L.global_idx],
                    d_glob_kv_q_[L.global_idx], d_glob_kv_sc_[L.global_idx],
                    d_attn_out_, d_part_m_, d_part_l_, d_part_o_,
                    d_page_table_, d_pos_ids_,
                    T, Hq, Hkv, kv_mode_,
                    shape_.attn_output_gate, qk_scale_factor_, rms_norm_eps_,
                    st_main_);
            }

            run_linear(d_attn_out_, L.o_proj, d_sub_out_, T);

            // Fused post_attention_layernorm (eps=1e-8) + residual add + pre_feedforward_layernorm (eps=1e-5)
            kernels::launch_post_norm_res_pre_norm_f32w(
                d_h_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, d_x_,
                T, H, post_norm_eps_, rms_norm_eps_, st_main_);

            run_linear(d_x_, L.gate_up, d_gate_up_, T);
            kernels::launch_swiglu_packed_bf16(d_gate_up_, d_mlp_mid_, T, I, st_main_);
            run_linear(d_mlp_mid_, L.down_proj, d_sub_out_, T);

            // Fused post_feedforward_layernorm (eps=1e-8) + residual add + next input_norm (or final_norm!)
            const float* next_pre_w = (i + 1 < shape_.n_layers)
                ? layers_[i + 1].input_norm
                : (apply_final_norm ? final_norm_w_ : nullptr);
            kernels::launch_post_norm_res_pre_norm_f32w(
                d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, (next_pre_w ? d_x_ : nullptr),
                T, H, post_norm_eps_, rms_norm_eps_, st_main_, nullptr);

            // Phase 1B DFlash-2 tap capture: post-layer residual `d_h_` into flat `[T, N_taps * H]`!
            if (capture_taps && d_tap_buf_ != nullptr && L.tap_slot >= 0) {
                kernels::launch_dflash2_copy_tap_slot(
                    d_h_, d_tap_buf_, T, H, L.tap_slot, n_taps_, st_main_);
            }
        }
    }

    // Core T-token forward pass (T=1 for CUDA Graph decode, T=2..16 for DFlash-2 verify, T>16 for prefill).
    // If `head_last_only == true`, computes logits only for token index `T - 1` into `d_logits_[0..V-1]`.
    void forward_tokens(int T, bool head_last_only, bool capture_taps = false) {
        const int H = shape_.hidden_size;
        forward_layers(T, capture_taps, /*apply_final_norm=*/true);
        if (head_last_only) {
            run_lm_head(d_x_ + static_cast<size_t>(T - 1) * H, 1);
        } else {
            run_lm_head(d_x_, T);
        }
    }

    void prefill_tokens(const int32_t* toks, int n_toks, int start_pos) {
        if (n_toks <= 0) return;
        std::vector<int32_t> pos_buf(static_cast<size_t>(max_prefill_chunk_));
        const int total_end = start_pos + n_toks;
        int off = 0;
        while (off < n_toks) {
            const int chunk = std::min(max_prefill_chunk_, n_toks - off);
            const bool is_last_chunk = (off + chunk == n_toks);
            const bool need_draft_taps = has_drafter_ &&
                ((start_pos + off + chunk) > (total_end - dflash2_cfg_.swa_window));
            for (int k = 0; k < chunk; ++k) pos_buf[k] = start_pos + off + k;
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, toks + off, static_cast<size_t>(chunk) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf.data(), static_cast<size_t>(chunk) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            if (is_last_chunk) {
                forward_tokens(chunk, /*head_last_only=*/true, /*capture_taps=*/need_draft_taps);
            } else {
                forward_layers(chunk, /*capture_taps=*/need_draft_taps, /*apply_final_norm=*/false);
            }
            if (need_draft_taps) {
                update_dflash2_ctx_kv(chunk);
            }
            off += chunk;
        }
    }

    // Project trailing `min(T_ctx, swa_window)` verified target taps from `d_tap_buf_[0..T_ctx-1]`
    // into DFlash-2's 5L SWA-W context KV ring buffer (zero ring-slot write race & zero wasted FLOPs!).
    void update_dflash2_ctx_kv(int T_ctx) {
        if (!has_drafter_ || T_ctx <= 0) return;
        const int H      = dflash2_cfg_.hidden_size;
        const int Hkv_d  = dflash2_cfg_.kv_heads;
        const int n_eff  = std::min(T_ctx, dflash2_cfg_.swa_window);
        const int t_skip = T_ctx - n_eff;
        const __nv_bfloat16* tap_src = d_tap_buf_ +
            static_cast<size_t>(t_skip) * static_cast<size_t>(n_taps_) * static_cast<size_t>(H);
        const int32_t* pos_src = d_pos_ids_ + t_skip;

        run_linear(tap_src, dflash2_w_.fc, d_draft_ctx_proj_, n_eff);
        kernels::launch_rmsnorm_bf16_f32w(
            d_draft_ctx_proj_, dflash2_w_.hidden_norm, d_draft_ctx_,
            n_eff, H, dflash2_cfg_.rms_norm_eps, st_main_);
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            const auto& DL = dflash2_w_.layers[l];
            run_linear(d_draft_ctx_, DL.kv_slice, d_draft_ctx_kv_, n_eff);
            kernels::launch_dflash2_ctx_kv_prep_ring(
                d_draft_ctx_kv_, DL.k_norm, pos_src,
                d_draft_swa_k_[l], d_draft_swa_v_[l],
                n_eff, Hkv_d, dflash2_cfg_.swa_window, dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps,
                st_main_);
        }
    }

    // 100% CUDA-Graphable DFlash-2 draft block forward (`d_draft_anchor_tok_`, `d_draft_anchor_pos_` -> `d_draft_block_toks_[0..B-1]`)
    void run_dflash2_draft_block_device(
        int B, float temperature, uint64_t seed,
        const float* d_temp_override = nullptr, const uint64_t* d_seed_override = nullptr
    ) {
        const int H     = dflash2_cfg_.hidden_size;
        const int I_d   = dflash2_cfg_.intermediate_size;
        const int Hq_d  = dflash2_cfg_.q_heads;
        const int Hkv_d = dflash2_cfg_.kv_heads;
        const int G_d   = H / dflash2_cfg_.conv_group_size;
        const int S     = B - 1;

        // 1. Fill `[anchor_tok, mask_id, ..., mask_id]` and lookup RAW un-normed target embeddings!
        kernels::launch_dflash2_fill_block_ids(
            d_draft_anchor_tok_, d_draft_block_toks_, dflash2_cfg_.mask_token_id, B, st_main_);
        if (embed_.q4 != nullptr) {
            kernels::launch_nvfp4_embed_lookup_norm(
                d_draft_block_toks_, embed_.q4, embed_.s1, embed_.s2, d_draft_h_,
                B, embed_.V, H, /*apply_scaleless_norm=*/false, dflash2_cfg_.rms_norm_eps, st_main_);
        } else {
            kernels::launch_bf16_embed_lookup_norm(
                d_draft_block_toks_, embed_.bf16, d_draft_h_,
                B, embed_.V, H, /*apply_scaleless_norm=*/false, dflash2_cfg_.rms_norm_eps, st_main_);
        }

        // 2. Draft Decoder Layers (standard-`w` norms, grouped dynamic conv, non-causal SWA-W attn, SwiGLU MLP)
        for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
            const auto& DL = dflash2_w_.layers[l];

            kernels::launch_rmsnorm_bf16_f32w(
                d_draft_h_, DL.input_norm, d_draft_x_, B, H, dflash2_cfg_.rms_norm_eps, st_main_);
            kernels::launch_dflash2_bf16_linear_b16(
                d_draft_x_, DL.attn_conv_proj, d_draft_delta_, B, 4 * G_d, H, st_main_);
            kernels::launch_dflash2_grouped_conv_apply(
                d_draft_x_, DL.attn_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H, dflash2_cfg_.conv_group_size, /*side=*/0, st_main_);

            run_linear(d_draft_conv_out_, DL.qkv, d_draft_qkv_, B);
            kernels::launch_dflash2_qkv_prep_block(
                d_draft_qkv_, DL.q_norm, DL.k_norm, d_draft_anchor_pos_,
                d_draft_q_, d_draft_k_blk_, d_draft_v_blk_,
                B, Hq_d, Hkv_d, dflash2_cfg_.rope_theta, dflash2_cfg_.rms_norm_eps, st_main_);
            kernels::launch_dflash2_noncausal_swa_attn(
                d_draft_q_, d_draft_swa_k_[l], d_draft_swa_v_[l],
                d_draft_k_blk_, d_draft_v_blk_, d_draft_attn_out_,
                d_draft_anchor_pos_, B, Hq_d, Hkv_d, dflash2_cfg_.swa_window, st_main_);
            run_linear(d_draft_attn_out_, DL.o_proj, d_draft_x_, B);

            kernels::launch_dflash2_grouped_conv_apply(
                d_draft_x_, DL.attn_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H, dflash2_cfg_.conv_group_size, /*side=*/1, st_main_);
            kernels::launch_dflash2_add_residual_bf16(d_draft_h_, d_draft_conv_out_, B * H, st_main_);

            kernels::launch_rmsnorm_bf16_f32w(
                d_draft_h_, DL.post_attn_norm, d_draft_x_, B, H, dflash2_cfg_.rms_norm_eps, st_main_);
            kernels::launch_dflash2_bf16_linear_b16(
                d_draft_x_, DL.mlp_conv_proj, d_draft_delta_, B, 4 * G_d, H, st_main_);
            kernels::launch_dflash2_grouped_conv_apply(
                d_draft_x_, DL.mlp_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H, dflash2_cfg_.conv_group_size, /*side=*/0, st_main_);

            run_linear(d_draft_conv_out_, DL.gate_up, d_draft_gate_up_, B);
            kernels::launch_swiglu_packed_bf16(d_draft_gate_up_, d_draft_mlp_mid_, B, I_d, st_main_);
            run_linear(d_draft_mlp_mid_, DL.down_proj, d_draft_x_, B);

            kernels::launch_dflash2_grouped_conv_apply(
                d_draft_x_, DL.mlp_conv_base, d_draft_delta_, d_draft_conv_out_,
                B, H, dflash2_cfg_.conv_group_size, /*side=*/1, st_main_);
            kernels::launch_dflash2_add_residual_bf16(d_draft_h_, d_draft_conv_out_, B * H, st_main_);
        }

        // 3. Final standard-`w` norm on positions 1..B-1 -> shared target raw `lm_head` -> Bilinear CandidateSelector!
        kernels::launch_rmsnorm_bf16_f32w(
            d_draft_h_ + H, dflash2_w_.final_norm, d_draft_x_, S, H, dflash2_cfg_.rms_norm_eps, st_main_);
        run_lm_head_raw(d_draft_x_, S);
        kernels::launch_dflash2_bf16_linear_b16(
            d_draft_x_, dflash2_w_.sel_hidden_proj, d_draft_z_, S, dflash2_cfg_.selector_rank, H, st_main_);
        if (d_temp_override != nullptr && d_seed_override != nullptr) {
            kernels::launch_dflash2_candidate_selector_dev(
                d_logits_, d_draft_topk_val_, d_draft_topk_idx_,
                d_draft_cand_unary_, d_draft_cand_ids_,
                d_draft_z_, dflash2_w_.sel_pred_cb, dflash2_w_.sel_succ_cb,
                d_draft_anchor_tok_, d_draft_anchor_pos_, d_temp_override, d_seed_override,
                d_draft_block_toks_, S, dflash2_cfg_.selector_top_k, dflash2_cfg_.selector_rank,
                dflash2_cfg_.vocab_size, st_main_);
        } else {
            kernels::launch_dflash2_candidate_selector(
                d_logits_, d_draft_topk_val_, d_draft_topk_idx_,
                d_draft_cand_unary_, d_draft_cand_ids_,
                d_draft_z_, dflash2_w_.sel_pred_cb, dflash2_w_.sel_succ_cb,
                d_draft_anchor_tok_, d_draft_anchor_pos_, d_draft_block_toks_,
                S, dflash2_cfg_.selector_top_k, dflash2_cfg_.selector_rank, dflash2_cfg_.vocab_size,
                temperature, seed, st_main_);
        }
    }

    void set_sample_params(const dense_sampler::SampleParamsDevice& sp) {
        cur_sample_params_ = sp;
        if (mapped_io_ready_ && h_io_mapped_ != nullptr) {
            h_io_mapped_->sample_params = sp;
        }
        OPTC_CK(cudaMemcpyAsync(d_sample_params_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
    }

    // Lever M1-4: Pure 1T `_mm_pause()` spin wait on zero-copy `h_io_mapped_->out_tok[0..T-1]`
    // with immediate WDDM command-buffer kick and 50 ms `cudaStreamQuery` TDR safety fallback!
    void wait_mapped_out_spin(int T) {
        (void)cudaStreamQuery(st_main_); // Immediately kick WDDM command buffer submission
        auto all_ready = [&]() noexcept -> bool {
            for (int t = 0; t < T; ++t) {
                if (*reinterpret_cast<const volatile int32_t*>(h_io_mapped_->out_tok + t) == -1) return false;
            }
            return true;
        };
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        bool done = false;
        for (;;) {
            if (all_ready()) {
                done = true;
                break;
            }
            DENSE_CPU_PAUSE();
            if ((++spins & 1023u) == 0u) {
                const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (elapsed_us >= 50000) {
                    const cudaError_t q = cudaStreamQuery(st_main_);
                    if (q == cudaSuccess) {
                        done = all_ready();
                        if (done) break;
                    } else if (q != cudaErrorNotReady) {
                        OPTC_CK(q);
                    }
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                    done = true;
                    break;
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (done && ((++mapped_sync_count_ & 15u) == 0u)) {
            (void)cudaStreamQuery(st_main_);
        }
    }

    // Lever M1-4: Capture ONE combined CUDA Graph covering the entire DFlash-2 steady-state round:
    //   Stage mapped inputs -> DFlash-2 Draft Block -> Batched SWA Ring Backup ->
    //   Copy Draft IDs -> Target T=B Verify + Taps -> Sampler -> Release-Publish Mapped Output!
    void ensure_spec_round_graph_captured() {
        if (spec_round_graph_exec_ != nullptr || !has_drafter_ || !mapped_io_ready_) return;
        const int B = dflash2_cfg_.block_size;

        // Safe zero dummy state in mapped I/O during capture (kernels are NOT executed during capture)
        std::memset(h_io_mapped_, 0, sizeof(dense_sampler::MappedIoBlock));
        h_io_mapped_->sample_params.top_k = 1;
        h_io_mapped_->sample_params.top_p = 1.0f;
        OPTC_CK(cudaStreamSynchronize(st_main_));

        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        // 1. Stage anchor, pos_ids[0..B-1], draft temp/seed, sample_params, optional anchor penalty count
        dense_sampler::dense_stage_spec_inputs_kernel<<<1, 32, 0, st_main_>>>(
            d_io_mapped_, d_draft_anchor_tok_, d_draft_anchor_pos_,
            d_draft_temp_, d_draft_seed_, d_pos_ids_, d_sample_params_,
            d_token_counts_, B, shape_.vocab_size);
        // 2. DFlash-2 Draft Block (`d_draft_block_toks_[0..B-1]`)
        run_dflash2_draft_block_device(B, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_);
        // 3. Single-launch batched SWA ring backup across ALL SWA layers reading `d_draft_anchor_pos_`
        if (n_swa_ > 0) {
            kernels::launch_dflash2_swa_ring_backup_batched_dev(
                d_swa_k_ptrs_, d_swa_v_ptrs_, d_swa_bak_k_ptrs_, d_swa_bak_v_ptrs_,
                d_draft_anchor_pos_, B, shape_.qsa_kv_heads, shape_.swa_window, n_swa_, st_main_);
        }
        // 4. Copy `d_draft_block_toks_[0..B-1]` -> `d_tok_in_[0..B-1]` inside graph (ZERO D2D memcpy!)
        dense_sampler::dense_copy_i32_vec_kernel<<<1, 32, 0, st_main_>>>(
            d_draft_block_toks_, d_tok_in_, B);
        // 5. Target T=B Verify Forward + Tap Capture + Sampler (apply_batch_pen=1 gated internally on penalty!=0!)
        forward_tokens(B, /*head_last_only=*/false, /*capture_taps=*/true);
        dense_sampler::launch_sample_dev(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_,
            B, shape_.vocab_size, d_sample_params_, d_token_counts_, st_main_,
            d_tok_in_, /*apply_batch_pen=*/1);
        // 6. Publish `draft_tok[0..B-1]` + system-release `out_tok[0..B-1]` directly to mapped host memory!
        dense_sampler::dense_publish_spec_out_kernel<<<1, 32, 0, st_main_>>>(
            d_draft_block_toks_, d_out_tok_, d_io_mapped_, B);
        OPTC_CK(cudaStreamEndCapture(st_main_, &spec_round_graph_));
        OPTC_CK(cudaGraphInstantiate(&spec_round_graph_exec_, spec_round_graph_, 0));
    }

    // One complete lossless DFlash-2 draft + batched target verify + SWA ring rollback round!
    void run_dflash2_spec_round(
        int32_t anchor, int pos_0, int B_eff, float temperature, uint64_t seed, bool use_pen,
        int32_t* h_draft_out, int32_t* h_pred_out, int& accepted_draft_out
    ) {
        if (use_spec_graph_ && mapped_io_ready_ && B_eff == dflash2_cfg_.block_size) {
            ensure_spec_round_graph_captured();
            h_io_mapped_->anchor_tok        = anchor;
            h_io_mapped_->anchor_pos        = static_cast<int32_t>(pos_0);
            h_io_mapped_->use_pen           = use_pen ? 1 : 0;
            h_io_mapped_->draft_temperature = temperature;
            h_io_mapped_->draft_seed        = seed;
            h_io_mapped_->sample_params     = cur_sample_params_;
            for (int k = 0; k < B_eff; ++k) {
                h_io_mapped_->pos_ids[k] = static_cast<int32_t>(pos_0 + k);
                *reinterpret_cast<volatile int32_t*>(&h_io_mapped_->out_tok[k]) = -1;
            }
            std::atomic_thread_fence(std::memory_order_release);

            OPTC_CK(cudaGraphLaunch(spec_round_graph_exec_, st_main_));
            wait_mapped_out_spin(B_eff);

            for (int k = 0; k < B_eff; ++k) {
                h_draft_out[k] = *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->draft_tok[k]);
                h_pred_out[k]  = *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->out_tok[k]);
            }

            int acc = 0;
            while (acc < B_eff - 1 && h_pred_out[acc] == h_draft_out[acc + 1]) {
                ++acc;
            }
            accepted_draft_out = acc;

            const int n_commit = acc + 1;
            if (n_commit < B_eff && n_swa_ > 0) {
                kernels::launch_dflash2_swa_ring_restore_tail_batched(
                    d_swa_k_ptrs_, d_swa_v_ptrs_, d_swa_bak_k_ptrs_, d_swa_bak_v_ptrs_,
                    pos_0, n_commit, B_eff, shape_.qsa_kv_heads, shape_.swa_window, n_swa_, st_main_);
            }
            return;
        }

        // Eager fallback (`OPTC_MUSE_SPEC_GRAPH=0` or `B_eff < block_size` tail)
        const int32_t pos0_i32 = static_cast<int32_t>(pos_0);
        OPTC_CK(cudaMemcpyAsync(d_draft_anchor_tok_, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_draft_anchor_pos_, &pos0_i32, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

        // 1. Draft `[anchor, d_1, ..., d_{B_eff-1}]` on device
        run_dflash2_draft_block_device(B_eff, temperature, seed);

        // 2. Count already-emitted `anchor` before batched verify (matches T=1 decode!)
        if (use_pen) {
            dense_sampler::dense_increment_token_counts_kernel<<<1, 32, 0, st_main_>>>(
                d_token_counts_, d_draft_anchor_tok_, 1, shape_.vocab_size);
        }

        // 3. Backup target SWA ring slots `(pos_0 + 0..B_eff-1) % W` across all SWA layers (100% lossless rollback!)
        for (int s = 0; s < n_swa_; ++s) {
            kernels::launch_dflash2_swa_ring_backup(
                d_swa_k_[s], d_swa_v_[s], d_swa_bak_k_[s], d_swa_bak_v_[s],
                pos_0, B_eff, shape_.qsa_kv_heads, shape_.swa_window, st_main_);
        }

        // 4. Batched `T = B_eff` target forward + tap capture + exact Philox Gumbel-Max verification
        int32_t pos_arr[kernels::kDFlash2MaxBlockSize];
        for (int k = 0; k < B_eff; ++k) pos_arr[k] = pos_0 + k;
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_arr, static_cast<size_t>(B_eff) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, d_draft_block_toks_, static_cast<size_t>(B_eff) * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, st_main_));

        forward_tokens(B_eff, /*head_last_only=*/false, /*capture_taps=*/true);

        dense_sampler::launch_sample_dev(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_,
            B_eff, shape_.vocab_size, d_sample_params_, d_token_counts_, st_main_,
            d_tok_in_, use_pen ? 1 : 0);

        OPTC_CK(cudaMemcpyAsync(h_draft_out, d_draft_block_toks_, static_cast<size_t>(B_eff) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaMemcpyAsync(h_pred_out, d_out_tok_, static_cast<size_t>(B_eff) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);

        int acc = 0;
        while (acc < B_eff - 1 && h_pred_out[acc] == h_draft_out[acc + 1]) {
            ++acc;
        }
        accepted_draft_out = acc;

        // 5. Restore rejected target SWA ring slots `n_commit .. B_eff - 1` (0-diff rollback!)
        const int n_commit = acc + 1;
        if (n_commit < B_eff) {
            for (int s = 0; s < n_swa_; ++s) {
                kernels::launch_dflash2_swa_ring_restore_tail(
                    d_swa_k_[s], d_swa_v_[s], d_swa_bak_k_[s], d_swa_bak_v_[s],
                    pos_0, n_commit, B_eff, shape_.qsa_kv_heads, shape_.swa_window, st_main_);
            }
        }
    }

    bool can_use_while_decode() const noexcept {
#if !defined(CUDART_VERSION) || (CUDART_VERSION < 12040)
        return false;
#else
        return use_while_decode_
            && !has_drafter_
            && while_io_ready_
            && (h_while_io_mapped_ != nullptr)
            && (d_while_io_mapped_ != nullptr)
            && (d_while_ctrl_ != nullptr)
            && (eos_ids_.size() <= static_cast<size_t>(dense_sampler::kMaxWhileEos));
#endif
    }

    // Lever M2-3: Capture Single-Launch `cudaGraphCondTypeWhile` Plain T=1 Decode Graph!
    // ONE `cudaGraphLaunch` executes up to `while_chunk_steps_` (default 64, <= 128) tokens on GPU
    // with ZERO inter-token WDDM launch overhead and streams tokens via mapped `out_ring[step]`!
    void ensure_while_graph_captured() {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        if (decode_graph_while_exec_ != nullptr || !can_use_while_decode()) return;
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cudaGraph_t root_g = nullptr;
        if (cudaGraphCreate(&root_g, 0) == cudaSuccess) {
            cudaGraphConditionalHandle wh = 0;
            if (cudaGraphConditionalHandleCreate(&wh, root_g, 1u, cudaGraphCondAssignDefault) == cudaSuccess) {
                cudaGraphNode_t cond_node = nullptr;
                cudaGraphNodeParams cond_np{};
                std::memset(&cond_np, 0, sizeof(cond_np));
                cond_np.type               = cudaGraphNodeTypeConditional;
                cond_np.conditional.handle = wh;
                cond_np.conditional.type   = cudaGraphCondTypeWhile;
                cond_np.conditional.size   = 1;
                if (cudaGraphAddNode(&cond_node, root_g, nullptr, nullptr, 0, &cond_np) == cudaSuccess) {
                    cudaGraph_t body_g = cond_np.conditional.phGraph_out[0];
                    if (cudaStreamBeginCaptureToGraph(
                            st_main_, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        forward_tokens(1, /*head_last_only=*/true, /*capture_taps=*/false);
                        dense_sampler::launch_sample_dev(
                            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_,
                            1, shape_.vocab_size, d_sample_params_, d_token_counts_, st_main_);
                        dense_sampler::dense_while_epilogue_kernel<<<1, 1, 0, st_main_>>>(
                            d_out_tok_, d_tok_in_, d_pos_ids_, d_token_counts_, d_while_ctrl_,
                            d_while_io_mapped_->out_ring, &d_while_io_mapped_->host_cancel, wh);
                        cudaGraph_t cap_out = nullptr;
                        if (cudaStreamEndCapture(st_main_, &cap_out) == cudaSuccess) {
                            cudaGraphExec_t exec = nullptr;
                            if (cudaGraphInstantiate(&exec, root_g, nullptr, nullptr, 0) == cudaSuccess) {
                                decode_graph_while_exec_ = exec;
                            }
                        }
                    }
                }
            }
            cudaGraphDestroy(root_g);
        }
#endif
    }

    void signal_while_host_cancel() noexcept {
        if (h_while_io_mapped_ != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            *reinterpret_cast<volatile int32_t*>(&h_while_io_mapped_->host_cancel) = 1;
        }
    }

    void launch_while_chunk(
        int32_t first_tok, int32_t first_pos, int chunk_steps,
        const dense_sampler::SampleParamsDevice& sp,
        bool use_pen, bool enable_eos, int32_t eos_override = -1
    ) {
        dense_sampler::WhileControlDevice ctrl{};
        ctrl.steps_executed = 0u;
        ctrl.max_steps      = static_cast<uint32_t>(chunk_steps);
        ctrl.vocab_size     = shape_.vocab_size;
        ctrl.use_pen        = use_pen ? 1 : 0;
        ctrl.num_eos        = 0;
        if (enable_eos) {
            if (eos_override >= 0) {
                ctrl.eos_ids[0] = eos_override;
                ctrl.num_eos    = 1;
            } else {
                const int n = std::min(static_cast<int>(eos_ids_.size()), dense_sampler::kMaxWhileEos);
                for (int i = 0; i < n; ++i) ctrl.eos_ids[i] = eos_ids_[static_cast<size_t>(i)];
                ctrl.num_eos = n;
            }
        }

        *reinterpret_cast<volatile int32_t*>(&h_while_io_mapped_->host_cancel) = 0;
        std::memset(h_while_io_mapped_->out_ring, 0xFF, static_cast<size_t>(chunk_steps) * sizeof(int32_t));
        std::atomic_thread_fence(std::memory_order_release);

        dense_sampler::dense_while_init_kernel<<<1, 1, 0, st_main_>>>(
            d_while_ctrl_, d_sample_params_, d_tok_in_, d_pos_ids_, d_token_counts_,
            sp, ctrl, first_tok, first_pos);
        OPTC_CK(cudaGraphLaunch(decode_graph_while_exec_, st_main_));
        (void)cudaStreamQuery(st_main_); // Kick WDDM command buffer submission immediately
    }

    int32_t wait_while_ring_slot(int step_idx) {
        const int32_t* p = h_while_io_mapped_->out_ring + step_idx;
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        for (;;) {
            if (*reinterpret_cast<const volatile int32_t*>(p) != -1) {
                break;
            }
            DENSE_CPU_PAUSE();
            if ((++spins & 1023u) == 0u) {
                const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (ms >= 50) {
                    const cudaError_t q = cudaStreamQuery(st_main_);
                    if (q == cudaSuccess) {
                        break;
                    }
                    if (q != cudaErrorNotReady) {
                        OPTC_CK(q);
                    }
                    if (ms >= 10000) {
                        signal_while_host_cancel();
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        break;
                    }
                    std::this_thread::yield();
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        return *reinterpret_cast<const volatile int32_t*>(p);
    }

    void ensure_t1_graph_captured() {
        if (use_spec_graph_ && mapped_io_ready_) {
            if (decode_graph_t1_mapped_exec_ != nullptr) return;
            std::memset(h_io_mapped_, 0, sizeof(dense_sampler::MappedIoBlock));
            h_io_mapped_->sample_params.top_k = 1;
            h_io_mapped_->sample_params.top_p = 1.0f;
            OPTC_CK(cudaStreamSynchronize(st_main_));

            OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
            dense_sampler::dense_stage_t1_inputs_kernel<<<1, 32, 0, st_main_>>>(
                d_io_mapped_, d_tok_in_, d_pos_ids_, d_sample_params_, d_token_counts_, shape_.vocab_size);
            forward_tokens(1, /*head_last_only=*/true, /*capture_taps=*/false);
            dense_sampler::launch_sample_dev(
                d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_io_mapped_->out_tok,
                1, shape_.vocab_size, d_sample_params_, d_token_counts_, st_main_);
            OPTC_CK(cudaStreamEndCapture(st_main_, &decode_graph_t1_mapped_));
            OPTC_CK(cudaGraphInstantiate(&decode_graph_t1_mapped_exec_, decode_graph_t1_mapped_, 0));
            return;
        }

        if (decode_graph_t1_exec_ != nullptr) return;

        // Safe dummy inputs at pos=0 during capture
        const int32_t zero_i = 0;
        dense_sampler::SampleParamsDevice sp{};
        sp.top_k = 1; sp.temperature = 0.0f; sp.top_p = 1.0f;
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_sample_params_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_tokens(1, /*head_last_only=*/true, /*capture_taps=*/false);
        dense_sampler::launch_sample_dev(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_,
            1, shape_.vocab_size, d_sample_params_, d_token_counts_, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &decode_graph_t1_));
        OPTC_CK(cudaGraphInstantiate(&decode_graph_t1_exec_, decode_graph_t1_, 0));
    }

    int32_t run_t1_graphed_step(int32_t tok_id, int32_t pos, bool use_pen = false) {
        if (use_spec_graph_ && mapped_io_ready_) {
            ensure_t1_graph_captured();
            h_io_mapped_->tok_in[0]     = tok_id;
            h_io_mapped_->pos_ids[0]    = pos;
            h_io_mapped_->use_pen       = use_pen ? 1 : 0;
            h_io_mapped_->sample_params = cur_sample_params_;
            *reinterpret_cast<volatile int32_t*>(&h_io_mapped_->out_tok[0]) = -1;
            std::atomic_thread_fence(std::memory_order_release);

            OPTC_CK(cudaGraphLaunch(decode_graph_t1_mapped_exec_, st_main_));
            wait_mapped_out_spin(1);
            return *reinterpret_cast<const volatile int32_t*>(&h_io_mapped_->out_tok[0]);
        }

        if (use_pen) {
            OPTC_CK(cudaMemcpyAsync(d_single_tok_tmp_, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            dense_sampler::dense_increment_token_counts_kernel<<<1, 32, 0, st_main_>>>(
                d_token_counts_, d_single_tok_tmp_, 1, shape_.vocab_size);
        }
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaGraphLaunch(decode_graph_t1_exec_, st_main_));
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
        int32_t out_tok = 0;
        OPTC_CK(cudaMemcpy(&out_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost));
        return out_tok;
    }

    int32_t sample_current_logits_dev(int32_t abs_pos) {
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &abs_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        dense_sampler::launch_sample_dev(
            d_logits_, d_argmax_val_, d_argmax_idx_, d_pos_ids_, d_out_tok_,
            1, shape_.vocab_size, d_sample_params_, d_token_counts_, st_main_);
        OPTC_CK(cudaEventRecord(ev_step_, st_main_));
        wddm_safe_wait_event(ev_step_);
        int32_t out_tok = 0;
        OPTC_CK(cudaMemcpy(&out_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost));
        return out_tok;
    }

    int32_t sample_current_logits_greedy(int32_t abs_pos) {
        return sample_current_logits_dev(abs_pos);
    }

    DensePrefixSnapshot capture_snapshot(const std::vector<int32_t>& tokens, int seq_len) {
        OPTC_CK(cudaStreamSynchronize(st_main_));
        DensePrefixSnapshot snap;
        snap.tokens  = tokens;
        snap.seq_len = seq_len;

        // SWA ring buffers
        snap.swa_kv_bf16.resize(static_cast<size_t>(n_swa_) * 2ULL * swa_ring_elems_);
        for (int s = 0; s < n_swa_; ++s) {
            uint16_t* dst_k = snap.swa_kv_bf16.data() + static_cast<size_t>(2 * s) * swa_ring_elems_;
            uint16_t* dst_v = snap.swa_kv_bf16.data() + static_cast<size_t>(2 * s + 1) * swa_ring_elems_;
            OPTC_CK(cudaMemcpy(dst_k, d_swa_k_[s], swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(dst_v, d_swa_v_[s], swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        }
        if (has_drafter_) {
            snap.draft_swa_kv_bf16.resize(static_cast<size_t>(dflash2_cfg_.n_layers) * 2ULL * draft_swa_ring_elems_);
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                uint16_t* dst_k = snap.draft_swa_kv_bf16.data() + static_cast<size_t>(2 * l) * draft_swa_ring_elems_;
                uint16_t* dst_v = snap.draft_swa_kv_bf16.data() + static_cast<size_t>(2 * l + 1) * draft_swa_ring_elems_;
                OPTC_CK(cudaMemcpy(dst_k, d_draft_swa_k_[l], draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                OPTC_CK(cudaMemcpy(dst_v, d_draft_swa_v_[l], draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
        }

        // Global NoPE active pages (ZERO BF16 host bytes when kv_mode != DENSE_KV_BF16!)
        const int n_pages = (seq_len + 511) / 512;
        snap.n_global_pages = n_pages;
        const size_t Hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D   = kernels::kDenseAttnHeadDim;
        if (n_global_ > 0 && n_pages > 0) {
            if (kv_mode_ == kernels::DENSE_KV_BF16) {
                const size_t per_l = static_cast<size_t>(n_pages) * Hkv * 512ULL * D;
                snap.global_kv_bf16.resize(static_cast<size_t>(n_global_) * 2ULL * per_l);
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpy(snap.global_kv_bf16.data() + static_cast<size_t>(2 * g) * per_l,
                                       d_glob_k_bf16_[g], per_l * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    OPTC_CK(cudaMemcpy(snap.global_kv_bf16.data() + static_cast<size_t>(2 * g + 1) * per_l,
                                       d_glob_v_bf16_[g], per_l * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                }
            } else {
                const size_t u32_per_blk = (kv_mode_ == kernels::DENSE_KV_K8V8) ? 256ULL : 128ULL;
                const size_t q_per_l  = static_cast<size_t>(n_pages) * Hkv * 128ULL * u32_per_blk;
                const size_t sc_per_l = static_cast<size_t>(n_pages) * Hkv * 128ULL * 8ULL;
                snap.global_kv_q.resize(static_cast<size_t>(n_global_) * q_per_l);
                snap.global_kv_sc.resize(static_cast<size_t>(n_global_) * sc_per_l);
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpy(snap.global_kv_q.data() + static_cast<size_t>(g) * q_per_l,
                                       d_glob_kv_q_[g], q_per_l * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    OPTC_CK(cudaMemcpy(snap.global_kv_sc.data() + static_cast<size_t>(g) * sc_per_l,
                                       d_glob_kv_sc_[g], sc_per_l * sizeof(float), cudaMemcpyDeviceToHost));
                }
            }
        }

        // Exact last logits
        snap.last_logits.resize(static_cast<size_t>(shape_.vocab_size));
        OPTC_CK(cudaMemcpy(snap.last_logits.data(), d_logits_,
                           static_cast<size_t>(shape_.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
        return snap;
    }

    void restore_snapshot(const DensePrefixSnapshot& snap) {
        for (int s = 0; s < n_swa_; ++s) {
            const uint16_t* src_k = snap.swa_kv_bf16.data() + static_cast<size_t>(2 * s) * swa_ring_elems_;
            const uint16_t* src_v = snap.swa_kv_bf16.data() + static_cast<size_t>(2 * s + 1) * swa_ring_elems_;
            OPTC_CK(cudaMemcpyAsync(d_swa_k_[s], src_k, swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_swa_v_[s], src_v, swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
        }
        if (has_drafter_ && !snap.draft_swa_kv_bf16.empty()) {
            for (int l = 0; l < dflash2_cfg_.n_layers; ++l) {
                const uint16_t* src_k = snap.draft_swa_kv_bf16.data() + static_cast<size_t>(2 * l) * draft_swa_ring_elems_;
                const uint16_t* src_v = snap.draft_swa_kv_bf16.data() + static_cast<size_t>(2 * l + 1) * draft_swa_ring_elems_;
                OPTC_CK(cudaMemcpyAsync(d_draft_swa_k_[l], src_k, draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_draft_swa_v_[l], src_v, draft_swa_ring_elems_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
            }
        }
        const int n_pages = snap.n_global_pages;
        const size_t Hkv = static_cast<size_t>(shape_.qsa_kv_heads);
        const size_t D   = kernels::kDenseAttnHeadDim;
        if (n_global_ > 0 && n_pages > 0) {
            if (kv_mode_ == kernels::DENSE_KV_BF16) {
                const size_t per_l = static_cast<size_t>(n_pages) * Hkv * 512ULL * D;
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpyAsync(d_glob_k_bf16_[g], snap.global_kv_bf16.data() + static_cast<size_t>(2 * g) * per_l,
                                            per_l * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_glob_v_bf16_[g], snap.global_kv_bf16.data() + static_cast<size_t>(2 * g + 1) * per_l,
                                            per_l * sizeof(uint16_t), cudaMemcpyHostToDevice, st_main_));
                }
            } else {
                const size_t u32_per_blk = (kv_mode_ == kernels::DENSE_KV_K8V8) ? 256ULL : 128ULL;
                const size_t q_per_l  = static_cast<size_t>(n_pages) * Hkv * 128ULL * u32_per_blk;
                const size_t sc_per_l = static_cast<size_t>(n_pages) * Hkv * 128ULL * 8ULL;
                for (int g = 0; g < n_global_; ++g) {
                    OPTC_CK(cudaMemcpyAsync(d_glob_kv_q_[g], snap.global_kv_q.data() + static_cast<size_t>(g) * q_per_l,
                                            q_per_l * sizeof(uint32_t), cudaMemcpyHostToDevice, st_main_));
                    OPTC_CK(cudaMemcpyAsync(d_glob_kv_sc_[g], snap.global_kv_sc.data() + static_cast<size_t>(g) * sc_per_l,
                                            sc_per_l * sizeof(float), cudaMemcpyHostToDevice, st_main_));
                }
            }
        }
        if (!snap.last_logits.empty()) {
            OPTC_CK(cudaMemcpyAsync(d_logits_, snap.last_logits.data(),
                                    static_cast<size_t>(shape_.vocab_size) * sizeof(float),
                                    cudaMemcpyHostToDevice, st_main_));
        }
    }

    void store_snapshot(DensePrefixSnapshot&& snap) {
        static constexpr size_t kMaxPrefixSnapshots = 4;
        if (prefix_cache_.size() >= kMaxPrefixSnapshots) {
            prefix_cache_.pop_front();
        }
        prefix_cache_.push_back(std::move(snap));
    }

    ServerConfig cfg_;
    std::shared_ptr<ITokenizer> tok_;
    std::shared_ptr<const IChatTemplate> chat_tmpl_;
    ModelShape shape_;
    cudaDeviceProp prop_{};
    RunnerInfo info_;
    LiveTelemetryHooks hooks_;

    float rms_norm_eps_            = 1e-5f;
    float post_norm_eps_           = 1e-8f;
    bool  sandwich_norms_          = true;
    bool  embed_norm_scaleless_    = true;
    float qk_scale_factor_         = 3.87f;
    float output_multiplier_       = 0.19611613513818404f;
    float final_logit_softcapping_ = 20.0f;

    kernels::DenseKvMode kv_mode_ = kernels::DENSE_KV_K8V8;
    int n_swa_ = 0;
    int n_global_ = 0;
    int max_ctx_ = 65536;
    int max_prefill_chunk_ = 256;
    int num_global_pages_ = 1;
    size_t swa_ring_elems_ = 0;

    std::unique_ptr<StaticVramArena> arena_;
    cudaStream_t st_main_ = nullptr;
    cudaEvent_t  ev_step_ = nullptr;
    cudaGraph_t     decode_graph_t1_             = nullptr;
    cudaGraphExec_t decode_graph_t1_exec_        = nullptr;
    cudaGraph_t     decode_graph_t1_mapped_      = nullptr;
    cudaGraphExec_t decode_graph_t1_mapped_exec_ = nullptr;
    cudaGraph_t     spec_round_graph_            = nullptr;
    cudaGraphExec_t spec_round_graph_exec_       = nullptr;
    cudaGraphExec_t decode_graph_while_exec_     = nullptr;

    bool                            use_spec_graph_   = true;
    bool                            use_while_decode_ = true;
    int                             while_chunk_steps_= 64;
    bool                            mapped_io_ready_  = false;
    bool                            while_io_ready_   = false;
    uint32_t                        mapped_sync_count_= 0;
    dense_sampler::MappedIoBlock*   h_io_mapped_      = nullptr;
    dense_sampler::MappedIoBlock*   d_io_mapped_      = nullptr;
    dense_sampler::WhileIoMapped*   h_while_io_mapped_= nullptr;
    dense_sampler::WhileIoMapped*   d_while_io_mapped_= nullptr;
    dense_sampler::SampleParamsDevice cur_sample_params_{};

    DenseEmbedView  embed_;
    DenseLmHeadView lm_head_;
    const float*    final_norm_w_ = nullptr;
    std::vector<DenseLayerWeights> layers_;
    std::vector<int32_t> eos_ids_;

    // SWA ring buffers & Global paged KV pools
    std::vector<__nv_bfloat16*> d_swa_k_;
    std::vector<__nv_bfloat16*> d_swa_v_;
    std::vector<__nv_bfloat16*> d_glob_k_bf16_;
    std::vector<__nv_bfloat16*> d_glob_v_bf16_;
    std::vector<uint32_t*>      d_glob_kv_q_;
    std::vector<float*>         d_glob_kv_sc_;
    int32_t*                    d_page_table_ = nullptr;

    // Scratch & sampling buffers
    __nv_bfloat16* d_h_         = nullptr;
    __nv_bfloat16* d_x_         = nullptr;
    __nv_bfloat16* d_sub_out_   = nullptr;
    __nv_bfloat16* d_qkvg_      = nullptr;
    __nv_bfloat16* d_q_scratch_ = nullptr;
    __nv_bfloat16* d_attn_out_  = nullptr;
    __nv_bfloat16* d_k_chunk_   = nullptr;
    __nv_bfloat16* d_v_chunk_   = nullptr;
    __nv_bfloat16* d_gate_up_   = nullptr;
    __nv_bfloat16* d_mlp_mid_   = nullptr;
    __nv_bfloat16* d_tap_buf_   = nullptr;

    float*   d_part_m_     = nullptr;
    float*   d_part_l_     = nullptr;
    float*   d_part_o_     = nullptr;
    float*   d_logits_     = nullptr;
    float*   d_argmax_val_ = nullptr;
    int32_t* d_argmax_idx_ = nullptr;
    int32_t* d_token_counts_   = nullptr;
    int32_t* d_tok_in_         = nullptr;
    int32_t* d_pos_ids_        = nullptr;
    int32_t* d_out_tok_        = nullptr;
    int32_t* d_single_tok_tmp_ = nullptr;
    dense_sampler::SampleParamsDevice* d_sample_params_ = nullptr;
    dense_sampler::WhileControlDevice* d_while_ctrl_    = nullptr;
    // Reusable prefill pre-quant activation scratch (provisioned for Wave M2-1)
    void*     prequant_scratch_       = nullptr;
    size_t    prequant_scratch_bytes_ = 0;
    uint32_t* prequant_x_q4_          = nullptr;
    uint8_t*  prequant_x_s1_          = nullptr;
    // Reusable T=2..16 Split-K scratch (provisioned for Wave M2-2a)
    float*    d_splitk_y_part_        = nullptr;
    uint32_t* d_splitk_done_ctr_      = nullptr;

    // Optional Phase 1B DFlash-2 Speculative Drafter state (zero allocations when !has_drafter_)
    bool           has_drafter_ = false;
    int            n_taps_      = 0;
    DFlash2Config  dflash2_cfg_;
    DFlash2Weights dflash2_w_;
    size_t         draft_swa_ring_elems_ = 0;
    std::vector<__nv_bfloat16*> d_draft_swa_k_;
    std::vector<__nv_bfloat16*> d_draft_swa_v_;
    std::vector<__nv_bfloat16*> d_swa_bak_k_;
    std::vector<__nv_bfloat16*> d_swa_bak_v_;
    __nv_bfloat16* d_draft_ctx_proj_   = nullptr;
    __nv_bfloat16* d_draft_ctx_        = nullptr;
    __nv_bfloat16* d_draft_ctx_kv_     = nullptr;
    __nv_bfloat16* d_draft_h_          = nullptr;
    __nv_bfloat16* d_draft_x_          = nullptr;
    __nv_bfloat16* d_draft_conv_out_   = nullptr;
    __nv_bfloat16* d_draft_delta_      = nullptr;
    __nv_bfloat16* d_draft_qkv_        = nullptr;
    __nv_bfloat16* d_draft_q_          = nullptr;
    __nv_bfloat16* d_draft_attn_out_   = nullptr;
    __nv_bfloat16* d_draft_k_blk_      = nullptr;
    __nv_bfloat16* d_draft_v_blk_      = nullptr;
    __nv_bfloat16* d_draft_gate_up_    = nullptr;
    __nv_bfloat16* d_draft_mlp_mid_    = nullptr;
    __nv_bfloat16* d_draft_z_          = nullptr;
    float*         d_draft_topk_val_   = nullptr;
    int32_t*       d_draft_topk_idx_   = nullptr;
    float*         d_draft_cand_unary_ = nullptr;
    int32_t*       d_draft_cand_ids_   = nullptr;
    int32_t*       d_draft_block_toks_ = nullptr;
    int32_t*       d_draft_pen_tmp_    = nullptr;
    int32_t*       d_draft_anchor_tok_ = nullptr;
    int32_t*       d_draft_anchor_pos_ = nullptr;
    float*         d_draft_temp_       = nullptr;
    uint64_t*      d_draft_seed_       = nullptr;
    __nv_bfloat16** d_swa_k_ptrs_      = nullptr;
    __nv_bfloat16** d_swa_v_ptrs_      = nullptr;
    __nv_bfloat16** d_swa_bak_k_ptrs_  = nullptr;
    __nv_bfloat16** d_swa_bak_v_ptrs_  = nullptr;

    std::deque<DensePrefixSnapshot> prefix_cache_;
    std::mutex mu_;
};

} // namespace

std::unique_ptr<IModelRunner> create_dense_hybrid_runner(
    const ServerConfig& cfg,
    std::shared_ptr<ITokenizer> tok,
    std::function<void()> finish_tok_load,
    std::shared_ptr<const IChatTemplate> chat_tmpl,
    const ParsedModelMeta& parsed_meta)
{
    return std::make_unique<DenseHybridRunner>(
        cfg, std::move(tok), std::move(finish_tok_load), std::move(chat_tmpl), parsed_meta);
}

} // namespace optc
