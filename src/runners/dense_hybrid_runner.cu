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
#include <vector>

namespace optc {
namespace {

// Self-contained 0B-spill, 0B-stack dense argmax + Top-K (K <= 64) + Top-P + Philox4x32-10
// Gumbel-Max sampler (internal linkage only -> zero LNK2005 with qwen4_runner.obj!).
namespace dense_sampler {

static constexpr int kMaxTopK      = 64;
static constexpr int kStage1Blocks = 256;

struct SampleParamsDevice {
    int32_t  top_k;
    float    temperature;
    float    top_p;
    uint64_t seed;
    float    presence_penalty;
    float    frequency_penalty;
};

__device__ __forceinline__ void store_release_sys_s32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile int32_t*>(ptr) = val;
#endif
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
    int idx, int V, bool use_pen, float pres_pen, float freq_pen
) {
    if (idx >= V) return -1e30f;
    float v = row[idx];
    if (use_pen) {
        const int32_t c = token_counts[idx];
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
    const int32_t* __restrict__ token_counts     // optional [V]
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

    if (K_eff == 1) {
        float   bv = -1e30f;
        int32_t bi = 0x7fffffff;
        const int stride = kStage1Blocks * 256;
        for (int idx = b * 256 + tid; idx < V; idx += stride) {
            const float v = load_penalized_logit(row, token_counts, idx, V, use_pen, sp.presence_penalty, sp.frequency_penalty);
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
    float v0 = load_penalized_logit(row, token_counts, i0, V, use_pen, sp.presence_penalty, sp.frequency_penalty);
    float v1 = load_penalized_logit(row, token_counts, i1, V, use_pen, sp.presence_penalty, sp.frequency_penalty);
    float v2 = load_penalized_logit(row, token_counts, i2, V, use_pen, sp.presence_penalty, sp.frequency_penalty);
    float v3 = load_penalized_logit(row, token_counts, i3, V, use_pen, sp.presence_penalty, sp.frequency_penalty);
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
    cudaStream_t stream
) {
    dense_sample_stage1_kernel<<<dim3(kStage1Blocks, T), 256, 0, stream>>>(
        Logits, blk_val, blk_idx, V, d_params, d_token_counts);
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

struct DensePrefixSnapshot {
    std::vector<int32_t> tokens;
    int seq_len = 0;
    // SWA ring buffers (BF16): [n_swa * 2 * Hkv * swa_window * 128]
    std::vector<uint16_t> swa_kv_bf16;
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

        // Open container and inspect exact weight footprint
        OptcReader rd(cfg_.model_path);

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

        max_prefill_chunk_ = (cfg_.prefill_chunk_override > 0) ? cfg_.prefill_chunk_override : 256;
        if (max_prefill_chunk_ < 32) max_prefill_chunk_ = 32;
        if (max_prefill_chunk_ > 1024) max_prefill_chunk_ = 1024;
        if (max_prefill_chunk_ > max_ctx_) max_prefill_chunk_ = max_ctx_;

        // Exact weights bytes (including possible BF16 -> FP32 norm promotion)
        size_t weights_bytes = 0;
        for (const auto& ent : rd.entries()) {
            size_t nb = static_cast<size_t>(ent.nbytes);
            if (std::string(ent.name).find("norm") != std::string::npos &&
                ent.format == static_cast<uint8_t>(QuantFormat::BF16)) {
                nb *= 2;
            }
            weights_bytes += (nb + StaticVramArena::kAlign - 1) & ~(StaticVramArena::kAlign - 1);
        }

        // Exact SWA ring buffer bytes (fixed BF16, fits in 96 MiB L2 for 30B!)
        const size_t swa_per_layer_elems =
            static_cast<size_t>(shape_.qsa_kv_heads) * static_cast<size_t>(std::max(1, shape_.swa_window)) * kernels::kDenseAttnHeadDim;
        const size_t swa_total_bytes =
            static_cast<size_t>(n_swa_) * 2ULL * ((swa_per_layer_elems * sizeof(__nv_bfloat16) + 255ULL) & ~255ULL);

        // Per-page bytes across ALL Global NoPE layers
        const size_t global_per_page_bytes = compute_global_kv_bytes_per_page();

        // Scratch & activations budget
        const size_t scratch_bytes = compute_scratch_bytes(max_prefill_chunk_);

        // Respect free VRAM / --vram-mb ceiling, scaling max_ctx_ down safely if needed
        size_t free_vram = 0, total_vram = 0;
        OPTC_CK(cudaMemGetInfo(&free_vram, &total_vram));
        const size_t vram_cap = (cfg_.vram_mb_override > 0)
            ? (static_cast<size_t>(cfg_.vram_mb_override) << 20)
            : ((free_vram > (1200ULL << 20)) ? (free_vram - (1200ULL << 20)) : (free_vram * 85 / 100));

        const size_t base_fixed = weights_bytes + swa_total_bytes + scratch_bytes + (48ULL << 20);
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
        info_.drafter_label = "none";

        printf("[DENSE-HYBRID] Loaded %s (%dL = %d SWA-%d + %d Global-NoPE, H=%d, I=%d, %dQ/%dKV D=128, V=%d) | "
               "KV=%s max_ctx=%d | Arena=%.1f/%.1f MiB\n",
               info_.model_id.c_str(), shape_.n_layers, n_swa_, shape_.swa_window, n_global_,
               shape_.hidden_size, shape_.dense_intermediate, shape_.qsa_q_heads, shape_.qsa_kv_heads,
               shape_.vocab_size, info_.kv_label.c_str(), max_ctx_,
               arena_->used_bytes() / (1024.0 * 1024.0), arena_->capacity_bytes() / (1024.0 * 1024.0));
        fflush(stdout);
    }

    ~DenseHybridRunner() override {
        stop_background_warmup();
        if (decode_graph_t1_exec_) cudaGraphExecDestroy(decode_graph_t1_exec_);
        if (decode_graph_t1_) cudaGraphDestroy(decode_graph_t1_);
        if (ev_step_) cudaEventDestroy(ev_step_);
        if (st_main_) cudaStreamDestroy(st_main_);
    }

    RunnerInfo info() const override { return info_; }

    std::string health_extra_json() const override {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      ",\"arch\":\"dense_hybrid\",\"kv_mode\":\"%s\",\"max_context\":%d,\"vram_used_mb\":%.1f",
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
        // Capture T=1 CUDA Graph eagerly once (fast, deterministic, zero background GPU contention)
        std::lock_guard<std::mutex> lk(mu_);
        ensure_t1_graph_captured();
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
        OPTC_CK(cudaMemcpyAsync(d_sample_params_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));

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
        OPTC_CK(cudaMemcpyAsync(d_sample_params_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));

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

        for (int step = 0; step < max_gen; ++step) {
            const int32_t tok = next_tok;
            if (is_eos_token(tok)) {
                st.finish_reason = "stop";
                break;
            }

            ++emitted;
            hooks_.emit_tokens(1);

            const std::string piece = tok_->decode_stream_piece(tok, utf8_carry);
            const bool hit_stop = stop_filter.push(piece, cb, req.stream, non_stream_acc, client_ok);
            if (hit_stop) {
                st.finish_reason = "stop";
                break;
            }
            if (req.stream && !client_ok) {
                st.finish_reason = "stop";
                break;
            }
            if (step + 1 >= max_gen || cur_pos >= max_ctx_ - 1) {
                break;
            }

            // Update per-request token counts for presence/frequency penalty (Check 10!)
            if (eff_pres != 0.0f || eff_freq != 0.0f) {
                OPTC_CK(cudaMemcpyAsync(d_single_tok_tmp_, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                dense_sampler::dense_increment_token_counts_kernel<<<1, 32, 0, st_main_>>>(
                    d_token_counts_, d_single_tok_tmp_, 1, shape_.vocab_size);
            }

            // Run 100% CUDA-Graphed T=1 decode step!
            next_tok = run_t1_graphed_step(tok, cur_pos);
            ++cur_pos;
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
        const size_t tap_cnt = shape_.tap_layers.size();

        size_t tot = 0;
        tot += align256(T * H * sizeof(__nv_bfloat16)) * 3;          // dH, dX, dSubOut
        tot += align256(T * C_qkvg * sizeof(__nv_bfloat16));         // dQkvg
        tot += align256(T * C_q * sizeof(__nv_bfloat16)) * 2;        // dQScratch, dAttnOut
        tot += align256(T * C_kv * sizeof(__nv_bfloat16)) * 2;       // dKChunk, dVChunk (Lock #4!)
        tot += align256(T * (2 * I) * sizeof(__nv_bfloat16));        // dGateUp
        tot += align256(T * I * sizeof(__nv_bfloat16));              // dMlpMid
        tot += align256(16ULL * shape_.qsa_q_heads * max_splits * sizeof(float)) * 2; // part_m, part_l
        tot += align256(16ULL * shape_.qsa_q_heads * max_splits * kernels::kDenseAttnHeadDim * sizeof(float)); // part_o
        tot += align256(16ULL * V * sizeof(float));                  // dLogits (up to T=16 for DFlash-2!)
        tot += align256(16ULL * 256ULL * dense_sampler::kMaxTopK * sizeof(float));
        tot += align256(16ULL * 256ULL * dense_sampler::kMaxTopK * sizeof(int32_t));
        tot += align256(V * sizeof(int32_t));                        // dTokenCounts
        tot += align256(T * sizeof(int32_t)) * 2;                    // dTokIn, dPosIds
        tot += align256(static_cast<size_t>((max_ctx_ + 511) / 512) * sizeof(int32_t)); // dPageTable
        if (tap_cnt > 0) {
            tot += align256(tap_cnt * 16ULL * H * sizeof(__nv_bfloat16)); // Phase 1B DFlash-2 tap ring!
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

            for (int ts = 0; ts < static_cast<int>(shape_.tap_layers.size()); ++ts) {
                if (shape_.tap_layers[ts] == i) { L.tap_slot = ts; break; }
            }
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

        if (!shape_.tap_layers.empty()) {
            d_tap_buf_ = arena_->alloc_typed<__nv_bfloat16>(shape_.tap_layers.size() * 16ULL * H);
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
    }

    void reset_kv_and_counts() {
        reset_kv_only();
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(shape_.vocab_size) * sizeof(int32_t), st_main_));
    }

    void run_linear(const __nv_bfloat16* X, const DenseLinearView& W, __nv_bfloat16* Y, int T) {
        if (W.is_nvfp4()) {
            kernels::launch_nvfp4_dense_linear(
                X, W.q4, W.s1, W.s2, Y, T, W.N, W.K, st_main_,
                nullptr, nullptr, nullptr, nullptr, /*bf16_act_prefill=*/true);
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

    // Core T-token forward pass (T=1 for CUDA Graph decode, T=2..16 for DFlash-2 verify, T>16 for prefill).
    // If `head_last_only == true`, computes logits only for token index `T - 1` into `d_logits_[0..V-1]`.
    void forward_tokens(int T, bool head_last_only, bool capture_taps = false) {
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
            // + optional Phase 1B DFlash-2 tap capture after target layers {1, 13, 25, 37, 49}!
            const float* next_pre_w = (i + 1 < shape_.n_layers) ? layers_[i + 1].input_norm : final_norm_w_;
            __nv_bfloat16* tap_dst = (capture_taps && d_tap_buf_ != nullptr && L.tap_slot >= 0 && T <= 16)
                ? (d_tap_buf_ + static_cast<size_t>(L.tap_slot) * 16ULL * H)
                : nullptr;
            kernels::launch_post_norm_res_pre_norm_f32w(
                d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, d_x_,
                T, H, post_norm_eps_, rms_norm_eps_, st_main_, tap_dst);
        }

        // 4. Final LM Head + FP32 output_multiplier + tanh softcapping
        if (head_last_only) {
            run_lm_head(d_x_ + static_cast<size_t>(T - 1) * H, 1);
        } else {
            run_lm_head(d_x_, T);
        }
    }

    void prefill_tokens(const int32_t* toks, int n_toks, int start_pos) {
        if (n_toks <= 0) return;
        std::vector<int32_t> pos_buf(static_cast<size_t>(max_prefill_chunk_));
        int off = 0;
        while (off < n_toks) {
            const int chunk = std::min(max_prefill_chunk_, n_toks - off);
            const bool is_last_chunk = (off + chunk == n_toks);
            for (int k = 0; k < chunk; ++k) pos_buf[k] = start_pos + off + k;
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, toks + off, static_cast<size_t>(chunk) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf.data(), static_cast<size_t>(chunk) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st_main_));
            // Compute logits only on the very last chunk!
            if (is_last_chunk) {
                forward_tokens(chunk, /*head_last_only=*/true, /*capture_taps=*/false);
            } else {
                forward_tokens_no_head(chunk);
            }
            off += chunk;
        }
    }

    void forward_tokens_no_head(int T) {
        const int H   = shape_.hidden_size;
        const int I   = shape_.dense_intermediate;
        const int Hq  = shape_.qsa_q_heads;
        const int Hkv = shape_.qsa_kv_heads;

        if (embed_.q4 != nullptr) {
            kernels::launch_nvfp4_embed_lookup_norm(
                d_tok_in_, embed_.q4, embed_.s1, embed_.s2, d_h_,
                T, embed_.V, H, embed_norm_scaleless_, rms_norm_eps_, st_main_);
        } else {
            kernels::launch_bf16_embed_lookup_norm(
                d_tok_in_, embed_.bf16, d_h_,
                T, embed_.V, H, embed_norm_scaleless_, rms_norm_eps_, st_main_);
        }
        kernels::launch_rmsnorm_bf16_f32w(d_h_, layers_[0].input_norm, d_x_, T, H, rms_norm_eps_, st_main_);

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
            kernels::launch_post_norm_res_pre_norm_f32w(
                d_h_, d_sub_out_, L.post_attn_norm, L.pre_ffn_norm, d_x_,
                T, H, post_norm_eps_, rms_norm_eps_, st_main_);
            run_linear(d_x_, L.gate_up, d_gate_up_, T);
            kernels::launch_swiglu_packed_bf16(d_gate_up_, d_mlp_mid_, T, I, st_main_);
            run_linear(d_mlp_mid_, L.down_proj, d_sub_out_, T);
            const float* next_pre_w = (i + 1 < shape_.n_layers) ? layers_[i + 1].input_norm : nullptr;
            kernels::launch_post_norm_res_pre_norm_f32w(
                d_h_, d_sub_out_, L.post_ffn_norm, next_pre_w, (next_pre_w ? d_x_ : nullptr),
                T, H, post_norm_eps_, rms_norm_eps_, st_main_);
        }
    }

    void ensure_t1_graph_captured() {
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

    int32_t run_t1_graphed_step(int32_t tok_id, int32_t pos) {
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
    cudaGraph_t     decode_graph_t1_      = nullptr;
    cudaGraphExec_t decode_graph_t1_exec_ = nullptr;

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
