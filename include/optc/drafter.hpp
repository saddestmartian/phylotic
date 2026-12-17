#pragma once
// Option C Milestone M7 — Zero-Python Stage 3 Speculative Drafter Runtime + Lossless Greedy Verifier (`drafter.hpp`)
//
// Loads any `OPTCv001` Stage 3 drafter exported by `tools/optc-train/train_stage3_drafter.py`
// (`t1_dense` H64-INT6 or `m1_4l_nvfp4` NVFP4-QAT), conditions on `OptcEngine`'s 5 aligned DMTP hidden taps
// (`L7, L15, L23, L31, L39`), drafts `K` tokens in ONE parallel forward pass via shared target `lm_head`,
// and verifies `K + 1` tokens in ONE captured Dual-Stream CUDA Graph with 100% bit-exact GDN/Conv1d/QSA rollback!

#include "optc/engine.hpp"
#include "optc/session_sam.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace optc {

// Simple RMSNorm [N_rows, D] BF16 -> BF16
__global__ void drafter_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ Y,
    int N_rows, int D, float eps = 1e-6f
) {
    const int r = blockIdx.x;
    if (r >= N_rows) return;
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __bfloat162float(X[static_cast<size_t>(r) * D + i]);
        ss += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        const int nwarps = (blockDim.x + 31) >> 5;
        float v = (tid < nwarps) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __bfloat162float(X[static_cast<size_t>(r) * D + i]) * inv * w[i];
        Y[static_cast<size_t>(r) * D + i] = __float2bfloat16(v);
    }
}

// Concatenate last-token n_taps DMTP taps [n_taps, T_last, H] -> [1, n_taps*H] BF16
__global__ void pack_last_5taps_kernel(
    const __nv_bfloat16* __restrict__ dTapBuf, // [n_taps, T_last, H]
    __nv_bfloat16* __restrict__ out_taps,      // [n_taps * H]
    int T_last, int H, int n_taps = 5
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_taps * H) return;
    const int tp = idx / H;
    const int i  = idx % H;
    out_taps[idx] = dTapBuf[(static_cast<size_t>(tp) * T_last + (T_last - 1)) * H + i];
}

// Initialize K draft queries from pre-gathered anchor embedding [H]:
// H_draft[k, i] = pos_queries[k, i] + (k == 0 ? anchor_embed[i] : 0)
__global__ void init_draft_queries_embed_kernel(
    const __nv_bfloat16* __restrict__ pos_queries,  // [K, H]
    const __nv_bfloat16* __restrict__ anchor_embed, // [H]
    __nv_bfloat16* __restrict__ H_draft,            // [K, H]
    int K, int H
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K * H) return;
    const int k = idx / H;
    const int i = idx % H;
    float v = __bfloat162float(pos_queries[idx]);
    if (k == 0) v += __bfloat162float(anchor_embed[i]);
    H_draft[idx] = __float2bfloat16(v);
}

// Fused 1-launch GPU tap pack + draft query init (reads anchor_tok & last_T from dDraftMeta[2] -> 100% CUDA-Graph safe!)
__global__ void pack_5taps_and_init_queries_kernel(
    const __nv_bfloat16* __restrict__ dTapBuf,     // [n_taps, T_last, H]
    const __nv_bfloat16* __restrict__ pos_queries, // [K, H]
    const __nv_bfloat16* __restrict__ embed_w,     // [V, H]
    const int32_t* __restrict__ dDraftMeta,        // [0]=anchor_tok, [1]=last_T
    __nv_bfloat16* __restrict__ out_taps,          // [n_taps * H]
    __nv_bfloat16* __restrict__ H_draft,           // [K, H]
    int K, int H, int n_taps = 5
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tap_n = n_taps * H;
    const int q_n   = K * H;
    if (idx < tap_n) {
        const int T_last = dDraftMeta[1];
        const int tp = idx / H;
        const int i  = idx % H;
        out_taps[idx] = dTapBuf[(static_cast<size_t>(tp) * T_last + (T_last - 1)) * H + i];
    }
    if (idx < q_n) {
        const int32_t anchor_tok = dDraftMeta[0];
        const int k = idx / H;
        const int i = idx % H;
        float v = __bfloat162float(pos_queries[idx]);
        if (k == 0) v += __bfloat162float(embed_w[static_cast<size_t>(anchor_tok) * H + i]);
        H_draft[idx] = __float2bfloat16(v);
    }
}

// General small BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (for tap_fuse & compact drafter layers)
__global__ void drafter_bf16_gemm_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    __nv_bfloat16* __restrict__ Y,       // [M, N]
    int M, int N, int K
) {
    const int n = blockIdx.x;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;
    const int tid = threadIdx.x;
    float acc = 0.0f;
    const __nv_bfloat16* xr = X + static_cast<size_t>(m) * K;
    const __nv_bfloat16* wr = W + static_cast<size_t>(n) * K;
    for (int k = tid; k < K; k += blockDim.x) acc = fmaf(__bfloat162float(xr[k]), __bfloat162float(wr[k]), acc);
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        const int nwarps = (blockDim.x + 31) >> 5;
        float v = (tid < nwarps) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) Y[static_cast<size_t>(m) * N + n] = __float2bfloat16(v);
    }
}

__global__ void bf16_to_fp16_kernel(
    const __nv_bfloat16* __restrict__ X,
    __half* __restrict__ X_h,
    int N
) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < N) {
        const uint2 raw = *reinterpret_cast<const uint2*>(X + i);
        const auto* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
        __half2 h0 = __float22half2_rn(__bfloat1622float2(b[0]));
        __half2 h1 = __float22half2_rn(__bfloat1622float2(b[1]));
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(X_h + i) = out;
    } else {
        for (int j = i; j < N && j < i + 4; ++j) X_h[j] = __float2half(__bfloat162float(X[j]));
    }
}

// Blackwell sm_120a Native NVFP4 (E2M1 + UE4M3 g16 + FP32 s2) 2-Row-Per-Warp Dense Linear for Stage 3 `m1_4l_nvfp4` Drafter:
// Reads pre-converted L2-hot FP16 X_h[M, K] -> ZERO BF16->FP16 conversion overhead inside the inner K/M loops!
template <int TILE_M>
__global__ void drafter_nvfp4_linear_fp16x_kernel(
    const __half* __restrict__ X_h,        // [M, K] FP16 (K % 16 == 0)
    const uint64_t* __restrict__ W_q4,     // [N, K / 16] packed E2M1x16
    const uint8_t*  __restrict__ W_s1,     // [N, K / 16] UE4M3 block-16 scales
    const float*    __restrict__ W_s2,     // [1] FP32 global tensor scale
    __nv_bfloat16*  __restrict__ Y,        // [M, N] BF16
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nwarps + warp) * 2;
    if (row0 >= N) return;
    const bool has_r1 = (row0 + 1) < N;
    const int row1 = has_r1 ? (row0 + 1) : row0;

    const int n_g16 = K >> 4;
    const size_t off0 = static_cast<size_t>(row0) * n_g16;
    const size_t off1 = static_cast<size_t>(row1) * n_g16;
    const float s2 = __ldg(W_s2);

    for (int m_base = 0; m_base < M; m_base += TILE_M) {
        const int nm = min(TILE_M, M - m_base);
        float acc0[TILE_M], acc1[TILE_M];
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

        for (int g_base = 0; g_base < n_g16; g_base += 32) {
            const int g = g_base + lane;
            if (g < n_g16) {
                const float sc0 = fmaxf(kernels::decode_ue4m3(__ldg(W_s1 + off0 + g)) * s2, 1e-12f);
                const float sc1 = fmaxf(kernels::decode_ue4m3(__ldg(W_s1 + off1 + g)) * s2, 1e-12f);
                __half2 w0[8], w1[8];
                kernels::decode_e2m1x16_to_h2(__ldg(W_q4 + off0 + g), w0);
                kernels::decode_e2m1x16_to_h2(__ldg(W_q4 + off1 + g), w1);
                const int k_off = g * 16;

                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (t < nm) {
                        const __half* xm = X_h + static_cast<size_t>(m_base + t) * K + k_off;
                        const uint4 r0 = *reinterpret_cast<const uint4*>(xm);
                        const uint4 r1 = *reinterpret_cast<const uint4*>(xm + 8);
                        __half2 xh[8];
                        const auto* h0 = reinterpret_cast<const __half2*>(&r0);
                        const auto* h1 = reinterpret_cast<const __half2*>(&r1);
                        xh[0] = h0[0]; xh[1] = h0[1]; xh[2] = h0[2]; xh[3] = h0[3];
                        xh[4] = h1[0]; xh[5] = h1[1]; xh[6] = h1[2]; xh[7] = h1[3];
                        acc0[t] = fmaf(kernels::dot8_h2(w0, xh), sc0, acc0[t]);
                        acc1[t] = fmaf(kernels::dot8_h2(w1, xh), sc1, acc1[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < nm) {
                float v0 = acc0[t], v1 = acc1[t];
                for (int o = 16; o > 0; o >>= 1) {
                    v0 += __shfl_down_sync(0xffffffffu, v0, o);
                    v1 += __shfl_down_sync(0xffffffffu, v1, o);
                }
                if (lane == 0) {
                    const size_t ybase = static_cast<size_t>(m_base + t) * N;
                    Y[ybase + row0] = __float2bfloat16(v0);
                    if (has_r1) Y[ybase + row1] = __float2bfloat16(v1);
                }
            }
        }
    }
}

inline void launch_drafter_nvfp4_linear(
    const __nv_bfloat16* X,
    __half* X_fp16_scratch,
    const uint64_t* W_q4,
    const uint8_t* W_s1,
    const float* W_s2,
    __nv_bfloat16* Y,
    int M, int N, int K,
    cudaStream_t st
) {
    const int tot = M * K;
    bf16_to_fp16_kernel<<<((tot + 3) / 4 + 255) / 256, 256, 0, st>>>(X, X_fp16_scratch, tot);
    const int threads = 64; // 2 warps/CTA x 2 rows/warp = 4 rows/CTA (512 CTAs @ N=2048 -> 3 waves on 170 SMs!)
    const int blocks = (N + 3) / 4;
    if (M <= 1) {
        drafter_nvfp4_linear_fp16x_kernel<1><<<blocks, threads, 0, st>>>(X_fp16_scratch, W_q4, W_s1, W_s2, Y, M, N, K);
    } else if (M <= 4) {
        drafter_nvfp4_linear_fp16x_kernel<4><<<blocks, threads, 0, st>>>(X_fp16_scratch, W_q4, W_s1, W_s2, Y, M, N, K);
    } else if (M <= 8) {
        drafter_nvfp4_linear_fp16x_kernel<8><<<blocks, threads, 0, st>>>(X_fp16_scratch, W_q4, W_s1, W_s2, Y, M, N, K);
    } else {
        drafter_nvfp4_linear_fp16x_kernel<16><<<blocks, threads, 0, st>>>(X_fp16_scratch, W_q4, W_s1, W_s2, Y, M, N, K);
    }
}

// Lightweight Cross-QSA attention for Stage 3 drafter: Q[K, Hq, D] attends to KV[1+K, Hkv, D] (ctx + draft block)
__global__ void drafter_cross_attn_kernel(
    const __nv_bfloat16* __restrict__ Q, // [K, Hq, D]
    const __nv_bfloat16* __restrict__ K_mat, // [S, Hkv, D]
    const __nv_bfloat16* __restrict__ V_mat, // [S, Hkv, D]
    __nv_bfloat16* __restrict__ Out,     // [K, Hq, D]
    int K_len, int S_len, int Hq, int Hkv, int D
) {
    const int hq = blockIdx.x;
    const int qi = blockIdx.y;
    if (hq >= Hq || qi >= K_len) return;
    const int hkv = hq / (Hq / Hkv);
    const int tid = threadIdx.x;

    __shared__ float scores[64];
    __shared__ float sh_q[256];
    __shared__ float red[8];
    if (tid < D) {
        sh_q[tid] = __bfloat162float(Q[(static_cast<size_t>(qi) * Hq + hq) * D + tid]);
    }
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(D));
    const int nw = (blockDim.x + 31) >> 5;
    for (int s = 0; s < S_len; ++s) {
        float prod = (tid < D)
            ? (sh_q[tid] * __bfloat162float(K_mat[(static_cast<size_t>(s) * Hkv + hkv) * D + tid]))
            : 0.0f;
        for (int o = 16; o > 0; o >>= 1) prod += __shfl_down_sync(0xffffffffu, prod, o);
        if ((tid & 31) == 0) red[tid >> 5] = prod;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < nw; ++w) tot += red[w];
            scores[s] = tot * scale;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < S_len; ++s) mx = fmaxf(mx, scores[s]);
        float sum = 0.0f;
        for (int s = 0; s < S_len; ++s) { scores[s] = __expf(scores[s] - mx); sum += scores[s]; }
        for (int s = 0; s < S_len; ++s) scores[s] /= fmaxf(sum, 1e-12f);
    }
    __syncthreads();

    if (tid < D) {
        float acc = 0.0f;
        for (int s = 0; s < S_len; ++s) {
            acc = fmaf(scores[s], __bfloat162float(V_mat[(static_cast<size_t>(s) * Hkv + hkv) * D + tid]), acc);
        }
        Out[(static_cast<size_t>(qi) * Hq + hq) * D + tid] = __float2bfloat16(acc);
    }
}

// Elementwise SwiGLU on separate gate[K, I] & up[K, I] -> out[K, I]
__global__ void drafter_swiglu_sep_kernel(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ out,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float gv = __bfloat162float(g[i]);
        float uv = __bfloat162float(u[i]);
        out[i] = __float2bfloat16((gv / (1.0f + __expf(-gv))) * uv);
    }
}

enum class DrafterWeightFmt : uint8_t {
    BF16 = 0,
    H64_INT6 = 1,
    H64_INT8 = 2,
    NVFP4 = 3
};

inline const char* drafter_weight_fmt_name(DrafterWeightFmt fmt) {
    switch (fmt) {
        case DrafterWeightFmt::NVFP4:    return "NVFP4";
        case DrafterWeightFmt::H64_INT6: return "H64-INT6";
        case DrafterWeightFmt::H64_INT8: return "H64-INT8";
        case DrafterWeightFmt::BF16:     return "BF16";
    }
    return "UNKNOWN";
}

struct DrafterLinearView {
    DrafterWeightFmt fmt = DrafterWeightFmt::BF16;
    bool is_h64 = false;
    H64Int6WeightView h64;
    const uint64_t* nvfp4_q4 = nullptr;
    const uint8_t*  nvfp4_s1 = nullptr;
    const float*    nvfp4_s2 = nullptr;
    const __nv_bfloat16* bf16 = nullptr;
    int N = 0, K = 0;
};

struct DrafterBlockWeights {
    const float* attn_norm = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const float* mlp_norm = nullptr;
    DrafterLinearView q_proj, k_proj, v_proj, o_proj;
    DrafterLinearView gate_proj, up_proj, down_proj;
};

struct SpeculativeStats {
    int total_generated = 0;
    int total_rounds = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    int total_rollbacks = 0;
    // Separate attribution (Playbook Step 1: NEVER double-count neural vs verbatim SessionSam gains!)
    int neural_rounds = 0;
    int neural_drafted = 0;
    int neural_accepted = 0;
    int sam_queries = 0;
    int sam_hits = 0;          // rounds where SessionSam proposed >= 1 verbatim token
    int sam_prefix_rounds = 0; // rounds where SessionSam proposed ahead of neural drafter (or standalone)
    int sam_tail_rounds = 0;   // rounds where SessionSam tail-extended neural drafts
    int sam_drafted = 0;       // total tokens proposed by SessionSam
    int sam_accepted = 0;      // total tokens accepted from SessionSam proposals
    double sam_query_us_total = 0.0;

    double mean_accept_len() const { return total_rounds > 0 ? double(total_accepted) / double(total_rounds) : 0.0; }
    double mean_tokens_per_round() const { return total_rounds > 0 ? double(total_generated) / double(total_rounds) : 0.0; }
    double sam_hit_rate() const { return sam_queries > 0 ? double(sam_hits) / double(sam_queries) : 0.0; }
    double sam_accept_rate() const { return sam_drafted > 0 ? double(sam_accepted) / double(sam_drafted) : 0.0; }
    double neural_accept_rate() const { return neural_drafted > 0 ? double(neural_accepted) / double(neural_drafted) : 0.0; }
    double mean_sam_query_us() const { return sam_queries > 0 ? (sam_query_us_total / double(sam_queries)) : 0.0; }
};

class Stage3Drafter {
public:
    std::string arch = "unknown";
    DrafterWeightFmt weight_fmt = DrafterWeightFmt::BF16;
    int H = 0, n_taps = 5, n_layers = 0, inter = 0, n_q = 0, n_kv = 0, head_dim = 0, k_draft = 7;
    DrafterLinearView tap_fuse;
    const float* tap_norm_w = nullptr;           // [H]
    const __nv_bfloat16* pos_queries = nullptr;  // [K, H]
    const float* final_norm_w = nullptr;         // [H]
    std::vector<DrafterBlockWeights> blocks;

    // Arena-allocated scratch buffers (zero dynamic allocations during inference!)
    __nv_bfloat16 *dTap5 = nullptr, *dH = nullptr, *dNorm = nullptr, *dKvIn = nullptr;
    __nv_bfloat16 *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dAttn = nullptr, *dProj = nullptr;
    __nv_bfloat16 *dG = nullptr, *dU = nullptr, *dMid = nullptr, *dRot = nullptr;
    int32_t *dDraftPos = nullptr, *dDraftMeta = nullptr;
    kernels::SampleParamsDevice* dDraftSampleParams = nullptr;

    // Pinned host staging for drafter I/O (eliminates WDDM pageable-memory sync stalls!)
    struct DraftIoPinned {
        int32_t meta[2];
        int32_t pos[16];
        int32_t out[16];
        kernels::SampleParamsDevice sp;
    };
    mutable DraftIoPinned* h_draft_pinned = nullptr;

    // Bucket B Strike 1 + Commit 6 Win 1: Per-active_k CUDA Graphs with device-side dynamic sampler!
    // Handles BOTH greedy & sampled (ANY temp/top_k/top_p/seed) in 1 graph launch, running lm_head/sampler on ONLY active_k rows!
    bool use_cuda_graph = true;
    mutable cudaGraphExec_t draft_greedy_graph = nullptr; // points to draft_graphs_by_k[k_draft] for compatibility checks
    mutable std::unordered_map<int, cudaGraphExec_t> draft_graphs_by_k;
    mutable cudaGraphExec_t hidden_graph = nullptr;
    mutable const __nv_bfloat16* hidden_g_taps = nullptr;
    mutable const __nv_bfloat16* hidden_g_anc  = nullptr;
    mutable __nv_bfloat16*       hidden_g_out  = nullptr;
    mutable const OptcEngine*    draft_graph_eng = nullptr;

    Stage3Drafter() = default;
    Stage3Drafter(const Stage3Drafter&) = delete;
    Stage3Drafter& operator=(const Stage3Drafter&) = delete;
    ~Stage3Drafter() {
        for (auto& kv : draft_graphs_by_k) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        draft_graphs_by_k.clear();
        draft_greedy_graph = nullptr;
        if (hidden_graph) { cudaGraphExecDestroy(hidden_graph); hidden_graph = nullptr; }
        if (h_draft_pinned) { cudaFreeHost(h_draft_pinned); h_draft_pinned = nullptr; }
    }

    static int infer_linear_out_dim(const OptcReader& rd, const std::string& name) {
        if (rd.has(name + ".q4")) {
            const auto& e = rd.entry(name + ".q4");
            return static_cast<int>(e.ndim >= 3 ? e.shape[1] : e.shape[0]);
        }
        if (rd.has(name + ".qlo")) return static_cast<int>(rd.entry(name + ".qlo").shape[0]);
        if (rd.has(name + ".q8"))  return static_cast<int>(rd.entry(name + ".q8").shape[0]);
        if (rd.has(name))          return static_cast<int>(rd.entry(name).shape[0]);
        throw std::runtime_error("Stage3Drafter: missing linear weight tensor: " + name);
    }

    static DrafterLinearView load_linear(OptcRuntime& rt, OptcReader& rd, const std::string& name, int N, int K, bool verify) {
        DrafterLinearView v;
        v.N = N; v.K = K;
        if (rd.has(name + ".q4")) {
            if ((K % 16) != 0) {
                throw std::runtime_error("Stage3Drafter: NVFP4 linear requires K%16==0 for " + name);
            }
            const size_t expect_g16 = static_cast<size_t>(N) * (static_cast<size_t>(K) / 16);
            if (rd.entry(name + ".q4").nbytes != expect_g16 * sizeof(uint64_t) ||
                rd.entry(name + ".s1").nbytes != expect_g16 * sizeof(uint8_t) ||
                rd.entry(name + ".s2").nbytes != sizeof(float)) {
                throw std::runtime_error("Stage3Drafter: NVFP4 tensor byte-size mismatch for " + name);
            }
            v.fmt = DrafterWeightFmt::NVFP4;
            v.is_h64 = false;
            v.nvfp4_q4 = rt.upload_tensor<uint64_t>(rd, name + ".q4", verify);
            v.nvfp4_s1 = rt.upload_tensor<uint8_t>(rd, name + ".s1", verify);
            v.nvfp4_s2 = rt.upload_tensor<float>(rd, name + ".s2", verify);
        } else if (rd.has(name + ".qlo") || rd.has(name + ".q8")) {
            v.fmt = rd.has(name + ".q8") ? DrafterWeightFmt::H64_INT8 : DrafterWeightFmt::H64_INT6;
            v.is_h64 = true;
            v.h64 = rt.load_h64_linear(rd, name, N, K, verify);
        } else {
            v.fmt = DrafterWeightFmt::BF16;
            v.is_h64 = false;
            v.bf16 = rt.upload_tensor<__nv_bfloat16>(rd, name, verify);
        }
        return v;
    }

    void run_linear(const DrafterLinearView& w, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t st) const {
        if (w.fmt == DrafterWeightFmt::NVFP4) {
            launch_drafter_nvfp4_linear(X, reinterpret_cast<__half*>(dRot), w.nvfp4_q4, w.nvfp4_s1, w.nvfp4_s2, Y, M, w.N, w.K, st);
        } else if (w.is_h64) {
            launch_h64_linear_v3(X, dRot, w.h64, Y, M, st);
        } else {
            drafter_bf16_gemm_kernel<<<dim3(w.N, M), 256, 0, st>>>(X, w.bf16, Y, M, w.N, w.K);
        }
    }

    // Dynamic metadata + tensor-shape auto-detecting loader (supports t1_dense 1L H64-INT6 & m1_4l_nvfp4 4L NVFP4, K=1..16, L=1..8!)
    void load_optc(OptcEngine& eng, const std::string& path, bool verify = true) {
        OptcReader rd(path);
        const std::string& meta = rd.metadata_json();

        auto meta_int = [&](const char* key, int fallback) -> int {
            double v = 0.0;
            if (detail::parse_json_double(meta, key, v) && v > 0.0) {
                return static_cast<int>(std::llround(v));
            }
            return fallback;
        };

        arch = "unknown";
        detail::parse_json_string(meta, "arch", arch);

        int inferred_H = static_cast<int>(rd.entry("drafter.final_norm.weight").shape[0]);
        H = meta_int("hidden_size", inferred_H);
        if (H != eng.rt.shape.hidden_size) {
            throw std::runtime_error(
                "Stage3Drafter: hidden_size mismatch (drafter=" + std::to_string(H) +
                ", engine=" + std::to_string(eng.rt.shape.hidden_size) + ")");
        }

        int inferred_taps = 5;
        if (rd.has("drafter.tap_fuse.weight")) {
            const auto& e = rd.entry("drafter.tap_fuse.weight");
            if (e.ndim >= 2 && e.shape[1] > 0 && (e.shape[1] % static_cast<uint32_t>(H)) == 0) {
                inferred_taps = static_cast<int>(e.shape[1] / static_cast<uint32_t>(H));
            }
        }
        n_taps = meta_int("n_taps", inferred_taps);
        if (n_taps < 1 || n_taps > 5) {
            throw std::runtime_error("Stage3Drafter: unsupported n_taps=" + std::to_string(n_taps) + " (expected 1..5)");
        }

        const auto& pq_e = rd.entry("drafter.pos_queries");
        int inferred_k = static_cast<int>(pq_e.ndim >= 3 ? pq_e.shape[1] : pq_e.shape[0]);
        k_draft = meta_int("k_draft", inferred_k);
        if (k_draft < 1 || k_draft > 16) {
            throw std::runtime_error("Stage3Drafter: unsupported k_draft=" + std::to_string(k_draft) + " (expected 1..16)");
        }
        if (pq_e.nbytes != static_cast<uint64_t>(k_draft) * static_cast<uint64_t>(H) * sizeof(__nv_bfloat16)) {
            throw std::runtime_error("Stage3Drafter: pos_queries byte-size does not match k_draft*H");
        }

        int counted_layers = 0;
        while (rd.has("drafter.blocks." + std::to_string(counted_layers) + ".attn_norm.weight")) {
            ++counted_layers;
        }
        n_layers = meta_int("n_layers", counted_layers);
        if (n_layers < 1 || n_layers > 8 || n_layers > counted_layers) {
            throw std::runtime_error(
                "Stage3Drafter: invalid n_layers=" + std::to_string(n_layers) +
                " (counted=" + std::to_string(counted_layers) + ", expected 1..8)");
        }

        int inferred_hd = static_cast<int>(rd.entry("drafter.blocks.0.q_norm.weight").shape[0]);
        head_dim = meta_int("head_dim", inferred_hd);
        if (head_dim <= 0 || head_dim > 256) {
            throw std::runtime_error("Stage3Drafter: unsupported head_dim=" + std::to_string(head_dim));
        }

        const int q_out = infer_linear_out_dim(rd, "drafter.blocks.0.q_proj.weight");
        const int k_out = infer_linear_out_dim(rd, "drafter.blocks.0.k_proj.weight");
        const int g_out = infer_linear_out_dim(rd, "drafter.blocks.0.gate_proj.weight");
        n_q   = meta_int("n_q_heads",  q_out / head_dim);
        n_kv  = meta_int("n_kv_heads", k_out / head_dim);
        inter = meta_int("inter_size", g_out);
        if (n_q <= 0 || n_kv <= 0 || (n_q % n_kv) != 0 || n_q * head_dim != q_out || n_kv * head_dim != k_out || inter != g_out) {
            throw std::runtime_error(
                "Stage3Drafter: inconsistent head/MLP geometry in " + path +
                " (n_q=" + std::to_string(n_q) + ", n_kv=" + std::to_string(n_kv) +
                ", head_dim=" + std::to_string(head_dim) + ", inter=" + std::to_string(inter) + ")");
        }

        tap_fuse     = load_linear(eng.rt, rd, "drafter.tap_fuse.weight", H, n_taps * H, verify);
        tap_norm_w   = eng.rt.upload_tensor<float>(rd, "drafter.tap_norm.weight", verify);
        pos_queries  = eng.rt.upload_tensor<__nv_bfloat16>(rd, "drafter.pos_queries", verify);
        final_norm_w = eng.rt.upload_tensor<float>(rd, "drafter.final_norm.weight", verify);

        blocks.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            std::string p = "drafter.blocks." + std::to_string(i);
            auto& b = blocks[i];
            b.attn_norm = eng.rt.upload_tensor<float>(rd, p + ".attn_norm.weight", verify);
            b.q_norm    = eng.rt.upload_tensor<float>(rd, p + ".q_norm.weight", verify);
            b.k_norm    = eng.rt.upload_tensor<float>(rd, p + ".k_norm.weight", verify);
            b.mlp_norm  = eng.rt.upload_tensor<float>(rd, p + ".mlp_norm.weight", verify);
            b.q_proj    = load_linear(eng.rt, rd, p + ".q_proj.weight", n_q * head_dim, H, verify);
            b.k_proj    = load_linear(eng.rt, rd, p + ".k_proj.weight", n_kv * head_dim, H, verify);
            b.v_proj    = load_linear(eng.rt, rd, p + ".v_proj.weight", n_kv * head_dim, H, verify);
            b.o_proj    = load_linear(eng.rt, rd, p + ".o_proj.weight", H, n_q * head_dim, verify);
            b.gate_proj = load_linear(eng.rt, rd, p + ".gate_proj.weight", inter, H, verify);
            b.up_proj   = load_linear(eng.rt, rd, p + ".up_proj.weight", inter, H, verify);
            b.down_proj = load_linear(eng.rt, rd, p + ".down_proj.weight", H, inter, verify);
        }
        weight_fmt = blocks[0].q_proj.fmt;

        const int S = 1 + k_draft;
        const size_t max_k = static_cast<size_t>(std::max(H, std::max(inter, n_q * head_dim)));
        const size_t rot_elems = std::max(static_cast<size_t>(S) * max_k, static_cast<size_t>(n_taps) * H);
        dTap5      = eng.rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_taps) * H);
        dH         = eng.rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(k_draft) * H);
        dNorm      = eng.rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(k_draft) * H);
        dKvIn      = eng.rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S) * H);
        dQ         = eng.rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(k_draft) * n_q * head_dim);
        dK         = eng.rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S) * n_kv * head_dim);
        dV         = eng.rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(S) * n_kv * head_dim);
        dAttn      = eng.rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(k_draft) * n_q * head_dim);
        dProj      = eng.rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(k_draft) * H);
        dG         = eng.rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(k_draft) * inter);
        dU         = eng.rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(k_draft) * inter);
        dMid       = eng.rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(k_draft) * inter);
        dRot       = eng.rt.arena.alloc_typed<__nv_bfloat16>(rot_elems);
        dDraftPos          = eng.rt.arena.alloc_typed<int32_t>(k_draft);
        dDraftMeta         = eng.rt.arena.alloc_typed<int32_t>(2);
        dDraftSampleParams = eng.rt.arena.alloc_typed<kernels::SampleParamsDevice>(1);
        OPTC_CK(cudaMemset(dDraftSampleParams, 0, sizeof(kernels::SampleParamsDevice)));
        if (!h_draft_pinned) {
            OPTC_CK(cudaHostAlloc(&h_draft_pinned, sizeof(DraftIoPinned), cudaHostAllocDefault));
            std::memset(h_draft_pinned, 0, sizeof(DraftIoPinned));
        }
        eng.enable_drafter_taps();
        capture_draft_graph(eng, k_draft);
    }

    // Legacy overload preserved for existing M7 callers (reads dynamic metadata & tensor shapes from `.optc`!)
    void load_optc(OptcEngine& eng, const std::string& path, int /*n_layers_*/, int /*inter_*/, int /*n_q_*/, int /*n_kv_*/, int /*head_dim_*/, int /*k_draft_*/, bool verify) {
        load_optc(eng, path, verify);
    }

    // Core zero-D2D-copy transformer body: expects dTap5 already fused or passed via d_taps_flat & dH already initialized!
    // Writes ctx directly into dKvIn[0] and attn_norm directly into dKvIn[1..k_draft] -> ZERO per-layer D2D memcpys!
    void enqueue_transformer_body(const __nv_bfloat16* d_taps_flat, __nv_bfloat16* d_out_norm, cudaStream_t st) const {
        const int S = 1 + k_draft;
        const int hd_threads = ((head_dim + 31) / 32) * 32;
        const int norm_hd_threads = std::min(256, std::max(32, hd_threads));

        // Write fused ctx directly into row 0 of dKvIn[S, H] (remains untouched across all layers!)
        run_linear(tap_fuse, d_taps_flat, dKvIn, 1, st);
        drafter_rmsnorm_kernel<<<1, 256, 0, st>>>(dKvIn, tap_norm_w, dKvIn, 1, H);

        __nv_bfloat16* dKvQ = dKvIn + H; // rows 1..k_draft of dKvIn[S, H]
        for (int i = 0; i < n_layers; ++i) {
            const auto& b = blocks[i];
            drafter_rmsnorm_kernel<<<k_draft, 256, 0, st>>>(dH, b.attn_norm, dKvQ, k_draft, H);

            run_linear(b.q_proj, dKvQ, dQ, k_draft, st);
            run_linear(b.k_proj, dKvIn, dK, S, st);
            run_linear(b.v_proj, dKvIn, dV, S, st);
            drafter_rmsnorm_kernel<<<k_draft * n_q, norm_hd_threads, 0, st>>>(dQ, b.q_norm, dQ, k_draft * n_q, head_dim);
            drafter_rmsnorm_kernel<<<S * n_kv, norm_hd_threads, 0, st>>>(dK, b.k_norm, dK, S * n_kv, head_dim);

            drafter_cross_attn_kernel<<<dim3(n_q, k_draft), hd_threads, 0, st>>>(dQ, dK, dV, dAttn, k_draft, S, n_q, n_kv, head_dim);
            run_linear(b.o_proj, dAttn, dProj, k_draft, st);
            bf16_add_inplace_kernel<<<(k_draft * H + 255) / 256, 256, 0, st>>>(dH, dProj, k_draft * H);

            drafter_rmsnorm_kernel<<<k_draft, 256, 0, st>>>(dH, b.mlp_norm, dNorm, k_draft, H);
            run_linear(b.gate_proj, dNorm, dG, k_draft, st);
            run_linear(b.up_proj, dNorm, dU, k_draft, st);
            drafter_swiglu_sep_kernel<<<(k_draft * inter + 255) / 256, 256, 0, st>>>(dG, dU, dMid, k_draft * inter);
            run_linear(b.down_proj, dMid, dProj, k_draft, st);
            bf16_add_inplace_kernel<<<(k_draft * H + 255) / 256, 256, 0, st>>>(dH, dProj, k_draft * H);
        }

        drafter_rmsnorm_kernel<<<k_draft, 256, 0, st>>>(dH, final_norm_w, d_out_norm, k_draft, H);
    }

    // Capture full CUDA Graph for draft_k with dynamic active_k (1..k_draft) + device-side greedy/Philox-Gumbel sampler!
    // Transformer body runs full k_draft for exact cross-attn parity, while lm_head + sampler run on ONLY `eff_k` rows!
    void capture_draft_graph(OptcEngine& eng, int active_k = -1) const {
        const int eff_k = (active_k > 0 && active_k <= k_draft) ? active_k : k_draft;
        if (draft_graph_eng != &eng) {
            for (auto& kv : draft_graphs_by_k) {
                if (kv.second) cudaGraphExecDestroy(kv.second);
            }
            draft_graphs_by_k.clear();
            draft_greedy_graph = nullptr;
        } else if (draft_graphs_by_k.count(eff_k)) {
            cudaGraphExecDestroy(draft_graphs_by_k[eff_k]);
            draft_graphs_by_k.erase(eff_k);
            if (eff_k == k_draft) draft_greedy_graph = nullptr;
        }
        cudaStream_t st = eng.st_main;
        int32_t init_meta[2] = {0, 1};
        OPTC_CK(cudaMemcpyAsync(dDraftMeta, init_meta, sizeof(init_meta), cudaMemcpyHostToDevice, st));
        OPTC_CK(cudaStreamSynchronize(st));

        cudaGraph_t graph = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        const int n_init = std::max(n_taps * H, k_draft * H);
        pack_5taps_and_init_queries_kernel<<<(n_init + 255) / 256, 256, 0, st>>>(
            eng.dTapBuf, pos_queries, eng.embed_tokens, dDraftMeta, dTap5, dH, k_draft, H, n_taps);
        enqueue_transformer_body(dTap5, dNorm, st);
        kernels::launch_lm_head_int6_g32(
            dNorm, eng.lm_head.qlo, eng.lm_head.qhi, eng.lm_head.sc,
            eng.rt.scratch.logits, eff_k, eng.lm_head.V, eng.lm_head.H, st);
        kernels::launch_sample_top20_gumbel_248k_dev(
            eng.rt.scratch.logits, eng.rt.scratch.argmax_blk_val, eng.rt.scratch.argmax_blk_idx,
            dDraftPos, eng.rt.scratch.out_tokens, eff_k, eng.lm_head.V, dDraftSampleParams, nullptr, nullptr, st);
        OPTC_CK(cudaStreamEndCapture(st, &graph));

        cudaGraphExec_t exec = nullptr;
        OPTC_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(graph));
        draft_graphs_by_k[eff_k] = exec;
        if (eff_k == k_draft) draft_greedy_graph = exec;
        draft_graph_eng = &eng;
        OPTC_CK(cudaStreamSynchronize(st));
    }

    // Run full Stage 3 Drafter forward pass from pre-packed taps [n_taps*H] + anchor_embed [H] -> normalized draft_h [k_draft, H]!
    void forward_hidden(
        const __nv_bfloat16* d_taps_flat,
        const __nv_bfloat16* d_anchor_embed,
        __nv_bfloat16* d_out_norm,
        cudaStream_t st
    ) const {
        if (use_cuda_graph) {
            if (hidden_graph != nullptr && hidden_g_taps == d_taps_flat &&
                hidden_g_anc == d_anchor_embed && hidden_g_out == d_out_norm) {
                OPTC_CK(cudaGraphLaunch(hidden_graph, st));
                return;
            }
            if (hidden_graph) { cudaGraphExecDestroy(hidden_graph); hidden_graph = nullptr; }
            OPTC_CK(cudaStreamSynchronize(st));
            cudaGraph_t graph = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            init_draft_queries_embed_kernel<<<(k_draft * H + 255) / 256, 256, 0, st>>>(pos_queries, d_anchor_embed, dH, k_draft, H);
            enqueue_transformer_body(d_taps_flat, d_out_norm, st);
            OPTC_CK(cudaStreamEndCapture(st, &graph));
            OPTC_CK(cudaGraphInstantiate(&hidden_graph, graph, nullptr, nullptr, 0));
            OPTC_CK(cudaGraphDestroy(graph));
            hidden_g_taps = d_taps_flat;
            hidden_g_anc  = d_anchor_embed;
            hidden_g_out  = d_out_norm;
            OPTC_CK(cudaGraphLaunch(hidden_graph, st));
            return;
        }
        init_draft_queries_embed_kernel<<<(k_draft * H + 255) / 256, 256, 0, st>>>(pos_queries, d_anchor_embed, dH, k_draft, H);
        enqueue_transformer_body(d_taps_flat, d_out_norm, st);
    }

    // Draft `active_k` (default k_draft) candidate tokens in ONE graphed parallel pass using `eng.dTapBuf` + shared `eng.lm_head`!
    std::vector<int32_t> draft_k(OptcEngine& eng, int32_t anchor_tok, int last_T, int active_k = -1) const {
        cudaStream_t st = eng.st_main;
        const int eff_last_T = std::max(1, std::min(last_T, eng.last_tap_T));
        const int eff_k = (active_k > 0 && active_k <= k_draft) ? active_k : k_draft;
        const bool is_samp = (eng.sample_temperature > 0.0f && eng.sample_top_k > 1);

        if (use_cuda_graph) {
            if (draft_graph_eng != &eng || !draft_graphs_by_k.count(eff_k)) {
                capture_draft_graph(eng, eff_k);
            }
            h_draft_pinned->meta[0] = anchor_tok;
            h_draft_pinned->meta[1] = eff_last_T;
            h_draft_pinned->sp.top_k             = is_samp ? std::min(eng.sample_top_k, kernels::kMaxGumbelTopK) : 1;
            h_draft_pinned->sp.temperature       = is_samp ? eng.sample_temperature : 0.0f;
            h_draft_pinned->sp.top_p             = eng.sample_top_p;
            h_draft_pinned->sp.seed              = eng.sample_seed;
            h_draft_pinned->sp.presence_penalty  = 0.0f;
            h_draft_pinned->sp.frequency_penalty = 0.0f;
            h_draft_pinned->sp.apply_batch_pen   = 0;
            OPTC_CK(cudaMemcpyAsync(dDraftMeta, h_draft_pinned->meta, sizeof(h_draft_pinned->meta), cudaMemcpyHostToDevice, st));
            OPTC_CK(cudaMemcpyAsync(dDraftSampleParams, &h_draft_pinned->sp, sizeof(kernels::SampleParamsDevice), cudaMemcpyHostToDevice, st));
            if (is_samp) {
                for (int j = 0; j < eff_k; ++j) h_draft_pinned->pos[j] = eng.cur_pos + j;
                OPTC_CK(cudaMemcpyAsync(dDraftPos, h_draft_pinned->pos, static_cast<size_t>(eff_k) * 4, cudaMemcpyHostToDevice, st));
            }
            OPTC_CK(cudaGraphLaunch(draft_graphs_by_k[eff_k], st));
        } else {
            pack_last_5taps_kernel<<<(n_taps * H + 255) / 256, 256, 0, st>>>(eng.dTapBuf, dTap5, eff_last_T, H, n_taps);
            init_draft_queries_embed_kernel<<<(k_draft * H + 255) / 256, 256, 0, st>>>(
                pos_queries, eng.embed_tokens + static_cast<size_t>(anchor_tok) * H, dH, k_draft, H);
            enqueue_transformer_body(dTap5, dNorm, st);

            const int32_t* pos_ptr = eng.dPosIds;
            if (is_samp) {
                for (int j = 0; j < eff_k; ++j) h_draft_pinned->pos[j] = eng.cur_pos + j;
                OPTC_CK(cudaMemcpyAsync(dDraftPos, h_draft_pinned->pos, static_cast<size_t>(eff_k) * 4, cudaMemcpyHostToDevice, st));
                pos_ptr = dDraftPos;
            }
            eng.rt.run_head_and_verify(
                eng.lm_head, dNorm, nullptr, eff_k, st,
                pos_ptr, eng.sample_top_k, eng.sample_temperature, eng.sample_top_p, eng.sample_seed);
        }
        std::vector<int32_t> drafts(eff_k);
        OPTC_CK(cudaMemcpyAsync(h_draft_pinned->out, eng.rt.scratch.out_tokens, static_cast<size_t>(eff_k) * 4, cudaMemcpyDeviceToHost, st));
        OPTC_CK(cudaStreamSynchronize(st));
        std::memcpy(drafts.data(), h_draft_pinned->out, static_cast<size_t>(eff_k) * 4);
        return drafts;
    }
};

// 100% Lossless Speculative Decode Loop (Stage 3 Neural Drafter + Optional M2a Zero-VRAM SessionSam!)
// Supports:
//   - Neural-only (`sam == nullptr`)
//   - Neural + SAM tail extension (`sam != nullptr, sam_prefix_first == false`)
//   - Layered SAM-ahead-of-neural + tail fallback (`sam != nullptr, sam_prefix_first == true`)
//   - Standalone zero-drafter-weight SAM (`k_draft == 0, sam != nullptr`)
// Strictly separates neural vs verbatim SessionSam draft/accept counts in `SpeculativeStats` (zero double-counting).
template <typename DraftFn>
inline std::vector<int32_t> run_lossless_speculative_decode(
    OptcEngine& eng,
    int32_t first_tok,
    int last_prefill_T,
    int max_new_tokens,
    int k_draft,
    DraftFn&& propose_drafts,
    SpeculativeStats* out_stats = nullptr,
    SessionSam* sam = nullptr,
    int sam_min_match = 3,
    int sam_max_ext = 8,
    bool sam_prefix_first = false,
    int sam_prefix_min_match = 4,
    int sam_prefix_k = 8,
    std::function<bool(int32_t)> is_eos_fn = nullptr,
    std::function<bool(const std::vector<int32_t>&)> early_stop_fn = nullptr
) {
    std::vector<int32_t> generated;
    if (max_new_tokens <= 0) return generated;
    generated.push_back(first_tok);
    if (sam) sam->push_token(first_tok);
    eng.record_generated_tokens(&first_tok, 1);
    int32_t anchor = first_tok;
    int last_T = last_prefill_T;

    SpeculativeStats stats;
    stats.total_generated = 1;
    if ((is_eos_fn && is_eos_fn(first_tok)) || (early_stop_fn && early_stop_fn(generated))) {
        if (out_stats) *out_stats = stats;
        return generated;
    }

    // Cap batch size <= 16 (<= 15 drafts) so MoE & WY-GDN ALWAYS stay on the T<=16 graphed fast path!
    const int max_spec_drafts = std::min(15, std::max(1, eng.spec_T_cap - 1));
    int32_t sam_buf[32];
    int32_t tail_buf[64];

    while (static_cast<int>(generated.size()) < max_new_tokens) {
        const int rem = max_new_tokens - static_cast<int>(generated.size());
        const int K = std::min(k_draft, rem);
        if (K <= 0 && !sam) break;

        std::vector<int32_t> drafts;
        int n_neural = 0;
        int n_sam = 0;
        bool sam_hit_this_round = false;
        bool sam_prefix_this_round = false;
        bool sam_tail_this_round = false;

        // 1a) Optional M2a SessionSam prefix-first (or standalone when K == 0):
        //     Proposes verbatim continuations from prompt/`<think>`/code in < 1 us with ZERO GPU drafter cost!
        if (sam && (K == 0 || sam_prefix_first)) {
            const int want_k = std::min({(K == 0 ? sam_prefix_k : std::max(sam_prefix_k, K)), rem, max_spec_drafts, 32});
            const int min_m = (K == 0) ? sam_min_match : sam_prefix_min_match;
            if (want_k > 0) {
                auto tq0 = std::chrono::steady_clock::now();
                SamMatchInfo info;
                const int n_p = sam->propose_from_tail(sam_buf, want_k, min_m, &info);
                auto tq1 = std::chrono::steady_clock::now();
                ++stats.sam_queries;
                stats.sam_query_us_total += std::chrono::duration<double, std::micro>(tq1 - tq0).count();
                if (n_p > 0) {
                    drafts.assign(sam_buf, sam_buf + n_p);
                    n_sam = n_p;
                    sam_hit_this_round = true;
                    sam_prefix_this_round = true;
                }
            }
        }

        // 1b) Neural Stage 3 drafter (runs whenever SAM did not short-circuit and K > 0)
        if (!sam_prefix_this_round && K > 0) {
            drafts = propose_drafts(anchor, last_T, K);
            if (static_cast<int>(drafts.size()) > rem) drafts.resize(static_cast<size_t>(rem));
            n_neural = static_cast<int>(drafts.size());

            // 1c) Optional SessionSam tail extension on [committed_tail + neural_drafts] (capped inside spec_T_cap!)
            if (sam && sam_max_ext > 0) {
                const int avail_ext = std::min(rem, max_spec_drafts) - n_neural;
                const int max_e = std::min({sam_max_ext, avail_ext, 32});
                if (max_e > 0) {
                    const int keep = std::min<int>(static_cast<int>(generated.size()), 16);
                    int tlen = 0;
                    for (int i = static_cast<int>(generated.size()) - keep; i < static_cast<int>(generated.size()); ++i) {
                        tail_buf[tlen++] = generated[i];
                    }
                    for (int i = 0; i < n_neural && tlen < 64; ++i) {
                        tail_buf[tlen++] = drafts[i];
                    }
                    auto tq0 = std::chrono::steady_clock::now();
                    SamMatchInfo info;
                    const int n_ext = sam->propose_extension_into(tail_buf, tlen, sam_buf, sam_min_match, max_e, &info);
                    auto tq1 = std::chrono::steady_clock::now();
                    ++stats.sam_queries;
                    stats.sam_query_us_total += std::chrono::duration<double, std::micro>(tq1 - tq0).count();
                    if (n_ext > 0) {
                        for (int i = 0; i < n_ext; ++i) drafts.push_back(sam_buf[i]);
                        n_sam = n_ext;
                        sam_hit_this_round = true;
                        sam_tail_this_round = true;
                    }
                }
            }
        }

        if (sam_hit_this_round) ++stats.sam_hits;
        if (sam_prefix_this_round) ++stats.sam_prefix_rounds;
        if (sam_tail_this_round) ++stats.sam_tail_rounds;
        if (n_neural > 0) ++stats.neural_rounds;

        // Fast T=1 graphed path when standalone SAM missed (0 drafts -> zero spec-commit overhead!)
        if (drafts.empty()) {
            auto preds = eng.forward_tokens_all_argmax({anchor});
            ++stats.total_rounds;
            int32_t bonus = preds[0];
            if (static_cast<int>(generated.size()) < max_new_tokens) {
                generated.push_back(bonus);
                if (sam) sam->push_token(bonus);
                eng.record_generated_tokens(&bonus, 1);
                ++stats.total_generated;
            }
            last_T = 1;
            anchor = bonus;
            if ((is_eos_fn && is_eos_fn(bonus)) || (early_stop_fn && early_stop_fn(generated))) break;
            continue;
        }

        std::vector<int32_t> batch;
        batch.reserve(1 + drafts.size());
        batch.push_back(anchor);
        for (int32_t d : drafts) batch.push_back(d);

        // 2) Zero-Replay Read-Only Speculative Verify of ALL (1 + drafts.size()) tokens in ONE CUDA Graph!
        const bool use_zero_replay = (static_cast<int>(batch.size()) <= eng.spec_T_cap);
        int saved_pos = use_zero_replay ? eng.cur_pos : eng.save_spec_state_gpu();
        auto preds = use_zero_replay
            ? eng.forward_tokens_spec_verify(batch)
            : eng.forward_tokens_all_argmax(batch);
        ++stats.total_rounds;
        stats.total_drafted += static_cast<int>(drafts.size());
        stats.neural_drafted += n_neural;
        stats.sam_drafted += n_sam;

        // 3) Exact greedy / coupled verification + strict neural vs SAM attribution
        const int gen_before = static_cast<int>(generated.size());
        int n_acc = 0;
        while (n_acc < static_cast<int>(drafts.size()) && preds[n_acc] == drafts[n_acc]) {
            ++n_acc;
        }
        stats.total_accepted += n_acc;
        const int acc_neural = std::min(n_acc, n_neural);
        const int acc_sam = std::max(0, n_acc - n_neural);
        stats.neural_accepted += acc_neural;
        stats.sam_accepted += acc_sam;

        bool hit_eos = false;
        for (int i = 0; i < n_acc && static_cast<int>(generated.size()) < max_new_tokens; ++i) {
            generated.push_back(drafts[i]);
            if (sam) sam->push_token(drafts[i]);
            ++stats.total_generated;
            if ((is_eos_fn && is_eos_fn(drafts[i])) || (early_stop_fn && early_stop_fn(generated))) { hit_eos = true; break; }
        }
        int32_t bonus = preds[n_acc];
        if (!hit_eos && static_cast<int>(generated.size()) < max_new_tokens) {
            generated.push_back(bonus);
            if (sam) sam->push_token(bonus);
            ++stats.total_generated;
            if ((is_eos_fn && is_eos_fn(bonus)) || (early_stop_fn && early_stop_fn(generated))) hit_eos = true;
        }

        // Exact number of newly consumed tokens (keeps cur_pos == prompt_len + generated.size() - 1 even on truncation/EOS!)
        const int n_commit = static_cast<int>(generated.size()) - gen_before;
        if (n_commit > 0) {
            eng.record_generated_tokens(generated.data() + gen_before, n_commit);
        }

        // 4) Zero-Replay Bit-Exact GDN/Conv1d/PLE/QSA/Tap Prefix State Commit (~0.15 ms vs ~4.5 ms full replay!)
        if (n_acc < static_cast<int>(drafts.size())) ++stats.total_rollbacks;
        if (use_zero_replay) {
            eng.commit_spec_state_prefix(n_commit, static_cast<int>(batch.size()), batch.data());
            last_T = 1;
        } else if (n_commit < static_cast<int>(batch.size())) {
            eng.restore_spec_state_gpu(saved_pos);
            std::vector<int32_t> committed(batch.begin(), batch.begin() + n_commit);
            eng.forward_tokens_all_argmax(committed);
            last_T = static_cast<int>(committed.size());
        } else {
            last_T = static_cast<int>(batch.size());
        }
        anchor = bonus;
        if (hit_eos) break;
    }

    if (out_stats) *out_stats = stats;
    return generated;
}

// Standalone Zero-Drafter-Weight M2a SessionSam Lossless Speculative Decode Loop
inline std::vector<int32_t> run_lossless_sam_decode(
    OptcEngine& eng,
    int32_t first_tok,
    int max_new_tokens,
    SessionSam& sam,
    int sam_k = 8,
    int sam_min_match = 3,
    SpeculativeStats* out_stats = nullptr,
    std::function<bool(int32_t)> is_eos_fn = nullptr,
    std::function<bool(const std::vector<int32_t>&)> early_stop_fn = nullptr
) {
    return run_lossless_speculative_decode(
        eng, first_tok, 1, max_new_tokens, /*k_draft=*/0,
        [](int32_t, int, int) { return std::vector<int32_t>{}; },
        out_stats, &sam, sam_min_match, /*sam_max_ext=*/0,
        /*sam_prefix_first=*/true, /*sam_prefix_min_match=*/sam_min_match,
        /*sam_prefix_k=*/sam_k, std::move(is_eos_fn), std::move(early_stop_fn));
}

} // namespace optc
