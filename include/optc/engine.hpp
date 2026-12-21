#pragma once
// Option C Milestone M6 — Full Multi-Layer `.optc` Inference Engine + Prefix-Cache State Snapshots (`engine.hpp`)
// Loads ANY `OPTCv001` `.optc` model (4-layer test model, Qwen4-35B-A3B 40L, or Flash-Next-125B 48L!) straight into
// `StaticVramArena` with zero repacking, executes ALL 11 Blackwell `sm_120a` kernels end-to-end across:
//   - Token Embedding -> 4-Stream BF16 HC Residual
//   - Per-Layer Attention (GDN: fused QKVZ + Conv1d+SiLU + a/b gate + fused_gdn_step_norm_h64 + out_proj
//                       OR QSA: QKV + QK-RMSNorm + IMRoPE(64) + 512-tok PagedKV + GQA FlashDecode + o_proj)
//   - Dual-Stream MoE || Shared Expert (GPU Router Top-K + Indirect NVFP4 MoE || H64-INT6 Shared Expert)
//   - Final 4-Stream HC Collapse + RMSNorm + 248,320-Vocab INT6-g32 LM Head + GPU Argmax
//   - Prefix-Cache State Ring (FNV-1a token-prefix keyed GDN + Conv1d + KV-length snapshots for ~50 ms warm TTFT!)

#include "optc/runtime.hpp"
#include "optc/ple_store.hpp"
#include "optc/cold_kv_cache.hpp"
#include "optc/tree_verify_plan.hpp"
#include "optc/solospec_m3.hpp"
#include "optc/loop_adapter.hpp"
#include "optc/vmm_kv_arena.hpp"
#include "optc/disk_kv_cache.hpp"
#include "qsa_flash_decode.cuh"
#include "qsa_prefill_k8v8.cuh"
#include "qsa_k4v4.cuh"
#include "qsa_lsa_ward.cuh"
#include "ple_embed_conv.cuh"
#include "ple_tc_bf16.cuh"
#include "gdn_tc_prefill.cuh"
#include "qwen4_exact_ops.cuh"
#include "fp8_e4m3_gemm.cuh"
#include "hc_dec_u1.cuh"
#include "tidar_dual_mode.cuh"

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

namespace optc {

inline bool optc_env_bool(const char* name, bool default_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
    if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return true;
    return default_val;
}

inline int optc_env_int(const char* name, int default_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    char* end = nullptr;
    long parsed = std::strtol(v, &end, 10);
    return (end != v) ? static_cast<int>(parsed) : default_val;
}

inline uint64_t optc_env_u64(const char* name, uint64_t default_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(v, &end, 0);
    return (end != v) ? static_cast<uint64_t>(parsed) : default_val;
}

// WT-3C3 FP16 self-block causal fixup matching `qsa_indexer_fix_self_block_score_kernel` (writes clamped __half)
template <int D_IDX = 128, int N_ROT = 64>
__global__ void qsa_indexer_fix_self_block_score_fp16_kernel(
    const float* __restrict__ K_ring_raw,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ Q_i8x4,
    const float* __restrict__ Q_sc,
    __half* __restrict__ scores,
    int T, int H_idx, int n_blocks,
    float rope_theta = 1000000.0f, float eps = 1e-6f, int raw_ring_mask = 0x7fffffff
) {
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    if (t >= T || d >= D_IDX) return;
    const int pos = pos_ids[t];
    const int blk = pos >> 2;
    if (blk >= n_blocks) return;
    const int p0  = blk * 4;
    const int cnt = (pos & 3) + 1;

    float mean_v = 0.0f;
    for (int i = 0; i < cnt; ++i) mean_v += K_ring_raw[static_cast<size_t>((p0 + i) & raw_ring_mask) * D_IDX + d];
    mean_v /= static_cast<float>(cnt);

    __shared__ float sh_v[D_IDX];
    __shared__ float sh_r[4];
    float ss = mean_v * mean_v;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_r[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (d == 0) sh_r[0] = rsqrtf(v / static_cast<float>(D_IDX) + eps);
    }
    __syncthreads();
    sh_v[d] = mean_v * sh_r[0] * k_norm_w[d];
    __syncthreads();

    float out_v = sh_v[d];
    if (d < N_ROT) {
        const int half = N_ROT >> 1;
        const int pi = (d < half) ? d : (d - half);
        float ang = static_cast<float>(p0) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = sh_v[pi], x1 = sh_v[pi + half];
        out_v = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    __syncthreads();
    sh_v[d] = out_v;

    float amax = fabsf(out_v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    if ((d & 31) == 0) sh_r[d >> 5] = amax;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (d == 0) sh_r[0] = fmaxf(v / 127.0f, 1e-8f);
    }
    __syncthreads();

    if (d < 32) {
        const float ks = sh_r[0];
        const float inv_ks = 1.0f / ks;
        int32_t kv = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_ks, -127.0f), 127.0f));
            kv |= (q & 0xFF) << (c * 8);
        }
        float total = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            int32_t qv = Q_i8x4[(static_cast<size_t>(t) * H_idx + h) * 32 + d];
            int dot = __dp4a(qv, kv, 0);
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            if (d == 0) {
                total += fmaxf(static_cast<float>(dot) * Q_sc[static_cast<size_t>(t) * H_idx + h] * ks, 0.0f);
            }
        }
        if (d == 0) scores[static_cast<size_t>(t) * n_blocks + blk] = __float2half(fminf(total, 65504.0f));
    }
}

// In-place inverse WHT-64 (__half rotated -> __nv_bfloat16 unrotated) for M1 NVFP4 dense gdn_out_proj!
__global__ void fp16_wht64_inv_to_bf16_kernel(__nv_bfloat16* __restrict__ buf, int total_elems) {
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int i0   = blk * 64 + lane * 2;
    if (i0 + 1 >= total_elems) return;
    const __half2 h2 = *reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(buf) + i0);
    const float2 f2  = __half22float2(h2);
    float r0 = f2.x + f2.y;
    float r1 = f2.x - f2.y;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, r0, mask);
        const float ob = __shfl_xor_sync(0xffffffffu, r1, mask);
        const bool hi  = (lane & mask) != 0;
        r0 = hi ? (oa - r0) : (r0 + oa);
        r1 = hi ? (ob - r1) : (r1 + ob);
    }
    *reinterpret_cast<__nv_bfloat162*>(buf + i0) = __floats2bfloat162_rn(r0 * 0.125f, r1 * 0.125f);
}

// Collapse 4-stream HC residual X[T, 4, H] -> mean BF16 tap [T, H] for Stage 3 DMTP drafter!
__global__ void hc4_mean_to_tap_kernel(
    const __nv_bfloat16* __restrict__ X_hc4, // [T, 4, H]
    __nv_bfloat16* __restrict__ tap_out,     // [T, H] (contiguous at tap_slot)
    int T, int H
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int t = idx / H;
    const int i = idx % H;
    float m = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) m += __bfloat162float(X_hc4[(static_cast<size_t>(t) * 4 + s) * H + i]);
    tap_out[idx] = __float2bfloat16(m * 0.25f);
}

// Final 4-stream HC mean collapse + RMSNorm -> [T, H] BF16 ready for lm_head!
__global__ void final_hc4_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ X_hc4, // [T, 4, H]
    const float* __restrict__ norm_w,        // [H]
    __nv_bfloat16* __restrict__ H_out,       // [T, H]
    int T, int H, float eps = 1e-6f
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    __shared__ float sm[8];
    __shared__ float inv_rms;

    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float m = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) m += __bfloat162float(X_hc4[(static_cast<size_t>(t) * 4 + s) * H + i]);
        m *= 0.25f;
        H_out[static_cast<size_t>(t) * H + i] = __float2bfloat16(m);
        ss += m * m;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) inv_rms = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(H_out[static_cast<size_t>(t) * H + i]) * inv_rms * norm_w[i];
        H_out[static_cast<size_t>(t) * H + i] = __float2bfloat16(v);
    }
}

// Elementwise BF16 add: dst[i] = dst[i] + src[i] (for joining dual-stream MoE + Shared Expert outputs!)
__global__ void bf16_add_inplace_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

// SwiGLU activation on shared_expert gate_up [T, 2*Is] -> [T, Is] BF16
__global__ void swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu, // [T, 2*Is] (first half=gate, second half=up per token)
    __nv_bfloat16* __restrict__ out,      // [T, Is]
    int T, int Is
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * Is) return;
    int t = idx / Is;
    int c = idx % Is;
    float g = __bfloat162float(gu[static_cast<size_t>(t) * (2 * Is) + c]);
    float u = __bfloat162float(gu[static_cast<size_t>(t) * (2 * Is) + Is + c]);
    float sg = g / (1.0f + __expf(-g));
    out[idx] = __float2bfloat16(sg * u);
}

// 1-launch GDN post-conv QKV [T, 2*C_k + C_v] -> L2-normed Q (scaled 1/sqrt(128)), L2-normed K, and V!
__global__ void gdn_split_qkv_l2norm_kernel(
    const __nv_bfloat16* __restrict__ qkv, // [T, 2*Hk*128 + Hv*128]
    __nv_bfloat16* __restrict__ Q,         // [T, Hk, 128]
    __nv_bfloat16* __restrict__ K,         // [T, Hk, 128]
    __nv_bfloat16* __restrict__ V,         // [T, Hv, 128]
    int T, int Hk, int Hv, float eps = 1e-6f
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0 .. 2*Hk + Hv - 1
    const int d = threadIdx.x; // 0 .. 127
    if (t >= T) return;
    const int C_k = Hk * 128;
    const int C_v = Hv * 128;
    const int C_qkv = 2 * C_k + C_v;
    const __nv_bfloat16* base = qkv + static_cast<size_t>(t) * C_qkv;

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        V[(static_cast<size_t>(t) * Hv + hv) * 128 + d] = base[2 * C_k + hv * 128 + d];
        return;
    }

    const bool is_q = (h < Hk);
    const int hk = is_q ? h : (h - Hk);
    const float x = __bfloat162float(base[(is_q ? 0 : C_k) + hk * 128 + d]);
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    __shared__ float sm[4];
    if ((d & 31) == 0) sm[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sm[d] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (d == 0) sm[0] = rsqrtf(v + eps);
    }
    __syncthreads();
    const float scale = sm[0] * (is_q ? 0.08838834764831845f : 1.0f); // 1/sqrt(128) on Q
    if (is_q) Q[(static_cast<size_t>(t) * Hk + hk) * 128 + d] = __float2bfloat16(x * scale);
    else      K[(static_cast<size_t>(t) * Hk + hk) * 128 + d] = __float2bfloat16(x * scale);
}

// 1-launch QSA split: Q_gate [T, 2*C_q] + KV [T, 2*C_kv] -> contiguous Q, Gate, K, V
__global__ void qsa_split_qg_kv_kernel(
    const __nv_bfloat16* __restrict__ qg,
    const __nv_bfloat16* __restrict__ kv,
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ G,
    __nv_bfloat16* __restrict__ K,
    __nv_bfloat16* __restrict__ V,
    int T, int C_q, int C_kv
) {
    const int tot = 2 * C_q + 2 * C_kv;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * tot) return;
    const int t = idx / tot;
    const int c = idx % tot;
    if (c < C_q) {
        Q[static_cast<size_t>(t) * C_q + c] = qg[static_cast<size_t>(t) * (2 * C_q) + c];
    } else if (c < 2 * C_q) {
        G[static_cast<size_t>(t) * C_q + (c - C_q)] = qg[static_cast<size_t>(t) * (2 * C_q) + c];
    } else if (c < 2 * C_q + C_kv) {
        int kc = c - 2 * C_q;
        K[static_cast<size_t>(t) * C_kv + kc] = kv[static_cast<size_t>(t) * (2 * C_kv) + kc];
    } else {
        int vc = c - 2 * C_q - C_kv;
        V[static_cast<size_t>(t) * C_kv + vc] = kv[static_cast<size_t>(t) * (2 * C_kv) + C_kv + vc];
    }
}

// Simple token-table PLE embedding gather [T] -> [T, D_ple] (used when PLE table is GPU-resident; 35B uses pinned H2D into dPleIn!)
__global__ void ple_embed_gather_kernel(
    const int32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ table, // [V, D_ple]
    __nv_bfloat16* __restrict__ out,         // [T, D_ple]
    int T, int D_ple
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D_ple) return;
    const int t = idx / D_ple;
    const int d = idx % D_ple;
    out[idx] = table[static_cast<size_t>(tok_ids[t]) * D_ple + d];
}

// Fast BF16 matrix multiply for PLE key_proj [4H, D_ple] and value_proj [H, D_ple]
__global__ void ple_bf16_proj_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, D_ple]
    const __nv_bfloat16* __restrict__ W, // [N_out, D_ple]
    __nv_bfloat16* __restrict__ Y,       // [T, N_out]
    int T, int N_out, int D_ple
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int t    = blockIdx.y;
    if (row >= N_out || t >= T) return;
    const __nv_bfloat16* xr = X + static_cast<size_t>(t) * D_ple;
    const __nv_bfloat16* wr = W + static_cast<size_t>(row) * D_ple;
    float acc = 0.0f;
    for (int i = lane * 2; i < D_ple; i += 64) {
        float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + i));
        float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wr + i));
        acc = fmaf(xf.x, wf.x, acc);
        acc = fmaf(xf.y, wf.y, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) Y[static_cast<size_t>(t) * N_out + row] = __float2bfloat16(acc);
}

// Multi-Branch Speculative Verify QSA Helpers (0-overhead commit restore for winning branch win_b != B_br - 1!)
__global__ void save_qsa_idx_k_raw_kernel(
    const __nv_bfloat16* __restrict__ QK_raw, // [T, (H_idx + 1) * D_idx]
    float* __restrict__ dst_raw,              // [T, D_idx]
    int T, int H_idx, int D_idx
) {
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    if (t >= T || d >= D_idx) return;
    const int stride = (H_idx + 1) * D_idx;
    dst_raw[static_cast<size_t>(t) * D_idx + d] =
        __bfloat162float(QK_raw[static_cast<size_t>(t) * stride + H_idx * D_idx + d]);
}

__global__ void restore_qsa_idx_k_raw_kernel(
    const float* __restrict__ src_raw, // [n_commit, D_idx]
    float* __restrict__ K_ring_raw,    // [ring_cap, D_idx]
    int n_commit, int pos_base, int D_idx, int raw_ring_mask
) {
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    if (t >= n_commit || d >= D_idx) return;
    const int pos = pos_base + t;
    K_ring_raw[static_cast<size_t>(pos & raw_ring_mask) * D_idx + d] =
        src_raw[static_cast<size_t>(t) * D_idx + d];
}

// Tree-16 QSA Indexer raw-K gather along winning path `d_win_nodes[0..n_commit-1]` -> `K_ring_raw[pos_base + step]`
__global__ void restore_qsa_idx_k_raw_tree_kernel(
    const float* __restrict__ src_raw,       // [T_tree, D_idx]
    const int32_t* __restrict__ d_win_nodes, // [n_commit]
    float* __restrict__ K_ring_raw,          // [ring_cap, D_idx]
    int n_commit, int pos_base, int D_idx, int raw_ring_mask
) {
    const int step = blockIdx.x;
    const int d    = threadIdx.x;
    if (step >= n_commit || d >= D_idx) return;
    const int node = d_win_nodes[step];
    const int pos  = pos_base + step;
    K_ring_raw[static_cast<size_t>(pos & raw_ring_mask) * D_idx + d] =
        src_raw[static_cast<size_t>(node) * D_idx + d];
}

// Tree-16 winning-path tap gather: `dTapBuf[n_taps, tap_T, H]` -> `out_taps[n_commit, n_taps, H]` (for RollingKvArDrafterV3!)
__global__ void gather_tree_path_taps_kernel(
    const __nv_bfloat16* __restrict__ dTapBuf, // [n_taps, tap_T, H]
    const int32_t* __restrict__ d_win_nodes,   // [n_commit]
    __nv_bfloat16* __restrict__ out_taps,      // [n_commit, n_taps, H]
    int tap_T, int n_commit, int n_taps, int H
) {
    const int tot = n_commit * n_taps * H;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    const int step = idx / (n_taps * H);
    const int rem  = idx - step * (n_taps * H);
    const int tp   = rem / H;
    const int h    = rem - tp * H;
    const int node = d_win_nodes[step];
    out_taps[idx] = dTapBuf[(static_cast<size_t>(tp) * tap_T + node) * H + h];
}

// Wave Z3a: Pure Compute-Engine vectorized byte copy (eliminates WDDM multi-engine DMA nodes inside CUDA Graphs!)
__global__ __launch_bounds__(256, 4)
void optc_copy_u4_vec_kernel(
    const uint4* __restrict__ src,
    uint4*       __restrict__ dst,
    size_t n_u4
) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        dst[i] = src[i];
    }
}

__global__ __launch_bounds__(256, 4)
void optc_copy_u32_vec_kernel(
    const uint32_t* __restrict__ src,
    uint32_t*       __restrict__ dst,
    size_t n_u32
) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u32; i += stride) {
        dst[i] = src[i];
    }
}

inline void launch_optc_copy_bytes_compute(
    void* dst, const void* src, size_t n_bytes, cudaStream_t st
) {
    if (n_bytes == 0 || dst == nullptr || src == nullptr || dst == src) return;
    const uintptr_t p_dst = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t p_src = reinterpret_cast<uintptr_t>(src);
    if (((p_dst | p_src | n_bytes) & 15u) == 0u) {
        const size_t n_u4 = n_bytes >> 4;
        const unsigned int grid = static_cast<unsigned int>(std::min<size_t>((n_u4 + 255) / 256, 170));
        optc_copy_u4_vec_kernel<<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst), n_u4);
    } else if (((p_dst | p_src | n_bytes) & 3u) == 0u) {
        const size_t n_u32 = n_bytes >> 2;
        const unsigned int grid = static_cast<unsigned int>(std::min<size_t>((n_u32 + 255) / 256, 170));
        optc_copy_u32_vec_kernel<<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint32_t*>(src), reinterpret_cast<uint32_t*>(dst), n_u32);
    } else {
        OPTC_CK(cudaMemcpyAsync(dst, src, n_bytes, cudaMemcpyDeviceToDevice, st));
    }
}

// Canonical 0-ULP FP32 Serial Tree-16 GDN Read-Only Kernel (used ONLY when `force_serial_gdn == true`!)
// Matches `fused_gdn_step_norm_kernel<128, true, USE_SIGMOID, false>` to 0-ULP along every root-to-node path!
template <int D = 128, bool USE_SIGMOID = true>
__global__ void gdn_tree_serial_ro_h64_kernel(
    const float* __restrict__ S,                  // [Hv, D, D] (READ-ONLY!)
    const __nv_bfloat16* __restrict__ Q,          // [T, Hk, D]
    const __nv_bfloat16* __restrict__ K,          // [T, Hk, D]
    const __nv_bfloat16* __restrict__ V,          // [T, Hv, D]
    const __nv_bfloat16* __restrict__ Z,          // [T, Hv, D]
    const float* __restrict__ decay,              // [T, Hv]
    const float* __restrict__ beta,               // [T, Hv]
    const float* __restrict__ gamma,              // [D]
    const uint32_t* __restrict__ d_ancestor_mask, // [T]
    __nv_bfloat16* __restrict__ Y_rot_fp16,       // [T, Hv, D] (__half* WHT-64 rotated)
    int T, int Hk, int Hv, float eps = 1e-6f
) {
    const int hv = blockIdx.x;
    const int t_node = blockIdx.y;
    if (hv >= Hv || t_node >= T) return;
    const int hk = hv / (Hv / Hk);
    const int tid = threadIdx.x; // 0..255
    const int r = tid >> 1;      // 0..127
    const int hlf = tid & 1;     // 0 or 1
    const int c0 = hlf * (D / 2);

    __shared__ float sh_q[D];
    __shared__ float sh_k[D];
    __shared__ float sh_norm[8];
    __shared__ float sh_y[D];

    const float4* s_ptr4 = reinterpret_cast<const float4*>(S + (static_cast<size_t>(hv) * D + r) * D + c0);
    float s_reg[D / 2];
    #pragma unroll
    for (int i = 0; i < D / 8; ++i) {
        const float4 v4 = s_ptr4[i];
        s_reg[i * 4 + 0] = v4.x;
        s_reg[i * 4 + 1] = v4.y;
        s_reg[i * 4 + 2] = v4.z;
        s_reg[i * 4 + 3] = v4.w;
    }

    const uint32_t valid_bits = (T >= 32) ? 0xFFFFFFFFu : ((1u << T) - 1u);
    uint32_t rem = d_ancestor_mask[t_node] & valid_bits;
    float y_r = 0.0f;

    while (rem != 0u) {
        const int a = __ffs(static_cast<int>(rem)) - 1;
        rem &= (rem - 1u);
        if (tid < D) {
            sh_k[tid] = __bfloat162float(K[(static_cast<size_t>(a) * Hk + hk) * D + tid]);
            if (a == t_node) sh_q[tid] = __bfloat162float(Q[(static_cast<size_t>(a) * Hk + hk) * D + tid]);
        }
        __syncthreads();

        const float alpha = __expf(decay[static_cast<size_t>(a) * Hv + hv]);
        const float bt    = beta[static_cast<size_t>(a) * Hv + hv];
        const float v_r   = __bfloat162float(V[(static_cast<size_t>(a) * Hv + hv) * D + r]);

        float pred_part = 0.0f;
        #pragma unroll 8
        for (int c = 0; c < D / 2; ++c) {
            const float sc = s_reg[c] * alpha;
            s_reg[c] = sc;
            pred_part = fmaf(sc, sh_k[c0 + c], pred_part);
        }
        const float pred_r  = pred_part + __shfl_xor_sync(0xffffffffu, pred_part, 1);
        const float delta_r = bt * (v_r - pred_r);

        float y_part = 0.0f;
        #pragma unroll 8
        for (int c = 0; c < D / 2; ++c) {
            const float s_new = fmaf(delta_r, sh_k[c0 + c], s_reg[c]);
            s_reg[c] = s_new;
            if (a == t_node) y_part = fmaf(s_new, sh_q[c0 + c], y_part);
        }
        if (a == t_node) y_r = y_part + __shfl_xor_sync(0xffffffffu, y_part, 1);
        __syncthreads();
    }

    const float g_w = gamma[r];
    float ss = (hlf == 0) ? (y_r * y_r) : 0.0f;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sh_norm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float sum = (tid < 8) ? sh_norm[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (tid == 0) sh_norm[0] = rsqrtf(sum / static_cast<float>(D) + eps);
    }
    __syncthreads();
    if (hlf == 0) {
        const float z_r = __bfloat162float(Z[(static_cast<size_t>(t_node) * Hv + hv) * D + r]);
        const float sig_z = 1.0f / (1.0f + __expf(-z_r));
        const float gate_z = USE_SIGMOID ? sig_z : (z_r * sig_z);
        sh_y[r] = (y_r * sh_norm[0] * g_w) * gate_z;
    }
    __syncthreads();
    if (tid < 64) {
        const int blk = tid >> 5;
        const int lane = tid & 31;
        const int i0 = blk * 64 + lane * 2;
        float a = sh_y[i0], b = sh_y[i0 + 1];
        const float t0 = a + b, t1 = a - b;
        a = t0; b = t1;
        #pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            const float oa = __shfl_xor_sync(0xffffffffu, a, mask);
            const float ob = __shfl_xor_sync(0xffffffffu, b, mask);
            const bool hi = (lane & mask) != 0;
            a = hi ? (oa - a) : (a + oa);
            b = hi ? (ob - b) : (b + ob);
        }
        __half* Yh = reinterpret_cast<__half*>(Y_rot_fp16) + (static_cast<size_t>(t_node) * Hv + hv) * D + i0;
        *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b * 0.125f);
    }
}

// Canonical 0-ULP FP32 Tree-Path GDN Commit (matches `fused_gdn_step_norm_kernel`'s exact 2-thread-per-row FP32 order!)
template <int D = 128>
__global__ void gdn_commit_tree_path_serial_all_layers_kernel(
    float* __restrict__ S_all,
    __nv_bfloat16* __restrict__ conv_state_all,
    const __nv_bfloat16* __restrict__ K_all,
    const __nv_bfloat16* __restrict__ V_all,
    const float* __restrict__ decay_all,
    const float* __restrict__ beta_all,
    const __nv_bfloat16* __restrict__ conv_in_all,
    const int32_t* __restrict__ d_win_nodes,
    int n_commit, int spec_T_cap, int Hk, int Hv
) {
    const int hv = blockIdx.x;
    const int g  = blockIdx.y;
    if (hv >= Hv || n_commit <= 0) return;
    const int hk  = hv / (Hv / Hk);
    const int tid = threadIdx.x; // 0..255
    const int r   = tid >> 1;    // 0..127
    const int hlf = tid & 1;     // 0 or 1
    const int c0  = hlf * (D / 2);

    const size_t s_layer_stride = static_cast<size_t>(Hv) * D * D;
    const size_t k_layer_stride = static_cast<size_t>(spec_T_cap) * Hk * D;
    const size_t v_layer_stride = static_cast<size_t>(spec_T_cap) * Hv * D;
    const size_t d_layer_stride = static_cast<size_t>(spec_T_cap) * Hv;

    float* S_g = S_all + static_cast<size_t>(g) * s_layer_stride;
    const __nv_bfloat16* K_g = K_all + static_cast<size_t>(g) * k_layer_stride;
    const __nv_bfloat16* V_g = V_all + static_cast<size_t>(g) * v_layer_stride;
    const float* dec_g  = decay_all + static_cast<size_t>(g) * d_layer_stride;
    const float* beta_g = beta_all  + static_cast<size_t>(g) * d_layer_stride;

    __shared__ float sh_k[D];

    float4* s_ptr4 = reinterpret_cast<float4*>(S_g + (static_cast<size_t>(hv) * D + r) * D + c0);
    float s_reg[D / 2];
    #pragma unroll
    for (int i = 0; i < D / 8; ++i) {
        const float4 v4 = s_ptr4[i];
        s_reg[i * 4 + 0] = v4.x;
        s_reg[i * 4 + 1] = v4.y;
        s_reg[i * 4 + 2] = v4.z;
        s_reg[i * 4 + 3] = v4.w;
    }

    for (int step = 0; step < n_commit; ++step) {
        const int node = d_win_nodes[step];
        if (tid < D) {
            sh_k[tid] = __bfloat162float(K_g[(static_cast<size_t>(node) * Hk + hk) * D + tid]);
        }
        __syncthreads();

        const float alpha = __expf(dec_g[static_cast<size_t>(node) * Hv + hv]);
        const float bt    = beta_g[static_cast<size_t>(node) * Hv + hv];
        const float v_r   = __bfloat162float(V_g[(static_cast<size_t>(node) * Hv + hv) * D + r]);

        float pred_part = 0.0f;
        #pragma unroll 8
        for (int c = 0; c < D / 2; ++c) {
            const float sc = s_reg[c] * alpha;
            s_reg[c] = sc;
            pred_part = fmaf(sc, sh_k[c0 + c], pred_part);
        }
        const float pred_r  = pred_part + __shfl_xor_sync(0xffffffffu, pred_part, 1);
        const float delta_r = bt * (v_r - pred_r);
        #pragma unroll 8
        for (int c = 0; c < D / 2; ++c) {
            s_reg[c] = fmaf(delta_r, sh_k[c0 + c], s_reg[c]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < D / 8; ++i) {
        s_ptr4[i] = make_float4(s_reg[i * 4 + 0], s_reg[i * 4 + 1], s_reg[i * 4 + 2], s_reg[i * 4 + 3]);
    }

    if (conv_state_all != nullptr && conv_in_all != nullptr) {
        const int C_qkv = (2 * Hk + Hv) * D;
        const int total_threads_layer = Hv * 256;
        const int gtid = hv * 256 + tid;
        __nv_bfloat16* st_g = conv_state_all + static_cast<size_t>(g) * C_qkv * 3;
        const __nv_bfloat16* in_g = conv_in_all + static_cast<size_t>(g) * spec_T_cap * C_qkv;
        for (int c = gtid; c < C_qkv; c += total_threads_layer) {
            __nv_bfloat16* st = st_g + static_cast<size_t>(c) * 3;
            __nv_bfloat16 s0 = st[0], s1 = st[1], s2 = st[2];
            for (int step = 0; step < n_commit; ++step) {
                const int node = d_win_nodes[step];
                s0 = s1;
                s1 = s2;
                s2 = in_g[static_cast<size_t>(node) * C_qkv + c];
            }
            st[0] = s0; st[1] = s1; st[2] = s2;
        }
    }
}

// Canonical 0-ULP Tree-16 QSA Indexer Tail-Block Scorer:
// Recomputes exact causal block scores `scores[t, blk]` for all tail blocks `blk in [base_pos>>2 .. pos_ids[t]>>2]`
// mixing committed `K_ring_raw` (p < base_pos) and transient `tree_K_raw` along node t's exact ancestor path (p >= base_pos)!
template <int D_IDX = 128, int N_ROT = 64>
__global__ void qsa_indexer_fix_tree_tail_scores_kernel(
    const float* __restrict__ K_ring_raw,         // [ring_cap, D_idx]
    const float* __restrict__ tree_K_raw,         // [T_tree, D_idx]
    const float* __restrict__ k_norm_w,           // [D_idx]
    const int32_t* __restrict__ pos_ids,          // [T]
    const int32_t* __restrict__ d_base_pos,       // [1]
    const uint32_t* __restrict__ d_ancestor_mask, // [T]
    const int32_t* __restrict__ Q_i8x4,           // [T, H_idx, D_idx/4]
    const float* __restrict__ Q_sc,               // [T, H_idx]
    float* __restrict__ scores,                   // [T, n_blocks]
    int T, int H_idx, int n_blocks,
    float rope_theta = 1000000.0f, float eps = 1e-6f, int raw_ring_mask = 0x7fffffff
) {
    const int t = blockIdx.x;
    const int b_off = blockIdx.y;
    const int d = threadIdx.x; // 0..D_IDX-1
    if (t >= T || d >= D_IDX) return;

    const int base_pos = *d_base_pos;
    const int pos_t    = pos_ids[t];
    const int blk_beg  = base_pos >> 2;
    const int blk_end  = pos_t >> 2;
    const int blk      = blk_beg + b_off;
    if (blk > blk_end || blk >= n_blocks) return;

    __shared__ int sh_anc_at_depth[32];
    __shared__ int sh_n_anc;
    if (d == 0) {
        int n_anc = 0;
        const uint32_t valid_bits = (T >= 32) ? 0xFFFFFFFFu : ((1u << T) - 1u);
        uint32_t rem = d_ancestor_mask[t] & valid_bits;
        while (rem != 0u && n_anc < 32) {
            const int a = __ffs(static_cast<int>(rem)) - 1;
            rem &= (rem - 1u);
            sh_anc_at_depth[n_anc++] = a;
        }
        sh_n_anc = n_anc;
    }
    __syncthreads();
    const int n_anc = sh_n_anc;

    const int p0  = blk * 4;
    const int cnt = min(4, pos_t - p0 + 1);
    if (cnt <= 0) return;

    float mean_v = 0.0f;
    for (int i = 0; i < cnt; ++i) {
        const int p = p0 + i;
        if (p < base_pos) {
            mean_v += K_ring_raw[static_cast<size_t>(p & raw_ring_mask) * D_IDX + d];
        } else {
            const int dp = p - base_pos;
            const int a  = (dp >= 0 && dp < n_anc) ? sh_anc_at_depth[dp] : 0;
            mean_v += tree_K_raw[static_cast<size_t>(a) * D_IDX + d];
        }
    }
    mean_v /= static_cast<float>(cnt);

    __shared__ float sh_v[D_IDX];
    __shared__ float sh_r[4];
    float ss = mean_v * mean_v;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_r[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (d == 0) sh_r[0] = rsqrtf(v / static_cast<float>(D_IDX) + eps);
    }
    __syncthreads();
    sh_v[d] = mean_v * sh_r[0] * k_norm_w[d];
    __syncthreads();

    float out_v = sh_v[d];
    if (d < N_ROT) {
        const int half = N_ROT >> 1;
        const int pi = (d < half) ? d : (d - half);
        const float ang = static_cast<float>(p0) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        const float x0 = sh_v[pi], x1 = sh_v[pi + half];
        out_v = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    __syncthreads();
    sh_v[d] = out_v;

    float amax = fabsf(out_v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    if ((d & 31) == 0) sh_r[d >> 5] = amax;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (d == 0) sh_r[0] = fmaxf(v / 127.0f, 1e-8f);
    }
    __syncthreads();

    if (d < 32) {
        const float ks = sh_r[0];
        const float inv_ks = 1.0f / ks;
        int32_t kv = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_ks, -127.0f), 127.0f));
            kv |= (q & 0xFF) << (c * 8);
        }
        float total = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            const int32_t qv = Q_i8x4[(static_cast<size_t>(t) * H_idx + h) * 32 + d];
            int dot = __dp4a(qv, kv, 0);
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            if (d == 0) {
                total += fmaxf(static_cast<float>(dot) * Q_sc[static_cast<size_t>(t) * H_idx + h] * ks, 0.0f);
            }
        }
        if (d == 0) scores[static_cast<size_t>(t) * n_blocks + blk] = total;
    }
}

// K/V-only RMSNorm + IMRoPE(64) + BF16/K8V8 scatter for restoring winning branch QSA KV slots [pos_base..pos_base+n_commit-1]
template <int D = 256, int N_ROT = 64>
__global__ void qsa_kv_only_norm_rope_scatter_k8v8_kernel(
    const __nv_bfloat16* __restrict__ KV_in,  // [n_commit, 2*Hkv*D] (K in [0..C_kv), V in [C_kv..2*C_kv))
    const float* __restrict__ k_gamma,        // [D]
    __nv_bfloat16* __restrict__ K_pages_bf16, // [P, Hkv, 512, D] or nullptr
    __nv_bfloat16* __restrict__ V_pages_bf16, // [P, Hkv, 512, D] or nullptr
    uint8_t* __restrict__ KV_pages_k8v8,      // [P, Hkv, 128, 2048] or nullptr
    float* __restrict__ KV_pages_sc,          // [P, Hkv, 128, 8] or nullptr
    const int32_t* __restrict__ page_table,   // [max_pages]
    int pos_base, int n_commit, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    const int32_t* __restrict__ pos_to_phys_blk = nullptr
) {
    const int t = blockIdx.x;
    const int h_idx = blockIdx.y; // 0 .. Hkv - 1
    if (t >= n_commit || h_idx >= Hkv) return;
    const int tid = threadIdx.x; // 0 .. D-1 (256)
    const int pos = pos_base + t;
    const int C_kv = Hkv * D;
    const __nv_bfloat16* src = KV_in + static_cast<size_t>(t) * (2 * C_kv) + h_idx * D;

    __shared__ float sh_vec[D];
    __shared__ float sh_red[8];

    float val = __bfloat162float(src[tid]);
    float ss = val * val;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sh_red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 8) ? sh_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (tid == 0) sh_red[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();

    sh_vec[tid] = val * sh_red[0] * k_gamma[tid];
    __syncthreads();

    float out_v = sh_vec[tid];
    if (tid < N_ROT) {
        const int half_r = N_ROT >> 1;
        const int pair_i = (tid < half_r) ? tid : (tid - half_r);
        float freq = powf(rope_theta, -static_cast<float>(2 * pair_i) / static_cast<float>(N_ROT));
        float angle = static_cast<float>(pos) * freq;
        float c, s;
        __sincosf(angle, &s, &c);
        float x0 = sh_vec[pair_i];
        float x1 = sh_vec[pair_i + half_r];
        out_v = (tid < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    const int page_id_bf = (K_pages_bf16 != nullptr || V_pages_bf16 != nullptr) ? page_table[pos >> 9] : 0;
    const int slot_bf    = pos & 511;
    const size_t slot_base = (static_cast<size_t>(page_id_bf) * Hkv + h_idx) * 512 + slot_bf;
    const size_t kv_off = slot_base * D + tid;

    const __nv_bfloat16 k_bf = __float2bfloat16(out_v);
    const __nv_bfloat16 v_bf = KV_in[static_cast<size_t>(t) * (2 * C_kv) + C_kv + h_idx * D + tid];
    if (K_pages_bf16 != nullptr) K_pages_bf16[kv_off] = k_bf;
    if (V_pages_bf16 != nullptr) V_pages_bf16[kv_off] = v_bf;

    if (KV_pages_k8v8 != nullptr) {
        const float kf = __bfloat162float(k_bf);
        const float vf = __bfloat162float(v_bf);
        float kamax = fabsf(kf);
        float vamax = fabsf(vf);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kamax = fmaxf(kamax, __shfl_down_sync(0xffffffffu, kamax, o));
            vamax = fmaxf(vamax, __shfl_down_sync(0xffffffffu, vamax, o));
        }
        __shared__ float sh_vred[8];
        if ((tid & 31) == 0) {
            sh_red[tid >> 5]  = kamax;
            sh_vred[tid >> 5] = vamax;
        }
        __syncthreads();
        const int phys_blk    = (pos_to_phys_blk != nullptr) ? pos_to_phys_blk[t] : -1;
        const int k8_page_id  = (phys_blk >= 0) ? (phys_blk >> 7) : page_table[pos >> 9];
        const int blk_in_page = (phys_blk >= 0) ? (phys_blk & 127) : ((pos & 511) >> 2);
        const int tok_in_blk  = pos & 3;
        const size_t blk_idx  = (static_cast<size_t>(k8_page_id) * Hkv + h_idx) * 128 + blk_in_page;
        if (tid < 32) {
            float km = (tid < 8) ? sh_red[tid]  : 0.0f;
            float vm = (tid < 8) ? sh_vred[tid] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                km = fmaxf(km, __shfl_down_sync(0xffffffffu, km, o));
                vm = fmaxf(vm, __shfl_down_sync(0xffffffffu, vm, o));
            }
            if (tid == 0) {
                float ksc = fmaxf(km * (1.0f / 127.0f), 1e-12f);
                float vsc = fmaxf(vm * (1.0f / 127.0f), 1e-12f);
                sh_red[0]  = 1.0f / ksc;
                sh_vred[0] = 1.0f / vsc;
                KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
                KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
            }
        }
        __syncthreads();
        const int8_t kq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(kf * sh_red[0]))));
        const int8_t vq = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf * sh_vred[0]))));
        uint8_t* blk_ptr = KV_pages_k8v8 + blk_idx * 2048;
        blk_ptr[tok_in_blk * D + tid]        = static_cast<uint8_t>(kq);
        blk_ptr[1024 + tid * 4 + tok_in_blk] = static_cast<uint8_t>(vq);
    }
}

// K/V-only RMSNorm + IMRoPE(64) + H256-rotated K4V4 scatter for restoring winning branch QSA KV slots
template <int D = 256, int N_ROT = 64>
__global__ void __launch_bounds__(128, 6) qsa_kv_only_norm_rope_scatter_k4v4_kernel(
    const __nv_bfloat16* __restrict__ KV_in,  // [n_commit, 2*Hkv*D]
    const float* __restrict__ k_gamma,        // [D]
    uint8_t* __restrict__ KV_pages_k4v4,      // [P, Hkv, 128, 1024]
    float* __restrict__ KV_pages_sc,          // [P, Hkv, 128, 8]
    const int32_t* __restrict__ page_table,   // [max_pages]
    int pos_base, int n_commit, int Hkv,
    float rope_theta = 1000000.0f,
    float eps = 1e-6f,
    const int32_t* __restrict__ pos_to_phys_blk = nullptr
) {
    static_assert(D == 256 && N_ROT == 64, "qsa_kv_only_norm_rope_scatter_k4v4_kernel requires D==256, N_ROT==64");
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int t     = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h_idx = static_cast<int>(blockIdx.y);
    if (t >= n_commit || h_idx >= Hkv || KV_pages_k4v4 == nullptr) return;

    const int C_kv = Hkv * D;
    const int d0   = lane * 8;
    const int pos  = pos_base + t;
    const size_t kv_in_off = static_cast<size_t>(t) * (2 * C_kv) + h_idx * D + d0;
    const uint4 k_raw = *reinterpret_cast<const uint4*>(KV_in + kv_in_off);
    const uint4 v_raw = *reinterpret_cast<const uint4*>(KV_in + kv_in_off + C_kv);
    const auto* kb2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
    const auto* vb2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
    const float4 g0 = *reinterpret_cast<const float4*>(k_gamma + d0);
    const float4 g1 = *reinterpret_cast<const float4*>(k_gamma + d0 + 4);

    float kf[8], vf[8];
    float ss = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fk = __bfloat1622float2(kb2[p]);
        const float2 fv = __bfloat1622float2(vb2[p]);
        kf[p * 2 + 0] = fk.x; kf[p * 2 + 1] = fk.y;
        vf[p * 2 + 0] = fv.x; vf[p * 2 + 1] = fv.y;
        ss = fmaf(fk.x, fk.x, ss);
        ss = fmaf(fk.y, fk.y, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);

    kf[0] *= inv_rms * g0.x; kf[1] *= inv_rms * g0.y;
    kf[2] *= inv_rms * g0.z; kf[3] *= inv_rms * g0.w;
    kf[4] *= inv_rms * g1.x; kf[5] *= inv_rms * g1.y;
    kf[6] *= inv_rms * g1.z; kf[7] *= inv_rms * g1.w;

    if (lane < 8) {
        const bool  is_lo          = (lane < 4);
        const int   pair_base      = (lane & 3) * 8;
        const float neg_log2_theta = -log2f(rope_theta);
        const float inv_nrot       = 2.0f / static_cast<float>(N_ROT);
        const float pos_f          = static_cast<float>(pos);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float partner = __shfl_xor_sync(0x000000FFu, kf[k], 4);
            const float freq    = exp2f(neg_log2_theta * (static_cast<float>(pair_base + k) * inv_nrot));
            float s, c;
            __sincosf(pos_f * freq, &s, &c);
            const float x0 = is_lo ? kf[k]   : partner;
            const float x1 = is_lo ? partner : kf[k];
            kf[k] = is_lo ? fmaf(x0, c, -x1 * s) : fmaf(x1, c, x0 * s);
        }
    }

    kernels::qsa_k4v4_detail::wht256_warp_8(kf, lane);
    kernels::qsa_k4v4_detail::wht256_warp_8(vf, lane);

    const float ksc     = kernels::qsa_k4v4_detail::compute_k4v4_scale_warp_8(kf);
    const float vsc     = kernels::qsa_k4v4_detail::compute_k4v4_scale_warp_8(vf);
    const uint32_t k_u4 = kernels::qsa_k4v4_detail::pack8_s4_interleaved(kf, 1.0f / ksc);
    const uint32_t v_u4 = kernels::qsa_k4v4_detail::pack8_s4_interleaved(vf, 1.0f / vsc);

    const int phys_blk    = (pos_to_phys_blk != nullptr) ? __ldg(pos_to_phys_blk + t) : -1;
    const int k4_page_id  = (phys_blk >= 0) ? (phys_blk >> 7) : __ldg(page_table + (pos >> 9));
    const int blk_in_page = (phys_blk >= 0) ? (phys_blk & 127) : ((pos & 511) >> 2);
    const int tok_in_blk  = pos & 3;
    const size_t blk_idx  = (static_cast<size_t>(k4_page_id) * Hkv + h_idx) * 128 + blk_in_page;

    uint32_t* blk_u32 = reinterpret_cast<uint32_t*>(KV_pages_k4v4) + blk_idx * 256;
    blk_u32[tok_in_blk * 32 + lane]       = k_u4;
    blk_u32[128 + tok_in_blk * 32 + lane] = v_u4;
    if (lane == 0) {
        KV_pages_sc[blk_idx * 8 + tok_in_blk]     = ksc;
        KV_pages_sc[blk_idx * 8 + 4 + tok_in_blk] = vsc;
    }
}

// ============================================================================
// Wave Z5 Helper Kernels (`static __global__`, 0 B spills, 0 [R+UR]):
//   1) QSA DSA Short-Ctx `cudaGraphCondTypeIf(pos + T > budget)` handle setter
//   2) Batch Layer-0 Overlapped DF11 PLE Mapped-Wait Dequant (`T = 1..64`)
//   3) Device-Count Zero-Replay Speculative Commit Kernels (for `dmtp_spec_while_graph`)
// ============================================================================
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
static constexpr int kMaxQsaIdxIfHandles = 32;

struct QsaIdxCondHandleArray {
    int count = 0;
    cudaGraphConditionalHandle h[kMaxQsaIdxIfHandles]{};
};

static __global__ void optc_set_qsa_idx_cond_handles_kernel(
    const int32_t* __restrict__ pos_ids,
    int T,
    int idx_budget,
    QsaIdxCondHandleArray handles
) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= handles.count || T <= 0) return;
    const int max_pos = __ldg(pos_ids + (T - 1));
    const unsigned int need_sparse = ((max_pos + 1) > idx_budget) ? 1u : 0u;
    cudaGraphSetConditional(handles.h[tid], need_sparse);
}
#endif

static __global__ void optc_ple_dequant_fp8_mapped_wait_batch_kernel(
    const uint8_t*  __restrict__ ple_raw_mapped,     // [T, 2048] mapped FP8-E4M3
    const uint64_t* __restrict__ ple_ready_seq_map,  // [1] mapped pinned host ready seq
    const uint64_t* __restrict__ ple_target_seq,     // [1] device target seq
    float weight_scale,
    __nv_bfloat16*  __restrict__ out_bf16,           // [T, 2048]
    uint64_t max_wait_cycles
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255 (256 * 8 = 2048)
    if (tid == 0) {
        const uint64_t target = *ple_target_seq;
        const uint64_t t0 = clock64();
        for (;;) {
            uint64_t cur = 0ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(cur) : "l"(ple_ready_seq_map) : "memory");
#else
            cur = *reinterpret_cast<const volatile uint64_t*>(ple_ready_seq_map);
            __threadfence_system();
#endif
            if (cur >= target) break;
            if ((clock64() - t0) >= max_wait_cycles) break;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(200);
#endif
        }
    }
    __syncthreads();

    const size_t row_off = static_cast<size_t>(t) * 2048ULL + static_cast<size_t>(tid) * 8ULL;
    const uint8_t* src8  = ple_raw_mapped + row_off;
    uint32_t lo = 0u, hi = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];"
                 : "=r"(lo), "=r"(hi) : "l"(src8) : "memory");
#else
    const volatile uint32_t* p32 = reinterpret_cast<const volatile uint32_t*>(src8);
    lo = p32[0];
    hi = p32[1];
#endif
    uint8_t b[8];
    b[0] = static_cast<uint8_t>(lo);
    b[1] = static_cast<uint8_t>(lo >> 8);
    b[2] = static_cast<uint8_t>(lo >> 16);
    b[3] = static_cast<uint8_t>(lo >> 24);
    b[4] = static_cast<uint8_t>(hi);
    b[5] = static_cast<uint8_t>(hi >> 8);
    b[6] = static_cast<uint8_t>(hi >> 16);
    b[7] = static_cast<uint8_t>(hi >> 24);

    __nv_bfloat16 out[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_fp8_e4m3 f;
        f.__x = b[i];
        out[i] = __float2bfloat16(static_cast<float>(f) * weight_scale);
    }
    *reinterpret_cast<uint4*>(out_bf16 + row_off) = *reinterpret_cast<const uint4*>(out);
}

// Device-count 1-launch FP32 DeltaNet All-Layer GDN State Commit (1 <= *d_n_commit <= 16)
template <int DV = 16, int THREADS = 256>
static __global__ void __launch_bounds__(THREADS, 6)
optc_gdn_commit_state_dev_n_kernel(
    float* __restrict__ S_all,
    const __nv_bfloat16* __restrict__ K_all,
    const __nv_bfloat16* __restrict__ V_all,
    const float* __restrict__ decay_all,
    const float* __restrict__ beta_all,
    const int32_t* __restrict__ d_n_commit,
    int spec_T_cap, int Hk, int Hv
) {
    constexpr int MAX_T = 16;
    constexpr int D     = 128;
    constexpr int WARPS = THREADS / 32;
    constexpr int RPW   = DV / WARPS;

    const int hv   = static_cast<int>(blockIdx.x);
    const int vblk = static_cast<int>(blockIdx.y);
    const int g    = static_cast<int>(blockIdx.z);
    const int T    = __ldg(d_n_commit);
    if (hv >= Hv || T <= 0 || T > MAX_T) return;

    const int hk   = hv / (Hv / Hk);
    const int v0   = vblk * DV;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t s_layer_stride = static_cast<size_t>(Hv) * D * D;
    const size_t k_layer_stride = static_cast<size_t>(spec_T_cap) * Hk * D;
    const size_t v_layer_stride = static_cast<size_t>(spec_T_cap) * Hv * D;
    const size_t d_layer_stride = static_cast<size_t>(spec_T_cap) * Hv;

    const size_t s_tile_off = static_cast<size_t>(g) * s_layer_stride + (static_cast<size_t>(hv) * D + v0) * D;
    float* S_tile           = S_all + s_tile_off;
    const __nv_bfloat16* K  = K_all + static_cast<size_t>(g) * k_layer_stride;
    const __nv_bfloat16* V  = V_all + static_cast<size_t>(g) * v_layer_stride;
    const float* decay      = decay_all + static_cast<size_t>(g) * d_layer_stride;
    const float* beta       = beta_all  + static_cast<size_t>(g) * d_layer_stride;

    __shared__ alignas(16) float sh_K[MAX_T][D];   // 8,192 B
    __shared__ alignas(16) float sh_V[MAX_T][DV];  // 1,024 B
    __shared__ float sh_alpha[MAX_T];              // 64 B
    __shared__ float sh_beta[MAX_T];               // 64 B

    float4 s4[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int r_loc = warp * RPW + r;
        const float4* s_row4 = reinterpret_cast<const float4*>(S_tile + static_cast<size_t>(r_loc) * D);
        s4[r] = s_row4[lane];
    }

    if (tid < T) {
        sh_alpha[tid] = __expf(__ldg(decay + static_cast<size_t>(tid) * Hv + hv));
        sh_beta[tid]  = __ldg(beta  + static_cast<size_t>(tid) * Hv + hv);
    }
    for (int idx = tid; idx < T * 16; idx += THREADS) {
        const int t  = idx >> 4;
        const int c8 = (idx & 15) * 8;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(K + (static_cast<size_t>(t) * Hk + hk) * D + c8));
        const auto* bv  = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(bv[0]);
        const float2 f1 = __bfloat1622float2(bv[1]);
        const float2 f2 = __bfloat1622float2(bv[2]);
        const float2 f3 = __bfloat1622float2(bv[3]);
        *reinterpret_cast<float4*>(&sh_K[t][c8 + 0]) = make_float4(f0.x, f0.y, f1.x, f1.y);
        *reinterpret_cast<float4*>(&sh_K[t][c8 + 4]) = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
    for (int idx = tid; idx < T * DV; idx += THREADS) {
        const int t  = idx / DV;
        const int dv = idx % DV;
        sh_V[t][dv] = __bfloat162float(__ldg(V + (static_cast<size_t>(t) * Hv + hv) * D + v0 + dv));
    }
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        const float alpha = sh_alpha[t];
        const float bt    = sh_beta[t];
        const float4 k4   = *reinterpret_cast<const float4*>(&sh_K[t][lane * 4]);
        float dot[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            s4[r].x *= alpha;
            s4[r].y *= alpha;
            s4[r].z *= alpha;
            s4[r].w *= alpha;
            dot[r] = fmaf(s4[r].x, k4.x, fmaf(s4[r].y, k4.y, fmaf(s4[r].z, k4.z, s4[r].w * k4.w)));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                dot[r] += __shfl_xor_sync(0xffffffffu, dot[r], off);
            }
        }
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const float v_r   = sh_V[t][warp * RPW + r];
            const float delta = bt * (v_r - dot[r]);
            s4[r].x = fmaf(delta, k4.x, s4[r].x);
            s4[r].y = fmaf(delta, k4.y, s4[r].y);
            s4[r].z = fmaf(delta, k4.z, s4[r].z);
            s4[r].w = fmaf(delta, k4.w, s4[r].w);
        }
    }

    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int r_loc = warp * RPW + r;
        float4* s_out_row4 = reinterpret_cast<float4*>(S_tile + static_cast<size_t>(r_loc) * D);
        s_out_row4[lane] = s4[r];
    }
}

static __global__ void optc_gdn_conv_commit_dev_n_kernel(
    __nv_bfloat16* __restrict__ conv_state_all,
    const __nv_bfloat16* __restrict__ conv_in_all,
    const int32_t* __restrict__ d_n_commit,
    int spec_T_cap, int C_qkv
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int n_commit = __ldg(d_n_commit);
    if (c >= C_qkv || n_commit <= 0) return;
    __nv_bfloat16* st = conv_state_all + (static_cast<size_t>(g) * C_qkv + c) * 3;
    const __nv_bfloat16* in_g = conv_in_all + static_cast<size_t>(g) * spec_T_cap * C_qkv;
    if (n_commit >= 3) {
        st[0] = in_g[static_cast<size_t>(n_commit - 3) * C_qkv + c];
        st[1] = in_g[static_cast<size_t>(n_commit - 2) * C_qkv + c];
        st[2] = in_g[static_cast<size_t>(n_commit - 1) * C_qkv + c];
        return;
    }
    __nv_bfloat16 s0 = st[0], s1 = st[1], s2 = st[2];
    for (int t = 0; t < n_commit; ++t) {
        s0 = s1; s1 = s2;
        s2 = in_g[static_cast<size_t>(t) * C_qkv + c];
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

static __global__ void optc_ple_conv_commit_dev_n_kernel(
    const __nv_bfloat16* __restrict__ gv_norm,
    __nv_bfloat16* __restrict__ conv_state,
    const int32_t* __restrict__ d_n_commit,
    int C
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int n_commit = __ldg(d_n_commit);
    if (c >= C || n_commit <= 0) return;
    __nv_bfloat16* st = conv_state + static_cast<size_t>(c) * 12;
    if (n_commit >= 12) {
        const int base = n_commit - 12;
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            st[i] = gv_norm[static_cast<size_t>(base + i) * C + c];
        }
        return;
    }
    __nv_bfloat16 h[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) h[i] = st[i];
    for (int t = 0; t < n_commit; ++t) {
        #pragma unroll
        for (int i = 0; i < 11; ++i) h[i] = h[i + 1];
        h[11] = gv_norm[static_cast<size_t>(t) * C + c];
    }
    #pragma unroll
    for (int i = 0; i < 12; ++i) st[i] = h[i];
}

template <int D_IDX = 128, int N_ROT = 64>
static __global__ void optc_qsa_repack_single_block_dev_n_kernel(
    const kernels::QsaIdxRepackSlotDesc* __restrict__ descs,
    int n_slots,
    const int32_t* __restrict__ d_n_commit,
    int T_verify,
    const int32_t* __restrict__ d_pos_end,
    float rope_theta, float eps, int raw_ring_mask
) {
    const int qi = static_cast<int>(blockIdx.x);
    const int d  = static_cast<int>(threadIdx.x);
    const int n_commit = __ldg(d_n_commit);
    if (n_commit >= T_verify || n_commit <= 0) return;
    const int pos_end = __ldg(d_pos_end);
    if (qi >= n_slots || pos_end < 0 || d >= D_IDX) return;
    const kernels::QsaIdxRepackSlotDesc desc = descs[qi];
    if (desc.k_raw == nullptr || desc.k_norm == nullptr ||
        desc.k_i8x4 == nullptr || desc.k_sc == nullptr) return;
    const float* __restrict__ K_ring_raw = desc.k_raw;
    const float* __restrict__ k_norm_w   = desc.k_norm;
    int32_t* __restrict__ K_blk_i8x4     = desc.k_i8x4;
    float* __restrict__ K_blk_sc         = desc.k_sc;

    const int blk = pos_end >> 2;
    const int p0  = blk * 4;
    const int cnt = min(4, pos_end - p0 + 1);
    if (cnt <= 0) return;

    float mean_v = 0.0f;
    for (int i = 0; i < cnt; ++i) mean_v += K_ring_raw[static_cast<size_t>((p0 + i) & raw_ring_mask) * D_IDX + d];
    mean_v /= static_cast<float>(cnt);

    __shared__ float sh_v[D_IDX];
    __shared__ float sh_r[4];
    float ss = mean_v * mean_v;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_r[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (d == 0) sh_r[0] = rsqrtf(v / static_cast<float>(D_IDX) + eps);
    }
    __syncthreads();
    sh_v[d] = mean_v * sh_r[0] * k_norm_w[d];
    __syncthreads();

    float out_v = sh_v[d];
    if (d < N_ROT) {
        const int half = N_ROT >> 1;
        const int pi = (d < half) ? d : (d - half);
        float ang = static_cast<float>(p0) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = sh_v[pi], x1 = sh_v[pi + half];
        out_v = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    __syncthreads();
    sh_v[d] = out_v;

    float amax = fabsf(out_v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    if ((d & 31) == 0) sh_r[d >> 5] = amax;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (d == 0) sh_r[0] = fmaxf(v / 127.0f, 1e-8f);
    }
    __syncthreads();
    const float sc = sh_r[0];
    const float inv_sc = 1.0f / sc;
    if (d == 0) K_blk_sc[blk] = sc;
    if (d < (D_IDX >> 2)) {
        int32_t packed = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_sc, -127.0f), 127.0f));
            packed |= (q & 0xFF) << (c * 8);
        }
        K_blk_i8x4[static_cast<size_t>(blk) * (D_IDX >> 2) + d] = packed;
    }
}

static __global__ void optc_compact_dmtp_taps_dev_n_kernel(
    __nv_bfloat16* dTapBuf,
    int src_stride_T,
    const int32_t* __restrict__ d_n_commit,
    int H
) {
    const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int n_commit = __ldg(d_n_commit);
    if (col >= H || n_commit <= 0 || src_stride_T <= 1) return;
    const int src_row = n_commit - 1;
    const size_t h = static_cast<size_t>(H);
    const size_t stride = static_cast<size_t>(src_stride_T) * h;
    const size_t row_off = static_cast<size_t>(src_row) * h + static_cast<size_t>(col);
    const __nv_bfloat16 v0 = dTapBuf[0ULL * stride + row_off];
    const __nv_bfloat16 v1 = dTapBuf[1ULL * stride + row_off];
    const __nv_bfloat16 v2 = dTapBuf[2ULL * stride + row_off];
    const __nv_bfloat16 v3 = dTapBuf[3ULL * stride + row_off];
    const __nv_bfloat16 v4 = dTapBuf[4ULL * stride + row_off];
    dTapBuf[0ULL * h + static_cast<size_t>(col)] = v0;
    dTapBuf[1ULL * h + static_cast<size_t>(col)] = v1;
    dTapBuf[2ULL * h + static_cast<size_t>(col)] = v2;
    dTapBuf[3ULL * h + static_cast<size_t>(col)] = v3;
    dTapBuf[4ULL * h + static_cast<size_t>(col)] = v4;
}

struct LayerWeights {
    LayerType type = LayerType::GDN;
    const float* attn_hc_gamma = nullptr; // [4, H] (folded 1.0 + w for real Qwen4)
    const float* mlp_hc_gamma  = nullptr; // [4, H]
    // Optional exact dynamic Hyper-Connection weights (Qwen4MoeTextGatedResidual! Supports BF16, FMT_INT8_ROW, or WT-5A2 NVFP4)
    HcMatrixView attn_hc_down; // [R, 4H]
    HcMatrixView attn_hc_up;   // [4H, R]
    const __nv_bfloat16* attn_hc_inj  = nullptr; // [4, 4H]
    HcMatrixView mlp_hc_down;  // [R, 4H]
    HcMatrixView mlp_hc_up;    // [4H, R]
    const __nv_bfloat16* mlp_hc_inj   = nullptr; // [4, 4H]
    bool has_attn_hc_nvfp4() const { return attn_hc_down.is_nvfp4() && attn_hc_up.is_nvfp4(); }
    bool has_mlp_hc_nvfp4()  const { return mlp_hc_down.is_nvfp4()  && mlp_hc_up.is_nvfp4(); }
    bool has_attn_hc_fp8()   const { return attn_hc_down.is_fp8()   && attn_hc_up.is_fp8(); }
    bool has_mlp_hc_fp8()    const { return mlp_hc_down.is_fp8()    && mlp_hc_up.is_fp8(); }
    // Optional Moonshot M1 Static-HC weights (auto-dispatched when attn_hc_down / mlp_hc_down are null!)
    const float* attn_hc_static_gate = nullptr; // [4, H] or [4] FP32
    const float* attn_hc_static_inj  = nullptr; // [4] FP32 direct multiplier
    bool         attn_hc_gate_scalar = false;
    bool         attn_hc_is_static   = false;
    const float* mlp_hc_static_gate  = nullptr; // [4, H] or [4] FP32
    const float* mlp_hc_static_inj   = nullptr; // [4] FP32 direct multiplier
    bool         mlp_hc_gate_scalar  = false;
    bool         mlp_hc_is_static    = false;

    // GDN weights
    H64Int6WeightView gdn_qkvz;           // [2*Hk*D + 2*Hv*D, H] (packed qkv + z)
    H64Int6WeightView gdn_out_proj;       // [H, Hv*D]
    const __nv_bfloat16* gdn_conv_w = nullptr; // [C_qkv, 4]
    const __nv_bfloat16* gdn_a_w    = nullptr; // [Hv, H]
    const __nv_bfloat16* gdn_b_w    = nullptr; // [Hv, H]
    const float* gdn_A_log          = nullptr; // [Hv]
    const float* gdn_dt_bias        = nullptr; // [Hv]
    const float* gdn_norm_w         = nullptr; // [D_gdn]

    // QSA weights (+ optional exact Sparse Indexer!)
    H64Int6WeightView qsa_q_gate;         // [2 * Hq * D_qsa, H] (first half=Q, second half=gate)
    H64Int6WeightView qsa_kv;             // [2 * Hkv * D_qsa, H] (first half=K, second half=V)
    H64Int6WeightView qsa_o_proj;         // [H, Hq * D_qsa]
    const float* qsa_q_norm         = nullptr; // [D_qsa]
    const float* qsa_k_norm         = nullptr; // [D_qsa]
    const __nv_bfloat16* qsa_idx_qk = nullptr; // [(H_idx + 1) * D_idx, H]
    const float* qsa_idx_qn         = nullptr; // [D_idx]
    const float* qsa_idx_kn         = nullptr; // [D_idx]

    // MoE + Shared Expert weights (+ exact shared_expert_gate!)
    Nvfp4ExpertBankView moe;
    H64Int6WeightView shared_gate_up;          // [2 * Is, H]
    H64Int6WeightView shared_down;             // [H, Is]
    const __nv_bfloat16* shared_expert_gate = nullptr; // [H] (nullptr -> gate=1.0)
};

struct PleLayerWeights {
    bool enabled = false;
    int embed_dim = 0;
    const __nv_bfloat16* embed_table = nullptr; // optional [V, D_ple] GPU table (35B feeds dPleIn from RAM INT4!)
    const __nv_bfloat16* key_proj    = nullptr; // [4H, D_ple]
    const __nv_bfloat16* val_proj    = nullptr; // [H, D_ple]
    const float* norm_key            = nullptr; // [4, H]
    const float* norm_query          = nullptr; // [4, H]
    const float* norm_conv           = nullptr; // [4, H]
    const __nv_bfloat16* conv_w      = nullptr; // [4H, 4]
};

// Wave 6A + 6D: Zero-Spill 1-CTA Softmax + Top-K + Verifier-Expert-Reuse + Deterministic O(1) Dual-Mask CSR Compaction
// Supports T <= 64, E <= 256, K <= 8:
//   - When `reuse_split_T > 0 && reuse_split_T < T`:
//       * Verifier rows `0 .. reuse_split_T - 1` execute 100% EXACT unmodified top-K routing and populate
//         256-bit `uint64_t sh_active_mask_v[4]`.
//       * Optional `draft_shared_topk > 0` (e.g., 6): pools draft router probabilities across rows
//         `reuse_split_T .. T - 1` strictly inside `sh_active_mask_v` and selects top-`min(draft_shared_topk, |U_v|)`.
//       * Draft rows `reuse_split_T .. T - 1` mask logits outside allowed set to `-inf` (strict subset guard:
//         if `|allowed| < K`, remaining distinct slots come from `sh_active_mask_v` with exact 0.0 weight!)
//       * GUARANTEED INVARIANT: `extra_experts == 0` across all layers!
__global__ __launch_bounds__(256, 2)
void router_topk_sort_1cta_t64_kernel(
    const float* __restrict__ logits,       // [T, E] (or [T, E, split_k] if split_k > 1) FP32
    int32_t*     __restrict__ raw_exp,      // [T * K] (optional)
    float*       __restrict__ raw_w,        // [T * K] (optional)
    int32_t*     __restrict__ d_U_active,   // [1]
    int32_t*     __restrict__ active_exp,   // [max_U]
    int32_t*     __restrict__ tok_offsets,  // [max_U + 1]
    int32_t*     __restrict__ tok_ids,      // [T * K]
    float*       __restrict__ tok_weights,  // [T * K]
    int32_t*     __restrict__ tok_slot_map, // [T * K]
    int T, int K, int E,
    int reuse_split_T = 0,
    int draft_shared_topk = 0,
    int split_k = 1,
    int32_t* __restrict__ d_u_stats = nullptr, // optional [3]: {U_ver, U_tot, U_extra}
    int stats_split_T = 0,
    int copy_row0_to_t = -1,                   // Wave 6E: optional dup pending row (e.g., T_ver) routed identically to row 0!
    int32_t* __restrict__ tile_exp   = nullptr,
    int32_t* __restrict__ tile_m_off = nullptr,
    int32_t* __restrict__ tile_m_len = nullptr,
    int32_t* __restrict__ d_n_tiles  = nullptr
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ int32_t            sh_raw_e[64 * 8];
    __shared__ float              sh_raw_w[64 * 8];
    __shared__ uint32_t           sh_tok_mask_lo[256];
    __shared__ uint32_t           sh_tok_mask_hi[256];
    __shared__ int32_t            sh_cur[256];
    __shared__ int32_t            sh_warp_u[8];
    __shared__ int32_t            sh_warp_s[8];
    __shared__ int32_t            sh_warp_b0[8];
    __shared__ int32_t            sh_warp_b1[8];
    __shared__ int32_t            sh_warp_b2[8];
    __shared__ int32_t            sh_tot_b0;
    __shared__ int32_t            sh_tot_b1;
    __shared__ unsigned long long sh_active_mask_v[4];
    __shared__ unsigned long long sh_draft_mask[4];
    __shared__ float              sh_pool_score[256];

    sh_tok_mask_lo[tid] = 0u;
    sh_tok_mask_hi[tid] = 0u;
    if (tid < 4) {
        sh_active_mask_v[tid] = 0ULL;
        sh_draft_mask[tid]    = 0ULL;
    }
    const bool reuse_on = (reuse_split_T > 0 && reuse_split_T < T);
    const int  T_phase1 = reuse_on ? reuse_split_T : T;
    if (reuse_on && draft_shared_topk > 0) {
        sh_pool_score[tid] = 0.0f;
    }
    __syncthreads();

    // 1) Phase 1: Exact unmodified warp-parallel Softmax + Top-K on rows `0 .. T_phase1 - 1` (0B stack, 0B spills!)
    for (int t = warp; t < T_phase1; t += 8) {
        const float* lrow = logits + static_cast<size_t>(t) * E * split_k;
        float vals[8];
        float mx = -1e30f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = lane + r * 32;
            float lv = -1e30f;
            if (e < E) {
                if (split_k == 1) {
                    lv = lrow[e];
                } else {
                    const float* ep = lrow + static_cast<size_t>(e) * split_k;
                    lv = 0.0f;
                    for (int sk = 0; sk < split_k; ++sk) lv += ep[sk];
                }
            }
            vals[r] = isfinite(lv) ? lv : -1e30f;
            mx = fmaxf(mx, vals[r]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = lane + r * 32;
            const float p = (e < E) ? __expf(vals[r] - mx) : 0.0f;
            vals[r] = p;
            sum += p;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv_s = 1.0f / fmaxf(sum, 1e-12f);
        #pragma unroll
        for (int r = 0; r < 8; ++r) vals[r] *= inv_s;

        int   my_e  = 0;
        float my_w  = 0.0f;
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bv = -1.0f;
            int   be = 1000000;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int e = lane + r * 32;
                if (vals[r] > bv || (vals[r] == bv && e < be)) { bv = vals[r]; be = e; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int   oe = __shfl_xor_sync(0xffffffffu, be, o);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
            }
            if (be >= E) be = 0;
            if (lane == k) {
                my_e = be;
                my_w = bv;
            }
            w_sum += bv;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (lane + r * 32 == be) vals[r] = -2.0f;
            }
        }
        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const int   idx   = t * K + lane;
            const float cw    = my_w * inv_w;
            sh_raw_e[idx]     = my_e;
            sh_raw_w[idx]     = cw;
            if (raw_exp != nullptr) raw_exp[idx] = my_e;
            if (raw_w   != nullptr) raw_w[idx]   = cw;
            if (t < 32) atomicOr(&sh_tok_mask_lo[my_e], 1u << t);
            else        atomicOr(&sh_tok_mask_hi[my_e], 1u << (t - 32));
            if (reuse_on) {
                atomicOr(&sh_active_mask_v[my_e >> 6], 1ULL << (my_e & 63));
            }
        }
    }
    __syncthreads();

    // 1b) Phase 2 (Verifier-Expert-Reuse ONLY): optional dup row copy + restrict draft rows strictly inside `sh_active_mask_v[4]`!
    if (reuse_on) {
        if (copy_row0_to_t == T_phase1 && copy_row0_to_t < T) {
            if (warp == 0 && lane < K) {
                const int32_t my_e = sh_raw_e[lane];
                const float   cw   = sh_raw_w[lane];
                const int     idx  = copy_row0_to_t * K + lane;
                sh_raw_e[idx]      = my_e;
                sh_raw_w[idx]      = cw;
                if (raw_exp != nullptr) raw_exp[idx] = my_e;
                if (raw_w   != nullptr) raw_w[idx]   = cw;
                if (copy_row0_to_t < 32) atomicOr(&sh_tok_mask_lo[my_e], 1u << copy_row0_to_t);
                else                     atomicOr(&sh_tok_mask_hi[my_e], 1u << (copy_row0_to_t - 32));
            }
            __syncthreads();
        }
        const int T_phase2 = (copy_row0_to_t == T_phase1) ? (T_phase1 + 1) : T_phase1;

        if (draft_shared_topk > 0) {
            // Pool draft softmax probabilities strictly inside verifier active union `sh_active_mask_v`
            for (int t = T_phase2 + warp; t < T; t += 8) {
                const float* lrow = logits + static_cast<size_t>(t) * E * split_k;
                float vals[8];
                float mx = -3.402823466e+38f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int  e       = lane + r * 32;
                    const bool allowed = (e < E) && (((sh_active_mask_v[e >> 6] >> (e & 63)) & 1ULL) != 0ULL);
                    float lv = -1e30f;
                    if (allowed) {
                        if (split_k == 1) {
                            lv = lrow[e];
                        } else {
                            const float* ep = lrow + static_cast<size_t>(e) * split_k;
                            lv = 0.0f;
                            for (int sk = 0; sk < split_k; ++sk) lv += ep[sk];
                        }
                        lv = isfinite(lv) ? lv : -1e30f;
                        mx = fmaxf(mx, lv);
                    }
                    vals[r] = lv;
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

                float sum = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int  e       = lane + r * 32;
                    const bool allowed = (e < E) && (((sh_active_mask_v[e >> 6] >> (e & 63)) & 1ULL) != 0ULL);
                    const float p = allowed ? __expf(vals[r] - mx) : 0.0f;
                    vals[r] = p;
                    sum += p;
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float inv_s = 1.0f / fmaxf(sum, 1e-12f);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int  e       = lane + r * 32;
                    const bool allowed = (e < E) && (((sh_active_mask_v[e >> 6] >> (e & 63)) & 1ULL) != 0ULL);
                    if (allowed) atomicAdd(&sh_pool_score[e], vals[r] * inv_s);
                }
            }
            __syncthreads();

            // Warp 0 selects top-`min(draft_shared_topk, |U_v|)` pooled experts strictly inside `sh_active_mask_v`!
            if (warp == 0) {
                float pvals[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int  e       = lane + r * 32;
                    const bool allowed = (e < E) && (((sh_active_mask_v[e >> 6] >> (e & 63)) & 1ULL) != 0ULL);
                    pvals[r] = allowed ? sh_pool_score[e] : -2.0f;
                }
                const int avail = __popcll(sh_active_mask_v[0]) + __popcll(sh_active_mask_v[1])
                                + __popcll(sh_active_mask_v[2]) + __popcll(sh_active_mask_v[3]);
                const int pool_k = (draft_shared_topk < avail) ? draft_shared_topk : avail;
                for (int pk = 0; pk < pool_k; ++pk) {
                    float bv = -1.0f;
                    int   be = 1000000;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int e = lane + r * 32;
                        if (pvals[r] > bv || (pvals[r] == bv && e < be)) { bv = pvals[r]; be = e; }
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                        const int   oe = __shfl_xor_sync(0xffffffffu, be, o);
                        if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                    }
                    if (bv < 0.0f || be >= E) break;
                    if (lane == 0) {
                        sh_draft_mask[be >> 6] |= (1ULL << (be & 63));
                    }
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (lane + r * 32 == be) pvals[r] = -2.0f;
                    }
                }
            }
            __syncthreads();
        } else {
            if (tid < 4) sh_draft_mask[tid] = sh_active_mask_v[tid];
            __syncthreads();
        }

        // Route draft rows `T_phase2 .. T - 1` strictly inside `sh_draft_mask` (with 0-weight distinct fallback
        // inside `sh_active_mask_v` if `|sh_draft_mask| < K` -> 0 collisions AND 0 extra experts GUARANTEED!)
        for (int t = T_phase2 + warp; t < T; t += 8) {
            const float* lrow = logits + static_cast<size_t>(t) * E * split_k;
            float vals[8];
            float mx = -3.402823466e+38f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int  e       = lane + r * 32;
                const bool in_pool = (e < E) && (((sh_draft_mask[e >> 6] >> (e & 63)) & 1ULL) != 0ULL);
                float lv = -1e30f;
                if (in_pool) {
                    if (split_k == 1) {
                        lv = lrow[e];
                    } else {
                        const float* ep = lrow + static_cast<size_t>(e) * split_k;
                        lv = 0.0f;
                        for (int sk = 0; sk < split_k; ++sk) lv += ep[sk];
                    }
                    lv = isfinite(lv) ? lv : -1e30f;
                    mx = fmaxf(mx, lv);
                }
                vals[r] = lv;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

            float sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int  e       = lane + r * 32;
                const bool in_pool = (e < E) && (((sh_draft_mask[e >> 6] >> (e & 63)) & 1ULL) != 0ULL);
                const bool in_ver  = (e < E) && (((sh_active_mask_v[e >> 6] >> (e & 63)) & 1ULL) != 0ULL);
                const float p = in_pool ? __expf(vals[r] - mx) : 0.0f;
                // Sentinel tiers: >= 0.0f (in_pool), -0.5f (in_ver fallback w=0), -2.0f (disallowed forever!)
                vals[r] = in_pool ? p : (in_ver ? -0.5f : -2.0f);
                sum += p;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float inv_s = 1.0f / fmaxf(sum, 1e-12f);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (vals[r] >= 0.0f) vals[r] *= inv_s;
            }

            int   my_e  = 0;
            float my_w  = 0.0f;
            float w_sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                float bv = -1.0f;
                int   be = 1000000;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int e = lane + r * 32;
                    if (vals[r] > bv || (vals[r] == bv && e < be)) { bv = vals[r]; be = e; }
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    const int   oe = __shfl_xor_sync(0xffffffffu, be, o);
                    if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                }
                if (be >= E) be = 0;
                const float eff_w = (bv > 0.0f) ? bv : 0.0f;
                if (lane == k) {
                    my_e = be;
                    my_w = eff_w;
                }
                w_sum += eff_w;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (lane + r * 32 == be) vals[r] = -2.0f;
                }
            }
            if (lane < K) {
                const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
                const int   idx   = t * K + lane;
                const float cw    = my_w * inv_w;
                sh_raw_e[idx]     = my_e;
                sh_raw_w[idx]     = cw;
                if (raw_exp != nullptr) raw_exp[idx] = my_e;
                if (raw_w   != nullptr) raw_w[idx]   = cw;
                if (t < 32) atomicOr(&sh_tok_mask_lo[my_e], 1u << t);
                else        atomicOr(&sh_tok_mask_hi[my_e], 1u << (t - 32));
            }
        }
        __syncthreads();
    }

    // 2) O(1) Dual-Mask `__popc` expert count + 8-warp ballot/scan CSR compaction (+ optional LJF Split-M tile table)
    const int32_t cnt = (tid < E) ? (__popc(sh_tok_mask_lo[tid]) + __popc(sh_tok_mask_hi[tid])) : 0;
    const uint32_t active_mask = __ballot_sync(0xffffffffu, cnt > 0);
    const int32_t warp_u_cnt   = __popc(active_mask);
    const int32_t lane_u_off   = __popc(active_mask & ((1u << lane) - 1u));

    int32_t scan_c = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, scan_c, o);
        if (lane >= o) scan_c += up;
    }
    const int32_t lane_s_off = scan_c - cnt;

    const bool emit_tiles = (d_n_tiles != nullptr);
    int32_t t_b0 = 0, lane_b0_off = 0, lb1 = 0, lb2 = 0;
    if (emit_tiles) {
        t_b0 = (cnt > 16) ? ((cnt + 15) >> 4) : 0;
        int32_t scan_b0 = t_b0;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, scan_b0, o);
            if (lane >= o) scan_b0 += up;
        }
        lane_b0_off = scan_b0 - t_b0;
        const uint32_t m_b1 = __ballot_sync(0xffffffffu, cnt > 8 && cnt <= 16);
        const uint32_t m_b2 = __ballot_sync(0xffffffffu, cnt > 0 && cnt <= 8);
        const int32_t wb1   = __popc(m_b1);
        const int32_t wb2   = __popc(m_b2);
        lb1 = __popc(m_b1 & ((1u << lane) - 1u));
        lb2 = __popc(m_b2 & ((1u << lane) - 1u));
        if (lane == 31) {
            sh_warp_b0[warp] = scan_b0;
            sh_warp_b1[warp] = wb1;
            sh_warp_b2[warp] = wb2;
        }
    }

    if (lane == 31) {
        sh_warp_u[warp] = warp_u_cnt;
        sh_warp_s[warp] = scan_c;
    }
    __syncthreads();

    if (warp == 0) {
        const int32_t wu = (lane < 8) ? sh_warp_u[lane] : 0;
        const int32_t ws = (lane < 8) ? sh_warp_s[lane] : 0;
        int32_t wu_s = wu, ws_s = ws;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int32_t up_u = __shfl_up_sync(0xffffffffu, wu_s, o);
            const int32_t up_s = __shfl_up_sync(0xffffffffu, ws_s, o);
            if (lane >= o) { wu_s += up_u; ws_s += up_s; }
        }
        if (lane < 8) {
            sh_warp_u[lane] = wu_s - wu;
            sh_warp_s[lane] = ws_s - ws;
        }
        if (lane == 7) {
            *d_U_active       = wu_s;
            tok_offsets[wu_s] = ws_s;
        }
        if (emit_tiles) {
            const int32_t b0 = (lane < 8) ? sh_warp_b0[lane] : 0;
            const int32_t b1 = (lane < 8) ? sh_warp_b1[lane] : 0;
            const int32_t b2 = (lane < 8) ? sh_warp_b2[lane] : 0;
            int32_t b0s = b0, b1s = b1, b2s = b2;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int32_t u0 = __shfl_up_sync(0xffffffffu, b0s, o);
                const int32_t u1 = __shfl_up_sync(0xffffffffu, b1s, o);
                const int32_t u2 = __shfl_up_sync(0xffffffffu, b2s, o);
                if (lane >= o) { b0s += u0; b1s += u1; b2s += u2; }
            }
            if (lane < 8) {
                sh_warp_b0[lane] = b0s - b0;
                sh_warp_b1[lane] = b1s - b1;
                sh_warp_b2[lane] = b2s - b2;
            }
            if (lane == 7) {
                sh_tot_b0  = b0s;
                sh_tot_b1  = b1s;
                *d_n_tiles = b0s + b1s + b2s;
            }
        }
    }
    __syncthreads();

    if (cnt > 0) {
        const int32_t u_idx = sh_warp_u[warp] + lane_u_off;
        const int32_t s_off = sh_warp_s[warp] + lane_s_off;
        active_exp[u_idx]   = tid;
        tok_offsets[u_idx]  = s_off;
        sh_cur[tid]         = s_off;
        if (emit_tiles) {
            if (cnt > 16) {
                const int32_t tb = sh_warp_b0[warp] + lane_b0_off;
                for (int32_t k = 0; k < t_b0; ++k) {
                    const int32_t ms  = k << 4;
                    const int32_t rem = cnt - ms;
                    tile_exp[tb + k]   = tid;
                    tile_m_off[tb + k] = s_off + ms;
                    tile_m_len[tb + k] = ((rem < 16) ? rem : 16) | 0x10000;
                }
            } else if (cnt > 8) {
                const int32_t tb = sh_tot_b0 + sh_warp_b1[warp] + lb1;
                tile_exp[tb]   = tid;
                tile_m_off[tb] = s_off;
                tile_m_len[tb] = cnt;
            } else {
                const int32_t tb = sh_tot_b0 + sh_tot_b1 + sh_warp_b2[warp] + lb2;
                tile_exp[tb]   = tid;
                tile_m_off[tb] = s_off;
                tile_m_len[tb] = cnt;
            }
        }
    }
    __syncthreads();

    // 3) O(1) Deterministic Scatter (0 loops, 0 divs, 0 atomics!)
    for (int t = warp; t < T; t += 8) {
        if (lane < K) {
            const int idx  = t * K + lane;
            const int ej   = sh_raw_e[idx];
            const int rank = (t < 32)
                ? __popc(sh_tok_mask_lo[ej] & ((1u << t) - 1u))
                : (__popc(sh_tok_mask_lo[ej]) + __popc(sh_tok_mask_hi[ej] & ((1u << (t - 32)) - 1u)));
            const int dst  = sh_cur[ej] + rank;
            tok_ids[dst]      = t;
            tok_weights[dst]  = sh_raw_w[idx];
            tok_slot_map[idx] = dst;
        }
    }

    // 4) Optional zero-overhead per-layer active-expert telemetry {U_ver, U_tot, U_extra}
    if (d_u_stats != nullptr) {
        __syncthreads();
        const int split_eff = (stats_split_T > 0 && stats_split_T < T) ? stats_split_T
                            : ((reuse_split_T > 0 && reuse_split_T < T) ? reuse_split_T : T);
        const uint32_t v_lo_mask = (split_eff >= 32) ? 0xFFFFFFFFu : ((split_eff <= 0) ? 0u : ((1u << split_eff) - 1u));
        const uint32_t v_hi_mask = (split_eff <= 32) ? 0u : ((split_eff >= 64) ? 0xFFFFFFFFu : ((1u << (split_eff - 32)) - 1u));
        const bool in_ver = (tid < E) && (((sh_tok_mask_lo[tid] & v_lo_mask) | (sh_tok_mask_hi[tid] & v_hi_mask)) != 0u);
        const bool in_tot = (cnt > 0);
        const int32_t wu_v = __popc(__ballot_sync(0xffffffffu, in_ver));
        const int32_t wu_x = __popc(__ballot_sync(0xffffffffu, in_tot && !in_ver));
        if (lane == 31) {
            sh_warp_u[warp] = wu_v;
            sh_warp_s[warp] = wu_x;
        }
        __syncthreads();
        if (warp == 0) {
            int32_t sv = (lane < 8) ? sh_warp_u[lane] : 0;
            int32_t sx = (lane < 8) ? sh_warp_s[lane] : 0;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                sv += __shfl_down_sync(0xffffffffu, sv, o);
                sx += __shfl_down_sync(0xffffffffu, sx, o);
            }
            if (lane == 0) {
                d_u_stats[0] = sv;
                d_u_stats[1] = sv + sx;
                d_u_stats[2] = sx;
            }
        }
    }
}

inline void launch_router_topk_sort_t64(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_gate,
    float*   logits_scratch,
    int32_t* raw_exp_scratch,
    float*   raw_w_scratch,
    int32_t* d_U_active,
    int32_t* active_exp,
    int32_t* tok_offsets,
    int32_t* tok_ids,
    float*   tok_weights,
    int32_t* tok_slot_map,
    int T, int H, int E, int K,
    cudaStream_t stream = nullptr,
    const kernels::RouterCausalEmaArgs* ema = nullptr,
    int reuse_split_T = 0,
    int draft_shared_topk = 0,
    bool canonical_splitk = false,
    int32_t* d_u_stats = nullptr,
    int stats_split_T = 0,
    int copy_row0_to_t = -1,
    const kernels::MoeSplitMTileTable* splitm = nullptr,
    bool* wrote_splitm_out = nullptr
) {
    if (wrote_splitm_out != nullptr) *wrote_splitm_out = false;
    const bool use_ema = (ema != nullptr && ema->enabled());
    const bool use_sm  = (!canonical_splitk && splitm != nullptr && splitm->valid());
    int32_t* t_exp = use_sm ? splitm->tile_exp   : nullptr;
    int32_t* t_off = use_sm ? splitm->tile_m_off : nullptr;
    int32_t* t_len = use_sm ? splitm->tile_m_len : nullptr;
    int32_t* t_cnt = use_sm ? splitm->d_n_tiles  : nullptr;
    if (canonical_splitk && T >= 2 && T <= 32 && ((E % 16) == 0) && ((H % 256) == 0) && H >= 2048 && H <= 2560) {
        const int sk = H / 256;
        if (T <= 8) {
            kernels::router_gate_tc_v3_splitk_kernel<8><<<dim3(E / 16, sk), 256, 0, stream>>>(X, W_gate, logits_scratch, H, E, sk, T);
        } else if (T <= 16) {
            kernels::router_gate_tc_v3_splitk_kernel<16><<<dim3(E / 16, sk), 256, 0, stream>>>(X, W_gate, logits_scratch, H, E, sk, T);
        } else {
            kernels::router_gate_tc_v3_splitk_kernel<32><<<dim3(E / 16, sk), 256, 0, stream>>>(X, W_gate, logits_scratch, H, E, sk, T);
        }
        if (use_ema) {
            kernels::launch_router_causal_ema_apply(logits_scratch, *ema, T, E, sk, stream);
            router_topk_sort_1cta_t64_kernel<<<1, 256, 0, stream>>>(
                logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map, T, K, E,
                reuse_split_T, draft_shared_topk, 1, d_u_stats, stats_split_T, copy_row0_to_t);
        } else {
            router_topk_sort_1cta_t64_kernel<<<1, 256, 0, stream>>>(
                logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map, T, K, E,
                reuse_split_T, draft_shared_topk, sk, d_u_stats, stats_split_T, copy_row0_to_t);
        }
        return;
    }

    if (((E % 8) == 0) && ((H % 128) == 0)) {
        const int n_k_tot = H >> 7;
        const int sk      = (n_k_tot >= 4) ? 4 : 1;
        const dim3 grid(static_cast<unsigned int>(E >> 3), static_cast<unsigned int>(sk));
        for (int off = 0; off < T; off += 32) {
            const int cnt = std::min(32, T - off);
            const __nv_bfloat16* xp = X + static_cast<size_t>(off) * H;
            float* lp = logits_scratch + static_cast<size_t>(off) * E;
            if (cnt <= 16) {
                kernels::router_gemm_tc_small_kernel<16, false><<<grid, 128, 0, stream>>>(
                    xp, W_gate, lp, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, cnt, H, E, K, sk);
            } else {
                kernels::router_gemm_tc_small_kernel<32, false><<<grid, 128, 0, stream>>>(
                    xp, W_gate, lp, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, cnt, H, E, K, sk);
            }
        }
    } else {
        const int blocks = (E + 1) / 2;
        int off = 0;
        while (off < T) {
            const int rem = T - off;
            const int c   = (rem >= 8) ? 8 : ((rem >= 4) ? 4 : ((rem >= 2) ? 2 : 1));
            const __nv_bfloat16* xp = X + static_cast<size_t>(off) * H;
            float* lp = logits_scratch + static_cast<size_t>(off) * E;
            if (c == 1)      kernels::router_gate_gemv_tiled_kernel<1><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
            else if (c == 2) kernels::router_gate_gemv_tiled_kernel<2><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
            else if (c == 4) kernels::router_gate_gemv_tiled_kernel<4><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
            else             kernels::router_gate_gemv_tiled_kernel<8><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
            off += c;
        }
    }
    if (use_ema) {
        kernels::launch_router_causal_ema_apply(logits_scratch, *ema, T, E, 1, stream);
    }
    const bool reuse_on = (reuse_split_T > 0 && reuse_split_T < T);
    if (!canonical_splitk && kernels::optc_use_w9b_router() && !use_ema && reuse_on
        && T >= 1 && T <= 64 && E <= 256 && K > 0 && K <= 8) {
        kernels::launch_router_duallane_reuse_fused_1cta(
            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
            tok_ids, tok_weights, tok_slot_map, T, K, E,
            reuse_split_T, draft_shared_topk, d_u_stats, stats_split_T, copy_row0_to_t, stream,
            use_sm ? splitm : nullptr);
        if (wrote_splitm_out != nullptr) *wrote_splitm_out = use_sm;
        return;
    }
    if (!canonical_splitk && kernels::optc_use_w8c1_duallane() && !use_ema
        && T >= 1 && T <= 64 && E <= 256 && K > 0 && K <= 8
        && raw_exp_scratch != nullptr && raw_w_scratch != nullptr
        && (reuse_on || T >= 16)) {
        kernels::launch_router_topk_reuse_parallel_t64(
            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
            tok_ids, tok_weights, tok_slot_map, T, K, E,
            reuse_split_T, draft_shared_topk, d_u_stats, stats_split_T, copy_row0_to_t, stream,
            use_sm ? splitm : nullptr);
        if (wrote_splitm_out != nullptr) *wrote_splitm_out = use_sm;
        return;
    }
    router_topk_sort_1cta_t64_kernel<<<1, 256, 0, stream>>>(
        logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
        tok_ids, tok_weights, tok_slot_map, T, K, E,
        reuse_split_T, draft_shared_topk, 1, d_u_stats, stats_split_T, copy_row0_to_t,
        t_exp, t_off, t_len, t_cnt);
    if (wrote_splitm_out != nullptr) *wrote_splitm_out = use_sm;
}

struct PrefixSnapshot {
    int kv_len = 0;
    std::vector<int32_t> token_ids;
    std::vector<float> last_logits_host;
    int32_t last_argmax = 0;
    bool has_last_logits = false;
    std::vector<__nv_bfloat16> last_taps_host;
    std::vector<float> gdn_states_host;
    std::vector<__nv_bfloat16> conv_states_host;
    std::vector<__nv_bfloat16> qsa_k_host; // per QSA layer: [n_pages_used, Hkv, 512, D_qsa]
    std::vector<__nv_bfloat16> qsa_v_host;
    std::vector<uint8_t> qsa_k8v8_host;    // used when k8v8_only_kv == true
    std::vector<uint8_t> qsa_k4v4_host;    // used when k4v4_only_kv == true
    std::vector<float>   qsa_kv_sc_host;
    std::vector<__half>  qsa_k_tail_host;  // Wave Z5: K4V4 rolling FP16 tail K [n_qsa, tail_pages, Hkv, 512, D]
    std::vector<__half>  qsa_v_tail_host;  // Wave Z5: K4V4 rolling FP16 tail V
    std::vector<int32_t> qsa_tail_ids_host;// Wave Z5: K4V4 rolling FP16 tail page IDs [n_qsa, kMaxTailPages]
    std::vector<__nv_bfloat16> ple_conv_host;
    std::vector<float> idx_k_raw_host;
    int idx_raw_row0 = 0; // when idx_raw_rows > 0: only boundary 4-tok block [row0..row0+idx_raw_rows-1] saved
    int idx_raw_rows = 0;
    std::vector<int32_t> idx_k_i8_host;
    std::vector<float> idx_k_sc_host;
    std::vector<uint8_t> idx_k_defect_host; // used when use_defect_kidx_z2 == true (32-block SoA, 32 B/blk)
    // Fixed-Origin CK=16 open-chunk history (preserved as-is without rounding for 0-bit-exact mid-chunk restore!)
    std::vector<__nv_bfloat16> fo_gdn_k_host;
    std::vector<__nv_bfloat16> fo_gdn_v_host;
    std::vector<float> fo_gdn_dec_host;
    std::vector<float> fo_gdn_beta_host;
    std::vector<float> router_ema_host;
    PleNgramHistory ple_history{};
};

enum class InplacePrefixMatch { NONE = 0, EXACT = 1, PREFIX_EXT = 2 };

// Zero-VRAM O(1)-host-RAM in-place GPU prefix checkpoint for arbitrary context lengths (up to 1M+).
// Keeps QSA KV pages [0..kv_len-1] and QSA indexer blocks [0..(kv_len-1)/4-1] resident in GPU VRAM
// (never mutated during decode pos >= kv_len) and snapshots ONLY O(1) decode-mutated state into a
// single reusable pinned host slab for ~2-4 ms async H2D restore (covering both Loop-1 and Loop-2!).
struct InplacePrefixCheckpoint {
    bool     valid = false;
    uint64_t kv_generation = 0;
    uint64_t prefix_hash = 0;
    int      kv_len = 0;
    std::vector<int32_t> token_ids;
    int32_t  last_argmax = 0;
    bool     has_last_logits = false;
    bool     has_last_taps = false;
    bool     has_fo_gdn = false;
    bool     has_ple_conv = false;
    bool     has_router_ema = false;
    bool     has_idx_boundary = false;
    bool     has_qsa_k4v4_tail = false;
    int      lsa_clustered_blks = 0;
    int      lsa_n_clusters = 0;
    int      idx_boundary_blk = -1;
    int      idx_boundary_raw_off = 0;
    int      idx_boundary_raw_rows = 0;
    int      n_gdn_saved = 0;
    int      n_qsa_saved = 0;
    PleNgramHistory ple_history{};

    // Reusable contiguous pinned host slab (freed in ~OptcEngine; ZERO VRAM!)
    uint8_t* pinned_slab = nullptr;
    size_t   pinned_slab_cap = 0;

    // 64B-aligned byte offsets & lengths inside pinned_slab
    size_t off_gdn_s = 0,       bytes_gdn_s = 0;
    size_t off_gdn_conv = 0,    bytes_gdn_conv = 0;
    size_t off_fo_k = 0,        bytes_fo_k = 0;
    size_t off_fo_v = 0,        bytes_fo_v = 0;
    size_t off_fo_dec = 0,      bytes_fo_dec = 0;
    size_t off_fo_beta = 0,     bytes_fo_beta = 0;
    size_t off_ple_conv = 0,    bytes_ple_conv = 0;
    size_t off_router_ema = 0,  bytes_router_ema = 0;
    size_t off_last_logits = 0, bytes_last_logits = 0;
    size_t off_last_taps = 0,   bytes_last_taps = 0;
    size_t off_idx_raw = 0,     bytes_idx_raw_per_slot = 0;
    size_t off_idx_i8 = 0,      bytes_idx_i8_per_slot = 0;
    size_t off_idx_sc = 0,      bytes_idx_sc_per_slot = 0;
    size_t off_qsa_k_tail = 0,  bytes_qsa_k_tail = 0;
    size_t off_qsa_v_tail = 0,  bytes_qsa_v_tail = 0;
    size_t off_qsa_tail_ids = 0, bytes_qsa_tail_ids = 0;
    size_t off_scalars = 0;     // int32_t[4]: [0]=last_argmax, [1]=pos_last, [2]=lsa_clustered_blks, [3]=lsa_n_clusters
};

class OptcEngine {
public:
    OptcRuntime rt;
    const __nv_bfloat16* embed_tokens = nullptr; // [V, H]
    const float* final_norm_w = nullptr;         // [H] (legacy static fallback)
    // Optional exact final `hyper_connection_mixer` (Qwen4MoeTextGatedResidual, use_combine=False!)
    const float* final_hc_gamma = nullptr;       // [4, H]
    HcMatrixView final_hc_down;                  // [R, 4H]
    HcMatrixView final_hc_up;                    // [4H, R]
    const float* final_hc_static_gate = nullptr; // [4, H] or [4] FP32 (Moonshot M1 Static-HC)
    bool         final_hc_gate_scalar = false;
    bool         final_hc_is_static   = false;
    bool         has_nvfp4_dense      = false;   // Auto-detected when loaded .optc contains NVFP4/mxf4_1t dense weights
    bool         mxf4_dense_1t        = false;   // True when .optc metadata specifies dense_fmt=="mxf4_1t"
    bool         has_nvfp4_hc         = false;   // Auto-detected when loaded .optc contains WT-5A2 NVFP4 Dynamic HC weights
    bool         has_fp8_dense        = false;   // Auto-detected when loaded .optc contains Wave F1 FP8-E4M3 dense weights
    bool         has_fp8_hc           = false;   // Auto-detected when loaded .optc contains Wave F1 FP8-E4M3 Dynamic HC weights
    // M2A-EMA: Optional Causal EMA Sticky Router (`router_ema_rho`/`router_ema_gamma`, 0 overhead when absent!)
    bool               has_causal_ema_router_ = false;
    std::vector<float> router_ema_rho_host;
    std::vector<float> router_ema_gamma_host;
    float*             d_router_ema_state = nullptr; // [L, E] FP32 streaming state (40 KiB on 35B; nullptr when disabled)
    float*             d_router_ema_spec  = nullptr; // [L, spec_ema_T_cap, E] FP32 read-only spec/tree trace (1.28 MiB)
    int                spec_ema_T_cap     = 32;
    std::vector<float> router_ema_bak_host;

    bool has_causal_ema_router() const noexcept { return has_causal_ema_router_; }

    void configure_causal_ema_router(const std::vector<float>& rho, const std::vector<float>& gamma) {
        const auto& s = rt.shape;
        if (static_cast<int>(rho.size()) != s.n_layers || static_cast<int>(gamma.size()) != s.n_layers) {
            throw std::invalid_argument("OptcEngine::configure_causal_ema_router: size mismatch vs n_layers");
        }
        router_ema_rho_host   = rho;
        router_ema_gamma_host = gamma;
        spec_ema_T_cap        = std::max(32, spec_T_cap);
        if (d_router_ema_state == nullptr) {
            d_router_ema_state = rt.arena.alloc_typed<float>(static_cast<size_t>(s.n_layers) * s.n_experts);
        }
        if (d_router_ema_spec == nullptr) {
            d_router_ema_spec = rt.arena.alloc_typed<float>(static_cast<size_t>(s.n_layers) * spec_ema_T_cap * s.n_experts);
        }
        OPTC_CK(cudaMemsetAsync(d_router_ema_state, 0, static_cast<size_t>(s.n_layers) * s.n_experts * sizeof(float), st_main));
        has_causal_ema_router_ = true;
    }

    bool fill_router_ema_args(
        int li, bool read_only, kernels::RouterCausalEmaArgs& out,
        const int32_t* parent_idx = nullptr, int branch_len = 0
    ) const noexcept {
        if (!has_causal_ema_router_ || d_router_ema_state == nullptr) return false;
        const int E = rt.shape.n_experts;
        out.ema_state    = d_router_ema_state + static_cast<size_t>(li) * E;
        out.ema_spec_out = (read_only && d_router_ema_spec != nullptr)
                         ? (d_router_ema_spec + static_cast<size_t>(li) * spec_ema_T_cap * E)
                         : nullptr;
        out.parent_idx   = parent_idx;
        out.rho          = router_ema_rho_host[static_cast<size_t>(li)];
        out.gamma        = router_ema_gamma_host[static_cast<size_t>(li)];
        out.branch_len   = branch_len;
        out.update_state = !read_only;
        return true;
    }

    void commit_router_ema_slot(int commit_slot, cudaStream_t stream = nullptr) {
        if (!has_causal_ema_router_ || d_router_ema_state == nullptr || d_router_ema_spec == nullptr) return;
        if (commit_slot < 0 || commit_slot >= spec_ema_T_cap) return;
        kernels::launch_router_causal_ema_commit_all_layers(
            d_router_ema_state, d_router_ema_spec,
            commit_slot, spec_ema_T_cap, rt.shape.n_layers, rt.shape.n_experts, stream ? stream : st_main);
    }

    bool all_layers_static_hc() const {
        if (layers.empty()) return false;
        for (const auto& lw : layers) {
            if (!lw.attn_hc_is_static || !lw.mlp_hc_is_static) return false;
            if (lw.attn_hc_down != nullptr || lw.mlp_hc_down != nullptr) return false;
        }
        return true;
    }

    bool all_dense_nvfp4() const {
        if (layers.empty() || !has_nvfp4_dense) return false;
        for (const auto& lw : layers) {
            if (lw.type == LayerType::GDN) {
                if (!lw.gdn_qkvz.is_nvfp4() || lw.gdn_qkvz.qlo != nullptr || lw.gdn_qkvz.is_int8() || lw.gdn_qkvz.is_fp8()) return false;
                if (!lw.gdn_out_proj.is_nvfp4() || lw.gdn_out_proj.qlo != nullptr || lw.gdn_out_proj.is_int8() || lw.gdn_out_proj.is_fp8()) return false;
            } else {
                if (!lw.qsa_q_gate.is_nvfp4() || lw.qsa_q_gate.qlo != nullptr || lw.qsa_q_gate.is_int8() || lw.qsa_q_gate.is_fp8()) return false;
                if (!lw.qsa_kv.is_nvfp4() || lw.qsa_kv.qlo != nullptr || lw.qsa_kv.is_int8() || lw.qsa_kv.is_fp8()) return false;
                if (!lw.qsa_o_proj.is_nvfp4() || lw.qsa_o_proj.qlo != nullptr || lw.qsa_o_proj.is_int8() || lw.qsa_o_proj.is_fp8()) return false;
            }
            if (!lw.shared_gate_up.is_nvfp4() || lw.shared_gate_up.qlo != nullptr || lw.shared_gate_up.is_int8() || lw.shared_gate_up.is_fp8()) return false;
            if (!lw.shared_down.is_nvfp4() || lw.shared_down.qlo != nullptr || lw.shared_down.is_int8() || lw.shared_down.is_fp8()) return false;
        }
        return true;
    }
    PleLayerWeights ple;
    LmHeadInt6View lm_head;
    std::vector<LayerWeights> layers;

    // Milestone 4: Optional Recurrent-Depth LoopAdapter (--loop-dir / --loop-depth 2|3; default OFF = 1)
    std::unique_ptr<LoopAdapter> loop_adapter;
    int loop_depth = 1;
    int base_n_gdn = 0;
    int base_n_qsa = 0;
    int core_n_gdn = 0;
    int core_n_qsa = 0;
    std::vector<int> gdn_base_slot;
    std::vector<int> qsa_base_slot;
    std::vector<int> core_gdn_rank;
    std::vector<int> core_qsa_rank;
    std::vector<int> qsa_layer_of_slot;

    bool loop_enabled() const noexcept {
        return loop_depth > 1 && loop_adapter != nullptr && loop_adapter->enabled();
    }

    // Must be called BEFORE `load_optc(...)` so recurrent GDN/QSA state slots & LoopAdapter scratch are sized!
    void load_loop_adapter(const std::string& loop_dir, int depth = 2) {
        if (loop_dir.empty() || depth == 1 || depth < 0) {
            loop_adapter.reset();
            loop_depth = 1;
            return;
        }
        auto la = std::make_unique<LoopAdapter>();
        if (!la->load(loop_dir, depth)) {
            throw std::runtime_error("OptcEngine::load_loop_adapter: " + la->last_error());
        }
        loop_depth = std::max(1, la->num_passes());
        loop_adapter = std::move(la);
    }

    int loop_core_gdn_count() const noexcept {
        if (!loop_enabled()) return 0;
        const auto& cfg = loop_adapter->config();
        const int c0 = std::max(0, cfg.core_start);
        const int c1 = std::min(rt.shape.n_layers, cfg.core_end);
        int cnt = 0;
        for (int li = c0; li < c1; ++li) {
            if (rt.shape.layer_types[li] == LayerType::GDN) ++cnt;
        }
        return cnt;
    }

    int loop_core_qsa_count() const noexcept {
        if (!loop_enabled()) return 0;
        const auto& cfg = loop_adapter->config();
        const int c0 = std::max(0, cfg.core_start);
        const int c1 = std::min(rt.shape.n_layers, cfg.core_end);
        int cnt = 0;
        for (int li = c0; li < c1; ++li) {
            if (rt.shape.layer_types[li] == LayerType::QSA) ++cnt;
        }
        return cnt;
    }

    int gdn_slot_of(int li, int pass = 0) const noexcept {
        if (pass <= 0) return gdn_base_slot[static_cast<size_t>(li)];
        return base_n_gdn + (pass - 1) * core_n_gdn + core_gdn_rank[static_cast<size_t>(li)];
    }

    int qsa_slot_of(int li, int pass = 0) const noexcept {
        if (pass <= 0) return qsa_base_slot[static_cast<size_t>(li)];
        return base_n_qsa + (pass - 1) * core_n_qsa + core_qsa_rank[static_cast<size_t>(li)];
    }

    // Persistent recurrent + paged KV + QSA Indexer + PLE states
    float* gdn_S_all = nullptr;                  // contiguous [n_gdn, Hv, 128, 128]
    float* dGdnSpecSMid  = nullptr;              // [Hv, 128, 128] (2.0 MiB shared across all 30 GDN layers: ping-pong A for T=17..64!)
    float* dGdnSpecSMid2 = nullptr;              // [Hv, 128, 128] (2.0 MiB shared across all 30 GDN layers: ping-pong B for T=33..64!)
    __nv_bfloat16* gdn_conv_all = nullptr;       // contiguous [n_gdn, C_qkv, 3]
    std::vector<float*> gdn_S;                   // per GDN layer views into gdn_S_all
    std::vector<__nv_bfloat16*> gdn_conv;        // per GDN layer views into gdn_conv_all
    // Host rollback backup (reclaims 61.4 MiB 35B / 110.5 MiB 125B VRAM; Zero-Replay never uses it!)
    std::vector<float> gdn_S_bak_host;
    std::vector<__nv_bfloat16> gdn_conv_bak_host;
    std::vector<__nv_bfloat16> ple_conv_bak_host;
    // Zero-Replay speculative verify per-layer trace buffers (~13.9 MB total at spec_T_cap=16!)
    int spec_T_cap = 16;
    __nv_bfloat16* spec_gdn_K_all       = nullptr; // [n_gdn, spec_T_cap, C_k]
    __nv_bfloat16* spec_gdn_V_all       = nullptr; // [n_gdn, spec_T_cap, C_v]
    float*         spec_gdn_dec_all     = nullptr; // [n_gdn, spec_T_cap, Hv]
    float*         spec_gdn_beta_all    = nullptr; // [n_gdn, spec_T_cap, Hv]
    __nv_bfloat16* spec_gdn_conv_in_all = nullptr; // [n_gdn, spec_T_cap, C_qkv]
    // Multi-Branch QSA commit buffers (~0.39 MiB total at spec_T_cap=16 for 10 QSA layers!)
    __nv_bfloat16* spec_qsa_kv_in_all     = nullptr; // [n_qsa, spec_T_cap, 2 * C_kv]
    float*         spec_qsa_idx_K_raw_all = nullptr; // [n_qsa, spec_T_cap, D_idx]
    // Wave 2B/2D/7A Tree-32 device metadata + transient QSA KV buffers
    struct TreeDeviceMeta {
        uint32_t ancestor_mask[kTreeVerifyMaxNodes];
        int32_t  parent[kTreeVerifyMaxNodes];
        int32_t  depth[kTreeVerifyMaxNodes];
        int32_t  gdn_conv_tap[kTreeVerifyMaxNodes * 3];
        int32_t  ple_conv_tap[kTreeVerifyMaxNodes * 3];
        int32_t  committed_pos[kTreeVerifyMaxNodes];
        int32_t  base_pos;
        int32_t  _pad[3];
        int32_t  tidar_idx_pos[32];
    };
    struct TreeCommitIo {
        int32_t win[kTreeVerifyMaxNodes];
        int32_t commit_pos[kTreeVerifyMaxNodes];
    };
    TreeDeviceMeta* dTreeMeta       = nullptr;
    uint32_t* dTreeAncestorMask     = nullptr; // [32]
    int32_t*  dTreeParent           = nullptr; // [16]
    int32_t*  dTreeDepth            = nullptr; // [16]
    int32_t*  dTreeGdnConvTap       = nullptr; // [16 * 3]
    int32_t*  dTreePleConvTap       = nullptr; // [16 * 3]
    int32_t*  dTreeCommittedPos     = nullptr; // [16] (= max(0, base_pos - 1) for QSA indexer)
    int32_t*  dTreeBasePos          = nullptr; // [1]  (= base_pos for CUDA-Graphed QSA tree/TiDAR decode!)
    int32_t*  dTidarIdxPos          = nullptr; // [32] (prefix pos_ids + mask committed_last for TiDAR indexer!)
    TreeCommitIo* dTreeCommitIo     = nullptr;
    int32_t*  dTreeWinNodes         = nullptr; // [16]
    int32_t*  dTreeWinNodesTap      = nullptr; // [16]
    int32_t*  dTreeCommitPos        = nullptr; // [16]
    __nv_bfloat16* dQsaTreeK_all    = nullptr; // [n_qsa, 16, Hkv, D_qsa] (160 KiB on 35B)
    __nv_bfloat16* dQsaTreeV_all    = nullptr; // [n_qsa, 16, Hkv, D_qsa] (160 KiB on 35B)
    std::vector<__nv_bfloat16*> dQsaTreeK;
    std::vector<__nv_bfloat16*> dQsaTreeV;
    // Fixed-Origin No-Straddle CK=16 open-chunk buffers (~6.02 MB total for 30 GDN layers!)
    __nv_bfloat16* fo_gdn_K_all         = nullptr; // [n_gdn, 16, C_k]
    __nv_bfloat16* fo_gdn_V_all         = nullptr; // [n_gdn, 16, C_v]
    float*         fo_gdn_dec_all       = nullptr; // [n_gdn, 16, Hv]
    float*         fo_gdn_beta_all      = nullptr; // [n_gdn, 16, Hv]
    std::vector<__nv_bfloat16*> qsa_K_pages;     // per QSA layer: [max_pages, Hkv, 512, D_qsa]
    std::vector<__nv_bfloat16*> qsa_V_pages;     // per QSA layer: [max_pages, Hkv, 512, D_qsa]
    std::vector<uint8_t*> qsa_KV_k8v8;           // per QSA layer: [max_pages, Hkv, 128, 2048] persistent scaled K8V8 blocks
    std::vector<uint8_t*> qsa_KV_k4v4;           // per QSA layer: [max_pages, Hkv, 128, 1024] persistent H256-rotated K4V4 blocks
    std::vector<float*>   qsa_KV_sc;             // per QSA layer: [max_pages, Hkv, 128, 8] FP32 K_sc[4], V_sc[4]
    // Wave M6 Lever #4: CUDA VMM Lazy KV Backing (`OPTC_VMM_KV=1` default; `=0` reverts cleanly to static arena)
    bool vmm_kv_enabled_      = true;
    bool vmm_kv_active_       = false;
    int  vmm_committed_pages_ = 0;
    std::vector<VmmLazyKvArena> vmm_qsa_k_bf16_;
    std::vector<VmmLazyKvArena> vmm_qsa_v_bf16_;
    std::vector<VmmLazyKvArena> vmm_qsa_kv_;     // K4V4 or K8V8 per QSA layer
    std::vector<VmmLazyKvArena> vmm_qsa_sc_;     // FP32 scales per QSA layer
    // Wave M6 Lever #5: Persistent NVMe Disk KV Cache (`--kv-cache-dir`)
    std::unique_ptr<DiskKvCache> disk_kv_cache_;
    std::string                  disk_model_fp_;
    std::string                  disk_kv_mode_;
    mutable std::mutex           disk_kv_mu_;
    // Wave Z5: Rolling FP16 KV Tail (allocated ONLY when k4v4_only_kv == true -> 0 B / 0% K8V8 impact!)
    int                   qsa_k4v4_tail_pages    = 0;
    __half*               qsa_K_tail_all         = nullptr; // [n_qsa, tail_pages, Hkv, 512, D]
    __half*               qsa_V_tail_all         = nullptr; // [n_qsa, tail_pages, Hkv, 512, D]
    int32_t*              qsa_tail_page_ids_all  = nullptr; // [n_qsa, kMaxTailPages]
    std::vector<__half*>  qsa_K_tail;
    std::vector<__half*>  qsa_V_tail;
    std::vector<int32_t*> qsa_tail_page_ids;
    std::vector<__half>   qsa_K_tail_bak_host;
    std::vector<__half>   qsa_V_tail_bak_host;
    std::vector<int32_t>  qsa_tail_ids_bak_host;
    inline kernels::qsa_k4v4::RollingTailView<__half> qsa_k4v4_tail_view(int qi) const noexcept {
        kernels::qsa_k4v4::RollingTailView<__half> v{};
        if (qsa_k4v4_tail_pages > 0 && qi >= 0 && static_cast<size_t>(qi) < qsa_K_tail.size()) {
            v.K_tail        = qsa_K_tail[static_cast<size_t>(qi)];
            v.V_tail        = qsa_V_tail[static_cast<size_t>(qi)];
            v.tail_page_ids = qsa_tail_page_ids[static_cast<size_t>(qi)];
            v.tail_pages    = qsa_k4v4_tail_pages;
        }
        return v;
    }
    std::vector<float*> qsa_idx_K_raw;           // per QSA layer: [max_seq, D_idx]
    std::vector<int32_t*> qsa_idx_K_i8;          // per QSA layer: [max_blocks, D_idx/4]
    std::vector<float*> qsa_idx_K_sc;            // per QSA layer: [max_blocks]
    kernels::QsaIdxRepackSlotDesc* d_qsa_repack_descs = nullptr; // [n_qsa_repack_descs] in rt.arena (Wave R1)
    int n_qsa_repack_descs = 0;
    // Wave Z2b: DEFECT-K_idx V5 Uniform-4b 32-block SoA (`2.000 BPE`, `32 B/blk`, `0B sh_cb`)
    std::vector<uint8_t*> qsa_idx_K_defect;      // per QSA layer: defect_kidx_buf_bytes(max_idx_blocks)
    std::vector<kernels::DefectKidxLayerDesc> qsa_defect_descs;
    __half2*  d_defect_cb_enc_f16    = nullptr;
    __half2*  d_defect_cb_rope_s_f16 = nullptr;
    uint16_t* d_defect_cb_nope_i8x2  = nullptr;
    kernels::DefectKidxRepackSlotDesc* d_qsa_defect_repack_descs = nullptr;
    int n_qsa_defect_repack_descs = 0;
    std::string defect_kidx_codebook_path_;
    bool use_defect_kidx_z2 = false;
    void set_defect_kidx_codebook(const std::string& path) { defect_kidx_codebook_path_ = path; }
    // Option 3A: 2-Stage GPU LSA Ward-16 QSA Indexer tables (~30 MiB @ 1M ctx across 10 QSA layers!)
    std::vector<int32_t*> qsa_lsa_cent_i8;       // per QSA layer: [max_lsa_clusters, 32]
    std::vector<float*>   qsa_lsa_cent_sc;       // per QSA layer: [max_lsa_clusters]
    std::vector<int32_t*> qsa_lsa_members;       // per QSA layer: [max_lsa_clusters, 16]
    int32_t* dLsaSelBkt = nullptr;               // [idx_scores_max_T, 1024]
    float*   dLsaCandScores = nullptr;           // [idx_scores_max_T, 1024*16 + 512]
    int32_t* dLsaCandIds = nullptr;              // [idx_scores_max_T, 1024*16 + 512]
    int32_t* dLsaNClusteredBlks = nullptr;       // [1] device scalar for CUDA-Graph safe tail boundary
    int32_t* dLsaNClusters = nullptr;            // [1]
    int max_lsa_clusters = 0;
    int lsa_clustered_blks = 0;
    int lsa_n_clusters = 0;
    // Option 3B: VRAM Hot-LRU + Host-RAM Cold-KV Store (80-160 MiB VRAM @ 1M ctx!)
    std::unique_ptr<ColdKvStore> cold_kv;
    int vram_kv_pages = 0;
    __nv_bfloat16* dPleConvState = nullptr;      // [4H, 12] rolling dilated conv1d history
    int32_t* d_page_table = nullptr;
    int max_pages = 0;
    int max_seq_cap = 4096;
    int max_idx_blocks = 1024;
    int idx_raw_ring_cap = 32;
    int idx_raw_ring_mask = 31;
    int max_batch_cap = 12;
    int cur_pos = 0;

    // Dual streams + activation buffers (zero aliasing!)
    cudaStream_t st_main = nullptr;
    cudaStream_t st_aux  = nullptr;
    cudaEvent_t  ev_fork = nullptr;
    cudaEvent_t  ev_join = nullptr;
    // Wave Y4a: Double-buffered GDN Stage 1(s+1) || Stage 2(s) pipeline events (CUDA-Graph safe)
    cudaEvent_t  ev_gdn_s1_done[2]   = {nullptr, nullptr};
    cudaEvent_t  ev_gdn_slot_free[2] = {nullptr, nullptr};

    // Wave E1: Dedicated non-blocking stream + events for COMMIT || DRAFT overlap
    cudaStream_t st_commit      = nullptr;
    cudaStream_t st_if_cap      = nullptr; // Wave Z5: helper stream for populating QSA DSA `cudaGraphCondTypeIf` bodies
    cudaEvent_t  ev_commit_fork = nullptr;
    cudaEvent_t  ev_commit_done = nullptr;
    bool         commit_pending = false;
    // Wave Z5: Optional external mapped PLE wait pointers for `dmtp_spec_while_graph` (`chain_slot == -2`)
    const uint64_t* ext_ple_ready_seq_mapped_ = nullptr;
    const uint64_t* ext_ple_target_seq_       = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    struct PendingQsaIdxIfCapture {
        int qi = 0;
        int li = 0;
        cudaGraph_t body_graph = nullptr;
        bool use_fp16_qsa = false;
        int eff_idx_group = 1;
        int nb_use = 0;
        int idx_chunk_T = 0;
        int t_idx_start = 0;
        int T = 0;
        int B_budget = 0;
        bool need_sorted_topk = false;
    };
#endif

    // Wave Z1c (`OPTC_SHORT_TTFT_Z1`): Dedicated non-blocking D2H stream + pinned QSA staging +
    // persistent background CPU worker for L2 host LRU `PrefixSnapshot` archiving (zero TTFT host stall!).
    cudaStream_t st_prefix_d2h       = nullptr;
    cudaEvent_t  ev_prefix_src_ready = nullptr;
    cudaEvent_t  ev_prefix_d2h_done  = nullptr;
    std::atomic<bool> prefix_d2h_gpu_pending_{false};
    std::atomic<bool> prefix_d2h_host_pending_{false};
    std::mutex   prefix_d2h_sync_mu_;
    uint8_t*     qsa_snap_pinned_     = nullptr;
    size_t       qsa_snap_pinned_cap_ = 0;
    bool         token_counts_dirty_  = true;
    // Wave Z1c debug fence-proof knobs (`OPTC_Z1C_DEBUG_D2H_DELAY_MS`, `OPTC_Z1C_DEBUG_VERIFY`)
    int          z1c_debug_d2h_delay_ms = 0;
    bool         z1c_debug_verify       = false;
    std::atomic<uint64_t> z1c_debug_verify_mismatches_{0};

    static void CUDART_CB z1c_debug_sleep_cb_(void* user_data) {
        const int ms = static_cast<int>(reinterpret_cast<intptr_t>(user_data));
        if (ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        }
    }

    struct PrefixArchiveJob {
        uint64_t key = 0;
        int kv_len = 0;
        bool commit_l2 = false;
        bool debug_verify = false;
        std::vector<int32_t> token_ids;
        int32_t last_argmax = 0;
        bool has_last_logits = false;
        bool has_last_taps = false;
        bool has_fo_gdn = false;
        bool has_ple_conv = false;
        bool has_router_ema = false;
        bool has_idx_boundary = false;
        bool has_qsa_k4v4_tail = false;
        bool is_idx_defect = false;
        int idx_raw_row0 = 0;
        int idx_raw_rows = 0;
        PleNgramHistory ple_history{};

        // Read-only pointers into `inplace_prefix_.pinned_slab` (live until worker finishes!)
        const uint8_t* slab = nullptr;
        size_t off_gdn_s = 0,       bytes_gdn_s = 0;
        size_t off_gdn_conv = 0,    bytes_gdn_conv = 0;
        size_t off_fo_k = 0,        bytes_fo_k = 0;
        size_t off_fo_v = 0,        bytes_fo_v = 0;
        size_t off_fo_dec = 0,      bytes_fo_dec = 0;
        size_t off_fo_beta = 0,     bytes_fo_beta = 0;
        size_t off_ple_conv = 0,    bytes_ple_conv = 0;
        size_t off_router_ema = 0,  bytes_router_ema = 0;
        size_t off_last_logits = 0, bytes_last_logits = 0;
        size_t off_last_taps = 0,   bytes_last_taps = 0;
        size_t off_idx_raw = 0,     bytes_idx_raw_total = 0;
        size_t off_idx_i8_ck = 0,   bytes_idx_i8_ck_total = 0;
        size_t off_idx_sc_ck = 0,   bytes_idx_sc_ck_total = 0;
        size_t off_qsa_k_tail = 0,  bytes_qsa_k_tail = 0;
        size_t off_qsa_v_tail = 0,  bytes_qsa_v_tail = 0;
        size_t off_qsa_tail_ids = 0, bytes_qsa_tail_ids = 0;

        // Read-only pointers into `qsa_snap_pinned_` (live until worker finishes!)
        const uint8_t* qsa_slab = nullptr;
        int qsa_kv_kind = 0; // 0=none, 1=bf16(k+v), 2=k4v4(k4+sc), 3=k8v8(k8+sc)
        size_t off_qsa_a = 0,  bytes_qsa_a = 0;
        size_t off_qsa_b = 0,  bytes_qsa_b = 0;
        size_t off_idx_i8 = 0, bytes_idx_i8 = 0;
        size_t off_idx_sc = 0, bytes_idx_sc = 0;

        // Debug ground-truth reference buffers (populated ONLY when `OPTC_Z1C_DEBUG_VERIFY=1`)
        std::vector<uint8_t> debug_ref_slab;
        std::vector<uint8_t> debug_ref_qsa;
        // Pre-evicted / recycled snapshot slot popped synchronously in `finalize_prefix_checkpoint_z1`
        std::shared_ptr<PrefixSnapshot> reuse_snap;
    };

    struct PrefixArchiveState {
        std::mutex              mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::thread             worker;
        int                     device_id  = 0;
        bool                    ready      = false;
        bool                    stop       = false;
        bool                    active     = false;
        uint64_t                active_key = 0;
        PrefixArchiveJob        job{};
    } prefix_archive_;

    PrefixArchiveJob pending_z1_job_{};
    bool             pending_z1_want_l2_     = false;
    bool             pending_z1_active_      = false;
    int              pending_z1_dbg_tap_T_   = 1;
    size_t           pending_z1_dbg_slab_b_  = 0;
    size_t           pending_z1_dbg_qsa_b_   = 0;
    size_t           pending_z1_dbg_qsa_ap_  = 0;
    size_t           pending_z1_dbg_qsa_bp_  = 0;
    size_t           pending_z1_dbg_i8_lp_   = 0;
    size_t           pending_z1_dbg_sc_lp_   = 0;

    void wait_pending_prefix_d2h_on(cudaStream_t target_st = nullptr) {
        if (!prefix_d2h_gpu_pending_.load(std::memory_order_acquire)) return;
        OPTC_CK(cudaStreamWaitEvent(target_st ? target_st : st_main, ev_prefix_d2h_done, 0));
        prefix_d2h_gpu_pending_.store(false, std::memory_order_release);
    }

    void wait_prefix_d2h_host() {
        if (!prefix_d2h_host_pending_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(prefix_d2h_sync_mu_);
        if (!prefix_d2h_host_pending_.load(std::memory_order_relaxed)) return;
        OPTC_CK(cudaEventSynchronize(ev_prefix_d2h_done));
        prefix_d2h_host_pending_.store(false, std::memory_order_release);
        prefix_d2h_gpu_pending_.store(false, std::memory_order_release);
    }

    void wait_prefix_d2h_host_nothrow() noexcept {
        if (!prefix_d2h_host_pending_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(prefix_d2h_sync_mu_);
        if (!prefix_d2h_host_pending_.load(std::memory_order_relaxed)) return;
        if (ev_prefix_d2h_done) cudaEventSynchronize(ev_prefix_d2h_done);
        prefix_d2h_host_pending_.store(false, std::memory_order_release);
        prefix_d2h_gpu_pending_.store(false, std::memory_order_release);
    }

    void wait_pending_commit_on(cudaStream_t target_st = nullptr) {
        cudaStream_t st = target_st ? target_st : st_main;
        if (commit_pending) {
            OPTC_CK(cudaStreamWaitEvent(st, ev_commit_done, 0));
            commit_pending = false;
        }
        wait_pending_prefix_d2h_on(st);
    }

    // Wave Z3a: Record commit fork event immediately after tap/dX copy so critical-path `draft_graph`
    // can launch BEFORE `commit_spec_state_prefix/tree` enqueues its 4-5 kernels on `st_commit`.
    void record_commit_fork_on(cudaStream_t src_st = nullptr) {
        cudaStream_t st = src_st ? src_st : st_main;
        wait_pending_commit_on(st);
        OPTC_CK(cudaEventRecord(ev_commit_fork, st));
    }

    __nv_bfloat16 *dX = nullptr, *dY = nullptr, *dY_in = nullptr, *dY_sh = nullptr;
    __nv_bfloat16 *dHcNorm = nullptr, *dHcDown = nullptr, *dHcGate = nullptr;
    void          *dHcNvfp4PrefillWs = nullptr; // Aliases Pool A dHcNorm (0 extra VRAM on 35B!) for T>64 WT-5A2 NVFP4 HC
    __nv_bfloat16 *dPleIn = nullptr, *dPleKey = nullptr, *dPleQ = nullptr, *dPleVal = nullptr, *dPleGV = nullptr, *dPleGVN = nullptr;
    __nv_bfloat16 *dPleGVN_spec = nullptr; // [spec_T_cap, 4H] non-aliased for spec_read_only commit!
    uint8_t *dPleRaw = nullptr;
    uint8_t *h_ple_raw_pinned = nullptr;
    uint8_t *h_io_packed_alt = nullptr;           // Wave 8B P2: 2nd pinned I/O slab for double-buffered async prefill
    uint8_t *h_ple_raw_pinned_buf[2] = {nullptr, nullptr};
    cudaStream_t st_ple_h2d = nullptr;            // Wave P1: dedicated non-blocking H2D stream for async prefill PLE
    cudaEvent_t ev_ple_done[2] = {nullptr, nullptr}; // Wave 8B/P1: recorded after PLE H2D copy per pinned slot
    cudaEvent_t ev_io_done[2]  = {nullptr, nullptr}; // Wave P1: recorded on st_main after dTokIn/dPosIds H2D per slot
    cudaEvent_t ev_ple_consumed  = nullptr;       // Wave P1: recorded on st_main right after Layer-1 ple_dequant
    cudaEvent_t ev_ple_h2d_ready = nullptr;       // Wave P1: recorded on st_ple_h2d right after dPleRaw H2D
    bool     prefill_io_pending[2] = {false, false};
    bool     prefill_ple_h2d_pending[2] = {false, false};
    bool     prefill_ple_consumed_pending = false;
    bool     prefill_ple_io_dirty_ = false;
    int      prefill_io_slot = 0;

    // Wave P1: Persistent background CPU DF11 PLE prefetch worker (zero per-chunk thread spawn, zero VRAM cache mutation!)
    struct PrefillPlePrefetchState {
        std::mutex              mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::thread             worker;
        int                     device_id = 0;
        bool                    stop      = false;
        bool                    active    = false;
        bool                    ready     = false;
        int                     slot      = 0;
        int                     T         = 0;
        PleNgramHistory         history{};
        std::vector<int32_t>    tokens;
        uint8_t*                dst       = nullptr;
        cudaEvent_t             wait_ev   = nullptr;
        std::exception_ptr      ex        = nullptr;
    } ple_prefetch_;

    struct PendingPrefillPleUpload {
        bool            active      = false;
        int             slot        = 0;
        int             T           = 0;
        const int32_t*  next_tokens = nullptr;
        int             next_T      = 0;
        PleNgramHistory next_hist{};
    } pending_prefill_ple_upload_{};
    struct LookaheadPrefillPleRequest {
        bool            pending     = false;
        int             target_slot = 0;
        const int32_t*  tokens      = nullptr;
        int             T           = 0;
        PleNgramHistory hist{};
    } lookahead_prefill_ple_{};
    PleHashParams ple_meta_params{};
    std::unique_ptr<HostPleStore> host_ple;
    PleNgramHistory ple_history{};
    PleNgramHistory ple_history_bak{};
    // Item #5: Fixed device + pinned-host VRAM Zipf PLE cache plan buffers (100% CUDA-Graph safe!)
    int      ple_vram_cache_cap_T = 0;
    int32_t* d_ple_slot_idx       = nullptr; // [16 * ple_vram_cache_cap_T]
    int32_t* d_ple_promote_slot   = nullptr; // [16 * ple_vram_cache_cap_T]
    uint8_t* d_ple_miss_fp8       = nullptr; // [16 * ple_vram_cache_cap_T * 128]
    int32_t* h_ple_slot_idx       = nullptr; // pinned host [16 * ple_vram_cache_cap_T]
    int32_t* h_ple_promote_slot   = nullptr; // pinned host [16 * ple_vram_cache_cap_T]
    uint8_t* h_ple_miss_fp8       = nullptr; // pinned host [16 * ple_vram_cache_cap_T * 128]
    // Item #6A: Zero-Loss Speculative Anchor PLE Pre-Gather (overlapped with GPU COMMIT || DRAFT)
    bool            use_ple_anchor_prefetch     = true; // OPTC_PLE_ANCHOR_PREFETCH (default 1; 0 for CTL-CAND-CTL A/B)
    bool            use_commit_batched_r1       = true; // OPTC_COMMIT_BATCHED_R1 (default 1: 1-launch QSA repack + Compute-Engine tap compact)
    bool            prefetched_anchor_valid     = false;
    int32_t         prefetched_anchor_tok       = -1;
    PleNgramHistory prefetched_anchor_hist{};
    uint16_t        prefetched_anchor_miss_mask = 0;
    alignas(64) std::array<uint8_t, kPleEmbedDim> prefetched_anchor_raw{};
    __nv_bfloat16 *dIdxQK = nullptr;
    int32_t *dIdxQi8 = nullptr, *dSparseBlocks = nullptr;
    float *dIdxQsc = nullptr, *dIdxScores = nullptr;
    static constexpr int kIdxScoreChunkT = 64;
    int idx_scores_max_T = 64;
    kernels::QsaTopkSplitKWorkspace idx_topk_ws{};
    __nv_bfloat16 *dTmp = nullptr, *dTmp2 = nullptr, *dQsaBuf = nullptr;
    __nv_bfloat16 *dTmp_s = nullptr, *dSw_s = nullptr, *dXrot_s = nullptr, *dAttnRot = nullptr;
    __nv_bfloat16 *dTapBuf = nullptr;            // [5, tap_buf_cap, H] lazy DMTP taps (allocated only when drafter attached!)
    int tap_buf_cap = 0;
    int last_tap_T = 1;
    std::array<int, 5> tap_layers = {7, 15, 23, 31, 39};
    bool tap_mode_attn_gr = false;               // false=v1 hc4 mean at layer exit; true=v2 target attn_gr readout at layer tap_layers[tp]+1 entry
    bool tap_capture_all_prefill = false;        // true=v2 Rolling-KV / DMTP captures all T<=tap_buf_cap prefill tokens into dTapBuf!
    int  tap_capture_tail_n = 0;                 // >0: capture ONLY the final `min(T, min(tap_capture_tail_n, tap_buf_cap))` rows into dTapBuf!
    bool tap_config_explicit_ = false;           // true when configure_taps() called before load_optc()
    bool tap_eager_alloc_ = false;               // allocate dTapBuf automatically at end of load_optc()
    int  tap_requested_cap_ = 0;                 // requested tap_buf_cap (0 -> max(spec_T_cap, max_batch_cap))
    // Wave Y3 (Goal 1a): Optional read-only speculative tail-draft precompute hook forked onto `st_aux`
    // right after Layer-39 tap capture and joined right after `enqueue_lm_head_and_sample` inside verify graphs.
    // Contract: 100% read-only wrt engine state/KV/dTapBuf/dX/dY and 100% CUDA-Graph capturable (no internal stream forks!).
    std::function<void(const __nv_bfloat16*, const __nv_bfloat16*, int, cudaStream_t)> tail_draft_hook;
    int  tail_draft_hook_max_T = 0;              // >0 caps which T buckets fork `tail_draft_hook` (0 = any T <= tap_buf_cap)
    void* gdn_tc_ws = nullptr;                   // Tensor-Core chunk-parallel GDN prefill workspace
    int gdn_tc_max_T = 0;
    int gdn_tc_ws_max_T = 0;                     // Right-sized GDN v2 workspace token cap (default T_sub=2048)
    int gdn_tc_ws_slots = 1;                     // Wave Y4a: 2 when double-buffered S1||S2 overlap enabled, else 1
    size_t gdn_tc_ws_slot_bytes = 0;             // 256B-aligned per-slot workspace stride in bytes
    size_t gdn_qkv_slot_elems = 0;               // Per-slot Q/K/V element stride inside dQsaBuf
    float *dInjZero = nullptr, *dHcInj = nullptr, *dHcInj_alt = nullptr, *dDec = nullptr, *dBeta = nullptr;
    uint32_t *dHcSplitkDone = nullptr; // [32] non-aliased self-resetting per-bx finish counter for fused HC split-K epilogue!
    uint32_t *dSplitKDone_main = nullptr; // [256] self-resetting Wave 2A split-K turnstile counters (st_main)
    uint32_t *dSplitKDone_aux  = nullptr; // [256] self-resetting Wave 2A split-K turnstile counters (st_aux)
    uint32_t *dGdnVblkDone     = nullptr; // [64]  self-resetting Wave 2B T=1 128-CTA GDN turnstile counters
    uint32_t *dHcPrefillDone   = nullptr; // [(alloc_T+63)/64 + 16] self-resetting Wave 2B prefill hc_down turnstile counters
    float *dDenseSplitK_main = nullptr;
    float *dDenseSplitK_aux  = nullptr;
    float    *dStreamKDenseFixup    = nullptr; // [2*510*16*16] 1.00 MiB lock-free Stream-K dense boundary fixup buffer
    uint32_t *dStreamKDenseCounters = nullptr; // [2048] self-resetting Stream-K dense arrival counters
    uint32_t *dMoEWorkCtr           = nullptr; // [4] self-resetting 170-SM persistent MoE work-stealing counters
    float *dPm = nullptr, *dPl = nullptr, *dPo = nullptr;
    int32_t *dTokIn = nullptr, *dPosIds = nullptr;
    int32_t *dTokIn_dec = nullptr, *dPosIds_dec = nullptr;
    int32_t *dTokIn_pre = nullptr, *dPosIds_pre = nullptr;
    int32_t *dTokenCounts = nullptr;                // [V] generated token counts for additive presence/frequency penalties (0.95 MiB 35B)
    int32_t *dPenaltyTmp = nullptr;                 // [32] temp device buffer for increment_token_counts_kernel
    kernels::SampleParamsDevice *dSampleParams = nullptr; // [1] device-side dynamic sampling params (100% graphed!)

    // Pinned host staging for decode/spec-verify I/O (eliminates WDDM pageable-memory sync stalls!)
    struct HostIoPinned {
        int32_t tok[64];
        int32_t pos[64];
        int32_t out[64];
        int32_t pen[64];
        kernels::SampleParamsDevice sp;
        TreeDeviceMeta tree_meta;
        TreeCommitIo tree_commit;
        int32_t tree_win_tap[kTreeVerifyMaxNodes];
    };
    HostIoPinned* h_io_pinned = nullptr;
    // Wave 3A [P5]: Zero-copy mapped out_tokens + contiguous packed H2D I/O slab!
    int32_t* h_out_mapped = nullptr;
    int32_t* d_out_mapped = nullptr;
    bool     last_out_was_mapped = false;
    // Wave Z4s (W-3 / W-4): Zero-copy mapped PLE ready seq + hybrid sleep-then-spin timer state
    uint64_t* h_ple_ready_seq = nullptr;
    uint64_t* d_ple_ready_seq_mapped = nullptr;
    uint64_t* dPleTargetSeq = nullptr;
    size_t    io_off_ple_seq = 0;
    uint64_t  ple_ready_seq_counter_ = 0;
    uint64_t  z4s_ple_wait_max_cycles_ = 600000000ULL;
    bool      last_captured_l0_overlap_ple = false;
#ifdef _WIN32
    HANDLE    z4s_wait_timer_ = nullptr;
#endif
    double    z4s_ema_t1_us_ = 2100.0;
    double    z4s_ema_spec_us_[65] = {};
    int       z4s_hybrid_spin_margin_us_ = 15000;
    uint64_t  z4s_hybrid_step_count_ = 0;
    // Wave Z4b (W-1v2): Single-Launch `cudaGraphCondTypeWhile` Self-Chained Decode Graph state
    static constexpr int kChainWhileRingCap = 256;
    struct alignas(64) ChainIoMapped {
        alignas(64) uint64_t ple_ready_seq;
        alignas(64) int32_t  host_cancel;
        alignas(64) int32_t  out_ring[kChainWhileRingCap];
    };
    ChainIoMapped*               h_chain_io_mapped = nullptr;
    ChainIoMapped*               d_chain_io_mapped = nullptr;
    kernels::ChainControlDevice* d_chain_ctrl      = nullptr;
    cudaGraphExec_t              decode_graph_while = nullptr;
    bool                         decode_graph_chain_ready = false;
    bool                         decode_graph_chain_uses_ple_wait = false;
    int                          z4b_chain_chunk_steps_ = 128; // ~280 ms << 2s Windows WDDM TDR!
    // Wave G2b: Zero-copy mapped TargetTopKDist[64] for Single-Sync t>0 Speculative Verify!
    kernels::TargetTopKDist* h_topk_dist_mapped = nullptr;
    kernels::TargetTopKDist* d_topk_dist_mapped = nullptr;
    kernels::TargetTopKDist* d_topk_dist_fallback = nullptr;
    std::vector<kernels::TargetTopKDist> h_topk_dist_fallback;
    uint8_t* h_io_packed = nullptr;
    uint8_t* d_io_packed = nullptr;
    uint8_t* d_io_packed_mapped = nullptr; // Wave Z3a: zero-copy mapped alias of `h_io_packed` (eliminates pre-verify H2D DMA!)
    size_t   last_captured_mapped_in_bytes = 0;
    size_t   io_off_tm = 0;
    size_t   io_off_sp = 0;
    size_t   io_off_tok = 0;
    size_t   io_off_pos = 0;
    size_t   io_off_ple = 0;
    size_t   io_off_tok_pre = 0;
    size_t   io_off_pos_pre = 0;
    size_t   io_packed_total = 0;
    bool     kv_ever_zeroed_ = false;
    int      kv_high_water_pos_ = 0;

    inline bool vmm_kv_active() const noexcept { return vmm_kv_active_; }

    size_t vmm_kv_committed_bytes() const noexcept {
        size_t total = 0;
        for (const auto& a : vmm_qsa_k_bf16_) total += a.committed_bytes();
        for (const auto& a : vmm_qsa_v_bf16_) total += a.committed_bytes();
        for (const auto& a : vmm_qsa_kv_)     total += a.committed_bytes();
        for (const auto& a : vmm_qsa_sc_)     total += a.committed_bytes();
        return total;
    }

    size_t vmm_kv_reserved_bytes() const noexcept {
        size_t total = 0;
        for (const auto& a : vmm_qsa_k_bf16_) total += a.reserved_bytes();
        for (const auto& a : vmm_qsa_v_bf16_) total += a.reserved_bytes();
        for (const auto& a : vmm_qsa_kv_)     total += a.reserved_bytes();
        for (const auto& a : vmm_qsa_sc_)     total += a.reserved_bytes();
        return total;
    }

    bool ensure_vmm_kv_committed(int seq_len, cudaStream_t zero_stream = nullptr) noexcept {
        if (!vmm_kv_active_) return true;
        const int cap_pages = (vram_kv_pages > 0) ? vram_kv_pages : max_pages;
        if (cap_pages <= 0) return true;
        const int need_pages = std::min(cap_pages, std::max(1, (seq_len + 511) / 512));
        if (need_pages <= vmm_committed_pages_) return true;

        const auto& s = rt.shape;
        cudaStream_t zst = zero_stream ? zero_stream : st_main;
        auto commit_vec = [&](std::vector<VmmLazyKvArena>& vec, size_t bytes_per_page) noexcept -> bool {
            if (vec.empty() || bytes_per_page == 0) return true;
            const size_t need_bytes = static_cast<size_t>(need_pages) * bytes_per_page;
            for (auto& arena : vec) {
                const size_t old_c = arena.committed_bytes();
                if (need_bytes <= old_c) continue;
                if (!arena.ensure_committed(need_bytes)) {
                    std::fprintf(stderr, "[OptcEngine] VmmLazyKvArena::ensure_committed(%zu) failed: %s\n",
                                 need_bytes, arena.last_error().c_str());
                    std::fflush(stderr);
                    return false;
                }
                const size_t new_c = arena.committed_bytes();
                if (new_c > old_c && arena.data() != nullptr && zst != nullptr) {
                    (void)cudaMemsetAsync(static_cast<uint8_t*>(arena.data()) + old_c, 0, new_c - old_c, zst);
                }
            }
            return true;
        };

        const size_t bf16_bpp = static_cast<size_t>(s.qsa_kv_heads) * 512ULL * s.qsa_head_dim * sizeof(__nv_bfloat16);
        const size_t kv_bpp   = !qsa_KV_k4v4.empty()
            ? (static_cast<size_t>(s.qsa_kv_heads) * 128ULL * 1024ULL)
            : (static_cast<size_t>(s.qsa_kv_heads) * 128ULL * 2048ULL);
        const size_t sc_bpp   = static_cast<size_t>(s.qsa_kv_heads) * 128ULL * 8ULL * sizeof(float);

        if (!commit_vec(vmm_qsa_k_bf16_, bf16_bpp)) return false;
        if (!commit_vec(vmm_qsa_v_bf16_, bf16_bpp)) return false;
        if (!commit_vec(vmm_qsa_kv_,     kv_bpp))   return false;
        if (!commit_vec(vmm_qsa_sc_,     sc_bpp))   return false;

        vmm_committed_pages_ = need_pages;
        return true;
    }

    inline void note_kv_high_water(int end_pos) noexcept {
        if (end_pos > kv_high_water_pos_) kv_high_water_pos_ = end_pos;
        if (vmm_kv_active_ && end_pos > 0) (void)ensure_vmm_kv_committed(end_pos, st_main);
    }

    struct PrefillTokPosGuard {
        OptcEngine* eng = nullptr;
        bool active = false;
        PrefillTokPosGuard(OptcEngine* e, bool enable) noexcept : eng(e), active(enable && e != nullptr && e->dTokIn_pre != nullptr && e->dPosIds_pre != nullptr) {
            if (active) {
                eng->dTokIn  = eng->dTokIn_pre;
                eng->dPosIds = eng->dPosIds_pre;
            }
        }
        ~PrefillTokPosGuard() noexcept {
            if (active && eng != nullptr) {
                eng->dTokIn  = eng->dTokIn_dec;
                eng->dPosIds = eng->dPosIds_dec;
            }
        }
        PrefillTokPosGuard(const PrefillTokPosGuard&) = delete;
        PrefillTokPosGuard& operator=(const PrefillTokPosGuard&) = delete;
    };

    // Canonical Prefix-Invariant mode (#283/#295/#312) & Fixed-Origin No-Straddle CK=16 Ruler & Philox Top-20 Gumbel
    bool     canonical_prefix_invariant = false;
    bool     force_serial_gdn           = false;
    bool     fixed_origin_gdn           = false;
    bool     use_k8v8_decode            = true;  // Bucket B Strike 3: decode directly from resident K8V8 pages when allocated & !canonical
    bool     use_streamk_170sm          = true;  // Tier 1B: packed single-read multi-branch GDN/PLE (0-ULP exact, -0.6ms 2x8 / -2.2ms 4x4)
    bool     use_dense_streamk_170sm    = false; // Parked opt-in (refuted in optc-19: regressed +0.12ms on 1x8 & max_abs=0.37)
    bool     use_moe_persist170         = false; // Parked opt-in (refuted in optc-19: regressed +0.33-0.62ms vs grouped MoE)
    // Wave 1 kernel optimizations (explicit off-switches; gated on live 35B ctl1->cand->ctl2!)
    bool     use_w1_t1_moe              = true;  // W1-A: fast T=1 router + gu_swiglu_t1_v3 + fused down_reduce_shared_hc_t1 (-0.08ms T=1!)
    bool     use_w1_fast_hc             = false; // Parked opt-in (refuted on live 40L 35B: 32-CTA grid regressed +0.15ms T=8 / +0.21ms T=16!)
    bool     use_w1_ple_lmhead          = true;  // W1-D: fused Layer-1 PLE norm_gate_norm + Blackwell T=1 LMHead v2 (-0.008..-0.015ms!)
    bool     use_w1_prefill             = true;  // W1-C: dense-causal multi-query K8V8 FlashAttention for T>=2048
    // Wave 2 kernel optimizations (explicit off-switches; auto-disabled under canonical_prefix_invariant!)
    bool     use_w2_t1_dense            = false; // Parked opt-in (refuted on live 40L 35B: T=1 regressed +0.042ms wall / +0.036ms GPU vs 1row/v3!)
    bool     use_w2_turnstile_sk        = true;  // W2-A: T=2..16 in-kernel self-resetting turnstile split-K (-50 launches/step, -0.051ms T=8!)
    bool     use_w2_shared_swiglu       = true;  // W2-A: fused shared expert SwiGLU + WHT-64 (-40 launches/step, -0.039ms T=1 / -0.035ms T=16!)
    bool     use_w2_t1_gdn              = true;  // W2-B: 1-launch 128-CTA T=1 GDN turnstile (-0.208ms T=1 wall / -0.117ms GPU!)
    bool     use_w2_prefill             = true;  // W2-A/B/D: QSA skip-Q8, GDN v2 direct Q8, hc_down turnstile, mixed pp4096, dynamic active_idx_blocks
    // Wave 3A zero-retrain instant-win optimizations (explicit off-switches; auto-disabled under canonical_prefix_invariant!)
    bool     use_mapped_d2h             = true;  // W3A-P5: zero-copy mapped host out_tokens (eliminates separate D2H cudaMemcpyAsync)
    bool     use_packed_h2d             = true;  // W3A-P5: single contiguous pinned H2D for tok+pos+sp+tree_meta+ple_raw
    bool     use_1term_moe_prefill      = true;  // W3A-P1: 1-Term mxf4nvf4 MoE prefill (-3.4..-4.1 ms/4K, KL=0.0014, 8/8 top-1)
    int      prefill_idx_budget         = 1024;  // W3A-P3: QSA prefill sparse budget in tokens (1024=256 blks; 0=use full s.idx_budget)
    // Wave 3C zero-retrain instant-win optimizations (empirically calibrated on live 35B RTX 5090, env-toggleable!)
    bool     use_w3c_router_prefill_v2  = true;  // OPTC_USE_W3C_ROUTER_PREFILL_V2: BM=32 cp.async atomic-free router @ T>=512, E=256
    bool     use_w3c_moe_prefill_bm128  = true;  // OPTC_USE_W3C_MOE_PREFILL_BM128: 1-Term BM=128 GU+SwiGLU + coalesced Down @ T>=512
    bool     use_w3c_moe_t1_persist     = false; // OPTC_USE_W3C_MOE_T1_PERSIST (default false: blocks aux_stream SharedExpert overlap)
    bool     use_w3c_moe_decode_tc      = true;  // OPTC_USE_W3C_MOE_DECODE_TC: persistent MXF4-N16 TC decode MoE for T >= w3c_moe_decode_tc_min_t
    int      w3c_moe_decode_tc_min_t    = 12;    // OPTC_W3C_MOE_DECODE_TC_MIN_T (default 12: crushes T=12/16/32 while keeping T=4/8 fastest)
    bool     use_moe_bf16tc_decode      = true;  // OPTC_MOE_BF16TC_DECODE: Wave B/G3 Blackwell BF16-TC MoE decode for T in [2..moe_bf16tc_max_t]
    int      moe_bf16tc_max_t           = 16;    // OPTC_MOE_BF16TC_MAX_T (default 16: Wave G3 T<=16 N_TILES=2 extension)
    bool     use_w3c_moe_decode_1t      = false; // OPTC_USE_W3C_MOE_DECODE_1T: opt-in 1-Term mode for MXF4-N16 decode (default: 2-Term lossless)
    bool     use_w3c_qsa_topk_fp16      = true;  // OPTC_USE_W3C_QSA_TOPK_FP16: WT-3C3 FP16 QSA indexer + 2-Pass SMEM TopK @ T>=512
    bool     use_w3d_gdn_conv_v3        = true;  // OPTC_USE_W3D_GDN_CONV_V3: WT-3D2 warp-4-elem streaming GDN conv1d+SiLU+L2norm v3 @ T>=512
    bool     use_w3e_lmhead_tc          = true;  // OPTC_USE_W3E_LMHEAD_TC: WT-3E1 sm_120a TC batched INT6-g32 LMHead for T in [12, 32]
    bool     use_w4a_fused_dyn_hc       = true;  // OPTC_USE_W4A_HC: WT-4A zero-KLD SRAM-fused Dynamic HC8 (T<=64 fused, T>64 Stage-2 swizzle/MXF4, T<=64 fast WB)
    // Wave 5A prefill optimizations (WT-5A1 fused MXF4-1T epilogues + WT-5A3 QSA indexer v3 / grouped G=1|2|4)
    bool     use_w5a_mxf4_epilogues     = true;  // OPTC_USE_W5A_MXF4: WT-5A1 zero-KLD fused MXF4-1T epilogues (GDN/QSA/Shared) when mxf4_1t && T>32
    bool     use_w5a_idx_v3             = true;  // OPTC_USE_W5A_IDX_V3: WT-5A3 BM64xBN128 FP16 QSA indexer scorer (lossless G=1 & grouped G=2/4)
    int      prefill_idx_group          = 2;     // OPTC_PREFILL_IDX_GROUP: 1 (lossless), 2 (default, +1.0-1.4K tok/s @ 64K-240K), or 4 (prefill T>=512 only; decode always G=1)
    // Wave 5B1 zero-KLD PLE TC, QSA Indexer TC, LMHead argmax-only, and opt-in 1T MoE decode
    bool     use_w5b_ple_tc             = true;  // OPTC_USE_W5B_PLE_TC: sm_120a BF16 TC dual key+val PLE projection
    bool     use_w5b_qsa_idx_tc         = true;  // OPTC_USE_W5B_QSA_IDX_TC: sm_120a BF16 TC QSA indexer QK projection (2<=T<=32)
    bool     use_w5b_lmhead_argmax_only = true;  // OPTC_USE_W5B_LMHEAD_ARGMAX: skip 16 MB FP32 logit write when greedy & out_logits==nullptr
    bool     use_w5b_moe_1t_decode      = false; // OPTC_USE_W5B_MOE_1T_DECODE: opt-in 1-Term MXF4-N16 persist170 MoE decode (default OFF)
    bool     use_w5d_fast_t32           = true;  // OPTC_USE_W5D_FAST_T32: fast T=17..32 2-chunk WY-GDN verify/commit + H64-INT6/HC/Router/a-b T32 paths
    bool     use_w6a_fast_t64           = true;  // OPTC_USE_W6A_FAST_T64: fast T=33..64 multi-chunk WY-GDN verify/commit + Router/MoE/HC/H64-INT6/QSA/LMHead T64 paths
    bool     hc_nvfp4_two_term          = false; // OPTC_HC_NVFP4_2T: WT-5A2 NVFP4 Dynamic HC 1T (default, peak speed) vs 2T A/B toggle
    uint64_t hc_nvfp4_2t_mask           = 0;     // OPTC_HC_NVFP4_2T_MASK: hex/dec per-layer 2T bitmask (bit li=layer li, bit 40=final_hc; 0=use hc_nvfp4_two_term)
    bool     hc_nvfp4_2t_decode_only    = false; // OPTC_HC_NVFP4_2T_DECODE_ONLY: when true, T<=64 uses 2T and T>64 uses hc_nvfp4_2t_mask (or hc_nvfp4_two_term if 0)
    bool     mxf4_dense_decode_2t       = true;  // OPTC_MXF4_DENSE_DECODE_2T: use lossless 2-term NVFP4 activation quant for dense decode (2<=T<=64) while keeping 1T for prefill (T>64)
    bool     use_prefill_skip_head      = true;  // OPTC_PREFILL_SKIP_HEAD: skip intermediate-chunk final_hc/LMHead + double-buffered async PLE gather
    bool     use_ple_prefill_async      = true;  // OPTC_PLE_PREFILL_ASYNC: Wave P1 async double-buffered CPU DF11 PLE prefetch + dedicated st_ple_h2d overlap
    // Wave A (V3-H64I8 lossless speed pass; A1/A2/A3 rejected by RTX 5090 CTL-CAND-CTL -> default OFF, A4 accepted -> default ON)
    bool     use_h64i8_fast_hc8         = false; // OPTC_H64I8_FAST_HC8: 2-launch 128-CTA SRAM-fused HC8 + WHT-64 (rejected +0.02..+0.09ms)
    // Wave D2 (V3-H64I8 zero-turnstile 128-CTA SRAM-fused HC8 + 256-CTA L2-hot WHT-64; flat/in-noise on CTL-CAND-CTL -> default OFF)
    bool     use_h64i8_fast_hc8_mlp     = false; // OPTC_H64I8_FAST_HC8_MLP: D2a zero-turnstile 128-CTA SRAM-fused HC8 (in-noise -> default OFF)
    bool     use_h64i8_fast_hc8_attn    = false; // OPTC_H64I8_FAST_HC8_ATTN: D2b zero-turnstile 128-CTA SRAM-fused HC8 (in-noise -> default OFF)
    int      lmhead_tc_min_t            = 12;    // OPTC_LMHEAD_TC_MIN_T: min T for sm_120a TC batched INT6-g32 LMHead (T=2..8 rejected +0.09ms)
    bool     use_lmhead_s1_r2_t16       = true;  // OPTC_LMHEAD_S1_R2_T16: Wave S1 route T=6..16 through Wave R2 r2_tc_bk256 instead of legacy tc_batch_argmax (-83 us @ T>=9!)
    bool     use_lmhead_fused_topk256   = false; // OPTC_LMHEAD_FUSED_TOPK256: online 256-CTA Top-20 inside TC LMHead (rejected +0.09ms at T<=8)
    bool     use_lmhead_fused_topk680   = false; // OPTC_LMHEAD_FUSED_TOPK680: 680-CTA (170 SMs x 4) online Top-20 (-0.050ms @ T=16 vs TC+s20; opt-in, default 0 for T=8 smem8w & 256-blk server compat)
    bool     use_h64i8_turnstile_sk     = false; // OPTC_H64I8_TURNSTILE_SK: H64-INT8 T=2..16 turnstile split-K (rejected +0.28ms)
    bool     use_qsa_fp16_idx_decode    = true;  // OPTC_QSA_FP16_IDX_DECODE: deep-context QSA FP16 Tensor-Core indexer + 2-pass FP16 TopK at T=2..64
    bool     use_short_prefill_y1       = true;  // OPTC_SHORT_PREFILL_Y1: Wave Y1c fast T=17..127 GDN v2 + dynamic QSA idx + HC turnstile + fast reset/snapshot
    bool     use_short_ttft_z1          = true;  // OPTC_SHORT_TTFT_Z1: Wave Z1c async pinned prefix ckpt + background L2 LRU archive (zero host TTFT stall!)
    bool     use_outgraph_z3            = true;  // OPTC_OUTGRAPH_Z3: Wave Z3a master switch (mapped verify H2D default ON)
    bool     use_z3_mapped_in           = true;  // OPTC_Z3_MAPPED_IN: zero-copy mapped h_io_packed -> in-graph verify copy
    bool     use_z4a_decode_mapped_in   = true;  // OPTC_Z4A_DECODE_MAPPED_IN: extend zero-copy mapped h_io_packed to decode_graphs[1..64] (Plain T=1 OutGraph!)
    bool     use_z3_draft_first         = false; // OPTC_Z3_DRAFT_FIRST: opt-in draft-first launch (default OFF; wins forced T=16, slight st_commit contention at tau=0.35)
    bool     use_gdn_prefill_graph_z3   = false; // OPTC_GDN_PREFILL_GRAPH_Z3: opt-in (default OFF: cuts gdn_idle 19.6->1.9ms, but +22.5ms SM contention cancels net 88K/512K wall)
    bool     use_gdn_prefill_graph_z4s  = false; // OPTC_GDN_PREFILL_GRAPH_Z4S: Wave Z4s W-2v2 opt-in NG-overlap GDN prefill graph (T==gdn_tc_max_T, Stage2 solo, Stage1||norm_gate)
    bool     use_z4s_hybrid_sync        = true;  // OPTC_Z4S_HYBRID_SYNC: Wave Z4s W-4 pure 1T _mm_pause() spin on h_out_mapped (T==1, gated on DF11 spinners asleep!)
    bool     use_z4s_hybrid_sync_force  = false; // OPTC_Z4S_HYBRID_SYNC_FORCE: opt-in force W-4 spin even when W-3=0 (diagnostic A/B)
    bool     use_z4s_hybrid_sync_spec   = false; // OPTC_Z4S_HYBRID_SYNC_SPEC: Wave Z4s W-4 opt-in mapped-out spin for T>=2 spec_verify
    bool     use_z4s_l0_overlap_ple     = true;  // OPTC_Z4S_L0_OVERLAP_PLE: Wave Z4s W-3 Layer-0 overlapped 1T serial DF11 PLE + zero-copy mapped-wait dequant (T==1)
    bool     use_z5_spec_l0_overlap_ple = true;  // OPTC_Z5_SPEC_L0_OVERLAP_PLE: Wave Z5 Layer-0 overlapped DF11 PLE wait for spec_verify_graphs (T=2..64, DMTP + SAM!)
    bool     use_qsa_dsa_graph_if       = false; // OPTC_QSA_DSA_GRAPH_IF: Wave Z5 opt-in (Step 5b: Blackwell If-node barrier +650 us/r vs hidden st_aux)
    bool     use_z4b_chain_decode       = true;  // OPTC_Z4B_CHAIN_DECODE: Wave Z4b W-1 Depth-2 pre-queued self-chained conditional decode_graphs[1] (kills WDDM launch gap!)
    bool     use_z4s_prio_draft_first   = false; // OPTC_Z4S_PRIO_DRAFT_FIRST: Wave Z4s W-5 opt-in stream priorities (st_main high, st_commit low) + n_commit<=4 draft-first
    int      z4s_draft_first_max_commit = 4;     // OPTC_Z4S_DRAFT_FIRST_MAX_COMMIT: max n_commit for W-5 gated draft-first
    bool     use_commit_graph_y1        = false; // OPTC_COMMIT_GRAPH_Y1: opt-in (default OFF on WDDM: 4-kernel graph launch adds +62 us/r vs direct async commit || draft)
    bool     use_packed_io_y1           = true;  // OPTC_PACKED_IO_Y1: Wave Y1c compact 64-tok decode slot in d_io_packed (eliminates 64 KB H2D dead padding!)
    bool     prefill_sync_each_chunk    = false; // Diagnostic A/B toggle: force inter-chunk st_main sync even when skip_head==true
    bool     k8v8_only_kv               = false; // Optional: skip allocating BF16 KV pages completely (-10 GiB @ 512K!)
    bool     k4v4_only_kv               = false; // Opt-in: 100% GPU-resident H256-rotated K4V4 KV cache (5.16 GiB @ 1M ctx!)
    bool     single_stream_t1           = false; // Bucket B Strike 5: A/B toggle for T=1 single-stream vs dual-stream graph
    bool     use_lsa_indexer            = false; // Option 3A: 2-Stage GPU LSA Ward-16 QSA Indexer (opt-in!)
    int      lsa_P_buckets              = 256;   // Top-P Ward-16 buckets expanded in Stage 2 (256=4K leaves, 512=8K leaves)
    int      lsa_min_clusters           = 512;   // Engage LSA once n_clusters >= lsa_min_clusters (512 = 32K ctx)
    bool     cold_kv_enabled            = false; // Option 3B: VRAM Hot-LRU + Host-RAM K8V8 Cold-KV Store (opt-in!)
    int      cold_kv_hot_blocks         = 4096;  // Hot blocks per QSA layer in VRAM (2048=80MiB, 4096=160MiB across 10L)
    int      sample_top_k               = 1;
    float    sample_temperature         = 0.0f;
    float    sample_top_p               = 1.0f;
    uint64_t sample_seed                = 0;
    float    sample_presence_penalty    = 0.0f;  // [-2.0, 2.0], applied only when sample_temperature > 0
    float    sample_frequency_penalty   = 0.0f;  // [-2.0, 2.0], applied only when sample_temperature > 0
    float    sample_min_p               = 0.0f;  // Wave Z5: min_p in (0, 1); 0.0f disables
    float    sample_repetition_penalty  = 1.0f;  // Wave Z5: multiplicative rep penalty (>0 && !=1); 1.0f disables

    struct GraphSampleKey {
        int top_k = 1;
        float temperature = 0.0f;
        float top_p = 1.0f;
        uint64_t seed = 0;
        float min_p = 0.0f;
        float repetition_penalty = 1.0f;
        bool operator==(const GraphSampleKey& o) const {
            return top_k == o.top_k && temperature == o.temperature && top_p == o.top_p
                && seed == o.seed && min_p == o.min_p && repetition_penalty == o.repetition_penalty;
        }
    };

    GraphSampleKey current_sample_key() const {
        return GraphSampleKey{sample_top_k, sample_temperature, sample_top_p, sample_seed, sample_min_p, sample_repetition_penalty};
    }

    // Captured Dual-Stream CUDA Graphs keyed by exact token batch size T (e.g. T=1, T=8, T=12)
    std::unordered_map<int, cudaGraphExec_t> decode_graphs;
    std::unordered_map<int, GraphSampleKey>  decode_graph_sample;
    std::unordered_map<int, bool>            decode_graph_mapped;
    std::unordered_map<int, size_t>          decode_graph_mapped_in_bytes;
    std::unordered_map<int, bool>            decode_graph_l0_overlap_ple;
    std::unordered_map<int, cudaGraphExec_t> spec_verify_graphs;
    std::unordered_map<int, cudaGraphExec_t> spec_verify_argmax_graphs;
    std::unordered_map<int, cudaGraphExec_t> spec_verify_sampled_graphs;
    std::unordered_map<int, GraphSampleKey>  spec_verify_graph_sample;
    std::unordered_map<int, bool>            spec_verify_graph_mapped;
    std::unordered_map<int, size_t>          spec_verify_graph_mapped_in_bytes;
    std::unordered_map<int, bool>            spec_verify_graph_l0_overlap_ple;
    std::unordered_map<uint64_t, cudaGraphExec_t> gdn_prefill_graphs;
    // Multi-Branch Speculative Verify CUDA Graphs keyed by `(B_br << 8) | L_br`
    std::unordered_map<int, cudaGraphExec_t> branch_verify_graphs;
    std::unordered_map<int, cudaGraphExec_t> branch_verify_argmax_graphs;
    std::unordered_map<int, GraphSampleKey>  branch_verify_graph_sample;
    std::unordered_map<int, bool>            branch_verify_graph_mapped;
    // Tree-16/32 Speculative Verify CUDA Graphs keyed by bucket T in {4, 8, ..., 32}
    std::unordered_map<int, cudaGraphExec_t> tree_verify_graphs;
    std::unordered_map<int, cudaGraphExec_t> tree_verify_argmax_graphs;
    std::unordered_map<int, cudaGraphExec_t> tree_verify_sampled_graphs;
    std::unordered_map<int, cudaGraphExec_t> tree_verify_sparse_graphs;
    std::unordered_map<int, cudaGraphExec_t> tree_verify_sparse_argmax_graphs;
    std::unordered_map<int, cudaGraphExec_t> tree_verify_sparse_sampled_graphs;
    std::unordered_map<int, GraphSampleKey>  tree_verify_graph_sample;
    std::unordered_map<int, bool>            tree_verify_graph_mapped;
    // Wave 3D1 + 6D: MoE-TiDAR & M3-SoloSpec-MoE Dual-Mode CUDA Graphs
    SoloSpecM3Adapter*                       solospec_adapter        = nullptr; // Wave 6D: optional Row-Selective LoRA + [MASK]/pos/soft-carry
    bool                                     tidar_verifier_reuse    = true;    // Wave 6D: Verifier-Expert-Reuse (0 extra experts!)
    int                                      tidar_draft_shared_topk = 0;       // Wave 6D: 0 = full verifier union; >0 (e.g. 6) = pooled top-K inside union
    int32_t*                                 d_tidar_u_stats         = nullptr; // Wave 6D: optional [n_layers * 3] device telemetry {U_ver, U_tot, U_extra}
    std::unordered_map<uint64_t, cudaGraphExec_t> tidar_graphs;
    std::unordered_map<uint64_t, cudaGraphExec_t> tidar_logits_graphs;
    std::unordered_map<uint64_t, cudaGraphExec_t> tidar_argmax_graphs;
    std::unordered_map<uint64_t, cudaGraphExec_t> tidar_pass_a_fused_graphs;
    std::unordered_map<uint64_t, GraphSampleKey>  tidar_graph_sample;
    std::unordered_map<uint64_t, bool>            tidar_graph_mapped;
    // Wave 6E: True Dual-Lane One-Pass Tree-16 + 1dup + B_d Draft CUDA Graphs
    std::unordered_map<uint64_t, cudaGraphExec_t> duallane_graphs;
    std::unordered_map<uint64_t, cudaGraphExec_t> duallane_logits_graphs;
    std::unordered_map<uint64_t, cudaGraphExec_t> duallane_argmax_graphs;
    std::unordered_map<uint64_t, bool>            duallane_graph_mapped;
    std::unordered_map<uint64_t, cudaGraphExec_t> commit_prefix_graphs;
    std::vector<int32_t>                     last_tidar_ver_tokens;
    int                                      last_tidar_T_ver = 0;
    int                                      last_tidar_T_tot = 0;

    // Bounded LRU prefix-cache (FNV-1a hash of token prefix -> immutable shared_ptr to saved GDN/Conv1d/KV states!)
    std::unordered_map<uint64_t, std::shared_ptr<PrefixSnapshot>> prefix_cache;
    std::vector<uint64_t> prefix_cache_lru; // oldest at front, MRU at back
    size_t max_prefix_cache_entries = 16;

    // Single active Zero-VRAM In-Place GPU Prefix Checkpoint (O(1) host RAM, works up to 1M tokens!)
    InplacePrefixCheckpoint inplace_prefix_;
    uint64_t inplace_prefix_gen_ = 0;

    uint64_t inplace_prefix_generation() const noexcept { return inplace_prefix_gen_; }
    bool     has_valid_inplace_prefix() const noexcept { return inplace_prefix_.valid && !cold_kv_enabled; }
    int      inplace_prefix_len() const noexcept { return has_valid_inplace_prefix() ? inplace_prefix_.kv_len : 0; }

    void invalidate_inplace_prefix() noexcept {
        inplace_prefix_.valid = false;
        inplace_prefix_.kv_len = 0;
        inplace_prefix_.prefix_hash = 0;
        inplace_prefix_.token_ids.clear();
        ++inplace_prefix_gen_;
    }

    void clear_prefix_cache() {
        wait_prefix_archive_done();
        wait_prefix_d2h_host();
        {
            std::lock_guard<std::mutex> lk(prefix_archive_.mu);
            prefix_cache.clear();
            prefix_cache_lru.clear();
        }
        pending_z1_active_ = false;
        pending_z1_want_l2_ = false;
        invalidate_inplace_prefix();
    }

    OptcEngine(const ModelShape& s, size_t arena_bytes)
        : rt(s, arena_bytes) {
        use_w3c_router_prefill_v2    = optc_env_bool("OPTC_USE_W3C_ROUTER_PREFILL_V2", true);
        use_w3c_moe_prefill_bm128    = optc_env_bool("OPTC_USE_W3C_MOE_PREFILL_BM128", true);
        use_w3c_moe_t1_persist       = optc_env_bool("OPTC_USE_W3C_MOE_T1_PERSIST",    false);
        use_w3c_moe_decode_tc        = optc_env_bool("OPTC_USE_W3C_MOE_DECODE_TC",     true);
        w3c_moe_decode_tc_min_t      = optc_env_int ("OPTC_W3C_MOE_DECODE_TC_MIN_T",   12);
        use_moe_bf16tc_decode        = optc_env_bool("OPTC_MOE_BF16TC_DECODE",         true);
        moe_bf16tc_max_t             = optc_env_int ("OPTC_MOE_BF16TC_MAX_T",          16);
        use_w3c_moe_decode_1t        = optc_env_bool("OPTC_USE_W3C_MOE_DECODE_1T",     false);
        use_w3c_qsa_topk_fp16        = optc_env_bool("OPTC_USE_W3C_QSA_TOPK_FP16",     true);
        use_w3d_gdn_conv_v3          = optc_env_bool("OPTC_USE_W3D_GDN_CONV_V3",       true);
        use_w3e_lmhead_tc            = optc_env_bool("OPTC_USE_W3E_LMHEAD_TC",         true);
        use_w4a_fused_dyn_hc         = optc_env_bool("OPTC_USE_W4A_HC",                true);
        use_w5a_mxf4_epilogues       = optc_env_bool("OPTC_USE_W5A_MXF4",              true);
        use_w5a_idx_v3               = optc_env_bool("OPTC_USE_W5A_IDX_V3",            true);
        {
            const int g = optc_env_int("OPTC_PREFILL_IDX_GROUP", 2);
            prefill_idx_group = (g == 1 || g == 2 || g == 4) ? g : 2;
        }
        use_w5b_ple_tc               = optc_env_bool("OPTC_USE_W5B_PLE_TC",            true);
        use_w5b_qsa_idx_tc           = optc_env_bool("OPTC_USE_W5B_QSA_IDX_TC",        true);
        use_w5b_lmhead_argmax_only   = optc_env_bool("OPTC_USE_W5B_LMHEAD_ARGMAX",     true);
        use_w5b_moe_1t_decode        = optc_env_bool("OPTC_USE_W5B_MOE_1T_DECODE",     false);
        use_w5d_fast_t32             = optc_env_bool("OPTC_USE_W5D_FAST_T32",          true);
        use_w6a_fast_t64             = optc_env_bool("OPTC_USE_W6A_FAST_T64",          true);
        hc_nvfp4_two_term            = optc_env_bool("OPTC_HC_NVFP4_2T",               false);
        hc_nvfp4_2t_mask             = optc_env_u64 ("OPTC_HC_NVFP4_2T_MASK",          0);
        hc_nvfp4_2t_decode_only      = optc_env_bool("OPTC_HC_NVFP4_2T_DECODE_ONLY",   false);
        mxf4_dense_decode_2t         = optc_env_bool("OPTC_MXF4_DENSE_DECODE_2T",       true);
        use_prefill_skip_head        = optc_env_bool("OPTC_PREFILL_SKIP_HEAD",         true);
        use_ple_prefill_async        = optc_env_bool("OPTC_PLE_PREFILL_ASYNC",         true);
        use_h64i8_fast_hc8           = optc_env_bool("OPTC_H64I8_FAST_HC8",            false);
        use_h64i8_fast_hc8_mlp       = optc_env_bool("OPTC_H64I8_FAST_HC8_MLP",        false);
        use_h64i8_fast_hc8_attn      = optc_env_bool("OPTC_H64I8_FAST_HC8_ATTN",       false);
        lmhead_tc_min_t              = optc_env_int ("OPTC_LMHEAD_TC_MIN_T",           12);
        use_lmhead_s1_r2_t16         = optc_env_bool("OPTC_LMHEAD_S1_R2_T16",          true);
        use_lmhead_fused_topk256     = optc_env_bool("OPTC_LMHEAD_FUSED_TOPK256",      false);
        use_lmhead_fused_topk680     = optc_env_bool("OPTC_LMHEAD_FUSED_TOPK680",      false);
        use_h64i8_turnstile_sk       = optc_env_bool("OPTC_H64I8_TURNSTILE_SK",        false);
        use_qsa_fp16_idx_decode      = optc_env_bool("OPTC_QSA_FP16_IDX_DECODE",       true);
        use_short_prefill_y1         = optc_env_bool("OPTC_SHORT_PREFILL_Y1",          true);
        use_short_ttft_z1            = optc_env_bool("OPTC_SHORT_TTFT_Z1",             true);
        use_outgraph_z3              = optc_env_bool("OPTC_OUTGRAPH_Z3",               true);
        use_z3_mapped_in             = use_outgraph_z3 && optc_env_bool("OPTC_Z3_MAPPED_IN",   true);
        use_z4a_decode_mapped_in     = use_z3_mapped_in && optc_env_bool("OPTC_Z4A_DECODE_MAPPED_IN", true);
        use_z3_draft_first           = use_outgraph_z3 && optc_env_bool("OPTC_Z3_DRAFT_FIRST", false);
        use_gdn_prefill_graph_z3     = optc_env_bool("OPTC_GDN_PREFILL_GRAPH_Z3",      false);
        use_gdn_prefill_graph_z4s    = optc_env_bool("OPTC_GDN_PREFILL_GRAPH_Z4S",     false);
        use_z4s_hybrid_sync          = optc_env_bool("OPTC_Z4S_HYBRID_SYNC",           true);
        use_z4s_hybrid_sync_force    = optc_env_bool("OPTC_Z4S_HYBRID_SYNC_FORCE",     false);
        use_z4s_hybrid_sync_spec     = optc_env_bool("OPTC_Z4S_HYBRID_SYNC_SPEC",      false);
        z4s_hybrid_spin_margin_us_   = std::max(0, optc_env_int("OPTC_Z4S_HYBRID_SPIN_MARGIN_US", 15000));
        use_z4s_l0_overlap_ple       = use_z4a_decode_mapped_in && optc_env_bool("OPTC_Z4S_L0_OVERLAP_PLE", true);
        use_z5_spec_l0_overlap_ple   = use_z3_mapped_in && optc_env_bool("OPTC_Z5_SPEC_L0_OVERLAP_PLE", true);
        use_qsa_dsa_graph_if         = optc_env_bool("OPTC_QSA_DSA_GRAPH_IF", false);
        use_z4b_chain_decode         = use_z4a_decode_mapped_in && optc_env_bool("OPTC_Z4B_CHAIN_DECODE",   true);
        z4b_chain_chunk_steps_       = std::max(4, std::min(kChainWhileRingCap, optc_env_int("OPTC_Z4B_CHAIN_CHUNK_STEPS", 128)));
        use_z4s_prio_draft_first     = use_outgraph_z3 && optc_env_bool("OPTC_Z4S_PRIO_DRAFT_FIRST", false);
        z4s_draft_first_max_commit   = std::max(1, optc_env_int("OPTC_Z4S_DRAFT_FIRST_MAX_COMMIT", 4));
        z1c_debug_d2h_delay_ms       = std::max(0, optc_env_int("OPTC_Z1C_DEBUG_D2H_DELAY_MS", 0));
        z1c_debug_verify             = optc_env_bool("OPTC_Z1C_DEBUG_VERIFY",          false);
        use_commit_graph_y1          = optc_env_bool("OPTC_COMMIT_GRAPH_Y1",           false);
        use_packed_io_y1             = optc_env_bool("OPTC_PACKED_IO_Y1",              true);
        use_ple_anchor_prefetch      = optc_env_bool("OPTC_PLE_ANCHOR_PREFETCH",       true);
        use_commit_batched_r1        = optc_env_bool("OPTC_COMMIT_BATCHED_R1",         true);
        rt.use_w3c_router_prefill_v2 = use_w3c_router_prefill_v2;
        rt.use_w3c_moe_prefill_bm128 = use_w3c_moe_prefill_bm128;
        if (use_z4s_prio_draft_first) {
            int least_prio = 0, greatest_prio = 0;
            if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess && greatest_prio < least_prio) {
                OPTC_CK(cudaStreamCreateWithPriority(&st_main, cudaStreamDefault, greatest_prio));
                OPTC_CK(cudaStreamCreateWithPriority(&st_aux, cudaStreamDefault, greatest_prio));
                OPTC_CK(cudaStreamCreateWithPriority(&st_commit, cudaStreamNonBlocking, least_prio));
            } else {
                OPTC_CK(cudaStreamCreate(&st_main));
                OPTC_CK(cudaStreamCreate(&st_aux));
                OPTC_CK(cudaStreamCreateWithFlags(&st_commit, cudaStreamNonBlocking));
            }
        } else {
            OPTC_CK(cudaStreamCreate(&st_main));
            OPTC_CK(cudaStreamCreate(&st_aux));
            OPTC_CK(cudaStreamCreateWithFlags(&st_commit, cudaStreamNonBlocking));
        }
        OPTC_CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_gdn_s1_done[0],   cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_gdn_s1_done[1],   cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_gdn_slot_free[0], cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_gdn_slot_free[1], cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_fork, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_done, cudaEventDisableTiming));
        OPTC_CK(cudaStreamCreateWithFlags(&st_if_cap, cudaStreamNonBlocking));
        OPTC_CK(cudaStreamCreateWithFlags(&st_prefix_d2h, cudaStreamNonBlocking));
        OPTC_CK(cudaEventCreateWithFlags(&ev_prefix_src_ready, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_prefix_d2h_done, cudaEventDisableTiming));
        ensure_prefix_archive_worker();
        OPTC_CK(cudaStreamCreateWithFlags(&st_ple_h2d, cudaStreamNonBlocking));
        OPTC_CK(cudaEventCreateWithFlags(&ev_ple_done[0], cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_ple_done[1], cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_io_done[0],  cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_io_done[1],  cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_ple_consumed,  cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_ple_h2d_ready, cudaEventDisableTiming));
        OPTC_CK(cudaHostAlloc(&h_io_pinned, sizeof(HostIoPinned), cudaHostAllocDefault));
        std::memset(h_io_pinned, 0, sizeof(HostIoPinned));
        if (cudaHostAlloc(&h_out_mapped, 64 * sizeof(int32_t), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_out_mapped, 0, 64 * sizeof(int32_t));
            if (cudaHostGetDevicePointer(&d_out_mapped, h_out_mapped, 0) != cudaSuccess) {
                cudaFreeHost(h_out_mapped);
                h_out_mapped = nullptr;
                d_out_mapped = nullptr;
            }
        }
        if (cudaHostAlloc(&h_ple_ready_seq, 64, cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_ple_ready_seq, 0, 64);
            if (cudaHostGetDevicePointer(&d_ple_ready_seq_mapped, h_ple_ready_seq, 0) != cudaSuccess) {
                cudaFreeHost(h_ple_ready_seq);
                h_ple_ready_seq = nullptr;
                d_ple_ready_seq_mapped = nullptr;
            }
        }
        if (cudaHostAlloc(&h_chain_io_mapped, sizeof(ChainIoMapped), cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_chain_io_mapped, 0, sizeof(ChainIoMapped));
            if (cudaHostGetDevicePointer(&d_chain_io_mapped, h_chain_io_mapped, 0) != cudaSuccess) {
                cudaFreeHost(h_chain_io_mapped);
                h_chain_io_mapped = nullptr;
                d_chain_io_mapped = nullptr;
            }
        }
        if (cudaMalloc(&d_chain_ctrl, sizeof(kernels::ChainControlDevice)) == cudaSuccess) {
            cudaMemset(d_chain_ctrl, 0, sizeof(kernels::ChainControlDevice));
        } else {
            d_chain_ctrl = nullptr;
        }
        {
            int dev = 0, clock_khz = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev) == cudaSuccess &&
                clock_khz > 0) {
                const uint64_t cyc = static_cast<uint64_t>(clock_khz) * 200ULL; // ~200 ms safety guard
                z4s_ple_wait_max_cycles_ = std::max<uint64_t>(200000000ULL, std::min<uint64_t>(cyc, 1000000000ULL));
            }
        }
#ifdef _WIN32
        // CREATE_WAITABLE_TIMER_HIGH_RESOLUTION = 0x00000002 (Win10 1803+)
        z4s_wait_timer_ = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002u, TIMER_ALL_ACCESS);
        if (z4s_wait_timer_ == nullptr) {
            z4s_wait_timer_ = CreateWaitableTimerExW(nullptr, nullptr, 0u, TIMER_ALL_ACCESS);
        }
#endif
        {
            const size_t dist_bytes = 64ULL * sizeof(kernels::TargetTopKDist);
            if (cudaHostAlloc(&h_topk_dist_mapped, dist_bytes, cudaHostAllocMapped) == cudaSuccess) {
                std::memset(h_topk_dist_mapped, 0, dist_bytes);
                if (cudaHostGetDevicePointer(&d_topk_dist_mapped, h_topk_dist_mapped, 0) != cudaSuccess) {
                    cudaFreeHost(h_topk_dist_mapped);
                    h_topk_dist_mapped = nullptr;
                    d_topk_dist_mapped = nullptr;
                }
            }
            if (d_topk_dist_mapped == nullptr) {
                OPTC_CK(cudaMalloc(&d_topk_dist_fallback, dist_bytes));
                h_topk_dist_fallback.resize(64);
            }
        }
    }

    ~OptcEngine() {
        stop_ple_prefetch_worker();
        stop_prefix_archive_worker();
        wait_prefix_d2h_host_nothrow();
        for (auto& kv : decode_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : spec_verify_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : spec_verify_argmax_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : spec_verify_sampled_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : branch_verify_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : branch_verify_argmax_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tree_verify_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tree_verify_argmax_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tree_verify_sampled_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tree_verify_sparse_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tree_verify_sparse_argmax_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tree_verify_sparse_sampled_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tidar_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tidar_logits_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tidar_argmax_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tidar_pass_a_fused_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : duallane_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : duallane_logits_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : duallane_argmax_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : commit_prefix_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : gdn_prefill_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        free_decode_chain_graphs();
        d_io_packed_mapped = nullptr;
        if (h_io_packed) {
            cudaFreeHost(h_io_packed);
            h_io_packed = nullptr;
            h_ple_raw_pinned = nullptr;
        } else if (h_ple_raw_pinned) {
            cudaFreeHost(h_ple_raw_pinned);
            h_ple_raw_pinned = nullptr;
        }
        if (h_io_packed_alt) {
            cudaFreeHost(h_io_packed_alt);
            h_io_packed_alt = nullptr;
        }
        h_ple_raw_pinned_buf[0] = nullptr;
        h_ple_raw_pinned_buf[1] = nullptr;
        free_ple_vram_cache_buffers();
        if (h_chain_io_mapped) { cudaFreeHost(h_chain_io_mapped); h_chain_io_mapped = nullptr; d_chain_io_mapped = nullptr; }
        if (d_chain_ctrl)      { cudaFree(d_chain_ctrl);          d_chain_ctrl = nullptr; }
        if (h_ple_ready_seq) { cudaFreeHost(h_ple_ready_seq); h_ple_ready_seq = nullptr; d_ple_ready_seq_mapped = nullptr; }
#ifdef _WIN32
        if (z4s_wait_timer_ != nullptr) { CloseHandle(z4s_wait_timer_); z4s_wait_timer_ = nullptr; }
#endif
        if (h_out_mapped) cudaFreeHost(h_out_mapped);
        if (h_topk_dist_mapped) cudaFreeHost(h_topk_dist_mapped);
        if (d_topk_dist_fallback) cudaFree(d_topk_dist_fallback);
        if (h_io_pinned) cudaFreeHost(h_io_pinned);
        if (inplace_prefix_.pinned_slab) {
            cudaFreeHost(inplace_prefix_.pinned_slab);
            inplace_prefix_.pinned_slab = nullptr;
            inplace_prefix_.pinned_slab_cap = 0;
        }
        if (qsa_snap_pinned_) {
            cudaFreeHost(qsa_snap_pinned_);
            qsa_snap_pinned_ = nullptr;
            qsa_snap_pinned_cap_ = 0;
        }
        for (int i = 0; i < 2; ++i) {
            if (ev_ple_done[i]) { cudaEventDestroy(ev_ple_done[i]); ev_ple_done[i] = nullptr; }
            if (ev_io_done[i])  { cudaEventDestroy(ev_io_done[i]);  ev_io_done[i]  = nullptr; }
        }
        if (ev_ple_consumed)  { cudaEventDestroy(ev_ple_consumed);  ev_ple_consumed  = nullptr; }
        if (ev_ple_h2d_ready) { cudaEventDestroy(ev_ple_h2d_ready); ev_ple_h2d_ready = nullptr; }
        if (st_ple_h2d)       { cudaStreamDestroy(st_ple_h2d);      st_ple_h2d       = nullptr; }
        if (ev_prefix_src_ready) { cudaEventDestroy(ev_prefix_src_ready); ev_prefix_src_ready = nullptr; }
        if (ev_prefix_d2h_done)  { cudaEventDestroy(ev_prefix_d2h_done);  ev_prefix_d2h_done  = nullptr; }
        if (st_prefix_d2h)       { cudaStreamDestroy(st_prefix_d2h);      st_prefix_d2h       = nullptr; }
        if (ev_commit_fork) cudaEventDestroy(ev_commit_fork);
        if (ev_commit_done) cudaEventDestroy(ev_commit_done);
        if (st_if_cap)      cudaStreamDestroy(st_if_cap);
        if (st_commit)      cudaStreamDestroy(st_commit);
        if (ev_gdn_s1_done[0])   cudaEventDestroy(ev_gdn_s1_done[0]);
        if (ev_gdn_s1_done[1])   cudaEventDestroy(ev_gdn_s1_done[1]);
        if (ev_gdn_slot_free[0]) cudaEventDestroy(ev_gdn_slot_free[0]);
        if (ev_gdn_slot_free[1]) cudaEventDestroy(ev_gdn_slot_free[1]);
        if (ev_fork) cudaEventDestroy(ev_fork);
        if (ev_join) cudaEventDestroy(ev_join);
        if (st_main) cudaStreamSynchronize(st_main);
        vmm_qsa_k_bf16_.clear();
        vmm_qsa_v_bf16_.clear();
        vmm_qsa_kv_.clear();
        vmm_qsa_sc_.clear();
        vmm_kv_active_ = false;
        vmm_committed_pages_ = 0;
        if (st_main) cudaStreamDestroy(st_main);
        if (st_aux)  cudaStreamDestroy(st_aux);
    }

    inline void invalidate_anchor_ple_prefetch() noexcept {
        prefetched_anchor_valid = false;
        prefetched_anchor_miss_mask = 0;
    }

    inline bool use_ple_vram_cache_for(int T) const noexcept {
        return host_ple && host_ple->is_loaded() && host_ple->has_vram_cache()
            && d_ple_slot_idx != nullptr && d_ple_promote_slot != nullptr && d_ple_miss_fp8 != nullptr
            && T > 0 && T <= ple_vram_cache_cap_T;
    }

    void free_ple_vram_cache_buffers() noexcept {
        if (d_ple_slot_idx)     { cudaFree(d_ple_slot_idx);         d_ple_slot_idx = nullptr; }
        if (d_ple_promote_slot) { cudaFree(d_ple_promote_slot);     d_ple_promote_slot = nullptr; }
        if (d_ple_miss_fp8)     { cudaFree(d_ple_miss_fp8);         d_ple_miss_fp8 = nullptr; }
        if (h_ple_slot_idx)     { cudaFreeHost(h_ple_slot_idx);     h_ple_slot_idx = nullptr; }
        if (h_ple_promote_slot) { cudaFreeHost(h_ple_promote_slot); h_ple_promote_slot = nullptr; }
        if (h_ple_miss_fp8)     { cudaFreeHost(h_ple_miss_fp8);     h_ple_miss_fp8 = nullptr; }
        ple_vram_cache_cap_T = 0;
    }

    void ensure_ple_vram_cache_buffers() {
        const int want_cap = std::max(spec_T_cap, use_short_prefill_y1 ? 128 : 64);
        if (d_ple_slot_idx != nullptr && ple_vram_cache_cap_T >= want_cap) return;
        free_ple_vram_cache_buffers();
        const size_t max_lookups = static_cast<size_t>(want_cap) * static_cast<size_t>(kPleNgramHeads);
        const size_t idx_bytes   = max_lookups * sizeof(int32_t);
        const size_t miss_bytes  = max_lookups * static_cast<size_t>(kPleFp8RowBytes);
        OPTC_CK(cudaMalloc(&d_ple_slot_idx, idx_bytes));
        OPTC_CK(cudaMalloc(&d_ple_promote_slot, idx_bytes));
        OPTC_CK(cudaMalloc(&d_ple_miss_fp8, miss_bytes));
        OPTC_CK(cudaMemset(d_ple_slot_idx, 0, idx_bytes));
        OPTC_CK(cudaMemset(d_ple_promote_slot, 0, idx_bytes));
        OPTC_CK(cudaMemset(d_ple_miss_fp8, 0, miss_bytes));
        OPTC_CK(cudaHostAlloc(&h_ple_slot_idx, idx_bytes, cudaHostAllocDefault));
        OPTC_CK(cudaHostAlloc(&h_ple_promote_slot, idx_bytes, cudaHostAllocDefault));
        OPTC_CK(cudaHostAlloc(&h_ple_miss_fp8, miss_bytes, cudaHostAllocDefault));
        std::memset(h_ple_slot_idx, 0, idx_bytes);
        std::memset(h_ple_promote_slot, 0, idx_bytes);
        std::memset(h_ple_miss_fp8, 0, miss_bytes);
        ple_vram_cache_cap_T = want_cap;
    }

    void clear_ple_dependent_graphs() {
        auto clear_map = [](auto& mp) {
            for (auto& kv : mp) {
                if (kv.second) cudaGraphExecDestroy(kv.second);
            }
            mp.clear();
        };
        clear_map(decode_graphs);
        clear_map(spec_verify_graphs);
        clear_map(spec_verify_argmax_graphs);
        clear_map(spec_verify_sampled_graphs);
        clear_map(branch_verify_graphs);
        clear_map(branch_verify_argmax_graphs);
        clear_map(tree_verify_graphs);
        clear_map(tree_verify_argmax_graphs);
        clear_map(tree_verify_sampled_graphs);
        clear_map(tree_verify_sparse_graphs);
        clear_map(tree_verify_sparse_argmax_graphs);
        clear_map(tree_verify_sparse_sampled_graphs);
        clear_map(tidar_graphs);
        clear_map(tidar_logits_graphs);
        clear_map(tidar_argmax_graphs);
        clear_map(tidar_pass_a_fused_graphs);
        clear_map(duallane_graphs);
        clear_map(duallane_logits_graphs);
        clear_map(duallane_argmax_graphs);
        clear_map(commit_prefix_graphs);
        clear_map(gdn_prefill_graphs);
        decode_graph_mapped_in_bytes.clear();
        decode_graph_l0_overlap_ple.clear();
        spec_verify_graph_mapped_in_bytes.clear();
        spec_verify_graph_l0_overlap_ple.clear();
        free_decode_chain_graphs();
    }

    void free_decode_chain_graphs() noexcept {
        if (decode_graph_while) {
            cudaGraphExecDestroy(decode_graph_while);
            decode_graph_while = nullptr;
        }
        decode_graph_chain_ready = false;
        decode_graph_chain_uses_ple_wait = false;
    }

    inline bool can_use_z4b_chain_decode() const noexcept {
#if !defined(CUDART_VERSION) || (CUDART_VERSION < 12040)
        return false;
#else
        if (!use_z4b_chain_decode || canonical_prefix_invariant || fixed_origin_gdn || cold_kv_enabled || use_lsa_indexer) return false;
        if (d_chain_ctrl == nullptr || h_chain_io_mapped == nullptr || d_chain_io_mapped == nullptr) return false;
        if (dSampleParams == nullptr || dTokIn_dec == nullptr || dPosIds_dec == nullptr || rt.scratch.out_tokens == nullptr) return false;
        const bool has_host_ple = (ple.enabled && ple.embed_table == nullptr && host_ple && host_ple->is_loaded());
        if (has_host_ple) {
            if (host_ple->is_int4() || use_ple_vram_cache_for(1)) return false;
            if (d_io_packed_mapped == nullptr || h_ple_raw_pinned == nullptr) return false;
        }
        return true;
#endif
    }

    inline bool can_run_decode_chain_t1() const noexcept {
        if (!decode_graph_chain_ready || !can_use_z4b_chain_decode()) return false;
        const bool has_host_ple = (ple.enabled && ple.embed_table == nullptr && host_ple && host_ple->is_loaded());
        return (decode_graph_chain_uses_ple_wait == has_host_ple);
    }

    inline bool should_draft_first(int n_commit) const noexcept {
        if (use_z4s_prio_draft_first) {
            return n_commit <= z4s_draft_first_max_commit;
        }
        return use_z3_draft_first;
    }

    inline bool can_use_z5_spec_l0_overlap_ple(int T) const noexcept {
        return use_z5_spec_l0_overlap_ple
            && use_z3_mapped_in
            && use_packed_h2d
            && !canonical_prefix_invariant
            && (T >= 2) && (T <= 64)
            && ple.enabled
            && (ple.embed_table == nullptr)
            && (host_ple != nullptr)
            && host_ple->is_loaded()
            && !host_ple->is_int4()
            && !use_ple_vram_cache_for(T)
            && (h_io_packed != nullptr)
            && (d_io_packed != nullptr)
            && (d_io_packed_mapped != nullptr)
            && (h_ple_raw_pinned != nullptr)
            && (dPleRaw != nullptr)
            && (dPleTargetSeq != nullptr)
            && (h_ple_ready_seq != nullptr)
            && (d_ple_ready_seq_mapped != nullptr);
    }

    inline bool can_use_z4s_l0_overlap_ple(int T, bool spec_read_only) const noexcept {
        if (spec_read_only) return can_use_z5_spec_l0_overlap_ple(T);
        return use_z4s_l0_overlap_ple
            && use_z3_mapped_in
            && use_z4a_decode_mapped_in
            && use_packed_h2d
            && !canonical_prefix_invariant
            && (T == 1)
            && ple.enabled
            && (ple.embed_table == nullptr)
            && (host_ple != nullptr)
            && host_ple->is_loaded()
            && !host_ple->is_int4()
            && !use_ple_vram_cache_for(1)
            && (h_io_packed != nullptr)
            && (d_io_packed != nullptr)
            && (d_io_packed_mapped != nullptr)
            && (h_ple_raw_pinned != nullptr)
            && (dPleRaw != nullptr)
            && (dPleTargetSeq != nullptr)
            && (h_ple_ready_seq != nullptr)
            && (d_ple_ready_seq_mapped != nullptr);
    }

    static inline void store_release_u64_host(uint64_t* p, uint64_t v) noexcept {
        std::atomic_thread_fence(std::memory_order_release);
        *reinterpret_cast<volatile uint64_t*>(p) = v;
    }

    // Wave Z4s (W-4): Hybrid high-resolution sleep-then-spin on zero-copy `h_out_mapped[0..T-1]`.
    // Preserves default `cudaDeviceScheduleAuto` (0% CPU burn during sleep!), avoids WDDM OS-interrupt wakeup tail,
    // tracks adaptive EMA with oversleep anti-drift guard, and falls back to `cudaStreamSynchronize` on 50 ms timeout.
    void wait_hybrid_mapped_out(int T, std::chrono::steady_clock::time_point t_launch, double& ema_us) {
        auto all_slots_ready = [&]() noexcept -> bool {
            for (int t = 0; t < T; ++t) {
                if (*reinterpret_cast<const volatile int32_t*>(h_out_mapped + t) == -1) return false;
            }
            return true;
        };

        bool done = all_slots_ready();
        bool did_sleep = false;
        uint32_t spin_cnt = 0;

        if (!done) {
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_launch).count();
            const int64_t sleep_us = static_cast<int64_t>(ema_us) - static_cast<int64_t>(z4s_hybrid_spin_margin_us_) - elapsed_us;
            if (sleep_us >= 200) {
#ifdef _WIN32
                if (z4s_wait_timer_ != nullptr) {
                    LARGE_INTEGER due{};
                    due.QuadPart = -static_cast<LONGLONG>(sleep_us) * 10LL; // relative 100-ns ticks
                    if (SetWaitableTimer(z4s_wait_timer_, &due, 0, nullptr, nullptr, FALSE)) {
                        WaitForSingleObject(z4s_wait_timer_, 50);
                        did_sleep = true;
                    }
                }
#else
                std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
                did_sleep = true;
#endif
            }

            for (;;) {
                if (all_slots_ready()) {
                    done = true;
                    break;
                }
                OPTC_CPU_PAUSE();
                if ((++spin_cnt & 1023u) == 0u) {
                    const auto now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t_launch).count();
                    if (now_us >= 50000) break; // 50 ms TDR / CUDA error safety fallback
                }
            }
        }

        if (done) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const auto obs_us = static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_launch).count());
            if (obs_us > 50.0 && obs_us < 50000.0) {
                if (did_sleep && spin_cnt == 0u) {
                    // Woke after GPU already wrote output -> nudge EMA down slightly to prevent oversleep drift
                    ema_us = std::max(500.0, (ema_us > 0.0 ? ema_us : obs_us) - 50.0);
                } else if (spin_cnt > 0u) {
                    // Caught exact GPU completion edge -> update adaptive EMA
                    ema_us = (ema_us <= 0.0) ? obs_us : (0.85 * ema_us + 0.15 * obs_us);
                }
            }
            if ((++z4s_hybrid_step_count_ & 15u) == 0u) {
                (void)cudaStreamQuery(st_main); // Periodically retire WDDM completion fences
            }
        } else {
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::atomic_thread_fence(std::memory_order_acquire);
        }
    }

    void attach_host_ple(const std::string& ple_safetensors_path, bool use_int4 = false) {
        sync_pending_prefill_ple_io();
        if (!ple.enabled) throw std::runtime_error("OptcEngine::attach_host_ple: model has no Layer-1 PLE weights");
        if (!ple_meta_params.valid) throw std::runtime_error("OptcEngine::attach_host_ple: missing ple_params in .optc metadata");
        auto store = std::make_unique<HostPleStore>();
        store->open_safetensors(ple_safetensors_path, ple_meta_params, use_int4);
        if (use_int4) store->warm_resident_pages();
        ple_meta_params = store->params();
        host_ple = std::move(store);
        ple_history = PleNgramHistory::start(ple_meta_params.eos);
        ple_history_bak = ple_history;
        invalidate_anchor_ple_prefetch();
        if (!decode_graphs.empty() || !spec_verify_graphs.empty()) clear_ple_dependent_graphs();
    }

    // Wave T1: Optional hook invoked inside `load_optc` immediately after all weight GPU pointers
    // (`embed_tokens`, `lm_head`, layers) are allocated in `rt.arena`, right before bulk H2D upload starts.
    // Enables `optc_server.cu` to overlap `OptcDmtpDrafter::load` with the 20 GiB main weight stream!
    std::function<void()> on_load_weights_planned;
    // Wave Z5: Optional pre-opened `OptcReader` + contiguous fast-boot streaming hook!
    // When `on_contiguous_weights_ready` is set and `!verify`, `load_optc` binds all weight views into
    // one single 256B-aligned contiguous slab in `rt.arena`, skips `OptcCudaBulkUploader::upload_all`,
    // and invokes `on_contiguous_weights_ready(d_weight_base, payload_bytes, base_file_offset)` right
    // after ALL `rt.arena` allocations succeed (so any VRAM-tight `tc_chunk` fallback unwinds cleanly!).
    OptcReader* preopened_optc_reader = nullptr;
    std::function<void(uint8_t*, size_t, uint64_t)> on_contiguous_weights_ready;

    // Item #4 + #5 + Wave T1: Attach a pre-loaded lossless DFloat11 (`OPDF11v1`) HostPleStore
    // (enabling parallel overlap of PLE load with `load_optc` and zero-stall background mmap warming!).
    void attach_preloaded_host_ple_df11(
        std::unique_ptr<HostPleStore> store,
        size_t vram_cache_mb = 0,
        bool start_bg_warm = true
    ) {
        sync_pending_prefill_ple_io();
        if (!ple.enabled) throw std::runtime_error("OptcEngine::attach_preloaded_host_ple_df11: model has no Layer-1 PLE weights");
        if (!store || !store->is_loaded()) {
            throw std::runtime_error("OptcEngine::attach_preloaded_host_ple_df11: store not loaded");
        }
        if (start_bg_warm && store->is_df11_mmap()) {
            store->start_background_df11_warm();
        }
        ple_meta_params = store->params();
        host_ple = std::move(store);
        ple_history = PleNgramHistory::start(ple_meta_params.eos);
        ple_history_bak = ple_history;
        invalidate_anchor_ple_prefetch();
        if (vram_cache_mb > 0) {
            enable_ple_vram_cache(vram_cache_mb);
        } else if (!decode_graphs.empty() || !spec_verify_graphs.empty()) {
            clear_ple_dependent_graphs();
        }
    }

    // Item #4 + #5: Load lossless DFloat11 (`OPDF11v1`) FP8 PLE store (zero-copy mmap + bg warm by default)
    // with optional GPU VRAM Zipf hot-row cache (`vram_cache_mb > 0`, e.g. 512 or 1024 MiB)!
    void attach_host_ple_df11(const std::string& df11_path, size_t vram_cache_mb = 0) {
        sync_pending_prefill_ple_io();
        if (!ple.enabled) throw std::runtime_error("OptcEngine::attach_host_ple_df11: model has no Layer-1 PLE weights");
        auto store = std::make_unique<HostPleStore>();
        store->load_df11(df11_path, ple_meta_params);
        attach_preloaded_host_ple_df11(std::move(store), vram_cache_mb);
    }

    // Item #5: Enable or disable GPU-resident VRAM Zipf hot-row PLE cache (works on BOTH DF11_FP8 & FP8 mmap;
    // disabled when `cache_mb == 0` or INT4 PLE mode!). Fixed device pointers -> 100% CUDA-Graph safe!
    void enable_ple_vram_cache(size_t cache_mb) {
        sync_pending_prefill_ple_io();
        invalidate_anchor_ple_prefetch();
        if (!host_ple || !host_ple->is_loaded()) {
            throw std::runtime_error("OptcEngine::enable_ple_vram_cache: no HostPleStore attached");
        }
        const bool was_enabled = host_ple->has_vram_cache();
        if (cache_mb == 0) {
            host_ple->disable_vram_cache();
            if (was_enabled) clear_ple_dependent_graphs();
            return;
        }
        if (host_ple->is_int4()) {
            std::fprintf(stderr, "[OptcEngine] Warning: --ple-vram-cache-mb ignored for INT4 PLE (requires FP8 mmap or DF11)\n");
            return;
        }
        ensure_ple_vram_cache_buffers();
        host_ple->enable_vram_cache(cache_mb, st_main);
        OPTC_CK(cudaStreamSynchronize(st_main));
        clear_ple_dependent_graphs();
    }

    // Item #6A: Zero-Loss Speculative Anchor PLE Pre-Gather.
    // Call right after launching GPU `COMMIT || DRAFT` (e.g. after `cudaGraphLaunch(draft_graph)` and before
    // `cudaStreamSynchronize(st_main)`) so CPU gathers/decodes `t=0` (`anchor_tok` under current `ple_history`)
    // strictly in parallel with the ~0.77 ms GPU draft window! Zero MRU/epoch mutation in VRAM-cache mode.
    void prefetch_anchor_ple_async(int32_t anchor_tok) {
        prefetched_anchor_valid = false;
        prefetched_anchor_miss_mask = 0;
        if (!use_ple_anchor_prefetch || !host_ple || !host_ple->is_loaded()) return;
        prefetched_anchor_tok  = anchor_tok;
        prefetched_anchor_hist = ple_history;
        if (host_ple->has_vram_cache()) {
            prefetched_anchor_miss_mask = host_ple->prefetch_single_token_misses_fp8(
                anchor_tok, ple_history, prefetched_anchor_raw.data());
        } else {
            host_ple->gather_single_token_raw(anchor_tok, ple_history, prefetched_anchor_raw.data());
        }
        prefetched_anchor_valid = true;
    }

    void attach_host_ple_memory(const PleHashParams& p, const uint8_t* fp8_table, int n_shards, bool use_int4 = false) {
        sync_pending_prefill_ple_io();
        auto store = std::make_unique<HostPleStore>();
        store->open_from_memory_fp8(p, fp8_table, n_shards, use_int4);
        ple_meta_params = store->params();
        host_ple = std::move(store);
        ple_history = PleNgramHistory::start(ple_meta_params.eos);
        ple_history_bak = ple_history;
        invalidate_anchor_ple_prefetch();
        if (!decode_graphs.empty() || !spec_verify_graphs.empty()) clear_ple_dependent_graphs();
    }

    void load_optc(const std::string& path, int max_seq_tokens = 4096, int max_batch_T = 12, bool verify = true, int max_tc_prefill_T = 0, bool force_k8v8_kv = false, bool k8v8_only = false, bool k4v4_only = false) {
        std::unique_ptr<OptcReader> owned_rd;
        OptcReader* rd_ptr = preopened_optc_reader;
        if (rd_ptr == nullptr) {
            owned_rd = std::make_unique<OptcReader>(path);
            rd_ptr = owned_rd.get();
        }
        OptcReader& rd = *rd_ptr;
        // Apply per-layer top_k, PLE hash params, and M1 Static-HC / mxf4_1t metadata when present!
        bool static_hc_meta = false;
        mxf4_dense_1t = false;
        has_nvfp4_dense = false;
        has_nvfp4_hc = false;
        has_fp8_dense = false;
        has_fp8_hc = false;
        {
            const std::string& m = rd.metadata_json();
            std::vector<int64_t> ltk(static_cast<size_t>(rt.shape.n_layers), 0);
            if (detail::parse_json_int64_array(m, "layer_top_k", ltk.data(), ltk.size())) {
                for (int li = 0; li < rt.shape.n_layers; ++li) {
                    if (ltk[li] > 0 && ltk[li] <= 8) rt.shape.layer_top_k[li] = static_cast<uint8_t>(ltk[li]);
                }
                rt.shape.validate();
            } else {
                double tku = 0.0;
                if (detail::parse_json_double(m, "top_k_uniform", tku) && tku >= 1.0 && tku <= 8.0) {
                    for (int li = 0; li < rt.shape.n_layers; ++li) rt.shape.layer_top_k[li] = static_cast<uint8_t>(tku);
                    rt.shape.validate();
                }
            }
            detail::parse_ple_params_from_optc_meta(m, ple_meta_params);
            static_hc_meta = (m.find("\"static_hc\":true") != std::string::npos)
                          || (m.find("\"hc_fmt\":\"static\"") != std::string::npos);
            mxf4_dense_1t  = (m.find("\"dense_fmt\":\"mxf4_1t\"") != std::string::npos);
        }
        const auto& s = rt.shape;
        const int H = s.hidden_size;
        const int V = s.vocab_size;
        const int C_qkv = 2 * s.gdn_k_heads * s.gdn_head_dim + s.gdn_v_heads * s.gdn_head_dim;
        const int C_z   = s.gdn_v_heads * s.gdn_head_dim;
        max_batch_cap = std::max(max_batch_T, max_tc_prefill_T);
        max_seq_cap   = max_seq_tokens;
        max_idx_blocks = (max_seq_tokens + 3) / 4;
        idx_raw_ring_cap = 32;
        while (idx_raw_ring_cap < max_batch_cap + 8) idx_raw_ring_cap <<= 1;
        idx_raw_ring_mask = idx_raw_ring_cap - 1;

        // Configure 5 aligned DMTP tap layers (L7, L15, L23, L31, L39 for 40L; scaled proportionally for mini models!)
        if (!tap_config_explicit_) {
            if (s.n_layers == 40) {
                tap_layers = {7, 15, 23, 31, 39};
            } else {
                for (int k = 0; k < 5; ++k) {
                    tap_layers[k] = std::min(s.n_layers - 1, ((k + 1) * s.n_layers) / 5);
                }
            }
        }

        auto t_load_0 = std::chrono::steady_clock::now();
        std::vector<OptcTensorUploadJob> bulk_jobs;
        uint8_t* d_contig_weight_base = nullptr;
        uint64_t contig_fstart        = 0ULL;
        size_t   contig_payload_bytes = 0ULL;
        bool     use_contig_fast_boot = false;
        if (on_contiguous_weights_ready && !verify) {
            const auto& hdr = rd.header();
            if (hdr.total_file_bytes > hdr.data_offset && (hdr.data_offset % kOptcAlign) == 0) {
                contig_fstart        = hdr.data_offset;
                contig_payload_bytes = static_cast<size_t>(hdr.total_file_bytes - hdr.data_offset);
                d_contig_weight_base = rt.arena.alloc_typed<uint8_t>(contig_payload_bytes);
                use_contig_fast_boot = true;
            }
        }
        if (!use_contig_fast_boot) {
            bulk_jobs.reserve(rd.header().tensor_count);
        }

        auto queue_tensor = [&](const std::string& name) -> void* {
            const auto& e = rd.entry(name);
            if (use_contig_fast_boot) {
                if (e.data_offset < contig_fstart ||
                    (e.data_offset - contig_fstart) + e.nbytes > contig_payload_bytes) {
                    throw std::runtime_error("OptcEngine::load_optc: tensor out of contiguous range: " + name);
                }
                return d_contig_weight_base + static_cast<size_t>(e.data_offset - contig_fstart);
            }
            void* d_ptr = rt.arena.alloc_typed<uint8_t>(static_cast<size_t>(e.nbytes));
            bulk_jobs.push_back(OptcTensorUploadJob{
                e.data_offset, e.nbytes, d_ptr, e.fnv1a_64, name
            });
            return d_ptr;
        };
        auto queue_f32  = [&](const std::string& n) { return static_cast<const float*>(queue_tensor(n)); };
        auto queue_bf16 = [&](const std::string& n) { return static_cast<const __nv_bfloat16*>(queue_tensor(n)); };
        auto queue_u8   = [&](const std::string& n) { return static_cast<const uint8_t*>(queue_tensor(n)); };
        auto queue_i8   = [&](const std::string& n) { return static_cast<const int8_t*>(queue_tensor(n)); };
        auto queue_u16  = [&](const std::string& n) { return static_cast<const uint16_t*>(queue_tensor(n)); };
        auto queue_u32  = [&](const std::string& n) { return static_cast<const uint32_t*>(queue_tensor(n)); };
        auto queue_u64  = [&](const std::string& n) { return static_cast<const uint64_t*>(queue_tensor(n)); };
        auto queue_f16  = [&](const std::string& n) { return static_cast<const __half*>(queue_tensor(n)); };

        auto load_h64_linear_fast = [&](const std::string& prefix, int N, int K) -> H64Int6WeightView {
            H64Int6WeightView v;
            v.N = N; v.K = K;
            if (rd.has(prefix + ".fp8")) {
                v.fp8    = queue_u8(prefix + ".fp8");
                v.fp8_sc = queue_f32(prefix + ".sc");
            } else if (rd.has(prefix + ".q4")) {
                v.q4 = queue_u64(prefix + ".q4");
                v.s1 = queue_u8(prefix + ".s1");
                v.s2 = queue_f32(prefix + ".s2");
            } else if (rd.has(prefix + ".q8")) {
                v.q8 = queue_i8(prefix + ".q8");
                v.sc = queue_f16(prefix + ".sc");
            } else {
                v.qlo = queue_u32(prefix + ".qlo");
                v.qhi = queue_u16(prefix + ".qhi");
                v.sc  = queue_f16(prefix + ".sc");
            }
            return v;
        };
        auto load_nvfp4_moe_fast = [&](const std::string& prefix) -> Nvfp4ExpertBankView {
            Nvfp4ExpertBankView v;
            v.w_gate = queue_bf16(prefix + ".gate.weight");
            v.wg_q4  = queue_u64(prefix + ".experts.w_gate.q4");
            v.wg_s1  = queue_u8(prefix + ".experts.w_gate.s1");
            v.wg_s2  = queue_f32(prefix + ".experts.w_gate.s2");
            v.wu_q4  = queue_u64(prefix + ".experts.w_up.q4");
            v.wu_s1  = queue_u8(prefix + ".experts.w_up.s1");
            v.wu_s2  = queue_f32(prefix + ".experts.w_up.s2");
            v.wd_q4  = queue_u64(prefix + ".experts.w_down.q4");
            v.wd_s1  = queue_u8(prefix + ".experts.w_down.s1");
            v.wd_s2  = queue_f32(prefix + ".experts.w_down.s2");
            return v;
        };
        auto load_lm_head_fast = [&](const std::string& prefix, int V_dim, int H_dim) -> LmHeadInt6View {
            LmHeadInt6View v;
            v.V = V_dim; v.H = H_dim;
            v.qlo = queue_u32(prefix + ".qlo");
            v.qhi = queue_u16(prefix + ".qhi");
            v.sc  = queue_f16(prefix + ".sc");
            return v;
        };

        auto has_hc_mat = [&](const std::string& pfx, const std::string& key) -> bool {
            return rd.has(pfx + ".w_" + key + ".fp8")
                || rd.has(pfx + ".w_" + key + ".q4") || rd.has(pfx + "." + key + ".q4")
                || rd.has(pfx + ".w_" + key + ".q8")
                || rd.has(pfx + ".w_" + key);
        };
        auto load_hc_mat = [&](const std::string& pfx, const std::string& key) -> HcMatrixView {
            HcMatrixView v;
            const std::string wname = pfx + ".w_" + key;
            const std::string sname = pfx + "." + key;
            if (rd.has(wname + ".fp8")) {
                v.fp8    = queue_u8(wname + ".fp8");
                v.fp8_sc = queue_f32(wname + ".sc");
            } else if (rd.has(wname + ".q4")) {
                v.q4 = queue_u32(wname + ".q4");
                v.s1 = queue_u8(wname + ".s1");
                v.s2 = queue_f32(wname + ".s2");
            } else if (rd.has(sname + ".q4")) {
                v.q4 = queue_u32(sname + ".q4");
                v.s1 = queue_u8(sname + ".s1");
                v.s2 = queue_f32(sname + ".s2");
            } else if (rd.has(wname + ".q8")) {
                v.q8 = queue_i8(wname + ".q8");
                v.sc = queue_f32(wname + ".sc");
            } else if (rd.has(wname)) {
                v.bf16 = queue_bf16(wname);
            }
            return v;
        };

        embed_tokens = queue_bf16("embed_tokens.weight");
        if (rd.has("final_norm.weight")) final_norm_w = queue_f32("final_norm.weight");
        final_hc_static_gate = nullptr;
        final_hc_gate_scalar = false;
        final_hc_is_static   = false;
        if (has_hc_mat("final_hc", "down")) {
            final_hc_gamma = queue_f32("final_hc.gamma");
            final_hc_down  = load_hc_mat("final_hc", "down");
            final_hc_up    = load_hc_mat("final_hc", "up");
            has_nvfp4_hc   = has_nvfp4_hc || (final_hc_down.is_nvfp4() && final_hc_up.is_nvfp4());
            has_fp8_hc     = has_fp8_hc   || (final_hc_down.is_fp8()   && final_hc_up.is_fp8());
        } else if (rd.has("final_hc.hc_static_gate") || (static_hc_meta && rd.has("final_hc.gamma"))) {
            final_hc_gamma = queue_f32("final_hc.gamma");
            if (rd.has("final_hc.hc_static_gate")) {
                final_hc_static_gate = queue_f32("final_hc.hc_static_gate");
                final_hc_gate_scalar = (rd.entry("final_hc.hc_static_gate").nbytes == 4 * sizeof(float));
            }
            final_hc_is_static = true;
        }
        if (rd.has("ple.key_proj.weight")) {
            ple.enabled    = true;
            ple.embed_dim  = static_cast<int>(rd.entry("ple.key_proj.weight").shape[1]);
            ple.key_proj   = queue_bf16("ple.key_proj.weight");
            ple.val_proj   = queue_bf16("ple.value_proj.weight");
            ple.norm_key   = queue_f32("ple.norm_key.weight");
            ple.norm_query = queue_f32("ple.norm_query.weight");
            ple.norm_conv  = queue_f32("ple.norm_conv.weight");
            ple.conv_w     = queue_bf16("ple.conv_w");
            if (rd.has("ple.embed_table")) {
                ple.embed_table = queue_bf16("ple.embed_table");
            }
        }
        lm_head = load_lm_head_fast("lm_head", V, H);

        layers.resize(s.n_layers);
        int n_gdn = 0, n_qsa = 0;
        bool any_qsa_idx = false;
        for (int li = 0; li < s.n_layers; ++li) {
            std::string p = "layers." + std::to_string(li);
            auto& lw = layers[li];
            lw.type = s.layer_types[li];
            lw.attn_hc_gamma = queue_f32(p + ".attn_hc.gamma");
            lw.mlp_hc_gamma  = queue_f32(p + ".mlp_hc.gamma");
            if (has_hc_mat(p + ".attn_hc", "down")) {
                lw.attn_hc_down = load_hc_mat(p + ".attn_hc", "down");
                lw.attn_hc_up   = load_hc_mat(p + ".attn_hc", "up");
                lw.attn_hc_inj  = queue_bf16(p + ".attn_hc.w_inj");
                has_nvfp4_hc    = has_nvfp4_hc || lw.has_attn_hc_nvfp4();
                has_fp8_hc      = has_fp8_hc   || lw.has_attn_hc_fp8();
            } else if (rd.has(p + ".attn_hc.hc_static_gate") || rd.has(p + ".attn_hc.hc_static_inj") || static_hc_meta) {
                if (rd.has(p + ".attn_hc.hc_static_gate")) {
                    lw.attn_hc_static_gate = queue_f32(p + ".attn_hc.hc_static_gate");
                    lw.attn_hc_gate_scalar = (rd.entry(p + ".attn_hc.hc_static_gate").nbytes == 4 * sizeof(float));
                }
                if (rd.has(p + ".attn_hc.hc_static_inj")) {
                    lw.attn_hc_static_inj = queue_f32(p + ".attn_hc.hc_static_inj");
                }
                lw.attn_hc_is_static = true;
            }
            if (has_hc_mat(p + ".mlp_hc", "down")) {
                lw.mlp_hc_down = load_hc_mat(p + ".mlp_hc", "down");
                lw.mlp_hc_up   = load_hc_mat(p + ".mlp_hc", "up");
                lw.mlp_hc_inj  = queue_bf16(p + ".mlp_hc.w_inj");
                has_nvfp4_hc   = has_nvfp4_hc || lw.has_mlp_hc_nvfp4();
                has_fp8_hc     = has_fp8_hc   || lw.has_mlp_hc_fp8();
            } else if (rd.has(p + ".mlp_hc.hc_static_gate") || rd.has(p + ".mlp_hc.hc_static_inj") || static_hc_meta) {
                if (rd.has(p + ".mlp_hc.hc_static_gate")) {
                    lw.mlp_hc_static_gate = queue_f32(p + ".mlp_hc.hc_static_gate");
                    lw.mlp_hc_gate_scalar = (rd.entry(p + ".mlp_hc.hc_static_gate").nbytes == 4 * sizeof(float));
                }
                if (rd.has(p + ".mlp_hc.hc_static_inj")) {
                    lw.mlp_hc_static_inj = queue_f32(p + ".mlp_hc.hc_static_inj");
                }
                lw.mlp_hc_is_static = true;
            }
            if (lw.type == LayerType::GDN) {
                lw.gdn_qkvz     = load_h64_linear_fast(p + ".gdn.in_proj_qkvz", C_qkv + C_z, H);
                lw.gdn_out_proj = load_h64_linear_fast(p + ".gdn.out_proj", H, C_z);
                has_nvfp4_dense = has_nvfp4_dense || lw.gdn_qkvz.is_nvfp4() || lw.gdn_out_proj.is_nvfp4();
                has_fp8_dense   = has_fp8_dense   || lw.gdn_qkvz.is_fp8()   || lw.gdn_out_proj.is_fp8();
                lw.gdn_conv_w   = queue_bf16(p + ".gdn.conv_w");
                lw.gdn_a_w      = queue_bf16(p + ".gdn.in_proj_a");
                lw.gdn_b_w      = queue_bf16(p + ".gdn.in_proj_b");
                lw.gdn_A_log    = queue_f32(p + ".gdn.A_log");
                lw.gdn_dt_bias  = queue_f32(p + ".gdn.dt_bias");
                lw.gdn_norm_w   = queue_f32(p + ".gdn.norm_w");
                ++n_gdn;
            } else {
                lw.qsa_q_gate = load_h64_linear_fast(p + ".qsa.q_gate", 2 * s.qsa_q_heads * s.qsa_head_dim, H);
                lw.qsa_kv     = load_h64_linear_fast(p + ".qsa.kv", 2 * s.qsa_kv_heads * s.qsa_head_dim, H);
                lw.qsa_o_proj = load_h64_linear_fast(p + ".qsa.o_proj", H, s.qsa_q_heads * s.qsa_head_dim);
                has_nvfp4_dense = has_nvfp4_dense || lw.qsa_q_gate.is_nvfp4() || lw.qsa_kv.is_nvfp4() || lw.qsa_o_proj.is_nvfp4();
                has_fp8_dense   = has_fp8_dense   || lw.qsa_q_gate.is_fp8()   || lw.qsa_kv.is_fp8()   || lw.qsa_o_proj.is_fp8();
                lw.qsa_q_norm = queue_f32(p + ".qsa.q_norm");
                lw.qsa_k_norm = queue_f32(p + ".qsa.k_norm");
                if (rd.has(p + ".qsa.indexer.index_qk_proj.weight")) {
                    lw.qsa_idx_qk = queue_bf16(p + ".qsa.indexer.index_qk_proj.weight");
                    lw.qsa_idx_qn = queue_f32(p + ".qsa.indexer.q_layernorm.weight");
                    lw.qsa_idx_kn = queue_f32(p + ".qsa.indexer.k_layernorm.weight");
                    any_qsa_idx = true;
                }
                ++n_qsa;
            }
            lw.moe            = load_nvfp4_moe_fast(p + ".mlp");
            lw.shared_gate_up = load_h64_linear_fast(p + ".mlp.shared_gate_up", 2 * s.shared_intermediate, H);
            lw.shared_down    = load_h64_linear_fast(p + ".mlp.shared_down", H, s.shared_intermediate);
            has_nvfp4_dense   = has_nvfp4_dense || lw.shared_gate_up.is_nvfp4() || lw.shared_down.is_nvfp4();
            has_fp8_dense     = has_fp8_dense   || lw.shared_gate_up.is_fp8()   || lw.shared_down.is_fp8();
            if (rd.has(p + ".mlp.shared_expert_gate.weight")) {
                lw.shared_expert_gate = queue_bf16(p + ".mlp.shared_expert_gate.weight");
            }
        }

        // Wave T1 / Z5: Notify optional overlap hook once weight device pointers (`embed_tokens`, `lm_head`) are ready.
        // In Wave Z5 contiguous IOCP fast-boot mode, skip legacy OptcCudaBulkUploader and launch zero-copy
        // streaming IMMEDIATELY via `on_contiguous_weights_ready` so NVMe->VRAM streaming + pinned-ring alloc
        // overlap 100% with runtime KV/scratch arena alloc, cudaMemset, h_io_packed alloc, reset_state(), and tokenizer!
        auto t_upload_0 = std::chrono::steady_clock::now();
        if (on_load_weights_planned) {
            auto cb = std::move(on_load_weights_planned);
            on_load_weights_planned = nullptr;
            cb();
        }
        if (use_contig_fast_boot && on_contiguous_weights_ready) {
            auto cb = std::move(on_contiguous_weights_ready);
            on_contiguous_weights_ready = nullptr;
            cb(d_contig_weight_base, contig_payload_bytes, contig_fstart);
        }
        if (!use_contig_fast_boot) {
            const auto upload_stats = OptcCudaBulkUploader::upload_all(rd, std::move(bulk_jobs), verify, st_main);
            auto t_upload_1 = std::chrono::steady_clock::now();
            if (optc_env_bool("OPTC_LOAD_PROFILE", false)) {
                const double plan_ms = std::chrono::duration<double, std::milli>(t_upload_0 - t_load_0).count();
                const double up_ms   = std::chrono::duration<double, std::milli>(t_upload_1 - t_upload_0).count();
                const double gbps    = (up_ms > 0.0) ? (static_cast<double>(upload_stats.total_bytes) / (up_ms * 1e6)) : 0.0;
                std::fprintf(stderr,
                    "[OptcEngine::load_optc] tensors=%zu bytes=%.2f MiB plan=%.1f ms upload=%.1f ms (%.2f GB/s) "
                    "batches=%zu dma=%zu thr=%zu slots=%zux%zuMiB direct=%d mmap=%d verify=%d\n",
                    upload_stats.tensor_count,
                    upload_stats.total_bytes / (1024.0 * 1024.0),
                    plan_ms, up_ms, gbps,
                    upload_stats.batch_count, upload_stats.dma_copies,
                    upload_stats.n_threads, upload_stats.n_slots, upload_stats.slot_bytes >> 20,
                    upload_stats.used_direct_io ? 1 : 0, upload_stats.used_mmap ? 1 : 0, verify ? 1 : 0);
            }
        }

        // Build O(1) pass-indexed GDN/QSA state slot tables (exact 0-extra-slot identity when loop_depth <= 1!)
        const bool loop_active = loop_enabled();
        base_n_gdn = n_gdn;
        base_n_qsa = n_qsa;
        core_n_gdn = 0;
        core_n_qsa = 0;
        gdn_base_slot.assign(static_cast<size_t>(s.n_layers), -1);
        qsa_base_slot.assign(static_cast<size_t>(s.n_layers), -1);
        core_gdn_rank.assign(static_cast<size_t>(s.n_layers), -1);
        core_qsa_rank.assign(static_cast<size_t>(s.n_layers), -1);
        {
            int gi0 = 0, qi0 = 0;
            for (int li = 0; li < s.n_layers; ++li) {
                if (layers[li].type == LayerType::GDN) gdn_base_slot[static_cast<size_t>(li)] = gi0++;
                else                                   qsa_base_slot[static_cast<size_t>(li)] = qi0++;
            }
        }
        if (loop_active) {
            const auto& lcfg = loop_adapter->config();
            if (lcfg.core_start < 0 || lcfg.core_end > s.n_layers || lcfg.core_start >= lcfg.core_end) {
                throw std::runtime_error(
                    "OptcEngine::load_optc: LoopAdapter core [" + std::to_string(lcfg.core_start) + ", " +
                    std::to_string(lcfg.core_end) + ") out of bounds for n_layers=" + std::to_string(s.n_layers));
            }
            if (lcfg.hc_count != s.hc_count || lcfg.hidden_size != s.hidden_size) {
                throw std::runtime_error(
                    "OptcEngine::load_optc: LoopAdapter stream width mismatch (adapter " +
                    std::to_string(lcfg.hc_count) + "x" + std::to_string(lcfg.hidden_size) +
                    " vs model " + std::to_string(s.hc_count) + "x" + std::to_string(s.hidden_size) + ")");
            }
            for (int li = lcfg.core_start; li < lcfg.core_end; ++li) {
                if (layers[li].type == LayerType::GDN) core_gdn_rank[static_cast<size_t>(li)] = core_n_gdn++;
                else                                   core_qsa_rank[static_cast<size_t>(li)] = core_n_qsa++;
            }
        }
        const int extra_loop_passes = loop_active ? (loop_depth - 1) : 0;
        const int n_gdn_slots = base_n_gdn + extra_loop_passes * core_n_gdn;
        const int n_qsa_slots = base_n_qsa + extra_loop_passes * core_n_qsa;
        qsa_layer_of_slot.assign(static_cast<size_t>(n_qsa_slots), -1);
        for (int li = 0; li < s.n_layers; ++li) {
            if (layers[li].type == LayerType::QSA) {
                qsa_layer_of_slot[static_cast<size_t>(qsa_slot_of(li, 0))] = li;
            }
        }
        if (loop_active) {
            const int c0 = loop_adapter->core_start();
            const int c1 = loop_adapter->core_end();
            for (int pass = 1; pass < loop_depth; ++pass) {
                for (int li = c0; li < c1; ++li) {
                    if (layers[li].type == LayerType::QSA) {
                        qsa_layer_of_slot[static_cast<size_t>(qsa_slot_of(li, pass))] = li;
                    }
                }
            }
        }

        // Allocate recurrent GDN states (contiguous for 1-launch Zero-Replay commit!) + 512-tok PagedKV + Indexer + PLE states
        gdn_S.resize(n_gdn_slots);
        gdn_conv.resize(n_gdn_slots);
        const size_t gdn_s_elems = static_cast<size_t>(s.gdn_v_heads) * s.gdn_head_dim * s.gdn_head_dim;
        const size_t gdn_c_elems = static_cast<size_t>(C_qkv) * 3;
        spec_T_cap = std::max(16, std::min(max_batch_cap, 64));
        has_causal_ema_router_ = false;
        router_ema_rho_host.clear();
        router_ema_gamma_host.clear();
        d_router_ema_state = nullptr;
        d_router_ema_spec  = nullptr;
        if (!optc_env_bool("OPTC_DISABLE_CAUSAL_EMA_ROUTER", false) &&
            rt.load_optional_causal_ema_router(rd, router_ema_rho_host, router_ema_gamma_host, verify)) {
            spec_ema_T_cap     = std::max(32, spec_T_cap);
            d_router_ema_state = rt.arena.alloc_typed<float>(static_cast<size_t>(s.n_layers) * s.n_experts);
            d_router_ema_spec  = rt.arena.alloc_typed<float>(static_cast<size_t>(s.n_layers) * spec_ema_T_cap * s.n_experts);
            has_causal_ema_router_ = true;
        }
        if (n_gdn_slots > 0) {
            gdn_S_all     = rt.arena.alloc_typed<float>(static_cast<size_t>(n_gdn_slots) * gdn_s_elems);
            dGdnSpecSMid  = rt.arena.alloc_typed<float>(gdn_s_elems); // 2.0 MiB shared across all GDN layers (L2-hot ping-pong A!)
            dGdnSpecSMid2 = rt.arena.alloc_typed<float>(gdn_s_elems); // 2.0 MiB shared across all GDN layers (L2-hot ping-pong B!)
            gdn_conv_all = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_gdn_slots) * gdn_c_elems);
            const size_t C_k_sz = static_cast<size_t>(s.gdn_k_heads) * s.gdn_head_dim;
            const size_t C_v_sz = static_cast<size_t>(s.gdn_v_heads) * s.gdn_head_dim;
            spec_gdn_K_all       = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_gdn_slots) * spec_T_cap * C_k_sz);
            spec_gdn_V_all       = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_gdn_slots) * spec_T_cap * C_v_sz);
            spec_gdn_dec_all     = rt.arena.alloc_typed<float>(static_cast<size_t>(n_gdn_slots) * spec_T_cap * s.gdn_v_heads);
            spec_gdn_beta_all    = rt.arena.alloc_typed<float>(static_cast<size_t>(n_gdn_slots) * spec_T_cap * s.gdn_v_heads);
            spec_gdn_conv_in_all = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_gdn_slots) * spec_T_cap * C_qkv);
            // fo_gdn_*_all allocated lazily via ensure_fixed_origin_gdn() only when fixed_origin_gdn == true (-5.74 MiB 35B!)
        }
        for (int i = 0; i < n_gdn_slots; ++i) {
            gdn_S[i]    = gdn_S_all    + static_cast<size_t>(i) * gdn_s_elems;
            gdn_conv[i] = gdn_conv_all + static_cast<size_t>(i) * gdn_c_elems;
        }
        max_pages = (max_seq_tokens + 511) / 512;
        const bool use_cold_kv = (cold_kv_enabled && s.qsa_head_dim == 256 && n_qsa_slots > 0);
        const bool want_k4v4 = (k4v4_only || k4v4_only_kv);
        if (want_k4v4 && use_cold_kv) {
            throw std::invalid_argument("OptcEngine::load_optc: k4v4_only_kv is mutually exclusive with cold_kv_enabled");
        }
        k4v4_only_kv = (want_k4v4 && s.qsa_head_dim == 256 && !use_cold_kv);
        k8v8_only_kv = (!k4v4_only_kv) && ((k8v8_only || use_cold_kv) && s.qsa_head_dim == 256);
        const bool alloc_k4v4 = k4v4_only_kv;
        const bool alloc_k8v8 = (!alloc_k4v4) && (s.qsa_head_dim == 256) && (max_tc_prefill_T >= 32 || force_k8v8_kv || k8v8_only_kv);
        vram_kv_pages = use_cold_kv ? std::max(8, (cold_kv_hot_blocks + 127) / 128) : max_pages;
        vmm_qsa_k_bf16_.clear();
        vmm_qsa_v_bf16_.clear();
        vmm_qsa_kv_.clear();
        vmm_qsa_sc_.clear();
        vmm_kv_active_ = false;
        vmm_committed_pages_ = 0;
        vmm_kv_enabled_ = optc_env_bool("OPTC_VMM_KV", true);
        const bool use_vmm_qsa = vmm_kv_enabled_ && !use_cold_kv && (n_qsa_slots > 0);
        qsa_K_pages.assign(n_qsa_slots, nullptr);
        qsa_V_pages.assign(n_qsa_slots, nullptr);
        if (!k8v8_only_kv && !k4v4_only_kv) {
            size_t page_elems = static_cast<size_t>(max_pages) * s.qsa_kv_heads * 512 * s.qsa_head_dim;
            if (use_vmm_qsa) {
                vmm_qsa_k_bf16_.resize(n_qsa_slots);
                vmm_qsa_v_bf16_.resize(n_qsa_slots);
                const size_t page_bytes = page_elems * sizeof(__nv_bfloat16);
                for (int i = 0; i < n_qsa_slots; ++i) {
                    if (!vmm_qsa_k_bf16_[i].reserve(page_bytes)) {
                        throw std::runtime_error("OptcEngine::load_optc: VMM K BF16 reserve failed: " + vmm_qsa_k_bf16_[i].last_error());
                    }
                    if (!vmm_qsa_v_bf16_[i].reserve(page_bytes)) {
                        throw std::runtime_error("OptcEngine::load_optc: VMM V BF16 reserve failed: " + vmm_qsa_v_bf16_[i].last_error());
                    }
                    qsa_K_pages[i] = vmm_qsa_k_bf16_[i].data_as<__nv_bfloat16>();
                    qsa_V_pages[i] = vmm_qsa_v_bf16_[i].data_as<__nv_bfloat16>();
                }
            } else {
                for (int i = 0; i < n_qsa_slots; ++i) {
                    qsa_K_pages[i] = rt.arena.alloc_typed<__nv_bfloat16>(page_elems);
                    qsa_V_pages[i] = rt.arena.alloc_typed<__nv_bfloat16>(page_elems);
                }
            }
        }
        qsa_KV_k8v8.clear();
        qsa_KV_k4v4.clear();
        qsa_KV_sc.clear();
        qsa_k4v4_tail_pages   = 0;
        qsa_K_tail_all        = nullptr;
        qsa_V_tail_all        = nullptr;
        qsa_tail_page_ids_all = nullptr;
        qsa_K_tail.clear();
        qsa_V_tail.clear();
        qsa_tail_page_ids.clear();
        if (alloc_k4v4) {
            qsa_KV_k4v4.resize(n_qsa_slots);
            qsa_KV_sc.resize(n_qsa_slots);
            const size_t k4_bytes  = static_cast<size_t>(vram_kv_pages) * s.qsa_kv_heads * 128 * 1024;
            const size_t sc_floats = static_cast<size_t>(vram_kv_pages) * s.qsa_kv_heads * 128 * 8;
            if (use_vmm_qsa) {
                vmm_qsa_kv_.resize(n_qsa_slots);
                vmm_qsa_sc_.resize(n_qsa_slots);
                for (int i = 0; i < n_qsa_slots; ++i) {
                    if (!vmm_qsa_kv_[i].reserve(k4_bytes)) {
                        throw std::runtime_error("OptcEngine::load_optc: VMM K4V4 reserve failed: " + vmm_qsa_kv_[i].last_error());
                    }
                    if (!vmm_qsa_sc_[i].reserve(sc_floats * sizeof(float))) {
                        throw std::runtime_error("OptcEngine::load_optc: VMM KV_sc reserve failed: " + vmm_qsa_sc_[i].last_error());
                    }
                    qsa_KV_k4v4[i] = vmm_qsa_kv_[i].data_as<uint8_t>();
                    qsa_KV_sc[i]   = vmm_qsa_sc_[i].data_as<float>();
                }
            } else {
                for (int i = 0; i < n_qsa_slots; ++i) {
                    qsa_KV_k4v4[i] = rt.arena.alloc_typed<uint8_t>(k4_bytes);
                    qsa_KV_sc[i]   = rt.arena.alloc_typed<float>(sc_floats);
                }
            }
            // Wave Z5: Allocate Rolling FP16 KV Tail ONLY when k4v4_only_kv == true (20 MiB @ tp=2; 0 B K8V8 impact!)
            const char* tp_env = std::getenv("OPTC_K4V4_TAIL_PAGES");
            const bool tp_explicit = (tp_env != nullptr && tp_env[0] != '\0');
            int want_tp = tp_explicit ? std::atoi(tp_env) : kernels::qsa_k4v4::kDefaultTailPages;
            if (want_tp <= 0) want_tp = 0;
            else if (want_tp == 1) want_tp = 1;
            else if (want_tp <= 2) want_tp = 2;
            else want_tp = 4;
            if (want_tp > 0 && n_qsa_slots > 0) {
                if (!tp_explicit) {
                    const size_t rem_b = (rt.arena.capacity_bytes() > rt.arena.used_bytes())
                        ? (rt.arena.capacity_bytes() - rt.arena.used_bytes()) : 0ULL;
                    const size_t need2 = static_cast<size_t>(n_qsa_slots) * 2ULL * s.qsa_kv_heads * 512ULL * s.qsa_head_dim * sizeof(__half) * 2ULL;
                    const size_t need1 = static_cast<size_t>(n_qsa_slots) * 1ULL * s.qsa_kv_heads * 512ULL * s.qsa_head_dim * sizeof(__half) * 2ULL;
                    if (want_tp >= 2 && rem_b < need2 + (96ULL << 20)) want_tp = 1;
                    if (want_tp == 1 && rem_b < need1 + (64ULL << 20)) want_tp = 0;
                }
                if (want_tp > 0) {
                    qsa_k4v4_tail_pages = want_tp;
                    const size_t per_layer_elems = static_cast<size_t>(want_tp) * s.qsa_kv_heads * 512ULL * s.qsa_head_dim;
                    qsa_K_tail_all        = rt.arena.alloc_typed<__half>(static_cast<size_t>(n_qsa_slots) * per_layer_elems);
                    qsa_V_tail_all        = rt.arena.alloc_typed<__half>(static_cast<size_t>(n_qsa_slots) * per_layer_elems);
                    qsa_tail_page_ids_all = rt.arena.alloc_typed<int32_t>(static_cast<size_t>(n_qsa_slots) * kernels::qsa_k4v4::kMaxTailPages);
                    qsa_K_tail.resize(n_qsa_slots);
                    qsa_V_tail.resize(n_qsa_slots);
                    qsa_tail_page_ids.resize(n_qsa_slots);
                    for (int i = 0; i < n_qsa_slots; ++i) {
                        qsa_K_tail[i]        = qsa_K_tail_all + static_cast<size_t>(i) * per_layer_elems;
                        qsa_V_tail[i]        = qsa_V_tail_all + static_cast<size_t>(i) * per_layer_elems;
                        qsa_tail_page_ids[i] = qsa_tail_page_ids_all + static_cast<size_t>(i) * kernels::qsa_k4v4::kMaxTailPages;
                    }
                }
            }
        } else if (alloc_k8v8) {
            qsa_KV_k8v8.resize(n_qsa_slots);
            qsa_KV_sc.resize(n_qsa_slots);
            const size_t k8_bytes  = static_cast<size_t>(vram_kv_pages) * s.qsa_kv_heads * 128 * 2048;
            const size_t sc_floats = static_cast<size_t>(vram_kv_pages) * s.qsa_kv_heads * 128 * 8;
            if (use_vmm_qsa) {
                vmm_qsa_kv_.resize(n_qsa_slots);
                vmm_qsa_sc_.resize(n_qsa_slots);
                for (int i = 0; i < n_qsa_slots; ++i) {
                    if (!vmm_qsa_kv_[i].reserve(k8_bytes)) {
                        throw std::runtime_error("OptcEngine::load_optc: VMM K8V8 reserve failed: " + vmm_qsa_kv_[i].last_error());
                    }
                    if (!vmm_qsa_sc_[i].reserve(sc_floats * sizeof(float))) {
                        throw std::runtime_error("OptcEngine::load_optc: VMM KV_sc reserve failed: " + vmm_qsa_sc_[i].last_error());
                    }
                    qsa_KV_k8v8[i] = vmm_qsa_kv_[i].data_as<uint8_t>();
                    qsa_KV_sc[i]   = vmm_qsa_sc_[i].data_as<float>();
                }
            } else {
                for (int i = 0; i < n_qsa_slots; ++i) {
                    qsa_KV_k8v8[i] = rt.arena.alloc_typed<uint8_t>(k8_bytes);
                    qsa_KV_sc[i]   = rt.arena.alloc_typed<float>(sc_floats);
                }
            }
        }
        if (use_vmm_qsa && (!vmm_qsa_k_bf16_.empty() || !vmm_qsa_kv_.empty())) {
            vmm_kv_active_ = true;
            if (!ensure_vmm_kv_committed(1, st_main)) {
                throw std::runtime_error("OptcEngine::load_optc: initial VMM KV commit(1) failed");
            }
        }
        cold_kv.reset();
        if (use_cold_kv) {
            cold_kv = std::make_unique<ColdKvStore>();
            cold_kv->init(n_qsa_slots, s.qsa_kv_heads, max_seq_tokens, vram_kv_pages * 128, std::max(64, max_batch_cap));
        }
        d_qsa_repack_descs = nullptr;
        n_qsa_repack_descs = 0;
        qsa_idx_K_defect.clear();
        qsa_defect_descs.clear();
        d_defect_cb_enc_f16 = nullptr;
        d_defect_cb_rope_s_f16 = nullptr;
        d_defect_cb_nope_i8x2 = nullptr;
        d_qsa_defect_repack_descs = nullptr;
        n_qsa_defect_repack_descs = 0;
        use_defect_kidx_z2 = false;
        if (any_qsa_idx) {
            qsa_idx_K_raw.resize(n_qsa_slots);
            for (int i = 0; i < n_qsa_slots; ++i) {
                qsa_idx_K_raw[i] = rt.arena.alloc_typed<float>(static_cast<size_t>(idx_raw_ring_cap) * s.idx_head_dim);
            }
            // Wave Z2b: Enable DEFECT-K_idx when a DKB1 codebook is provided (CLI or OPTC_DEFECT_KIDX_CODEBOOK)
            // and OPTC_DEFECT_KIDX_Z2 is not explicitly disabled (=0).
            std::string cb_path = defect_kidx_codebook_path_;
            if (cb_path.empty()) {
                if (const char* env_cb = std::getenv("OPTC_DEFECT_KIDX_CODEBOOK")) {
                    if (env_cb[0] != '\0') cb_path = env_cb;
                }
            }
            if (!cb_path.empty() && !kernels::optc_defect_kidx_z2_env_explicit_off() && s.idx_head_dim == 128) {
                std::ifstream f(cb_path, std::ios::binary);
                if (!f) {
                    throw std::runtime_error("DEFECT-K_idx: cannot open codebook file: " + cb_path);
                }
                char magic[4] = {};
                uint32_t hdr_u[6] = {};
                float hdr_f[3] = {};
                uint32_t tc = 0, mlc = 0, res[4] = {};
                f.read(magic, 4);
                f.read(reinterpret_cast<char*>(hdr_u), sizeof(hdr_u));
                f.read(reinterpret_cast<char*>(hdr_f), sizeof(hdr_f));
                f.read(reinterpret_cast<char*>(&tc), sizeof(uint32_t));
                f.read(reinterpret_cast<char*>(&mlc), sizeof(uint32_t));
                f.read(reinterpret_cast<char*>(res), sizeof(res));
                if (!f || std::memcmp(magic, "DKB1", 4) != 0 || hdr_u[0] != 1u) {
                    throw std::runtime_error("DEFECT-K_idx: invalid DKB1 header in " + cb_path);
                }
                const uint32_t cb_layers = hdr_u[1];
                const uint32_t cb_d_idx  = hdr_u[2];
                const uint32_t cb_n_rot  = hdr_u[3];
                const uint32_t cb_pairs  = hdr_u[4];
                const float    cb_bpe    = hdr_f[1];
                const float    cb_theta  = hdr_f[2];
                if (cb_layers != static_cast<uint32_t>(n_qsa_slots) || cb_d_idx != 128u || cb_n_rot != 64u || cb_pairs != 64u) {
                    throw std::runtime_error("DEFECT-K_idx: codebook shape mismatch with model QSA indexer");
                }
                if (std::fabs(cb_theta - s.rope_theta) > 1e-3f * std::max(1.0f, std::fabs(s.rope_theta))) {
                    throw std::runtime_error("DEFECT-K_idx: codebook rope_theta mismatch with model");
                }
                struct DkbLayerTmp {
                    uint32_t blk_bytes = 0, n_cent = 0, cb_off = 0;
                    float layer_max_abs = 0.0f;
                    std::array<uint8_t, 64> pair_bits{};
                };
                std::vector<DkbLayerTmp> ly_tmp(cb_layers);
                std::vector<uint32_t> dummy_meta(64);
                uint64_t sum_cent = 0;
                for (uint32_t l = 0; l < cb_layers; ++l) {
                    f.read(reinterpret_cast<char*>(&ly_tmp[l].blk_bytes), 4);
                    f.read(reinterpret_cast<char*>(&ly_tmp[l].n_cent), 4);
                    f.read(reinterpret_cast<char*>(&ly_tmp[l].cb_off), 4);
                    f.read(reinterpret_cast<char*>(&ly_tmp[l].layer_max_abs), 4);
                    f.read(reinterpret_cast<char*>(ly_tmp[l].pair_bits.data()), 64);
                    f.read(reinterpret_cast<char*>(dummy_meta.data()), 64 * 4);
                    if (!f) throw std::runtime_error("DEFECT-K_idx: truncated DKB1 layer table");
                    for (int p = 0; p < 64; ++p) {
                        if (ly_tmp[l].pair_bits[p] > 4u) {
                            throw std::runtime_error("DEFECT-K_idx V5 requires all pair_bits <= 4 (fit with --uniform-4b / --max-bits 4)");
                        }
                    }
                    sum_cent += ly_tmp[l].n_cent;
                }
                if (sum_cent != static_cast<uint64_t>(tc)) {
                    throw std::runtime_error("DEFECT-K_idx: centroid count mismatch in DKB1");
                }
                std::vector<float2> centroids(tc);
                f.read(reinterpret_cast<char*>(centroids.data()), static_cast<std::streamsize>(tc * sizeof(float2)));
                if (!f) throw std::runtime_error("DEFECT-K_idx: truncated DKB1 centroid payload");

                std::vector<__half2>  h_enc(static_cast<size_t>(cb_layers) * 1024u, __floats2half2_rn(60000.0f, 60000.0f));
                std::vector<__half2>  h_rope(static_cast<size_t>(cb_layers) * 512u, __floats2half2_rn(0.0f, 0.0f));
                std::vector<uint16_t> h_nope(static_cast<size_t>(cb_layers) * 512u, 0u);
                std::vector<float>    layer_k_sc(cb_layers, 1.0f);
                for (uint32_t l = 0; l < cb_layers; ++l) {
                    const auto& ly = ly_tmp[l];
                    float max_v = 1e-6f;
                    uint32_t cur = 0;
                    for (int p = 0; p < 64; ++p) {
                        const uint32_t nc = 1u << ly.pair_bits[p];
                        if (ly.cb_off + cur + nc > tc) {
                            throw std::runtime_error("DEFECT-K_idx: centroid offset out of bounds");
                        }
                        for (uint32_t k = 0; k < nc; ++k) {
                            const float2 pt = centroids[ly.cb_off + cur + k];
                            if (p < 32) max_v = std::max(max_v, std::hypot(pt.x, pt.y));
                            else        max_v = std::max(max_v, std::max(std::fabs(pt.x), std::fabs(pt.y)));
                        }
                        cur += nc;
                    }
                    const float lsc = std::max(max_v / 126.5f, 1e-8f);
                    const float inv_sc = 1.0f / lsc;
                    layer_k_sc[l] = lsc;
                    cur = 0;
                    for (int p = 0; p < 64; ++p) {
                        const uint32_t nc = 1u << ly.pair_bits[p];
                        for (uint32_t k = 0; k < nc; ++k) {
                            const float2 pt = centroids[ly.cb_off + cur + k];
                            h_enc[static_cast<size_t>(l) * 1024u + p * 16 + k] = __floats2half2_rn(pt.x, pt.y);
                            if (p < 32) {
                                h_rope[static_cast<size_t>(l) * 512u + p * 16 + k] = __floats2half2_rn(pt.x * inv_sc, pt.y * inv_sc);
                            } else {
                                const int qx = static_cast<int>(std::lrintf(std::max(-127.0f, std::min(127.0f, pt.x * inv_sc))));
                                const int qy = static_cast<int>(std::lrintf(std::max(-127.0f, std::min(127.0f, pt.y * inv_sc))));
                                h_nope[static_cast<size_t>(l) * 512u + (p - 32) * 16 + k] = static_cast<uint16_t>((qx & 0xFF) | ((qy & 0xFF) << 8));
                            }
                        }
                        cur += nc;
                    }
                }
                d_defect_cb_enc_f16    = rt.arena.alloc_typed<__half2>(h_enc.size());
                d_defect_cb_rope_s_f16 = rt.arena.alloc_typed<__half2>(h_rope.size());
                d_defect_cb_nope_i8x2  = rt.arena.alloc_typed<uint16_t>(h_nope.size());
                OPTC_CK(cudaMemcpy(d_defect_cb_enc_f16, h_enc.data(), h_enc.size() * sizeof(__half2), cudaMemcpyHostToDevice));
                OPTC_CK(cudaMemcpy(d_defect_cb_rope_s_f16, h_rope.data(), h_rope.size() * sizeof(__half2), cudaMemcpyHostToDevice));
                OPTC_CK(cudaMemcpy(d_defect_cb_nope_i8x2, h_nope.data(), h_nope.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

                qsa_defect_descs.resize(n_qsa_slots);
                qsa_idx_K_defect.resize(n_qsa_slots);
                const size_t def_buf_bytes = kernels::defect_kidx_buf_bytes(max_idx_blocks);
                for (int i = 0; i < n_qsa_slots; ++i) {
                    qsa_idx_K_defect[i] = rt.arena.alloc_typed<uint8_t>(def_buf_bytes);
                    qsa_defect_descs[i].cb_enc_f16    = d_defect_cb_enc_f16 + static_cast<size_t>(i) * 1024u;
                    qsa_defect_descs[i].cb_rope_s_f16 = d_defect_cb_rope_s_f16 + static_cast<size_t>(i) * 512u;
                    qsa_defect_descs[i].cb_nope_i8x2  = d_defect_cb_nope_i8x2 + static_cast<size_t>(i) * 512u;
                    qsa_defect_descs[i].blk_bytes     = 32u;
                    qsa_defect_descs[i].layer_k_sc    = layer_k_sc[static_cast<size_t>(i)];
                    qsa_defect_descs[i].rope_theta    = s.rope_theta;
                }
                std::vector<kernels::DefectKidxRepackSlotDesc> h_def_descs;
                h_def_descs.reserve(static_cast<size_t>(n_qsa_slots));
                for (int qi = 0; qi < n_qsa_slots; ++qi) {
                    const int li = qsa_layer_of_slot[static_cast<size_t>(qi)];
                    if (li >= 0 && layers[li].qsa_idx_qk != nullptr) {
                        kernels::DefectKidxRepackSlotDesc d{};
                        d.k_raw    = qsa_idx_K_raw[qi];
                        d.k_norm   = layers[li].qsa_idx_kn;
                        d.k_defect = qsa_idx_K_defect[qi];
                        d.desc     = qsa_defect_descs[qi];
                        h_def_descs.push_back(d);
                    }
                }
                if (!h_def_descs.empty()) {
                    n_qsa_defect_repack_descs = static_cast<int>(h_def_descs.size());
                    d_qsa_defect_repack_descs = rt.arena.alloc_typed<kernels::DefectKidxRepackSlotDesc>(h_def_descs.size());
                    OPTC_CK(cudaMemcpy(
                        d_qsa_defect_repack_descs, h_def_descs.data(),
                        h_def_descs.size() * sizeof(kernels::DefectKidxRepackSlotDesc),
                        cudaMemcpyHostToDevice));
                }
                qsa_idx_K_i8.clear();
                qsa_idx_K_sc.clear();
                use_defect_kidx_z2 = true;
                use_lsa_indexer = false; // DEFECT replaces INT8 K_idx directly
                std::printf("[OPTC] DEFECT-K_idx Z2b enabled: %u QSA layers, %.3f BPE (32 B/blk SoA, %.1f MiB @ %d blks)\n",
                            cb_layers, cb_bpe, (static_cast<double>(def_buf_bytes) * n_qsa_slots) / (1024.0 * 1024.0), max_idx_blocks);
            }
            if (!use_defect_kidx_z2) {
                qsa_idx_K_i8.resize(n_qsa_slots);
                qsa_idx_K_sc.resize(n_qsa_slots);
                for (int i = 0; i < n_qsa_slots; ++i) {
                    qsa_idx_K_i8[i]  = rt.arena.alloc_typed<int32_t>(static_cast<size_t>(max_idx_blocks) * (s.idx_head_dim >> 2));
                    qsa_idx_K_sc[i]  = rt.arena.alloc_typed<float>(max_idx_blocks);
                }
                // Wave R1: Pre-populate device descriptor table ONCE at load_optc() (ZERO per-round H2D!).
                std::vector<kernels::QsaIdxRepackSlotDesc> h_descs;
                h_descs.reserve(static_cast<size_t>(n_qsa_slots));
                for (int qi = 0; qi < n_qsa_slots; ++qi) {
                    const int li = qsa_layer_of_slot[static_cast<size_t>(qi)];
                    if (li >= 0 && layers[li].qsa_idx_qk != nullptr) {
                        kernels::QsaIdxRepackSlotDesc desc{};
                        desc.k_raw  = qsa_idx_K_raw[qi];
                        desc.k_norm = layers[li].qsa_idx_kn;
                        desc.k_i8x4 = qsa_idx_K_i8[qi];
                        desc.k_sc   = qsa_idx_K_sc[qi];
                        h_descs.push_back(desc);
                    }
                }
                if (!h_descs.empty()) {
                    n_qsa_repack_descs = static_cast<int>(h_descs.size());
                    d_qsa_repack_descs = rt.arena.alloc_typed<kernels::QsaIdxRepackSlotDesc>(h_descs.size());
                    OPTC_CK(cudaMemcpy(
                        d_qsa_repack_descs, h_descs.data(),
                        h_descs.size() * sizeof(kernels::QsaIdxRepackSlotDesc),
                        cudaMemcpyHostToDevice));
                }
            }
            spec_qsa_idx_K_raw_all = rt.arena.alloc_typed<float>(static_cast<size_t>(n_qsa_slots) * spec_T_cap * s.idx_head_dim);
        }
        if (n_qsa_slots > 0) {
            const size_t C_kv_sz = static_cast<size_t>(s.qsa_kv_heads) * s.qsa_head_dim;
            spec_qsa_kv_in_all = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_qsa_slots) * spec_T_cap * 2 * C_kv_sz);
            const size_t tree_kv_layer_elems = static_cast<size_t>(std::max(kTreeVerifyMaxNodes, 32)) * C_kv_sz;
            dQsaTreeK_all = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_qsa_slots) * tree_kv_layer_elems);
            dQsaTreeV_all = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(n_qsa_slots) * tree_kv_layer_elems);
            dQsaTreeK.resize(n_qsa_slots);
            dQsaTreeV.resize(n_qsa_slots);
            for (int i = 0; i < n_qsa_slots; ++i) {
                dQsaTreeK[i] = dQsaTreeK_all + static_cast<size_t>(i) * tree_kv_layer_elems;
                dQsaTreeV[i] = dQsaTreeV_all + static_cast<size_t>(i) * tree_kv_layer_elems;
            }
        }
        dTreeCommitIo     = rt.arena.alloc_typed<TreeCommitIo>(1);
        dTreeWinNodes     = dTreeCommitIo->win;
        dTreeCommitPos    = dTreeCommitIo->commit_pos;
        dTreeWinNodesTap  = rt.arena.alloc_typed<int32_t>(kTreeVerifyMaxNodes);
        OPTC_CK(cudaMemset(dTreeCommitIo,    0, sizeof(TreeCommitIo)));
        OPTC_CK(cudaMemset(dTreeWinNodesTap, 0, kTreeVerifyMaxNodes * sizeof(int32_t)));
        if (ple.enabled) {
            dPleConvState = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(4 * H) * 12);
        }
        d_page_table = rt.arena.alloc_typed<int32_t>(max_pages);
        std::vector<int32_t> hpt(max_pages);
        for (int i = 0; i < max_pages; ++i) hpt[i] = i;
        OPTC_CK(cudaMemcpy(d_page_table, hpt.data(), max_pages * 4, cudaMemcpyHostToDevice));

        // Allocate decode & layer scratch buffers with disjoint-lifetime aliasing (Bucket B Strike 2!)
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        auto carve_ptr = [](uintptr_t& cur, size_t bytes) -> void* {
            cur = (cur + 255ULL) & ~255ULL;
            void* p = reinterpret_cast<void*>(cur);
            cur += bytes;
            return p;
        };

        const int alloc_T = max_batch_cap;
        if (loop_active) {
            loop_adapter->allocate_scratch(alloc_T);
        }
        rt.allocate_decode_scratch(std::max(12, alloc_T), 8, V, std::max(32, spec_T_cap));
        // Wave 9B (WT-9B): Flat Split-M LJF Tile Table (~3.8 KB for T<=64, K<=8, E<=256 -> max_tiles<=272)
        if (rt.scratch.moe_mxf4_dec_ws.y_f32 != nullptr) {
            constexpr int kMaxSplitMTiles = 320;
            rt.scratch.moe_mxf4_dec_ws.tile_exp   = rt.arena.alloc_typed<int32_t>(kMaxSplitMTiles);
            rt.scratch.moe_mxf4_dec_ws.tile_m_off = rt.arena.alloc_typed<int32_t>(kMaxSplitMTiles);
            rt.scratch.moe_mxf4_dec_ws.tile_m_len = rt.arena.alloc_typed<int32_t>(kMaxSplitMTiles);
            rt.scratch.moe_mxf4_dec_ws.d_n_tiles  = rt.arena.alloc_typed<int32_t>(1);
        }
        const int C_q_all  = s.qsa_q_heads * s.qsa_head_dim;
        const int C_kv_all = s.qsa_kv_heads * s.qsa_head_dim;
        int max_proj = std::max(C_qkv + C_z, std::max(2 * C_q_all, 2 * C_kv_all));
        int max_rot  = std::max(H, std::max(C_z, C_q_all));
        if (has_nvfp4_dense) {
            rt.allocate_mxf4_dense_scratch(
                alloc_T, std::max(H, max_proj), max_rot,
                std::max(H, 2 * s.shared_intermediate), std::max(H, s.shared_intermediate));
        }
        if (has_fp8_dense) {
            rt.allocate_fp8_dense_scratch(alloc_T, max_rot, std::max(H, s.shared_intermediate));
        }
        // Wave H (#2a + #4a) + Wave Y4a: Right-size GDN v2 workspace to `T_sub` (default 2048);
        // when `OPTC_GDN_S1S2_OVERLAP_Y4` is active and `gdn_ws_T < max_tc_prefill_T`, allocate 2 ping-pong slots
        // for Q/K/V and W/P/U/G (at T_sub=2048, 2 slots = exact same VRAM footprint as single-buffered T_sub=4096!).
        const int env_gdn_tsub = kernels::optc_gdn_prefill_tsub();
        const bool will_use_gdn_v2 = (max_tc_prefill_T >= 128 && s.gdn_head_dim == 128);
        const int gdn_ws_T = (max_tc_prefill_T >= 64)
            ? ((will_use_gdn_v2 && env_gdn_tsub > 0) ? std::min(max_tc_prefill_T, std::max(128, env_gdn_tsub)) : max_tc_prefill_T)
            : 0;
        const bool want_gdn_db = will_use_gdn_v2 && kernels::optc_gdn_s1s2_overlap_y4() && (gdn_ws_T < max_tc_prefill_T);
        const int gdn_db_slots = want_gdn_db ? 2 : 1;
        const size_t gdn_qkv_slot_n = will_use_gdn_v2 ? (static_cast<size_t>(gdn_ws_T) * C_qkv) : 0;
        const size_t qsa_buf_gdn_elems = will_use_gdn_v2
            ? std::max(static_cast<size_t>(gdn_db_slots) * gdn_qkv_slot_n,
                       static_cast<size_t>(std::min(alloc_T, 128)) * (C_qkv + C_z))
            : static_cast<size_t>(alloc_T) * (C_qkv + C_z);
        const size_t qsa_buf_elems = std::max(
            qsa_buf_gdn_elems,
            static_cast<size_t>(alloc_T) * C_q_all);

        // Live-across-layer / persistent-in-step buffers (NEVER aliased!)
        dX        = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(alloc_T) * 4 * H);
        dHcDown   = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(alloc_T) * s.hc_lowrank);
        dHcInj     = rt.arena.alloc_typed<float>(static_cast<size_t>(alloc_T) * 4);
        dHcInj_alt = rt.arena.alloc_typed<float>(static_cast<size_t>(alloc_T) * 4);
        dY        = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(alloc_T) * H);
        dY_in     = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(alloc_T) * H);
        dY_sh     = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(alloc_T) * H);
        dTmp_s    = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(alloc_T) * 2 * s.shared_intermediate);
        dSw_s     = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(alloc_T) * s.shared_intermediate);
        dXrot_s   = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(alloc_T) * s.shared_intermediate);
        dInjZero  = rt.arena.alloc_typed<float>(static_cast<size_t>(alloc_T) * 4);
        dDec      = rt.arena.alloc_typed<float>(static_cast<size_t>(alloc_T) * s.gdn_v_heads);
        dBeta     = rt.arena.alloc_typed<float>(static_cast<size_t>(alloc_T) * s.gdn_v_heads);
        const size_t sk_max_N = static_cast<size_t>(std::max({2560, H, 2 * s.shared_intermediate}));
        dDenseSplitK_main = rt.arena.alloc_typed<float>(4ULL * 32ULL * sk_max_N);
        dDenseSplitK_aux  = rt.arena.alloc_typed<float>(4ULL * 32ULL * sk_max_N);
        dStreamKDenseFixup    = rt.arena.alloc_typed<float>(kernels::kH64StreamKFixupFloats);
        dStreamKDenseCounters = rt.arena.alloc_typed<uint32_t>(kernels::kH64StreamKMaxCounters);
        dMoEWorkCtr           = rt.arena.alloc_typed<uint32_t>(4);
        // Contiguous 256B-aligned packed H2D I/O slab: [TreeDeviceMeta | SampleParamsDevice | dTokIn | dPosIds | dPleRaw (| dTokIn_pre | dPosIds_pre)]
        // Wave Y1c (`OPTC_PACKED_IO_Y1`, default ON): keep 64-tok (256B) decode tok/pos slots right before dPleRaw so
        // T<=64 decode & spec-verify H2D copies shrink from 67..80 KB -> 0.5..15 KB (ZERO 64 KB dead padding!), while
        // T>64 prefill uses tail-placed dTokIn_pre / dPosIds_pre via RAII PrefillTokPosGuard!
        {
            const bool compact_io = use_packed_io_y1 && (alloc_T > 64);
            const size_t b_tm  = align256(sizeof(TreeDeviceMeta));
            const size_t b_sp  = align256(sizeof(kernels::SampleParamsDevice));
            const size_t b_tok = align256(static_cast<size_t>(compact_io ? 64 : alloc_T) * sizeof(int32_t));
            const size_t b_pos = align256(static_cast<size_t>(compact_io ? 64 : alloc_T) * sizeof(int32_t));
            const bool need_ple_raw = (ple.enabled && ple.embed_table == nullptr);
            const size_t b_ple = need_ple_raw ? align256(static_cast<size_t>(alloc_T) * std::max(ple.embed_dim, kPleEmbedDim)) : 0;
            const size_t b_tok_pre = compact_io ? align256(static_cast<size_t>(alloc_T) * sizeof(int32_t)) : 0;
            const size_t b_pos_pre = compact_io ? align256(static_cast<size_t>(alloc_T) * sizeof(int32_t)) : 0;
            io_off_tm       = 0;
            io_off_sp       = io_off_tm  + b_tm;
            static_assert(sizeof(kernels::SampleParamsDevice) <= 128, "SampleParamsDevice must fit before io_off_ple_seq");
            io_off_ple_seq  = io_off_sp  + 128;
            io_off_tok      = io_off_sp  + b_sp;
            io_off_pos      = io_off_tok + b_tok;
            io_off_ple      = io_off_pos + b_pos;
            io_off_tok_pre  = compact_io ? (io_off_ple + b_ple) : io_off_tok;
            io_off_pos_pre  = compact_io ? (io_off_tok_pre + b_tok_pre) : io_off_pos;
            io_packed_total = io_off_ple + b_ple + b_tok_pre + b_pos_pre;
            d_io_packed = rt.arena.alloc_typed<uint8_t>(io_packed_total);
            OPTC_CK(cudaMemset(d_io_packed, 0, io_packed_total));
            sync_pending_prefill_ple_io();
            if (h_io_packed) { cudaFreeHost(h_io_packed); h_io_packed = nullptr; d_io_packed_mapped = nullptr; h_ple_raw_pinned = nullptr; }
            if (h_io_packed_alt) { cudaFreeHost(h_io_packed_alt); h_io_packed_alt = nullptr; }
            d_io_packed_mapped = nullptr;
            if (use_z3_mapped_in && cudaHostAlloc(&h_io_packed, io_packed_total, cudaHostAllocMapped) == cudaSuccess) {
                void* dp_map = nullptr;
                if (cudaHostGetDevicePointer(&dp_map, h_io_packed, 0) == cudaSuccess) {
                    d_io_packed_mapped = static_cast<uint8_t*>(dp_map);
                }
            }
            if (h_io_packed == nullptr) {
                OPTC_CK(cudaHostAlloc(&h_io_packed, io_packed_total, cudaHostAllocDefault));
            }
            std::memset(h_io_packed, 0, io_packed_total);
            OPTC_CK(cudaHostAlloc(&h_io_packed_alt, io_packed_total, cudaHostAllocDefault));
            std::memset(h_io_packed_alt, 0, io_packed_total);
            dTreeMeta         = reinterpret_cast<TreeDeviceMeta*>(d_io_packed + io_off_tm);
            dTreeAncestorMask = dTreeMeta->ancestor_mask;
            dTreeParent       = dTreeMeta->parent;
            dTreeDepth        = dTreeMeta->depth;
            dTreeGdnConvTap   = dTreeMeta->gdn_conv_tap;
            dTreePleConvTap   = dTreeMeta->ple_conv_tap;
            dTreeCommittedPos = dTreeMeta->committed_pos;
            dTreeBasePos      = &dTreeMeta->base_pos;
            dTidarIdxPos      = dTreeMeta->tidar_idx_pos;
            dSampleParams     = reinterpret_cast<kernels::SampleParamsDevice*>(d_io_packed + io_off_sp);
            dPleTargetSeq     = reinterpret_cast<uint64_t*>(d_io_packed + io_off_ple_seq);
            dTokIn_dec        = reinterpret_cast<int32_t*>(d_io_packed + io_off_tok);
            dPosIds_dec       = reinterpret_cast<int32_t*>(d_io_packed + io_off_pos);
            dTokIn_pre        = reinterpret_cast<int32_t*>(d_io_packed + io_off_tok_pre);
            dPosIds_pre       = reinterpret_cast<int32_t*>(d_io_packed + io_off_pos_pre);
            dTokIn            = dTokIn_dec;
            dPosIds           = dPosIds_dec;
            dPleRaw           = need_ple_raw ? (d_io_packed + io_off_ple) : nullptr;
            h_ple_raw_pinned  = need_ple_raw ? (h_io_packed + io_off_ple) : nullptr;
            h_ple_raw_pinned_buf[0] = h_ple_raw_pinned;
            h_ple_raw_pinned_buf[1] = need_ple_raw ? (h_io_packed_alt + io_off_ple) : nullptr;
            prefill_io_pending[0] = prefill_io_pending[1] = false;
            prefill_ple_h2d_pending[0] = prefill_ple_h2d_pending[1] = false;
            prefill_ple_consumed_pending = false;
            prefill_ple_io_dirty_ = false;
            prefill_io_slot = 0;
        }
        dTokenCounts  = rt.arena.alloc_typed<int32_t>(V);
        dPenaltyTmp   = rt.arena.alloc_typed<int32_t>(64);
        dHcSplitkDone = rt.arena.alloc_typed<uint32_t>(32);
        dSplitKDone_main = rt.arena.alloc_typed<uint32_t>(256);
        dSplitKDone_aux  = rt.arena.alloc_typed<uint32_t>(256);
        dGdnVblkDone     = rt.arena.alloc_typed<uint32_t>(64);
        const int hc_prefill_done_n = std::max(64, (alloc_T + 63) / 64 + 16);
        dHcPrefillDone   = rt.arena.alloc_typed<uint32_t>(hc_prefill_done_n);
        OPTC_CK(cudaMemset(dTokenCounts, 0, static_cast<size_t>(V) * sizeof(int32_t)));
        token_counts_dirty_ = false;
        OPTC_CK(cudaMemset(dHcSplitkDone, 0, 32 * sizeof(uint32_t)));
        OPTC_CK(cudaMemset(dSplitKDone_main, 0, 256 * sizeof(uint32_t)));
        OPTC_CK(cudaMemset(dSplitKDone_aux,  0, 256 * sizeof(uint32_t)));
        OPTC_CK(cudaMemset(dGdnVblkDone,     0, 64 * sizeof(uint32_t)));
        OPTC_CK(cudaMemset(dHcPrefillDone,   0, static_cast<size_t>(hc_prefill_done_n) * sizeof(uint32_t)));
        OPTC_CK(cudaMemset(dStreamKDenseCounters, 0, kernels::kH64StreamKMaxCounters * sizeof(uint32_t)));
        OPTC_CK(cudaMemset(dMoEWorkCtr, 0, 4 * sizeof(uint32_t)));

        // Disjoint Pool A (Wave H #2a right-sized for tc_chunk=8192!):
        //   - dHcGate (HC + pq8_main/aux) + dAttnRot (HC->Attn handoff) stay non-aliased across HC/Attn
        //   - dHcNorm (HC readout ONLY) is 100% disjoint from (dTmp + dTmp2 + dQsaBuf) (GDN/QSA ONLY!)
        //   - dTmp2 sized tightly for max(QSA 2*C_kv_all BF16, GDN v2 gdn_ws_T*C_z BF16, non-v2 C_z FP32)
        //   - Layer-1 PLE runs BEFORE Layer-1 Attn HC; dPleQ is 100% disjoint from dPleGVN -> aliased (-128 MiB @ 8K)!
        const size_t b_hc_norm  = static_cast<size_t>(alloc_T) * 4 * H * sizeof(__nv_bfloat16);
        const size_t b_hc_gate  = static_cast<size_t>(alloc_T) * 4 * H * sizeof(__nv_bfloat16);
        const size_t b_tmp      = static_cast<size_t>(alloc_T) * max_proj * sizeof(__nv_bfloat16);
        const size_t b_tmp2     = std::max({
            static_cast<size_t>(alloc_T) * (2 * C_kv_all) * sizeof(__nv_bfloat16),
            static_cast<size_t>(std::max(128, gdn_ws_T)) * C_z * sizeof(__nv_bfloat16),
            static_cast<size_t>(will_use_gdn_v2 ? std::min(alloc_T, 128) : alloc_T) * C_z * sizeof(float)
        });
        const size_t b_qsa_buf  = qsa_buf_elems * sizeof(__nv_bfloat16);
        const size_t b_attn_rot = static_cast<size_t>(alloc_T) * max_rot * sizeof(__nv_bfloat16);
        const size_t attn_sub_bytes    = align256(b_tmp) + align256(b_tmp2) + align256(b_qsa_buf);
        const size_t layer_trans_bytes = align256(b_hc_gate) + align256(b_attn_rot)
                                       + std::max(align256(b_hc_norm), attn_sub_bytes);

        size_t ple_trans_bytes = 0;
        if (ple.enabled) {
            ple_trans_bytes = align256(static_cast<size_t>(alloc_T) * ple.embed_dim * sizeof(__nv_bfloat16))
                            + align256(static_cast<size_t>(alloc_T) * 4 * H * sizeof(__nv_bfloat16)) * 3
                            + align256(static_cast<size_t>(alloc_T) * H * sizeof(__nv_bfloat16));
        }
        uint8_t* pool_layer = rt.arena.alloc_typed<uint8_t>(std::max(layer_trans_bytes, ple_trans_bytes));
        {
            uintptr_t cur = reinterpret_cast<uintptr_t>(pool_layer);
            dHcGate  = static_cast<__nv_bfloat16*>(carve_ptr(cur, b_hc_gate));
            dAttnRot = static_cast<__nv_bfloat16*>(carve_ptr(cur, b_attn_rot));
            const uintptr_t sub_base = cur;
            uintptr_t cur_hc = sub_base;
            dHcNorm  = static_cast<__nv_bfloat16*>(carve_ptr(cur_hc, b_hc_norm));
            uintptr_t cur_attn = sub_base;
            dTmp     = static_cast<__nv_bfloat16*>(carve_ptr(cur_attn, b_tmp));
            dTmp2    = static_cast<__nv_bfloat16*>(carve_ptr(cur_attn, b_tmp2));
            dQsaBuf  = static_cast<__nv_bfloat16*>(carve_ptr(cur_attn, b_qsa_buf));
        }
        dHcNvfp4PrefillWs = nullptr;
        if (has_nvfp4_hc && s.hc_lowrank > 0 && alloc_T > 64) {
            const size_t need_nvfp4_ws = kernels::hc_dyn_nvfp4_workspace_bytes(alloc_T, H, s.hc_lowrank);
            if (b_hc_norm >= need_nvfp4_ws) {
                dHcNvfp4PrefillWs = dHcNorm; // Zero extra VRAM: Pool A dHcNorm is 100% disjoint during HC!
            } else {
                dHcNvfp4PrefillWs = rt.arena.alloc_typed<uint8_t>(need_nvfp4_ws);
            }
        }
        if (ple.enabled) {
            uintptr_t cur = reinterpret_cast<uintptr_t>(pool_layer);
            dPleIn  = static_cast<__nv_bfloat16*>(carve_ptr(cur, static_cast<size_t>(alloc_T) * ple.embed_dim * sizeof(__nv_bfloat16)));
            dPleKey = static_cast<__nv_bfloat16*>(carve_ptr(cur, static_cast<size_t>(alloc_T) * 4 * H * sizeof(__nv_bfloat16)));
            dPleVal = static_cast<__nv_bfloat16*>(carve_ptr(cur, static_cast<size_t>(alloc_T) * H * sizeof(__nv_bfloat16)));
            dPleGV  = static_cast<__nv_bfloat16*>(carve_ptr(cur, static_cast<size_t>(alloc_T) * 4 * H * sizeof(__nv_bfloat16)));
            dPleGVN = static_cast<__nv_bfloat16*>(carve_ptr(cur, static_cast<size_t>(alloc_T) * 4 * H * sizeof(__nv_bfloat16)));
            dPleQ   = dPleGVN; // 100% disjoint: dPleQ dead after ple_gate_value, before dPleGVN written!
            // Non-aliased small buffer [spec_T_cap, 4H] (0.50 MiB on 35B) so commit_spec_state_prefix can safely read Layer-1 PLE GVN after Layer 39!
            dPleGVN_spec = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(spec_T_cap) * 4 * H);
        }

        // Disjoint Pool B: gdn_tc_ws (right-sized to gdn_ws_T!) <-> dPm/dPl/dPo (QSA T<32) <-> moe_tc_ws (MoE T>=64) <-> idx_topk_ws!
        const int flash_dec_T = std::min(alloc_T, 32);
        const size_t b_pm = static_cast<size_t>(flash_dec_T) * s.qsa_q_heads * kernels::kQsaFlashSplits * sizeof(float);
        const size_t b_pl = b_pm;
        const size_t b_po = static_cast<size_t>(flash_dec_T) * s.qsa_q_heads * kernels::kQsaFlashSplits * s.qsa_head_dim * sizeof(float);
        const size_t pm_pl_po_bytes = align256(b_pm) + align256(b_pl) + align256(b_po);

        const size_t gdn_v2_slot_bytes = (max_tc_prefill_T >= 64 && will_use_gdn_v2)
            ? align256(kernels::gdn_ck64_v2_workspace_bytes(gdn_ws_T, s.gdn_v_heads))
            : 0;
        const size_t gdn_ws_bytes = (max_tc_prefill_T >= 64)
            ? (will_use_gdn_v2
                ? std::max(static_cast<size_t>(gdn_db_slots) * gdn_v2_slot_bytes,
                           kernels::gdn_tc_prefill_workspace_bytes(std::min(max_tc_prefill_T, 127), s.gdn_v_heads))
                : kernels::gdn_tc_prefill_workspace_bytes(max_tc_prefill_T, s.gdn_v_heads))
            : 0;
        const size_t moe_ws_bytes = (max_tc_prefill_T >= 64)
            ? rt.moe_tc_prefill_workspace_bytes(max_tc_prefill_T, 8) : 0;

        size_t idx_topk_bytes = 0;
        const int ws_T = std::min(alloc_T, 32);
        const int ws_S = 64;
        if (any_qsa_idx && max_idx_blocks > 8192) {
            idx_topk_bytes = align256(static_cast<size_t>(ws_T) * 2048 * sizeof(uint32_t))
                           + align256(static_cast<size_t>(ws_T) * 4 * sizeof(uint32_t))
                           + align256(static_cast<size_t>(ws_T) * ws_S * 2 * sizeof(uint32_t))
                           + align256(static_cast<size_t>(ws_T) * ws_S * 512 * sizeof(int32_t)) * 2;
        }

        const size_t phase_ws_bytes = std::max({pm_pl_po_bytes, gdn_ws_bytes, moe_ws_bytes, idx_topk_bytes});
        uint8_t* pool_phase = rt.arena.alloc_typed<uint8_t>(phase_ws_bytes);
        {
            uintptr_t cur = reinterpret_cast<uintptr_t>(pool_phase);
            dPm = static_cast<float*>(carve_ptr(cur, b_pm));
            dPl = static_cast<float*>(carve_ptr(cur, b_pl));
            dPo = static_cast<float*>(carve_ptr(cur, b_po));
        }
        if (max_tc_prefill_T >= 64) {
            gdn_tc_max_T         = max_tc_prefill_T;
            gdn_tc_ws_max_T      = gdn_ws_T;
            gdn_tc_ws            = pool_phase;
            gdn_tc_ws_slots      = gdn_db_slots;
            gdn_tc_ws_slot_bytes = gdn_v2_slot_bytes;
            gdn_qkv_slot_elems   = gdn_qkv_slot_n;
            rt.allocate_moe_tc_prefill_scratch(max_tc_prefill_T, 8, pool_phase, phase_ws_bytes);
        }

        if (any_qsa_idx) {
            // Fixed 32 MiB VRAM budget for dIdxScores (T_idx=64 @ 512K -> -480 MiB; T_idx=512 @ 64K -> 100% SM occupancy & -32..-224 MiB!)
            constexpr size_t kIdxScoresBudgetFloats = 8ULL * 1024 * 1024; // 32 MiB
            int budget_T = static_cast<int>(kIdxScoresBudgetFloats / std::max(1, max_idx_blocks));
            if (budget_T > kIdxScoreChunkT) budget_T = (budget_T / kIdxScoreChunkT) * kIdxScoreChunkT;
            idx_scores_max_T = std::min(alloc_T, std::max(kIdxScoreChunkT, budget_T));
            dIdxQK        = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(alloc_T) * (s.idx_n_heads + 1) * s.idx_head_dim);
            dIdxQi8       = rt.arena.alloc_typed<int32_t>(static_cast<size_t>(alloc_T) * s.idx_n_heads * (s.idx_head_dim >> 2));
            dIdxQsc       = rt.arena.alloc_typed<float>(static_cast<size_t>(alloc_T) * s.idx_n_heads);
            dIdxScores    = rt.arena.alloc_typed<float>(static_cast<size_t>(idx_scores_max_T) * max_idx_blocks);
            dSparseBlocks = rt.arena.alloc_typed<int32_t>(static_cast<size_t>(alloc_T) * (s.idx_budget / 4));
            rt.allocate_qsa_idx_group_scratch(alloc_T);
            if (max_idx_blocks > 8192) {
                uintptr_t cur = reinterpret_cast<uintptr_t>(pool_phase);
                idx_topk_ws.max_T       = ws_T;
                idx_topk_ws.max_splits  = ws_S;
                idx_topk_ws.d_hist      = static_cast<uint32_t*>(carve_ptr(cur, static_cast<size_t>(ws_T) * 2048 * sizeof(uint32_t)));
                idx_topk_ws.d_state     = static_cast<uint32_t*>(carve_ptr(cur, static_cast<size_t>(ws_T) * 4 * sizeof(uint32_t)));
                idx_topk_ws.d_split_cnt = static_cast<uint32_t*>(carve_ptr(cur, static_cast<size_t>(ws_T) * ws_S * 2 * sizeof(uint32_t)));
                idx_topk_ws.d_cand_gt   = static_cast<int32_t*>(carve_ptr(cur, static_cast<size_t>(ws_T) * ws_S * 512 * sizeof(int32_t)));
                idx_topk_ws.d_cand_eq   = static_cast<int32_t*>(carve_ptr(cur, static_cast<size_t>(ws_T) * ws_S * 512 * sizeof(int32_t)));
            }
            qsa_lsa_cent_i8.clear();
            qsa_lsa_cent_sc.clear();
            qsa_lsa_members.clear();
            max_lsa_clusters = 0;
            if (use_lsa_indexer && n_qsa_slots > 0 && s.idx_head_dim == 128) {
                max_lsa_clusters = std::max(32, (max_idx_blocks + kernels::kLsaWardBucketSize - 1) / kernels::kLsaWardBucketSize);
                qsa_lsa_cent_i8.resize(n_qsa_slots);
                qsa_lsa_cent_sc.resize(n_qsa_slots);
                qsa_lsa_members.resize(n_qsa_slots);
                for (int i = 0; i < n_qsa_slots; ++i) {
                    qsa_lsa_cent_i8[i] = rt.arena.alloc_typed<int32_t>(static_cast<size_t>(max_lsa_clusters) * 32);
                    qsa_lsa_cent_sc[i] = rt.arena.alloc_typed<float>(max_lsa_clusters);
                    qsa_lsa_members[i] = rt.arena.alloc_typed<int32_t>(static_cast<size_t>(max_lsa_clusters) * kernels::kLsaWardBucketSize);
                }
                const int max_P_cap = 1024;
                const int max_cand = max_P_cap * kernels::kLsaWardBucketSize + kernels::kLsaWardWindowBlks;
                dLsaSelBkt         = rt.arena.alloc_typed<int32_t>(static_cast<size_t>(idx_scores_max_T) * max_P_cap);
                dLsaCandScores     = rt.arena.alloc_typed<float>(static_cast<size_t>(idx_scores_max_T) * max_cand);
                dLsaCandIds        = rt.arena.alloc_typed<int32_t>(static_cast<size_t>(idx_scores_max_T) * max_cand);
                dLsaNClusteredBlks = rt.arena.alloc_typed<int32_t>(1);
                dLsaNClusters      = rt.arena.alloc_typed<int32_t>(1);
            }
        }

        OPTC_CK(cudaMemset(dInjZero,  0, static_cast<size_t>(alloc_T) * 4 * 4));
        for (auto& kv : commit_prefix_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : gdn_prefill_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        gdn_prefill_graphs.clear();
        commit_prefix_graphs.clear();
        kv_ever_zeroed_ = false;
        kv_high_water_pos_ = 0;
        if (tap_eager_alloc_) {
            const int want_cap = (tap_requested_cap_ > 0) ? tap_requested_cap_ : std::max(spec_T_cap, max_batch_cap);
            enable_drafter_taps(want_cap);
        }
        reset_state();
    }

    // Read-only device accessors for zero-copy OptcDmtpDrafter (`arch == "optc_dmtp_v1"`) integration:
    //   - `last_layer_dX()`: post-Layer-39 4-stream hidden state `[T, 4*H]` BF16 (untouched by final HC / LM head / commit!)
    //   - `embed_weight_device()` & `lm_head_int6_view()`: borrow target embed_tokens & INT6-g32 lm_head with 0 extra VRAM
    //   - `tap_buffer_device()`: `[5, tap_T, H]` BF16 captured post-next-HC-mix taps
    const __nv_bfloat16* last_layer_dX() const noexcept { return dX; }
    const __nv_bfloat16* embed_weight_device() const noexcept { return embed_tokens; }
    LmHeadInt6View lm_head_int6_view() const noexcept { return lm_head; }
    const __nv_bfloat16* tap_buffer_device() const noexcept { return dTapBuf; }

    void set_tail_draft_hook(
        std::function<void(const __nv_bfloat16*, const __nv_bfloat16*, int, cudaStream_t)> hook,
        int max_T = 0,
        bool recapture_existing = false
    ) {
        tail_draft_hook = std::move(hook);
        tail_draft_hook_max_T = max_T;
        if (recapture_existing) {
            std::vector<int> spec_keys, tr_keys;
            for (const auto& kv : spec_verify_graphs) spec_keys.push_back(kv.first);
            for (const auto& kv : tree_verify_graphs) tr_keys.push_back(kv.first);
            for (int tg : spec_keys) capture_spec_verify_graph(tg);
            for (int tg : tr_keys) capture_tree_verify_graph(tg);
        }
    }

    // Configure 5 aligned tap layers & capture mode BEFORE or AFTER `load_optc(...)` (preserves config across `load_optc`
    // and ensures `dTapBuf` is allocated with full prefill+spec capacity before CUDA graph capture!).
    void configure_taps(std::array<int, 5> layers_cfg, bool capture_post_next_hc_mix, int max_tap_T = 0) {
        tap_config_explicit_ = true;
        tap_eager_alloc_ = true;
        if (max_tap_T > tap_requested_cap_) tap_requested_cap_ = max_tap_T;
        tap_capture_all_prefill = capture_post_next_hc_mix;
        set_tap_config(layers_cfg, capture_post_next_hc_mix);
        if (dX != nullptr) {
            const int want_cap = (tap_requested_cap_ > 0) ? tap_requested_cap_ : std::max(spec_T_cap, max_batch_cap);
            enable_drafter_taps(want_cap);
        }
    }

    // Lazily allocate DMTP tap buffer [5, tap_buf_cap, H] ONLY when a Stage 3 drafter is attached
    void enable_drafter_taps(int max_tap_T = 0) {
        const int want_cap = std::max(spec_T_cap, max_tap_T);
        if (dTapBuf != nullptr && tap_buf_cap >= want_cap) return;
        const int H = rt.shape.hidden_size;
        tap_buf_cap = want_cap;
        dTapBuf = rt.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(5) * tap_buf_cap * H);
        OPTC_CK(cudaMemset(dTapBuf, 0, static_cast<size_t>(5) * tap_buf_cap * H * sizeof(__nv_bfloat16)));
        // Re-capture any graphs created before drafter attachment so they include tap capture!
        std::vector<int> dec_keys, spec_keys, br_keys, tr_keys;
        std::vector<uint64_t> td_keys;
        for (const auto& kv : decode_graphs) dec_keys.push_back(kv.first);
        for (const auto& kv : spec_verify_graphs) spec_keys.push_back(kv.first);
        for (const auto& kv : branch_verify_graphs) br_keys.push_back(kv.first);
        for (const auto& kv : tree_verify_graphs) tr_keys.push_back(kv.first);
        for (const auto& kv : tidar_graphs) td_keys.push_back(kv.first);
        for (int tg : dec_keys) capture_decode_graph(tg);
        for (int tg : spec_keys) capture_spec_verify_graph(tg);
        for (int bk : br_keys) capture_branch_verify_graph(bk >> 8, bk & 0xFF);
        for (int tg : tr_keys) capture_tree_verify_graph(tg);
        for (uint64_t tk : td_keys) capture_tidar_graph(static_cast<int>(tk & 0x3F), static_cast<int>((tk >> 6) & 0x3F), ((tk >> 12) & 1) != 0);
        for (auto& kv : tidar_pass_a_fused_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        tidar_pass_a_fused_graphs.clear();
        for (auto& kv : commit_prefix_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : gdn_prefill_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        gdn_prefill_graphs.clear();
        commit_prefix_graphs.clear();
    }

    // Configure Stage 3 tap layers and capture mode (v1: hc4 mean at layer exit; v2: attn_gr dY_in at layer li == tap_layers[tp] + 1)
    void set_tap_config(std::array<int, 5> layers_cfg, bool attn_gr) {
        tap_layers = layers_cfg;
        tap_mode_attn_gr = attn_gr;
        if (dTapBuf != nullptr) {
            std::vector<int> dec_keys, spec_keys, br_keys, tr_keys;
            std::vector<uint64_t> td_keys;
            for (const auto& kv : decode_graphs) dec_keys.push_back(kv.first);
            for (const auto& kv : spec_verify_graphs) spec_keys.push_back(kv.first);
            for (const auto& kv : branch_verify_graphs) br_keys.push_back(kv.first);
            for (const auto& kv : tree_verify_graphs) tr_keys.push_back(kv.first);
            for (const auto& kv : tidar_graphs) td_keys.push_back(kv.first);
            for (int tg : dec_keys) capture_decode_graph(tg);
            for (int tg : spec_keys) capture_spec_verify_graph(tg);
            for (int bk : br_keys) capture_branch_verify_graph(bk >> 8, bk & 0xFF);
            for (int tg : tr_keys) capture_tree_verify_graph(tg);
            for (uint64_t tk : td_keys) capture_tidar_graph(static_cast<int>(tk & 0x3F), static_cast<int>((tk >> 6) & 0x3F), ((tk >> 12) & 1) != 0);
            for (auto& kv : tidar_pass_a_fused_graphs) {
                if (kv.second) cudaGraphExecDestroy(kv.second);
            }
            tidar_pass_a_fused_graphs.clear();
            for (auto& kv : commit_prefix_graphs) {
                if (kv.second) cudaGraphExecDestroy(kv.second);
            }
            commit_prefix_graphs.clear();
        }
    }

    // Lazily allocate Fixed-Origin CK=16 buffers ONLY when fixed_origin_gdn == true (-5.74 MiB 35B / -10.34 MiB 125B!)
    void ensure_fixed_origin_gdn() {
        if (!fixed_origin_gdn || fo_gdn_K_all != nullptr || gdn_S.empty()) return;
        const auto& s = rt.shape;
        const size_t n_gdn = gdn_S.size();
        const size_t C_k_sz = static_cast<size_t>(s.gdn_k_heads) * s.gdn_head_dim;
        const size_t C_v_sz = static_cast<size_t>(s.gdn_v_heads) * s.gdn_head_dim;
        fo_gdn_K_all    = rt.arena.alloc_typed<__nv_bfloat16>(n_gdn * 16 * C_k_sz);
        fo_gdn_V_all    = rt.arena.alloc_typed<__nv_bfloat16>(n_gdn * 16 * C_v_sz);
        fo_gdn_dec_all  = rt.arena.alloc_typed<float>(n_gdn * 16 * s.gdn_v_heads);
        fo_gdn_beta_all = rt.arena.alloc_typed<float>(n_gdn * 16 * s.gdn_v_heads);
        OPTC_CK(cudaMemsetAsync(fo_gdn_K_all,    0, n_gdn * 16 * C_k_sz * 2, st_main));
        OPTC_CK(cudaMemsetAsync(fo_gdn_V_all,    0, n_gdn * 16 * C_v_sz * 2, st_main));
        OPTC_CK(cudaMemsetAsync(fo_gdn_dec_all,  0, n_gdn * 16 * s.gdn_v_heads * 4, st_main));
        OPTC_CK(cudaMemsetAsync(fo_gdn_beta_all, 0, n_gdn * 16 * s.gdn_v_heads * 4, st_main));
    }

    void check_token_bounds(int T, const char* fn, int max_T_override = -1) const {
        if (T <= 0) {
            throw std::invalid_argument(std::string("OptcEngine::") + fn + ": empty token batch (T=" + std::to_string(T) + ")");
        }
        const int cap = (max_T_override > 0) ? std::min(max_batch_cap, max_T_override) : max_batch_cap;
        if (T > cap) {
            throw std::invalid_argument(
                std::string("OptcEngine::") + fn + ": T=" + std::to_string(T) +
                " exceeds limit " + std::to_string(cap) + " (max_batch_cap=" + std::to_string(max_batch_cap) + ")");
        }
        if (cur_pos + T > max_seq_cap) {
            throw std::out_of_range(
                std::string("OptcEngine::") + fn + ": cur_pos(" + std::to_string(cur_pos) +
                ") + T(" + std::to_string(T) + ") exceeds max_seq_cap(" + std::to_string(max_seq_cap) + ")");
        }
    }

    void reset_state() {
        wait_pending_commit_on(st_main);
        invalidate_inplace_prefix();
        ensure_fixed_origin_gdn();
        const int prev_cur_pos = cur_pos;
        cur_pos = 0;
        last_tap_T = 1;
        last_tidar_ver_tokens.clear();
        last_tidar_T_ver = 0;
        last_tidar_T_tot = 0;
        ple_history = PleNgramHistory::start(ple_meta_params.valid ? ple_meta_params.eos : kQwen4EosToken);
        invalidate_anchor_ple_prefetch();
        const auto& s = rt.shape;
        size_t s_bytes = static_cast<size_t>(s.gdn_v_heads) * s.gdn_head_dim * s.gdn_head_dim * sizeof(float);
        size_t c_bytes = static_cast<size_t>(2 * s.gdn_k_heads * s.gdn_head_dim + s.gdn_v_heads * s.gdn_head_dim) * 3 * 2;
        const bool partial_kv_zero = use_short_prefill_y1 && kv_ever_zeroed_ && !cold_kv_enabled;
        const int hw_pos = std::max(prev_cur_pos, kv_high_water_pos_);
        const int full_kv_p = (vram_kv_pages > 0) ? vram_kv_pages : max_pages;
        const int zero_pages = partial_kv_zero ? std::min(max_pages, (hw_pos > 0) ? ((hw_pos + 511) / 512) : 0) : max_pages;
        const int zero_kv_p  = partial_kv_zero ? std::min(full_kv_p, (hw_pos > 0) ? ((hw_pos + 511) / 512) : 0) : full_kv_p;
        const int zero_blks  = partial_kv_zero ? std::min(max_idx_blocks, (hw_pos > 0) ? (((hw_pos + 3) / 4) + 1) : 0) : max_idx_blocks;
        size_t p_bytes = static_cast<size_t>(zero_pages) * s.qsa_kv_heads * 512 * s.qsa_head_dim * 2;
        if (gdn_S_all && !gdn_S.empty()) {
            OPTC_CK(cudaMemsetAsync(gdn_S_all, 0, gdn_S.size() * s_bytes, st_main));
        } else {
            for (auto* p : gdn_S) OPTC_CK(cudaMemsetAsync(p, 0, s_bytes, st_main));
        }
        if (gdn_conv_all && !gdn_conv.empty()) {
            OPTC_CK(cudaMemsetAsync(gdn_conv_all, 0, gdn_conv.size() * c_bytes, st_main));
        } else {
            for (auto* p : gdn_conv) OPTC_CK(cudaMemsetAsync(p, 0, c_bytes, st_main));
        }
        if (fo_gdn_K_all) {
            const size_t n_gdn = gdn_S.size();
            OPTC_CK(cudaMemsetAsync(fo_gdn_K_all,    0, n_gdn * 16 * s.gdn_k_heads * s.gdn_head_dim * 2, st_main));
            OPTC_CK(cudaMemsetAsync(fo_gdn_V_all,    0, n_gdn * 16 * s.gdn_v_heads * s.gdn_head_dim * 2, st_main));
            OPTC_CK(cudaMemsetAsync(fo_gdn_dec_all,  0, n_gdn * 16 * s.gdn_v_heads * 4, st_main));
            OPTC_CK(cudaMemsetAsync(fo_gdn_beta_all, 0, n_gdn * 16 * s.gdn_v_heads * 4, st_main));
        }
        if (p_bytes > 0) {
            for (size_t i = 0; i < qsa_K_pages.size(); ++i) {
                if (qsa_K_pages[i]) {
                    const size_t b = (vmm_kv_active_ && i < vmm_qsa_k_bf16_.size()) ? std::min(p_bytes, vmm_qsa_k_bf16_[i].committed_bytes()) : p_bytes;
                    if (b > 0) OPTC_CK(cudaMemsetAsync(qsa_K_pages[i], 0, b, st_main));
                }
                if (qsa_V_pages[i]) {
                    const size_t b = (vmm_kv_active_ && i < vmm_qsa_v_bf16_.size()) ? std::min(p_bytes, vmm_qsa_v_bf16_[i].committed_bytes()) : p_bytes;
                    if (b > 0) OPTC_CK(cudaMemsetAsync(qsa_V_pages[i], 0, b, st_main));
                }
            }
        }
        if (!qsa_KV_k4v4.empty() && zero_kv_p > 0) {
            const size_t k4_bytes = static_cast<size_t>(zero_kv_p) * s.qsa_kv_heads * 128 * 1024;
            const size_t sc_bytes = static_cast<size_t>(zero_kv_p) * s.qsa_kv_heads * 128 * 8 * sizeof(float);
            for (size_t i = 0; i < qsa_KV_k4v4.size(); ++i) {
                const size_t bk = (vmm_kv_active_ && i < vmm_qsa_kv_.size()) ? std::min(k4_bytes, vmm_qsa_kv_[i].committed_bytes()) : k4_bytes;
                if (bk > 0) OPTC_CK(cudaMemsetAsync(qsa_KV_k4v4[i], 0, bk, st_main));
            }
            for (size_t i = 0; i < qsa_KV_sc.size(); ++i) {
                const size_t bs = (vmm_kv_active_ && i < vmm_qsa_sc_.size()) ? std::min(sc_bytes, vmm_qsa_sc_[i].committed_bytes()) : sc_bytes;
                if (bs > 0) OPTC_CK(cudaMemsetAsync(qsa_KV_sc[i], 0, bs, st_main));
            }
        }
        if (qsa_k4v4_tail_pages > 0 && qsa_tail_page_ids_all != nullptr && !qsa_K_tail.empty()) {
            kernels::qsa_k4v4::launch_qsa_k4v4_tail_reset_batched(
                qsa_tail_page_ids_all, static_cast<int>(qsa_K_tail.size()), qsa_k4v4_tail_pages,
                st_main, kernels::qsa_k4v4::kMaxTailPages);
        }
        if (!qsa_KV_k8v8.empty() && zero_kv_p > 0) {
            const size_t k8_bytes = static_cast<size_t>(zero_kv_p) * s.qsa_kv_heads * 128 * 2048;
            const size_t sc_bytes = static_cast<size_t>(zero_kv_p) * s.qsa_kv_heads * 128 * 8 * sizeof(float);
            for (size_t i = 0; i < qsa_KV_k8v8.size(); ++i) {
                const size_t bk = (vmm_kv_active_ && i < vmm_qsa_kv_.size()) ? std::min(k8_bytes, vmm_qsa_kv_[i].committed_bytes()) : k8_bytes;
                if (bk > 0) OPTC_CK(cudaMemsetAsync(qsa_KV_k8v8[i], 0, bk, st_main));
            }
            for (size_t i = 0; i < qsa_KV_sc.size(); ++i) {
                const size_t bs = (vmm_kv_active_ && i < vmm_qsa_sc_.size()) ? std::min(sc_bytes, vmm_qsa_sc_[i].committed_bytes()) : sc_bytes;
                if (bs > 0) OPTC_CK(cudaMemsetAsync(qsa_KV_sc[i], 0, bs, st_main));
            }
        }
        if (cold_kv) cold_kv->reset();
        lsa_clustered_blks = 0;
        lsa_n_clusters = 0;
        if (dLsaNClusteredBlks) OPTC_CK(cudaMemsetAsync(dLsaNClusteredBlks, 0, sizeof(int32_t), st_main));
        if (dLsaNClusters)      OPTC_CK(cudaMemsetAsync(dLsaNClusters, 0, sizeof(int32_t), st_main));
        for (auto* p : qsa_idx_K_raw) OPTC_CK(cudaMemsetAsync(p, 0, static_cast<size_t>(idx_raw_ring_cap) * s.idx_head_dim * 4, st_main));
        if (zero_blks > 0) {
            if (use_defect_kidx_z2) {
                const size_t def_b = kernels::defect_kidx_buf_bytes(zero_blks);
                for (auto* p : qsa_idx_K_defect) OPTC_CK(cudaMemsetAsync(p, 0, def_b, st_main));
            } else {
                for (auto* p : qsa_idx_K_i8)  OPTC_CK(cudaMemsetAsync(p, 0, static_cast<size_t>(zero_blks) * (s.idx_head_dim >> 2) * 4, st_main));
                for (auto* p : qsa_idx_K_sc)  OPTC_CK(cudaMemsetAsync(p, 0, static_cast<size_t>(zero_blks) * 4, st_main));
            }
        }
        if (dPleConvState) OPTC_CK(cudaMemsetAsync(dPleConvState, 0, static_cast<size_t>(4 * s.hidden_size) * 12 * 2, st_main));
        if (d_router_ema_state) OPTC_CK(cudaMemsetAsync(d_router_ema_state, 0, static_cast<size_t>(s.n_layers) * s.n_experts * sizeof(float), st_main));
        if (dTokenCounts)  OPTC_CK(cudaMemsetAsync(dTokenCounts,  0, static_cast<size_t>(s.vocab_size) * sizeof(int32_t), st_main));
        token_counts_dirty_ = false;
        OPTC_CK(cudaStreamSynchronize(st_main));
        kv_ever_zeroed_ = true;
        kv_high_water_pos_ = 0;
        sync_pending_prefill_ple_io();
        prefill_io_pending[0] = prefill_io_pending[1] = false;
        prefill_ple_h2d_pending[0] = prefill_ple_h2d_pending[1] = false;
        prefill_ple_consumed_pending = false;
        prefill_ple_io_dirty_ = false;
        prefill_io_slot = 0;
    }

    void reset_kv() { reset_state(); }

    void reset_token_counts() {
        if (dTokenCounts) {
            if (use_short_ttft_z1 && !token_counts_dirty_) return;
            OPTC_CK(cudaMemsetAsync(dTokenCounts, 0, static_cast<size_t>(rt.shape.vocab_size) * sizeof(int32_t), st_main));
            token_counts_dirty_ = false;
        }
    }

    void record_generated_tokens(const int32_t* toks, int n) {
        if (!dTokenCounts || !dPenaltyTmp || !h_io_pinned || !toks || n <= 0) return;
        const bool has_rep = (sample_repetition_penalty > 0.0f && sample_repetition_penalty != 1.0f);
        if (sample_presence_penalty == 0.0f && sample_frequency_penalty == 0.0f && !has_rep) return;
        token_counts_dirty_ = true;
        const int V = rt.shape.vocab_size;
        for (int off = 0; off < n; off += 64) {
            const int c = std::min(64, n - off);
            std::memcpy(h_io_pinned->pen, toks + off, static_cast<size_t>(c) * sizeof(int32_t));
            OPTC_CK(cudaMemcpyAsync(dPenaltyTmp, h_io_pinned->pen, static_cast<size_t>(c) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            kernels::increment_token_counts_kernel<<<1, 1, 0, st_main>>>(dTokenCounts, dPenaltyTmp, c, V);
            if (off + 64 < n) OPTC_CK(cudaStreamSynchronize(st_main));
        }
    }

    bool want_mapped_out(int T_head) const noexcept {
        return use_mapped_d2h && !canonical_prefix_invariant && d_out_mapped != nullptr && T_head > 0 && T_head <= 64;
    }

    int32_t* select_out_tokens(int T_head) noexcept {
        const bool m = want_mapped_out(T_head);
        last_out_was_mapped = m;
        return m ? d_out_mapped : rt.scratch.out_tokens;
    }

    void fill_sample_params_struct(kernels::SampleParamsDevice& dst, bool apply_batch_pen) const noexcept {
        const bool is_samp = (sample_temperature > 0.0f && sample_top_k > 1);
        dst.top_k              = is_samp ? std::min(sample_top_k, kernels::kMaxGumbelTopK) : 1;
        dst.temperature        = is_samp ? sample_temperature : 0.0f;
        dst.top_p              = sample_top_p;
        dst.seed               = sample_seed;
        dst.presence_penalty   = is_samp ? sample_presence_penalty : 0.0f;
        dst.frequency_penalty  = is_samp ? sample_frequency_penalty : 0.0f;
        dst.apply_batch_pen    = apply_batch_pen ? 1 : 0;
        dst.min_p              = (is_samp && sample_min_p > 0.0f && sample_min_p < 1.0f) ? sample_min_p : 0.0f;
        dst.repetition_penalty = (is_samp && sample_repetition_penalty > 0.0f && sample_repetition_penalty != 1.0f)
                               ? sample_repetition_penalty : 0.0f;
    }

    void upload_sample_params(bool apply_batch_pen) {
        if (!dSampleParams || !h_io_pinned) return;
        fill_sample_params_struct(h_io_pinned->sp, apply_batch_pen);
        OPTC_CK(cudaMemcpyAsync(dSampleParams, &h_io_pinned->sp, sizeof(kernels::SampleParamsDevice), cudaMemcpyHostToDevice, st_main));
    }

    static uint64_t hash_prefix(const std::vector<int32_t>& ids) {
        uint64_t h = 14695981039346656037ULL;
        for (int32_t id : ids) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(id));
            h *= 1099511628211ULL;
        }
        return h;
    }

    template <typename T>
    static inline void assign_pod_bytes_(std::vector<T>& dst, const void* src, size_t n_bytes) {
        const size_t n_elems = n_bytes / sizeof(T);
        if (n_elems == 0) {
            dst.clear();
            return;
        }
        const T* p = reinterpret_cast<const T*>(src);
        dst.assign(p, p + n_elems);
    }

    void ensure_prefix_archive_worker() {
        std::unique_lock<std::mutex> lk(prefix_archive_.mu);
        if (prefix_archive_.worker.joinable()) {
            prefix_archive_.cv_done.wait(lk, [&]() { return prefix_archive_.ready || prefix_archive_.stop; });
            return;
        }
        int dev = 0;
        cudaGetDevice(&dev);
        prefix_archive_.device_id = dev;
        prefix_archive_.ready = false;
        prefix_archive_.stop = false;
        prefix_archive_.worker = std::thread([this, dev]() {
            cudaSetDevice(dev);
            {
                std::lock_guard<std::mutex> rlk(prefix_archive_.mu);
                prefix_archive_.ready = true;
            }
            prefix_archive_.cv_done.notify_all();
            for (;;) {
                PrefixArchiveJob j;
                {
                    std::unique_lock<std::mutex> wlk(prefix_archive_.mu);
                    prefix_archive_.cv_work.wait(wlk, [&]() {
                        return prefix_archive_.stop || prefix_archive_.active;
                    });
                    if (prefix_archive_.stop && !prefix_archive_.active) break;
                    j = std::move(prefix_archive_.job);
                }
                try {
                    wait_prefix_d2h_host();
                    if (j.debug_verify) {
                        auto cmp_range = [](const uint8_t* a, const uint8_t* b, size_t off, size_t len) -> size_t {
                            if (len == 0 || !a || !b) return 0;
                            size_t mm = 0;
                            for (size_t i = 0; i < len; ++i) {
                                if (a[off + i] != b[off + i]) ++mm;
                            }
                            return mm;
                        };
                        size_t slab_mm = 0;
                        if (j.slab != nullptr && !j.debug_ref_slab.empty()) {
                            const uint8_t* rs = j.debug_ref_slab.data();
                            slab_mm += cmp_range(j.slab, rs, j.off_gdn_s,       j.bytes_gdn_s);
                            slab_mm += cmp_range(j.slab, rs, j.off_gdn_conv,    j.bytes_gdn_conv);
                            slab_mm += cmp_range(j.slab, rs, j.off_fo_k,        j.bytes_fo_k);
                            slab_mm += cmp_range(j.slab, rs, j.off_fo_v,        j.bytes_fo_v);
                            slab_mm += cmp_range(j.slab, rs, j.off_fo_dec,      j.bytes_fo_dec);
                            slab_mm += cmp_range(j.slab, rs, j.off_fo_beta,     j.bytes_fo_beta);
                            slab_mm += cmp_range(j.slab, rs, j.off_ple_conv,    j.bytes_ple_conv);
                            slab_mm += cmp_range(j.slab, rs, j.off_router_ema,  j.bytes_router_ema);
                            slab_mm += cmp_range(j.slab, rs, j.off_last_logits, j.bytes_last_logits);
                            slab_mm += cmp_range(j.slab, rs, j.off_last_taps,   j.bytes_last_taps);
                            slab_mm += cmp_range(j.slab, rs, j.off_idx_raw,     j.bytes_idx_raw_total);
                            slab_mm += cmp_range(j.slab, rs, j.off_idx_i8_ck,   j.bytes_idx_i8_ck_total);
                            slab_mm += cmp_range(j.slab, rs, j.off_idx_sc_ck,   j.bytes_idx_sc_ck_total);
                        }
                        size_t qsa_mm = 0;
                        if (j.commit_l2 && j.qsa_slab != nullptr && !j.debug_ref_qsa.empty()) {
                            const uint8_t* rq = j.debug_ref_qsa.data();
                            qsa_mm += cmp_range(j.qsa_slab, rq, j.off_qsa_a,  j.bytes_qsa_a);
                            qsa_mm += cmp_range(j.qsa_slab, rq, j.off_qsa_b,  j.bytes_qsa_b);
                            qsa_mm += cmp_range(j.qsa_slab, rq, j.off_idx_i8, j.bytes_idx_i8);
                            qsa_mm += cmp_range(j.qsa_slab, rq, j.off_idx_sc, j.bytes_idx_sc);
                        }
                        z1c_debug_verify_mismatches_.fetch_add(slab_mm + qsa_mm, std::memory_order_relaxed);
                        std::fprintf(stderr,
                            "[Z1C-DEBUG-VERIFY] kv_len=%d l2=%d delay_ms=%d slab_mismatch_bytes=%zu qsa_mismatch_bytes=%zu status=%s\n",
                            j.kv_len, j.commit_l2 ? 1 : 0, z1c_debug_d2h_delay_ms, slab_mm, qsa_mm,
                            (slab_mm == 0 && qsa_mm == 0) ? "PASS" : "FAIL");
                        std::fflush(stderr);
                    }
                    if (j.commit_l2) {
                        std::shared_ptr<PrefixSnapshot> snap_ptr = std::move(j.reuse_snap);
                        if (!snap_ptr) {
                            snap_ptr = std::make_shared<PrefixSnapshot>();
                        }
                        PrefixSnapshot& snap = *snap_ptr;
                        snap.kv_len          = j.kv_len;
                        snap.token_ids       = std::move(j.token_ids);
                        snap.last_argmax     = j.last_argmax;
                        snap.has_last_logits = j.has_last_logits;
                        snap.idx_raw_row0    = j.idx_raw_row0;
                        snap.idx_raw_rows    = j.idx_raw_rows;
                        snap.ple_history     = j.ple_history;

                        if (j.has_last_logits && j.bytes_last_logits > 0) {
                            assign_pod_bytes_(snap.last_logits_host, j.slab + j.off_last_logits, j.bytes_last_logits);
                        } else {
                            snap.last_logits_host.clear();
                        }
                        if (j.has_last_taps && j.bytes_last_taps > 0) {
                            assign_pod_bytes_(snap.last_taps_host, j.slab + j.off_last_taps, j.bytes_last_taps);
                        } else {
                            snap.last_taps_host.clear();
                        }
                        assign_pod_bytes_(snap.gdn_states_host,  j.slab + j.off_gdn_s,    j.bytes_gdn_s);
                        assign_pod_bytes_(snap.conv_states_host, j.slab + j.off_gdn_conv, j.bytes_gdn_conv);
                        if (j.has_fo_gdn) {
                            assign_pod_bytes_(snap.fo_gdn_k_host,    j.slab + j.off_fo_k,    j.bytes_fo_k);
                            assign_pod_bytes_(snap.fo_gdn_v_host,    j.slab + j.off_fo_v,    j.bytes_fo_v);
                            assign_pod_bytes_(snap.fo_gdn_dec_host,  j.slab + j.off_fo_dec,  j.bytes_fo_dec);
                            assign_pod_bytes_(snap.fo_gdn_beta_host, j.slab + j.off_fo_beta, j.bytes_fo_beta);
                        } else {
                            snap.fo_gdn_k_host.clear();
                            snap.fo_gdn_v_host.clear();
                            snap.fo_gdn_dec_host.clear();
                            snap.fo_gdn_beta_host.clear();
                        }
                        if (j.has_ple_conv && j.bytes_ple_conv > 0) {
                            assign_pod_bytes_(snap.ple_conv_host, j.slab + j.off_ple_conv, j.bytes_ple_conv);
                        } else {
                            snap.ple_conv_host.clear();
                        }
                        if (j.has_router_ema && j.bytes_router_ema > 0) {
                            assign_pod_bytes_(snap.router_ema_host, j.slab + j.off_router_ema, j.bytes_router_ema);
                        } else {
                            snap.router_ema_host.clear();
                        }
                        if (j.qsa_kv_kind == 1 && j.qsa_slab != nullptr) {
                            assign_pod_bytes_(snap.qsa_k_host, j.qsa_slab + j.off_qsa_a, j.bytes_qsa_a);
                            assign_pod_bytes_(snap.qsa_v_host, j.qsa_slab + j.off_qsa_b, j.bytes_qsa_b);
                        } else if (j.qsa_kv_kind == 2 && j.qsa_slab != nullptr) {
                            // Never touch qsa_k_host/qsa_v_host in K4V4-only mode (0 BF16 capacity invariant!)
                            assign_pod_bytes_(snap.qsa_k4v4_host,  j.qsa_slab + j.off_qsa_a, j.bytes_qsa_a);
                            assign_pod_bytes_(snap.qsa_kv_sc_host, j.qsa_slab + j.off_qsa_b, j.bytes_qsa_b);
                        } else if (j.qsa_kv_kind == 3 && j.qsa_slab != nullptr) {
                            // Never touch qsa_k_host/qsa_v_host in K8V8-only mode (0 BF16 capacity invariant!)
                            assign_pod_bytes_(snap.qsa_k8v8_host,  j.qsa_slab + j.off_qsa_a, j.bytes_qsa_a);
                            assign_pod_bytes_(snap.qsa_kv_sc_host, j.qsa_slab + j.off_qsa_b, j.bytes_qsa_b);
                        }
                        if (j.has_qsa_k4v4_tail && j.bytes_qsa_k_tail > 0 && j.bytes_qsa_tail_ids > 0) {
                            assign_pod_bytes_(snap.qsa_k_tail_host,   j.slab + j.off_qsa_k_tail,   j.bytes_qsa_k_tail);
                            assign_pod_bytes_(snap.qsa_v_tail_host,   j.slab + j.off_qsa_v_tail,   j.bytes_qsa_v_tail);
                            assign_pod_bytes_(snap.qsa_tail_ids_host, j.slab + j.off_qsa_tail_ids, j.bytes_qsa_tail_ids);
                        } else {
                            snap.qsa_k_tail_host.clear();
                            snap.qsa_v_tail_host.clear();
                            snap.qsa_tail_ids_host.clear();
                        }
                        if (j.has_idx_boundary && j.bytes_idx_raw_total > 0) {
                            assign_pod_bytes_(snap.idx_k_raw_host, j.slab + j.off_idx_raw, j.bytes_idx_raw_total);
                        } else {
                            snap.idx_k_raw_host.clear();
                        }
                        if (j.qsa_slab != nullptr && j.bytes_idx_i8 > 0) {
                            if (j.is_idx_defect) {
                                assign_pod_bytes_(snap.idx_k_defect_host, j.qsa_slab + j.off_idx_i8, j.bytes_idx_i8);
                                snap.idx_k_i8_host.clear();
                                snap.idx_k_sc_host.clear();
                            } else {
                                assign_pod_bytes_(snap.idx_k_i8_host, j.qsa_slab + j.off_idx_i8, j.bytes_idx_i8);
                                assign_pod_bytes_(snap.idx_k_sc_host, j.qsa_slab + j.off_idx_sc, j.bytes_idx_sc);
                                snap.idx_k_defect_host.clear();
                            }
                        } else {
                            snap.idx_k_i8_host.clear();
                            snap.idx_k_sc_host.clear();
                            snap.idx_k_defect_host.clear();
                        }

                        std::shared_ptr<const PrefixSnapshot> disk_snap;
                        {
                            std::lock_guard<std::mutex> mlk(prefix_archive_.mu);
                            if (!prefix_archive_.stop && max_prefix_cache_entries > 0) {
                                auto lru_it = std::find(prefix_cache_lru.begin(), prefix_cache_lru.end(), j.key);
                                if (lru_it != prefix_cache_lru.end()) prefix_cache_lru.erase(lru_it);
                                while (prefix_cache.find(j.key) == prefix_cache.end() &&
                                       prefix_cache.size() >= max_prefix_cache_entries &&
                                       !prefix_cache_lru.empty()) {
                                    prefix_cache.erase(prefix_cache_lru.front());
                                    prefix_cache_lru.erase(prefix_cache_lru.begin());
                                }
                                disk_snap = snap_ptr;
                                prefix_cache[j.key] = std::move(snap_ptr);
                                prefix_cache_lru.push_back(j.key);
                            }
                        }
                        if (disk_snap && disk_kv_cache_ != nullptr) {
                            (void)write_prefix_snapshot_to_disk_(*disk_snap);
                        }
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[OptcEngine] prefix_archive_worker error (key=%llu): %s\n",
                                 static_cast<unsigned long long>(j.key), e.what());
                    std::fflush(stderr);
                } catch (...) {
                    std::fprintf(stderr, "[OptcEngine] prefix_archive_worker unknown error (key=%llu)\n",
                                 static_cast<unsigned long long>(j.key));
                    std::fflush(stderr);
                }
                {
                    std::lock_guard<std::mutex> dlk(prefix_archive_.mu);
                    prefix_archive_.active     = false;
                    prefix_archive_.active_key = 0;
                }
                prefix_archive_.cv_done.notify_all();
            }
        });
        prefix_archive_.cv_done.wait(lk, [&]() { return prefix_archive_.ready || prefix_archive_.stop; });
    }

    void wait_prefix_archive_done() {
        std::unique_lock<std::mutex> lk(prefix_archive_.mu);
        if (!prefix_archive_.active) return;
        prefix_archive_.cv_done.wait(lk, [&]() { return !prefix_archive_.active; });
    }

    void stop_prefix_archive_worker() noexcept {
        std::thread to_join;
        {
            std::unique_lock<std::mutex> lk(prefix_archive_.mu);
            prefix_archive_.cv_done.wait(lk, [&]() { return !prefix_archive_.active; });
            prefix_archive_.stop = true;
            to_join = std::move(prefix_archive_.worker);
        }
        prefix_archive_.cv_work.notify_all();
        if (to_join.joinable()) to_join.join();
    }

    void note_prefill_stream_synced() noexcept {
        prefill_io_pending[0] = prefill_io_pending[1] = false;
        prefill_ple_h2d_pending[0] = prefill_ple_h2d_pending[1] = false;
        prefill_ple_consumed_pending = false;
        bool keep_dirty = false;
        if (ple_prefetch_.worker.joinable()) {
            std::lock_guard<std::mutex> lk(ple_prefetch_.mu);
            keep_dirty = (ple_prefetch_.active || ple_prefetch_.ready);
        }
        prefill_ple_io_dirty_ = keep_dirty;
    }

    void abort_pending_prefix_checkpoint_z1() noexcept {
        if (!pending_z1_active_) return;
        pending_z1_active_  = false;
        pending_z1_want_l2_ = false;
        pending_z1_job_     = PrefixArchiveJob{};
        invalidate_inplace_prefix();
    }

    // Wave Z1c (`OPTC_SHORT_TTFT_Z1`): Non-blocking pinned D2H of in-place checkpoint + optional L2 QSA/idx
    // staging onto dedicated `st_prefix_d2h`, paired with background CPU `PrefixSnapshot` archiving!
    // Device reads are strictly fenced BEFORE any subsequent decode mutation via `wait_pending_commit_on()`.
    bool begin_prefix_checkpoint_z1(
        const std::vector<int32_t>& ids,
        int logits_row = 0,
        int tap_T = -1,
        bool save_l2 = false,
        bool defer_argmax_and_archive = false
    ) {
        if (cold_kv_enabled || ids.empty() || cur_pos <= 0 || cur_pos != static_cast<int>(ids.size())) {
            return false;
        }
        wait_pending_commit_on(st_main);
        wait_prefix_archive_done();
        wait_prefix_d2h_host();

        const auto& s = rt.shape;
        auto align64 = [](size_t x) -> size_t { return (x + 63ULL) & ~63ULL; };

        auto& ck = inplace_prefix_;
        ck.valid = false;
        pending_z1_active_  = false;
        pending_z1_want_l2_ = false;

        const size_t n_gdn = gdn_S.size();
        const size_t n_qsa = qsa_idx_K_raw.size();
        const size_t gdn_s_bytes = (n_gdn > 0 && gdn_S_all != nullptr)
            ? (n_gdn * static_cast<size_t>(s.gdn_v_heads) * s.gdn_head_dim * s.gdn_head_dim * sizeof(float))
            : 0ULL;
        const size_t gdn_c_bytes = (n_gdn > 0 && gdn_conv_all != nullptr)
            ? (n_gdn * static_cast<size_t>(2 * s.gdn_k_heads * s.gdn_head_dim + s.gdn_v_heads * s.gdn_head_dim) * 3ULL * sizeof(__nv_bfloat16))
            : 0ULL;
        const bool want_fo = (fo_gdn_K_all != nullptr && n_gdn > 0);
        const size_t fo_k_bytes = want_fo ? (n_gdn * 16ULL * s.gdn_k_heads * s.gdn_head_dim * sizeof(__nv_bfloat16)) : 0ULL;
        const size_t fo_v_bytes = want_fo ? (n_gdn * 16ULL * s.gdn_v_heads * s.gdn_head_dim * sizeof(__nv_bfloat16)) : 0ULL;
        const size_t fo_d_bytes = want_fo ? (n_gdn * 16ULL * s.gdn_v_heads * sizeof(float)) : 0ULL;
        const size_t ple_bytes  = (dPleConvState != nullptr) ? (static_cast<size_t>(4 * s.hidden_size) * 12ULL * sizeof(__nv_bfloat16)) : 0ULL;
        const size_t ema_bytes  = (has_causal_ema_router_ && d_router_ema_state != nullptr)
            ? (static_cast<size_t>(s.n_layers) * s.n_experts * sizeof(float)) : 0ULL;
        const bool want_logits  = (rt.scratch.logits != nullptr && rt.scratch.out_tokens != nullptr);
        const size_t log_bytes  = want_logits ? (static_cast<size_t>(s.vocab_size) * sizeof(float)) : 0ULL;
        const bool want_taps    = (dTapBuf != nullptr);
        const size_t tap_bytes  = want_taps ? (5ULL * static_cast<size_t>(s.hidden_size) * sizeof(__nv_bfloat16)) : 0ULL;

        const bool want_idx = (n_qsa > 0 && cur_pos > 0);
        const int idx_rows  = want_idx ? std::min(4, idx_raw_ring_cap) : 0;
        const size_t idx_raw_per = want_idx ? (static_cast<size_t>(idx_rows) * s.idx_head_dim * sizeof(float)) : 0ULL;
        const size_t idx_i8_per  = want_idx ? (use_defect_kidx_z2 ? 1024ULL : (static_cast<size_t>(s.idx_head_dim >> 2) * sizeof(int32_t))) : 0ULL;
        const size_t idx_sc_per  = (want_idx && !use_defect_kidx_z2) ? sizeof(float) : 0ULL;
        const bool want_k4_tail  = (k4v4_only_kv && qsa_k4v4_tail_pages > 0 && qsa_K_tail_all != nullptr && qsa_V_tail_all != nullptr && qsa_tail_page_ids_all != nullptr && !qsa_K_tail.empty());
        const size_t k4_tail_kv_bytes  = want_k4_tail ? (qsa_K_tail.size() * static_cast<size_t>(qsa_k4v4_tail_pages) * s.qsa_kv_heads * 512ULL * s.qsa_head_dim * sizeof(__half)) : 0ULL;
        const size_t k4_tail_ids_bytes = want_k4_tail ? (qsa_K_tail.size() * static_cast<size_t>(kernels::qsa_k4v4::kMaxTailPages) * sizeof(int32_t)) : 0ULL;

        size_t cur_off = 0;
        ck.off_gdn_s       = cur_off; ck.bytes_gdn_s       = gdn_s_bytes; cur_off = align64(cur_off + gdn_s_bytes);
        ck.off_gdn_conv    = cur_off; ck.bytes_gdn_conv    = gdn_c_bytes; cur_off = align64(cur_off + gdn_c_bytes);
        ck.off_fo_k        = cur_off; ck.bytes_fo_k        = fo_k_bytes;  cur_off = align64(cur_off + fo_k_bytes);
        ck.off_fo_v        = cur_off; ck.bytes_fo_v        = fo_v_bytes;  cur_off = align64(cur_off + fo_v_bytes);
        ck.off_fo_dec      = cur_off; ck.bytes_fo_dec      = fo_d_bytes;  cur_off = align64(cur_off + fo_d_bytes);
        ck.off_fo_beta     = cur_off; ck.bytes_fo_beta     = fo_d_bytes;  cur_off = align64(cur_off + fo_d_bytes);
        ck.off_ple_conv    = cur_off; ck.bytes_ple_conv    = ple_bytes;   cur_off = align64(cur_off + ple_bytes);
        ck.off_router_ema  = cur_off; ck.bytes_router_ema  = ema_bytes;   cur_off = align64(cur_off + ema_bytes);
        ck.off_last_logits = cur_off; ck.bytes_last_logits = log_bytes;   cur_off = align64(cur_off + log_bytes);
        ck.off_last_taps   = cur_off; ck.bytes_last_taps   = tap_bytes;   cur_off = align64(cur_off + tap_bytes);
        ck.off_idx_raw     = cur_off; ck.bytes_idx_raw_per_slot = idx_raw_per; cur_off = align64(cur_off + n_qsa * idx_raw_per);
        ck.off_idx_i8      = cur_off; ck.bytes_idx_i8_per_slot  = idx_i8_per;  cur_off = align64(cur_off + n_qsa * idx_i8_per);
        ck.off_idx_sc      = cur_off; ck.bytes_idx_sc_per_slot  = idx_sc_per;  cur_off = align64(cur_off + n_qsa * idx_sc_per);
        ck.off_qsa_k_tail   = cur_off; ck.bytes_qsa_k_tail   = k4_tail_kv_bytes;  cur_off = align64(cur_off + k4_tail_kv_bytes);
        ck.off_qsa_v_tail   = cur_off; ck.bytes_qsa_v_tail   = k4_tail_kv_bytes;  cur_off = align64(cur_off + k4_tail_kv_bytes);
        ck.off_qsa_tail_ids = cur_off; ck.bytes_qsa_tail_ids = k4_tail_ids_bytes; cur_off = align64(cur_off + k4_tail_ids_bytes);
        ck.off_scalars     = cur_off; cur_off = align64(cur_off + 4ULL * sizeof(int32_t));

        if (ck.pinned_slab == nullptr || ck.pinned_slab_cap < cur_off) {
            if (ck.pinned_slab != nullptr) {
                OPTC_CK(cudaFreeHost(ck.pinned_slab));
                ck.pinned_slab = nullptr;
                ck.pinned_slab_cap = 0;
            }
            OPTC_CK(cudaMallocHost(reinterpret_cast<void**>(&ck.pinned_slab), cur_off));
            ck.pinned_slab_cap = cur_off;
        }
        uint8_t* slab = ck.pinned_slab;
        auto* scalars = reinterpret_cast<int32_t*>(slab + ck.off_scalars);

        const bool do_l2 = save_l2 && (max_prefix_cache_entries > 0);
        int qsa_kv_kind = 0;
        size_t qsa_a_per = 0, qsa_b_per = 0, qsa_a_tot = 0, qsa_b_tot = 0;
        size_t qsa_off_a = 0, qsa_off_b = 0, qsa_off_i8 = 0, qsa_off_sc = 0;
        size_t idx_i8_tot = 0, idx_sc_tot = 0, idx_i8_layer_b = 0, idx_sc_layer_b = 0;
        size_t q_off = 0;
        int n_pages_used = (cur_pos + 511) / 512;
        int n_blks_used  = (cur_pos + 3) / 4;
        if (do_l2) {
            const size_t kv_cnt = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 512 * s.qsa_head_dim;
            if (kv_cnt > 0 && !qsa_K_pages.empty()) {
                if (qsa_K_pages[0] != nullptr) {
                    qsa_kv_kind = 1;
                    qsa_a_per = kv_cnt * 2ULL;
                    qsa_b_per = kv_cnt * 2ULL;
                    qsa_a_tot = qsa_K_pages.size() * qsa_a_per;
                    qsa_b_tot = qsa_V_pages.size() * qsa_b_per;
                } else if (!qsa_KV_k4v4.empty()) {
                    qsa_kv_kind = 2;
                    qsa_a_per = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 128ULL * 1024ULL;
                    qsa_b_per = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 128ULL * 8ULL * sizeof(float);
                    qsa_a_tot = qsa_KV_k4v4.size() * qsa_a_per;
                    qsa_b_tot = qsa_KV_sc.size() * qsa_b_per;
                } else if (!qsa_KV_k8v8.empty()) {
                    qsa_kv_kind = 3;
                    qsa_a_per = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 128ULL * 2048ULL;
                    qsa_b_per = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 128ULL * 8ULL * sizeof(float);
                    qsa_a_tot = qsa_KV_k8v8.size() * qsa_a_per;
                    qsa_b_tot = qsa_KV_sc.size() * qsa_b_per;
                }
            }
            if (want_idx) {
                if (use_defect_kidx_z2) {
                    idx_i8_layer_b = kernels::defect_kidx_buf_bytes(n_blks_used);
                    idx_sc_layer_b = 0ULL;
                    idx_i8_tot = qsa_idx_K_defect.size() * idx_i8_layer_b;
                    idx_sc_tot = 0ULL;
                } else {
                    idx_i8_layer_b = static_cast<size_t>(n_blks_used) * (s.idx_head_dim >> 2) * sizeof(int32_t);
                    idx_sc_layer_b = static_cast<size_t>(n_blks_used) * sizeof(float);
                    idx_i8_tot = qsa_idx_K_i8.size() * idx_i8_layer_b;
                    idx_sc_tot = qsa_idx_K_sc.size() * idx_sc_layer_b;
                }
            }
            q_off = 0;
            qsa_off_a  = q_off; q_off = align64(q_off + qsa_a_tot);
            qsa_off_b  = q_off; q_off = align64(q_off + qsa_b_tot);
            qsa_off_i8 = q_off; q_off = align64(q_off + idx_i8_tot);
            qsa_off_sc = q_off; q_off = align64(q_off + idx_sc_tot);
            if (q_off > 0 && (qsa_snap_pinned_ == nullptr || qsa_snap_pinned_cap_ < q_off)) {
                if (qsa_snap_pinned_ != nullptr) {
                    OPTC_CK(cudaFreeHost(qsa_snap_pinned_));
                    qsa_snap_pinned_ = nullptr;
                    qsa_snap_pinned_cap_ = 0;
                }
                OPTC_CK(cudaMallocHost(reinterpret_cast<void**>(&qsa_snap_pinned_), q_off));
                qsa_snap_pinned_cap_ = q_off;
            }
        }

        // Fork `st_prefix_d2h` right after current `st_main` prefill work!
        OPTC_CK(cudaEventRecord(ev_prefix_src_ready, st_main));
        OPTC_CK(cudaStreamWaitEvent(st_prefix_d2h, ev_prefix_src_ready, 0));
        if (z1c_debug_d2h_delay_ms > 0) {
            OPTC_CK(cudaLaunchHostFunc(
                st_prefix_d2h, &z1c_debug_sleep_cb_,
                reinterpret_cast<void*>(static_cast<intptr_t>(z1c_debug_d2h_delay_ms))));
        }

        if (gdn_s_bytes > 0) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_gdn_s, gdn_S_all, gdn_s_bytes, cudaMemcpyDeviceToHost, st_prefix_d2h));
        }
        if (gdn_c_bytes > 0) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_gdn_conv, gdn_conv_all, gdn_c_bytes, cudaMemcpyDeviceToHost, st_prefix_d2h));
        }
        if (want_fo) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_fo_k,    fo_gdn_K_all,    fo_k_bytes, cudaMemcpyDeviceToHost, st_prefix_d2h));
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_fo_v,    fo_gdn_V_all,    fo_v_bytes, cudaMemcpyDeviceToHost, st_prefix_d2h));
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_fo_dec,  fo_gdn_dec_all,  fo_d_bytes, cudaMemcpyDeviceToHost, st_prefix_d2h));
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_fo_beta, fo_gdn_beta_all, fo_d_bytes, cudaMemcpyDeviceToHost, st_prefix_d2h));
        }
        if (ple_bytes > 0) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_ple_conv, dPleConvState, ple_bytes, cudaMemcpyDeviceToHost, st_prefix_d2h));
        }
        if (ema_bytes > 0) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_router_ema, d_router_ema_state, ema_bytes, cudaMemcpyDeviceToHost, st_prefix_d2h));
        }
        if (want_logits) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_last_logits,
                                    rt.scratch.logits + static_cast<size_t>(logits_row) * s.vocab_size,
                                    log_bytes, cudaMemcpyDeviceToHost, st_prefix_d2h));
        }
        if (want_taps) {
            const int max_cap = std::max(spec_T_cap, tap_buf_cap);
            const int eff_tap_T = std::max(1, std::min(max_cap, (tap_T > 0) ? tap_T : last_tap_T));
            const int H = s.hidden_size;
            auto* dst_taps = reinterpret_cast<__nv_bfloat16*>(slab + ck.off_last_taps);
            for (int tp = 0; tp < 5; ++tp) {
                const __nv_bfloat16* src = dTapBuf + (static_cast<size_t>(tp) * eff_tap_T + (eff_tap_T - 1)) * H;
                OPTC_CK(cudaMemcpyAsync(dst_taps + static_cast<size_t>(tp) * H,
                                        src, static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st_prefix_d2h));
            }
        }
        int b_blk = -1;
        int b_r0  = 0;
        if (want_idx) {
            b_blk = (cur_pos - 1) >> 2;
            const int p0 = b_blk * 4;
            b_r0 = p0 & idx_raw_ring_mask;
            for (size_t qi = 0; qi < n_qsa; ++qi) {
                OPTC_CK(cudaMemcpyAsync(slab + ck.off_idx_raw + qi * idx_raw_per,
                                        qsa_idx_K_raw[qi] + static_cast<size_t>(b_r0) * s.idx_head_dim,
                                        idx_raw_per, cudaMemcpyDeviceToHost, st_prefix_d2h));
                if (use_defect_kidx_z2) {
                    OPTC_CK(cudaMemcpyAsync(slab + ck.off_idx_i8 + qi * idx_i8_per,
                                            qsa_idx_K_defect[qi] + static_cast<size_t>(b_blk >> 5) * 1024ULL,
                                            idx_i8_per, cudaMemcpyDeviceToHost, st_prefix_d2h));
                } else {
                    OPTC_CK(cudaMemcpyAsync(slab + ck.off_idx_i8 + qi * idx_i8_per,
                                            qsa_idx_K_i8[qi] + static_cast<size_t>(b_blk) * (s.idx_head_dim >> 2),
                                            idx_i8_per, cudaMemcpyDeviceToHost, st_prefix_d2h));
                    OPTC_CK(cudaMemcpyAsync(slab + ck.off_idx_sc + qi * idx_sc_per,
                                            qsa_idx_K_sc[qi] + b_blk,
                                            idx_sc_per, cudaMemcpyDeviceToHost, st_prefix_d2h));
                }
            }
        }
        if (want_k4_tail) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_qsa_k_tail,   qsa_K_tail_all,        k4_tail_kv_bytes,  cudaMemcpyDeviceToHost, st_prefix_d2h));
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_qsa_v_tail,   qsa_V_tail_all,        k4_tail_kv_bytes,  cudaMemcpyDeviceToHost, st_prefix_d2h));
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_qsa_tail_ids, qsa_tail_page_ids_all, k4_tail_ids_bytes, cudaMemcpyDeviceToHost, st_prefix_d2h));
        }
        if (do_l2 && qsa_snap_pinned_ != nullptr) {
            if (qsa_kv_kind == 1) {
                for (size_t i = 0; i < qsa_K_pages.size(); ++i) {
                    OPTC_CK(cudaMemcpyAsync(qsa_snap_pinned_ + qsa_off_a + i * qsa_a_per, qsa_K_pages[i], qsa_a_per, cudaMemcpyDeviceToHost, st_prefix_d2h));
                    OPTC_CK(cudaMemcpyAsync(qsa_snap_pinned_ + qsa_off_b + i * qsa_b_per, qsa_V_pages[i], qsa_b_per, cudaMemcpyDeviceToHost, st_prefix_d2h));
                }
            } else if (qsa_kv_kind == 2) {
                for (size_t i = 0; i < qsa_KV_k4v4.size(); ++i) {
                    OPTC_CK(cudaMemcpyAsync(qsa_snap_pinned_ + qsa_off_a + i * qsa_a_per, qsa_KV_k4v4[i], qsa_a_per, cudaMemcpyDeviceToHost, st_prefix_d2h));
                    OPTC_CK(cudaMemcpyAsync(qsa_snap_pinned_ + qsa_off_b + i * qsa_b_per, qsa_KV_sc[i],   qsa_b_per, cudaMemcpyDeviceToHost, st_prefix_d2h));
                }
            } else if (qsa_kv_kind == 3) {
                for (size_t i = 0; i < qsa_KV_k8v8.size(); ++i) {
                    OPTC_CK(cudaMemcpyAsync(qsa_snap_pinned_ + qsa_off_a + i * qsa_a_per, qsa_KV_k8v8[i], qsa_a_per, cudaMemcpyDeviceToHost, st_prefix_d2h));
                    OPTC_CK(cudaMemcpyAsync(qsa_snap_pinned_ + qsa_off_b + i * qsa_b_per, qsa_KV_sc[i],   qsa_b_per, cudaMemcpyDeviceToHost, st_prefix_d2h));
                }
            }
            if (want_idx && idx_i8_tot > 0) {
                if (use_defect_kidx_z2) {
                    for (size_t i = 0; i < qsa_idx_K_defect.size(); ++i) {
                        OPTC_CK(cudaMemcpyAsync(qsa_snap_pinned_ + qsa_off_i8 + i * idx_i8_layer_b, qsa_idx_K_defect[i], idx_i8_layer_b, cudaMemcpyDeviceToHost, st_prefix_d2h));
                    }
                } else {
                    for (size_t i = 0; i < qsa_idx_K_i8.size(); ++i) {
                        OPTC_CK(cudaMemcpyAsync(qsa_snap_pinned_ + qsa_off_i8 + i * idx_i8_layer_b, qsa_idx_K_i8[i], idx_i8_layer_b, cudaMemcpyDeviceToHost, st_prefix_d2h));
                        OPTC_CK(cudaMemcpyAsync(qsa_snap_pinned_ + qsa_off_sc + i * idx_sc_layer_b, qsa_idx_K_sc[i], idx_sc_layer_b, cudaMemcpyDeviceToHost, st_prefix_d2h));
                    }
                }
            }
        }

        OPTC_CK(cudaEventRecord(ev_prefix_d2h_done, st_prefix_d2h));
        prefix_d2h_gpu_pending_.store(true, std::memory_order_release);
        prefix_d2h_host_pending_.store(true, std::memory_order_release);

        scalars[1] = (cur_pos > 0) ? (cur_pos - 1) : 0;
        scalars[2] = lsa_clustered_blks;
        scalars[3] = lsa_n_clusters;

        const uint64_t pkey = hash_prefix(ids);
        ck.kv_len               = cur_pos;
        ck.token_ids            = ids;
        ck.prefix_hash          = pkey;
        ck.has_last_logits      = want_logits;
        ck.has_last_taps        = want_taps;
        ck.has_fo_gdn           = want_fo;
        ck.has_ple_conv         = (ple_bytes > 0);
        ck.has_router_ema       = (ema_bytes > 0);
        ck.has_idx_boundary     = want_idx;
        ck.has_qsa_k4v4_tail    = want_k4_tail;
        ck.lsa_clustered_blks   = lsa_clustered_blks;
        ck.lsa_n_clusters       = lsa_n_clusters;
        ck.idx_boundary_blk     = b_blk;
        ck.idx_boundary_raw_off = b_r0;
        ck.idx_boundary_raw_rows = idx_rows;
        ck.n_gdn_saved          = static_cast<int>(n_gdn);
        ck.n_qsa_saved          = static_cast<int>(n_qsa);
        ck.ple_history          = ple_history;
        ++inplace_prefix_gen_;
        ck.kv_generation        = inplace_prefix_gen_;

        if (do_l2 || z1c_debug_verify) {
            PrefixArchiveJob j;
            j.key                 = pkey;
            j.kv_len              = cur_pos;
            j.commit_l2           = do_l2;
            j.debug_verify        = z1c_debug_verify;
            j.token_ids           = ids;
            j.has_last_logits     = want_logits;
            j.has_last_taps       = want_taps;
            j.has_fo_gdn          = want_fo;
            j.has_ple_conv        = (ple_bytes > 0);
            j.has_router_ema      = (ema_bytes > 0);
            j.has_idx_boundary    = want_idx;
            j.has_qsa_k4v4_tail   = want_k4_tail;
            j.is_idx_defect       = use_defect_kidx_z2;
            j.idx_raw_row0        = b_r0;
            j.idx_raw_rows        = idx_rows;
            j.ple_history         = ple_history;
            j.slab                = slab;
            j.off_gdn_s           = ck.off_gdn_s;       j.bytes_gdn_s       = ck.bytes_gdn_s;
            j.off_gdn_conv        = ck.off_gdn_conv;    j.bytes_gdn_conv    = ck.bytes_gdn_conv;
            j.off_fo_k            = ck.off_fo_k;        j.bytes_fo_k        = ck.bytes_fo_k;
            j.off_fo_v            = ck.off_fo_v;        j.bytes_fo_v        = ck.bytes_fo_v;
            j.off_fo_dec          = ck.off_fo_dec;      j.bytes_fo_dec      = ck.bytes_fo_dec;
            j.off_fo_beta         = ck.off_fo_beta;     j.bytes_fo_beta     = ck.bytes_fo_beta;
            j.off_ple_conv        = ck.off_ple_conv;    j.bytes_ple_conv    = ck.bytes_ple_conv;
            j.off_router_ema      = ck.off_router_ema;  j.bytes_router_ema  = ck.bytes_router_ema;
            j.off_last_logits     = ck.off_last_logits; j.bytes_last_logits = ck.bytes_last_logits;
            j.off_last_taps       = ck.off_last_taps;   j.bytes_last_taps   = ck.bytes_last_taps;
            j.off_idx_raw         = ck.off_idx_raw;     j.bytes_idx_raw_total   = n_qsa * idx_raw_per;
            j.off_idx_i8_ck       = ck.off_idx_i8;      j.bytes_idx_i8_ck_total = n_qsa * idx_i8_per;
            j.off_idx_sc_ck       = ck.off_idx_sc;      j.bytes_idx_sc_ck_total = n_qsa * idx_sc_per;
            j.off_qsa_k_tail      = ck.off_qsa_k_tail;  j.bytes_qsa_k_tail      = ck.bytes_qsa_k_tail;
            j.off_qsa_v_tail      = ck.off_qsa_v_tail;  j.bytes_qsa_v_tail      = ck.bytes_qsa_v_tail;
            j.off_qsa_tail_ids    = ck.off_qsa_tail_ids; j.bytes_qsa_tail_ids   = ck.bytes_qsa_tail_ids;
            j.qsa_slab            = do_l2 ? qsa_snap_pinned_ : nullptr;
            j.qsa_kv_kind         = qsa_kv_kind;
            j.off_qsa_a           = qsa_off_a;          j.bytes_qsa_a       = qsa_a_tot;
            j.off_qsa_b           = qsa_off_b;          j.bytes_qsa_b       = qsa_b_tot;
            j.off_idx_i8          = qsa_off_i8;         j.bytes_idx_i8      = idx_i8_tot;
            j.off_idx_sc          = qsa_off_sc;         j.bytes_idx_sc      = idx_sc_tot;
            pending_z1_job_       = std::move(j);
            pending_z1_want_l2_   = true;
            pending_z1_dbg_tap_T_  = std::max(1, std::min(std::max(spec_T_cap, tap_buf_cap), (tap_T > 0) ? tap_T : last_tap_T));
            pending_z1_dbg_slab_b_ = ck.off_scalars;
            pending_z1_dbg_qsa_b_  = q_off;
            pending_z1_dbg_qsa_ap_ = qsa_a_per;
            pending_z1_dbg_qsa_bp_ = qsa_b_per;
            pending_z1_dbg_i8_lp_  = idx_i8_layer_b;
            pending_z1_dbg_sc_lp_  = idx_sc_layer_b;
        }
        pending_z1_active_ = true;

        if (!defer_argmax_and_archive) {
            finalize_prefix_checkpoint_z1(logits_row);
        }
        return true;
    }

    // Must be called AFTER `st_main` has finished the prefill LMHead (so `h_out_mapped` / `out_tokens` holds
    // exact greedy argmax) and BEFORE `sample_from_current_logits()` writes `out_tokens`!
    void finalize_prefix_checkpoint_z1(int logits_row = 0) {
        if (!pending_z1_active_) return;
        auto& ck = inplace_prefix_;
        auto* scalars = reinterpret_cast<int32_t*>(ck.pinned_slab + ck.off_scalars);
        if (ck.has_last_logits && rt.scratch.out_tokens != nullptr) {
            if (last_out_was_mapped && h_out_mapped != nullptr && logits_row >= 0 && logits_row < 64) {
                std::atomic_thread_fence(std::memory_order_acquire);
                ck.last_argmax = h_out_mapped[logits_row];
            } else {
                OPTC_CK(cudaMemcpy(&ck.last_argmax, rt.scratch.out_tokens + logits_row, sizeof(int32_t), cudaMemcpyDeviceToHost));
            }
            scalars[0] = ck.last_argmax;
        }
        if (z1c_debug_verify && pending_z1_want_l2_) {
            // Capture synchronous ground-truth reference on `st_main` (already synced after prefill; decode NOT started yet!)
            // without syncing non-blocking `st_prefix_d2h` so `OPTC_Z1C_DEBUG_D2H_DELAY_MS` stays delayed during decode!
            const auto& s = rt.shape;
            auto& j = pending_z1_job_;
            j.debug_ref_slab.assign(pending_z1_dbg_slab_b_, 0);
            uint8_t* rs = j.debug_ref_slab.data();
            if (j.bytes_gdn_s > 0) OPTC_CK(cudaMemcpyAsync(rs + j.off_gdn_s, gdn_S_all, j.bytes_gdn_s, cudaMemcpyDeviceToHost, st_main));
            if (j.bytes_gdn_conv > 0) OPTC_CK(cudaMemcpyAsync(rs + j.off_gdn_conv, gdn_conv_all, j.bytes_gdn_conv, cudaMemcpyDeviceToHost, st_main));
            if (j.has_fo_gdn) {
                OPTC_CK(cudaMemcpyAsync(rs + j.off_fo_k,    fo_gdn_K_all,    j.bytes_fo_k,    cudaMemcpyDeviceToHost, st_main));
                OPTC_CK(cudaMemcpyAsync(rs + j.off_fo_v,    fo_gdn_V_all,    j.bytes_fo_v,    cudaMemcpyDeviceToHost, st_main));
                OPTC_CK(cudaMemcpyAsync(rs + j.off_fo_dec,  fo_gdn_dec_all,  j.bytes_fo_dec,  cudaMemcpyDeviceToHost, st_main));
                OPTC_CK(cudaMemcpyAsync(rs + j.off_fo_beta, fo_gdn_beta_all, j.bytes_fo_beta, cudaMemcpyDeviceToHost, st_main));
            }
            if (j.bytes_ple_conv > 0) OPTC_CK(cudaMemcpyAsync(rs + j.off_ple_conv, dPleConvState, j.bytes_ple_conv, cudaMemcpyDeviceToHost, st_main));
            if (j.bytes_router_ema > 0) OPTC_CK(cudaMemcpyAsync(rs + j.off_router_ema, d_router_ema_state, j.bytes_router_ema, cudaMemcpyDeviceToHost, st_main));
            if (j.has_last_logits && j.bytes_last_logits > 0) {
                OPTC_CK(cudaMemcpyAsync(rs + j.off_last_logits,
                                        rt.scratch.logits + static_cast<size_t>(logits_row) * s.vocab_size,
                                        j.bytes_last_logits, cudaMemcpyDeviceToHost, st_main));
            }
            if (j.has_last_taps && j.bytes_last_taps > 0) {
                const int H = s.hidden_size;
                const int eff_tap_T = pending_z1_dbg_tap_T_;
                auto* dst_taps = reinterpret_cast<__nv_bfloat16*>(rs + j.off_last_taps);
                for (int tp = 0; tp < 5; ++tp) {
                    const __nv_bfloat16* src = dTapBuf + (static_cast<size_t>(tp) * eff_tap_T + (eff_tap_T - 1)) * H;
                    OPTC_CK(cudaMemcpyAsync(dst_taps + static_cast<size_t>(tp) * H,
                                            src, static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st_main));
                }
            }
            if (j.has_idx_boundary) {
                const size_t n_qsa = qsa_idx_K_raw.size();
                for (size_t qi = 0; qi < n_qsa; ++qi) {
                    OPTC_CK(cudaMemcpyAsync(rs + ck.off_idx_raw + qi * ck.bytes_idx_raw_per_slot,
                                            qsa_idx_K_raw[qi] + static_cast<size_t>(ck.idx_boundary_raw_off) * s.idx_head_dim,
                                            ck.bytes_idx_raw_per_slot, cudaMemcpyDeviceToHost, st_main));
                    if (use_defect_kidx_z2) {
                        OPTC_CK(cudaMemcpyAsync(rs + ck.off_idx_i8 + qi * ck.bytes_idx_i8_per_slot,
                                                qsa_idx_K_defect[qi] + static_cast<size_t>(ck.idx_boundary_blk >> 5) * 1024ULL,
                                                ck.bytes_idx_i8_per_slot, cudaMemcpyDeviceToHost, st_main));
                    } else {
                        OPTC_CK(cudaMemcpyAsync(rs + ck.off_idx_i8 + qi * ck.bytes_idx_i8_per_slot,
                                                qsa_idx_K_i8[qi] + static_cast<size_t>(ck.idx_boundary_blk) * (s.idx_head_dim >> 2),
                                                ck.bytes_idx_i8_per_slot, cudaMemcpyDeviceToHost, st_main));
                        OPTC_CK(cudaMemcpyAsync(rs + ck.off_idx_sc + qi * ck.bytes_idx_sc_per_slot,
                                                qsa_idx_K_sc[qi] + ck.idx_boundary_blk,
                                                ck.bytes_idx_sc_per_slot, cudaMemcpyDeviceToHost, st_main));
                    }
                }
            }
            if (j.commit_l2 && pending_z1_dbg_qsa_b_ > 0) {
                j.debug_ref_qsa.assign(pending_z1_dbg_qsa_b_, 0);
                uint8_t* rq = j.debug_ref_qsa.data();
                if (j.qsa_kv_kind == 1) {
                    for (size_t i = 0; i < qsa_K_pages.size(); ++i) {
                        OPTC_CK(cudaMemcpyAsync(rq + j.off_qsa_a + i * pending_z1_dbg_qsa_ap_, qsa_K_pages[i], pending_z1_dbg_qsa_ap_, cudaMemcpyDeviceToHost, st_main));
                        OPTC_CK(cudaMemcpyAsync(rq + j.off_qsa_b + i * pending_z1_dbg_qsa_bp_, qsa_V_pages[i], pending_z1_dbg_qsa_bp_, cudaMemcpyDeviceToHost, st_main));
                    }
                } else if (j.qsa_kv_kind == 2) {
                    for (size_t i = 0; i < qsa_KV_k4v4.size(); ++i) {
                        OPTC_CK(cudaMemcpyAsync(rq + j.off_qsa_a + i * pending_z1_dbg_qsa_ap_, qsa_KV_k4v4[i], pending_z1_dbg_qsa_ap_, cudaMemcpyDeviceToHost, st_main));
                        OPTC_CK(cudaMemcpyAsync(rq + j.off_qsa_b + i * pending_z1_dbg_qsa_bp_, qsa_KV_sc[i],   pending_z1_dbg_qsa_bp_, cudaMemcpyDeviceToHost, st_main));
                    }
                } else if (j.qsa_kv_kind == 3) {
                    for (size_t i = 0; i < qsa_KV_k8v8.size(); ++i) {
                        OPTC_CK(cudaMemcpyAsync(rq + j.off_qsa_a + i * pending_z1_dbg_qsa_ap_, qsa_KV_k8v8[i], pending_z1_dbg_qsa_ap_, cudaMemcpyDeviceToHost, st_main));
                        OPTC_CK(cudaMemcpyAsync(rq + j.off_qsa_b + i * pending_z1_dbg_qsa_bp_, qsa_KV_sc[i],   pending_z1_dbg_qsa_bp_, cudaMemcpyDeviceToHost, st_main));
                    }
                }
                if (j.has_idx_boundary && j.bytes_idx_i8 > 0) {
                    if (use_defect_kidx_z2) {
                        for (size_t i = 0; i < qsa_idx_K_defect.size(); ++i) {
                            OPTC_CK(cudaMemcpyAsync(rq + j.off_idx_i8 + i * pending_z1_dbg_i8_lp_, qsa_idx_K_defect[i], pending_z1_dbg_i8_lp_, cudaMemcpyDeviceToHost, st_main));
                        }
                    } else {
                        for (size_t i = 0; i < qsa_idx_K_i8.size(); ++i) {
                            OPTC_CK(cudaMemcpyAsync(rq + j.off_idx_i8 + i * pending_z1_dbg_i8_lp_, qsa_idx_K_i8[i], pending_z1_dbg_i8_lp_, cudaMemcpyDeviceToHost, st_main));
                            OPTC_CK(cudaMemcpyAsync(rq + j.off_idx_sc + i * pending_z1_dbg_sc_lp_, qsa_idx_K_sc[i], pending_z1_dbg_sc_lp_, cudaMemcpyDeviceToHost, st_main));
                        }
                    }
                }
            }
            OPTC_CK(cudaStreamSynchronize(st_main));
        }
        ck.valid = true;
        pending_z1_active_ = false;
        if (pending_z1_want_l2_) {
            pending_z1_want_l2_ = false;
            pending_z1_job_.last_argmax = ck.last_argmax;
            ensure_prefix_archive_worker();
            {
                std::lock_guard<std::mutex> lk(prefix_archive_.mu);
                // Synchronously evict LRU / existing key BEFORE releasing control so eviction semantics
                // are 100% deterministic immediately on return, and hand any unshared slot to the worker!
                if (pending_z1_job_.commit_l2 && max_prefix_cache_entries > 0) {
                    const uint64_t jkey = pending_z1_job_.key;
                    auto existing_it = prefix_cache.find(jkey);
                    if (existing_it != prefix_cache.end()) {
                        auto old_ptr = std::move(existing_it->second);
                        prefix_cache.erase(existing_it);
                        auto lit = std::find(prefix_cache_lru.begin(), prefix_cache_lru.end(), jkey);
                        if (lit != prefix_cache_lru.end()) prefix_cache_lru.erase(lit);
                        if (old_ptr && old_ptr.use_count() == 1) {
                            pending_z1_job_.reuse_snap = std::move(old_ptr);
                        }
                    } else {
                        while (prefix_cache.size() >= max_prefix_cache_entries && !prefix_cache_lru.empty()) {
                            const uint64_t evict_key = prefix_cache_lru.front();
                            prefix_cache_lru.erase(prefix_cache_lru.begin());
                            auto ev_it = prefix_cache.find(evict_key);
                            if (ev_it != prefix_cache.end()) {
                                auto old_ptr = std::move(ev_it->second);
                                prefix_cache.erase(ev_it);
                                if (!pending_z1_job_.reuse_snap && old_ptr && old_ptr.use_count() == 1) {
                                    pending_z1_job_.reuse_snap = std::move(old_ptr);
                                }
                            }
                        }
                    }
                }
                prefix_archive_.active_key = pending_z1_job_.commit_l2 ? pending_z1_job_.key : 0ULL;
                prefix_archive_.job        = std::move(pending_z1_job_);
                prefix_archive_.active     = true;
            }
            prefix_archive_.cv_work.notify_one();
        }
    }

    bool save_prefix_checkpoint_z1(const std::vector<int32_t>& ids, int logits_row = 0, int tap_T = -1, bool save_l2 = false) {
        return begin_prefix_checkpoint_z1(ids, logits_row, tap_T, save_l2, /*defer_argmax_and_archive=*/false);
    }

    void save_prefix_snapshot(const std::vector<int32_t>& ids, int logits_row = 0, int tap_T = -1) {
        wait_pending_commit_on(st_main);
        wait_prefix_archive_done();
        wait_prefix_d2h_host();
        OPTC_CK(cudaStreamSynchronize(st_main));
        const auto& s = rt.shape;
        size_t s_cnt = static_cast<size_t>(s.gdn_v_heads) * s.gdn_head_dim * s.gdn_head_dim;
        size_t c_cnt = static_cast<size_t>(2 * s.gdn_k_heads * s.gdn_head_dim + s.gdn_v_heads * s.gdn_head_dim) * 3;
        int n_pages_used = (cur_pos + 511) / 512;
        size_t kv_cnt = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 512 * s.qsa_head_dim;
        if (max_prefix_cache_entries == 0) return;
        const uint64_t key = hash_prefix(ids);
        std::shared_ptr<PrefixSnapshot> snap_ptr;
        // Reuse already-committed host buffers when updating an existing key or evicting LRU (avoids 60+ MiB VirtualAlloc zero-faults!)
        if (use_short_prefill_y1) {
            auto existing_it = prefix_cache.find(key);
            if (existing_it != prefix_cache.end()) {
                auto old_ptr = std::move(existing_it->second);
                prefix_cache.erase(existing_it);
                auto lit = std::find(prefix_cache_lru.begin(), prefix_cache_lru.end(), key);
                if (lit != prefix_cache_lru.end()) prefix_cache_lru.erase(lit);
                if (old_ptr && old_ptr.use_count() == 1) snap_ptr = std::move(old_ptr);
            } else if (prefix_cache.size() >= max_prefix_cache_entries && !prefix_cache_lru.empty()) {
                const uint64_t evict_key = prefix_cache_lru.front();
                auto ev_it = prefix_cache.find(evict_key);
                if (ev_it != prefix_cache.end()) {
                    auto old_ptr = std::move(ev_it->second);
                    prefix_cache.erase(ev_it);
                    if (old_ptr && old_ptr.use_count() == 1) snap_ptr = std::move(old_ptr);
                }
                prefix_cache_lru.erase(prefix_cache_lru.begin());
            }
        }
        if (!snap_ptr) snap_ptr = std::make_shared<PrefixSnapshot>();
        PrefixSnapshot& snap = *snap_ptr;
        snap.kv_len = cur_pos;
        snap.token_ids = ids;
        snap.has_last_logits = false;
        snap.idx_raw_row0 = 0;
        snap.idx_raw_rows = 0;
        bool async_d2h_issued = false;
        // Wave Y1c: Reuse already-transferred host pinned slab when `save_inplace_prefix_checkpoint` just ran for the
        // exact same `(cur_pos, ids)` -> eliminates duplicate 60+ MiB synchronous pageable PCIe D2H stalls on short prompts!
        const auto& ck = inplace_prefix_;
        const bool reuse_inplace_slab = use_short_prefill_y1 && ck.valid && ck.pinned_slab != nullptr
                                     && ck.kv_len == cur_pos && ck.token_ids == ids
                                     && (logits_row == 0);
        if (rt.scratch.logits != nullptr && rt.scratch.out_tokens != nullptr) {
            snap.last_logits_host.resize(static_cast<size_t>(s.vocab_size));
            if (reuse_inplace_slab && ck.has_last_logits && ck.bytes_last_logits == static_cast<size_t>(s.vocab_size) * sizeof(float)) {
                std::memcpy(snap.last_logits_host.data(), ck.pinned_slab + ck.off_last_logits, ck.bytes_last_logits);
                snap.last_argmax = ck.last_argmax;
            } else {
                OPTC_CK(cudaMemcpy(snap.last_logits_host.data(),
                                   rt.scratch.logits + static_cast<size_t>(logits_row) * s.vocab_size,
                                   static_cast<size_t>(s.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost));
                if (last_out_was_mapped && h_out_mapped != nullptr && logits_row >= 0 && logits_row < 64) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    snap.last_argmax = h_out_mapped[logits_row];
                } else {
                    OPTC_CK(cudaMemcpy(&snap.last_argmax, rt.scratch.out_tokens + logits_row, sizeof(int32_t), cudaMemcpyDeviceToHost));
                }
            }
            snap.has_last_logits = true;
        }
        if (dTapBuf != nullptr) {
            const int max_cap = std::max(spec_T_cap, tap_buf_cap);
            const int eff_tap_T = std::max(1, std::min(max_cap, (tap_T > 0) ? tap_T : last_tap_T));
            const int H = s.hidden_size;
            snap.last_taps_host.resize(static_cast<size_t>(5) * H);
            if (reuse_inplace_slab && ck.has_last_taps && ck.bytes_last_taps == static_cast<size_t>(5) * H * sizeof(__nv_bfloat16)) {
                std::memcpy(snap.last_taps_host.data(), ck.pinned_slab + ck.off_last_taps, ck.bytes_last_taps);
            } else {
                for (int tp = 0; tp < 5; ++tp) {
                    const __nv_bfloat16* src = dTapBuf + (static_cast<size_t>(tp) * eff_tap_T + (eff_tap_T - 1)) * H;
                    OPTC_CK(cudaMemcpy(snap.last_taps_host.data() + static_cast<size_t>(tp) * H,
                                       src, static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                }
            }
        }
        snap.gdn_states_host.resize(gdn_S.size() * s_cnt);
        snap.conv_states_host.resize(gdn_conv.size() * c_cnt);
        if (reuse_inplace_slab && ck.bytes_gdn_s == gdn_S.size() * s_cnt * 4 && ck.bytes_gdn_conv == gdn_conv.size() * c_cnt * 2) {
            if (ck.bytes_gdn_s > 0) std::memcpy(snap.gdn_states_host.data(), ck.pinned_slab + ck.off_gdn_s, ck.bytes_gdn_s);
            if (ck.bytes_gdn_conv > 0) std::memcpy(snap.conv_states_host.data(), ck.pinned_slab + ck.off_gdn_conv, ck.bytes_gdn_conv);
        } else {
            if (gdn_S_all && !gdn_S.empty()) {
                OPTC_CK(cudaMemcpy(snap.gdn_states_host.data(), gdn_S_all, gdn_S.size() * s_cnt * 4, cudaMemcpyDeviceToHost));
            } else {
                for (size_t i = 0; i < gdn_S.size(); ++i)
                    OPTC_CK(cudaMemcpy(snap.gdn_states_host.data() + i * s_cnt, gdn_S[i], s_cnt * 4, cudaMemcpyDeviceToHost));
            }
            if (gdn_conv_all && !gdn_conv.empty()) {
                OPTC_CK(cudaMemcpy(snap.conv_states_host.data(), gdn_conv_all, gdn_conv.size() * c_cnt * 2, cudaMemcpyDeviceToHost));
            } else {
                for (size_t i = 0; i < gdn_conv.size(); ++i)
                    OPTC_CK(cudaMemcpy(snap.conv_states_host.data() + i * c_cnt, gdn_conv[i], c_cnt * 2, cudaMemcpyDeviceToHost));
            }
        }
        if (fo_gdn_K_all && !gdn_S.empty()) {
            const size_t n_gdn = gdn_S.size();
            const size_t fk = n_gdn * 16 * s.gdn_k_heads * s.gdn_head_dim;
            const size_t fv = n_gdn * 16 * s.gdn_v_heads * s.gdn_head_dim;
            const size_t fd = n_gdn * 16 * s.gdn_v_heads;
            snap.fo_gdn_k_host.resize(fk); snap.fo_gdn_v_host.resize(fv);
            snap.fo_gdn_dec_host.resize(fd); snap.fo_gdn_beta_host.resize(fd);
            if (reuse_inplace_slab && ck.has_fo_gdn && ck.bytes_fo_k == fk * 2 && ck.bytes_fo_v == fv * 2 && ck.bytes_fo_dec == fd * 4) {
                std::memcpy(snap.fo_gdn_k_host.data(),    ck.pinned_slab + ck.off_fo_k,    fk * 2);
                std::memcpy(snap.fo_gdn_v_host.data(),    ck.pinned_slab + ck.off_fo_v,    fv * 2);
                std::memcpy(snap.fo_gdn_dec_host.data(),  ck.pinned_slab + ck.off_fo_dec,  fd * 4);
                std::memcpy(snap.fo_gdn_beta_host.data(), ck.pinned_slab + ck.off_fo_beta, fd * 4);
            } else {
                OPTC_CK(cudaMemcpy(snap.fo_gdn_k_host.data(),    fo_gdn_K_all,    fk * 2, cudaMemcpyDeviceToHost));
                OPTC_CK(cudaMemcpy(snap.fo_gdn_v_host.data(),    fo_gdn_V_all,    fv * 2, cudaMemcpyDeviceToHost));
                OPTC_CK(cudaMemcpy(snap.fo_gdn_dec_host.data(),  fo_gdn_dec_all,  fd * 4, cudaMemcpyDeviceToHost));
                OPTC_CK(cudaMemcpy(snap.fo_gdn_beta_host.data(), fo_gdn_beta_all, fd * 4, cudaMemcpyDeviceToHost));
            }
        }
        if (kv_cnt > 0 && !qsa_K_pages.empty()) {
            if (qsa_K_pages[0] != nullptr) {
                snap.qsa_k_host.resize(qsa_K_pages.size() * kv_cnt);
                snap.qsa_v_host.resize(qsa_V_pages.size() * kv_cnt);
                for (size_t i = 0; i < qsa_K_pages.size(); ++i) {
                    OPTC_CK(cudaMemcpyAsync(snap.qsa_k_host.data() + i * kv_cnt, qsa_K_pages[i], kv_cnt * 2, cudaMemcpyDeviceToHost, st_main));
                    OPTC_CK(cudaMemcpyAsync(snap.qsa_v_host.data() + i * kv_cnt, qsa_V_pages[i], kv_cnt * 2, cudaMemcpyDeviceToHost, st_main));
                }
                async_d2h_issued = true;
            } else if (!qsa_KV_k4v4.empty()) {
                const size_t k4_cnt = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 128 * 1024;
                const size_t sc_cnt = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 128 * 8;
                snap.qsa_k4v4_host.resize(qsa_KV_k4v4.size() * k4_cnt);
                snap.qsa_kv_sc_host.resize(qsa_KV_sc.size() * sc_cnt);
                for (size_t i = 0; i < qsa_KV_k4v4.size(); ++i) {
                    OPTC_CK(cudaMemcpyAsync(snap.qsa_k4v4_host.data() + i * k4_cnt, qsa_KV_k4v4[i], k4_cnt, cudaMemcpyDeviceToHost, st_main));
                    OPTC_CK(cudaMemcpyAsync(snap.qsa_kv_sc_host.data() + i * sc_cnt, qsa_KV_sc[i], sc_cnt * sizeof(float), cudaMemcpyDeviceToHost, st_main));
                }
                if (qsa_k4v4_tail_pages > 0 && qsa_K_tail_all != nullptr && qsa_V_tail_all != nullptr && qsa_tail_page_ids_all != nullptr && !qsa_K_tail.empty()) {
                    const size_t tail_elems = qsa_K_tail.size() * static_cast<size_t>(qsa_k4v4_tail_pages) * s.qsa_kv_heads * 512ULL * s.qsa_head_dim;
                    const size_t ids_elems  = qsa_K_tail.size() * static_cast<size_t>(kernels::qsa_k4v4::kMaxTailPages);
                    snap.qsa_k_tail_host.resize(tail_elems);
                    snap.qsa_v_tail_host.resize(tail_elems);
                    snap.qsa_tail_ids_host.resize(ids_elems);
                    if (reuse_inplace_slab && ck.has_qsa_k4v4_tail && ck.bytes_qsa_k_tail == tail_elems * sizeof(__half) && ck.bytes_qsa_tail_ids == ids_elems * sizeof(int32_t)) {
                        std::memcpy(snap.qsa_k_tail_host.data(),   ck.pinned_slab + ck.off_qsa_k_tail,   ck.bytes_qsa_k_tail);
                        std::memcpy(snap.qsa_v_tail_host.data(),   ck.pinned_slab + ck.off_qsa_v_tail,   ck.bytes_qsa_v_tail);
                        std::memcpy(snap.qsa_tail_ids_host.data(), ck.pinned_slab + ck.off_qsa_tail_ids, ck.bytes_qsa_tail_ids);
                    } else {
                        OPTC_CK(cudaMemcpyAsync(snap.qsa_k_tail_host.data(),   qsa_K_tail_all,        tail_elems * sizeof(__half),  cudaMemcpyDeviceToHost, st_main));
                        OPTC_CK(cudaMemcpyAsync(snap.qsa_v_tail_host.data(),   qsa_V_tail_all,        tail_elems * sizeof(__half),  cudaMemcpyDeviceToHost, st_main));
                        OPTC_CK(cudaMemcpyAsync(snap.qsa_tail_ids_host.data(), qsa_tail_page_ids_all, ids_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, st_main));
                    }
                } else {
                    snap.qsa_k_tail_host.clear();
                    snap.qsa_v_tail_host.clear();
                    snap.qsa_tail_ids_host.clear();
                }
                async_d2h_issued = true;
            } else if (!qsa_KV_k8v8.empty()) {
                const size_t k8_cnt = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 128 * 2048;
                const size_t sc_cnt = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 128 * 8;
                snap.qsa_k8v8_host.resize(qsa_KV_k8v8.size() * k8_cnt);
                snap.qsa_kv_sc_host.resize(qsa_KV_sc.size() * sc_cnt);
                for (size_t i = 0; i < qsa_KV_k8v8.size(); ++i) {
                    OPTC_CK(cudaMemcpyAsync(snap.qsa_k8v8_host.data() + i * k8_cnt, qsa_KV_k8v8[i], k8_cnt, cudaMemcpyDeviceToHost, st_main));
                    OPTC_CK(cudaMemcpyAsync(snap.qsa_kv_sc_host.data() + i * sc_cnt, qsa_KV_sc[i], sc_cnt * sizeof(float), cudaMemcpyDeviceToHost, st_main));
                }
                async_d2h_issued = true;
            }
        }
        if (dPleConvState) {
            size_t pc_cnt = static_cast<size_t>(4 * s.hidden_size) * 12;
            snap.ple_conv_host.resize(pc_cnt);
            if (reuse_inplace_slab && ck.has_ple_conv && ck.bytes_ple_conv == pc_cnt * 2) {
                std::memcpy(snap.ple_conv_host.data(), ck.pinned_slab + ck.off_ple_conv, ck.bytes_ple_conv);
            } else {
                OPTC_CK(cudaMemcpy(snap.ple_conv_host.data(), dPleConvState, pc_cnt * 2, cudaMemcpyDeviceToHost));
            }
        }
        if (has_causal_ema_router_ && d_router_ema_state != nullptr) {
            const size_t ema_cnt = static_cast<size_t>(s.n_layers) * s.n_experts;
            snap.router_ema_host.resize(ema_cnt);
            if (reuse_inplace_slab && ck.has_router_ema && ck.bytes_router_ema == ema_cnt * sizeof(float)) {
                std::memcpy(snap.router_ema_host.data(), ck.pinned_slab + ck.off_router_ema, ck.bytes_router_ema);
            } else {
                OPTC_CK(cudaMemcpy(snap.router_ema_host.data(), d_router_ema_state, ema_cnt * sizeof(float), cudaMemcpyDeviceToHost));
            }
        }
        snap.ple_history = ple_history;
        if (!qsa_idx_K_raw.empty() && cur_pos > 0) {
            const int n_blks_used = (cur_pos + 3) / 4;
            const size_t i8_cnt = static_cast<size_t>(n_blks_used) * (s.idx_head_dim >> 2);
            const size_t def_b  = use_defect_kidx_z2 ? kernels::defect_kidx_buf_bytes(n_blks_used) : 0ULL;
            if (use_defect_kidx_z2) {
                snap.idx_k_defect_host.resize(qsa_idx_K_defect.size() * def_b);
                snap.idx_k_i8_host.clear();
                snap.idx_k_sc_host.clear();
            } else {
                snap.idx_k_i8_host.resize(qsa_idx_K_i8.size() * i8_cnt);
                snap.idx_k_sc_host.resize(qsa_idx_K_sc.size() * n_blks_used);
                snap.idx_k_defect_host.clear();
            }
            if (use_short_prefill_y1) {
                // Only the 4 boundary rows [p0..p0+3] of qsa_idx_K_raw are needed on restore (20 KB vs 80 MiB ring!)
                const int p0   = (cur_pos - 1) & ~3;
                const int row0 = p0 & idx_raw_ring_mask;
                const int rows = std::min(4, idx_raw_ring_cap);
                const size_t r_cnt = static_cast<size_t>(rows) * s.idx_head_dim;
                snap.idx_raw_row0 = row0;
                snap.idx_raw_rows = rows;
                snap.idx_k_raw_host.resize(qsa_idx_K_raw.size() * r_cnt);
                const bool reuse_raw = reuse_inplace_slab && ck.has_idx_boundary
                                    && ck.idx_boundary_raw_off == row0 && ck.idx_boundary_raw_rows == rows
                                    && ck.bytes_idx_raw_per_slot == r_cnt * sizeof(float);
                if (reuse_raw) {
                    std::memcpy(snap.idx_k_raw_host.data(), ck.pinned_slab + ck.off_idx_raw,
                                qsa_idx_K_raw.size() * r_cnt * sizeof(float));
                }
                for (size_t i = 0; i < qsa_idx_K_raw.size(); ++i) {
                    if (!reuse_raw) {
                        OPTC_CK(cudaMemcpyAsync(snap.idx_k_raw_host.data() + i * r_cnt,
                                                qsa_idx_K_raw[i] + static_cast<size_t>(row0) * s.idx_head_dim,
                                                r_cnt * sizeof(float), cudaMemcpyDeviceToHost, st_main));
                    }
                    if (use_defect_kidx_z2) {
                        OPTC_CK(cudaMemcpyAsync(snap.idx_k_defect_host.data() + i * def_b, qsa_idx_K_defect[i], def_b, cudaMemcpyDeviceToHost, st_main));
                    } else {
                        OPTC_CK(cudaMemcpyAsync(snap.idx_k_i8_host.data() + i * i8_cnt, qsa_idx_K_i8[i], i8_cnt * 4, cudaMemcpyDeviceToHost, st_main));
                        OPTC_CK(cudaMemcpyAsync(snap.idx_k_sc_host.data() + i * n_blks_used, qsa_idx_K_sc[i], n_blks_used * 4, cudaMemcpyDeviceToHost, st_main));
                    }
                }
                async_d2h_issued = true;
            } else {
                const size_t r_cnt = static_cast<size_t>(idx_raw_ring_cap) * s.idx_head_dim;
                snap.idx_k_raw_host.resize(qsa_idx_K_raw.size() * r_cnt);
                for (size_t i = 0; i < qsa_idx_K_raw.size(); ++i) {
                    OPTC_CK(cudaMemcpy(snap.idx_k_raw_host.data() + i * r_cnt, qsa_idx_K_raw[i], r_cnt * 4, cudaMemcpyDeviceToHost));
                    if (use_defect_kidx_z2) {
                        OPTC_CK(cudaMemcpy(snap.idx_k_defect_host.data() + i * def_b, qsa_idx_K_defect[i], def_b, cudaMemcpyDeviceToHost));
                    } else {
                        OPTC_CK(cudaMemcpy(snap.idx_k_i8_host.data() + i * i8_cnt, qsa_idx_K_i8[i], i8_cnt * 4, cudaMemcpyDeviceToHost));
                        OPTC_CK(cudaMemcpy(snap.idx_k_sc_host.data() + i * n_blks_used, qsa_idx_K_sc[i], n_blks_used * 4, cudaMemcpyDeviceToHost));
                    }
                }
            }
        }
        if (async_d2h_issued) {
            OPTC_CK(cudaStreamSynchronize(st_main));
        }
        auto lru_it = std::find(prefix_cache_lru.begin(), prefix_cache_lru.end(), key);
        if (lru_it != prefix_cache_lru.end()) prefix_cache_lru.erase(lru_it);
        while (prefix_cache.find(key) == prefix_cache.end() &&
               prefix_cache.size() >= max_prefix_cache_entries &&
               !prefix_cache_lru.empty()) {
            prefix_cache.erase(prefix_cache_lru.front());
            prefix_cache_lru.erase(prefix_cache_lru.begin());
        }
        std::shared_ptr<const PrefixSnapshot> disk_snap = snap_ptr;
        prefix_cache[key] = std::move(snap_ptr);
        prefix_cache_lru.push_back(key);
        if (disk_snap && disk_kv_cache_ != nullptr) {
            (void)write_prefix_snapshot_to_disk_(*disk_snap);
        }
    }

    // Wave M6 Lever #5: Persistent NVMe Disk KV Cache (`--kv-cache-dir`)
    void configure_disk_kv_cache(
        const std::string& cache_dir,
        size_t max_gb,
        const std::string& model_fingerprint,
        const std::string& kv_mode
    ) {
        std::lock_guard<std::mutex> lk(disk_kv_mu_);
        if (cache_dir.empty()) {
            disk_kv_cache_.reset();
            disk_model_fp_.clear();
            disk_kv_mode_.clear();
            return;
        }
        const uint64_t eff_gb = static_cast<uint64_t>(std::max<size_t>(1, max_gb));
        disk_kv_cache_ = std::make_unique<DiskKvCache>(
            std::filesystem::path(cache_dir), eff_gb * 1024ULL * 1024ULL * 1024ULL);
        disk_model_fp_ = model_fingerprint;
        disk_kv_mode_  = kv_mode;
    }

    bool serialize_prefix_snapshot_(const PrefixSnapshot& snap, std::vector<uint8_t>& out) const {
        out.clear();
        if (snap.kv_len <= 0 || snap.token_ids.empty()) return false;
        const auto& s = rt.shape;
        auto append_raw = [&](const void* p, size_t n) {
            if (n == 0) return;
            const size_t off = out.size();
            out.resize(off + n);
            std::memcpy(out.data() + off, p, n);
        };
        auto append_u32 = [&](uint32_t v) { append_raw(&v, sizeof(v)); };
        auto append_i32 = [&](int32_t v) { append_raw(&v, sizeof(v)); };
        auto append_u64 = [&](uint64_t v) { append_raw(&v, sizeof(v)); };
        auto append_vec = [&](const auto& vec) {
            const uint64_t n_bytes = static_cast<uint64_t>(vec.size()) * sizeof(typename std::decay_t<decltype(vec)>::value_type);
            append_u64(n_bytes);
            if (n_bytes > 0) append_raw(vec.data(), static_cast<size_t>(n_bytes));
        };

        static constexpr char kMagic[8] = {'Q', '4', 'S', 'N', '0', '0', '0', '1'};
        append_raw(kMagic, 8);
        append_u32(1u); // version
        // Model shape + mode signature
        append_i32(s.n_layers);
        append_i32(s.hidden_size);
        append_i32(s.vocab_size);
        append_i32(s.gdn_k_heads);
        append_i32(s.gdn_v_heads);
        append_i32(s.gdn_head_dim);
        append_i32(s.qsa_kv_heads);
        append_i32(s.qsa_head_dim);
        append_i32(s.idx_head_dim);
        append_i32(static_cast<int32_t>(qsa_K_pages.size()));
        append_i32(static_cast<int32_t>(gdn_S.size()));
        append_i32(qsa_k4v4_tail_pages);
        append_u32((k4v4_only_kv ? 1u : 0u) | (k8v8_only_kv ? 2u : 0u) | (use_defect_kidx_z2 ? 4u : 0u));
        // Scalars
        append_i32(snap.kv_len);
        append_i32(snap.last_argmax);
        append_u32(snap.has_last_logits ? 1u : 0u);
        append_i32(snap.idx_raw_row0);
        append_i32(snap.idx_raw_rows);
        append_i32(snap.ple_history.prev1);
        append_i32(snap.ple_history.prev2);
        // Vectors
        append_vec(snap.token_ids);
        append_vec(snap.last_logits_host);
        append_vec(snap.last_taps_host);
        append_vec(snap.gdn_states_host);
        append_vec(snap.conv_states_host);
        append_vec(snap.qsa_k_host);
        append_vec(snap.qsa_v_host);
        append_vec(snap.qsa_k8v8_host);
        append_vec(snap.qsa_k4v4_host);
        append_vec(snap.qsa_kv_sc_host);
        append_vec(snap.qsa_k_tail_host);
        append_vec(snap.qsa_v_tail_host);
        append_vec(snap.qsa_tail_ids_host);
        append_vec(snap.ple_conv_host);
        append_vec(snap.idx_k_raw_host);
        append_vec(snap.idx_k_i8_host);
        append_vec(snap.idx_k_sc_host);
        append_vec(snap.idx_k_defect_host);
        append_vec(snap.fo_gdn_k_host);
        append_vec(snap.fo_gdn_v_host);
        append_vec(snap.fo_gdn_dec_host);
        append_vec(snap.fo_gdn_beta_host);
        append_vec(snap.router_ema_host);
        return true;
    }

    bool deserialize_prefix_snapshot_(const std::vector<uint8_t>& buf, PrefixSnapshot& snap) const {
        size_t pos = 0;
        auto read_raw = [&](void* dst, size_t n) -> bool {
            if (n > buf.size() - pos) return false;
            if (n > 0) std::memcpy(dst, buf.data() + pos, n);
            pos += n;
            return true;
        };
        auto read_u32 = [&](uint32_t& v) -> bool { return read_raw(&v, sizeof(v)); };
        auto read_i32 = [&](int32_t& v) -> bool { return read_raw(&v, sizeof(v)); };
        auto read_u64 = [&](uint64_t& v) -> bool { return read_raw(&v, sizeof(v)); };
        auto read_vec = [&](auto& vec) -> bool {
            using ElemT = typename std::decay_t<decltype(vec)>::value_type;
            uint64_t n_bytes = 0;
            if (!read_u64(n_bytes)) return false;
            if ((n_bytes % sizeof(ElemT)) != 0 || n_bytes > (buf.size() - pos)) return false;
            if (n_bytes == 0) {
                // Keep 0-capacity invariant for BF16 vectors in K4V4/K8V8-only modes!
                return true;
            }
            vec.resize(static_cast<size_t>(n_bytes / sizeof(ElemT)));
            return read_raw(vec.data(), static_cast<size_t>(n_bytes));
        };

        char magic[8]{};
        uint32_t ver = 0;
        if (!read_raw(magic, 8) || std::memcmp(magic, "Q4SN0001", 8) != 0) return false;
        if (!read_u32(ver) || ver != 1u) return false;

        const auto& s = rt.shape;
        int32_t nl = 0, hs = 0, vs = 0, gkh = 0, gvh = 0, ghd = 0, qkh = 0, qhd = 0, ihd = 0, nq = 0, ng = 0, tp = 0;
        uint32_t mflags = 0;
        if (!read_i32(nl) || !read_i32(hs) || !read_i32(vs) ||
            !read_i32(gkh) || !read_i32(gvh) || !read_i32(ghd) ||
            !read_i32(qkh) || !read_i32(qhd) || !read_i32(ihd) ||
            !read_i32(nq) || !read_i32(ng) || !read_i32(tp) || !read_u32(mflags)) {
            return false;
        }
        const uint32_t exp_flags = (k4v4_only_kv ? 1u : 0u) | (k8v8_only_kv ? 2u : 0u) | (use_defect_kidx_z2 ? 4u : 0u);
        if (nl != s.n_layers || hs != s.hidden_size || vs != s.vocab_size ||
            gkh != s.gdn_k_heads || gvh != s.gdn_v_heads || ghd != s.gdn_head_dim ||
            qkh != s.qsa_kv_heads || qhd != s.qsa_head_dim || ihd != s.idx_head_dim ||
            nq != static_cast<int32_t>(qsa_K_pages.size()) || ng != static_cast<int32_t>(gdn_S.size()) ||
            tp != qsa_k4v4_tail_pages || mflags != exp_flags) {
            return false;
        }

        uint32_t has_lg = 0;
        if (!read_i32(snap.kv_len) || !read_i32(snap.last_argmax) || !read_u32(has_lg) ||
            !read_i32(snap.idx_raw_row0) || !read_i32(snap.idx_raw_rows) ||
            !read_i32(snap.ple_history.prev1) || !read_i32(snap.ple_history.prev2)) {
            return false;
        }
        snap.has_last_logits = (has_lg != 0u);
        if (snap.kv_len <= 0 || snap.kv_len > max_seq_cap) return false;

        if (!read_vec(snap.token_ids) ||
            !read_vec(snap.last_logits_host) ||
            !read_vec(snap.last_taps_host) ||
            !read_vec(snap.gdn_states_host) ||
            !read_vec(snap.conv_states_host) ||
            !read_vec(snap.qsa_k_host) ||
            !read_vec(snap.qsa_v_host) ||
            !read_vec(snap.qsa_k8v8_host) ||
            !read_vec(snap.qsa_k4v4_host) ||
            !read_vec(snap.qsa_kv_sc_host) ||
            !read_vec(snap.qsa_k_tail_host) ||
            !read_vec(snap.qsa_v_tail_host) ||
            !read_vec(snap.qsa_tail_ids_host) ||
            !read_vec(snap.ple_conv_host) ||
            !read_vec(snap.idx_k_raw_host) ||
            !read_vec(snap.idx_k_i8_host) ||
            !read_vec(snap.idx_k_sc_host) ||
            !read_vec(snap.idx_k_defect_host) ||
            !read_vec(snap.fo_gdn_k_host) ||
            !read_vec(snap.fo_gdn_v_host) ||
            !read_vec(snap.fo_gdn_dec_host) ||
            !read_vec(snap.fo_gdn_beta_host) ||
            !read_vec(snap.router_ema_host)) {
            return false;
        }
        if (pos != buf.size() || static_cast<int>(snap.token_ids.size()) != snap.kv_len) return false;
        return true;
    }

    bool write_prefix_snapshot_to_disk_(const PrefixSnapshot& snap) {
        std::vector<uint8_t> payload;
        if (!serialize_prefix_snapshot_(snap, payload)) return false;
        const std::string phex = DiskKvCache::hash_tokens_hex(snap.token_ids);
        std::lock_guard<std::mutex> dlk(disk_kv_mu_);
        if (!disk_kv_cache_) return false;
        return disk_kv_cache_->put(
            disk_model_fp_, phex, disk_kv_mode_,
            static_cast<uint64_t>(snap.token_ids.size()),
            payload.data(), payload.size()) == DiskKvStatus::kOk;
    }

    size_t flush_prefix_cache_to_disk() {
        wait_prefix_archive_done();
        std::vector<std::shared_ptr<const PrefixSnapshot>> snaps;
        {
            std::lock_guard<std::mutex> lk(prefix_archive_.mu);
            snaps.reserve(prefix_cache_lru.size());
            for (uint64_t k : prefix_cache_lru) {
                auto it = prefix_cache.find(k);
                if (it != prefix_cache.end() && it->second) snaps.push_back(it->second);
            }
        }
        size_t written = 0;
        for (const auto& sp : snaps) {
            if (write_prefix_snapshot_to_disk_(*sp)) ++written;
        }
        return written;
    }

    size_t warm_prefix_cache_from_disk() {
        wait_prefix_archive_done();
        std::vector<DiskKvEntryMeta> entries;
        std::string fp, kv_m;
        {
            std::lock_guard<std::mutex> dlk(disk_kv_mu_);
            if (!disk_kv_cache_) return 0;
            fp = disk_model_fp_;
            kv_m = disk_kv_mode_;
            entries = disk_kv_cache_->list_entries(fp);
        }
        if (entries.empty() || max_prefix_cache_entries == 0) return 0;

        // entries are MRU-first; pick up to max_prefix_cache_entries matching kv_mode, then insert oldest-first
        std::vector<DiskKvEntryMeta> chosen;
        for (const auto& m : entries) {
            if (m.kv_mode != kv_m) continue;
            chosen.push_back(m);
            if (chosen.size() >= max_prefix_cache_entries) break;
        }
        size_t warmed = 0;
        for (auto it = chosen.rbegin(); it != chosen.rend(); ++it) {
            std::vector<uint8_t> payload;
            DiskKvStatus st = DiskKvStatus::kNotFound;
            {
                std::lock_guard<std::mutex> dlk(disk_kv_mu_);
                if (!disk_kv_cache_) break;
                st = disk_kv_cache_->get(fp, it->prefix_hash_hex, kv_m, payload);
            }
            if (st != DiskKvStatus::kOk) continue;
            auto snap_ptr = std::make_shared<PrefixSnapshot>();
            if (!deserialize_prefix_snapshot_(payload, *snap_ptr)) continue;
            const uint64_t key = hash_prefix(snap_ptr->token_ids);
            std::lock_guard<std::mutex> mlk(prefix_archive_.mu);
            auto lru_it = std::find(prefix_cache_lru.begin(), prefix_cache_lru.end(), key);
            if (lru_it != prefix_cache_lru.end()) prefix_cache_lru.erase(lru_it);
            while (prefix_cache.find(key) == prefix_cache.end() &&
                   prefix_cache.size() >= max_prefix_cache_entries &&
                   !prefix_cache_lru.empty()) {
                prefix_cache.erase(prefix_cache_lru.front());
                prefix_cache_lru.erase(prefix_cache_lru.begin());
            }
            prefix_cache[key] = std::move(snap_ptr);
            prefix_cache_lru.push_back(key);
            ++warmed;
        }
        return warmed;
    }

    bool try_restore_prefix(const std::vector<int32_t>& ids) {
        wait_pending_commit_on(st_main);
        const uint64_t key = hash_prefix(ids);
        // Wave Z1c (R1): Grab immutable shared_ptr under lock; wait ONLY if an in-flight archive IS for `key`!
        // Never stall on an unrelated in-flight archive and never stage through `ck.pinned_slab`!
        std::shared_ptr<const PrefixSnapshot> snap_ptr;
        {
            std::unique_lock<std::mutex> lk(prefix_archive_.mu);
            if (prefix_archive_.active && prefix_archive_.active_key == key) {
                prefix_archive_.cv_done.wait(lk, [&]() { return !prefix_archive_.active; });
            }
            auto it = prefix_cache.find(key);
            if (it != prefix_cache.end() && it->second && it->second->token_ids == ids) {
                auto lru_it = std::find(prefix_cache_lru.begin(), prefix_cache_lru.end(), key);
                if (lru_it != prefix_cache_lru.end()) {
                    prefix_cache_lru.erase(lru_it);
                    prefix_cache_lru.push_back(key);
                }
                snap_ptr = it->second;
            }
        }
        // Wave M6 Lever #5: Prefix-miss NVMe Disk KV Cache fallback restore
        if (!snap_ptr && disk_kv_cache_ != nullptr && !ids.empty()) {
            std::vector<uint8_t> payload;
            DiskKvStatus dst = DiskKvStatus::kNotFound;
            {
                std::lock_guard<std::mutex> dlk(disk_kv_mu_);
                if (disk_kv_cache_) {
                    dst = disk_kv_cache_->get(disk_model_fp_, DiskKvCache::hash_tokens_hex(ids), disk_kv_mode_, payload);
                }
            }
            if (dst == DiskKvStatus::kOk) {
                auto loaded = std::make_shared<PrefixSnapshot>();
                if (deserialize_prefix_snapshot_(payload, *loaded) && loaded->token_ids == ids) {
                    std::lock_guard<std::mutex> mlk(prefix_archive_.mu);
                    if (max_prefix_cache_entries > 0) {
                        auto lru_it = std::find(prefix_cache_lru.begin(), prefix_cache_lru.end(), key);
                        if (lru_it != prefix_cache_lru.end()) prefix_cache_lru.erase(lru_it);
                        while (prefix_cache.find(key) == prefix_cache.end() &&
                               prefix_cache.size() >= max_prefix_cache_entries &&
                               !prefix_cache_lru.empty()) {
                            prefix_cache.erase(prefix_cache_lru.front());
                            prefix_cache_lru.erase(prefix_cache_lru.begin());
                        }
                        prefix_cache[key] = loaded;
                        prefix_cache_lru.push_back(key);
                    }
                    snap_ptr = loaded;
                }
            }
        }
        if (!snap_ptr) return false;
        const auto& snap = *snap_ptr;
        // Restoring a host PrefixSnapshot overwrites GPU QSA KV pages & indexer blocks -> invalidate in-place checkpoint!
        // Note: `invalidate_inplace_prefix()` does NOT touch `ck.pinned_slab` or `qsa_snap_pinned_`, so any unrelated
        // background archive reading those slabs concurrently remains 100% race-free!
        invalidate_inplace_prefix();
        ensure_fixed_origin_gdn();
        const auto& s = rt.shape;
        size_t s_cnt = static_cast<size_t>(s.gdn_v_heads) * s.gdn_head_dim * s.gdn_head_dim;
        size_t c_cnt = static_cast<size_t>(2 * s.gdn_k_heads * s.gdn_head_dim + s.gdn_v_heads * s.gdn_head_dim) * 3;
        int n_pages_used = (snap.kv_len + 511) / 512;
        size_t kv_cnt = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 512 * s.qsa_head_dim;

        if (use_short_ttft_z1 && gdn_S_all && !gdn_S.empty()) {
            OPTC_CK(cudaMemcpyAsync(gdn_S_all, snap.gdn_states_host.data(), gdn_S.size() * s_cnt * 4, cudaMemcpyHostToDevice, st_main));
        } else {
            for (size_t i = 0; i < gdn_S.size(); ++i)
                OPTC_CK(cudaMemcpyAsync(gdn_S[i], snap.gdn_states_host.data() + i * s_cnt, s_cnt * 4, cudaMemcpyHostToDevice, st_main));
        }
        if (use_short_ttft_z1 && gdn_conv_all && !gdn_conv.empty()) {
            OPTC_CK(cudaMemcpyAsync(gdn_conv_all, snap.conv_states_host.data(), gdn_conv.size() * c_cnt * 2, cudaMemcpyHostToDevice, st_main));
        } else {
            for (size_t i = 0; i < gdn_conv.size(); ++i)
                OPTC_CK(cudaMemcpyAsync(gdn_conv[i], snap.conv_states_host.data() + i * c_cnt, c_cnt * 2, cudaMemcpyHostToDevice, st_main));
        }
        if (fo_gdn_K_all && !snap.fo_gdn_k_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(fo_gdn_K_all,    snap.fo_gdn_k_host.data(),    snap.fo_gdn_k_host.size() * 2,    cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(fo_gdn_V_all,    snap.fo_gdn_v_host.data(),    snap.fo_gdn_v_host.size() * 2,    cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(fo_gdn_dec_all,  snap.fo_gdn_dec_host.data(),  snap.fo_gdn_dec_host.size() * 4,  cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(fo_gdn_beta_all, snap.fo_gdn_beta_host.data(), snap.fo_gdn_beta_host.size() * 4, cudaMemcpyHostToDevice, st_main));
        }
        if (kv_cnt > 0 && !qsa_K_pages.empty()) {
            if (!ensure_vmm_kv_committed(snap.kv_len, st_main)) return false;
            if (qsa_K_pages[0] != nullptr && !snap.qsa_k_host.empty()) {
                for (size_t i = 0; i < qsa_K_pages.size(); ++i) {
                    OPTC_CK(cudaMemcpyAsync(qsa_K_pages[i], snap.qsa_k_host.data() + i * kv_cnt, kv_cnt * 2, cudaMemcpyHostToDevice, st_main));
                    OPTC_CK(cudaMemcpyAsync(qsa_V_pages[i], snap.qsa_v_host.data() + i * kv_cnt, kv_cnt * 2, cudaMemcpyHostToDevice, st_main));
                    if (i < qsa_KV_k8v8.size() && qsa_KV_k8v8[i] != nullptr) {
                        kernels::qsa_quantize_bf16_pages_to_k8v8_v2_kernel<256><<<dim3(n_pages_used, s.qsa_kv_heads, 512), 256, 0, st_main>>>(
                            qsa_K_pages[i], qsa_V_pages[i], qsa_KV_k8v8[i], qsa_KV_sc[i], n_pages_used, s.qsa_kv_heads);
                    }
                }
            } else if (!qsa_KV_k4v4.empty() && !snap.qsa_k4v4_host.empty()) {
                const size_t k4_cnt = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 128 * 1024;
                const size_t sc_cnt = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 128 * 8;
                for (size_t i = 0; i < qsa_KV_k4v4.size(); ++i) {
                    OPTC_CK(cudaMemcpyAsync(qsa_KV_k4v4[i], snap.qsa_k4v4_host.data() + i * k4_cnt, k4_cnt, cudaMemcpyHostToDevice, st_main));
                    OPTC_CK(cudaMemcpyAsync(qsa_KV_sc[i], snap.qsa_kv_sc_host.data() + i * sc_cnt, sc_cnt * sizeof(float), cudaMemcpyHostToDevice, st_main));
                }
                if (qsa_k4v4_tail_pages > 0 && qsa_K_tail_all != nullptr && qsa_V_tail_all != nullptr && qsa_tail_page_ids_all != nullptr && !qsa_K_tail.empty()) {
                    const size_t tail_elems = qsa_K_tail.size() * static_cast<size_t>(qsa_k4v4_tail_pages) * s.qsa_kv_heads * 512ULL * s.qsa_head_dim;
                    const size_t ids_elems  = qsa_K_tail.size() * static_cast<size_t>(kernels::qsa_k4v4::kMaxTailPages);
                    if (snap.qsa_k_tail_host.size() == tail_elems && snap.qsa_v_tail_host.size() == tail_elems && snap.qsa_tail_ids_host.size() == ids_elems) {
                        OPTC_CK(cudaMemcpyAsync(qsa_K_tail_all,        snap.qsa_k_tail_host.data(),   tail_elems * sizeof(__half),  cudaMemcpyHostToDevice, st_main));
                        OPTC_CK(cudaMemcpyAsync(qsa_V_tail_all,        snap.qsa_v_tail_host.data(),   tail_elems * sizeof(__half),  cudaMemcpyHostToDevice, st_main));
                        OPTC_CK(cudaMemcpyAsync(qsa_tail_page_ids_all, snap.qsa_tail_ids_host.data(), ids_elems * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
                    } else {
                        kernels::qsa_k4v4::launch_qsa_k4v4_tail_reset_batched(
                            qsa_tail_page_ids_all, static_cast<int>(qsa_K_tail.size()), qsa_k4v4_tail_pages,
                            st_main, kernels::qsa_k4v4::kMaxTailPages);
                    }
                }
            } else if (!qsa_KV_k8v8.empty() && !snap.qsa_k8v8_host.empty()) {
                const size_t k8_cnt = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 128 * 2048;
                const size_t sc_cnt = static_cast<size_t>(n_pages_used) * s.qsa_kv_heads * 128 * 8;
                for (size_t i = 0; i < qsa_KV_k8v8.size(); ++i) {
                    OPTC_CK(cudaMemcpyAsync(qsa_KV_k8v8[i], snap.qsa_k8v8_host.data() + i * k8_cnt, k8_cnt, cudaMemcpyHostToDevice, st_main));
                    OPTC_CK(cudaMemcpyAsync(qsa_KV_sc[i], snap.qsa_kv_sc_host.data() + i * sc_cnt, sc_cnt * sizeof(float), cudaMemcpyHostToDevice, st_main));
                }
            }
        }
        if (dPleConvState && !snap.ple_conv_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(dPleConvState, snap.ple_conv_host.data(), snap.ple_conv_host.size() * 2, cudaMemcpyHostToDevice, st_main));
        }
        if (d_router_ema_state != nullptr && !snap.router_ema_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(d_router_ema_state, snap.router_ema_host.data(), snap.router_ema_host.size() * sizeof(float), cudaMemcpyHostToDevice, st_main));
        }
        if (!qsa_idx_K_raw.empty() && snap.kv_len > 0 && !snap.idx_k_raw_host.empty()) {
            const int n_blks_used = (snap.kv_len + 3) / 4;
            const size_t i8_cnt = static_cast<size_t>(n_blks_used) * (s.idx_head_dim >> 2);
            const size_t def_b  = use_defect_kidx_z2 ? kernels::defect_kidx_buf_bytes(n_blks_used) : 0ULL;
            if (snap.idx_raw_rows > 0) {
                const size_t r_cnt = static_cast<size_t>(snap.idx_raw_rows) * s.idx_head_dim;
                for (size_t i = 0; i < qsa_idx_K_raw.size(); ++i) {
                    OPTC_CK(cudaMemcpyAsync(qsa_idx_K_raw[i] + static_cast<size_t>(snap.idx_raw_row0) * s.idx_head_dim,
                                            snap.idx_k_raw_host.data() + i * r_cnt, r_cnt * 4, cudaMemcpyHostToDevice, st_main));
                    if (use_defect_kidx_z2) {
                        OPTC_CK(cudaMemcpyAsync(qsa_idx_K_defect[i], snap.idx_k_defect_host.data() + i * def_b, def_b, cudaMemcpyHostToDevice, st_main));
                    } else {
                        OPTC_CK(cudaMemcpyAsync(qsa_idx_K_i8[i], snap.idx_k_i8_host.data() + i * i8_cnt, i8_cnt * 4, cudaMemcpyHostToDevice, st_main));
                        OPTC_CK(cudaMemcpyAsync(qsa_idx_K_sc[i], snap.idx_k_sc_host.data() + i * n_blks_used, n_blks_used * 4, cudaMemcpyHostToDevice, st_main));
                    }
                }
            } else {
                const size_t r_cnt = static_cast<size_t>(idx_raw_ring_cap) * s.idx_head_dim;
                for (size_t i = 0; i < qsa_idx_K_raw.size(); ++i) {
                    OPTC_CK(cudaMemcpyAsync(qsa_idx_K_raw[i], snap.idx_k_raw_host.data() + i * r_cnt, r_cnt * 4, cudaMemcpyHostToDevice, st_main));
                    if (use_defect_kidx_z2) {
                        OPTC_CK(cudaMemcpyAsync(qsa_idx_K_defect[i], snap.idx_k_defect_host.data() + i * def_b, def_b, cudaMemcpyHostToDevice, st_main));
                    } else {
                        OPTC_CK(cudaMemcpyAsync(qsa_idx_K_i8[i], snap.idx_k_i8_host.data() + i * i8_cnt, i8_cnt * 4, cudaMemcpyHostToDevice, st_main));
                        OPTC_CK(cudaMemcpyAsync(qsa_idx_K_sc[i], snap.idx_k_sc_host.data() + i * n_blks_used, n_blks_used * 4, cudaMemcpyHostToDevice, st_main));
                    }
                }
            }
        }
        int32_t p_last = (snap.kv_len > 0) ? (snap.kv_len - 1) : 0;
        if (snap.has_last_logits && !snap.last_logits_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(rt.scratch.logits, snap.last_logits_host.data(),
                                    snap.last_logits_host.size() * sizeof(float), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(rt.scratch.out_tokens, &snap.last_argmax,
                                    sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            if (h_out_mapped != nullptr) h_out_mapped[0] = snap.last_argmax;
            OPTC_CK(cudaMemcpyAsync(dPosIds, &p_last, sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
        }
        if (dTapBuf != nullptr && !snap.last_taps_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(dTapBuf, snap.last_taps_host.data(),
                                    snap.last_taps_host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st_main));
            last_tap_T = 1;
        }
        cur_pos = snap.kv_len;
        note_kv_high_water(cur_pos);
        ple_history = snap.ple_history;
        invalidate_anchor_ple_prefetch();
        sync_pending_prefill_ple_io();
        OPTC_CK(cudaStreamSynchronize(st_main));
        return true;
    }

    InplacePrefixMatch match_inplace_prefix(const std::vector<int32_t>& ids, bool allow_extension = true) const noexcept {
        if (!inplace_prefix_.valid || cold_kv_enabled || inplace_prefix_.kv_len <= 0 || ids.empty()) {
            return InplacePrefixMatch::NONE;
        }
        const size_t cached_n = inplace_prefix_.token_ids.size();
        if (cached_n == 0 || static_cast<int>(cached_n) != inplace_prefix_.kv_len) {
            return InplacePrefixMatch::NONE;
        }
        if (ids.size() == cached_n) {
            if (hash_prefix(ids) == inplace_prefix_.prefix_hash &&
                std::memcmp(ids.data(), inplace_prefix_.token_ids.data(), cached_n * sizeof(int32_t)) == 0) {
                return InplacePrefixMatch::EXACT;
            }
            return InplacePrefixMatch::NONE;
        }
        if (allow_extension && ids.size() > cached_n) {
            if (std::memcmp(ids.data(), inplace_prefix_.token_ids.data(), cached_n * sizeof(int32_t)) == 0) {
                return InplacePrefixMatch::PREFIX_EXT;
            }
        }
        return InplacePrefixMatch::NONE;
    }

    // Save an O(1)-host-RAM, Zero-VRAM in-place GPU prefix checkpoint at `cur_pos == ids.size()`.
    // Safe for any context length up to `max_seq_cap` (32K..1M) and both Loop-1 and Loop-2.
    // Disabled under `--cold-kv` (which evicts hot QSA KV blocks from VRAM).
    bool save_inplace_prefix_checkpoint(const std::vector<int32_t>& ids, int logits_row = 0, int tap_T = -1) {
        if (cold_kv_enabled || ids.empty() || cur_pos <= 0 || cur_pos != static_cast<int>(ids.size())) {
            return false;
        }
        wait_pending_commit_on(st_main);
        wait_prefix_archive_done();
        wait_prefix_d2h_host();
        const auto& s = rt.shape;
        auto align64 = [](size_t x) -> size_t { return (x + 63ULL) & ~63ULL; };

        auto& ck = inplace_prefix_;
        ck.valid = false; // stays false if any step throws

        const size_t n_gdn = gdn_S.size();
        const size_t n_qsa = qsa_idx_K_raw.size();
        const size_t gdn_s_bytes = (n_gdn > 0 && gdn_S_all != nullptr)
            ? (n_gdn * static_cast<size_t>(s.gdn_v_heads) * s.gdn_head_dim * s.gdn_head_dim * sizeof(float))
            : 0ULL;
        const size_t gdn_c_bytes = (n_gdn > 0 && gdn_conv_all != nullptr)
            ? (n_gdn * static_cast<size_t>(2 * s.gdn_k_heads * s.gdn_head_dim + s.gdn_v_heads * s.gdn_head_dim) * 3ULL * sizeof(__nv_bfloat16))
            : 0ULL;
        const bool want_fo = (fo_gdn_K_all != nullptr && n_gdn > 0);
        const size_t fo_k_bytes = want_fo ? (n_gdn * 16ULL * s.gdn_k_heads * s.gdn_head_dim * sizeof(__nv_bfloat16)) : 0ULL;
        const size_t fo_v_bytes = want_fo ? (n_gdn * 16ULL * s.gdn_v_heads * s.gdn_head_dim * sizeof(__nv_bfloat16)) : 0ULL;
        const size_t fo_d_bytes = want_fo ? (n_gdn * 16ULL * s.gdn_v_heads * sizeof(float)) : 0ULL;
        const size_t ple_bytes  = (dPleConvState != nullptr) ? (static_cast<size_t>(4 * s.hidden_size) * 12ULL * sizeof(__nv_bfloat16)) : 0ULL;
        const size_t ema_bytes  = (has_causal_ema_router_ && d_router_ema_state != nullptr)
            ? (static_cast<size_t>(s.n_layers) * s.n_experts * sizeof(float)) : 0ULL;
        const bool want_logits  = (rt.scratch.logits != nullptr && rt.scratch.out_tokens != nullptr);
        const size_t log_bytes  = want_logits ? (static_cast<size_t>(s.vocab_size) * sizeof(float)) : 0ULL;
        const bool want_taps    = (dTapBuf != nullptr);
        const size_t tap_bytes  = want_taps ? (5ULL * static_cast<size_t>(s.hidden_size) * sizeof(__nv_bfloat16)) : 0ULL;

        const bool want_idx = (n_qsa > 0 && cur_pos > 0);
        const int idx_rows  = want_idx ? std::min(4, idx_raw_ring_cap) : 0;
        const size_t idx_raw_per = want_idx ? (static_cast<size_t>(idx_rows) * s.idx_head_dim * sizeof(float)) : 0ULL;
        const size_t idx_i8_per  = want_idx ? (use_defect_kidx_z2 ? 1024ULL : (static_cast<size_t>(s.idx_head_dim >> 2) * sizeof(int32_t))) : 0ULL;
        const size_t idx_sc_per  = (want_idx && !use_defect_kidx_z2) ? sizeof(float) : 0ULL;
        const bool want_k4_tail  = (k4v4_only_kv && qsa_k4v4_tail_pages > 0 && qsa_K_tail_all != nullptr && qsa_V_tail_all != nullptr && qsa_tail_page_ids_all != nullptr && !qsa_K_tail.empty());
        const size_t k4_tail_kv_bytes  = want_k4_tail ? (qsa_K_tail.size() * static_cast<size_t>(qsa_k4v4_tail_pages) * s.qsa_kv_heads * 512ULL * s.qsa_head_dim * sizeof(__half)) : 0ULL;
        const size_t k4_tail_ids_bytes = want_k4_tail ? (qsa_K_tail.size() * static_cast<size_t>(kernels::qsa_k4v4::kMaxTailPages) * sizeof(int32_t)) : 0ULL;

        size_t cur_off = 0;
        ck.off_gdn_s       = cur_off; ck.bytes_gdn_s       = gdn_s_bytes; cur_off = align64(cur_off + gdn_s_bytes);
        ck.off_gdn_conv    = cur_off; ck.bytes_gdn_conv    = gdn_c_bytes; cur_off = align64(cur_off + gdn_c_bytes);
        ck.off_fo_k        = cur_off; ck.bytes_fo_k        = fo_k_bytes;  cur_off = align64(cur_off + fo_k_bytes);
        ck.off_fo_v        = cur_off; ck.bytes_fo_v        = fo_v_bytes;  cur_off = align64(cur_off + fo_v_bytes);
        ck.off_fo_dec      = cur_off; ck.bytes_fo_dec      = fo_d_bytes;  cur_off = align64(cur_off + fo_d_bytes);
        ck.off_fo_beta     = cur_off; ck.bytes_fo_beta     = fo_d_bytes;  cur_off = align64(cur_off + fo_d_bytes);
        ck.off_ple_conv    = cur_off; ck.bytes_ple_conv    = ple_bytes;   cur_off = align64(cur_off + ple_bytes);
        ck.off_router_ema  = cur_off; ck.bytes_router_ema  = ema_bytes;   cur_off = align64(cur_off + ema_bytes);
        ck.off_last_logits = cur_off; ck.bytes_last_logits = log_bytes;   cur_off = align64(cur_off + log_bytes);
        ck.off_last_taps   = cur_off; ck.bytes_last_taps   = tap_bytes;   cur_off = align64(cur_off + tap_bytes);
        ck.off_idx_raw     = cur_off; ck.bytes_idx_raw_per_slot = idx_raw_per; cur_off = align64(cur_off + n_qsa * idx_raw_per);
        ck.off_idx_i8      = cur_off; ck.bytes_idx_i8_per_slot  = idx_i8_per;  cur_off = align64(cur_off + n_qsa * idx_i8_per);
        ck.off_idx_sc      = cur_off; ck.bytes_idx_sc_per_slot  = idx_sc_per;  cur_off = align64(cur_off + n_qsa * idx_sc_per);
        ck.off_qsa_k_tail   = cur_off; ck.bytes_qsa_k_tail   = k4_tail_kv_bytes;  cur_off = align64(cur_off + k4_tail_kv_bytes);
        ck.off_qsa_v_tail   = cur_off; ck.bytes_qsa_v_tail   = k4_tail_kv_bytes;  cur_off = align64(cur_off + k4_tail_kv_bytes);
        ck.off_qsa_tail_ids = cur_off; ck.bytes_qsa_tail_ids = k4_tail_ids_bytes; cur_off = align64(cur_off + k4_tail_ids_bytes);
        ck.off_scalars     = cur_off; cur_off = align64(cur_off + 4ULL * sizeof(int32_t));

        if (ck.pinned_slab == nullptr || ck.pinned_slab_cap < cur_off) {
            if (ck.pinned_slab != nullptr) {
                OPTC_CK(cudaFreeHost(ck.pinned_slab));
                ck.pinned_slab = nullptr;
                ck.pinned_slab_cap = 0;
            }
            OPTC_CK(cudaMallocHost(reinterpret_cast<void**>(&ck.pinned_slab), cur_off));
            ck.pinned_slab_cap = cur_off;
        }
        uint8_t* slab = ck.pinned_slab;
        auto* scalars = reinterpret_cast<int32_t*>(slab + ck.off_scalars);

        if (gdn_s_bytes > 0) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_gdn_s, gdn_S_all, gdn_s_bytes, cudaMemcpyDeviceToHost, st_main));
        }
        if (gdn_c_bytes > 0) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_gdn_conv, gdn_conv_all, gdn_c_bytes, cudaMemcpyDeviceToHost, st_main));
        }
        if (want_fo) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_fo_k,    fo_gdn_K_all,    fo_k_bytes, cudaMemcpyDeviceToHost, st_main));
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_fo_v,    fo_gdn_V_all,    fo_v_bytes, cudaMemcpyDeviceToHost, st_main));
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_fo_dec,  fo_gdn_dec_all,  fo_d_bytes, cudaMemcpyDeviceToHost, st_main));
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_fo_beta, fo_gdn_beta_all, fo_d_bytes, cudaMemcpyDeviceToHost, st_main));
        }
        if (ple_bytes > 0) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_ple_conv, dPleConvState, ple_bytes, cudaMemcpyDeviceToHost, st_main));
        }
        if (ema_bytes > 0) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_router_ema, d_router_ema_state, ema_bytes, cudaMemcpyDeviceToHost, st_main));
        }
        if (want_logits) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_last_logits,
                                    rt.scratch.logits + static_cast<size_t>(logits_row) * s.vocab_size,
                                    log_bytes, cudaMemcpyDeviceToHost, st_main));
            if (!(last_out_was_mapped && h_out_mapped != nullptr && logits_row >= 0 && logits_row < 64)) {
                OPTC_CK(cudaMemcpyAsync(&scalars[0], rt.scratch.out_tokens + logits_row, sizeof(int32_t), cudaMemcpyDeviceToHost, st_main));
            }
        }
        if (want_taps) {
            const int max_cap = std::max(spec_T_cap, tap_buf_cap);
            const int eff_tap_T = std::max(1, std::min(max_cap, (tap_T > 0) ? tap_T : last_tap_T));
            const int H = s.hidden_size;
            auto* dst_taps = reinterpret_cast<__nv_bfloat16*>(slab + ck.off_last_taps);
            for (int tp = 0; tp < 5; ++tp) {
                const __nv_bfloat16* src = dTapBuf + (static_cast<size_t>(tp) * eff_tap_T + (eff_tap_T - 1)) * H;
                OPTC_CK(cudaMemcpyAsync(dst_taps + static_cast<size_t>(tp) * H,
                                        src, static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st_main));
            }
        }
        int b_blk = -1;
        int b_r0  = 0;
        if (want_idx) {
            b_blk = (cur_pos - 1) >> 2;
            const int p0 = b_blk * 4;
            b_r0 = p0 & idx_raw_ring_mask;
            // p0 is a multiple of 4 and idx_raw_ring_cap is a power-of-2 >= 32 -> [b_r0 .. b_r0+3] never wraps!
            for (size_t qi = 0; qi < n_qsa; ++qi) {
                OPTC_CK(cudaMemcpyAsync(slab + ck.off_idx_raw + qi * idx_raw_per,
                                        qsa_idx_K_raw[qi] + static_cast<size_t>(b_r0) * s.idx_head_dim,
                                        idx_raw_per, cudaMemcpyDeviceToHost, st_main));
                if (use_defect_kidx_z2) {
                    OPTC_CK(cudaMemcpyAsync(slab + ck.off_idx_i8 + qi * idx_i8_per,
                                            qsa_idx_K_defect[qi] + static_cast<size_t>(b_blk >> 5) * 1024ULL,
                                            idx_i8_per, cudaMemcpyDeviceToHost, st_main));
                } else {
                    OPTC_CK(cudaMemcpyAsync(slab + ck.off_idx_i8 + qi * idx_i8_per,
                                            qsa_idx_K_i8[qi] + static_cast<size_t>(b_blk) * (s.idx_head_dim >> 2),
                                            idx_i8_per, cudaMemcpyDeviceToHost, st_main));
                    OPTC_CK(cudaMemcpyAsync(slab + ck.off_idx_sc + qi * idx_sc_per,
                                            qsa_idx_K_sc[qi] + b_blk,
                                            idx_sc_per, cudaMemcpyDeviceToHost, st_main));
                }
            }
        }
        if (want_k4_tail) {
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_qsa_k_tail,   qsa_K_tail_all,        k4_tail_kv_bytes,  cudaMemcpyDeviceToHost, st_main));
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_qsa_v_tail,   qsa_V_tail_all,        k4_tail_kv_bytes,  cudaMemcpyDeviceToHost, st_main));
            OPTC_CK(cudaMemcpyAsync(slab + ck.off_qsa_tail_ids, qsa_tail_page_ids_all, k4_tail_ids_bytes, cudaMemcpyDeviceToHost, st_main));
        }
        OPTC_CK(cudaStreamSynchronize(st_main));

        if (want_logits) {
            if (last_out_was_mapped && h_out_mapped != nullptr && logits_row >= 0 && logits_row < 64) {
                std::atomic_thread_fence(std::memory_order_acquire);
                ck.last_argmax = h_out_mapped[logits_row];
                scalars[0] = ck.last_argmax;
            } else {
                ck.last_argmax = scalars[0];
            }
        }
        scalars[1] = (cur_pos > 0) ? (cur_pos - 1) : 0;
        scalars[2] = lsa_clustered_blks;
        scalars[3] = lsa_n_clusters;

        ck.kv_len               = cur_pos;
        ck.token_ids            = ids;
        ck.prefix_hash          = hash_prefix(ids);
        ck.has_last_logits      = want_logits;
        ck.has_last_taps        = want_taps;
        ck.has_fo_gdn           = want_fo;
        ck.has_ple_conv         = (ple_bytes > 0);
        ck.has_router_ema       = (ema_bytes > 0);
        ck.has_idx_boundary     = want_idx;
        ck.has_qsa_k4v4_tail    = want_k4_tail;
        ck.lsa_clustered_blks   = lsa_clustered_blks;
        ck.lsa_n_clusters       = lsa_n_clusters;
        ck.idx_boundary_blk     = b_blk;
        ck.idx_boundary_raw_off = b_r0;
        ck.idx_boundary_raw_rows = idx_rows;
        ck.n_gdn_saved          = static_cast<int>(n_gdn);
        ck.n_qsa_saved          = static_cast<int>(n_qsa);
        ck.ple_history          = ple_history;
        ++inplace_prefix_gen_;
        ck.kv_generation        = inplace_prefix_gen_;
        ck.valid                = true;
        return true;
    }

    // Restore O(1) GPU state from the active in-place GPU prefix checkpoint.
    // Returns restored `kv_len` (> 0) on hit (EXACT or PREFIX_EXT when `allow_extension`), or 0 on miss.
    // GPU QSA KV pages [0..kv_len-1] and QSA indexer blocks [0..blk-1] stay in-place in VRAM (ZERO KV copy!).
    int try_restore_inplace_prefix(
        const std::vector<int32_t>& ids,
        bool allow_extension = false,
        bool* out_is_exact = nullptr,
        bool sync = true
    ) {
        wait_pending_commit_on(st_main);
        const InplacePrefixMatch m = match_inplace_prefix(ids, allow_extension);
        if (m == InplacePrefixMatch::NONE) {
            if (out_is_exact) *out_is_exact = false;
            return 0;
        }
        wait_prefix_d2h_host();
        ensure_fixed_origin_gdn();
        const auto& ck = inplace_prefix_;
        const auto& s  = rt.shape;
        const uint8_t* slab = ck.pinned_slab;
        const auto* scalars = reinterpret_cast<const int32_t*>(slab + ck.off_scalars);

        sync_pending_prefill_ple_io();
        invalidate_anchor_ple_prefetch();

        if (ck.bytes_gdn_s > 0 && gdn_S_all != nullptr) {
            OPTC_CK(cudaMemcpyAsync(gdn_S_all, slab + ck.off_gdn_s, ck.bytes_gdn_s, cudaMemcpyHostToDevice, st_main));
        }
        if (ck.bytes_gdn_conv > 0 && gdn_conv_all != nullptr) {
            OPTC_CK(cudaMemcpyAsync(gdn_conv_all, slab + ck.off_gdn_conv, ck.bytes_gdn_conv, cudaMemcpyHostToDevice, st_main));
        }
        if (ck.has_fo_gdn && fo_gdn_K_all != nullptr) {
            OPTC_CK(cudaMemcpyAsync(fo_gdn_K_all,    slab + ck.off_fo_k,    ck.bytes_fo_k,    cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(fo_gdn_V_all,    slab + ck.off_fo_v,    ck.bytes_fo_v,    cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(fo_gdn_dec_all,  slab + ck.off_fo_dec,  ck.bytes_fo_dec,  cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(fo_gdn_beta_all, slab + ck.off_fo_beta, ck.bytes_fo_beta, cudaMemcpyHostToDevice, st_main));
        }
        if (ck.has_ple_conv && dPleConvState != nullptr) {
            OPTC_CK(cudaMemcpyAsync(dPleConvState, slab + ck.off_ple_conv, ck.bytes_ple_conv, cudaMemcpyHostToDevice, st_main));
        }
        if (ck.has_router_ema && d_router_ema_state != nullptr) {
            OPTC_CK(cudaMemcpyAsync(d_router_ema_state, slab + ck.off_router_ema, ck.bytes_router_ema, cudaMemcpyHostToDevice, st_main));
        }
        if (ck.has_idx_boundary && !qsa_idx_K_raw.empty()) {
            const size_t n_qsa = std::min(static_cast<size_t>(ck.n_qsa_saved), qsa_idx_K_raw.size());
            const int b_blk = ck.idx_boundary_blk;
            const int b_r0  = ck.idx_boundary_raw_off;
            for (size_t qi = 0; qi < n_qsa; ++qi) {
                OPTC_CK(cudaMemcpyAsync(qsa_idx_K_raw[qi] + static_cast<size_t>(b_r0) * s.idx_head_dim,
                                        slab + ck.off_idx_raw + qi * ck.bytes_idx_raw_per_slot,
                                        ck.bytes_idx_raw_per_slot, cudaMemcpyHostToDevice, st_main));
                if (use_defect_kidx_z2) {
                    OPTC_CK(cudaMemcpyAsync(qsa_idx_K_defect[qi] + static_cast<size_t>(b_blk >> 5) * 1024ULL,
                                            slab + ck.off_idx_i8 + qi * ck.bytes_idx_i8_per_slot,
                                            ck.bytes_idx_i8_per_slot, cudaMemcpyHostToDevice, st_main));
                } else {
                    OPTC_CK(cudaMemcpyAsync(qsa_idx_K_i8[qi] + static_cast<size_t>(b_blk) * (s.idx_head_dim >> 2),
                                            slab + ck.off_idx_i8 + qi * ck.bytes_idx_i8_per_slot,
                                            ck.bytes_idx_i8_per_slot, cudaMemcpyHostToDevice, st_main));
                    OPTC_CK(cudaMemcpyAsync(qsa_idx_K_sc[qi] + b_blk,
                                            slab + ck.off_idx_sc + qi * ck.bytes_idx_sc_per_slot,
                                            ck.bytes_idx_sc_per_slot, cudaMemcpyHostToDevice, st_main));
                }
            }
        }
        if (ck.has_qsa_k4v4_tail && qsa_k4v4_tail_pages > 0 && qsa_K_tail_all != nullptr && qsa_V_tail_all != nullptr && qsa_tail_page_ids_all != nullptr) {
            OPTC_CK(cudaMemcpyAsync(qsa_K_tail_all,        slab + ck.off_qsa_k_tail,   ck.bytes_qsa_k_tail,   cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(qsa_V_tail_all,        slab + ck.off_qsa_v_tail,   ck.bytes_qsa_v_tail,   cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(qsa_tail_page_ids_all, slab + ck.off_qsa_tail_ids, ck.bytes_qsa_tail_ids, cudaMemcpyHostToDevice, st_main));
        } else if (qsa_k4v4_tail_pages > 0 && qsa_tail_page_ids_all != nullptr && !qsa_K_tail.empty()) {
            kernels::qsa_k4v4::launch_qsa_k4v4_tail_rollback_batched(
                qsa_tail_page_ids_all, static_cast<int>(qsa_K_tail.size()), qsa_k4v4_tail_pages,
                ck.kv_len, st_main, nullptr, kernels::qsa_k4v4::kMaxTailPages);
        }
        lsa_clustered_blks = ck.lsa_clustered_blks;
        lsa_n_clusters     = ck.lsa_n_clusters;
        if (dLsaNClusteredBlks != nullptr) {
            OPTC_CK(cudaMemcpyAsync(dLsaNClusteredBlks, &scalars[2], sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
        }
        if (dLsaNClusters != nullptr) {
            OPTC_CK(cudaMemcpyAsync(dLsaNClusters, &scalars[3], sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
        }
        if (ck.has_last_logits && rt.scratch.logits != nullptr && rt.scratch.out_tokens != nullptr) {
            if (m == InplacePrefixMatch::EXACT) {
                OPTC_CK(cudaMemcpyAsync(rt.scratch.logits, slab + ck.off_last_logits,
                                        ck.bytes_last_logits, cudaMemcpyHostToDevice, st_main));
                OPTC_CK(cudaMemcpyAsync(rt.scratch.out_tokens, &scalars[0],
                                        sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
                if (h_out_mapped != nullptr) {
                    h_out_mapped[0] = ck.last_argmax;
                    std::atomic_thread_fence(std::memory_order_release);
                }
                OPTC_CK(cudaMemcpyAsync(dPosIds, &scalars[1], sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            }
        }
        if (ck.has_last_taps && dTapBuf != nullptr) {
            OPTC_CK(cudaMemcpyAsync(dTapBuf, slab + ck.off_last_taps, ck.bytes_last_taps, cudaMemcpyHostToDevice, st_main));
            last_tap_T = 1;
        }
        last_tidar_ver_tokens.clear();
        last_tidar_T_ver = 0;
        last_tidar_T_tot = 0;
        cur_pos     = ck.kv_len;
        note_kv_high_water(cur_pos);
        ple_history = ck.ple_history;
        if (sync) {
            OPTC_CK(cudaStreamSynchronize(st_main));
        }
        if (out_is_exact) *out_is_exact = (m == InplacePrefixMatch::EXACT);
        return ck.kv_len;
    }

    // Host-side rollback backup (used ONLY by capture_decode_graph warmup & rare non-Zero-Replay fallback; saves 61.4 MiB VRAM!)
    int save_spec_state_gpu() {
        wait_pending_commit_on(st_main);
        OPTC_CK(cudaStreamSynchronize(st_main));
        const auto& s = rt.shape;
        const size_t n_gdn = gdn_S.size();
        const size_t s_tot = n_gdn * static_cast<size_t>(s.gdn_v_heads) * s.gdn_head_dim * s.gdn_head_dim;
        const size_t c_tot = n_gdn * static_cast<size_t>(2 * s.gdn_k_heads * s.gdn_head_dim + s.gdn_v_heads * s.gdn_head_dim) * 3;
        if (s_tot > 0 && gdn_S_all) {
            gdn_S_bak_host.resize(s_tot);
            OPTC_CK(cudaMemcpy(gdn_S_bak_host.data(), gdn_S_all, s_tot * sizeof(float), cudaMemcpyDeviceToHost));
        }
        if (c_tot > 0 && gdn_conv_all) {
            gdn_conv_bak_host.resize(c_tot);
            OPTC_CK(cudaMemcpy(gdn_conv_bak_host.data(), gdn_conv_all, c_tot * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        }
        if (dPleConvState) {
            const size_t pc_tot = static_cast<size_t>(4 * s.hidden_size) * 12;
            ple_conv_bak_host.resize(pc_tot);
            OPTC_CK(cudaMemcpy(ple_conv_bak_host.data(), dPleConvState, pc_tot * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        }
        if (has_causal_ema_router_ && d_router_ema_state != nullptr) {
            const size_t ema_tot = static_cast<size_t>(s.n_layers) * s.n_experts;
            router_ema_bak_host.resize(ema_tot);
            OPTC_CK(cudaMemcpy(router_ema_bak_host.data(), d_router_ema_state, ema_tot * sizeof(float), cudaMemcpyDeviceToHost));
        }
        if (qsa_k4v4_tail_pages > 0 && qsa_K_tail_all != nullptr && qsa_V_tail_all != nullptr && qsa_tail_page_ids_all != nullptr && !qsa_K_tail.empty()) {
            const size_t tail_elems = qsa_K_tail.size() * static_cast<size_t>(qsa_k4v4_tail_pages) * s.qsa_kv_heads * 512ULL * s.qsa_head_dim;
            const size_t ids_elems  = qsa_K_tail.size() * static_cast<size_t>(kernels::qsa_k4v4::kMaxTailPages);
            qsa_K_tail_bak_host.resize(tail_elems);
            qsa_V_tail_bak_host.resize(tail_elems);
            qsa_tail_ids_bak_host.resize(ids_elems);
            OPTC_CK(cudaMemcpy(qsa_K_tail_bak_host.data(),   qsa_K_tail_all,        tail_elems * sizeof(__half),  cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(qsa_V_tail_bak_host.data(),   qsa_V_tail_all,        tail_elems * sizeof(__half),  cudaMemcpyDeviceToHost));
            OPTC_CK(cudaMemcpy(qsa_tail_ids_bak_host.data(), qsa_tail_page_ids_all, ids_elems * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }
        ple_history_bak = ple_history;
        return cur_pos;
    }

    void restore_spec_state_gpu(int saved_pos) {
        wait_pending_commit_on(st_main);
        if (inplace_prefix_.valid && saved_pos < inplace_prefix_.kv_len) {
            invalidate_inplace_prefix();
        }
        if (!gdn_S_bak_host.empty() && gdn_S_all) {
            OPTC_CK(cudaMemcpyAsync(gdn_S_all, gdn_S_bak_host.data(), gdn_S_bak_host.size() * sizeof(float), cudaMemcpyHostToDevice, st_main));
        }
        if (!gdn_conv_bak_host.empty() && gdn_conv_all) {
            OPTC_CK(cudaMemcpyAsync(gdn_conv_all, gdn_conv_bak_host.data(), gdn_conv_bak_host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st_main));
        }
        if (dPleConvState && !ple_conv_bak_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(dPleConvState, ple_conv_bak_host.data(), ple_conv_bak_host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st_main));
        }
        if (d_router_ema_state && !router_ema_bak_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(d_router_ema_state, router_ema_bak_host.data(), router_ema_bak_host.size() * sizeof(float), cudaMemcpyHostToDevice, st_main));
        }
        if (qsa_k4v4_tail_pages > 0 && qsa_K_tail_all != nullptr && qsa_V_tail_all != nullptr && qsa_tail_page_ids_all != nullptr &&
            !qsa_K_tail_bak_host.empty() && !qsa_V_tail_bak_host.empty() && !qsa_tail_ids_bak_host.empty()) {
            OPTC_CK(cudaMemcpyAsync(qsa_K_tail_all,        qsa_K_tail_bak_host.data(),   qsa_K_tail_bak_host.size() * sizeof(__half),    cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(qsa_V_tail_all,        qsa_V_tail_bak_host.data(),   qsa_V_tail_bak_host.size() * sizeof(__half),    cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(qsa_tail_page_ids_all, qsa_tail_ids_bak_host.data(), qsa_tail_ids_bak_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
        }
        ple_history = ple_history_bak;
        invalidate_anchor_ple_prefetch();
        sync_pending_prefill_ple_io();
        cur_pos = saved_pos;
    }

    // Option 3A: Incrementally Ward-16 cluster each newly completed 512-block (2,048-token) QSA window in parallel!
    void maybe_update_lsa_clusters() {
        if (!use_lsa_indexer || qsa_lsa_cent_i8.empty() || qsa_idx_K_i8.empty()) return;
        const int n_qsa = static_cast<int>(qsa_lsa_cent_i8.size());
        constexpr int W = kernels::kLsaWardWindowBlks;   // 512 blocks
        constexpr int C = kernels::kLsaWardWindowClust;  // 32 clusters
        constexpr int B = kernels::kLsaWardBucketSize;   // 16 members
        const int completed_blks = cur_pos >> 2;
        if (completed_blks < lsa_clustered_blks + W) return;

        std::vector<std::vector<int32_t>> h_ki8(n_qsa, std::vector<int32_t>(static_cast<size_t>(W) * 32));
        std::vector<std::vector<float>>   h_ksc(n_qsa, std::vector<float>(W));
        std::vector<std::vector<int32_t>> h_ci8(n_qsa, std::vector<int32_t>(static_cast<size_t>(C) * 32));
        std::vector<std::vector<float>>   h_csc(n_qsa, std::vector<float>(C));
        std::vector<std::vector<int32_t>> h_mem(n_qsa, std::vector<int32_t>(static_cast<size_t>(C) * B));

        while (completed_blks >= lsa_clustered_blks + W && (lsa_n_clusters + C) <= max_lsa_clusters) {
            const int base_blk = lsa_clustered_blks;
            const int base_cl  = lsa_n_clusters;
            for (int qi = 0; qi < n_qsa; ++qi) {
                OPTC_CK(cudaMemcpyAsync(h_ki8[qi].data(), qsa_idx_K_i8[qi] + static_cast<size_t>(base_blk) * 32,
                                        static_cast<size_t>(W) * 32 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_main));
                OPTC_CK(cudaMemcpyAsync(h_ksc[qi].data(), qsa_idx_K_sc[qi] + base_blk,
                                        static_cast<size_t>(W) * sizeof(float), cudaMemcpyDeviceToHost, st_main));
            }
            OPTC_CK(cudaStreamSynchronize(st_main));

            std::vector<std::thread> ths;
            ths.reserve(n_qsa);
            for (int qi = 0; qi < n_qsa; ++qi) {
                ths.emplace_back([&, qi, base_blk]() {
                    kernels::ward16_cluster_window_512(
                        h_ki8[qi].data(), h_ksc[qi].data(), base_blk,
                        h_ci8[qi].data(), h_csc[qi].data(), h_mem[qi].data());
                });
            }
            for (auto& th : ths) th.join();

            for (int qi = 0; qi < n_qsa; ++qi) {
                OPTC_CK(cudaMemcpyAsync(qsa_lsa_cent_i8[qi] + static_cast<size_t>(base_cl) * 32, h_ci8[qi].data(),
                                        static_cast<size_t>(C) * 32 * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
                OPTC_CK(cudaMemcpyAsync(qsa_lsa_cent_sc[qi] + base_cl, h_csc[qi].data(),
                                        static_cast<size_t>(C) * sizeof(float), cudaMemcpyHostToDevice, st_main));
                OPTC_CK(cudaMemcpyAsync(qsa_lsa_members[qi] + static_cast<size_t>(base_cl) * B, h_mem[qi].data(),
                                        static_cast<size_t>(C) * B * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            }
            lsa_clustered_blks += W;
            lsa_n_clusters     += C;
        }
        OPTC_CK(cudaMemcpyAsync(dLsaNClusteredBlks, &lsa_clustered_blks, sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
        OPTC_CK(cudaMemcpyAsync(dLsaNClusters,      &lsa_n_clusters,     sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
        OPTC_CK(cudaStreamSynchronize(st_main));
    }

    // Tier 1B + Wave 2 + Wave 3B/M1 surgical dispatch helpers (auto-disabled under canonical_prefix_invariant!)
    void launch_dense_main_prerot(
        const __nv_bfloat16* xrot, const H64Int6WeightView& w, __nv_bfloat16* y,
        int T, cudaStream_t st, int8_t* pq8, float* psc, bool x_already_q8 = false,
        const __nv_bfloat16* x_bf16 = nullptr, bool x_already_mxf4 = false
    ) {
        if (w.is_fp8()) {
            const __nv_bfloat16* x_src = (x_bf16 != nullptr) ? x_bf16 : xrot;
            uint8_t* xf = (rt.scratch.fp8_x_main != nullptr) ? rt.scratch.fp8_x_main : reinterpret_cast<uint8_t*>(pq8);
            float*   xs = (rt.scratch.fp8_xsc_main != nullptr) ? rt.scratch.fp8_xsc_main : psc;
            uint32_t* fp8_sk_done = (use_w2_turnstile_sk && !canonical_prefix_invariant) ? dSplitKDone_main : nullptr;
            kernels::launch_fp8_e4m3_dense_linear(
                x_src, w.fp8, w.fp8_sc, y, T, w.N, w.K, st,
                dDenseSplitK_main, fp8_sk_done, canonical_prefix_invariant,
                xf, xs, /*x_already_fp8=*/x_already_q8);
            return;
        }
        if (w.is_nvfp4()) {
            const __nv_bfloat16* x_src = (x_bf16 != nullptr) ? x_bf16 : xrot;
            kernels::launch_mxf4_dense_linear(
                x_src, w.q4, w.s1, w.s2, y, T, w.N, w.K, st,
                rt.scratch.mxf4_x_q4_main, rt.scratch.mxf4_x_s1_main, x_already_mxf4,
                rt.scratch.mxf4_splitk_main, rt.scratch.mxf4_done_main,
                /*decode_two_term=*/(!mxf4_dense_1t || mxf4_dense_decode_2t), canonical_prefix_invariant);
            return;
        }
        if (use_w2_t1_dense && T == 1 && !canonical_prefix_invariant && !w.is_int8() && w.K >= 2048) {
            kernels::launch_h64_int6_gemv_t1_v4(xrot, w.qlo, w.qhi, w.sc, y, w.N, w.K, st);
            return;
        }
        if (use_w5d_fast_t32 && !canonical_prefix_invariant && !w.is_int8()
            && xrot != nullptr && !x_already_q8 && T > 16 && T <= 32 && ((w.N % 16) == 0) && ((w.K % 256) == 0)) {
            kernels::launch_h64_int6_tc_tidar32(xrot, w.qlo, w.qhi, w.sc, y, T, w.N, w.K, st, dDenseSplitK_main, dSplitKDone_main);
            return;
        }
        if (use_w6a_fast_t64 && !canonical_prefix_invariant && !w.is_int8()
            && xrot != nullptr && !x_already_q8 && T > 32 && T <= 64 && w.N <= 4096 && ((w.N % 16) == 0) && ((w.K % 256) == 0)) {
            for (int off = 0; off < T; off += 32) {
                const int c = std::min(32, T - off);
                kernels::launch_h64_int6_tc_tidar32(
                    xrot + static_cast<size_t>(off) * w.K, w.qlo, w.qhi, w.sc,
                    y + static_cast<size_t>(off) * w.N, c, w.N, w.K, st, dDenseSplitK_main, dSplitKDone_main);
            }
            return;
        }
        const bool use_sk = use_dense_streamk_170sm && use_streamk_170sm && !canonical_prefix_invariant && (T >= 2)
                         && (dStreamKDenseFixup != nullptr) && (dStreamKDenseCounters != nullptr);
        float*    sk_buf = use_sk ? dStreamKDenseFixup : dDenseSplitK_main;
        uint32_t* sk_ctr = use_sk ? dStreamKDenseCounters : nullptr;
        uint32_t* sk_done = (use_w2_turnstile_sk && !use_sk && !canonical_prefix_invariant && T >= 2 && T <= 16)
                          ? dSplitKDone_main : nullptr;
        if (w.is_int8()) {
            uint32_t* i8_sk_done = (use_h64i8_turnstile_sk && use_w2_turnstile_sk && !use_sk && !canonical_prefix_invariant && T >= 2 && T <= 16)
                                 ? dSplitKDone_main : nullptr;
            kernels::launch_h64_int8_gemv_prerot(
                xrot, w.q8, w.sc, y, T, w.N, w.K, st, sk_buf, canonical_prefix_invariant, pq8, psc, sk_ctr,
                x_already_q8, /*use_2cta_prefill=*/false, nullptr, nullptr, i8_sk_done);
        } else {
            kernels::launch_h64_int6_gemv_prerot(
                xrot, w.qlo, w.qhi, w.sc, y, T, w.N, w.K, st, sk_buf, canonical_prefix_invariant, pq8, psc, sk_ctr,
                x_already_q8, /*use_2cta_prefill=*/false, nullptr, nullptr, sk_done);
        }
    }

    bool can_use_fp8_shared_gu_swiglu_dec(
        const H64Int6WeightView& gu, const H64Int6WeightView& dn, int T, bool preq_fp8
    ) const noexcept {
        return kernels::optc_fp8_shared_gu_swiglu_s1()
            && !canonical_prefix_invariant
            && !preq_fp8
            && gu.is_fp8() && dn.is_fp8()
            && (T >= 1) && (T <= 16)
            && (rt.shape.shared_intermediate > 0)
            && ((rt.shape.shared_intermediate % 4) == 0)
            && (gu.N == 2 * rt.shape.shared_intermediate)
            && ((gu.K % 64) == 0);
    }

    void launch_dense_aux_prerot(
        const __nv_bfloat16* xrot, const H64Int6WeightView& w, __nv_bfloat16* y,
        int T, cudaStream_t st, int8_t* pq8, float* psc, bool x_already_q8 = false,
        const __nv_bfloat16* x_bf16 = nullptr, bool x_already_mxf4 = false,
        bool use_main_mxf4_x = false
    ) {
        if (w.is_fp8()) {
            const __nv_bfloat16* x_src = (x_bf16 != nullptr) ? x_bf16 : xrot;
            uint8_t* xf = (rt.scratch.fp8_x_aux != nullptr) ? rt.scratch.fp8_x_aux : reinterpret_cast<uint8_t*>(pq8);
            float*   xs = (rt.scratch.fp8_xsc_aux != nullptr) ? rt.scratch.fp8_xsc_aux : psc;
            uint32_t* fp8_sk_done = (use_w2_turnstile_sk && !canonical_prefix_invariant) ? dSplitKDone_aux : nullptr;
            kernels::launch_fp8_e4m3_dense_linear(
                x_src, w.fp8, w.fp8_sc, y, T, w.N, w.K, st,
                dDenseSplitK_aux, fp8_sk_done, canonical_prefix_invariant,
                xf, xs, /*x_already_fp8=*/x_already_q8);
            return;
        }
        if (w.is_nvfp4()) {
            const __nv_bfloat16* x_src = (x_bf16 != nullptr) ? x_bf16 : xrot;
            uint32_t* xq4 = use_main_mxf4_x ? rt.scratch.mxf4_x_q4_main : rt.scratch.mxf4_x_q4_aux;
            uint8_t*  xs1 = use_main_mxf4_x ? rt.scratch.mxf4_x_s1_main : rt.scratch.mxf4_x_s1_aux;
            kernels::launch_mxf4_dense_linear(
                x_src, w.q4, w.s1, w.s2, y, T, w.N, w.K, st,
                xq4, xs1, x_already_mxf4,
                rt.scratch.mxf4_splitk_aux, rt.scratch.mxf4_done_aux,
                /*decode_two_term=*/(!mxf4_dense_1t || mxf4_dense_decode_2t), canonical_prefix_invariant);
            return;
        }
        if (use_w2_t1_dense && T == 1 && !canonical_prefix_invariant && !w.is_int8() && w.K >= 2048) {
            kernels::launch_h64_int6_gemv_t1_v4(xrot, w.qlo, w.qhi, w.sc, y, w.N, w.K, st);
            return;
        }
        if (use_w5d_fast_t32 && !canonical_prefix_invariant && !w.is_int8()
            && xrot != nullptr && !x_already_q8 && T > 16 && T <= 32 && ((w.N % 16) == 0) && ((w.K % 256) == 0)) {
            kernels::launch_h64_int6_tc_tidar32(xrot, w.qlo, w.qhi, w.sc, y, T, w.N, w.K, st, dDenseSplitK_aux, dSplitKDone_aux);
            return;
        }
        if (use_w6a_fast_t64 && !canonical_prefix_invariant && !w.is_int8()
            && xrot != nullptr && !x_already_q8 && T > 32 && T <= 64 && w.N <= 4096 && ((w.N % 16) == 0) && ((w.K % 256) == 0)) {
            for (int off = 0; off < T; off += 32) {
                const int c = std::min(32, T - off);
                kernels::launch_h64_int6_tc_tidar32(
                    xrot + static_cast<size_t>(off) * w.K, w.qlo, w.qhi, w.sc,
                    y + static_cast<size_t>(off) * w.N, c, w.N, w.K, st, dDenseSplitK_aux, dSplitKDone_aux);
            }
            return;
        }
        uint32_t* sk_done = (use_w2_turnstile_sk && !canonical_prefix_invariant && T >= 2 && T <= 16)
                          ? dSplitKDone_aux : nullptr;
        if (w.is_int8()) {
            float*    i8_aux_sk_buf  = (use_h64i8_turnstile_sk && !canonical_prefix_invariant && T >= 2 && T <= 16)
                                     ? dDenseSplitK_aux : nullptr;
            uint32_t* i8_aux_sk_done = (use_h64i8_turnstile_sk && use_w2_turnstile_sk && !canonical_prefix_invariant && T >= 2 && T <= 16)
                                     ? dSplitKDone_aux : nullptr;
            kernels::launch_h64_int8_gemv_prerot(
                xrot, w.q8, w.sc, y, T, w.N, w.K, st, i8_aux_sk_buf, canonical_prefix_invariant, pq8, psc, nullptr,
                x_already_q8, /*use_2cta_prefill=*/false, nullptr, nullptr, i8_aux_sk_done);
        } else {
            kernels::launch_h64_int6_gemv_prerot(
                xrot, w.qlo, w.qhi, w.sc, y, T, w.N, w.K, st, nullptr, canonical_prefix_invariant, pq8, psc, nullptr,
                x_already_q8, /*use_2cta_prefill=*/false, nullptr, nullptr, sk_done);
        }
    }

    void launch_shared_down_nvfp4(
        const H64Int6WeightView& w_down, int T, cudaStream_t aux_st,
        int8_t* pq8_aux = nullptr, float* psc_aux = nullptr
    ) {
        const auto& s = rt.shape;
        const int mxf4_prefill_min_T = mxf4_dense_decode_2t ? 64 : 32;
        const bool emit_shared_mxf4 = !canonical_prefix_invariant && mxf4_dense_1t
                                   && ((use_w5a_mxf4_epilogues && T > mxf4_prefill_min_T)
                                       || (!mxf4_dense_decode_2t && kernels::optc_use_w10c_shared_swiglu() && T >= 2 && T <= 32))
                                   && ((s.shared_intermediate % 128) == 0)
                                   && (rt.scratch.mxf4_x_q4_aux != nullptr)
                                   && (rt.scratch.mxf4_x_s1_aux != nullptr);
        if (emit_shared_mxf4) {
            kernels::launch_shared_swiglu_mxf4_1t<true>(
                dTmp_s, rt.scratch.mxf4_x_q4_aux, rt.scratch.mxf4_x_s1_aux,
                T, s.shared_intermediate, aux_st);
            launch_dense_aux_prerot(
                dSw_s, w_down, dY_sh, T, aux_st, pq8_aux, psc_aux,
                false, dSw_s, /*x_already_mxf4=*/true, /*use_main_mxf4_x=*/false);
        } else {
            const int sw_n = T * s.shared_intermediate;
            swiglu_bf16_kernel<<<(sw_n + 255) / 256, 256, 0, aux_st>>>(dTmp_s, dSw_s, T, s.shared_intermediate);
            launch_dense_aux_prerot(dSw_s, w_down, dY_sh, T, aux_st, pq8_aux, psc_aux, false, dSw_s, false);
        }
    }

    bool can_defer_moe_wb_to_next_attn_hc(
        int li, int T_cur, bool has_early_exit = false, int exit_L = -1
    ) const {
        const auto& s = rt.shape;
        if (canonical_prefix_invariant || !kernels::optc_use_w10c_hc_moe_fuse()) return false;
        if (!kernels::optc_use_w5b6_hc_decode() || !kernels::optc_use_w8a2_hc()) return false;
        if (T_cur < 16 || T_cur > 32 || s.hidden_size != 2048 || s.hc_lowrank != 256) return false;
        if (li + 1 >= s.n_layers) return false;
        if (ple.enabled && (li + 1 == s.ple_layer_idx)) return false;
        if (has_early_exit && (li + 1 == exit_L)) return false;
        if (loop_enabled()) {
            const int c0 = loop_adapter->core_start();
            const int c1 = loop_adapter->core_end();
            if (li == c0 - 1 || li == c1 - 1 || loop_adapter->is_mixer_layer(li + 1)) return false;
        }
        if (dTapBuf != nullptr && !tap_mode_attn_gr) {
            for (int tp = 0; tp < 5; ++tp) {
                if (tap_layers[tp] == li) return false;
            }
        }
        const auto& next_lw = layers[li + 1];
        if (!next_lw.attn_hc_down.is_nvfp4() || !next_lw.attn_hc_up.is_nvfp4()) return false;
        const bool next_attn_nvfp4 = (next_lw.type == LayerType::GDN)
            ? next_lw.gdn_qkvz.is_nvfp4() : next_lw.qsa_q_gate.is_nvfp4();
        return next_attn_nvfp4;
    }

    // Wave H #1: Prefill cross-layer deferred MoE writeback into layer (li+1)'s fused 1-pass FP8 HC!
    bool can_defer_prefill_fp8_moe_wb(int li, int T_cur) const {
        const auto& s = rt.shape;
        if (canonical_prefix_invariant || !kernels::optc_fp8_hc_fused_wb_down()) return false;
        if (T_cur < 64 || s.hidden_size != 2048 || s.hc_lowrank != 256) return false;
        if (li + 1 >= s.n_layers) return false;
        if (ple.enabled && (li + 1 == s.ple_layer_idx)) return false;
        if (loop_enabled()) {
            const int c0 = loop_adapter->core_start();
            const int c1 = loop_adapter->core_end();
            if (li == c0 - 1 || li == c1 - 1 || loop_adapter->is_mixer_layer(li + 1)) return false;
        }
        if (dTapBuf != nullptr && !tap_mode_attn_gr) {
            for (int tp = 0; tp < 5; ++tp) {
                if (tap_layers[tp] == li) return false;
            }
        }
        const auto& next_lw = layers[li + 1];
        return next_lw.attn_hc_down.is_fp8() && next_lw.attn_hc_up.is_fp8();
    }

    // Unified HC Readout (+ optional Writeback) dispatching Dynamic HC (WT-4A SRAM-fused / Stage-2 prefill or baseline),
    // Moonshot M1 Static-HC (with fused EMIT_MXF4_1T!), or legacy static fallback.
    // Returns true iff `rt.scratch.mxf4_x_q4_main/s1_main` was populated inline for x_already_mxf4!
    template <bool DO_WB>
    bool launch_hc_readout_step(
        const float* hc_gamma,
        const HcMatrixView& hc_down, const HcMatrixView& hc_up, const __nv_bfloat16* hc_inj,
        bool is_static_hc, const float* static_gate, bool gate_scalar,
        const float* wb_dyn_inj, const float* wb_static_inj,
        bool next_is_nvfp4, int T, uint32_t* hc_prefill_done_ptr,
        const float*& out_inj_ptr,
        bool force_fp16_tc_hc = false,
        int layer_idx = -1,
        const __nv_bfloat16* lora_block_out = nullptr,
        int lora_draft_start = 0,
        int lora_bd = 0,
        const kernels::HcDeferredMoeWb* deferred_moe_wb = nullptr,
        bool next_is_fp8 = false
    ) {
        const int H = rt.shape.hidden_size;
        const int R = rt.shape.hc_lowrank;
        out_inj_ptr = dInjZero;
        auto flush_lora_fallback = [&]() {
            if constexpr (DO_WB) {
                if (lora_block_out != nullptr && lora_bd > 0 && solospec_adapter != nullptr) {
                    solospec_adapter->launch_add_lora_out_fallback(dY, lora_draft_start, lora_bd, H, st_main);
                }
            }
        };
        const bool has_deferred_moe_wb = (!DO_WB) && (deferred_moe_wb != nullptr) && deferred_moe_wb->active();
        auto flush_deferred_moe_wb_fallback = [&]() {
            if (has_deferred_moe_wb) {
                if (deferred_moe_wb->moe_y_bf16 != nullptr) {
                    kernels::moe_bf16_shared_hc_wb_kernel<<<T, 256, 0, st_main>>>(
                        deferred_moe_wb->moe_y_bf16, deferred_moe_wb->shared_out,
                        deferred_moe_wb->mlp_x_in, deferred_moe_wb->w_sh_gate, deferred_moe_wb->prev_inj, dX, T, H);
                } else {
                    kernels::moe_f32_shared_hc_wb_kernel<false><<<dim3(T, 4), 128, 0, st_main>>>(
                        const_cast<float*>(deferred_moe_wb->moe_y_f32), deferred_moe_wb->shared_out,
                        deferred_moe_wb->mlp_x_in, deferred_moe_wb->w_sh_gate, deferred_moe_wb->prev_inj, dX, T, H);
                }
            }
        };
        if (hc_down != nullptr) {
            // Keep `prev_inj` and `Inj_out` strictly non-aliasing when `DO_WB == true` or `has_deferred_moe_wb == true`!
            const float* active_prev_inj = DO_WB ? wb_dyn_inj : (has_deferred_moe_wb ? deferred_moe_wb->prev_inj : nullptr);
            float* inj_dst = (active_prev_inj == dHcInj && dHcInj_alt != nullptr) ? dHcInj_alt : dHcInj;

            // Wave F1 + Wave H #1/#5: Native Blackwell Per-Row FP8-E4M3 Dynamic HC
            // (1-pass WB + deferred prefill MoE WB + RMS + Down + Inj, T_sub=2048 L2-pinned Up + optional Direct FP8 Emit!)
            if (hc_down.is_fp8() && hc_up.is_fp8()) {
                const bool fp8_fuses_deferred_moe = has_deferred_moe_wb && (deferred_moe_wb->moe_y_bf16 != nullptr)
                                                 && !canonical_prefix_invariant && (T >= 512)
                                                 && kernels::optc_fp8_hc_fused_wb_down();
                if (!fp8_fuses_deferred_moe) flush_deferred_moe_wb_fallback();
                flush_lora_fallback();
                const bool emit_rot = !next_is_nvfp4 && !next_is_fp8;
                // Direct FP8 emit: attn HC writes to fp8_x_main (consumed by qkvz/qkv on st_main);
                // MLP HC (DO_WB=true) writes to fp8_x_aux (consumed by shared_gate_up on st_aux after ev_fork).
                uint8_t* y_fp8_dst = DO_WB ? rt.scratch.fp8_x_aux : rt.scratch.fp8_x_main;
                float*   y_sc_dst  = DO_WB ? rt.scratch.fp8_xsc_aux : rt.scratch.fp8_xsc_main;
                const bool emit_fp8 = next_is_fp8 && !emit_rot && !canonical_prefix_invariant
                                   && (T >= 32) && !kernels::optc_fp8_prefill_bf16act()
                                   && (y_fp8_dst != nullptr) && (y_sc_dst != nullptr)
                                   && (hc_prefill_done_ptr != nullptr);
                // Wave K2: Inline 1-Term MXF4 (E2M1 + UE4M3 g16) emit inside `hc_up_mix_fp8_2stage_znorm_kernel`
                // for mixed FP8-HC -> NVFP4-Dense layers (e.g. V3-MIX3-GDNFP4's 29 middle GDN layers)!
                // Both attn HC (DO_WB=false) and MLP HC (DO_WB=true) write to `mxf4_x_q4_main/s1_main`
                // (matching NVFP4-HC/SRAM-HC and `launch_dense_aux_prerot(..., use_main_mxf4_x=true)`).
                uint32_t* y_mxf4_q4_dst = rt.scratch.mxf4_x_q4_main;
                uint8_t*  y_mxf4_s1_dst = rt.scratch.mxf4_x_s1_main;
                const bool emit_mxf4 = !emit_fp8 && next_is_nvfp4 && !emit_rot && !canonical_prefix_invariant
                                    && (T >= 512) && ((H % 128) == 0) && (R == 256)
                                    && (dHcGate != nullptr)
                                    && kernels::optc_fp8_hc_up_emit_mxf4()
                                    && (y_mxf4_q4_dst != nullptr) && (y_mxf4_s1_dst != nullptr);
                const bool use_hc_u1 = !canonical_prefix_invariant && !emit_fp8 && !emit_mxf4
                                    && !fp8_fuses_deferred_moe
                                    && (T >= 1 && T <= 16) && (H == 2048) && (R == 256)
                                    && kernels::optc_hc_wb_down_u1();
                if (!use_hc_u1 || !kernels::launch_hc_dynamic_fp8_u1<DO_WB>(
                        dX, DO_WB ? dY : nullptr, DO_WB ? wb_dyn_inj : nullptr,
                        hc_gamma, hc_down, hc_up, hc_inj,
                        dHcNorm, dHcDown, inj_dst, dY_in,
                        emit_rot ? dAttnRot : nullptr,
                        T, H, R, st_main,
                        reinterpret_cast<float*>(dHcGate), dHcSplitkDone)) {
                    kernels::launch_hc_dynamic_fp8_fused<DO_WB>(
                        dX, DO_WB ? dY : nullptr, DO_WB ? wb_dyn_inj : nullptr,
                        hc_gamma, hc_down, hc_up, hc_inj,
                        dHcNorm, dHcDown, inj_dst, dY_in,
                        emit_rot ? dAttnRot : nullptr,
                        T, H, R, st_main,
                        reinterpret_cast<float*>(dHcGate), canonical_prefix_invariant,
                        dHcSplitkDone, hc_prefill_done_ptr,
                        emit_fp8 ? y_fp8_dst : nullptr,
                        emit_fp8 ? y_sc_dst : nullptr,
                        0.0f,
                        fp8_fuses_deferred_moe ? deferred_moe_wb->moe_y_bf16 : nullptr,
                        fp8_fuses_deferred_moe ? deferred_moe_wb->shared_out : nullptr,
                        fp8_fuses_deferred_moe ? deferred_moe_wb->prev_inj   : nullptr,
                        fp8_fuses_deferred_moe ? deferred_moe_wb->mlp_x_in   : nullptr,
                        fp8_fuses_deferred_moe ? deferred_moe_wb->w_sh_gate  : nullptr,
                        /*force_dec_i1=*/-1,
                        emit_mxf4 ? y_mxf4_q4_dst : nullptr,
                        emit_mxf4 ? y_mxf4_s1_dst : nullptr);
                }
                out_inj_ptr = inj_dst;
                return emit_fp8 || emit_mxf4;
            }

            // Wave 5A2: Blackwell Native `mxf4nvf4` Dynamic HC (T=1, Small-T 2..64, AND Prefill T>64 with inline EMIT_MXF4_1T!)
            if (hc_down.is_nvfp4() && hc_up.is_nvfp4()) {
                void*     hc_ws = (T <= 64) ? rt.scratch.hc_dyn_ws : dHcNvfp4PrefillWs;
                uint32_t* hc_sk = rt.scratch.hc_dyn_sk_done;
                const bool emit_rot  = !next_is_nvfp4 && !next_is_fp8;
                const int mxf4_prefill_min_T = mxf4_dense_decode_2t ? 64 : 32;
                const bool emit_mxf4 = !canonical_prefix_invariant && next_is_nvfp4
                                    && ((T > mxf4_prefill_min_T)
                                        || (!mxf4_dense_decode_2t && mxf4_dense_1t && kernels::optc_use_w10c_dense_preq() && T >= 2 && T <= 32)
                                        || (!mxf4_dense_decode_2t && mxf4_dense_1t && kernels::optc_use_w8a2_dense() && T >= 28))
                                    && ((H % 128) == 0)
                                    && (rt.scratch.mxf4_x_q4_main != nullptr) && (rt.scratch.mxf4_x_s1_main != nullptr);
                const int w8a2_min_t = kernels::optc_use_w10c_hc_moe_fuse() ? 16 : 28;
                const bool will_use_w8a2 = !emit_rot && !canonical_prefix_invariant
                                        && kernels::optc_use_w5b6_hc_decode() && kernels::optc_use_w8a2_hc()
                                        && (T >= w8a2_min_t) && (T <= 32) && (H == 2048) && (R == 256);
                const bool nvfp4_fuses_lora = DO_WB && will_use_w8a2;
                if (!nvfp4_fuses_lora) flush_lora_fallback();
                if (has_deferred_moe_wb && !will_use_w8a2) flush_deferred_moe_wb_fallback();
                const __nv_bfloat16* nvfp4_lora = nvfp4_fuses_lora ? lora_block_out : nullptr;
                const kernels::HcDeferredMoeWb* hc_moe_wb = (has_deferred_moe_wb && will_use_w8a2) ? deferred_moe_wb : nullptr;
                // Wave 8B P1: Selective per-layer 1T/2T NVFP4-HC bitmask + decode-only 2T mode
                bool use_2t = hc_nvfp4_two_term;
                if (hc_nvfp4_2t_decode_only && T <= 64) {
                    use_2t = true;
                } else if (hc_nvfp4_2t_mask != 0 && layer_idx >= 0 && layer_idx < 64) {
                    use_2t = ((hc_nvfp4_2t_mask >> layer_idx) & 1ULL) != 0;
                }
                auto dispatch_nvfp4 = [&]<bool EMIT_ROT, bool EMIT_MXF4>() {
                    if (use_2t) {
                        kernels::launch_hc_dynamic_nvfp4_fused<DO_WB, EMIT_ROT, EMIT_MXF4, true>(
                            dX, DO_WB ? dY : nullptr, DO_WB ? wb_dyn_inj : nullptr,
                            hc_gamma, hc_down.q4, hc_down.s1, hc_down.s2,
                            hc_up.q4, hc_up.s1, hc_up.s2,
                            hc_inj, inj_dst, dY_in,
                            EMIT_ROT ? reinterpret_cast<__half*>(dAttnRot) : nullptr,
                            EMIT_MXF4 ? rt.scratch.mxf4_x_q4_main : nullptr,
                            EMIT_MXF4 ? rt.scratch.mxf4_x_s1_main : nullptr,
                            hc_ws, hc_sk, T, H, R, st_main, 4096, 1e-6f, canonical_prefix_invariant,
                            nvfp4_lora, lora_draft_start, hc_moe_wb);
                    } else {
                        kernels::launch_hc_dynamic_nvfp4_fused<DO_WB, EMIT_ROT, EMIT_MXF4, false>(
                            dX, DO_WB ? dY : nullptr, DO_WB ? wb_dyn_inj : nullptr,
                            hc_gamma, hc_down.q4, hc_down.s1, hc_down.s2,
                            hc_up.q4, hc_up.s1, hc_up.s2,
                            hc_inj, inj_dst, dY_in,
                            EMIT_ROT ? reinterpret_cast<__half*>(dAttnRot) : nullptr,
                            EMIT_MXF4 ? rt.scratch.mxf4_x_q4_main : nullptr,
                            EMIT_MXF4 ? rt.scratch.mxf4_x_s1_main : nullptr,
                            hc_ws, hc_sk, T, H, R, st_main, 4096, 1e-6f, canonical_prefix_invariant,
                            nvfp4_lora, lora_draft_start, hc_moe_wb);
                    }
                };
                if (emit_rot) {
                    dispatch_nvfp4.template operator()<true, false>();
                } else if (emit_mxf4) {
                    dispatch_nvfp4.template operator()<false, true>();
                } else {
                    dispatch_nvfp4.template operator()<false, false>();
                }
                out_inj_ptr = inj_dst;
                return emit_mxf4;
            }
            flush_deferred_moe_wb_fallback();

            // Wave 4A / 6A / Wave A1 / Wave D2 (`1 <= T <= 64`): Zero-KLD SRAM-fused Exact Dynamic HC8
            // Used for NVFP4 dense (`next_is_nvfp4`), Wave D2 H64-INT8/INT6 (`T=2..64`, zero-turnstile 128-CTA + 256-CTA L2-hot WHT-64),
            // legacy Wave A1 (`use_h64i8_fast_hc8`), AND Wave 6A fast spec-verify (`T=33..64`, `force_fp16_tc_hc`)!
            const bool next_skip_rot = next_is_nvfp4 || next_is_fp8;
            const bool want_d2_h64i8 = !next_skip_rot && (T >= 2) && (T <= 64) && (R == 256)
                                    && (DO_WB ? use_h64i8_fast_hc8_mlp : use_h64i8_fast_hc8_attn);
            const bool can_w4a_small = use_w4a_fused_dyn_hc
                                    && (next_skip_rot || want_d2_h64i8 || use_h64i8_fast_hc8 || (use_w6a_fast_t64 && T > 32 && force_fp16_tc_hc))
                                    && !canonical_prefix_invariant
                                    && hc_down.is_int8() && hc_up.is_int8()
                                    && (T >= 1) && (T <= 64)
                                    && ((T == 1) ? ((H % 64) == 0) : ((H % 512) == 0))
                                    && ((R % 64) == 0) && (R <= 320)
                                    && (rt.scratch.hc_dyn_ws != nullptr) && (rt.scratch.hc_dyn_sk_done != nullptr);
            if (can_w4a_small) {
                flush_lora_fallback();
                // Emit inline MXF4 strictly for `next_is_nvfp4 && T > 32` (`mxf4_dense_prefill_1t_bm128_kernel`);
                // `T <= 32` runs `mxf4_dense_gemv_t1` / `mxf4_dense_tc_decode_kernel<8|16|32>` directly on BF16 `dY_in`
                // while still getting the 128-CTA high-occupancy HC-Up kernel (`EMIT_FP16_ROT=false`)!
                const bool emit_mxf4 = next_is_nvfp4 && (T > (mxf4_dense_decode_2t ? 64 : 32)) && ((H % 128) == 0)
                                    && (rt.scratch.mxf4_x_q4_main != nullptr) && (rt.scratch.mxf4_x_s1_main != nullptr);
                if (emit_mxf4) {
                    kernels::launch_hc_dynamic_sram_fused<DO_WB, false, true>(
                        dX, DO_WB ? dY : nullptr, DO_WB ? wb_dyn_inj : nullptr,
                        hc_gamma, hc_down.q8, hc_down.sc, hc_up.q8, hc_up.sc,
                        hc_inj, inj_dst, dY_in, nullptr,
                        rt.scratch.mxf4_x_q4_main, rt.scratch.mxf4_x_s1_main,
                        rt.scratch.hc_dyn_ws, rt.scratch.hc_dyn_sk_done,
                        T, H, R, st_main);
                    out_inj_ptr = inj_dst;
                    return true;
                }
                if (want_d2_h64i8) {
                    kernels::launch_hc_dynamic_sram_fused<DO_WB, false, false>(
                        dX, DO_WB ? dY : nullptr, DO_WB ? wb_dyn_inj : nullptr,
                        hc_gamma, hc_down.q8, hc_down.sc, hc_up.q8, hc_up.sc,
                        hc_inj, inj_dst, dY_in, nullptr, nullptr, nullptr,
                        rt.scratch.hc_dyn_ws, rt.scratch.hc_dyn_sk_done,
                        T, H, R, st_main);
                    if (dAttnRot != nullptr) {
                        kernels::hc_l2hot_wht64_bf16_to_fp16_kernel<<<dim3(H >> 6, T), 32, 0, st_main>>>(
                            dY_in, reinterpret_cast<__half*>(dAttnRot), H);
                    }
                    out_inj_ptr = inj_dst;
                    return false;
                }
                if (!next_skip_rot && use_h64i8_fast_hc8 && dAttnRot != nullptr) {
                    kernels::launch_hc_dynamic_sram_fused<DO_WB, true, false>(
                        dX, DO_WB ? dY : nullptr, DO_WB ? wb_dyn_inj : nullptr,
                        hc_gamma, hc_down.q8, hc_down.sc, hc_up.q8, hc_up.sc,
                        hc_inj, inj_dst, dY_in, reinterpret_cast<__half*>(dAttnRot), nullptr, nullptr,
                        rt.scratch.hc_dyn_ws, rt.scratch.hc_dyn_sk_done,
                        T, H, R, st_main);
                    out_inj_ptr = inj_dst;
                    return false;
                }
                kernels::launch_hc_dynamic_sram_fused<DO_WB, false, false>(
                    dX, DO_WB ? dY : nullptr, DO_WB ? wb_dyn_inj : nullptr,
                    hc_gamma, hc_down.q8, hc_down.sc, hc_up.q8, hc_up.sc,
                    hc_inj, inj_dst, dY_in, nullptr, nullptr, nullptr,
                    rt.scratch.hc_dyn_ws, rt.scratch.hc_dyn_sk_done,
                    T, H, R, st_main);
                if (!next_skip_rot) {
                    const int total_warps = T * (H >> 6);
                    kernels::h64_rotate_to_fp16_kernel<<<(total_warps + 7) / 8, 256, 0, st_main>>>(
                        dY_in, reinterpret_cast<__half*>(dAttnRot), T, H);
                }
                out_inj_ptr = inj_dst;
                return false;
            }

            // Wave 4A Regime 1 (`T > 64` prefill, M1-FP4-Dense `next_is_nvfp4` ONLY): Keep winning Base Stage 0+1
            // (`hc_wb_invrms_inj` + `hc_down_turnstile`) and dispatch Stage 2 to WT-4A `hc_dyn_fused_up_mix_prefill_kernel`
            // with inline `EMIT_MXF4_1T=true` (skips 80x separate MXF4 quantize kernels!).
            const bool can_w4a_prefill = use_w4a_fused_dyn_hc && next_is_nvfp4 && !canonical_prefix_invariant
                                      && hc_down.is_int8() && hc_up.is_int8()
                                      && (T > 64) && (H >= 1024) && ((H % 64) == 0) && (R == 256)
                                      && (dHcNorm != nullptr) && (dHcGate != nullptr);
            if (can_w4a_prefill) {
                flush_lora_fallback();
                const int n_t64 = (T + 63) / 64;
                const int sk    = (n_t64 <= 32) ? 8 : 4;
                float*         inv_rms_buf = reinterpret_cast<float*>(dHcNorm);
                __nv_bfloat16* part_bf16   = dHcGate;
                int8_t*        m_q8        = reinterpret_cast<int8_t*>(part_bf16 + static_cast<size_t>(sk) * T * R);
                float*         m_sc        = reinterpret_cast<float*>(m_q8 + static_cast<size_t>(T) * R);
                const bool has_inj = (hc_inj != nullptr && inj_dst != nullptr);

                if (has_inj) {
                    kernels::hc_wb_invrms_inj_prefill_kernel<DO_WB, true><<<T, 256, 0, st_main>>>(
                        dX, DO_WB ? dY : nullptr, DO_WB ? wb_dyn_inj : nullptr,
                        hc_gamma, hc_inj, inv_rms_buf, inj_dst, T, H);
                } else if constexpr (DO_WB) {
                    kernels::hc_wb_invrms_inj_prefill_kernel<true, false><<<T, 256, 0, st_main>>>(
                        dX, dY, wb_dyn_inj, nullptr, nullptr, inv_rms_buf, nullptr, T, H);
                } else {
                    kernels::hc_wb_invrms_inj_prefill_kernel<false, false><<<dim3(T, 4), 256, 0, st_main>>>(
                        dX, nullptr, nullptr, nullptr, nullptr, inv_rms_buf, nullptr, T, H);
                }
                if (hc_prefill_done_ptr != nullptr) {
                    kernels::hc_down_1pass_sk_i8_turnstile_kernel<<<dim3(n_t64, sk), 256, 0, st_main>>>(
                        dX, inv_rms_buf, hc_gamma, hc_down.q8, hc_down.sc,
                        part_bf16, m_q8, m_sc, hc_prefill_done_ptr, T, H, R, sk);
                } else {
                    kernels::hc_down_1pass_sk_i8_2stage_znorm_kernel<<<dim3(n_t64, sk), 256, 0, st_main>>>(
                        dX, inv_rms_buf, hc_gamma, hc_down.q8, hc_down.sc, part_bf16, T, H, R, sk);
                    kernels::hc_down_sk_reduce_q8_only_kernel<<<(T + 7) / 8, 256, 0, st_main>>>(
                        part_bf16, m_q8, m_sc, T, R, sk);
                }

                out_inj_ptr = inj_dst;
                const bool emit_mxf4 = ((H % 128) == 0)
                                    && (rt.scratch.mxf4_x_q4_main != nullptr) && (rt.scratch.mxf4_x_s1_main != nullptr);
                if (emit_mxf4) {
                    kernels::launch_hc_dyn_fused_up_mix_prefill<false, true>(
                        m_q8, m_sc, hc_up.q8, hc_up.sc, dX, inv_rms_buf, hc_gamma,
                        dY_in, nullptr, rt.scratch.mxf4_x_q4_main, rt.scratch.mxf4_x_s1_main,
                        T, H, R, st_main);
                    return true;
                }
                kernels::launch_hc_dyn_fused_up_mix_prefill<false, false>(
                    m_q8, m_sc, hc_up.q8, hc_up.sc, dX, inv_rms_buf, hc_gamma,
                    dY_in, nullptr, nullptr, nullptr, T, H, R, st_main);
                return false;
            }

            if (force_fp16_tc_hc && T > 16 && T <= 32 && hc_down.is_int8() && hc_up.is_int8()
                && R == 256 && ((4 * H) % 2048 == 0) && ((H % 16) == 0) && dHcSplitkDone != nullptr
                && (static_cast<size_t>(max_batch_cap) * 4 * H * sizeof(__nv_bfloat16) >= 8ULL * (R + 4) * 32ULL * sizeof(float))) {
                kernels::launch_hc_dynamic_readout_tidar32<DO_WB>(
                    dX, DO_WB ? dY : nullptr, DO_WB ? wb_dyn_inj : nullptr,
                    hc_gamma, hc_down, hc_up, hc_inj,
                    dHcNorm, dHcDown, dHcInj, dY_in, dAttnRot, T, H, R, st_main,
                    reinterpret_cast<float*>(dHcGate), dHcSplitkDone,
                    lora_block_out, lora_draft_start);
                out_inj_ptr = dHcInj;
                return false;
            }
            flush_lora_fallback();
            float* hc_tc_partial = (force_fp16_tc_hc && T >= 32) ? nullptr : reinterpret_cast<float*>(dHcGate);
            kernels::launch_hc_dynamic_readout_fused<DO_WB>(
                dX, DO_WB ? dY : nullptr, DO_WB ? wb_dyn_inj : nullptr,
                hc_gamma, hc_down, hc_up, hc_inj,
                dHcNorm, dHcDown, dHcInj, dY_in, next_skip_rot ? nullptr : dAttnRot, T, H, R, st_main,
                hc_tc_partial, canonical_prefix_invariant, dHcSplitkDone,
                /*fuse_fast=*/(use_w1_fast_hc && T <= 16),
                nullptr, nullptr, nullptr, hc_prefill_done_ptr);
            out_inj_ptr = dHcInj;
            return false;
        }
        if (is_static_hc) {
            flush_deferred_moe_wb_fallback();
            flush_lora_fallback();
            if (next_is_nvfp4 || next_is_fp8) {
                // Use inline EMIT_MXF4_1T strictly for prefill `T > 32` (`mxf4_dense_prefill_1t_bm128_kernel`).
                // Keeping `T <= 32` (Tree-16 & MoE-TiDAR `T=16+16=32`) on `mxf4_dense_tc_decode_kernel<8|16|32>`
                // preserves Split-K saturation, respects `--dense-fmt nvfp4` 2-Term decode, and keeps
                // `tidar_step(16+16)` prefix `0..15` 0-ULP kernel-identical to `spec_verify(16)`!
                const bool emit_mxf4 = next_is_nvfp4 && (T > (mxf4_dense_decode_2t ? 64 : 32)) && ((H % 128) == 0)
                                    && (rt.scratch.mxf4_x_q4_main != nullptr) && (rt.scratch.mxf4_x_s1_main != nullptr);
                if (emit_mxf4) {
                    kernels::launch_hc_static_wb_readout_h64<DO_WB, false, true>(
                        dX, DO_WB ? dY : nullptr, DO_WB ? wb_static_inj : nullptr,
                        hc_gamma, static_gate, dY_in, nullptr,
                        rt.scratch.mxf4_x_q4_main, rt.scratch.mxf4_x_s1_main,
                        T, H, gate_scalar, st_main);
                    return true;
                }
                kernels::launch_hc_static_wb_readout_h64<DO_WB, false, false>(
                    dX, DO_WB ? dY : nullptr, DO_WB ? wb_static_inj : nullptr,
                    hc_gamma, static_gate, dY_in, nullptr, nullptr, nullptr,
                    T, H, gate_scalar, st_main);
                return false;
            }
            kernels::launch_hc_static_wb_readout_h64<DO_WB, true, false>(
                dX, DO_WB ? dY : nullptr, DO_WB ? wb_static_inj : nullptr,
                hc_gamma, static_gate, dY_in, reinterpret_cast<__half*>(dAttnRot), nullptr, nullptr,
                T, H, gate_scalar, st_main);
            return false;
        }
        flush_deferred_moe_wb_fallback();
        if constexpr (DO_WB) {
            kernels::launch_hc_writeback_readout_h64_bf16(dX, dY, wb_dyn_inj, hc_gamma, nullptr, dY_in, dAttnRot, T, H, st_main);
        } else {
            kernels::launch_hc_readout_h64_bf16(dX, hc_gamma, nullptr, dY_in, dAttnRot, T, H, st_main);
        }
        return false;
    }

    // Unified Final `hyper_connection_mixer` collapse -> `dY[T_fin, H]` BF16 (feeds LM Head; no WHT-64 / no W_inj!)
    void launch_final_hc_step(
        __nv_bfloat16* dX_src, int T_fin,
        uint32_t* hc_prefill_done_ptr = nullptr,
        bool force_fp16_tc_hc = false
    ) {
        const int H = rt.shape.hidden_size;
        const int R = rt.shape.hc_lowrank;
        if (final_hc_down != nullptr) {
            if (final_hc_down.is_fp8() && final_hc_up.is_fp8()) {
                const bool use_hc_u1 = !canonical_prefix_invariant
                                    && (T_fin >= 1 && T_fin <= 16) && (H == 2048) && (R == 256)
                                    && kernels::optc_hc_wb_down_u1();
                if (!use_hc_u1 || !kernels::launch_hc_dynamic_fp8_u1<false>(
                        dX_src, nullptr, nullptr, final_hc_gamma,
                        final_hc_down, final_hc_up, nullptr,
                        dHcNorm, dHcDown, nullptr, dY, nullptr,
                        T_fin, H, R, st_main,
                        reinterpret_cast<float*>(dHcGate), dHcSplitkDone)) {
                    kernels::launch_hc_dynamic_fp8_fused<false>(
                        dX_src, nullptr, nullptr, final_hc_gamma,
                        final_hc_down, final_hc_up, nullptr,
                        dHcNorm, dHcDown, nullptr, dY, nullptr,
                        T_fin, H, R, st_main,
                        reinterpret_cast<float*>(dHcGate), canonical_prefix_invariant,
                        dHcSplitkDone, hc_prefill_done_ptr);
                }
                return;
            }
            if (final_hc_down.is_nvfp4() && final_hc_up.is_nvfp4()) {
                void*     hc_ws = (T_fin <= 64) ? rt.scratch.hc_dyn_ws : dHcNvfp4PrefillWs;
                uint32_t* hc_sk = rt.scratch.hc_dyn_sk_done;
                const bool use_2t_final = hc_nvfp4_two_term
                                       || (hc_nvfp4_2t_decode_only && T_fin <= 64)
                                       || (((hc_nvfp4_2t_mask >> 40) & 1ULL) != 0);
                if (use_2t_final) {
                    kernels::launch_hc_dynamic_nvfp4_fused<false, false, false, true>(
                        dX_src, nullptr, nullptr, final_hc_gamma,
                        final_hc_down.q4, final_hc_down.s1, final_hc_down.s2,
                        final_hc_up.q4, final_hc_up.s1, final_hc_up.s2,
                        nullptr, nullptr, dY, nullptr, nullptr, nullptr,
                        hc_ws, hc_sk, T_fin, H, R, st_main, 4096, 1e-6f, canonical_prefix_invariant);
                } else {
                    kernels::launch_hc_dynamic_nvfp4_fused<false, false, false, false>(
                        dX_src, nullptr, nullptr, final_hc_gamma,
                        final_hc_down.q4, final_hc_down.s1, final_hc_down.s2,
                        final_hc_up.q4, final_hc_up.s1, final_hc_up.s2,
                        nullptr, nullptr, dY, nullptr, nullptr, nullptr,
                        hc_ws, hc_sk, T_fin, H, R, st_main, 4096, 1e-6f, canonical_prefix_invariant);
                }
                return;
            }
            const bool want_d2_final = !has_nvfp4_dense && use_h64i8_fast_hc8_mlp && (T_fin >= 2) && (T_fin <= 64) && (R == 256);
            const bool can_w4a_small = use_w4a_fused_dyn_hc
                                    && (has_nvfp4_dense || want_d2_final || use_h64i8_fast_hc8 || (use_w6a_fast_t64 && T_fin > 32 && force_fp16_tc_hc))
                                    && !canonical_prefix_invariant
                                    && final_hc_down.is_int8() && final_hc_up.is_int8()
                                    && (T_fin >= 1) && (T_fin <= 64)
                                    && ((T_fin == 1) ? ((H % 64) == 0) : ((H % 512) == 0))
                                    && ((R % 64) == 0) && (R <= 320)
                                    && (rt.scratch.hc_dyn_ws != nullptr) && (rt.scratch.hc_dyn_sk_done != nullptr);
            if (can_w4a_small) {
                kernels::launch_hc_dynamic_sram_fused<false, false, false>(
                    dX_src, nullptr, nullptr, final_hc_gamma,
                    final_hc_down.q8, final_hc_down.sc, final_hc_up.q8, final_hc_up.sc,
                    nullptr, nullptr, dY, nullptr, nullptr, nullptr,
                    rt.scratch.hc_dyn_ws, rt.scratch.hc_dyn_sk_done,
                    T_fin, H, R, st_main);
                return;
            }
            const bool can_w4a_prefill = use_w4a_fused_dyn_hc && has_nvfp4_dense && !canonical_prefix_invariant
                                      && final_hc_down.is_int8() && final_hc_up.is_int8()
                                      && (T_fin > 64) && (H >= 1024) && ((H % 64) == 0) && (R == 256)
                                      && (dHcNorm != nullptr) && (dHcGate != nullptr);
            if (can_w4a_prefill) {
                const int n_t64 = (T_fin + 63) / 64;
                const int sk    = (n_t64 <= 32) ? 8 : 4;
                float*         inv_rms_buf = reinterpret_cast<float*>(dHcNorm);
                __nv_bfloat16* part_bf16   = dHcGate;
                int8_t*        m_q8        = reinterpret_cast<int8_t*>(part_bf16 + static_cast<size_t>(sk) * T_fin * R);
                float*         m_sc        = reinterpret_cast<float*>(m_q8 + static_cast<size_t>(T_fin) * R);
                kernels::hc_wb_invrms_inj_prefill_kernel<false, false><<<dim3(T_fin, 4), 256, 0, st_main>>>(
                    dX_src, nullptr, nullptr, nullptr, nullptr, inv_rms_buf, nullptr, T_fin, H);
                if (hc_prefill_done_ptr != nullptr) {
                    kernels::hc_down_1pass_sk_i8_turnstile_kernel<<<dim3(n_t64, sk), 256, 0, st_main>>>(
                        dX_src, inv_rms_buf, final_hc_gamma, final_hc_down.q8, final_hc_down.sc,
                        part_bf16, m_q8, m_sc, hc_prefill_done_ptr, T_fin, H, R, sk);
                } else {
                    kernels::hc_down_1pass_sk_i8_2stage_znorm_kernel<<<dim3(n_t64, sk), 256, 0, st_main>>>(
                        dX_src, inv_rms_buf, final_hc_gamma, final_hc_down.q8, final_hc_down.sc, part_bf16, T_fin, H, R, sk);
                    kernels::hc_down_sk_reduce_q8_only_kernel<<<(T_fin + 7) / 8, 256, 0, st_main>>>(
                        part_bf16, m_q8, m_sc, T_fin, R, sk);
                }
                kernels::launch_hc_dyn_fused_up_mix_prefill<false, false>(
                    m_q8, m_sc, final_hc_up.q8, final_hc_up.sc, dX_src, inv_rms_buf, final_hc_gamma,
                    dY, nullptr, nullptr, nullptr, T_fin, H, R, st_main);
                return;
            }
            if (force_fp16_tc_hc && T_fin > 16 && T_fin <= 32 && final_hc_down.is_int8() && final_hc_up.is_int8()
                && R == 256 && ((4 * H) % 2048 == 0) && ((H % 16) == 0) && dHcSplitkDone != nullptr
                && (static_cast<size_t>(max_batch_cap) * 4 * H * sizeof(__nv_bfloat16) >= 8ULL * (R + 4) * 32ULL * sizeof(float))) {
                kernels::launch_hc_dynamic_readout_tidar32<false>(
                    dX_src, nullptr, nullptr, final_hc_gamma, final_hc_down, final_hc_up, nullptr,
                    dHcNorm, dHcDown, nullptr, dY, nullptr, T_fin, H, R, st_main,
                    reinterpret_cast<float*>(dHcGate), dHcSplitkDone);
            } else {
                float* final_hc_partial = (force_fp16_tc_hc && T_fin >= 32) ? nullptr : reinterpret_cast<float*>(dHcGate);
                kernels::launch_hc_dynamic_readout_fused<false>(
                    dX_src, nullptr, nullptr, final_hc_gamma, final_hc_down, final_hc_up, nullptr,
                    dHcNorm, dHcDown, nullptr, dY, nullptr, T_fin, H, R, st_main, final_hc_partial, canonical_prefix_invariant, dHcSplitkDone,
                    /*fuse_fast=*/(use_w1_fast_hc && T_fin <= 16),
                    nullptr, nullptr, nullptr, hc_prefill_done_ptr);
            }
        } else if (final_hc_is_static) {
            kernels::launch_hc_static_wb_readout_h64<false, false, false>(
                dX_src, nullptr, nullptr, final_hc_gamma, final_hc_static_gate, dY, nullptr, nullptr, nullptr,
                T_fin, H, final_hc_gate_scalar, st_main);
        } else {
            final_hc4_rmsnorm_kernel<<<T_fin, 256, 0, st_main>>>(dX_src, final_norm_w, dY, T_fin, H);
        }
    }

    // Unified Wave 3C + Wave 1 + Fallback MoE + Shared-Expert Join + Dynamic/Static HC Writeback!
    void run_moe_and_epilogue(
        const LayerWeights& lw, const float* mlp_inj_ptr,
        int T, int li, bool use_tc_prefill, bool use_dual,
        bool spec_read_only = false, const int32_t* parent_idx = nullptr, int branch_len = 0,
        bool allow_defer_moe_wb = false, kernels::HcDeferredMoeWb* out_deferred_wb = nullptr,
        bool prev_moe_wb_deferred = false
    ) {
        const auto& s = rt.shape;
        const int H = s.hidden_size;
        const int K = s.layer_top_k[li];
        const bool is_static_mlp = lw.mlp_hc_is_static;
        kernels::RouterCausalEmaArgs ema_args{};
        const kernels::RouterCausalEmaArgs* ema_ptr =
            fill_router_ema_args(li, spec_read_only, ema_args, parent_idx, branch_len) ? &ema_args : nullptr;

        // 1) T == 1 Wave 3C Persistent Single-Launch Fused MoE (0-ULP exact, -40 graph nodes!)
        const bool can_w3c_t1 = use_w3c_moe_t1_persist && !canonical_prefix_invariant && (T == 1) && !use_tc_prefill
                             && (rt.decode_moe_mxf4_mode == 0) && (rt.scratch.moe_t1_sync != nullptr)
                             && ((H % 32) == 0) && (H <= 3072) && ((s.moe_intermediate % 32) == 0)
                             && (s.moe_intermediate <= 1024) && (K <= 8);
        if (can_w3c_t1) {
            kernels::launch_router_topk_sort_fast_t1(
                dY_in, lw.moe.w_gate, rt.scratch.logits, rt.scratch.raw_exp, rt.scratch.raw_w,
                rt.scratch.d_U_active, rt.scratch.active_exp, rt.scratch.tok_offsets,
                rt.scratch.tok_ids, rt.scratch.tok_weights, rt.scratch.tok_slot_map,
                1, H, s.n_experts, K, st_main, ema_ptr);
            if (!is_static_mlp) {
                if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                kernels::launch_moe_nvfp4_fused_t1_persist170(
                    dY_in,
                    lw.moe.wg_q4, lw.moe.wg_s1, lw.moe.wg_s2,
                    lw.moe.wu_q4, lw.moe.wu_s1, lw.moe.wu_s2,
                    lw.moe.wd_q4, lw.moe.wd_s1, lw.moe.wd_s2,
                    rt.scratch.active_exp, rt.scratch.tok_offsets, rt.scratch.tok_ids,
                    rt.scratch.tok_weights,
                    rt.scratch.moe_mid, dY,
                    K, H, s.moe_intermediate,
                    rt.scratch.moe_t1_sync, st_main, rt.scratch.d_U_active,
                    /*canonical_bf16_slots=*/true,
                    dY_sh, lw.shared_expert_gate, mlp_inj_ptr, dX, /*d_g_sh=*/nullptr);
            } else {
                kernels::launch_moe_nvfp4_fused_t1_persist170(
                    dY_in,
                    lw.moe.wg_q4, lw.moe.wg_s1, lw.moe.wg_s2,
                    lw.moe.wu_q4, lw.moe.wu_s1, lw.moe.wu_s2,
                    lw.moe.wd_q4, lw.moe.wd_s1, lw.moe.wd_s2,
                    rt.scratch.active_exp, rt.scratch.tok_offsets, rt.scratch.tok_ids,
                    rt.scratch.tok_weights,
                    rt.scratch.moe_mid, dY,
                    K, H, s.moe_intermediate,
                    rt.scratch.moe_t1_sync, st_main, rt.scratch.d_U_active,
                    /*canonical_bf16_slots=*/true);
                if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                kernels::bf16_gated_shared_add_kernel<<<1, 256, 0, st_main>>>(dY, dY_sh, dY_in, lw.shared_expert_gate, 1, H);
                kernels::launch_hc_static_writeback_bf16(dX, dY, lw.mlp_hc_static_inj, 1, H, st_main);
            }
            return;
        }

        // 2) T == 1 Wave 1 Fallback (when OPTC_USE_W3C_MOE_T1_PERSIST=0)
        if (use_w1_t1_moe && !is_static_mlp && !canonical_prefix_invariant && (T == 1) && !use_tc_prefill
            && (rt.decode_moe_mxf4_mode == 0) && ((s.moe_intermediate % 32) == 0) && (s.moe_intermediate <= 1024) && ((H % 8) == 0)) {
            const int U_grid = (K < s.n_experts) ? K : s.n_experts;
            kernels::launch_router_topk_sort_fast_t1(
                dY_in, lw.moe.w_gate, rt.scratch.logits, rt.scratch.raw_exp, rt.scratch.raw_w,
                rt.scratch.d_U_active, rt.scratch.active_exp, rt.scratch.tok_offsets,
                rt.scratch.tok_ids, rt.scratch.tok_weights, rt.scratch.tok_slot_map,
                1, H, s.n_experts, K, st_main, ema_ptr);
            kernels::launch_moe_nvfp4_gu_swiglu_t1_v3(
                dY_in,
                lw.moe.wg_q4, lw.moe.wg_s1, lw.moe.wg_s2,
                lw.moe.wu_q4, lw.moe.wu_s1, lw.moe.wu_s2,
                rt.scratch.active_exp, rt.scratch.tok_offsets, rt.scratch.tok_ids,
                rt.scratch.moe_mid, U_grid, H, s.moe_intermediate, st_main, rt.scratch.d_U_active);
            if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
            kernels::launch_moe_nvfp4_down_reduce_shared_hc_t1(
                rt.scratch.moe_mid,
                lw.moe.wd_q4, lw.moe.wd_s1, lw.moe.wd_s2,
                rt.scratch.active_exp, rt.scratch.tok_offsets, rt.scratch.tok_weights,
                dY_sh, dY_in, lw.shared_expert_gate, mlp_inj_ptr, dX,
                H, s.moe_intermediate, K, st_main, rt.scratch.d_U_active,
                /*d_g_sh=*/nullptr, /*canonical_bf16_slots=*/true);
            return;
        }

        // 2.5) T in [2..min(16, moe_bf16tc_max_t)] Wave B/G3 Blackwell Native BF16-TC MoE Decode (0-quant-loss, 3-kernel, fused Shared+HC!)
        const bool can_bf16tc_dec = use_moe_bf16tc_decode && !canonical_prefix_invariant && !use_tc_prefill
                                 && (ema_ptr == nullptr) && (rt.decode_moe_mxf4_mode == 0)
                                 && (T >= 2) && (T <= std::min(kernels::kMoeBf16TcMaxT, moe_bf16tc_max_t))
                                 && (K > 0) && (K <= 8)
                                 && (s.n_experts > 0) && (s.n_experts <= 256) && ((s.n_experts % 16) == 0)
                                 && ((H % 32) == 0) && ((s.moe_intermediate % 128) == 0)
                                 && rt.scratch.moe_bf16tc_ws.valid();
        if (can_bf16tc_dec) {
            kernels::launch_moe_bf16tc_router_worklist(
                dY_in, lw.moe.w_gate, lw.shared_expert_gate, rt.scratch.moe_bf16tc_ws,
                T, H, s.n_experts, K, st_main);
            kernels::launch_moe_bf16tc_gu_swiglu(
                dY_in,
                lw.moe.wg_q4, lw.moe.wg_s1, lw.moe.wg_s2,
                lw.moe.wu_q4, lw.moe.wu_s1, lw.moe.wu_s2,
                rt.scratch.moe_bf16tc_ws,
                T, K, H, s.moe_intermediate, s.n_experts, st_main);
            if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
            if (!is_static_mlp) {
                kernels::launch_moe_bf16tc_down_combine_hc(
                    lw.moe.wd_q4, lw.moe.wd_s1, lw.moe.wd_s2,
                    rt.scratch.moe_bf16tc_ws, dY_sh, mlp_inj_ptr, dX,
                    T, K, H, s.moe_intermediate, st_main, nullptr);
            } else {
                kernels::launch_moe_bf16tc_down_combine_hc(
                    lw.moe.wd_q4, lw.moe.wd_s1, lw.moe.wd_s2,
                    rt.scratch.moe_bf16tc_ws, dY_sh, nullptr, nullptr,
                    T, K, H, s.moe_intermediate, st_main, dY);
                kernels::launch_hc_static_writeback_bf16(dX, dY, lw.mlp_hc_static_inj, T, H, st_main);
            }
            return;
        }

        // 3) T in [w3c_moe_decode_tc_min_t..64] Wave 3C/5B5/6A Persistent MXF4-N16 Tensor Core Decode MoE (2-Term lossless default; 1-Term opt-in!)
        const int min_dec_t = (w3c_moe_decode_tc_min_t < 2) ? 2 : w3c_moe_decode_tc_min_t;
        const int max_dec_t = use_w6a_fast_t64 ? 64 : 32;
        const bool t64_router_ok = (T <= 32) || (s.n_experts > 0 && s.n_experts <= 256 && ((s.n_experts % 8) == 0) && K > 0 && K <= 8 && s.n_experts >= K);
        const bool can_w3c_dec = use_w3c_moe_decode_tc && !canonical_prefix_invariant && !use_tc_prefill
                              && (rt.decode_moe_mxf4_mode == 0) && (T >= min_dec_t) && (T <= max_dec_t) && t64_router_ok
                              && (rt.scratch.moe_dec_max_T >= T) && (rt.scratch.moe_mxf4_dec_ws.d_sync != nullptr)
                              && (rt.scratch.moe_mxf4_dec_ws.y_f32 != nullptr)
                              && ((H % 256) == 0) && ((s.moe_intermediate % 128) == 0);
        if (can_w3c_dec) {
            const int U_grid = (T * K < s.n_experts) ? (T * K) : s.n_experts;
            const bool want_w9b_moe = !canonical_prefix_invariant && kernels::optc_use_w9b_moe()
                                   && kernels::optc_use_w5b5_moe() && rt.scratch.moe_mxf4_dec_ws.has_splitm_tiles();
            const kernels::MoeSplitMTileTable splitm_tbl = rt.scratch.moe_mxf4_dec_ws.splitm_table();
            bool wrote_splitm = false;
            if (T > 32) {
                launch_router_topk_sort_t64(
                    dY_in, lw.moe.w_gate, rt.scratch.logits, rt.scratch.raw_exp, rt.scratch.raw_w,
                    rt.scratch.d_U_active, rt.scratch.active_exp, rt.scratch.tok_offsets,
                    rt.scratch.tok_ids, rt.scratch.tok_weights, rt.scratch.tok_slot_map,
                    T, H, s.n_experts, K, st_main, ema_ptr,
                    0, 0, false, nullptr, 0, -1, want_w9b_moe ? &splitm_tbl : nullptr, &wrote_splitm);
            } else if (T <= 16 || (use_w5d_fast_t32 && kernels::optc_use_w5b2_router() && T <= 32)) {
                kernels::launch_router_topk_sort(
                    dY_in, lw.moe.w_gate, rt.scratch.logits, rt.scratch.raw_exp, rt.scratch.raw_w,
                    rt.scratch.d_U_active, rt.scratch.active_exp, rt.scratch.tok_offsets,
                    rt.scratch.tok_ids, rt.scratch.tok_weights, rt.scratch.tok_slot_map,
                    T, H, s.n_experts, K, st_main, false, ema_ptr,
                    want_w9b_moe ? &splitm_tbl : nullptr, &wrote_splitm);
            } else {
                kernels::launch_router_topk_sort_tidar(
                    dY_in, lw.moe.w_gate, rt.scratch.logits, rt.scratch.raw_exp, rt.scratch.raw_w,
                    rt.scratch.d_U_active, rt.scratch.active_exp, rt.scratch.tok_offsets,
                    rt.scratch.tok_ids, rt.scratch.tok_weights, rt.scratch.tok_slot_map,
                    T, T, H, s.n_experts, K, st_main, ema_ptr);
            }
            const bool fuse_f32_wb    = !canonical_prefix_invariant && kernels::optc_use_w8a2_moe()
                                     && kernels::optc_use_w5b5_moe() && !is_static_mlp && (T >= 2);
            const bool use_splitm     = want_w9b_moe && wrote_splitm;
            const int  splitm_grid_y  = std::min(T * K, U_grid + std::max(0, (T * K - U_grid) / 16));
            const bool skip_zero_y    = want_w9b_moe && (li > 0) && !prev_moe_wb_deferred;
            const bool self_zero_y    = want_w9b_moe;
            if (use_w3c_moe_decode_1t || use_w5b_moe_1t_decode) {
                kernels::launch_moe_nvfp4_mxf4_n16_persist170<false>(
                    dY_in,
                    lw.moe.wg_q4, lw.moe.wg_s1, lw.moe.wg_s2,
                    lw.moe.wu_q4, lw.moe.wu_s1, lw.moe.wu_s2,
                    lw.moe.wd_q4, lw.moe.wd_s1, lw.moe.wd_s2,
                    rt.scratch.active_exp, rt.scratch.tok_offsets, rt.scratch.tok_ids,
                    rt.scratch.tok_weights,
                    rt.scratch.moe_mxf4_dec_ws, rt.scratch.moe_out_slots,
                    T, U_grid, H, s.moe_intermediate, st_main, rt.scratch.d_U_active, 0, fuse_f32_wb,
                    use_splitm, splitm_grid_y, skip_zero_y, self_zero_y);
            } else {
                kernels::launch_moe_nvfp4_mxf4_n16_persist170<true>(
                    dY_in,
                    lw.moe.wg_q4, lw.moe.wg_s1, lw.moe.wg_s2,
                    lw.moe.wu_q4, lw.moe.wu_s1, lw.moe.wu_s2,
                    lw.moe.wd_q4, lw.moe.wd_s1, lw.moe.wd_s2,
                    rt.scratch.active_exp, rt.scratch.tok_offsets, rt.scratch.tok_ids,
                    rt.scratch.tok_weights,
                    rt.scratch.moe_mxf4_dec_ws, rt.scratch.moe_out_slots,
                    T, U_grid, H, s.moe_intermediate, st_main, rt.scratch.d_U_active, 0, fuse_f32_wb,
                    use_splitm, splitm_grid_y, skip_zero_y, self_zero_y);
            }
            if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
            if (!is_static_mlp) {
                if (fuse_f32_wb) {
                    if (allow_defer_moe_wb && out_deferred_wb != nullptr) {
                        out_deferred_wb->moe_y_f32  = rt.scratch.moe_mxf4_dec_ws.y_f32;
                        out_deferred_wb->shared_out = dY_sh;
                        out_deferred_wb->mlp_x_in   = dY_in;
                        out_deferred_wb->w_sh_gate  = lw.shared_expert_gate;
                        out_deferred_wb->prev_inj   = mlp_inj_ptr;
                    } else if (self_zero_y) {
                        kernels::moe_f32_shared_hc_wb_kernel<true><<<dim3(T, 4), 128, 0, st_main>>>(
                            rt.scratch.moe_mxf4_dec_ws.y_f32, dY_sh, dY_in,
                            lw.shared_expert_gate, mlp_inj_ptr, dX, T, H);
                    } else {
                        kernels::moe_f32_shared_hc_wb_kernel<false><<<dim3(T, 4), 128, 0, st_main>>>(
                            rt.scratch.moe_mxf4_dec_ws.y_f32, dY_sh, dY_in,
                            lw.shared_expert_gate, mlp_inj_ptr, dX, T, H);
                    }
                } else {
                    kernels::moe_bf16_shared_hc_wb_kernel<<<T, 256, 0, st_main>>>(
                        rt.scratch.moe_out_slots, dY_sh, dY_in,
                        lw.shared_expert_gate, mlp_inj_ptr, dX, T, H);
                }
            } else {
                kernels::bf16_gated_shared_add_kernel<<<T, 256, 0, st_main>>>(
                    rt.scratch.moe_out_slots, dY_sh, dY_in, lw.shared_expert_gate, T, H);
                kernels::launch_hc_static_writeback_bf16(dX, rt.scratch.moe_out_slots, lw.mlp_hc_static_inj, T, H, st_main);
            }
            return;
        }

        // 4) T <= 32 Grouped Slots Fallback (canonical_prefix_invariant, OPTC_USE_W3C_MOE_DECODE_TC=0, or mini models)
        if (T <= 32) {
            run_moe_layer_to_slots_fast(lw.moe, dY_in, T, li, st_main, ema_ptr);
            if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
            if (!is_static_mlp) {
                const int red_chunks = (H >= 1024) ? 8 : 1;
                kernels::moe_reduce_shared_hc_wb_kernel<<<dim3(T, red_chunks), 128, 0, st_main>>>(
                    rt.scratch.moe_out_slots, rt.scratch.tok_slot_map, dY_sh, dY_in,
                    lw.shared_expert_gate, mlp_inj_ptr, dX, T, K, H);
            } else {
                kernels::moe_deterministic_reduce_vec_kernel<<<T, 256, 0, st_main>>>(
                    rt.scratch.moe_out_slots, rt.scratch.tok_slot_map, dY, T, K, H);
                kernels::bf16_gated_shared_add_kernel<<<T, 256, 0, st_main>>>(dY, dY_sh, dY_in, lw.shared_expert_gate, T, H);
                kernels::launch_hc_static_writeback_bf16(dX, dY, lw.mlp_hc_static_inj, T, H, st_main);
            }
            return;
        }

        // 5) Large-T TC Prefill (Wave 3C Router v2 + 1-Term BM=128 GU+SwiGLU + Coalesced Down!)
        if (!canonical_prefix_invariant && use_tc_prefill && rt.scratch.moe_tc_max_T >= T && T >= 64) {
            rt.prefill_moe_one_term      = (use_1term_moe_prefill && T >= 512 && !canonical_prefix_invariant);
            rt.use_w3c_router_prefill_v2 = (use_w3c_router_prefill_v2 && !canonical_prefix_invariant);
            rt.use_w3c_moe_prefill_bm128 = (use_w3c_moe_prefill_bm128 && !canonical_prefix_invariant);
            rt.run_moe_layer_tc_prefill_to_bf16(lw.moe, dY_in, T, li, st_main, ema_ptr);
            if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
            if (!is_static_mlp) {
                if (allow_defer_moe_wb && out_deferred_wb != nullptr) {
                    out_deferred_wb->moe_y_f32  = nullptr;
                    out_deferred_wb->moe_y_bf16 = rt.scratch.moe_out_slots;
                    out_deferred_wb->shared_out = dY_sh;
                    out_deferred_wb->mlp_x_in   = dY_in;
                    out_deferred_wb->w_sh_gate  = lw.shared_expert_gate;
                    out_deferred_wb->prev_inj   = mlp_inj_ptr;
                } else {
                    kernels::moe_bf16_shared_hc_wb_kernel<<<T, 256, 0, st_main>>>(
                        rt.scratch.moe_out_slots, dY_sh, dY_in,
                        lw.shared_expert_gate, mlp_inj_ptr, dX, T, H);
                }
            } else {
                kernels::bf16_gated_shared_add_kernel<<<T, 256, 0, st_main>>>(
                    rt.scratch.moe_out_slots, dY_sh, dY_in, lw.shared_expert_gate, T, H);
                kernels::launch_hc_static_writeback_bf16(dX, rt.scratch.moe_out_slots, lw.mlp_hc_static_inj, T, H, st_main);
            }
            return;
        }

        // 6) General Chunk-8 Fallback
        for (int off = 0; off < T; off += 8) {
            int c = std::min(8, T - off);
            kernels::RouterCausalEmaArgs chunk_ema{};
            const kernels::RouterCausalEmaArgs* c_ema_ptr = nullptr;
            if (ema_ptr != nullptr) {
                chunk_ema = *ema_ptr;
                if (!chunk_ema.update_state && chunk_ema.ema_spec_out != nullptr) {
                    if (off > 0) chunk_ema.ema_state = ema_ptr->ema_spec_out + static_cast<size_t>(off - 1) * s.n_experts;
                    chunk_ema.ema_spec_out = ema_ptr->ema_spec_out + static_cast<size_t>(off) * s.n_experts;
                }
                c_ema_ptr = &chunk_ema;
            }
            rt.run_moe_layer_gpu_routed(
                lw.moe,
                dY_in + static_cast<size_t>(off) * H,
                dY    + static_cast<size_t>(off) * H,
                c, li, st_main, c_ema_ptr);
        }
        if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
        kernels::bf16_gated_shared_add_kernel<<<T, 256, 0, st_main>>>(dY, dY_sh, dY_in, lw.shared_expert_gate, T, H);
        if (!is_static_mlp) {
            if (use_w4a_fused_dyn_hc && (has_nvfp4_dense || use_h64i8_fast_hc8) && !canonical_prefix_invariant && T <= 64 && ((H % 64) == 0)) {
                kernels::launch_hc_dyn_writeback_bf16_fast(dX, dY, mlp_inj_ptr, T, H, st_main);
            } else {
                kernels::launch_hc_writeback_bf16(dX, dY, mlp_inj_ptr, T, H, st_main);
            }
        } else {
            kernels::launch_hc_static_writeback_bf16(dX, dY, lw.mlp_hc_static_inj, T, H, st_main);
        }
    }

    void run_moe_layer_to_slots_fast(
        const Nvfp4ExpertBankView& moe, const __nv_bfloat16* X, int T, int li, cudaStream_t st,
        const kernels::RouterCausalEmaArgs* ema = nullptr
    ) {
        if (use_moe_persist170 && use_streamk_170sm && !canonical_prefix_invariant && rt.decode_moe_mxf4_mode == 0 && dMoEWorkCtr != nullptr) {
            const int K = rt.shape.layer_top_k[li];
            const int U_grid = (T * K < rt.shape.n_experts) ? (T * K) : rt.shape.n_experts;
            kernels::launch_router_topk_sort(
                X, moe.w_gate, rt.scratch.logits, rt.scratch.raw_exp, rt.scratch.raw_w,
                rt.scratch.d_U_active, rt.scratch.active_exp, rt.scratch.tok_offsets,
                rt.scratch.tok_ids, rt.scratch.tok_weights, rt.scratch.tok_slot_map,
                T, rt.shape.hidden_size, rt.shape.n_experts, K, st, false, ema);
            kernels::launch_moe_nvfp4_to_slots_persist170(
                X,
                moe.wg_q4, moe.wg_s1, moe.wg_s2,
                moe.wu_q4, moe.wu_s1, moe.wu_s2,
                moe.wd_q4, moe.wd_s1, moe.wd_s2,
                rt.scratch.active_exp, rt.scratch.tok_offsets, rt.scratch.tok_ids,
                rt.scratch.tok_weights, rt.scratch.moe_mid, rt.scratch.moe_out_slots,
                T, U_grid, rt.shape.hidden_size, rt.shape.moe_intermediate,
                dMoEWorkCtr, st, rt.scratch.d_U_active);
        } else {
            rt.run_moe_layer_to_slots(moe, X, T, li, st, canonical_prefix_invariant, ema);
        }
    }

    bool can_use_lmhead_tc(int T_lm, bool allow_small_t = false) const noexcept {
        const int min_t = allow_small_t ? 2 : std::max(2, lmhead_tc_min_t);
        const int max_t = use_w6a_fast_t64 ? 64 : 32;
        return use_w3e_lmhead_tc && !canonical_prefix_invariant
            && (T_lm >= min_t) && (T_lm <= max_t)
            && (lm_head.qlo != nullptr) && ((lm_head.H % 128) == 0);
    }

    void enqueue_lm_head_and_sample(
        const __nv_bfloat16* dY_lm,
        const int32_t* dPos_lm,
        int T_lm,
        bool use_dev_sampler,
        int apply_batch_pen,
        bool argmax_only = false,
        bool force_tc_lmhead = false,
        bool allow_fused_topk256 = false,
        bool extract_dist = false,
        int32_t* out_tok_override = nullptr
    ) {
        const bool use_lm_t1_v2 = use_w1_ple_lmhead && !canonical_prefix_invariant
                               && (T_lm == 1) && (lm_head.qlo != nullptr) && ((lm_head.H % 256) == 0);
        const bool use_lm_r2_s1 = use_lmhead_s1_r2_t16 && kernels::optc_use_lmhead_r2()
                               && !canonical_prefix_invariant
                               && (T_lm >= 6) && (T_lm <= 16)
                               && (lm_head.qlo != nullptr) && (lm_head.H >= 256) && ((lm_head.H % 256) == 0);
        const bool use_lm_tc = can_use_lmhead_tc(T_lm, force_tc_lmhead);
        const bool use_lm_fused_topk680 = !extract_dist && allow_fused_topk256 && use_lmhead_fused_topk680
                                       && use_lm_tc && (T_lm <= 16);
        const bool use_lm_fused_topk256 = !extract_dist && allow_fused_topk256 && !use_lm_fused_topk680 && use_lmhead_fused_topk256
                                       && use_lm_tc && (T_lm <= 16);
        int32_t* out_tok_dst = (out_tok_override != nullptr) ? out_tok_override : select_out_tokens(T_lm);

        if (use_dev_sampler && dSampleParams != nullptr) {
            if (use_lm_fused_topk680) {
                kernels::launch_lm_head_int6_g32_tc_batch_sample_topk680_dev(
                    dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc,
                    rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                    dPos_lm, out_tok_dst, T_lm, lm_head.V, lm_head.H,
                    dSampleParams, dTokenCounts, dTokIn, st_main);
                return;
            }
            if (use_lm_fused_topk256) {
                kernels::launch_lm_head_int6_g32_tc_batch_sample_topk256_dev(
                    dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc,
                    rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                    dPos_lm, out_tok_dst, T_lm, lm_head.V, lm_head.H,
                    dSampleParams, dTokenCounts, dTokIn, st_main);
                return;
            }
            if (use_lm_r2_s1) {
                kernels::launch_lm_head_int6_g32(
                    dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc, rt.scratch.logits,
                    T_lm, lm_head.V, lm_head.H, st_main);
            } else if (use_lm_tc) {
                kernels::launch_lm_head_int6_g32_tc_batch(
                    dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc, rt.scratch.logits,
                    T_lm, lm_head.V, lm_head.H, st_main);
            } else if (use_lm_t1_v2) {
                kernels::launch_lm_head_int6_g32_t1_v2(
                    dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc, rt.scratch.logits,
                    lm_head.V, lm_head.H, st_main);
            } else {
                kernels::launch_lm_head_int6_g32(
                    dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc, rt.scratch.logits,
                    T_lm, lm_head.V, lm_head.H, st_main);
            }
            if (extract_dist) {
                kernels::TargetTopKDist* dist_dst = (d_topk_dist_mapped != nullptr) ? d_topk_dist_mapped : d_topk_dist_fallback;
                kernels::launch_sample_top20_extract_dist_248k_dev(
                    rt.scratch.logits, rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                    dist_dst, T_lm, lm_head.V, dSampleParams, dTokenCounts, dTokIn, st_main);
            } else {
                kernels::launch_sample_top20_gumbel_248k_dev(
                    rt.scratch.logits, rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                    dPos_lm, out_tok_dst, T_lm, lm_head.V, dSampleParams, dTokenCounts, dTokIn, st_main);
            }
            return;
        }

        const bool use_stochastic = (sample_temperature > 0.0f && sample_top_k > 1 && dPos_lm != nullptr);
        const bool has_z5_samp_opts = (sample_min_p > 0.0f && sample_min_p < 1.0f)
                                   || (sample_repetition_penalty > 0.0f && sample_repetition_penalty != 1.0f)
                                   || (sample_top_k > kernels::kMaxGumbelTopK);
        if (use_stochastic && !argmax_only) {
            if (use_lm_fused_topk680 && !has_z5_samp_opts) {
                kernels::launch_lm_head_int6_g32_tc_batch_sample_topk680(
                    dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc,
                    rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                    dPos_lm, out_tok_dst, T_lm, lm_head.V, lm_head.H,
                    sample_top_k, sample_temperature, sample_top_p, sample_seed, st_main,
                    dTokenCounts, dTokIn, sample_presence_penalty, sample_frequency_penalty, apply_batch_pen);
                return;
            }
            if (use_lm_fused_topk256 && !has_z5_samp_opts) {
                kernels::launch_lm_head_int6_g32_tc_batch_sample_topk256(
                    dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc,
                    rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                    dPos_lm, out_tok_dst, T_lm, lm_head.V, lm_head.H,
                    sample_top_k, sample_temperature, sample_top_p, sample_seed, st_main,
                    dTokenCounts, dTokIn, sample_presence_penalty, sample_frequency_penalty, apply_batch_pen);
                return;
            }
            if (use_lm_r2_s1) {
                kernels::launch_lm_head_int6_g32(
                    dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc, rt.scratch.logits,
                    T_lm, lm_head.V, lm_head.H, st_main);
            } else if (use_lm_tc) {
                kernels::launch_lm_head_int6_g32_tc_batch(
                    dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc, rt.scratch.logits,
                    T_lm, lm_head.V, lm_head.H, st_main);
            } else if (use_lm_t1_v2) {
                kernels::launch_lm_head_int6_g32_t1_v2(
                    dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc, rt.scratch.logits,
                    lm_head.V, lm_head.H, st_main);
            } else {
                kernels::launch_lm_head_int6_g32(
                    dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc, rt.scratch.logits,
                    T_lm, lm_head.V, lm_head.H, st_main);
            }
            const float eff_rep_pen = (sample_repetition_penalty > 0.0f && sample_repetition_penalty != 1.0f)
                                    ? sample_repetition_penalty : 0.0f;
            if (sample_top_k > kernels::kMaxGumbelTopK) {
                const int eff_k64 = std::min(sample_top_k, kernels::kSamplerMaxTopK);
                kernels::launch_sample_radix_topk64(
                    rt.scratch.logits, rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                    dPos_lm, out_tok_dst, T_lm, lm_head.V, eff_k64, sample_temperature, sample_top_p, sample_min_p, sample_seed, st_main,
                    dTokenCounts, dTokIn, sample_presence_penalty, sample_frequency_penalty, apply_batch_pen, eff_rep_pen);
            } else {
                kernels::launch_sample_top20_gumbel_248k(
                    rt.scratch.logits, rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                    dPos_lm, out_tok_dst, T_lm, lm_head.V, sample_top_k, sample_temperature, sample_top_p, sample_seed, st_main,
                    dTokenCounts, dTokIn, sample_presence_penalty, sample_frequency_penalty, apply_batch_pen, sample_min_p, eff_rep_pen);
            }
        } else if (use_lm_r2_s1) {
            kernels::launch_lm_head_int6_g32(
                dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc, rt.scratch.logits,
                T_lm, lm_head.V, lm_head.H, st_main);
            kernels::launch_argmax_248k(
                rt.scratch.logits, rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                out_tok_dst, T_lm, lm_head.V, st_main);
        } else if (use_lm_tc) {
            kernels::launch_lm_head_int6_g32_tc_batch(
                dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc,
                argmax_only ? nullptr : rt.scratch.logits,
                T_lm, lm_head.V, lm_head.H, st_main,
                rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx, out_tok_dst);
        } else if (use_lm_t1_v2) {
            kernels::launch_lm_head_int6_g32_t1_v2(
                dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc, rt.scratch.logits,
                lm_head.V, lm_head.H, st_main,
                rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx, out_tok_dst);
        } else {
            kernels::launch_lm_head_int6_g32(
                dY_lm, lm_head.qlo, lm_head.qhi, lm_head.sc, rt.scratch.logits,
                T_lm, lm_head.V, lm_head.H, st_main);
            kernels::launch_argmax_248k(
                rt.scratch.logits, rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                out_tok_dst, T_lm, lm_head.V, st_main);
        }
    }

    void launch_ple_key_val_proj(int T_ple, cudaStream_t st, bool legacy_tiled_ge16 = true) {
        const int H = rt.shape.hidden_size;
        if (use_w5b_ple_tc && !canonical_prefix_invariant) {
            kernels::launch_ple_key_val_proj_tc(
                dPleIn, ple.key_proj, ple.val_proj, dPleKey, dPleVal,
                T_ple, 4 * H, H, ple.embed_dim, st);
        } else if (legacy_tiled_ge16 && T_ple >= 16) {
            kernels::launch_qsa_indexer_qk_proj_tiled(dPleIn, ple.key_proj, dPleKey, T_ple, 4 * H, ple.embed_dim, st);
            kernels::launch_qsa_indexer_qk_proj_tiled(dPleIn, ple.val_proj, dPleVal, T_ple, H, ple.embed_dim, st);
        } else {
            ple_bf16_proj_kernel<<<dim3((4 * H + 3) / 4, T_ple), 128, 0, st>>>(dPleIn, ple.key_proj, dPleKey, T_ple, 4 * H, ple.embed_dim);
            ple_bf16_proj_kernel<<<dim3((H + 3) / 4, T_ple), 128, 0, st>>>(dPleIn, ple.val_proj, dPleVal, T_ple, H, ple.embed_dim);
        }
    }

    // 100% CUDA-Graph-capturable forward pass body (exact official Qwen4-35B-A3B math + Zero-Replay read-only verify mode!)
    void enqueue_forward_body(
        int T,
        bool use_tc_prefill = false,
        bool spec_read_only = false,
        bool logits_last_only = false,
        bool use_dev_sampler = false,
        bool argmax_only = false,
        bool skip_head = false,
        bool extract_dist = false,
        int chain_slot = -1
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        , const QsaIdxCondHandleArray* idx_cond_handles = nullptr
        , std::vector<PendingQsaIdxIfCapture>* pending_idx_ifs = nullptr
#endif
    ) {
        const auto& s = rt.shape;
        const int H = s.hidden_size;
        const int C_k = s.gdn_k_heads * s.gdn_head_dim;
        const int C_v = s.gdn_v_heads * s.gdn_head_dim;
        const int C_qkv = 2 * C_k + C_v;
        // Wave 5D / 6A: High-occupancy T=17..64 fast decode/spec-verify path (zero dHcGate aliasing!)
        const bool fast_t32    = use_w5d_fast_t32 && !canonical_prefix_invariant && !use_tc_prefill && (T > 16) && (T <= 32);
        const bool fast_t64    = use_w6a_fast_t64 && !canonical_prefix_invariant && !use_tc_prefill && (T > 32) && (T <= 64);
        const bool fast_spec_t = fast_t32 || fast_t64;
        // 0-VRAM-cost stream-disjoint INT8 prefill activation scratch (carved from unused dHcGate on T>=32!)
        int8_t* pq8_main = (T >= 32 && !fast_spec_t) ? reinterpret_cast<int8_t*>(dHcGate) : nullptr;
        float*  psc_main = (T >= 32 && !fast_spec_t) ? reinterpret_cast<float*>(pq8_main + static_cast<size_t>(T) * 4 * H) : nullptr;
        int8_t* pq8_aux  = (T >= 32 && !fast_spec_t) ? (pq8_main + static_cast<size_t>(T) * 5 * H) : nullptr;
        float*  psc_aux  = (T >= 32 && !fast_spec_t) ? reinterpret_cast<float*>(pq8_aux + static_cast<size_t>(T) * H) : nullptr;
        const bool use_dual = !(single_stream_t1 && T == 1);
        cudaStream_t aux_st = use_dual ? st_aux : st_main;
        cudaStreamCaptureStatus body_cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(st_main, &body_cap_st);
        const bool body_capturing = (body_cap_st != cudaStreamCaptureStatusNone);
        const bool short_pf_y1 = use_short_prefill_y1 && !body_capturing && !spec_read_only && !canonical_prefix_invariant;
        if (!body_capturing) note_kv_high_water(cur_pos + T);
        uint32_t* hc_prefill_done = (use_w2_prefill && (use_tc_prefill || short_pf_y1) && T >= 32 && !canonical_prefix_invariant)
                                  ? dHcPrefillDone : nullptr;
        const bool use_cold_kv = (cold_kv_enabled && cold_kv != nullptr);
        if (use_cold_kv) {
            for (int t = 0; t < T; ++t) cold_kv->h_pos_io[t] = cur_pos + t;
        }

        // Wave Z3a + Z4a + Z4s (W-3) + Z5: Zero-copy mapped input gather inside captured spec-verify & decode graphs
        // (eliminates pre-launch H2D DMA switch; skipped in W-1 chain_slot>=0 and Z5 spec_while chain_slot==-2!)
        last_captured_mapped_in_bytes = 0;
        last_captured_l0_overlap_ple = false;
        if (chain_slot == -1 && use_z3_mapped_in && body_capturing && (spec_read_only || use_z4a_decode_mapped_in) && T <= 64 &&
            use_packed_h2d && !canonical_prefix_invariant && d_io_packed_mapped != nullptr && d_io_packed != nullptr) {
            const bool l0_overlap_ple = can_use_z4s_l0_overlap_ple(T, spec_read_only);
            size_t copy_end = io_off_pos + static_cast<size_t>(T) * sizeof(int32_t);
            if (!l0_overlap_ple && !use_ple_vram_cache_for(T) && host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
                copy_end = io_off_ple + static_cast<size_t>(T) * host_ple->token_bytes();
            }
            const size_t copy_bytes = copy_end - io_off_sp;
            if (copy_bytes > 0) {
                // Round up to 16B for uint4 copy when copying only sp+ple_target_seq+tok+pos (b_pos is 256B-aligned >= 64*4).
                const size_t aligned_bytes = (copy_bytes + 15u) & ~static_cast<size_t>(15u);
                const size_t max_safe = io_packed_total - io_off_sp;
                const size_t launch_bytes = (aligned_bytes <= max_safe) ? aligned_bytes : copy_bytes;
                launch_optc_copy_bytes_compute(
                    d_io_packed + io_off_sp, d_io_packed_mapped + io_off_sp, launch_bytes, st_main);
                last_captured_mapped_in_bytes = copy_bytes;
                last_captured_l0_overlap_ple = l0_overlap_ple;
            }
        }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        // Wave Z5 (VSM #7): Set QSA DSA short-ctx `cudaGraphCondTypeIf(pos + T > idx_budget)` handles once from dPosIds!
        if (body_capturing && idx_cond_handles != nullptr && idx_cond_handles->count > 0) {
            optc_set_qsa_idx_cond_handles_kernel<<<1, 32, 0, st_main>>>(
                dPosIds, T, s.idx_budget, *idx_cond_handles);
        }
#endif

        kernels::launch_embed_to_hc4(dTokIn, embed_tokens, dX, T, H, st_main);

        kernels::HcDeferredMoeWb pending_moe_wb{};
        bool prev_moe_wb_deferred = false;
        auto run_layer = [&](int li, int gi, int qi, int pass, bool capture_taps, int precompute_next_mixer_li = -1) {
            const auto& lw = layers[li];

            // 0) Exact Layer-1 PLE Injection (`Qwen4MoeTextPLELayer`, modeling_qwen4_moe.py lines 970-992!)
            //    When neither GPU embed_table nor HostPleStore is attached, PLE input is identically zero -> 0-bit no-op!
            if (pass == 0 && ple.enabled && li == s.ple_layer_idx &&
                (ple.embed_table != nullptr || (host_ple && host_ple->is_loaded() && (dPleRaw != nullptr || use_ple_vram_cache_for(T))))) {
                if (ple.embed_table != nullptr) {
                    int n_e = T * ple.embed_dim;
                    ple_embed_gather_kernel<<<(n_e + 255) / 256, 256, 0, st_main>>>(dTokIn, ple.embed_table, dPleIn, T, ple.embed_dim);
                } else {
                    const bool ple_async_used = pending_prefill_ple_upload_.active;
                    if (ple_async_used) {
                        finish_pending_prefill_ple_upload_for_layer1();
                    }
                    if (!ple_async_used && body_capturing && (chain_slot == -2) &&
                        ext_ple_ready_seq_mapped_ != nullptr && ext_ple_target_seq_ != nullptr && d_io_packed_mapped != nullptr) {
                        optc_ple_dequant_fp8_mapped_wait_batch_kernel<<<T, 256, 0, st_main>>>(
                            d_io_packed_mapped + io_off_ple,
                            ext_ple_ready_seq_mapped_,
                            ext_ple_target_seq_,
                            host_ple->params().weight_scale,
                            dPleIn,
                            z4s_ple_wait_max_cycles_);
                    } else if (!ple_async_used && body_capturing && (chain_slot >= 0) && d_chain_ctrl != nullptr && d_chain_io_mapped != nullptr) {
                        kernels::launch_ple_dequant_fp8_mapped_wait(
                            d_io_packed_mapped + io_off_ple,
                            &d_chain_io_mapped->ple_ready_seq,
                            &d_chain_ctrl->ple_target_seq[0],
                            host_ple->params().weight_scale,
                            dPleIn,
                            z4s_ple_wait_max_cycles_,
                            st_main);
                    } else if (!ple_async_used && body_capturing && last_captured_l0_overlap_ple) {
                        if (T == 1) {
                            kernels::launch_ple_dequant_fp8_mapped_wait(
                                d_io_packed_mapped + io_off_ple,
                                d_ple_ready_seq_mapped,
                                dPleTargetSeq,
                                host_ple->params().weight_scale,
                                dPleIn,
                                z4s_ple_wait_max_cycles_,
                                st_main);
                        } else {
                            optc_ple_dequant_fp8_mapped_wait_batch_kernel<<<T, 256, 0, st_main>>>(
                                d_io_packed_mapped + io_off_ple,
                                d_ple_ready_seq_mapped,
                                dPleTargetSeq,
                                host_ple->params().weight_scale,
                                dPleIn,
                                z4s_ple_wait_max_cycles_);
                        }
                    } else {
                        launch_host_ple_dequant_layer1(T);
                    }
                    if (ple_async_used) {
                        OPTC_CK(cudaEventRecord(ev_ple_consumed, st_main));
                        prefill_ple_consumed_pending = true;
                        prefill_ple_io_dirty_ = true;
                        maybe_launch_lookahead_prefill_ple_after_layer1();
                    }
                }
                launch_ple_key_val_proj(T, st_main, /*legacy_tiled_ge16=*/true);
                __nv_bfloat16* gvn_dst = spec_read_only ? dPleGVN_spec : dPleGVN;
                if (use_w1_ple_lmhead) {
                    kernels::launch_ple_norm_gate_norm(
                        dPleKey, dX, dPleVal, ple.norm_key, ple.norm_query, ple.norm_conv,
                        dPleGV, gvn_dst, T, H, st_main);
                } else {
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T, 4), 256, 0, st_main>>>(dPleKey, ple.norm_key, dPleKey, T, H);
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T, 4), 256, 0, st_main>>>(dX, ple.norm_query, dPleQ, T, H);
                    kernels::ple_gate_value_kernel<<<dim3(T, 4), 256, 0, st_main>>>(dPleKey, dPleQ, dPleVal, dPleGV, T, H);
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T, 4), 256, 0, st_main>>>(dPleGV, ple.norm_conv, gvn_dst, T, H);
                }
                if (spec_read_only) {
                    if (fast_t64 && T >= 32) {
                        kernels::ple_dilated_conv_add_prefill_kernel<<<dim3((4 * H + 255) / 256, (T + 31) / 32), 256, 0, st_main>>>(
                            dPleGV, gvn_dst, dPleConvState, ple.conv_w, dX, T, 4 * H, s.ple_conv_dilation);
                    } else {
                        kernels::ple_dilated_conv_add_kernel<false><<<(4 * H + 255) / 256, 256, 0, st_main>>>(
                            dPleGV, gvn_dst, dPleConvState, ple.conv_w, dX, T, 4 * H, s.ple_conv_dilation);
                    }
                } else if (T >= 32) {
                    kernels::launch_ple_dilated_conv_add_prefill(
                        dPleGV, gvn_dst, dPleConvState, ple.conv_w, dX, T, 4 * H, s.ple_conv_dilation, st_main);
                } else {
                    kernels::ple_dilated_conv_add_kernel<true><<<(4 * H + 255) / 256, 256, 0, st_main>>>(
                        dPleGV, gvn_dst, dPleConvState, ple.conv_w, dX, T, 4 * H, s.ple_conv_dilation);
                }
            }

            // 1) Attn HC Readout (Dynamic HC, Moonshot M1 Static-HC + inline EMIT_MXF4_1T, or legacy static fallback!)
            const bool attn_in_nvfp4 = (lw.type == LayerType::GDN) ? lw.gdn_qkvz.is_nvfp4() : lw.qsa_q_gate.is_nvfp4();
            const bool attn_in_fp8   = (lw.type == LayerType::GDN) ? lw.gdn_qkvz.is_fp8()   : lw.qsa_q_gate.is_fp8();
            const float* attn_inj_ptr = dInjZero;
            const bool attn_x_is_mxf4 = launch_hc_readout_step<false>(
                lw.attn_hc_gamma, lw.attn_hc_down, lw.attn_hc_up, lw.attn_hc_inj,
                lw.attn_hc_is_static, lw.attn_hc_static_gate, lw.attn_hc_gate_scalar,
                nullptr, nullptr, attn_in_nvfp4, T, hc_prefill_done, attn_inj_ptr, fast_spec_t, li,
                nullptr, 0, 0, pending_moe_wb.active() ? &pending_moe_wb : nullptr, attn_in_fp8);
            pending_moe_wb = {};

            // Rolling-KV v2 `attn_gr` tap capture: dY_in[T, H] already holds exact learned target 4-stream collapse of layer (li - 1)!
            // Layout in dTapBuf is [5, tap_T, H] (matching v1 dTapBuf indexing; CUDA-Graph safe via DeviceToDevice cudaMemcpyAsync).
            // Wave H #2b: When `tap_capture_tail_n > 0`, capture ONLY the final `k = min(T, min(tap_capture_tail_n, tap_buf_cap))` rows
            // so `tc_chunk=8192` never splits a base-model chunk for DMTP while keeping `dTapBuf <= 2048` rows!
            if (capture_taps && dTapBuf != nullptr && tap_mode_attn_gr) {
                int tap_T = 1;
                int tap_row0 = T - 1;
                if (tap_capture_all_prefill && tap_capture_tail_n > 0) {
                    tap_T = std::max(1, std::min(T, std::min(tap_capture_tail_n, tap_buf_cap)));
                    tap_row0 = T - tap_T;
                } else {
                    const bool tap_last_only = (!tap_capture_all_prefill && logits_last_only) || (T > tap_buf_cap);
                    tap_T = tap_last_only ? 1 : T;
                    tap_row0 = tap_last_only ? (T - 1) : 0;
                }
                const __nv_bfloat16* tap_src = dY_in + static_cast<size_t>(tap_row0) * H;
                const size_t tap_bytes = static_cast<size_t>(tap_T) * H * sizeof(__nv_bfloat16);
                for (int tp = 0; tp < 5; ++tp) {
                    if (tap_layers[tp] + 1 == li) {
                        OPTC_CK(cudaMemcpyAsync(
                            dTapBuf + static_cast<size_t>(tp) * tap_T * H,
                            tap_src, tap_bytes, cudaMemcpyDeviceToDevice, st_main));
                    }
                }
            }

            // 2) GDN or QSA attention block -> writes block output into dY
            if (lw.type == LayerType::GDN) {
                float* dec_dst  = spec_read_only ? (spec_gdn_dec_all  + static_cast<size_t>(gi) * spec_T_cap * s.gdn_v_heads) : dDec;
                float* beta_dst = spec_read_only ? (spec_gdn_beta_all + static_cast<size_t>(gi) * spec_T_cap * s.gdn_v_heads) : dBeta;
                const bool use_gdn_v2 = (!spec_read_only && !force_serial_gdn && gdn_tc_ws != nullptr && T <= gdn_tc_max_T
                                         && s.gdn_head_dim == 128
                                         && ((use_tc_prefill && T >= 128)
                                             || (short_pf_y1 && T >= 17 && gdn_tc_max_T >= 128 && gdn_tc_ws_max_T >= 128)));
                const bool attn_x_preq_fp8 = attn_in_fp8 && attn_x_is_mxf4;
                const bool attn_x_preq_nvfp4 = attn_in_nvfp4 && attn_x_is_mxf4;

                bool gdn_out_already_q8 = false;
                bool gdn_out_already_mxf4 = false;
                bool gdn_out_already_fp8 = false;
                bool gdn_out_unrot_bf16 = false;
                const bool gdn_out_fp8 = lw.gdn_out_proj.is_fp8();
                const bool emit_gdn_mxf4 = use_w5a_mxf4_epilogues && !canonical_prefix_invariant
                                        && lw.gdn_out_proj.is_nvfp4() && mxf4_dense_1t
                                        && (T > (mxf4_dense_decode_2t ? 64 : 32)) && ((lw.gdn_out_proj.K % 128) == 0)
                                        && (rt.scratch.mxf4_x_q4_main != nullptr)
                                        && (rt.scratch.mxf4_x_s1_main != nullptr);

                const bool emit_gdn_q8 = use_gdn_v2 && use_w2_prefill && !canonical_prefix_invariant
                                      && !lw.gdn_out_proj.is_int8() && !lw.gdn_out_proj.is_nvfp4() && !gdn_out_fp8
                                      && (pq8_main != nullptr) && (psc_main != nullptr)
                                      && (C_v <= 4 * H)
                                      && ((lw.gdn_out_proj.N % 128) == 0) && ((lw.gdn_out_proj.K % 128) == 0);
                const bool emit_gdn_fp8 = use_gdn_v2 && kernels::optc_gdn_prefill_direct_fp8() && !canonical_prefix_invariant
                                       && gdn_out_fp8 && !kernels::optc_fp8_prefill_bf16act()
                                       && (T >= 17)
                                       && ((lw.gdn_out_proj.N % 64) == 0) && ((lw.gdn_out_proj.K % 64) == 0)
                                       && (rt.scratch.fp8_x_main != nullptr) && (rt.scratch.fp8_xsc_main != nullptr);
                const int ws_cap = (gdn_tc_ws_max_T >= 128) ? gdn_tc_ws_max_T : gdn_tc_max_T;
                const int env_tsub = kernels::optc_gdn_prefill_tsub();
                const int t_sub = (env_tsub > 0) ? std::min(env_tsub, ws_cap) : std::min(T, ws_cap);
                const bool use_dv16 = kernels::optc_gdn_st2_dv16_2cta();
                const int n_qkv_heads = 2 * s.gdn_k_heads + s.gdn_v_heads;
                const float fp8_inv_max = 1.0f / kernels::optc_fp8_prefill_act_max();
                const bool use_sig = (s.output_gate == OutputGateType::SIGMOID);
                const int n_sub = (t_sub > 0) ? ((T + t_sub - 1) / t_sub) : 1;
                const bool use_gdn_overlap = use_gdn_v2
                                          && kernels::optc_gdn_s1s2_overlap_y4()
                                          && use_dual
                                          && (n_sub >= 2)
                                          && (gdn_tc_ws_slots >= 2)
                                          && (gdn_tc_ws_slot_bytes > 0)
                                          && (gdn_qkv_slot_elems >= static_cast<size_t>(t_sub) * C_qkv);

                auto enqueue_gdn_ab_and_qkvz = [&]() {
                    // Fork fused a/b GEMV+gate onto aux_st CONCURRENTLY with gdn_qkvz + conv1d!
                    if (use_dual) {
                        OPTC_CK(cudaEventRecord(ev_fork, st_main));
                        OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                    }
                    if (use_gdn_v2 && T >= 128 && (s.gdn_v_heads % 32 == 0) && (H % 64 == 0)) {
                        kernels::launch_gdn_ab_tc_prefill_v2(
                            dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                            dec_dst, beta_dst, T, s.gdn_v_heads, H, aux_st);
                    } else if (T >= 9 && ((fast_t32 && T == 32) || (fast_t64 && T <= 64) || (short_pf_y1 && T >= 17 && T < 128)) && kernels::optc_use_w5b4_gdn()) {
                        // Wave 5D / 6A / Y1c: Avoid 1-3 CTA T=17..127 prefill cliff on Hv=32 -> 160..1024-CTA W5B4 4-tok/CTA a/b gate!
                        kernels::gdn_ab_gemv_gate_w5b4_kernel<<<dim3(s.gdn_v_heads, (T + 3) / 4), 256, 0, aux_st>>>(
                            dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                            dec_dst, beta_dst, T, s.gdn_v_heads, H);
                    } else {
                        kernels::launch_gdn_ab_gemv_gate_fused(
                            dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                            dec_dst, beta_dst, T, s.gdn_v_heads, H, aux_st, canonical_prefix_invariant);
                    }
                    if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));
                    launch_dense_main_prerot(dAttnRot, lw.gdn_qkvz, dTmp, T, st_main, pq8_main, psc_main, attn_x_preq_fp8, dY_in, attn_x_preq_nvfp4);
                };

                if (use_gdn_v2) {
                    // Wave H (#4a/#4b/#4c): L2-Pinned Sub-Chunked GDN Core (`T_sub=1024/2048`, ~46 MiB << 96 MiB L2!)
                    auto launch_conv_sub = [&](int t_off_c, int len_c, __nv_bfloat16* dQ_c, __nv_bfloat16* dK_c, __nv_bfloat16* dV_c, cudaStream_t st_c) {
                        if (use_w3d_gdn_conv_v3 && T >= 512) {
                            kernels::launch_gdn_conv1d_silu_qkv_l2norm_v3(
                                dTmp, gdn_conv[gi], lw.gdn_conv_w, dQ_c, dK_c, dV_c,
                                t_off_c, len_c, s.gdn_k_heads, s.gdn_v_heads, st_c);
                        } else {
                            kernels::gdn_conv1d_silu_qkv_l2norm_v2_kernel<<<dim3((n_qkv_heads + 3) / 4, (len_c + 63) / 64), 128, 0, st_c>>>(
                                dTmp, gdn_conv[gi], lw.gdn_conv_w, dQ_c, dK_c, dV_c,
                                t_off_c, len_c, s.gdn_k_heads, s.gdn_v_heads);
                        }
                    };

                    auto launch_wy_phase = [&](int t_off_c, int len_c, int slot_c, int phase_c, cudaStream_t st_c) {
                        auto* qkv_base = dQsaBuf + static_cast<size_t>(slot_c) * gdn_qkv_slot_elems;
                        auto* dQ_sub = qkv_base;
                        auto* dK_sub = dQ_sub + static_cast<size_t>(len_c) * C_k;
                        auto* dV_sub = dK_sub + static_cast<size_t>(len_c) * C_k;
                        void* ws_sub = static_cast<uint8_t*>(gdn_tc_ws) + static_cast<size_t>(slot_c) * gdn_tc_ws_slot_bytes;
                        __nv_bfloat16* st_upd = (t_off_c + len_c == T) ? gdn_conv[gi] : nullptr;
                        __nv_bfloat16* y_rot_sub = (emit_gdn_q8 || emit_gdn_mxf4 || emit_gdn_fp8)
                            ? nullptr : (dAttnRot + static_cast<size_t>(t_off_c) * C_v);
                        int8_t*   y_q8_sub   = emit_gdn_q8   ? (pq8_main + static_cast<size_t>(t_off_c) * C_v) : nullptr;
                        float*    y_sc_sub   = emit_gdn_q8   ? (psc_main + static_cast<size_t>(t_off_c)) : nullptr;
                        uint32_t* y_mxf4_q4  = emit_gdn_mxf4 ? (rt.scratch.mxf4_x_q4_main + static_cast<size_t>(t_off_c) * (C_v >> 3)) : nullptr;
                        uint8_t*  y_mxf4_s1  = emit_gdn_mxf4 ? (rt.scratch.mxf4_x_s1_main + static_cast<size_t>(t_off_c) * (C_v >> 4)) : nullptr;
                        uint8_t*  y_fp8_sub  = emit_gdn_fp8  ? (rt.scratch.fp8_x_main + static_cast<size_t>(t_off_c) * C_v) : nullptr;
                        float*    y_fp8s_sub = emit_gdn_fp8  ? (rt.scratch.fp8_xsc_main + static_cast<size_t>(t_off_c)) : nullptr;

                        if (use_dv16) {
                            kernels::launch_gdn_wy_ck64_v2_norm_gate_h64<16>(
                                gdn_S[gi], ws_sub, dTmp, st_upd, dQ_sub, dK_sub, dV_sub,
                                dec_dst + static_cast<size_t>(t_off_c) * s.gdn_v_heads,
                                beta_dst + static_cast<size_t>(t_off_c) * s.gdn_v_heads,
                                lw.gdn_norm_w, dTmp2, y_rot_sub,
                                len_c, s.gdn_k_heads, s.gdn_v_heads, use_sig, st_c,
                                y_q8_sub, y_sc_sub, y_mxf4_q4, y_mxf4_s1, y_fp8_sub, y_fp8s_sub, fp8_inv_max,
                                t_off_c, T, -1, -1, -1, -1, -1, phase_c);
                        } else {
                            kernels::launch_gdn_wy_ck64_v2_norm_gate_h64<32>(
                                gdn_S[gi], ws_sub, dTmp, st_upd, dQ_sub, dK_sub, dV_sub,
                                dec_dst + static_cast<size_t>(t_off_c) * s.gdn_v_heads,
                                beta_dst + static_cast<size_t>(t_off_c) * s.gdn_v_heads,
                                lw.gdn_norm_w, dTmp2, y_rot_sub,
                                len_c, s.gdn_k_heads, s.gdn_v_heads, use_sig, st_c,
                                y_q8_sub, y_sc_sub, y_mxf4_q4, y_mxf4_s1, y_fp8_sub, y_fp8s_sub, fp8_inv_max,
                                t_off_c, T, -1, -1, -1, -1, -1, phase_c);
                        }
                    };

                    auto enqueue_gdn_overlap_body = [&]() {
                        // Wave Y4a: Double-buffered software pipeline — conv1d(s+1) + Stage 1(s+1) on st_aux
                        // overlap with Stage 2(s) + norm_gate(s) on st_main (100% CUDA-Graph safe, bit-exact).
                        const int len0 = std::min(t_sub, T);
                        auto* q0 = dQsaBuf;
                        auto* k0 = q0 + static_cast<size_t>(len0) * C_k;
                        auto* v0 = k0 + static_cast<size_t>(len0) * C_k;
                        launch_conv_sub(0, len0, q0, k0, v0, st_main);
                        OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                        launch_wy_phase(0, len0, 0, /*phase=S1*/1, st_main);
                        // Signal dTmp ready & S1(0) complete so st_aux can start conv1d(1) + S1(1) into slot 1.
                        OPTC_CK(cudaEventRecord(ev_gdn_slot_free[1], st_main));

                        for (int sc = 0; sc < n_sub; ++sc) {
                            const int slot = sc & 1;
                            const int t_off = sc * t_sub;
                            const int len_sub = std::min(t_sub, T - t_off);

                            if (sc > 0) {
                                OPTC_CK(cudaStreamWaitEvent(st_main, ev_gdn_s1_done[slot], 0));
                            }
                            // Enqueue critical-path Stage 2(sc) on st_main FIRST so it claims SMs ahead of st_aux!
                            launch_wy_phase(t_off, len_sub, slot, /*phase=S2*/2, st_main);
                            if (sc + 2 < n_sub) {
                                // Q/K/V[slot] & ws[slot] are dead once Stage 2(sc) finishes (norm_gate only reads dTmp2/dTmp).
                                OPTC_CK(cudaEventRecord(ev_gdn_slot_free[slot], st_main));
                            }

                            if (sc + 1 < n_sub) {
                                const int next_slot = (sc + 1) & 1;
                                const int next_off  = (sc + 1) * t_sub;
                                const int next_len  = std::min(t_sub, T - next_off);
                                auto* qn = dQsaBuf + static_cast<size_t>(next_slot) * gdn_qkv_slot_elems;
                                auto* kn = qn + static_cast<size_t>(next_len) * C_k;
                                auto* vn = kn + static_cast<size_t>(next_len) * C_k;
                                OPTC_CK(cudaStreamWaitEvent(st_aux, ev_gdn_slot_free[next_slot], 0));
                                launch_conv_sub(next_off, next_len, qn, kn, vn, st_aux);
                                launch_wy_phase(next_off, next_len, next_slot, /*phase=S1*/1, st_aux);
                                OPTC_CK(cudaEventRecord(ev_gdn_s1_done[next_slot], st_aux));
                            }

                            launch_wy_phase(t_off, len_sub, slot, /*phase=NG*/3, st_main);
                        }
                    };

                    auto enqueue_gdn_ng_overlap_body = [&]() {
                        // Wave Z4s W-2v2: Stage 2(sc) runs 100% SOLO on st_main (zero 68KB Stage1 || 42.75KB Stage2 SMEM clash!),
                        // then ev_gdn_slot_free[next_slot] fires IMMEDIATELY after Stage 2(sc) so st_aux overlaps
                        // conv1d(sc+1) + Stage 1(sc+1) concurrently ONLY with st_main's lightweight norm_gate(sc)!
                        const int len0 = std::min(t_sub, T);
                        auto* q0 = dQsaBuf;
                        auto* k0 = q0 + static_cast<size_t>(len0) * C_k;
                        auto* v0 = k0 + static_cast<size_t>(len0) * C_k;
                        launch_conv_sub(0, len0, q0, k0, v0, st_main);
                        OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                        launch_wy_phase(0, len0, 0, /*phase=S1*/1, st_main);

                        for (int sc = 0; sc < n_sub; ++sc) {
                            const int slot = sc & 1;
                            const int t_off = sc * t_sub;
                            const int len_sub = std::min(t_sub, T - t_off);

                            if (sc > 0) {
                                OPTC_CK(cudaStreamWaitEvent(st_main, ev_gdn_s1_done[slot], 0));
                            }
                            // Stage 2(sc) runs SOLO on st_main (100% SM/L2 ownership, 0 clash with Stage 1!)
                            launch_wy_phase(t_off, len_sub, slot, /*phase=S2*/2, st_main);

                            if (sc + 1 < n_sub) {
                                const int next_slot = (sc + 1) & 1;
                                const int next_off  = (sc + 1) * t_sub;
                                const int next_len  = std::min(t_sub, T - next_off);
                                auto* qn = dQsaBuf + static_cast<size_t>(next_slot) * gdn_qkv_slot_elems;
                                auto* kn = qn + static_cast<size_t>(next_len) * C_k;
                                auto* vn = kn + static_cast<size_t>(next_len) * C_k;
                                // Signal AFTER Stage 2(sc) completes -> st_aux overlaps ONLY with norm_gate(sc)!
                                OPTC_CK(cudaEventRecord(ev_gdn_slot_free[next_slot], st_main));
                                OPTC_CK(cudaStreamWaitEvent(st_aux, ev_gdn_slot_free[next_slot], 0));
                                launch_conv_sub(next_off, next_len, qn, kn, vn, st_aux);
                                launch_wy_phase(next_off, next_len, next_slot, /*phase=S1*/1, st_aux);
                                OPTC_CK(cudaEventRecord(ev_gdn_s1_done[next_slot], st_aux));
                            }

                            launch_wy_phase(t_off, len_sub, slot, /*phase=NG*/3, st_main);
                        }
                    };

                    auto enqueue_gdn_serial_body = [&]() {
                        for (int t_off = 0; t_off < T; t_off += t_sub) {
                            const int len_sub = std::min(t_sub, T - t_off);
                            auto* dQ_sub = dQsaBuf;
                            auto* dK_sub = dQ_sub + static_cast<size_t>(len_sub) * C_k;
                            auto* dV_sub = dK_sub + static_cast<size_t>(len_sub) * C_k;

                            launch_conv_sub(t_off, len_sub, dQ_sub, dK_sub, dV_sub, st_main);

                            // Join fused a/b gate from st_aux right before sub-chunk 0's Stage 1 (overlaps a/b with qkvz + conv1d[0]!)
                            if (t_off == 0 && use_dual) {
                                OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                            }

                            launch_wy_phase(t_off, len_sub, 0, /*phase=ALL*/0, st_main);
                        }
                    };

                    // Wave Z4s (W-2v2) + Z3b: Capture ONLY full `T == gdn_tc_max_T` (e.g. 8192) chunks so remainder chunks never pay capture tax!
                    // W-2v2 (`OPTC_GDN_PREFILL_GRAPH_Z4S`, opt-in default OFF for final 88.8K A/B) captures `enqueue_gdn_ng_overlap_body`
                    // (Stage2 solo on st_main, conv1d+Stage1 overlapped ONLY with norm_gate on st_aux).
                    const bool can_gdn_graph_z3  = use_gdn_prefill_graph_z3 && !body_capturing && use_gdn_overlap
                                                && !canonical_prefix_invariant && (T >= 2048) && (T <= 65535) && (t_sub <= 16383)
                                                && (gi < 64) && (T == gdn_tc_max_T);
                    const bool can_gdn_graph_z4s = use_gdn_prefill_graph_z4s && !can_gdn_graph_z3 && !body_capturing
                                                && !canonical_prefix_invariant && (T >= 2048) && (T <= 65535) && (t_sub <= 16383)
                                                && (gi < 64) && (T == gdn_tc_max_T);
                    const bool z4s_use_ng_overlap = can_gdn_graph_z4s && use_gdn_overlap;
                    if (can_gdn_graph_z3 || can_gdn_graph_z4s) {
                        const uint64_t gflags = (use_dv16 ? 1ULL : 0ULL)
                                              | ((use_w3d_gdn_conv_v3 ? 1ULL : 0ULL) << 1)
                                              | ((emit_gdn_q8 ? 1ULL : 0ULL) << 2)
                                              | ((emit_gdn_mxf4 ? 1ULL : 0ULL) << 3)
                                              | ((emit_gdn_fp8 ? 1ULL : 0ULL) << 4)
                                              | ((attn_x_preq_fp8 ? 1ULL : 0ULL) << 5)
                                              | ((attn_x_preq_nvfp4 ? 1ULL : 0ULL) << 6)
                                              | ((gdn_out_fp8 ? 1ULL : 0ULL) << 7)
                                              | ((use_sig ? 1ULL : 0ULL) << 8)
                                              | ((use_w2_prefill ? 1ULL : 0ULL) << 9)
                                              | ((mxf4_dense_1t ? 1ULL : 0ULL) << 10)
                                              | ((mxf4_dense_decode_2t ? 1ULL : 0ULL) << 11)
                                              | ((can_gdn_graph_z3 ? 1ULL : 0ULL) << 12)
                                              | ((z4s_use_ng_overlap ? 1ULL : 0ULL) << 13);
                        const uint64_t gkey = (static_cast<uint64_t>(gi & 63))
                                            | (static_cast<uint64_t>(T & 0xFFFF) << 6)
                                            | (static_cast<uint64_t>(t_sub & 0x3FFF) << 22)
                                            | (gflags << 36);
                        auto git = gdn_prefill_graphs.find(gkey);
                        if (git == gdn_prefill_graphs.end()) {
                            cudaGraph_t g = nullptr;
                            cudaGraphExec_t exec = nullptr;
                            OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeThreadLocal));
                            enqueue_gdn_ab_and_qkvz();
                            if (can_gdn_graph_z3) {
                                enqueue_gdn_overlap_body();
                            } else if (z4s_use_ng_overlap) {
                                enqueue_gdn_ng_overlap_body();
                            } else {
                                enqueue_gdn_serial_body();
                            }
                            OPTC_CK(cudaStreamEndCapture(st_main, &g));
                            OPTC_CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
                            OPTC_CK(cudaGraphDestroy(g));
                            git = gdn_prefill_graphs.emplace(gkey, exec).first;
                        }
                        OPTC_CK(cudaGraphLaunch(git->second, st_main));
                    } else if (use_gdn_overlap) {
                        enqueue_gdn_ab_and_qkvz();
                        enqueue_gdn_overlap_body();
                    } else {
                        enqueue_gdn_ab_and_qkvz();
                        enqueue_gdn_serial_body();
                    }
                    gdn_out_already_q8   = emit_gdn_q8;
                    gdn_out_already_mxf4 = emit_gdn_mxf4;
                    gdn_out_already_fp8  = emit_gdn_fp8;
                    if (emit_gdn_fp8) gdn_out_unrot_bf16 = true;
                } else {
                    enqueue_gdn_ab_and_qkvz();
                    auto* dZ = dQsaBuf;
                    auto* dQ = dZ + static_cast<size_t>(T) * C_v;
                    auto* dK = spec_read_only ? (spec_gdn_K_all + static_cast<size_t>(gi) * spec_T_cap * C_k) : (dQ + static_cast<size_t>(T) * C_k);
                    auto* dV = spec_read_only ? (spec_gdn_V_all + static_cast<size_t>(gi) * spec_T_cap * C_v) : (dQ + static_cast<size_t>(T) * 2 * C_k);
                    // Fused split+conv1d+SiLU+Q/K L2-norm directly from dTmp -> Q/K/V/Z (ZERO dConvOut!)
                    if (spec_read_only) {
                        auto* conv_in_dst = spec_gdn_conv_in_all + static_cast<size_t>(gi) * spec_T_cap * C_qkv;
                        kernels::launch_gdn_split_conv1d_silu_l2norm_decode<false>(
                            dTmp, gdn_conv[gi], lw.gdn_conv_w, dQ, dK, dV, dZ, T, s.gdn_k_heads, s.gdn_v_heads, conv_in_dst, st_main);
                    } else if (T >= 32) {
                        // Wave B3: Fused Split + Conv1d + SiLU + Q/K L2-Norm (0 dConvOut DRAM traffic!)
                        kernels::launch_gdn_conv1d_silu_qkv_l2norm_prefill(
                            dTmp, gdn_conv[gi], lw.gdn_conv_w, dQ, dK, dV, dZ, T, s.gdn_k_heads, s.gdn_v_heads, st_main);
                    } else {
                        // Wave X1: Multi-CTA 170-SM vectorized Fused Split + Conv1d + SiLU + Q/K L2-Norm for T=1..31
                        kernels::launch_gdn_split_conv1d_silu_l2norm_decode<true>(
                            dTmp, gdn_conv[gi], lw.gdn_conv_w, dQ, dK, dV, dZ, T, s.gdn_k_heads, s.gdn_v_heads, nullptr, st_main);
                    }

                    // Join fused a/b gate from st_aux right before GDN step!
                    if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));

                    if (!spec_read_only && !force_serial_gdn && (use_tc_prefill || (short_pf_y1 && T >= 17)) && gdn_tc_ws != nullptr && T <= gdn_tc_max_T) {
                        float* y_raw = reinterpret_cast<float*>(dTmp2);
                        kernels::launch_gdn_tc_prefill_ck16(
                            gdn_S[gi], gdn_tc_ws, dQ, dK, dV, dec_dst, beta_dst,
                            y_raw, T, s.gdn_k_heads, s.gdn_v_heads, st_main);
                        if (emit_gdn_mxf4) {
                            kernels::launch_gdn_norm_gate_mxf4_1t<true>(
                                y_raw, dZ, lw.gdn_norm_w,
                                rt.scratch.mxf4_x_q4_main, rt.scratch.mxf4_x_s1_main,
                                T, s.gdn_v_heads, s.output_gate == OutputGateType::SIGMOID, st_main);
                            gdn_out_already_mxf4 = true;
                        } else if (s.output_gate == OutputGateType::SIGMOID) {
                            kernels::gdn_wy_norm_gate_h64_kernel<true><<<dim3(T, s.gdn_v_heads), 128, 0, st_main>>>(
                                y_raw, dZ, lw.gdn_norm_w, dAttnRot, T, s.gdn_v_heads);
                        } else {
                            kernels::gdn_wy_norm_gate_h64_kernel<false><<<dim3(T, s.gdn_v_heads), 128, 0, st_main>>>(
                                y_raw, dZ, lw.gdn_norm_w, dAttnRot, T, s.gdn_v_heads);
                        }
                    } else if (fixed_origin_gdn && !force_serial_gdn && fo_gdn_K_all != nullptr && T <= 16) {
                        // Canonical Reference Ruler: Fixed-Origin No-Straddle CK=16 WY-GDN (0-bit exact across ALL phases 0..15!)
                        kernels::launch_gdn_wy_fixed_origin_ck16_h64(
                            gdn_S[gi], dQ, dK, dV, dZ, dec_dst, beta_dst,
                            fo_gdn_K_all    + static_cast<size_t>(gi) * 16 * C_k,
                            fo_gdn_V_all    + static_cast<size_t>(gi) * 16 * C_v,
                            fo_gdn_dec_all  + static_cast<size_t>(gi) * 16 * s.gdn_v_heads,
                            fo_gdn_beta_all + static_cast<size_t>(gi) * 16 * s.gdn_v_heads,
                            dPosIds, lw.gdn_norm_w, reinterpret_cast<float*>(dTmp2), dAttnRot,
                            T, s.gdn_k_heads, s.gdn_v_heads, st_main, s.output_gate == OutputGateType::SIGMOID);
                    } else if (!force_serial_gdn && spec_read_only && T >= (canonical_prefix_invariant ? 1 : 2)
                               && (T <= 16
                                   || (use_w5d_fast_t32 && T <= 32 && dGdnSpecSMid != nullptr)
                                   || (use_w6a_fast_t64 && T <= 64 && dGdnSpecSMid != nullptr && dGdnSpecSMid2 != nullptr))) {
                        const bool use_sig = (s.output_gate == OutputGateType::SIGMOID);
                        if (T <= 16) {
                            // Strike 3 + W5B4: 256-CTA CK=16 Chunked-WY Read-Only Speculative GDN
                            kernels::launch_gdn_wy_spec_ck16_ro_h64(
                                gdn_S[gi], dQ, dK, dV, dZ, dec_dst, beta_dst, lw.gdn_norm_w,
                                reinterpret_cast<float*>(dTmp2), dAttnRot,
                                T, s.gdn_k_heads, s.gdn_v_heads, st_main, use_sig, nullptr, false, /*do_wht64=*/!gdn_out_fp8);
                            gdn_out_unrot_bf16 = gdn_out_fp8;
                        } else {
                            // Wave 5D / 6A: Exact multi-chunk (2..4 x 16) CK=16 WY-GDN for T=17..64 using L2-hot ping-pong
                            // dGdnSpecSMid / dGdnSpecSMid2 (4.0 MiB total shared across all 30 GDN layers, 0 state mutation!)
                            for (int off = 0; off < T; off += 16) {
                                const int tc        = std::min(16, T - off);
                                const int chunk_idx = off >> 4;
                                const bool is_last  = (off + tc >= T);
                                const float* s_in   = (chunk_idx == 0) ? gdn_S[gi]
                                                    : ((chunk_idx & 1) ? dGdnSpecSMid : dGdnSpecSMid2);
                                float* s_out        = is_last ? nullptr
                                                    : ((chunk_idx & 1) ? dGdnSpecSMid2 : dGdnSpecSMid);
                                const bool read_rw  = (chunk_idx > 0);
                                kernels::launch_gdn_wy_spec_ck16_ro_h64(
                                    s_in,
                                    dQ + static_cast<size_t>(off) * C_k,
                                    dK + static_cast<size_t>(off) * C_k,
                                    dV + static_cast<size_t>(off) * C_v,
                                    dZ + static_cast<size_t>(off) * C_v,
                                    dec_dst  + static_cast<size_t>(off) * s.gdn_v_heads,
                                    beta_dst + static_cast<size_t>(off) * s.gdn_v_heads,
                                    lw.gdn_norm_w,
                                    reinterpret_cast<float*>(dTmp2),
                                    dAttnRot + static_cast<size_t>(off) * C_v,
                                    tc, s.gdn_k_heads, s.gdn_v_heads, st_main, use_sig, s_out, read_rw, /*do_wht64=*/!gdn_out_fp8);
                            }
                            gdn_out_unrot_bf16 = gdn_out_fp8;
                        }
                    } else if (use_w2_t1_gdn && T == 1 && !canonical_prefix_invariant && !force_serial_gdn && dGdnVblkDone != nullptr && s.gdn_head_dim == 128) {
                        // Wave 2B: 1-launch 128-CTA T=1 GDN turnstile (eliminates 30-CTA under-occupancy!)
                        const bool t1_skip_wht = gdn_out_fp8 && kernels::optc_use_w5b4_gdn();
                        kernels::launch_fused_gdn_step_norm_h64_128cta(
                            gdn_S[gi], dQ, dK, dV, dZ, dec_dst, beta_dst, lw.gdn_norm_w,
                            reinterpret_cast<float*>(dTmp2), dGdnVblkDone, dAttnRot,
                            T, s.gdn_k_heads, s.gdn_v_heads, st_main,
                            s.output_gate == OutputGateType::SIGMOID, !spec_read_only, /*do_wht64=*/!t1_skip_wht);
                        gdn_out_unrot_bf16 = t1_skip_wht;
                    } else if (gdn_out_fp8) {
                        kernels::launch_fused_gdn_step_norm(
                            gdn_S[gi], dQ, dK, dV, dZ, dec_dst, beta_dst, lw.gdn_norm_w, dAttnRot,
                            T, s.gdn_k_heads, s.gdn_v_heads, st_main, s.output_gate == OutputGateType::SIGMOID, !spec_read_only);
                        gdn_out_unrot_bf16 = true;
                    } else {
                        kernels::launch_fused_gdn_step_norm_h64(
                            gdn_S[gi], dQ, dK, dV, dZ, dec_dst, beta_dst, lw.gdn_norm_w, dAttnRot,
                            T, s.gdn_k_heads, s.gdn_v_heads, st_main, s.output_gate == OutputGateType::SIGMOID, !spec_read_only);
                    }
                }
                if ((lw.gdn_out_proj.is_nvfp4() && !gdn_out_already_mxf4) || (gdn_out_fp8 && !gdn_out_unrot_bf16)) {
                    const int n_el = T * C_v;
                    fp16_wht64_inv_to_bf16_kernel<<<((n_el >> 6) + 3) / 4, 128, 0, st_main>>>(dAttnRot, n_el);
                }
                launch_dense_main_prerot(dAttnRot, lw.gdn_out_proj, dY, T, st_main, pq8_main, psc_main, gdn_out_already_q8 || gdn_out_already_fp8, dAttnRot, gdn_out_already_mxf4);
            } else {
                const int C_q = s.qsa_q_heads * s.qsa_head_dim;
                const int32_t* sparse_ptr = nullptr;
                const int eff_idx_budget = (use_tc_prefill && T >= 512 && !canonical_prefix_invariant
                                            && prefill_idx_budget > 0 && prefill_idx_budget < s.idx_budget)
                    ? prefill_idx_budget : s.idx_budget;
                int B_budget = eff_idx_budget / 4;
                // Overlap entire QSA Indexer branch onto st_aux CONCURRENTLY with QKV dense + RoPE/scatter!
                // When dense causal prefill fits inside eff_idx_budget (<= 1024/2048 tokens), still populate K_i8/sc cache
                // for future decode steps, but skip redundant scoring/topk and run FlashAttention-2 TC directly!
                const bool dense_causal_prefill = ((use_tc_prefill || short_pf_y1) && T >= 32 && (cur_pos + T) <= eff_idx_budget);
                const bool mixed_causal_prefill = (use_w2_prefill && use_tc_prefill && !canonical_prefix_invariant
                                                   && !use_cold_kv && (!qsa_KV_k8v8.empty() || !qsa_KV_k4v4.empty())
                                                   && T >= 32 && cur_pos < eff_idx_budget && (cur_pos + T) > eff_idx_budget);
                const int t_idx_start = mixed_causal_prefill ? (eff_idx_budget - cur_pos) : 0;
                int qsa_shared_idx_group = 1;
                if (lw.qsa_idx_qk != nullptr) {
                    if (use_dual) {
                        OPTC_CK(cudaEventRecord(ev_fork, st_main));
                        OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                    }
                    const int N_qk = (s.idx_n_heads + 1) * s.idx_head_dim;
                    bool idx_qk_done = false;
                    if (use_w5b_qsa_idx_tc && !canonical_prefix_invariant) {
                        if (T <= 32) {
                            idx_qk_done = kernels::launch_qsa_indexer_qk_proj_tc(
                                dY_in, lw.qsa_idx_qk, dIdxQK, nullptr, 0, T, s.idx_n_heads, s.idx_head_dim, H, aux_st);
                        } else if (fast_t64 && T <= 64 && (H % 128 == 0) && (N_qk % 8 == 0)) {
                            idx_qk_done = true;
                            for (int off = 0; off < T; off += 32) {
                                const int cnt = std::min(32, T - off);
                                if (!kernels::launch_qsa_indexer_qk_proj_tc(
                                        dY_in + static_cast<size_t>(off) * H, lw.qsa_idx_qk,
                                        dIdxQK + static_cast<size_t>(off) * N_qk,
                                        nullptr, 0, cnt, s.idx_n_heads, s.idx_head_dim, H, aux_st)) {
                                    idx_qk_done = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (!idx_qk_done) {
                        kernels::launch_qsa_indexer_qk_proj_tiled(dY_in, lw.qsa_idx_qk, dIdxQK, T, N_qk, H, aux_st, canonical_prefix_invariant);
                    }
                    kernels::qsa_indexer_norm_rope_compress_kernel<128, 64><<<dim3(T, s.idx_n_heads + 1), 128, 0, aux_st>>>(
                        dIdxQK, lw.qsa_idx_qn, dPosIds, dIdxQi8, dIdxQsc, qsa_idx_K_raw[qi], T, s.idx_n_heads, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                    if (use_defect_kidx_z2) {
                        kernels::launch_qsa_indexer_pack_defect_z2(
                            qsa_idx_K_raw[qi], lw.qsa_idx_kn, dPosIds, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                            T, 1e-6f, idx_raw_ring_mask, aux_st);
                    } else {
                        int max_touched = (T + 3) / 4 + 1;
                        kernels::qsa_indexer_pack_blocks_kernel<128, 64><<<max_touched, 128, 0, aux_st>>>(
                            qsa_idx_K_raw[qi], lw.qsa_idx_kn, dPosIds, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], T, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                    }
                    if (!dense_causal_prefill) {
                        const bool need_sorted_topk = (T >= 32) && ((qsa_KV_k8v8.empty() && qsa_KV_k4v4.empty()) || canonical_prefix_invariant);
                        const bool run_lsa = use_lsa_indexer && !qsa_lsa_cent_i8.empty()
                                          && (lsa_n_clusters >= lsa_min_clusters) && !canonical_prefix_invariant;
                        const size_t qi8_stride = static_cast<size_t>(s.idx_n_heads) * (s.idx_head_dim >> 2);
                        // Wave 2 512K Fix + Wave 3C3 FP16 Indexer/TopK + Wave 5A3 v3 / Grouped G=2|4 + Wave A4 Deep-Context Decode:
                        // reuse dIdxScores as __half* (2x row capacity, 0 extra VRAM!)
                        cudaStreamCaptureStatus idx_cap_st = cudaStreamCaptureStatusNone;
                        cudaStreamIsCapturing(aux_st, &idx_cap_st);
                        const bool idx_capturing = (idx_cap_st != cudaStreamCaptureStatusNone);
                        const bool use_fp16_qsa = use_w3c_qsa_topk_fp16 && !canonical_prefix_invariant && !run_lsa
                                               && ((T >= 512)
                                                   || (use_qsa_fp16_idx_decode && T >= 2 && T <= 64
                                                       && (max_seq_cap > 4096)
                                                       && (cur_pos > 4096 || idx_capturing)))
                                               && (B_budget <= 512) && (s.idx_head_dim == 128);
                        const int eff_idx_group = (use_fp16_qsa && !canonical_prefix_invariant && (T >= 512)
                                                   && (s.idx_n_heads == 4)
                                                   && (prefill_idx_group == 2 || prefill_idx_group == 4)
                                                   && (rt.scratch.qsa_idx_q_i8_grp != nullptr)
                                                   && (rt.scratch.qsa_idx_q_sc_grp != nullptr)
                                                   && (rt.scratch.qsa_idx_pos_grp != nullptr)
                                                   && (rt.scratch.qsa_idx_grp_max_T > 0))
                                                  ? prefill_idx_group : 1;
                        qsa_shared_idx_group = eff_idx_group;
                        const bool use_dyn_idx = (!run_lsa && use_w2_prefill && (use_tc_prefill || (short_pf_y1 && !idx_capturing && T >= 17)));
                        const int nb_use = use_dyn_idx
                            ? std::min(max_idx_blocks, std::max(16, (((cur_pos + T + 3) / 4) + 15) & ~15))
                            : max_idx_blocks;
                        int idx_chunk_T = idx_scores_max_T;
                        if (use_dyn_idx) {
                            const size_t cap_elems = static_cast<size_t>(idx_scores_max_T) * static_cast<size_t>(max_idx_blocks)
                                                   * (use_fp16_qsa ? 2ULL : 1ULL);
                            size_t max_rows = std::max<size_t>(1, cap_elems / static_cast<size_t>(std::max(1, nb_use)));
                            if (eff_idx_group > 1) {
                                max_rows = std::min(max_rows, static_cast<size_t>(rt.scratch.qsa_idx_grp_max_T));
                            }
                            idx_chunk_T = static_cast<int>(std::min<size_t>(
                                static_cast<size_t>(T),
                                max_rows * static_cast<size_t>(eff_idx_group)));
                            if (idx_chunk_T > 64) idx_chunk_T = (idx_chunk_T / 32) * 32;
                        } else if (eff_idx_group > 1) {
                            idx_chunk_T = static_cast<int>(std::min<size_t>(
                                static_cast<size_t>(idx_chunk_T),
                                static_cast<size_t>(rt.scratch.qsa_idx_grp_max_T) * static_cast<size_t>(eff_idx_group)));
                        }
                        bool idx_captured_via_if = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                        if (idx_capturing && !run_lsa && idx_cond_handles != nullptr && pending_idx_ifs != nullptr && qi < idx_cond_handles->count) {
                            cudaStreamCaptureStatus cap_st{};
                            cudaGraph_t cap_graph = nullptr;
                            const cudaGraphNode_t* deps = nullptr;
                            const cudaGraphEdgeData* edge_data = nullptr;
                            size_t num_deps = 0;
                            OPTC_CK(cudaStreamGetCaptureInfo(aux_st, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
                            cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
                            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                            cudaGraphNodeParams np{};
                            std::memset(&np, 0, sizeof(np));
                            np.type               = cudaGraphNodeTypeConditional;
                            np.conditional.handle = idx_cond_handles->h[qi];
                            np.conditional.type   = cudaGraphCondTypeIf;
                            np.conditional.size   = 1;
                            cudaGraphNode_t if_node = nullptr;
                            OPTC_CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &np));
                            OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                            OPTC_CK(cudaStreamUpdateCaptureDependencies(
                                aux_st, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));
                            PendingQsaIdxIfCapture rec{};
                            rec.qi               = qi;
                            rec.li               = li;
                            rec.body_graph       = np.conditional.phGraph_out[0];
                            rec.use_fp16_qsa     = use_fp16_qsa;
                            rec.eff_idx_group    = eff_idx_group;
                            rec.nb_use           = nb_use;
                            rec.idx_chunk_T      = idx_chunk_T;
                            rec.t_idx_start      = t_idx_start;
                            rec.T                = T;
                            rec.B_budget         = B_budget;
                            rec.need_sorted_topk = need_sorted_topk;
                            pending_idx_ifs->push_back(rec);
                            idx_captured_via_if = true;
                        }
#endif
                        if (!idx_captured_via_if) for (int idx_off = t_idx_start; idx_off < T; idx_off += idx_chunk_T) {
                            const int tc = std::min(idx_chunk_T, T - idx_off);
                            const int32_t* qi8_p = dIdxQi8 + static_cast<size_t>(idx_off) * qi8_stride;
                            const float*   qsc_p = dIdxQsc + static_cast<size_t>(idx_off) * s.idx_n_heads;
                            const int32_t* pos_p = dPosIds + idx_off;
                            int32_t*       sb_p  = dSparseBlocks + static_cast<size_t>(idx_off) * B_budget;
                            if (run_lsa) {
                                const int P_use = std::min(std::min(lsa_P_buckets, 1024), lsa_n_clusters);
                                const int tail_cap = kernels::kLsaWardWindowBlks;
                                const int n_leaf = P_use * kernels::kLsaWardBucketSize;
                                const int n_cand = n_leaf + tail_cap;
                                kernels::launch_qsa_rows_int8(
                                    qi8_p, qsc_p, qsa_lsa_cent_i8[qi], qsa_lsa_cent_sc[qi],
                                    dIdxScores, tc, lsa_n_clusters, s.idx_head_dim, 170, aux_st, nullptr);
                                kernels::lsa_small_topk_remap_kernel<false><<<tc, 256, 0, aux_st>>>(
                                    dIdxScores, nullptr, dLsaSelBkt, lsa_n_clusters, lsa_n_clusters, P_use);
                                kernels::lsa_stage2_leaf_rescore_with_tail_kernel<<<dim3(std::min(170, (n_cand + 3) / 4), tc), 128, 0, aux_st>>>(
                                    qi8_p, qsc_p, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], dLsaSelBkt, qsa_lsa_members[qi],
                                    pos_p, dLsaNClusteredBlks, dLsaCandScores, dLsaCandIds, P_use, tail_cap);
                                if (T > 1) {
                                    kernels::lsa_fix_self_block_cand_kernel<128, 64><<<tc, 128, 0, aux_st>>>(
                                        qsa_idx_K_raw[qi], lw.qsa_idx_kn, pos_p, qi8_p, qsc_p, dLsaNClusteredBlks,
                                        dLsaCandScores, tc, s.idx_n_heads, n_leaf, tail_cap, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                                }
                                if (need_sorted_topk) {
                                    kernels::lsa_small_topk_remap_kernel<true><<<tc, 256, 0, aux_st>>>(
                                        dLsaCandScores, dLsaCandIds, sb_p, n_cand, n_cand, B_budget);
                                } else {
                                    kernels::lsa_small_topk_remap_kernel<false><<<tc, 256, 0, aux_st>>>(
                                        dLsaCandScores, dLsaCandIds, sb_p, n_cand, n_cand, B_budget);
                                }
                            } else if (use_fp16_qsa) {
                                __half* scores_h = reinterpret_cast<__half*>(dIdxScores);
                                if (eff_idx_group == 2) {
                                    if (use_defect_kidx_z2) {
                                        const int T_grp = (tc + 1) / 2;
                                        kernels::launch_qsa_pool_idx_q<2>(
                                            qi8_p, qsc_p, pos_p,
                                            rt.scratch.qsa_idx_q_i8_grp, rt.scratch.qsa_idx_q_sc_grp, rt.scratch.qsa_idx_pos_grp,
                                            tc, /*pool_mode=*/0, s.idx_head_dim, aux_st);
                                        const int32_t* d_pos_last = (rt.scratch.qsa_idx_pos_grp != nullptr)
                                            ? (rt.scratch.qsa_idx_pos_grp + (T_grp - 1))
                                            : (pos_p + (tc - 1));
                                        kernels::launch_qsa_rows_defect_z2<true>(
                                            rt.scratch.qsa_idx_q_i8_grp, rt.scratch.qsa_idx_q_sc_grp,
                                            qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                            scores_h, T_grp, nb_use, 170, aux_st, d_pos_last);
                                        kernels::launch_qsa_indexer_topk_blocks_grouped_fp16_2pass<2>(
                                            scores_h, pos_p, sb_p, tc, nb_use, B_budget, aux_st, need_sorted_topk);
                                    } else {
                                        kernels::launch_qsa_grouped_indexer_topk_fp16<2>(
                                            qi8_p, qsc_p, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], pos_p,
                                            rt.scratch.qsa_idx_q_i8_grp, rt.scratch.qsa_idx_q_sc_grp, rt.scratch.qsa_idx_pos_grp,
                                            scores_h, sb_p, tc, nb_use, B_budget,
                                            /*pool_mode=*/0, s.idx_head_dim, aux_st, need_sorted_topk, use_w5a_idx_v3);
                                    }
                                } else if (eff_idx_group == 4) {
                                    if (use_defect_kidx_z2) {
                                        const int T_grp = (tc + 3) / 4;
                                        kernels::launch_qsa_pool_idx_q<4>(
                                            qi8_p, qsc_p, pos_p,
                                            rt.scratch.qsa_idx_q_i8_grp, rt.scratch.qsa_idx_q_sc_grp, rt.scratch.qsa_idx_pos_grp,
                                            tc, /*pool_mode=*/0, s.idx_head_dim, aux_st);
                                        const int32_t* d_pos_last = (rt.scratch.qsa_idx_pos_grp != nullptr)
                                            ? (rt.scratch.qsa_idx_pos_grp + (T_grp - 1))
                                            : (pos_p + (tc - 1));
                                        kernels::launch_qsa_rows_defect_z2<true>(
                                            rt.scratch.qsa_idx_q_i8_grp, rt.scratch.qsa_idx_q_sc_grp,
                                            qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                            scores_h, T_grp, nb_use, 170, aux_st, d_pos_last);
                                        kernels::launch_qsa_indexer_topk_blocks_grouped_fp16_2pass<4>(
                                            scores_h, pos_p, sb_p, tc, nb_use, B_budget, aux_st, need_sorted_topk);
                                    } else {
                                        kernels::launch_qsa_grouped_indexer_topk_fp16<4>(
                                            qi8_p, qsc_p, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], pos_p,
                                            rt.scratch.qsa_idx_q_i8_grp, rt.scratch.qsa_idx_q_sc_grp, rt.scratch.qsa_idx_pos_grp,
                                            scores_h, sb_p, tc, nb_use, B_budget,
                                            /*pool_mode=*/0, s.idx_head_dim, aux_st, need_sorted_topk, use_w5a_idx_v3);
                                    }
                                } else {
                                    if (use_defect_kidx_z2) {
                                        kernels::launch_qsa_rows_defect_z2<true>(
                                            qi8_p, qsc_p, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                            scores_h, tc, nb_use, 170, aux_st, pos_p + (tc - 1));
                                    } else if (use_w5a_idx_v3) {
                                        kernels::launch_qsa_rows_int8_fp16_v3(
                                            qi8_p, qsc_p, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                            scores_h, tc, nb_use, s.idx_head_dim, aux_st, pos_p + (tc - 1));
                                    } else {
                                        kernels::launch_qsa_rows_int8_fp16(
                                            qi8_p, qsc_p, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                            scores_h, tc, nb_use, s.idx_head_dim, aux_st, pos_p + (tc - 1));
                                    }
                                    if (T > 1) {
                                        qsa_indexer_fix_self_block_score_fp16_kernel<128, 64><<<tc, 128, 0, aux_st>>>(
                                            qsa_idx_K_raw[qi], lw.qsa_idx_kn, pos_p, qi8_p, qsc_p,
                                            scores_h, tc, s.idx_n_heads, nb_use, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                                    }
                                    kernels::launch_qsa_indexer_topk_blocks_fp16_2pass(
                                        scores_h, pos_p, sb_p, tc, nb_use, B_budget, aux_st, need_sorted_topk);
                                }
                            } else {
                                if (use_defect_kidx_z2) {
                                    kernels::launch_qsa_rows_defect_z2<false>(
                                        qi8_p, qsc_p, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                        dIdxScores, tc, nb_use, 170, aux_st, pos_p + (tc - 1));
                                } else {
                                    kernels::launch_qsa_rows_int8(
                                        qi8_p, qsc_p, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                        dIdxScores, tc, nb_use, s.idx_head_dim, 170, aux_st, pos_p + (tc - 1));
                                }
                                if (T > 1) {
                                    kernels::qsa_indexer_fix_self_block_score_kernel<128, 64><<<tc, 128, 0, aux_st>>>(
                                        qsa_idx_K_raw[qi], lw.qsa_idx_kn, pos_p, qi8_p, qsc_p,
                                        dIdxScores, tc, s.idx_n_heads, nb_use, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                                }
                                kernels::launch_qsa_indexer_topk_blocks(
                                    dIdxScores, pos_p, sb_p, tc, nb_use, B_budget, aux_st,
                                    idx_topk_ws.d_hist ? &idx_topk_ws : nullptr, need_sorted_topk);
                            }
                        }
                        sparse_ptr = dSparseBlocks;
                    }
                    if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));
                }
                const bool qsa_x_preq_fp8 = attn_in_fp8 && attn_x_is_mxf4;
                launch_dense_main_prerot(dAttnRot, lw.qsa_q_gate, dTmp, T, st_main, pq8_main, psc_main, qsa_x_preq_fp8, dY_in, attn_in_nvfp4 && attn_x_is_mxf4);
                const bool qsa_kv_skip_q8 = use_w2_prefill && !canonical_prefix_invariant
                                         && !lw.qsa_q_gate.is_int8() && !lw.qsa_kv.is_int8()
                                         && !lw.qsa_q_gate.is_nvfp4() && !lw.qsa_kv.is_nvfp4()
                                         && !lw.qsa_q_gate.is_fp8() && !lw.qsa_kv.is_fp8()
                                         && (pq8_main != nullptr) && (psc_main != nullptr)
                                         && (T >= 128) && ((lw.qsa_q_gate.K % 128) == 0) && ((lw.qsa_kv.N % 128) == 0)
                                         && (((lw.qsa_q_gate.N / 64) * ((T + 63) / 64)) >= 128);
                const bool qsa_kv_reuse_fp8 = lw.qsa_kv.is_fp8() && lw.qsa_q_gate.is_fp8()
                                           && (T >= 17) && !canonical_prefix_invariant
                                           && !kernels::optc_fp8_prefill_bf16act()
                                           && ((lw.qsa_q_gate.N % 64) == 0) && ((lw.qsa_q_gate.K % 64) == 0)
                                           && (rt.scratch.fp8_x_main != nullptr);
                const bool qsa_kv_reuse_mxf4 = lw.qsa_kv.is_nvfp4() && lw.qsa_q_gate.is_nvfp4()
                                            && (attn_x_is_mxf4 || (T > 32 && ((H % 128) == 0) && rt.scratch.mxf4_x_q4_main != nullptr));
                launch_dense_main_prerot(dAttnRot, lw.qsa_kv, dTmp2, T, st_main, pq8_main, psc_main, qsa_kv_skip_q8 || qsa_kv_reuse_fp8, dY_in, qsa_kv_reuse_mxf4);
                auto* dQ = dQsaBuf;
                uint8_t* k8_ptr = (!qsa_KV_k8v8.empty()) ? qsa_KV_k8v8[qi] : nullptr;
                uint8_t* k4_ptr = (!qsa_KV_k4v4.empty()) ? qsa_KV_k4v4[qi] : nullptr;
                float*   sc_ptr = (!qsa_KV_sc.empty())   ? qsa_KV_sc[qi]   : nullptr;
                const int32_t* scatter_phys_ptr = nullptr;
                if (use_cold_kv && k8_ptr != nullptr) {
                    cold_kv->prepare_scatter_slots(qi, cold_kv->h_pos_io, T, k8_ptr, sc_ptr, st_main);
                    scatter_phys_ptr = cold_kv->d_scatter_phys_blk;
                }
                if (k4_ptr != nullptr) {
                    if (qsa_k4v4_tail_pages > 0) {
                        const auto tail_v = qsa_k4v4_tail_view(qi);
                        kernels::qsa_k4v4::launch_qsa_k4v4_tail_fused_norm_rope_write_kv<256, 64, __half>(
                            dTmp, dTmp2, dQ, lw.qsa_q_norm, lw.qsa_k_norm, tail_v,
                            k4_ptr, sc_ptr, d_page_table, dPosIds, T, s.qsa_q_heads, s.qsa_kv_heads,
                            s.rope_theta, 1e-6f, st_main, nullptr);
                    } else {
                        kernels::launch_qsa_fused_norm_rope_scatter_k4v4<256, 64>(
                            dTmp, dTmp2, dQ, lw.qsa_q_norm, lw.qsa_k_norm, qsa_K_pages[qi], qsa_V_pages[qi],
                            k4_ptr, sc_ptr, d_page_table, dPosIds, T, s.qsa_q_heads, s.qsa_kv_heads, s.rope_theta, 1e-6f, st_main, scatter_phys_ptr);
                    }
                } else {
                    kernels::launch_qsa_fused_norm_rope_scatter_k8v8<256, 64>(
                        dTmp, dTmp2, dQ, lw.qsa_q_norm, lw.qsa_k_norm, qsa_K_pages[qi], qsa_V_pages[qi],
                        k8_ptr, sc_ptr, d_page_table, dPosIds, T, s.qsa_q_heads, s.qsa_kv_heads, s.rope_theta, 1e-6f, st_main, scatter_phys_ptr);
                }
                if (lw.qsa_idx_qk != nullptr && use_dual) {
                    OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                }
                const bool qsa_rot = !lw.qsa_o_proj.is_nvfp4() && !lw.qsa_o_proj.is_fp8();
                const bool emit_qsa_mxf4 = use_w5a_mxf4_epilogues && !canonical_prefix_invariant
                                        && lw.qsa_o_proj.is_nvfp4() && mxf4_dense_1t
                                        && (T > (mxf4_dense_decode_2t ? 64 : 32)) && ((lw.qsa_o_proj.K % 128) == 0)
                                        && (rt.scratch.mxf4_x_q4_main != nullptr)
                                        && (rt.scratch.mxf4_x_s1_main != nullptr);
                bool qsa_out_already_mxf4 = false;
                if (use_cold_kv && k8_ptr != nullptr && T >= 32 && (!canonical_prefix_invariant || qsa_K_pages[qi] == nullptr)) {
                    const int gqa = s.qsa_q_heads / s.qsa_kv_heads;
                    const float qsa_scale = 1.0f / std::sqrt(256.0f);
                    // Mathematically guaranteed sub-batch size: tc * B_budget <= min(hot_cap, stage_cap) -> NEVER exhausts Hot-LRU or stage buffer!
                    const int t_sub = std::max(1, std::min(cold_kv->hot_cap, cold_kv->stage_cap) / std::max(1, B_budget));
                    for (int t0 = 0; t0 < T; t0 += t_sub) {
                        const int tc = std::min(t_sub, T - t0);
                        const int32_t* sp_sub = sparse_ptr ? (sparse_ptr + static_cast<size_t>(t0) * B_budget) : nullptr;
                        cold_kv->resolve_attention_slots(qi, cold_kv->h_pos_io + t0, sp_sub, tc, B_budget, k8_ptr, sc_ptr, st_main);
                        if (qsa_rot) {
                            kernels::qsa_flash_sparse_k8v8_s1_4cta_kernel<256, true><<<dim3(tc, s.qsa_kv_heads, (gqa + 7) / 8), 128, 0, st_main>>>(
                                dQ + static_cast<size_t>(t0) * C_q, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr,
                                d_page_table, dPosIds + t0, sp_sub, B_budget,
                                dTmp + static_cast<size_t>(t0) * (2 * C_q) + C_q, 2 * C_q,
                                dAttnRot + static_cast<size_t>(t0) * C_q, tc, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, cold_kv->d_sparse_hot_slots);
                        } else if (emit_qsa_mxf4) {
                            kernels::qsa_flash_sparse_k8v8_s1_4cta_kernel<256, false, true, true><<<dim3(tc, s.qsa_kv_heads, (gqa + 7) / 8), 128, 0, st_main>>>(
                                dQ + static_cast<size_t>(t0) * C_q, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr,
                                d_page_table, dPosIds + t0, sp_sub, B_budget,
                                dTmp + static_cast<size_t>(t0) * (2 * C_q) + C_q, 2 * C_q,
                                nullptr, tc, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, cold_kv->d_sparse_hot_slots,
                                rt.scratch.mxf4_x_q4_main + static_cast<size_t>(t0) * (C_q >> 3),
                                rt.scratch.mxf4_x_s1_main + static_cast<size_t>(t0) * (C_q >> 4));
                            qsa_out_already_mxf4 = true;
                        } else {
                            kernels::qsa_flash_sparse_k8v8_s1_4cta_kernel<256, false><<<dim3(tc, s.qsa_kv_heads, (gqa + 7) / 8), 128, 0, st_main>>>(
                                dQ + static_cast<size_t>(t0) * C_q, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr,
                                d_page_table, dPosIds + t0, sp_sub, B_budget,
                                dTmp + static_cast<size_t>(t0) * (2 * C_q) + C_q, 2 * C_q,
                                dAttnRot + static_cast<size_t>(t0) * C_q, tc, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, cold_kv->d_sparse_hot_slots);
                        }
                    }
                } else {
                    const int32_t* hot_slots_ptr = nullptr;
                    if (use_cold_kv && k8_ptr != nullptr) {
                        // For decode T < 32 (e.g. T=1..8), ensure tc * B_budget <= min(hot_cap, stage_cap) as well!
                        if (T * B_budget <= std::min(cold_kv->hot_cap, cold_kv->stage_cap)) {
                            cold_kv->resolve_attention_slots(qi, cold_kv->h_pos_io, sparse_ptr, T, B_budget, k8_ptr, sc_ptr, st_main);
                            hot_slots_ptr = cold_kv->d_sparse_hot_slots;
                        } else {
                            // Sub-batch T < 32 when T * B_budget > min(hot_cap, stage_cap)
                            const int t_sub = std::max(1, std::min(cold_kv->hot_cap, cold_kv->stage_cap) / std::max(1, B_budget));
                            for (int t0 = 0; t0 < T; t0 += t_sub) {
                                const int tc = std::min(t_sub, T - t0);
                                const int32_t* sp_sub = sparse_ptr ? (sparse_ptr + static_cast<size_t>(t0) * B_budget) : nullptr;
                                cold_kv->resolve_attention_slots(qi, cold_kv->h_pos_io + t0, sp_sub, tc, B_budget, k8_ptr, sc_ptr, st_main);
                                kernels::launch_qsa_flash_decode_k8v8(
                                    dQ + static_cast<size_t>(t0) * C_q, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr,
                                    d_page_table, dPosIds + t0, sp_sub, B_budget,
                                    dTmp + static_cast<size_t>(t0) * (2 * C_q) + C_q, dPm, dPl, dPo,
                                    dAttnRot + static_cast<size_t>(t0) * C_q, tc, s.qsa_q_heads, s.qsa_kv_heads, qsa_rot, st_main, 2 * C_q, cold_kv->d_sparse_hot_slots);
                            }
                            hot_slots_ptr = reinterpret_cast<const int32_t*>(1); // sentinel: already dispatched!
                        }
                    }
                    if (hot_slots_ptr == reinterpret_cast<const int32_t*>(1)) {
                        // already dispatched above
                    } else if (k4_ptr != nullptr) {
                        if (qsa_k4v4_tail_pages > 0) {
                            const kernels::qsa_k4v4::RollingTailConstView<__half> tail_ro(qsa_k4v4_tail_view(qi));
                            if (T >= 32) {
                                if (mixed_causal_prefill) {
                                    const int t_split = t_idx_start;
                                    const int t_rem   = T - t_split;
                                    const int32_t* sp_rem = sparse_ptr ? (sparse_ptr + static_cast<size_t>(t_split) * B_budget) : nullptr;
                                    if (qsa_rot) {
                                        kernels::qsa_k4v4::launch_qsa_k4v4_tail_prefill_tc<256, __half, true>(
                                            dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, tail_ro, d_page_table, dPosIds,
                                            dTmp + C_q, 2 * C_q, dAttnRot, t_split, s.qsa_q_heads, s.qsa_kv_heads, st_main, nullptr);
                                        kernels::qsa_k4v4::launch_qsa_k4v4_tail_sparse_prefill_tc<256, __half, true>(
                                            dQ + static_cast<size_t>(t_split) * C_q, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, tail_ro,
                                            d_page_table, dPosIds + t_split, sp_rem, B_budget,
                                            dTmp + static_cast<size_t>(t_split) * (2 * C_q) + C_q, 2 * C_q,
                                            dAttnRot + static_cast<size_t>(t_split) * C_q, t_rem, s.qsa_q_heads, s.qsa_kv_heads,
                                            st_main, qsa_shared_idx_group, nullptr);
                                    } else {
                                        kernels::qsa_k4v4::launch_qsa_k4v4_tail_prefill_tc<256, __half, false>(
                                            dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, tail_ro, d_page_table, dPosIds,
                                            dTmp + C_q, 2 * C_q, dAttnRot, t_split, s.qsa_q_heads, s.qsa_kv_heads, st_main, nullptr);
                                        kernels::qsa_k4v4::launch_qsa_k4v4_tail_sparse_prefill_tc<256, __half, false>(
                                            dQ + static_cast<size_t>(t_split) * C_q, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, tail_ro,
                                            d_page_table, dPosIds + t_split, sp_rem, B_budget,
                                            dTmp + static_cast<size_t>(t_split) * (2 * C_q) + C_q, 2 * C_q,
                                            dAttnRot + static_cast<size_t>(t_split) * C_q, t_rem, s.qsa_q_heads, s.qsa_kv_heads,
                                            st_main, qsa_shared_idx_group, nullptr);
                                    }
                                } else if (dense_causal_prefill || sparse_ptr == nullptr) {
                                    if (qsa_rot) {
                                        kernels::qsa_k4v4::launch_qsa_k4v4_tail_prefill_tc<256, __half, true>(
                                            dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, tail_ro, d_page_table, dPosIds,
                                            dTmp + C_q, 2 * C_q, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, st_main, nullptr);
                                    } else {
                                        kernels::qsa_k4v4::launch_qsa_k4v4_tail_prefill_tc<256, __half, false>(
                                            dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, tail_ro, d_page_table, dPosIds,
                                            dTmp + C_q, 2 * C_q, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, st_main, nullptr);
                                    }
                                } else {
                                    if (qsa_rot) {
                                        kernels::qsa_k4v4::launch_qsa_k4v4_tail_sparse_prefill_tc<256, __half, true>(
                                            dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, tail_ro, d_page_table, dPosIds,
                                            sparse_ptr, B_budget, dTmp + C_q, 2 * C_q, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads,
                                            st_main, qsa_shared_idx_group, nullptr);
                                    } else {
                                        kernels::qsa_k4v4::launch_qsa_k4v4_tail_sparse_prefill_tc<256, __half, false>(
                                            dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, tail_ro, d_page_table, dPosIds,
                                            sparse_ptr, B_budget, dTmp + C_q, 2 * C_q, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads,
                                            st_main, qsa_shared_idx_group, nullptr);
                                    }
                                }
                            } else {
                                if (qsa_rot) {
                                    kernels::qsa_k4v4::launch_qsa_k4v4_tail_decode<256, __half, true>(
                                        dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, tail_ro, d_page_table, dPosIds,
                                        sparse_ptr, B_budget, dTmp + C_q, dPm, dPl, dPo, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads,
                                        kernels::kQsaK4V4FlashSplits, st_main, 2 * C_q, nullptr);
                                } else {
                                    kernels::qsa_k4v4::launch_qsa_k4v4_tail_decode<256, __half, false>(
                                        dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, tail_ro, d_page_table, dPosIds,
                                        sparse_ptr, B_budget, dTmp + C_q, dPm, dPl, dPo, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads,
                                        kernels::kQsaK4V4FlashSplits, st_main, 2 * C_q, nullptr);
                                }
                            }
                        } else if (T >= 32) {
                            const float qsa_scale = 1.0f / std::sqrt(256.0f);
                            if (mixed_causal_prefill) {
                                const int t_split = t_idx_start;
                                const int t_rem   = T - t_split;
                                const int32_t* sp_rem = sparse_ptr ? (sparse_ptr + static_cast<size_t>(t_split) * B_budget) : nullptr;
                                if (qsa_rot) {
                                    kernels::launch_qsa_flash_dense_k4v4<256, true>(
                                        dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, d_page_table, dPosIds,
                                        dTmp + C_q, 2 * C_q, dAttnRot, t_split, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, st_main, nullptr);
                                    kernels::launch_qsa_flash_sparse_k4v4_prefill<256, true>(
                                        dQ + static_cast<size_t>(t_split) * C_q, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr,
                                        d_page_table, dPosIds + t_split, sp_rem, B_budget,
                                        dTmp + static_cast<size_t>(t_split) * (2 * C_q) + C_q, 2 * C_q,
                                        dAttnRot + static_cast<size_t>(t_split) * C_q, t_rem, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale,
                                        qsa_shared_idx_group, st_main, nullptr);
                                } else {
                                    kernels::launch_qsa_flash_dense_k4v4<256, false>(
                                        dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, d_page_table, dPosIds,
                                        dTmp + C_q, 2 * C_q, dAttnRot, t_split, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, st_main, nullptr);
                                    kernels::launch_qsa_flash_sparse_k4v4_prefill<256, false>(
                                        dQ + static_cast<size_t>(t_split) * C_q, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr,
                                        d_page_table, dPosIds + t_split, sp_rem, B_budget,
                                        dTmp + static_cast<size_t>(t_split) * (2 * C_q) + C_q, 2 * C_q,
                                        dAttnRot + static_cast<size_t>(t_split) * C_q, t_rem, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale,
                                        qsa_shared_idx_group, st_main, nullptr);
                                }
                            } else if (use_w1_prefill && dense_causal_prefill && T >= 2048) {
                                if (qsa_rot) {
                                    kernels::launch_qsa_flash_dense_k4v4<256, true>(
                                        dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, d_page_table, dPosIds,
                                        dTmp + C_q, 2 * C_q, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, st_main, nullptr);
                                } else {
                                    kernels::launch_qsa_flash_dense_k4v4<256, false>(
                                        dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, d_page_table, dPosIds,
                                        dTmp + C_q, 2 * C_q, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, st_main, nullptr);
                                }
                            } else {
                                if (qsa_rot) {
                                    kernels::launch_qsa_flash_sparse_k4v4_prefill<256, true>(
                                        dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, d_page_table, dPosIds,
                                        sparse_ptr, B_budget, dTmp + C_q, 2 * C_q, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale,
                                        qsa_shared_idx_group, st_main, nullptr);
                                } else {
                                    kernels::launch_qsa_flash_sparse_k4v4_prefill<256, false>(
                                        dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, d_page_table, dPosIds,
                                        sparse_ptr, B_budget, dTmp + C_q, 2 * C_q, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale,
                                        qsa_shared_idx_group, st_main, nullptr);
                                }
                            }
                        } else {
                            kernels::launch_qsa_flash_decode_k4v4(
                                dQ, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, d_page_table, dPosIds,
                                sparse_ptr, B_budget, dTmp + C_q, dPm, dPl, dPo, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_rot, st_main, 2 * C_q, nullptr);
                        }
                    } else if (T >= 32 && k8_ptr != nullptr && (!canonical_prefix_invariant || qsa_K_pages[qi] == nullptr)) {
                        const int gqa = s.qsa_q_heads / s.qsa_kv_heads;
                        const float qsa_scale = 1.0f / std::sqrt(256.0f);
                        if (mixed_causal_prefill && hot_slots_ptr == nullptr) {
                            const int t_split = t_idx_start;
                            const int t_rem   = T - t_split;
                            const int32_t* sp_rem = sparse_ptr ? (sparse_ptr + static_cast<size_t>(t_split) * B_budget) : nullptr;
                            if (qsa_rot) {
                                kernels::launch_qsa_flash_dense_k8v8_prefill<256, true>(
                                    dQ, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table, dPosIds,
                                    dTmp + C_q, 2 * C_q, dAttnRot, t_split, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, st_main, nullptr);
                                kernels::launch_qsa_flash_sparse_k8v8_shared_idx<256, true>(
                                    dQ + static_cast<size_t>(t_split) * C_q, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr,
                                    d_page_table, dPosIds + t_split, sp_rem, B_budget,
                                    dTmp + static_cast<size_t>(t_split) * (2 * C_q) + C_q, 2 * C_q,
                                    dAttnRot + static_cast<size_t>(t_split) * C_q, t_rem, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale,
                                    qsa_shared_idx_group, st_main, nullptr);
                            } else if (emit_qsa_mxf4) {
                                kernels::launch_qsa_flash_dense_k8v8_prefill<256, false, true, true>(
                                    dQ, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table, dPosIds,
                                    dTmp + C_q, 2 * C_q, nullptr, t_split, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, st_main, nullptr,
                                    rt.scratch.mxf4_x_q4_main, rt.scratch.mxf4_x_s1_main);
                                kernels::launch_qsa_flash_sparse_k8v8_shared_idx<256, false, true, true>(
                                    dQ + static_cast<size_t>(t_split) * C_q, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr,
                                    d_page_table, dPosIds + t_split, sp_rem, B_budget,
                                    dTmp + static_cast<size_t>(t_split) * (2 * C_q) + C_q, 2 * C_q,
                                    nullptr, t_rem, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, qsa_shared_idx_group, st_main, nullptr,
                                    rt.scratch.mxf4_x_q4_main + static_cast<size_t>(t_split) * (C_q >> 3),
                                    rt.scratch.mxf4_x_s1_main + static_cast<size_t>(t_split) * (C_q >> 4));
                                qsa_out_already_mxf4 = true;
                            } else {
                                kernels::launch_qsa_flash_dense_k8v8_prefill<256, false>(
                                    dQ, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table, dPosIds,
                                    dTmp + C_q, 2 * C_q, dAttnRot, t_split, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, st_main, nullptr);
                                kernels::launch_qsa_flash_sparse_k8v8_shared_idx<256, false>(
                                    dQ + static_cast<size_t>(t_split) * C_q, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr,
                                    d_page_table, dPosIds + t_split, sp_rem, B_budget,
                                    dTmp + static_cast<size_t>(t_split) * (2 * C_q) + C_q, 2 * C_q,
                                    dAttnRot + static_cast<size_t>(t_split) * C_q, t_rem, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale,
                                    qsa_shared_idx_group, st_main, nullptr);
                            }
                        } else if (use_w1_prefill && dense_causal_prefill && T >= 2048 && hot_slots_ptr == nullptr) {
                            if (qsa_rot) {
                                kernels::launch_qsa_flash_dense_k8v8_prefill<256, true>(
                                    dQ, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table, dPosIds,
                                    dTmp + C_q, 2 * C_q, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, st_main, nullptr);
                            } else if (emit_qsa_mxf4) {
                                kernels::launch_qsa_flash_dense_k8v8_prefill<256, false, true, true>(
                                    dQ, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table, dPosIds,
                                    dTmp + C_q, 2 * C_q, nullptr, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, st_main, nullptr,
                                    rt.scratch.mxf4_x_q4_main, rt.scratch.mxf4_x_s1_main);
                                qsa_out_already_mxf4 = true;
                            } else {
                                kernels::launch_qsa_flash_dense_k8v8_prefill<256, false>(
                                    dQ, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table, dPosIds,
                                    dTmp + C_q, 2 * C_q, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale, st_main, nullptr);
                            }
                        } else {
                            if (qsa_rot) {
                                kernels::launch_qsa_flash_sparse_k8v8_shared_idx<256, true>(
                                    dQ, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table, dPosIds,
                                    sparse_ptr, B_budget, dTmp + C_q, 2 * C_q, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale,
                                    qsa_shared_idx_group, st_main, hot_slots_ptr);
                            } else if (emit_qsa_mxf4) {
                                kernels::launch_qsa_flash_sparse_k8v8_shared_idx<256, false, true, true>(
                                    dQ, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table, dPosIds,
                                    sparse_ptr, B_budget, dTmp + C_q, 2 * C_q, nullptr, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale,
                                    qsa_shared_idx_group, st_main, hot_slots_ptr,
                                    rt.scratch.mxf4_x_q4_main, rt.scratch.mxf4_x_s1_main);
                                qsa_out_already_mxf4 = true;
                            } else {
                                kernels::launch_qsa_flash_sparse_k8v8_shared_idx<256, false>(
                                    dQ, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table, dPosIds,
                                    sparse_ptr, B_budget, dTmp + C_q, 2 * C_q, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_scale,
                                    qsa_shared_idx_group, st_main, hot_slots_ptr);
                            }
                        }
                    } else if (T < 32 && k8_ptr != nullptr && ((use_k8v8_decode && !canonical_prefix_invariant) || qsa_K_pages[qi] == nullptr)) {
                        kernels::launch_qsa_flash_decode_k8v8(
                            dQ, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table, dPosIds,
                            sparse_ptr, B_budget, dTmp + C_q, dPm, dPl, dPo, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_rot, st_main, 2 * C_q, hot_slots_ptr);
                    } else {
                        kernels::launch_qsa_flash_decode(dQ, qsa_K_pages[qi], qsa_V_pages[qi], d_page_table, dPosIds, sparse_ptr, B_budget, dTmp + C_q, dPm, dPl, dPo, dAttnRot, T, s.qsa_q_heads, s.qsa_kv_heads, qsa_rot, st_main, cur_pos + T, 2 * C_q);
                    }
                }
                launch_dense_main_prerot(dAttnRot, lw.qsa_o_proj, dY, T, st_main, pq8_main, psc_main, false, dAttnRot, qsa_out_already_mxf4);
            }

            // 3) Attn writeback + MLP HC readout (Dynamic HC, Moonshot M1 Static-HC + inline EMIT_MXF4_1T, or legacy static!)
            const float* mlp_inj_ptr = dInjZero;
            const bool mlp_x_is_mxf4 = launch_hc_readout_step<true>(
                lw.mlp_hc_gamma, lw.mlp_hc_down, lw.mlp_hc_up, lw.mlp_hc_inj,
                lw.mlp_hc_is_static, lw.mlp_hc_static_gate, lw.mlp_hc_gate_scalar,
                attn_inj_ptr, lw.attn_hc_static_inj, lw.shared_gate_up.is_nvfp4(), T, hc_prefill_done, mlp_inj_ptr, fast_spec_t, li,
                nullptr, 0, 0, nullptr, lw.shared_gate_up.is_fp8());

            // 4) Dual-Stream Concurrent MoE || Shared Expert (or single-stream when single_stream_t1 && T==1)!
            if (use_dual) {
                OPTC_CK(cudaEventRecord(ev_fork, st_main));
                OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
            }
            const bool mlp_x_preq_fp8 = lw.shared_gate_up.is_fp8() && mlp_x_is_mxf4;
            if (can_use_fp8_shared_gu_swiglu_dec(lw.shared_gate_up, lw.shared_down, T, mlp_x_preq_fp8)) {
                kernels::launch_fp8_e4m3_shared_gu_swiglu_decode(
                    dY_in, lw.shared_gate_up.fp8, lw.shared_gate_up.fp8_sc, dSw_s,
                    T, s.shared_intermediate, lw.shared_gate_up.K, aux_st);
                launch_dense_aux_prerot(dSw_s, lw.shared_down, dY_sh, T, aux_st, pq8_aux, psc_aux, false, dSw_s, false);
            } else {
            launch_dense_aux_prerot(dAttnRot, lw.shared_gate_up, dTmp_s, T, aux_st, pq8_aux, psc_aux, mlp_x_preq_fp8, dY_in, lw.shared_gate_up.is_nvfp4() && mlp_x_is_mxf4, lw.shared_gate_up.is_nvfp4() && mlp_x_is_mxf4);
            if (lw.shared_down.is_nvfp4()) {
                launch_shared_down_nvfp4(lw.shared_down, T, aux_st, pq8_aux, psc_aux);
            } else if (lw.shared_down.is_fp8()) {
                if (T >= 17 && !canonical_prefix_invariant && !kernels::optc_fp8_prefill_bf16act()
                    && ((lw.shared_down.N % 64) == 0) && ((lw.shared_down.K % 64) == 0)
                    && rt.scratch.fp8_x_aux != nullptr && rt.scratch.fp8_xsc_aux != nullptr) {
                    kernels::launch_swiglu_to_fp8_pertok(
                        dTmp_s, rt.scratch.fp8_x_aux, rt.scratch.fp8_xsc_aux, T, s.shared_intermediate, 0.0f, aux_st);
                    launch_dense_aux_prerot(nullptr, lw.shared_down, dY_sh, T, aux_st, pq8_aux, psc_aux, /*x_already_q8=*/true, nullptr, false);
                } else {
                    const int sw_n = T * s.shared_intermediate;
                    swiglu_bf16_kernel<<<(sw_n + 255) / 256, 256, 0, aux_st>>>(dTmp_s, dSw_s, T, s.shared_intermediate);
                    launch_dense_aux_prerot(dSw_s, lw.shared_down, dY_sh, T, aux_st, pq8_aux, psc_aux, false, dSw_s, false);
                }
            } else if (use_w2_shared_swiglu && !canonical_prefix_invariant && (s.shared_intermediate % 64 == 0)) {
                if (use_tc_prefill && T >= 32 && !lw.shared_down.is_int8() && pq8_aux != nullptr && psc_aux != nullptr
                    && (lw.shared_down.N % 128 == 0)) {
                    kernels::launch_shared_swiglu_h64_rot(dTmp_s, nullptr, T, s.shared_intermediate, aux_st, pq8_aux, psc_aux);
                    launch_dense_aux_prerot(nullptr, lw.shared_down, dY_sh, T, aux_st, pq8_aux, psc_aux, /*x_already_q8=*/true);
                } else {
                    kernels::launch_shared_swiglu_h64_rot(dTmp_s, dXrot_s, T, s.shared_intermediate, aux_st);
                    launch_dense_aux_prerot(dXrot_s, lw.shared_down, dY_sh, T, aux_st, pq8_aux, psc_aux);
                }
            } else {
                int sw_n = T * s.shared_intermediate;
                swiglu_bf16_kernel<<<(sw_n + 255) / 256, 256, 0, aux_st>>>(dTmp_s, dSw_s, T, s.shared_intermediate);
                launch_h64_linear_v3(dSw_s, dXrot_s, lw.shared_down, dY_sh, T, aux_st, nullptr, canonical_prefix_invariant, pq8_aux, psc_aux);
            }
            }
            if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));
            if (use_dual && precompute_next_mixer_li >= 0) {
                loop_adapter->launch_mixer_precompute_async(precompute_next_mixer_li, pass, T, st_aux, /*wait_s_prev=*/false);
            }

            // Main stream: Wave 3C Persistent T=1 / MXF4-N16 T=2..32 / Router v3 + BM=128 Prefill + Shared/HC Epilogue!
            const bool allow_defer_wb = (!use_tc_prefill && can_defer_moe_wb_to_next_attn_hc(li, T))
                                     || (use_tc_prefill && can_defer_prefill_fp8_moe_wb(li, T));
            run_moe_and_epilogue(lw, mlp_inj_ptr, T, li, use_tc_prefill, use_dual, spec_read_only,
                                 nullptr, 0, allow_defer_wb, &pending_moe_wb, prev_moe_wb_deferred);
            prev_moe_wb_deferred = pending_moe_wb.active();

            // Capture aligned DMTP taps ONLY when Stage 3 drafter is attached (and last-token-only for prefill!)
            if (capture_taps && dTapBuf != nullptr && !tap_mode_attn_gr) {
                const bool tap_last_only = logits_last_only || (T > spec_T_cap);
                const int tap_T = tap_last_only ? 1 : T;
                const __nv_bfloat16* tap_src = tap_last_only ? (dX + static_cast<size_t>(T - 1) * 4 * H) : dX;
                for (int tp = 0; tp < 5; ++tp) {
                    if (tap_layers[tp] == li) {
                        hc4_mean_to_tap_kernel<<<(tap_T * H + 255) / 256, 256, 0, st_main>>>(
                            tap_src, dTapBuf + static_cast<size_t>(tp) * tap_T * H, tap_T, H);
                    }
                }
            }
        };

        if (!loop_enabled()) {
            int gdn_i = 0, qsa_i = 0;
            for (int li = 0; li < s.n_layers; ++li) {
                const bool is_gdn = (layers[li].type == LayerType::GDN);
                run_layer(li, is_gdn ? gdn_i++ : -1, is_gdn ? -1 : qsa_i++, 0, true);
            }
        } else {
            const int c0 = loop_adapter->core_start();
            const int c1 = loop_adapter->core_end();
            for (int li = 0; li < c0; ++li) {
                run_layer(li, gdn_slot_of(li, 0), qsa_slot_of(li, 0), 0, true);
            }
            loop_adapter->save_anchor(dX, T, st_main);
            for (int pass = 0; pass < loop_depth; ++pass) {
                if (pass > 0) {
                    loop_adapter->save_s_prev(dX, T, st_main);
                    loop_adapter->apply_workspace_entry(dX, pass, T, st_main);
                }
                const bool is_last_pass = (pass == loop_depth - 1);
                const bool async_mixer = use_dual && loop_kernels::loop_mixer_async_enabled();
                int precomputed_mixer_li = -1;
                for (int li = c0; li < c1; ++li) {
                    if (pass > 0 && loop_adapter->is_mixer_layer(li)) {
                        if (precomputed_mixer_li == li) {
                            loop_adapter->launch_mixer_finish(dX, li, pass, T, st_main, /*wait_precompute=*/true);
                            precomputed_mixer_li = -1;
                        } else {
                            loop_adapter->apply_cross_pass_mixer(dX, li, pass, T, st_main);
                        }
                    }
                    const int next_mixer = (pass > 0 && async_mixer && (li + 1 < c1) && loop_adapter->is_mixer_layer(li + 1)) ? (li + 1) : -1;
                    run_layer(li, gdn_slot_of(li, pass), qsa_slot_of(li, pass), pass, is_last_pass, next_mixer);
                    if (next_mixer >= 0) precomputed_mixer_li = next_mixer;
                }
            }
            for (int li = c1; li < s.n_layers; ++li) {
                run_layer(li, gdn_slot_of(li, 0), qsa_slot_of(li, 0), 0, true);
            }
        }

        // 5) Final `hyper_connection_mixer` -> INT6-g32 LM Head + Argmax!
        //    When `logits_last_only` (prefill!), compute ONLY the final token (T-1) -> 1000x faster LM Head!
        //    When `skip_head` (Wave 8B P2 intermediate prefill chunk!), skip final_hc + LM-Head completely
        //    (preserving final_hc tap capture only if `tap_capture_all_prefill` taps the final layer!).
        bool taps_last_layer = false;
        if (dTapBuf != nullptr && tap_mode_attn_gr) {
            for (int tp = 0; tp < 5; ++tp) {
                if (tap_layers[tp] + 1 == s.n_layers) { taps_last_layer = true; break; }
            }
        }
        const bool tail_tap_active = taps_last_layer && tap_capture_all_prefill && (tap_capture_tail_n > 0);
        const bool need_final_tap  = skip_head && taps_last_layer && tap_capture_all_prefill
                                  && (tail_tap_active || (T <= tap_buf_cap));
        if (!skip_head || need_final_tap) {
            const int tail_tap_T = tail_tap_active
                ? std::max(1, std::min(T, std::min(tap_capture_tail_n, tap_buf_cap)))
                : ((taps_last_layer && tap_capture_all_prefill && T <= tap_buf_cap) ? T : 1);
            const bool head_last = logits_last_only || (T > spec_T_cap);
            const int T_final_hc = (!head_last || T <= 1) ? T
                                 : ((tail_tap_active || (taps_last_layer && tap_capture_all_prefill && T <= tap_buf_cap)) ? tail_tap_T : 1);
            const int final_hc_row0 = T - T_final_hc;
            __nv_bfloat16* dX_final_hc = (final_hc_row0 > 0) ? (dX + static_cast<size_t>(final_hc_row0) * 4 * H) : dX;
            const int T_head = (head_last && T > 1) ? 1 : T;
            const int32_t* dPos_head = (head_last && T > 1) ? (dPosIds + (T - 1)) : dPosIds;
            uint32_t* hc_prefill_done_fin = (use_w2_prefill && (use_tc_prefill || short_pf_y1) && T_final_hc >= 32 && !canonical_prefix_invariant)
                                          ? dHcPrefillDone : nullptr;
            launch_final_hc_step(dX_final_hc, T_final_hc, hc_prefill_done_fin, fast_spec_t && (T_final_hc > 16));
            // Edge-case guard: if a v2 attn_gr config ever taps the final layer (s.n_layers - 1), capture dY after final HC readout.
            if (taps_last_layer) {
                int tap_T = 1;
                if (tail_tap_active) {
                    tap_T = tail_tap_T;
                } else {
                    const bool tap_last_only = (!tap_capture_all_prefill && logits_last_only) || (T > tap_buf_cap);
                    tap_T = tap_last_only ? 1 : T;
                }
                const int tap_src_off = T_final_hc - tap_T;
                const __nv_bfloat16* tap_src = (tap_src_off > 0) ? (dY + static_cast<size_t>(tap_src_off) * H) : dY;
                const size_t tap_bytes = static_cast<size_t>(tap_T) * H * sizeof(__nv_bfloat16);
                for (int tp = 0; tp < 5; ++tp) {
                    if (tap_layers[tp] + 1 == s.n_layers) {
                        OPTC_CK(cudaMemcpyAsync(
                            dTapBuf + static_cast<size_t>(tp) * tap_T * H,
                            tap_src, tap_bytes, cudaMemcpyDeviceToDevice, st_main));
                    }
                }
            }
            if (!skip_head) {
                const bool run_tail_hook = spec_read_only && static_cast<bool>(tail_draft_hook)
                                        && use_dual && (dTapBuf != nullptr) && (T <= tap_buf_cap)
                                        && (tail_draft_hook_max_T <= 0 || T <= tail_draft_hook_max_T);
                if (run_tail_hook) {
                    OPTC_CK(cudaEventRecord(ev_fork, st_main));
                    OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                    tail_draft_hook(dTapBuf, dX, T, st_aux);
                    OPTC_CK(cudaEventRecord(ev_join, st_aux));
                }
                const __nv_bfloat16* dY_lm = (T_head == 1 && T_final_hc > 1) ? (dY + static_cast<size_t>(T_final_hc - 1) * H) : dY;
                int32_t* chain_out_ovr = (chain_slot >= 0) ? rt.scratch.out_tokens : nullptr;
                enqueue_lm_head_and_sample(dY_lm, dPos_head, T_head, use_dev_sampler, (T_head > 1 ? 1 : 0), argmax_only, false, /*allow_fused_topk256=*/spec_read_only, /*extract_dist=*/extract_dist, /*out_tok_override=*/chain_out_ovr);
                if (run_tail_hook) {
                    OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                }
            }
        }
        // Fixed-Origin No-Straddle non-speculative path: commit full 16-token boundary state on GPU ONLY when (pos_end+1)%16==0!
        if (!spec_read_only && !use_tc_prefill && fixed_origin_gdn && !force_serial_gdn && fo_gdn_K_all != nullptr && T <= 16 && !gdn_S.empty()) {
            kernels::gdn_commit_state_wy_ck16_all_layers_kernel<<<dim3(s.gdn_v_heads, 4, static_cast<int>(gdn_S.size())), 256, 0, st_main>>>(
                gdn_S_all, fo_gdn_K_all, fo_gdn_V_all, fo_gdn_dec_all, fo_gdn_beta_all,
                16, 16, s.gdn_k_heads, s.gdn_v_heads, dPosIds + (T - 1));
        }
    }

    // 100% CUDA-Graph-capturable Multi-Branch Read-Only Speculative Verify body!
    // Evaluates `B_br` independent branches of length `L_br` (`T = B_br * L_br <= spec_T_cap`) from the EXACT SAME
    // untouched live state `(gdn_S, gdn_conv, dPleConvState, ple_history, QSA KV[0..cur_pos-1])` in ONE batched pass:
    //   - 100% of MoE + Dense + HC + LM-Head weight HBM reads are shared across all `T = B_br * L_br` tokens!
    //   - Only the 3 sequence-state ops (Layer-1 PLE conv, 30 GDN conv+WY, 10 QSA scatter+decode+indexer) loop per branch!
    void enqueue_forward_body_branches(int B_br, int L_br, bool use_dev_sampler = false, bool argmax_only = false) {
        const auto& s = rt.shape;
        const int T = B_br * L_br;
        const int H = s.hidden_size;
        const int C_k = s.gdn_k_heads * s.gdn_head_dim;
        const int C_v = s.gdn_v_heads * s.gdn_head_dim;
        const int C_qkv = 2 * C_k + C_v;
        int8_t* pq8_main = (T >= 32) ? reinterpret_cast<int8_t*>(dHcGate) : nullptr;
        float*  psc_main = (T >= 32) ? reinterpret_cast<float*>(pq8_main + static_cast<size_t>(T) * 4 * H) : nullptr;
        int8_t* pq8_aux  = (T >= 32) ? (pq8_main + static_cast<size_t>(T) * 5 * H) : nullptr;
        float*  psc_aux  = (T >= 32) ? reinterpret_cast<float*>(pq8_aux + static_cast<size_t>(T) * H) : nullptr;
        const bool use_dual = !(single_stream_t1 && T == 1);
        cudaStream_t aux_st = use_dual ? st_aux : st_main;
        const bool use_cold_kv = (cold_kv_enabled && cold_kv != nullptr);
        if (use_cold_kv) {
            for (int t = 0; t < L_br; ++t) cold_kv->h_pos_io[t] = cur_pos + t;
        }

        kernels::launch_embed_to_hc4(dTokIn, embed_tokens, dX, T, H, st_main);

        kernels::HcDeferredMoeWb pending_moe_wb{};
        bool prev_moe_wb_deferred = false;
        auto run_layer = [&](int li, int gi, int qi, int pass, bool capture_taps, int precompute_next_mixer_li = -1) {
            const auto& lw = layers[li];

            // 0) Exact Layer-1 PLE Injection (token-independent proj/norm ONCE on T; dilated conv read-only per branch!)
            if (pass == 0 && ple.enabled && li == s.ple_layer_idx &&
                (ple.embed_table != nullptr || (host_ple && host_ple->is_loaded() && (dPleRaw != nullptr || use_ple_vram_cache_for(T))))) {
                if (ple.embed_table != nullptr) {
                    int n_e = T * ple.embed_dim;
                    ple_embed_gather_kernel<<<(n_e + 255) / 256, 256, 0, st_main>>>(dTokIn, ple.embed_table, dPleIn, T, ple.embed_dim);
                } else {
                    launch_host_ple_dequant_layer1(T);
                }
                // Wave 5B1 BF16 TC dual PLE proj (falls back to `ple_bf16_proj_kernel` under canonical_prefix_invariant / OPTC_USE_W5B_PLE_TC=0)
                launch_ple_key_val_proj(T, st_main, /*legacy_tiled_ge16=*/false);
                if (use_w1_ple_lmhead) {
                    kernels::launch_ple_norm_gate_norm(
                        dPleKey, dX, dPleVal, ple.norm_key, ple.norm_query, ple.norm_conv,
                        dPleGV, dPleGVN_spec, T, H, st_main);
                } else {
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T, 4), 256, 0, st_main>>>(dPleKey, ple.norm_key, dPleKey, T, H);
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T, 4), 256, 0, st_main>>>(dX, ple.norm_query, dPleQ, T, H);
                    kernels::ple_gate_value_kernel<<<dim3(T, 4), 256, 0, st_main>>>(dPleKey, dPleQ, dPleVal, dPleGV, T, H);
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T, 4), 256, 0, st_main>>>(dPleGV, ple.norm_conv, dPleGVN_spec, T, H);
                }
                if (use_streamk_170sm && !canonical_prefix_invariant && B_br > 1) {
                    kernels::ple_dilated_conv_add_branches_kernel<<<dim3((4 * H + 255) / 256, B_br), 256, 0, st_main>>>(
                        dPleGV, dPleGVN_spec, dPleConvState, ple.conv_w, dX, L_br, 4 * H, s.ple_conv_dilation);
                } else {
                    for (int b = 0; b < B_br; ++b) {
                        const size_t off4 = static_cast<size_t>(b * L_br) * (4 * H);
                        kernels::ple_dilated_conv_add_kernel<false><<<(4 * H + 255) / 256, 256, 0, st_main>>>(
                            dPleGV + off4, dPleGVN_spec + off4, dPleConvState, ple.conv_w, dX + off4, L_br, 4 * H, s.ple_conv_dilation);
                    }
                }
            }

            // 1) Attn HC Readout ONCE on all T tokens!
            const bool attn_in_nvfp4 = (lw.type == LayerType::GDN) ? lw.gdn_qkvz.is_nvfp4() : lw.qsa_q_gate.is_nvfp4();
            const bool attn_in_fp8   = (lw.type == LayerType::GDN) ? lw.gdn_qkvz.is_fp8()   : lw.qsa_q_gate.is_fp8();
            const float* attn_inj_ptr = dInjZero;
            const bool attn_x_is_mxf4 = launch_hc_readout_step<false>(
                lw.attn_hc_gamma, lw.attn_hc_down, lw.attn_hc_up, lw.attn_hc_inj,
                lw.attn_hc_is_static, lw.attn_hc_static_gate, lw.attn_hc_gate_scalar,
                nullptr, nullptr, attn_in_nvfp4, T, nullptr, attn_inj_ptr, false, li,
                nullptr, 0, 0, pending_moe_wb.active() ? &pending_moe_wb : nullptr, attn_in_fp8);
            pending_moe_wb = {};

            // Rolling-KV v2 `attn_gr` tap capture: stores [5, B_br * L_br, H] so branch b sits at row offset `b * L_br`!
            if (capture_taps && dTapBuf != nullptr && tap_mode_attn_gr) {
                const bool tap_last_only = (T > tap_buf_cap);
                const int tap_T = tap_last_only ? 1 : T;
                const __nv_bfloat16* tap_src = tap_last_only ? (dY_in + static_cast<size_t>(T - 1) * H) : dY_in;
                const size_t tap_bytes = static_cast<size_t>(tap_T) * H * sizeof(__nv_bfloat16);
                for (int tp = 0; tp < 5; ++tp) {
                    if (tap_layers[tp] + 1 == li) {
                        OPTC_CK(cudaMemcpyAsync(
                            dTapBuf + static_cast<size_t>(tp) * tap_T * H,
                            tap_src, tap_bytes, cudaMemcpyDeviceToDevice, st_main));
                    }
                }
            }

            // 2) GDN or QSA attention block -> writes block output into dY[T, H]
            if (lw.type == LayerType::GDN) {
                float* dec_dst  = spec_gdn_dec_all  + static_cast<size_t>(gi) * spec_T_cap * s.gdn_v_heads;
                float* beta_dst = spec_gdn_beta_all + static_cast<size_t>(gi) * spec_T_cap * s.gdn_v_heads;

                // Fork fused a/b GEMV+gate ONCE on all T tokens concurrently with gdn_qkvz + per-branch conv1d!
                if (use_dual) {
                    OPTC_CK(cudaEventRecord(ev_fork, st_main));
                    OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                }
                kernels::launch_gdn_ab_gemv_gate_fused(
                    dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                    dec_dst, beta_dst, T, s.gdn_v_heads, H, aux_st, canonical_prefix_invariant);
                if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));

                const bool attn_x_preq_fp8 = attn_in_fp8 && attn_x_is_mxf4;
                launch_dense_main_prerot(dAttnRot, lw.gdn_qkvz, dTmp, T, st_main, pq8_main, psc_main, attn_x_preq_fp8, dY_in, attn_in_nvfp4 && attn_x_is_mxf4);
                auto* dZ = dQsaBuf;
                auto* dQ = dZ + static_cast<size_t>(T) * C_v;
                auto* dK = spec_gdn_K_all + static_cast<size_t>(gi) * spec_T_cap * C_k;
                auto* dV = spec_gdn_V_all + static_cast<size_t>(gi) * spec_T_cap * C_v;
                auto* conv_in_dst = spec_gdn_conv_in_all + static_cast<size_t>(gi) * spec_T_cap * C_qkv;
                const int C_tot = C_qkv + C_v;
                if (use_streamk_170sm && !canonical_prefix_invariant && B_br > 1) {
                    kernels::gdn_split_conv1d_silu_l2norm_branches_kernel<<<dim3(2 * s.gdn_k_heads + 2 * s.gdn_v_heads, B_br), 128, 0, st_main>>>(
                        dTmp, gdn_conv[gi], lw.gdn_conv_w, dQ, dK, dV, dZ,
                        L_br, s.gdn_k_heads, s.gdn_v_heads, conv_in_dst);
                } else {
                    for (int b = 0; b < B_br; ++b) {
                        const size_t t_off = static_cast<size_t>(b * L_br);
                        kernels::launch_gdn_split_conv1d_silu_l2norm_decode<false>(
                            dTmp + t_off * C_tot, gdn_conv[gi], lw.gdn_conv_w,
                            dQ + t_off * C_k, dK + t_off * C_k, dV + t_off * C_v, dZ + t_off * C_v,
                            L_br, s.gdn_k_heads, s.gdn_v_heads, conv_in_dst + t_off * C_qkv, st_main);
                    }
                }

                if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));

                if (use_streamk_170sm && !canonical_prefix_invariant && !force_serial_gdn && B_br > 1 && L_br >= 2 && L_br <= 16) {
                    kernels::launch_gdn_wy_spec_ck16_ro_branches_h64(
                        gdn_S[gi], dQ, dK, dV, dZ, dec_dst, beta_dst,
                        lw.gdn_norm_w, reinterpret_cast<float*>(dTmp2), dAttnRot,
                        B_br, L_br, s.gdn_k_heads, s.gdn_v_heads, st_main, s.output_gate == OutputGateType::SIGMOID);
                } else {
                    for (int b = 0; b < B_br; ++b) {
                        const size_t t_off = static_cast<size_t>(b * L_br);
                        if (!force_serial_gdn && L_br >= (canonical_prefix_invariant ? 1 : 2) && L_br <= 16) {
                            kernels::launch_gdn_wy_spec_ck16_ro_h64(
                                gdn_S[gi],
                                dQ + t_off * C_k, dK + t_off * C_k, dV + t_off * C_v, dZ + t_off * C_v,
                                dec_dst + t_off * s.gdn_v_heads, beta_dst + t_off * s.gdn_v_heads,
                                lw.gdn_norm_w, reinterpret_cast<float*>(dTmp2), dAttnRot + t_off * C_v,
                                L_br, s.gdn_k_heads, s.gdn_v_heads, st_main, s.output_gate == OutputGateType::SIGMOID);
                        } else {
                            kernels::launch_fused_gdn_step_norm_h64(
                                gdn_S[gi],
                                dQ + t_off * C_k, dK + t_off * C_k, dV + t_off * C_v, dZ + t_off * C_v,
                                dec_dst + t_off * s.gdn_v_heads, beta_dst + t_off * s.gdn_v_heads,
                                lw.gdn_norm_w, dAttnRot + t_off * C_v,
                                L_br, s.gdn_k_heads, s.gdn_v_heads, st_main, s.output_gate == OutputGateType::SIGMOID, /*write_state=*/false);
                        }
                    }
                }
                if (lw.gdn_out_proj.is_nvfp4() || lw.gdn_out_proj.is_fp8()) {
                    const int n_el = T * C_v;
                    fp16_wht64_inv_to_bf16_kernel<<<((n_el >> 6) + 3) / 4, 128, 0, st_main>>>(dAttnRot, n_el);
                }
                launch_dense_main_prerot(dAttnRot, lw.gdn_out_proj, dY, T, st_main, pq8_main, psc_main, false, dAttnRot, false);
            } else {
                const int C_q  = s.qsa_q_heads * s.qsa_head_dim;
                const int C_kv = s.qsa_kv_heads * s.qsa_head_dim;
                const int32_t* sparse_ptr = nullptr;
                int B_budget = s.idx_budget / 4;
                int qsa_shared_idx_group = 1;
                if (lw.qsa_idx_qk != nullptr) {
                    if (use_dual) {
                        OPTC_CK(cudaEventRecord(ev_fork, st_main));
                        OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                    }
                    const int N_qk = (s.idx_n_heads + 1) * s.idx_head_dim;
                    float* br_k_raw_dst = (spec_qsa_idx_K_raw_all != nullptr)
                        ? (spec_qsa_idx_K_raw_all + static_cast<size_t>(qi) * spec_T_cap * s.idx_head_dim)
                        : nullptr;
                    if (!(use_w5b_qsa_idx_tc && !canonical_prefix_invariant
                          && kernels::launch_qsa_indexer_qk_proj_tc(
                              dY_in, lw.qsa_idx_qk, dIdxQK, br_k_raw_dst, T, T, s.idx_n_heads, s.idx_head_dim, H, aux_st))) {
                        // Run QK proj per branch (L_br tokens each) so QSA Indexer is 0-ULP bit-exact vs single-branch verify even at >2048 ctx!
                        for (int b = 0; b < B_br; ++b) {
                            const size_t t_off = static_cast<size_t>(b * L_br);
                            kernels::launch_qsa_indexer_qk_proj_tiled(
                                dY_in + t_off * H, lw.qsa_idx_qk, dIdxQK + t_off * N_qk, L_br, N_qk, H, aux_st);
                        }
                        if (br_k_raw_dst != nullptr) {
                            save_qsa_idx_k_raw_kernel<<<T, s.idx_head_dim, 0, aux_st>>>(
                                dIdxQK, br_k_raw_dst, T, s.idx_n_heads, s.idx_head_dim);
                        }
                    }
                    const bool run_lsa = use_lsa_indexer && !qsa_lsa_cent_i8.empty()
                                      && (lsa_n_clusters >= lsa_min_clusters) && !canonical_prefix_invariant;
                    const size_t qi8_stride = static_cast<size_t>(s.idx_n_heads) * (s.idx_head_dim >> 2);
                    const int max_touched = (L_br + 3) / 4 + 1;
                    for (int b = 0; b < B_br; ++b) {
                        const size_t t_off = static_cast<size_t>(b * L_br);
                        const __nv_bfloat16* qk_b = dIdxQK + t_off * N_qk;
                        int32_t* qi8_b = dIdxQi8 + t_off * qi8_stride;
                        float*   qsc_b = dIdxQsc + t_off * s.idx_n_heads;
                        const int32_t* pos_b = dPosIds + t_off;
                        int32_t* sb_b = dSparseBlocks + t_off * B_budget;
                        kernels::qsa_indexer_norm_rope_compress_kernel<128, 64><<<dim3(L_br, s.idx_n_heads + 1), 128, 0, aux_st>>>(
                            qk_b, lw.qsa_idx_qn, pos_b, qi8_b, qsc_b, qsa_idx_K_raw[qi], L_br, s.idx_n_heads, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                        if (use_defect_kidx_z2) {
                            kernels::launch_qsa_indexer_pack_defect_z2(
                                qsa_idx_K_raw[qi], lw.qsa_idx_kn, pos_b, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                L_br, 1e-6f, idx_raw_ring_mask, aux_st);
                        } else {
                            kernels::qsa_indexer_pack_blocks_kernel<128, 64><<<max_touched, 128, 0, aux_st>>>(
                                qsa_idx_K_raw[qi], lw.qsa_idx_kn, pos_b, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], L_br, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                        }
                        if (run_lsa) {
                            const int P_use = std::min(std::min(lsa_P_buckets, 1024), lsa_n_clusters);
                            const int tail_cap = kernels::kLsaWardWindowBlks;
                            const int n_leaf = P_use * kernels::kLsaWardBucketSize;
                            const int n_cand = n_leaf + tail_cap;
                            kernels::launch_qsa_rows_int8(
                                qi8_b, qsc_b, qsa_lsa_cent_i8[qi], qsa_lsa_cent_sc[qi],
                                dIdxScores, L_br, lsa_n_clusters, s.idx_head_dim, 170, aux_st, nullptr);
                            kernels::lsa_small_topk_remap_kernel<false><<<L_br, 256, 0, aux_st>>>(
                                dIdxScores, nullptr, dLsaSelBkt, lsa_n_clusters, lsa_n_clusters, P_use);
                            kernels::lsa_stage2_leaf_rescore_with_tail_kernel<<<dim3(std::min(170, (n_cand + 3) / 4), L_br), 128, 0, aux_st>>>(
                                qi8_b, qsc_b, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], dLsaSelBkt, qsa_lsa_members[qi],
                                pos_b, dLsaNClusteredBlks, dLsaCandScores, dLsaCandIds, P_use, tail_cap);
                            if (L_br > 1) {
                                kernels::lsa_fix_self_block_cand_kernel<128, 64><<<L_br, 128, 0, aux_st>>>(
                                    qsa_idx_K_raw[qi], lw.qsa_idx_kn, pos_b, qi8_b, qsc_b, dLsaNClusteredBlks,
                                    dLsaCandScores, L_br, s.idx_n_heads, n_leaf, tail_cap, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                            }
                            kernels::lsa_small_topk_remap_kernel<false><<<L_br, 256, 0, aux_st>>>(
                                dLsaCandScores, dLsaCandIds, sb_b, n_cand, n_cand, B_budget);
                        } else {
                            if (use_defect_kidx_z2) {
                                kernels::launch_qsa_rows_defect_z2<false>(
                                    qi8_b, qsc_b, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                    dIdxScores, L_br, max_idx_blocks, 170, aux_st, pos_b + (L_br - 1));
                            } else {
                                kernels::launch_qsa_rows_int8(
                                    qi8_b, qsc_b, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                    dIdxScores, L_br, max_idx_blocks, s.idx_head_dim, 170, aux_st, pos_b + (L_br - 1));
                            }
                            if (L_br > 1) {
                                kernels::qsa_indexer_fix_self_block_score_kernel<128, 64><<<L_br, 128, 0, aux_st>>>(
                                    qsa_idx_K_raw[qi], lw.qsa_idx_kn, pos_b, qi8_b, qsc_b,
                                    dIdxScores, L_br, s.idx_n_heads, max_idx_blocks, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                            }
                            kernels::launch_qsa_indexer_topk_blocks(
                                dIdxScores, pos_b, sb_b, L_br, max_idx_blocks, B_budget, aux_st,
                                idx_topk_ws.d_hist ? &idx_topk_ws : nullptr, /*sort_by_score=*/false);
                        }
                    }
                    sparse_ptr = dSparseBlocks;
                    if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));
                }

                // QKV dense projections ONCE on all T tokens (qsa_kv lands directly in spec_qsa_kv_in_all[qi] for 0-copy commit!)
                const bool qsa_x_preq_fp8 = attn_in_fp8 && attn_x_is_mxf4;
                launch_dense_main_prerot(dAttnRot, lw.qsa_q_gate, dTmp, T, st_main, pq8_main, psc_main, qsa_x_preq_fp8, dY_in, attn_in_nvfp4 && attn_x_is_mxf4);
                __nv_bfloat16* kv_in_ptr = (spec_qsa_kv_in_all != nullptr)
                    ? (spec_qsa_kv_in_all + static_cast<size_t>(qi) * spec_T_cap * (2 * C_kv))
                    : dTmp2;
                launch_dense_main_prerot(dAttnRot, lw.qsa_kv, kv_in_ptr, T, st_main, pq8_main, psc_main, false, dY_in, attn_x_is_mxf4);

                uint8_t* k8_ptr = (!qsa_KV_k8v8.empty()) ? qsa_KV_k8v8[qi] : nullptr;
                uint8_t* k4_ptr = (!qsa_KV_k4v4.empty()) ? qsa_KV_k4v4[qi] : nullptr;
                float*   sc_ptr = (!qsa_KV_sc.empty())   ? qsa_KV_sc[qi]   : nullptr;
                for (int b = 0; b < B_br; ++b) {
                    const size_t t_off = static_cast<size_t>(b * L_br);
                    __nv_bfloat16* dQ_b = dQsaBuf + t_off * C_q;
                    const __nv_bfloat16* qg_b = dTmp + t_off * (2 * C_q);
                    const __nv_bfloat16* kv_b = kv_in_ptr + t_off * (2 * C_kv);
                    const int32_t* pos_b = dPosIds + t_off;
                    const int32_t* sp_b  = sparse_ptr ? (sparse_ptr + t_off * B_budget) : nullptr;
                    const int32_t* scatter_phys_ptr = nullptr;
                    if (use_cold_kv && k8_ptr != nullptr) {
                        cold_kv->prepare_scatter_slots(qi, cold_kv->h_pos_io, L_br, k8_ptr, sc_ptr, st_main);
                        scatter_phys_ptr = cold_kv->d_scatter_phys_blk;
                    }
                    if (k4_ptr != nullptr) {
                        if (qsa_k4v4_tail_pages > 0) {
                            const auto tail_v = qsa_k4v4_tail_view(qi);
                            kernels::qsa_k4v4::launch_qsa_k4v4_tail_fused_norm_rope_write_kv<256, 64, __half>(
                                qg_b, kv_b, dQ_b, lw.qsa_q_norm, lw.qsa_k_norm, tail_v,
                                k4_ptr, sc_ptr, d_page_table, pos_b, L_br, s.qsa_q_heads, s.qsa_kv_heads,
                                s.rope_theta, 1e-6f, st_main, nullptr);
                        } else {
                            kernels::launch_qsa_fused_norm_rope_scatter_k4v4<256, 64>(
                                qg_b, kv_b, dQ_b, lw.qsa_q_norm, lw.qsa_k_norm, qsa_K_pages[qi], qsa_V_pages[qi],
                                k4_ptr, sc_ptr, d_page_table, pos_b, L_br, s.qsa_q_heads, s.qsa_kv_heads, s.rope_theta, 1e-6f, st_main, scatter_phys_ptr);
                        }
                    } else {
                        kernels::qsa_fused_norm_rope_scatter_k8v8_kernel<256, 64><<<dim3(L_br, s.qsa_q_heads + s.qsa_kv_heads), 256, 0, st_main>>>(
                            qg_b, kv_b, dQ_b, lw.qsa_q_norm, lw.qsa_k_norm, qsa_K_pages[qi], qsa_V_pages[qi],
                            k8_ptr, sc_ptr, d_page_table, pos_b, L_br, s.qsa_q_heads, s.qsa_kv_heads, s.rope_theta, 1e-6f, scatter_phys_ptr);
                    }
                    if (b == 0 && lw.qsa_idx_qk != nullptr && use_dual) {
                        OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                    }
                    const bool qsa_rot = !lw.qsa_o_proj.is_nvfp4() && !lw.qsa_o_proj.is_fp8();
                    const int32_t* hot_slots_ptr = nullptr;
                    if (use_cold_kv && k8_ptr != nullptr) {
                        if (L_br * B_budget <= std::min(cold_kv->hot_cap, cold_kv->stage_cap)) {
                            cold_kv->resolve_attention_slots(qi, cold_kv->h_pos_io, sp_b, L_br, B_budget, k8_ptr, sc_ptr, st_main);
                            hot_slots_ptr = cold_kv->d_sparse_hot_slots;
                        } else {
                            const int t_sub = std::max(1, std::min(cold_kv->hot_cap, cold_kv->stage_cap) / std::max(1, B_budget));
                            for (int t0 = 0; t0 < L_br; t0 += t_sub) {
                                const int tc = std::min(t_sub, L_br - t0);
                                const int32_t* sp_sub = sp_b ? (sp_b + static_cast<size_t>(t0) * B_budget) : nullptr;
                                cold_kv->resolve_attention_slots(qi, cold_kv->h_pos_io + t0, sp_sub, tc, B_budget, k8_ptr, sc_ptr, st_main);
                                kernels::launch_qsa_flash_decode_k8v8(
                                    dQ_b + static_cast<size_t>(t0) * C_q, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr,
                                    d_page_table, pos_b + t0, sp_sub, B_budget,
                                    qg_b + static_cast<size_t>(t0) * (2 * C_q) + C_q, dPm, dPl, dPo,
                                    dAttnRot + (t_off + static_cast<size_t>(t0)) * C_q, tc, s.qsa_q_heads, s.qsa_kv_heads, qsa_rot, st_main, 2 * C_q, cold_kv->d_sparse_hot_slots);
                            }
                            hot_slots_ptr = reinterpret_cast<const int32_t*>(1);
                        }
                    }
                    if (hot_slots_ptr == reinterpret_cast<const int32_t*>(1)) {
                        // already dispatched above
                    } else if (k4_ptr != nullptr) {
                        if (qsa_k4v4_tail_pages > 0) {
                            const kernels::qsa_k4v4::RollingTailConstView<__half> tail_ro(qsa_k4v4_tail_view(qi));
                            if (qsa_rot) {
                                kernels::qsa_k4v4::launch_qsa_k4v4_tail_decode<256, __half, true>(
                                    dQ_b, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, tail_ro, d_page_table, pos_b,
                                    sp_b, B_budget, qg_b + C_q, dPm, dPl, dPo,
                                    dAttnRot + t_off * C_q, L_br, s.qsa_q_heads, s.qsa_kv_heads,
                                    kernels::kQsaK4V4FlashSplits, st_main, 2 * C_q, nullptr);
                            } else {
                                kernels::qsa_k4v4::launch_qsa_k4v4_tail_decode<256, __half, false>(
                                    dQ_b, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, tail_ro, d_page_table, pos_b,
                                    sp_b, B_budget, qg_b + C_q, dPm, dPl, dPo,
                                    dAttnRot + t_off * C_q, L_br, s.qsa_q_heads, s.qsa_kv_heads,
                                    kernels::kQsaK4V4FlashSplits, st_main, 2 * C_q, nullptr);
                            }
                        } else {
                            kernels::launch_qsa_flash_decode_k4v4(
                                dQ_b, reinterpret_cast<const uint32_t*>(k4_ptr), sc_ptr, d_page_table, pos_b,
                                sp_b, B_budget, qg_b + C_q, dPm, dPl, dPo,
                                dAttnRot + t_off * C_q, L_br, s.qsa_q_heads, s.qsa_kv_heads, qsa_rot, st_main, 2 * C_q, nullptr);
                        }
                    } else if (k8_ptr != nullptr && ((use_k8v8_decode && !canonical_prefix_invariant) || qsa_K_pages[qi] == nullptr)) {
                        kernels::launch_qsa_flash_decode_k8v8(
                            dQ_b, reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table, pos_b,
                            sp_b, B_budget, qg_b + C_q, dPm, dPl, dPo,
                            dAttnRot + t_off * C_q, L_br, s.qsa_q_heads, s.qsa_kv_heads, qsa_rot, st_main, 2 * C_q, hot_slots_ptr);
                    } else {
                        kernels::launch_qsa_flash_decode(
                            dQ_b, qsa_K_pages[qi], qsa_V_pages[qi], d_page_table, pos_b, sp_b, B_budget,
                            qg_b + C_q, dPm, dPl, dPo, dAttnRot + t_off * C_q, L_br, s.qsa_q_heads, s.qsa_kv_heads, qsa_rot, st_main, 0, 2 * C_q);
                    }
                }
                launch_dense_main_prerot(dAttnRot, lw.qsa_o_proj, dY, T, st_main, pq8_main, psc_main, false, dAttnRot, false);
            }

            // 3) Attn writeback + MLP HC readout ONCE on all T tokens!
            const float* mlp_inj_ptr = dInjZero;
            const bool mlp_x_is_mxf4 = launch_hc_readout_step<true>(
                lw.mlp_hc_gamma, lw.mlp_hc_down, lw.mlp_hc_up, lw.mlp_hc_inj,
                lw.mlp_hc_is_static, lw.mlp_hc_static_gate, lw.mlp_hc_gate_scalar,
                attn_inj_ptr, lw.attn_hc_static_inj, lw.shared_gate_up.is_nvfp4(), T, nullptr, mlp_inj_ptr, false, li,
                nullptr, 0, 0, nullptr, lw.shared_gate_up.is_fp8());

            // 4) Dual-Stream Concurrent MoE || Shared Expert ONCE on all T tokens!
            if (use_dual) {
                OPTC_CK(cudaEventRecord(ev_fork, st_main));
                OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
            }
            const bool mlp_x_preq_fp8 = lw.shared_gate_up.is_fp8() && mlp_x_is_mxf4;
            if (can_use_fp8_shared_gu_swiglu_dec(lw.shared_gate_up, lw.shared_down, T, mlp_x_preq_fp8)) {
                kernels::launch_fp8_e4m3_shared_gu_swiglu_decode(
                    dY_in, lw.shared_gate_up.fp8, lw.shared_gate_up.fp8_sc, dSw_s,
                    T, s.shared_intermediate, lw.shared_gate_up.K, aux_st);
                launch_dense_aux_prerot(dSw_s, lw.shared_down, dY_sh, T, aux_st, pq8_aux, psc_aux, false, dSw_s, false);
            } else {
            launch_dense_aux_prerot(dAttnRot, lw.shared_gate_up, dTmp_s, T, aux_st, pq8_aux, psc_aux, mlp_x_preq_fp8, dY_in, lw.shared_gate_up.is_nvfp4() && mlp_x_is_mxf4, lw.shared_gate_up.is_nvfp4() && mlp_x_is_mxf4);
            if (lw.shared_down.is_nvfp4()) {
                launch_shared_down_nvfp4(lw.shared_down, T, aux_st, pq8_aux, psc_aux);
            } else if (lw.shared_down.is_fp8()) {
                if (T >= 17 && !canonical_prefix_invariant && !kernels::optc_fp8_prefill_bf16act()
                    && ((lw.shared_down.N % 64) == 0) && ((lw.shared_down.K % 64) == 0)
                    && rt.scratch.fp8_x_aux != nullptr && rt.scratch.fp8_xsc_aux != nullptr) {
                    kernels::launch_swiglu_to_fp8_pertok(
                        dTmp_s, rt.scratch.fp8_x_aux, rt.scratch.fp8_xsc_aux, T, s.shared_intermediate, 0.0f, aux_st);
                    launch_dense_aux_prerot(nullptr, lw.shared_down, dY_sh, T, aux_st, pq8_aux, psc_aux, /*x_already_q8=*/true, nullptr, false);
                } else {
                    const int sw_n = T * s.shared_intermediate;
                    swiglu_bf16_kernel<<<(sw_n + 255) / 256, 256, 0, aux_st>>>(dTmp_s, dSw_s, T, s.shared_intermediate);
                    launch_dense_aux_prerot(dSw_s, lw.shared_down, dY_sh, T, aux_st, pq8_aux, psc_aux, false, dSw_s, false);
                }
            } else if (use_w2_shared_swiglu && !canonical_prefix_invariant && (s.shared_intermediate % 64 == 0)) {
                kernels::launch_shared_swiglu_h64_rot(dTmp_s, dXrot_s, T, s.shared_intermediate, aux_st);
                launch_dense_aux_prerot(dXrot_s, lw.shared_down, dY_sh, T, aux_st, pq8_aux, psc_aux);
            } else {
                int sw_n = T * s.shared_intermediate;
                swiglu_bf16_kernel<<<(sw_n + 255) / 256, 256, 0, aux_st>>>(dTmp_s, dSw_s, T, s.shared_intermediate);
                launch_h64_linear_v3(dSw_s, dXrot_s, lw.shared_down, dY_sh, T, aux_st, nullptr, canonical_prefix_invariant, pq8_aux, psc_aux);
            }
            }
            if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));
            if (use_dual && precompute_next_mixer_li >= 0) {
                loop_adapter->launch_mixer_precompute_async(precompute_next_mixer_li, pass, T, st_aux, /*wait_s_prev=*/false);
            }

            const bool allow_defer_wb = can_defer_moe_wb_to_next_attn_hc(li, T);
            run_moe_and_epilogue(lw, mlp_inj_ptr, T, li, /*use_tc_prefill=*/false, use_dual, /*spec_read_only=*/true,
                                 /*parent_idx=*/nullptr, /*branch_len=*/L_br, allow_defer_wb, &pending_moe_wb, prev_moe_wb_deferred);
            prev_moe_wb_deferred = pending_moe_wb.active();

            if (capture_taps && dTapBuf != nullptr && !tap_mode_attn_gr) {
                const bool tap_last_only = (T > tap_buf_cap);
                const int tap_T = tap_last_only ? 1 : T;
                const __nv_bfloat16* tap_src = tap_last_only ? (dX + static_cast<size_t>(T - 1) * 4 * H) : dX;
                for (int tp = 0; tp < 5; ++tp) {
                    if (tap_layers[tp] == li) {
                        hc4_mean_to_tap_kernel<<<(tap_T * H + 255) / 256, 256, 0, st_main>>>(
                            tap_src, dTapBuf + static_cast<size_t>(tp) * tap_T * H, tap_T, H);
                    }
                }
            }
        };

        if (!loop_enabled()) {
            int gdn_i = 0, qsa_i = 0;
            for (int li = 0; li < s.n_layers; ++li) {
                const bool is_gdn = (layers[li].type == LayerType::GDN);
                run_layer(li, is_gdn ? gdn_i++ : -1, is_gdn ? -1 : qsa_i++, 0, true);
            }
        } else {
            const int c0 = loop_adapter->core_start();
            const int c1 = loop_adapter->core_end();
            for (int li = 0; li < c0; ++li) {
                run_layer(li, gdn_slot_of(li, 0), qsa_slot_of(li, 0), 0, true);
            }
            loop_adapter->save_anchor(dX, T, st_main);
            for (int pass = 0; pass < loop_depth; ++pass) {
                if (pass > 0) {
                    loop_adapter->save_s_prev(dX, T, st_main);
                    loop_adapter->apply_workspace_entry(dX, pass, T, st_main);
                }
                const bool is_last_pass = (pass == loop_depth - 1);
                const bool async_mixer = use_dual && loop_kernels::loop_mixer_async_enabled();
                int precomputed_mixer_li = -1;
                for (int li = c0; li < c1; ++li) {
                    if (pass > 0 && loop_adapter->is_mixer_layer(li)) {
                        if (precomputed_mixer_li == li) {
                            loop_adapter->launch_mixer_finish(dX, li, pass, T, st_main, /*wait_precompute=*/true);
                            precomputed_mixer_li = -1;
                        } else {
                            loop_adapter->apply_cross_pass_mixer(dX, li, pass, T, st_main);
                        }
                    }
                    const int next_mixer = (pass > 0 && async_mixer && (li + 1 < c1) && loop_adapter->is_mixer_layer(li + 1)) ? (li + 1) : -1;
                    run_layer(li, gdn_slot_of(li, pass), qsa_slot_of(li, pass), pass, is_last_pass, next_mixer);
                    if (next_mixer >= 0) precomputed_mixer_li = next_mixer;
                }
            }
            for (int li = c1; li < s.n_layers; ++li) {
                run_layer(li, gdn_slot_of(li, 0), qsa_slot_of(li, 0), 0, true);
            }
        }

        // 5) Final `hyper_connection_mixer` -> INT6-g32 LM Head + Sampler/Argmax ONCE on all T tokens!
        launch_final_hc_step(dX, T);
        if (dTapBuf != nullptr && tap_mode_attn_gr) {
            const bool tap_last_only = (T > tap_buf_cap);
            const int tap_T = tap_last_only ? 1 : T;
            const __nv_bfloat16* tap_src = (tap_last_only && T > 1) ? (dY + static_cast<size_t>(T - 1) * H) : dY;
            const size_t tap_bytes = static_cast<size_t>(tap_T) * H * sizeof(__nv_bfloat16);
            for (int tp = 0; tp < 5; ++tp) {
                if (tap_layers[tp] + 1 == s.n_layers) {
                    OPTC_CK(cudaMemcpyAsync(
                        dTapBuf + static_cast<size_t>(tp) * tap_T * H,
                        tap_src, tap_bytes, cudaMemcpyDeviceToDevice, st_main));
                }
            }
        }
        enqueue_lm_head_and_sample(dY, dPosIds, T, use_dev_sampler, (B_br == 1 && L_br > 1) ? 1 : 0, argmax_only);
    }

    // Capture a Multi-Branch Read-Only Speculative Verify Dual-Stream CUDA Graph keyed by `(B_br << 8) | L_br`!
    void capture_branch_verify_graph(int B_br, int L_br) {
        const int T_g = B_br * L_br;
        if (B_br < 1 || L_br < 1 || T_g > spec_T_cap || T_g > max_batch_cap) return;
        ensure_fixed_origin_gdn();
        const int gkey = (B_br << 8) | L_br;
        if (branch_verify_graphs.count(gkey)) {
            cudaGraphExecDestroy(branch_verify_graphs[gkey]);
            branch_verify_graphs.erase(gkey);
        }
        if (branch_verify_argmax_graphs.count(gkey)) {
            cudaGraphExecDestroy(branch_verify_argmax_graphs[gkey]);
            branch_verify_argmax_graphs.erase(gkey);
        }
        wait_prefix_d2h_host();
        OPTC_CK(cudaStreamSynchronize(st_main));
        cudaGraph_t graph = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
        enqueue_forward_body_branches(B_br, L_br, /*use_dev_sampler=*/true);
        OPTC_CK(cudaStreamEndCapture(st_main, &graph));

        cudaGraphExec_t exec = nullptr;
        OPTC_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(graph));
        branch_verify_graphs[gkey] = exec;
        branch_verify_graph_sample[gkey] = current_sample_key();
        branch_verify_graph_mapped[gkey] = want_mapped_out(T_g);
        if (can_use_lmhead_tc(T_g)) {
            cudaGraph_t graph_am = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
            enqueue_forward_body_branches(B_br, L_br, /*use_dev_sampler=*/false, /*argmax_only=*/true);
            OPTC_CK(cudaStreamEndCapture(st_main, &graph_am));
            cudaGraphExec_t exec_am = nullptr;
            OPTC_CK(cudaGraphInstantiate(&exec_am, graph_am, nullptr, nullptr, 0));
            OPTC_CK(cudaGraphDestroy(graph_am));
            branch_verify_argmax_graphs[gkey] = exec_am;
        }
        OPTC_CK(cudaStreamSynchronize(st_main));
    }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    // Wave Z5 (VSM #7): Allocate 1 `cudaGraphConditionalHandle` per QSA slot for short-ctx `If(pos + T > idx_budget)`
    QsaIdxCondHandleArray create_qsa_idx_cond_handles(cudaGraph_t root_gr, int T) {
        QsaIdxCondHandleArray arr{};
        const int n_qsa = static_cast<int>(qsa_layer_of_slot.size());
        // Skip for `k4v4_only_kv && T >= 32` because `qsa_k4v4_tail_sparse_prefill_tc_kernel` reads `sparse_blocks`
        // unconditionally when `sparse_blocks != nullptr` (unlike `tail_decode` and all K8V8 kernels which check `causal_len > 4*B`).
        if (use_qsa_dsa_graph_if && !canonical_prefix_invariant && !cold_kv_enabled && !use_lsa_indexer &&
            !(k4v4_only_kv && qsa_k4v4_tail_pages > 0 && T >= 32) &&
            n_qsa > 0 && n_qsa <= kMaxQsaIdxIfHandles && st_if_cap != nullptr && !qsa_idx_K_raw.empty()) {
            arr.count = n_qsa;
            for (int q = 0; q < arr.count; ++q) {
                OPTC_CK(cudaGraphConditionalHandleCreate(&arr.h[q], root_gr, 0u, cudaGraphCondAssignDefault));
            }
        }
        return arr;
    }

    void populate_pending_qsa_idx_ifs(const std::vector<PendingQsaIdxIfCapture>& pending) {
        if (pending.empty()) return;
        const auto& s = rt.shape;
        const size_t qi8_stride = static_cast<size_t>(s.idx_n_heads) * (s.idx_head_dim >> 2);
        for (const auto& item : pending) {
            const auto& lw = layers[item.li];
            const int qi = item.qi;
            cudaGraph_t cap_out = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(
                st_if_cap, item.body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            for (int idx_off = item.t_idx_start; idx_off < item.T; idx_off += item.idx_chunk_T) {
                const int tc = std::min(item.idx_chunk_T, item.T - idx_off);
                const int32_t* qi8_p = dIdxQi8 + static_cast<size_t>(idx_off) * qi8_stride;
                const float*   qsc_p = dIdxQsc + static_cast<size_t>(idx_off) * s.idx_n_heads;
                const int32_t* pos_p = dPosIds + idx_off;
                int32_t*       sb_p  = dSparseBlocks + static_cast<size_t>(idx_off) * item.B_budget;
                if (item.use_fp16_qsa) {
                    __half* scores_h = reinterpret_cast<__half*>(dIdxScores);
                    if (item.eff_idx_group == 2) {
                        if (use_defect_kidx_z2) {
                            const int T_grp = (tc + 1) / 2;
                            kernels::launch_qsa_pool_idx_q<2>(
                                qi8_p, qsc_p, pos_p,
                                rt.scratch.qsa_idx_q_i8_grp, rt.scratch.qsa_idx_q_sc_grp, rt.scratch.qsa_idx_pos_grp,
                                tc, /*pool_mode=*/0, s.idx_head_dim, st_if_cap);
                            const int32_t* d_pos_last = (rt.scratch.qsa_idx_pos_grp != nullptr)
                                ? (rt.scratch.qsa_idx_pos_grp + (T_grp - 1)) : (pos_p + (tc - 1));
                            kernels::launch_qsa_rows_defect_z2<true>(
                                rt.scratch.qsa_idx_q_i8_grp, rt.scratch.qsa_idx_q_sc_grp,
                                qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                scores_h, T_grp, item.nb_use, 170, st_if_cap, d_pos_last);
                            kernels::launch_qsa_indexer_topk_blocks_grouped_fp16_2pass<2>(
                                scores_h, pos_p, sb_p, tc, item.nb_use, item.B_budget, st_if_cap, item.need_sorted_topk);
                        } else {
                            kernels::launch_qsa_grouped_indexer_topk_fp16<2>(
                                qi8_p, qsc_p, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], pos_p,
                                rt.scratch.qsa_idx_q_i8_grp, rt.scratch.qsa_idx_q_sc_grp, rt.scratch.qsa_idx_pos_grp,
                                scores_h, sb_p, tc, item.nb_use, item.B_budget,
                                /*pool_mode=*/0, s.idx_head_dim, st_if_cap, item.need_sorted_topk, use_w5a_idx_v3);
                        }
                    } else if (item.eff_idx_group == 4) {
                        if (use_defect_kidx_z2) {
                            const int T_grp = (tc + 3) / 4;
                            kernels::launch_qsa_pool_idx_q<4>(
                                qi8_p, qsc_p, pos_p,
                                rt.scratch.qsa_idx_q_i8_grp, rt.scratch.qsa_idx_q_sc_grp, rt.scratch.qsa_idx_pos_grp,
                                tc, /*pool_mode=*/0, s.idx_head_dim, st_if_cap);
                            const int32_t* d_pos_last = (rt.scratch.qsa_idx_pos_grp != nullptr)
                                ? (rt.scratch.qsa_idx_pos_grp + (T_grp - 1)) : (pos_p + (tc - 1));
                            kernels::launch_qsa_rows_defect_z2<true>(
                                rt.scratch.qsa_idx_q_i8_grp, rt.scratch.qsa_idx_q_sc_grp,
                                qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                scores_h, T_grp, item.nb_use, 170, st_if_cap, d_pos_last);
                            kernels::launch_qsa_indexer_topk_blocks_grouped_fp16_2pass<4>(
                                scores_h, pos_p, sb_p, tc, item.nb_use, item.B_budget, st_if_cap, item.need_sorted_topk);
                        } else {
                            kernels::launch_qsa_grouped_indexer_topk_fp16<4>(
                                qi8_p, qsc_p, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], pos_p,
                                rt.scratch.qsa_idx_q_i8_grp, rt.scratch.qsa_idx_q_sc_grp, rt.scratch.qsa_idx_pos_grp,
                                scores_h, sb_p, tc, item.nb_use, item.B_budget,
                                /*pool_mode=*/0, s.idx_head_dim, st_if_cap, item.need_sorted_topk, use_w5a_idx_v3);
                        }
                    } else {
                        if (use_defect_kidx_z2) {
                            kernels::launch_qsa_rows_defect_z2<true>(
                                qi8_p, qsc_p, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                scores_h, tc, item.nb_use, 170, st_if_cap, pos_p + (tc - 1));
                        } else if (use_w5a_idx_v3) {
                            kernels::launch_qsa_rows_int8_fp16_v3(
                                qi8_p, qsc_p, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                scores_h, tc, item.nb_use, s.idx_head_dim, st_if_cap, pos_p + (tc - 1));
                        } else {
                            kernels::launch_qsa_rows_int8_fp16(
                                qi8_p, qsc_p, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                scores_h, tc, item.nb_use, s.idx_head_dim, st_if_cap, pos_p + (tc - 1));
                        }
                        if (item.T > 1) {
                            qsa_indexer_fix_self_block_score_fp16_kernel<128, 64><<<tc, 128, 0, st_if_cap>>>(
                                qsa_idx_K_raw[qi], lw.qsa_idx_kn, pos_p, qi8_p, qsc_p,
                                scores_h, tc, s.idx_n_heads, item.nb_use, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                        }
                        kernels::launch_qsa_indexer_topk_blocks_fp16_2pass(
                            scores_h, pos_p, sb_p, tc, item.nb_use, item.B_budget, st_if_cap, item.need_sorted_topk);
                    }
                } else {
                    if (use_defect_kidx_z2) {
                        kernels::launch_qsa_rows_defect_z2<false>(
                            qi8_p, qsc_p, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                            dIdxScores, tc, item.nb_use, 170, st_if_cap, pos_p + (tc - 1));
                    } else {
                        kernels::launch_qsa_rows_int8(
                            qi8_p, qsc_p, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                            dIdxScores, tc, item.nb_use, s.idx_head_dim, 170, st_if_cap, pos_p + (tc - 1));
                    }
                    if (item.T > 1) {
                        kernels::qsa_indexer_fix_self_block_score_kernel<128, 64><<<tc, 128, 0, st_if_cap>>>(
                            qsa_idx_K_raw[qi], lw.qsa_idx_kn, pos_p, qi8_p, qsc_p,
                            dIdxScores, tc, s.idx_n_heads, item.nb_use, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                    }
                    kernels::launch_qsa_indexer_topk_blocks(
                        dIdxScores, pos_p, sb_p, tc, item.nb_use, item.B_budget, st_if_cap,
                        idx_topk_ws.d_hist ? &idx_topk_ws : nullptr, item.need_sorted_topk);
                }
            }
            OPTC_CK(cudaStreamEndCapture(st_if_cap, &cap_out));
        }
    }
#endif

    // Capture a Read-Only Speculative Verify Dual-Stream CUDA Graph for fixed batch size T_g (Zero-Replay!)
    void capture_spec_verify_graph(int T_g) {
        if (T_g < 1 || T_g > spec_T_cap) return;
        ensure_fixed_origin_gdn();
        if (spec_verify_graphs.count(T_g)) {
            cudaGraphExecDestroy(spec_verify_graphs[T_g]);
            spec_verify_graphs.erase(T_g);
        }
        if (spec_verify_argmax_graphs.count(T_g)) {
            cudaGraphExecDestroy(spec_verify_argmax_graphs[T_g]);
            spec_verify_argmax_graphs.erase(T_g);
        }
        if (spec_verify_sampled_graphs.count(T_g)) {
            cudaGraphExecDestroy(spec_verify_sampled_graphs[T_g]);
            spec_verify_sampled_graphs.erase(T_g);
        }
        spec_verify_graph_mapped_in_bytes.erase(T_g);
        spec_verify_graph_l0_overlap_ple.erase(T_g);
        wait_prefix_d2h_host();
        OPTC_CK(cudaStreamSynchronize(st_main));

        auto capture_verify_variant = [&](bool use_dev_samp, bool argmax_only, bool extract_dist) -> cudaGraphExec_t {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            OPTC_CK(cudaGraphCreate(&graph, 0));
            const auto idx_handles = create_qsa_idx_cond_handles(graph, T_g);
            std::vector<PendingQsaIdxIfCapture> pending_ifs;
            cudaGraph_t cap_out = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(st_main, graph, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
            enqueue_forward_body(T_g, false, /*spec_read_only=*/true, /*logits_last_only=*/false,
                                 use_dev_samp, argmax_only, /*skip_head=*/false, extract_dist, /*chain_slot=*/-1,
                                 (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs);
            OPTC_CK(cudaStreamEndCapture(st_main, &cap_out));
            populate_pending_qsa_idx_ifs(pending_ifs);
#else
            OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
            enqueue_forward_body(T_g, false, /*spec_read_only=*/true, /*logits_last_only=*/false,
                                 use_dev_samp, argmax_only, /*skip_head=*/false, extract_dist);
            OPTC_CK(cudaStreamEndCapture(st_main, &graph));
#endif
            OPTC_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            OPTC_CK(cudaGraphDestroy(graph));
            return exec;
        };

        spec_verify_graphs[T_g] = capture_verify_variant(/*use_dev_samp=*/true, /*argmax_only=*/false, /*extract_dist=*/false);
        spec_verify_graph_sample[T_g] = current_sample_key();
        spec_verify_graph_mapped[T_g] = want_mapped_out(T_g);
        spec_verify_graph_mapped_in_bytes[T_g] = last_captured_mapped_in_bytes;
        spec_verify_graph_l0_overlap_ple[T_g]  = last_captured_l0_overlap_ple;
        if (can_use_lmhead_tc(T_g)) {
            spec_verify_argmax_graphs[T_g] = capture_verify_variant(/*use_dev_samp=*/false, /*argmax_only=*/true, /*extract_dist=*/false);
        }
        if (T_g <= 64 && (d_topk_dist_mapped != nullptr || d_topk_dist_fallback != nullptr)) {
            spec_verify_sampled_graphs[T_g] = capture_verify_variant(/*use_dev_samp=*/true, /*argmax_only=*/false, /*extract_dist=*/true);
        }
        OPTC_CK(cudaStreamSynchronize(st_main));
    }

    // Capture a full Dual-Stream CUDA Graph for fixed batch size T_g (e.g. T=1, T=8, T=12)!
    void capture_decode_graph(int T_g) {
        ensure_fixed_origin_gdn();
        if (decode_graphs.count(T_g)) {
            cudaGraphExecDestroy(decode_graphs[T_g]);
            decode_graphs.erase(T_g);
            decode_graph_mapped_in_bytes.erase(T_g);
            decode_graph_l0_overlap_ple.erase(T_g);
        }
        // Save/restore state around capture warmup so capture never pollutes live state!
        wait_prefix_d2h_host();
        int saved_pos = save_spec_state_gpu();
        OPTC_CK(cudaStreamSynchronize(st_main));

        cudaGraph_t graph = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        OPTC_CK(cudaGraphCreate(&graph, 0));
        const auto idx_handles = create_qsa_idx_cond_handles(graph, T_g);
        std::vector<PendingQsaIdxIfCapture> pending_ifs;
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(st_main, graph, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
        enqueue_forward_body(T_g, false, /*spec_read_only=*/false, /*logits_last_only=*/false, /*use_dev_sampler=*/true,
                             /*argmax_only=*/false, /*skip_head=*/false, /*extract_dist=*/false, /*chain_slot=*/-1,
                             (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs);
        OPTC_CK(cudaStreamEndCapture(st_main, &cap_out));
        populate_pending_qsa_idx_ifs(pending_ifs);
#else
        OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
        enqueue_forward_body(T_g, false, /*spec_read_only=*/false, /*logits_last_only=*/false, /*use_dev_sampler=*/true);
        OPTC_CK(cudaStreamEndCapture(st_main, &graph));
#endif

        cudaGraphExec_t exec = nullptr;
        OPTC_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(graph));
        decode_graphs[T_g] = exec;
        decode_graph_sample[T_g] = current_sample_key();
        decode_graph_mapped[T_g] = want_mapped_out(T_g);
        decode_graph_mapped_in_bytes[T_g] = last_captured_mapped_in_bytes;
        decode_graph_l0_overlap_ple[T_g] = last_captured_l0_overlap_ple;

        restore_spec_state_gpu(saved_pos);
        OPTC_CK(cudaStreamSynchronize(st_main));

        // Automatically capture Depth-2 Self-Chained Conditional graphs for T_g == 1 (Wave Z4b W-1)!
        if (T_g == 1) {
            capture_decode_chain_graphs();
        }
        // Automatically capture matching Read-Only Speculative Verify graph for T_g >= 2!
        if (T_g >= 2 && T_g <= spec_T_cap) {
            capture_spec_verify_graph(T_g);
        }
    }

    // Wave Z4b (W-1v2): Capture Single-Launch `cudaGraphCondTypeWhile` `decode_graph_while` for T=1!
    // ONE `cudaGraphLaunch` executes up to `z4b_chain_chunk_steps_` (default 128, ~280 ms << 2s WDDM TDR)
    // tokens on GPU with ZERO inter-graph WDDM launch boundaries and ZERO per-token CPU `cudaGraphLaunch` calls!
    void capture_decode_chain_graphs() {
        free_decode_chain_graphs();
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        if (!can_use_z4b_chain_decode()) return;
        wait_prefix_d2h_host();
        int saved_pos = save_spec_state_gpu();
        OPTC_CK(cudaStreamSynchronize(st_main));

        const bool uses_ple_wait = (ple.enabled && ple.embed_table == nullptr && host_ple && host_ple->is_loaded());
        bool ok = false;
        cudaGraph_t root_g = nullptr;
        if (cudaGraphCreate(&root_g, 0) == cudaSuccess) {
            cudaGraphConditionalHandle wh = 0;
            if (cudaGraphConditionalHandleCreate(&wh, root_g, 1u, cudaGraphCondAssignDefault) == cudaSuccess) {
                const auto idx_handles = create_qsa_idx_cond_handles(root_g, 1);
                std::vector<PendingQsaIdxIfCapture> pending_ifs;
                cudaGraphNode_t cond_node = nullptr;
                cudaGraphNodeParams cond_np{};
                std::memset(&cond_np, 0, sizeof(cond_np));
                cond_np.type               = cudaGraphNodeTypeConditional;
                cond_np.conditional.handle = wh;
                cond_np.conditional.type   = cudaGraphCondTypeWhile;
                cond_np.conditional.size   = 1;
                if (cudaGraphAddNode(&cond_node, root_g, nullptr, nullptr, 0, &cond_np) == cudaSuccess) {
                    cudaGraph_t body_g = cond_np.conditional.phGraph_out[0];
                    if (cudaStreamBeginCaptureToGraph(st_main, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                        enqueue_forward_body(1, false, /*spec_read_only=*/false, /*logits_last_only=*/false,
                                             /*use_dev_sampler=*/true, /*argmax_only=*/false, /*skip_head=*/false,
                                             /*extract_dist=*/false, /*chain_slot=*/0,
                                             (idx_handles.count > 0) ? &idx_handles : nullptr, &pending_ifs);
                        kernels::chain_while_epilogue_kernel<<<1, 1, 0, st_main>>>(
                            rt.scratch.out_tokens, dTokIn_dec, dPosIds_dec, d_chain_ctrl,
                            d_chain_io_mapped->out_ring, &d_chain_io_mapped->host_cancel, wh);
                        cudaGraph_t cap_out = nullptr;
                        if (cudaStreamEndCapture(st_main, &cap_out) == cudaSuccess) {
                            populate_pending_qsa_idx_ifs(pending_ifs);
                            cudaGraphExec_t exec = nullptr;
                            if (cudaGraphInstantiate(&exec, root_g, nullptr, nullptr, 0) == cudaSuccess) {
                                decode_graph_while = exec;
                                ok = true;
                            }
                        }
                    }
                }
            }
            cudaGraphDestroy(root_g);
        }
        restore_spec_state_gpu(saved_pos);
        OPTC_CK(cudaStreamSynchronize(st_main));
        if (ok) {
            decode_graph_chain_ready = true;
            decode_graph_chain_uses_ple_wait = uses_ple_wait;
        } else {
            free_decode_chain_graphs();
        }
#endif
    }

    // Bucket B Strike 1: When request sampling params differ from the captured CUDA Graph (e.g. greedy graph + temp>0),
    // keep the full 40L CUDA Graph speed and re-run ONLY the lightweight 29 us sampler on already-computed rt.scratch.logits!
    void maybe_resample_after_graph(const GraphSampleKey& captured, int T) {
        if (captured == current_sample_key()) return;
        const int V = rt.shape.vocab_size;
        int32_t* out_tok_dst = select_out_tokens(T);
        if (sample_temperature > 0.0f && sample_top_k > 1) {
            const float eff_rep_pen = (sample_repetition_penalty > 0.0f && sample_repetition_penalty != 1.0f)
                                    ? sample_repetition_penalty : 0.0f;
            if (sample_top_k > kernels::kMaxGumbelTopK) {
                const int eff_k64 = std::min(sample_top_k, kernels::kSamplerMaxTopK);
                kernels::launch_sample_radix_topk64(
                    rt.scratch.logits, rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                    dPosIds, out_tok_dst, T, V, eff_k64, sample_temperature, sample_top_p, sample_min_p, sample_seed, st_main,
                    dTokenCounts, dTokIn, sample_presence_penalty, sample_frequency_penalty, /*apply_batch_pen=*/T > 1 ? 1 : 0, eff_rep_pen);
            } else {
                const int eff_k = std::min(sample_top_k, kernels::kMaxGumbelTopK);
                kernels::launch_sample_top20_gumbel_248k(
                    rt.scratch.logits, rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                    dPosIds, out_tok_dst, T, V, eff_k, sample_temperature, sample_top_p, sample_seed, st_main,
                    dTokenCounts, dTokIn, sample_presence_penalty, sample_frequency_penalty, /*apply_batch_pen=*/T > 1 ? 1 : 0, sample_min_p, eff_rep_pen);
            }
        } else {
            kernels::launch_argmax_248k(
                rt.scratch.logits, rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx,
                out_tok_dst, T, V, st_main);
        }
    }

    void launch_host_ple_dequant_layer1(int T_ple) {
        if (use_ple_vram_cache_for(T_ple)) {
            kernels::launch_ple_dequant_fp8_vram_cache(
                host_ple->vram_cache().device_cache(),
                d_ple_slot_idx, d_ple_miss_fp8, d_ple_promote_slot,
                host_ple->params().weight_scale, dPleIn, T_ple, st_main);
        } else {
            kernels::launch_ple_dequant(
                dPleRaw, host_ple->is_int4(), host_ple->params().weight_scale, dPleIn, T_ple, st_main);
        }
    }

    void ensure_ple_prefetch_worker() {
        std::lock_guard<std::mutex> lk(ple_prefetch_.mu);
        if (ple_prefetch_.worker.joinable()) return;
        int dev = 0;
        cudaGetDevice(&dev);
        ple_prefetch_.device_id = dev;
        ple_prefetch_.stop = false;
        ple_prefetch_.worker = std::thread([this, dev]() {
            cudaSetDevice(dev);
            for (;;) {
                const int32_t* toks_ptr = nullptr;
                int T_job = 0;
                PleNgramHistory hist_job{};
                uint8_t* dst_job = nullptr;
                cudaEvent_t wait_ev_job = nullptr;
                const HostPleStore* store_job = nullptr;
                {
                    std::unique_lock<std::mutex> wlk(ple_prefetch_.mu);
                    ple_prefetch_.cv_work.wait(wlk, [&]() {
                        return ple_prefetch_.stop || ple_prefetch_.active;
                    });
                    if (ple_prefetch_.stop && !ple_prefetch_.active) break;
                    toks_ptr    = ple_prefetch_.tokens.data();
                    T_job       = ple_prefetch_.T;
                    hist_job    = ple_prefetch_.history;
                    dst_job     = ple_prefetch_.dst;
                    wait_ev_job = ple_prefetch_.wait_ev;
                    store_job   = host_ple.get();
                }
                std::exception_ptr job_ex = nullptr;
                try {
                    if (wait_ev_job != nullptr) {
                        OPTC_CK(cudaEventSynchronize(wait_ev_job));
                    }
                    if (store_job != nullptr && dst_job != nullptr && T_job > 0) {
                        store_job->gather_tokens(toks_ptr, T_job, hist_job, dst_job);
                    }
                } catch (...) {
                    job_ex = std::current_exception();
                }
                {
                    std::lock_guard<std::mutex> dlk(ple_prefetch_.mu);
                    ple_prefetch_.active = false;
                    ple_prefetch_.ready  = (job_ex == nullptr);
                    ple_prefetch_.ex     = job_ex;
                }
                ple_prefetch_.cv_done.notify_all();
            }
        });
    }

    void stop_ple_prefetch_worker() noexcept {
        std::thread to_join;
        {
            std::unique_lock<std::mutex> lk(ple_prefetch_.mu);
            ple_prefetch_.cv_done.wait(lk, [&]() { return !ple_prefetch_.active; });
            ple_prefetch_.ready = false;
            ple_prefetch_.ex    = nullptr;
            ple_prefetch_.stop  = true;
            to_join = std::move(ple_prefetch_.worker);
        }
        ple_prefetch_.cv_work.notify_all();
        if (to_join.joinable()) to_join.join();
    }

    void invalidate_prefill_ple_prefetch() {
        if (!prefill_ple_io_dirty_ && !ple_prefetch_.worker.joinable()) return;
        std::unique_lock<std::mutex> lk(ple_prefetch_.mu);
        ple_prefetch_.cv_done.wait(lk, [&]() { return !ple_prefetch_.active; });
        ple_prefetch_.ready = false;
        ple_prefetch_.T     = 0;
        ple_prefetch_.ex    = nullptr;
    }

    void launch_ple_prefetch_job(int slot, const int32_t* tokens, int T, const PleNgramHistory& hist) {
        if (tokens == nullptr || T <= 0 || !host_ple || !host_ple->is_loaded() || !h_ple_raw_pinned_buf[slot]) {
            return;
        }
        cudaEvent_t wait_ev = nullptr;
        if (prefill_ple_h2d_pending[slot]) {
            const cudaError_t q = cudaEventQuery(ev_ple_done[slot]);
            if (q == cudaErrorNotReady) {
                wait_ev = ev_ple_done[slot];
            } else if (q != cudaSuccess) {
                OPTC_CK(q);
            }
            prefill_ple_h2d_pending[slot] = false;
        }
        ensure_ple_prefetch_worker();
        {
            std::unique_lock<std::mutex> lk(ple_prefetch_.mu);
            ple_prefetch_.cv_done.wait(lk, [&]() { return !ple_prefetch_.active; });
            ple_prefetch_.slot    = slot;
            ple_prefetch_.T       = T;
            ple_prefetch_.history = hist;
            ple_prefetch_.tokens.assign(tokens, tokens + T);
            ple_prefetch_.dst     = h_ple_raw_pinned_buf[slot];
            ple_prefetch_.wait_ev = wait_ev;
            ple_prefetch_.ready   = false;
            ple_prefetch_.ex      = nullptr;
            ple_prefetch_.active  = true;
        }
        prefill_ple_io_dirty_ = true;
        ple_prefetch_.cv_work.notify_one();
    }

    // Wave P1: Public async CPU DF11 PLE prefetch for the NEXT prefill chunk into the idle pinned buffer slot.
    // 100% pure CPU DF11 decode into h_ple_raw_pinned_buf[next_slot]; zero VRAM cache or CUDA stream mutation!
    void prefetch_next_prefill_ple_async(
        const int32_t* next_tokens,
        int next_T,
        const PleNgramHistory* hist_override = nullptr
    ) {
        if (!use_ple_prefill_async || !use_prefill_skip_head || next_tokens == nullptr || next_T <= 0 ||
            next_T > max_batch_cap || !ple.enabled || ple.embed_table != nullptr ||
            !host_ple || !host_ple->is_loaded() || use_ple_vram_cache_for(next_T) ||
            !dPleRaw || !h_ple_raw_pinned_buf[0] || !h_ple_raw_pinned_buf[1]) {
            return;
        }
        const int target_slot = prefill_io_slot & 1;
        const PleNgramHistory h = (hist_override != nullptr) ? *hist_override : ple_history;
        launch_ple_prefetch_job(target_slot, next_tokens, next_T, h);
    }

    void prefetch_next_prefill_ple_async(const std::vector<int32_t>& next_tokens) {
        if (next_tokens.empty()) return;
        prefetch_next_prefill_ple_async(next_tokens.data(), static_cast<int>(next_tokens.size()));
    }

    void finish_pending_prefill_ple_upload_for_layer1() {
        const auto pending = pending_prefill_ple_upload_;
        pending_prefill_ple_upload_.active = false;
        if (!pending.active) return;

        std::exception_ptr job_ex = nullptr;
        {
            std::unique_lock<std::mutex> lk(ple_prefetch_.mu);
            ple_prefetch_.cv_done.wait(lk, [&]() { return !ple_prefetch_.active; });
            job_ex = ple_prefetch_.ex;
            ple_prefetch_.ex    = nullptr;
            ple_prefetch_.ready = false;
        }
        if (job_ex) {
            lookahead_prefill_ple_.pending = false;
            std::rethrow_exception(job_ex);
        }

        if (prefill_ple_consumed_pending) {
            OPTC_CK(cudaStreamWaitEvent(st_ple_h2d, ev_ple_consumed, 0));
        }
        OPTC_CK(cudaMemcpyAsync(
            dPleRaw, h_ple_raw_pinned_buf[pending.slot],
            static_cast<size_t>(pending.T) * host_ple->token_bytes(),
            cudaMemcpyHostToDevice, st_ple_h2d));
        OPTC_CK(cudaEventRecord(ev_ple_h2d_ready, st_ple_h2d));
        OPTC_CK(cudaEventRecord(ev_ple_done[pending.slot], st_ple_h2d));
        prefill_ple_h2d_pending[pending.slot] = true;
        prefill_ple_io_dirty_ = true;
        OPTC_CK(cudaStreamWaitEvent(st_main, ev_ple_h2d_ready, 0));

        if (pending.next_tokens != nullptr && pending.next_T > 0 &&
            pending.next_T <= max_batch_cap && !use_ple_vram_cache_for(pending.next_T)) {
            lookahead_prefill_ple_.pending     = true;
            lookahead_prefill_ple_.target_slot = pending.slot ^ 1;
            lookahead_prefill_ple_.tokens      = pending.next_tokens;
            lookahead_prefill_ple_.T           = pending.next_T;
            lookahead_prefill_ple_.hist        = pending.next_hist;
        } else {
            lookahead_prefill_ple_.pending = false;
        }
    }

    void maybe_launch_lookahead_prefill_ple_after_layer1() {
        if (!lookahead_prefill_ple_.pending) return;
        const auto req = lookahead_prefill_ple_;
        lookahead_prefill_ple_.pending = false;
        launch_ple_prefetch_job(req.target_slot, req.tokens, req.T, req.hist);
    }

    void sync_pending_prefill_ple_io() {
        if (!prefill_ple_io_dirty_) return;
        invalidate_prefill_ple_prefetch();
        for (int s = 0; s < 2; ++s) {
            if (prefill_io_pending[s]) {
                OPTC_CK(cudaEventSynchronize(ev_io_done[s]));
                prefill_io_pending[s] = false;
            }
            if (prefill_ple_h2d_pending[s]) {
                OPTC_CK(cudaEventSynchronize(ev_ple_done[s]));
                prefill_ple_h2d_pending[s] = false;
            }
        }
        if (prefill_ple_consumed_pending) {
            OPTC_CK(cudaEventSynchronize(ev_ple_consumed));
            prefill_ple_consumed_pending = false;
        }
        prefill_ple_io_dirty_ = false;
    }

    void gather_host_ple_raw_with_anchor_prefetch(
        const int32_t* tokens, int T, uint8_t* dst, bool allow_anchor_prefetch
    ) {
        if (T <= 0 || !host_ple || !host_ple->is_loaded()) return;
        const bool hit_prefetch = allow_anchor_prefetch && prefetched_anchor_valid
                               && tokens[0] == prefetched_anchor_tok
                               && ple_history == prefetched_anchor_hist;
        invalidate_anchor_ple_prefetch();
        if (hit_prefetch) {
            const size_t tok_bytes = host_ple->token_bytes();
            std::memcpy(dst, prefetched_anchor_raw.data(), tok_bytes);
            if (T > 1) {
                const PleNgramHistory h1 = ple_history.advanced(&tokens[0], 1, host_ple->params().eos);
                host_ple->gather_tokens(tokens + 1, T - 1, h1, dst + tok_bytes);
            }
        } else {
            host_ple->gather_tokens(tokens, T, ple_history, dst);
        }
    }

    void upload_host_ple_vram_cache_seq(
        const int32_t* tokens, int T, bool advance_history, bool allow_anchor_prefetch
    ) {
        if (T <= 0 || !use_ple_vram_cache_for(T)) return;
        sync_pending_prefill_ple_io();
        const bool hit_prefetch = allow_anchor_prefetch && prefetched_anchor_valid
                               && tokens[0] == prefetched_anchor_tok
                               && ple_history == prefetched_anchor_hist;
        const uint16_t miss_mask = hit_prefetch ? prefetched_anchor_miss_mask : 0;
        invalidate_anchor_ple_prefetch();

        int n_misses = 0;
        host_ple->gather_with_vram_cache(
            tokens, T, ple_history,
            PleVramCachePlan{h_ple_slot_idx, h_ple_promote_slot},
            h_ple_miss_fp8, &n_misses,
            hit_prefetch ? prefetched_anchor_raw.data() : nullptr,
            miss_mask);
        host_ple->vram_cache().async_h2d_upload(
            T * kPleNgramHeads, n_misses,
            h_ple_slot_idx, h_ple_promote_slot, h_ple_miss_fp8,
            d_ple_slot_idx, d_ple_promote_slot, d_ple_miss_fp8,
            st_main);
        if (advance_history) {
            ple_history = ple_history.advanced(tokens, T, host_ple->params().eos);
        }
    }

    void upload_host_ple_vram_cache_branches(
        const std::vector<std::vector<int32_t>>& branches, int B_br, int L_br
    ) {
        const int T = B_br * L_br;
        if (T <= 0 || !use_ple_vram_cache_for(T)) return;
        sync_pending_prefill_ple_io();
        invalidate_anchor_ple_prefetch();
        std::vector<uint64_t> ids(static_cast<size_t>(T) * kPleNgramHeads);
        for (int b = 0; b < B_br; ++b) {
            ple_ngram_row_ids(
                host_ple->params(), branches[b].data(), L_br, ple_history,
                ids.data() + static_cast<size_t>(b * L_br) * kPleNgramHeads);
        }
        int n_misses = 0;
        host_ple->gather_row_ids_with_vram_cache(
            ids.data(), T * kPleNgramHeads,
            h_ple_slot_idx, h_ple_promote_slot, h_ple_miss_fp8, &n_misses);
        host_ple->vram_cache().async_h2d_upload(
            T * kPleNgramHeads, n_misses,
            h_ple_slot_idx, h_ple_promote_slot, h_ple_miss_fp8,
            d_ple_slot_idx, d_ple_promote_slot, d_ple_miss_fp8,
            st_main);
    }

    void gather_host_ple_raw_tree_with_anchor_prefetch(
        const int32_t* tokens, const int32_t* parents, int T_valid, int T_run, uint8_t* dst, bool allow_anchor_prefetch
    ) {
        if (T_valid <= 0 || !host_ple || !host_ple->is_loaded()) return;
        const bool hit_prefetch = allow_anchor_prefetch && prefetched_anchor_valid
                               && tokens[0] == prefetched_anchor_tok
                               && ple_history == prefetched_anchor_hist;
        invalidate_anchor_ple_prefetch();
        host_ple->gather_tokens_tree(
            tokens, parents, T_valid, ple_history, dst,
            hit_prefetch ? prefetched_anchor_raw.data() : nullptr);
        const size_t tok_bytes = host_ple->token_bytes();
        for (int t = T_valid; t < T_run; ++t) {
            std::memcpy(dst + static_cast<size_t>(t) * tok_bytes, dst, tok_bytes);
        }
    }

    void upload_host_ple_vram_cache_tree(
        const int32_t* tokens, const int32_t* parents, int T_valid, int T_run, bool allow_anchor_prefetch = false
    ) {
        if (T_run <= 0 || !use_ple_vram_cache_for(T_run)) return;
        sync_pending_prefill_ple_io();
        const bool hit_prefetch = allow_anchor_prefetch && prefetched_anchor_valid
                               && tokens[0] == prefetched_anchor_tok
                               && ple_history == prefetched_anchor_hist;
        const uint16_t miss_mask = hit_prefetch ? prefetched_anchor_miss_mask : 0;
        invalidate_anchor_ple_prefetch();
        int n_misses = 0;
        host_ple->gather_tree_with_vram_cache(
            tokens, parents, T_valid, ple_history,
            PleVramCachePlan{h_ple_slot_idx, h_ple_promote_slot},
            h_ple_miss_fp8, &n_misses, T_run,
            hit_prefetch ? prefetched_anchor_raw.data() : nullptr,
            miss_mask);
        host_ple->vram_cache().async_h2d_upload(
            T_run * kPleNgramHeads, n_misses,
            h_ple_slot_idx, h_ple_promote_slot, h_ple_miss_fp8,
            d_ple_slot_idx, d_ple_promote_slot, d_ple_miss_fp8,
            st_main);
    }

    void prepare_host_ple_step(const int32_t* tokens, int T, bool advance_history = true, bool allow_anchor_prefetch = false) {
        if (use_ple_vram_cache_for(T)) {
            upload_host_ple_vram_cache_seq(tokens, T, advance_history, allow_anchor_prefetch);
            return;
        }
        if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
            sync_pending_prefill_ple_io();
            gather_host_ple_raw_with_anchor_prefetch(tokens, T, h_ple_raw_pinned, allow_anchor_prefetch);
            OPTC_CK(cudaMemcpyAsync(
                dPleRaw, h_ple_raw_pinned,
                static_cast<size_t>(T) * host_ple->token_bytes(),
                cudaMemcpyHostToDevice, st_main));
            if (advance_history) {
                ple_history = ple_history.advanced(tokens, T, host_ple->params().eos);
            }
        }
    }

    // Zero-Replay Read-Only Speculative Verify: runs T tokens WITHOUT mutating gdn_S, gdn_conv, dPleConvState, ple_history, or cur_pos!
    // Must be followed by `commit_spec_state_prefix(1 + n_acc, T, tokens.data())`!
    std::vector<int32_t> forward_tokens_spec_verify(const std::vector<int32_t>& tokens) {
        wait_pending_commit_on(st_main);
        const int T = static_cast<int>(tokens.size());
        check_token_bounds(T, "forward_tokens_spec_verify", spec_T_cap);
        PrefillTokPosGuard tok_pos_guard(this, T > 64);
        note_kv_high_water(cur_pos + T);
        ensure_fixed_origin_gdn();
        auto git = spec_verify_graphs.find(T);
        const auto oit_z5 = (git != spec_verify_graphs.end()) ? spec_verify_graph_l0_overlap_ple.find(T) : spec_verify_graph_l0_overlap_ple.end();
        const bool graph_l0_overlap_ple = (oit_z5 != spec_verify_graph_l0_overlap_ple.end() && oit_z5->second);
        const bool packed_h2d = use_packed_h2d && !canonical_prefix_invariant && h_io_packed != nullptr && d_io_packed != nullptr && T <= 64;
        const bool l0_overlap_valid = graph_l0_overlap_ple && packed_h2d && can_use_z5_spec_l0_overlap_ple(T);
        const bool use_graph = (!cold_kv_enabled && git != spec_verify_graphs.end() && (!graph_l0_overlap_ple || l0_overlap_valid));
        bool do_l0_overlap_ple = false;
        uint64_t l0_overlap_seq = 0ULL;

        if (packed_h2d) {
            sync_pending_prefill_ple_io();
            fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(h_io_packed + io_off_sp), /*apply_batch_pen=*/T > 1);
            auto* h_tok = reinterpret_cast<int32_t*>(h_io_packed + io_off_tok);
            auto* h_pos = reinterpret_cast<int32_t*>(h_io_packed + io_off_pos);
            for (int t = 0; t < T; ++t) {
                h_tok[t] = tokens[t];
                h_pos[t] = cur_pos + t;
            }
            size_t copy_end = io_off_pos + static_cast<size_t>(T) * sizeof(int32_t);
            const auto mit_z3 = (use_graph && use_z3_mapped_in) ? spec_verify_graph_mapped_in_bytes.find(T) : spec_verify_graph_mapped_in_bytes.end();
            const size_t captured_map_b = (mit_z3 != spec_verify_graph_mapped_in_bytes.end()) ? mit_z3->second : 0;
            if (use_graph && l0_overlap_valid && captured_map_b == (copy_end - io_off_sp) && captured_map_b > 0) {
                l0_overlap_seq = ++ple_ready_seq_counter_;
                *reinterpret_cast<uint64_t*>(h_io_packed + io_off_ple_seq) = l0_overlap_seq;
                std::atomic_thread_fence(std::memory_order_release);
                do_l0_overlap_ple = true;
            } else if (use_ple_vram_cache_for(T)) {
                if (captured_map_b == (copy_end - io_off_sp) && captured_map_b > 0) {
                    std::atomic_thread_fence(std::memory_order_release);
                } else {
                    OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_sp, h_io_packed + io_off_sp, copy_end - io_off_sp, cudaMemcpyHostToDevice, st_main));
                }
                upload_host_ple_vram_cache_seq(tokens.data(), T, /*advance_history=*/false, /*allow_anchor_prefetch=*/true);
            } else {
                if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
                    gather_host_ple_raw_with_anchor_prefetch(tokens.data(), T, h_ple_raw_pinned, /*allow_anchor_prefetch=*/true);
                    copy_end = io_off_ple + static_cast<size_t>(T) * host_ple->token_bytes();
                }
                if (captured_map_b == (copy_end - io_off_sp) && captured_map_b > 0) {
                    std::atomic_thread_fence(std::memory_order_release);
                } else {
                    OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_sp, h_io_packed + io_off_sp, copy_end - io_off_sp, cudaMemcpyHostToDevice, st_main));
                }
            }
        } else {
            // Pinned host staging eliminates Windows WDDM pageable-memory sync stalls!
            if (T <= 64 && h_io_pinned != nullptr) {
                for (int t = 0; t < T; ++t) {
                    h_io_pinned->tok[t] = tokens[t];
                    h_io_pinned->pos[t] = cur_pos + t;
                }
                OPTC_CK(cudaMemcpyAsync(dTokIn,  h_io_pinned->tok, T * 4, cudaMemcpyHostToDevice, st_main));
                OPTC_CK(cudaMemcpyAsync(dPosIds, h_io_pinned->pos, T * 4, cudaMemcpyHostToDevice, st_main));
            } else {
                std::vector<int32_t> pos(T);
                for (int t = 0; t < T; ++t) pos[t] = cur_pos + t;
                OPTC_CK(cudaMemcpyAsync(dTokIn, tokens.data(), T * 4, cudaMemcpyHostToDevice, st_main));
                OPTC_CK(cudaMemcpyAsync(dPosIds, pos.data(), T * 4, cudaMemcpyHostToDevice, st_main));
            }
            prepare_host_ple_step(tokens.data(), T, /*advance_history=*/false, /*allow_anchor_prefetch=*/true);
            if (use_graph) upload_sample_params(/*apply_batch_pen=*/T > 1);
        }

        const bool want_argmax_only = use_w5b_lmhead_argmax_only && can_use_lmhead_tc(T)
                                   && !(sample_temperature > 0.0f && sample_top_k > 1);
        bool out_mapped = false;
        cudaGraphExec_t launch_exec = nullptr;
        if (use_graph) {
            launch_exec = git->second;
            if (want_argmax_only) {
                auto ait = spec_verify_argmax_graphs.find(T);
                if (ait != spec_verify_argmax_graphs.end()) {
                    launch_exec = ait->second;
                }
            }
            out_mapped = spec_verify_graph_mapped[T];
        }
        const bool use_hybrid_sync_spec = use_z4s_hybrid_sync_spec && use_graph && out_mapped
                                       && (T >= 2) && (T <= 64) && !fixed_origin_gdn
                                       && (h_out_mapped != nullptr);
        std::chrono::steady_clock::time_point t_launch{};
        if (use_graph) {
            if (use_hybrid_sync_spec) {
                for (int t = 0; t < T; ++t) {
                    *reinterpret_cast<volatile int32_t*>(h_out_mapped + t) = -1;
                }
                std::atomic_thread_fence(std::memory_order_release);
                t_launch = std::chrono::steady_clock::now();
            }
            OPTC_CK(cudaGraphLaunch(launch_exec, st_main));
            if (do_l0_overlap_ple) {
                (void)cudaStreamQuery(st_main);
                std::exception_ptr ple_ex = nullptr;
                try {
                    gather_host_ple_raw_with_anchor_prefetch(tokens.data(), T, h_ple_raw_pinned, /*allow_anchor_prefetch=*/true);
                } catch (...) {
                    ple_ex = std::current_exception();
                }
                store_release_u64_host(h_ple_ready_seq, l0_overlap_seq);
                if (ple_ex) {
                    (void)cudaStreamSynchronize(st_main);
                    std::rethrow_exception(ple_ex);
                }
            } else if (use_hybrid_sync_spec) {
                (void)cudaStreamQuery(st_main);
            }
            last_out_was_mapped = out_mapped;
        } else {
            enqueue_forward_body(T, false, /*spec_read_only=*/true, /*logits_last_only=*/false, /*use_dev_sampler=*/false, /*argmax_only=*/want_argmax_only);
            out_mapped = last_out_was_mapped;
        }
        std::vector<int32_t> preds(T);
        if (out_mapped && h_out_mapped != nullptr && T <= 64) {
            if (use_hybrid_sync_spec) {
                wait_hybrid_mapped_out(T, t_launch, z4s_ema_spec_us_[T]);
            } else {
                OPTC_CK(cudaStreamSynchronize(st_main));
                std::atomic_thread_fence(std::memory_order_acquire);
            }
            std::memcpy(preds.data(), h_out_mapped, static_cast<size_t>(T) * sizeof(int32_t));
        } else if (T <= 64 && h_io_pinned != nullptr) {
            OPTC_CK(cudaMemcpyAsync(h_io_pinned->out, rt.scratch.out_tokens, T * 4, cudaMemcpyDeviceToHost, st_main));
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::memcpy(preds.data(), h_io_pinned->out, T * 4);
        } else {
            OPTC_CK(cudaStreamSynchronize(st_main));
            OPTC_CK(cudaMemcpy(preds.data(), rt.scratch.out_tokens, T * 4, cudaMemcpyDeviceToHost));
        }
        return preds;
    }

    // Wave G2b: Single-Sync Read-Only Sampled Speculative Verify (`t > 0`):
    // Runs 40L + LM-Head + Top-K Stage-1 + `extract_target_topk_probs_stage2_dev_kernel` inside ONE CUDA graph
    // directly into mapped pinned `TargetTopKDist[T]` -> 1 graph launch, 1 sync (eliminates discarded Gumbel Stage-2 + 2nd sync!).
    const kernels::TargetTopKDist* forward_tokens_spec_verify_sampled(const std::vector<int32_t>& tokens) {
        wait_pending_commit_on(st_main);
        const int T = static_cast<int>(tokens.size());
        check_token_bounds(T, "forward_tokens_spec_verify_sampled", std::min(spec_T_cap, 64));
        note_kv_high_water(cur_pos + T);
        ensure_fixed_origin_gdn();
        auto git = spec_verify_sampled_graphs.find(T);
        const auto oit_z5 = (git != spec_verify_sampled_graphs.end()) ? spec_verify_graph_l0_overlap_ple.find(T) : spec_verify_graph_l0_overlap_ple.end();
        const bool graph_l0_overlap_ple = (oit_z5 != spec_verify_graph_l0_overlap_ple.end() && oit_z5->second);
        const bool packed_h2d = use_packed_h2d && !canonical_prefix_invariant && h_io_packed != nullptr && d_io_packed != nullptr && T <= 64;
        const bool l0_overlap_valid = graph_l0_overlap_ple && packed_h2d && can_use_z5_spec_l0_overlap_ple(T);
        const bool use_graph = (!cold_kv_enabled && git != spec_verify_sampled_graphs.end() && (!graph_l0_overlap_ple || l0_overlap_valid));
        bool do_l0_overlap_ple = false;
        uint64_t l0_overlap_seq = 0ULL;

        if (packed_h2d) {
            sync_pending_prefill_ple_io();
            fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(h_io_packed + io_off_sp), /*apply_batch_pen=*/T > 1);
            auto* h_tok = reinterpret_cast<int32_t*>(h_io_packed + io_off_tok);
            auto* h_pos = reinterpret_cast<int32_t*>(h_io_packed + io_off_pos);
            for (int t = 0; t < T; ++t) {
                h_tok[t] = tokens[t];
                h_pos[t] = cur_pos + t;
            }
            size_t copy_end = io_off_pos + static_cast<size_t>(T) * sizeof(int32_t);
            const auto mit_z3 = (use_graph && use_z3_mapped_in) ? spec_verify_graph_mapped_in_bytes.find(T) : spec_verify_graph_mapped_in_bytes.end();
            const size_t captured_map_b = (mit_z3 != spec_verify_graph_mapped_in_bytes.end()) ? mit_z3->second : 0;
            if (use_graph && l0_overlap_valid && captured_map_b == (copy_end - io_off_sp) && captured_map_b > 0) {
                l0_overlap_seq = ++ple_ready_seq_counter_;
                *reinterpret_cast<uint64_t*>(h_io_packed + io_off_ple_seq) = l0_overlap_seq;
                std::atomic_thread_fence(std::memory_order_release);
                do_l0_overlap_ple = true;
            } else if (use_ple_vram_cache_for(T)) {
                if (captured_map_b == (copy_end - io_off_sp) && captured_map_b > 0) {
                    std::atomic_thread_fence(std::memory_order_release);
                } else {
                    OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_sp, h_io_packed + io_off_sp, copy_end - io_off_sp, cudaMemcpyHostToDevice, st_main));
                }
                upload_host_ple_vram_cache_seq(tokens.data(), T, /*advance_history=*/false, /*allow_anchor_prefetch=*/true);
            } else {
                if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
                    gather_host_ple_raw_with_anchor_prefetch(tokens.data(), T, h_ple_raw_pinned, /*allow_anchor_prefetch=*/true);
                    copy_end = io_off_ple + static_cast<size_t>(T) * host_ple->token_bytes();
                }
                if (captured_map_b == (copy_end - io_off_sp) && captured_map_b > 0) {
                    std::atomic_thread_fence(std::memory_order_release);
                } else {
                    OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_sp, h_io_packed + io_off_sp, copy_end - io_off_sp, cudaMemcpyHostToDevice, st_main));
                }
            }
        } else {
            if (T <= 64 && h_io_pinned != nullptr) {
                for (int t = 0; t < T; ++t) {
                    h_io_pinned->tok[t] = tokens[t];
                    h_io_pinned->pos[t] = cur_pos + t;
                }
                OPTC_CK(cudaMemcpyAsync(dTokIn,  h_io_pinned->tok, T * 4, cudaMemcpyHostToDevice, st_main));
                OPTC_CK(cudaMemcpyAsync(dPosIds, h_io_pinned->pos, T * 4, cudaMemcpyHostToDevice, st_main));
            } else {
                std::vector<int32_t> pos(T);
                for (int t = 0; t < T; ++t) pos[t] = cur_pos + t;
                OPTC_CK(cudaMemcpyAsync(dTokIn, tokens.data(), T * 4, cudaMemcpyHostToDevice, st_main));
                OPTC_CK(cudaMemcpyAsync(dPosIds, pos.data(), T * 4, cudaMemcpyHostToDevice, st_main));
            }
            prepare_host_ple_step(tokens.data(), T, /*advance_history=*/false, /*allow_anchor_prefetch=*/true);
            upload_sample_params(/*apply_batch_pen=*/T > 1);
        }

        if (use_graph) {
            OPTC_CK(cudaGraphLaunch(git->second, st_main));
            if (do_l0_overlap_ple) {
                (void)cudaStreamQuery(st_main);
                std::exception_ptr ple_ex = nullptr;
                try {
                    gather_host_ple_raw_with_anchor_prefetch(tokens.data(), T, h_ple_raw_pinned, /*allow_anchor_prefetch=*/true);
                } catch (...) {
                    ple_ex = std::current_exception();
                }
                store_release_u64_host(h_ple_ready_seq, l0_overlap_seq);
                if (ple_ex) {
                    (void)cudaStreamSynchronize(st_main);
                    std::rethrow_exception(ple_ex);
                }
            }
        } else {
            enqueue_forward_body(T, false, /*spec_read_only=*/true, /*logits_last_only=*/false, /*use_dev_sampler=*/true, /*argmax_only=*/false, /*skip_head=*/false, /*extract_dist=*/true);
        }
        if (d_topk_dist_mapped != nullptr) {
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::atomic_thread_fence(std::memory_order_acquire);
            return h_topk_dist_mapped;
        }
        OPTC_CK(cudaMemcpyAsync(
            h_topk_dist_fallback.data(), d_topk_dist_fallback,
            static_cast<size_t>(T) * sizeof(kernels::TargetTopKDist),
            cudaMemcpyDeviceToHost, st_main));
        OPTC_CK(cudaStreamSynchronize(st_main));
        return h_topk_dist_fallback.data();
    }

    // Zero-Replay Bit-Exact Prefix State Commit (~0.15 ms for ALL 40 layers vs ~4.5 ms full replay!):
    // Commits ONLY `n_commit = 1 + n_acc` tokens into untouched live gdn_S, gdn_conv, dPleConvState, ple_history, QSA boundary block, dTapBuf, and cur_pos!
    void commit_spec_state_prefix(int n_commit, int T_verify, const int32_t* batch_tokens, cudaStream_t commit_st = nullptr, bool fork_already_recorded = false) {
        if (!fork_already_recorded) wait_pending_commit_on(st_main);
        if (n_commit <= 0) return;
        cudaStream_t cst = (commit_st != nullptr && !use_lsa_indexer) ? commit_st : st_main;
        const bool is_async_commit = (cst != st_main);
        if (is_async_commit) {
            if (!fork_already_recorded) OPTC_CK(cudaEventRecord(ev_commit_fork, st_main));
            OPTC_CK(cudaStreamWaitEvent(cst, ev_commit_fork, 0));
        }
        const auto& s = rt.shape;
        const int H = s.hidden_size;
        const int C_k = s.gdn_k_heads * s.gdn_head_dim;
        const int C_v = s.gdn_v_heads * s.gdn_head_dim;
        const int C_qkv = 2 * C_k + C_v;
        const int n_gdn = static_cast<int>(gdn_S.size());
        const bool has_ple_commit = (ple.enabled && dPleConvState != nullptr && dPleGVN_spec != nullptr
                                     && (ple.embed_table != nullptr || (host_ple && host_ple->is_loaded())));
        const bool has_tap_compact = (dTapBuf != nullptr && T_verify > 1);
        const bool can_commit_graph = use_commit_graph_y1 && use_commit_batched_r1
                                   && !fixed_origin_gdn && !force_serial_gdn && !has_causal_ema_router_
                                   && (n_commit >= 1) && (n_commit <= 16)
                                   && (T_verify >= 1) && (T_verify <= spec_T_cap);

        if (can_commit_graph) {
            const uint64_t ckey = (static_cast<uint64_t>(n_commit) & 0xFFULL)
                                | ((static_cast<uint64_t>(T_verify) & 0xFFFFULL) << 8)
                                | ((has_ple_commit ? 1ULL : 0ULL) << 24)
                                | ((has_tap_compact ? 1ULL : 0ULL) << 25);
            auto git = commit_prefix_graphs.find(ckey);
            if (git == commit_prefix_graphs.end()) {
                cudaGraph_t g = nullptr;
                cudaGraphExec_t exec = nullptr;
                OPTC_CK(cudaStreamBeginCapture(cst, cudaStreamCaptureModeThreadLocal));
                if (n_gdn > 0) {
                    kernels::launch_gdn_commit_state_all_layers(
                        gdn_S_all, spec_gdn_K_all, spec_gdn_V_all, spec_gdn_dec_all, spec_gdn_beta_all,
                        n_commit, spec_T_cap, s.gdn_k_heads, s.gdn_v_heads, n_gdn, cst, nullptr, 0);
                    kernels::gdn_conv_commit_all_layers_kernel<<<dim3((C_qkv + 255) / 256, n_gdn), 256, 0, cst>>>(
                        gdn_conv_all, spec_gdn_conv_in_all, n_commit, spec_T_cap, C_qkv);
                }
                if (has_ple_commit) {
                    if (n_commit >= 12) {
                        kernels::ple_conv_state_update_tail_kernel<<<(4 * H + 255) / 256, 256, 0, cst>>>(dPleGVN_spec, dPleConvState, n_commit, 4 * H);
                    } else {
                        kernels::ple_conv_commit_kernel<<<(4 * H + 255) / 256, 256, 0, cst>>>(dPleGVN_spec, dPleConvState, n_commit, 4 * H);
                    }
                }
                if (has_tap_compact) {
                    kernels::launch_compact_dmtp_taps_bf16(dTapBuf, T_verify, n_commit - 1, H, cst);
                }
                OPTC_CK(cudaStreamEndCapture(cst, &g));
                OPTC_CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
                OPTC_CK(cudaGraphDestroy(g));
                git = commit_prefix_graphs.emplace(ckey, exec).first;
            }
            OPTC_CK(cudaGraphLaunch(git->second, cst));
            if (has_tap_compact) last_tap_T = 1;
            if (host_ple && host_ple->is_loaded() && batch_tokens != nullptr) {
                ple_history = ple_history.advanced(batch_tokens, n_commit, host_ple->params().eos);
                invalidate_anchor_ple_prefetch();
            }
            if (n_commit < T_verify && !qsa_idx_K_raw.empty()) {
                const int pos_end = cur_pos + n_commit - 1;
                if (use_defect_kidx_z2 && d_qsa_defect_repack_descs != nullptr && n_qsa_defect_repack_descs > 0) {
                    kernels::qsa_indexer_repack_single_block_defect_batched_z2_kernel<<<n_qsa_defect_repack_descs, 256, 0, cst>>>(
                        d_qsa_defect_repack_descs, n_qsa_defect_repack_descs, pos_end, 1e-6f, idx_raw_ring_mask);
                } else if (d_qsa_repack_descs != nullptr && n_qsa_repack_descs > 0) {
                    kernels::qsa_indexer_repack_single_block_batched_kernel<128, 64><<<n_qsa_repack_descs, 128, 0, cst>>>(
                        d_qsa_repack_descs, n_qsa_repack_descs, pos_end, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                } else {
                    const int n_qsa_slots = static_cast<int>(qsa_layer_of_slot.size());
                    for (int qi = 0; qi < n_qsa_slots; ++qi) {
                        const int li = qsa_layer_of_slot[static_cast<size_t>(qi)];
                        if (li >= 0 && layers[li].qsa_idx_qk != nullptr) {
                            kernels::qsa_indexer_repack_single_block_kernel<128, 64><<<1, 128, 0, cst>>>(
                                qsa_idx_K_raw[qi], layers[li].qsa_idx_kn, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], pos_end, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                        }
                    }
                }
            }
            if (n_commit < T_verify && qsa_k4v4_tail_pages > 0 && qsa_tail_page_ids_all != nullptr && !qsa_K_tail.empty()) {
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_rollback_batched(
                    qsa_tail_page_ids_all, static_cast<int>(qsa_K_tail.size()), qsa_k4v4_tail_pages,
                    cur_pos + n_commit, cst, nullptr, kernels::qsa_k4v4::kMaxTailPages);
            }
            cur_pos += n_commit;
            note_kv_high_water(cur_pos);
            if (is_async_commit) {
                OPTC_CK(cudaEventRecord(ev_commit_done, cst));
                commit_pending = true;
            } else {
                maybe_update_lsa_clusters();
            }
            return;
        }

        // 1) Advance ALL GDN states + conv windows by `n_commit` in TWO fused 2D/3D launches (all 30 layers at once!)
        if (n_gdn > 0) {
            if (fixed_origin_gdn && !force_serial_gdn && fo_gdn_K_all != nullptr) {
                // Fixed-Origin No-Straddle: ZERO GDN commit cost mid-chunk! Commit S_{c0}->S_{c0+16} ONLY on exact 16-boundary!
                if (((cur_pos & 15) + n_commit) == 16) {
                    kernels::gdn_commit_state_wy_ck16_all_layers_kernel<<<dim3(s.gdn_v_heads, 4, n_gdn), 256, 0, cst>>>(
                        gdn_S_all, fo_gdn_K_all, fo_gdn_V_all, fo_gdn_dec_all, fo_gdn_beta_all,
                        16, 16, s.gdn_k_heads, s.gdn_v_heads);
                }
            } else if (!force_serial_gdn
                       && (n_commit <= 16
                           || (use_w5d_fast_t32 && n_commit <= 32)
                           || (use_w6a_fast_t64 && n_commit <= 64))) {
                for (int off = 0; off < n_commit; off += 16) {
                    const int c = std::min(16, n_commit - off);
                    kernels::launch_gdn_commit_state_all_layers(
                        gdn_S_all, spec_gdn_K_all, spec_gdn_V_all, spec_gdn_dec_all, spec_gdn_beta_all,
                        c, spec_T_cap, s.gdn_k_heads, s.gdn_v_heads, n_gdn, cst, nullptr, off);
                }
            } else {
                kernels::gdn_commit_state_only_all_layers_kernel<128><<<dim3(s.gdn_v_heads, n_gdn), 256, 0, cst>>>(
                    gdn_S_all, spec_gdn_K_all, spec_gdn_V_all, spec_gdn_dec_all, spec_gdn_beta_all,
                    n_commit, spec_T_cap, s.gdn_k_heads, s.gdn_v_heads);
            }
            kernels::gdn_conv_commit_all_layers_kernel<<<dim3((C_qkv + 255) / 256, n_gdn), 256, 0, cst>>>(
                gdn_conv_all, spec_gdn_conv_in_all, n_commit, spec_T_cap, C_qkv);
        }

        // 2) Advance Layer-1 PLE dilated conv1d state + Host PLE n-gram history by `n_commit`
        if (ple.enabled && dPleConvState && dPleGVN_spec &&
            (ple.embed_table != nullptr || (host_ple && host_ple->is_loaded()))) {
            if (n_commit >= 12) {
                kernels::ple_conv_state_update_tail_kernel<<<(4 * H + 255) / 256, 256, 0, cst>>>(dPleGVN_spec, dPleConvState, n_commit, 4 * H);
            } else {
                kernels::ple_conv_commit_kernel<<<(4 * H + 255) / 256, 256, 0, cst>>>(dPleGVN_spec, dPleConvState, n_commit, 4 * H);
            }
        }
        if (host_ple && host_ple->is_loaded() && batch_tokens != nullptr) {
            ple_history = ple_history.advanced(batch_tokens, n_commit, host_ple->params().eos);
            invalidate_anchor_ple_prefetch();
        }

        // 3) If partial rejection, repack ONLY the single boundary 4-token QSA indexer block so even PrefixSnapshot is 100% bit-exact!
        if (n_commit < T_verify && !qsa_idx_K_raw.empty()) {
            const int pos_end = cur_pos + n_commit - 1;
            if (use_defect_kidx_z2 && d_qsa_defect_repack_descs != nullptr && n_qsa_defect_repack_descs > 0) {
                kernels::qsa_indexer_repack_single_block_defect_batched_z2_kernel<<<n_qsa_defect_repack_descs, 256, 0, cst>>>(
                    d_qsa_defect_repack_descs, n_qsa_defect_repack_descs, pos_end, 1e-6f, idx_raw_ring_mask);
            } else if (use_commit_batched_r1 && d_qsa_repack_descs != nullptr && n_qsa_repack_descs > 0) {
                kernels::qsa_indexer_repack_single_block_batched_kernel<128, 64><<<n_qsa_repack_descs, 128, 0, cst>>>(
                    d_qsa_repack_descs, n_qsa_repack_descs, pos_end, s.rope_theta, 1e-6f, idx_raw_ring_mask);
            } else {
                const int n_qsa_slots = static_cast<int>(qsa_layer_of_slot.size());
                for (int qi = 0; qi < n_qsa_slots; ++qi) {
                    const int li = qsa_layer_of_slot[static_cast<size_t>(qi)];
                    if (li >= 0 && layers[li].qsa_idx_qk != nullptr) {
                        kernels::qsa_indexer_repack_single_block_kernel<128, 64><<<1, 128, 0, cst>>>(
                            qsa_idx_K_raw[qi], layers[li].qsa_idx_kn, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], pos_end, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                    }
                }
            }
        }
        if (n_commit < T_verify && qsa_k4v4_tail_pages > 0 && qsa_tail_page_ids_all != nullptr && !qsa_K_tail.empty()) {
            kernels::qsa_k4v4::launch_qsa_k4v4_tail_rollback_batched(
                qsa_tail_page_ids_all, static_cast<int>(qsa_K_tail.size()), qsa_k4v4_tail_pages,
                cur_pos + n_commit, cst, nullptr, kernels::qsa_k4v4::kMaxTailPages);
        }

        // 4) Compact the 5 aligned DMTP taps of the last committed token (row n_commit-1, stride T_verify) -> slot 0 (stride 1)!
        if (dTapBuf != nullptr && T_verify > 1) {
            if (use_commit_batched_r1) {
                kernels::launch_compact_dmtp_taps_bf16(dTapBuf, T_verify, n_commit - 1, H, cst);
            } else {
                const size_t row_bytes = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
                for (int tp = 0; tp < 5; ++tp) {
                    __nv_bfloat16* dst = dTapBuf + static_cast<size_t>(tp) * H;
                    const __nv_bfloat16* src = dTapBuf + (static_cast<size_t>(tp) * T_verify + (n_commit - 1)) * H;
                    if (src != dst) {
                        OPTC_CK(cudaMemcpyAsync(dst, src, row_bytes, cudaMemcpyDeviceToDevice, cst));
                    }
                }
            }
            last_tap_T = 1;
        }

        commit_router_ema_slot(n_commit - 1, cst);
        cur_pos += n_commit;
        note_kv_high_water(cur_pos);
        if (is_async_commit) {
            OPTC_CK(cudaEventRecord(ev_commit_done, cst));
            commit_pending = true;
        } else {
            maybe_update_lsa_clusters();
        }
    }

    // Wave Z5 (VSM #3): 100% CUDA-Graph-Capturable Device-Count Zero-Replay Prefix State Commit
    // Enqueues ALL commit kernels onto `cst` (e.g. `st_commit` forked inside `dmtp_spec_while_graph` in parallel with `draft_step`!).
    void enqueue_commit_spec_state_prefix_dev_n(
        const int32_t* d_n_commit,
        const int32_t* d_pos_end,
        const int32_t* d_valid_len,
        int T_verify,
        cudaStream_t cst
    ) {
        const auto& s = rt.shape;
        const int H = s.hidden_size;
        const int C_k = s.gdn_k_heads * s.gdn_head_dim;
        const int C_v = s.gdn_v_heads * s.gdn_head_dim;
        const int C_qkv = 2 * C_k + C_v;
        const int n_gdn = static_cast<int>(gdn_S.size());
        if (n_gdn > 0) {
            optc_gdn_commit_state_dev_n_kernel<16, 256><<<dim3(s.gdn_v_heads, 8, n_gdn), 256, 0, cst>>>(
                gdn_S_all, spec_gdn_K_all, spec_gdn_V_all, spec_gdn_dec_all, spec_gdn_beta_all,
                d_n_commit, spec_T_cap, s.gdn_k_heads, s.gdn_v_heads);
            optc_gdn_conv_commit_dev_n_kernel<<<dim3((C_qkv + 255) / 256, n_gdn), 256, 0, cst>>>(
                gdn_conv_all, spec_gdn_conv_in_all, d_n_commit, spec_T_cap, C_qkv);
        }
        if (ple.enabled && dPleConvState && dPleGVN_spec &&
            (ple.embed_table != nullptr || (host_ple && host_ple->is_loaded()))) {
            optc_ple_conv_commit_dev_n_kernel<<<(4 * H + 255) / 256, 256, 0, cst>>>(
                dPleGVN_spec, dPleConvState, d_n_commit, 4 * H);
        }
        if (!qsa_idx_K_raw.empty() && !use_defect_kidx_z2 && d_qsa_repack_descs != nullptr && n_qsa_repack_descs > 0) {
            optc_qsa_repack_single_block_dev_n_kernel<128, 64><<<n_qsa_repack_descs, 128, 0, cst>>>(
                d_qsa_repack_descs, n_qsa_repack_descs, d_n_commit, T_verify, d_pos_end,
                s.rope_theta, 1e-6f, idx_raw_ring_mask);
        }
        if (qsa_k4v4_tail_pages > 0 && qsa_tail_page_ids_all != nullptr && !qsa_K_tail.empty()) {
            kernels::qsa_k4v4::launch_qsa_k4v4_tail_rollback_batched(
                qsa_tail_page_ids_all, static_cast<int>(qsa_K_tail.size()), qsa_k4v4_tail_pages,
                0, cst, d_valid_len, kernels::qsa_k4v4::kMaxTailPages);
        }
        if (dTapBuf != nullptr && T_verify > 1) {
            optc_compact_dmtp_taps_dev_n_kernel<<<(H + 255) / 256, 256, 0, cst>>>(
                dTapBuf, T_verify, d_n_commit, H);
        }
    }

    // Gather Host-RAM PLE rows for B_br independent branches starting from the SAME untouched `ple_history`!
    void prepare_host_ple_branches(const std::vector<std::vector<int32_t>>& branches, int B_br, int L_br) {
        if (use_ple_vram_cache_for(B_br * L_br)) {
            upload_host_ple_vram_cache_branches(branches, B_br, L_br);
            return;
        }
        if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
            sync_pending_prefill_ple_io();
            const size_t tok_bytes = host_ple->token_bytes();
            for (int b = 0; b < B_br; ++b) {
                host_ple->gather_tokens(
                    branches[b].data(), L_br, ple_history,
                    h_ple_raw_pinned + static_cast<size_t>(b * L_br) * tok_bytes);
            }
            OPTC_CK(cudaMemcpyAsync(
                dPleRaw, h_ple_raw_pinned,
                static_cast<size_t>(B_br * L_br) * tok_bytes,
                cudaMemcpyHostToDevice, st_main));
        }
    }

    // Multi-Branch Zero-Replay Read-Only Speculative Verify:
    // Verifies B_br parallel branches of equal length L_br (`T = B_br * L_br <= spec_T_cap`) from the EXACT SAME untouched
    // live state in ONE batched forward pass (sharing 100% of MoE/Dense/HC/LM-Head HBM reads!).
    // Must be followed by `commit_spec_state_branch(win_b, n_commit, B_br, L_br, branches[win_b].data())`!
    std::vector<std::vector<int32_t>> forward_tokens_spec_verify_branches(
        const std::vector<std::vector<int32_t>>& branches,
        bool force_eager = false
    ) {
        wait_pending_commit_on(st_main);
        const int B_br = static_cast<int>(branches.size());
        if (B_br <= 0) {
            throw std::invalid_argument("OptcEngine::forward_tokens_spec_verify_branches: empty branches");
        }
        const int L_br = static_cast<int>(branches[0].size());
        if (L_br <= 0) {
            throw std::invalid_argument("OptcEngine::forward_tokens_spec_verify_branches: empty branch length");
        }
        for (int b = 1; b < B_br; ++b) {
            if (static_cast<int>(branches[b].size()) != L_br) {
                throw std::invalid_argument("OptcEngine::forward_tokens_spec_verify_branches: ragged branch lengths");
            }
        }
        const int T = B_br * L_br;
        const int cap = std::min(max_batch_cap, spec_T_cap);
        if (T > cap) {
            throw std::invalid_argument(
                "OptcEngine::forward_tokens_spec_verify_branches: T=" + std::to_string(T) +
                " exceeds limit " + std::to_string(cap));
        }
        if (cur_pos + L_br > max_seq_cap) {
            throw std::out_of_range(
                "OptcEngine::forward_tokens_spec_verify_branches: cur_pos(" + std::to_string(cur_pos) +
                ") + L_br(" + std::to_string(L_br) + ") exceeds max_seq_cap(" + std::to_string(max_seq_cap) + ")");
        }
        PrefillTokPosGuard tok_pos_guard(this, T > 64);
        note_kv_high_water(cur_pos + L_br);
        ensure_fixed_origin_gdn();

        const int gkey = (B_br << 8) | L_br;
        auto git = branch_verify_graphs.find(gkey);
        const bool use_graph = (!force_eager && !cold_kv_enabled && git != branch_verify_graphs.end());
        const bool packed_h2d = use_packed_h2d && !canonical_prefix_invariant && h_io_packed != nullptr && d_io_packed != nullptr && T <= 64;

        if (packed_h2d) {
            sync_pending_prefill_ple_io();
            fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(h_io_packed + io_off_sp), /*apply_batch_pen=*/(B_br == 1 && L_br > 1));
            auto* h_tok = reinterpret_cast<int32_t*>(h_io_packed + io_off_tok);
            auto* h_pos = reinterpret_cast<int32_t*>(h_io_packed + io_off_pos);
            for (int b = 0; b < B_br; ++b) {
                for (int t = 0; t < L_br; ++t) {
                    h_tok[b * L_br + t] = branches[b][t];
                    h_pos[b * L_br + t] = cur_pos + t;
                }
            }
            size_t copy_end = io_off_pos + static_cast<size_t>(T) * sizeof(int32_t);
            if (use_ple_vram_cache_for(T)) {
                OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_sp, h_io_packed + io_off_sp, copy_end - io_off_sp, cudaMemcpyHostToDevice, st_main));
                upload_host_ple_vram_cache_branches(branches, B_br, L_br);
            } else {
                if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
                    const size_t tok_bytes = host_ple->token_bytes();
                    for (int b = 0; b < B_br; ++b) {
                        host_ple->gather_tokens(branches[b].data(), L_br, ple_history, h_ple_raw_pinned + static_cast<size_t>(b * L_br) * tok_bytes);
                    }
                    copy_end = io_off_ple + static_cast<size_t>(T) * tok_bytes;
                }
                OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_sp, h_io_packed + io_off_sp, copy_end - io_off_sp, cudaMemcpyHostToDevice, st_main));
            }
        } else {
            if (T <= 64 && h_io_pinned != nullptr) {
                for (int b = 0; b < B_br; ++b) {
                    for (int t = 0; t < L_br; ++t) {
                        h_io_pinned->tok[b * L_br + t] = branches[b][t];
                        h_io_pinned->pos[b * L_br + t] = cur_pos + t;
                    }
                }
                OPTC_CK(cudaMemcpyAsync(dTokIn,  h_io_pinned->tok, T * 4, cudaMemcpyHostToDevice, st_main));
                OPTC_CK(cudaMemcpyAsync(dPosIds, h_io_pinned->pos, T * 4, cudaMemcpyHostToDevice, st_main));
            } else {
                std::vector<int32_t> flat_tok(T), flat_pos(T);
                for (int b = 0; b < B_br; ++b) {
                    for (int t = 0; t < L_br; ++t) {
                        flat_tok[b * L_br + t] = branches[b][t];
                        flat_pos[b * L_br + t] = cur_pos + t;
                    }
                }
                OPTC_CK(cudaMemcpyAsync(dTokIn,  flat_tok.data(), T * 4, cudaMemcpyHostToDevice, st_main));
                OPTC_CK(cudaMemcpyAsync(dPosIds, flat_pos.data(), T * 4, cudaMemcpyHostToDevice, st_main));
            }
            prepare_host_ple_branches(branches, B_br, L_br);
            if (use_graph) upload_sample_params(/*apply_batch_pen=*/(B_br == 1 && L_br > 1));
        }

        const bool want_argmax_only = use_w5b_lmhead_argmax_only && can_use_lmhead_tc(T)
                                   && !(sample_temperature > 0.0f && sample_top_k > 1);
        bool out_mapped = false;
        if (use_graph) {
            cudaGraphExec_t launch_exec = git->second;
            if (want_argmax_only) {
                auto ait = branch_verify_argmax_graphs.find(gkey);
                if (ait != branch_verify_argmax_graphs.end()) launch_exec = ait->second;
            }
            OPTC_CK(cudaGraphLaunch(launch_exec, st_main));
            out_mapped = branch_verify_graph_mapped[gkey];
            last_out_was_mapped = out_mapped;
        } else {
            enqueue_forward_body_branches(B_br, L_br, /*use_dev_sampler=*/false, /*argmax_only=*/want_argmax_only);
            out_mapped = last_out_was_mapped;
        }

        std::vector<int32_t> flat_preds(T);
        if (out_mapped && h_out_mapped != nullptr && T <= 64) {
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(flat_preds.data(), h_out_mapped, static_cast<size_t>(T) * sizeof(int32_t));
        } else if (T <= 64 && h_io_pinned != nullptr) {
            OPTC_CK(cudaMemcpyAsync(h_io_pinned->out, rt.scratch.out_tokens, T * 4, cudaMemcpyDeviceToHost, st_main));
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::memcpy(flat_preds.data(), h_io_pinned->out, T * 4);
        } else {
            OPTC_CK(cudaStreamSynchronize(st_main));
            OPTC_CK(cudaMemcpy(flat_preds.data(), rt.scratch.out_tokens, T * 4, cudaMemcpyDeviceToHost));
        }
        last_tap_T = (dTapBuf != nullptr && T <= tap_buf_cap) ? T : 1;

        std::vector<std::vector<int32_t>> preds(B_br, std::vector<int32_t>(L_br));
        for (int b = 0; b < B_br; ++b) {
            std::memcpy(preds[b].data(), flat_preds.data() + b * L_br, static_cast<size_t>(L_br) * sizeof(int32_t));
        }
        return preds;
    }

    // Zero-Replay Bit-Exact Winning-Branch State Commit (~0.15-0.18 ms across ALL 40 layers!):
    // Commits `n_commit` tokens from winning branch `win_b` into untouched live gdn_S, gdn_conv, dPleConvState,
    // ple_history, QSA KV + QSA Indexer (restoring winning branch slots whenever win_b != B_br - 1!), dTapBuf, and cur_pos!
    void commit_spec_state_branch(int win_b, int n_commit, int B_br, int L_br, const int32_t* win_tokens) {
        wait_pending_commit_on(st_main);
        if (n_commit <= 0) return;
        if (win_b < 0 || win_b >= B_br || n_commit > L_br || (B_br * L_br) > spec_T_cap) {
            throw std::invalid_argument("OptcEngine::commit_spec_state_branch: invalid branch/commit arguments");
        }
        const auto& s = rt.shape;
        const int H = s.hidden_size;
        const int C_k = s.gdn_k_heads * s.gdn_head_dim;
        const int C_v = s.gdn_v_heads * s.gdn_head_dim;
        const int C_qkv = 2 * C_k + C_v;
        const int C_kv = s.qsa_kv_heads * s.qsa_head_dim;
        const int n_gdn = static_cast<int>(gdn_S.size());
        const size_t t_off = static_cast<size_t>(win_b) * L_br;
        const int T_tot = B_br * L_br;

        // 1) Advance ALL 30 GDN states + conv windows by `n_commit` from slice `t_off = win_b * L_br`!
        if (n_gdn > 0) {
            const __nv_bfloat16* k_br = spec_gdn_K_all + t_off * C_k;
            const __nv_bfloat16* v_br = spec_gdn_V_all + t_off * C_v;
            const float* dec_br       = spec_gdn_dec_all + t_off * s.gdn_v_heads;
            const float* beta_br      = spec_gdn_beta_all + t_off * s.gdn_v_heads;
            if (!force_serial_gdn && n_commit <= 16) {
                kernels::launch_gdn_commit_state_all_layers(
                    gdn_S_all, k_br, v_br, dec_br, beta_br,
                    n_commit, spec_T_cap, s.gdn_k_heads, s.gdn_v_heads, n_gdn, st_main);
            } else {
                kernels::gdn_commit_state_only_all_layers_kernel<128><<<dim3(s.gdn_v_heads, n_gdn), 256, 0, st_main>>>(
                    gdn_S_all, k_br, v_br, dec_br, beta_br,
                    n_commit, spec_T_cap, s.gdn_k_heads, s.gdn_v_heads);
            }
            kernels::gdn_conv_commit_all_layers_kernel<<<dim3((C_qkv + 255) / 256, n_gdn), 256, 0, st_main>>>(
                gdn_conv_all, spec_gdn_conv_in_all + t_off * C_qkv, n_commit, spec_T_cap, C_qkv);
        }

        // 2) Advance Layer-1 PLE dilated conv1d state + Host PLE n-gram history by `n_commit` from slice `t_off`!
        if (ple.enabled && dPleConvState && dPleGVN_spec &&
            (ple.embed_table != nullptr || (host_ple && host_ple->is_loaded()))) {
            kernels::ple_conv_commit_kernel<<<(4 * H + 255) / 256, 256, 0, st_main>>>(
                dPleGVN_spec + t_off * (4 * H), dPleConvState, n_commit, 4 * H);
        }
        if (host_ple && host_ple->is_loaded() && win_tokens != nullptr) {
            ple_history = ple_history.advanced(win_tokens, n_commit, host_ple->params().eos);
            invalidate_anchor_ple_prefetch();
        }

        // 3) QSA KV + QSA Indexer commit:
        //    - If win_b != B_br - 1, slots [cur_pos .. cur_pos + L_br - 1] hold the LAST branch (B_br - 1),
        //      so scatter winning branch's `n_commit` saved KV + restore raw indexer keys + repack all touched blocks!
        //    - If win_b == B_br - 1 and n_commit < L_br, repack ONLY the single boundary 4-token indexer block!
        const bool use_cold_kv = (cold_kv_enabled && cold_kv != nullptr);
        const int n_qsa_slots = static_cast<int>(qsa_layer_of_slot.size());
        if (win_b != B_br - 1) {
            if (qsa_k4v4_tail_pages > 0 && qsa_tail_page_ids_all != nullptr && !qsa_K_tail.empty()) {
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_rollback_batched(
                    qsa_tail_page_ids_all, static_cast<int>(qsa_K_tail.size()), qsa_k4v4_tail_pages,
                    cur_pos, st_main, nullptr, kernels::qsa_k4v4::kMaxTailPages);
            }
            if (use_cold_kv) {
                for (int t = 0; t < n_commit; ++t) cold_kv->h_pos_io[t] = cur_pos + t;
            }
            const int max_touched = (n_commit + 3) / 4 + 1;
            for (int qi = 0; qi < n_qsa_slots; ++qi) {
                const int li = qsa_layer_of_slot[static_cast<size_t>(qi)];
                if (li < 0) continue;
                const auto& lw = layers[li];
                if (spec_qsa_kv_in_all != nullptr) {
                    const __nv_bfloat16* kv_win = spec_qsa_kv_in_all + (static_cast<size_t>(qi) * spec_T_cap + t_off) * (2 * C_kv);
                    uint8_t* k8_ptr = (!qsa_KV_k8v8.empty()) ? qsa_KV_k8v8[qi] : nullptr;
                    uint8_t* k4_ptr = (!qsa_KV_k4v4.empty()) ? qsa_KV_k4v4[qi] : nullptr;
                    float*   sc_ptr = (!qsa_KV_sc.empty())   ? qsa_KV_sc[qi]   : nullptr;
                    const int32_t* scatter_phys_ptr = nullptr;
                    if (use_cold_kv && k8_ptr != nullptr) {
                        cold_kv->prepare_scatter_slots(qi, cold_kv->h_pos_io, n_commit, k8_ptr, sc_ptr, st_main);
                        scatter_phys_ptr = cold_kv->d_scatter_phys_blk;
                    }
                    if (k4_ptr != nullptr) {
                        if (qsa_k4v4_tail_pages > 0) {
                            const auto tail_v = qsa_k4v4_tail_view(qi);
                            kernels::qsa_k4v4::launch_qsa_k4v4_tail_fused_norm_rope_write_kv<256, 64, __half>(
                                nullptr, kv_win, nullptr, nullptr, lw.qsa_k_norm, tail_v,
                                k4_ptr, sc_ptr, d_page_table, dPosIds, n_commit, /*Hq=*/0, s.qsa_kv_heads,
                                s.rope_theta, 1e-6f, st_main, nullptr);
                        } else {
                            qsa_kv_only_norm_rope_scatter_k4v4_kernel<256, 64><<<dim3((n_commit + 3) / 4, s.qsa_kv_heads), 128, 0, st_main>>>(
                                kv_win, lw.qsa_k_norm, k4_ptr, sc_ptr, d_page_table, cur_pos, n_commit, s.qsa_kv_heads,
                                s.rope_theta, 1e-6f, scatter_phys_ptr);
                        }
                    } else {
                        qsa_kv_only_norm_rope_scatter_k8v8_kernel<256, 64><<<dim3(n_commit, s.qsa_kv_heads), 256, 0, st_main>>>(
                            kv_win, lw.qsa_k_norm, qsa_K_pages[qi], qsa_V_pages[qi],
                            k8_ptr, sc_ptr, d_page_table, cur_pos, n_commit, s.qsa_kv_heads,
                            s.rope_theta, 1e-6f, scatter_phys_ptr);
                    }
                }
                if (lw.qsa_idx_qk != nullptr && !qsa_idx_K_raw.empty() && spec_qsa_idx_K_raw_all != nullptr) {
                    const float* idx_win = spec_qsa_idx_K_raw_all + (static_cast<size_t>(qi) * spec_T_cap + t_off) * s.idx_head_dim;
                    restore_qsa_idx_k_raw_kernel<<<n_commit, s.idx_head_dim, 0, st_main>>>(
                        idx_win, qsa_idx_K_raw[qi], n_commit, cur_pos, s.idx_head_dim, idx_raw_ring_mask);
                    if (use_defect_kidx_z2) {
                        kernels::launch_qsa_indexer_pack_defect_z2(
                            qsa_idx_K_raw[qi], lw.qsa_idx_kn, dPosIds, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                            n_commit, 1e-6f, idx_raw_ring_mask, st_main);
                    } else {
                        kernels::qsa_indexer_pack_blocks_kernel<128, 64><<<max_touched, 128, 0, st_main>>>(
                            qsa_idx_K_raw[qi], lw.qsa_idx_kn, dPosIds, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                            n_commit, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                    }
                }
            }
        } else if (n_commit < L_br && !qsa_idx_K_raw.empty()) {
            const int pos_end = cur_pos + n_commit - 1;
            if (use_defect_kidx_z2 && d_qsa_defect_repack_descs != nullptr && n_qsa_defect_repack_descs > 0) {
                kernels::qsa_indexer_repack_single_block_defect_batched_z2_kernel<<<n_qsa_defect_repack_descs, 256, 0, st_main>>>(
                    d_qsa_defect_repack_descs, n_qsa_defect_repack_descs, pos_end, 1e-6f, idx_raw_ring_mask);
            } else if (use_commit_batched_r1 && d_qsa_repack_descs != nullptr && n_qsa_repack_descs > 0) {
                kernels::qsa_indexer_repack_single_block_batched_kernel<128, 64><<<n_qsa_repack_descs, 128, 0, st_main>>>(
                    d_qsa_repack_descs, n_qsa_repack_descs, pos_end, s.rope_theta, 1e-6f, idx_raw_ring_mask);
            } else {
                for (int qi = 0; qi < n_qsa_slots; ++qi) {
                    const int li = qsa_layer_of_slot[static_cast<size_t>(qi)];
                    if (li >= 0 && layers[li].qsa_idx_qk != nullptr) {
                        kernels::qsa_indexer_repack_single_block_kernel<128, 64><<<1, 128, 0, st_main>>>(
                            qsa_idx_K_raw[qi], layers[li].qsa_idx_kn, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                            pos_end, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                    }
                }
            }
            if (qsa_k4v4_tail_pages > 0 && qsa_tail_page_ids_all != nullptr && !qsa_K_tail.empty()) {
                kernels::qsa_k4v4::launch_qsa_k4v4_tail_rollback_batched(
                    qsa_tail_page_ids_all, static_cast<int>(qsa_K_tail.size()), qsa_k4v4_tail_pages,
                    cur_pos + n_commit, st_main, nullptr, kernels::qsa_k4v4::kMaxTailPages);
            }
        }

        // 4) Compact the 5 aligned DMTP taps of winning branch's last committed token -> slot 0 (stride 1)!
        if (dTapBuf != nullptr && T_tot > 1 && T_tot <= tap_buf_cap) {
            const size_t last_row = t_off + static_cast<size_t>(n_commit - 1);
            if (use_commit_batched_r1) {
                kernels::launch_compact_dmtp_taps_bf16(dTapBuf, T_tot, static_cast<int>(last_row), H, st_main);
            } else {
                const size_t row_bytes = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
                for (int tp = 0; tp < 5; ++tp) {
                    __nv_bfloat16* dst = dTapBuf + static_cast<size_t>(tp) * H;
                    const __nv_bfloat16* src = dTapBuf + (static_cast<size_t>(tp) * T_tot + last_row) * H;
                    if (src != dst) {
                        OPTC_CK(cudaMemcpyAsync(dst, src, row_bytes, cudaMemcpyDeviceToDevice, st_main));
                    }
                }
            }
            last_tap_T = 1;
        }

        commit_router_ema_slot(win_b * L_br + n_commit - 1);
        cur_pos += n_commit;
        note_kv_high_water(cur_pos);
        maybe_update_lsa_clusters();
    }

    // ========================================================================
    // Wave 2B/2D — Exact Adaptive `Tree-16` Speculative Verify & Commit!
    //   - Evaluates an arbitrary rooted topological tree (T <= 16 nodes, arbitrary fanout/depth)
    //     in ONE batched pass reading ALL weights + GDN S_t + QSA committed KV strictly ONCE!
    //   - 100% READ-ONLY on live `(gdn_S, gdn_conv, dPleConvState, ple_history, QSA KV, QSA Indexer)`!
    //   - 100% CUDA-Graphable across advancing `cur_pos` via `dTreeMeta` (`dTreeBasePos`, `dTreeCommittedPos`)!
    // ========================================================================
    void enqueue_tree_verify_body(int T, bool use_dev_sampler = false, bool argmax_only = false, bool sparse_mode = true, bool extract_dist = false) {
        const auto& s = rt.shape;
        if (T < 1 || T > kTreeVerifyMaxNodes || T > spec_T_cap) {
            throw std::invalid_argument("OptcEngine::enqueue_tree_verify_body: T must be in [1, 32]");
        }
        const bool use_w8a1 = !canonical_prefix_invariant && kernels::optc_use_w8a1_t32();
        const int H = s.hidden_size;
        const int C_k = s.gdn_k_heads * s.gdn_head_dim;
        const int C_v = s.gdn_v_heads * s.gdn_head_dim;
        const int C_qkv = 2 * C_k + C_v;
        const bool use_dual = !(single_stream_t1 && T == 1);
        cudaStream_t aux_st = use_dual ? st_aux : st_main;

        kernels::launch_embed_to_hc4(dTokIn, embed_tokens, dX, T, H, st_main);

        kernels::HcDeferredMoeWb pending_moe_wb{};
        bool prev_moe_wb_deferred = false;
        auto run_layer = [&](int li, int gi, int qi, int pass, bool capture_taps, int precompute_next_mixer_li = -1) {
            const auto& lw = layers[li];

            // 0) Exact Layer-1 PLE Injection (read-only on dPleConvState, saves dPleGVN_spec for winning-path commit!)
            if (pass == 0 && ple.enabled && li == s.ple_layer_idx &&
                (ple.embed_table != nullptr || (host_ple && host_ple->is_loaded() && (dPleRaw != nullptr || use_ple_vram_cache_for(T))))) {
                if (ple.embed_table != nullptr) {
                    int n_e = T * ple.embed_dim;
                    ple_embed_gather_kernel<<<(n_e + 255) / 256, 256, 0, st_main>>>(dTokIn, ple.embed_table, dPleIn, T, ple.embed_dim);
                } else {
                    launch_host_ple_dequant_layer1(T);
                }
                launch_ple_key_val_proj(T, st_main, /*legacy_tiled_ge16=*/false);
                if (use_w1_ple_lmhead) {
                    kernels::launch_ple_norm_gate_norm(
                        dPleKey, dX, dPleVal, ple.norm_key, ple.norm_query, ple.norm_conv,
                        dPleGV, dPleGVN_spec, T, H, st_main);
                } else {
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T, 4), 256, 0, st_main>>>(dPleKey, ple.norm_key, dPleKey, T, H);
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T, 4), 256, 0, st_main>>>(dX, ple.norm_query, dPleQ, T, H);
                    kernels::ple_gate_value_kernel<<<dim3(T, 4), 256, 0, st_main>>>(dPleKey, dPleQ, dPleVal, dPleGV, T, H);
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T, 4), 256, 0, st_main>>>(dPleGV, ple.norm_conv, dPleGVN_spec, T, H);
                }
                kernels::launch_ple_dilated_conv_tree(
                    dPleGV, dPleGVN_spec, dPleConvState, ple.conv_w, dTreePleConvTap, dX, T, 4 * H, st_main);
            }

            // 1) Attn HC Readout ONCE on all T tree nodes
            const bool attn_in_nvfp4 = (lw.type == LayerType::GDN) ? lw.gdn_qkvz.is_nvfp4() : lw.qsa_q_gate.is_nvfp4();
            const bool attn_in_fp8   = (lw.type == LayerType::GDN) ? lw.gdn_qkvz.is_fp8()   : lw.qsa_q_gate.is_fp8();
            const float* attn_inj_ptr = dInjZero;
            const bool attn_x_is_mxf4 = launch_hc_readout_step<false>(
                lw.attn_hc_gamma, lw.attn_hc_down, lw.attn_hc_up, lw.attn_hc_inj,
                lw.attn_hc_is_static, lw.attn_hc_static_gate, lw.attn_hc_gate_scalar,
                nullptr, nullptr, attn_in_nvfp4, T, nullptr, attn_inj_ptr, false, li,
                nullptr, 0, 0, pending_moe_wb.active() ? &pending_moe_wb : nullptr, attn_in_fp8);
            pending_moe_wb = {};

            // Rolling-KV v2/v3 `attn_gr` tap capture: stores [5, T, H] for all T tree nodes!
            if (capture_taps && dTapBuf != nullptr && tap_mode_attn_gr) {
                const bool tap_last_only = (T > tap_buf_cap);
                const int tap_T = tap_last_only ? 1 : T;
                const __nv_bfloat16* tap_src = tap_last_only ? (dY_in + static_cast<size_t>(T - 1) * H) : dY_in;
                const size_t tap_bytes = static_cast<size_t>(tap_T) * H * sizeof(__nv_bfloat16);
                for (int tp = 0; tp < 5; ++tp) {
                    if (tap_layers[tp] + 1 == li) {
                        OPTC_CK(cudaMemcpyAsync(
                            dTapBuf + static_cast<size_t>(tp) * tap_T * H,
                            tap_src, tap_bytes, cudaMemcpyDeviceToDevice, st_main));
                    }
                }
            }

            // 2) Exact Tree-16 GDN or QSA attention block -> writes block output into dY[T, H]
            if (lw.type == LayerType::GDN) {
                float* dec_dst  = spec_gdn_dec_all  + static_cast<size_t>(gi) * spec_T_cap * s.gdn_v_heads;
                float* beta_dst = spec_gdn_beta_all + static_cast<size_t>(gi) * spec_T_cap * s.gdn_v_heads;

                if (use_dual) {
                    OPTC_CK(cudaEventRecord(ev_fork, st_main));
                    OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                }
                kernels::launch_gdn_ab_gemv_gate_fused(
                    dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                    dec_dst, beta_dst, T, s.gdn_v_heads, H, aux_st, canonical_prefix_invariant);
                if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));

                launch_dense_main_prerot(dAttnRot, lw.gdn_qkvz, dTmp, T, st_main, nullptr, nullptr, false, dY_in, attn_x_is_mxf4);
                auto* dZ = dQsaBuf;
                auto* dQ = dZ + static_cast<size_t>(T) * C_v;
                auto* dK = spec_gdn_K_all + static_cast<size_t>(gi) * spec_T_cap * C_k;
                auto* dV = spec_gdn_V_all + static_cast<size_t>(gi) * spec_T_cap * C_v;
                auto* conv_in_dst = spec_gdn_conv_in_all + static_cast<size_t>(gi) * spec_T_cap * C_qkv;
                kernels::launch_gdn_conv1d_tree<int32_t>(
                    dTmp, gdn_conv[gi], lw.gdn_conv_w, dTreeGdnConvTap,
                    dQ, dK, dV, dZ, T, s.gdn_k_heads, s.gdn_v_heads, conv_in_dst, st_main);

                if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));

                const bool gdn_no_rot = lw.gdn_out_proj.is_nvfp4() || lw.gdn_out_proj.is_fp8();
                const bool skip_gdn_wht64 = (use_w8a1 || lw.gdn_out_proj.is_fp8()) && gdn_no_rot && !force_serial_gdn;
                if (force_serial_gdn) {
                    if (s.output_gate == OutputGateType::SIGMOID) {
                        gdn_tree_serial_ro_h64_kernel<128, true><<<dim3(s.gdn_v_heads, T), 256, 0, st_main>>>(
                            gdn_S[gi], dQ, dK, dV, dZ, dec_dst, beta_dst, lw.gdn_norm_w,
                            dTreeAncestorMask, dAttnRot, T, s.gdn_k_heads, s.gdn_v_heads);
                    } else {
                        gdn_tree_serial_ro_h64_kernel<128, false><<<dim3(s.gdn_v_heads, T), 256, 0, st_main>>>(
                            gdn_S[gi], dQ, dK, dV, dZ, dec_dst, beta_dst, lw.gdn_norm_w,
                            dTreeAncestorMask, dAttnRot, T, s.gdn_k_heads, s.gdn_v_heads);
                    }
                } else {
                    kernels::launch_gdn_tree_wy_ck16_ro_h64<int32_t>(
                        gdn_S[gi], dQ, dK, dV, dZ, dec_dst, beta_dst, lw.gdn_norm_w,
                        dTreeAncestorMask, dTreeParent,
                        reinterpret_cast<float*>(dTmp2), dAttnRot,
                        T, s.gdn_k_heads, s.gdn_v_heads, st_main, s.output_gate == OutputGateType::SIGMOID,
                        /*do_wht64=*/!skip_gdn_wht64);
                }
                if (gdn_no_rot && !skip_gdn_wht64) {
                    const int n_el = T * C_v;
                    fp16_wht64_inv_to_bf16_kernel<<<((n_el >> 6) + 3) / 4, 128, 0, st_main>>>(dAttnRot, n_el);
                }
                launch_dense_main_prerot(dAttnRot, lw.gdn_out_proj, dY, T, st_main, nullptr, nullptr, false, dAttnRot, false);
            } else {
                const int C_q  = s.qsa_q_heads * s.qsa_head_dim;
                const int C_kv = s.qsa_kv_heads * s.qsa_head_dim;
                const int32_t* sparse_ptr = nullptr;
                const int B_budget = s.idx_budget / 4;

                // Read-only QSA Indexer on st_aux: scores tree queries against COMMITTED blocks [0..(base_pos-1)/4] ONLY!
                // Saves raw tree K into `spec_qsa_idx_K_raw_all[qi]` without mutating live `qsa_idx_K_raw`/`qsa_idx_K_i8`!
                int qsa_shared_idx_group = 1;
                if (lw.qsa_idx_qk != nullptr) {
                    if (use_dual) {
                        OPTC_CK(cudaEventRecord(ev_fork, st_main));
                        OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                    }
                    const int N_qk = (s.idx_n_heads + 1) * s.idx_head_dim;
                    float* tree_k_raw_dst = (spec_qsa_idx_K_raw_all != nullptr)
                        ? (spec_qsa_idx_K_raw_all + static_cast<size_t>(qi) * spec_T_cap * s.idx_head_dim)
                        : nullptr;
                    if (use_w8a1 && !sparse_mode) {
                        // Wave 8A1 Dense fast-path: K-only 128-CTA warp GEMV (5x less weight HBM, ZERO score/topk launches!)
                        if (tree_k_raw_dst != nullptr) {
                            kernels::launch_qsa_indexer_k_only_proj_tidar(
                                dY_in, lw.qsa_idx_qk, tree_k_raw_dst, T, s.idx_n_heads, s.idx_head_dim, H, aux_st);
                        }
                    } else {
                        if (!(use_w5b_qsa_idx_tc && !canonical_prefix_invariant
                              && kernels::launch_qsa_indexer_qk_proj_tc(
                                  dY_in, lw.qsa_idx_qk, dIdxQK, tree_k_raw_dst, T, T, s.idx_n_heads, s.idx_head_dim, H, aux_st))) {
                            kernels::launch_qsa_indexer_qk_proj_tiled(dY_in, lw.qsa_idx_qk, dIdxQK, T, N_qk, H, aux_st, canonical_prefix_invariant);
                            if (tree_k_raw_dst != nullptr) {
                                save_qsa_idx_k_raw_kernel<<<T, s.idx_head_dim, 0, aux_st>>>(
                                    dIdxQK, tree_k_raw_dst, T, s.idx_n_heads, s.idx_head_dim);
                            }
                        }
                        // Launch ONLY `s.idx_n_heads` (Q heads only; skips h == idx_n_heads so K_ring_raw is untouched!)
                        kernels::qsa_indexer_norm_rope_compress_kernel<128, 64><<<dim3(T, s.idx_n_heads), 128, 0, aux_st>>>(
                            dIdxQK, lw.qsa_idx_qn, dPosIds, dIdxQi8, dIdxQsc, qsa_idx_K_raw[qi],
                            T, s.idx_n_heads, s.rope_theta, 1e-6f, idx_raw_ring_mask);

                        const bool run_lsa = use_lsa_indexer && !qsa_lsa_cent_i8.empty()
                                          && (lsa_n_clusters >= lsa_min_clusters) && !canonical_prefix_invariant;
                        if (run_lsa) {
                            const int P_use = std::min(std::min(lsa_P_buckets, 1024), lsa_n_clusters);
                            const int tail_cap = kernels::kLsaWardWindowBlks;
                            const int n_leaf = P_use * kernels::kLsaWardBucketSize;
                            const int n_cand = n_leaf + tail_cap;
                            kernels::launch_qsa_rows_int8(
                                dIdxQi8, dIdxQsc, qsa_lsa_cent_i8[qi], qsa_lsa_cent_sc[qi],
                                dIdxScores, T, lsa_n_clusters, s.idx_head_dim, 170, aux_st, nullptr);
                            kernels::lsa_small_topk_remap_kernel<false><<<T, 256, 0, aux_st>>>(
                                dIdxScores, nullptr, dLsaSelBkt, lsa_n_clusters, lsa_n_clusters, P_use);
                            kernels::lsa_stage2_leaf_rescore_with_tail_kernel<<<dim3(std::min(170, (n_cand + 3) / 4), T), 128, 0, aux_st>>>(
                                dIdxQi8, dIdxQsc, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], dLsaSelBkt, qsa_lsa_members[qi],
                                dTreeCommittedPos, dLsaNClusteredBlks, dLsaCandScores, dLsaCandIds, P_use, tail_cap);
                            kernels::lsa_small_topk_remap_kernel<false><<<T, 256, 0, aux_st>>>(
                                dLsaCandScores, dLsaCandIds, dSparseBlocks, n_cand, n_cand, B_budget);
                        } else if (use_w8a1 && use_w3c_qsa_topk_fp16 && B_budget <= 512 && s.idx_head_dim == 128) {
                            // Wave 8A1 Sparse fast-path: lossless FP16 INT8-TC scorer + 2-Pass SMEM-compacting TopK
                            __half* scores_h = reinterpret_cast<__half*>(dIdxScores);
                            if (use_defect_kidx_z2) {
                                kernels::launch_qsa_rows_defect_z2<true>(
                                    dIdxQi8, dIdxQsc, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                    scores_h, T, max_idx_blocks, 170, aux_st, dTreeCommittedPos);
                            } else {
                                kernels::launch_qsa_rows_int8_fp16(
                                    dIdxQi8, dIdxQsc, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                    scores_h, T, max_idx_blocks, s.idx_head_dim, aux_st, dTreeCommittedPos);
                            }
                            kernels::launch_qsa_indexer_topk_blocks_fp16_2pass(
                                scores_h, dTreeCommittedPos, dSparseBlocks, T, max_idx_blocks, B_budget, aux_st,
                                /*sort_asc=*/false);
                        } else {
                            if (use_defect_kidx_z2) {
                                kernels::launch_qsa_rows_defect_z2<false>(
                                    dIdxQi8, dIdxQsc, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                    dIdxScores, T, max_idx_blocks, 170, aux_st, dTreeCommittedPos);
                            } else {
                                kernels::launch_qsa_rows_int8(
                                    dIdxQi8, dIdxQsc, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                    dIdxScores, T, max_idx_blocks, s.idx_head_dim, 170, aux_st, dTreeCommittedPos, canonical_prefix_invariant);
                            }
                            if (canonical_prefix_invariant && spec_qsa_idx_K_raw_all != nullptr) {
                                const float* tree_k_raw = spec_qsa_idx_K_raw_all + static_cast<size_t>(qi) * spec_T_cap * s.idx_head_dim;
                                const int max_tail_blks = (T + 3) / 4 + 1;
                                qsa_indexer_fix_tree_tail_scores_kernel<128, 64><<<dim3(T, max_tail_blks), 128, 0, aux_st>>>(
                                    qsa_idx_K_raw[qi], tree_k_raw, lw.qsa_idx_kn, dPosIds, dTreeBasePos, dTreeAncestorMask,
                                    dIdxQi8, dIdxQsc, dIdxScores, T, s.idx_n_heads, max_idx_blocks,
                                    s.rope_theta, 1e-6f, idx_raw_ring_mask);
                                kernels::launch_qsa_indexer_topk_blocks(
                                    dIdxScores, dPosIds, dSparseBlocks, T, max_idx_blocks, B_budget, aux_st,
                                    idx_topk_ws.d_hist ? &idx_topk_ws : nullptr, /*sort_by_score=*/false, /*canonical=*/true);
                            } else {
                                kernels::launch_qsa_indexer_topk_blocks(
                                    dIdxScores, dTreeCommittedPos, dSparseBlocks, T, max_idx_blocks, B_budget, aux_st,
                                    idx_topk_ws.d_hist ? &idx_topk_ws : nullptr, /*sort_by_score=*/false);
                            }
                        }
                        sparse_ptr = dSparseBlocks;
                    }
                    if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));
                }

                // QKV projections + transient tree Q/K/V RoPE (ZERO writes to committed KV pages!)
                launch_dense_main_prerot(dAttnRot, lw.qsa_q_gate, dTmp, T, st_main, nullptr, nullptr, false, dY_in, attn_x_is_mxf4);
                launch_dense_main_prerot(dAttnRot, lw.qsa_kv, dTmp2, T, st_main, nullptr, nullptr, false, dY_in, attn_x_is_mxf4);
                kernels::launch_qsa_tree_norm_rope_transient(
                    dTmp, dTmp2, dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                    lw.qsa_q_norm, lw.qsa_k_norm, dPosIds,
                    T, s.qsa_q_heads, s.qsa_kv_heads, st_main, s.rope_theta, 1e-6f, 2 * C_q, 2 * C_kv);

                if (lw.qsa_idx_qk != nullptr && use_dual) {
                    OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                }

                uint8_t* k8_ptr = (!qsa_KV_k8v8.empty()) ? qsa_KV_k8v8[qi] : nullptr;
                float*   sc_ptr = (!qsa_KV_sc.empty())   ? qsa_KV_sc[qi]   : nullptr;
                if (k8_ptr == nullptr || sc_ptr == nullptr) {
                    throw std::runtime_error("OptcEngine::enqueue_tree_verify_body: K8V8 KV pages required (unsupported with --k4v4-only-kv; load with force_k8v8_kv=true)");
                }
                const bool qsa_rot = !lw.qsa_o_proj.is_nvfp4() && !lw.qsa_o_proj.is_fp8();
                const int32_t* hot_slots_ptr = nullptr;
                if (cold_kv_enabled && cold_kv != nullptr) {
                    const int32_t max_comm = (cur_pos > 0) ? (cur_pos - 1) : 0;
                    for (int t = 0; t < T; ++t) cold_kv->h_pos_io[t] = max_comm;
                    cold_kv->resolve_attention_slots(qi, cold_kv->h_pos_io, sparse_ptr, T, B_budget, k8_ptr, sc_ptr, st_main);
                    hot_slots_ptr = cold_kv->d_sparse_hot_slots;
                }
                if (canonical_prefix_invariant) {
                    kernels::launch_qsa_flash_decode_k8v8_tree_canonical(
                        dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                        reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table,
                        dPosIds, dTreeBasePos, dTreeAncestorMask, sparse_ptr, B_budget,
                        dTmp + C_q, dPm, dPl, dPo, dAttnRot,
                        T, s.qsa_q_heads, s.qsa_kv_heads, /*fuse_h64_rot=*/qsa_rot, st_main, 2 * C_q,
                        hot_slots_ptr);
                } else if (use_w8a1) {
                    // Wave 8A1: Blackwell Tensor-Core Tree QSA (S=1 Dense zero-part_o / S=4 Sparse L2-hot part_o!)
                    kernels::launch_qsa_flash_decode_k8v8_tree_tc(
                        dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                        reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table,
                        dTreeBasePos, dTreeAncestorMask, sparse_ptr, B_budget,
                        dTmp + C_q, dPm, dPl, dPo, dAttnRot,
                        T, s.qsa_q_heads, s.qsa_kv_heads, /*fuse_h64_rot=*/qsa_rot, st_main, 2 * C_q,
                        hot_slots_ptr);
                } else {
                    kernels::launch_qsa_flash_decode_k8v8_tree(
                        dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                        reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table,
                        /*base_pos=*/0, dTreeAncestorMask, sparse_ptr, B_budget,
                        dTmp + C_q, dPm, dPl, dPo, dAttnRot,
                        T, s.qsa_q_heads, s.qsa_kv_heads, /*fuse_h64_rot=*/qsa_rot, st_main, 2 * C_q,
                        hot_slots_ptr, dTreeBasePos, /*quant_tree_k8v8=*/false);
                }
                launch_dense_main_prerot(dAttnRot, lw.qsa_o_proj, dY, T, st_main, nullptr, nullptr, false, dAttnRot, false);
            }

            // 3) Attn writeback + MLP HC readout ONCE on all T tree nodes
            const float* mlp_inj_ptr = dInjZero;
            const bool mlp_x_is_mxf4 = launch_hc_readout_step<true>(
                lw.mlp_hc_gamma, lw.mlp_hc_down, lw.mlp_hc_up, lw.mlp_hc_inj,
                lw.mlp_hc_is_static, lw.mlp_hc_static_gate, lw.mlp_hc_gate_scalar,
                attn_inj_ptr, lw.attn_hc_static_inj, lw.shared_gate_up.is_nvfp4(), T, nullptr, mlp_inj_ptr, false, li,
                nullptr, 0, 0, nullptr, lw.shared_gate_up.is_fp8());

            // 4) Dual-Stream Concurrent MoE || Shared Expert ONCE on all T tree nodes
            if (use_dual) {
                OPTC_CK(cudaEventRecord(ev_fork, st_main));
                OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
            }
            if (can_use_fp8_shared_gu_swiglu_dec(lw.shared_gate_up, lw.shared_down, T, false)) {
                kernels::launch_fp8_e4m3_shared_gu_swiglu_decode(
                    dY_in, lw.shared_gate_up.fp8, lw.shared_gate_up.fp8_sc, dSw_s,
                    T, s.shared_intermediate, lw.shared_gate_up.K, aux_st);
                launch_dense_aux_prerot(dSw_s, lw.shared_down, dY_sh, T, aux_st, nullptr, nullptr, false, dSw_s, false);
            } else {
            launch_dense_aux_prerot(dAttnRot, lw.shared_gate_up, dTmp_s, T, aux_st, nullptr, nullptr, false, dY_in, mlp_x_is_mxf4, mlp_x_is_mxf4);
            if (lw.shared_down.is_nvfp4()) {
                launch_shared_down_nvfp4(lw.shared_down, T, aux_st);
            } else if (lw.shared_down.is_fp8()) {
                const int sw_n = T * s.shared_intermediate;
                swiglu_bf16_kernel<<<(sw_n + 255) / 256, 256, 0, aux_st>>>(dTmp_s, dSw_s, T, s.shared_intermediate);
                launch_dense_aux_prerot(dSw_s, lw.shared_down, dY_sh, T, aux_st, nullptr, nullptr, false, dSw_s, false);
            } else if (use_w2_shared_swiglu && !canonical_prefix_invariant && (s.shared_intermediate % 64 == 0)) {
                kernels::launch_shared_swiglu_h64_rot(dTmp_s, dXrot_s, T, s.shared_intermediate, aux_st);
                launch_dense_aux_prerot(dXrot_s, lw.shared_down, dY_sh, T, aux_st, nullptr, nullptr);
            } else {
                int sw_n = T * s.shared_intermediate;
                swiglu_bf16_kernel<<<(sw_n + 255) / 256, 256, 0, aux_st>>>(dTmp_s, dSw_s, T, s.shared_intermediate);
                launch_h64_linear_v3(dSw_s, dXrot_s, lw.shared_down, dY_sh, T, aux_st, nullptr, canonical_prefix_invariant, nullptr, nullptr);
            }
            }
            if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));
            if (use_dual && precompute_next_mixer_li >= 0) {
                loop_adapter->launch_mixer_precompute_async(precompute_next_mixer_li, pass, T, st_aux, /*wait_s_prev=*/false);
            }

            const bool allow_defer_wb = can_defer_moe_wb_to_next_attn_hc(li, T);
            run_moe_and_epilogue(lw, mlp_inj_ptr, T, li, /*use_tc_prefill=*/false, use_dual, /*spec_read_only=*/true,
                                 /*parent_idx=*/dTreeParent, /*branch_len=*/0, allow_defer_wb, &pending_moe_wb, prev_moe_wb_deferred);
            prev_moe_wb_deferred = pending_moe_wb.active();

            if (capture_taps && dTapBuf != nullptr && !tap_mode_attn_gr) {
                const bool tap_last_only = (T > tap_buf_cap);
                const int tap_T = tap_last_only ? 1 : T;
                const __nv_bfloat16* tap_src = tap_last_only ? (dX + static_cast<size_t>(T - 1) * 4 * H) : dX;
                for (int tp = 0; tp < 5; ++tp) {
                    if (tap_layers[tp] == li) {
                        hc4_mean_to_tap_kernel<<<(tap_T * H + 255) / 256, 256, 0, st_main>>>(
                            tap_src, dTapBuf + static_cast<size_t>(tp) * tap_T * H, tap_T, H);
                    }
                }
            }
        };

        if (!loop_enabled()) {
            int gdn_i = 0, qsa_i = 0;
            for (int li = 0; li < s.n_layers; ++li) {
                const bool is_gdn = (layers[li].type == LayerType::GDN);
                run_layer(li, is_gdn ? gdn_i++ : -1, is_gdn ? -1 : qsa_i++, 0, true);
            }
        } else {
            const int c0 = loop_adapter->core_start();
            const int c1 = loop_adapter->core_end();
            for (int li = 0; li < c0; ++li) {
                run_layer(li, gdn_slot_of(li, 0), qsa_slot_of(li, 0), 0, true);
            }
            loop_adapter->save_anchor(dX, T, st_main);
            for (int pass = 0; pass < loop_depth; ++pass) {
                if (pass > 0) {
                    loop_adapter->save_s_prev(dX, T, st_main);
                    loop_adapter->apply_workspace_entry(dX, pass, T, st_main);
                }
                const bool is_last_pass = (pass == loop_depth - 1);
                const bool async_mixer = use_dual && loop_kernels::loop_mixer_async_enabled();
                int precomputed_mixer_li = -1;
                for (int li = c0; li < c1; ++li) {
                    if (pass > 0 && loop_adapter->is_mixer_layer(li)) {
                        if (precomputed_mixer_li == li) {
                            loop_adapter->launch_mixer_finish(dX, li, pass, T, st_main, /*wait_precompute=*/true);
                            precomputed_mixer_li = -1;
                        } else {
                            loop_adapter->apply_cross_pass_mixer(dX, li, pass, T, st_main);
                        }
                    }
                    const int next_mixer = (pass > 0 && async_mixer && (li + 1 < c1) && loop_adapter->is_mixer_layer(li + 1)) ? (li + 1) : -1;
                    run_layer(li, gdn_slot_of(li, pass), qsa_slot_of(li, pass), pass, is_last_pass, next_mixer);
                    if (next_mixer >= 0) precomputed_mixer_li = next_mixer;
                }
            }
            for (int li = c1; li < s.n_layers; ++li) {
                run_layer(li, gdn_slot_of(li, 0), qsa_slot_of(li, 0), 0, true);
            }
        }

        // 5) Final `hyper_connection_mixer` + L39 tap capture + INT6-g32 LM Head + Sampler/Argmax ONCE on all T nodes!
        launch_final_hc_step(dX, T);
        if (dTapBuf != nullptr && tap_mode_attn_gr) {
            const bool tap_last_only = (T > tap_buf_cap);
            const int tap_T = tap_last_only ? 1 : T;
            const __nv_bfloat16* tap_src = (tap_last_only && T > 1) ? (dY + static_cast<size_t>(T - 1) * H) : dY;
            const size_t tap_bytes = static_cast<size_t>(tap_T) * H * sizeof(__nv_bfloat16);
            for (int tp = 0; tp < 5; ++tp) {
                if (tap_layers[tp] + 1 == s.n_layers) {
                    OPTC_CK(cudaMemcpyAsync(
                        dTapBuf + static_cast<size_t>(tp) * tap_T * H,
                        tap_src, tap_bytes, cudaMemcpyDeviceToDevice, st_main));
                }
            }
        }
        const bool run_tail_hook = static_cast<bool>(tail_draft_hook)
                                && use_dual && (dTapBuf != nullptr) && (T <= tap_buf_cap)
                                && (tail_draft_hook_max_T <= 0 || T <= tail_draft_hook_max_T);
        if (run_tail_hook) {
            OPTC_CK(cudaEventRecord(ev_fork, st_main));
            OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
            tail_draft_hook(dTapBuf, dX, T, st_aux);
            OPTC_CK(cudaEventRecord(ev_join, st_aux));
        }
        enqueue_lm_head_and_sample(dY, dPosIds, T, use_dev_sampler, 0, argmax_only, false, false, extract_dist);
        if (run_tail_hook) {
            OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
        }
    }

    // Capture Tree-16/32 Read-Only Speculative Verify Dual-Stream CUDA Graph(s) for bucket T_g in {4, 8, ..., 32}!
    void capture_tree_verify_graph(int T_g) {
        if (T_g < 1 || T_g > kTreeVerifyMaxNodes || T_g > spec_T_cap || T_g > max_batch_cap) return;
        ensure_fixed_origin_gdn();
        if (tree_verify_graphs.count(T_g)) {
            cudaGraphExecDestroy(tree_verify_graphs[T_g]);
            tree_verify_graphs.erase(T_g);
        }
        if (tree_verify_argmax_graphs.count(T_g)) {
            cudaGraphExecDestroy(tree_verify_argmax_graphs[T_g]);
            tree_verify_argmax_graphs.erase(T_g);
        }
        if (tree_verify_sampled_graphs.count(T_g)) {
            cudaGraphExecDestroy(tree_verify_sampled_graphs[T_g]);
            tree_verify_sampled_graphs.erase(T_g);
        }
        if (tree_verify_sparse_graphs.count(T_g)) {
            cudaGraphExecDestroy(tree_verify_sparse_graphs[T_g]);
            tree_verify_sparse_graphs.erase(T_g);
        }
        if (tree_verify_sparse_argmax_graphs.count(T_g)) {
            cudaGraphExecDestroy(tree_verify_sparse_argmax_graphs[T_g]);
            tree_verify_sparse_argmax_graphs.erase(T_g);
        }
        if (tree_verify_sparse_sampled_graphs.count(T_g)) {
            cudaGraphExecDestroy(tree_verify_sparse_sampled_graphs[T_g]);
            tree_verify_sparse_sampled_graphs.erase(T_g);
        }
        wait_prefix_d2h_host();
        OPTC_CK(cudaStreamSynchronize(st_main));
        const bool split_dense_sparse = !canonical_prefix_invariant && kernels::optc_use_w8a1_t32();
        auto capture_one = [&](bool use_dev_sampler, bool argmax_only, bool sparse_mode, bool extract_dist = false) -> cudaGraphExec_t {
            cudaGraph_t graph = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
            enqueue_tree_verify_body(T_g, use_dev_sampler, argmax_only, sparse_mode, extract_dist);
            OPTC_CK(cudaStreamEndCapture(st_main, &graph));
            cudaGraphExec_t exec = nullptr;
            OPTC_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            OPTC_CK(cudaGraphDestroy(graph));
            return exec;
        };

        const bool can_extract_dist = (T_g <= 64 && (d_topk_dist_mapped != nullptr || d_topk_dist_fallback != nullptr));
        tree_verify_graphs[T_g] = capture_one(/*use_dev_sampler=*/true, /*argmax_only=*/false, /*sparse_mode=*/!split_dense_sparse, /*extract_dist=*/false);
        tree_verify_graph_sample[T_g] = current_sample_key();
        tree_verify_graph_mapped[T_g] = want_mapped_out(T_g);
        if (can_use_lmhead_tc(T_g)) {
            tree_verify_argmax_graphs[T_g] = capture_one(/*use_dev_sampler=*/false, /*argmax_only=*/true, /*sparse_mode=*/!split_dense_sparse, /*extract_dist=*/false);
        }
        if (can_extract_dist) {
            tree_verify_sampled_graphs[T_g] = capture_one(/*use_dev_sampler=*/true, /*argmax_only=*/false, /*sparse_mode=*/!split_dense_sparse, /*extract_dist=*/true);
        }
        if (split_dense_sparse) {
            tree_verify_sparse_graphs[T_g] = capture_one(/*use_dev_sampler=*/true, /*argmax_only=*/false, /*sparse_mode=*/true, /*extract_dist=*/false);
            if (can_use_lmhead_tc(T_g)) {
                tree_verify_sparse_argmax_graphs[T_g] = capture_one(/*use_dev_sampler=*/false, /*argmax_only=*/true, /*sparse_mode=*/true, /*extract_dist=*/false);
            }
            if (can_extract_dist) {
                tree_verify_sparse_sampled_graphs[T_g] = capture_one(/*use_dev_sampler=*/true, /*argmax_only=*/false, /*sparse_mode=*/true, /*extract_dist=*/true);
            }
        }
        OPTC_CK(cudaStreamSynchronize(st_main));
    }

    // Exact Tree-16 Host-RAM PLE n-gram gather: hashes every node along its EXACT tree-ancestor chain,
    // then issues ONE concurrent `PrefetchVirtualMemory` + parallel worker-pool copy across all T*16 pages!
    void prepare_host_ple_tree(const TreeVerifyPlan& plan, int T_run, bool allow_anchor_prefetch = false) {
        if (use_ple_vram_cache_for(T_run)) {
            upload_host_ple_vram_cache_tree(plan.token_ids.data(), plan.parent_idx.data(), plan.size, T_run, allow_anchor_prefetch);
            return;
        }
        if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
            sync_pending_prefill_ple_io();
            gather_host_ple_raw_tree_with_anchor_prefetch(
                plan.token_ids.data(), plan.parent_idx.data(), plan.size, T_run, h_ple_raw_pinned, allow_anchor_prefetch);
            OPTC_CK(cudaMemcpyAsync(
                dPleRaw, h_ple_raw_pinned,
                static_cast<size_t>(T_run) * host_ple->token_bytes(),
                cudaMemcpyHostToDevice, st_main));
        }
    }

    // Exact Read-Only `Tree-16` Speculative Verify (Eager or CUDA-Graphed across T in {4, 8, 12, 16})!
    // Returns `plan.size` target next-token predictions `preds[0 .. plan.size - 1]` (plus optional `[plan.size, V]` logits).
    // Leaves ALL live engine state untouched; follow with `commit_spec_state_tree(plan, win_nodes)`!
    std::vector<int32_t> forward_tokens_spec_verify_tree(
        const TreeVerifyPlan& plan,
        bool force_eager = false,
        std::vector<float>* out_logits = nullptr
    ) {
        wait_pending_commit_on(st_main);
        if (plan.size < 1 || plan.size > kTreeVerifyMaxNodes) {
            throw std::invalid_argument("OptcEngine::forward_tokens_spec_verify_tree: invalid plan.size");
        }
        const int max_d = plan.max_depth();
        if (cur_pos + max_d + 1 > max_seq_cap) {
            throw std::out_of_range(
                "OptcEngine::forward_tokens_spec_verify_tree: cur_pos(" + std::to_string(cur_pos) +
                ") + max_depth+1(" + std::to_string(max_d + 1) + ") exceeds max_seq_cap(" + std::to_string(max_seq_cap) + ")");
        }
        ensure_fixed_origin_gdn();
        note_kv_high_water(cur_pos + max_d + 1);

        int T_run = plan.size;
        cudaGraphExec_t graph_exec = nullptr;
        if (!force_eager && !cold_kv_enabled) {
            auto git = tree_verify_graphs.find(plan.size);
            if (git != tree_verify_graphs.end()) {
                graph_exec = git->second;
                T_run = plan.size;
            } else {
                const int bucket = TreeVerifyPlan::pack_bucket_4(plan.size, kTreeVerifyMaxNodes);
                auto bit = tree_verify_graphs.find(bucket);
                if (bit != tree_verify_graphs.end()) {
                    graph_exec = bit->second;
                    T_run = bucket;
                }
            }
        }

        const int committed_last = (cur_pos > 0) ? (cur_pos - 1) : 0;
        const bool packed_h2d = use_packed_h2d && !canonical_prefix_invariant && h_io_packed != nullptr && d_io_packed != nullptr;
        TreeDeviceMeta& tm = packed_h2d
            ? *reinterpret_cast<TreeDeviceMeta*>(h_io_packed + io_off_tm)
            : h_io_pinned->tree_meta;
        int32_t* h_tok = packed_h2d ? reinterpret_cast<int32_t*>(h_io_packed + io_off_tok) : h_io_pinned->tok;
        int32_t* h_pos = packed_h2d ? reinterpret_cast<int32_t*>(h_io_packed + io_off_pos) : h_io_pinned->pos;
        tm.base_pos = cur_pos;
        for (int t = 0; t < plan.size; ++t) {
            const size_t ti = static_cast<size_t>(t);
            h_tok[t]            = plan.token_ids[ti];
            h_pos[t]            = cur_pos + plan.depth[ti];
            tm.ancestor_mask[t] = plan.ancestor_mask[ti];
            tm.parent[t]        = plan.parent_idx[ti];
            tm.gdn_conv_tap[t * 3 + 0] = plan.gdn_conv_tap[ti][0];
            tm.gdn_conv_tap[t * 3 + 1] = plan.gdn_conv_tap[ti][1];
            tm.gdn_conv_tap[t * 3 + 2] = plan.gdn_conv_tap[ti][2];
            tm.ple_conv_tap[t * 3 + 0] = plan.ple_conv_tap[ti][0];
            tm.ple_conv_tap[t * 3 + 1] = plan.ple_conv_tap[ti][1];
            tm.ple_conv_tap[t * 3 + 2] = plan.ple_conv_tap[ti][2];
            tm.committed_pos[t] = committed_last;
        }
        // Pad unused bucket tail slots as safe leaf children of root 0 (zero effect on active nodes 0..plan.size-1!)
        for (int t = plan.size; t < T_run; ++t) {
            h_tok[t]            = plan.token_ids[0];
            h_pos[t]            = cur_pos + 1;
            tm.ancestor_mask[t] = 1u | (static_cast<uint32_t>(1u) << t);
            tm.parent[t]        = 0;
            tm.gdn_conv_tap[t * 3 + 0] = 0;
            tm.gdn_conv_tap[t * 3 + 1] = -1;
            tm.gdn_conv_tap[t * 3 + 2] = -2;
            tm.ple_conv_tap[t * 3 + 0] = -2;
            tm.ple_conv_tap[t * 3 + 1] = -5;
            tm.ple_conv_tap[t * 3 + 2] = -8;
            tm.committed_pos[t] = committed_last;
        }

        if (packed_h2d) {
            sync_pending_prefill_ple_io();
            fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(h_io_packed + io_off_sp), /*apply_batch_pen=*/false);
            size_t copy_end = io_off_pos + static_cast<size_t>(T_run) * sizeof(int32_t);
            if (use_ple_vram_cache_for(T_run)) {
                OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_tm, h_io_packed + io_off_tm, copy_end - io_off_tm, cudaMemcpyHostToDevice, st_main));
                upload_host_ple_vram_cache_tree(plan.token_ids.data(), plan.parent_idx.data(), plan.size, T_run, /*allow_anchor_prefetch=*/true);
            } else {
                if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
                    gather_host_ple_raw_tree_with_anchor_prefetch(
                        plan.token_ids.data(), plan.parent_idx.data(), plan.size, T_run, h_ple_raw_pinned, /*allow_anchor_prefetch=*/true);
                    copy_end = io_off_ple + static_cast<size_t>(T_run) * host_ple->token_bytes();
                }
                OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_tm, h_io_packed + io_off_tm, copy_end - io_off_tm, cudaMemcpyHostToDevice, st_main));
            }
        } else {
            OPTC_CK(cudaMemcpyAsync(dTokIn,    h_tok, T_run * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dPosIds,   h_pos, T_run * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dTreeMeta, &tm,   sizeof(TreeDeviceMeta),  cudaMemcpyHostToDevice, st_main));
            prepare_host_ple_tree(plan, T_run, /*allow_anchor_prefetch=*/true);
            if (graph_exec != nullptr) upload_sample_params(/*apply_batch_pen=*/false);
        }

        const bool want_argmax_only = use_w5b_lmhead_argmax_only && can_use_lmhead_tc(T_run)
                                   && (out_logits == nullptr)
                                   && !(sample_temperature > 0.0f && sample_top_k > 1);
        const bool tree_sparse = (cur_pos > rt.shape.idx_budget);
        bool out_mapped = false;
        if (graph_exec != nullptr) {
            cudaGraphExec_t launch_exec = graph_exec;
            if (tree_sparse) {
                auto sit = tree_verify_sparse_graphs.find(T_run);
                if (sit != tree_verify_sparse_graphs.end()) launch_exec = sit->second;
            }
            if (want_argmax_only) {
                if (tree_sparse && tree_verify_sparse_argmax_graphs.count(T_run)) {
                    launch_exec = tree_verify_sparse_argmax_graphs[T_run];
                } else {
                    auto ait = tree_verify_argmax_graphs.find(T_run);
                    if (ait != tree_verify_argmax_graphs.end()) launch_exec = ait->second;
                }
            }
            OPTC_CK(cudaGraphLaunch(launch_exec, st_main));
            out_mapped = tree_verify_graph_mapped[T_run];
            last_out_was_mapped = out_mapped;
        } else {
            enqueue_tree_verify_body(T_run, /*use_dev_sampler=*/false, /*argmax_only=*/want_argmax_only, /*sparse_mode=*/tree_sparse);
            out_mapped = last_out_was_mapped;
        }

        std::vector<int32_t> preds(static_cast<size_t>(plan.size));
        if (out_mapped && h_out_mapped != nullptr) {
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(preds.data(), h_out_mapped, static_cast<size_t>(plan.size) * sizeof(int32_t));
        } else {
            OPTC_CK(cudaMemcpyAsync(h_io_pinned->out, rt.scratch.out_tokens, static_cast<size_t>(plan.size) * sizeof(int32_t), cudaMemcpyDeviceToHost, st_main));
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::memcpy(preds.data(), h_io_pinned->out, static_cast<size_t>(plan.size) * sizeof(int32_t));
        }
        last_tap_T = (dTapBuf != nullptr && T_run <= tap_buf_cap) ? T_run : 1;

        if (out_logits != nullptr) {
            const size_t n_lg = static_cast<size_t>(plan.size) * static_cast<size_t>(rt.shape.vocab_size);
            out_logits->resize(n_lg);
            OPTC_CK(cudaMemcpy(out_logits->data(), rt.scratch.logits, n_lg * sizeof(float), cudaMemcpyDeviceToHost));
        }
        return preds;
    }

    // Wave G4: Single-Sync Read-Only Sampled Tree-16/32 Speculative Verify (`t > 0`):
    // Runs 40L tree verify + LM-Head + Top-K Stage-1 + `extract_target_topk_probs_stage2_dev_kernel`
    // inside ONE CUDA graph directly into mapped pinned `TargetTopKDist[plan.size]` -> 1 graph launch, 1 sync!
    const kernels::TargetTopKDist* forward_tokens_spec_verify_tree_sampled(
        const TreeVerifyPlan& plan,
        bool force_eager = false
    ) {
        wait_pending_commit_on(st_main);
        if (plan.size < 1 || plan.size > kTreeVerifyMaxNodes) {
            throw std::invalid_argument("OptcEngine::forward_tokens_spec_verify_tree_sampled: invalid plan.size");
        }
        const int max_d = plan.max_depth();
        if (cur_pos + max_d + 1 > max_seq_cap) {
            throw std::out_of_range(
                "OptcEngine::forward_tokens_spec_verify_tree_sampled: cur_pos(" + std::to_string(cur_pos) +
                ") + max_depth+1(" + std::to_string(max_d + 1) + ") exceeds max_seq_cap(" + std::to_string(max_seq_cap) + ")");
        }
        ensure_fixed_origin_gdn();
        note_kv_high_water(cur_pos + max_d + 1);

        const bool tree_sparse = (cur_pos > rt.shape.idx_budget);
        int T_run = plan.size;
        cudaGraphExec_t graph_exec = nullptr;
        if (!force_eager && !cold_kv_enabled) {
            auto lookup_sd = [&](int sz) -> cudaGraphExec_t {
                if (tree_sparse) {
                    auto sit = tree_verify_sparse_sampled_graphs.find(sz);
                    if (sit != tree_verify_sparse_sampled_graphs.end()) return sit->second;
                }
                auto git = tree_verify_sampled_graphs.find(sz);
                if (git != tree_verify_sampled_graphs.end()) return git->second;
                return nullptr;
            };
            graph_exec = lookup_sd(plan.size);
            if (graph_exec != nullptr) {
                T_run = plan.size;
            } else {
                const int bucket = TreeVerifyPlan::pack_bucket_4(plan.size, kTreeVerifyMaxNodes);
                graph_exec = lookup_sd(bucket);
                if (graph_exec != nullptr) T_run = bucket;
            }
        }

        const int committed_last = (cur_pos > 0) ? (cur_pos - 1) : 0;
        const bool packed_h2d = use_packed_h2d && !canonical_prefix_invariant && h_io_packed != nullptr && d_io_packed != nullptr;
        TreeDeviceMeta& tm = packed_h2d
            ? *reinterpret_cast<TreeDeviceMeta*>(h_io_packed + io_off_tm)
            : h_io_pinned->tree_meta;
        int32_t* h_tok = packed_h2d ? reinterpret_cast<int32_t*>(h_io_packed + io_off_tok) : h_io_pinned->tok;
        int32_t* h_pos = packed_h2d ? reinterpret_cast<int32_t*>(h_io_packed + io_off_pos) : h_io_pinned->pos;
        tm.base_pos = cur_pos;
        for (int t = 0; t < plan.size; ++t) {
            const size_t ti = static_cast<size_t>(t);
            h_tok[t]            = plan.token_ids[ti];
            h_pos[t]            = cur_pos + plan.depth[ti];
            tm.ancestor_mask[t] = plan.ancestor_mask[ti];
            tm.parent[t]        = plan.parent_idx[ti];
            tm.gdn_conv_tap[t * 3 + 0] = plan.gdn_conv_tap[ti][0];
            tm.gdn_conv_tap[t * 3 + 1] = plan.gdn_conv_tap[ti][1];
            tm.gdn_conv_tap[t * 3 + 2] = plan.gdn_conv_tap[ti][2];
            tm.ple_conv_tap[t * 3 + 0] = plan.ple_conv_tap[ti][0];
            tm.ple_conv_tap[t * 3 + 1] = plan.ple_conv_tap[ti][1];
            tm.ple_conv_tap[t * 3 + 2] = plan.ple_conv_tap[ti][2];
            tm.committed_pos[t] = committed_last;
        }
        for (int t = plan.size; t < T_run; ++t) {
            h_tok[t]            = plan.token_ids[0];
            h_pos[t]            = cur_pos + 1;
            tm.ancestor_mask[t] = 1u | (static_cast<uint32_t>(1u) << t);
            tm.parent[t]        = 0;
            tm.gdn_conv_tap[t * 3 + 0] = 0;
            tm.gdn_conv_tap[t * 3 + 1] = -1;
            tm.gdn_conv_tap[t * 3 + 2] = -2;
            tm.ple_conv_tap[t * 3 + 0] = -2;
            tm.ple_conv_tap[t * 3 + 1] = -5;
            tm.ple_conv_tap[t * 3 + 2] = -8;
            tm.committed_pos[t] = committed_last;
        }

        if (packed_h2d) {
            sync_pending_prefill_ple_io();
            fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(h_io_packed + io_off_sp), /*apply_batch_pen=*/false);
            size_t copy_end = io_off_pos + static_cast<size_t>(T_run) * sizeof(int32_t);
            if (use_ple_vram_cache_for(T_run)) {
                OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_tm, h_io_packed + io_off_tm, copy_end - io_off_tm, cudaMemcpyHostToDevice, st_main));
                upload_host_ple_vram_cache_tree(plan.token_ids.data(), plan.parent_idx.data(), plan.size, T_run, /*allow_anchor_prefetch=*/true);
            } else {
                if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
                    gather_host_ple_raw_tree_with_anchor_prefetch(
                        plan.token_ids.data(), plan.parent_idx.data(), plan.size, T_run, h_ple_raw_pinned, /*allow_anchor_prefetch=*/true);
                    copy_end = io_off_ple + static_cast<size_t>(T_run) * host_ple->token_bytes();
                }
                OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_tm, h_io_packed + io_off_tm, copy_end - io_off_tm, cudaMemcpyHostToDevice, st_main));
            }
        } else {
            OPTC_CK(cudaMemcpyAsync(dTokIn,    h_tok, T_run * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dPosIds,   h_pos, T_run * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dTreeMeta, &tm,   sizeof(TreeDeviceMeta),  cudaMemcpyHostToDevice, st_main));
            prepare_host_ple_tree(plan, T_run, /*allow_anchor_prefetch=*/true);
            upload_sample_params(/*apply_batch_pen=*/false);
        }

        if (graph_exec != nullptr) {
            OPTC_CK(cudaGraphLaunch(graph_exec, st_main));
        } else {
            enqueue_tree_verify_body(T_run, /*use_dev_sampler=*/true, /*argmax_only=*/false, /*sparse_mode=*/tree_sparse, /*extract_dist=*/true);
        }
        last_tap_T = (dTapBuf != nullptr && T_run <= tap_buf_cap) ? T_run : 1;

        if (d_topk_dist_mapped != nullptr) {
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::atomic_thread_fence(std::memory_order_acquire);
            return h_topk_dist_mapped;
        }
        OPTC_CK(cudaMemcpyAsync(
            h_topk_dist_fallback.data(), d_topk_dist_fallback,
            static_cast<size_t>(plan.size) * sizeof(kernels::TargetTopKDist),
            cudaMemcpyDeviceToHost, st_main));
        OPTC_CK(cudaStreamSynchronize(st_main));
        return h_topk_dist_fallback.data();
    }

    // Gather non-contiguous winning-path taps from `dTapBuf[5, last_tap_T, H]` into `[n_commit, 5, H]`
    // ready for `RollingKvArDrafterV3::ingest_taps(dst_flat_taps, n_commit, stream)`!
    void gather_winning_path_taps(
        const int32_t* win_nodes,
        int n_commit,
        __nv_bfloat16* dst_flat_taps,
        cudaStream_t stream = nullptr,
        int n_taps = 5
    ) {
        if (dTapBuf == nullptr || dst_flat_taps == nullptr || win_nodes == nullptr || n_commit <= 0) return;
        if (n_commit > kTreeVerifyMaxNodes) {
            throw std::invalid_argument("OptcEngine::gather_winning_path_taps: n_commit exceeds kTreeVerifyMaxNodes");
        }
        cudaStream_t st = (stream != nullptr) ? stream : st_main;
        std::memcpy(h_io_pinned->tree_win_tap, win_nodes, static_cast<size_t>(n_commit) * sizeof(int32_t));
        OPTC_CK(cudaMemcpyAsync(dTreeWinNodesTap, h_io_pinned->tree_win_tap, static_cast<size_t>(n_commit) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        const int H = rt.shape.hidden_size;
        const int tot = n_commit * n_taps * H;
        gather_tree_path_taps_kernel<<<(tot + 255) / 256, 256, 0, st>>>(
            dTapBuf, dTreeWinNodesTap, dst_flat_taps, last_tap_T, n_commit, n_taps, H);
    }

    // Zero-Replay Exact `Tree-16` Winning-Path State Commit across ALL 40 layers!
    // Commits ONLY `win_nodes[0 .. n_commit - 1]` into live `(gdn_S, gdn_conv, dPleConvState, ple_history, QSA KV, QSA Indexer, dTapBuf, cur_pos)`.
    // Wave G4: Optional `commit_st` (e.g. `st_commit`) overlaps tree commit with next round's `draft_graph`!
    void commit_spec_state_tree(const TreeVerifyPlan& plan, const std::vector<int32_t>& win_nodes, cudaStream_t commit_st = nullptr, bool fork_already_recorded = false) {
        if (commit_pending) {
            // Ensure prior async commit finished reading h_io_pinned->tree_commit before overwriting it!
            OPTC_CK(cudaEventSynchronize(ev_commit_done));
            commit_pending = false;
        }
        wait_pending_prefix_d2h_on(st_main);
        const int n_commit = static_cast<int>(win_nodes.size());
        if (n_commit <= 0) return;
        if (n_commit > kTreeVerifyMaxNodes || n_commit > plan.size) {
            throw std::invalid_argument("OptcEngine::commit_spec_state_tree: invalid win_nodes size");
        }
        const bool use_cold_kv = (cold_kv_enabled && cold_kv != nullptr);
        cudaStream_t cst = (commit_st != nullptr && !use_lsa_indexer && !use_cold_kv) ? commit_st : st_main;
        const bool is_async_commit = (cst != st_main);
        if (is_async_commit) {
            if (!fork_already_recorded) OPTC_CK(cudaEventRecord(ev_commit_fork, st_main));
            OPTC_CK(cudaStreamWaitEvent(cst, ev_commit_fork, 0));
        }
        const auto& s = rt.shape;
        const int H = s.hidden_size;
        const int n_gdn = static_cast<int>(gdn_S.size());

        std::array<int32_t, kTreeVerifyMaxNodes> win_toks{};
        for (int k = 0; k < n_commit; ++k) {
            const int node = win_nodes[static_cast<size_t>(k)];
            if (node < 0 || node >= plan.size) {
                throw std::invalid_argument("OptcEngine::commit_spec_state_tree: win_node out of range");
            }
            h_io_pinned->tree_commit.win[k]        = node;
            h_io_pinned->tree_commit.commit_pos[k] = cur_pos + k;
            win_toks[static_cast<size_t>(k)] = plan.token_ids[static_cast<size_t>(node)];
        }
        if (use_packed_h2d && !canonical_prefix_invariant && dTreeCommitIo != nullptr) {
            OPTC_CK(cudaMemcpyAsync(dTreeCommitIo, &h_io_pinned->tree_commit, sizeof(TreeCommitIo), cudaMemcpyHostToDevice, cst));
        } else {
            OPTC_CK(cudaMemcpyAsync(dTreeWinNodes,  h_io_pinned->tree_commit.win,        static_cast<size_t>(n_commit) * sizeof(int32_t), cudaMemcpyHostToDevice, cst));
            OPTC_CK(cudaMemcpyAsync(dTreeCommitPos, h_io_pinned->tree_commit.commit_pos, static_cast<size_t>(n_commit) * sizeof(int32_t), cudaMemcpyHostToDevice, cst));
        }

        // 1) All 30 GDN layers' S + conv_state commit along winning tree path (1..32 nodes)!
        if (n_gdn > 0) {
            const int C_qkv = (2 * s.gdn_k_heads + s.gdn_v_heads) * s.gdn_head_dim;
            if (force_serial_gdn) {
                gdn_commit_tree_path_serial_all_layers_kernel<128><<<dim3(s.gdn_v_heads, n_gdn), 256, 0, cst>>>(
                    gdn_S_all, gdn_conv_all,
                    spec_gdn_K_all, spec_gdn_V_all, spec_gdn_dec_all, spec_gdn_beta_all, spec_gdn_conv_in_all,
                    dTreeWinNodes, n_commit, spec_T_cap, s.gdn_k_heads, s.gdn_v_heads);
            } else if (n_commit >= 4) {
                // Chunked WY CK=16 commit (1 chunk for 4..16, 2 chunks for 17..32) + 1-launch conv commit!
                for (int off = 0; off < n_commit; off += 16) {
                    const int c = std::min(16, n_commit - off);
                    kernels::launch_gdn_commit_state_all_layers(
                        gdn_S_all, spec_gdn_K_all, spec_gdn_V_all, spec_gdn_dec_all, spec_gdn_beta_all,
                        c, spec_T_cap, s.gdn_k_heads, s.gdn_v_heads, n_gdn, cst, nullptr, off, nullptr, dTreeWinNodes);
                }
                kernels::gdn_conv_commit_all_layers_kernel<<<dim3((C_qkv + 255) / 256, n_gdn), 256, 0, cst>>>(
                    gdn_conv_all, spec_gdn_conv_in_all, n_commit, spec_T_cap, C_qkv, dTreeWinNodes);
            } else {
                kernels::launch_gdn_commit_tree_path_all_layers(
                    gdn_S_all, gdn_conv_all,
                    spec_gdn_K_all, spec_gdn_V_all, spec_gdn_dec_all, spec_gdn_beta_all, spec_gdn_conv_in_all,
                    dTreeWinNodes, n_commit, spec_T_cap, n_gdn, s.gdn_k_heads, s.gdn_v_heads, cst);
            }
        }

        // 2) Layer-1 PLE dilated conv1d state + Host PLE n-gram history along winning tokens
        if (ple.enabled && dPleConvState && dPleGVN_spec &&
            (ple.embed_table != nullptr || (host_ple && host_ple->is_loaded()))) {
            kernels::launch_ple_commit_tree_path(dPleGVN_spec, dTreeWinNodes, dPleConvState, n_commit, 4 * H, cst);
        }
        if (host_ple && host_ple->is_loaded()) {
            ple_history = ple_history.advanced(win_toks.data(), n_commit, host_ple->params().eos);
            invalidate_anchor_ple_prefetch();
        }

        // 3) All 10 QSA layers: scatter winning K_tree/V_tree -> permanent KV pages + update QSA Indexer!
        if (use_cold_kv) {
            for (int k = 0; k < n_commit; ++k) cold_kv->h_pos_io[k] = cur_pos + k;
        }
        const int max_touched = (n_commit + 3) / 4 + 1;
        const int n_qsa_slots = static_cast<int>(qsa_layer_of_slot.size());
        for (int qi = 0; qi < n_qsa_slots; ++qi) {
            const int li = qsa_layer_of_slot[static_cast<size_t>(qi)];
            if (li < 0) continue;
            const auto& lw = layers[li];
            uint8_t* k8_ptr = (!qsa_KV_k8v8.empty()) ? qsa_KV_k8v8[qi] : nullptr;
            float*   sc_ptr = (!qsa_KV_sc.empty())   ? qsa_KV_sc[qi]   : nullptr;
            if (k4v4_only_kv && k8_ptr == nullptr) {
                throw std::runtime_error("OptcEngine::commit_spec_state_tree: tree commit requires K8V8 KV pages (unsupported with --k4v4-only-kv)");
            }
            const int32_t* scatter_phys_ptr = nullptr;
            if (use_cold_kv && k8_ptr != nullptr) {
                cold_kv->prepare_scatter_slots(qi, cold_kv->h_pos_io, n_commit, k8_ptr, sc_ptr, cst);
                scatter_phys_ptr = cold_kv->d_scatter_phys_blk;
            }
            kernels::launch_qsa_commit_tree_path_k8v8(
                dQsaTreeK[qi], dQsaTreeV[qi], dTreeWinNodes, cur_pos, n_commit, s.qsa_kv_heads,
                k8_ptr, sc_ptr, d_page_table, cst,
                qsa_K_pages[qi], qsa_V_pages[qi], scatter_phys_ptr);

            if (lw.qsa_idx_qk != nullptr && !qsa_idx_K_raw.empty() && spec_qsa_idx_K_raw_all != nullptr) {
                const float* idx_src = spec_qsa_idx_K_raw_all + static_cast<size_t>(qi) * spec_T_cap * s.idx_head_dim;
                restore_qsa_idx_k_raw_tree_kernel<<<n_commit, s.idx_head_dim, 0, cst>>>(
                    idx_src, dTreeWinNodes, qsa_idx_K_raw[qi], n_commit, cur_pos, s.idx_head_dim, idx_raw_ring_mask);
                if (use_defect_kidx_z2) {
                    kernels::launch_qsa_indexer_pack_defect_z2(
                        qsa_idx_K_raw[qi], lw.qsa_idx_kn, dTreeCommitPos, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                        n_commit, 1e-6f, idx_raw_ring_mask, cst);
                } else {
                    kernels::qsa_indexer_pack_blocks_kernel<128, 64><<<max_touched, 128, 0, cst>>>(
                        qsa_idx_K_raw[qi], lw.qsa_idx_kn, dTreeCommitPos, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                        n_commit, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                }
            }
        }

        // 4) Compact the 5 aligned DMTP taps of last winning node -> slot 0 (stride 1)
        if (dTapBuf != nullptr && last_tap_T > 1 && last_tap_T <= tap_buf_cap) {
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
            const int last_node = win_nodes[static_cast<size_t>(n_commit - 1)];
            for (int tp = 0; tp < 5; ++tp) {
                __nv_bfloat16* dst = dTapBuf + static_cast<size_t>(tp) * H;
                const __nv_bfloat16* src = dTapBuf + (static_cast<size_t>(tp) * last_tap_T + last_node) * H;
                if (src != dst) {
                    OPTC_CK(cudaMemcpyAsync(dst, src, row_bytes, cudaMemcpyDeviceToDevice, cst));
                }
            }
            last_tap_T = 1;
        }

        commit_router_ema_slot(win_nodes[static_cast<size_t>(n_commit - 1)], cst);
        cur_pos += n_commit;
        note_kv_high_water(cur_pos);
        if (is_async_commit) {
            OPTC_CK(cudaEventRecord(ev_commit_done, cst));
            commit_pending = true;
        } else {
            maybe_update_lsa_clusters();
        }
    }

    // ========================================================================
    // Wave 3D1 — Asymmetric Zero-Extra-HBM `MoE-TiDAR` Single-Pass Dual-Mode Decode!
    //   - Evaluates `T_tot = T_ver + T_msk` (`T_ver in [1..16]`, `T_msk in [0..16]`, primary `16 + 16 = 32`)
    //     in ONE CUDA-graphed forward pass matching `tools/optc-train/train_moonshot_tidar_and_sticky.py` byte-for-byte:
    //       * Prefix `0 .. T_ver - 1`:      Causal Verify (0-ULP zero-leakage invariance vs `forward_tokens_spec_verify`!)
    //       * Suffix `T_ver .. T_tot - 1`:  Bidirectional `[MASK]` next-round draft tokens!
    //   - MoE Router uses `launch_router_topk_sort_tidar(..., T_ver, T_tot, ...)` restricting mask tokens strictly
    //     to `e in U_verify` -> ZERO extra HBM expert reads, executed by `launch_moe_nvfp4_mxf4_n16_persist170`!
    //   - 100% READ-ONLY on live `(gdn_S, gdn_conv, dPleConvState, ple_history, QSA KV, QSA Indexer)`!
    //   - Follow with `commit_tidar_state(n_accept)` to commit `0 .. n_accept - 1` into live state!
    // ========================================================================
    uint64_t tidar_graph_key(int T_ver, int T_msk, bool sparse_mode) const {
        const uint64_t has_lora  = (solospec_adapter != nullptr && solospec_adapter->is_loaded()) ? 1ULL : 0ULL;
        const uint64_t reuse_bit = tidar_verifier_reuse ? 1ULL : 0ULL;
        const uint64_t pool_k    = static_cast<uint64_t>(std::max(0, std::min(tidar_draft_shared_topk, 31)));
        const uint64_t stats_bit = (d_tidar_u_stats != nullptr) ? 1ULL : 0ULL;
        const uint64_t exit_l    = (solospec_adapter != nullptr && solospec_adapter->has_early_exit())
                                 ? static_cast<uint64_t>(solospec_adapter->exit_layer & 0x7F) : 0ULL;
        const uint64_t canon_bit = canonical_prefix_invariant ? 1ULL : 0ULL;
        return static_cast<uint64_t>(T_ver & 0x3F)
             | (static_cast<uint64_t>(T_msk & 0x3F) << 6)
             | ((sparse_mode ? 1ULL : 0ULL) << 12)
             | (has_lora << 13)
             | (reuse_bit << 14)
             | (pool_k << 15)
             | (stats_bit << 20)
             | (exit_l << 21)
             | (canon_bit << 28);
    }

    void invalidate_tidar_graphs() {
        for (auto& kv : tidar_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tidar_logits_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tidar_argmax_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : tidar_pass_a_fused_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : duallane_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : duallane_logits_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : duallane_argmax_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : commit_prefix_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : gdn_prefill_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        gdn_prefill_graphs.clear();
        tidar_graphs.clear();
        tidar_logits_graphs.clear();
        tidar_argmax_graphs.clear();
        tidar_pass_a_fused_graphs.clear();
        tidar_graph_sample.clear();
        tidar_graph_mapped.clear();
        duallane_graphs.clear();
        duallane_logits_graphs.clear();
        duallane_argmax_graphs.clear();
        duallane_graph_mapped.clear();
    }

    void run_moe_and_epilogue_tidar(
        const LayerWeights& lw, const float* mlp_inj_ptr,
        int T_ver, int T_tot, int li, bool use_dual,
        int copy_row0_to_t = -1,
        bool allow_defer_moe_wb = false,
        kernels::HcDeferredMoeWb* out_deferred_wb = nullptr,
        bool prev_moe_wb_deferred = false
    ) {
        const auto& s = rt.shape;
        const int H = s.hidden_size;
        const int K = s.layer_top_k[li];
        const bool is_static_mlp = lw.mlp_hc_is_static;
        const int U_bound_T = tidar_verifier_reuse ? T_ver : T_tot;
        const int U_grid = (U_bound_T * K < s.n_experts) ? (U_bound_T * K) : s.n_experts;

        const int min_dec_t = (w3c_moe_decode_tc_min_t < 2) ? 2 : w3c_moe_decode_tc_min_t;
        const bool can_w3c_dec = use_w3c_moe_decode_tc && !canonical_prefix_invariant
                              && (rt.decode_moe_mxf4_mode == 0) && (T_tot >= min_dec_t) && (T_tot <= 32)
                              && (rt.scratch.moe_dec_max_T >= T_tot) && (rt.scratch.moe_mxf4_dec_ws.d_sync != nullptr)
                              && (rt.scratch.moe_mxf4_dec_ws.y_f32 != nullptr)
                              && ((H % 256) == 0) && ((s.moe_intermediate % 128) == 0);
        const bool want_w9b_moe = can_w3c_dec && !canonical_prefix_invariant && kernels::optc_use_w9b_moe()
                               && kernels::optc_use_w5b5_moe() && rt.scratch.moe_mxf4_dec_ws.has_splitm_tiles();
        const kernels::MoeSplitMTileTable splitm_tbl = rt.scratch.moe_mxf4_dec_ws.splitm_table();
        bool wrote_splitm = false;

        // Wave 6D/6E/9B Verifier-Expert-Reuse / Unrestricted A/B Router (0B stack, 0 spills, optional dup row0 + pooled top-K + LJF Split-M tiles!)
        kernels::RouterCausalEmaArgs ema_args{};
        const kernels::RouterCausalEmaArgs* ema_ptr =
            fill_router_ema_args(li, /*read_only=*/true, ema_args) ? &ema_args : nullptr;
        int32_t* layer_u_stats = (d_tidar_u_stats != nullptr) ? (d_tidar_u_stats + static_cast<size_t>(li) * 3) : nullptr;
        const int reuse_split = tidar_verifier_reuse ? T_ver : 0;
        const int pool_k      = tidar_verifier_reuse ? tidar_draft_shared_topk : 0;
        launch_router_topk_sort_t64(
            dY_in, lw.moe.w_gate, rt.scratch.logits, rt.scratch.raw_exp, rt.scratch.raw_w,
            rt.scratch.d_U_active, rt.scratch.active_exp, rt.scratch.tok_offsets,
            rt.scratch.tok_ids, rt.scratch.tok_weights, rt.scratch.tok_slot_map,
            T_tot, H, s.n_experts, K, st_main, ema_ptr,
            reuse_split, pool_k, canonical_prefix_invariant, layer_u_stats, T_ver, copy_row0_to_t,
            want_w9b_moe ? &splitm_tbl : nullptr, &wrote_splitm);

        if (can_w3c_dec) {
            const bool fuse_f32_wb     = !canonical_prefix_invariant && kernels::optc_use_w8a2_moe()
                                      && kernels::optc_use_w5b5_moe() && !is_static_mlp && (T_tot >= 2);
            const bool use_splitm      = want_w9b_moe && wrote_splitm;
            const int  max_tiles_exact = std::min(T_tot * K, U_grid + std::max(0, (T_tot * K - U_grid) / 16));
            const int  splitm_grid_y   = tidar_verifier_reuse ? std::min(max_tiles_exact, 64) : max_tiles_exact;
            const bool skip_zero_y     = want_w9b_moe && (li > 0) && !prev_moe_wb_deferred;
            const bool self_zero_y     = want_w9b_moe;
            if (use_w3c_moe_decode_1t || use_w5b_moe_1t_decode) {
                kernels::launch_moe_nvfp4_mxf4_n16_persist170<false>(
                    dY_in,
                    lw.moe.wg_q4, lw.moe.wg_s1, lw.moe.wg_s2,
                    lw.moe.wu_q4, lw.moe.wu_s1, lw.moe.wu_s2,
                    lw.moe.wd_q4, lw.moe.wd_s1, lw.moe.wd_s2,
                    rt.scratch.active_exp, rt.scratch.tok_offsets, rt.scratch.tok_ids,
                    rt.scratch.tok_weights,
                    rt.scratch.moe_mxf4_dec_ws, rt.scratch.moe_out_slots,
                    T_tot, U_grid, H, s.moe_intermediate, st_main, rt.scratch.d_U_active, 0, fuse_f32_wb,
                    use_splitm, splitm_grid_y, skip_zero_y, self_zero_y);
            } else {
                kernels::launch_moe_nvfp4_mxf4_n16_persist170<true>(
                    dY_in,
                    lw.moe.wg_q4, lw.moe.wg_s1, lw.moe.wg_s2,
                    lw.moe.wu_q4, lw.moe.wu_s1, lw.moe.wu_s2,
                    lw.moe.wd_q4, lw.moe.wd_s1, lw.moe.wd_s2,
                    rt.scratch.active_exp, rt.scratch.tok_offsets, rt.scratch.tok_ids,
                    rt.scratch.tok_weights,
                    rt.scratch.moe_mxf4_dec_ws, rt.scratch.moe_out_slots,
                    T_tot, U_grid, H, s.moe_intermediate, st_main, rt.scratch.d_U_active, 0, fuse_f32_wb,
                    use_splitm, splitm_grid_y, skip_zero_y, self_zero_y);
            }
            if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
            if (!is_static_mlp) {
                if (fuse_f32_wb) {
                    if (allow_defer_moe_wb && out_deferred_wb != nullptr) {
                        out_deferred_wb->moe_y_f32  = rt.scratch.moe_mxf4_dec_ws.y_f32;
                        out_deferred_wb->shared_out = dY_sh;
                        out_deferred_wb->mlp_x_in   = dY_in;
                        out_deferred_wb->w_sh_gate  = lw.shared_expert_gate;
                        out_deferred_wb->prev_inj   = mlp_inj_ptr;
                    } else if (self_zero_y) {
                        kernels::moe_f32_shared_hc_wb_kernel<true><<<dim3(T_tot, 4), 128, 0, st_main>>>(
                            rt.scratch.moe_mxf4_dec_ws.y_f32, dY_sh, dY_in,
                            lw.shared_expert_gate, mlp_inj_ptr, dX, T_tot, H);
                    } else {
                        kernels::moe_f32_shared_hc_wb_kernel<false><<<dim3(T_tot, 4), 128, 0, st_main>>>(
                            rt.scratch.moe_mxf4_dec_ws.y_f32, dY_sh, dY_in,
                            lw.shared_expert_gate, mlp_inj_ptr, dX, T_tot, H);
                    }
                } else {
                    kernels::moe_bf16_shared_hc_wb_kernel<<<T_tot, 256, 0, st_main>>>(
                        rt.scratch.moe_out_slots, dY_sh, dY_in,
                        lw.shared_expert_gate, mlp_inj_ptr, dX, T_tot, H);
                }
            } else {
                kernels::bf16_gated_shared_add_kernel<<<T_tot, 256, 0, st_main>>>(
                    rt.scratch.moe_out_slots, dY_sh, dY_in, lw.shared_expert_gate, T_tot, H);
                kernels::launch_hc_static_writeback_bf16(dX, rt.scratch.moe_out_slots, lw.mlp_hc_static_inj, T_tot, H, st_main);
            }
            return;
        }

        // Deterministic Grouped-Slots Fallback (canonical_prefix_invariant, small T_tot < min_dec_t, or mini models; supports T_tot <= 32!)
        kernels::launch_moe_nvfp4_to_slots(
            dY_in,
            lw.moe.wg_q4, lw.moe.wg_s1, lw.moe.wg_s2,
            lw.moe.wu_q4, lw.moe.wu_s1, lw.moe.wu_s2,
            lw.moe.wd_q4, lw.moe.wd_s1, lw.moe.wd_s2,
            rt.scratch.active_exp, rt.scratch.tok_offsets, rt.scratch.tok_ids,
            rt.scratch.tok_weights,
            rt.scratch.moe_mid, rt.scratch.moe_out_slots,
            T_tot, U_grid, H, s.moe_intermediate, st_main, rt.scratch.d_U_active);
        if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
        if (!is_static_mlp) {
            const int red_chunks = (H >= 1024) ? 8 : 1;
            kernels::moe_reduce_shared_hc_wb_kernel<<<dim3(T_tot, red_chunks), 128, 0, st_main>>>(
                rt.scratch.moe_out_slots, rt.scratch.tok_slot_map, dY_sh, dY_in,
                lw.shared_expert_gate, mlp_inj_ptr, dX, T_tot, K, H);
        } else {
            kernels::moe_deterministic_reduce_vec_kernel<<<T_tot, 256, 0, st_main>>>(
                rt.scratch.moe_out_slots, rt.scratch.tok_slot_map, dY, T_tot, K, H);
            kernels::bf16_gated_shared_add_kernel<<<T_tot, 256, 0, st_main>>>(dY, dY_sh, dY_in, lw.shared_expert_gate, T_tot, H);
            kernels::launch_hc_static_writeback_bf16(dX, dY, lw.mlp_hc_static_inj, T_tot, H, st_main);
        }
    }

    struct TidarStageProfile {
        double hc_ms     = 0.0;
        double dense_ms  = 0.0;
        double gdn_ms    = 0.0;
        double qsa_ms    = 0.0;
        double moe_ms    = 0.0;
        double lmhead_ms = 0.0;
        double ple_ms    = 0.0;
        double sum_ms() const { return ple_ms + hc_ms + dense_ms + gdn_ms + qsa_ms + moe_ms + lmhead_ms; }
    };

    void launch_dense_tidar_prerot(
        const __nv_bfloat16* xrot, const H64Int6WeightView& w, __nv_bfloat16* y,
        int T, cudaStream_t st, bool is_aux,
        const __nv_bfloat16* x_bf16 = nullptr, bool x_already_mxf4 = false
    ) {
        if (!w.is_nvfp4() && !w.is_int8() && !w.is_fp8() && T > 16 && T <= 32 && ((w.N % 16) == 0) && ((w.K % 256) == 0)) {
            float*    sk_buf  = is_aux ? dDenseSplitK_aux : dDenseSplitK_main;
            uint32_t* sk_done = is_aux ? dSplitKDone_aux  : dSplitKDone_main;
            kernels::launch_h64_int6_tc_tidar32(xrot, w.qlo, w.qhi, w.sc, y, T, w.N, w.K, st, sk_buf, sk_done);
            return;
        }
        if (is_aux) {
            launch_dense_aux_prerot(xrot, w, y, T, st, nullptr, nullptr, false, x_bf16, x_already_mxf4, x_already_mxf4);
        } else {
            launch_dense_main_prerot(xrot, w, y, T, st, nullptr, nullptr, false, x_bf16, x_already_mxf4);
        }
    }

    void enqueue_tidar_body(
        int T_ver, int T_msk, bool sparse_mode, bool use_dev_sampler = false,
        TidarStageProfile* prof = nullptr, bool argmax_only = false, bool force_tc_lmhead = false,
        int pass_a_lm_tail_mode = 0, int pass_a_tree_mode = 0,
        int pass_a_k_top = 20, int pass_a_tree_size = 16, int pass_a_mask_id = -1
    ) {
        const auto& s = rt.shape;
        const int T_tot = T_ver + T_msk;
        if (T_ver < 1 || T_ver > 16 || T_msk < 0 || T_msk > 16 || T_tot > 32 || T_ver > spec_T_cap || T_tot > max_batch_cap) {
            throw std::invalid_argument("OptcEngine::enqueue_tidar_body: requires T_ver in [1,16], T_msk in [0,16], T_tot <= 32");
        }
        const int H = s.hidden_size;
        const int C_k = s.gdn_k_heads * s.gdn_head_dim;
        const int C_v = s.gdn_v_heads * s.gdn_head_dim;
        const int C_qkv = 2 * C_k + C_v;
        const bool use_dual = (prof == nullptr) && !(single_stream_t1 && T_tot == 1);
        cudaStream_t aux_st = use_dual ? st_aux : st_main;
        const bool fp16_tc_hc = (T_tot > 16); // High-occupancy T=32 136-CTA/128-CTA exact FP16 MMA HC!

        cudaEvent_t pev0 = nullptr, pev1 = nullptr;
        if (prof != nullptr) {
            OPTC_CK(cudaEventCreate(&pev0));
            OPTC_CK(cudaEventCreate(&pev1));
        }
        auto prof_begin = [&]() { if (prof) OPTC_CK(cudaEventRecord(pev0, st_main)); };
        auto prof_end   = [&](double& dst) {
            if (prof) {
                OPTC_CK(cudaEventRecord(pev1, st_main));
                OPTC_CK(cudaEventSynchronize(pev1));
                float ms = 0.0f;
                OPTC_CK(cudaEventElapsedTime(&ms, pev0, pev1));
                dst += static_cast<double>(ms);
            }
        };

        kernels::launch_embed_to_hc4(dTokIn, embed_tokens, dX, T_tot, H, st_main);
        const bool has_solospec   = (solospec_adapter != nullptr && solospec_adapter->is_loaded() && T_msk > 0);
        const bool has_early_exit = has_solospec && solospec_adapter->has_early_exit()
                                 && (solospec_adapter->exit_layer < s.n_layers);
        const int  exit_L         = has_early_exit ? solospec_adapter->exit_layer : s.n_layers;
        const bool use_w10a       = !canonical_prefix_invariant && optc_use_w10a_fast_2p();
        const bool use_w8c2_lora  = has_solospec && use_w10a && optc_use_w8c2_lora();
        if (has_solospec) {
            // Draft-row-only [MASK]+pos_embed or soft-carry top-8 embedding mix (rows 0..T_ver-1 untouched!)
            solospec_adapter->launch_inject_draft_embed_hc4(embed_tokens, dX, T_ver, T_msk, H, st_main);
        }

        int gdn_i = 0, qsa_i = 0;
        kernels::HcDeferredMoeWb pending_moe_wb{};
        bool prev_moe_wb_deferred = false;
        for (int li = 0; li < s.n_layers; ++li) {
            const auto& lw = layers[li];

            if (has_early_exit && li == exit_L) {
                // Option B Early-Exit: snapshot draft 4-stream HC states dX[T_ver..T_tot-1] -> st_lora bridge!
                solospec_adapter->launch_early_exit_bridge_async(
                    dX + static_cast<size_t>(T_ver) * 4 * H, T_msk, H, st_main);
            }
            const bool shrunk         = has_early_exit && (li >= exit_L);
            const int  T_cur          = shrunk ? T_ver : T_tot;
            const int  T_msk_cur      = shrunk ? 0     : T_msk;
            const bool lora_cur       = has_solospec && !shrunk;
            const bool w8c2_lora_cur  = use_w8c2_lora && !shrunk;
            const bool fp16_tc_hc_cur = (T_cur > 16);

            // 0) Exact Layer-1 PLE Injection (100% read-only on dPleConvState; copies 0..T_ver-1 -> dPleGVN_spec for commit!)
            if (ple.enabled && li == s.ple_layer_idx &&
                (ple.embed_table != nullptr || (host_ple && host_ple->is_loaded() && (dPleRaw != nullptr || use_ple_vram_cache_for(T_cur))))) {
                prof_begin();
                const int T_ple = (shrunk || (has_solospec && solospec_adapter->zero_ple_draft)) ? T_ver : T_cur;
                if (ple.embed_table != nullptr) {
                    const int n_e = T_ple * ple.embed_dim;
                    ple_embed_gather_kernel<<<(n_e + 255) / 256, 256, 0, st_main>>>(dTokIn, ple.embed_table, dPleIn, T_ple, ple.embed_dim);
                } else {
                    launch_host_ple_dequant_layer1(T_ple);
                }
                launch_ple_key_val_proj(T_ple, st_main, /*legacy_tiled_ge16=*/true);
                if (use_w1_ple_lmhead) {
                    kernels::launch_ple_norm_gate_norm(
                        dPleKey, dX, dPleVal, ple.norm_key, ple.norm_query, ple.norm_conv,
                        dPleGV, dPleGVN, T_ple, H, st_main);
                } else {
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T_ple, 4), 256, 0, st_main>>>(dPleKey, ple.norm_key, dPleKey, T_ple, H);
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T_ple, 4), 256, 0, st_main>>>(dX, ple.norm_query, dPleQ, T_ple, H);
                    kernels::ple_gate_value_kernel<<<dim3(T_ple, 4), 256, 0, st_main>>>(dPleKey, dPleQ, dPleVal, dPleGV, T_ple, H);
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T_ple, 4), 256, 0, st_main>>>(dPleGV, ple.norm_conv, dPleGVN, T_ple, H);
                }
                kernels::ple_dilated_conv_add_kernel<false><<<(4 * H + 255) / 256, 256, 0, st_main>>>(
                    dPleGV, dPleGVN, dPleConvState, ple.conv_w, dX, T_ple, 4 * H, s.ple_conv_dilation);
                if (dPleGVN_spec != nullptr) {
                    OPTC_CK(cudaMemcpyAsync(
                        dPleGVN_spec, dPleGVN,
                        static_cast<size_t>(T_ver) * 4 * H * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, st_main));
                }
                prof_end(prof->ple_ms);
            }

            // 1) Attn HC Readout ONCE on all T_cur tokens (136-CTA/128-CTA exact FP16 MMA!)
            prof_begin();
            const bool attn_in_nvfp4 = (lw.type == LayerType::GDN) ? lw.gdn_qkvz.is_nvfp4() : lw.qsa_q_gate.is_nvfp4();
            const bool attn_in_fp8   = (lw.type == LayerType::GDN) ? lw.gdn_qkvz.is_fp8()   : lw.qsa_q_gate.is_fp8();
            const float* attn_inj_ptr = dInjZero;
            const bool attn_x_is_mxf4 = launch_hc_readout_step<false>(
                lw.attn_hc_gamma, lw.attn_hc_down, lw.attn_hc_up, lw.attn_hc_inj,
                lw.attn_hc_is_static, lw.attn_hc_static_gate, lw.attn_hc_gate_scalar,
                nullptr, nullptr, attn_in_nvfp4, T_cur, nullptr, attn_inj_ptr, fp16_tc_hc_cur, li,
                nullptr, 0, 0, pending_moe_wb.active() ? &pending_moe_wb : nullptr, attn_in_fp8);
            pending_moe_wb = {};
            prof_end(prof->hc_ms);

            // Rolling-KV v2/v3 `attn_gr` tap capture
            if (dTapBuf != nullptr && tap_mode_attn_gr) {
                const int tap_T = (T_ver <= tap_buf_cap) ? T_ver : 1;
                const __nv_bfloat16* tap_src = (tap_T == 1) ? (dY_in + static_cast<size_t>(T_ver - 1) * H) : dY_in;
                const size_t tap_bytes = static_cast<size_t>(tap_T) * H * sizeof(__nv_bfloat16);
                for (int tp = 0; tp < 5; ++tp) {
                    if (tap_layers[tp] + 1 == li) {
                        OPTC_CK(cudaMemcpyAsync(
                            dTapBuf + static_cast<size_t>(tp) * tap_T * H,
                            tap_src, tap_bytes, cudaMemcpyDeviceToDevice, st_main));
                    }
                }
            }

            // 2) Dual-Mode GDN (30L) or Asymmetric Bidirectional QSA (10L)
            if (lw.type == LayerType::GDN) {
                const int gi = gdn_i++;
                float* spec_dec_dst  = spec_gdn_dec_all  + static_cast<size_t>(gi) * spec_T_cap * s.gdn_v_heads;
                float* spec_beta_dst = spec_gdn_beta_all + static_cast<size_t>(gi) * spec_T_cap * s.gdn_v_heads;

                const bool fused_gdn_lora = lora_cur && solospec_adapter->layer_uses_fused_gdn(li);
                const bool fast_gdn_in    = w8c2_lora_cur && solospec_adapter->can_fast_gdn_in(li);
                const int  T_ab_base      = fused_gdn_lora ? T_ver : T_cur;
                if (use_dual) {
                    OPTC_CK(cudaEventRecord(ev_fork, st_main));
                    OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                }
                prof_begin();
                if (T_ab_base > 8 && T_ab_base <= 32) {
                    // Wave 3F1: 256-CTA 4-tok/CTA exact GEMV a/b gate (100% SM saturation @ T=32!)
                    kernels::launch_gdn_ab_gemv_gate_tidar(
                        dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                        dDec, dBeta, T_ab_base, s.gdn_v_heads, H, aux_st);
                } else {
                    kernels::launch_gdn_ab_gemv_gate_fused(
                        dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                        dDec, dBeta, T_ab_base, s.gdn_v_heads, H, aux_st);
                }
                if (lora_cur && !fused_gdn_lora) {
                    solospec_adapter->launch_gdn_ab_lora_patch(
                        li, dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                        dDec, dBeta, T_ver, T_msk_cur, s.gdn_v_heads, H, aux_st);
                }
                prof_end(prof->gdn_ms);
                if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));

                prof_begin();
                if (fast_gdn_in) {
                    solospec_adapter->launch_gdn_in_stage1_and_ab_overlap(
                        li, dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                        dDec, dBeta, T_ver, T_msk_cur, s.gdn_v_heads, H, st_main);
                }
                launch_dense_tidar_prerot(dAttnRot, lw.gdn_qkvz, dTmp, T_cur, st_main, /*is_aux=*/false, dY_in, attn_x_is_mxf4);
                if (fast_gdn_in) {
                    solospec_adapter->launch_gdn_qkvz_stage2_fast(li, dTmp, T_ver, T_msk_cur, C_qkv, C_v, st_main);
                } else if (lora_cur) {
                    solospec_adapter->launch_gdn_qkvz_lora(li, dY_in, dTmp, T_ver, T_msk_cur, C_qkv, C_v, st_main);
                }
                prof_end(prof->dense_ms);

                prof_begin();
                auto* dZ = dQsaBuf;
                auto* dQ = dZ + static_cast<size_t>(T_cur) * C_v;
                auto* dK = dQ + static_cast<size_t>(T_cur) * C_k;
                auto* dV = dK + static_cast<size_t>(T_cur) * C_k;
                auto* spec_conv_dst = spec_gdn_conv_in_all + static_cast<size_t>(gi) * spec_T_cap * C_qkv;
                auto* spec_K_dst    = spec_gdn_K_all       + static_cast<size_t>(gi) * spec_T_cap * C_k;
                auto* spec_V_dst    = spec_gdn_V_all       + static_cast<size_t>(gi) * spec_T_cap * C_v;
                kernels::launch_gdn_split_conv1d_silu_l2norm_tidar(
                    dTmp, gdn_conv[gi], lw.gdn_conv_w, dQ, dK, dV, dZ,
                    T_ver, T_cur, s.gdn_k_heads, s.gdn_v_heads, spec_conv_dst, spec_K_dst, spec_V_dst, st_main);

                if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                if (fast_gdn_in) {
                    solospec_adapter->wait_gdn_ab_overlap(st_main);
                } else if (fused_gdn_lora) {
                    solospec_adapter->launch_gdn_ab_lora_from_fused_h(
                        li, dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                        dDec, dBeta, T_ver, T_msk_cur, s.gdn_v_heads, H, st_main);
                }

                const bool gdn_no_rot = lw.gdn_out_proj.is_nvfp4() || lw.gdn_out_proj.is_fp8();
                const bool skip_gdn_wht64 = !canonical_prefix_invariant && (kernels::optc_use_w8a1_t32() || lw.gdn_out_proj.is_fp8())
                                         && gdn_no_rot && !force_serial_gdn;
                if (force_serial_gdn) {
                    OPTC_CK(cudaMemcpyAsync(spec_dec_dst,  dDec,  static_cast<size_t>(T_ver) * s.gdn_v_heads * sizeof(float), cudaMemcpyDeviceToDevice, st_main));
                    OPTC_CK(cudaMemcpyAsync(spec_beta_dst, dBeta, static_cast<size_t>(T_ver) * s.gdn_v_heads * sizeof(float), cudaMemcpyDeviceToDevice, st_main));
                    kernels::launch_fused_gdn_step_norm_h64(
                        gdn_S[gi], dQ, dK, dV, dZ, dDec, dBeta, lw.gdn_norm_w, dAttnRot,
                        T_cur, s.gdn_k_heads, s.gdn_v_heads, st_main,
                        s.output_gate == OutputGateType::SIGMOID, /*write_state=*/false);
                } else {
                    kernels::launch_gdn_wy_tidar_dual_ck16_ro_h64(
                        gdn_S[gi], dQ, dK, dV, dZ, dDec, dBeta, lw.gdn_norm_w,
                        reinterpret_cast<float*>(dTmp2), dAttnRot,
                        T_ver, T_msk_cur, s.gdn_k_heads, s.gdn_v_heads, st_main,
                        s.output_gate == OutputGateType::SIGMOID, spec_dec_dst, spec_beta_dst,
                        /*do_wht64=*/!skip_gdn_wht64);
                }
                if (gdn_no_rot && !skip_gdn_wht64) {
                    const int n_el = T_cur * C_v;
                    fp16_wht64_inv_to_bf16_kernel<<<((n_el >> 6) + 3) / 4, 128, 0, st_main>>>(dAttnRot, n_el);
                }
                prof_end(prof->gdn_ms);

                prof_begin();
                const bool fast_gdn_out = w8c2_lora_cur && solospec_adapter->can_fast_gdn_out(li);
                if (fast_gdn_out) {
                    solospec_adapter->launch_gdn_out_proj_stage1_overlap(
                        li, dAttnRot, T_ver, T_msk_cur, !gdn_no_rot, st_main);
                }
                launch_dense_tidar_prerot(dAttnRot, lw.gdn_out_proj, dY, T_cur, st_main, /*is_aux=*/false, dAttnRot, false);
                if (fast_gdn_out) {
                    solospec_adapter->launch_gdn_out_proj_stage2_fast(li, dY, T_ver, T_msk_cur, st_main);
                } else if (lora_cur) {
                    solospec_adapter->launch_gdn_out_proj_lora(
                        li, dAttnRot, dY, T_ver, T_msk_cur, C_v, !gdn_no_rot, st_main);
                }
                prof_end(prof->dense_ms);
            } else {
                const int C_q  = s.qsa_q_heads * s.qsa_head_dim;
                const int C_kv = s.qsa_kv_heads * s.qsa_head_dim;
                const int qi   = qsa_i++;
                const int32_t* sparse_ptr = nullptr;
                const int B_budget = s.idx_budget / 4;

                // Read-only QSA Indexer on st_aux:
                //   - Dense (`!sparse_mode`): only saves verify raw K[0..T_ver-1] for future commit_tidar_state; skips scoring/topk!
                //   - Sparse (`sparse_mode`): scores committed blocks + exact verify tail blocks, strictly ascending sort_asc=true (0-ULP deterministic)!
                int qsa_shared_idx_group = 1;
                if (lw.qsa_idx_qk != nullptr) {
                    if (use_dual) {
                        OPTC_CK(cudaEventRecord(ev_fork, st_main));
                        OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                    }
                    prof_begin();
                    float* tidar_k_raw_dst = (spec_qsa_idx_K_raw_all != nullptr)
                        ? (spec_qsa_idx_K_raw_all + static_cast<size_t>(qi) * spec_T_cap * s.idx_head_dim)
                        : nullptr;
                    if (!sparse_mode) {
                        // Wave 3F1 Dense fast-path: K-only 128-CTA warp GEMV (5x less weight HBM, fused save_k_raw!)
                        if (tidar_k_raw_dst != nullptr) {
                            kernels::launch_qsa_indexer_k_only_proj_tidar(
                                dY_in, lw.qsa_idx_qk, tidar_k_raw_dst, T_ver, s.idx_n_heads, s.idx_head_dim, H, aux_st);
                        }
                    } else {
                        // Wave 5B1 / 3F1 Sparse fast-path: BF16 TC QK proj with fused save_k_raw!
                        if (!(use_w5b_qsa_idx_tc && !canonical_prefix_invariant
                              && kernels::launch_qsa_indexer_qk_proj_tc(
                                  dY_in, lw.qsa_idx_qk, dIdxQK, tidar_k_raw_dst, T_ver, T_cur, s.idx_n_heads, s.idx_head_dim, H, aux_st))) {
                            kernels::launch_qsa_indexer_qk_proj_tidar(
                                dY_in, lw.qsa_idx_qk, dIdxQK, tidar_k_raw_dst, T_ver, T_cur, s.idx_n_heads, s.idx_head_dim, H, aux_st);
                        }
                        kernels::qsa_indexer_norm_rope_compress_kernel<128, 64><<<dim3(T_cur, s.idx_n_heads), 128, 0, aux_st>>>(
                            dIdxQK, lw.qsa_idx_qn, dPosIds, dIdxQi8, dIdxQsc, qsa_idx_K_raw[qi],
                            T_cur, s.idx_n_heads, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                        const bool use_fp16_idx = use_w3c_qsa_topk_fp16 && !canonical_prefix_invariant
                                               && (B_budget <= 512) && (s.idx_head_dim == 128);
                        if (use_fp16_idx) {
                            __half* scores_h = reinterpret_cast<__half*>(dIdxScores);
                            if (use_defect_kidx_z2) {
                                kernels::launch_qsa_rows_defect_z2<true>(
                                    dIdxQi8, dIdxQsc, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                    scores_h, T_cur, max_idx_blocks, 170, aux_st, dTreeCommittedPos);
                            } else {
                                kernels::launch_qsa_rows_int8_fp16(
                                    dIdxQi8, dIdxQsc, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                    scores_h, T_cur, max_idx_blocks, s.idx_head_dim, aux_st, dTreeCommittedPos);
                            }
                            if (tidar_k_raw_dst != nullptr) {
                                kernels::launch_qsa_indexer_fix_tidar_tail_scores_fp16<128, 64>(
                                    qsa_idx_K_raw[qi], tidar_k_raw_dst, lw.qsa_idx_kn, dPosIds, dTreeBasePos,
                                    dIdxQi8, dIdxQsc, scores_h, T_ver, s.idx_n_heads, max_idx_blocks, aux_st,
                                    s.rope_theta, 1e-6f, idx_raw_ring_mask);
                            }
                            kernels::launch_qsa_indexer_topk_blocks_fp16_det(
                                scores_h, dTidarIdxPos, dSparseBlocks, T_cur, max_idx_blocks, B_budget, aux_st,
                                /*sort_asc=*/true);
                        } else {
                            if (use_defect_kidx_z2) {
                                kernels::launch_qsa_rows_defect_z2<false>(
                                    dIdxQi8, dIdxQsc, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                    dIdxScores, T_cur, max_idx_blocks, 170, aux_st, dTreeCommittedPos);
                            } else {
                                kernels::launch_qsa_rows_int8(
                                    dIdxQi8, dIdxQsc, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                    dIdxScores, T_cur, max_idx_blocks, s.idx_head_dim, 170, aux_st, dTreeCommittedPos);
                            }
                            if (tidar_k_raw_dst != nullptr) {
                                kernels::launch_qsa_indexer_fix_tidar_tail_scores<128, 64>(
                                    qsa_idx_K_raw[qi], tidar_k_raw_dst, lw.qsa_idx_kn, dPosIds, dTreeBasePos,
                                    dIdxQi8, dIdxQsc, dIdxScores, T_ver, s.idx_n_heads, max_idx_blocks, aux_st,
                                    s.rope_theta, 1e-6f, idx_raw_ring_mask);
                            }
                            kernels::launch_qsa_indexer_topk_blocks(
                                dIdxScores, dTidarIdxPos, dSparseBlocks, T_cur, max_idx_blocks, B_budget, aux_st,
                                nullptr, /*sort_asc=*/true);
                        }
                        sparse_ptr = dSparseBlocks;
                    }
                    prof_end(prof->qsa_ms);
                    if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));
                }

                // QKV projections + transient TiDAR Q/K/V RoPE into dQsaTreeK[qi]/dQsaTreeV[qi] (ZERO writes to permanent KV!)
                prof_begin();
                const bool fast_qsa_qkv = w8c2_lora_cur && solospec_adapter->can_fast_qsa_qkv(li);
                if (fast_qsa_qkv) {
                    solospec_adapter->launch_qsa_qkv_stage1_overlap(li, dY_in, T_ver, T_msk_cur, st_main);
                }
                launch_dense_tidar_prerot(dAttnRot, lw.qsa_q_gate, dTmp, T_cur, st_main, /*is_aux=*/false, dY_in, attn_x_is_mxf4);
                launch_dense_tidar_prerot(dAttnRot, lw.qsa_kv, dTmp2, T_cur, st_main, /*is_aux=*/false, dY_in, attn_x_is_mxf4);
                if (fast_qsa_qkv) {
                    solospec_adapter->launch_qsa_qkv_stage2_fast(li, dTmp, dTmp2, T_ver, T_msk_cur, C_q, C_kv, st_main);
                } else if (lora_cur) {
                    solospec_adapter->launch_qsa_qkv_lora(li, dY_in, dTmp, dTmp2, T_ver, T_msk_cur, C_q, C_kv, st_main);
                }
                prof_end(prof->dense_ms);

                prof_begin();
                kernels::launch_qsa_tree_norm_rope_transient(
                    dTmp, dTmp2, dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                    lw.qsa_q_norm, lw.qsa_k_norm, dPosIds,
                    T_cur, s.qsa_q_heads, s.qsa_kv_heads, st_main, s.rope_theta, 1e-6f, 2 * C_q, 2 * C_kv);

                if (lw.qsa_idx_qk != nullptr && use_dual) {
                    OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                }

                uint8_t* k8_ptr = (!qsa_KV_k8v8.empty()) ? qsa_KV_k8v8[qi] : nullptr;
                float*   sc_ptr = (!qsa_KV_sc.empty())   ? qsa_KV_sc[qi]   : nullptr;
                if (k8_ptr == nullptr || sc_ptr == nullptr) {
                    throw std::runtime_error("OptcEngine::enqueue_tidar_body: K8V8 KV pages required (load with force_k8v8_kv=true)");
                }
                const bool qsa_rot = !lw.qsa_o_proj.is_nvfp4() && !lw.qsa_o_proj.is_fp8();
                const int32_t* hot_slots_ptr = nullptr;
                if (cold_kv_enabled && cold_kv != nullptr) {
                    const int32_t max_comm = (cur_pos > 0) ? (cur_pos - 1) : 0;
                    for (int t = 0; t < T_cur; ++t) cold_kv->h_pos_io[t] = max_comm;
                    cold_kv->resolve_attention_slots(qi, cold_kv->h_pos_io, sparse_ptr, T_cur, B_budget, k8_ptr, sc_ptr, st_main);
                    hot_slots_ptr = cold_kv->d_sparse_hot_slots;
                }
                kernels::launch_qsa_flash_decode_k8v8_tidar(
                    dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                    reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table,
                    dPosIds, dTreeBasePos, sparse_ptr, B_budget,
                    dTmp + C_q, dPm, dPl, dPo, dAttnRot,
                    T_ver, T_cur, s.qsa_q_heads, s.qsa_kv_heads, /*fuse_h64_rot=*/qsa_rot, st_main, 2 * C_q,
                    hot_slots_ptr, canonical_prefix_invariant);
                prof_end(prof->qsa_ms);

                prof_begin();
                const bool fast_qsa_o = w8c2_lora_cur && solospec_adapter->can_fast_qsa_o(li);
                if (fast_qsa_o) {
                    solospec_adapter->launch_qsa_o_proj_stage1_overlap(li, dAttnRot, T_ver, T_msk_cur, qsa_rot, st_main);
                }
                launch_dense_tidar_prerot(dAttnRot, lw.qsa_o_proj, dY, T_cur, st_main, /*is_aux=*/false, dAttnRot, false);
                if (fast_qsa_o) {
                    solospec_adapter->launch_qsa_o_proj_stage2_fast(li, dY, T_ver, T_msk_cur, st_main);
                } else if (lora_cur) {
                    solospec_adapter->launch_qsa_o_proj_lora(
                        li, dAttnRot, dY, T_ver, T_msk_cur, C_q, qsa_rot, st_main);
                }
                prof_end(prof->dense_ms);
            }

            // 3) Attn writeback + MLP HC readout ONCE on all T_cur tokens (136-CTA/128-CTA exact FP16 MMA!)
            prof_begin();
            const float* mlp_inj_ptr = dInjZero;
            const bool mlp_x_is_mxf4 = launch_hc_readout_step<true>(
                lw.mlp_hc_gamma, lw.mlp_hc_down, lw.mlp_hc_up, lw.mlp_hc_inj,
                lw.mlp_hc_is_static, lw.mlp_hc_static_gate, lw.mlp_hc_gate_scalar,
                attn_inj_ptr, lw.attn_hc_static_inj, lw.shared_gate_up.is_nvfp4(), T_cur, nullptr, mlp_inj_ptr, fp16_tc_hc_cur, li,
                nullptr, 0, 0, nullptr, lw.shared_gate_up.is_fp8());
            prof_end(prof->hc_ms);

            // 4) Dual-Stream Concurrent Asymmetric MoE || Shared Expert ONCE on all T_cur tokens!
            if (use_dual) {
                OPTC_CK(cudaEventRecord(ev_fork, st_main));
                OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
            }
            prof_begin();
            if (can_use_fp8_shared_gu_swiglu_dec(lw.shared_gate_up, lw.shared_down, T_cur, false)) {
                kernels::launch_fp8_e4m3_shared_gu_swiglu_decode(
                    dY_in, lw.shared_gate_up.fp8, lw.shared_gate_up.fp8_sc, dSw_s,
                    T_cur, s.shared_intermediate, lw.shared_gate_up.K, aux_st);
                launch_dense_tidar_prerot(dSw_s, lw.shared_down, dY_sh, T_cur, aux_st, /*is_aux=*/true, dSw_s, false);
            } else {
            launch_dense_tidar_prerot(dAttnRot, lw.shared_gate_up, dTmp_s, T_cur, aux_st, /*is_aux=*/true, dY_in, mlp_x_is_mxf4);
            if (lw.shared_down.is_nvfp4()) {
                launch_shared_down_nvfp4(lw.shared_down, T_cur, aux_st);
            } else if (lw.shared_down.is_fp8()) {
                const int sw_n = T_cur * s.shared_intermediate;
                swiglu_bf16_kernel<<<(sw_n + 255) / 256, 256, 0, aux_st>>>(dTmp_s, dSw_s, T_cur, s.shared_intermediate);
                launch_dense_tidar_prerot(dSw_s, lw.shared_down, dY_sh, T_cur, aux_st, /*is_aux=*/true, dSw_s, false);
            } else if (use_w2_shared_swiglu && !canonical_prefix_invariant && (s.shared_intermediate % 64 == 0)) {
                kernels::launch_shared_swiglu_h64_rot(dTmp_s, dXrot_s, T_cur, s.shared_intermediate, aux_st);
                launch_dense_tidar_prerot(dXrot_s, lw.shared_down, dY_sh, T_cur, aux_st, /*is_aux=*/true);
            } else {
                const int sw_n = T_cur * s.shared_intermediate;
                swiglu_bf16_kernel<<<(sw_n + 255) / 256, 256, 0, aux_st>>>(dTmp_s, dSw_s, T_cur, s.shared_intermediate);
                if (T_cur > 16 && T_cur <= 32 && !lw.shared_down.is_int8() && ((lw.shared_down.N % 16) == 0) && ((lw.shared_down.K % 256) == 0)) {
                    const int rot_warps = T_cur * (s.shared_intermediate >> 6);
                    kernels::h64_rotate_to_fp16_kernel<<<(rot_warps + 7) / 8, 256, 0, aux_st>>>(dSw_s, reinterpret_cast<__half*>(dXrot_s), T_cur, s.shared_intermediate);
                    launch_dense_tidar_prerot(dXrot_s, lw.shared_down, dY_sh, T_cur, aux_st, /*is_aux=*/true);
                } else {
                    launch_h64_linear_v3(dSw_s, dXrot_s, lw.shared_down, dY_sh, T_cur, aux_st, nullptr, canonical_prefix_invariant, nullptr, nullptr);
                }
            }
            }
            prof_end(prof->dense_ms);
            if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));

            prof_begin();
            const bool allow_defer_wb = can_defer_moe_wb_to_next_attn_hc(li, T_cur, has_early_exit, exit_L);
            run_moe_and_epilogue_tidar(lw, mlp_inj_ptr, T_ver, T_cur, li, use_dual, -1,
                                       allow_defer_wb, &pending_moe_wb, prev_moe_wb_deferred);
            prev_moe_wb_deferred = pending_moe_wb.active();
            prof_end(prof->moe_ms);

            if (dTapBuf != nullptr && !tap_mode_attn_gr) {
                const int tap_T = (T_ver <= tap_buf_cap) ? T_ver : 1;
                const __nv_bfloat16* tap_src = (tap_T == 1) ? (dX + static_cast<size_t>(T_ver - 1) * 4 * H) : dX;
                for (int tp = 0; tp < 5; ++tp) {
                    if (tap_layers[tp] == li) {
                        hc4_mean_to_tap_kernel<<<(tap_T * H + 255) / 256, 256, 0, st_main>>>(
                            tap_src, dTapBuf + static_cast<size_t>(tp) * tap_T * H, tap_T, H);
                    }
                }
            }
        }

        // 5) Final `hyper_connection_mixer` + L39 tap capture + INT6-g32 LM Head + Argmax/Sampler ONCE on ALL T_tot rows!
        prof_begin();
        if (has_early_exit) {
            launch_final_hc_step(dX, T_ver, nullptr, /*fp16_tc_hc=*/false);
            solospec_adapter->wait_and_copy_early_exit_bridge(
                dY + static_cast<size_t>(T_ver) * H, T_msk, H, st_main);
        } else {
            launch_final_hc_step(dX, T_tot, nullptr, fp16_tc_hc);
        }
        prof_end(prof->hc_ms);
        if (dTapBuf != nullptr && tap_mode_attn_gr) {
            const int tap_T = (T_ver <= tap_buf_cap) ? T_ver : 1;
            const __nv_bfloat16* tap_src = (tap_T == 1) ? (dY + static_cast<size_t>(T_ver - 1) * H) : dY;
            const size_t tap_bytes = static_cast<size_t>(tap_T) * H * sizeof(__nv_bfloat16);
            for (int tp = 0; tp < 5; ++tp) {
                if (tap_layers[tp] + 1 == s.n_layers) {
                    OPTC_CK(cudaMemcpyAsync(
                        dTapBuf + static_cast<size_t>(tp) * tap_T * H,
                        tap_src, tap_bytes, cudaMemcpyDeviceToDevice, st_main));
                }
            }
        }
        prof_begin();
        const bool can_tail_fast = has_solospec && use_w10a
                                && can_use_lmhead_tc(T_tot, /*allow_small_t=*/true);
        const int  k_top_eff     = std::max(1, std::min(pass_a_k_top, kSoloSpecMaxTopK));
        if (pass_a_lm_tail_mode == 2 && can_tail_fast && !use_dev_sampler && !argmax_only) {
            // Wave 10A / 9C Cut #5a: Online per-CTA LM-Head Top-20 + Milakov-Gimelshein sum_exp (0 logit write!)
            int32_t* out_tok_dst = select_out_tokens(T_tot);
            const int n_blks = kernels::launch_lm_head_int6_g32_tc_batch_draft_topk(
                dY, lm_head.qlo, lm_head.qhi, lm_head.sc,
                T_ver, k_top_eff, pass_a_mask_id,
                solospec_adapter->d_topk_blk_max, solospec_adapter->d_topk_blk_sum,
                solospec_adapter->d_topk_blk_val, solospec_adapter->d_topk_blk_idx,
                T_tot, lm_head.V, lm_head.H, st_main,
                rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx, out_tok_dst,
                std::min(kernels::kLmHeadTcBatchDefaultBlocks, kSoloSpecTopKMaxBlocks));
            solospec_adapter->launch_draft_topk_stage2_nblk_async(T_msk, n_blks, k_top_eff, st_main);
            if (pass_a_tree_mode > 0) {
                solospec_adapter->launch_in_graph_pass_a_tree_tail(
                    out_tok_dst, dY + static_cast<size_t>(T_ver) * H, embed_tokens,
                    T_msk, lm_head.V, k_top_eff,
                    /*use_litetree=*/(pass_a_tree_mode == 2), pass_a_tree_size, st_main);
            }
        } else if (pass_a_lm_tail_mode == 1 && can_tail_fast && !use_dev_sampler && !argmax_only) {
            // Wave 10A / 8C2 fallback: Draft-only FP16 logits + FP16 Top-K inside graph!
            int32_t* out_tok_dst = select_out_tokens(T_tot);
            __half*  draft_f16   = reinterpret_cast<__half*>(rt.scratch.logits);
            kernels::launch_lm_head_int6_g32_tc_batch_draft_f16(
                dY, lm_head.qlo, lm_head.qhi, lm_head.sc,
                draft_f16, T_ver,
                T_tot, lm_head.V, lm_head.H, st_main,
                rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx, out_tok_dst);
            solospec_adapter->extract_draft_topk_f16_gpu_async(
                draft_f16, T_msk, lm_head.V, k_top_eff, st_main, pass_a_mask_id);
            if (pass_a_tree_mode > 0) {
                solospec_adapter->launch_in_graph_pass_a_tree_tail(
                    out_tok_dst, dY + static_cast<size_t>(T_ver) * H, embed_tokens,
                    T_msk, lm_head.V, k_top_eff,
                    /*use_litetree=*/(pass_a_tree_mode == 2), pass_a_tree_size, st_main);
            }
        } else {
            enqueue_lm_head_and_sample(dY, dPosIds, T_tot, use_dev_sampler, 0, argmax_only, force_tc_lmhead);
            if (pass_a_tree_mode > 0 && can_tail_fast && !use_dev_sampler && !argmax_only) {
                int32_t* out_tok_dst = select_out_tokens(T_tot);
                solospec_adapter->extract_draft_topk_gpu_async(
                    rt.scratch.logits + static_cast<size_t>(T_ver) * lm_head.V,
                    T_msk, lm_head.V, k_top_eff, st_main, pass_a_mask_id);
                solospec_adapter->launch_in_graph_pass_a_tree_tail(
                    out_tok_dst, dY + static_cast<size_t>(T_ver) * H, embed_tokens,
                    T_msk, lm_head.V, k_top_eff,
                    /*use_litetree=*/(pass_a_tree_mode == 2), pass_a_tree_size, st_main);
            }
        }
        prof_end(prof->lmhead_ms);
        if (prof != nullptr) {
            OPTC_CK(cudaEventDestroy(pev0));
            OPTC_CK(cudaEventDestroy(pev1));
        }
    }

    // Capture a MoE-TiDAR Dual-Mode CUDA Graph keyed by `(T_ver, T_msk, sparse_mode)`!
    void capture_tidar_graph(int T_ver, int T_msk, bool sparse_mode) {
        const int T_tot = T_ver + T_msk;
        if (T_ver < 1 || T_ver > 16 || T_msk < 0 || T_msk > 16 || T_tot > 32 || T_ver > spec_T_cap || T_tot > max_batch_cap) return;
        const uint64_t key = tidar_graph_key(T_ver, T_msk, sparse_mode);
        if (tidar_graphs.count(key)) {
            cudaGraphExecDestroy(tidar_graphs[key]);
            tidar_graphs.erase(key);
        }
        if (tidar_logits_graphs.count(key)) {
            cudaGraphExecDestroy(tidar_logits_graphs[key]);
            tidar_logits_graphs.erase(key);
        }
        if (tidar_argmax_graphs.count(key)) {
            cudaGraphExecDestroy(tidar_argmax_graphs[key]);
            tidar_argmax_graphs.erase(key);
        }
        for (auto it = tidar_pass_a_fused_graphs.begin(); it != tidar_pass_a_fused_graphs.end(); ) {
            if ((it->first & 0x1FFFFFFFULL) == key) {
                if (it->second) cudaGraphExecDestroy(it->second);
                it = tidar_pass_a_fused_graphs.erase(it);
            } else {
                ++it;
            }
        }
        wait_prefix_d2h_host();
        OPTC_CK(cudaStreamSynchronize(st_main));
        cudaGraph_t graph = nullptr;
        OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
        enqueue_tidar_body(T_ver, T_msk, sparse_mode, /*use_dev_sampler=*/true, /*prof=*/nullptr, /*argmax_only=*/false, /*force_tc_lmhead=*/true);
        OPTC_CK(cudaStreamEndCapture(st_main, &graph));

        cudaGraphExec_t exec = nullptr;
        OPTC_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(graph));
        tidar_graphs[key] = exec;
        tidar_graph_sample[key] = current_sample_key();
        tidar_graph_mapped[key] = want_mapped_out(T_tot);
        if (can_use_lmhead_tc(T_tot, /*allow_small_t=*/true)) {
            // Fast 1-pass TC LM-Head + fused argmax + full rt.scratch.logits write (zero extra sampler read pass!)
            cudaGraph_t graph_lg = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
            enqueue_tidar_body(T_ver, T_msk, sparse_mode, /*use_dev_sampler=*/false, /*prof=*/nullptr, /*argmax_only=*/false, /*force_tc_lmhead=*/true);
            OPTC_CK(cudaStreamEndCapture(st_main, &graph_lg));
            cudaGraphExec_t exec_lg = nullptr;
            OPTC_CK(cudaGraphInstantiate(&exec_lg, graph_lg, nullptr, nullptr, 0));
            OPTC_CK(cudaGraphDestroy(graph_lg));
            tidar_logits_graphs[key] = exec_lg;

            // Fast 1-pass TC LM-Head + fused argmax only (zero 32 MB logit write traffic!)
            cudaGraph_t graph_am = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
            enqueue_tidar_body(T_ver, T_msk, sparse_mode, /*use_dev_sampler=*/false, /*prof=*/nullptr, /*argmax_only=*/true, /*force_tc_lmhead=*/true);
            OPTC_CK(cudaStreamEndCapture(st_main, &graph_am));
            cudaGraphExec_t exec_am = nullptr;
            OPTC_CK(cudaGraphInstantiate(&exec_am, graph_am, nullptr, nullptr, 0));
            OPTC_CK(cudaGraphDestroy(graph_am));
            tidar_argmax_graphs[key] = exec_am;
        }
        OPTC_CK(cudaStreamSynchronize(st_main));
    }

    // Single-Pass Asymmetric Zero-Extra-HBM `MoE-TiDAR` Decode Step!
    //   - Returns `T_ver + T_msk` argmax/sampled token IDs:
    //       * `[0 .. T_ver - 1]`:      verify predictions for `ver_tokens`
    //       * `[T_ver .. T_tot - 1]`:  parallel next-round draft tokens from bidirectional `[MASK]` suffix!
    //   - Auto-caches CUDA graphs per `(T_ver, T_msk, sparse_mode)` when `graphed == true`.
    //   - 100% READ-ONLY on live engine state; follow with `commit_tidar_state(n_accept)`!
    std::vector<int32_t> forward_tokens_tidar_step(
        const std::vector<int32_t>& ver_tokens,
        int32_t mask_token_id,
        int T_msk,
        bool graphed = true,
        std::vector<float>* out_logits = nullptr,
        bool force_write_logits = false
    ) {
        wait_pending_commit_on(st_main);
        const int T_ver = static_cast<int>(ver_tokens.size());
        const int T_tot = T_ver + T_msk;
        if (T_ver < 1 || T_ver > 16 || T_msk < 0 || T_msk > 16 || T_tot > 32 || T_ver > spec_T_cap) {
            throw std::invalid_argument("OptcEngine::forward_tokens_tidar_step: requires T_ver in [1,16], T_msk in [0,16], T_tot <= 32");
        }
        check_token_bounds(T_tot, "forward_tokens_tidar_step", 32);
        note_kv_high_water(cur_pos + T_tot);

        const auto& s = rt.shape;
        const bool sparse_mode = (cur_pos + T_tot > s.idx_budget);
        const uint64_t key = tidar_graph_key(T_ver, T_msk, sparse_mode);

        cudaGraphExec_t graph_exec = nullptr;
        if (graphed && !cold_kv_enabled) {
            auto git = tidar_graphs.find(key);
            if (git == tidar_graphs.end() || tidar_graph_mapped[key] != want_mapped_out(T_tot)) {
                capture_tidar_graph(T_ver, T_msk, sparse_mode);
                git = tidar_graphs.find(key);
            }
            if (git != tidar_graphs.end()) graph_exec = git->second;
        }

        const int committed_last = (cur_pos > 0) ? (cur_pos - 1) : 0;
        const bool packed_h2d = use_packed_h2d && !canonical_prefix_invariant && h_io_packed != nullptr && d_io_packed != nullptr;
        TreeDeviceMeta& tm = packed_h2d
            ? *reinterpret_cast<TreeDeviceMeta*>(h_io_packed + io_off_tm)
            : h_io_pinned->tree_meta;
        int32_t* h_tok = packed_h2d ? reinterpret_cast<int32_t*>(h_io_packed + io_off_tok) : h_io_pinned->tok;
        int32_t* h_pos = packed_h2d ? reinterpret_cast<int32_t*>(h_io_packed + io_off_pos) : h_io_pinned->pos;

        tm.base_pos = cur_pos;
        for (int t = 0; t < kTreeVerifyMaxNodes; ++t) tm.committed_pos[t] = committed_last;
        for (int t = 0; t < T_ver; ++t) {
            h_tok[t]            = ver_tokens[static_cast<size_t>(t)];
            h_pos[t]            = cur_pos + t;
            tm.tidar_idx_pos[t] = cur_pos + t;
        }
        for (int t = T_ver; t < T_tot; ++t) {
            h_tok[t]            = mask_token_id;
            h_pos[t]            = cur_pos + t;
            tm.tidar_idx_pos[t] = committed_last;
        }

        const int T_ple_h2d = (solospec_adapter != nullptr && solospec_adapter->is_loaded()
                            && T_msk > 0 && solospec_adapter->zero_ple_draft) ? T_ver : T_tot;
        if (packed_h2d) {
            fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(h_io_packed + io_off_sp), /*apply_batch_pen=*/false);
            size_t copy_end = io_off_pos + static_cast<size_t>(T_tot) * sizeof(int32_t);
            if (use_ple_vram_cache_for(T_ple_h2d)) {
                OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_tm, h_io_packed + io_off_tm, copy_end - io_off_tm, cudaMemcpyHostToDevice, st_main));
                upload_host_ple_vram_cache_seq(h_tok, T_ple_h2d, /*advance_history=*/false, /*allow_anchor_prefetch=*/false);
            } else {
                if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
                    host_ple->gather_tokens(h_tok, T_ple_h2d, ple_history, h_ple_raw_pinned);
                    copy_end = io_off_ple + static_cast<size_t>(T_ple_h2d) * host_ple->token_bytes();
                }
                OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_tm, h_io_packed + io_off_tm, copy_end - io_off_tm, cudaMemcpyHostToDevice, st_main));
            }
        } else {
            OPTC_CK(cudaMemcpyAsync(dTokIn,    h_tok, static_cast<size_t>(T_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dPosIds,   h_pos, static_cast<size_t>(T_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dTreeMeta, &tm,   sizeof(TreeDeviceMeta), cudaMemcpyHostToDevice, st_main));
            prepare_host_ple_step(h_tok, T_ple_h2d, /*advance_history=*/false);
            if (graph_exec != nullptr) upload_sample_params(/*apply_batch_pen=*/false);
        }

        const bool greedy_ok = !(sample_temperature > 0.0f && sample_top_k > 1);
        const bool can_tc_lm = can_use_lmhead_tc(T_tot, /*allow_small_t=*/true);
        const bool want_argmax_only = use_w5b_lmhead_argmax_only && can_tc_lm
                                   && (out_logits == nullptr) && !force_write_logits && greedy_ok;
        const bool want_tc_logits   = can_tc_lm && greedy_ok;
        bool out_mapped = false;
        if (graph_exec != nullptr) {
            cudaGraphExec_t launch_exec = graph_exec;
            if (want_argmax_only) {
                auto ait = tidar_argmax_graphs.find(key);
                if (ait != tidar_argmax_graphs.end()) launch_exec = ait->second;
            } else if (want_tc_logits) {
                auto lit = tidar_logits_graphs.find(key);
                if (lit != tidar_logits_graphs.end()) launch_exec = lit->second;
            }
            OPTC_CK(cudaGraphLaunch(launch_exec, st_main));
            out_mapped = tidar_graph_mapped[key];
            last_out_was_mapped = out_mapped;
        } else {
            enqueue_tidar_body(T_ver, T_msk, sparse_mode, /*use_dev_sampler=*/false, /*prof=*/nullptr,
                               /*argmax_only=*/want_argmax_only, /*force_tc_lmhead=*/true);
            out_mapped = last_out_was_mapped;
        }

        std::vector<int32_t> preds(static_cast<size_t>(T_tot));
        if (out_mapped && h_out_mapped != nullptr) {
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(preds.data(), h_out_mapped, static_cast<size_t>(T_tot) * sizeof(int32_t));
        } else {
            OPTC_CK(cudaMemcpyAsync(h_io_pinned->out, rt.scratch.out_tokens, static_cast<size_t>(T_tot) * sizeof(int32_t), cudaMemcpyDeviceToHost, st_main));
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::memcpy(preds.data(), h_io_pinned->out, static_cast<size_t>(T_tot) * sizeof(int32_t));
        }

        last_tidar_ver_tokens = ver_tokens;
        last_tidar_T_ver      = T_ver;
        last_tidar_T_tot      = T_tot;
        last_tap_T            = (dTapBuf != nullptr && T_ver <= tap_buf_cap) ? T_ver : 1;

        if (out_logits != nullptr) {
            const size_t n_lg = static_cast<size_t>(T_tot) * static_cast<size_t>(s.vocab_size);
            out_logits->resize(n_lg);
            OPTC_CK(cudaMemcpy(out_logits->data(), rt.scratch.logits, n_lg * sizeof(float), cudaMemcpyDeviceToHost));
        }
        return preds;
    }

    // Wave 6D — M3-SoloSpec-MoE Packed One-Pass Verify + Draft (`16V + 16D` or `B_v + B_d`, T_tot <= 32)!
    //   - Rows `0 .. B_v - 1`:      100% untouched base model weights, causal verify, exact routing -> bit-exact parity!
    //   - Rows `B_v .. B_v+B_d-1`:  [MASK]+pos_embed (or soft-carry top-8 embedding mix), row-selective BF16 LoRA on
    //                               QSA q/k/v/o + GDN in_proj/out_proj, Verifier-Expert-Reuse routing (0 extra experts!),
    //                               bidirectional draft attention attending to prefix + verifier + draft!
    //   - 100% READ-ONLY on live engine state; follow with `commit_tidar_state(n_accept)`!
    std::vector<int32_t> forward_tokens_solospec_onepass(
        const std::vector<int32_t>& ver_tokens,
        int B_d,
        bool graphed = true,
        std::vector<float>* out_logits = nullptr,
        std::vector<__nv_bfloat16>* out_draft_hidden = nullptr,
        const int32_t* carry_ids = nullptr,
        const float*   carry_probs = nullptr,
        int carry_k = 0,
        bool force_write_logits = false
    ) {
        wait_pending_commit_on(st_main);
        const int B_v = static_cast<int>(ver_tokens.size());
        int32_t mask_id = 0;
        if (solospec_adapter != nullptr && solospec_adapter->is_loaded()) {
            solospec_adapter->upload_carry_meta_async(carry_ids, carry_probs, B_d, carry_k, st_main);
            mask_id = std::max(0, std::min(solospec_adapter->mask_token_id, rt.shape.vocab_size - 1));
        }
        auto preds = forward_tokens_tidar_step(ver_tokens, mask_id, B_d, graphed, out_logits, force_write_logits);
        if (out_draft_hidden != nullptr && B_d > 0) {
            const size_t n_h = static_cast<size_t>(B_d) * static_cast<size_t>(rt.shape.hidden_size);
            out_draft_hidden->resize(n_h);
            OPTC_CK(cudaMemcpy(
                out_draft_hidden->data(),
                dY + static_cast<size_t>(B_v) * rt.shape.hidden_size,
                n_h * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToHost));
        }
        return preds;
    }

    // Wave 6G — Zero-Sync Fused 2P Pass-A (`1A + B_d`) -> `commit_tidar_state(1)` -> GPU Top-K
    //           -> GPU LiteTree -> GPU Best-First Tree-16 Builder!
    //   Enqueues the ENTIRE Pass-A -> Tree-16 pipeline asynchronously on `st_main` with ZERO intermediate
    //   host-GPU syncs and ZERO 27 KiB score D2H copies; performs ONE single `cudaStreamSynchronize(st_main)`
    //   at the end to read the compact 208-byte `SoloSpecGpuTreeOut`!
    SoloSpecGpuTreeOut forward_solospec_pass_a_to_tree16_fused(
        int32_t anchor,
        int B_d,
        bool use_litetree,
        int K_top,
        bool graphed = true,
        bool commit_anchor = true,
        int tree_size = 16,
        int mask_id_filter = -1
    ) {
        if (solospec_adapter == nullptr || !solospec_adapter->is_loaded()) {
            throw std::runtime_error("OptcEngine::forward_solospec_pass_a_to_tree16_fused: solospec_adapter not loaded");
        }
        const int T_ver = 1;
        const int T_tot = T_ver + B_d;
        if (B_d < 2 || B_d > 16 || T_tot > 32 || T_ver > spec_T_cap) {
            throw std::invalid_argument("OptcEngine::forward_solospec_pass_a_to_tree16_fused: requires B_d in [2,16]");
        }
        check_token_bounds(T_tot, "forward_solospec_pass_a_to_tree16_fused", 32);

        const auto& s = rt.shape;
        const int V = s.vocab_size;
        const int H = s.hidden_size;
        const int32_t mask_id = std::max(0, std::min(solospec_adapter->mask_token_id, V - 1));
        const bool sparse_mode = (cur_pos + T_tot > s.idx_budget);
        const uint64_t key = tidar_graph_key(T_ver, B_d, sparse_mode);

        const bool greedy_ok          = !(sample_temperature > 0.0f && sample_top_k > 1);
        const bool can_tc_lm          = can_use_lmhead_tc(T_tot, /*allow_small_t=*/true);
        const bool want_tc_logits     = can_tc_lm && greedy_ok;
        const bool use_w10a           = !canonical_prefix_invariant && optc_use_w10a_fast_2p();
        const bool want_w9c_lm_topk   = use_w10a && optc_use_w9c_lm_topk() && can_tc_lm && greedy_ok;
        const bool want_w8c2_f16_top  = use_w10a && !want_w9c_lm_topk && optc_use_w8c2_tail() && can_tc_lm && greedy_ok;
        const int  lm_tail_mode       = want_w9c_lm_topk ? 2 : (want_w8c2_f16_top ? 1 : 0);
        const bool use_gpu_lt         = use_litetree && solospec_adapter->litetree_gpu.loaded;
        const bool want_in_graph_tree = use_w10a && optc_use_w9c_litetree() && can_tc_lm && greedy_ok
                                     && (solospec_adapter->h_post_params != nullptr)
                                     && (solospec_adapter->d_post_params != nullptr);
        const int  eff_tree_mode      = want_in_graph_tree ? (use_gpu_lt ? 2 : 1) : 0;
        const bool want_w10a_fused    = (lm_tail_mode > 0) || (eff_tree_mode > 0);
        const int  k_eff              = std::max(1, std::min(K_top, kSoloSpecMaxTopK));
        const int  tsz_eff            = std::max(1, std::min(tree_size, kTreeVerifyMaxNodes));
        const bool std_mask_filter    = (mask_id_filter == -1 || mask_id_filter == solospec_adapter->mask_token_id);

        cudaGraphExec_t graph_exec = nullptr;
        if (!want_w10a_fused && graphed && !cold_kv_enabled) {
            auto git = tidar_graphs.find(key);
            if (git == tidar_graphs.end() || tidar_graph_mapped[key] != want_mapped_out(T_tot)) {
                capture_tidar_graph(T_ver, B_d, sparse_mode);
                git = tidar_graphs.find(key);
            }
            if (git != tidar_graphs.end()) graph_exec = git->second;
        }

        // 0) Upload zero-carry meta (16B async) + packed Pass-A H2D metadata (1 PLE token when zero_ple_draft!)
        solospec_adapter->upload_carry_meta_async(nullptr, nullptr, B_d, 0, st_main);

        const int committed_last = (cur_pos > 0) ? (cur_pos - 1) : 0;
        const bool packed_h2d = use_packed_h2d && !canonical_prefix_invariant && h_io_packed != nullptr && d_io_packed != nullptr;
        TreeDeviceMeta& tm = packed_h2d
            ? *reinterpret_cast<TreeDeviceMeta*>(h_io_packed + io_off_tm)
            : h_io_pinned->tree_meta;
        int32_t* h_tok = packed_h2d ? reinterpret_cast<int32_t*>(h_io_packed + io_off_tok) : h_io_pinned->tok;
        int32_t* h_pos = packed_h2d ? reinterpret_cast<int32_t*>(h_io_packed + io_off_pos) : h_io_pinned->pos;

        tm.base_pos = cur_pos;
        for (int t = 0; t < kTreeVerifyMaxNodes; ++t) tm.committed_pos[t] = committed_last;
        h_tok[0]            = anchor;
        h_pos[0]            = cur_pos;
        tm.tidar_idx_pos[0] = cur_pos;
        for (int t = 1; t < T_tot; ++t) {
            h_tok[t]            = mask_id;
            h_pos[t]            = cur_pos + t;
            tm.tidar_idx_pos[t] = committed_last;
        }

        const int T_ple_h2d = solospec_adapter->zero_ple_draft ? 1 : T_tot;
        if (packed_h2d) {
            fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(h_io_packed + io_off_sp), /*apply_batch_pen=*/false);
            size_t copy_end = io_off_pos + static_cast<size_t>(T_tot) * sizeof(int32_t);
            if (use_ple_vram_cache_for(T_ple_h2d)) {
                OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_tm, h_io_packed + io_off_tm, copy_end - io_off_tm, cudaMemcpyHostToDevice, st_main));
                upload_host_ple_vram_cache_seq(h_tok, T_ple_h2d, /*advance_history=*/false, /*allow_anchor_prefetch=*/false);
            } else {
                if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
                    host_ple->gather_tokens(h_tok, T_ple_h2d, ple_history, h_ple_raw_pinned);
                    copy_end = io_off_ple + static_cast<size_t>(T_ple_h2d) * host_ple->token_bytes();
                }
                OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_tm, h_io_packed + io_off_tm, copy_end - io_off_tm, cudaMemcpyHostToDevice, st_main));
            }
        } else {
            OPTC_CK(cudaMemcpyAsync(dTokIn,    h_tok, static_cast<size_t>(T_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dPosIds,   h_pos, static_cast<size_t>(T_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dTreeMeta, &tm,   sizeof(TreeDeviceMeta), cudaMemcpyHostToDevice, st_main));
            prepare_host_ple_step(h_tok, T_ple_h2d, /*advance_history=*/false);
            if (graph_exec != nullptr) upload_sample_params(/*apply_batch_pen=*/false);
        }

        // 1) Launch Graphed 1A+B_d (Wave 10A: single fused Pass-A + Online Top-20 + 4-Launch BF16 LiteTree + Tree-16/32 graph!)
        bool out_mapped        = false;
        bool did_in_graph_topk = false;
        bool did_in_graph_tree = false;
        if (want_w10a_fused) {
            if (eff_tree_mode > 0) {
                solospec_adapter->h_post_params->row_offset = 0;
                solospec_adapter->h_post_params->live_rows  = B_d;
                solospec_adapter->h_post_params->root_tok   = anchor;
                solospec_adapter->h_post_params->src_rows   = B_d;
                std::atomic_thread_fence(std::memory_order_release);
            }
            if (graphed && !cold_kv_enabled && std_mask_filter) {
                const uint64_t mapped_bit = want_mapped_out(T_tot) ? 1ULL : 0ULL;
                const uint64_t mfilt_bit  = (mask_id_filter >= 0) ? 1ULL : 0ULL;
                // tidar_pass_a_fused_graphs vkey layout (0 collisions with tidar_graph_key bits 0..28!):
                //   bits  0..28 : base tidar_graph_key (T_ver, B_d, sparse, lora, reuse, pool_k, stats, exit_l[21..27], canon[28])
                //   bits 29..30 : lm_tail_mode (0=fp32, 1=w8c2_f16, 2=w9c_online_topk)
                //   bits 31..32 : eff_tree_mode (0=none, 1=marginal, 2=litetree)
                //   bits 33..38 : tsz_eff (1..32)
                //   bits 39..43 : k_eff (1..20)
                //   bit  44     : mask_filter_bit (0=-1, 1=adapter.mask_token_id)
                //   bit  45     : mapped_bit (want_mapped_out)
                const uint64_t vkey = key
                    | (static_cast<uint64_t>(lm_tail_mode & 3)  << 29)
                    | (static_cast<uint64_t>(eff_tree_mode & 3) << 31)
                    | (static_cast<uint64_t>(tsz_eff & 0x3F)    << 33)
                    | (static_cast<uint64_t>(k_eff & 0x1F)      << 39)
                    | (mfilt_bit << 44)
                    | (mapped_bit << 45);
                auto vit = tidar_pass_a_fused_graphs.find(vkey);
                if (vit == tidar_pass_a_fused_graphs.end()) {
                    OPTC_CK(cudaStreamSynchronize(st_main));
                    cudaGraph_t gv = nullptr;
                    OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
                    enqueue_tidar_body(
                        T_ver, B_d, sparse_mode, /*use_dev_sampler=*/false, /*prof=*/nullptr,
                        /*argmax_only=*/false, /*force_tc_lmhead=*/true,
                        lm_tail_mode, eff_tree_mode, k_eff, tsz_eff,
                        (mfilt_bit != 0) ? solospec_adapter->mask_token_id : -1);
                    OPTC_CK(cudaStreamEndCapture(st_main, &gv));
                    cudaGraphExec_t exv = nullptr;
                    OPTC_CK(cudaGraphInstantiate(&exv, gv, nullptr, nullptr, 0));
                    OPTC_CK(cudaGraphDestroy(gv));
                    tidar_pass_a_fused_graphs[vkey] = exv;
                    vit = tidar_pass_a_fused_graphs.find(vkey);
                    OPTC_CK(cudaStreamSynchronize(st_main));
                }
                OPTC_CK(cudaGraphLaunch(vit->second, st_main));
                out_mapped          = (mapped_bit != 0);
                last_out_was_mapped = out_mapped;
            } else {
                enqueue_tidar_body(
                    T_ver, B_d, sparse_mode, /*use_dev_sampler=*/false, /*prof=*/nullptr,
                    /*argmax_only=*/false, /*force_tc_lmhead=*/true,
                    lm_tail_mode, eff_tree_mode, k_eff, tsz_eff, mask_id_filter);
                out_mapped = last_out_was_mapped;
            }
            did_in_graph_topk = (lm_tail_mode > 0) || (eff_tree_mode > 0);
            did_in_graph_tree = (eff_tree_mode > 0);
            solospec_adapter->clear_precomputed_topk();
            solospec_adapter->clear_precomputed_tree16();
        } else if (graph_exec != nullptr) {
            cudaGraphExec_t launch_exec = graph_exec;
            if (want_tc_logits) {
                auto lit = tidar_logits_graphs.find(key);
                if (lit != tidar_logits_graphs.end()) launch_exec = lit->second;
            }
            OPTC_CK(cudaGraphLaunch(launch_exec, st_main));
            out_mapped = tidar_graph_mapped[key];
            last_out_was_mapped = out_mapped;
            solospec_adapter->clear_precomputed_topk();
        } else {
            enqueue_tidar_body(T_ver, B_d, sparse_mode, /*use_dev_sampler=*/false, /*prof=*/nullptr,
                               /*argmax_only=*/false, /*force_tc_lmhead=*/true);
            out_mapped = last_out_was_mapped;
            solospec_adapter->clear_precomputed_topk();
        }

        last_tidar_ver_tokens.assign(1, anchor);
        last_tidar_T_ver = 1;
        last_tidar_T_tot = T_tot;
        last_tap_T       = (dTapBuf != nullptr && 1 <= tap_buf_cap) ? 1 : 1;

        // 2) Asynchronous GPU state commit for anchor token (0 host syncs! 100% buffer-disjoint from LiteTree/Tree-16!)
        if (commit_anchor) {
            commit_tidar_state(1);
        }

        // 3-5) Fallback tail ONLY when NOT already fused inside the Pass-A CUDA Graph!
        if (!did_in_graph_tree) {
            if (!did_in_graph_topk) {
                solospec_adapter->extract_draft_topk_gpu_async(
                    rt.scratch.logits + static_cast<size_t>(1) * V,
                    B_d, V, K_top, st_main, mask_id_filter);
            }
            if (use_gpu_lt) {
                solospec_adapter->litetree_gpu.score_gpu_async(
                    solospec_adapter->d_topk_ids, solospec_adapter->d_topk_lp, solospec_adapter->d_topk_none_lp,
                    dY + static_cast<size_t>(1) * H, embed_tokens,
                    B_d, anchor, V, st_main, /*row_offset=*/0, /*src_rows=*/B_d);
            }
            const int32_t* d_bonus_ptr = (out_mapped && d_out_mapped != nullptr) ? d_out_mapped : rt.scratch.out_tokens;
            solospec_adapter->build_tree16_gpu_async(
                B_d, K_top, /*after_bonus_mode=*/true, use_gpu_lt,
                d_bonus_ptr, anchor, st_main, /*row_offset=*/0, tree_size);
        }

        // 6) ONE single stream sync -> read compact 208-byte `SoloSpecGpuTreeOut`!
        return solospec_adapter->sync_and_read_tree16(st_main);
    }

    // ========================================================================
    // Wave 6E/6G — True Dual-Lane One-Pass `M3-SoloSpec-MoE` (`T_ver Tree + 1dup(pending) + B_d Draft <= 32`)!
    //   Matches NVIDIA's True One-Pass geometry (`16V Tree + 1dup(pending) + 15D = 32` rows in ONE pass!):
    //     * Rows `0 .. T_ver - 1`     : Exact Tree-16 Verify (0-ULP isolated from Lane 2; populates `spec_*`,
    //                                   `dQsaTreeK/V`, `dPleGVN_spec` for seamless `commit_spec_state_tree`!)
    //     * Row  `T_ver`              : Duplicate `plan.token_ids[0]` (`pending_tok`) at `cur_pos`, NO LoRA,
    //                                   single committed PLE tap, causal GDN starting from `gdn_S` & `gdn_conv`,
    //                                   QSA sees committed prefix + itself, MoE routed identically to row 0!
    //     * Rows `T_ver+1 .. T_tot-1` : `B_d` draft rows (`1..15`, `T_lane2 = 1 + B_d <= 16`) with `[MASK]+pos_embed`
    //                                   (or soft-carry top-8), Row-Selective BF16 LoRA ON, zero PLE, independent causal
    //                                   GDN from `gdn_S`, QSA sees prefix + verifier mask (`draft_ver_attn_mode`:
    //                                   0=row0_only, 1=all_ver, 2=strictly causal-by-position `depth[u] <= d`!)
    //                                   + bidirectional draft (skipping `row T_ver`!), MoE strictly inside `U_ver`!
    // ========================================================================
    uint64_t duallane_graph_key(int T_ver, int B_d, bool sparse_mode, int draft_ver_attn_mode) const {
        const uint64_t has_lora  = (solospec_adapter != nullptr && solospec_adapter->is_loaded()) ? 1ULL : 0ULL;
        const uint64_t reuse_bit = tidar_verifier_reuse ? 1ULL : 0ULL;
        const uint64_t pool_k    = static_cast<uint64_t>(std::max(0, std::min(tidar_draft_shared_topk, 31)));
        const uint64_t stats_bit = (d_tidar_u_stats != nullptr) ? 1ULL : 0ULL;
        const uint64_t attn_mode = static_cast<uint64_t>(std::max(0, std::min(draft_ver_attn_mode, 3)));
        const uint64_t exit_l    = (solospec_adapter != nullptr && solospec_adapter->has_early_exit())
                                 ? static_cast<uint64_t>(solospec_adapter->exit_layer & 0x7F) : 0ULL;
        return static_cast<uint64_t>(T_ver & 0x3F)
             | (static_cast<uint64_t>(B_d & 0x3F) << 6)
             | ((sparse_mode ? 1ULL : 0ULL) << 12)
             | (has_lora << 13)
             | (reuse_bit << 14)
             | (pool_k << 15)
             | (stats_bit << 20)
             | (attn_mode << 21)
             | (exit_l << 32);
    }

    void enqueue_solospec_duallane_tree_body(
        int T_ver, int B_d, bool sparse_mode, int draft_ver_attn_mode,
        bool use_dev_sampler = false, bool argmax_only = false, bool force_tc_lmhead = true,
        bool draft_f16_topk_tail = false,
        bool draft_w9c_lm_topk = false,
        int  in_graph_tree16_mode = 0
    ) {
        const auto& s = rt.shape;
        const int T_lane2 = 1 + B_d;
        const int T_tot   = T_ver + T_lane2;
        if (T_ver < 1 || T_ver > 16 || B_d < 1 || B_d > 15 || T_tot > 32 || T_ver > spec_T_cap || T_tot > max_batch_cap) {
            throw std::invalid_argument("OptcEngine::enqueue_solospec_duallane_tree_body: requires T_ver in [1,16], B_d in [1,15], T_tot <= 32");
        }
        const int H     = s.hidden_size;
        const int C_k   = s.gdn_k_heads * s.gdn_head_dim;
        const int C_v   = s.gdn_v_heads * s.gdn_head_dim;
        const int C_qkv = 2 * C_k + C_v;
        const bool use_dual   = !(single_stream_t1 && T_tot == 1);
        cudaStream_t aux_st   = use_dual ? st_aux : st_main;
        const bool fp16_tc_hc = (T_tot > 16);
        const int draft_start = T_ver + 1;

        // 0a) Base embeddings for ALL rows (`0..T_ver-1` = tree, `T_ver` = dup(pending))
        kernels::launch_embed_to_hc4(dTokIn, embed_tokens, dX, T_tot, H, st_main);
        const bool has_solospec   = (solospec_adapter != nullptr && solospec_adapter->is_loaded() && B_d > 0);
        const bool has_early_exit = has_solospec && solospec_adapter->has_early_exit()
                                 && (solospec_adapter->exit_layer < s.n_layers);
        const int  exit_L         = has_early_exit ? solospec_adapter->exit_layer : s.n_layers;
        const bool use_w8a1       = !canonical_prefix_invariant && kernels::optc_use_w8a1_t32();
        const bool use_w9c_lora  = has_solospec && !canonical_prefix_invariant && optc_use_w9c_lora()
                                && (B_d <= 16) && (solospec_adapter->d_lora_out != nullptr);
        const bool use_w8c2_lora = has_solospec && !canonical_prefix_invariant && optc_use_w8c2_lora() && !use_w9c_lora;
        if (has_solospec) {
            // Inject [MASK]+pos_embed or soft-carry strictly into rows `T_ver+1 .. T_tot-1`!
            solospec_adapter->launch_inject_draft_embed_hc4(embed_tokens, dX, draft_start, B_d, H, st_main);
        }

        int gdn_i = 0, qsa_i = 0;
        kernels::HcDeferredMoeWb pending_moe_wb{};
        bool prev_moe_wb_deferred = false;
        for (int li = 0; li < s.n_layers; ++li) {
            const auto& lw = layers[li];

            if (has_early_exit && li == exit_L) {
                // Option B Early-Exit: snapshot draft 4-stream HC states dX[draft_start..T_tot-1] on st_main,
                // then fork EarlyExitDraftBridge onto st_lora overlapped 100% with verifier layers exit_L..n_layers-1!
                solospec_adapter->launch_early_exit_bridge_async(
                    dX + static_cast<size_t>(draft_start) * 4 * H, B_d, H, st_main);
            }
            const bool shrunk         = has_early_exit && (li >= exit_L);
            const int  T_cur          = shrunk ? T_ver : T_tot;
            const bool fp16_tc_hc_cur = (T_cur > 16);

            // 0b) Layer-1 PLE Injection:
            //     - Rows `0..T_ver-1`: exact tree conv taps (saves `dPleGVN_spec[0..T_ver-1]` for commit_spec_state_tree!)
            //     - Row  `T_ver`     : single committed tap matching row 0!
            //     - Rows `T_ver+1..` : zero PLE (matches `zero_ple_draft = true`)!
            if (ple.enabled && li == s.ple_layer_idx &&
                (ple.embed_table != nullptr || (host_ple && host_ple->is_loaded() && (dPleRaw != nullptr || use_ple_vram_cache_for(T_ver + 1))))) {
                const int T_ple = shrunk ? T_ver : (T_ver + 1);
                if (ple.embed_table != nullptr) {
                    const int n_e = T_ple * ple.embed_dim;
                    ple_embed_gather_kernel<<<(n_e + 255) / 256, 256, 0, st_main>>>(dTokIn, ple.embed_table, dPleIn, T_ple, ple.embed_dim);
                } else {
                    launch_host_ple_dequant_layer1(T_ple);
                }
                launch_ple_key_val_proj(T_ple, st_main, /*legacy_tiled_ge16=*/false);
                if (use_w1_ple_lmhead) {
                    kernels::launch_ple_norm_gate_norm(
                        dPleKey, dX, dPleVal, ple.norm_key, ple.norm_query, ple.norm_conv,
                        dPleGV, dPleGVN, T_ple, H, st_main);
                } else {
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T_ple, 4), 256, 0, st_main>>>(dPleKey, ple.norm_key, dPleKey, T_ple, H);
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T_ple, 4), 256, 0, st_main>>>(dX, ple.norm_query, dPleQ, T_ple, H);
                    kernels::ple_gate_value_kernel<<<dim3(T_ple, 4), 256, 0, st_main>>>(dPleKey, dPleQ, dPleVal, dPleGV, T_ple, H);
                    kernels::hc_per_stream_rmsnorm_kernel<<<dim3(T_ple, 4), 256, 0, st_main>>>(dPleGV, ple.norm_conv, dPleGVN, T_ple, H);
                }
                // Lane 1 (`0..T_ver-1`): exact Tree-16 PLE conv taps
                kernels::launch_ple_dilated_conv_tree(
                    dPleGV, dPleGVN, dPleConvState, ple.conv_w, dTreePleConvTap, dX, T_ver, 4 * H, st_main);
                // Lane 2 dup (`row T_ver`): single committed root tap `dTreePleConvTap[0..2]` (identical to row 0!)
                if (!shrunk) {
                    const size_t dup_off4 = static_cast<size_t>(T_ver) * 4 * H;
                    kernels::launch_ple_dilated_conv_tree(
                        dPleGV + dup_off4, dPleGVN + dup_off4, dPleConvState, ple.conv_w, dTreePleConvTap, dX + dup_off4, 1, 4 * H, st_main);
                }
                if (dPleGVN_spec != nullptr) {
                    OPTC_CK(cudaMemcpyAsync(
                        dPleGVN_spec, dPleGVN,
                        static_cast<size_t>(T_ver) * 4 * H * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, st_main));
                }
            }

            // 1) Attn HC Readout ONCE on all T_cur rows
            const bool attn_in_nvfp4 = (lw.type == LayerType::GDN) ? lw.gdn_qkvz.is_nvfp4() : lw.qsa_q_gate.is_nvfp4();
            const bool attn_in_fp8   = (lw.type == LayerType::GDN) ? lw.gdn_qkvz.is_fp8()   : lw.qsa_q_gate.is_fp8();
            const float* attn_inj_ptr = dInjZero;
            const bool attn_x_is_mxf4 = launch_hc_readout_step<false>(
                lw.attn_hc_gamma, lw.attn_hc_down, lw.attn_hc_up, lw.attn_hc_inj,
                lw.attn_hc_is_static, lw.attn_hc_static_gate, lw.attn_hc_gate_scalar,
                nullptr, nullptr, attn_in_nvfp4, T_cur, nullptr, attn_inj_ptr, fp16_tc_hc_cur, li,
                nullptr, 0, 0, pending_moe_wb.active() ? &pending_moe_wb : nullptr, attn_in_fp8);
            pending_moe_wb = {};

            // Rolling-KV v2/v3 `attn_gr` tap capture: verifier rows 0..T_ver-1 ONLY (for WT-10B SuperTree16!)
            if (dTapBuf != nullptr && tap_mode_attn_gr) {
                const int tap_T = (T_ver <= tap_buf_cap) ? T_ver : 1;
                const __nv_bfloat16* tap_src = (tap_T == 1) ? (dY_in + static_cast<size_t>(T_ver - 1) * H) : dY_in;
                const size_t tap_bytes = static_cast<size_t>(tap_T) * H * sizeof(__nv_bfloat16);
                for (int tp = 0; tp < 5; ++tp) {
                    if (tap_layers[tp] + 1 == li) {
                        OPTC_CK(cudaMemcpyAsync(
                            dTapBuf + static_cast<size_t>(tp) * tap_T * H,
                            tap_src, tap_bytes, cudaMemcpyDeviceToDevice, st_main));
                    }
                }
            }

            // 2) Dual-Lane GDN (30L) or Dual-Lane QSA (10L) — shrunk to pure Tree-16 (T_ver) for li >= exit_L!
            const __nv_bfloat16* hc_lora_out = nullptr;
            if (lw.type == LayerType::GDN) {
                const int gi = gdn_i++;
                float* spec_dec_dst  = spec_gdn_dec_all  + static_cast<size_t>(gi) * spec_T_cap * s.gdn_v_heads;
                float* spec_beta_dst = spec_gdn_beta_all + static_cast<size_t>(gi) * spec_T_cap * s.gdn_v_heads;

                if (shrunk) {
                    // Pure Tree-16 GDN (`T_ver` rows, 0 LoRA, exact 0-ULP Tree-16 parity!)
                    if (use_dual) {
                        OPTC_CK(cudaEventRecord(ev_fork, st_main));
                        OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                    }
                    kernels::launch_gdn_ab_gemv_gate_fused(
                        dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                        spec_dec_dst, spec_beta_dst, T_ver, s.gdn_v_heads, H, aux_st, canonical_prefix_invariant);
                    if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));

                    launch_dense_main_prerot(dAttnRot, lw.gdn_qkvz, dTmp, T_ver, st_main, nullptr, nullptr, false, dY_in, attn_x_is_mxf4);
                    auto* dZ = dQsaBuf;
                    auto* dQ = dZ + static_cast<size_t>(T_ver) * C_v;
                    auto* dK = spec_gdn_K_all + static_cast<size_t>(gi) * spec_T_cap * C_k;
                    auto* dV = spec_gdn_V_all + static_cast<size_t>(gi) * spec_T_cap * C_v;
                    auto* conv_in_dst = spec_gdn_conv_in_all + static_cast<size_t>(gi) * spec_T_cap * C_qkv;
                    kernels::launch_gdn_conv1d_tree<int32_t>(
                        dTmp, gdn_conv[gi], lw.gdn_conv_w, dTreeGdnConvTap,
                        dQ, dK, dV, dZ, T_ver, s.gdn_k_heads, s.gdn_v_heads, conv_in_dst, st_main);

                    if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));

                    const bool gdn_no_rot = lw.gdn_out_proj.is_nvfp4() || lw.gdn_out_proj.is_fp8();
                    const bool skip_gdn_wht64 = (use_w8a1 || lw.gdn_out_proj.is_fp8()) && gdn_no_rot && !force_serial_gdn;
                    if (force_serial_gdn) {
                        if (s.output_gate == OutputGateType::SIGMOID) {
                            gdn_tree_serial_ro_h64_kernel<128, true><<<dim3(s.gdn_v_heads, T_ver), 256, 0, st_main>>>(
                                gdn_S[gi], dQ, dK, dV, dZ, spec_dec_dst, spec_beta_dst, lw.gdn_norm_w,
                                dTreeAncestorMask, dAttnRot, T_ver, s.gdn_k_heads, s.gdn_v_heads);
                        } else {
                            gdn_tree_serial_ro_h64_kernel<128, false><<<dim3(s.gdn_v_heads, T_ver), 256, 0, st_main>>>(
                                gdn_S[gi], dQ, dK, dV, dZ, spec_dec_dst, spec_beta_dst, lw.gdn_norm_w,
                                dTreeAncestorMask, dAttnRot, T_ver, s.gdn_k_heads, s.gdn_v_heads);
                        }
                    } else {
                        kernels::launch_gdn_tree_wy_ck16_ro_h64<int32_t>(
                            gdn_S[gi], dQ, dK, dV, dZ, spec_dec_dst, spec_beta_dst, lw.gdn_norm_w,
                            dTreeAncestorMask, dTreeParent,
                            reinterpret_cast<float*>(dTmp2), dAttnRot,
                            T_ver, s.gdn_k_heads, s.gdn_v_heads, st_main, s.output_gate == OutputGateType::SIGMOID,
                            /*do_wht64=*/!skip_gdn_wht64);
                    }
                    if (gdn_no_rot && !skip_gdn_wht64) {
                        const int n_el = T_ver * C_v;
                        fp16_wht64_inv_to_bf16_kernel<<<((n_el >> 6) + 3) / 4, 128, 0, st_main>>>(dAttnRot, n_el);
                    }
                    launch_dense_main_prerot(dAttnRot, lw.gdn_out_proj, dY, T_ver, st_main, nullptr, nullptr, false, dAttnRot, false);
                } else {
                    const bool fused_gdn_lora = has_solospec && solospec_adapter->layer_uses_fused_gdn(li);
                    const bool w9c_gdn_in     = use_w9c_lora  && solospec_adapter->can_fast_gdn_in(li);
                    const bool fast_gdn_in    = use_w8c2_lora && solospec_adapter->can_fast_gdn_in(li);
                    const int  T_ab_base      = fused_gdn_lora ? draft_start : T_tot;
                    if (use_dual) {
                        OPTC_CK(cudaEventRecord(ev_fork, st_main));
                        OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                    }
                    if (T_ab_base > 8 && T_ab_base <= 32) {
                        kernels::launch_gdn_ab_gemv_gate_tidar(
                            dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                            dDec, dBeta, T_ab_base, s.gdn_v_heads, H, aux_st);
                    } else {
                        kernels::launch_gdn_ab_gemv_gate_fused(
                            dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                            dDec, dBeta, T_ab_base, s.gdn_v_heads, H, aux_st);
                    }
                    if (has_solospec && !fused_gdn_lora) {
                        solospec_adapter->launch_gdn_ab_lora_patch(
                            li, dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                            dDec, dBeta, draft_start, B_d, s.gdn_v_heads, H, aux_st);
                    }
                    if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));

                    if (w9c_gdn_in) {
                        solospec_adapter->launch_gdn_in_w9c_overlap(
                            li, dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                            dDec, dBeta, draft_start, B_d, C_qkv, C_v, s.gdn_v_heads, H, st_main);
                    } else if (fast_gdn_in) {
                        solospec_adapter->launch_gdn_in_stage1_and_ab_overlap(
                            li, dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                            dDec, dBeta, draft_start, B_d, s.gdn_v_heads, H, st_main);
                    }
                    launch_dense_tidar_prerot(dAttnRot, lw.gdn_qkvz, dTmp, T_tot, st_main, /*is_aux=*/false, dY_in, attn_x_is_mxf4);
                    if (w9c_gdn_in) {
                        solospec_adapter->wait_lora_s2_done(st_main);
                    } else if (fast_gdn_in) {
                        solospec_adapter->launch_gdn_qkvz_stage2_fast(li, dTmp, draft_start, B_d, C_qkv, C_v, st_main);
                    } else if (has_solospec) {
                        solospec_adapter->launch_gdn_qkvz_lora(li, dY_in, dTmp, draft_start, B_d, C_qkv, C_v, st_main);
                    }

                    auto* dZ = dQsaBuf;
                    auto* dQ = dZ + static_cast<size_t>(T_tot) * C_v;
                    auto* dK = dQ + static_cast<size_t>(T_tot) * C_k;
                    auto* dV = dK + static_cast<size_t>(T_tot) * C_k;
                    auto* spec_conv_dst = spec_gdn_conv_in_all + static_cast<size_t>(gi) * spec_T_cap * C_qkv;
                    auto* spec_K_dst    = spec_gdn_K_all       + static_cast<size_t>(gi) * spec_T_cap * C_k;
                    auto* spec_V_dst    = spec_gdn_V_all       + static_cast<size_t>(gi) * spec_T_cap * C_v;
                    kernels::launch_gdn_split_conv1d_silu_l2norm_duallane_tree(
                        dTmp, gdn_conv[gi], lw.gdn_conv_w, dTreeGdnConvTap, dQ, dK, dV, dZ,
                        T_ver, T_tot, s.gdn_k_heads, s.gdn_v_heads, spec_conv_dst, spec_K_dst, spec_V_dst, st_main, 1e-6f,
                        w9c_gdn_in ? solospec_adapter->d_lora_out : nullptr, draft_start);

                    if (use_dual) OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                    if (w9c_gdn_in || fast_gdn_in) {
                        solospec_adapter->wait_gdn_ab_overlap(st_main);
                    } else if (fused_gdn_lora) {
                        solospec_adapter->launch_gdn_ab_lora_from_fused_h(
                            li, dY_in, lw.gdn_a_w, lw.gdn_b_w, lw.gdn_A_log, lw.gdn_dt_bias,
                            dDec, dBeta, draft_start, B_d, s.gdn_v_heads, H, st_main);
                    }

                    const bool gdn_no_rot = lw.gdn_out_proj.is_nvfp4() || lw.gdn_out_proj.is_fp8();
                    const bool skip_gdn_wht64 = !canonical_prefix_invariant && (kernels::optc_use_w8a1_t32() || lw.gdn_out_proj.is_fp8())
                                             && gdn_no_rot && !force_serial_gdn;
                    if (force_serial_gdn) {
                        OPTC_CK(cudaMemcpyAsync(spec_dec_dst,  dDec,  static_cast<size_t>(T_ver) * s.gdn_v_heads * sizeof(float), cudaMemcpyDeviceToDevice, st_main));
                        OPTC_CK(cudaMemcpyAsync(spec_beta_dst, dBeta, static_cast<size_t>(T_ver) * s.gdn_v_heads * sizeof(float), cudaMemcpyDeviceToDevice, st_main));
                        if (s.output_gate == OutputGateType::SIGMOID) {
                            gdn_tree_serial_ro_h64_kernel<128, true><<<dim3(s.gdn_v_heads, T_ver), 256, 0, st_main>>>(
                                gdn_S[gi], dQ, dK, dV, dZ, dDec, dBeta, lw.gdn_norm_w,
                                dTreeAncestorMask, dAttnRot, T_ver, s.gdn_k_heads, s.gdn_v_heads);
                        } else {
                            gdn_tree_serial_ro_h64_kernel<128, false><<<dim3(s.gdn_v_heads, T_ver), 256, 0, st_main>>>(
                                gdn_S[gi], dQ, dK, dV, dZ, dDec, dBeta, lw.gdn_norm_w,
                                dTreeAncestorMask, dAttnRot, T_ver, s.gdn_k_heads, s.gdn_v_heads);
                        }
                        kernels::launch_fused_gdn_step_norm_h64(
                            gdn_S[gi],
                            dQ + static_cast<size_t>(T_ver) * C_k,
                            dK + static_cast<size_t>(T_ver) * C_k,
                            dV + static_cast<size_t>(T_ver) * C_v,
                            dZ + static_cast<size_t>(T_ver) * C_v,
                            dDec  + static_cast<size_t>(T_ver) * s.gdn_v_heads,
                            dBeta + static_cast<size_t>(T_ver) * s.gdn_v_heads,
                            lw.gdn_norm_w,
                            dAttnRot + static_cast<size_t>(T_ver) * C_v,
                            T_lane2, s.gdn_k_heads, s.gdn_v_heads, st_main,
                            s.output_gate == OutputGateType::SIGMOID, /*write_state=*/false);
                    } else {
                        const bool use_w8c1_gdn     = !canonical_prefix_invariant && kernels::optc_use_w8c1_duallane();
                        const bool use_w9c_gdn_norm = !canonical_prefix_invariant && optc_use_w9c_gdn_norm();
                        kernels::launch_gdn_wy_duallane_tree_ck16_ro_h64(
                            gdn_S[gi], dQ, dK, dV, dZ, dDec, dBeta, lw.gdn_norm_w,
                            dTreeAncestorMask, dTreeParent,
                            reinterpret_cast<float*>(dTmp2), dAttnRot,
                            T_ver, T_lane2, s.gdn_k_heads, s.gdn_v_heads, st_main,
                            s.output_gate == OutputGateType::SIGMOID, spec_dec_dst, spec_beta_dst,
                            /*do_wht64=*/!skip_gdn_wht64, /*use_fused_w8c1=*/use_w8c1_gdn, /*use_w9c_gdn_norm=*/use_w9c_gdn_norm);
                    }
                    if (gdn_no_rot && !skip_gdn_wht64) {
                        const int n_el = T_tot * C_v;
                        fp16_wht64_inv_to_bf16_kernel<<<((n_el >> 6) + 3) / 4, 128, 0, st_main>>>(dAttnRot, n_el);
                    }

                    const bool w9c_gdn_out  = use_w9c_lora  && solospec_adapter->can_fast_gdn_out(li);
                    const bool fast_gdn_out = use_w8c2_lora && solospec_adapter->can_fast_gdn_out(li);
                    if (w9c_gdn_out) {
                        solospec_adapter->launch_gdn_out_w9c_overlap(
                            li, dAttnRot, draft_start, B_d, !gdn_no_rot, st_main);
                    } else if (fast_gdn_out) {
                        solospec_adapter->launch_gdn_out_proj_stage1_overlap(
                            li, dAttnRot, draft_start, B_d, !gdn_no_rot, st_main);
                    }
                    launch_dense_tidar_prerot(dAttnRot, lw.gdn_out_proj, dY, T_tot, st_main, /*is_aux=*/false, dAttnRot, false);
                    if (w9c_gdn_out) {
                        solospec_adapter->wait_lora_s2_done(st_main);
                        hc_lora_out = solospec_adapter->d_lora_out;
                    } else if (fast_gdn_out) {
                        solospec_adapter->launch_gdn_out_proj_stage2_fast(li, dY, draft_start, B_d, st_main);
                    } else if (has_solospec) {
                        solospec_adapter->launch_gdn_out_proj_lora(
                            li, dAttnRot, dY, draft_start, B_d, C_v, !gdn_no_rot, st_main);
                    }
                }
            } else {
                const int C_q  = s.qsa_q_heads * s.qsa_head_dim;
                const int C_kv = s.qsa_kv_heads * s.qsa_head_dim;
                const int qi   = qsa_i++;
                const int32_t* sparse_ptr = nullptr;
                const int B_budget = s.idx_budget / 4;

                if (shrunk) {
                    // Pure Tree-16 QSA (`T_ver` queries, 0 LoRA, saves 50% of sparse QSA KV & indexer traffic!)
                    int qsa_shared_idx_group = 1;
                if (lw.qsa_idx_qk != nullptr) {
                        if (use_dual) {
                            OPTC_CK(cudaEventRecord(ev_fork, st_main));
                            OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                        }
                        const int N_qk = (s.idx_n_heads + 1) * s.idx_head_dim;
                        float* tree_k_raw_dst = (spec_qsa_idx_K_raw_all != nullptr)
                            ? (spec_qsa_idx_K_raw_all + static_cast<size_t>(qi) * spec_T_cap * s.idx_head_dim)
                            : nullptr;
                        if (!sparse_mode) {
                            if (tree_k_raw_dst != nullptr) {
                                kernels::launch_qsa_indexer_k_only_proj_tidar(
                                    dY_in, lw.qsa_idx_qk, tree_k_raw_dst, T_ver, s.idx_n_heads, s.idx_head_dim, H, aux_st);
                            }
                        } else {
                            if (!(use_w5b_qsa_idx_tc && !canonical_prefix_invariant
                                  && kernels::launch_qsa_indexer_qk_proj_tc(
                                      dY_in, lw.qsa_idx_qk, dIdxQK, tree_k_raw_dst, T_ver, T_ver, s.idx_n_heads, s.idx_head_dim, H, aux_st))) {
                                kernels::launch_qsa_indexer_qk_proj_tiled(dY_in, lw.qsa_idx_qk, dIdxQK, T_ver, N_qk, H, aux_st, canonical_prefix_invariant);
                                if (tree_k_raw_dst != nullptr) {
                                    save_qsa_idx_k_raw_kernel<<<T_ver, s.idx_head_dim, 0, aux_st>>>(
                                        dIdxQK, tree_k_raw_dst, T_ver, s.idx_n_heads, s.idx_head_dim);
                                }
                            }
                            kernels::qsa_indexer_norm_rope_compress_kernel<128, 64><<<dim3(T_ver, s.idx_n_heads), 128, 0, aux_st>>>(
                                dIdxQK, lw.qsa_idx_qn, dPosIds, dIdxQi8, dIdxQsc, qsa_idx_K_raw[qi],
                                T_ver, s.idx_n_heads, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                            const bool run_lsa = use_lsa_indexer && !qsa_lsa_cent_i8.empty()
                                              && (lsa_n_clusters >= lsa_min_clusters) && !canonical_prefix_invariant;
                            if (run_lsa) {
                                const int P_use = std::min(std::min(lsa_P_buckets, 1024), lsa_n_clusters);
                                const int tail_cap = kernels::kLsaWardWindowBlks;
                                const int n_leaf = P_use * kernels::kLsaWardBucketSize;
                                const int n_cand = n_leaf + tail_cap;
                                kernels::launch_qsa_rows_int8(
                                    dIdxQi8, dIdxQsc, qsa_lsa_cent_i8[qi], qsa_lsa_cent_sc[qi],
                                    dIdxScores, T_ver, lsa_n_clusters, s.idx_head_dim, 170, aux_st, nullptr);
                                kernels::lsa_small_topk_remap_kernel<false><<<T_ver, 256, 0, aux_st>>>(
                                    dIdxScores, nullptr, dLsaSelBkt, lsa_n_clusters, lsa_n_clusters, P_use);
                                kernels::lsa_stage2_leaf_rescore_with_tail_kernel<<<dim3(std::min(170, (n_cand + 3) / 4), T_ver), 128, 0, aux_st>>>(
                                    dIdxQi8, dIdxQsc, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], dLsaSelBkt, qsa_lsa_members[qi],
                                    dTreeCommittedPos, dLsaNClusteredBlks, dLsaCandScores, dLsaCandIds, P_use, tail_cap);
                                kernels::lsa_small_topk_remap_kernel<false><<<T_ver, 256, 0, aux_st>>>(
                                    dLsaCandScores, dLsaCandIds, dSparseBlocks, n_cand, n_cand, B_budget);
                            } else if (use_w8a1 && use_w3c_qsa_topk_fp16 && B_budget <= 512 && s.idx_head_dim == 128) {
                                __half* scores_h = reinterpret_cast<__half*>(dIdxScores);
                                if (use_defect_kidx_z2) {
                                    kernels::launch_qsa_rows_defect_z2<true>(
                                        dIdxQi8, dIdxQsc, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                        scores_h, T_ver, max_idx_blocks, 170, aux_st, dTreeCommittedPos);
                                } else {
                                    kernels::launch_qsa_rows_int8_fp16(
                                        dIdxQi8, dIdxQsc, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                        scores_h, T_ver, max_idx_blocks, s.idx_head_dim, aux_st, dTreeCommittedPos);
                                }
                                kernels::launch_qsa_indexer_topk_blocks_fp16_2pass(
                                    scores_h, dTreeCommittedPos, dSparseBlocks, T_ver, max_idx_blocks, B_budget, aux_st,
                                    /*sort_asc=*/false);
                            } else {
                                if (use_defect_kidx_z2) {
                                    kernels::launch_qsa_rows_defect_z2<false>(
                                        dIdxQi8, dIdxQsc, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                        dIdxScores, T_ver, max_idx_blocks, 170, aux_st, dTreeCommittedPos);
                                } else {
                                    kernels::launch_qsa_rows_int8(
                                        dIdxQi8, dIdxQsc, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                        dIdxScores, T_ver, max_idx_blocks, s.idx_head_dim, 170, aux_st, dTreeCommittedPos, canonical_prefix_invariant);
                                }
                                if (canonical_prefix_invariant && tree_k_raw_dst != nullptr) {
                                    const int max_tail_blks = (T_ver + 3) / 4 + 1;
                                    qsa_indexer_fix_tree_tail_scores_kernel<128, 64><<<dim3(T_ver, max_tail_blks), 128, 0, aux_st>>>(
                                        qsa_idx_K_raw[qi], tree_k_raw_dst, lw.qsa_idx_kn, dPosIds, dTreeBasePos, dTreeAncestorMask,
                                        dIdxQi8, dIdxQsc, dIdxScores, T_ver, s.idx_n_heads, max_idx_blocks,
                                        s.rope_theta, 1e-6f, idx_raw_ring_mask);
                                    kernels::launch_qsa_indexer_topk_blocks(
                                        dIdxScores, dPosIds, dSparseBlocks, T_ver, max_idx_blocks, B_budget, aux_st,
                                        idx_topk_ws.d_hist ? &idx_topk_ws : nullptr, /*sort_by_score=*/false, /*canonical=*/true);
                                } else {
                                    kernels::launch_qsa_indexer_topk_blocks(
                                        dIdxScores, dTreeCommittedPos, dSparseBlocks, T_ver, max_idx_blocks, B_budget, aux_st,
                                        idx_topk_ws.d_hist ? &idx_topk_ws : nullptr, /*sort_by_score=*/false);
                                }
                            }
                            sparse_ptr = dSparseBlocks;
                        }
                        if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));
                    }

                    launch_dense_main_prerot(dAttnRot, lw.qsa_q_gate, dTmp, T_ver, st_main, nullptr, nullptr, false, dY_in, attn_x_is_mxf4);
                    launch_dense_main_prerot(dAttnRot, lw.qsa_kv, dTmp2, T_ver, st_main, nullptr, nullptr, false, dY_in, attn_x_is_mxf4);
                    kernels::launch_qsa_tree_norm_rope_transient(
                        dTmp, dTmp2, dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                        lw.qsa_q_norm, lw.qsa_k_norm, dPosIds,
                        T_ver, s.qsa_q_heads, s.qsa_kv_heads, st_main, s.rope_theta, 1e-6f, 2 * C_q, 2 * C_kv);

                    if (lw.qsa_idx_qk != nullptr && use_dual) {
                        OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                    }

                    uint8_t* k8_ptr = (!qsa_KV_k8v8.empty()) ? qsa_KV_k8v8[qi] : nullptr;
                    float*   sc_ptr = (!qsa_KV_sc.empty())   ? qsa_KV_sc[qi]   : nullptr;
                    if (k8_ptr == nullptr || sc_ptr == nullptr) {
                        throw std::runtime_error("OptcEngine::enqueue_solospec_duallane_tree_body: K8V8 KV pages required");
                    }
                    const bool qsa_rot = !lw.qsa_o_proj.is_nvfp4() && !lw.qsa_o_proj.is_fp8();
                    const int32_t* hot_slots_ptr = nullptr;
                    if (cold_kv_enabled && cold_kv != nullptr) {
                        const int32_t max_comm = (cur_pos > 0) ? (cur_pos - 1) : 0;
                        for (int t = 0; t < T_ver; ++t) cold_kv->h_pos_io[t] = max_comm;
                        cold_kv->resolve_attention_slots(qi, cold_kv->h_pos_io, sparse_ptr, T_ver, B_budget, k8_ptr, sc_ptr, st_main);
                        hot_slots_ptr = cold_kv->d_sparse_hot_slots;
                    }
                    if (canonical_prefix_invariant) {
                        kernels::launch_qsa_flash_decode_k8v8_tree_canonical(
                            dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                            reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table,
                            dPosIds, dTreeBasePos, dTreeAncestorMask, sparse_ptr, B_budget,
                            dTmp + C_q, dPm, dPl, dPo, dAttnRot,
                            T_ver, s.qsa_q_heads, s.qsa_kv_heads, /*fuse_h64_rot=*/qsa_rot, st_main, 2 * C_q,
                            hot_slots_ptr);
                    } else if (use_w8a1) {
                        kernels::launch_qsa_flash_decode_k8v8_tree_tc(
                            dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                            reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table,
                            dTreeBasePos, dTreeAncestorMask, sparse_ptr, B_budget,
                            dTmp + C_q, dPm, dPl, dPo, dAttnRot,
                            T_ver, s.qsa_q_heads, s.qsa_kv_heads, /*fuse_h64_rot=*/qsa_rot, st_main, 2 * C_q,
                            hot_slots_ptr);
                    } else {
                        kernels::launch_qsa_flash_decode_k8v8_tree(
                            dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                            reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table,
                            /*base_pos=*/0, dTreeAncestorMask, sparse_ptr, B_budget,
                            dTmp + C_q, dPm, dPl, dPo, dAttnRot,
                            T_ver, s.qsa_q_heads, s.qsa_kv_heads, /*fuse_h64_rot=*/qsa_rot, st_main, 2 * C_q,
                            hot_slots_ptr, dTreeBasePos, /*quant_tree_k8v8=*/false);
                    }
                    launch_dense_main_prerot(dAttnRot, lw.qsa_o_proj, dY, T_ver, st_main, nullptr, nullptr, false, dAttnRot, false);
                } else {
                    int qsa_shared_idx_group = 1;
                if (lw.qsa_idx_qk != nullptr) {
                        if (use_dual) {
                            OPTC_CK(cudaEventRecord(ev_fork, st_main));
                            OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
                        }
                        float* tree_k_raw_dst = (spec_qsa_idx_K_raw_all != nullptr)
                            ? (spec_qsa_idx_K_raw_all + static_cast<size_t>(qi) * spec_T_cap * s.idx_head_dim)
                            : nullptr;
                        if (!sparse_mode) {
                            if (tree_k_raw_dst != nullptr) {
                                kernels::launch_qsa_indexer_k_only_proj_tidar(
                                    dY_in, lw.qsa_idx_qk, tree_k_raw_dst, T_ver, s.idx_n_heads, s.idx_head_dim, H, aux_st);
                            }
                        } else {
                            if (!(use_w5b_qsa_idx_tc && !canonical_prefix_invariant
                                  && kernels::launch_qsa_indexer_qk_proj_tc(
                                      dY_in, lw.qsa_idx_qk, dIdxQK, tree_k_raw_dst, T_ver, T_tot, s.idx_n_heads, s.idx_head_dim, H, aux_st))) {
                                kernels::launch_qsa_indexer_qk_proj_tidar(
                                    dY_in, lw.qsa_idx_qk, dIdxQK, tree_k_raw_dst, T_ver, T_tot, s.idx_n_heads, s.idx_head_dim, H, aux_st);
                            }
                            kernels::qsa_indexer_norm_rope_compress_kernel<128, 64><<<dim3(T_tot, s.idx_n_heads), 128, 0, aux_st>>>(
                                dIdxQK, lw.qsa_idx_qn, dPosIds, dIdxQi8, dIdxQsc, qsa_idx_K_raw[qi],
                                T_tot, s.idx_n_heads, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                            const bool use_w8c1_qsa = !canonical_prefix_invariant && kernels::optc_use_w8c1_duallane();
                            const bool run_lsa      = use_w8c1_qsa && use_lsa_indexer && !qsa_lsa_cent_i8.empty()
                                                   && (lsa_n_clusters >= lsa_min_clusters);
                            const bool use_fp16_idx = use_w3c_qsa_topk_fp16 && !canonical_prefix_invariant
                                                   && (B_budget <= 512) && (s.idx_head_dim == 128);
                            if (run_lsa) {
                                const int P_use = std::min(std::min(lsa_P_buckets, 1024), lsa_n_clusters);
                                const int tail_cap = kernels::kLsaWardWindowBlks;
                                const int n_leaf = P_use * kernels::kLsaWardBucketSize;
                                const int n_cand = n_leaf + tail_cap;
                                kernels::launch_qsa_rows_int8(
                                    dIdxQi8, dIdxQsc, qsa_lsa_cent_i8[qi], qsa_lsa_cent_sc[qi],
                                    dIdxScores, T_tot, lsa_n_clusters, s.idx_head_dim, 170, aux_st, nullptr);
                                kernels::lsa_small_topk_remap_kernel<false><<<T_tot, 256, 0, aux_st>>>(
                                    dIdxScores, nullptr, dLsaSelBkt, lsa_n_clusters, lsa_n_clusters, P_use);
                                kernels::lsa_stage2_leaf_rescore_with_tail_kernel<<<dim3(std::min(170, (n_cand + 3) / 4), T_tot), 128, 0, aux_st>>>(
                                    dIdxQi8, dIdxQsc, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi], dLsaSelBkt, qsa_lsa_members[qi],
                                    dTidarIdxPos, dLsaNClusteredBlks, dLsaCandScores, dLsaCandIds, P_use, tail_cap);
                                kernels::lsa_small_topk_remap_kernel<false><<<T_tot, 256, 0, aux_st>>>(
                                    dLsaCandScores, dLsaCandIds, dSparseBlocks, n_cand, n_cand, B_budget);
                            } else if (use_fp16_idx) {
                                __half* scores_h = reinterpret_cast<__half*>(dIdxScores);
                                if (use_defect_kidx_z2) {
                                    kernels::launch_qsa_rows_defect_z2<true>(
                                        dIdxQi8, dIdxQsc, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                        scores_h, T_tot, max_idx_blocks, 170, aux_st, dTreeCommittedPos);
                                } else {
                                    kernels::launch_qsa_rows_int8_fp16(
                                        dIdxQi8, dIdxQsc, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                        scores_h, T_tot, max_idx_blocks, s.idx_head_dim, aux_st, dTreeCommittedPos);
                                }
                                if (use_w8c1_qsa) {
                                    kernels::launch_qsa_indexer_topk_blocks_fp16_2pass(
                                        scores_h, dTidarIdxPos, dSparseBlocks, T_tot, max_idx_blocks, B_budget, aux_st,
                                        /*sort_asc=*/false);
                                } else {
                                    kernels::launch_qsa_indexer_topk_blocks_fp16_det(
                                        scores_h, dTidarIdxPos, dSparseBlocks, T_tot, max_idx_blocks, B_budget, aux_st,
                                        /*sort_asc=*/true);
                                }
                            } else {
                                if (use_defect_kidx_z2) {
                                    kernels::launch_qsa_rows_defect_z2<false>(
                                        dIdxQi8, dIdxQsc, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                                        dIdxScores, T_tot, max_idx_blocks, 170, aux_st, dTreeCommittedPos);
                                } else {
                                    kernels::launch_qsa_rows_int8(
                                        dIdxQi8, dIdxQsc, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                                        dIdxScores, T_tot, max_idx_blocks, s.idx_head_dim, 170, aux_st, dTreeCommittedPos);
                                }
                                if (canonical_prefix_invariant && tree_k_raw_dst != nullptr) {
                                    qsa_indexer_fix_tree_tail_scores_kernel<128, 64><<<dim3(T_ver, 5), 128, 0, aux_st>>>(
                                        qsa_idx_K_raw[qi], tree_k_raw_dst, lw.qsa_idx_kn, dPosIds, dTreeBasePos, dTreeAncestorMask,
                                        dIdxQi8, dIdxQsc, dIdxScores, T_ver, s.idx_n_heads, max_idx_blocks,
                                        s.rope_theta, 1e-6f, idx_raw_ring_mask);
                                }
                                kernels::launch_qsa_indexer_topk_blocks(
                                    dIdxScores, dTidarIdxPos, dSparseBlocks, T_tot, max_idx_blocks, B_budget, aux_st,
                                    nullptr, /*sort_asc=*/false);
                            }
                            sparse_ptr = dSparseBlocks;
                        }
                        if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));
                    }

                    const bool w9c_qsa_qkv  = use_w9c_lora  && solospec_adapter->can_fast_qsa_qkv(li);
                    const bool fast_qsa_qkv = use_w8c2_lora && solospec_adapter->can_fast_qsa_qkv(li);
                    if (w9c_qsa_qkv) {
                        solospec_adapter->launch_qsa_qkv_w9c_overlap(li, dY_in, draft_start, B_d, C_q, C_kv, st_main);
                    } else if (fast_qsa_qkv) {
                        solospec_adapter->launch_qsa_qkv_stage1_overlap(li, dY_in, draft_start, B_d, st_main);
                    }
                    launch_dense_tidar_prerot(dAttnRot, lw.qsa_q_gate, dTmp, T_tot, st_main, /*is_aux=*/false, dY_in, attn_x_is_mxf4);
                    launch_dense_tidar_prerot(dAttnRot, lw.qsa_kv, dTmp2, T_tot, st_main, /*is_aux=*/false, dY_in, attn_x_is_mxf4);
                    if (w9c_qsa_qkv) {
                        solospec_adapter->wait_lora_s2_done(st_main);
                    } else if (fast_qsa_qkv) {
                        solospec_adapter->launch_qsa_qkv_stage2_fast(li, dTmp, dTmp2, draft_start, B_d, C_q, C_kv, st_main);
                    } else if (has_solospec) {
                        solospec_adapter->launch_qsa_qkv_lora(li, dY_in, dTmp, dTmp2, draft_start, B_d, C_q, C_kv, st_main);
                    }

                    const __nv_bfloat16* lora_qg_ptr = w9c_qsa_qkv ? solospec_adapter->d_lora_out : nullptr;
                    const __nv_bfloat16* lora_kv_ptr = w9c_qsa_qkv ? (solospec_adapter->d_lora_out + static_cast<size_t>(B_d) * (2 * C_q)) : nullptr;
                    kernels::launch_qsa_tree_norm_rope_transient(
                        dTmp, dTmp2, dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                        lw.qsa_q_norm, lw.qsa_k_norm, dPosIds,
                        T_tot, s.qsa_q_heads, s.qsa_kv_heads, st_main, s.rope_theta, 1e-6f, 2 * C_q, 2 * C_kv,
                        w9c_qsa_qkv ? dTmp : nullptr, lora_qg_ptr, lora_kv_ptr, draft_start);

                    if (lw.qsa_idx_qk != nullptr && use_dual) {
                        OPTC_CK(cudaStreamWaitEvent(st_main, ev_join, 0));
                    }

                    uint8_t* k8_ptr = (!qsa_KV_k8v8.empty()) ? qsa_KV_k8v8[qi] : nullptr;
                    float*   sc_ptr = (!qsa_KV_sc.empty())   ? qsa_KV_sc[qi]   : nullptr;
                    if (k8_ptr == nullptr || sc_ptr == nullptr) {
                        throw std::runtime_error("OptcEngine::enqueue_solospec_duallane_tree_body: K8V8 KV pages required");
                    }
                    const bool qsa_rot = !lw.qsa_o_proj.is_nvfp4() && !lw.qsa_o_proj.is_fp8();
                    const int32_t* hot_slots_ptr = nullptr;
                    if (cold_kv_enabled && cold_kv != nullptr) {
                        const int32_t max_comm = (cur_pos > 0) ? (cur_pos - 1) : 0;
                        for (int t = 0; t < T_tot; ++t) cold_kv->h_pos_io[t] = max_comm;
                        cold_kv->resolve_attention_slots(qi, cold_kv->h_pos_io, sparse_ptr, T_tot, B_budget, k8_ptr, sc_ptr, st_main);
                        hot_slots_ptr = cold_kv->d_sparse_hot_slots;
                    }
                    if (canonical_prefix_invariant) {
                        kernels::launch_qsa_flash_decode_k8v8_tree_canonical(
                            dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                            reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table,
                            dPosIds, dTreeBasePos, dTreeAncestorMask, sparse_ptr, B_budget,
                            dTmp + C_q, dPm, dPl, dPo, dAttnRot,
                            T_ver, s.qsa_q_heads, s.qsa_kv_heads, /*fuse_h64_rot=*/qsa_rot, st_main, 2 * C_q,
                            hot_slots_ptr);
                        kernels::launch_qsa_flash_decode_k8v8_duallane_tree(
                            dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                            reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table,
                            dTreeBasePos, dTreeAncestorMask, sparse_ptr, B_budget,
                            dTmp + C_q, dPm, dPl, dPo, dAttnRot,
                            T_ver, T_tot, s.qsa_q_heads, s.qsa_kv_heads, draft_ver_attn_mode,
                            /*fuse_h64_rot=*/qsa_rot, st_main, 2 * C_q, hot_slots_ptr, /*t_start=*/T_ver,
                            dTreeDepth, /*canonical=*/true);
                    } else {
                        kernels::launch_qsa_flash_decode_k8v8_duallane_tree(
                            dQsaBuf, dQsaTreeK[qi], dQsaTreeV[qi],
                            reinterpret_cast<const uint32_t*>(k8_ptr), sc_ptr, d_page_table,
                            dTreeBasePos, dTreeAncestorMask, sparse_ptr, B_budget,
                            dTmp + C_q, dPm, dPl, dPo, dAttnRot,
                            T_ver, T_tot, s.qsa_q_heads, s.qsa_kv_heads, draft_ver_attn_mode,
                            /*fuse_h64_rot=*/qsa_rot, st_main, 2 * C_q, hot_slots_ptr, /*t_start=*/0,
                            dTreeDepth, /*canonical=*/false);
                    }

                    const bool w9c_qsa_o  = use_w9c_lora  && solospec_adapter->can_fast_qsa_o(li);
                    const bool fast_qsa_o = use_w8c2_lora && solospec_adapter->can_fast_qsa_o(li);
                    if (w9c_qsa_o) {
                        solospec_adapter->launch_qsa_o_w9c_overlap(li, dAttnRot, draft_start, B_d, qsa_rot, st_main);
                    } else if (fast_qsa_o) {
                        solospec_adapter->launch_qsa_o_proj_stage1_overlap(li, dAttnRot, draft_start, B_d, qsa_rot, st_main);
                    }
                    launch_dense_tidar_prerot(dAttnRot, lw.qsa_o_proj, dY, T_tot, st_main, /*is_aux=*/false, dAttnRot, false);
                    if (w9c_qsa_o) {
                        solospec_adapter->wait_lora_s2_done(st_main);
                        hc_lora_out = solospec_adapter->d_lora_out;
                    } else if (fast_qsa_o) {
                        solospec_adapter->launch_qsa_o_proj_stage2_fast(li, dY, draft_start, B_d, st_main);
                    } else if (has_solospec) {
                        solospec_adapter->launch_qsa_o_proj_lora(
                            li, dAttnRot, dY, draft_start, B_d, C_q, qsa_rot, st_main);
                    }
                }
            }

            // 3) Attn writeback + MLP HC readout ONCE on all T_cur rows (with inline W9C LoRA writeback fusion!)
            const float* mlp_inj_ptr = dInjZero;
            const bool mlp_x_is_mxf4 = launch_hc_readout_step<true>(
                lw.mlp_hc_gamma, lw.mlp_hc_down, lw.mlp_hc_up, lw.mlp_hc_inj,
                lw.mlp_hc_is_static, lw.mlp_hc_static_gate, lw.mlp_hc_gate_scalar,
                attn_inj_ptr, lw.attn_hc_static_inj, lw.shared_gate_up.is_nvfp4(), T_cur, nullptr, mlp_inj_ptr, fp16_tc_hc_cur, li,
                hc_lora_out, draft_start, B_d, nullptr, lw.shared_gate_up.is_fp8());

            // 4) Dual-Stream Concurrent MoE (Verifier-Expert-Reuse + dup row0!) || Shared Expert
            if (use_dual) {
                OPTC_CK(cudaEventRecord(ev_fork, st_main));
                OPTC_CK(cudaStreamWaitEvent(st_aux, ev_fork, 0));
            }
            if (can_use_fp8_shared_gu_swiglu_dec(lw.shared_gate_up, lw.shared_down, T_cur, false)) {
                kernels::launch_fp8_e4m3_shared_gu_swiglu_decode(
                    dY_in, lw.shared_gate_up.fp8, lw.shared_gate_up.fp8_sc, dSw_s,
                    T_cur, s.shared_intermediate, lw.shared_gate_up.K, aux_st);
                launch_dense_tidar_prerot(dSw_s, lw.shared_down, dY_sh, T_cur, aux_st, /*is_aux=*/true, dSw_s, false);
            } else {
            launch_dense_tidar_prerot(dAttnRot, lw.shared_gate_up, dTmp_s, T_cur, aux_st, /*is_aux=*/true, dY_in, mlp_x_is_mxf4);
            if (lw.shared_down.is_nvfp4()) {
                launch_shared_down_nvfp4(lw.shared_down, T_cur, aux_st);
            } else if (lw.shared_down.is_fp8()) {
                const int sw_n = T_cur * s.shared_intermediate;
                swiglu_bf16_kernel<<<(sw_n + 255) / 256, 256, 0, aux_st>>>(dTmp_s, dSw_s, T_cur, s.shared_intermediate);
                launch_dense_tidar_prerot(dSw_s, lw.shared_down, dY_sh, T_cur, aux_st, /*is_aux=*/true, dSw_s, false);
            } else if (use_w2_shared_swiglu && !canonical_prefix_invariant && (s.shared_intermediate % 64 == 0)) {
                kernels::launch_shared_swiglu_h64_rot(dTmp_s, dXrot_s, T_cur, s.shared_intermediate, aux_st);
                launch_dense_tidar_prerot(dXrot_s, lw.shared_down, dY_sh, T_cur, aux_st, /*is_aux=*/true);
            } else {
                const int sw_n = T_cur * s.shared_intermediate;
                swiglu_bf16_kernel<<<(sw_n + 255) / 256, 256, 0, aux_st>>>(dTmp_s, dSw_s, T_cur, s.shared_intermediate);
                if (T_cur > 16 && T_cur <= 32 && !lw.shared_down.is_int8() && ((lw.shared_down.N % 16) == 0) && ((lw.shared_down.K % 256) == 0)) {
                    const int rot_warps = T_cur * (s.shared_intermediate >> 6);
                    kernels::h64_rotate_to_fp16_kernel<<<(rot_warps + 7) / 8, 256, 0, aux_st>>>(dSw_s, reinterpret_cast<__half*>(dXrot_s), T_cur, s.shared_intermediate);
                    launch_dense_tidar_prerot(dXrot_s, lw.shared_down, dY_sh, T_cur, aux_st, /*is_aux=*/true);
                } else {
                    launch_h64_linear_v3(dSw_s, dXrot_s, lw.shared_down, dY_sh, T_cur, aux_st, nullptr, canonical_prefix_invariant, nullptr, nullptr);
                }
            }
            }
            if (use_dual) OPTC_CK(cudaEventRecord(ev_join, st_aux));

            const bool allow_defer_wb = can_defer_moe_wb_to_next_attn_hc(li, T_cur, has_early_exit, exit_L);
            run_moe_and_epilogue_tidar(lw, mlp_inj_ptr, T_ver, T_cur, li, use_dual,
                                       /*copy_row0_to_t=*/shrunk ? -1 : T_ver,
                                       allow_defer_wb, &pending_moe_wb, prev_moe_wb_deferred);
            prev_moe_wb_deferred = pending_moe_wb.active();

            if (dTapBuf != nullptr && !tap_mode_attn_gr) {
                const int tap_T = (T_ver <= tap_buf_cap) ? T_ver : 1;
                const __nv_bfloat16* tap_src = (tap_T == 1) ? (dX + static_cast<size_t>(T_ver - 1) * 4 * H) : dX;
                for (int tp = 0; tp < 5; ++tp) {
                    if (tap_layers[tp] == li) {
                        hc4_mean_to_tap_kernel<<<(tap_T * H + 255) / 256, 256, 0, st_main>>>(
                            tap_src, dTapBuf + static_cast<size_t>(tp) * tap_T * H, tap_T, H);
                    }
                }
            }
        }

        // 5) Final `hyper_connection_mixer` -> `dY[T_tot, H]` + Fast TC LM-Head + Argmax/Sampler
        //    (Wave 9C Cut #5a online LM-Head Top-20 + Cut #5b-2 1-warp GPU Greedy Verify + BF16 LiteTree + Tree-16!)
        if (has_early_exit) {
            // Verifier rows `0..T_ver-1`: exact 40L Tree-16 final HC readout -> `dY[0..T_ver-1]`
            launch_final_hc_step(dX, T_ver, nullptr, /*fp16_tc_hc=*/false);
            // Row `T_ver` (dup of pending row 0): 4 KB D2D copy `dY[0] -> dY[T_ver]` preserves 0-ULP GATE5A `dup==r0`!
            OPTC_CK(cudaMemcpyAsync(
                dY + static_cast<size_t>(T_ver) * H,
                dY,
                static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, st_main));
            // Join overlapped EarlyExitDraftBridge from st_lora -> `dY[draft_start..T_tot-1]`
            solospec_adapter->wait_and_copy_early_exit_bridge(
                dY + static_cast<size_t>(draft_start) * H, B_d, H, st_main);
        } else {
            launch_final_hc_step(dX, T_tot, nullptr, fp16_tc_hc);
        }
        if (dTapBuf != nullptr && tap_mode_attn_gr) {
            const int tap_T = (T_ver <= tap_buf_cap) ? T_ver : 1;
            const __nv_bfloat16* tap_src = (tap_T == 1) ? (dY + static_cast<size_t>(T_ver - 1) * H) : dY;
            const size_t tap_bytes = static_cast<size_t>(tap_T) * H * sizeof(__nv_bfloat16);
            for (int tp = 0; tp < 5; ++tp) {
                if (tap_layers[tp] + 1 == s.n_layers) {
                    OPTC_CK(cudaMemcpyAsync(
                        dTapBuf + static_cast<size_t>(tp) * tap_T * H,
                        tap_src, tap_bytes, cudaMemcpyDeviceToDevice, st_main));
                }
            }
        }
        const bool can_tail_fast = has_solospec && !canonical_prefix_invariant
                                && can_use_lmhead_tc(T_tot, /*allow_small_t=*/true);
        if (draft_w9c_lm_topk && can_tail_fast) {
            int32_t* out_tok_dst = select_out_tokens(T_tot);
            const int K_top = solospec_adapter->litetree_gpu.loaded
                ? solospec_adapter->litetree_gpu.cfg.top_k : kSoloSpecMaxTopK;
            const int n_blks = kernels::launch_lm_head_int6_g32_tc_batch_draft_topk(
                dY, lm_head.qlo, lm_head.qhi, lm_head.sc,
                draft_start, K_top, solospec_adapter->mask_token_id,
                solospec_adapter->d_topk_blk_max, solospec_adapter->d_topk_blk_sum,
                solospec_adapter->d_topk_blk_val, solospec_adapter->d_topk_blk_idx,
                T_tot, lm_head.V, lm_head.H, st_main,
                rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx, out_tok_dst,
                std::min(kernels::kLmHeadTcBatchDefaultBlocks, kSoloSpecTopKMaxBlocks));
            solospec_adapter->launch_draft_topk_stage2_nblk_async(B_d, n_blks, K_top, st_main);
            if (in_graph_tree16_mode > 0) {
                solospec_adapter->launch_in_graph_greedy_verify_and_tree16(
                    out_tok_dst, dTokIn, dTreeParent,
                    dY + static_cast<size_t>(draft_start) * H, embed_tokens,
                    T_ver, B_d, lm_head.V, K_top,
                    /*use_litetree=*/(in_graph_tree16_mode == 2), /*tree_size=*/16, st_main);
            }
        } else if (draft_f16_topk_tail && can_tail_fast) {
            int32_t* out_tok_dst = select_out_tokens(T_tot);
            __half*  draft_f16   = reinterpret_cast<__half*>(rt.scratch.logits);
            kernels::launch_lm_head_int6_g32_tc_batch_draft_f16(
                dY, lm_head.qlo, lm_head.qhi, lm_head.sc,
                draft_f16, draft_start,
                T_tot, lm_head.V, lm_head.H, st_main,
                rt.scratch.argmax_blk_val, rt.scratch.argmax_blk_idx, out_tok_dst);
            const int K_top = solospec_adapter->litetree_gpu.loaded
                ? solospec_adapter->litetree_gpu.cfg.top_k : kSoloSpecMaxTopK;
            solospec_adapter->extract_draft_topk_f16_gpu_async(
                draft_f16, B_d, lm_head.V, K_top, st_main, solospec_adapter->mask_token_id);
            if (in_graph_tree16_mode > 0) {
                solospec_adapter->launch_in_graph_greedy_verify_and_tree16(
                    out_tok_dst, dTokIn, dTreeParent,
                    dY + static_cast<size_t>(draft_start) * H, embed_tokens,
                    T_ver, B_d, lm_head.V, K_top,
                    /*use_litetree=*/(in_graph_tree16_mode == 2), /*tree_size=*/16, st_main);
            }
        } else {
            enqueue_lm_head_and_sample(dY, dPosIds, T_tot, use_dev_sampler, 0, argmax_only, force_tc_lmhead);
            if (in_graph_tree16_mode > 0 && can_tail_fast && !use_dev_sampler && !argmax_only) {
                int32_t* out_tok_dst = select_out_tokens(T_tot);
                const int K_top = solospec_adapter->litetree_gpu.loaded
                    ? solospec_adapter->litetree_gpu.cfg.top_k : kSoloSpecMaxTopK;
                solospec_adapter->extract_draft_topk_gpu_async(
                    rt.scratch.logits + static_cast<size_t>(draft_start) * lm_head.V,
                    B_d, lm_head.V, K_top, st_main, solospec_adapter->mask_token_id);
                solospec_adapter->launch_in_graph_greedy_verify_and_tree16(
                    out_tok_dst, dTokIn, dTreeParent,
                    dY + static_cast<size_t>(draft_start) * H, embed_tokens,
                    T_ver, B_d, lm_head.V, K_top,
                    /*use_litetree=*/(in_graph_tree16_mode == 2), /*tree_size=*/16, st_main);
            }
        }
    }

    void capture_solospec_duallane_tree_graph(int T_ver, int B_d, bool sparse_mode, int draft_ver_attn_mode = 0) {
        const int T_tot = T_ver + 1 + B_d;
        if (T_ver < 1 || T_ver > 16 || B_d < 1 || B_d > 15 || T_tot > 32 || T_ver > spec_T_cap || T_tot > max_batch_cap) return;
        const uint64_t key     = duallane_graph_key(T_ver, B_d, sparse_mode, draft_ver_attn_mode);
        const uint64_t f16_key = key | (1ULL << 24);
        if (duallane_graphs.count(key))            { cudaGraphExecDestroy(duallane_graphs[key]);            duallane_graphs.erase(key); }
        for (auto it = duallane_logits_graphs.begin(); it != duallane_logits_graphs.end(); ) {
            if ((it->first & ~0x0F000000ULL) == key) {
                if (it->second) cudaGraphExecDestroy(it->second);
                it = duallane_logits_graphs.erase(it);
            } else {
                ++it;
            }
        }
        if (duallane_argmax_graphs.count(key))     { cudaGraphExecDestroy(duallane_argmax_graphs[key]);     duallane_argmax_graphs.erase(key); }

        wait_prefix_d2h_host();
        OPTC_CK(cudaStreamSynchronize(st_main));
        {
            cudaGraph_t g = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
            enqueue_solospec_duallane_tree_body(T_ver, B_d, sparse_mode, draft_ver_attn_mode, /*use_dev_sampler=*/true, /*argmax_only=*/false, /*force_tc_lmhead=*/true);
            OPTC_CK(cudaStreamEndCapture(st_main, &g));
            cudaGraphExec_t ex = nullptr;
            OPTC_CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            OPTC_CK(cudaGraphDestroy(g));
            duallane_graphs[key] = ex;
            duallane_graph_mapped[key] = want_mapped_out(T_tot);
        }
        if (can_use_lmhead_tc(T_tot, /*allow_small_t=*/true)) {
            cudaGraph_t g_lg = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
            enqueue_solospec_duallane_tree_body(T_ver, B_d, sparse_mode, draft_ver_attn_mode, /*use_dev_sampler=*/false, /*argmax_only=*/false, /*force_tc_lmhead=*/true);
            OPTC_CK(cudaStreamEndCapture(st_main, &g_lg));
            cudaGraphExec_t ex_lg = nullptr;
            OPTC_CK(cudaGraphInstantiate(&ex_lg, g_lg, nullptr, nullptr, 0));
            OPTC_CK(cudaGraphDestroy(g_lg));
            duallane_logits_graphs[key] = ex_lg;

            if (!canonical_prefix_invariant && optc_use_w8c2_tail() && solospec_adapter != nullptr && solospec_adapter->is_loaded()) {
                cudaGraph_t g_f16 = nullptr;
                OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
                enqueue_solospec_duallane_tree_body(T_ver, B_d, sparse_mode, draft_ver_attn_mode, /*use_dev_sampler=*/false, /*argmax_only=*/false, /*force_tc_lmhead=*/true, /*draft_f16_topk_tail=*/true);
                OPTC_CK(cudaStreamEndCapture(st_main, &g_f16));
                cudaGraphExec_t ex_f16 = nullptr;
                OPTC_CK(cudaGraphInstantiate(&ex_f16, g_f16, nullptr, nullptr, 0));
                OPTC_CK(cudaGraphDestroy(g_f16));
                duallane_logits_graphs[f16_key] = ex_f16;
            }

            cudaGraph_t g_am = nullptr;
            OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
            enqueue_solospec_duallane_tree_body(T_ver, B_d, sparse_mode, draft_ver_attn_mode, /*use_dev_sampler=*/false, /*argmax_only=*/true, /*force_tc_lmhead=*/true);
            OPTC_CK(cudaStreamEndCapture(st_main, &g_am));
            cudaGraphExec_t ex_am = nullptr;
            OPTC_CK(cudaGraphInstantiate(&ex_am, g_am, nullptr, nullptr, 0));
            OPTC_CK(cudaGraphDestroy(g_am));
            duallane_argmax_graphs[key] = ex_am;
        }
        OPTC_CK(cudaStreamSynchronize(st_main));
    }

    std::vector<int32_t> forward_tokens_solospec_duallane_tree(
        const TreeVerifyPlan& plan,
        int B_d,
        int draft_ver_attn_mode = 0,
        bool graphed = true,
        std::vector<float>* out_logits = nullptr,
        std::vector<__nv_bfloat16>* out_draft_hidden = nullptr,
        const int32_t* carry_ids = nullptr,
        const float*   carry_probs = nullptr,
        int carry_k = 0,
        bool force_write_logits = true,
        int in_graph_tree16_mode = 0
    ) {
        wait_pending_commit_on(st_main);
        const int T_ver = plan.size;
        const int T_tot = T_ver + 1 + B_d;
        if (T_ver < 1 || T_ver > 16 || B_d < 1 || B_d > 15 || T_tot > 32 || T_ver > spec_T_cap) {
            throw std::invalid_argument("OptcEngine::forward_tokens_solospec_duallane_tree: invalid T_ver/B_d");
        }
        const int max_d = std::max(plan.max_depth(), B_d);
        if (cur_pos + max_d + 1 > max_seq_cap) {
            throw std::out_of_range("OptcEngine::forward_tokens_solospec_duallane_tree: exceeds max_seq_cap");
        }
        ensure_fixed_origin_gdn();
        note_kv_high_water(cur_pos + max_d + 1);

        int32_t mask_id = 0;
        if (solospec_adapter != nullptr && solospec_adapter->is_loaded()) {
            solospec_adapter->upload_carry_meta_async(carry_ids, carry_probs, B_d, carry_k, st_main);
            mask_id = std::max(0, std::min(solospec_adapter->mask_token_id, rt.shape.vocab_size - 1));
        }

        const auto& s = rt.shape;
        const bool sparse_mode = (cur_pos + max_d + 1 > s.idx_budget);
        const uint64_t key = duallane_graph_key(T_ver, B_d, sparse_mode, draft_ver_attn_mode);

        cudaGraphExec_t graph_exec = nullptr;
        if (graphed && !cold_kv_enabled) {
            auto git = duallane_graphs.find(key);
            if (git == duallane_graphs.end() || duallane_graph_mapped[key] != want_mapped_out(T_tot)) {
                capture_solospec_duallane_tree_graph(T_ver, B_d, sparse_mode, draft_ver_attn_mode);
                git = duallane_graphs.find(key);
            }
            if (git != duallane_graphs.end()) graph_exec = git->second;
        }

        const int committed_last = (cur_pos > 0) ? (cur_pos - 1) : 0;
        const bool packed_h2d = use_packed_h2d && !canonical_prefix_invariant && h_io_packed != nullptr && d_io_packed != nullptr;
        TreeDeviceMeta& tm = packed_h2d
            ? *reinterpret_cast<TreeDeviceMeta*>(h_io_packed + io_off_tm)
            : h_io_pinned->tree_meta;
        int32_t* h_tok = packed_h2d ? reinterpret_cast<int32_t*>(h_io_packed + io_off_tok) : h_io_pinned->tok;
        int32_t* h_pos = packed_h2d ? reinterpret_cast<int32_t*>(h_io_packed + io_off_pos) : h_io_pinned->pos;

        tm.base_pos = cur_pos;
        for (int t = 0; t < kTreeVerifyMaxNodes; ++t) {
            tm.committed_pos[t] = committed_last;
            tm.depth[t]         = 999;
        }
        for (int t = 0; t < T_ver; ++t) {
            const size_t ti = static_cast<size_t>(t);
            h_tok[t]            = plan.token_ids[ti];
            h_pos[t]            = cur_pos + plan.depth[ti];
            tm.ancestor_mask[t] = plan.ancestor_mask[ti];
            tm.parent[t]        = plan.parent_idx[ti];
            tm.depth[t]         = plan.depth[ti];
            tm.gdn_conv_tap[t * 3 + 0] = plan.gdn_conv_tap[ti][0];
            tm.gdn_conv_tap[t * 3 + 1] = plan.gdn_conv_tap[ti][1];
            tm.gdn_conv_tap[t * 3 + 2] = plan.gdn_conv_tap[ti][2];
            tm.ple_conv_tap[t * 3 + 0] = plan.ple_conv_tap[ti][0];
            tm.ple_conv_tap[t * 3 + 1] = plan.ple_conv_tap[ti][1];
            tm.ple_conv_tap[t * 3 + 2] = plan.ple_conv_tap[ti][2];
            tm.tidar_idx_pos[t]        = canonical_prefix_invariant ? (cur_pos + plan.depth[ti]) : committed_last;
        }
        // Row T_ver: duplicate of pending token (plan.token_ids[0]) at cur_pos
        h_tok[T_ver]            = plan.token_ids[0];
        h_pos[T_ver]            = cur_pos;
        tm.tidar_idx_pos[T_ver] = committed_last;
        // Rows T_ver+1 .. T_tot-1: B_d draft rows at cur_pos + 1 + d
        for (int d = 0; d < B_d; ++d) {
            const int r = T_ver + 1 + d;
            h_tok[r]            = mask_id;
            h_pos[r]            = cur_pos + 1 + d;
            tm.tidar_idx_pos[r] = committed_last;
        }

        if (packed_h2d) {
            fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(h_io_packed + io_off_sp), /*apply_batch_pen=*/false);
            size_t copy_end = io_off_pos + static_cast<size_t>(T_tot) * sizeof(int32_t);
            if (use_ple_vram_cache_for(T_ver + 1)) {
                OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_tm, h_io_packed + io_off_tm, copy_end - io_off_tm, cudaMemcpyHostToDevice, st_main));
                upload_host_ple_vram_cache_tree(plan.token_ids.data(), plan.parent_idx.data(), T_ver, T_ver + 1);
            } else {
                if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
                    const size_t tok_bytes = host_ple->token_bytes();
                    host_ple->gather_tokens_tree(plan.token_ids.data(), plan.parent_idx.data(), T_ver, ple_history, h_ple_raw_pinned);
                    std::memcpy(h_ple_raw_pinned + static_cast<size_t>(T_ver) * tok_bytes, h_ple_raw_pinned, tok_bytes);
                    copy_end = io_off_ple + static_cast<size_t>(T_ver + 1) * tok_bytes;
                }
                OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_tm, h_io_packed + io_off_tm, copy_end - io_off_tm, cudaMemcpyHostToDevice, st_main));
            }
        } else {
            OPTC_CK(cudaMemcpyAsync(dTokIn,    h_tok, static_cast<size_t>(T_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dPosIds,   h_pos, static_cast<size_t>(T_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dTreeMeta, &tm,   sizeof(TreeDeviceMeta), cudaMemcpyHostToDevice, st_main));
            if (use_ple_vram_cache_for(T_ver + 1)) {
                upload_host_ple_vram_cache_tree(plan.token_ids.data(), plan.parent_idx.data(), T_ver, T_ver + 1);
            } else if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
                const size_t tok_bytes = host_ple->token_bytes();
                host_ple->gather_tokens_tree(plan.token_ids.data(), plan.parent_idx.data(), T_ver, ple_history, h_ple_raw_pinned);
                std::memcpy(h_ple_raw_pinned + static_cast<size_t>(T_ver) * tok_bytes, h_ple_raw_pinned, tok_bytes);
                OPTC_CK(cudaMemcpyAsync(dPleRaw, h_ple_raw_pinned, static_cast<size_t>(T_ver + 1) * tok_bytes, cudaMemcpyHostToDevice, st_main));
            }
            if (graph_exec != nullptr) upload_sample_params(/*apply_batch_pen=*/false);
        }

        const bool greedy_ok         = !(sample_temperature > 0.0f && sample_top_k > 1);
        const bool can_tc_lm         = can_use_lmhead_tc(T_tot, /*allow_small_t=*/true);
        const bool want_argmax_only  = use_w5b_lmhead_argmax_only && can_tc_lm
                                    && (out_logits == nullptr) && !force_write_logits && greedy_ok;
        const bool has_ss_loaded     = (solospec_adapter != nullptr && solospec_adapter->is_loaded());
        const bool want_w9c_lm_topk  = !canonical_prefix_invariant && optc_use_w9c_lm_topk() && can_tc_lm && greedy_ok
                                    && (out_logits == nullptr) && force_write_logits && has_ss_loaded;
        const bool want_w8c2_f16_top = !want_w9c_lm_topk && !canonical_prefix_invariant && optc_use_w8c2_tail() && can_tc_lm && greedy_ok
                                    && (out_logits == nullptr) && force_write_logits && has_ss_loaded;
        const int  eff_tree16_mode   = (!canonical_prefix_invariant && optc_use_w9c_litetree() && can_tc_lm && greedy_ok
                                    && (out_logits == nullptr) && force_write_logits && has_ss_loaded && (in_graph_tree16_mode > 0))
                                    ? in_graph_tree16_mode : 0;
        const bool want_tc_logits    = can_tc_lm && greedy_ok;

        bool out_mapped          = false;
        bool used_precomp_topk   = false;
        int  used_in_graph_tree  = 0;
        if (graph_exec != nullptr) {
            cudaGraphExec_t launch_exec = graph_exec;
            if (want_argmax_only) {
                auto ait = duallane_argmax_graphs.find(key);
                if (ait != duallane_argmax_graphs.end()) launch_exec = ait->second;
            } else if (want_w9c_lm_topk || want_w8c2_f16_top || eff_tree16_mode > 0) {
                const uint64_t vkey = key
                    | (want_w8c2_f16_top ? (1ULL << 24) : 0ULL)
                    | (want_w9c_lm_topk  ? (1ULL << 25) : 0ULL)
                    | (static_cast<uint64_t>(eff_tree16_mode & 3) << 26);
                auto vit = duallane_logits_graphs.find(vkey);
                if (vit == duallane_logits_graphs.end()) {
                    OPTC_CK(cudaStreamSynchronize(st_main));
                    cudaGraph_t gv = nullptr;
                    OPTC_CK(cudaStreamBeginCapture(st_main, cudaStreamCaptureModeGlobal));
                    enqueue_solospec_duallane_tree_body(
                        T_ver, B_d, sparse_mode, draft_ver_attn_mode,
                        /*use_dev_sampler=*/false, /*argmax_only=*/false, /*force_tc_lmhead=*/true,
                        /*draft_f16_topk_tail=*/want_w8c2_f16_top,
                        /*draft_w9c_lm_topk=*/want_w9c_lm_topk,
                        /*in_graph_tree16_mode=*/eff_tree16_mode);
                    OPTC_CK(cudaStreamEndCapture(st_main, &gv));
                    cudaGraphExec_t exv = nullptr;
                    OPTC_CK(cudaGraphInstantiate(&exv, gv, nullptr, nullptr, 0));
                    OPTC_CK(cudaGraphDestroy(gv));
                    duallane_logits_graphs[vkey] = exv;
                    vit = duallane_logits_graphs.find(vkey);
                    OPTC_CK(cudaStreamSynchronize(st_main));
                }
                launch_exec        = vit->second;
                used_precomp_topk  = (want_w9c_lm_topk || want_w8c2_f16_top || eff_tree16_mode > 0);
                used_in_graph_tree = eff_tree16_mode;
            } else if (want_tc_logits) {
                auto lit = duallane_logits_graphs.find(key);
                if (lit != duallane_logits_graphs.end()) launch_exec = lit->second;
            }
            OPTC_CK(cudaGraphLaunch(launch_exec, st_main));
            out_mapped = duallane_graph_mapped[key];
            last_out_was_mapped = out_mapped;
        } else {
            enqueue_solospec_duallane_tree_body(
                T_ver, B_d, sparse_mode, draft_ver_attn_mode,
                /*use_dev_sampler=*/false, /*argmax_only=*/want_argmax_only, /*force_tc_lmhead=*/true,
                /*draft_f16_topk_tail=*/want_w8c2_f16_top,
                /*draft_w9c_lm_topk=*/want_w9c_lm_topk,
                /*in_graph_tree16_mode=*/eff_tree16_mode);
            used_precomp_topk  = (want_w9c_lm_topk || want_w8c2_f16_top || eff_tree16_mode > 0);
            used_in_graph_tree = eff_tree16_mode;
            out_mapped = last_out_was_mapped;
        }
        if (solospec_adapter != nullptr) {
            const int K_top = solospec_adapter->litetree_gpu.loaded
                ? solospec_adapter->litetree_gpu.cfg.top_k : kSoloSpecMaxTopK;
            if (used_precomp_topk) {
                solospec_adapter->mark_precomputed_topk(
                    rt.scratch.logits + static_cast<size_t>(T_ver + 1) * static_cast<size_t>(s.vocab_size),
                    B_d, K_top, solospec_adapter->mask_token_id);
            } else {
                solospec_adapter->clear_precomputed_topk();
            }
            if (used_in_graph_tree > 0) {
                solospec_adapter->mark_precomputed_tree16(used_in_graph_tree == 2, B_d, K_top);
            } else {
                solospec_adapter->clear_precomputed_tree16();
            }
        }

        std::vector<int32_t> preds(static_cast<size_t>(T_tot));
        if (out_mapped && h_out_mapped != nullptr) {
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(preds.data(), h_out_mapped, static_cast<size_t>(T_tot) * sizeof(int32_t));
        } else {
            OPTC_CK(cudaMemcpyAsync(h_io_pinned->out, rt.scratch.out_tokens, static_cast<size_t>(T_tot) * sizeof(int32_t), cudaMemcpyDeviceToHost, st_main));
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::memcpy(preds.data(), h_io_pinned->out, static_cast<size_t>(T_tot) * sizeof(int32_t));
        }
        last_tap_T = (dTapBuf != nullptr && T_ver <= tap_buf_cap) ? T_ver : 1;

        if (out_logits != nullptr) {
            const size_t n_lg = static_cast<size_t>(T_tot) * static_cast<size_t>(s.vocab_size);
            out_logits->resize(n_lg);
            OPTC_CK(cudaMemcpy(out_logits->data(), rt.scratch.logits, n_lg * sizeof(float), cudaMemcpyDeviceToHost));
        }
        if (out_draft_hidden != nullptr && B_d > 0) {
            const size_t n_h = static_cast<size_t>(B_d) * static_cast<size_t>(s.hidden_size);
            out_draft_hidden->resize(n_h);
            OPTC_CK(cudaMemcpy(
                out_draft_hidden->data(),
                dY + static_cast<size_t>(T_ver + 1) * s.hidden_size,
                n_h * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToHost));
        }
        return preds;
    }

    // Per-component GPU stage profiler for `MoE-TiDAR` (single-stream serialized event timing; 100% read-only!)
    TidarStageProfile profile_tidar_stages(
        const std::vector<int32_t>& ver_tokens,
        int32_t mask_token_id,
        int T_msk,
        bool force_write_logits = false
    ) {
        const int T_ver = static_cast<int>(ver_tokens.size());
        const int T_tot = T_ver + T_msk;
        check_token_bounds(T_tot, "profile_tidar_stages", 32);
        const bool sparse_mode = (cur_pos + T_tot > rt.shape.idx_budget);
        const int committed_last = (cur_pos > 0) ? (cur_pos - 1) : 0;

        if (solospec_adapter != nullptr && solospec_adapter->is_loaded() && T_msk > 0) {
            solospec_adapter->upload_carry_meta_async(nullptr, nullptr, T_msk, 0, st_main);
        }

        TreeDeviceMeta& tm = h_io_pinned->tree_meta;
        tm.base_pos = cur_pos;
        for (int t = 0; t < kTreeVerifyMaxNodes; ++t) tm.committed_pos[t] = committed_last;
        for (int t = 0; t < T_ver; ++t) {
            h_io_pinned->tok[t] = ver_tokens[static_cast<size_t>(t)];
            h_io_pinned->pos[t] = cur_pos + t;
            tm.tidar_idx_pos[t] = cur_pos + t;
        }
        for (int t = T_ver; t < T_tot; ++t) {
            h_io_pinned->tok[t] = mask_token_id;
            h_io_pinned->pos[t] = cur_pos + t;
            tm.tidar_idx_pos[t] = committed_last;
        }
        const int T_ple_h2d = (solospec_adapter != nullptr && solospec_adapter->is_loaded()
                            && T_msk > 0 && solospec_adapter->zero_ple_draft) ? T_ver : T_tot;
        OPTC_CK(cudaMemcpyAsync(dTokIn,    h_io_pinned->tok, static_cast<size_t>(T_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
        OPTC_CK(cudaMemcpyAsync(dPosIds,   h_io_pinned->pos, static_cast<size_t>(T_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
        OPTC_CK(cudaMemcpyAsync(dTreeMeta, &tm, sizeof(TreeDeviceMeta), cudaMemcpyHostToDevice, st_main));
        prepare_host_ple_step(h_io_pinned->tok, T_ple_h2d, /*advance_history=*/false);
        OPTC_CK(cudaStreamSynchronize(st_main));

        TidarStageProfile prof{};
        const bool want_argmax_only = use_w5b_lmhead_argmax_only && can_use_lmhead_tc(T_tot, /*allow_small_t=*/true)
                                   && !force_write_logits
                                   && !(sample_temperature > 0.0f && sample_top_k > 1);
        enqueue_tidar_body(T_ver, T_msk, sparse_mode, /*use_dev_sampler=*/false, &prof,
                           /*argmax_only=*/want_argmax_only, /*force_tc_lmhead=*/true);
        OPTC_CK(cudaStreamSynchronize(st_main));
        return prof;
    }

    // Zero-Replay Exact MoE-TiDAR State Commit across ALL 40 layers!
    // Commits ONLY the accepted verify prefix `0 .. n_accept - 1` into live:
    //   - 30L GDN `gdn_S_all` + `gdn_conv_all`
    //   - Layer-1 PLE `dPleConvState` + Host `ple_history`
    //   - 10L QSA permanent KV pages + QSA Indexer (`qsa_idx_K_raw`, `qsa_idx_K_i8`, `qsa_idx_K_sc`)
    //   - DMTP taps + `cur_pos` + LSA clusters!
    void commit_tidar_state(int n_accept) {
        wait_pending_commit_on(st_main);
        if (n_accept <= 0) return;
        if (n_accept > last_tidar_T_ver || last_tidar_T_ver <= 0 || n_accept > spec_T_cap) {
            throw std::invalid_argument("OptcEngine::commit_tidar_state: invalid n_accept");
        }
        const auto& s = rt.shape;
        const int H = s.hidden_size;
        const int C_k = s.gdn_k_heads * s.gdn_head_dim;
        const int C_v = s.gdn_v_heads * s.gdn_head_dim;
        const int C_qkv = 2 * C_k + C_v;
        const int n_gdn = static_cast<int>(gdn_S.size());

        // 1) Advance ALL 30 GDN recurrent states + conv1d states by `n_accept` from verify slice `0..n_accept-1`!
        if (n_gdn > 0) {
            if (!force_serial_gdn && n_accept <= 16) {
                kernels::launch_gdn_commit_state_all_layers(
                    gdn_S_all, spec_gdn_K_all, spec_gdn_V_all, spec_gdn_dec_all, spec_gdn_beta_all,
                    n_accept, spec_T_cap, s.gdn_k_heads, s.gdn_v_heads, n_gdn, st_main);
            } else {
                kernels::gdn_commit_state_only_all_layers_kernel<128><<<dim3(s.gdn_v_heads, n_gdn), 256, 0, st_main>>>(
                    gdn_S_all, spec_gdn_K_all, spec_gdn_V_all, spec_gdn_dec_all, spec_gdn_beta_all,
                    n_accept, spec_T_cap, s.gdn_k_heads, s.gdn_v_heads);
            }
            kernels::gdn_conv_commit_all_layers_kernel<<<dim3((C_qkv + 255) / 256, n_gdn), 256, 0, st_main>>>(
                gdn_conv_all, spec_gdn_conv_in_all, n_accept, spec_T_cap, C_qkv);
        }

        // 2) Advance Layer-1 PLE dilated conv1d state + Host PLE n-gram history by `n_accept`!
        if (ple.enabled && dPleConvState && dPleGVN_spec &&
            (ple.embed_table != nullptr || (host_ple && host_ple->is_loaded()))) {
            kernels::ple_conv_commit_kernel<<<(4 * H + 255) / 256, 256, 0, st_main>>>(
                dPleGVN_spec, dPleConvState, n_accept, 4 * H);
        }
        if (host_ple && host_ple->is_loaded() && static_cast<int>(last_tidar_ver_tokens.size()) >= n_accept) {
            ple_history = ple_history.advanced(last_tidar_ver_tokens.data(), n_accept, host_ple->params().eos);
            invalidate_anchor_ple_prefetch();
        }

        // 3) Scatter accepted verify QSA KV `[0..n_accept-1]` from transient `dQsaTreeK/V` -> permanent KV pages + QSA Indexer!
        for (int k = 0; k < n_accept; ++k) {
            h_io_pinned->tree_commit.win[k]        = k;
            h_io_pinned->tree_commit.commit_pos[k] = cur_pos + k;
        }
        if (use_packed_h2d && !canonical_prefix_invariant && dTreeCommitIo != nullptr) {
            OPTC_CK(cudaMemcpyAsync(dTreeCommitIo, &h_io_pinned->tree_commit, sizeof(TreeCommitIo), cudaMemcpyHostToDevice, st_main));
        } else {
            OPTC_CK(cudaMemcpyAsync(dTreeWinNodes,  h_io_pinned->tree_commit.win,        static_cast<size_t>(n_accept) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dTreeCommitPos, h_io_pinned->tree_commit.commit_pos, static_cast<size_t>(n_accept) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
        }

        const bool use_cold_kv = (cold_kv_enabled && cold_kv != nullptr);
        if (use_cold_kv) {
            for (int k = 0; k < n_accept; ++k) cold_kv->h_pos_io[k] = cur_pos + k;
        }
        const int max_touched = (n_accept + 3) / 4 + 1;
        const int n_qsa_slots = static_cast<int>(qsa_layer_of_slot.size());
        for (int qi = 0; qi < n_qsa_slots; ++qi) {
            const int li = qsa_layer_of_slot[static_cast<size_t>(qi)];
            if (li < 0) continue;
            const auto& lw = layers[li];
            uint8_t* k8_ptr = (!qsa_KV_k8v8.empty()) ? qsa_KV_k8v8[qi] : nullptr;
            float*   sc_ptr = (!qsa_KV_sc.empty())   ? qsa_KV_sc[qi]   : nullptr;
            if (k4v4_only_kv && k8_ptr == nullptr) {
                throw std::runtime_error("OptcEngine::commit_tidar_accepted_prefix: TiDAR/SoloSpec tree commit requires K8V8 KV pages (unsupported with --k4v4-only-kv)");
            }
            const int32_t* scatter_phys_ptr = nullptr;
            if (use_cold_kv && k8_ptr != nullptr) {
                cold_kv->prepare_scatter_slots(qi, cold_kv->h_pos_io, n_accept, k8_ptr, sc_ptr, st_main);
                scatter_phys_ptr = cold_kv->d_scatter_phys_blk;
            }
            kernels::launch_qsa_commit_tree_path_k8v8(
                dQsaTreeK[qi], dQsaTreeV[qi], dTreeWinNodes, cur_pos, n_accept, s.qsa_kv_heads,
                k8_ptr, sc_ptr, d_page_table, st_main,
                qsa_K_pages[qi], qsa_V_pages[qi], scatter_phys_ptr);

            if (lw.qsa_idx_qk != nullptr && !qsa_idx_K_raw.empty() && spec_qsa_idx_K_raw_all != nullptr) {
                const float* idx_src = spec_qsa_idx_K_raw_all + static_cast<size_t>(qi) * spec_T_cap * s.idx_head_dim;
                restore_qsa_idx_k_raw_kernel<<<n_accept, s.idx_head_dim, 0, st_main>>>(
                    idx_src, qsa_idx_K_raw[qi], n_accept, cur_pos, s.idx_head_dim, idx_raw_ring_mask);
                if (use_defect_kidx_z2) {
                    kernels::launch_qsa_indexer_pack_defect_z2(
                        qsa_idx_K_raw[qi], lw.qsa_idx_kn, dTreeCommitPos, qsa_idx_K_defect[qi], qsa_defect_descs[qi],
                        n_accept, 1e-6f, idx_raw_ring_mask, st_main);
                } else {
                    kernels::qsa_indexer_pack_blocks_kernel<128, 64><<<max_touched, 128, 0, st_main>>>(
                        qsa_idx_K_raw[qi], lw.qsa_idx_kn, dTreeCommitPos, qsa_idx_K_i8[qi], qsa_idx_K_sc[qi],
                        n_accept, s.rope_theta, 1e-6f, idx_raw_ring_mask);
                }
            }
        }

        // 4) Compact DMTP taps of last accepted verify token -> slot 0 (stride 1)
        if (dTapBuf != nullptr && last_tap_T > 1 && last_tap_T <= tap_buf_cap) {
            if (use_commit_batched_r1) {
                kernels::launch_compact_dmtp_taps_bf16(dTapBuf, last_tap_T, n_accept - 1, H, st_main);
            } else {
                const size_t row_bytes = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
                const size_t last_row = static_cast<size_t>(n_accept - 1);
                for (int tp = 0; tp < 5; ++tp) {
                    __nv_bfloat16* dst = dTapBuf + static_cast<size_t>(tp) * H;
                    const __nv_bfloat16* src = dTapBuf + (static_cast<size_t>(tp) * last_tap_T + last_row) * H;
                    if (src != dst) {
                        OPTC_CK(cudaMemcpyAsync(dst, src, row_bytes, cudaMemcpyDeviceToDevice, st_main));
                    }
                }
            }
            last_tap_T = 1;
        }

        commit_router_ema_slot(n_accept - 1);
        cur_pos += n_accept;
        note_kv_high_water(cur_pos);
        maybe_update_lsa_clusters();
    }

    // Runs T tokens through ALL layers (uses captured CUDA Graph if available, TC prefill for T>=64, or exact eager!)
    std::vector<float> forward_tokens(const std::vector<int32_t>& tokens, int32_t* out_last_argmax = nullptr, bool force_eager = false) {
        wait_pending_commit_on(st_main);
        const int T = static_cast<int>(tokens.size());
        check_token_bounds(T, "forward_tokens");
        PrefillTokPosGuard tok_pos_guard(this, T > 64);
        note_kv_high_water(cur_pos + T);
        ensure_fixed_origin_gdn();
        const auto& s = rt.shape;

        auto git = decode_graphs.find(T);
        const auto oit_z4s = (git != decode_graphs.end()) ? decode_graph_l0_overlap_ple.find(T) : decode_graph_l0_overlap_ple.end();
        const bool graph_l0_overlap_ple = (oit_z4s != decode_graph_l0_overlap_ple.end() && oit_z4s->second);
        const auto mit_z4a = (git != decode_graphs.end() && use_z4a_decode_mapped_in) ? decode_graph_mapped_in_bytes.find(T) : decode_graph_mapped_in_bytes.end();
        const size_t captured_map_b = (mit_z4a != decode_graph_mapped_in_bytes.end()) ? mit_z4a->second : 0;
        const bool l0_overlap_valid = graph_l0_overlap_ple && (T == 1) && can_use_z4s_l0_overlap_ple(1, false)
                                   && (captured_map_b == (io_off_pos + sizeof(int32_t) - io_off_sp));
        const bool use_graph = (!force_eager && !cold_kv_enabled && git != decode_graphs.end()
                                && (!graph_l0_overlap_ple || l0_overlap_valid));
        const bool packed_mapped = use_graph && captured_map_b > 0 && use_packed_h2d && !canonical_prefix_invariant && h_io_packed != nullptr && d_io_packed != nullptr && T <= 64;
        const bool use_l0_overlap = use_graph && packed_mapped && l0_overlap_valid;

        bool used_last_only = false;
        bool out_mapped = false;
        if (use_l0_overlap) {
            sync_pending_prefill_ple_io();
            fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(h_io_packed + io_off_sp), /*apply_batch_pen=*/false);
            *reinterpret_cast<int32_t*>(h_io_packed + io_off_tok) = tokens[0];
            *reinterpret_cast<int32_t*>(h_io_packed + io_off_pos) = cur_pos;
            const uint64_t next_seq = ++ple_ready_seq_counter_;
            *reinterpret_cast<uint64_t*>(h_io_packed + io_off_ple_seq) = next_seq;
            std::atomic_thread_fence(std::memory_order_release);
            OPTC_CK(cudaGraphLaunch(git->second, st_main));
            (void)cudaStreamQuery(st_main);
            std::exception_ptr ple_ex = nullptr;
            try {
                host_ple->gather_tokens(tokens.data(), 1, ple_history, h_ple_raw_pinned, /*force_serial=*/true);
            } catch (...) {
                ple_ex = std::current_exception();
            }
            store_release_u64_host(h_ple_ready_seq, next_seq);
            if (ple_ex) {
                (void)cudaStreamSynchronize(st_main);
                std::rethrow_exception(ple_ex);
            }
            ple_history = ple_history.advanced(tokens.data(), 1, host_ple->params().eos);
            invalidate_anchor_ple_prefetch();
            out_mapped = decode_graph_mapped[T];
            last_out_was_mapped = out_mapped;
        } else if (packed_mapped) {
            sync_pending_prefill_ple_io();
            fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(h_io_packed + io_off_sp), /*apply_batch_pen=*/T > 1);
            auto* h_tok = reinterpret_cast<int32_t*>(h_io_packed + io_off_tok);
            auto* h_pos = reinterpret_cast<int32_t*>(h_io_packed + io_off_pos);
            for (int t = 0; t < T; ++t) {
                h_tok[t] = tokens[t];
                h_pos[t] = cur_pos + t;
            }
            size_t copy_end = io_off_pos + static_cast<size_t>(T) * sizeof(int32_t);
            if (use_ple_vram_cache_for(T)) {
                if (captured_map_b == (copy_end - io_off_sp)) {
                    std::atomic_thread_fence(std::memory_order_release);
                } else {
                    OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_sp, h_io_packed + io_off_sp, copy_end - io_off_sp, cudaMemcpyHostToDevice, st_main));
                }
                upload_host_ple_vram_cache_seq(tokens.data(), T, /*advance_history=*/true, /*allow_anchor_prefetch=*/false);
            } else {
                if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
                    host_ple->gather_tokens(tokens.data(), T, ple_history, h_ple_raw_pinned);
                    ple_history = ple_history.advanced(tokens.data(), T, host_ple->params().eos);
                    invalidate_anchor_ple_prefetch();
                    copy_end = io_off_ple + static_cast<size_t>(T) * host_ple->token_bytes();
                }
                if (captured_map_b == (copy_end - io_off_sp)) {
                    std::atomic_thread_fence(std::memory_order_release);
                } else {
                    OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_sp, h_io_packed + io_off_sp, copy_end - io_off_sp, cudaMemcpyHostToDevice, st_main));
                }
            }
            OPTC_CK(cudaGraphLaunch(git->second, st_main));
            out_mapped = decode_graph_mapped[T];
            last_out_was_mapped = out_mapped;
        } else {
            std::vector<int32_t> pos(T);
            for (int t = 0; t < T; ++t) pos[t] = cur_pos + t;
            OPTC_CK(cudaMemcpyAsync(dTokIn, tokens.data(), T * 4, cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dPosIds, pos.data(), T * 4, cudaMemcpyHostToDevice, st_main));
            prepare_host_ple_step(tokens.data(), T);
            if (use_graph) {
                upload_sample_params(/*apply_batch_pen=*/T > 1);
                OPTC_CK(cudaGraphLaunch(git->second, st_main));
                out_mapped = decode_graph_mapped[T];
                last_out_was_mapped = out_mapped;
            } else {
                bool use_tc = (!force_eager && T >= 64 && gdn_tc_ws != nullptr && T <= gdn_tc_max_T);
                used_last_only = (T >= 32);
                enqueue_forward_body(T, use_tc, false, used_last_only);
                out_mapped = last_out_was_mapped;
            }
        }
        OPTC_CK(cudaStreamSynchronize(st_main));
        cur_pos += T;
        maybe_update_lsa_clusters();
        last_tap_T = (used_last_only || T > spec_T_cap) ? 1 : T;

        const int out_idx = used_last_only ? 0 : (T - 1);
        if (out_last_argmax) {
            if (out_mapped && h_out_mapped != nullptr && out_idx < 64) {
                std::atomic_thread_fence(std::memory_order_acquire);
                *out_last_argmax = h_out_mapped[out_idx];
            } else {
                OPTC_CK(cudaMemcpy(out_last_argmax, rt.scratch.out_tokens + out_idx, 4, cudaMemcpyDeviceToHost));
            }
        }
        std::vector<float> last_logits(s.vocab_size);
        OPTC_CK(cudaMemcpy(last_logits.data(), rt.scratch.logits + static_cast<size_t>(out_idx) * s.vocab_size, s.vocab_size * 4, cudaMemcpyDeviceToHost));
        return last_logits;
    }

    // Runs T tokens (graphed when captured!) and returns ALL T target argmax tokens for lossless speculative verification!
    // (For wide prefill T >= 32, only needs last token logits via `forward_tokens` or `prefill_tokens`!)
    // Wave 8B P2 + Wave P1: When `skip_head == true` (and `OPTC_PREFILL_SKIP_HEAD=1`), skips final_hc + LM-Head and uses
    // double-buffered pinned host staging (`h_io_packed`/`h_io_packed_alt` + `ev_io_done[2]`/`ev_ple_done[2]`).
    // When `OPTC_PLE_PREFILL_ASYNC=1` (default ON), overlaps CPU DF11 PLE decode on a persistent background worker
    // + `dPleRaw` H2D on dedicated `st_ple_h2d` with Layer-0 compute and (when `next_tokens` or `prefetch_next_prefill_ple_async`
    // is supplied) overlaps 100% of chunk `i+1`'s DF11 PLE decode with chunk `i`'s Layers 2..39 GPU execution!
    int32_t prefill_tokens(
        const std::vector<int32_t>& tokens,
        bool skip_head = false,
        const int32_t* next_tokens = nullptr,
        int next_T = 0,
        bool defer_sync = false
    ) {
        wait_pending_commit_on(st_main);
        const int T = static_cast<int>(tokens.size());
        check_token_bounds(T, "prefill_tokens");
        PrefillTokPosGuard tok_pos_guard(this, T > 64);
        note_kv_high_water(cur_pos + T);
        ensure_fixed_origin_gdn();
        const size_t pf_off_tok = (T > 64) ? io_off_tok_pre : io_off_tok;
        const size_t pf_off_pos = (T > 64) ? io_off_pos_pre : io_off_pos;
        const bool eff_skip_head = skip_head && use_prefill_skip_head;
        const bool use_dbuf = use_prefill_skip_head && h_io_packed != nullptr && h_io_packed_alt != nullptr;
        const bool use_vram_cache = use_ple_vram_cache_for(T);
        const bool can_async_ple = use_dbuf && use_ple_prefill_async && !use_vram_cache
                                && ple.enabled && ple.embed_table == nullptr
                                && rt.shape.ple_layer_idx >= 0 && rt.shape.ple_layer_idx < rt.shape.n_layers
                                && host_ple && host_ple->is_loaded()
                                && h_ple_raw_pinned_buf[0] && h_ple_raw_pinned_buf[1]
                                && dPleRaw && st_ple_h2d != nullptr;
        pending_prefill_ple_upload_.active = false;
        lookahead_prefill_ple_.pending = false;

        if (can_async_ple) {
            int slot = prefill_io_slot & 1;
            bool prefetch_hit = false;
            {
                std::lock_guard<std::mutex> lk(ple_prefetch_.mu);
                if ((ple_prefetch_.active || ple_prefetch_.ready) &&
                    ple_prefetch_.T == T &&
                    ple_prefetch_.history == ple_history &&
                    static_cast<int>(ple_prefetch_.tokens.size()) == T &&
                    std::memcmp(ple_prefetch_.tokens.data(), tokens.data(), static_cast<size_t>(T) * sizeof(int32_t)) == 0) {
                    slot = ple_prefetch_.slot & 1;
                    prefetch_hit = true;
                }
            }
            if (prefetch_hit) {
                prefill_io_slot = slot ^ 1;
            } else {
                invalidate_prefill_ple_prefetch();
                slot = prefill_io_slot & 1;
                prefill_io_slot ^= 1;
                launch_ple_prefetch_job(slot, tokens.data(), T, ple_history);
            }

            ple_history = ple_history.advanced(tokens.data(), T, host_ple->params().eos);
            invalidate_anchor_ple_prefetch();

            if (prefill_io_pending[slot]) {
                OPTC_CK(cudaEventSynchronize(ev_io_done[slot]));
                prefill_io_pending[slot] = false;
            }
            uint8_t* h_slab = (slot == 0) ? h_io_packed : h_io_packed_alt;
            auto* h_tok = reinterpret_cast<int32_t*>(h_slab + pf_off_tok);
            auto* h_pos = reinterpret_cast<int32_t*>(h_slab + pf_off_pos);
            std::memcpy(h_tok, tokens.data(), static_cast<size_t>(T) * sizeof(int32_t));
            for (int t = 0; t < T; ++t) h_pos[t] = cur_pos + t;

            OPTC_CK(cudaMemcpyAsync(dTokIn, h_tok, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dPosIds, h_pos, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaEventRecord(ev_io_done[slot], st_main));
            prefill_io_pending[slot] = true;
            prefill_ple_io_dirty_ = true;

            pending_prefill_ple_upload_.active      = true;
            pending_prefill_ple_upload_.slot        = slot;
            pending_prefill_ple_upload_.T           = T;
            pending_prefill_ple_upload_.next_tokens = next_tokens;
            pending_prefill_ple_upload_.next_T      = next_T;
            pending_prefill_ple_upload_.next_hist   = ple_history;
        } else if (use_dbuf) {
            invalidate_prefill_ple_prefetch();
            if (prefill_ple_consumed_pending) {
                OPTC_CK(cudaEventSynchronize(ev_ple_consumed));
                prefill_ple_consumed_pending = false;
            }
            const int slot = prefill_io_slot & 1;
            prefill_io_slot ^= 1;
            if (prefill_io_pending[slot]) {
                OPTC_CK(cudaEventSynchronize(ev_io_done[slot]));
                prefill_io_pending[slot] = false;
            }
            if (prefill_ple_h2d_pending[slot]) {
                OPTC_CK(cudaEventSynchronize(ev_ple_done[slot]));
                prefill_ple_h2d_pending[slot] = false;
            }
            uint8_t* h_slab = (slot == 0) ? h_io_packed : h_io_packed_alt;
            auto* h_tok = reinterpret_cast<int32_t*>(h_slab + pf_off_tok);
            auto* h_pos = reinterpret_cast<int32_t*>(h_slab + pf_off_pos);
            std::memcpy(h_tok, tokens.data(), static_cast<size_t>(T) * sizeof(int32_t));
            for (int t = 0; t < T; ++t) h_pos[t] = cur_pos + t;
            const bool do_ple = (!use_vram_cache && host_ple && host_ple->is_loaded() && h_ple_raw_pinned_buf[slot] && dPleRaw);
            if (do_ple) {
                host_ple->gather_tokens(tokens.data(), T, ple_history, h_ple_raw_pinned_buf[slot]);
                ple_history = ple_history.advanced(tokens.data(), T, host_ple->params().eos);
                invalidate_anchor_ple_prefetch();
            }
            OPTC_CK(cudaMemcpyAsync(dTokIn, h_tok, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dPosIds, h_pos, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main));
            if (use_vram_cache) {
                upload_host_ple_vram_cache_seq(tokens.data(), T, /*advance_history=*/true, /*allow_anchor_prefetch=*/false);
            } else if (do_ple) {
                OPTC_CK(cudaMemcpyAsync(
                    dPleRaw, h_ple_raw_pinned_buf[slot],
                    static_cast<size_t>(T) * host_ple->token_bytes(),
                    cudaMemcpyHostToDevice, st_main));
            }
            OPTC_CK(cudaEventRecord(ev_io_done[slot], st_main));
            OPTC_CK(cudaEventRecord(ev_ple_done[slot], st_main));
            prefill_io_pending[slot] = true;
            prefill_ple_h2d_pending[slot] = true;
            prefill_ple_io_dirty_ = true;
        } else {
            sync_pending_prefill_ple_io();
            std::vector<int32_t> pos(T);
            for (int t = 0; t < T; ++t) pos[t] = cur_pos + t;
            OPTC_CK(cudaMemcpyAsync(dTokIn, tokens.data(), T * 4, cudaMemcpyHostToDevice, st_main));
            OPTC_CK(cudaMemcpyAsync(dPosIds, pos.data(), T * 4, cudaMemcpyHostToDevice, st_main));
            prepare_host_ple_step(tokens.data(), T);
        }
        struct PendingPleCleanup {
            OptcEngine* eng;
            ~PendingPleCleanup() noexcept {
                if (eng->pending_prefill_ple_upload_.active) {
                    eng->pending_prefill_ple_upload_.active = false;
                    eng->lookahead_prefill_ple_.pending = false;
                    try { eng->invalidate_prefill_ple_prefetch(); } catch (...) {}
                }
            }
        } ple_cleanup{this};
        bool use_tc = (T >= 64 && gdn_tc_ws != nullptr && T <= gdn_tc_max_T);
        // P0 Defense-in-Depth: prefill_tokens() ALWAYS computes greedy argmax so stale sample_* cannot poison out_tokens/snapshots!
        const int saved_k = sample_top_k;
        const float saved_t = sample_temperature;
        const float saved_p = sample_top_p;
        const uint64_t saved_s = sample_seed;
        sample_top_k = 1; sample_temperature = 0.0f; sample_top_p = 1.0f; sample_seed = 0;
        enqueue_forward_body(T, use_tc, false, /*logits_last_only=*/true, false, false, eff_skip_head);
        sample_top_k = saved_k; sample_temperature = saved_t; sample_top_p = saved_p; sample_seed = saved_s;
        const bool eff_defer_sync = defer_sync && use_short_ttft_z1 && !eff_skip_head && !cold_kv_enabled && !prefill_sync_each_chunk && !use_lsa_indexer;
        if (!eff_defer_sync && (!eff_skip_head || cold_kv_enabled || prefill_sync_each_chunk)) {
            OPTC_CK(cudaStreamSynchronize(st_main));
            note_prefill_stream_synced();
        }
        cur_pos += T;
        maybe_update_lsa_clusters();
        if (tap_capture_all_prefill && tap_capture_tail_n > 0) {
            last_tap_T = std::max(1, std::min(T, std::min(tap_capture_tail_n, tap_buf_cap)));
        } else {
            last_tap_T = (tap_capture_all_prefill && T <= tap_buf_cap) ? T : 1;
        }
        if (eff_skip_head || eff_defer_sync) {
            return -1;
        }
        int32_t last_tok = -1;
        if (last_out_was_mapped && h_out_mapped != nullptr) {
            std::atomic_thread_fence(std::memory_order_acquire);
            last_tok = h_out_mapped[0];
        } else {
            OPTC_CK(cudaMemcpy(&last_tok, rt.scratch.out_tokens, 4, cudaMemcpyDeviceToHost));
        }
        return last_tok;
    }

    // Wave P1: Multi-chunk prefill helper with automatic lookahead double-buffered async CPU DF11 PLE prefetch
    // across every chunk boundary (100% overlap of chunk i+1's DF11 decode during chunk i's Layers 2..39!).
    int32_t prefill_tokens_chunked(
        const std::vector<int32_t>& tokens,
        int chunk_size = 0,
        bool skip_final_head = false
    ) {
        const size_t L = tokens.size();
        if (L == 0) {
            throw std::invalid_argument("OptcEngine::prefill_tokens_chunked: empty token batch");
        }
        const size_t step_sz = (chunk_size > 0)
            ? static_cast<size_t>(std::min(chunk_size, max_batch_cap))
            : static_cast<size_t>((gdn_tc_max_T >= 64) ? gdn_tc_max_T : max_batch_cap);
        int32_t last_tok = -1;
        std::vector<int32_t> chunk;
        chunk.reserve(std::min(L, step_sz));
        for (size_t off = 0; off < L; off += step_sz) {
            const size_t len = std::min(step_sz, L - off);
            const size_t next_off = off + len;
            const bool is_last = (next_off >= L);
            const int32_t* next_ptr = is_last ? nullptr : (tokens.data() + next_off);
            const int next_T = is_last ? 0 : static_cast<int>(std::min(step_sz, L - next_off));
            chunk.assign(tokens.begin() + static_cast<std::ptrdiff_t>(off),
                         tokens.begin() + static_cast<std::ptrdiff_t>(next_off));
            last_tok = prefill_tokens(chunk, is_last ? skip_final_head : true, next_ptr, next_T);
        }
        return last_tok;
    }

    std::vector<int32_t> forward_tokens_all_argmax(const std::vector<int32_t>& tokens) {
        wait_pending_commit_on(st_main);
        const int T = static_cast<int>(tokens.size());
        check_token_bounds(T, "forward_tokens_all_argmax", spec_T_cap);
        PrefillTokPosGuard tok_pos_guard(this, T > 64);
        note_kv_high_water(cur_pos + T);
        ensure_fixed_origin_gdn();
        auto git = decode_graphs.find(T);
        const auto oit_z4s = (git != decode_graphs.end()) ? decode_graph_l0_overlap_ple.find(T) : decode_graph_l0_overlap_ple.end();
        const bool graph_l0_overlap_ple = (oit_z4s != decode_graph_l0_overlap_ple.end() && oit_z4s->second);
        const bool packed_h2d = use_packed_h2d && !canonical_prefix_invariant && h_io_packed != nullptr && d_io_packed != nullptr && T <= 64;
        const auto mit_z4a = (git != decode_graphs.end() && use_z4a_decode_mapped_in) ? decode_graph_mapped_in_bytes.find(T) : decode_graph_mapped_in_bytes.end();
        const size_t captured_map_b = (mit_z4a != decode_graph_mapped_in_bytes.end()) ? mit_z4a->second : 0;
        const bool l0_overlap_valid = graph_l0_overlap_ple && packed_h2d && (T == 1) && can_use_z4s_l0_overlap_ple(1, false)
                                   && (captured_map_b == (io_off_pos + sizeof(int32_t) - io_off_sp));
        const bool use_graph = (!cold_kv_enabled && git != decode_graphs.end()
                                && (!graph_l0_overlap_ple || l0_overlap_valid));
        const bool use_l0_overlap = use_graph && l0_overlap_valid;
        const bool out_mapped_graph = use_graph && decode_graph_mapped[T];
        // Gate W-4 pure 1T spin on DF11 spinners being asleep (use_l0_overlap or no host_ple loaded) so
        // 5 busy-spinning DF11 cores never collide with the spin thread (verified -19.4 us & 40.9->4.3 us spread!).
        const bool df11_spinners_asleep = use_l0_overlap || !(host_ple && host_ple->is_loaded());
        const bool use_hybrid_sync = use_z4s_hybrid_sync && use_graph && out_mapped_graph
                                  && (T == 1) && !fixed_origin_gdn && (h_out_mapped != nullptr)
                                  && (df11_spinners_asleep || use_z4s_hybrid_sync_force);

        bool out_mapped = false;
        std::chrono::steady_clock::time_point t_launch{};
        if (use_l0_overlap) {
            // Wave Z4s (W-3): Launch decode_graphs[1] BEFORE host PLE gather; run 1T serial DF11 inside ~100-120 us WDDM+L0 window!
            sync_pending_prefill_ple_io();
            fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(h_io_packed + io_off_sp), /*apply_batch_pen=*/false);
            *reinterpret_cast<int32_t*>(h_io_packed + io_off_tok) = tokens[0];
            *reinterpret_cast<int32_t*>(h_io_packed + io_off_pos) = cur_pos;
            const uint64_t next_seq = ++ple_ready_seq_counter_;
            *reinterpret_cast<uint64_t*>(h_io_packed + io_off_ple_seq) = next_seq;
            if (use_hybrid_sync) {
                *reinterpret_cast<volatile int32_t*>(h_out_mapped) = -1;
            }
            std::atomic_thread_fence(std::memory_order_release);
            t_launch = std::chrono::steady_clock::now();
            OPTC_CK(cudaGraphLaunch(git->second, st_main));
            (void)cudaStreamQuery(st_main);

            std::exception_ptr ple_ex = nullptr;
            try {
                host_ple->gather_tokens(tokens.data(), 1, ple_history, h_ple_raw_pinned, /*force_serial=*/true);
            } catch (...) {
                ple_ex = std::current_exception();
            }
            // ALWAYS release-store ready seq so GPU ple_dequant_fp8_mapped_wait_kernel can NEVER hang!
            store_release_u64_host(h_ple_ready_seq, next_seq);
            if (ple_ex) {
                (void)cudaStreamSynchronize(st_main);
                std::rethrow_exception(ple_ex);
            }
            ple_history = ple_history.advanced(tokens.data(), 1, host_ple->params().eos);
            invalidate_anchor_ple_prefetch();
            out_mapped = out_mapped_graph;
            last_out_was_mapped = out_mapped;
        } else {
            if (packed_h2d) {
                sync_pending_prefill_ple_io();
                fill_sample_params_struct(*reinterpret_cast<kernels::SampleParamsDevice*>(h_io_packed + io_off_sp), /*apply_batch_pen=*/T > 1);
                auto* h_tok = reinterpret_cast<int32_t*>(h_io_packed + io_off_tok);
                auto* h_pos = reinterpret_cast<int32_t*>(h_io_packed + io_off_pos);
                for (int t = 0; t < T; ++t) {
                    h_tok[t] = tokens[t];
                    h_pos[t] = cur_pos + t;
                }
                size_t copy_end = io_off_pos + static_cast<size_t>(T) * sizeof(int32_t);
                if (use_ple_vram_cache_for(T)) {
                    if (captured_map_b == (copy_end - io_off_sp) && captured_map_b > 0) {
                        std::atomic_thread_fence(std::memory_order_release);
                    } else {
                        OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_sp, h_io_packed + io_off_sp, copy_end - io_off_sp, cudaMemcpyHostToDevice, st_main));
                    }
                    upload_host_ple_vram_cache_seq(tokens.data(), T, /*advance_history=*/true, /*allow_anchor_prefetch=*/false);
                } else {
                    if (host_ple && host_ple->is_loaded() && h_ple_raw_pinned && dPleRaw) {
                        host_ple->gather_tokens(tokens.data(), T, ple_history, h_ple_raw_pinned);
                        ple_history = ple_history.advanced(tokens.data(), T, host_ple->params().eos);
                        invalidate_anchor_ple_prefetch();
                        copy_end = io_off_ple + static_cast<size_t>(T) * host_ple->token_bytes();
                    }
                    if (captured_map_b == (copy_end - io_off_sp) && captured_map_b > 0) {
                        std::atomic_thread_fence(std::memory_order_release);
                    } else {
                        OPTC_CK(cudaMemcpyAsync(d_io_packed + io_off_sp, h_io_packed + io_off_sp, copy_end - io_off_sp, cudaMemcpyHostToDevice, st_main));
                    }
                }
            } else {
                if (T <= 64 && h_io_pinned != nullptr) {
                    for (int t = 0; t < T; ++t) {
                        h_io_pinned->tok[t] = tokens[t];
                        h_io_pinned->pos[t] = cur_pos + t;
                    }
                    OPTC_CK(cudaMemcpyAsync(dTokIn,  h_io_pinned->tok, T * 4, cudaMemcpyHostToDevice, st_main));
                    OPTC_CK(cudaMemcpyAsync(dPosIds, h_io_pinned->pos, T * 4, cudaMemcpyHostToDevice, st_main));
                } else {
                    std::vector<int32_t> pos(T);
                    for (int t = 0; t < T; ++t) pos[t] = cur_pos + t;
                    OPTC_CK(cudaMemcpyAsync(dTokIn, tokens.data(), T * 4, cudaMemcpyHostToDevice, st_main));
                    OPTC_CK(cudaMemcpyAsync(dPosIds, pos.data(), T * 4, cudaMemcpyHostToDevice, st_main));
                }
                prepare_host_ple_step(tokens.data(), T);
                if (use_graph) upload_sample_params(/*apply_batch_pen=*/T > 1);
            }

            if (use_graph) {
                if (use_hybrid_sync) {
                    *reinterpret_cast<volatile int32_t*>(h_out_mapped) = -1;
                    std::atomic_thread_fence(std::memory_order_release);
                    t_launch = std::chrono::steady_clock::now();
                }
                OPTC_CK(cudaGraphLaunch(git->second, st_main));
                if (use_hybrid_sync) {
                    (void)cudaStreamQuery(st_main);
                }
                out_mapped = out_mapped_graph;
                last_out_was_mapped = out_mapped;
            } else {
                const bool want_argmax_only = use_w5b_lmhead_argmax_only && can_use_lmhead_tc(T)
                                           && !(sample_temperature > 0.0f && sample_top_k > 1);
                enqueue_forward_body(T, false, false, false, false, /*argmax_only=*/want_argmax_only);
                out_mapped = last_out_was_mapped;
            }
        }
        std::vector<int32_t> preds(T);
        if (out_mapped && h_out_mapped != nullptr && T <= 64) {
            if (use_hybrid_sync) {
                wait_hybrid_mapped_out(1, t_launch, z4s_ema_t1_us_);
            } else {
                OPTC_CK(cudaStreamSynchronize(st_main));
                std::atomic_thread_fence(std::memory_order_acquire);
            }
            std::memcpy(preds.data(), h_out_mapped, static_cast<size_t>(T) * sizeof(int32_t));
        } else if (T <= 64 && h_io_pinned != nullptr) {
            OPTC_CK(cudaMemcpyAsync(h_io_pinned->out, rt.scratch.out_tokens, T * 4, cudaMemcpyDeviceToHost, st_main));
            OPTC_CK(cudaStreamSynchronize(st_main));
            std::memcpy(preds.data(), h_io_pinned->out, T * 4);
        } else {
            OPTC_CK(cudaStreamSynchronize(st_main));
            OPTC_CK(cudaMemcpy(preds.data(), rt.scratch.out_tokens, T * 4, cudaMemcpyDeviceToHost));
        }
        cur_pos += T;
        maybe_update_lsa_clusters();
        last_tap_T = (T > spec_T_cap) ? 1 : T;
        return preds;
    }

    // Wave Z4b (W-1 + W-6): Depth-2 Pre-Queued Self-Chained Plain T=1 Decode Loop!
    // Pre-queues token `N+1` while GPU runs Layers 1..39 of token `N` (~0.2 us inter-token GPU gap,
    // eliminating the ~45-65 us WDDM cudaGraphLaunch gap!), runs 1T serial DF11 PLE inside Layer 0 (~43.6 us),
    // hides host token decode / SSE flush / loop detection behind Layers 1..39, and skips already-queued
    // post-EOS steps cleanly on-device via CUDA IF conditional node with ZERO state mutation or PLE hang!
    enum class ChainStepAction : uint8_t {
        CONTINUE = 0,
        STOP_NOW = 1,
    };

    struct DecodeChainResult {
        int32_t next_tok          = -1;
        bool    hit_eos           = false;
        bool    stopped_by_cb     = false;
        bool    cb_ingested_extra = false; // true if STOP_NOW fired while step+1 was already pre-queued & drained
    };

    template <typename OnTokenFn>
    DecodeChainResult run_decode_chain_t1(
        int32_t first_anchor_tok,
        int max_steps,
        int32_t eos0,
        int32_t eos1,
        OnTokenFn&& on_token
    ) {
        DecodeChainResult res{};
        if (max_steps <= 0 || !can_run_decode_chain_t1() || decode_graph_while == nullptr) {
            res.next_tok = first_anchor_tok;
            return res;
        }
        wait_pending_commit_on(st_main);
        sync_pending_prefill_ple_io();
        note_kv_high_water(cur_pos + max_steps);
        ensure_fixed_origin_gdn();

        const int32_t V = rt.shape.vocab_size;
        const bool uses_ple_wait = decode_graph_chain_uses_ple_wait;
        kernels::SampleParamsDevice sp{};
        fill_sample_params_struct(sp, /*apply_batch_pen=*/false);

        auto set_host_cancel_release = [&]() noexcept {
            std::atomic_thread_fence(std::memory_order_release);
            *reinterpret_cast<volatile int32_t*>(&h_chain_io_mapped->host_cancel) = 1;
        };

        auto wait_ring_slot = [&](int step_idx, uint64_t unblock_seq) -> int32_t {
            const int32_t* p = h_chain_io_mapped->out_ring + step_idx;
            const auto t0 = std::chrono::steady_clock::now();
            uint32_t spins = 0;
            for (;;) {
                if (*reinterpret_cast<const volatile int32_t*>(p) != -1) {
                    break;
                }
                OPTC_CPU_PAUSE();
                if ((++spins & 1023u) == 0u) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count();
                    if (ms >= 50) {
                        // Never call cudaStreamSynchronize mid-WHILE while GPU is still active (would deadlock PLE wait!).
                        cudaError_t q = cudaStreamQuery(st_main);
                        if (q == cudaSuccess) {
                            break;
                        }
                        if (q != cudaErrorNotReady) {
                            OPTC_CK(q);
                        }
                        if (ms >= 5000) {
                            set_host_cancel_release();
                            if (uses_ple_wait) {
                                store_release_u64_host(&h_chain_io_mapped->ple_ready_seq, unblock_seq);
                            }
                            OPTC_CK(cudaStreamSynchronize(st_main));
                            break;
                        }
                        std::this_thread::yield();
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            return *reinterpret_cast<const volatile int32_t*>(p);
        };

        int32_t cur_anchor = first_anchor_tok;
        int rem_steps = max_steps;
        const int max_chunk = std::max(1, std::min(z4b_chain_chunk_steps_, kChainWhileRingCap));

        while (rem_steps > 0) {
            const int chunk_steps = std::min(rem_steps, max_chunk);
            const uint64_t seq0 = ple_ready_seq_counter_ + 1ULL;
            ple_ready_seq_counter_ += static_cast<uint64_t>(chunk_steps + 2);

            if (uses_ple_wait) {
                store_release_u64_host(&h_chain_io_mapped->ple_ready_seq, seq0 - 1ULL);
            }
            *reinterpret_cast<volatile int32_t*>(&h_chain_io_mapped->host_cancel) = 0;
            std::memset(h_chain_io_mapped->out_ring, 0xFF, static_cast<size_t>(chunk_steps) * sizeof(int32_t));
            std::atomic_thread_fence(std::memory_order_release);

            // Single-launch WHILE loop: ZERO inter-token WDDM launch boundaries for all `chunk_steps` tokens!
            kernels::chain_init_kernel<<<1, 1, 0, st_main>>>(
                d_chain_ctrl, dSampleParams, dTokIn_dec, dPosIds_dec,
                sp, cur_anchor, cur_pos, eos0, eos1, V, seq0, seq0, static_cast<uint32_t>(chunk_steps));
            OPTC_CK(cudaGraphLaunch(decode_graph_while, st_main));
            (void)cudaStreamQuery(st_main);

            // Step 0 PLE gather (overlapped with chunk WDDM submit + Layer 0!)
            if (uses_ple_wait) {
                std::exception_ptr ple_ex = nullptr;
                try {
                    host_ple->gather_tokens(&cur_anchor, 1, ple_history, h_ple_raw_pinned, /*force_serial=*/true);
                } catch (...) {
                    ple_ex = std::current_exception();
                }
                if (ple_ex) {
                    set_host_cancel_release();
                    store_release_u64_host(&h_chain_io_mapped->ple_ready_seq, seq0 + static_cast<uint64_t>(chunk_steps));
                    (void)cudaStreamSynchronize(st_main);
                    std::rethrow_exception(ple_ex);
                }
                store_release_u64_host(&h_chain_io_mapped->ple_ready_seq, seq0);
            }

            for (int step = 0; step < chunk_steps; ++step) {
                const int32_t tok = wait_ring_slot(step, seq0 + static_cast<uint64_t>(chunk_steps));

                // Step `step` definitely executed on GPU with input `cur_anchor`!
                cur_pos += 1;
                if (uses_ple_wait) {
                    ple_history = ple_history.advanced(&cur_anchor, 1, host_ple->params().eos);
                    invalidate_anchor_ple_prefetch();
                }
                cur_anchor = tok;

                const bool is_eos = (tok == eos0) || (tok == eos1) || (tok < 0) || (tok >= V);
                if (is_eos) {
                    // On-device epilogue already cleared WHILE handle -> exits cleanly with 0 state mutation!
                    res.next_tok = tok;
                    res.hit_eos  = true;
                    OPTC_CK(cudaStreamSynchronize(st_main));
                    last_tap_T = 1;
                    return res;
                }

                // 1) Time-critical: immediately produce PLE for step+1 inside ~75 us (WHILE back-edge + Layer 0) window!
                const bool has_next_in_chunk = (step + 1 < chunk_steps);
                if (uses_ple_wait && has_next_in_chunk) {
                    std::exception_ptr ple_ex = nullptr;
                    try {
                        host_ple->gather_tokens(&tok, 1, ple_history, h_ple_raw_pinned, /*force_serial=*/true);
                    } catch (...) {
                        ple_ex = std::current_exception();
                    }
                    if (ple_ex) {
                        set_host_cancel_release();
                        store_release_u64_host(&h_chain_io_mapped->ple_ready_seq, seq0 + static_cast<uint64_t>(chunk_steps));
                        (void)cudaStreamSynchronize(st_main);
                        std::rethrow_exception(ple_ex);
                    }
                    store_release_u64_host(&h_chain_io_mapped->ple_ready_seq, seq0 + static_cast<uint64_t>(step + 1));
                }

                // 2) W-6 Host Pipeline: run decode_token / SSE flush / loop detection behind step+1's ~2.1 ms GPU execution!
                ChainStepAction act = ChainStepAction::CONTINUE;
                try {
                    act = on_token(tok);
                } catch (...) {
                    set_host_cancel_release();
                    if (uses_ple_wait) {
                        store_release_u64_host(&h_chain_io_mapped->ple_ready_seq, seq0 + static_cast<uint64_t>(chunk_steps));
                    }
                    (void)cudaStreamSynchronize(st_main);
                    throw;
                }

                if (act == ChainStepAction::STOP_NOW) {
                    set_host_cancel_release();
                    if (uses_ple_wait) {
                        // Unblock any step+2 that may have started if on_token() stalled > 1 GPU step (0 ms drain!).
                        store_release_u64_host(&h_chain_io_mapped->ple_ready_seq, seq0 + static_cast<uint64_t>(chunk_steps));
                    }
                    OPTC_CK(cudaStreamSynchronize(st_main));
                    kernels::ChainControlDevice h_ctrl{};
                    OPTC_CK(cudaMemcpy(&h_ctrl, d_chain_ctrl, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
                    const uint32_t ran = h_ctrl.steps_executed;
                    const uint32_t accounted = static_cast<uint32_t>(step + 1);
                    if (ran > accounted) {
                        const uint32_t extra = ran - accounted;
                        cur_pos += static_cast<int>(extra);
                        if (uses_ple_wait) {
                            for (uint32_t k = 0; k < extra; ++k) {
                                const int32_t extra_in_tok = h_chain_io_mapped->out_ring[step + static_cast<int>(k)];
                                ple_history = ple_history.advanced(&extra_in_tok, 1, host_ple->params().eos);
                            }
                            invalidate_anchor_ple_prefetch();
                        }
                        res.cb_ingested_extra = true;
                    }
                    res.next_tok      = tok;
                    res.stopped_by_cb = true;
                    last_tap_T = 1;
                    return res;
                }
                res.next_tok = tok;
            }

            OPTC_CK(cudaStreamSynchronize(st_main));
            rem_steps -= chunk_steps;
        }

        last_tap_T = 1;
        return res;
    }
};

} // namespace optc
