#pragma once
// Option C Kernel #8 v2 — 100%-Coalesced GPU-Resident MoE Router Top-K + Compact CSR Sort (`router_topk_sort.cuh`)
// ZERO CPU-GPU sync! Fully CUDA-Graph capturable for BOTH Qwen4-35B-A3B (L0..15:k6 / L16..39:k4, E=256)
// and Flash-Next-125B (H=2560, E=256).
//
// v2 Blackwell Roofline:
//   - Stage A (`router_gate_gemv_kernel`, 1 warp/expert, 4 warps/CTA -> 64 CTAs): 100% coalesced `uint4` (128B/warp)
//     loads of W_gate[e, :] shared across ALL T tokens simultaneously (1x weight read instead of Tx uncoalesced!)
//   - Stage B (`router_softmax_topk_compact_kernel`, 1 CTA, 256 threads): parallel warp-per-token softmax + Top-K
//     + CSR compaction into active_exp, tok_offsets, tok_ids, tok_weights, tok_slot_map, *d_U_active!
//   -> Cuts 40-layer GPU router overhead by ~15-20x (~4.75 ms -> ~0.25 ms)!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "ptx_cache_hints.cuh"
#include "optc/tier_c_codesign.hpp"

namespace optc::kernels {

// Stage A (v3 Blackwell Tensor-Core `m16n8k16.f32.bf16.bf16.f32` for T=8, ZERO atomics!):
//   100% coalesced uint4 SMEM-staged loads; SK = H / 256 -> each CTA processes exactly 1 single 256-K chunk
//   (128 CTAs for H=2048/E=256, 160 CTAs for Flash-Next H=2560/E=256 -> ONLY 1 __syncthreads()!).
//   Partials [SK, 8, E] are summed in-register directly inside `router_softmax_topk_compact_kernel` (0 extra launches!).
template <int T_MAX = 8>
__global__ void router_gate_tc_v3_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,      // [nt, H] BF16
    const __nv_bfloat16* __restrict__ W_gate, // [E, H] BF16
    float* __restrict__ partial,              // [nt, E, SK] FP32
    int H, int E, int SK, int nt = T_MAX
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32,
                  "router_gate_tc_v3_splitk_kernel supports T_MAX in {8, 16, 32}");
    constexpr int N_TILES = T_MAX / 8;
    const int e_base = blockIdx.x * 16;
    const int sk     = blockIdx.y;
    if (e_base >= E) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int k_per_cta = H / SK; // 256 for H=2048 (SK=8) and H=2560 (SK=10)!
    const int k_beg = sk * k_per_cta;
    const int k_end = k_beg + k_per_cta;

    union alignas(16) ShTc {
        struct {
            __nv_bfloat16 w[16][256];      // 8 KB
            __nv_bfloat16 x[T_MAX][256];   // 4, 8, or 16 KB (24 KB max for T_MAX=32)
        } k;
        float sm[8][16][T_MAX];            // 4, 8, or 16 KB (disjoint lifetime after k0 loop)
    };
    __shared__ alignas(16) ShTc sh;

    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;
    for (int k0 = k_beg; k0 < k_end; k0 += 256) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = tid + pass * 256;
            int wr = idx >> 5;
            int wc = (idx & 31) * 8;
            *reinterpret_cast<uint4*>(&sh.k.w[wr][wc]) =
                *reinterpret_cast<const uint4*>(W_gate + static_cast<size_t>(e_base + wr) * H + k0 + wc);
        }
        #pragma unroll
        for (int p = 0; p < N_TILES; ++p) {
            const int x_row = (tid >> 5) + p * 8;
            const int x_col = (tid & 31) * 8;
            if (x_row < nt) {
                *reinterpret_cast<uint4*>(&sh.k.x[x_row][x_col]) =
                    *reinterpret_cast<const uint4*>(X + static_cast<size_t>(x_row) * H + k0 + x_col);
            } else {
                *reinterpret_cast<uint4*>(&sh.k.x[x_row][x_col]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g][kc + t * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][kc + t * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g][kc + 8 + t * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.k.w[g + 8][kc + 8 + t * 2]);
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[nt_i * 8 + g][kc + t * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[nt_i * 8 + g][kc + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        sh.sm[warp][g][nt_i * 8 + t * 2 + 0]     = d[nt_i][0];
        sh.sm[warp][g][nt_i * 8 + t * 2 + 1]     = d[nt_i][1];
        sh.sm[warp][g + 8][nt_i * 8 + t * 2 + 0] = d[nt_i][2];
        sh.sm[warp][g + 8][nt_i * 8 + t * 2 + 1] = d[nt_i][3];
    }
    __syncthreads();

    constexpr int TK_MASK = T_MAX - 1;
    constexpr int ER_SH   = (T_MAX == 32) ? 5 : ((T_MAX == 16) ? 4 : 3);
    #pragma unroll
    for (int idx = tid; idx < 16 * T_MAX; idx += 256) {
        const int er = idx >> ER_SH, tk = idx & TK_MASK;
        if (tk < nt) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh.sm[w][er][tk];
            // Contiguous [T, E, SK] layout so router_softmax loads all SK partials sequentially in 1 cache line!
            partial[(static_cast<size_t>(tk) * E + (e_base + er)) * SK + sk] = sum;
        }
    }
}

// Stage A: 100% coalesced 1-warp-per-expert ZERO-SPILL GEMV across compile-time NT tokens (reads W_gate ONCE!)
template <int NT>
__global__ void router_gate_gemv_tiled_kernel(
    const __nv_bfloat16* __restrict__ X,      // [NT, H] BF16 (L2-hot!)
    const __nv_bfloat16* __restrict__ W_gate, // [E, H] BF16
    float* __restrict__ logits,               // [NT, E] FP32 scratch
    int H,
    int E
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 2 + warp; // 2 warps/CTA -> 128 CTAs for E=256 (saturates 170 SMs!)
    if (e >= E) return;

    const __nv_bfloat16* wr = W_gate + static_cast<size_t>(e) * H;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    // Each lane loads 8 BF16 elements (uint4 = 16B) per iter -> 32 lanes x 16B = 512B (256 BF16) 100% coalesced!
    for (int i = lane * 8; i < H; i += 256) {
        const uint4 wraw = *reinterpret_cast<const uint4*>(wr + i);
        const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        float2 w0 = __bfloat1622float2(wv[0]);
        float2 w1 = __bfloat1622float2(wv[1]);
        float2 w2 = __bfloat1622float2(wv[2]);
        float2 w3 = __bfloat1622float2(wv[3]);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * H + i);
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            float2 x0 = __bfloat1622float2(xv[0]);
            float2 x1 = __bfloat1622float2(xv[1]);
            float2 x2 = __bfloat1622float2(xv[2]);
            float2 x3 = __bfloat1622float2(xv[3]);
            acc[t] = fmaf(x0.x, w0.x, acc[t]);
            acc[t] = fmaf(x0.y, w0.y, acc[t]);
            acc[t] = fmaf(x1.x, w1.x, acc[t]);
            acc[t] = fmaf(x1.y, w1.y, acc[t]);
            acc[t] = fmaf(x2.x, w2.x, acc[t]);
            acc[t] = fmaf(x2.y, w2.y, acc[t]);
            acc[t] = fmaf(x3.x, w3.x, acc[t]);
            acc[t] = fmaf(x3.y, w3.y, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) logits[static_cast<size_t>(t) * E + e] = v;
    }
}

// Stage B: Single 256-thread CTA (8 warps) performs Softmax + Top-K (parallel across T tokens!) + CSR compaction!
__global__ void router_softmax_topk_compact_kernel(
    const float* __restrict__ logits,         // [split_k, T, E] FP32
    int32_t* __restrict__ raw_exp,            // [T * K]
    float*   __restrict__ raw_w,              // [T * K]
    int32_t* __restrict__ d_U_active,         // [1]
    int32_t* __restrict__ active_exp,         // [max_U]
    int32_t* __restrict__ tok_offsets,        // [max_U + 1]
    int32_t* __restrict__ tok_ids,            // [T * K]
    float*   __restrict__ tok_weights,        // [T * K]
    int32_t* __restrict__ tok_slot_map,       // [T * K]
    int T,
    int K,
    int E,
    int split_k = 1
) {
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31

    __shared__ int32_t sh_raw_e[32 * 8];
    __shared__ float   sh_raw_w[32 * 8];
    __shared__ int32_t sh_cur[256];

    // 1) Each warp processes token(s) t = warp, warp + 8, ... (all 8 tokens in parallel for T<=8!)
    for (int t = warp; t < T; t += 8) {
        const float* lrow = logits + static_cast<size_t>(t) * E * split_k;
        // Each of 32 lanes owns 8 experts (32 * 8 = 256)
        float vals[8];
        float mx = -1e30f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int e = lane + r * 32;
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
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int e = lane + r * 32;
            float p = (e < E) ? __expf(vals[r] - mx) : 0.0f;
            vals[r] = p;
            sum += p;
        }
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        float inv_s = 1.0f / fmaxf(sum, 1e-12f);
        #pragma unroll
        for (int r = 0; r < 8; ++r) vals[r] *= inv_s;

        // Warp-parallel Top-K (K <= 8 iterations of 32-lane argmax -> ~0.3 us total!)
        float w_sum = 0.0f;
        int chosen[8];
        float wv[8];
        for (int k = 0; k < K; ++k) {
            float bv = -1.0f;
            int be = 1000000;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int e = lane + r * 32;
                if (vals[r] > bv || (vals[r] == bv && e < be)) { bv = vals[r]; be = e; }
            }
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                int oe = __shfl_xor_sync(0xffffffffu, be, o);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
            }
            if (be >= E) be = 0;
            chosen[k] = be;
            wv[k] = bv;
            w_sum += bv;
            // Mask out winning expert in its owning lane
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (lane + r * 32 == be) vals[r] = -2.0f;
            }
        }
        if (lane < K) {
            float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            int idx = t * K + lane;
            int ce = chosen[lane];
            float cw = wv[lane] * inv_w;
            sh_raw_e[idx] = ce;
            sh_raw_w[idx] = cw;
            raw_exp[idx]  = ce;
            raw_w[idx]    = cw;
        }
    }
    __syncthreads();

    // 2) Parallel count per expert e = tid (0..255) + 8-warp ballot/scan CSR compaction (ZERO 256-iter serial loop!)
    const int total = T * K;
    int32_t cnt = 0;
    if (tid < E) {
        for (int i = 0; i < total; ++i) {
            if (sh_raw_e[i] == tid) ++cnt;
        }
    }
    const uint32_t active_mask = __ballot_sync(0xffffffffu, cnt > 0);
    const int32_t warp_u_cnt = __popc(active_mask);
    const int32_t lane_u_off = __popc(active_mask & ((1u << lane) - 1u));

    // Warp inclusive prefix sum of cnt -> exclusive offset within warp
    int32_t scan_c = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int32_t up = __shfl_up_sync(0xffffffffu, scan_c, o);
        if (lane >= o) scan_c += up;
    }
    const int32_t lane_s_off = scan_c - cnt;

    __shared__ int32_t sh_warp_u[8];
    __shared__ int32_t sh_warp_s[8];
    if (lane == 31) {
        sh_warp_u[warp] = warp_u_cnt;
        sh_warp_s[warp] = scan_c;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t wu = (lane < 8) ? sh_warp_u[lane] : 0;
        int32_t ws = (lane < 8) ? sh_warp_s[lane] : 0;
        int32_t wu_s = wu, ws_s = ws;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            int32_t up_u = __shfl_up_sync(0xffffffffu, wu_s, o);
            int32_t up_s = __shfl_up_sync(0xffffffffu, ws_s, o);
            if (lane >= o) { wu_s += up_u; ws_s += up_s; }
        }
        if (lane < 8) {
            sh_warp_u[lane] = wu_s - wu;
            sh_warp_s[lane] = ws_s - ws;
        }
        if (lane == 7) {
            *d_U_active = wu_s;
            tok_offsets[wu_s] = ws_s;
        }
    }
    __syncthreads();

    if (cnt > 0) {
        const int32_t u_idx = sh_warp_u[warp] + lane_u_off;
        const int32_t s_off = sh_warp_s[warp] + lane_s_off;
        active_exp[u_idx] = tid;
        tok_offsets[u_idx] = s_off;
        sh_cur[tid] = s_off;
    }
    __syncthreads();

    // 100% Parallel Deterministic Scatter (zero serial tid==0 bottleneck, exact rank order!)
    if (tid < total) {
        const int ej = sh_raw_e[tid];
        int rank = 0;
        for (int j = 0; j < tid; ++j) rank += (sh_raw_e[j] == ej);
        const int dst = sh_cur[ej] + rank;
        tok_ids[dst]      = tid / K;
        tok_weights[dst]  = sh_raw_w[tid];
        tok_slot_map[tid] = dst;
    }
}

// ============================================================================
// Wave 5B2 (WT-5B2): Blackwell sm_120a Blazing-Fast MoE Router (T=1 & 2<=T<=32)
//   - Controlled by cached static env toggle `OPTC_USE_W5B2_ROUTER` (default true;
//     auto-disabled whenever `canonical_prefix_invariant` / `force_tc_t1 == true`).
//   - Optional `OPTC_W5B2_ROUTER_FUSED` (default true):
//       * true  -> 1-launch lock-free atomic turnstile fusing GEMV/TC-GEMM + Softmax + Top-K + CSR
//                  (eliminates 40 inter-kernel barriers/graph nodes across 40 layers!)
//       * false -> 2-launch split (`router_t1_gemv_128cta_kernel` / `router_gemm_tc_small_kernel`
//                  + `router_topk_sort_1cta_kernel`)
//   - T == 1: 128 CTAs x 256T (1 single wave on 170 SMs, 8 warps/SM, 2 experts/CTA),
//             100% coalesced 128B `ldg_stream_u4` (L2::evict_first) W_gate loads sharing L2-hot X
//             in registers -> 1-iteration zero-loop burst for H=2048!
//   - 2 <= T <= 32: Native sm_120a `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`,
//             BN=8 x SK=4 = 128 CTAs (1 single wave, 1.00x W_gate read!), BK=128,
//             3-stage (MT=16) / 2-stage (MT=32) `cp.async.cg` (NO L2::evict_first!),
//             XOR-swizzled 0-bank-conflict `ldmatrix`, deterministic L2 split-K reduction -> [T, E],
//             O(1) 32-bit `sh_tok_mask[256]` `__popc` count + exact deterministic rank scatter!
// ============================================================================

inline bool& optc_w5b2_router_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W5B2_ROUTER");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline bool optc_use_w5b2_router() {
    return optc_w5b2_router_state();
}

inline void optc_set_w5b2_router_enabled(bool en) {
    optc_w5b2_router_state() = en;
}

inline int& optc_w5b2_router_fused_mode_state() {
    static int mode = []() -> int {
        const char* v = std::getenv("OPTC_W5B2_ROUTER_FUSED");
        if (!v || !*v) return -1; // auto: T==1 -> Fused 1L, 2<=T<=32 -> 2-Kernel
        const bool en = !(v[0] == '0' && v[1] == '\0') &&
                        !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
        return en ? 1 : 0;
    }();
    return mode;
}

inline bool optc_use_w5b2_router_fused(bool default_val = true) {
    const int m = optc_w5b2_router_fused_mode_state();
    return (m < 0) ? default_val : (m != 0);
}

inline void optc_set_w5b2_router_fused(bool en) {
    optc_w5b2_router_fused_mode_state() = en ? 1 : 0;
}

#ifndef OPTC_USE_W8A2_T32_HELPER_DEFINED
#define OPTC_USE_W8A2_T32_HELPER_DEFINED
inline bool optc_use_w8a2_t32() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W8A2_T32");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w8a2_dense() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w8a2_t32()) return false;
        const char* v = std::getenv("OPTC_W8A2_DENSE");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w8a2_hc() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w8a2_t32()) return false;
        const char* v = std::getenv("OPTC_W8A2_HC");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w8a2_moe() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w8a2_t32()) return false;
        const char* v = std::getenv("OPTC_W8A2_MOE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
#endif

#ifndef OPTC_USE_W8C1_DUALLANE_HELPER_DEFINED
#define OPTC_USE_W8C1_DUALLANE_HELPER_DEFINED
inline bool optc_use_w8c1_duallane() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W8C1_DUALLANE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
#endif

#ifndef OPTC_USE_W9B_MOE_RTR_HELPER_DEFINED
#define OPTC_USE_W9B_MOE_RTR_HELPER_DEFINED
inline bool optc_use_w9b_moe_rtr() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W9B_MOE_RTR");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w9b_moe() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w9b_moe_rtr()) return false;
        const char* v = std::getenv("OPTC_W9B_MOE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w9b_router() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w9b_moe_rtr()) return false;
        const char* v = std::getenv("OPTC_W9B_ROUTER");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
#endif

#ifndef OPTC_MOE_SPLITM_TILES_DEFINED
#define OPTC_MOE_SPLITM_TILES_DEFINED
struct MoeSplitMTileTable {
    int32_t* tile_exp   = nullptr; // [max_tiles] expert id
    int32_t* tile_m_off = nullptr; // [max_tiles] absolute start slot in tok_ids / M_q4
    int32_t* tile_m_len = nullptr; // [max_tiles] bits 0..15 = len in [1,tile_m]; bit 16 = split expert (L2 weight reuse)
    int32_t* d_n_tiles  = nullptr; // [1] active tile count
    int      tile_m     = 16;      // 16 (legacy splitm) or 32 (Track A A6 single-pass hot-expert T=32/64)
    bool valid() const {
        return tile_exp != nullptr && tile_m_off != nullptr && tile_m_len != nullptr && d_n_tiles != nullptr;
    }
};
#endif

__device__ __forceinline__ float w5b2_ldcg_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

// L2-resident lock-free turnstile counters & Split-K partials (128 KB BSS, zero external alloc!)
static __device__ unsigned int g_w5b2_t1_done = 0u;
static __device__ unsigned int g_w5b2_sk_done[32];
static __device__ unsigned int g_w5b2_tc_done = 0u;
static __device__ float        g_w5b2_sk_partials[32 * 4 * 64 * 8]; // [32 n_tiles, 4 sk, 64 T, 8 E]

// 1a) T == 1 Fused 1-Launch Turnstile Router (128 CTAs x 256T, L2::evict_first, 1 __syncthreads(), 0 spills!)
template <bool SORT_ACTIVE_EXP, bool PRUNE_EN = false>
__global__ __launch_bounds__(256, 4)
void router_t1_fused_turnstile_kernel(
    const __nv_bfloat16* __restrict__ X,            // [1, H] BF16 (L2-hot!)
    const __nv_bfloat16* __restrict__ W_gate,       // [E, H] BF16 (evict_first streaming!)
    float*               __restrict__ logits,       // [E] FP32
    int32_t*             __restrict__ raw_exp,      // [K] (optional)
    float*               __restrict__ raw_w,        // [K] (optional)
    int32_t*             __restrict__ d_U_active,   // [1]
    int32_t*             __restrict__ active_exp,   // [K]
    int32_t*             __restrict__ tok_offsets,  // [K + 1]
    int32_t*             __restrict__ tok_ids,      // [K]
    float*               __restrict__ tok_weights,  // [K]
    int32_t*             __restrict__ tok_slot_map, // [K]
    int H, int E, int K,
    float prune_topp = 1.0f, float prune_min_rel_w = 0.0f, int prune_min_k = 0
) {
    const int e0   = static_cast<int>(blockIdx.x) * 2;
    const int e1   = e0 + 1;
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    const __nv_bfloat16* wr0 = W_gate + static_cast<size_t>(e0) * H;
    const __nv_bfloat16* wr1 = W_gate + static_cast<size_t>(e1) * H;
    const uint64_t l2_pol    = optc_l2_evict_first_policy();

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (H == 2048) {
        const int i = tid * 8;
        const uint4 xraw  = *reinterpret_cast<const uint4*>(X + i);
        const uint4 w0raw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr0 + i), l2_pol);
        const uint4 w1raw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr1 + i), l2_pol);
        const auto* xv    = reinterpret_cast<const __nv_bfloat162*>(&xraw);
        const auto* w0v   = reinterpret_cast<const __nv_bfloat162*>(&w0raw);
        const auto* w1v   = reinterpret_cast<const __nv_bfloat162*>(&w1raw);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float2 xf  = __bfloat1622float2(xv[u]);
            const float2 w0f = __bfloat1622float2(w0v[u]);
            const float2 w1f = __bfloat1622float2(w1v[u]);
            acc0 = fmaf(xf.x, w0f.x, acc0);
            acc0 = fmaf(xf.y, w0f.y, acc0);
            acc1 = fmaf(xf.x, w1f.x, acc1);
            acc1 = fmaf(xf.y, w1f.y, acc1);
        }
    } else {
        for (int i = tid * 8; i < H; i += 2048) {
            const uint4 xraw  = *reinterpret_cast<const uint4*>(X + i);
            const uint4 w0raw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr0 + i), l2_pol);
            const uint4 w1raw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr1 + i), l2_pol);
            const auto* xv    = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            const auto* w0v   = reinterpret_cast<const __nv_bfloat162*>(&w0raw);
            const auto* w1v   = reinterpret_cast<const __nv_bfloat162*>(&w1raw);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 xf  = __bfloat1622float2(xv[u]);
                const float2 w0f = __bfloat1622float2(w0v[u]);
                const float2 w1f = __bfloat1622float2(w1v[u]);
                acc0 = fmaf(xf.x, w0f.x, acc0);
                acc0 = fmaf(xf.y, w0f.y, acc0);
                acc1 = fmaf(xf.x, w1f.x, acc1);
                acc1 = fmaf(xf.y, w1f.y, acc1);
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
    }

    __shared__ float sh_red[2][8];
    if (lane == 0) {
        sh_red[0][warp] = acc0;
        sh_red[1][warp] = acc1;
    }
    __syncthreads();

    if (warp != 0) return;

    float v0 = (lane < 8) ? sh_red[0][lane] : 0.0f;
    float v1 = (lane < 8) ? sh_red[1][lane] : 0.0f;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        v0 += __shfl_down_sync(0xffffffffu, v0, o);
        v1 += __shfl_down_sync(0xffffffffu, v1, o);
    }

    int is_last = 0;
    if (lane == 0) {
        logits[e0] = v0;
        logits[e1] = v1;
        __threadfence();
        const unsigned int done = atomicAdd(&g_w5b2_t1_done, 1u) + 1u;
        if (done == gridDim.x) {
            atomicExch(&g_w5b2_t1_done, 0u);
            is_last = 1;
        }
    }
    is_last = __shfl_sync(0xffffffffu, is_last, 0);
    if (!is_last) return;

    // Last retiring CTA's warp 0 runs 1-warp softmax + Top-K + CSR straight from L2 (`__ldcg`)!
    float vals[8];
    float mx = -1e30f;
    bool local_nonfinite = false;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int e = lane + r * 32;
        const float lv = (e < E) ? w5b2_ldcg_f32(logits + e) : -1e30f;
        if constexpr (PRUNE_EN) {
            if (e < E && !isfinite(lv)) local_nonfinite = true;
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

    if constexpr (PRUNE_EN) {
        const bool row_nonfinite = (__ballot_sync(0xffffffffu, local_nonfinite) != 0u);
        bool keep = false;
        float cw  = 0.0f;
        optc::tier_c::moe_prune_softmax_topk_warp(
            lane, my_w, w_sum, K, prune_topp, prune_min_rel_w, prune_min_k, row_nonfinite, keep, cw);
        const uint32_t keep_mask = __ballot_sync(0xffffffffu, keep);
        const int k_keep = __popc(keep_mask);
        int rank = 0;
        if constexpr (SORT_ACTIVE_EXP) {
            for (int j = 0; j < K; ++j) {
                const int other_e = __shfl_sync(0xffffffffu, my_e, j);
                if (((keep_mask >> j) & 1u) != 0u && other_e < my_e) ++rank;
            }
        } else {
            rank = __popc(keep_mask & ((1u << lane) - 1u));
        }
        if (lane < K) {
            if (keep) {
                if (raw_exp != nullptr) raw_exp[lane] = my_e;
                if (raw_w   != nullptr) raw_w[lane]   = cw;
                active_exp[rank]   = my_e;
                tok_offsets[rank]  = rank;
                tok_ids[rank]      = 0;
                tok_weights[rank]  = cw;
                tok_slot_map[lane] = rank;
            } else {
                if (raw_exp != nullptr) raw_exp[lane] = -1;
                if (raw_w   != nullptr) raw_w[lane]   = 0.0f;
                tok_slot_map[lane] = -1;
            }
        }
        if (lane == 0) {
            *d_U_active         = k_keep;
            tok_offsets[k_keep] = k_keep;
        }
    } else {
        if constexpr (SORT_ACTIVE_EXP) {
            int rank = 0;
            for (int j = 0; j < K; ++j) {
                const int other_e = __shfl_sync(0xffffffffu, my_e, j);
                if (other_e < my_e) ++rank;
            }
            if (lane < K) {
                const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
                const float cw    = my_w * inv_w;
                if (raw_exp != nullptr) raw_exp[lane] = my_e;
                if (raw_w   != nullptr) raw_w[lane]   = cw;
                active_exp[rank]   = my_e;
                tok_offsets[rank]  = rank;
                tok_ids[rank]      = 0;
                tok_weights[rank]  = cw;
                tok_slot_map[lane] = rank;
            }
        } else {
            if (lane < K) {
                const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
                const float cw    = my_w * inv_w;
                if (raw_exp != nullptr) raw_exp[lane] = my_e;
                if (raw_w   != nullptr) raw_w[lane]   = cw;
                active_exp[lane]   = my_e;
                tok_offsets[lane]  = lane;
                tok_ids[lane]      = 0;
                tok_weights[lane]  = cw;
                tok_slot_map[lane] = lane;
            }
        }
        if (lane == 0) {
            *d_U_active    = K;
            tok_offsets[K] = K;
        }
    }
}

// Wave U1 (WT-U1): Blackwell `sm_120a` `LDG.256` + `atom.acq_rel.gpu` Turnstile + 8-Warp Bitonic32+Merge Top-K Router
//   - Bit-exact (`diff_bits == 0`) vs `router_t1_fused_turnstile_kernel` for `H == 2048, E <= 256 (even), K <= 8`
//   - 128 CTAs x 256T (1 wave on RTX 5090), 32 regs, 0B spills, 100% CUDA-Graph safe
//   - Gated by `OPTC_ROUTER_T1_U1` (default ON)
inline bool optc_router_t1_u1() {
    static const bool enabled = []() {
        const char* v = std::getenv("OPTC_ROUTER_T1_U1");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

static __device__ unsigned int g_u1_rtr_t1_done = 0u;

struct u1_rtr_u32x8 { uint32_t x0, x1, x2, x3, x4, x5, x6, x7; };

__device__ __forceinline__ u1_rtr_u32x8 u1_rtr_ldg256_evict(const void* ptr) {
    u1_rtr_u32x8 r{};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    r.x0 = static_cast<uint32_t>(q0); r.x1 = static_cast<uint32_t>(q0 >> 32);
    r.x2 = static_cast<uint32_t>(q1); r.x3 = static_cast<uint32_t>(q1 >> 32);
    r.x4 = static_cast<uint32_t>(q2); r.x5 = static_cast<uint32_t>(q2 >> 32);
    r.x6 = static_cast<uint32_t>(q3); r.x7 = static_cast<uint32_t>(q3 >> 32);
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p), b = __ldg(p + 1);
    r.x0 = a.x; r.x1 = a.y; r.x2 = a.z; r.x3 = a.w;
    r.x4 = b.x; r.x5 = b.y; r.x6 = b.z; r.x7 = b.w;
#endif
    return r;
}

__device__ __forceinline__ u1_rtr_u32x8 u1_rtr_ldg256_hot(const void* ptr) {
    u1_rtr_u32x8 r{};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile("ld.global.nc.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    r.x0 = static_cast<uint32_t>(q0); r.x1 = static_cast<uint32_t>(q0 >> 32);
    r.x2 = static_cast<uint32_t>(q1); r.x3 = static_cast<uint32_t>(q1 >> 32);
    r.x4 = static_cast<uint32_t>(q2); r.x5 = static_cast<uint32_t>(q2 >> 32);
    r.x6 = static_cast<uint32_t>(q3); r.x7 = static_cast<uint32_t>(q3 >> 32);
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p), b = __ldg(p + 1);
    r.x0 = a.x; r.x1 = a.y; r.x2 = a.z; r.x3 = a.w;
    r.x4 = b.x; r.x5 = b.y; r.x6 = b.z; r.x7 = b.w;
#endif
    return r;
}

__device__ __forceinline__ void u1_rtr_warp_bitonic_desc32(uint64_t& key, int lane) {
    #pragma unroll
    for (int sz = 2; sz <= 32; sz <<= 1) {
        const bool desc = ((lane & sz) == 0);
        #pragma unroll
        for (int j = sz >> 1; j > 0; j >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xffffffffu, key, j);
            const bool is_lo = ((lane & j) == 0);
            key = (is_lo == desc) ? ((key >= other) ? key : other) : ((key <= other) ? key : other);
        }
    }
}

__device__ __forceinline__ void u1_rtr_warp_merge_4runs8_desc32(uint64_t& key, int lane) {
    const int rev8 = (lane & ~7) | (7 - (lane & 7));
    const uint64_t k_rev = __shfl_sync(0xffffffffu, key, rev8);
    if ((lane & 8) != 0) key = k_rev;
    #pragma unroll
    for (int j = 8; j > 0; j >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffffu, key, j);
        const bool is_lo = ((lane & j) == 0);
        const bool desc  = ((lane & 16) == 0);
        key = (is_lo == desc) ? ((key >= other) ? key : other) : ((key <= other) ? key : other);
    }
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffffu, key, j);
        const bool is_lo = ((lane & j) == 0);
        key = is_lo ? ((key >= other) ? key : other) : ((key <= other) ? key : other);
    }
}

template <bool SORT_ACTIVE_EXP>
__global__ __launch_bounds__(256, 4)
void router_t1_fused_turnstile_u1_kernel(
    const __nv_bfloat16* __restrict__ X,            // [1, H] BF16 (H == 2048)
    const __nv_bfloat16* __restrict__ W_gate,       // [E, H] BF16 (E <= 256, even)
    float*               __restrict__ logits,       // [E] FP32
    int32_t*             __restrict__ raw_exp,      // [K] (optional)
    float*               __restrict__ raw_w,        // [K] (optional)
    int32_t*             __restrict__ d_U_active,   // [1]
    int32_t*             __restrict__ active_exp,   // [K]
    int32_t*             __restrict__ tok_offsets,  // [K + 1]
    int32_t*             __restrict__ tok_ids,      // [K]
    float*               __restrict__ tok_weights,  // [K]
    int32_t*             __restrict__ tok_slot_map, // [K]
    int H, int E, int K
) {
    const int tid       = threadIdx.x; // 0..255
    const int row_local = tid >> 7;    // 0 (warps 0..3) or 1 (warps 4..7)
    const int ltid      = tid & 127;   // 0..127 -> 128 x 16 = 2048 cols via LDG.256
    const int hw        = ltid >> 4;   // 0..7
    const int hl        = ltid & 15;   // 0..15
    const int warp      = tid >> 5;    // 0..7
    const int lane      = tid & 31;    // 0..31
    const int e         = static_cast<int>(blockIdx.x) * 2 + row_local;
    const int col       = ltid * 16;

    const u1_rtr_u32x8 wr   = u1_rtr_ldg256_evict(W_gate + static_cast<size_t>(e) * H + col);
    const u1_rtr_u32x8 x256 = u1_rtr_ldg256_hot(X + col);
    const uint32_t wu[8] = {wr.x0, wr.x1, wr.x2, wr.x3, wr.x4, wr.x5, wr.x6, wr.x7};
    const uint32_t xu[8] = {x256.x0, x256.x1, x256.x2, x256.x3, x256.x4, x256.x5, x256.x6, x256.x7};

    // Split even/odd 8-element accumulators preserve the exact binary reduction tree of 32-lane uint4!
    float ae = 0.0f, ao = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu[u]));
        const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[u]));
        ae = fmaf(xf.x, wf.x, ae);
        ae = fmaf(xf.y, wf.y, ae);
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu[4 + u]));
        const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[4 + u]));
        ao = fmaf(xf.x, wf.x, ao);
        ao = fmaf(xf.y, wf.y, ao);
    }
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        ae += __shfl_down_sync(0xffffffffu, ae, o, 16);
        ao += __shfl_down_sync(0xffffffffu, ao, o, 16);
    }

    __shared__ float    sh_red[2][8];
    __shared__ int      sh_is_last;
    __shared__ float    sh_w[8];
    __shared__ float    sh_p[8][32];
    __shared__ uint64_t sh_k64[64];

    if (hl == 0) sh_red[row_local][hw] = ae + ao;
    __syncthreads();

    if (warp == 0) {
        const int rr = lane >> 3;
        const int c8 = lane & 7;
        float v = (rr < 2) ? sh_red[rr][c8] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o, 8);
        const float v1 = __shfl_sync(0xffffffffu, v, 8);
        if (lane == 0) {
            float* dst = logits + static_cast<int>(blockIdx.x) * 2;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            // Single-thread program order: both logit stores strictly precede `atom.acq_rel.gpu`!
            asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};\n" :: "l"(dst), "f"(v), "f"(v1) : "memory");
            unsigned int prev;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                         : "=r"(prev) : "l"(&g_u1_rtr_t1_done) : "memory");
            const int last = (prev + 1u == gridDim.x) ? 1 : 0;
            if (last) asm volatile("st.global.cg.u32 [%0], 0;\n" :: "l"(&g_u1_rtr_t1_done) : "memory");
#else
            dst[0] = v;
            dst[1] = v1;
            __threadfence();
            unsigned int prev = atomicAdd(&g_u1_rtr_t1_done, 1u);
            const int last = (prev + 1u == gridDim.x) ? 1 : 0;
            if (last) atomicExch(&g_u1_rtr_t1_done, 0u);
#endif
            sh_is_last = last;
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    // 8-warp parallel epilogue: 1 thread per expert (tid = 0..255)
    float lv = (tid < E) ? w5b2_ldcg_f32(logits + tid) : -1e30f;
    lv = isfinite(lv) ? lv : -1e30f;

    float mx = lv;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) sh_w[warp] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(fmaxf(sh_w[0], sh_w[1]), fmaxf(sh_w[2], sh_w[3])),
               fmaxf(fmaxf(sh_w[4], sh_w[5]), fmaxf(sh_w[6], sh_w[7])));

    const float p = (tid < E) ? __expf(lv - mx) : 0.0f;
    sh_p[warp][lane] = p;

    const uint32_t bp = (tid < E) ? (0x80000000u | __float_as_uint(p)) : 0u;
    uint64_t key = (static_cast<uint64_t>(bp) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(tid));
    u1_rtr_warp_bitonic_desc32(key, lane);
    if (lane < 8) sh_k64[warp * 8 + lane] = key;
    __syncthreads();

    float inv_s = 1.0f;
    if (warp < 2) {
        uint64_t k2 = sh_k64[warp * 32 + lane];
        u1_rtr_warp_merge_4runs8_desc32(k2, lane);
        if (lane < 8) sh_k64[warp * 8 + lane] = k2;
        if (warp == 0) {
            // Exact summation order matching baseline `for (r=0..7) sum += p[lane + r*32]` + shfl_xor!
            float s = sh_p[0][lane] + sh_p[1][lane] + sh_p[2][lane] + sh_p[3][lane]
                    + sh_p[4][lane] + sh_p[5][lane] + sh_p[6][lane] + sh_p[7][lane];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            inv_s = 1.0f / fmaxf(s, 1e-12f);
        }
    }
    __syncthreads();
    if (warp != 0) return;

    // Final 16-element bitonic merge scaled by `inv_s` (matches baseline tie-breaking after `vals[r] *= inv_s`!)
    uint64_t k16 = 0ULL;
    if (lane < 16) {
        const int idx = (lane < 8) ? lane : (8 + (7 - (lane - 8)));
        const uint64_t raw = sh_k64[idx];
        const uint32_t raw_hi = static_cast<uint32_t>(raw >> 32);
        const float pv = (raw_hi != 0u) ? (__uint_as_float(raw_hi & 0x7fffffffu) * inv_s) : 0.0f;
        const uint32_t b_sc = (raw_hi != 0u) ? (0x80000000u | __float_as_uint(pv)) : 0u;
        k16 = (static_cast<uint64_t>(b_sc) << 32) | (raw & 0xffffffffu);
    }
    #pragma unroll
    for (int j = 8; j > 0; j >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffffu, k16, j);
        const bool is_lo = ((lane & j) == 0);
        k16 = is_lo ? ((k16 >= other) ? k16 : other) : ((k16 <= other) ? k16 : other);
    }

    int my_e = static_cast<int>(~static_cast<uint32_t>(k16 & 0xffffffffu));
    if (my_e >= E) my_e = 0;
    const float my_w = __uint_as_float(static_cast<uint32_t>(k16 >> 32) & 0x7fffffffu);

    float w_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float wk = __shfl_sync(0xffffffffu, my_w, k);
        if (k < K) w_sum += wk;
    }

    if constexpr (SORT_ACTIVE_EXP) {
        int rank = 0;
        for (int j = 0; j < K; ++j) {
            const int other_e = __shfl_sync(0xffffffffu, my_e, j);
            if (other_e < my_e) ++rank;
        }
        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const float cw    = my_w * inv_w;
            if (raw_exp != nullptr) raw_exp[lane] = my_e;
            if (raw_w   != nullptr) raw_w[lane]   = cw;
            active_exp[rank]   = my_e;
            tok_offsets[rank]  = rank;
            tok_ids[rank]      = 0;
            tok_weights[rank]  = cw;
            tok_slot_map[lane] = rank;
        }
    } else {
        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const float cw    = my_w * inv_w;
            if (raw_exp != nullptr) raw_exp[lane] = my_e;
            if (raw_w   != nullptr) raw_w[lane]   = cw;
            active_exp[lane]   = my_e;
            tok_offsets[lane]  = lane;
            tok_ids[lane]      = 0;
            tok_weights[lane]  = cw;
            tok_slot_map[lane] = lane;
        }
    }
    if (lane == 0) {
        *d_U_active    = K;
        tok_offsets[K] = K;
    }
}

// PR #64 Lever Q-3 (`OPTC_QWEN4_MOE_ROUTER_OPT`, default ON = 1):
//   Widens T=1 router from 128 CTAs (2 exp/CTA, 75% of 170 SMs) to 256 CTAs (1 exp/CTA x 128T,
//   100% SM saturation across 170 SMs) with 1-shot `LDG.256` `L2::evict_first`, exact split
//   even/odd binary reduction tree, self-resetting `atom.acq_rel.gpu` turnstile, and bit-exact
//   8-run bitonic Top-K (strict TVD=0, 0B spills).
inline bool optc_qwen4_moe_router_opt() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_QWEN4_MOE_ROUTER_OPT");
        if (!v || !*v) return false; // Default OFF per RTX 5090 ablation (-0.14% plain / -6.04% DMTP)
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

static __device__ unsigned int g_q4_rtr_t1_done = 0u;

template <bool SORT_ACTIVE_EXP>
__global__ __launch_bounds__(128, 6)
void router_t1_fused_turnstile_qwen4_256cta_kernel(
    const __nv_bfloat16* __restrict__ X,            // [1, H] BF16 (H == 2048)
    const __nv_bfloat16* __restrict__ W_gate,       // [E, H] BF16 (E <= 256)
    float*               __restrict__ logits,       // [E] FP32
    int32_t*             __restrict__ raw_exp,      // [K] (optional)
    float*               __restrict__ raw_w,        // [K] (optional)
    int32_t*             __restrict__ d_U_active,   // [1]
    int32_t*             __restrict__ active_exp,   // [K]
    int32_t*             __restrict__ tok_offsets,  // [K + 1]
    int32_t*             __restrict__ tok_ids,      // [K]
    float*               __restrict__ tok_weights,  // [K]
    int32_t*             __restrict__ tok_slot_map, // [K]
    int H, int E, int K
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..127 -> 128 x 16 = 2048 cols via LDG.256
    const int hw   = tid >> 4;                      // 0..7
    const int hl   = tid & 15;                      // 0..15
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int e    = static_cast<int>(blockIdx.x);
    if (e >= E) return;

    const int col = tid * 16;
    const u1_rtr_u32x8 wr   = u1_rtr_ldg256_evict(W_gate + static_cast<size_t>(e) * H + col);
    const u1_rtr_u32x8 x256 = u1_rtr_ldg256_hot(X + col);
    const uint32_t wu[8] = {wr.x0, wr.x1, wr.x2, wr.x3, wr.x4, wr.x5, wr.x6, wr.x7};
    const uint32_t xu[8] = {x256.x0, x256.x1, x256.x2, x256.x3, x256.x4, x256.x5, x256.x6, x256.x7};

    // Exact split even/odd binary reduction tree matching `router_t1_fused_turnstile_u1_kernel`!
    float ae = 0.0f, ao = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu[u]));
        const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[u]));
        ae = fmaf(xf.x, wf.x, ae);
        ae = fmaf(xf.y, wf.y, ae);
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu[4 + u]));
        const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[4 + u]));
        ao = fmaf(xf.x, wf.x, ao);
        ao = fmaf(xf.y, wf.y, ao);
    }
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        ae += __shfl_down_sync(0xffffffffu, ae, o, 16);
        ao += __shfl_down_sync(0xffffffffu, ao, o, 16);
    }

    __shared__ float    sh_red[8];
    __shared__ int      sh_is_last;
    __shared__ float    sh_w[4];
    __shared__ float    sh_p[8][32];
    __shared__ uint64_t sh_k64[64];

    if (hl == 0) sh_red[hw] = ae + ao;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o, 8);
        if (lane == 0) {
            float* dst = logits + e;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(dst), "f"(v) : "memory");
            unsigned int prev;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                         : "=r"(prev) : "l"(&g_q4_rtr_t1_done) : "memory");
            const int last = (prev + 1u == static_cast<unsigned int>(E)) ? 1 : 0;
            if (last) asm volatile("st.global.cg.u32 [%0], 0;\n" :: "l"(&g_q4_rtr_t1_done) : "memory");
#else
            *dst = v;
            __threadfence();
            unsigned int prev = atomicAdd(&g_q4_rtr_t1_done, 1u);
            const int last = (prev + 1u == static_cast<unsigned int>(E)) ? 1 : 0;
            if (last) atomicExch(&g_q4_rtr_t1_done, 0u);
#endif
            sh_is_last = last;
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    // 4-warp (128T) exact parallel epilogue covering all E <= 256 experts (2 experts/thread)
    const int e0 = tid;
    const int e1 = tid + 128;
    float lv0 = (e0 < E) ? w5b2_ldcg_f32(logits + e0) : -1e30f;
    float lv1 = (e1 < E) ? w5b2_ldcg_f32(logits + e1) : -1e30f;
    lv0 = isfinite(lv0) ? lv0 : -1e30f;
    lv1 = isfinite(lv1) ? lv1 : -1e30f;

    float mx = fmaxf(lv0, lv1);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) sh_w[warp] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(sh_w[0], sh_w[1]), fmaxf(sh_w[2], sh_w[3]));

    const float p0 = (e0 < E) ? __expf(lv0 - mx) : 0.0f;
    const float p1 = (e1 < E) ? __expf(lv1 - mx) : 0.0f;
    sh_p[warp][lane]     = p0;
    sh_p[warp + 4][lane] = p1;

    const uint32_t bp0 = (e0 < E) ? (0x80000000u | __float_as_uint(p0)) : 0u;
    const uint32_t bp1 = (e1 < E) ? (0x80000000u | __float_as_uint(p1)) : 0u;
    uint64_t k0 = (static_cast<uint64_t>(bp0) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(e0));
    uint64_t k1 = (static_cast<uint64_t>(bp1) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(e1));
    u1_rtr_warp_bitonic_desc32(k0, lane);
    u1_rtr_warp_bitonic_desc32(k1, lane);
    if (lane < 8) {
        sh_k64[warp * 8 + lane]        = k0;
        sh_k64[(warp + 4) * 8 + lane]  = k1;
    }
    __syncthreads();

    float inv_s = 1.0f;
    if (warp < 2) {
        uint64_t k2 = sh_k64[warp * 32 + lane];
        u1_rtr_warp_merge_4runs8_desc32(k2, lane);
        if (lane < 8) sh_k64[warp * 8 + lane] = k2;
        if (warp == 0) {
            float s = sh_p[0][lane] + sh_p[1][lane] + sh_p[2][lane] + sh_p[3][lane]
                    + sh_p[4][lane] + sh_p[5][lane] + sh_p[6][lane] + sh_p[7][lane];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            inv_s = 1.0f / fmaxf(s, 1e-12f);
        }
    }
    __syncthreads();
    if (warp != 0) return;

    uint64_t k16 = 0ULL;
    if (lane < 16) {
        const int idx = (lane < 8) ? lane : (8 + (7 - (lane - 8)));
        const uint64_t raw = sh_k64[idx];
        const uint32_t raw_hi = static_cast<uint32_t>(raw >> 32);
        const float pv = (raw_hi != 0u) ? (__uint_as_float(raw_hi & 0x7fffffffu) * inv_s) : 0.0f;
        const uint32_t b_sc = (raw_hi != 0u) ? (0x80000000u | __float_as_uint(pv)) : 0u;
        k16 = (static_cast<uint64_t>(b_sc) << 32) | (raw & 0xffffffffu);
    }
    #pragma unroll
    for (int j = 8; j > 0; j >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffffu, k16, j);
        const bool is_lo = ((lane & j) == 0);
        k16 = is_lo ? ((k16 >= other) ? k16 : other) : ((k16 <= other) ? k16 : other);
    }

    int my_e = static_cast<int>(~static_cast<uint32_t>(k16 & 0xffffffffu));
    if (my_e >= E) my_e = 0;
    const float my_w = __uint_as_float(static_cast<uint32_t>(k16 >> 32) & 0x7fffffffu);

    float w_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float wk = __shfl_sync(0xffffffffu, my_w, k);
        if (k < K) w_sum += wk;
    }

    if constexpr (SORT_ACTIVE_EXP) {
        int rank = 0;
        for (int j = 0; j < K; ++j) {
            const int other_e = __shfl_sync(0xffffffffu, my_e, j);
            if (other_e < my_e) ++rank;
        }
        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const float cw    = my_w * inv_w;
            if (raw_exp != nullptr) raw_exp[lane] = my_e;
            if (raw_w   != nullptr) raw_w[lane]   = cw;
            active_exp[rank]   = my_e;
            tok_offsets[rank]  = rank;
            tok_ids[rank]      = 0;
            tok_weights[rank]  = cw;
            tok_slot_map[lane] = rank;
        }
    } else {
        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const float cw    = my_w * inv_w;
            if (raw_exp != nullptr) raw_exp[lane] = my_e;
            if (raw_w   != nullptr) raw_w[lane]   = cw;
            active_exp[lane]   = my_e;
            tok_offsets[lane]  = lane;
            tok_ids[lane]      = 0;
            tok_weights[lane]  = cw;
            tok_slot_map[lane] = lane;
        }
    }
    if (lane == 0) {
        *d_U_active    = K;
        tok_offsets[K] = K;
    }
}

// ============================================================================
// Wave V2 (WT-V2): T=2..16 Fused 1-Launch `LDG.256` + `atom.acq_rel.gpu`
//   Turnstile + Warp-Parallel Top-K + O(1) `sh_tok_mask` CSR Router
//   - Gated by `OPTC_ROUTER_T16_V2` (default ON)
//   - 128 CTAs x 256T (1 wave on 170 SMs, SK=1 -> 16 KiB logits vs 128 KiB!),
//     ZERO `cp.async`, ZERO W/X SMEM, 0B register spills, 100% CUDA-Graph safe!
// ============================================================================
inline bool& optc_csr_router_t16_v2_state() noexcept {
    static bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_ROUTER_T16_V2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline bool optc_csr_router_t16_v2_enabled() noexcept {
    return optc_csr_router_t16_v2_state();
}

inline void optc_set_csr_router_t16_v2_enabled(bool en) noexcept {
    optc_csr_router_t16_v2_state() = en;
}

static __device__ unsigned int g_v2_csr_rtr_t16_done = 0u;

__device__ __forceinline__ float4 v2_csr_ld_cg_f4(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t v2_csr_redux_max_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(r) : "r"(v));
    return r;
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t ov = __shfl_xor_sync(0xffffffffu, v, o);
        if (ov > v) v = ov;
    }
    return v;
#endif
}

__device__ __forceinline__ uint32_t v2_csr_redux_min_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;\n" : "=r"(r) : "r"(v));
    return r;
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t ov = __shfl_xor_sync(0xffffffffu, v, o);
        if (ov < v) v = ov;
    }
    return v;
#endif
}

__device__ __forceinline__ uint4 v2_csr_ldg_stream_na_u4(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint4 v2_csr_ld_ca_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ void v2_csr_mma_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__global__ __launch_bounds__(256, 4)
void router_t8_fused_tc_sk4_ldg256_v2_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_gate,
    float*               __restrict__ logits,
    int32_t*             __restrict__ raw_exp,
    float*               __restrict__ raw_w,
    int32_t*             __restrict__ d_U_active,
    int32_t*             __restrict__ active_exp,
    int32_t*             __restrict__ tok_offsets,
    int32_t*             __restrict__ tok_ids,
    float*               __restrict__ tok_weights,
    int32_t*             __restrict__ tok_slot_map,
    int T, int H, int E, int K
) {
    const int e_tile = static_cast<int>(blockIdx.x);
    const int sk     = static_cast<int>(blockIdx.y);
    const int e_base = e_tile * 16;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    const int k_col = sk * 512 + warp * 64 + tl * 16;
    const u1_rtr_u32x8 w0c = u1_rtr_ldg256_evict(W_gate + static_cast<size_t>(e_base + g) * 2048 + k_col);
    const u1_rtr_u32x8 w1c = u1_rtr_ldg256_evict(W_gate + static_cast<size_t>(e_base + g + 8) * 2048 + k_col);
    u1_rtr_u32x8 x0c{};
    if (g < T) x0c = u1_rtr_ldg256_hot(X + static_cast<size_t>(g) * 2048 + k_col);

    const uint32_t w0[8] = {w0c.x0, w0c.x1, w0c.x2, w0c.x3, w0c.x4, w0c.x5, w0c.x6, w0c.x7};
    const uint32_t w1[8] = {w1c.x0, w1c.x1, w1c.x2, w1c.x3, w1c.x4, w1c.x5, w1c.x6, w1c.x7};
    const uint32_t x0[8] = {x0c.x0, x0c.x1, x0c.x2, x0c.x3, x0c.x4, x0c.x5, x0c.x6, x0c.x7};

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v2_csr_mma_bf16(d0, w0[2 * j], w1[2 * j], w0[2 * j + 1], w1[2 * j + 1], x0[2 * j], x0[2 * j + 1]);
    }

    union alignas(16) ShV2CsrT8 {
        float sm[8][16][9];
        struct {
            uint32_t tok_mask[256];
            int32_t  raw_e[64];
            float    raw_w[64];
            int32_t  cur[256];
            int32_t  warp_u[8];
            int32_t  warp_s[8];
        } csr;
    };
    __shared__ alignas(16) ShV2CsrT8 sh;
    __shared__ int sh_is_last;

    sh.sm[warp][g][tl * 2 + 0]     = d0[0];
    sh.sm[warp][g][tl * 2 + 1]     = d0[1];
    sh.sm[warp][g + 8][tl * 2 + 0] = d0[2];
    sh.sm[warp][g + 8][tl * 2 + 1] = d0[3];
    __syncthreads();

    if (tid < T * 16) {
        const int tok = tid >> 4, er = tid & 15;
        const float sum = ((sh.sm[0][er][tok] + sh.sm[1][er][tok]) + (sh.sm[2][er][tok] + sh.sm[3][er][tok]))
                        + ((sh.sm[4][er][tok] + sh.sm[5][er][tok]) + (sh.sm[6][er][tok] + sh.sm[7][er][tok]));
        float* dst = g_w5b2_sk_partials + (static_cast<size_t>(tok) * 256 + (e_base + er)) * 4 + sk;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(dst), "f"(sum) : "memory");
#else
        *dst = sum;
#endif
    }
    __syncthreads();

    if (tid == 0) {
        const unsigned int total_ctas = gridDim.x * gridDim.y;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        unsigned int prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                     : "=r"(prev) : "l"(&g_v2_csr_rtr_t16_done) : "memory");
        const int last = (prev + 1u == total_ctas) ? 1 : 0;
        if (last) asm volatile("st.global.cg.u32 [%0], 0;\n" :: "l"(&g_v2_csr_rtr_t16_done) : "memory");
#else
        __threadfence();
        const unsigned int prev = atomicAdd(&g_v2_csr_rtr_t16_done, 1u);
        const int last = (prev + 1u == total_ctas) ? 1 : 0;
        if (last) atomicExch(&g_v2_csr_rtr_t16_done, 0u);
#endif
        sh_is_last = last;
    }
    __syncthreads();
    if (!sh_is_last) return;

    sh.csr.tok_mask[tid] = 0u;
    __syncthreads();

    if (warp < T) {
        const int t = warp;
        const float* pbase = g_w5b2_sk_partials + static_cast<size_t>(t) * 256 * 4;
        float vals[8];
        float mx = -1e30f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ee = lane + r * 32;
            float lv = -1e30f;
            if (ee < E) {
                const float4 v = v2_csr_ld_cg_f4(pbase + ee * 4);
                lv = (v.x + v.y) + (v.z + v.w);
                if (logits != nullptr) logits[static_cast<size_t>(t) * E + ee] = lv;
            }
            vals[r] = isfinite(lv) ? lv : -1e30f;
            mx = fmaxf(mx, vals[r]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ee = lane + r * 32;
            const float p = (ee < E) ? __expf(vals[r] - mx) : 0.0f;
            vals[r] = p;
            sum += p;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv_s = 1.0f / fmaxf(sum, 1e-12f);

        uint32_t keys[8];
        uint32_t lb_key = 0u, lbe = 1000000u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ee = lane + r * 32;
            const uint32_t key = (ee < E) ? (__float_as_uint(vals[r] * inv_s) + 1u) : 0u;
            keys[r] = key;
            if (key > lb_key) { lb_key = key; lbe = static_cast<uint32_t>(ee); }
        }

        int my_e = 0; float my_w = 0.0f, w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const uint32_t best_key = v2_csr_redux_max_u32(lb_key);
            const uint32_t cand_e   = (lb_key == best_key) ? lbe : 1000000u;
            int be = static_cast<int>(v2_csr_redux_min_u32(cand_e));
            const float bv = (best_key != 0u) ? __uint_as_float(best_key - 1u) : 0.0f;
            if (be < 0 || be >= E) be = 0;
            if (lane == k) { my_e = be; my_w = bv; }
            w_sum += bv;
            if (k + 1 < K && lane == (be & 31)) {
                const int win_r = be >> 5;
                lb_key = 0u; lbe = 1000000u;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r == win_r) keys[r] = 0u;
                    if (keys[r] > lb_key) { lb_key = keys[r]; lbe = static_cast<uint32_t>(lane + r * 32); }
                }
            }
        }
        if (lane < K) {
            if (my_e < 0 || my_e >= E) my_e = 0;
            const float cw = my_w / fmaxf(w_sum, 1e-9f);
            const int idx = t * K + lane;
            sh.csr.raw_e[idx] = my_e;
            sh.csr.raw_w[idx] = cw;
            if (raw_exp != nullptr) raw_exp[idx] = my_e;
            if (raw_w   != nullptr) raw_w[idx]   = cw;
            atomicOr(&sh.csr.tok_mask[my_e], 1u << t);
        }
    }
    __syncthreads();

    const int32_t cnt = (tid < E) ? __popc(sh.csr.tok_mask[tid]) : 0;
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
    if (lane == 31) { sh.csr.warp_u[warp] = warp_u_cnt; sh.csr.warp_s[warp] = scan_c; }
    __syncthreads();

    if (warp == 0) {
        const int32_t wu = (lane < 8) ? sh.csr.warp_u[lane] : 0;
        const int32_t ws = (lane < 8) ? sh.csr.warp_s[lane] : 0;
        int32_t wu_s = wu, ws_s = ws;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int32_t up_u = __shfl_up_sync(0xffffffffu, wu_s, o);
            const int32_t up_s = __shfl_up_sync(0xffffffffu, ws_s, o);
            if (lane >= o) { wu_s += up_u; ws_s += up_s; }
        }
        if (lane < 8) { sh.csr.warp_u[lane] = wu_s - wu; sh.csr.warp_s[lane] = ws_s - ws; }
        if (lane == 7) { *d_U_active = wu_s; tok_offsets[wu_s] = ws_s; }
    }
    __syncthreads();

    if (cnt > 0) {
        const int32_t u_idx = sh.csr.warp_u[warp] + lane_u_off;
        const int32_t s_off = sh.csr.warp_s[warp] + lane_s_off;
        active_exp[u_idx]  = tid;
        tok_offsets[u_idx] = s_off;
        sh.csr.cur[tid]    = s_off;
    }
    __syncthreads();

    const int TK = T * K;
    if (tid < TK) {
        const int my_e = sh.csr.raw_e[tid];
        const int my_t = tid / K;
        const int rank = __popc(sh.csr.tok_mask[my_e] & ((1u << my_t) - 1u));
        const int dst  = sh.csr.cur[my_e] + rank;
        tok_ids[dst]      = my_t;
        tok_weights[dst]  = sh.csr.raw_w[tid];
        tok_slot_map[tid] = dst;
    }
}

template <int MAX_T>
__global__ __launch_bounds__(512, 2)
void router_t16_fused_tc_sk4_v2_kernel(
    const __nv_bfloat16* __restrict__ X,            // [T, 2048] BF16
    const __nv_bfloat16* __restrict__ W_gate,       // [E, 2048] BF16 (E <= 256, E%16==0)
    float*               __restrict__ logits,       // [T, E] FP32 (optional)
    int32_t*             __restrict__ raw_exp,      // [T * K] (optional)
    float*               __restrict__ raw_w,        // [T * K] (optional)
    int32_t*             __restrict__ d_U_active,   // [1]
    int32_t*             __restrict__ active_exp,   // [U]
    int32_t*             __restrict__ tok_offsets,  // [U + 1]
    int32_t*             __restrict__ tok_ids,      // [T * K]
    float*               __restrict__ tok_weights,  // [T * K]
    int32_t*             __restrict__ tok_slot_map, // [T * K]
    int T, int H, int E, int K
) {
    static_assert(MAX_T == 8 || MAX_T == 16, "MAX_T must be 8 or 16");
    const int e_tile = static_cast<int>(blockIdx.x); // 0..(E/16 - 1)
    const int sk     = static_cast<int>(blockIdx.y); // 0..3
    const int e_base = e_tile * 16;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511 (16 warps)
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tl   = lane & 3;                      // 0..3

    const int k_col = sk * 512 + warp * 32 + tl * 8;
    const uint64_t wpol = optc_l2_evict_first_policy();

    const uint4 w0 = v2_csr_ldg_stream_na_u4(W_gate + static_cast<size_t>(e_base + g) * 2048 + k_col, wpol);
    const uint4 w1 = v2_csr_ldg_stream_na_u4(W_gate + static_cast<size_t>(e_base + g + 8) * 2048 + k_col, wpol);
    const uint4 x0 = (g < T) ? v2_csr_ld_ca_u4(X + static_cast<size_t>(g) * 2048 + k_col)
                             : make_uint4(0u, 0u, 0u, 0u);

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    v2_csr_mma_bf16(d0, w0.x, w1.x, w0.y, w1.y, x0.x, x0.y);
    v2_csr_mma_bf16(d0, w0.z, w1.z, w0.w, w1.w, x0.z, x0.w);

    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (MAX_T == 16) {
        const uint4 x1 = (g + 8 < T) ? v2_csr_ld_ca_u4(X + static_cast<size_t>(g + 8) * 2048 + k_col)
                                     : make_uint4(0u, 0u, 0u, 0u);
        v2_csr_mma_bf16(d1, w0.x, w1.x, w0.y, w1.y, x1.x, x1.y);
        v2_csr_mma_bf16(d1, w0.z, w1.z, w0.w, w1.w, x1.z, x1.w);
    }

    union alignas(16) ShV2CsrTc {
        float sm[16][16][MAX_T + 1];
        struct {
            uint32_t tok_mask[256];
            int32_t  raw_e[128];
            float    raw_w[128];
            int32_t  cur[256];
            int32_t  warp_u[8];
            int32_t  warp_s[8];
        } csr;
    };
    __shared__ alignas(16) ShV2CsrTc sh;
    __shared__ int sh_is_last;

    sh.sm[warp][g][tl * 2 + 0]     = d0[0];
    sh.sm[warp][g][tl * 2 + 1]     = d0[1];
    sh.sm[warp][g + 8][tl * 2 + 0] = d0[2];
    sh.sm[warp][g + 8][tl * 2 + 1] = d0[3];
    if constexpr (MAX_T == 16) {
        sh.sm[warp][g][8 + tl * 2 + 0]     = d1[0];
        sh.sm[warp][g][8 + tl * 2 + 1]     = d1[1];
        sh.sm[warp][g + 8][8 + tl * 2 + 0] = d1[2];
        sh.sm[warp][g + 8][8 + tl * 2 + 1] = d1[3];
    }
    __syncthreads();

    if (tid < T * 16) {
        const int tok = tid >> 4;
        const int er  = tid & 15;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) sum += sh.sm[w][er][tok];
        float* dst_p = g_w5b2_sk_partials + (static_cast<size_t>(tok) * 256 + (e_base + er)) * 4 + sk;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(dst_p), "f"(sum) : "memory");
#else
        *dst_p = sum;
#endif
    }
    __syncthreads();

    if (tid == 0) {
        const unsigned int total_ctas = gridDim.x * gridDim.y;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        unsigned int prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                     : "=r"(prev) : "l"(&g_v2_csr_rtr_t16_done) : "memory");
        const int last = (prev + 1u == total_ctas) ? 1 : 0;
        if (last) asm volatile("st.global.cg.u32 [%0], 0;\n" :: "l"(&g_v2_csr_rtr_t16_done) : "memory");
#else
        __threadfence();
        const unsigned int prev = atomicAdd(&g_v2_csr_rtr_t16_done, 1u);
        const int last = (prev + 1u == total_ctas) ? 1 : 0;
        if (last) atomicExch(&g_v2_csr_rtr_t16_done, 0u);
#endif
        sh_is_last = last;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Phase 2: ALL 16 warps in parallel (1 pass for T<=16, SK=4 -> 0 shuffles!)
    if (tid < 256) sh.csr.tok_mask[tid] = 0u;
    __syncthreads();

    if (warp < T) {
        const int t = warp;
        const float* pbase = g_w5b2_sk_partials + static_cast<size_t>(t) * 256 * 4;
        float vals[8];
        float mx = -1e30f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ee = lane + r * 32;
            float lv = -1e30f;
            if (ee < E) {
                const float4 v = v2_csr_ld_cg_f4(pbase + ee * 4);
                lv = (v.x + v.y) + (v.z + v.w);
                if (logits != nullptr) logits[static_cast<size_t>(t) * E + ee] = lv;
            }
            vals[r] = isfinite(lv) ? lv : -1e30f;
            mx = fmaxf(mx, vals[r]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ee = lane + r * 32;
            const float p = (ee < E) ? __expf(vals[r] - mx) : 0.0f;
            vals[r] = p;
            sum += p;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv_s = 1.0f / fmaxf(sum, 1e-12f);

        uint32_t keys[8];
        uint32_t lb_key = 0u, lbe = 1000000u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ee = lane + r * 32;
            const uint32_t key = (ee < E) ? (__float_as_uint(vals[r] * inv_s) + 1u) : 0u;
            keys[r] = key;
            if (key > lb_key) { lb_key = key; lbe = static_cast<uint32_t>(ee); }
        }

        int my_e = 0; float my_w = 0.0f, w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const uint32_t best_key = v2_csr_redux_max_u32(lb_key);
            const uint32_t cand_e   = (lb_key == best_key) ? lbe : 1000000u;
            int be = static_cast<int>(v2_csr_redux_min_u32(cand_e));
            const float bv = (best_key != 0u) ? __uint_as_float(best_key - 1u) : 0.0f;
            if (be < 0 || be >= E) be = 0;
            if (lane == k) { my_e = be; my_w = bv; }
            w_sum += bv;
            if (k + 1 < K && lane == (be & 31)) {
                const int win_r = be >> 5;
                lb_key = 0u; lbe = 1000000u;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r == win_r) keys[r] = 0u;
                    if (keys[r] > lb_key) { lb_key = keys[r]; lbe = static_cast<uint32_t>(lane + r * 32); }
                }
            }
        }
        if (lane < K) {
            if (my_e < 0 || my_e >= E) my_e = 0;
            const float cw = my_w / fmaxf(w_sum, 1e-9f);
            const int idx = t * K + lane;
            sh.csr.raw_e[idx] = my_e;
            sh.csr.raw_w[idx] = cw;
            if (raw_exp != nullptr) raw_exp[idx] = my_e;
            if (raw_w   != nullptr) raw_w[idx]   = cw;
            atomicOr(&sh.csr.tok_mask[my_e], 1u << t);
        }
    }
    __syncthreads();

    if (tid < 256) {
        const int32_t cnt = (tid < E) ? __popc(sh.csr.tok_mask[tid]) : 0;
        const uint32_t active_mask = __ballot_sync(0xffffffffu, cnt > 0);
        const int32_t warp_u_cnt   = __popc(active_mask);
        const int32_t lane_u_off   = __popc(active_mask & ((1u << lane) - 1u));
        int32_t scan_c = cnt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, scan_c, o);
            if (lane >= o) scan_c += up;
        }
        if (lane == 31) { sh.csr.warp_u[warp] = warp_u_cnt; sh.csr.warp_s[warp] = scan_c; }
    }
    __syncthreads();

    if (warp == 0) {
        const int32_t wu = (lane < 8) ? sh.csr.warp_u[lane] : 0;
        const int32_t ws = (lane < 8) ? sh.csr.warp_s[lane] : 0;
        int32_t wu_s = wu, ws_s = ws;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int32_t up_u = __shfl_up_sync(0xffffffffu, wu_s, o);
            const int32_t up_s = __shfl_up_sync(0xffffffffu, ws_s, o);
            if (lane >= o) { wu_s += up_u; ws_s += up_s; }
        }
        if (lane < 8) { sh.csr.warp_u[lane] = wu_s - wu; sh.csr.warp_s[lane] = ws_s - ws; }
        if (lane == 7) { *d_U_active = wu_s; tok_offsets[wu_s] = ws_s; }
    }
    __syncthreads();

    if (tid < 256) {
        const int32_t cnt = (tid < E) ? __popc(sh.csr.tok_mask[tid]) : 0;
        const uint32_t active_mask = __ballot_sync(0xffffffffu, cnt > 0);
        const int32_t lane_u_off   = __popc(active_mask & ((1u << lane) - 1u));
        int32_t scan_c = cnt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, scan_c, o);
            if (lane >= o) scan_c += up;
        }
        const int32_t lane_s_off = scan_c - cnt;
        if (cnt > 0) {
            const int32_t u_idx = sh.csr.warp_u[warp] + lane_u_off;
            const int32_t s_off = sh.csr.warp_s[warp] + lane_s_off;
            active_exp[u_idx]  = tid;
            tok_offsets[u_idx] = s_off;
            sh.csr.cur[tid]    = s_off;
        }
    }
    __syncthreads();

    const int TK = T * K;
    if (tid < TK) {
        const int my_e = sh.csr.raw_e[tid];
        const int my_t = tid / K;
        const int rank = __popc(sh.csr.tok_mask[my_e] & ((1u << my_t) - 1u));
        const int dst  = sh.csr.cur[my_e] + rank;
        tok_ids[dst]      = my_t;
        tok_weights[dst]  = sh.csr.raw_w[tid];
        tok_slot_map[tid] = dst;
    }
}

// 1b) T == 1 Standalone 128-CTA x 256T Streaming GEMV (used when OPTC_W5B2_ROUTER_FUSED=0)
__global__ __launch_bounds__(256, 4)
void router_t1_gemv_128cta_kernel(
    const __nv_bfloat16* __restrict__ X,      // [1, H] BF16
    const __nv_bfloat16* __restrict__ W_gate, // [E, H] BF16
    float*               __restrict__ logits, // [E] FP32
    int H, int E
) {
    const int e0   = static_cast<int>(blockIdx.x) * 2;
    const int e1   = e0 + 1;
    if (e1 >= E) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* wr0 = W_gate + static_cast<size_t>(e0) * H;
    const __nv_bfloat16* wr1 = W_gate + static_cast<size_t>(e1) * H;
    const uint64_t l2_pol    = optc_l2_evict_first_policy();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (H == 2048) {
        const int i = tid * 8;
        const uint4 xraw  = *reinterpret_cast<const uint4*>(X + i);
        const uint4 w0raw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr0 + i), l2_pol);
        const uint4 w1raw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr1 + i), l2_pol);
        const auto* xv    = reinterpret_cast<const __nv_bfloat162*>(&xraw);
        const auto* w0v   = reinterpret_cast<const __nv_bfloat162*>(&w0raw);
        const auto* w1v   = reinterpret_cast<const __nv_bfloat162*>(&w1raw);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float2 xf  = __bfloat1622float2(xv[u]);
            const float2 w0f = __bfloat1622float2(w0v[u]);
            const float2 w1f = __bfloat1622float2(w1v[u]);
            acc0 = fmaf(xf.x, w0f.x, acc0);
            acc0 = fmaf(xf.y, w0f.y, acc0);
            acc1 = fmaf(xf.x, w1f.x, acc1);
            acc1 = fmaf(xf.y, w1f.y, acc1);
        }
    } else {
        for (int i = tid * 8; i < H; i += 2048) {
            const uint4 xraw  = *reinterpret_cast<const uint4*>(X + i);
            const uint4 w0raw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr0 + i), l2_pol);
            const uint4 w1raw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr1 + i), l2_pol);
            const auto* xv    = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            const auto* w0v   = reinterpret_cast<const __nv_bfloat162*>(&w0raw);
            const auto* w1v   = reinterpret_cast<const __nv_bfloat162*>(&w1raw);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 xf  = __bfloat1622float2(xv[u]);
                const float2 w0f = __bfloat1622float2(w0v[u]);
                const float2 w1f = __bfloat1622float2(w1v[u]);
                acc0 = fmaf(xf.x, w0f.x, acc0);
                acc0 = fmaf(xf.y, w0f.y, acc0);
                acc1 = fmaf(xf.x, w1f.x, acc1);
                acc1 = fmaf(xf.y, w1f.y, acc1);
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
    }

    __shared__ float sh_red[2][8];
    if (lane == 0) {
        sh_red[0][warp] = acc0;
        sh_red[1][warp] = acc1;
    }
    __syncthreads();
    if (warp != 0) return;

    float v0 = (lane < 8) ? sh_red[0][lane] : 0.0f;
    float v1 = (lane < 8) ? sh_red[1][lane] : 0.0f;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        v0 += __shfl_down_sync(0xffffffffu, v0, o);
        v1 += __shfl_down_sync(0xffffffffu, v1, o);
    }
    if (lane == 0) {
        logits[e0] = v0;
        logits[e1] = v1;
    }
}

// 2a) Small-T (2 <= T <= 32) Native sm_120a BF16 TC Router GEMM (+ Optional 1-Launch Fused Turnstile!)
//     - MT in {16, 32}, BN = 8 experts/CTA, BK = 128, 128 threads (4 K-warps), SK in {1, 4} -> 128 CTAs (1 wave!)
//     - 3-stage (MT=16, 18 KB SMEM) / 2-stage (MT=32, 20 KB SMEM) cp.async.cg (NO L2::evict_first!),
//       XOR-swizzled 0-bank-conflict ldmatrix, 0-bank-conflict sm_red, deterministic SK=4 L2 reduce -> logits[T, E].
//     - When FUSED == true: 32-way lock-free turnstile -> last retiring CTA executes exact Softmax + Top-K +
//       O(1) `sh_tok_mask[256]` `__popc` CSR compaction in the SAME kernel launch!
#ifndef OPTC_D1C_ENV_PARSE_HELPER_DEFINED
#define OPTC_D1C_ENV_PARSE_HELPER_DEFINED
inline bool optc_d1c_parse_env_bool(const char* name, bool default_val) noexcept {
    const char* e = std::getenv(name);
    if (!e) return default_val;
    while (*e == ' ' || *e == '\t' || *e == '\r' || *e == '\n') ++e;
    const char* end = e;
    while (*end && *end != ' ' && *end != '\t' && *end != '\r' && *end != '\n') ++end;
    const char* tail = end;
    while (*tail == ' ' || *tail == '\t' || *tail == '\r' || *tail == '\n') ++tail;
    if (end == e || *tail != '\0') return default_val;
    const size_t len = static_cast<size_t>(end - e);
    auto eq_ci = [&](const char* lit, size_t n) noexcept -> bool {
        if (len != n) return false;
        for (size_t i = 0; i < n; ++i) {
            char c = e[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != lit[i]) return false;
        }
        return true;
    };
    if (eq_ci("0", 1) || eq_ci("false", 5) || eq_ci("off", 3) || eq_ci("no", 2) || eq_ci("f", 1) || eq_ci("n", 1)) return false;
    if (eq_ci("1", 1) || eq_ci("true", 4)  || eq_ci("on", 2)  || eq_ci("yes", 3) || eq_ci("t", 1) || eq_ci("y", 1)) return true;
    return default_val;
}
#endif

inline bool optc_d1c_moe_router() noexcept {
    static const bool v = optc_d1c_parse_env_bool("OPTC_QWEN4_D1C_MOE_ROUTER", true);
    return v;
}

template <int MT, bool FUSED>
__global__ __launch_bounds__(128, (MT <= 32) ? 4 : 2)
void router_gemm_tc_small_kernel(
    const __nv_bfloat16* __restrict__ X,            // [T, H] BF16
    const __nv_bfloat16* __restrict__ W_gate,       // [E, H] BF16
    float*               __restrict__ logits,       // [T, E] FP32
    int32_t*             __restrict__ raw_exp,      // [T * K] (used if FUSED, may be nullptr)
    float*               __restrict__ raw_w,        // [T * K] (used if FUSED, may be nullptr)
    int32_t*             __restrict__ d_U_active,   // [1]     (used if FUSED)
    int32_t*             __restrict__ active_exp,   // [max_U] (used if FUSED)
    int32_t*             __restrict__ tok_offsets,  // [max_U + 1] (used if FUSED)
    int32_t*             __restrict__ tok_ids,      // [T * K] (used if FUSED)
    float*               __restrict__ tok_weights,  // [T * K] (used if FUSED)
    int32_t*             __restrict__ tok_slot_map, // [T * K] (used if FUSED)
    int T, int H, int E, int K, int SK
) {
    static_assert(MT == 16 || MT == 32 || MT == 64, "router_gemm_tc_small_kernel supports MT in {16, 32, 64}");
    static_assert(!FUSED || MT <= 32, "router_gemm_tc_small_kernel FUSED path requires MT <= 32 (sh.s sized for 32 tokens)");
    constexpr int M_TILES = MT / 16;
    constexpr int STAGES  = (MT == 16) ? 3 : 2;

    const int n_tile      = static_cast<int>(blockIdx.x);
    const int sk          = static_cast<int>(blockIdx.y);
    const int num_n_tiles = static_cast<int>(gridDim.x);
    const int r_base      = n_tile * 8;

    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int tl   = lane & 3;    // 0..3

    union alignas(16) ShTc {
        struct {
            __nv_bfloat16 x[STAGES][MT][128]; // 12 KB (MT=16) / 16 KB (MT=32)
            __nv_bfloat16 w[STAGES][8][128];  //  6 KB (MT=16) /  4 KB (MT=32)
        } k;
        struct {
            float sm[4][MT][9];               // 2.3 KB (MT=16) / 4.6 KB (MT=32), stride 9 = 0 bank conflicts!
        } red;
        struct {
            int32_t  raw_e[32 * 8];           // 1 KB
            float    raw_w[32 * 8];           // 1 KB
            uint32_t tok_mask[256];           // 1 KB
            int32_t  cur[256];                // 1 KB
            int32_t  warp_u[8];               // 32 B
            int32_t  warp_s[8];               // 32 B
        } s;
    };
    __shared__ alignas(16) ShTc sh;
    __shared__ int sh_flag; // kept outside union so zeroing sh.s never aliases flag reads!

    const int n_k_tot = H >> 7; // H / 128
    const int k_beg   = (sk * n_k_tot) / SK;
    const int k_end   = ((sk + 1) * n_k_tot) / SK;
    const int n_k_cta = k_end - k_beg;

    const int ld_r0 = tid >> 4; // 0..7
    const int ld_c8 = tid & 15; // 0..15 (16 x 8 BF16 = 128 BF16/row)

    auto issue_k = [&](int stg, int ki_glob) {
        const int k0 = ki_glob * 128;
        // Load W[8, 128] (E % 8 == 0 -> always in bounds, 1 unpredicated cp.async.cg/thread!)
        {
            const int rg    = r_base + ld_r0;
            const int c8_sw = ld_c8 ^ (ld_r0 & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[stg][ld_r0][c8_sw * 8]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         :: "r"(dst), "l"(W_gate + static_cast<size_t>(rg) * H + k0 + ld_c8 * 8) : "memory");
        }
        // Load X[MT, 128] (2 cp.async/thread for MT=16, 4 for MT=32; hardware zero-fills rows >= T)
        #pragma unroll
        for (int p = 0; p < (MT / 8); ++p) {
            const int r     = p * 8 + ld_r0;
            const int c8_sw = ld_c8 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[stg][r][c8_sw * 8]));
            const uint32_t sb  = (r < T) ? 16u : 0u;
            const int      tg  = (r < T) ? r : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst), "l"(X + static_cast<size_t>(tg) * H + k0 + ld_c8 * 8), "r"(sb) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[M_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        acc[mi][0] = 0.0f;
        acc[mi][1] = 0.0f;
        acc[mi][2] = 0.0f;
        acc[mi][3] = 0.0f;
    }

    const int lane16  = lane & 15;
    const int lane8   = lane & 7;
    const int a_koff  = lane >> 4;       // 0 or 1
    const int b_koff  = (lane >> 3) & 1; // 0 or 1
    const int k8_base = warp * 4;        // 0, 4, 8, 12 (each warp owns 32 K = 2 x k16)

    if constexpr (STAGES == 3) {
        if (n_k_cta > 0) issue_k(0, k_beg + 0);
        if (n_k_cta > 1) issue_k(1, k_beg + 1);
        int cur = 0;
        int pf  = 2;
        for (int ki = 0; ki < n_k_cta; ++ki) {
            if (ki + 2 < n_k_cta) {
                issue_k(pf, k_beg + ki + 2);
                asm volatile("cp.async.wait_group 2;\n" ::: "memory");
            } else if (ki + 1 < n_k_cta) {
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k8 = k8_base + ks * 2;
                const int wc = (k8 + b_koff) ^ lane8;
                const uint32_t addr_w = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[cur][lane8][wc * 8]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(addr_w));

                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    const int xr = mi * 16 + lane16;
                    const int xc = (k8 + a_koff) ^ (lane16 & 7);
                    const uint32_t addr_x = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur][xr][xc * 8]));
                    uint32_t a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr_x));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(acc[mi][0]), "+f"(acc[mi][1]), "+f"(acc[mi][2]), "+f"(acc[mi][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncthreads();
            cur = (cur == 2) ? 0 : (cur + 1);
            pf  = (pf == 2)  ? 0 : (pf + 1);
        }
    } else {
        if (n_k_cta > 0) issue_k(0, k_beg + 0);
        for (int ki = 0; ki < n_k_cta; ++ki) {
            const int cur = ki & 1;
            const int nxt = cur ^ 1;
            if (ki + 1 < n_k_cta) {
                issue_k(nxt, k_beg + ki + 1);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k8 = k8_base + ks * 2;
                const int wc = (k8 + b_koff) ^ lane8;
                const uint32_t addr_w = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[cur][lane8][wc * 8]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(addr_w));

                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    const int xr = mi * 16 + lane16;
                    const int xc = (k8 + a_koff) ^ (lane16 & 7);
                    const uint32_t addr_x = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur][xr][xc * 8]));
                    uint32_t a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr_x));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(acc[mi][0]), "+f"(acc[mi][1]), "+f"(acc[mi][2]), "+f"(acc[mi][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncthreads();
        }
    }

    // Intra-CTA 4-warp K-reduction (zero bank conflicts via stride 9!)
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int r0 = mi * 16 + g;
        sh.red.sm[warp][r0][tl * 2 + 0]     = acc[mi][0];
        sh.red.sm[warp][r0][tl * 2 + 1]     = acc[mi][1];
        sh.red.sm[warp][r0 + 8][tl * 2 + 0] = acc[mi][2];
        sh.red.sm[warp][r0 + 8][tl * 2 + 1] = acc[mi][3];
    }
    __syncthreads();

    const int t_sub = tid >> 3; // 0..15
    const int r_loc = tid & 7;  // 0..7
    const int e_glb = r_base + r_loc;

    if (SK == 1) {
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            const int t_loc = mi * 16 + t_sub;
            if (t_loc < T) {
                const float sum = (sh.red.sm[0][t_loc][r_loc] + sh.red.sm[1][t_loc][r_loc])
                                + (sh.red.sm[2][t_loc][r_loc] + sh.red.sm[3][t_loc][r_loc]);
                logits[static_cast<size_t>(t_loc) * E + e_glb] = sum;
            }
        }
    } else {
        const int p_base = (n_tile * SK + sk) * (MT * 8);
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            const int t_loc = mi * 16 + t_sub;
            if (t_loc < T) {
                const float sum = (sh.red.sm[0][t_loc][r_loc] + sh.red.sm[1][t_loc][r_loc])
                                + (sh.red.sm[2][t_loc][r_loc] + sh.red.sm[3][t_loc][r_loc]);
                g_w5b2_sk_partials[p_base + t_loc * 8 + r_loc] = sum;
            }
        }
        __syncthreads();

        if (tid == 0) {
            __threadfence();
            const unsigned int done = atomicAdd(&g_w5b2_sk_done[n_tile], 1u) + 1u;
            const bool is_last = (done == static_cast<unsigned int>(SK));
            if (is_last) atomicExch(&g_w5b2_sk_done[n_tile], 0u);
            sh_flag = is_last ? 1 : 0;
        }
        __syncthreads();
        if (!sh_flag) return;

        // Deterministic SK-order reduction straight from L2 (`__ldcg`) -> coalesced logits[T, E]
        const int tile_base = n_tile * SK * (MT * 8);
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            const int t_loc = mi * 16 + t_sub;
            if (t_loc < T) {
                float sum = 0.0f;
                for (int s = 0; s < SK; ++s) {
                    sum += w5b2_ldcg_f32(&g_w5b2_sk_partials[tile_base + s * (MT * 8) + t_loc * 8 + r_loc]);
                }
                logits[static_cast<size_t>(t_loc) * E + e_glb] = sum;
            }
        }
    }

    if constexpr (!FUSED) {
        return;
    } else {
        // 32-way lock-free global turnstile: only the last N-tile CTA runs Softmax + Top-K + CSR!
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            const unsigned int g_done = atomicAdd(&g_w5b2_tc_done, 1u) + 1u;
            const bool is_last = (g_done == static_cast<unsigned int>(num_n_tiles));
            if (is_last) atomicExch(&g_w5b2_tc_done, 0u);
            sh_flag = is_last ? 1 : 0;
        }
        __syncthreads();
        if (!sh_flag) return;

        // Zero 256-entry token bitmask (1 KB SMEM)
        sh.s.tok_mask[tid]       = 0u;
        sh.s.tok_mask[tid + 128] = 0u;
        __syncthreads();

        // Phase 1: Warp-parallel Softmax + Top-K (4 warps across T tokens; scalar capture -> 0 spills!)
        for (int t = warp; t < T; t += 4) {
            const float* lrow = logits + static_cast<size_t>(t) * E;
            float vals[8];
            float mx = -1e30f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int e = lane + r * 32;
                const float lv = (e < E) ? w5b2_ldcg_f32(lrow + e) : -1e30f;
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
                sh.s.raw_e[idx]   = my_e;
                sh.s.raw_w[idx]   = cw;
                if (raw_exp != nullptr) raw_exp[idx] = my_e;
                if (raw_w   != nullptr) raw_w[idx]   = cw;
                atomicOr(&sh.s.tok_mask[my_e], 1u << t);
            }
        }
        __syncthreads();

        // Phase 2: O(1) `__popc(tok_mask)` + 2-pass 4-warp ballot/scan CSR compaction (0 counting loops!)
        const int32_t cnt0 = (tid < E) ? __popc(sh.s.tok_mask[tid]) : 0;
        const uint32_t m0  = __ballot_sync(0xffffffffu, cnt0 > 0);
        const int32_t wu0  = __popc(m0);
        const int32_t lu0  = __popc(m0 & ((1u << lane) - 1u));
        int32_t sc0 = cnt0;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, sc0, o);
            if (lane >= o) sc0 += up;
        }
        const int32_t ls0 = sc0 - cnt0;

        const int e_hi     = tid + 128;
        const int32_t cnt1 = (e_hi < E) ? __popc(sh.s.tok_mask[e_hi]) : 0;
        const uint32_t m1  = __ballot_sync(0xffffffffu, cnt1 > 0);
        const int32_t wu1  = __popc(m1);
        const int32_t lu1  = __popc(m1 & ((1u << lane) - 1u));
        int32_t sc1 = cnt1;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, sc1, o);
            if (lane >= o) sc1 += up;
        }
        const int32_t ls1 = sc1 - cnt1;

        if (lane == 31) {
            sh.s.warp_u[warp]     = wu0;
            sh.s.warp_s[warp]     = sc0;
            sh.s.warp_u[warp + 4] = wu1;
            sh.s.warp_s[warp + 4] = sc1;
        }
        __syncthreads();

        if (warp == 0) {
            const int32_t wu = (lane < 8) ? sh.s.warp_u[lane] : 0;
            const int32_t ws = (lane < 8) ? sh.s.warp_s[lane] : 0;
            int32_t wus = wu, wss = ws;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int32_t uu = __shfl_up_sync(0xffffffffu, wus, o);
                const int32_t us = __shfl_up_sync(0xffffffffu, wss, o);
                if (lane >= o) { wus += uu; wss += us; }
            }
            if (lane < 8) {
                sh.s.warp_u[lane] = wus - wu;
                sh.s.warp_s[lane] = wss - ws;
            }
            if (lane == 7) {
                *d_U_active       = wus;
                tok_offsets[wus]  = wss;
            }
        }
        __syncthreads();

        if (cnt0 > 0) {
            const int32_t u_idx = sh.s.warp_u[warp] + lu0;
            const int32_t s_off = sh.s.warp_s[warp] + ls0;
            active_exp[u_idx]   = tid;
            tok_offsets[u_idx]  = s_off;
            sh.s.cur[tid]       = s_off;
        }
        if (cnt1 > 0) {
            const int32_t u_idx = sh.s.warp_u[warp + 4] + lu1;
            const int32_t s_off = sh.s.warp_s[warp + 4] + ls1;
            active_exp[u_idx]   = e_hi;
            tok_offsets[u_idx]  = s_off;
            sh.s.cur[e_hi]      = s_off;
        }
        __syncthreads();

        // Phase 3: O(1) Deterministic Scatter via `__popc(tok_mask[e] & ((1u << t) - 1u))` (0 loops, 0 divs!)
        for (int t = warp; t < T; t += 4) {
            if (lane < K) {
                const int idx  = t * K + lane;
                const int ej   = sh.s.raw_e[idx];
                const int rank = __popc(sh.s.tok_mask[ej] & ((1u << t) - 1u));
                const int dst  = sh.s.cur[ej] + rank;
                tok_ids[dst]      = t;
                tok_weights[dst]  = sh.s.raw_w[idx];
                tok_slot_map[idx] = dst;
            }
        }
    }
}

// Wave 8A2 (WT-8A2): Parallel T-CTA Softmax+TopK (`<<<T, 32>>>`, 0 SMEM, 0 barriers, 0 spills!)
//   + Tiny 1-CTA O(1) Bitmask CSR Compaction (`<<<1, 256>>>`) for `16 <= T <= 32, E <= 256, K <= 8`.
//   Guaranteed 0-ULP BIT-EXACT expert indices & weights vs `router_topk_sort_1cta_kernel`!
template <bool PRUNE_EN = false>
__global__ __launch_bounds__(32, 16)
void router_topk_per_tok_parallel_kernel(
    const float* __restrict__ logits,  // [T, E] FP32 (L2-hot!)
    int32_t*     __restrict__ raw_exp, // [T * K]
    float*       __restrict__ raw_w,   // [T * K]
    int T, int K, int E,
    float prune_topp = 1.0f, float prune_min_rel_w = 0.0f, int prune_min_k = 0
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x; // 0..31
    if (t >= T) return;

    const float* lrow = logits + static_cast<size_t>(t) * E;
    float vals[8];
    float mx = -1e30f;
    bool local_nonfinite = false;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int e = lane + r * 32;
        const float lv = (e < E) ? lrow[e] : -1e30f;
        if constexpr (PRUNE_EN) {
            if (e < E && !isfinite(lv)) local_nonfinite = true;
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
    if constexpr (PRUNE_EN) {
        const bool row_nonfinite = (__ballot_sync(0xffffffffu, local_nonfinite) != 0u);
        bool keep = false;
        float cw  = 0.0f;
        optc::tier_c::moe_prune_softmax_topk_warp(
            lane, my_w, w_sum, K, prune_topp, prune_min_rel_w, prune_min_k, row_nonfinite, keep, cw);
        if (lane < K) {
            const int idx = t * K + lane;
            raw_exp[idx] = keep ? my_e : -1;
            raw_w[idx]   = keep ? cw : 0.0f;
        }
    } else {
        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const int   idx   = t * K + lane;
            raw_exp[idx] = my_e;
            raw_w[idx]   = my_w * inv_w;
        }
    }
}

template <bool PRUNE_EN = false>
__global__ __launch_bounds__(256, 1)
void router_compact_from_raw_1cta_kernel(
    const int32_t* __restrict__ raw_exp,      // [T * K] (L2-hot, <= 1 KB!)
    const float*   __restrict__ raw_w,        // [T * K] (L2-hot, <= 1 KB!)
    int32_t*       __restrict__ d_U_active,   // [1]
    int32_t*       __restrict__ active_exp,   // [max_U]
    int32_t*       __restrict__ tok_offsets,  // [max_U + 1]
    int32_t*       __restrict__ tok_ids,      // [T * K]
    float*         __restrict__ tok_weights,  // [T * K]
    int32_t*       __restrict__ tok_slot_map, // [T * K]
    int T, int K, int E,
    int32_t*       __restrict__ tile_exp   = nullptr,
    int32_t*       __restrict__ tile_m_off = nullptr,
    int32_t*       __restrict__ tile_m_len = nullptr,
    int32_t*       __restrict__ d_n_tiles  = nullptr
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int TK   = T * K;

    __shared__ uint32_t sh_tok_mask[256];
    __shared__ int32_t  sh_cur[256];
    __shared__ int32_t  sh_warp_u[8];
    __shared__ int32_t  sh_warp_s[8];
    __shared__ int32_t  sh_warp_b0[8];
    __shared__ int32_t  sh_warp_b1[8];
    __shared__ int32_t  sh_warp_b2[8];
    __shared__ int32_t  sh_tot_b0;
    __shared__ int32_t  sh_tot_b1;

    sh_tok_mask[tid] = 0u;
    __syncthreads();

    int   my_e = -1;
    float my_w = 0.0f;
    int   my_t = 0;
    if (tid < TK) {
        my_e = raw_exp[tid];
        my_w = raw_w[tid];
        my_t = (K == 8) ? (tid >> 3) : ((K == 4) ? (tid >> 2) : ((K == 6) ? ((tid * 10923) >> 16) : (tid / K)));
        if constexpr (PRUNE_EN) {
            if (my_e >= 0 && my_e < E) atomicOr(&sh_tok_mask[my_e], 1u << my_t);
        } else {
            atomicOr(&sh_tok_mask[my_e], 1u << my_t);
        }
    }
    __syncthreads();

    const int32_t  cnt         = (tid < E) ? __popc(sh_tok_mask[tid]) : 0;
    const uint32_t active_mask = __ballot_sync(0xffffffffu, cnt > 0);
    const int32_t  warp_u_cnt  = __popc(active_mask);
    const int32_t  lane_u_off  = __popc(active_mask & ((1u << lane) - 1u));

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

    if (tid < TK) {
        if constexpr (PRUNE_EN) {
            if (my_e < 0 || my_e >= E) {
                tok_slot_map[tid] = -1;
            } else {
                const int rank = __popc(sh_tok_mask[my_e] & ((1u << my_t) - 1u));
                const int dst  = sh_cur[my_e] + rank;
                tok_ids[dst]      = my_t;
                tok_weights[dst]  = my_w;
                tok_slot_map[tid] = dst;
            }
        } else {
            const int rank = __popc(sh_tok_mask[my_e] & ((1u << my_t) - 1u));
            const int dst  = sh_cur[my_e] + rank;
            tok_ids[dst]      = my_t;
            tok_weights[dst]  = my_w;
            tok_slot_map[tid] = dst;
        }
    }
}

// Track A A6: T=17..32 single-pass TM=32 router compaction (cnt <= 32 always -> 0 split tiles!)
template <bool PRUNE_EN = false>
__global__ __launch_bounds__(256, 1)
void router_compact_from_raw_t32_1cta_kernel(
    const int32_t* __restrict__ raw_exp,      // [T * K]
    const float*   __restrict__ raw_w,        // [T * K]
    int32_t*       __restrict__ d_U_active,   // [1]
    int32_t*       __restrict__ active_exp,   // [max_U]
    int32_t*       __restrict__ tok_offsets,  // [max_U + 1]
    int32_t*       __restrict__ tok_ids,      // [T * K]
    float*         __restrict__ tok_weights,  // [T * K]
    int32_t*       __restrict__ tok_slot_map, // [T * K]
    int T, int K, int E,
    int32_t*       __restrict__ tile_exp   = nullptr,
    int32_t*       __restrict__ tile_m_off = nullptr,
    int32_t*       __restrict__ tile_m_len = nullptr,
    int32_t*       __restrict__ d_n_tiles  = nullptr
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int TK   = T * K;

    __shared__ uint32_t sh_tok_mask[256];
    __shared__ int32_t  sh_cur[256];
    __shared__ int32_t  sh_warp_u[8];
    __shared__ int32_t  sh_warp_s[8];
    __shared__ int32_t  sh_warp_b1[8];
    __shared__ int32_t  sh_warp_b2[8];
    __shared__ int32_t  sh_tot_b1;

    sh_tok_mask[tid] = 0u;
    __syncthreads();

    int   my_e = -1;
    float my_w = 0.0f;
    int   my_t = 0;
    if (tid < TK) {
        my_e = raw_exp[tid];
        my_w = raw_w[tid];
        my_t = (K == 8) ? (tid >> 3) : ((K == 4) ? (tid >> 2) : ((K == 6) ? ((tid * 10923) >> 16) : (tid / K)));
        if constexpr (PRUNE_EN) {
            if (my_e >= 0 && my_e < E) atomicOr(&sh_tok_mask[my_e], 1u << my_t);
        } else {
            atomicOr(&sh_tok_mask[my_e], 1u << my_t);
        }
    }
    __syncthreads();

    const int32_t  cnt         = (tid < E) ? __popc(sh_tok_mask[tid]) : 0;
    const uint32_t active_mask = __ballot_sync(0xffffffffu, cnt > 0);
    const int32_t  warp_u_cnt  = __popc(active_mask);
    const int32_t  lane_u_off  = __popc(active_mask & ((1u << lane) - 1u));

    int32_t scan_c = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, scan_c, o);
        if (lane >= o) scan_c += up;
    }
    const int32_t lane_s_off = scan_c - cnt;

    const bool emit_tiles = (d_n_tiles != nullptr);
    int32_t lb1 = 0, lb2 = 0;
    if (emit_tiles) {
        const uint32_t m_b1 = __ballot_sync(0xffffffffu, cnt > 16);
        const uint32_t m_b2 = __ballot_sync(0xffffffffu, cnt > 0 && cnt <= 16);
        const int32_t wb1   = __popc(m_b1);
        const int32_t wb2   = __popc(m_b2);
        lb1 = __popc(m_b1 & ((1u << lane) - 1u));
        lb2 = __popc(m_b2 & ((1u << lane) - 1u));
        if (lane == 31) {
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
            const int32_t b1 = (lane < 8) ? sh_warp_b1[lane] : 0;
            const int32_t b2 = (lane < 8) ? sh_warp_b2[lane] : 0;
            int32_t b1s = b1, b2s = b2;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int32_t u1 = __shfl_up_sync(0xffffffffu, b1s, o);
                const int32_t u2 = __shfl_up_sync(0xffffffffu, b2s, o);
                if (lane >= o) { b1s += u1; b2s += u2; }
            }
            if (lane < 8) {
                sh_warp_b1[lane] = b1s - b1;
                sh_warp_b2[lane] = b2s - b2;
            }
            if (lane == 7) {
                sh_tot_b1  = b1s;
                *d_n_tiles = b1s + b2s;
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
                const int32_t tb = sh_warp_b1[warp] + lb1;
                tile_exp[tb]   = tid;
                tile_m_off[tb] = s_off;
                tile_m_len[tb] = cnt;
            } else {
                const int32_t tb = sh_tot_b1 + sh_warp_b2[warp] + lb2;
                tile_exp[tb]   = tid;
                tile_m_off[tb] = s_off;
                tile_m_len[tb] = cnt;
            }
        }
    }
    __syncthreads();

    if (tid < TK) {
        if constexpr (PRUNE_EN) {
            if (my_e < 0 || my_e >= E) {
                tok_slot_map[tid] = -1;
            } else {
                const int rank = __popc(sh_tok_mask[my_e] & ((1u << my_t) - 1u));
                const int dst  = sh_cur[my_e] + rank;
                tok_ids[dst]      = my_t;
                tok_weights[dst]  = my_w;
                tok_slot_map[tid] = dst;
            }
        } else {
            const int rank = __popc(sh_tok_mask[my_e] & ((1u << my_t) - 1u));
            const int dst  = sh_cur[my_e] + rank;
            tok_ids[dst]      = my_t;
            tok_weights[dst]  = my_w;
            tok_slot_map[tid] = dst;
        }
    }
}

// ============================================================================
// Wave 8C1 (WT-8C1): Parallel Multi-CTA Verifier-Reuse Router for T <= 64, E <= 256, K <= 8
//   - Step 1: `router_ver_topk_reuse_parallel_kernel<<<reuse_split_T, 32>>>`
//             1 warp/CTA per verifier token: 0-ULP exact softmax + Top-K -> writes raw_exp/raw_w,
//             copies row 0 -> copy_row0_to_t when enabled, ORs active expert bits into g_w8c1_ver_mask[4].
//   - Step 2: (if draft_shared_topk > 0) `router_draft_pool_select_parallel_kernel<<<n_draft, 32>>>`
//             pools draft probs strictly inside g_w8c1_ver_mask[4] + turnstile top-pool_k -> g_w8c1_draft_mask[4].
//             `router_draft_reuse_topk_parallel_kernel<<<n_draft, 32>>>`
//             1 warp/CTA per draft token: masks strictly to g_w8c1_ver_mask[4] / g_w8c1_draft_mask[4]
//             with 0-weight fallback inside g_w8c1_ver_mask[4] -> GUARANTEED extra_experts == 0!
//   - Step 3: `router_compact_t64_from_raw_1cta_kernel<<<1, 256>>>`
//             Compacts CSR + optional d_u_stats + zeroes g_w8c1_ver_mask/draft_mask (0 extra memsets!).
//   - 100% CUDA-Graph capturable, 0 B stack, 0 B spills!
// ============================================================================
static __device__ unsigned long long g_w8c1_ver_mask[4];
static __device__ unsigned long long g_w8c1_draft_mask[4];
static __device__ float              g_w8c1_pool_score[256];
static __device__ unsigned int       g_w8c1_pool_done = 0u;

__global__ __launch_bounds__(32, 16)
void router_ver_topk_reuse_parallel_kernel(
    const float* __restrict__ logits,  // [T, E] FP32 (L2-hot!)
    int32_t*     __restrict__ raw_exp, // [T * K]
    float*       __restrict__ raw_w,   // [T * K]
    int T, int K, int E,
    int reuse_split_T,
    int copy_row0_to_t
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x; // 0..31
    if (t >= reuse_split_T) return;

    const float* lrow = logits + static_cast<size_t>(t) * E;
    float vals[8];
    float mx = -1e30f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int e = lane + r * 32;
        const float lv = (e < E) ? lrow[e] : -1e30f;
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
    unsigned long long my_mask = 0ULL;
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
        if ((be >> 6) == lane) {
            my_mask |= (1ULL << (be & 63));
        }
        w_sum += bv;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (lane + r * 32 == be) vals[r] = -2.0f;
        }
    }
    if (lane < 4 && my_mask != 0ULL) {
        atomicOr(&g_w8c1_ver_mask[lane], my_mask);
    }
    if (lane < K) {
        const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
        const float cw    = my_w * inv_w;
        const int   idx   = t * K + lane;
        raw_exp[idx] = my_e;
        raw_w[idx]   = cw;
        if (t == 0 && copy_row0_to_t == reuse_split_T && copy_row0_to_t < T) {
            const int dup_idx = copy_row0_to_t * K + lane;
            raw_exp[dup_idx] = my_e;
            raw_w[dup_idx]   = cw;
        }
    }
}

__global__ __launch_bounds__(32, 16)
void router_draft_pool_select_parallel_kernel(
    const float* __restrict__ logits, // [T, E] FP32
    int T, int E,
    int draft_start,
    int draft_shared_topk
) {
    const int t    = draft_start + static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x; // 0..31
    if (t >= T) return;

    const unsigned long long vm0 = g_w8c1_ver_mask[0];
    const unsigned long long vm1 = g_w8c1_ver_mask[1];
    const unsigned long long vm2 = g_w8c1_ver_mask[2];
    const unsigned long long vm3 = g_w8c1_ver_mask[3];
    auto ver_word = [&](int w) -> unsigned long long {
        return (w == 0) ? vm0 : ((w == 1) ? vm1 : ((w == 2) ? vm2 : vm3));
    };

    const float* lrow = logits + static_cast<size_t>(t) * E;
    float vals[8];
    float mx = -3.402823466e+38f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int  e       = lane + r * 32;
        const bool allowed = (e < E) && (((ver_word(r >> 1) >> (lane + ((r & 1) << 5))) & 1ULL) != 0ULL);
        float lv = -1e30f;
        if (allowed) {
            lv = lrow[e];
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
        const bool allowed = (e < E) && (((ver_word(r >> 1) >> (lane + ((r & 1) << 5))) & 1ULL) != 0ULL);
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
        const bool allowed = (e < E) && (((ver_word(r >> 1) >> (lane + ((r & 1) << 5))) & 1ULL) != 0ULL);
        if (allowed) atomicAdd(&g_w8c1_pool_score[e], vals[r] * inv_s);
    }

    __threadfence();
    int is_last = 0;
    if (lane == 0) {
        const unsigned int done = atomicAdd(&g_w8c1_pool_done, 1u) + 1u;
        if (done == gridDim.x) {
            atomicExch(&g_w8c1_pool_done, 0u);
            is_last = 1;
        }
    }
    is_last = __shfl_sync(0xffffffffu, is_last, 0);
    if (!is_last) return;

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int  e       = lane + r * 32;
        const bool allowed = (e < E) && (((ver_word(r >> 1) >> (lane + ((r & 1) << 5))) & 1ULL) != 0ULL);
        const float ps     = allowed ? w5b2_ldcg_f32(&g_w8c1_pool_score[e]) : -2.0f;
        if (allowed) g_w8c1_pool_score[e] = 0.0f;
        vals[r] = ps;
    }

    const int avail  = __popcll(vm0) + __popcll(vm1) + __popcll(vm2) + __popcll(vm3);
    const int pool_k = (draft_shared_topk < avail) ? draft_shared_topk : avail;
    unsigned long long my_dmask = 0ULL;
    for (int pk = 0; pk < pool_k; ++pk) {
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
        if (bv < 0.0f || be >= E) break;
        if ((be >> 6) == lane) {
            my_dmask |= (1ULL << (be & 63));
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (lane + r * 32 == be) vals[r] = -2.0f;
        }
    }
    if (lane < 4) {
        g_w8c1_draft_mask[lane] = my_dmask;
    }
}

template <bool USE_DRAFT_MASK>
__global__ __launch_bounds__(32, 16)
void router_draft_reuse_topk_parallel_kernel(
    const float* __restrict__ logits,  // [T, E] FP32
    int32_t*     __restrict__ raw_exp, // [T * K]
    float*       __restrict__ raw_w,   // [T * K]
    int T, int K, int E,
    int draft_start
) {
    const int t    = draft_start + static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x; // 0..31
    if (t >= T) return;

    const unsigned long long vm0 = g_w8c1_ver_mask[0];
    const unsigned long long vm1 = g_w8c1_ver_mask[1];
    const unsigned long long vm2 = g_w8c1_ver_mask[2];
    const unsigned long long vm3 = g_w8c1_ver_mask[3];
    const unsigned long long dm0 = USE_DRAFT_MASK ? g_w8c1_draft_mask[0] : vm0;
    const unsigned long long dm1 = USE_DRAFT_MASK ? g_w8c1_draft_mask[1] : vm1;
    const unsigned long long dm2 = USE_DRAFT_MASK ? g_w8c1_draft_mask[2] : vm2;
    const unsigned long long dm3 = USE_DRAFT_MASK ? g_w8c1_draft_mask[3] : vm3;
    auto ver_word = [&](int w) -> unsigned long long {
        return (w == 0) ? vm0 : ((w == 1) ? vm1 : ((w == 2) ? vm2 : vm3));
    };
    auto drf_word = [&](int w) -> unsigned long long {
        return (w == 0) ? dm0 : ((w == 1) ? dm1 : ((w == 2) ? dm2 : dm3));
    };

    const float* lrow = logits + static_cast<size_t>(t) * E;
    float vals[8];
    float mx = -3.402823466e+38f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int  e       = lane + r * 32;
        const int  bit     = lane + ((r & 1) << 5);
        const bool in_pool = (e < E) && (((drf_word(r >> 1) >> bit) & 1ULL) != 0ULL);
        float lv = -1e30f;
        if (in_pool) {
            lv = lrow[e];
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
        const int  bit     = lane + ((r & 1) << 5);
        const bool in_pool = (e < E) && (((drf_word(r >> 1) >> bit) & 1ULL) != 0ULL);
        const bool in_ver  = USE_DRAFT_MASK
            ? ((e < E) && (((ver_word(r >> 1) >> bit) & 1ULL) != 0ULL))
            : in_pool;
        const float p = in_pool ? __expf(vals[r] - mx) : 0.0f;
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
        raw_exp[idx] = my_e;
        raw_w[idx]   = my_w * inv_w;
    }
}

template <bool CLEAR_MASKS>
__global__ __launch_bounds__(256, 2)
void router_compact_t64_from_raw_1cta_kernel(
    const int32_t* __restrict__ raw_exp,      // [T * K] (L2-hot!)
    const float*   __restrict__ raw_w,        // [T * K] (L2-hot!)
    int32_t*       __restrict__ d_U_active,   // [1]
    int32_t*       __restrict__ active_exp,   // [max_U]
    int32_t*       __restrict__ tok_offsets,  // [max_U + 1]
    int32_t*       __restrict__ tok_ids,      // [T * K]
    float*         __restrict__ tok_weights,  // [T * K]
    int32_t*       __restrict__ tok_slot_map, // [T * K]
    int T, int K, int E,
    int32_t* __restrict__ d_u_stats = nullptr, // optional [3]: {U_ver, U_tot, U_extra}
    int split_eff = 0,
    int32_t* __restrict__ tile_exp   = nullptr,
    int32_t* __restrict__ tile_m_off = nullptr,
    int32_t* __restrict__ tile_m_len = nullptr,
    int32_t* __restrict__ d_n_tiles  = nullptr
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int TK   = T * K;

    if constexpr (CLEAR_MASKS) {
        if (tid < 4) {
            g_w8c1_ver_mask[tid]   = 0ULL;
            g_w8c1_draft_mask[tid] = 0ULL;
        }
    }

    __shared__ uint32_t sh_tok_mask_lo[256];
    __shared__ uint32_t sh_tok_mask_hi[256];
    __shared__ int32_t  sh_cur[256];
    __shared__ int32_t  sh_warp_u[8];
    __shared__ int32_t  sh_warp_s[8];
    __shared__ int32_t  sh_warp_b0[8];
    __shared__ int32_t  sh_warp_b1[8];
    __shared__ int32_t  sh_warp_b2[8];
    __shared__ int32_t  sh_tot_b0;
    __shared__ int32_t  sh_tot_b1;

    sh_tok_mask_lo[tid] = 0u;
    sh_tok_mask_hi[tid] = 0u;
    __syncthreads();

    auto fast_div_k = [K](int idx) -> int {
        if (K == 8) return idx >> 3;
        if (K == 4) return idx >> 2;
        if (K == 6) return (idx * 10923) >> 16; // exact for all 0 <= idx <= 32765
        return idx / K;
    };

    int   e0 = 0, t0 = 0;
    float w0 = 0.0f;
    if (tid < TK) {
        e0 = raw_exp[tid];
        w0 = raw_w[tid];
        t0 = fast_div_k(tid);
        if (t0 < 32) atomicOr(&sh_tok_mask_lo[e0], 1u << t0);
        else         atomicOr(&sh_tok_mask_hi[e0], 1u << (t0 - 32));
    }
    int   e1 = 0, t1 = 0;
    float w1 = 0.0f;
    const int idx1 = tid + 256;
    if (idx1 < TK) {
        e1 = raw_exp[idx1];
        w1 = raw_w[idx1];
        t1 = fast_div_k(idx1);
        if (t1 < 32) atomicOr(&sh_tok_mask_lo[e1], 1u << t1);
        else         atomicOr(&sh_tok_mask_hi[e1], 1u << (t1 - 32));
    }
    __syncthreads();

    const int32_t  cnt         = (tid < E) ? (__popc(sh_tok_mask_lo[tid]) + __popc(sh_tok_mask_hi[tid])) : 0;
    const uint32_t active_mask = __ballot_sync(0xffffffffu, cnt > 0);
    const int32_t  warp_u_cnt  = __popc(active_mask);
    const int32_t  lane_u_off  = __popc(active_mask & ((1u << lane) - 1u));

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

    if (tid < TK) {
        const int rank0 = (t0 < 32)
            ? __popc(sh_tok_mask_lo[e0] & ((1u << t0) - 1u))
            : (__popc(sh_tok_mask_lo[e0]) + __popc(sh_tok_mask_hi[e0] & ((1u << (t0 - 32)) - 1u)));
        const int dst0    = sh_cur[e0] + rank0;
        tok_ids[dst0]      = t0;
        tok_weights[dst0]  = w0;
        tok_slot_map[tid]  = dst0;
    }
    if (idx1 < TK) {
        const int rank1 = (t1 < 32)
            ? __popc(sh_tok_mask_lo[e1] & ((1u << t1) - 1u))
            : (__popc(sh_tok_mask_lo[e1]) + __popc(sh_tok_mask_hi[e1] & ((1u << (t1 - 32)) - 1u)));
        const int dst1     = sh_cur[e1] + rank1;
        tok_ids[dst1]      = t1;
        tok_weights[dst1]  = w1;
        tok_slot_map[idx1] = dst1;
    }

    if (d_u_stats != nullptr) {
        __syncthreads();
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

// Track A A6: T=33..64 single-pass TM=32 router compaction (splits ONLY at cnt > 32 -> 0 reloads for cnt <= 32,
// 2x L2-shared tiles for cnt in 33..64 instead of 3-4x TM=16 tiles!)
template <bool CLEAR_MASKS>
__global__ __launch_bounds__(256, 1)
void router_compact_t64_from_raw_t32_1cta_kernel(
    const int32_t* __restrict__ raw_exp,      // [T * K]
    const float*   __restrict__ raw_w,        // [T * K]
    int32_t*       __restrict__ d_U_active,   // [1]
    int32_t*       __restrict__ active_exp,   // [max_U]
    int32_t*       __restrict__ tok_offsets,  // [max_U + 1]
    int32_t*       __restrict__ tok_ids,      // [T * K]
    float*         __restrict__ tok_weights,  // [T * K]
    int32_t*       __restrict__ tok_slot_map, // [T * K]
    int T, int K, int E,
    int32_t* __restrict__ d_u_stats = nullptr,
    int split_eff = 0,
    int32_t* __restrict__ tile_exp   = nullptr,
    int32_t* __restrict__ tile_m_off = nullptr,
    int32_t* __restrict__ tile_m_len = nullptr,
    int32_t* __restrict__ d_n_tiles  = nullptr
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int TK   = T * K;

    if constexpr (CLEAR_MASKS) {
        if (tid < 4) {
            g_w8c1_ver_mask[tid]   = 0ULL;
            g_w8c1_draft_mask[tid] = 0ULL;
        }
    }

    __shared__ uint32_t sh_tok_mask_lo[256];
    __shared__ uint32_t sh_tok_mask_hi[256];
    __shared__ int32_t  sh_cur[256];
    __shared__ int32_t  sh_warp_u[8];
    __shared__ int32_t  sh_warp_s[8];
    __shared__ int32_t  sh_warp_b0[8];
    __shared__ int32_t  sh_warp_b1[8];
    __shared__ int32_t  sh_warp_b2[8];
    __shared__ int32_t  sh_tot_b0;
    __shared__ int32_t  sh_tot_b1;

    sh_tok_mask_lo[tid] = 0u;
    sh_tok_mask_hi[tid] = 0u;
    __syncthreads();

    auto fast_div_k = [K](int idx) -> int {
        if (K == 8) return idx >> 3;
        if (K == 4) return idx >> 2;
        if (K == 6) return (idx * 10923) >> 16;
        return idx / K;
    };

    int   e0 = 0, t0 = 0;
    float w0 = 0.0f;
    if (tid < TK) {
        e0 = raw_exp[tid];
        w0 = raw_w[tid];
        t0 = fast_div_k(tid);
        if (t0 < 32) atomicOr(&sh_tok_mask_lo[e0], 1u << t0);
        else         atomicOr(&sh_tok_mask_hi[e0], 1u << (t0 - 32));
    }
    int   e1 = 0, t1 = 0;
    float w1 = 0.0f;
    const int idx1 = tid + 256;
    if (idx1 < TK) {
        e1 = raw_exp[idx1];
        w1 = raw_w[idx1];
        t1 = fast_div_k(idx1);
        if (t1 < 32) atomicOr(&sh_tok_mask_lo[e1], 1u << t1);
        else         atomicOr(&sh_tok_mask_hi[e1], 1u << (t1 - 32));
    }
    __syncthreads();

    const int32_t  cnt         = (tid < E) ? (__popc(sh_tok_mask_lo[tid]) + __popc(sh_tok_mask_hi[tid])) : 0;
    const uint32_t active_mask = __ballot_sync(0xffffffffu, cnt > 0);
    const int32_t  warp_u_cnt  = __popc(active_mask);
    const int32_t  lane_u_off  = __popc(active_mask & ((1u << lane) - 1u));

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
        t_b0 = (cnt > 32) ? ((cnt + 31) >> 5) : 0;
        int32_t scan_b0 = t_b0;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, scan_b0, o);
            if (lane >= o) scan_b0 += up;
        }
        lane_b0_off = scan_b0 - t_b0;
        const uint32_t m_b1 = __ballot_sync(0xffffffffu, cnt > 16 && cnt <= 32);
        const uint32_t m_b2 = __ballot_sync(0xffffffffu, cnt > 0 && cnt <= 16);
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
            if (cnt > 32) {
                const int32_t tb = sh_warp_b0[warp] + lane_b0_off;
                for (int32_t k = 0; k < t_b0; ++k) {
                    const int32_t ms  = k << 5;
                    const int32_t rem = cnt - ms;
                    tile_exp[tb + k]   = tid;
                    tile_m_off[tb + k] = s_off + ms;
                    tile_m_len[tb + k] = ((rem < 32) ? rem : 32) | 0x10000;
                }
            } else if (cnt > 16) {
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

    if (tid < TK) {
        const int rank0 = (t0 < 32)
            ? __popc(sh_tok_mask_lo[e0] & ((1u << t0) - 1u))
            : (__popc(sh_tok_mask_lo[e0]) + __popc(sh_tok_mask_hi[e0] & ((1u << (t0 - 32)) - 1u)));
        const int dst0    = sh_cur[e0] + rank0;
        tok_ids[dst0]      = t0;
        tok_weights[dst0]  = w0;
        tok_slot_map[tid]  = dst0;
    }
    if (idx1 < TK) {
        const int rank1 = (t1 < 32)
            ? __popc(sh_tok_mask_lo[e1] & ((1u << t1) - 1u))
            : (__popc(sh_tok_mask_lo[e1]) + __popc(sh_tok_mask_hi[e1] & ((1u << (t1 - 32)) - 1u)));
        const int dst1     = sh_cur[e1] + rank1;
        tok_ids[dst1]      = t1;
        tok_weights[dst1]  = w1;
        tok_slot_map[idx1] = dst1;
    }

    if (d_u_stats != nullptr) {
        __syncthreads();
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

inline void launch_router_topk_reuse_parallel_t64(
    const float* logits_scratch,
    int32_t* raw_exp_scratch,
    float*   raw_w_scratch,
    int32_t* d_U_active,
    int32_t* active_exp,
    int32_t* tok_offsets,
    int32_t* tok_ids,
    float*   tok_weights,
    int32_t* tok_slot_map,
    int T, int K, int E,
    int reuse_split_T,
    int draft_shared_topk,
    int32_t* d_u_stats,
    int stats_split_T,
    int copy_row0_to_t,
    cudaStream_t stream = nullptr,
    const MoeSplitMTileTable* splitm = nullptr,
    int* wrote_tile_m_out = nullptr
) {
    const bool reuse_on  = (reuse_split_T > 0 && reuse_split_T < T);
    const int  split_eff = (stats_split_T > 0 && stats_split_T < T) ? stats_split_T
                         : (reuse_on ? reuse_split_T : T);
    const bool use_sm    = (splitm != nullptr && splitm->valid());
    const bool use_t32   = (use_sm && splitm->tile_m == 32);
    int32_t* t_exp = use_sm ? splitm->tile_exp   : nullptr;
    int32_t* t_off = use_sm ? splitm->tile_m_off : nullptr;
    int32_t* t_len = use_sm ? splitm->tile_m_len : nullptr;
    int32_t* t_cnt = use_sm ? splitm->d_n_tiles  : nullptr;
    if (reuse_on) {
        router_ver_topk_reuse_parallel_kernel<<<reuse_split_T, 32, 0, stream>>>(
            logits_scratch, raw_exp_scratch, raw_w_scratch, T, K, E, reuse_split_T, copy_row0_to_t);
        const int draft_start = (copy_row0_to_t == reuse_split_T) ? (reuse_split_T + 1) : reuse_split_T;
        const int n_draft     = T - draft_start;
        if (n_draft > 0) {
            if (draft_shared_topk > 0) {
                router_draft_pool_select_parallel_kernel<<<n_draft, 32, 0, stream>>>(
                    logits_scratch, T, E, draft_start, draft_shared_topk);
                router_draft_reuse_topk_parallel_kernel<true><<<n_draft, 32, 0, stream>>>(
                    logits_scratch, raw_exp_scratch, raw_w_scratch, T, K, E, draft_start);
            } else {
                router_draft_reuse_topk_parallel_kernel<false><<<n_draft, 32, 0, stream>>>(
                    logits_scratch, raw_exp_scratch, raw_w_scratch, T, K, E, draft_start);
            }
        }
        if (use_t32) {
            router_compact_t64_from_raw_t32_1cta_kernel<true><<<1, 256, 0, stream>>>(
                raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map, T, K, E, d_u_stats, split_eff,
                t_exp, t_off, t_len, t_cnt);
        } else {
            router_compact_t64_from_raw_1cta_kernel<true><<<1, 256, 0, stream>>>(
                raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map, T, K, E, d_u_stats, split_eff,
                t_exp, t_off, t_len, t_cnt);
        }
    } else {
        router_topk_per_tok_parallel_kernel<<<T, 32, 0, stream>>>(
            logits_scratch, raw_exp_scratch, raw_w_scratch, T, K, E);
        if (use_t32) {
            router_compact_t64_from_raw_t32_1cta_kernel<false><<<1, 256, 0, stream>>>(
                raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map, T, K, E, d_u_stats, split_eff,
                t_exp, t_off, t_len, t_cnt);
        } else {
            router_compact_t64_from_raw_1cta_kernel<false><<<1, 256, 0, stream>>>(
                raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map, T, K, E, d_u_stats, split_eff,
                t_exp, t_off, t_len, t_cnt);
        }
    }
    if (wrote_tile_m_out != nullptr) *wrote_tile_m_out = use_sm ? (use_t32 ? 32 : 16) : 0;
}

// ============================================================================
// Wave 9B Cut #3a (WT-9B): 1-CTA 512-Thread (16-Warp) Fused DualLane Verifier-Reuse Router!
//   Collapses `ver_topk + [draft_pool_select] + draft_reuse_topk + compact_t64 + LJF Split-M tiles`
//   into ONE single launch (cutting DualLane router from 4 -> 2 launches = -80 graph barriers / 40L!).
//   - Warps 0..15 process verifier rows 0..T_ver-1 in parallel -> SMEM `sh_ver_mask[8]` (0 global atomics!)
//   - Optional `USE_DRAFT_POOL` computes pooled draft top-k strictly in SMEM (0 global atomics/turnstile!)
//   - Warps 0..14 process draft rows in parallel strictly within `sh_ver_mask` -> GUARANTEED 0.00 extra experts!
//   - Threads 0..255 build CSR + optional 3-bucket LJF Split-M tile table; all 512 threads scatter in 1 step!
//   - 100% CUDA-Graph capturable, 0-ULP exact vs baseline, 0 B stack, 0 B spills!
// ============================================================================
template <bool USE_DRAFT_POOL>
__global__ __launch_bounds__(512, 1)
void router_duallane_reuse_fused_1cta_kernel(
    const float* __restrict__ logits,        // [T, E] FP32 (L2-hot!)
    int32_t*     __restrict__ raw_exp,       // [T * K] (optional)
    float*       __restrict__ raw_w,         // [T * K] (optional)
    int32_t*     __restrict__ d_U_active,    // [1]
    int32_t*     __restrict__ active_exp,    // [max_U]
    int32_t*     __restrict__ tok_offsets,   // [max_U + 1]
    int32_t*     __restrict__ tok_ids,       // [T * K]
    float*       __restrict__ tok_weights,   // [T * K]
    int32_t*     __restrict__ tok_slot_map,  // [T * K] (optional)
    int T, int K, int E,
    int reuse_split_T,
    int draft_shared_topk,
    int copy_row0_to_t,
    int32_t*     __restrict__ d_u_stats,     // optional [3]: {U_ver, U_tot, U_extra}
    int split_eff,
    int32_t*     __restrict__ tile_exp,      // optional Split-M LJF tile table
    int32_t*     __restrict__ tile_m_off,
    int32_t*     __restrict__ tile_m_len,
    int32_t*     __restrict__ d_n_tiles
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..511 (16 warps)
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31
    const int TK   = T * K;

    __shared__ uint32_t sh_ver_mask[8];
    __shared__ uint32_t sh_drf_mask[USE_DRAFT_POOL ? 8 : 1];
    __shared__ float    sh_pool_score[USE_DRAFT_POOL ? 256 : 1];
    __shared__ int32_t  sh_raw_e[512];
    __shared__ float    sh_raw_w[512];
    __shared__ uint32_t sh_tok_mask_lo[256];
    __shared__ uint32_t sh_tok_mask_hi[256];
    __shared__ int32_t  sh_cur[256];
    __shared__ int32_t  sh_warp_u[8];
    __shared__ int32_t  sh_warp_s[8];
    __shared__ int32_t  sh_warp_b0[8];
    __shared__ int32_t  sh_warp_b1[8];
    __shared__ int32_t  sh_warp_b2[8];
    __shared__ int32_t  sh_tot_b0;
    __shared__ int32_t  sh_tot_b1;

    if (tid < 8) {
        sh_ver_mask[tid] = 0u;
        if constexpr (USE_DRAFT_POOL) sh_drf_mask[tid] = 0u;
    }
    if (tid < 256) {
        sh_tok_mask_lo[tid] = 0u;
        sh_tok_mask_hi[tid] = 0u;
        if constexpr (USE_DRAFT_POOL) sh_pool_score[tid] = 0.0f;
    }
    __syncthreads();

    // Phase 1: Verifier tokens [0, reuse_split_T) in parallel across 16 warps (1 token/warp for T_ver<=16!)
    for (int t = warp; t < reuse_split_T; t += 16) {
        const float* lrow = logits + static_cast<size_t>(t) * E;
        float vals[8];
        float mx = -1e30f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = lane + r * 32;
            const float lv = (e < E) ? lrow[e] : -1e30f;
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
        uint32_t my_mask = 0u;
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
            if ((be >> 5) == lane) {
                my_mask |= (1u << (be & 31));
            }
            w_sum += bv;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (lane + r * 32 == be) vals[r] = -2.0f;
            }
        }
        if (lane < 8 && my_mask != 0u) {
            atomicOr(&sh_ver_mask[lane], my_mask);
        }
        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const float cw    = my_w * inv_w;
            const int   idx   = t * K + lane;
            sh_raw_e[idx] = my_e;
            sh_raw_w[idx] = cw;
            if (raw_exp != nullptr) raw_exp[idx] = my_e;
            if (raw_w   != nullptr) raw_w[idx]   = cw;
            if (t < 32) atomicOr(&sh_tok_mask_lo[my_e], 1u << t);
            else        atomicOr(&sh_tok_mask_hi[my_e], 1u << (t - 32));
            if (t == 0 && copy_row0_to_t == reuse_split_T && copy_row0_to_t < T) {
                const int dup_idx = copy_row0_to_t * K + lane;
                sh_raw_e[dup_idx] = my_e;
                sh_raw_w[dup_idx] = cw;
                if (raw_exp != nullptr) raw_exp[dup_idx] = my_e;
                if (raw_w   != nullptr) raw_w[dup_idx]   = cw;
                if (copy_row0_to_t < 32) atomicOr(&sh_tok_mask_lo[my_e], 1u << copy_row0_to_t);
                else                     atomicOr(&sh_tok_mask_hi[my_e], 1u << (copy_row0_to_t - 32));
            }
        }
    }
    __syncthreads();

    const int draft_start = (copy_row0_to_t == reuse_split_T) ? (reuse_split_T + 1) : reuse_split_T;

    // Phase 2 (Optional): Pooled draft top-pool_k selection strictly inside sh_ver_mask (0 global atomics!)
    if constexpr (USE_DRAFT_POOL) {
        for (int t = draft_start + warp; t < T; t += 16) {
            const float* lrow = logits + static_cast<size_t>(t) * E;
            float vals[8];
            float mx = -3.402823466e+38f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int  e       = lane + r * 32;
                const bool allowed = (e < E) && (((sh_ver_mask[r] >> lane) & 1u) != 0u);
                float lv = -1e30f;
                if (allowed) {
                    lv = lrow[e];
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
                const bool allowed = (e < E) && (((sh_ver_mask[r] >> lane) & 1u) != 0u);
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
                const bool allowed = (e < E) && (((sh_ver_mask[r] >> lane) & 1u) != 0u);
                if (allowed) atomicAdd(&sh_pool_score[e], vals[r] * inv_s);
            }
        }
        __syncthreads();

        if (warp == 0) {
            float pvals[8];
            int avail = 0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t vm = sh_ver_mask[r];
                if (lane == 0) avail += __popc(vm);
                const int  e       = lane + r * 32;
                const bool allowed = (e < E) && (((vm >> lane) & 1u) != 0u);
                pvals[r] = allowed ? sh_pool_score[e] : -2.0f;
            }
            avail = __shfl_sync(0xffffffffu, avail, 0);
            const int pool_k = (draft_shared_topk < avail) ? draft_shared_topk : avail;
            uint32_t my_dmask = 0u;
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
                if ((be >> 5) == lane) {
                    my_dmask |= (1u << (be & 31));
                }
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (lane + r * 32 == be) pvals[r] = -2.0f;
                }
            }
            if (lane < 8) {
                sh_drf_mask[lane] = my_dmask;
            }
        }
        __syncthreads();
    }

    // Phase 3: Draft tokens [draft_start, T) masked strictly inside sh_ver_mask (or sh_drf_mask) in parallel!
    for (int t = draft_start + warp; t < T; t += 16) {
        const float* lrow = logits + static_cast<size_t>(t) * E;
        float vals[8];
        float mx = -3.402823466e+38f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int      e       = lane + r * 32;
            const uint32_t dm      = USE_DRAFT_POOL ? sh_drf_mask[r] : sh_ver_mask[r];
            const bool     in_pool = (e < E) && (((dm >> lane) & 1u) != 0u);
            float lv = -1e30f;
            if (in_pool) {
                lv = lrow[e];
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
            const int      e       = lane + r * 32;
            const uint32_t vm      = sh_ver_mask[r];
            const uint32_t dm      = USE_DRAFT_POOL ? sh_drf_mask[r] : vm;
            const bool     in_pool = (e < E) && (((dm >> lane) & 1u) != 0u);
            const bool     in_ver  = USE_DRAFT_POOL ? ((e < E) && (((vm >> lane) & 1u) != 0u)) : in_pool;
            const float    p       = in_pool ? __expf(vals[r] - mx) : 0.0f;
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
            const float cw    = my_w * inv_w;
            const int   idx   = t * K + lane;
            sh_raw_e[idx] = my_e;
            sh_raw_w[idx] = cw;
            if (raw_exp != nullptr) raw_exp[idx] = my_e;
            if (raw_w   != nullptr) raw_w[idx]   = cw;
            if (t < 32) atomicOr(&sh_tok_mask_lo[my_e], 1u << t);
            else        atomicOr(&sh_tok_mask_hi[my_e], 1u << (t - 32));
        }
    }
    __syncthreads();

    // Phase 4: CSR Compaction + Optional 3-Bucket LJF Split-M Tile Table!
    const bool emit_tiles = (d_n_tiles != nullptr);
    int32_t cnt = 0, lane_u_off = 0, lane_s_off = 0;
    int32_t t_b0 = 0, lane_b0_off = 0, lb1 = 0, lb2 = 0;

    if (tid < 256) {
        cnt = (tid < E) ? (__popc(sh_tok_mask_lo[tid]) + __popc(sh_tok_mask_hi[tid])) : 0;
        const uint32_t active_mask = __ballot_sync(0xffffffffu, cnt > 0);
        const int32_t  warp_u_cnt  = __popc(active_mask);
        lane_u_off                 = __popc(active_mask & ((1u << lane) - 1u));

        int32_t scan_c = cnt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, scan_c, o);
            if (lane >= o) scan_c += up;
        }
        lane_s_off = scan_c - cnt;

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

    if (tid < 256 && cnt > 0) {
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

    // All 512 threads scatter TK <= 512 pairs directly from SMEM in 1 step!
    if (tid < TK) {
        const int   e0 = sh_raw_e[tid];
        const float w0 = sh_raw_w[tid];
        const int   t0 = (K == 8) ? (tid >> 3) : ((K == 4) ? (tid >> 2) : ((K == 6) ? ((tid * 10923) >> 16) : (tid / K)));
        const int rank0 = (t0 < 32)
            ? __popc(sh_tok_mask_lo[e0] & ((1u << t0) - 1u))
            : (__popc(sh_tok_mask_lo[e0]) + __popc(sh_tok_mask_hi[e0] & ((1u << (t0 - 32)) - 1u)));
        const int dst0   = sh_cur[e0] + rank0;
        tok_ids[dst0]     = t0;
        tok_weights[dst0] = w0;
        if (tok_slot_map != nullptr) tok_slot_map[tid] = dst0;
    }

    if (d_u_stats != nullptr) {
        __syncthreads();
        if (tid < 256) {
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

inline void launch_router_duallane_reuse_fused_1cta(
    const float* logits_scratch,
    int32_t* raw_exp_scratch,
    float*   raw_w_scratch,
    int32_t* d_U_active,
    int32_t* active_exp,
    int32_t* tok_offsets,
    int32_t* tok_ids,
    float*   tok_weights,
    int32_t* tok_slot_map,
    int T, int K, int E,
    int reuse_split_T,
    int draft_shared_topk,
    int32_t* d_u_stats,
    int stats_split_T,
    int copy_row0_to_t,
    cudaStream_t stream = nullptr,
    const MoeSplitMTileTable* splitm = nullptr
) {
    const int  split_eff = (stats_split_T > 0 && stats_split_T < T) ? stats_split_T : reuse_split_T;
    const bool use_sm    = (splitm != nullptr && splitm->valid());
    int32_t* t_exp = use_sm ? splitm->tile_exp   : nullptr;
    int32_t* t_off = use_sm ? splitm->tile_m_off : nullptr;
    int32_t* t_len = use_sm ? splitm->tile_m_len : nullptr;
    int32_t* t_cnt = use_sm ? splitm->d_n_tiles  : nullptr;
    if (draft_shared_topk > 0) {
        router_duallane_reuse_fused_1cta_kernel<true><<<1, 512, 0, stream>>>(
            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
            tok_ids, tok_weights, tok_slot_map, T, K, E,
            reuse_split_T, draft_shared_topk, copy_row0_to_t, d_u_stats, split_eff,
            t_exp, t_off, t_len, t_cnt);
    } else {
        router_duallane_reuse_fused_1cta_kernel<false><<<1, 512, 0, stream>>>(
            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
            tok_ids, tok_weights, tok_slot_map, T, K, E,
            reuse_split_T, 0, copy_row0_to_t, d_u_stats, split_eff,
            t_exp, t_off, t_len, t_cnt);
    }
}

// 2b) Standalone 1-CTA (256-thread) Softmax + Top-K + O(1) Bitmask CSR Kernel (used when OPTC_W5B2_ROUTER_FUSED=0)
template <bool PRUNE_EN = false>
__global__ __launch_bounds__(256, 1)
void router_topk_sort_1cta_kernel(
    const float* __restrict__ logits,       // [T, E] FP32 (coalesced in L2!)
    int32_t*     __restrict__ raw_exp,      // [T * K] (optional)
    float*       __restrict__ raw_w,        // [T * K] (optional)
    int32_t*     __restrict__ d_U_active,   // [1]
    int32_t*     __restrict__ active_exp,   // [max_U]
    int32_t*     __restrict__ tok_offsets,  // [max_U + 1]
    int32_t*     __restrict__ tok_ids,      // [T * K]
    float*       __restrict__ tok_weights,  // [T * K]
    int32_t*     __restrict__ tok_slot_map, // [T * K]
    int T, int K, int E,
    int32_t*     __restrict__ tile_exp   = nullptr,
    int32_t*     __restrict__ tile_m_off = nullptr,
    int32_t*     __restrict__ tile_m_len = nullptr,
    int32_t*     __restrict__ d_n_tiles  = nullptr,
    float prune_topp = 1.0f, float prune_min_rel_w = 0.0f, int prune_min_k = 0
) {
    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t  sh_raw_e[32 * 8];
    __shared__ float    sh_raw_w[32 * 8];
    __shared__ uint32_t sh_tok_mask[256];
    __shared__ int32_t  sh_cur[256];
    __shared__ int32_t  sh_warp_u[8];
    __shared__ int32_t  sh_warp_s[8];
    __shared__ int32_t  sh_warp_b0[8];
    __shared__ int32_t  sh_warp_b1[8];
    __shared__ int32_t  sh_warp_b2[8];
    __shared__ int32_t  sh_tot_b0;
    __shared__ int32_t  sh_tot_b1;

    sh_tok_mask[tid] = 0u;
    __syncthreads();

    // 1) 8 warps process tokens t = warp, warp + 8, ... in parallel (scalar capture -> 0 spills!)
    for (int t = warp; t < T; t += 8) {
        const float* lrow = logits + static_cast<size_t>(t) * E;
        float vals[8];
        float mx = -1e30f;
        bool local_nonfinite = false;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int e = lane + r * 32;
            const float lv = (e < E) ? lrow[e] : -1e30f;
            if constexpr (PRUNE_EN) {
                if (e < E && !isfinite(lv)) local_nonfinite = true;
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
        if constexpr (PRUNE_EN) {
            const bool row_nonfinite = (__ballot_sync(0xffffffffu, local_nonfinite) != 0u);
            bool keep = false;
            float cw  = 0.0f;
            optc::tier_c::moe_prune_softmax_topk_warp(
                lane, my_w, w_sum, K, prune_topp, prune_min_rel_w, prune_min_k, row_nonfinite, keep, cw);
            if (lane < K) {
                const int idx = t * K + lane;
                if (keep) {
                    sh_raw_e[idx] = my_e;
                    sh_raw_w[idx] = cw;
                    if (raw_exp != nullptr) raw_exp[idx] = my_e;
                    if (raw_w   != nullptr) raw_w[idx]   = cw;
                    atomicOr(&sh_tok_mask[my_e], 1u << t);
                } else {
                    sh_raw_e[idx] = -1;
                    sh_raw_w[idx] = 0.0f;
                    if (raw_exp != nullptr) raw_exp[idx] = -1;
                    if (raw_w   != nullptr) raw_w[idx]   = 0.0f;
                }
            }
        } else {
            if (lane < K) {
                const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
                const int   idx   = t * K + lane;
                const float cw    = my_w * inv_w;
                sh_raw_e[idx]     = my_e;
                sh_raw_w[idx]     = cw;
                if (raw_exp != nullptr) raw_exp[idx] = my_e;
                if (raw_w   != nullptr) raw_w[idx]   = cw;
                atomicOr(&sh_tok_mask[my_e], 1u << t);
            }
        }
    }
    __syncthreads();

    // 2) O(1) `__popc` expert count + 8-warp ballot/scan CSR compaction (+ optional LJF Split-M tile table)
    const int32_t cnt = (tid < E) ? __popc(sh_tok_mask[tid]) : 0;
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
            if constexpr (PRUNE_EN) {
                if (ej < 0 || ej >= E) {
                    tok_slot_map[idx] = -1;
                } else {
                    const int rank = __popc(sh_tok_mask[ej] & ((1u << t) - 1u));
                    const int dst  = sh_cur[ej] + rank;
                    tok_ids[dst]      = t;
                    tok_weights[dst]  = sh_raw_w[idx];
                    tok_slot_map[idx] = dst;
                }
            } else {
                const int rank = __popc(sh_tok_mask[ej] & ((1u << t) - 1u));
                const int dst  = sh_cur[ej] + rank;
                tok_ids[dst]      = t;
                tok_weights[dst]  = sh_raw_w[idx];
                tok_slot_map[idx] = dst;
            }
        }
    }
}

// ============================================================================
// M2A-EMA: Causal EMA Sticky Router (`z_t = raw_t + gamma * ema_t`,
//          `ema_{t+1} = rho * ema_t + (1 - rho) * raw_t`, strictly causal!)
//   - Zero overhead & 0-bit diff when `ema == nullptr` or `ema->ema_state == nullptr`.
//   - Covers Prefill (arbitrary T), Decode T=1 (fused 1-launch turnstile), Linear Spec Verify,
//     Multi-Branch Spec Verify, Tree-16 Verify (0-spill SMEM), MoE-TiDAR, and 1-launch 40L Commit!
// ============================================================================

struct RouterCausalEmaArgs {
    float*         ema_state    = nullptr; // [E] per-layer FP32 streaming state (nullptr => disabled)
    float*         ema_spec_out = nullptr; // [T, E] per-layer read-only spec trace output (optional)
    const int32_t* parent_idx   = nullptr; // [T] topological tree parent (< i, or -1 for root); nullptr => linear/branches
    float          rho          = 0.0f;
    float          gamma        = 0.0f;
    int            branch_len   = 0;       // 0 or >= T => linear chain; > 0 && < T => B_br chains of length branch_len
    bool           update_state = true;    // true => update ema_state in-place; false => read-only on ema_state

    __host__ __device__ bool enabled() const noexcept { return ema_state != nullptr; }
};

// 1-CTA (256 threads = 1 thread/expert for E<=256) Causal EMA Scan for Prefill (T<=4096+), Decode, Linear & Multi-Branch Spec!
__global__ __launch_bounds__(256, 4)
void router_causal_ema_linear_kernel(
    float* __restrict__ logits,       // [T, E] FP32 in-place (raw -> z)
    float* __restrict__ ema_state,    // [E] FP32
    float* __restrict__ ema_spec_out, // [T, E] FP32 or nullptr
    float rho,
    float gamma,
    int T,
    int E,
    int branch_len,
    bool update_state
) {
    const int e = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (e >= E || T <= 0) return;

    const float omr  = 1.0f - rho;
    const float ema0 = ema_state[e];
    const int   blen = (branch_len > 0 && branch_len < T) ? branch_len : T;
    float ema  = ema0;
    int   step = 0;

    for (int t = 0; t < T; ++t) {
        if (step == 0) ema = ema0;
        const size_t idx = static_cast<size_t>(t) * E + e;
        const float  raw = logits[idx];
        logits[idx]      = fmaf(gamma, ema, raw);
        ema              = fmaf(rho, ema, omr * raw);
        if (ema_spec_out != nullptr) {
            ema_spec_out[idx] = ema;
        }
        if (++step == blen) step = 0;
    }
    if (update_state) {
        ema_state[e] = ema;
    }
}

// 1-CTA Split-K Reduce + Linear/Multi-Branch Causal EMA (used ONLY for split_k > 1, T <= 32, e.g. canonical TC / TiDAR!)
__global__ __launch_bounds__(256, 1)
void router_causal_ema_linear_splitk_kernel(
    float* __restrict__ logits,       // in: [T, E, SK] FP32; out: [T, E] FP32
    float* __restrict__ ema_state,    // [E] FP32
    float* __restrict__ ema_spec_out, // [T, E] FP32 or nullptr
    float rho,
    float gamma,
    int T,
    int E,
    int split_k,
    int branch_len,
    bool update_state
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int e   = static_cast<int>(blockIdx.x) * 256 + tid;
    __shared__ float sh_raw[32][256];

    if (e < E && T > 0 && T <= 32) {
        for (int t = 0; t < T; ++t) {
            const float* ep = logits + (static_cast<size_t>(t) * E + e) * split_k;
            float acc = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) acc += ep[sk];
            sh_raw[t][tid] = acc;
        }
    }
    __syncthreads();
    if (e >= E || T <= 0 || T > 32) return;

    const float omr  = 1.0f - rho;
    const float ema0 = ema_state[e];
    const int   blen = (branch_len > 0 && branch_len < T) ? branch_len : T;
    float ema  = ema0;
    int   step = 0;

    for (int t = 0; t < T; ++t) {
        if (step == 0) ema = ema0;
        const float  raw = sh_raw[t][tid];
        const size_t idx = static_cast<size_t>(t) * E + e;
        logits[idx]      = fmaf(gamma, ema, raw);
        ema              = fmaf(rho, ema, omr * raw);
        if (ema_spec_out != nullptr) {
            ema_spec_out[idx] = ema;
        }
        if (++step == blen) step = 0;
    }
    if (update_state) {
        ema_state[e] = ema;
    }
}

// 1-CTA Zero-Spill, Zero-Bank-Conflict Topological Tree Causal EMA (T <= 32, parent_idx[i] < i, READ-ONLY on ema_state!)
__global__ __launch_bounds__(256, 1)
void router_causal_ema_tree_kernel(
    float*         __restrict__ logits,       // in: [T, E] (or [T, E, SK] if split_k>1); out: [T, E] FP32
    const float*   __restrict__ ema_state,    // [E] FP32 (READ-ONLY!)
    float*         __restrict__ ema_spec_out, // [T, E] FP32 or nullptr
    const int32_t* __restrict__ parent_idx,   // [T] topological parent (< i, or -1 for root)
    float rho,
    float gamma,
    int T,
    int E,
    int split_k = 1
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int e   = static_cast<int>(blockIdx.x) * 256 + tid;
    __shared__ int32_t sh_parent[32];
    __shared__ float   sh_ema[32][256];

    if (tid < T && tid < 32) {
        sh_parent[tid] = parent_idx[tid];
    }
    if (split_k > 1 && e < E && T > 0 && T <= 32) {
        for (int i = 0; i < T; ++i) {
            const float* ep = logits + (static_cast<size_t>(i) * E + e) * split_k;
            float acc = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) acc += ep[sk];
            sh_ema[i][tid] = acc;
        }
    }
    __syncthreads();
    if (e >= E || T <= 0 || T > 32) return;

    const float omr  = 1.0f - rho;
    const float ema0 = ema_state[e];
    for (int i = 0; i < T; ++i) {
        const int    p      = sh_parent[i];
        const float  ema_in = (i == 0 || p < 0 || p >= i) ? ema0 : sh_ema[p][tid];
        const size_t idx    = static_cast<size_t>(i) * E + e;
        const float  raw    = (split_k > 1) ? sh_ema[i][tid] : logits[idx];
        const float  z      = fmaf(gamma, ema_in, raw);
        const float  ema_o  = fmaf(rho, ema_in, omr * raw);
        logits[idx]         = z;
        sh_ema[i][tid]      = ema_o;
        if (ema_spec_out != nullptr) {
            ema_spec_out[idx] = ema_o;
        }
    }
}

// Single-Launch All-Layer EMA State Commit (`L` CTAs x 256 threads = ~0.003 ms across 40L!)
__global__ __launch_bounds__(256, 4)
void router_causal_ema_commit_all_layers_kernel(
    float*       __restrict__ ema_state_all, // [L, E] FP32
    const float* __restrict__ ema_spec_all,  // [L, spec_T_cap, E] FP32
    int commit_slot,
    int spec_T_cap,
    int E
) {
    const int l = static_cast<int>(blockIdx.x);
    for (int e = static_cast<int>(threadIdx.x); e < E; e += static_cast<int>(blockDim.x)) {
        ema_state_all[static_cast<size_t>(l) * E + e] =
            ema_spec_all[(static_cast<size_t>(l) * spec_T_cap + commit_slot) * E + e];
    }
}

inline void launch_router_causal_ema_commit_all_layers(
    float* ema_state_all,
    const float* ema_spec_all,
    int commit_slot,
    int spec_T_cap,
    int n_layers,
    int E,
    cudaStream_t stream = nullptr
) {
    if (ema_state_all == nullptr || ema_spec_all == nullptr || n_layers <= 0 || E <= 0) return;
    if (commit_slot < 0 || commit_slot >= spec_T_cap) return;
    router_causal_ema_commit_all_layers_kernel<<<n_layers, 256, 0, stream>>>(
        ema_state_all, ema_spec_all, commit_slot, spec_T_cap, E);
}

inline void launch_router_causal_ema_apply(
    float* logits,
    const RouterCausalEmaArgs& ema,
    int T,
    int E,
    int split_k = 1,
    cudaStream_t stream = nullptr
) {
    if (!ema.enabled() || T <= 0 || E <= 0) return;
    const int grid = (E + 255) / 256;
    if (ema.parent_idx != nullptr && T <= 32) {
        router_causal_ema_tree_kernel<<<grid, 256, 0, stream>>>(
            logits, ema.ema_state, ema.ema_spec_out, ema.parent_idx,
            ema.rho, ema.gamma, T, E, split_k);
    } else if (split_k > 1 && T <= 32) {
        router_causal_ema_linear_splitk_kernel<<<grid, 256, 0, stream>>>(
            logits, ema.ema_state, ema.ema_spec_out,
            ema.rho, ema.gamma, T, E, split_k, ema.branch_len, ema.update_state);
    } else {
        router_causal_ema_linear_kernel<<<grid, 256, 0, stream>>>(
            logits, ema.ema_state, ema.ema_spec_out,
            ema.rho, ema.gamma, T, E, ema.branch_len, ema.update_state);
    }
}

// 1a-EMA) T == 1 Fused 1-Launch Turnstile Router with Inline Causal EMA (ZERO extra kernel launches, 0 spills!)
template <bool SORT_ACTIVE_EXP>
__global__ __launch_bounds__(256, 4)
void router_t1_ema_fused_turnstile_kernel(
    const __nv_bfloat16* __restrict__ X,            // [1, H] BF16 (L2-hot!)
    const __nv_bfloat16* __restrict__ W_gate,       // [E, H] BF16 (evict_first streaming!)
    float*               __restrict__ logits,       // [E] FP32
    float*               __restrict__ ema_state,    // [E] FP32
    float*               __restrict__ ema_spec_out, // [E] FP32 (optional when !update_state)
    int32_t*             __restrict__ raw_exp,      // [K] (optional)
    float*               __restrict__ raw_w,        // [K] (optional)
    int32_t*             __restrict__ d_U_active,   // [1]
    int32_t*             __restrict__ active_exp,   // [K]
    int32_t*             __restrict__ tok_offsets,  // [K + 1]
    int32_t*             __restrict__ tok_ids,      // [K]
    float*               __restrict__ tok_weights,  // [K]
    int32_t*             __restrict__ tok_slot_map, // [K]
    float rho, float gamma, bool update_state,
    int H, int E, int K
) {
    const int e0   = static_cast<int>(blockIdx.x) * 2;
    const int e1   = e0 + 1;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* wr0 = W_gate + static_cast<size_t>(e0) * H;
    const __nv_bfloat16* wr1 = W_gate + static_cast<size_t>(e1) * H;
    const uint64_t l2_pol    = optc_l2_evict_first_policy();

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (H == 2048) {
        const int i = tid * 8;
        const uint4 xraw  = *reinterpret_cast<const uint4*>(X + i);
        const uint4 w0raw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr0 + i), l2_pol);
        const uint4 w1raw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr1 + i), l2_pol);
        const auto* xv    = reinterpret_cast<const __nv_bfloat162*>(&xraw);
        const auto* w0v   = reinterpret_cast<const __nv_bfloat162*>(&w0raw);
        const auto* w1v   = reinterpret_cast<const __nv_bfloat162*>(&w1raw);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float2 xf  = __bfloat1622float2(xv[u]);
            const float2 w0f = __bfloat1622float2(w0v[u]);
            const float2 w1f = __bfloat1622float2(w1v[u]);
            acc0 = fmaf(xf.x, w0f.x, acc0);
            acc0 = fmaf(xf.y, w0f.y, acc0);
            acc1 = fmaf(xf.x, w1f.x, acc1);
            acc1 = fmaf(xf.y, w1f.y, acc1);
        }
    } else {
        for (int i = tid * 8; i < H; i += 2048) {
            const uint4 xraw  = *reinterpret_cast<const uint4*>(X + i);
            const uint4 w0raw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr0 + i), l2_pol);
            const uint4 w1raw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr1 + i), l2_pol);
            const auto* xv    = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            const auto* w0v   = reinterpret_cast<const __nv_bfloat162*>(&w0raw);
            const auto* w1v   = reinterpret_cast<const __nv_bfloat162*>(&w1raw);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 xf  = __bfloat1622float2(xv[u]);
                const float2 w0f = __bfloat1622float2(w0v[u]);
                const float2 w1f = __bfloat1622float2(w1v[u]);
                acc0 = fmaf(xf.x, w0f.x, acc0);
                acc0 = fmaf(xf.y, w0f.y, acc0);
                acc1 = fmaf(xf.x, w1f.x, acc1);
                acc1 = fmaf(xf.y, w1f.y, acc1);
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
    }

    __shared__ float sh_red[2][8];
    if (lane == 0) {
        sh_red[0][warp] = acc0;
        sh_red[1][warp] = acc1;
    }
    __syncthreads();

    if (warp != 0) return;

    float v0 = (lane < 8) ? sh_red[0][lane] : 0.0f;
    float v1 = (lane < 8) ? sh_red[1][lane] : 0.0f;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        v0 += __shfl_down_sync(0xffffffffu, v0, o);
        v1 += __shfl_down_sync(0xffffffffu, v1, o);
    }

    int is_last = 0;
    if (lane == 0) {
        const float omr = 1.0f - rho;
        const float s0  = ema_state[e0];
        const float s1  = ema_state[e1];
        logits[e0]      = fmaf(gamma, s0, v0);
        logits[e1]      = fmaf(gamma, s1, v1);
        const float n0  = fmaf(rho, s0, omr * v0);
        const float n1  = fmaf(rho, s1, omr * v1);
        if (update_state) {
            ema_state[e0] = n0;
            ema_state[e1] = n1;
        } else if (ema_spec_out != nullptr) {
            ema_spec_out[e0] = n0;
            ema_spec_out[e1] = n1;
        }
        __threadfence();
        const unsigned int done = atomicAdd(&g_w5b2_t1_done, 1u) + 1u;
        if (done == gridDim.x) {
            atomicExch(&g_w5b2_t1_done, 0u);
            is_last = 1;
        }
    }
    is_last = __shfl_sync(0xffffffffu, is_last, 0);
    if (!is_last) return;

    float vals[8];
    float mx = -1e30f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int e = lane + r * 32;
        const float lv = (e < E) ? w5b2_ldcg_f32(logits + e) : -1e30f;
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

    if constexpr (SORT_ACTIVE_EXP) {
        int rank = 0;
        for (int j = 0; j < K; ++j) {
            const int other_e = __shfl_sync(0xffffffffu, my_e, j);
            if (other_e < my_e) ++rank;
        }
        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const float cw    = my_w * inv_w;
            if (raw_exp != nullptr) raw_exp[lane] = my_e;
            if (raw_w   != nullptr) raw_w[lane]   = cw;
            active_exp[rank]   = my_e;
            tok_offsets[rank]  = rank;
            tok_ids[rank]      = 0;
            tok_weights[rank]  = cw;
            tok_slot_map[lane] = rank;
        }
    } else {
        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const float cw    = my_w * inv_w;
            if (raw_exp != nullptr) raw_exp[lane] = my_e;
            if (raw_w   != nullptr) raw_w[lane]   = cw;
            active_exp[lane]   = my_e;
            tok_offsets[lane]  = lane;
            tok_ids[lane]      = 0;
            tok_weights[lane]  = cw;
            tok_slot_map[lane] = lane;
        }
    }
    if (lane == 0) {
        *d_U_active    = K;
        tok_offsets[K] = K;
    }
}

inline void launch_router_topk_sort(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_gate,
    float*   logits_scratch, // [T, E] FP32 (reuses tiny 12 KB scratch!)
    int32_t* raw_exp_scratch,
    float*   raw_w_scratch,
    int32_t* d_U_active,
    int32_t* active_exp,
    int32_t* tok_offsets,
    int32_t* tok_ids,
    float*   tok_weights,
    int32_t* tok_slot_map,
    int T, int H, int E, int K, cudaStream_t stream = nullptr, bool force_tc_t1 = false,
    const RouterCausalEmaArgs* ema = nullptr,
    const MoeSplitMTileTable* splitm = nullptr,
    bool* wrote_splitm_out = nullptr,
    int* wrote_tile_m_out = nullptr,
    const optc::tier_c::MoeRouterPruneConfig* prune = nullptr
) {
    if (wrote_splitm_out != nullptr) *wrote_splitm_out = false;
    if (wrote_tile_m_out != nullptr) *wrote_tile_m_out = 0;
    const bool use_ema = (ema != nullptr && ema->enabled());
    const bool use_sm  = (splitm != nullptr && splitm->valid());
    const bool use_t32 = (use_sm && splitm->tile_m == 32);
    const bool prune_active = (prune != nullptr && prune->active_for(T, K));
    const float p_topp = prune_active ? prune->topp : 1.0f;
    const float p_rel  = prune_active ? prune->min_rel_w : 0.0f;
    const int   p_mink = prune_active ? prune->effective_min_k(K) : K;
    int32_t* t_exp = use_sm ? splitm->tile_exp   : nullptr;
    int32_t* t_off = use_sm ? splitm->tile_m_off : nullptr;
    int32_t* t_len = use_sm ? splitm->tile_m_len : nullptr;
    int32_t* t_cnt = use_sm ? splitm->d_n_tiles  : nullptr;
    // Wave 5B2 (WT-5B2): sm_120a Fused Turnstile / BF16 TC Router (auto-disabled under canonical_prefix_invariant!)
    if (!force_tc_t1 && optc_use_w5b2_router()) {
        if (T == 1 && E > 0 && E <= 256 && (E % 2 == 0) && H > 0 && (H % 8 == 0) && K > 0 && K <= 8 && E >= K) {
            if (!use_ema) {
                if (prune_active) {
                    if (optc_use_w5b2_router_fused()) {
                        router_t1_fused_turnstile_kernel<true, true><<<E / 2, 256, 0, stream>>>(
                            X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                            tok_offsets, tok_ids, tok_weights, tok_slot_map, H, E, K,
                            p_topp, p_rel, p_mink);
                    } else {
                        router_t1_gemv_128cta_kernel<<<E / 2, 256, 0, stream>>>(X, W_gate, logits_scratch, H, E);
                        router_topk_sort_1cta_kernel<true><<<1, 256, 0, stream>>>(
                            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                            tok_ids, tok_weights, tok_slot_map, 1, K, E, t_exp, t_off, t_len, t_cnt,
                            p_topp, p_rel, p_mink);
                        if (wrote_splitm_out != nullptr) *wrote_splitm_out = use_sm;
                        if (wrote_tile_m_out != nullptr) *wrote_tile_m_out = use_sm ? 16 : 0;
                    }
                    return;
                }
                if (optc_use_w5b2_router_fused()) {
                    if (optc_qwen4_moe_router_opt() && H == 2048) {
                        router_t1_fused_turnstile_qwen4_256cta_kernel<true><<<E, 128, 0, stream>>>(
                            X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                            tok_offsets, tok_ids, tok_weights, tok_slot_map, H, E, K);
                    } else if (optc_router_t1_u1() && H == 2048) {
                        router_t1_fused_turnstile_u1_kernel<true><<<E / 2, 256, 0, stream>>>(
                            X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                            tok_offsets, tok_ids, tok_weights, tok_slot_map, H, E, K);
                    } else {
                        router_t1_fused_turnstile_kernel<true, false><<<E / 2, 256, 0, stream>>>(
                            X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                            tok_offsets, tok_ids, tok_weights, tok_slot_map, H, E, K);
                    }
                } else {
                    router_t1_gemv_128cta_kernel<<<E / 2, 256, 0, stream>>>(X, W_gate, logits_scratch, H, E);
                    router_topk_sort_1cta_kernel<false><<<1, 256, 0, stream>>>(
                        logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                        tok_ids, tok_weights, tok_slot_map, 1, K, E, t_exp, t_off, t_len, t_cnt);
                    if (wrote_splitm_out != nullptr) *wrote_splitm_out = use_sm;
                    if (wrote_tile_m_out != nullptr) *wrote_tile_m_out = use_sm ? 16 : 0;
                }
            } else {
                if (optc_use_w5b2_router_fused() && !prune_active) {
                    router_t1_ema_fused_turnstile_kernel<true><<<E / 2, 256, 0, stream>>>(
                        X, W_gate, logits_scratch, ema->ema_state, ema->ema_spec_out,
                        raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                        tok_offsets, tok_ids, tok_weights, tok_slot_map,
                        ema->rho, ema->gamma, ema->update_state, H, E, K);
                } else {
                    router_t1_gemv_128cta_kernel<<<E / 2, 256, 0, stream>>>(X, W_gate, logits_scratch, H, E);
                    launch_router_causal_ema_apply(logits_scratch, *ema, 1, E, 1, stream);
                    if (prune_active) {
                        router_topk_sort_1cta_kernel<true><<<1, 256, 0, stream>>>(
                            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                            tok_ids, tok_weights, tok_slot_map, 1, K, E, t_exp, t_off, t_len, t_cnt,
                            p_topp, p_rel, p_mink);
                    } else {
                        router_topk_sort_1cta_kernel<false><<<1, 256, 0, stream>>>(
                            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                            tok_ids, tok_weights, tok_slot_map, 1, K, E, t_exp, t_off, t_len, t_cnt);
                    }
                    if (wrote_splitm_out != nullptr) *wrote_splitm_out = use_sm;
                    if (wrote_tile_m_out != nullptr) *wrote_tile_m_out = use_sm ? 16 : 0;
                }
            }
            return;
        }
        if (T >= 2 && T <= 16 && !use_ema && !use_sm && !prune_active && optc_csr_router_t16_v2_enabled() &&
            E > 0 && E <= 256 && (E % 16 == 0) && H == 2048 && K > 0 && K <= 8 && E >= K) {
            const dim3 grid_v2(static_cast<unsigned int>(E / 16), 4u);
            if (T <= 8) {
                router_t8_fused_tc_sk4_ldg256_v2_kernel<<<grid_v2, 256, 0, stream>>>(
                    X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                    tok_offsets, tok_ids, tok_weights, tok_slot_map, T, H, E, K);
            } else {
                router_t16_fused_tc_sk4_v2_kernel<16><<<grid_v2, 512, 0, stream>>>(
                    X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                    tok_offsets, tok_ids, tok_weights, tok_slot_map, T, H, E, K);
            }
            return;
        }
        if (T >= 2 && T <= 32 && E > 0 && E <= 256 && (E % 8 == 0) && H >= 128 && (H % 128 == 0) && K > 0 && K <= 8 && E >= K) {
            const int n_k_tot = H >> 7;
            const int sk      = (n_k_tot >= 4) ? 4 : 1;
            const dim3 grid(static_cast<unsigned int>(E >> 3), static_cast<unsigned int>(sk));
            if (!use_ema && !use_sm && !prune_active && optc_use_w5b2_router_fused(false)) {
                if (T <= 16) {
                    router_gemm_tc_small_kernel<16, true><<<grid, 128, 0, stream>>>(
                        X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                        tok_offsets, tok_ids, tok_weights, tok_slot_map, T, H, E, K, sk);
                } else {
                    router_gemm_tc_small_kernel<32, true><<<grid, 128, 0, stream>>>(
                        X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                        tok_offsets, tok_ids, tok_weights, tok_slot_map, T, H, E, K, sk);
                }
            } else {
                if (T <= 16) {
                    router_gemm_tc_small_kernel<16, false><<<grid, 128, 0, stream>>>(
                        X, W_gate, logits_scratch, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, T, H, E, K, sk);
                } else {
                    router_gemm_tc_small_kernel<32, false><<<grid, 128, 0, stream>>>(
                        X, W_gate, logits_scratch, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, T, H, E, K, sk);
                }
                if (use_ema) {
                    launch_router_causal_ema_apply(logits_scratch, *ema, T, E, 1, stream);
                }
                if (optc_use_w8a2_moe() && T >= 16 && raw_exp_scratch != nullptr && raw_w_scratch != nullptr) {
                    if (prune_active) {
                        router_topk_per_tok_parallel_kernel<true><<<T, 32, 0, stream>>>(
                            logits_scratch, raw_exp_scratch, raw_w_scratch, T, K, E,
                            p_topp, p_rel, p_mink);
                        if (use_t32) {
                            router_compact_from_raw_t32_1cta_kernel<true><<<1, 256, 0, stream>>>(
                                raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                                tok_ids, tok_weights, tok_slot_map, T, K, E, t_exp, t_off, t_len, t_cnt);
                            if (wrote_tile_m_out != nullptr) *wrote_tile_m_out = 32;
                        } else {
                            router_compact_from_raw_1cta_kernel<true><<<1, 256, 0, stream>>>(
                                raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                                tok_ids, tok_weights, tok_slot_map, T, K, E, t_exp, t_off, t_len, t_cnt);
                            if (wrote_tile_m_out != nullptr) *wrote_tile_m_out = use_sm ? 16 : 0;
                        }
                    } else {
                        router_topk_per_tok_parallel_kernel<false><<<T, 32, 0, stream>>>(
                            logits_scratch, raw_exp_scratch, raw_w_scratch, T, K, E);
                        if (use_t32) {
                            router_compact_from_raw_t32_1cta_kernel<false><<<1, 256, 0, stream>>>(
                                raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                                tok_ids, tok_weights, tok_slot_map, T, K, E, t_exp, t_off, t_len, t_cnt);
                            if (wrote_tile_m_out != nullptr) *wrote_tile_m_out = 32;
                        } else {
                            router_compact_from_raw_1cta_kernel<false><<<1, 256, 0, stream>>>(
                                raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                                tok_ids, tok_weights, tok_slot_map, T, K, E, t_exp, t_off, t_len, t_cnt);
                            if (wrote_tile_m_out != nullptr) *wrote_tile_m_out = use_sm ? 16 : 0;
                        }
                    }
                } else {
                    if (prune_active) {
                        router_topk_sort_1cta_kernel<true><<<1, 256, 0, stream>>>(
                            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                            tok_ids, tok_weights, tok_slot_map, T, K, E, t_exp, t_off, t_len, t_cnt,
                            p_topp, p_rel, p_mink);
                    } else {
                        router_topk_sort_1cta_kernel<false><<<1, 256, 0, stream>>>(
                            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                            tok_ids, tok_weights, tok_slot_map, T, K, E, t_exp, t_off, t_len, t_cnt);
                    }
                    if (wrote_tile_m_out != nullptr) *wrote_tile_m_out = use_sm ? 16 : 0;
                }
                if (wrote_splitm_out != nullptr) *wrote_splitm_out = use_sm;
            }
            return;
        }
    }

    // Fast Blackwell m16n8k16 Tensor-Core Split-K path for T=2..8 (or T=1..8 in canonical mode; H=2048 SK=8, Flash-Next H=2560 SK=10)!
    // Partials [T, E, SK] are combined in-register directly inside router_softmax_topk_compact_kernel (0 extra launches!).
    const int min_t = force_tc_t1 ? 1 : 2;
    if (!prune_active && T >= min_t && T <= 32 && (E % 16 == 0) && (H % 256 == 0) && H >= 2048 && H <= 2560) {
        const int sk = H / 256;
        if (T <= 8) {
            router_gate_tc_v3_splitk_kernel<8><<<dim3(E / 16, sk), 256, 0, stream>>>(X, W_gate, logits_scratch, H, E, sk, T);
        } else if (T <= 16) {
            router_gate_tc_v3_splitk_kernel<16><<<dim3(E / 16, sk), 256, 0, stream>>>(X, W_gate, logits_scratch, H, E, sk, T);
        } else {
            router_gate_tc_v3_splitk_kernel<32><<<dim3(E / 16, sk), 256, 0, stream>>>(X, W_gate, logits_scratch, H, E, sk, T);
        }
        if (use_ema) {
            launch_router_causal_ema_apply(logits_scratch, *ema, T, E, sk, stream);
            router_softmax_topk_compact_kernel<<<1, 256, 0, stream>>>(
                logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map, T, K, E, 1);
        } else {
            router_softmax_topk_compact_kernel<<<1, 256, 0, stream>>>(
                logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map, T, K, E, sk);
        }
        return;
    }

    const int blocks = (E + 1) / 2; // 128 CTAs x 2 warps/CTA = 256 experts!
    auto run_chunk = [&](int off, int c) {
        const __nv_bfloat16* xp = X + static_cast<size_t>(off) * H;
        float* lp = logits_scratch + static_cast<size_t>(off) * E;
        if (c == 1)      router_gate_gemv_tiled_kernel<1><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
        else if (c == 2) router_gate_gemv_tiled_kernel<2><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
        else if (c == 4) router_gate_gemv_tiled_kernel<4><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
        else if (c == 8) router_gate_gemv_tiled_kernel<8><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
    };
    if (T == 1)      run_chunk(0, 1);
    else if (T == 2) run_chunk(0, 2);
    else if (T == 4) run_chunk(0, 4);
    else if (T == 8) run_chunk(0, 8);
    else {
        int off = 0;
        while (off < T) {
            int rem = T - off;
            int c = (rem >= 8) ? 8 : ((rem >= 4) ? 4 : ((rem >= 2) ? 2 : 1));
            run_chunk(off, c);
            off += c;
        }
    }
    if (use_ema) {
        launch_router_causal_ema_apply(logits_scratch, *ema, T, E, 1, stream);
    }
    if (prune_active && T <= 32 && E <= 256 && K <= 8) {
        router_topk_sort_1cta_kernel<true><<<1, 256, 0, stream>>>(
            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
            tok_ids, tok_weights, tok_slot_map, T, K, E, t_exp, t_off, t_len, t_cnt,
            p_topp, p_rel, p_mink);
        if (wrote_splitm_out != nullptr) *wrote_splitm_out = use_sm;
        if (wrote_tile_m_out != nullptr) *wrote_tile_m_out = use_sm ? 16 : 0;
    } else {
        if (prune_active) {
            std::fprintf(stderr,
                "[OPTC-WARN] launch_router_topk_sort: prune_active unsupported on compact fallback "
                "(T=%d, E=%d, K=%d); running unpruned fail-closed.\n",
                T, E, K);
            assert(!prune_active && "launch_router_topk_sort: prune_active hit unsupported compact fallback");
        }
        router_softmax_topk_compact_kernel<<<1, 256, 0, stream>>>(
            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
            tok_ids, tok_weights, tok_slot_map, T, K, E, 1);
    }
}

// ============================================================================
// Wave 3B (WT-3B2): Zero-Extra-HBM Asymmetric MoE-TiDAR `U_verify`-Restricted Router
//   - Supports T_tot = T_ver + T_msk <= 32, E <= 256, K <= 8 (fully CUDA-Graph capturable, 0 spills!)
//   - Phase 1: Prefix verify tokens `t in [0 .. T_ver - 1]` run 100% unmodified exact Top-K softmax
//              (0-ULP bit-exact vs `launch_router_topk_sort(T=T_ver)`!) and populate the 256-bit SMEM
//              bitmask `sh_u_mask[8]` = U_verify = union_{t < T_ver} TopK(t).
//   - Phase 2: `[MASK]` block-diffusion draft tokens `t in [T_ver .. T_tot - 1]` restrict logits to
//              `e in U_verify` (`-inf` outside U_verify) before softmax + Top-K + weight renormalization.
//   - Phase 3: Parallel 256-thread CSR compaction over all `T_tot * K` slots.
//   - GUARANTEED INVARIANT: `*d_U_active` and `active_exp[0..U-1]` for `T_tot` are IDENTICAL to `T_ver` alone!
// ============================================================================
__global__ __launch_bounds__(256, 1)
void router_softmax_topk_tidar_compact_kernel(
    const float* __restrict__ logits,         // [T_tot, E, split_k] FP32
    int32_t* __restrict__ raw_exp,            // [T_tot * K]
    float*   __restrict__ raw_w,              // [T_tot * K]
    int32_t* __restrict__ d_U_active,         // [1]
    int32_t* __restrict__ active_exp,         // [max_U]
    int32_t* __restrict__ tok_offsets,        // [max_U + 1]
    int32_t* __restrict__ tok_ids,            // [T_tot * K]
    float*   __restrict__ tok_weights,        // [T_tot * K]
    int32_t* __restrict__ tok_slot_map,       // [T_tot * K]
    int T_ver,
    int T_tot,
    int K,
    int E,
    int split_k = 1
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ int32_t  sh_raw_e[32 * 8];
    __shared__ float    sh_raw_w[32 * 8];
    __shared__ int32_t  sh_cur[256];
    __shared__ uint32_t sh_u_mask[8];
    __shared__ int32_t  sh_warp_u[8];
    __shared__ int32_t  sh_warp_s[8];

    if (tid < 8) sh_u_mask[tid] = 0u;
    __syncthreads();

    // Clamp T_ver into [1..T_tot]; if T_ver <= 0 (degenerate), treat all tokens as unrestricted
    const int T_ver_eff = (T_ver <= 0 || T_ver > T_tot) ? T_tot : T_ver;

    // Phase 1: Exact unmodified Top-K softmax for prefix tokens t in [0 .. T_ver_eff - 1]
    for (int t = warp; t < T_ver_eff; t += 8) {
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

        // Scalar per-lane capture (lane == k) -> ZERO local array / stack spills!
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
            sh_raw_e[idx] = my_e;
            sh_raw_w[idx] = cw;
            raw_exp[idx]  = my_e;
            raw_w[idx]    = cw;
            atomicOr(&sh_u_mask[my_e >> 5], 1u << (my_e & 31));
        }
    }
    __syncthreads();

    // Phase 2: U_verify-restricted softmax + Top-K + renormalization for [MASK] tokens t in [T_ver_eff .. T_tot - 1]
    for (int t = T_ver_eff + warp; t < T_tot; t += 8) {
        const float* lrow = logits + static_cast<size_t>(t) * E * split_k;
        float vals[8];
        float mx = -3.402823466e+38f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int  e       = lane + r * 32;
            const bool allowed = (e < E) && (((sh_u_mask[r] >> lane) & 1u) != 0u);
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
            const bool allowed = (e < E) && (((sh_u_mask[r] >> lane) & 1u) != 0u);
            const float p = allowed ? __expf(vals[r] - mx) : 0.0f;
            // Disallowed experts receive -2.0f (< bv = -1.0f) so they can NEVER win even underflow ties!
            vals[r] = allowed ? p : -2.0f;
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
            sh_raw_e[idx] = my_e;
            sh_raw_w[idx] = cw;
            raw_exp[idx]  = my_e;
            raw_w[idx]    = cw;
        }
    }
    __syncthreads();

    // Phase 3: Parallel count per expert e = tid (0..255) + 8-warp ballot/scan CSR compaction
    const int total = T_tot * K;
    int32_t cnt = 0;
    if (tid < E) {
        for (int i = 0; i < total; ++i) {
            if (sh_raw_e[i] == tid) ++cnt;
        }
    }
    const uint32_t active_mask = __ballot_sync(0xffffffffu, cnt > 0);
    const int32_t  warp_u_cnt  = __popc(active_mask);
    const int32_t  lane_u_off  = __popc(active_mask & ((1u << lane) - 1u));

    int32_t scan_c = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, scan_c, o);
        if (lane >= o) scan_c += up;
    }
    const int32_t lane_s_off = scan_c - cnt;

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
    }
    __syncthreads();

    if (cnt > 0) {
        const int32_t u_idx = sh_warp_u[warp] + lane_u_off;
        const int32_t s_off = sh_warp_s[warp] + lane_s_off;
        active_exp[u_idx]   = tid;
        tok_offsets[u_idx]  = s_off;
        sh_cur[tid]         = s_off;
    }
    __syncthreads();

    // 100% Parallel Deterministic Scatter across all T_tot * K <= 256 slots
    for (int idx = tid; idx < total; idx += 256) {
        const int ej = sh_raw_e[idx];
        int rank = 0;
        for (int j = 0; j < idx; ++j) rank += (sh_raw_e[j] == ej);
        const int dst = sh_cur[ej] + rank;
        tok_ids[dst]      = idx / K;
        tok_weights[dst]  = sh_raw_w[idx];
        tok_slot_map[idx] = dst;
    }
}

inline void launch_router_topk_sort_tidar(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_gate,
    float*   logits_scratch, // [T_tot, E, SK] FP32 for TC Split-K (<= 32*256*10 floats), or [T_tot, E] for GEMV
    int32_t* raw_exp_scratch,// [T_tot * K]
    float*   raw_w_scratch,  // [T_tot * K]
    int32_t* d_U_active,     // [1]
    int32_t* active_exp,     // [E]
    int32_t* tok_offsets,    // [E + 1]
    int32_t* tok_ids,        // [T_tot * K]
    float*   tok_weights,    // [T_tot * K]
    int32_t* tok_slot_map,   // [T_tot * K]
    int T_ver, int T_tot, int H, int E, int K, cudaStream_t stream = nullptr,
    const RouterCausalEmaArgs* ema = nullptr
) {
    const bool use_ema = (ema != nullptr && ema->enabled());
    // Fast Blackwell m16n8k16 Tensor-Core Split-K path for T_tot in [2..32] (H=2048 SK=8, Flash-Next H=2560 SK=10).
    // Tokens [0..T_ver-1] execute 0-ULP bit-exact MMA + reduction matching launch_router_topk_sort(T=T_ver)!
    if (T_tot >= 2 && T_tot <= 32 && (E % 16 == 0) && (H % 256 == 0) && H >= 2048 && H <= 2560) {
        const int sk = H / 256;
        if (T_tot <= 8) {
            router_gate_tc_v3_splitk_kernel<8><<<dim3(E / 16, sk), 256, 0, stream>>>(X, W_gate, logits_scratch, H, E, sk, T_tot);
        } else if (T_tot <= 16) {
            router_gate_tc_v3_splitk_kernel<16><<<dim3(E / 16, sk), 256, 0, stream>>>(X, W_gate, logits_scratch, H, E, sk, T_tot);
        } else {
            router_gate_tc_v3_splitk_kernel<32><<<dim3(E / 16, sk), 256, 0, stream>>>(X, W_gate, logits_scratch, H, E, sk, T_tot);
        }
        if (use_ema) {
            launch_router_causal_ema_apply(logits_scratch, *ema, T_tot, E, sk, stream);
            router_softmax_topk_tidar_compact_kernel<<<1, 256, 0, stream>>>(
                logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map, T_ver, T_tot, K, E, 1);
        } else {
            router_softmax_topk_tidar_compact_kernel<<<1, 256, 0, stream>>>(
                logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map, T_ver, T_tot, K, E, sk);
        }
        return;
    }

    const int blocks = (E + 1) / 2;
    auto run_chunk = [&](int off, int c) {
        const __nv_bfloat16* xp = X + static_cast<size_t>(off) * H;
        float* lp = logits_scratch + static_cast<size_t>(off) * E;
        if (c == 1)      router_gate_gemv_tiled_kernel<1><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
        else if (c == 2) router_gate_gemv_tiled_kernel<2><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
        else if (c == 4) router_gate_gemv_tiled_kernel<4><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
        else if (c == 8) router_gate_gemv_tiled_kernel<8><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
    };
    int off = 0;
    while (off < T_tot) {
        const int rem = T_tot - off;
        const int c   = (rem >= 8) ? 8 : ((rem >= 4) ? 4 : ((rem >= 2) ? 2 : 1));
        run_chunk(off, c);
        off += c;
    }
    if (use_ema) {
        launch_router_causal_ema_apply(logits_scratch, *ema, T_tot, E, 1, stream);
    }
    router_softmax_topk_tidar_compact_kernel<<<1, 256, 0, stream>>>(
        logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
        tok_ids, tok_weights, tok_slot_map, T_ver, T_tot, K, E, 1);
}

// ============================================================================
// Wave 1 (W1-A) Fast T=1 Router:
//   - Stage A (`router_gate_gemv_t1_stream_kernel`): 1 warp/CTA x E CTAs (256 CTAs across all 170 SMs!),
//     `ldg_stream_u4` (L2::evict_first) on W_gate so 40 MB of gate weights never pollute L2; exact 0-ULP
//     FMA order matching `router_gate_gemv_tiled_kernel<1>`.
//   - Stage B (`router_softmax_topk_t1_fast_kernel`): 1-warp (32-thread), 0-SMEM, 0-sync, 0-spill softmax
//     + deterministic Top-K (exact tie-break `e < be`, renormalized weights) writing CSR outputs directly
//     (`active_exp[0..K-1]`, `tok_offsets={0..K}`, `tok_ids={0}`, `tok_weights`, `tok_slot_map={0..K-1}`,
//     `*d_U_active=K`) — eliminates the 256-thread CSR histogram/scan/scatter!
// ============================================================================
__global__ __launch_bounds__(32, 8)
void router_gate_gemv_t1_stream_kernel(
    const __nv_bfloat16* __restrict__ X,      // [1, H] BF16 (L2-hot!)
    const __nv_bfloat16* __restrict__ W_gate, // [E, H] BF16 (evict_first streaming!)
    float* __restrict__ logits,               // [E] FP32
    int H,
    int E
) {
    const int e = blockIdx.x;
    if (e >= E) return;
    const int lane = threadIdx.x;
    const __nv_bfloat16* wr = W_gate + static_cast<size_t>(e) * H;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float acc = 0.0f;
    for (int i = lane * 8; i < H; i += 256) {
        const uint4 wraw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr + i), l2_pol);
        const uint4 xraw = *reinterpret_cast<const uint4*>(X + i);
        const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
        float2 w0 = __bfloat1622float2(wv[0]);
        float2 w1 = __bfloat1622float2(wv[1]);
        float2 w2 = __bfloat1622float2(wv[2]);
        float2 w3 = __bfloat1622float2(wv[3]);
        float2 x0 = __bfloat1622float2(xv[0]);
        float2 x1 = __bfloat1622float2(xv[1]);
        float2 x2 = __bfloat1622float2(xv[2]);
        float2 x3 = __bfloat1622float2(xv[3]);
        acc = fmaf(x0.x, w0.x, acc);
        acc = fmaf(x0.y, w0.y, acc);
        acc = fmaf(x1.x, w1.x, acc);
        acc = fmaf(x1.y, w1.y, acc);
        acc = fmaf(x2.x, w2.x, acc);
        acc = fmaf(x2.y, w2.y, acc);
        acc = fmaf(x3.x, w3.x, acc);
        acc = fmaf(x3.y, w3.y, acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) logits[e] = acc;
}

template <bool PRUNE_EN = false>
__global__ __launch_bounds__(32, 1)
void router_softmax_topk_t1_fast_kernel(
    const float* __restrict__ logits,         // [E] FP32
    int32_t* __restrict__ raw_exp,            // [K] (optional, may be nullptr)
    float*   __restrict__ raw_w,              // [K] (optional, may be nullptr)
    int32_t* __restrict__ d_U_active,         // [1]
    int32_t* __restrict__ active_exp,         // [K]
    int32_t* __restrict__ tok_offsets,        // [K + 1]
    int32_t* __restrict__ tok_ids,            // [K]
    float*   __restrict__ tok_weights,        // [K]
    int32_t* __restrict__ tok_slot_map,       // [K]
    int K,
    int E,
    float prune_topp = 1.0f, float prune_min_rel_w = 0.0f, int prune_min_k = 0
) {
    const int lane = threadIdx.x; // 0..31 (single warp, 0 SMEM, 0 barriers, 0 spills!)
    float vals[8];
    float mx = -1e30f;
    bool local_nonfinite = false;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int e = lane + r * 32;
        const float lv = (e < E) ? logits[e] : -1e30f;
        if constexpr (PRUNE_EN) {
            if (e < E && !isfinite(lv)) local_nonfinite = true;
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

    int my_e = 0;
    float my_w = 0.0f;
    float w_sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bv = -1.0f;
        int be = 1000000;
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

    if constexpr (PRUNE_EN) {
        const bool row_nonfinite = (__ballot_sync(0xffffffffu, local_nonfinite) != 0u);
        bool keep = false;
        float cw  = 0.0f;
        optc::tier_c::moe_prune_softmax_topk_warp(
            lane, my_w, w_sum, K, prune_topp, prune_min_rel_w, prune_min_k, row_nonfinite, keep, cw);
        const uint32_t keep_mask = __ballot_sync(0xffffffffu, keep);
        const int k_keep = __popc(keep_mask);
        const int rank   = __popc(keep_mask & ((1u << lane) - 1u));
        if (lane < K) {
            if (keep) {
                if (raw_exp != nullptr) raw_exp[lane] = my_e;
                if (raw_w   != nullptr) raw_w[lane]   = cw;
                active_exp[rank]   = my_e;
                tok_offsets[rank]  = rank;
                tok_ids[rank]      = 0;
                tok_weights[rank]  = cw;
                tok_slot_map[lane] = rank;
            } else {
                if (raw_exp != nullptr) raw_exp[lane] = -1;
                if (raw_w   != nullptr) raw_w[lane]   = 0.0f;
                tok_slot_map[lane] = -1;
            }
        }
        if (lane == 0) {
            *d_U_active         = k_keep;
            tok_offsets[k_keep] = k_keep;
        }
    } else {
        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const float cw = my_w * inv_w;
            if (raw_exp != nullptr) raw_exp[lane] = my_e;
            if (raw_w   != nullptr) raw_w[lane]   = cw;
            active_exp[lane]   = my_e;
            tok_offsets[lane]  = lane;
            tok_ids[lane]      = 0;
            tok_weights[lane]  = cw;
            tok_slot_map[lane] = lane;
        }
        if (lane == 0) {
            *d_U_active    = K;
            tok_offsets[K] = K;
        }
    }
}

inline void launch_router_topk_sort_fast_t1(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_gate,
    float*   logits_scratch, // [E] FP32
    int32_t* raw_exp_scratch,// [K] (optional)
    float*   raw_w_scratch,  // [K] (optional)
    int32_t* d_U_active,     // [1]
    int32_t* active_exp,     // [K]
    int32_t* tok_offsets,    // [K + 1]
    int32_t* tok_ids,        // [K]
    float*   tok_weights,    // [K]
    int32_t* tok_slot_map,   // [K]
    int T, int H, int E, int K, cudaStream_t stream = nullptr,
    const RouterCausalEmaArgs* ema = nullptr,
    const optc::tier_c::MoeRouterPruneConfig* prune = nullptr
) {
    const bool use_ema      = (ema != nullptr && ema->enabled());
    const bool prune_active = (prune != nullptr && prune->active_for(T, K));
    const float p_topp = prune_active ? prune->topp : 1.0f;
    const float p_rel  = prune_active ? prune->min_rel_w : 0.0f;
    const int   p_mink = prune_active ? prune->effective_min_k(K) : K;
    if (T == 1 && E > 0 && E <= 256 && K > 0 && K <= 8 && (H % 8 == 0)) {
        if (optc_use_w5b2_router() && (E % 2 == 0) && E >= K) {
            if (!use_ema) {
                if (prune_active) {
                    if (optc_use_w5b2_router_fused()) {
                        router_t1_fused_turnstile_kernel<false, true><<<E / 2, 256, 0, stream>>>(
                            X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                            tok_offsets, tok_ids, tok_weights, tok_slot_map, H, E, K,
                            p_topp, p_rel, p_mink);
                    } else {
                        router_t1_gemv_128cta_kernel<<<E / 2, 256, 0, stream>>>(X, W_gate, logits_scratch, H, E);
                        router_softmax_topk_t1_fast_kernel<true><<<1, 32, 0, stream>>>(
                            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                            tok_ids, tok_weights, tok_slot_map, K, E, p_topp, p_rel, p_mink);
                    }
                    return;
                }
                if (optc_use_w5b2_router_fused()) {
                    if (optc_qwen4_moe_router_opt() && H == 2048) {
                        router_t1_fused_turnstile_qwen4_256cta_kernel<false><<<E, 128, 0, stream>>>(
                            X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                            tok_offsets, tok_ids, tok_weights, tok_slot_map, H, E, K);
                    } else if (optc_router_t1_u1() && H == 2048) {
                        router_t1_fused_turnstile_u1_kernel<false><<<E / 2, 256, 0, stream>>>(
                            X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                            tok_offsets, tok_ids, tok_weights, tok_slot_map, H, E, K);
                    } else {
                        router_t1_fused_turnstile_kernel<false, false><<<E / 2, 256, 0, stream>>>(
                            X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                            tok_offsets, tok_ids, tok_weights, tok_slot_map, H, E, K);
                    }
                } else {
                    router_t1_gemv_128cta_kernel<<<E / 2, 256, 0, stream>>>(X, W_gate, logits_scratch, H, E);
                    router_softmax_topk_t1_fast_kernel<false><<<1, 32, 0, stream>>>(
                        logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                        tok_ids, tok_weights, tok_slot_map, K, E);
                }
            } else {
                if (optc_use_w5b2_router_fused() && !prune_active) {
                    router_t1_ema_fused_turnstile_kernel<false><<<E / 2, 256, 0, stream>>>(
                        X, W_gate, logits_scratch, ema->ema_state, ema->ema_spec_out,
                        raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
                        tok_offsets, tok_ids, tok_weights, tok_slot_map,
                        ema->rho, ema->gamma, ema->update_state, H, E, K);
                } else {
                    router_t1_gemv_128cta_kernel<<<E / 2, 256, 0, stream>>>(X, W_gate, logits_scratch, H, E);
                    launch_router_causal_ema_apply(logits_scratch, *ema, 1, E, 1, stream);
                    if (prune_active) {
                        router_softmax_topk_t1_fast_kernel<true><<<1, 32, 0, stream>>>(
                            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                            tok_ids, tok_weights, tok_slot_map, K, E, p_topp, p_rel, p_mink);
                    } else {
                        router_softmax_topk_t1_fast_kernel<false><<<1, 32, 0, stream>>>(
                            logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                            tok_ids, tok_weights, tok_slot_map, K, E);
                    }
                }
            }
            return;
        }
        router_gate_gemv_t1_stream_kernel<<<E, 32, 0, stream>>>(X, W_gate, logits_scratch, H, E);
        if (use_ema) {
            launch_router_causal_ema_apply(logits_scratch, *ema, 1, E, 1, stream);
        }
        if (prune_active) {
            router_softmax_topk_t1_fast_kernel<true><<<1, 32, 0, stream>>>(
                logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map, K, E, p_topp, p_rel, p_mink);
        } else {
            router_softmax_topk_t1_fast_kernel<false><<<1, 32, 0, stream>>>(
                logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map, K, E);
        }
        return;
    }
    launch_router_topk_sort(
        X, W_gate, logits_scratch, raw_exp_scratch, raw_w_scratch, d_U_active, active_exp,
        tok_offsets, tok_ids, tok_weights, tok_slot_map, T, H, E, K, stream, false, ema,
        nullptr, nullptr, nullptr, prune);
}

// ============================================================================
// Large-T Prefill Router (`T > 12`, e.g. T=64..4096) for Rocket #5 Tensor-Core MoE!
// 100% GPU-resident, zero CPU sync, builds exact CSR arrays consumed by `moe_nvfp4_tc_prefill.cuh`.
// ============================================================================
__global__ void router_prefill_softmax_topk_count_kernel(
    const float* __restrict__ logits, // [T, E]
    int32_t* __restrict__ raw_exp,    // [T * K]
    float*   __restrict__ raw_w,      // [T * K]
    int32_t* __restrict__ exp_counts, // [E] (zeroed beforehand)
    int T, int K, int E
) {
    const int t    = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (t >= T) return;

    const float* lrow = logits + static_cast<size_t>(t) * E;
    float vals[8];
    float mx = -1e30f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int e = lane + r * 32;
        float lv = (e < E) ? lrow[e] : -1e30f;
        vals[r] = lv;
        mx = fmaxf(mx, lv);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

    float sum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int e = lane + r * 32;
        float p = (e < E) ? __expf(vals[r] - mx) : 0.0f;
        vals[r] = p;
        sum += p;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float inv_s = 1.0f / fmaxf(sum, 1e-12f);
    #pragma unroll
    for (int r = 0; r < 8; ++r) vals[r] *= inv_s;

    float w_sum = 0.0f;
    int chosen[8];
    float wv[8];
    for (int k = 0; k < K; ++k) {
        float bv = -1.0f;
        int be = 1000000;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int e = lane + r * 32;
            if (vals[r] > bv || (vals[r] == bv && e < be)) { bv = vals[r]; be = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oe   = __shfl_xor_sync(0xffffffffu, be, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        chosen[k] = be;
        wv[k] = bv;
        w_sum += bv;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (lane + r * 32 == be) vals[r] = -2.0f;
        }
    }
    if (lane == 0) {
        const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
        for (int k = 0; k < K; ++k) {
            raw_exp[t * K + k] = chosen[k];
            raw_w[t * K + k]   = wv[k] * inv_w;
            atomicAdd(&exp_counts[chosen[k]], 1);
        }
    }
}

__global__ void router_prefill_prefix_sum_kernel(
    int32_t* __restrict__ exp_counts,       // [E] (read and reset to 0 for next layer!)
    int32_t* __restrict__ d_U_active,       // [1]
    int32_t* __restrict__ active_exp,       // [E]
    int32_t* __restrict__ tok_offsets,      // [E + 1]
    int32_t* __restrict__ exp_cursor,       // [E]
    int E
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t cnt = (tid < E) ? exp_counts[tid] : 0;
    if (tid < E) exp_counts[tid] = 0;

    const uint32_t mask = __ballot_sync(0xffffffffu, cnt > 0);
    const int32_t wu_cnt = __popc(mask);
    const int32_t lu_off = __popc(mask & ((1u << lane) - 1u));

    int32_t scan_c = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int32_t up = __shfl_up_sync(0xffffffffu, scan_c, o);
        if (lane >= o) scan_c += up;
    }
    const int32_t ls_off = scan_c - cnt;

    __shared__ int32_t sh_wu[8], sh_ws[8];
    if (lane == 31) { sh_wu[warp] = wu_cnt; sh_ws[warp] = scan_c; }
    __syncthreads();
    if (warp == 0) {
        int32_t wu = (lane < 8) ? sh_wu[lane] : 0;
        int32_t ws = (lane < 8) ? sh_ws[lane] : 0;
        int32_t wus = wu, wss = ws;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            int32_t uu = __shfl_up_sync(0xffffffffu, wus, o);
            int32_t us = __shfl_up_sync(0xffffffffu, wss, o);
            if (lane >= o) { wus += uu; wss += us; }
        }
        if (lane < 8) { sh_wu[lane] = wus - wu; sh_ws[lane] = wss - ws; }
        if (lane == 7) { *d_U_active = wus; tok_offsets[wus] = wss; }
    }
    __syncthreads();
    if (tid < E) {
        const int32_t s_off = sh_ws[warp] + ls_off;
        exp_cursor[tid] = s_off;
        if (cnt > 0) {
            const int32_t u_idx = sh_wu[warp] + lu_off;
            active_exp[u_idx] = tid;
            tok_offsets[u_idx] = s_off;
        }
    }
}

__global__ void router_prefill_scatter_kernel(
    const int32_t* __restrict__ raw_exp,
    const float*   __restrict__ raw_w,
    int32_t*       __restrict__ exp_cursor,
    int32_t*       __restrict__ tok_ids,
    float*         __restrict__ tok_weights,
    int32_t*       __restrict__ tok_slot_map,
    int T, int K
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * K) return;
    const int e = raw_exp[i];
    const int dst = atomicAdd(&exp_cursor[e], 1);
    tok_ids[dst] = i / K;
    tok_weights[dst] = raw_w[i];
    tok_slot_map[i] = dst;
}

// Wide-T BF16 Tensor-Core Router GEMM (BM=64 tokens x BN=32 experts x BK=64) -> reads W_gate ONCE per 64 tokens!
__global__ void router_gate_tc_prefill_kernel(
    const __nv_bfloat16* __restrict__ X,      // [T, H]
    const __nv_bfloat16* __restrict__ W_gate, // [E, H]
    float* __restrict__ logits,               // [T, E]
    int T, int H, int E
) {
    const int e_base   = blockIdx.x * 32;
    const int tok_base = blockIdx.y * 64;
    if (e_base >= E || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 E-warps x 4 T-warps)
    const int warp = tid >> 5;
    const int we   = warp >> 2;
    const int wt   = warp & 3;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ __nv_bfloat16 sh_w[32][64]; // 4 KB
    __shared__ __nv_bfloat16 sh_x[64][64]; // 8 KB

    float d0[4] = {0, 0, 0, 0};
    float d1[4] = {0, 0, 0, 0};
    const int w_r = tid >> 3;
    const int w_c = (tid & 7) * 8;

    for (int k0 = 0; k0 < H; k0 += 64) {
        *reinterpret_cast<uint4*>(&sh_w[w_r][w_c]) =
            *reinterpret_cast<const uint4*>(W_gate + static_cast<size_t>(e_base + w_r) * H + k0 + w_c);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tr = w_r + p * 32;
            const int tg = tok_base + tr;
            if (tg < T) {
                *reinterpret_cast<uint4*>(&sh_x[tr][w_c]) =
                    *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tg) * H + k0 + w_c);
            } else {
                *reinterpret_cast<uint4*>(&sh_x[tr][w_c]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const int wr0 = we * 16 + g, wr1 = wr0 + 8;
        const int xt0 = wt * 16 + g, xt1 = xt0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_w[wr0][ks + t * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_w[wr1][ks + t * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_w[wr0][ks + 8 + t * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_w[wr1][ks + 8 + t * 2]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[xt0][ks + t * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[xt0][ks + 8 + t * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
            uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sh_x[xt1][ks + t * 2]);
            uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sh_x[xt1][ks + 8 + t * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3)
            );
        }
        __syncthreads();
    }

    const int e0 = e_base + we * 16 + g, e1 = e0 + 8;
    const int tb0 = tok_base + wt * 16 + t * 2;
    const int tb1 = tb0 + 8;
    if (tb0 + 0 < T) { logits[static_cast<size_t>(tb0 + 0) * E + e0] = d0[0]; logits[static_cast<size_t>(tb0 + 0) * E + e1] = d0[2]; }
    if (tb0 + 1 < T) { logits[static_cast<size_t>(tb0 + 1) * E + e0] = d0[1]; logits[static_cast<size_t>(tb0 + 1) * E + e1] = d0[3]; }
    if (tb1 + 0 < T) { logits[static_cast<size_t>(tb1 + 0) * E + e0] = d1[0]; logits[static_cast<size_t>(tb1 + 0) * E + e1] = d1[2]; }
    if (tb1 + 1 < T) { logits[static_cast<size_t>(tb1 + 1) * E + e0] = d1[1]; logits[static_cast<size_t>(tb1 + 1) * E + e1] = d1[3]; }
}

// Wave B2-v2: Fused 1-Pass Router GEMM + Softmax + Top-K + ExpCount (BM=16 x BN=256 x BK=64, STACK=0, 256 CTAs @ 4K!)
// Reads X STRICTLY 1.00x (8x less X traffic vs BN=32!), half barriers (BK=64), eliminates 160 MB logits DRAM round-trip!
__global__ __launch_bounds__(256, 2)
void router_gate_softmax_topk_1pass_kernel(
    const __nv_bfloat16* __restrict__ X,      // [T, H]
    const __nv_bfloat16* __restrict__ W_gate, // [256, H]
    int32_t* __restrict__ raw_exp,            // [T * K]
    float*   __restrict__ raw_w,              // [T * K]
    int32_t* __restrict__ exp_counts,         // [256]
    int T, int H, int K
) {
    const int tok_base = blockIdx.x * 16;
    if (tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (each warp owns 32 experts x 16 tokens!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) ShMem {
        struct {
            __nv_bfloat16 w[256][72]; // 36.8 KB (stride 144B = 16B aligned!)
            __nv_bfloat16 x[16][72];  //  2.3 KB -> 39.2 KB total = 2 CTAs/SM!
        } k;
        struct {
            float logits[16][257];    // 16.4 KB
            int   ch[8][8];           //  256 B (avoids STACK:64 local spill!)
            float wv[8][8];           //  256 B
        } s;
    };
    __shared__ alignas(16) ShMem sh;

    float d[2][2][4]; // 2 expert-tiles (32 experts/warp) x 2 token-tiles (16 tokens) x 4 floats = 16 regs!
    #pragma unroll
    for (int re = 0; re < 2; ++re)
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            d[re][tm][0] = d[re][tm][1] = d[re][tm][2] = d[re][tm][3] = 0.0f;

    const int w_r0 = tid >> 3;        // 0..31 (8 passes -> 256 experts)
    const int w_c  = (tid & 7) * 8;   // 0, 8, ..., 56 (64 BF16 = 128B/row!)

    for (int k0 = 0; k0 < H; k0 += 64) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int er = w_r0 + p * 32;
            *reinterpret_cast<uint4*>(&sh.k.w[er][w_c]) =
                *reinterpret_cast<const uint4*>(W_gate + static_cast<size_t>(er) * H + k0 + w_c);
        }
        if (tid < 128) {
            const int tr = tid >> 3; // 0..15
            const int tg = tok_base + tr;
            *reinterpret_cast<uint4*>(&sh.k.x[tr][w_c]) = (tg < T)
                ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tg) * H + k0 + w_c)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            uint32_t b0[2], b1[2];
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[tm * 8 + (lane & 7)][ks + (((lane >> 3) & 1) * 8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[tm]), "=r"(b1[tm]) : "r"(ax));
            }
            #pragma unroll
            for (int re = 0; re < 2; ++re) {
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[warp * 32 + re * 16 + (lane & 15)][ks + ((lane >> 4) * 8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d[re][tm][0]), "+f"(d[re][tm][1]), "+f"(d[re][tm][2]), "+f"(d[re][tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[tm]), "r"(b1[tm]));
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int re = 0; re < 2; ++re) {
        const int e0 = warp * 32 + re * 16 + g, e1 = e0 + 8;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int tl0 = tm * 8 + t * 2, tl1 = tl0 + 1;
            sh.s.logits[tl0][e0] = d[re][tm][0];
            sh.s.logits[tl1][e0] = d[re][tm][1];
            sh.s.logits[tl0][e1] = d[re][tm][2];
            sh.s.logits[tl1][e1] = d[re][tm][3];
        }
    }
    __syncthreads();

    // Each warp processes 2 tokens (8 warps x 2 = 16 tokens!)
    for (int j = 0; j < 2; ++j) {
        const int tl = warp * 2 + j;
        const int tg = tok_base + tl;
        if (tg >= T) break;

        float v[8];
        float lmax = -1e30f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            v[q] = sh.s.logits[tl][q * 32 + lane];
            lmax = fmaxf(lmax, v[q]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));

        float p[8];
        float lsum = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            p[q] = __expf(v[q] - lmax);
            lsum += p[q];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
        const float inv_sum = 1.0f / fmaxf(lsum, 1e-30f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) p[q] *= inv_sum;

        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bval = -1e30f;
            int bidx = 1000000;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int e = q * 32 + lane;
                if (p[q] > bval || (p[q] == bval && e < bidx)) {
                    bval = p[q]; bidx = e;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bval, o);
                int oi   = __shfl_xor_sync(0xffffffffu, bidx, o);
                if (ov > bval || (ov == bval && oi < bidx)) { bval = ov; bidx = oi; }
            }
            if (lane == 0) {
                sh.s.ch[warp][k] = bidx;
                sh.s.wv[warp][k] = bval;
            }
            w_sum += bval;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (q * 32 + lane == bidx) p[q] = -1e30f;
            }
        }
        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const int e_sel = sh.s.ch[warp][lane];
            raw_exp[static_cast<size_t>(tg) * K + lane] = e_sel;
            raw_w[static_cast<size_t>(tg) * K + lane]   = sh.s.wv[warp][lane] * inv_w;
            atomicAdd(&exp_counts[e_sel], 1);
        }
    }
}

inline void launch_router_topk_prefill(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_gate,
    float*   logits_scratch, // [T, E] FP32
    int32_t* raw_exp_scratch,// [T * K]
    float*   raw_w_scratch,  // [T * K]
    int32_t* exp_counts,     // [E]
    int32_t* exp_cursor,     // [E]
    int32_t* d_U_active,
    int32_t* active_exp,
    int32_t* tok_offsets,
    int32_t* tok_ids,
    float*   tok_weights,
    int32_t* tok_slot_map,
    int T, int H, int E, int K, cudaStream_t stream = nullptr,
    const RouterCausalEmaArgs* ema = nullptr
) {
    const bool use_ema = (ema != nullptr && ema->enabled());
    // exp_counts is zeroed once at allocation and reset inside router_prefill_prefix_sum_kernel (-40 memsets/chunk!)
    if (!use_ema && T >= 64 && E == 256 && (H % 64 == 0) && K <= 8) {
        router_gate_softmax_topk_1pass_kernel<<<(T + 15) / 16, 256, 0, stream>>>(
            X, W_gate, raw_exp_scratch, raw_w_scratch, exp_counts, T, H, K);
    } else {
        if (T >= 32 && (E % 32 == 0) && (H % 64 == 0)) {
            router_gate_tc_prefill_kernel<<<dim3(E / 32, (T + 63) / 64), 256, 0, stream>>>(X, W_gate, logits_scratch, T, H, E);
        } else {
            const int blocks = (E + 1) / 2;
            int off = 0;
            while (off < T) {
                int rem = T - off;
                int c = (rem >= 8) ? 8 : ((rem >= 4) ? 4 : ((rem >= 2) ? 2 : 1));
                const __nv_bfloat16* xp = X + static_cast<size_t>(off) * H;
                float* lp = logits_scratch + static_cast<size_t>(off) * E;
                if (c == 8)      router_gate_gemv_tiled_kernel<8><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
                else if (c == 4) router_gate_gemv_tiled_kernel<4><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
                else if (c == 2) router_gate_gemv_tiled_kernel<2><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
                else             router_gate_gemv_tiled_kernel<1><<<blocks, 64, 0, stream>>>(xp, W_gate, lp, H, E);
                off += c;
            }
        }
        if (use_ema) {
            launch_router_causal_ema_apply(logits_scratch, *ema, T, E, 1, stream);
        }
        router_prefill_softmax_topk_count_kernel<<<(T + 7) / 8, 256, 0, stream>>>(
            logits_scratch, raw_exp_scratch, raw_w_scratch, exp_counts, T, K, E);
    }
    router_prefill_prefix_sum_kernel<<<1, 256, 0, stream>>>(
        exp_counts, d_U_active, active_exp, tok_offsets, exp_cursor, E);
    const int total = T * K;
    router_prefill_scatter_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        raw_exp_scratch, raw_w_scratch, exp_cursor, tok_ids, tok_weights, tok_slot_map, T, K);
}

// ============================================================================
// Wave 3C4 (v2) Blackwell sm_120a Atomic-Free Prefill Router & Fused Tile-Builder
//   1. `router_gate_softmax_topk_1pass_v2_kernel<BM>`:
//      BM=64 (default; also supports BM=32), BN=256, BK=64, 256 threads (4 E-warps x 2 T-warps),
//      2-stage `cp.async.cg.shared.global` double-buffering with XOR-swizzled bank-conflict-free SMEM
//      (80 KB dynamic SMEM for BM=64; 72 KB for BM=32) + single __syncthreads()/k-tile.
//      Accumulates per-CTA SMEM histogram `sh_cnt[256]` + `uint8_t local_rank[T*K]`, flushing only
//      1 global `atomicAdd(&exp_counts[e], c)` per active expert per CTA into `cta_off[cta*256 + e]`.
//   2. `router_prefill_prefix_tiles_v2_kernel<TILE_M>`:
//      Single 1-CTA launch fusing `tok_offsets[0..U]`/`exp_offsets[0..E-1]` exclusive prefix sum,
//      `exp_counts` zero-reset, and MoE TC tile list (`tile_exp`, `tile_m_off`, `tile_m_len`, `*d_num_tiles`)
//      for TILE_M in {64, 128}.
//   3. `router_prefill_scatter_v2_kernel<BM>`:
//      100% atomic-free, div-free scatter: preloads `sh_base[e] = exp_offsets[e] + cta_off[cta*256 + e]`
//      and directly scatters `tok_ids`, `tok_weights`, and optional `tok_slot_map` via `sh_base[e] + local_rank`.
// ============================================================================

__device__ __forceinline__ void router_v2_cp_async_cg_16(uint32_t smem_addr, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(static_cast<uintptr_t>(smem_addr)) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void router_v2_cp_async_cg_16_pred(uint32_t smem_addr, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    uint4* dst = reinterpret_cast<uint4*>(static_cast<uintptr_t>(smem_addr));
    *dst = pred ? *reinterpret_cast<const uint4*>(gmem_src) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void router_v2_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void router_v2_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

template <int BM = 64>
constexpr size_t router_prefill_v2_smem_bytes() {
    static_assert(BM == 32 || BM == 64, "router_prefill_v2 supports BM in {32, 64}");
    constexpr size_t kGemmBytes = 2u * (256u + BM) * 64u * sizeof(__nv_bfloat16); // 80 KB (BM=64) / 72 KB (BM=32)
    constexpr size_t kEpiBytes  = BM * 260u * sizeof(float) + 256u * sizeof(uint32_t);
    return (kGemmBytes > kEpiBytes) ? kGemmBytes : kEpiBytes;
}

template <int BM = 64>
__global__ __maxnreg__(96)
void router_gate_softmax_topk_1pass_v2_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, H] BF16
    const __nv_bfloat16* __restrict__ W_gate,     // [256, H] BF16
    int32_t*             __restrict__ raw_exp,    // [T * K]
    float*               __restrict__ raw_w,      // [T * K]
    uint8_t*             __restrict__ local_rank, // [T * K] (intra-CTA rank in [0, BM-1])
    int32_t*             __restrict__ exp_counts, // [256] (zeroed beforehand, reset by prefix_tiles_v2)
    int32_t*             __restrict__ cta_off,    // [gridDim.x * 256]
    int T, int H, int K
) {
    static_assert(BM == 32 || BM == 64, "router_gate_softmax_topk_1pass_v2_kernel supports BM in {32, 64}");
    constexpr int TM_TILES   = BM / 16; // 4 for BM=64 (32 tok/warp), 2 for BM=32 (16 tok/warp)
    constexpr int X_PASSES   = BM / 32; // 2 for BM=64, 1 for BM=32
    constexpr int TOK_PER_W  = BM / 8;  // 8 for BM=64, 4 for BM=32
    constexpr uint32_t W_STAGE_BYTES = 256u * 64u * 2u;       // 32,768 B
    constexpr uint32_t X_STAGE_BYTES = BM * 64u * 2u;         // 8,192 B (BM=64) / 4,096 B (BM=32)
    constexpr uint32_t X_BASE_OFF    = 2u * W_STAGE_BYTES;    // 65,536 B

    if (static_cast<int>(blockIdx.x) * BM >= T || H <= 0) return;

    extern __shared__ __align__(16) uint8_t smem_buf[];

    // 4 E-tiles x TM_TILES T-tiles x 4 floats (64 regs for BM=64, 32 regs for BM=32)
    float d[4][TM_TILES][4];
    #pragma unroll
    for (int re = 0; re < 4; ++re) {
        #pragma unroll
        for (int tm = 0; tm < TM_TILES; ++tm) {
            d[re][tm][0] = 0.0f;
            d[re][tm][1] = 0.0f;
            d[re][tm][2] = 0.0f;
            d[re][tm][3] = 0.0f;
        }
    }

    auto issue_stage = [&](uint32_t stage, int k0) {
        const uint32_t sh_w_base  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
        const uint32_t H_bytes    = static_cast<uint32_t>(H) << 1;
        const uint32_t stride32_B = H_bytes << 5;
        const uint32_t tid_u      = static_cast<uint32_t>(threadIdx.x);
        const uint32_t row0       = tid_u >> 3;
        const uint32_t c16        = tid_u & 7u;
        const uint32_t cp_off     = (row0 << 7) + ((c16 ^ (row0 & 7u)) << 4);
        const size_t   kc_off     = (static_cast<size_t>(k0) + (static_cast<size_t>(c16) << 3)) << 1;

        uint32_t dst_w = sh_w_base + stage * W_STAGE_BYTES + cp_off;
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(W_gate) + static_cast<size_t>(row0) * H_bytes + kc_off;
        #pragma unroll 1
        for (int p = 0; p < 8; ++p) {
            router_v2_cp_async_cg_16(dst_w, wp);
            dst_w += 4096u;
            wp    += stride32_B;
        }
        uint32_t dst_x = sh_w_base + X_BASE_OFF + stage * X_STAGE_BYTES + cp_off;
        const uint8_t* x_col_base = reinterpret_cast<const uint8_t*>(X) + kc_off;
        const int tok_b = static_cast<int>(blockIdx.x) * BM + static_cast<int>(row0);
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            const int tg = tok_b + p * 32;
            const bool pred = (tg < T);
            const int tg_safe = pred ? tg : (T - 1);
            router_v2_cp_async_cg_16_pred(dst_x, x_col_base + static_cast<size_t>(tg_safe) * H_bytes, pred);
            dst_x += 4096u;
        }
        router_v2_cp_async_commit();
    };

    // Prologue: load stage 0
    issue_stage(0u, 0);
    router_v2_cp_async_wait<0>();
    __syncthreads();

    // 2-stage pipelined K-loop (1 __syncthreads() per BK=64 tile, full cp.async <-> MMA overlap!)
    for (int k0 = 0; k0 < H; k0 += 64) {
        const uint32_t cur = (static_cast<uint32_t>(k0) >> 6) & 1u;
        if (k0 + 64 < H) {
            issue_stage(cur ^ 1u, k0 + 64);
        }

        const uint32_t sh_w_base   = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
        const uint32_t tid_u       = static_cast<uint32_t>(threadIdx.x);
        const uint32_t warp_u      = tid_u >> 5;
        const uint32_t lane_u      = tid_u & 31u;
        const uint32_t lane_r7     = lane_u & 7u;
        const uint32_t w_stage_row = sh_w_base + cur * W_STAGE_BYTES
                                   + (((warp_u >> 1) * 64u + (lane_u & 15u)) << 7);
        const uint32_t x_stage_row = sh_w_base + X_BASE_OFF + cur * X_STAGE_BYTES
                                   + (((warp_u & 1u) * static_cast<uint32_t>(BM / 2) + lane_r7) << 7);

        #pragma unroll 1
        for (uint32_t ks_idx = 0u; ks_idx < 4u; ++ks_idx) {
            const uint32_t k_pair    = ks_idx << 1;
            const uint32_t x_col_off = ((k_pair + ((lane_u >> 3) & 1u)) ^ lane_r7) << 4;

            uint32_t b0[TM_TILES], b1[TM_TILES];
            #pragma unroll
            for (int tm = 0; tm < TM_TILES; ++tm) {
                const uint32_t ax = x_stage_row + static_cast<uint32_t>(tm) * 1024u + x_col_off;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0[tm]), "=r"(b1[tm]) : "r"(ax));
            }
            const uint32_t w_col_off = ((k_pair + (lane_u >> 4)) ^ lane_r7) << 4;
            #pragma unroll
            for (int re = 0; re < 4; ++re) {
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = w_stage_row + static_cast<uint32_t>(re) * 2048u + w_col_off;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int tm = 0; tm < TM_TILES; ++tm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d[re][tm][0]), "+f"(d[re][tm][1]), "+f"(d[re][tm][2]), "+f"(d[re][tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[tm]), "r"(b1[tm]));
                }
            }
        }

        if (k0 + 64 < H) {
            router_v2_cp_async_wait<0>();
        }
        __syncthreads();
    }

    // Epilogue SMEM overlay (disjoint lifetime after final GEMM __syncthreads()):
    //   sh_logits[BM][260] (stride 260 = 0 bank conflicts on both MMA-store and warp-read!)
    //   sh_cnt[256]        (per-CTA expert histogram)
    const int tok_base = static_cast<int>(blockIdx.x) * BM;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int we   = warp >> 1;
    const int wt   = warp & 1;
    const int lane = tid & 31;

    float*    sh_logits = reinterpret_cast<float*>(smem_buf);
    uint32_t* sh_cnt    = reinterpret_cast<uint32_t*>(smem_buf + BM * 260u * sizeof(float));
    sh_cnt[tid] = 0u;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int e_warp_base = we * 64;
    const int t_warp_base = wt * (BM / 2);

    #pragma unroll
    for (int re = 0; re < 4; ++re) {
        const int e0 = e_warp_base + re * 16 + g;
        const int e1 = e0 + 8;
        #pragma unroll
        for (int tm = 0; tm < TM_TILES; ++tm) {
            const int tl0 = t_warp_base + tm * 8 + t * 2;
            const int tl1 = tl0 + 1;
            sh_logits[tl0 * 260 + e0] = d[re][tm][0];
            sh_logits[tl1 * 260 + e0] = d[re][tm][1];
            sh_logits[tl0 * 260 + e1] = d[re][tm][2];
            sh_logits[tl1 * 260 + e1] = d[re][tm][3];
        }
    }
    __syncthreads();

    // Softmax + Top-K + per-CTA SMEM histogram (8 warps x TOK_PER_W tokens/warp = BM tokens)
    for (int j = 0; j < TOK_PER_W; ++j) {
        const int tl = warp * TOK_PER_W + j;
        const int tg = tok_base + tl;
        if (tg >= T) break;

        const float* lrow = sh_logits + tl * 260;
        float p[8];
        float lmax = -1e30f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            p[q] = lrow[q * 32 + lane];
            lmax = fmaxf(lmax, p[q]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));

        float lsum = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            p[q] = __expf(p[q] - lmax);
            lsum += p[q];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
        const float inv_sum = 1.0f / fmaxf(lsum, 1e-30f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) p[q] *= inv_sum;

        int   my_e  = 0;
        float my_w  = 0.0f;
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bval = -1.0f;
            int   bidx = 1000000;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int e = q * 32 + lane;
                if (p[q] > bval || (p[q] == bval && e < bidx)) {
                    bval = p[q];
                    bidx = e;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bval, o);
                const int   oi = __shfl_xor_sync(0xffffffffu, bidx, o);
                if (ov > bval || (ov == bval && oi < bidx)) {
                    bval = ov;
                    bidx = oi;
                }
            }
            if (lane == k) {
                my_e = bidx;
                my_w = bval;
            }
            w_sum += bval;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (q * 32 + lane == bidx) p[q] = -2.0f;
            }
        }

        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const size_t slot = static_cast<size_t>(tg) * K + lane;
            raw_exp[slot]    = my_e;
            raw_w[slot]      = my_w * inv_w;
            const uint32_t lr = atomicAdd(&sh_cnt[my_e], 1u);
            local_rank[slot] = static_cast<uint8_t>(lr);
        }
    }
    __syncthreads();

    // Flush per-CTA histogram: at most 1 global atomicAdd per expert per CTA (0 if c == 0!)
    const uint32_t c = sh_cnt[tid];
    const int32_t off = (c > 0u) ? atomicAdd(&exp_counts[tid], static_cast<int32_t>(c)) : 0;
    cta_off[static_cast<size_t>(blockIdx.x) * 256 + tid] = off;
}

template <int TILE_M = 64>
__global__ __launch_bounds__(256, 1)
void router_prefill_prefix_tiles_v2_kernel(
    int32_t* __restrict__ exp_counts,  // [E] (read and reset to 0 for next layer!)
    int32_t* __restrict__ d_U_active,  // [1] (optional, may be nullptr)
    int32_t* __restrict__ active_exp,  // [E] (optional, may be nullptr)
    int32_t* __restrict__ tok_offsets, // [E + 1] (compacted CSR offsets tok_offsets[0..U])
    int32_t* __restrict__ exp_offsets, // [E] (per-expert raw start offsets for scatter_v2)
    int32_t* __restrict__ tile_exp,    // [max_tiles] (expert id e in [0, E-1])
    int32_t* __restrict__ tile_m_off,  // [max_tiles] (global token-slot start offset in tok_ids[])
    int32_t* __restrict__ tile_m_len,  // [max_tiles] (tile token count in [1, TILE_M])
    int32_t* __restrict__ d_num_tiles, // [1]
    int E
) {
    static_assert(TILE_M == 64 || TILE_M == 128, "router_prefill_prefix_tiles_v2_kernel supports TILE_M in {64, 128}");
    constexpr int TILE_SHIFT = (TILE_M == 128) ? 7 : 6;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t cnt = (tid < E) ? exp_counts[tid] : 0;
    if (tid < E) exp_counts[tid] = 0;

    const int32_t nt = (cnt > 0) ? ((cnt + (TILE_M - 1)) >> TILE_SHIFT) : 0;

    // Active expert count scan (ballot + popc)
    const uint32_t mask  = __ballot_sync(0xffffffffu, cnt > 0);
    const int32_t wu_cnt = __popc(mask);
    const int32_t lu_off = __popc(mask & ((1u << lane) - 1u));

    // Simultaneous warp prefix sums for token counts AND tile counts
    int32_t scan_c = cnt;
    int32_t scan_t = nt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int32_t up_c = __shfl_up_sync(0xffffffffu, scan_c, o);
        const int32_t up_t = __shfl_up_sync(0xffffffffu, scan_t, o);
        if (lane >= o) {
            scan_c += up_c;
            scan_t += up_t;
        }
    }
    const int32_t ls_off = scan_c - cnt;
    const int32_t lt_off = scan_t - nt;

    __shared__ int32_t sh_wu[8], sh_ws[8], sh_wt[8];
    if (lane == 31) {
        sh_wu[warp] = wu_cnt;
        sh_ws[warp] = scan_c;
        sh_wt[warp] = scan_t;
    }
    __syncthreads();

    if (warp == 0) {
        const int32_t wu = (lane < 8) ? sh_wu[lane] : 0;
        const int32_t ws = (lane < 8) ? sh_ws[lane] : 0;
        const int32_t wt = (lane < 8) ? sh_wt[lane] : 0;
        int32_t wus = wu, wss = ws, wts = wt;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int32_t uu = __shfl_up_sync(0xffffffffu, wus, o);
            const int32_t us = __shfl_up_sync(0xffffffffu, wss, o);
            const int32_t ut = __shfl_up_sync(0xffffffffu, wts, o);
            if (lane >= o) {
                wus += uu;
                wss += us;
                wts += ut;
            }
        }
        if (lane < 8) {
            sh_wu[lane] = wus - wu;
            sh_ws[lane] = wss - ws;
            sh_wt[lane] = wts - wt;
        }
        if (lane == 7) {
            if (d_U_active != nullptr) *d_U_active = wus;
            tok_offsets[wus] = wss;
            *d_num_tiles     = wts;
        }
    }
    __syncthreads();

    if (tid < E) {
        const int32_t s_off = sh_ws[warp] + ls_off;
        exp_offsets[tid] = s_off;
        if (cnt > 0) {
            const int32_t u_idx = sh_wu[warp] + lu_off;
            if (active_exp != nullptr) active_exp[u_idx] = tid;
            tok_offsets[u_idx] = s_off;

            const int32_t t_base = sh_wt[warp] + lt_off;
            for (int32_t k = 0; k < nt; ++k) {
                const int32_t ms = k << TILE_SHIFT;
                const int32_t rem = cnt - ms;
                tile_exp[t_base + k]   = tid;
                tile_m_off[t_base + k] = s_off + ms;
                tile_m_len[t_base + k] = (rem < TILE_M) ? rem : TILE_M;
            }
        }
    }
}

template <int BM = 64>
__global__ __launch_bounds__(256, 4)
void router_prefill_scatter_v2_kernel(
    const int32_t* __restrict__ raw_exp,      // [T * K]
    const float*   __restrict__ raw_w,        // [T * K]
    const uint8_t* __restrict__ local_rank,   // [T * K]
    const int32_t* __restrict__ exp_offsets,  // [256] (from prefix_tiles_v2)
    const int32_t* __restrict__ cta_off,      // [gridDim.x * 256] (from 1pass_v2 / 1pass_v3)
    int32_t*       __restrict__ tok_ids,      // [T * K]
    float*         __restrict__ tok_weights,  // [T * K]
    int32_t*       __restrict__ tok_slot_map, // [T * K] (optional, may be nullptr)
    int T, int K
) {
    static_assert(BM == 16 || BM == 32 || BM == 64, "router_prefill_scatter_v2_kernel supports BM in {16, 32, 64}");
    const int tid = threadIdx.x; // 0..255
    const int cta = static_cast<int>(blockIdx.x);

    __shared__ int32_t sh_base[256];
    sh_base[tid] = exp_offsets[tid] + cta_off[static_cast<size_t>(cta) * 256 + tid];
    __syncthreads();

    const int tok_base = cta * BM;
    if constexpr (BM == 64) {
        // 64 token-groups x 4 threads/token -> 100% div-free, 0 atomics!
        const int tl = tid >> 2;  // 0..63
        const int k0 = tid & 3;   // 0..3
        const int tg = tok_base + tl;
        if (tg < T) {
            const size_t row_off = static_cast<size_t>(tg) * K;
            for (int k = k0; k < K; k += 4) {
                const size_t slot = row_off + k;
                const int32_t e   = raw_exp[slot];
                const float   w   = raw_w[slot];
                const int32_t r   = static_cast<int32_t>(local_rank[slot]);
                const int32_t dst = sh_base[e] + r;
                tok_ids[dst]      = tg;
                tok_weights[dst]  = w;
                if (tok_slot_map != nullptr) tok_slot_map[slot] = dst;
            }
        }
    } else if constexpr (BM == 32) {
        // BM == 32: 32 token-groups x 8 threads/token -> single step, 0 loops, 0 divs, 0 atomics!
        const int tl = tid >> 3;  // 0..31
        const int k  = tid & 7;   // 0..7
        const int tg = tok_base + tl;
        if (tg < T && k < K) {
            const size_t slot = static_cast<size_t>(tg) * K + k;
            const int32_t e   = raw_exp[slot];
            const float   w   = raw_w[slot];
            const int32_t r   = static_cast<int32_t>(local_rank[slot]);
            const int32_t dst = sh_base[e] + r;
            tok_ids[dst]      = tg;
            tok_weights[dst]  = w;
            if (tok_slot_map != nullptr) tok_slot_map[slot] = dst;
        }
    } else {
        // BM == 16: 16 token-groups x 8 threads/token (tid < 128) -> single step, 0 loops, 0 divs, 0 atomics!
        if (tid < 128) {
            const int tl = tid >> 3;  // 0..15
            const int k  = tid & 7;   // 0..7
            const int tg = tok_base + tl;
            if (tg < T && k < K) {
                const size_t slot = static_cast<size_t>(tg) * K + k;
                const int32_t e   = raw_exp[slot];
                const float   w   = raw_w[slot];
                const int32_t r   = static_cast<int32_t>(local_rank[slot]);
                const int32_t dst = sh_base[e] + r;
                tok_ids[dst]      = tg;
                tok_weights[dst]  = w;
                if (tok_slot_map != nullptr) tok_slot_map[slot] = dst;
            }
        }
    }
}

template <int BM = 64>
inline void router_prefill_v2_ensure_smem() {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(
            router_gate_softmax_topk_1pass_v2_kernel<BM>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(router_prefill_v2_smem_bytes<BM>()));
        configured = true;
    }
}

template <int BM = 64>
inline void launch_router_prefill_v2(
    const __nv_bfloat16* X,            // [T, H] BF16
    const __nv_bfloat16* W_gate,       // [E, H] BF16 (E == 256)
    int32_t*             raw_exp,      // [T * K]
    float*               raw_w,        // [T * K]
    uint8_t*             local_rank,   // [T * K]
    int32_t*             cta_off,      // [ceil(T / BM) * 256]
    int32_t*             exp_counts,   // [256] (zeroed once before first call; auto-reset per launch)
    int32_t*             exp_offsets,  // [256]
    int32_t*             d_U_active,   // [1] (optional)
    int32_t*             active_exp,   // [256] (optional)
    int32_t*             tok_offsets,  // [257]
    int32_t*             tok_ids,      // [T * K]
    float*               tok_weights,  // [T * K]
    int32_t*             tok_slot_map, // [T * K] (optional)
    int32_t*             tile_exp,     // [max_tiles]
    int32_t*             tile_m_off,   // [max_tiles]
    int32_t*             tile_m_len,   // [max_tiles]
    int32_t*             d_num_tiles,  // [1]
    int T, int H, int E, int K,
    int tile_m = 64,
    cudaStream_t stream = nullptr
) {
    static_assert(BM == 32 || BM == 64, "launch_router_prefill_v2 supports BM in {32, 64}");
    if (T <= 0 || H <= 0 || E != 256 || (H & 63) != 0 || K <= 0 || K > 8) return;

    router_prefill_v2_ensure_smem<BM>();
    const int n_ctas = (T + BM - 1) / BM;
    const size_t smem_bytes = router_prefill_v2_smem_bytes<BM>();

    router_gate_softmax_topk_1pass_v2_kernel<BM><<<n_ctas, 256, smem_bytes, stream>>>(
        X, W_gate, raw_exp, raw_w, local_rank, exp_counts, cta_off, T, H, K);

    if (tile_m == 128) {
        router_prefill_prefix_tiles_v2_kernel<128><<<1, 256, 0, stream>>>(
            exp_counts, d_U_active, active_exp, tok_offsets, exp_offsets,
            tile_exp, tile_m_off, tile_m_len, d_num_tiles, E);
    } else {
        router_prefill_prefix_tiles_v2_kernel<64><<<1, 256, 0, stream>>>(
            exp_counts, d_U_active, active_exp, tok_offsets, exp_offsets,
            tile_exp, tile_m_off, tile_m_len, d_num_tiles, E);
    }

    router_prefill_scatter_v2_kernel<BM><<<n_ctas, 256, 0, stream>>>(
        raw_exp, raw_w, local_rank, exp_offsets, cta_off,
        tok_ids, tok_weights, tok_slot_map, T, K);
}

// ============================================================================
// Wave H Item #6 (v3): 2-CTA/SM High-Occupancy Prefill Router (`BM=16, BN=256, BK=32`)
//   - 34.0 KB dynamic SMEM (<= 48 KB!) -> 2 CTAs/SM = 340 resident slots on RTX 5090 (170 SMs)!
//   - 128 CTAs @ T=2048, 256 CTAs @ T=4096, 512 CTAs @ T=8192 -> ZERO idle SMs!
//   - `cp.async.ca.shared.global.L2::128B` on W_gate (L1-cached across both co-resident CTAs on each SM)
//     + `cp.async.cg.shared.global` on streaming X; 0-bank-conflict XOR swizzle `c16 ^ ((row >> 1) & 3)`
//   - Exact same `m16n8k16` K-accumulation order as v2 -> 0 expert mismatches & bit-identical weights vs v2!
//   - Controlled by `OPTC_ROUTER_PREFILL_V3=1` (default OFF; falsified Cold-L2 0.71-0.84x vs v2 BM=32).
//   - NOTE for caller (`runtime.hpp`): `cta_off` requires `ceil(T / 16) * 256` int32 elements when v3 is active!
// ============================================================================
inline bool optc_router_prefill_v3() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("OPTC_ROUTER_PREFILL_V3");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

__device__ __forceinline__ void router_v3_cp_async_ca_16_l2_128b(uint32_t smem_addr, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(static_cast<uintptr_t>(smem_addr)) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

constexpr size_t router_prefill_v3_smem_bytes() {
    constexpr size_t kGemmBytes = 2u * (256u + 16u) * 32u * sizeof(__nv_bfloat16); // 34,816 B (34.0 KB <= 48 KB!)
    constexpr size_t kEpiBytes  = 16u * 260u * sizeof(float) + 256u * sizeof(uint32_t); // 17,664 B
    return (kGemmBytes > kEpiBytes) ? kGemmBytes : kEpiBytes;
}

__global__ __launch_bounds__(256, 2)
void router_gate_softmax_topk_1pass_v3_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, H] BF16
    const __nv_bfloat16* __restrict__ W_gate,     // [256, H] BF16
    int32_t*             __restrict__ raw_exp,    // [T * K]
    float*               __restrict__ raw_w,      // [T * K]
    uint8_t*             __restrict__ local_rank, // [T * K] (intra-CTA rank in [0, 15])
    int32_t*             __restrict__ exp_counts, // [256] (zeroed beforehand, reset by prefix_tiles_v2)
    int32_t*             __restrict__ cta_off,    // [gridDim.x * 256]
    int T, int H, int K
) {
    constexpr int BM = 16;
    constexpr int TOK_PER_W = 2; // 8 warps x 2 tokens/warp = 16 tokens
    constexpr uint32_t W_STAGE_BYTES = 256u * 32u * 2u;    // 16,384 B
    constexpr uint32_t X_STAGE_BYTES = 16u * 32u * 2u;     //  1,024 B
    constexpr uint32_t X_BASE_OFF    = 2u * W_STAGE_BYTES; // 32,768 B

    if (static_cast<int>(blockIdx.x) * BM >= T || H <= 0) return;

    extern __shared__ __align__(16) uint8_t smem_buf[];

    // 4 E-tiles x 1 T-tile x 4 floats = ONLY 16 accumulator registers!
    float d[4][4];
    #pragma unroll
    for (int re = 0; re < 4; ++re) {
        d[re][0] = 0.0f;
        d[re][1] = 0.0f;
        d[re][2] = 0.0f;
        d[re][3] = 0.0f;
    }

    auto issue_stage = [&](uint32_t stage, int k0) {
        const uint32_t sh_w_base  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
        const uint32_t H_bytes    = static_cast<uint32_t>(H) << 1;
        const uint32_t stride64_B = H_bytes << 6;
        const uint32_t tid_u      = static_cast<uint32_t>(threadIdx.x);
        const uint32_t row0       = tid_u >> 2;  // 0..63 (4 threads per 32-BF16 = 64B row)
        const uint32_t c16        = tid_u & 3u;  // 0..3  (16B chunk index)
        const uint32_t cp_off     = (row0 << 6) + ((c16 ^ ((row0 >> 1) & 3u)) << 4);
        const size_t   kc_off     = (static_cast<size_t>(k0) + (static_cast<size_t>(c16) << 3)) << 1;

        uint32_t dst_w = sh_w_base + stage * W_STAGE_BYTES + cp_off;
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(W_gate) + static_cast<size_t>(row0) * H_bytes + kc_off;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            router_v3_cp_async_ca_16_l2_128b(dst_w, wp);
            dst_w += 4096u;
            wp    += stride64_B;
        }
        if (tid_u < 64u) {
            const uint32_t dst_x = sh_w_base + X_BASE_OFF + stage * X_STAGE_BYTES + cp_off;
            const int tg = static_cast<int>(blockIdx.x) * BM + static_cast<int>(row0);
            const bool pred = (tg < T);
            const int tg_safe = pred ? tg : (T - 1);
            router_v2_cp_async_cg_16_pred(
                dst_x,
                reinterpret_cast<const uint8_t*>(X) + static_cast<size_t>(tg_safe) * H_bytes + kc_off,
                pred);
        }
        router_v2_cp_async_commit();
    };

    // Prologue: load stage 0
    issue_stage(0u, 0);
    router_v2_cp_async_wait<0>();
    __syncthreads();

    // 2-stage pipelined K-loop (BK = 32, 1 __syncthreads()/tile, full cp.async <-> MMA overlap!)
    const uint32_t sh_w_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    const uint32_t tid_u     = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp_u    = tid_u >> 5;
    const uint32_t lane_u    = tid_u & 31u;
    const uint32_t lane_r7   = lane_u & 7u;
    const uint32_t sw_r      = (lane_r7 >> 1) & 3u;
    const uint32_t w_row_off = (((warp_u >> 1) * 64u + (lane_u & 15u)) << 6);
    const uint32_t x_row_off = (((warp_u & 1u) * 8u + lane_r7) << 6);

    for (int k0 = 0; k0 < H; k0 += 32) {
        const uint32_t cur = (static_cast<uint32_t>(k0) >> 5) & 1u;
        if (k0 + 32 < H) {
            issue_stage(cur ^ 1u, k0 + 32);
        }

        const uint32_t w_stage_row = sh_w_base + cur * W_STAGE_BYTES + w_row_off;
        const uint32_t x_stage_row = sh_w_base + X_BASE_OFF + cur * X_STAGE_BYTES + x_row_off;

        #pragma unroll
        for (uint32_t ks_idx = 0u; ks_idx < 2u; ++ks_idx) {
            const uint32_t k_pair    = ks_idx << 1;
            const uint32_t x_col_off = ((k_pair + ((lane_u >> 3) & 1u)) ^ sw_r) << 4;

            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(x_stage_row + x_col_off));

            const uint32_t w_col_off = ((k_pair + (lane_u >> 4)) ^ sw_r) << 4;
            #pragma unroll
            for (int re = 0; re < 4; ++re) {
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = w_stage_row + static_cast<uint32_t>(re) * 1024u + w_col_off;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d[re][0]), "+f"(d[re][1]), "+f"(d[re][2]), "+f"(d[re][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        if (k0 + 32 < H) {
            router_v2_cp_async_wait<0>();
        }
        __syncthreads();
    }

    // Epilogue SMEM overlay: sh_logits[16][260] (16.25 KB) + sh_cnt[256] (1 KB) <= 34 KB!
    const int tok_base = static_cast<int>(blockIdx.x) * BM;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int we   = warp >> 1;
    const int wt   = warp & 1;
    const int lane = tid & 31;

    float*    sh_logits = reinterpret_cast<float*>(smem_buf);
    uint32_t* sh_cnt    = reinterpret_cast<uint32_t*>(smem_buf + BM * 260u * sizeof(float));
    sh_cnt[tid] = 0u;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int e_warp_base = we * 64;
    const int t_warp_base = wt * 8;

    #pragma unroll
    for (int re = 0; re < 4; ++re) {
        const int e0  = e_warp_base + re * 16 + g;
        const int e1  = e0 + 8;
        const int tl0 = t_warp_base + t * 2;
        const int tl1 = tl0 + 1;
        sh_logits[tl0 * 260 + e0] = d[re][0];
        sh_logits[tl1 * 260 + e0] = d[re][1];
        sh_logits[tl0 * 260 + e1] = d[re][2];
        sh_logits[tl1 * 260 + e1] = d[re][3];
    }
    __syncthreads();

    // Exact Softmax + Top-K + per-CTA SMEM histogram (8 warps x 2 tokens/warp = 16 tokens)
    for (int j = 0; j < TOK_PER_W; ++j) {
        const int tl = warp * TOK_PER_W + j;
        const int tg = tok_base + tl;
        if (tg >= T) break;

        const float* lrow = sh_logits + tl * 260;
        float p[8];
        float lmax = -1e30f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            p[q] = lrow[q * 32 + lane];
            lmax = fmaxf(lmax, p[q]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));

        float lsum = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            p[q] = __expf(p[q] - lmax);
            lsum += p[q];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
        const float inv_sum = 1.0f / fmaxf(lsum, 1e-30f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) p[q] *= inv_sum;

        int   my_e  = 0;
        float my_w  = 0.0f;
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bval = -1.0f;
            int   bidx = 1000000;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int e = q * 32 + lane;
                if (p[q] > bval || (p[q] == bval && e < bidx)) {
                    bval = p[q];
                    bidx = e;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bval, o);
                const int   oi = __shfl_xor_sync(0xffffffffu, bidx, o);
                if (ov > bval || (ov == bval && oi < bidx)) {
                    bval = ov;
                    bidx = oi;
                }
            }
            if (lane == k) {
                my_e = bidx;
                my_w = bval;
            }
            w_sum += bval;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (q * 32 + lane == bidx) p[q] = -2.0f;
            }
        }

        if (lane < K) {
            const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
            const size_t slot = static_cast<size_t>(tg) * K + lane;
            raw_exp[slot]    = my_e;
            raw_w[slot]      = my_w * inv_w;
            const uint32_t lr = atomicAdd(&sh_cnt[my_e], 1u);
            local_rank[slot] = static_cast<uint8_t>(lr);
        }
    }
    __syncthreads();

    // Flush per-CTA histogram: at most 1 global atomicAdd per expert per CTA (0 if c == 0!)
    const uint32_t c = sh_cnt[tid];
    const int32_t off = (c > 0u) ? atomicAdd(&exp_counts[tid], static_cast<int32_t>(c)) : 0;
    cta_off[static_cast<size_t>(blockIdx.x) * 256 + tid] = off;
}

// ============================================================================
// Wave H2 (v4): Half-Staged 2-CTA/SM High-Reuse Prefill Router (`BM=64` & `BM=32`, `BK=64`)
//   - Half-staged W_gate (`sh_W[2][128][64]`, 32 KB) + double-buffered X (`sh_X[2][BM][64]`):
//       * BM=64: 48.0 KB SMEM (49,152 B <= 48 KB -> 2 CTAs/SM!), 128 CTAs @ T=8192 (1 wave!),
//                2x W_gate reuse (128 MB vs 256 MB L2), 4 TM_TILES/ldmatrix, 2-pass 33.5 KB epilogue!
//       * BM=32: 40.0 KB SMEM (40,960 B <= 48 KB -> 2 CTAs/SM!), 128 CTAs @ T=4096 (1 wave!),
//                1-pass 33.5 KB epilogue!
//   - `cp.async.ca.shared.global.L2::256B` on shared W_gate (L1+L2 cached, 256B sector prefetch)
//     + `cp.async.cg.shared.global` on streaming X; hoisted base pointers; fully unrolled inner K-loop;
//     software-pipelined `ldmatrix.x4` (both re=0,1 preloaded before MMA) for 0 RAW stalls!
//   - Identical `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` K-order as v2 -> 0 expert mismatches!
//   - Controlled by `OPTC_ROUTER_PREFILL_V4` (default ON: auto BM=32 for T>4096;
//     set `0` to disable -> v2<32>, `64` to force BM=64, `32` to force BM=32).
// ============================================================================
inline int optc_router_prefill_v4_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_ROUTER_PREFILL_V4");
        if (!v || !*v) return 1; // default ON (auto BM=32 for T>4096; BM=64 via explicit =64)
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        const int n = std::atoi(v);
        if (n == 32) return 32;
        if (n == 64) return 64;
        return 1;
    }();
    return mode;
}

inline bool optc_router_prefill_v4() noexcept {
    return optc_router_prefill_v4_mode() != 0;
}

__device__ __forceinline__ void router_v4_cp_async_ca_16_l2_256b(uint32_t smem_addr, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(static_cast<uintptr_t>(smem_addr)) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

template <int BM = 64>
constexpr size_t router_prefill_v4_smem_bytes() {
    static_assert(BM == 32 || BM == 64, "router_prefill_v4 supports BM in {32, 64}");
    constexpr size_t kGemmBytes = (2u * 128u + 2u * BM) * 64u * sizeof(__nv_bfloat16); // 49,152 B (BM=64) / 40,960 B (BM=32)
    constexpr size_t kEpiBytes  = 32u * 260u * sizeof(float) + 256u * sizeof(uint32_t); // 34,304 B
    return (kGemmBytes > kEpiBytes) ? kGemmBytes : kEpiBytes;
}

template <int BM = 64>
__global__ __launch_bounds__(256, 2)
void router_gate_softmax_topk_1pass_v4_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, H] BF16
    const __nv_bfloat16* __restrict__ W_gate,     // [256, H] BF16
    int32_t*             __restrict__ raw_exp,    // [T * K]
    float*               __restrict__ raw_w,      // [T * K]
    uint8_t*             __restrict__ local_rank, // [T * K] (intra-CTA rank in [0, BM-1])
    int32_t*             __restrict__ exp_counts, // [256] (zeroed beforehand, reset by prefix_tiles_v2)
    int32_t*             __restrict__ cta_off,    // [gridDim.x * 256]
    int T, int H, int K
) {
    static_assert(BM == 32 || BM == 64, "router_gate_softmax_topk_1pass_v4_kernel supports BM in {32, 64}");
    constexpr int TM_TILES   = BM / 16;                // 4 for BM=64, 2 for BM=32
    constexpr int X_PASSES   = BM / 32;                // 2 for BM=64, 1 for BM=32
    constexpr uint32_t W_HALF_BYTES  = 128u * 64u * 2u; // 16,384 B
    constexpr uint32_t X_STAGE_BYTES = BM * 64u * 2u;   //  8,192 B (BM=64) / 4,096 B (BM=32)
    constexpr uint32_t X_BASE_OFF    = 2u * W_HALF_BYTES; // 32,768 B

    const int tok_base = static_cast<int>(blockIdx.x) * BM;
    if (tok_base >= T || H <= 0) return;

    extern __shared__ __align__(16) uint8_t smem_buf[];

    // 4 E-tiles (2 from W_lo [0..127], 2 from W_hi [128..255]) x TM_TILES T-tiles x 4 floats
    float d[4][TM_TILES][4];
    #pragma unroll
    for (int re = 0; re < 4; ++re) {
        #pragma unroll
        for (int tm = 0; tm < TM_TILES; ++tm) {
            d[re][tm][0] = 0.0f;
            d[re][tm][1] = 0.0f;
            d[re][tm][2] = 0.0f;
            d[re][tm][3] = 0.0f;
        }
    }

    const uint32_t sh_base    = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    const uint32_t tid_u      = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp_u     = tid_u >> 5;
    const uint32_t lane_u     = tid_u & 31u;
    const uint32_t lane_r7    = lane_u & 7u;
    const uint32_t row0       = tid_u >> 3;  // 0..31
    const uint32_t c16        = tid_u & 7u;  // 0..7 (16B = 8 BF16 chunk)
    const uint32_t cp_off     = (row0 << 7) + ((c16 ^ (row0 & 7u)) << 4);
    const size_t   H_bytes    = static_cast<size_t>(H) << 1;
    const size_t   stride32_B = H_bytes << 5;
    const size_t   c16_bytes  = static_cast<size_t>(c16) << 4;

    const uint32_t dst_w_lo = sh_base + cp_off;
    const uint32_t dst_w_hi = sh_base + W_HALF_BYTES + cp_off;
    const uint32_t dst_x_s0 = sh_base + X_BASE_OFF + cp_off;
    const uint32_t dst_x_s1 = sh_base + X_BASE_OFF + X_STAGE_BYTES + cp_off;

    const uint8_t* wp_lo_0 = reinterpret_cast<const uint8_t*>(W_gate) + static_cast<size_t>(row0) * H_bytes + c16_bytes;
    const uint8_t* wp_hi_0 = wp_lo_0 + (stride32_B << 2); // +128 rows

    const int tg0 = tok_base + static_cast<int>(row0);
    const bool pred0 = (tg0 < T);
    const uint8_t* xp0_0 = reinterpret_cast<const uint8_t*>(X)
                         + static_cast<size_t>(pred0 ? tg0 : (T - 1)) * H_bytes + c16_bytes;
    const int tg1 = tg0 + 32;
    const bool pred1 = (X_PASSES == 2) && (tg1 < T);
    const uint8_t* xp1_0 = (X_PASSES == 2)
                         ? (reinterpret_cast<const uint8_t*>(X)
                            + static_cast<size_t>(pred1 ? tg1 : (T - 1)) * H_bytes + c16_bytes)
                         : nullptr;

    auto issue_w_lo_and_x = [&](uint32_t x_dst, size_t k_byte_off) {
        const uint8_t* wp = wp_lo_0 + k_byte_off;
        uint32_t dst_w = dst_w_lo;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            router_v4_cp_async_ca_16_l2_256b(dst_w, wp);
            dst_w += 4096u;
            wp    += stride32_B;
        }
        router_v2_cp_async_cg_16_pred(x_dst, xp0_0 + k_byte_off, pred0);
        if constexpr (X_PASSES == 2) {
            router_v2_cp_async_cg_16_pred(x_dst + 4096u, xp1_0 + k_byte_off, pred1);
        }
        router_v2_cp_async_commit();
    };

    auto issue_w_hi = [&](size_t k_byte_off) {
        const uint8_t* wp = wp_hi_0 + k_byte_off;
        uint32_t dst_w = dst_w_hi;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            router_v4_cp_async_ca_16_l2_256b(dst_w, wp);
            dst_w += 4096u;
            wp    += stride32_B;
        }
        router_v2_cp_async_commit();
    };

    const uint32_t w_lo_row = sh_base + (((warp_u >> 1) * 32u + (lane_u & 15u)) << 7);
    const uint32_t w_hi_row = w_lo_row + W_HALF_BYTES;
    const uint32_t x_row_off = (((warp_u & 1u) * static_cast<uint32_t>(BM / 2) + lane_r7) << 7);
    const uint32_t x_s0_row = sh_base + X_BASE_OFF + x_row_off;
    const uint32_t x_s1_row = x_s0_row + X_STAGE_BYTES;

    auto compute_half = [&](uint32_t w_row_base, uint32_t x_row_base, int d_off) {
        #pragma unroll
        for (uint32_t ks_idx = 0u; ks_idx < 4u; ++ks_idx) {
            const uint32_t k_pair    = ks_idx << 1;
            const uint32_t x_col_off = ((k_pair + ((lane_u >> 3) & 1u)) ^ lane_r7) << 4;
            const uint32_t w_col_off = ((k_pair + (lane_u >> 4)) ^ lane_r7) << 4;

            uint32_t b0[TM_TILES], b1[TM_TILES];
            #pragma unroll
            for (int tm = 0; tm < TM_TILES; ++tm) {
                const uint32_t ax = x_row_base + static_cast<uint32_t>(tm) * 1024u + x_col_off;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0[tm]), "=r"(b1[tm]) : "r"(ax));
            }

            // Software-pipelined ldmatrix: preload BOTH re=0 and re=1 of this W-half before MMA burst!
            uint32_t a00, a01, a02, a03;
            uint32_t a10, a11, a12, a13;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a00), "=r"(a01), "=r"(a02), "=r"(a03) : "r"(w_row_base + w_col_off));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a10), "=r"(a11), "=r"(a12), "=r"(a13) : "r"(w_row_base + 2048u + w_col_off));

            #pragma unroll
            for (int tm = 0; tm < TM_TILES; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d[d_off][tm][0]), "+f"(d[d_off][tm][1]),
                      "+f"(d[d_off][tm][2]), "+f"(d[d_off][tm][3])
                    : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b0[tm]), "r"(b1[tm]));
            }
            #pragma unroll
            for (int tm = 0; tm < TM_TILES; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d[d_off + 1][tm][0]), "+f"(d[d_off + 1][tm][1]),
                      "+f"(d[d_off + 1][tm][2]), "+f"(d[d_off + 1][tm][3])
                    : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b0[tm]), "r"(b1[tm]));
            }
        }
    };

    // Prologue: load W_lo(k0=0) + X(k0=0)
    issue_w_lo_and_x(dst_x_s0, 0u);
    router_v2_cp_async_wait<0>();
    __syncthreads();

    // 2-stage pipelined K-loop (BK=64, 100% overlap of W_hi behind W_lo and W_lo+X behind W_hi!)
    for (int k0 = 0; k0 < H; k0 += 64) {
        const size_t k_byte_off = static_cast<size_t>(k0) << 1;
        const bool cur_s1 = (((static_cast<uint32_t>(k0) >> 6) & 1u) != 0u);
        const uint32_t x_cur_row = cur_s1 ? x_s1_row : x_s0_row;
        const uint32_t x_nxt_dst = cur_s1 ? dst_x_s0 : dst_x_s1;

        // Phase A: overlap W_hi(k0) prefetch with W_lo(k0) x X(k0)
        issue_w_hi(k_byte_off);
        compute_half(w_lo_row, x_cur_row, 0);
        router_v2_cp_async_wait<0>();
        __syncthreads();

        // Phase B: overlap W_lo(k0+64) + X(k0+64) prefetch with W_hi(k0) x X(k0)
        if (k0 + 64 < H) {
            issue_w_lo_and_x(x_nxt_dst, k_byte_off + 128u);
        }
        compute_half(w_hi_row, x_cur_row, 2);
        if (k0 + 64 < H) {
            router_v2_cp_async_wait<0>();
        }
        __syncthreads();
    }

    // Epilogue SMEM overlay (34,304 B <= 40,960 B <= 49,152 B!):
    //   sh_logits[32][260] (0 bank conflicts on both MMA-store and warp-read!)
    //   sh_cnt[256]        (per-CTA expert histogram shared across both passes for BM=64)
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int we   = warp >> 1;
    const int wt   = warp & 1;
    const int lane = tid & 31;

    float*    sh_logits = reinterpret_cast<float*>(smem_buf);
    uint32_t* sh_cnt    = reinterpret_cast<uint32_t*>(smem_buf + 32u * 260u * sizeof(float));
    sh_cnt[tid] = 0u;

    const int g = lane >> 2;
    const int t = lane & 3;

    auto run_softmax_topk_32 = [&](int pass_tok_off) {
        // 8 warps x 4 tokens/warp = 32 tokens
        for (int j = 0; j < 4; ++j) {
            const int tl = warp * 4 + j;
            const int tg = tok_base + pass_tok_off + tl;
            if (tg >= T) break;

            const float* lrow = sh_logits + tl * 260;
            float p[8];
            float lmax = -1e30f;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                p[q] = lrow[q * 32 + lane];
                lmax = fmaxf(lmax, p[q]);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));

            float lsum = 0.0f;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                p[q] = __expf(p[q] - lmax);
                lsum += p[q];
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
            const float inv_sum = 1.0f / fmaxf(lsum, 1e-30f);
            #pragma unroll
            for (int q = 0; q < 8; ++q) p[q] *= inv_sum;

            int   my_e  = 0;
            float my_w  = 0.0f;
            float w_sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                float bval = -1.0f;
                int   bidx = 1000000;
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int e = q * 32 + lane;
                    if (p[q] > bval || (p[q] == bval && e < bidx)) {
                        bval = p[q];
                        bidx = e;
                    }
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bval, o);
                    const int   oi = __shfl_xor_sync(0xffffffffu, bidx, o);
                    if (ov > bval || (ov == bval && oi < bidx)) {
                        bval = ov;
                        bidx = oi;
                    }
                }
                if (lane == k) {
                    my_e = bidx;
                    my_w = bval;
                }
                w_sum += bval;
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    if (q * 32 + lane == bidx) p[q] = -2.0f;
                }
            }

            if (lane < K) {
                if (my_e < 0 || my_e >= 256) my_e = lane;
                const float inv_w = 1.0f / fmaxf(w_sum, 1e-9f);
                const size_t slot = static_cast<size_t>(tg) * K + lane;
                raw_exp[slot]    = my_e;
                raw_w[slot]      = my_w * inv_w;
                const uint32_t lr = atomicAdd(&sh_cnt[my_e], 1u);
                local_rank[slot] = static_cast<uint8_t>(lr);
            }
        }
    };

    auto store_logits_to_smem = [&](int t_warp_off) {
        #pragma unroll
        for (int re = 0; re < 4; ++re) {
            const int e_half = (re >> 1) * 128;
            const int e_loc  = (re & 1) * 16;
            const int e0 = e_half + we * 32 + e_loc + g;
            const int e1 = e0 + 8;
            #pragma unroll
            for (int tm = 0; tm < TM_TILES; ++tm) {
                const int tl0 = t_warp_off + tm * 8 + t * 2;
                const int tl1 = tl0 + 1;
                sh_logits[tl0 * 260 + e0] = d[re][tm][0];
                sh_logits[tl1 * 260 + e0] = d[re][tm][1];
                sh_logits[tl0 * 260 + e1] = d[re][tm][2];
                sh_logits[tl1 * 260 + e1] = d[re][tm][3];
            }
        }
    };

    if constexpr (BM == 32) {
        store_logits_to_smem(wt * 16);
        __syncthreads();
        run_softmax_topk_32(0);
        __syncthreads();
    } else {
        // 2-pass epilogue keeps SMEM <= 48.0 KB for 2 CTAs/SM!
        if (wt == 0) store_logits_to_smem(0);
        __syncthreads();
        run_softmax_topk_32(0);
        __syncthreads();
        if (wt == 1) store_logits_to_smem(0);
        __syncthreads();
        run_softmax_topk_32(32);
        __syncthreads();
    }

    // Flush per-CTA histogram: at most 1 global atomicAdd per expert per CTA (0 if c == 0!)
    const uint32_t c = sh_cnt[tid];
    const int32_t off = (c > 0u) ? atomicAdd(&exp_counts[tid], static_cast<int32_t>(c)) : 0;
    cta_off[static_cast<size_t>(blockIdx.x) * 256 + tid] = off;
}

template <int BM = 64>
inline void router_prefill_v4_ensure_smem() {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(
            router_gate_softmax_topk_1pass_v4_kernel<BM>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(router_prefill_v4_smem_bytes<BM>()));
        configured = true;
    }
}

// Track A Rank 4 (A4-P3) cross-TU hook for router v4 BM=32 + fused shared_expert_gate `g_sh`
using RouterA4V4GshFn = bool(*)(
    const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, float*,
    int32_t*, float*, uint8_t*, int32_t*, int32_t*, int, int, int, cudaStream_t);

inline std::atomic<RouterA4V4GshFn>& router_a4_v4_gsh_hook() noexcept {
    static std::atomic<RouterA4V4GshFn> fn{nullptr};
    return fn;
}

template <int BM = 64>
inline void launch_router_prefill_v4(
    const __nv_bfloat16* X,            // [T, H] BF16
    const __nv_bfloat16* W_gate,       // [E, H] BF16 (E == 256)
    int32_t*             raw_exp,      // [T * K]
    float*               raw_w,        // [T * K]
    uint8_t*             local_rank,   // [T * K]
    int32_t*             cta_off,      // [ceil(T / BM) * 256]
    int32_t*             exp_counts,   // [256] (zeroed once before first call; auto-reset per launch)
    int32_t*             exp_offsets,  // [256]
    int32_t*             d_U_active,   // [1] (optional)
    int32_t*             active_exp,   // [256] (optional)
    int32_t*             tok_offsets,  // [257]
    int32_t*             tok_ids,      // [T * K]
    float*               tok_weights,  // [T * K]
    int32_t*             tok_slot_map, // [T * K] (optional)
    int32_t*             tile_exp,     // [max_tiles]
    int32_t*             tile_m_off,   // [max_tiles]
    int32_t*             tile_m_len,   // [max_tiles]
    int32_t*             d_num_tiles,  // [1]
    int T, int H, int E, int K,
    int tile_m = 64,
    cudaStream_t stream = nullptr,
    const __nv_bfloat16* w_sh_gate = nullptr,
    float*               gsh_out   = nullptr,
    bool*                out_did_gsh = nullptr
) {
    static_assert(BM == 32 || BM == 64, "launch_router_prefill_v4 supports BM in {32, 64}");
    if (out_did_gsh != nullptr) *out_did_gsh = false;
    if (T <= 0 || H <= 0 || E != 256 || (H & 63) != 0 || K <= 0 || K > 8) return;

    const int n_ctas = (T + BM - 1) / BM;
    bool ran_fused_gsh = false;
    if constexpr (BM == 32) {
        if (w_sh_gate != nullptr && gsh_out != nullptr) {
            if (auto hook = router_a4_v4_gsh_hook().load(std::memory_order_acquire)) {
                ran_fused_gsh = hook(X, W_gate, w_sh_gate, gsh_out, raw_exp, raw_w, local_rank, exp_counts, cta_off, T, H, K, stream);
                if (ran_fused_gsh && out_did_gsh != nullptr) *out_did_gsh = true;
            }
        }
    }
    if (!ran_fused_gsh) {
        router_prefill_v4_ensure_smem<BM>();
        const size_t smem_bytes = router_prefill_v4_smem_bytes<BM>();
        router_gate_softmax_topk_1pass_v4_kernel<BM><<<n_ctas, 256, smem_bytes, stream>>>(
            X, W_gate, raw_exp, raw_w, local_rank, exp_counts, cta_off, T, H, K);
    }

    if (tile_m == 128) {
        router_prefill_prefix_tiles_v2_kernel<128><<<1, 256, 0, stream>>>(
            exp_counts, d_U_active, active_exp, tok_offsets, exp_offsets,
            tile_exp, tile_m_off, tile_m_len, d_num_tiles, E);
    } else {
        router_prefill_prefix_tiles_v2_kernel<64><<<1, 256, 0, stream>>>(
            exp_counts, d_U_active, active_exp, tok_offsets, exp_offsets,
            tile_exp, tile_m_off, tile_m_len, d_num_tiles, E);
    }

    router_prefill_scatter_v2_kernel<BM><<<n_ctas, 256, 0, stream>>>(
        raw_exp, raw_w, local_rank, exp_offsets, cta_off,
        tok_ids, tok_weights, tok_slot_map, T, K);
}

// ============================================================================
// Wave H3 (WT-H3C, v5): Blackwell sm_120a 2x-Rate FP16-Accum Prefill Router (`BM=32, BK=64`)
//   - Launches 256 CTAs @ T=8192 & 128 CTAs @ T=4096 (<= 40.25 KB SMEM -> 2 CTAs/SM on 170 SMs!)
//   - Converts BF16 -> FP16 in registers after async-pipelined `LDG.128` (`__ldg`) prefetch behind MMA,
//     writing swizzled FP16 tiles (`STS.128`) into half-staged `sh_W_lo/hi` (32 KB) + double-buffered
//     `sh_X[2]` (8 KB) + `sh_x_sc[2]` (256 B) = 41,216 B total (ZERO extra barriers vs v4!).
//   - Runs native consumer-Blackwell 2x-throughput `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`
//     promoted to FP32 every `BK=64` half (4 MMAs) with per-token-tile dynamic safe scaling
//     (`sc = max(amax / 16, 1.0f)` -> `|x_fp16| <= 16.0f`, mathematically impossible to overflow FP16
//     even on extreme `X in [-1000, +1000]` outliers, while exact `sc == 1.0f` for normal `|X| <= 16`!).
//   - Keeps `X` L2-normal (NO `evict_first`) so `X` (33.5 MB) stays L2-hot for the MoE quantizer right after!
//   - Controlled by `OPTC_ROUTER_PREFILL_V5` (default ON = 1: auto v5<32> for T >= 4096;
//     set `0` to disable -> v4<32>/v2<32>, `32` to force v5<32> for all T >= 512).
// ============================================================================
inline int optc_router_prefill_v5_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_ROUTER_PREFILL_V5");
        if (!v || !*v) return 0; // default OFF: v4<32> hits 3.34ms with 0 mismatches vs v5 3.26ms with 0.32% drift
        if ((v[0] == '0' && v[1] == '\0') ||
            v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        const int n = std::atoi(v);
        if (n == 32) return 32;
        return 1;
    }();
    return mode;
}

inline bool optc_router_prefill_v5() noexcept {
    return optc_router_prefill_v5_mode() != 0;
}

__device__ __forceinline__ uint4 router_v5_cvt_bf16_u4_to_fp16_u4(uint4 in) {
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&in);
    uint4 out;
    auto* h = reinterpret_cast<__half2*>(&out);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(b[q]);
        h[q] = __floats2half2_rn(f.x, f.y);
    }
    return out;
}

template <int BM = 32>
constexpr size_t router_prefill_v5_smem_bytes() {
    static_assert(BM == 32, "router_prefill_v5 supports BM == 32");
    constexpr size_t kGemmBytes = (2u * 128u + 2u * BM) * 64u * sizeof(__half)
                                + 2u * BM * sizeof(float); // 41,216 B (40.25 KB <= 48 KB -> 2 CTAs/SM!)
    constexpr size_t kEpiBytes  = 32u * 260u * sizeof(float) + 256u * sizeof(uint32_t); // 34,304 B
    return (kGemmBytes > kEpiBytes) ? kGemmBytes : kEpiBytes;
}

template <int BM = 32>
__global__ __launch_bounds__(256, 2)
void router_gate_softmax_topk_1pass_v5_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, H] BF16
    const __nv_bfloat16* __restrict__ W_gate,     // [256, H] BF16
    int32_t*             __restrict__ raw_exp,    // [T * K]
    float*               __restrict__ raw_w,      // [T * K]
    uint8_t*             __restrict__ local_rank, // [T * K] (intra-CTA rank in [0, BM-1])
    int32_t*             __restrict__ exp_counts, // [256] (zeroed beforehand, reset by prefix_tiles_v2)
    int32_t*             __restrict__ cta_off,    // [gridDim.x * 256]
    int T, int H, int K
) {
    static_assert(BM == 32, "router_gate_softmax_topk_1pass_v5_kernel supports BM == 32");
    constexpr int TM_TILES           = BM / 16;             // 2
    constexpr uint32_t W_HALF_BYTES  = 128u * 64u * 2u;     // 16,384 B
    constexpr uint32_t X_STAGE_BYTES = BM * 64u * 2u;       //  4,096 B
    constexpr uint32_t X_BASE_OFF    = 2u * W_HALF_BYTES;   // 32,768 B
    constexpr uint32_t X_SC_OFF      = X_BASE_OFF + 2u * X_STAGE_BYTES; // 40,960 B

    const int tok_base = static_cast<int>(blockIdx.x) * BM;
    if (tok_base >= T || H <= 0) return;

    extern __shared__ __align__(16) uint8_t smem_buf[];

    // 4 E-tiles (2 from W_lo [0..127], 2 from W_hi [128..255]) x 2 T-tiles x 4 FP32 accumulators (32 regs)
    float d[4][TM_TILES][4];
    #pragma unroll
    for (int re = 0; re < 4; ++re) {
        #pragma unroll
        for (int tm = 0; tm < TM_TILES; ++tm) {
            d[re][tm][0] = 0.0f;
            d[re][tm][1] = 0.0f;
            d[re][tm][2] = 0.0f;
            d[re][tm][3] = 0.0f;
        }
    }

    const uint32_t sh_base    = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    const uint32_t tid_u      = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp_u     = tid_u >> 5;
    const uint32_t lane_u     = tid_u & 31u;
    const uint32_t lane_r7    = lane_u & 7u;
    const uint32_t row0       = tid_u >> 3;  // 0..31
    const uint32_t c16        = tid_u & 7u;  // 0..7 (16B = 8 BF16/FP16 chunk)
    const uint32_t cp_off     = (row0 << 7) + ((c16 ^ (row0 & 7u)) << 4);
    const size_t   H_bytes    = static_cast<size_t>(H) << 1;
    const size_t   stride32_B = H_bytes << 5;
    const size_t   c16_bytes  = static_cast<size_t>(c16) << 4;

    uint8_t* sh_w_lo_dst = smem_buf + cp_off;
    uint8_t* sh_w_hi_dst = smem_buf + W_HALF_BYTES + cp_off;
    uint8_t* sh_x_s0_dst = smem_buf + X_BASE_OFF + cp_off;
    uint8_t* sh_x_s1_dst = smem_buf + X_BASE_OFF + X_STAGE_BYTES + cp_off;
    float*   sh_x_sc_s0  = reinterpret_cast<float*>(smem_buf + X_SC_OFF);
    float*   sh_x_sc_s1  = sh_x_sc_s0 + BM;

    const uint8_t* wp_lo_0 = reinterpret_cast<const uint8_t*>(W_gate) + static_cast<size_t>(row0) * H_bytes + c16_bytes;
    const uint8_t* wp_hi_0 = wp_lo_0 + (stride32_B << 2); // +128 rows

    const int  tg0   = tok_base + static_cast<int>(row0);
    const bool pred0 = (tg0 < T);
    const uint8_t* xp0_0 = reinterpret_cast<const uint8_t*>(X)
                         + static_cast<size_t>(pred0 ? tg0 : (T - 1)) * H_bytes + c16_bytes;

    auto load_w_half = [&](const uint8_t* wp_base, size_t k_byte_off, uint4 w_buf[4]) {
        const uint8_t* wp = wp_base + k_byte_off;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            w_buf[p] = __ldg(reinterpret_cast<const uint4*>(wp));
            wp += stride32_B;
        }
    };

    auto store_w_half_fp16 = [&](uint8_t* dst_base, const uint4 w_buf[4]) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            *reinterpret_cast<uint4*>(dst_base + static_cast<size_t>(p) * 4096u) =
                router_v5_cvt_bf16_u4_to_fp16_u4(w_buf[p]);
        }
    };

    auto store_x_fp16_scaled = [&](uint8_t* dst_x, float* dst_sc, uint4 x_raw) {
        const auto* bx = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
        float fx[8];
        float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(bx[q]);
            fx[q * 2 + 0] = f.x;
            fx[q * 2 + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        // 8 lanes (c16 = 0..7) span all 64 elements of row `row0` for this BK=64 tile!
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
        const float sc     = fmaxf(amax * 0.0625f, 1.0f);
        const float inv_sc = (sc > 1.0f) ? __frcp_rn(sc) : 1.0f;
        uint4 x_fp16;
        auto* hx = reinterpret_cast<__half2*>(&x_fp16);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            hx[q] = __floats2half2_rn(fx[q * 2 + 0] * inv_sc, fx[q * 2 + 1] * inv_sc);
        }
        *reinterpret_cast<uint4*>(dst_x) = x_fp16;
        if (c16 == 0u) dst_sc[row0] = sc;
    };

    const uint32_t w_lo_row  = sh_base + (((warp_u >> 1) * 32u + (lane_u & 15u)) << 7);
    const uint32_t w_hi_row  = w_lo_row + W_HALF_BYTES;
    const uint32_t x_row_off = (((warp_u & 1u) * static_cast<uint32_t>(BM / 2) + lane_r7) << 7);
    const uint32_t x_s0_row  = sh_base + X_BASE_OFF + x_row_off;
    const uint32_t x_s1_row  = x_s0_row + X_STAGE_BYTES;
    const int t_warp_base    = static_cast<int>(warp_u & 1u) * (BM / 2);
    const int t_lane         = static_cast<int>(lane_u & 3u);

    auto compute_half_fp16 = [&](uint32_t w_row_base, uint32_t x_row_base, const float* x_sc_cur, int d_off) {
        uint32_t dh0[TM_TILES][2];
        uint32_t dh1[TM_TILES][2];
        #pragma unroll
        for (int tm = 0; tm < TM_TILES; ++tm) {
            dh0[tm][0] = 0u; dh0[tm][1] = 0u;
            dh1[tm][0] = 0u; dh1[tm][1] = 0u;
        }

        #pragma unroll
        for (uint32_t ks_idx = 0u; ks_idx < 4u; ++ks_idx) {
            const uint32_t k_pair    = ks_idx << 1;
            const uint32_t x_col_off = ((k_pair + ((lane_u >> 3) & 1u)) ^ lane_r7) << 4;
            const uint32_t w_col_off = ((k_pair + (lane_u >> 4)) ^ lane_r7) << 4;

            uint32_t b0[TM_TILES], b1[TM_TILES];
            #pragma unroll
            for (int tm = 0; tm < TM_TILES; ++tm) {
                const uint32_t ax = x_row_base + static_cast<uint32_t>(tm) * 1024u + x_col_off;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0[tm]), "=r"(b1[tm]) : "r"(ax));
            }

            uint32_t a00, a01, a02, a03;
            uint32_t a10, a11, a12, a13;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a00), "=r"(a01), "=r"(a02), "=r"(a03) : "r"(w_row_base + w_col_off));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a10), "=r"(a11), "=r"(a12), "=r"(a13) : "r"(w_row_base + 2048u + w_col_off));

            #pragma unroll
            for (int tm = 0; tm < TM_TILES; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh0[tm][0]), "+r"(dh0[tm][1])
                    : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b0[tm]), "r"(b1[tm]));
            }
            #pragma unroll
            for (int tm = 0; tm < TM_TILES; ++tm) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(dh1[tm][0]), "+r"(dh1[tm][1])
                    : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b0[tm]), "r"(b1[tm]));
            }
        }

        // Promote BK=64 FP16 accumulators -> FP32 with exact per-token safe scale
        #pragma unroll
        for (int tm = 0; tm < TM_TILES; ++tm) {
            const int tl0 = t_warp_base + tm * 8 + t_lane * 2;
            const float2 sc = *reinterpret_cast<const float2*>(x_sc_cur + tl0);
            const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm][0]));
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&dh0[tm][1]));
            d[d_off][tm][0]     = fmaf(f00.x, sc.x, d[d_off][tm][0]);
            d[d_off][tm][1]     = fmaf(f00.y, sc.y, d[d_off][tm][1]);
            d[d_off][tm][2]     = fmaf(f01.x, sc.x, d[d_off][tm][2]);
            d[d_off][tm][3]     = fmaf(f01.y, sc.y, d[d_off][tm][3]);
            const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm][0]));
            const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&dh1[tm][1]));
            d[d_off + 1][tm][0] = fmaf(f10.x, sc.x, d[d_off + 1][tm][0]);
            d[d_off + 1][tm][1] = fmaf(f10.y, sc.y, d[d_off + 1][tm][1]);
            d[d_off + 1][tm][2] = fmaf(f11.x, sc.x, d[d_off + 1][tm][2]);
            d[d_off + 1][tm][3] = fmaf(f11.y, sc.y, d[d_off + 1][tm][3]);
        }
    };

    // Prologue: load W_lo(k0=0) + X(k0=0), convert BF16->FP16, stage into SMEM
    uint4 w_buf[4];
    load_w_half(wp_lo_0, 0u, w_buf);
    uint4 x_buf = pred0 ? __ldg(reinterpret_cast<const uint4*>(xp0_0)) : make_uint4(0u, 0u, 0u, 0u);
    store_w_half_fp16(sh_w_lo_dst, w_buf);
    store_x_fp16_scaled(sh_x_s0_dst, sh_x_sc_s0, x_buf);
    __syncthreads();

    // 2-stage pipelined K-loop (BK=64, LDG.128 prefetches overlapped behind 2x-rate FP16 MMAs!)
    for (int k0 = 0; k0 < H; k0 += 64) {
        const size_t   k_byte_off = static_cast<size_t>(k0) << 1;
        const bool     cur_s1     = (((static_cast<uint32_t>(k0) >> 6) & 1u) != 0u);
        const uint32_t x_cur_row  = cur_s1 ? x_s1_row : x_s0_row;
        const float*   x_sc_cur   = cur_s1 ? sh_x_sc_s1 : sh_x_sc_s0;
        uint8_t*       x_nxt_dst  = cur_s1 ? sh_x_s0_dst : sh_x_s1_dst;
        float*         x_sc_nxt   = cur_s1 ? sh_x_sc_s0 : sh_x_sc_s1;

        // Phase A: overlap W_hi(k0) LDG.128 prefetch with W_lo(k0) x X(k0) FP16 MMAs
        load_w_half(wp_hi_0, k_byte_off, w_buf);
        compute_half_fp16(w_lo_row, x_cur_row, x_sc_cur, 0);
        store_w_half_fp16(sh_w_hi_dst, w_buf);
        __syncthreads();

        // Phase B: overlap W_lo(k0+64) + X(k0+64) LDG.128 prefetch with W_hi(k0) x X(k0) FP16 MMAs
        const bool has_next = (k0 + 64 < H);
        if (has_next) {
            load_w_half(wp_lo_0, k_byte_off + 128u, w_buf);
            x_buf = pred0 ? __ldg(reinterpret_cast<const uint4*>(xp0_0 + k_byte_off + 128u))
                          : make_uint4(0u, 0u, 0u, 0u);
        }
        compute_half_fp16(w_hi_row, x_cur_row, x_sc_cur, 2);
        if (has_next) {
            store_w_half_fp16(sh_w_lo_dst, w_buf);
            store_x_fp16_scaled(x_nxt_dst, x_sc_nxt, x_buf);
        }
        __syncthreads();
    }

    // Epilogue SMEM overlay (34,304 B <= 41,216 B, 1-pass for BM=32!):
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int we   = warp >> 1;
    const int wt   = warp & 1;
    const int lane = tid & 31;

    float*    sh_logits = reinterpret_cast<float*>(smem_buf);
    uint32_t* sh_cnt    = reinterpret_cast<uint32_t*>(smem_buf + 32u * 260u * sizeof(float));
    sh_cnt[tid] = 0u;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int t_off = wt * 16;

    #pragma unroll
    for (int re = 0; re < 4; ++re) {
        const int e_half = (re >> 1) * 128;
        const int e_loc  = (re & 1) * 16;
        const int e0 = e_half + we * 32 + e_loc + g;
        const int e1 = e0 + 8;
        #pragma unroll
        for (int tm = 0; tm < TM_TILES; ++tm) {
            const int tl0 = t_off + tm * 8 + t * 2;
            const int tl1 = tl0 + 1;
            sh_logits[tl0 * 260 + e0] = d[re][tm][0];
            sh_logits[tl1 * 260 + e0] = d[re][tm][1];
            sh_logits[tl0 * 260 + e1] = d[re][tm][2];
            sh_logits[tl1 * 260 + e1] = d[re][tm][3];
        }
    }
    __syncthreads();

    // 8 warps x 4 tokens/warp = 32 tokens
    for (int j = 0; j < 4; ++j) {
        const int tl = warp * 4 + j;
        const int tg = tok_base + tl;
        if (tg >= T) break;

        const float* lrow = sh_logits + tl * 260;
        float p[8];
        float lmax = -1e30f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            p[q] = lrow[q * 32 + lane];
            lmax = fmaxf(lmax, p[q]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));

        float lsum = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            p[q] = __expf(p[q] - lmax);
            lsum += p[q];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
        const float inv_sum = __frcp_rn(fmaxf(lsum, 1e-30f));
        #pragma unroll
        for (int q = 0; q < 8; ++q) p[q] *= inv_sum;

        int   my_e  = 0;
        float my_w  = 0.0f;
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bval = -1.0f;
            int   bidx = 1000000;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int e = q * 32 + lane;
                if (p[q] > bval || (p[q] == bval && e < bidx)) {
                    bval = p[q];
                    bidx = e;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bval, o);
                const int   oi = __shfl_xor_sync(0xffffffffu, bidx, o);
                if (ov > bval || (ov == bval && oi < bidx)) {
                    bval = ov;
                    bidx = oi;
                }
            }
            if (lane == k) {
                my_e = bidx;
                my_w = bval;
            }
            w_sum += bval;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (q * 32 + lane == bidx) p[q] = -2.0f;
            }
        }

        if (lane < K) {
            const float inv_w = __frcp_rn(fmaxf(w_sum, 1e-9f));
            const size_t slot = static_cast<size_t>(tg) * K + lane;
            raw_exp[slot]    = my_e;
            raw_w[slot]      = my_w * inv_w;
            const uint32_t lr = atomicAdd(&sh_cnt[my_e], 1u);
            local_rank[slot] = static_cast<uint8_t>(lr);
        }
    }
    __syncthreads();

    // Flush per-CTA histogram: at most 1 global atomicAdd per expert per CTA (0 if c == 0!)
    const uint32_t c = sh_cnt[tid];
    const int32_t off = (c > 0u) ? atomicAdd(&exp_counts[tid], static_cast<int32_t>(c)) : 0;
    cta_off[static_cast<size_t>(blockIdx.x) * 256 + tid] = off;
}

template <int BM = 32>
inline void router_prefill_v5_ensure_smem() {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(
            router_gate_softmax_topk_1pass_v5_kernel<BM>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(router_prefill_v5_smem_bytes<BM>()));
        configured = true;
    }
}

template <int BM = 32>
inline void launch_router_prefill_v5(
    const __nv_bfloat16* X,            // [T, H] BF16
    const __nv_bfloat16* W_gate,       // [E, H] BF16 (E == 256)
    int32_t*             raw_exp,      // [T * K]
    float*               raw_w,        // [T * K]
    uint8_t*             local_rank,   // [T * K]
    int32_t*             cta_off,      // [ceil(T / BM) * 256]
    int32_t*             exp_counts,   // [256] (zeroed once before first call; auto-reset per launch)
    int32_t*             exp_offsets,  // [256]
    int32_t*             d_U_active,   // [1] (optional)
    int32_t*             active_exp,   // [256] (optional)
    int32_t*             tok_offsets,  // [257]
    int32_t*             tok_ids,      // [T * K]
    float*               tok_weights,  // [T * K]
    int32_t*             tok_slot_map, // [T * K] (optional)
    int32_t*             tile_exp,     // [max_tiles]
    int32_t*             tile_m_off,   // [max_tiles]
    int32_t*             tile_m_len,   // [max_tiles]
    int32_t*             d_num_tiles,  // [1]
    int T, int H, int E, int K,
    int tile_m = 64,
    cudaStream_t stream = nullptr
) {
    static_assert(BM == 32, "launch_router_prefill_v5 supports BM == 32");
    if (T <= 0 || H <= 0 || E != 256 || (H & 63) != 0 || K <= 0 || K > 8) return;

    router_prefill_v5_ensure_smem<BM>();
    const int n_ctas = (T + BM - 1) / BM;
    const size_t smem_bytes = router_prefill_v5_smem_bytes<BM>();

    router_gate_softmax_topk_1pass_v5_kernel<BM><<<n_ctas, 256, smem_bytes, stream>>>(
        X, W_gate, raw_exp, raw_w, local_rank, exp_counts, cta_off, T, H, K);

    if (tile_m == 128) {
        router_prefill_prefix_tiles_v2_kernel<128><<<1, 256, 0, stream>>>(
            exp_counts, d_U_active, active_exp, tok_offsets, exp_offsets,
            tile_exp, tile_m_off, tile_m_len, d_num_tiles, E);
    } else {
        router_prefill_prefix_tiles_v2_kernel<64><<<1, 256, 0, stream>>>(
            exp_counts, d_U_active, active_exp, tok_offsets, exp_offsets,
            tile_exp, tile_m_off, tile_m_len, d_num_tiles, E);
    }

    router_prefill_scatter_v2_kernel<BM><<<n_ctas, 256, 0, stream>>>(
        raw_exp, raw_w, local_rank, exp_offsets, cta_off,
        tok_ids, tok_weights, tok_slot_map, T, K);
}

inline void launch_router_prefill_v3(
    const __nv_bfloat16* X,            // [T, H] BF16
    const __nv_bfloat16* W_gate,       // [E, H] BF16 (E == 256)
    int32_t*             raw_exp,      // [T * K]
    float*               raw_w,        // [T * K]
    uint8_t*             local_rank,   // [T * K]
    int32_t*             cta_off,      // [ceil(T / 16) * 256] when v3 active
    int32_t*             exp_counts,   // [256] (zeroed once before first call; auto-reset per launch)
    int32_t*             exp_offsets,  // [256]
    int32_t*             d_U_active,   // [1] (optional)
    int32_t*             active_exp,   // [256] (optional)
    int32_t*             tok_offsets,  // [257]
    int32_t*             tok_ids,      // [T * K]
    float*               tok_weights,  // [T * K]
    int32_t*             tok_slot_map, // [T * K] (optional)
    int32_t*             tile_exp,     // [max_tiles]
    int32_t*             tile_m_off,   // [max_tiles]
    int32_t*             tile_m_len,   // [max_tiles]
    int32_t*             d_num_tiles,  // [1]
    int T, int H, int E, int K,
    int tile_m = 64,
    cudaStream_t stream = nullptr,
    const __nv_bfloat16* w_sh_gate = nullptr,
    float*               gsh_out   = nullptr,
    bool*                out_did_gsh = nullptr
) {
    if (out_did_gsh != nullptr) *out_did_gsh = false;
    if (T <= 0 || H <= 0 || E != 256 || (H & 31) != 0 || K <= 0 || K > 8) return;

    if (!optc_router_prefill_v3() && (H & 63) == 0) {
        const int v5_mode = optc_router_prefill_v5_mode();
        if (v5_mode != 0 && (v5_mode == 32 || T >= 4096)) {
            launch_router_prefill_v5<32>(
                X, W_gate, raw_exp, raw_w, local_rank, cta_off,
                exp_counts, exp_offsets, d_U_active, active_exp, tok_offsets,
                tok_ids, tok_weights, tok_slot_map,
                tile_exp, tile_m_off, tile_m_len, d_num_tiles,
                T, H, E, K, tile_m, stream);
            return;
        }
        const int v4_mode = optc_router_prefill_v4_mode();
        if (v4_mode != 0 && (v4_mode != 1 || T > 4096)) {
            const bool use_bm64 = (v4_mode == 64);
            if (use_bm64) {
                launch_router_prefill_v4<64>(
                    X, W_gate, raw_exp, raw_w, local_rank, cta_off,
                    exp_counts, exp_offsets, d_U_active, active_exp, tok_offsets,
                    tok_ids, tok_weights, tok_slot_map,
                    tile_exp, tile_m_off, tile_m_len, d_num_tiles,
                    T, H, E, K, tile_m, stream);
            } else {
                launch_router_prefill_v4<32>(
                    X, W_gate, raw_exp, raw_w, local_rank, cta_off,
                    exp_counts, exp_offsets, d_U_active, active_exp, tok_offsets,
                    tok_ids, tok_weights, tok_slot_map,
                    tile_exp, tile_m_off, tile_m_len, d_num_tiles,
                    T, H, E, K, tile_m, stream, w_sh_gate, gsh_out, out_did_gsh);
            }
            return;
        }
        launch_router_prefill_v2<32>(
            X, W_gate, raw_exp, raw_w, local_rank, cta_off,
            exp_counts, exp_offsets, d_U_active, active_exp, tok_offsets,
            tok_ids, tok_weights, tok_slot_map,
            tile_exp, tile_m_off, tile_m_len, d_num_tiles,
            T, H, E, K, tile_m, stream);
        return;
    }

    constexpr int BM = 16;
    const int n_ctas = (T + BM - 1) / BM;
    const size_t smem_bytes = router_prefill_v3_smem_bytes(); // 34,816 B <= 48 KB (2 CTAs/SM!)

    router_gate_softmax_topk_1pass_v3_kernel<<<n_ctas, 256, smem_bytes, stream>>>(
        X, W_gate, raw_exp, raw_w, local_rank, exp_counts, cta_off, T, H, K);

    if (tile_m == 128) {
        router_prefill_prefix_tiles_v2_kernel<128><<<1, 256, 0, stream>>>(
            exp_counts, d_U_active, active_exp, tok_offsets, exp_offsets,
            tile_exp, tile_m_off, tile_m_len, d_num_tiles, E);
    } else {
        router_prefill_prefix_tiles_v2_kernel<64><<<1, 256, 0, stream>>>(
            exp_counts, d_U_active, active_exp, tok_offsets, exp_offsets,
            tile_exp, tile_m_off, tile_m_len, d_num_tiles, E);
    }

    router_prefill_scatter_v2_kernel<BM><<<n_ctas, 256, 0, stream>>>(
        raw_exp, raw_w, local_rank, exp_offsets, cta_off,
        tok_ids, tok_weights, tok_slot_map, T, K);
}

} // namespace optc::kernels
